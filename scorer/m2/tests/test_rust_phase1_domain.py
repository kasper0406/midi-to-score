"""Phase 1 unit tests and Phase 0 fixture differential parity tests for `scorer._native`."""

from __future__ import annotations

import copy
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock, shift_user_locks
from scorer.m2.pedal_utils import compute_effective_sounding_offsets, merge_pedal_intervals
from scorer.m2.vocab import (
    DURATION_LOG2_ARR,
    DURATION_QUARTERS_VOCAB,
    IBI_BIN_CENTERS_SEC,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    PULSE_GROUPING_NAMES,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    compatible_written_ts_ids,
    ibi_sec_to_bin,
    nearest_duration_class,
    nearest_onset_class,
    ottava_shift_to_class,
    spelling_step_to_alter_octave,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
    written_ts_quarters_per_beat,
)
from scorer.quantize import simplify_pedals
from scorer.silence import (
    restore_score_timestamps,
    sanitize_note_events,
    sanitize_pedal_intervals,
    trim_performance_silence,
)
from scorer.types import BeatGrid, NoteEvent, PedalInterval, PedalLine, QuantizedNote, ScoreResult, TimeSignature

FIXTURE_DIR = Path("/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures")


def _decode_json_floats(obj: Any) -> Any:
    if isinstance(obj, dict):
        if set(obj.keys()) == {"__float__"}:
            tok = obj["__float__"].lower()
            if tok == "nan":
                return float("nan")
            if tok in ("inf", "+inf"):
                return float("inf")
            if tok == "-inf":
                return float("-inf")
        return {k: _decode_json_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_json_floats(v) for v in obj]
    return obj


def _load_fixture(name: str) -> Any:
    with (FIXTURE_DIR / name).open("r", encoding="utf-8") as fh:
        return _decode_json_floats(json.load(fh))


def _assert_float_equal_or_nan(actual: float, expected: float, atol: float = 1e-10) -> None:
    if math.isnan(expected):
        assert math.isnan(actual)
    elif math.isinf(expected):
        assert actual == expected
    else:
        assert abs(actual - expected) <= atol


# ---------------------------------------------------------------------------
# 1. Deterministic unit tests for `scorer._native` & Python wrappers
# ---------------------------------------------------------------------------


def test_native_metadata_and_numeric_helpers() -> None:
    assert _native.abi_version() == 1
    abi, pkg_ver, schema_ver = _native.build_info()
    assert abi == 1
    assert isinstance(pkg_ver, str) and len(pkg_ver) > 0
    assert schema_ver == 2

    rint_in = [-2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5]
    rint_out = _native.numeric_round_ties_even(rint_in)
    np.testing.assert_array_equal(rint_out, np.rint(np.asarray(rint_in, dtype=np.float64)))
    assert math.copysign(1.0, rint_out[2]) < 0.0
    assert math.copysign(1.0, rint_out[3]) < 0.0

    vals = [1.0, 0.0, -0.0, 1.0, 2.0, -1.0, 2.0]
    assert _native.numeric_argsort_stable_f64(vals) == [5, 1, 2, 0, 3, 4, 6]
    assert _native.numeric_argsort_desc_stable_f64([1.0, 3.0, 3.0, 2.0]) == [1, 2, 3, 0]
    assert _native.numeric_argmax_first_f64([1.0, 3.0, 3.0, 2.0]) == 1
    assert _native.numeric_argmin_first_f64([2.0, 0.5, 0.5, 3.0]) == 1
    assert _native.numeric_argmax_first_f64([]) is None
    assert _native.numeric_argmin_first_f64([]) is None

    xp = [0.1, 0.5, 1.0, 1.0, 2.0]
    fp = [10.0, 20.0, 30.0, 40.0, 50.0]
    queries = [-1.0, 0.1, 0.75, 1.0, 1.5, 3.0]
    np.testing.assert_allclose(
        _native.numeric_np_interp(queries, xp, fp),
        np.interp(queries, xp, fp),
        atol=1e-12,
    )
    assert _native.numeric_searchsorted(xp, queries, False) == [0, 0, 2, 2, 4, 5]
    assert _native.numeric_searchsorted(xp, queries, True) == [0, 1, 2, 4, 4, 5]
    arr_nan = [1.0, 2.0, float("nan")]
    assert _native.numeric_searchsorted([1.0, 2.0], [float("nan")], False) == [2]
    assert _native.numeric_searchsorted([1.0, 2.0], [float("nan")], True) == [2]
    assert _native.numeric_searchsorted(arr_nan, [1.5, float("nan"), -float("nan")], False) == [1, 2, 2]
    assert _native.numeric_searchsorted(arr_nan, [1.5, float("nan"), -float("nan")], True) == [1, 3, 3]

    mf_in = [1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 5.0]
    assert _native.numeric_median_f64(mf_in) == pytest.approx(4.5, abs=1e-12)
    assert _native.numeric_percentile_linear_f64(mf_in, 25.0) == pytest.approx(2.75, abs=1e-12)
    np.testing.assert_allclose(_native.numeric_hanning(5), np.hanning(5), atol=1e-12)
    assert _native.numeric_median_filter_nearest_1d(mf_in, 3) == [1.0, 2.0, 8.0, 3.0, 7.0, 4.0, 5.0, 5.0]

    with pytest.raises(ValueError):
        _native.numeric_median_f64([])
    with pytest.raises(ValueError):
        _native.numeric_median_filter_nearest_1d(mf_in, 0)


def test_native_vocab_helpers_match_python_vocab() -> None:
    np.testing.assert_allclose(_native.vocab_ibi_bin_centers_f32(), IBI_BIN_CENTERS_SEC, atol=1e-7)
    for ibi in (0.05, 0.15625, 0.5, 0.625, 1.25, 4.0):
        assert _native.vocab_ibi_sec_to_bin(ibi) == ibi_sec_to_bin(ibi)

    for ts_str in ("4/4", "3/4", "2/4", "6/8", "2/2", "12/8", "12/16", "5/4", "24/16"):
        ts = TimeSignature.parse(ts_str)
        assert _native.vocab_ts_to_written_id(ts.numerator, ts.denominator) == ts_to_written_id(ts)
        assert _native.vocab_ts_to_pulse_grouping_id(ts.numerator, ts.denominator) == ts_to_pulse_grouping_id(ts)

    for pg_id in range(len(PULSE_GROUPING_NAMES)):
        assert tuple(_native.vocab_compatible_written_ts_ids(pg_id)) == compatible_written_ts_ids(pg_id)

    for ts_id in range(len(WRITTEN_TS_NAMES)):
        assert _native.vocab_written_ts_quarters_per_beat(ts_id) == pytest.approx(
            written_ts_quarters_per_beat(ts_id), abs=1e-12
        )
        for pg_id in range(len(PULSE_GROUPING_NAMES)):
            assert _native.vocab_written_ts_quarters_per_beat(ts_id, pg_id) == pytest.approx(
                written_ts_quarters_per_beat(ts_id, pg_id), abs=1e-12
            )

    for sh in (-2, -1, 0, 1, 2):
        assert _native.vocab_ottava_shift_to_class(sh) == ottava_shift_to_class(sh)

    for pitch in (21, 60, 66, 108):
        for step_id in range(7):
            assert _native.vocab_spelling_step_to_alter_octave(pitch, step_id) == spelling_step_to_alter_octave(
                pitch, step_id
            )

    for d_b in (-1.5, -1.0, -0.25, 0.0, 1.0 / 12.0, 0.5, 1.2):
        assert _native.vocab_nearest_onset_class(d_b, False) == nearest_onset_class(d_b, False)
        assert _native.vocab_nearest_onset_class(d_b, True) == nearest_onset_class(d_b, True)

    for dur_q in (0.0, 0.02, 0.0625, 1.0 / 3.0, 0.5, 1.0, 1.5, 4.0, 10.0):
        assert _native.vocab_nearest_duration_class(dur_q) == nearest_duration_class(dur_q)


def test_silence_wrappers_and_restore_roundtrip() -> None:
    raw_notes = [
        NoteEvent(float("nan"), 1.0, 60, 80, "bad"),
        NoteEvent(2.0, float("inf"), 62, 70, "inf"),
        NoteEvent(2.5, 2.2, 64, 90, "inv"),
        NoteEvent(3.0, 3.6, 67, 85, "ok"),
    ]
    raw_pedals = [
        PedalInterval(float("nan"), 2.0, 1.0),
        PedalInterval(0.5, 1.5, 1.0),
        PedalInterval(1.8, 3.9, 0.7),
        PedalInterval(2.9, 2.90005, 1.0),
        PedalInterval(5.0, 8.0, 1.0),
    ]

    s_notes = sanitize_note_events(raw_notes, default_fallback_dur_sec=0.15)
    assert [n.note_id for n in s_notes] == ["inf", "inv", "ok"]
    assert s_notes[0].offset_sec == pytest.approx(2.15, abs=1e-12)
    assert s_notes[1].offset_sec == pytest.approx(2.5, abs=1e-12)
    assert s_notes[2] == raw_notes[3]

    s_peds = sanitize_pedal_intervals(raw_pedals)
    assert s_peds == [PedalInterval(0.5, 1.5, 1.0), PedalInterval(1.8, 3.9, 0.7), PedalInterval(5.0, 8.0, 1.0)]

    t_notes, t_peds, trim_off = trim_performance_silence(raw_notes, raw_pedals, lead_margin_sec=0.35, tail_margin_sec=0.50)
    assert trim_off == pytest.approx(1.65, abs=1e-12)
    assert t_notes[0].onset_sec == pytest.approx(0.35, abs=1e-12)
    assert t_notes[0].offset_sec == pytest.approx(0.45, abs=1e-12)
    assert t_peds == [PedalInterval(0.15, 2.25, 0.7)]

    with pytest.raises(ValueError):
        trim_performance_silence(raw_notes, raw_pedals, lead_margin_sec=-0.1)
    with pytest.raises(ValueError):
        trim_performance_silence(raw_notes, raw_pedals, tail_margin_sec=float("nan"))

    grid = BeatGridV2(
        [0.35, 0.85, 1.35, 1.85],
        [0],
        [MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
        locks=[UserOverrideLock("downbeat", 0.35)],
    )
    res = ScoreResult(
        beat_grid=grid,  # type: ignore[arg-type]
        key_fifths=0,
        key_mode="major",
        notes=[QuantizedNote("ok", 67, 1.35, 1.95, 85, 2.0, 1.0, 2.0, 1.0, 1, 2.0, 1, 1, 1)],
        pedal_lines=[PedalLine(0.5, 2.0, 0.5, 2.0)],
    )
    restored = restore_score_timestamps(res, trim_off)
    assert restored.beat_grid.beats_sec[0] == pytest.approx(2.0, abs=1e-12)
    assert restored.beat_grid.locks[0].time_sec == pytest.approx(2.0, abs=1e-12)
    assert restored.notes[0].onset_sec == pytest.approx(3.0, abs=1e-12)
    assert restored.notes[0].onset_beat == pytest.approx(2.0, abs=1e-12)
    assert restored.metadata["trim_offset_sec"] == pytest.approx(trim_off, abs=1e-12)


def test_pedal_utils_and_simplify_pedals() -> None:
    assert merge_pedal_intervals(None) == []
    assert merge_pedal_intervals([]) == []

    eff_empty = compute_effective_sounding_offsets([])
    assert eff_empty.shape == (0,) and eff_empty.dtype == np.float64
    e0, u0, n0 = compute_effective_sounding_offsets([], return_details=True)
    assert e0.shape == (0,) and u0.dtype == bool and n0.shape == (0,)

    peds = [
        PedalInterval(0.40, 1.10, 1.0),
        PedalInterval(1.05, 2.10, 0.9),
        PedalInterval(2.50, 2.5005, 1.0),
        PedalInterval(2.80, 3.40, 0.1),
        PedalInterval(3.50, 4.20, 0.8),
    ]
    np.testing.assert_allclose(merge_pedal_intervals(peds), [(0.40, 2.10), (3.50, 4.20)], atol=1e-12)

    notes = [
        NoteEvent(0.50, 0.60, 60, 80, "u0"),
        NoteEvent(0.52, 0.62, 60, 80, "u1"),
        NoteEvent(1.50, 1.65, 60, 82, "u2"),
        NoteEvent(1.90, 2.30, 67, 85, "g0"),
    ]
    eff, up, nxt = compute_effective_sounding_offsets(
        notes, peds, offset_semantics=0.0, onset_order_keys=[49, 48, 96, 120], return_details=True
    )
    np.testing.assert_allclose(eff, [1.5, 1.5, 2.1, 2.3], atol=1e-12)
    np.testing.assert_array_equal(up, [True, True, True, False])
    np.testing.assert_allclose(nxt[:3], [1.5, 1.5, np.inf], atol=1e-12)

    with pytest.raises(ValueError):
        compute_effective_sounding_offsets(notes, peds, onset_order_keys=[1, 2])

    # simplify_pedals on legacy BeatGrid vs mixed-metre BeatGridV2
    legacy = BeatGrid([0.5 * i for i in range(12)], [0.0, 2.0], [0, 4], TimeSignature(4, 4), 0, 120.0)
    assert simplify_pedals([], legacy) == []
    pl_leg = simplify_pedals([PedalInterval(0.02, 0.45), PedalInterval(0.52, 1.95)], legacy)
    assert pl_leg == [PedalLine(0.0, 4.0, 0.0, 4.0)]

    gv2 = BeatGridV2(
        [0.5 * i for i in range(10)],
        [0, 4, 6],
        [
            MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
            MetreSegment(1, 3, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5),
        ],
        tempo_bpm_median=120.0,
    )
    pl_v2 = simplify_pedals([PedalInterval(1.0, 3.0)], gv2)
    assert len(pl_v2) == 1
    assert pl_v2[0].onset_beat == pytest.approx(2.0, abs=1e-12)
    assert pl_v2[0].offset_beat == pytest.approx(6.0, abs=1e-12)
    assert pl_v2[0].onset_quarter == pytest.approx(2.0, abs=1e-12)
    assert pl_v2[0].offset_quarter == pytest.approx(7.0, abs=1e-12)


def test_beatgrid_v2_mixed_metre_nd_shapes_pickle_and_mutation_invalidation() -> None:
    locks = [
        UserOverrideLock("downbeat", 0.5),
        UserOverrideLock("beat", 2.0),
        UserOverrideLock("grouping", 2.5, 4.5, 3),
        UserOverrideLock("written_ts", 0.0, 2.5, 0),
        UserOverrideLock("tempo_scale", 0.5, None, 0.5),
        UserOverrideLock("downbeat", float("nan")),
    ]
    shifted = shift_user_locks(locks, -1.0, active_horizon_sec=4.0)
    assert [(lk.kind, lk.time_sec, lk.end_time_sec, lk.value) for lk in shifted] == [
        ("beat", 1.0, None, None),
        ("grouping", 1.5, 3.5, 3),
        ("written_ts", -1.0, 1.5, 0),
        ("tempo_scale", -0.5, None, 0.5),
    ]
    with pytest.raises(ValueError):
        shift_user_locks(locks, float("inf"))

    grid = BeatGridV2(
        beats_sec=[0.5 * i for i in range(15)],
        downbeat_indices=[1, 5, 7, 9, 12],
        metre_segments=[
            MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
            MetreSegment(1, 3, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5),
            MetreSegment(3, 6, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0),
        ],
        pickup_beats=0,  # normalized to 1 from downbeat_indices[0]
        tempo_bpm_median=120.0,
        beat_confidences=[1.0] * 15,
        locks=locks[:5],
    )
    assert grid.pickup_beats == 1
    assert grid.downbeats_sec == pytest.approx([0.5, 2.5, 3.5, 4.5, 6.0], abs=1e-12)
    assert grid.measure_time_signatures() == [
        (0, 1, TimeSignature(4, 4)),
        (1, 3, TimeSignature(6, 8)),
        (3, 6, TimeSignature(3, 4)),
    ]

    # Rescale 6/8 bars [1, 3) -> 6/16 (qpb 1.5 -> 0.75) without changing timestamps
    rescaled = grid.rescale_segment_denominator(1, 3, WRITTEN_TS_TO_ID["6/16"])
    assert [s.quarters_per_beat for s in rescaled.metre_segments] == pytest.approx([1.0, 0.75, 1.0], abs=1e-12)
    assert rescaled.beats_sec == grid.beats_sec
    assert rescaled.beat_to_quarter(7.0) == pytest.approx(5.0 + 2.0 * 0.75, abs=1e-12)

    # N-D vectorized shape preservation (0-D, 1-D, 2-D, non-contiguous slice, empty (0, 4))
    arr_2d = np.array([[-0.5, 0.5, 3.25], [5.5, 12.0, 17.5]], dtype=np.float64)
    q_2d = grid.beats_to_quarters(arr_2d)
    assert q_2d.shape == (2, 3) and q_2d.dtype == np.float64
    for i in range(2):
        for j in range(3):
            assert q_2d[i, j] == pytest.approx(grid.beat_to_quarter(float(arr_2d[i, j])), abs=1e-12)

    s_2d = np.asfortranarray(np.array([[-0.4, 1.25, 3.7], [0.5, 2.5, 7.0]], dtype=np.float64))
    b_2d = grid.secs_to_beats(s_2d)
    assert b_2d.shape == (2, 3) and b_2d.dtype == np.float64
    assert b_2d[0, 1] == pytest.approx(grid.sec_to_beat(1.25), abs=1e-12)

    meas_2d, bib_2d, qpb_2d, bpb_2d = grid.beats_to_bars_and_beats(arr_2d)
    assert meas_2d.shape == (2, 3) and meas_2d.dtype == np.int32
    assert bib_2d.shape == (2, 3) and bib_2d.dtype == np.float64
    assert qpb_2d.shape == (2, 3) and qpb_2d.dtype == np.float64
    assert bpb_2d.shape == (2, 3) and bpb_2d.dtype == np.int32
    rem_2d = grid.beats_to_bar_rem_q(arr_2d)
    assert rem_2d.shape == (2, 3) and rem_2d.dtype == np.float64

    arr_0d = np.array(1.25, dtype=np.float64)
    assert grid.secs_to_beats(arr_0d).shape == ()
    assert grid.beats_to_quarters(arr_0d).shape == ()
    assert grid.beats_to_bar_rem_q(arr_0d).shape == ()
    assert grid.beats_to_bars_and_beats(arr_0d)[0].shape == ()

    empty_2d = np.empty((0, 4), dtype=np.float64)
    assert grid.secs_to_beats(empty_2d).shape == (0, 4)
    assert grid.beats_to_quarters(empty_2d).shape == (0, 4)
    assert grid.beats_to_bar_rem_q(empty_2d).shape == (0, 4)
    em_m, em_b, em_q, em_p = grid.beats_to_bars_and_beats(empty_2d)
    assert em_m.shape == (0, 4) and em_m.dtype == np.int32
    assert em_b.shape == (0, 4) and em_b.dtype == np.float64
    assert em_q.shape == (0, 4) and em_q.dtype == np.float64
    assert em_p.shape == (0, 4) and em_p.dtype == np.int32

    # Pickle & deepcopy roundtrip strip native handle cleanly
    unpickled = pickle.loads(pickle.dumps(grid))
    assert unpickled._native_grid is None
    assert unpickled.sec_to_beat(2.5) == pytest.approx(5.0, abs=1e-12)
    assert unpickled.beat_to_quarter(7.0) == pytest.approx(8.0, abs=1e-12)
    cloned = copy.deepcopy(grid)
    assert cloned._native_grid is None
    assert cloned.downbeats_sec == pytest.approx(grid.downbeats_sec, abs=1e-12)

    # Mutation cache invalidation (in-place mutations rebuild native handle + lookup tables, including segment_at_beat)
    orig_handle = grid._ensure_native()
    assert grid._ensure_native() is orig_handle
    grid.beats_sec[5] = 2.75
    assert grid._ensure_native() is not orig_handle
    assert grid.sec_to_beat(2.75) == pytest.approx(5.0, abs=1e-12)
    assert grid.downbeats_sec[1] == pytest.approx(2.75, abs=1e-12)

    handle_after_beats = grid._ensure_native()
    grid.metre_segments[1] = MetreSegment(1, 3, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/16"], 0.75)
    assert grid.segment_at_beat(5).written_ts_id == WRITTEN_TS_TO_ID["6/16"]
    assert grid._ensure_native() is not handle_after_beats
    assert grid.beat_to_quarter(7.0) == pytest.approx(6.5, abs=1e-12)
    assert grid.measure_time_signatures()[1] == (1, 3, TimeSignature(6, 16))

    handle_after_seg = grid._ensure_native()
    grid.downbeat_indices[1] = 4
    assert grid.segment_at_beat(4).written_ts_id == WRITTEN_TS_TO_ID["6/16"]
    assert grid._ensure_native() is not handle_after_seg

    # Reassignment via attribute setter invalidates cache and keeps tracking active
    handle_before_reassign = grid._ensure_native()
    grid.beats_sec = [0.5 * i for i in range(15)]
    assert grid._ensure_native() is not handle_before_reassign
    assert grid.sec_to_beat(2.5) == pytest.approx(5.0, abs=1e-12)

    # Empty & 1-beat edge grids
    g_empty = BeatGridV2([], [], [], pickup_beats=2, tempo_bpm_median=120.0)
    assert g_empty.sec_to_beat(1.5) == pytest.approx(3.0, abs=1e-12)
    assert g_empty.beat_to_quarter(2.5) == pytest.approx(2.5, abs=1e-12)
    assert g_empty.quarter_to_beat(2.5) == pytest.approx(2.5, abs=1e-12)
    assert g_empty.sec_to_bar_and_beat(1.5)[0] == 1

    g_one = BeatGridV2([1.0], [0], [MetreSegment(0, 1, 2, 0, 1.0)], tempo_bpm_median=120.0)
    assert g_one.sec_to_beat(1.5) == pytest.approx(1.0, abs=1e-12)
    assert g_one.sec_to_bar_and_beat(1.5)[3] == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Phase 0 JSON fixture differential parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_fixture_domain_vocab_numeric_parity() -> None:
    fx = _load_fixture("domain_vocab_numeric.json")

    assert list(PULSE_GROUPING_NAMES) == fx["pulse_grouping_names"]
    assert list(PULSE_GROUPING_BEATS_PER_BAR) == fx["pulse_grouping_bpb"]
    assert list(PULSE_GROUPING_IS_COMPOUND) == fx["pulse_grouping_compound"]
    assert list(WRITTEN_TS_NAMES) == fx["written_ts_names"]
    assert list(DURATION_QUARTERS_VOCAB) == fx["duration_vocab"]
    np.testing.assert_allclose(DURATION_LOG2_ARR, fx["duration_log2"], atol=1e-12)
    np.testing.assert_allclose(_native.vocab_ibi_bin_centers_f32(), fx["ibi_bin_centers_sec"], atol=1e-7)

    for pg_str, exp_wts in fx["compatible_wts"].items():
        assert _native.vocab_compatible_written_ts_ids(int(pg_str)) == exp_wts
    for dur_q, exp_cls in fx["duration_samples"]:
        assert _native.vocab_nearest_duration_class(float(dur_q)) == exp_cls
    for ibi_s, exp_bin in fx["ibi_samples"]:
        assert _native.vocab_ibi_sec_to_bin(float(ibi_s)) == exp_bin
    for delta_b, is_gr, exp_cls in fx["onset_samples"]:
        assert _native.vocab_nearest_onset_class(float(delta_b), bool(is_gr)) == exp_cls
    for shift, exp_cls in fx["ottava_map"]:
        assert _native.vocab_ottava_shift_to_class(int(shift)) == exp_cls
    for pitch, step_id, exp_sao in fx["spelling_map"]:
        assert list(_native.vocab_spelling_step_to_alter_octave(int(pitch), int(step_id))) == exp_sao
    for label, exp_wts, exp_pg in fx["ts_parse_roundtrip"]:
        ts = TimeSignature.parse(label)
        assert _native.vocab_ts_to_written_id(ts.numerator, ts.denominator) == exp_wts
        assert _native.vocab_ts_to_pulse_grouping_id(ts.numerator, ts.denominator) == exp_pg
    for ts_id, pg_id, exp_qpb in fx["ts_qpb"]:
        assert _native.vocab_written_ts_quarters_per_beat(int(ts_id), pg_id) == pytest.approx(exp_qpb, abs=1e-10)

    num = fx["numeric"]
    rint_out = _native.numeric_round_ties_even(num["rint_in"])
    for a, b in zip(rint_out, num["rint_out"]):
        assert a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    assert _native.numeric_argsort_stable_f64(num["argsort_in"]) == num["argsort_out"]
    np.testing.assert_allclose(_native.numeric_hanning(5), num["hanning_5"], atol=1e-10)
    np.testing.assert_allclose(_native.numeric_hanning(8), num["hanning_8"], atol=1e-10)

    xp = [0.1, 0.5, 1.0, 1.0, 2.0]
    fp = [10.0, 20.0, 30.0, 40.0, 50.0]
    queries = [-1.0, 0.1, 0.75, 1.0, 1.5, 3.0]
    np.testing.assert_allclose(_native.numeric_np_interp(queries, xp, fp), num["interp_out"], atol=1e-10)
    assert _native.numeric_searchsorted(xp, queries, False) == num["searchsorted_left"]
    assert _native.numeric_searchsorted(xp, queries, True) == num["searchsorted_right"]

    mf_in = [1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 5.0]
    assert _native.numeric_median_f64(mf_in[:7]) == pytest.approx(num["median_odd"], abs=1e-10)
    assert _native.numeric_median_f64(mf_in) == pytest.approx(num["median_even"], abs=1e-10)
    assert _native.numeric_percentile_linear_f64(mf_in, 25.0) == pytest.approx(num["pct_25_75"][0], abs=1e-10)
    assert _native.numeric_percentile_linear_f64(mf_in, 75.0) == pytest.approx(num["pct_25_75"][1], abs=1e-10)
    assert _native.numeric_median_filter_nearest_1d(mf_in, 3) == num["median_filter_w3"]
    assert _native.numeric_median_filter_nearest_1d(mf_in, 4) == num["median_filter_w4"]


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_fixture_domain_silence_parity() -> None:
    fx = _load_fixture("domain_silence.json")
    for case_name, case in fx.items():
        raw_notes = [NoteEvent(**d) for d in case["raw_notes"]]
        raw_pedals = [PedalInterval(**d) for d in case["raw_pedals"]]

        san_n = sanitize_note_events(raw_notes)
        assert len(san_n) == len(case["sanitized_notes"]), case_name
        for got, exp in zip(san_n, case["sanitized_notes"]):
            assert got.note_id == exp["note_id"]
            assert got.pitch == exp["pitch"]
            assert got.velocity == exp["velocity"]
            assert got.onset_sec == pytest.approx(exp["onset_sec"], abs=1e-10)
            assert got.offset_sec == pytest.approx(exp["offset_sec"], abs=1e-10)

        san_p = sanitize_pedal_intervals(raw_pedals)
        assert len(san_p) == len(case["sanitized_pedals"]), case_name
        for got, exp in zip(san_p, case["sanitized_pedals"]):
            assert got.onset_sec == pytest.approx(exp["onset_sec"], abs=1e-10)
            assert got.offset_sec == pytest.approx(exp["offset_sec"], abs=1e-10)
            assert got.value == pytest.approx(exp["value"], abs=1e-10)

        tn, tp, trim_off = trim_performance_silence(
            raw_notes,
            raw_pedals,
            lead_margin_sec=case["lead_margin_sec"],
            tail_margin_sec=case["tail_margin_sec"],
        )
        assert trim_off == pytest.approx(case["trim_offset_sec"], abs=1e-10), case_name
        assert len(tn) == len(case["trimmed_notes"]), case_name
        for got, exp in zip(tn, case["trimmed_notes"]):
            assert got.note_id == exp["note_id"]
            assert got.pitch == exp["pitch"]
            assert got.velocity == exp["velocity"]
            assert got.onset_sec == pytest.approx(exp["onset_sec"], abs=1e-10)
            assert got.offset_sec == pytest.approx(exp["offset_sec"], abs=1e-10)

        assert len(tp) == len(case["trimmed_pedals"]), case_name
        for got, exp in zip(tp, case["trimmed_pedals"]):
            assert got.onset_sec == pytest.approx(exp["onset_sec"], abs=1e-10)
            assert got.offset_sec == pytest.approx(exp["offset_sec"], abs=1e-10)
            assert got.value == pytest.approx(exp["value"], abs=1e-10)


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_fixture_domain_pedal_parity() -> None:
    fx = _load_fixture("domain_pedal.json")
    notes = [NoteEvent(**d) for d in fx["notes"]]
    pedals = [PedalInterval(**d) for d in fx["pedals"]]

    merged = merge_pedal_intervals(pedals)
    assert len(merged) == len(fx["merged_pedals"])
    for got_iv, exp_iv in zip(merged, fx["merged_pedals"]):
        assert got_iv[0] == pytest.approx(exp_iv[0], abs=1e-10)
        assert got_iv[1] == pytest.approx(exp_iv[1], abs=1e-10)

    for key_name, sem in (("kr_raw", 0.0), ("kr_keys_split", 0.0), ("kr_keys_tied", 0.0), ("se_keys", 1.0)):
        sub = fx[key_name]
        eff, up, nxt = compute_effective_sounding_offsets(
            notes,
            pedals,
            offset_semantics=sem,
            onset_order_keys=sub.get("keys"),
            return_details=True,
        )
        np.testing.assert_allclose(eff, sub["eff"], atol=1e-10)
        np.testing.assert_array_equal(up, np.asarray(sub["up"], dtype=bool))
        for a, b in zip(nxt.tolist(), sub["nxt"]):
            _assert_float_equal_or_nan(a, b, atol=1e-10)

    legacy = BeatGrid([0.5 * i for i in range(16)], [0.0, 2.0, 4.0, 6.0], [0, 4, 8, 12], TimeSignature(4, 4), 0, 120.0)
    plines = simplify_pedals(pedals, legacy)
    assert len(plines) == len(fx["simplify_pedals"])
    for got, exp in zip(plines, fx["simplify_pedals"]):
        assert got.onset_beat == pytest.approx(exp["onset_beat"], abs=1e-10)
        assert got.offset_beat == pytest.approx(exp["offset_beat"], abs=1e-10)
        assert got.onset_quarter == pytest.approx(exp["onset_quarter"], abs=1e-10)
        assert got.offset_quarter == pytest.approx(exp["offset_quarter"], abs=1e-10)


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_fixture_domain_grid_parity() -> None:
    fx = _load_fixture("domain_grid.json")
    gm = fx["grid_mix"]
    grid = BeatGridV2(
        beats_sec=gm["beats_sec"],
        downbeat_indices=gm["downbeat_indices"],
        metre_segments=[MetreSegment(**s) for s in gm["metre_segments"]],
        pickup_beats=gm["pickup_beats"],
        tempo_bpm_median=gm["tempo_bpm_median"],
        locks=[UserOverrideLock(**lk) for lk in gm["locks"]],
    )

    for q_sec, exp_b in zip(fx["queries_sec"], fx["scalar_sec_to_beat"]):
        assert grid.sec_to_beat(q_sec) == pytest.approx(exp_b, abs=1e-10)
    np.testing.assert_allclose(grid.secs_to_beats(fx["queries_sec"]), fx["secs_to_beats"], atol=1e-10)

    for q_b, exp_q in zip(fx["queries_beat"], fx["beat_to_quarter"]):
        assert grid.beat_to_quarter(q_b) == pytest.approx(exp_q, abs=1e-10)
    np.testing.assert_allclose(grid.beats_to_quarters(fx["queries_beat"]), fx["beats_to_quarters"], atol=1e-10)

    for q_q, exp_b in zip(fx["queries_q"], fx["quarter_to_beat"]):
        assert grid.quarter_to_beat(q_q) == pytest.approx(exp_b, abs=1e-10)

    for q_b, exp_s in zip(fx["queries_beat"], fx["beat_to_sec_legacy"]):
        assert _native.legacy_grid_beat_to_sec(grid.beats_sec, grid.tempo_bpm_median, q_b) == pytest.approx(
            exp_s, abs=1e-10
        )

    for q_b, exp_row in zip(fx["queries_beat"], fx["scalar_beat_to_bar_and_beat"]):
        m, bib, seg = grid.beat_to_bar_and_beat(q_b)
        assert [m, pytest.approx(bib, abs=1e-10), seg.pulse_grouping_id, seg.written_ts_id] == exp_row

    meas, bib, qpbs, bpbs = grid.beats_to_bars_and_beats(fx["queries_beat"])
    exp_bb = fx["beats_to_bars_and_beats"]
    assert meas.tolist() == exp_bb["meas"]
    np.testing.assert_allclose(bib, exp_bb["bib"], atol=1e-10)
    np.testing.assert_allclose(qpbs, exp_bb["qpb"], atol=1e-10)
    assert bpbs.tolist() == exp_bb["bpb"]
    np.testing.assert_allclose(grid.beats_to_bar_rem_q(fx["queries_beat"]), fx["beats_to_bar_rem_q"], atol=1e-10)

    for q_sec, exp_row in zip(fx["queries_sec"], fx["scalar_sec_to_bar_and_beat"]):
        m, bib_s, seg, ibi = grid.sec_to_bar_and_beat(q_sec)
        assert [
            m,
            pytest.approx(bib_s, abs=1e-10),
            seg.pulse_grouping_id,
            seg.written_ts_id,
            pytest.approx(ibi, abs=1e-10),
        ] == exp_row

    mts = [[sb, eb, ts.numerator, ts.denominator] for sb, eb, ts in grid.measure_time_signatures()]
    assert mts == fx["measure_time_signatures"]

    rescaled = grid.rescale_segment_denominator(1, 3, WRITTEN_TS_TO_ID["6/16"])
    np.testing.assert_allclose([s.quarters_per_beat for s in rescaled.metre_segments], fx["rescaled_qpb"], atol=1e-10)

    shifted_grid = grid.shift_time(1.75)
    np.testing.assert_allclose(shifted_grid.beats_sec, fx["shifted_beats"], atol=1e-10)

    clipped = shift_user_locks(grid.locks, -1.0, active_horizon_sec=4.0)
    assert len(clipped) == len(fx["shifted_locks_clipped"])
    for got, exp in zip(clipped, fx["shifted_locks_clipped"]):
        assert got.kind == exp["kind"]
        assert got.time_sec == pytest.approx(exp["time_sec"], abs=1e-10)
        if exp["end_time_sec"] is None:
            assert got.end_time_sec is None
        else:
            assert got.end_time_sec == pytest.approx(exp["end_time_sec"], abs=1e-10)
        assert got.value == exp["value"]

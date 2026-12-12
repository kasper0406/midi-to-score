"""Phase 2 Rust rhythm differential tests against Phase 0 golden pipeline fixtures and native unit tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.reconciler import (
    ReconcilerConfig,
    get_last_topk_dp_stats,
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    reconcile_beats_topk,
    reconcile_beats_with_opening_parity,
    score_beatgrid_under_emissions,
)
from scorer.m2.vocab import (
    FRAME_RATE_HZ,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
)
from scorer.types import NoteEvent

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures/pipeline_golden"
)

# Recorded pre-migration Python reference outputs on Phase 0 golden fixtures (captured before deleting Python DP body).
PHASE0_PYTHON_REFS: Dict[str, Dict[str, Any]] = {
    "asap_shi05m_clean": {
        "def_dp_score": 434.9571501934385,
        "def_downbeats": [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98, 102],
        "def_seg_keys": [(0, 26, 2, 0, 1.0)],
        "anc_dp_score": 423.9962040106229,
        "anc_downbeats": [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97, 101, 105],
        "anc_seg_keys": [(0, 14, 0, 4, 2.0), (14, 34, 2, 0, 1.0)],
        "score_tuple": (409.11361934328727, 3.9719768868280316),
        "op_count": 2,
        "topk_kinds": ["primary", "opening_phase_half_shift", "octave_0.5x_faster"],
        "topk_scores": [434.9571501934385, 434.913548415043, -90.50837066803311],
        "exact_grid_v2_segments": False,
    },
    "asap_shi05m_v050": {
        "def_dp_score": 477.4525818394452,
        "def_downbeats": [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97, 101],
        "def_seg_keys": [(0, 26, 2, 0, 1.0)],
        "anc_dp_score": 485.896726360913,
        "anc_downbeats": [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97, 101],
        "anc_seg_keys": [(0, 26, 2, 0, 1.0)],
        "score_tuple": (451.36347290730663, 4.340033393339487),
        "op_count": 2,
        "topk_kinds": ["primary", "opening_phase_half_shift", "octave_0.5x_faster"],
        "topk_scores": [477.4525818394452, 461.08206151812675, -86.15151708324807],
        "exact_grid_v2_segments": False,
    },
    "synth_adversarial": {
        "def_dp_score": 92.71156974311522,
        "def_downbeats": [0, 2, 4, 6, 8, 10, 12, 14],
        "def_seg_keys": [(0, 8, 0, 4, 2.0)],
        "anc_dp_score": 92.71156974311522,
        "anc_downbeats": [0, 2, 4, 6, 8, 10, 12, 14],
        "anc_seg_keys": [(0, 8, 0, 4, 2.0)],
        "score_tuple": (88.68802690161306, 5.543001681350816),
        "op_count": 2,
        "topk_kinds": ["primary", "opening_phase_half_shift", "written_ts_2/4"],
        "topk_scores": [92.71156974311522, 56.57630486016397, 92.71156974311522],
        "exact_grid_v2_segments": True,
    },
}


def _load_pipeline_golden(name: str) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    meta = json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    with np.load(FIXTURE_DIR / f"{name}_tensors.npz", allow_pickle=False) as npz:
        emissions = {
            k[3:]: np.array(npz[k])
            for k in npz.files
            if k.startswith("m1_") and k not in ("m1_x", "m1_xg")
        }
    return emissions, meta


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 golden fixture dir unavailable in sandbox")
@pytest.mark.parametrize("name", sorted(PHASE0_PYTHON_REFS.keys()))
def test_phase0_golden_pipeline_differential_parity(name: str) -> None:
    em, meta = _load_pipeline_golden(name)
    ref = PHASE0_PYTHON_REFS[name]
    trim_off = float(meta.get("trim_offset_sec", 0.0))
    work_notes = [
        SimpleNamespace(
            onset_sec=float(n["onset_sec"]) - trim_off,
            offset_sec=float(n["offset_sec"]) - trim_off,
            pitch=int(n["pitch"]),
            velocity=int(n["velocity"]),
        )
        for n in meta.get("notes_in", [])
    ]

    # 1. Production ReconcilerConfig(anchor_tempo=True, missed_beat_weight=0.25) -> work_grid_v2 & grid_v2
    cfg_anc = ReconcilerConfig(anchor_tempo=True, missed_beat_weight=0.25)
    g_anc = reconcile_beats_semi_markov(em, config=cfg_anc)
    assert list(g_anc.downbeat_indices) == ref["anc_downbeats"]
    assert [
        (s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id, s.quarters_per_beat)
        for s in g_anc.metre_segments
    ] == ref["anc_seg_keys"]
    assert g_anc.debug["dp_score"] == pytest.approx(ref["anc_dp_score"], abs=1e-9)

    g_anc_prep = prepend_opening_beats_for_notes(g_anc, work_notes) if work_notes else g_anc
    wg_meta = meta["work_grid_v2"]
    assert len(g_anc_prep.beats_sec) == len(wg_meta["beats_sec"])
    assert np.allclose(g_anc_prep.beats_sec, wg_meta["beats_sec"], atol=1e-9, rtol=0.0)

    g_shifted = g_anc_prep.shift_time(trim_off)
    g2_meta = meta["grid_v2"]
    assert len(g_shifted.beats_sec) == len(g2_meta["beats_sec"])
    assert np.allclose(g_shifted.beats_sec, g2_meta["beats_sec"], atol=1e-9, rtol=0.0)

    if ref["exact_grid_v2_segments"]:
        assert list(g_shifted.downbeat_indices) == list(g2_meta["downbeat_indices"])
        assert [
            (s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id, s.quarters_per_beat)
            for s in g_shifted.metre_segments
        ] == [
            (
                int(s["start_bar"]),
                int(s["end_bar"]),
                int(s["pulse_grouping_id"]),
                int(s["written_ts_id"]),
                float(s["quarters_per_beat"]),
            )
            for s in g2_meta["metre_segments"]
        ]

    # 2. Default ReconcilerConfig differential parity against Phase 0 Python references
    cfg_def = ReconcilerConfig()
    g_def = reconcile_beats_semi_markov(em, config=cfg_def)
    assert list(g_def.downbeat_indices) == ref["def_downbeats"]
    assert [
        (s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id, s.quarters_per_beat)
        for s in g_def.metre_segments
    ] == ref["def_seg_keys"]
    assert g_def.debug["dp_score"] == pytest.approx(ref["def_dp_score"], abs=1e-9)

    sc_tot, sc_pb = score_beatgrid_under_emissions(g_def, em, config=cfg_def)
    assert sc_tot == pytest.approx(ref["score_tuple"][0], abs=1e-9)
    assert sc_pb == pytest.approx(ref["score_tuple"][1], abs=1e-9)

    # 3. Opening-parity and Top-K parity
    op_grids = reconcile_beats_with_opening_parity(em, notes=work_notes, config=cfg_def)
    assert len(op_grids) == ref["op_count"]

    tk_grids = reconcile_beats_topk(em, notes=work_notes, k=3, config=cfg_def)
    assert [str(g.debug.get("hypothesis_kind")) for g in tk_grids] == ref["topk_kinds"]
    for g, exp_sc in zip(tk_grids, ref["topk_scores"]):
        assert g.debug["dp_score"] == pytest.approx(exp_sc, abs=1e-9)


def test_native_short_piece_fallback_and_beat_confidence() -> None:
    fb_notes = [
        NoteEvent(0.10, 0.35, 60, 80, "n0"),
        NoteEvent(0.60, 1.85, 64, 80, "n1"),
    ]
    fb_locks = [
        UserOverrideLock(kind="downbeat", time_sec=0.10),
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=2.5, value=WRITTEN_TS_TO_ID["3/4"]),
    ]
    raw_fb = _native.rhythm_build_short_piece_fallback_grid(fb_notes, fb_locks)
    assert len(raw_fb[0]) >= 3
    assert raw_fb[2][0][2] == PULSE_GROUPING_TO_ID["3-sim"]
    assert raw_fb[2][0][3] == WRITTEN_TS_TO_ID["3/4"]

    grid = BeatGridV2(
        beats_sec=[0.5 * i for i in range(9)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
    )
    probs = np.tile(np.array([[0.10, 0.80, 0.10]], dtype=np.float32), (9, 1))
    conf = _native.rhythm_build_beat_level_confidence(grid, probs, None)
    assert conf["overall"]["predicted_class"] == "1x"
    assert len(conf["bars"]) == 2
    assert len(conf["sections"]) == 1
    assert conf["sections"][0]["ambiguous"] is False


def test_native_topk_dp_counter_isolation_across_k() -> None:
    n_f = 900
    n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
    ev = np.full((n_f, 3), [0.985, 0.010, 0.005], dtype=np.float32)
    pos = 24.0 + 12.0 * np.log2(0.5 / 0.625)
    ks = np.arange(NUM_IBI_BINS, dtype=np.float64)
    soft = np.exp(-0.5 * ((ks - pos) / 0.8) ** 2)
    soft = (soft / np.sum(soft)).astype(np.float32)
    ibi = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
    for b in range(28):
        f = int(round((0.4 + 0.5 * b) * FRAME_RATE_HZ))
        ev[f] = [0.04, 0.08, 0.88] if b % 2 == 0 else [0.05, 0.88, 0.07]
        ibi[f] = soft
    grp = np.full((n_tok, NUM_PULSE_GROUPINGS), -3.0, dtype=np.float32)
    grp[:, PULSE_GROUPING_TO_ID["2-sim"]] = 4.0
    wts = np.full((n_tok, NUM_WRITTEN_TS), -4.0, dtype=np.float32)
    wts[:, WRITTEN_TS_TO_ID["2/4"]] = 2.0
    wts[:, WRITTEN_TS_TO_ID["2/2"]] = 1.8
    em = {
        "event_probs": ev,
        "ibi_probs": ibi,
        "subframe": np.zeros((n_f,), dtype=np.float32),
        "grouping_logits": grp,
        "written_ts_logits": wts,
        "ts_change_probs": np.full((n_tok,), 0.01, dtype=np.float32),
    }

    hyps = reconcile_beats_topk(em, k=2, config=ReconcilerConfig())
    stats = get_last_topk_dp_stats()
    assert [g.debug.get("hypothesis_kind") for g in hyps] == ["primary", "written_ts_2/2"]
    assert stats == {
        "primary_dp_calls": 1,
        "tempo_ref_dp_calls": 0,
        "candidate_dp_calls": 0,
        "total_dp_calls": 1,
    }


def test_short_piece_rescore_without_subframe_and_nan_lock_guards() -> None:
    # 1. Short piece with event_probs-only emissions (< 20 frames) returns empty fallback BeatGridV2 cleanly
    short_em = {"event_probs": np.zeros((10, 3), dtype=np.float32)}
    g_short = reconcile_beats_semi_markov(short_em)
    assert g_short.beats_sec == []
    assert g_short.downbeat_indices == []

    # 2. score_beatgrid_under_emissions does not require "subframe" key
    n_f = 60
    n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
    em_no_sf = {
        "event_probs": np.full((n_f, 3), [0.80, 0.15, 0.05], dtype=np.float32),
        "ibi_probs": np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "grouping_logits": np.zeros((n_tok, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((n_tok, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((n_tok,), 0.01, dtype=np.float32),
    }
    grid = BeatGridV2(
        beats_sec=[0.2, 0.7],
        downbeat_indices=[0],
        metre_segments=[MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
    )
    tot, pb = score_beatgrid_under_emissions(grid, em_no_sf, config=ReconcilerConfig())
    assert np.isfinite(tot) and np.isfinite(pb)

    # 3. Non-finite grouping/written_ts lock values fail closed with ValueError
    em_full = {**em_no_sf, "subframe": np.zeros((n_f,), dtype=np.float32)}
    for kind in ("grouping", "written_ts"):
        with pytest.raises(ValueError):
            reconcile_beats_semi_markov(
                em_full,
                locks=[UserOverrideLock(kind=kind, time_sec=0.1, end_time_sec=0.8, value=float("nan"))],
            )

"""Phase 2 unit tests and Phase 0 golden fixture parity tests for Rust pitch & M1 baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scorer import _native
from scorer.beats import (
    _track_beats_dp,
    build_onset_clusters,
    estimate_beats_and_metre,
    estimate_candidate_periods,
)
from scorer.pipeline import score_piece
from scorer.pitch import (
    estimate_key_segments,
    estimate_key_signature,
    fix_simultaneous_augmented_unisons,
    key_fifths_for_notes,
    key_signature_pc_to_step_id,
    resolve_chord_augmented_unison_spellings,
    spell_pitches_ps13,
)
from scorer.quantize import (
    DIVISIONS_PER_QUARTER,
    _choose_subdivisions_per_beat,
    _snap_duration_quarter,
    quantize_notes,
)
from scorer.silence import trim_performance_silence
from scorer.staff import assign_staves
from scorer.types import BeatGrid, NoteEvent, PedalInterval, QuantizedNote, TimeSignature
from scorer.voices import assign_voices_in_staves

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures"
)


def _load_golden(name: str) -> Any:
    with (FIXTURE_DIR / "pipeline_golden" / name).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _qnote_from_dict(d: dict[str, Any]) -> QuantizedNote:
    return QuantizedNote(
        note_id=str(d["note_id"]),
        pitch=int(d["pitch"]),
        onset_sec=float(d["onset_sec"]),
        offset_sec=float(d["offset_sec"]),
        velocity=int(d["velocity"]),
        onset_beat=float(d["onset_beat"]),
        duration_beat=float(d["duration_beat"]),
        onset_quarter=float(d["onset_quarter"]),
        duration_quarter=float(d["duration_quarter"]),
        measure=int(d["measure"]),
        beat_in_measure=float(d["beat_in_measure"]),
        subdivision=int(d["subdivision"]),
        staff=int(d["staff"]),
        voice=int(d["voice"]),
        step=str(d["step"]),
        alter=int(d["alter"]),
        octave=int(d["octave"]),
        under_pedal=bool(d["under_pedal"]),
        is_grace=bool(d["is_grace"]),
    )


# ---------------------------------------------------------------------------
# 1. Pitch & baseline unit tests (native wrappers & edge cases)
# ---------------------------------------------------------------------------


def test_pitch_wrappers_edge_cases_and_run_isolation() -> None:
    assert estimate_key_signature([]) == (0, "major")
    assert estimate_key_segments([]) == [(0, 1, 0, "major")]
    assert estimate_key_segments([], initial_key=(-3, "minor"), num_bars=4) == [(0, 4, -3, "minor")]
    assert key_fifths_for_notes([], []) == []
    assert spell_pitches_ps13([]) == []
    assert fix_simultaneous_augmented_unisons([]) == 0

    # Key signature step-ID table covers all 12 pitch classes cleanly for sharp & flat keys
    for kf in (-7, -3, 0, 4, 7):
        tbl = key_signature_pc_to_step_id(kf)
        assert isinstance(tbl, tuple) and len(tbl) == 12
        assert all(0 <= s <= 6 for s in tbl)

    # Accepts NumPy pitch arrays and isolates multi-key runs cleanly
    p_arr = np.array([61, 63, 65, 66, 68, 70, 72, 73, 66, 68, 70, 71, 73, 75, 77, 78], dtype=np.int64)
    nkf = [-5] * 8 + [6] * 8
    sp = spell_pitches_ps13(p_arr, key_fifths=-5, note_key_fifths=nkf)
    assert [(s, a) for s, a, _ in sp[:8]] == [
        ("D", -1), ("E", -1), ("F", 0), ("G", -1), ("A", -1), ("B", -1), ("C", 0), ("D", -1),
    ]
    assert [(s, a) for s, a, _ in sp[8:]] == [
        ("F", 1), ("G", 1), ("A", 1), ("B", 0), ("C", 1), ("D", 1), ("E", 1), ("F", 1),
    ]

    with pytest.raises(ValueError):
        spell_pitches_ps13([60, 62], note_key_fifths=[0])

    # Neighbor consistency pass fixes chromatic upper neighbor C5 -> C#5 -> C5 to C5 -> Db5 -> C5 in C major
    sp_nbr = spell_pitches_ps13([72, 73, 72], key_fifths=0)
    assert [(s, a) for s, a, _ in sp_nbr] == [("C", 0), ("D", -1), ("C", 0)]

    # Augmented unison mutable_mask & error checking
    sp_masked_keep = resolve_chord_augmented_unison_spellings(
        [76, 77],
        [("E", 0, 5), ("E", 1, 5)],
        key_fifths=4,
        mutable_mask=[True, False],
    )
    assert sp_masked_keep == [("E", 0, 5), ("E", 1, 5)]
    sp_masked_respell = resolve_chord_augmented_unison_spellings(
        [60, 61],
        [("C", 0, 4), ("C", 1, 4)],
        key_fifths=0,
        mutable_mask=[True, False],
    )
    assert sp_masked_respell == [("B", 1, 3), ("C", 1, 4)]

    with pytest.raises(ValueError):
        resolve_chord_augmented_unison_spellings([60, 61], [("C", 0, 4)])

    # Deterministic near-tie policy for short ambiguous dyads (F#4 + G#4 ties across +-3..6; fewest accidentals wins)
    assert estimate_key_signature([
        NoteEvent(0.0, 1.0, 66, 64, "a"),
        NoteEvent(0.0, 1.0, 68, 64, "b"),
    ]) == (3, "minor")


def test_baseline_wrappers_edge_cases_and_components() -> None:
    assert DIVISIONS_PER_QUARTER == 24
    assert assign_staves([]) == []
    empty_voices: list[QuantizedNote] = []
    assign_voices_in_staves(empty_voices)
    assert empty_voices == []

    # Empty / <3 note beat estimation fallback
    g_empty = estimate_beats_and_metre([], [])
    assert g_empty.time_signature == TimeSignature(4, 4)
    assert g_empty.tempo_bpm_median == 120.0
    assert len(g_empty.beats_sec) >= 1

    # Onset clusters & candidate period estimation
    notes = [
        NoteEvent(0.5 * i, 0.5 * i + 0.4, 48 if i % 4 == 0 else 64, 90 if i % 4 == 0 else 70, f"n{i}")
        for i in range(24)
    ]
    cls = build_onset_clusters(notes, [])
    assert len(cls) == 24
    cands = estimate_candidate_periods(cls)
    assert any(abs(c - 0.5) < 0.05 for c in cands)
    beats, sal, db = _track_beats_dp(cls, 0.5)
    assert len(beats) >= 20 and len(sal) == len(beats) and len(db) == len(beats)

    # Subdivision DP & duration snapping
    assert _choose_subdivisions_per_beat({}, num_beats=0, is_compound=False) == []
    assert _choose_subdivisions_per_beat({0: [0.0, 1.0 / 3.0, 2.0 / 3.0]}, num_beats=1, is_compound=True) == [3]
    assert _snap_duration_quarter(0.34, allow_triplets=True, max_q=1.0) == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert _snap_duration_quarter(0.95, allow_triplets=False, max_q=4.0) == pytest.approx(1.0, abs=1e-12)

    # Pickup measure 0 + staves length validation in quantize_notes
    grid_pu = BeatGrid(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        downbeats_sec=[0.5, 2.5],
        downbeat_indices=[1, 5],
        time_signature=TimeSignature(4, 4),
        pickup_beats=1,
        tempo_bpm_median=120.0,
    )
    pu_notes = [
        NoteEvent(0.0, 0.45, 67, 80, "pu"),
        NoteEvent(0.5, 1.45, 60, 90, "m1_0"),
        NoteEvent(0.5, 0.72, 64, 70, "m1_1"),
        NoteEvent(1.0, 1.45, 67, 72, "m1_2"),
    ]
    qn = quantize_notes(pu_notes, [PedalInterval(0.45, 1.6, 1.0)], grid_pu, [1, 2, 1, 1])
    assert [q.measure for q in qn] == [0, 1, 1, 1]
    assert qn[0].beat_in_measure == pytest.approx(0.0, abs=1e-12)
    assign_voices_in_staves(qn)
    assert [q.voice for q in qn] == [1, 1, 1, 1]

    with pytest.raises(ValueError):
        quantize_notes(pu_notes, [], grid_pu, [1])

    # Cross-voice polyphony triggers voice 2 cleanly
    poly = [
        QuantizedNote("p0", 72, 0.0, 1.0, 80, 0.0, 2.0, 0.0, 2.0, 1, 0.0, 1, 1, 1),
        QuantizedNote("p1", 64, 0.0, 0.25, 70, 0.0, 0.5, 0.0, 0.5, 1, 0.0, 2, 1, 1),
        QuantizedNote("p2", 67, 0.25, 0.5, 70, 0.5, 0.5, 0.5, 0.5, 1, 0.5, 2, 1, 1),
    ]
    assign_voices_in_staves(poly)
    assert [n.voice for n in poly] == [1, 2, 2]
    assert _native.baseline_snap_duration_quarter(0.52, False, 4.0) == pytest.approx(0.5, abs=1e-12)

    # Sparse 1.0s-spaced attacks: zero-correlation candidate windows do not drift on FFT roundoff
    sparse_notes = [NoteEvent(float(i), float(i) + 0.1, 60, 64, f"s{i}") for i in range(16)]
    sparse_grid = estimate_beats_and_metre(sparse_notes, [])
    assert len(sparse_grid.beats_sec) == 16
    assert sparse_grid.time_signature == TimeSignature(4, 4)
    assert sparse_grid.tempo_bpm_median == pytest.approx(60.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Phase 0 golden fixture differential parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_fixture_synth_adversarial_baseline_and_pitch_parity() -> None:
    fx = _load_golden("synth_adversarial.json")
    notes_in = [NoteEvent(**d) for d in fx["notes_in"]]
    pedals_in = [PedalInterval(**d) for d in fx["pedals_in"]]

    res = score_piece(notes_in, pedals_in)
    bs = fx["baseline_score"]

    np.testing.assert_allclose(res.beat_grid.beats_sec, bs["beats_sec"], atol=1e-12)
    assert res.beat_grid.downbeat_indices == bs["downbeat_indices"]
    assert [res.beat_grid.time_signature.numerator, res.beat_grid.time_signature.denominator] == bs["time_signature"]
    assert res.key_fifths == bs["key_fifths"]
    assert res.key_mode == bs["key_mode"]

    assert len(res.pedal_lines) == len(bs["pedal_lines"])
    for got_pl, exp_pl in zip(res.pedal_lines, bs["pedal_lines"]):
        assert got_pl.onset_beat == pytest.approx(exp_pl["onset_beat"], abs=1e-12)
        assert got_pl.offset_beat == pytest.approx(exp_pl["offset_beat"], abs=1e-12)
        assert got_pl.onset_quarter == pytest.approx(exp_pl["onset_quarter"], abs=1e-12)
        assert got_pl.offset_quarter == pytest.approx(exp_pl["offset_quarter"], abs=1e-12)

    assert len(res.notes) == len(bs["notes"])
    for got_n, exp_n in zip(res.notes, bs["notes"]):
        assert got_n.note_id == exp_n["note_id"]
        assert got_n.pitch == exp_n["pitch"]
        assert got_n.velocity == exp_n["velocity"]
        assert got_n.measure == exp_n["measure"]
        assert got_n.subdivision == exp_n["subdivision"]
        assert got_n.staff == exp_n["staff"]
        assert got_n.voice == exp_n["voice"]
        assert got_n.step == exp_n["step"]
        assert got_n.alter == exp_n["alter"]
        assert got_n.octave == exp_n["octave"]
        assert got_n.is_grace == exp_n["is_grace"]
        assert got_n.under_pedal == exp_n["under_pedal"]
        assert got_n.onset_sec == pytest.approx(exp_n["onset_sec"], abs=1e-12)
        assert got_n.offset_sec == pytest.approx(exp_n["offset_sec"], abs=1e-12)
        assert got_n.onset_beat == pytest.approx(exp_n["onset_beat"], abs=1e-12)
        assert got_n.duration_beat == pytest.approx(exp_n["duration_beat"], abs=1e-12)
        assert got_n.onset_quarter == pytest.approx(exp_n["onset_quarter"], abs=1e-12)
        assert got_n.duration_quarter == pytest.approx(exp_n["duration_quarter"], abs=1e-12)
        assert got_n.beat_in_measure == pytest.approx(exp_n["beat_in_measure"], abs=1e-12)


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
@pytest.mark.parametrize("fixture_name", ["synth_adversarial.json", "asap_shi05m_clean.json", "asap_shi05m_v050.json"])
def test_phase0_fixture_pitch_spelling_and_key_segments_parity(fixture_name: str) -> None:
    fx = _load_golden(fixture_name)
    notes_in = [NoteEvent(**d) for d in fx["notes_in"]]
    pedals_in = [PedalInterval(**d) for d in fx["pedals_in"]]
    work_notes, _work_pedals, _ = trim_performance_silence(notes_in, pedals_in)

    kf_global, km_global = estimate_key_signature(work_notes)
    sc = fx["score"]
    qnotes = [_qnote_from_dict(d) for d in sc["notes"]]

    segs = estimate_key_segments(qnotes, initial_key=(kf_global, km_global))
    assert [list(s) for s in segs] == sc["metadata"]["key_segments"]

    open_kf, open_km = (segs[0][2], segs[0][3]) if segs else (kf_global, km_global)
    assert open_kf == sc["key_fifths"]
    assert open_km == sc["key_mode"]

    note_kfs = key_fifths_for_notes(qnotes, segs, default_fifths=open_kf) if len(segs) > 1 else None
    spellings = spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=open_kf, note_key_fifths=note_kfs)
    re_spelled = [
        QuantizedNote(**{**q.__dict__, "step": st, "alter": al, "octave": oc})
        for q, (st, al, oc) in zip(qnotes, spellings)
    ]
    fix_simultaneous_augmented_unisons(
        re_spelled,
        default_fifths=open_kf,
        default_mode=open_km,
        key_segments=segs,
    )
    for got_n, exp_n in zip(re_spelled, qnotes):
        assert (got_n.step, got_n.alter, got_n.octave) == (exp_n.step, exp_n.alter, exp_n.octave)

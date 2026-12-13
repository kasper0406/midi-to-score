"""Focused regression tests for `scorer.musicxml` reconciled QuantizedNote conversion."""

from __future__ import annotations

import pytest

from scorer import _native
from scorer.musicxml import (
    _MeasureGraceNote,
    _build_measure_layout,
    _build_reconciled_chord_records,
    _build_reconciled_qnotes_for_layout,
    _split_notes_into_measures,
)
from scorer.types import BeatGrid, PedalLine, QuantizedNote, ScoreResult, TimeSignature


def _qnote(
    note_id: str,
    pitch: int,
    onset_q: float,
    dur_q: float,
    *,
    measure: int = 1,
    bib: float = 0.0,
    staff: int = 1,
    voice: int = 1,
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    under_pedal: bool = False,
    is_grace: bool = False,
) -> QuantizedNote:
    return QuantizedNote(
        note_id=note_id,
        pitch=pitch,
        onset_sec=onset_q * 0.5,
        offset_sec=(onset_q + dur_q) * 0.5,
        velocity=80,
        onset_beat=onset_q,
        duration_beat=dur_q,
        onset_quarter=onset_q,
        duration_quarter=dur_q,
        measure=measure,
        beat_in_measure=bib,
        subdivision=4,
        staff=staff,
        voice=voice,
        step=step,
        alter=alter,
        octave=octave,
        under_pedal=under_pedal,
        is_grace=is_grace,
    )


def test_build_reconciled_qnotes_for_layout_preserves_grace_and_pedal_without_is_staccato(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = BeatGrid(
        beats_sec=[0.5 * i for i in range(9)],
        downbeats_sec=[0.0, 2.0, 4.0],
        downbeat_indices=[0, 4, 8],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    notes = [
        _qnote("n_norm", 60, 0.0, 1.0, bib=0.0, step="C", octave=4),
        _qnote("n_ped", 64, 1.0, 1.0, bib=1.0, step="E", octave=4, under_pedal=True),
        _qnote("n_stac", 67, 2.0, 0.25, bib=2.0, step="G", octave=4),
        _qnote("n_grace", 71, 3.0, 0.0, bib=3.0, step="B", octave=4, is_grace=True),
        _qnote("n_after", 72, 3.0, 1.0, bib=3.0, step="C", octave=5),
    ]
    sr = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[PedalLine(onset_beat=1.0, offset_beat=2.5, onset_quarter=1.0, offset_quarter=2.5)],
    )

    layout = _build_measure_layout(sr)
    segs_by_m, out_layout = _split_notes_into_measures(sr, layout=layout)
    assert out_layout == layout
    recs = _build_reconciled_chord_records(segs_by_m, layout)

    # Empty grace_by_msv path
    q_no_grace = _build_reconciled_qnotes_for_layout(recs, {}, layout, source_notes=sr.notes)
    assert [qn.note_id for qn in q_no_grace] == ["n_norm", "n_ped", "n_stac", "n_after"]
    assert all(isinstance(qn, QuantizedNote) and not qn.is_grace for qn in q_no_grace)

    # Populated grace_by_msv path matching Rust tuple fields exactly
    grace_div = int(round(3.0 * 24))
    m_gr, rel_gr = layout.div_to_measure_rel(grace_div)
    grace_by_msv = {
        (m_gr, 1, 1): {
            rel_gr: [
                _MeasureGraceNote(
                    measure=m_gr,
                    onset_div=rel_gr,
                    global_onset_div=grace_div,
                    onset_sec=1.5,
                    pitch=71,
                    step="B",
                    alter=0,
                    octave=4,
                    staff=1,
                    voice=1,
                    order_idx=3,
                )
            ]
        }
    }
    raw_tups = _native.musicxml_build_reconciled_qnotes_for_layout(
        dict(recs), dict(grace_by_msv), layout, [], list(sr.notes)
    )
    reconciled = _build_reconciled_qnotes_for_layout(recs, grace_by_msv, layout, source_notes=sr.notes)
    assert len(reconciled) == len(raw_tups) == 5

    by_id = {qn.note_id: qn for qn in reconciled}
    assert by_id["n_norm"].is_grace is False
    assert by_id["n_ped"].is_grace is False
    assert by_id["n_stac"].is_grace is False
    assert by_id["n_grace"].is_grace is True
    assert by_id["n_after"].is_grace is False

    for qn, (_a, b) in zip(reconciled, raw_tups):
        assert qn.is_grace is bool(b[7])
        assert qn.under_pedal is bool(b[9])

    # Guard against tuple index shift: b[8] (is_staccato) MUST NOT leak into under_pedal (b[9]).
    def _fake_native_qnotes(*_args, **_kwargs):
        return [
            (
                ("stac_only", 60, 0.0, 0.2, 80, 0.0, 0.25, 0.0, 0.25, 1),
                (0.0, 4, 1, 1, "C", 0, 4, False, True, False),
            ),
            (
                ("ped_only", 64, 0.5, 1.0, 80, 1.0, 1.0, 1.0, 1.0, 1),
                (1.0, 4, 1, 1, "E", 0, 4, False, False, True),
            ),
            (
                ("grace_ped", 67, 1.0, 1.0, 80, 2.0, 0.0, 2.0, 0.0, 1),
                (2.0, 1, 1, 1, "G", 0, 4, True, False, True),
            ),
        ]

    monkeypatch.setattr(_native, "musicxml_build_reconciled_qnotes_for_layout", _fake_native_qnotes)
    packed = _build_reconciled_qnotes_for_layout({}, {}, layout)
    assert [(q.note_id, q.is_grace, q.under_pedal) for q in packed] == [
        ("stac_only", False, False),
        ("ped_only", False, True),
        ("grace_ped", True, True),
    ]

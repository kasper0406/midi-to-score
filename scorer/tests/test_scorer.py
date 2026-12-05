"""Unit and integration tests for the Milestone 1 symbolic scoring pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from scorer.beats import estimate_beats_and_metre
from scorer.musicxml import export_musicxml, validate_musicxml
from scorer.muster import compute_muster_metrics
from scorer.pipeline import score_piece
from scorer.pitch import estimate_key_signature, spell_pitches_ps13
from scorer.staff import assign_staves
from scorer.types import NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, TimeSignature


def _make_metronomic_4_4_piece(bpm: float = 100.0, num_bars: int = 12, with_pedal: bool = False):
    """Synthesize a clean 4/4 C-major piano piece with bass downbeats, chords, and melody."""
    ibi = 60.0 / bpm
    notes = []
    pedals = []
    nid = 0
    chord_prog = [
        (48, [60, 64, 67]),  # C
        (45, [60, 64, 69]),  # Am
        (41, [60, 65, 69]),  # F
        (43, [59, 62, 67]),  # G
    ]
    for bar in range(num_bars):
        bass, triad = chord_prog[bar % len(chord_prog)]
        t_bar = 0.5 + bar * 4.0 * ibi
        if with_pedal:
            pedals.append(PedalInterval(t_bar, t_bar + 3.9 * ibi, 1.0))
        # Downbeat bass whole/half note + strong beat 3 bass octave
        for beat in range(4):
            t = t_bar + beat * ibi
            if beat == 0:
                dur = 3.9 * ibi if with_pedal else 1.8 * ibi
                notes.append(NoteEvent(t, t + dur, bass, 92, f"n{nid}"))
                nid += 1
                for p in triad:
                    d2 = (3.9 - beat) * ibi if with_pedal else 0.9 * ibi
                    notes.append(NoteEvent(t, t + d2, p, 84, f"n{nid}"))
                    nid += 1
            elif beat == 2:
                dur = 1.9 * ibi if with_pedal else 1.8 * ibi
                notes.append(NoteEvent(t, t + dur, bass + 12, 82, f"n{nid}"))
                nid += 1
                notes.append(NoteEvent(t, t + (1.9 * ibi if with_pedal else 0.9 * ibi), triad[2], 78, f"n{nid}"))
                nid += 1
            else:
                # Eighth-note right-hand melody on weak beats
                for sub in (0.0, 0.5):
                    tsub = t + sub * ibi
                    p = triad[int(sub * 2) % len(triad)] + 12
                    dur = (3.9 - (beat + sub)) * ibi if with_pedal else 0.45 * ibi
                    notes.append(NoteEvent(tsub, tsub + dur, p, 68, f"n{nid}"))
                    nid += 1
    return notes, pedals, ibi


def test_time_signature_properties():
    ts44 = TimeSignature.parse("4/4")
    assert ts44.beats_per_bar == 4
    assert ts44.quarters_per_beat == 1.0
    assert not ts44.is_compound

    ts68 = TimeSignature.parse("6/8")
    assert ts68.beats_per_bar == 2
    assert ts68.quarters_per_beat == 1.5
    assert ts68.is_compound

    ts98 = TimeSignature.parse("9/8")
    assert ts98.beats_per_bar == 3
    assert ts98.quarters_per_beat == 1.5
    assert ts98.is_compound


def test_beats_and_metre_on_synthetic_4_4():
    notes, pedals, ibi = _make_metronomic_4_4_piece(bpm=100.0, num_bars=12, with_pedal=False)
    grid = estimate_beats_and_metre(notes, pedals)
    assert abs(grid.tempo_bpm_median - 100.0) < 5.0
    assert grid.time_signature.beats_per_bar in (2, 4)
    assert len(grid.beats_sec) >= 40


def test_beats_and_metre_on_synthetic_3_4():
    bpm = 108.0
    ibi = 60.0 / bpm
    notes = []
    nid = 0
    for bar in range(16):
        t0 = 0.4 + bar * 3.0 * ibi
        bass = 48 if bar % 2 == 0 else 43
        notes.append(NoteEvent(t0, t0 + 0.9 * ibi, bass, 95, f"n{nid}"))
        nid += 1
        notes.append(NoteEvent(t0, t0 + 0.9 * ibi, 72, 88, f"n{nid}"))
        nid += 1
        for b in (1, 2):
            tb = t0 + b * ibi
            for p in (60, 64, 67):
                notes.append(NoteEvent(tb, tb + 0.7 * ibi, p, 64, f"n{nid}"))
                nid += 1
    grid = estimate_beats_and_metre(notes, [])
    assert abs(grid.tempo_bpm_median - bpm) < 6.0
    assert grid.time_signature == TimeSignature(3, 4)


def test_beats_and_metre_on_synthetic_6_8():
    # 6/8 at 80 dotted-quarter BPM (2 beats/bar, 3 eighths per beat)
    ibi = 60.0 / 80.0
    eighth = ibi / 3.0
    notes = []
    nid = 0
    for bar in range(16):
        t0 = 0.5 + bar * 2.0 * ibi
        bass = 48 if bar % 2 == 0 else 43
        for beat in (0, 1):
            tb = t0 + beat * ibi
            if beat == 0:
                notes.append(NoteEvent(tb, tb + 2.8 * eighth, bass, 96, f"n{nid}"))
                nid += 1
            else:
                notes.append(NoteEvent(tb, tb + 2.8 * eighth, bass + 7, 80, f"n{nid}"))
                nid += 1
            for k, p in enumerate((64, 67, 72)):
                tk = tb + k * eighth
                notes.append(NoteEvent(tk, tk + 0.9 * eighth, p, 78 if k == 0 else 62, f"n{nid}"))
                nid += 1
    grid = estimate_beats_and_metre(notes, [])
    assert grid.time_signature == TimeSignature(6, 8)
    assert abs(grid.tempo_bpm_median - 80.0) < 6.0


def test_key_and_ps13_spelling():
    # D-flat major scale (5 flats: Db Eb F Gb Ab Bb C)
    db_major = [61, 63, 65, 66, 68, 70, 72, 73] * 4
    notes = [NoteEvent(i * 0.4, i * 0.4 + 0.35, p, 72, f"n{i}") for i, p in enumerate(db_major)]
    fifths, mode = estimate_key_signature(notes)
    assert fifths == -5
    assert mode == "major"
    spelled = spell_pitches_ps13(db_major[:8], key_fifths=fifths)
    names = [(s, a) for s, a, _ in spelled]
    assert names == [("D", -1), ("E", -1), ("F", 0), ("G", -1), ("A", -1), ("B", -1), ("C", 0), ("D", -1)]


def test_staff_separation_wide_chords():
    notes = [
        NoteEvent(0.0, 0.5, 43, 80, "n0"),  # G2 -> LH
        NoteEvent(0.0, 0.5, 50, 80, "n1"),  # D3 -> LH
        NoteEvent(0.0, 0.5, 67, 80, "n2"),  # G4 -> RH
        NoteEvent(0.0, 0.5, 71, 80, "n3"),  # B4 -> RH
        NoteEvent(0.5, 1.0, 48, 80, "n4"),  # C3 -> LH
        NoteEvent(0.5, 1.0, 64, 80, "n5"),  # E4 -> RH
    ]
    staves = assign_staves(notes)
    assert staves == [2, 2, 1, 1, 2, 1]


def test_pedal_aware_quantization_and_musicxml_roundtrip(tmp_path: Path):
    notes, pedals, _ = _make_metronomic_4_4_piece(bpm=100.0, num_bars=8, with_pedal=True)
    res = score_piece(notes, pedals, title="Test Pedal Piece", composer="Synthetic")

    # Under sustain pedal, weak-beat eighth notes should NOT be bloated into 2+ quarter notes
    melody_durs = [n.duration_quarter for n in res.notes if n.pitch >= 72]
    assert melody_durs
    assert sum(d <= 1.0 for d in melody_durs) / len(melody_durs) >= 0.85

    xml_path = tmp_path / "test_piece.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["partitura_notes"] > 0
    assert val["music21_note_or_chord_objs"] > 0


def test_muster_metrics_exact_and_scaled():
    refs = [
        ScoreNoteRef("s0", 60, 0.0, 1.0, 0.0, 1.0, 1, 1, "C", 0, 4, True),
        ScoreNoteRef("s1", 64, 1.0, 1.0, 1.0, 1.0, 1, 1, "E", 0, 4, False),
        ScoreNoteRef("s2", 67, 2.0, 2.0, 2.0, 2.0, 1, 1, "G", 0, 4, False),
    ]
    ests_exact = [
        QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 1, 1, 1, "C", 0, 4),
        QuantizedNote("n1", 64, 0.5, 1.0, 80, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 1, 1, 1, "E", 0, 4),
        QuantizedNote("n2", 67, 1.0, 2.0, 80, 2.0, 2.0, 2.0, 2.0, 1, 2.0, 1, 1, 1, "G", 0, 4),
    ]
    m0 = compute_muster_metrics(list(zip(ests_exact, refs)), num_ref_aligned_notes=3, num_est_notes=3)
    assert m0.mean_er == pytest.approx(0.0)
    assert m0.scale_err == pytest.approx(0.0)

    # Double-tempo version should get scale=0.5, scale_err=1.0, e_onset=0.0, e_offset=0.0
    ests_double = [
        QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 2.0, 0.0, 2.0, 1, 0.0, 1, 1, 1, "C", 0, 4),
        QuantizedNote("n1", 64, 0.5, 1.0, 80, 2.0, 2.0, 2.0, 2.0, 1, 2.0, 1, 1, 1, "E", 0, 4),
        QuantizedNote("n2", 67, 1.0, 2.0, 80, 4.0, 4.0, 4.0, 4.0, 2, 0.0, 1, 1, 1, "G", 0, 4),
    ]
    m2 = compute_muster_metrics(list(zip(ests_double, refs)), num_ref_aligned_notes=3, num_est_notes=3)
    assert m2.best_scale == pytest.approx(0.5)
    assert m2.scale_err == pytest.approx(1.0)
    assert m2.e_onset == pytest.approx(0.0)
    assert m2.e_offset == pytest.approx(0.0)


def test_muster_penalizes_broken_chord():
    refs = [
        ScoreNoteRef("s0", 60, 0.0, 1.0, 0.0, 1.0, 1, 1, "C", 0, 4, True),
        ScoreNoteRef("s1", 64, 0.0, 1.0, 0.0, 1.0, 1, 1, "E", 0, 4, True),
        ScoreNoteRef("s2", 67, 1.0, 1.0, 1.0, 1.0, 1, 1, "G", 0, 4, False),
    ]
    ests_broken = [
        QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 2, 1, 1, "C", 0, 4),
        QuantizedNote("n1", 64, 0.25, 0.75, 80, 0.5, 1.0, 0.5, 1.0, 1, 0.5, 2, 1, 1, "E", 0, 4),
        QuantizedNote("n2", 67, 0.75, 1.25, 80, 1.5, 1.0, 1.5, 1.0, 1, 1.5, 2, 1, 1, "G", 0, 4),
    ]
    m = compute_muster_metrics(list(zip(ests_broken, refs)), num_ref_aligned_notes=3, num_est_notes=3)
    assert m.e_onset > 0.0


def test_32nd_note_grid_is_reachable():
    from scorer.quantize import _choose_subdivisions_per_beat

    # Exact 32nd-note fractions within a single beat: 1/8, 3/8, 5/8, 7/8
    chosen = _choose_subdivisions_per_beat({0: [0.125, 0.375, 0.625, 0.875]}, num_beats=1, is_compound=False)
    assert chosen == [8]


def test_musicxml_balanced_pedal_and_ties_under_clamping(tmp_path: Path):
    from scorer.types import BeatGrid, PedalLine, ScoreResult

    grid = BeatGrid(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        downbeats_sec=[0.0, 2.0],
        downbeat_indices=[0, 4],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    # Note crossing barline (beat 3.0 -> 5.0) clamped by another note at beat 3.5 in the same voice
    notes = [
        QuantizedNote("n0", 60, 1.5, 2.5, 80, 3.0, 2.0, 3.0, 2.0, 1, 3.0, 2, 1, 1, "C", 0, 4),
        QuantizedNote("n1", 64, 1.75, 2.0, 80, 3.5, 0.5, 3.5, 0.5, 1, 3.5, 2, 1, 1, "E", 0, 4),
    ]
    # Pedal extending beyond the final barline
    pedals = [PedalLine(onset_beat=0.0, offset_beat=8.5, onset_quarter=0.0, offset_quarter=8.5)]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=pedals)

    xml_path = tmp_path / "clamped_pedal.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["partitura_notes"] == 2  # No phantom re-attack in measure 2 after clamping
    assert val["tie_starts"] == val["tie_stops"] == 0
    assert val["pedal_starts"] == val["pedal_stops"] == 1


def test_musicxml_mid_note_pedal_uses_offset(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.types import BeatGrid, PedalLine, ScoreResult

    grid = BeatGrid(
        beats_sec=[0.0, 0.5, 1.0, 1.5],
        downbeats_sec=[0.0],
        downbeat_indices=[0],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    # 2-quarter (48-div) bass note at beat 0 with pedal 0.5..1.5 quarters (divs 12..36) strictly inside it
    notes = [
        QuantizedNote("n0", 48, 0.0, 1.0, 80, 0.0, 2.0, 0.0, 2.0, 1, 0.0, 1, 2, 1, "C", 0, 3),
    ]
    pedals = [PedalLine(onset_beat=0.5, offset_beat=1.5, onset_quarter=0.5, offset_quarter=1.5)]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=pedals)

    xml_path = tmp_path / "mid_note_pedal.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["pedal_starts"] == val["pedal_stops"] == 1
    root = ET.parse(str(xml_path)).getroot()
    offsets = [int(el.text) for el in root.findall(".//direction/offset")]
    assert offsets == [12, 36]


def test_syncopated_pulse_dp_tracks_unplayed_beats():
    import numpy as np
    from scorer.beats import _track_beats_dp, build_onset_clusters

    # 120 BPM (0.5 s IBI) where every 8th beat is delayed off the grid by 0.22 s
    ibi = 0.5
    notes = []
    for k in range(32):
        t = 0.5 + k * ibi + (0.22 if (k % 8 == 7) else 0.0)
        p = 48 if (k % 4 == 0) else 64
        v = 96 if (k % 4 == 0) else 72
        notes.append(NoteEvent(t, t + 0.35, p, v, f"n{k}"))
    cl = build_onset_clusters(notes, [])
    beats, _, _ = _track_beats_dp(cl, 0.5)
    assert len(beats) >= 30
    assert abs(float(np.median(np.diff(beats))) - 0.5) < 0.03


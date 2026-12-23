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
    assert m0.mean_er_strict == pytest.approx(0.0)
    assert m0.scale_err == pytest.approx(0.0)

    # Double-tempo version should get scale=0.5, scale_err=1.0, e_onset=0.0, e_offset=0.0,
    # while mean_er_strict evaluates e_onset/e_offset at fixed scale=1.0 and is elevated.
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
    assert m2.mean_er_strict > m2.mean_er
    # At scale=1.0, both consecutive IOIs (2.0 vs 1.0) and all 3 durations (2/2/4 vs 1/1/2) fail
    # while missing/extra/hand/voice are all 0.0 -> 2/6
    assert m2.mean_er_strict == pytest.approx(2.0 / 6.0)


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


def _make_bar_qnotes(
    bar_0idx: int,
    pitches: list[int],
    *,
    bpm: float = 120.0,
    staff: int = 1,
    nid_prefix: str = "q",
) -> list[QuantizedNote]:
    """Synthesize a single 4/4 measure of quarter-note QuantizedNotes at `bar_0idx` (measure = bar_0idx + 1)."""
    ibi = 60.0 / bpm
    measure = bar_0idx + 1
    out: list[QuantizedNote] = []
    for i, p in enumerate(pitches):
        beat_in_m = float(i % 4)
        on_q = float(bar_0idx * 4) + beat_in_m
        on_s = on_q * ibi
        out.append(
            QuantizedNote(
                note_id=f"{nid_prefix}_{bar_0idx}_{i}",
                pitch=int(p),
                onset_sec=on_s,
                offset_sec=on_s + 0.9 * ibi,
                velocity=80,
                onset_beat=on_q,
                duration_beat=1.0,
                onset_quarter=on_q,
                duration_quarter=1.0,
                measure=measure,
                beat_in_measure=beat_in_m,
                subdivision=1,
                staff=staff,
                voice=1,
            )
        )
    return out


def _make_bar_beat_grid(bar_bpms: list[float], ts: TimeSignature = TimeSignature(4, 4)):
    """Build a synthetic BeatGrid where each bar `b` has exact beat BPM `bar_bpms[b]`."""
    import numpy as np
    from scorer.types import BeatGrid

    bpb = ts.beats_per_bar
    beats_sec: list[float] = []
    downbeat_indices: list[int] = []
    t = 0.0
    for bpm in bar_bpms:
        downbeat_indices.append(len(beats_sec))
        ibi = 60.0 / bpm
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    # Add closing terminal beat so the last bar has full `bpb` IBIs
    beats_sec.append(t)
    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64))
    med_bpm = float(60.0 / np.median(ibis))
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in downbeat_indices],
        downbeat_indices=downbeat_indices,
        time_signature=ts,
        pickup_beats=0,
        tempo_bpm_median=med_bpm,
    )


def test_key_segments_sustained_modulation_c_to_e_and_accidentals(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.musicxml import estimate_tempo_segments
    from scorer.pitch import estimate_key_segments, key_fifths_for_notes
    from scorer.types import ScoreResult

    # 12 bars C major (C D E F G A B) -> 12 bars E major (E F# G# A B C# D#)
    c_maj_bar_a = [48, 60, 64, 67, 65, 69, 62, 71]  # C3 + C E G F A D B
    c_maj_bar_b = [43, 59, 62, 67, 60, 64, 65, 67]  # G2 + B D G C E F G
    e_maj_bar_a = [52, 64, 68, 71, 66, 69, 61, 63]  # E3 + E G# B F# A C# D#
    e_maj_bar_b = [47, 63, 66, 71, 64, 68, 61, 64]  # B2 + D# F# B E G# C# E

    qnotes: list[QuantizedNote] = []
    for b in range(12):
        qnotes.extend(_make_bar_qnotes(b, c_maj_bar_a if b % 2 == 0 else c_maj_bar_b))
    for b in range(12, 24):
        if b == 13:
            # Measure 14 (inside E major): include explicit F natural (65) to verify <accidental>natural</accidental>
            qnotes.extend(_make_bar_qnotes(b, [64, 66, 65, 68]))  # E4, F#4, F4, G#4
        else:
            qnotes.extend(_make_bar_qnotes(b, e_maj_bar_a if b % 2 == 0 else e_maj_bar_b))

    key_segs = estimate_key_segments(qnotes, initial_key=(0, "major"))
    assert len(key_segs) == 2
    assert key_segs[0] == (0, 12, 0, "major")
    assert key_segs[1] == (12, 24, 4, "major")

    note_kfs = key_fifths_for_notes(qnotes, key_segs, default_fifths=0)
    spellings = spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=0, note_key_fifths=note_kfs)
    for qn, (st, al, oc) in zip(qnotes, spellings):
        qn.step, qn.alter, qn.octave = st, al, oc
    # Force exact F natural spelling on the chromatic note in measure 14 (pitch 65)
    for qn in qnotes:
        if qn.measure == 14 and qn.pitch == 65:
            qn.step, qn.alter, qn.octave = "F", 0, 4

    grid = _make_bar_beat_grid([120.0] * 24)
    tempo_segs = estimate_tempo_segments(grid)
    res = ScoreResult(
        beat_grid=grid,
        key_fifths=key_segs[0][2],
        key_mode=key_segs[0][3],
        notes=qnotes,
        pedal_lines=[],
        title="C to E Modulation",
        metadata={"key_segments": key_segs, "tempo_segments": tempo_segs},
    )

    xml_path = tmp_path / "c_to_e_mod.musicxml"
    from scorer.repeats import RepeatConfig
    export_musicxml(res, xml_path, repeat_config=RepeatConfig(min_bars=9999))
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    measures = {int(m.attrib["number"]): m for m in root.findall(".//measure")}
    key_measures = {
        num: int(m.find("./attributes/key/fifths").text)
        for num, m in measures.items()
        if m.find("./attributes/key/fifths") is not None
    }
    assert key_measures == {1: 0, 13: 4}

    # Measure 13 (E major): all notes are diatonic to E major -> zero printed <accidental> elements!
    m13_accs = [el.text for el in measures[13].findall(".//note/accidental")]
    assert m13_accs == []

    # Measure 14 (E major): F#4 has no accidental, F natural MUST have <accidental>natural</accidental>!
    m14_notes = [n for n in measures[14].findall("./note") if n.find("pitch") is not None]
    f_nat_accs = [
        (n.find("accidental").text if n.find("accidental") is not None else None)
        for n in m14_notes
        if n.find("pitch/step").text == "F" and n.find("pitch/alter") is None
    ]
    f_sharp_accs = [
        (n.find("accidental").text if n.find("accidental") is not None else None)
        for n in m14_notes
        if n.find("pitch/step").text == "F"
        and n.find("pitch/alter") is not None
        and int(n.find("pitch/alter").text) == 1
    ]
    assert f_nat_accs == ["natural"]
    assert f_sharp_accs == [None]


def test_key_segments_ignores_brief_tonicization():
    from scorer.pitch import estimate_key_segments

    c_bar = [48, 60, 64, 67, 65, 69, 62, 71]
    e_bar = [52, 64, 68, 71, 66, 69, 61, 63]
    qnotes: list[QuantizedNote] = []
    for b in range(24):
        # 2-bar chromatic tonicization to E major in bars 10-11 (0-based 9-10)
        qnotes.extend(_make_bar_qnotes(b, e_bar if b in (9, 10) else c_bar))

    segs = estimate_key_segments(qnotes, initial_key=(0, "major"))
    assert segs == [(0, 24, 0, "major")]


def test_key_segments_relative_and_enharmonic_no_redundant_change(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.pitch import estimate_key_segments
    from scorer.types import ScoreResult

    # 1. C major (12 bars) -> A minor (12 bars): same fifths=0 -> must NOT emit redundant <key>
    c_bar = [48, 60, 64, 67, 65, 69, 62, 71]
    am_bar = [45, 57, 60, 64, 62, 65, 69, 64]
    qnotes: list[QuantizedNote] = []
    for b in range(24):
        qnotes.extend(_make_bar_qnotes(b, c_bar if b < 12 else am_bar))

    segs = estimate_key_segments(qnotes, initial_key=(0, "major"))
    assert len(segs) == 1
    assert segs[0][2] == 0

    grid = _make_bar_beat_grid([120.0] * 24)
    res = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=[],
        metadata={"key_segments": [(0, 12, 0, "major"), (12, 24, 0, "minor")]},
    )
    xml_path = tmp_path / "rel_minor.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    root = ET.parse(str(xml_path)).getroot()
    # Even if metadata explicitly lists C major -> A minor (same fifths=0), XML emits only 1 <key>
    assert len(root.findall(".//measure/attributes/key")) == 1

    # 2. Enharmonic relative: F# major (+6) -> Eb minor (-6), same sig_class=6 -> 1 segment!
    fsharp_bar = [54, 66, 70, 73, 68, 71, 61, 65]  # F# G# A# B C# D# E#
    ebmin_bar = [51, 63, 66, 70, 65, 68, 71, 63]   # Eb F Gb Ab Bb Cb Db
    qnotes_enh: list[QuantizedNote] = []
    for b in range(24):
        qnotes_enh.extend(_make_bar_qnotes(b, fsharp_bar if b < 12 else ebmin_bar))
    segs_enh = estimate_key_segments(qnotes_enh, initial_key=(6, "major"))
    assert len(segs_enh) == 1
    assert segs_enh[0][2] == 6


def test_tempo_segments_sustained_shift_vs_rubato_and_fermata(tmp_path: Path):
    import math
    import xml.etree.ElementTree as ET
    from scorer.musicxml import estimate_tempo_segments
    from scorer.types import ScoreResult

    # 1. Sustained shift: 8 bars @ 60 BPM -> 8 bars @ 120 BPM
    grid_shift = _make_bar_beat_grid([60.0] * 8 + [120.0] * 8)
    tsegs = estimate_tempo_segments(grid_shift)
    assert len(tsegs) == 2
    assert tsegs[0][0] == 0 and tsegs[0][1] == 8 and abs(tsegs[0][2] - 60.0) < 1.0
    assert tsegs[1][0] == 8 and tsegs[1][1] == 16 and abs(tsegs[1][2] - 120.0) < 1.0

    qnotes = [qn for b in range(16) for qn in _make_bar_qnotes(b, [60, 64, 67, 72])]
    res = ScoreResult(
        beat_grid=grid_shift,
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=[],
        metadata={"tempo_segments": tsegs},
    )
    xml_path = tmp_path / "tempo_shift.musicxml"
    from scorer.repeats import RepeatConfig
    export_musicxml(res, xml_path, repeat_config=RepeatConfig(min_bars=9999))
    val = validate_musicxml(xml_path)
    assert val["valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    met_by_m = {}
    for m in root.findall(".//measure"):
        num = int(m.attrib["number"])
        met = m.find("./direction/direction-type/metronome/per-minute")
        snd = m.find("./direction/sound")
        if met is not None:
            met_by_m[num] = (int(met.text), snd.attrib["tempo"])
    assert met_by_m == {1: (60, "60"), 9: (120, "120")}

    # 2. Expressive +/-10% rubato (fast alternating AND slow sinusoidal) -> ONLY 1 metronome mark!
    rubato_fast = [100.0 * (1.10 if b % 2 == 0 else 0.90) for b in range(16)]
    assert len(estimate_tempo_segments(_make_bar_beat_grid(rubato_fast))) == 1

    rubato_slow = [100.0 * (1.0 + 0.10 * math.sin(2.0 * math.pi * b / 16.0)) for b in range(16)]
    grid_rub = _make_bar_beat_grid(rubato_slow)
    tsegs_rub = estimate_tempo_segments(grid_rub)
    assert len(tsegs_rub) == 1
    res_rub = ScoreResult(
        beat_grid=grid_rub,
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=[],
        metadata={"tempo_segments": tsegs_rub},
    )
    xml_rub = tmp_path / "rubato.musicxml"
    export_musicxml(res_rub, xml_rub)
    root_rub = ET.parse(str(xml_rub)).getroot()
    assert len(root_rub.findall(".//direction/direction-type/metronome")) == 1

    # 3. Single-bar fermata (bar 6 at half speed = 50 BPM inside 100 BPM) -> ONLY 1 segment!
    fermata_bpms = [100.0] * 16
    fermata_bpms[5] = 50.0
    assert len(estimate_tempo_segments(_make_bar_beat_grid(fermata_bpms))) == 1


def test_simultaneous_key_time_tempo_change_merged_attributes(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.types import ScoreResult

    # Bars 0..7 (measures 1..8): 4/4, C major (0), 80 BPM
    # Bars 8..15 (measures 9..16): 6/8, E major (+4), 120 dotted-quarter BPM (sound tempo = 180)
    grid = _make_bar_beat_grid([80.0] * 8 + [120.0] * 8, ts=TimeSignature(4, 4))
    qnotes: list[QuantizedNote] = []
    # 8 bars of 4/4 = 32 quarters, then 8 bars of 6/8 = 24 quarters (total 56 quarters)
    for b in range(8):
        on_q = float(b * 4)
        qnotes.append(
            QuantizedNote(f"a{b}", 60, on_q * 0.75, (on_q + 1.0) * 0.75, 80, on_q, 1.0, on_q, 1.0, b + 1, 0.0, 1, 1, 1, "C", 0, 4)
        )
    for b in range(8):
        on_q = 32.0 + float(b * 3)
        qnotes.append(
            QuantizedNote(f"b{b}", 66, on_q * 0.5, (on_q + 1.5) * 0.5, 80, on_q, 1.0, on_q, 1.5, 9 + b, 0.0, 1, 1, 1, "F", 1, 4)
        )

    res = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=[],
        metadata={
            "metre_segments": [(0, 8, TimeSignature(4, 4)), (8, 16, TimeSignature(6, 8))],
            "key_segments": [(0, 8, 0, "major"), (8, 16, 4, "major")],
            "tempo_segments": [(0, 8, 80.0), (8, 16, 120.0)],
        },
    )
    xml_path = tmp_path / "simultaneous_changes.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m9 = root.find("./part/measure[@number='9']")
    assert m9 is not None
    attrs_list = m9.findall("attributes")
    assert len(attrs_list) == 1
    attr_tags = [child.tag for child in attrs_list[0]]
    assert attr_tags == ["key", "time"]  # MusicXML 3.1 DTD: <key> MUST precede <time>
    assert int(attrs_list[0].find("key/fifths").text) == 4
    assert int(attrs_list[0].find("time/beats").text) == 6
    assert int(attrs_list[0].find("time/beat-type").text) == 8

    # <attributes> precedes <direction> precedes <note>
    m9_tags = [child.tag for child in m9]
    assert m9_tags.index("attributes") < m9_tags.index("direction") < m9_tags.index("note")

    met = m9.find("direction/direction-type/metronome")
    assert met.find("beat-unit").text == "quarter"
    assert met.find("beat-unit-dot") is not None
    assert int(met.find("per-minute").text) == 120
    assert m9.find("direction/sound").attrib["tempo"] == "180"

    # F#4 in measure 9 (E major) must NOT emit a sharp accidental
    m9_fsharp = m9.find("note")
    assert m9_fsharp.find("accidental") is None


def test_musicxml_chromatic_tie_and_simultaneous_cross_relation_accidentals(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.types import ScoreResult

    grid = _make_bar_beat_grid([120.0] * 3, ts=TimeSignature(4, 4))
    notes = [
        # Measure 1 beat 4 (q=3.0 -> 5.0): F#4 tied across barline into measure 2 beat 1
        QuantizedNote("t0", 66, 1.5, 2.5, 80, 3.0, 2.0, 3.0, 2.0, 1, 3.0, 1, 1, 1, "F", 1, 4),
        # Measure 2 beat 3 (q=6.0 -> 7.0): fresh F#4 re-attack -> MUST print sharp!
        QuantizedNote("t1", 66, 3.0, 3.5, 80, 6.0, 1.0, 6.0, 1.0, 2, 2.0, 1, 1, 1, "F", 1, 4),
        # Measure 3 beat 1 (q=8.0 -> 9.0): simultaneous F#4 (voice 1) and F natural 4 (voice 2) on staff 1
        QuantizedNote("x0", 66, 4.0, 4.5, 80, 8.0, 1.0, 8.0, 1.0, 3, 0.0, 1, 1, 1, "F", 1, 4),
        QuantizedNote("x1", 65, 4.0, 4.5, 80, 8.0, 1.0, 8.0, 1.0, 3, 0.0, 1, 1, 2, "F", 0, 4),
        # Measure 3 beat 2 (q=9.0 -> 10.0): fresh F natural 4 -> MUST print natural to clear ambiguity!
        QuantizedNote("x2", 65, 4.5, 5.0, 80, 9.0, 1.0, 9.0, 1.0, 3, 1.0, 1, 1, 1, "F", 0, 4),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "tie_and_cross_rel.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    m2 = root.find("./part/measure[@number='2']")
    m2_pitched = [n for n in m2.findall("note") if n.find("pitch") is not None]
    assert len(m2_pitched) == 2
    # Tied continuation omits <accidental>; fresh re-attack emits <accidental>sharp</accidental>
    assert m2_pitched[0].find("tie[@type='stop']") is not None
    assert m2_pitched[0].find("accidental") is None
    assert m2_pitched[1].find("accidental").text == "sharp"

    m3 = root.find("./part/measure[@number='3']")
    m3_v1 = [n for n in m3.findall("note") if n.find("pitch") is not None and n.find("voice").text == "1"]
    m3_v2 = [n for n in m3.findall("note") if n.find("pitch") is not None and n.find("voice").text == "2"]
    assert m3_v1[0].find("accidental").text == "sharp"
    assert m3_v2[0].find("accidental").text == "natural"
    assert m3_v1[1].find("accidental").text == "natural"


def test_musicxml_metronome_beat_unit_pulse_interpretations(tmp_path: Path):
    import xml.etree.ElementTree as ET
    from scorer.types import ScoreResult

    # Test 3/8-in-1 (dotted quarter, qpb=1.5), 3/8-in-3 (eighth, qpb=0.5), 2/2 (half, qpb=2.0), 6/4 (dotted half, qpb=3.0)
    cases = [
        (TimeSignature(3, 8), 1.5, 60.0, "quarter", True, "90"),
        (TimeSignature(3, 8), 0.5, 180.0, "eighth", False, "90"),
        (TimeSignature(2, 2), 2.0, 80.0, "half", False, "160"),
        (TimeSignature(6, 4), 3.0, 50.0, "half", True, "150"),
    ]
    for idx, (ts, qpb, bpm, exp_unit, exp_dot, exp_sound) in enumerate(cases):
        grid = _make_bar_beat_grid([bpm] * 2, ts=ts)
        notes = [
            QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 1.0, 0.0, min(1.0, ts.quarters_per_bar), 1, 0.0, 1, 1, 1, "C", 0, 4)
        ]
        res = ScoreResult(
            beat_grid=grid,
            key_fifths=0,
            key_mode="major",
            notes=notes,
            pedal_lines=[],
            metadata={
                "metre_segments": [(0, 2, ts)],
                "metre_qpb_segments": [(0, 2, qpb)],
                "tempo_segments": [(0, 2, bpm)],
            },
        )
        xml_path = tmp_path / f"pulse_{idx}.musicxml"
        export_musicxml(res, xml_path)
        val = validate_musicxml(xml_path)
        assert val["valid"] is True
        root = ET.parse(str(xml_path)).getroot()
        met = root.find("./part/measure[@number='1']/direction/direction-type/metronome")
        assert met.find("beat-unit").text == exp_unit
        assert (met.find("beat-unit-dot") is not None) == exp_dot
        assert int(met.find("per-minute").text) == int(round(bpm))
        assert root.find("./part/measure[@number='1']/direction/sound").attrib["tempo"] == exp_sound


def test_tempo_segments_mixed_metre_no_drift_and_fast_scaling(tmp_path: Path):
    import time
    import xml.etree.ElementTree as ET
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.musicxml import build_musicxml_tree, estimate_tempo_segments
    from scorer.types import ScoreResult

    def _build_mixed(is_68_flags: list[bool], beat_bpms: list[float]) -> BeatGridV2:
        beats: list[float] = []
        dbs: list[int] = []
        segs: list[MetreSegment] = []
        t = 0.0
        for b, (is68, bpm) in enumerate(zip(is_68_flags, beat_bpms)):
            dbs.append(len(beats))
            segs.append(MetreSegment(b, b + 1, 3 if is68 else 2, 3 if is68 else 0, 1.5 if is68 else 1.0))
            for _ in range(2 if is68 else 4):
                beats.append(t)
                t += 60.0 / bpm
        beats.append(t)
        return BeatGridV2(beats, dbs, segs, tempo_bpm_median=beat_bpms[0])

    # 1. Alternating 4/4 and 6/8 at steady 120 beat-BPM -> beat BPM stays 120 (never 150/100!)
    g_alt = _build_mixed([False, True] * 6, [120.0] * 12)
    t_alt = estimate_tempo_segments(g_alt)
    assert all(abs(bpm - 120.0) < 1e-3 for _, _, bpm in t_alt)

    # 2. Constant 100 quarter-BPM across 4/4 (100 BPM) -> 6/8 (66.667 dotted-quarter BPM):
    #    <sound tempo> must stay "100" on both sections (no 100.5 double-rounding drift!)
    g_qconst = _build_mixed([False] * 8 + [True] * 8, [100.0] * 8 + [100.0 / 1.5] * 8)
    t_qconst = estimate_tempo_segments(g_qconst)
    q_last = g_qconst.beat_to_quarter(g_qconst.downbeat_indices[-1])
    note_last = QuantizedNote("last", 60, 0.0, 0.5, 80, float(g_qconst.downbeat_indices[-1]), 1.0, q_last, 1.0, 16, 0.0, 1, 1, 1)
    res_qc = ScoreResult(
        g_qconst.to_legacy_beat_grid(),
        0,
        "major",
        [note_last],
        [],
        metadata={
            "metre_segments": g_qconst.measure_time_signatures(),
            "metre_qpb_segments": [(s.start_bar, s.end_bar, s.quarters_per_beat) for s in g_qconst.metre_segments],
            "tempo_segments": t_qconst,
        },
    )
    tree_qc = build_musicxml_tree(res_qc)
    sound_by_m = {
        int(m.attrib["number"]): m.find("direction/sound").attrib["tempo"]
        for m in tree_qc.findall(".//measure")
        if m.find("direction/sound") is not None
    }
    assert sound_by_m == {1: "100", 9: "100"}

    # 3. Slow 3/8 counted in eighths (qpb=0.5) at 20 eighth-BPM -> <sound tempo="10"> (not clamped to 15!)
    grid_slow = _make_bar_beat_grid([20.0] * 2, ts=TimeSignature(3, 8))
    res_slow = ScoreResult(
        beat_grid=grid_slow,
        key_fifths=0,
        key_mode="major",
        notes=[QuantizedNote("n0", 60, 0.0, 0.5, 80, 0.0, 1.0, 0.0, 0.5, 1, 0.0, 1, 1, 1, "C", 0, 4)],
        pedal_lines=[],
        metadata={
            "metre_segments": [(0, 2, TimeSignature(3, 8))],
            "metre_qpb_segments": [(0, 2, 0.5)],
            "tempo_segments": [(0, 2, 20.0)],
        },
    )
    xml_slow = tmp_path / "slow_3_8.musicxml"
    export_musicxml(res_slow, xml_slow)
    assert validate_musicxml(xml_slow)["valid"] is True
    root_slow = ET.parse(str(xml_slow)).getroot()
    assert root_slow.find("./part/measure[@number='1']/direction/sound").attrib["tempo"] == "10"

    # 4. 5,000-bar constant-tempo grid runs in O(M) fast path (< 0.25s)
    grid_5k = _make_bar_beat_grid([120.0] * 5000)
    t0 = time.perf_counter()
    segs_5k = estimate_tempo_segments(grid_5k)
    elapsed = time.perf_counter() - t0
    assert segs_5k == [(0, 5000, grid_5k.tempo_bpm_median)]
    assert elapsed < 0.25


def _make_pickup_4_4_piece(bpm: float = 100.0, num_full_bars: int = 8, start_sec: float = 0.35):
    """Synthesize a clean 4/4 C-major piece starting with a 1-beat pickup (beat 4) at `start_sec`."""
    ibi = 60.0 / bpm
    notes: list[NoteEvent] = []
    nid = 0
    # 1-beat pickup: light right-hand melody note on beat 4 before measure 1 downbeat
    notes.append(NoteEvent(start_sec, start_sec + 0.85 * ibi, 67, 62, f"n{nid}"))
    nid += 1

    chord_prog = [
        (48, [60, 64, 67]),  # C
        (45, [60, 64, 69]),  # Am
        (41, [60, 65, 69]),  # F
        (43, [59, 62, 67]),  # G
    ]
    for bar in range(num_full_bars):
        bass, triad = chord_prog[bar % len(chord_prog)]
        t_bar = start_sec + (1.0 + bar * 4.0) * ibi
        for beat in range(4):
            t = t_bar + beat * ibi
            if beat == 0:
                notes.append(NoteEvent(t, t + 1.8 * ibi, bass, 96, f"n{nid}"))
                nid += 1
                for p in triad:
                    notes.append(NoteEvent(t, t + 0.9 * ibi, p, 86, f"n{nid}"))
                    nid += 1
            elif beat == 2:
                notes.append(NoteEvent(t, t + 1.8 * ibi, bass + 12, 82, f"n{nid}"))
                nid += 1
                notes.append(NoteEvent(t, t + 0.9 * ibi, triad[2], 78, f"n{nid}"))
                nid += 1
            else:
                for sub in (0.0, 0.5):
                    tsub = t + sub * ibi
                    p = triad[int(sub * 2) % len(triad)] + 12
                    notes.append(NoteEvent(tsub, tsub + 0.45 * ibi, p, 66, f"n{nid}"))
                    nid += 1
    return notes, ibi


def test_silence_trimming_helper_edge_cases():
    import math
    from scorer.silence import trim_performance_silence

    # Empty notes + stray pedals -> clean empty return
    tn, tp, off = trim_performance_silence([], [PedalInterval(1.0, 5.0, 1.0)])
    assert tn == [] and tp == [] and off == 0.0

    # Piece starting near 0 (0.1 s <= 0.35 s) -> trim_offset_sec == 0.0 exact no-op on notes
    near_notes = [NoteEvent(0.1, 0.6, 60, 80, "n0"), NoteEvent(0.6, 1.1, 64, 80, "n1")]
    near_peds = [PedalInterval(0.1, 1.0, 1.0), PedalInterval(10.0, 12.0, 1.0)]
    tn0, tp0, off0 = trim_performance_silence(near_notes, near_peds)
    assert off0 == 0.0
    assert tn0 == near_notes
    assert tp0 == [PedalInterval(0.1, 1.0, 1.0)]  # trailing stray pedal dropped!

    # NaN/+Inf offset, inverted offset, negative note onset & overlapping/zero-length clipped pedals
    edge_notes = [
        NoteEvent(-0.1, 0.4, 60, 80, "neg"),
        NoteEvent(0.5, float("nan"), 64, 80, "nan_off"),
        NoteEvent(0.7, float("inf"), 65, 80, "inf_off"),
        NoteEvent(1.0, 0.8, 67, 80, "inv_off"),
    ]
    edge_peds = [
        PedalInterval(-0.5, 0.2, 0.8),  # clipped on left to 0.0
        PedalInterval(1.2, 5.0, 0.9),   # clipped on right to 1.0 + 0.50 = 1.50
        PedalInterval(1.49995, 2.0, 1.0),  # clipped dur 5e-5 <= 1e-4 -> dropped
        PedalInterval(float("nan"), 1.0, 1.0),  # non-finite -> dropped
    ]
    tne, tpe, offe = trim_performance_silence(edge_notes, edge_peds)
    assert offe == 0.0
    assert len(tne) == 4
    assert all(math.isfinite(n.onset_sec) and math.isfinite(n.offset_sec) and n.offset_sec >= n.onset_sec for n in tne)
    assert tne[1].offset_sec == pytest.approx(0.6)
    assert tne[2].offset_sec == pytest.approx(0.8)
    assert tne[3].offset_sec == pytest.approx(1.0)
    assert tpe == [PedalInterval(0.0, 0.2, 0.8), PedalInterval(1.2, 1.5, 0.9)]

    # Single-note piece with NaN/+Inf offset must not crash M1 short-piece fallback
    res_nan = score_piece([NoteEvent(12.5, float("nan"), 60, 80, "solo_nan")], [])
    assert len(res_nan.notes) == 1
    assert math.isfinite(res_nan.notes[0].offset_sec)
    assert res_nan.notes[0].onset_sec == pytest.approx(12.5)
    assert res_nan.metadata["trim_offset_sec"] == pytest.approx(12.15)


def test_silence_trimming_m1_invariance_and_audio_sync(tmp_path: Path):
    base_notes, base_pedals, _ = _make_metronomic_4_4_piece(bpm=100.0, num_bars=8, with_pedal=True)
    # Shift clean clip so its earliest note starts at exact lead_margin_sec (0.35 s)
    clean_shift = 0.35 - min(n.onset_sec for n in base_notes)
    clean_notes = [
        NoteEvent(round(n.onset_sec + clean_shift, 9), round(n.offset_sec + clean_shift, 9), n.pitch, n.velocity, n.note_id)
        for n in base_notes
    ]
    clean_pedals = [
        PedalInterval(round(p.onset_sec + clean_shift, 9), round(p.offset_sec + clean_shift, 9), p.value)
        for p in base_pedals
    ]

    # Add 12.0 s leading silence + 15.0 s trailing silence + stray pedals at t=1.0 s and t=45.0 s
    lead_pad = 12.0
    padded_notes = [
        NoteEvent(n.onset_sec + lead_pad, n.offset_sec + lead_pad, n.pitch, n.velocity, n.note_id)
        for n in clean_notes
    ]
    padded_pedals = (
        [PedalInterval(1.0, 2.5, 1.0)]
        + [PedalInterval(p.onset_sec + lead_pad, p.offset_sec + lead_pad, p.value) for p in clean_pedals]
        + [PedalInterval(45.0, 47.0, 1.0)]
    )

    res_clean = score_piece(clean_notes, clean_pedals, title="Sync Test", composer="Unit")
    res_padded = score_piece(padded_notes, padded_pedals, title="Sync Test", composer="Unit")

    assert res_clean.metadata["trim_offset_sec"] == 0.0
    assert res_padded.metadata["trim_offset_sec"] == pytest.approx(lead_pad, abs=1e-9)

    # Identical musical score structure
    assert res_padded.beat_grid.time_signature == res_clean.beat_grid.time_signature
    assert res_padded.beat_grid.pickup_beats == res_clean.beat_grid.pickup_beats
    assert res_padded.beat_grid.downbeat_indices == res_clean.beat_grid.downbeat_indices
    assert res_padded.key_fifths == res_clean.key_fifths
    assert res_padded.key_mode == res_clean.key_mode
    assert res_padded.pedal_lines == res_clean.pedal_lines
    assert len(res_padded.notes) == len(res_clean.notes)

    for nc, np_ in zip(res_clean.notes, res_padded.notes):
        assert (
            np_.note_id, np_.pitch, np_.measure, np_.beat_in_measure, np_.onset_beat,
            np_.duration_beat, np_.onset_quarter, np_.duration_quarter,
            np_.staff, np_.voice, np_.step, np_.alter, np_.octave,
        ) == (
            nc.note_id, nc.pitch, nc.measure, nc.beat_in_measure, nc.onset_beat,
            nc.duration_beat, nc.onset_quarter, nc.duration_quarter,
            nc.staff, nc.voice, nc.step, nc.alter, nc.octave,
        )
        # Exact +12.0 s audio-playback sync restored!
        assert np_.onset_sec == pytest.approx(nc.onset_sec + lead_pad, abs=1e-9)
        assert np_.offset_sec == pytest.approx(nc.offset_sec + lead_pad, abs=1e-9)

    assert len(res_padded.beat_grid.beats_sec) == len(res_clean.beat_grid.beats_sec)
    for bc, bp in zip(res_clean.beat_grid.beats_sec, res_padded.beat_grid.beats_sec):
        assert bp == pytest.approx(bc + lead_pad, abs=1e-9)
    for dc, dp in zip(res_clean.beat_grid.downbeats_sec, res_padded.beat_grid.downbeats_sec):
        assert dp == pytest.approx(dc + lead_pad, abs=1e-9)

    # Byte-identical MusicXML engraving
    xml_clean = tmp_path / "m1_clean.musicxml"
    xml_padded = tmp_path / "m1_padded.musicxml"
    export_musicxml(res_clean, xml_clean)
    export_musicxml(res_padded, xml_padded)
    assert xml_padded.read_text(encoding="utf-8") == xml_clean.read_text(encoding="utf-8")
    assert validate_musicxml(xml_padded)["valid"] is True


def test_silence_trimming_m1_preserves_pickup_anacrusis(tmp_path: Path):
    import xml.etree.ElementTree as ET

    lead_pad = 10.0
    notes, ibi = _make_pickup_4_4_piece(bpm=100.0, num_full_bars=10, start_sec=0.35 + lead_pad)
    res = score_piece(notes, [PedalInterval(0.5, 2.0, 1.0)], title="Pickup Test")

    assert res.metadata["trim_offset_sec"] == pytest.approx(lead_pad, abs=1e-9)
    assert res.beat_grid.time_signature == TimeSignature(4, 4)
    assert res.beat_grid.pickup_beats == 1
    assert res.notes[0].measure == 0
    assert res.notes[0].onset_sec == pytest.approx(0.35 + lead_pad, abs=1e-9)
    # First beat is the pickup at ~10.35 s; first downbeat is 1 beat later at ~10.35 + ibi
    assert res.beat_grid.beats_sec[0] == pytest.approx(0.35 + lead_pad, abs=0.05)
    assert res.beat_grid.downbeats_sec[0] == pytest.approx(0.35 + lead_pad + ibi, abs=0.05)

    xml_path = tmp_path / "m1_pickup.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    root = ET.parse(str(xml_path)).getroot()
    measures = root.findall("./part/measure")
    assert measures[0].attrib["number"] == "0"
    assert measures[0].attrib.get("implicit") == "yes"
    # Zero blank leading measures: measure 0 holds the pickup note directly!
    m0_pitched = [n for n in measures[0].findall("note") if n.find("pitch") is not None]
    assert len(m0_pitched) >= 1
    assert measures[1].attrib["number"] == "1"


def test_silence_trimming_m1_noop_and_empty_piece(tmp_path: Path):
    base_notes, _, _ = _make_metronomic_4_4_piece(bpm=100.0, num_bars=4, with_pedal=False)
    shift = 0.1 - min(n.onset_sec for n in base_notes)
    near_notes = [
        NoteEvent(n.onset_sec + shift, n.offset_sec + shift, n.pitch, n.velocity, n.note_id)
        for n in base_notes
    ]
    res_trim = score_piece(near_notes, [])
    assert res_trim.metadata["trim_offset_sec"] == 0.0

    # Empty note list returns a valid empty ScoreResult and exports valid MusicXML
    res_empty = score_piece([], [PedalInterval(1.0, 2.0, 1.0)], title="Empty")
    assert res_empty.notes == []
    assert res_empty.pedal_lines == []
    assert res_empty.beat_grid.beats_sec == []
    assert res_empty.metadata["trim_offset_sec"] == 0.0
    xml_empty = tmp_path / "m1_empty.musicxml"
    export_musicxml(res_empty, xml_empty)
    assert validate_musicxml(xml_empty)["valid"] is True


def test_late_chromatic_coda_key_guard_and_measure_map() -> None:
    """13-bar chromatic post-silence/non-silence coda preserves G# minor while build_measure_map stays consistent."""
    from scorer.musicxml import build_measure_map
    from scorer.pitch import estimate_key_segments

    # 48 bars in G# minor (+5: E F# G# A# B C# D# F##) followed by 13-bar 12-tone chromatic outro (m49..61)
    gsharp_pcs = [56, 61, 63, 66, 68, 70, 71, 75]
    notes_late: list[QuantizedNote] = []
    for m in range(1, 49):
        tb = (m - 1) * 4.0
        for bi, p in enumerate(gsharp_pcs):
            qn = QuantizedNote(
                f"gs_{m}_{bi}", p, tb * 0.5 + 0.25 * bi, tb * 0.5 + 0.25 * bi + 0.2,
                80, tb + 0.5 * bi, 0.5, tb + 0.5 * bi, 0.5, m, 0.5 * bi, 4, 1, 1,
            )
            notes_late.append(qn)
    # 13-bar chromatic noisy outro (all 12 pitch classes, slight A major bias but dia < 0.80)
    noisy_pcs = [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71]
    for idx_m, m in enumerate(range(50, 63)):
        tb = (m - 1) * 4.0
        for bi in range(12):
            qn = QuantizedNote(
                f"out_{m}_{bi}", noisy_pcs[(idx_m + bi) % 12],
                50.0 + tb * 0.5 + 0.2 * bi, 50.0 + tb * 0.5 + 0.2 * bi + 0.15,
                75, tb + 0.25 * bi, 0.25, tb + 0.25 * bi, 0.25, m, 0.25 * bi, 4, 1, 1,
            )
            notes_late.append(qn)

    # Both with silence break AND with silence_break_sec=0.0, G# minor (+5) stays intact.
    assert estimate_key_segments(notes_late, initial_key=(5, "minor"), num_bars=62) == [(0, 62, 5, "minor")]
    assert estimate_key_segments(notes_late, initial_key=(5, "minor"), num_bars=62, silence_break_sec=0.0) == [(0, 62, 5, "minor")]

    # Astra P2 #5: Rejecting a chromatic coda in DP preserves resolved[0] (C major) instead of initial_key (G major)
    c_maj_pcs = [60, 62, 64, 65, 67, 69, 71, 60]
    c_chr_notes: list[QuantizedNote] = []
    for m in range(1, 49):
        tb = (m - 1) * 4.0
        for bi, p in enumerate(c_maj_pcs):
            c_chr_notes.append(
                QuantizedNote(f"cm_{m}_{bi}", p, tb * 0.5 + 0.25 * bi, tb * 0.5 + 0.25 * bi + 0.2,
                              80, tb + 0.5 * bi, 0.5, tb + 0.5 * bi, 0.5, m, 0.5 * bi, 4, 1, 1)
            )
    for m in range(49, 62):
        tb = (m - 1) * 4.0
        for bi, p in enumerate(noisy_pcs + [61, 66, 68]):
            c_chr_notes.append(
                QuantizedNote(f"cc_{m}_{bi}", p, tb * 0.5 + 0.1 * bi, tb * 0.5 + 0.1 * bi + 0.08,
                              80, tb + 0.2 * bi, 0.2, tb + 0.2 * bi, 0.2, m, 0.2 * bi, 4, 1, 1)
            )
    assert estimate_key_segments(c_chr_notes, initial_key=(1, "major"), num_bars=61, silence_break_sec=0.0) == [
        (0, 61, 0, "major")
    ]

    # Purely diatonic uniform-scale 14-bar modulation (td = 2/7 = 0.286) IS accepted cleanly!
    diatonic_mod_notes: list[QuantizedNote] = []
    for m in range(1, 63):
        pcs_m = [60, 64, 67, 60, 65, 69, 67, 71] if m < 49 else [66, 68, 70, 71, 73, 75, 77]
        for j, p in enumerate(pcs_m):
            tq = float((m - 1) * 4) + j * 0.125
            diatonic_mod_notes.append(
                QuantizedNote(f"dm_{m}_{j}", p, tq, tq + 0.125, 80, tq, 0.125, tq, 0.125, m, j * 0.125, 4)
            )
    assert estimate_key_segments(diatonic_mod_notes, initial_key=(1, "major")) == [
        (0, 48, 0, "major"),
        (48, 62, 6, "major"),
    ]

    # build_measure_map on rule-based score_piece matches full bar timeline cleanly
    base_notes, base_peds, _ = _make_metronomic_4_4_piece(bpm=100.0, num_bars=4, with_pedal=False)
    res = score_piece(base_notes, base_peds)
    mmap = build_measure_map(res)
    assert len(mmap) >= 4
    assert mmap[0]["is_pickup"] is False and mmap[0]["measure"] == 1
    assert mmap[0]["start_sec"] <= res.notes[0].onset_sec + 0.1
    assert all(mmap[i]["end_beat"] == pytest.approx(mmap[i + 1]["start_beat"]) for i in range(len(mmap) - 1))






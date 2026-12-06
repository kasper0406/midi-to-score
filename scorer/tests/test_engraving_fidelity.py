"""Round-trip engraving fidelity tests for MusicXML 3.1 export and iOS runtime_config.json export.

Covers:
  1. Preserving unequal note durations at the same onset within the same voice (while keeping
     equal-duration simultaneous notes together as standard `<chord/>` elements).
  2. Emitting DTD-valid `<grace/>` notes (without `<duration>` and without advancing measure
     cursors) for `is_grace=True` notes (downbeat, mid-bar, grace chord, grace run, accidentals).
  3. Preserving explicit `BeatGridV2` bar boundaries (partial/irregular bars, pickups, and
     mid-piece metre/key/clef/tempo changes aligned to exact measure indices).
  4. Exporting strict JSON-serializable `runtime_config.json` in `export_trained_checkpoints()`.
"""

from __future__ import annotations

import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import music21
import numpy as np
import partitura as pt
import pytest
from flax import nnx

from scorer.m2.beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX, save_beat_metre_checkpoint
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.export_nnx import (
    RUNTIME_CONFIG_MODEL_VERSION,
    RUNTIME_CONFIG_SCHEMA_VERSION,
    export_trained_checkpoints,
)
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.train_model1 import save_nnx_checkpoint
from scorer.m2.train_model2 import save_model2_checkpoint
from scorer.m2.vocab import (
    M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
)
from scorer.musicxml import export_musicxml, validate_musicxml
from scorer.quantize import DIVISIONS_PER_QUARTER
from scorer.types import BeatGrid, QuantizedNote, ScoreResult, TimeSignature


def _simple_grid(num_bars: int = 2, ts: TimeSignature = TimeSignature(4, 4), bpm: float = 120.0) -> BeatGrid:
    bpb = ts.beats_per_bar
    ibi = 60.0 / bpm
    n_beats = num_bars * bpb
    beats_sec = [i * ibi for i in range(n_beats)]
    dbs = [b * bpb for b in range(num_bars)]
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in dbs],
        downbeat_indices=dbs,
        time_signature=ts,
        pickup_beats=0,
        tempo_bpm_median=bpm,
    )


def _qn(
    nid: str,
    pitch: int,
    on_q: float,
    dur_q: float,
    *,
    measure: int = 1,
    bib: float = 0.0,
    staff: int = 1,
    voice: int = 1,
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    is_grace: bool = False,
    onset_sec: float | None = None,
) -> QuantizedNote:
    t_on = float(on_q * 0.5) if onset_sec is None else float(onset_sec)
    t_off = t_on + max(0.02, float(dur_q) * 0.5)
    return QuantizedNote(
        note_id=nid,
        pitch=pitch,
        onset_sec=t_on,
        offset_sec=t_off,
        velocity=80,
        onset_beat=on_q,
        duration_beat=dur_q,
        onset_quarter=on_q,
        duration_quarter=dur_q,
        measure=measure,
        beat_in_measure=bib,
        subdivision=4,
        staff=staff,
        voice=voice,
        step=step,
        alter=alter,
        octave=octave,
        is_grace=is_grace,
    )


def _extract_partitura_notes(xml_path: Path) -> List[Tuple[int, float, float]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = pt.load_score(str(xml_path))
        na = pt.score.merge_parts(score).note_array()
    return sorted(
        (int(r["pitch"]), round(float(r["onset_quarter"]), 4), round(float(r["duration_quarter"]), 4))
        for r in na
    )


def _extract_music21_timed_notes(xml_path: Path) -> List[Tuple[int, float, float]]:
    """Extract `(midi_pitch, global_onset_quarter, total_sounding_quarter)` merging tied notes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = music21.converter.parse(str(xml_path))
        s_stripped = s.stripTies()
    out: List[Tuple[int, float, float]] = []
    for el in s_stripped.flatten().notes:
        if el.duration.isGrace:
            continue
        on_q = round(float(el.offset), 4)
        dur_q = round(float(el.quarterLength), 4)
        if isinstance(el, music21.chord.Chord):
            for p in el.pitches:
                out.append((int(p.midi), on_q, dur_q))
        else:
            out.append((int(el.pitch.midi), on_q, dur_q))
    return sorted(out)


def _voice_duration_sums_by_measure(root: ET.Element) -> Dict[int, Dict[str, int]]:
    """Sum `<duration>` per `(measure_number, voice)` across all timed notes/rests (grace notes add 0)."""
    sums: Dict[int, Dict[str, int]] = {}
    for m_el in root.findall("./part/measure"):
        m_num = int(m_el.attrib["number"])
        v_sums: Dict[str, int] = {}
        for n_el in m_el.findall("note"):
            if n_el.find("chord") is not None or n_el.find("grace") is not None:
                continue
            v_txt = n_el.findtext("voice", "1")
            dur = int(n_el.findtext("duration", "0"))
            v_sums[v_txt] = v_sums.get(v_txt, 0) + dur
        sums[m_num] = v_sums
    return sums


# ---------------------------------------------------------------------------
# 1. Unequal note durations at the same onset within the same voice
# ---------------------------------------------------------------------------
def test_unequal_chord_durations_same_onset_roundtrip(tmp_path: Path):
    """Voice 1 having C4 (2q) + E4 (1q) at beat 1 must preserve both durations cleanly."""
    grid = _simple_grid(num_bars=1)
    notes = [
        _qn("c4", 60, 0.0, 2.0, step="C", octave=4, staff=1, voice=1),
        _qn("e4", 64, 0.0, 1.0, step="E", octave=4, staff=1, voice=1),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "unequal_simple.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True

    expected = [(60, 0.0, 2.0), (64, 0.0, 1.0)]
    assert _extract_partitura_notes(xml_path) == expected
    assert _extract_music21_timed_notes(xml_path) == expected


def test_unequal_chord_durations_with_followup_equal_chord_and_barline_tie(tmp_path: Path):
    """Verify:
    - Beat 1: C4 (2q) + G4 (2q) stay together as a `<chord/>`, while E4 (1q) stays in voice 1
      so a follow-up F4 (1q) at beat 2 does NOT clamp the held C4+G4 half-note chord!
    - Beat 4 (onset 3.0): A4 (2q, ties across barline to measure 2) + D4 (1q) preserve both durations!
    """
    grid = _simple_grid(num_bars=2)
    notes = [
        _qn("c4", 60, 0.0, 2.0, measure=1, bib=0.0, step="C", octave=4, staff=1, voice=1),
        _qn("g4", 67, 0.0, 2.0, measure=1, bib=0.0, step="G", octave=4, staff=1, voice=1),
        _qn("e4", 64, 0.0, 1.0, measure=1, bib=0.0, step="E", octave=4, staff=1, voice=1),
        _qn("f4", 65, 1.0, 1.0, measure=1, bib=1.0, step="F", octave=4, staff=1, voice=1),
        _qn("a4", 69, 3.0, 2.0, measure=1, bib=3.0, step="A", octave=4, staff=1, voice=1),
        _qn("d4", 62, 3.0, 1.0, measure=1, bib=3.0, step="D", octave=4, staff=1, voice=1),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "unequal_complex.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["tie_starts"] == val["tie_stops"] == 1

    expected = [
        (60, 0.0, 2.0),
        (62, 3.0, 1.0),
        (64, 0.0, 1.0),
        (65, 1.0, 1.0),
        (67, 0.0, 2.0),
        (69, 3.0, 2.0),
    ]
    assert _extract_partitura_notes(xml_path) == expected
    assert _extract_music21_timed_notes(xml_path) == expected

    # Confirm C4 and G4 (equal 2q duration at onset 0) stayed together as a <chord/>!
    root = ET.parse(str(xml_path)).getroot()
    m1 = root.find("./part/measure[@number='1']")
    assert m1 is not None
    chord_notes = [n for n in m1.findall("note") if n.find("chord") is not None]
    assert len(chord_notes) == 1
    assert chord_notes[0].findtext("pitch/step") == "G"
    assert int(chord_notes[0].findtext("duration")) == 48


def test_unequal_five_simultaneous_durations_overflow_lane_no_collision(tmp_path: Path):
    """Even when 5 distinct durations start at beat 1 on staff 1, all 5 round-trip without colliding with staff 2."""
    grid = _simple_grid(num_bars=1)
    notes = [
        _qn("n1", 60, 0.0, 4.0, step="C", octave=4, staff=1, voice=1),
        _qn("n2", 62, 0.0, 3.0, step="D", octave=4, staff=1, voice=1),
        _qn("n3", 64, 0.0, 2.0, step="E", octave=4, staff=1, voice=1),
        _qn("n4", 65, 0.0, 1.0, step="F", octave=4, staff=1, voice=1),
        _qn("n5", 67, 0.0, 0.5, step="G", octave=4, staff=1, voice=1),
        _qn("lh", 48, 0.0, 4.0, step="C", octave=3, staff=2, voice=1),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "five_durations.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True

    expected = [
        (48, 0.0, 4.0),
        (60, 0.0, 4.0),
        (62, 0.0, 3.0),
        (64, 0.0, 2.0),
        (65, 0.0, 1.0),
        (67, 0.0, 0.5),
    ]
    assert _extract_partitura_notes(xml_path) == expected
    assert _extract_music21_timed_notes(xml_path) == expected

    # Verify staff 1 voices never collide with staff 2 voice 5
    root = ET.parse(str(xml_path)).getroot()
    s1_voices = {
        int(n.findtext("voice"))
        for n in root.findall(".//measure/note")
        if n.findtext("staff") == "1"
    }
    s2_voices = {
        int(n.findtext("voice"))
        for n in root.findall(".//measure/note")
        if n.findtext("staff") == "2"
    }
    assert s1_voices.isdisjoint(s2_voices)
    v_sums = _voice_duration_sums_by_measure(root)
    assert all(d == 4 * DIVISIONS_PER_QUARTER for d in v_sums[1].values())


# ---------------------------------------------------------------------------
# 2. Grace notes (`is_grace=True`) without `<duration>` or cursor advance
# ---------------------------------------------------------------------------
def test_grace_notes_downbeat_midbar_chord_run_and_accidentals(tmp_path: Path):
    """Grace notes emit `<grace/>`, omit `<duration>`, do not shift measure totals, and handle chords/runs/accidentals."""
    grid = _simple_grid(num_bars=2)
    notes = [
        # Measure 1 beat 1: single chromatic grace F#4 before principal G4 (half note)
        _qn("g_db", 66, 0.0, 0.125, measure=1, bib=0.0, step="F", alter=1, octave=4, is_grace=True, onset_sec=0.0),
        _qn("p1", 67, 0.0, 2.0, measure=1, bib=0.0, step="G", alter=0, octave=4, onset_sec=0.05),
        # Measure 1 beat 3: simultaneous grace chord (B3 + D4) before C4 (quarter) + F4 natural (quarter)
        _qn("g_ch1", 59, 2.0, 0.125, measure=1, bib=2.0, step="B", alter=0, octave=3, is_grace=True, onset_sec=1.0),
        _qn("g_ch2", 62, 2.0, 0.125, measure=1, bib=2.0, step="D", alter=0, octave=4, is_grace=True, onset_sec=1.005),
        _qn("p2", 60, 2.0, 1.0, measure=1, bib=2.0, step="C", alter=0, octave=4, onset_sec=1.05),
        _qn("p3", 65, 3.0, 1.0, measure=1, bib=3.0, step="F", alter=0, octave=4, onset_sec=1.5),
        # Measure 2 beat 1: sequential 2-note grace run (D#4 -> E4) before F4 (whole note)
        _qn("g_r1", 63, 4.0, 0.125, measure=2, bib=0.0, step="D", alter=1, octave=4, is_grace=True, onset_sec=1.90),
        _qn("g_r2", 64, 4.0, 0.125, measure=2, bib=0.0, step="E", alter=0, octave=4, is_grace=True, onset_sec=1.96),
        _qn("p4", 65, 4.0, 4.0, measure=2, bib=0.0, step="F", alter=0, octave=4, onset_sec=2.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "grace_notes.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    grace_els = [n for n in root.findall(".//measure/note") if n.find("grace") is not None]
    assert len(grace_els) == 5
    for g_el in grace_els:
        children = [c.tag for c in g_el]
        assert children[0] == "grace"
        assert "duration" not in children
        assert "pitch" in children
        assert "voice" in children
        assert "type" in children
        assert "staff" in children

    # Measure 1 F#4 grace note has sharp accidental, and subsequent F4 natural gets explicit natural!
    m1 = root.find("./part/measure[@number='1']")
    assert m1 is not None
    m1_f_notes = [n for n in m1.findall("note") if n.findtext("pitch/step") == "F"]
    assert len(m1_f_notes) == 2
    assert m1_f_notes[0].find("grace") is not None
    assert m1_f_notes[0].findtext("accidental") == "sharp"
    assert m1_f_notes[1].find("grace") is None
    assert m1_f_notes[1].findtext("accidental") == "natural"

    # Every voice in both measures still sums to exact 96 divisions (4 quarters)
    v_sums = _voice_duration_sums_by_measure(root)
    assert all(d == 96 for d in v_sums[1].values())
    assert all(d == 96 for d in v_sums[2].values())

    # Round-trip via music21: grace notes have isGrace=True & qlen=0, principal notes exact
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m21 = music21.converter.parse(str(xml_path))
    m21_grace_pitches = []
    for el in m21.flatten().notes:
        if el.duration.isGrace:
            assert el.quarterLength == 0.0
            if isinstance(el, music21.chord.Chord):
                m21_grace_pitches.extend(int(p.midi) for p in el.pitches)
            else:
                m21_grace_pitches.append(int(el.pitch.midi))
    assert sorted(m21_grace_pitches) == [59, 62, 63, 64, 66]
    assert _extract_music21_timed_notes(xml_path) == [
        (60, 2.0, 1.0),
        (65, 3.0, 1.0),
        (65, 4.0, 4.0),
        (67, 0.0, 2.0),
    ]

    # Round-trip via partitura: grace notes have duration_quarter == 0.0
    pt_notes = _extract_partitura_notes(xml_path)
    pt_grace = [(p, on) for p, on, dur in pt_notes if dur == 0.0]
    pt_timed = [(p, on, dur) for p, on, dur in pt_notes if dur > 0.0]
    assert sorted(pt_grace) == [(59, 2.0), (62, 2.0), (63, 4.0), (64, 4.0), (66, 0.0)]
    assert pt_timed == [
        (60, 2.0, 1.0),
        (65, 3.0, 1.0),
        (65, 4.0, 4.0),
        (67, 0.0, 2.0),
    ]


def test_grace_note_during_rest_isolated_voice_and_dtd_rejection(tmp_path: Path):
    """Grace note placed during a rest in an otherwise-empty voice exports validly, and validator rejects <grace><duration>."""
    grid = _simple_grid(num_bars=1)
    notes = [
        _qn("p1", 60, 0.0, 1.0, measure=1, bib=0.0, step="C", octave=4, staff=1, voice=1),
        _qn("g_rest", 64, 2.0, 0.125, measure=1, bib=2.0, step="E", octave=4, staff=1, voice=2, is_grace=True),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "grace_in_rest.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["notes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    v_sums = _voice_duration_sums_by_measure(root)
    assert v_sums[1] == {"1": 96, "2": 96, "5": 96}

    # Verify validate_musicxml rejects a malformed grace note containing <duration>
    bad_path = tmp_path / "bad_grace.musicxml"
    bad_xml = xml_path.read_text(encoding="utf-8").replace(
        "<grace slash=\"yes\" />",
        "<grace slash=\"yes\" /><duration>6</duration>",
        1,
    )
    bad_path.write_text(bad_xml, encoding="utf-8")
    bad_val = validate_musicxml(bad_path)
    assert bad_val["notes_dtd_valid"] is False
    assert bad_val["valid"] is False


# ---------------------------------------------------------------------------
# 3. Explicit BeatGridV2 bar boundaries (irregular/partial bars & pickups)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_legacy_grid", [False, True])
def test_irregular_partial_bar_boundaries_preserve_barlines_and_midpiece_changes(
    tmp_path: Path, use_legacy_grid: bool
):
    """Early downbeat after 3 pulses of 4/4 -> Measure 2 starts at exact quarter 3.0,
    and mid-piece key/clef/tempo changes at bar_0=1 land on Measure 2 at quarter 3.0."""
    # 3 pulses in bar 1 [0,1,2], 4 pulses in bar 2 [3,4,5,6], 4 pulses in bar 3 [7,8,9,10]
    beats_sec = [0.5 * i for i in range(11)]
    db_indices = [0, 3, 7]
    segs = [MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)]
    grid_v2 = BeatGridV2(beats_sec, db_indices, segs, pickup_beats=0, tempo_bpm_median=120.0)

    assert grid_v2.beat_to_quarter(3.0) == pytest.approx(3.0)
    assert grid_v2.beat_to_bar_and_beat(3.0)[:2] == (2, 0.0)

    notes = [
        # Measure 1 (3 quarters: 0..3): C4 (RH) + C3 (LH low bass)
        _qn("m1_rh", 60, 0.0, 3.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4),
        _qn("m1_lh", 48, 0.0, 3.0, measure=1, bib=0.0, staff=2, voice=1, step="C", octave=3),
        # Measure 2 (starts at quarter 3.0, 4 quarters: 3..7): F#4 (RH) + G#4 (LH high treble!)
        _qn("m2_rh", 66, 3.0, 4.0, measure=2, bib=0.0, staff=1, voice=1, step="F", alter=1, octave=4),
        _qn("m2_lh", 68, 3.0, 4.0, measure=2, bib=0.0, staff=2, voice=1, step="G", alter=1, octave=4),
        # Measure 3 (starts at quarter 7.0, 4 quarters: 7..11): G#4 (RH) + B4 (LH high treble)
        _qn("m3_rh", 68, 7.0, 4.0, measure=3, bib=0.0, staff=1, voice=1, step="G", alter=1, octave=4),
        _qn("m3_lh", 71, 7.0, 4.0, measure=3, bib=0.0, staff=2, voice=1, step="B", alter=0, octave=4),
    ]

    grid_for_res = grid_v2.to_legacy_beat_grid() if use_legacy_grid else grid_v2
    res = ScoreResult(
        beat_grid=grid_for_res,  # type: ignore[arg-type]
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={
            "metre_segments": grid_v2.measure_time_signatures(),
            "metre_qpb_segments": [(0, 3, 1.0)],
            "key_segments": [(0, 1, 0, "major"), (1, 3, 4, "major")],
            "tempo_segments": [(0, 1, 120.0), (1, 3, 150.0)],
            "clef_segments": {1: [(0, 3, "treble")], 2: [(0, 1, "bass"), (1, 3, "treble")]},
        },
    )
    xml_path = tmp_path / f"irregular_bar_{'legacy' if use_legacy_grid else 'v2'}.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    # Verify XML measure durations and exact placement of key/clef/tempo changes on Measure 2
    root = ET.parse(str(xml_path)).getroot()
    v_sums = _voice_duration_sums_by_measure(root)
    assert v_sums == {
        1: {"1": 72, "5": 72},
        2: {"1": 96, "5": 96},
        3: {"1": 96, "5": 96},
    }
    m2 = root.find("./part/measure[@number='2']")
    assert m2 is not None
    attrs2 = m2.find("attributes")
    assert attrs2 is not None
    assert [c.tag for c in attrs2] == ["key", "clef"]
    assert int(attrs2.findtext("key/fifths")) == 4
    assert attrs2.find("clef").attrib["number"] == "2"
    assert attrs2.findtext("clef/sign") == "G"
    assert m2.findtext("direction/direction-type/metronome/per-minute") == "150"
    # F#4 in E major (Measure 2) must NOT emit a redundant sharp accidental
    m2_rh_note = [n for n in m2.findall("note") if n.findtext("staff") == "1"][0]
    assert m2_rh_note.find("accidental") is None

    # Verify music21 measure offsets: Measure 1 at 0.0 (dur 3.0), Measure 2 at 3.0 (dur 4.0), Measure 3 at 7.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m21 = music21.converter.parse(str(xml_path))
    rh_measures = list(m21.parts[0].getElementsByClass(music21.stream.Measure))
    assert [(m.number, float(m.offset), float(m.duration.quarterLength)) for m in rh_measures] == [
        (1, 0.0, 3.0),
        (2, 3.0, 4.0),
        (3, 7.0, 4.0),
    ]
    assert _extract_music21_timed_notes(xml_path) == [
        (48, 0.0, 3.0),
        (60, 0.0, 3.0),
        (66, 3.0, 4.0),
        (68, 3.0, 4.0),
        (68, 7.0, 4.0),
        (71, 7.0, 4.0),
    ]


def test_pickup_plus_irregular_bar_plus_midpiece_metre_key_clef_tempo_change(tmp_path: Path):
    """Pickup (1q, implicit='yes') + irregular 3-pulse 4/4 bar 1 + normal 4/4 bar 2 + 6/8 bar 3 with key/clef/tempo change."""
    # Beat 0: pickup (1q)
    # Beats 1..3: bar 1 (irregular 3q in 4/4)
    # Beats 4..7: bar 2 (4q in 4/4)
    # Beats 8..9: bar 3 (2 dotted-quarter beats = 3q in 6/8)
    beats_sec = [0.5 * i for i in range(10)]
    db_indices = [1, 4, 8]
    segs = [
        MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(2, 3, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5),
    ]
    grid_v2 = BeatGridV2(beats_sec, db_indices, segs, pickup_beats=1, tempo_bpm_median=120.0)

    notes = [
        _qn("p0", 67, 0.0, 1.0, measure=0, bib=0.0, staff=1, voice=1, step="G", octave=4),
        _qn("m1", 60, 1.0, 3.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4),
        _qn("m2", 64, 4.0, 4.0, measure=2, bib=0.0, staff=1, voice=1, step="E", octave=4),
        _qn("m3_rh", 66, 8.0, 3.0, measure=3, bib=0.0, staff=1, voice=1, step="F", alter=1, octave=4),
        _qn("m3_lh", 69, 8.0, 3.0, measure=3, bib=0.0, staff=2, voice=1, step="A", octave=4),
    ]
    res = ScoreResult(
        beat_grid=grid_v2.to_legacy_beat_grid(),
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={
            "metre_segments": grid_v2.measure_time_signatures(),
            "metre_qpb_segments": [(0, 2, 1.0), (2, 3, 1.5)],
            "pickup_quarters": float(grid_v2.beat_to_quarter(float(grid_v2.pickup_beats))),
            "key_segments": [(0, 2, 0, "major"), (2, 3, 2, "major")],
            "tempo_segments": [(0, 2, 120.0), (2, 3, 90.0)],
            "clef_segments": {1: [(0, 3, "treble")], 2: [(0, 2, "bass"), (2, 3, "treble")]},
        },
    )
    xml_path = tmp_path / "pickup_irregular_mixed.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m0 = root.find("./part/measure[@number='0']")
    assert m0 is not None and m0.attrib.get("implicit") == "yes"
    m3 = root.find("./part/measure[@number='3']")
    assert m3 is not None
    attrs3 = m3.find("attributes")
    assert attrs3 is not None
    assert [c.tag for c in attrs3] == ["key", "time", "clef"]
    assert int(attrs3.findtext("key/fifths")) == 2
    assert attrs3.findtext("time/beats") == "6"
    assert attrs3.findtext("time/beat-type") == "8"
    assert attrs3.find("clef").attrib["number"] == "2"
    assert attrs3.findtext("clef/sign") == "G"
    assert m3.findtext("direction/direction-type/metronome/per-minute") == "90"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m21 = music21.converter.parse(str(xml_path))
    rh_measures = list(m21.parts[0].getElementsByClass(music21.stream.Measure))
    assert [(m.number, float(m.offset), float(m.duration.quarterLength)) for m in rh_measures] == [
        (0, 0.0, 1.0),
        (1, 1.0, 3.0),
        (2, 4.0, 4.0),
        (3, 8.0, 3.0),
    ]


# ---------------------------------------------------------------------------
# 4. iOS runtime_config.json export in `export_trained_checkpoints()`
# ---------------------------------------------------------------------------
def test_export_trained_checkpoints_writes_clean_runtime_config_json(tmp_path: Path):
    """Verify `export_trained_checkpoints()` writes strict JSON `runtime_config.json` with calibration & refiner defaults."""
    rngs = nnx.Rngs(0)
    m1_cfg = Model1Config(
        input_dim=M1_INPUT_DIM,
        skip_dim=16,
        d_model=32,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
        global_tokens=M1_GLOBAL_TOKENS,
        global_dim=M1_GLOBAL_DIM,
        cross_pos_dim=16,
    )
    m1 = SymbolicBeatTrackerNNX(m1_cfg, rngs=rngs)

    m2_cfg = Model2Config(
        d_model=32,
        num_heads=2,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=8,
        dropout_rate=0.0,
    )
    m2 = TwoPassNoteRefinerNNX(m2_cfg, rngs=rngs)

    bm_cfg = BeatMetreConfig(d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0)
    bm = BeatMetreTransformerNNX(bm_cfg, rngs=rngs)

    m1_ckpt = tmp_path / "m1.pkl"
    m2_ckpt = tmp_path / "m2.pkl"
    bm_ckpt = tmp_path / "bm.pkl"
    out_dir = tmp_path / "export_out"

    # Intentionally include numpy arrays/scalars in checkpoint extra to verify pure-JSON conversion
    m1_extra = {
        "step": np.int64(4200),
        "calibration": {
            "event_temp": np.float32(1.08),
            "event_bias": np.array([0.0, 1.15, 0.55], dtype=np.float32),
            "reconciler_config": {
                "beam_width": np.int32(32),
                "grouping_weight": np.float32(1.2),
                "metre_change_cost": np.float64(60.0),
                "global_phase_align": np.bool_(True),
            },
        },
        "prior_logit_offsets": {
            "grouping": np.array([0.1, -0.2, 0.3], dtype=np.float32),
            "written_ts": np.array([0.0, 0.25], dtype=np.float32),
        },
    }
    save_nnx_checkpoint(m1_ckpt, m1, m1_cfg, m1_extra)
    save_model2_checkpoint(m2_ckpt, m2, m2_cfg, {"step": np.int64(3100)})
    save_beat_metre_checkpoint(bm_ckpt, bm, bm_cfg, {"step": np.int64(900)})

    summary = export_trained_checkpoints(m1_ckpt, m2_ckpt, out_dir, beat_metre_ckpt=bm_ckpt)
    cfg_path = out_dir / "runtime_config.json"
    assert cfg_path.is_file()
    assert summary["runtime_config_path"] == str(cfg_path)

    loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == RUNTIME_CONFIG_SCHEMA_VERSION
    assert loaded["model_version"] == RUNTIME_CONFIG_MODEL_VERSION

    m1_sec = loaded["model1"]
    assert m1_sec["event_calib"]["event_temp"] == pytest.approx(1.08, abs=1e-5)
    assert m1_sec["event_calib"]["event_bias"] == pytest.approx([0.0, 1.15, 0.55], abs=1e-5)
    assert m1_sec["prior_logit_offsets"]["grouping"] == pytest.approx([0.1, -0.2, 0.3], abs=1e-5)
    assert m1_sec["prior_logit_offsets"]["written_ts"] == pytest.approx([0.0, 0.25], abs=1e-5)
    assert m1_sec["reconciler_config"]["beam_width"] == 32
    assert m1_sec["reconciler_config"]["grouping_weight"] == pytest.approx(1.2, abs=1e-5)
    assert m1_sec["reconciler_config"]["metre_change_cost"] == pytest.approx(60.0, abs=1e-5)
    assert m1_sec["reconciler_config"]["global_phase_align"] is True
    # Also includes ReconcilerConfig defaults for fields not explicitly stored in checkpoint
    assert "subbeat_weight" in m1_sec["reconciler_config"]
    assert "fermata_cost" in m1_sec["reconciler_config"]

    bm_ref = loaded["beat_metre_refiner"]
    assert bm_ref["metre_change_cost"] == pytest.approx(120.0)
    assert bm_ref["written_ts_change_cost"] == pytest.approx(65.0)
    assert bm_ref["min_dwell_bars"] == 6
    assert bm_ref["boundary_bonus"] == pytest.approx(10.0)

    assert "model1_beat_tracker" in loaded["models"]
    assert "model2_pass1" in loaded["models"]
    assert "model2_pass2" in loaded["models"]
    assert "beat_metre_transformer" in loaded["models"]

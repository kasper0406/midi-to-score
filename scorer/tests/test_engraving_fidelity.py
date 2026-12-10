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
    """Sum `<duration>` per `(measure_number, voice)` across timed notes/rests and `<forward>` elements."""
    sums: Dict[int, Dict[str, int]] = {}
    for m_el in root.findall("./part/measure"):
        m_num = int(m_el.attrib["number"])
        v_sums: Dict[str, int] = {}
        for ch in m_el:
            if ch.tag == "note":
                if ch.find("chord") is not None or ch.find("grace") is not None:
                    continue
                v_txt = ch.findtext("voice", "1")
                dur = int(ch.findtext("duration", "0"))
                v_sums[v_txt] = v_sums.get(v_txt, 0) + dur
            elif ch.tag == "forward":
                v_txt = ch.findtext("voice")
                if v_txt is not None:
                    dur = int(ch.findtext("duration", "0"))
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
    m1 = root.find("./part/measure[@number='1']")
    assert m1 is not None
    assert m1.findtext("attributes/time/beats") == "3"
    assert m1.findtext("attributes/time/beat-type") == "4"
    m2 = root.find("./part/measure[@number='2']")
    assert m2 is not None
    attrs2 = m2.find("attributes")
    assert attrs2 is not None
    assert [c.tag for c in attrs2] == ["key", "time", "clef"]
    assert int(attrs2.findtext("key/fifths")) == 4
    assert attrs2.findtext("time/beats") == "4"
    assert attrs2.findtext("time/beat-type") == "4"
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


# ---------------------------------------------------------------------------
# 5. Opening attack preservation (Fix 1)
# ---------------------------------------------------------------------------
def test_opening_beat_prepend_preserves_early_attacks_and_avoids_collapse():
    """Notes preceding beats_sec[0] beyond tolerance trigger backward beat extrapolation and do not collapse to 0.0."""
    from scorer.m2.beatgrid_v2 import UserOverrideLock
    from scorer.m2.m2_decode import decode_onsets_structured, extract_note_grid_inputs
    from scorer.m2.reconciler import prepend_opening_beats_for_notes
    from scorer.m2.vocab import NUM_ONSET_CLASSES, ONSET_CLASS_FALLBACK, ONSET_OFFSET_BEATS
    from scorer.types import NoteEvent

    # Grid starts at t=1.10s with IBI=1.0s (4/4), while opening attacks are at 0.35s and 1.10s
    grid = BeatGridV2(
        beats_sec=[1.10, 2.10, 3.10, 4.10, 5.10],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=60.0,
        beat_confidences=[0.9] * 5,
    )
    notes = [
        NoteEvent(0.35, 1.05, 65, 70, "n0"),  # F4 (0.75s before beats_sec[0])
        NoteEvent(0.36, 1.05, 68, 70, "n1"),  # Ab4
        NoteEvent(1.10, 2.00, 77, 80, "n2"),  # F5 (on original beat 0)
        NoteEvent(1.11, 2.00, 80, 80, "n3"),  # Ab5
        NoteEvent(2.10, 3.00, 73, 78, "n4"),  # Db5 (on original beat 1)
    ]

    # 1. Prepending inserts beat at 0.10s, shifting downbeat to index 1 (pickup_beats=1)
    fixed = prepend_opening_beats_for_notes(grid, notes)
    assert len(fixed.beats_sec) == 6
    assert fixed.beats_sec[0] == pytest.approx(0.10, abs=1e-6)
    assert fixed.beats_sec[1] == pytest.approx(1.10, abs=1e-6)
    assert fixed.downbeat_indices == [1, 5]
    assert fixed.pickup_beats == 1

    b_pos, *_ = extract_note_grid_inputs(notes, [], fixed)
    assert b_pos[0] == pytest.approx(0.25, abs=1e-3)
    assert b_pos[2] == pytest.approx(1.00, abs=1e-3)
    assert b_pos[4] == pytest.approx(2.00, abs=1e-3)
    assert b_pos[2] - b_pos[0] >= 0.5  # Strictly separated, NOT collapsed!

    # 2. Small early anticipation (50 ms < 0.15 * 1.0s) must be a clean no-op
    tiny_early = [NoteEvent(1.05, 1.50, 60, 80, "e0")]
    noop = prepend_opening_beats_for_notes(grid, tiny_early)
    assert noop.beats_sec == grid.beats_sec
    assert noop.downbeat_indices == grid.downbeat_indices

    # 3. User beat/downbeat lock at beats_sec[0] must be respected (no prepend)
    locked = prepend_opening_beats_for_notes(
        grid, notes, locks=[UserOverrideLock(kind="downbeat", time_sec=1.10)]
    )
    assert locked.beats_sec == grid.beats_sec

    # 4. Fallback cluster with local -1 beat shift in ternary mode preserves monotonic order
    g_68 = BeatGridV2(
        beats_sec=[0.0, 1.0, 2.0, 3.0, 4.0],
        downbeat_indices=[0, 2, 4],
        metre_segments=[MetreSegment(0, 3, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5)],
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    # Chronological ternary eighth attacks at b_pos = 1.67, 2.00, 2.33, 2.67, 3.00
    tri_notes = [
        NoteEvent(1.67, 1.95, 75, 80, "t0"),
        NoteEvent(2.00, 2.30, 75, 80, "t1"),
        NoteEvent(2.33, 2.60, 75, 80, "t2"),
        NoteEvent(2.67, 2.95, 87, 80, "t3"),
        NoteEvent(3.00, 3.30, 87, 80, "t4"),
    ]
    bp_tri, *_ = extract_note_grid_inputs(tri_notes, [], g_68)
    idx_m1 = ONSET_OFFSET_BEATS.index(-1.0)
    idx_m23 = next(k for k, v in enumerate(ONSET_OFFSET_BEATS) if abs(v - (-2.0 / 3.0)) < 1e-3)
    logits = np.full((len(tri_notes), NUM_ONSET_CLASSES), -6.0, dtype=np.float64)
    logits[0, ONSET_CLASS_FALLBACK] = 6.0  # b_pos=1.67, shifted -1 -> 0.667
    logits[1, idx_m1] = 6.0                # b_pos=2.00 -> 1.000
    logits[2, idx_m23] = 6.0               # b_pos=2.33 -> 1.333
    logits[3, ONSET_CLASS_FALLBACK] = 6.0  # b_pos=2.67, shifted -1 -> 1.667
    logits[4, idx_m1] = 6.0                # b_pos=3.00 -> 2.000
    on_b, _, _, _ = decode_onsets_structured(tri_notes, bp_tri, logits, g_68)
    assert list(np.round(on_b, 3)) == [0.667, 1.0, 1.333, 1.667, 2.0]


# ---------------------------------------------------------------------------
# 6. Eliminate visible rest spam: secondary <forward> & unchopped pedal rests (Fix 2)
# ---------------------------------------------------------------------------
def test_secondary_voice_uses_forward_and_pedals_do_not_chop_rests(tmp_path: Path):
    """Secondary voices emit <forward> instead of visible <rest/>; pedals never fragment staff-2 rests."""
    from scorer.types import PedalLine

    grid = _simple_grid(num_bars=2)
    notes = [
        # Measure 1: RH voice 1 whole note C5, RH voice 2 quarter note E4 on beat 3 only
        _qn("rh_v1", 72, 0.0, 4.0, measure=1, bib=0.0, step="C", octave=5, staff=1, voice=1),
        _qn("rh_v2", 64, 2.0, 1.0, measure=1, bib=2.0, step="E", octave=4, staff=1, voice=2),
        # Measure 2: RH voice 1 whole note D5, LH completely silent while pedal toggles mid-bar!
        _qn("rh_m2", 74, 4.0, 4.0, measure=2, bib=0.0, step="D", octave=5, staff=1, voice=1),
    ]
    # Pedal starts at beat 1.5 of measure 1, stops at beat 2.5 of measure 1;
    # second pedal starts at beat 0.75 of measure 2, stops at beat 3.25 of measure 2 (all inside silent LH bars!)
    pedals = [
        PedalLine(onset_beat=1.5, offset_beat=2.5, onset_quarter=1.5, offset_quarter=2.5),
        PedalLine(onset_beat=4.75, offset_beat=7.25, onset_quarter=4.75, offset_quarter=7.25),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=pedals)
    xml_path = tmp_path / "forward_and_pedal_rests.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["pedal_starts"] == val["pedal_stops"] == 2

    root = ET.parse(str(xml_path)).getroot()
    # Secondary voice (voice="2") must emit ZERO visible <rest/> and use <forward>
    v2_rests = [
        n for n in root.findall(".//measure/note")
        if n.find("rest") is not None and n.findtext("voice") == "2"
    ]
    v2_forwards = [fw for fw in root.findall(".//measure/forward") if fw.findtext("voice") == "2"]
    assert v2_rests == []
    assert len(v2_forwards) == 2  # leading 48 divs + trailing 24 divs

    # Primary staff-2 voice (voice="5") in BOTH silent measures must be 1 unchopped whole rest each!
    for m_num in (1, 2):
        m_el = root.find(f"./part/measure[@number='{m_num}']")
        assert m_el is not None
        lh_rests = [
            n for n in m_el.findall("note")
            if n.find("rest") is not None and n.findtext("voice") == "5"
        ]
        assert len(lh_rests) == 1
        assert int(lh_rests[0].findtext("duration")) == 96
        assert lh_rests[0].findtext("type") == "whole"

    # Both partitura & music21 round-trip all 3 notes at exact onsets/durations
    expected = [(64, 2.0, 1.0), (72, 0.0, 4.0), (74, 4.0, 4.0)]
    assert _extract_partitura_notes(xml_path) == expected
    assert _extract_music21_timed_notes(xml_path) == expected


# ---------------------------------------------------------------------------
# 7. Multi-level beaming (beam 1/2/3 + hooks) & explicit <tuplet> brackets (Fix 3)
# ---------------------------------------------------------------------------
def test_multilevel_beams_hooks_and_explicit_tuplet_brackets(tmp_path: Path):
    """Verify beam levels 1/2/3, forward/backward hooks, and paired <tuplet type='start/stop'/> merging with <tied>."""
    grid = _simple_grid(num_bars=2)
    notes = [
        # Measure 1 beat 1 (0..1q): four 16th notes -> beam 1 & beam 2 (begin, continue, continue, end)
        _qn("s0", 60, 0.00, 0.25, measure=1, bib=0.00, step="C", octave=4),
        _qn("s1", 62, 0.25, 0.25, measure=1, bib=0.25, step="D", octave=4),
        _qn("s2", 64, 0.50, 0.25, measure=1, bib=0.50, step="E", octave=4),
        _qn("s3", 65, 0.75, 0.25, measure=1, bib=0.75, step="F", octave=4),
        # Measure 1 beat 2 (1..2q): dotted-8th (0.75q) + 16th (0.25q) -> beam 2 = backward hook on 16th
        _qn("d0", 67, 1.00, 0.75, measure=1, bib=1.00, step="G", octave=4),
        _qn("d1", 69, 1.75, 0.25, measure=1, bib=1.75, step="A", octave=4),
        # Measure 1 beat 3 (2..3q): 16th (0.25q) + dotted-8th (0.75q) -> beam 2 = forward hook on 16th
        _qn("f0", 71, 2.00, 0.25, measure=1, bib=2.00, step="B", octave=4),
        _qn("f1", 72, 2.25, 0.75, measure=1, bib=2.25, step="C", octave=5),
        # Measure 1 beat 4 (3..4q): eighth triplet (3 x 1/3q), with 3rd note tied across barline into M2!
        _qn("t0", 71, 3.0, 1.0 / 3.0, measure=1, bib=3.0, step="B", octave=4),
        _qn("t1", 69, 3.0 + 1.0 / 3.0, 1.0 / 3.0, measure=1, bib=3.0 + 1.0 / 3.0, step="A", octave=4),
        _qn("t2", 67, 3.0 + 2.0 / 3.0, 1.0 / 3.0 + 1.0, measure=1, bib=3.0 + 2.0 / 3.0, step="G", octave=4),
        # Measure 2 beat 2 (5..5.5q): four 32nd notes -> beam levels 1, 2, 3!
        _qn("z0", 60, 5.000, 0.125, measure=2, bib=1.000, step="C", octave=4),
        _qn("z1", 62, 5.125, 0.125, measure=2, bib=1.125, step="D", octave=4),
        _qn("z2", 64, 5.250, 0.125, measure=2, bib=1.250, step="E", octave=4),
        _qn("z3", 65, 5.375, 0.125, measure=2, bib=1.375, step="F", octave=4),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "beams_and_tuplets.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["tie_starts"] == val["tie_stops"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m1 = root.find("./part/measure[@number='1']")
    assert m1 is not None
    m1_rh = [n for n in m1.findall("note") if n.findtext("staff") == "1" and n.find("pitch") is not None]
    assert len(m1_rh) == 11

    def _beams_of(n_el: ET.Element) -> Dict[int, str]:
        return {int(b.attrib["number"]): (b.text or "") for b in n_el.findall("beam")}

    # Beat 1: four 16ths
    assert [_beams_of(n) for n in m1_rh[0:4]] == [
        {1: "begin", 2: "begin"},
        {1: "continue", 2: "continue"},
        {1: "continue", 2: "continue"},
        {1: "end", 2: "end"},
    ]
    # Beat 2: dotted-8th + 16th (backward hook)
    assert [_beams_of(n) for n in m1_rh[4:6]] == [
        {1: "begin"},
        {1: "end", 2: "backward hook"},
    ]
    # Beat 3: 16th + dotted-8th (forward hook)
    assert [_beams_of(n) for n in m1_rh[6:8]] == [
        {1: "begin", 2: "forward hook"},
        {1: "end"},
    ]
    # Beat 4: triplet with explicit <tuplet type="start"/> and <tuplet type="stop"/> + merged <tied type="start"/>
    assert m1_rh[8].find("notations/tuplet[@type='start']") is not None
    assert m1_rh[9].find("notations/tuplet") is None
    assert m1_rh[10].find("notations/tuplet[@type='stop']") is not None
    assert m1_rh[10].find("notations/tied[@type='start']") is not None
    assert len(m1_rh[10].findall("notations")) == 1  # single merged <notations> element!

    # Measure 2: 32nd-note group has beam 1, 2, AND 3
    m2 = root.find("./part/measure[@number='2']")
    assert m2 is not None
    m2_32nds = [n for n in m2.findall("note") if n.findtext("type") == "32nd"]
    assert len(m2_32nds) == 4
    assert [_beams_of(n) for n in m2_32nds] == [
        {1: "begin", 2: "begin", 3: "begin"},
        {1: "continue", 2: "continue", 3: "continue"},
        {1: "continue", 2: "continue", 3: "continue"},
        {1: "end", 2: "end", 3: "end"},
    ]


# ---------------------------------------------------------------------------
# 8. Normalized post-snap pedal state (Fix 4)
# ---------------------------------------------------------------------------
def test_post_snap_pedal_normalization_no_duplicate_starts(tmp_path: Path):
    """Overlapping/touching post-snap pedals merge cleanly with zero duplicate same-offset <pedal type='start'/>."""
    from scorer.quantize import simplify_pedals
    from scorer.types import PedalInterval, PedalLine

    # 4/4 at 60 BPM (ibi = 1.0s): two raw pedals separated by > 0.12s merge_gap_sec that both snap to onset_beat=0.0,
    # plus a tiny micro-blip (< 0.25 beats) and a touching interval!
    grid = _simple_grid(num_bars=2, bpm=60.0)
    raw_pedals = [
        PedalInterval(0.02, 0.35, 1.0),  # snaps to [0.0, 0.5]
        PedalInterval(0.55, 1.95, 1.0),  # snaps to [0.5, 2.0] (touching!)
        PedalInterval(0.10, 0.90, 1.0),  # snaps to [0.0, 1.0] (duplicate start at 0.0!)
        PedalInterval(3.00, 3.15, 1.0),  # micro-blip 0.15 beats < 0.25 -> dropped!
        PedalInterval(4.05, 5.95, 1.0),  # snaps to [4.0, 6.0] (disjoint 2nd pedal)
    ]
    plines = simplify_pedals(raw_pedals, grid)
    assert len(plines) == 2
    assert plines[0].onset_beat == pytest.approx(0.0)
    assert plines[0].offset_beat == pytest.approx(2.0)
    assert plines[1].onset_beat == pytest.approx(4.0)
    assert plines[1].offset_beat == pytest.approx(6.0)

    # Also verify build_musicxml_tree deduplicates even if manually passed overlapping PedalLines!
    manual_overlapping = [
        PedalLine(0.0, 1.0, 0.0, 1.0),
        PedalLine(0.0, 2.0, 0.0, 2.0),
        PedalLine(2.0, 3.0, 2.0, 3.0),
        PedalLine(5.0, 7.0, 5.0, 7.0),
    ]
    notes = [_qn("n0", 60, 0.0, 4.0, measure=1, bib=0.0), _qn("n1", 62, 4.0, 4.0, measure=2, bib=0.0)]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=manual_overlapping)
    xml_path = tmp_path / "normalized_pedals.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["pedal_starts"] == val["pedal_stops"] == 2

    root = ET.parse(str(xml_path)).getroot()
    # Trace exact chronological (measure, div, type) across the score
    events: List[Tuple[int, int, str]] = []
    for m in root.findall("./part/measure"):
        mnum = int(m.attrib["number"])
        cur = 0
        for ch in m:
            if ch.tag == "backup":
                cur -= int(ch.findtext("duration", "0"))
            elif ch.tag == "forward":
                cur += int(ch.findtext("duration", "0"))
            elif ch.tag == "note":
                if ch.find("chord") is None and ch.find("grace") is None:
                    cur += int(ch.findtext("duration", "0"))
            elif ch.tag == "direction":
                ped = ch.find("direction-type/pedal")
                if ped is not None:
                    off = int(ch.findtext("offset", "0"))
                    events.append((mnum, cur + off, ped.attrib["type"]))
    # Strictly alternating start < stop < start < stop with zero duplicate offsets!
    assert [e[2] for e in events] == ["start", "stop", "start", "stop"]
    assert len({(e[0], e[1]) for e in events}) == len(events)

    # Every displaced pedal <offset> MUST set sound="yes" so playback respects the offset
    displaced_offsets = [
        ch.find("offset")
        for m in root.findall("./part/measure")
        for ch in m.findall("direction")
        if ch.find("direction-type/pedal") is not None and ch.find("offset") is not None
    ]
    assert len(displaced_offsets) > 0
    assert all(off.attrib.get("sound") == "yes" for off in displaced_offsets)


def test_incomplete_tuplet_does_not_emit_misleading_bracket(tmp_path: Path) -> None:
    """Two triplet eighths followed by an ordinary 16th+rest must NOT emit a premature <tuplet start/stop> bracket."""
    grid = _simple_grid(num_bars=1, bpm=120.0)
    notes = [
        _qn("t0", 64, 0.0, 1.0 / 3.0, measure=1, bib=0.0),
        _qn("t1", 64, 1.0 / 3.0, 1.0 / 3.0, measure=1, bib=1.0 / 3.0),
        # Third attack written as ordinary 16th (0.25q) instead of triplet eighth!
        _qn("s2", 64, 2.0 / 3.0, 0.25, measure=1, bib=2.0 / 3.0),
        _qn("q1", 67, 1.0, 3.0, measure=1, bib=1.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "incomplete_tuplet.musicxml"
    export_musicxml(res, xml_path, tidy_micro_rests=False)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["notes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    assert len(root.findall(".//notations/tuplet")) == 0

    # With default tidy_micro_rests=True, the 2-tick post-release gap completes the triplet cleanly
    xml_tidy = tmp_path / "completed_tuplet.musicxml"
    export_musicxml(res, xml_tidy, tidy_micro_rests=True)
    assert validate_musicxml(xml_tidy)["valid"] is True
    assert len(ET.parse(str(xml_tidy)).getroot().findall(".//notations/tuplet")) == 2


def test_fallback_snapping_preserves_order_at_mixed_phase_shift() -> None:
    """Fallback onset snapping must stay monotonically bounded between reliable neighbors during a phase shift."""
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.m2_decode import decode_onsets_structured
    from scorer.m2.vocab import NUM_ONSET_CLASSES, ONSET_CLASS_FALLBACK, ONSET_OFFSET_BEATS
    from scorer.types import NoteEvent

    grid = BeatGridV2(
        beats_sec=[float(i) * 0.5 for i in range(8)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[1.0] * 8,
    )
    b_pos = np.array([1.0, 1.25, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    notes = [NoteEvent(float(bp) * 0.5, float(bp) * 0.5 + 0.2, 60 + i, 80) for i, bp in enumerate(b_pos)]

    logits = np.full((len(notes), NUM_ONSET_CLASSES), -6.0, dtype=np.float32)
    idx_zero = int(np.argmin(np.abs(np.asarray(ONSET_OFFSET_BEATS) - 0.0)))
    idx_m1 = int(np.argmin(np.abs(np.asarray(ONSET_OFFSET_BEATS) - (-1.0))))
    logits[0, idx_zero] = 6.0         # stays at 1.0
    logits[1, ONSET_CLASS_FALLBACK] = 6.0  # fallback between 1.0 and shifted 1.0
    for k in range(2, len(notes)):
        logits[k, idx_m1] = 6.0       # shifted by -1.0 -> [1.0, 2.0, 3.0, 4.0]

    q_on, _ig, _oc, _bm = decode_onsets_structured(notes, b_pos, logits, grid, allow_negative_lead=True)
    assert float(q_on[0]) == pytest.approx(1.0)
    assert float(q_on[1]) >= float(q_on[0]) - 1e-6
    assert float(q_on[1]) <= float(q_on[2]) + 1e-6


def test_negative_lead_returns_synced_effective_grid_and_respects_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """When Model 2 prepends a negative-lead beat, decode_piece_with_model2 returns the exact effective grid (and respects locks)."""
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
    from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
    from scorer.m2.train_model2 import decode_piece_with_model2
    from scorer.m2 import train_model2 as tm2
    from scorer.types import NoteEvent
    from flax import nnx

    model2 = TwoPassNoteRefinerNNX(
        Model2Config(d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=16),
        rngs=nnx.Rngs(0),
    )
    notes = [
        NoteEvent(0.5, 0.7, 60, 80),
        NoteEvent(1.0, 1.2, 62, 80),
        NoteEvent(1.5, 1.7, 64, 80),
        NoteEvent(2.0, 2.2, 65, 80),
    ]
    base_grid = BeatGridV2(
        beats_sec=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        downbeat_indices=[1, 5],
        metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)],
        pickup_beats=1,
        tempo_bpm_median=120.0,
        beat_confidences=[1.0] * 6,
    )

    def _fake_decode_onsets(ordered, b_pos, stitched_onset, grid, *, allow_negative_lead=False):
        raw = np.array([-0.5, 0.5, 1.5, 2.5], dtype=np.float64)
        if not allow_negative_lead:
            raw = np.maximum(0.0, raw)
        return raw, np.zeros(len(ordered), dtype=bool), np.zeros(len(ordered), dtype=np.int32), {0: "binary"}

    monkeypatch.setattr(tm2, "decode_onsets_structured", _fake_decode_onsets)

    # 1. Without locks: negative lead prepends 1 beat and returned eff_grid matches res.beat_grid identically!
    res, eff_grid = decode_piece_with_model2(model2, notes, [], base_grid, return_effective_grid=True)
    assert len(eff_grid.beats_sec) == len(base_grid.beats_sec) + 1
    assert list(res.beat_grid.beats_sec) == pytest.approx(list(eff_grid.beats_sec))
    assert list(res.beat_grid.downbeat_indices) == list(eff_grid.downbeat_indices)
    assert eff_grid.pickup_beats == eff_grid.downbeat_indices[0]

    # 2. With an explicit beat lock: negative-lead prepend is skipped and grid stays locked!
    locked_grid = BeatGridV2(
        beats_sec=list(base_grid.beats_sec),
        downbeat_indices=list(base_grid.downbeat_indices),
        metre_segments=list(base_grid.metre_segments),
        pickup_beats=base_grid.pickup_beats,
        tempo_bpm_median=base_grid.tempo_bpm_median,
        beat_confidences=list(base_grid.beat_confidences),
        locks=[UserOverrideLock(kind="downbeat", time_sec=1.0)],
    )
    res_l, eff_l = decode_piece_with_model2(model2, notes, [], locked_grid, return_effective_grid=True)
    assert len(eff_l.beats_sec) == len(locked_grid.beats_sec)
    assert list(res_l.beat_grid.beats_sec) == pytest.approx(list(locked_grid.beats_sec))


def test_pedal_aware_not_staccato_gate_for_finger_release() -> None:
    """Under offset_semantics=0.0, an early finger-up bass note held by sustain pedal gets next-onset support."""
    import math
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.m2_decode import decode_durations_structured
    from scorer.m2.vocab import DURATION_QUARTERS_VOCAB, NUM_DURATION_CLASSES
    from scorer.types import NoteEvent, PedalInterval

    grid = BeatGridV2(
        beats_sec=[float(i) * 1.0 for i in range(8)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=60.0,
        beat_confidences=[1.0] * 8,
    )
    # Bass note tapped for only 0.12s (< 0.25 * 1.0s) before leaping up to next chord at 1.0s, under sustain pedal [0, 1.2s]
    notes = [
        NoteEvent(0.0, 0.12, 36, 80),
        NoteEvent(1.0, 1.50, 48, 80),
    ]
    pedals = [PedalInterval(0.0, 1.2, 1.0)]
    onset_beats = np.array([0.0, 1.0], dtype=np.float64)
    staff_ids = np.array([1, 1], dtype=np.int32)
    is_grace = np.array([False, False], dtype=bool)

    idx_eighth = int(np.argmin(np.abs(np.asarray(DURATION_QUARTERS_VOCAB[: NUM_DURATION_CLASSES - 1]) - 0.5)))
    idx_quarter = int(np.argmin(np.abs(np.asarray(DURATION_QUARTERS_VOCAB[: NUM_DURATION_CLASSES - 1]) - 1.0)))
    logits = np.full((2, NUM_DURATION_CLASSES), -5.0, dtype=np.float32)
    # Slightly favor eighth over quarter in raw logits (margin 0.15 < next_onset_bonus 0.32)
    logits[0, idx_eighth] = 0.15
    logits[0, idx_quarter] = 0.0
    logits[1, idx_quarter] = 2.0
    log_q = np.array([-0.5, 0.0], dtype=np.float32)  # exact log2 midpoint of 0.5q and 1.0q

    # Without pedal: short physical tap stays eighth (0.5q)
    dur_dry, _, _ = decode_durations_structured(
        notes, grid, onset_beats, staff_ids, logits, log_q, is_grace, pedals=[], offset_semantics=0.0
    )
    assert float(dur_dry[0]) == pytest.approx(0.5)

    # With active sustain pedal: pedal-sustained sound triggers next_onset_bonus -> quarter (1.0q)
    dur_ped, _, _ = decode_durations_structured(
        notes, grid, onset_beats, staff_ids, logits, log_q, is_grace, pedals=pedals, offset_semantics=0.0
    )
    assert float(dur_ped[0]) == pytest.approx(1.0)


def test_monophonic_scale_stays_on_single_staff() -> None:
    """Stepwise monophonic scale at ~143 BPM (dt=0.42s) should not split hands on weak ambiguous logits."""
    from scorer.m2.m2_decode import decode_staves_viterbi
    from scorer.types import NoteEvent

    scale_pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    notes = [NoteEvent(i * 0.42, i * 0.42 + 0.38, p, 80) for i, p in enumerate(scale_pitches)]
    onset_beats = np.arange(len(notes), dtype=np.float64)
    # First 2 notes mildly lean LH (-0.2), upper 6 notes strongly lean RH (+1.2)
    staff_logits = np.zeros((len(notes), 2), dtype=np.float32)
    for i in range(len(notes)):
        if i < 2:
            staff_logits[i] = [0.0, 0.25]  # slight LH preference
        else:
            staff_logits[i] = [1.5, 0.0]   # strong RH preference

    st = decode_staves_viterbi(notes, onset_beats, staff_logits)
    assert list(st) == [0] * len(notes)


def test_estimate_key_segments_resets_across_long_silence_gap() -> None:
    """An outro in A major after a >=4.5s silent bar must not leak +3 sharps backward into the Db major cadence."""
    from scorer.pitch import estimate_key_segments

    notes: List[QuantizedNote] = []
    # Bars 1..12: pure Db major (-5) at 1s/beat (4s/bar -> ends at t=48s)
    db_chord = [49, 53, 56, 61]
    for m in range(1, 13):
        t_bar = (m - 1) * 4.0
        for bi, p in enumerate(db_chord):
            qn = _qn(f"db_{m}_{bi}", p, t_bar + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = t_bar + bi
            qn.offset_sec = t_bar + bi + 0.9
            notes.append(qn)
    # Bar 13: completely silent (48s -> 58s = 10s silence gap!)
    # Bars 14..18 (5 bars < min_segment_bars=8): bright A major (+3) outro starting at t=58s
    a_chord = [57, 61, 64, 69]
    for idx, m in enumerate(range(14, 19)):
        t_bar = 58.0 + idx * 4.0
        for bi, p in enumerate(a_chord):
            qn = _qn(f"a_{m}_{bi}", p, (m - 1) * 4.0 + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = t_bar + bi
            qn.offset_sec = t_bar + bi + 0.9
            notes.append(qn)

    segs = estimate_key_segments(notes, initial_key=(-5, "major"), num_bars=18)
    # Main piece bars 0..12 (measures 1..13) MUST stay strictly -5 (Db major), outro bars 13..18 -> +3 (A major)
    assert segs[0][0] == 0 and segs[0][1] == 13 and segs[0][2] == -5
    assert segs[-1][0] == 13 and segs[-1][1] == 18 and segs[-1][2] == 3


# ---------------------------------------------------------------------------
# 9. Beat/metre tie-splitting, micro-rest tidying, collision preservation,
#    irregular <time> sync, m0 pickup trim, cadenza key stability, aug unisons
# ---------------------------------------------------------------------------
def test_compound_and_beat_aware_note_tie_splitting(tmp_path: Path) -> None:
    """Compound 9/8 & 12/8 never emit whole(96) notes/rests and split cleanly at beat/mid-bar boundaries."""
    # 1. 9/8: full bar note (0..4.5q = 108 divs) -> half.(72) ~ quarter.(36); off-beat 24..108 -> eighth(12) ~ half.(72)
    grid_98 = _simple_grid(num_bars=2, ts=TimeSignature(9, 8), bpm=60.0)
    notes_98 = [
        _qn("bar1_full", 60, 0.0, 4.5, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4),
        _qn("bar2_off", 62, 5.5, 3.5, measure=2, bib=2.0 / 3.0, staff=1, voice=1, step="D", octave=4),
    ]
    res_98 = ScoreResult(beat_grid=grid_98, key_fifths=0, key_mode="major", notes=notes_98, pedal_lines=[])
    xml_98 = tmp_path / "split_9_8.musicxml"
    export_musicxml(res_98, xml_98)
    val_98 = validate_musicxml(xml_98)
    assert val_98["valid"] is True
    assert val_98["tie_starts"] == val_98["tie_stops"] == 2
    root_98 = ET.parse(str(xml_98)).getroot()
    # Zero whole notes or whole rests in 9/8
    assert [n for n in root_98.findall(".//measure/note") if n.findtext("type") == "whole"] == []
    m1_notes = [n for n in root_98.find("./part/measure[@number='1']").findall("note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m1_notes] == [72, 36]
    m2_notes = [n for n in root_98.find("./part/measure[@number='2']").findall("note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m2_notes] == [12, 72]

    # 2. 12/8: full bar 6.0q (144 divs) -> dotted whole; [1.5q..6.0q] (108 divs) -> 36 ~ 72 (split at mid-bar 72!)
    grid_128 = _simple_grid(num_bars=2, ts=TimeSignature(12, 8), bpm=60.0)
    notes_128 = [
        _qn("bar1_dw", 60, 0.0, 6.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4),
        _qn("bar2_b2", 64, 7.5, 4.5, measure=2, bib=1.0, staff=1, voice=1, step="E", octave=4),
    ]
    res_128 = ScoreResult(beat_grid=grid_128, key_fifths=0, key_mode="major", notes=notes_128, pedal_lines=[])
    xml_128 = tmp_path / "split_12_8.musicxml"
    export_musicxml(res_128, xml_128)
    assert validate_musicxml(xml_128)["valid"] is True
    root_128 = ET.parse(str(xml_128)).getroot()
    # Zero plain un-dotted 96-div whole notes/rests in 12/8
    plain_wholes = [
        n for n in root_128.findall(".//measure/note")
        if n.findtext("type") == "whole" and n.find("dot") is None
    ]
    assert plain_wholes == []
    m1_128 = [n for n in root_128.find("./part/measure[@number='1']").findall("note") if n.find("pitch") is not None]
    assert [(n.findtext("type"), n.find("dot") is not None, int(n.findtext("duration"))) for n in m1_128] == [
        ("whole", True, 144)
    ]
    m2_128 = [n for n in root_128.find("./part/measure[@number='2']").findall("note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m2_128] == [36, 72]
    assert _extract_music21_timed_notes(xml_128) == [(60, 0.0, 6.0), (64, 7.5, 4.5)]

    # 3. 4/4: half-note [24, 72) crossing mid-bar 48 splits into quarter ~ quarter; [12, 36) syncopation stays single quarter
    grid_44 = _simple_grid(num_bars=2, ts=TimeSignature(4, 4), bpm=120.0)
    notes_44 = [
        _qn("mid_split", 60, 1.0, 2.0, measure=1, bib=1.0),
        _qn("syncop", 64, 4.5, 1.0, measure=2, bib=0.5),
    ]
    res_44 = ScoreResult(beat_grid=grid_44, key_fifths=0, key_mode="major", notes=notes_44, pedal_lines=[])
    xml_44 = tmp_path / "split_4_4.musicxml"
    export_musicxml(res_44, xml_44)
    assert validate_musicxml(xml_44)["valid"] is True
    root_44 = ET.parse(str(xml_44)).getroot()
    m1_44 = [n for n in root_44.find("./part/measure[@number='1']").findall("note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m1_44] == [24, 24]
    m2_44 = [n for n in root_44.find("./part/measure[@number='2']").findall("note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m2_44] == [24]


def test_tidy_micro_rests_cleanup_staccato_and_literal_opt_out(tmp_path: Path) -> None:
    """Micro-rest tidying absorbs tiny inter-note/barline gaps, marks <55% IOIs staccato, leaves ScoreResult unmutated, and supports opt-out."""
    grid = _simple_grid(num_bars=2, ts=TimeSignature(6, 8), bpm=60.0)
    # 6/8 beat = 1.5q = 36 divs; eighth = 0.5q = 12 divs; 16th = 0.25q = 6 divs
    notes = [
        # Measure 1 beat 1: three staccato 16ths on eighth grid (gap 6 = 50% held < 55%!) -> eighth + staccato
        _qn("s0", 64, 0.00, 0.25, measure=1, bib=0.0, step="E", octave=4),
        _qn("s1", 67, 0.50, 0.25, measure=1, bib=1.0 / 3.0, step="G", octave=4),
        _qn("s2", 71, 1.00, 0.25, measure=1, bib=2.0 / 3.0, step="B", octave=4),
        # Measure 1 beat 2: 3-tick (0.125q) note + 1-tick gap -> 16th[3:2] (4 ticks, 75% -> NO staccato),
        # followed by a 2-tick grace note before bar 2 downbeat!
        _qn("t0", 72, 1.50, 0.125, measure=1, bib=0.0, step="C", octave=5),
        _qn("g_end", 74, 3.0 - (2.0 / 24.0), 0.125, measure=1, bib=2.9, step="D", octave=5, is_grace=True, onset_sec=2.9),
        _qn("m2_db", 76, 3.00, 1.50, measure=2, bib=0.0, step="E", octave=5),
    ]
    orig_snapshot = [(n.onset_quarter, n.duration_quarter, n.step, n.alter, n.octave) for n in notes]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])

    # Default tidy_micro_rests=True
    xml_tidy = tmp_path / "tidy_on.musicxml"
    export_musicxml(res, xml_tidy)
    assert validate_musicxml(xml_tidy)["valid"] is True
    # ScoreResult itself MUST remain completely unmutated
    assert [(n.onset_quarter, n.duration_quarter, n.step, n.alter, n.octave) for n in res.notes] == orig_snapshot

    root_tidy = ET.parse(str(xml_tidy)).getroot()
    m1_rests_tidy = [
        int(n.findtext("duration"))
        for n in root_tidy.find("./part/measure[@number='1']").findall("note")
        if n.find("rest") is not None
    ]
    # All three 6-tick rests and the 1-tick rest disappear; remaining silence [56..72] is clean 16-tick rest without grace chop
    assert 6 not in m1_rests_tidy
    assert 1 not in m1_rests_tidy
    m1_stac = [
        n for n in root_tidy.find("./part/measure[@number='1']").findall("note")
        if n.find("notations/articulations/staccato") is not None
    ]
    assert len(m1_stac) == 3  # only the three 50%-held (< 55%) notes get staccato!
    assert [int(n.findtext("duration")) for n in m1_stac] == [12, 12, 12]

    # Literal opt-out tidy_micro_rests=False preserves raw gaps & emits zero staccatos
    xml_lit = tmp_path / "tidy_off.musicxml"
    export_musicxml(res, xml_lit, tidy_micro_rests=False)
    assert validate_musicxml(xml_lit)["valid"] is True
    root_lit = ET.parse(str(xml_lit)).getroot()
    m1_rests_lit = [
        int(n.findtext("duration"))
        for n in root_lit.find("./part/measure[@number='1']").findall("note")
        if n.find("rest") is not None
    ]
    assert m1_rests_lit.count(6) >= 2
    assert 1 in m1_rests_lit
    assert root_lit.findall(".//notations/articulations/staccato") == []


def test_dense_same_pitch_and_cursor_collision_preserves_all_notes(tmp_path: Path) -> None:
    """Rapid repeated same-pitch strikes, duplicated chords, and cross-bar fresh re-attacks never silently vanish."""
    grid = _simple_grid(num_bars=2, ts=TimeSignature(6, 8), bpm=60.0)
    notes = [
        # Measure 1 onset 0.0: three repeated D#6 strikes all quantized to tick 0 (0.25q each)!
        _qn("r1", 87, 0.0, 0.25, measure=1, bib=0.0, staff=1, voice=1, step="D", alter=1, octave=6),
        _qn("r2", 87, 0.0, 0.25, measure=1, bib=0.0, staff=1, voice=1, step="D", alter=1, octave=6),
        _qn("r3", 87, 0.0, 0.25, measure=1, bib=0.0, staff=1, voice=1, step="D", alter=1, octave=6),
        # Measure 1 onset 0.5q (div 12): duplicated 2-note chord (G5 + D#6)
        _qn("c1", 79, 0.5, 0.25, measure=1, bib=1.0 / 3.0, staff=1, voice=1, step="G", octave=5),
        _qn("c2", 87, 0.5, 0.25, measure=1, bib=1.0 / 3.0, staff=1, voice=1, step="D", alter=1, octave=6),
        _qn("c3", 79, 0.5, 0.25, measure=1, bib=1.0 / 3.0, staff=1, voice=1, step="G", octave=5),
        _qn("c4", 87, 0.5, 0.25, measure=1, bib=1.0 / 3.0, staff=1, voice=1, step="D", alter=1, octave=6),
        # Cross-bar E4 tie from m1 beat 2 (1.5q -> 3.5q) met by a fresh E4 strike at m2 downbeat (3.0q)!
        _qn("tie_e4", 64, 1.5, 2.0, measure=1, bib=1.0, staff=2, voice=1, step="E", octave=4),
        _qn("re_e4", 64, 3.0, 1.0, measure=2, bib=0.0, staff=2, voice=1, step="E", octave=4),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "dense_collision.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["partitura_notes"] == len(notes)  # 100% of 9 notes preserved!
    assert val["tie_starts"] == val["tie_stops"] == 0  # cross-bar tied tail cleanly stopped at fresh attack

    root = ET.parse(str(xml_path)).getroot()
    v_sums = _voice_duration_sums_by_measure(root)
    assert all(d == 72 for d in v_sums[1].values())
    assert all(d == 72 for d in v_sums[2].values())


def test_irregular_underfull_measure_time_signature_sync(tmp_path: Path) -> None:
    """Underfull 2-beat (72-tick) interior bar inside 9/8 emits local <time>6/8</time> and restores 9/8 on next bar."""
    # Bars: m1 = 9/8 (0..4.5q = 108), m2 = irregular 2 beats (4.5..7.5q = 72), m3 = 9/8 (7.5..12.0q = 108)
    grid = _simple_grid(num_bars=3, ts=TimeSignature(9, 8), bpm=60.0)
    notes = [
        _qn("n1", 61, 0.0, 4.5, measure=1, bib=0.0, step="C", alter=1, octave=4),
        _qn("n2", 65, 4.5, 3.0, measure=2, bib=0.0, step="F", alter=0, octave=4),
        _qn("n3", 68, 7.5, 4.5, measure=3, bib=0.0, step="A", alter=-1, octave=4),
    ]
    res = ScoreResult(
        beat_grid=grid,
        key_fifths=-5,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={
            "metre_segments": [(0, 3, TimeSignature(9, 8))],
            "bar_start_quarters": [0.0, 4.5, 7.5, 12.0],
        },
    )
    xml_path = tmp_path / "sync_m62_9_8.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    times_by_m = {
        int(m.attrib["number"]): (m.findtext("attributes/time/beats"), m.findtext("attributes/time/beat-type"))
        for m in root.findall("./part/measure")
        if m.find("attributes/time") is not None
    }
    assert times_by_m == {1: ("9", "8"), 2: ("6", "8"), 3: ("9", "8")}
    v_sums = _voice_duration_sums_by_measure(root)
    assert v_sums[1] == {"1": 108, "5": 108}
    assert v_sums[2] == {"1": 72, "5": 72}
    assert v_sums[3] == {"1": 108, "5": 108}


def test_pickup_m0_trims_leading_rest_padding(tmp_path: Path) -> None:
    """Anacrusis pickup measure m0 with 1 eighth at beat end trims leading quarter rest and emits clean 12-tick bar."""
    from scorer.types import PedalLine

    beats_sec = [0.0] + [1.5 + i * 1.5 for i in range(4)]
    grid = BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[1]],
        downbeat_indices=[1],
        time_signature=TimeSignature(12, 8),
        pickup_beats=1,
        tempo_bpm_median=40.0,
    )
    # Single eighth note Bb4 starting 2 eighths (1.0q = 24 divs) into 1.5q pickup slot + early pedal
    notes = [
        _qn("pu_bb4", 70, 1.0, 0.5, measure=0, bib=0.0, staff=1, voice=1, step="B", alter=-1, octave=4),
        _qn("m1_eb4", 63, 1.5, 3.0, measure=1, bib=0.0, staff=1, voice=1, step="E", alter=-1, octave=4),
    ]
    pedals = [PedalLine(onset_beat=0.5, offset_beat=3.0, onset_quarter=0.75, offset_quarter=4.5)]
    res = ScoreResult(beat_grid=grid, key_fifths=-3, key_mode="major", notes=notes, pedal_lines=pedals)

    xml_path = tmp_path / "trimmed_pickup.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["pedal_starts"] == val["pedal_stops"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m0 = root.find("./part/measure[@number='0']")
    assert m0 is not None and m0.attrib.get("implicit") == "yes"
    m0_rh_notes = [n for n in m0.findall("note") if n.findtext("staff") == "1"]
    assert len(m0_rh_notes) == 1
    assert m0_rh_notes[0].find("rest") is None
    assert m0_rh_notes[0].findtext("type") == "eighth"
    assert int(m0_rh_notes[0].findtext("duration")) == 12
    assert _voice_duration_sums_by_measure(root)[0] == {"1": 12, "5": 12}


def test_cadenza_key_change_stability_and_simultaneous_aug_unisons(tmp_path: Path) -> None:
    """Chromatic post-silence cadenza preserves preceding key sig; 2-note aug unisons respell cleanly while clusters & cross-voice stay."""
    from scorer.pitch import (
        estimate_key_segments,
        fix_simultaneous_augmented_unisons,
        resolve_chord_augmented_unison_spellings,
    )

    # 1. Eb major (-3) for 36 bars -> silent bar 36 -> 6-bar chromatic C/Am/D# trill cadenza (NO F#)
    notes_k: List[QuantizedNote] = []
    eb_bar = [51, 55, 58, 63, 65, 67, 68, 70]  # Eb G Bb Eb F G Ab Bb
    for m in range(1, 37):
        t_bar = (m - 1) * 4.0
        for bi, p in enumerate(eb_bar):
            qn = _qn(f"eb_{m}_{bi}", p, t_bar + 0.5 * bi, 0.5, measure=m, bib=0.5 * bi)
            qn.onset_sec = (t_bar + 0.5 * bi) * 0.5
            qn.offset_sec = qn.onset_sec + 0.24
            notes_k.append(qn)
    # 6.0s silence gap at bar 37 (measure 37 empty), then bars 38..43 with E4/B4/D#5/A4 (zero F#!)
    cad_bar = [64, 71, 63, 64, 67, 69, 64, 71]
    for idx_c, m in enumerate(range(38, 44)):
        t_bar = (m - 1) * 4.0
        for bi, p in enumerate(cad_bar):
            qn = _qn(f"cad_{m}_{bi}", p, t_bar + 0.5 * bi, 0.5, measure=m, bib=0.5 * bi)
            qn.onset_sec = t_bar * 0.5 + 6.0 + bi * 0.25
            qn.offset_sec = qn.onset_sec + 0.24
            notes_k.append(qn)
    segs = estimate_key_segments(notes_k, initial_key=(-3, "major"), num_bars=43)
    assert segs == [(0, 43, -3, "major")]

    # 2. Simultaneous augmented unisons: E5+E#5 -> E5+F5, B5+B#5 -> B5+C6; 3-note chromatic cluster preserved
    sp_pairs = resolve_chord_augmented_unison_spellings(
        [76, 77, 83, 84],
        [("E", 0, 5), ("E", 1, 5), ("B", 0, 5), ("B", 1, 5)],
        key_fifths=4,
    )
    assert sp_pairs == [("E", 0, 5), ("F", 0, 5), ("B", 0, 5), ("C", 0, 6)]

    sp_cluster = resolve_chord_augmented_unison_spellings(
        [76, 77, 78],
        [("E", 0, 5), ("E", 1, 5), ("F", 1, 5)],
        key_fifths=4,
    )
    assert sp_cluster == [("E", 0, 5), ("E", 1, 5), ("F", 1, 5)]

    # 3. Same-voice E5+E#5 gets cleaned cleanly via export_musicxml, while cross-voice F#4 vs F4 stays!
    grid = _simple_grid(num_bars=1, ts=TimeSignature(4, 4), bpm=120.0)
    chord_notes = [
        _qn("e5", 76, 0.0, 2.0, measure=1, bib=0.0, staff=1, voice=1, step="E", alter=0, octave=5),
        _qn("es5", 77, 0.0, 2.0, measure=1, bib=0.0, staff=1, voice=1, step="E", alter=1, octave=5),
        _qn("fs4", 66, 2.0, 2.0, measure=1, bib=2.0, staff=1, voice=1, step="F", alter=1, octave=4),
        _qn("fn4", 65, 2.0, 2.0, measure=1, bib=2.0, staff=1, voice=2, step="F", alter=0, octave=4),
    ]
    assert fix_simultaneous_augmented_unisons([chord_notes[0], chord_notes[1]], default_fifths=4) == 1
    assert (chord_notes[1].step, chord_notes[1].alter, chord_notes[1].octave) == ("F", 0, 5)
    # Restore E#5 on chord_notes[1] to verify build_musicxml_tree's safeguard independently
    chord_notes[1].step, chord_notes[1].alter, chord_notes[1].octave = "E", 1, 5
    res_au = ScoreResult(beat_grid=grid, key_fifths=4, key_mode="major", notes=chord_notes, pedal_lines=[])
    xml_au = tmp_path / "aug_unison_safeguard.musicxml"
    export_musicxml(res_au, xml_au)
    assert validate_musicxml(xml_au)["valid"] is True
    root_au = ET.parse(str(xml_au)).getroot()
    beat1_steps = [
        (n.findtext("pitch/step"), int(n.findtext("pitch/alter", "0")), int(n.findtext("pitch/octave")))
        for n in root_au.findall("./part/measure[@number='1']/note")
        if n.find("pitch") is not None and n.findtext("staff") == "1" and n.findtext("voice") == "1"
    ][:2]
    assert beat1_steps == [("E", 0, 5), ("F", 0, 5)]
    v2_fn4 = [
        n for n in root_au.findall("./part/measure[@number='1']/note")
        if n.find("pitch") is not None and n.findtext("voice") == "2"
    ][0]
    assert v2_fn4.findtext("pitch/step") == "F"
    assert v2_fn4.findtext("accidental") == "natural"


def test_astra_regression_edge_cases_ties_tempo_pickups_and_tuplets(tmp_path: Path) -> None:
    """Regression coverage for edge cases caught during review:

    - Live same-voice continuation vs clamped prior tail (no false drop of re-attack's continuation)
    - Cross-bar overflow voice tie continuity
    - Synced 3/8 inside 9/8 keeps <sound tempo> and metronome pulse constant + unsyncable length gets implicit='yes'
    - Trimmed pickup preserves global beat-phase beaming, clips pre-trim pedals cleanly, omits empty m0
    - 9/16 forbids half/quarter notes; complete 16+16+16 quarter-triplet emits paired tuplet brackets
    - Tied augmented unison (E4+E#4 across barline) respells both tie segments identically
    - Cross-repeat grace note does not vanish into dropped pass2; trailing silence doesn't fool cadenza key guard
    """
    from scorer.musicxml import _decompose_span_for_metre
    from scorer.pitch import estimate_key_segments
    from scorer.types import PedalLine

    # 1. P1 #1: Same-pitch re-attack in voice 1 where first C4 gets clamped, second C4 crosses beat 2 split into beat 3
    grid_tie = _simple_grid(num_bars=2, ts=TimeSignature(4, 4), bpm=120.0)
    notes_p1_1 = [
        _qn("c_first", 60, 1.0, 2.0, measure=1, bib=1.0, staff=1, voice=1),   # [24..48) + [48..72)
        _qn("c_reatt", 60, 1.5, 2.0, measure=1, bib=1.5, staff=1, voice=1),   # [36..48) + [48..84)
    ]
    xml_p1_1 = tmp_path / "p1_1_live_cont.musicxml"
    export_musicxml(ScoreResult(beat_grid=grid_tie, key_fifths=0, key_mode="major", notes=notes_p1_1, pedal_lines=[]), xml_p1_1, tidy_micro_rests=False)
    v_p1_1 = validate_musicxml(xml_p1_1)
    assert v_p1_1["valid"] is True
    assert v_p1_1["partitura_notes"] == 2
    assert v_p1_1["tie_starts"] == v_p1_1["tie_stops"]

    # 2. P1 #2: Cross-bar overflowing C5 re-routed in m2 to overflow lane keeps contiguous tie across mid-bar split in m3
    grid_3b = _simple_grid(num_bars=3, ts=TimeSignature(4, 4), bpm=120.0)
    notes_p1_2 = [
        _qn("g4_cross", 67, 2.0, 3.0, measure=1, bib=2.0, staff=1, voice=1, step="G"),  # m1 [2..4) + m2 [0..1) in v1
        _qn("c5_ovf", 72, 4.0, 6.5, measure=2, bib=0.0, staff=1, voice=1, step="C", octave=5),  # m2 [0..4)->v2 + m3 [0..2)+[2..2.5)->v2
        _qn("g5_m3", 79, 8.0, 4.0, measure=3, bib=0.0, staff=1, voice=1, step="G", octave=5),  # m3 [0..4) in v1 (untouched!)
    ]
    xml_p1_2 = tmp_path / "p1_2_cross_bar_ovf.musicxml"
    export_musicxml(ScoreResult(beat_grid=grid_3b, key_fifths=0, key_mode="major", notes=notes_p1_2, pedal_lines=[]), xml_p1_2, tidy_micro_rests=False)
    v_p1_2 = validate_musicxml(xml_p1_2)
    assert v_p1_2["valid"] is True
    assert v_p1_2["partitura_notes"] == 3
    assert v_p1_2["tie_starts"] == v_p1_2["tie_stops"] == 3
    assert _extract_partitura_notes(xml_p1_2) == [(67, 2.0, 3.0), (72, 4.0, 6.5), (79, 8.0, 4.0)]

    # 3. P1 #3 & P2 #5: Synced 3/8 inside 9/8 keeps <sound tempo='90'>; unsyncable 100-tick bar in 4/4 gets implicit='yes'
    grid_98 = _simple_grid(num_bars=3, ts=TimeSignature(9, 8), bpm=60.0)
    notes_38 = [
        _qn("m1", 60, 0.0, 4.5, measure=1, bib=0.0),
        _qn("m2", 62, 4.5, 1.5, measure=2, bib=0.0, step="D"),
        _qn("m3", 64, 6.0, 4.5, measure=3, bib=0.0, step="E"),
    ]
    res_38 = ScoreResult(
        beat_grid=grid_98,
        key_fifths=0,
        key_mode="major",
        notes=notes_38,
        pedal_lines=[],
        metadata={"bar_start_quarters": [0.0, 4.5, 6.0, 10.5]},
    )
    xml_38 = tmp_path / "p1_3_synced_3_8.musicxml"
    export_musicxml(res_38, xml_38)
    assert validate_musicxml(xml_38)["valid"] is True
    root_38 = ET.parse(str(xml_38)).getroot()
    metronomes = root_38.findall(".//measure/direction/direction-type/metronome")
    assert len(metronomes) == 1  # NO spurious beat-unit tempo jump on synced 3/8 bar m2!
    assert root_38.find(".//measure/direction/sound").attrib["tempo"] == "90"

    grid_unsync = _simple_grid(num_bars=2, ts=TimeSignature(4, 4), bpm=120.0)
    res_unsync = ScoreResult(
        beat_grid=grid_unsync,
        key_fifths=0,
        key_mode="major",
        notes=[_qn("u1", 60, 0.0, 100.0 / 24.0, measure=1), _qn("u2", 62, 100.0 / 24.0, 4.0, measure=2, step="D")],
        pedal_lines=[],
        metadata={"bar_start_quarters": [0.0, 100.0 / 24.0, 196.0 / 24.0]},
    )
    xml_unsync = tmp_path / "p2_5_unsync_implicit.musicxml"
    export_musicxml(res_unsync, xml_unsync)
    assert validate_musicxml(xml_unsync)["valid"] is True
    root_unsync = ET.parse(str(xml_unsync)).getroot()
    assert root_unsync.find("./part/measure[@number='1']").attrib.get("implicit") == "yes"
    assert root_unsync.find("./part/measure[@number='2']").attrib.get("implicit") is None

    # 4. P2 #1, #2, #3: Silent pickup omitted; trimmed 4/4 pickup keeps beat boundary phase & pedal bounds
    grid_pu_empty = BeatGrid(
        beats_sec=[i * 0.5 for i in range(6)],
        downbeats_sec=[0.5],
        downbeat_indices=[1],
        time_signature=TimeSignature(4, 4),
        pickup_beats=1,
        tempo_bpm_median=120.0,
    )
    res_pu_empty = ScoreResult(
        beat_grid=grid_pu_empty,
        key_fifths=0,
        key_mode="major",
        notes=[_qn("m1_start", 60, 1.0, 4.0, measure=1)],
        pedal_lines=[PedalLine(onset_beat=1.0, offset_beat=4.0, onset_quarter=1.0, offset_quarter=4.0)],
    )
    xml_pu_empty = tmp_path / "p2_3_silent_pu.musicxml"
    export_musicxml(res_pu_empty, xml_pu_empty)
    assert validate_musicxml(xml_pu_empty)["valid"] is True
    assert ET.parse(str(xml_pu_empty)).getroot().find("./part/measure[@number='0']") is None

    grid_pu_phase = BeatGrid(
        beats_sec=[i * 0.5 for i in range(8)],
        downbeats_sec=[1.0],
        downbeat_indices=[2],
        time_signature=TimeSignature(4, 4),
        pickup_beats=2,
        tempo_bpm_median=120.0,
    )
    # Notes start at + of beat 1 (0.5q = 12 divs) with eighth on [12,24) and two eighths [24,36),[36,48) + pre-trim pedal
    notes_pu_phase = [
        _qn("p1", 60, 0.5, 0.5, measure=0, bib=0.5),
        _qn("p2", 62, 1.0, 0.5, measure=0, bib=1.0, step="D"),
        _qn("p3", 64, 1.5, 0.5, measure=0, bib=1.5, step="E"),
        _qn("m1", 65, 2.0, 4.0, measure=1, bib=0.0, step="F"),
    ]
    pedals_pu = [
        PedalLine(onset_beat=0.0, offset_beat=0.4, onset_quarter=0.1, offset_quarter=0.4),  # before pu_trim_start -> skipped
        PedalLine(onset_beat=0.25, offset_beat=2.5, onset_quarter=0.25, offset_quarter=2.5),  # spans trim start -> clipped safely
    ]
    xml_pu_phase = tmp_path / "p2_1_2_trimmed_pu_phase.musicxml"
    export_musicxml(ScoreResult(beat_grid=grid_pu_phase, key_fifths=0, key_mode="major", notes=notes_pu_phase, pedal_lines=pedals_pu), xml_pu_phase)
    val_pu_phase = validate_musicxml(xml_pu_phase)
    assert val_pu_phase["valid"] is True
    assert val_pu_phase["pedal_starts"] == val_pu_phase["pedal_stops"] == 1
    m0_notes_ph = [
        n for n in ET.parse(str(xml_pu_phase)).getroot().find("./part/measure[@number='0']").findall("note")
        if n.find("pitch") is not None and n.findtext("staff") == "1"
    ]
    # [12,24) is NOT beamed into beat 2 ([24,36)+[36,48)), which beam together as begin/end
    assert [n.findtext("beam") for n in m0_notes_ph] == [None, "begin", "end"]

    # 5. P2 #6 & #7: 9/16 forbids half/quarter notes; complete quarter-note triplet (16+16+16) gets bracketed
    parts_916 = _decompose_span_for_metre(0, 54, TimeSignature(9, 16), 18, 54, is_rest=False)
    assert all(d not in (96, 48, 24) for _, d in parts_916)
    assert sum(d for _, d in parts_916) == 54

    notes_qtrip = [
        _qn("qt1", 60, 0.0, 2.0 / 3.0, measure=1, bib=0.0),
        _qn("qt2", 62, 2.0 / 3.0, 2.0 / 3.0, measure=1, bib=2.0 / 3.0, step="D"),
        _qn("qt3", 64, 4.0 / 3.0, 2.0 / 3.0, measure=1, bib=4.0 / 3.0, step="E"),
    ]
    xml_qtrip = tmp_path / "p2_7_qtrip.musicxml"
    export_musicxml(ScoreResult(beat_grid=_simple_grid(1), key_fifths=0, key_mode="major", notes=notes_qtrip, pedal_lines=[]), xml_qtrip)
    assert validate_musicxml(xml_qtrip)["valid"] is True
    root_qtrip = ET.parse(str(xml_qtrip)).getroot()
    assert len(root_qtrip.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root_qtrip.findall(".//notations/tuplet[@type='stop']")) == 1
    assert [int(n.findtext("duration")) for n in root_qtrip.findall("./part/measure[@number='1']/note") if n.find("pitch") is not None][:3] == [16, 16, 16]

    # 6. P2 #8 & #9: Repeat-boundary grace stays in kept m1 instead of vanishing into dropped pass2; tied E4+E#4 respells both ends
    grid_rep = _simple_grid(num_bars=3, ts=TimeSignature(4, 4), bpm=120.0)
    notes_rep = [
        _qn("m1_e", 64, 0.0, 4.0, measure=1, bib=0.0, step="E"),
        _qn("m1_g", 67, 4.0 - 2.0 / 24.0, 0.1, measure=1, bib=3.9, step="G", is_grace=True, onset_sec=1.96),
        _qn("m2_c", 60, 4.0, 4.0, measure=2, bib=0.0, step="C"),
        _qn("m3_a", 69, 8.0, 4.0, measure=3, bib=0.0, step="A"),
    ]
    res_rep = ScoreResult(
        beat_grid=grid_rep,
        key_fifths=0,
        key_mode="major",
        notes=notes_rep,
        pedal_lines=[],
        metadata={
            "repeat_map": {
                "folded": True,
                "repeats": [{"unfolded_pass1": [1, 1], "unfolded_pass2": [2, 2], "kept_pass": 1}],
            }
        },
    )
    xml_rep = tmp_path / "p2_8_repeat_grace.musicxml"
    export_musicxml(res_rep, xml_rep, detect_repeats=False)
    assert validate_musicxml(xml_rep)["valid"] is True
    assert len(ET.parse(str(xml_rep)).getroot().findall("./part/measure[@number='1']/note/grace")) == 1

    notes_au_tie = [
        _qn("au_e4", 64, 3.0, 2.0, measure=1, bib=3.0, step="E", alter=0, octave=4),
        _qn("au_es4", 65, 3.0, 2.0, measure=1, bib=3.0, step="E", alter=1, octave=4),
    ]
    xml_au_tie = tmp_path / "p2_9_aug_tie.musicxml"
    export_musicxml(ScoreResult(beat_grid=_simple_grid(2), key_fifths=4, key_mode="major", notes=notes_au_tie, pedal_lines=[]), xml_au_tie)
    assert validate_musicxml(xml_au_tie)["valid"] is True
    au_tie_steps = [
        (n.findtext("pitch/step"), int(n.findtext("pitch/alter", "0")), int(n.findtext("pitch/octave")))
        for n in ET.parse(str(xml_au_tie)).getroot().findall(".//measure/note")
        if n.find("pitch") is not None
    ]
    assert au_tie_steps == [("E", 0, 4), ("F", 0, 4), ("E", 0, 4), ("F", 0, 4)]

    # 7. P2 #10: Trailing silent bars appended via num_bars do not trick cadenza guard into accepting 2 active bars as >=8
    eb_notes: List[QuantizedNote] = []
    for m in range(1, 37):
        t_bar = (m - 1) * 4.0
        for bi, p in enumerate([51, 55, 58, 63]):
            qn = _qn(f"t_eb_{m}_{bi}", p, t_bar + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = (t_bar + bi) * 0.5
            qn.offset_sec = qn.onset_sec + 0.4
            eb_notes.append(qn)
    for m in range(38, 40):
        t_bar = (m - 1) * 4.0
        for bi, p in enumerate([64, 67, 71, 63]):
            qn = _qn(f"t_cad_{m}_{bi}", p, t_bar + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = t_bar * 0.5 + 6.0 + bi * 0.25
            qn.offset_sec = qn.onset_sec + 0.2
            eb_notes.append(qn)
    assert estimate_key_segments(eb_notes, initial_key=(-3, "major"), num_bars=48) == [(0, 48, -3, "major")]


def test_astra_round2_overfull_grid_cut_time_3_16_harmonic_minor_and_grace_unisons(tmp_path: Path) -> None:
    """Verify fixes for round-2 edge cases:

    - Overfull 4/4 legacy-grid measure with qpb=2.0 keeps 8q length without shifting later barlines
    - Repeat-map playthrough timeline uses nominal tempo qpb after synced compound 3/8 bars
    - Cut time (2/2) preserves complete quarter-note triplets (16+16+16) with tuplet brackets
    - Synced 1-beat 3/16 inside 9/16 keeps dotted-eighth compound beaming
    - Harmonic minor post-silence V7 -> i coda (G# leading tone) is accepted cleanly
    - Simultaneous grace chord augmented unisons respell in both fix_simultaneous_augmented_unisons & MusicXML export
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.pitch import estimate_key_segments, fix_simultaneous_augmented_unisons
    from scorer.repeats import detect_repeat_sections

    # 1. Overfull legacy-grid 4/4 bar with qpb=2.0
    g_ovf = BeatGrid(
        beats_sec=list(range(11)),
        downbeats_sec=[0.0, 2.0, 6.0, 8.0, 10.0],
        downbeat_indices=[0, 2, 6, 8, 10],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    n_ovf = _qn("b3_start", 60, 12.0, 2.0, measure=3, bib=0.0)
    res_ovf = ScoreResult(g_ovf, 0, "major", [n_ovf], [], metadata={"metre_qpb_segments": [(0, 5, 2.0)]})
    lay_ovf = _build_measure_layout(res_ovf)
    assert lay_ovf.starts == {1: 0, 2: 96, 3: 288}
    assert lay_ovf.ends[2] == 288
    assert lay_ovf.div_to_measure_rel(288) == (3, 0)

    # 2. Repeat-map timeline preserves dotted-quarter beat timing across synced 3/8 inside 9/8
    grid_98 = _simple_grid(num_bars=3, ts=TimeSignature(9, 8), bpm=60.0)
    res_rep98 = ScoreResult(
        grid_98,
        0,
        "major",
        [
            _qn("m1", 60, 0.0, 4.5, measure=1, bib=0.0),
            _qn("m2", 62, 4.5, 1.5, measure=2, bib=0.0, step="D"),
            _qn("m3", 64, 6.0, 4.5, measure=3, bib=0.0, step="E"),
        ],
        [],
        metadata={"bar_start_quarters": [0.0, 4.5, 6.0, 10.5]},
    )
    rm98 = detect_repeat_sections(res_rep98)
    assert abs(float(rm98["playthrough_timeline"][-1]["end_sec"]) - 7.0) < 1e-6

    # 3. Cut time (2/2) keeps quarter-note triplets (16+16+16) unfragmented & bracketed
    grid_22 = _simple_grid(num_bars=1, ts=TimeSignature(2, 2), bpm=80.0)
    notes_22 = [
        _qn("cqt1", 60, 0.0, 2.0 / 3.0, measure=1, bib=0.0),
        _qn("cqt2", 62, 2.0 / 3.0, 2.0 / 3.0, measure=1, bib=2.0 / 3.0, step="D"),
        _qn("cqt3", 64, 4.0 / 3.0, 2.0 / 3.0, measure=1, bib=4.0 / 3.0, step="E"),
    ]
    xml_22 = tmp_path / "cut_time_qtrip.musicxml"
    export_musicxml(ScoreResult(grid_22, 0, "major", notes_22, []), xml_22)
    assert validate_musicxml(xml_22)["valid"] is True
    root_22 = ET.parse(str(xml_22)).getroot()
    m1_22 = [n for n in root_22.findall("./part/measure[@number='1']/note") if n.find("pitch") is not None]
    assert [int(n.findtext("duration")) for n in m1_22][:3] == [16, 16, 16]
    assert len(root_22.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root_22.findall(".//notations/tuplet[@type='stop']")) == 1

    # 4. Synced 1-beat 3/16 bar inside 9/16 keeps compound dotted-eighth beaming
    grid_916 = _simple_grid(num_bars=3, ts=TimeSignature(9, 16), bpm=80.0)
    notes_316 = [
        _qn("n1", 60, 0.0, 2.25, measure=1, bib=0.0),
        _qn("s1", 62, 2.25, 0.25, measure=2, bib=0.0, step="D"),
        _qn("s2", 64, 2.50, 0.25, measure=2, bib=0.25, step="E"),
        _qn("s3", 65, 2.75, 0.25, measure=2, bib=0.50, step="F"),
        _qn("n3", 67, 3.0, 2.25, measure=3, bib=0.0, step="G"),
    ]
    xml_316 = tmp_path / "synced_3_16.musicxml"
    export_musicxml(
        ScoreResult(grid_916, 0, "major", notes_316, [], metadata={"bar_start_quarters": [0.0, 2.25, 3.0, 5.25]}),
        xml_316,
    )
    assert validate_musicxml(xml_316)["valid"] is True
    m2_316 = [
        n for n in ET.parse(str(xml_316)).getroot().findall("./part/measure[@number='2']/note")
        if n.find("pitch") is not None
    ]
    assert [n.findtext("beam") for n in m2_316] == ["begin", "continue", "end"]

    # 5. Short post-silence harmonic minor coda (E7 -> Am with G# leading tone) is accepted cleanly
    hm_notes: List[QuantizedNote] = []
    for m in range(1, 13):
        t_b = (m - 1) * 4.0
        for bi, p in enumerate([51, 55, 58, 63]):
            qn = _qn(f"hm_eb_{m}_{bi}", p, t_b + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = t_b + bi
            qn.offset_sec = qn.onset_sec + 0.9
            hm_notes.append(qn)
    # Silence bar 13 (t=48..58s), then 4 bars E7 -> A minor (8 chords / 8 eighth notes per bar -> G# = 12.5%)
    am_seq = [64, 68, 71, 62, 69, 72, 64, 69]  # E G# B D A C E A (G# = 1/8 = 12.5%!)
    for idx_m, m in enumerate(range(14, 18)):
        t_b = 58.0 + idx_m * 4.0
        for bi, p in enumerate(am_seq):
            qn = _qn(f"hm_am_{m}_{bi}", p, (m - 1) * 4.0 + 0.5 * bi, 0.5, measure=m, bib=0.5 * bi)
            qn.onset_sec = t_b + 0.5 * bi
            qn.offset_sec = qn.onset_sec + 0.45
            hm_notes.append(qn)
    hm_segs = estimate_key_segments(hm_notes, initial_key=(-3, "major"), num_bars=17)
    assert hm_segs == [(0, 13, -3, "major"), (13, 17, 0, "minor")]

    # 6. Simultaneous grace chord E4 + E#4 respells cleanly to E4 + F4
    g_notes = [
        _qn("ge", 64, 0.0, 0.1, measure=1, bib=0.0, step="E", alter=0, octave=4, is_grace=True, onset_sec=0.0),
        _qn("ges", 65, 0.0, 0.1, measure=1, bib=0.0, step="E", alter=1, octave=4, is_grace=True, onset_sec=0.0),
        _qn("m_a", 69, 0.0, 4.0, measure=1, bib=0.0, step="A", alter=0, octave=4),
    ]
    assert fix_simultaneous_augmented_unisons(g_notes[:2], default_fifths=0) == 1
    assert (g_notes[1].step, g_notes[1].alter, g_notes[1].octave) == ("F", 0, 4)
    g_notes[1].step, g_notes[1].alter, g_notes[1].octave = "E", 1, 4
    xml_gr = tmp_path / "grace_aug.musicxml"
    export_musicxml(ScoreResult(_simple_grid(1), 0, "major", g_notes, []), xml_gr)
    assert validate_musicxml(xml_gr)["valid"] is True
    gr_steps = [
        (n.findtext("pitch/step"), int(n.findtext("pitch/alter", "0")), int(n.findtext("pitch/octave")))
        for n in ET.parse(str(xml_gr)).getroot().findall("./part/measure[@number='1']/note")
        if n.find("grace") is not None
    ]
    assert gr_steps == [("E", 0, 4), ("F", 0, 4)]


def test_astra_round3_overflow_chord_sparse_overfull_subdiv_clock_tuplets_and_dm_coda(tmp_path: Path) -> None:
    """Verify fixes for round-3 edge cases caught by Astra:

    - Overflow chord in m2 does not merge unequal post-barline continuation durations into same voice
    - Sparse overfull legacy 4/4 bar (0..8q) does not get falsely split across a nonexistent barline
    - Repeat-map timeline uses legacy grid's subdivision beat clock when metre_qpb_segments is display-only
    - Cut-time quarter-note triplet with middle rest keeps a single 16-div triplet quarter rest
    - Quarter-note triplet starting on beat 2 of 3/4 stays 16+16+16 with a single bracket
    - Transposed harmonic-minor A7->Dm post-silence coda (omitting Bb) is still accepted as D minor
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.pitch import estimate_key_segments
    from scorer.repeats import detect_repeat_sections

    # 1. Overflow chord vs E5 in v2 with unequal m3 tails (C5=6.5q vs E5=5.0q)
    grid_3b = _simple_grid(num_bars=3, ts=TimeSignature(4, 4), bpm=120.0)
    notes_ovf3 = [
        _qn("g4_cross", 67, 2.0, 3.0, measure=1, bib=2.0, staff=1, voice=1, step="G"),
        _qn("c5_ovf", 72, 4.0, 6.5, measure=2, bib=0.0, staff=1, voice=1, step="C", octave=5),
        _qn("e5_v2", 76, 4.0, 5.0, measure=2, bib=0.0, staff=1, voice=2, step="E", octave=5),
    ]
    xml_ovf3 = tmp_path / "r3_overflow_chord.musicxml"
    export_musicxml(ScoreResult(grid_3b, 0, "major", notes_ovf3, []), xml_ovf3, tidy_micro_rests=False)
    v_ovf3 = validate_musicxml(xml_ovf3)
    assert v_ovf3["valid"] is True
    assert v_ovf3["partitura_notes"] == 3
    assert _extract_partitura_notes(xml_ovf3) == [(67, 2.0, 3.0), (72, 4.0, 6.5), (76, 4.0, 5.0)]

    # 2. Sparse overfull legacy bar [0, 4] with 1 long note (0..8q) stays 1 bar of 192 divs
    g_sp = BeatGrid(
        beats_sec=[0.0, 1.0, 2.0, 3.0, 4.0],
        downbeats_sec=[0.0, 4.0],
        downbeat_indices=[0, 4],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    n_sp = _qn("sp_hold", 60, 0.0, 8.0, measure=1, bib=0.0)
    lay_sp = _build_measure_layout(ScoreResult(g_sp, 0, "major", [n_sp], [], metadata={"metre_qpb_segments": [(0, 2, 2.0)]}))
    assert lay_sp.last_measure == 1 and lay_sp.length(1) == 192

    # 3. Legacy 3/8 grid indexed in eighth-note beats (1/3s apart) with display dotted-quarter qpb=1.5 ends at 2.0s
    g_38 = BeatGrid(
        beats_sec=[k / 3.0 for k in range(7)],
        downbeats_sec=[0.0, 1.0, 2.0],
        downbeat_indices=[0, 3, 6],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_38_clk = ScoreResult(
        g_38,
        0,
        "major",
        [_qn("n1", 60, 0.0, 1.5, measure=1), _qn("n2", 62, 1.5, 1.5, measure=2, step="D")],
        [],
        metadata={"metre_qpb_segments": [(0, 3, 1.5)]},
    )
    rm_38 = detect_repeat_sections(res_38_clk)
    assert abs(float(rm_38["playthrough_timeline"][-1]["end_sec"]) - 2.0) < 1e-6

    # 4. Cut-time (2/2) quarter-note triplet with middle rest keeps single 16-div rest & paired bracket
    grid_22 = _simple_grid(num_bars=1, ts=TimeSignature(2, 2), bpm=80.0)
    notes_22_rest = [
        _qn("r22_0", 60, 0.0, 2.0 / 3.0, measure=1, bib=0.0),
        _qn("r22_2", 64, 4.0 / 3.0, 2.0 / 3.0, measure=1, bib=4.0 / 3.0, step="E"),
    ]
    xml_22_r = tmp_path / "r3_cut_trip_rest.musicxml"
    export_musicxml(ScoreResult(grid_22, 0, "major", notes_22_rest, []), xml_22_r)
    assert validate_musicxml(xml_22_r)["valid"] is True
    root_22_r = ET.parse(str(xml_22_r)).getroot()
    m1_r = root_22_r.findall("./part/measure[@number='1']/note")
    m1_rh_seq = [(n.find("rest") is not None, int(n.findtext("duration")), n.findtext("type")) for n in m1_r if n.findtext("staff") == "1"]
    assert m1_rh_seq[:3] == [(False, 16, "quarter"), (True, 16, "quarter"), (False, 16, "quarter")]
    assert len(root_22_r.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root_22_r.findall(".//notations/tuplet[@type='stop']")) == 1

    # 5. Quarter-note triplet on beat 2 of 3/4 stays 16+16+16 with one paired bracket
    grid_34 = _simple_grid(num_bars=1, ts=TimeSignature(3, 4), bpm=120.0)
    notes_34_b2 = [
        _qn("b1", 60, 0.0, 1.0, measure=1, bib=0.0),
        _qn("t1", 62, 1.0, 2.0 / 3.0, measure=1, bib=1.0, step="D"),
        _qn("t2", 64, 1.0 + 2.0 / 3.0, 2.0 / 3.0, measure=1, bib=1.0 + 2.0 / 3.0, step="E"),
        _qn("t3", 65, 1.0 + 4.0 / 3.0, 2.0 / 3.0, measure=1, bib=1.0 + 4.0 / 3.0, step="F"),
    ]
    xml_34 = tmp_path / "r3_3_4_b2_qtrip.musicxml"
    export_musicxml(ScoreResult(grid_34, 0, "major", notes_34_b2, []), xml_34)
    assert validate_musicxml(xml_34)["valid"] is True
    root_34 = ET.parse(str(xml_34)).getroot()
    rh_34_durs = [int(n.findtext("duration")) for n in root_34.findall("./part/measure[@number='1']/note") if n.findtext("staff") == "1"]
    assert rh_34_durs == [24, 16, 16, 16]
    assert len(root_34.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root_34.findall(".//notations/tuplet[@type='stop']")) == 1

    # 6. Transposed harmonic-minor A7 -> Dm coda (+5 from Am) accepted cleanly as D minor (-1)
    dm_notes: List[QuantizedNote] = []
    for m in range(1, 13):
        t_b = (m - 1) * 4.0
        for bi, p in enumerate([51, 55, 58, 63]):
            qn = _qn(f"dm_eb_{m}_{bi}", p, t_b + bi, 1.0, measure=m, bib=float(bi))
            qn.onset_sec = t_b + bi
            qn.offset_sec = qn.onset_sec + 0.9
            dm_notes.append(qn)
    dm_seq = [69, 73, 76, 67, 74, 77, 69, 74]  # A7 -> Dm (C# leading tone, omits Bb)
    for idx_m, m in enumerate(range(14, 18)):
        t_b = 58.0 + idx_m * 4.0
        for bi, p in enumerate(dm_seq):
            qn = _qn(f"hm_dm_{m}_{bi}", p, (m - 1) * 4.0 + 0.5 * bi, 0.5, measure=m, bib=0.5 * bi)
            qn.onset_sec = t_b + 0.5 * bi
            qn.offset_sec = qn.onset_sec + 0.45
            dm_notes.append(qn)
    assert estimate_key_segments(dm_notes, initial_key=(-3, "major"), num_bars=17) == [(0, 13, -3, "major"), (13, 17, -1, "minor")]


def test_astra_round4_cross_bar_future_lane_explicit_bar_clock_and_subdiv_pickup(tmp_path: Path) -> None:
    """Verify fixes for round-4 P2 edge cases:

    - Cross-bar overflow lane selection avoids voices occupied in m+1 before release (C5 preserves full 6.5q)
    - Explicit bar_start_quarters overrides containment tie-break when determining subdivision grid_qpb clock
    - Legacy subdivision-ticked grid (e.g. 3/8 eighth ticks + qpb=1.5) sizes pickup_beats using the grid clock
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.repeats import detect_repeat_sections

    # 1. C5 [4, 10.5) overflows from m2 v1 while E5 attacks at q=8.5 in m3 v2 -> C5 chooses free v3 (full 6.5q)
    grid_3b = _simple_grid(num_bars=3, ts=TimeSignature(4, 4), bpm=120.0)
    notes_r4 = [
        _qn("g4", 67, 2.0, 3.0, measure=1, bib=2.0, staff=1, voice=1, step="G"),
        _qn("c5", 72, 4.0, 6.5, measure=2, bib=0.0, staff=1, voice=1, step="C", octave=5),
        _qn("e5", 76, 8.5, 1.0, measure=3, bib=0.5, staff=1, voice=2, step="E", octave=5),
    ]
    xml_r4 = tmp_path / "r4_future_lane.musicxml"
    export_musicxml(ScoreResult(grid_3b, 0, "major", notes_r4, []), xml_r4, tidy_micro_rests=False)
    v_r4 = validate_musicxml(xml_r4)
    assert v_r4["valid"] is True
    assert v_r4["partitura_notes"] == 3
    assert _extract_partitura_notes(xml_r4) == [(67, 2.0, 3.0), (72, 4.0, 6.5), (76, 8.5, 1.0)]

    # 2. Explicit bar_start_quarters=[0, 1.5, 3] with sustained cross-bar note on 3/8 eighth-tick grid ends at 2.0s
    g_38_exp = BeatGrid(
        beats_sec=[k / 3.0 for k in range(7)],
        downbeats_sec=[0.0, 1.0, 2.0],
        downbeat_indices=[0, 3, 6],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_38_exp = ScoreResult(
        g_38_exp,
        0,
        "major",
        [_qn("tie_across", 60, 0.0, 3.0, measure=1)],
        [],
        metadata={"bar_start_quarters": [0.0, 1.5, 3.0], "metre_qpb_segments": [(0, 3, 1.5)]},
    )
    rm_exp = detect_repeat_sections(res_38_exp)
    assert abs(float(rm_exp["playthrough_timeline"][-1]["end_sec"]) - 2.0) < 1e-6

    # 3. Legacy 3/8 grid with eighth-note ticks, pickup_beats=1, downbeats=[1, 4, 7], qpb=1.5 -> m1 starts at div 12
    g_38_pu = BeatGrid(
        beats_sec=[k / 3.0 for k in range(8)],
        downbeats_sec=[1.0 / 3.0, 4.0 / 3.0, 7.0 / 3.0],
        downbeat_indices=[1, 4, 7],
        time_signature=TimeSignature(3, 8),
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    n_pu = _qn("pu", 60, 0.0, 0.5, measure=0)
    n_db1 = _qn("db1", 62, 0.5, 1.5, measure=1, step="D")
    lay_pu = _build_measure_layout(ScoreResult(g_38_pu, 0, "major", [n_pu, n_db1], [], metadata={"metre_qpb_segments": [(0, 3, 1.5)]}))
    assert lay_pu.starts[0] == 0 and lay_pu.ends[0] == 12 and lay_pu.starts[1] == 12
    assert lay_pu.div_to_measure_rel(12) == (1, 0)


def test_astra_round5_stage_a_tail_chord_short_grid_pickup_and_mixed_clock(tmp_path: Path) -> None:
    """Verify fixes for round-5 P2 edge cases:

    - Stage A unequal continuation vs fresh bar-ending chord (C4 [3,9) + D4 [4,10) in v1) splits cleanly into v1/v2
    - Explicit bar_start_quarters=[0.5, 2.0] with 1 observed downbeat & pickup_beats=1 sizes pickup to div 12
    - Mixed-metre repeat clock selects grid_qpb per bar (eighth-tick 3/8 bars + half-tick 4/4 bar -> exact 4.0s end)
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.repeats import detect_repeat_sections

    # 1. C4 [3, 9) and D4 [4, 10) both in v1 -> Stage A separates unequal m3 tails into v1 & v2
    grid_3b = _simple_grid(num_bars=3, ts=TimeSignature(4, 4), bpm=120.0)
    notes_st = [
        _qn("c4", 60, 3.0, 6.0, measure=1, bib=3.0, staff=1, voice=1, step="C"),
        _qn("d4", 62, 4.0, 6.0, measure=2, bib=0.0, staff=1, voice=1, step="D"),
    ]
    xml_st = tmp_path / "r5_stage_a_chord.musicxml"
    export_musicxml(ScoreResult(grid_3b, 0, "major", notes_st, []), xml_st, tidy_micro_rests=False)
    v_st = validate_musicxml(xml_st)
    assert v_st["valid"] is True
    assert v_st["partitura_notes"] == 2
    assert _extract_partitura_notes(xml_st) == [(60, 3.0, 6.0), (62, 4.0, 6.0)]

    # 2. Short legacy 3/8 grid with 1 observed downbeat, pickup_beats=1, bar_start_quarters=[0.5, 2.0] -> m1 at div 12
    g_short = BeatGrid(
        beats_sec=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        downbeats_sec=[1.0 / 3.0],
        downbeat_indices=[1],
        time_signature=TimeSignature(3, 8),
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    res_short = ScoreResult(
        g_short,
        0,
        "major",
        [_qn("db1", 60, 0.5, 1.5, measure=1)],
        [],
        metadata={"bar_start_quarters": [0.5, 2.0], "metre_qpb_segments": [(0, 2, 1.5)]},
    )
    lay_short = _build_measure_layout(res_short)
    assert lay_short.starts[1] == 12
    assert lay_short.div_to_measure_rel(12) == (1, 0)

    # 3. Mixed-metre repeat clock: 2x 3/8 on eighth ticks + 1x 4/4 on half ticks with bar_start_quarters=[0, 1.5, 3, 7]
    g_mix = BeatGrid(
        beats_sec=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0, 3.0, 4.0],
        downbeats_sec=[0.0, 1.0, 2.0, 4.0],
        downbeat_indices=[0, 3, 6, 8],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_mix = ScoreResult(
        g_mix,
        0,
        "major",
        [_qn("m1", 60, 0.0, 1.5, measure=1), _qn("m2", 62, 1.5, 1.5, measure=2), _qn("m3", 64, 3.0, 4.0, measure=3)],
        [],
        metadata={
            "bar_start_quarters": [0.0, 1.5, 3.0, 7.0],
            "metre_segments": [(0, 2, TimeSignature(3, 8)), (2, 3, TimeSignature(4, 4))],
            "metre_qpb_segments": [(0, 2, 1.5), (2, 3, 2.0)],
        },
    )
    rm_mix = detect_repeat_sections(res_mix)
    assert abs(float(rm_mix["playthrough_timeline"][-1]["end_sec"]) - 4.0) < 1e-6


def test_astra_round6_9_8_multibar_chord_zero_barstart_omitted_pickup_clock_and_short_override(tmp_path: Path) -> None:
    """Verify fixes for round-6 P2 edge cases:

    - Multi-segment compound 9/8 bar (C4 [3,10) + D4 [4.5,11) in v1) separates unequal bar-crossing tails at initial onset
    - Explicit bar_start_quarters=[0, 4, 8] takes precedence over stale pickup_beats=1
    - Short legacy 3/8 grid with omitted silent pickup & 1 observed downbeat computes exact 0.3333..1.3333s timestamps
    - Shorter display override (0.5 in 6/8 on 1.5q grid ticks) resolves exact 6.0s timeline end
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.repeats import detect_repeat_sections

    # 1. 9/8: C4 [3, 10) + D4 [4.5, 11) in same voice v1 preserve full 7.0q & 6.5q durations
    grid_98 = _simple_grid(num_bars=3, ts=TimeSignature(9, 8), bpm=60.0)
    notes_98_ch = [
        _qn("c4_98", 60, 3.0, 7.0, measure=1, bib=2.0, staff=1, voice=1, step="C"),
        _qn("d4_98", 62, 4.5, 6.5, measure=2, bib=0.0, staff=1, voice=1, step="D"),
    ]
    xml_98_ch = tmp_path / "r6_9_8_chord.musicxml"
    export_musicxml(ScoreResult(grid_98, 0, "major", notes_98_ch, []), xml_98_ch, tidy_micro_rests=False)
    v_98 = validate_musicxml(xml_98_ch)
    assert v_98["valid"] is True
    assert v_98["partitura_notes"] == 2
    assert _extract_partitura_notes(xml_98_ch) == [(60, 3.0, 7.0), (62, 4.5, 6.5)]

    # 2. bar_start_quarters=[0, 4, 8] overrides pickup_beats=1 cleanly -> measures {1: 0, 2: 96}
    g_zero = BeatGrid(list(range(10)), [0.0, 4.0, 8.0], [1, 5, 9], TimeSignature(4, 4), 1, 60.0)
    res_zero = ScoreResult(
        g_zero,
        0,
        "major",
        [_qn("n1", 60, 0.0, 1.0, measure=1), _qn("n2", 62, 4.0, 1.0, measure=2, step="D")],
        [],
        metadata={"bar_start_quarters": [0.0, 4.0, 8.0]},
    )
    lay_zero = _build_measure_layout(res_zero)
    assert lay_zero.starts == {1: 0, 2: 96}

    # 3. Short 3/8 legacy grid with omitted silent pickup [0, 0.5q) & 1 observed downbeat -> 0.3333..1.3333s
    g_short_omit = BeatGrid(
        beats_sec=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0],
        downbeats_sec=[1.0 / 3.0],
        downbeat_indices=[1],
        time_signature=TimeSignature(3, 8),
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    res_short_omit = ScoreResult(
        g_short_omit,
        0,
        "major",
        [_qn("db1", 60, 0.5, 1.5, measure=1)],
        [],
        metadata={"bar_start_quarters": [0.5, 2.0], "metre_qpb_segments": [(0, 2, 1.5)]},
    )
    rm_short_omit = detect_repeat_sections(res_short_omit)
    assert abs(float(rm_short_omit["playthrough_timeline"][0]["start_sec"]) - (1.0 / 3.0)) < 1e-6
    assert abs(float(rm_short_omit["playthrough_timeline"][-1]["end_sec"]) - (4.0 / 3.0)) < 1e-6

    # 4. 4/4 -> 6/8 grid with bar_start_quarters=[0, 4, 7] & eighth display pulse 0.5 on 6/8 dotted-quarter ticks -> 6.0s
    g_short_disp = BeatGrid(
        beats_sec=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        downbeats_sec=[0.0, 4.0, 6.0],
        downbeat_indices=[0, 4, 6],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_short_disp = ScoreResult(
        g_short_disp,
        0,
        "major",
        [_qn("m1", 60, 0.0, 4.0, measure=1), _qn("m2", 62, 4.0, 3.0, measure=2, step="D")],
        [],
        metadata={
            "bar_start_quarters": [0.0, 4.0, 7.0],
            "metre_segments": [(0, 1, TimeSignature(4, 4)), (1, 2, TimeSignature(6, 8))],
            "metre_qpb_segments": [(0, 1, 1.0), (1, 2, 0.5)],
        },
    )
    rm_short_disp = detect_repeat_sections(res_short_disp)
    assert abs(float(rm_short_disp["playthrough_timeline"][-1]["end_sec"]) - 6.0) < 1e-6


def test_astra_round7_stage_a_interior_release_single_barstart_mixed_legacy_and_tempo(tmp_path: Path) -> None:
    """Verify fixes for round-7 P2 edge cases caught by Astra:

    - Stage A separates fresh note sharing beat-1 duration in 9/8 (C4 [3,7) + D4 [4.5,6.5)) even when both release before bar end
    - Single-element bar_start_quarters=[0.0] overrides stale pickup_beats=1
    - Mixed legacy 3/8 (eighth ticks, qpb=1.5) + 4/4 (half ticks, qpb=2.0) WITHOUT bar_start_quarters resolves exact 4.0s clock and bar sizes
    - Shorter display override (4/4 -> 6/8 with 0.5 eighth display pulse) WITHOUT tempo_segments rescales <metronome> to eighth=180 and <sound tempo="90">
    """
    from scorer.musicxml import _build_measure_layout
    from scorer.repeats import detect_repeat_sections

    # 1. Stage A in 9/8: C4 [3, 7) crosses into m2 while D4 [4.5, 6.5) enters at m2 downbeat and releases earlier inside m2
    grid_98 = _simple_grid(num_bars=3, ts=TimeSignature(9, 8), bpm=60.0)
    notes_98_int = [
        _qn("c4_98i", 60, 3.0, 4.0, measure=1, bib=2.0, staff=1, voice=1, step="C"),
        _qn("d4_98i", 62, 4.5, 2.0, measure=2, bib=0.0, staff=1, voice=1, step="D"),
    ]
    xml_98_int = tmp_path / "r7_9_8_interior.musicxml"
    export_musicxml(ScoreResult(grid_98, 0, "major", notes_98_int, []), xml_98_int, tidy_micro_rests=False)
    v_98 = validate_musicxml(xml_98_int)
    assert v_98["valid"] is True
    assert v_98["partitura_notes"] == 2
    assert _extract_partitura_notes(xml_98_int) == [(60, 3.0, 4.0), (62, 4.5, 2.0)]

    # 2. Single-element bar_start_quarters=[0.0] overrides stale pickup_beats=1
    g_single = BeatGrid(list(range(10)), [0.0, 4.0, 8.0], [1, 5, 9], TimeSignature(4, 4), 1, 60.0)
    res_single = ScoreResult(
        g_single,
        0,
        "major",
        [_qn("n1", 60, 0.0, 1.0, measure=1)],
        [],
        metadata={"bar_start_quarters": [0.0]},
    )
    lay_single = _build_measure_layout(res_single)
    assert lay_single.first_measure == 1
    assert lay_single.starts == {1: 0}

    # 3. Mixed legacy 3/8 (eighth ticks) + 4/4 (half ticks) WITHOUT bar_start_quarters -> {1:36, 2:36, 3:96} & 4.0s
    g_mix_nobs = BeatGrid(
        beats_sec=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0, 3.0, 4.0],
        downbeats_sec=[0.0, 1.0, 2.0, 4.0],
        downbeat_indices=[0, 3, 6, 8],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_mix_nobs = ScoreResult(
        g_mix_nobs,
        0,
        "major",
        [_qn("m1", 60, 0.0, 1.5, measure=1), _qn("m2", 62, 1.5, 1.5, measure=2), _qn("m3", 64, 3.0, 4.0, measure=3)],
        [],
        metadata={
            "metre_segments": [(0, 2, TimeSignature(3, 8)), (2, 3, TimeSignature(4, 4))],
            "metre_qpb_segments": [(0, 2, 1.5), (2, 3, 2.0)],
        },
    )
    lay_mix = _build_measure_layout(res_mix_nobs)
    assert lay_mix.starts == {1: 0, 2: 36, 3: 72}
    assert lay_mix.ends == {1: 36, 2: 72, 3: 168}
    assert [(lay_mix.time_sigs[k].numerator, lay_mix.time_sigs[k].denominator) for k in (1, 2, 3)] == [(3, 8), (3, 8), (4, 4)]
    rm_mix_nobs = detect_repeat_sections(res_mix_nobs)
    assert abs(float(rm_mix_nobs["playthrough_timeline"][-1]["end_sec"]) - 4.0) < 1e-6

    # 4. 4/4 -> 6/8 with 0.5 eighth display pulse WITHOUT tempo_segments -> m1 quarter=60 (sound 60), m2 eighth=180 (sound 90)
    g_short_disp = BeatGrid(
        beats_sec=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        downbeats_sec=[0.0, 4.0, 6.0],
        downbeat_indices=[0, 4, 6],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_short_disp = ScoreResult(
        g_short_disp,
        0,
        "major",
        [_qn("m1", 60, 0.0, 4.0, measure=1), _qn("m2", 62, 4.0, 3.0, measure=2, step="D")],
        [],
        metadata={
            "bar_start_quarters": [0.0, 4.0, 7.0],
            "metre_segments": [(0, 1, TimeSignature(4, 4)), (1, 2, TimeSignature(6, 8))],
            "metre_qpb_segments": [(0, 1, 1.0), (1, 2, 0.5)],
        },
    )
    xml_td = tmp_path / "r7_short_display_tempo.musicxml"
    export_musicxml(res_short_disp, xml_td)
    assert validate_musicxml(xml_td)["valid"] is True
    root_td = ET.parse(str(xml_td)).getroot()
    m1_td = root_td.find("./part/measure[@number='1']/direction")
    m2_td = root_td.find("./part/measure[@number='2']/direction")
    assert m1_td.findtext("direction-type/metronome/beat-unit") == "quarter"
    assert m1_td.findtext("direction-type/metronome/per-minute") == "60"
    assert m1_td.find("sound").attrib["tempo"] == "60"
    assert m2_td is not None
    assert m2_td.findtext("direction-type/metronome/beat-unit") == "eighth"
    assert m2_td.findtext("direction-type/metronome/per-minute") == "180"
    assert m2_td.find("sound").attrib["tempo"] == "90"


def test_astra_round8_tied_38_clock_fast_grid_v2_display_and_repeat_tempo(tmp_path: Path) -> None:
    """Verify fixes for round-8 P2 edge cases caught by Astra:

    - Legacy 3/8 (eighth ticks, qpb=1.5) with held cross-bar notes [0,3) + m2 G4 [1.5,3) keeps two 3/8 measures (no 9/8 collapse)
    - Fast 3/8 (eighth ticks at 1/6s = 360/min, display qpb=1.5, median=120) without tempo_segments emits quarter.=120, sound=180
    - BeatGridV2 (qpb=1.0, median=60) with display metre_qpb_segments=[(0,2,2.0)] without tempo_segments emits half=30, sound=60
    - Repeat detector refuses to fold identical pitches when second pass plays 2x faster via grid pulse speed-up without tempo_segments
    """
    from scorer.musicxml import _build_measure_layout, build_musicxml_tree
    from scorer.repeats import detect_repeat_sections

    # 1. Held cross-bar notes in 3/8 do not trick clock scorer into collapsing [36, 36] -> 9/8 [108]
    g_38_tied = BeatGrid(
        beats_sec=[k / 3.0 for k in range(7)],
        downbeats_sec=[0.0, 1.0, 2.0],
        downbeat_indices=[0, 3, 6],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    notes_38_tied = [
        _qn("c4", 60, 0.0, 3.0, measure=1, bib=0.0, staff=1, voice=1, step="C"),
        _qn("e4", 64, 0.0, 3.0, measure=1, bib=0.0, staff=1, voice=1, step="E"),
        _qn("g4", 67, 1.5, 1.5, measure=2, bib=0.0, staff=1, voice=2, step="G"),
    ]
    res_38_tied = ScoreResult(
        g_38_tied,
        0,
        "major",
        notes_38_tied,
        [],
        metadata={"metre_qpb_segments": [(0, 3, 1.5)]},
    )
    lay_38_tied = _build_measure_layout(res_38_tied)
    assert lay_38_tied.starts == {1: 0, 2: 36}
    assert lay_38_tied.ends == {1: 36, 2: 72}
    assert [(lay_38_tied.time_sigs[k].numerator, lay_38_tied.time_sigs[k].denominator) for k in (1, 2)] == [(3, 8), (3, 8)]

    # 2. Fast 3/8 (1/6s eighth ticks = 360/min, display qpb=1.5, median=120) -> quarter.=120, sound=180
    g_38_fast = BeatGrid(
        beats_sec=[k / 6.0 for k in range(7)],
        downbeats_sec=[0.0, 0.5, 1.0],
        downbeat_indices=[0, 3, 6],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    res_38_fast = ScoreResult(
        g_38_fast,
        0,
        "major",
        [_qn("f1", 60, 0.0, 1.5, measure=1), _qn("f2", 62, 1.5, 1.5, measure=2, step="D")],
        [],
        metadata={"bar_start_quarters": [0.0, 1.5, 3.0], "metre_qpb_segments": [(0, 3, 1.5)]},
    )
    tree_38_fast = build_musicxml_tree(res_38_fast)
    dir_fast = tree_38_fast.find("./part/measure[@number='1']/direction")
    assert dir_fast.findtext("direction-type/metronome/per-minute") == "120"
    assert dir_fast.find("sound").attrib["tempo"] == "180"

    # 3. BeatGridV2 (qpb=1.0, median=60) + display qpb=2.0 -> grid_qpb=1.0, tempo_qpb=2.0 -> half=30, sound=60
    gv2_disp = BeatGridV2(
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0, 4],
        [MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=60.0,
    )
    res_v2_disp = ScoreResult(
        gv2_disp,
        0,
        "major",
        [_qn("v1", 60, 0.0, 4.0, measure=1)],
        [],
        metadata={"metre_qpb_segments": [(0, 2, 2.0)]},
    )
    lay_v2_disp = _build_measure_layout(res_v2_disp)
    assert lay_v2_disp.grid_qpb == {0: 1.0, 1: 1.0}
    assert lay_v2_disp.tempo_qpb == {1: 2.0}
    tree_v2_disp = build_musicxml_tree(res_v2_disp)
    dir_v2 = tree_v2_disp.find("./part/measure[@number='1']/direction")
    assert dir_v2.findtext("direction-type/metronome/beat-unit") == "half"
    assert dir_v2.findtext("direction-type/metronome/per-minute") == "30"
    assert dir_v2.find("sound").attrib["tempo"] == "60"

    # 4. Repeat detector refuses to fold when second pass plays twice as fast via grid pulse change without tempo_segments
    g_rep_tempo = BeatGrid(
        beats_sec=[float(k) for k in range(25)],
        downbeats_sec=[float(i) for i in (0, 4, 8, 12, 16, 18, 20, 22, 24)],
        downbeat_indices=[0, 4, 8, 12, 16, 18, 20, 22, 24],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    notes_rep_tempo = [
        _qn(f"rt_{b}_{k}", 60 + k * 2, b * 4.0 + k, 1.0, measure=b + 1, bib=float(k))
        for b in range(8)
        for k in range(4)
    ]
    res_rep_tempo = ScoreResult(
        g_rep_tempo,
        0,
        "major",
        notes_rep_tempo,
        [],
        metadata={
            "bar_start_quarters": [float(b * 4) for b in range(9)],
            "metre_qpb_segments": [(0, 8, 2.0)],
        },
    )
    rm_rep_tempo = detect_repeat_sections(res_rep_tempo)
    assert rm_rep_tempo["folded"] is False
    tree_rep_tempo = build_musicxml_tree(res_rep_tempo)
    sounds_rep = {
        int(m.attrib["number"]): m.find("direction/sound").attrib["tempo"]
        for m in tree_rep_tempo.findall("./part/measure")
        if m.find("direction/sound") is not None
    }
    assert sounds_rep == {1: "60", 5: "120"}


def test_astra_round9_open_bar_38_clock_switch_v2_timestamps_and_folded_tempos(tmp_path: Path) -> None:
    """Verify fixes for all 6 round-9 edge cases caught by Astra:

    - Held cross-bar C4 [0,3) on open 2-bar 3/8 grid (dbs=[0,3], 6 eighths) stays two 3/8 bars
    - Mid-section legacy clock switch [4, 4, 2, 2] in 4/4 (qpb=2) keeps 4 equal 4/4 bars (no spurious bar 5)
    - Direct BeatGridV2 export measures section tempos across beats_sec ([1.0s -> 0.5s] emits 60 then 120) + detect_repeat_sections works directly on BeatGridV2
    - Repeat detector refuses to fold identical pitches when second pass plays 2x faster on same (grid_qpb, display_qpb) without tempo_segments
    - Folding a genuinely repeated section preserves unfolded tempo evidence (both unfolded & folded emit sound=120)
    """
    from scorer.musicxml import _build_measure_layout, build_musicxml_tree
    from scorer.repeats import detect_repeat_sections

    # 1. Open final 3/8 bar (6 eighth ticks, dbs=[0,3], C4 [0,3)) -> two 3/8 bars (36+36), not 9/8 (108)
    g_open_38 = BeatGrid(
        beats_sec=[k / 3.0 for k in range(6)],
        downbeats_sec=[0.0, 1.0],
        downbeat_indices=[0, 3],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_open_38 = ScoreResult(
        g_open_38,
        0,
        "major",
        [_qn("c", 60, 0.0, 3.0, measure=1, bib=0.0)],
        [],
        metadata={"metre_qpb_segments": [(0, 2, 1.5)]},
    )
    lay_open_38 = _build_measure_layout(res_open_38)
    assert lay_open_38.starts == {1: 0, 2: 36}
    assert lay_open_38.ends == {1: 36, 2: 72}
    assert [(lay_open_38.time_sigs[k].numerator, lay_open_38.time_sigs[k].denominator) for k in (1, 2)] == [(3, 8), (3, 8)]

    # 2. Legacy 4/4 clock switch [4, 4, 2, 2] with qpb=2.0 -> 4 x 4/4 bars, grid_qpb {1..2:1.0, 3..4:2.0}
    db_sw = [0, 4, 8, 10, 12]
    g_sw = BeatGrid(
        beats_sec=[float(i) for i in range(13)],
        downbeats_sec=[float(i) for i in db_sw],
        downbeat_indices=db_sw,
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_sw = ScoreResult(
        g_sw,
        0,
        "major",
        [_qn(f"n{i}", 60, float(i * 4), 1.0, measure=i + 1, bib=0.0) for i in range(4)],
        [],
        metadata={"metre_qpb_segments": [(0, 4, 2.0)]},
    )
    lay_sw = _build_measure_layout(res_sw)
    assert lay_sw.starts == {1: 0, 2: 96, 3: 192, 4: 288}
    assert lay_sw.ends == {1: 96, 2: 192, 3: 288, 4: 384}
    assert [(lay_sw.time_sigs[k].numerator, lay_sw.time_sigs[k].denominator) for k in (1, 2, 3, 4)] == [(4, 4)] * 4

    # 3 & 6. Direct BeatGridV2 export + detect_repeat_sections across 6 bars (2x 1s, 4x 0.5s, qpb 2->1)
    beats_v2 = [float(i) for i in range(9)] + [8.0 + 0.5 * k for k in range(1, 17)]
    db_v2 = [0, 4, 8, 12, 16, 20]
    gv2 = BeatGridV2(
        beats_v2,
        db_v2,
        [MetreSegment(0, 6, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
    )
    res_v2 = ScoreResult(
        gv2,
        0,
        "major",
        [_qn(f"v{b}", 60, float(b * 4), 1.0, measure=b + 1, bib=0.0) for b in range(6)],
        [],
        metadata={"metre_qpb_segments": [(0, 2, 2.0), (2, 6, 1.0)]},
    )
    assert detect_repeat_sections(res_v2)["folded"] is False
    tree_v2 = build_musicxml_tree(res_v2, detect_repeats=True)
    sounds_v2 = {
        int(m.attrib["number"]): m.find("direction/sound").attrib["tempo"]
        for m in tree_v2.findall("./part/measure")
        if m.find("direction/sound") is not None
    }
    assert sounds_v2 == {1: "60", 3: "120"}

    # 4. Quarter-grid identical pitches where pass 2 runs 2x faster (60 -> 120 qpm) with half display pulse (2.0) -> unfolded & 60->120
    db_8 = list(range(0, 33, 4))
    beats_8 = [float(i) if i <= 16 else 16.0 + (i - 16) * 0.5 for i in range(33)]
    g_8 = BeatGrid(beats_8, [beats_8[i] for i in db_8], db_8, TimeSignature(4, 4), 0, 80.0)
    notes_8 = [
        _qn(f"f{i}", (60, 62, 64, 65)[i % 4], float(i), 1.0, measure=(i // 4) + 1, bib=float(i % 4))
        for i in range(32)
    ]
    res_8 = ScoreResult(
        g_8,
        0,
        "major",
        notes_8,
        [],
        metadata={"metre_qpb_segments": [(0, 8, 2.0)], "bar_start_quarters": db_8},
    )
    assert detect_repeat_sections(res_8)["folded"] is False
    tree_8 = build_musicxml_tree(res_8, detect_repeats=True)
    sounds_8 = {
        int(m.attrib["number"]): m.find("direction/sound").attrib["tempo"]
        for m in tree_8.findall("./part/measure")
        if m.find("direction/sound") is not None
    }
    assert sounds_8 == {1: "60", 5: "120"}

    # 5. 13-bar piece (3x 60, 8x 120 repeated 4..7 == 8..11, 2x 60) preserves unfolded tempo=120 when folded
    db_13 = list(range(0, 53, 4))
    beats_13: List[float] = []
    t_cur = 0.0
    for b in range(13):
        step = 0.5 if 3 <= b <= 10 else 1.0
        for _ in range(4):
            beats_13.append(t_cur)
            t_cur += step
    beats_13.append(t_cur)
    g_13 = BeatGrid(beats_13, [beats_13[i] for i in db_13], db_13, TimeSignature(4, 4), 0, 120.0)
    notes_13: List[QuantizedNote] = []
    for b in range(13):
        pitches_b = (60, 62, 64, 65) if 3 <= b <= 10 else (67, 69, 71, 72)
        for k in range(4):
            notes_13.append(_qn(f"m{b}_{k}", pitches_b[k], b * 4.0 + k, 1.0, measure=b + 1, bib=float(k)))
    res_13 = ScoreResult(
        g_13,
        0,
        "major",
        notes_13,
        [],
        metadata={"metre_qpb_segments": [(0, 13, 2.0)], "bar_start_quarters": db_13},
    )
    t_unfolded_13 = build_musicxml_tree(res_13, detect_repeats=False)
    t_folded_13 = build_musicxml_tree(res_13, detect_repeats=True)
    assert len(t_folded_13.findall("./part/measure")) == 9
    unf_sounds = [el.attrib["tempo"] for el in t_unfolded_13.findall(".//direction/sound")]
    fld_sounds = [el.attrib["tempo"] for el in t_folded_13.findall(".//direction/sound")]
    assert unf_sounds == fld_sounds == ["120"]


def test_astra_round10_superseded_lookahead_closed_38_matched_pulse_and_pickup_tempo(tmp_path: Path) -> None:
    """Verify fixes for all 4 round-10 P2 edge cases caught by Astra:

    - Superseded tied tail [2, 5.25) at m2 downbeat cannot clip fresh same-pitch C4 [4, 8) to 24 divs
    - Closed-tick 3/8 grid (beats=[0, 1/3, 2/3, 1], dbs=[0, 3], qpb=1.5) with C4 [0, 2) stays two 3/8 bars (not 9/8)
    - Matching quarter grid & display pulses (no metre_qpb_segments, 4x 60 + 4x 120, med=80) emits 60->120 and refuses folding
    - Pickup with different grid pulse from bar 1 (m0 grid=1.0 -> 0.5s, m1 grid=2.0 -> 2.0s) preserves 120 QPM across m0 and m1
    """
    from scorer.musicxml import _build_measure_layout, build_musicxml_tree
    from scorer.repeats import detect_repeat_sections

    # 1. C4 [2, 5.25) (split in m2 at [0,24)+[24,30)) + fresh C4 [4, 8) in same v1 -> m2 exports full 96-div whole C4
    g_sup = _simple_grid(num_bars=2, ts=TimeSignature(4, 4), bpm=60.0)
    notes_sup = [
        _qn("c_old", 60, 2.0, 3.25, measure=1, bib=2.0, staff=1, voice=1, step="C"),
        _qn("c_new", 60, 4.0, 4.0, measure=2, bib=0.0, staff=1, voice=1, step="C"),
    ]
    for tidy_flag in (True, False):
        xml_sup = tmp_path / f"r10_sup_{tidy_flag}.musicxml"
        export_musicxml(ScoreResult(g_sup, 0, "major", notes_sup, []), xml_sup, tidy_micro_rests=tidy_flag)
        assert validate_musicxml(xml_sup)["valid"] is True
        m2_durs = [
            int(n.findtext("duration"))
            for n in ET.parse(str(xml_sup)).getroot().findall("./part/measure[@number='2']/note")
            if n.find("pitch") is not None
        ]
        assert m2_durs == [96]

    # 2. Closed 3/8 grid (beats=[0..1], dbs=[0,3], qpb=1.5) with C4 [0, 2.0) -> two 3/8 bars, not 9/8
    g_closed_38 = BeatGrid(
        beats_sec=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        downbeats_sec=[0.0, 1.0],
        downbeat_indices=[0, 3],
        time_signature=TimeSignature(3, 8),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_closed_38 = ScoreResult(
        g_closed_38,
        0,
        "major",
        [_qn("c2q", 60, 0.0, 2.0, measure=1, bib=0.0)],
        [],
        metadata={"metre_qpb_segments": [(0, 2, 1.5)]},
    )
    lay_closed_38 = _build_measure_layout(res_closed_38)
    assert lay_closed_38.starts == {1: 0, 2: 36}
    assert lay_closed_38.ends == {1: 36, 2: 72}
    assert [(lay_closed_38.time_sigs[k].numerator, lay_closed_38.time_sigs[k].denominator) for k in (1, 2)] == [(3, 8), (3, 8)]

    # 3. Matched quarter grid & display pulses (no metre_qpb_segments) still splits 60 -> 120 and refuses folding
    db_mp = list(range(0, 33, 4))
    beats_mp = [float(i) if i <= 16 else 16.0 + (i - 16) * 0.5 for i in range(33)]
    g_mp = BeatGrid(beats_mp, [beats_mp[i] for i in db_mp], db_mp, TimeSignature(4, 4), 0, 80.0)
    notes_mp = [
        _qn(f"mp{i}", (60, 62, 64, 65)[i % 4], float(i), 1.0, measure=(i // 4) + 1, bib=float(i % 4))
        for i in range(32)
    ]
    res_mp = ScoreResult(g_mp, 0, "major", notes_mp, [], metadata={"bar_start_quarters": db_mp})
    assert detect_repeat_sections(res_mp)["folded"] is False
    tree_mp = build_musicxml_tree(res_mp, detect_repeats=True)
    sounds_mp = {
        int(m.attrib["number"]): m.find("direction/sound").attrib["tempo"]
        for m in tree_mp.findall("./part/measure")
        if m.find("direction/sound") is not None
    }
    assert sounds_mp == {1: "60", 5: "120"}

    # 4. Pickup with different grid pulse from bar 1 (m0 grid=1.0, m1 grid=2.0, display=2.0) keeps 120 QPM across m0 and m1
    g_pu_t = BeatGrid(
        beats_sec=[0.0, 0.5, 1.5, 2.5, 3.5, 4.5],
        downbeats_sec=[0.5, 2.5, 4.5],
        downbeat_indices=[1, 3, 5],
        time_signature=TimeSignature(4, 4),
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    notes_pu_t = [
        _qn("p0", 67, 0.0, 1.0, measure=0, bib=0.0),
        _qn("p1", 60, 1.0, 4.0, measure=1, bib=0.0),
        _qn("p2", 62, 5.0, 4.0, measure=2, bib=0.0, step="D"),
    ]
    res_pu_t = ScoreResult(
        g_pu_t,
        0,
        "major",
        notes_pu_t,
        [],
        metadata={"bar_start_quarters": [1.0, 5.0, 9.0], "metre_qpb_segments": [(0, 2, 2.0)]},
    )
    tree_pu_t = build_musicxml_tree(res_pu_t)
    sounds_pu_t = [el.attrib["tempo"] for el in tree_pu_t.findall(".//direction/sound")]
    assert sounds_pu_t == ["120"]


def test_ios_memo_osmd_time_tuplet_grace_measure_map_minor_leading_tone_and_staccato(tmp_path: Path) -> None:
    """Comprehensive tests for iOS memo items #6, #7a/b/c, #11a, and #11b:

    - 7a: Bar 1 after implicit pickup m0 never emits a conflicting <time> change
    - 7b: avoid_forward_in_tuplets=True (default) emits invisible <note print-object='no'><rest/> instead of <forward> in tuplets
    - 7c: Grace note inside a held note emits at exact onset in a free voice lane rather than late
    - 11a: build_measure_map returns exact {measure, is_pickup, display/nominal TS, beat/quarter/sec bounds}
    - 11b: Augmented-unison respelling preserves harmonic-minor #7 (F## in G#m, C# in Dm, B in Cm, D# in Em)
    - 6: Sustain-covered gaps, fast <eighth notes, and secondary voices omit spurious <staccato/> while dry >=8th keeps it
    """
    from scorer.musicxml import build_measure_map, build_musicxml_tree
    from scorer.pitch import fix_simultaneous_augmented_unisons, resolve_chord_augmented_unison_spellings
    from scorer.types import PedalLine

    # 1. Item #7a: Pickup m0 + irregular bar 1 (3q) + normal bar 2 (4q) -> m1 never emits a second <time>!
    beats_7a = [0.5 * i for i in range(9)]
    g_7a = BeatGridV2(
        beats_7a,
        [1, 4],
        [MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=1,
        tempo_bpm_median=120.0,
    )
    notes_7a = [
        _qn("p0", 67, 0.0, 1.0, measure=0, bib=0.0, step="G", octave=4),
        _qn("b1", 60, 1.0, 3.0, measure=1, bib=0.0, step="C", octave=4),
        _qn("b2", 64, 4.0, 4.0, measure=2, bib=0.0, step="E", octave=4),
    ]
    res_7a = ScoreResult(g_7a.to_legacy_beat_grid(), 0, "major", notes_7a, [], metadata={"beat_grid_v2": g_7a})
    xml_7a = tmp_path / "memo_7a_pickup_m1_time.musicxml"
    export_musicxml(res_7a, xml_7a)
    assert validate_musicxml(xml_7a)["valid"] is True
    root_7a = ET.parse(str(xml_7a)).getroot()
    m0_7a = root_7a.find("./part/measure[@number='0']")
    m1_7a = root_7a.find("./part/measure[@number='1']")
    m2_7a = root_7a.find("./part/measure[@number='2']")
    assert m0_7a.attrib.get("implicit") == "yes"
    assert m0_7a.find("attributes/time") is not None
    assert m1_7a.attrib.get("implicit") == "yes"
    assert m1_7a.find("attributes/time") is None
    assert m2_7a.find("attributes/time") is None

    # Also test 11a build_measure_map with trimmed pickup m0!
    g_pu_trim = BeatGridV2(
        [0.0, 1.5, 3.0, 4.5, 6.0],
        [1, 3],
        [MetreSegment(0, 2, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5)],
        pickup_beats=1,
        tempo_bpm_median=40.0,
    )
    # Single eighth note at [1.0, 1.5) -> pickup trimmed to [1.0, 1.5) = 0.5q
    res_pu_trim = ScoreResult(
        g_pu_trim.to_legacy_beat_grid(),
        -3,
        "major",
        [
            _qn("pu_e", 70, 1.0, 0.5, measure=0, bib=0.0, step="B", alter=-1, octave=4),
            _qn("m1_n", 63, 1.5, 3.0, measure=1, bib=0.0, step="E", alter=-1, octave=4),
        ],
        [],
        metadata={"beat_grid_v2": g_pu_trim},
    )
    mmap = build_measure_map(res_pu_trim, grid_v2=g_pu_trim)
    assert len(mmap) == 2
    assert mmap[0]["measure"] == 0 and mmap[0]["is_pickup"] is True
    assert mmap[0]["start_quarter"] == pytest.approx(1.0)
    assert mmap[0]["end_quarter"] == pytest.approx(1.5)
    assert mmap[0]["start_beat"] == pytest.approx(2.0 / 3.0)
    assert mmap[0]["end_beat"] == pytest.approx(1.0)
    assert mmap[0]["start_sec"] == pytest.approx(1.0)
    assert mmap[0]["end_sec"] == pytest.approx(1.5)
    assert mmap[1]["measure"] == 1 and mmap[1]["is_pickup"] is False
    assert mmap[1]["display_time_signature"] == "6/8"
    assert mmap[1]["start_quarter"] == pytest.approx(1.5) and mmap[1]["end_quarter"] == pytest.approx(4.5)
    assert mmap[1]["start_sec"] == pytest.approx(1.5) and mmap[1]["end_sec"] == pytest.approx(4.5)

    # 2. Item #7b: avoid_forward_in_tuplets=True replaces <forward> inside tuplet span with invisible <rest>
    g_tup = _simple_grid(num_bars=1, ts=TimeSignature(2, 4), bpm=120.0)
    notes_tup = [
        _qn("v1_h", 72, 0.0, 2.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=5),
        _qn("v2_t0", 60, 1.0, 1.0 / 3.0, measure=1, bib=1.0, staff=1, voice=2, step="C", octave=4),
        # middle triplet gap [4/3, 5/3) = 8 divs
        _qn("v2_t2", 64, 1.0 + 2.0 / 3.0, 1.0 / 3.0, measure=1, bib=1.0 + 2.0 / 3.0, staff=1, voice=2, step="E", octave=4),
    ]
    res_tup = ScoreResult(g_tup, 0, "major", notes_tup, [])
    xml_tup_on = tmp_path / "memo_7b_tup_on.musicxml"
    export_musicxml(res_tup, xml_tup_on, avoid_forward_in_tuplets=True)
    assert validate_musicxml(xml_tup_on)["valid"] is True
    root_tup = ET.parse(str(xml_tup_on)).getroot()
    v2_elems = [
        ch for ch in root_tup.findall("./part/measure[@number='1']/*")
        if ch.findtext("voice") == "2"
    ]
    v2_tags = [(ch.tag, ch.get("print-object"), ch.find("rest") is not None, ch.findtext("duration")) for ch in v2_elems]
    # Beat 1 [0..24) uses clean <forward>24, beat 2 [24..48) has NO <forward> and emits hidden triplet rest 8!
    assert ("forward", None, False, "24") in v2_tags
    assert ("note", "no", True, "8") in v2_tags
    assert sum(1 for tag, *_ in v2_tags if tag == "forward") == 1
    assert len(root_tup.findall(".//notations/tuplet[@type='start']")) == 1
    assert len(root_tup.findall(".//notations/tuplet[@type='stop']")) == 1

    # Opt-out avoid_forward_in_tuplets=False emits raw <forward>8 inside the tuplet
    tree_tup_off = build_musicxml_tree(res_tup, avoid_forward_in_tuplets=False)
    v2_fws_off = [
        int(fw.findtext("duration"))
        for fw in tree_tup_off.getroot().findall("./part/measure[@number='1']/forward")
        if fw.findtext("voice") == "2"
    ]
    assert v2_fws_off == [24, 8]

    # 3. Item #7c: Grace note strictly inside a held same-voice note emits at exact onset (not late!)
    g_gr = _simple_grid(num_bars=1, ts=TimeSignature(4, 4), bpm=60.0)
    notes_gr = [
        _qn("hold_c4", 60, 0.0, 2.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4),
        # Grace E4 sits at q=1.0 (div 24), strictly inside [0, 48) of C4!
        _qn("gr_e4", 64, 1.0, 0.05, measure=1, bib=1.0, staff=1, voice=1, step="E", octave=4, is_grace=True, onset_sec=1.0),
    ]
    res_gr = ScoreResult(g_gr, 0, "major", notes_gr, [])
    xml_gr_in = tmp_path / "memo_7c_grace_in_held.musicxml"
    export_musicxml(res_gr, xml_gr_in)
    assert validate_musicxml(xml_gr_in)["valid"] is True
    # Trace exact cursor onset where <grace> appears inside measure 1
    cur_div = 0
    grace_div = None
    for ch in ET.parse(str(xml_gr_in)).getroot().findall("./part/measure[@number='1']/*"):
        if ch.tag == "backup":
            cur_div -= int(ch.findtext("duration", "0"))
        elif ch.tag == "forward":
            cur_div += int(ch.findtext("duration", "0"))
        elif ch.tag == "note":
            if ch.find("grace") is not None:
                grace_div = cur_div
            elif ch.find("chord") is None:
                cur_div += int(ch.findtext("duration", "0"))
    assert grace_div == 24

    # 4. Item #11b: Preserve raised harmonic-minor leading tone #7 in augmented-unison respelling
    # G# minor (+5, minor): #7 = F## -> G4 + G#4 becomes F##4 + G#4
    assert resolve_chord_augmented_unison_spellings(
        [67, 68], [("G", 0, 4), ("G", 1, 4)], key_fifths=5, key_mode="minor"
    ) == [("F", 2, 4), ("G", 1, 4)]
    # D minor (-1, minor): #7 = C# -> C4 + C#4 keeps C#4 (B#3 + C#4); Db4 + D4 becomes C#4 + D4
    assert resolve_chord_augmented_unison_spellings(
        [60, 61], [("C", 0, 4), ("C", 1, 4)], key_fifths=-1, key_mode="minor"
    ) == [("B", 1, 3), ("C", 1, 4)]
    assert resolve_chord_augmented_unison_spellings(
        [61, 62], [("D", -1, 4), ("D", 0, 4)], key_fifths=-1, key_mode="minor"
    ) == [("C", 1, 4), ("D", 0, 4)]
    # C minor (-3, minor): #7 = B natural -> Bb4 + B4 keeps B4 (A#4 + B4)
    assert resolve_chord_augmented_unison_spellings(
        [70, 71], [("B", -1, 4), ("B", 0, 4)], key_fifths=-3, key_mode="minor"
    ) == [("A", 1, 4), ("B", 0, 4)]
    # E minor (+1, minor): #7 = D# -> Eb4 + E4 becomes D#4 + E4
    assert resolve_chord_augmented_unison_spellings(
        [63, 64], [("E", -1, 4), ("E", 0, 4)], key_fifths=1, key_mode="minor"
    ) == [("D", 1, 4), ("E", 0, 4)]
    # Full MusicXML + fix_simultaneous_augmented_unisons safeguard in C minor
    cm_notes = [
        _qn("bb4", 70, 0.0, 2.0, measure=1, bib=0.0, step="B", alter=-1, octave=4),
        _qn("bn4", 71, 0.0, 2.0, measure=1, bib=0.0, step="B", alter=0, octave=4),
    ]
    assert fix_simultaneous_augmented_unisons(cm_notes, default_fifths=-3, default_mode="minor") == 1
    assert [(n.step, n.alter, n.octave) for n in cm_notes] == [("A", 1, 4), ("B", 0, 4)]

    # 5. Item #6: Staccato suppressed under sustain pedal, on <12-div fast notes, and on secondary voices;
    # preserved on genuine dry >=12-div primary-voice staccatos!
    g_stac = _simple_grid(num_bars=2, ts=TimeSignature(4, 4), bpm=60.0)
    notes_stac = [
        # Bar 1 beat 1: dry primary 16th->8th staccato (0..0.25q followed by next note at 0.50q -> absorbed to 12 divs!)
        _qn("dry_stac", 64, 0.0, 0.25, measure=1, bib=0.0, staff=1, voice=1, step="E", octave=4),
        # Next note at 0.50q (length 0.50q, full gap 0 -> legato, sets nxt_lim=12 for dry_stac!)
        _qn("dry_next", 65, 0.5, 0.5, measure=1, bib=0.5, staff=1, voice=1, step="F", octave=4),
        # Bar 1 beat 2: fast 16th passage (< 12 divs: [1.0..1.125) absorbed up to next note at 1.25 = 6 divs) -> NO <staccato/>
        _qn("fast_16", 67, 1.0, 0.125, measure=1, bib=1.0, staff=1, voice=1, step="G", octave=4),
        _qn("fast_next", 69, 1.25, 0.75, measure=1, bib=1.25, staff=1, voice=1, step="A", octave=4),
        # Bar 1 beat 3: secondary voice 2 held quarter with 0.5q gap to v2b -> absorbed gap in voice>1 -> NO <staccato/>
        _qn("sec_v1", 72, 2.0, 2.0, measure=1, bib=2.0, staff=1, voice=1, step="C", octave=5),
        _qn("sec_v2", 60, 2.0, 0.25, measure=1, bib=2.0, staff=1, voice=2, step="C", octave=4),
        _qn("sec_v2b", 62, 2.5, 1.5, measure=1, bib=2.5, staff=1, voice=2, step="D", octave=4),
        # Bar 2 beat 1: under sustain pedal (0.25q followed by next note at 0.50q) -> NO <staccato/>!
        _qn("ped_note", 71, 4.0, 0.25, measure=2, bib=0.0, staff=1, voice=1, step="B", octave=4),
        _qn("ped_next", 72, 4.5, 3.5, measure=2, bib=0.5, staff=1, voice=1, step="C", octave=5),
    ]
    peds_stac = [PedalLine(onset_beat=4.0, offset_beat=6.0, onset_quarter=4.0, offset_quarter=6.0)]
    res_stac = ScoreResult(g_stac, 0, "major", notes_stac, peds_stac)
    xr_stac = build_musicxml_tree(res_stac).getroot()
    stac_pitches = [
        n.findtext("pitch/step")
        for n in xr_stac.findall(".//measure/note")
        if n.find("notations/articulations/staccato") is not None
    ]
    assert stac_pitches == ["E"]

    # 6. Astra P2 #1: build_measure_map(res, grid_v2=g) matches build_musicxml_tree(res) boundaries 100%
    g_p21 = BeatGridV2(
        [float(i) for i in range(13)],
        [0, 4, 8, 12],
        [
            MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
            MetreSegment(1, 4, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0),
        ],
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    res_p21 = ScoreResult(
        g_p21.to_legacy_beat_grid(),
        0,
        "major",
        [_qn("hold11", 60, 0.0, 11.0, measure=1, bib=0.0, step="C", octave=4)],
        [],
    )
    mmap_p21 = build_measure_map(res_p21, grid_v2=g_p21)
    xml_p21 = build_musicxml_tree(res_p21).getroot()
    xml_m_nums_p21 = [int(m.attrib["number"]) for m in xml_p21.findall("./part/measure")]
    assert [int(r["measure"]) for r in mmap_p21] == xml_m_nums_p21

    # 7. Astra P2 #2: Adjacent touching triplets (beats [0,24) and [24,48)) preserve BOTH tuplet brackets
    g_adj = _simple_grid(num_bars=1, ts=TimeSignature(4, 4), bpm=120.0)
    notes_adj = [_qn("v1_w", 60, 0.0, 4.0, measure=1, bib=0.0, staff=1, voice=1, step="C", octave=4)]
    for t_i, d8 in enumerate([0, 8, 32, 40]):
        oq = d8 / 24.0
        notes_adj.append(
            _qn(f"v2_adj_{t_i}", 64, oq, 8.0 / 24.0, measure=1, bib=oq, staff=1, voice=2, step="E", octave=4)
        )
    res_adj = ScoreResult(g_adj, 0, "major", notes_adj, [])
    xml_adj = tmp_path / "memo_p22_adj_triplets.musicxml"
    export_musicxml(res_adj, xml_adj, avoid_forward_in_tuplets=True)
    assert validate_musicxml(xml_adj)["valid"] is True
    root_adj = ET.parse(str(xml_adj)).getroot()
    assert len(root_adj.findall(".//notations/tuplet[@type='start']")) == 2
    assert len(root_adj.findall(".//notations/tuplet[@type='stop']")) == 2
    v2_hidden_adj = [
        int(n.findtext("duration"))
        for n in root_adj.findall("./part/measure[@number='1']/note")
        if n.findtext("voice") == "2" and n.get("print-object") == "no"
    ]
    assert v2_hidden_adj == [8, 8]

    # 8. Astra P2 #3: Pickup m0 + overfull bar 1 (5/4) + bar 2 (4/4) preserves 5/4 without hiding overfull metre
    g_over = BeatGridV2(
        [float(i) for i in range(11)],
        [1, 6, 10],
        [MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    notes_over = [
        _qn("ov0", 67, 0.0, 1.0, measure=0, bib=0.0, step="G", octave=4),
        _qn("ov1", 60, 1.0, 5.0, measure=1, bib=0.0, step="C", octave=4),
        _qn("ov2", 64, 6.0, 4.0, measure=2, bib=0.0, step="E", octave=4),
    ]
    res_over = ScoreResult(
        g_over.to_legacy_beat_grid(), 0, "major", notes_over, [], metadata={"beat_grid_v2": g_over}
    )
    xml_over = tmp_path / "memo_p23_overfull_m1.musicxml"
    export_musicxml(res_over, xml_over)
    assert validate_musicxml(xml_over)["valid"] is True
    r_over = ET.parse(str(xml_over)).getroot()
    m0_ov = r_over.find("./part/measure[@number='0']")
    m1_ov = r_over.find("./part/measure[@number='1']")
    m2_ov = r_over.find("./part/measure[@number='2']")
    assert m0_ov.attrib.get("implicit") == "yes"
    assert m0_ov.findtext("attributes/time/beats") == "5"
    assert m1_ov.attrib.get("implicit") is None
    assert m1_ov.find("attributes/time") is None
    assert m2_ov.findtext("attributes/time/beats") == "4"

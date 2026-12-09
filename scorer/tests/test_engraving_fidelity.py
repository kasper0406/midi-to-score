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
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["notes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    assert len(root.findall(".//notations/tuplet")) == 0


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

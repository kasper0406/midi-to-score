"""Unit and round-trip tests for deterministic per-staff clef changes in MusicXML 3.1 export."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pytest

from scorer.musicxml import (
    build_musicxml_tree,
    estimate_clef_segments,
    export_musicxml,
    validate_musicxml,
)
from scorer.types import BeatGrid, QuantizedNote, ScoreResult, TimeSignature

_PC_TO_SPELLING: Tuple[Tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)


def _make_grid(num_bars: int, bpm: float = 120.0, ts: TimeSignature = TimeSignature(4, 4), pickup_beats: int = 0) -> BeatGrid:
    ibi = 60.0 / bpm
    bpb = ts.beats_per_bar
    beats_sec: List[float] = []
    downbeat_indices: List[int] = []
    t = 0.0
    for _ in range(pickup_beats):
        beats_sec.append(t)
        t += ibi
    for _ in range(num_bars):
        downbeat_indices.append(len(beats_sec))
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    beats_sec.append(t)
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in downbeat_indices],
        downbeat_indices=downbeat_indices,
        time_signature=ts,
        pickup_beats=pickup_beats,
        tempo_bpm_median=bpm,
    )


def _qnote(
    note_id: str,
    pitch: int,
    onset_q: float,
    dur_q: float,
    measure: int,
    beat_in_m: float,
    staff: int,
    *,
    voice: int = 1,
    bpm: float = 120.0,
    with_spelling: bool = True,
) -> QuantizedNote:
    ibi = 60.0 / bpm
    if with_spelling:
        step, alter = _PC_TO_SPELLING[pitch % 12]
        octave = (pitch // 12) - 1
    else:
        step, alter, octave = "C", 0, 4
    return QuantizedNote(
        note_id=note_id,
        pitch=int(pitch),
        onset_sec=onset_q * ibi,
        offset_sec=(onset_q + dur_q) * ibi,
        velocity=80,
        onset_beat=onset_q,
        duration_beat=dur_q,
        onset_quarter=onset_q,
        duration_quarter=dur_q,
        measure=measure,
        beat_in_measure=beat_in_m,
        subdivision=1,
        staff=staff,
        voice=voice,
        step=step,
        alter=alter,
        octave=octave,
    )


def _bar_quarters(
    bar_0idx: int,
    pitches: Sequence[int],
    staff: int,
    *,
    prefix: str = "n",
    with_spelling: bool = True,
) -> List[QuantizedNote]:
    """Emit one 4/4 bar of quarter notes (4 beats) at `bar_0idx` (measure = bar_0idx + 1)."""
    out: List[QuantizedNote] = []
    for beat, p in enumerate(pitches):
        on_q = float(bar_0idx * 4 + beat)
        out.append(
            _qnote(
                f"{prefix}_b{bar_0idx}_s{staff}_{beat}",
                int(p),
                on_q,
                1.0,
                bar_0idx + 1,
                float(beat),
                staff,
                with_spelling=with_spelling,
            )
        )
    return out


def _bar_chords(
    bar_0idx: int,
    chords: Sequence[Sequence[int]],
    staff: int,
    *,
    prefix: str = "ch",
) -> List[QuantizedNote]:
    """Emit one 4/4 bar of quarter-note chords."""
    out: List[QuantizedNote] = []
    for beat, chord in enumerate(chords):
        on_q = float(bar_0idx * 4 + beat)
        for ci, p in enumerate(chord):
            out.append(
                _qnote(
                    f"{prefix}_b{bar_0idx}_s{staff}_{beat}_{ci}",
                    int(p),
                    on_q,
                    1.0,
                    bar_0idx + 1,
                    float(beat),
                    staff,
                )
            )
    return out


def _extract_xml_clefs(root: ET.Element) -> Dict[int, List[Tuple[int, str, str]]]:
    """Return `{measure_num: [(staff_num, sign, line), ...]}` for all emitted `<clef>` elements."""
    out: Dict[int, List[Tuple[int, str, str]]] = {}
    for m_el in root.findall("./part/measure"):
        m_num = int(m_el.attrib["number"])
        clefs: List[Tuple[int, str, str]] = []
        for c_el in m_el.findall("./attributes/clef"):
            clefs.append(
                (
                    int(c_el.attrib.get("number", "1")),
                    c_el.find("sign").text,
                    c_el.find("line").text,
                )
            )
        if clefs:
            out[m_num] = clefs
    return out


def _extract_partitura_and_music21_clefs(
    xml_path: Path,
) -> Tuple[List[Tuple[int, int, str, int]], Dict[int, List[Tuple[int, float, str, int]]]]:
    """Parse `xml_path` with both partitura and music21 and return their clef events."""
    import music21
    import partitura as pt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_score = pt.load_score(str(xml_path))
        pt_part = pt_score.parts[0]
        pt_clefs = sorted(
            (int(c.start.t), int(c.staff or 1), str(c.sign), int(c.line))
            for c in pt_part.iter_all(pt.score.Clef)
        )

        m21_score = music21.converter.parse(str(xml_path))
        m21_by_staff: Dict[int, List[Tuple[int, float, str, int]]] = {}
        for idx, m21_part in enumerate(m21_score.parts, start=1):
            ev: List[Tuple[int, float, str, int]] = []
            for m in m21_part.getElementsByClass(music21.stream.Measure):
                for c in m.getElementsByClass(music21.clef.Clef):
                    ev.append((int(m.number), float(c.offset), str(c.sign), int(c.line)))
            m21_by_staff[idx] = ev

    return pt_clefs, m21_by_staff


def test_normal_grand_staff_emits_only_measure_1_clefs(tmp_path: Path):
    """Test 1: Normal RH (C4..G5) + LH (C2..G3) emits ONLY measure 1 clefs (G2, F4)."""
    notes: List[QuantizedNote] = []
    rh_bar = [60, 64, 67, 79]  # C4, E4, G4, G5
    lh_bar = [36, 43, 48, 55]  # C2, G2, C3, G3
    for b in range(8):
        notes.extend(_bar_quarters(b, rh_bar, staff=1, prefix="rh"))
        notes.extend(_bar_quarters(b, lh_bar, staff=2, prefix="lh"))

    segs = estimate_clef_segments(notes, num_bars=8)
    assert segs == {1: [(0, 8, "treble")], 2: [(0, 8, "bass")]}

    res = ScoreResult(beat_grid=_make_grid(8), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "normal_grand_staff.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    assert _extract_xml_clefs(root) == {1: [(1, "G", "2"), (2, "F", "4")]}


def test_isolated_high_lh_excursion_no_flicker_vs_extreme_bar(tmp_path: Path):
    """Test 2: Isolated 1-beat or 1-bar G4 LH excursion does NOT flicker; 1 full bar of 4-ledger-line chords DOES switch."""
    # 2a: 1-beat isolated G4 (pitch 67) in bar 4 inside bass passage -> NO switch
    notes_1beat: List[QuantizedNote] = []
    for b in range(8):
        notes_1beat.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh"))
        if b == 4:
            notes_1beat.extend(_bar_quarters(b, [43, 48, 67, 43], staff=2, prefix="lh"))
        else:
            notes_1beat.extend(_bar_quarters(b, [36, 43, 48, 55], staff=2, prefix="lh"))

    res_1b = ScoreResult(beat_grid=_make_grid(8), key_fifths=0, key_mode="major", notes=notes_1beat, pedal_lines=[])
    tree_1b = build_musicxml_tree(res_1b)
    assert _extract_xml_clefs(tree_1b.getroot()) == {1: [(1, "G", "2"), (2, "F", "4")]}

    # 2b: Whole-bar G4 (3 ledger lines in bass: savings = 3.0 == round-trip switch 3.0 -> tie prefers fewer switches!)
    notes_1bar_g4: List[QuantizedNote] = []
    for b in range(8):
        notes_1bar_g4.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh"))
        if b == 4:
            notes_1bar_g4.extend(_bar_quarters(b, [67, 67, 67, 67], staff=2, prefix="lh"))
        else:
            notes_1bar_g4.extend(_bar_quarters(b, [36, 43, 48, 55], staff=2, prefix="lh"))
    assert estimate_clef_segments(notes_1bar_g4, num_bars=8)[2] == [(0, 8, "bass")]

    # 2c: 1 full bar of 4-ledger-line LH chords (B4-D5-F5 = pitches 71, 74, 77 -> savings = 5.0 > 3.0) -> switches cleanly!
    notes_4ll: List[QuantizedNote] = []
    for b in range(8):
        notes_4ll.extend(_bar_quarters(b, [72, 76, 79, 84], staff=1, prefix="rh"))
        if b == 4:
            notes_4ll.extend(_bar_chords(b, [[71, 74, 77]] * 4, staff=2, prefix="lh"))
        else:
            notes_4ll.extend(_bar_quarters(b, [36, 43, 48, 55], staff=2, prefix="lh"))

    res_4ll = ScoreResult(beat_grid=_make_grid(8), key_fifths=0, key_mode="major", notes=notes_4ll, pedal_lines=[])
    xml_4ll = tmp_path / "lh_4ll_bar.musicxml"
    export_musicxml(res_4ll, xml_4ll)
    val = validate_musicxml(xml_4ll)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    root_4ll = ET.parse(str(xml_4ll)).getroot()
    assert _extract_xml_clefs(root_4ll) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        5: [(2, "G", "2")],
        6: [(2, "F", "4")],
    }


def test_sustained_high_lh_passage_switches_staff2_and_returns(tmp_path: Path):
    """Test 3: Sustained 4-bar high LH passage (E4..G5) switches staff 2 to treble and back to bass."""
    notes: List[QuantizedNote] = []
    rh_bar = [67, 72, 76, 79]  # G4, C5, E5, G5
    lh_low = [36, 43, 48, 55]  # C2, G2, C3, G3
    lh_high = [64, 67, 72, 79]  # E4, G4, C5, G5
    for b in range(12):
        notes.extend(_bar_quarters(b, rh_bar, staff=1, prefix="rh"))
        notes.extend(_bar_quarters(b, lh_high if 4 <= b < 8 else lh_low, staff=2, prefix="lh"))

    res = ScoreResult(beat_grid=_make_grid(12), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "sustained_high_lh.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    assert _extract_xml_clefs(root) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        5: [(2, "G", "2")],
        9: [(2, "F", "4")],
    }

    # Verify both partitura and music21 parse exact staff numbers and offset 0 for every clef change
    pt_clefs, m21_by_staff = _extract_partitura_and_music21_clefs(xml_path)
    assert pt_clefs == [
        (0, 1, "G", 2),
        (0, 2, "F", 4),
        (4 * 96, 2, "G", 2),
        (8 * 96, 2, "F", 4),
    ]
    assert m21_by_staff[1] == [(1, 0.0, "G", 2)]
    assert m21_by_staff[2] == [(1, 0.0, "F", 4), (5, 0.0, "G", 2), (9, 0.0, "F", 4)]


def test_sustained_low_rh_passage_switches_staff1_and_returns(tmp_path: Path):
    """Test 4: Sustained 4-bar low RH passage (C2..G3) switches staff 1 to bass and back to treble."""
    notes: List[QuantizedNote] = []
    rh_norm = [64, 67, 72, 76]  # E4, G4, C5, E5
    rh_low = [36, 43, 48, 55]  # C2, G2, C3, G3
    lh_low = [36, 40, 43, 48]  # C2, E2, G2, C3
    for b in range(12):
        notes.extend(_bar_quarters(b, rh_low if 4 <= b < 8 else rh_norm, staff=1, prefix="rh"))
        notes.extend(_bar_quarters(b, lh_low, staff=2, prefix="lh"))

    res = ScoreResult(beat_grid=_make_grid(12), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "sustained_low_rh.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    assert _extract_xml_clefs(root) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        5: [(1, "F", "4")],
        9: [(1, "G", "2")],
    }

    pt_clefs, m21_by_staff = _extract_partitura_and_music21_clefs(xml_path)
    assert pt_clefs == [
        (0, 1, "G", 2),
        (0, 2, "F", 4),
        (4 * 96, 1, "F", 4),
        (8 * 96, 1, "G", 2),
    ]
    assert m21_by_staff[1] == [(1, 0.0, "G", 2), (5, 0.0, "F", 4), (9, 0.0, "G", 2)]
    assert m21_by_staff[2] == [(1, 0.0, "F", 4)]


def test_simultaneous_key_time_clef_tempo_change_dtd_order(tmp_path: Path):
    """Test 5: Simultaneous <key> + <time> + <clef> + <direction> change emits ONE DTD-ordered <attributes>."""
    # Bars 0..3 (measures 1..4): 4/4, C major (0), 80 BPM, LH low (bass)
    # Bars 4..7 (measures 5..8): 6/8, E major (+4), 120 dotted-quarter BPM, LH high E4..G#5 (treble)
    grid = _make_grid(8, bpm=80.0, ts=TimeSignature(4, 4))
    notes: List[QuantizedNote] = []
    for b in range(4):
        on_q = float(b * 4)
        for beat, (p_rh, p_lh) in enumerate(zip([64, 67, 72, 76], [36, 43, 48, 55])):
            notes.append(_qnote(f"rh_a_{b}_{beat}", p_rh, on_q + beat, 1.0, b + 1, float(beat), 1))
            notes.append(_qnote(f"lh_a_{b}_{beat}", p_lh, on_q + beat, 1.0, b + 1, float(beat), 2))
    for b in range(4):
        on_q = 16.0 + float(b * 3)
        # 6/8 bar = 3 quarters = two dotted-quarter beats (1.5 each)
        for beat, (p_rh, p_lh) in enumerate(zip([76, 80], [68, 76])):  # RH E5/G#5, LH G#4/E5
            notes.append(_qnote(f"rh_b_{b}_{beat}", p_rh, on_q + 1.5 * beat, 1.5, 5 + b, float(beat), 1))
            notes.append(_qnote(f"lh_b_{b}_{beat}", p_lh, on_q + 1.5 * beat, 1.5, 5 + b, float(beat), 2))

    res = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={
            "metre_segments": [(0, 4, TimeSignature(4, 4)), (4, 8, TimeSignature(6, 8))],
            "key_segments": [(0, 4, 0, "major"), (4, 8, 4, "major")],
            "tempo_segments": [(0, 4, 80.0), (4, 8, 120.0)],
        },
    )

    xml_path = tmp_path / "simultaneous_key_time_clef_tempo.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["max_attributes_per_measure"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m5 = root.find("./part/measure[@number='5']")
    assert m5 is not None
    attrs_list = m5.findall("attributes")
    assert len(attrs_list) == 1
    assert [child.tag for child in attrs_list[0]] == ["key", "time", "clef"]
    c_el = attrs_list[0].find("clef")
    assert c_el.attrib["number"] == "2"
    assert c_el.find("sign").text == "G"
    assert c_el.find("line").text == "2"

    m5_tags = [child.tag for child in m5]
    assert m5_tags.index("attributes") < m5_tags.index("direction") < m5_tags.index("note")

    pt_clefs, m21_by_staff = _extract_partitura_and_music21_clefs(xml_path)
    assert pt_clefs == [
        (0, 1, "G", 2),
        (0, 2, "F", 4),
        (4 * 96, 2, "G", 2),
    ]
    assert m21_by_staff[1] == [(1, 0.0, "G", 2)]
    assert m21_by_staff[2] == [(1, 0.0, "F", 4), (5, 0.0, "G", 2)]


def test_silent_bars_never_trigger_spurious_clef_switches(tmp_path: Path):
    """Test 6: Silent/rest bars between or after passages never trigger spurious clef switches."""
    # Bars 0..3: bass LH
    # Bars 4..5: SILENT LH (RH keeps playing)
    # Bars 6..9: high LH (E4..G5) -> switch MUST land on bar 6 (measure 7), NOT silent bar 4!
    # Bars 10..11: SILENT LH
    # Bars 12..15: bass LH -> switch back MUST land on bar 12 (measure 13), NOT silent bar 10!
    # Bars 16..17: SILENT LH at end -> stays bass
    notes: List[QuantizedNote] = []
    for b in range(18):
        notes.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh"))
        if b < 4 or 12 <= b < 16:
            notes.extend(_bar_quarters(b, [36, 43, 48, 55], staff=2, prefix="lh"))
        elif 6 <= b < 10:
            notes.extend(_bar_quarters(b, [64, 67, 72, 79], staff=2, prefix="lh"))

    res = ScoreResult(beat_grid=_make_grid(18), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "silent_gaps.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    assert _extract_xml_clefs(root) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        7: [(2, "G", "2")],
        13: [(2, "F", "4")],
    }

    # Also verify trailing silent bars after a high LH ending do NOT emit a spurious switch back to bass
    notes_trail: List[QuantizedNote] = []
    for b in range(10):
        notes_trail.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh"))
        if b < 4:
            notes_trail.extend(_bar_quarters(b, [36, 43, 48, 55], staff=2, prefix="lh"))
        elif b < 8:
            notes_trail.extend(_bar_quarters(b, [64, 67, 72, 79], staff=2, prefix="lh"))
    segs_trail = estimate_clef_segments(notes_trail, num_bars=10)
    assert segs_trail[2] == [(0, 4, "bass"), (4, 10, "treble")]


def test_opening_non_default_clef_and_pickup_measure(tmp_path: Path):
    """Opening high LH passage starts in (G2, G2) at measure 0/1; pickup shares measure 1's clef."""
    # 1-beat pickup + 8 full bars: pickup + bars 0..3 high LH (E4..G5), bars 4..7 low LH (C2..G3)
    grid = _make_grid(8, bpm=120.0, ts=TimeSignature(4, 4), pickup_beats=1)
    notes: List[QuantizedNote] = [
        _qnote("pu_rh", 76, 0.0, 1.0, 0, 0.0, 1),
        _qnote("pu_lh", 67, 0.0, 1.0, 0, 0.0, 2),
    ]
    for b in range(8):
        base_q = 1.0 + float(b * 4)
        for beat, p in enumerate([72, 76, 79, 84]):
            notes.append(_qnote(f"rh_{b}_{beat}", p, base_q + beat, 1.0, b + 1, float(beat), 1))
        lh_pitches = [64, 67, 72, 79] if b < 4 else [36, 43, 48, 55]
        for beat, p in enumerate(lh_pitches):
            notes.append(_qnote(f"lh_{b}_{beat}", p, base_q + beat, 1.0, b + 1, float(beat), 2))

    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "opening_treble_lh_pickup.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    # Pickup measure 0 opens in (G2, G2); measure 1 emits NO redundant clef; measure 5 switches LH to F4
    assert _extract_xml_clefs(root) == {
        0: [(1, "G", "2"), (2, "G", "2")],
        5: [(2, "F", "4")],
    }


def test_metadata_override_auto_clefs_flag_and_validation(tmp_path: Path):
    """Verify metadata['clef_segments'] precedence, auto_clefs=False, rest-only staff change, and invalid input rejection."""
    notes: List[QuantizedNote] = []
    for b in range(8):
        notes.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh"))
        notes.extend(_bar_quarters(b, [64, 67, 72, 79] if b >= 4 else [36, 43, 48, 55], staff=2, prefix="lh"))

    # 1. auto_clefs=False suppresses automatic clef switching
    res_auto_off = ScoreResult(beat_grid=_make_grid(8), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    tree_off = build_musicxml_tree(res_auto_off, auto_clefs=False)
    assert _extract_xml_clefs(tree_off.getroot()) == {1: [(1, "G", "2"), (2, "F", "4")]}

    # 2. Explicit metadata overrides even when auto_clefs=False, and works on a rest-only staff 2
    rh_only_notes = [qn for b in range(6) for qn in _bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh")]
    res_rest_clef = ScoreResult(
        beat_grid=_make_grid(6),
        key_fifths=0,
        key_mode="major",
        notes=rh_only_notes,
        pedal_lines=[],
        metadata={"clef_segments": {2: [(0, 3, "bass"), (3, 6, "treble")]}},
    )
    xml_rest = tmp_path / "explicit_rest_staff_clef.musicxml"
    export_musicxml(res_rest_clef, xml_rest, auto_clefs=False)
    val = validate_musicxml(xml_rest)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert _extract_xml_clefs(ET.parse(str(xml_rest)).getroot()) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        4: [(2, "G", "2")],
    }
    pt_clefs, m21_by_staff = _extract_partitura_and_music21_clefs(xml_rest)
    assert pt_clefs == [(0, 1, "G", 2), (0, 2, "F", 4), (3 * 96, 2, "G", 2)]
    assert m21_by_staff[2] == [(1, 0.0, "F", 4), (4, 0.0, "G", 2)]

    # 2b. Partial clef override with auto_clefs=True: override staff 1 explicitly while staff 2 auto-switches
    res_partial = ScoreResult(
        beat_grid=_make_grid(8),
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={"clef_segments": {1: [(0, 2, "treble"), (2, 12, "bass")]}},  # overhanging end >= 8 accepted
    )
    tree_partial = build_musicxml_tree(res_partial, auto_clefs=True)
    assert _extract_xml_clefs(tree_partial.getroot()) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        3: [(1, "F", "4")],
        5: [(2, "G", "2")],
    }

    # 3. Malformed metadata['clef_segments'] raises ValueError
    bad_metas = [
        "not_a_dict",
        {3: [(0, 8, "treble")]},
        {2: [(0, 8, "bass")], "2": [(0, 8, "treble")]},  # duplicate normalized staff key
        {2: []},
        {2: [(1, 8, "bass")]},  # does not start at 0
        {2: [(0, 4, "bass"), (5, 8, "treble")]},  # gap
        {2: [(0, 5, "bass"), (4, 8, "treble")]},  # overlap
        {2: [(0, 4, "bass")]},  # short coverage
        {2: [(0, 8, "alto")]},  # unsupported clef
    ]
    for bad in bad_metas:
        res_bad = ScoreResult(
            beat_grid=_make_grid(8),
            key_fifths=0,
            key_mode="major",
            notes=notes,
            pedal_lines=[],
            metadata={"clef_segments": bad},
        )
        with pytest.raises(ValueError):
            build_musicxml_tree(res_bad)


def test_missing_spelling_fallback_consistent_between_clef_and_xml(tmp_path: Path):
    """QuantizedNotes constructed with default C4 spelling fall back to MIDI pitch consistently in clef DP and XML."""
    notes: List[QuantizedNote] = []
    for b in range(8):
        notes.extend(_bar_quarters(b, [64, 67, 72, 76], staff=1, prefix="rh", with_spelling=False))
        lh_pitches = [64, 67, 72, 79] if b >= 4 else [36, 43, 48, 55]
        notes.extend(_bar_quarters(b, lh_pitches, staff=2, prefix="lh", with_spelling=False))

    res = ScoreResult(beat_grid=_make_grid(8), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "missing_spelling.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True

    root = ET.parse(str(xml_path)).getroot()
    assert _extract_xml_clefs(root) == {
        1: [(1, "G", "2"), (2, "F", "4")],
        5: [(2, "G", "2")],
    }
    # Measure 5 staff 2 notes must actually emit E4, G4, C5, G5 (not C4!)
    m5 = root.find("./part/measure[@number='5']")
    m5_lh_pitches = [
        (n.find("pitch/step").text, int(n.find("pitch/octave").text))
        for n in m5.findall("note")
        if n.find("pitch") is not None and n.find("staff").text == "2"
    ]
    assert m5_lh_pitches == [("E", 4), ("G", 4), ("C", 5), ("G", 5)]


def test_chromatic_unison_standalone_sustain_and_pickup_tie(tmp_path: Path):
    """Verify chromatic unison weighting, standalone sustained bar sizing, and pickup tie spillover."""
    # 1. Chromatic unison chord on staff 2: C4(60), F5(77), F#5(78) held for 1 full bar.
    #    Bass ledger lines = (1 + 6 + 6)/3 = 4.333, Treble = (1 + 0 + 0)/3 = 0.333 -> savings = 4.0 > 3.0 -> treble!
    chrom_notes = [
        _qnote("c4", 60, 0.0, 4.0, 1, 0.0, 2, voice=1),
        _qnote("f5", 77, 0.0, 4.0, 1, 0.0, 2, voice=1),
        _qnote("fs5", 78, 0.0, 4.0, 1, 0.0, 2, voice=2),
    ]
    assert estimate_clef_segments(chrom_notes, num_bars=1)[2] == [(0, 1, "treble")]
    res_chrom = ScoreResult(beat_grid=_make_grid(1), key_fifths=0, key_mode="major", notes=chrom_notes, pedal_lines=[])
    assert _extract_xml_clefs(build_musicxml_tree(res_chrom).getroot()) == {
        1: [(1, "G", "2"), (2, "G", "2")]
    }

    # 2. Standalone sustained tail when num_bars is omitted: G5 on beat 4 of m1 held for 9 quarters -> 3 bars treble
    tail_notes = [_qnote("g5_tail", 79, 3.0, 9.0, 1, 3.0, 2)]
    assert estimate_clef_segments(tail_notes)[2] == [(0, 3, "treble")]
    res_tail = ScoreResult(beat_grid=_make_grid(3), key_fifths=0, key_mode="major", notes=tail_notes, pedal_lines=[])
    assert _extract_xml_clefs(build_musicxml_tree(res_tail).getroot()) == {
        1: [(1, "G", "2"), (2, "G", "2")]
    }

    # 3. Standalone pickup note tied across measure 1: G4 held 5 quarters from 1-quarter pickup -> treble (matches export)
    pu_tie_notes = [_qnote("pu_g4", 67, 0.0, 5.0, 0, 0.0, 2)]
    assert estimate_clef_segments(pu_tie_notes, num_bars=1)[2] == [(0, 1, "treble")]
    res_pu_tie = ScoreResult(
        beat_grid=_make_grid(1, pickup_beats=1),
        key_fifths=0,
        key_mode="major",
        notes=pu_tie_notes,
        pedal_lines=[],
    )
    xml_pu = tmp_path / "pickup_tie_clef.musicxml"
    export_musicxml(res_pu_tie, xml_pu)
    assert validate_musicxml(xml_pu)["valid"] is True
    assert _extract_xml_clefs(ET.parse(str(xml_pu)).getroot()) == {
        0: [(1, "G", "2"), (2, "G", "2")]
    }


def test_simultaneous_key_clef_change_accidentals_ties_and_enharmonic_b_sharp(tmp_path: Path):
    """Verify <pitch/alter> and <accidental> across simultaneous key+clef change, ties, and B#3 spelling."""
    # Bars 0..1 (m1..2): C major (0), LH low bass; m2 beat 4 ties F#4(66) across barline into m3 beat 1
    # Bars 2..5 (m3..6): E major (+4), LH high treble -> m3 has simultaneous <key> (+4) + <clef number="2"> (G2)
    notes: List[QuantizedNote] = [
        *_bar_quarters(0, [64, 67, 72, 76], staff=1, prefix="rh"),
        *_bar_quarters(0, [36, 43, 48, 55], staff=2, prefix="lh"),
        *_bar_quarters(1, [64, 67, 72, 76], staff=1, prefix="rh"),
        # m2 staff 2: C3, G3, C3, then F#4 tied from m2 beat 4 (q=7.0) into m3 beat 1 (q=9.0)
        _qnote("lh_m2_0", 48, 4.0, 1.0, 2, 0.0, 2),
        _qnote("lh_m2_1", 55, 5.0, 1.0, 2, 1.0, 2),
        _qnote("lh_m2_2", 48, 6.0, 1.0, 2, 2.0, 2),
        _qnote("lh_m2_tie_fs4", 66, 7.0, 2.0, 2, 3.0, 2),
        # m3 staff 2 (E major, treble clef): beat 1 is tied F#4 continuation; beat 2 fresh F natural 4;
        # beat 3 fresh F#4 re-attack (must restore sharp after F natural!); beat 4 octave-crossing B#3 (pitch 60!)
        *_bar_quarters(2, [68, 71, 76, 80], staff=1, prefix="rh"),
        _qnote("lh_m3_fnat4", 65, 9.0, 1.0, 3, 1.0, 2),
        _qnote("lh_m3_fs4_re", 66, 10.0, 1.0, 3, 2.0, 2),
        QuantizedNote(
            note_id="lh_m3_bsharp3",
            pitch=60,
            onset_sec=5.5,
            offset_sec=6.0,
            velocity=80,
            onset_beat=11.0,
            duration_beat=1.0,
            onset_quarter=11.0,
            duration_quarter=1.0,
            measure=3,
            beat_in_measure=3.0,
            subdivision=1,
            staff=2,
            voice=1,
            step="B",
            alter=1,
            octave=3,
        ),
    ]
    for b in range(3, 6):
        notes.extend(_bar_quarters(b, [68, 71, 76, 80], staff=1, prefix="rh"))
        notes.extend(_bar_quarters(b, [64, 68, 71, 76], staff=2, prefix="lh"))

    res = ScoreResult(
        beat_grid=_make_grid(6),
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={"key_segments": [(0, 2, 0, "major"), (2, 6, 4, "major")]},
    )
    xml_path = tmp_path / "key_clef_acc_tie.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["tie_starts"] == val["tie_stops"] == 1

    root = ET.parse(str(xml_path)).getroot()
    m3 = root.find("./part/measure[@number='3']")
    attrs_m3 = m3.find("attributes")
    assert [child.tag for child in attrs_m3] == ["key", "clef"]

    m3_lh_notes = [
        n for n in m3.findall("note")
        if n.find("pitch") is not None and n.find("staff").text == "2"
    ]
    assert len(m3_lh_notes) == 4
    # 1. Tied F#4 continuation: alter=1, tie stop, NO printed accidental
    assert m3_lh_notes[0].find("pitch/step").text == "F"
    assert m3_lh_notes[0].find("pitch/alter").text == "1"
    assert m3_lh_notes[0].find("tie[@type='stop']") is not None
    assert m3_lh_notes[0].find("accidental") is None
    # 2. Fresh F natural 4 in E major: no alter element, printed natural
    assert m3_lh_notes[1].find("pitch/step").text == "F"
    assert m3_lh_notes[1].find("pitch/alter") is None
    assert m3_lh_notes[1].find("accidental").text == "natural"
    # 3. Fresh F#4 re-attack after F natural: alter=1, printed sharp
    assert m3_lh_notes[2].find("pitch/step").text == "F"
    assert m3_lh_notes[2].find("pitch/alter").text == "1"
    assert m3_lh_notes[2].find("accidental").text == "sharp"
    # 4. Valid octave-crossing enharmonic B#3 (pitch 60): preserved as B#3 with printed sharp!
    assert m3_lh_notes[3].find("pitch/step").text == "B"
    assert m3_lh_notes[3].find("pitch/alter").text == "1"
    assert m3_lh_notes[3].find("pitch/octave").text == "3"
    assert m3_lh_notes[3].find("accidental").text == "sharp"


def test_validate_musicxml_rejects_bad_attributes_dtd_order(tmp_path: Path):
    """validate_musicxml flags out-of-order <attributes> children and inverted <clef> children."""
    notes = _bar_quarters(0, [60, 64, 67, 72], staff=1) + _bar_quarters(0, [36, 43, 48, 55], staff=2)
    res = ScoreResult(beat_grid=_make_grid(1), key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "bad_dtd.musicxml"
    export_musicxml(res, xml_path)

    # 1. Corrupt <attributes> by moving <clef> before <divisions>
    tree = ET.parse(str(xml_path))
    attrs = tree.getroot().find("./part/measure[@number='1']/attributes")
    clef_el = attrs.find("clef")
    attrs.remove(clef_el)
    attrs.insert(0, clef_el)
    tree.write(str(xml_path), encoding="utf-8", xml_declaration=True)

    val = validate_musicxml(xml_path)
    assert val["attributes_dtd_valid"] is False
    assert val["valid"] is False

    # 2. Corrupt <clef> by putting <line> before <sign>
    xml_bad_clef = tmp_path / "bad_clef_order.musicxml"
    export_musicxml(res, xml_bad_clef)
    tree2 = ET.parse(str(xml_bad_clef))
    clef2 = tree2.getroot().find("./part/measure[@number='1']/attributes/clef")
    line_el = clef2.find("line")
    clef2.remove(line_el)
    clef2.insert(0, line_el)
    tree2.write(str(xml_bad_clef), encoding="utf-8", xml_declaration=True)

    val2 = validate_musicxml(xml_bad_clef)
    assert val2["attributes_dtd_valid"] is False
    assert val2["valid"] is False

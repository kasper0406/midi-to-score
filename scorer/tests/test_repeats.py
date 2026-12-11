"""Comprehensive tests for automatic repeat section detection and MusicXML 3.1 repeat/volta engraving."""

from __future__ import annotations

import copy
import json
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from scorer.musicxml import (
    _validate_barlines_dtd_order,
    build_musicxml_tree,
    export_musicxml,
    validate_musicxml,
)
from scorer.repeats import REPEAT_MAP_SCHEMA_VERSION, RepeatConfig, RepeatSection, detect_repeat_sections
from scorer.silence import restore_score_timestamps
from scorer.types import BeatGrid, PedalLine, QuantizedNote, ScoreResult, TimeSignature

_PC_TO_STEP_ALTER: Tuple[Tuple[str, int], ...] = (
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


def _spell(pitch: int) -> Tuple[str, int, int]:
    step, alter = _PC_TO_STEP_ALTER[pitch % 12]
    octave = (pitch // 12) - 1
    return step, alter, octave


def _make_bar_notes(
    bar_idx_1: int,
    rh_events: Sequence[Tuple[float, float, int]],
    lh_events: Sequence[Tuple[float, float, int]],
    *,
    qpb: float = 4.0,
    beats_per_bar: int = 4,
    grid: Optional[BeatGrid] = None,
    note_id_prefix: str = "n",
) -> List[QuantizedNote]:
    """Build QuantizedNotes for 1-indexed `bar_idx_1` from `(rel_onset_q, dur_q, pitch)` events."""
    bar_start_q = (bar_idx_1 - 1) * qpb
    q_per_beat = qpb / float(beats_per_bar)
    out: List[QuantizedNote] = []
    for staff, evs in ((1, rh_events), (2, lh_events)):
        for k, (rel_q, dur_q, pitch) in enumerate(evs):
            on_q = bar_start_q + rel_q
            on_b = on_q / q_per_beat
            dur_b = dur_q / q_per_beat
            on_s = grid.beat_to_sec(on_b) if grid is not None else on_b * 0.5
            off_s = grid.beat_to_sec(on_b + dur_b) if grid is not None else (on_b + dur_b) * 0.5
            step, alter, octave = _spell(pitch)
            out.append(
                QuantizedNote(
                    note_id=f"{note_id_prefix}_b{bar_idx_1}_s{staff}_{k}",
                    pitch=int(pitch),
                    onset_sec=float(on_s),
                    offset_sec=float(off_s),
                    velocity=80,
                    onset_beat=float(on_b),
                    duration_beat=float(dur_b),
                    onset_quarter=float(on_q),
                    duration_quarter=float(dur_q),
                    measure=bar_idx_1,
                    beat_in_measure=float(rel_q / q_per_beat),
                    subdivision=4,
                    staff=staff,
                    voice=1,
                    step=step,
                    alter=alter,
                    octave=octave,
                )
            )
    return out


def _make_uniform_grid(
    num_bars: int,
    *,
    ts: TimeSignature = TimeSignature(4, 4),
    bpm: float = 120.0,
    per_bar_bpm: Optional[Sequence[float]] = None,
) -> BeatGrid:
    bpb = ts.beats_per_bar
    beats_sec: List[float] = []
    downbeat_indices: List[int] = []
    t = 0.0
    for b in range(num_bars):
        bar_bpm = per_bar_bpm[b] if (per_bar_bpm is not None and b < len(per_bar_bpm)) else bpm
        ibi = 60.0 / float(bar_bpm)
        downbeat_indices.append(len(beats_sec))
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    downbeats_sec = [beats_sec[i] for i in downbeat_indices]
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        downbeat_indices=downbeat_indices,
        time_signature=ts,
        pickup_beats=0,
        tempo_bpm_median=bpm,
    )


def _motif_a_bars() -> List[Tuple[List[Tuple[float, float, int]], List[Tuple[float, float, int]]]]:
    """Return 8 musically distinct bars (each with 4 RH + 4 LH notes = 8 notes/bar, 64/pass)."""
    rh_melodies = [
        [72, 74, 76, 79],
        [77, 76, 74, 72],
        [74, 76, 77, 81],
        [79, 77, 76, 74],
        [76, 79, 81, 84],
        [83, 81, 79, 76],
        [74, 77, 79, 83],
        [84, 79, 76, 72],
    ]
    lh_basses = [
        [48, 55, 52, 55],
        [53, 57, 55, 57],
        [50, 57, 53, 57],
        [43, 50, 47, 50],
        [48, 55, 52, 55],
        [45, 52, 48, 52],
        [43, 50, 47, 53],
        [48, 52, 55, 48],
    ]
    bars = []
    for rh_p, lh_p in zip(rh_melodies, lh_basses):
        rh = [(float(i), 1.0, p) for i, p in enumerate(rh_p)]
        lh = [(float(i), 1.0, p) for i, p in enumerate(lh_p)]
        bars.append((rh, lh))
    return bars


def _build_score_from_bars(
    bars: Sequence[Tuple[Sequence[Tuple[float, float, int]], Sequence[Tuple[float, float, int]]]],
    *,
    ts: TimeSignature = TimeSignature(4, 4),
    bpm: float = 120.0,
    per_bar_bpm: Optional[Sequence[float]] = None,
    pedals: Sequence[PedalLine] = (),
    metadata: Optional[Dict[str, object]] = None,
    title: str = "Repeat Test",
) -> ScoreResult:
    grid = _make_uniform_grid(len(bars), ts=ts, bpm=bpm, per_bar_bpm=per_bar_bpm)
    notes: List[QuantizedNote] = []
    for idx, (rh, lh) in enumerate(bars, start=1):
        notes.extend(
            _make_bar_notes(
                idx,
                rh,
                lh,
                qpb=ts.quarters_per_bar,
                beats_per_bar=ts.beats_per_bar,
                grid=grid,
            )
        )
    notes.sort(key=lambda n: (n.onset_quarter, n.staff, n.pitch))
    return ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=list(pedals),
        title=title,
        composer="Test",
        metadata=dict(metadata) if metadata is not None else {},
    )


def _m21_note_sequence(score) -> List[Tuple[float, int]]:
    """Extract sorted `(offset_quarter, midi_pitch)` for all note attacks from a music21 stream."""
    out: List[Tuple[float, int]] = []
    for n in score.flatten().notes:
        off = round(float(n.offset), 4)
        if hasattr(n, "notes"):
            # Chord: check individual member ties
            for sub in n.notes:
                if sub.tie is not None and sub.tie.type in ("stop", "continue"):
                    continue
                out.append((off, int(sub.pitch.midi)))
        else:
            if n.tie is not None and n.tie.type in ("stop", "continue"):
                continue
            out.append((off, int(n.pitch.midi)))
    out.sort()
    return out


def _partitura_note_sequence(part) -> List[Tuple[float, int]]:
    """Extract sorted `(onset_beat_rounded, midi_pitch)` from a partitura Part."""
    na = part.note_array()
    out = [(round(float(row["onset_beat"]), 4), int(row["pitch"])) for row in na]
    out.sort()
    return out


def test_plain_8bar_repeat_detection_and_roundtrip(tmp_path: Path) -> None:
    """Plain 8-bar |: A :| repeat (exact + jittered pass 2) folds 16->8 and round-trips via partitura & music21."""
    import music21
    import partitura as pt

    motif = _motif_a_bars()
    exact_res = _build_score_from_bars(motif + motif, title="Plain 8-Bar Exact")

    # Verify repeat detection is non-mutating & fast, and unfolded export via min_repeat_bars works cleanly
    notes_snap = copy.deepcopy(exact_res.notes)
    beats_snap = list(exact_res.beat_grid.beats_sec)
    xml_unfolded = tmp_path / "default_unfolded.musicxml"
    export_musicxml(copy.deepcopy(exact_res), xml_unfolded, repeat_config=RepeatConfig(min_bars=9999))
    assert len(ET.parse(xml_unfolded).findall(".//measure")) == 16

    # Run repeat detection directly and verify non-mutation & speed
    t0 = time.perf_counter()
    rm = detect_repeat_sections(exact_res)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0  # generous CI ceiling; typically < 1 ms
    assert exact_res.notes == notes_snap
    assert exact_res.beat_grid.beats_sec == beats_snap
    assert rm["folded"] is True
    assert len(rm["repeats"]) == 1
    rep = rm["repeats"][0]
    assert rep["unfolded_pass1"] == [1, 8]
    assert rep["unfolded_pass2"] == [9, 16]
    assert rep["volta1_unfolded"] is None
    assert rep["volta2_unfolded"] is None
    assert rep["visual_body"] == [1, 8]
    assert rep["times"] == 2
    assert json.loads(json.dumps(rm)) == rm

    # Default export automatically folds -> 8 visual bars + valid MusicXML 3.1 barlines
    xml_folded = tmp_path / "plain_folded.musicxml"
    export_musicxml(exact_res, xml_folded)
    root = ET.parse(xml_folded).getroot()
    measures = root.findall(".//measure")
    assert [m.get("number") for m in measures] == [str(i) for i in range(1, 9)]

    # Verify <barline location="left"> is FIRST in measure 1, <barline location="right"> is LAST in measure 8
    m1_children = list(measures[0])
    assert m1_children[0].tag == "barline"
    assert m1_children[0].get("location") == "left"
    assert [c.tag for c in m1_children[0]] == ["bar-style", "repeat"]
    assert m1_children[0].findtext("bar-style") == "heavy-light"
    assert m1_children[0].find("repeat").get("direction") == "forward"

    m8_children = list(measures[-1])
    assert m8_children[-1].tag == "barline"
    assert m8_children[-1].get("location") == "right"
    assert [c.tag for c in m8_children[-1]] == ["bar-style", "repeat"]
    assert m8_children[-1].findtext("bar-style") == "light-heavy"
    assert m8_children[-1].find("repeat").get("direction") == "backward"

    val = validate_musicxml(xml_folded)
    assert val["valid"] is True
    assert val["barlines_dtd_valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True

    # Round-trip unfold via BOTH partitura (unfold_part_maximal) AND music21 (expandRepeats)!
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_unfolded_ref = pt.score.merge_parts(pt.load_score(str(xml_unfolded)))
        pt_folded = pt.score.merge_parts(pt.load_score(str(xml_folded)))
        pt_expanded = pt.score.unfold_part_maximal(pt_folded)
        assert _partitura_note_sequence(pt_expanded) == _partitura_note_sequence(pt_unfolded_ref)

        m21_ref = music21.converter.parse(str(xml_unfolded))
        m21_folded = music21.converter.parse(str(xml_folded))
        m21_expanded = m21_folded.expandRepeats()
        assert _m21_note_sequence(m21_expanded) == _m21_note_sequence(m21_ref)

    # Now test with small transcription jitter (±1 16th slot) + 1 missed note on pass 2
    motif_pass2 = copy.deepcopy(motif)
    # Shift one note in bar 2 by +0.25 quarter (1 sixteenth slot)
    rh2 = list(motif_pass2[1][0])
    on_q, dur_q, p = rh2[2]
    rh2[2] = (on_q + 0.25, dur_q - 0.25, p)
    motif_pass2[1] = (rh2, motif_pass2[1][1])
    # Drop 1 note in bar 6 of pass 2
    rh6 = list(motif_pass2[5][0])
    rh6.pop(1)
    motif_pass2[5] = (rh6, motif_pass2[5][1])

    jitter_res = _build_score_from_bars(motif + motif_pass2, title="Plain 8-Bar Jitter")
    rm_jit = detect_repeat_sections(jitter_res)
    assert rm_jit["folded"] is True
    assert len(rm_jit["repeats"]) == 1
    assert rm_jit["repeats"][0]["unfolded_pass1"] == [1, 8]
    assert rm_jit["repeats"][0]["unfolded_pass2"] == [9, 16]
    assert rm_jit["repeats"][0]["similarity"]["pitch_onset_f1"] >= 0.90
    assert rm_jit["repeats"][0]["similarity"]["pitch_f1"] >= 0.92


@pytest.mark.parametrize("volta_bars", [1, 2])
@pytest.mark.parametrize("with_coda", [False, True])
def test_volta_1st_2nd_endings_and_unfold(
    tmp_path: Path, volta_bars: int, with_coda: bool
) -> None:
    """8-bar repeat with 1-bar and 2-bar 1st/2nd endings unfolds via music21 & partitura to A+x+A+y."""
    import music21
    import partitura as pt

    motif = _motif_a_bars()
    volta1 = [
        ([(0.0, 1.0, 67), (1.0, 1.0, 71), (2.0, 1.0, 74), (3.0, 1.0, 77)], [(0.0, 2.0, 43), (2.0, 2.0, 47)]),
        ([(0.0, 1.0, 76), (1.0, 1.0, 74), (2.0, 1.0, 71), (3.0, 1.0, 67)], [(0.0, 2.0, 43), (2.0, 2.0, 50)]),
    ][:volta_bars]
    volta2 = [
        ([(0.0, 1.0, 84), (1.0, 1.0, 81), (2.0, 1.0, 79), (3.0, 1.0, 72)], [(0.0, 2.0, 36), (2.0, 2.0, 48)]),
        ([(0.0, 2.0, 72), (2.0, 2.0, 84)], [(0.0, 2.0, 36), (2.0, 2.0, 48)]),
    ][:volta_bars]
    coda = [
        ([(0.0, 1.0, 60), (1.0, 1.0, 64), (2.0, 1.0, 67), (3.0, 1.0, 72)], [(0.0, 4.0, 36)]),
        ([(0.0, 4.0, 72)], [(0.0, 4.0, 36)]),
    ] if with_coda else []

    all_bars = motif + volta1 + motif + volta2 + coda
    res = _build_score_from_bars(all_bars, title=f"Volta v={volta_bars} coda={with_coda}")

    xml_unfolded = tmp_path / f"volta_{volta_bars}_{with_coda}_unfolded.musicxml"
    xml_folded = tmp_path / f"volta_{volta_bars}_{with_coda}_folded.musicxml"
    export_musicxml(copy.deepcopy(res), xml_unfolded, repeat_config=RepeatConfig(min_bars=9999))
    export_musicxml(res, xml_folded)

    rm = res.metadata["repeat_map"]
    assert rm["folded"] is True
    assert len(rm["repeats"]) == 1
    rep = rm["repeats"][0]
    assert rep["unfolded_pass1"] == [1, 8]
    assert rep["volta1_unfolded"] == [9, 8 + volta_bars]
    assert rep["unfolded_pass2"] == [9 + volta_bars, 16 + volta_bars]
    assert rep["volta2_unfolded"] == [17 + volta_bars, 16 + 2 * volta_bars]
    assert rep["visual_body"] == [1, 8]
    assert rep["visual_volta1"] == [9, 8 + volta_bars]
    assert rep["visual_volta2"] == [9 + volta_bars, 8 + 2 * volta_bars]

    root = ET.parse(xml_folded).getroot()
    measures = root.findall(".//measure")
    expected_visual_bars = 8 + 2 * volta_bars + len(coda)
    assert len(measures) == expected_visual_bars

    # Verify DTD order on volta 1 end: bar-style -> ending -> repeat
    v1_end_m = measures[8 + volta_bars - 1]
    v1_right_bl = v1_end_m.findall("barline")[-1]
    assert v1_right_bl.get("location") == "right"
    assert [c.tag for c in v1_right_bl] == ["bar-style", "ending", "repeat"]
    assert v1_right_bl.find("ending").get("number") == "1"
    assert v1_right_bl.find("ending").get("type") == "stop"
    assert v1_right_bl.find("repeat").get("direction") == "backward"

    # Verify volta 2 start has NO bar-style
    v2_start_m = measures[8 + volta_bars]
    v2_left_bl = v2_start_m.findall("barline")[0]
    assert v2_left_bl.get("location") == "left"
    assert [c.tag for c in v2_left_bl] == ["ending"]
    assert v2_left_bl.find("ending").get("number") == "2"
    assert v2_left_bl.find("ending").get("type") == "start"

    # Verify volta 2 end: stop + light-heavy when final bar, discontinue when mid-piece
    v2_end_m = measures[8 + 2 * volta_bars - 1]
    v2_right_bl = v2_end_m.findall("barline")[-1]
    assert v2_right_bl.get("location") == "right"
    if with_coda:
        assert [c.tag for c in v2_right_bl] == ["ending"]
        assert v2_right_bl.find("ending").get("type") == "discontinue"
    else:
        assert [c.tag for c in v2_right_bl] == ["bar-style", "ending"]
        assert v2_right_bl.findtext("bar-style") == "light-heavy"
        assert v2_right_bl.find("ending").get("type") == "stop"

    val = validate_musicxml(xml_folded)
    assert val["valid"] is True
    assert val["barlines_dtd_valid"] is True

    # Round-trip unfold via music21 expandRepeats AND partitura unfold_part_maximal
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m21_ref = music21.converter.parse(str(xml_unfolded))
        m21_folded = music21.converter.parse(str(xml_folded))
        m21_expanded = m21_folded.expandRepeats()
        assert _m21_note_sequence(m21_expanded) == _m21_note_sequence(m21_ref)

        pt_ref = pt.score.merge_parts(pt.load_score(str(xml_unfolded)))
        pt_folded = pt.score.merge_parts(pt.load_score(str(xml_folded)))
        pt_expanded = pt.score.unfold_part_maximal(pt_folded)
        assert _partitura_note_sequence(pt_expanded) == _partitura_note_sequence(pt_ref)


def test_false_positive_traps_all_rejected() -> None:
    """All 5 classic false-positive traps MUST return folded=False / 0 repeats."""
    motif = _motif_a_bars()

    # 1. Accompaniment-dominance trap: dense identical LH (8 notes/bar), ornamented/changed RH melody (2 notes/bar)
    #    Overall pitch F1 would be > 0.80 (or even > 0.92 with 12 LH notes/bar + 2 RH notes/bar),
    #    so per-staff gate MUST reject it!
    acc_pass1 = []
    acc_pass2 = []
    for k in range(8):
        # 12 identical LH 16th/8th notes per bar + 2 RH melody notes per bar
        lh = [(i * 0.25, 0.25, 48 + (i % 4) * 3) for i in range(12)]
        rh1 = [(0.0, 2.0, 72 + k), (2.0, 2.0, 76 + (k % 3))]
        rh2 = [(0.0, 2.0, 74 + k), (2.0, 2.0, 79 + (k % 3))]  # completely different RH melody!
        acc_pass1.append((rh1, lh))
        acc_pass2.append((rh2, lh))
    res_acc = _build_score_from_bars(acc_pass1 + acc_pass2)
    assert detect_repeat_sections(res_acc)["folded"] is False

    # 2. Octave-variation trap: identical RH melody, LH drops an octave in pass 2
    oct_pass2 = [
        (rh, [(on, dur, p - 12) for on, dur, p in lh])
        for rh, lh in motif
    ]
    res_oct = _build_score_from_bars(motif + oct_pass2)
    assert detect_repeat_sections(res_oct)["folded"] is False

    # 3. Sparse / empty bars (8 bars of 0-1 notes repeated)
    sparse = [
        ([(0.0, 4.0, 60)] if i % 2 == 0 else [], [])
        for i in range(8)
    ]
    res_sparse = _build_score_from_bars(sparse + sparse)
    assert detect_repeat_sections(res_sparse)["folded"] is False

    # 4. Non-contiguous A - B - A reprise (4-bar contrasting B section between A and A)
    contrasting_b = [
        ([(0.0, 1.0, 61), (1.0, 1.0, 63), (2.0, 1.0, 66), (3.0, 1.0, 68)], [(0.0, 2.0, 37), (2.0, 2.0, 44)]),
        ([(0.0, 1.0, 70), (1.0, 1.0, 68), (2.0, 1.0, 66), (3.0, 1.0, 63)], [(0.0, 2.0, 39), (2.0, 2.0, 46)]),
        ([(0.0, 1.0, 66), (1.0, 1.0, 68), (2.0, 1.0, 70), (3.0, 1.0, 73)], [(0.0, 2.0, 42), (2.0, 2.0, 49)]),
        ([(0.0, 1.0, 75), (1.0, 1.0, 73), (2.0, 1.0, 70), (3.0, 1.0, 68)], [(0.0, 2.0, 44), (2.0, 2.0, 51)]),
    ]
    res_aba = _build_score_from_bars(motif + contrasting_b + motif)
    assert detect_repeat_sections(res_aba)["folded"] is False

    # 5a. Tie crossing repeat boundary (bar 8 last note tied into bar 9)
    tied_bars = copy.deepcopy(motif + motif)
    rh_bar8 = list(tied_bars[7][0])
    # Extend last note of bar 8 across the barline into bar 9 (onset 3.0, dur 2.0 -> ends at 5.0 > 4.0)
    rh_bar8[-1] = (3.0, 2.0, rh_bar8[-1][2])
    tied_bars[7] = (rh_bar8, tied_bars[7][1])
    res_tie = _build_score_from_bars(tied_bars)
    assert detect_repeat_sections(res_tie)["folded"] is False

    # 5b. Mid-repeat key signature change
    res_key = _build_score_from_bars(
        motif + motif,
        metadata={"key_segments": [(0, 6, 0, "major"), (6, 16, 2, "major")]},
    )
    assert detect_repeat_sections(res_key)["folded"] is False

    # 5c. Mid-repeat time signature change
    res_ts = _build_score_from_bars(
        motif + motif,
        metadata={"metre_segments": [(0, 8, TimeSignature(4, 4)), (8, 16, TimeSignature(3, 4))]},
    )
    assert detect_repeat_sections(res_ts)["folded"] is False

    # 5d. Mid-repeat tempo segment change
    res_tempo = _build_score_from_bars(
        motif + motif,
        metadata={"tempo_segments": [(0, 8, 120.0), (8, 16, 84.0)]},
    )
    assert detect_repeat_sections(res_tempo)["folded"] is False


def test_pedal_clipping_across_repeat_and_volta_boundaries(tmp_path: Path) -> None:
    """Sustain pedals crossing pass1->pass2 or pass1->volta1->pass2 clip cleanly with balanced starts/stops."""
    motif = _motif_a_bars()
    # Pedal 1: starts in bar 7 (q=25.0) and ends inside dropped pass 2 bar 12 (q=46.0)
    # Pedal 2: entirely inside dropped pass 2 bar 14 (q=52.0..55.0) -> dropped cleanly
    # Pedal 3: starts in bar 2 (q=4.0) and ends in bar 3 (q=10.0) -> preserved cleanly
    pedals = [
        PedalLine(onset_beat=4.0, offset_beat=10.0, onset_quarter=4.0, offset_quarter=10.0),
        PedalLine(onset_beat=25.0, offset_beat=46.0, onset_quarter=25.0, offset_quarter=46.0),
        PedalLine(onset_beat=52.0, offset_beat=55.0, onset_quarter=52.0, offset_quarter=55.0),
    ]
    res = _build_score_from_bars(motif + motif, pedals=pedals, title="Pedal Clipping Repeat")
    xml_path = tmp_path / "pedal_clipped.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["barlines_dtd_valid"] is True
    assert val["pedal_starts"] == val["pedal_stops"]
    assert val["pedal_starts"] == 2  # Pedal 3 + clipped Pedal 1 (Pedal 2 in pass 2 dropped)


def test_clef_reset_at_repeat_start(tmp_path: Path) -> None:
    """If LH switches clef mid-repeat (treble -> bass), visual repeat start restates the entry clef."""
    # Intro 2 bars in high register for LH (treble), then 8-bar repeat where bars 1..4 are high LH (treble)
    # and bars 5..8 are low LH (bass). When repeating back to visual bar 3, LH must reset to treble!
    intro = [
        ([(0.0, 1.0, 76), (1.0, 1.0, 79), (2.0, 1.0, 81), (3.0, 1.0, 83)], [(0.0, 1.0, 67), (1.0, 1.0, 69), (2.0, 1.0, 71), (3.0, 1.0, 72)]),
        ([(0.0, 1.0, 74), (1.0, 1.0, 77), (2.0, 1.0, 79), (3.0, 1.0, 81)], [(0.0, 1.0, 65), (1.0, 1.0, 67), (2.0, 1.0, 69), (3.0, 1.0, 71)]),
    ]
    rep_body = []
    for k in range(4):
        rh = [(float(i), 1.0, 79 + ((k + i) % 5)) for i in range(4)]
        lh = [(float(i), 1.0, 67 + ((k + i) % 5)) for i in range(4)]  # high LH -> treble clef
        rep_body.append((rh, lh))
    for k in range(4):
        rh = [(float(i), 1.0, 72 + ((k + i) % 5)) for i in range(4)]
        lh = [(float(i), 1.0, 36 + ((k + i) % 5)) for i in range(4)]  # low LH -> bass clef
        rep_body.append((rh, lh))

    res = _build_score_from_bars(intro + rep_body + rep_body, title="Clef Reset Repeat")
    xml_path = tmp_path / "clef_reset.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["barlines_dtd_valid"] is True
    assert val["attributes_dtd_valid"] is True

    root = ET.parse(xml_path).getroot()
    measures = root.findall(".//measure")
    assert len(measures) == 10  # 2 intro + 8 repeated body
    # Measure 3 (index 2) is repeat start; since measure 10 ends in bass clef while measure 3 starts in treble,
    # measure 3 must explicitly emit <clef number="2"><sign>G</sign><line>2</line></clef>
    m3_clefs = measures[2].findall("./attributes/clef")
    lh_clef_signs = [c.findtext("sign") for c in m3_clefs if c.get("number") == "2"]
    assert lh_clef_signs == ["G"]


def test_barlines_dtd_validator_rejects_malformed_xml() -> None:
    """_validate_barlines_dtd_order catches position, ordering, style, and unbalanced ending bugs."""
    # 1. Left barline NOT first
    bad_left = ET.fromstring(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<attributes/><barline location='left'><bar-style>heavy-light</bar-style><repeat direction='forward'/></barline>"
        "</measure></part></score-partwise>"
    )
    assert _validate_barlines_dtd_order(bad_left) is False

    # 2. Right barline NOT last
    bad_right = ET.fromstring(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<barline location='right'><bar-style>light-heavy</bar-style><repeat direction='backward'/></barline><note/>"
        "</measure></part></score-partwise>"
    )
    assert _validate_barlines_dtd_order(bad_right) is False

    # 3. <repeat> before <ending> (violates barline.mod DTD)
    bad_order = ET.fromstring(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<barline location='left'><ending number='1' type='start'/></barline>"
        "<note/>"
        "<barline location='right'><bar-style>light-heavy</bar-style><repeat direction='backward'/><ending number='1' type='stop'/></barline>"
        "</measure></part></score-partwise>"
    )
    assert _validate_barlines_dtd_order(bad_order) is False

    # 4. Illegal <bar-style>
    bad_style = ET.fromstring(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<barline location='left'><bar-style>double-thick</bar-style></barline><note/>"
        "</measure></part></score-partwise>"
    )
    assert _validate_barlines_dtd_order(bad_style) is False

    # 5. Unbalanced <ending start> without stop/discontinue
    unbalanced = ET.fromstring(
        "<score-partwise><part id='P1'><measure number='1'>"
        "<barline location='left'><ending number='1' type='start'/></barline><note/>"
        "</measure></part></score-partwise>"
    )
    assert _validate_barlines_dtd_order(unbalanced) is False


def test_audio_sync_playthrough_timeline_and_restore_timestamps() -> None:
    """playthrough_timeline tracks rubato per pass and restore_score_timestamps shifts cleanly without mutation."""
    motif = _motif_a_bars()
    # Rubato: Pass 1 played at 120 BPM (16.0s), Pass 2 played slower at 96 BPM (20.0s)
    per_bar_bpm = [120.0] * 8 + [96.0] * 8
    res = _build_score_from_bars(motif + motif, per_bar_bpm=per_bar_bpm, title="Rubato Repeat")

    rm = detect_repeat_sections(res)
    assert rm["folded"] is True
    tl = rm["playthrough_timeline"]
    assert len(tl) == 2

    seg1, seg2 = tl[0], tl[1]
    assert seg1["pass_index"] == 1
    assert seg1["unfolded_measures"] == [1, 8]
    assert seg1["visual_measures"] == [1, 8]
    assert seg1["start_sec"] == pytest.approx(0.0, abs=1e-6)
    assert seg1["end_sec"] == pytest.approx(16.0, abs=1e-6)

    assert seg2["pass_index"] == 2
    assert seg2["unfolded_measures"] == [9, 16]
    assert seg2["visual_measures"] == [1, 8]
    assert seg2["start_sec"] == pytest.approx(16.0, abs=1e-6)
    assert seg2["end_sec"] == pytest.approx(36.0, abs=1e-6)

    # Attach repeat_map and test restore_score_timestamps(+2.75) without mutating caller's dict
    res.metadata["repeat_map"] = rm
    orig_rm_snapshot = copy.deepcopy(rm)
    restored = restore_score_timestamps(res, 2.75)

    # Caller's repeat_map must remain completely unmutated
    assert res.metadata["repeat_map"] == orig_rm_snapshot

    restored_tl = restored.metadata["repeat_map"]["playthrough_timeline"]
    assert restored_tl[0]["start_sec"] == pytest.approx(2.75, abs=1e-6)
    assert restored_tl[0]["end_sec"] == pytest.approx(18.75, abs=1e-6)
    assert restored_tl[1]["start_sec"] == pytest.approx(18.75, abs=1e-6)
    assert restored_tl[1]["end_sec"] == pytest.approx(38.75, abs=1e-6)
    assert restored.metadata["trim_offset_sec"] == pytest.approx(2.75)


def test_aabb_binary_form_and_pickup_measure_repeat(tmp_path: Path) -> None:
    """Back-to-back AABB repeats and pickup bar 0 + repeat at bar 1 fold and unfold cleanly."""
    import music21
    import partitura as pt

    motif_a = _motif_a_bars()
    motif_b = [
        (
            [(0.0, 1.0, 69 + (k % 3)), (1.0, 1.0, 72 + (k % 4)), (2.0, 1.0, 76), (3.0, 1.0, 74)],
            [(0.0, 2.0, 45), (2.0, 2.0, 52)],
        )
        for k in range(8)
    ]
    res_aabb = _build_score_from_bars(motif_a + motif_a + motif_b + motif_b, title="AABB Binary")
    u_path = tmp_path / "aabb_unfolded.musicxml"
    f_path = tmp_path / "aabb_folded.musicxml"
    export_musicxml(copy.deepcopy(res_aabb), u_path, repeat_config=RepeatConfig(min_bars=9999))
    export_musicxml(res_aabb, f_path)

    rm = res_aabb.metadata["repeat_map"]
    assert rm["folded"] is True
    assert len(rm["repeats"]) == 2
    assert rm["repeats"][0]["visual_body"] == [1, 8]
    assert rm["repeats"][1]["visual_body"] == [9, 16]
    assert len(rm["playthrough_timeline"]) == 4

    val = validate_musicxml(f_path)
    assert val["valid"] is True
    assert val["barlines_dtd_valid"] is True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m21_ref = music21.converter.parse(str(u_path))
        m21_exp = music21.converter.parse(str(f_path)).expandRepeats()
        assert _m21_note_sequence(m21_exp) == _m21_note_sequence(m21_ref)

        pt_ref = pt.score.merge_parts(pt.load_score(str(u_path)))
        pt_exp = pt.score.unfold_part_maximal(pt.score.merge_parts(pt.load_score(str(f_path))))
        assert _partitura_note_sequence(pt_exp) == _partitura_note_sequence(pt_ref)

    # Pickup measure 0 (1 beat anacrusis) followed by 8-bar repeat (bars 1..8 == 9..16)
    ts = TimeSignature(4, 4)
    total_beats = 1 + 16 * 4
    beats_sec = [i * 0.5 for i in range(total_beats)]
    db_indices = [1 + 4 * b for b in range(16)]
    grid_pu = BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in db_indices],
        downbeat_indices=db_indices,
        time_signature=ts,
        pickup_beats=1,
        tempo_bpm_median=120.0,
    )
    pu_notes: List[QuantizedNote] = [
        QuantizedNote(
            note_id="pu_0",
            pitch=67,
            onset_sec=0.0,
            offset_sec=0.5,
            velocity=80,
            onset_beat=0.0,
            duration_beat=1.0,
            onset_quarter=0.0,
            duration_quarter=1.0,
            measure=0,
            beat_in_measure=0.0,
            subdivision=4,
            staff=1,
            voice=1,
            step="G",
            alter=0,
            octave=4,
        )
    ]
    for b_idx, (rh, lh) in enumerate(motif_a + motif_a, start=1):
        for n in _make_bar_notes(b_idx, rh, lh, grid=grid_pu):
            # Shift onset_quarter/onset_beat by +1.0 for 1-beat pickup
            pu_notes.append(
                QuantizedNote(
                    note_id=n.note_id,
                    pitch=n.pitch,
                    onset_sec=grid_pu.beat_to_sec(n.onset_beat + 1.0),
                    offset_sec=grid_pu.beat_to_sec(n.onset_beat + 1.0 + n.duration_beat),
                    velocity=n.velocity,
                    onset_beat=n.onset_beat + 1.0,
                    duration_beat=n.duration_beat,
                    onset_quarter=n.onset_quarter + 1.0,
                    duration_quarter=n.duration_quarter,
                    measure=b_idx,
                    beat_in_measure=n.beat_in_measure,
                    subdivision=n.subdivision,
                    staff=n.staff,
                    voice=n.voice,
                    step=n.step,
                    alter=n.alter,
                    octave=n.octave,
                )
            )
    res_pu = ScoreResult(
        beat_grid=grid_pu,
        key_fifths=0,
        key_mode="major",
        notes=pu_notes,
        pedal_lines=[],
        title="Pickup Repeat",
        metadata={"pickup_quarters": 1.0},
    )
    pu_xml = tmp_path / "pickup_folded.musicxml"
    export_musicxml(res_pu, pu_xml)
    val_pu = validate_musicxml(pu_xml)
    assert val_pu["valid"] is True
    assert val_pu["barlines_dtd_valid"] is True
    pu_measures = ET.parse(pu_xml).findall(".//measure")
    assert [m.get("number") for m in pu_measures] == [str(i) for i in range(0, 9)]
    assert pu_measures[0].get("implicit") == "yes"
    assert pu_measures[1][0].tag == "barline"
    assert pu_measures[1][0].get("location") == "left"


def test_cli_parsers_have_no_detect_repeats_opt_in_flag() -> None:
    """Both score_midi.py and scorer.cli run repeat detection unconditionally without --detect-repeats."""
    import score_midi
    from scorer import cli as scorer_cli

    args_sm = score_midi.build_parser().parse_args(["dummy.mid"])
    assert not hasattr(args_sm, "detect_repeats")
    args_cli = scorer_cli.build_parser().parse_args([])
    assert not hasattr(args_cli, "detect_repeats")


def _musicxml_to_score_result(xml_path: Path) -> ScoreResult:
    """Reconstruct a faithful unfolded ScoreResult (including tied durations) from exported MusicXML."""
    root = ET.parse(xml_path).getroot()
    measures = root.findall(".//part/measure")

    divisions = 24
    cur_ts = TimeSignature(4, 4)
    cur_kf = 0
    cur_km = "major"
    cur_bpm = 120.0
    notes: List[QuantizedNote] = []
    # Active tied notes keyed by (staff, voice, pitch) -> index in `notes`
    active_ties: Dict[Tuple[int, int, int], int] = {}

    metre_segments: List[Tuple[int, int, TimeSignature]] = []
    key_segments: List[Tuple[int, int, int, str]] = []
    tempo_segments: List[Tuple[int, int, float]] = []
    bar_start_quarters: List[float] = []
    pickup_quarters = 0.0

    cur_piece_div = 0
    prev_ts: Optional[TimeSignature] = None
    prev_key: Optional[Tuple[int, str]] = None
    prev_bpm: Optional[float] = None
    ts_start_bar = 0
    key_start_bar = 0
    tempo_start_bar = 0

    full_bar_idx = 0
    for m_el in measures:
        m_num = int(m_el.get("number", "1"))
        attrs = m_el.find("attributes")
        if attrs is not None:
            div_t = attrs.findtext("divisions")
            if div_t:
                divisions = int(div_t)
            key_el = attrs.find("key")
            if key_el is not None:
                kf_t = key_el.findtext("fifths")
                km_t = key_el.findtext("mode")
                if kf_t is not None:
                    cur_kf = int(kf_t)
                if km_t:
                    cur_km = km_t.strip()
            time_el = attrs.find("time")
            if time_el is not None:
                bt = time_el.findtext("beats")
                btype = time_el.findtext("beat-type")
                if bt and btype:
                    cur_ts = TimeSignature(int(bt), int(btype))

        for d_el in m_el.findall("direction"):
            snd = d_el.find("sound")
            if snd is not None and snd.get("tempo"):
                cur_bpm = float(snd.get("tempo"))

        if m_num >= 1:
            if prev_ts is not None and (cur_ts.numerator, cur_ts.denominator) != (prev_ts.numerator, prev_ts.denominator):
                metre_segments.append((ts_start_bar, full_bar_idx, prev_ts))
                ts_start_bar = full_bar_idx
            prev_ts = cur_ts
            if prev_key is not None and (cur_kf, cur_km) != prev_key:
                key_segments.append((key_start_bar, full_bar_idx, prev_key[0], prev_key[1]))
                key_start_bar = full_bar_idx
            prev_key = (cur_kf, cur_km)
            if prev_bpm is not None and abs(cur_bpm - prev_bpm) > 1e-3:
                tempo_segments.append((tempo_start_bar, full_bar_idx, prev_bpm))
                tempo_start_bar = full_bar_idx
            prev_bpm = cur_bpm
            bar_start_quarters.append(cur_piece_div / float(divisions))

        cursor = 0
        last_onset = 0
        max_cursor = 0
        for child in m_el:
            if child.tag == "backup":
                cursor -= int(child.findtext("duration") or "0")
            elif child.tag == "forward":
                cursor += int(child.findtext("duration") or "0")
                max_cursor = max(max_cursor, cursor)
            elif child.tag == "note":
                is_grace = child.find("grace") is not None
                is_chord = child.find("chord") is not None
                is_rest = child.find("rest") is not None
                dur = 0 if is_grace else int(child.findtext("duration") or "0")
                on_rel = last_onset if is_chord else cursor
                if not is_chord:
                    last_onset = cursor
                    cursor += dur
                    max_cursor = max(max_cursor, cursor)
                if is_rest or is_grace:
                    continue
                pitch_el = child.find("pitch")
                if pitch_el is None:
                    continue
                step = pitch_el.findtext("step") or "C"
                alter = int(pitch_el.findtext("alter") or "0")
                octave = int(pitch_el.findtext("octave") or "4")
                step_pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step]
                midi = 12 * (octave + 1) + step_pc + alter
                staff = int(child.findtext("staff") or "1")
                voice = int(child.findtext("voice") or "1")
                dur_q = max(1, dur) / float(divisions)
                tie_types = {t.get("type") for t in child.findall("tie")}
                tkey = (staff, voice, midi)

                if "stop" in tie_types:
                    idx_open = active_ties.get(tkey)
                    if idx_open is not None:
                        prev_n = notes[idx_open]
                        prev_n.duration_quarter += dur_q
                        prev_n.duration_beat += dur_q
                        prev_n.offset_sec = (prev_n.onset_quarter + prev_n.duration_quarter) * 0.5
                    if "start" not in tie_types:
                        active_ties.pop(tkey, None)
                    continue

                on_q = (cur_piece_div + on_rel) / float(divisions)
                notes.append(
                    QuantizedNote(
                        note_id=f"n_{len(notes)}",
                        pitch=midi,
                        onset_sec=on_q * 0.5,
                        offset_sec=(on_q + dur_q) * 0.5,
                        velocity=80,
                        onset_beat=on_q,
                        duration_beat=dur_q,
                        onset_quarter=on_q,
                        duration_quarter=dur_q,
                        measure=m_num,
                        beat_in_measure=on_rel / float(divisions),
                        subdivision=4,
                        staff=staff,
                        voice=voice,
                        step=step,
                        alter=alter,
                        octave=octave,
                    )
                )
                if "start" in tie_types:
                    active_ties[tkey] = len(notes) - 1

        if m_num == 0:
            pickup_quarters = max_cursor / float(divisions)
        else:
            full_bar_idx += 1
        cur_piece_div += max_cursor

    if prev_ts is not None:
        metre_segments.append((ts_start_bar, full_bar_idx, prev_ts))
    if prev_key is not None:
        key_segments.append((key_start_bar, full_bar_idx, prev_key[0], prev_key[1]))
    if prev_bpm is not None:
        tempo_segments.append((tempo_start_bar, full_bar_idx, prev_bpm))

    grid = _make_uniform_grid(max(1, full_bar_idx), ts=metre_segments[0][2] if metre_segments else TimeSignature(4, 4))
    meta: Dict[str, object] = {
        "metre_segments": metre_segments,
        "key_segments": key_segments,
        "tempo_segments": tempo_segments,
        "bar_start_quarters": bar_start_quarters,
    }
    if pickup_quarters > 0.0:
        meta["pickup_quarters"] = pickup_quarters
    return ScoreResult(
        beat_grid=grid,
        key_fifths=key_segments[0][2] if key_segments else 0,
        key_mode=key_segments[0][3] if key_segments else "major",
        notes=notes,
        pedal_lines=[],
        title=xml_path.stem,
        metadata=meta,
    )


def test_real_piano_examples_zero_false_positives_and_valid_repeats(tmp_path: Path) -> None:
    """Real piano recordings have 0 false positives and any real repeat unfolds losslessly."""
    import music21
    import partitura as pt

    examples_dir = Path(__file__).resolve().parents[1] / "results" / "m2" / "piano_examples_latest"
    no_repeat_files = [
        "Chopin_-_Nocturne_in_E_Flat_Major__Op__9_No__2__m2.musicxml",
        "Debussy_-_Clair_de_Lune_m2.musicxml",
        "Wannabe_Clair_de_Lune_m2.musicxml",
        "liszt_la_campanella_m2.musicxml",
        "John_Williams_-_Hedwig_s_Theme_m2.musicxml",
        "C_major_scale_m2.musicxml",
    ]
    found_no_rep = [examples_dir / f for f in no_repeat_files if (examples_dir / f).is_file()]
    if not found_no_rep:
        pytest.skip("Real piano example MusicXML files not present in workspace")

    for xml_path in found_no_rep:
        res = _musicxml_to_score_result(xml_path)
        t0 = time.perf_counter()
        rm = detect_repeat_sections(res)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert rm["folded"] is False, f"False positive repeat detected in {xml_path.name}: {rm['repeats']}"
        assert len(rm["repeats"]) == 0
        assert elapsed_ms < 50.0

        # Verify unfolded baseline and default export produce bit-for-bit identical XML
        p_off = tmp_path / f"{xml_path.stem}_off.musicxml"
        p_on = tmp_path / f"{xml_path.stem}_on.musicxml"
        export_musicxml(copy.deepcopy(res), p_off, repeat_config=RepeatConfig(min_bars=9999))
        export_musicxml(res, p_on)
        assert p_off.read_bytes() == p_on.read_bytes()

    # RUSH E: any detected repeat must be a genuine 100% verbatim repeat that validates
    # and unfolds losslessly via partitura + music21.
    rush_e_path = examples_dir / "RUSH_E_m2.musicxml"
    if rush_e_path.is_file():
        res_re = _musicxml_to_score_result(rush_e_path)
        p_unf = tmp_path / "rush_e_unf.musicxml"
        export_musicxml(copy.deepcopy(res_re), p_unf, repeat_config=RepeatConfig(min_bars=9999))
        assert len(ET.parse(p_unf).findall(".//barline")) == 0

        rm_re = detect_repeat_sections(res_re)
        for rep in rm_re["repeats"]:
            # Any detected repeat in RUSH E must be an exact verbatim match (not a false positive)
            assert rep["similarity"]["pitch_f1"] >= 0.99
            assert rep["similarity"]["pitch_onset_f1"] >= 0.99
            assert rep["similarity"]["min_bar_f1"] >= 0.99

        if rm_re["folded"]:
            p_on = tmp_path / "rush_e_on.musicxml"
            export_musicxml(res_re, p_on)
            val = validate_musicxml(p_on)
            assert val["valid"] is True
            assert val["barlines_dtd_valid"] is True
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pt_u = pt.score.merge_parts(pt.load_score(str(p_unf)))
                pt_f = pt.score.unfold_part_maximal(pt.score.merge_parts(pt.load_score(str(p_on))))
                assert len(pt_f.note_array()) == len(pt_u.note_array())
                m_u = music21.converter.parse(str(p_unf))
                m_f = music21.converter.parse(str(p_on)).expandRepeats()
                assert len(_m21_note_sequence(m_f)) == len(_m21_note_sequence(m_u))


def test_repeat_map_schema_v1_visual_times_short_bar_and_volta_j0_gate(tmp_path: Path) -> None:
    """Verify repeat_map schema_version=1, visual_measure_times + silence restore, nominal-TS is_full_bar, and v=2 j=0 distinctness."""
    motif = _motif_a_bars()

    # 1. Plain repeat schema_version, visual_measure_times, and non-mutating timestamp shift
    res_plain = _build_score_from_bars(motif + motif, title="Visual Times Plain")
    rm_plain = detect_repeat_sections(res_plain)
    assert rm_plain["schema_version"] == REPEAT_MAP_SCHEMA_VERSION == 1
    assert json.loads(json.dumps(rm_plain)) == rm_plain
    vmt = rm_plain["visual_measure_times"]
    assert [row["visual_measure"] for row in vmt] == list(range(1, 9))
    assert vmt[0]["unfolded_measures"] == [1, 9]
    assert vmt[0]["passes"] == [
        {"pass_index": 1, "unfolded_measure": 1, "start_sec": pytest.approx(0.0), "end_sec": pytest.approx(2.0)},
        {"pass_index": 2, "unfolded_measure": 9, "start_sec": pytest.approx(16.0), "end_sec": pytest.approx(18.0)},
    ]

    res_plain.metadata["repeat_map"] = rm_plain
    snap = copy.deepcopy(rm_plain)
    restored = restore_score_timestamps(res_plain, 3.5)
    assert res_plain.metadata["repeat_map"] == snap
    rest_vmt = restored.metadata["repeat_map"]["visual_measure_times"]
    assert rest_vmt[0]["passes"][0]["start_sec"] == pytest.approx(3.5)
    assert rest_vmt[0]["passes"][0]["end_sec"] == pytest.approx(5.5)
    assert rest_vmt[0]["passes"][1]["start_sec"] == pytest.approx(19.5)
    assert rest_vmt[0]["passes"][1]["end_sec"] == pytest.approx(21.5)

    # 2. Unfolded result also includes schema_version=1 and 1-to-1 visual_measure_times
    res_unf = _build_score_from_bars(motif[:4], title="Unfolded")
    rm_unf = detect_repeat_sections(res_unf)
    assert rm_unf["schema_version"] == 1
    assert rm_unf["folded"] is False
    assert [r["visual_measure"] for r in rm_unf["visual_measure_times"]] == [1, 2, 3, 4]
    assert all(len(r["passes"]) == 1 for r in rm_unf["visual_measure_times"])

    # 3. Bogus v=2 volta inflation blocked when bar j=0 matches while j=1 differs:
    # Build 4 body bars + 2 ending bars where j=0 (bars 5 and 11) match closely and j=1 (bars 6 and 12) differ.
    # Wait: if bars 1..5 == bars 7..11, it can fold L=5, v=1 cleanly, NEVER L=4, v=2 absorbing bar 5/11!
    shared_j0 = ([(0.0, 1.0, 69), (1.0, 1.0, 72), (2.0, 1.0, 76), (3.0, 1.0, 79)], [(0.0, 2.0, 45), (2.0, 2.0, 52)])
    diff_v1_j1 = ([(0.0, 1.0, 67), (1.0, 1.0, 71), (2.0, 1.0, 74), (3.0, 1.0, 77)], [(0.0, 4.0, 43)])
    diff_v2_j1 = ([(0.0, 1.0, 72), (1.0, 1.0, 76), (2.0, 1.0, 79), (3.0, 1.0, 84)], [(0.0, 4.0, 36)])
    res_j0_match = _build_score_from_bars(motif[:4] + [shared_j0, diff_v1_j1] + motif[:4] + [shared_j0, diff_v2_j1])
    rm_j0 = detect_repeat_sections(res_j0_match)
    if rm_j0["folded"]:
        rep0 = rm_j0["repeats"][0]
        assert rep0["unfolded_pass1"] == [1, 5]
        assert rep0["volta1_unfolded"] == [6, 6]
        assert rep0["volta2_unfolded"] == [12, 12]

    # When L=4 would require a 2-bar volta whose j=0 shares identical pitch content with slightly shifted onset
    # and distinct j=1, volta_j0 gate blocks both v=1 and bogus v=2 absorption.
    v1_j0_same_pitch = ([(0.0, 1.0, 65), (1.0, 1.0, 69), (2.0, 1.0, 72), (3.0, 1.0, 77)], [(0.0, 4.0, 41)])
    v2_j0_same_pitch = ([(0.5, 0.5, 65), (1.5, 0.5, 69), (2.5, 0.5, 72), (3.5, 0.5, 77)], [(0.5, 3.5, 41)])
    res_j0_block = _build_score_from_bars(
        motif[:4] + [v1_j0_same_pitch, diff_v1_j1] + motif[:4] + [v2_j0_same_pitch, diff_v2_j1]
    )
    rm_j0_block = detect_repeat_sections(res_j0_block)
    assert rm_j0_block["folded"] is False

    # 4. Shortened irregular transition bar inside nominal 4/4 segment (bar_start_quarters resynced to 3/4)
    # must NOT count as a full bar or allow a repeat spanning through it.
    bars_4 = motif[:4]
    res_nom = _build_score_from_bars(bars_4 + bars_4, title="Nominal TS Short Bar")
    # Shorten bar 4 (4th bar, unfolded measure 4) and bar 8 to 3.0q while nominal segment says 4/4 -> 3/4 resync
    bar_starts = [0.0, 4.0, 8.0, 12.0, 15.0, 19.0, 23.0, 27.0, 30.0]
    res_nom.metadata["bar_start_quarters"] = bar_starts
    res_nom.metadata["metre_segments"] = [(0, 8, TimeSignature(4, 4))]
    rm_short = detect_repeat_sections(res_nom)
    assert rm_short["folded"] is False

    # 5. Custom repeat_config export must NOT pollute subsequent default exports via metadata["repeat_map"]
    res_cust = _build_score_from_bars(bars_4[:2] + bars_4[:2], title="Custom Config Isolation")
    p_custom = tmp_path / "custom_fold.musicxml"
    p_default = tmp_path / "default_unfolded.musicxml"
    export_musicxml(res_cust, p_custom, repeat_config=RepeatConfig(min_bars=2, min_total_notes_per_pass=8))
    assert len(ET.parse(p_custom).findall(".//measure")) == 2
    assert "repeat_map" not in res_cust.metadata
    export_musicxml(res_cust, p_default)
    assert len(ET.parse(p_default).findall(".//measure")) == 4

"""Comprehensive unit and MusicXML round-trip tests for phrase dynamics, hairpins, and 8va/8vb brackets."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import music21
import partitura as pt
import pytest

from scorer.dynamics import DynamicEvent, WedgeEvent, estimate_dynamics_and_wedges
from scorer.musicxml import (
    _build_measure_layout,
    _validate_directions_dtd_order,
    build_musicxml_tree,
    export_musicxml,
    validate_musicxml,
)
from scorer.ottava import OttavaSpan, estimate_ottava_spans
from scorer.repeats import RepeatConfig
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


def _simple_grid(
    num_bars: int,
    *,
    bpm: float = 120.0,
    ts: TimeSignature = TimeSignature(4, 4),
    pickup_beats: int = 0,
) -> BeatGrid:
    ibi = 60.0 / bpm
    bpb = ts.beats_per_bar
    beats_sec: List[float] = []
    downbeats: List[int] = []
    t = 0.0
    for _ in range(pickup_beats):
        beats_sec.append(t)
        t += ibi
    for _ in range(num_bars):
        downbeats.append(len(beats_sec))
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    beats_sec.append(t)
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in downbeats],
        downbeat_indices=downbeats,
        time_signature=ts,
        pickup_beats=pickup_beats,
        tempo_bpm_median=bpm,
    )


def _qn(
    nid: str,
    pitch: int,
    on_q: float,
    dur_q: float,
    *,
    velocity: int = 76,
    measure: int = 1,
    bib: float = 0.0,
    staff: int = 1,
    voice: int = 1,
    is_grace: bool = False,
    step: Optional[str] = None,
    alter: Optional[int] = None,
    octave: Optional[int] = None,
) -> QuantizedNote:
    def_s, def_a = _PC_TO_SPELLING[int(pitch) % 12]
    def_o = (int(pitch) // 12) - 1
    return QuantizedNote(
        note_id=nid,
        pitch=int(pitch),
        onset_sec=on_q * 0.5,
        offset_sec=(on_q + dur_q) * 0.5,
        velocity=int(velocity),
        onset_beat=on_q,
        duration_beat=dur_q,
        onset_quarter=on_q,
        duration_quarter=dur_q,
        measure=measure,
        beat_in_measure=bib,
        subdivision=4,
        staff=staff,
        voice=voice,
        step=def_s if step is None else step,
        alter=def_a if alter is None else alter,
        octave=def_o if octave is None else octave,
        is_grace=is_grace,
    )


def _bar_notes(
    bar_idx_0: int,
    rh_spec: Sequence[Tuple[float, float, int, int]],
    lh_spec: Sequence[Tuple[float, float, int, int]],
    *,
    qpb: float = 4.0,
    rh_voice: int = 1,
    lh_voice: int = 1,
) -> List[QuantizedNote]:
    out: List[QuantizedNote] = []
    m = bar_idx_0 + 1
    q0 = float(bar_idx_0) * qpb
    for k, (bib, dur, pitch, vel) in enumerate(rh_spec):
        out.append(_qn(f"rh_{m}_{k}", pitch, q0 + bib, dur, velocity=vel, measure=m, bib=bib, staff=1, voice=rh_voice))
    for k, (bib, dur, pitch, vel) in enumerate(lh_spec):
        out.append(_qn(f"lh_{m}_{k}", pitch, q0 + bib, dur, velocity=vel, measure=m, bib=bib, staff=2, voice=lh_voice))
    return out


def test_dynamics_quiet_vs_loud_melody_weighting_and_opt_out(tmp_path: Path) -> None:
    """Quiet pieces sit around pp-mf without ff stretch; loud pieces reach f/ff; melody dominates accompaniment."""
    # 1. Clair-de-Lune-like quiet piece (24 bars: pp -> p -> mp -> mf -> p)
    quiet_notes: List[QuantizedNote] = []
    quiet_bar_vels = (
        [32] * 4
        + [44] * 4
        + [56] * 4
        + [70] * 4
        + [54] * 4
        + [38] * 4
    )
    for b, mv in enumerate(quiet_bar_vels):
        rh = [(float(i), 1.0, 72 + (i % 4), mv) for i in range(4)]
        lh = [(0.5 * i, 0.5, 48 + (i % 4), max(24, mv - 12)) for i in range(8)]
        quiet_notes.extend(_bar_notes(b, rh, lh))
    res_q = ScoreResult(_simple_grid(len(quiet_bar_vels)), 0, "major", quiet_notes, [], title="Quiet Piece")
    lay_q = _build_measure_layout(res_q)
    dyns_q, wedges_q = estimate_dynamics_and_wedges(res_q.notes, lay_q)
    assert len(dyns_q) >= 2
    assert all(d.marking in ("pp", "p", "mp", "mf") for d in dyns_q)
    assert "ff" not in {d.marking for d in dyns_q}
    assert len(wedges_q) == 0 or all(w.kind in ("crescendo", "diminuendo") for w in wedges_q)

    # 2. Loud La Campanella-like piece (24 bars spanning p -> mf -> f -> ff)
    loud_notes: List[QuantizedNote] = []
    loud_bar_vels = [46] * 6 + [74] * 6 + [86] * 6 + [102] * 6
    for b, mv in enumerate(loud_bar_vels):
        rh = [(float(i), 1.0, 76 + (i % 4), mv) for i in range(4)]
        lh = [(float(i), 1.0, 48 + (i % 4), max(40, mv - 8)) for i in range(4)]
        loud_notes.extend(_bar_notes(b, rh, lh))
    res_l = ScoreResult(_simple_grid(len(loud_bar_vels)), 0, "major", loud_notes, [], title="Loud Piece")
    dyns_l, _ = estimate_dynamics_and_wedges(res_l.notes, _build_measure_layout(res_l))
    marks_l = [d.marking for d in dyns_l]
    assert "p" in marks_l and "ff" in marks_l and any(m in ("mf", "f") for m in marks_l)

    # 3. Melody weighting: 1 loud RH melody note per beat (vel=82) + 8 soft LH 16th-notes per bar (vel=34) -> mf/f, NOT pp/p
    mel_notes: List[QuantizedNote] = []
    for b in range(6):
        rh = [(float(i), 1.0, 76 + i, 82) for i in range(4)]
        lh = [(0.25 * i, 0.25, 48 + (i % 4), 34) for i in range(16)]
        mel_notes.extend(_bar_notes(b, rh, lh))
    res_mel = ScoreResult(_simple_grid(6), 0, "major", mel_notes, [])
    dyns_mel, _ = estimate_dynamics_and_wedges(res_mel.notes, _build_measure_layout(res_mel))
    assert dyns_mel[0].marking in ("mf", "f")

    # 4. Exported MusicXML emits <dynamics> with placement="below" and staff="1"
    xml_on = tmp_path / "dyn_on.musicxml"
    export_musicxml(res_l, xml_on)
    assert validate_musicxml(xml_on)["valid"] is True
    root_on = ET.parse(str(xml_on)).getroot()
    assert len(root_on.findall(".//direction/direction-type/dynamics")) >= 3
    # Verify exact grand-staff placement="below" & staff=1 on emitted dynamics
    for d_el in root_on.findall(".//direction"):
        if d_el.find("direction-type/dynamics") is not None:
            assert d_el.get("placement") == "below"
            assert d_el.findtext("staff") == "1"


def test_dynamics_dwell_anti_chatter_subito_and_wedges(tmp_path: Path) -> None:
    """Viterbi dwell resists 1-bar spikes & chatter, allows subito jumps, and closes all wedges cleanly."""
    # 1. Single-bar velocity spike inside steady p passage must NOT chatter p -> ff -> p
    spike_vels = [44, 43, 45, 44, 98, 44, 45, 43, 44]
    spike_notes: List[QuantizedNote] = []
    for b, v in enumerate(spike_vels):
        spike_notes.extend(_bar_notes(b, [(float(i), 1.0, 67, v) for i in range(4)], [(0.0, 4.0, 48, v)]))
    res_spike = ScoreResult(_simple_grid(len(spike_vels)), 0, "major", spike_notes, [])
    dyns_spike, _ = estimate_dynamics_and_wedges(res_spike.notes, _build_measure_layout(res_spike))
    assert [d.marking for d in dyns_spike] == ["p"]

    # 2. 1-bar p opening -> subito f (4 bars) -> zero fake crescendo wedge, crisp p then f!
    sub_vels = [42, 86, 87, 86, 88]
    sub_notes: List[QuantizedNote] = []
    for b, v in enumerate(sub_vels):
        sub_notes.extend(_bar_notes(b, [(float(i), 1.0, 72, v) for i in range(4)], [(0.0, 4.0, 48, v)]))
    res_sub = ScoreResult(_simple_grid(len(sub_vels)), 0, "major", sub_notes, [])
    dyns_sub, wedges_sub = estimate_dynamics_and_wedges(res_sub.notes, _build_measure_layout(res_sub))
    assert len(dyns_sub) == 2
    assert dyns_sub[0].marking == "p" and dyns_sub[1].marking in ("f", "ff")
    assert wedges_sub == []

    # 3. Smooth crescendo into f, then smooth diminuendo into p (paired & non-overlapping)
    # Bars 0..3: steady p (42); Bars 4..6: gradual rise per beat 44..84; Bars 7..10: f (88);
    # Bars 11..13: gradual fall 84..46; Bars 14..17: steady p (42).
    grad_notes: List[QuantizedNote] = []
    for b in range(18):
        if b < 4 or b >= 14:
            beat_vs = [42, 42, 42, 42]
        elif 4 <= b <= 6:
            step0 = (b - 4) * 4
            beat_vs = [46 + 3 * (step0 + i) for i in range(4)]
        elif 7 <= b <= 10:
            beat_vs = [88, 88, 88, 88]
        else:
            step0 = (b - 11) * 4
            beat_vs = [84 - 3 * (step0 + i) for i in range(4)]
        rh = [(float(i), 1.0, 72 + i, beat_vs[i]) for i in range(4)]
        lh = [(float(i), 1.0, 48, beat_vs[i]) for i in range(4)]
        grad_notes.extend(_bar_notes(b, rh, lh))

    res_grad = ScoreResult(_simple_grid(18), 0, "major", grad_notes, [], title="Hairpins")
    xml_grad = tmp_path / "hairpins.musicxml"
    export_musicxml(res_grad, xml_grad)
    val = validate_musicxml(xml_grad)
    assert val["valid"] is True
    assert val["directions_dtd_valid"] is True
    assert val["wedge_starts"] == val["wedge_stops"] >= 2

    root = ET.parse(str(xml_grad)).getroot()
    w_types = [w.get("type") for w in root.findall(".//direction/direction-type/wedge")]
    assert "crescendo" in w_types and "diminuendo" in w_types
    # Strict alternating start/stop
    for idx_w in range(0, len(w_types), 2):
        assert w_types[idx_w] in ("crescendo", "diminuendo")
        assert w_types[idx_w + 1] == "stop"

    # 4. 120-bar expressive piece stays crisp (~4..18 markings, not 80!)
    notes_120: List[QuantizedNote] = []
    for b in range(120):
        phase = (b // 15) % 4
        base_v = (42, 66, 90, 56)[phase]
        v_jit = base_v + ((b % 3) - 1) * 3
        notes_120.extend(_bar_notes(b, [(float(i), 1.0, 72, v_jit) for i in range(4)], [(0.0, 4.0, 48, v_jit - 6)]))
    res_120 = ScoreResult(_simple_grid(120), 0, "major", notes_120, [])
    dyns_120, wedges_120 = estimate_dynamics_and_wedges(res_120.notes, _build_measure_layout(res_120))
    assert 4 <= len(dyns_120) <= 18
    for i in range(1, len(wedges_120)):
        assert (wedges_120[i - 1].end_measure, wedges_120[i - 1].end_div) <= (
            wedges_120[i].start_measure,
            wedges_120[i].start_div,
        )


def test_ottava_8va_8vb_sounding_pitch_roundtrip_and_guards(tmp_path: Path) -> None:
    """8va on G2, 8vb on F4, exact sounding pitch round-trip in XML/partitura/music21, anti-flicker, clef-change stop, opt-out."""
    # 1. Sustained 8va (bars 1..2: D#7=99, E7=100, C#7=97, A6=93, >=4 notes & >=1.5 beats, including D#7 grace note!)
    #    followed by normal bar 3 (C5..G5), and sustained 8vb on LH in bars 3..4 (C1=24, D1=26, E1=28, G1=31)
    #    plus isolated single high C7 in bar 5 (must NOT flicker 8va!)
    notes: List[QuantizedNote] = []
    # Bar 0 (measure 1) & Bar 1 (measure 2): high RH >= D#7, normal LH C4 (with grace note inside 8va)
    notes.append(_qn("gr_ds7", 99, 1.0, 0.05, measure=1, bib=1.0, staff=1, voice=1, is_grace=True, step="D", alter=1, octave=7))
    rh_hi = [
        (0.0, 1.0, 100, "E", 0, 7),
        (1.0, 1.0, 99, "D", 1, 7),
        (2.0, 1.0, 97, "C", 1, 7),
        (3.0, 1.0, 93, "A", 0, 6),
        (4.0, 2.0, 96, "C", 0, 7),
        (6.0, 2.0, 91, "G", 0, 6),
    ]
    for k, (oq, dq, p, st, al, oc) in enumerate(rh_hi):
        m = 1 if oq < 4.0 else 2
        notes.append(_qn(f"hi_{k}", p, oq, dq, measure=m, bib=oq % 4.0, staff=1, voice=1, step=st, alter=al, octave=oc))
    for b in range(2):
        notes.extend(_bar_notes(b, [], [(0.0, 4.0, 48, 72)]))

    # Bars 2..3 (measures 3..4): normal RH C5..G5, low LH 8vb (C1=24, D1=26, E1=28, G1=31, C2=36)
    lh_lo = [
        (8.0, 1.0, 24),
        (9.0, 1.0, 26),
        (10.0, 1.0, 28),
        (11.0, 1.0, 31),
        (12.0, 2.0, 24),
        (14.0, 2.0, 36),
    ]
    for b in (2, 3):
        notes.extend(_bar_notes(b, [(float(i), 1.0, 72 + i, 76) for i in range(4)], []))
    for k, (oq, dq, p) in enumerate(lh_lo):
        m = 3 if oq < 12.0 else 4
        notes.append(_qn(f"lo_{k}", p, oq, dq, measure=m, bib=oq % 4.0, staff=2, voice=1))

    # Bar 4 (measure 5): single isolated high C7 (96) surrounded by C5 -> must NOT flicker 8va!
    # Plus bar 5 (measure 6): high grace notes + normal C5 -> must NOT trigger 8va!
    notes.extend(_bar_notes(4, [(0.0, 1.0, 72, 76), (1.0, 1.0, 96, 76), (2.0, 2.0, 72, 76)], [(0.0, 4.0, 48, 70)]))
    notes.append(_qn("gr_only_0", 99, 20.0, 0.05, measure=6, bib=0.0, staff=1, voice=1, is_grace=True))
    notes.append(_qn("gr_only_1", 100, 20.0, 0.05, measure=6, bib=0.0, staff=1, voice=1, is_grace=True))
    notes.extend(_bar_notes(5, [(0.0, 4.0, 72, 76)], [(0.0, 4.0, 48, 70)]))

    res = ScoreResult(_simple_grid(6), 0, "major", notes, [], title="Ottava Roundtrip")
    xml_path = tmp_path / "ottava_rt.musicxml"
    export_musicxml(res, xml_path)

    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["directions_dtd_valid"] is True
    assert val["octave_shift_starts"] == val["octave_shift_stops"] == 2

    root = ET.parse(str(xml_path)).getroot()
    shifts = root.findall(".//direction/direction-type/octave-shift")
    assert [(s.get("type"), s.get("size")) for s in shifts] == [
        ("down", "8"),
        ("stop", "8"),
        ("up", "8"),
        ("stop", "8"),
    ]
    # Verify placement="above" for 8va (staff 1) and placement="below" for 8vb (staff 2)
    shift_dirs = [d for d in root.findall(".//direction") if d.find("direction-type/octave-shift") is not None]
    assert [(d.get("placement"), d.findtext("staff")) for d in shift_dirs] == [
        ("above", "1"),
        ("above", "1"),
        ("below", "2"),
        ("below", "2"),
    ]

    # CRITICAL: Sounding <pitch><octave> MUST remain untouched (D#7 -> step=D, alter=1, octave=7!)
    ds7_els = [
        n for n in root.findall(".//measure[@number='1']/note")
        if n.findtext("pitch/step") == "D" and n.findtext("pitch/alter") == "1"
    ]
    assert len(ds7_els) == 2  # grace note + main note
    assert all(el.findtext("pitch/octave") == "7" for el in ds7_els)
    e7_el = [
        n for n in root.findall(".//measure[@number='1']/note")
        if n.findtext("pitch/step") == "E" and n.findtext("pitch/octave") == "7"
    ]
    assert len(e7_el) == 1

    # Verify partitura & music21 round-trip exact sounding MIDI pitches
    expected_pitches = sorted(n.pitch for n in notes)
    pt_na = pt.score.merge_parts(pt.load_score(str(xml_path))).note_array()
    assert sorted(int(p) for p in pt_na["pitch"]) == expected_pitches

    m21_score = music21.converter.parse(str(xml_path))
    m21_pitches = sorted(
        int(p.midi)
        for obj in m21_score.recurse().notes
        for p in (obj.pitches if hasattr(obj, "pitches") else (obj.pitch,))
    )
    assert m21_pitches == expected_pitches
    m21_otts = list(m21_score.recurse().getElementsByClass(music21.spanner.Ottava))
    assert sorted(sp.type for sp in m21_otts) == ["8va", "8vb"]

    # 2. Wrong clef: staff=1 in bass clef or staff=2 in treble clef NEVER triggers mismatched 8va/8vb
    wrong_clef_notes = (
        _bar_notes(0, [(float(i), 1.0, 96, 80) for i in range(4)], [(float(i), 1.0, 24, 80) for i in range(4)])
        + _bar_notes(1, [(float(i), 1.0, 96, 80) for i in range(4)], [(float(i), 1.0, 24, 80) for i in range(4)])
    )
    lay_wc = _build_measure_layout(ScoreResult(_simple_grid(2), 0, "major", wrong_clef_notes, []))
    assert estimate_ottava_spans(wrong_clef_notes, {1: [(0, 2, "bass")], 2: [(0, 2, "treble")]}, lay_wc) == []

    # 3. Clef change boundary + end-of-piece boundary: open 8va closes cleanly BEFORE clef change in bar 3!
    cc_notes: List[QuantizedNote] = []
    for b in (0, 1):
        cc_notes.extend(_bar_notes(b, [(float(i), 1.0, 96 + (i % 3), 80) for i in range(4)], [(0.0, 4.0, 48, 70)]))
    for b in (2, 3):
        cc_notes.extend(_bar_notes(b, [(float(i), 1.0, 48 + i, 80) for i in range(4)], [(0.0, 4.0, 36, 70)]))
    res_cc = ScoreResult(
        _simple_grid(4),
        0,
        "major",
        cc_notes,
        [],
        metadata={"clef_segments": {1: [(0, 2, "treble"), (2, 4, "bass")], 2: [(0, 4, "bass")]}},
    )
    xml_cc = tmp_path / "ottava_clef_stop.musicxml"
    export_musicxml(res_cc, xml_cc)
    assert validate_musicxml(xml_cc)["valid"] is True
    root_cc = ET.parse(str(xml_cc)).getroot()
    m2_shifts = [s.get("type") for s in root_cc.findall("./part/measure[@number='2']//octave-shift")]
    assert m2_shifts == ["stop"]
    assert root_cc.find("./part/measure[@number='3']/attributes/clef[@number='1']/sign").text == "F"

    # 4. End-of-piece closing: 8va extending to the last note closes cleanly at end of last bar
    eop_notes: List[QuantizedNote] = []
    for b in range(2):
        eop_notes.extend(_bar_notes(b, [(float(i), 1.0, 96 + i, 80) for i in range(4)], [(0.0, 4.0, 48, 70)]))
    res_eop = ScoreResult(_simple_grid(2), 0, "major", eop_notes, [])
    xml_eop = tmp_path / "ottava_eop.musicxml"
    export_musicxml(res_eop, xml_eop)
    val_eop = validate_musicxml(xml_eop)
    assert val_eop["valid"] is True
    assert val_eop["octave_shift_starts"] == val_eop["octave_shift_stops"] == 1

    # 5. Low-note guard: C4(60) mixed into high treble prevents awkward 8va; G3(55) blocks 8vb
    guard_notes = _bar_notes(
        0,
        [(0.0, 1.0, 96, 80), (0.0, 1.0, 60, 80), (1.0, 1.0, 98, 80), (2.0, 1.0, 100, 80), (3.0, 1.0, 96, 80)],
        [(0.0, 1.0, 24, 80), (0.0, 1.0, 55, 80), (1.0, 1.0, 26, 80), (2.0, 1.0, 28, 80), (3.0, 1.0, 31, 80)],
    )
    lay_g = _build_measure_layout(ScoreResult(_simple_grid(1), 0, "major", guard_notes, []))
    assert estimate_ottava_spans(guard_notes, {1: [(0, 1, "treble")], 2: [(0, 1, "bass")]}, lay_g) == []


def test_repeat_folding_and_osmd_tuplet_safety_and_determinism(tmp_path: Path) -> None:
    """Repeat-folding keeps wedges/ottavas balanced; tuplets never get <forward>; output is order-invariant."""
    # 1. Repeat-folding: 4-bar A section with crescendo + 8va + 8vb repeated verbatim (bars 0..3 == bars 4..7)
    rep_notes: List[QuantizedNote] = []
    for pass_idx in range(2):
        for k in range(4):
            b = pass_idx * 4 + k
            v = 48 + k * 14  # 48, 62, 76, 90 (rising smoothly across each 4-bar pass!)
            rh = [(float(i), 1.0, 92 + ((k + i) % 5), v) for i in range(4)]
            lh = [(float(i), 1.0, 24 + ((k + i) % 5), max(40, v - 6)) for i in range(4)]
            rep_notes.extend(_bar_notes(b, rh, lh))

    res_rep = ScoreResult(_simple_grid(8), 0, "major", rep_notes, [], title="Repeat Dyn Ottava")
    xml_unf = tmp_path / "rep_unfolded.musicxml"
    xml_fld = tmp_path / "rep_folded.musicxml"
    import copy
    export_musicxml(copy.deepcopy(res_rep), xml_unf, repeat_config=RepeatConfig(min_bars=9999))
    export_musicxml(res_rep, xml_fld)

    val_unf = validate_musicxml(xml_unf)
    val_fld = validate_musicxml(xml_fld)
    assert val_unf["valid"] is True and val_fld["valid"] is True
    assert val_fld["barlines_dtd_valid"] is True
    assert val_fld["directions_dtd_valid"] is True
    assert val_fld["wedge_starts"] == val_fld["wedge_stops"]
    assert val_fld["octave_shift_starts"] == val_fld["octave_shift_stops"] >= 2
    root_fld = ET.parse(str(xml_fld)).getroot()
    assert len(root_fld.findall("./part/measure")) == 4
    assert root_fld.find("./part/measure[@number='1']/barline[@location='left']/repeat").get("direction") == "forward"
    assert root_fld.find("./part/measure[@number='4']/barline[@location='right']/repeat").get("direction") == "backward"

    # 1b. Repeat with 1st/2nd volta endings + dynamic contrast (volta1 quiet p -> body mf reset, volta2 f + 8va)
    volta_notes: List[QuantizedNote] = []
    # Body pass 1 (bars 0..3): mf (74)
    for b in range(4):
        volta_notes.extend(_bar_notes(b, [(float(i), 1.0, 72 + i, 74) for i in range(4)], [(0.0, 4.0, 48, 70)]))
    # Volta 1 (bars 4..5): p (42)
    for b in (4, 5):
        volta_notes.extend(_bar_notes(b, [(float(i), 1.0, 64 + i, 42) for i in range(4)], [(0.0, 4.0, 43, 40)]))
    # Body pass 2 (bars 6..9): identical pitches at mf (74)
    for k in range(4):
        volta_notes.extend(_bar_notes(6 + k, [(float(i), 1.0, 72 + i, 74) for i in range(4)], [(0.0, 4.0, 48, 70)]))
    # Volta 2 (bars 10..11): loud high 8va f (90)
    for b in (10, 11):
        volta_notes.extend(_bar_notes(b, [(float(i), 1.0, 96 + i, 90) for i in range(4)], [(0.0, 4.0, 48, 86)]))

    res_volta = ScoreResult(_simple_grid(12), 0, "major", volta_notes, [], title="Volta Dyn Ottava")
    xml_volta = tmp_path / "volta_folded.musicxml"
    export_musicxml(res_volta, xml_volta)
    val_v = validate_musicxml(xml_volta)
    assert val_v["valid"] is True
    assert val_v["barlines_dtd_valid"] is True
    assert val_v["directions_dtd_valid"] is True
    assert val_v["wedge_starts"] == val_v["wedge_stops"]
    assert val_v["octave_shift_starts"] == val_v["octave_shift_stops"] == 1
    root_v = ET.parse(str(xml_volta)).getroot()
    assert len(root_v.findall("./part/measure")) == 8  # 4 body + 2 volta1 + 2 volta2
    assert root_v.find("./part/measure[@number='5']/barline[@location='left']/ending").get("number") == "1"
    assert root_v.find("./part/measure[@number='7']/barline[@location='left']/ending").get("number") == "2"

    # 2. OSMD 3.0.0 safety: polyphonic bar with voice-2 triplets + voice-1 held/resting notes + dynamics/wedges/8va
    osmd_notes: List[QuantizedNote] = []
    for b in range(4):
        q0 = b * 4.0
        # Voice 1 rests beat 0..1 on bar 0, then high 8va notes beats 1..4 -> rest split + dynamics/8va!
        if b == 0:
            osmd_notes.extend([
                _qn("o_v1_a", 96, q0 + 1.0, 1.0, velocity=48, measure=1, bib=1.0, staff=1, voice=1),
                _qn("o_v1_b", 98, q0 + 2.0, 1.0, velocity=58, measure=1, bib=2.0, staff=1, voice=1),
                _qn("o_v1_c", 100, q0 + 3.0, 1.0, velocity=68, measure=1, bib=3.0, staff=1, voice=1),
            ])
        else:
            for i in range(4):
                osmd_notes.append(
                    _qn(f"o_v1_{b}_{i}", 96 + i, q0 + float(i), 1.0, velocity=72 + b * 6, measure=b + 1, bib=float(i), staff=1, voice=1)
                )
        # Voice 2 on staff 1: triplet on beat 2 with middle triplet gap (triggers avoid_forward_in_tuplets)
        osmd_notes.append(_qn(f"t2a_{b}", 76, q0 + 1.0, 1.0 / 3.0, velocity=50, measure=b + 1, bib=1.0, staff=1, voice=2))
        osmd_notes.append(_qn(f"t2c_{b}", 79, q0 + 1.0 + 2.0 / 3.0, 1.0 / 3.0, velocity=50, measure=b + 1, bib=1.0 + 2.0 / 3.0, staff=1, voice=2))
        osmd_notes.append(_qn(f"lh_{b}", 48, q0, 4.0, velocity=50, measure=b + 1, bib=0.0, staff=2, voice=1))

    res_osmd = ScoreResult(_simple_grid(4), 0, "major", osmd_notes, [])
    xml_osmd = tmp_path / "osmd_tuplet.musicxml"
    export_musicxml(res_osmd, xml_osmd)
    assert validate_musicxml(xml_osmd)["valid"] is True
    root_osmd = ET.parse(str(xml_osmd)).getroot()
    # Check ZERO <forward> elements sit inside tuplet spans (per-voice interval + depth check) or off-triplet ticks
    for m_el in root_osmd.findall("./part/measure"):
        cur = 0
        tuplet_depth_by_voice: dict[str, int] = {}
        tuplet_open_start: dict[tuple[str, int], int] = {}
        tuplet_intervals: dict[str, list[tuple[int, int]]] = {}
        forward_intervals: list[tuple[str, int, int]] = []
        for ch in m_el:
            if ch.tag == "backup":
                cur -= int(ch.findtext("duration", "0"))
            elif ch.tag == "forward":
                dur = int(ch.findtext("duration", "0"))
                v_tag = ch.findtext("voice", "1")
                assert cur % 3 == 0 and dur % 3 == 0
                assert tuplet_depth_by_voice.get(v_tag, 0) == 0
                forward_intervals.append((v_tag, cur, cur + dur))
                cur += dur
            elif ch.tag == "note" and ch.find("grace") is None and ch.find("chord") is None:
                dur = int(ch.findtext("duration", "0"))
                v_tag = ch.findtext("voice", "1")
                if v_tag == "1" and ch.find("rest") is not None:
                    assert ch.find("time-modification") is None
                tup_types = [t.get("type") for t in ch.findall("./notations/tuplet")]
                if "start" in tup_types:
                    d_now = tuplet_depth_by_voice.get(v_tag, 0) + 1
                    tuplet_depth_by_voice[v_tag] = d_now
                    tuplet_open_start[(v_tag, d_now)] = cur
                cur += dur
                if "stop" in tup_types:
                    d_now = tuplet_depth_by_voice.get(v_tag, 0)
                    assert d_now >= 1
                    t_s = tuplet_open_start.pop((v_tag, d_now))
                    tuplet_intervals.setdefault(v_tag, []).append((t_s, cur))
                    tuplet_depth_by_voice[v_tag] = d_now - 1
        assert all(d == 0 for d in tuplet_depth_by_voice.values())
        for v_tag, f_s, f_e in forward_intervals:
            for t_s, t_e in tuplet_intervals.get(v_tag, ()):
                assert f_e <= t_s or f_s >= t_e

    # 3. Cross-platform determinism: input note order permutation yields byte-for-byte identical LF MusicXML
    shuffled = list(rep_notes)
    random.Random(12345).shuffle(shuffled)
    res_orig = ScoreResult(_simple_grid(8), 0, "major", rep_notes, [], title="Determinism")
    res_shuf = ScoreResult(_simple_grid(8), 0, "major", shuffled, [], title="Determinism")
    p_orig = tmp_path / "det_orig.musicxml"
    p_shuf = tmp_path / "det_shuf.musicxml"
    export_musicxml(res_orig, p_orig)
    export_musicxml(res_shuf, p_shuf)
    b_orig = p_orig.read_bytes()
    b_shuf = p_shuf.read_bytes()
    assert b_orig == b_shuf
    assert b"\r" not in b_orig

    # 4. Empty ScoreResult + Pickup m0 + Held whole-note mid-bar wedge/dynamic offset edge cases
    empty_res = ScoreResult(_simple_grid(1), 0, "major", [], [], title="Empty")
    xml_empty = tmp_path / "empty_dyn_ott.musicxml"
    export_musicxml(empty_res, xml_empty)
    assert validate_musicxml(xml_empty)["valid"] is True

    pu_grid = _simple_grid(2, pickup_beats=1)
    pu_notes = [
        _qn("pu0", 96, 0.0, 1.0, velocity=64, measure=0, bib=0.0, staff=1, voice=1),
        _qn("pu1", 98, 1.0, 2.0, velocity=72, measure=1, bib=0.0, staff=1, voice=1),
        _qn("pu2", 100, 3.0, 2.0, velocity=80, measure=1, bib=2.0, staff=1, voice=1),
        _qn("pu3", 96, 5.0, 2.0, velocity=84, measure=2, bib=0.0, staff=1, voice=1),
        _qn("pu4", 93, 7.0, 2.0, velocity=84, measure=2, bib=2.0, staff=1, voice=1),
    ]
    res_pu = ScoreResult(pu_grid, 0, "major", pu_notes, [], title="Pickup Ottava")
    xml_pu = tmp_path / "pickup_dyn_ott.musicxml"
    export_musicxml(res_pu, xml_pu)
    val_pu = validate_musicxml(xml_pu)
    assert val_pu["valid"] is True
    assert val_pu["octave_shift_starts"] == val_pu["octave_shift_stops"] == 1


def test_concurrent_ottava_repeat_seams_offsets_and_voice2(tmp_path: Path) -> None:
    """Cover simultaneous treble/bass ottavas, discarded-pass dynamics, exact cursor ticks, voice-2 stops, and empty-bar wedge guards."""
    # 1. Simultaneous treble 8va (m1..m3) + bass 8vb (m1..m2) receive distinct spanner numbers & round-trip cleanly
    conc_notes: List[QuantizedNote] = []
    for m in range(1, 5):
        rh_p = 90 if m <= 3 else 64
        lh_p = 26 if m <= 2 else 48
        conc_notes.extend(
            _bar_notes(
                m - 1,
                [(float(i), 1.0, rh_p + (i % 2), 76) for i in range(4)],
                [(float(i), 1.0, lh_p + (i % 2), 72) for i in range(4)],
            )
        )
    res_conc = ScoreResult(_simple_grid(4), 0, "major", conc_notes, [], title="Simultaneous Ottava")
    xml_conc = tmp_path / "simultaneous_ott.musicxml"
    export_musicxml(res_conc, xml_conc)
    val_conc = validate_musicxml(xml_conc)
    assert val_conc["valid"] is True
    assert val_conc["directions_dtd_valid"] is True
    assert val_conc["octave_shift_starts"] == val_conc["octave_shift_stops"] == 2

    root_conc = ET.parse(str(xml_conc)).getroot()
    nums_by_staff_type = [
        (d.findtext("staff"), s.get("type"), s.get("number"))
        for d in root_conc.findall(".//direction")
        for s in d.findall("./direction-type/octave-shift")
    ]
    assert {n for _, _, n in nums_by_staff_type} == {"1", "2"}

    sc_conc = pt.load_musicxml(str(xml_conc))[0]
    pt_otts = sorted(
        (int(o.staff or 0), o.shift_type, int(o.start.t), int(o.end.t if o.end else -1))
        for o in sc_conc.iter_all(pt.score.OctaveShiftDirection)
    )
    assert pt_otts == [(1, "down", 0, 288), (2, "up", 0, 192)]

    m21_conc = music21.converter.parse(str(xml_conc))
    m21_otts = sorted(
        (
            sp.type,
            float(sp.getFirst().getOffsetInHierarchy(m21_conc)),
            float(sp.getLast().getOffsetInHierarchy(m21_conc)),
        )
        for sp in m21_conc.recurse().getElementsByClass(music21.spanner.Ottava)
    )
    assert m21_otts == [("8va", 0.0, 11.0), ("8vb", 0.0, 7.0)]

    # Check DTD validator rejects cross-staff collision on identical ottava number
    bad_root = ET.fromstring(ET.tostring(root_conc, encoding="unicode"))
    for s_el in bad_root.findall(".//octave-shift"):
        s_el.set("number", "1")
    assert _validate_directions_dtd_order(bad_root) is False

    # 2. Repeat folding preserves dynamic change occurring inside discarded pass 2 into continuation
    rep_dyn_notes: List[QuantizedNote] = []
    for m in range(1, 11):
        vel = 40 if m <= 4 else 90
        ps = [64, 67, 71, 72] if m <= 8 else [60, 62, 64, 65]
        rep_dyn_notes.extend(_bar_notes(m - 1, [(float(b), 1.0, p, vel) for b, p in enumerate(ps)], []))
    res_rd = ScoreResult(_simple_grid(10), 0, "major", rep_dyn_notes, [], title="Repeat Dynamic Seam")
    xml_rd = tmp_path / "repeat_dyn_seam.musicxml"
    export_musicxml(res_rd, xml_rd)
    assert validate_musicxml(xml_rd)["valid"] is True
    root_rd = ET.parse(str(xml_rd)).getroot()
    dyn_by_bar = {
        m_el.get("number"): [k.tag for k in m_el.findall(".//dynamics/*")]
        for m_el in root_rd.findall("./part/measure")
    }
    assert dyn_by_bar["1"] == ["p"]
    assert dyn_by_bar["5"] == ["f"]

    # 3. Off-beat entrance on staff 2 triplet eighth emits dynamic at cursor tick 8 (no <offset>) so partitura agrees
    trip_notes = [
        _qn("t0", 48, 1.0 / 3.0, 2.0 / 3.0, velocity=42, measure=1, bib=1.0 / 3.0, staff=2, voice=1),
        _qn("t1", 50, 1.0, 3.0, velocity=42, measure=1, bib=1.0, staff=2, voice=1),
    ]
    res_trip = ScoreResult(_simple_grid(1), 0, "major", trip_notes, [], title="Offbeat Dynamic")
    xml_trip = tmp_path / "offbeat_dyn.musicxml"
    export_musicxml(res_trip, xml_trip)
    assert validate_musicxml(xml_trip)["valid"] is True
    sc_trip = pt.load_musicxml(str(xml_trip))[0]
    pt_dyns = [(int(d.start.t), d.text, int(d.staff or 0)) for d in sc_trip.iter_all(pt.score.ConstantLoudnessDirection)]
    assert pt_dyns == [(8, "p", 1)]

    # 4. Voice-2 ottava against voice-1 whole rest anchors start/stop directly around voice-2 notes
    v2_notes = [
        _qn(f"v2_{b}", 88 + (b % 2), float(b), 1.0, velocity=76, measure=1, bib=float(b), staff=1, voice=2)
        for b in range(4)
    ]
    res_v2 = ScoreResult(_simple_grid(1), 0, "major", v2_notes, [], title="Voice 2 Ottava")
    xml_v2 = tmp_path / "voice2_ott.musicxml"
    export_musicxml(res_v2, xml_v2)
    assert validate_musicxml(xml_v2)["valid"] is True
    m1_els = list(ET.parse(str(xml_v2)).getroot().find("./part/measure[@number='1']"))
    seq_tags = [
        (el.tag, el.findtext("voice"), el.find("pitch") is not None, el.find(".//octave-shift").get("type") if el.find(".//octave-shift") is not None else None)
        for el in m1_els
        if el.tag in ("note", "backup", "direction") and (el.tag != "direction" or el.find(".//octave-shift") is not None)
    ]
    assert seq_tags == [
        ("note", "1", False, None),
        ("backup", None, False, None),
        ("direction", None, False, "down"),
        ("note", "2", True, None),
        ("note", "2", True, None),
        ("note", "2", True, None),
        ("note", "2", True, None),
        ("direction", None, False, "stop"),
        ("backup", None, False, None),
        ("note", "5", False, None),
    ]
    sc_v2 = pt.load_musicxml(str(xml_v2))[0]
    assert [(int(o.start.t), int(o.end.t), o.shift_type, int(o.staff or 0)) for o in sc_v2.iter_all(pt.score.OctaveShiftDirection)] == [
        (0, 96, "down", 1)
    ]

    # 5. Empty intervening measures (bars 4..9 silent) NEVER emit a crescendo spanning across silent bars into landing dynamic
    for vs in ([40, 45, 50, 55], [36, 40, 44, 48], [40, 48, 56, 64]):
        gap_notes: List[QuantizedNote] = []
        for b in (0, 1, 2, 9, 10, 11):
            rh = [(float(i), 1.0, 72, vs[i] if b == 2 else (38 if b < 2 else 90)) for i in range(4)]
            gap_notes.extend(_bar_notes(b, rh, []))
        lay_gap = _build_measure_layout(ScoreResult(_simple_grid(12), 0, "major", gap_notes, []))
        _dyns_g, wedges_g = estimate_dynamics_and_wedges(gap_notes, lay_gap)
        assert all(w.end_measure <= 3 for w in wedges_g)

    # 6. Off-beat ottava in voice 2/3 while voice 1/2 joins at beat 3 preserves exact tick 8 AND safe <forward> durations
    v12_base = [
        _qn("v2a", 90, 1.0 / 3.0, 2.0 / 3.0, velocity=76, measure=1, bib=1.0 / 3.0, staff=1, voice=2),
        _qn("v2b", 91, 1.0, 0.5, velocity=76, measure=1, bib=1.0, staff=1, voice=2),
        _qn("v2c", 92, 1.5, 0.5, velocity=76, measure=1, bib=1.5, staff=1, voice=2),
        _qn("v1a", 93, 2.0, 1.0, velocity=76, measure=1, bib=2.0, staff=1, voice=1),
        _qn("v1b", 94, 3.0, 1.0, velocity=76, measure=1, bib=3.0, staff=1, voice=1),
    ]
    v23_base = [
        _qn("v3a", 90, 1.0 / 3.0, 2.0 / 3.0, velocity=76, measure=1, bib=1.0 / 3.0, staff=1, voice=3),
        _qn("v3b", 91, 1.0, 0.5, velocity=76, measure=1, bib=1.0, staff=1, voice=3),
        _qn("v3c", 92, 1.5, 0.5, velocity=76, measure=1, bib=1.5, staff=1, voice=3),
        _qn("v2a", 93, 2.0, 1.0, velocity=76, measure=1, bib=2.0, staff=1, voice=2),
        _qn("v2b", 94, 3.0, 1.0, velocity=76, measure=1, bib=3.0, staff=1, voice=2),
    ]
    for idx_case, (cname, cnotes, nb) in enumerate(
        [
            ("v12_1m", v12_base, 1),
            ("v12_2m", v12_base + [_qn("v1c", 95, 4.0, 2.0, measure=2, bib=0.0, voice=1), _qn("v1d", 96, 6.0, 2.0, measure=2, bib=2.0, voice=1)], 2),
            ("v23_1m", v23_base, 1),
            ("v23_2m", v23_base + [_qn("v2c", 95, 4.0, 2.0, measure=2, bib=0.0, voice=2), _qn("v2d", 96, 6.0, 2.0, measure=2, bib=2.0, voice=2)], 2),
        ]
    ):
        px = tmp_path / f"{cname}_{idx_case}.musicxml"
        export_musicxml(ScoreResult(_simple_grid(nb), 0, "major", cnotes, []), px)
        assert validate_musicxml(px)["valid"] is True
        sc_x = pt.load_musicxml(str(px))[0]
        assert [(int(o.start.t), int(o.end.t), o.shift_type) for o in sc_x.iter_all(pt.score.OctaveShiftDirection)] == [
            (8, 96 * nb, "down")
        ]
        m21_x = music21.converter.parse(str(px))
        m21_spans = list(m21_x.recurse().getElementsByClass(music21.spanner.Ottava))
        assert len(m21_spans) == 1
        assert float(m21_spans[0].getFirst().getOffsetInHierarchy(m21_x)) == pytest.approx(1.0 / 3.0, abs=1e-6)
        for fw in ET.parse(str(px)).getroot().findall(".//forward"):
            assert int(fw.findtext("duration", "0")) % 3 == 0

    # 7. kept_pass=2 on a uniform repeated section preserves opening dynamic marking
    kp2_notes: List[QuantizedNote] = []
    for m in range(1, 9):
        kp2_notes.extend(_bar_notes(m - 1, [(float(i), 1.0, 72 + i, 40) for i in range(4)], []))
    rmap_kp2 = {
        "folded": True,
        "repeats": [{"unfolded_pass1": [1, 4], "unfolded_pass2": [5, 8], "kept_pass": 2, "volta1_unfolded": None, "volta2_unfolded": None}],
    }
    px_kp2 = tmp_path / "kp2.musicxml"
    export_musicxml(ScoreResult(_simple_grid(8), 0, "major", kp2_notes, [], metadata={"repeat_map": rmap_kp2}), px_kp2)
    assert validate_musicxml(px_kp2)["valid"] is True
    assert [k.tag for k in ET.parse(str(px_kp2)).getroot().findall(".//dynamics/*")] == ["p"]

    # 8. Ramp crescendo into an off-beat (1/3 beat) landing f dynamic still emits transition wedge
    off_cresc_notes: List[QuantizedNote] = []
    for b in range(6):
        if b < 3:
            vs = [40] * 4 if b < 2 else [40, 45, 50, 54]
            off_cresc_notes.extend(_bar_notes(b, [(float(i), 1.0, 72, v) for i, v in enumerate(vs)], []))
        else:
            off_bi = (1.0 / 3.0) if b == 3 else 0.0
            off_cresc_notes.extend(_bar_notes(b, [(off_bi, 3.0 if b == 3 else 4.0, 72, 90)], []))
    d_offc, w_offc = estimate_dynamics_and_wedges(off_cresc_notes, _build_measure_layout(ScoreResult(_simple_grid(6), 0, "major", off_cresc_notes, [])))
    assert [d.marking for d in d_offc] == ["p", "f"]
    assert d_offc[-1].measure == 4 and d_offc[-1].onset_div == 8
    assert len(w_offc) == 1 and w_offc[0].kind == "crescendo" and w_offc[0].end_measure == 4 and w_offc[0].end_div == 8

    # 9. Mid-measure ottava tracks accidentals by written staff position (so C4+F#6 loco -> F#6 8va prints sharp at F5)
    acc_notes: List[QuantizedNote] = [
        _qn("a_lo", 60, 0.0, 1.0, velocity=76, measure=1, bib=0.0, staff=1, voice=1),
        _qn("a_fs_loco", 90, 0.0, 1.0, velocity=76, measure=1, bib=0.0, staff=1, voice=1, step="F", alter=1, octave=6),
    ]
    run_pitches = [(90, "F", 1, 6), (92, "G", 1, 6), (93, "A", 0, 6), (95, "B", 0, 6), (93, "A", 0, 6), (91, "G", 0, 6)]
    for i, (mp, stp, alt, octv) in enumerate(run_pitches):
        acc_notes.append(
            _qn(
                f"a_run_{i}",
                mp,
                1.0 + 0.5 * i,
                0.5,
                velocity=76,
                measure=1,
                bib=1.0 + 0.5 * i,
                staff=1,
                voice=1,
                step=stp,
                alter=alt,
                octave=octv,
            )
        )
    px_acc = tmp_path / "ottava_written_acc.musicxml"
    export_musicxml(ScoreResult(_simple_grid(1), 0, "major", acc_notes, []), px_acc)
    assert validate_musicxml(px_acc)["valid"] is True
    root_acc = ET.parse(str(px_acc)).getroot()
    assert len(root_acc.findall(".//octave-shift[@type='down']")) == 1
    fs6_accs = [
        n.findtext("accidental")
        for n in root_acc.findall("./part/measure[@number='1']/note")
        if n.findtext("pitch/step") == "F" and n.findtext("pitch/alter") == "1" and n.findtext("pitch/octave") == "6"
    ]
    assert fs6_accs == ["sharp", "sharp"]

    # 10. Extreme sustained ff (127) and pp (1) phrase endings keep monotonic level ordering
    for tail_v, expected_last in ((120, "ff"), (127, "ff")):
        vs_ext = [40] * 20 + [70] * 20 + [tail_v] * 4
        ns_ext = [n for b_i, vel in enumerate(vs_ext) for n in _bar_notes(b_i, [(0.0, 4.0, 72, vel)], [])]
        tree_ext = build_musicxml_tree(ScoreResult(_simple_grid(len(vs_ext)), 0, "major", ns_ext, []))
        marks_ext = [d.tag for d in tree_ext.findall(".//direction/direction-type/dynamics/*")]
        assert marks_ext == ["p", "mf", expected_last]

    vs_pp = [90] * 20 + [60] * 20 + [1] * 4
    ns_pp = [n for b_i, vel in enumerate(vs_pp) for n in _bar_notes(b_i, [(0.0, 4.0, 72, vel)], [])]
    tree_pp = build_musicxml_tree(ScoreResult(_simple_grid(len(vs_pp)), 0, "major", ns_pp, []))
    assert [d.tag for d in tree_pp.findall(".//direction/direction-type/dynamics/*")] == ["f", "mp", "pp"]

    # Single extreme 1-bar spikes & adjacent-level tails never hijack adjacent bars or spawn false hairpins
    for spike_seq, expected_tag in (
        ([44, 43, 45, 44, 127, 44, 45, 43, 44], ["p"]),
        ([32] * 6 + [127] + [32] * 6, ["pp"]),
        ([44] * 8 + [127], ["p"]),
        ([85] * 8 + [127], ["f"]),
        ([85] * 7 + [127, 85], ["f"]),
        ([43] * 8 + [1], ["p"]),
        ([43] * 7 + [1, 43], ["p"]),
        ([44] * 7 + [127, 44], ["p"]),
        ([100] * 6 + [1] + [100] * 6, ["ff"]),
    ):
        ns_sp = [n for b_i, vel in enumerate(spike_seq) for n in _bar_notes(b_i, [(0.0, 4.0, 72, vel)], [])]
        tree_sp = build_musicxml_tree(ScoreResult(_simple_grid(len(spike_seq)), 0, "major", ns_sp, []))
        assert [d.tag for d in tree_sp.findall(".//direction/direction-type/dynamics/*")] == expected_tag
        assert tree_sp.findall(".//wedge") == []

    # Quarter-note 1-bar spike and abrupt step-cliff jump emit zero fake crescendo hairpins (snapped to exact step onset!)
    for beat_vels, expected_events in (
        ([44] * 16 + [127] * 4 + [44] * 16, [(1, "p")]),
        ([44] * 15 + [90] * 17, [(1, "p"), (4, "f")]),
    ):
        nb_b = len(beat_vels) // 4
        ns_bv = [nt for bi in range(nb_b) for nt in _bar_notes(bi, [(float(j), 1.0, 72, beat_vels[bi * 4 + j]) for j in range(4)], [])]
        tree_bv = build_musicxml_tree(ScoreResult(_simple_grid(nb_b), 0, "major", ns_bv, []))
        assert [d.tag for d in tree_bv.findall(".//direction/direction-type/dynamics/*")] == [mk for _, mk in expected_events]
        assert tree_bv.findall(".//wedge") == []

    # Step-snapping lands on exact off-beat/beat step onset in both bar-4 late steps, bar-5 early steps, and sparse passages
    ns_beat_step = [nt for bi in range(8) for nt in _bar_notes(bi, [(float(j), 1.0, 72, ([44] * 15 + [90] * 17)[bi * 4 + j]) for j in range(4)], [])]
    d_beat_step, w_beat_step = estimate_dynamics_and_wedges(ns_beat_step, _build_measure_layout(ScoreResult(_simple_grid(8), 0, "major", ns_beat_step, [])))
    assert [(d.measure, d.onset_div, d.marking) for d in d_beat_step] == [(1, 0, "p"), (4, 72, "f")]
    assert w_beat_step == []

    # Sparse passage: 1 note/bar in bars 1..3 & 5..8, bar 4 has dotted half (44) + quarter (90) -> f at m4 div=72
    sparse_bars = (
        [[(0.0, 4.0, 72, 44)] for _ in range(3)]
        + [[(0.0, 3.0, 72, 44), (3.0, 1.0, 74, 90)]]
        + [[(0.0, 4.0, 72, 90)] for _ in range(4)]
    )
    ns_sparse = [nt for bi, rh in enumerate(sparse_bars) for nt in _bar_notes(bi, rh, [])]
    d_sparse, w_sparse = estimate_dynamics_and_wedges(ns_sparse, _build_measure_layout(ScoreResult(_simple_grid(8), 0, "major", ns_sparse, [])))
    assert [(d.measure, d.onset_div, d.marking) for d in d_sparse] == [(1, 0, "p"), (4, 72, "f")]
    assert w_sparse == []

    early_b5_vels = [44] * 34 + [90] * 30
    ns_early_b5 = [nt for bi in range(8) for nt in _bar_notes(bi, [(0.5 * j, 0.5, 72 + (j % 4), early_b5_vels[bi * 8 + j]) for j in range(8)], [])]
    d_early_b5, w_early_b5 = estimate_dynamics_and_wedges(ns_early_b5, _build_measure_layout(ScoreResult(_simple_grid(8), 0, "major", ns_early_b5, [])))
    assert [(d.measure, d.onset_div, d.marking) for d in d_early_b5] == [(1, 0, "p"), (5, 24, "f")]
    assert w_early_b5 == []

    # Eighth-note single off-beat step (2nd eighth of beat 3 in bar 4) lands on exact div=60 with zero false wedges
    eighth_vels = [44] * (3 * 8 + 5) + [90] * (8 * 8 - (3 * 8 + 5))
    ns_eighth_step = [
        nt
        for bi in range(8)
        for nt in _bar_notes(bi, [(0.5 * j, 0.5, 72 + (j % 4), eighth_vels[bi * 8 + j]) for j in range(8)], [])
    ]
    res_eighth = ScoreResult(_simple_grid(8), 0, "major", ns_eighth_step, [])
    d_eighth, w_eighth = estimate_dynamics_and_wedges(res_eighth.notes, _build_measure_layout(res_eighth))
    assert [(d.measure, d.onset_div, d.marking) for d in d_eighth] == [(1, 0, "p"), (4, 60, "f")]
    assert w_eighth == []
    px_eighth = tmp_path / "eighth_offbeat_dyn.musicxml"
    export_musicxml(res_eighth, px_eighth)
    assert validate_musicxml(px_eighth)["valid"] is True
    sc_eighth = pt.load_musicxml(str(px_eighth))[0]
    assert [(int(d.start.t), d.text) for d in sc_eighth.iter_all(pt.score.ConstantLoudnessDirection)] == [
        (0, "p"),
        (3 * 96 + 60, "f"),
    ]

    # Genuine eighth-note crescendo and waltz RH melody crescendo over constant soft LH STILL emit crescendo wedge
    cresc_8_vels = [42] * 16 + [44 + int(round(3.0 * k)) for k in range(16)] + [90] * 16
    ns_cresc_8 = [
        nt
        for bi in range(6)
        for nt in _bar_notes(bi, [(0.5 * j, 0.5, 72 + (j % 4), cresc_8_vels[bi * 8 + j]) for j in range(8)], [])
    ]
    tree_cresc_8 = build_musicxml_tree(ScoreResult(_simple_grid(6), 0, "major", ns_cresc_8, []))
    assert [d.tag for d in tree_cresc_8.findall(".//direction/direction-type/dynamics/*")] == ["p", "f"]
    assert [w.get("type") for w in tree_cresc_8.findall(".//wedge")] == ["crescendo", "stop"]

    # RH quarter-note melody crescendo over constant soft off-beat LH Alberti accompaniment STILL emits crescendo
    mel_vels = [42] * 8 + [44 + 4 * k for k in range(12)] + [90] * 12
    ns_mel_lh: List[QuantizedNote] = []
    for bi in range(8):
        rh_b = [(float(j), 0.5, 72 + (j % 4), mel_vels[bi * 4 + j]) for j in range(4)]
        lh_b = [(float(j) + 0.5, 0.5, 48 + (j % 2) * 4, 35) for j in range(4)]
        ns_mel_lh.extend(_bar_notes(bi, rh_b, lh_b))
    tree_mel_lh = build_musicxml_tree(ScoreResult(_simple_grid(8), 0, "major", ns_mel_lh, []))
    mel_marks = [d.tag for d in tree_mel_lh.findall(".//direction/direction-type/dynamics/*")]
    assert len(mel_marks) == 2 and mel_marks[0] == "p" and mel_marks[1] in ("mf", "f")
    assert [w.get("type") for w in tree_mel_lh.findall(".//wedge")] == ["crescendo", "stop"]

    # 11. Two-voice held whole note + later voice-2 eighths anchors ottava stop AFTER voice-2 attacks
    held_v2_notes = [_qn("held", 96, 0.0, 4.0, velocity=76)] + [
        _qn(f"hv2_{i}", 91 + i, float(i), 0.5, bib=float(i), velocity=76, voice=2) for i in (1, 2, 3)
    ]
    px_hv2 = tmp_path / "held_v1_late_v2_ott.musicxml"
    export_musicxml(ScoreResult(_simple_grid(1), 0, "major", held_v2_notes, []), px_hv2)
    assert validate_musicxml(px_hv2)["valid"] is True
    m1_hv2 = ET.parse(str(px_hv2)).getroot().find("./part/measure[@number='1']")
    assert m1_hv2 is not None
    cur_hv2 = 0
    seen_hv2: List[Tuple[int, str, Optional[str]]] = []
    for el in m1_hv2:
        if el.tag == "backup":
            cur_hv2 -= int(el.findtext("duration", "0"))
        elif el.tag == "forward":
            cur_hv2 += int(el.findtext("duration", "0"))
        elif el.tag == "direction" and el.find(".//octave-shift") is not None:
            seen_hv2.append((cur_hv2, "ottava", el.find(".//octave-shift").get("type")))
        elif el.tag == "note":
            if el.find("pitch") is not None:
                seen_hv2.append((cur_hv2, "note", el.findtext("voice")))
            cur_hv2 += int(el.findtext("duration", "0"))
    assert seen_hv2 == [
        (0, "ottava", "down"),
        (0, "note", "1"),
        (24, "note", "2"),
        (48, "note", "2"),
        (72, "note", "2"),
        (96, "ottava", "stop"),
    ]
    sc_hv2 = pt.load_musicxml(str(px_hv2))[0]
    assert [(int(o.start.t), int(o.end.t), o.shift_type) for o in sc_hv2.iter_all(pt.score.OctaveShiftDirection)] == [
        (0, 96, "down")
    ]
    m21_hv2 = music21.converter.parse(str(px_hv2))
    m21_hv2_otts = list(m21_hv2.recurse().getElementsByClass(music21.spanner.Ottava))
    assert len(m21_hv2_otts) == 1
    assert len(m21_hv2_otts[0].getSpannedElements()) >= 4

    # 12. _validate_directions_dtd_order matches MusicXML 3.1 DTD rules on <dynamics>
    empty_dyn_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics/></direction-type></direction></measure></part></score-partwise>'
    )
    other_ok_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><other-dynamics>molto f</other-dynamics></dynamics></direction-type></direction></measure></part></score-partwise>'
    )
    bogus_dyn_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><bogus/></dynamics></direction-type></direction></measure></part></score-partwise>'
    )
    text_in_f_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><f>wrong</f></dynamics></direction-type></direction></measure></part></score-partwise>'
    )
    elem_in_other_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><other-dynamics><wrong/></other-dynamics></dynamics></direction-type></direction></measure></part></score-partwise>'
    )
    mixed_text_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics>text<p/></dynamics></direction-type></direction></measure></part></score-partwise>'
    )
    assert _validate_directions_dtd_order(empty_dyn_root) is True
    assert _validate_directions_dtd_order(other_ok_root) is True
    assert _validate_directions_dtd_order(bogus_dyn_root) is False
    assert _validate_directions_dtd_order(text_in_f_root) is False
    assert _validate_directions_dtd_order(elem_in_other_root) is False
    assert _validate_directions_dtd_order(mixed_text_root) is False
    mixed_dt_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><p/></dynamics><words>dolce</words></direction-type></direction></measure></part></score-partwise>'
    )
    two_wedges_dt_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><wedge type="crescendo"/><wedge type="stop"/></direction-type></direction></measure></part></score-partwise>'
    )
    sep_dt_root = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><dynamics><p/></dynamics></direction-type><direction-type><words>dolce</words></direction-type></direction></measure></part></score-partwise>'
    )
    assert _validate_directions_dtd_order(mixed_dt_root) is False
    assert _validate_directions_dtd_order(two_wedges_dt_root) is False
    assert _validate_directions_dtd_order(sep_dt_root) is True

    # Orphan <wedge type="continue"/> and <octave-shift type="continue"/> fail DTD/span checks; matched ones pass
    orphan_wedge_cont = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><wedge type="continue" number="2"/></direction-type></direction></measure></part></score-partwise>'
    )
    orphan_ott_cont = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1"><direction><direction-type><octave-shift type="continue" number="2" size="8"/></direction-type><staff>1</staff></direction></measure></part></score-partwise>'
    )
    wrong_staff_ott_cont = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1">'
        '<direction><direction-type><octave-shift type="down" number="1" size="8"/></direction-type><staff>1</staff></direction>'
        '<direction><direction-type><octave-shift type="continue" number="1" size="8"/></direction-type><staff>2</staff></direction>'
        '<direction><direction-type><octave-shift type="stop" number="1" size="8"/></direction-type><staff>1</staff></direction>'
        '</measure></part></score-partwise>'
    )
    valid_cont = ET.fromstring(
        '<score-partwise><part id="P1"><measure number="1">'
        '<direction><direction-type><wedge type="crescendo" number="2"/></direction-type></direction>'
        '<direction><direction-type><wedge type="continue" number="2"/></direction-type></direction>'
        '<direction><direction-type><wedge type="stop" number="2"/></direction-type></direction>'
        '<direction><direction-type><octave-shift type="down" number="2" size="8"/></direction-type><staff>1</staff></direction>'
        '<direction><direction-type><octave-shift type="continue" number="2" size="8"/></direction-type><staff>1</staff></direction>'
        '<direction><direction-type><octave-shift type="stop" number="2" size="8"/></direction-type><staff>1</staff></direction>'
        '</measure></part></score-partwise>'
    )
    assert _validate_directions_dtd_order(orphan_wedge_cont) is False
    assert _validate_directions_dtd_order(orphan_ott_cont) is False
    assert _validate_directions_dtd_order(wrong_staff_ott_cont) is False
    assert _validate_directions_dtd_order(valid_cont) is True

    # 13. Covered late grace note in voice 2 stops ottava immediately after the grace note (OSMD 3.0.0 safe)
    gr_ott_notes = [
        _qn("v1a", 90, 0.0, 0.5, bib=0.0, velocity=76, voice=1),
        _qn("v1b", 91, 0.5, 0.5, bib=0.5, velocity=76, voice=1),
        _qn("v1c", 92, 1.0, 1.0, bib=1.0, velocity=76, voice=1),
        _qn("v1d", 93, 2.0, 2.0, bib=2.0, velocity=76, voice=1),
        _qn("v2gr", 95, 3.0, 0.0, bib=3.0, velocity=76, voice=2, is_grace=True),
    ]
    px_gro = tmp_path / "grace_v2_ott_stop.musicxml"
    export_musicxml(ScoreResult(_simple_grid(1), 0, "major", gr_ott_notes, []), px_gro)
    assert validate_musicxml(px_gro)["valid"] is True
    m1_gro = ET.parse(str(px_gro)).getroot().find("./part/measure[@number='1']")
    assert m1_gro is not None
    cur_gro = 0
    seen_gro: List[Tuple[int, str, Optional[str]]] = []
    for el in m1_gro:
        if el.tag == "backup":
            cur_gro -= int(el.findtext("duration", "0"))
        elif el.tag == "forward":
            cur_gro += int(el.findtext("duration", "0"))
        elif el.tag == "direction" and el.find(".//octave-shift") is not None:
            seen_gro.append((cur_gro, "ottava", el.find(".//octave-shift").get("type")))
        elif el.tag == "note":
            if el.find("grace") is not None:
                seen_gro.append((cur_gro, "grace", el.findtext("voice")))
            elif el.find("pitch") is not None:
                seen_gro.append((cur_gro, "note", el.findtext("voice")))
            cur_gro += int(el.findtext("duration", "0"))
    assert seen_gro == [
        (0, "ottava", "down"),
        (0, "note", "1"),
        (12, "note", "1"),
        (24, "note", "1"),
        (48, "note", "1"),
        (72, "grace", "2"),
        (72, "ottava", "stop"),
    ]
    sc_gro = pt.load_musicxml(str(px_gro))[0]
    assert [(int(o.start.t), int(o.end.t), o.shift_type) for o in sc_gro.iter_all(pt.score.OctaveShiftDirection)] == [
        (0, 72, "down")
    ]
    m21_gro = music21.converter.parse(str(px_gro))
    m21_gro_otts = list(m21_gro.recurse().getElementsByClass(music21.spanner.Ottava))
    assert len(m21_gro_otts) == 1 and len(m21_gro_otts[0].getSpannedElements()) == 5


def test_wedges_trim_two_staff_silence_and_flat_leading_and_ottava_short_gap_bridge(tmp_path: Path) -> None:
    """Hairpins never cross >=1-beat two-staff silence; long flat-leading wedges trim cleanly; <=1-beat legible 8va/8vb dips bridge."""
    # 1. Two-staff silence gap (modeled after RUSH E m.25-28 in 2/4):
    # Bar 1 beat 1 loud (90), beat 2 full-beat two-staff REST, then bars 2..4 beat 1 smooth diminuendo (88->86->79->73->71).
    grid_24 = _simple_grid(4, ts=TimeSignature(2, 4))
    rush_notes: List[QuantizedNote] = [
        _qn("r0", 76, 0.0, 1.0, velocity=90, measure=1, bib=0.0, staff=1, voice=1),
        # Bar 1 beat 2 (1.0..2.0) is full-beat two-staff silence!
        _qn("r1", 76, 2.0, 0.5, velocity=88, measure=2, bib=0.0, staff=1, voice=1),
        _qn("r2", 76, 3.0, 0.5, velocity=86, measure=2, bib=1.0, staff=1, voice=1),
        _qn("r3", 76, 4.0, 0.5, velocity=79, measure=3, bib=0.0, staff=1, voice=1),
        _qn("r4", 76, 5.0, 0.5, velocity=73, measure=3, bib=1.0, staff=1, voice=1),
        _qn("r5", 64, 6.0, 1.0, velocity=71, measure=4, bib=0.0, staff=2, voice=1),
        _qn("r6", 64, 7.0, 1.0, velocity=71, measure=4, bib=1.0, staff=2, voice=1),
    ]
    res_rush = ScoreResult(grid_24, 0, "major", rush_notes, [], title="Two-Staff Silence Wedge")
    _d_r, w_r = estimate_dynamics_and_wedges(res_rush.notes, _build_measure_layout(res_rush))
    assert len(w_r) == 1
    assert w_r[0].kind == "diminuendo"
    assert (w_r[0].start_measure, w_r[0].start_div) == (2, 0)  # Trimmed past bar 1 beat 2 rest!

    # 2. Long (>=10q) crescendo in 9/8 with flat leading RH melody (~50 for 5 beats) then true rise (50 -> 64):
    # Trims flat leading beats while keeping a musically grounded crescendo!
    grid_98 = _simple_grid(5, ts=TimeSignature(9, 8))
    rh_beat_vs = [51, 49, 53, 50, 52, 56, 58, 60, 64, 65]
    lh_beat_vs = [32, 34, 44, 43, 44, 45, 46, 46, 48, 48]
    long_notes: List[QuantizedNote] = []
    # Start on bar 1 beat 3 (q=3.0) through bar 4 beat 3 (10 dotted-quarter beats = 15q)
    for k in range(10):
        q_pos = 3.0 + 1.5 * k
        m_k = int(q_pos // 4.5) + 1
        bib_k = (q_pos - (m_k - 1) * 4.5) / 1.5
        long_notes.append(_qn(f"lr_{k}", 76 + (k % 3), q_pos, 1.5, velocity=rh_beat_vs[k], measure=m_k, bib=bib_k, staff=1))
        # Include an off-beat LH accompaniment note (like Clair de Lune arpeggios) that lowers blended beat vel on beat 0
        long_notes.append(_qn(f"ll_{k}a", 48 + (k % 2) * 7, q_pos, 0.75, velocity=lh_beat_vs[k], measure=m_k, bib=bib_k, staff=2))
        long_notes.append(_qn(f"ll_{k}b", 55, q_pos + 0.75, 0.75, velocity=lh_beat_vs[k], measure=m_k, bib=bib_k + 0.5, staff=2))
    res_long = ScoreResult(grid_98, 0, "major", long_notes, [], title="Flat Leading Trim")
    lay_long = _build_measure_layout(res_long)
    _d_l, w_l = estimate_dynamics_and_wedges(res_long.notes, lay_long)
    assert len(w_l) == 1
    assert w_l[0].kind == "crescendo"
    # Must trim leading flat beats (starting later than bar 1 beat 3!)
    assert (w_l[0].start_measure, w_l[0].start_div) > (1, 72)

    # 3. Single-eighth 8va flicker bridging (modeled after Liszt easy m.7: B4=71 for 0.5q between two 8va spans)
    #    and symmetrical 8vb short-gap bridging (D3=50 for 0.5q between two 8vb spans).
    bridge_notes: List[QuantizedNote] = []
    # Bars 1..4 in 4/4: high 8va notes (96..99) except bar 2 beat 3 has single eighth B4(71) [and A4(69) at beat 3.5]
    for b in range(4):
        rh_b = []
        lh_b = []
        for i in range(4):
            if b == 1 and i == 2:
                rh_b.append((2.0, 0.5, 71, 80))  # B4 (written B3 under 8va)
                rh_b.append((2.5, 0.5, 69, 80))  # A4 (written A3 under 8va)
                lh_b.append((2.0, 0.5, 50, 80))  # D3 (written D4 under 8vb)
                lh_b.append((2.5, 0.5, 48, 80))  # C3
            else:
                rh_b.append((float(i), 1.0, 96 + (i % 3), 80))
                lh_b.append((float(i), 1.0, 26 + (i % 3), 80))
        bridge_notes.extend(_bar_notes(b, rh_b, lh_b))
    res_br = ScoreResult(_simple_grid(4), 0, "major", bridge_notes, [], title="Ottava Bridge")
    lay_br = _build_measure_layout(res_br)
    spans_br = estimate_ottava_spans(bridge_notes, {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]}, lay_br)
    assert [(sp.staff, sp.shift_type, sp.start_measure, sp.end_measure) for sp in spans_br] == [
        (1, "down", 1, 4),
        (2, "up", 1, 4),
    ]

    # 4. Negative bridge guards:
    # (a) Pitch too low for 8va (F#4=66) or too high for 8vb (G3=55) MUST NOT bridge!
    # (b) Blocked repeat boundary or clef change inside a legible B4 gap MUST NOT bridge!
    # (c) Gap > 1.0 beat (1.5 beats of B4) MUST NOT bridge!
    low_gap_notes = list(bridge_notes)
    low_gap_notes = [
        _qn(n.note_id, 66 if (n.staff == 1 and n.measure == 2 and n.pitch == 69) else (55 if (n.staff == 2 and n.measure == 2 and n.pitch == 50) else n.pitch),
            n.onset_quarter, n.duration_quarter, velocity=n.velocity, measure=n.measure, bib=n.beat_in_measure, staff=n.staff, voice=n.voice)
        for n in low_gap_notes
    ]
    spans_low = estimate_ottava_spans(low_gap_notes, {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]}, lay_br)
    assert len([sp for sp in spans_low if sp.staff == 1]) == 2
    assert len([sp for sp in spans_low if sp.staff == 2]) == 2

    # Blocked boundary at barline 2->3 prevents bridging across barline even when bar 2 beat 4 is legible B4
    blk_notes: List[QuantizedNote] = []
    for b in range(4):
        rh_b = [(float(i), 1.0, 71 if (b == 1 and i == 3) else 96, 80) for i in range(4)]
        blk_notes.extend(_bar_notes(b, rh_b, [(0.0, 4.0, 48, 70)]))
    lay_blk = _build_measure_layout(ScoreResult(_simple_grid(4), 0, "major", blk_notes, []))
    spans_unblk = estimate_ottava_spans(blk_notes, {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]}, lay_blk)
    assert len(spans_unblk) == 1
    spans_blk = estimate_ottava_spans(
        blk_notes,
        {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]},
        lay_blk,
        blocked_boundary_divs=[lay_blk.starts[3]],
    )
    assert len(spans_blk) == 2

    # 1.5-beat gap (> 1.0 beat) of B4 MUST NOT bridge
    wide_gap_notes: List[QuantizedNote] = []
    for b in range(4):
        if b == 1:
            rh_b = [(0.0, 1.0, 96, 80), (1.0, 1.0, 98, 80), (2.0, 1.5, 71, 80), (3.5, 0.5, 96, 80)]
        else:
            rh_b = [(float(i), 1.0, 96 + (i % 3), 80) for i in range(4)]
        wide_gap_notes.extend(_bar_notes(b, rh_b, [(0.0, 4.0, 48, 70)]))
    lay_wg = _build_measure_layout(ScoreResult(_simple_grid(4), 0, "major", wide_gap_notes, []))
    spans_wg = estimate_ottava_spans(wide_gap_notes, {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]}, lay_wg)
    assert len(spans_wg) == 2

    # Verify MusicXML export of bridged ottava preserves exact sounding MIDI pitches
    px_br = tmp_path / "ottava_bridged.musicxml"
    export_musicxml(res_br, px_br)
    val_br = validate_musicxml(px_br)
    assert val_br["valid"] is True
    assert val_br["octave_shift_starts"] == val_br["octave_shift_stops"] == 2
    pt_br = pt.score.merge_parts(pt.load_score(str(px_br))).note_array()
    assert sorted(int(p) for p in pt_br["pitch"]) == sorted(n.pitch for n in bridge_notes)

    # 5. Astra P2 regression: transition wedge full-beat silence straddling a barline (276..300 across 288)
    #    MUST NOT cross the full-beat two-staff rest!
    straddle_notes: List[QuantizedNote] = []
    # Bars 1..2: p (40) except bar 2 beat 4 starts rising; Bar 3: smooth crescendo beats 1..4 ending at 11.5q (div 276);
    # [276, 300) is a full-beat two-staff rest straddling barline 288; Bar 4 div 12 (q=12.5) lands on f (90) through bar 6.
    for b in range(6):
        if b == 0:
            straddle_notes.extend(_bar_notes(b, [(float(i), 1.0, 72, 40) for i in range(4)], []))
        elif b == 1:
            straddle_notes.extend(_bar_notes(b, [(0.0, 1.0, 72, 40), (1.0, 1.0, 72, 40), (2.0, 1.0, 72, 40), (3.0, 1.0, 72, 44)], []))
        elif b == 2:
            straddle_notes.extend(_bar_notes(b, [(0.0, 1.0, 72, 50), (1.0, 1.0, 72, 56), (2.0, 1.0, 72, 62), (3.0, 0.5, 72, 68)], []))
        elif b == 3:
            straddle_notes.extend(_bar_notes(b, [(0.5, 3.5, 72, 92)], []))
        else:
            straddle_notes.extend(_bar_notes(b, [(float(i), 1.0, 72, 92) for i in range(4)], []))
    lay_str = _build_measure_layout(ScoreResult(_simple_grid(6), 0, "major", straddle_notes, []))
    _d_str, w_str = estimate_dynamics_and_wedges(straddle_notes, lay_str)
    for w in w_str:
        w_end_g = lay_str.starts[w.end_measure] + w.end_div
        assert w_end_g <= 276  # Never crosses [276, 300) straddling barline 288!

    # 6. Astra P2 regression: custom relaxed treble_min_pitch=60 / bass_max_pitch=60 MUST NOT relax
    #    the ottava bridge's A4 (69) / D3 (50) legibility limits!
    c4_gap_notes: List[QuantizedNote] = []
    for b in range(4):
        rh_b = [(float(i), 1.0, 60 if (b == 1 and i == 2) else 96 + (i % 2), 80) for i in range(4)]
        lh_b = [(float(i), 1.0, 55 if (b == 1 and i == 2) else 26 + (i % 2), 80) for i in range(4)]
        c4_gap_notes.extend(_bar_notes(b, rh_b, lh_b))
    lay_c4 = _build_measure_layout(ScoreResult(_simple_grid(4), 0, "major", c4_gap_notes, []))
    spans_custom = estimate_ottava_spans(
        c4_gap_notes,
        {1: [(0, 4, "treble")], 2: [(0, 4, "bass")]},
        lay_c4,
        treble_min_pitch=60,
        bass_max_pitch=60,
    )
    assert len([sp for sp in spans_custom if sp.staff == 1]) == 2
    assert len([sp for sp in spans_custom if sp.staff == 2]) == 2


def test_ottava_metre_change_span_and_min_quarters(tmp_path: Path) -> None:
    """Ottava handles chords spanning a 4/4 -> 6/8 metre change and enforces min_quarters uniformly across metres."""
    from scorer.ottava import _span_beats

    # Bar 1: 4/4 (0..4q), Bar 2: 6/8 (4..7q), Bar 3: 6/8 (7..10q)
    beats = [0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.0, 8.5, 10.0]
    g_mix = BeatGrid(
        beats_sec=beats,
        downbeats_sec=[0.0, 4.0, 7.0],
        downbeat_indices=[0, 4, 6],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=60.0,
    )
    notes_mix = [
        # Bar 1 low then beat 4 (q=3.0..5.5, crosses 4/4 -> 6/8 boundary!) high chord + bar 2..3 high run
        _qn("m1_a", 64, 0.0, 2.0, velocity=80, measure=1, bib=0.0, staff=1, voice=1),
        _qn("m1_b", 67, 2.0, 1.0, velocity=80, measure=1, bib=2.0, staff=1, voice=1),
        _qn("cross_1", 93, 3.0, 2.5, velocity=80, measure=1, bib=3.0, staff=1, voice=1),
        _qn("cross_2", 100, 3.0, 2.5, velocity=80, measure=1, bib=3.0, staff=1, voice=1),
        _qn("m2_b", 96, 5.5, 1.5, velocity=80, measure=2, bib=1.0, staff=1, voice=1),
        _qn("m3_a", 95, 7.0, 1.5, velocity=80, measure=3, bib=0.0, staff=1, voice=1),
        _qn("m3_b", 93, 8.5, 1.5, velocity=80, measure=3, bib=1.0, staff=1, voice=1),
        _qn("lh1", 48, 0.0, 4.0, velocity=70, measure=1, bib=0.0, staff=2, voice=1),
        _qn("lh2", 48, 4.0, 3.0, velocity=70, measure=2, bib=0.0, staff=2, voice=1),
        _qn("lh3", 48, 7.0, 3.0, velocity=70, measure=3, bib=0.0, staff=2, voice=1),
    ]
    res_mix = ScoreResult(
        g_mix,
        0,
        "major",
        notes_mix,
        [],
        metadata={"metre_segments": [(0, 1, TimeSignature(4, 4)), (1, 3, TimeSignature(6, 8))]},
    )
    lay_mix = _build_measure_layout(res_mix)
    # 24 divs in 4/4 (=1.0 beat) + 36 divs in 6/8 (=1.0 beat) -> exactly 2.0 metrical beats
    assert _span_beats(72, 132, lay_mix) == pytest.approx(2.0)
    spans_mix = estimate_ottava_spans(notes_mix, {1: [(0, 3, "treble")], 2: [(0, 3, "bass")]}, lay_mix)
    assert [(sp.staff, sp.shift_type, sp.start_measure, sp.start_div) for sp in spans_mix] == [
        (1, "down", 1, 72)
    ]

    px_mix = tmp_path / "ottava_metre_change.musicxml"
    export_musicxml(res_mix, px_mix)
    val_mix = validate_musicxml(px_mix)
    assert val_mix["valid"] is True
    assert val_mix["octave_shift_starts"] == val_mix["octave_shift_stops"] == 1

    # Equal-quarter high group after 4/4 -> 6/8 switch: 1.5 quarters (only 1.0 dotted-quarter beat in 6/8!)
    # still passes min_quarters=1.5 uniformly whereas old beat-based min_beats=1.5 dropped it.
    notes_eq_q = [
        _qn("eq1_0", 60, 0.0, 4.0, velocity=80, measure=1, bib=0.0, staff=1, voice=1),
        _qn("eq2_0", 96, 4.0, 0.375, velocity=80, measure=2, bib=0.0, staff=1, voice=1),
        _qn("eq2_1", 98, 4.375, 0.375, velocity=80, measure=2, bib=0.25, staff=1, voice=1),
        _qn("eq2_2", 100, 4.75, 0.375, velocity=80, measure=2, bib=0.5, staff=1, voice=1),
        _qn("eq2_3", 103, 5.125, 0.375, velocity=80, measure=2, bib=0.75, staff=1, voice=1),
        _qn("eq2_end", 64, 5.5, 4.5, velocity=80, measure=2, bib=1.0, staff=1, voice=1),
    ]
    lay_eq = _build_measure_layout(
        ScoreResult(
            g_mix,
            0,
            "major",
            notes_eq_q,
            [],
            metadata={"metre_segments": [(0, 1, TimeSignature(4, 4)), (1, 3, TimeSignature(6, 8))]},
        )
    )
    spans_eq = estimate_ottava_spans(
        notes_eq_q,
        {1: [(0, 3, "treble")], 2: [(0, 3, "bass")]},
        lay_eq,
        min_quarters=1.5,
        switch_cost=1.0,
    )
    assert len(spans_eq) == 1
    assert (spans_eq[0].start_measure, spans_eq[0].start_div, spans_eq[0].end_measure, spans_eq[0].end_div) == (2, 0, 2, 36)
    spans_eq_strict = estimate_ottava_spans(
        notes_eq_q,
        {1: [(0, 3, "treble")], 2: [(0, 3, "bass")]},
        lay_eq,
        min_quarters=2.0,
        switch_cost=1.0,
    )
    assert spans_eq_strict == []

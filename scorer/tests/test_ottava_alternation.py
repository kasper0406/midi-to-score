"""Octave brackets over register alternation: identical figures must be written identically.

The opening of a transcribed La Campanella (6/8) plays the same figure twice: three eighth-note
D#4+D#5 octaves (D#5 on the upper staff), then three D#6+D#7 octaves. v0.4.3 started an 8va at the
first high octave and carried it on, so the second statement's D#5s were written D#4 while the
first statement's were written D#5. These tests pin the written (displayed) pitch of every attack.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from scorer.musicxml import _build_measure_layout, build_musicxml_tree, export_musicxml, validate_musicxml
from scorer.ottava import (
    _StaffNote,
    _attack_register_class,
    _register_alternation_cuts,
    estimate_ottava_spans,
)
from scorer.tests.test_dynamics_ottava import _qn, _simple_grid
from scorer.types import QuantizedNote, ScoreResult, TimeSignature

_STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Sharp-key spelling (G# minor) of the La Campanella excerpt
_SHARP_SPELLING = {0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("D", 1), 4: ("E", 0), 5: ("E", 1), 6: ("F", 1),
                   7: ("F", 2), 8: ("G", 1), 9: ("A", 0), 10: ("A", 1), 11: ("B", 0)}

# Bars 1-6 of the transcribed La Campanella result (midi-to-score v0.4.3 on the app's recording):
# (onset in sixteenths, duration in sixteenths, MIDI pitch, staff, voice). Bars 1-2: the two
# statements of the opening figure; bar 3: faster alternation; bars 5-6: a repeated D#7 above an
# inner line (B5, G#5, G5, A#5, D#5) that a sustained 8va must keep covering.
_CAMPANELLA_BARS_1_6: Tuple[Tuple[int, int, int, int, int], ...] = (
    (2, 2, 75, 1, 1), (2, 2, 63, 2, 1), (4, 2, 75, 1, 1), (4, 2, 63, 2, 1), (6, 2, 75, 1, 1), (6, 2, 63, 2, 1),
    (8, 2, 87, 1, 1), (8, 2, 99, 1, 1), (10, 2, 87, 1, 1), (10, 2, 99, 1, 1), (12, 2, 87, 1, 1), (12, 2, 99, 1, 1),
    (14, 2, 75, 1, 2), (14, 2, 63, 2, 1), (16, 2, 75, 1, 2), (16, 2, 63, 2, 1), (18, 2, 75, 1, 2), (18, 2, 63, 2, 1),
    (20, 2, 87, 1, 1), (20, 2, 99, 1, 1), (22, 2, 87, 1, 1), (22, 2, 99, 1, 1), (24, 2, 87, 1, 1), (24, 2, 99, 1, 1),
    (26, 2, 75, 1, 2), (26, 2, 63, 2, 1), (28, 2, 87, 1, 1), (28, 2, 99, 1, 1), (30, 2, 87, 1, 1), (30, 2, 99, 1, 1),
    (32, 2, 75, 1, 2), (32, 2, 63, 2, 1), (34, 2, 87, 1, 1), (34, 2, 99, 1, 1), (36, 2, 87, 1, 1), (36, 2, 99, 1, 1),
    (46, 2, 75, 1, 1), (46, 2, 87, 1, 1), (48, 1, 87, 1, 1), (49, 1, 99, 1, 1), (50, 1, 87, 1, 1), (51, 1, 99, 1, 1),
    (52, 2, 85, 1, 1), (54, 2, 83, 1, 1), (54, 1, 99, 1, 1), (54, 2, 56, 2, 1), (54, 2, 63, 2, 1), (54, 2, 71, 2, 1),
    (55, 1, 99, 1, 1), (56, 2, 83, 1, 1), (58, 1, 99, 1, 1), (58, 2, 82, 2, 2), (60, 1, 80, 1, 1), (60, 1, 99, 1, 1),
    (60, 2, 59, 2, 1), (60, 2, 68, 2, 1), (60, 2, 75, 2, 1), (61, 1, 99, 1, 1), (62, 2, 79, 1, 1), (64, 1, 99, 1, 1),
    (64, 2, 80, 2, 2), (66, 2, 82, 1, 1), (66, 1, 99, 1, 1), (66, 2, 63, 2, 1), (66, 2, 70, 2, 1), (66, 2, 79, 2, 1),
    (67, 1, 99, 1, 1), (68, 2, 75, 1, 1), (70, 1, 99, 1, 1), (70, 1, 75, 2, 2),
)


def _campanella_notes() -> List[QuantizedNote]:
    notes: List[QuantizedNote] = []
    for k, (on16, d16, pitch, staff, voice) in enumerate(_CAMPANELLA_BARS_1_6):
        q = on16 / 4.0
        step, alter = _SHARP_SPELLING[pitch % 12]
        octave = (pitch - _STEP_PC[step] - alter) // 12 - 1
        notes.append(
            _qn(f"c{k}", pitch, q, d16 / 4.0, measure=int(q // 3.0) + 1, bib=q % 3.0, staff=staff, voice=voice,
                step=step, alter=alter, octave=octave)
        )
    return notes


def _campanella_result(notes: Optional[List[QuantizedNote]] = None) -> ScoreResult:
    return ScoreResult(
        _simple_grid(6, ts=TimeSignature(6, 8)), 5, "minor", _campanella_notes() if notes is None else notes, [],
        title="La Campanella opening",
    )


def _notes_from(spec: Sequence[Tuple[float, float, Sequence[int], int]], *, qpb: float = 4.0) -> List[QuantizedNote]:
    """Notes from `(onset_quarter, duration_quarter, pitches, staff)` rows (bars of `qpb` quarters)."""
    out: List[QuantizedNote] = []
    for k, (on_q, dur_q, pitches, staff) in enumerate(spec):
        for j, p in enumerate(pitches):
            out.append(_qn(f"s{k}_{j}", p, on_q, dur_q, measure=int(on_q // qpb) + 1, bib=on_q % qpb, staff=staff))
    return out


# --- MusicXML oracle: what the player sees ---------------------------------------------------


def _displayed_attacks(root: ET.Element) -> List[Tuple[int, int, int, int, int]]:
    """Every pitched non-grace note as `(staff, absolute onset div, sounding MIDI, displayed MIDI, measure index)`.

    `<pitch>` is the sounding pitch; inside `<octave-shift type="down">` (8va) the note is displayed
    an octave lower, inside `type="up"` (8vb) an octave higher. A note is inside a bracket when its
    onset lies in [start direction position, stop direction position) on the same staff. Every
    bracket must be an octave (`size="8"`). Continuations of tied notes are not attacks.
    """
    part = root.find("part")
    assert part is not None
    raw: List[Tuple[int, int, int, int]] = []
    spans: List[Tuple[int, int, int, int]] = []
    open_: Dict[Tuple[int, str], Tuple[int, int]] = {}
    m_start = 0
    for m_idx, meas in enumerate(part.findall("measure")):
        pos = 0
        max_pos = 0
        last_on = 0
        for el in meas:
            if el.tag == "backup":
                pos -= int(el.findtext("duration"))
            elif el.tag == "forward":
                pos += int(el.findtext("duration"))
                max_pos = max(max_pos, pos)
            elif el.tag == "direction":
                staff = int(el.findtext("staff", "1"))
                off = el.find("offset")
                at = m_start + pos + (int(off.text) if off is not None else 0)
                for os_el in el.iter("octave-shift"):
                    key = (staff, os_el.get("number", "1"))
                    if os_el.get("type") in ("down", "up"):
                        assert os_el.get("size") == "8"
                        open_[key] = (at, 1 if os_el.get("type") == "down" else -1)
                    else:
                        start, shift = open_.pop(key)
                        spans.append((staff, start, at, shift))
            elif el.tag == "note":
                is_chord = el.find("chord") is not None
                is_grace = el.find("grace") is not None
                on = last_on if is_chord else pos
                pitch = el.find("pitch")
                tie_stop = any(t.get("type") == "stop" for t in el.findall("tie"))
                if pitch is not None and not is_grace and not tie_stop:
                    alter = el.findtext("pitch/alter")
                    midi = (12 * (int(pitch.findtext("octave")) + 1) + _STEP_PC[pitch.findtext("step")]
                            + (int(float(alter)) if alter else 0))
                    raw.append((int(el.findtext("staff", "1")), m_start + on, midi, m_idx))
                if not is_chord:
                    last_on = pos
                    if not is_grace:
                        pos += int(el.findtext("duration", "0"))
                        max_pos = max(max_pos, pos)
        m_start += max_pos
    assert not open_, "unbalanced octave-shift directions"
    out = []
    for staff, on, midi, m_idx in raw:
        shift = next((sh for st, a, b, sh in spans if st == staff and a <= on < b), 0)
        out.append((staff, on, midi, midi - 12 * shift, m_idx))
    return sorted(out)


def _attacks_by_onset(root: ET.Element, staff: int) -> List[Tuple[int, Tuple[Tuple[int, int], ...], int]]:
    """Per onset on `staff`: `(onset div, ((sounding, displayed), ...), measure index)`."""
    by_on: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    m_of: Dict[int, int] = {}
    for st, on, snd, disp, m_idx in _displayed_attacks(root):
        if st == staff:
            by_on[on].append((snd, disp))
            m_of[on] = m_idx
    return [(on, tuple(sorted(by_on[on])), m_of[on]) for on in sorted(by_on)]


def _repeated_figure_mismatches(root: ET.Element, *, k: int = 4, max_bars: int = 2) -> Tuple[int, int]:
    """Consistency metric: `(repeats, written_differently)`; see `_repeated_figures`."""
    repeats, different = _repeated_figures(root, k=k, max_bars=max_bars)
    return repeats, len(different)


def _repeated_figures(root: ET.Element, *, k: int = 4, max_bars: int = 2) -> Tuple[int, List[Tuple[int, int]]]:
    """Consistency metric: the number of repeats and the `(staff, onset)` of those written differently.

    Per staff, every run of `k` consecutive attacks is a figure. A later figure with the same sounding
    pitches attack by attack and the same inter-onset intervals, starting after the earlier one ends
    and at most `max_bars` bars later, is a repeat. It is written differently when its displayed
    pitches differ from those of every matching earlier figure (so it counts the first appearance of
    each new rendering; the tests assert the written pitches directly as well).
    """
    repeats = 0
    different: List[Tuple[int, int]] = []
    for staff in (1, 2):
        seq = _attacks_by_onset(root, staff)
        figs = []
        for i in range(len(seq) - k + 1):
            w = seq[i:i + k]
            sounding = tuple(tuple(s for s, _d in a[1]) for a in w)
            displayed = tuple(tuple(d for _s, d in a[1]) for a in w)
            iois = tuple(w[j + 1][0] - w[j][0] for j in range(k - 1))
            figs.append(((sounding, iois), displayed, w[0][0], w[-1][0], w[0][2]))
        for j, (key_j, disp_j, start_j, _end_j, m_j) in enumerate(figs):
            earlier = [f for f in figs[:j] if f[0] == key_j and f[3] < start_j and m_j - f[4] <= max_bars]
            if earlier:
                repeats += 1
                if all(f[1] != disp_j for f in earlier):
                    different.append((staff, start_j))
    return repeats, different


def _diat(p: int) -> int:
    """Diatonic step (C4 = 28) of the default (sharp) spelling of MIDI pitch `p`."""
    return (p // 12 - 1) * 7 + "CDEFGAB".index("CCDDEFFGGAAB"[p % 12])


def _crossing_free(staff_notes: Sequence[_StaffNote], total_start: int, total_divs: int) -> List[int]:
    """Candidate breakpoints (bounds, note on/offs, bar lines every 96 divisions) no note sounds across."""
    cand = {total_start, total_divs} | set(range(total_start, total_divs, 96))
    cand |= {n.on_d for n in staff_notes} | {n.end_d for n in staff_notes}
    return sorted(t for t in cand if t <= total_start or t >= total_divs
                  or not any(n.on_d < t < n.end_d for n in staff_notes))


def _tree_root(res: ScoreResult, **kwargs) -> ET.Element:
    return build_musicxml_tree(res, auto_clefs=True, **kwargs).getroot()


# --- La Campanella opening -------------------------------------------------------------------


def _assert_campanella_engraving(root: ET.Element) -> None:
    staff1 = _attacks_by_onset(root, 1)
    # Statement 1: attacks at 12..72 divisions (quarter 0.5 .. 3.0); statement 2: 84..144 (3.5 .. 6.0).
    st1 = [a for a in staff1 if 12 <= a[0] <= 72]
    st2 = [a for a in staff1 if 84 <= a[0] <= 144]
    assert [a[0] for a in st1] == [12, 24, 36, 48, 60, 72]
    assert [a[0] for a in st2] == [84, 96, 108, 120, 132, 144]
    # Both statements loco and identical: D#5 three times, then D#6+D#7 three times.
    assert [a[1] for a in st1] == [((75, 75),)] * 3 + [((87, 87), (99, 99))] * 3
    assert [a[1] for a in st2] == [a[1] for a in st1]
    # Staff 2 D#4s are loco in both statements.
    staff2 = _attacks_by_onset(root, 2)
    assert [a[1] for a in staff2 if a[0] < 156] == [((63, 63),)] * 6

    # The sustained texture of bars 5-6 (D#7 repeated above an inner line) stays under one 8va: every
    # staff-1 attack there, including the single G5 and D#5 inner notes, is displayed an octave lower.
    texture = [a for a in staff1 if 288 <= a[0] < 432]
    assert len(texture) == 17
    assert all(d == s - 12 for _on, pairs, _m in texture for s, d in pairs)
    shifts = root.findall(".//octave-shift")
    assert [s.get("type") for s in shifts] == ["down", "stop"]

    # The bracket starts after the alternation: the bar-3 D#6+D#7 at 168 divisions is its first attack.
    first_bracketed = next(a for a in staff1 if any(d != s for s, d in a[1]))
    assert first_bracketed[0] == 168

    reps, diff = _repeated_figure_mismatches(root)
    assert reps >= 3 and diff == 0


def test_campanella_opening_statements_are_written_identically(tmp_path: Path) -> None:
    res = _campanella_result()
    xml_path = tmp_path / "campanella_opening.musicxml"
    export_musicxml(res, xml_path, auto_clefs=True)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True and val["directions_dtd_valid"] is True
    _assert_campanella_engraving(ET.parse(str(xml_path)).getroot())


def test_campanella_alternation_cuts_and_spans() -> None:
    notes = _campanella_notes()
    res = _campanella_result(notes)
    lay = _build_measure_layout(res)
    clefs = {1: [(0, 6, "treble")], 2: [(0, 6, "treble")]}
    spans = estimate_ottava_spans(notes, clefs, lay)
    assert [(sp.staff, sp.shift_type, sp.start_measure, sp.start_div) for sp in spans] == [(1, "down", 3, 24)]

    staff1 = sorted(
        (_StaffNote(on_d=int(round(n.onset_quarter * 24)), end_d=int(round((n.onset_quarter + n.duration_quarter) * 24)),
                    pitch=n.pitch, diatonic=n.octave * 7 + "CDEFGAB".index(n.step))
         for n in notes if n.staff == 1),
        key=lambda n: (n.on_d, n.end_d, n.pitch),
    )
    clef_by_m = {m: "treble" for m in range(1, 7)}
    cuts = _register_alternation_cuts(staff1, [], _crossing_free(staff1, 0, 432), clef_by_m, "treble", lay, 0, 432, 72, 48)
    # Group starts of both statements and the end of the second high group (bar 3, 12 divisions in).
    assert cuts == [12, 48, 84, 120, 156]


@pytest.mark.parametrize("mode", [None, "clean", "easy"])
def test_campanella_opening_consistent_in_every_simplify_mode_and_order(mode: Optional[str]) -> None:
    kwargs = {} if mode is None else {"simplify": mode}
    ref = ET.tostring(_tree_root(_campanella_result(), **kwargs), encoding="unicode")
    _assert_campanella_engraving(ET.fromstring(ref))
    rng = random.Random(7)
    for _ in range(3):
        shuffled = _campanella_notes()
        rng.shuffle(shuffled)
        assert ET.tostring(_tree_root(_campanella_result(shuffled), **kwargs), encoding="unicode") == ref


# --- Synthetic alternations ------------------------------------------------------------------

_LOW8 = [76]          # E5: inside the treble staff
_HIGH8 = [84, 96]     # C6+C7: two and five ledger lines loco
_LOW8B = [43]         # G2: bottom line of the bass staff
_HIGH8B = [24, 36]    # C1+C2: below the bass staff


def _alternation_then_sustained(
    low: Sequence[int], high: Sequence[int], staff: int, *, separated: bool
) -> List[QuantizedNote]:
    """4/4: bars 1-2 alternate one beat of loco eighths and one beat of high eighths (four cycles);
    bars 3-4 stay high. With `separated`, bar 3 opens with one more loco beat before the high passage."""
    rows: List[Tuple[float, float, Sequence[int], int]] = []
    for beat in range(8):
        pitches = low if beat % 2 == 0 else high
        rows += [(beat * 1.0, 0.5, pitches, staff), (beat * 1.0 + 0.5, 0.5, pitches, staff)]
    for e in range(16):
        rows.append((8.0 + 0.5 * e, 0.5, low if (separated and e < 2) else high, staff))
    other = 2 if staff == 1 else 1
    rows += [(4.0 * b, 4.0, [48] if other == 2 else [72], other) for b in range(4)]
    return _notes_from(rows)


@pytest.mark.parametrize("separated", [True, False])
@pytest.mark.parametrize(
    "low,high,staff,shift",
    [(_LOW8, _HIGH8, 1, "down"), (_LOW8B, _HIGH8B, 2, "up")],
)
def test_register_alternation_is_loco_and_sustained_passage_keeps_its_bracket(
    low: Sequence[int], high: Sequence[int], staff: int, shift: str, separated: bool
) -> None:
    notes = _alternation_then_sustained(low, high, staff, separated=separated)
    res = ScoreResult(_simple_grid(4), 0, "major", notes, [], title="Alternation")
    root = _tree_root(res)
    attacks = _attacks_by_onset(root, staff)
    sign = 1 if shift == "down" else -1
    # Separated: all four cycles are complete and stay loco; the passage starts at bar 3 beat 2.
    # Run on: the fourth high group runs into the high passage, so it is the passage's first beat and
    # the three complete cycles before it stay loco.
    first_bracketed = 9 * 24 if separated else 7 * 24
    loco = [a for a in attacks if a[0] < first_bracketed]
    bracketed = [a for a in attacks if a[0] >= first_bracketed]
    assert len(loco) + len(bracketed) == 32 and len(bracketed) == (14 if separated else 18)
    # Every complete statement of the alternation is written at sounding pitch (no bracket, no flicker).
    assert all(d == s for _on, pairs, _m in loco for s, d in pairs)
    # The sustained passage is under one bracket from its first attack to its last.
    assert all(d == s - 12 * sign for _on, pairs, _m in bracketed for s, d in pairs)
    assert [s.get("type") for s in root.findall(".//octave-shift")] == [shift, "stop"]
    reps, different = _repeated_figures(root)
    assert reps > 0
    # The only figures written differently from an earlier identical one are the two that run from
    # the last loco beat into the bracketed passage (its first high beat repeats an alternation group).
    assert different == [(staff, first_bracketed - 36), (staff, first_bracketed - 24)]


def test_long_high_groups_in_alternation_end_and_restart() -> None:
    """Each three-beat high group between one-beat loco groups gets its own bracket; loco groups stay loco."""
    rows: List[Tuple[float, float, Sequence[int], int]] = []
    for bar in range(3):
        q0 = 4.0 * bar
        rows += [(q0, 0.5, _LOW8, 1), (q0 + 0.5, 0.5, _LOW8, 1)]
        rows += [(q0 + 1.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(6)]
        rows.append((q0, 4.0, [48], 2))
    notes = _notes_from(rows)
    res = ScoreResult(_simple_grid(3), 0, "major", notes, [], title="End and restart")
    lay = _build_measure_layout(res)
    spans = estimate_ottava_spans(notes, {1: [(0, 3, "treble")], 2: [(0, 3, "bass")]}, lay)
    assert [(sp.start_measure, sp.start_div, sp.end_measure, sp.end_div) for sp in spans] == [
        (1, 24, 1, 96),
        (2, 24, 2, 96),
        (3, 24, 3, 96),
    ]
    root = _tree_root(res)
    attacks = _attacks_by_onset(root, 1)
    for _on, pairs, _m in attacks:
        for s, d in pairs:
            assert d == (s - 12 if s >= 84 else s)
    assert _repeated_figure_mismatches(root) == (_repeated_figure_mismatches(root)[0], 0)


def test_alternation_detector_leaves_other_textures_alone() -> None:
    def cuts_for(rows: Sequence[Tuple[float, float, Sequence[int]]], hard_cuts: Sequence[int] = ()) -> List[int]:
        sn = sorted(
            (_StaffNote(on_d=int(round(o * 24)), end_d=int(round((o + d) * 24)), pitch=p, diatonic=_diat(p))
             for o, d, ps in rows for p in ps),
            key=lambda n: (n.on_d, n.end_d, n.pitch),
        )
        safe = sorted(set(_crossing_free(sn, 0, total)) | set(hard_cuts))
        return _register_alternation_cuts(sn, list(hard_cuts), safe, clef_by_m, "treble", lay, 0, total, 72, 48)

    # Two bars of 4/4; the layout ends where the piece does.
    lay = _build_measure_layout(
        ScoreResult(_simple_grid(2), 0, "major", [_qn(f"x{b}", 48, 4.0 * b, 4.0, measure=b + 1, staff=2) for b in range(2)], [])
    )
    total = int(lay.total_divs)
    assert total == 192
    clef_by_m = {m: "treble" for m in range(1, 3)}

    # (a) Alternation by single eighths (groups shorter than one beat): not an alternation region.
    assert cuts_for([(0.5 * e, 0.5, _LOW8 if e % 2 == 0 else _HIGH8) for e in range(16)]) == []
    # (b) Second high group with a different rhythm (dotted): no matching cycle.
    rows_b = [(0.0, 0.5, _LOW8), (0.5, 0.5, _LOW8), (1.0, 0.5, _HIGH8), (1.5, 0.5, _HIGH8),
              (2.0, 0.5, _LOW8), (2.5, 0.5, _LOW8), (3.0, 0.75, _HIGH8), (3.75, 0.25, _HIGH8), (4.0, 1.0, _LOW8)]
    assert cuts_for(rows_b) == []
    # (c) Matching cycles but a held high note crosses a group boundary: deferred to the decoder.
    rows_c = [(0.0, 0.5, _LOW8), (0.5, 0.5, _LOW8), (1.0, 0.5, _HIGH8), (1.5, 1.0, _HIGH8),
              (2.0, 0.5, _LOW8), (2.5, 0.5, _LOW8), (3.0, 0.5, _HIGH8), (3.5, 0.5, _HIGH8), (4.0, 1.0, _LOW8)]
    assert cuts_for(rows_c) == []
    # (d) The same cycles without the held note are recognised, ending at the next attack.
    rows_d = [(0.0, 0.5, _LOW8), (0.5, 0.5, _LOW8), (1.0, 0.5, _HIGH8), (1.5, 0.5, _HIGH8),
              (2.0, 0.5, _LOW8), (2.5, 0.5, _LOW8), (3.0, 0.5, _HIGH8), (3.5, 0.5, _HIGH8), (4.0, 1.0, [79])]
    assert cuts_for(rows_d) == [0, 24, 48, 72, 96]
    # (e) High-then-loco order at the end of the piece: the last group ends with its longest note.
    rows_e = [(0.0, 0.5, _HIGH8), (0.5, 0.5, _HIGH8), (1.0, 0.5, _LOW8), (1.5, 0.5, _LOW8),
              (2.0, 0.5, _HIGH8), (2.5, 0.5, _HIGH8), (3.0, 0.5, _LOW8), (3.5, 0.5, _LOW8)]
    assert cuts_for(rows_e) == [0, 24, 48, 72, 96]
    # (f) An existing hard cut inside the alternation leaves fewer than four groups on each side.
    assert cuts_for(rows_e, hard_cuts=[48]) == []
    # (g) Groups followed by a rest: the trailing quarter rest of bar 1 does not make bar 1's high group
    # differ from bar 2's, which ends the piece (both last 48 divisions to their latest note-off).
    bar = [(0.0, 0.5, _LOW8), (0.5, 0.5, _LOW8)] + [(1.0 + 0.5 * e, 0.5, _HIGH8) for e in range(4)]
    rows_g = bar + [(4.0 + o, d, ps) for o, d, ps in bar]
    assert cuts_for(rows_g) == [0, 24, 96, 120, 168]
    # (h) A note held across the first register change makes only the windows that need that
    # boundary unusable; the later window of the same alternation still counts.
    pairs = [(b * 1.0 + 0.5 * e, 0.5, _LOW8 if b % 2 == 0 else _HIGH8) for b in range(8) for e in range(2)]
    rows_h = pairs + [(0.5, 1.0, [77])]
    assert cuts_for(rows_h) == [48, 72, 96, 120, 144, 168, 192]


def test_attack_register_class_matches_the_decoder_cell_score() -> None:
    from scorer.ottava import _ledger_lines

    for clef, lo, hi, shift in (("treble", 60, 110, -7), ("bass", 18, 62, 7)):
        for a in range(lo, hi):
            for b in range(a, min(hi, a + 25)):
                ps = [a] if a == b else [a, b]
                ds = [_diat(p) for p in ps]
                got = _attack_register_class(ps, ds, clef, 72, 48)
                ll_n = [_ledger_lines(d, clef) for d in ds]
                ll_o = [_ledger_lines(d + shift, clef) for d in ds]
                if max(ll_n) == 0:
                    assert got == 0
                    continue
                feasible = min(ps) >= 72 if clef == "treble" else max(ps) <= 48
                norm = 0.70 * max(ll_n) + 0.30 * sum(ll_n) / len(ll_n)
                ott = 0.70 * max(ll_o) + 0.30 * sum(ll_o) / len(ll_o) + 1.15
                if abs(norm - ott) > 1e-9:
                    assert got == (1 if feasible and ott < norm else -1), (clef, ps)


def test_attack_register_class_exact_tie_is_not_high() -> None:
    # Loco ledger lines [0, 1, 2, 2, 2, 2, 2, 2], bracketed [1, 0, 0, 0, 0, 0, 0, 0]: the two scores are
    # equal (1.8875), which floating point evaluates as 1.8875 vs 1.8874999999999997. Exact ties are -1.
    pitches = [72, 81, 84, 86, 84, 86, 84, 86]
    diats = [_diat(p) for p in pitches]
    assert diats == [35, 40, 42, 43, 42, 43, 42, 43]
    assert _attack_register_class(pitches, diats, "treble", 72, 48) == -1
    # One more ledger line on top makes the bracket strictly better.
    assert _attack_register_class(pitches + [88], diats + [_diat(88)], "treble", 72, 48) == 1


def _four_four(rows: Sequence[Tuple[float, float, Sequence[int], int]], bars: int) -> ET.Element:
    notes = _notes_from(list(rows) + [(4.0 * b, 4.0, [48], 2) for b in range(bars)])
    return _tree_root(ScoreResult(_simple_grid(bars), 0, "major", notes, [], title="Alternation"))


def _loco_before_and_bracketed_from(root: ET.Element, first_bracketed: int) -> None:
    attacks = _attacks_by_onset(root, 1)
    assert all(d == s for on, pairs, _m in attacks if on < first_bracketed for s, d in pairs)
    assert all(d == s - 12 for on, pairs, _m in attacks if on >= first_bracketed for s, d in pairs)
    assert [s.get("type") for s in root.findall(".//octave-shift")] == ["down", "stop"]


def test_exactly_two_cycles_then_a_rest_then_a_high_passage() -> None:
    # Bar 1: E5 E5 | C6+C7 x2 | E5 E5 | C6+C7 x2; bar 2 beat 1 rests; then high eighths to the end of bar 3.
    rows = [(b * 1.0 + 0.5 * e, 0.5, _LOW8 if b % 2 == 0 else _HIGH8, 1) for b in range(4) for e in range(2)]
    rows += [(5.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(14)]
    root = _four_four(rows, 3)
    _loco_before_and_bracketed_from(root, 5 * 24)
    assert _repeated_figure_mismatches(root)[1] == 0


def test_identical_bars_with_a_trailing_rest_then_a_high_passage() -> None:
    bar = [(0.0, 0.5, _LOW8, 1), (0.5, 0.5, _LOW8, 1)] + [(1.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(4)]
    rows = bar + [(4.0 + o, d, ps, st) for o, d, ps, st in bar]
    rows += [(9.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(14)]
    root = _four_four(rows, 4)
    _loco_before_and_bracketed_from(root, 9 * 24)
    # Bar 2 repeats bar 1 exactly as written; the only figures written differently are the passage's
    # opening four-attack runs of C6+C7, which bar 1's high group (loco) also plays.
    assert _repeated_figures(root)[1] == [(1, 216), (1, 228), (1, 240), (1, 252)]


def test_held_note_across_the_first_register_change() -> None:
    # Four one-beat E5 / C6+C7 pairs (bars 1-2) with an F5 held across the first change, then one loco
    # beat and a high passage (bars 3-4): the later pairs are still decided alone and stay loco.
    rows = [(b * 1.0 + 0.5 * e, 0.5, _LOW8 if b % 2 == 0 else _HIGH8, 1) for b in range(8) for e in range(2)]
    rows += [(0.5, 1.0, [77], 1)]
    rows += [(8.0 + 0.5 * e, 0.5, _LOW8 if e < 2 else _HIGH8, 1) for e in range(16)]
    root = _four_four(rows, 4)
    _loco_before_and_bracketed_from(root, 9 * 24)


def test_identical_bars_ending_with_a_short_rest_are_written_identically() -> None:
    # Two identical bars: six C6+C7 eighths, an E5 eighth, an eighth rest. Each high group gets its own
    # bracket; both E5s (the second ends the piece) stay loco.
    bar = [(0.5 * e, 0.5, _HIGH8, 1) for e in range(6)] + [(3.0, 0.5, _LOW8, 1)]
    root = _four_four(bar + [(4.0 + o, d, ps, st) for o, d, ps, st in bar], 2)
    attacks = _attacks_by_onset(root, 1)
    assert [on for on, _p, _m in attacks] == [0, 12, 24, 36, 48, 60, 72, 96, 108, 120, 132, 144, 156, 168]
    for _on, pairs, _m in attacks:
        for s, d in pairs:
            assert d == (s - 12 if s >= 84 else s)
    assert [s.get("type") for s in root.findall(".//octave-shift")] == ["down", "stop", "down", "stop"]


def test_a_distant_attack_does_not_split_a_sustained_bracket() -> None:
    # Three beats of C6+C7 eighths, an E5 quarter, three more beats of C6+C7: one 8va over all of it
    # (the E5 is bracketed too). A lone E5 much later must not pair up with the opening and cut it.
    rows = [(0.5 * e, 0.5, _HIGH8, 1) for e in range(6)] + [(3.0, 1.0, _LOW8, 1)]
    rows += [(4.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(6)]
    plain = _four_four(rows, 10)
    distant = _four_four(rows + [(36.0, 1.0, _LOW8, 1)], 10)
    for root in (plain, distant):
        assert [s.get("type") for s in root.findall(".//octave-shift")] == ["down", "stop"]
        assert all(d == s - 12 for on, pairs, _m in _attacks_by_onset(root, 1) if on < 168 for s, d in pairs)
    # The same E5 just after the passage, a different distance from the high group than the first one: no window.
    lay = _build_measure_layout(ScoreResult(_simple_grid(10), 0, "major", _notes_from(rows), []))
    for extra in (36.0, 7.5):
        sn = sorted(
            (_StaffNote(on_d=int(round(o * 24)), end_d=int(round((o + d) * 24)), pitch=p, diatonic=_diat(p))
             for o, d, ps, _st in rows + [(extra, 1.0, _LOW8, 1)] for p in ps),
            key=lambda n: (n.on_d, n.end_d, n.pitch),
        )
        total = int(lay.total_divs)
        assert _register_alternation_cuts(sn, [], _crossing_free(sn, 0, total), {m: "treble" for m in range(1, 11)},
                                          "treble", lay, 0, total, 72, 48) == []


def test_grace_notes_at_alternation_cuts_sit_on_the_side_of_their_group() -> None:
    """A grace note before a high group's first attack is inside its bracket; one before a loco group is after the stop."""
    rows: List[Tuple[float, float, Sequence[int], int]] = []
    for bar in range(3):
        q0 = 4.0 * bar
        rows += [(q0, 0.5, _LOW8, 1), (q0 + 0.5, 0.5, _LOW8, 1)]
        rows += [(q0 + 1.0 + 0.5 * e, 0.5, _HIGH8, 1) for e in range(6)]
        rows.append((q0, 4.0, [48], 2))
    notes = _notes_from(rows)
    notes.append(_qn("g_hi", 98, 5.0, 0.0, measure=2, bib=1.0, is_grace=True))
    notes.append(_qn("g_lo", 74, 8.0, 0.0, measure=3, bib=0.0, is_grace=True))
    root = _tree_root(ScoreResult(_simple_grid(3), 0, "major", notes, [], title="Graces"))
    seen = []
    for meas in root.iter("measure"):
        cur = 0
        for el in meas:
            if el.tag == "backup":
                cur -= int(el.findtext("duration", "0"))
            elif el.tag == "forward":
                cur += int(el.findtext("duration", "0"))
            elif el.tag == "direction" and el.find(".//octave-shift") is not None:
                seen.append((meas.get("number"), cur, "ottava", el.find(".//octave-shift").get("type")))
            elif el.tag == "note" and el.find("chord") is None:
                if el.findtext("staff") == "1" and el.find("grace") is not None:
                    seen.append((meas.get("number"), cur, "grace", el.findtext("pitch/step") + el.findtext("pitch/octave")))
                cur += int(el.findtext("duration", "0"))
    assert seen == [
        ("1", 24, "ottava", "down"), ("1", 96, "ottava", "stop"),
        ("2", 24, "ottava", "down"), ("2", 24, "grace", "D7"), ("2", 96, "ottava", "stop"),
        ("3", 0, "grace", "D5"), ("3", 24, "ottava", "down"), ("3", 96, "ottava", "stop"),
    ]


_D7 = [98]
# Five D7 eighths and an E5 quarter, a quarter rest, then the same figure again (ending on the last beat).
_FIGURE_THEN_REST = (
    [(0.5 * e, 0.5, _D7, 1) for e in range(5)] + [(2.5, 1.0, _LOW8, 1)]
    + [(4.5 + 0.5 * e, 0.5, _D7, 1) for e in range(5)] + [(7.0, 1.0, _LOW8, 1)]
)
# Four D7 eighths and an E5 half; then four D7 eighths and an E5 sixteenth followed by rests.
_HALF_THEN_SIXTEENTH = (
    [(0.5 * e, 0.5, _D7, 1) for e in range(4)] + [(2.0, 2.0, _LOW8, 1)]
    + [(4.0 + 0.5 * e, 0.5, _D7, 1) for e in range(4)] + [(6.0, 0.25, _LOW8, 1)]
)


def _e5_displayed(root: ET.Element) -> List[int]:
    return [pairs[0][1] for _on, pairs, _m in _attacks_by_onset(root, 1) if pairs[0][0] == 76]


@pytest.mark.parametrize("bars", [2, 3])
def test_a_repeat_ending_on_the_final_barline_is_still_a_repeat(bars: int) -> None:
    # The end of the score is not an onset: the second figure ends a beat before the first one's slot
    # would, yet it sounds the same, so both E5s are written alike (with or without a bass-only bar after).
    root = _four_four(_FIGURE_THEN_REST, bars)
    assert _e5_displayed(root) == [76, 76]
    assert [s.get("type") for s in root.findall(".//octave-shift")] == ["down", "stop", "down", "stop"]


@pytest.mark.parametrize("bars", [2, 3])
def test_the_final_barline_does_not_make_a_different_figure_a_repeat(bars: int) -> None:
    # An E5 half and an E5 sixteenth are not the same group even though the score ends where the
    # half would: the sustained 8va over bars 1-2 stays one bracket, as without the rule.
    root = _four_four(_HALF_THEN_SIXTEENTH, bars)
    assert [s.get("type") for s in root.findall(".//octave-shift")] == ["down", "stop"]
    attacks = _attacks_by_onset(root, 1)
    assert all(d == s - 12 for on, pairs, _m in attacks if on < 144 for s, d in pairs)


@pytest.mark.parametrize("stretch_end", ["blocked", "clef"])
def test_stretch_ends_inside_the_score_are_not_onsets(stretch_end: str) -> None:
    # The same two figures followed (after a repeat barline, or a change to the bass clef) by a third
    # bar of staff-1 notes: the matches are exactly those at the end of the score.
    for rows, expected in (
        (_FIGURE_THEN_REST, [(1, 0, 1, 60), (2, 12, 2, 72)]),
        (_HALF_THEN_SIXTEENTH, [(1, 0, 2, 48)]),
    ):
        bar3 = [(8.0, 0.5, [52], 1), (8.5, 0.5, [55], 1), (9.0, 3.0, [48], 1)]
        notes = _notes_from(list(rows) + bar3 + [(4.0 * b, 4.0, [48], 2) for b in range(3)])
        lay = _build_measure_layout(ScoreResult(_simple_grid(3), 0, "major", notes, []))
        if stretch_end == "blocked":
            spans = estimate_ottava_spans(notes, {1: [(0, 3, "treble")], 2: [(0, 3, "bass")]}, lay,
                                          blocked_boundary_divs=[192])
        else:
            spans = estimate_ottava_spans(notes, {1: [(0, 2, "treble"), (2, 3, "bass")], 2: [(0, 3, "bass")]}, lay)
        assert [(sp.start_measure, sp.start_div, sp.end_measure, sp.end_div) for sp in spans] == expected


def _spans(
    rows: Sequence[Tuple[float, float, Sequence[int], int]],
    bars: int,
    *,
    metadata: Optional[Dict[str, object]] = None,
    **kwargs,
) -> List[Tuple[int, int, int, int]]:
    notes = _notes_from(rows)
    lay = _build_measure_layout(ScoreResult(_simple_grid(bars), 0, "major", notes, [], metadata=metadata or {}))
    clefs = {1: [(0, bars, "treble")], 2: [(0, bars, "bass")]}
    return [
        (sp.start_measure, sp.start_div, sp.end_measure, sp.end_div)
        for sp in estimate_ottava_spans(notes, clefs, lay, **kwargs)
    ]


@pytest.mark.parametrize("staff", [1, 2])
def test_a_shorter_restatement_is_not_a_repeat(staff: int) -> None:
    # E5 quarter, three D7 eighths, E5 sixteenth (then three sixteenths' rest), three D7 eighths; on
    # the bass staff G2 and C1. The two low groups attack alike but do not sound alike, so this is no
    # repeated figure and the single bracket over both high runs stays (as without the rule).
    low, high, other = ([76], [98], [48]) if staff == 1 else ([43], [24], [60])
    rows = (
        [(0.0, 1.0, low, staff)] + [(1.0 + 0.5 * e, 0.5, high, staff) for e in range(3)]
        + [(2.5, 0.25, low, staff)] + [(3.5 + 0.5 * e, 0.5, high, staff) for e in range(3)]
        + [(4.0 * b, 4.0, other, 3 - staff) for b in range(2)]
    )
    assert _spans(rows, 2) == [(1, 24, 2, 24)]


@pytest.mark.parametrize("blocked", [[], [192]])
def test_a_note_held_across_a_stretch_end_keeps_its_length(blocked: List[int]) -> None:
    # From beat 3: four D7 eighths, an E5 quarter, four D7 eighths, an E5 half. The last E5 is held
    # across a repeat barline at quarter 8 in one variant: it still sounds a half, not a quarter, so it
    # is no restatement of the first E5 and the earlier 8va is the same with or without the barline.
    rows = (
        [(2.0 + 0.5 * e, 0.5, _D7, 1) for e in range(4)] + [(4.0, 1.0, _LOW8, 1)]
        + [(5.0 + 0.5 * e, 0.5, _D7, 1) for e in range(4)] + [(7.0, 2.0, _LOW8, 1)]
        + [(4.0 * b, 4.0, [48], 2) for b in range(3)]
    )
    assert _spans(rows, 3, blocked_boundary_divs=blocked) == [(1, 48, 2, 72)]


def test_the_last_slot_must_last_a_beat_in_its_own_metre() -> None:
    # A 4/4 bar of three D7 eighths, an E5 quarter, three D7 eighths; then 2/2: an E5 quarter (half a
    # beat) and fourteen D7 eighths. The fourth group's slot is too short to count as a restatement,
    # so the 8va covers all three high runs, as without the rule.
    rows = (
        [(0.5 * e, 0.5, _D7, 1) for e in range(3)] + [(1.5, 1.0, _LOW8, 1)]
        + [(2.5 + 0.5 * e, 0.5, _D7, 1) for e in range(3)] + [(4.0, 1.0, _LOW8, 1)]
        + [(5.0 + 0.5 * e, 0.5, _D7, 1) for e in range(14)]
        + [(4.0 * b, 4.0, [48], 2) for b in range(3)]
    )
    metre = {"metre_segments": [(0, 1, TimeSignature(4, 4)), (1, 3, TimeSignature(2, 2))]}
    assert _spans(rows, 3, metadata=metre) == [(1, 0, 3, 96)]


def test_an_empty_staff_with_no_note_minimum() -> None:
    assert _spans([(0.0, 1.0, _LOW8, 1)], 1, min_notes=0) == []

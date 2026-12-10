"""Clean grand-staff MusicXML 3.1 exporter with exact bar-duration, tie, and pedal invariants."""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .dynamics import DynamicEvent, WedgeEvent, estimate_dynamics_and_wedges
from .ornaments import RolledChordConfig, detect_rolled_chords
from .ottava import OttavaSpan, estimate_ottava_spans
from .pitch import resolve_chord_augmented_unison_spellings
from .quantize import DIVISIONS_PER_QUARTER
from .simplify import SimplifyConfig, simplify_score_result
from .types import QuantizedNote, ScoreResult, TimeSignature

if TYPE_CHECKING:
    from .repeats import RepeatConfig

_SHARP_ORDER: Tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: Tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")
_ALTER_TO_ACCIDENTAL: Dict[int, str] = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}
_STEP_TO_DIATONIC: Dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}
_STEP_TO_PC: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_PC_TO_DEFAULT_SPELLING: Tuple[Tuple[str, int], ...] = (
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
_CLEF_XML_SPEC: Dict[str, Tuple[str, str]] = {
    "treble": ("G", "2"),
    "bass": ("F", "4"),
}
_DEFAULT_STAFF_CLEF: Dict[int, str] = {1: "treble", 2: "bass"}
# Staff bottom/top line diatonic steps (C4 = 28):
# Treble (G2): E4(30)..F5(38); Bass (F4): G2(18)..A3(26)
_CLEF_LINE_BOUNDS: Dict[str, Tuple[int, int]] = {
    "treble": (30, 38),
    "bass": (18, 26),
}
# MusicXML 3.1 DTD sequence for <!ELEMENT attributes ...>: (rank, allow_multiple)
_ATTRIBUTES_DTD_ORDER: Dict[str, Tuple[int, bool]] = {
    "footnote": (0, False),
    "level": (1, False),
    "divisions": (2, False),
    "key": (3, True),
    "time": (4, True),
    "staves": (5, False),
    "part-symbol": (6, False),
    "instruments": (7, False),
    "clef": (8, True),
    "staff-details": (9, True),
    "transpose": (10, True),
    "directive": (11, True),
    "measure-style": (12, True),
}


def _resolve_note_spelling(
    pitch: int,
    step: object,
    alter: object,
    octave: object,
) -> Tuple[str, int, int]:
    """Return `(step, alter, octave)` trusting spelled fields only when they reconstruct `pitch`."""
    p = int(pitch)
    if (
        isinstance(step, str)
        and step in _STEP_TO_PC
        and isinstance(alter, int)
        and not isinstance(alter, bool)
        and -2 <= alter <= 2
        and isinstance(octave, int)
        and not isinstance(octave, bool)
    ):
        if 12 * (octave + 1) + _STEP_TO_PC[step] + alter == p:
            return step, int(alter), int(octave)
    def_step, def_alter = _PC_TO_DEFAULT_SPELLING[p % 12]
    def_octave = (p // 12) - 1
    return def_step, def_alter, def_octave


def _diatonic_step(step: str, octave: int) -> int:
    """Return absolute diatonic step index where C4 = 28, E4 = 30, F5 = 38, G2 = 18, A3 = 26."""
    return int(octave) * 7 + _STEP_TO_DIATONIC[step]


def _ledger_lines(diatonic: int, clef: str) -> int:
    """Return exact diatonic ledger-line count for `diatonic` in `'treble'` or `'bass'` clef."""
    bottom, top = _CLEF_LINE_BOUNDS[clef]
    if diatonic > top:
        return (diatonic - top) // 2
    if diatonic < bottom:
        return (bottom - diatonic) // 2
    return 0


def _sweepline_interval_costs(
    intervals: Sequence[Tuple[int, int, int, int]],
    denom: float,
) -> Tuple[float, float]:
    """Compute duration-normalized `(treble_cost, bass_cost)` over `(s, e, pitch, diatonic)` intervals."""
    if not intervals or denom <= 0.0:
        return 0.0, 0.0
    events: List[Tuple[int, int, Tuple[int, int]]] = []
    for s, e, pitch, d in intervals:
        if e > s:
            key = (pitch, d)
            events.append((s, 1, key))
            events.append((e, -1, key))
    if not events:
        return 0.0, 0.0
    events.sort(key=lambda ev: ev[0])

    active: Dict[Tuple[int, int], int] = {}
    cost_t = 0.0
    cost_b = 0.0
    idx = 0
    n_ev = len(events)
    t_prev = events[0][0]
    while idx < n_ev:
        t_cur = events[idx][0]
        if t_cur > t_prev and active:
            w = float(t_cur - t_prev) / denom
            inv_n = 1.0 / float(len(active))
            cost_t += w * inv_n * sum(_ledger_lines(d, "treble") for _, d in active)
            cost_b += w * inv_n * sum(_ledger_lines(d, "bass") for _, d in active)
        while idx < n_ev and events[idx][0] == t_cur:
            _, delta, key = events[idx]
            nxt = active.get(key, 0) + delta
            if nxt <= 0:
                active.pop(key, None)
            else:
                active[key] = nxt
            idx += 1
        t_prev = t_cur
    return cost_t, cost_b


def _append_clef_element(attrs: ET.Element, staff: int, clef_name: str) -> None:
    """Append `<clef number="k"><sign>...</sign><line>...</line></clef>` to `<attributes>`."""
    sign, line = _CLEF_XML_SPEC[clef_name]
    c_el = ET.SubElement(attrs, "clef", number=str(int(staff)))
    ET.SubElement(c_el, "sign").text = sign
    ET.SubElement(c_el, "line").text = line


_CLEF_CHILD_DTD_RANK: Dict[str, int] = {
    "sign": 0,
    "line": 1,
    "clef-octave-change": 2,
}


def _validate_attributes_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD child order and cardinalities for `<attributes>` and `<clef>`."""
    for attrs in root.findall(".//measure/attributes"):
        last_rank = -1
        seen_singletons: set[str] = set()
        for child in attrs:
            spec = _ATTRIBUTES_DTD_ORDER.get(child.tag)
            if spec is None:
                return False
            rank, allow_multiple = spec
            if rank < last_rank:
                return False
            if not allow_multiple:
                if child.tag in seen_singletons:
                    return False
                seen_singletons.add(child.tag)
            if child.tag == "clef":
                clef_children = list(child)
                if not clef_children or clef_children[0].tag != "sign" or not (clef_children[0].text or "").strip():
                    return False
                prev_clef_rank = -1
                for sub in clef_children:
                    sub_rank = _CLEF_CHILD_DTD_RANK.get(sub.tag)
                    if sub_rank is None or sub_rank <= prev_clef_rank:
                        return False
                    prev_clef_rank = sub_rank
            last_rank = rank
    return True


_NOTE_CHILD_DTD_RANK: Dict[str, int] = {
    "grace": 0,
    "cue": 0,
    "chord": 1,
    "pitch": 2,
    "unpitched": 2,
    "rest": 2,
    "duration": 3,
    "tie": 4,
    "instrument": 5,
    "footnote": 6,
    "level": 7,
    "voice": 8,
    "type": 9,
    "dot": 10,
    "accidental": 11,
    "time-modification": 12,
    "stem": 13,
    "notehead": 14,
    "notehead-text": 15,
    "staff": 16,
    "beam": 17,
    "notations": 18,
    "lyric": 19,
    "play": 20,
}


_NOTATIONS_CHOICE_TAGS: frozenset[str] = frozenset(
    {
        "tied",
        "slur",
        "tuplet",
        "glissando",
        "slide",
        "ornaments",
        "technical",
        "articulations",
        "dynamics",
        "fermata",
        "arpeggiate",
        "non-arpeggiate",
        "accidental-mark",
        "other-notation",
    }
)


def _validate_notes_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD invariants & child element ordering for `<note>` and `<notations>` elements."""
    for note_el in root.findall(".//measure/note"):
        children = list(note_el)
        if not children:
            return False
        tags = [c.tag for c in children]
        has_grace = "grace" in tags
        has_duration = "duration" in tags
        has_rest = "rest" in tags
        if has_grace:
            # Per MusicXML 3.1 DTD: <grace> MUST come first and MUST NOT have <duration> or <rest>
            if tags[0] != "grace" or has_duration or has_rest:
                return False
            if "chord" in tags and tags[1] != "chord":
                return False
        else:
            if not has_duration:
                return False
        prev_rank = -1
        for tag in tags:
            rank = _NOTE_CHILD_DTD_RANK.get(tag)
            if rank is None or rank < prev_rank:
                return False
            prev_rank = rank
        for not_el in note_el.findall("notations"):
            seen_footnote = False
            seen_level = False
            in_choice = False
            for sub in not_el:
                stag = sub.tag
                if stag == "footnote":
                    if seen_footnote or seen_level or in_choice:
                        return False
                    seen_footnote = True
                elif stag == "level":
                    if seen_level or in_choice:
                        return False
                    seen_level = True
                elif stag in _NOTATIONS_CHOICE_TAGS:
                    in_choice = True
                    if stag == "arpeggiate":
                        if has_rest:
                            return False
                        arp_dir = sub.get("direction")
                        if arp_dir is not None and arp_dir not in ("up", "down"):
                            return False
                        arp_num = sub.get("number")
                        if arp_num is not None and arp_num not in ("1", "2", "3", "4", "5", "6"):
                            return False
                else:
                    return False
    return True


_LEGAL_BAR_STYLES: frozenset[str] = frozenset(
    {
        "regular",
        "dotted",
        "dashed",
        "heavy",
        "light-light",
        "light-heavy",
        "heavy-light",
        "heavy-heavy",
        "tick",
        "short",
        "none",
    }
)

# MusicXML 3.1 DTD sequence for <!ELEMENT barline ...>: (rank, max_count)
_BARLINE_CHILD_DTD_ORDER: Dict[str, Tuple[int, int]] = {
    "bar-style": (0, 1),
    "footnote": (1, 1),
    "level": (2, 1),
    "wavy-line": (3, 1),
    "segno": (4, 1),
    "coda": (5, 1),
    "fermata": (6, 2),
    "ending": (7, 1),
    "repeat": (8, 1),
}


def _emit_barline(
    parent: ET.Element,
    location: str,
    *,
    bar_style: Optional[str] = None,
    ending: Optional[Tuple[str, str]] = None,
    repeat_dir: Optional[str] = None,
) -> None:
    """Emit a MusicXML 3.1 DTD-compliant `<barline>` element (`bar-style` -> `ending` -> `repeat`)."""
    bl = ET.SubElement(parent, "barline", location=location)
    if bar_style is not None:
        ET.SubElement(bl, "bar-style").text = bar_style
    if ending is not None:
        ET.SubElement(bl, "ending", number=str(ending[0]), type=str(ending[1]))
    if repeat_dir is not None:
        ET.SubElement(bl, "repeat", direction=str(repeat_dir))


def _validate_barlines_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD invariants for `<barline>` position, child order, styles, and endings."""
    for part in root.findall(".//part"):
        open_ending: Optional[str] = None
        for m_el in part.findall("measure"):
            children = list(m_el)
            n_ch = len(children)
            for idx, child in enumerate(children):
                if child.tag != "barline":
                    continue
                loc = (child.get("location") or "right").strip()
                if loc not in ("left", "right", "middle"):
                    return False
                if loc == "left" and idx != 0:
                    return False
                if loc == "right" and idx != n_ch - 1:
                    return False

                last_rank = -1
                counts: Dict[str, int] = defaultdict(int)
                for sub in child:
                    spec = _BARLINE_CHILD_DTD_ORDER.get(sub.tag)
                    if spec is None:
                        return False
                    rank, max_cnt = spec
                    if rank < last_rank:
                        return False
                    counts[sub.tag] += 1
                    if counts[sub.tag] > max_cnt:
                        return False
                    if sub.tag == "bar-style":
                        if (sub.text or "").strip() not in _LEGAL_BAR_STYLES:
                            return False
                    elif sub.tag == "ending":
                        num = (sub.get("number") or "").strip()
                        etype = (sub.get("type") or "").strip()
                        if not num or etype not in ("start", "stop", "discontinue"):
                            return False
                        if etype == "start":
                            if open_ending is not None:
                                return False
                            open_ending = num
                        else:
                            if open_ending != num:
                                return False
                            open_ending = None
                    elif sub.tag == "repeat":
                        rdir = (sub.get("direction") or "").strip()
                        if rdir not in ("forward", "backward"):
                            return False
                    last_rank = rank
        if open_ending is not None:
            return False
    return True


_DIRECTION_CHILD_DTD_RANK: Dict[str, Tuple[int, bool]] = {
    "direction-type": (0, True),
    "offset": (1, False),
    "footnote": (2, False),
    "level": (3, False),
    "voice": (4, False),
    "staff": (5, False),
    "sound": (6, False),
}


_DIRECTION_TYPE_REPEATABLE: frozenset[str] = frozenset({"rehearsal", "segno", "coda", "dynamics", "percussion"})
_DIRECTION_TYPE_TEXT_SYM: frozenset[str] = frozenset({"words", "symbol"})
_DIRECTION_TYPE_SINGLETONS: frozenset[str] = frozenset(
    {
        "wedge",
        "dashes",
        "bracket",
        "pedal",
        "metronome",
        "octave-shift",
        "harp-pedals",
        "damp",
        "damp-all",
        "eyeglasses",
        "string-mute",
        "scordatura",
        "image",
        "principal-voice",
        "accordion-registration",
        "staff-divide",
        "other-direction",
    }
)


_VALID_DYNAMICS_CHILD_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "pp",
        "ppp",
        "pppp",
        "ppppp",
        "pppppp",
        "f",
        "ff",
        "fff",
        "ffff",
        "fffff",
        "ffffff",
        "mp",
        "mf",
        "sf",
        "sfp",
        "sfpp",
        "fp",
        "rf",
        "rfz",
        "sfz",
        "sffz",
        "fz",
        "n",
        "pf",
        "sfzp",
        "other-dynamics",
    }
)


def _validate_directions_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD child order for `<direction>` and balanced wedges/octave-shifts."""
    _valid_num_levels = {"1", "2", "3", "4", "5", "6"}
    for part in root.findall(".//part"):
        open_wedges: set[str] = set()
        open_ottavas: Dict[str, str] = {}
        for m_el in part.findall("measure"):
            for child in m_el:
                if child.tag == "attributes":
                    for clef_el in child.findall("clef"):
                        st_num = (clef_el.get("number") or "1").strip()
                        if any(st == st_num for st in open_ottavas.values()):
                            return False
                    continue
                if child.tag != "direction":
                    continue
                sub_children = list(child)
                if not sub_children or sub_children[0].tag != "direction-type":
                    return False
                last_rank = -1
                seen_singletons: set[str] = set()
                dir_staff = (child.findtext("staff") or "1").strip()
                for sub in sub_children:
                    spec = _DIRECTION_CHILD_DTD_RANK.get(sub.tag)
                    if spec is None:
                        return False
                    rank, allow_multiple = spec
                    if rank < last_rank:
                        return False
                    if not allow_multiple:
                        if sub.tag in seen_singletons:
                            return False
                        seen_singletons.add(sub.tag)
                    last_rank = rank
                    if sub.tag == "direction-type":
                        if sub.text and sub.text.strip():
                            return False
                        dt_kids = list(sub)
                        if not dt_kids:
                            return False
                        dt_tags = [k.tag for k in dt_kids]
                        if not (
                            all(t in _DIRECTION_TYPE_TEXT_SYM for t in dt_tags)
                            or (dt_tags[0] in _DIRECTION_TYPE_REPEATABLE and all(t == dt_tags[0] for t in dt_tags))
                            or (len(dt_tags) == 1 and dt_tags[0] in _DIRECTION_TYPE_SINGLETONS)
                        ):
                            return False
                        for dt_k in dt_kids:
                            if dt_k.tail and dt_k.tail.strip():
                                return False
                            if dt_k.tag == "wedge":
                                w_t = (dt_k.get("type") or "").strip()
                                w_num = (dt_k.get("number") or "1").strip()
                                if w_num not in _valid_num_levels:
                                    return False
                                if w_t in ("crescendo", "diminuendo"):
                                    if w_num in open_wedges:
                                        return False
                                    open_wedges.add(w_num)
                                elif w_t == "stop":
                                    if w_num not in open_wedges:
                                        return False
                                    open_wedges.remove(w_num)
                                elif w_t == "continue":
                                    if w_num not in open_wedges:
                                        return False
                                else:
                                    return False
                            elif dt_k.tag == "octave-shift":
                                o_t = (dt_k.get("type") or "").strip()
                                o_num = (dt_k.get("number") or "1").strip()
                                if o_num not in _valid_num_levels:
                                    return False
                                if o_t in ("up", "down"):
                                    if o_num in open_ottavas:
                                        return False
                                    open_ottavas[o_num] = dir_staff
                                elif o_t == "stop":
                                    if open_ottavas.get(o_num) != dir_staff:
                                        return False
                                    del open_ottavas[o_num]
                                elif o_t == "continue":
                                    if open_ottavas.get(o_num) != dir_staff:
                                        return False
                                else:
                                    return False
                            elif dt_k.tag == "dynamics":
                                if dt_k.text and dt_k.text.strip():
                                    return False
                                for d_child in dt_k:
                                    if d_child.tag not in _VALID_DYNAMICS_CHILD_TAGS:
                                        return False
                                    if len(list(d_child)) > 0:
                                        return False
                                    if d_child.tag != "other-dynamics" and d_child.text:
                                        return False
                                    if d_child.tail and d_child.tail.strip():
                                        return False
        if open_wedges or open_ottavas:
            return False
    return True


def _key_sig_alters(fifths: int) -> Dict[str, int]:
    """Return active key-signature chromatic alteration per diatonic step for `fifths in -7..+7`."""
    alters = {s: 0 for s in ("C", "D", "E", "F", "G", "A", "B")}
    f = max(-7, min(7, int(fifths)))
    if f > 0:
        for s in _SHARP_ORDER[:f]:
            alters[s] = 1
    elif f < 0:
        for s in _FLAT_ORDER[:-f]:
            alters[s] = -1
    return alters


def _metronome_beat_unit(ts: TimeSignature, qpb: Optional[float] = None) -> Tuple[str, bool]:
    """Return `(musicxml_beat_unit, dotted)` for the active metrical pulse duration."""
    q = float(qpb) if (qpb is not None and qpb > 0.0) else float(ts.quarters_per_beat)
    candidates = (
        (4.0, ("whole", False)),
        (3.0, ("half", True)),
        (2.0, ("half", False)),
        (1.5, ("quarter", True)),
        (1.0, ("quarter", False)),
        (0.75, ("eighth", True)),
        (0.5, ("eighth", False)),
        (0.375, ("16th", True)),
        (0.25, ("16th", False)),
    )
    for ref_q, spec in candidates:
        if abs(q - ref_q) <= 1e-3:
            return spec
    if ts.is_compound:
        return ("eighth", True) if ts.denominator == 16 else ("quarter", True)
    if ts.denominator == 2:
        return ("half", False)
    if ts.denominator == 8:
        return ("eighth", False)
    if ts.denominator == 16:
        return ("16th", False)
    return ("quarter", False)


def _format_sound_tempo(beat_bpm: float, qpb: float) -> str:
    """Format MusicXML `<sound tempo=...>` in quarter-notes/min without double-rounding."""
    val = round(max(5.0, min(1200.0, float(beat_bpm) * float(qpb))), 2)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _emit_tempo_direction(
    parent: ET.Element,
    *,
    beat_unit: str,
    dotted: bool,
    bpm_int: int,
    sound_tempo: str,
) -> None:
    """Emit a MusicXML 3.1 metronome `<direction>` with `<sound tempo=...>`."""
    direction = ET.SubElement(parent, "direction", placement="above")
    dt = ET.SubElement(direction, "direction-type")
    met = ET.SubElement(dt, "metronome")
    ET.SubElement(met, "beat-unit").text = beat_unit
    if dotted:
        ET.SubElement(met, "beat-unit-dot")
    ET.SubElement(met, "per-minute").text = str(int(bpm_int))
    ET.SubElement(direction, "staff").text = "1"
    ET.SubElement(direction, "sound", tempo=sound_tempo)


def _lookup_bar_qpb(
    bar_0based: int,
    default_qpb: float,
    qpb_segments: Optional[Sequence[Tuple[int, int, float]]],
) -> float:
    if not qpb_segments:
        return max(0.0625, float(default_qpb))
    for s_b, e_b, seg_q in qpb_segments:
        if s_b <= bar_0based < e_b:
            return max(0.0625, float(seg_q))
    return max(0.0625, float(qpb_segments[-1][2]))


def _segment_log_tempo_runs(
    bar_qbpm: np.ndarray,
    *,
    min_segment_bars: int = 4,
    min_rel_jump: float = 0.15,
    l2_penalty: float = 0.060,
    require_smooth_edge: bool = False,
) -> List[Tuple[int, int]]:
    """Optimal 1D delayed-PELT segmentation in log quarter-BPM with rubato/fermata rejection."""
    n_bars = int(len(bar_qbpm))
    if n_bars <= 0:
        return []
    L = max(1, int(min_segment_bars))
    if n_bars < 2 * L:
        return [(0, n_bars)]

    # 3-bar running median (interior + 3-bar endpoint window) eliminates 1-bar fermatas
    # while preserving exact step edges of length >= 2 bars.
    smooth_qbpm = bar_qbpm.copy()
    if n_bars >= 3:
        smooth_qbpm[0] = float(np.median(bar_qbpm[0:3]))
        for b in range(1, n_bars - 1):
            smooth_qbpm[b] = float(np.median(bar_qbpm[b - 1 : b + 2]))
        smooth_qbpm[-1] = float(np.median(bar_qbpm[-3:]))

    y = np.log(np.maximum(smooth_qbpm, 1e-3))
    p1 = np.zeros(n_bars + 1, dtype=np.float64)
    p2 = np.zeros(n_bars + 1, dtype=np.float64)
    p1[1:] = np.cumsum(y)
    p2[1:] = np.cumsum(y * y)

    def _seg_sse(a: int, b: int) -> float:
        cnt = b - a
        if cnt <= 1:
            return 0.0
        s1 = float(p1[b] - p1[a])
        s2 = float(p2[b] - p2[a])
        return max(0.0, s2 - (s1 * s1) / float(cnt))

    pen = max(0.0, float(l2_penalty))
    if _seg_sse(0, n_bars) <= pen + 1e-12:
        return [(0, n_bars)]

    inf = 1e18
    dp = np.full(n_bars + 1, inf, dtype=np.float64)
    prev_idx = np.full(n_bars + 1, -1, dtype=np.int32)
    dp[0] = -pen

    cand_starts = np.array([0], dtype=np.int32)
    for b in range(L, n_bars + 1):
        if b >= 2 * L:
            k = b - L
            if dp[k] < inf * 0.5:
                cnt_k = (k - cand_starts).astype(np.float64)
                s1_k = p1[k] - p1[cand_starts]
                s2_k = p2[k] - p2[cand_starts]
                sse_k = np.maximum(0.0, s2_k - (s1_k * s1_k) / np.maximum(1.0, cnt_k))
                keep = (dp[cand_starts] + sse_k) <= (dp[k] + 1e-12)
                cand_starts = np.append(cand_starts[keep], np.int32(k))

        cnt_b = (b - cand_starts).astype(np.float64)
        s1_b = p1[b] - p1[cand_starts]
        s2_b = p2[b] - p2[cand_starts]
        sse_b = np.maximum(0.0, s2_b - (s1_b * s1_b) / np.maximum(1.0, cnt_b))
        costs = dp[cand_starts] + sse_b + pen
        best_pos = int(np.argmin(costs))
        dp[b] = float(costs[best_pos])
        prev_idx[b] = int(cand_starts[best_pos])

    segs: List[Tuple[int, int]] = []
    cur = n_bars
    while cur > 0:
        a = int(prev_idx[cur])
        if a < 0:
            segs = [(0, n_bars)]
            break
        segs.append((a, cur))
        cur = a
    segs.reverse()

    min_ratio = 1.0 + max(0.0, float(min_rel_jump))
    min_local_ratio = 1.0 + 0.65 * max(0.0, float(min_rel_jump))
    while len(segs) > 1:
        meds = [float(np.median(bar_qbpm[s:e])) for s, e in segs]
        best_i = -1
        best_dsse = inf
        for i in range(len(segs) - 1):
            s0, e0 = segs[i]
            s1, e1 = segs[i + 1]
            lo_m = min(meds[i], meds[i + 1])
            hi_m = max(meds[i], meds[i + 1])
            ratio = hi_m / max(lo_m, 1e-6)
            loc_l = float(np.median(bar_qbpm[max(s0, e0 - 2) : e0]))
            loc_r = float(np.median(bar_qbpm[s1 : min(e1, s1 + 2)]))
            local_ratio = max(loc_l, loc_r) / max(min(loc_l, loc_r), 1e-6)
            edge_l = float(smooth_qbpm[e0 - 1])
            edge_r = float(smooth_qbpm[s1])
            edge_ratio = max(edge_l, edge_r) / max(min(edge_l, edge_r), 1e-6)
            if ratio < min_ratio or local_ratio < min_local_ratio or (require_smooth_edge and edge_ratio < min_ratio):
                dsse = _seg_sse(s0, e1) - (_seg_sse(s0, e0) + _seg_sse(s1, e1))
                if dsse < best_dsse - 1e-12:
                    best_dsse = dsse
                    best_i = i
        if best_i < 0:
            break
        segs[best_i : best_i + 2] = [(segs[best_i][0], segs[best_i + 1][1])]

    return segs


def estimate_tempo_segments(
    grid: object,
    *,
    min_segment_bars: int = 4,
    min_rel_jump: float = 0.15,
    l2_penalty: float = 0.060,
    metre_qpb_segments: Optional[Sequence[Tuple[int, int, float]]] = None,
) -> List[Tuple[int, int, float]]:
    """Detect sustained mid-piece section tempo changes from a `BeatGrid` or `BeatGridV2`.

    Returns half-open 0-based bar intervals `[(start_bar_0idx, end_bar_0idx, beat_bpm), ...]`
    where `bar_0idx == 0` corresponds to measure 1 (pickup measure 0 uses bar 0's tempo).

    Uses 3-bar running median outlier rejection (preserving step edges while eliminating 1-bar
    fermatas), exact O(M^2) 1D L2 optimal partitioning in log quarter-BPM space across metre
    boundaries, and deterministic smallest-SSE-increase post-merging for jumps < `min_rel_jump`.
    """
    beats_sec = np.asarray(getattr(grid, "beats_sec", ()), dtype=np.float64)
    raw_bpm = float(getattr(grid, "tempo_bpm_median", 120.0))
    default_bpm = float(np.clip(raw_bpm, 20.0, 300.0)) if np.isfinite(raw_bpm) else 120.0

    default_ts: TimeSignature = getattr(grid, "time_signature", TimeSignature(4, 4))
    qpb_segs: List[Tuple[int, int, float]] = []
    if metre_qpb_segments is not None:
        qpb_segs = [(int(s), int(e), max(0.0625, float(q))) for s, e, q in metre_qpb_segments]
    elif hasattr(grid, "metre_segments") and getattr(grid, "metre_segments"):
        qpb_segs = [
            (int(seg.start_bar), int(seg.end_bar), max(0.0625, float(seg.quarters_per_beat)))
            for seg in getattr(grid, "metre_segments")
        ]
    else:
        qpb_segs = [(0, 10**6, max(0.0625, float(default_ts.quarters_per_beat)))]

    n_beats = int(len(beats_sec))
    raw_dbs = getattr(grid, "downbeat_indices", ())
    valid_dbs = sorted({int(i) for i in raw_dbs if 0 <= int(i) < n_beats})
    if n_beats < 2:
        return [(0, max(1, len(valid_dbs)), default_bpm)]

    if not valid_dbs:
        bpb = max(1, int(default_ts.beats_per_bar))
        pickup = max(0, int(getattr(grid, "pickup_beats", 0)))
        valid_dbs = list(range(pickup, n_beats, bpb)) if pickup < n_beats else [0]

    n_bars = len(valid_dbs)
    ibis = np.diff(beats_sec)  # ibis[i] = beats_sec[i+1] - beats_sec[i]

    bar_beat_bpm = np.full(n_bars, np.nan, dtype=np.float64)
    has_evidence = np.zeros(n_bars, dtype=bool)
    for b in range(n_bars):
        d_start = valid_dbs[b]
        d_end = valid_dbs[b + 1] if (b + 1 < n_bars) else (n_beats - 1)
        if d_end <= d_start:
            continue
        sl = ibis[d_start:d_end]
        good = sl[np.isfinite(sl) & (sl > 1e-3)]
        if len(good) > 0:
            med_ibi = float(np.median(good))
            bar_beat_bpm[b] = float(np.clip(60.0 / med_ibi, 20.0, 300.0))
            has_evidence[b] = True

    if not np.any(has_evidence):
        return [(0, n_bars, default_bpm)]

    # Forward-fill missing bars (e.g. terminal downbeat at final beat inherits prior tempo),
    # then backward-fill any leading missing bars.
    last_val = np.nan
    for b in range(n_bars):
        if has_evidence[b]:
            last_val = bar_beat_bpm[b]
        elif np.isfinite(last_val):
            bar_beat_bpm[b] = last_val
    first_valid = int(np.argmax(has_evidence))
    if first_valid > 0:
        bar_beat_bpm[:first_valid] = bar_beat_bpm[first_valid]

    bar_qpb = np.array(
        [_lookup_bar_qpb(b, default_ts.quarters_per_beat, qpb_segs) for b in range(n_bars)],
        dtype=np.float64,
    )
    bar_qbpm = bar_beat_bpm * bar_qpb
    homogeneous_qpb = bool((np.max(bar_qpb) - np.min(bar_qpb)) < 1e-6)

    def _emit_qbpm_runs(qbpm_runs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, float]]:
        if len(qbpm_runs) == 1 and homogeneous_qpb:
            return [(0, n_bars, default_bpm)]
        out: List[Tuple[int, int, float]] = []
        for s_b, e_b in qbpm_runs:
            sub_s = s_b
            while sub_s < e_b:
                q_cur = float(bar_qpb[sub_s])
                sub_e = sub_s + 1
                while sub_e < e_b and abs(float(bar_qpb[sub_e]) - q_cur) < 1e-6:
                    sub_e += 1
                loc_beat_bpm = float(np.clip(np.median(bar_beat_bpm[sub_s:sub_e]), 20.0, 300.0))
                out.append((int(sub_s), int(sub_e), loc_beat_bpm))
                sub_s = sub_e
        return out

    segs = _segment_log_tempo_runs(
        bar_qbpm,
        min_segment_bars=min_segment_bars,
        min_rel_jump=min_rel_jump,
        l2_penalty=l2_penalty,
    )
    return _emit_qbpm_runs(segs)

# Legal note/rest division lengths in DIVISIONS_PER_QUARTER = 24
# Mapping: divs -> (musicxml_type, dots, time_mod_actual_normal_or_None)
_DIV_TO_SYMBOL: Dict[int, Tuple[str, int, Optional[Tuple[int, int]]]] = {
    144: ("whole", 1, None),
    96: ("whole", 0, None),
    72: ("half", 1, None),
    48: ("half", 0, None),
    36: ("quarter", 1, None),
    24: ("quarter", 0, None),
    18: ("eighth", 1, None),
    16: ("quarter", 0, (3, 2)),
    12: ("eighth", 0, None),
    9: ("16th", 1, None),
    8: ("eighth", 0, (3, 2)),
    6: ("16th", 0, None),
    4: ("16th", 0, (3, 2)),
    3: ("32nd", 0, None),
    2: ("32nd", 0, (3, 2)),
    1: ("64th", 0, (3, 2)),
}

_DECOMPOSE_ORDER: Tuple[int, ...] = (144, 96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1)

_TYPE_TO_BEAM_DEPTH: Dict[str, int] = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
}


def _beam_depth_for_div(dur_div: int) -> int:
    sym_type = _DIV_TO_SYMBOL.get(int(dur_div), ("quarter", 0, None))[0]
    return _TYPE_TO_BEAM_DEPTH.get(sym_type, 0)


def _compute_beam_levels(
    chord_records: Sequence[Tuple[int, int, List["_MeasureNoteSeg"]]],
    beat_divs: int,
    phase_offset: int = 0,
) -> List[List[Tuple[int, str]]]:
    """Compute MusicXML 3.1 multi-level `<beam number="k">` states (levels 1..4 + hooks) per chord record."""
    n = len(chord_records)
    beams: List[List[Tuple[int, str]]] = [[] for _ in range(n)]
    if n < 2:
        return beams

    depths = [_beam_depth_for_div(dur_d) for _, dur_d, _ in chord_records]
    sub_unit = max(1, int(beat_divs) // 2)
    ph = int(phase_offset)
    i = 0
    while i < n:
        if depths[i] == 0:
            i += 1
            continue
        beat_i = (chord_records[i][0] + ph) // beat_divs
        j = i
        while (
            j + 1 < n
            and depths[j + 1] > 0
            and ((chord_records[j + 1][0] + ph) // beat_divs) == beat_i
            and chord_records[j + 1][0] == chord_records[j][0] + chord_records[j][1]
        ):
            j += 1
        if j > i:
            for idx in range(i, j + 1):
                d_cur = depths[idx]
                d_prev = depths[idx - 1] if idx > i else 0
                d_next = depths[idx + 1] if idx < j else 0
                note_beams: List[Tuple[int, str]] = []
                for k in range(1, d_cur + 1):
                    if d_prev >= k and d_next >= k:
                        state = "continue"
                    elif d_prev < k and d_next >= k:
                        state = "begin"
                    elif d_prev >= k and d_next < k:
                        state = "end"
                    else:
                        if idx == i:
                            state = "forward hook"
                        elif idx == j:
                            state = "backward hook"
                        elif ((chord_records[idx][0] + ph) % sub_unit) == 0:
                            state = "forward hook"
                        else:
                            state = "backward hook"
                    note_beams.append((k, state))
                beams[idx] = note_beams
        i = j + 1
    return beams


def _tuplet_span_for_record(
    chord_records: Sequence[Tuple[int, int, object]],
    idx: int,
    phase_offset: int = 0,
) -> Optional[Tuple[int, int, Tuple[int, int]]]:
    """Return `(span_start, span_end, time_mod)` for a tuplet record at `idx`, else `None`."""
    on_i, dur_i, _ = chord_records[idx]
    tm_i = _DIV_TO_SYMBOL.get(int(dur_i), ("quarter", 0, None))[2]
    if tm_i is None:
        return None
    n = len(chord_records)
    ph = int(phase_offset)
    abs_on_i = on_i + ph
    if dur_i == 16:
        if (
            idx + 1 < n
            and _DIV_TO_SYMBOL.get(int(chord_records[idx + 1][1]), ("quarter", 0, None))[2] == tm_i
            and chord_records[idx + 1][1] == 8
            and chord_records[idx + 1][0] == on_i + 16
            and (abs_on_i % 24) == 0
        ):
            span = 24
        else:
            span = 48
    elif dur_i == 8:
        span = 24
    elif dur_i == 4:
        beat24 = abs_on_i // 24
        has_8_in_beat = any(
            _DIV_TO_SYMBOL.get(int(chord_records[k][1]), ("quarter", 0, None))[2] == tm_i
            and chord_records[k][1] == 8
            and ((chord_records[k][0] + ph) // 24) == beat24
            for k in range(max(0, idx - 3), min(n, idx + 6))
        )
        span = 24 if has_8_in_beat else 12
    elif dur_i == 2:
        span = 6
    else:
        span = 3

    abs_start = abs_on_i if (dur_i == 16 and span == 48 and (abs_on_i % 24) == 0) else (abs_on_i // span) * span
    abs_end = abs_start + span
    if abs_on_i + dur_i > abs_end:
        abs_end = abs_on_i + span
    return abs_start - ph, abs_end - ph, tm_i


def _collect_tuplet_spans(
    chord_records: Sequence[Tuple[int, int, object]],
    *,
    phase_offset: int = 0,
    m_len: int,
) -> List[Tuple[int, int]]:
    """Return sorted merged `(start_div, end_div)` triplet spans active in `chord_records`."""
    raw: List[Tuple[int, int]] = []
    for i in range(len(chord_records)):
        sp = _tuplet_span_for_record(chord_records, i, phase_offset=phase_offset)
        if sp is None:
            continue
        sa = max(0, min(m_len, sp[0]))
        sb = max(0, min(m_len, sp[1]))
        if sb > sa:
            raw.append((sa, sb))
    if not raw:
        return []
    raw.sort()
    merged: List[Tuple[int, int]] = [raw[0]]
    for sa, sb in raw[1:]:
        # Keep adjacent beat-level tuplets separate (sa == end) so cross-tuplet gaps stay beat-split.
        if sa < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], sb))
        else:
            merged.append((sa, sb))
    return merged


def _compute_tuplet_brackets(
    chord_records: Sequence[Tuple[int, int, object]],
    phase_offset: int = 0,
    *,
    is_rest_flags: Optional[Sequence[bool]] = None,
) -> Tuple[List[bool], List[bool]]:
    """Compute paired `(tuplet_start, tuplet_stop)` flags for contiguous `<time-modification>` groups."""
    n = len(chord_records)
    t_start = [False] * n
    t_stop = [False] * n
    if n < 2:
        return t_start, t_stop

    tmods = [_DIV_TO_SYMBOL.get(int(dur_d), ("quarter", 0, None))[2] for _, dur_d, _ in chord_records]
    i = 0
    while i < n:
        sp = _tuplet_span_for_record(chord_records, i, phase_offset=phase_offset)
        if sp is None:
            i += 1
            continue
        span_start, span_end, tm_i = sp
        on_i = chord_records[i][0]

        j = i
        while j + 1 < n and tmods[j + 1] == tm_i:
            nxt_on, nxt_dur, _ = chord_records[j + 1]
            if nxt_on + nxt_dur > span_end:
                break
            gap = nxt_on - (chord_records[j][0] + chord_records[j][1])
            if gap > 0 and _DIV_TO_SYMBOL.get(int(gap), ("quarter", 0, None))[2] != tm_i:
                break
            j += 1

        covered_end = chord_records[j][0] + chord_records[j][1]
        has_real_note = (
            True
            if is_rest_flags is None
            else any(not bool(is_rest_flags[k]) for k in range(i, j + 1))
        )
        if j > i and has_real_note and on_i == span_start and covered_end == span_end:
            t_start[i] = True
            t_stop[j] = True
        i = j + 1
    return t_start, t_stop


def _decompose_divs(
    total_divs: int,
    *,
    allowed_order: Optional[Sequence[int]] = None,
) -> List[int]:
    """Decompose any positive integer duration (in divisions=24) into legal note/rest values."""
    order = tuple(allowed_order) if allowed_order is not None else _DECOMPOSE_ORDER[1:]
    rem = int(total_divs)
    out: List[int] = []
    while rem > 0:
        matched = False
        for d in order:
            if d <= rem:
                out.append(d)
                rem -= d
                matched = True
                break
        if not matched:
            out.append(1)
            rem -= 1
    return out


def _allowed_decompose_order(
    ts_m: TimeSignature,
    beat_divs: int,
    *,
    allow_dotted_whole: bool = False,
) -> Tuple[int, ...]:
    """Return legal note/rest division values for `(ts_m, beat_divs)`."""
    is_compound_8_16 = ts_m.is_compound or ts_m.denominator in (8, 16)
    allow_whole = not is_compound_8_16
    allow_half = beat_divs not in (18, 36)
    allow_quarter = beat_divs != 18
    return tuple(
        d
        for d in _DECOMPOSE_ORDER
        if (d != 144 or allow_dotted_whole)
        and (d != 96 or allow_whole)
        and (d != 48 or allow_half)
        and (d != 24 or allow_quarter)
    )


def _decompose_span_for_metre(
    start_div: int,
    end_div: int,
    ts_m: TimeSignature,
    beat_divs: int,
    m_len: int,
    *,
    is_rest: bool = False,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> List[Tuple[int, int]]:
    """Decompose `[start_div, end_div)` into beat-boundary and metre-aware `(onset_div, dur_div)` segments.

    - Never emits `whole` (`96`) inside compound/eighth/sixteenth metres (`6/8`, `9/8`, `12/8`, `9/16`, etc.),
      nor `half` (`48`) inside dotted-beat compound metres (`beat_divs == 36` or `18`), nor `quarter` (`24`)
      inside `beat_divs == 18` compound-16th metres.
    - Emits `whole.` (`144`) for full-bar `12/8`, `6/4`, or `3/2` spans (`[0, 144)`).
    - Splits across strong mid-bar grouping boundaries (`48` in `4/4` / `2/2`, `72` in `12/8` / `6/4` / `5/4`)
      and across beat boundaries (respecting `phase_offset` in trimmed pickups and preserving simple-metre
      syncopations and quarter-note triplets).
    """
    a0 = int(start_div)
    b0 = int(end_div)
    if b0 <= a0:
        return []
    b_divs = max(1, int(beat_divs))
    ph = int(phase_offset)

    if not is_pickup:
        if (
            a0 == 0
            and b0 == 144
            and m_len == 144
            and (ts_m.numerator, ts_m.denominator) in ((12, 8), (6, 4), (3, 2))
        ):
            return [(0, 144)]
        if (
            a0 == 0
            and b0 == 96
            and m_len == 96
            and not (ts_m.is_compound or ts_m.denominator in (8, 16))
        ):
            return [(0, 96)]
        if (
            a0 == 0
            and b0 == 72
            and m_len == 96
            and ts_m.numerator == 4
            and ts_m.denominator == 4
        ):
            return [(0, 72)]

    strong_splits: Tuple[int, ...] = ()
    if not is_pickup:
        num, den = ts_m.numerator, ts_m.denominator
        if (num, den) in ((4, 4), (2, 2)) and m_len == 96:
            strong_splits = (48,)
        elif (num, den) in ((12, 8), (6, 4)) and m_len == 144:
            strong_splits = (72,)
        elif (num, den) == (5, 4) and m_len == 120:
            strong_splits = (72,)
        elif (num, den) == (4, 2) and m_len == 192:
            strong_splits = (96,)

    sub_spans: List[Tuple[int, int]] = []
    cur = a0
    for sp in strong_splits:
        if cur < sp < b0:
            sub_spans.append((cur, sp))
            cur = sp
    sub_spans.append((cur, b0))

    base_order = _allowed_decompose_order(ts_m, b_divs, allow_dotted_whole=False)
    base_set = set(base_order)

    out: List[Tuple[int, int]] = []
    for sub_a, sub_b in sub_spans:
        pos = sub_a
        abs_sub_end_m1 = (sub_b - 1) + ph
        while pos < sub_b:
            rem = sub_b - pos
            abs_pos = pos + ph
            if (
                b_divs in (24, 48)
                and rem == 16
                and (abs_pos % 8) == 0
                and (b_divs == 24 or (abs_pos // 48) == (abs_sub_end_m1 // 48))
            ):
                out.append((pos, 16))
                pos += 16
                continue
            into_beat = abs_pos % b_divs
            if into_beat != 0:
                if (
                    not is_rest
                    and b_divs in (24, 48)
                    and (abs_pos // 48) == (abs_sub_end_m1 // 48)
                    and (abs_pos % 24 == 12 and rem == 24)
                ):
                    out.append((pos, rem))
                    pos += rem
                    continue
                to_beat = min(rem, b_divs - into_beat)
                for d in _decompose_divs(to_beat, allowed_order=base_order):
                    out.append((pos, d))
                    pos += d
            else:
                allow_dw = (not is_pickup) and pos == 0 and sub_b == m_len and m_len == 144
                order = (
                    _allowed_decompose_order(ts_m, b_divs, allow_dotted_whole=True)
                    if allow_dw
                    else base_order
                )
                if rem in base_set or (allow_dw and rem == 144):
                    out.append((pos, rem))
                    pos += rem
                elif rem > b_divs:
                    beat_prefix = (rem // b_divs) * b_divs
                    for d in _decompose_divs(beat_prefix, allowed_order=order):
                        out.append((pos, d))
                        pos += d
                else:
                    for d in _decompose_divs(rem, allowed_order=order):
                        out.append((pos, d))
                        pos += d
    return out


@dataclass
class _MeasureNoteSeg:
    measure: int
    onset_div: int  # relative to start of measure
    global_onset_div: int  # piece-global division start
    dur_div: int
    pitch: int
    step: str
    alter: int
    octave: int
    staff: int
    voice: int
    tie_group_id: int
    tie_start: bool = False
    tie_stop: bool = False
    accidental: Optional[str] = None
    staccato: bool = False
    arpeggiate_dir: Optional[str] = None
    arpeggiate_group_id: Optional[int] = None


@dataclass
class _MeasureGraceNote:
    measure: int
    onset_div: int  # relative to start of measure, in [0, m_len]
    global_onset_div: int
    onset_sec: float
    pitch: int
    step: str
    alter: int
    octave: int
    staff: int
    voice: int
    order_idx: int
    accidental: Optional[str] = None


def _xml_voice_number(staff: int, voice: int) -> int:
    """Map (staff in {1, 2}, voice >= 1) -> non-colliding MusicXML voice ID.

    Standard grand-staff piano lanes: staff 1 -> 1..4, staff 2 -> 5..8.
    Overflow lanes (voice >= 5): staff 1 -> 9, 11, ...; staff 2 -> 10, 12, ...
    """
    v = max(1, int(voice))
    if v <= 4:
        return v if staff == 1 else 4 + v
    return 8 + 2 * (v - 5) + (1 if staff == 1 else 2)


def _append_grace_note_element(
    parent: ET.Element,
    *,
    staff: int,
    xml_voice: int,
    step: str,
    alter: int,
    octave: int,
    sym_type: str = "eighth",
    slash: bool = True,
    is_chord: bool = False,
    accidental: Optional[str] = None,
    beam_state: Optional[str] = None,
) -> None:
    """Emit a MusicXML 3.1 DTD-compliant `<note>` with `<grace/>` and NO `<duration>`."""
    note_el = ET.SubElement(parent, "note")
    if slash:
        ET.SubElement(note_el, "grace", slash="yes")
    else:
        ET.SubElement(note_el, "grace")
    if is_chord:
        ET.SubElement(note_el, "chord")
    pitch_el = ET.SubElement(note_el, "pitch")
    ET.SubElement(pitch_el, "step").text = step
    if alter != 0:
        ET.SubElement(pitch_el, "alter").text = str(int(alter))
    ET.SubElement(pitch_el, "octave").text = str(int(octave))
    ET.SubElement(note_el, "voice").text = str(int(xml_voice))
    ET.SubElement(note_el, "type").text = sym_type
    if accidental is not None:
        ET.SubElement(note_el, "accidental").text = accidental
    ET.SubElement(note_el, "staff").text = str(int(staff))
    if beam_state is not None and sym_type in _TYPE_TO_BEAM_DEPTH:
        for b_num in range(1, _TYPE_TO_BEAM_DEPTH[sym_type] + 1):
            b_el = ET.SubElement(note_el, "beam", number=str(b_num))
            b_el.text = beam_state


def _cluster_grace_notes(grace_notes: Sequence[_MeasureGraceNote]) -> List[List[_MeasureGraceNote]]:
    """Group grace notes at one metrical onset into chronological clusters (simultaneous grace chords vs runs)."""
    ordered = sorted(grace_notes, key=lambda g: (g.onset_sec, g.order_idx, g.pitch))
    clusters: List[List[_MeasureGraceNote]] = []
    for g in ordered:
        if clusters:
            cur = clusters[-1]
            if abs(g.onset_sec - cur[0].onset_sec) <= 0.030 and all(x.pitch != g.pitch for x in cur):
                cur.append(g)
                continue
        clusters.append([g])
    for cl in clusters:
        cl.sort(key=lambda g: g.pitch)
    return clusters


def _emit_grace_at_onset(
    parent: ET.Element,
    grace_notes: Sequence[_MeasureGraceNote],
    staff: int,
    xml_voice: int,
) -> None:
    """Emit all grace notes (single acciaccatura, grace chord, or beamed grace run) without advancing cursor."""
    clusters = _cluster_grace_notes(grace_notes)
    n_ev = len(clusters)
    sym_type = "eighth" if n_ev == 1 else "16th"
    slash = n_ev == 1
    for ev_idx, cl in enumerate(clusters):
        if n_ev == 1:
            beam_st = None
        elif ev_idx == 0:
            beam_st = "begin"
        elif ev_idx == n_ev - 1:
            beam_st = "end"
        else:
            beam_st = "continue"
        for c_idx, g in enumerate(cl):
            _append_grace_note_element(
                parent,
                staff=staff,
                xml_voice=xml_voice,
                step=g.step,
                alter=g.alter,
                octave=g.octave,
                sym_type=sym_type,
                slash=slash,
                is_chord=(c_idx > 0),
                accidental=g.accidental,
                beam_state=beam_st if c_idx == 0 else None,
            )


def _append_note_element(
    parent: ET.Element,
    *,
    is_rest: bool,
    dur_div: int,
    staff: int,
    xml_voice: int,
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    is_chord: bool = False,
    tie_start: bool = False,
    tie_stop: bool = False,
    accidental: Optional[str] = None,
    beam_states: Optional[Sequence[Tuple[int, str]]] = None,
    tuplet_start: bool = False,
    tuplet_stop: bool = False,
    staccato: bool = False,
    arpeggiate_dir: Optional[str] = None,
    arpeggiate_number: Optional[int] = None,
    print_object: bool = True,
) -> None:
    note_attrs = {"print-object": "no"} if not print_object else {}
    note_el = ET.SubElement(parent, "note", note_attrs)
    if is_chord:
        ET.SubElement(note_el, "chord")
    if is_rest:
        ET.SubElement(note_el, "rest")
    else:
        pitch_el = ET.SubElement(note_el, "pitch")
        ET.SubElement(pitch_el, "step").text = step
        if alter != 0:
            ET.SubElement(pitch_el, "alter").text = str(int(alter))
        ET.SubElement(pitch_el, "octave").text = str(int(octave))

    ET.SubElement(note_el, "duration").text = str(int(dur_div))
    if tie_stop:
        ET.SubElement(note_el, "tie", type="stop")
    if tie_start:
        ET.SubElement(note_el, "tie", type="start")
    ET.SubElement(note_el, "voice").text = str(int(xml_voice))

    sym_type, dots, time_mod = _DIV_TO_SYMBOL.get(int(dur_div), ("quarter", 0, None))
    ET.SubElement(note_el, "type").text = sym_type
    for _ in range(dots):
        ET.SubElement(note_el, "dot")
    if not is_rest and accidental is not None:
        ET.SubElement(note_el, "accidental").text = accidental
    if time_mod is not None:
        tm = ET.SubElement(note_el, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(time_mod[0])
        ET.SubElement(tm, "normal-notes").text = str(time_mod[1])

    ET.SubElement(note_el, "staff").text = str(int(staff))
    if not is_rest and beam_states and sym_type in _TYPE_TO_BEAM_DEPTH:
        max_depth = _TYPE_TO_BEAM_DEPTH[sym_type]
        for b_num, b_state in beam_states:
            if 1 <= b_num <= max_depth:
                b_el = ET.SubElement(note_el, "beam", number=str(int(b_num)))
                b_el.text = b_state

    emit_staccato = bool(staccato and not is_rest and not is_chord)
    emit_arpeggiate = bool(arpeggiate_dir in ("up", "down") and not is_rest and not tie_stop)
    if tie_start or tie_stop or tuplet_start or tuplet_stop or emit_staccato or emit_arpeggiate:
        notations = ET.SubElement(note_el, "notations")
        if tie_stop:
            ET.SubElement(notations, "tied", type="stop")
        if tie_start:
            ET.SubElement(notations, "tied", type="start")
        if tuplet_start:
            ET.SubElement(notations, "tuplet", type="start")
        if tuplet_stop:
            ET.SubElement(notations, "tuplet", type="stop")
        if emit_staccato:
            arts = ET.SubElement(notations, "articulations")
            ET.SubElement(arts, "staccato")
        if emit_arpeggiate:
            arp_attrs = {"direction": str(arpeggiate_dir)}
            if arpeggiate_number is not None:
                arp_attrs["number"] = str(int(arpeggiate_number))
            ET.SubElement(notations, "arpeggiate", arp_attrs)


def _emit_pedal_direction(parent: ET.Element, ptype: str, offset_div: int = 0) -> None:
    d_el = ET.SubElement(parent, "direction", placement="below")
    dt_el = ET.SubElement(d_el, "direction-type")
    ET.SubElement(dt_el, "pedal", type=ptype, line="yes")
    if offset_div != 0:
        ET.SubElement(d_el, "offset", sound="yes").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = "2"


def _emit_dynamic_direction(
    parent: ET.Element,
    marking: str,
    *,
    staff: int = 1,
    offset_div: int = 0,
) -> None:
    d_el = ET.SubElement(parent, "direction", placement="below")
    dt_el = ET.SubElement(d_el, "direction-type")
    dyn_el = ET.SubElement(dt_el, "dynamics")
    ET.SubElement(dyn_el, marking)
    if offset_div != 0:
        ET.SubElement(d_el, "offset", sound="yes").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = str(int(staff))


def _emit_wedge_direction(
    parent: ET.Element,
    wtype: str,
    *,
    staff: int = 1,
    offset_div: int = 0,
    number: Optional[int] = None,
) -> None:
    d_el = ET.SubElement(parent, "direction", placement="below")
    dt_el = ET.SubElement(d_el, "direction-type")
    w_attrs: Dict[str, str] = {"type": wtype}
    if number is not None and int(number) > 1:
        w_attrs["number"] = str(int(number))
    ET.SubElement(dt_el, "wedge", w_attrs)
    if offset_div != 0:
        ET.SubElement(d_el, "offset", sound="yes").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = str(int(staff))


def _emit_octave_shift_direction(
    parent: ET.Element,
    shift_type: str,
    *,
    placement: str,
    staff: int,
    size: int = 8,
    offset_div: int = 0,
    number: int = 1,
) -> None:
    d_el = ET.SubElement(parent, "direction", placement=placement)
    dt_el = ET.SubElement(d_el, "direction-type")
    ET.SubElement(
        dt_el,
        "octave-shift",
        type=shift_type,
        size=str(int(size)),
        number=str(int(number)),
    )
    if offset_div != 0:
        ET.SubElement(d_el, "offset", sound="yes").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = str(int(staff))


def _emit_words_direction(
    parent: ET.Element,
    text: str,
    *,
    placement: str,
    staff: int,
    font_style: Optional[str] = None,
    offset_div: int = 0,
) -> None:
    d_el = ET.SubElement(parent, "direction", placement=placement)
    dt_el = ET.SubElement(d_el, "direction-type")
    w_attrs: Dict[str, str] = {}
    if font_style:
        w_attrs["font-style"] = str(font_style)
    w_el = ET.SubElement(dt_el, "words", w_attrs)
    w_el.text = str(text)
    if offset_div != 0:
        ET.SubElement(d_el, "offset", sound="yes").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = str(int(staff))


def _emit_direction_payload(
    parent: ET.Element,
    kind: str,
    payload: object,
    staff: int,
    *,
    offset_div: int = 0,
) -> None:
    if kind == "pedal":
        _emit_pedal_direction(parent, str(payload), offset_div=offset_div)
    elif kind == "dynamics":
        _emit_dynamic_direction(parent, str(payload), staff=staff, offset_div=offset_div)
    elif kind == "wedge":
        if isinstance(payload, tuple):
            wtype, wnum = payload
        else:
            wtype, wnum = payload, None
        _emit_wedge_direction(
            parent,
            str(wtype),
            staff=staff,
            offset_div=offset_div,
            number=int(wnum) if wnum is not None else None,
        )
    elif kind == "octave_shift":
        if isinstance(payload, tuple) and len(payload) == 4:
            shift_type, placement, size, o_num = payload
        else:
            shift_type, placement, size = payload  # type: ignore[misc]
            o_num = 1
        _emit_octave_shift_direction(
            parent,
            str(shift_type),
            placement=str(placement),
            staff=staff,
            size=int(size),
            offset_div=offset_div,
            number=int(o_num),
        )
    elif kind == "arpeggio_text":
        text, placement, font_style = payload  # type: ignore[misc]
        _emit_words_direction(
            parent,
            str(text),
            placement=str(placement),
            staff=staff,
            font_style=str(font_style) if font_style else None,
            offset_div=offset_div,
        )


def _emit_forward(parent: ET.Element, gap_divs: int, staff: int, xml_voice: int) -> None:
    """Advance measure cursor silently in a secondary voice without emitting visible rests."""
    if gap_divs <= 0:
        return
    fw = ET.SubElement(parent, "forward")
    ET.SubElement(fw, "duration").text = str(int(gap_divs))
    ET.SubElement(fw, "voice").text = str(int(xml_voice))
    ET.SubElement(fw, "staff").text = str(int(staff))


def _emit_forward_with_directions(
    parent: ET.Element,
    start_div: int,
    end_div: int,
    staff: int,
    xml_voice: int,
    d_events: Sequence[Tuple[int, int, str, object, int]],
    d_ptr: int,
) -> int:
    """Advance `<forward>` across `[start_div, end_div)`, splitting cleanly at interior directions."""
    fwd_cur = int(start_div)
    target = int(end_div)
    while d_ptr < len(d_events) and d_events[d_ptr][0] < target:
        ev_div, _rk, kind, pl, ev_staff = d_events[d_ptr]
        if ev_div > fwd_cur:
            _emit_forward(parent, ev_div - fwd_cur, staff, xml_voice)
            fwd_cur = ev_div
        _emit_direction_payload(parent, kind, pl, ev_staff)
        d_ptr += 1
    if fwd_cur < target:
        _emit_forward(parent, target - fwd_cur, staff, xml_voice)
    return d_ptr


def _decompose_rest_span(
    start_div: int,
    end_div: int,
    beat_divs: int,
    *,
    ts_m: Optional[TimeSignature] = None,
    m_len: Optional[int] = None,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> List[Tuple[int, int]]:
    """Decompose `[start_div, end_div)` into clean, beat- and metre-respecting `(onset_div, dur_div)` rest spans."""
    ts_eff = ts_m if ts_m is not None else TimeSignature(4, 4)
    eff_len = int(m_len) if m_len is not None else max(int(end_div), int(round(ts_eff.quarters_per_bar * DIVISIONS_PER_QUARTER)))
    return _decompose_span_for_metre(
        start_div,
        end_div,
        ts_eff,
        beat_divs,
        eff_len,
        is_rest=True,
        is_pickup=is_pickup,
        phase_offset=phase_offset,
    )


def _emit_rests(
    parent: ET.Element,
    gap_divs: int,
    staff: int,
    xml_voice: int,
    cursor_div: int,
    beat_divs: int,
    *,
    ts_m: Optional[TimeSignature] = None,
    m_len: Optional[int] = None,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> None:
    """Fill a silent gap with clean, beat-respecting rests."""
    for _r_start, d in _decompose_rest_span(
        cursor_div,
        cursor_div + int(gap_divs),
        beat_divs,
        ts_m=ts_m,
        m_len=m_len,
        is_pickup=is_pickup,
        phase_offset=phase_offset,
    ):
        _append_note_element(parent, is_rest=True, dur_div=d, staff=staff, xml_voice=xml_voice)


def _emit_rests_with_directions(
    parent: ET.Element,
    start_div: int,
    end_div: int,
    staff: int,
    xml_voice: int,
    beat_divs: int,
    d_events: Sequence[Tuple[int, int, str, object, int]],
    d_ptr: int,
    *,
    use_forward: bool = False,
    ts_m: Optional[TimeSignature] = None,
    m_len: Optional[int] = None,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> int:
    """Emit silent time over `[start_div, end_div)` with directions aligned cleanly."""
    cur = int(start_div)
    target = int(end_div)
    if use_forward:
        return _emit_forward_with_directions(parent, cur, target, staff, xml_voice, d_events, d_ptr)

    while d_ptr < len(d_events) and d_events[d_ptr][0] <= cur:
        _emit_direction_payload(parent, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4])
        d_ptr += 1

    def _split_is_tuplet_free(a: int, b: int) -> bool:
        parts = _decompose_rest_span(
            a, b, beat_divs, ts_m=ts_m, m_len=m_len, is_pickup=is_pickup, phase_offset=phase_offset
        )
        return all(_DIV_TO_SYMBOL.get(int(d), ("quarter", 0, None))[2] is None for _, d in parts)

    # Split rests at clean non-pedal direction points (dynamics/wedges) when doing so produces
    # clean binary/dotted rests, and ALWAYS split at `<octave-shift>` endpoints so parsers never
    # snap an octave-shift to an earlier rest via `<offset>`.
    forced_splits = {
        ev_div
        for (ev_div, _rk, kind, _pl, _ev_st) in d_events[d_ptr:]
        if cur < ev_div < target and kind == "octave_shift"
    }
    cand_splits = sorted(
        {
            ev_div
            for (ev_div, _rk, kind, _pl, _ev_st) in d_events[d_ptr:]
            if cur < ev_div < target and kind != "pedal"
        }
    )
    sub_bounds: List[int] = [cur]
    for sp in cand_splits:
        if sp in forced_splits or (
            _split_is_tuplet_free(sub_bounds[-1], sp) and _split_is_tuplet_free(sp, target)
        ):
            sub_bounds.append(sp)
    sub_bounds.append(target)

    def _decompose_sub_rests(a: int, b: int) -> List[Tuple[int, int]]:
        if not forced_splits or _split_is_tuplet_free(a, b):
            return _decompose_rest_span(
                a,
                b,
                beat_divs,
                ts_m=ts_m,
                m_len=m_len,
                is_pickup=is_pickup,
                phase_offset=phase_offset,
            )
        # Decompose per beat chunk so triplet remainders like 16 (8 + 16 = 24) keep ternary bracket structure.
        ph = int(phase_offset)
        b_divs = max(1, int(beat_divs))
        b_cuts = [a]
        if b_divs > 0:
            step_b = (((a + ph) // b_divs) + 1) * b_divs - ph
            while step_b < b:
                if step_b > b_cuts[-1]:
                    b_cuts.append(step_b)
                step_b += b_divs
        b_cuts.append(b)
        chunks: List[Tuple[int, int]] = []
        for j in range(len(b_cuts) - 1):
            chunks.extend(
                _decompose_rest_span(
                    b_cuts[j],
                    b_cuts[j + 1],
                    beat_divs,
                    ts_m=ts_m,
                    m_len=m_len,
                    is_pickup=is_pickup,
                    phase_offset=phase_offset,
                )
            )
        return chunks

    sub_parts: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    flat_recs: List[Tuple[int, int, object]] = []
    for idx_b in range(len(sub_bounds) - 1):
        sub_a = sub_bounds[idx_b]
        sub_b = sub_bounds[idx_b + 1]
        parts = _decompose_sub_rests(sub_a, sub_b)
        sub_parts.append((sub_a, sub_b, parts))
        for r_start, r_dur in parts:
            flat_recs.append((r_start, r_dur, None))

    has_triplet_rest = any(
        _DIV_TO_SYMBOL.get(int(d), ("quarter", 0, None))[2] is not None for _s, d, _c in flat_recs
    )
    if has_triplet_rest and flat_recs:
        t_starts_r, t_stops_r = _compute_tuplet_brackets(
            flat_recs,
            phase_offset=phase_offset,
            is_rest_flags=[True] * len(flat_recs),
        )
    else:
        t_starts_r = [False] * len(flat_recs)
        t_stops_r = [False] * len(flat_recs)

    r_flat_idx = 0
    for sub_a, _sub_b, parts in sub_parts:
        while d_ptr < len(d_events) and d_events[d_ptr][0] <= sub_a:
            _emit_direction_payload(parent, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4])
            d_ptr += 1
        for r_start, r_dur in parts:
            r_end = r_start + r_dur
            while d_ptr < len(d_events) and d_events[d_ptr][0] <= r_start:
                _emit_direction_payload(parent, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4])
                d_ptr += 1
            while d_ptr < len(d_events) and r_start < d_events[d_ptr][0] < r_end:
                ev_div, _rk, kind, pl, ev_st = d_events[d_ptr]
                _emit_direction_payload(parent, kind, pl, ev_st, offset_div=ev_div - r_start)
                d_ptr += 1
            _append_note_element(
                parent,
                is_rest=True,
                dur_div=r_dur,
                staff=staff,
                xml_voice=xml_voice,
                tuplet_start=t_starts_r[r_flat_idx],
                tuplet_stop=t_stops_r[r_flat_idx],
            )
            r_flat_idx += 1
    return d_ptr


def _emit_rests_with_pedals(
    parent: ET.Element,
    start_div: int,
    end_div: int,
    staff: int,
    xml_voice: int,
    beat_divs: int,
    p_events: Sequence[Tuple[int, str]],
    p_ptr: int,
    *,
    use_forward: bool = False,
    ts_m: Optional[TimeSignature] = None,
    m_len: Optional[int] = None,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> int:
    """Emit silent time over `[start_div, end_div)`.

    - Secondary voices (`use_forward=True`) emit `<forward>` instead of visible rests.
    - Primary voices emit clean, unfragmented beat-aligned rests, anchoring any interior pedal
      `<direction>` events via MusicXML `<offset>` so pedal changes NEVER chop rests.
    """
    cur = int(start_div)
    target = int(end_div)
    if use_forward:
        _emit_forward(parent, target - cur, staff, xml_voice)
        return p_ptr

    while p_ptr < len(p_events) and p_events[p_ptr][0] <= cur:
        _emit_pedal_direction(parent, p_events[p_ptr][1])
        p_ptr += 1

    for r_start, r_dur in _decompose_rest_span(
        cur,
        target,
        beat_divs,
        ts_m=ts_m,
        m_len=m_len,
        is_pickup=is_pickup,
        phase_offset=phase_offset,
    ):
        r_end = r_start + r_dur
        while p_ptr < len(p_events) and p_events[p_ptr][0] <= r_start:
            _emit_pedal_direction(parent, p_events[p_ptr][1])
            p_ptr += 1
        while p_ptr < len(p_events) and r_start < p_events[p_ptr][0] < r_end:
            ev_div, ptype = p_events[p_ptr]
            _emit_pedal_direction(parent, ptype, offset_div=ev_div - r_start)
            p_ptr += 1
        _append_note_element(parent, is_rest=True, dur_div=r_dur, staff=staff, xml_voice=xml_voice)
    return p_ptr


@dataclass(frozen=True)
class _MeasureLayout:
    """Per-measure global division bounds and time signature (supports single- and mixed-metre pieces)."""

    first_measure: int
    last_measure: int
    starts: Dict[int, int]
    ends: Dict[int, int]
    time_sigs: Dict[int, TimeSignature]
    total_divs: int
    beat_divs: Optional[Dict[int, int]] = None
    tempo_qpb: Optional[Dict[int, float]] = None
    grid_qpb: Optional[Dict[int, float]] = None
    pickup_phase_div: int = 0

    def bounds(self, m: int) -> Tuple[int, int]:
        return self.starts[m], self.ends[m]

    def length(self, m: int) -> int:
        return self.ends[m] - self.starts[m]

    def beat_divs_for(self, m: int) -> int:
        if self.beat_divs is not None and m in self.beat_divs:
            return max(1, int(self.beat_divs[m]))
        ts_m = self.time_sigs[m]
        return max(1, int(round(ts_m.quarters_per_beat * DIVISIONS_PER_QUARTER)))

    def tempo_qpb_for(self, m: int) -> float:
        if self.tempo_qpb is not None and m in self.tempo_qpb:
            return max(0.0625, float(self.tempo_qpb[m]))
        return max(0.0625, float(self.time_sigs[m].quarters_per_beat))

    def grid_qpb_for(self, m: int) -> float:
        if self.grid_qpb is not None and m in self.grid_qpb:
            return max(0.0625, float(self.grid_qpb[m]))
        return self.tempo_qpb_for(m)

    def phase_offset_for(self, m: int) -> int:
        return int(self.pickup_phase_div) if m == 0 else 0

    def div_to_measure_rel(self, d: int) -> Tuple[int, int]:
        first_start = self.starts[self.first_measure]
        d_clamped = max(first_start, min(self.total_divs, int(d)))
        if d_clamped == self.total_divs:
            return self.last_measure, self.length(self.last_measure)
        lo, hi = self.first_measure, self.last_measure
        while lo < hi:
            mid = (lo + hi) // 2
            if d_clamped < self.ends[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo, max(0, min(self.length(lo), d_clamped - self.starts[lo]))


def _time_sig_for_bar(
    bar_0based: int,
    default_ts: TimeSignature,
    metre_segments: Optional[Sequence[Tuple[int, int, TimeSignature]]],
) -> TimeSignature:
    if not metre_segments:
        return default_ts
    for s_bar, e_bar, seg_ts in metre_segments:
        if s_bar <= bar_0based < e_bar:
            return seg_ts
    return metre_segments[-1][2]


def _sync_time_sig_for_measure_length(m_len: int, nominal_ts: TimeSignature) -> TimeSignature:
    """Return an explicit TimeSignature matching `m_len` whenever a non-pickup bar length differs."""
    nom_len = max(1, int(round(nominal_ts.quarters_per_bar * DIVISIONS_PER_QUARTER)))
    if m_len == nom_len or m_len <= 0:
        return nominal_ts
    if nominal_ts.is_compound or nominal_ts.denominator in (8, 16):
        if nominal_ts.denominator == 8:
            if m_len % 36 == 0 and m_len >= 36:
                return TimeSignature(3 * (m_len // 36), 8)
            if m_len % 12 == 0 and m_len >= 12:
                return TimeSignature(m_len // 12, 8)
        elif nominal_ts.denominator == 16 and m_len % 6 == 0 and m_len >= 6:
            return TimeSignature(m_len // 6, 16)
    if nominal_ts.denominator == 2 and m_len % 48 == 0 and m_len >= 48:
        return TimeSignature(m_len // 48, 2)
    if m_len % 24 == 0 and m_len >= 24:
        return TimeSignature(m_len // 24, 4)
    if m_len % 12 == 0 and m_len >= 12:
        return TimeSignature(m_len // 12, 8)
    if m_len % 6 == 0 and m_len >= 6:
        return TimeSignature(m_len // 6, 16)
    if m_len % 3 == 0 and m_len >= 3:
        return TimeSignature(m_len // 3, 32)
    return nominal_ts


def _build_measure_layout(
    result: ScoreResult,
    *,
    grid_v2: Optional[object] = None,
) -> _MeasureLayout:
    """Build exact contiguous per-measure `[start_div, end_div)` boundaries and per-measure time signatures.

    Preserves explicit bar boundaries (including pickups and mid-piece partial/irregular bars)
    from `metadata['bar_start_quarters']`, `BeatGridV2`, or `beat_grid.downbeat_indices`,
    trims unnecessary leading rest padding in `m0` (`implicit="yes"`) pickup measures,
    and synchronizes non-pickup measure `<time>` signatures when `m_len` differs from nominal.
    """
    meta = result.metadata if isinstance(result.metadata, dict) else {}
    grid = result.beat_grid
    grid_v2_obj = grid_v2 if grid_v2 is not None else meta.get("beat_grid_v2")
    if grid_v2_obj is None and hasattr(grid, "beat_to_quarter") and hasattr(grid, "metre_segments"):
        grid_v2_obj = grid

    raw_segs = meta.get("metre_segments")
    if not raw_segs and grid_v2_obj is not None and hasattr(grid_v2_obj, "measure_time_signatures"):
        raw_segs = grid_v2_obj.measure_time_signatures()
    metre_segments: Optional[List[Tuple[int, int, TimeSignature]]] = None
    if raw_segs:
        metre_segments = []
        for item in raw_segs:
            s_b, e_b, seg_ts = item
            if isinstance(seg_ts, str):
                seg_ts = TimeSignature.parse(seg_ts)
            metre_segments.append((int(s_b), int(e_b), seg_ts))

    v2_qpb_segments: Optional[List[Tuple[int, int, float]]] = None
    if grid_v2_obj is not None and getattr(grid_v2_obj, "metre_segments", None):
        v2_qpb_segments = [
            (int(seg.start_bar), int(seg.end_bar), max(0.0625, float(seg.quarters_per_beat)))
            for seg in getattr(grid_v2_obj, "metre_segments")
        ]

    raw_qpb_segs = meta.get("metre_qpb_segments")
    if not raw_qpb_segs and v2_qpb_segments:
        raw_qpb_segs = v2_qpb_segments
    qpb_segments: Optional[List[Tuple[int, int, float]]] = None
    if raw_qpb_segs:
        qpb_segments = [
            (int(s_b), int(e_b), max(0.0625, float(q)))
            for s_b, e_b, q in raw_qpb_segs
        ]

    ts0 = _time_sig_for_bar(0, grid.time_signature, metre_segments)
    qpb0 = _lookup_bar_qpb(0, ts0.quarters_per_beat, qpb_segments)
    pickup_beats = int(getattr(grid, "pickup_beats", 0))
    meta_pickup_q = meta.get("pickup_quarters")
    raw_bar_starts = meta.get("bar_start_quarters")

    explicit_bar_lens: Optional[Dict[int, int]] = None
    if (
        isinstance(raw_bar_starts, Sequence)
        and not isinstance(raw_bar_starts, (str, bytes))
        and len(raw_bar_starts) >= 2
    ):
        start_divs = [max(0, int(round(float(q) * DIVISIONS_PER_QUARTER))) for q in raw_bar_starts]
        parsed_bar_lens: Dict[int, int] = {}
        for m_idx in range(1, len(start_divs)):
            diff = start_divs[m_idx] - start_divs[m_idx - 1]
            if diff > 0:
                parsed_bar_lens[m_idx] = diff
        if parsed_bar_lens:
            explicit_bar_lens = parsed_bar_lens

    max_end_div = 0
    for nt in result.notes:
        on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
        if getattr(nt, "is_grace", False):
            # Grace notes do not consume time; +1 ensures a grace note placed on a bar downbeat
            # materializes that target bar without ever adding an extra bar mid-measure.
            max_end_div = max(max_end_div, on_d + 1)
        else:
            dur_d = max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER)))
            max_end_div = max(max_end_div, on_d + dur_d)

    has_explicit_bar_starts = (
        isinstance(raw_bar_starts, Sequence)
        and not isinstance(raw_bar_starts, (str, bytes))
        and len(raw_bar_starts) >= 1
    )

    def _resolve_pickup_bounds(pickup_qpb: float) -> Tuple[int, int, int]:
        if meta_pickup_q is not None:
            pu_divs = int(round(float(meta_pickup_q) * DIVISIONS_PER_QUARTER))
        elif has_explicit_bar_starts:
            pu_divs = max(0, int(round(float(raw_bar_starts[0]) * DIVISIONS_PER_QUARTER)))
        elif grid_v2_obj is not None and int(getattr(grid_v2_obj, "pickup_beats", 0)) > 0:
            pu_divs = int(
                round(float(grid_v2_obj.beat_to_quarter(float(grid_v2_obj.pickup_beats))) * DIVISIONS_PER_QUARTER)
            )
        elif pickup_beats > 0:
            pu_divs = int(round(pickup_beats * pickup_qpb * DIVISIONS_PER_QUARTER))
        else:
            pu_divs = 0

        pu_ons = [
            max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
            for nt in result.notes
            if pu_divs > 0 and max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER))) < pu_divs
        ]
        has_pu_ped = any(
            pu_divs > 0
            and int(round(pl.offset_quarter * DIVISIONS_PER_QUARTER)) > 0
            and int(round(pl.onset_quarter * DIVISIONS_PER_QUARTER)) < pu_divs
            for pl in result.pedal_lines
        )
        has_pu = bool(pu_divs > 0 and (pu_ons or has_pu_ped))
        eff_pu = pu_divs if has_pu else 0
        skip_pu = pu_divs if (pu_divs > 0 and not has_pu) else 0
        trim_s = 0
        if eff_pu > 0 and pu_ons:
            min_on = min(pu_ons)
            if 0 < min_on < eff_pu:
                trim_s = min_on
        return eff_pu, skip_pu, trim_s

    n_b_leg = len(getattr(grid, "beats_sec", ()))
    raw_dbs = getattr(grid, "downbeat_indices", ())
    valid_dbs_leg = sorted({int(i) for i in raw_dbs if 0 <= int(i) < n_b_leg})

    def _build_with_lens(
        explicit_lens: Optional[Dict[int, int]],
        *,
        grid_uses_nom_qpb: bool = False,
        grid_nom_by_bar: Optional[Dict[int, bool]] = None,
        grid_nom_by_regime: Optional[Dict[Tuple[int, int, float], bool]] = None,
        pickup_qpb: Optional[float] = None,
    ) -> _MeasureLayout:
        def _bar_uses_nom(bar_1idx: int, ts_b: TimeSignature, qpb_b: float) -> bool:
            if grid_nom_by_bar is not None and bar_1idx in grid_nom_by_bar:
                return bool(grid_nom_by_bar[bar_1idx])
            if grid_nom_by_regime is not None:
                reg_k = (ts_b.numerator, ts_b.denominator, round(float(qpb_b), 4))
                if reg_k in grid_nom_by_regime:
                    return bool(grid_nom_by_regime[reg_k])
            return bool(grid_uses_nom_qpb)

        bar1_nom = _bar_uses_nom(1, ts0, qpb0)
        pu_q = (
            float(pickup_qpb)
            if pickup_qpb is not None
            else (float(ts0.quarters_per_beat) if bar1_nom else float(qpb0))
        )
        eff_pickup_divs, silent_pickup_skip_divs, pu_trim_start = _resolve_pickup_bounds(pu_q)

        starts: Dict[int, int] = {}
        ends: Dict[int, int] = {}
        time_sigs: Dict[int, TimeSignature] = {}
        beat_divs_map: Dict[int, int] = {}
        tempo_qpb_map: Dict[int, float] = {}
        grid_qpb_map: Dict[int, float] = {}

        raw_pu_divs = eff_pickup_divs if eff_pickup_divs > 0 else silent_pickup_skip_divs
        pu_uses_nom_override: Optional[bool] = None
        if grid_v2_obj is not None:
            pu_grid_q = _lookup_bar_qpb(0, ts0.quarters_per_beat, v2_qpb_segments)
        else:
            pu_grid_q = float(ts0.quarters_per_beat) if bar1_nom else float(qpb0)
        if (
            grid_v2_obj is None
            and pickup_beats > 0
            and raw_pu_divs > 0
            and abs(qpb0 - ts0.quarters_per_beat) > 1e-4
        ):
            err_pu_nom = abs(raw_pu_divs - int(round(pickup_beats * ts0.quarters_per_beat * DIVISIONS_PER_QUARTER)))
            err_pu_qpb = abs(raw_pu_divs - int(round(pickup_beats * qpb0 * DIVISIONS_PER_QUARTER)))
            if err_pu_nom < err_pu_qpb:
                pu_grid_q = float(ts0.quarters_per_beat)
                pu_uses_nom_override = True
            elif err_pu_qpb < err_pu_nom:
                pu_grid_q = float(qpb0)
                pu_uses_nom_override = False
        grid_qpb_map[0] = pu_grid_q

        cur = silent_pickup_skip_divs
        if eff_pickup_divs > 0:
            starts[0] = pu_trim_start
            ends[0] = eff_pickup_divs
            time_sigs[0] = ts0
            beat_divs_map[0] = max(1, int(round(qpb0 * DIVISIONS_PER_QUARTER)))
            tempo_qpb_map[0] = float(qpb0)
            cur = eff_pickup_divs
            first_m = 0
        else:
            first_m = 1

        m = 1
        while True:
            nom_ts = _time_sig_for_bar(m - 1, grid.time_signature, metre_segments)
            nom_len = max(1, int(round(nom_ts.quarters_per_bar * DIVISIONS_PER_QUARTER)))
            m_len = explicit_lens[m] if (explicit_lens is not None and m in explicit_lens) else nom_len
            eff_ts = _sync_time_sig_for_measure_length(m_len, nom_ts)
            starts[m] = cur
            ends[m] = cur + m_len
            time_sigs[m] = eff_ts
            nom_qpb = _lookup_bar_qpb(m - 1, nom_ts.quarters_per_beat, qpb_segments)
            tempo_qpb_map[m] = float(nom_qpb)
            if grid_v2_obj is not None:
                m_grid_q = _lookup_bar_qpb(m - 1, nom_ts.quarters_per_beat, v2_qpb_segments)
            else:
                m_grid_q = float(nom_ts.quarters_per_beat) if _bar_uses_nom(m, nom_ts, nom_qpb) else float(nom_qpb)
            if (
                len(valid_dbs_leg) < 2
                and pu_uses_nom_override is not None
                and (nom_ts.numerator, nom_ts.denominator) == (ts0.numerator, ts0.denominator)
            ):
                m_grid_q = float(nom_ts.quarters_per_beat) if pu_uses_nom_override else float(nom_qpb)
            if (
                grid_v2_obj is None
                and explicit_lens is not None
                and m in explicit_lens
                and m < len(valid_dbs_leg)
                and abs(nom_qpb - nom_ts.quarters_per_beat) > 1e-4
                and round(nom_ts.quarters_per_bar / max(0.0625, nom_qpb)) != nom_ts.beats_per_bar
            ):
                db_beats_m = valid_dbs_leg[m] - valid_dbs_leg[m - 1]
                if db_beats_m > 0:
                    err_m_nom = abs(m_len - int(round(db_beats_m * nom_ts.quarters_per_beat * DIVISIONS_PER_QUARTER)))
                    err_m_qpb = abs(m_len - int(round(db_beats_m * nom_qpb * DIVISIONS_PER_QUARTER)))
                    if err_m_nom < err_m_qpb:
                        m_grid_q = float(nom_ts.quarters_per_beat)
                    elif err_m_qpb < err_m_nom:
                        m_grid_q = float(nom_qpb)
            grid_qpb_map[m] = m_grid_q
            if (eff_ts.numerator, eff_ts.denominator) != (nom_ts.numerator, nom_ts.denominator):
                if (
                    (nom_ts.is_compound or nom_ts.denominator in (8, 16))
                    and eff_ts.denominator == 8
                    and (m_len % 36) == 0
                ):
                    qpb_m = 1.5
                elif (
                    (nom_ts.is_compound or nom_ts.denominator in (8, 16))
                    and eff_ts.denominator == 16
                    and (m_len % 18) == 0
                ):
                    qpb_m = 0.75
                else:
                    qpb_m = eff_ts.quarters_per_beat
            else:
                qpb_m = nom_qpb
            beat_divs_map[m] = max(1, int(round(qpb_m * DIVISIONS_PER_QUARTER)))
            cur += m_len
            if cur >= max_end_div:
                break
            m += 1

        # OSMD 3.0.0 never draws a local <time> change on bar 1 right after an implicit pickup
        # carrying its own <time>. Keep bar 0 and bar 1 time signatures consistent cleanly.
        if first_m == 0 and 1 in time_sigs:
            t0_sig = (time_sigs[0].numerator, time_sigs[0].denominator)
            t1_sig = (time_sigs[1].numerator, time_sigs[1].denominator)
            if t1_sig != t0_sig:
                t2_sig = (
                    (time_sigs[2].numerator, time_sigs[2].denominator)
                    if 2 in time_sigs
                    else t0_sig
                )
                ts0_nom_len = max(1, int(round(time_sigs[0].quarters_per_bar * DIVISIONS_PER_QUARTER)))
                len1 = ends[1] - starts[1]
                if t2_sig == t0_sig and len1 < ts0_nom_len:
                    time_sigs[1] = time_sigs[0]
                    beat_divs_map[1] = max(1, int(round(tempo_qpb_map[1] * DIVISIONS_PER_QUARTER)))
                else:
                    time_sigs[0] = time_sigs[1]

        return _MeasureLayout(
            first_measure=first_m,
            last_measure=m,
            starts=starts,
            ends=ends,
            time_sigs=time_sigs,
            total_divs=cur,
            beat_divs=beat_divs_map,
            tempo_qpb=tempo_qpb_map,
            grid_qpb=grid_qpb_map,
            pickup_phase_div=pu_trim_start,
        )

    # Pre-check per-(metre, display-pulse) regime whether a legacy BeatGrid's downbeat_indices
    # ticks at nominal ts.quarters_per_beat rather than a display metre_qpb_segments override.
    leg_cand_qpb: Dict[int, int] = {}
    leg_cand_nom: Dict[int, int] = {}
    leg_nom_by_bar: Dict[int, bool] = {}
    leg_nom_by_regime: Dict[Tuple[int, int, float], bool] = {}
    if grid_v2_obj is None and len(valid_dbs_leg) >= 2:
        bar_sig_map: Dict[int, Tuple[int, int, float, int]] = {}
        bar_nom_len_map: Dict[int, int] = {}
        has_display_override_cand = False
        for m_idx in range(1, len(valid_dbs_leg)):
            bar_0 = m_idx - 1
            db_beats = valid_dbs_leg[m_idx] - valid_dbs_leg[m_idx - 1]
            if db_beats <= 0:
                continue
            ts_m = _time_sig_for_bar(bar_0, grid.time_signature, metre_segments)
            qpb_m = _lookup_bar_qpb(bar_0, ts_m.quarters_per_beat, qpb_segments)
            sig_m = (ts_m.numerator, ts_m.denominator, round(float(qpb_m), 4), db_beats)
            bar_sig_map[m_idx] = sig_m
            bar_nom_len_map[m_idx] = int(round(ts_m.quarters_per_bar * DIVISIONS_PER_QUARTER))
            leg_cand_qpb[m_idx] = max(1, int(round(db_beats * qpb_m * DIVISIONS_PER_QUARTER)))
            if (
                abs(qpb_m - ts_m.quarters_per_beat) > 1e-4
                and round(ts_m.quarters_per_bar / max(0.0625, qpb_m)) != ts_m.beats_per_bar
            ):
                leg_cand_nom[m_idx] = max(1, int(round(db_beats * ts_m.quarters_per_beat * DIVISIONS_PER_QUARTER)))
                has_display_override_cand = True
            else:
                leg_cand_nom[m_idx] = leg_cand_qpb[m_idx]

        if leg_cand_qpb and has_display_override_cand:
            # Group bars whose nominal vs display pulse diverge into contiguous (ts, qpb, db_beats) runs.
            override_runs: List[Tuple[Tuple[int, int, float, int], List[int]]] = []
            cur_sig: Optional[Tuple[int, int, float, int]] = None
            cur_bars: List[int] = []
            for m_idx in sorted(leg_cand_qpb.keys()):
                if leg_cand_nom[m_idx] == leg_cand_qpb[m_idx]:
                    if cur_bars and cur_sig is not None:
                        override_runs.append((cur_sig, cur_bars))
                        cur_sig = None
                        cur_bars = []
                    continue
                sig_m = bar_sig_map[m_idx]
                if cur_sig == sig_m:
                    cur_bars.append(m_idx)
                else:
                    if cur_bars and cur_sig is not None:
                        override_runs.append((cur_sig, cur_bars))
                    cur_sig = sig_m
                    cur_bars = [m_idx]
            if cur_bars and cur_sig is not None:
                override_runs.append((cur_sig, cur_bars))

            n_runs = len(override_runs)
            locked_choices: Dict[int, bool] = {}
            if explicit_bar_lens:
                for r_idx, (_, r_bars) in enumerate(override_runs):
                    common_r = [m_i for m_i in r_bars if m_i in explicit_bar_lens]
                    if common_r:
                        err_nom_r = sum(abs(explicit_bar_lens[m_i] - leg_cand_nom[m_i]) for m_i in common_r)
                        err_qpb_r = sum(abs(explicit_bar_lens[m_i] - leg_cand_qpb[m_i]) for m_i in common_r)
                        if err_nom_r != err_qpb_r:
                            locked_choices[r_idx] = err_nom_r < err_qpb_r

            free_runs = [r_idx for r_idx in range(n_runs) if r_idx not in locked_choices]
            best_choices: List[bool] = [locked_choices.get(r_idx, False) for r_idx in range(n_runs)]

            if free_runs:
                note_spans: List[Tuple[int, int, int]] = []
                for nt in result.notes:
                    if nt.measure < 0:
                        continue
                    on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
                    end_d = on_d + max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER)))
                    note_spans.append((on_d, end_d, nt.measure))

                has_open_final_bar = (len(valid_dbs_leg) >= 2 and valid_dbs_leg[-1] < n_b_leg - 1)
                max_decl_m = max(leg_cand_qpb.keys()) + (1 if has_open_final_bar else 0)

                def _score_run_choices(choices_vec: Sequence[bool]) -> Tuple[int, int, int, int]:
                    bar_map: Dict[int, bool] = {}
                    reg_map: Dict[Tuple[int, int, float], bool] = {}
                    for r_idx, (sig_r, r_bars) in enumerate(override_runs):
                        flag_r = bool(choices_vec[r_idx])
                        reg_map[(sig_r[0], sig_r[1], sig_r[2])] = flag_r
                        for m_i in r_bars:
                            bar_map[m_i] = flag_r
                    cand_c = {
                        m_i: (leg_cand_nom[m_i] if bar_map.get(m_i, False) else leg_cand_qpb[m_i])
                        for m_i in leg_cand_qpb
                    }
                    bar_hits_c = sum(
                        1
                        for m_i, b_len in cand_c.items()
                        if abs(b_len - bar_nom_len_map[m_i]) <= 1
                    )
                    lay_c = _build_with_lens(cand_c, grid_nom_by_bar=bar_map, grid_nom_by_regime=reg_map)
                    valid_cand_bounds = (bar_hits_c > 0) or (max_end_div > 0 and max_end_div == sum(cand_c.values()))
                    no_ovf_c = 1 if (lay_c.last_measure <= max_decl_m and valid_cand_bounds) else 0
                    full_hits_c = 0
                    note_hits_c = 0
                    for on_d, end_d, n_m in note_spans:
                        cm = lay_c.div_to_measure_rel(on_d)[0]
                        if cm == n_m:
                            note_hits_c += 1
                            if n_m >= 1 and end_d <= lay_c.ends[n_m]:
                                full_hits_c += 1
                    return (note_hits_c, no_ovf_c, bar_hits_c, full_hits_c)

                if len(free_runs) <= 6:
                    best_score: Optional[Tuple[int, int, int, int]] = None
                    for mask in range(1 << len(free_runs)):
                        trial = [locked_choices.get(r_idx, False) for r_idx in range(n_runs)]
                        for bit, r_idx in enumerate(free_runs):
                            trial[r_idx] = bool((mask >> bit) & 1)
                        sc = _score_run_choices(trial)
                        if best_score is None or sc > best_score:
                            best_score = sc
                            best_choices = trial
                else:
                    for r_idx in free_runs:
                        _, r_bars = override_runs[r_idx]
                        nom_h = sum(1 for m_i in r_bars if abs(leg_cand_nom[m_i] - bar_nom_len_map[m_i]) <= 1)
                        qpb_h = sum(1 for m_i in r_bars if abs(leg_cand_qpb[m_i] - bar_nom_len_map[m_i]) <= 1)
                        best_choices[r_idx] = nom_h > qpb_h
                    best_score = _score_run_choices(best_choices)
                    for _ in range(2):
                        improved = False
                        for r_idx in free_runs:
                            trial = list(best_choices)
                            trial[r_idx] = not trial[r_idx]
                            sc = _score_run_choices(trial)
                            if sc > best_score or (sc == best_score and not trial[r_idx] and best_choices[r_idx]):
                                best_score = sc
                                best_choices = trial
                                improved = True
                        if not improved:
                            break

            for r_idx, (sig_r, r_bars) in enumerate(override_runs):
                flag_r = bool(best_choices[r_idx])
                leg_nom_by_regime[(sig_r[0], sig_r[1], sig_r[2])] = flag_r
                for m_i in r_bars:
                    leg_nom_by_bar[m_i] = flag_r

    # Priority 1: Explicit bar_start_quarters in metadata
    if explicit_bar_lens is not None:
        return _build_with_lens(
            explicit_bar_lens,
            grid_nom_by_bar=leg_nom_by_bar,
            grid_nom_by_regime=leg_nom_by_regime,
        )

    # Priority 2: Authoritative BeatGridV2 (direct on result.beat_grid or in metadata)
    if grid_v2_obj is not None:
        n_b = len(getattr(grid_v2_obj, "beats_sec", ()))
        valid_dbs = sorted({int(i) for i in getattr(grid_v2_obj, "downbeat_indices", ()) if 0 <= int(i) < n_b})
        if len(valid_dbs) >= 2:
            bar_lens = {}
            for m_idx in range(1, len(valid_dbs)):
                q_s = float(grid_v2_obj.beat_to_quarter(float(valid_dbs[m_idx - 1])))
                q_e = float(grid_v2_obj.beat_to_quarter(float(valid_dbs[m_idx])))
                diff = int(round(q_e * DIVISIONS_PER_QUARTER)) - int(round(q_s * DIVISIONS_PER_QUARTER))
                if diff > 0:
                    bar_lens[m_idx] = diff
            if bar_lens:
                return _build_with_lens(bar_lens)

    # Priority 3: Explicit downbeat_indices on legacy BeatGrid (including BeatGridV2.to_legacy_beat_grid())
    if len(valid_dbs_leg) >= 2:
        if leg_cand_qpb:
            cand_lens = {
                m_i: (leg_cand_nom[m_i] if leg_nom_by_bar.get(m_i, False) else leg_cand_qpb[m_i])
                for m_i in leg_cand_qpb
            }
        else:
            cand_lens = {}
            for m_idx in range(1, len(valid_dbs_leg)):
                bar_0 = m_idx - 1
                db_beats = valid_dbs_leg[m_idx] - valid_dbs_leg[m_idx - 1]
                if db_beats <= 0:
                    continue
                ts_m = _time_sig_for_bar(bar_0, grid.time_signature, metre_segments)
                qpb_m = _lookup_bar_qpb(bar_0, ts_m.quarters_per_beat, qpb_segments)
                cand_lens[m_idx] = max(1, int(round(db_beats * qpb_m * DIVISIONS_PER_QUARTER)))
        if cand_lens:
            explicit_layout = _build_with_lens(
                cand_lens,
                grid_nom_by_bar=leg_nom_by_bar,
                grid_nom_by_regime=leg_nom_by_regime,
            )
            nominal_layout = _build_with_lens(
                None,
                grid_nom_by_bar=leg_nom_by_bar,
                grid_nom_by_regime=leg_nom_by_regime,
            )
            if explicit_layout == nominal_layout:
                return explicit_layout

            has_mixed_metre = bool(
                metre_segments and len({(s[2].numerator, s[2].denominator) for s in metre_segments}) > 1
            )
            if not has_mixed_metre:
                return explicit_layout

            # In mixed-metre pieces with a legacy BeatGrid, verify downbeat_indices isn't a stale
            # uniform single-metre dummy grid (by checking alignment with quantized note measures).
            exp_matches = 0
            nom_matches = 0
            for nt in result.notes:
                if nt.measure < 0:
                    continue
                on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
                if explicit_layout.div_to_measure_rel(on_d)[0] == nt.measure:
                    exp_matches += 1
                if nominal_layout.div_to_measure_rel(on_d)[0] == nt.measure:
                    nom_matches += 1
            if nom_matches > exp_matches:
                return nominal_layout
            if exp_matches > nom_matches:
                return explicit_layout

            db_steps = {valid_dbs_leg[k] - valid_dbs_leg[k - 1] for k in range(1, len(valid_dbs_leg))}
            seg_bpbs = {s[2].beats_per_bar for s in (metre_segments or ())}
            if db_steps == {grid.time_signature.beats_per_bar} and len(seg_bpbs) > 1:
                return nominal_layout
            return explicit_layout

    return _build_with_lens(None)


def _resolve_same_onset_voice_lanes(notes: Sequence[QuantizedNote]) -> List[int]:
    """Assign non-colliding voice lanes when notes in the same `(staff, voice)` share an onset with unequal durations.

    - Notes at the same `(staff, voice, onset_div)` with the SAME quantized duration remain together
      in one voice so they export as a standard `<chord/>`.
    - Notes at the same `(staff, voice, onset_div)` with DIFFERENT quantized durations split cleanly
      into unoccupied voice lanes on the same staff (preferring standard piano lanes 1..4 per staff,
      then non-colliding overflow lanes if all 4 are simultaneously occupied).
    - Does NOT mutate `notes` and does NOT touch single-duration onsets (preserving different-onset
      clamping behavior).
    """
    n = len(notes)
    eff_voices = [max(1, int(nt.voice)) for nt in notes]
    if n < 2:
        return eff_voices

    on_divs = [max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER))) for nt in notes]
    dur_divs = [max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER))) for nt in notes]

    buckets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    voice_onsets: Dict[Tuple[int, int], set[int]] = defaultdict(set)
    for idx, nt in enumerate(notes):
        if getattr(nt, "is_grace", False):
            continue
        sv = (int(nt.staff), eff_voices[idx])
        buckets[(sv[0], sv[1], on_divs[idx])].append(idx)
        voice_onsets[sv].add(on_divs[idx])

    conflict_keys = [
        key for key, idxs in buckets.items()
        if len({dur_divs[i] for i in idxs}) > 1
    ]
    if not conflict_keys:
        return eff_voices

    sorted_onsets: Dict[Tuple[int, int], List[int]] = {
        sv: sorted(ons) for sv, ons in voice_onsets.items()
    }
    # Map (staff, voice) -> dict of {note_idx: (start_div, end_div)}
    occupied: Dict[Tuple[int, int], Dict[int, Tuple[int, int]]] = defaultdict(dict)
    for idx, nt in enumerate(notes):
        if getattr(nt, "is_grace", False):
            continue
        occupied[(int(nt.staff), eff_voices[idx])][idx] = (on_divs[idx], on_divs[idx] + dur_divs[idx])

    def _lane_free(staff: int, lane: int, s_d: int, e_d: int) -> bool:
        for os_d, oe_d in occupied.get((staff, lane), {}).values():
            if os_d < e_d and oe_d > s_d:
                return False
        return True

    for staff, orig_v, on_d in sorted(conflict_keys):
        idxs = buckets[(staff, orig_v, on_d)]
        dur_groups: Dict[int, List[int]] = defaultdict(list)
        for i in idxs:
            dur_groups[dur_divs[i]].append(i)
        if len(dur_groups) <= 1:
            continue

        # Find next distinct onset strictly after on_d in orig_v
        ons_list = sorted_onsets.get((staff, orig_v), [])
        next_on = 10**12
        for candidate_on in ons_list:
            if candidate_on > on_d:
                next_on = candidate_on
                break

        fitting = [d for d in dur_groups if on_d + d <= next_on]
        if fitting:
            keep_dur = max(fitting)
        else:
            keep_dur = min(dur_groups.keys())

        # Move every other duration group (keeping same-duration notes grouped together as a chord)
        # to the lowest-numbered free voice lane on the same staff.
        for d in sorted(dur_groups.keys(), reverse=True):
            if d == keep_dur:
                continue
            grp_idxs = dur_groups[d]
            grp_end = on_d + d

            chosen_lane: Optional[int] = None
            preferred = [v for v in (1, 2, 3, 4) if v != orig_v]
            for cand_v in preferred:
                if _lane_free(staff, cand_v, on_d, grp_end):
                    chosen_lane = cand_v
                    break
            if chosen_lane is None:
                cand_v = 5
                while not _lane_free(staff, cand_v, on_d, grp_end):
                    cand_v += 1
                chosen_lane = cand_v

            for i in grp_idxs:
                occupied[(staff, orig_v)].pop(i, None)
                eff_voices[i] = chosen_lane
                occupied[(staff, chosen_lane)][i] = (on_d, grp_end)

    return eff_voices


def _extract_grace_notes(
    result: ScoreResult,
    layout: _MeasureLayout,
) -> Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]]:
    """Extract `is_grace=True` notes indexed by `(measure, staff, voice) -> onset_div -> list`."""
    grace_by_msv: Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for order_idx, nt in enumerate(result.notes):
        if not getattr(nt, "is_grace", False):
            continue
        step, alter, octave = _resolve_note_spelling(nt.pitch, nt.step, nt.alter, nt.octave)
        on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
        m, rel_on = layout.div_to_measure_rel(on_d)
        staff = int(nt.staff)
        voice = max(1, int(nt.voice))
        grace_by_msv[(m, staff, voice)][rel_on].append(
            _MeasureGraceNote(
                measure=m,
                onset_div=rel_on,
                global_onset_div=on_d,
                onset_sec=float(nt.onset_sec),
                pitch=int(nt.pitch),
                step=step,
                alter=alter,
                octave=octave,
                staff=staff,
                voice=voice,
                order_idx=order_idx,
            )
        )
    return grace_by_msv


def _split_notes_into_measures(
    result: ScoreResult,
    layout: Optional[_MeasureLayout] = None,
    arpeggiate_by_index: Optional[Mapping[int, str]] = None,
    arpeggiate_group_by_index: Optional[Mapping[int, int]] = None,
) -> Tuple[Dict[int, List[_MeasureNoteSeg]], _MeasureLayout]:
    """Split all non-grace quantized notes into measure-aligned segments, tagging each note with a tie_group_id."""
    if layout is None:
        layout = _build_measure_layout(result)
    segs_by_measure: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)

    if not result.notes:
        return segs_by_measure, layout

    eff_voices = _resolve_same_onset_voice_lanes(result.notes)

    for group_id, nt in enumerate(result.notes):
        if getattr(nt, "is_grace", False):
            continue
        step, alter, octave = _resolve_note_spelling(nt.pitch, nt.step, nt.alter, nt.octave)
        on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
        dur_d = max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER)))
        end_d = on_d + dur_d
        v_lane = eff_voices[group_id]
        arp_dir = arpeggiate_by_index.get(group_id) if arpeggiate_by_index is not None else None
        arp_gid = arpeggiate_group_by_index.get(group_id) if arpeggiate_group_by_index is not None else None

        cur_d = on_d
        is_first_seg = True
        while cur_d < end_d:
            m, _ = layout.div_to_measure_rel(cur_d)
            m_start, m_end = layout.bounds(m)
            if cur_d < m_start:
                cur_d = m_start
            seg_end = min(end_d, m_end)
            if seg_end <= cur_d:
                break
            ts_m = layout.time_sigs[m]
            b_divs = layout.beat_divs_for(m)
            m_len = m_end - m_start
            parts = _decompose_span_for_metre(
                cur_d - m_start,
                seg_end - m_start,
                ts_m,
                b_divs,
                m_len,
                is_rest=False,
                is_pickup=(m == 0),
                phase_offset=layout.phase_offset_for(m),
            )
            for p_on, pdur in parts:
                segs_by_measure[m].append(
                    _MeasureNoteSeg(
                        measure=m,
                        onset_div=p_on,
                        global_onset_div=m_start + p_on,
                        dur_div=pdur,
                        pitch=nt.pitch,
                        step=step,
                        alter=alter,
                        octave=octave,
                        staff=nt.staff,
                        voice=v_lane,
                        tie_group_id=group_id,
                        arpeggiate_dir=arp_dir if is_first_seg else None,
                        arpeggiate_group_id=arp_gid if is_first_seg else None,
                    )
                )
                is_first_seg = False
            cur_d = seg_end

    return segs_by_measure, layout


def _clone_seg(
    seg: _MeasureNoteSeg,
    *,
    onset_div: Optional[int] = None,
    global_onset_div: Optional[int] = None,
    dur_div: Optional[int] = None,
    voice: Optional[int] = None,
    tie_start: Optional[bool] = None,
    tie_stop: Optional[bool] = None,
    staccato: Optional[bool] = None,
    arpeggiate_dir: Optional[str] = None,
    arpeggiate_group_id: Optional[int] = None,
) -> _MeasureNoteSeg:
    return _MeasureNoteSeg(
        measure=seg.measure,
        onset_div=seg.onset_div if onset_div is None else onset_div,
        global_onset_div=seg.global_onset_div if global_onset_div is None else global_onset_div,
        dur_div=seg.dur_div if dur_div is None else dur_div,
        pitch=seg.pitch,
        step=seg.step,
        alter=seg.alter,
        octave=seg.octave,
        staff=seg.staff,
        voice=seg.voice if voice is None else voice,
        tie_group_id=seg.tie_group_id,
        tie_start=seg.tie_start if tie_start is None else tie_start,
        tie_stop=seg.tie_stop if tie_stop is None else tie_stop,
        accidental=seg.accidental,
        staccato=seg.staccato if staccato is None else staccato,
        arpeggiate_dir=seg.arpeggiate_dir if arpeggiate_dir is None else arpeggiate_dir,
        arpeggiate_group_id=seg.arpeggiate_group_id if arpeggiate_group_id is None else arpeggiate_group_id,
    )


def _lane_interval_free(
    intervals: Sequence[Tuple[int, int]],
    start_d: int,
    end_d: int,
) -> bool:
    for os_d, oe_d in intervals:
        if os_d < end_d and oe_d > start_d:
            return False
    return True


def _build_reconciled_chord_records(
    segs_by_measure: Dict[int, List[_MeasureNoteSeg]],
    layout: _MeasureLayout,
) -> Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]]:
    """Build non-overlapping chord records per `(measure, staff, voice)` and reconcile exact contiguous ties.

    - Never silently drops colliding fresh attacks (e.g., same-pitch quantized collisions or cursor overflows):
      tied tails superseded by a fresh re-attack at the exact same pitch/voice/onset stop cleanly, while
      colliding fresh attacks/chords are allocated to non-colliding overflow voice lanes on the same staff.
    - Decomposes clamped durations in metre- and beat-aware fashion (no illegal `whole` in `9/8`/`12/8`).
    - Guarantees `tie_start` / `tie_stop` are emitted ONLY between truly contiguous segments from the same
      original note (`tie_group_id`) with zero intervening rests or orphan ties.
    """
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]] = {}
    all_emitted_by_group: Dict[Tuple[int, int, int, int], List[_MeasureNoteSeg]] = defaultdict(list)

    first_g_on_by_group: Dict[int, int] = {}
    max_g_end_by_group: Dict[int, int] = {}
    orig_spans_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    reserved_spans_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    for m_k, m_segs in segs_by_measure.items():
        for seg in m_segs:
            gid = seg.tie_group_id
            prev_g = first_g_on_by_group.get(gid)
            if prev_g is None or seg.global_onset_div < prev_g:
                first_g_on_by_group[gid] = seg.global_onset_div
            seg_g_end = seg.global_onset_div + seg.dur_div
            if seg_g_end > max_g_end_by_group.get(gid, 0):
                max_g_end_by_group[gid] = seg_g_end
            orig_spans_by_msv[(m_k, seg.staff, max(1, int(seg.voice)))].append(
                (seg.onset_div, seg.onset_div + seg.dur_div, gid)
            )

    def _future_lane_free(
        staff: int,
        cand_v: int,
        m_from: int,
        g_end_target: int,
        exclude_gids: set[int],
    ) -> bool:
        for mk in range(m_from + 1, layout.last_measure + 1):
            mk_s, mk_e = layout.bounds(mk)
            if mk_s >= g_end_target:
                break
            rel_e = min(mk_e - mk_s, g_end_target - mk_s)
            if rel_e <= 0:
                continue
            for os_d, oe_d, gid in orig_spans_by_msv.get((mk, staff, cand_v), ()):
                if gid not in exclude_gids and os_d < rel_e and oe_d > 0:
                    return False
            for os_d, oe_d, gid in reserved_spans_by_msv.get((mk, staff, cand_v), ()):
                if gid not in exclude_gids and os_d < rel_e and oe_d > 0:
                    return False
        return True

    def _reserve_future_lane(
        staff: int,
        cand_v: int,
        m_from: int,
        g_end_target: int,
        gid: int,
    ) -> None:
        for mk in range(m_from + 1, layout.last_measure + 1):
            mk_s, mk_e = layout.bounds(mk)
            if mk_s >= g_end_target:
                break
            rel_e = min(mk_e - mk_s, g_end_target - mk_s)
            if rel_e > 0:
                reserved_spans_by_msv[(mk, staff, cand_v)].append((0, rel_e, gid))

    def _is_fresh(seg: _MeasureNoteSeg) -> bool:
        return seg.global_onset_div == first_g_on_by_group.get(seg.tie_group_id, seg.global_onset_div)

    # Track last bar-end voice per (tie_group_id, pitch, staff) so cross-barline overflow ties match voice.
    last_bar_end_voice: Dict[Tuple[int, int, int], int] = {}

    for m in range(layout.first_measure, layout.last_measure + 1):
        m_start, m_end = layout.bounds(m)
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        ts_m = layout.time_sigs[m]
        beat_divs = layout.beat_divs_for(m)

        by_staff: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)
        for seg in segs_by_measure.get(m, []):
            by_staff[seg.staff].append(seg)

        new_bar_end_voice: Dict[Tuple[int, int, int], int] = {}

        for staff, staff_segs in sorted(by_staff.items()):
            has_fresh_in_bar = {
                (seg.tie_group_id, seg.pitch) for seg in staff_segs if _is_fresh(seg)
            }
            live_entry_voice: Dict[Tuple[int, int], int] = {}
            for seg in staff_segs:
                if seg.onset_div < 0:
                    seg.onset_div = 0
                    seg.global_onset_div = m_start
                elif seg.onset_div >= m_len:
                    seg.onset_div = max(0, m_len - 1)
                    seg.dur_div = min(seg.dur_div, m_len - seg.onset_div)
                    seg.global_onset_div = m_start + seg.onset_div
                if not _is_fresh(seg) and seg.onset_div == 0:
                    prev_v = last_bar_end_voice.get((seg.tie_group_id, seg.pitch, staff))
                    if prev_v is not None:
                        live_entry_voice[(seg.tie_group_id, seg.pitch)] = prev_v

            live_staff_segs: List[_MeasureNoteSeg] = []
            for seg in staff_segs:
                g_key = (seg.tie_group_id, seg.pitch)
                if not _is_fresh(seg) and g_key not in has_fresh_in_bar:
                    entry_v = live_entry_voice.get(g_key)
                    if entry_v is None:
                        # Cross-bar continuation was already severed in the previous bar; drop dead tail.
                        continue
                    seg.voice = entry_v
                live_staff_segs.append(seg)

            by_v: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)
            for seg in live_staff_segs:
                by_v[max(1, int(seg.voice))].append(seg)

            lane_records: Dict[int, List[Tuple[int, int, List[_MeasureNoteSeg]]]] = defaultdict(list)
            lane_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            overflow_segs: List[_MeasureNoteSeg] = []

            # Stage A: resolve primary voices in ascending order without advancing/truncating onsets.
            phase_m = layout.phase_offset_for(m)
            for orig_v in sorted(by_v.keys()):
                by_on: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)
                for s in by_v[orig_v]:
                    by_on[s.onset_div].append(s)
                onsets = sorted(by_on.keys())
                rerouted_chains: set[Tuple[int, int]] = set()
                live_end_in_orig: Dict[Tuple[int, int], int] = {
                    g_key: 0
                    for g_key, ev in live_entry_voice.items()
                    if ev == orig_v and g_key not in has_fresh_in_bar
                }
                cursor = 0

                for idx_o, on_d in enumerate(onsets):
                    raw_segs = []
                    for s in by_on[on_d]:
                        g_key = (s.tie_group_id, s.pitch)
                        if g_key in rerouted_chains:
                            if _is_fresh(s) or s.onset_div > 0:
                                overflow_segs.append(s)
                        elif not _is_fresh(s) and live_end_in_orig.get(g_key) != on_d:
                            # Continuation was already clamped/superseded earlier in this bar; drop dead tail.
                            continue
                        else:
                            raw_segs.append(s)
                    if not raw_segs:
                        continue

                    if on_d < cursor:
                        for s in raw_segs:
                            g_key = (s.tie_group_id, s.pitch)
                            if not _is_fresh(s) and g_key in live_end_in_orig:
                                live_end_in_orig.pop(g_key, None)
                                continue
                            rerouted_chains.add(g_key)
                            overflow_segs.append(s)
                        continue

                    raw_segs.sort(
                        key=lambda x: (
                            0 if _is_fresh(x) else 1,
                            x.pitch,
                            x.dur_div,
                            x.tie_group_id,
                        )
                    )

                    # Deduplicate identical pitches at this exact (staff, voice, onset) BEFORE lookahead
                    # so a discarded tied tail cannot artificially shorten a fresh re-attack.
                    deduped: List[_MeasureNoteSeg] = []
                    seen_by_pitch: Dict[int, _MeasureNoteSeg] = {}
                    for seg in raw_segs:
                        prev_s = seen_by_pitch.get(seg.pitch)
                        if prev_s is None:
                            seen_by_pitch[seg.pitch] = seg
                            deduped.append(seg)
                        elif _is_fresh(prev_s) and not _is_fresh(seg):
                            # Fresh key re-attack supersedes tied tail in the same voice
                            live_end_in_orig.pop((seg.tie_group_id, seg.pitch), None)
                            continue
                        else:
                            rerouted_chains.add((seg.tie_group_id, seg.pitch))
                            overflow_segs.append(seg)

                    # Next onset strictly ahead that still has non-rerouted, live segments
                    nxt_on = m_len
                    for k_nxt in range(idx_o + 1, len(onsets)):
                        cand_on = onsets[k_nxt]
                        if any(
                            (s.tie_group_id, s.pitch) not in rerouted_chains
                            and (
                                _is_fresh(s)
                                or live_end_in_orig.get((s.tie_group_id, s.pitch)) is not None
                            )
                            for s in by_on[cand_on]
                        ):
                            nxt_on = cand_on
                            break

                    # Resolve any unequal durations at this onset (e.g., cross-bar tie meeting fresh chord)
                    max_avail = min(m_len - on_d, max(1, nxt_on - on_d))
                    distinct_durs = sorted({s.dur_div for s in deduped})
                    if len(distinct_durs) > 1:
                        all_cont_durs = sorted({s.dur_div for s in deduped if not _is_fresh(s)})
                        if all_cont_durs:
                            cont_fit = [d for d in all_cont_durs if d <= max_avail]
                            keep_dur = max(cont_fit) if cont_fit else min(all_cont_durs)
                        else:
                            fitting = [d for d in distinct_durs if d <= max_avail]
                            keep_dur = max(fitting) if fitting else distinct_durs[0]
                        stay_chord: List[_MeasureNoteSeg] = []
                        for seg in deduped:
                            if seg.dur_div == keep_dur:
                                stay_chord.append(seg)
                            else:
                                g_key = (seg.tie_group_id, seg.pitch)
                                if not _is_fresh(seg):
                                    live_end_in_orig.pop(g_key, None)
                                else:
                                    rerouted_chains.add(g_key)
                                    overflow_segs.append(seg)
                    else:
                        stay_chord = deduped

                    if len(stay_chord) > 1:
                        cont_g_ends = [
                            max_g_end_by_group.get(s.tie_group_id, m_end)
                            for s in stay_chord
                            if not _is_fresh(s)
                        ]
                        if cont_g_ends:
                            keep_g_end = cont_g_ends[0]
                            filtered_chord: List[_MeasureNoteSeg] = []
                            for seg in stay_chord:
                                seg_g_end = max_g_end_by_group.get(seg.tie_group_id, m_end)
                                if _is_fresh(seg) and seg_g_end != keep_g_end:
                                    rerouted_chains.add((seg.tie_group_id, seg.pitch))
                                    overflow_segs.append(seg)
                                else:
                                    filtered_chord.append(seg)
                            stay_chord = filtered_chord

                    if not stay_chord:
                        continue

                    raw_dur = stay_chord[0].dur_div
                    eff_dur = max(1, min(raw_dur, max_avail))
                    if eff_dur == raw_dur and raw_dur in _DIV_TO_SYMBOL:
                        emit_parts = [(on_d, raw_dur)]
                    else:
                        emit_parts = _decompose_span_for_metre(
                            on_d,
                            on_d + eff_dur,
                            ts_m,
                            beat_divs,
                            m_len,
                            is_rest=False,
                            is_pickup=(m == 0),
                            phase_offset=phase_m,
                        )

                    for p_on, p_dur in emit_parts:
                        part_segs: List[_MeasureNoteSeg] = []
                        g_on = m_start + p_on
                        for c in stay_chord:
                            cloned = _clone_seg(
                                c,
                                onset_div=p_on,
                                global_onset_div=g_on,
                                dur_div=p_dur,
                                voice=orig_v,
                                tie_start=False,
                                tie_stop=False,
                            )
                            part_segs.append(cloned)
                            all_emitted_by_group[(cloned.tie_group_id, cloned.pitch, staff, orig_v)].append(
                                cloned
                            )
                            if p_on + p_dur == m_len:
                                new_bar_end_voice[(cloned.tie_group_id, cloned.pitch, staff)] = orig_v
                        lane_records[orig_v].append((p_on, p_dur, part_segs))
                        lane_intervals[orig_v].append((p_on, p_on + p_dur))
                    cursor = on_d + eff_dur
                    for c in stay_chord:
                        g_key = (c.tie_group_id, c.pitch)
                        if eff_dur == raw_dur:
                            live_end_in_orig[g_key] = cursor
                        else:
                            live_end_in_orig.pop(g_key, None)

            # Stage B: place overflowing / duplicate-pitch chains into free voice lanes on the same staff
            if overflow_segs:
                chain_map: Dict[Tuple[int, int, int], List[_MeasureNoteSeg]] = defaultdict(list)
                for s in overflow_segs:
                    chain_map[(s.tie_group_id, s.pitch, max(1, int(s.voice)))].append(s)

                chains = list(chain_map.values())
                chains.sort(
                    key=lambda ch: (
                        min(s.onset_div for s in ch),
                        -sum(s.dur_div for s in ch),
                        ch[0].pitch,
                        ch[0].tie_group_id,
                    )
                )

                # Index exact `(onset, dur)` slots per lane for single-segment `<chord/>` sharing
                slot_lookup: Dict[Tuple[int, int, int], List[_MeasureNoteSeg]] = {}
                for lv, recs in lane_records.items():
                    for r_on, r_dur, r_segs in recs:
                        slot_lookup[(lv, r_on, r_dur)] = r_segs

                for ch in chains:
                    ch.sort(key=lambda s: s.onset_div)
                    norm_segs: List[_MeasureNoteSeg] = []
                    for s in ch:
                        s_end = min(m_len, max(s.onset_div + 1, s.onset_div + s.dur_div))
                        if s.dur_div == (s_end - s.onset_div) and s.dur_div in _DIV_TO_SYMBOL:
                            norm_segs.append(s)
                        else:
                            for p_on, p_dur in _decompose_span_for_metre(
                                s.onset_div,
                                s_end,
                                ts_m,
                                beat_divs,
                                m_len,
                                is_rest=False,
                                is_pickup=(m == 0),
                                phase_offset=phase_m,
                            ):
                                norm_segs.append(
                                    _clone_seg(
                                        s,
                                        onset_div=p_on,
                                        global_onset_div=m_start + p_on,
                                        dur_div=p_dur,
                                    )
                                )
                    if not norm_segs:
                        continue

                    c_on = norm_segs[0].onset_div
                    c_end = max(s.onset_div + s.dur_div for s in norm_segs)
                    orig_v = max(1, int(norm_segs[0].voice))
                    pred_v = last_bar_end_voice.get((norm_segs[0].tie_group_id, norm_segs[0].pitch, staff))

                    base_prefs = [v for v in (1, 2, 3, 4) if v != orig_v] + [orig_v]
                    if pred_v is not None:
                        base_prefs = [pred_v] + [v for v in base_prefs if v != pred_v]

                    # Allow joining an existing secondary chord slot at identical `(on, dur)` if single-segment
                    # and neither note creates a mismatched post-barline continuation duration or future collision.
                    joined_slot = False
                    if len(norm_segs) == 1:
                        seg0 = norm_segs[0]
                        seg0_bar_end = (seg0.onset_div + seg0.dur_div == m_len)
                        seg0_g_end = max_g_end_by_group.get(seg0.tie_group_id, m_end)
                        seg0_rem_after = max(0, seg0_g_end - m_end)
                        join_candidates = [v for v in sorted(lane_records.keys()) if v > 1]
                        if pred_v is not None and pred_v in join_candidates:
                            join_candidates = [pred_v] + [v for v in join_candidates if v != pred_v]
                        for cand_v in join_candidates:
                            slot = slot_lookup.get((cand_v, seg0.onset_div, seg0.dur_div))
                            if slot is not None and all(x.pitch != seg0.pitch for x in slot) and (
                                not seg0_bar_end
                                or (
                                    all(
                                        max(0, max_g_end_by_group.get(x.tie_group_id, m_end) - m_end) == seg0_rem_after
                                        for x in slot
                                    )
                                    and (
                                        seg0_rem_after == 0
                                        or _future_lane_free(
                                            staff,
                                            cand_v,
                                            m,
                                            seg0_g_end,
                                            {seg0.tie_group_id} | {x.tie_group_id for x in slot},
                                        )
                                    )
                                )
                            ):
                                placed = _clone_seg(
                                    seg0,
                                    voice=cand_v,
                                    tie_start=False,
                                    tie_stop=False,
                                )
                                slot.append(placed)
                                slot.sort(key=lambda x: x.pitch)
                                all_emitted_by_group[
                                    (placed.tie_group_id, placed.pitch, staff, cand_v)
                                ].append(placed)
                                if placed.onset_div + placed.dur_div == m_len:
                                    new_bar_end_voice[(placed.tie_group_id, placed.pitch, staff)] = cand_v
                                    if seg0_rem_after > 0:
                                        _reserve_future_lane(staff, cand_v, m, seg0_g_end, placed.tie_group_id)
                                joined_slot = True
                                break
                    if joined_slot:
                        continue

                    tail_g_end = max_g_end_by_group.get(norm_segs[0].tie_group_id, m_end)
                    crosses_bar_out = (c_end == m_len) and (tail_g_end > m_end)
                    own_gids = {norm_segs[0].tie_group_id}

                    chosen_lane: Optional[int] = None
                    for cand_v in base_prefs:
                        if _lane_interval_free(lane_intervals.get(cand_v, ()), c_on, c_end) and (
                            not crosses_bar_out or _future_lane_free(staff, cand_v, m, tail_g_end, own_gids)
                        ):
                            chosen_lane = cand_v
                            break
                    if chosen_lane is None:
                        cand_v = 5
                        while not (
                            _lane_interval_free(lane_intervals.get(cand_v, ()), c_on, c_end)
                            and (not crosses_bar_out or _future_lane_free(staff, cand_v, m, tail_g_end, own_gids))
                        ):
                            cand_v += 1
                        chosen_lane = cand_v
                    if crosses_bar_out:
                        _reserve_future_lane(staff, chosen_lane, m, tail_g_end, norm_segs[0].tie_group_id)

                    for seg in norm_segs:
                        placed = _clone_seg(
                            seg,
                            voice=chosen_lane,
                            tie_start=False,
                            tie_stop=False,
                        )
                        lane_records[chosen_lane].append((placed.onset_div, placed.dur_div, [placed]))
                        slot_lookup[(chosen_lane, placed.onset_div, placed.dur_div)] = (
                            lane_records[chosen_lane][-1][2]
                        )
                        lane_intervals[chosen_lane].append(
                            (placed.onset_div, placed.onset_div + placed.dur_div)
                        )
                        all_emitted_by_group[
                            (placed.tie_group_id, placed.pitch, staff, chosen_lane)
                        ].append(placed)
                        if placed.onset_div + placed.dur_div == m_len:
                            new_bar_end_voice[(placed.tie_group_id, placed.pitch, staff)] = chosen_lane

            for v_lane, recs in lane_records.items():
                if recs:
                    recs.sort(key=lambda r: r[0])
                    records_by_msv[(m, staff, v_lane)] = recs

        last_bar_end_voice = new_bar_end_voice

    # Reconcile ties strictly on realized contiguous segments; drop any disconnected continuation tail
    # so clamping never creates a phantom re-attack.
    dropped_seg_ids: set[int] = set()
    for seg_list in all_emitted_by_group.values():
        if not seg_list:
            continue
        seg_list.sort(key=lambda s: s.global_onset_div)
        if not _is_fresh(seg_list[0]):
            # Disconnected continuation tail (no owning fresh attack in this voice) must never re-attack
            for seg in seg_list:
                dropped_seg_ids.add(id(seg))
            continue
        if len(seg_list) < 2:
            continue
        broken = False
        for i in range(len(seg_list) - 1):
            a = seg_list[i]
            b = seg_list[i + 1]
            if not broken and a.global_onset_div + a.dur_div == b.global_onset_div:
                a.tie_start = True
                b.tie_stop = True
            else:
                broken = True
                dropped_seg_ids.add(id(b))

    if dropped_seg_ids:
        for key, chord_records in list(records_by_msv.items()):
            cleaned: List[Tuple[int, int, List[_MeasureNoteSeg]]] = []
            for on_d, dur_d, uniq_chord in chord_records:
                kept = [c for c in uniq_chord if id(c) not in dropped_seg_ids]
                if kept:
                    cleaned.append((on_d, dur_d, kept))
            if cleaned:
                records_by_msv[key] = cleaned
            else:
                records_by_msv.pop(key, None)

    return records_by_msv


def _tidy_micro_rests(
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
    grace_by_msv: Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]],
    layout: _MeasureLayout,
    *,
    blocked_cross_bar_measures: Optional[Mapping[int, bool] | set[int]] = None,
    pedal_divs: Optional[Sequence[Tuple[int, int]]] = None,
) -> None:
    """Absorb tiny post-release gaps into readable durations/staccatos and snap micro-offset grace notes."""
    blocked_cross = set(blocked_cross_bar_measures) if blocked_cross_bar_measures else set()
    merged_pedals = list(pedal_divs) if pedal_divs else []
    # Phase 1: snap grace notes sitting 1..3 ticks before next chord onset / beat / barline
    for m in range(layout.first_measure, layout.last_measure + 1):
        m_start = layout.starts[m]
        m_len = layout.length(m)
        if m_len <= 0:
            continue
        beat_divs = layout.beat_divs_for(m)
        phase_off = layout.phase_offset_for(m)
        for (mk, staff, voice), gmap in list(grace_by_msv.items()):
            if mk != m or not gmap:
                continue
            recs = records_by_msv.get((m, staff, voice), [])
            spans = [(on_d, on_d + dur_d) for on_d, dur_d, _ in recs]
            for g_on in sorted(list(gmap.keys())):
                if any(c_on <= g_on < c_end for c_on, c_end in spans):
                    continue
                nxt_on = min((c_on for c_on, _ in spans if c_on > g_on), default=None)
                if nxt_on is not None:
                    if 0 < nxt_on - g_on <= 3:
                        moved = gmap.pop(g_on)
                        for g in moved:
                            g.onset_div = nxt_on
                            g.global_onset_div = m_start + nxt_on
                        gmap.setdefault(nxt_on, []).extend(moved)
                else:
                    nxt_recs = records_by_msv.get((m + 1, staff, voice))
                    if (
                        m not in blocked_cross
                        and 0 < m_len - g_on <= 2
                        and m < layout.last_measure
                        and nxt_recs
                        and nxt_recs[0][0] == 0
                    ):
                        moved = gmap.pop(g_on)
                        nxt_start = layout.starts[m + 1]
                        for g in moved:
                            g.measure = m + 1
                            g.onset_div = 0
                            g.global_onset_div = nxt_start
                        grace_by_msv.setdefault((m + 1, staff, voice), {}).setdefault(0, []).extend(moved)
                    else:
                        beat_next = min(m_len, (((g_on + phase_off) // beat_divs) + 1) * beat_divs - phase_off)
                        if 0 < beat_next - g_on <= 3:
                            moved = gmap.pop(g_on)
                            for g in moved:
                                g.onset_div = beat_next
                                g.global_onset_div = m_start + beat_next
                            gmap.setdefault(beat_next, []).extend(moved)

    # Phase 2: absorb micro-gaps and short detached tails within each (measure, staff, voice)
    for (m, staff, voice), recs in list(records_by_msv.items()):
        if not recs:
            continue
        m_start = layout.starts[m]
        m_len = layout.length(m)
        if m_len <= 0:
            continue
        ts_m = layout.time_sigs[m]
        beat_divs = layout.beat_divs_for(m)
        phase_off = layout.phase_offset_for(m)
        is_secondary = voice > 1
        max_detach_gap = min(6, max(3, beat_divs // 4))
        grace_ons = sorted(grace_by_msv.get((m, staff, voice), {}).keys())

        # Group contiguous tied chord chains inside this measure/voice
        chains: List[List[Tuple[int, int, List[_MeasureNoteSeg]]]] = []
        for rec in recs:
            if chains:
                prev_rec = chains[-1][-1]
                prev_segs = prev_rec[2]
                cur_segs = rec[2]
                if (
                    prev_rec[0] + prev_rec[1] == rec[0]
                    and len(prev_segs) == len(cur_segs)
                    and all(s.tie_start for s in prev_segs)
                    and all(s.tie_stop for s in cur_segs)
                    and {(s.tie_group_id, s.pitch) for s in prev_segs}
                    == {(s.tie_group_id, s.pitch) for s in cur_segs}
                ):
                    chains[-1].append(rec)
                    continue
            chains.append([rec])

        new_recs: List[Tuple[int, int, List[_MeasureNoteSeg]]] = []
        for idx_c, ch in enumerate(chains):
            c_on = ch[0][0]
            c_end = ch[-1][0] + ch[-1][1]
            orig_total = c_end - c_on
            has_barline_tie_in = any(s.tie_stop for s in ch[0][2])
            has_barline_tie_out = any(s.tie_start for s in ch[-1][2])
            if has_barline_tie_out:
                new_recs.extend(ch)
                continue

            nxt_chain_on = chains[idx_c + 1][0][0] if idx_c + 1 < len(chains) else m_len
            grace_barrier = min((g for g in grace_ons if c_end <= g < nxt_chain_on), default=m_len)
            nxt_lim = min(nxt_chain_on, grace_barrier, m_len)
            if nxt_lim <= c_end:
                new_recs.extend(ch)
                continue

            abs_end = c_end + phase_off
            beat_end = (
                min(m_len, (((abs_end // beat_divs) + 1) * beat_divs) - phase_off)
                if (abs_end % beat_divs != 0)
                else min(m_len, c_end + beat_divs)
            )
            candidates: List[int] = []
            if nxt_lim - c_end <= max_detach_gap and (
                (((c_end - 1 + phase_off) // beat_divs) == ((nxt_lim - 1 + phase_off) // beat_divs))
                or (nxt_lim - c_end <= 3)
            ):
                candidates.append(nxt_lim)
            if abs_end % beat_divs != 0 and beat_end <= nxt_lim and (beat_end - c_end) <= max_detach_gap:
                if beat_end not in candidates:
                    candidates.append(beat_end)
            if not is_secondary and abs_end % beat_divs != 0 and beat_divs in (24, 36):
                sub_next = (((abs_end // 12) + 1) * 12) - phase_off
                if sub_next < beat_end and sub_next <= nxt_lim and (sub_next - c_end) <= max_detach_gap:
                    if sub_next not in candidates:
                        candidates.append(sub_next)

            chosen_parts: Optional[List[Tuple[int, int]]] = None
            chosen_end = c_end
            old_min_dur = min(r[1] for r in ch)
            old_parts_len = len(ch)

            for cand_end in candidates:
                gap = cand_end - c_end
                if not (1 <= gap <= max_detach_gap):
                    continue
                if is_secondary and cand_end != nxt_lim:
                    continue
                if cand_end < nxt_lim and not is_secondary:
                    rest_hor = min(nxt_lim, beat_end)
                    old_r = _decompose_rest_span(
                        c_end,
                        rest_hor,
                        beat_divs,
                        ts_m=ts_m,
                        m_len=m_len,
                        is_pickup=(m == 0),
                        phase_offset=phase_off,
                    )
                    new_r = _decompose_rest_span(
                        cand_end,
                        rest_hor,
                        beat_divs,
                        ts_m=ts_m,
                        m_len=m_len,
                        is_pickup=(m == 0),
                        phase_offset=phase_off,
                    )
                    if len(new_r) >= len(old_r):
                        continue

                new_parts = _decompose_span_for_metre(
                    c_on,
                    cand_end,
                    ts_m,
                    beat_divs,
                    m_len,
                    is_rest=False,
                    is_pickup=(m == 0),
                    phase_offset=phase_off,
                )
                new_min_dur = min(pd for _, pd in new_parts)
                clean_simplify = len(new_parts) < old_parts_len or (
                    len(new_parts) == old_parts_len and new_min_dur >= old_min_dur
                )
                clean_beat_closure = (
                    gap <= 3
                    and cand_end == min(nxt_lim, beat_end)
                    and ((c_on + phase_off) // beat_divs == (cand_end - 1 + phase_off) // beat_divs)
                    and new_min_dur >= 6
                )
                if clean_simplify or clean_beat_closure:
                    chosen_parts = new_parts
                    chosen_end = cand_end
                    break

            if chosen_parts is None:
                new_recs.extend(ch)
                continue

            chosen_total = chosen_end - c_on
            gap_g_start = m_start + c_end
            gap_g_end = m_start + chosen_end
            gap_under_pedal = bool(
                merged_pedals
                and any(ps <= gap_g_start and gap_g_end <= pe for ps, pe in merged_pedals)
            )
            is_staccato = (
                not is_secondary
                and not has_barline_tie_in
                and not has_barline_tie_out
                and len(chosen_parts) == 1
                and chosen_total >= 12
                and not gap_under_pedal
                and float(orig_total) < 0.55 * float(chosen_total)
            )
            tmpl_segs = ch[0][2]
            for p_idx, (p_on, p_dur) in enumerate(chosen_parts):
                t_start = p_idx < len(chosen_parts) - 1
                part_segs = [
                    _clone_seg(
                        s,
                        onset_div=p_on,
                        global_onset_div=m_start + p_on,
                        dur_div=p_dur,
                        tie_start=t_start,
                        tie_stop=s.tie_stop if p_idx == 0 else True,
                        staccato=bool(is_staccato and p_idx == 0),
                    )
                    for s in tmpl_segs
                ]
                new_recs.append((p_on, p_dur, part_segs))

        records_by_msv[(m, staff, voice)] = new_recs


def _relocate_grace_notes_inside_held_notes(
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
    grace_by_msv: Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]],
    layout: _MeasureLayout,
) -> None:
    """Move grace notes lying strictly inside a same-voice held note to a free voice lane so onset is exact."""
    def _spans_onset(recs: Sequence[Tuple[int, int, List[_MeasureNoteSeg]]], g_on: int) -> bool:
        return any(on_d < g_on < on_d + dur_d for on_d, dur_d, _ in recs)

    for (m, staff, voice) in sorted(list(grace_by_msv.keys())):
        if not (layout.first_measure <= m <= layout.last_measure):
            continue
        gmap = grace_by_msv.get((m, staff, voice))
        if not gmap:
            continue
        own_recs = records_by_msv.get((m, staff, voice), [])
        if not own_recs:
            continue
        for g_on in sorted(list(gmap.keys())):
            if not _spans_onset(own_recs, g_on):
                continue
            cand_v = 1
            while cand_v == voice or _spans_onset(records_by_msv.get((m, staff, cand_v), ()), g_on):
                cand_v += 1
            moved = gmap.pop(g_on)
            for g in moved:
                g.voice = cand_v
            grace_by_msv.setdefault((m, staff, cand_v), {}).setdefault(g_on, []).extend(moved)
        if not gmap:
            grace_by_msv.pop((m, staff, voice), None)


def _fix_chord_augmented_unisons_in_records(
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
    key_by_measure: Mapping[int, Tuple[int, str]],
    grace_by_msv: Optional[Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]]] = None,
) -> None:
    """Safeguard: respell simultaneous same-voice augmented unisons (`E5 + E#5 -> E5 + F5`) across full tie chains and grace chords."""
    chain_by_key: Dict[Tuple[int, int, int, int], List[_MeasureNoteSeg]] = defaultdict(list)
    for (_m, staff, voice), recs in records_by_msv.items():
        for _on_d, _dur_d, uniq_chord in recs:
            for seg in uniq_chord:
                chain_by_key[(seg.tie_group_id, seg.pitch, staff, voice)].append(seg)

    for (m, staff, voice) in sorted(records_by_msv.keys()):
        raw_kf, raw_km = key_by_measure.get(m, (0, "major"))
        kf, km = int(raw_kf), str(raw_km or "major")
        for _on_d, _dur_d, uniq_chord in records_by_msv[(m, staff, voice)]:
            if len(uniq_chord) < 2:
                continue
            pitches = [int(s.pitch) for s in uniq_chord]
            spellings = [(s.step, int(s.alter), int(s.octave)) for s in uniq_chord]
            mut_mask = [not s.tie_stop for s in uniq_chord]
            if not any(mut_mask):
                continue
            resolved = resolve_chord_augmented_unison_spellings(
                pitches,
                spellings,
                key_fifths=kf,
                key_mode=km,
                mutable_mask=mut_mask,
            )
            for seg, old_sp, new_sp in zip(uniq_chord, spellings, resolved):
                if new_sp != old_sp:
                    for linked in chain_by_key.get((seg.tie_group_id, seg.pitch, staff, voice), (seg,)):
                        linked.step, linked.alter, linked.octave = new_sp

    if grace_by_msv:
        for (m, staff, voice) in sorted(grace_by_msv.keys()):
            raw_kf, raw_km = key_by_measure.get(m, (0, "major"))
            kf, km = int(raw_kf), str(raw_km or "major")
            for g_list in grace_by_msv[(m, staff, voice)].values():
                if len(g_list) < 2:
                    continue
                for cl in _cluster_grace_notes(g_list):
                    if len(cl) < 2:
                        continue
                    pitches = [int(g.pitch) for g in cl]
                    spellings = [(g.step, int(g.alter), int(g.octave)) for g in cl]
                    resolved = resolve_chord_augmented_unison_spellings(
                        pitches,
                        spellings,
                        key_fifths=kf,
                        key_mode=km,
                    )
                    for g, old_sp, new_sp in zip(cl, spellings, resolved):
                        if new_sp != old_sp:
                            g.step, g.alter, g.octave = new_sp


def _key_for_bar(
    bar_0based: int,
    default_fifths: int,
    default_mode: str,
    key_segments: Optional[Sequence[Tuple[int, int, int, str]]],
) -> Tuple[int, str]:
    if not key_segments:
        return max(-7, min(7, int(default_fifths))), str(default_mode or "major")
    for s_b, e_b, seg_f, seg_m in key_segments:
        if s_b <= bar_0based < e_b:
            mode = str(seg_m) if str(seg_m) in ("major", "minor") else "major"
            return max(-7, min(7, int(seg_f))), mode
    last_f, last_m = key_segments[-1][2], key_segments[-1][3]
    mode = str(last_m) if str(last_m) in ("major", "minor") else "major"
    return max(-7, min(7, int(last_f))), mode


def _tempo_for_bar(
    bar_0based: int,
    default_bpm: float,
    tempo_segments: Optional[Sequence[Tuple[int, int, float]]],
) -> float:
    if not tempo_segments:
        return float(np.clip(default_bpm, 20.0, 300.0))
    for s_b, e_b, seg_bpm in tempo_segments:
        if s_b <= bar_0based < e_b:
            return float(np.clip(seg_bpm, 20.0, 300.0))
    return float(np.clip(tempo_segments[-1][2], 20.0, 300.0))


def _beat_to_sec_for_grid(grid: object, beat_pos: float) -> float:
    """Evaluate `beat_to_sec` uniformly on both `BeatGrid` and `BeatGridV2`."""
    fn = getattr(grid, "beat_to_sec", None)
    if callable(fn):
        return float(fn(beat_pos))
    beats = getattr(grid, "beats_sec", ())
    med_bpm = float(getattr(grid, "tempo_bpm_median", 120.0))
    if not beats:
        return float(beat_pos) * (60.0 / max(med_bpm, 1e-3))
    if len(beats) == 1:
        return float(beats[0]) + float(beat_pos) * (60.0 / max(med_bpm, 1e-3))
    if beat_pos <= 0.0:
        return float(beats[0]) + float(beat_pos) * max(float(beats[1]) - float(beats[0]), 1e-3)
    if beat_pos >= len(beats) - 1:
        return float(beats[-1]) + (float(beat_pos) - (len(beats) - 1)) * max(
            float(beats[-1]) - float(beats[-2]),
            1e-3,
        )
    idx = int(beat_pos)
    frac = float(beat_pos) - idx
    return float(beats[idx]) + frac * (float(beats[idx + 1]) - float(beats[idx]))


def _resolve_tempo_by_measure(
    result: ScoreResult,
    unfolded_layout: _MeasureLayout,
    measure_pairs: Sequence[Tuple[int, int]],
    tempo_segments: Optional[Sequence[Tuple[int, int, float]]],
) -> Dict[int, float]:
    """Resolve display-beat BPM per output measure aligned to `<metronome><beat-unit>`.

    Always evaluates section/regime tempos over the full unfolded timeline so repeat folding
    never alters tempo estimates on retained repeat bodies.
    """
    raw_default = float(getattr(result.beat_grid, "tempo_bpm_median", 120.0))
    if not math.isfinite(raw_default):
        raw_default = 120.0

    if tempo_segments:
        return {
            out_m: _tempo_for_bar(max(0, um_k - 1), raw_default, tempo_segments)
            for out_m, um_k in measure_pairs
        }

    if not measure_pairs:
        return {}

    base_bpm = float(np.clip(raw_default, 20.0, 300.0))
    u_first = unfolded_layout.first_measure
    u_last = unfolded_layout.last_measure
    u_all = list(range(u_first, u_last + 1))
    u_pos_bars = [um for um in u_all if um >= 1]

    has_pulse_mismatch = any(
        abs(unfolded_layout.grid_qpb_for(um) - unfolded_layout.tempo_qpb_for(um)) > 1e-4
        for um in u_all
    )
    if not has_pulse_mismatch and len(u_pos_bars) < 8:
        return {out_m: base_bpm for out_m, _ in measure_pairs}

    meta = result.metadata if isinstance(result.metadata, dict) else {}
    grid = result.beat_grid
    grid_v2 = meta.get("beat_grid_v2")
    if grid_v2 is None and hasattr(grid, "quarter_to_beat"):
        grid_v2 = grid

    beats_sec = np.asarray(getattr(grid, "beats_sec", ()), dtype=np.float64)
    ibis = np.diff(beats_sec) if len(beats_sec) >= 2 else np.empty(0, dtype=np.float64)
    good_ibis = ibis[np.isfinite(ibis) & (ibis > 1e-3)]
    med_ibi_bpm = (60.0 / float(np.median(good_ibis))) if len(good_ibis) > 0 else None

    u_bar_grid_bpm: Dict[int, float] = {}
    if med_ibi_bpm is not None:
        b_pos: Dict[int, float] = {}
        if grid_v2 is not None and hasattr(grid_v2, "quarter_to_beat"):
            for um in u_all:
                b_pos[um] = float(
                    grid_v2.quarter_to_beat(unfolded_layout.starts[um] / float(DIVISIONS_PER_QUARTER))
                )
            b_pos[u_last + 1] = float(
                grid_v2.quarter_to_beat(unfolded_layout.total_divs / float(DIVISIONS_PER_QUARTER))
            )
        else:
            q0 = max(0.0625, unfolded_layout.grid_qpb_for(0 if u_first == 1 else u_first))
            cur_b = (unfolded_layout.starts[u_first] / float(DIVISIONS_PER_QUARTER)) / q0
            b_pos[u_first] = cur_b
            for um in u_all:
                cur_b += (unfolded_layout.length(um) / float(DIVISIONS_PER_QUARTER)) / max(
                    0.0625, unfolded_layout.grid_qpb_for(um)
                )
                b_pos[um + 1] = cur_b

        for um in u_pos_bars:
            d_beats = b_pos[um + 1] - b_pos[um]
            d_sec = _beat_to_sec_for_grid(grid, b_pos[um + 1]) - _beat_to_sec_for_grid(grid, b_pos[um])
            if d_beats > 1e-4 and d_sec > 1e-3 and math.isfinite(d_sec):
                u_bar_grid_bpm[um] = float(np.clip((60.0 * d_beats) / d_sec, 5.0, 1200.0))

    raw_base_bpm = float(np.clip(raw_default, 5.0, 1200.0))
    ref_um = next(
        (
            um
            for um in u_pos_bars
            if abs(unfolded_layout.grid_qpb_for(um) - unfolded_layout.tempo_qpb_for(um)) > 1e-4
        ),
        u_pos_bars[0] if u_pos_bars else u_first,
    )
    ref_ratio = unfolded_layout.grid_qpb_for(ref_um) / max(0.0625, unfolded_layout.tempo_qpb_for(ref_um))
    ref_grid_bpm = u_bar_grid_bpm.get(ref_um, med_ibi_bpm)
    base_is_display_unit = False
    if med_ibi_bpm is not None and ref_grid_bpm is not None and abs(ref_ratio - 1.0) > 1e-4:
        if (
            abs(raw_base_bpm - ref_grid_bpm) > 0.15 * max(raw_base_bpm, ref_grid_bpm)
            and abs(raw_base_bpm - ref_grid_bpm * ref_ratio) <= 0.10 * max(1.0, raw_base_bpm)
        ):
            base_is_display_unit = True

    grid_matches_ibi = bool(
        med_ibi_bpm is not None
        and (
            abs(raw_base_bpm - med_ibi_bpm) <= 0.15 * max(raw_base_bpm, med_ibi_bpm)
            or any(
                abs(v - raw_base_bpm) <= 0.15 * max(v, raw_base_bpm)
                for v in u_bar_grid_bpm.values()
            )
        )
    )

    u_grid_bpm_out: Dict[int, float] = {}
    is_multi_seg = False
    if u_pos_bars and all(um in u_bar_grid_bpm for um in u_pos_bars):
        u_qbpm = np.asarray(
            [u_bar_grid_bpm[um] * unfolded_layout.grid_qpb_for(um) for um in u_pos_bars],
            dtype=np.float64,
        )
        pelt_segs = _segment_log_tempo_runs(u_qbpm, min_rel_jump=0.30, require_smooth_edge=True)
        is_multi_seg = len(pelt_segs) > 1
        if not has_pulse_mismatch and not (grid_matches_ibi and is_multi_seg):
            return {out_m: base_bpm for out_m, _ in measure_pairs}
        for s_idx, e_idx in pelt_segs:
            sub_s = s_idx
            while sub_s < e_idx:
                um_s = u_pos_bars[sub_s]
                rk_s = (
                    round(unfolded_layout.grid_qpb_for(um_s), 4),
                    round(unfolded_layout.tempo_qpb_for(um_s), 4),
                )
                sub_e = sub_s + 1
                while sub_e < e_idx:
                    um_cur = u_pos_bars[sub_e]
                    rk_cur = (
                        round(unfolded_layout.grid_qpb_for(um_cur), 4),
                        round(unfolded_layout.tempo_qpb_for(um_cur), 4),
                    )
                    if rk_cur != rk_s:
                        break
                    sub_e += 1
                seg_med = float(np.median([u_bar_grid_bpm[u_pos_bars[k]] for k in range(sub_s, sub_e)]))
                if base_is_display_unit or (grid_matches_ibi and is_multi_seg):
                    g_bpm = seg_med
                elif grid_matches_ibi and abs(seg_med - raw_base_bpm) > 0.15 * max(seg_med, raw_base_bpm):
                    g_bpm = seg_med
                else:
                    g_bpm = raw_base_bpm
                for k in range(sub_s, sub_e):
                    u_grid_bpm_out[u_pos_bars[k]] = g_bpm
                sub_s = sub_e
    else:
        if not has_pulse_mismatch:
            return {out_m: base_bpm for out_m, _ in measure_pairs}
        for um in u_pos_bars:
            u_grid_bpm_out[um] = raw_base_bpm

    u_out: Dict[int, float] = {}
    for um in u_all:
        g_q = unfolded_layout.grid_qpb_for(um)
        d_q = unfolded_layout.tempo_qpb_for(um)
        if base_is_display_unit and um not in u_bar_grid_bpm and (um == 0 and 1 not in u_bar_grid_bpm):
            u_out[um] = raw_base_bpm
        else:
            ref_u = 1 if (um == 0 and 1 in u_grid_bpm_out) else um
            g_bpm = u_grid_bpm_out.get(ref_u, raw_base_bpm)
            g_q_ref = unfolded_layout.grid_qpb_for(ref_u)
            u_out[um] = float((g_bpm * g_q_ref) / max(0.0625, d_q))

    return {out_m: u_out.get(um_k, base_bpm) for out_m, um_k in measure_pairs}


def _assign_measure_accidentals(
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
    layout: _MeasureLayout,
    key_by_measure: Dict[int, Tuple[int, str]],
    grace_by_msv: Optional[Dict[Tuple[int, int, int], Dict[int, List[_MeasureGraceNote]]]] = None,
    ottava_spans: Optional[Sequence[OttavaSpan]] = None,
) -> None:
    """Populate `accidental` in chronological onset-batched order per `(measure, staff)`.

    Uses each measure's active key-signature `fifths` (NOT piece-global `result.key_fifths`) and
    written staff positions (accounting for active `8va`/`8vb` `<octave-shift>` spans while keeping
    sounding octaves untouched). Handles arbitrary voice lanes per staff and grace notes (ordered
    just before principal attacks at the same onset). Tied continuations (`tie_stop=True`) omit
    printed accidentals and do not alter attack state; simultaneous same-position conflicts are both
    marked explicitly and leave that written position ambiguous until the next attack.
    """
    voices_by_ms: Dict[Tuple[int, int], set[int]] = defaultdict(set)
    for m_k, st_k, v_k in records_by_msv.keys():
        voices_by_ms[(m_k, st_k)].add(v_k)
    if grace_by_msv:
        for m_k, st_k, v_k in grace_by_msv.keys():
            voices_by_ms[(m_k, st_k)].add(v_k)

    ottava_by_staff: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    if ottava_spans:
        for sp in ottava_spans:
            st_o = int(sp.staff) if int(sp.staff) in (1, 2) else 1
            if not (layout.first_measure <= sp.start_measure <= layout.last_measure):
                continue
            if not (layout.first_measure <= sp.end_measure <= layout.last_measure):
                continue
            g_start = int(layout.starts[sp.start_measure]) + int(sp.start_div)
            g_end = int(layout.starts[sp.end_measure]) + int(sp.end_div)
            if g_end <= g_start:
                continue
            oct_steps = max(1, int(round((int(sp.size) - 1) / 7.0)))
            delta_oct = -oct_steps if sp.shift_type == "down" else oct_steps
            ottava_by_staff[st_o].append((g_start, g_end, delta_oct))

    def _written_octave(staff_num: int, m_k: int, on_rel: int, sound_oct: int) -> int:
        g_pos = int(layout.starts[m_k]) + int(on_rel)
        for gs, ge, d_oct in ottava_by_staff.get(staff_num, ()):
            if gs <= g_pos < ge:
                return int(sound_oct) + d_oct
        return int(sound_oct)

    for m in range(layout.first_measure, layout.last_measure + 1):
        kf_m = key_by_measure[m][0]
        ks_alters = _key_sig_alters(kf_m)

        for staff in (1, 2):
            # Batch key: (onset_div, phase, sub_order) where phase 0 = grace clusters, phase 1 = timed notes
            by_batch: Dict[Tuple[int, int, int], List[object]] = defaultdict(list)
            for voice in sorted(voices_by_ms.get((m, staff), ())):
                for _on_d, _dur_d, uniq_chord in records_by_msv.get((m, staff, voice), []):
                    for seg in uniq_chord:
                        by_batch[(seg.onset_div, 1, 0)].append(seg)
                if grace_by_msv and (m, staff, voice) in grace_by_msv:
                    for g_on, g_list in grace_by_msv[(m, staff, voice)].items():
                        for cl_idx, cl in enumerate(_cluster_grace_notes(g_list)):
                            for g in cl:
                                by_batch[(g_on, 0, cl_idx)].append(g)

            # None value in active_alter means ambiguous after simultaneous cross-relation
            active_alter: Dict[Tuple[str, int], Optional[int]] = {}
            for batch_key in sorted(by_batch.keys()):
                snapshot = dict(active_alter)
                fresh_by_pos: Dict[Tuple[str, int], List[object]] = defaultdict(list)
                batch_on = int(batch_key[0])
                for item in by_batch[batch_key]:
                    item.accidental = None  # type: ignore[attr-defined]
                    if not getattr(item, "tie_stop", False):
                        w_oct = _written_octave(staff, m, batch_on, int(item.octave))  # type: ignore[attr-defined]
                        fresh_by_pos[(item.step, w_oct)].append(item)  # type: ignore[attr-defined]

                for (step, octave), group in fresh_by_pos.items():
                    group.sort(
                        key=lambda s: (
                            int(getattr(s, "voice", 1)),
                            int(getattr(s, "pitch", 0)),
                            int(getattr(s, "tie_group_id", getattr(s, "order_idx", 0))),
                        )
                    )
                    distinct_alters = sorted({int(getattr(s, "alter", 0)) for s in group})
                    if len(distinct_alters) == 1:
                        a = distinct_alters[0]
                        expected = (
                            snapshot[(step, octave)]
                            if (step, octave) in snapshot
                            else ks_alters.get(step, 0)
                        )
                        if expected is None or a != expected:
                            group[0].accidental = _ALTER_TO_ACCIDENTAL.get(a)  # type: ignore[attr-defined]
                        active_alter[(step, octave)] = a
                    else:
                        seen_alt: set[int] = set()
                        for s in group:
                            s_alt = int(getattr(s, "alter", 0))
                            if s_alt not in seen_alt:
                                s.accidental = _ALTER_TO_ACCIDENTAL.get(s_alt)  # type: ignore[attr-defined]
                                seen_alt.add(s_alt)
                        active_alter[(step, octave)] = None


def _clef_for_bar(
    bar_0based: int,
    default_clef: str,
    clef_segments: Optional[Sequence[Tuple[int, int, str]]],
) -> str:
    if not clef_segments:
        return default_clef
    for s_b, e_b, clef_name in clef_segments:
        if s_b <= bar_0based < e_b:
            return clef_name
    return clef_segments[-1][2]


def _parse_clef_segments_metadata(
    raw_clef_segs: object,
    num_bars: int,
) -> Dict[int, List[Tuple[int, int, str]]]:
    """Validate and normalize explicit `metadata['clef_segments']` overrides per staff."""
    if raw_clef_segs is None:
        return {}
    if not isinstance(raw_clef_segs, Mapping):
        raise ValueError(
            "metadata['clef_segments'] must be a mapping of staff (1 or 2) to segment lists"
        )

    parsed_by_staff: Dict[int, List[Tuple[int, int, str]]] = {}
    for raw_staff, raw_segs in raw_clef_segs.items():
        if isinstance(raw_staff, bool):
            raise ValueError(f"Invalid staff key in clef_segments: {raw_staff!r}")
        if isinstance(raw_staff, int) and raw_staff in (1, 2):
            staff = raw_staff
        elif isinstance(raw_staff, str) and raw_staff in ("1", "2"):
            staff = int(raw_staff)
        else:
            raise ValueError(f"Invalid staff key in clef_segments: {raw_staff!r} (expected 1 or 2)")
        if staff in parsed_by_staff:
            raise ValueError(f"Duplicate staff key in clef_segments for staff {staff}")

        if not isinstance(raw_segs, Sequence) or isinstance(raw_segs, (str, bytes)) or len(raw_segs) == 0:
            raise ValueError(f"clef_segments[{staff}] must be a non-empty sequence of (start, end, clef)")

        segs: List[Tuple[int, int, str]] = []
        for idx, item in enumerate(raw_segs):
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 3:
                raise ValueError(
                    f"clef_segments[{staff}][{idx}] must be a 3-tuple (start_bar, end_bar, clef)"
                )
            s_b, e_b, label = item
            if isinstance(s_b, bool) or isinstance(e_b, bool) or not isinstance(s_b, int) or not isinstance(e_b, int):
                raise ValueError(
                    f"clef_segments[{staff}][{idx}] bar bounds must be ints, got ({s_b!r}, {e_b!r})"
                )
            if s_b < 0 or e_b <= s_b:
                raise ValueError(
                    f"clef_segments[{staff}][{idx}] must satisfy 0 <= start < end, got ({s_b}, {e_b})"
                )
            if not isinstance(label, str) or label not in _CLEF_XML_SPEC:
                raise ValueError(
                    f"clef_segments[{staff}][{idx}] clef must be 'treble' or 'bass', got {label!r}"
                )
            if idx == 0 and s_b != 0:
                raise ValueError(
                    f"clef_segments[{staff}] must start at bar 0, got {s_b}"
                )
            if idx > 0 and s_b != segs[-1][1]:
                raise ValueError(
                    f"clef_segments[{staff}] must be sorted and contiguous: expected start {segs[-1][1]}, got {s_b}"
                )
            segs.append((s_b, e_b, label))

        if segs[-1][1] < num_bars:
            raise ValueError(
                f"clef_segments[{staff}] must cover [0, {num_bars}), ended at {segs[-1][1]}"
            )
        parsed_by_staff[staff] = segs

    return parsed_by_staff


def estimate_clef_segments(
    notes: Sequence[QuantizedNote],
    *,
    num_bars: Optional[int] = None,
    quarters_per_bar: float = 4.0,
    pickup_quarters: Optional[float] = None,
    switch_cost: float = 1.5,
    init_penalty: Optional[float] = None,
    terminal_penalty: Optional[float] = None,
    layout: Optional[_MeasureLayout] = None,
    records_by_msv: Optional[
        Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]]
    ] = None,
) -> Dict[int, List[Tuple[int, int, str]]]:
    """Estimate deterministic per-staff clef segments (`'treble'` G2 vs `'bass'` F4) via 2-state Viterbi DP.

    Returns `{1: [(start_bar_0idx, end_bar_0idx, clef), ...], 2: [...]}` covering `[0, n_bars)`
    where bar `0` corresponds to measure `1` (pickup measure `0` shares bar `0`'s clef, with its
    evidence weighted by its duration relative to measure `1`).

    Per-bar emission cost is the duration-normalized mean exact diatonic ledger-line count over
    distinct sounding `(pitch, diatonic_step)` notes on each staff, with zero emission on silent
    intervals/bars.
    """
    sw = max(0.0, float(switch_cost))
    init_pen = sw if init_penalty is None else max(0.0, float(init_penalty))
    term_pen = sw if terminal_penalty is None else max(0.0, float(terminal_penalty))

    if layout is not None and records_by_msv is not None:
        n_bars = max(1, int(layout.last_measure))
        emissions: Dict[int, List[Tuple[float, float]]] = {
            1: [(0.0, 0.0)] * n_bars,
            2: [(0.0, 0.0)] * n_bars,
        }
        m1_len = float(max(1, layout.length(1)))
        voices_by_ms: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for m_k, st_k, v_k in records_by_msv.keys():
            voices_by_ms[(m_k, st_k)].append(v_k)
        for m in range(layout.first_measure, layout.last_measure + 1):
            bar_0 = max(0, m - 1)
            denom = m1_len if m == 0 else float(max(1, layout.length(m)))
            for staff in (1, 2):
                ivs: List[Tuple[int, int, int, int]] = []
                for voice in sorted(set(voices_by_ms.get((m, staff), ()))):
                    for on_d, dur_d, uniq_chord in records_by_msv.get((m, staff, voice), []):
                        end_d = on_d + dur_d
                        for seg in uniq_chord:
                            ivs.append((on_d, end_d, int(seg.pitch), _diatonic_step(seg.step, seg.octave)))
                if ivs:
                    ct, cb = _sweepline_interval_costs(ivs, denom)
                    prev_t, prev_b = emissions[staff][bar_0]
                    emissions[staff][bar_0] = (prev_t + ct, prev_b + cb)
    else:
        if not notes:
            n_bars = max(1, int(num_bars) if num_bars is not None else 1)
            return {1: [(0, n_bars, "treble")], 2: [(0, n_bars, "bass")]}

        qpb_bar = max(0.25, float(quarters_per_bar))
        bar_divs = max(1, int(round(qpb_bar * DIVISIONS_PER_QUARTER)))
        denom = float(bar_divs)
        bar_cap = max(1, int(num_bars)) if num_bars is not None else None

        pickup_notes = [nt for nt in notes if int(nt.measure) == 0]
        if pickup_quarters is not None:
            pickup_divs = max(0, int(round(float(pickup_quarters) * DIVISIONS_PER_QUARTER)))
        elif pickup_notes:
            full_b0 = [
                nt for nt in notes if int(nt.measure) >= 1 and abs(float(nt.beat_in_measure)) < 1e-6
            ]
            full_any = [nt for nt in notes if int(nt.measure) >= 1]
            if full_b0:
                est_q = min(float(nt.onset_quarter) - float(int(nt.measure) - 1) * qpb_bar for nt in full_b0)
                pickup_divs = max(0, min(bar_divs, int(round(est_q * DIVISIONS_PER_QUARTER))))
            elif full_any:
                est_q = min(float(nt.onset_quarter) - float(int(nt.measure) - 1) * qpb_bar for nt in full_any)
                pickup_divs = max(0, min(bar_divs, int(round(est_q * DIVISIONS_PER_QUARTER))))
            else:
                max_p_end = max(
                    max(0, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER)))
                    + max(1, int(round(float(nt.duration_quarter) * DIVISIONS_PER_QUARTER)))
                    for nt in pickup_notes
                )
                if max_p_end <= bar_divs:
                    pickup_divs = max_p_end
                else:
                    rem = max_p_end % bar_divs
                    pickup_divs = rem if rem > 0 else bar_divs
        else:
            pickup_divs = 0

        bar_ivs: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = defaultdict(list)
        pickup_ivs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
        max_seen_bar = max((max(0, int(nt.measure) - 1) for nt in notes), default=0)

        def _append_full_bar_span(staff: int, cur_g: int, end_g: int, pitch: int, d_step: int) -> None:
            nonlocal max_seen_bar
            while cur_g < end_g:
                b = cur_g // bar_divs
                if bar_cap is not None and b >= bar_cap:
                    break
                b_start = b * bar_divs
                seg_end = min(end_g, b_start + bar_divs)
                if seg_end > cur_g:
                    bar_ivs[(staff, b)].append((cur_g - b_start, seg_end - b_start, pitch, d_step))
                    if b > max_seen_bar:
                        max_seen_bar = b
                cur_g = seg_end

        for nt in notes:
            staff = int(nt.staff)
            if staff not in (1, 2):
                continue
            p_int = int(nt.pitch)
            step, _, octave = _resolve_note_spelling(p_int, nt.step, nt.alter, nt.octave)
            d_step = _diatonic_step(step, octave)
            dur_d = max(1, int(round(float(nt.duration_quarter) * DIVISIONS_PER_QUARTER)))
            if int(nt.measure) == 0:
                on_d = max(0, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER)))
                end_d = on_d + dur_d
                if pickup_divs > 0 and on_d < pickup_divs:
                    p_end = min(end_d, pickup_divs)
                    if p_end > on_d:
                        pickup_ivs[staff].append((on_d, p_end, p_int, d_step))
                if end_d > pickup_divs:
                    _append_full_bar_span(
                        staff, max(0, on_d - pickup_divs), end_d - pickup_divs, p_int, d_step
                    )
                continue

            bar_0 = int(nt.measure) - 1
            if bar_0 < 0 or (bar_cap is not None and bar_0 >= bar_cap):
                continue
            raw_on_d = int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER)) - pickup_divs
            rel_on = raw_on_d - bar_0 * bar_divs
            if not (0 <= rel_on < bar_divs):
                rel_on = 0
            cur_g = bar_0 * bar_divs + rel_on
            _append_full_bar_span(staff, cur_g, cur_g + dur_d, p_int, d_step)

        n_bars = bar_cap if bar_cap is not None else max(1, max_seen_bar + 1)

        emissions = {1: [(0.0, 0.0)] * n_bars, 2: [(0.0, 0.0)] * n_bars}
        for staff in (1, 2):
            if pickup_ivs.get(staff):
                pt, pb = _sweepline_interval_costs(pickup_ivs[staff], denom)
                emissions[staff][0] = (pt, pb)
            for b in range(n_bars):
                ivs = bar_ivs.get((staff, b))
                if ivs:
                    ct, cb = _sweepline_interval_costs(ivs, denom)
                    prev_t, prev_b = emissions[staff][b]
                    emissions[staff][b] = (prev_t + ct, prev_b + cb)

    def _is_better(
        cand_cost: float,
        cand_sw: int,
        best_cost: float,
        best_sw: int,
        *,
        prefer_cand_on_tie: bool,
    ) -> bool:
        eps = 1e-9
        if cand_cost < best_cost - eps:
            return True
        if cand_cost > best_cost + eps:
            return False
        if cand_sw < best_sw:
            return True
        if cand_sw > best_sw:
            return False
        return prefer_cand_on_tie

    state_names = ("treble", "bass")
    result_segs: Dict[int, List[Tuple[int, int, str]]] = {}

    for staff in (1, 2):
        default_state = 0 if staff == 1 else 1
        em = emissions[staff]

        dp_cost: List[List[float]] = [[0.0, 0.0] for _ in range(n_bars)]
        dp_sw: List[List[int]] = [[0, 0] for _ in range(n_bars)]
        prev_st: List[List[int]] = [[-1, -1] for _ in range(n_bars)]

        for c in (0, 1):
            dp_cost[0][c] = em[0][c] + (0.0 if c == default_state else init_pen)
            dp_sw[0][c] = 0

        for b in range(1, n_bars):
            for c in (0, 1):
                stay_cost = dp_cost[b - 1][c] + em[b][c]
                stay_sw = dp_sw[b - 1][c]
                sw_cost = dp_cost[b - 1][1 - c] + sw + em[b][c]
                sw_sw = dp_sw[b - 1][1 - c] + 1
                # Prefer switching on exact (cost, n_switches) ties so switches across silent
                # gaps land on the first sounding bar of the new passage rather than on rests.
                if _is_better(sw_cost, sw_sw, stay_cost, stay_sw, prefer_cand_on_tie=True):
                    dp_cost[b][c] = sw_cost
                    dp_sw[b][c] = sw_sw
                    prev_st[b][c] = 1 - c
                else:
                    dp_cost[b][c] = stay_cost
                    dp_sw[b][c] = stay_sw
                    prev_st[b][c] = c

        final_cost = [
            dp_cost[n_bars - 1][c] + (0.0 if c == default_state else term_pen)
            for c in (0, 1)
        ]
        final_sw = [dp_sw[n_bars - 1][c] for c in (0, 1)]

        best_c = default_state
        other_c = 1 - default_state
        if _is_better(
            final_cost[other_c],
            final_sw[other_c],
            final_cost[default_state],
            final_sw[default_state],
            prefer_cand_on_tie=False,
        ):
            best_c = other_c

        path = [0] * n_bars
        cur_c = best_c
        for b in range(n_bars - 1, -1, -1):
            path[b] = cur_c
            if b > 0:
                cur_c = prev_st[b][cur_c]

        segs: List[Tuple[int, int, str]] = []
        run_start = 0
        run_state = path[0]
        for b in range(1, n_bars):
            if path[b] != run_state:
                segs.append((run_start, b, state_names[run_state]))
                run_start = b
                run_state = path[b]
        segs.append((run_start, n_bars, state_names[run_state]))
        result_segs[staff] = segs

    return result_segs


def _split_intervals_at_boundaries(
    intervals: Sequence[Tuple[int, int]],
    boundaries: Sequence[int],
) -> List[Tuple[int, int]]:
    """Split disjoint `(start, end)` intervals at every sorted interior boundary point."""
    if not intervals or not boundaries:
        return list(intervals)
    out: List[Tuple[int, int]] = []
    for s, e in intervals:
        cur = s
        for b in boundaries:
            if b <= cur:
                continue
            if b >= e:
                break
            out.append((cur, b))
            cur = b
        if cur < e:
            out.append((cur, e))
    return out


def build_measure_map(
    score_result: ScoreResult,
    grid_v2: Optional[object] = None,
) -> List[Dict[str, object]]:
    """Build per-measure timeline mapping using exact MusicXML writer layout/pickup-trim rules.

    Each returned dictionary corresponds to one unfolded MusicXML measure (``0`` for a written
    pickup, else ``1..M``) with keys:
      ``{measure, is_pickup, display_time_signature, nominal_time_signature,
         start_beat, end_beat, start_quarter, end_quarter, start_sec, end_sec}``.
    """
    grid = score_result.beat_grid
    if not score_result.notes and not getattr(grid, "beats_sec", ()):
        return []

    meta = score_result.metadata if isinstance(score_result.metadata, dict) else {}
    grid_v2_obj = grid_v2 if grid_v2 is not None else meta.get("beat_grid_v2")
    if grid_v2_obj is None and hasattr(grid, "quarter_to_beat") and hasattr(grid, "metre_segments"):
        grid_v2_obj = grid

    # Consume the exact same measure layout as build_musicxml_tree(score_result)
    layout = _build_measure_layout(score_result)
    first_m, last_m = layout.first_measure, layout.last_measure

    raw_segs = meta.get("metre_segments")
    if not raw_segs and grid_v2_obj is not None and hasattr(grid_v2_obj, "measure_time_signatures"):
        raw_segs = grid_v2_obj.measure_time_signatures()
    metre_segments: Optional[List[Tuple[int, int, TimeSignature]]] = None
    if raw_segs:
        metre_segments = []
        for s_b, e_b, seg_ts in raw_segs:
            ts_obj = TimeSignature.parse(seg_ts) if isinstance(seg_ts, str) else seg_ts
            metre_segments.append((int(s_b), int(e_b), ts_obj))

    all_m = list(range(first_m, last_m + 1))
    b_pos: Dict[int, float] = {}
    if grid_v2_obj is not None and hasattr(grid_v2_obj, "quarter_to_beat"):
        for um in all_m:
            b_pos[um] = float(grid_v2_obj.quarter_to_beat(layout.starts[um] / float(DIVISIONS_PER_QUARTER)))
        b_pos[last_m + 1] = float(grid_v2_obj.quarter_to_beat(layout.ends[last_m] / float(DIVISIONS_PER_QUARTER)))
    else:
        q0 = max(0.0625, layout.grid_qpb_for(0 if first_m == 1 else first_m))
        cur_b = (layout.starts[first_m] / float(DIVISIONS_PER_QUARTER)) / q0
        b_pos[first_m] = cur_b
        for um in all_m:
            cur_b += (layout.length(um) / float(DIVISIONS_PER_QUARTER)) / max(0.0625, layout.grid_qpb_for(um))
            b_pos[um + 1] = cur_b

    sec_grid = grid_v2_obj if grid_v2_obj is not None else grid
    out: List[Dict[str, object]] = []
    for um in all_m:
        bar_0 = max(0, um - 1)
        nom_ts = _time_sig_for_bar(bar_0, grid.time_signature, metre_segments)
        disp_ts = layout.time_sigs[um]
        s_q = float(layout.starts[um]) / float(DIVISIONS_PER_QUARTER)
        e_q = float(layout.ends[um]) / float(DIVISIONS_PER_QUARTER)
        s_b = float(b_pos[um])
        e_b = float(b_pos[um + 1])
        s_sec = _beat_to_sec_for_grid(sec_grid, s_b)
        e_sec = _beat_to_sec_for_grid(sec_grid, e_b)
        out.append(
            {
                "measure": int(um),
                "is_pickup": bool(um == 0),
                "display_time_signature": disp_ts.label,
                "nominal_time_signature": nom_ts.label,
                "start_beat": s_b,
                "end_beat": e_b,
                "start_quarter": s_q,
                "end_quarter": e_q,
                "start_sec": float(s_sec),
                "end_sec": float(e_sec),
            }
        )
    return out


def _plan_secondary_voice_gap(
    cur: int,
    target: int,
    tuplet_spans: Sequence[Tuple[int, int]],
    *,
    ts_m: TimeSignature,
    beat_divs: int,
    m_len: int,
    is_pickup: bool,
    phase_offset: int,
) -> List[Tuple[str, int, int]]:
    """Split a secondary-voice silent gap `[cur, target)` into `'forward'` vs `'hidden_rest'`.

    Never emits `<forward>` inside an active tuplet span or on triplet subdivisions
    (`(tick + phase_offset) % 3 != 0`), preventing OSMD 3.0.0 fraction-arithmetic crashes.
    """
    a0, b0 = int(cur), int(target)
    if b0 <= a0:
        return []
    ph = int(phase_offset)
    b_divs = max(1, int(beat_divs))

    # Split at tuplet span boundaries first, then align interior triplet edges to beats.
    cuts = sorted({p for ta, tb in tuplet_spans for p in (ta, tb) if a0 < p < b0})
    bounds = [a0] + cuts + [b0]

    raw_items: List[Tuple[str, int, int]] = []
    for k in range(len(bounds) - 1):
        sa, sb = bounds[k], bounds[k + 1]
        if sb <= sa:
            continue
        if any(ta < sb and sa < tb for ta, tb in tuplet_spans):
            for r_on, r_dur in _decompose_rest_span(
                sa, sb, b_divs, ts_m=ts_m, m_len=m_len, is_pickup=is_pickup, phase_offset=ph
            ):
                raw_items.append(("hidden_rest", r_on, r_dur))
            continue

        # Disjoint from tuplet spans: isolate any beat chunk whose endpoint has % 3 != 0 or needs time-mod rests.
        b_cuts = [sa]
        if not is_pickup and ph == 0 and b_divs > 0:
            step_b = (((sa + ph) // b_divs) + 1) * b_divs - ph
            while step_b < sb:
                if step_b > b_cuts[-1]:
                    b_cuts.append(step_b)
                step_b += b_divs
        b_cuts.append(sb)
        for j in range(len(b_cuts) - 1):
            ca, cb = b_cuts[j], b_cuts[j + 1]
            if cb <= ca:
                continue
            off_triplet = (
                ((cb - ca) % 3 != 0)
                or (ca % 3 != 0)
                or (((ca + ph) % 3) != 0)
                or (((cb + ph) % 3) != 0)
            )
            r_parts = _decompose_rest_span(
                ca, cb, b_divs, ts_m=ts_m, m_len=m_len, is_pickup=is_pickup, phase_offset=ph
            )
            has_tmod = any(_DIV_TO_SYMBOL.get(int(d), ("quarter", 0, None))[2] is not None for _, d in r_parts)
            if off_triplet or has_tmod:
                for r_on, r_dur in r_parts:
                    raw_items.append(("hidden_rest", r_on, r_dur))
            else:
                raw_items.append(("forward", ca, cb - ca))

    merged: List[Tuple[str, int, int]] = []
    for kind, on_d, dur_d in raw_items:
        if (
            kind == "forward"
            and merged
            and merged[-1][0] == "forward"
            and merged[-1][1] + merged[-1][2] == on_d
        ):
            merged[-1] = ("forward", merged[-1][1], merged[-1][2] + dur_d)
        else:
            merged.append((kind, on_d, dur_d))
    return merged


def _clef_segments_from_by_measure(
    clef_by_measure: Mapping[int, Tuple[str, str]],
    first_m: int,
    last_m: int,
) -> Dict[int, List[Tuple[int, int, str]]]:
    """Compress per-measure `(c1, c2)` clef assignments into contiguous `(bar0_start, bar0_end, clef)` segments."""
    n_bars = max(1, int(last_m))
    out: Dict[int, List[Tuple[int, int, str]]] = {}
    for staff in (1, 2):
        def_c = _DEFAULT_STAFF_CLEF[staff]
        bar_clefs: List[str] = []
        for b0 in range(n_bars):
            m = b0 + 1
            if m in clef_by_measure:
                bar_clefs.append(clef_by_measure[m][staff - 1])
            elif b0 == 0 and 0 in clef_by_measure:
                bar_clefs.append(clef_by_measure[0][staff - 1])
            else:
                bar_clefs.append(def_c)
        segs: List[Tuple[int, int, str]] = []
        run_s = 0
        run_c = bar_clefs[0]
        for b0 in range(1, n_bars):
            if bar_clefs[b0] != run_c:
                segs.append((run_s, b0, run_c))
                run_s = b0
                run_c = bar_clefs[b0]
        segs.append((run_s, n_bars, run_c))
        out[staff] = segs
    return out


def _build_reconciled_qnotes_for_layout(
    records_by_msv: Mapping[Tuple[int, int, int], Sequence[Tuple[int, int, Sequence[_MeasureNoteSeg]]]],
    grace_by_msv: Mapping[Tuple[int, int, int], Mapping[int, Sequence[_MeasureGraceNote]]],
    layout: _MeasureLayout,
    blocked_boundary_divs: Sequence[int] = (),
) -> List[QuantizedNote]:
    """Build reconciled `QuantizedNote` spans matching `layout` and `records_by_msv` exactly."""
    blocked_set = {int(b) for b in blocked_boundary_divs}
    div_q = float(DIVISIONS_PER_QUARTER)
    # Key -> list of [g_on, g_end, first_seg]
    grouped: Dict[Tuple[int, int, int, int], List[List[object]]] = defaultdict(list)

    for (m, staff, voice) in sorted(records_by_msv.keys()):
        if not (layout.first_measure <= m <= layout.last_measure):
            continue
        m_start = int(layout.starts[m])
        for _on_d, _dur_d, uniq_chord in records_by_msv[(m, staff, voice)]:
            for seg in uniq_chord:
                g_on = m_start + int(seg.onset_div)
                g_end = g_on + int(seg.dur_div)
                key = (int(seg.tie_group_id), int(seg.pitch), int(staff), int(voice))
                spans = grouped[key]
                if (
                    spans
                    and seg.tie_stop
                    and int(spans[-1][1]) == g_on
                    and g_on not in blocked_set
                ):
                    spans[-1][1] = g_end
                else:
                    spans.append([g_on, g_end, seg])

    out: List[QuantizedNote] = []
    for (gid, pitch, staff, voice), spans in grouped.items():
        for sp_idx, (g_on_obj, g_end_obj, seg_obj) in enumerate(spans):
            g_on = int(g_on_obj)  # type: ignore[arg-type]
            g_end = int(g_end_obj)  # type: ignore[arg-type]
            seg = seg_obj  # type: ignore[assignment]
            m_on, _ = layout.div_to_measure_rel(g_on)
            dur_q = max(1, g_end - g_on) / div_q
            on_q = g_on / div_q
            out.append(
                QuantizedNote(
                    note_id=f"rec_{gid}_{sp_idx}",
                    pitch=int(pitch),
                    onset_sec=0.0,
                    offset_sec=0.0,
                    velocity=80,
                    onset_beat=on_q,
                    duration_beat=dur_q,
                    onset_quarter=on_q,
                    duration_quarter=dur_q,
                    measure=int(m_on),
                    beat_in_measure=0.0,
                    subdivision=1,
                    staff=int(staff),
                    voice=int(voice),
                    step=str(seg.step),
                    alter=int(seg.alter),
                    octave=int(seg.octave),
                    is_grace=False,
                )
            )

    for (m, staff, voice) in sorted(grace_by_msv.keys()):
        if not (layout.first_measure <= m <= layout.last_measure):
            continue
        m_start = int(layout.starts[m])
        gmap = grace_by_msv[(m, staff, voice)]
        for g_on_rel in sorted(gmap.keys()):
            for g in gmap[g_on_rel]:
                on_q = (m_start + int(g.onset_div)) / div_q
                out.append(
                    QuantizedNote(
                        note_id=f"rec_gr_{m}_{staff}_{voice}_{g.order_idx}",
                        pitch=int(g.pitch),
                        onset_sec=float(g.onset_sec),
                        offset_sec=float(g.onset_sec),
                        velocity=80,
                        onset_beat=on_q,
                        duration_beat=0.0,
                        onset_quarter=on_q,
                        duration_quarter=0.0,
                        measure=int(m),
                        beat_in_measure=0.0,
                        subdivision=1,
                        staff=int(staff),
                        voice=int(voice),
                        step=str(g.step),
                        alter=int(g.alter),
                        octave=int(g.octave),
                        is_grace=True,
                    )
                )

    out.sort(key=lambda n: (n.onset_quarter, 0 if n.is_grace else 1, n.pitch, n.staff, n.voice, n.note_id))
    return out


def _plan_secondary_voice_events(
    chord_records: Sequence[Tuple[int, int, List[_MeasureNoteSeg]]],
    grace_onsets: Sequence[int],
    m_len: int,
    beat_divs: int,
    ts_m: TimeSignature,
    is_pickup_m: bool,
    phase_off: int,
    dir_cut_divs: Sequence[int] = (),
) -> Tuple[
    List[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]],
    List[bool],
    List[bool],
    Dict[int, int],
]:
    """Plan secondary-voice timeline (`forward`, `hidden_rest`, `chord`) and unified tuplets."""
    tuplet_spans = _collect_tuplet_spans(chord_records, phase_offset=phase_off, m_len=m_len)
    cuts_sorted = sorted({int(c) for c in dir_cut_divs if 0 < int(c) < m_len})
    sec_events: List[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]] = []

    def _append_planned_gap(start_g: int, end_g: int) -> None:
        sub_pts = [start_g] + [c for c in cuts_sorted if start_g < c < end_g] + [end_g]
        for idx_c in range(len(sub_pts) - 1):
            sa, sb = sub_pts[idx_c], sub_pts[idx_c + 1]
            if sb <= sa:
                continue
            for gk, g_st, g_du in _plan_secondary_voice_gap(
                sa,
                sb,
                tuplet_spans,
                ts_m=ts_m,
                beat_divs=beat_divs,
                m_len=m_len,
                is_pickup=is_pickup_m,
                phase_offset=phase_off,
            ):
                sec_events.append((gk, g_st, g_du, None, -1))

    cur_plan = 0
    gp_plan = 0
    for idx_r, (on_d, dur_d, uniq_chord) in enumerate(chord_records):
        while gp_plan < len(grace_onsets) and grace_onsets[gp_plan] < on_d:
            g_on = grace_onsets[gp_plan]
            if g_on > cur_plan:
                _append_planned_gap(cur_plan, g_on)
                cur_plan = g_on
            gp_plan += 1
        if on_d > cur_plan:
            _append_planned_gap(cur_plan, on_d)
            cur_plan = on_d
        while gp_plan < len(grace_onsets) and grace_onsets[gp_plan] <= on_d:
            gp_plan += 1
        sec_events.append(("chord", on_d, dur_d, uniq_chord, idx_r))
        cur_plan = on_d + dur_d
    while gp_plan < len(grace_onsets):
        g_on = min(m_len, grace_onsets[gp_plan])
        if g_on > cur_plan:
            _append_planned_gap(cur_plan, g_on)
            cur_plan = g_on
        gp_plan += 1
    if cur_plan < m_len:
        _append_planned_gap(cur_plan, m_len)

    timed_ev_map: Dict[int, int] = {}
    timed_recs: List[Tuple[int, int, object]] = []
    timed_rest_flags: List[bool] = []
    for ev_i, (ekind, eon, edur, _ech, _eridx) in enumerate(sec_events):
        if ekind != "forward":
            timed_ev_map[ev_i] = len(timed_recs)
            timed_recs.append((eon, edur, None))
            timed_rest_flags.append(ekind != "chord")
    t_starts_ev, t_stops_ev = _compute_tuplet_brackets(
        timed_recs, phase_offset=phase_off, is_rest_flags=timed_rest_flags
    )
    return sec_events, t_starts_ev, t_stops_ev, timed_ev_map


def _allocate_doc_span_numbers(
    intervals: Sequence[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], int]],
    *,
    max_num: int = 6,
) -> Dict[int, int]:
    """Allocate distinct MusicXML `number-level` ids (`1..max_num`) over XML doc-order intervals."""
    ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
    active: List[Tuple[Tuple[int, int, int, int], int]] = []
    assigned: Dict[int, int] = {}
    for s_key, e_key, orig_idx in ordered:
        active = [(ae, anum) for ae, anum in active if ae > s_key]
        used = {anum for _ae, anum in active}
        num = 1
        while num in used and num < max_num:
            num += 1
        assigned[orig_idx] = num
        active.append((e_key, num))
    return assigned


def _build_sv_reachability(
    chord_records: Sequence[Tuple[int, int, List[_MeasureNoteSeg]]],
    grace_onsets: Sequence[int],
    m_len: int,
    *,
    is_secondary_voice: bool,
    avoid_forward_in_tuplets: bool,
    sec_events: Optional[Sequence[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]]],
) -> Tuple[Set[int], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Collect exact cursor boundaries, primary-rest gaps, and secondary `<forward>` gaps."""
    exact_ticks: Set[int] = {0, int(m_len)}
    for on_d, dur_d, _ in chord_records:
        exact_ticks.add(int(on_d))
        exact_ticks.add(int(on_d + dur_d))
    for g_on in grace_onsets:
        exact_ticks.add(min(int(m_len), int(g_on)))

    rest_gaps: List[Tuple[int, int]] = []
    forward_gaps: List[Tuple[int, int]] = []
    if is_secondary_voice and avoid_forward_in_tuplets and sec_events is not None:
        for ekind, eon, edur, _ech, _eridx in sec_events:
            if ekind == "forward" and edur > 0:
                forward_gaps.append((int(eon), int(eon + edur)))
    else:
        cur = 0
        gp = 0
        for on_d, dur_d, _ in chord_records:
            while gp < len(grace_onsets) and grace_onsets[gp] < on_d:
                g_on = grace_onsets[gp]
                if g_on > cur:
                    (forward_gaps if is_secondary_voice else rest_gaps).append((cur, g_on))
                    cur = g_on
                gp += 1
            if on_d > cur:
                (forward_gaps if is_secondary_voice else rest_gaps).append((cur, on_d))
                cur = on_d
            while gp < len(grace_onsets) and grace_onsets[gp] <= on_d:
                gp += 1
            cur += dur_d
        while gp < len(grace_onsets):
            g_on = min(int(m_len), int(grace_onsets[gp]))
            if g_on > cur:
                (forward_gaps if is_secondary_voice else rest_gaps).append((cur, g_on))
                cur = g_on
            gp += 1
        if cur < m_len:
            (forward_gaps if is_secondary_voice else rest_gaps).append((cur, int(m_len)))
    return exact_ticks, rest_gaps, forward_gaps


def _resolve_ottava_span_voices(
    sp: OttavaSpan,
    sv_order_by_m: Mapping[int, Sequence[Tuple[int, int]]],
    records_by_msv: Mapping[Tuple[int, int, int], Sequence[Tuple[int, int, List[_MeasureNoteSeg]]]],
    grace_by_msv: Mapping[Tuple[int, int, int], Mapping[int, Sequence[_GraceNote]]],
    layout: _MeasureLayout,
) -> Tuple[int, int, Optional[int]]:
    """Select `(start_voice, end_voice, grace_stop_div)` on `sp.staff`, covering latest attacks & graces."""
    st = int(sp.staff) if int(sp.staff) in (1, 2) else 1
    end_bound_s = int(sp.end_div) if sp.start_measure == sp.end_measure else layout.length(sp.start_measure)
    covered_s: List[int] = []
    exact_start_s: List[int] = []
    for _s_i, v in sv_order_by_m.get(sp.start_measure, ()):
        if _s_i != st:
            continue
        recs_s = records_by_msv.get((sp.start_measure, st, v), ())
        gmap_s = grace_by_msv.get((sp.start_measure, st, v), {})
        has_note = any((on_d < end_bound_s and on_d + dur_d > sp.start_div) for on_d, dur_d, _ in recs_s)
        if not has_note:
            has_note = any(sp.start_div <= g_on < end_bound_s for g_on in gmap_s)
        if has_note:
            covered_s.append(v)
            has_exact = any(on_d == sp.start_div for on_d, _d, _ in recs_s) or (sp.start_div in gmap_s)
            if has_exact:
                exact_start_s.append(v)

    def _pick_v_stop(min_voice_allowed: int) -> Tuple[Optional[int], Optional[int]]:
        start_bound_e = int(sp.start_div) if sp.start_measure == sp.end_measure else 0
        best_key: Optional[Tuple[int, int, int, int]] = None
        best_v: Optional[int] = None
        best_grace_div: Optional[int] = None
        for _s_i, v in sv_order_by_m.get(sp.end_measure, ()):
            if _s_i != st or v < min_voice_allowed:
                continue
            for on_d, dur_d, _ in records_by_msv.get((sp.end_measure, st, v), ()):
                if on_d >= start_bound_e and on_d < sp.end_div:
                    # Rank by latest covered attack onset first so OSMD's `previousFraction` covers all attacks
                    cand_key = (int(on_d), min(int(on_d + dur_d), int(sp.end_div)), 1, int(v))
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_v = v
                        best_grace_div = None
            for g_on in grace_by_msv.get((sp.end_measure, st, v), {}):
                if start_bound_e <= g_on < sp.end_div:
                    cand_key = (int(g_on), int(g_on), 0, int(v))
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_v = v
                        best_grace_div = int(g_on)
        if best_v is None:
            for _s_i, v in sv_order_by_m.get(sp.end_measure, ()):
                if _s_i != st or v < min_voice_allowed:
                    continue
                for g_on in grace_by_msv.get((sp.end_measure, st, v), {}):
                    if g_on == sp.end_div and g_on >= start_bound_e:
                        cand_key = (int(g_on), int(g_on), 0, int(v))
                        if best_key is None or cand_key > best_key:
                            best_key = cand_key
                            best_v = v
                            best_grace_div = int(g_on)
        return best_v, best_grace_div

    raw_stop, raw_grace_div = _pick_v_stop(1)
    if sp.start_measure < sp.end_measure:
        v_start = min(exact_start_s) if exact_start_s else (min(covered_s) if covered_s else 1)
        v_stop = raw_stop if raw_stop is not None else 1
        grace_stop_div = raw_grace_div
    else:
        compat_exact = [v for v in exact_start_s if raw_stop is None or v <= raw_stop]
        if compat_exact:
            v_start = min(compat_exact)
        else:
            v_start = min(covered_s) if covered_s else 1
        v_stop, grace_stop_div = _pick_v_stop(v_start)
        if v_stop is None:
            v_stop = v_start
            grace_stop_div = None
    return v_start, v_stop, grace_stop_div


def _find_suppressed_arpeggio_groups(
    records_by_msv: Mapping[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
) -> Set[int]:
    """Return `arpeggiate_group_id`s that collide into a singleton or partial chord in any voice."""
    grouped: Dict[Tuple[int, int, int, int], List[Tuple[int, List[_MeasureNoteSeg], _MeasureNoteSeg]]] = defaultdict(list)
    for (mk, st, vo), recs in records_by_msv.items():
        for on_d, _dur_d, uniq_chord in recs:
            for seg in uniq_chord:
                if (not seg.tie_stop) and seg.arpeggiate_dir in ("up", "down") and seg.arpeggiate_group_id is not None:
                    grouped[(mk, st, on_d, int(seg.arpeggiate_group_id))].append((vo, uniq_chord, seg))

    suppressed: Set[int] = set()
    for (_mk, _st, _on_d, gid), entries in grouped.items():
        voices_present = {vo for vo, _uc, _seg in entries}
        expected_dir = entries[0][2].arpeggiate_dir
        by_v_chord: Dict[int, List[_MeasureNoteSeg]] = {}
        for vo, uc, _seg in entries:
            by_v_chord[vo] = uc
        all_voice_chords_covered = all(
            all(
                (not s.tie_stop)
                and s.arpeggiate_dir == expected_dir
                and s.arpeggiate_group_id == gid
                for s in uc
            )
            for uc in by_v_chord.values()
        )
        if len(voices_present) == 1:
            uniq_chord = entries[0][1]
            if not (len(uniq_chord) >= 2 and len(entries) == len(uniq_chord) and all_voice_chords_covered):
                suppressed.add(gid)
        else:
            if not (len(entries) >= 2 and all_voice_chords_covered):
                suppressed.add(gid)
    return suppressed


def _reconcile_arpeggios_for_osmd(
    records_by_msv: Mapping[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
) -> List[Tuple[int, int, int]]:
    """Enforce OSMD 3.0.0 faithful rolled-chord engraving after final chord/voice reconciliation.

    - Single-voice roll covering 100% of a >=2-note chord: keeps `<arpeggiate direction="up|down"/>`.
    - Cross-voice roll spanning >=2 voices on the same staff (with 100% coverage of each participating
      voice chord): clears fragmented `<arpeggiate/>` marks and returns an italic `arp.` direction cue
      `(measure, onset_div, staff)` so OSMD never drops singleton voice entries or draws partial strokes.
    - Singleton or strict-subset marks inside a reconciled chord: clears `<arpeggiate/>`.
    """
    grouped: Dict[Tuple[int, int, int, Optional[int]], List[Tuple[int, List[_MeasureNoteSeg], _MeasureNoteSeg]]] = (
        defaultdict(list)
    )
    for (mk, st, vo), recs in records_by_msv.items():
        for on_d, _dur_d, uniq_chord in recs:
            for seg in uniq_chord:
                if seg.tie_stop:
                    seg.arpeggiate_dir = None
                    seg.arpeggiate_group_id = None
                    continue
                if seg.arpeggiate_dir in ("up", "down"):
                    grouped[(mk, st, on_d, seg.arpeggiate_group_id)].append((vo, uniq_chord, seg))

    arp_text_events: set[Tuple[int, int, int]] = set()
    for (mk, st, on_d, gid) in sorted(
        grouped.keys(), key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else int(k[3]))
    ):
        entries = grouped[(mk, st, on_d, gid)]
        voices_present = {vo for vo, _uc, _seg in entries}
        expected_dir = entries[0][2].arpeggiate_dir
        by_v_chord: Dict[int, List[_MeasureNoteSeg]] = {}
        for vo, uc, _seg in entries:
            by_v_chord[vo] = uc
        all_voice_chords_covered = all(
            all(
                (not s.tie_stop)
                and s.arpeggiate_dir == expected_dir
                and s.arpeggiate_group_id == gid
                for s in uc
            )
            for uc in by_v_chord.values()
        )
        if len(voices_present) == 1:
            uniq_chord = entries[0][1]
            full_single_chord = (
                len(uniq_chord) >= 2
                and len(entries) == len(uniq_chord)
                and all_voice_chords_covered
            )
            if not full_single_chord:
                for _vo, _uc, seg in entries:
                    seg.arpeggiate_dir = None
                    seg.arpeggiate_group_id = None
        else:
            for _vo, _uc, seg in entries:
                seg.arpeggiate_dir = None
                seg.arpeggiate_group_id = None
            if len(entries) >= 2 and all_voice_chords_covered:
                arp_text_events.add((int(mk), int(on_d), int(st)))

    return sorted(arp_text_events)


def _schedule_measure_directions(
    first_m: int,
    last_m: int,
    layout: _MeasureLayout,
    records_by_msv: Mapping[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
    grace_by_msv: Mapping[Tuple[int, int, int], Dict[int, List[_GraceNote]]],
    pedal_events_by_measure: Mapping[int, Sequence[Tuple[int, str]]],
    dyn_events_out: Sequence[DynamicEvent],
    wedge_events_out: Sequence[WedgeEvent],
    ottava_spans_out: Sequence[OttavaSpan],
    *,
    arpeggio_text_events: Sequence[Tuple[int, int, int]] = (),
    avoid_forward_in_tuplets: bool,
) -> Tuple[
    Dict[int, List[Tuple[int, int]]],
    Dict[Tuple[int, int, int], Tuple[List[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]], List[bool], List[bool], Dict[int, int]]],
    Dict[Tuple[int, int, int], List[Tuple[int, int, str, object, int]]],
]:
    """Compute measure voice order, secondary-voice plans, and clean cursor-hosted direction schedules."""
    sv_order_by_m: Dict[int, List[Tuple[int, int]]] = {}
    sv_pos_by_m: Dict[int, Dict[Tuple[int, int], int]] = {}
    sec_plan_by_msv: Dict[
        Tuple[int, int, int],
        Tuple[List[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]], List[bool], List[bool], Dict[int, int]],
    ] = {}
    reach_by_msv: Dict[
        Tuple[int, int, int],
        Tuple[Set[int], List[Tuple[int, int]], List[Tuple[int, int]]],
    ] = {}

    for m in range(first_m, last_m + 1):
        extra_s1 = sorted(
            {v for (mk, st, v), recs in records_by_msv.items() if mk == m and st == 1 and v > 1 and recs}
            | {v for (mk, st, v), gmap in grace_by_msv.items() if mk == m and st == 1 and v > 1 and gmap}
        )
        extra_s2 = sorted(
            {v for (mk, st, v), recs in records_by_msv.items() if mk == m and st == 2 and v > 1 and recs}
            | {v for (mk, st, v), gmap in grace_by_msv.items() if mk == m and st == 2 and v > 1 and gmap}
        )
        sv_order = [(1, 1)] + [(1, v) for v in extra_s1] + [(2, 1)] + [(2, v) for v in extra_s2]
        sv_order_by_m[m] = sv_order
        sv_pos_by_m[m] = {sv: idx for idx, sv in enumerate(sv_order)}

        m_len = layout.length(m)
        ts_m = layout.time_sigs[m]
        beat_divs = layout.beat_divs_for(m)
        phase_off = layout.phase_offset_for(m)
        is_pickup_m = (m == 0)

        for st, vo in sv_order:
            recs = records_by_msv.get((m, st, vo), [])
            g_onsets = sorted(grace_by_msv.get((m, st, vo), {}).keys())
            is_sec = vo > 1
            sec_events: Optional[List[Tuple[str, int, int, Optional[List[_MeasureNoteSeg]], int]]] = None
            if is_sec and avoid_forward_in_tuplets:
                plan = _plan_secondary_voice_events(recs, g_onsets, m_len, beat_divs, ts_m, is_pickup_m, phase_off)
                sec_plan_by_msv[(m, st, vo)] = plan
                sec_events = plan[0]
            reach_by_msv[(m, st, vo)] = _build_sv_reachability(
                recs,
                g_onsets,
                m_len,
                is_secondary_voice=is_sec,
                avoid_forward_in_tuplets=avoid_forward_in_tuplets,
                sec_events=sec_events,
            )

    accepted_splits_by_gap: Dict[Tuple[int, int, int, int, int], List[int]] = defaultdict(list)

    def _split_is_tuplet_free(m_k: int, a: int, b: int) -> bool:
        parts = _decompose_rest_span(
            a,
            b,
            layout.beat_divs_for(m_k),
            ts_m=layout.time_sigs[m_k],
            m_len=layout.length(m_k),
            is_pickup=(m_k == 0),
            phase_offset=layout.phase_offset_for(m_k),
        )
        return all(_DIV_TO_SYMBOL.get(int(d), ("quarter", 0, None))[2] is None for _, d in parts)

    def _try_accept_rest_split(m_k: int, sv: Tuple[int, int], ev_div: int) -> bool:
        _, rest_gaps, _ = reach_by_msv[(m_k, sv[0], sv[1])]
        for g_a, g_b in rest_gaps:
            if not (g_a < ev_div < g_b):
                continue
            gap_key = (m_k, sv[0], sv[1], g_a, g_b)
            prev_splits = accepted_splits_by_gap[gap_key]
            cand_splits = sorted(set(prev_splits) | {ev_div})
            sub_bounds = [g_a]
            for sp in cand_splits:
                if _split_is_tuplet_free(m_k, sub_bounds[-1], sp) and _split_is_tuplet_free(m_k, sp, g_b):
                    sub_bounds.append(sp)
            if ev_div in sub_bounds and all(sp in sub_bounds for sp in prev_splits):
                accepted_splits_by_gap[gap_key] = cand_splits
                return True
            return False
        return False

    def _can_reach_cleanly_now(m_k: int, sv: Tuple[int, int], ev_div: int) -> bool:
        if (m_k, sv[0], sv[1]) not in reach_by_msv:
            return False
        exact_ticks, rest_gaps, forward_gaps = reach_by_msv[(m_k, sv[0], sv[1])]
        if ev_div in exact_ticks:
            return True
        if any(f_a < ev_div < f_b for f_a, f_b in forward_gaps):
            return True
        if sv[1] == 1 and any(g_a < ev_div < g_b for g_a, g_b in rest_gaps):
            return _try_accept_rest_split(m_k, sv, ev_div)
        return False

    def _pick_clean_sv(m_k: int, ev_div: int, *, preferred_st: int = 1) -> Tuple[int, int]:
        sv_list = sv_order_by_m.get(m_k, [(1, 1), (2, 1)])
        pref_sv = (preferred_st, 1) if (preferred_st, 1) in sv_list else (1, 1)
        exact_p, _, _ = reach_by_msv[(m_k, pref_sv[0], pref_sv[1])]
        if ev_div in exact_p or _try_accept_rest_split(m_k, pref_sv, ev_div):
            return pref_sv
        # Tier 1: exact structural cursor on any other voice/staff in this measure (prefer same staff first)
        for sv in [x for x in sv_list if x != pref_sv and x[0] == preferred_st] + [
            x for x in sv_list if x != pref_sv and x[0] != preferred_st
        ]:
            if ev_div in reach_by_msv[(m_k, sv[0], sv[1])][0]:
                return sv
        # Tier 2: clean tuplet-free rest split on opposite staff voice 1
        for sv in sv_list:
            if sv == pref_sv or sv[1] != 1:
                continue
            if _try_accept_rest_split(m_k, sv, ev_div):
                return sv
        # Tier 3: secondary voice `<forward>` interior split
        for sv in sv_list:
            if sv == pref_sv:
                continue
            _, _, fwd_gaps = reach_by_msv[(m_k, sv[0], sv[1])]
            if any(f_a < ev_div < f_b for f_a, f_b in fwd_gaps):
                return sv
        return pref_sv

    # Unified direction stream per (measure, staff, voice):
    # canonical rank order at identical ticks:
    #   0: pedal stop, 1: wedge stop, 2: octave-shift stop, 3: dynamics,
    #   4: octave-shift start, 5: wedge start, 6: pedal start
    # Each entry: (ev_div, rank, kind, payload, payload_staff)
    dir_events_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, str, object, int]]] = defaultdict(list)

    for pm, pevs in pedal_events_by_measure.items():
        for ev_div, ptype in pevs:
            rk = 0 if ptype == "stop" else 6
            dir_events_by_msv[(int(pm), 2, 1)].append((int(ev_div), rk, "pedal", ptype, 2))

    for de in dyn_events_out:
        st_d = int(de.staff) if int(de.staff) in (1, 2) else 1
        m_d = int(de.measure)
        d_div = int(de.onset_div)
        host_sv = _pick_clean_sv(m_d, d_div, preferred_st=st_d)
        dir_events_by_msv[(m_d, host_sv[0], host_sv[1])].append((d_div, 3, "dynamics", de.marking, st_d))

    wedge_hosts: List[Tuple[int, Tuple[int, int], int, Tuple[int, int]]] = []
    wedge_intervals: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], int]] = []
    for idx_w, w in enumerate(wedge_events_out):
        sm, sdiv = int(w.start_measure), int(w.start_div)
        em, ediv = int(w.end_measure), int(w.end_div)
        host_s = _pick_clean_sv(sm, sdiv, preferred_st=1)
        host_e = _pick_clean_sv(em, ediv, preferred_st=1)
        if sm == em and sv_pos_by_m[sm][host_s] > sv_pos_by_m[em][host_e]:
            if _can_reach_cleanly_now(em, host_s, ediv):
                host_e = host_s
            else:
                host_s = (1, 1)
        s_key = (sm, sv_pos_by_m[sm][host_s], sdiv, 1)
        e_key = (em, sv_pos_by_m[em][host_e], ediv, 0)
        wedge_hosts.append((sm, host_s, em, host_e))
        wedge_intervals.append((s_key, e_key, idx_w))

    wedge_nums = _allocate_doc_span_numbers(wedge_intervals)
    for idx_w, w in enumerate(wedge_events_out):
        sm, host_s, em, host_e = wedge_hosts[idx_w]
        w_num = wedge_nums[idx_w]
        dir_events_by_msv[(sm, host_s[0], host_s[1])].append(
            (int(w.start_div), 5, "wedge", (w.kind, w_num), 1)
        )
        dir_events_by_msv[(em, host_e[0], host_e[1])].append(
            (int(w.end_div), 1, "wedge", ("stop", w_num), 1)
        )

    ottava_voices: List[Tuple[int, int, int, Optional[int]]] = []
    ottava_intervals: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], int]] = []
    for idx_o, sp in enumerate(ottava_spans_out):
        st_o = int(sp.staff) if int(sp.staff) in (1, 2) else 1
        v_start, v_stop, grace_stop_div = _resolve_ottava_span_voices(
            sp, sv_order_by_m, records_by_msv, grace_by_msv, layout
        )
        sm, em = int(sp.start_measure), int(sp.end_measure)
        stop_div_eff = int(sp.end_div) if grace_stop_div is None else int(grace_stop_div)
        s_key = (sm, sv_pos_by_m[sm].get((st_o, v_start), 0), int(sp.start_div), 1)
        e_key = (em, sv_pos_by_m[em].get((st_o, v_stop), 0), stop_div_eff, 0)
        ottava_voices.append((st_o, v_start, v_stop, grace_stop_div))
        ottava_intervals.append((s_key, e_key, idx_o))

    ottava_nums = _allocate_doc_span_numbers(ottava_intervals)
    for idx_o, sp in enumerate(ottava_spans_out):
        st_o, v_start, v_stop, grace_stop_div = ottava_voices[idx_o]
        o_num = ottava_nums[idx_o]
        place_o = "below" if sp.shift_type == "up" else "above"
        dir_events_by_msv[(int(sp.start_measure), st_o, v_start)].append(
            (int(sp.start_div), 4, "octave_shift", (sp.shift_type, place_o, int(sp.size), o_num), st_o)
        )
        stop_div_eff = int(sp.end_div) if grace_stop_div is None else int(grace_stop_div)
        # Rank 7 schedules grace-ended `<octave-shift type="stop"/>` immediately AFTER `_emit_grace_at_onset`
        stop_rank = 2 if grace_stop_div is None else 7
        dir_events_by_msv[(int(sp.end_measure), st_o, v_stop)].append(
            (stop_div_eff, stop_rank, "octave_shift", ("stop", place_o, int(sp.size), o_num), st_o)
        )

    for m_a, on_a, st_a in arpeggio_text_events:
        st_eff = int(st_a) if int(st_a) in (1, 2) else 1
        host_sv = _pick_clean_sv(int(m_a), int(on_a), preferred_st=st_eff)
        place_a = "above" if st_eff == 1 else "below"
        dir_events_by_msv[(int(m_a), host_sv[0], host_sv[1])].append(
            (int(on_a), 5, "arpeggio_text", ("arp.", place_a, "italic"), st_eff)
        )

    # Re-plan secondary voices that host interior non-pedal directions so `_plan_secondary_voice_gap`
    # guards triplet cuts with `hidden_rest` instead of splitting `<forward>` into unsafe durations.
    if avoid_forward_in_tuplets:
        for (m, st, vo), d_evs in dir_events_by_msv.items():
            if vo <= 1 or (m, st, vo) not in sec_plan_by_msv:
                continue
            m_len_m = layout.length(m)
            cuts = sorted(
                {ev_div for ev_div, _rk, kind, _pl, _ev_st in d_evs if 0 < ev_div < m_len_m and kind != "pedal"}
            )
            if not cuts:
                continue
            recs = records_by_msv.get((m, st, vo), [])
            g_onsets = sorted(grace_by_msv.get((m, st, vo), {}).keys())
            sec_plan_by_msv[(m, st, vo)] = _plan_secondary_voice_events(
                recs,
                g_onsets,
                m_len_m,
                layout.beat_divs_for(m),
                layout.time_sigs[m],
                (m == 0),
                layout.phase_offset_for(m),
                dir_cut_divs=cuts,
            )

    return sv_order_by_m, sec_plan_by_msv, dir_events_by_msv


def _apply_arpeggio_detection(
    score_result: ScoreResult,
    arpeggio_config: Optional[RolledChordConfig],
) -> Tuple[ScoreResult, Optional[Dict[int, str]], Optional[Dict[int, int]]]:
    """Run non-destructive OSMD-safe rolled-chord detection.

    Any detected roll group that would be suppressed as a singleton or strict subset of a single
    reconciled chord (e.g., colliding with an unrelated note at the anchor tick) has its snapped
    timing reverted back to `score_result.notes` so distinct attacks are never erased without a
    roll mark.
    """
    if not score_result.notes:
        return score_result, None, None
    raw_meta = score_result.metadata if isinstance(score_result.metadata, dict) else {}
    grid_arp = raw_meta.get("beat_grid_v2", score_result.beat_grid)
    mmap_raw = raw_meta.get("measure_map")
    mmap = mmap_raw if isinstance(mmap_raw, Sequence) else None
    arp_res = detect_rolled_chords(
        score_result.notes,
        beat_grid=grid_arp,
        pedal_lines=score_result.pedal_lines,
        measure_map=mmap,
        config=arpeggio_config,
    )
    if not arp_res.groups:
        return score_result, None, None

    orig_notes = list(score_result.notes)
    cur_notes = list(arp_res.adjusted_notes)
    arp_by_idx: Optional[Dict[int, str]] = dict(arp_res.arpeggiate_by_index)
    gid_by_idx: Optional[Dict[int, int]] = dict(arp_res.arpeggiate_group_by_index)

    def _wrap(ns: List[QuantizedNote]) -> ScoreResult:
        return ScoreResult(
            beat_grid=score_result.beat_grid,
            key_fifths=score_result.key_fifths,
            key_mode=score_result.key_mode,
            notes=ns,
            pedal_lines=score_result.pedal_lines,
            title=score_result.title,
            composer=score_result.composer,
            metadata=score_result.metadata,
        )

    updated = _wrap(cur_notes)
    while arp_by_idx and gid_by_idx:
        tmp_layout = _build_measure_layout(updated)
        tmp_segs, tmp_layout = _split_notes_into_measures(
            updated,
            layout=tmp_layout,
            arpeggiate_by_index=arp_by_idx,
            arpeggiate_group_by_index=gid_by_idx,
        )
        tmp_recs = _build_reconciled_chord_records(tmp_segs, tmp_layout)
        suppressed_gids = _find_suppressed_arpeggio_groups(tmp_recs)
        if not suppressed_gids:
            break
        changed = False
        for idx_n, gid_n in list(gid_by_idx.items()):
            if gid_n in suppressed_gids:
                if 0 <= idx_n < len(orig_notes):
                    cur_notes[idx_n] = orig_notes[idx_n]
                arp_by_idx.pop(idx_n, None)
                gid_by_idx.pop(idx_n, None)
                changed = True
        if not changed:
            break
        if not arp_by_idx or not gid_by_idx:
            return score_result, None, None
        updated = _wrap(cur_notes)

    return updated, arp_by_idx, gid_by_idx


def build_musicxml_tree(
    result: ScoreResult,
    auto_clefs: bool = True,
    detect_repeats: bool = False,
    repeat_config: Optional[RepeatConfig] = None,
    tidy_micro_rests: bool = True,
    avoid_forward_in_tuplets: bool = True,
    *,
    emit_dynamics: bool = True,
    emit_ottava: bool = True,
    detect_arpeggios: bool = True,
    arpeggio_config: Optional[RolledChordConfig] = None,
    simplify: Optional[str] = None,
    simplify_config: Optional[SimplifyConfig] = None,
) -> ET.ElementTree:
    """Build a valid MusicXML 3.1 ElementTree for a two-staff piano ScoreResult."""
    orig_result = result
    work_result = result
    has_simplify = simplify is not None or simplify_config is not None
    eff_mode = (simplify if simplify is not None else simplify_config.mode) if has_simplify else "clean"

    pre_simp_res: Optional[ScoreResult] = None
    pre_gid_by_idx: Optional[Dict[int, int]] = None
    if detect_arpeggios and has_simplify:
        pre_simp_res, _, pre_gid_by_idx = _apply_arpeggio_detection(orig_result, arpeggio_config)
        work_result = pre_simp_res

    if has_simplify:
        work_result = simplify_score_result(work_result, mode=eff_mode, config=simplify_config)

    def _note_moved(a: QuantizedNote, b: QuantizedNote) -> bool:
        return (
            int(round(float(a.onset_quarter) * DIVISIONS_PER_QUARTER))
            != int(round(float(b.onset_quarter) * DIVISIONS_PER_QUARTER))
            or int(round(float(a.duration_quarter) * DIVISIONS_PER_QUARTER))
            != int(round(float(b.duration_quarter) * DIVISIONS_PER_QUARTER))
        )

    def _nkey(nt: QuantizedNote) -> Tuple[str, float, int, int]:
        return (str(nt.note_id), round(float(nt.onset_sec), 6), int(nt.pitch), int(nt.staff))

    def _rollback_non_surviving_rolls(
        base_res: ScoreResult,
        snapped_res: ScoreResult,
        snapped_gid_by_idx: Optional[Dict[int, int]],
        final_res: ScoreResult,
        final_arp_by_idx: Optional[Dict[int, str]],
    ) -> Tuple[Optional[ScoreResult], Set[Tuple[str, float, int, int]]]:
        if not snapped_gid_by_idx:
            return None, set()
        surviving_keys = {
            _nkey(final_res.notes[idx])
            for idx in (final_arp_by_idx or {}).keys()
            if 0 <= idx < len(final_res.notes)
        }
        by_gid: Dict[int, List[int]] = defaultdict(list)
        for idx_p, g_p in snapped_gid_by_idx.items():
            by_gid[g_p].append(idx_p)
        revert_idxs: Set[int] = set()
        for _g_p, idxs_p in by_gid.items():
            if any(_note_moved(base_res.notes[i], snapped_res.notes[i]) for i in idxs_p):
                kept_cnt = sum(1 for i in idxs_p if _nkey(snapped_res.notes[i]) in surviving_keys)
                if kept_cnt < 2:
                    revert_idxs.update(idxs_p)
        if not revert_idxs:
            return None, set()
        restored = list(snapped_res.notes)
        reverted_keys: Set[Tuple[str, float, int, int]] = set()
        for idx_r in revert_idxs:
            restored[idx_r] = base_res.notes[idx_r]
            reverted_keys.add(_nkey(base_res.notes[idx_r]))
        return (
            ScoreResult(
                beat_grid=base_res.beat_grid,
                key_fifths=base_res.key_fifths,
                key_mode=base_res.key_mode,
                notes=restored,
                pedal_lines=base_res.pedal_lines,
                title=base_res.title,
                composer=base_res.composer,
                metadata=base_res.metadata,
            ),
            reverted_keys,
        )

    arpeggiate_by_index: Optional[Dict[int, str]] = None
    arpeggiate_group_by_index: Optional[Dict[int, int]] = None
    if detect_arpeggios:
        pre_res = work_result
        work_result, arpeggiate_by_index, arpeggiate_group_by_index = _apply_arpeggio_detection(
            work_result, arpeggio_config
        )

        # If simplification caused a pre-snapped roll group to collapse or be suppressed (e.g.,
        # merging voices into a partial-chord collision or reducing a 3-note roll to <=2 notes),
        # restore ONLY those non-surviving pre-snapped groups back to original unsimplified timing
        # and re-run simplify so chord-density and hand-span choices use the preserved separate attacks.
        if has_simplify and pre_simp_res is not None and pre_gid_by_idx:
            rebuilt_pre, _ = _rollback_non_surviving_rolls(
                orig_result, pre_simp_res, pre_gid_by_idx, work_result, arpeggiate_by_index
            )
            if rebuilt_pre is not None:
                work_result = simplify_score_result(rebuilt_pre, mode=eff_mode, config=simplify_config)
                pre_res = work_result
                work_result, arpeggiate_by_index, arpeggiate_group_by_index = _apply_arpeggio_detection(
                    work_result, arpeggio_config
                )

        if has_simplify and arpeggiate_by_index:
            moved = any(_note_moved(a, b) for a, b in zip(pre_res.notes, work_result.notes))
            if moved:
                snapped_res = work_result
                snapped_gids = arpeggiate_group_by_index
                work_result = simplify_score_result(snapped_res, mode=eff_mode, config=simplify_config)
                work_result, arpeggiate_by_index, arpeggiate_group_by_index = _apply_arpeggio_detection(
                    work_result, arpeggio_config
                )
                rolled_back, reverted_keys = _rollback_non_surviving_rolls(
                    pre_res, snapped_res, snapped_gids, work_result, arpeggiate_by_index
                )
                if rolled_back is not None:
                    base_post = simplify_score_result(rolled_back, mode=eff_mode, config=simplify_config)
                    cand_res, cand_arp, cand_gid = _apply_arpeggio_detection(base_post, arpeggio_config)
                    if cand_arp and cand_gid and reverted_keys:
                        drop_gids = {
                            gid_c
                            for idx_c, gid_c in cand_gid.items()
                            if 0 <= idx_c < len(base_post.notes) and _nkey(base_post.notes[idx_c]) in reverted_keys
                        }
                        if drop_gids:
                            kept_notes = list(cand_res.notes)
                            new_arp = dict(cand_arp)
                            new_gid = dict(cand_gid)
                            for idx_c, gid_c in list(new_gid.items()):
                                if gid_c in drop_gids:
                                    kept_notes[idx_c] = base_post.notes[idx_c]
                                    new_arp.pop(idx_c, None)
                                    new_gid.pop(idx_c, None)
                            cand_res = ScoreResult(
                                beat_grid=base_post.beat_grid,
                                key_fifths=base_post.key_fifths,
                                key_mode=base_post.key_mode,
                                notes=kept_notes,
                                pedal_lines=base_post.pedal_lines,
                                title=base_post.title,
                                composer=base_post.composer,
                                metadata=base_post.metadata,
                            )
                            cand_arp = new_arp or None
                            cand_gid = new_gid or None
                    work_result = cand_res
                    arpeggiate_by_index = cand_arp
                    arpeggiate_group_by_index = cand_gid

    result = work_result
    unfolded_layout = _build_measure_layout(result)
    segs_by_measure, unfolded_layout = _split_notes_into_measures(
        result,
        layout=unfolded_layout,
        arpeggiate_by_index=arpeggiate_by_index,
        arpeggiate_group_by_index=arpeggiate_group_by_index,
    )
    unfolded_records_by_msv = _build_reconciled_chord_records(segs_by_measure, unfolded_layout)
    unfolded_grace_by_msv = _extract_grace_notes(result, unfolded_layout)
    unfolded_first_m, unfolded_last_m = unfolded_layout.first_measure, unfolded_layout.last_measure
    total_start_div = unfolded_layout.starts[unfolded_first_m]
    total_piece_divs = unfolded_layout.total_divs

    meta = result.metadata if isinstance(result.metadata, dict) else {}

    existing_rm = None if has_simplify else meta.get("repeat_map")
    active_repeat_map: Optional[Mapping[str, object]] = None
    cached_dyn_compatible = True
    if emit_dynamics and isinstance(existing_rm, Mapping) and existing_rm.get("folded"):
        from .repeats import repeat_map_violates_velocity_contrast

        if repeat_map_violates_velocity_contrast(result, unfolded_layout, existing_rm, max_bar_vel_diff=28.0):
            cached_dyn_compatible = False
    if detect_repeats:
        if (
            repeat_config is None
            and not arpeggiate_by_index
            and cached_dyn_compatible
            and isinstance(existing_rm, Mapping)
            and existing_rm.get("folded")
            and isinstance(existing_rm.get("repeats"), Sequence)
        ):
            active_repeat_map = existing_rm
        else:
            from .repeats import RepeatConfig as _RepeatConfig, detect_repeat_sections

            cfg = repeat_config if repeat_config is not None else _RepeatConfig()
            computed_rm = detect_repeat_sections(
                result,
                config=cfg,
                arpeggiate_by_index=arpeggiate_by_index,
                max_bar_vel_diff=28.0 if emit_dynamics else None,
            )
            if isinstance(result.metadata, dict) and (
                "repeat_map" not in result.metadata or repeat_config is not None or not cached_dyn_compatible
            ):
                result.metadata["repeat_map"] = computed_rm
            active_repeat_map = computed_rm
    elif (
        cached_dyn_compatible
        and isinstance(existing_rm, Mapping)
        and existing_rm.get("folded")
        and isinstance(existing_rm.get("repeats"), Sequence)
    ):
        active_repeat_map = existing_rm

    raw_repeats = active_repeat_map.get("repeats") if active_repeat_map is not None else None
    is_folded = bool(
        active_repeat_map is not None
        and active_repeat_map.get("folded")
        and isinstance(raw_repeats, Sequence)
        and len(raw_repeats) > 0
    )

    blocked_cross_bar: set[int] = set()
    if is_folded:
        assert isinstance(raw_repeats, Sequence)
        for rep in raw_repeats:
            p1_s, p1_e = int(rep["unfolded_pass1"][0]), int(rep["unfolded_pass1"][1])
            p2_s, p2_e = int(rep["unfolded_pass2"][0]), int(rep["unfolded_pass2"][1])
            blocked_cross_bar.update({p1_s - 1, p1_e, p2_s - 1, p2_e})
            for vk in ("volta1_unfolded", "volta2_unfolded"):
                rv = rep.get(vk)
                if rv is not None:
                    blocked_cross_bar.update({int(rv[0]) - 1, int(rv[1])})

    # Normalize pedal intervals at exact integer division resolution before tidying micro-rests
    # so sustain-covered post-release gaps never trigger spurious <staccato/>.
    raw_pedal_divs: List[Tuple[int, int]] = []
    for pl in result.pedal_lines:
        on_d = max(total_start_div, min(total_piece_divs, int(round(pl.onset_quarter * DIVISIONS_PER_QUARTER))))
        off_d = max(total_start_div, min(total_piece_divs, int(round(pl.offset_quarter * DIVISIONS_PER_QUARTER))))
        if off_d <= on_d:
            continue
        raw_pedal_divs.append((on_d, off_d))
    raw_pedal_divs.sort()
    merged_pedal_divs: List[Tuple[int, int]] = []
    for on_d, off_d in raw_pedal_divs:
        if merged_pedal_divs and on_d <= merged_pedal_divs[-1][1]:
            merged_pedal_divs[-1] = (merged_pedal_divs[-1][0], max(merged_pedal_divs[-1][1], off_d))
        else:
            merged_pedal_divs.append((on_d, off_d))

    if tidy_micro_rests:
        _tidy_micro_rests(
            unfolded_records_by_msv,
            unfolded_grace_by_msv,
            unfolded_layout,
            blocked_cross_bar_measures=blocked_cross_bar,
            pedal_divs=merged_pedal_divs,
        )

    _relocate_grace_notes_inside_held_notes(
        unfolded_records_by_msv,
        unfolded_grace_by_msv,
        unfolded_layout,
    )

    raw_key_segs = meta.get("key_segments")
    key_segments: Optional[List[Tuple[int, int, int, str]]] = None
    if raw_key_segs:
        key_segments = [
            (int(s_b), int(e_b), int(kf), str(km))
            for s_b, e_b, kf, km in raw_key_segs
        ]

    raw_tempo_segs = meta.get("tempo_segments")
    tempo_segments: Optional[List[Tuple[int, int, float]]] = None
    if raw_tempo_segs:
        tempo_segments = [
            (int(s_b), int(e_b), float(bpm))
            for s_b, e_b, bpm in raw_tempo_segs
        ]

    explicit_clef_segs = _parse_clef_segments_metadata(meta.get("clef_segments"), unfolded_last_m)

    left_barlines: Dict[int, Tuple[Optional[str], Optional[Tuple[str, str]], Optional[str]]] = {}
    right_barlines: Dict[int, Tuple[Optional[str], Optional[Tuple[str, str]], Optional[str]]] = {}
    repeat_clef_reset_src: Dict[int, int] = {}

    if not is_folded:
        layout = unfolded_layout
        records_by_msv = unfolded_records_by_msv
        grace_by_msv = unfolded_grace_by_msv
        first_m, last_m = unfolded_first_m, unfolded_last_m

        auto_clef_segs: Optional[Dict[int, List[Tuple[int, int, str]]]] = None
        if auto_clefs and len(explicit_clef_segs) < 2:
            auto_clef_segs = estimate_clef_segments(
                result.notes,
                layout=layout,
                records_by_msv=records_by_msv,
            )

        resolved_clef_segs: Dict[int, List[Tuple[int, int, str]]] = {}
        for staff in (1, 2):
            if staff in explicit_clef_segs:
                resolved_clef_segs[staff] = explicit_clef_segs[staff]
            elif auto_clef_segs is not None:
                resolved_clef_segs[staff] = auto_clef_segs[staff]
            else:
                resolved_clef_segs[staff] = [(0, last_m, _DEFAULT_STAFF_CLEF[staff])]

        key_by_measure: Dict[int, Tuple[int, str]] = {}
        tempo_by_measure = _resolve_tempo_by_measure(
            result,
            unfolded_layout,
            [(m, m) for m in range(first_m, last_m + 1)],
            tempo_segments,
        )
        qpb_by_measure: Dict[int, float] = {}
        clef_by_measure: Dict[int, Tuple[str, str]] = {}
        for m in range(first_m, last_m + 1):
            bar_0 = max(0, m - 1)
            key_by_measure[m] = _key_for_bar(bar_0, result.key_fifths, result.key_mode, key_segments)
            qpb_by_measure[m] = layout.tempo_qpb_for(m)
            clef_by_measure[m] = (
                _clef_for_bar(bar_0, _DEFAULT_STAFF_CLEF[1], resolved_clef_segs[1]),
                _clef_for_bar(bar_0, _DEFAULT_STAFF_CLEF[2], resolved_clef_segs[2]),
            )

        _fix_chord_augmented_unisons_in_records(records_by_msv, key_by_measure, grace_by_msv=grace_by_msv)

        pedal_events_by_measure: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for on_d, off_d in merged_pedal_divs:
            m_on, rel_on = layout.div_to_measure_rel(on_d)
            m_off, rel_off = layout.div_to_measure_rel(off_d)
            pedal_events_by_measure[m_on].append((rel_on, "start"))
            pedal_events_by_measure[m_off].append((rel_off, "stop"))
    else:
        assert isinstance(raw_repeats, Sequence)
        sorted_reps = sorted(raw_repeats, key=lambda r: int(r["unfolded_pass1"][0]))
        rep_by_start: Dict[int, Mapping[str, object]] = {
            int(r["unfolded_pass1"][0]): r for r in sorted_reps
        }

        kept_pairs: List[Tuple[int, int]] = []  # (visual_m, unfolded_m)
        unfolded_to_kept_visual: Dict[int, int] = {}
        dropped_unfolded: set[int] = set()
        boundary_divs_set: set[int] = set()
        repeat_visual_specs: List[Tuple[Tuple[int, int], Optional[Tuple[int, int]], Optional[Tuple[int, int]]]] = []

        if unfolded_first_m == 0:
            kept_pairs.append((0, 0))
            unfolded_to_kept_visual[0] = 0

        next_vis = 1
        u_m = 1
        while u_m <= unfolded_last_m:
            rep = rep_by_start.get(u_m)
            if rep is None:
                kept_pairs.append((next_vis, u_m))
                unfolded_to_kept_visual[u_m] = next_vis
                next_vis += 1
                u_m += 1
                continue

            p1_s, p1_e = int(rep["unfolded_pass1"][0]), int(rep["unfolded_pass1"][1])
            p2_s, p2_e = int(rep["unfolded_pass2"][0]), int(rep["unfolded_pass2"][1])
            raw_v1 = rep.get("volta1_unfolded")
            raw_v2 = rep.get("volta2_unfolded")
            v1_rng = (int(raw_v1[0]), int(raw_v1[1])) if raw_v1 is not None else None
            v2_rng = (int(raw_v2[0]), int(raw_v2[1])) if raw_v2 is not None else None
            kept_pass = int(rep.get("kept_pass", 1))

            body_src = (p1_s, p1_e) if kept_pass == 1 else (p2_s, p2_e)
            drop_src = (p2_s, p2_e) if kept_pass == 1 else (p1_s, p1_e)
            for dm in range(drop_src[0], drop_src[1] + 1):
                dropped_unfolded.add(dm)

            # Collect all repeat & volta boundaries in unfolded global divisions for pedal clipping
            boundary_divs_set.add(unfolded_layout.starts[p1_s])
            boundary_divs_set.add(unfolded_layout.ends[p1_e])
            boundary_divs_set.add(unfolded_layout.starts[p2_s])
            boundary_divs_set.add(unfolded_layout.ends[p2_e])
            if v1_rng is not None:
                boundary_divs_set.add(unfolded_layout.starts[v1_rng[0]])
                boundary_divs_set.add(unfolded_layout.ends[v1_rng[1]])
            if v2_rng is not None:
                boundary_divs_set.add(unfolded_layout.starts[v2_rng[0]])
                boundary_divs_set.add(unfolded_layout.ends[v2_rng[1]])

            vis_body_s = next_vis
            for um_k in range(body_src[0], body_src[1] + 1):
                kept_pairs.append((next_vis, um_k))
                unfolded_to_kept_visual[um_k] = next_vis
                next_vis += 1
            vis_body_e = next_vis - 1

            vis_v1: Optional[Tuple[int, int]] = None
            if v1_rng is not None:
                vis_v1_s = next_vis
                for um_k in range(v1_rng[0], v1_rng[1] + 1):
                    kept_pairs.append((next_vis, um_k))
                    unfolded_to_kept_visual[um_k] = next_vis
                    next_vis += 1
                vis_v1 = (vis_v1_s, next_vis - 1)

            vis_v2: Optional[Tuple[int, int]] = None
            if v2_rng is not None:
                vis_v2_s = next_vis
                for um_k in range(v2_rng[0], v2_rng[1] + 1):
                    kept_pairs.append((next_vis, um_k))
                    unfolded_to_kept_visual[um_k] = next_vis
                    next_vis += 1
                vis_v2 = (vis_v2_s, next_vis - 1)

            repeat_visual_specs.append(((vis_body_s, vis_body_e), vis_v1, vis_v2))
            span_last = v2_rng[1] if v2_rng is not None else p2_e
            u_m = span_last + 1

        # Build compact visual _MeasureLayout
        v_starts: Dict[int, int] = {}
        v_ends: Dict[int, int] = {}
        v_time_sigs: Dict[int, TimeSignature] = {}
        v_beat_divs: Dict[int, int] = {}
        v_tempo_qpb: Dict[int, float] = {}
        v_grid_qpb: Dict[int, float] = {}
        v_cur = 0
        for v_m, um_k in kept_pairs:
            m_len = unfolded_layout.length(um_k)
            v_starts[v_m] = v_cur
            v_ends[v_m] = v_cur + m_len
            v_time_sigs[v_m] = unfolded_layout.time_sigs[um_k]
            v_beat_divs[v_m] = unfolded_layout.beat_divs_for(um_k)
            v_tempo_qpb[v_m] = unfolded_layout.tempo_qpb_for(um_k)
            v_grid_qpb[v_m] = unfolded_layout.grid_qpb_for(um_k)
            v_cur += m_len

        first_m = kept_pairs[0][0]
        last_m = kept_pairs[-1][0]
        layout = _MeasureLayout(
            first_measure=first_m,
            last_measure=last_m,
            starts=v_starts,
            ends=v_ends,
            time_sigs=v_time_sigs,
            total_divs=v_cur,
            beat_divs=v_beat_divs,
            tempo_qpb=v_tempo_qpb,
            grid_qpb=v_grid_qpb,
            pickup_phase_div=unfolded_layout.pickup_phase_div,
        )

        # Register MusicXML 3.1 repeat & volta barline specifications
        for vis_body, vis_v1, vis_v2 in repeat_visual_specs:
            left_barlines[vis_body[0]] = ("heavy-light", None, "forward")
            if vis_v1 is None:
                right_barlines[vis_body[1]] = ("light-heavy", None, "backward")
                repeat_clef_reset_src[vis_body[0]] = vis_body[1]
            else:
                left_barlines[vis_v1[0]] = (None, ("1", "start"), None)
                right_barlines[vis_v1[1]] = ("light-heavy", ("1", "stop"), "backward")
                repeat_clef_reset_src[vis_body[0]] = vis_v1[1]
                if vis_v2 is not None:
                    left_barlines[vis_v2[0]] = (None, ("2", "start"), None)
                    if vis_v2[1] == last_m:
                        right_barlines[vis_v2[1]] = ("light-heavy", ("2", "stop"), None)
                    else:
                        right_barlines[vis_v2[1]] = (None, ("2", "discontinue"), None)
                    repeat_clef_reset_src[vis_v2[0]] = vis_body[1]

        # Remap chord records & grace notes to kept visual measures; defensively clear any tie
        # crossing a non-contiguous/dropped measure seam so ties remain strictly balanced.
        records_by_msv = {}
        grace_by_msv = {}
        prev_u_for_v: Dict[int, Optional[int]] = {}
        next_u_for_v: Dict[int, Optional[int]] = {}
        for idx_p, (v_m, um_k) in enumerate(kept_pairs):
            prev_u_for_v[v_m] = kept_pairs[idx_p - 1][1] if idx_p > 0 else None
            next_u_for_v[v_m] = kept_pairs[idx_p + 1][1] if (idx_p + 1 < len(kept_pairs)) else None

        for (um_k, st_k, vo_k), recs in unfolded_records_by_msv.items():
            v_m = unfolded_to_kept_visual.get(um_k)
            if v_m is None:
                continue
            m_len = layout.length(v_m)
            seam_before = prev_u_for_v[v_m] is None or prev_u_for_v[v_m] != um_k - 1
            seam_after = next_u_for_v[v_m] is None or next_u_for_v[v_m] != um_k + 1
            if seam_before or seam_after:
                for on_d, dur_d, uniq_chord in recs:
                    if seam_before and on_d == 0:
                        for seg in uniq_chord:
                            if seg.tie_stop:
                                seg.tie_stop = False
                                seg.arpeggiate_dir = None
                                seg.arpeggiate_group_id = None
                    if seam_after and on_d + dur_d == m_len:
                        for seg in uniq_chord:
                            seg.tie_start = False
            records_by_msv[(v_m, st_k, vo_k)] = recs

        for (um_k, st_k, vo_k), gmap in unfolded_grace_by_msv.items():
            v_m = unfolded_to_kept_visual.get(um_k)
            if v_m is not None:
                grace_by_msv[(v_m, st_k, vo_k)] = gmap

        # Estimate clefs on the kept/folded visual measures
        auto_clef_segs = None
        if auto_clefs and len(explicit_clef_segs) < 2:
            auto_clef_segs = estimate_clef_segments(
                result.notes,
                layout=layout,
                records_by_msv=records_by_msv,
            )

        key_by_measure = {}
        tempo_by_measure = _resolve_tempo_by_measure(
            result,
            unfolded_layout,
            kept_pairs,
            tempo_segments,
        )
        qpb_by_measure = {}
        clef_by_measure = {}
        for v_m, um_k in kept_pairs:
            u_bar_0 = max(0, um_k - 1)
            v_bar_0 = max(0, v_m - 1)
            key_by_measure[v_m] = _key_for_bar(u_bar_0, result.key_fifths, result.key_mode, key_segments)
            qpb_by_measure[v_m] = layout.tempo_qpb_for(v_m)
            c_pair: List[str] = []
            for staff in (1, 2):
                if staff in explicit_clef_segs:
                    c_pair.append(_clef_for_bar(u_bar_0, _DEFAULT_STAFF_CLEF[staff], explicit_clef_segs[staff]))
                elif auto_clef_segs is not None:
                    c_pair.append(_clef_for_bar(v_bar_0, _DEFAULT_STAFF_CLEF[staff], auto_clef_segs[staff]))
                else:
                    c_pair.append(_DEFAULT_STAFF_CLEF[staff])
            clef_by_measure[v_m] = (c_pair[0], c_pair[1])

        _fix_chord_augmented_unisons_in_records(records_by_msv, key_by_measure, grace_by_msv=grace_by_msv)

        # Clip/split sustain pedal intervals at every repeat & volta boundary so dropping duplicate
        # bars NEVER orphans a <pedal type="start"/> or breaks pedal_starts == pedal_stops.
        sorted_boundaries = sorted(b for b in boundary_divs_set if 0 < b < total_piece_divs)
        clipped_pedals = _split_intervals_at_boundaries(merged_pedal_divs, sorted_boundaries)
        pedal_events_by_measure = defaultdict(list)
        for s_on, s_off in clipped_pedals:
            if s_off <= s_on:
                continue
            um_on, rel_on = unfolded_layout.div_to_measure_rel(s_on)
            if um_on in dropped_unfolded:
                continue
            um_off, rel_off_m1 = unfolded_layout.div_to_measure_rel(s_off - 1)
            if um_off in dropped_unfolded:
                continue
            v_on = unfolded_to_kept_visual.get(um_on)
            v_off = unfolded_to_kept_visual.get(um_off)
            if v_on is None or v_off is None:
                continue
            pedal_events_by_measure[v_on].append((rel_on, "start"))
            pedal_events_by_measure[v_off].append((rel_off_m1 + 1, "stop"))

    # Collect visual repeat/volta/seam boundaries when folded so neither wedges nor ottava
    # spans ever cross repeat barlines or non-contiguous measure seams.
    if not is_folded:
        visual_blocked_boundaries: List[int] = []
        eff_clef_segs_for_ottava = resolved_clef_segs
    else:
        vis_b_set: set[int] = set()
        for v_m in left_barlines:
            if layout.starts[v_m] > layout.starts[first_m]:
                vis_b_set.add(layout.starts[v_m])
        for v_m in right_barlines:
            if layout.ends[v_m] < layout.total_divs:
                vis_b_set.add(layout.ends[v_m])
        for v_m, um_k in kept_pairs:
            if prev_u_for_v.get(v_m) is not None and prev_u_for_v[v_m] != um_k - 1:
                vis_b_set.add(layout.starts[v_m])
        visual_blocked_boundaries = sorted(vis_b_set)
        eff_clef_segs_for_ottava = _clef_segments_from_by_measure(clef_by_measure, first_m, last_m)

    dyn_events_out: List[DynamicEvent] = []
    wedge_events_out: List[WedgeEvent] = []
    if emit_dynamics:
        if not is_folded:
            dyn_events_out, wedge_events_out = estimate_dynamics_and_wedges(
                result.notes,
                layout,
            )
        else:
            unf_dyns, unf_wedges = estimate_dynamics_and_wedges(
                result.notes,
                unfolded_layout,
                blocked_boundary_divs=sorted_boundaries,
            )
            # Track active unfolded dynamic marking at every unfolded measure entry & exit
            unf_dyn_by_m: Dict[int, List[DynamicEvent]] = defaultdict(list)
            for de in unf_dyns:
                unf_dyn_by_m[de.measure].append(de)
            unf_entry_marking: Dict[int, Optional[str]] = {}
            unf_exit_marking: Dict[int, Optional[str]] = {}
            cur_mk: Optional[str] = None
            for um in range(unfolded_first_m, unfolded_last_m + 1):
                unf_entry_marking[um] = cur_mk
                for de in sorted(unf_dyn_by_m.get(um, ()), key=lambda x: x.onset_div):
                    cur_mk = de.marking
                unf_exit_marking[um] = cur_mk

            kept_u_by_v = {v_m: um_k for v_m, um_k in kept_pairs}
            for de in unf_dyns:
                v_m = unfolded_to_kept_visual.get(de.measure)
                if v_m is not None:
                    dyn_events_out.append(
                        DynamicEvent(
                            measure=int(v_m),
                            onset_div=int(de.onset_div),
                            staff=int(de.staff),
                            marking=de.marking,
                        )
                    )
            # Restore entry dynamics across visual repeat seams (e.g., pass-2 change before
            # continuation) and loop-back boundaries.
            kept_dyn_by_vm: Dict[int, List[DynamicEvent]] = defaultdict(list)
            for de in dyn_events_out:
                kept_dyn_by_vm[de.measure].append(de)
            vis_active_marking: Optional[str] = None
            for v_m, um_k in kept_pairs:
                prev_u = prev_u_for_v.get(v_m)
                seam_before = (prev_u is None and um_k > unfolded_first_m) or (
                    prev_u is not None and prev_u != um_k - 1
                )
                reset_src = repeat_clef_reset_src.get(v_m)

                m_evs = sorted(kept_dyn_by_vm.get(v_m, ()), key=lambda d: d.onset_div)
                has_start_dyn = any(d.onset_div == 0 for d in m_evs)
                desired_entry = unf_entry_marking.get(um_k)

                need_restate = False
                if not has_start_dyn and desired_entry is not None:
                    if seam_before and vis_active_marking != desired_entry:
                        need_restate = True
                    elif reset_src is not None:
                        u_src = kept_u_by_v.get(reset_src)
                        if u_src is not None:
                            mk_exit = unf_exit_marking.get(u_src)
                            if mk_exit is not None and desired_entry != mk_exit:
                                need_restate = True
                if need_restate and desired_entry is not None:
                    ev_restate = DynamicEvent(measure=int(v_m), onset_div=0, staff=1, marking=desired_entry)
                    dyn_events_out.append(ev_restate)
                    m_evs = [ev_restate] + m_evs

                for de in m_evs:
                    vis_active_marking = de.marking

            for w in unf_wedges:
                v_sm = unfolded_to_kept_visual.get(w.start_measure)
                v_em = unfolded_to_kept_visual.get(w.end_measure)
                if v_sm is None or v_em is None or v_sm > v_em:
                    continue
                if all(kept_u_by_v.get(vk + 1) == (kept_u_by_v.get(vk, -999) + 1) for vk in range(v_sm, v_em)):
                    wedge_events_out.append(
                        WedgeEvent(
                            start_measure=int(v_sm),
                            start_div=int(w.start_div),
                            end_measure=int(v_em),
                            end_div=int(w.end_div),
                            kind=w.kind,
                        )
                    )

    ottava_spans_out: List[OttavaSpan] = []
    if emit_ottava:
        rec_qnotes = _build_reconciled_qnotes_for_layout(
            records_by_msv,
            grace_by_msv,
            layout,
            blocked_boundary_divs=visual_blocked_boundaries,
        )
        ottava_spans_out = estimate_ottava_spans(
            rec_qnotes,
            eff_clef_segs_for_ottava,
            layout,
            blocked_boundary_divs=visual_blocked_boundaries,
        )

    _assign_measure_accidentals(
        records_by_msv,
        layout,
        key_by_measure,
        grace_by_msv=grace_by_msv,
        ottava_spans=ottava_spans_out,
    )

    arpeggio_text_events = _reconcile_arpeggios_for_osmd(records_by_msv)

    sv_order_by_m, sec_plan_by_msv, dir_events_by_msv = _schedule_measure_directions(
        first_m,
        last_m,
        layout,
        records_by_msv,
        grace_by_msv,
        pedal_events_by_measure,
        dyn_events_out,
        wedge_events_out,
        ottava_spans_out,
        arpeggio_text_events=arpeggio_text_events,
        avoid_forward_in_tuplets=avoid_forward_in_tuplets,
    )

    # Assign distinct MusicXML <arpeggiate number="1..6"> whenever 2+ independent roll groups share (measure, onset_div)
    arp_groups_at_onset: Dict[Tuple[int, int], set[Tuple[int, int]]] = defaultdict(set)
    for (mk, _st, _vo), recs in records_by_msv.items():
        for on_d, _dur_d, uniq_chord in recs:
            for seg in uniq_chord:
                if seg.arpeggiate_dir in ("up", "down") and not seg.tie_stop and seg.arpeggiate_group_id is not None:
                    arp_groups_at_onset[(mk, on_d)].add((int(seg.staff), int(seg.arpeggiate_group_id)))
    arp_number_by_group: Dict[Tuple[int, int, int], int] = {}
    for (mk, on_d), gpairs in arp_groups_at_onset.items():
        if len(gpairs) >= 2:
            for num_idx, (_st, gid) in enumerate(sorted(gpairs), start=1):
                if num_idx <= 6:
                    arp_number_by_group[(mk, on_d, gid)] = num_idx

    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = result.title or "Untitled Transcription"

    ident = ET.SubElement(root, "identification")
    if result.composer:
        cr = ET.SubElement(ident, "creator", type="composer")
        cr.text = result.composer
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "audio-to-midi symbolic scorer"

    part_list = ET.SubElement(root, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Piano"

    part = ET.SubElement(root, "part", id="P1")

    prev_ts: Optional[TimeSignature] = None
    prev_kf: Optional[int] = None
    prev_tempo_sig: Optional[Tuple[str, bool, int, str]] = None
    prev_clefs: Optional[Tuple[str, str]] = None
    for m in range(first_m, last_m + 1):
        m_len = layout.length(m)
        ts_m = layout.time_sigs[m]
        qpb_m = qpb_by_measure[m]
        kf_m, km_m = key_by_measure[m]
        c1_m, c2_m = clef_by_measure[m]
        raw_tempo_m = float(max(5.0, min(1200.0, tempo_by_measure[m])))
        bpm_int = int(round(raw_tempo_m))
        beat_unit, dotted = _metronome_beat_unit(ts_m, qpb_m)
        sound_tempo = _format_sound_tempo(raw_tempo_m, qpb_m)
        tempo_sig = (beat_unit, dotted, bpm_int, sound_tempo)

        beat_divs = layout.beat_divs_for(m)
        ts_len = max(1, int(round(ts_m.quarters_per_bar * DIVISIONS_PER_QUARTER)))
        m_attrs = {"number": str(m)}
        if m == 0 or m_len != ts_len:
            m_attrs["implicit"] = "yes"
        m_el = ET.SubElement(part, "measure", m_attrs)

        # Left barline MUST be emitted FIRST inside <measure> (before <attributes>, <direction>, <note>)
        if m in left_barlines:
            l_style, l_ending, l_repeat = left_barlines[m]
            _emit_barline(m_el, "left", bar_style=l_style, ending=l_ending, repeat_dir=l_repeat)

        if m == first_m:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(DIVISIONS_PER_QUARTER)
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = str(int(kf_m))
            ET.SubElement(key_el, "mode").text = km_m
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(ts_m.numerator)
            ET.SubElement(time_el, "beat-type").text = str(ts_m.denominator)
            ET.SubElement(attrs, "staves").text = "2"
            _append_clef_element(attrs, 1, c1_m)
            _append_clef_element(attrs, 2, c2_m)

            _emit_tempo_direction(
                m_el,
                beat_unit=beat_unit,
                dotted=dotted,
                bpm_int=bpm_int,
                sound_tempo=sound_tempo,
            )
        else:
            key_changed = prev_kf is not None and kf_m != prev_kf
            ts_changed = prev_ts is not None and (
                (ts_m.numerator, ts_m.denominator) != (prev_ts.numerator, prev_ts.denominator)
            )
            changed_clefs: List[Tuple[int, str]] = []
            reset_src = repeat_clef_reset_src.get(m)
            reset_clefs = clef_by_measure.get(reset_src) if reset_src is not None else None
            if (prev_clefs is not None and c1_m != prev_clefs[0]) or (
                reset_clefs is not None and c1_m != reset_clefs[0]
            ):
                changed_clefs.append((1, c1_m))
            if (prev_clefs is not None and c2_m != prev_clefs[1]) or (
                reset_clefs is not None and c2_m != reset_clefs[1]
            ):
                changed_clefs.append((2, c2_m))

            if key_changed or ts_changed or changed_clefs:
                attrs = ET.SubElement(m_el, "attributes")
                if key_changed:
                    key_el = ET.SubElement(attrs, "key")
                    ET.SubElement(key_el, "fifths").text = str(int(kf_m))
                    ET.SubElement(key_el, "mode").text = km_m
                if ts_changed:
                    time_el = ET.SubElement(attrs, "time")
                    ET.SubElement(time_el, "beats").text = str(ts_m.numerator)
                    ET.SubElement(time_el, "beat-type").text = str(ts_m.denominator)
                for staff_num, clef_name in changed_clefs:
                    _append_clef_element(attrs, staff_num, clef_name)

            if prev_tempo_sig is not None and tempo_sig != prev_tempo_sig:
                _emit_tempo_direction(
                    m_el,
                    beat_unit=beat_unit,
                    dotted=dotted,
                    bpm_int=bpm_int,
                    sound_tempo=sound_tempo,
                )

        prev_ts = ts_m
        prev_kf = kf_m
        prev_tempo_sig = tempo_sig
        prev_clefs = (c1_m, c2_m)

        sv_order = sv_order_by_m[m]

        for sv_idx, (staff, voice) in enumerate(sv_order):
            if sv_idx > 0:
                bk = ET.SubElement(m_el, "backup")
                ET.SubElement(bk, "duration").text = str(m_len)

            xml_voice = _xml_voice_number(staff, voice)
            chord_records = records_by_msv.get((m, staff, voice), [])
            grace_by_on = grace_by_msv.get((m, staff, voice), {})
            grace_onsets = sorted(grace_by_on.keys())
            g_ptr = 0

            # Sort direction events chronologically with canonical stop-before-start rank ordering
            if dir_events_by_msv.get((m, staff, voice)):
                d_events = sorted(
                    dir_events_by_msv[(m, staff, voice)],
                    key=lambda ev: (ev[0], ev[1]),
                )
            else:
                d_events = []
            d_ptr = 0

            # Compute multi-level beat beaming (beam 1..4 + hooks) and explicit tuplet brackets
            phase_off = layout.phase_offset_for(m)
            beams = _compute_beam_levels(chord_records, beat_divs, phase_offset=phase_off)
            is_secondary_voice = voice > 1
            is_pickup_m = (m == 0)

            if is_secondary_voice and avoid_forward_in_tuplets:
                sec_events, t_starts_ev, t_stops_ev, timed_ev_map = sec_plan_by_msv[(m, staff, voice)]

                cur = 0
                for ev_i, (ekind, eon, edur, ech, eridx) in enumerate(sec_events):
                    while g_ptr < len(grace_onsets) and grace_onsets[g_ptr] <= eon:
                        while d_ptr < len(d_events) and (
                            d_events[d_ptr][0] < cur or (d_events[d_ptr][0] == cur and d_events[d_ptr][1] < 7)
                        ):
                            _emit_direction_payload(
                                m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                            )
                            d_ptr += 1
                        _emit_grace_at_onset(m_el, grace_by_on[grace_onsets[g_ptr]], staff, xml_voice)
                        g_ptr += 1
                    while d_ptr < len(d_events) and d_events[d_ptr][0] <= eon:
                        _emit_direction_payload(
                            m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                        )
                        d_ptr += 1

                    if ekind == "forward":
                        d_ptr = _emit_forward_with_directions(
                            m_el, cur, cur + edur, staff, xml_voice, d_events, d_ptr
                        )
                    elif ekind == "hidden_rest":
                        ti = timed_ev_map[ev_i]
                        while d_ptr < len(d_events) and cur < d_events[d_ptr][0] < cur + edur:
                            ev_div, _rk, kind, pl, ev_st = d_events[d_ptr]
                            _emit_direction_payload(m_el, kind, pl, ev_st, offset_div=ev_div - cur)
                            d_ptr += 1
                        _append_note_element(
                            m_el,
                            is_rest=True,
                            dur_div=edur,
                            staff=staff,
                            xml_voice=xml_voice,
                            tuplet_start=t_starts_ev[ti],
                            tuplet_stop=t_stops_ev[ti],
                            print_object=False,
                        )
                    else:
                        assert ech is not None
                        ti = timed_ev_map[ev_i]
                        while d_ptr < len(d_events) and cur < d_events[d_ptr][0] < cur + edur:
                            ev_div, _rk, kind, pl, ev_st = d_events[d_ptr]
                            _emit_direction_payload(m_el, kind, pl, ev_st, offset_div=ev_div - cur)
                            d_ptr += 1
                        for c_idx, seg in enumerate(ech):
                            arp_num = (
                                arp_number_by_group.get((m, eon, seg.arpeggiate_group_id))
                                if seg.arpeggiate_group_id is not None
                                else None
                            )
                            _append_note_element(
                                m_el,
                                is_rest=False,
                                dur_div=edur,
                                staff=staff,
                                xml_voice=xml_voice,
                                step=seg.step,
                                alter=seg.alter,
                                octave=seg.octave,
                                is_chord=(c_idx > 0),
                                tie_start=seg.tie_start,
                                tie_stop=seg.tie_stop,
                                accidental=seg.accidental,
                                beam_states=beams[eridx] if c_idx == 0 else None,
                                tuplet_start=t_starts_ev[ti] if c_idx == 0 else False,
                                tuplet_stop=t_stops_ev[ti] if c_idx == 0 else False,
                                staccato=seg.staccato if c_idx == 0 else False,
                                arpeggiate_dir=seg.arpeggiate_dir,
                                arpeggiate_number=arp_num,
                            )
                    cur = eon + edur

                while g_ptr < len(grace_onsets):
                    while d_ptr < len(d_events) and (
                        d_events[d_ptr][0] < cur or (d_events[d_ptr][0] == cur and d_events[d_ptr][1] < 7)
                    ):
                        _emit_direction_payload(
                            m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                        )
                        d_ptr += 1
                    _emit_grace_at_onset(m_el, grace_by_on[grace_onsets[g_ptr]], staff, xml_voice)
                    g_ptr += 1
                    while d_ptr < len(d_events) and d_events[d_ptr][0] <= cur:
                        _emit_direction_payload(
                            m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                        )
                        d_ptr += 1
                while d_ptr < len(d_events):
                    _emit_direction_payload(
                        m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                    )
                    d_ptr += 1
                continue

            tuplet_starts, tuplet_stops = _compute_tuplet_brackets(chord_records, phase_offset=phase_off)
            cur = 0
            for idx_r, (on_d, dur_d, uniq_chord) in enumerate(chord_records):
                while g_ptr < len(grace_onsets) and grace_onsets[g_ptr] < on_d:
                    g_on = grace_onsets[g_ptr]
                    if g_on > cur:
                        d_ptr = _emit_rests_with_directions(
                            m_el,
                            cur,
                            g_on,
                            staff,
                            xml_voice,
                            beat_divs,
                            d_events,
                            d_ptr,
                            use_forward=is_secondary_voice,
                            ts_m=ts_m,
                            m_len=m_len,
                            is_pickup=is_pickup_m,
                            phase_offset=phase_off,
                        )
                        cur = g_on
                    while d_ptr < len(d_events) and (
                        d_events[d_ptr][0] < cur or (d_events[d_ptr][0] == cur and d_events[d_ptr][1] < 7)
                    ):
                        _emit_direction_payload(
                            m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                        )
                        d_ptr += 1
                    _emit_grace_at_onset(m_el, grace_by_on[g_on], staff, xml_voice)
                    g_ptr += 1
                    while d_ptr < len(d_events) and d_events[d_ptr][0] <= cur:
                        _emit_direction_payload(
                            m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                        )
                        d_ptr += 1

                if on_d > cur:
                    d_ptr = _emit_rests_with_directions(
                        m_el,
                        cur,
                        on_d,
                        staff,
                        xml_voice,
                        beat_divs,
                        d_events,
                        d_ptr,
                        use_forward=is_secondary_voice,
                        ts_m=ts_m,
                        m_len=m_len,
                        is_pickup=is_pickup_m,
                        phase_offset=phase_off,
                    )
                    cur = on_d
                while d_ptr < len(d_events) and d_events[d_ptr][0] <= cur:
                    _emit_direction_payload(
                        m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                    )
                    d_ptr += 1

                while g_ptr < len(grace_onsets) and grace_onsets[g_ptr] <= on_d:
                    _emit_grace_at_onset(m_el, grace_by_on[grace_onsets[g_ptr]], staff, xml_voice)
                    g_ptr += 1

                # Emit direction events falling strictly inside this sounding chord using positive <offset>
                while d_ptr < len(d_events) and cur < d_events[d_ptr][0] < cur + dur_d:
                    ev_div, _rk, kind, pl, ev_st = d_events[d_ptr]
                    _emit_direction_payload(m_el, kind, pl, ev_st, offset_div=ev_div - cur)
                    d_ptr += 1

                for c_idx, seg in enumerate(uniq_chord):
                    arp_num = (
                        arp_number_by_group.get((m, on_d, seg.arpeggiate_group_id))
                        if seg.arpeggiate_group_id is not None
                        else None
                    )
                    _append_note_element(
                        m_el,
                        is_rest=False,
                        dur_div=dur_d,
                        staff=staff,
                        xml_voice=xml_voice,
                        step=seg.step,
                        alter=seg.alter,
                        octave=seg.octave,
                        is_chord=(c_idx > 0),
                        tie_start=seg.tie_start,
                        tie_stop=seg.tie_stop,
                        accidental=seg.accidental,
                        beam_states=beams[idx_r] if c_idx == 0 else None,
                        tuplet_start=tuplet_starts[idx_r] if c_idx == 0 else False,
                        tuplet_stop=tuplet_stops[idx_r] if c_idx == 0 else False,
                        staccato=seg.staccato if c_idx == 0 else False,
                        arpeggiate_dir=seg.arpeggiate_dir,
                        arpeggiate_number=arp_num,
                    )
                cur += dur_d

            while g_ptr < len(grace_onsets):
                g_on = min(m_len, grace_onsets[g_ptr])
                if g_on > cur:
                    d_ptr = _emit_rests_with_directions(
                        m_el,
                        cur,
                        g_on,
                        staff,
                        xml_voice,
                        beat_divs,
                        d_events,
                        d_ptr,
                        use_forward=is_secondary_voice,
                        ts_m=ts_m,
                        m_len=m_len,
                        is_pickup=is_pickup_m,
                        phase_offset=phase_off,
                    )
                    cur = g_on
                while d_ptr < len(d_events) and (
                    d_events[d_ptr][0] < cur or (d_events[d_ptr][0] == cur and d_events[d_ptr][1] < 7)
                ):
                    _emit_direction_payload(
                        m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                    )
                    d_ptr += 1
                _emit_grace_at_onset(m_el, grace_by_on[grace_onsets[g_ptr]], staff, xml_voice)
                g_ptr += 1
                while d_ptr < len(d_events) and d_events[d_ptr][0] <= cur:
                    _emit_direction_payload(
                        m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                    )
                    d_ptr += 1

            if cur < m_len:
                d_ptr = _emit_rests_with_directions(
                    m_el,
                    cur,
                    m_len,
                    staff,
                    xml_voice,
                    beat_divs,
                    d_events,
                    d_ptr,
                    use_forward=is_secondary_voice,
                    ts_m=ts_m,
                    m_len=m_len,
                    is_pickup=is_pickup_m,
                    phase_offset=phase_off,
                )
                cur = m_len

            while d_ptr < len(d_events):
                _emit_direction_payload(
                    m_el, d_events[d_ptr][2], d_events[d_ptr][3], d_events[d_ptr][4]
                )
                d_ptr += 1

        # Right barline MUST be emitted LAST inside <measure>
        if m in right_barlines:
            r_style, r_ending, r_repeat = right_barlines[m]
            _emit_barline(m_el, "right", bar_style=r_style, ending=r_ending, repeat_dir=r_repeat)

    ET.indent(root, space="  ")
    return ET.ElementTree(root)


def export_musicxml(
    result: ScoreResult,
    output_path: Path,
    auto_clefs: bool = True,
    detect_repeats: bool = False,
    repeat_config: Optional[RepeatConfig] = None,
    tidy_micro_rests: bool = True,
    avoid_forward_in_tuplets: bool = True,
    *,
    emit_dynamics: bool = True,
    emit_ottava: bool = True,
    detect_arpeggios: bool = True,
    arpeggio_config: Optional[RolledChordConfig] = None,
    simplify: Optional[str] = None,
    simplify_config: Optional[SimplifyConfig] = None,
) -> Path:
    """Write a ScoreResult to a MusicXML file with proper XML declaration and DOCTYPE."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = build_musicxml_tree(
        result,
        auto_clefs=auto_clefs,
        detect_repeats=detect_repeats,
        repeat_config=repeat_config,
        tidy_micro_rests=tidy_micro_rests,
        avoid_forward_in_tuplets=avoid_forward_in_tuplets,
        emit_dynamics=emit_dynamics,
        emit_ottava=emit_ottava,
        detect_arpeggios=detect_arpeggios,
        arpeggio_config=arpeggio_config,
        simplify=simplify,
        simplify_config=simplify_config,
    )
    xml_body = ET.tostring(tree.getroot(), encoding="unicode")
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    output_path.write_text(header + xml_body + "\n", encoding="utf-8", newline="\n")
    return output_path


def validate_musicxml(path: Path) -> Dict[str, object]:
    """Validate an exported MusicXML file via XML structural invariants, partitura, and music21."""
    import music21
    import partitura as pt

    path = Path(path)
    tree = ET.parse(str(path))
    root = tree.getroot()

    tie_starts = len(root.findall(".//tie[@type='start']"))
    tie_stops = len(root.findall(".//tie[@type='stop']"))
    pedal_starts = len(root.findall(".//pedal[@type='start']"))
    pedal_stops = len(root.findall(".//pedal[@type='stop']"))
    wedge_starts = len(root.findall(".//wedge[@type='crescendo']")) + len(root.findall(".//wedge[@type='diminuendo']"))
    wedge_stops = len(root.findall(".//wedge[@type='stop']"))
    octave_shift_starts = len(root.findall(".//octave-shift[@type='up']")) + len(root.findall(".//octave-shift[@type='down']"))
    octave_shift_stops = len(root.findall(".//octave-shift[@type='stop']"))
    measures = root.findall(".//measure")
    max_attrs_per_measure = max((len(m.findall("attributes")) for m in measures), default=0)
    attributes_dtd_valid = _validate_attributes_dtd_order(root)
    notes_dtd_valid = _validate_notes_dtd_order(root)
    barlines_dtd_valid = _validate_barlines_dtd_order(root)
    directions_dtd_valid = _validate_directions_dtd_order(root)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_score = pt.load_score(str(path))
        pt_notes = pt.score.merge_parts(pt_score).note_array()
        m21_score = music21.converter.parse(str(path))
        m21_notes = list(m21_score.recurse().notes)

    valid = (
        (tie_starts == tie_stops)
        and (pedal_starts == pedal_stops)
        and (wedge_starts == wedge_stops)
        and (octave_shift_starts == octave_shift_stops)
        and (max_attrs_per_measure <= 1)
        and attributes_dtd_valid
        and notes_dtd_valid
        and barlines_dtd_valid
        and directions_dtd_valid
    )
    return {
        "path": str(path),
        "partitura_notes": int(len(pt_notes)),
        "music21_note_or_chord_objs": int(len(m21_notes)),
        "tie_starts": tie_starts,
        "tie_stops": tie_stops,
        "pedal_starts": pedal_starts,
        "pedal_stops": pedal_stops,
        "wedge_starts": wedge_starts,
        "wedge_stops": wedge_stops,
        "octave_shift_starts": octave_shift_starts,
        "octave_shift_stops": octave_shift_stops,
        "max_attributes_per_measure": int(max_attrs_per_measure),
        "attributes_dtd_valid": bool(attributes_dtd_valid),
        "notes_dtd_valid": bool(notes_dtd_valid),
        "barlines_dtd_valid": bool(barlines_dtd_valid),
        "directions_dtd_valid": bool(directions_dtd_valid),
        "valid": bool(valid),
    }

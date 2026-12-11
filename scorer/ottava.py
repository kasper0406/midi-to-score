"""Deterministic octave-bracket (`8va` / `8vb`) span estimator for MusicXML 3.1 piano scores."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .quantize import DIVISIONS_PER_QUARTER
from .types import QuantizedNote

__all__ = [
    "OttavaSpan",
    "estimate_ottava_spans",
]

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
_DEFAULT_STAFF_CLEF: Dict[int, str] = {1: "treble", 2: "bass"}
# Staff bottom/top line diatonic steps (C4 = 28):
# Treble (G2): E4(30)..F5(38); Bass (F4): G2(18)..A3(26)
_CLEF_LINE_BOUNDS: Dict[str, Tuple[int, int]] = {
    "treble": (30, 38),
    "bass": (18, 26),
}


@dataclass(frozen=True)
class OttavaSpan:
    """An 8va sopra (`down`) or 8vb bassa (`up`) bracket span on one staff."""

    staff: int
    start_measure: int
    start_div: int
    end_measure: int
    end_div: int
    shift_type: str  # "down" (8va sopra) | "up" (8vb bassa)
    size: int = 8


@dataclass(frozen=True)
class _StaffNote:
    on_d: int
    end_d: int
    pitch: int
    diatonic: int


@dataclass(frozen=True)
class _StaffGrace:
    on_d: int
    pitch: int
    diatonic: int


@dataclass(frozen=True)
class _IntervalCell:
    a: int
    b: int
    clef: str
    dur_beats: float
    is_silent: bool
    cost_norm: float
    cost_ott: float
    hard_cut_before: bool


def _resolve_diatonic(nt: QuantizedNote) -> int:
    p = int(nt.pitch)
    step = getattr(nt, "step", "C")
    alter = getattr(nt, "alter", 0)
    octave = getattr(nt, "octave", 4)
    if (
        isinstance(step, str)
        and step in _STEP_TO_PC
        and isinstance(alter, int)
        and not isinstance(alter, bool)
        and -2 <= alter <= 2
        and isinstance(octave, int)
        and not isinstance(octave, bool)
        and 12 * (octave + 1) + _STEP_TO_PC[step] + alter == p
    ):
        return int(octave) * 7 + _STEP_TO_DIATONIC[step]
    def_step, _ = _PC_TO_DEFAULT_SPELLING[p % 12]
    def_oct = (p // 12) - 1
    return def_oct * 7 + _STEP_TO_DIATONIC[def_step]


def _ledger_lines(diatonic: int, clef: str) -> int:
    bottom, top = _CLEF_LINE_BOUNDS[clef]
    if diatonic > top:
        return (diatonic - top) // 2
    if diatonic < bottom:
        return (bottom - diatonic) // 2
    return 0


def _clef_for_bar(
    bar_0based: int,
    default_clef: str,
    clef_segs: Optional[Sequence[Tuple[int, int, str]]],
) -> str:
    if not clef_segs:
        return default_clef
    for s_b, e_b, cname in clef_segs:
        if int(s_b) <= bar_0based < int(e_b):
            return str(cname)
    return str(clef_segs[-1][2])


def _end_div_to_measure_rel(layout: object, g_end: int) -> Tuple[int, int]:
    first_start = int(layout.starts[layout.first_measure])  # type: ignore[attr-defined]
    clamped = max(first_start + 1, min(int(layout.total_divs), int(g_end)))  # type: ignore[attr-defined]
    m_end, rel_m1 = layout.div_to_measure_rel(clamped - 1)  # type: ignore[attr-defined]
    return int(m_end), int(rel_m1) + 1


def _span_beats(a: int, b: int, layout: object) -> float:
    """Exact duration of `[a, b)` in metrical beats respecting metre changes."""
    if b <= a:
        return 0.0
    m_cur, _ = layout.div_to_measure_rel(a)  # type: ignore[attr-defined]
    last_m = int(layout.last_measure)  # type: ignore[attr-defined]
    pos = int(a)
    acc = 0.0
    while pos < b and m_cur <= last_m:
        m_end = int(layout.ends[m_cur])  # type: ignore[attr-defined]
        seg_e = min(int(b), m_end)
        if seg_e > pos:
            b_divs = max(1, int(layout.beat_divs_for(m_cur)))  # type: ignore[attr-defined]
            acc += float(seg_e - pos) / float(b_divs)
            pos = seg_e
        m_cur += 1
    return acc


@dataclass(frozen=True)
class _RegisterGroup:
    cls: int  # 0 = reads loco without ledger lines, 1 = high (the bracket helps), -1 = neither
    start: int
    end: int  # the next attack, or the group's last note-off when a rest of a beat or more follows
    sound: int  # the group's last note-off minus `start` (not clipped at the end of the stretch)
    offsets: Tuple[int, ...]


def _attack_register_class(
    pitches: Sequence[int],
    diats: Sequence[int],
    clef: str,
    treble_min_pitch: int,
    bass_max_pitch: int,
) -> int:
    """Register class of one attack (all notes of a staff starting at one division).

    `0` when every note sits inside the staff or in the space just above/below it loco (no ledger
    line); `1` when every note is within the bracket's pitch limit and the attack's ledger score
    (the cell score of the decoder) is strictly lower bracketed than loco; `-1` otherwise. The
    comparison is done exactly in integers, so an exact tie is `-1` (the bracket does not help).
    """
    if clef == "treble":
        ll_norm = [_ledger_lines(d, "treble") for d in diats]
        if max(ll_norm) == 0:
            return 0
        if min(pitches) < treble_min_pitch:
            return -1
        ll_ott = [_ledger_lines(d - 7, "treble") for d in diats]
    else:
        ll_norm = [_ledger_lines(d, "bass") for d in diats]
        if max(ll_norm) == 0:
            return 0
        if max(pitches) > bass_max_pitch:
            return -1
        ll_ott = [_ledger_lines(d + 7, "bass") for d in diats]
    # 0.70*max + 0.30*mean + 1.15 (bracketed) < 0.70*max + 0.30*mean (loco), exactly in integers (x 20k)
    k = len(diats)
    gain = 14 * k * (max(ll_norm) - max(ll_ott)) + 6 * (sum(ll_norm) - sum(ll_ott))
    return 1 if gain > 23 * k else -1


def _register_alternation_cuts(
    staff_notes: Sequence[_StaffNote],
    hard_cuts: Sequence[int],
    safe_points: Sequence[int],
    clef_by_m: Mapping[int, str],
    default_clef: str,
    measure_layout: object,
    total_start: int,
    total_divs: int,
    treble_min_pitch: int,
    bass_max_pitch: int,
) -> List[int]:
    """Boundaries of regularly alternating register groups, where a bracket must close and reopen.

    The staff's attacks (grace notes excluded) are grouped into maximal runs of one register class
    (see `_attack_register_class`), within the stretches between existing hard cuts; a rest of at
    least one beat also ends a group. A group ends at the next attack, or at its latest note-off
    when a rest of a beat or more follows or nothing follows in the stretch.

    An alternation window is two pairs of groups `(g0, g1), (g2, g3)`: g0 and g1 a loco and a high
    group (in either order); g2 a restatement of g0 and g3 of g1: the same class and attack
    offsets, sounding exactly as long (the actual last note-off, even past a stretch end), and
    starting as long after the previous group as in the first pair. What follows g3 is not
    compared, so the end of the score, a clef change or a hard cut cannot make or break a match; a
    g3 that runs on into following material of its register is a different group and is left to
    the decoder. Every slot lasts at least one beat in the metre where the group stands (g3's slot
    is g1's length, counted on in the last bar's beats past the end of the score). The starts of
    the four groups and g3's end become cuts when all five are safe breakpoints (crossing-free,
    or already hard cuts), so each high group is decided on its own (the ordinary switch cost and
    span guards apply) and a sustained passage after the alternation cannot carry a bracket back
    into it.
    """
    if not staff_notes:
        return []
    bounds = sorted({int(total_start), int(total_divs)} | {int(h) for h in hard_cuts if total_start < int(h) < total_divs})
    safe = set(int(t) for t in safe_points)
    by_on: Dict[int, List[_StaffNote]] = defaultdict(list)
    for n in staff_notes:
        by_on[n.on_d].append(n)
    attacks = sorted(by_on)

    def _rest_before(sound_end: int, nxt: int) -> bool:
        return sound_end < nxt and _span_beats(sound_end, nxt, measure_layout) >= 1.0 - 1e-9

    last_beat_divs = max(1, int(measure_layout.beat_divs_for(int(measure_layout.last_measure))))  # type: ignore[attr-defined]

    def _long(start: int, length: int) -> bool:
        """Whether `[start, start + length)` lasts at least one beat in the local metre (a slot that
        runs past the end of the score counts on in the last bar's beats)."""
        end = start + length
        beats = _span_beats(start, min(end, int(total_divs)), measure_layout)
        if end > total_divs:
            beats += float(end - int(total_divs)) / float(last_beat_divs)
        return beats >= 1.0 - 1e-9

    cuts = set()
    for s_idx in range(len(bounds) - 1):
        seg_a, seg_b = bounds[s_idx], bounds[s_idx + 1]
        seg_attacks = attacks[bisect_left(attacks, seg_a):bisect_left(attacks, seg_b)]
        if len(seg_attacks) < 4:
            continue
        classes: List[int] = []
        for t in seg_attacks:
            m_t, _ = measure_layout.div_to_measure_rel(t)  # type: ignore[attr-defined]
            clef_t = clef_by_m[int(m_t)]
            if clef_t not in ("treble", "bass"):
                clef_t = default_clef
            ns = by_on[t]
            classes.append(
                _attack_register_class(
                    [n.pitch for n in ns], [n.diatonic for n in ns], clef_t, treble_min_pitch, bass_max_pitch
                )
            )
        groups: List[_RegisterGroup] = []
        k = 0
        while k < len(seg_attacks):
            sound_end = max(n.end_d for n in by_on[seg_attacks[k]])
            j = k + 1
            while (
                j < len(seg_attacks)
                and classes[j] == classes[k]
                and not _rest_before(sound_end, seg_attacks[j])
            ):
                sound_end = max(sound_end, max(n.end_d for n in by_on[seg_attacks[j]]))
                j += 1
            g_start = seg_attacks[k]
            if j < len(seg_attacks) and not _rest_before(sound_end, seg_attacks[j]):
                g_end = seg_attacks[j]
            else:
                g_end = min(seg_b, sound_end)
            groups.append(
                _RegisterGroup(
                    cls=classes[k],
                    start=g_start,
                    end=g_end,
                    sound=sound_end - g_start,
                    offsets=tuple(t - g_start for t in seg_attacks[k:j]),
                )
            )
            k = j

        for i in range(len(groups) - 3):
            g0, g1, g2, g3 = groups[i], groups[i + 1], groups[i + 2], groups[i + 3]
            slot0, slot1 = g1.start - g0.start, g2.start - g1.start
            if (
                {g0.cls, g1.cls} == {0, 1}
                and (g2.cls, g2.offsets, g2.sound) == (g0.cls, g0.offsets, g0.sound)
                and (g3.cls, g3.offsets, g3.sound) == (g1.cls, g1.offsets, g1.sound)
                and g3.start - g2.start == slot0
                and _long(g0.start, slot0)
                and _long(g1.start, slot1)
                and _long(g2.start, slot0)
                and _long(g3.start, slot1)
            ):
                window_cuts = [g0.start, g1.start, g2.start, g3.start, g3.end]
                if all(c in safe for c in window_cuts):
                    cuts.update(window_cuts)
    return sorted(cuts)


def _decode_staff_ottava_runs(cells: Sequence[_IntervalCell], switch_cost: float) -> List[Tuple[int, int]]:
    """Run 2-state Viterbi DP (0=normal, 1=ottava) returning `(cell_start, cell_end_excl)` runs."""
    n = len(cells)
    if n == 0:
        return []
    half_sw = 0.5 * max(0.0, float(switch_cost))
    inf = 1e18

    dp0 = [0.0] * n
    dp1 = [0.0] * n
    back0 = [0] * n
    back1 = [0] * n

    dp0[0] = cells[0].cost_norm
    dp1[0] = (cells[0].cost_ott + half_sw) if cells[0].cost_ott < 1e11 else inf
    back0[0] = 0
    back1[0] = 0

    eps = 1e-11
    for i in range(1, n):
        c = cells[i]
        prev_c = cells[i - 1]
        clef_mismatch = c.clef != prev_c.clef
        if c.hard_cut_before or clef_mismatch:
            # Must close any open ottava cleanly before clef change or repeat boundary
            prev_best = min(dp0[i - 1], dp1[i - 1] + half_sw)
            prev_st = 0 if dp0[i - 1] <= dp1[i - 1] + half_sw + eps else 1
            dp0[i] = prev_best + c.cost_norm
            back0[i] = prev_st
            if c.cost_ott < 1e11:
                dp1[i] = prev_best + half_sw + c.cost_ott
                back1[i] = prev_st
            else:
                dp1[i] = inf
                back1[i] = 0
            continue

        # Stay in normal vs close from ottava (tie prefers staying normal)
        stay0 = dp0[i - 1] + c.cost_norm
        close0 = dp1[i - 1] + half_sw + c.cost_norm
        if close0 < stay0 - eps:
            dp0[i] = close0
            back0[i] = 1
        else:
            dp0[i] = stay0
            back0[i] = 0

        if c.cost_ott >= 1e11:
            dp1[i] = inf
            back1[i] = 0
        else:
            open1 = dp0[i - 1] + half_sw + c.cost_ott
            stay1 = dp1[i - 1] + c.cost_ott
            if stay1 <= open1 + eps:
                dp1[i] = stay1
                back1[i] = 1
            else:
                dp1[i] = open1
                back1[i] = 0

    # End of piece forces closing any open ottava
    end0 = dp0[n - 1]
    end1 = dp1[n - 1] + half_sw
    cur_st = 1 if end1 < end0 - eps else 0

    states = [0] * n
    for i in range(n - 1, -1, -1):
        states[i] = cur_st
        if i > 0:
            cur_st = back1[i] if cur_st == 1 else back0[i]

    runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if states[i] == 1:
            j = i + 1
            while j < n and states[j] == 1 and not cells[j].hard_cut_before and cells[j].clef == cells[i].clef:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def estimate_ottava_spans(
    qnotes: Sequence[QuantizedNote],
    clef_segments: Optional[Mapping[int, Sequence[Tuple[int, int, str]]]],
    measure_layout: object,
    *,
    blocked_boundary_divs: Optional[Sequence[int]] = None,
    min_notes: int = 4,
    min_beats: float = 1.5,
    treble_min_pitch: int = 72,
    treble_high_median: int = 86,
    treble_high_peak: int = 88,
    bass_max_pitch: int = 48,
    bass_low_median: int = 31,
    bass_low_trough: int = 31,
    switch_cost: float = 4.0,
) -> List[OttavaSpan]:
    """Estimate deterministic `8va` (`down` on treble) and `8vb` (`up` on bass) spans.

    Sounding note pitches are NEVER altered. Spans close cleanly before any clef change on
    that staff, before any `blocked_boundary_divs` (e.g., repeat/volta barline), and before
    the end of the piece. Where a staff alternates regularly between loco and high groups of at
    least one beat each (see `_register_alternation_cuts`), every group is decided on its own, so
    a sustained passage that follows cannot carry its bracket back over the loco groups, and
    identical statements in the same metre are written identically. The span guards still count
    beats where each span stands, so after a metre change a high group of the same length in
    divisions can fall below `min_beats` (e.g. four eighths are two beats in 4/4 but one in 2/2)
    and stay loco while its earlier statement is bracketed.
    """
    first_m = int(measure_layout.first_measure)  # type: ignore[attr-defined]
    last_m = int(measure_layout.last_measure)  # type: ignore[attr-defined]
    if not qnotes or last_m < first_m:
        return []

    total_start = int(measure_layout.starts[first_m])  # type: ignore[attr-defined]
    total_divs = int(measure_layout.total_divs)  # type: ignore[attr-defined]
    if total_divs <= total_start:
        return []

    blocked = {int(b) for b in (blocked_boundary_divs or ()) if total_start < int(b) < total_divs}

    non_grace_by_staff: Dict[int, List[_StaffNote]] = {1: [], 2: []}
    grace_by_staff: Dict[int, List[_StaffGrace]] = {1: [], 2: []}

    for nt in qnotes:
        staff = int(nt.staff)
        if staff not in (1, 2):
            continue
        diat = _resolve_diatonic(nt)
        pitch = int(nt.pitch)
        if getattr(nt, "is_grace", False):
            on_d = max(total_start, min(total_divs - 1, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER))))
            grace_by_staff[staff].append(_StaffGrace(on_d=on_d, pitch=pitch, diatonic=diat))
        else:
            on_d = max(total_start, min(total_divs - 1, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER))))
            dur_d = max(1, int(round(float(nt.duration_quarter) * DIVISIONS_PER_QUARTER)))
            end_d = min(total_divs, on_d + dur_d)
            if end_d <= on_d:
                end_d = min(total_divs, on_d + 1)
            non_grace_by_staff[staff].append(_StaffNote(on_d=on_d, end_d=end_d, pitch=pitch, diatonic=diat))

    out_spans: List[OttavaSpan] = []

    for staff in (1, 2):
        staff_notes = sorted(non_grace_by_staff[staff], key=lambda n: (n.on_d, n.end_d, n.pitch))
        staff_graces = sorted(grace_by_staff[staff], key=lambda g: (g.on_d, g.pitch))
        if len(staff_notes) < min_notes:
            continue

        raw_c_segs = clef_segments.get(staff) if clef_segments is not None else None
        def_clef = _DEFAULT_STAFF_CLEF[staff]
        clef_by_m: Dict[int, str] = {
            m: _clef_for_bar(max(0, m - 1), def_clef, raw_c_segs)
            for m in range(first_m, last_m + 1)
        }

        hard_cuts = set(blocked)
        for m in range(first_m + 1, last_m + 1):
            if clef_by_m[m] != clef_by_m[m - 1]:
                hard_cuts.add(int(measure_layout.starts[m]))  # type: ignore[attr-defined]

        cand_bps = {total_start, total_divs} | hard_cuts
        for m in range(first_m, last_m + 1):
            cand_bps.add(int(measure_layout.starts[m]))  # type: ignore[attr-defined]
            cand_bps.add(int(measure_layout.ends[m]))  # type: ignore[attr-defined]
        for n in staff_notes:
            cand_bps.add(n.on_d)
            cand_bps.add(n.end_d)
        for g in staff_graces:
            cand_bps.add(g.on_d)

        # Sweepline over sorted breakpoints in O(N log N) to filter crossing-free points
        # and build interval cells without quadratic scans on long pieces.
        safe_bps: List[int] = []
        crossing_at: Dict[int, List[_StaffNote]] = {}  # safe points that notes cross (forced cuts)
        n_idx_bp = 0
        active_bp: List[_StaffNote] = []
        for t in sorted(cand_bps):
            while n_idx_bp < len(staff_notes) and staff_notes[n_idx_bp].on_d < t:
                cand_n = staff_notes[n_idx_bp]
                if cand_n.end_d > t:
                    active_bp.append(cand_n)
                n_idx_bp += 1
            active_bp = [n for n in active_bp if n.end_d > t]
            if t <= total_start or t >= total_divs or t in hard_cuts or not active_bp:
                safe_bps.append(t)
                if active_bp:
                    crossing_at[t] = list(active_bp)

        if len(safe_bps) < 2:
            continue

        # Regular register alternation (e.g. three loco eighths, three high eighths, repeated): every
        # group boundary becomes a hard cut so identical figures get identical brackets.
        hard_cuts.update(
            _register_alternation_cuts(
                staff_notes,
                sorted(hard_cuts),
                safe_bps,
                clef_by_m,
                def_clef,
                measure_layout,
                total_start,
                total_divs,
                treble_min_pitch,
                bass_max_pitch,
            )
        )

        # Range lookups for the span guards and the bridge (both lists are sorted by onset), so a
        # staff with many brackets is not rescanned once per bracket.
        # Spans and bridge gaps start at safe points, where the only notes sounding across are those
        # recorded at forced cuts.
        note_ons = [n.on_d for n in staff_notes]
        grace_ons = [g.on_d for g in staff_graces]
        safe_set = set(safe_bps)
        sorted_cuts = sorted(hard_cuts)

        def _overlapping(a: int, b: int) -> List[_StaffNote]:
            """`[n for n in staff_notes if n.on_d < b and n.end_d > a]`, in the same order."""
            if a not in safe_set:
                return [n for n in staff_notes if n.on_d < b and n.end_d > a]
            lo, hi = bisect_left(note_ons, a), bisect_left(note_ons, b)
            return crossing_at.get(a, []) + [n for n in staff_notes[lo:hi] if n.end_d > a]

        def _cut_between(a: int, b: int) -> bool:
            """Whether a hard cut lies in `[a, b]`."""
            k = bisect_left(sorted_cuts, a)
            return k < len(sorted_cuts) and sorted_cuts[k] <= b

        cells: List[_IntervalCell] = []
        n_idx = 0
        g_idx = 0
        active: List[_StaffNote] = []
        for idx in range(len(safe_bps) - 1):
            a = safe_bps[idx]
            b = safe_bps[idx + 1]
            if b <= a:
                continue
            m_a, _ = measure_layout.div_to_measure_rel(a)  # type: ignore[attr-defined]
            clef_k = clef_by_m[int(m_a)]
            if clef_k not in ("treble", "bass"):
                clef_k = def_clef
            b_divs = max(1, int(measure_layout.beat_divs_for(int(m_a))))  # type: ignore[attr-defined]
            dur_beats = float(b - a) / float(b_divs)
            hard_cut_before = a in hard_cuts

            while n_idx < len(staff_notes) and staff_notes[n_idx].on_d < b:
                if staff_notes[n_idx].end_d > a:
                    active.append(staff_notes[n_idx])
                n_idx += 1
            active = [n for n in active if n.end_d > a]

            while g_idx < len(staff_graces) and staff_graces[g_idx].on_d < a:
                g_idx += 1
            g_in: List[_StaffGrace] = []
            gk = g_idx
            while gk < len(staff_graces) and staff_graces[gk].on_d < b:
                g_in.append(staff_graces[gk])
                gk += 1

            if not active:
                g_ok = True
                if g_in:
                    if clef_k == "treble":
                        g_ok = min(g.pitch for g in g_in) >= treble_min_pitch
                    else:
                        g_ok = max(g.pitch for g in g_in) <= bass_max_pitch
                cost_ott = (0.08 * dur_beats) if (g_ok and dur_beats <= 2.0) else 1e12
                cells.append(
                    _IntervalCell(
                        a=a,
                        b=b,
                        clef=clef_k,
                        dur_beats=dur_beats,
                        is_silent=True,
                        cost_norm=0.0,
                        cost_ott=cost_ott,
                        hard_cut_before=hard_cut_before,
                    )
                )
                continue

            all_pitches = [n.pitch for n in active] + [g.pitch for g in g_in]
            all_diats = [n.diatonic for n in active] + [g.diatonic for g in g_in]
            if clef_k == "treble":
                feasible = min(all_pitches) >= treble_min_pitch
                ll_norm = [_ledger_lines(d, "treble") for d in all_diats]
                ll_ott = [_ledger_lines(d - 7, "treble") for d in all_diats]
            else:
                feasible = max(all_pitches) <= bass_max_pitch
                ll_norm = [_ledger_lines(d, "bass") for d in all_diats]
                ll_ott = [_ledger_lines(d + 7, "bass") for d in all_diats]

            norm_sc = 0.70 * float(max(ll_norm)) + 0.30 * float(np.mean(ll_norm))
            ott_sc = 0.70 * float(max(ll_ott)) + 0.30 * float(np.mean(ll_ott)) + 1.15
            cells.append(
                _IntervalCell(
                    a=a,
                    b=b,
                    clef=clef_k,
                    dur_beats=dur_beats,
                    is_silent=False,
                    cost_norm=dur_beats * norm_sc,
                    cost_ott=(dur_beats * ott_sc) if feasible else 1e12,
                    hard_cut_before=hard_cut_before,
                )
            )

        runs = _decode_staff_ottava_runs(cells, switch_cost=switch_cost)
        staff_raw_spans: List[Tuple[int, int, str]] = []
        for rs, re in runs:
            # Trim leading/trailing silent cells and split at interior silent gaps > 1.5 beats
            sub_runs: List[Tuple[int, int]] = []
            cur_s: Optional[int] = None
            silent_acc = 0.0
            last_sound_idx = -1
            for k in range(rs, re):
                c = cells[k]
                if not c.is_silent:
                    if cur_s is None:
                        cur_s = k
                    elif silent_acc > 1.5:
                        sub_runs.append((cur_s, last_sound_idx + 1))
                        cur_s = k
                    silent_acc = 0.0
                    last_sound_idx = k
                else:
                    if cur_s is not None:
                        silent_acc += c.dur_beats
            if cur_s is not None and last_sound_idx >= cur_s:
                sub_runs.append((cur_s, last_sound_idx + 1))

            for cs, ce in sub_runs:
                a_span = cells[cs].a
                b_span = cells[ce - 1].b
                clef_span = cells[cs].clef
                span_beats = sum(cells[k].dur_beats for k in range(cs, ce))
                if span_beats + 1e-9 < min_beats:
                    continue

                span_notes = _overlapping(a_span, b_span)
                span_graces = staff_graces[bisect_left(grace_ons, a_span):bisect_left(grace_ons, b_span)]
                if len(span_notes) < min_notes:
                    continue

                all_p = [n.pitch for n in span_notes] + [g.pitch for g in span_graces]
                by_on: Dict[int, List[int]] = defaultdict(list)
                for n in span_notes:
                    by_on[n.on_d].append(n.pitch)

                if clef_span == "treble":
                    if min(all_p) < treble_min_pitch:
                        continue
                    onset_maxs = [max(ps) for ps in by_on.values()]
                    if float(np.median(onset_maxs)) < float(treble_high_median):
                        continue
                    if max(onset_maxs) < treble_high_peak and len(span_notes) < 8:
                        continue
                    shift_type = "down"
                else:
                    if max(all_p) > bass_max_pitch:
                        continue
                    onset_mins = [min(ps) for ps in by_on.values()]
                    if float(np.median(onset_mins)) > float(bass_low_median):
                        continue
                    if min(onset_mins) > bass_low_trough:
                        continue
                    shift_type = "up"

                staff_raw_spans.append((a_span, b_span, shift_type))

        # Bridge short <= 1-beat flicker gaps between consecutive same-staff ottava spans
        # when no clef change or blocked repeat/end boundary lies in [b1, a2] and every
        # intervening note remains legible under 8va (>= A4/69) or 8vb (<= D3/50).
        treble_bridge_min = max(69, int(treble_min_pitch) - 3)
        bass_bridge_max = min(50, int(bass_max_pitch) + 2)
        bridged_spans: List[Tuple[int, int, str]] = []
        for a_sp, b_sp, st_type in staff_raw_spans:
            if bridged_spans:
                pa, pb, pst = bridged_spans[-1]
                if (
                    pst == st_type
                    and a_sp >= pb
                    and not _cut_between(pb, a_sp)
                    and _span_beats(pb, a_sp, measure_layout) <= 1.0 + 1e-9
                ):
                    gap_pitches = [n.pitch for n in _overlapping(pb, a_sp)] + [
                        g.pitch for g in staff_graces[bisect_left(grace_ons, pb):bisect_left(grace_ons, a_sp)]
                    ]
                    if not gap_pitches or (
                        (st_type == "down" and min(gap_pitches) >= treble_bridge_min)
                        or (st_type == "up" and max(gap_pitches) <= bass_bridge_max)
                    ):
                        bridged_spans[-1] = (pa, b_sp, pst)
                        continue
            bridged_spans.append((a_sp, b_sp, st_type))

        for a_span, b_span, shift_type in bridged_spans:
            sm, s_rel = measure_layout.div_to_measure_rel(a_span)  # type: ignore[attr-defined]
            em, e_rel = _end_div_to_measure_rel(measure_layout, b_span)
            if (em, e_rel) <= (int(sm), int(s_rel)):
                continue
            out_spans.append(
                OttavaSpan(
                    staff=staff,
                    start_measure=int(sm),
                    start_div=int(s_rel),
                    end_measure=int(em),
                    end_div=int(e_rel),
                    shift_type=shift_type,
                    size=8,
                )
            )

    out_spans.sort(key=lambda sp: (sp.staff, sp.start_measure, sp.start_div, sp.end_measure, sp.end_div))
    return out_spans

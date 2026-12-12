"""Deterministic octave-bracket (`8va` / `8vb`) span estimator for MusicXML 3.1 piano scores."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .quantize import DIVISIONS_PER_QUARTER
from .types import QuantizedNote, ScoreResult

__all__ = [
    "DEFAULT_OTTAVA_BIAS_8VA",
    "DEFAULT_OTTAVA_BIAS_8VB",
    "DEFAULT_OTTAVA_COST_8VA",
    "DEFAULT_OTTAVA_COST_8VB",
    "DEFAULT_OTTAVA_NEURAL_WEIGHT",
    "DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA",
    "DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB",
    "OttavaSpan",
    "clone_note_ottava_probs",
    "estimate_ottava_spans",
    "resolve_note_ottava_probs",
]

DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA: float = 0.75
DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB: float = 1.25
DEFAULT_OTTAVA_NEURAL_WEIGHT: float = DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA
DEFAULT_OTTAVA_COST_8VA: float = 1.15
DEFAULT_OTTAVA_COST_8VB: float = 1.65
DEFAULT_OTTAVA_BIAS_8VA: float = 0.0
DEFAULT_OTTAVA_BIAS_8VB: float = 0.0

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


def clone_note_ottava_probs(
    raw_map: Optional[Mapping[str, object]],
    *,
    surviving_ids: Optional[Iterable[str]] = None,
) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Return a non-aliased `{note_id: (p_loco, p_8va, p_8vb)}` copy, optionally filtered to `surviving_ids`."""
    if not isinstance(raw_map, Mapping):
        return None
    keep_ids = {str(nid) for nid in surviving_ids} if surviving_ids is not None else None
    out: Dict[str, Tuple[float, float, float]] = {}
    for nid, probs in raw_map.items():
        nid_s = str(nid)
        if keep_ids is not None and nid_s not in keep_ids:
            continue
        if isinstance(probs, (str, bytes, Mapping)):
            continue
        try:
            if len(probs) < 3:  # type: ignore[arg-type]
                continue
            vals = (float(probs[0]), float(probs[1]), float(probs[2]))  # type: ignore[index]
        except (TypeError, ValueError, IndexError):
            continue
        if all(math.isfinite(x) for x in vals):
            out[nid_s] = vals
    return out


def resolve_note_ottava_probs(
    result: ScoreResult,
) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Resolve a non-aliased ottava probability map from `result.note_ottava_probs` or metadata fallback."""
    if isinstance(result.note_ottava_probs, Mapping) and result.note_ottava_probs:
        return clone_note_ottava_probs(result.note_ottava_probs)
    meta = result.metadata if isinstance(result.metadata, Mapping) else None
    if meta is not None:
        meta_ott = meta.get("note_ottava_probs")
        if isinstance(meta_ott, Mapping) and meta_ott:
            return clone_note_ottava_probs(meta_ott)
    return None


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
    llr_8va: float = 0.0
    llr_8vb: float = 0.0


@dataclass(frozen=True)
class _StaffGrace:
    on_d: int
    pitch: int
    diatonic: int
    llr_8va: float = 0.0
    llr_8vb: float = 0.0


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
    min_quarters: float = 1.5,
    treble_min_pitch: int = 72,
    treble_high_median: int = 86,
    treble_high_peak: int = 88,
    bass_max_pitch: int = 48,
    bass_low_median: int = 31,
    bass_low_trough: int = 31,
    switch_cost: float = 4.0,
    note_ottava_probs: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    neural_weight: Optional[float] = None,
    neural_weight_8va: Optional[float] = None,
    neural_weight_8vb: Optional[float] = None,
    cost_8va: float = DEFAULT_OTTAVA_COST_8VA,
    cost_8vb: float = DEFAULT_OTTAVA_COST_8VB,
    bias_8va: float = DEFAULT_OTTAVA_BIAS_8VA,
    bias_8vb: float = DEFAULT_OTTAVA_BIAS_8VB,
) -> List[OttavaSpan]:
    """Estimate deterministic `8va` (`down` on treble) and `8vb` (`up` on bass) spans.

    Sounding note pitches are NEVER altered. Spans close cleanly before any clef change on
    that staff, before any `blocked_boundary_divs` (e.g., repeat/volta barline), and before
    the end of the piece.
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
    eff_w_8va = (
        float(neural_weight_8va)
        if neural_weight_8va is not None
        else (float(neural_weight) if neural_weight is not None else float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA))
    )
    eff_w_8vb = (
        float(neural_weight_8vb)
        if neural_weight_8vb is not None
        else (float(neural_weight) if neural_weight is not None else float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB))
    )
    use_neural = bool(note_ottava_probs) and (eff_w_8va != 0.0 or eff_w_8vb != 0.0)

    def _note_llrs(nt_id: str) -> Tuple[float, float]:
        if not use_neural or note_ottava_probs is None:
            return 0.0, 0.0
        probs = note_ottava_probs.get(nt_id)
        if probs is None or len(probs) < 3:
            return 0.0, 0.0
        p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])
        p_sum = p0 + p1 + p2
        if not (p_sum > 0.0):
            return 0.0, 0.0
        q0 = max(1e-4, min(1.0, p0 / p_sum))
        q1 = max(1e-4, min(1.0, p1 / p_sum))
        q2 = max(1e-4, min(1.0, p2 / p_sum))
        log_q0 = math.log(q0)
        llr_a = max(-4.0, min(4.0, math.log(q1) - log_q0))
        llr_b = max(-4.0, min(4.0, math.log(q2) - log_q0))
        return llr_a, llr_b

    non_grace_by_staff: Dict[int, List[_StaffNote]] = {1: [], 2: []}
    grace_by_staff: Dict[int, List[_StaffGrace]] = {1: [], 2: []}

    for nt in qnotes:
        staff = int(nt.staff)
        if staff not in (1, 2):
            continue
        diat = _resolve_diatonic(nt)
        pitch = int(nt.pitch)
        llr_a, llr_b = _note_llrs(str(nt.note_id))
        if getattr(nt, "is_grace", False):
            on_d = max(total_start, min(total_divs - 1, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER))))
            grace_by_staff[staff].append(
                _StaffGrace(on_d=on_d, pitch=pitch, diatonic=diat, llr_8va=llr_a, llr_8vb=llr_b)
            )
        else:
            on_d = max(total_start, min(total_divs - 1, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER))))
            dur_d = max(1, int(round(float(nt.duration_quarter) * DIVISIONS_PER_QUARTER)))
            end_d = min(total_divs, on_d + dur_d)
            if end_d <= on_d:
                end_d = min(total_divs, on_d + 1)
            non_grace_by_staff[staff].append(
                _StaffNote(on_d=on_d, end_d=end_d, pitch=pitch, diatonic=diat, llr_8va=llr_a, llr_8vb=llr_b)
            )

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

        if len(safe_bps) < 2:
            continue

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
            dur_beats = _span_beats(a, b, measure_layout)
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
                w_dir = eff_w_8va if clef_k == "treble" else eff_w_8vb
                if use_neural and g_in and cost_ott < 1e11 and w_dir != 0.0:
                    g_llr = (
                        sum(g.llr_8va for g in g_in) if clef_k == "treble" else sum(g.llr_8vb for g in g_in)
                    ) / float(len(g_in))
                    cost_ott -= w_dir * dur_beats * g_llr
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

            dir_cost = float(cost_8va) if clef_k == "treble" else float(cost_8vb)
            dir_bias = float(bias_8va) if clef_k == "treble" else float(bias_8vb)
            w_dir = eff_w_8va if clef_k == "treble" else eff_w_8vb
            norm_sc = 0.70 * float(max(ll_norm)) + 0.30 * float(np.mean(ll_norm))
            ott_sc = 0.70 * float(max(ll_ott)) + 0.30 * float(np.mean(ll_ott)) + dir_cost - dir_bias
            if use_neural and feasible and w_dir != 0.0:
                n_cell = float(len(active) + len(g_in))
                if clef_k == "treble":
                    cell_llr = (sum(n.llr_8va for n in active) + sum(g.llr_8va for g in g_in)) / n_cell
                else:
                    cell_llr = (sum(n.llr_8vb for n in active) + sum(g.llr_8vb for g in g_in)) / n_cell
                ott_sc -= w_dir * cell_llr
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
                span_quarters = float(b_span - a_span) / float(DIVISIONS_PER_QUARTER)
                if span_quarters + 1e-9 < min_quarters:
                    continue

                span_notes = [n for n in staff_notes if n.on_d < b_span and n.end_d > a_span]
                span_graces = [g for g in staff_graces if a_span <= g.on_d < b_span]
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
                    and not any(pb <= hc <= a_sp for hc in hard_cuts)
                    and _span_beats(pb, a_sp, measure_layout) <= 1.0 + 1e-9
                ):
                    gap_pitches = [
                        n.pitch for n in staff_notes if n.on_d < a_sp and n.end_d > pb
                    ] + [
                        g.pitch for g in staff_graces if pb <= g.on_d < a_sp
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

"""Deterministic cluster-first rolled-chord (`<arpeggiate/>`) detection and anchor alignment.

Operates per staff on quantized scores without mutating the input `ScoreResult` or
`QuantizedNote` instances. Same-staff notes are first partitioned into overlap-connected
onset clusters (`<= max_step_sec` with hold or pedal overlap), and each atomic cluster is
evaluated once with a pure, order-independent predicate (bucket count, pairwise pitch
monotonicity, span/hold bounds, and uniform rhythmic-run rejection).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .quantize import DIVISIONS_PER_QUARTER
from .types import PedalLine, QuantizedNote

__all__ = [
    "RolledChordConfig",
    "RolledChordGroup",
    "RolledChordNoteAdjustment",
    "RolledChordResult",
    "detect_rolled_chords",
]

_SINGLE_SYM_DIVS: frozenset[int] = frozenset(
    {144, 96, 72, 48, 36, 24, 18, 16, 12, 9, 8, 6, 4, 3, 2, 1}
)


@dataclass(frozen=True)
class RolledChordConfig:
    """Thresholds controlling high-precision rolled-chord detection."""

    min_notes: int = 3
    min_step_sec: float = 0.012
    max_step_sec: float = 0.065
    max_span_sec: float = 0.160
    max_ibi_fraction: float = 0.35
    min_pitch_span: int = 7
    min_max_interval: int = 3
    max_bar_anticipation_sec: float = 0.080
    max_onset_quarter_spread: float = 0.50
    overlap_tol_sec: float = 0.010
    pedal_overlap_tol_sec: float = 0.005
    min_hold_past_last_sec: float = 0.075
    min_median_hold_past_last_sec: float = 0.050


@dataclass(frozen=True)
class RolledChordNoteAdjustment:
    """Non-destructive onset/duration anchor alignment for one note in a rolled chord."""

    note_index: int
    note_id: str
    staff: int
    direction: str  # "up" | "down"
    group_id: int
    anchor_onset_quarter: float
    anchor_duration_quarter: float
    anchor_onset_beat: float
    anchor_duration_beat: float
    anchor_measure: int
    anchor_beat_in_measure: float
    anchor_subdivision: int


@dataclass(frozen=True)
class RolledChordGroup:
    """Metadata describing one detected rolled chord."""

    group_id: int
    staff: int
    direction: str  # "up" | "down"
    note_indices: Tuple[int, ...]
    note_ids: Tuple[str, ...]
    anchor_onset_quarter: float
    anchor_measure: int
    anchor_beat_in_measure: float
    span_sec: float
    pitch_span: int


@dataclass(frozen=True)
class RolledChordResult:
    """Non-destructive result of `detect_rolled_chords`."""

    groups: Tuple[RolledChordGroup, ...]
    adjustments: Dict[int, RolledChordNoteAdjustment]
    arpeggiate_by_index: Dict[int, str]
    arpeggiate_by_note_id: Dict[str, str]
    adjusted_notes: Tuple[QuantizedNote, ...]
    arpeggiate_group_by_index: Dict[int, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.arpeggiate_group_by_index is None:
            object.__setattr__(
                self,
                "arpeggiate_group_by_index",
                {idx: adj.group_id for idx, adj in self.adjustments.items()},
            )


def _clean_float(val: float) -> float:
    v = float(val)
    return 0.0 if v == 0.0 else v


def _dt_ns(t_later: float, t_earlier: float) -> int:
    """Translation-invariant elapsed time in integer nanoseconds."""
    return int(round(round(float(t_later) - float(t_earlier), 9) * 1_000_000_000))


def _dt_sec(t_later: float, t_earlier: float) -> float:
    """Translation-invariant elapsed seconds rounded to nanosecond precision."""
    return round(float(t_later) - float(t_earlier), 9)


def _median_sorted(vals: Sequence[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _estimate_local_ibi_sec(
    t_sec: float,
    q_on: float,
    beats_tuple: Optional[Tuple[float, ...]],
    default_bpm: Optional[float],
    anchor_qs: Sequence[float],
    anchors: Sequence[Tuple[float, float, float]],
) -> float:
    if beats_tuple is not None and len(beats_tuple) >= 2:
        pos = bisect_right(beats_tuple, t_sec)
        if pos <= 0:
            ibi = beats_tuple[1] - beats_tuple[0]
        elif pos >= len(beats_tuple):
            ibi = beats_tuple[-1] - beats_tuple[-2]
        else:
            ibi = beats_tuple[pos] - beats_tuple[pos - 1]
        if math.isfinite(ibi) and ibi > 0.05:
            return float(ibi)
    if default_bpm is not None and math.isfinite(default_bpm) and default_bpm > 0.0:
        return float(60.0 / max(20.0, min(300.0, default_bpm)))

    if anchor_qs:
        lo_i = bisect_right(anchor_qs, q_on - 6.0)
        hi_i = bisect_right(anchor_qs, q_on + 6.0)
        slopes: List[float] = []
        for idx in range(lo_i, hi_i - 1):
            _q0, b0, s0 = anchors[idx]
            for jdx in range(idx + 1, min(hi_i, idx + 8)):
                _q1, b1, s1 = anchors[jdx]
                db = b1 - b0
                ds = s1 - s0
                if db >= 0.24 and ds > 0.03:
                    cand = ds / db
                    if 0.15 <= cand <= 2.5:
                        slopes.append(cand)
                    break
        if slopes:
            return _median_sorted(slopes)
    return 0.50


def _note_covered_by_pedal(
    note: QuantizedNote,
    last_note: QuantizedNote,
    pedal_lines: Optional[Sequence[PedalLine]],
) -> bool:
    if bool(getattr(note, "under_pedal", False)):
        return True
    if not pedal_lines:
        return False
    on_q = float(note.onset_quarter)
    last_q = float(last_note.onset_quarter)
    for pl in pedal_lines:
        if float(pl.onset_quarter) - 0.05 <= on_q and float(pl.offset_quarter) + 0.05 >= last_q:
            return True
    return False


def _measure_barline_sec(
    target_measure: int,
    anchor_note: QuantizedNote,
    local_ibi: float,
    beat_grid: Optional[object],
    measure_map: Optional[Sequence[Mapping[str, object]]],
) -> float:
    if measure_map:
        for row in measure_map:
            if int(row.get("measure", -999)) == target_measure and "start_sec" in row:
                return float(row["start_sec"])

    if beat_grid is not None:
        dbs = getattr(beat_grid, "downbeats_sec", None)
        if dbs is not None and 1 <= target_measure <= len(dbs):
            return float(dbs[target_measure - 1])
        beat_to_sec = getattr(beat_grid, "beat_to_sec", None)
        if callable(beat_to_sec):
            target_beat = float(anchor_note.onset_beat) - float(anchor_note.beat_in_measure)
            return float(beat_to_sec(target_beat))

    return float(anchor_note.onset_sec) - float(anchor_note.beat_in_measure) * float(local_ibi)


def _metric_rank(onset_quarter: float) -> int:
    tick = int(round(float(onset_quarter) * DIVISIONS_PER_QUARTER))
    if tick % 24 == 0:
        return 0
    if tick % 12 == 0:
        return 1
    if tick % 8 == 0:
        return 2
    if tick % 6 == 0:
        return 3
    if tick % 4 == 0:
        return 4
    if tick % 3 == 0:
        return 5
    return 6


def _select_anchor_note(
    run_notes: Sequence[QuantizedNote],
    crosses_bar: bool,
) -> QuantizedNote:
    max_m = max(int(n.measure) for n in run_notes)
    candidates = [n for n in run_notes if (int(n.measure) == max_m if crosses_bar else True)]

    tick_counts: Dict[int, int] = {}
    for n in candidates:
        tk = int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER))
        tick_counts[tk] = tick_counts.get(tk, 0) + 1

    def _score_key(pos_and_n: Tuple[int, QuantizedNote]) -> Tuple[int, int, int, int]:
        pos, n = pos_and_n
        tk = int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER))
        is_not_downbeat = 0 if abs(float(n.beat_in_measure)) < 1e-4 else 1
        return (is_not_downbeat, _metric_rank(n.onset_quarter), -tick_counts[tk], pos)

    _pos, anchor = min(enumerate(candidates), key=_score_key)
    return anchor


def _compute_aligned_duration_ticks(
    note: QuantizedNote,
    anchor: QuantizedNote,
) -> Tuple[int, int]:
    """Return `(new_onset_tick, new_dur_tick)` preserving clean note release alignment."""
    anchor_on_tick = max(0, int(round(float(anchor.onset_quarter) * DIVISIONS_PER_QUARTER)))
    orig_on_tick = max(0, int(round(float(note.onset_quarter) * DIVISIONS_PER_QUARTER)))
    orig_dur_tick = max(1, int(round(float(note.duration_quarter) * DIVISIONS_PER_QUARTER)))
    if orig_on_tick == anchor_on_tick:
        return anchor_on_tick, orig_dur_tick

    orig_end_tick = orig_on_tick + orig_dur_tick
    anchor_dur_tick = max(1, int(round(float(anchor.duration_quarter) * DIVISIONS_PER_QUARTER)))
    anchor_end_tick = anchor_on_tick + anchor_dur_tick

    if anchor_on_tick > orig_on_tick:
        rem = orig_end_tick - anchor_on_tick
        if rem >= 3 and (rem in _SINGLE_SYM_DIVS or rem == anchor_dur_tick):
            return anchor_on_tick, rem
        if rem < 3:
            return anchor_on_tick, anchor_dur_tick
        return anchor_on_tick, orig_dur_tick

    # anchor_on_tick < orig_on_tick
    ext = orig_end_tick - anchor_on_tick
    if ext in _SINGLE_SYM_DIVS and orig_end_tick == anchor_end_tick:
        return anchor_on_tick, ext
    return anchor_on_tick, orig_dur_tick


def _build_overlap_components(
    items: Sequence[Tuple[int, QuantizedNote]],
    *,
    max_step_ns: int,
    pedal_overlap_tol_ns: int,
    pedal_lines: Optional[Sequence[PedalLine]],
) -> List[List[Tuple[int, QuantizedNote]]]:
    """Partition sorted staff notes into maximal overlap-connected onset clusters.

    An edge connects `(a, b)` with `a < b` iff:
      1. `onset_ns(b) - onset_ns(a) <= max_step_ns`, AND
      2. `a` overlaps `b` in raw hold (`offset_ns(a) > onset_ns(b)` or simultaneous) OR
         `a` qualifies under pedal coverage within `pedal_overlap_tol_ns`.

    Checking all eligible earlier notes in the `max_step_ns` window guarantees component
    membership is invariant to tie-breaking order among simultaneous attacks.
    """
    m = len(items)
    if m == 0:
        return []
    parent = list(range(m))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for b in range(1, m):
        nb = items[b][1]
        a = b - 1
        while a >= 0:
            na = items[a][1]
            dt = _dt_ns(nb.onset_sec, na.onset_sec)
            if dt > max_step_ns:
                break
            dry_conn = (dt == 0) or (_dt_ns(na.offset_sec, nb.onset_sec) > 0)
            ped_conn = (
                _dt_ns(na.offset_sec, nb.onset_sec) >= -pedal_overlap_tol_ns
                and _note_covered_by_pedal(na, nb, pedal_lines)
            )
            if dry_conn or ped_conn:
                _union(a, b)
            a -= 1

    grouped: Dict[int, List[Tuple[int, QuantizedNote]]] = {}
    for pos in range(m):
        grouped.setdefault(_find(pos), []).append(items[pos])
    return [grouped[root] for root in sorted(grouped.keys())]


def _evaluate_atomic_component(
    comp: Sequence[Tuple[int, QuantizedNote]],
    *,
    cfg: RolledChordConfig,
    min_step_ns: int,
    max_step_ns: int,
    max_span_ns: int,
    overlap_tol_ns: int,
    pedal_overlap_tol_ns: int,
    local_ibi: float,
    pedal_lines: Optional[Sequence[PedalLine]],
) -> Optional[Tuple[int, float, int]]:
    """Pure, order-independent predicate evaluating one atomic cluster as a rolled chord.

    Returns `(direction (+1/-1), span_sec, pitch_span)` if valid, else `None`.
    """
    k = len(comp)
    if k < cfg.min_notes:
        return None

    notes = [it[1] for it in comp]
    pitches = [int(n.pitch) for n in notes]
    if len(set(pitches)) != k:
        return None

    # Consecutive gap & total span checks (integer nanosecond precision)
    for idx in range(k - 1):
        if _dt_ns(notes[idx + 1].onset_sec, notes[idx].onset_sec) > max_step_ns:
            return None

    t_first = float(notes[0].onset_sec)
    t_last = float(notes[-1].onset_sec)
    span_ns = _dt_ns(t_last, t_first)
    span_sec = float(span_ns) / 1_000_000_000.0
    if span_ns > max_span_ns or span_sec > cfg.max_ibi_fraction * local_ibi + 1e-9:
        return None

    # Pitch span and non-stepwise interval check
    sorted_p = sorted(pitches)
    pitch_span = sorted_p[-1] - sorted_p[0]
    if pitch_span < cfg.min_pitch_span:
        return None
    if max(sorted_p[idx + 1] - sorted_p[idx] for idx in range(k - 1)) < cfg.min_max_interval:
        return None

    # Gate 1: Onset bucket count (at least min_notes - 1 adjacent gaps >= min_step_ns)
    big_gaps = sum(
        1 for idx in range(k - 1) if _dt_ns(notes[idx + 1].onset_sec, notes[idx].onset_sec) >= min_step_ns
    )
    if big_gaps < cfg.min_notes - 1:
        return None

    # Gate 2: Pairwise monotonicity across ALL pairs separated by >= min_step_ns
    all_up = True
    all_down = True
    saw_sep_pair = False
    for a in range(k):
        for b in range(a + 1, k):
            if _dt_ns(notes[b].onset_sec, notes[a].onset_sec) >= min_step_ns:
                saw_sep_pair = True
                if pitches[b] <= pitches[a]:
                    all_up = False
                if pitches[b] >= pitches[a]:
                    all_down = False
                if not all_up and not all_down:
                    return None
    if not saw_sep_pair:
        return None
    direction = 1 if all_up else (-1 if all_down else 0)
    if direction == 0:
        return None

    # Reject evenly spaced metrical subdivision figures (e.g. 16th-note runs across >=3 distinct ticks,
    # even when a simultaneous companion shares one of those ticks like [0, 0, 6, 12]).
    on_ticks = [max(0, int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER))) for n in notes]
    uniq_ticks = sorted(set(on_ticks))
    if len(uniq_ticks) >= cfg.min_notes:
        tk_diffs = [uniq_ticks[idx + 1] - uniq_ticks[idx] for idx in range(len(uniq_ticks) - 1)]
        if tk_diffs and min(tk_diffs) >= 4 and (max(tk_diffs) - min(tk_diffs)) <= 1:
            return None

    # Raw hold & chord overlap check (pedal coverage only qualifies individual early releases).
    # Simultaneous attacks share the exact same next distinct onset so the gate is invariant to pitch order.
    last_n = notes[-1]
    rings_past_last = [_dt_sec(n.offset_sec, t_last) for n in notes]
    if max(rings_past_last) < cfg.min_hold_past_last_sec - 1e-9:
        return None
    if _median_sorted(rings_past_last) < cfg.min_median_hold_past_last_sec - 1e-9:
        return None

    for idx in range(k):
        nk = notes[idx]
        if _dt_ns(t_last, nk.onset_sec) == 0:
            continue
        next_distinct_on = t_last
        for j in range(idx + 1, k):
            if _dt_ns(notes[j].onset_sec, nk.onset_sec) > 0:
                next_distinct_on = float(notes[j].onset_sec)
                break
        off_k = float(nk.offset_sec)
        dry_ok = (_dt_ns(off_k, t_last) >= -overlap_tol_ns) and (_dt_ns(off_k, next_distinct_on) > 0)
        ped_ok = (
            _dt_ns(off_k, next_distinct_on) >= -pedal_overlap_tol_ns
            and _note_covered_by_pedal(nk, last_n, pedal_lines)
        )
        if not (dry_ok or ped_ok):
            return None

    # Quantized onset spread & measure coherence
    q_ons = [float(n.onset_quarter) for n in notes]
    if max(q_ons) - min(q_ons) > cfg.max_onset_quarter_spread + 1e-6:
        return None
    measures = [int(n.measure) for n in notes]
    if max(measures) - min(measures) > 1:
        return None

    return direction, span_sec, pitch_span


def detect_rolled_chords(
    qnotes: Sequence[QuantizedNote],
    *,
    beat_grid: Optional[object] = None,
    pedal_lines: Optional[Sequence[PedalLine]] = None,
    measure_map: Optional[Sequence[Mapping[str, object]]] = None,
    config: Optional[RolledChordConfig] = None,
) -> RolledChordResult:
    """Detect rolled chords (`<arpeggiate/>`) per staff without mutating `qnotes`.

    Returns a `RolledChordResult` containing detected groups, per-note anchor adjustments,
    index/note_id -> direction mappings, and non-mutated `QuantizedNote` copies with
    harmonized chord onset ticks.
    """
    cfg = config if config is not None else RolledChordConfig()
    if not qnotes:
        return RolledChordResult(
            groups=(),
            adjustments={},
            arpeggiate_by_index={},
            arpeggiate_by_note_id={},
            adjusted_notes=(),
        )

    min_step_ns = int(round(cfg.min_step_sec * 1_000_000_000))
    max_step_ns = int(round(cfg.max_step_sec * 1_000_000_000))
    max_span_ns = int(round(cfg.max_span_sec * 1_000_000_000))
    overlap_tol_ns = int(round(cfg.overlap_tol_sec * 1_000_000_000))
    pedal_overlap_tol_ns = int(round(cfg.pedal_overlap_tol_sec * 1_000_000_000))

    by_staff: Dict[int, List[Tuple[int, QuantizedNote]]] = {}
    for idx, qn in enumerate(qnotes):
        if getattr(qn, "is_grace", False):
            continue
        by_staff.setdefault(int(qn.staff), []).append((idx, qn))

    beats_tuple: Optional[Tuple[float, ...]] = None
    default_bpm: Optional[float] = None
    if beat_grid is not None:
        raw_beats = getattr(beat_grid, "beats_sec", None)
        if raw_beats is not None and len(raw_beats) >= 2:
            beats_tuple = tuple(float(x) for x in raw_beats)
        raw_bpm = getattr(beat_grid, "tempo_bpm_median", None)
        if raw_bpm is not None:
            default_bpm = float(raw_bpm)

    anchors: List[Tuple[float, float, float]] = []
    anchor_qs: List[float] = []
    if beats_tuple is None and default_bpm is None:
        all_ordered = sorted(
            (n for n in qnotes if not getattr(n, "is_grace", False)),
            key=lambda n: (float(n.onset_quarter), float(n.onset_sec), int(n.pitch)),
        )
        for n in all_ordered:
            oq = float(n.onset_quarter)
            anchors.append((oq, float(n.onset_beat), float(n.onset_sec)))
            anchor_qs.append(oq)

    staff_tick_pitches: Dict[Tuple[int, int], set[int]] = {}
    for qn in qnotes:
        if getattr(qn, "is_grace", False):
            continue
        tk = int(round(float(qn.onset_quarter) * DIVISIONS_PER_QUARTER))
        staff_tick_pitches.setdefault((int(qn.staff), tk), set()).add(int(qn.pitch))

    groups: List[RolledChordGroup] = []
    adjustments: Dict[int, RolledChordNoteAdjustment] = {}
    arpeggiate_by_index: Dict[int, str] = {}
    arpeggiate_by_note_id: Dict[str, str] = {}
    adjusted_list: List[QuantizedNote] = [replace(qn) for qn in qnotes]
    staff_anchor_ticks_used: set[Tuple[int, int]] = set()
    remaining_pickup_count = sum(1 for qn in qnotes if int(qn.measure) == 0)

    group_counter = 0
    for staff in sorted(by_staff.keys()):
        items = sorted(
            by_staff[staff],
            key=lambda it: (float(it[1].onset_sec), int(it[1].pitch), str(it[1].note_id), it[0]),
        )
        components = _build_overlap_components(
            items,
            max_step_ns=max_step_ns,
            pedal_overlap_tol_ns=pedal_overlap_tol_ns,
            pedal_lines=pedal_lines,
        )
        for comp in components:
            if len(comp) < cfg.min_notes:
                continue
            run_notes = [it[1] for it in comp]
            t_first = float(run_notes[0].onset_sec)
            local_ibi = _estimate_local_ibi_sec(
                t_first,
                float(run_notes[0].onset_quarter),
                beats_tuple,
                default_bpm,
                anchor_qs,
                anchors,
            )
            verdict = _evaluate_atomic_component(
                comp,
                cfg=cfg,
                min_step_ns=min_step_ns,
                max_step_ns=max_step_ns,
                max_span_ns=max_span_ns,
                overlap_tol_ns=overlap_tol_ns,
                pedal_overlap_tol_ns=pedal_overlap_tol_ns,
                local_ibi=local_ibi,
                pedal_lines=pedal_lines,
            )
            if verdict is None:
                continue
            direction, span_sec, pitch_span = verdict

            measures = [int(n.measure) for n in run_notes]
            min_m, max_m = min(measures), max(measures)
            crosses_bar = max_m > min_m
            moved_pickup = sum(1 for m in measures if m == 0) if (crosses_bar and min_m == 0) else 0
            if crosses_bar:
                if moved_pickup > 0 and moved_pickup >= remaining_pickup_count and remaining_pickup_count > 0:
                    continue
                anchor_cand = _select_anchor_note(run_notes, crosses_bar=True)
                bar_sec = _measure_barline_sec(max_m, anchor_cand, local_ibi, beat_grid, measure_map)
                early_notes = [n for n in run_notes if int(n.measure) == min_m]
                if any(_dt_sec(bar_sec, n.onset_sec) > cfg.max_bar_anticipation_sec + 1e-9 for n in early_notes):
                    continue
            else:
                anchor_cand = _select_anchor_note(run_notes, crosses_bar=False)

            anchor_tick = max(0, int(round(float(anchor_cand.onset_quarter) * DIVISIONS_PER_QUARTER)))
            if (staff, anchor_tick) in staff_anchor_ticks_used:
                continue

            run_orig_set = {
                (int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER)), int(n.pitch)) for n in run_notes
            }
            existing_at_anchor = staff_tick_pitches.get((staff, anchor_tick), set())
            if any(
                int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER)) != anchor_tick
                and int(n.pitch) in existing_at_anchor
                and (anchor_tick, int(n.pitch)) not in run_orig_set
                for n in run_notes
            ):
                continue

            staff_anchor_ticks_used.add((staff, anchor_tick))
            if moved_pickup > 0:
                remaining_pickup_count = max(0, remaining_pickup_count - moved_pickup)

            dir_str = "up" if direction > 0 else "down"
            group_counter += 1
            anchor_on_q = _clean_float(float(anchor_tick) / float(DIVISIONS_PER_QUARTER))
            anchor_on_b = _clean_float(float(anchor_cand.onset_beat))
            anchor_m = int(anchor_cand.measure)
            anchor_bib = _clean_float(float(anchor_cand.beat_in_measure))
            anchor_sub = int(anchor_cand.subdivision)

            for r_idx, r_note in comp:
                new_on_tick, new_dur_tick = _compute_aligned_duration_ticks(r_note, anchor_cand)
                new_dur_q = _clean_float(float(new_dur_tick) / float(DIVISIONS_PER_QUARTER))
                old_dur_q = max(1e-6, float(r_note.duration_quarter))
                new_dur_b = _clean_float(float(r_note.duration_beat) * (new_dur_q / old_dur_q))

                old_tk = int(round(float(r_note.onset_quarter) * DIVISIONS_PER_QUARTER))
                if old_tk != new_on_tick:
                    old_set = staff_tick_pitches.get((staff, old_tk))
                    if old_set is not None:
                        old_set.discard(int(r_note.pitch))
                    staff_tick_pitches.setdefault((staff, new_on_tick), set()).add(int(r_note.pitch))

                adj_item = RolledChordNoteAdjustment(
                    note_index=r_idx,
                    note_id=str(r_note.note_id),
                    staff=staff,
                    direction=dir_str,
                    group_id=group_counter,
                    anchor_onset_quarter=anchor_on_q,
                    anchor_duration_quarter=new_dur_q,
                    anchor_onset_beat=anchor_on_b,
                    anchor_duration_beat=new_dur_b,
                    anchor_measure=anchor_m,
                    anchor_beat_in_measure=anchor_bib,
                    anchor_subdivision=anchor_sub,
                )
                adjustments[r_idx] = adj_item
                arpeggiate_by_index[r_idx] = dir_str
                if r_note.note_id:
                    arpeggiate_by_note_id[str(r_note.note_id)] = dir_str

                adjusted_list[r_idx] = replace(
                    adjusted_list[r_idx],
                    onset_quarter=anchor_on_q,
                    duration_quarter=new_dur_q,
                    onset_beat=anchor_on_b,
                    duration_beat=new_dur_b,
                    measure=anchor_m,
                    beat_in_measure=anchor_bib,
                    subdivision=anchor_sub,
                )

            groups.append(
                RolledChordGroup(
                    group_id=group_counter,
                    staff=staff,
                    direction=dir_str,
                    note_indices=tuple(it[0] for it in comp),
                    note_ids=tuple(str(it[1].note_id) for it in comp),
                    anchor_onset_quarter=anchor_on_q,
                    anchor_measure=anchor_m,
                    anchor_beat_in_measure=anchor_bib,
                    span_sec=_clean_float(span_sec),
                    pitch_span=int(pitch_span),
                )
            )

    return RolledChordResult(
        groups=tuple(groups),
        adjustments=adjustments,
        arpeggiate_by_index=arpeggiate_by_index,
        arpeggiate_by_note_id=arpeggiate_by_note_id,
        adjusted_notes=tuple(adjusted_list),
    )

"""Deterministic rolled-chord (<arpeggiate/>) detection and anchor alignment.

Operates per staff on quantized scores without mutating the input `ScoreResult` or
`QuantizedNote` instances. High-precision musical gating ensures that ordinary scales,
Alberti bass, regular 16th-note arpeggio runs, and detached rapid passages are never
falsely collapsed into rolled chords.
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

    # Fallback: estimate local seconds-per-beat from surrounding notes via binary search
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
    n_total = len(qnotes)
    if n_total == 0:
        return RolledChordResult(
            groups=(),
            adjustments={},
            arpeggiate_by_index={},
            arpeggiate_by_note_id={},
            adjusted_notes=(),
        )

    # Index non-grace notes per staff sorted deterministically by (onset_sec, pitch, note_id, orig_idx)
    by_staff: Dict[int, List[Tuple[int, QuantizedNote]]] = {}
    for idx, qn in enumerate(qnotes):
        if getattr(qn, "is_grace", False):
            continue
        by_staff.setdefault(int(qn.staff), []).append((idx, qn))

    # Pre-convert beat timeline & fallback anchors once (O(N log B) instead of O(N * B))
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

    # Track occupied pitches at each quantized tick per staff so snapping never collides onto a duplicate pitch
    staff_tick_pitches: Dict[Tuple[int, int], set[int]] = {}
    for idx, qn in enumerate(qnotes):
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

    # Count remaining m==0 notes dynamically so multiple rolls never jointly empty a pickup bar
    remaining_pickup_count = sum(1 for qn in qnotes if int(qn.measure) == 0)

    group_counter = 0
    for staff in sorted(by_staff.keys()):
        items = sorted(
            by_staff[staff],
            key=lambda it: (float(it[1].onset_sec), int(it[1].pitch), str(it[1].note_id), it[0]),
        )
        m_items = len(items)
        i = 0
        while i <= m_items - cfg.min_notes:
            idx0, n0 = items[i]
            run: List[Tuple[int, QuantizedNote]] = [(idx0, n0)]
            direction = 0  # +1 ascending, -1 descending
            j = i + 1
            while j < m_items:
                prev_idx, prev_n = run[-1]
                cur_idx, cur_n = items[j]
                dt = _dt_sec(cur_n.onset_sec, prev_n.onset_sec)
                dp = int(cur_n.pitch) - int(prev_n.pitch)
                if not (cfg.min_step_sec - 1e-9 <= dt <= cfg.max_step_sec + 1e-9):
                    break
                if dp == 0:
                    break
                step_dir = 1 if dp > 0 else -1
                if direction == 0:
                    direction = step_dir
                elif step_dir != direction:
                    break
                # Require adjacent note overlap so detached runs stop before joining a real roll
                if _dt_sec(cur_n.onset_sec, prev_n.offset_sec) > cfg.pedal_overlap_tol_sec + 1e-9:
                    break
                run.append((cur_idx, cur_n))
                j += 1

            if len(run) < cfg.min_notes:
                i += 1
                continue

            run_notes = [it[1] for it in run]
            t_first = float(run_notes[0].onset_sec)
            t_last = float(run_notes[-1].onset_sec)
            span_sec = _dt_sec(t_last, t_first)
            local_ibi = _estimate_local_ibi_sec(
                t_first,
                float(run_notes[0].onset_quarter),
                beats_tuple,
                default_bpm,
                anchor_qs,
                anchors,
            )

            # If a continuous overlapping monotonic rapid run exceeds the roll span limits,
            # reject the entire run at once (never chop off a 3-note prefix of a fast run!).
            if span_sec > cfg.max_span_sec + 1e-9 or span_sec > cfg.max_ibi_fraction * local_ibi + 1e-9:
                i = j
                continue

            pitches = [int(n.pitch) for n in run_notes]
            pitch_span = max(pitches) - min(pitches)
            if pitch_span < cfg.min_pitch_span:
                i += 1
                continue

            max_adj_iv = max(abs(pitches[k + 1] - pitches[k]) for k in range(len(pitches) - 1))
            if max_adj_iv < cfg.min_max_interval:
                i += 1
                continue

            # Reject evenly spaced metrical subdivision figures (e.g. 16th-note C-E-G at 0, 0.25, 0.5 in fast 6/8)
            on_ticks = [max(0, int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER))) for n in run_notes]
            if len(set(on_ticks)) == len(on_ticks):
                tk_diffs = [on_ticks[k + 1] - on_ticks[k] for k in range(len(on_ticks) - 1)]
                if tk_diffs and min(tk_diffs) >= 4 and (max(tk_diffs) - min(tk_diffs)) <= 1:
                    i += 1
                    continue

            # Sounding overlap hold check: notes must ring together as a chord
            last_n = run_notes[-1]
            rings_past_last = [_dt_sec(n.offset_sec, t_last) for n in run_notes]
            if max(rings_past_last) < cfg.min_hold_past_last_sec - 1e-9:
                i += 1
                continue
            if _median_sorted(rings_past_last) < cfg.min_median_hold_past_last_sec - 1e-9:
                i += 1
                continue

            hold_ok = True
            for k in range(len(run_notes) - 1):
                nk = run_notes[k]
                next_on = float(run_notes[k + 1].onset_sec)
                off_k = float(nk.offset_sec)
                dry_ok = (_dt_sec(off_k, t_last) >= -cfg.overlap_tol_sec - 1e-9) and (
                    _dt_sec(off_k, next_on) > 0.0
                )
                ped_ok = (
                    _dt_sec(off_k, next_on) >= -cfg.pedal_overlap_tol_sec - 1e-9
                    and _note_covered_by_pedal(nk, last_n, pedal_lines)
                )
                if not (dry_ok or ped_ok):
                    hold_ok = False
                    break
            if not hold_ok:
                i += 1
                continue

            # Quantized onset spread & measure/barline coherence
            q_ons = [float(n.onset_quarter) for n in run_notes]
            if max(q_ons) - min(q_ons) > cfg.max_onset_quarter_spread + 1e-6:
                i += 1
                continue

            measures = [int(n.measure) for n in run_notes]
            min_m, max_m = min(measures), max(measures)
            if max_m - min_m > 1:
                i += 1
                continue

            crosses_bar = max_m > min_m
            moved_pickup = sum(1 for m in measures if m == 0) if (crosses_bar and min_m == 0) else 0
            if crosses_bar:
                if moved_pickup > 0 and moved_pickup >= remaining_pickup_count and remaining_pickup_count > 0:
                    i += 1
                    continue
                anchor_cand = _select_anchor_note(run_notes, crosses_bar=True)
                bar_sec = _measure_barline_sec(max_m, anchor_cand, local_ibi, beat_grid, measure_map)
                early_notes = [n for n in run_notes if int(n.measure) == min_m]
                if any(_dt_sec(bar_sec, n.onset_sec) > cfg.max_bar_anticipation_sec + 1e-9 for n in early_notes):
                    i += 1
                    continue
            else:
                anchor_cand = _select_anchor_note(run_notes, crosses_bar=False)

            anchor_tick = max(0, int(round(float(anchor_cand.onset_quarter) * DIVISIONS_PER_QUARTER)))
            # Prevent same-staff conflicting arpeggio groups at the exact same tick (OSMD 3.0.0 safety)
            if (staff, anchor_tick) in staff_anchor_ticks_used:
                i += 1
                continue

            # Avoid colliding a snapped pitch with an already-existing identical pitch at anchor_tick on this staff
            run_orig_set = {(int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER)), int(n.pitch)) for n in run_notes}
            existing_at_anchor = staff_tick_pitches.get((staff, anchor_tick), set())
            collision = False
            for n in run_notes:
                n_tk = int(round(float(n.onset_quarter) * DIVISIONS_PER_QUARTER))
                if n_tk != anchor_tick and int(n.pitch) in existing_at_anchor and (anchor_tick, int(n.pitch)) not in run_orig_set:
                    collision = True
                    break
            if collision:
                i += 1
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

            for r_idx, r_note in run:
                new_on_tick, new_dur_tick = _compute_aligned_duration_ticks(r_note, anchor_cand)
                new_dur_q = _clean_float(float(new_dur_tick) / float(DIVISIONS_PER_QUARTER))
                old_dur_q = max(1e-6, float(r_note.duration_quarter))
                new_dur_b = _clean_float(float(r_note.duration_beat) * (new_dur_q / old_dur_q))

                # Update pitch occupancy map for subsequent groups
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
                    note_indices=tuple(it[0] for it in run),
                    note_ids=tuple(str(it[1].note_id) for it in run),
                    anchor_onset_quarter=anchor_on_q,
                    anchor_measure=anchor_m,
                    anchor_beat_in_measure=anchor_bib,
                    span_sec=_clean_float(span_sec),
                    pitch_span=int(pitch_span),
                )
            )
            i = j

    return RolledChordResult(
        groups=tuple(groups),
        adjustments=adjustments,
        arpeggiate_by_index=arpeggiate_by_index,
        arpeggiate_by_note_id=arpeggiate_by_note_id,
        adjusted_notes=tuple(adjusted_list),
    )

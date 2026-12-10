"""Deterministic phrase-level dynamic markings and hairpin wedges for grand-staff piano scores."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .quantize import DIVISIONS_PER_QUARTER
from .types import QuantizedNote

__all__ = [
    "DYNAMIC_MARKINGS",
    "DynamicEvent",
    "WedgeEvent",
    "estimate_dynamics_and_wedges",
]

DYNAMIC_MARKINGS: Tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")
_VALID_MARKINGS: frozenset[str] = frozenset(DYNAMIC_MARKINGS)
_VALID_WEDGE_KINDS: frozenset[str] = frozenset({"crescendo", "diminuendo"})

# Absolute MIDI velocity boundaries separating pp | p | mp | mf | f | ff
_ABS_VEL_BOUNDS: np.ndarray = np.array([36.0, 50.0, 64.0, 78.0, 92.0], dtype=np.float64)


@dataclass(frozen=True)
class DynamicEvent:
    """A point dynamic marking placed on the grand staff."""

    measure: int
    onset_div: int
    staff: int
    marking: str


@dataclass(frozen=True)
class WedgeEvent:
    """A crescendo or diminuendo hairpin span with closed endpoints."""

    start_measure: int
    start_div: int
    end_measure: int
    end_div: int
    kind: str  # "crescendo" | "diminuendo"


@dataclass(frozen=True)
class _BeatSlot:
    measure: int
    rel_start: int
    rel_end: int
    g_start: int
    g_end: int
    vel: float
    mel_vel: float
    has_attack: bool
    first_attack_rel: int


@dataclass(frozen=True)
class _PreparedNote:
    on_d: int
    end_d: int
    pitch: int
    vel: float
    staff: int
    voice: int
    note_id: str


def _clean_float(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _linear_corr(xs: np.ndarray, ys: np.ndarray) -> float:
    """Deterministic Pearson correlation returning 0.0 on degenerate inputs."""
    if xs.size < 2 or ys.size < 2:
        return 0.0
    dx = xs - float(np.mean(xs))
    dy = ys - float(np.mean(ys))
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(dx * dy)) / denom


def _end_div_to_measure_rel(layout: object, g_end: int) -> Tuple[int, int]:
    """Map an exclusive global end division `[start, g_end)` into `(end_measure, end_div in 1..m_len]`."""
    first_start = int(layout.starts[layout.first_measure])  # type: ignore[attr-defined]
    clamped = max(first_start + 1, min(int(layout.total_divs), int(g_end)))  # type: ignore[attr-defined]
    m_end, rel_m1 = layout.div_to_measure_rel(clamped - 1)  # type: ignore[attr-defined]
    return int(m_end), int(rel_m1) + 1


def _build_onset_summaries(
    notes: Sequence[_PreparedNote],
) -> Tuple[List[Tuple[int, float, float, float, bool]], List[_PreparedNote]]:
    """Aggregate simultaneous notes into melody-weighted onset tuples."""
    by_onset: Dict[int, List[_PreparedNote]] = defaultdict(list)
    for nt in notes:
        by_onset[nt.on_d].append(nt)

    # Sort onsets chronologically
    onset_summaries: List[Tuple[int, float, float, float, bool]] = []
    rh_notes_all: List[_PreparedNote] = []
    for on_d in sorted(by_onset.keys()):
        grp = by_onset[on_d]
        rh = [n for n in grp if n.staff == 1]
        lh = [n for n in grp if n.staff == 2]
        if rh:
            rh_notes_all.extend(rh)
        max_p_all = max(n.pitch for n in grp)
        min_p_all = min(n.pitch for n in grp)
        max_p_rh = max(n.pitch for n in rh) if rh else None

        w_sum = 0.0
        wv_sum = 0.0
        for n in grp:
            if n.staff == 1 and n.voice == 1:
                w = 2.0
            elif n.staff == 1:
                w = 1.1
            elif n.staff == 2 and n.voice == 1:
                w = 1.0 if rh else 1.8
            else:
                w = 0.65

            if n.pitch == max_p_all:
                w *= 2.0
            elif max_p_rh is not None and n.staff == 1 and n.pitch == max_p_rh:
                w *= 1.5
            elif n.pitch == min_p_all:
                w *= 1.1
            else:
                w *= 0.55

            w_sum += w
            wv_sum += w * n.vel

        weighted_vel = wv_sum / max(w_sum, 1e-9)
        if rh:
            rh_top_vel = float(np.mean([n.vel for n in rh if n.pitch == max_p_rh]))
            if lh:
                max_p_lh = max(n.pitch for n in lh)
                lh_top_vel = float(np.mean([n.vel for n in lh if n.pitch == max_p_lh]))
                mel_vel = max(rh_top_vel, 0.90 * lh_top_vel)
            else:
                mel_vel = rh_top_vel
            has_rh = True
        else:
            mel_vel = float(np.mean([n.vel for n in lh if n.pitch == max_p_all]))
            has_rh = False

        blend_vel = _clean_float(0.68 * mel_vel + 0.32 * weighted_vel)
        onset_summaries.append((on_d, blend_vel, mel_vel, weighted_vel, has_rh))

    return onset_summaries, rh_notes_all


def _extract_beat_and_bar_loudness(
    notes: Sequence[_PreparedNote],
    layout: object,
) -> Tuple[
    List[_BeatSlot],
    Dict[int, float],
    Dict[int, bool],
    Dict[int, int],
    List[Tuple[int, float, float, float, bool]],
]:
    """Compute melody-weighted beat-level, bar-level, and onset-level loudness curves."""
    onset_summaries, rh_notes = _build_onset_summaries(notes)

    on_by_time: Dict[int, Tuple[int, float, float, float, bool]] = {
        rec[0]: rec for rec in onset_summaries
    }
    sorted_onsets = [rec[0] for rec in onset_summaries]

    # Index RH notes sorted by onset for sustained-melody carryover across accompaniment beats
    rh_notes_sorted = sorted(rh_notes, key=lambda n: (n.on_d, -n.pitch, n.voice, n.note_id))

    first_m = int(layout.first_measure)  # type: ignore[attr-defined]
    last_m = int(layout.last_measure)  # type: ignore[attr-defined]

    beats: List[_BeatSlot] = []
    bar_vel: Dict[int, float] = {}
    bar_has_attack: Dict[int, bool] = {}
    bar_first_attack_rel: Dict[int, int] = {}

    rh_idx_start = 0
    active_rh: List[_PreparedNote] = []

    for m in range(first_m, last_m + 1):
        m_start = int(layout.starts[m])  # type: ignore[attr-defined]
        m_end = int(layout.ends[m])  # type: ignore[attr-defined]
        m_len = m_end - m_start
        b_divs = max(1, int(layout.beat_divs_for(m)))  # type: ignore[attr-defined]
        if m_len <= 0:
            bar_vel[m] = 0.0
            bar_has_attack[m] = False
            bar_first_attack_rel[m] = 0
            continue

        # Partition measure into clean metrical beat spans
        span_bounds: List[Tuple[int, int]] = []
        pos = m_start
        while pos < m_end:
            nxt = min(m_end, pos + b_divs)
            if m_end - nxt < (b_divs // 2) and nxt < m_end:
                nxt = m_end
            span_bounds.append((pos, nxt))
            pos = nxt

        m_beat_vels_rh: List[float] = []
        m_beat_vels_all: List[float] = []
        m_mel_onsets: List[float] = []
        m_first_rel: Optional[int] = None

        for b_start, b_end in span_bounds:
            while rh_idx_start < len(rh_notes_sorted) and rh_notes_sorted[rh_idx_start].on_d < b_start:
                cand_rh = rh_notes_sorted[rh_idx_start]
                if cand_rh.end_d > b_start:
                    active_rh.append(cand_rh)
                rh_idx_start += 1
            active_rh = [n for n in active_rh if n.end_d > b_start]

            i0 = bisect.bisect_left(sorted_onsets, b_start)
            i1 = bisect.bisect_left(sorted_onsets, b_end)
            beat_onsets = [on_by_time[sorted_onsets[k]] for k in range(i0, i1)]

            if not beat_onsets:
                beats.append(
                    _BeatSlot(
                        measure=m,
                        rel_start=b_start - m_start,
                        rel_end=b_end - m_start,
                        g_start=b_start,
                        g_end=b_end,
                        vel=0.0,
                        mel_vel=0.0,
                        has_attack=False,
                        first_attack_rel=b_start - m_start,
                    )
                )
                continue

            if m_first_rel is None:
                m_first_rel = beat_onsets[0][0] - m_start

            rh_ons = [rec for rec in beat_onsets if rec[4]]
            for rec in beat_onsets:
                if rec[4]:
                    m_mel_onsets.append(rec[2])

            if rh_ons:
                rh_mean = float(np.mean([rec[1] for rec in rh_ons]))
                rh_mel_mean = _clean_float(float(np.mean([rec[2] for rec in rh_ons])))
                all_mean = float(np.mean([rec[1] for rec in beat_onsets]))
                b_vel = _clean_float(0.72 * rh_mean + 0.28 * all_mean)
                b_mel_vel = rh_mel_mean
                m_beat_vels_rh.append(b_vel)
            else:
                all_mean = float(np.mean([rec[1] for rec in beat_onsets]))
                # Carry over sustained RH melody velocity if held across this accompaniment beat
                b_mid = (b_start + b_end) // 2
                held_rh = [n for n in active_rh if n.end_d > b_mid]
                if held_rh:
                    top_held = max(held_rh, key=lambda n: (n.pitch, n.vel))
                    b_vel = _clean_float(0.55 * top_held.vel + 0.45 * all_mean)
                    b_mel_vel = _clean_float(top_held.vel)
                else:
                    b_vel = _clean_float(all_mean)
                    b_mel_vel = b_vel
            m_beat_vels_all.append(b_vel)

            beats.append(
                _BeatSlot(
                    measure=m,
                    rel_start=b_start - m_start,
                    rel_end=b_end - m_start,
                    g_start=b_start,
                    g_end=b_end,
                    vel=b_vel,
                    mel_vel=b_mel_vel,
                    has_attack=True,
                    first_attack_rel=beat_onsets[0][0] - m_start,
                )
            )

        if not m_beat_vels_all:
            bar_vel[m] = 0.0
            bar_has_attack[m] = False
            bar_first_attack_rel[m] = 0
        else:
            bar_has_attack[m] = True
            bar_first_attack_rel[m] = 0 if m_first_rel is None else int(m_first_rel)
            mean_all_b = float(np.mean(m_beat_vels_all))
            if m_mel_onsets and m_beat_vels_rh:
                mean_rh_mel = float(np.mean(m_mel_onsets))
                mean_rh_b = float(np.mean(m_beat_vels_rh))
                bar_vel[m] = _clean_float(0.55 * mean_rh_mel + 0.30 * mean_rh_b + 0.15 * mean_all_b)
            else:
                bar_vel[m] = _clean_float(mean_all_b)

    return beats, bar_vel, bar_has_attack, bar_first_attack_rel, onset_summaries


def _calibrate_dynamic_thresholds(
    sounding_vels: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Blend piece-relative quantiles with absolute MIDI velocity anchors."""
    if len(sounding_vels) < 4:
        bounds = _ABS_VEL_BOUNDS.copy()
    else:
        arr = np.asarray(sounding_vels, dtype=np.float64)
        qs = np.percentile(arr, [10.0, 28.0, 50.0, 72.0, 90.0])
        spread = float(qs[4] - qs[0])
        w_rel = 0.35 * min(1.0, max(0.0, (spread - 6.0) / 16.0))
        shift = np.clip(w_rel * (qs - _ABS_VEL_BOUNDS), -5.0, 5.0)
        bounds = _ABS_VEL_BOUNDS + shift

    # Enforce strict monotonic spacing >= 5.0
    for idx in range(1, len(bounds)):
        if bounds[idx] < bounds[idx - 1] + 5.0:
            bounds[idx] = bounds[idx - 1] + 5.0

    centers = np.array(
        [
            bounds[0] - 0.5 * (bounds[1] - bounds[0]),
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[1] + bounds[2]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[3] + bounds[4]),
            bounds[4] + 0.5 * (bounds[4] - bounds[3]),
        ],
        dtype=np.float64,
    )
    sigma = max(10.0, float(np.mean(np.diff(bounds))))
    return bounds, centers, sigma


def _viterbi_dynamic_levels(
    sounding_measures: Sequence[int],
    bar_vel: Dict[int, float],
    layout: object,
    centers: np.ndarray,
    sigma: float,
    *,
    min_dwell_bars: int,
    switch_cost: float,
    subito_cost: float,
) -> List[int]:
    """Decode dwell-constrained dynamic level indices (0..5) over sounding bars."""
    n_s = len(sounding_measures)
    if n_s == 0:
        return []
    n_lvl = len(DYNAMIC_MARKINGS)
    dwell_cap = max(1, int(min_dwell_bars))

    # Nominal bar length for duration-weighting short pickup bar 0
    nom_len_1 = int(layout.length(1)) if 1 in layout.starts else int(layout.length(sounding_measures[0]))  # type: ignore[attr-defined]
    nom_len_1 = max(1, nom_len_1)

    sat_cap = min(2.1, 0.80 * min(float(switch_cost), float(subito_cost)))

    def _emit_cost(vel: float, lvl: int, weight: float) -> float:
        center = float(centers[lvl])
        if lvl == 0 and vel <= center:
            return 0.0
        if lvl == n_lvl - 1 and vel >= center:
            return 0.0
        abs_z = abs(vel - center) / sigma
        # Keep any single-bar outlier cost strictly below switch_cost (preventing 1-bar spikes at
        # interior, penultimate, or final bars) with a tiny monotonic tie-break for 127/1 extremes.
        return weight * (min(abs_z * abs_z, sat_cap) + 0.015 * min(abs_z, 12.0))

    dp = np.full((n_s, n_lvl, dwell_cap), 1e18, dtype=np.float64)
    back_d = np.full((n_s, n_lvl, dwell_cap), -1, dtype=np.int32)
    back_k = np.full((n_s, n_lvl, dwell_cap), -1, dtype=np.int32)

    m0 = sounding_measures[0]
    w0 = min(1.0, float(layout.length(m0)) / float(nom_len_1)) if m0 == 0 else 1.0  # type: ignore[attr-defined]
    v0 = bar_vel[m0]
    for d in range(n_lvl):
        dp[0, d, 0] = _emit_cost(v0, d, w0)

    eps = 1e-11
    for t in range(1, n_s):
        mt = sounding_measures[t]
        wt = min(1.0, float(layout.length(mt)) / float(nom_len_1)) if mt == 0 else 1.0  # type: ignore[attr-defined]
        vt = bar_vel[mt]
        em = [_emit_cost(vt, d, wt) for d in range(n_lvl)]

        for nd in range(n_lvl):
            # 1) Stay in same level pd == nd
            for pk in range(dwell_cap):
                nk = min(dwell_cap - 1, pk + 1)
                cand = dp[t - 1, nd, pk] + em[nd]
                if cand < dp[t, nd, nk] - eps:
                    dp[t, nd, nk] = cand
                    back_d[t, nd, nk] = nd
                    back_k[t, nd, nk] = pk

            # 2) Transition from pd != nd
            for pd in range(n_lvl):
                if pd == nd or em[nd] >= em[pd] - eps:
                    continue
                diff = abs(nd - pd)
                trans_pen = (
                    switch_cost
                    if diff == 1
                    else (subito_cost + 0.40 * float(diff - 2))
                )
                # Leave early (dwell=1) ONLY from opening bar (t==1) on a >=2-level subito jump;
                # otherwise enforce min_dwell_bars >= 2 before leaving any dynamic state.
                if t == 1 and diff >= 2:
                    min_pk = 0
                    trans_pen *= 0.42
                else:
                    min_pk = dwell_cap - 1
                for pk in range(min_pk, dwell_cap):
                    cand = dp[t - 1, pd, pk] + trans_pen + em[nd]
                    if cand < dp[t, nd, 0] - eps:
                        dp[t, nd, 0] = cand
                        back_d[t, nd, 0] = pd
                        back_k[t, nd, 0] = pk

    best_val = 1e18
    best_d = 0
    best_k = 0
    # Require the final dynamic state to have dwelled >= min_dwell_bars whenever n_s >= dwell_cap
    # so a single anomalous final bar never triggers a 1-bar marking at the end.
    min_final_k = (dwell_cap - 1) if n_s >= dwell_cap else 0
    for d in range(n_lvl):
        for k in range(min_final_k, dwell_cap):
            if dp[n_s - 1, d, k] < best_val - eps:
                best_val = dp[n_s - 1, d, k]
                best_d = d
                best_k = k

    levels = [0] * n_s
    cur_d, cur_k = best_d, best_k
    for t in range(n_s - 1, -1, -1):
        levels[t] = cur_d
        if t > 0:
            cur_d, cur_k = int(back_d[t, cur_d, cur_k]), int(back_k[t, cur_d, cur_k])
    return levels


def _crosses_any_boundary(start_g: int, end_g: int, boundaries: Sequence[int]) -> bool:
    for b in boundaries:
        if start_g < b < end_g:
            return True
    return False


def _build_two_staff_silence_intervals(
    prep_notes: Sequence[_PreparedNote],
    total_start: int,
    total_divs: int,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Return sorted disjoint `[sa, sb)` intervals with zero sounding notes in either staff."""
    merged: List[Tuple[int, int]] = []
    for nt in prep_notes:
        a = max(total_start, nt.on_d)
        b = min(total_divs, nt.end_d)
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    silences: List[Tuple[int, int]] = []
    pos = total_start
    for a, b in merged:
        if a > pos:
            silences.append((pos, a))
        if b > pos:
            pos = b
    if pos < total_divs:
        silences.append((pos, total_divs))
    return silences, [s[0] for s in silences]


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


def _first_full_beat_silence_in(
    g_s: int,
    g_e: int,
    silence_intervals: Sequence[Tuple[int, int]],
    silence_starts: Sequence[int],
    layout: object,
) -> Optional[Tuple[int, int]]:
    """Return first `(oa, ob)` inside `[g_s, g_e)` with >= 1.0 full beat of two-staff silence."""
    if not silence_intervals or g_e <= g_s:
        return None
    idx = max(0, bisect.bisect_right(silence_starts, g_s) - 1)
    n_s = len(silence_intervals)
    while idx < n_s:
        sa, sb = silence_intervals[idx]
        if sa >= g_e:
            break
        if sb > g_s:
            oa = max(g_s, sa)
            ob = min(g_e, sb)
            if _span_beats(oa, ob, layout) >= 1.0 - 1e-9:
                return (oa, ob)
        idx += 1
    return None


def _trim_flat_leading_beats(
    g_s: int,
    g_e: int,
    kind: str,
    sounding_beats: Sequence[_BeatSlot],
    layout: object,
    blocked_boundaries: Sequence[int],
    *,
    min_keep_beats: int,
) -> Tuple[int, int]:
    """Trim flat leading beat slots on overly long (>=10-quarter) wedges while keeping musical support."""
    if (g_e - g_s) < 10 * DIVISIONS_PER_QUARTER:
        return g_s, g_e
    sub = [b for b in sounding_beats if b.g_end > g_s and b.g_start < g_e]
    if len(sub) <= min_keep_beats:
        return g_s, g_e

    direction = 1 if kind == "crescendo" else -1
    vels = np.array([b.vel for b in sub], dtype=np.float64)
    mels = np.array([b.mel_vel for b in sub], dtype=np.float64)
    xs = np.array([0.5 * (b.g_start + b.g_end) for b in sub], dtype=np.float64)
    total_mel = float(direction * (mels[-1] - mels[0]))
    n_steps = max(1, len(sub) - 1)
    max_k = min(len(sub) - min_keep_beats, len(sub) // 2)

    best_g_s = g_s
    for k in range(1, max_k + 1):
        d_mel_k = float(direction * (mels[k] - mels[0]))
        mel_flat = d_mel_k <= 2.5 or (
            total_mel >= 12.0
            and d_mel_k <= 0.30 * total_mel
            and (d_mel_k / total_mel) <= 0.70 * (float(k) / float(n_steps))
        )
        vel_first_flat = (k == 1) and (direction * (vels[1] - vels[0]) < 1.0)
        if not (mel_flat or vel_first_flat):
            continue
        rem_g_s = int(layout.starts[sub[k].measure]) + sub[k].first_attack_rel  # type: ignore[attr-defined]
        if g_e - rem_g_s < 48:
            continue
        if _crosses_any_boundary(rem_g_s, g_e, blocked_boundaries):
            continue
        if float(direction * (vels[-1] - vels[k])) < 9.0:
            continue
        if direction * _linear_corr(xs[k:], vels[k:]) < 0.72:
            continue
        rem_diffs = direction * np.diff(vels[k:])
        if int(np.sum(rem_diffs >= 1.0)) < 2:
            continue
        best_g_s = rem_g_s

    return best_g_s, g_e


def _onsets_show_step_cliff(
    g_s: int,
    g_e: int,
    direction: int,
    onset_summaries: Sequence[Tuple[int, float, float, float, bool]],
    onset_times: Sequence[int],
) -> bool:
    """Return True when underlying onset velocities reveal a single step/cliff or <3 attacks."""
    i0 = bisect.bisect_left(onset_times, g_s)
    i1 = bisect.bisect_left(onset_times, g_e)
    win = onset_summaries[i0:i1]
    if len(win) < 3:
        return True

    rh_pts = [rec[1] for rec in win if rec[4]]
    all_pts = [rec[1] for rec in win]
    if len(rh_pts) >= 3 and direction * (rh_pts[-1] - rh_pts[0]) >= 6.0:
        pts = np.asarray(rh_pts, dtype=np.float64)
    else:
        pts = np.asarray(all_pts, dtype=np.float64)

    if pts.size < 3:
        return True
    total_span = float(direction * (pts[-1] - pts[0]))
    if total_span <= 1e-6:
        return True
    diffs_on = direction * np.diff(pts)
    max_jump = float(np.max(diffs_on))
    if max_jump > 0.68 * total_span:
        return True
    if int(np.sum(diffs_on >= 1.5)) < 2:
        return True
    return False


def _detect_transition_wedges(
    dyn_points: Sequence[Tuple[int, int, int, int, int]],  # (measure, onset_div, g_on, level, bar_idx_in_sounding)
    beats: Sequence[_BeatSlot],
    layout: object,
    blocked_boundaries: Sequence[int],
    onset_summaries: Sequence[Tuple[int, float, float, float, bool]],
    onset_times: Sequence[int],
    silence_intervals: Sequence[Tuple[int, int]],
    silence_starts: Sequence[int],
    *,
    min_wedge_beats: int = 3,
    min_within_delta: float = 8.0,
) -> List[Tuple[int, int, str]]:
    """Detect smooth monotonic multi-beat rises/falls leading into higher/lower dynamic changes.

    Returns list of `(g_start, g_end, kind)`.
    """
    if len(dyn_points) < 2 or not beats:
        return []

    sounding_beats = [b for b in beats if b.has_attack]
    if len(sounding_beats) < min_wedge_beats:
        return []
    sounding_measures = {b.measure for b in sounding_beats}

    out: List[Tuple[int, int, str]] = []
    last_g_end = -1

    for idx in range(1, len(dyn_points)):
        prev_m, _prev_on, prev_g, prev_lvl, _ = dyn_points[idx - 1]
        cur_m, cur_on, cur_g, cur_lvl, _ = dyn_points[idx]
        if cur_lvl == prev_lvl:
            continue
        direction = 1 if cur_lvl > prev_lvl else -1
        kind = "crescendo" if direction > 0 else "diminuendo"

        # Find sounding beats strictly inside [max(prev_g, last_g_end), cur_g) up to ~16 beats before cur_g
        lower_bound_g = max(prev_g, last_g_end)
        # Also stop searching backwards at any blocked boundary preceding cur_g
        for b in blocked_boundaries:
            if b <= cur_g and b > lower_bound_g:
                lower_bound_g = b

        cand_beats = [
            b for b in sounding_beats
            if b.g_start >= lower_bound_g and b.g_end <= cur_g
        ]
        # Allow a beat that ends exactly at cur_g or slightly before; if cur_on > 0, exclude beats starting >= cur_g
        if not cand_beats:
            continue
        if len(cand_beats) > 16:
            cand_beats = cand_beats[-16:]
        if len(cand_beats) < min_wedge_beats:
            continue

        # Target velocity at the landing bar/beat (include the beat containing an off-beat cur_g)
        after_beats = [b for b in sounding_beats if b.g_end > cur_g]
        target_vel = after_beats[0].vel if after_beats else cand_beats[-1].vel
        landing_g = (
            int(layout.starts[after_beats[0].measure]) + after_beats[0].first_attack_rel  # type: ignore[attr-defined]
            if after_beats
            else cur_g
        )

        # Search suffix windows cand_beats[s:] for strongest smooth monotonic slope
        best_score = -1.0
        best_span: Optional[Tuple[int, int]] = None
        n_cb = len(cand_beats)
        for s in range(0, n_cb - min_wedge_beats + 1):
            sub = cand_beats[s:]
            vels = np.array([b.vel for b in sub], dtype=np.float64)
            within_delta = float(direction * (vels[-1] - vels[0]))
            total_delta = float(direction * (target_vel - vels[0]))
            # Require genuine gradual change BEFORE landing (rejects sudden subito jumps!)
            if within_delta < min_within_delta or total_delta < min_within_delta + 2.0:
                continue

            diffs = direction * np.diff(vels)
            # Reject sharp reversals and single-step cliffs inside the hairpin
            if float(np.min(diffs)) < -4.5:
                continue
            mono_frac = float(np.mean(diffs >= -1.0))
            if mono_frac < 0.65:
                continue
            if int(np.sum(diffs >= 1.5)) < 2 or float(np.max(diffs)) > 0.65 * within_delta:
                continue
            if direction * (vels[1] - vels[0]) < 1.0 and direction * (vels[2] - vels[0]) < 2.0:
                continue

            xs = np.array([0.5 * (b.g_start + b.g_end) for b in sub], dtype=np.float64)
            corr = direction * _linear_corr(xs, vels)
            if corr < 0.72:
                continue

            g_s = sub[0].g_start
            # Anchor start to first sounding attack of the start beat if beat starts with silence
            m_s = sub[0].measure
            g_s = int(layout.starts[m_s]) + sub[0].first_attack_rel  # type: ignore[attr-defined]
            g_e = cur_g
            if g_e - g_s < 24:
                continue
            if _crosses_any_boundary(g_s, g_e, blocked_boundaries):
                continue
            # Forbid large silent gaps inside the hairpin or across an empty bar before landing
            max_gap = max(
                (sub[k + 1].g_start - sub[k].g_end for k in range(len(sub) - 1)),
                default=0,
            )
            tail_gap = max(0, g_e - sub[-1].g_end)
            landing_gap = max(0, landing_g - sub[-1].g_end)
            if max_gap > 96 or tail_gap > 48 or landing_gap > 72:
                continue
            if any(m_k not in sounding_measures for m_k in range(m_s, cur_m)):
                continue
            sil = _first_full_beat_silence_in(g_s, g_e, silence_intervals, silence_starts, layout)
            if sil is not None:
                sil_start, _sil_end = sil
                # Interior silence (before the final beat of `sub`): reject so suffix loop starts after the rest.
                # Trailing silence beginning inside/after the final beat: trim wedge end cleanly to silence start.
                if sil_start < sub[-1].g_start:
                    continue
                g_e = sil_start
                if g_e - g_s < 24:
                    continue
            if _onsets_show_step_cliff(g_s, g_e, direction, onset_summaries, onset_times):
                continue

            score = corr * within_delta * math.sqrt(float(len(sub)))
            if score > best_score + 1e-9:
                best_score = score
                best_span = (g_s, g_e)

        if best_span is not None:
            g_s, g_e = _trim_flat_leading_beats(
                best_span[0],
                best_span[1],
                kind,
                sounding_beats,
                layout,
                blocked_boundaries,
                min_keep_beats=min_wedge_beats,
            )
            out.append((g_s, g_e, kind))
            last_g_end = g_e

    return out


def _detect_standalone_wedges(
    existing_wedges: Sequence[Tuple[int, int, str]],
    dyn_points: Sequence[Tuple[int, int, int, int, int]],
    beats: Sequence[_BeatSlot],
    layout: object,
    blocked_boundaries: Sequence[int],
    onset_summaries: Sequence[Tuple[int, float, float, float, bool]],
    onset_times: Sequence[int],
    silence_intervals: Sequence[Tuple[int, int]],
    silence_starts: Sequence[int],
    *,
    min_beats: int = 5,
    min_delta: float = 15.0,
) -> List[Tuple[int, int, str]]:
    """Detect clear multi-beat monotonic swells/fades (e.g., terminal fade-out) not yet covered."""
    sounding_beats = [b for b in beats if b.has_attack]
    if len(sounding_beats) < min_beats:
        return []
    sounding_measures = {b.measure for b in sounding_beats}

    # Collect interior dynamic-change points that shouldn't lie strictly inside a standalone wedge
    dyn_gs = [dp[2] for dp in dyn_points]

    cands: List[Tuple[float, int, int, str]] = []
    n_sb = len(sounding_beats)
    for i in range(n_sb):
        for length in range(min_beats, min(14, n_sb - i + 1)):
            sub = sounding_beats[i : i + length]
            g_s = int(layout.starts[sub[0].measure]) + sub[0].first_attack_rel  # type: ignore[attr-defined]
            g_e = sub[-1].g_end
            if g_e - g_s < 48:
                continue
            if sub[-1].measure - sub[0].measure < 1:
                continue
            if _crosses_any_boundary(g_s, g_e, blocked_boundaries):
                continue
            if any(g_s < dg < g_e for dg in dyn_gs):
                continue
            if any(not (g_e <= ew_s or g_s >= ew_e) for ew_s, ew_e, _ in existing_wedges):
                continue
            max_gap = max(
                (sub[k + 1].g_start - sub[k].g_end for k in range(len(sub) - 1)),
                default=0,
            )
            if max_gap > 96:
                continue
            if any(m_k not in sounding_measures for m_k in range(sub[0].measure, sub[-1].measure + 1)):
                continue
            if _first_full_beat_silence_in(g_s, g_e, silence_intervals, silence_starts, layout) is not None:
                continue

            vels = np.array([b.vel for b in sub], dtype=np.float64)
            net = float(vels[-1] - vels[0])
            if abs(net) < min_delta:
                continue
            direction = 1 if net > 0 else -1
            kind = "crescendo" if direction > 0 else "diminuendo"

            diffs = direction * np.diff(vels)
            if float(np.min(diffs)) < -3.0:
                continue
            if float(np.mean(diffs >= -0.5)) < 0.78:
                continue
            if int(np.sum(diffs >= 1.5)) < 3 or float(np.max(diffs)) > 0.60 * abs(net):
                continue
            if (direction * (vels[1] - vels[0]) < 1.0 and direction * (vels[2] - vels[0]) < 2.0) or (
                direction * (vels[-1] - vels[-2]) < 1.0 and direction * (vels[-1] - vels[-3]) < 2.0
            ):
                continue
            xs = np.array([0.5 * (b.g_start + b.g_end) for b in sub], dtype=np.float64)
            corr = direction * _linear_corr(xs, vels)
            if corr < 0.86:
                continue
            if _onsets_show_step_cliff(g_s, g_e, direction, onset_summaries, onset_times):
                continue

            score = corr * abs(net) * math.sqrt(float(length))
            cands.append((score, g_s, g_e, kind))

    if not cands:
        return []

    # Deterministic greedy interval selection by highest score, avoiding back-to-back same-kind wedges
    cands.sort(key=lambda item: (-round(item[0], 6), item[1], item[2], item[3]))
    chosen: List[Tuple[int, int, str]] = list(existing_wedges)
    added: List[Tuple[int, int, str]] = []
    for _sc, g_s, g_e, kind in cands:
        conflict = False
        for cs, ce, ck in chosen:
            pad = 24 if ck == kind else 0
            if not (g_e + pad <= cs or g_s >= ce + pad):
                conflict = True
                break
        if conflict:
            continue
        g_s, g_e = _trim_flat_leading_beats(
            g_s,
            g_e,
            kind,
            sounding_beats,
            layout,
            blocked_boundaries,
            min_keep_beats=min_beats,
        )
        chosen.append((g_s, g_e, kind))
        added.append((g_s, g_e, kind))
    return added


def _snap_abrupt_step_onset_div(
    m: int,
    default_g_on: int,
    prev_g_on: int,
    prev_m: int,
    next_m: Optional[int],
    prev_lvl: int,
    lvl: int,
    centers: np.ndarray,
    onset_summaries: Sequence[Tuple[int, float, float, float, bool]],
    onset_times: Sequence[int],
    bar_has_attack: Dict[int, bool],
    blocked: Sequence[int],
    measure_layout: object,
) -> int:
    """Snap abrupt step-jump dynamic markings to the exact attack onset where the jump occurs."""
    first_m = int(measure_layout.first_measure)  # type: ignore[attr-defined]
    last_m = int(measure_layout.last_measure)  # type: ignore[attr-defined]
    m_start = int(measure_layout.starts[m])  # type: ignore[attr-defined]
    m_end = int(measure_layout.ends[m])  # type: ignore[attr-defined]

    b_before = max((b for b in blocked if b <= m_start), default=int(measure_layout.starts[first_m]))  # type: ignore[attr-defined]
    b_after = min((b for b in blocked if b >= m_end), default=int(measure_layout.total_divs))  # type: ignore[attr-defined]
    next_bound_g = int(measure_layout.starts[next_m]) if next_m is not None else int(measure_layout.total_divs)  # type: ignore[attr-defined]

    can_search_prev = (
        (m - 1) >= first_m
        and bar_has_attack.get(m - 1, False)
        and b_before < m_start
    )
    target_start_g = int(measure_layout.starts[m - 1]) if can_search_prev else m_start  # type: ignore[attr-defined]
    target_start_g = max(target_start_g, b_before, prev_g_on + 1)
    target_end_g = min(m_end, b_after, next_bound_g)
    if target_end_g <= target_start_g:
        return default_g_on

    # Expand plateau confirmation context across adjacent contiguous bars (handling sparse 1-note/bar passages)
    ctx_start_m = m - 1 if can_search_prev else m
    min_ctx_m = max(first_m, m - 3, prev_m)
    while ctx_start_m > min_ctx_m and bar_has_attack.get(ctx_start_m - 1, False):
        prev_ms = int(measure_layout.starts[ctx_start_m])  # type: ignore[attr-defined]
        if prev_ms <= b_before or prev_ms <= prev_g_on:
            break
        ctx_start_m -= 1

    ctx_end_m = m
    max_ctx_m = min(last_m, (next_m - 1) if next_m is not None else last_m, m + 3)
    while ctx_end_m < max_ctx_m and bar_has_attack.get(ctx_end_m + 1, False):
        next_ms = int(measure_layout.starts[ctx_end_m + 1])  # type: ignore[attr-defined]
        if next_ms >= b_after or next_ms >= next_bound_g:
            break
        ctx_end_m += 1

    ctx_start_g = max(int(measure_layout.starts[ctx_start_m]), b_before, prev_g_on)  # type: ignore[attr-defined]
    ctx_end_g = min(int(measure_layout.ends[ctx_end_m]), b_after, next_bound_g)  # type: ignore[attr-defined]
    if ctx_end_g <= ctx_start_g:
        return default_g_on

    i0 = bisect.bisect_left(onset_times, ctx_start_g)
    i1 = bisect.bisect_left(onset_times, ctx_end_g)
    win = onset_summaries[i0:i1]
    if len(win) < 3:
        return default_g_on

    rh_win = [rec for rec in win if rec[4]]
    seq = rh_win if (len(rh_win) >= 3 and len(rh_win) >= 0.35 * len(win)) else win
    if len(seq) < 3:
        return default_g_on

    direction = 1 if lvl > prev_lvl else -1
    c_prev = float(centers[prev_lvl])
    c_new = float(centers[lvl])
    vs = np.array([rec[1] for rec in seq], dtype=np.float64)

    mse_default = float(
        sum(
            (vs[idx_k] - (c_prev if int(rec[0]) < default_g_on else c_new)) ** 2
            for idx_k, rec in enumerate(seq)
        )
    )

    best_split = -1
    best_key: Optional[Tuple[float, int, int]] = None
    for sp_idx in range(1, len(seq)):
        cand_g = int(seq[sp_idx][0])
        if not (target_start_g <= cand_g < target_end_g):
            continue
        if (sp_idx < 2 and (len(seq) - sp_idx) < 2):
            continue
        if _crosses_any_boundary(min(cand_g, default_g_on), max(cand_g, default_g_on), blocked):
            continue
        mse_sp = float(np.sum((vs[:sp_idx] - c_prev) ** 2) + np.sum((vs[sp_idx:] - c_new) ** 2))
        key = (round(mse_sp, 9), abs(cand_g - default_g_on), cand_g)
        if best_key is None or key < best_key:
            best_key = key
            best_split = sp_idx

    if best_split < 1 or best_key is None:
        return default_g_on

    cand_g = best_key[2]
    if cand_g == default_g_on:
        return default_g_on

    pre = vs[:best_split]
    post = vs[best_split:]
    pre_med = float(np.median(pre))
    post_med = float(np.median(post))
    total_step = float(direction * (post_med - pre_med))
    if total_step < max(12.0, 0.45 * abs(c_new - c_prev)):
        return default_g_on
    if abs(pre_med - c_prev) >= abs(pre_med - c_new):
        return default_g_on
    if abs(post_med - c_new) >= abs(post_med - c_prev):
        return default_g_on

    local_jump = float(direction * (vs[best_split] - vs[best_split - 1]))
    if local_jump < max(12.0, 0.55 * total_step):
        return default_g_on
    if best_key[0] >= mse_default - 0.5 * (total_step ** 2):
        return default_g_on

    return cand_g


def estimate_dynamics_and_wedges(
    qnotes: Sequence[QuantizedNote],
    measure_layout: object,
    *,
    min_dwell_bars: int = 2,
    switch_cost: float = 2.4,
    subito_cost: float = 2.8,
    blocked_boundary_divs: Optional[Sequence[int]] = None,
) -> Tuple[List[DynamicEvent], List[WedgeEvent]]:
    """Estimate crisp phrase-level dynamics (`pp`..`ff`) and hairpin wedges deterministically.

    Returns `(dynamic_events, wedge_events)` sorted chronologically with zero overlapping wedges
    and every wedge closed strictly within `measure_layout` (and never crossing `blocked_boundary_divs`).
    """
    first_m = int(measure_layout.first_measure)  # type: ignore[attr-defined]
    last_m = int(measure_layout.last_measure)  # type: ignore[attr-defined]
    if not qnotes or last_m < first_m:
        return [], []

    total_start = int(measure_layout.starts[first_m])  # type: ignore[attr-defined]
    total_divs = int(measure_layout.total_divs)  # type: ignore[attr-defined]
    if total_divs <= total_start:
        return [], []

    prep_notes: List[_PreparedNote] = []
    for nt in qnotes:
        if getattr(nt, "is_grace", False):
            continue
        on_d = max(total_start, min(total_divs - 1, int(round(float(nt.onset_quarter) * DIVISIONS_PER_QUARTER))))
        dur_d = max(1, int(round(float(nt.duration_quarter) * DIVISIONS_PER_QUARTER)))
        end_d = min(total_divs, on_d + dur_d)
        vel = float(max(1, min(127, int(nt.velocity))))
        prep_notes.append(
            _PreparedNote(
                on_d=on_d,
                end_d=end_d,
                pitch=int(nt.pitch),
                vel=vel,
                staff=int(nt.staff) if int(nt.staff) in (1, 2) else 1,
                voice=max(1, int(nt.voice)),
                note_id=str(getattr(nt, "note_id", "")),
            )
        )

    if not prep_notes:
        return [], []

    prep_notes.sort(key=lambda n: (n.on_d, n.pitch, n.staff, n.voice, n.note_id))
    beats, bar_vel, bar_has_attack, bar_first_rel, onset_summaries = _extract_beat_and_bar_loudness(
        prep_notes,
        measure_layout,
    )
    onset_times = [rec[0] for rec in onset_summaries]

    sounding_measures = [m for m in range(first_m, last_m + 1) if bar_has_attack.get(m, False)]
    if not sounding_measures:
        return [], []

    sounding_vels = [bar_vel[m] for m in sounding_measures]
    _bounds, centers, sigma = _calibrate_dynamic_thresholds(sounding_vels)
    levels = _viterbi_dynamic_levels(
        sounding_measures,
        bar_vel,
        measure_layout,
        centers,
        sigma,
        min_dwell_bars=min_dwell_bars,
        switch_cost=switch_cost,
        subito_cost=subito_cost,
    )

    blocked = sorted({int(b) for b in (blocked_boundary_divs or ()) if total_start < int(b) < total_divs})

    raw_transitions: List[Tuple[int, int, int, int]] = []
    prev_raw_lvl: Optional[int] = None
    for idx_s, m in enumerate(sounding_measures):
        lvl = int(levels[idx_s])
        if prev_raw_lvl is None or lvl != prev_raw_lvl:
            on_rel = int(bar_first_rel[m])
            m_len = int(measure_layout.length(m))  # type: ignore[attr-defined]
            on_rel = max(0, min(max(0, m_len - 1), on_rel))
            g_on = int(measure_layout.starts[m]) + on_rel  # type: ignore[attr-defined]
            raw_transitions.append((idx_s, int(m), g_on, lvl))
            prev_raw_lvl = lvl

    dyn_events: List[DynamicEvent] = []
    dyn_points: List[Tuple[int, int, int, int, int]] = []
    prev_g_on = total_start - 1
    prev_ev_m = first_m
    for t_i, (idx_s, m, g_on, lvl) in enumerate(raw_transitions):
        if t_i > 0:
            prev_lvl = raw_transitions[t_i - 1][3]
            next_m = raw_transitions[t_i + 1][1] if (t_i + 1 < len(raw_transitions)) else None
            g_on = _snap_abrupt_step_onset_div(
                m,
                g_on,
                prev_g_on,
                prev_ev_m,
                next_m,
                prev_lvl,
                lvl,
                centers,
                onset_summaries,
                onset_times,
                bar_has_attack,
                blocked,
                measure_layout,
            )
        snap_m, snap_rel = measure_layout.div_to_measure_rel(g_on)  # type: ignore[attr-defined]
        m_ev, on_rel = int(snap_m), int(snap_rel)
        dyn_events.append(
            DynamicEvent(
                measure=m_ev,
                onset_div=on_rel,
                staff=1,
                marking=DYNAMIC_MARKINGS[lvl],
            )
        )
        dyn_points.append((m_ev, on_rel, g_on, lvl, idx_s))
        prev_g_on = g_on
        prev_ev_m = m_ev

    silence_intervals, silence_starts = _build_two_staff_silence_intervals(
        prep_notes,
        total_start,
        total_divs,
    )

    trans_wedges = _detect_transition_wedges(
        dyn_points,
        beats,
        measure_layout,
        blocked,
        onset_summaries,
        onset_times,
        silence_intervals,
        silence_starts,
    )
    extra_wedges = _detect_standalone_wedges(
        trans_wedges,
        dyn_points,
        beats,
        measure_layout,
        blocked,
        onset_summaries,
        onset_times,
        silence_intervals,
        silence_starts,
    )
    all_raw_wedges = sorted(trans_wedges + extra_wedges, key=lambda w: (w[0], w[1], w[2]))

    wedge_events: List[WedgeEvent] = []
    last_end_pos: Optional[Tuple[int, int]] = None
    for g_s, g_e, kind in all_raw_wedges:
        if g_e <= g_s:
            continue
        if _crosses_any_boundary(g_s, g_e, blocked):
            continue
        sm, s_rel = measure_layout.div_to_measure_rel(g_s)  # type: ignore[attr-defined]
        em, e_rel = _end_div_to_measure_rel(measure_layout, g_e)
        sm, s_rel = int(sm), int(s_rel)
        em, e_rel = int(em), int(e_rel)
        if (em, e_rel) <= (sm, s_rel):
            continue
        if last_end_pos is not None and (sm, s_rel) < last_end_pos:
            continue
        wedge_events.append(
            WedgeEvent(
                start_measure=sm,
                start_div=s_rel,
                end_measure=em,
                end_div=e_rel,
                kind=kind,
            )
        )
        last_end_pos = (em, e_rel)

    return dyn_events, wedge_events

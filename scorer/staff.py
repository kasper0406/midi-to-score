"""Cost-based two-staff (LH / RH) separation using global Viterbi dynamic programming."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .types import NoteEvent


def _cluster_by_onset(notes: Sequence[NoteEvent], cluster_tol_sec: float = 0.035) -> List[List[int]]:
    """Group note indices into near-simultaneous onset clusters (time-ordered)."""
    if not notes:
        return []
    order = sorted(range(len(notes)), key=lambda i: (notes[i].onset_sec, notes[i].pitch))
    clusters: List[List[int]] = [[order[0]]]
    anchor_t = notes[order[0]].onset_sec
    for idx in order[1:]:
        t = notes[idx].onset_sec
        if t - anchor_t <= cluster_tol_sec:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
            anchor_t = t
    # Sort notes within each cluster by ascending pitch
    for cl in clusters:
        cl.sort(key=lambda i: notes[i].pitch)
    return clusters


def _emission_cost(lh_pitches: Sequence[int], rh_pitches: Sequence[int]) -> float:
    """Cost of assigning lh_pitches to staff 2 (LH) and rh_pitches to staff 1 (RH)."""
    cost = 0.0
    # Soft register priors around Middle C (MIDI 60), leaving [57, 63] very permissive
    for p in lh_pitches:
        if p > 62:
            cost += 0.35 * (p - 62)
        if p > 72:
            cost += 0.90 * (p - 72)
    for p in rh_pitches:
        if p < 58:
            cost += 0.35 * (58 - p)
        if p < 48:
            cost += 0.90 * (48 - p)

    # Hand span penalties (a normal piano hand reaches an octave = 12 semitones easily)
    if len(lh_pitches) >= 2:
        span = lh_pitches[-1] - lh_pitches[0]
        if span > 12:
            cost += 1.8 * ((span - 12) ** 1.4)
        if span > 16:
            cost += 20.0 * (span - 16)
    if len(rh_pitches) >= 2:
        span = rh_pitches[-1] - rh_pitches[0]
        if span > 12:
            cost += 1.8 * ((span - 12) ** 1.4)
        if span > 16:
            cost += 20.0 * (span - 16)

    # Finger count penalty (> 5 simultaneous notes in one hand is physically impossible)
    if len(lh_pitches) > 5:
        cost += 15.0 * (len(lh_pitches) - 5)
    if len(rh_pitches) > 5:
        cost += 15.0 * (len(rh_pitches) - 5)

    # Mild preference against putting everything in one hand if pitches span > 15 semitones
    if (not lh_pitches or not rh_pitches) and (len(lh_pitches) + len(rh_pitches) >= 2):
        all_p = lh_pitches if lh_pitches else rh_pitches
        if all_p[-1] - all_p[0] > 15:
            cost += 4.0

    return cost


def _hand_center(pitches: Sequence[int]) -> float:
    return 0.5 * (pitches[0] + pitches[-1])


def assign_staves(
    notes: Sequence[NoteEvent],
    *,
    cluster_tol_sec: float = 0.035,
    jump_weight: float = 0.45,
    jump_time_scale_sec: float = 0.75,
    crossing_penalty: float = 6.0,
) -> List[int]:
    """Assign each note to staff 1 (treble / RH) or staff 2 (bass / LH).

    Uses global Viterbi dynamic programming over onset clusters, considering all
    contiguous pitch splits `s in 0..len(cluster)` per cluster.
    Returns a list of staff numbers (1 or 2) aligned with `notes`.
    """
    n = len(notes)
    if n == 0:
        return []

    clusters = _cluster_by_onset(notes, cluster_tol_sec=cluster_tol_sec)
    num_cl = len(clusters)

    # Each DP entry stores:
    # (total_cost, backptr_prev_state, last_lh_center, last_lh_time, last_rh_center, last_rh_time)
    dp_costs: List[List[float]] = []
    dp_back: List[List[int]] = []
    dp_mem: List[List[Tuple[float | None, float, float | None, float]]] = []

    for c_idx, cl in enumerate(clusters):
        k = len(cl)
        pitches = [notes[i].pitch for i in cl]
        t_cur = sum(notes[i].onset_sec for i in cl) / k

        cur_costs: List[float] = []
        cur_back: List[int] = []
        cur_mem: List[Tuple[float | None, float, float | None, float]] = []

        for s in range(k + 1):
            lh_p = pitches[:s]
            rh_p = pitches[s:]
            emit = _emission_cost(lh_p, rh_p)
            lh_c = _hand_center(lh_p) if lh_p else None
            rh_c = _hand_center(rh_p) if rh_p else None

            if c_idx == 0:
                cur_costs.append(emit)
                cur_back.append(-1)
                cur_mem.append((lh_c, t_cur if lh_c is not None else -1e9, rh_c, t_cur if rh_c is not None else -1e9))
                continue

            prev_costs = dp_costs[c_idx - 1]
            prev_mem = dp_mem[c_idx - 1]
            best_val = float("inf")
            best_prev = 0
            best_mem_entry: Tuple[float | None, float, float | None, float] = (lh_c, t_cur, rh_c, t_cur)

            for ps, pcost in enumerate(prev_costs):
                p_lh, p_lh_t, p_rh, p_rh_t = prev_mem[ps]
                trans = 0.0

                if lh_c is not None and p_lh is not None:
                    dt = max(0.04, t_cur - p_lh_t)
                    trans += jump_weight * abs(lh_c - p_lh) / (1.0 + dt / jump_time_scale_sec)
                if rh_c is not None and p_rh is not None:
                    dt = max(0.04, t_cur - p_rh_t)
                    trans += jump_weight * abs(rh_c - p_rh) / (1.0 + dt / jump_time_scale_sec)

                # Penalize LH crossing above recent RH (or RH below recent LH) over short gaps
                if lh_c is not None and p_rh is not None and (t_cur - p_rh_t) < 0.6 and lh_c > p_rh + 2:
                    trans += crossing_penalty
                if rh_c is not None and p_lh is not None and (t_cur - p_lh_t) < 0.6 and rh_c < p_lh - 2:
                    trans += crossing_penalty

                tot = pcost + emit + trans
                if tot < best_val:
                    best_val = tot
                    best_prev = ps
                    new_lh = lh_c if lh_c is not None else p_lh
                    new_lh_t = t_cur if lh_c is not None else p_lh_t
                    new_rh = rh_c if rh_c is not None else p_rh
                    new_rh_t = t_cur if rh_c is not None else p_rh_t
                    best_mem_entry = (new_lh, new_lh_t, new_rh, new_rh_t)

            cur_costs.append(best_val)
            cur_back.append(best_prev)
            cur_mem.append(best_mem_entry)

        dp_costs.append(cur_costs)
        dp_back.append(cur_back)
        dp_mem.append(cur_mem)

    # Backtrack optimal split per cluster
    chosen_splits = [0] * num_cl
    best_last = min(range(len(dp_costs[-1])), key=lambda s: dp_costs[-1][s])
    chosen_splits[-1] = best_last
    for c_idx in range(num_cl - 1, 0, -1):
        chosen_splits[c_idx - 1] = dp_back[c_idx][chosen_splits[c_idx]]

    staves = [1] * n
    for cl, s in zip(clusters, chosen_splits):
        for pos, note_idx in enumerate(cl):
            staves[note_idx] = 2 if pos < s else 1
    return staves

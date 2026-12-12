"""Shared sustain-pedal effective sounding offset calculation for features, decode, and training."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from scorer.types import NoteEvent, PedalInterval

_PEDAL_MARK_TOL_SEC: float = 0.07
_PEDAL_EXTEND_TOL_SEC: float = 0.04
_PEDAL_MIN_DUR_SEC: float = 1e-3
_SAME_PITCH_EPS_SEC: float = 1e-4


def merge_pedal_intervals(
    pedals: Optional[Sequence[PedalInterval]],
    *,
    min_value: float = 0.25,
) -> List[Tuple[float, float]]:
    """Return sorted disjoint active `(onset_sec, offset_sec)` pedal intervals."""
    if not pedals:
        return []
    raw: List[Tuple[float, float]] = [
        (float(p.onset_sec), float(p.offset_sec))
        for p in pedals
        if float(p.offset_sec) > float(p.onset_sec) + _PEDAL_MIN_DUR_SEC
        and float(getattr(p, "value", 1.0)) >= float(min_value)
    ]
    if not raw:
        return []
    raw.sort(key=lambda iv: (iv[0], iv[1]))
    merged: List[Tuple[float, float]] = [raw[0]]
    for ps, pe in raw[1:]:
        cur_s, cur_e = merged[-1]
        if ps <= cur_e:
            if pe > cur_e:
                merged[-1] = (cur_s, pe)
        else:
            merged.append((ps, pe))
    return merged


def _compute_next_same_pitch_sec(
    onsets: np.ndarray,
    pitches: np.ndarray,
    onset_order_keys: Optional[Sequence[float]],
) -> np.ndarray:
    """Return next strictly later same-pitch onset (or +inf) for each note index."""
    n = int(onsets.shape[0])
    out = np.full(n, np.inf, dtype=np.float64)
    if n <= 1:
        return out

    if onset_order_keys is not None:
        keys = np.asarray(onset_order_keys, dtype=np.int64)
        order = np.argsort(keys, kind="stable")
        last_on: Dict[int, float] = {}
        strict_next: Dict[int, float] = {}
        pos = n - 1
        while pos >= 0:
            kv = int(keys[order[pos]])
            lo = pos
            while lo > 0 and int(keys[order[lo - 1]]) == kv:
                lo -= 1
            for p_i in range(lo, pos + 1):
                ni = int(order[p_i])
                t_on = float(onsets[ni])
                p_val = int(pitches[ni])
                cur = last_on.get(p_val)
                if cur is not None:
                    if cur > t_on + _SAME_PITCH_EPS_SEC:
                        out[ni] = cur
                    else:
                        sn = strict_next.get(p_val, np.inf)
                        if sn > t_on + _SAME_PITCH_EPS_SEC:
                            out[ni] = sn
            grp_min: Dict[int, float] = {}
            for p_i in range(lo, pos + 1):
                ni = int(order[p_i])
                t_on = float(onsets[ni])
                p_val = int(pitches[ni])
                prev_g = grp_min.get(p_val)
                if prev_g is None or t_on < prev_g:
                    grp_min[p_val] = t_on
            for p_val, t_min in grp_min.items():
                if p_val not in last_on:
                    last_on[p_val] = t_min
                    strict_next[p_val] = np.inf
                elif t_min < last_on[p_val] - _SAME_PITCH_EPS_SEC:
                    strict_next[p_val] = last_on[p_val]
                    last_on[p_val] = t_min
                else:
                    last_on[p_val] = min(last_on[p_val], t_min)
            pos = lo - 1
        return out

    order = np.argsort(onsets, kind="stable")
    last_on: Dict[int, float] = {}
    strict_next: Dict[int, float] = {}
    for pos in range(n - 1, -1, -1):
        idx = int(order[pos])
        t_on = float(onsets[idx])
        p_val = int(pitches[idx])
        cur = last_on.get(p_val)
        if cur is None:
            last_on[p_val] = t_on
            strict_next[p_val] = np.inf
        elif t_on < cur - _SAME_PITCH_EPS_SEC:
            strict_next[p_val] = cur
            last_on[p_val] = t_on
        out[idx] = strict_next[p_val]
    return out


def compute_effective_sounding_offsets(
    notes: Sequence[NoteEvent],
    pedals: Optional[Sequence[PedalInterval]] = None,
    *,
    offset_semantics: float = 0.0,
    onset_order_keys: Optional[Sequence[float]] = None,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute effective sounding offset seconds under sustain pedal & same-pitch re-strike.

    Matches `m2_decode.py` / `eval_m2` semantics:
    - `under_pedal` marks any note whose release falls inside a merged pedal interval `[ps - 0.07, pe + 0.07]`
      whenever `pedals` is non-empty (regardless of `offset_semantics`).
    - When `offset_semantics < 0.5` (key-release offsets) and active sustain pedals exist, a note caught by a
      merged pedal within `0.04s` of release rings until `min(pe, next_same_pitch_onset)` (floored at raw offset).

    Returns `eff_off_sec` (`(N,)` float64), or `(eff_off_sec, under_pedal, next_same_pitch_sec)`
    when `return_details=True`.
    """
    n = len(notes)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        if return_details:
            return empty_f, np.empty(0, dtype=bool), np.empty(0, dtype=np.float64)
        return empty_f

    onsets = np.array([float(nt.onset_sec) for nt in notes], dtype=np.float64)
    raw_off = np.maximum(onsets, np.array([float(nt.offset_sec) for nt in notes], dtype=np.float64))
    pitches = np.array([int(nt.pitch) for nt in notes], dtype=np.int64)

    next_same_pitch_sec = _compute_next_same_pitch_sec(onsets, pitches, onset_order_keys)
    eff_off = raw_off.copy()
    under_pedal = np.zeros(n, dtype=bool)

    merged = merge_pedal_intervals(pedals) if pedals else []
    if merged:
        p_starts = np.array([iv[0] for iv in merged], dtype=np.float64)
        p_ends = np.array([iv[1] for iv in merged], dtype=np.float64)
        idx_up = np.searchsorted(p_starts, raw_off + _PEDAL_MARK_TOL_SEC, side="right") - 1
        for i in range(n):
            pi = int(idx_up[i])
            if pi >= 0 and raw_off[i] <= p_ends[pi] + _PEDAL_MARK_TOL_SEC:
                under_pedal[i] = True
        if float(offset_semantics) < 0.5:
            idx_p = np.searchsorted(p_starts, raw_off + _PEDAL_EXTEND_TOL_SEC, side="right") - 1
            for i in range(n):
                pi = int(idx_p[i])
                if pi >= 0 and p_ends[pi] > raw_off[i]:
                    eff_end = min(float(p_ends[pi]), float(next_same_pitch_sec[i]))
                    if eff_end > raw_off[i]:
                        eff_off[i] = eff_end

    if return_details:
        return eff_off, under_pedal, next_same_pitch_sec
    return eff_off


__all__ = [
    "compute_effective_sounding_offsets",
    "merge_pedal_intervals",
]

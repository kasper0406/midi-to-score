"""Shared sustain-pedal effective sounding offset calculation for features, decode, and training."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from scorer import _native
from scorer.types import NoteEvent, PedalInterval


def merge_pedal_intervals(
    pedals: Optional[Sequence[PedalInterval]],
    *,
    min_value: float = 0.25,
) -> List[Tuple[float, float]]:
    """Return sorted disjoint active `(onset_sec, offset_sec)` pedal intervals."""
    if not pedals:
        return []
    return _native.merge_pedal_intervals(pedals, min_value=float(min_value))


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

    keys_arr: Optional[np.ndarray] = None
    if onset_order_keys is not None:
        keys_arr = np.asarray(onset_order_keys, dtype=np.int64)
        if keys_arr.ndim != 1 or keys_arr.shape[0] != n:
            raise ValueError(f"onset_order_keys must have shape ({n},), got {keys_arr.shape}")

    eff_off, under_pedal, next_same_pitch_sec = _native.compute_effective_sounding_offsets(
        notes,
        pedals,
        offset_semantics=float(offset_semantics),
        onset_order_keys=keys_arr,
    )
    if return_details:
        return eff_off, under_pedal, next_same_pitch_sec
    return eff_off


__all__ = [
    "compute_effective_sounding_offsets",
    "merge_pedal_intervals",
]

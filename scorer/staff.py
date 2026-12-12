"""Cost-based two-staff (LH / RH) separation using global Viterbi DP, backed by `scorer._native`."""

from __future__ import annotations

from typing import List, Sequence

from . import _native
from .types import NoteEvent


def assign_staves(
    notes: Sequence[NoteEvent],
    *,
    cluster_tol_sec: float = 0.035,
    jump_weight: float = 0.45,
    jump_time_scale_sec: float = 0.75,
    crossing_penalty: float = 6.0,
) -> List[int]:
    """Assign each note to staff 1 (treble / RH) or staff 2 (bass / LH)."""
    if not notes:
        return []
    return list(
        _native.baseline_assign_staves(
            notes,
            cluster_tol_sec=float(cluster_tol_sec),
            jump_weight=float(jump_weight),
            jump_time_scale_sec=float(jump_time_scale_sec),
            crossing_penalty=float(crossing_penalty),
        )
    )

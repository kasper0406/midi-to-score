"""Deterministic, fast (<5 ms) repeat section detector for unfolded ScoreResult objects.

Identifies verbatim repeated sections (with optional 1- or 2-bar 1st/2nd volta endings)
using a two-stage coarse-to-fine similarity pipeline and exact 1D weighted interval
scheduling DP, without ever mutating `ScoreResult.notes` or `ScoreResult.beat_grid`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from . import _native
from .types import ScoreResult

__all__ = [
    "REPEAT_MAP_SCHEMA_VERSION",
    "RepeatConfig",
    "RepeatSection",
    "detect_repeat_sections",
]

REPEAT_MAP_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RepeatConfig:
    """Configuration thresholds for repeat section detection."""

    min_bars: int = 4
    max_volta_bars: int = 2
    min_mean_notes_per_bar: float = 2.0
    min_total_notes_per_pass: int = 16
    coarse_cosine_thresh: float = 0.85
    pitch_onset_f1_thresh: float = 0.90
    pitch_f1_thresh: float = 0.92
    min_bar_pitch_f1_thresh: float = 0.75
    per_staff_f1_thresh: float = 0.88
    volta_distinct_f1_max: float = 0.70


@dataclass(frozen=True)
class RepeatSection:
    """Detected repeated section in 1-indexed unfolded measure coordinates."""

    unfolded_pass1: Tuple[int, int]
    unfolded_pass2: Tuple[int, int]
    volta1_unfolded: Optional[Tuple[int, int]]
    volta2_unfolded: Optional[Tuple[int, int]]
    kept_pass: int
    times: int
    similarity: Dict[str, float]


def repeat_map_violates_velocity_contrast(
    result: ScoreResult,
    unfolded_layout: object,
    rmap: Mapping[str, object],
    max_bar_vel_diff: float = 28.0,
) -> bool:
    """Return True if any folded repeat body bar in `rmap` exceeds `max_bar_vel_diff`."""
    return bool(
        _native.repeat_map_violates_velocity_contrast(
            result.notes,
            unfolded_layout,
            rmap,
            float(max_bar_vel_diff),
        )
    )


def detect_repeat_sections(
    result: ScoreResult,
    *,
    config: RepeatConfig = RepeatConfig(),
    arpeggiate_by_index: Optional[Mapping[int, str]] = None,
    max_bar_vel_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """Detect non-overlapping, non-nested verbatim repeat sections in an unfolded `ScoreResult`.

    Never mutates `result.notes`, `result.beat_grid`, or `result.metadata`.
    Returns a pure JSON-serializable `repeat_map` dict suitable for `ScoreResult.metadata["repeat_map"]`.
    """
    arp_arg = (
        None
        if arpeggiate_by_index is None
        else {int(k): str(v) for k, v in arpeggiate_by_index.items()}
    )
    return _native.detect_repeat_sections_native(
        result,
        config=config,
        arpeggiate_by_index=arp_arg,
        max_bar_vel_diff=None if max_bar_vel_diff is None else float(max_bar_vel_diff),
    )

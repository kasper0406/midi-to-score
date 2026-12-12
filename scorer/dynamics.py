"""Deterministic phrase-level dynamic markings and hairpin wedges for grand-staff piano scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from . import _native
from .types import QuantizedNote

__all__ = [
    "DYNAMIC_MARKINGS",
    "DynamicEvent",
    "WedgeEvent",
    "estimate_dynamics_and_wedges",
]

DYNAMIC_MARKINGS: Tuple[str, ...] = ("pp", "p", "mp", "mf", "f", "ff")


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
    dyn_rows, wedge_rows = _native.estimate_dynamics_and_wedges(
        qnotes,
        measure_layout,
        min_dwell_bars=int(min_dwell_bars),
        switch_cost=float(switch_cost),
        subito_cost=float(subito_cost),
        blocked_boundary_divs=blocked_boundary_divs,
    )
    return (
        [DynamicEvent(measure=m, onset_div=on_d, staff=st, marking=mk) for m, on_d, st, mk in dyn_rows],
        [
            WedgeEvent(start_measure=sm, start_div=sd, end_measure=em, end_div=ed, kind=kd)
            for sm, sd, em, ed, kd in wedge_rows
        ],
    )

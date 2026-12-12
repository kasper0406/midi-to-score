"""Deterministic octave-bracket (`8va` / `8vb`) span estimator for MusicXML 3.1 piano scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import _native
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


def clone_note_ottava_probs(
    raw_map: Optional[Mapping[str, object]],
    *,
    surviving_ids: Optional[Iterable[str]] = None,
) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Return a non-aliased `{note_id: (p_loco, p_8va, p_8vb)}` copy, optionally filtered to `surviving_ids`."""
    return _native.ottava_clone_note_probs(raw_map, surviving_ids=surviving_ids)


def resolve_note_ottava_probs(
    result: ScoreResult,
) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Resolve a non-aliased ottava probability map from `result.note_ottava_probs` or metadata fallback."""
    return _native.ottava_resolve_note_probs(result)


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


def _clef_for_bar(
    bar_0based: int,
    default_clef: str,
    clef_segs: Optional[Sequence[Tuple[int, int, str]]],
) -> str:
    return _native.ottava_clef_for_bar(int(bar_0based), str(default_clef), clef_segs)


def _span_beats(a: int, b: int, layout: object) -> float:
    """Exact duration of `[a, b)` in metrical beats respecting metre changes."""
    return float(_native.engraving_span_beats(int(a), int(b), layout))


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
    rows = _native.estimate_ottava_spans(
        qnotes,
        clef_segments,
        measure_layout,
        blocked_boundary_divs=blocked_boundary_divs,
        min_notes=int(min_notes),
        min_quarters=float(min_quarters),
        treble_min_pitch=int(treble_min_pitch),
        treble_high_median=int(treble_high_median),
        treble_high_peak=int(treble_high_peak),
        bass_max_pitch=int(bass_max_pitch),
        bass_low_median=int(bass_low_median),
        bass_low_trough=int(bass_low_trough),
        switch_cost=float(switch_cost),
        note_ottava_probs=note_ottava_probs,
        neural_weight=None if neural_weight is None else float(neural_weight),
        neural_weight_8va=None if neural_weight_8va is None else float(neural_weight_8va),
        neural_weight_8vb=None if neural_weight_8vb is None else float(neural_weight_8vb),
        cost_8va=float(cost_8va),
        cost_8vb=float(cost_8vb),
        bias_8va=float(bias_8va),
        bias_8vb=float(bias_8vb),
    )
    return [
        OttavaSpan(
            staff=st,
            start_measure=sm,
            start_div=sd,
            end_measure=em,
            end_div=ed,
            shift_type=sh,
            size=sz,
        )
        for st, sm, sd, em, ed, sh, sz in rows
    ]

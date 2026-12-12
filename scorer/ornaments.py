"""Deterministic cluster-first rolled-chord (`<arpeggiate/>`) detection and anchor alignment.

Operates per staff on quantized scores without mutating the input `ScoreResult` or
`QuantizedNote` instances. Same-staff notes are first partitioned into overlap-connected
onset clusters (`<= max_step_sec` with hold or pedal overlap), and each atomic cluster is
evaluated once with a pure, order-independent predicate (bucket count, pairwise pitch
monotonicity, span/hold bounds, and uniform rhythmic-run rejection).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple

from . import _native
from .types import PedalLine, QuantizedNote

__all__ = [
    "RolledChordConfig",
    "RolledChordGroup",
    "RolledChordNoteAdjustment",
    "RolledChordResult",
    "detect_rolled_chords",
]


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

    raw_groups, raw_adjs = _native.detect_rolled_chords(
        qnotes,
        beat_grid=beat_grid,
        pedal_lines=pedal_lines,
        measure_map=measure_map,
        config=cfg,
    )

    groups = tuple(
        RolledChordGroup(
            group_id=gid,
            staff=staff,
            direction=direction,
            note_indices=tuple(n_idxs),
            note_ids=tuple(n_ids),
            anchor_onset_quarter=anc_on_q,
            anchor_measure=anc_m,
            anchor_beat_in_measure=anc_bib,
            span_sec=span_s,
            pitch_span=p_span,
        )
        for gid, staff, direction, n_idxs, n_ids, anc_on_q, anc_m, anc_bib, span_s, p_span in raw_groups
    )

    adjustments: Dict[int, RolledChordNoteAdjustment] = {}
    arpeggiate_by_index: Dict[int, str] = {}
    arpeggiate_by_note_id: Dict[str, str] = {}
    arpeggiate_group_by_index: Dict[int, int] = {}
    for row in raw_adjs:
        adj = RolledChordNoteAdjustment(*row)
        adjustments[adj.note_index] = adj
        arpeggiate_by_index[adj.note_index] = adj.direction
        arpeggiate_group_by_index[adj.note_index] = adj.group_id
        if adj.note_id:
            arpeggiate_by_note_id[adj.note_id] = adj.direction

    adjusted_notes = tuple(
        replace(
            qn,
            onset_quarter=adjustments[idx].anchor_onset_quarter,
            duration_quarter=adjustments[idx].anchor_duration_quarter,
            onset_beat=adjustments[idx].anchor_onset_beat,
            duration_beat=adjustments[idx].anchor_duration_beat,
            measure=adjustments[idx].anchor_measure,
            beat_in_measure=adjustments[idx].anchor_beat_in_measure,
            subdivision=adjustments[idx].anchor_subdivision,
        )
        if idx in adjustments
        else replace(qn)
        for idx, qn in enumerate(qnotes)
    )

    return RolledChordResult(
        groups=groups,
        adjustments=adjustments,
        arpeggiate_by_index=arpeggiate_by_index,
        arpeggiate_by_note_id=arpeggiate_by_note_id,
        adjusted_notes=adjusted_notes,
        arpeggiate_group_by_index=arpeggiate_group_by_index,
    )

"""Deterministic, fast (<5 ms) repeat section detector for unfolded ScoreResult objects.

Identifies verbatim repeated sections (with optional 1- or 2-bar 1st/2nd volta endings)
using a two-stage coarse-to-fine similarity pipeline and exact 1D weighted interval
scheduling DP, without ever mutating `ScoreResult.notes` or `ScoreResult.beat_grid`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import _native
from .quantize import DIVISIONS_PER_QUARTER
from .types import ScoreResult, TimeSignature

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
    from .musicxml import (
        _beat_to_sec_for_grid,
        _build_measure_layout,
        _format_sound_tempo,
        _key_for_bar,
        _metronome_beat_unit,
        _resolve_tempo_by_measure,
        _time_sig_for_bar,
    )

    layout = _build_measure_layout(result)
    first_m = layout.first_measure
    last_m = layout.last_measure

    meta = result.metadata if isinstance(result.metadata, dict) else {}
    grid = result.beat_grid
    grid_v2_obj = meta.get("beat_grid_v2")
    if (
        grid_v2_obj is None
        and hasattr(grid, "beat_to_quarter")
        and hasattr(grid, "metre_segments")
    ):
        grid_v2_obj = grid

    raw_segs = meta.get("metre_segments")
    if not raw_segs and grid_v2_obj is not None and hasattr(grid_v2_obj, "measure_time_signatures"):
        raw_segs = grid_v2_obj.measure_time_signatures()
    nominal_metre_segments: Optional[List[Tuple[int, int, TimeSignature]]] = None
    if raw_segs:
        nominal_metre_segments = []
        for s_b, e_b, seg_ts in raw_segs:
            if isinstance(seg_ts, str):
                seg_ts = TimeSignature.parse(seg_ts)
            nominal_metre_segments.append((int(s_b), int(e_b), seg_ts))

    raw_key_segs = meta.get("key_segments")
    key_segments: Optional[List[Tuple[int, int, int, str]]] = (
        [(int(s_b), int(e_b), int(kf), str(km)) for s_b, e_b, kf, km in raw_key_segs]
        if raw_key_segs
        else None
    )

    raw_tempo_segs = meta.get("tempo_segments")
    tempo_segments: Optional[List[Tuple[int, int, float]]] = (
        [(int(s_b), int(e_b), float(bpm)) for s_b, e_b, bpm in raw_tempo_segs]
        if raw_tempo_segs
        else None
    )

    min_bars = max(1, int(config.min_bars))
    need_detect = last_m >= 2 * min_bars and bool(result.notes)

    tempo_by_measure = (
        _resolve_tempo_by_measure(
            result,
            layout,
            [(m, m) for m in range(first_m, last_m + 1)],
            tempo_segments,
        )
        if need_detect
        else {}
    )

    boundary_beats: Dict[int, float] = {}
    if last_m >= first_m:
        if grid_v2_obj is not None and hasattr(grid_v2_obj, "quarter_to_beat"):
            for m in range(first_m, last_m + 1):
                boundary_beats[m] = float(
                    grid_v2_obj.quarter_to_beat(layout.starts[m] / float(DIVISIONS_PER_QUARTER))
                )
            boundary_beats[last_m + 1] = float(
                grid_v2_obj.quarter_to_beat(layout.total_divs / float(DIVISIONS_PER_QUARTER))
            )
        else:
            first_qpb = max(
                0.0625,
                float(layout.grid_qpb_for(0) if first_m == 1 else layout.grid_qpb_for(first_m)),
            )
            cur_beat = (layout.starts[first_m] / float(DIVISIONS_PER_QUARTER)) / first_qpb
            boundary_beats[first_m] = cur_beat
            for m in range(first_m, last_m + 1):
                qpb = max(0.0625, float(layout.grid_qpb_for(m)))
                cur_beat += (layout.length(m) / float(DIVISIONS_PER_QUARTER)) / qpb
                boundary_beats[m + 1] = cur_beat

    bars: List[Tuple[Any, ...]] = []
    for m in range(first_m, last_m + 1):
        start_sec = _beat_to_sec_for_grid(grid, boundary_beats[m])
        end_sec = _beat_to_sec_for_grid(grid, boundary_beats[m + 1])
        ts_m = layout.time_sigs[m]
        qpb_m = float(layout.tempo_qpb_for(m))
        if need_detect and m >= 1:
            raw_tempo_m = float(max(5.0, min(1200.0, tempo_by_measure[m])))
            nom_ts_m = _time_sig_for_bar(m - 1, grid.time_signature, nominal_metre_segments)
            kf_m, km_m = _key_for_bar(m - 1, result.key_fifths, result.key_mode, key_segments)
            beat_unit, dotted = _metronome_beat_unit(ts_m, qpb_m)
            sound_tempo = _format_sound_tempo(raw_tempo_m, qpb_m)
        else:
            raw_tempo_m = 120.0
            nom_ts_m = ts_m
            kf_m, km_m = int(result.key_fifths), str(result.key_mode)
            beat_unit, dotted = None, None
            sound_tempo = None
        bars.append(
            (
                m,
                start_sec,
                end_sec,
                int(ts_m.numerator),
                int(ts_m.denominator),
                int(nom_ts_m.numerator),
                int(nom_ts_m.denominator),
                qpb_m,
                int(kf_m),
                str(km_m),
                raw_tempo_m,
                beat_unit,
                dotted,
                sound_tempo,
            )
        )

    return _native.detect_repeat_sections(
        result.notes,
        layout,
        bars,
        config=config,
        arpeggiate_by_index=arpeggiate_by_index,
        max_bar_vel_diff=None if max_bar_vel_diff is None else float(max_bar_vel_diff),
    )

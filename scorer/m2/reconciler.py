"""Thin Python wrappers over `scorer._native` for global bounded semi-Markov beat & metre reconciliation.

All deterministic DP decoding, bar-level written-TS resolution, opening-phase parity detection,
lock validation/interval arithmetic, top-K hypothesis generation, and opening-beat prepending
are implemented in Rust (`crates/score-rhythm`) and exposed through `scorer._native`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scorer import _native

from ..types import NoteEvent
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from .vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    IBI_BIN_CENTERS_SEC,
    IBI_BINS_PER_OCTAVE,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    PULSE_GROUPING_NAMES,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_DEFAULT_GROUPING,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    ibi_sec_to_bin,
    written_ts_quarters_per_beat,
)

TAIL_STOP_SILENT_MASS: float = 0.35
TAIL_STOP_BONUS_PER_SEC: float = 2.80
TAIL_STOP_MISS_WEIGHT: float = 3.50
TAIL_SCAN_LOOKBACK_SEC: float = 10.0

DP_GROUPINGS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7)

MIN_IBI_FRAMES: int = 8
MAX_IBI_FRAMES: int = 125
MAX_FERMATA_FRAMES: int = 250
COARSE_BRIDGE_BLOCK: int = 16

_THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class ReconcilerConfig:
    max_candidates_per_5min: int = 2500
    candidate_block_size: int = 4
    beam_width: int = 32
    ibi_weight: float = 0.65
    grouping_weight: float = 0.80
    huber_weight: float = 0.50
    huber_delta_bins: float = 1.5
    fermata_cost: float = 4.5
    metre_change_cost: float = 60.0
    written_ts_change_cost: float = 18.0
    event_logodds_scale: float = 1.0
    downbeat_bonus: float = 0.0
    phase_weight: float = 0.80
    phase_resync_cost: float = 9.0
    tempo_band_min_bin: int = 0
    tempo_band_max_bin: int = NUM_IBI_BINS - 1
    global_phase_align: bool = True
    max_ibi_delta_bins: int = 5
    rubato_extra_cost: float = 1.0
    subbeat_weight: float = 0.35
    duration_normalize: bool = False
    missed_beat_weight: float = 0.50
    anchor_tempo: bool = True
    anchor_max_drift_bins: int = 1
    anchor_barline_drift_bins: int = 2
    enable_dn_level_selector: bool = False
    dn_selector_ambig_thresh: float = 0.0


def _grid_from_native(raw: tuple) -> BeatGridV2:
    beats_sec, downbeat_indices, seg_tups, pickup_beats, tempo_bpm_median, beat_confs, lock_tups, debug_dict = raw
    return BeatGridV2(
        beats_sec=list(beats_sec),
        downbeat_indices=list(downbeat_indices),
        metre_segments=[MetreSegment(*st) for st in seg_tups],
        pickup_beats=int(pickup_beats),
        tempo_bpm_median=float(tempo_bpm_median),
        beat_confidences=list(beat_confs),
        locks=[
            UserOverrideLock(kind=str(k), time_sec=float(t0), end_time_sec=t1, value=v)
            for (k, t0, t1, v) in lock_tups
        ],
        debug=dict(debug_dict),
    )


def _select_candidates(
    event_probs: np.ndarray,
    subframe: np.ndarray,
    *,
    max_candidates: int,
    locked_frames: Sequence[int],
    block_size: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select bounded beat candidate frame indices (sorted) and exact continuous timestamps."""
    return _native.rhythm_select_candidates(
        np.ascontiguousarray(event_probs),
        np.ascontiguousarray(subframe),
        int(max_candidates),
        [int(x) for x in locked_frames],
        int(block_size),
    )


def _resolve_written_ts_per_segment(
    beats_sec: Sequence[float],
    downbeat_indices: Sequence[int],
    bar_groupings: Sequence[int],
    written_ts_logits: np.ndarray,
    locks: Sequence[UserOverrideLock],
    cfg: ReconcilerConfig,
    *,
    n_frames: Optional[int] = None,
) -> List[MetreSegment]:
    """Resolve exact written TS (`2/2` vs `2/4`, `12/16` vs `12/8`) via bar-level Viterbi per segment."""
    seg_tups = _native.rhythm_resolve_written_ts_per_segment(
        [float(x) for x in beats_sec],
        [int(i) for i in downbeat_indices],
        [int(g) for g in bar_groupings],
        np.ascontiguousarray(written_ts_logits),
        list(locks),
        cfg,
        n_frames,
    )
    return [MetreSegment(*st) for st in seg_tups]


def _subtract_intervals(
    lo: float, hi: float, blocked: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    """Return disjoint sub-intervals of `[lo, hi)` outside every `[b0, b1)` in `blocked`."""
    return list(
        _native.rhythm_subtract_intervals(
            float(lo),
            float(hi),
            [(float(a), float(b)) for a, b in blocked],
        )
    )


def _parse_user_locks(
    locks: Sequence[UserOverrideLock],
    n_frames: int,
    *,
    n_wts_classes: Optional[int] = None,
) -> Tuple[
    Dict[int, float],
    Dict[int, float],
    List[Tuple[int, int, int]],
    List[Tuple[int, int, float]],
]:
    return _native.rhythm_parse_user_locks(list(locks), int(n_frames), n_wts_classes)


def reconcile_beats_semi_markov(
    emissions: Dict[str, np.ndarray],
    *,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
) -> BeatGridV2:
    """Decode globally consistent beats, downbeats, and multi-metre segments from Model 1 emissions."""
    raw = _native.rhythm_reconcile_beats_semi_markov(
        emissions,
        list(locks),
        config,
        ibi_prior,
    )
    return _grid_from_native(raw)


_ORIG_RECONCILE_BEATS_SEMI_MARKOV = reconcile_beats_semi_markov


def score_beatgrid_under_emissions(
    grid: BeatGridV2,
    emissions: Dict[str, np.ndarray],
    config: ReconcilerConfig = ReconcilerConfig(),
    *,
    ibi_prior: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Evaluate ANY `BeatGridV2` under the exact unconstrained DP + written-TS objective."""
    sc_tot, sc_pb = _native.rhythm_score_beatgrid_under_emissions(
        grid,
        emissions,
        config,
        ibi_prior,
    )
    return float(sc_tot), float(sc_pb)


def _is_distinct_grid(cand: BeatGridV2, existing: Sequence[BeatGridV2]) -> bool:
    """Return True iff `cand` differs meaningfully in tempo octave, grouping, written TS, barlines, or opening phase."""
    return bool(_native.rhythm_is_distinct_grid(cand, list(existing)))


def _respects_user_locks(
    grid: BeatGridV2,
    locks: Sequence[UserOverrideLock],
    *,
    emissions: Optional[Mapping[str, np.ndarray]] = None,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
) -> bool:
    """Return True iff `grid` satisfies all user beat, downbeat, grouping, written_ts, and tempo_scale locks."""
    return bool(
        _native.rhythm_respects_user_locks(
            grid,
            list(locks),
            dict(emissions) if emissions is not None else None,
            reference_grid,
            bool(require_tempo_evidence),
        )
    )


def _analyze_opening_phase_context(
    primary: BeatGridV2,
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]],
    locks: Sequence[UserOverrideLock],
) -> Optional[Tuple[BeatGridV2, float, float, float, float, bool]]:
    """Evaluate local opening beat-phase ambiguity without triggering on clear openings or locked bars."""
    res = _native.rhythm_analyze_opening_phase_context(
        primary,
        emissions,
        notes,
        list(locks),
    )
    if res is None:
        return None
    raw_open, ibi0, m_lo, m_pon, m_cos, skipped = res
    return _grid_from_native(raw_open), float(ibi0), float(m_lo), float(m_pon), float(m_cos), bool(skipped)


def _build_opening_phase_half_shift_candidate(
    primary: BeatGridV2,
    open_ref: BeatGridV2,
    ibi0: float,
    emissions: Dict[str, np.ndarray],
    locks: Sequence[UserOverrideLock],
    config: ReconcilerConfig,
    run_candidate_fn: Callable[[Sequence[UserOverrideLock], ReconcilerConfig, str], Optional[BeatGridV2]],
) -> Optional[BeatGridV2]:
    """Build a same-tempo opposite half-beat opening phase hypothesis via DP anchor locks."""
    anchor_seqs = _native.rhythm_opening_phase_anchor_sequences(
        open_ref,
        float(ibi0),
        emissions,
        list(locks),
        config,
    )
    for count, lock_tups in anchor_seqs:
        cand_locks = [
            UserOverrideLock(kind=str(k), time_sec=float(t0), end_time_sec=t1, value=v)
            for (k, t0, t1, v) in lock_tups
        ]
        g = run_candidate_fn(cand_locks, config, "opening_phase_half_shift")
        if g is None:
            continue
        if _native.rhythm_accepts_opening_phase_half_shift(
            primary,
            open_ref,
            float(ibi0),
            g,
            list(locks),
            int(count),
        ):
            return g
    return None


def _run_reconcile_candidate(
    emissions: Dict[str, np.ndarray],
    locks: Sequence[UserOverrideLock],
    cand_locks: Sequence[UserOverrideLock],
    cand_cfg: ReconcilerConfig,
    kind: str,
    ibi_prior: Optional[np.ndarray],
    *,
    score_config: Optional[ReconcilerConfig] = None,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
) -> Optional[BeatGridV2]:
    try:
        g = reconcile_beats_semi_markov(
            emissions,
            locks=cand_locks,
            config=cand_cfg,
            ibi_prior=ibi_prior,
        )
    except ValueError:
        return None
    if len(g.beats_sec) < 2:
        return None
    g.locks = list(locks)
    if locks and not _respects_user_locks(
        g,
        locks,
        emissions=emissions,
        reference_grid=reference_grid,
        require_tempo_evidence=require_tempo_evidence,
    ):
        return None
    g.debug["hypothesis_kind"] = kind  # type: ignore[assignment]
    sc_cfg = score_config if score_config is not None else cand_cfg
    comp_tot, comp_pb = score_beatgrid_under_emissions(g, emissions, sc_cfg, ibi_prior=ibi_prior)
    g.debug["comparable_dp_score"] = comp_tot
    g.debug["comparable_dp_score_per_beat"] = comp_pb
    return g


def reconcile_beats_with_opening_parity(
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]] = None,
    *,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
) -> List[BeatGridV2]:
    """Run primary DP and conditionally add only the opening-phase opposite-parity candidate."""
    if reconcile_beats_semi_markov is _ORIG_RECONCILE_BEATS_SEMI_MARKOV:
        raw_list = _native.rhythm_reconcile_beats_with_opening_parity(
            emissions,
            notes,
            list(locks),
            config,
            ibi_prior,
        )
        return [_grid_from_native(r) for r in raw_list]

    primary = reconcile_beats_semi_markov(
        emissions,
        locks=locks,
        config=config,
        ibi_prior=ibi_prior,
    )
    primary.debug["hypothesis_kind"] = "primary"  # type: ignore[assignment]
    comp_tot, comp_pb = score_beatgrid_under_emissions(primary, emissions, config, ibi_prior=ibi_prior)
    primary.debug["comparable_dp_score"] = comp_tot
    primary.debug["comparable_dp_score_per_beat"] = comp_pb
    if len(primary.beats_sec) < 2:
        return [primary]

    phase_ctx = _analyze_opening_phase_context(primary, emissions, notes, locks)
    if phase_ctx is None:
        return [primary]

    open_ref, ibi0, _m_lo, _m_pon, _m_cos, _skipped = phase_ctx

    def _run_cand(
        cand_locks: Sequence[UserOverrideLock],
        cand_cfg: ReconcilerConfig,
        kind: str,
    ) -> Optional[BeatGridV2]:
        return _run_reconcile_candidate(
            emissions,
            locks,
            cand_locks,
            cand_cfg,
            kind,
            ibi_prior,
        )

    p_grid = _build_opening_phase_half_shift_candidate(
        primary,
        open_ref,
        ibi0,
        emissions,
        locks,
        config,
        _run_cand,
    )
    if p_grid is not None:
        return [primary, p_grid]
    return [primary]


def reconcile_beats_topk(
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]] = None,
    *,
    k: int = 4,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
    gate_by_ambiguity: bool = True,
) -> List[BeatGridV2]:
    """Generate up to `k` genuinely distinct `BeatGridV2` hypotheses lazily (always honoring `locks`)."""
    raw_list, stats = _native.rhythm_reconcile_beats_topk(
        emissions,
        notes,
        int(k),
        list(locks),
        config,
        ibi_prior,
        bool(gate_by_ambiguity),
    )
    _THREAD_LOCAL.last_topk_stats = dict(stats)
    return [_grid_from_native(r) for r in raw_list]


def get_last_topk_dp_stats() -> Dict[str, int]:
    """Return DP invocation counts from the most recent `reconcile_beats_topk` call on this thread."""
    return dict(getattr(_THREAD_LOCAL, "last_topk_stats", {}))


def prepend_opening_beats_for_notes(
    grid: BeatGridV2,
    notes: Sequence[NoteEvent],
    *,
    locks: Sequence[UserOverrideLock] = (),
    trigger_tol_beats: float = 0.25,
    min_trigger_sec: float = 0.15,
    stop_tol_beats: float = 0.08,
    max_prepend: int = 8,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
) -> BeatGridV2:
    """Backward-extrapolate opening beat(s) when real opening attacks precede `grid.beats_sec[0]`."""
    if not notes or len(grid.beats_sec) < 2:
        return grid
    raw = _native.rhythm_prepend_opening_beats_for_notes(
        grid,
        notes,
        list(locks),
        float(trigger_tol_beats),
        float(min_trigger_sec),
        float(stop_tol_beats),
        int(max_prepend),
        reference_grid,
        bool(require_tempo_evidence),
    )
    out = _grid_from_native(raw)
    if grid.debug:
        merged_debug = dict(grid.debug)
        merged_debug.update(out.debug)
        object.__setattr__(out, "debug", merged_debug)
    return out

"""Structured Pass-1 & Pass-2 decoders and Top-K grid parsimony scorer for Model 2 v0.1.0.

All deterministic DP, Viterbi, duration candidate, voice beam, coupled decode, pitch spelling,
and parsimony metric computations are implemented in Rust (`crates/score-decode`) and exposed
via `scorer._native`. Only the thin JAX `_predict_pass1_batch` neural bridge remains in Python.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from .. import _native
from ..types import NoteEvent, PedalInterval, QuantizedNote
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from .model2_nnx import NoteRefinerPass1NNX, TwoPassNoteRefinerNNX
from .vocab import (
    DURATION_QUARTERS_VOCAB,
    NUM_DURATION_CLASSES,
    ONSET_OFFSET_BEATS,
)

# ---------------------------------------------------------------------------
# Precomputed tables & constants backed by Rust (`score-decode`)
# ---------------------------------------------------------------------------
_N_OFFSET_CLASSES: int = len(ONSET_OFFSET_BEATS)  # 27
_BINARY_MODE_PEN, _TERNARY_MODE_PEN, _EXTREME_SUBDIV_MASK = _native.m2_onset_mode_tables()
_VALID_SPELLING_MASK: np.ndarray = _native.m2_valid_spelling_mask()

_VOICE_TIE_EPS: float = 1e-12
_DUR_24_TUPLE: Tuple[float, ...] = tuple(
    float(x) for x in DURATION_QUARTERS_VOCAB[: NUM_DURATION_CLASSES - 1]
)

_CHORD_PARTITIONS_CACHE_MAXSIZE: int = 4096
_CHORD_PARTITIONS_CACHE: "OrderedDict[Tuple[int, bool], Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]]" = OrderedDict()
_CHORD_META_CACHE: "OrderedDict[Tuple[int, bool], Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, int, int], ...]]]" = OrderedDict()


def _seq_mean_f64(values: Sequence[float]) -> float:
    """Compute arithmetic mean via explicit left-to-right float64 accumulation."""
    return float(_native.m2_seq_mean_f64(values))


def _softmax_masked_rows(scores: np.ndarray, grace_mask: np.ndarray) -> np.ndarray:
    """Compute bounded row-wise softmax over finite (`> -1e8`) entries; zero on grace/empty rows."""
    return _native.m2_softmax_masked_rows(
        np.asarray(scores, dtype=np.float64),
        np.asarray(grace_mask, dtype=bool),
    )


def _grid_from_native(raw: tuple, *, debug: Optional[Dict[str, Any]] = None) -> BeatGridV2:
    beats_sec, downbeat_indices, seg_tups, pickup_beats, tempo_bpm_median, beat_confs, lock_tups, debug_dict = raw
    merged_debug = dict(debug_dict) if debug is None else dict(debug)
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
        debug=merged_debug,
    )


# ---------------------------------------------------------------------------
# Vectorized Grid Coordinate Extraction (shared by decoder & trainer)
# ---------------------------------------------------------------------------
def extract_note_grid_inputs(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-note BeatGrid v2 conditioning arrays aligned with `notes`."""
    del pedals, offset_semantics
    return _native.m2_extract_note_grid_inputs(notes, grid._ensure_native())


# ---------------------------------------------------------------------------
# 1. Chord-Clustered Onset Decoding + Beat-Subdivision Consistency DP
# ---------------------------------------------------------------------------
def decode_onsets_structured(
    notes: Sequence[NoteEvent],
    b_pos: np.ndarray,
    onset_logits: np.ndarray,
    grid: BeatGridV2,
    *,
    chord_window_sec: float = 0.035,
    max_step_sec: float = 0.025,
    grace_detach_prob: float = 0.65,
    mode_switch_pen: float = 0.35,
    allow_negative_lead: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Decode quantized onsets with simultaneous-attack chord pooling and binary/ternary beat DP."""
    return _native.m2_decode_onsets_structured(
        notes,
        np.asarray(b_pos, dtype=np.float64),
        np.asarray(onset_logits, dtype=np.float64),
        grid._ensure_native(),
        chord_window_sec=float(chord_window_sec),
        max_step_sec=float(max_step_sec),
        grace_detach_prob=float(grace_detach_prob),
        mode_switch_pen=float(mode_switch_pen),
        allow_negative_lead=bool(allow_negative_lead),
    )


def resolve_negative_lead_effective_grid(
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    is_grace: np.ndarray,
    beat_modes: Dict[int, str],
    *,
    tempo_reference_grid: Optional[BeatGridV2] = None,
) -> Tuple[BeatGridV2, np.ndarray, Dict[int, str], int]:
    """Prepend opening beat(s) when Pass 1 decodes negative-lead onsets and locks allow."""
    raw_grid, out_onsets, out_modes, lead_shift = _native.m2_resolve_negative_lead_effective_grid(
        grid._ensure_native(),
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(is_grace, dtype=bool),
        {int(k): str(v) for k, v in beat_modes.items()},
        tempo_reference_grid=(
            None if tempo_reference_grid is None else tempo_reference_grid._ensure_native()
        ),
    )
    eff_grid = grid if lead_shift == 0 else _grid_from_native(raw_grid, debug=dict(grid.debug))
    return eff_grid, out_onsets, out_modes, int(lead_shift)


# ---------------------------------------------------------------------------
# 2. Viterbi Physical Hand-Span Hybrid Staff Decoding
# ---------------------------------------------------------------------------
def decode_staves_viterbi(
    notes: Sequence[NoteEvent],
    onset_beats: np.ndarray,
    staff_logits: np.ndarray,
) -> np.ndarray:
    """Slice-level Viterbi staff decoder combining neural `staff_logits` with physical hand-span & crossing costs."""
    return _native.m2_decode_staves_viterbi(
        notes,
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(staff_logits, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 3. Structured & Coupled Duration Decoding (duration_logits + duration_log_q)
# ---------------------------------------------------------------------------
def compute_duration_candidates(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    *,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    reg_weight: float = 0.0,
    reg_sigma: float = 0.35,
    top_k: int = 4,
) -> Dict[str, np.ndarray]:
    """Compute base neural + same-pitch-capped duration scores, posteriors & top-K candidates per note."""
    return _native.m2_compute_duration_candidates(
        notes,
        grid._ensure_native(),
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(duration_logits, dtype=np.float64),
        np.asarray(duration_log_q, dtype=np.float64),
        np.asarray(is_grace, dtype=bool),
        pedals=pedals,
        offset_semantics=float(offset_semantics),
        reg_weight=float(reg_weight),
        reg_sigma=float(reg_sigma),
        top_k=int(top_k),
    )


def _compute_next_group_gaps(
    group_keys: np.ndarray,
    ob_key: np.ndarray,
    onset_q: np.ndarray,
    on_sec: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each unique value in `group_keys`, compute `(next_q, next_sec)` to next distinct principal `ob_key`."""
    return _native.m2_compute_next_group_gaps(
        np.asarray(group_keys, dtype=np.int64),
        np.asarray(ob_key, dtype=np.int64),
        np.asarray(onset_q, dtype=np.float64),
        np.asarray(on_sec, dtype=np.float64),
        ignore_mask=(None if ignore_mask is None else np.asarray(ignore_mask, dtype=bool)),
    )


def refine_durations_by_voice_lane(
    cand_info: Dict[str, np.ndarray],
    staff_ids: np.ndarray,
    voice_ids: np.ndarray,
    *,
    lane_next_onset_bonus: float = 2.20,
    pedal_lane_next_onset_bonus: Optional[float] = 2.90,
    bar_fill_bonus: float = 0.50,
    lane_overlap_pen: float = 1.40,
    chord_dur_pool_w: float = 0.0,
    staccato_frac: float = 0.25,
    max_lane_match_q: float = 8.05,
    restrict_to_top_k: bool = True,
    pedal_only_lane: bool = False,
    return_scores: bool = False,
) -> Union[
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Re-score duration candidates against the assigned `(staff, voice)` lane's next onset & barline."""
    return _native.m2_refine_durations_by_voice_lane(
        cand_info,
        np.asarray(staff_ids, dtype=np.int64),
        np.asarray(voice_ids, dtype=np.int64),
        lane_next_onset_bonus=float(lane_next_onset_bonus),
        pedal_lane_next_onset_bonus=(
            None if pedal_lane_next_onset_bonus is None else float(pedal_lane_next_onset_bonus)
        ),
        bar_fill_bonus=float(bar_fill_bonus),
        lane_overlap_pen=float(lane_overlap_pen),
        chord_dur_pool_w=float(chord_dur_pool_w),
        staccato_frac=float(staccato_frac),
        max_lane_match_q=float(max_lane_match_q),
        restrict_to_top_k=bool(restrict_to_top_k),
        pedal_only_lane=bool(pedal_only_lane),
        return_scores=bool(return_scores),
    )


def decode_durations_structured(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    staff_ids: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    *,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    reg_weight: float = 0.0,
    reg_sigma: float = 0.35,
    next_onset_bonus: float = 0.32,
    bar_fill_bonus: float = 0.22,
    voice_ids: Optional[np.ndarray] = None,
    lane_overlap_pen: float = 0.0,
    chord_dur_pool_w: float = 0.0,
    restrict_to_top_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse `duration_logits` + `duration_log_q` with same-pitch cap and pedal-aware next-onset / bar-fill bonuses."""
    return _native.m2_decode_durations_structured(
        notes,
        grid._ensure_native(),
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(staff_ids, dtype=np.int64),
        np.asarray(duration_logits, dtype=np.float64),
        np.asarray(duration_log_q, dtype=np.float64),
        np.asarray(is_grace, dtype=bool),
        pedals=pedals,
        offset_semantics=float(offset_semantics),
        reg_weight=float(reg_weight),
        reg_sigma=float(reg_sigma),
        next_onset_bonus=float(next_onset_bonus),
        bar_fill_bonus=float(bar_fill_bonus),
        voice_ids=(None if voice_ids is None else np.asarray(voice_ids, dtype=np.int64)),
        lane_overlap_pen=float(lane_overlap_pen),
        chord_dur_pool_w=float(chord_dur_pool_w),
        restrict_to_top_k=bool(restrict_to_top_k),
    )


# ---------------------------------------------------------------------------
# 4. Fast 3-Lane Per-Staff Beam Voice Assignment (34-class & 514-class logits)
# ---------------------------------------------------------------------------
def _unpack_voice_logits_to_lag_probs(
    voice_logits: np.ndarray,
    n: int,
    *,
    full_window_pointer: Optional[bool] = None,
    staff_ids: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw `(N, 34)` or `(N, 514)` / `(N, W+2)` voice logits to `(lag_logp, spec_logp)`."""
    return _native.m2_unpack_voice_logits_to_lag_probs(
        np.asarray(voice_logits, dtype=np.float64),
        int(n),
        full_window_pointer=full_window_pointer,
        staff_ids=(None if staff_ids is None else np.asarray(staff_ids, dtype=np.int32)),
    )


def _get_static_chord_partitions(
    k_len: int,
    use_lane3: bool,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    key = (int(k_len), bool(use_lane3))
    cached = _CHORD_PARTITIONS_CACHE.get(key)
    if cached is not None:
        _CHORD_PARTITIONS_CACHE.move_to_end(key)
        return cached
    raw = _native.m2_static_chord_partitions(int(k_len), bool(use_lane3))
    res = tuple((tuple(c1), tuple(c2), tuple(c3)) for c1, c2, c3 in raw)
    _CHORD_PARTITIONS_CACHE[key] = res
    if len(_CHORD_PARTITIONS_CACHE) > _CHORD_PARTITIONS_CACHE_MAXSIZE:
        _CHORD_PARTITIONS_CACHE.popitem(last=False)
    return res


def _build_partition_meta(
    cands_seq: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]],
) -> Tuple[
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, int, int], ...],
]:
    """Index unique non-empty subsets `(g1, g2, g3)` across candidate partitions for O(U) lane scoring."""
    raw_cands = [(list(c1), list(c2), list(c3)) for c1, c2, c3 in cands_seq]
    uniq_list, used_tup, parts_list = _native.m2_build_partition_meta(raw_cands)
    return (
        tuple(tuple(u) for u in uniq_list),
        (tuple(used_tup[0]), tuple(used_tup[1]), tuple(used_tup[2])),
        tuple((int(a), int(b), int(c)) for a, b, c in parts_list),
    )


def _get_static_chord_partition_meta(
    k_len: int,
    use_lane3: bool,
) -> Tuple[
    Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, int, int], ...],
]:
    cands_seq = _get_static_chord_partitions(k_len, use_lane3)
    key = (int(k_len), bool(use_lane3))
    meta = _CHORD_META_CACHE.get(key)
    if meta is not None:
        _CHORD_META_CACHE.move_to_end(key)
    else:
        meta = _build_partition_meta(cands_seq)
        _CHORD_META_CACHE[key] = meta
        if len(_CHORD_META_CACHE) > _CHORD_PARTITIONS_CACHE_MAXSIZE:
            _CHORD_META_CACHE.popitem(last=False)
    return cands_seq, meta[0], meta[1], meta[2]


def _prepare_voice_edge_tables(
    n: int,
    staves: Sequence[int],
    acc_v_spec: Optional[np.ndarray],
    voice_lookback_logp: Optional[np.ndarray],
    voice_logits: Optional[np.ndarray],
    full_window_pointer: Optional[bool],
) -> Tuple[
    Optional[List[List[float]]],
    Optional[memoryview],
    int,
    List[float],
    List[float],
    List[float],
]:
    vp_arr, lb, nv_lps, cm_lps, cm_probs = _native.m2_prepare_voice_edge_tables(
        int(n),
        np.asarray(staves, dtype=np.int32),
        acc_v_spec=(None if acc_v_spec is None else np.asarray(acc_v_spec, dtype=np.float64)),
        voice_lookback_logp=(
            None if voice_lookback_logp is None else np.asarray(voice_lookback_logp, dtype=np.float32)
        ),
        voice_logits=(None if voice_logits is None else np.asarray(voice_logits, dtype=np.float64)),
        full_window_pointer=full_window_pointer,
    )
    vp_rows: Optional[List[List[float]]] = None
    vp_mv: Optional[memoryview] = None
    if vp_arr is not None:
        if n * lb <= 500_000:
            vp_rows = vp_arr.astype(np.float64).tolist()
        else:
            vp_mv = memoryview(vp_arr)
    return vp_rows, vp_mv, int(lb), nv_lps, cm_lps, cm_probs


def assign_voices_structured(
    qnotes: List[QuantizedNote],
    edge_sum: Optional[Dict[Tuple[int, int], float]] = None,
    edge_w: Optional[Dict[Tuple[int, int], float]] = None,
    acc_v_spec: Optional[np.ndarray] = None,
    *,
    voice_lookback_logp: Optional[np.ndarray] = None,
    voice_logits: Optional[np.ndarray] = None,
    full_window_pointer: Optional[bool] = None,
    beam_width: int = 8,
    max_voices_per_staff: int = 3,
    open_voice3_penalty: float = 1.35,
    l3_idle_pen: float = 0.25,
    l3_homophony_pen: float = 0.40,
    dur_probs: Optional[np.ndarray] = None,
    _precomputed_voice_tables: Optional[
        Tuple[Optional[List[List[float]]], Optional[Any], int, List[float], List[float], List[float]]
    ] = None,
    _active_staves: Tuple[int, ...] = (1, 2),
) -> None:
    """Assign up to 3 voice lanes per staff (`{1, 2, 3}`) via fast per-staff beam search."""
    _native.m2_assign_voices_structured(
        qnotes,
        edge_sum=edge_sum,
        edge_w=edge_w,
        acc_v_spec=(None if acc_v_spec is None else np.asarray(acc_v_spec, dtype=np.float64)),
        voice_lookback_logp=(
            None if voice_lookback_logp is None else np.asarray(voice_lookback_logp, dtype=np.float32)
        ),
        voice_logits=(None if voice_logits is None else np.asarray(voice_logits, dtype=np.float64)),
        full_window_pointer=full_window_pointer,
        beam_width=int(beam_width),
        max_voices_per_staff=int(max_voices_per_staff),
        open_voice3_penalty=float(open_voice3_penalty),
        l3_idle_pen=float(l3_idle_pen),
        l3_homophony_pen=float(l3_homophony_pen),
        dur_probs=(None if dur_probs is None else np.asarray(dur_probs, dtype=np.float64)),
        precomputed_voice_tables=_precomputed_voice_tables,
        active_staves=[int(s) for s in _active_staves],
    )


_ORIG_ASSIGN_VOICES_STRUCTURED = assign_voices_structured


def decode_durations_and_voices_coupled(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    staff_ids: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    qnotes: List[QuantizedNote],
    *,
    acc_v_spec: Optional[np.ndarray] = None,
    voice_lookback_logp: Optional[np.ndarray] = None,
    voice_logits: Optional[np.ndarray] = None,
    full_window_pointer: Optional[bool] = None,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    top_k: int = 4,
    reg_weight: float = 0.0,
    reg_sigma: float = 0.35,
    lane_next_onset_bonus: float = 2.20,
    pedal_lane_next_onset_bonus: Optional[float] = 2.90,
    bar_fill_bonus: float = 0.50,
    lane_overlap_pen: float = 1.40,
    chord_dur_pool_w: float = 0.0,
    max_lane_match_q: float = 8.05,
    restrict_to_top_k: bool = True,
    pedal_only_lane: bool = False,
    max_voices_per_staff: int = 3,
    open_voice3_penalty: float = 1.35,
    l3_homophony_pen: float = 0.40,
    beam_width: int = 8,
    second_voice_pass: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coupled Voice-Duration Pedal Decoding: top-K durations -> 3-lane voice beam -> lane-aware duration refinement."""
    voice_hook = (
        None
        if assign_voices_structured is _ORIG_ASSIGN_VOICES_STRUCTURED
        else assign_voices_structured
    )
    return _native.m2_decode_durations_and_voices_coupled(
        notes,
        grid._ensure_native(),
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(staff_ids, dtype=np.int64),
        np.asarray(duration_logits, dtype=np.float64),
        np.asarray(duration_log_q, dtype=np.float64),
        np.asarray(is_grace, dtype=bool),
        qnotes,
        acc_v_spec=(None if acc_v_spec is None else np.asarray(acc_v_spec, dtype=np.float64)),
        voice_lookback_logp=(
            None if voice_lookback_logp is None else np.asarray(voice_lookback_logp, dtype=np.float32)
        ),
        voice_logits=(None if voice_logits is None else np.asarray(voice_logits, dtype=np.float64)),
        full_window_pointer=full_window_pointer,
        pedals=pedals,
        offset_semantics=float(offset_semantics),
        top_k=int(top_k),
        reg_weight=float(reg_weight),
        reg_sigma=float(reg_sigma),
        lane_next_onset_bonus=float(lane_next_onset_bonus),
        pedal_lane_next_onset_bonus=(
            None if pedal_lane_next_onset_bonus is None else float(pedal_lane_next_onset_bonus)
        ),
        bar_fill_bonus=float(bar_fill_bonus),
        lane_overlap_pen=float(lane_overlap_pen),
        chord_dur_pool_w=float(chord_dur_pool_w),
        max_lane_match_q=float(max_lane_match_q),
        restrict_to_top_k=bool(restrict_to_top_k),
        pedal_only_lane=bool(pedal_only_lane),
        max_voices_per_staff=int(max_voices_per_staff),
        open_voice3_penalty=float(open_voice3_penalty),
        l3_homophony_pen=float(l3_homophony_pen),
        beam_width=int(beam_width),
        second_voice_pass=bool(second_voice_pass),
        voice_hook=voice_hook,
    )


# ---------------------------------------------------------------------------
# 5. Neural Pitch Spelling Decoder (with hard |alter| <= 2 mask & ps13 fallback)
# ---------------------------------------------------------------------------
def decode_pitch_spelling_neural(
    pitches: Sequence[int],
    spelling_logits: Optional[np.ndarray] = None,
    *,
    key_fifths: int = 0,
    note_key_fifths: Optional[Sequence[int]] = None,
) -> List[Tuple[str, int, int]]:
    """Decode `(step, alter, octave)` from Pass-2 `spelling_logits (N, 7)` or fall back to `ps13`."""
    return _native.m2_decode_pitch_spelling_neural(
        np.asarray(pitches, dtype=np.int32),
        spelling_logits=(
            None if spelling_logits is None else np.asarray(spelling_logits, dtype=np.float64)
        ),
        key_fifths=int(key_fifths),
        note_key_fifths=(
            None if note_key_fifths is None else np.asarray(note_key_fifths, dtype=np.int32)
        ),
    )


# ---------------------------------------------------------------------------
# 6. Fast Pass-1 Grid Parsimony Scorer (for Track 3 Top-K Reranker)
# ---------------------------------------------------------------------------
@nnx.jit
def _predict_pass1_batch(
    p1_mod: NoteRefinerPass1NNX,
    x: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return p1_mod(x.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def score_grid_parsimony_with_pass1(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    pass1_model: NoteRefinerPass1NNX | TwoPassNoteRefinerNNX,
    *,
    offset_semantics: float = 0.0,
    batch_size: int = 16,
    max_windows: Optional[int] = None,
) -> Tuple[float, float, float, np.ndarray]:
    """Run Pass 1 on `notes` + `grid` and return `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)`."""
    if not notes:
        return 0.0, 0.0, 0.0, np.array([0.0, 1.0, 0.0], dtype=np.float32)

    p1_mod = pass1_model.pass1 if isinstance(pass1_model, TwoPassNoteRefinerNNX) else pass1_model

    def _predict_batch_bridge(
        xs_np: np.ndarray,
        ms_np: np.ndarray,
        real_n: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        out = _predict_pass1_batch(
            p1_mod,
            jnp.asarray(xs_np, dtype=jnp.float32),
            jnp.asarray(ms_np, dtype=jnp.float32),
        )
        on_np = np.ascontiguousarray(out["onset_logits"][:real_n], dtype=np.float32)
        sc_np = np.ascontiguousarray(out["scale_logits"][:real_n], dtype=np.float32)
        return on_np, sc_np

    return _native.m2_score_grid_parsimony_with_pass1(
        notes,
        pedals,
        grid._ensure_native(),
        _predict_batch_bridge,
        offset_semantics=float(offset_semantics),
        batch_size=int(batch_size),
        max_windows=(None if max_windows is None else int(max_windows)),
    )

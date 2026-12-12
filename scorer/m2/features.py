"""Symbolic feature & target encoders for Milestone 2 Models 1 (50 Hz frames) and 2 (512 notes)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .. import _native
from ..types import NoteEvent, PedalInterval, TimeSignature
from .vocab import (
    M1_CLUSTER_PERIODICITY_LAGS,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_WINDOW_FRAMES,
    M2_WINDOW_NOTES,
)

M2_NOTE_FEATURE_DIM: int = 64


def _compute_stream_ioi_and_bt(
    on_s: np.ndarray,
    vel_s: np.ndarray,
    num_frames: int,
    lo_w: np.ndarray,
    hi_w: np.ndarray,
    *,
    cluster_gap_sec: float = 0.038,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window local mean log-IOI and binary-vs-ternary salience for one note stream."""
    return _native.features_compute_stream_ioi_and_bt(
        np.ascontiguousarray(on_s, dtype=np.float64),
        np.ascontiguousarray(vel_s, dtype=np.float32),
        int(num_frames),
        np.ascontiguousarray(lo_w, dtype=np.int64),
        np.ascontiguousarray(hi_w, dtype=np.int64),
        cluster_gap_sec=float(cluster_gap_sec),
    )


def _compute_cluster_index_periodicity(
    g_t: np.ndarray,
    g_max_vel: np.ndarray,
    g_lo_pit: np.ndarray,
    next_ioi: np.ndarray,
    med_g_ioi: np.ndarray,
    frame_times: np.ndarray,
    num_lags: int = M1_CLUSTER_PERIODICITY_LAGS,
) -> np.ndarray:
    """Compute rubato-invariant onset-cluster-index periodicity (lags 1..num_lags) projected to 50 Hz frames."""
    return _native.features_compute_cluster_index_periodicity(
        np.ascontiguousarray(g_t, dtype=np.float64),
        np.ascontiguousarray(g_max_vel, dtype=np.float32),
        np.ascontiguousarray(g_lo_pit, dtype=np.float64),
        np.ascontiguousarray(next_ioi, dtype=np.float64),
        np.ascontiguousarray(med_g_ioi, dtype=np.float64),
        np.ascontiguousarray(frame_times, dtype=np.float64),
        num_lags=int(num_lags),
    )


def encode_piece_frames(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    offset_semantics: float = 0.0,
    has_pedal_channel: bool = True,
    total_duration_sec: Optional[float] = None,
    include_cluster_periodicity: bool = False,
) -> np.ndarray:
    """Encode a full piece of notes + pedals into a 50 Hz symbolic piano-roll tensor `[T, 272]` (or `[T, 284]`)."""
    return _native.features_encode_piece_frames(
        notes,
        pedals,
        offset_semantics=float(offset_semantics),
        has_pedal_channel=bool(has_pedal_channel),
        total_duration_sec=(None if total_duration_sec is None else float(total_duration_sec)),
        include_cluster_periodicity=bool(include_cluster_periodicity),
    )


def build_model1_targets(
    num_frames: int,
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    beat_types: Sequence[str],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    *,
    compute_ibi_soft: bool = True,
) -> Dict[str, np.ndarray]:
    """Build frame-level (50 Hz) and token-level (25 Hz) supervision targets for Model 1."""
    return _native.features_build_model1_targets(
        int(num_frames),
        beats_sec,
        downbeats_sec,
        [str(bt) for bt in beat_types],
        time_signatures,
        compute_ibi_soft=bool(compute_ibi_soft),
    )


def slice_model1_window(
    x_full: np.ndarray,
    targets_full: Optional[Dict[str, np.ndarray]],
    start_frame: int,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Slice a fixed-shape `[window_frames, 272]` window + `valid_mask[window_frames]` + aligned targets."""
    x_arr = np.ascontiguousarray(x_full, dtype=np.float32)
    return _native.features_slice_model1_window(
        x_arr,
        targets_full,
        int(start_frame),
        window_frames=int(window_frames),
    )


def extract_global_context_frames(
    x_full: np.ndarray,
    *,
    stride: int = M1_GLOBAL_STRIDE,
) -> np.ndarray:
    """Pool full-piece 50 Hz Model 1 frames `[T, 272]` into coarse `0.64 s` (`1.56 Hz`) tokens `[T_g, 64]`."""
    x_arr = np.ascontiguousarray(x_full, dtype=np.float32)
    return _native.features_extract_global_context_frames(x_arr, stride=int(stride))


def slice_model1_global_window(
    g_full: np.ndarray,
    local_start_frame: int,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
    global_tokens: int = M1_GLOBAL_TOKENS,
    global_stride: int = M1_GLOBAL_STRIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a fixed-shape `[global_tokens, 64]` global context window centered on `local_start_frame`."""
    g_arr = np.ascontiguousarray(g_full, dtype=np.float32)
    return _native.features_slice_model1_global_window(
        g_arr,
        int(local_start_frame),
        window_frames=int(window_frames),
        global_tokens=int(global_tokens),
        global_stride=int(global_stride),
    )


def encode_note_window_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beat_positions: Sequence[float],
    beat_in_bar: Sequence[float],
    local_ibis: Sequence[float],
    pulse_grouping_ids: Sequence[int],
    quarters_per_beat: Sequence[float],
    grid_confidence: Sequence[float],
    *,
    offset_semantics: float = 0.0,
    window_size: int = M2_WINDOW_NOTES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode up to `window_size` sorted notes into static `[window_size, 64]` FP16-safe features."""
    return _native.features_encode_note_window_features(
        notes,
        pedals,
        beat_positions,
        beat_in_bar,
        local_ibis,
        pulse_grouping_ids,
        quarters_per_beat,
        grid_confidence,
        offset_semantics=float(offset_semantics),
        window_size=int(window_size),
    )

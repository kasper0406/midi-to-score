"""Flax NNX Model 2 (Two-Pass Note Refiner) training, time-domain alignment, checkpointing, and inference."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import pickle
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from .. import _native
from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
from ..musicxml import estimate_tempo_segments
from ..pitch import (
    estimate_key_segments,
    estimate_key_signature,
    fix_simultaneous_augmented_unisons,
    key_fifths_for_notes,
    spell_pitches_ps13,
)
from ..quantize import simplify_pedals
from ..transcribe import AudioTranscriber, load_cached_transcription
from ..types import AsapPiece, NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult, TimeSignature
from .beat_metre_nnx import _load_cached_tx_any, _resolve_cached_transcription_path
from .beatgrid_v2 import BeatGridV2, MetreSegment
from .features import encode_note_window_features
from .m2_decode import (
    assign_voices_structured,
    decode_durations_and_voices_coupled,
    decode_durations_structured,
    decode_onsets_structured,
    decode_staves_viterbi,
    extract_note_grid_inputs,
    resolve_negative_lead_effective_grid,
)
from .model1_nnx import build_muon_optimizer, count_parameters
from .model2_nnx import (
    Model2Config,
    NoteRefinerPass1NNX,
    NoteRefinerPass2NNX,
    TwoPassNoteRefinerNNX,
    build_pass2_extra_features,
    compute_pass1_uncertainty_5,
)
from .pdmx_filter import compute_protected_works_fingerprint
from .synth import ScoreNote, synthesize_expressive_performance
from .train_model1 import load_pdmx_scores
from .vocab import (
    DOTTED_BINARY_DURATION_CLASSES,
    DURATION_LOG2_ARR,
    DURATION_QUARTERS_VOCAB,
    M2_PASS1_DIM,
    M2_PASS1_UNC_DIM,
    M2_PASS2_DIM,
    M2_PASS2_DIM_V3,
    M2_PASS2_DIM_V4,
    M2_PASS2_DIM_V5,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_PASS2_EXTRA_DIM_V5,
    M2_STRIDE_NOTES,
    M2_VOICE_LOGITS,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_OTTAVA_CLASSES,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
    ONSET_OFFSET_ARR,
    ONSET_OFFSET_BEATS,
    OTTAVA_LOCO,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    STEP_TO_ID,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    ottava_shift_to_class,
    spelling_step_to_alter_octave,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
    written_ts_quarters_per_beat,
)


# ---------------------------------------------------------------------------
# Vectorized Time-Domain Coordinate Converters (BeatGridV2 beat <-> seconds)
# ---------------------------------------------------------------------------
def beat_positions_to_sec(grid: BeatGridV2, beat_pos: np.ndarray | Sequence[float]) -> np.ndarray:
    """Exact vectorized piecewise-linear inverse of `BeatGridV2.sec_to_beat`."""
    bp = np.asarray(beat_pos, dtype=np.float64)
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    nb = len(beats)
    if nb == 0:
        return bp * (60.0 / max(float(grid.tempo_bpm_median), 1e-3))
    if nb == 1:
        return beats[0] + bp * (60.0 / max(float(grid.tempo_bpm_median), 1e-3))
    idx = np.clip(np.floor(bp).astype(np.int64), 0, nb - 2)
    frac = bp - idx
    out = beats[idx] + frac * (beats[idx + 1] - beats[idx])
    lo_m = bp <= 0.0
    if np.any(lo_m):
        dt0 = max(float(beats[1] - beats[0]), 1e-3)
        out[lo_m] = beats[0] + bp[lo_m] * dt0
    hi_m = bp >= (nb - 1)
    if np.any(hi_m):
        dtn = max(float(beats[-1] - beats[-2]), 1e-3)
        out[hi_m] = beats[-1] + (bp[hi_m] - (nb - 1)) * dtn
    return out


def sec_to_beat_positions(grid: BeatGridV2, t_sec: np.ndarray | Sequence[float]) -> np.ndarray:
    """Exact vectorized `BeatGridV2.sec_to_beat`."""
    ts = np.asarray(t_sec, dtype=np.float64)
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    nb = len(beats)
    if nb == 0:
        return ts * (max(float(grid.tempo_bpm_median), 1e-3) / 60.0)
    if nb == 1:
        ibi = 60.0 / max(float(grid.tempo_bpm_median), 1e-3)
        return (ts - beats[0]) / ibi
    idx = np.clip(np.searchsorted(beats, ts, side="right") - 1, 0, nb - 2)
    span = np.maximum(beats[idx + 1] - beats[idx], 1e-6)
    out = idx + (ts - beats[idx]) / span
    lo_m = ts <= beats[0]
    if np.any(lo_m):
        dt0 = max(float(beats[1] - beats[0]), 1e-3)
        out[lo_m] = (ts[lo_m] - beats[0]) / dt0
    hi_m = ts >= beats[-1]
    if np.any(hi_m):
        dtn = max(float(beats[-1] - beats[-2]), 1e-3)
        out[hi_m] = float(nb - 1) + (ts[hi_m] - beats[-1]) / dtn
    return out


def align_oracle_pulses_to_grid_time_domain(
    oracle_pulses: np.ndarray,
    oracle_grid: BeatGridV2,
    target_grid: BeatGridV2,
) -> np.ndarray:
    """Map oracle beat coordinates onto `target_grid` strictly in the time domain (zero quarter-rate drift)."""
    if target_grid is oracle_grid or not target_grid.beats_sec or not oracle_grid.beats_sec:
        return np.asarray(oracle_pulses, dtype=np.float64)
    target_sec = beat_positions_to_sec(oracle_grid, oracle_pulses)
    return sec_to_beat_positions(target_grid, target_sec)


def compute_grid_scale_relation(
    notes_win: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    oracle_grid: BeatGridV2,
    target_grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    return_local: bool = False,
) -> Union[Tuple[int, float], Tuple[int, float, np.ndarray, np.ndarray]]:
    """Compute `(scale_tgt, dur_scale_factor)` (and optional per-note local scales & ambiguity mask)."""
    n_w = len(notes_win)
    if target_grid is oracle_grid or n_w == 0 or not oracle_grid.beats_sec or not target_grid.beats_sec:
        if return_local:
            return 1, 1.0, np.ones(n_w, dtype=np.float64), np.ones(n_w, dtype=bool)
        return 1, 1.0

    _, _, ora_ibi, _, ora_qpb, _ = extract_note_grid_inputs(notes_win, pedals, oracle_grid, offset_semantics=offset_semantics)
    _, _, grd_ibi, _, grd_qpb, _ = extract_note_grid_inputs(notes_win, pedals, target_grid, offset_semantics=offset_semantics)

    ora_rate = np.maximum(0.05, ora_qpb) / np.maximum(0.05, ora_ibi)  # oracle quarters / sec
    grd_rate = np.maximum(0.05, grd_qpb) / np.maximum(0.05, grd_ibi)  # target grid quarters / sec

    # `ora_over_grd` < 0.707 => target grid is ~2x too fast -> needs 0.5x correction (class 0)
    # `ora_over_grd` > 1.414 => target grid is ~0.5x too slow -> needs 2.0x correction (class 2)
    ora_over_grd = float(np.median(ora_rate / np.maximum(1e-4, grd_rate)))
    log2_corr = math.log2(max(1e-4, ora_over_grd))
    if log2_corr < -0.5:
        scale_tgt = 0
    elif log2_corr > 0.5:
        scale_tgt = 2
    else:
        scale_tgt = 1

    # Duration scaling factor: grid_quarters / oracle_quarters snapped to nearest power of 2 in [0.25, 4.0]
    log2_dur = int(round(-log2_corr))
    log2_dur = max(-2, min(2, log2_dur))
    dur_scale_factor = float(2.0 ** log2_dur)
    if not return_local:
        return scale_tgt, dur_scale_factor

    grd_over_ora = np.clip(grd_rate / np.maximum(1e-4, ora_rate), 0.125, 8.0)
    local_log2 = np.log2(grd_over_ora)
    local_log2_snap = np.clip(np.rint(local_log2), -2.0, 2.0)
    local_scales = np.power(2.0, local_log2_snap).astype(np.float64)
    # Mask ambiguous transition regions sitting midway between binary octave powers (deadband > 0.32 log2)
    local_valid = (np.abs(local_log2 - local_log2_snap) <= 0.32) & (np.abs(local_log2) <= 2.35)
    return scale_tgt, dur_scale_factor, local_scales, local_valid


# ---------------------------------------------------------------------------
# Oracle BeatGrid Construction & Piece-Level Reference Pulse Alignment
# ---------------------------------------------------------------------------
def _segments_from_time_signatures(
    beats_sec: Sequence[float],
    db_indices: Sequence[int],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
) -> List[MetreSegment]:
    """Map sorted `(timestamp_sec, TimeSignature, beats_per_bar)` changes onto contiguous bar segments."""
    if not db_indices:
        return [MetreSegment(0, 1, 2, 0, 1.0)]
    sorted_ts = sorted(time_signatures, key=lambda x: x[0]) if time_signatures else []
    bar_groupings: List[int] = []
    bar_written: List[int] = []
    bar_qpbs: List[float] = []
    for db_i in db_indices:
        t_db = float(beats_sec[db_i]) if 0 <= db_i < len(beats_sec) else 0.0
        if sorted_ts:
            cur_ts, cur_bpb = sorted_ts[0][1], sorted_ts[0][2]
            for ts_t, ts_o, bpb in sorted_ts:
                if ts_t <= t_db + 0.05:
                    cur_ts, cur_bpb = ts_o, bpb
                else:
                    break
            g = ts_to_pulse_grouping_id(cur_ts, annotated_bpb=cur_bpb)
            w = ts_to_written_id(cur_ts)
            if WRITTEN_TS_NAMES[w] == "other":
                qpb = max(0.0625, float(cur_ts.quarters_per_bar) / max(1, int(cur_bpb)))
            else:
                qpb = written_ts_quarters_per_beat(w, g)
            bar_groupings.append(g)
            bar_written.append(w)
            bar_qpbs.append(qpb)
        else:
            bar_groupings.append(2)
            bar_written.append(0)
            bar_qpbs.append(1.0)

    segments: List[MetreSegment] = []
    s = 0
    for b in range(1, len(db_indices) + 1):
        if (
            b == len(db_indices)
            or bar_groupings[b] != bar_groupings[s]
            or bar_written[b] != bar_written[s]
            or abs(bar_qpbs[b] - bar_qpbs[s]) > 1e-6
        ):
            segments.append(MetreSegment(s, b, bar_groupings[s], bar_written[s], bar_qpbs[s]))
            s = b
    return segments or [MetreSegment(0, len(db_indices), 2, 0, 1.0)]


def build_oracle_beatgrid_v2(piece: AsapPiece) -> BeatGridV2:
    """Construct an exact oracle `BeatGridV2` from ground-truth `(n)ASAP` annotations."""
    beats = list(piece.beats_sec)
    dbs = list(piece.downbeats_sec)
    if not beats:
        return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])
    db_arr = np.asarray(dbs, dtype=np.float64) if dbs else np.zeros((0,), dtype=np.float64)
    db_indices = [
        i for i, b in enumerate(beats)
        if db_arr.size > 0 and float(np.min(np.abs(db_arr - b))) <= 0.015
    ]
    if not db_indices:
        db_indices = [0]

    segments = _segments_from_time_signatures(beats, db_indices, piece.time_signatures)

    ibis = np.diff(np.asarray(beats, dtype=np.float64)) if len(beats) > 1 else np.array([0.5])
    beat_confs = [
        0.0 if (i < len(piece.beat_types) and piece.beat_types[i] == "bR") else 1.0
        for i in range(len(beats))
    ]
    return BeatGridV2(
        beats_sec=beats,
        downbeat_indices=db_indices,
        metre_segments=segments,
        pickup_beats=db_indices[0],
        tempo_bpm_median=60.0 / max(float(np.median(ibis)), 1e-3),
        beat_confidences=beat_confs,
    )


def compute_piece_ref_pulses(
    notes: Sequence[NoteEvent],
    score_refs: Sequence[Optional[ScoreNoteRef]],
    oracle_grid: BeatGridV2,
) -> Tuple[np.ndarray, float]:
    """Map piece-level cumulative score quarters onto continuous pulse coordinates via `oracle_grid.quarter_to_beat`.

    Snaps the constant score-to-grid offset to exact downbeat/integer-beat alignment (NEVER `0.25` quarters,
    which corrupts rubato pieces in metres like `4/8` where 1 beat = 0.5 quarters).
    """
    n = len(notes)
    ref_pulses = np.zeros((n,), dtype=np.float64)
    valid_idx = [i for i in range(n) if score_refs[i] is not None]
    if not valid_idx or not oracle_grid.beats_sec:
        return ref_pulses, 0.0

    on_secs = np.array([notes[i].onset_sec for i in valid_idx], dtype=np.float64)
    oracle_b = sec_to_beat_positions(oracle_grid, on_secs)
    oracle_q = np.array([oracle_grid.beat_to_quarter(float(b)) for b in oracle_b], dtype=np.float64)
    ref_q = np.array([score_refs[i].onset_quarter for i in valid_idx], dtype=np.float64)
    raw_q_shift = float(np.median(ref_q - oracle_q))

    qpb0 = max(0.0625, float(oracle_grid.segment_at_beat(0).quarters_per_beat))
    # Default: snap to integer beat shifts aligned with the opening beat unit (`qpb0`)
    q_shift = round(raw_q_shift / qpb0) * qpb0

    # If score downbeat flags are present, refine using exact score-downbeat vs grid-downbeat alignment
    # (zero rubato leakage AND handles genuine fractional-beat pickups cleanly!)
    if oracle_grid.downbeat_indices:
        db_arr = np.asarray(oracle_grid.downbeat_indices, dtype=np.float64)
        db_shifts: List[float] = []
        for loc_k, i in enumerate(valid_idx):
            ref = score_refs[i]
            if ref is not None and ref.is_downbeat:
                near_db = float(db_arr[int(np.argmin(np.abs(db_arr - oracle_b[loc_k])))])
                db_q = oracle_grid.beat_to_quarter(near_db)
                db_shifts.append(float(ref.onset_quarter) - db_q)
        if len(db_shifts) >= 3:
            med_db = round(float(np.median(db_shifts)) * 48.0) / 48.0
            if abs(med_db - raw_q_shift) <= 0.55 * qpb0:
                q_shift = med_db

    for i, rq in zip(valid_idx, ref_q):
        ref_pulses[i] = oracle_grid.quarter_to_beat(float(rq) - q_shift)
    return ref_pulses, q_shift


# ---------------------------------------------------------------------------
# Realistic BeatGrid Perturbations (timing, bar-phase, metre, and written-scale)
# ---------------------------------------------------------------------------
_M2_ALT_GROUPING_MAP: Dict[int, Tuple[Tuple[int, int, int], ...]] = {
    PULSE_GROUPING_TO_ID[src_g]: tuple(
        (
            PULSE_GROUPING_TO_ID[dst_g],
            WRITTEN_TS_TO_ID[dst_w],
            PULSE_GROUPING_BEATS_PER_BAR[PULSE_GROUPING_TO_ID[dst_g]],
        )
        for dst_g, dst_w in dsts
    )
    for src_g, dsts in (
        ("4-sim", (("2-sim", "2/4"), ("2-sim", "2/2"), ("4-sim", "4/8"))),
        ("2-sim", (("4-sim", "4/4"), ("2-sim", "2/2"))),
        ("3-sim", (("2-cmp", "6/8"), ("3-cmp", "9/8"), ("3-sim", "3/8"))),
        ("2-cmp", (("3-sim", "3/4"), ("4-cmp", "12/8"), ("2-cmp", "6/16"))),
        ("3-cmp", (("3-sim", "3/4"), ("2-cmp", "6/8"))),
        ("4-cmp", (("2-cmp", "6/8"), ("4-sim", "4/4"), ("4-cmp", "12/16"))),
    )
}


def perturb_beatgrid_v2(grid: BeatGridV2, rng: np.random.Generator) -> BeatGridV2:
    """Perturb an oracle BeatGridV2 (timing jitter, bar-phase, grouping/TS, and beat-octave scale)."""
    nb = len(grid.beats_sec)
    if nb < 4:
        return grid
    beats_orig = np.asarray(grid.beats_sec, dtype=np.float64)
    jitter = rng.normal(0.0, float(rng.uniform(0.008, 0.032)), size=nb)
    beats = np.maximum(0.0, beats_orig + jitter)
    orig_diffs = np.diff(beats_orig)
    orig_min_ibi = float(np.min(orig_diffs[orig_diffs > 0.0])) if np.any(orig_diffs > 0.0) else 0.05
    min_ibi = max(1e-3, min(0.04, 0.5 * orig_min_ibi))
    for i in range(1, nb):
        if beats[i] < beats[i - 1] + min_ibi:
            beats[i] = beats[i - 1] + min_ibi
    confs = [float(np.clip(rng.normal(0.75, 0.15), 0.1, 1.0)) for _ in range(nb)]

    db_indices = list(grid.downbeat_indices)
    segs = list(grid.metre_segments)
    tempo_bpm = grid.tempo_bpm_median

    # 1. Real beat-octave perturbation (16%): 2x beat density (0.5x scale) or 0.5x beat density (2.0x scale)
    r_oct = float(rng.random())
    if r_oct < 0.08 and nb >= 8:
        # Subsample every 2nd beat (half beat rate -> Pass-1 scale target = 2.0x)
        phase = int(rng.integers(0, 2))
        beats = beats[phase::2]
        confs = confs[phase::2]
        nb = len(beats)
        bpb0 = max(1, segs[0].beats_per_bar) if segs else 4
        db_indices = list(range(0, nb, bpb0)) or [0]
        s0 = segs[0] if segs else MetreSegment(0, 1, 2, 0, 1.0)
        segs = [MetreSegment(0, len(db_indices), s0.pulse_grouping_id, s0.written_ts_id, s0.quarters_per_beat)]
        tempo_bpm = grid.tempo_bpm_median * 0.5
    elif r_oct < 0.16 and nb >= 4:
        # Insert midpoint beats (double beat rate -> Pass-1 scale target = 0.5x)
        mids = 0.5 * (beats[:-1] + beats[1:])
        doubled = np.empty(2 * nb - 1, dtype=np.float64)
        doubled[0::2] = beats
        doubled[1::2] = mids
        beats = doubled
        nb = len(beats)
        confs = [float(np.clip(rng.normal(0.75, 0.15), 0.1, 1.0)) for _ in range(nb)]
        bpb0 = max(1, segs[0].beats_per_bar) if segs else 4
        db_indices = list(range(0, nb, bpb0)) or [0]
        s0 = segs[0] if segs else MetreSegment(0, 1, 2, 0, 1.0)
        segs = [MetreSegment(0, len(db_indices), s0.pulse_grouping_id, s0.written_ts_id, s0.quarters_per_beat)]
        tempo_bpm = grid.tempo_bpm_median * 2.0
    else:
        # 2. Real bar-phase shift (30%): shift downbeats by 1..bpb-1 beats
        if segs and len(db_indices) >= 2 and segs[0].beats_per_bar >= 2 and rng.random() < 0.30:
            bpb0 = int(segs[0].beats_per_bar)
            shift = int(rng.integers(1, bpb0))
            shifted = [i + shift for i in db_indices if i + shift < nb]
            if shifted:
                db_indices = shifted
                n_bars = len(db_indices)
                rebuilt_segs: List[MetreSegment] = []
                for seg in segs:
                    s_lo = min(seg.start_bar, n_bars)
                    s_hi = min(seg.end_bar, n_bars)
                    if s_hi > s_lo:
                        rebuilt_segs.append(
                            MetreSegment(s_lo, s_hi, seg.pulse_grouping_id, seg.written_ts_id, seg.quarters_per_beat)
                        )
                if rebuilt_segs and rebuilt_segs[-1].end_bar < n_bars:
                    last = rebuilt_segs[-1]
                    rebuilt_segs[-1] = MetreSegment(
                        last.start_bar, n_bars, last.pulse_grouping_id, last.written_ts_id, last.quarters_per_beat
                    )
                elif not rebuilt_segs:
                    s0 = segs[0]
                    rebuilt_segs = [MetreSegment(0, n_bars, s0.pulse_grouping_id, s0.written_ts_id, s0.quarters_per_beat)]
                segs = rebuilt_segs

        # 3. Real grouping / written-TS confusion (22%): swap to realistic confusable metre
        if segs and rng.random() < 0.22:
            g0 = segs[0].pulse_grouping_id
            alts = _M2_ALT_GROUPING_MAP.get(g0)
            if alts:
                new_g, new_w, new_bpb = alts[int(rng.integers(0, len(alts)))]
                start_b = int(db_indices[0]) % new_bpb if db_indices else 0
                db_indices = list(range(start_b, nb, new_bpb)) or [0]
                qpb = written_ts_quarters_per_beat(new_w, new_g)
                segs = [MetreSegment(0, len(db_indices), new_g, new_w, qpb)]

    return BeatGridV2(
        beats_sec=[float(x) for x in beats],
        downbeat_indices=db_indices,
        metre_segments=segs,
        pickup_beats=db_indices[0] if db_indices else 0,
        tempo_bpm_median=tempo_bpm,
        beat_confidences=confs,
    )


# ---------------------------------------------------------------------------
# Window Targets Builder (Pass 1 + Pass 2: onset, staff, scale, dur, voice, spelling)
# ---------------------------------------------------------------------------
def build_model2_window_targets(
    notes_win: Sequence[NoteEvent],
    score_refs_win: Sequence[Optional[ScoreNoteRef]],
    b_pos_win: Sequence[float],
    qpb_win: Sequence[float],
    *,
    ref_pulses_win: Optional[Sequence[float]] = None,
    oracle_grid: Optional[BeatGridV2] = None,
    dur_scale_factor: float = 1.0,
    scale_tgt: int = 1,
    window_size: int = M2_WINDOW_NOTES,
    voice_lookback: int = M2_VOICE_LOOKBACK,
    full_window_voice_pointer: bool = True,
    local_dur_scales_win: Optional[Sequence[float]] = None,
    local_dur_valid_win: Optional[Sequence[bool]] = None,
    voice_split_weight: float = 1.0,
    voice_poly_weight: float = 1.0,
    aux: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Build Two-Pass Model 2 training targets for one `[window_size]` note window."""
    n = min(len(notes_win), window_size)
    onset_cls = np.zeros((window_size,), dtype=np.int32)
    dur_cls = np.full((window_size,), 10, dtype=np.int32)  # quarter note default
    dur_log_q = np.zeros((window_size,), dtype=np.float32)
    dur_mask = np.zeros((window_size,), dtype=np.float32)
    staff_tgt = np.zeros((window_size,), dtype=np.int32)  # 0=RH(treble), 1=LH(bass)
    note_mask = np.zeros((window_size,), dtype=np.float32)

    n_voice_logits = (window_size + 2) if full_window_voice_pointer else (int(voice_lookback) + 2)
    nv_idx = window_size if full_window_voice_pointer else int(voice_lookback)
    cm_idx = nv_idx + 1
    voice_pos = np.zeros((window_size, n_voice_logits), dtype=np.float32)
    voice_mask = np.zeros((window_size,), dtype=np.float32)
    voice_weight = np.zeros((window_size,), dtype=np.float32)

    spelling_tgt = np.zeros((window_size,), dtype=np.int32)
    spelling_mask = np.zeros((window_size,), dtype=np.float32)

    ottava_cls = np.full((window_size,), OTTAVA_LOCO, dtype=np.int32)
    ottava_mask = np.zeros((window_size,), dtype=np.float32)

    cont_bar_thr = np.zeros((window_size,), dtype=np.float32)
    cont_bar_tgt = np.zeros((window_size,), dtype=np.float32)
    cont_bar_mask = np.zeros((window_size,), dtype=np.float32)
    cont_gap_thr = np.zeros((window_size,), dtype=np.float32)
    cont_gap_tgt = np.zeros((window_size,), dtype=np.float32)
    cont_gap_mask = np.zeros((window_size,), dtype=np.float32)
    dur_sample_w = np.ones((window_size,), dtype=np.float32)

    if ref_pulses_win is None and oracle_grid is not None:
        ref_pulses_win, _ = compute_piece_ref_pulses(notes_win[:n], score_refs_win[:n], oracle_grid)

    valid_idx = [i for i in range(n) if score_refs_win[i] is not None]
    if valid_idx:
        v_arr = np.asarray(valid_idx, dtype=np.int32)
        ref_on_q = np.array([score_refs_win[i].onset_quarter for i in valid_idx], dtype=np.float64)
        ref_dur_q = np.array([score_refs_win[i].duration_quarter for i in valid_idx], dtype=np.float64)
        ref_staff = np.array([0 if score_refs_win[i].staff == 1 else 1 for i in valid_idx], dtype=np.int32)
        bp_v = np.asarray([b_pos_win[i] for i in valid_idx], dtype=np.float64)
        qpb_v = np.maximum(0.0625, np.asarray([qpb_win[i] for i in valid_idx], dtype=np.float64))

        if ref_pulses_win is not None:
            # `ref_pulses_win` is already aligned in `grid` beat coordinates via time-domain mapping!
            ref_b_raw = np.asarray([ref_pulses_win[i] for i in valid_idx], dtype=np.float64)
            ref_b_aligned = ref_b_raw
            delta_b = ref_b_raw - np.rint(bp_v)
        else:
            ref_b_raw = ref_on_q / qpb_v
            global_b_shift = float(np.median(ref_b_raw - bp_v))
            ref_b_aligned = ref_b_raw - global_b_shift
            delta_b = ref_b_aligned - np.rint(bp_v)

        is_grace = ref_dur_q <= 0.02
        if local_dur_scales_win is not None:
            loc_sc = np.asarray([float(local_dur_scales_win[i]) for i in valid_idx], dtype=np.float64)
            scaled_dur_q = ref_dur_q * loc_sc
        else:
            scaled_dur_q = ref_dur_q * float(dur_scale_factor)

        if local_dur_valid_win is not None:
            d_val = np.asarray([bool(local_dur_valid_win[i]) for i in valid_idx], dtype=bool)
        else:
            d_val = np.ones((len(valid_idx),), dtype=bool)

        on_c = np.argmin(np.abs(delta_b[:, None] - ONSET_OFFSET_ARR[None, :]), axis=1).astype(np.int32)
        on_c = np.where(np.abs(delta_b) > 1.15, ONSET_CLASS_FALLBACK, on_c)
        on_c = np.where(is_grace, ONSET_CLASS_GRACE, on_c)

        log_q = np.log2(np.maximum(0.04, scaled_dur_q))
        du_c = np.argmin(np.abs(log_q[:, None] - DURATION_LOG2_ARR[None, :]), axis=1).astype(np.int32)
        du_c = np.where(is_grace, NUM_DURATION_CLASSES - 1, du_c)

        note_mask[v_arr] = 1.0
        dur_mask[v_arr] = np.where(d_val, 1.0, 0.0).astype(np.float32)
        onset_cls[v_arr] = on_c
        dur_cls[v_arr] = du_c
        dur_log_q[v_arr] = np.log2(np.maximum(0.0625, scaled_dur_q)).astype(np.float32)
        staff_tgt[v_arr] = ref_staff

        w_dur_v = np.where((~is_grace) & d_val & (scaled_dur_q >= 2.0), 1.20, 1.0)
        if aux is not None:
            bar_v = np.asarray(aux["bar_rem_q"], dtype=np.float64)[v_arr]
            gap_v = np.asarray(aux["next_same_staff_gap_q"], dtype=np.float64)[v_arr]
            has_gap_v = np.asarray(aux["has_next_same"], dtype=bool)[v_arr]
            valid_cont = (~is_grace) & d_val
            scale_ok = (
                (loc_sc >= 0.80) & (loc_sc <= 1.25)
                if local_dur_scales_win is not None
                else np.full((len(valid_idx),), 0.80 <= float(dur_scale_factor) <= 1.25, dtype=bool)
            )
            feat_ob_v = np.asarray(aux["ob"], dtype=np.float64)[v_arr] if "ob" in aux else bp_v
            onset_ok = np.abs(ref_b_aligned - feat_ob_v) <= 0.35
            grid_aligned_ok = scale_ok & onset_ok
            bar_ok = valid_cont & grid_aligned_ok & np.isfinite(bar_v) & (bar_v >= 0.0625) & (bar_v <= 7.95)
            gap_ok = valid_cont & grid_aligned_ok & has_gap_v & np.isfinite(gap_v) & (gap_v >= 0.0625) & (gap_v <= 7.95)
            cross_bar_v = bar_ok & (scaled_dur_q > (bar_v + 0.05))
            w_dur_v = np.where(cross_bar_v, np.maximum(w_dur_v, 1.40), w_dur_v)
            cont_bar_thr[v_arr] = np.where(bar_ok, bar_v, 0.0).astype(np.float32)
            cont_bar_tgt[v_arr] = np.where(cross_bar_v, 1.0, 0.0).astype(np.float32)
            cont_bar_mask[v_arr] = np.where(bar_ok, 1.0, 0.0).astype(np.float32)
            cont_gap_thr[v_arr] = np.where(gap_ok, gap_v, 0.0).astype(np.float32)
            cont_gap_tgt[v_arr] = np.where(gap_ok & (scaled_dur_q > (gap_v + 0.05)), 1.0, 0.0).astype(np.float32)
            cont_gap_mask[v_arr] = np.where(gap_ok, 1.0, 0.0).astype(np.float32)
        dur_sample_w[v_arr] = w_dur_v.astype(np.float32)

        # Real score pitch spelling & ottava supervision (masked where unavailable or ambiguous)
        for i in valid_idx:
            ref = score_refs_win[i]
            assert ref is not None
            step_s = str(getattr(ref, "step", "") or "").upper()
            sid = STEP_TO_ID.get(step_s)
            if sid is not None:
                _, alt_chk, _ = spelling_step_to_alter_octave(notes_win[i].pitch, sid)
                if abs(alt_chk) <= 2:
                    spelling_tgt[i] = sid
                    spelling_mask[i] = 1.0
            if bool(getattr(ref, "ottava_mask", False)):
                ottava_cls[i] = ottava_shift_to_class(int(getattr(ref, "ottava_shift", 0)))
                ottava_mask[i] = 1.0

    # Local-window polyphony per (staff, +/-2.0 quarter notes) + true voice-split/switch weighting
    is_local_poly = np.zeros((n,), dtype=bool)
    by_staff_pts: Dict[int, List[Tuple[float, int, int]]] = defaultdict(list)
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        by_staff_pts[int(ref.staff)].append((float(ref.onset_quarter), int(ref.voice), i))
    for pts in by_staff_pts.values():
        if len(pts) < 2:
            continue
        pts.sort(key=lambda x: (x[0], x[2]))
        voice_counts: Dict[int, int] = defaultdict(int)
        left = 0
        right = 0
        m_pts = len(pts)
        for cur_q, _cur_v, orig_i in pts:
            while right < m_pts and pts[right][0] <= cur_q + 2.0 + 1e-9:
                voice_counts[pts[right][1]] += 1
                right += 1
            while left < right and pts[left][0] < cur_q - 2.0 - 1e-9:
                lv = pts[left][1]
                voice_counts[lv] -= 1
                if voice_counts[lv] <= 0:
                    voice_counts.pop(lv, None)
                left += 1
            if len(voice_counts) >= 2:
                is_local_poly[orig_i] = True

    last_voice_on_staff: Dict[int, int] = {}
    seen_voices_by_staff: Dict[int, Set[int]] = defaultdict(set)

    voice_state: Dict[Tuple[int, int], Tuple[float, List[int], float, List[int]]] = {}
    max_lb = int(voice_lookback)
    sp_w = max(1.0, float(voice_split_weight))
    pl_w = max(1.0, float(voice_poly_weight))
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        st_id = int(ref.staff)
        vo_id = int(ref.voice)
        key = (st_id, vo_id)
        cur_q = ref.onset_quarter
        st = voice_state.get(key)
        is_split_event = False
        if st is None:
            voice_pos[i, nv_idx] = 1.0  # new_voice
            voice_mask[i] = 1.0
            voice_state[key] = (cur_q, [i], -1e9, [])
            is_split_event = bool(seen_voices_by_staff[st_id])
        else:
            last_q, last_idxs, prev_q, prev_idxs = st
            if abs(cur_q - last_q) <= 1e-3:
                found_cm = False
                found_sv = False
                for j in last_idxs:
                    r = i - j
                    if full_window_voice_pointer:
                        if 0 <= j < i and staff_tgt[j] == staff_tgt[i]:
                            voice_pos[i, j] = 1.0
                            found_cm = True
                    elif 1 <= r <= max_lb and staff_tgt[j] == staff_tgt[i]:
                        voice_pos[i, r - 1] = 1.0
                        found_cm = True
                for j in prev_idxs:
                    r = i - j
                    if full_window_voice_pointer:
                        if 0 <= j < i and staff_tgt[j] == staff_tgt[i]:
                            voice_pos[i, j] = 1.0
                            found_sv = True
                    elif 1 <= r <= max_lb and staff_tgt[j] == staff_tgt[i]:
                        voice_pos[i, r - 1] = 1.0
                        found_sv = True
                if found_cm:
                    voice_pos[i, cm_idx] = 1.0  # chord_mate
                    voice_mask[i] = 1.0
                elif found_sv:
                    voice_mask[i] = 1.0
                last_idxs.append(i)
            else:
                found_sv = False
                for j in last_idxs:
                    r = i - j
                    if full_window_voice_pointer:
                        if 0 <= j < i and staff_tgt[j] == staff_tgt[i]:
                            voice_pos[i, j] = 1.0
                            found_sv = True
                    elif 1 <= r <= max_lb and staff_tgt[j] == staff_tgt[i]:
                        voice_pos[i, r - 1] = 1.0
                        found_sv = True
                if found_sv:
                    voice_mask[i] = 1.0
                voice_state[key] = (cur_q, [i], last_q, last_idxs)
            prev_sv = last_voice_on_staff.get(st_id)
            is_split_event = prev_sv is not None and prev_sv != vo_id
        last_voice_on_staff[st_id] = vo_id
        seen_voices_by_staff[st_id].add(vo_id)
        if voice_mask[i] > 0.5:
            w_i = 1.0
            if is_local_poly[i]:
                w_i *= pl_w
            if is_split_event:
                w_i *= sp_w
            voice_weight[i] = float(w_i)

    v_sum = np.sum(voice_pos, axis=-1, keepdims=True)
    voice_pos = np.where(v_sum > 0, voice_pos / np.maximum(1.0, v_sum), 0.0).astype(np.float32)

    return {
        "onset_cls": onset_cls,
        "dur_cls": dur_cls,
        "dur_log_q": dur_log_q,
        "dur_mask": dur_mask,
        "staff_tgt": staff_tgt,
        "scale_tgt": np.asarray(int(scale_tgt), dtype=np.int32),
        "note_mask": note_mask,
        "voice_pos": voice_pos,
        "voice_mask": voice_mask,
        "voice_weight": voice_weight,
        "spelling_tgt": spelling_tgt,
        "spelling_mask": spelling_mask,
        "ottava_cls": ottava_cls,
        "ottava_mask": ottava_mask,
        "cont_bar_thr": cont_bar_thr,
        "cont_bar_tgt": cont_bar_tgt,
        "cont_bar_mask": cont_bar_mask,
        "cont_gap_thr": cont_gap_thr,
        "cont_gap_tgt": cont_gap_tgt,
        "cont_gap_mask": cont_gap_mask,
        "dur_sample_w": dur_sample_w,
    }


def _hash_nnx_param_tree(tree_state: Any) -> str:
    """Deterministic SHA-256 over leaf dtype, shape, and bytes of an NNX state or pure pytree."""
    h = hashlib.sha256()
    raw = nnx.to_pure_dict(tree_state) if isinstance(tree_state, nnx.State) else tree_state
    for leaf in jax.tree_util.tree_leaves(raw):
        arr = np.ascontiguousarray(np.asarray(leaf))
        h.update(arr.dtype.str.encode("ascii"))
        h.update(repr(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Joint Two-Pass Loss Function & JIT Steps
# ---------------------------------------------------------------------------
def compute_model2_loss(
    model: TwoPassNoteRefinerNNX,
    batch: Dict[str, jax.Array],
    *,
    deterministic: bool = False,
    rngs: Optional[nnx.Rngs] = None,
    freeze_pass1: bool = False,
    dotted_dur_weight: float = 1.20,
    dur_exp_log2_weight: float = 0.20,
    use_long_dur_sample_weights: bool = True,
    ottava_loss_weight: float = 0.20,
    ottava_class_weights: Tuple[float, float, float] = (1.0, 1.5, 3.0),
    ottava_focal_gamma: float = 0.50,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute joint Pass-1 + Pass-2 (or Pass-2-only when `freeze_pass1=True`) training loss."""
    cdtype = jnp.bfloat16 if model.config.compute_dtype == "bfloat16" else jnp.float32
    x2 = batch["x2"].astype(cdtype)
    valid_mask = batch["valid_mask"].astype(jnp.float32)

    nmask = batch["note_mask"].astype(jnp.float32) * valid_mask
    n_denom = jnp.maximum(1.0, jnp.sum(nmask))
    dmask = (batch["dur_mask"].astype(jnp.float32) * nmask) if "dur_mask" in batch else nmask

    if freeze_pass1:
        if model.config.shared_encoder:
            x1 = batch["x1"].astype(cdtype)
            out1 = model.run_pass1(x1, valid_mask, deterministic=True)
            h_frozen = jax.lax.stop_gradient(out1["hidden"])
            p2_in = jnp.concatenate([h_frozen, x2[..., M2_PASS1_DIM:]], axis=-1)
            out = model.run_pass2(p2_in, valid_mask, deterministic=deterministic, rngs=rngs)
        else:
            out = model.run_pass2(x2, valid_mask, deterministic=deterministic, rngs=rngs)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        loss_onset = zero
        loss_staff = zero
        loss_scale = zero
    else:
        x1 = batch["x1"].astype(cdtype)
        out = model(x1, x2, valid_mask, deterministic=deterministic, rngs=rngs)
        # Pass 1 losses: onset, staff, window written-scale
        loss_onset = jnp.sum(
            optax.softmax_cross_entropy_with_integer_labels(
                out["onset_logits"].astype(jnp.float32), batch["onset_cls"]
            ) * nmask
        ) / n_denom

        loss_staff = jnp.sum(
            optax.softmax_cross_entropy_with_integer_labels(
                out["staff_logits"].astype(jnp.float32), batch["staff_tgt"]
            ) * nmask
        ) / n_denom

        win_has_sup = (jnp.sum(nmask, axis=1) > 0.5).astype(jnp.float32)
        loss_scale = jnp.sum(
            optax.softmax_cross_entropy_with_integer_labels(
                out["scale_logits"].astype(jnp.float32), batch["scale_tgt"]
            ) * win_has_sup
        ) / jnp.maximum(1.0, jnp.sum(win_has_sup))

    # Pass 2 duration losses: dotted-upweighted CE + expected-log2-duration Huber + survival BCE
    # (v2.0 dropped unused duration_log_head & spelling_head)
    d_cls = batch["dur_cls"]
    dur_logits_f32 = out["duration_logits"].astype(jnp.float32)
    dotted_mask = jnp.zeros_like(dmask)
    eff_dotted_w = max(1.0, float(dotted_dur_weight))
    if eff_dotted_w != 1.0:
        for dc in DOTTED_BINARY_DURATION_CLASSES:
            dotted_mask = jnp.maximum(dotted_mask, (d_cls == int(dc)).astype(jnp.float32))
    dotted_mult = jnp.where(dotted_mask > 0.5, jnp.asarray(eff_dotted_w, dtype=jnp.float32), 1.0)
    if bool(use_long_dur_sample_weights) and "dur_sample_w" in batch:
        eff_mult = jnp.minimum(1.75, dotted_mult * jnp.maximum(0.0, batch["dur_sample_w"].astype(jnp.float32)))
    else:
        eff_mult = jnp.minimum(1.75, dotted_mult)
    dur_w = dmask * eff_mult
    loss_dur_ce = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(dur_logits_f32, d_cls) * dur_w
    ) / jnp.maximum(1.0, jnp.sum(dur_w))

    # Expected log2-duration Huber loss targeting >= 0.5-octave non-grace duration misses
    n_non_grace_cls = NUM_DURATION_CLASSES - 1
    non_grace_mask = dmask * (d_cls < n_non_grace_cls).astype(jnp.float32)
    d_logits24 = dur_logits_f32[..., :n_non_grace_cls]
    p_non_grace = jax.nn.softmax(d_logits24, axis=-1)
    log2_vocab = jnp.asarray(DURATION_LOG2_ARR, dtype=jnp.float32)[None, None, :]
    exp_log2_dur = jnp.sum(p_non_grace * log2_vocab, axis=-1)
    loss_dur_exp_log2 = jnp.sum(
        optax.huber_loss(
            exp_log2_dur,
            batch["dur_log_q"].astype(jnp.float32),
            delta=0.35,
        ) * non_grace_mask
    ) / jnp.maximum(1.0, jnp.sum(non_grace_mask))

    # Direct FP32 masked logsumexp survival BCE on 24-class duration logits across barline & gap splits
    dur_vocab24 = jnp.asarray(DURATION_QUARTERS_VOCAB[:n_non_grace_cls], dtype=jnp.float32)[None, None, :]

    def _survival_bce_terms(thr_arr: jax.Array, tgt_arr: jax.Array, raw_mask: jax.Array) -> Tuple[jax.Array, jax.Array]:
        pos_c = dur_vocab24 > (thr_arr[..., None] + 0.05)
        neg_c = ~pos_c
        split_ok = jnp.any(pos_c, axis=-1) & jnp.any(neg_c, axis=-1)
        ev_mask = raw_mask * dmask * split_ok.astype(jnp.float32)
        lse_pos = jax.nn.logsumexp(jnp.where(pos_c, d_logits24, -1e9), axis=-1)
        lse_neg = jax.nn.logsumexp(jnp.where(neg_c, d_logits24, -1e9), axis=-1)
        logit_surv = jnp.where(ev_mask > 0.5, lse_pos - lse_neg, 0.0)
        bce = optax.sigmoid_binary_cross_entropy(logit_surv, tgt_arr.astype(jnp.float32))
        return jnp.sum(bce * ev_mask), jnp.sum(ev_mask)

    loss_cont = jnp.asarray(0.0, dtype=jnp.float32)
    has_bar_cont = "cont_bar_thr" in batch and "cont_bar_tgt" in batch and "cont_bar_mask" in batch
    has_gap_cont = "cont_gap_thr" in batch and "cont_gap_tgt" in batch and "cont_gap_mask" in batch
    if has_bar_cont or has_gap_cont:
        cont_sum = jnp.asarray(0.0, dtype=jnp.float32)
        cont_cnt = jnp.asarray(0.0, dtype=jnp.float32)
        if has_bar_cont:
            sb, cb = _survival_bce_terms(
                batch["cont_bar_thr"].astype(jnp.float32),
                batch["cont_bar_tgt"],
                batch["cont_bar_mask"].astype(jnp.float32),
            )
            cont_sum = cont_sum + sb
            cont_cnt = cont_cnt + cb
        if has_gap_cont:
            sg, cg = _survival_bce_terms(
                batch["cont_gap_thr"].astype(jnp.float32),
                batch["cont_gap_tgt"],
                batch["cont_gap_mask"].astype(jnp.float32),
            )
            cont_sum = cont_sum + sg
            cont_cnt = cont_cnt + cg
        loss_cont = cont_sum / jnp.maximum(1.0, cont_cnt)

    loss_dur = (
        loss_dur_ce
        + float(dur_exp_log2_weight) * loss_dur_exp_log2
        + 0.08 * loss_cont
    )

    v_logits = out["voice_logits"].astype(jnp.float32)
    v_log_probs = jax.nn.log_softmax(v_logits, axis=-1)
    vpos = batch["voice_pos"].astype(jnp.float32)
    vmask = batch["voice_mask"].astype(jnp.float32) * nmask
    vweight = (
        batch["voice_weight"].astype(jnp.float32) * nmask * (batch["voice_mask"].astype(jnp.float32) > 0.5)
    ) if "voice_weight" in batch else vmask
    ptr_cols = int(vpos.shape[-1]) - 2
    if bool(model.pass2.config.use_voice_rel_bias):
        # Intersect voice pointer targets with exact Pass-2 staff mask (`x2[..., -extra_dim]`) so
        # noisy/OOF Pass-1 staff flips never pin a target note to `-1e4` masked predecessors.
        extra_dim = int(model.pass2.config.pass2_extra_dim)
        staff_b = batch["x2"][..., -extra_dim].astype(jnp.float32) >= 0.5
        n_win = int(v_logits.shape[1])
        if bool(model.pass2.config.full_window_voice_pointer):
            same_staff_ptr = (staff_b[:, :, None] == staff_b[:, None, :]).astype(jnp.float32)
        else:
            lb = int(model.pass2.config.voice_lookback)
            sb_pad = jnp.pad(staff_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)
            same_staff_ptr = jnp.stack(
                [(staff_b == sb_pad[:, lb - r : lb - r + n_win]).astype(jnp.float32) for r in range(1, lb + 1)],
                axis=-1,
            )
        vpos = jnp.concatenate([vpos[..., :ptr_cols] * same_staff_ptr, vpos[..., ptr_cols:]], axis=-1)
        row_sum = jnp.sum(vpos, axis=-1)
        vweight = vweight * (row_sum > 1e-6).astype(jnp.float32)

    # Grouped chord-mate marginal loss: prevent `chord_mate` from drowning genuine pointer edges
    cm_idx = ptr_cols + 1
    pos_all = vpos > 1e-6
    pos_ptr = pos_all[..., :ptr_cols]
    has_ptr = jnp.any(pos_ptr, axis=-1)
    has_cm = pos_all[..., cm_idx]
    both_ptr_cm = has_ptr & has_cm
    nll_ptr = -jax.nn.logsumexp(jnp.where(pos_ptr, v_log_probs[..., :ptr_cols], -1e9), axis=-1)
    nll_cm = -v_log_probs[..., cm_idx]
    nll_both = 0.25 * nll_cm + 0.75 * nll_ptr
    nll_other = -jax.nn.logsumexp(jnp.where(pos_all, v_log_probs, -1e9), axis=-1)
    row_valid = (vweight > 0.0) & jnp.any(pos_all, axis=-1)
    v_ce = jnp.where(row_valid, jnp.where(both_ptr_cm, nll_both, nll_other), 0.0)
    loss_voice = jnp.sum(v_ce * vweight) / jnp.maximum(1.0, jnp.sum(vweight))

    loss_ottava = jnp.asarray(0.0, dtype=jnp.float32)
    if "ottava_logits" in out and "ottava_cls" in batch and "ottava_mask" in batch:
        omask = batch["ottava_mask"].astype(jnp.float32) * nmask
        ocls = batch["ottava_cls"]
        ologits = out["ottava_logits"].astype(jnp.float32)
        o_ce = optax.softmax_cross_entropy_with_integer_labels(ologits, ocls)
        cw = jnp.asarray(ottava_class_weights, dtype=jnp.float32)
        sample_cw = cw[jnp.clip(ocls, 0, NUM_OTTAVA_CLASSES - 1)]
        if float(ottava_focal_gamma) > 0.0:
            o_lp = jax.nn.log_softmax(ologits, axis=-1)
            pt = jnp.exp(jnp.take_along_axis(o_lp, ocls[..., None], axis=-1)[..., 0])
            focal = jnp.power(jnp.maximum(1e-4, 1.0 - pt), float(ottava_focal_gamma))
        else:
            focal = jnp.ones_like(o_ce)
        ottava_w_sum = jnp.sum(sample_cw * omask)
        loss_ottava = jnp.where(
            ottava_w_sum > 0.0,
            jnp.sum(o_ce * sample_cw * focal * omask) / jnp.maximum(1e-6, ottava_w_sum),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    total = (
        (0.0 if freeze_pass1 else (1.0 * loss_onset + 0.5 * loss_staff + 0.25 * loss_scale))
        + 1.0 * loss_dur
        + 0.5 * loss_voice
        + float(ottava_loss_weight) * loss_ottava
    )
    return total, {
        "total": total,
        "onset": loss_onset,
        "staff": loss_staff,
        "scale": loss_scale,
        "dur": loss_dur,
        "dur_exp": loss_dur_exp_log2,
        "cont": loss_cont,
        "voice": loss_voice,
        "ottava": loss_ottava,
    }


@functools.partial(jax.jit, static_argnums=(0,))
def _pure_predict_batch_pass1(
    gdef: nnx.GraphDef,
    state: nnx.State,
    x1: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return nnx.merge(gdef, state)(x1.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


@functools.partial(jax.jit, static_argnums=(0,))
def _pure_predict_batch_pass2(
    gdef: nnx.GraphDef,
    state: nnx.State,
    x2: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return nnx.merge(gdef, state)(x2.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def predict_batch_pass1(
    pass1: NoteRefinerPass1NNX,
    x1: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    gdef, state = nnx.split(pass1)
    return _pure_predict_batch_pass1(gdef, state, x1, valid_mask)


def predict_batch_pass2(
    pass2: NoteRefinerPass2NNX,
    x2: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    gdef, state = nnx.split(pass2)
    return _pure_predict_batch_pass2(gdef, state, x2, valid_mask)


_ORIG_PREDICT_BATCH_PASS1 = predict_batch_pass1
_ORIG_PREDICT_BATCH_PASS2 = predict_batch_pass2


def _finalize_stitched_voice_log_probs(
    acc_v_lb: np.ndarray,
    w_v_lb: np.ndarray,
    acc_v_spec: np.ndarray,
    w_node: np.ndarray,
    *,
    chunk_rows: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize stitched relative voice logits (anchored to `new_voice`) once per note over legal classes."""
    return _native.m2_finalize_stitched_voice_log_probs(
        np.asarray(acc_v_lb, dtype=np.float64),
        np.asarray(w_v_lb, dtype=np.float64),
        np.asarray(acc_v_spec, dtype=np.float64),
        np.asarray(w_node, dtype=np.float64),
        chunk_rows=max(1, int(chunk_rows)),
    )


def merge_model2_init_params(
    cur_pure: dict,
    src_pure: dict,
    *,
    allow_voice_pointer_migration: bool = False,
    allow_voice_head_resize: bool = False,
    allow_v3_expansion: bool = False,
) -> Tuple[dict, List[str]]:
    """Merge checkpoint params into a target Model 2 param tree with explicit v3 expansion & zero-init support."""
    allowed_keys: set[str] = set()
    zero_init_v3_keys: set[str] = set()
    if allow_voice_pointer_migration:
        allowed_keys.update({"pass2.voice_dist_bias", "pass2.voice_rel_bias"})
    if allow_voice_head_resize:
        allowed_keys.update(
            {
                "pass2.voice_q.kernel",
                "pass2.voice_q.bias",
                "pass2.voice_k.kernel",
                "pass2.voice_k.bias",
            }
        )
    if allow_v3_expansion:
        v3_keys = {
            "pass2.ottava_head",
            "pass2.ottava_head.kernel",
            "pass2.ottava_head.bias",
            "pass2.voice_rel_pair_w",
            "pass2.voice_rel_gap_bias",
        }
        allowed_keys.update(v3_keys)
        zero_init_v3_keys.update(v3_keys)

    skipped_keys: List[str] = []

    def _merge(cur_node, src_node, prefix: str = ""):
        if isinstance(cur_node, dict):
            if not isinstance(src_node, dict):
                raise ValueError(f"Checkpoint param structure mismatch at '{prefix}': expected dict.")
            out = {}
            for k, v in cur_node.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                if k in src_node:
                    out[k] = _merge(v, src_node[k], kp)
                elif kp in allowed_keys:
                    if kp in zero_init_v3_keys and not isinstance(v, dict):
                        skipped_keys.append(f"{kp}(zero_init)")
                        out[k] = jnp.zeros_like(v, dtype=jnp.float32)
                    elif kp in zero_init_v3_keys and isinstance(v, dict):
                        skipped_keys.append(f"{kp}(zero_init)")
                        out[k] = jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), v)
                    else:
                        skipped_keys.append(kp)
                        out[k] = v
                else:
                    raise ValueError(
                        f"Missing required parameter '{kp}' in init checkpoint "
                        f"(allow_voice_pointer_migration={allow_voice_pointer_migration}, "
                        f"allow_voice_head_resize={allow_voice_head_resize}, "
                        f"allow_v3_expansion={allow_v3_expansion})."
                    )
            return out
        src_arr = jnp.asarray(src_node, dtype=jnp.float32)
        if tuple(src_arr.shape) == tuple(cur_node.shape):
            return src_arr
        if (
            allow_v3_expansion
            and prefix == "pass2.in_proj.kernel"
            and src_arr.ndim == 2
            and cur_node.ndim == 2
            and src_arr.shape[1] == cur_node.shape[1]
        ):
            d_m = int(cur_node.shape[1])
            old_in = int(src_arr.shape[0])
            new_in = int(cur_node.shape[0])
            allowed_in_pairs = {
                (M2_PASS2_DIM, M2_PASS2_DIM_V3),
                (M2_PASS2_DIM, M2_PASS2_DIM_V4),
                (M2_PASS2_DIM, M2_PASS2_DIM_V5),
                (M2_PASS2_DIM_V3, M2_PASS2_DIM_V4),
                (M2_PASS2_DIM_V3, M2_PASS2_DIM_V5),
                (M2_PASS2_DIM_V4, M2_PASS2_DIM_V5),
                (d_m + M2_PASS2_EXTRA_DIM, d_m + M2_PASS2_EXTRA_DIM_V3),
                (d_m + M2_PASS2_EXTRA_DIM, d_m + M2_PASS2_EXTRA_DIM_V4),
                (d_m + M2_PASS2_EXTRA_DIM, d_m + M2_PASS2_EXTRA_DIM_V5),
                (d_m + M2_PASS2_EXTRA_DIM_V3, d_m + M2_PASS2_EXTRA_DIM_V4),
                (d_m + M2_PASS2_EXTRA_DIM_V3, d_m + M2_PASS2_EXTRA_DIM_V5),
                (d_m + M2_PASS2_EXTRA_DIM_V4, d_m + M2_PASS2_EXTRA_DIM_V5),
            }
            if (old_in, new_in) not in allowed_in_pairs:
                raise ValueError(
                    f"Rejected non-whitelisted pass2.in_proj.kernel expansion {tuple(src_arr.shape)} -> {tuple(cur_node.shape)}; "
                    f"allowed transitions are (84->97, 84->102, 97->102) or shared-encoder equivalents."
                )
            pad_rows = new_in - old_in
            expanded = jnp.concatenate(
                [src_arr, jnp.zeros((pad_rows, d_m), dtype=jnp.float32)],
                axis=0,
            )
            skipped_keys.append(f"{prefix}({tuple(src_arr.shape)}->{tuple(cur_node.shape)})")
            return expanded
        if prefix in allowed_keys:
            skipped_keys.append(f"{prefix}({tuple(src_arr.shape)}->{tuple(cur_node.shape)})")
            return cur_node
        raise ValueError(
            f"Incompatible parameter shape at '{prefix}': checkpoint has {tuple(src_arr.shape)}, "
            f"target expects {tuple(cur_node.shape)}."
        )

    return _merge(cur_pure, src_pure), skipped_keys


def migrate_model2_v2_to_v3(
    v2_ckpt_path: Path,
    target_cfg: Optional[Model2Config] = None,
    *,
    enable_ottava_head: bool = True,
    use_voice_rel_bias: bool = True,
    target_pass2_input_dim: int = M2_PASS2_DIM_V4,
) -> Tuple[TwoPassNoteRefinerNNX, Model2Config, Dict[str, Any]]:
    """Warm-start migrate a legacy Model 2 (`v0.4.0` v2 or `v0.5.0` v3) checkpoint to v3/v4 architecture.

    Preserves exact `pass1` and existing `pass2` weights, expands `pass2.in_proj.kernel` with exact
    zeros for the new feature columns, and zero-initializes `ottava_head` and `voice_rel_*`
    biases so Pass 1 outputs and same-staff Pass 2 duration/spelling logits stay closely aligned at init.
    """
    ckpt_p = Path(v2_ckpt_path)
    with ckpt_p.open("rb") as f:
        payload = pickle.load(f)
    raw_src = _normalize_saved_m2_config_dict(payload.get("config", {}), payload.get("params"))
    if target_cfg is None:
        is_shared = bool(raw_src.get("shared_encoder", False))
        d_m = int(raw_src.get("d_model", 192))
        tgt_p2_in = int(target_pass2_input_dim)
        if is_shared and tgt_p2_in in (M2_PASS2_DIM, M2_PASS2_DIM_V3, M2_PASS2_DIM_V4):
            tgt_p2_in = d_m + (tgt_p2_in - M2_PASS1_DIM)
        eff_cfg = Model2Config(
            window_notes=int(raw_src.get("window_notes", M2_WINDOW_NOTES)),
            pass1_input_dim=int(raw_src.get("pass1_input_dim", M2_PASS1_DIM)),
            pass2_input_dim=tgt_p2_in,
            d_model=d_m,
            num_heads=int(raw_src.get("num_heads", 6)),
            pass1_layers=int(raw_src.get("pass1_layers", 3)),
            pass2_layers=int(raw_src.get("pass2_layers", 4)),
            ffn_mult=int(raw_src.get("ffn_mult", 4)),
            voice_dim=int(raw_src.get("voice_dim", 32)),
            voice_lookback=int(raw_src.get("voice_lookback", M2_VOICE_LOOKBACK)),
            full_window_voice_pointer=bool(raw_src.get("full_window_voice_pointer", False)),
            dropout_rate=float(raw_src.get("dropout_rate", 0.12)),
            base_rope_theta=float(raw_src.get("base_rope_theta", 10000.0)),
            compute_dtype="float32",
            shared_encoder=is_shared,
            enable_ottava_head=bool(enable_ottava_head),
            use_voice_rel_bias=bool(use_voice_rel_bias),
        )
    else:
        eff_cfg = target_cfg

    model = TwoPassNoteRefinerNNX(eff_cfg, rngs=nnx.Rngs(0))
    gd, params, rest = nnx.split(model, nnx.Param, ...)
    merged_p, migrated_keys = merge_model2_init_params(
        nnx.to_pure_dict(params),
        payload["params"],
        allow_v3_expansion=True,
    )
    nnx.replace_by_pure_dict(params, merged_p)
    model = nnx.merge(gd, params, rest)
    info = {
        "source_ckpt": str(ckpt_p),
        "old_pass2_input_dim": int(raw_src.get("pass2_input_dim", M2_PASS2_DIM)),
        "new_pass2_input_dim": int(eff_cfg.effective_pass2_input_dim),
        "migrated_keys": migrated_keys,
        "enable_ottava_head": bool(eff_cfg.enable_ottava_head),
        "use_voice_rel_bias": bool(eff_cfg.use_voice_rel_bias),
    }
    return model, eff_cfg, info


def _label_model2_param_groups(tree: Any) -> Any:
    """Partition Model 2 parameters into `'new_head'` (v3 heads/biases) vs `'base'`."""
    new_tokens = ("ottava_head", "voice_rel_pair_w", "voice_rel_gap_bias")

    def _lbl(path, _leaf):
        p_str = "/".join(str(getattr(k, "key", k)) for k in path)
        for tok in new_tokens:
            if tok in p_str:
                return "new_head"
        return "base"

    return jax.tree_util.tree_map_with_path(_lbl, tree)


def build_model2_optimizer(
    params_state: nnx.State,
    schedule: optax.Schedule,
    *,
    new_head_lr_mult: float = 1.0,
    weight_decay: float = 2.5e-2,
    grad_clip_norm: float = 1.0,
) -> optax.GradientTransformation:
    """Build Muon+AdamW optimizer with optional higher LR multiplier for newly added v3 heads/biases."""
    if float(new_head_lr_mult) <= 0.0 or not math.isfinite(float(new_head_lr_mult)):
        raise ValueError(f"new_head_lr_mult must be finite and > 0, got {new_head_lr_mult!r}")
    mult = float(new_head_lr_mult)
    if abs(mult - 1.0) <= 1e-6:
        return build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=grad_clip_norm)

    head_sched: optax.Schedule = lambda step: schedule(step) * mult  # noqa: E731
    base_tx = build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=1e9)
    head_tx = build_muon_optimizer(head_sched, weight_decay=weight_decay, grad_clip_norm=1e9)
    return optax.chain(
        optax.clip_by_global_norm(grad_clip_norm),
        optax.multi_transform({"base": base_tx, "new_head": head_tx}, param_labels=_label_model2_param_groups),
    )


# ---------------------------------------------------------------------------
# Whole-Piece Two-Pass Model 2 Inference + Structured Decoding
# ---------------------------------------------------------------------------
def predict_piece_model2(
    model2: TwoPassNoteRefinerNNX,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    title: str = "",
    composer: str = "",
    batch_size: int = 16,
    return_diagnostics: bool = False,
    tempo_reference_grid: Optional[BeatGridV2] = None,
) -> Union[ScoreResult, Tuple[ScoreResult, Dict[str, object]]]:
    """Run Two-Pass Model 2 across overlapping 512-note windows with structured Pass-1 & Pass-2 decoding."""
    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    n_total = len(ordered)
    if n_total == 0:
        empty_res = ScoreResult(grid.to_legacy_beat_grid(), 0, "major", [], [], title=title, composer=composer)
        if return_diagnostics:
            return empty_res, {"scale_probs": [0.0, 1.0, 0.0], "num_notes": 0}
        return empty_res

    starts, x1_windows, m_windows, p1_batches = _native.m2_build_pass1_plan(
        ordered,
        pedals,
        grid,
        offset_semantics=float(offset_semantics),
        window_notes=M2_WINDOW_NOTES,
        stride_notes=M2_STRIDE_NOTES,
        batch_size=int(batch_size),
    )

    # ---- PASS 1: onset_logits, staff_logits, scale_logits (+ optional per-window hidden states) ----
    shared_enc = bool(getattr(model2.config, "shared_encoder", False))
    h1_windows: List[np.ndarray] = []
    on_wins: List[np.ndarray] = []
    st_wins: List[np.ndarray] = []
    sc_wins: List[np.ndarray] = []

    use_pure_p1 = isinstance(model2.pass1, nnx.Module) and (predict_batch_pass1 is _ORIG_PREDICT_BATCH_PASS1)
    p1_gdef, p1_state = nnx.split(model2.pass1) if use_pure_p1 else (None, None)
    for x1_arr, m1_arr, real_n, _pad_b in p1_batches:
        x1_b = jnp.asarray(x1_arr)
        m1_b = jnp.asarray(m1_arr)
        out1 = (
            _pure_predict_batch_pass1(p1_gdef, p1_state, x1_b, m1_b)
            if use_pure_p1
            else predict_batch_pass1(model2.pass1, x1_b, m1_b)
        )
        on_wins.append(np.asarray(out1["onset_logits"], dtype=np.float32)[:real_n])
        st_wins.append(np.asarray(out1["staff_logits"], dtype=np.float32)[:real_n])
        sc_wins.append(np.asarray(out1["scale_logits"], dtype=np.float32)[:real_n])
        if shared_enc:
            h_np = np.asarray(out1["hidden"], dtype=np.float32)[:real_n]
            for idx_c in range(real_n):
                h1_windows.append(h_np[idx_c])

    stitched_onset, stitched_staff, scale_probs = _native.m2_stitch_pass1_predictions(
        n_total,
        starts,
        np.concatenate(on_wins, axis=0),
        np.concatenate(st_wins, axis=0),
        np.concatenate(sc_wins, axis=0),
    )
    if shared_enc:
        x1_windows.clear()

    # Structured Pass-1 decoding: chord-clustered onsets + beat subdivision DP + Viterbi physical staff
    b_pos, _, _, _, _, _ = extract_note_grid_inputs(
        ordered, pedals, grid, offset_semantics=offset_semantics
    )
    onset_beats, is_grace_p1, onset_classes, beat_modes = decode_onsets_structured(
        ordered, b_pos, stitched_onset, grid, allow_negative_lead=True
    )
    eff_grid, onset_beats, beat_modes, _lead_shift = resolve_negative_lead_effective_grid(
        grid,
        onset_beats,
        is_grace_p1,
        beat_modes,
        tempo_reference_grid=tempo_reference_grid,
    )
    staff_ids = decode_staves_viterbi(ordered, onset_beats, stitched_staff)

    # Estimate global key signature once (used both for Pass-2 pitch-spelling context & ScoreResult)
    kf, km = estimate_key_signature(ordered)

    # Deterministic whole-piece Pass-2 extra features (zero window-boundary truncation!)
    p2_cfg = getattr(model2.pass2, "config", None)
    extra_dim_p2 = int(getattr(p2_cfg, "pass2_extra_dim", 0) or 0)
    if extra_dim_p2 <= 0:
        p2_in_cfg = getattr(p2_cfg, "pass2_input_dim", None)
        if p2_in_cfg is not None:
            extra_dim_p2 = int(p2_in_cfg) - int(getattr(getattr(model2.pass1, "config", None), "input_dim", M2_PASS1_DIM))
        else:
            extra_dim_p2 = M2_PASS2_EXTRA_DIM_V4
    pass1_unc = (
        compute_pass1_uncertainty_5(stitched_onset, stitched_staff)
        if extra_dim_p2 >= M2_PASS2_EXTRA_DIM_V5
        else None
    )
    extra_full = _native.m2_build_pass2_extra_features(
        ordered,
        eff_grid,
        np.asarray(onset_beats, dtype=np.float64),
        np.asarray(staff_ids, dtype=np.int32),
        key_fifths=kf,
        key_mode=km,
        window_size=None,
        extra_dim=extra_dim_p2,
        pedals=pedals,
        offset_semantics=float(offset_semantics),
        return_aux=False,
        pass1_unc=pass1_unc,
    )

    # ---- PASS 2: duration_logits, voice_logits (+ optional ottava_logits) ----
    full_vptr = bool(getattr(model2.pass2.config, "full_window_voice_pointer", False))
    v_lb_dim = (M2_WINDOW_NOTES - 1) if full_vptr else int(getattr(model2.pass2.config, "voice_lookback", M2_VOICE_LOOKBACK))
    p2_batches = _native.m2_plan_pass2_batches(
        starts,
        h1_windows if shared_enc else x1_windows,
        m_windows,
        extra_full,
        window_notes=M2_WINDOW_NOTES,
        batch_size=int(batch_size),
    )

    du_wins: List[np.ndarray] = []
    vo_wins: List[np.ndarray] = []
    ott_wins: Optional[List[np.ndarray]] = []

    use_pure_p2 = isinstance(model2.pass2, nnx.Module) and (predict_batch_pass2 is _ORIG_PREDICT_BATCH_PASS2)
    p2_gdef, p2_state = nnx.split(model2.pass2) if use_pure_p2 else (None, None)
    exp_v_dim = (M2_WINDOW_NOTES + 2) if full_vptr else (v_lb_dim + 2)
    for x2_arr, m2_arr, real_n, _pad_b in p2_batches:
        x2_b = jnp.asarray(x2_arr)
        m2_b = jnp.asarray(m2_arr)
        out2 = (
            _pure_predict_batch_pass2(p2_gdef, p2_state, x2_b, m2_b)
            if use_pure_p2
            else predict_batch_pass2(model2.pass2, x2_b, m2_b)
        )
        du_wins.append(np.asarray(out2["duration_logits"], dtype=np.float32)[:real_n])
        vo_np = np.asarray(out2["voice_logits"], dtype=np.float32)[:real_n]
        if not use_pure_p2 and vo_np.shape[-1] > exp_v_dim:
            vo_np = np.ascontiguousarray(vo_np[..., :exp_v_dim])
        vo_wins.append(vo_np)
        if "ottava_logits" in out2 and ott_wins is not None:
            ott_wins.append(np.asarray(out2["ottava_logits"], dtype=np.float32)[:real_n])
        else:
            ott_wins = None

    x1_windows.clear()
    h1_windows.clear()
    m_windows.clear()
    del extra_full

    (
        stitched_dur,
        stitched_ott_probs,
        stitched_v_lb,
        stitched_v_spec,
    ) = _native.m2_stitch_pass2_predictions(
        n_total,
        starts,
        np.asarray(staff_ids, dtype=np.int32),
        full_vptr,
        v_lb_dim,
        np.concatenate(du_wins, axis=0),
        np.concatenate(vo_wins, axis=0),
        ottava_windows=(None if ott_wins is None else np.concatenate(ott_wins, axis=0)),
    )

    # Coupled Pass-2 decoding: top-3 duration candidates -> 3-lane voice beam -> lane-aware pedal duration refinement
    # Ensure per-note IDs are collision-free when callers omit or duplicate `NoteEvent.note_id`
    seen_note_ids: Dict[str, int] = {}
    eff_note_ids: List[str] = []
    for i, nt in enumerate(ordered):
        raw_id = str(getattr(nt, "note_id", "") or "")
        if not raw_id:
            cand_id = f"__m2_note_{i}"
            while cand_id in seen_note_ids:
                cand_id = f"{cand_id}_u"
            seen_note_ids[cand_id] = 1
            eff_note_ids.append(cand_id)
        elif raw_id in seen_note_ids:
            occ = seen_note_ids[raw_id]
            seen_note_ids[raw_id] = occ + 1
            cand_id = f"{raw_id}__dup{occ}"
            while cand_id in seen_note_ids:
                occ += 1
                cand_id = f"{raw_id}__dup{occ}"
            seen_note_ids[cand_id] = 1
            eff_note_ids.append(cand_id)
        else:
            seen_note_ids[raw_id] = 1
            eff_note_ids.append(raw_id)

    meas_arr, bib_arr, _, _ = eff_grid.beats_to_bars_and_beats(onset_beats)
    q_on_q_arr = eff_grid.beats_to_quarters(onset_beats)
    on_b_list = onset_beats.tolist() if hasattr(onset_beats, "tolist") else [float(b) for b in onset_beats]
    meas_list = meas_arr.tolist()
    bib_list = bib_arr.tolist()
    on_q_list = q_on_q_arr.tolist()

    n_ord = len(ordered)
    under_ped_arr = [False] * n_ord
    if pedals:
        ped_ivs = sorted(
            (float(p.onset_sec) - 0.07, float(p.offset_sec) + 0.07)
            for p in pedals
            if float(p.onset_sec) - 0.07 <= float(p.offset_sec) + 0.07
        )
        if ped_ivs:
            merged_p: List[Tuple[float, float]] = [ped_ivs[0]]
            for ps, pe in ped_ivs[1:]:
                if ps <= merged_p[-1][1]:
                    if pe > merged_p[-1][1]:
                        merged_p[-1] = (merged_p[-1][0], pe)
                else:
                    merged_p.append((ps, pe))
            p_lo = np.array([iv[0] for iv in merged_p], dtype=np.float64)
            p_hi = np.array([iv[1] for iv in merged_p], dtype=np.float64)
            nt_off = np.array([float(nt.offset_sec) for nt in ordered], dtype=np.float64)
            p_idx = np.searchsorted(p_lo, nt_off, side="right") - 1
            under_ped_arr = (
                (p_idx >= 0) & (nt_off <= p_hi[np.maximum(0, p_idx)])
            ).tolist()

    qnotes: List[QuantizedNote] = []
    for i, nt in enumerate(ordered):
        q_on_b = float(on_b_list[i])
        b_mode = beat_modes.get(int(math.floor(q_on_b)), "binary")
        subdiv = 3 if b_mode == "ternary" else 4

        qnotes.append(
            QuantizedNote(
                note_id=eff_note_ids[i],
                pitch=nt.pitch,
                onset_sec=nt.onset_sec,
                offset_sec=nt.offset_sec,
                velocity=nt.velocity,
                onset_beat=q_on_b,
                duration_beat=1.0,
                onset_quarter=float(on_q_list[i]),
                duration_quarter=1.0,
                measure=int(meas_list[i]),
                beat_in_measure=float(bib_list[i]),
                subdivision=subdiv,
                staff=int(staff_ids[i]) + 1,  # 1 = treble (RH), 2 = bass (LH)
                voice=1,
                under_pedal=bool(under_ped_arr[i]),
                is_grace=bool(is_grace_p1[i]),
            )
        )

    _dur_quarters, is_grace_final, _dur_classes = decode_durations_and_voices_coupled(
        ordered,
        eff_grid,
        onset_beats,
        staff_ids,
        stitched_dur,
        is_grace_p1,
        qnotes,
        acc_v_spec=stitched_v_spec,
        voice_lookback_logp=stitched_v_lb,
        full_window_pointer=full_vptr,
        pedals=pedals,
        offset_semantics=offset_semantics,
    )

    key_segments = estimate_key_segments(qnotes, initial_key=(kf, km))
    open_kf, open_km = (key_segments[0][2], key_segments[0][3]) if key_segments else (kf, km)
    note_kfs = key_fifths_for_notes(qnotes, key_segments, default_fifths=open_kf) if len(key_segments) > 1 else None
    spellings = spell_pitches_ps13(
        [qn.pitch for qn in qnotes],
        key_fifths=open_kf,
        note_key_fifths=note_kfs,
    )
    for qn, (st_ch, al, oc) in zip(qnotes, spellings):
        qn.step, qn.alter, qn.octave = st_ch, al, oc
    fix_simultaneous_augmented_unisons(
        qnotes,
        default_fifths=open_kf,
        default_mode=open_km,
        key_segments=key_segments,
    )

    legacy_grid = eff_grid.to_legacy_beat_grid()
    pedal_lines = simplify_pedals(pedals, eff_grid)
    tempo_segments = estimate_tempo_segments(eff_grid)
    metre_qpb_segments = [
        (int(seg.start_bar), int(seg.end_bar), float(seg.quarters_per_beat))
        for seg in eff_grid.metre_segments
    ]
    bar_start_quarters = [
        float(eff_grid.beat_to_quarter(float(db)))
        for db in eff_grid.downbeat_indices
    ]
    m2_metadata = {
        "model2_decoded": True,
        "model2_two_pass": True,
        "scale_probs": [float(x) for x in scale_probs],
        "num_segments": len(eff_grid.metre_segments),
        "metre_segments": eff_grid.measure_time_signatures(),
        "metre_qpb_segments": metre_qpb_segments,
        "pickup_quarters": float(eff_grid.beat_to_quarter(float(eff_grid.pickup_beats))),
        "key_segments": key_segments,
        "tempo_segments": tempo_segments,
    }
    if bar_start_quarters:
        m2_metadata["bar_start_quarters"] = bar_start_quarters
    note_ottava_probs_out: Optional[Dict[str, Tuple[float, float, float]]] = None
    if stitched_ott_probs is not None:
        note_ottava_probs_out = {
            str(qnotes[i].note_id): (
                float(stitched_ott_probs[i, 0]),
                float(stitched_ott_probs[i, 1]),
                float(stitched_ott_probs[i, 2]),
            )
            for i in range(n_total)
        }
        m2_metadata["note_ottava_probs"] = note_ottava_probs_out
    res = ScoreResult(
        beat_grid=legacy_grid,
        key_fifths=open_kf,
        key_mode=open_km,
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata=m2_metadata,
        note_ottava_probs=note_ottava_probs_out,
    )
    if return_diagnostics:
        diag: Dict[str, object] = {
            "scale_probs": [float(x) for x in scale_probs],
            "fallback_rate": float(np.mean(onset_classes == ONSET_CLASS_FALLBACK)),
            "grace_rate": float(np.mean(is_grace_final)),
            "ternary_beat_frac": (
                float(np.mean([1.0 if m == "ternary" else 0.0 for m in beat_modes.values()]))
                if beat_modes
                else 0.0
            ),
            "num_notes": n_total,
            "has_ottava_probs": bool(note_ottava_probs_out is not None),
            "effective_grid": eff_grid,
        }
        return res, diag
    return res


def decode_piece_with_model2(
    model2: TwoPassNoteRefinerNNX,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    title: str = "",
    composer: str = "",
    batch_size: int = 16,
    return_effective_grid: bool = False,
    tempo_reference_grid: Optional[BeatGridV2] = None,
) -> ScoreResult | Tuple[ScoreResult, BeatGridV2]:
    """Clean alias returning `ScoreResult` (or `(ScoreResult, eff_grid)`) from Two-Pass Model 2 inference."""
    out = predict_piece_model2(
        model2,
        notes,
        pedals,
        grid,
        offset_semantics=offset_semantics,
        title=title,
        composer=composer,
        batch_size=batch_size,
        return_diagnostics=return_effective_grid,
        tempo_reference_grid=tempo_reference_grid,
    )
    if return_effective_grid:
        assert isinstance(out, tuple)
        res, diag = out
        eff = diag.get("effective_grid", grid)
        assert isinstance(eff, BeatGridV2)
        return res, eff
    assert isinstance(out, ScoreResult)
    return out


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_model2_checkpoint(path: Path, model: TwoPassNoteRefinerNNX, config: Model2Config, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    export_cfg = Model2Config(
        window_notes=config.window_notes,
        pass1_input_dim=config.pass1_input_dim,
        pass2_input_dim=config.effective_pass2_input_dim,
        d_model=config.d_model,
        num_heads=config.num_heads,
        pass1_layers=config.pass1_layers,
        pass2_layers=config.pass2_layers,
        ffn_mult=config.ffn_mult,
        voice_dim=config.voice_dim,
        voice_lookback=config.voice_lookback,
        full_window_voice_pointer=config.full_window_voice_pointer,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
        shared_encoder=config.shared_encoder,
        enable_ottava_head=bool(config.enable_ottava_head),
        use_voice_rel_bias=bool(config.use_voice_rel_bias),
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _normalize_saved_m2_config_dict(
    raw_cfg: Optional[Mapping[str, Any]],
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize legacy v2/v3/v4 checkpoint config dicts and cross-check `pass2.in_proj` shape."""
    src = dict(raw_cfg or {})
    p2_in_actual: Optional[int] = None
    has_vptr: Optional[bool] = None
    has_ott: Optional[bool] = None
    has_vrel: Optional[bool] = None
    if isinstance(params, Mapping):
        p2 = params.get("pass2")
        if isinstance(p2, Mapping):
            ip2 = p2.get("in_proj")
            if isinstance(ip2, Mapping) and "kernel" in ip2:
                k_sh = tuple(np.asarray(ip2["kernel"]).shape)
                if len(k_sh) == 2:
                    p2_in_actual = int(k_sh[0])
            has_vptr = "voice_dist_bias" in p2
            has_ott = "ottava_head" in p2
            has_vrel = "voice_rel_pair_w" in p2

    # Legacy checkpoints omitted newer boolean flags; do NOT let v4 True defaults overwrite old configs.
    if "full_window_voice_pointer" not in src:
        src["full_window_voice_pointer"] = bool(has_vptr) if has_vptr is not None else False
    if "enable_ottava_head" not in src:
        src["enable_ottava_head"] = bool(has_ott) if has_ott is not None else False
    if "use_voice_rel_bias" not in src:
        src["use_voice_rel_bias"] = bool(has_vrel) if has_vrel is not None else False

    p1_dim = int(src.get("pass1_input_dim", M2_PASS1_DIM))
    d_m = int(src.get("d_model", 192))
    is_shared = bool(src.get("shared_encoder", False))
    legacy_v3_flag = src.pop("use_v3_dur_features", None)

    if "pass2_input_dim" not in src:
        if p2_in_actual is not None:
            src["pass2_input_dim"] = int(p2_in_actual)
        elif legacy_v3_flag is True:
            src["pass2_input_dim"] = (d_m + M2_PASS2_EXTRA_DIM_V3) if is_shared else M2_PASS2_DIM_V3
        else:
            src["pass2_input_dim"] = (d_m + M2_PASS2_EXTRA_DIM) if is_shared else M2_PASS2_DIM
    elif legacy_v3_flag is True and int(src["pass2_input_dim"]) in (M2_PASS2_DIM, d_m + M2_PASS2_EXTRA_DIM):
        src["pass2_input_dim"] = (d_m + M2_PASS2_EXTRA_DIM_V3) if is_shared else M2_PASS2_DIM_V3

    out = {k: v for k, v in src.items() if k in Model2Config.__dataclass_fields__}
    out["compute_dtype"] = "float32"

    # Cross-check config pass2_input_dim against actual serialized parameter tensor when available.
    cfg_check = Model2Config(**out)
    if p2_in_actual is not None and int(cfg_check.effective_pass2_input_dim) != int(p2_in_actual):
        raise ValueError(
            f"Saved checkpoint config pass2_input_dim={out.get('pass2_input_dim')} "
            f"(effective={cfg_check.effective_pass2_input_dim}) mismatches actual pass2.in_proj.kernel shape[0]={p2_in_actual}."
        )
    _ = p1_dim
    return out


def load_model2_checkpoint(path: Path) -> Tuple[TwoPassNoteRefinerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = _normalize_saved_m2_config_dict(payload.get("config", {}), payload.get("params"))
    src_cfg = Model2Config(**raw_cfg)
    if src_cfg.effective_extra_dim == M2_PASS2_EXTRA_DIM_V3:
        # Strictly auto-upgrade archived 97-dim v3 checkpoints -> 102-dim v4 (zero-padded cols 97:102)
        v4_in_dim = (int(src_cfg.d_model) + M2_PASS2_EXTRA_DIM_V4) if src_cfg.shared_encoder else M2_PASS2_DIM_V4
        v4_cfg = Model2Config(
            **{
                **raw_cfg,
                "pass2_input_dim": v4_in_dim,
            }
        )
        model = TwoPassNoteRefinerNNX(v4_cfg, rngs=nnx.Rngs(0))
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)
        merged_p, migrated_keys = merge_model2_init_params(
            nnx.to_pure_dict(params),
            payload["params"],
            allow_v3_expansion=True,
        )
        if len(migrated_keys) != 1 or not str(migrated_keys[0]).startswith("pass2.in_proj.kernel("):
            raise ValueError(
                f"Fail-closed 97->102 load rejected corrupted/incomplete v3 checkpoint '{path}': "
                f"expected strictly ['pass2.in_proj.kernel(...)'], got migrated_keys={migrated_keys!r}."
            )
        nnx.replace_by_pure_dict(params, merged_p)
        model = nnx.merge(graphdef, params, rest)
        return model, payload.get("extra", {})

    model = TwoPassNoteRefinerNNX(src_cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


# ---------------------------------------------------------------------------
# Dataset Caching, Multiprocessing Sampler, and Static Dev Sets
# ---------------------------------------------------------------------------
@dataclass
class _M2CachedPiece:
    piece_id: str
    split: str
    notes: List[NoteEvent]
    pedals: List[PedalInterval]
    score_refs: List[Optional[ScoreNoteRef]]
    ref_pulses: np.ndarray
    oracle_grid: BeatGridV2
    pred_grid: Optional[BeatGridV2]
    offset_semantics: float
    key_fifths: int = 0
    key_mode: str = "major"
    source_kind: str = "asap_clean"
    oof_p1_oracle: Optional[Tuple[Any, ...]] = None
    oof_p1_pred: Optional[Tuple[Any, ...]] = None


def _beatgrid_from_cache_entry(val: Any) -> Optional[BeatGridV2]:
    if isinstance(val, BeatGridV2):
        return val
    if isinstance(val, Mapping):
        beats_sec = [float(x) for x in val.get("beats_sec", ())]
        if len(beats_sec) < 4:
            return None
        dbs = [int(x) for x in val.get("downbeat_indices", [0])]
        raw_segs = val.get("metre_segments", ())
        segs = []
        for s in raw_segs:
            if isinstance(s, MetreSegment):
                segs.append(s)
            elif isinstance(s, Mapping):
                segs.append(
                    MetreSegment(
                        start_bar=int(s["start_bar"]),
                        end_bar=int(s["end_bar"]),
                        pulse_grouping_id=int(s["pulse_grouping_id"]),
                        written_ts_id=int(s["written_ts_id"]),
                        quarters_per_beat=float(s["quarters_per_beat"]),
                    )
                )
        if not segs:
            segs = [MetreSegment(0, max(1, len(dbs) + 1), 2, 0, 1.0)]
        confs = [float(c) for c in val.get("beat_confidences", [1.0] * len(beats_sec))]
        return BeatGridV2(
            beats_sec=beats_sec,
            downbeat_indices=dbs,
            metre_segments=segs,
            pickup_beats=int(val.get("pickup_beats", dbs[0] if dbs else 0)),
            tempo_bpm_median=float(val.get("tempo_bpm_median", 120.0)),
            beat_confidences=confs,
        )
    return None


VALID_GRID_ARTIFACT_KINDS: Tuple[str, ...] = (
    "true_oof",
    "frozen_teacher_prediction",
    "production_dev_prediction",
    "oracle_or_perturbed",
)


def _extract_grid_cache_artifact_kind(payload: Mapping[str, Any]) -> Optional[str]:
    """Extract and consistency-check `artifact_kind` across 1A provenance, top-level, and extra metadata."""
    cands: List[Tuple[str, str]] = []
    top_v = payload.get("artifact_kind")
    if top_v is not None and str(top_v).strip():
        cands.append(("top", str(top_v).strip()))
    prov = payload.get("provenance")
    if isinstance(prov, Mapping):
        pv = prov.get("artifact_kind")
        if pv is not None and str(pv).strip():
            cands.append(("provenance", str(pv).strip()))
    extra = payload.get("extra")
    if isinstance(extra, Mapping):
        ev = extra.get("artifact_kind")
        if ev is not None and str(ev).strip():
            cands.append(("extra", str(ev).strip()))
    if not cands:
        return None
    uniq = {val for _, val in cands}
    if len(uniq) > 1:
        raise ValueError(f"Conflicting grid cache artifact_kind metadata: {cands}")
    kind = cands[0][1]
    if kind not in VALID_GRID_ARTIFACT_KINDS:
        raise ValueError(
            f"Unsupported grid cache artifact_kind={kind!r}; expected one of {VALID_GRID_ARTIFACT_KINDS}."
        )
    return kind


def save_oof_prod_grid_cache(
    cache_path: Path,
    grid_map: Mapping[Tuple[str, str], BeatGridV2],
    *,
    manifest_path: Path,
    artifact_kind: Optional[str] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save manifest-bound OOF/teacher production BeatGridV2 cache atomically."""
    if artifact_kind is not None and str(artifact_kind) not in VALID_GRID_ARTIFACT_KINDS:
        raise ValueError(
            f"Invalid artifact_kind={artifact_kind!r}; expected one of {VALID_GRID_ARTIFACT_KINDS}."
        )
    extra_dict = dict(extra_meta) if extra_meta is not None else {}
    if artifact_kind is not None and "artifact_kind" in extra_dict:
        if str(extra_dict["artifact_kind"]) != str(artifact_kind):
            raise ValueError(
                f"Conflicting artifact_kind={artifact_kind!r} vs extra_meta['artifact_kind']={extra_dict['artifact_kind']!r}"
            )
    eff_kind = str(artifact_kind) if artifact_kind is not None else (
        str(extra_dict["artifact_kind"]) if extra_dict.get("artifact_kind") is not None else None
    )
    if eff_kind is not None and eff_kind not in VALID_GRID_ARTIFACT_KINDS:
        raise ValueError(f"Invalid artifact_kind={eff_kind!r}; expected one of {VALID_GRID_ARTIFACT_KINDS}.")

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fp = compute_protected_works_fingerprint(Path(manifest_path))
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "protected_manifest_sha256": fp,
        "extra": extra_dict,
        "grids": dict(grid_map),
    }
    if eff_kind is not None:
        payload["artifact_kind"] = eff_kind
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(cache_path)
    return cache_path


def _load_oof_prod_grid_cache_with_meta(
    cache_path: Path,
    *,
    manifest_path: Path,
    expected_grid_artifact_kind: Optional[str] = None,
) -> Tuple[Dict[Tuple[str, str], BeatGridV2], Optional[str], Optional[Tuple[str, ...]]]:
    """Load and verify OOF/teacher production BeatGridV2 cache in a single read, returning `(grids, artifact_kind, allowed_splits)`."""
    if expected_grid_artifact_kind is not None and str(expected_grid_artifact_kind) not in VALID_GRID_ARTIFACT_KINDS:
        raise ValueError(
            f"Unsupported expected_grid_artifact_kind={expected_grid_artifact_kind!r}; "
            f"expected one of {VALID_GRID_ARTIFACT_KINDS}."
        )
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"OOF production grid cache not found: {cache_path}")
    if cache_path.suffix.lower() == ".json":
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid OOF production grid cache payload in {cache_path}")

    actual_kind = _extract_grid_cache_artifact_kind(payload)
    if actual_kind == "oracle_or_perturbed" and expected_grid_artifact_kind != "oracle_or_perturbed":
        raise ValueError(
            f"Grid cache {cache_path} declares artifact_kind='oracle_or_perturbed', "
            f"which is disallowed unless expected_grid_artifact_kind='oracle_or_perturbed'."
        )
    if expected_grid_artifact_kind is not None:
        if actual_kind is None:
            raise ValueError(
                f"Grid cache {cache_path} is missing required 'artifact_kind' provenance "
                f"(expected {expected_grid_artifact_kind!r})."
            )
        if actual_kind != str(expected_grid_artifact_kind):
            raise ValueError(
                f"Grid cache {cache_path} has artifact_kind={actual_kind!r}, "
                f"expected {expected_grid_artifact_kind!r}."
            )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split_by_pid = {
        str(r.get("piece_id", "")): str(r.get("split", ""))
        for r in manifest.get("rows", [])
        if r.get("piece_id")
    }
    wid_by_pid = {
        str(r.get("piece_id", "")): str(r.get("canonical_work_id", ""))
        for r in manifest.get("rows", [])
        if r.get("piece_id") and r.get("canonical_work_id")
    }
    protected_pids = {
        pid for pid, spl in split_by_pid.items() if spl in ("heldout_eval", "excluded_overlap")
    }

    # Accept 1A `build_oof_production_grid_cache` provenance schema directly
    if isinstance(payload.get("provenance"), Mapping) and isinstance(payload.get("items"), (list, tuple)):
        from .beat_metre_nnx import validate_oof_production_grid_cache

        prov = validate_oof_production_grid_cache(dict(payload), manifest_path=Path(manifest_path))
        raw_allowed = prov.get("allowed_splits")
        allowed_splits = tuple(str(x) for x in raw_allowed) if raw_allowed is not None else None
        items_list = payload.get("items", ())
        if actual_kind == "production_dev_prediction":
            if (allowed_splits is not None and any(s != "internal_dev" for s in allowed_splits)) or any(
                (not isinstance(it, Mapping))
                or (split_by_pid.get(str(it.get("piece_id", ""))) != "internal_dev")
                or (str(it.get("split", "")) != "internal_dev")
                for it in items_list
            ):
                raise ValueError(
                    f"Grid cache {cache_path} declares artifact_kind='production_dev_prediction' but contains non-internal_dev entries."
                )
        elif actual_kind == "true_oof":
            has_train_item = any(
                isinstance(it, Mapping) and (str(it.get("split", "")) == "train" or split_by_pid.get(str(it.get("piece_id", ""))) == "train")
                for it in items_list
            )
            has_ext_item = any(
                isinstance(it, Mapping) and str(it.get("source_kind", "")).startswith("ext_")
                for it in items_list
            )
            has_fold_bound = bool(prov.get("fold_piece_ids")) or bool(prov.get("fold_work_ids"))
            if (prov.get("oof_membership_verified") is not True) or not has_train_item or not has_fold_bound or has_ext_item:
                raise ValueError(
                    f"Grid cache {cache_path} declares artifact_kind='true_oof' without verified OOF train coverage "
                    f"(oof_membership_verified={prov.get('oof_membership_verified')!r}, has_train_item={has_train_item}, "
                    f"has_fold_bound={has_fold_bound}, has_ext_item={has_ext_item})."
                )

        out: Dict[Tuple[str, str], BeatGridV2] = {}
        for it in items_list:
            if not isinstance(it, Mapping):
                continue
            pid = str(it.get("piece_id", ""))
            skind = str(it.get("source_kind", "asap_clean")).strip() or "asap_clean"
            if pid in protected_pids:
                raise ValueError(f"OOF grid cache contains protected piece_id {pid!r}; refusing leaky cache!")
            bg = _beatgrid_from_cache_entry(it.get("pred_grid"))
            if bg is not None and len(bg.beats_sec) >= 4:
                out[(pid, skind)] = bg
        return out, actual_kind, allowed_splits

    exp_fp = compute_protected_works_fingerprint(Path(manifest_path))
    act_fp = str(payload.get("protected_manifest_sha256", ""))
    if act_fp != exp_fp:
        raise ValueError(
            f"OOF grid cache anti-leakage fingerprint mismatch ({act_fp[:12]} != {exp_fp[:12]}) "
            f"against split manifest {manifest_path}"
        )

    raw_grids = payload.get("grids", {})
    out = {}
    if isinstance(raw_grids, Mapping):
        for raw_k, raw_v in raw_grids.items():
            if isinstance(raw_k, tuple) and len(raw_k) == 2:
                pid, skind = str(raw_k[0]), str(raw_k[1])
            elif isinstance(raw_k, str) and "::" in raw_k:
                pid, skind = raw_k.split("::", 1)
            else:
                pid, skind = str(raw_k), "asap_clean"
            if pid in protected_pids:
                raise ValueError(f"OOF grid cache contains protected piece_id {pid!r}; refusing leaky cache!")
            bg = _beatgrid_from_cache_entry(raw_v)
            if bg is not None and len(bg.beats_sec) >= 4:
                out[(pid, skind)] = bg

    if actual_kind == "production_dev_prediction":
        bad_non_dev = [pid for pid, _ in out if split_by_pid.get(pid) != "internal_dev"]
        if bad_non_dev:
            raise ValueError(
                f"Grid cache {cache_path} declares artifact_kind='production_dev_prediction' "
                f"but contains {len(bad_non_dev)} non-internal_dev entries (e.g. {bad_non_dev[:3]})."
            )
    elif actual_kind == "true_oof":
        extra_d = payload.get("extra") if isinstance(payload.get("extra"), Mapping) else {}
        raw_oof_ok = payload.get("oof_membership_verified", extra_d.get("oof_membership_verified", False))
        oof_ok = raw_oof_ok is True
        has_train = any(split_by_pid.get(pid) == "train" for pid, _ in out)
        if not oof_ok or not has_train:
            raise ValueError(
                f"Legacy grid cache {cache_path} cannot satisfy artifact_kind='true_oof' without "
                f"oof_membership_verified=True and train coverage (oof_ok={raw_oof_ok!r}, has_train={has_train})."
            )
        raw_fold_p = payload.get("fold_piece_ids", extra_d.get("fold_piece_ids"))
        if raw_fold_p is None:
            raw_fold_p = payload.get("oof_piece_ids", extra_d.get("oof_piece_ids"))
        legacy_fold_pids: Optional[Set[str]] = (
            {str(x) for x in raw_fold_p} if isinstance(raw_fold_p, (list, tuple, set)) else None
        )
        raw_fold_w = payload.get("fold_work_ids", extra_d.get("fold_work_ids"))
        if raw_fold_w is None:
            raw_fold_w = payload.get("oof_work_ids", extra_d.get("oof_work_ids"))
        legacy_fold_wids: Optional[Set[str]] = (
            {str(x) for x in raw_fold_w} if isinstance(raw_fold_w, (list, tuple, set)) else None
        )
        raw_verified_ext = payload.get("verified_oof_entries", extra_d.get("verified_oof_entries"))
        verified_ext_entries: Set[Any] = set()
        if isinstance(raw_verified_ext, Mapping):
            for k_raw, v_flag in raw_verified_ext.items():
                if v_flag is True:
                    verified_ext_entries.add(tuple(str(p) for p in k_raw) if isinstance(k_raw, (list, tuple)) else k_raw)
        elif isinstance(raw_verified_ext, (list, tuple, set)):
            for x in raw_verified_ext:
                verified_ext_entries.add(tuple(str(p) for p in x) if isinstance(x, (list, tuple)) else x)
        for pid, skind in out:
            mspl = split_by_pid.get(pid)
            is_ext = skind.startswith("ext_") or (mspl not in ("train", "internal_dev"))
            if is_ext:
                in_verified_ext = (pid in verified_ext_entries) or ((pid, skind) in verified_ext_entries) or (f"{pid}::{skind}" in verified_ext_entries)
                if not in_verified_ext:
                    raise ValueError(
                        f"Legacy grid cache {cache_path} with artifact_kind='true_oof' contains unverified/unknown or external entry "
                        f"({pid!r}, {skind!r}); use artifact_kind='frozen_teacher_prediction' for unverified or external predictions."
                    )
            elif mspl == "train":
                if legacy_fold_pids is not None and pid not in legacy_fold_pids:
                    raise ValueError(
                        f"Legacy grid cache {cache_path} with artifact_kind='true_oof' contains train entry {pid!r} "
                        f"outside declared fold_piece_ids."
                    )
                if legacy_fold_wids is not None:
                    wid_m = wid_by_pid.get(pid, "")
                    if not wid_m or wid_m not in legacy_fold_wids:
                        raise ValueError(
                            f"Legacy grid cache {cache_path} with artifact_kind='true_oof' contains train entry {pid!r} "
                            f"(work_id={wid_m!r}) outside declared fold_work_ids."
                        )
    return out, actual_kind, None


def load_oof_prod_grid_cache(
    cache_path: Path,
    *,
    manifest_path: Path,
    expected_grid_artifact_kind: Optional[str] = None,
) -> Dict[Tuple[str, str], BeatGridV2]:
    """Load and anti-leakage verify an OOF/teacher production BeatGridV2 cache (`1A` contract or legacy dict)."""
    grids, _, _ = _load_oof_prod_grid_cache_with_meta(
        cache_path,
        manifest_path=manifest_path,
        expected_grid_artifact_kind=expected_grid_artifact_kind,
    )
    return grids


def _match_tx_notes_to_score_refs(piece: AsapPiece, tx_notes: Sequence[NoteEvent]) -> List[Optional[ScoreNoteRef]]:
    from ..eval import _match_transcribed_to_clean

    tx_to_clean, _, _, _ = _match_transcribed_to_clean(piece.notes, tx_notes)
    refs: List[Optional[ScoreNoteRef]] = []
    for i in range(len(tx_notes)):
        ci = tx_to_clean.get(i)
        if ci is None:
            refs.append(None)
            continue
        sid = piece.perf_to_score_id.get(piece.notes[ci].note_id)
        refs.append(piece.score_notes.get(sid) if sid else None)
    return refs


_M2_FORK_CTX: Dict[str, object] = {}


def _precompute_m1_grids_worker(
    model1_ckpt_str: str,
    payload_items: List[Tuple[str, str, float, List[NoteEvent], List[PedalInterval]]],
    *,
    beat_metre_ckpt_str: Optional[str] = None,
) -> Dict[Tuple[str, str], BeatGridV2]:
    """Run production `infer_production_beatgrid` in an isolated `spawn` child process so parent remains CUDA-free before `fork`."""
    from .beat_metre_nnx import load_beat_metre_checkpoint
    from .eval_m2 import infer_production_beatgrid
    from .train_model1 import load_model1_checkpoint

    m1_model, m1_extra = load_model1_checkpoint(Path(model1_ckpt_str))
    bm_model = load_beat_metre_checkpoint(Path(beat_metre_ckpt_str))[0] if beat_metre_ckpt_str else None

    out: Dict[Tuple[str, str], BeatGridV2] = {}
    for pid, skind, sem, nts, pds in payload_items:
        try:
            pg = infer_production_beatgrid(
                nts,
                pds,
                model1=m1_model,
                model1_extra=m1_extra,
                beat_metre_model=bm_model,
                offset_semantics=float(sem),
            )
            if len(pg.beats_sec) >= 4:
                out[(pid, skind)] = pg
        except Exception as exc:
            if isinstance(exc, ValueError) and "input_dim" in str(exc):
                raise
            warnings.warn(
                f"Precompute infer_production_beatgrid failed for {(pid, skind)}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return out


def _precompute_pass1_oof_worker(
    model2_ckpt_str: str,
    payload_items: List[Tuple[str, str, float, str, List[NoteEvent], List[PedalInterval], BeatGridV2]],
    batch_size: int = 16,
    *,
    fail_on_error: bool = False,
) -> Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]]:
    """Run stitched structured Pass 1 (`decode_onsets_structured` + `decode_staves_viterbi`) in a `spawn` child."""
    from concurrent.futures import ThreadPoolExecutor

    m2_model, _ = load_model2_checkpoint(Path(model2_ckpt_str))
    tri_w = np.minimum(
        np.arange(1, M2_WINDOW_NOTES + 1, dtype=np.float32),
        np.arange(M2_WINDOW_NOTES, 0, -1, dtype=np.float32),
    )
    tri_w = np.maximum(0.1, tri_w / (M2_WINDOW_NOTES * 0.5))

    stitched_jobs: List[
        Tuple[Tuple[str, str, str], List[NoteEvent], BeatGridV2, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    errors: List[str] = []
    for pid, skind, sem, gtag, nts, pds, grid in payload_items:
        n_total = len(nts)
        if n_total == 0:
            errors.append(f"({pid!r}, {skind!r}, {gtag!r}): empty notes")
            continue
        try:
            b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(nts, pds, grid, offset_semantics=sem)
            starts = list(range(0, max(1, n_total - M2_WINDOW_NOTES + 1), M2_STRIDE_NOTES))
            if not starts or starts[-1] + M2_WINDOW_NOTES < n_total:
                last_s = max(0, n_total - M2_WINDOW_NOTES)
                if not starts or last_s != starts[-1]:
                    starts.append(last_s)

            acc_onset = np.zeros((n_total, NUM_ONSET_CLASSES), dtype=np.float64)
            acc_staff = np.zeros((n_total, 2), dtype=np.float64)
            w_node = np.zeros((n_total,), dtype=np.float64)

            for b0 in range(0, len(starts), batch_size):
                chunk = starts[b0 : b0 + batch_size]
                real_n = len(chunk)
                xs, ms = [], []
                for s in chunk:
                    e = min(n_total, s + M2_WINDOW_NOTES)
                    xw, mw = encode_note_window_features(
                        nts[s:e],
                        pds,
                        b_pos[s:e],
                        bib[s:e],
                        ibis[s:e],
                        g_ids[s:e],
                        qpbs[s:e],
                        confs[s:e],
                        offset_semantics=sem,
                    )
                    xs.append(xw)
                    ms.append(mw)
                while len(xs) < batch_size:
                    xs.append(xs[-1])
                    ms.append(ms[-1])
                out1 = predict_batch_pass1(m2_model.pass1, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ms)))
                on_np = np.asarray(out1["onset_logits"][:real_n], dtype=np.float32)
                st_np = np.asarray(out1["staff_logits"][:real_n], dtype=np.float32)
                for idx_c, s in enumerate(chunk):
                    cnt = min(M2_WINDOW_NOTES, n_total - s)
                    ww = tri_w[:cnt]
                    if s == 0:
                        ww = np.maximum(ww, 0.5)
                    if s + cnt >= n_total:
                        ww = np.maximum(ww, 0.5)
                    acc_onset[s : s + cnt] += on_np[idx_c, :cnt] * ww[:, None]
                    acc_staff[s : s + cnt] += st_np[idx_c, :cnt] * ww[:, None]
                    w_node[s : s + cnt] += ww

            w_node = np.maximum(w_node, 1e-6)
            stitched_jobs.append((
                (pid, skind, gtag),
                nts,
                grid,
                b_pos,
                (acc_onset / w_node[:, None]).astype(np.float32),
                (acc_staff / w_node[:, None]).astype(np.float32),
            ))
        except Exception as exc:
            errors.append(f"({pid!r}, {skind!r}, {gtag!r}): {exc!r}")

    def _dec(row):
        key, nts, grid, b_pos, s_on, s_st = row
        try:
            ob, _, _, _ = decode_onsets_structured(nts, b_pos, s_on, grid, allow_negative_lead=True)
            st = decode_staves_viterbi(nts, ob, s_st)
            unc = compute_pass1_uncertainty_5(s_on, s_st)
            return True, key, (ob.astype(np.float32), st.astype(np.int8), unc.astype(np.float32))
        except Exception as exc:
            return False, key, repr(exc)

    out: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for ok, key, res_val in ex.map(_dec, stitched_jobs):
            if ok:
                out[key] = res_val
            else:
                errors.append(f"{key!r}: {res_val}")
    if errors:
        msg = f"Pass-1 OOF precomputation encountered {len(errors)} error(s): {errors[:3]}"
        if fail_on_error:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return out


def _simulate_sustain_extension_notes(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    rng: np.random.Generator,
) -> List[NoteEvent]:
    """Simulate v0.4.0 acoustic sustain-extended offsets + slight onset/offset/velocity noise on clean MIDI."""
    n = len(notes)
    if n == 0:
        return []
    ons = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    offs = np.array([nt.offset_sec for nt in notes], dtype=np.float64)
    pitches = np.array([nt.pitch for nt in notes], dtype=np.int32)
    vels = np.array([nt.velocity for nt in notes], dtype=np.float64)

    if pedals:
        p_on = np.array([p.onset_sec for p in pedals], dtype=np.float64)
        p_off = np.array([p.offset_sec for p in pedals], dtype=np.float64)
        p_idx = np.searchsorted(p_on, offs + 0.02, side="right") - 1
        in_p = (p_idx >= 0) & (offs <= p_off[np.maximum(0, p_idx)])
        offs = np.where(in_p, np.maximum(offs, p_off[np.maximum(0, p_idx)]), offs)

        order_p = np.lexsort((ons, pitches))
        sp_p = pitches[order_p]
        sp_on = ons[order_p]
        same_n = sp_p[:-1] == sp_p[1:]
        if np.any(same_n):
            ci = order_p[:-1][same_n]
            offs[ci] = np.minimum(offs[ci], np.maximum(ons[ci] + 0.03, sp_on[1:][same_n] - 0.01))

    ons = np.maximum(0.0, ons + rng.normal(0.0, 0.006, size=n))
    offs = np.maximum(ons + 0.03, offs + rng.normal(0.0, 0.018, size=n))
    vels = np.clip(np.rint(vels + rng.normal(0.0, 6.0, size=n)), 1, 127).astype(np.int32)
    return [
        NoteEvent(float(ons[i]), float(offs[i]), int(pitches[i]), int(vels[i]), notes[i].note_id)
        for i in range(n)
    ]


_NOISY_ONSET_JITTERS = np.array([-0.25, -1.0 / 6.0, -0.125, 0.125, 1.0 / 6.0, 0.25], dtype=np.float64)


def _collect_manifest_protected_eq_keys(manifest_path: Optional[Path]) -> Set[str]:
    """Build equivalence keys for all heldout/excluded/internal_dev works in the split manifest."""
    if manifest_path is None:
        return set()
    from .split_policy import canonical_work_equiv_keys
    from .splits import canonical_work_id

    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: Set[str] = set()
    for row in data.get("rows", []):
        if str(row.get("split", "")) in ("heldout_eval", "excluded_overlap", "internal_dev"):
            wid = str(
                row.get("canonical_work_id")
                or canonical_work_id(str(row.get("composer", "")), str(row.get("title", "")))
            )
            if wid:
                out.update(k for k in canonical_work_equiv_keys(wid) if k and k != "::")
    return out


def _collect_reserved_dev_exclusions(
    reserved_dev_8vb_manifest: Optional[Path],
    *,
    manifest_path: Path,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Load and fingerprint-validate reserved 8vb dev exclusion keys `(eq_keys, work_ids, score_keys)`."""
    if reserved_dev_8vb_manifest is None:
        return set(), set(), set()
    rm_path = Path(reserved_dev_8vb_manifest)
    if not rm_path.is_file():
        raise FileNotFoundError(f"Requested reserved 8vb dev manifest does not exist: {rm_path}")
    rm_payload = json.loads(rm_path.read_text(encoding="utf-8"))
    exp_fp = compute_protected_works_fingerprint(manifest_path)
    act_fp = str(rm_payload.get("protected_manifest_sha256", ""))
    if act_fp != exp_fp:
        raise ValueError(f"Reserved 8vb dev manifest fingerprint mismatch ({act_fp[:12]} != {exp_fp[:12]})")

    from .split_policy import canonical_work_equiv_keys

    eq_keys: Set[str] = set()
    wids: Set[str] = set()
    score_keys: Set[str] = set()
    for rw in rm_payload.get("reserved_works", []):
        eq_v = str(rw.get("work_equiv_key", "")).strip()
        wid_v = str(rw.get("canonical_work_id", "")).strip()
        if eq_v:
            eq_keys.add(eq_v)
        if wid_v:
            eq_keys.update(k for k in canonical_work_equiv_keys(wid_v) if k and k != "::")
            wids.add(wid_v)
        for sk_field in ("key", "rel_path", "score_id"):
            sv = str(rw.get(sk_field, "")).strip()
            if sv:
                score_keys.add(sv)
    return eq_keys, wids, score_keys


def _load_pdmx_scores_with_ottava(
    pdmx_clean_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    max_scores: Optional[int] = None,
    ottava_sidecar: Optional[Any] = None,
    reserved_eq_keys: Optional[Set[str]] = None,
    reserved_wids: Optional[Set[str]] = None,
    reserved_score_keys: Optional[Set[str]] = None,
    protected_eq_keys: Optional[Set[str]] = None,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
) -> List[Tuple[List[Any], List[ScoreNote], bool]]:
    """Load PDMX clean scores with optional manifest-validated ottava label attachment & strict dev/reserved exclusion."""
    eff_prot_eq = set(protected_eq_keys) if protected_eq_keys is not None else _collect_manifest_protected_eq_keys(manifest_path)
    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
        )
    has_exclusions = bool(reserved_eq_keys or reserved_wids or reserved_score_keys or eff_prot_eq or exclusion_filter is not None)
    if ottava_sidecar is None and not has_exclusions and max_scores is None:
        return load_pdmx_scores(pdmx_clean_dir, manifest_path=manifest_path, max_scores=max_scores)

    from .ottava_labels import attach_ottava_to_pdmx_notes
    from .pdmx_filter import resolve_pdmx_shards
    from .split_policy import canonical_work_equiv_keys
    from .splits import canonical_work_id
    from .synth import ScoreBar
    import gzip

    pdmx_clean_dir = Path(pdmx_clean_dir)
    if not pdmx_clean_dir.is_dir():
        return []
    cap = int(max_scores) if max_scores is not None else None
    if cap is not None and cap <= 0:
        return []

    shard_paths = resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path)
    ottava_8vb_scores: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    regular_scores: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if exclusion_filter is not None and exclusion_filter.is_record_excluded(rec):
                    continue
                sid = str(rec.get("score_id", ""))
                wid = str(
                    rec.get("canonical_work_id")
                    or canonical_work_id(str(rec.get("composer", "")), str(rec.get("title", "")))
                )
                eq_keys = canonical_work_equiv_keys(wid) if wid else frozenset()
                if (
                    (reserved_score_keys and (sid in reserved_score_keys or f"pdmx::{sid}" in reserved_score_keys))
                    or (reserved_wids and wid in reserved_wids)
                    or (reserved_eq_keys and bool(eq_keys & reserved_eq_keys))
                    or (eff_prot_eq and bool(eq_keys & eff_prot_eq))
                ):
                    continue
                sidecar_entry = ottava_sidecar.lookup(key=f"pdmx::{sid}", rel_path=sid) if ottava_sidecar is not None else None
                raw_notes = rec["notes"]
                if cap is not None and (len(ottava_8vb_scores) + len(regular_scores)) >= cap:
                    # Reserve capacity for 8vb-bearing scores across all shards before evicting non-8vb fillers
                    maybe_inline_8vb = any(len(n) >= 7 and int(n[5]) == -1 and bool(n[6]) for n in raw_notes)
                    if sidecar_entry is None and not maybe_inline_8vb:
                        continue
                bars = [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                notes = [
                    ScoreNote(
                        float(n[0]),
                        float(n[1]),
                        int(n[2]),
                        int(n[3]),
                        int(n[4]),
                        int(n[5]) if len(n) >= 7 else 0,
                        bool(n[6]) if len(n) >= 7 else False,
                    )
                    for n in raw_notes
                ]
                if sidecar_entry is not None and not any(n.ottava_mask for n in notes):
                    notes = attach_ottava_to_pdmx_notes(notes, sidecar_entry)
                ts_set = {(b.ts_num, b.ts_den) for b in bars}
                is_rare = (len(ts_set) > 1) or any(t not in ((4, 4), (3, 4), (2, 4)) for t in ts_set)
                has_8vb = any(int(n.ottava_shift) == -1 and n.ottava_mask for n in notes)
                if has_8vb:
                    ottava_8vb_scores.append((bars, notes, is_rare))
                    if cap is not None and len(ottava_8vb_scores) >= cap:
                        return ottava_8vb_scores[:cap]
                elif cap is None or (len(ottava_8vb_scores) + len(regular_scores)) < cap:
                    regular_scores.append((bars, notes, is_rare))
    combined = ottava_8vb_scores + regular_scores
    return combined[:cap] if cap is not None else combined


def _sample_correlated_pass1_uncertainty(
    rng: np.random.Generator,
    noisy_st: np.ndarray,
    flip_mask: np.ndarray,
    jit_mask: np.ndarray,
    is_grace_mask: np.ndarray,
    unc_stats: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Sample correlated realistic `(p_lh, top1, ent_norm, p_fallback, p_grace)` [N, 5] f32.

    Uses empirical stratified OOF Pass-1 banks loaded from `--oof-pass1-map` when available;
    otherwise uses a correlated analytical Beta/logistic-normal fallback (never constant dummies).
    """
    n = int(noisy_st.shape[0])
    if n == 0:
        return np.zeros((0, M2_PASS1_UNC_DIM), dtype=np.float32)
    out = np.empty((n, M2_PASS1_UNC_DIM), dtype=np.float32)

    banks = unc_stats.get("banks") if isinstance(unc_stats, Mapping) else None
    if isinstance(banks, Mapping) and banks.get("clean_rh") is not None:
        def _draw(bank_key: str, count: int) -> np.ndarray:
            arr = banks.get(bank_key)
            if arr is None or len(arr) == 0:
                arr = banks.get("all")
            if arr is None or len(arr) == 0:
                raise RuntimeError(f"Empty empirical uncertainty bank {bank_key!r}")
            idx = rng.integers(0, len(arr), size=count)
            return np.asarray(arr[idx], dtype=np.float32)

        for lh_flag in (0, 1):
            lh_m = (noisy_st == lh_flag) & (~is_grace_mask)
            for fl_flag, fl_tag in ((False, "clean"), (True, "flip")):
                for jt_flag, jt_tag in ((False, ""), (True, "_jit")):
                    m = lh_m & (flip_mask == fl_flag) & (jit_mask == jt_flag)
                    cnt = int(np.sum(m))
                    if cnt > 0:
                        k = f"{fl_tag}{jt_tag}_{'lh' if lh_flag == 1 else 'rh'}"
                        if k not in banks or len(banks[k]) < 16:
                            k = f"{fl_tag}_{'lh' if lh_flag == 1 else 'rh'}"
                        out[m] = _draw(k, cnt)
        g_cnt = int(np.sum(is_grace_mask))
        if g_cnt > 0:
            out[is_grace_mask] = _draw("grace" if ("grace" in banks and len(banks["grace"]) >= 16) else "all", g_cnt)
        out = np.clip(out, 0.0, 1.0)
        out[out == 0.0] = 0.0
        return out

    z = rng.standard_normal(size=(n, 3))
    st_sign = np.where(noisy_st == 1, 1.0, -1.0)
    st_mag = np.where(flip_mask, rng.uniform(0.2, 2.2, size=n), rng.uniform(2.0, 6.0, size=n))
    st_logit = st_sign * (st_mag + 0.6 * z[:, 0])
    p_lh = 1.0 / (1.0 + np.exp(-np.clip(st_logit, -20.0, 20.0)))
    conf_base = np.where(
        is_grace_mask,
        rng.beta(2.2, 3.0, size=n),
        np.where(jit_mask, rng.beta(3.0, 2.5, size=n), rng.beta(8.0, 1.6, size=n)),
    )
    top1 = np.clip(conf_base + 0.04 * z[:, 1], 0.08, 0.999)
    ent_norm = np.clip((1.0 - top1) * rng.uniform(0.45, 0.85, size=n) + 0.03 * np.abs(z[:, 2]), 0.001, 0.99)
    p_fb = np.clip(
        np.where(jit_mask, rng.beta(1.5, 8.0, size=n), rng.beta(0.6, 25.0, size=n)) * (1.0 - top1 + 0.05),
        0.0,
        0.95,
    )
    p_gr = np.clip(
        np.where(is_grace_mask, rng.beta(5.0, 2.0, size=n), rng.beta(0.4, 40.0, size=n)),
        0.0,
        0.99,
    )
    out[:, 0] = p_lh.astype(np.float32)
    out[:, 1] = top1.astype(np.float32)
    out[:, 2] = ent_norm.astype(np.float32)
    out[:, 3] = p_fb.astype(np.float32)
    out[:, 4] = p_gr.astype(np.float32)
    out[out == 0.0] = 0.0
    return out


def _collect_v20_dev_exclusions(
    *,
    w10_excl_json: Optional[Path] = None,
    mg_dev_manifest: Optional[Path] = None,
    gqp_val_pkl: Optional[Path] = None,
    carve80_table_pkl: Optional[Path] = None,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Collect `(dev_excl_eq_keys, dev_excl_work_ids, dev_excl_score_ids)` from clean dev manifests."""
    from .split_policy import canonical_work_equiv_keys

    eq_keys: Set[str] = set()
    wids: Set[str] = set()
    score_ids: Set[str] = set()

    def _add_wid(raw_wid: str) -> None:
        s = str(raw_wid or "").strip()
        if not s:
            return
        wids.add(s)
        for ek in canonical_work_equiv_keys(s):
            if ek and ek != "::":
                eq_keys.add(ek)

    if w10_excl_json is not None:
        wp = Path(w10_excl_json)
        if not wp.is_file():
            raise FileNotFoundError(f"w10_excl_json not found: {wp}")
        doc = json.loads(wp.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or "excl_score_ids" not in doc:
            raise ValueError(f"w10_excl_json missing required 'excl_score_ids' key: {wp}")
        for sid in doc["excl_score_ids"]:
            s = str(sid).strip()
            if s:
                score_ids.add(s)
    if mg_dev_manifest is not None:
        mp = Path(mg_dev_manifest)
        if not mp.is_file():
            raise FileNotFoundError(f"mg_dev_manifest not found: {mp}")
        doc = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or not isinstance(doc.get("eval_slices"), Mapping):
            raise ValueError(f"mg_dev_manifest missing required 'eval_slices' mapping: {mp}")
        slices = doc["eval_slices"]
        for _sname, svals in slices.items():
            if isinstance(svals, list):
                for row in svals:
                    if not isinstance(row, Mapping):
                        continue
                    for k in ("work_family", "work_id", "id", "score_id"):
                        v = row.get(k)
                        if v:
                            if k in ("id", "score_id"):
                                score_ids.add(str(v))
                            else:
                                _add_wid(str(v))
            elif isinstance(svals, Mapping):
                for cat_rows in svals.values():
                    if isinstance(cat_rows, list):
                        for row in cat_rows:
                            if isinstance(row, Mapping):
                                for k in ("score_id", "pdmx_score_id", "id"):
                                    if row.get(k):
                                        score_ids.add(str(row[k]))
                                if row.get("work_id"):
                                    _add_wid(str(row["work_id"]))
    if gqp_val_pkl is not None:
        gp = Path(gqp_val_pkl)
        if not gp.is_file():
            raise FileNotFoundError(f"gqp_val_pkl not found: {gp}")
        with gp.open("rb") as fh:
            gdoc = pickle.load(fh)
        if not isinstance(gdoc, Mapping) or "items" not in gdoc:
            raise ValueError(f"gqp_val_pkl missing required 'items' key: {gp}")
        for it in gdoc["items"]:
            if not isinstance(it, Mapping):
                continue
            sid = str(it.get("sample_id") or "").strip()
            if sid:
                score_ids.add(sid)
            comp = str(it.get("composer") or "").strip()
            title = str(it.get("title") or "").strip()
            if comp and title:
                _add_wid(f"{comp}::{title}")
    if carve80_table_pkl is not None:
        cp = Path(carve80_table_pkl)
        if not cp.is_file():
            raise FileNotFoundError(f"carve80_table_pkl not found: {cp}")
        with cp.open("rb") as fh:
            st = pickle.load(fh)
        if not isinstance(st, Mapping) or not isinstance(st.get("dev"), Mapping) or "items" not in st["dev"]:
            raise ValueError(f"carve80_table_pkl missing required 'dev.items' section: {cp}")
        for it in st["dev"]["items"]:
            if isinstance(it, Mapping) and str(it.get("dataset")) == "carve80":
                if it.get("work_id"):
                    _add_wid(str(it["work_id"]))
    return eq_keys, wids, score_ids


def _build_work_equiv_components(work_ids: Sequence[str]) -> Dict[str, str]:
    """Group works sharing any `canonical_work_equiv_key` via union-find; return `work_id -> component_key`."""
    from .split_policy import canonical_work_equiv_keys

    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    uniq = sorted({str(w) for w in work_ids if str(w)})
    for w in uniq:
        parent[w] = w
    by_eq: Dict[str, List[str]] = defaultdict(list)
    for w in uniq:
        for ek in canonical_work_equiv_keys(w):
            if ek and ek != "::":
                by_eq[ek].append(w)
    for ws in by_eq.values():
        w0 = ws[0]
        for w in ws[1:]:
            _union(w0, w)
    return {w: _find(w) for w in uniq}


def _assign_train_val_and_oof_folds(
    work_ids: Sequence[str],
    *,
    num_folds: int = 3,
    val_mod: int = 10,
) -> Tuple[Set[str], Dict[str, int], Dict[str, str]]:
    """Deterministically carve 10% work-disjoint `train_val` and assign remaining works to `0..num_folds-1`."""
    comp_of = _build_work_equiv_components(work_ids)
    train_val_wids: Set[str] = set()
    fold_of_wid: Dict[str, int] = {}
    for wid, comp in comp_of.items():
        hv = int(hashlib.sha256(f"tv10::{comp}".encode("utf-8")).hexdigest()[:8], 16)
        if hv % int(val_mod) == 0:
            train_val_wids.add(wid)
        else:
            hf = int(hashlib.sha256(f"oof{int(num_folds)}::{comp}".encode("utf-8")).hexdigest()[:8], 16)
            fold_of_wid[wid] = int(hf % int(num_folds))
    return train_val_wids, fold_of_wid, comp_of


def _build_noisy_pass2_inputs(
    sub_n: Sequence[NoteEvent],
    grid: BeatGridV2,
    bp: np.ndarray,
    sub_rp: np.ndarray,
    tw: Optional[Mapping[str, np.ndarray]],
    key_fifths: int,
    key_mode: str,
    rng: np.random.Generator,
    *,
    extra_dim: int = M2_PASS2_EXTRA_DIM_V4,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    n_out: Optional[int] = None,
    refs_la: Optional[Sequence[Optional[ScoreNoteRef]]] = None,
    return_aux: bool = False,
    unc_stats: Optional[Mapping[str, Any]] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Build Pass-2 extra features with teacher forcing + 15% staff flip / onset jitter / correlated Pass-1 unc."""
    n = len(sub_n)
    cnt = min(n, int(n_out)) if n_out is not None else n
    pitches = np.array([nt.pitch for nt in sub_n], dtype=np.int32)
    if refs_la is not None:
        nmask = np.array([r is not None for r in refs_la[:n]], dtype=bool)
        tf_st = np.array(
            [
                (0 if refs_la[i].staff == 1 else 1) if nmask[i] else (1 if pitches[i] < 60 else 0)
                for i in range(n)
            ],
            dtype=np.int32,
        )
        is_grace_la = np.array(
            [bool(nmask[i] and float(refs_la[i].duration_quarter) <= 1e-6) for i in range(n)],
            dtype=bool,
        )
    else:
        assert tw is not None
        nmask = np.asarray(tw["note_mask"][:n], dtype=np.float32) > 0.5
        tf_st = np.where(nmask, np.asarray(tw["staff_tgt"][:n], dtype=np.int32), (pitches < 60).astype(np.int32))
        is_grace_la = np.asarray(tw["onset_cls"][:n] == ONSET_CLASS_GRACE, dtype=bool) if "onset_cls" in tw else np.zeros(n, dtype=bool)

    tf_ob = np.where(nmask, np.maximum(0.0, sub_rp[:n]), np.maximum(0.0, np.rint(bp[:n] * 4.0) / 4.0))

    noisy_st = tf_st.copy()
    flip_mask_la = np.zeros(n, dtype=bool)
    if cnt > 0:
        flip_mask = rng.random(cnt) < 0.15
        noisy_st[:cnt] = np.where(flip_mask, 1 - tf_st[:cnt], tf_st[:cnt])
        if cnt >= 12 and rng.random() < 0.10:
            span_len = int(rng.integers(4, min(13, cnt)))
            span_s = int(rng.integers(0, cnt - span_len + 1))
            noisy_st[span_s : span_s + span_len] = 1 - noisy_st[span_s : span_s + span_len]
        flip_mask_la[:cnt] = noisy_st[:cnt] != tf_st[:cnt]

    noisy_ob = tf_ob.copy()
    jit_mask_la = np.zeros(n, dtype=bool)
    if cnt > 0:
        jit_mask = rng.random(cnt) < 0.15
        jit_vals = rng.choice(_NOISY_ONSET_JITTERS, size=cnt)
        noisy_ob[:cnt] = np.where(jit_mask, np.maximum(0.0, tf_ob[:cnt] + jit_vals), tf_ob[:cnt])
        jit_mask_la[:cnt] = jit_mask

    pass1_unc_la = (
        _sample_correlated_pass1_uncertainty(
            rng, noisy_st, flip_mask_la, jit_mask_la, is_grace_la, unc_stats=unc_stats
        )
        if int(extra_dim) >= M2_PASS2_EXTRA_DIM_V5
        else None
    )

    if rng.random() < 0.10:
        kf_use, km_use = 0, "major"
    else:
        kf_use, km_use = key_fifths, key_mode

    if n_out is not None or return_aux:
        want_aux = bool(return_aux) and int(extra_dim) >= M2_PASS2_EXTRA_DIM_V3
        if want_aux:
            extra_la, aux_la = build_pass2_extra_features(
                sub_n,
                grid,
                noisy_ob,
                noisy_st,
                key_fifths=kf_use,
                key_mode=km_use,
                window_size=None,
                extra_dim=int(extra_dim),
                pedals=pedals,
                offset_semantics=float(offset_semantics),
                return_aux=True,
                pass1_unc=pass1_unc_la,
            )
            aux_out: Optional[Dict[str, np.ndarray]] = {k: v[:cnt] for k, v in aux_la.items()}
        else:
            extra_la = build_pass2_extra_features(
                sub_n,
                grid,
                noisy_ob,
                noisy_st,
                key_fifths=kf_use,
                key_mode=km_use,
                window_size=None,
                extra_dim=int(extra_dim),
                pedals=pedals,
                offset_semantics=float(offset_semantics),
                return_aux=False,
                pass1_unc=pass1_unc_la,
            )
            aux_out = None
        extra_out = np.zeros((M2_WINDOW_NOTES, int(extra_dim)), dtype=np.float32)
        if cnt > 0:
            extra_out[:cnt] = extra_la[:cnt]
            if int(extra_dim) >= M2_PASS2_EXTRA_DIM_V3:
                extra_out[:cnt, 31] = np.clip(extra_out[:cnt, 31] - extra_out[0, 31], 0.0, 8.0)
        return (extra_out, aux_out) if return_aux else extra_out

    return build_pass2_extra_features(
        sub_n,
        grid,
        noisy_ob,
        noisy_st,
        key_fifths=kf_use,
        key_mode=km_use,
        window_size=M2_WINDOW_NOTES,
        extra_dim=int(extra_dim),
        pedals=pedals,
        offset_semantics=float(offset_semantics),
        pass1_unc=pass1_unc_la,
    )


def _m2_sample_one_fork(
    src: str,
    local_rng: np.random.Generator,
    *,
    step_oof_mix: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    pdmx_scores = _M2_FORK_CTX["pdmx_scores"]
    pdmx_8vb_anchors = _M2_FORK_CTX.get("pdmx_8vb_anchors", [])
    pdmx_hardneg_anchors = _M2_FORK_CTX.get("pdmx_hardneg_anchors", [])
    train_clean = _M2_FORK_CTX["train_clean"]
    train_v050 = _M2_FORK_CTX.get("train_v050", [])
    train_v040 = _M2_FORK_CTX["train_v040"]
    train_ext_buckets = _M2_FORK_CTX.get("train_ext_buckets", [])
    ext_8vb_buckets = _M2_FORK_CTX.get("ext_8vb_buckets", [])
    ext_hardneg_buckets = _M2_FORK_CTX.get("ext_hardneg_buckets", [])
    pass1_oof_mix = float(step_oof_mix if step_oof_mix is not None else _M2_FORK_CTX.get("pass1_oof_mix", 0.0))
    full_window_voice_pointer = bool(_M2_FORK_CTX.get("full_window_voice_pointer", True))
    extra_dim = int(_M2_FORK_CTX.get("extra_dim", M2_PASS2_EXTRA_DIM_V4))
    unc_stats = _M2_FORK_CTX.get("unc_stats")
    prod_grid_mix = float(_M2_FORK_CTX.get("prod_grid_mix", 0.55))
    oracle_grid_mix = float(_M2_FORK_CTX.get("oracle_grid_mix", 0.25))
    perturb_grid_mix = float(_M2_FORK_CTX.get("perturb_grid_mix", 0.20))
    voice_split_weight = float(_M2_FORK_CTX.get("voice_split_weight", 1.0))
    voice_poly_weight = float(_M2_FORK_CTX.get("voice_poly_weight", 1.0))
    oof_pair: Optional[Tuple[Any, ...]] = None
    cur_item: Optional[_M2CachedPiece] = None
    anc_perf_idx: Optional[int] = None

    if src == "pdmx" and pdmx_scores:
        r_anc = float(local_rng.random())
        anc_score_idx: Optional[int] = None
        if r_anc < 0.16 and pdmx_8vb_anchors:
            si, anc_arr = pdmx_8vb_anchors[int(local_rng.integers(0, len(pdmx_8vb_anchors)))]
            anc_score_idx = int(anc_arr[int(local_rng.integers(0, len(anc_arr)))])
            bars, snotes, _ = pdmx_scores[si]
        elif r_anc < 0.20 and pdmx_hardneg_anchors:
            si, anc_arr = pdmx_hardneg_anchors[int(local_rng.integers(0, len(pdmx_hardneg_anchors)))]
            anc_score_idx = int(anc_arr[int(local_rng.integers(0, len(anc_arr)))])
            bars, snotes, _ = pdmx_scores[si]
        else:
            bars, snotes, _ = pdmx_scores[int(local_rng.integers(0, len(pdmx_scores)))]
        perf = synthesize_expressive_performance(
            bars,
            snotes,
            local_rng,
            target_window_notes=M2_WINDOW_NOTES,
            anchor_score_note_idx=anc_score_idx,
        )
        if anc_score_idx is not None:
            for pi, sidx in enumerate(perf.perf_to_score_idx):
                if sidx == anc_score_idx:
                    anc_perf_idx = pi
                    break
        srefs: List[Optional[ScoreNoteRef]] = []
        for sidx in perf.perf_to_score_idx:
            if sidx is None:
                srefs.append(None)
            else:
                sn = snotes[sidx]
                # Use real score step if available on ScoreNote; otherwise "" so spelling loss masks it out!
                step_val = str(getattr(sn, "step", "") or "")
                alter_val = int(getattr(sn, "alter", 0))
                oct_val = int(getattr(sn, "octave", 4))
                srefs.append(
                    ScoreNoteRef(
                        f"p{sidx}",
                        sn.pitch,
                        sn.onset_q,
                        sn.dur_q,
                        sn.onset_q,
                        sn.dur_q,
                        sn.staff,
                        sn.voice,
                        step_val,
                        alter_val,
                        oct_val,
                        False,
                        int(getattr(sn, "ottava_shift", 0)),
                        bool(getattr(sn, "ottava_mask", False)),
                    )
                )
        db_idx = [i for i, bt in enumerate(perf.beat_types) if bt == "db"] or [0]
        segs = _segments_from_time_signatures(perf.beats_sec, db_idx, perf.time_signatures)
        oracle_grid = BeatGridV2(perf.beats_sec, db_idx, segs, db_idx[0], 100.0, [1.0] * len(perf.beats_sec))
        ref_pulses, _ = compute_piece_ref_pulses(perf.notes, srefs, oracle_grid)
        p_sum = max(1e-9, oracle_grid_mix + perturb_grid_mix)
        grid = perturb_beatgrid_v2(oracle_grid, local_rng) if local_rng.random() < (perturb_grid_mix / p_sum) else oracle_grid
        nts, pds, refs, sem = perf.notes, perf.pedals, srefs, perf.offset_semantics
        kf, km = estimate_key_signature(nts)
    else:
        if src == "external" and train_ext_buckets:
            r_ext = float(local_rng.random())
            if r_ext < 0.12 and ext_8vb_buckets:
                ebkt = ext_8vb_buckets[int(local_rng.integers(0, len(ext_8vb_buckets)))]
                item, anc_arr = ebkt[int(local_rng.integers(0, len(ebkt)))]
                anc_perf_idx = int(anc_arr[int(local_rng.integers(0, len(anc_arr)))])
            elif r_ext < 0.16 and ext_hardneg_buckets:
                hbkt = ext_hardneg_buckets[int(local_rng.integers(0, len(ext_hardneg_buckets)))]
                item, anc_arr = hbkt[int(local_rng.integers(0, len(hbkt)))]
                anc_perf_idx = int(anc_arr[int(local_rng.integers(0, len(anc_arr)))])
            else:
                bkt = train_ext_buckets[int(local_rng.integers(0, len(train_ext_buckets)))]
                item = bkt[int(local_rng.integers(0, len(bkt)))]
        elif src == "v050" and train_v050:
            item = train_v050[int(local_rng.integers(0, len(train_v050)))]
        elif src == "v040" and train_v040:
            item = train_v040[int(local_rng.integers(0, len(train_v040)))]
        else:
            item = train_clean[int(local_rng.integers(0, len(train_clean)))]
        cur_item = item
        oracle_grid = item.oracle_grid
        r_g = float(local_rng.random())
        if item.pred_grid is not None and prod_grid_mix > 0.0:
            g_tot = max(1e-9, prod_grid_mix + oracle_grid_mix + perturb_grid_mix)
            p_prod = prod_grid_mix / g_tot
            p_ora = oracle_grid_mix / g_tot
            if r_g < p_prod:
                grid = item.pred_grid
                oof_pair = item.oof_p1_pred
            elif r_g < (p_prod + p_ora):
                grid = item.oracle_grid
                oof_pair = item.oof_p1_oracle
            else:
                grid = perturb_beatgrid_v2(item.oracle_grid, local_rng)
        else:
            g_tot = max(1e-9, oracle_grid_mix + perturb_grid_mix)
            if r_g < (oracle_grid_mix / g_tot):
                grid = item.oracle_grid
                oof_pair = item.oof_p1_oracle
            else:
                grid = perturb_beatgrid_v2(item.oracle_grid, local_rng)
        nts, pds, refs, ref_pulses, sem = item.notes, item.pedals, item.score_refs, item.ref_pulses, item.offset_semantics
        kf, km = item.key_fifths, item.key_mode

    if len(nts) == 0:
        return _m2_sample_one_fork("clean", local_rng, step_oof_mix=step_oof_mix)

    if len(nts) <= M2_WINDOW_NOTES:
        s = 0
    else:
        max_s = len(nts) - M2_WINDOW_NOTES
        lo_s, hi_s = 0, max_s
        if anc_perf_idx is not None and 0 <= anc_perf_idx < len(nts):
            lo_s = max(0, anc_perf_idx - M2_WINDOW_NOTES + 1)
            hi_s = min(max_s, anc_perf_idx)
        s = lo_s if lo_s >= hi_s else int(local_rng.integers(lo_s, hi_s + 1))
    e = min(len(nts), s + M2_WINDOW_NOTES)
    e_la = min(len(nts), s + M2_WINDOW_NOTES + 64)
    cnt = e - s

    use_oof_p1 = (
        oof_pair is not None
        and len(oof_pair[0]) >= e_la
        and pass1_oof_mix > 0.0
        and local_rng.random() < pass1_oof_mix
    )

    # Sustain-extension augmentation on 35% of clean/external MIDI windows ONLY when OOF Pass-1 is not used
    if (not use_oof_p1) and src in ("clean", "external") and local_rng.random() < 0.35:
        nts_la = _simulate_sustain_extension_notes(nts[s:e_la], pds, local_rng)
        sem = 1.0
    else:
        nts_la = nts[s:e_la]

    sub_n = nts_la[:cnt]
    sub_r = refs[s:e]
    refs_la = refs[s:e_la]

    bp_la, bib_la, ibis_la, g_ids_la, qpbs_la, confs_la = extract_note_grid_inputs(
        nts_la, pds, grid, offset_semantics=sem
    )
    bp = bp_la[:cnt]
    qpbs = qpbs_la[:cnt]

    # CRITICAL FIX: Time-domain alignment whenever `grid is not oracle_grid` + local cross-scale conversion!
    rp_la = align_oracle_pulses_to_grid_time_domain(ref_pulses[s:e_la], oracle_grid, grid)
    sub_rp = rp_la[:cnt]
    scale_tgt, dur_scale, loc_scales, loc_valid = compute_grid_scale_relation(
        sub_n, pds, oracle_grid, grid, offset_semantics=sem, return_local=True
    )

    x1w, mw = encode_note_window_features(
        sub_n, pds, bp, bib_la[:cnt], ibis_la[:cnt], g_ids_la[:cnt], qpbs, confs_la[:cnt], offset_semantics=sem
    )
    if use_oof_p1:
        assert oof_pair is not None
        oof_ob_la = oof_pair[0][s:e_la].astype(np.float64)
        oof_st_la = oof_pair[1][s:e_la].astype(np.int32)
        oof_unc_la = (
            np.asarray(oof_pair[2][s:e_la], dtype=np.float32)
            if (extra_dim >= M2_PASS2_EXTRA_DIM_V5 and len(oof_pair) >= 3)
            else None
        )
        if extra_dim >= M2_PASS2_EXTRA_DIM_V5 and oof_unc_la is None:
            raise ValueError("extra_dim=43 with use_oof_p1=True requires 3-tuple (ob, st, pass1_unc_5) OOF entry")
        kf_use, km_use = (0, "major") if local_rng.random() < 0.10 else (kf, km)
        want_aux = int(extra_dim) >= M2_PASS2_EXTRA_DIM_V3
        if want_aux:
            extra_la, aux_la = build_pass2_extra_features(
                nts_la,
                grid,
                oof_ob_la,
                oof_st_la,
                key_fifths=kf_use,
                key_mode=km_use,
                window_size=None,
                extra_dim=extra_dim,
                pedals=pds,
                offset_semantics=sem,
                return_aux=True,
                pass1_unc=oof_unc_la,
            )
            aux_w: Optional[Dict[str, np.ndarray]] = {k: v[:cnt] for k, v in aux_la.items()}
        else:
            extra_la = build_pass2_extra_features(
                nts_la,
                grid,
                oof_ob_la,
                oof_st_la,
                key_fifths=kf_use,
                key_mode=km_use,
                window_size=None,
                extra_dim=extra_dim,
                pedals=pds,
                offset_semantics=sem,
                return_aux=False,
                pass1_unc=oof_unc_la,
            )
            aux_w = None
        extra_w = np.zeros((M2_WINDOW_NOTES, extra_dim), dtype=np.float32)
        if cnt > 0:
            extra_w[:cnt] = extra_la[:cnt]
            if extra_dim >= M2_PASS2_EXTRA_DIM_V3:
                extra_w[:cnt, 31] = np.clip(extra_w[:cnt, 31] - extra_w[0, 31], 0.0, 8.0)
    else:
        extra_w, aux_w = _build_noisy_pass2_inputs(  # type: ignore[misc]
            nts_la,
            grid,
            bp_la,
            rp_la,
            None,
            kf,
            km,
            local_rng,
            extra_dim=extra_dim,
            pedals=pds,
            offset_semantics=sem,
            n_out=cnt,
            refs_la=refs_la,
            return_aux=True,
            unc_stats=unc_stats,
        )
    tw = build_model2_window_targets(
        sub_n,
        sub_r,
        bp,
        qpbs,
        ref_pulses_win=sub_rp,
        dur_scale_factor=dur_scale,
        scale_tgt=scale_tgt,
        full_window_voice_pointer=full_window_voice_pointer,
        local_dur_scales_win=loc_scales,
        local_dur_valid_win=loc_valid,
        voice_split_weight=voice_split_weight,
        voice_poly_weight=voice_poly_weight,
        aux=aux_w,
    )
    x2w = np.concatenate([x1w, extra_w], axis=-1)

    return {
        "x1": x1w.astype(np.float16),
        "x2": x2w.astype(np.float16),
        "valid_mask": mw.astype(np.float16),
        "onset_cls": tw["onset_cls"],
        "dur_cls": tw["dur_cls"],
        "dur_log_q": tw["dur_log_q"],
        "dur_mask": tw["dur_mask"].astype(np.float16),
        "dur_sample_w": tw["dur_sample_w"].astype(np.float16),
        "cont_bar_thr": tw["cont_bar_thr"].astype(np.float32),
        "cont_bar_tgt": tw["cont_bar_tgt"].astype(np.float16),
        "cont_bar_mask": tw["cont_bar_mask"].astype(np.float16),
        "cont_gap_thr": tw["cont_gap_thr"].astype(np.float32),
        "cont_gap_tgt": tw["cont_gap_tgt"].astype(np.float16),
        "cont_gap_mask": tw["cont_gap_mask"].astype(np.float16),
        "staff_tgt": tw["staff_tgt"],
        "scale_tgt": tw["scale_tgt"],
        "note_mask": tw["note_mask"].astype(np.float16),
        "voice_pos": tw["voice_pos"].astype(np.float16),
        "voice_mask": tw["voice_mask"].astype(np.float16),
        "voice_weight": tw["voice_weight"].astype(np.float16),
        "spelling_tgt": tw["spelling_tgt"],
        "spelling_mask": tw["spelling_mask"].astype(np.float16),
        "ottava_cls": tw["ottava_cls"],
        "ottava_mask": tw["ottava_mask"].astype(np.float16),
    }


def _m2_fork_worker(args_tuple: Tuple[Any, ...]) -> Dict[str, np.ndarray]:
    step_idx, seed, batch_size, src_names, src_probs = args_tuple[:5]
    step_oof_mix = float(args_tuple[5]) if len(args_tuple) >= 6 and args_tuple[5] is not None else None
    lrng = np.random.default_rng(seed * 1000003 + step_idx)
    samples = [
        _m2_sample_one_fork(str(lrng.choice(src_names, p=src_probs)), lrng, step_oof_mix=step_oof_mix)
        for _ in range(batch_size)
    ]
    return {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _compute_ottava_confusion_metrics(cm: np.ndarray) -> Dict[str, Any]:
    cm_arr = np.asarray(cm, dtype=np.int64)
    sup_loco = int(np.sum(cm_arr[0, :]))
    sup_8va = int(np.sum(cm_arr[1, :]))
    sup_8vb = int(np.sum(cm_arr[2, :]))

    def _cls_prf(c: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        sup = int(np.sum(cm_arr[c, :]))
        if sup <= 0:
            return None, None, None
        tp = int(cm_arr[c, c])
        pred_pos = int(np.sum(cm_arr[:, c]))
        prec = float(tp / pred_pos) if pred_pos > 0 else 0.0
        rec = float(tp / sup)
        f1 = float((2.0 * tp) / (sup + pred_pos)) if (sup + pred_pos) > 0 else 0.0
        return prec, rec, f1

    p_8va, r_8va, f1_8va = _cls_prf(1)
    p_8vb, r_8vb, f1_8vb = _cls_prf(2)
    pos_f1s = [f for f in (f1_8va, f1_8vb) if f is not None]
    ott_pos_macro_f1 = float(np.mean(pos_f1s)) if pos_f1s else None
    tot_n = int(np.sum(cm_arr))
    return {
        "ott_loco_sup": sup_loco,
        "ott_8va_sup": sup_8va,
        "ott_8vb_sup": sup_8vb,
        "ott_8va_prec": p_8va,
        "ott_8va_rec": r_8va,
        "ott_8va_f1": f1_8va,
        "ott_8vb_prec": p_8vb,
        "ott_8vb_rec": r_8vb,
        "ott_8vb_f1": f1_8vb,
        "ott_pos_macro_f1": ott_pos_macro_f1,
        "ott_acc": float(np.trace(cm_arr) / tot_n) if tot_n > 0 else None,
    }


def _voice_pointer_accuracy_window(
    vo_logits_c: np.ndarray,
    vpos_c: np.ndarray,
    st01_w: np.ndarray,
    vvm_c: np.ndarray,
    *,
    full_window_voice_pointer: bool,
    use_voice_rel_bias: bool,
) -> Tuple[int, int]:
    cnt = int(len(st01_w))
    if cnt == 0 or not np.any(vvm_c):
        return 0, 0
    n_vcols = int(vo_logits_c.shape[1])
    ptr_cols = n_vcols - 2
    if full_window_voice_pointer:
        st_pad = np.zeros(ptr_cols, dtype=np.int32)
        st_pad[:cnt] = st01_w
        i_idx = np.arange(cnt, dtype=np.int32)[:, None]
        j_idx = np.arange(ptr_cols, dtype=np.int32)[None, :]
        causal_valid = (i_idx > j_idx) & (j_idx < cnt)
        same_st = causal_valid & (st01_w[:, None] == st_pad[None, :])
    else:
        causal_valid = np.zeros((cnt, ptr_cols), dtype=bool)
        same_st = np.zeros((cnt, ptr_cols), dtype=bool)
        for r in range(1, ptr_cols + 1):
            if cnt > r:
                causal_valid[r:, r - 1] = True
                same_st[r:, r - 1] = st01_w[r:] == st01_w[:-r]

    vo_eff = np.array(vo_logits_c, dtype=np.float32, copy=True)
    vpos_eff = np.array(vpos_c, dtype=bool, copy=True)
    if use_voice_rel_bias:
        vo_eff[:, :ptr_cols] = np.where(same_st, vo_eff[:, :ptr_cols], -1e4)
        vpos_eff[:, :ptr_cols] &= same_st
    else:
        vpos_eff[:, :ptr_cols] &= causal_valid

    row_ok = vvm_c & np.any(vpos_eff, axis=-1)
    if not np.any(row_ok):
        return 0, 0
    pred_idx = np.argmax(vo_eff[row_ok], axis=-1)
    hits = vpos_eff[row_ok, pred_idx]
    return int(np.sum(hits)), int(np.sum(row_ok))


def _compute_m2_dev_selection_score(
    d: Mapping[str, Any],
    *,
    freeze_pass1: bool,
    enable_ottava_head: bool,
) -> float:
    dur_comb = 0.50 * float(d["dur_strict"]) + 0.35 * float(d["dur_pedal"]) + 0.15 * float(d["dur_dry"])
    if freeze_pass1:
        ott_f1 = d.get("ott_pos_macro_f1")
        v_acc = float(d.get("voice_ptr_acc", 0.0))
        if enable_ottava_head and ott_f1 is not None:
            return 0.77 * dur_comb + 0.16 * v_acc + 0.07 * float(ott_f1)
        return (0.77 * dur_comb + 0.16 * v_acc) / 0.93
    base_s = 0.45 * dur_comb + 0.30 * float(d["subbeat"]) + 0.25 * float(d["staff"])
    if enable_ottava_head and d.get("ott_pos_macro_f1") is not None:
        return 0.90 * base_s + 0.05 * float(d.get("voice_ptr_acc", 0.0)) + 0.05 * float(d["ott_pos_macro_f1"])
    return base_s


def _combine_m2_dev_scores(
    dv_sel: Mapping[str, Any],
    dp_aud: Optional[Mapping[str, Any]],
    dp_cln: Optional[Mapping[str, Any]],
    *,
    freeze_pass1: bool,
    enable_ottava_head: bool,
) -> float:
    def _s(d: Mapping[str, Any]) -> float:
        return _compute_m2_dev_selection_score(d, freeze_pass1=freeze_pass1, enable_ottava_head=enable_ottava_head)

    if dp_aud is not None and dp_cln is not None:
        return 0.65 * _s(dp_aud) + 0.20 * _s(dv_sel) + 0.15 * _s(dp_cln)
    if dp_aud is not None:
        return 0.75 * _s(dp_aud) + 0.25 * _s(dv_sel)
    if dp_cln is not None:
        return 0.65 * _s(dp_cln) + 0.35 * _s(dv_sel)
    return _s(dv_sel)


@dataclass
class _M2CheckpointCompetition:
    """Track Step-0 baseline floor, guardrail-eligible best checkpoint, and top-5 snapshots."""

    output_dir: Path
    best_path: Path
    last_path: Path
    eval_cfg: Model2Config
    best_eligible_score: float = -1.0
    best_eligible_rec: Optional[Dict[str, Any]] = None
    top5_snapshots: List[Tuple[float, int, Path]] = field(default_factory=list)
    saved_this_run: bool = False
    step0_rec: Optional[Dict[str, Any]] = None

    def record(
        self,
        *,
        step_idx: int,
        sc: float,
        g_pass: bool,
        rec: Dict[str, Any],
        extra_ckpt: Dict[str, Any],
        ema_m: TwoPassNoteRefinerNNX,
    ) -> None:
        save_model2_checkpoint(self.last_path, ema_m, self.eval_cfg, extra_ckpt)

        if step_idx == 0:
            self.step0_rec = rec
            self.best_eligible_score = float(sc)
            self.best_eligible_rec = extra_ckpt
            save_model2_checkpoint(self.best_path, ema_m, self.eval_cfg, extra_ckpt)
            self.saved_this_run = True
            return

        if g_pass:
            if len(self.top5_snapshots) < 5 or sc > min(x[0] for x in self.top5_snapshots):
                snap_path = self.output_dir / f"model2_step_{step_idx:05d}.pkl"
                save_model2_checkpoint(snap_path, ema_m, self.eval_cfg, extra_ckpt)
                self.top5_snapshots.append((float(sc), int(step_idx), snap_path))
                self.top5_snapshots.sort(key=lambda x: (-x[0], -x[1]))
                while len(self.top5_snapshots) > 5:
                    _, _, drop_p = self.top5_snapshots.pop()
                    if drop_p.exists():
                        drop_p.unlink()
            if sc > self.best_eligible_score:
                self.best_eligible_score = float(sc)
                self.best_eligible_rec = extra_ckpt
                save_model2_checkpoint(self.best_path, ema_m, self.eval_cfg, extra_ckpt)
                self.saved_this_run = True


def _check_step0_guardrails(
    step0_rec: Optional[Mapping[str, Any]],
    dp_aud: Optional[Mapping[str, Any]],
    dp_cln: Optional[Mapping[str, Any]],
    *,
    enabled: bool,
) -> Tuple[bool, List[str]]:
    if not (enabled and step0_rec is not None):
        return True, []
    reasons: List[str] = []
    s0_aud = step0_rec.get("dev_v040_pred")
    s0_cln = step0_rec.get("dev_clean_pred")
    if isinstance(dp_aud, Mapping) and isinstance(s0_aud, Mapping):
        if float(dp_aud["dur_strict"]) < float(s0_aud["dur_strict"]) - 0.0030:
            reasons.append(f"aud_dur_strict({dp_aud['dur_strict']:.4f}<{s0_aud['dur_strict']:.4f}-0.0030)")
        if float(dp_aud["voice_ptr_acc"]) < float(s0_aud["voice_ptr_acc"]) - 0.0050:
            reasons.append(f"aud_voice({dp_aud['voice_ptr_acc']:.4f}<{s0_aud['voice_ptr_acc']:.4f}-0.0050)")
    if isinstance(dp_cln, Mapping) and isinstance(s0_cln, Mapping):
        if float(dp_cln["dur_strict"]) < float(s0_cln["dur_strict"]) - 0.0050:
            reasons.append(f"cln_dur_strict({dp_cln['dur_strict']:.4f}<{s0_cln['dur_strict']:.4f}-0.0050)")
    return (len(reasons) == 0), reasons


def _build_dev_window_pass2_extra(
    meta: Tuple[Any, ...],
    ob_pred: np.ndarray,
    st01_w: np.ndarray,
    extra_dim: int,
    pass1_unc: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build deterministic Pass-2 extra features for one static dev window with optional 64-note right lookahead."""
    return _native.m2_build_dev_window_pass2_extra(
        meta,
        np.asarray(ob_pred, dtype=np.float64),
        np.asarray(st01_w, dtype=np.int32),
        int(extra_dim),
        pass1_unc=(None if pass1_unc is None else np.asarray(pass1_unc, dtype=np.float32)),
    )


def _attach_frozen_pass1_dev_cache(
    p_state: Any,
    sdev: Optional[Dict[str, Any]],
    *,
    pure_eval_pass1_fn: Callable[[Any, Any, Any], Dict[str, Any]],
    shared_encoder: bool,
    extra_dim: int = M2_PASS2_EXTRA_DIM_V4,
    batch_size: int = 16,
) -> None:
    """Cache deterministic frozen Pass-1 logits/decodings & Pass-2 `x2` tensors once per static dev cohort."""
    if sdev is None or ("cached_x2" in sdev and "cached_p1" in sdev):
        return
    nw = int(sdev["x1"].shape[0])
    if nw == 0:
        return
    bs = int(batch_size)
    x2_all: List[np.ndarray] = []
    p1_all: List[Any] = []
    for b0 in range(0, nw, bs):
        b1 = min(nw, b0 + bs)
        real = b1 - b0
        x1b = sdev["x1"][b0:b1]
        mb = sdev["valid_mask"][b0:b1]
        if real < bs:
            x1b = np.concatenate([x1b, np.repeat(x1b[-1:], bs - real, axis=0)], axis=0)
            mb = np.concatenate([mb, np.repeat(mb[-1:], bs - real, axis=0)], axis=0)
        out1 = pure_eval_pass1_fn(p_state, jnp.asarray(x1b), jnp.asarray(mb))
        on_logits_b = np.asarray(out1["onset_logits"][:real], dtype=np.float32)
        st_logits_b = np.asarray(out1["staff_logits"][:real], dtype=np.float32)
        h_logits_b = np.asarray(out1["hidden"][:real], dtype=np.float32) if shared_encoder else None
        for loc_i in range(real):
            meta = sdev["win_meta"][b0 + loc_i]
            sub_n, sub_peds, sub_sem, g_use, g_ora, bp_sub, _kf_i, _km_i = meta[:8]
            cnt = len(sub_n)
            on_c = on_logits_b[loc_i, :cnt]
            st_c = st_logits_b[loc_i, :cnt]
            ob_pred, is_grace_p1, _oc_w, _bm = decode_onsets_structured(
                sub_n, bp_sub, on_c, g_use, allow_negative_lead=True
            )
            st01_w = decode_staves_viterbi(sub_n, ob_pred, st_c)
            p1_unc = compute_pass1_uncertainty_5(on_c, st_c) if int(extra_dim) >= M2_PASS2_EXTRA_DIM_V5 else None
            ex_w = _build_dev_window_pass2_extra(meta, ob_pred, st01_w, int(extra_dim), pass1_unc=p1_unc)
            base_feat = h_logits_b[loc_i] if h_logits_b is not None else sdev["x1"][b0 + loc_i]
            x2_all.append(np.concatenate([base_feat, ex_w], axis=-1).astype(np.float32))
            p1_all.append((sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1))
    sdev["cached_x2"] = np.stack(x2_all, axis=0)
    sdev["cached_p1"] = p1_all


def _eval_static_dev_with_fns(
    p_state: Any,
    sdev: Optional[Mapping[str, Any]],
    *,
    pure_eval_pass1_fn: Callable[[Any, Any, Any], Dict[str, Any]],
    pure_eval_pass2_fn: Callable[[Any, Any, Any], Dict[str, Any]],
    shared_encoder: bool,
    extra_dim: int = M2_PASS2_EXTRA_DIM_V4,
    eval_cfg: Model2Config,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate Model 2 Pass-2 (and Pass-1 if uncached) metrics on a static dev cohort."""
    empty_ott = _compute_ottava_confusion_metrics(np.zeros((3, 3), dtype=np.int64))
    if sdev is None:
        return {
            "dur_strict": 0.0,
            "dur_dry": 0.0,
            "dur_pedal": 0.0,
            "staff": 0.0,
            "subbeat": 0.0,
            "voice_ptr_acc": 0.0,
            **empty_ott,
        }

    nw = int(sdev["x1"].shape[0])
    bs = int(batch_size)
    dur_hits, dur_tot, dry_hits, dry_tot, ped_hits, ped_tot = 0, 0, 0, 0, 0, 0
    staff_hits, on_hits, tot = 0, 0, 0
    voice_hits, voice_tot = 0, 0
    ott_cm = np.zeros((3, 3), dtype=np.int64)
    has_ott_logits = False
    use_cached_p1 = ("cached_x2" in sdev) and ("cached_p1" in sdev)

    for b0 in range(0, nw, bs):
        b1 = min(nw, b0 + bs)
        real = b1 - b0
        mb = sdev["valid_mask"][b0:b1]
        if real < bs:
            mb = np.concatenate([mb, np.repeat(mb[-1:], bs - real, axis=0)], axis=0)

        if use_cached_p1:
            x2b = sdev["cached_x2"][b0:b1]
            if real < bs:
                x2b = np.concatenate([x2b, np.repeat(x2b[-1:], bs - real, axis=0)], axis=0)
            p1_decoded = sdev["cached_p1"][b0:b1]
        else:
            x1b = sdev["x1"][b0:b1]
            if real < bs:
                x1b = np.concatenate([x1b, np.repeat(x1b[-1:], bs - real, axis=0)], axis=0)
            out1 = pure_eval_pass1_fn(p_state, jnp.asarray(x1b), jnp.asarray(mb))
            on_logits_b = np.asarray(out1["onset_logits"][:real], dtype=np.float32)
            st_logits_b = np.asarray(out1["staff_logits"][:real], dtype=np.float32)
            h_logits_b = np.asarray(out1["hidden"][:real], dtype=np.float32) if shared_encoder else None
            x2_list = []
            p1_decoded = []
            for loc_i in range(real):
                meta = sdev["win_meta"][b0 + loc_i]
                sub_n, sub_peds, sub_sem, g_use, g_ora, bp_sub, _kf_i, _km_i = meta[:8]
                cnt = len(sub_n)
                on_c = on_logits_b[loc_i, :cnt]
                st_c = st_logits_b[loc_i, :cnt]
                ob_pred, is_grace_p1, _oc_w, _bm = decode_onsets_structured(
                    sub_n, bp_sub, on_c, g_use, allow_negative_lead=True
                )
                st01_w = decode_staves_viterbi(sub_n, ob_pred, st_c)
                p1_unc = compute_pass1_uncertainty_5(on_c, st_c) if int(extra_dim) >= M2_PASS2_EXTRA_DIM_V5 else None
                ex_w = _build_dev_window_pass2_extra(meta, ob_pred, st01_w, int(extra_dim), pass1_unc=p1_unc)
                base_feat = h_logits_b[loc_i] if h_logits_b is not None else sdev["x1"][b0 + loc_i]
                x2_list.append(np.concatenate([base_feat, ex_w], axis=-1))
                p1_decoded.append((sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1))
            while len(x2_list) < bs:
                x2_list.append(x2_list[-1])
            x2b = np.stack(x2_list)

        out2 = pure_eval_pass2_fn(p_state, jnp.asarray(x2b), jnp.asarray(mb))
        du_logits_b = np.asarray(out2["duration_logits"][:real], dtype=np.float32)
        vo_logits_b = np.asarray(out2["voice_logits"][:real], dtype=np.float32)
        ott_logits_b = np.asarray(out2["ottava_logits"][:real], dtype=np.float32) if "ottava_logits" in out2 else None
        if ott_logits_b is not None:
            has_ott_logits = True

        for loc_i in range(real):
            vm_w = sdev["vm"][b0 + loc_i]
            if not np.any(vm_w):
                continue
            sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1 = p1_decoded[loc_i]
            cnt = len(sub_n)
            vm_c = vm_w[:cnt]
            if not np.any(vm_c):
                continue

            qnotes_w: List[QuantizedNote] = []
            up_c = sdev["under_pedal"][b0 + loc_i, :cnt]
            for idx_q, nt_q in enumerate(sub_n):
                q_on_b = float(ob_pred[idx_q])
                meas_q, bib_q, _seg_q = g_use.beat_to_bar_and_beat(q_on_b)
                q_on_q = g_use.beat_to_quarter(q_on_b)
                qnotes_w.append(
                    QuantizedNote(
                        note_id=nt_q.note_id,
                        pitch=nt_q.pitch,
                        onset_sec=nt_q.onset_sec,
                        offset_sec=nt_q.offset_sec,
                        velocity=nt_q.velocity,
                        onset_beat=q_on_b,
                        duration_beat=1.0,
                        onset_quarter=float(q_on_q),
                        duration_quarter=1.0,
                        measure=int(meas_q),
                        beat_in_measure=float(bib_q),
                        subdivision=4,
                        staff=int(st01_w[idx_q]) + 1,
                        voice=1,
                        under_pedal=bool(up_c[idx_q]),
                        is_grace=bool(is_grace_p1[idx_q]),
                    )
                )
            pd_q, _, _ = decode_durations_and_voices_coupled(
                sub_n,
                g_use,
                ob_pred,
                st01_w,
                du_logits_b[loc_i, :cnt],
                is_grace_p1,
                qnotes_w,
                voice_logits=vo_logits_b[loc_i, :cnt],
                full_window_pointer=eval_cfg.full_window_voice_pointer,
                pedals=sub_peds,
                offset_semantics=sub_sem,
            )
            rd_q = sdev["ref_dur"][b0 + loc_i, :cnt]
            dur_ok = np.abs(pd_q - rd_q) <= np.maximum(0.125, 0.15 * rd_q)

            dvm_c = vm_c & sdev["dur_vm"][b0 + loc_i, :cnt] if "dur_vm" in sdev else vm_c
            tot += int(np.sum(vm_c))
            if np.any(dvm_c):
                dur_tot += int(np.sum(dvm_c))
                dur_hits += int(np.sum(dur_ok & dvm_c))
                ped_m = dvm_c & up_c
                dry_m = dvm_c & (~up_c)
                if np.any(ped_m):
                    ped_tot += int(np.sum(ped_m))
                    ped_hits += int(np.sum(dur_ok & ped_m))
                if np.any(dry_m):
                    dry_tot += int(np.sum(dry_m))
                    dry_hits += int(np.sum(dur_ok & dry_m))

            pred_st_c = np.where(st01_w == 1, 2, 1)
            staff_hits += int(np.sum((pred_st_c == sdev["ref_staff"][b0 + loc_i, :cnt]) & vm_c))

            if g_use is g_ora:
                est_ora_b = ob_pred
            else:
                est_ora_b = sec_to_beat_positions(g_ora, beat_positions_to_sec(g_use, ob_pred))
            d_sub = np.abs(np.mod(est_ora_b, 1.0) - sdev["ref_phase"][b0 + loc_i, :cnt])
            on_ok = np.minimum(d_sub, 1.0 - d_sub) <= 0.065
            on_hits += int(np.sum(on_ok & vm_c))

            if "voice_pos" in sdev and "voice_vm" in sdev:
                vh_w, vt_w = _voice_pointer_accuracy_window(
                    vo_logits_b[loc_i, :cnt],
                    sdev["voice_pos"][b0 + loc_i, :cnt],
                    st01_w,
                    sdev["voice_vm"][b0 + loc_i, :cnt] & vm_c,
                    full_window_voice_pointer=bool(eval_cfg.full_window_voice_pointer),
                    use_voice_rel_bias=bool(eval_cfg.use_voice_rel_bias),
                )
                voice_hits += vh_w
                voice_tot += vt_w

            if ott_logits_b is not None and "ottava_cls" in sdev and "ottava_vm" in sdev:
                ovm_c = vm_c & sdev["ottava_vm"][b0 + loc_i, :cnt]
                if np.any(ovm_c):
                    y_t = sdev["ottava_cls"][b0 + loc_i, :cnt][ovm_c]
                    y_p = np.argmax(ott_logits_b[loc_i, :cnt][ovm_c], axis=-1)
                    np.add.at(ott_cm, (y_t, y_p), 1)

    denom = max(1, tot)
    dur_strict = (dur_hits / dur_tot) if dur_tot > 0 else 0.0
    dur_dry = (dry_hits / dry_tot) if dry_tot > 0 else dur_strict
    dur_pedal = (ped_hits / ped_tot) if ped_tot > 0 else dur_strict
    ott_metrics = (
        _compute_ottava_confusion_metrics(ott_cm)
        if (eval_cfg.enable_ottava_head and has_ott_logits)
        else empty_ott
    )
    return {
        "dur_strict": dur_strict,
        "dur_dry": dur_dry,
        "dur_pedal": dur_pedal,
        "staff": staff_hits / denom,
        "subbeat": on_hits / denom,
        "voice_ptr_acc": (voice_hits / voice_tot) if voice_tot > 0 else 0.0,
        **ott_metrics,
    }


def _prebuild_static_m2_dev(
    items: Sequence[_M2CachedPiece],
    max_n: Optional[int] = None,
    *,
    use_pred_grid: bool = False,
    full_window_voice_pointer: bool = False,
):
    """Pre-encode static dev windows once at startup using exact time-domain onset LUTs & pedal masks."""
    x1s, ms, ref_durs, ref_staffs, ref_spells, spell_vms = [], [], [], [], [], []
    onset_luts, ref_phases, under_pedals, masks_valid, dur_vms = [], [], [], [], []
    ottava_clss, ottava_vms, voice_poss, voice_vms, win_meta = [], [], [], [], []
    n_on_cls = len(ONSET_OFFSET_BEATS)

    item_subset = items if max_n is None else items[:max_n]
    for item in item_subset:
        n_total = len(item.notes)
        if n_total == 0:
            continue
        if use_pred_grid:
            if item.pred_grid is None:
                continue
            grid_use = item.pred_grid
        else:
            grid_use = item.oracle_grid

        bp, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(
            item.notes, item.pedals, grid_use, offset_semantics=item.offset_semantics
        )
        rp_aligned = align_oracle_pulses_to_grid_time_domain(item.ref_pulses, item.oracle_grid, grid_use)
        p_ons = np.array([p.onset_sec - 0.07 for p in item.pedals], dtype=np.float64) if item.pedals else None
        p_offs = np.array([p.offset_sec + 0.07 for p in item.pedals], dtype=np.float64) if item.pedals else None

        for s in range(0, n_total, M2_WINDOW_NOTES):
            e = min(n_total, s + M2_WINDOW_NOTES)
            e_la = min(n_total, s + M2_WINDOW_NOTES + 64)
            cnt = e - s
            sub_n = item.notes[s:e]
            x1w, mw = encode_note_window_features(
                sub_n,
                item.pedals,
                bp[s:e],
                bib[s:e],
                ibis[s:e],
                g_ids[s:e],
                qpbs[s:e],
                confs[s:e],
                offset_semantics=item.offset_semantics,
            )
            rd = np.zeros(M2_WINDOW_NOTES, dtype=np.float32)
            rs = np.zeros(M2_WINDOW_NOTES, dtype=np.int32)
            rsp = np.zeros(M2_WINDOW_NOTES, dtype=np.int32)
            svm = np.zeros(M2_WINDOW_NOTES, dtype=bool)
            on_lut = np.zeros((M2_WINDOW_NOTES, NUM_ONSET_CLASSES), dtype=bool)
            rph = np.zeros(M2_WINDOW_NOTES, dtype=np.float32)
            up = np.zeros(M2_WINDOW_NOTES, dtype=bool)
            vm = np.zeros(M2_WINDOW_NOTES, dtype=bool)

            if p_ons is not None and p_offs is not None:
                offs_sub = np.array([nt.offset_sec for nt in sub_n], dtype=np.float64)
                up[:cnt] = np.any((offs_sub[:, None] >= p_ons[None, :]) & (offs_sub[:, None] <= p_offs[None, :]), axis=1)

            bp_sub = bp[s:e]
            near_b_sub = np.rint(bp_sub)
            cand_beats = np.empty((cnt, NUM_ONSET_CLASSES), dtype=np.float64)
            cand_beats[:, :n_on_cls] = np.maximum(0.0, near_b_sub[:, None] + ONSET_OFFSET_ARR[None, :])
            cand_beats[:, ONSET_CLASS_GRACE] = np.maximum(0.0, bp_sub)
            cand_beats[:, ONSET_CLASS_FALLBACK] = np.maximum(0.0, np.rint(bp_sub * 4.0) / 4.0)

            if grid_use is item.oracle_grid:
                est_ora_b = cand_beats
            else:
                est_sec = beat_positions_to_sec(grid_use, cand_beats.reshape(-1))
                est_ora_b = sec_to_beat_positions(item.oracle_grid, est_sec).reshape(cnt, NUM_ONSET_CLASSES)

            est_phases = np.mod(est_ora_b, 1.0)
            scale_tgt, dur_scale, loc_sc, loc_valid = compute_grid_scale_relation(
                sub_n, item.pedals, item.oracle_grid, grid_use, offset_semantics=item.offset_semantics, return_local=True
            )
            tw = build_model2_window_targets(
                sub_n,
                item.score_refs[s:e],
                bp_sub,
                qpbs[s:e],
                ref_pulses_win=rp_aligned[s:e],
                oracle_grid=item.oracle_grid,
                dur_scale_factor=dur_scale,
                scale_tgt=scale_tgt,
                full_window_voice_pointer=bool(full_window_voice_pointer),
                local_dur_scales_win=loc_sc,
                local_dur_valid_win=loc_valid,
            )

            for k in range(cnt):
                ref = item.score_refs[s + k]
                if ref is not None:
                    vm[k] = True
                    rd[k] = max(0.0625, ref.duration_quarter * float(loc_sc[k]))
                    rs[k] = 1 if ref.staff == 1 else 2
                    ref_phase = float(item.ref_pulses[s + k]) % 1.0
                    rph[k] = ref_phase
                    d_sub = np.abs(est_phases[k] - ref_phase)
                    on_lut[k] = np.minimum(d_sub, 1.0 - d_sub) <= 0.065

                    sid = STEP_TO_ID.get(str(ref.step or "").upper())
                    if sid is not None:
                        _, alt_chk, _ = spelling_step_to_alter_octave(sub_n[k].pitch, sid)
                        if abs(alt_chk) <= 2:
                            rsp[k] = sid
                            svm[k] = True

            x1s.append(x1w)
            ms.append(mw)
            ref_durs.append(rd)
            ref_staffs.append(rs)
            ref_spells.append(rsp)
            spell_vms.append(svm)
            onset_luts.append(on_lut)
            ref_phases.append(rph)
            under_pedals.append(up)
            masks_valid.append(vm)
            dur_vms.append(tw["dur_mask"] > 0.5)
            ottava_clss.append(tw["ottava_cls"])
            ottava_vms.append(tw["ottava_mask"] > 0.5)
            voice_poss.append(tw["voice_pos"] > 1e-6)
            voice_vms.append(tw["voice_mask"] > 0.5)
            win_meta.append(
                (
                    sub_n,
                    item.pedals,
                    item.offset_semantics,
                    grid_use,
                    item.oracle_grid,
                    bp_sub,
                    item.key_fifths,
                    item.key_mode,
                    (item.notes[s:e_la], bp[s:e_la]),
                )
            )

    if not x1s:
        return None
    return {
        "x1": np.stack(x1s, axis=0).astype(np.float32),
        "valid_mask": np.stack(ms, axis=0).astype(np.float32),
        "ref_dur": np.stack(ref_durs, axis=0),
        "ref_staff": np.stack(ref_staffs, axis=0),
        "ref_spell": np.stack(ref_spells, axis=0),
        "spell_vm": np.stack(spell_vms, axis=0),
        "onset_hit_lut": np.stack(onset_luts, axis=0),
        "ref_phase": np.stack(ref_phases, axis=0),
        "under_pedal": np.stack(under_pedals, axis=0),
        "vm": np.stack(masks_valid, axis=0),
        "dur_vm": np.stack(dur_vms, axis=0),
        "ottava_cls": np.stack(ottava_clss, axis=0),
        "ottava_vm": np.stack(ottava_vms, axis=0),
        "voice_pos": np.stack(voice_poss, axis=0),
        "voice_vm": np.stack(voice_vms, axis=0),
        "win_meta": win_meta,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_saved_m2_cfg_from_params(init_payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Infer realized Model 2 architecture metadata directly from checkpoint parameter shapes."""
    if not isinstance(init_payload, Mapping):
        return {}
    params = init_payload.get("params")
    if not isinstance(params, Mapping):
        return {}
    inferred: Dict[str, Any] = {}
    p1 = params.get("pass1")
    p2 = params.get("pass2")

    d_model_inf: Optional[int] = None
    if isinstance(p1, Mapping):
        ip1 = p1.get("in_proj")
        if isinstance(ip1, Mapping) and "kernel" in ip1:
            k_sh = tuple(np.asarray(ip1["kernel"]).shape)
            if len(k_sh) == 2:
                d_model_inf = int(k_sh[1])
                inferred["d_model"] = d_model_inf
        b1 = p1.get("blocks")
        if isinstance(b1, (Mapping, Sequence)):
            inferred["pass1_layers"] = len(b1)
            b0 = None
            if isinstance(b1, Mapping):
                b0 = b1.get(0, b1.get("0"))
            elif len(b1) > 0:
                b0 = b1[0]
            if isinstance(b0, Mapping) and isinstance(b0.get("ff1"), Mapping) and "kernel" in b0["ff1"] and d_model_inf:
                ff_dim = int(np.asarray(b0["ff1"]["kernel"]).shape[-1])
                if ff_dim > 0 and ff_dim % d_model_inf == 0:
                    inferred["ffn_mult"] = ff_dim // d_model_inf

    if isinstance(p2, Mapping):
        ip2 = p2.get("in_proj")
        p2_in_dim: Optional[int] = None
        if isinstance(ip2, Mapping) and "kernel" in ip2:
            k2_sh = tuple(np.asarray(ip2["kernel"]).shape)
            if len(k2_sh) == 2:
                p2_in_dim = int(k2_sh[0])
                inferred["pass2_input_dim"] = p2_in_dim
                if d_model_inf is None:
                    d_model_inf = int(k2_sh[1])
                    inferred["d_model"] = d_model_inf
        b2 = p2.get("blocks")
        if isinstance(b2, (Mapping, Sequence)):
            inferred["pass2_layers"] = len(b2)
            if "ffn_mult" not in inferred and d_model_inf:
                b20 = b2.get(0, b2.get("0")) if isinstance(b2, Mapping) else (b2[0] if len(b2) > 0 else None)
                if isinstance(b20, Mapping) and isinstance(b20.get("ff1"), Mapping) and "kernel" in b20["ff1"]:
                    ff2_dim = int(np.asarray(b20["ff1"]["kernel"]).shape[-1])
                    if ff2_dim > 0 and ff2_dim % d_model_inf == 0:
                        inferred["ffn_mult"] = ff2_dim // d_model_inf
        vq = p2.get("voice_q")
        if isinstance(vq, Mapping) and "kernel" in vq:
            vq_sh = tuple(np.asarray(vq["kernel"]).shape)
            if len(vq_sh) == 2:
                inferred["voice_dim"] = int(vq_sh[1])
        inferred["full_window_voice_pointer"] = "voice_dist_bias" in p2
        inferred["enable_ottava_head"] = "ottava_head" in p2
        inferred["use_voice_rel_bias"] = "voice_rel_pair_w" in p2
        if p2_in_dim is not None and d_model_inf is not None:
            if d_model_inf != M2_PASS1_DIM:
                if p2_in_dim in (M2_PASS2_DIM, M2_PASS2_DIM_V3, M2_PASS2_DIM_V4, M2_PASS2_DIM_V5):
                    inferred["shared_encoder"] = False
                elif p2_in_dim in (
                    d_model_inf + M2_PASS2_EXTRA_DIM,
                    d_model_inf + M2_PASS2_EXTRA_DIM_V3,
                    d_model_inf + M2_PASS2_EXTRA_DIM_V4,
                    d_model_inf + M2_PASS2_EXTRA_DIM_V5,
                ):
                    inferred["shared_encoder"] = True
    rc = None
    if isinstance(p1, Mapping) and p1.get("rope_cos") is not None:
        rc = p1.get("rope_cos")
    elif isinstance(p2, Mapping) and p2.get("rope_cos") is not None:
        rc = p2.get("rope_cos")
    if rc is not None and d_model_inf:
        rc_sh = tuple(np.asarray(rc).shape)
        if len(rc_sh) >= 1 and int(rc_sh[-1]) > 0 and d_model_inf % int(rc_sh[-1]) == 0:
            inferred["num_heads"] = d_model_inf // int(rc_sh[-1])
    return inferred


def _resolve_and_validate_m2_arch_config(
    *,
    init_payload: Optional[Mapping[str, Any]],
    init_ckpt: Optional[Path],
    d_model: Optional[int],
    num_heads: Optional[int],
    pass1_layers: Optional[int],
    pass2_layers: Optional[int],
    ffn_mult: Optional[int],
    voice_dim: Optional[int],
    full_window_voice_pointer: Optional[bool],
    shared_encoder: Optional[bool],
    enable_ottava_head: Optional[bool],
    use_voice_rel_bias: Optional[bool],
    pass2_input_dim: Optional[int] = None,
    strict_arch: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Resolve effective Model 2 arch config and reject explicit CLI/init_ckpt conflicts."""
    defaults: Dict[str, Any] = {
        "d_model": 192,
        "num_heads": 6,
        "pass1_layers": 3,
        "pass2_layers": 4,
        "ffn_mult": 4,
        "voice_dim": 32,
        "full_window_voice_pointer": True,
        "shared_encoder": False,
        "enable_ottava_head": True,
        "use_voice_rel_bias": True,
    }
    raw_req: Dict[str, Any] = {
        "d_model": d_model,
        "num_heads": num_heads,
        "pass1_layers": pass1_layers,
        "pass2_layers": pass2_layers,
        "ffn_mult": ffn_mult,
        "voice_dim": voice_dim,
        "full_window_voice_pointer": full_window_voice_pointer,
        "shared_encoder": shared_encoder,
        "enable_ottava_head": enable_ottava_head,
        "use_voice_rel_bias": use_voice_rel_bias,
        "pass2_input_dim": pass2_input_dim,
    }

    raw_saved_cfg: Dict[str, Any] = {}
    params_map: Optional[Mapping[str, Any]] = None
    if init_payload is not None:
        raw_saved = init_payload.get("config", {})
        if not isinstance(raw_saved, Mapping):
            raise ValueError(f"Invalid config mapping inside init_ckpt {init_ckpt}: {type(raw_saved)!r}")
        params_map = init_payload.get("params") if isinstance(init_payload.get("params"), Mapping) else None
        raw_saved_cfg = dict(raw_saved)
        if raw_saved_cfg:
            raw_saved_cfg = _normalize_saved_m2_config_dict(raw_saved_cfg, params_map)
    inferred_cfg = _infer_saved_m2_cfg_from_params(init_payload)
    saved_cfg: Dict[str, Any] = {**inferred_cfg, **raw_saved_cfg}

    has_saved = bool(saved_cfg)
    conflicts: List[str] = []
    explicit_overrides: Dict[str, Any] = {}
    resolved: Dict[str, Any] = {}

    int_structural = ("d_model", "num_heads", "pass1_layers", "pass2_layers", "ffn_mult")
    for k in int_structural:
        req_v = raw_req[k]
        if req_v is not None:
            req_i = int(req_v)
            explicit_overrides[k] = req_i
            if has_saved and k in saved_cfg and int(saved_cfg[k]) != req_i:
                conflicts.append(f"{k}: requested={req_i} != init_ckpt={int(saved_cfg[k])}")
            resolved[k] = req_i
        elif has_saved and k in saved_cfg:
            resolved[k] = int(saved_cfg[k])
        else:
            if strict_arch and init_payload is not None and k == "num_heads":
                conflicts.append(
                    "num_heads: missing from init_ckpt config and cannot be inferred from saved Param tensors "
                    "(pass explicit --num-heads or --no-strict-arch)"
                )
            resolved[k] = int(defaults[k])

    req_sh = raw_req["shared_encoder"]
    if req_sh is not None:
        req_sh_b = bool(req_sh)
        explicit_overrides["shared_encoder"] = req_sh_b
        if has_saved and "shared_encoder" in saved_cfg and bool(saved_cfg["shared_encoder"]) != req_sh_b:
            conflicts.append(f"shared_encoder: requested={req_sh_b} != init_ckpt={bool(saved_cfg['shared_encoder'])}")
        resolved["shared_encoder"] = req_sh_b
    elif has_saved and "shared_encoder" in saved_cfg:
        resolved["shared_encoder"] = bool(saved_cfg["shared_encoder"])
    else:
        resolved["shared_encoder"] = bool(defaults["shared_encoder"])

    req_vd = raw_req["voice_dim"]
    if req_vd is not None:
        req_vd_i = int(req_vd)
        explicit_overrides["voice_dim"] = req_vd_i
        if has_saved and "voice_dim" in saved_cfg and int(saved_cfg["voice_dim"]) != req_vd_i and strict_arch:
            conflicts.append(
                f"voice_dim: requested={req_vd_i} != init_ckpt={int(saved_cfg['voice_dim'])} "
                f"(pass --no-strict-arch to resize voice head)"
            )
        resolved["voice_dim"] = req_vd_i
    elif has_saved and "voice_dim" in saved_cfg:
        resolved["voice_dim"] = int(saved_cfg["voice_dim"])
    else:
        resolved["voice_dim"] = int(defaults["voice_dim"])

    req_vp = raw_req["full_window_voice_pointer"]
    if req_vp is not None:
        req_vp_b = bool(req_vp)
        explicit_overrides["full_window_voice_pointer"] = req_vp_b
        if has_saved and "full_window_voice_pointer" in saved_cfg:
            saved_vp_b = bool(saved_cfg["full_window_voice_pointer"])
            if saved_vp_b != req_vp_b:
                if strict_arch:
                    conflicts.append(
                        f"full_window_voice_pointer: requested={req_vp_b} != init_ckpt={saved_vp_b} "
                        f"(pass --no-strict-arch to migrate voice pointer head)"
                    )
                elif saved_vp_b and not req_vp_b:
                    conflicts.append(
                        "full_window_voice_pointer: cannot downgrade from True to False on warm-start init_ckpt"
                    )
        resolved["full_window_voice_pointer"] = req_vp_b
    elif has_saved and "full_window_voice_pointer" in saved_cfg:
        resolved["full_window_voice_pointer"] = bool(saved_cfg["full_window_voice_pointer"])
    else:
        resolved["full_window_voice_pointer"] = bool(defaults["full_window_voice_pointer"])

    for k in ("enable_ottava_head", "use_voice_rel_bias"):
        req_b_opt = raw_req[k]
        if req_b_opt is not None:
            req_b = bool(req_b_opt)
            explicit_overrides[k] = req_b
            if has_saved and k in saved_cfg:
                saved_b = bool(saved_cfg[k])
                if saved_b and not req_b:
                    conflicts.append(f"{k}: requested=False conflicts with init_ckpt=True (downgrade disallowed)")
            resolved[k] = req_b
        elif has_saved and k in saved_cfg:
            resolved[k] = bool(saved_cfg[k])
        else:
            resolved[k] = bool(defaults[k])

    d_m = int(resolved["d_model"])
    is_sh = bool(resolved["shared_encoder"])
    allowed_extra = (
        M2_PASS2_EXTRA_DIM,
        M2_PASS2_EXTRA_DIM_V3,
        M2_PASS2_EXTRA_DIM_V4,
        M2_PASS2_EXTRA_DIM_V5,
    )

    def _norm_p2_in(val: Optional[int]) -> Optional[int]:
        if val is None or not is_sh:
            return val
        if (val - d_m) in allowed_extra:
            return val
        raw_ext = val - M2_PASS1_DIM
        if raw_ext in allowed_extra:
            return d_m + raw_ext
        return val

    v4_in_dim = (d_m + M2_PASS2_EXTRA_DIM_V4) if is_sh else M2_PASS2_DIM_V4
    saved_p2_in = _norm_p2_in(
        int(saved_cfg["pass2_input_dim"]) if has_saved and "pass2_input_dim" in saved_cfg else None
    )
    req_p2_opt = raw_req["pass2_input_dim"]
    if req_p2_opt is not None:
        req_p2_i = _norm_p2_in(int(req_p2_opt))
        assert req_p2_i is not None
        explicit_overrides["pass2_input_dim"] = req_p2_i
        if saved_p2_in is not None and req_p2_i < saved_p2_in:
            conflicts.append(
                f"pass2_input_dim: requested={req_p2_i} < init_ckpt={saved_p2_in} (downgrade disallowed)"
            )
        resolved["pass2_input_dim"] = req_p2_i
    elif saved_p2_in is not None:
        resolved["pass2_input_dim"] = max(saved_p2_in, v4_in_dim) if not strict_arch else saved_p2_in
    else:
        resolved["pass2_input_dim"] = v4_in_dim

    if conflicts:
        raise ValueError(
            f"Architecture config mismatch vs init_ckpt ({init_ckpt}): "
            + "; ".join(conflicts)
            + "."
        )
    if resolved["d_model"] <= 0 or resolved["num_heads"] <= 0 or resolved["d_model"] % resolved["num_heads"] != 0:
        raise ValueError(
            f"Invalid Model 2 transformer dimensions: d_model={resolved['d_model']}, num_heads={resolved['num_heads']}."
        )
    if resolved["voice_dim"] <= 0:
        raise ValueError(f"voice_dim must be > 0, got {resolved['voice_dim']}.")
    resolved_extra = int(resolved["pass2_input_dim"]) - (d_m if is_sh else M2_PASS1_DIM)
    if resolved_extra not in allowed_extra:
        raise ValueError(f"Unsupported resolved pass2_input_dim={resolved['pass2_input_dim']} (extra={resolved_extra}).")
    if resolved["use_voice_rel_bias"] and resolved_extra < M2_PASS2_EXTRA_DIM_V3:
        raise ValueError(
            f"use_voice_rel_bias=True requires pass2_extra_dim >= 33, got pass2_input_dim={resolved['pass2_input_dim']}."
        )

    return resolved, explicit_overrides, saved_cfg


def _verify_realized_model2_and_optimizer(
    *,
    model: TwoPassNoteRefinerNNX,
    eval_tmpl: TwoPassNoteRefinerNNX,
    train_cfg: Model2Config,
    eval_cfg: Model2Config,
    explicit_overrides: Mapping[str, Any],
    init_payload: Optional[Mapping[str, Any]],
    skipped_keys: Sequence[str],
    freeze_pass1: bool,
    params_state: nnx.State,
    opt_state: Any,
    tx: Optional[optax.GradientTransformation] = None,
    schedule: optax.Schedule,
    lr: float,
    warmup_steps: int,
    new_head_lr_mult: float,
) -> Dict[str, Any]:
    """Fail-closed post-init verification of realized Model 2 shapes, parameter counts, and optimizer LRs."""
    checks: List[Tuple[str, Any, Any]] = [
        ("model.config.d_model", int(model.config.d_model), int(train_cfg.d_model)),
        ("model.config.num_heads", int(model.config.num_heads), int(train_cfg.num_heads)),
        ("model.config.pass1_layers", int(model.config.pass1_layers), int(train_cfg.pass1_layers)),
        ("model.config.pass2_layers", int(model.config.pass2_layers), int(train_cfg.pass2_layers)),
        ("model.config.ffn_mult", int(model.config.ffn_mult), int(train_cfg.ffn_mult)),
        ("model.config.shared_encoder", bool(model.config.shared_encoder), bool(train_cfg.shared_encoder)),
        ("model.config.voice_dim", int(model.config.voice_dim), int(train_cfg.voice_dim)),
        (
            "model.config.full_window_voice_pointer",
            bool(model.config.full_window_voice_pointer),
            bool(train_cfg.full_window_voice_pointer),
        ),
        ("model.config.enable_ottava_head", bool(model.config.enable_ottava_head), bool(train_cfg.enable_ottava_head)),
        ("model.config.pass2_input_dim", int(model.config.effective_pass2_input_dim), int(train_cfg.effective_pass2_input_dim)),
        ("model.config.use_voice_rel_bias", bool(model.config.use_voice_rel_bias), bool(train_cfg.use_voice_rel_bias)),
        ("eval_cfg.d_model", int(eval_tmpl.config.d_model), int(eval_cfg.d_model)),
        ("eval_cfg.voice_dim", int(eval_tmpl.config.voice_dim), int(eval_cfg.voice_dim)),
        ("pass1.blocks", len(model.pass1.blocks), int(train_cfg.pass1_layers)),
        ("pass2.blocks", len(model.pass2.blocks), int(train_cfg.pass2_layers)),
        ("pass1.num_heads", int(model.pass1.config.num_heads), int(train_cfg.num_heads)),
        ("pass2.num_heads", int(model.pass2.config.num_heads), int(train_cfg.num_heads)),
        ("pass1.in_proj.out", int(model.pass1.in_proj.kernel[...].shape[-1]), int(train_cfg.d_model)),
        (
            "pass2.in_proj.shape",
            tuple(int(x) for x in model.pass2.in_proj.kernel[...].shape),
            (int(train_cfg.effective_pass2_input_dim), int(train_cfg.d_model)),
        ),
        ("pass2.voice_q.out", int(model.pass2.voice_q.kernel[...].shape[-1]), int(train_cfg.voice_dim)),
    ]
    for ov_k, ov_v in explicit_overrides.items():
        checks.append((f"override.{ov_k}", getattr(model.config, ov_k), ov_v))
    for label, act, exp in checks:
        if act != exp:
            raise RuntimeError(f"Post-init Model 2 verification failed for {label}: realized={act!r} != expected={exp!r}")

    n_params_train = int(count_parameters(model))
    n_params_eval = int(count_parameters(eval_tmpl))
    if n_params_train != n_params_eval:
        raise RuntimeError(
            f"Train/eval Model 2 parameter count mismatch: train={n_params_train} != eval={n_params_eval}"
        )
    if init_payload is not None and not skipped_keys:
        ckpt_params = int(sum(int(np.asarray(x).size) for x in jax.tree.leaves(init_payload["params"])))
        if n_params_train != ckpt_params:
            raise RuntimeError(
                f"Realized Model 2 parameter count mismatch vs init_ckpt: realized={n_params_train} != init={ckpt_params}"
            )

    if freeze_pass1:
        if "pass1" in params_state or "pass2" not in params_state:
            raise RuntimeError(
                f"freeze_pass1=True optimizer state verification failed: keys={list(params_state.keys())}"
            )
    else:
        if "pass1" not in params_state or "pass2" not in params_state:
            raise RuntimeError(
                f"freeze_pass1=False optimizer state verification failed: keys={list(params_state.keys())}"
            )

    realized_peak_lr = float(np.asarray(schedule(warmup_steps)))
    if not math.isclose(realized_peak_lr, float(lr), rel_tol=1e-5, abs_tol=1e-12):
        raise RuntimeError(
            f"Optimizer schedule peak LR verification failed at warmup_steps={warmup_steps}: "
            f"realized={realized_peak_lr!r} != requested lr={lr!r}"
        )

    mult = float(new_head_lr_mult)
    labels_tree = _label_model2_param_groups(params_state)
    lbl_counts = Counter(str(x) for x in jax.tree.leaves(labels_tree))
    if lbl_counts.get("base", 0) <= 0:
        raise RuntimeError(f"Optimizer param-group verification failed: no 'base' parameters found ({dict(lbl_counts)}).")
    if (train_cfg.enable_ottava_head or train_cfg.use_voice_rel_bias or abs(mult - 1.0) > 1e-6) and lbl_counts.get("new_head", 0) <= 0:
        raise RuntimeError(
            f"Optimizer param-group verification failed: 0 parameters labeled 'new_head' "
            f"(enable_ottava_head={train_cfg.enable_ottava_head}, use_voice_rel_bias={train_cfg.use_voice_rel_bias}, "
            f"new_head_lr_mult={mult})."
        )
    if abs(mult - 1.0) > 1e-6:
        inner_states = getattr(opt_state[1], "inner_states", None) if isinstance(opt_state, tuple) and len(opt_state) >= 2 else None
        if not isinstance(inner_states, Mapping) or set(inner_states.keys()) != {"base", "new_head"}:
            raise RuntimeError(
                f"Optimizer PartitionState keys verification failed for new_head_lr_mult={mult}: "
                f"got {list(inner_states.keys()) if isinstance(inner_states, Mapping) else type(opt_state)!r}"
            )

    realized_mult = 1.0
    base_probe_path: Optional[Tuple[Any, ...]] = None
    head_probe_path: Optional[Tuple[Any, ...]] = None
    for (path, leaf), (_, lbl) in zip(
        jax.tree_util.tree_leaves_with_path(params_state),
        jax.tree_util.tree_leaves_with_path(labels_tree),
    ):
        if getattr(leaf, "ndim", 0) != 1:
            continue
        if lbl == "base" and base_probe_path is None:
            base_probe_path = path
        elif lbl == "new_head" and head_probe_path is None:
            head_probe_path = path

    if abs(mult - 1.0) > 1e-6 and (tx is None or base_probe_path is None or head_probe_path is None):
        raise RuntimeError(
            f"Optimizer new_head_lr_mult={mult} requires runnable tx.update probe with 1D 'base' and 'new_head' leaves "
            f"(tx={tx is not None}, base_probe={base_probe_path is not None}, head_probe={head_probe_path is not None})."
        )

    if tx is not None and base_probe_path is not None and head_probe_path is not None:
        zero_p = jax.tree.map(jnp.zeros_like, params_state)

        def _make_probe(path, leaf):
            if path == base_probe_path or path == head_probe_path:
                return jnp.full_like(leaf, 1e-3, dtype=jnp.float32)
            return jnp.zeros_like(leaf, dtype=jnp.float32)

        def _extract_probe_mags(upd_tree) -> Tuple[float, float]:
            bv, hv = 0.0, 0.0
            for path, leaf in jax.tree_util.tree_leaves_with_path(upd_tree):
                if path == base_probe_path:
                    bv = float(jnp.mean(jnp.abs(leaf)))
                elif path == head_probe_path:
                    hv = float(jnp.mean(jnp.abs(leaf)))
            return bv, hv

        probe_g = jax.tree_util.tree_map_with_path(_make_probe, zero_p)
        upd0, _ = tx.update(probe_g, opt_state, zero_p)
        b0, h0 = _extract_probe_mags(upd0)
        if b0 <= 0.0:
            raise RuntimeError("Optimizer step-0 probe produced zero update on 'base' group.")
        realized_mult = h0 / b0
        if not math.isclose(realized_mult, mult, rel_tol=1e-2, abs_tol=1e-3):
            raise RuntimeError(
                f"Optimizer new_head LR multiplier verification failed via step-0 tx.update probe: "
                f"realized ratio={realized_mult:.4f} != expected={mult:.4f}"
            )
        if int(warmup_steps) > 0:
            has_sched_state = any(
                type(v).__name__ == "ScaleByScheduleState"
                for v in jax.tree.leaves(opt_state, is_leaf=lambda n: type(n).__name__ == "ScaleByScheduleState")
            )
            if has_sched_state:
                opt_warm = jax.tree.map(
                    lambda n: n._replace(count=jnp.asarray(int(warmup_steps), dtype=n.count.dtype))
                    if type(n).__name__ == "ScaleByScheduleState"
                    else n,
                    opt_state,
                    is_leaf=lambda n: type(n).__name__ == "ScaleByScheduleState",
                )
            else:
                opt_warm = jax.tree_util.tree_map_with_path(
                    lambda p, x: jnp.asarray(int(warmup_steps), dtype=x.dtype)
                    if any(getattr(k, "name", "") == "count" for k in p)
                    else x,
                    opt_state,
                )
            updw, _ = tx.update(probe_g, opt_warm, zero_p)
            bw, hw = _extract_probe_mags(updw)
            if bw <= 0.0:
                raise RuntimeError("Optimizer warmup-step probe produced zero update on 'base' group.")
            realized_mult_w = hw / bw
            if not math.isclose(realized_mult_w, mult, rel_tol=1e-2, abs_tol=1e-3):
                raise RuntimeError(
                    f"Optimizer new_head LR multiplier verification failed via warmup tx.update probe: "
                    f"realized ratio={realized_mult_w:.4f} != expected={mult:.4f}"
                )
            sched_0 = float(np.asarray(schedule(0)))
            if float(lr) > sched_0 + 1e-12 and (has_sched_state or float(lr) > sched_0 * 10.0) and bw <= b0:
                raise RuntimeError(
                    f"Optimizer warmup schedule progression probe failed: warmup_step_upd={bw:.3e} <= step0_upd={b0:.3e}"
                )

    realized_head_peak_lr = realized_peak_lr * realized_mult
    if not math.isclose(realized_head_peak_lr, float(lr) * mult, rel_tol=1e-2, abs_tol=1e-8):
        raise RuntimeError(
            f"Optimizer new-head peak LR verification failed: realized={realized_head_peak_lr!r} != expected={float(lr) * mult!r}"
        )

    return {
        "params": n_params_train,
        "base_peak_lr": realized_peak_lr,
        "new_head_peak_lr": realized_head_peak_lr,
        "realized_new_head_mult": realized_mult,
        "group_leaf_counts": dict(lbl_counts),
    }


# ---------------------------------------------------------------------------
# Main Two-Pass Training Loop (BF16 + Muon + EMA + --grad-accum via lax.scan)
# ---------------------------------------------------------------------------
def train_model2(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Optional[Path],
    checkpoint_dir: Optional[Path],
    pdmx_clean_dir: Optional[Path],
    output_dir: Path,
    v050_cache_dir: Optional[Path] = None,
    v050_checkpoint_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    external_mix: float = 0.25,
    external_license: str = "all",
    external_max_perfs_per_work: int = 6,
    model1_ckpt: Optional[Path] = None,
    beat_metre_ckpt: Optional[Path] = None,
    init_ckpt: Optional[Path] = None,
    oof_pass1_ckpt: Optional[Path] = None,
    oof_pass1_map: Optional[Path] = None,
    oof_fold_index: Optional[int] = None,
    oof_num_folds: int = 3,
    train_only_no_internal_dev: bool = False,
    train_val_mod: int = 10,
    extra_exclude_w10_json: Optional[Path] = None,
    extra_exclude_mg_manifest: Optional[Path] = None,
    extra_exclude_gqp_val_pkl: Optional[Path] = None,
    extra_exclude_carve80_table: Optional[Path] = None,
    allow_insample_pass1_fallback: bool = False,
    pass1_oof_mix: float = 0.0,
    pass1_oof_warmup_steps: int = 0,
    oof_grid_cache: Optional[Path] = None,
    dev_grid_cache: Optional[Path] = None,
    expected_grid_artifact_kind: Optional[str] = None,
    allow_missing_train_grid_fallback: bool = False,
    save_oof_grid_cache_path: Optional[Path] = None,
    prod_grid_mix: float = 0.55,
    oracle_grid_mix: float = 0.25,
    perturb_grid_mix: float = 0.20,
    freeze_pass1: bool = False,
    enable_ottava_head: Optional[bool] = None,
    pass2_input_dim: Optional[int] = None,
    use_voice_rel_bias: Optional[bool] = None,
    new_head_lr_mult: float = 1.0,
    ottava_sidecar_path: Optional[Path] = None,
    reserved_dev_8vb_manifest: Optional[Path] = None,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
    allow_no_split_policy: bool = False,
    dotted_dur_weight: float = 1.20,
    dur_exp_log2_weight: float = 0.20,
    use_long_dur_sample_weights: bool = True,
    ottava_loss_weight: float = 0.20,
    ottava_class_weights: Tuple[float, float, float] = (1.0, 1.5, 3.0),
    ottava_focal_gamma: float = 0.50,
    voice_split_weight: float = 1.0,
    voice_poly_weight: float = 1.10,
    num_steps: int = 10000,
    warmup_steps: int = 500,
    batch_size: int = 64,
    grad_accum: int = 1,
    lr: float = 1.4e-3,
    eval_every: int = 1000,
    d_model: Optional[int] = None,
    num_heads: Optional[int] = None,
    pass1_layers: Optional[int] = None,
    pass2_layers: Optional[int] = None,
    ffn_mult: Optional[int] = None,
    voice_dim: Optional[int] = None,
    full_window_voice_pointer: Optional[bool] = None,
    shared_encoder: Optional[bool] = None,
    strict_arch: bool = True,
    dropout_rate: float = 0.12,
    num_workers: int = 12,
    seed: int = 43,
) -> Path:
    """Train Two-Pass Flax NNX Model 2 on oracle + perturbed + predicted grids across (n)ASAP + PDMX."""
    import multiprocessing as mp
    import queue
    import threading
    from collections import deque

    if freeze_pass1 and init_ckpt is None:
        raise ValueError("--freeze-pass1 requires --init-ckpt so Pass 1 has trained weights.")
    if init_ckpt is not None and not Path(init_ckpt).is_file():
        raise FileNotFoundError(f"Initial Model 2 checkpoint not found: {init_ckpt}")
    if beat_metre_ckpt is not None and not Path(beat_metre_ckpt).is_file():
        raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
    if expected_grid_artifact_kind is not None and str(expected_grid_artifact_kind) not in VALID_GRID_ARTIFACT_KINDS:
        raise ValueError(
            f"Unsupported expected_grid_artifact_kind={expected_grid_artifact_kind!r}; "
            f"expected one of {VALID_GRID_ARTIFACT_KINDS}."
        )
    if int(train_val_mod) < 2:
        raise ValueError(f"train_val_mod must be >= 2, got {train_val_mod!r}")
    if float(new_head_lr_mult) <= 0.0 or not math.isfinite(float(new_head_lr_mult)):
        raise ValueError(f"new_head_lr_mult must be finite and > 0, got {new_head_lr_mult!r}")

    pass1_oof_mix = float(max(0.0, min(1.0, pass1_oof_mix)))
    oof_ckpt_extra: Dict[str, Any] = {}
    if oof_pass1_map is not None and oof_pass1_ckpt is not None:
        raise ValueError("Specify at most one of --oof-pass1-map or --oof-pass1-ckpt.")
    if oof_fold_index is not None:
        if not train_only_no_internal_dev:
            raise ValueError("--oof-fold-index requires --train-only-no-internal-dev.")
        if int(oof_num_folds) < 2 or not (0 <= int(oof_fold_index) < int(oof_num_folds)):
            raise ValueError(f"Invalid --oof-fold-index={oof_fold_index} for --oof-num-folds={oof_num_folds}.")
    if pass1_oof_mix > 0.0:
        if oof_pass1_map is not None:
            if not Path(oof_pass1_map).is_file():
                raise FileNotFoundError(f"OOF Pass-1 map not found: {oof_pass1_map}")
        elif oof_pass1_ckpt is None:
            if not allow_insample_pass1_fallback:
                raise ValueError(
                    "pass1_oof_mix > 0 requires --oof-pass1-map or --oof-pass1-ckpt; refusing silent fallback to in-sample --init-ckpt. "
                    "Pass allow_insample_pass1_fallback=True (--allow-insample-pass1-fallback) to explicitly override."
                )
            if init_ckpt is None:
                raise ValueError("--allow-insample-pass1-fallback with pass1_oof_mix > 0 requires --init-ckpt.")
            warnings.warn(
                f"Using in-sample init_ckpt ({init_ckpt}) for Pass-1 OOF mix because allow_insample_pass1_fallback=True.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            oof_p1_path = Path(oof_pass1_ckpt)
            if not oof_p1_path.is_file():
                raise FileNotFoundError(f"OOF Pass-1 checkpoint not found: {oof_p1_path}")
            if init_ckpt is not None:
                init_res = Path(init_ckpt).resolve()
                oof_res = oof_p1_path.resolve()
                if oof_res == init_res or _file_sha256(oof_res) == _file_sha256(init_res):
                    if not allow_insample_pass1_fallback:
                        raise ValueError(
                            f"oof_pass1_ckpt ({oof_pass1_ckpt}) matches init_ckpt ({init_ckpt}) by resolved path or SHA-256; "
                            f"refusing in-sample Pass-1 OOF unless allow_insample_pass1_fallback=True."
                        )
                    warnings.warn(
                        f"oof_pass1_ckpt ({oof_pass1_ckpt}) matches init_ckpt ({init_ckpt}); proceeding because allow_insample_pass1_fallback=True.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            with oof_p1_path.open("rb") as f_oof_p1:
                oof_p1_payload = pickle.load(f_oof_p1)
            raw_oof_extra = oof_p1_payload.get("extra", {}) if isinstance(oof_p1_payload, Mapping) else {}
            if isinstance(raw_oof_extra, Mapping):
                oof_ckpt_extra = dict(raw_oof_extra)
            om_v = oof_ckpt_extra.get("oof_membership_verified")
            if (om_v is False or (isinstance(om_v, str) and om_v.strip().lower() == "false")) and not allow_insample_pass1_fallback:
                raise ValueError(
                    f"oof_pass1_ckpt ({oof_pass1_ckpt}) declares oof_membership_verified={om_v!r}; "
                    f"refusing unverified Pass-1 OOF unless allow_insample_pass1_fallback=True."
                )

    init_payload = None
    if init_ckpt is not None:
        with Path(init_ckpt).open("rb") as f:
            init_payload = pickle.load(f)

    arch_resolved, arch_explicit_overrides, saved_cfg = _resolve_and_validate_m2_arch_config(
        init_payload=init_payload,
        init_ckpt=Path(init_ckpt) if init_ckpt is not None else None,
        d_model=d_model,
        num_heads=num_heads,
        pass1_layers=pass1_layers,
        pass2_layers=pass2_layers,
        ffn_mult=ffn_mult,
        voice_dim=voice_dim,
        full_window_voice_pointer=full_window_voice_pointer,
        shared_encoder=shared_encoder,
        enable_ottava_head=enable_ottava_head,
        use_voice_rel_bias=use_voice_rel_bias,
        pass2_input_dim=pass2_input_dim,
        strict_arch=bool(strict_arch),
    )
    d_model = int(arch_resolved["d_model"])
    num_heads = int(arch_resolved["num_heads"])
    pass1_layers = int(arch_resolved["pass1_layers"])
    pass2_layers = int(arch_resolved["pass2_layers"])
    ffn_mult = int(arch_resolved["ffn_mult"])
    eff_voice_dim = int(arch_resolved["voice_dim"])
    full_window_voice_pointer = bool(arch_resolved["full_window_voice_pointer"])
    shared_encoder = bool(arch_resolved["shared_encoder"])
    enable_ottava_head = bool(arch_resolved["enable_ottava_head"])
    use_voice_rel_bias = bool(arch_resolved["use_voice_rel_bias"])
    resolved_p2_in_dim = int(arch_resolved["pass2_input_dim"])
    resolved_extra_dim = resolved_p2_in_dim - (d_model if shared_encoder else M2_PASS1_DIM)
    saved_vdim = int(saved_cfg.get("voice_dim", 32)) if saved_cfg else 32
    saved_vptr = bool(saved_cfg.get("full_window_voice_pointer", False)) if saved_cfg else False
    saved_p2_in = int(saved_cfg.get("pass2_input_dim", M2_PASS2_DIM)) if saved_cfg else M2_PASS2_DIM

    ottava_sidecar = None
    if ottava_sidecar_path is not None:
        if not Path(ottava_sidecar_path).is_file():
            raise FileNotFoundError(f"Requested ottava sidecar cache does not exist: {ottava_sidecar_path}")
        from .ottava_labels import load_ottava_sidecar_cache

        ottava_sidecar = load_ottava_sidecar_cache(Path(ottava_sidecar_path), manifest_path=manifest_path)

    protected_eq_keys = _collect_manifest_protected_eq_keys(manifest_path)
    reserved_eq_keys, reserved_wids, reserved_score_keys = _collect_reserved_dev_exclusions(
        reserved_dev_8vb_manifest,
        manifest_path=manifest_path,
    )
    if split_policy_path is None and not allow_no_split_policy:
        raise ValueError(
            "train_model2 requires split_policy_path (--split-policy) for fail-closed leakage protection. "
            "Pass allow_no_split_policy=True (--allow-no-split-policy) to explicitly opt out."
        )
    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            asap_train_mode=True,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    grad_accum = max(1, int(grad_accum))
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")
    micro_bs = batch_size // grad_accum

    dev_excl_eq_keys: Set[str] = set()
    dev_excl_wids: Set[str] = set()
    dev_excl_sids: Set[str] = set()
    if train_only_no_internal_dev:
        dev_excl_eq_keys, dev_excl_wids, dev_excl_sids = _collect_v20_dev_exclusions(
            w10_excl_json=extra_exclude_w10_json,
            mg_dev_manifest=extra_exclude_mg_manifest,
            gqp_val_pkl=extra_exclude_gqp_val_pkl,
            carve80_table_pkl=extra_exclude_carve80_table,
        )
        reserved_eq_keys = set(reserved_eq_keys) | dev_excl_eq_keys
        reserved_wids = set(reserved_wids) | dev_excl_wids
        reserved_score_keys = set(reserved_score_keys) | dev_excl_sids
        print(
            f"[ZERO-LEAKAGE FIREWALL] train_only_no_internal_dev=True: "
            f"dev_excl_eq={len(dev_excl_eq_keys)}, dev_excl_wids={len(dev_excl_wids)}, dev_excl_sids={len(dev_excl_sids)}",
            flush=True,
        )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    allowed_splits = ("train",) if train_only_no_internal_dev else ("train", "internal_dev")
    rows_by_id = {
        r["piece_id"]: r
        for r in manifest["rows"]
        if r["split"] in allowed_splits and r["robust_note_alignment"]
    }
    if train_only_no_internal_dev:
        assert all(r["split"] == "train" for r in rows_by_id.values())
    anns = load_annotations_json(asap_dir)
    entries = [
        e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns)
        if e.piece_id in rows_by_id
    ]
    v040_probe = (
        AudioTranscriber(checkpoint_dir, cache_dir=v040_cache_dir, pedal_extend_threshold=None, decoder="rust")
        if (v040_cache_dir is not None and checkpoint_dir is not None and Path(checkpoint_dir).is_dir())
        else None
    )
    v050_probe = (
        AudioTranscriber(
            v050_checkpoint_dir,
            cache_dir=v050_cache_dir,
            pedal_extend_threshold=None,
            decoder="rust",
            finger_release=True,
        )
        if (v050_cache_dir is not None and v050_checkpoint_dir is not None and Path(v050_checkpoint_dir).is_dir())
        else None
    )

    from .split_policy import canonical_work_equiv_keys

    train_clean, train_v050, train_v040, dev_clean, dev_v050, dev_v040 = [], [], [], [], [], []
    for idx, e in enumerate(entries, start=1):
        row = rows_by_id[e.piece_id]
        sp = row["split"]
        if sp == "train":
            cwid_a = str(row.get("canonical_work_id") or "")
            eq_a = canonical_work_equiv_keys(cwid_a) if cwid_a else frozenset()
            if (
                (exclusion_filter is not None and exclusion_filter.is_excluded(cwid_a, asap_train_mode=True))
                or (reserved_score_keys and (e.piece_id in reserved_score_keys or f"asap::{e.piece_id}" in reserved_score_keys))
                or (reserved_wids and cwid_a and cwid_a in reserved_wids)
                or (reserved_eq_keys and bool(eq_a & reserved_eq_keys))
            ):
                continue
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=True)
        if not piece.score_notes or not piece.perf_to_score_id:
            continue
        oracle = build_oracle_beatgrid_v2(piece)
        ord_clean = sorted(piece.notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        clean_refs = [piece.score_notes.get(piece.perf_to_score_id.get(n.note_id, "")) for n in ord_clean]
        clean_rp, _ = compute_piece_ref_pulses(ord_clean, clean_refs, oracle)
        ckf, ckm = estimate_key_signature(ord_clean)
        c_item = _M2CachedPiece(
            piece.piece_id, sp, ord_clean, piece.pedals, clean_refs, clean_rp, oracle, None, 0.0, ckf, ckm, "asap_clean"
        )
        (train_clean if sp == "train" else dev_clean).append(c_item)

        if v050_cache_dir is not None and Path(v050_cache_dir).is_dir():
            cpath5 = _resolve_cached_transcription_path(
                Path(v050_cache_dir),
                e.piece_id,
                v050_probe,
                expected_finger_release=True,
                expected_offset_semantics=0.0,
            )
            if cpath5 is not None and cpath5.is_file():
                tx5_notes, tx5_peds, _ = _load_cached_tx_any(cpath5)
                ord_tx5 = sorted(tx5_notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                tx5_refs = _match_tx_notes_to_score_refs(piece, ord_tx5)
                tx5_rp, _ = compute_piece_ref_pulses(ord_tx5, tx5_refs, oracle)
                v5kf, v5km = estimate_key_signature(ord_tx5)
                v5_item = _M2CachedPiece(
                    piece.piece_id, sp, ord_tx5, tx5_peds, tx5_refs, tx5_rp, oracle, None, 0.0, v5kf, v5km, "asap_v050_fr"
                )
                (train_v050 if sp == "train" else dev_v050).append(v5_item)

        if v040_cache_dir is not None and Path(v040_cache_dir).is_dir():
            cpath = _resolve_cached_transcription_path(
                Path(v040_cache_dir),
                e.piece_id,
                v040_probe,
                expected_finger_release=False,
                expected_offset_semantics=1.0,
            )
            if cpath is not None and cpath.is_file():
                tx_notes, tx_peds, _ = _load_cached_tx_any(cpath)
                ord_tx = sorted(tx_notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                tx_refs = _match_tx_notes_to_score_refs(piece, ord_tx)
                tx_rp, _ = compute_piece_ref_pulses(ord_tx, tx_refs, oracle)
                vkf, vkm = estimate_key_signature(ord_tx)
                v_item = _M2CachedPiece(
                    piece.piece_id, sp, ord_tx, tx_peds, tx_refs, tx_rp, oracle, None, 1.0, vkf, vkm, "asap_v040"
                )
                (train_v040 if sp == "train" else dev_v040).append(v_item)
        if idx % 150 == 0 or idx == len(entries):
            print(
                f"Loaded {idx}/{len(entries)} robust pieces for Model 2 "
                f"(train clean={len(train_clean)}, v050={len(train_v050)}, v040={len(train_v040)}; "
                f"dev clean={len(dev_clean)}, v050={len(dev_v050)}, v040={len(dev_v040)})",
                flush=True,
            )

    dev_audio = dev_v050 if dev_v050 else dev_v040
    dev_audio_tag = "v050" if dev_v050 else "v040"

    train_ext_by_work: Dict[str, List[_M2CachedPiece]] = defaultdict(list)
    ext_work_id_by_piece: Dict[Tuple[str, str], str] = {}
    if external_dir is not None and Path(external_dir).is_dir() and float(external_mix) > 0.0:
        from .external_corpus import iter_external_asap_pieces
        from .split_policy import canonical_work_equiv_keys
        from .splits import canonical_work_id as _canon_wid

        reserved_ext_dirs = {
            str(Path(rk).parent)
            for rk in reserved_score_keys
            if rk.lower().endswith((".mxl", ".xml", ".musicxml")) and str(Path(rk).parent) not in ("", ".")
        }
        for ep in iter_external_asap_pieces(
            Path(external_dir),
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=external_max_perfs_per_work,
            load_score_alignment=True,
            ottava_sidecar=ottava_sidecar,
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
        ):
            cwid_e = _canon_wid(ep.composer, ep.title)
            eq_e = canonical_work_equiv_keys(cwid_e) if cwid_e else frozenset()
            src_raw = str(getattr(ep, "corpus_source", "") or "")
            src_norm = "vienna4x22" if src_raw in ("vienna", "vienna4x22_clean") else src_raw
            ep_folder = str(getattr(ep, "folder", "") or "")
            if (
                (
                    reserved_score_keys
                    and (
                        ep.piece_id in reserved_score_keys
                        or f"ext::{ep.piece_id}" in reserved_score_keys
                        or f"{src_raw}::{cwid_e}" in reserved_score_keys
                        or f"{src_norm}::{cwid_e}" in reserved_score_keys
                        or f"{src_raw}::{ep.piece_id}" in reserved_score_keys
                        or f"{src_norm}::{ep.piece_id}" in reserved_score_keys
                    )
                )
                or (
                    reserved_ext_dirs
                    and any(ep_folder == d or ep_folder.startswith(d + "/") for d in reserved_ext_dirs)
                )
                or (reserved_wids and cwid_e in reserved_wids)
                or (reserved_eq_keys and bool(eq_e & reserved_eq_keys))
                or (protected_eq_keys and bool(eq_e & protected_eq_keys))
            ):
                continue
            if not ep.score_notes or not ep.perf_to_score_id or len(ep.beats_sec) < 8:
                continue
            oracle_e = build_oracle_beatgrid_v2(ep)
            ord_e = sorted(ep.notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
            refs_e = [ep.score_notes.get(ep.perf_to_score_id.get(n.note_id, "")) for n in ord_e]
            if sum(1 for r in refs_e if r is not None) < 16:
                continue
            rp_e, _ = compute_piece_ref_pulses(ord_e, refs_e, oracle_e)
            ekf, ekm = estimate_key_signature(ord_e)
            sk_e = f"ext_{src_raw}"
            e_item = _M2CachedPiece(
                ep.piece_id, "train", ord_e, ep.pedals, refs_e, rp_e, oracle_e, None, 0.0, ekf, ekm, sk_e
            )
            train_ext_by_work[cwid_e].append(e_item)
            ext_work_id_by_piece[(ep.piece_id, sk_e)] = cwid_e
        print(
            f"Loaded {sum(len(v) for v in train_ext_by_work.values())} verified external pieces across "
            f"{len(train_ext_by_work)} works for Model 2 (license={external_license}).",
            flush=True,
        )
    elif external_dir is not None and float(external_mix) <= 0.0:
        print("Skipping external corpus loading because external_mix <= 0.0.", flush=True)
    train_ext_buckets = list(train_ext_by_work.values())
    train_ext_flat = [it for bkt in train_ext_buckets for it in bkt]

    # Under --train-only-no-internal-dev, carve deterministic 10% work-disjoint train_val and optional OOF fold
    from .split_policy import canonical_work_equiv_keys as _canon_eq_keys

    fold_train_wids: List[str] = []
    fold_oof_wids: List[str] = []
    fold_train_eq: Set[str] = set()
    fold_oof_eq: Set[str] = set()
    train_val_wids: Set[str] = set()
    train_val_eq: Set[str] = set()
    if train_only_no_internal_dev:
        all_clean_wids: Set[str] = set()
        for it in train_clean:
            wid_it = str(rows_by_id.get(it.piece_id, {}).get("canonical_work_id") or "")
            if wid_it:
                all_clean_wids.add(wid_it)
        for wid_e in train_ext_by_work.keys():
            if wid_e:
                all_clean_wids.add(wid_e)
        train_val_wids, fold_of_wid, _comp_of = _assign_train_val_and_oof_folds(
            sorted(all_clean_wids), num_folds=int(oof_num_folds), val_mod=int(train_val_mod)
        )
        for wid_v in train_val_wids:
            train_val_eq.update(k for k in _canon_eq_keys(wid_v) if k and k != "::")

        def _is_val_item(pid: str, wid_hint: str = "") -> bool:
            wid = wid_hint or str(rows_by_id.get(pid, {}).get("canonical_work_id") or "")
            if wid in train_val_wids:
                return True
            if wid:
                return any(k in train_val_eq for k in _canon_eq_keys(wid) if k and k != "::")
            return False

        # Move train_val ASAP items out of train_* into dev_*
        dev_clean = [it for it in train_clean if _is_val_item(it.piece_id)]
        train_clean = [it for it in train_clean if not _is_val_item(it.piece_id)]
        dev_v050 = [it for it in train_v050 if _is_val_item(it.piece_id)]
        train_v050 = [it for it in train_v050 if not _is_val_item(it.piece_id)]
        dev_v040 = [it for it in train_v040 if _is_val_item(it.piece_id)]
        train_v040 = [it for it in train_v040 if not _is_val_item(it.piece_id)]
        dev_audio = dev_v050 if dev_v050 else dev_v040
        dev_audio_tag = "v050" if dev_v050 else "v040"
        train_ext_by_work = defaultdict(
            list,
            {w: items_w for w, items_w in train_ext_by_work.items() if not _is_val_item("", w)},
        )
        if oof_fold_index is not None:
            k_hold = int(oof_fold_index)
            fold_oof_wids = sorted(w for w, f in fold_of_wid.items() if f == k_hold)
            fold_train_wids = sorted(w for w, f in fold_of_wid.items() if f != k_hold)
            for w in fold_oof_wids:
                fold_oof_eq.update(k for k in _canon_eq_keys(w) if k and k != "::")
            for w in fold_train_wids:
                fold_train_eq.update(k for k in _canon_eq_keys(w) if k and k != "::")
            overlap_eq = fold_train_eq & fold_oof_eq
            if overlap_eq:
                raise RuntimeError(f"OOF fold {k_hold} equiv-key overlap detected: {sorted(overlap_eq)[:5]}")

            def _is_oof_item(pid: str, wid_hint: str = "") -> bool:
                wid = wid_hint or str(rows_by_id.get(pid, {}).get("canonical_work_id") or "")
                return wid in set(fold_oof_wids) or any(
                    k in fold_oof_eq for k in _canon_eq_keys(wid) if k and k != "::"
                )

            train_clean = [it for it in train_clean if not _is_oof_item(it.piece_id)]
            train_v050 = [it for it in train_v050 if not _is_oof_item(it.piece_id)]
            train_v040 = [it for it in train_v040 if not _is_oof_item(it.piece_id)]
            train_ext_by_work = defaultdict(
                list,
                {w: items_w for w, items_w in train_ext_by_work.items() if not _is_oof_item("", w)},
            )
            # Also exclude OOF works and train_val works from PDMX in fold teacher training
            reserved_eq_keys = set(reserved_eq_keys) | train_val_eq | fold_oof_eq
            print(
                f"[OOF FOLD {k_hold}/{int(oof_num_folds)}] train_works={len(fold_train_wids)} "
                f"oof_works={len(fold_oof_wids)} train_val_works={len(train_val_wids)} "
                f"(train clean={len(train_clean)}, v050={len(train_v050)}, v040={len(train_v040)}, "
                f"ext_works={len(train_ext_by_work)})",
                flush=True,
            )
        else:
            reserved_eq_keys = set(reserved_eq_keys) | train_val_eq
            print(
                f"[TRAIN-VAL val_mod={int(train_val_mod)} (~{100.0 / int(train_val_mod):.1f}%)] train_val_works={len(train_val_wids)} "
                f"(dev clean={len(dev_clean)}, v050={len(dev_v050)}, v040={len(dev_v040)}; "
                f"train clean={len(train_clean)}, v050={len(train_v050)}, v040={len(train_v040)}, "
                f"ext_works={len(train_ext_by_work)})",
                flush=True,
            )
    train_ext_buckets = list(train_ext_by_work.values())
    train_ext_flat = [it for bkt in train_ext_buckets for it in bkt]
    active_ext_items = train_ext_flat if (float(external_mix) > 0.0 and bool(train_ext_buckets)) else []
    train_m1_items = train_clean + train_v050 + train_v040 + active_ext_items
    dev_m1_items = dev_audio + dev_clean

    # Load manifest-validated dev & OOF production grids (disabling train prod_grid_mix unless oof_grid_cache is given)
    loaded_oof_grids: Dict[Tuple[str, str], BeatGridV2] = {}
    if dev_grid_cache is not None:
        dev_cache_path = Path(dev_grid_cache)
        loaded_dev_grids, dev_actual_kind, _ = _load_oof_prod_grid_cache_with_meta(
            dev_cache_path,
            manifest_path=manifest_path,
            expected_grid_artifact_kind=None,
        )
        for item in dev_m1_items:
            pg = loaded_dev_grids.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
        n_hit_dev_aud = sum(1 for it in dev_audio if it.pred_grid is not None)
        n_hit_dev_cln = sum(1 for it in dev_clean if it.pred_grid is not None)
        print(
            f"Loaded dev prod grids from {dev_cache_path} (artifact_kind={dev_actual_kind!r}): "
            f"dev_{dev_audio_tag}={n_hit_dev_aud}/{len(dev_audio)}, dev_clean={n_hit_dev_cln}/{len(dev_clean)}.",
            flush=True,
        )
        missing_dev_aud = [(it.piece_id, it.source_kind) for it in dev_audio if it.pred_grid is None]
        missing_dev_cln = [(it.piece_id, it.source_kind) for it in dev_clean if it.pred_grid is None]
        if missing_dev_aud or missing_dev_cln:
            raise RuntimeError(
                f"Fail-closed dev grid coverage check failed for {dev_cache_path}: "
                f"missing dev_{dev_audio_tag}={len(missing_dev_aud)} {missing_dev_aud[:3]}, "
                f"dev_clean={len(missing_dev_cln)} {missing_dev_cln[:3]}."
            )

    if oof_grid_cache is not None:
        oof_cache_path = Path(oof_grid_cache)
        loaded_oof_grids, cache_actual_kind, _cache_allowed_splits = _load_oof_prod_grid_cache_with_meta(
            oof_cache_path,
            manifest_path=manifest_path,
            expected_grid_artifact_kind=expected_grid_artifact_kind,
        )
        target_items = train_m1_items if dev_grid_cache is not None else (train_m1_items + dev_m1_items)
        for item in target_items:
            pg = loaded_oof_grids.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
        n_hit_train = sum(1 for it in train_m1_items if it.pred_grid is not None)
        n_hit_dev_aud = sum(1 for it in dev_audio if it.pred_grid is not None)
        n_hit_dev_cln = sum(1 for it in dev_clean if it.pred_grid is not None)
        print(
            f"Loaded OOF prod grids from {oof_cache_path} (artifact_kind={cache_actual_kind!r}): "
            f"train={n_hit_train}/{len(train_m1_items)}, "
            f"dev_{dev_audio_tag}={n_hit_dev_aud}/{len(dev_audio)}, "
            f"dev_clean={n_hit_dev_cln}/{len(dev_clean)}.",
            flush=True,
        )
        if dev_grid_cache is None:
            missing_dev_aud = [(it.piece_id, it.source_kind) for it in dev_audio if it.pred_grid is None]
            missing_dev_cln = [(it.piece_id, it.source_kind) for it in dev_clean if it.pred_grid is None]
            if missing_dev_aud or missing_dev_cln:
                raise RuntimeError(
                    f"Fail-closed OOF dev coverage check failed for {oof_cache_path}: "
                    f"missing dev_{dev_audio_tag}={len(missing_dev_aud)} {missing_dev_aud[:3]}, "
                    f"dev_clean={len(missing_dev_cln)} {missing_dev_cln[:3]}."
                )
        missing_train = [it for it in train_m1_items if it.pred_grid is None]
        if missing_train and float(prod_grid_mix) > 0.0:
            miss_by_src = dict(Counter(it.source_kind for it in missing_train))
            if not bool(allow_missing_train_grid_fallback):
                raise RuntimeError(
                    f"Fail-closed OOF train coverage check failed for {oof_cache_path} "
                    f"(artifact_kind={cache_actual_kind!r}, expected={expected_grid_artifact_kind!r}): "
                    f"missing {len(missing_train)}/{len(train_m1_items)} train entries {miss_by_src} "
                    f"(e.g. {[(it.piece_id, it.source_kind) for it in missing_train[:3]]}). "
                    f"Pass allow_missing_train_grid_fallback=True (--allow-missing-train-grid-fallback) "
                    f"to explicitly allow oracle/perturbed fallback on uncovered training entries."
                )
            warnings.warn(
                f"oof_grid_cache {oof_cache_path} is missing {len(missing_train)}/{len(train_m1_items)} "
                f"train entries {miss_by_src}; falling back to oracle/perturbed grids for uncovered entries.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif missing_train:
            print(
                f"Skipping train OOF grid coverage enforcement ({len(missing_train)}/{len(train_m1_items)} missing) "
                f"because prod_grid_mix={float(prod_grid_mix):.3f} <= 0.0.",
                flush=True,
            )
    else:
        if float(prod_grid_mix) != 0.0:
            print(
                f"Disabling prod_grid_mix ({float(prod_grid_mix):.3f} -> 0.0) because no explicit --oof-grid-cache was provided.",
                flush=True,
            )
            prod_grid_mix = 0.0

    missing_dev_items = [it for it in dev_m1_items if it.pred_grid is None]
    if oof_grid_cache is None and dev_grid_cache is None and missing_dev_items and model1_ckpt is not None and Path(model1_ckpt).is_file():
        t_p0 = time.perf_counter()
        payload_items = [(it.piece_id, it.source_kind, it.offset_semantics, it.notes, it.pedals) for it in missing_dev_items]
        spawn_ctx = mp.get_context("spawn")
        with spawn_ctx.Pool(processes=1) as sp_pool:
            grid_map = sp_pool.apply(
                _precompute_m1_grids_worker,
                (str(model1_ckpt), payload_items),
                {"beat_metre_ckpt_str": (str(beat_metre_ckpt) if beat_metre_ckpt is not None else None)},
            )
        n_ok = 0
        for item in missing_dev_items:
            pg = grid_map.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
                loaded_oof_grids[(item.piece_id, item.source_kind)] = pg
                n_ok += 1
        print(
            f"Precomputed {n_ok}/{len(missing_dev_items)} Model 1 + Rust predicted dev grids in {time.perf_counter()-t_p0:.1f}s.",
            flush=True,
        )
        if save_oof_grid_cache_path is not None and loaded_oof_grids:
            save_oof_prod_grid_cache(
                Path(save_oof_grid_cache_path),
                loaded_oof_grids,
                manifest_path=manifest_path,
                artifact_kind="production_dev_prediction",
                extra_meta={
                    "model1_ckpt": str(model1_ckpt),
                    **({"beat_metre_ckpt": str(beat_metre_ckpt)} if beat_metre_ckpt is not None else {}),
                },
            )
    for tag_s, seq_s in (("clean", train_clean), ("v050", train_v050), ("v040", train_v040), ("external", active_ext_items)):
        if seq_s:
            cov_s = sum(1 for it in seq_s if it.pred_grid is not None)
            print(f"Realized M2 train pred_grid coverage [{tag_s}]: {cov_s}/{len(seq_s)}", flush=True)

    # Load precomputed 3-fold OOF Pass-1 map OR run single-ckpt OOF worker
    unc_stats_loaded: Optional[Dict[str, Any]] = None
    if oof_pass1_map is not None and pass1_oof_mix > 0.0:
        t_o0 = time.perf_counter()
        with Path(oof_pass1_map).open("rb") as f_om:
            om_doc = pickle.load(f_om)
        oof_map_loaded = om_doc["oof_map"]
        unc_stats_loaded = om_doc.get("unc_sampler_stats")
        f_prov = om_doc.get("fold_provenance")
        if not f_prov:
            raise ValueError(
                f"OOF Pass-1 map {oof_pass1_map} is missing required non-empty 'fold_provenance'."
            )
        for fp in f_prov:
            tr_eq = set(fp.get("train_equiv_keys", ()))
            oo_eq = set(fp.get("oof_equiv_keys", ()))
            if tr_eq & oo_eq:
                raise RuntimeError(f"OOF Pass-1 map fold {fp.get('fold')} has train/oof equiv overlap: {sorted(tr_eq & oo_eq)[:5]}")
            if train_val_eq and (tr_eq & train_val_eq):
                raise RuntimeError(f"OOF Pass-1 map fold {fp.get('fold')} overlaps train_val: {sorted(tr_eq & train_val_eq)[:5]}")
            if dev_excl_eq_keys and (tr_eq & dev_excl_eq_keys):
                raise RuntimeError(f"OOF Pass-1 map fold {fp.get('fold')} overlaps dev exclusions: {sorted(tr_eq & dev_excl_eq_keys)[:5]}")
        need_ora = float(oracle_grid_mix) > 0.0
        need_pred = float(prod_grid_mix) > 0.0
        n_oof_ora, n_oof_pred = 0, 0
        miss_ora, miss_pred = [], []
        for it in train_m1_items:
            if not it.notes:
                continue
            if need_ora:
                po = oof_map_loaded.get((it.piece_id, it.source_kind, "oracle"))
                if po is not None and len(po) >= 3 and len(po[0]) == len(it.notes) and len(po[1]) == len(it.notes) and po[2].shape == (len(it.notes), M2_PASS1_UNC_DIM):
                    it.oof_p1_oracle = po
                    n_oof_ora += 1
                else:
                    miss_ora.append((it.piece_id, it.source_kind))
            if need_pred and it.pred_grid is not None:
                pp = oof_map_loaded.get((it.piece_id, it.source_kind, "pred"))
                if pp is not None and len(pp) >= 3 and len(pp[0]) == len(it.notes) and len(pp[1]) == len(it.notes) and pp[2].shape == (len(it.notes), M2_PASS1_UNC_DIM):
                    it.oof_p1_pred = pp
                    n_oof_pred += 1
                else:
                    miss_pred.append((it.piece_id, it.source_kind))
        if miss_ora or miss_pred:
            raise RuntimeError(
                f"OOF Pass-1 map {oof_pass1_map} missing entries: oracle={len(miss_ora)} {miss_ora[:3]}, pred={len(miss_pred)} {miss_pred[:3]}"
            )
        print(
            f"Loaded verified 3-fold OOF Pass-1 map (oracle={n_oof_ora}, pred={n_oof_pred}, "
            f"folds={len(f_prov)}, has_unc_bank={unc_stats_loaded is not None}) "
            f"from {Path(oof_pass1_map).name} in {time.perf_counter()-t_o0:.1f}s.",
            flush=True,
        )
        eff_oof_ckpt = None
    elif oof_pass1_ckpt is not None:
        eff_oof_ckpt = oof_pass1_ckpt
    elif pass1_oof_mix > 0.0:
        if not allow_insample_pass1_fallback:
            raise ValueError(
                "pass1_oof_mix > 0 requires --oof-pass1-ckpt unless --allow-insample-pass1-fallback is set."
            )
        eff_oof_ckpt = init_ckpt
    else:
        eff_oof_ckpt = None
    if eff_oof_ckpt is not None and pass1_oof_mix > 0.0:
        eff_oof_path = Path(eff_oof_ckpt)
        if not eff_oof_path.is_file():
            raise FileNotFoundError(f"OOF Pass-1 checkpoint not found: {eff_oof_path}")
        t_o0 = time.perf_counter()
        oof_items = train_m1_items
        # Validate checkpoint train/OOF membership metadata against active training pieces
        if oof_items:
            ckpt_tr_pids: Set[str] = set()
            for tk in ("train_piece_ids", "seen_piece_ids", "train_pieces"):
                if isinstance(oof_ckpt_extra.get(tk), (list, tuple, set)):
                    ckpt_tr_pids.update(str(x) for x in oof_ckpt_extra[tk])
            ckpt_tr_wids: Set[str] = set()
            for wk in ("train_work_ids", "seen_work_ids", "train_works"):
                if isinstance(oof_ckpt_extra.get(wk), (list, tuple, set)):
                    ckpt_tr_wids.update(str(x) for x in oof_ckpt_extra[wk])
            ckpt_oof_pids: Optional[Set[str]] = None
            for ok_p in ("oof_piece_ids", "oof_fold_piece_ids", "fold_piece_ids"):
                if isinstance(oof_ckpt_extra.get(ok_p), (list, tuple, set)):
                    cur_op = {str(x) for x in oof_ckpt_extra[ok_p]}
                    ckpt_oof_pids = cur_op if ckpt_oof_pids is None else (ckpt_oof_pids & cur_op)
            ckpt_oof_wids: Optional[Set[str]] = None
            for ok_w in ("oof_work_ids", "oof_fold_work_ids", "fold_work_ids"):
                if isinstance(oof_ckpt_extra.get(ok_w), (list, tuple, set)):
                    cur_ow = {str(x) for x in oof_ckpt_extra[ok_w]}
                    ckpt_oof_wids = cur_ow if ckpt_oof_wids is None else (ckpt_oof_wids & cur_ow)

            insample_hits: List[str] = []
            outside_fold: List[str] = []
            for it in oof_items:
                wid_it = str(rows_by_id.get(it.piece_id, {}).get("canonical_work_id") or ext_work_id_by_piece.get((it.piece_id, it.source_kind), ""))
                if it.piece_id in ckpt_tr_pids or (wid_it and wid_it in ckpt_tr_wids):
                    insample_hits.append(it.piece_id)
                elif (ckpt_oof_pids is not None and it.piece_id not in ckpt_oof_pids) or (
                    ckpt_oof_wids is not None and (not wid_it or wid_it not in ckpt_oof_wids)
                ):
                    outside_fold.append(it.piece_id)
            if (insample_hits or outside_fold) and not allow_insample_pass1_fallback:
                raise ValueError(
                    f"oof_pass1_ckpt ({eff_oof_path}) failed OOF fold provenance check: "
                    f"insample_overlap={len(insample_hits)} {insample_hits[:3]}, "
                    f"outside_oof_fold={len(outside_fold)} {outside_fold[:3]}."
                )
            has_pos_fold = (ckpt_oof_pids is not None and len(ckpt_oof_pids) > 0) or (
                ckpt_oof_wids is not None and len(ckpt_oof_wids) > 0
            )
            has_verified_excl = (oof_ckpt_extra.get("oof_membership_verified") is True) and bool(
                ckpt_tr_pids or ckpt_tr_wids
            )
            if not (has_pos_fold or has_verified_excl) and not allow_insample_pass1_fallback:
                raise ValueError(
                    f"oof_pass1_ckpt ({eff_oof_path}) lacks positive OOF provenance covering active training pieces "
                    f"(expected 'oof_piece_ids'/'oof_work_ids' or 'oof_membership_verified=True' with 'train_piece_ids'/'train_work_ids'); "
                    f"refusing potentially in-sample Pass-1 OOF unless allow_insample_pass1_fallback=True."
                )
            if insample_hits or outside_fold:
                warnings.warn(
                    f"oof_pass1_ckpt ({eff_oof_path}) overlaps training or falls outside declared OOF fold "
                    f"(insample={len(insample_hits)}, outside={len(outside_fold)}); continuing via allow_insample_pass1_fallback=True.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        need_ora = float(oracle_grid_mix) > 0.0
        need_pred = float(prod_grid_mix) > 0.0
        expected_ora: List[Tuple[str, str, int]] = []
        expected_pred: List[Tuple[str, str, int]] = []
        oof_payload: List[Tuple[str, str, float, str, List[NoteEvent], List[PedalInterval], BeatGridV2]] = []
        for it in oof_items:
            if not it.notes:
                continue
            if need_ora:
                expected_ora.append((it.piece_id, it.source_kind, len(it.notes)))
                oof_payload.append((it.piece_id, it.source_kind, it.offset_semantics, "oracle", it.notes, it.pedals, it.oracle_grid))
            if need_pred and it.pred_grid is not None:
                expected_pred.append((it.piece_id, it.source_kind, len(it.notes)))
                oof_payload.append((it.piece_id, it.source_kind, it.offset_semantics, "pred", it.notes, it.pedals, it.pred_grid))

        oof_map: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
        if oof_payload:
            spawn_ctx = mp.get_context("spawn")
            with spawn_ctx.Pool(processes=1) as sp_pool:
                oof_map = sp_pool.apply(
                    _precompute_pass1_oof_worker,
                    (str(eff_oof_path), oof_payload),
                    {"fail_on_error": (not allow_insample_pass1_fallback)},
                )
        n_oof_ora, n_oof_pred = 0, 0
        missing_ora: List[Tuple[str, str]] = []
        missing_pred: List[Tuple[str, str]] = []
        for it in oof_items:
            if not it.notes:
                continue
            if need_ora:
                po = oof_map.get((it.piece_id, it.source_kind, "oracle"))
                if po is not None and len(po[0]) == len(it.notes) and len(po[1]) == len(it.notes):
                    it.oof_p1_oracle = po
                    n_oof_ora += 1
                else:
                    missing_ora.append((it.piece_id, it.source_kind))
            if need_pred and it.pred_grid is not None:
                pp = oof_map.get((it.piece_id, it.source_kind, "pred"))
                if pp is not None and len(pp[0]) == len(it.notes) and len(pp[1]) == len(it.notes):
                    it.oof_p1_pred = pp
                    n_oof_pred += 1
                else:
                    missing_pred.append((it.piece_id, it.source_kind))
        if (oof_items and (need_ora or need_pred) and not oof_payload) or missing_ora or missing_pred:
            err_msg = (
                f"Fail-closed Pass-1 OOF precompute coverage check failed from {eff_oof_path}: "
                f"missing_oracle={len(missing_ora)}/{len(expected_ora)} {missing_ora[:3]}, "
                f"missing_pred={len(missing_pred)}/{len(expected_pred)} {missing_pred[:3]}."
            )
            if not allow_insample_pass1_fallback:
                raise RuntimeError(err_msg)
            warnings.warn(err_msg, RuntimeWarning, stacklevel=2)
        print(
            f"Precomputed OOF structured Pass-1 outputs (oracle={n_oof_ora}/{len(expected_ora)}, "
            f"pred={n_oof_pred}/{len(expected_pred)}, mix={pass1_oof_mix:.2f}) "
            f"from {eff_oof_path.name} in {time.perf_counter()-t_o0:.1f}s.",
            flush=True,
        )

    pdmx_scores = (
        _load_pdmx_scores_with_ottava(
            pdmx_clean_dir,
            manifest_path=manifest_path,
            max_scores=20000,
            ottava_sidecar=ottava_sidecar,
            reserved_eq_keys=reserved_eq_keys,
            reserved_wids=reserved_wids,
            reserved_score_keys=reserved_score_keys,
            protected_eq_keys=protected_eq_keys,
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
        )
        if pdmx_clean_dir
        else []
    )
    print(f"Loaded {len(pdmx_scores)} PDMX scores for Model 2 online expressive synthesis.", flush=True)

    dev_v040_cohort = dev_audio
    dev_clean_cohort = dev_clean
    static_dev_clean = _prebuild_static_m2_dev(
        dev_clean_cohort, max_n=None, use_pred_grid=False, full_window_voice_pointer=bool(full_window_voice_pointer)
    )
    clean_pred_cohort = [
        it for it in dev_clean_cohort if it.pred_grid is not None and any(r is not None for r in it.score_refs)
    ]
    static_dev_clean_pred = (
        _prebuild_static_m2_dev(
            clean_pred_cohort, max_n=None, use_pred_grid=True, full_window_voice_pointer=bool(full_window_voice_pointer)
        )
        if clean_pred_cohort
        else None
    )
    static_dev_v040 = (
        _prebuild_static_m2_dev(
            dev_v040_cohort, max_n=None, use_pred_grid=False, full_window_voice_pointer=bool(full_window_voice_pointer)
        )
        if dev_v040_cohort
        else static_dev_clean
    )
    pred_cohort = [
        it for it in dev_v040_cohort if it.pred_grid is not None and any(r is not None for r in it.score_refs)
    ]
    print(
        f"Model 2 dev_{dev_audio_tag} predicted-grid coverage: {len(pred_cohort)}/{len(dev_v040_cohort)} pieces; "
        f"dev_clean coverage: {len(clean_pred_cohort)}/{len(dev_clean_cohort)} pieces",
        flush=True,
    )
    static_dev_v040_pred = (
        _prebuild_static_m2_dev(
            pred_cohort, max_n=None, use_pred_grid=True, full_window_voice_pointer=bool(full_window_voice_pointer)
        )
        if pred_cohort
        else None
    )
    static_dev_v040_ora_matched = (
        static_dev_v040
        if (not pred_cohort or len(pred_cohort) == len(dev_v040_cohort))
        else _prebuild_static_m2_dev(
            pred_cohort, max_n=None, use_pred_grid=False, full_window_voice_pointer=bool(full_window_voice_pointer)
        )
    )

    def _sdev_ott_counts(sd: Optional[Mapping[str, Any]]) -> Tuple[int, int, int]:
        if sd is None or "ottava_cls" not in sd or "ottava_vm" not in sd:
            return 0, 0, 0
        m = sd["ottava_vm"] & sd["vm"]
        cls = sd["ottava_cls"][m]
        return int(np.sum(cls == 0)), int(np.sum(cls == 1)), int(np.sum(cls == 2))

    print(
        f"Dev ottava label support (loco/8va/8vb): "
        f"{dev_audio_tag}-pred={_sdev_ott_counts(static_dev_v040_pred)} "
        f"{dev_audio_tag}-ora={_sdev_ott_counts(static_dev_v040)} "
        f"clean-pred={_sdev_ott_counts(static_dev_clean_pred)}",
        flush=True,
    )

    # Precompute anchored 8vb positive & hard-negative low-bass loco indices before fork
    pdmx_8vb_anchors: List[Tuple[int, np.ndarray]] = []
    pdmx_hardneg_anchors: List[Tuple[int, np.ndarray]] = []
    for si, (_bars_s, snotes_s, _ir_s) in enumerate(pdmx_scores):
        p8_idxs = [ni for ni, sn in enumerate(snotes_s) if bool(getattr(sn, "ottava_mask", False)) and int(getattr(sn, "ottava_shift", 0)) == -1]
        if p8_idxs:
            pdmx_8vb_anchors.append((si, np.asarray(p8_idxs, dtype=np.int32)))
        hn_idxs = [
            ni
            for ni, sn in enumerate(snotes_s)
            if bool(getattr(sn, "ottava_mask", False))
            and int(getattr(sn, "ottava_shift", 0)) == 0
            and int(getattr(sn, "staff", 1)) == 2
            and int(getattr(sn, "pitch", 60)) <= 48
        ]
        if hn_idxs:
            pdmx_hardneg_anchors.append((si, np.asarray(hn_idxs, dtype=np.int32)))

    ext_8vb_buckets: List[List[Tuple[_M2CachedPiece, np.ndarray]]] = []
    ext_hardneg_buckets: List[List[Tuple[_M2CachedPiece, np.ndarray]]] = []
    for bkt_e in train_ext_buckets:
        b8: List[Tuple[_M2CachedPiece, np.ndarray]] = []
        bhn: List[Tuple[_M2CachedPiece, np.ndarray]] = []
        for it_e in bkt_e:
            p8_e = [
                ni
                for ni, rr in enumerate(it_e.score_refs)
                if rr is not None and bool(getattr(rr, "ottava_mask", False)) and int(getattr(rr, "ottava_shift", 0)) == -1
            ]
            if p8_e:
                b8.append((it_e, np.asarray(p8_e, dtype=np.int32)))
            hn_e = [
                ni
                for ni, rr in enumerate(it_e.score_refs)
                if rr is not None
                and bool(getattr(rr, "ottava_mask", False))
                and int(getattr(rr, "ottava_shift", 0)) == 0
                and int(rr.staff) == 2
                and int(rr.pitch) <= 48
            ]
            if hn_e:
                bhn.append((it_e, np.asarray(hn_e, dtype=np.int32)))
        if b8:
            ext_8vb_buckets.append(b8)
        if bhn:
            ext_hardneg_buckets.append(bhn)
    print(
        f"Anchored 8vb/hard-neg sampling pools: PDMX(8vb={len(pdmx_8vb_anchors)}, low_loco={len(pdmx_hardneg_anchors)}), "
        f"EXT(8vb_works={len(ext_8vb_buckets)}, low_loco_works={len(ext_hardneg_buckets)})",
        flush=True,
    )

    # Fork CPU workers BEFORE any JAX GPU initialization
    _M2_FORK_CTX["pdmx_scores"] = pdmx_scores
    _M2_FORK_CTX["pdmx_8vb_anchors"] = pdmx_8vb_anchors
    _M2_FORK_CTX["pdmx_hardneg_anchors"] = pdmx_hardneg_anchors
    _M2_FORK_CTX["train_clean"] = train_clean
    _M2_FORK_CTX["train_v050"] = train_v050
    _M2_FORK_CTX["train_v040"] = train_v040
    _M2_FORK_CTX["train_ext_buckets"] = train_ext_buckets
    _M2_FORK_CTX["ext_8vb_buckets"] = ext_8vb_buckets
    _M2_FORK_CTX["ext_hardneg_buckets"] = ext_hardneg_buckets
    _M2_FORK_CTX["pass1_oof_mix"] = pass1_oof_mix
    _M2_FORK_CTX["full_window_voice_pointer"] = bool(full_window_voice_pointer)
    _M2_FORK_CTX["extra_dim"] = int(resolved_extra_dim)
    _M2_FORK_CTX["unc_stats"] = unc_stats_loaded
    _M2_FORK_CTX["prod_grid_mix"] = float(prod_grid_mix)
    _M2_FORK_CTX["oracle_grid_mix"] = float(oracle_grid_mix)
    _M2_FORK_CTX["perturb_grid_mix"] = float(perturb_grid_mix)
    _M2_FORK_CTX["voice_split_weight"] = float(voice_split_weight)
    _M2_FORK_CTX["voice_poly_weight"] = float(voice_poly_weight)
    mp_ctx = mp.get_context("fork")
    proc_pool = mp_ctx.Pool(processes=max(1, num_workers))

    # Initialize JAX GPU (BF16 Tensor Cores + pure @jax.jit + grad_accum scan + on-GPU EMA + Muon)
    jax.config.update("jax_default_matmul_precision", "bfloat16")
    if freeze_pass1 and init_ckpt is None:
        raise ValueError("--freeze-pass1 requires --init-ckpt so Pass 1 has trained weights.")

    train_cfg = Model2Config(
        pass2_input_dim=resolved_p2_in_dim,
        d_model=d_model,
        num_heads=num_heads,
        pass1_layers=pass1_layers,
        pass2_layers=pass2_layers,
        ffn_mult=ffn_mult,
        voice_dim=eff_voice_dim,
        full_window_voice_pointer=full_window_voice_pointer,
        shared_encoder=shared_encoder,
        dropout_rate=dropout_rate,
        compute_dtype="bfloat16",
        enable_ottava_head=bool(enable_ottava_head),
        use_voice_rel_bias=bool(use_voice_rel_bias),
    )
    eval_cfg = Model2Config(
        pass2_input_dim=resolved_p2_in_dim,
        d_model=d_model,
        num_heads=num_heads,
        pass1_layers=pass1_layers,
        pass2_layers=pass2_layers,
        ffn_mult=ffn_mult,
        voice_dim=eff_voice_dim,
        full_window_voice_pointer=full_window_voice_pointer,
        shared_encoder=shared_encoder,
        dropout_rate=dropout_rate,
        compute_dtype="float32",
        enable_ottava_head=bool(enable_ottava_head),
        use_voice_rel_bias=bool(use_voice_rel_bias),
    )
    model = TwoPassNoteRefinerNNX(train_cfg, rngs=nnx.Rngs(seed))
    skipped_keys: List[str] = []
    if init_payload is not None:
        gd_init, p_init, rest_init = nnx.split(model, nnx.Param, ...)
        need_v3_exp = bool(
            (enable_ottava_head and not bool(saved_cfg.get("enable_ottava_head", False)))
            or (int(train_cfg.effective_pass2_input_dim) > saved_p2_in)
            or (use_voice_rel_bias and not bool(saved_cfg.get("use_voice_rel_bias", False)))
        )
        merged_p, skipped_keys = merge_model2_init_params(
            nnx.to_pure_dict(p_init),
            init_payload["params"],
            allow_voice_pointer_migration=(bool(full_window_voice_pointer) != saved_vptr),
            allow_voice_head_resize=(eff_voice_dim != saved_vdim),
            allow_v3_expansion=need_v3_exp,
        )
        nnx.replace_by_pure_dict(p_init, merged_p)
        model = nnx.merge(gd_init, p_init, rest_init)
        skip_note = f", newly initialized={skipped_keys}" if skipped_keys else ""
        print(f"Initialized Model 2 weights from {init_ckpt} (freeze_pass1={freeze_pass1}{skip_note}).", flush=True)

    print(
        f"Initialized TwoPassNoteRefinerNNX (d={d_model}, h={num_heads}, L1={pass1_layers}, L2={pass2_layers}, "
        f"ffn={ffn_mult}x, vd={eff_voice_dim}, full_vptr={full_window_voice_pointer}, shared={shared_encoder}, "
        f"p2_in={resolved_p2_in_dim}, ott={enable_ottava_head}, vrel={use_voice_rel_bias}, "
        f"BS={batch_size}, accum={grad_accum}x{micro_bs}, BF16+Muon, "
        f"freeze_p1={freeze_pass1}, new_head_mult={new_head_lr_mult:.2f}, oof_mix={pass1_oof_mix:.2f}): "
        f"{count_parameters(model):,} params (P1={count_parameters(model.pass1):,}, P2={count_parameters(model.pass2):,})",
        flush=True,
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5,
        peak_value=lr,
        warmup_steps=warmup_steps,
        decay_steps=max(warmup_steps + 100, num_steps),
        end_value=lr * 0.04,
    )

    graphdef, full_params_state, rest_state = nnx.split(model, nnx.Param, ...)
    p1_frozen_state = full_params_state["pass1"] if freeze_pass1 else None
    p1_hash_pre = _hash_nnx_param_tree(p1_frozen_state) if (freeze_pass1 and p1_frozen_state is not None) else None
    params_state = nnx.State({"pass2": full_params_state["pass2"]}) if freeze_pass1 else full_params_state
    tx = build_model2_optimizer(
        params_state,
        schedule,
        new_head_lr_mult=new_head_lr_mult,
        weight_decay=2.5e-2,
        grad_clip_norm=1.0,
    )
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)
    ema_decay = jnp.asarray(0.996, dtype=jnp.float32)

    def _assemble_full_params(p_tr):
        if freeze_pass1:
            return nnx.State({"pass1": p1_frozen_state, "pass2": p_tr["pass2"]})
        return p_tr

    @jax.jit(donate_argnums=(0, 1, 2))
    def pure_train_step_m2(p_state, o_state, e_state, batch, step_key):
        def _micro_grad(ps, mb, mkey):
            def loss_fn(p):
                m = nnx.merge(graphdef, _assemble_full_params(p), rest_state)
                return compute_model2_loss(
                    m,
                    mb,
                    deterministic=False,
                    rngs=nnx.Rngs(mkey),
                    freeze_pass1=freeze_pass1,
                    dotted_dur_weight=dotted_dur_weight,
                    dur_exp_log2_weight=dur_exp_log2_weight,
                    use_long_dur_sample_weights=bool(use_long_dur_sample_weights),
                    ottava_loss_weight=ottava_loss_weight,
                    ottava_class_weights=ottava_class_weights,
                    ottava_focal_gamma=ottava_focal_gamma,
                )

            (_loss, met), g = jax.value_and_grad(loss_fn, has_aux=True)(ps)
            return g, met

        if grad_accum == 1:
            grads, metrics = _micro_grad(p_state, batch, step_key)
        else:
            mb_seq = jax.tree.map(lambda a: a.reshape((grad_accum, micro_bs) + a.shape[1:]), batch)
            mkeys = jax.random.split(step_key, grad_accum)
            g_zero = jax.tree.map(jnp.zeros_like, p_state)

            def _accum_body(g_acc, xs):
                mb, mk = xs
                g, met = _micro_grad(p_state, mb, mk)
                return jax.tree.map(lambda a, b: a + b, g_acc, g), met

            g_sum, met_seq = jax.lax.scan(_accum_body, g_zero, (mb_seq, mkeys))
            grads = jax.tree.map(lambda g: g / float(grad_accum), g_sum)
            metrics = jax.tree.map(lambda v: jnp.mean(v, axis=0), met_seq)

        updates, new_o = tx.update(grads, o_state, p_state)
        new_p = optax.apply_updates(p_state, updates)
        new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        return new_p, new_o, new_e, metrics

    eval_tmpl = TwoPassNoteRefinerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)
    ver_info = _verify_realized_model2_and_optimizer(
        model=model,
        eval_tmpl=eval_tmpl,
        train_cfg=train_cfg,
        eval_cfg=eval_cfg,
        explicit_overrides=arch_explicit_overrides,
        init_payload=init_payload,
        skipped_keys=skipped_keys,
        freeze_pass1=freeze_pass1,
        params_state=params_state,
        opt_state=opt_state,
        tx=tx,
        schedule=schedule,
        lr=lr,
        warmup_steps=warmup_steps,
        new_head_lr_mult=new_head_lr_mult,
    )
    print(
        f"[Arch/Opt Verified] params={ver_info['params']:,}, base_peak_lr={ver_info['base_peak_lr']:.2e}, "
        f"new_head_peak_lr={ver_info['new_head_peak_lr']:.2e}, groups={ver_info['group_leaf_counts']}",
        flush=True,
    )

    @jax.jit
    def pure_eval_pass1(p_state, x1, vm):
        m = nnx.merge(eval_gd, p_state, eval_rest)
        return m.run_pass1(x1, vm, deterministic=True)

    @jax.jit
    def pure_eval_pass2(p_state, x2, vm):
        m = nnx.merge(eval_gd, p_state, eval_rest)
        return m.run_pass2(x2, vm, deterministic=True)

    if freeze_pass1:
        full_init_for_cache = _assemble_full_params(params_state)
        for sd_c in (
            static_dev_v040,
            static_dev_v040_ora_matched,
            static_dev_v040_pred,
            static_dev_clean,
            static_dev_clean_pred,
        ):
            _attach_frozen_pass1_dev_cache(
                full_init_for_cache,
                sd_c,
                pure_eval_pass1_fn=pure_eval_pass1,
                shared_encoder=shared_encoder,
                extra_dim=int(resolved_extra_dim),
            )
        print("Cached deterministic frozen Pass-1 outputs for static dev cohorts.", flush=True)

    def eval_static_dev(p_state, sdev) -> Dict[str, Any]:
        return _eval_static_dev_with_fns(
            p_state,
            sdev,
            pure_eval_pass1_fn=pure_eval_pass1,
            pure_eval_pass2_fn=pure_eval_pass2,
            shared_encoder=shared_encoder,
            extra_dim=int(resolved_extra_dim),
            eval_cfg=eval_cfg,
        )

    def _dev_selection_score(d: Mapping[str, Any]) -> float:
        return _compute_m2_dev_selection_score(
            d, freeze_pass1=freeze_pass1, enable_ottava_head=bool(enable_ottava_head)
        )

    has_ext_m2 = len(train_ext_buckets) > 0 and external_mix > 0.0
    w_ext_m2 = float(max(0.0, min(0.75, external_mix))) if has_ext_m2 else 0.0
    if train_v050:
        base_names = ("pdmx", "clean", "v050", "v040")
        base_raw = [0.36 if pdmx_scores else 0.0, 0.24, 0.28, 0.12 if train_v040 else 0.0]
    else:
        base_names = ("pdmx", "clean", "v040")
        base_raw = [0.40 if pdmx_scores else 0.0, 0.30, 0.30 if train_v040 else 0.0]
    base_tot = sum(base_raw)
    if has_ext_m2 and base_tot > 0.0:
        src_names = base_names + ("external",)
        scale_base = (1.0 - w_ext_m2) / base_tot
        src_probs = tuple(w * scale_base for w in base_raw) + (w_ext_m2,)
    elif has_ext_m2:
        src_names = ("external",)
        src_probs = (1.0,)
    else:
        src_names = base_names
        src_probs = tuple(w / max(1e-9, base_tot) for w in base_raw)

    # Log expected realized train-grid sampling mix across all sources
    _exp_prod, _exp_ora, _exp_pert = 0.0, 0.0, 0.0
    _g3 = max(1e-9, prod_grid_mix + oracle_grid_mix + perturb_grid_mix)
    _g2 = max(1e-9, oracle_grid_mix + perturb_grid_mix)
    for _sn, _sp in zip(src_names, src_probs):
        if _sn == "pdmx":
            _exp_ora += _sp * (oracle_grid_mix / _g2)
            _exp_pert += _sp * (perturb_grid_mix / _g2)
        else:
            if _sn == "external":
                _cov = (
                    sum(
                        sum(1 for _it in _bkt if _it.pred_grid is not None) / len(_bkt)
                        for _bkt in train_ext_buckets
                        if _bkt
                    )
                    / max(1, len(train_ext_buckets))
                ) if train_ext_buckets else 0.0
            else:
                _seq = {
                    "clean": train_clean,
                    "v050": train_v050,
                    "v040": train_v040,
                }.get(_sn, [])
                _cov = (sum(1 for _it in _seq if _it.pred_grid is not None) / len(_seq)) if _seq else 0.0
            _exp_prod += _sp * _cov * (prod_grid_mix / _g3)
            _exp_ora += _sp * (_cov * (oracle_grid_mix / _g3) + (1.0 - _cov) * (oracle_grid_mix / _g2))
            _exp_pert += _sp * (_cov * (perturb_grid_mix / _g3) + (1.0 - _cov) * (perturb_grid_mix / _g2))
    print(
        f"Realized expected train grid mix: prod={_exp_prod:.3f} oracle={_exp_ora:.3f} perturb={_exp_pert:.3f} | "
        f"sources={dict(zip(src_names, [round(float(x), 3) for x in src_probs]))}",
        flush=True,
    )
    if pass1_oof_warmup_steps > 0:
        task_args = [
            (
                s,
                seed,
                batch_size,
                src_names,
                src_probs,
                pass1_oof_mix * min(1.0, float(s) / float(pass1_oof_warmup_steps)),
            )
            for s in range(1, num_steps + 1)
        ]
    else:
        task_args = [(s, seed, batch_size, src_names, src_probs, pass1_oof_mix) for s in range(1, num_steps + 1)]

    cpu_q: "queue.Queue[Tuple[Optional[Dict[str, np.ndarray]], Optional[BaseException]]]" = queue.Queue(maxsize=4)
    max_in_flight = max(4, num_workers + 4)

    def _prefetch_worker() -> None:
        err: Optional[BaseException] = None
        try:
            pending = deque()
            idx_sub = 0
            n_tot = len(task_args)
            while idx_sub < n_tot and len(pending) < max_in_flight:
                pending.append(proc_pool.apply_async(_m2_fork_worker, (task_args[idx_sub],)))
                idx_sub += 1
            while pending:
                batch_np = pending.popleft().get(timeout=180.0)
                cpu_q.put((batch_np, None))
                if idx_sub < n_tot:
                    pending.append(proc_pool.apply_async(_m2_fork_worker, (task_args[idx_sub],)))
                    idx_sub += 1
        except BaseException as exc:
            err = exc
        finally:
            cpu_q.put((None, err))

    pf_thread = threading.Thread(target=_prefetch_worker, daemon=True)
    pf_thread.start()

    for _stale_snap in output_dir.glob("model2_step_*.pkl"):
        _stale_snap.unlink(missing_ok=True)
    best_path = output_dir / "model2_best.pkl"
    last_path = output_dir / "model2_last.pkl"
    history_path = output_dir / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    val_metrics_path = output_dir / "val_metrics.json"
    ckpt_comp = _M2CheckpointCompetition(
        output_dir=output_dir,
        best_path=best_path,
        last_path=last_path,
        eval_cfg=eval_cfg,
    )
    guardrail_active = bool(init_ckpt is not None and freeze_pass1)
    t0 = time.perf_counter()
    base_key = jax.random.PRNGKey(seed)

    def _fmt_cohort_str(label: str, d: Optional[Mapping[str, Any]]) -> str:
        if d is None:
            return f"{label}=N/A"
        o8a = d.get("ott_8va_f1")
        o8b = d.get("ott_8vb_f1")
        omac = d.get("ott_pos_macro_f1")
        o8a_s = f"{o8a:.3f}" if o8a is not None else "N/A"
        o8b_s = f"{o8b:.3f}" if o8b is not None else "N/A"
        omac_s = f"{omac:.3f}" if omac is not None else "N/A"
        o_str = f" ott={omac_s}(8va={o8a_s},8vb={o8b_s})" if enable_ottava_head else ""
        return (
            f"{label} dur={d['dur_strict']:.3f}(dry={d['dur_dry']:.3f},ped={d['dur_pedal']:.3f}) "
            f"v={d['voice_ptr_acc']:.3f} sub={d['subbeat']:.3f} st={d['staff']:.3f}{o_str}"
        )

    def _evaluate_and_record(step_idx: int) -> None:
        full_ema = _assemble_full_params(ema_state)
        dc = eval_static_dev(full_ema, static_dev_clean)
        dp_cln = eval_static_dev(full_ema, static_dev_clean_pred) if static_dev_clean_pred is not None else None
        dv = eval_static_dev(full_ema, static_dev_v040)
        if static_dev_v040_pred is not None:
            dv_sel = (
                dv
                if static_dev_v040_ora_matched is static_dev_v040
                else eval_static_dev(full_ema, static_dev_v040_ora_matched)
            )
            dp_aud = eval_static_dev(full_ema, static_dev_v040_pred)
        else:
            dv_sel = dv
            dp_aud = None

        sc = _combine_m2_dev_scores(
            dv_sel, dp_aud, dp_cln, freeze_pass1=freeze_pass1, enable_ottava_head=bool(enable_ottava_head)
        )
        g_pass, g_reasons = (
            (True, [])
            if step_idx == 0
            else _check_step0_guardrails(ckpt_comp.step0_rec, dp_aud, dp_cln, enabled=guardrail_active)
        )
        g_tag = "BASE" if step_idx == 0 else ("PASS" if g_pass else f"FAIL({','.join(g_reasons)})")
        print(
            f"  [M2 DEV step {step_idx}] sc={sc:.4f} G={g_tag}\n"
            f"    {_fmt_cohort_str('clean-ora', dc)} | {_fmt_cohort_str('clean-pred', dp_cln)}\n"
            f"    {_fmt_cohort_str(f'{dev_audio_tag}-ora', dv)} | {_fmt_cohort_str(f'{dev_audio_tag}-pred', dp_aud)}",
            flush=True,
        )

        rec: Dict[str, Any] = {
            "step": int(step_idx),
            "score": float(sc),
            "guardrail_pass": bool(g_pass),
            "guardrail_reasons": list(g_reasons),
            "dev_clean": dc,
            "dev_clean_pred": dp_cln,
            "dev_v040": dv,
            "dev_v040_pred": dp_aud,
            "dev_v040_pred_coverage": f"{len(pred_cohort)}/{len(dev_v040_cohort)}",
            "dev_clean_pred_coverage": f"{len(clean_pred_cohort)}/{len(dev_clean_cohort)}",
            "freeze_pass1": bool(freeze_pass1),
            "pass1_oof_mix": float(pass1_oof_mix),
            "use_long_dur_sample_weights": bool(use_long_dur_sample_weights),
            "train_val_mod": int(train_val_mod),
        }
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec) + "\n")
            hf.flush()

        extra_ckpt = dict(rec)
        if train_only_no_internal_dev:
            extra_ckpt["train_only_no_internal_dev"] = True
            extra_ckpt["train_val_work_ids"] = sorted(train_val_wids)
            if oof_fold_index is not None:
                extra_ckpt["oof_fold_index"] = int(oof_fold_index)
                extra_ckpt["oof_num_folds"] = int(oof_num_folds)
                extra_ckpt["train_work_ids"] = fold_train_wids
                extra_ckpt["oof_work_ids"] = fold_oof_wids
                extra_ckpt["train_equiv_keys"] = sorted(fold_train_eq)
                extra_ckpt["oof_equiv_keys"] = sorted(fold_oof_eq)
                extra_ckpt["oof_membership_verified"] = bool(not (fold_train_eq & fold_oof_eq))
        if ckpt_comp.step0_rec is not None:
            extra_ckpt["step0_baseline"] = {
                "score": ckpt_comp.step0_rec["score"],
                "dev_v040_pred": ckpt_comp.step0_rec["dev_v040_pred"],
                "dev_clean_pred": ckpt_comp.step0_rec["dev_clean_pred"],
            }

        ema_m = nnx.merge(eval_gd, full_ema, eval_rest)
        ckpt_comp.record(
            step_idx=step_idx,
            sc=sc,
            g_pass=g_pass,
            rec=rec,
            extra_ckpt=extra_ckpt,
            ema_m=ema_m,
        )

    try:
        _evaluate_and_record(0)
        for step in range(1, num_steps + 1):
            batch_np, worker_err = cpu_q.get()
            if worker_err is not None:
                raise RuntimeError(f"Model 2 prefetch worker failed at step {step}") from worker_err
            if batch_np is None:
                raise RuntimeError(f"Model 2 prefetch stream ended prematurely at step {step}/{num_steps}")
            batch_jax = jax.device_put(batch_np)
            step_key = jax.random.fold_in(base_key, step)
            params_state, opt_state, ema_state, metrics = pure_train_step_m2(
                params_state, opt_state, ema_state, batch_jax, step_key
            )

            if step == 1 or step % 200 == 0:
                mp_m = {k: float(v) for k, v in metrics.items()}
                dt = time.perf_counter() - t0
                cur_lr = float(schedule(step - 1))
                cur_oof = (
                    float(pass1_oof_mix * min(1.0, float(step) / float(pass1_oof_warmup_steps)))
                    if pass1_oof_warmup_steps > 0
                    else float(pass1_oof_mix)
                )
                print(
                    f"M2 step {step:5d}/{num_steps} ({dt:6.1f}s, {(dt/step)*1000.0:5.1f}ms/st) | "
                    f"tot={mp_m['total']:.4f} on={mp_m['onset']:.4f} st={mp_m['staff']:.4f} "
                    f"sc={mp_m['scale']:.4f} dur={mp_m['dur']:.4f} dexp={mp_m['dur_exp']:.4f} cont={mp_m['cont']:.4f} "
                    f"v={mp_m['voice']:.4f} ott={mp_m['ottava']:.4f} | "
                    f"lr={cur_lr:.2e} oof={cur_oof:.2f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                _evaluate_and_record(step)
    finally:
        proc_pool.terminate()
        proc_pool.join()

    winning_rec = ckpt_comp.best_eligible_rec
    if winning_rec is not None:
        _atomic_write_text(val_metrics_path, json.dumps(winning_rec, indent=2))

    if not ckpt_comp.saved_this_run or not best_path.is_file():
        raise RuntimeError(f"Model 2 training did not produce a checkpoint in this run at {best_path}")
    if freeze_pass1 and p1_hash_pre is not None:
        p1_hash_post = _hash_nnx_param_tree(p1_frozen_state)
        if p1_hash_post != p1_hash_pre:
            raise RuntimeError(f"Frozen Pass-1 weights drifted during training: {p1_hash_pre} != {p1_hash_post}")
        with best_path.open("rb") as f_chk:
            saved_chk_p1 = pickle.load(f_chk)["params"]["pass1"]
        p1_hash_saved = _hash_nnx_param_tree(saved_chk_p1)
        if p1_hash_saved != p1_hash_pre:
            raise RuntimeError(f"Saved best checkpoint Pass-1 SHA-256 mismatch: {p1_hash_saved} != {p1_hash_pre}")
        print(f"Verified frozen Pass-1 SHA-256 invariant: {p1_hash_pre[:16]}...", flush=True)
    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train v0.2.0 Two-Pass Flax NNX Model 2 (Note Refiner).")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--v040-cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v040")
    p.add_argument("--checkpoint", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--v050-cache", type=Path, default=None, help="Optional v0.5.0 --finger-release cached transcription directory.")
    p.add_argument("--v050-checkpoint", type=Path, default=None, help="Optional v0.5.0 audio-to-MIDI checkpoint directory.")
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--external-dir", type=Path, default=None, help="Optional compiled external aligned corpus directory.")
    p.add_argument("--external-mix", type=float, default=0.25, help="Sampling fraction for external real aligned corpus.")
    p.add_argument("--external-license", type=str, default="all", choices=["all", "cc_by", "nc"], help="License filter for external corpus.")
    p.add_argument("--external-max-perfs-per-work", type=int, default=6, help="Max performances loaded per external canonical work.")
    p.add_argument("--model1-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None, help="Optional BeatMetre refiner checkpoint for dev grid precompute.")
    p.add_argument("--init-ckpt", type=Path, default=None, help="Optional Model 2 checkpoint to initialize weights from.")
    p.add_argument(
        "--oof-pass1-ckpt",
        type=Path,
        default=None,
        help="Optional Model 2 checkpoint for precomputing stitched production Pass-1 (onset, staff) inputs.",
    )
    p.add_argument(
        "--oof-pass1-map",
        type=Path,
        default=None,
        help="Optional precomputed 3-fold OOF Pass-1 map pickle `(ob, st, pass1_unc_5)` + empirical unc banks.",
    )
    p.add_argument("--oof-fold-index", type=int, default=None, help="Hold out fold k (0..K-1) of clean train works.")
    p.add_argument("--oof-num-folds", type=int, default=3, help="Number of work-disjoint OOF folds.")
    p.add_argument(
        "--train-only-no-internal-dev",
        action="store_true",
        help="Zero-leakage firewall: load ONLY split=='train', exclude all dev sets, carve work-disjoint train_val (1/train_val_mod).",
    )
    p.add_argument(
        "--train-val-mod",
        type=int,
        default=10,
        help="Modulo denominator for work-disjoint train_val carve under --train-only-no-internal-dev (default: 10).",
    )
    p.add_argument("--extra-exclude-w10-json", type=Path, default=None)
    p.add_argument("--extra-exclude-mg-manifest", type=Path, default=None)
    p.add_argument("--extra-exclude-gqp-val-pkl", type=Path, default=None)
    p.add_argument("--extra-exclude-carve80-table", type=Path, default=None)
    p.add_argument(
        "--allow-insample-pass1-fallback",
        action="store_true",
        help="Explicitly allow falling back to in-sample --init-ckpt when --pass1-oof-mix > 0 and --oof-pass1-ckpt is unset.",
    )
    p.add_argument(
        "--pass1-oof-mix",
        type=float,
        default=0.0,
        help="Probability of using precomputed structured Pass-1 inputs instead of noisy teacher forcing (e.g. 0.45).",
    )
    p.add_argument(
        "--freeze-pass1",
        action="store_true",
        help="Freeze Pass-1 weights and optimize Pass-2 only (bit-exact Pass-1 preservation).",
    )
    p.add_argument(
        "--enable-ottava-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable v3 Pass-2 3-class ottava head (inherits --init-ckpt if unset).",
    )
    p.add_argument(
        "--pass2-input-dim",
        type=int,
        default=None,
        help="Optional Pass-2 input dim override (84/97/102; defaults to v4 102 or compatible init_ckpt).",
    )
    p.add_argument(
        "--use-voice-rel-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable v3 cross-staff mask & relational bias (inherits --init-ckpt if unset).",
    )
    p.add_argument("--new-head-lr-mult", type=float, default=1.0, help="LR multiplier for new v3 heads/biases.")
    p.add_argument("--oof-grid-cache", type=Path, default=None, help="Manifest-bound OOF production BeatGridV2 cache.")
    p.add_argument("--dev-grid-cache", type=Path, default=None, help="Manifest-bound internal_dev production BeatGridV2 cache.")
    p.add_argument(
        "--expected-grid-artifact-kind",
        type=str,
        default="true_oof",
        choices=list(VALID_GRID_ARTIFACT_KINDS) + ["any"],
        help="Required artifact_kind provenance for --oof-grid-cache ('true_oof', 'frozen_teacher_prediction', 'production_dev_prediction', 'oracle_or_perturbed', or 'any').",
    )
    p.add_argument(
        "--allow-missing-train-grid-fallback",
        action="store_true",
        help="Explicitly allow falling back to oracle/perturbed grids when --oof-grid-cache lacks training pieces.",
    )
    p.add_argument("--save-oof-grid-cache", type=Path, default=None, help="Optional path to save computed OOF grids.")
    p.add_argument("--prod-grid-mix", type=float, default=0.55)
    p.add_argument("--oracle-grid-mix", type=float, default=0.25)
    p.add_argument("--perturb-grid-mix", type=float, default=0.20)
    p.add_argument("--pass1-oof-warmup-steps", type=int, default=0)
    p.add_argument("--ottava-sidecar", type=Path, default=None)
    p.add_argument("--reserved-dev-8vb-manifest", type=Path, default=None)
    p.add_argument("--split-policy", type=Path, default=None, help="Fail-closed split_policy.json path enforcing cross-corpus work exclusions (required unless --allow-no-split-policy).")
    p.add_argument("--allow-no-split-policy", action="store_true", help="Explicitly opt out of requiring --split-policy.")
    p.add_argument("--exclude-works-manifest", type=Path, default=None, help="Optional JSON manifest of extra canonical work_ids to exclude from training.")
    p.add_argument("--dotted-dur-weight", type=float, default=1.20)
    p.add_argument("--dur-exp-log2-weight", type=float, default=0.20)
    p.add_argument(
        "--use-long-dur-sample-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply 1.2x/1.4x long/cross-bar duration sample weights in Pass-2 CE loss.",
    )
    p.add_argument("--ottava-loss-weight", type=float, default=0.20)
    p.add_argument("--ottava-focal-gamma", type=float, default=0.50)
    p.add_argument("--voice-split-weight", type=float, default=1.0)
    p.add_argument("--voice-poly-weight", type=float, default=1.10)
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/model2_run"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=None, help="Transformer d_model (inherits --init-ckpt if unset, else 192).")
    p.add_argument("--num-heads", type=int, default=None, help="Attention head count (inherits --init-ckpt if unset, else 6).")
    p.add_argument("--pass1-layers", type=int, default=None, help="Pass-1 layer count (inherits --init-ckpt if unset, else 3).")
    p.add_argument("--pass2-layers", type=int, default=None, help="Pass-2 layer count (inherits --init-ckpt if unset, else 4).")
    p.add_argument("--ffn-mult", type=int, default=None, help="FFN expansion multiplier (inherits --init-ckpt if unset, else 4).")
    p.add_argument(
        "--voice-dim",
        type=int,
        default=None,
        help="Voice pointer projection dim (inherits from --init-ckpt if unset, else defaults to 32).",
    )
    p.add_argument(
        "--full-window-voice-pointer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use full-window causal [B, 512, 514] bilinear voice pointer head (inherits --init-ckpt if unset, else False).",
    )
    p.add_argument(
        "--shared-encoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Share Pass-1 hidden states into Pass-2 refinement (inherits --init-ckpt if unset, else False).",
    )
    p.add_argument(
        "--strict-arch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail loudly on any architecture/pointer-head conflict between CLI overrides and --init-ckpt.",
    )
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--num-workers", type=int, default=12)
    args = p.parse_args()

    pdmx_flag_explicit = any(
        tok == "--pdmx-dir" or tok.startswith("--pdmx-dir=") for tok in sys.argv[1:]
    )
    if pdmx_flag_explicit and not args.pdmx_dir.is_dir():
        raise FileNotFoundError(f"--pdmx-dir does not exist: {args.pdmx_dir}")

    exp_kind = None if args.expected_grid_artifact_kind == "any" else str(args.expected_grid_artifact_kind)
    train_model2(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        checkpoint_dir=args.checkpoint,
        v050_cache_dir=args.v050_cache,
        v050_checkpoint_dir=args.v050_checkpoint,
        external_dir=args.external_dir,
        external_mix=args.external_mix,
        external_license=args.external_license,
        external_max_perfs_per_work=args.external_max_perfs_per_work,
        pdmx_clean_dir=args.pdmx_dir if args.pdmx_dir.is_dir() else None,
        model1_ckpt=args.model1_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
        init_ckpt=args.init_ckpt,
        oof_pass1_ckpt=args.oof_pass1_ckpt,
        oof_pass1_map=args.oof_pass1_map,
        oof_fold_index=args.oof_fold_index,
        oof_num_folds=args.oof_num_folds,
        train_only_no_internal_dev=bool(args.train_only_no_internal_dev),
        train_val_mod=int(args.train_val_mod),
        extra_exclude_w10_json=args.extra_exclude_w10_json,
        extra_exclude_mg_manifest=args.extra_exclude_mg_manifest,
        extra_exclude_gqp_val_pkl=args.extra_exclude_gqp_val_pkl,
        extra_exclude_carve80_table=args.extra_exclude_carve80_table,
        allow_insample_pass1_fallback=bool(args.allow_insample_pass1_fallback),
        pass1_oof_mix=args.pass1_oof_mix,
        pass1_oof_warmup_steps=args.pass1_oof_warmup_steps,
        oof_grid_cache=args.oof_grid_cache,
        dev_grid_cache=args.dev_grid_cache,
        expected_grid_artifact_kind=exp_kind,
        allow_missing_train_grid_fallback=bool(args.allow_missing_train_grid_fallback),
        save_oof_grid_cache_path=args.save_oof_grid_cache,
        prod_grid_mix=args.prod_grid_mix,
        oracle_grid_mix=args.oracle_grid_mix,
        perturb_grid_mix=args.perturb_grid_mix,
        freeze_pass1=args.freeze_pass1,
        enable_ottava_head=args.enable_ottava_head,
        pass2_input_dim=args.pass2_input_dim,
        use_voice_rel_bias=args.use_voice_rel_bias,
        new_head_lr_mult=args.new_head_lr_mult,
        ottava_sidecar_path=args.ottava_sidecar,
        reserved_dev_8vb_manifest=args.reserved_dev_8vb_manifest,
        split_policy_path=args.split_policy,
        exclude_works_manifest=args.exclude_works_manifest,
        allow_no_split_policy=bool(args.allow_no_split_policy),
        dotted_dur_weight=args.dotted_dur_weight,
        dur_exp_log2_weight=args.dur_exp_log2_weight,
        use_long_dur_sample_weights=bool(args.use_long_dur_sample_weights),
        ottava_loss_weight=args.ottava_loss_weight,
        ottava_focal_gamma=args.ottava_focal_gamma,
        voice_split_weight=args.voice_split_weight,
        voice_poly_weight=args.voice_poly_weight,
        output_dir=args.output_dir,
        num_steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        eval_every=args.eval_every,
        d_model=args.d_model,
        num_heads=args.num_heads,
        pass1_layers=args.pass1_layers,
        pass2_layers=args.pass2_layers,
        ffn_mult=args.ffn_mult,
        voice_dim=args.voice_dim,
        full_window_voice_pointer=args.full_window_voice_pointer,
        shared_encoder=args.shared_encoder,
        strict_arch=bool(args.strict_arch),
        dropout_rate=args.dropout,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()

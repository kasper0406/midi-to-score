"""Flax NNX Model 2 (Two-Pass Note Refiner) training, time-domain alignment, checkpointing, and inference."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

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
from .beatgrid_v2 import BeatGridV2, MetreSegment
from .features import encode_note_window_features
from .m2_decode import (
    assign_voices_structured,
    decode_durations_and_voices_coupled,
    decode_durations_structured,
    decode_onsets_structured,
    decode_staves_viterbi,
    extract_note_grid_inputs,
)
from .model1_nnx import build_muon_optimizer, count_parameters
from .model2_nnx import (
    Model2Config,
    NoteRefinerPass1NNX,
    NoteRefinerPass2NNX,
    TwoPassNoteRefinerNNX,
    build_pass2_extra_features,
)
from .pdmx_filter import compute_protected_works_fingerprint
from .synth import ScoreNote, synthesize_expressive_performance
from .train_model1 import load_pdmx_scores
from .vocab import (
    DOTTED_BINARY_DURATION_CLASSES,
    DURATION_LOG2_ARR,
    DURATION_QUARTERS_VOCAB,
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_STRIDE_NOTES,
    M2_VOICE_LOGITS,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_OTTAVA_CLASSES,
    NUM_SPELLING_STEPS,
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
    full_window_voice_pointer: bool = False,
    local_dur_scales_win: Optional[Sequence[float]] = None,
    local_dur_valid_win: Optional[Sequence[bool]] = None,
    voice_split_weight: float = 1.0,
    voice_poly_weight: float = 1.0,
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
            delta_b = ref_b_raw - np.rint(bp_v)
        else:
            ref_b_raw = ref_on_q / qpb_v
            global_b_shift = float(np.median(ref_b_raw - bp_v))
            delta_b = (ref_b_raw - global_b_shift) - np.rint(bp_v)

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

    # O(N) hash-table multi-positive voice affinity tracking per (staff, voice) + polyphonic weighting
    staff_distinct_voices: Dict[int, Set[int]] = defaultdict(set)
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        staff_distinct_voices[int(ref.staff)].add(int(ref.voice))
    poly_staves = {s for s, vs in staff_distinct_voices.items() if len(vs) >= 2}
    last_voice_on_staff: Dict[int, int] = {}

    voice_state: Dict[Tuple[int, int], Tuple[float, List[int], float, List[int]]] = {}
    max_lb = int(voice_lookback)
    sp_w = max(1.0, float(voice_split_weight))
    pl_w = max(1.0, float(voice_poly_weight))
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        key = (ref.staff, ref.voice)
        cur_q = ref.onset_quarter
        st = voice_state.get(key)
        is_split_event = False
        if st is None:
            voice_pos[i, nv_idx] = 1.0  # new_voice
            voice_mask[i] = 1.0
            voice_state[key] = (cur_q, [i], -1e9, [])
            is_split_event = (int(ref.voice) > 1)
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
            prev_sv = last_voice_on_staff.get(int(ref.staff))
            if (prev_sv is not None and prev_sv != int(ref.voice)) or int(ref.voice) > 1:
                is_split_event = True
        last_voice_on_staff[int(ref.staff)] = int(ref.voice)
        if voice_mask[i] > 0.5:
            w_i = 1.0
            if int(ref.staff) in poly_staves:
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
    }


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
    dotted_dur_weight: float = 1.5,
    dur_exp_log2_weight: float = 0.35,
    ottava_loss_weight: float = 0.25,
    ottava_class_weights: Tuple[float, float, float] = (1.0, 4.0, 6.0),
    ottava_focal_gamma: float = 1.5,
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

    # Pass 2 duration losses: dotted-upweighted CE + continuous Huber + expected-log2-duration Huber
    d_cls = batch["dur_cls"]
    dur_logits_f32 = out["duration_logits"].astype(jnp.float32)
    dotted_mask = jnp.zeros_like(dmask)
    eff_dotted_w = max(1.0, float(dotted_dur_weight))
    if eff_dotted_w != 1.0:
        for dc in DOTTED_BINARY_DURATION_CLASSES:
            dotted_mask = jnp.maximum(dotted_mask, (d_cls == int(dc)).astype(jnp.float32))
    dur_w = dmask * jnp.where(dotted_mask > 0.5, jnp.asarray(eff_dotted_w, dtype=jnp.float32), 1.0)
    loss_dur_ce = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(dur_logits_f32, d_cls) * dur_w
    ) / jnp.maximum(1.0, jnp.sum(dur_w))

    d_denom = jnp.maximum(1.0, jnp.sum(dmask))
    loss_dur_reg = jnp.sum(
        optax.huber_loss(
            out["duration_log_q"].astype(jnp.float32),
            batch["dur_log_q"].astype(jnp.float32),
            delta=0.25,
        ) * dmask
    ) / d_denom

    # Expected log2-duration Huber loss targeting >= 0.5-octave non-grace duration misses
    n_non_grace_cls = NUM_DURATION_CLASSES - 1
    non_grace_mask = dmask * (d_cls < n_non_grace_cls).astype(jnp.float32)
    p_non_grace = jax.nn.softmax(dur_logits_f32[..., :n_non_grace_cls], axis=-1)
    log2_vocab = jnp.asarray(DURATION_LOG2_ARR, dtype=jnp.float32)[None, None, :]
    exp_log2_dur = jnp.sum(p_non_grace * log2_vocab, axis=-1)
    loss_dur_exp_log2 = jnp.sum(
        optax.huber_loss(
            exp_log2_dur,
            batch["dur_log_q"].astype(jnp.float32),
            delta=0.35,
        ) * non_grace_mask
    ) / jnp.maximum(1.0, jnp.sum(non_grace_mask))

    loss_dur = loss_dur_ce + 0.25 * loss_dur_reg + float(dur_exp_log2_weight) * loss_dur_exp_log2

    v_logits = out["voice_logits"].astype(jnp.float32)
    v_log_probs = jax.nn.log_softmax(v_logits, axis=-1)
    vpos = batch["voice_pos"].astype(jnp.float32)
    vmask = batch["voice_mask"].astype(jnp.float32) * nmask
    vweight = (
        batch["voice_weight"].astype(jnp.float32) * nmask * (batch["voice_mask"].astype(jnp.float32) > 0.5)
    ) if "voice_weight" in batch else vmask
    if bool(model.pass2.config.use_voice_rel_bias):
        # Intersect voice pointer targets with exact Pass-2 staff mask (`x2[..., -extra_dim]`) so
        # noisy/OOF Pass-1 staff flips never pin a target note to `-1e4` masked predecessors.
        extra_dim = int(model.pass2.config.pass2_extra_dim)
        staff_b = batch["x2"][..., -extra_dim].astype(jnp.float32) >= 0.5
        n_win = int(v_logits.shape[1])
        ptr_cols = int(vpos.shape[-1]) - 2
        if bool(model.pass2.config.full_window_voice_pointer):
            same_staff_ptr = (staff_b[:, :, None] == staff_b[:, None, :]).astype(jnp.float32)
        else:
            lb = int(model.pass2.config.voice_lookback)
            sb_pad = jnp.pad(staff_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)
            same_staff_ptr = jnp.stack(
                [(staff_b == sb_pad[:, lb - r : lb - r + n_win]).astype(jnp.float32) for r in range(1, lb + 1)],
                axis=-1,
            )
        vpos_eff = jnp.concatenate([vpos[..., :ptr_cols] * same_staff_ptr, vpos[..., ptr_cols:]], axis=-1)
        row_sum = jnp.sum(vpos_eff, axis=-1)
        vpos = jnp.where(row_sum[..., None] > 1e-6, vpos_eff / jnp.maximum(row_sum[..., None], 1e-6), 0.0)
        vweight = vweight * (row_sum > 1e-6).astype(jnp.float32)
    v_ce = -jnp.sum(vpos * v_log_probs, axis=-1)
    loss_voice = jnp.sum(v_ce * vweight) / jnp.maximum(1.0, jnp.sum(vweight))

    smask = batch["spelling_mask"].astype(jnp.float32) * nmask
    s_ce = optax.softmax_cross_entropy_with_integer_labels(
        out["spelling_logits"].astype(jnp.float32), batch["spelling_tgt"]
    )
    loss_spelling = jnp.sum(s_ce * smask) / jnp.maximum(1.0, jnp.sum(smask))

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
        loss_ottava = jnp.sum(o_ce * sample_cw * focal * omask) / jnp.maximum(1.0, jnp.sum(omask))

    total = (
        (0.0 if freeze_pass1 else (1.0 * loss_onset + 0.5 * loss_staff + 0.25 * loss_scale))
        + 1.0 * loss_dur
        + 0.5 * loss_voice
        + 0.35 * loss_spelling
        + float(ottava_loss_weight) * loss_ottava
    )
    return total, {
        "total": total,
        "onset": loss_onset,
        "staff": loss_staff,
        "scale": loss_scale,
        "dur": loss_dur,
        "dur_exp": loss_dur_exp_log2,
        "voice": loss_voice,
        "spell": loss_spelling,
        "ottava": loss_ottava,
    }


@nnx.jit
def predict_batch_pass1(
    pass1: NoteRefinerPass1NNX,
    x1: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return pass1(x1.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


@nnx.jit
def predict_batch_pass2(
    pass2: NoteRefinerPass2NNX,
    x2: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return pass2(x2.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def _finalize_stitched_voice_log_probs(
    acc_v_lb: np.ndarray,
    w_v_lb: np.ndarray,
    acc_v_spec: np.ndarray,
    w_node: np.ndarray,
    *,
    chunk_rows: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize stitched relative voice logits (anchored to `new_voice`) once per note over legal classes.

    Prevents window-boundary inflation of `new_voice` / `chord_mate` when a note sits near the start of
    one overlapping window (few legal predecessors) and deep inside another (many legal predecessors).
    Processes rows in chunks (`chunk_rows=1024`) so peak temporary memory stays constant O(1) wrt piece length.
    """
    n_total, v_lb_dim = acc_v_lb.shape
    stitched_v_lb = np.full((n_total, v_lb_dim), -1e9, dtype=np.float32)
    stitched_v_spec = np.empty((n_total, 2), dtype=np.float32)
    if n_total == 0:
        return stitched_v_lb, stitched_v_spec

    step = max(1, int(chunk_rows))
    for r0 in range(0, n_total, step):
        r1 = min(n_total, r0 + step)
        w_safe = np.maximum(w_node[r0:r1], 1e-6)
        rel_spec = acc_v_spec[r0:r1] / w_safe[:, None]  # [C, 2]
        w_lb_c = w_v_lb[r0:r1]
        has_lag = w_lb_c > 0.0
        rel_lb = np.where(has_lag, acc_v_lb[r0:r1] / np.maximum(1e-6, w_lb_c), -1e9)  # [C, v_lb_dim]

        combined = np.concatenate([rel_lb, rel_spec], axis=-1)  # [C, v_lb_dim + 2]
        valid_comb = np.concatenate([has_lag, np.ones((r1 - r0, 2), dtype=bool)], axis=-1)
        row_max = np.max(np.where(valid_comb, combined, -1e9), axis=-1, keepdims=True)
        exp_v = np.where(valid_comb, np.exp(np.clip(combined - row_max, -80.0, 0.0)), 0.0)
        log_z = row_max + np.log(np.maximum(1e-30, np.sum(exp_v, axis=-1, keepdims=True)))
        log_p = combined - log_z

        stitched_v_lb[r0:r1] = np.where(has_lag, log_p[:, :v_lb_dim], -1e9).astype(np.float32)
        stitched_v_spec[r0:r1] = log_p[:, v_lb_dim:].astype(np.float32)

    return stitched_v_lb, stitched_v_spec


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
            and src_arr.shape[0] < cur_node.shape[0]
        ):
            pad_rows = int(cur_node.shape[0]) - int(src_arr.shape[0])
            expanded = jnp.concatenate(
                [src_arr, jnp.zeros((pad_rows, int(cur_node.shape[1])), dtype=jnp.float32)],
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
    use_v3_dur_features: bool = True,
    use_voice_rel_bias: bool = True,
) -> Tuple[TwoPassNoteRefinerNNX, Model2Config, Dict[str, Any]]:
    """Warm-start migrate a legacy Model 2 (`v0.4.0` v2) checkpoint to v3 architecture.

    Preserves exact `pass1` and existing `pass2` weights, expands `pass2.in_proj.kernel` with exact
    zeros for the new v3 feature columns, and zero-initializes `ottava_head` and `voice_rel_*`
    biases so Pass 1 outputs and same-staff Pass 2 duration/spelling logits stay closely aligned at init.
    """
    ckpt_p = Path(v2_ckpt_path)
    with ckpt_p.open("rb") as f:
        payload = pickle.load(f)
    raw_src = payload.get("config", {})
    if target_cfg is None:
        base_cfg = Model2Config(
            window_notes=int(raw_src.get("window_notes", M2_WINDOW_NOTES)),
            pass1_input_dim=int(raw_src.get("pass1_input_dim", M2_PASS1_DIM)),
            pass2_input_dim=int(raw_src.get("pass2_input_dim", M2_PASS2_DIM)),
            d_model=int(raw_src.get("d_model", 192)),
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
            shared_encoder=bool(raw_src.get("shared_encoder", False)),
            enable_ottava_head=bool(enable_ottava_head),
            use_v3_dur_features=bool(use_v3_dur_features),
            use_voice_rel_bias=bool(use_voice_rel_bias),
        )
        eff_cfg = Model2Config(
            window_notes=base_cfg.window_notes,
            pass1_input_dim=base_cfg.pass1_input_dim,
            pass2_input_dim=base_cfg.effective_pass2_input_dim,
            d_model=base_cfg.d_model,
            num_heads=base_cfg.num_heads,
            pass1_layers=base_cfg.pass1_layers,
            pass2_layers=base_cfg.pass2_layers,
            ffn_mult=base_cfg.ffn_mult,
            voice_dim=base_cfg.voice_dim,
            voice_lookback=base_cfg.voice_lookback,
            full_window_voice_pointer=base_cfg.full_window_voice_pointer,
            dropout_rate=base_cfg.dropout_rate,
            base_rope_theta=base_cfg.base_rope_theta,
            compute_dtype="float32",
            shared_encoder=base_cfg.shared_encoder,
            enable_ottava_head=base_cfg.enable_ottava_head,
            use_v3_dur_features=base_cfg.use_v3_dur_features,
            use_voice_rel_bias=base_cfg.use_voice_rel_bias,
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
        "use_v3_dur_features": bool(eff_cfg.use_v3_dur_features),
        "use_voice_rel_bias": bool(eff_cfg.use_voice_rel_bias),
    }
    return model, eff_cfg, info


def build_model2_optimizer(
    params_state: nnx.State,
    schedule: optax.Schedule,
    *,
    new_head_lr_mult: float = 1.0,
    weight_decay: float = 2.5e-2,
    grad_clip_norm: float = 1.0,
) -> optax.GradientTransformation:
    """Build Muon+AdamW optimizer with optional higher LR multiplier for newly added v3 heads/biases."""
    mult = float(new_head_lr_mult)
    if abs(mult - 1.0) <= 1e-6:
        return build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=grad_clip_norm)

    new_tokens = ("ottava_head", "voice_rel_pair_w", "voice_rel_gap_bias")

    def _label_tree(tree: Any) -> Any:
        def _lbl(path, _leaf):
            p_str = "/".join(str(getattr(k, "key", k)) for k in path)
            for tok in new_tokens:
                if tok in p_str:
                    return "new_head"
            return "base"

        return jax.tree_util.tree_map_with_path(_lbl, tree)

    head_sched: optax.Schedule = lambda step: schedule(step) * mult  # noqa: E731
    base_tx = build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=1e9)
    head_tx = build_muon_optimizer(head_sched, weight_decay=weight_decay, grad_clip_norm=1e9)
    return optax.chain(
        optax.clip_by_global_norm(grad_clip_norm),
        optax.multi_transform({"base": base_tx, "new_head": head_tx}, param_labels=_label_tree),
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
) -> Union[ScoreResult, Tuple[ScoreResult, Dict[str, object]]]:
    """Run Two-Pass Model 2 across overlapping 512-note windows with structured Pass-1 & Pass-2 decoding."""
    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    n_total = len(ordered)
    if n_total == 0:
        empty_res = ScoreResult(grid.to_legacy_beat_grid(), 0, "major", [], [], title=title, composer=composer)
        if return_diagnostics:
            return empty_res, {"scale_probs": [0.0, 1.0, 0.0], "num_notes": 0}
        return empty_res

    b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(
        ordered, pedals, grid, offset_semantics=offset_semantics
    )

    starts = list(range(0, max(1, n_total - M2_WINDOW_NOTES + 1), M2_STRIDE_NOTES))
    if not starts or starts[-1] + M2_WINDOW_NOTES < n_total:
        last_s = max(0, n_total - M2_WINDOW_NOTES)
        if not starts or last_s != starts[-1]:
            starts.append(last_s)

    tri_w = np.minimum(
        np.arange(1, M2_WINDOW_NOTES + 1, dtype=np.float32),
        np.arange(M2_WINDOW_NOTES, 0, -1, dtype=np.float32),
    )
    tri_w = np.maximum(0.1, tri_w / (M2_WINDOW_NOTES * 0.5))

    # Encode Pass-1 window features once (reused for Pass 2!)
    x1_windows: List[np.ndarray] = []
    m_windows: List[np.ndarray] = []
    for s in starts:
        e = min(n_total, s + M2_WINDOW_NOTES)
        xw, mw = encode_note_window_features(
            ordered[s:e],
            pedals,
            b_pos[s:e],
            bib[s:e],
            ibis[s:e],
            g_ids[s:e],
            qpbs[s:e],
            confs[s:e],
            offset_semantics=offset_semantics,
        )
        x1_windows.append(xw)
        m_windows.append(mw)

    # ---- PASS 1: onset_logits, staff_logits, scale_logits (+ optional per-window hidden states) ----
    acc_onset = np.zeros((n_total, NUM_ONSET_CLASSES), dtype=np.float64)
    acc_staff = np.zeros((n_total, 2), dtype=np.float64)
    w_node = np.zeros((n_total,), dtype=np.float64)
    scale_logit_sum = np.zeros((3,), dtype=np.float64)
    scale_w_sum = 0.0
    shared_enc = bool(getattr(model2.config, "shared_encoder", False))
    h1_windows: List[np.ndarray] = []

    for b0 in range(0, len(starts), batch_size):
        b1 = min(len(starts), b0 + batch_size)
        real_n = b1 - b0
        xs = list(x1_windows[b0:b1])
        ms = list(m_windows[b0:b1])
        while len(xs) < batch_size:
            xs.append(xs[-1])
            ms.append(ms[-1])
        out1 = predict_batch_pass1(model2.pass1, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ms)))
        on_np = np.asarray(out1["onset_logits"][:real_n], dtype=np.float32)
        st_np = np.asarray(out1["staff_logits"][:real_n], dtype=np.float32)
        sc_np = np.asarray(out1["scale_logits"][:real_n], dtype=np.float32)
        if shared_enc:
            h_np = np.asarray(out1["hidden"][:real_n], dtype=np.float32)
            for idx_c in range(real_n):
                h1_windows.append(h_np[idx_c])

        for idx_c, s in enumerate(starts[b0:b1]):
            cnt = min(M2_WINDOW_NOTES, n_total - s)
            ww = tri_w[:cnt]
            if s == 0:
                ww = np.maximum(ww, 0.5)
            if s + cnt >= n_total:
                ww = np.maximum(ww, 0.5)
            acc_onset[s : s + cnt] += on_np[idx_c, :cnt] * ww[:, None]
            acc_staff[s : s + cnt] += st_np[idx_c, :cnt] * ww[:, None]
            w_node[s : s + cnt] += ww
            scale_logit_sum += sc_np[idx_c].astype(np.float64) * float(cnt)
            scale_w_sum += float(cnt)

    w_node = np.maximum(w_node, 1e-6)
    stitched_onset = acc_onset / w_node[:, None]
    stitched_staff = acc_staff / w_node[:, None]
    del acc_onset, acc_staff, w_node
    if shared_enc:
        x1_windows.clear()
    mean_scale = scale_logit_sum / max(1.0, scale_w_sum)
    mean_scale -= np.max(mean_scale)
    scale_probs = np.exp(mean_scale)
    scale_probs = (scale_probs / np.maximum(1e-12, np.sum(scale_probs))).astype(np.float32)

    # Structured Pass-1 decoding: chord-clustered onsets + beat subdivision DP + Viterbi physical staff
    has_beat_or_db_lock = any(lk.kind in ("beat", "downbeat") for lk in grid.locks)
    onset_beats, is_grace_p1, onset_classes, beat_modes = decode_onsets_structured(
        ordered, b_pos, stitched_onset, grid, allow_negative_lead=(not has_beat_or_db_lock)
    )
    eff_grid = grid
    non_grace_on = onset_beats[~is_grace_p1]
    if (
        (not has_beat_or_db_lock)
        and non_grace_on.size > 0
        and float(np.min(non_grace_on)) < -1e-4
        and len(grid.beats_sec) >= 2
    ):
        lead_shift = min(4, int(math.ceil(-float(np.min(non_grace_on)) - 1e-4)))
        if lead_shift > 0:
            open_ibis = np.diff(np.asarray(grid.beats_sec[: min(8, len(grid.beats_sec))], dtype=np.float64))
            valid_ibis = open_ibis[np.isfinite(open_ibis) & (open_ibis > 1e-3)]
            ibi0 = (
                float(np.clip(float(np.median(valid_ibis)), 0.15, 3.0))
                if valid_ibis.size > 0
                else float(np.clip(60.0 / max(float(grid.tempo_bpm_median), 20.0), 0.15, 3.0))
            )
            b0 = float(grid.beats_sec[0])
            prep_beats = [b0 - ibi0 * (lead_shift - k) for k in range(lead_shift)]
            new_dbs = [int(di) + lead_shift for di in grid.downbeat_indices]
            bpb0 = max(1, int(grid.segment_at_beat(0).beats_per_bar))
            extra_bars = 0
            if new_dbs:
                while new_dbs[0] >= bpb0:
                    new_dbs.insert(0, new_dbs[0] - bpb0)
                    extra_bars += 1
            new_segs = list(grid.metre_segments)
            if extra_bars > 0 and new_segs:
                from dataclasses import replace as _dc_replace

                new_segs = [
                    _dc_replace(seg, start_bar=0, end_bar=seg.end_bar + extra_bars)
                    if idx_s == 0
                    else _dc_replace(seg, start_bar=seg.start_bar + extra_bars, end_bar=seg.end_bar + extra_bars)
                    for idx_s, seg in enumerate(new_segs)
                ]
            new_confs = ([0.5] * lead_shift + list(grid.beat_confidences)) if grid.beat_confidences else []
            eff_grid = BeatGridV2(
                beats_sec=prep_beats + list(grid.beats_sec),
                downbeat_indices=new_dbs,
                metre_segments=new_segs,
                pickup_beats=new_dbs[0] if new_dbs else 0,
                tempo_bpm_median=grid.tempo_bpm_median,
                beat_confidences=new_confs,
                locks=list(grid.locks),
                debug=dict(grid.debug),
            )
            onset_beats = np.maximum(0.0, onset_beats + float(lead_shift))
            beat_modes = {int(k) + lead_shift: v for k, v in beat_modes.items()}
        else:
            onset_beats = np.maximum(0.0, onset_beats)
    else:
        onset_beats = np.maximum(0.0, onset_beats)
    staff_ids = decode_staves_viterbi(ordered, onset_beats, stitched_staff)

    # Estimate global key signature once (used both for Pass-2 pitch-spelling context & ScoreResult)
    kf, km = estimate_key_signature(ordered)

    # Deterministic whole-piece Pass-2 extra features (zero window-boundary truncation!)
    use_v3_dur = bool(getattr(model2.pass2.config, "use_v3_dur_features", False))
    extra_full = build_pass2_extra_features(
        ordered,
        eff_grid,
        onset_beats,
        staff_ids,
        key_fifths=kf,
        key_mode=km,
        window_size=None,
        use_v3_dur_features=use_v3_dur,
        pedals=pedals,
    )

    # ---- PASS 2: duration_logits, duration_log_q, voice_logits, spelling_logits (+ optional ottava_logits) ----
    full_vptr = bool(getattr(model2.pass2.config, "full_window_voice_pointer", False))
    v_lb_dim = (M2_WINDOW_NOTES - 1) if full_vptr else int(getattr(model2.pass2.config, "voice_lookback", M2_VOICE_LOOKBACK))
    v_spec_off = M2_WINDOW_NOTES if full_vptr else v_lb_dim

    acc_dur = np.zeros((n_total, NUM_DURATION_CLASSES), dtype=np.float64)
    acc_dur_log = np.zeros((n_total,), dtype=np.float64)
    acc_spell = np.zeros((n_total, NUM_SPELLING_STEPS), dtype=np.float64)
    acc_ottava = np.zeros((n_total, NUM_OTTAVA_CLASSES), dtype=np.float64)
    has_ottava_out = False
    acc_v_spec = np.zeros((n_total, 2), dtype=np.float64)
    acc_v_lb = np.zeros((n_total, v_lb_dim), dtype=np.float64)
    w_v_lb = np.zeros((n_total, v_lb_dim), dtype=np.float64)
    w_node2 = np.zeros((n_total,), dtype=np.float64)
    if full_vptr:
        full_li_512, full_lj_512 = np.tril_indices(M2_WINDOW_NOTES, k=-1)
        full_didx_512 = full_li_512 - full_lj_512 - 1
        valid_lag_mask = None
    else:
        valid_lag_mask = (
            np.arange(M2_WINDOW_NOTES, dtype=np.int32)[:, None]
            >= np.arange(1, v_lb_dim + 1, dtype=np.int32)[None, :]
        )

    for b0 in range(0, len(starts), batch_size):
        b1 = min(len(starts), b0 + batch_size)
        real_n = b1 - b0
        x2s: List[np.ndarray] = []
        ms = list(m_windows[b0:b1])
        for loc_i, s in enumerate(starts[b0:b1]):
            cnt = min(M2_WINDOW_NOTES, n_total - s)
            ex_pad = np.zeros((M2_WINDOW_NOTES, extra_full.shape[1]), dtype=np.float32)
            ex_pad[:cnt] = extra_full[s : s + cnt]
            if use_v3_dur and ex_pad.shape[1] >= 33 and cnt > 0:
                ex_pad[:cnt, 31] = np.clip(extra_full[s : s + cnt, 31] - extra_full[s, 31], 0.0, 8.0)
            base_w = h1_windows[b0 + loc_i] if shared_enc else x1_windows[b0 + loc_i]
            x2s.append(np.concatenate([base_w, ex_pad], axis=-1))
        while len(x2s) < batch_size:
            x2s.append(x2s[-1])
            ms.append(ms[-1])

        out2 = predict_batch_pass2(model2.pass2, jnp.asarray(np.stack(x2s)), jnp.asarray(np.stack(ms)))
        du_np = np.asarray(out2["duration_logits"][:real_n], dtype=np.float32)
        dl_np = np.asarray(out2["duration_log_q"][:real_n], dtype=np.float32)
        sp_np = np.asarray(out2["spelling_logits"][:real_n], dtype=np.float32)
        vo_raw = np.asarray(out2["voice_logits"][:real_n], dtype=np.float64)
        # Anchor logits to `new_voice` so overlapping windows share an identical additive log-odds scale
        vo_rel = vo_raw - vo_raw[..., v_spec_off : v_spec_off + 1]
        if "ottava_logits" in out2:
            has_ottava_out = True
            ott_raw = np.asarray(out2["ottava_logits"][:real_n], dtype=np.float64)
            ott_m = ott_raw - np.max(ott_raw, axis=-1, keepdims=True)
            ott_e = np.exp(ott_m)
            ott_p_np = ott_e / np.maximum(1e-12, np.sum(ott_e, axis=-1, keepdims=True))
        else:
            ott_p_np = None

        for idx_c, s in enumerate(starts[b0:b1]):
            cnt = min(M2_WINDOW_NOTES, n_total - s)
            ww = tri_w[:cnt]
            if s == 0:
                ww = np.maximum(ww, 0.5)
            if s + cnt >= n_total:
                ww = np.maximum(ww, 0.5)
            acc_dur[s : s + cnt] += du_np[idx_c, :cnt] * ww[:, None]
            acc_dur_log[s : s + cnt] += dl_np[idx_c, :cnt] * ww
            acc_spell[s : s + cnt] += sp_np[idx_c, :cnt] * ww[:, None]
            if ott_p_np is not None:
                acc_ottava[s : s + cnt] += ott_p_np[idx_c, :cnt] * ww[:, None]
            acc_v_spec[s : s + cnt] += vo_rel[idx_c, :cnt, v_spec_off : v_spec_off + 2] * ww[:, None]
            w_node2[s : s + cnt] += ww

            if full_vptr:
                if cnt > 1:
                    if cnt == M2_WINDOW_NOTES:
                        li, lj, d_idx = full_li_512, full_lj_512, full_didx_512
                    else:
                        li, lj = np.tril_indices(cnt, k=-1)
                        d_idx = li - lj - 1
                    w_edge = np.where(staff_ids[s + li] == staff_ids[s + lj], np.minimum(ww[li], ww[lj]), 0.0)
                    acc_v_lb[s + li, d_idx] += vo_rel[idx_c, li, lj] * w_edge
                    w_v_lb[s + li, d_idx] += w_edge
            else:
                assert valid_lag_mask is not None
                w_lag = np.where(valid_lag_mask[:cnt], ww[:, None], 0.0)
                for r in range(1, v_lb_dim + 1):
                    if r < cnt:
                        w_lag[r:, r - 1] = np.where(
                            staff_ids[s + r : s + cnt] == staff_ids[s : s + cnt - r],
                            w_lag[r:, r - 1],
                            0.0,
                        )
                acc_v_lb[s : s + cnt] += vo_rel[idx_c, :cnt, :v_lb_dim] * w_lag
                w_v_lb[s : s + cnt] += w_lag

    x1_windows.clear()
    h1_windows.clear()
    m_windows.clear()
    del extra_full

    w_node2 = np.maximum(w_node2, 1e-6)
    stitched_dur = acc_dur / w_node2[:, None]
    stitched_dur_log = acc_dur_log / w_node2
    stitched_spell = acc_spell / w_node2[:, None]
    stitched_ott_probs: Optional[np.ndarray] = None
    if has_ottava_out:
        stitched_ott_raw = acc_ottava / w_node2[:, None]
        stitched_ott_probs = stitched_ott_raw / np.maximum(1e-12, np.sum(stitched_ott_raw, axis=-1, keepdims=True))
    del acc_dur, acc_dur_log, acc_spell, acc_ottava
    stitched_v_lb, stitched_v_spec = _finalize_stitched_voice_log_probs(
        acc_v_lb, w_v_lb, acc_v_spec, w_node2
    )
    del acc_v_lb, w_v_lb, acc_v_spec, w_node2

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

    qnotes: List[QuantizedNote] = []
    for i, nt in enumerate(ordered):
        q_on_b = float(onset_beats[i])
        meas, b_in_m, q_seg = eff_grid.beat_to_bar_and_beat(q_on_b)
        q_on_q = eff_grid.beat_to_quarter(q_on_b)
        b_mode = beat_modes.get(int(math.floor(q_on_b)), "binary")
        subdiv = 3 if b_mode == "ternary" else 4
        under_ped = any(p.onset_sec - 0.07 <= nt.offset_sec <= p.offset_sec + 0.07 for p in pedals)

        qnotes.append(
            QuantizedNote(
                note_id=eff_note_ids[i],
                pitch=nt.pitch,
                onset_sec=nt.onset_sec,
                offset_sec=nt.offset_sec,
                velocity=nt.velocity,
                onset_beat=q_on_b,
                duration_beat=1.0,
                onset_quarter=float(q_on_q),
                duration_quarter=1.0,
                measure=int(meas),
                beat_in_measure=float(b_in_m),
                subdivision=subdiv,
                staff=int(staff_ids[i]) + 1,  # 1 = treble (RH), 2 = bass (LH)
                voice=1,
                under_pedal=under_ped,
                is_grace=bool(is_grace_p1[i]),
            )
        )

    _dur_quarters, is_grace_final, _dur_classes = decode_durations_and_voices_coupled(
        ordered,
        eff_grid,
        onset_beats,
        staff_ids,
        stitched_dur,
        stitched_dur_log,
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
        use_v3_dur_features=bool(config.use_v3_dur_features),
        use_voice_rel_bias=bool(config.use_voice_rel_bias),
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_model2_checkpoint(path: Path) -> Tuple[TwoPassNoteRefinerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in Model2Config.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = Model2Config(**raw_cfg)
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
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
    oof_p1_oracle: Optional[Tuple[np.ndarray, np.ndarray]] = None
    oof_p1_pred: Optional[Tuple[np.ndarray, np.ndarray]] = None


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


def save_oof_prod_grid_cache(
    cache_path: Path,
    grid_map: Mapping[Tuple[str, str], BeatGridV2],
    *,
    manifest_path: Path,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save manifest-bound OOF production BeatGridV2 cache atomically."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fp = compute_protected_works_fingerprint(Path(manifest_path))
    payload = {
        "schema_version": 1,
        "protected_manifest_sha256": fp,
        "extra": dict(extra_meta) if extra_meta is not None else {},
        "grids": dict(grid_map),
    }
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(cache_path)
    return cache_path


def load_oof_prod_grid_cache(
    cache_path: Path,
    *,
    manifest_path: Path,
) -> Dict[Tuple[str, str], BeatGridV2]:
    """Load and anti-leakage verify an OOF production BeatGridV2 cache (`1A` contract or fallback)."""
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

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    protected_pids = {
        str(r.get("piece_id", ""))
        for r in manifest.get("rows", [])
        if str(r.get("split", "")) in ("heldout_eval", "excluded_overlap")
    }

    # Accept 1A `build_oof_production_grid_cache` provenance schema directly
    if isinstance(payload.get("provenance"), Mapping) and isinstance(payload.get("items"), (list, tuple)):
        from .beat_metre_nnx import validate_oof_production_grid_cache

        validate_oof_production_grid_cache(dict(payload), manifest_path=Path(manifest_path))
        out: Dict[Tuple[str, str], BeatGridV2] = {}
        for it in payload.get("items", ()):
            if not isinstance(it, Mapping):
                continue
            pid = str(it.get("piece_id", ""))
            skind = str(it.get("source_kind", "asap_clean")).strip() or "asap_clean"
            if pid in protected_pids:
                raise ValueError(f"OOF grid cache contains protected piece_id {pid!r}; refusing leaky cache!")
            bg = _beatgrid_from_cache_entry(it.get("pred_grid"))
            if bg is not None and len(bg.beats_sec) >= 4:
                out[(pid, skind)] = bg
        return out

    exp_fp = compute_protected_works_fingerprint(Path(manifest_path))
    act_fp = str(payload.get("protected_manifest_sha256", ""))
    if act_fp != exp_fp:
        raise ValueError(
            f"OOF grid cache anti-leakage fingerprint mismatch ({act_fp[:12]} != {exp_fp[:12]}) "
            f"against split manifest {manifest_path}"
        )

    raw_grids = payload.get("grids", {})
    out: Dict[Tuple[str, str], BeatGridV2] = {}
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
    return out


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
) -> Dict[Tuple[str, str], BeatGridV2]:
    """Run Model 1 + Rust reconciler in an isolated `spawn` child process so parent remains CUDA-free before `fork`."""
    from concurrent.futures import ThreadPoolExecutor
    from .features import encode_piece_frames
    from .reconciler import ReconcilerConfig, reconcile_beats_semi_markov
    from .train_model1 import load_model1_checkpoint, predict_piece_model1
    from .vocab import M1_INPUT_DIM, M1_INPUT_DIM_V7

    m1_model, m1_extra = load_model1_checkpoint(Path(model1_ckpt_str))
    use_cluster_per = bool(getattr(m1_model.config, "input_dim", M1_INPUT_DIM) >= M1_INPUT_DIM_V7)
    cal = m1_extra.get("calibration", {})
    ev_t = float(cal.get("event_temp", 1.0))
    ev_b = np.asarray(cal["event_bias"], dtype=np.float32) if cal.get("event_bias") else None
    rc_dict = cal.get("reconciler_config")
    m1_rc = ReconcilerConfig(**rc_dict) if isinstance(rc_dict, dict) else ReconcilerConfig()

    ems = []
    for pid, skind, sem, nts, pds in payload_items:
        xf = encode_piece_frames(
            nts, pds, offset_semantics=sem, include_cluster_periodicity=use_cluster_per
        )
        if xf.shape[1] < int(m1_model.config.input_dim):
            raise ValueError(
                f"Model 1 input_dim mismatch in Model 2 precompute: encoded {xf.shape[1]} < "
                f"checkpoint {m1_model.config.input_dim} (piece={pid})"
            )
        em = predict_piece_model1(m1_model, xf, batch_size=4, event_temp=ev_t, event_bias=ev_b)
        ems.append((pid, skind, em))

    def _dec(row):
        pid, skind, em = row
        try:
            pg = reconcile_beats_semi_markov(em, config=m1_rc, use_rust=True)
            if len(pg.beats_sec) >= 4:
                return (pid, skind), pg
        except Exception:
            pass
        return None

    out: Dict[Tuple[str, str], BeatGridV2] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_dec, ems):
            if res is not None:
                out[res[0]] = res[1]
    return out


def _precompute_pass1_oof_worker(
    model2_ckpt_str: str,
    payload_items: List[Tuple[str, str, float, str, List[NoteEvent], List[PedalInterval], BeatGridV2]],
    batch_size: int = 16,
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
    for pid, skind, sem, gtag, nts, pds, grid in payload_items:
        n_total = len(nts)
        if n_total == 0:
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
        except Exception:
            pass

    def _dec(row):
        key, nts, grid, b_pos, s_on, s_st = row
        try:
            ob, _, _, _ = decode_onsets_structured(nts, b_pos, s_on, grid)
            st = decode_staves_viterbi(nts, ob, s_st)
            return key, (ob.astype(np.float32), st.astype(np.int8))
        except Exception:
            return None

    out: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_dec, stitched_jobs):
            if res is not None:
                out[res[0]] = res[1]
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


def _load_pdmx_scores_with_ottava(
    pdmx_clean_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    max_scores: Optional[int] = None,
    ottava_sidecar: Optional[Any] = None,
    reserved_eq_keys: Optional[Set[str]] = None,
) -> List[Tuple[List[Any], List[ScoreNote], bool]]:
    """Load PDMX clean scores with optional manifest-validated ottava label attachment & dev exclusion."""
    if ottava_sidecar is None and not reserved_eq_keys:
        return load_pdmx_scores(pdmx_clean_dir, manifest_path=manifest_path, max_scores=max_scores)

    from .ottava_labels import attach_ottava_to_pdmx_notes, work_equiv_key
    from .pdmx_filter import resolve_pdmx_shards
    from .splits import canonical_work_id
    from .synth import ScoreBar
    import gzip

    pdmx_clean_dir = Path(pdmx_clean_dir)
    if not pdmx_clean_dir.is_dir():
        return []
    shard_paths = resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path)
    scores: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if reserved_eq_keys:
                    wid = str(
                        rec.get("canonical_work_id")
                        or canonical_work_id(str(rec.get("composer", "")), str(rec.get("title", "")))
                    )
                    if work_equiv_key(wid) in reserved_eq_keys:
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
                    for n in rec["notes"]
                ]
                if ottava_sidecar is not None and not any(n.ottava_mask for n in notes):
                    sid = str(rec.get("score_id", ""))
                    entry = ottava_sidecar.lookup(key=f"pdmx::{sid}", rel_path=sid)
                    if entry is not None:
                        notes = attach_ottava_to_pdmx_notes(notes, entry)
                ts_set = {(b.ts_num, b.ts_den) for b in bars}
                is_rare = (len(ts_set) > 1) or any(t not in ((4, 4), (3, 4), (2, 4)) for t in ts_set)
                scores.append((bars, notes, is_rare))
                if max_scores is not None and len(scores) >= max_scores:
                    return scores
    return scores


def _build_noisy_pass2_inputs(
    sub_n: Sequence[NoteEvent],
    grid: BeatGridV2,
    bp: np.ndarray,
    sub_rp: np.ndarray,
    tw: Dict[str, np.ndarray],
    key_fifths: int,
    key_mode: str,
    rng: np.random.Generator,
    *,
    use_v3_dur_features: bool = False,
    pedals: Optional[Sequence[PedalInterval]] = None,
) -> np.ndarray:
    """Build Pass-2 extra features with teacher forcing + 15% staff flip / onset jitter dropout."""
    n = len(sub_n)
    nmask = tw["note_mask"][:n] > 0.5
    pitches = np.array([nt.pitch for nt in sub_n], dtype=np.int32)

    # Teacher-forced quantized onset beats & staff IDs (falling back to raw bp / pitch<60 on unaligned notes)
    tf_ob = np.where(nmask, np.maximum(0.0, sub_rp[:n]), np.maximum(0.0, np.rint(bp[:n] * 4.0) / 4.0))
    tf_st = np.where(nmask, tw["staff_tgt"][:n], (pitches < 60).astype(np.int32))

    # 15% per-note staff flip + 10% chance of contiguous hand-crossing span flip
    flip_mask = rng.random(n) < 0.15
    noisy_st = np.where(flip_mask, 1 - tf_st, tf_st)
    if n >= 12 and rng.random() < 0.10:
        span_len = int(rng.integers(4, min(13, n)))
        span_s = int(rng.integers(0, n - span_len + 1))
        noisy_st[span_s : span_s + span_len] = 1 - noisy_st[span_s : span_s + span_len]

    # 15% per-note onset jitter so Pass 2 tolerates imperfect Pass-1 quantization
    jit_mask = rng.random(n) < 0.15
    jit_vals = rng.choice(_NOISY_ONSET_JITTERS, size=n)
    noisy_ob = np.where(jit_mask, np.maximum(0.0, tf_ob + jit_vals), tf_ob)

    # Key context (10% dropout to neutral C major so Pass 2 stays robust to Temperley errors)
    if rng.random() < 0.10:
        kf_use, km_use = 0, "major"
    else:
        kf_use, km_use = key_fifths, key_mode

    return build_pass2_extra_features(
        sub_n,
        grid,
        noisy_ob,
        noisy_st,
        key_fifths=kf_use,
        key_mode=km_use,
        window_size=M2_WINDOW_NOTES,
        use_v3_dur_features=use_v3_dur_features,
        pedals=pedals,
    )


def _m2_sample_one_fork(
    src: str,
    local_rng: np.random.Generator,
    *,
    step_oof_mix: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    pdmx_scores = _M2_FORK_CTX["pdmx_scores"]
    train_clean = _M2_FORK_CTX["train_clean"]
    train_v050 = _M2_FORK_CTX.get("train_v050", [])
    train_v040 = _M2_FORK_CTX["train_v040"]
    train_ext_buckets = _M2_FORK_CTX.get("train_ext_buckets", [])
    pass1_oof_mix = float(step_oof_mix if step_oof_mix is not None else _M2_FORK_CTX.get("pass1_oof_mix", 0.0))
    full_window_voice_pointer = bool(_M2_FORK_CTX.get("full_window_voice_pointer", False))
    use_v3_dur_features = bool(_M2_FORK_CTX.get("use_v3_dur_features", False))
    prod_grid_mix = float(_M2_FORK_CTX.get("prod_grid_mix", 0.55))
    oracle_grid_mix = float(_M2_FORK_CTX.get("oracle_grid_mix", 0.25))
    perturb_grid_mix = float(_M2_FORK_CTX.get("perturb_grid_mix", 0.20))
    voice_split_weight = float(_M2_FORK_CTX.get("voice_split_weight", 1.0))
    voice_poly_weight = float(_M2_FORK_CTX.get("voice_poly_weight", 1.0))
    oof_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None

    if src == "pdmx" and pdmx_scores:
        bars, snotes, _ = pdmx_scores[int(local_rng.integers(0, len(pdmx_scores)))]
        perf = synthesize_expressive_performance(bars, snotes, local_rng, target_window_notes=M2_WINDOW_NOTES)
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
            bkt = train_ext_buckets[int(local_rng.integers(0, len(train_ext_buckets)))]
            item = bkt[int(local_rng.integers(0, len(bkt)))]
        elif src == "v050" and train_v050:
            item = train_v050[int(local_rng.integers(0, len(train_v050)))]
        elif src == "v040" and train_v040:
            item = train_v040[int(local_rng.integers(0, len(train_v040)))]
        else:
            item = train_clean[int(local_rng.integers(0, len(train_clean)))]
        oracle_grid = item.oracle_grid
        r_g = float(local_rng.random())
        if item.pred_grid is not None:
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

    s = 0 if len(nts) <= M2_WINDOW_NOTES else int(local_rng.integers(0, len(nts) - M2_WINDOW_NOTES + 1))
    e = min(len(nts), s + M2_WINDOW_NOTES)
    sub_n = nts[s:e]
    sub_r = refs[s:e]
    sub_rp = ref_pulses[s:e]

    # CRITICAL FIX: Time-domain alignment whenever `grid is not oracle_grid` + local cross-scale conversion!
    sub_rp = align_oracle_pulses_to_grid_time_domain(sub_rp, oracle_grid, grid)
    scale_tgt, dur_scale, loc_scales, loc_valid = compute_grid_scale_relation(
        sub_n, pds, oracle_grid, grid, offset_semantics=sem, return_local=True
    )

    # Sustain-extension augmentation on 35% of clean/external MIDI windows
    if src in ("clean", "external") and local_rng.random() < 0.35:
        sub_n = _simulate_sustain_extension_notes(sub_n, pds, local_rng)
        sem = 1.0

    bp, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(sub_n, pds, grid, offset_semantics=sem)
    x1w, mw = encode_note_window_features(sub_n, pds, bp, bib, ibis, g_ids, qpbs, confs, offset_semantics=sem)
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
    )
    if (
        oof_pair is not None
        and len(oof_pair[0]) >= e
        and pass1_oof_mix > 0.0
        and local_rng.random() < pass1_oof_mix
    ):
        oof_ob = oof_pair[0][s:e].astype(np.float64)
        oof_st = oof_pair[1][s:e].astype(np.int32)
        kf_use, km_use = (0, "major") if local_rng.random() < 0.10 else (kf, km)
        extra_w = build_pass2_extra_features(
            sub_n,
            grid,
            oof_ob,
            oof_st,
            key_fifths=kf_use,
            key_mode=km_use,
            window_size=M2_WINDOW_NOTES,
            use_v3_dur_features=use_v3_dur_features,
            pedals=pds,
        )
    else:
        extra_w = _build_noisy_pass2_inputs(
            sub_n,
            grid,
            bp,
            sub_rp,
            tw,
            kf,
            km,
            local_rng,
            use_v3_dur_features=use_v3_dur_features,
            pedals=pds,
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
        sp_acc = float(d.get("spell", 0.0))
        if enable_ottava_head and ott_f1 is not None:
            return 0.75 * dur_comb + 0.15 * v_acc + 0.07 * float(ott_f1) + 0.03 * sp_acc
        return (0.75 * dur_comb + 0.15 * v_acc + 0.03 * sp_acc) / 0.93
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
        if float(dp_aud["spell"]) < float(s0_aud["spell"]) - 0.0050:
            reasons.append(f"aud_spell({dp_aud['spell']:.4f}<{s0_aud['spell']:.4f}-0.0050)")
    if isinstance(dp_cln, Mapping) and isinstance(s0_cln, Mapping):
        if float(dp_cln["dur_strict"]) < float(s0_cln["dur_strict"]) - 0.0050:
            reasons.append(f"cln_dur_strict({dp_cln['dur_strict']:.4f}<{s0_cln['dur_strict']:.4f}-0.0050)")
    return (len(reasons) == 0), reasons


def _attach_frozen_pass1_dev_cache(
    p_state: Any,
    sdev: Optional[Dict[str, Any]],
    *,
    pure_eval_pass1_fn: Callable[[Any, Any, Any], Dict[str, Any]],
    shared_encoder: bool,
    use_v3_dur_features: bool,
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
            sub_n, sub_peds, sub_sem, g_use, g_ora, bp_sub, kf_i, km_i = sdev["win_meta"][b0 + loc_i]
            cnt = len(sub_n)
            ob_pred, is_grace_p1, _oc_w, _bm = decode_onsets_structured(
                sub_n, bp_sub, on_logits_b[loc_i, :cnt], g_use
            )
            st01_w = decode_staves_viterbi(sub_n, ob_pred, st_logits_b[loc_i, :cnt])
            ex_w = build_pass2_extra_features(
                sub_n,
                g_use,
                ob_pred,
                st01_w,
                key_fifths=kf_i,
                key_mode=km_i,
                window_size=M2_WINDOW_NOTES,
                use_v3_dur_features=bool(use_v3_dur_features),
                pedals=sub_peds,
            )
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
    use_v3_dur_features: bool,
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
            "spell": 0.0,
            "voice_ptr_acc": 0.0,
            **empty_ott,
        }

    nw = int(sdev["x1"].shape[0])
    bs = int(batch_size)
    dur_hits, dur_tot, dry_hits, dry_tot, ped_hits, ped_tot = 0, 0, 0, 0, 0, 0
    staff_hits, on_hits, tot = 0, 0, 0
    spell_hits, spell_tot = 0, 0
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
                sub_n, sub_peds, sub_sem, g_use, g_ora, bp_sub, kf_i, km_i = sdev["win_meta"][b0 + loc_i]
                cnt = len(sub_n)
                ob_pred, is_grace_p1, _oc_w, _bm = decode_onsets_structured(
                    sub_n, bp_sub, on_logits_b[loc_i, :cnt], g_use
                )
                st01_w = decode_staves_viterbi(sub_n, ob_pred, st_logits_b[loc_i, :cnt])
                ex_w = build_pass2_extra_features(
                    sub_n,
                    g_use,
                    ob_pred,
                    st01_w,
                    key_fifths=kf_i,
                    key_mode=km_i,
                    window_size=M2_WINDOW_NOTES,
                    use_v3_dur_features=bool(use_v3_dur_features),
                    pedals=sub_peds,
                )
                base_feat = h_logits_b[loc_i] if h_logits_b is not None else sdev["x1"][b0 + loc_i]
                x2_list.append(np.concatenate([base_feat, ex_w], axis=-1))
                p1_decoded.append((sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1))
            while len(x2_list) < bs:
                x2_list.append(x2_list[-1])
            x2b = np.stack(x2_list)

        out2 = pure_eval_pass2_fn(p_state, jnp.asarray(x2b), jnp.asarray(mb))
        du_logits_b = np.asarray(out2["duration_logits"][:real], dtype=np.float32)
        dl_b = np.asarray(out2["duration_log_q"][:real], dtype=np.float32)
        vo_logits_b = np.asarray(out2["voice_logits"][:real], dtype=np.float32)
        pred_sp = np.asarray(jnp.argmax(out2["spelling_logits"][:real], axis=-1))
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
                dl_b[loc_i, :cnt],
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

            svm_c = sdev["spell_vm"][b0 + loc_i, :cnt] & vm_c
            if np.any(svm_c):
                spell_tot += int(np.sum(svm_c))
                spell_hits += int(np.sum((pred_sp[loc_i, :cnt] == sdev["ref_spell"][b0 + loc_i, :cnt]) & svm_c))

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
        "spell": spell_hits / max(1, spell_tot),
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
                (sub_n, item.pedals, item.offset_semantics, grid_use, item.oracle_grid, bp_sub, item.key_fifths, item.key_mode)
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
    init_ckpt: Optional[Path] = None,
    oof_pass1_ckpt: Optional[Path] = None,
    pass1_oof_mix: float = 0.0,
    pass1_oof_warmup_steps: int = 0,
    oof_grid_cache: Optional[Path] = None,
    save_oof_grid_cache_path: Optional[Path] = None,
    prod_grid_mix: float = 0.55,
    oracle_grid_mix: float = 0.25,
    perturb_grid_mix: float = 0.20,
    freeze_pass1: bool = False,
    enable_ottava_head: bool = False,
    use_v3_dur_features: bool = False,
    use_voice_rel_bias: bool = False,
    new_head_lr_mult: float = 1.0,
    ottava_sidecar_path: Optional[Path] = None,
    reserved_dev_8vb_manifest: Optional[Path] = None,
    dotted_dur_weight: float = 1.5,
    dur_exp_log2_weight: float = 0.35,
    ottava_loss_weight: float = 0.25,
    ottava_class_weights: Tuple[float, float, float] = (1.0, 4.0, 6.0),
    ottava_focal_gamma: float = 1.5,
    voice_split_weight: float = 2.0,
    voice_poly_weight: float = 1.5,
    num_steps: int = 10000,
    warmup_steps: int = 500,
    batch_size: int = 64,
    grad_accum: int = 1,
    lr: float = 1.4e-3,
    eval_every: int = 1000,
    d_model: int = 192,
    num_heads: int = 6,
    pass1_layers: int = 3,
    pass2_layers: int = 4,
    ffn_mult: int = 4,
    voice_dim: Optional[int] = None,
    full_window_voice_pointer: bool = False,
    shared_encoder: bool = False,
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

    ottava_sidecar = None
    if ottava_sidecar_path is not None:
        if not Path(ottava_sidecar_path).is_file():
            raise FileNotFoundError(f"Requested ottava sidecar cache does not exist: {ottava_sidecar_path}")
        from .ottava_labels import load_ottava_sidecar_cache

        ottava_sidecar = load_ottava_sidecar_cache(Path(ottava_sidecar_path), manifest_path=manifest_path)

    reserved_eq_keys: Set[str] = set()
    if reserved_dev_8vb_manifest is not None:
        if not Path(reserved_dev_8vb_manifest).is_file():
            raise FileNotFoundError(
                f"Requested reserved 8vb dev manifest does not exist: {reserved_dev_8vb_manifest}"
            )
        rm_payload = json.loads(Path(reserved_dev_8vb_manifest).read_text(encoding="utf-8"))
        exp_fp = compute_protected_works_fingerprint(manifest_path)
        act_fp = str(rm_payload.get("protected_manifest_sha256", ""))
        if act_fp != exp_fp:
            raise ValueError(
                f"Reserved 8vb dev manifest fingerprint mismatch ({act_fp[:12]} != {exp_fp[:12]})"
            )
        for rw in rm_payload.get("reserved_works", []):
            eq_v = str(rw.get("work_equiv_key", ""))
            if eq_v:
                reserved_eq_keys.add(eq_v)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    grad_accum = max(1, int(grad_accum))
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")
    micro_bs = batch_size // grad_accum

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows_by_id = {
        r["piece_id"]: r
        for r in manifest["rows"]
        if r["split"] in ("train", "internal_dev") and r["robust_note_alignment"]
    }
    anns = load_annotations_json(asap_dir)
    entries = [
        e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns)
        if e.piece_id in rows_by_id
    ]
    v040_probe = (
        AudioTranscriber(checkpoint_dir, cache_dir=v040_cache_dir, pedal_extend_threshold=None, decoder="rust")
        if (v040_cache_dir is not None and checkpoint_dir is not None)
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
        if (v050_cache_dir is not None and v050_checkpoint_dir is not None)
        else None
    )

    train_clean, train_v050, train_v040, dev_clean, dev_v050, dev_v040 = [], [], [], [], [], []
    for idx, e in enumerate(entries, start=1):
        row = rows_by_id[e.piece_id]
        sp = row["split"]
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

        if v050_probe is not None:
            cpath5 = v050_probe.cache_path_for(e.piece_id)
            if cpath5 is not None and cpath5.is_file():
                tx5_notes, tx5_peds, _ = load_cached_transcription(cpath5)
                ord_tx5 = sorted(tx5_notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                tx5_refs = _match_tx_notes_to_score_refs(piece, ord_tx5)
                tx5_rp, _ = compute_piece_ref_pulses(ord_tx5, tx5_refs, oracle)
                v5kf, v5km = estimate_key_signature(ord_tx5)
                v5_item = _M2CachedPiece(
                    piece.piece_id, sp, ord_tx5, tx5_peds, tx5_refs, tx5_rp, oracle, None, 0.0, v5kf, v5km, "asap_v050_fr"
                )
                (train_v050 if sp == "train" else dev_v050).append(v5_item)

        if v040_probe is not None:
            cpath = v040_probe.cache_path_for(e.piece_id)
            if cpath is not None and cpath.is_file():
                tx_notes, tx_peds, _ = load_cached_transcription(cpath)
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
    if external_dir is not None and Path(external_dir).is_dir():
        from .external_corpus import iter_external_asap_pieces
        from .ottava_labels import work_equiv_key
        from .splits import canonical_work_id as _canon_wid

        for ep in iter_external_asap_pieces(
            Path(external_dir),
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=external_max_perfs_per_work,
            load_score_alignment=True,
            ottava_sidecar=ottava_sidecar,
        ):
            cwid_e = _canon_wid(ep.composer, ep.title)
            if reserved_eq_keys and work_equiv_key(cwid_e) in reserved_eq_keys:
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
            e_item = _M2CachedPiece(
                ep.piece_id, "train", ord_e, ep.pedals, refs_e, rp_e, oracle_e, None, 0.0, ekf, ekm, f"ext_{ep.corpus_source}"
            )
            train_ext_by_work[cwid_e].append(e_item)
        print(
            f"Loaded {sum(len(v) for v in train_ext_by_work.values())} verified external pieces across "
            f"{len(train_ext_by_work)} works for Model 2 (license={external_license}).",
            flush=True,
        )
    train_ext_buckets = list(train_ext_by_work.values())
    train_ext_flat = [it for bkt in train_ext_buckets for it in bkt]

    # Load manifest-validated OOF production grids or precompute via Model 1 + Rust fallback
    train_m1_items = train_clean + train_v050 + train_v040 + train_ext_flat
    all_m1_items = train_m1_items + dev_audio + dev_clean
    loaded_oof_grids: Dict[Tuple[str, str], BeatGridV2] = {}
    if oof_grid_cache is not None:
        loaded_oof_grids = load_oof_prod_grid_cache(Path(oof_grid_cache), manifest_path=manifest_path)
        for item in all_m1_items:
            pg = loaded_oof_grids.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
        n_hit_train = sum(1 for it in train_m1_items if it.pred_grid is not None)
        n_hit_dev_aud = sum(1 for it in dev_audio if it.pred_grid is not None)
        n_hit_dev_cln = sum(1 for it in dev_clean if it.pred_grid is not None)
        print(
            f"Loaded OOF prod grids from {oof_grid_cache}: "
            f"train={n_hit_train}/{len(train_m1_items)}, "
            f"dev_{dev_audio_tag}={n_hit_dev_aud}/{len(dev_audio)}, "
            f"dev_clean={n_hit_dev_cln}/{len(dev_clean)}.",
            flush=True,
        )
        missing_dev_aud = [(it.piece_id, it.source_kind) for it in dev_audio if it.pred_grid is None]
        missing_dev_cln = [(it.piece_id, it.source_kind) for it in dev_clean if it.pred_grid is None]
        if missing_dev_aud or missing_dev_cln:
            raise RuntimeError(
                f"Fail-closed OOF dev coverage check failed for {oof_grid_cache}: "
                f"missing dev_{dev_audio_tag}={len(missing_dev_aud)} {missing_dev_aud[:3]}, "
                f"dev_clean={len(missing_dev_cln)} {missing_dev_cln[:3]}."
            )

    missing_m1_items = [it for it in all_m1_items if it.pred_grid is None]
    if missing_m1_items and model1_ckpt is not None and Path(model1_ckpt).is_file():
        t_p0 = time.perf_counter()
        payload_items = [(it.piece_id, it.source_kind, it.offset_semantics, it.notes, it.pedals) for it in missing_m1_items]
        spawn_ctx = mp.get_context("spawn")
        with spawn_ctx.Pool(processes=1) as sp_pool:
            grid_map = sp_pool.apply(_precompute_m1_grids_worker, (str(model1_ckpt), payload_items))
        n_ok = 0
        for item in missing_m1_items:
            pg = grid_map.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
                loaded_oof_grids[(item.piece_id, item.source_kind)] = pg
                n_ok += 1
        print(
            f"Precomputed {n_ok}/{len(missing_m1_items)} Model 1 + Rust predicted grids in {time.perf_counter()-t_p0:.1f}s.",
            flush=True,
        )
        if save_oof_grid_cache_path is not None and loaded_oof_grids:
            save_oof_prod_grid_cache(
                Path(save_oof_grid_cache_path),
                loaded_oof_grids,
                manifest_path=manifest_path,
                extra_meta={"model1_ckpt": str(model1_ckpt)},
            )
    for tag_s, seq_s in (("clean", train_clean), ("v050", train_v050), ("v040", train_v040), ("external", train_ext_flat)):
        if seq_s:
            cov_s = sum(1 for it in seq_s if it.pred_grid is not None)
            print(f"Realized M2 train pred_grid coverage [{tag_s}]: {cov_s}/{len(seq_s)}", flush=True)

    # Precompute stitched production Pass-1 `(onset_beats, staff_ids)` in isolated `spawn` child BEFORE `fork`
    pass1_oof_mix = float(max(0.0, min(1.0, pass1_oof_mix)))
    eff_oof_ckpt = oof_pass1_ckpt if oof_pass1_ckpt is not None else (init_ckpt if pass1_oof_mix > 0.0 else None)
    if eff_oof_ckpt is not None and pass1_oof_mix > 0.0:
        eff_oof_path = Path(eff_oof_ckpt)
        if not eff_oof_path.is_file():
            raise FileNotFoundError(f"OOF Pass-1 checkpoint not found: {eff_oof_path}")
        t_o0 = time.perf_counter()
        oof_items = train_clean + train_v050 + train_v040 + train_ext_flat
        oof_payload: List[Tuple[str, str, float, str, List[NoteEvent], List[PedalInterval], BeatGridV2]] = []
        for it in oof_items:
            oof_payload.append((it.piece_id, it.source_kind, it.offset_semantics, "oracle", it.notes, it.pedals, it.oracle_grid))
            if it.pred_grid is not None:
                oof_payload.append((it.piece_id, it.source_kind, it.offset_semantics, "pred", it.notes, it.pedals, it.pred_grid))
        spawn_ctx = mp.get_context("spawn")
        with spawn_ctx.Pool(processes=1) as sp_pool:
            oof_map = sp_pool.apply(_precompute_pass1_oof_worker, (str(eff_oof_path), oof_payload))
        n_oof_ora, n_oof_pred = 0, 0
        for it in oof_items:
            po = oof_map.get((it.piece_id, it.source_kind, "oracle"))
            if po is not None:
                it.oof_p1_oracle = po
                n_oof_ora += 1
            pp = oof_map.get((it.piece_id, it.source_kind, "pred"))
            if pp is not None:
                it.oof_p1_pred = pp
                n_oof_pred += 1
        print(
            f"Precomputed OOF structured Pass-1 outputs (oracle={n_oof_ora}, pred={n_oof_pred}, mix={pass1_oof_mix:.2f}) "
            f"from {eff_oof_path.name} in {time.perf_counter()-t_o0:.1f}s.",
            flush=True,
        )

    pdmx_scores = (
        _load_pdmx_scores_with_ottava(
            pdmx_clean_dir,
            manifest_path=manifest_path,
            max_scores=15000,
            ottava_sidecar=ottava_sidecar,
            reserved_eq_keys=reserved_eq_keys,
        )
        if pdmx_clean_dir
        else []
    )
    print(f"Loaded {len(pdmx_scores)} PDMX scores for Model 2 online expressive synthesis.", flush=True)

    # Resolve init_ckpt config BEFORE static dev prebuild & forking CPU workers so target shapes match `full_window_voice_pointer`
    init_payload = None
    saved_vptr = False
    saved_vdim = 32
    saved_p2_in = M2_PASS2_DIM
    if init_ckpt is not None:
        init_path = Path(init_ckpt)
        if not init_path.is_file():
            raise FileNotFoundError(f"Initial Model 2 checkpoint not found: {init_path}")
        with init_path.open("rb") as f:
            init_payload = pickle.load(f)
        saved_cfg = init_payload.get("config", {})
        if isinstance(saved_cfg, dict):
            d_model = int(saved_cfg.get("d_model", d_model))
            num_heads = int(saved_cfg.get("num_heads", num_heads))
            pass1_layers = int(saved_cfg.get("pass1_layers", pass1_layers))
            pass2_layers = int(saved_cfg.get("pass2_layers", pass2_layers))
            ffn_mult = int(saved_cfg.get("ffn_mult", ffn_mult))
            shared_encoder = bool(saved_cfg.get("shared_encoder", shared_encoder))
            saved_vdim = int(saved_cfg.get("voice_dim", 32))
            saved_vptr = bool(saved_cfg.get("full_window_voice_pointer", False))
            saved_p2_in = int(saved_cfg.get("pass2_input_dim", M2_PASS2_DIM))
            if not full_window_voice_pointer and saved_vptr:
                full_window_voice_pointer = True
            enable_ottava_head = bool(enable_ottava_head or saved_cfg.get("enable_ottava_head", False))
            use_v3_dur_features = bool(use_v3_dur_features or saved_cfg.get("use_v3_dur_features", False))
            use_voice_rel_bias = bool(use_voice_rel_bias or saved_cfg.get("use_voice_rel_bias", False))

    eff_voice_dim = saved_vdim if (init_payload is not None and voice_dim is None) else (32 if voice_dim is None else int(voice_dim))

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

    # Fork CPU workers BEFORE any JAX GPU initialization
    _M2_FORK_CTX["pdmx_scores"] = pdmx_scores
    _M2_FORK_CTX["train_clean"] = train_clean
    _M2_FORK_CTX["train_v050"] = train_v050
    _M2_FORK_CTX["train_v040"] = train_v040
    _M2_FORK_CTX["train_ext_buckets"] = train_ext_buckets
    _M2_FORK_CTX["pass1_oof_mix"] = pass1_oof_mix
    _M2_FORK_CTX["full_window_voice_pointer"] = bool(full_window_voice_pointer)
    _M2_FORK_CTX["use_v3_dur_features"] = bool(use_v3_dur_features)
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
        use_v3_dur_features=bool(use_v3_dur_features),
        use_voice_rel_bias=bool(use_voice_rel_bias),
    )
    eval_cfg = Model2Config(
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
        use_v3_dur_features=bool(use_v3_dur_features),
        use_voice_rel_bias=bool(use_voice_rel_bias),
    )
    model = TwoPassNoteRefinerNNX(train_cfg, rngs=nnx.Rngs(seed))
    if init_payload is not None:
        gd_init, p_init, rest_init = nnx.split(model, nnx.Param, ...)
        need_v3_exp = bool(
            (enable_ottava_head and not bool(saved_cfg.get("enable_ottava_head", False)))
            or (use_v3_dur_features and int(train_cfg.effective_pass2_input_dim) > saved_p2_in)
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
        f"v3=[ott={enable_ottava_head},dur={use_v3_dur_features},vrel={use_voice_rel_bias}], "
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
                use_v3_dur_features=bool(use_v3_dur_features),
            )
        print("Cached deterministic frozen Pass-1 outputs for static dev cohorts.", flush=True)

    def eval_static_dev(p_state, sdev) -> Dict[str, Any]:
        return _eval_static_dev_with_fns(
            p_state,
            sdev,
            pure_eval_pass1_fn=pure_eval_pass1,
            pure_eval_pass2_fn=pure_eval_pass2,
            shared_encoder=shared_encoder,
            use_v3_dur_features=bool(use_v3_dur_features),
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

    best_eligible_score = -1.0
    best_eligible_rec: Optional[Dict[str, Any]] = None
    best_fallback_score = -1.0
    best_fallback_rec: Optional[Dict[str, Any]] = None
    best_fallback_np: Any = None
    top3_snapshots: List[Tuple[float, int, Path]] = []
    for _stale_snap in output_dir.glob("model2_step_*.pkl"):
        _stale_snap.unlink(missing_ok=True)
    best_path = output_dir / "model2_best.pkl"
    last_path = output_dir / "model2_last.pkl"
    history_path = output_dir / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    val_metrics_path = output_dir / "val_metrics.json"
    saved_this_run = False
    step0_rec: Optional[Dict[str, Any]] = None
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
            f"v={d['voice_ptr_acc']:.3f} sub={d['subbeat']:.3f} st={d['staff']:.3f} sp={d['spell']:.3f}{o_str}"
        )

    def _evaluate_and_record(step_idx: int) -> None:
        nonlocal best_eligible_score, best_eligible_rec, best_fallback_score, best_fallback_rec
        nonlocal best_fallback_np, saved_this_run, step0_rec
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
            else _check_step0_guardrails(step0_rec, dp_aud, dp_cln, enabled=guardrail_active)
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
        }
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec) + "\n")
            hf.flush()

        extra_ckpt = dict(rec)
        if step0_rec is not None:
            extra_ckpt["step0_baseline"] = {
                "score": step0_rec["score"],
                "dev_v040_pred": step0_rec["dev_v040_pred"],
                "dev_clean_pred": step0_rec["dev_clean_pred"],
            }

        ema_m = nnx.merge(eval_gd, full_ema, eval_rest)
        save_model2_checkpoint(last_path, ema_m, eval_cfg, extra_ckpt)

        if step_idx == 0:
            step0_rec = rec
            return

        if sc > best_fallback_score:
            best_fallback_score = sc
            best_fallback_rec = extra_ckpt
            best_fallback_np = jax.tree.map(np.asarray, full_ema)

        if g_pass:
            if len(top3_snapshots) < 3 or sc > min(x[0] for x in top3_snapshots):
                snap_path = output_dir / f"model2_step_{step_idx:05d}.pkl"
                save_model2_checkpoint(snap_path, ema_m, eval_cfg, extra_ckpt)
                top3_snapshots.append((float(sc), int(step_idx), snap_path))
                top3_snapshots.sort(key=lambda x: (-x[0], -x[1]))
                while len(top3_snapshots) > 3:
                    _, _, drop_p = top3_snapshots.pop()
                    if drop_p.exists():
                        drop_p.unlink()
            if sc > best_eligible_score:
                best_eligible_score = sc
                best_eligible_rec = extra_ckpt
                save_model2_checkpoint(best_path, ema_m, eval_cfg, extra_ckpt)
                saved_this_run = True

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
                    f"sc={mp_m['scale']:.4f} dur={mp_m['dur']:.4f} dexp={mp_m['dur_exp']:.4f} "
                    f"v={mp_m['voice']:.4f} sp={mp_m['spell']:.4f} ott={mp_m['ottava']:.4f} | "
                    f"lr={cur_lr:.2e} oof={cur_oof:.2f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                _evaluate_and_record(step)
    finally:
        proc_pool.terminate()
        proc_pool.join()

    winning_rec = best_eligible_rec
    if (not saved_this_run) and best_fallback_np is not None and best_fallback_rec is not None:
        fallback_extra = dict(best_fallback_rec)
        fallback_extra["guardrail_pass"] = False
        fallback_state = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), best_fallback_np)
        fallback_m = nnx.merge(eval_gd, fallback_state, eval_rest)
        save_model2_checkpoint(best_path, fallback_m, eval_cfg, fallback_extra)
        winning_rec = fallback_extra
        saved_this_run = True
        print(
            f"WARNING: No training step passed step-0 guardrails; saved best fallback step={fallback_extra['step']} to {best_path}.",
            flush=True,
        )

    if winning_rec is not None:
        _atomic_write_text(val_metrics_path, json.dumps(winning_rec, indent=2))

    if not saved_this_run or not best_path.is_file():
        raise RuntimeError(f"Model 2 training did not produce a checkpoint in this run at {best_path}")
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
    p.add_argument("--init-ckpt", type=Path, default=None, help="Optional Model 2 checkpoint to initialize weights from.")
    p.add_argument(
        "--oof-pass1-ckpt",
        type=Path,
        default=None,
        help="Optional Model 2 checkpoint for precomputing stitched production Pass-1 (onset, staff) inputs.",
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
    p.add_argument("--enable-ottava-head", action="store_true", help="Enable v3 Pass-2 3-class ottava head.")
    p.add_argument("--use-v3-dur-features", action="store_true", help="Enable v3 Pass-2 rhythmic/pedal features.")
    p.add_argument("--use-voice-rel-bias", action="store_true", help="Enable v3 cross-staff mask & relational bias.")
    p.add_argument("--new-head-lr-mult", type=float, default=1.0, help="LR multiplier for new v3 heads/biases.")
    p.add_argument("--oof-grid-cache", type=Path, default=None, help="Manifest-bound OOF production BeatGridV2 cache.")
    p.add_argument("--save-oof-grid-cache", type=Path, default=None, help="Optional path to save computed OOF grids.")
    p.add_argument("--prod-grid-mix", type=float, default=0.55)
    p.add_argument("--oracle-grid-mix", type=float, default=0.25)
    p.add_argument("--perturb-grid-mix", type=float, default=0.20)
    p.add_argument("--pass1-oof-warmup-steps", type=int, default=0)
    p.add_argument("--ottava-sidecar", type=Path, default=None)
    p.add_argument("--reserved-dev-8vb-manifest", type=Path, default=None)
    p.add_argument("--dotted-dur-weight", type=float, default=1.5)
    p.add_argument("--dur-exp-log2-weight", type=float, default=0.35)
    p.add_argument("--ottava-loss-weight", type=float, default=0.25)
    p.add_argument("--ottava-focal-gamma", type=float, default=1.5)
    p.add_argument("--voice-split-weight", type=float, default=2.0)
    p.add_argument("--voice-poly-weight", type=float, default=1.5)
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/model2_run"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--pass1-layers", type=int, default=3)
    p.add_argument("--pass2-layers", type=int, default=4)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument(
        "--voice-dim",
        type=int,
        default=None,
        help="Voice pointer projection dim (inherits from --init-ckpt if unset, else defaults to 32).",
    )
    p.add_argument(
        "--full-window-voice-pointer",
        action="store_true",
        help="Use full-window causal [B, 512, 514] bilinear voice pointer head with learned distance-bucket bias.",
    )
    p.add_argument(
        "--shared-encoder",
        action="store_true",
        help="Share Pass-1 hidden states into Pass-2 refinement (`[hidden, extra_20]` instead of re-encoding x1).",
    )
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--num-workers", type=int, default=12)
    args = p.parse_args()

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
        init_ckpt=args.init_ckpt,
        oof_pass1_ckpt=args.oof_pass1_ckpt,
        pass1_oof_mix=args.pass1_oof_mix,
        pass1_oof_warmup_steps=args.pass1_oof_warmup_steps,
        oof_grid_cache=args.oof_grid_cache,
        save_oof_grid_cache_path=args.save_oof_grid_cache,
        prod_grid_mix=args.prod_grid_mix,
        oracle_grid_mix=args.oracle_grid_mix,
        perturb_grid_mix=args.perturb_grid_mix,
        freeze_pass1=args.freeze_pass1,
        enable_ottava_head=args.enable_ottava_head,
        use_v3_dur_features=args.use_v3_dur_features,
        use_voice_rel_bias=args.use_voice_rel_bias,
        new_head_lr_mult=args.new_head_lr_mult,
        ottava_sidecar_path=args.ottava_sidecar,
        reserved_dev_8vb_manifest=args.reserved_dev_8vb_manifest,
        dotted_dur_weight=args.dotted_dur_weight,
        dur_exp_log2_weight=args.dur_exp_log2_weight,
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
        dropout_rate=args.dropout,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()

"""Flax NNX Model 2 (Two-Pass Note Refiner) training, time-domain alignment, checkpointing, and inference."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
    key_signature_pc_to_step_id,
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
    decode_pitch_spelling_neural,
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
from .synth import synthesize_expressive_performance
from .train_model1 import load_pdmx_scores
from .vocab import (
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
    NUM_SPELLING_STEPS,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
    ONSET_OFFSET_ARR,
    ONSET_OFFSET_BEATS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    STEP_TO_ID,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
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
) -> Tuple[int, float]:
    """Compute `(scale_tgt, dur_scale_factor)` comparing `target_grid` to `oracle_grid` on `notes_win`.

    - `scale_tgt` in `{0, 1, 2}` corresponds to `(0.5x, 1.0x, 2.0x)` written-scale correction factor
      `oracle_quarters_per_sec / grid_quarters_per_sec` (Pass-1 `scale_logits` target).
    - `dur_scale_factor` in `{0.25, 0.5, 1.0, 2.0, 4.0}` is the snapped power-of-2 ratio
      `grid_quarters_per_sec / oracle_quarters_per_sec` used to express true musical durations in
      `target_grid`'s quarter-note scale (equals `1.0` whenever `qpb` and beat rate match!).
    """
    if target_grid is oracle_grid or not notes_win or not oracle_grid.beats_sec or not target_grid.beats_sec:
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
    return scale_tgt, dur_scale_factor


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
) -> Dict[str, np.ndarray]:
    """Build Two-Pass Model 2 training targets for one `[window_size]` note window."""
    n = min(len(notes_win), window_size)
    onset_cls = np.zeros((window_size,), dtype=np.int32)
    dur_cls = np.full((window_size,), 10, dtype=np.int32)  # quarter note default
    dur_log_q = np.zeros((window_size,), dtype=np.float32)
    staff_tgt = np.zeros((window_size,), dtype=np.int32)  # 0=RH(treble), 1=LH(bass)
    note_mask = np.zeros((window_size,), dtype=np.float32)

    n_voice_logits = (window_size + 2) if full_window_voice_pointer else (int(voice_lookback) + 2)
    nv_idx = window_size if full_window_voice_pointer else int(voice_lookback)
    cm_idx = nv_idx + 1
    voice_pos = np.zeros((window_size, n_voice_logits), dtype=np.float32)
    voice_mask = np.zeros((window_size,), dtype=np.float32)

    spelling_tgt = np.zeros((window_size,), dtype=np.int32)
    spelling_mask = np.zeros((window_size,), dtype=np.float32)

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
        scaled_dur_q = ref_dur_q * float(dur_scale_factor)

        on_c = np.argmin(np.abs(delta_b[:, None] - ONSET_OFFSET_ARR[None, :]), axis=1).astype(np.int32)
        on_c = np.where(np.abs(delta_b) > 1.15, ONSET_CLASS_FALLBACK, on_c)
        on_c = np.where(is_grace, ONSET_CLASS_GRACE, on_c)

        log_q = np.log2(np.maximum(0.04, scaled_dur_q))
        du_c = np.argmin(np.abs(log_q[:, None] - DURATION_LOG2_ARR[None, :]), axis=1).astype(np.int32)
        du_c = np.where(is_grace, NUM_DURATION_CLASSES - 1, du_c)

        note_mask[v_arr] = 1.0
        onset_cls[v_arr] = on_c
        dur_cls[v_arr] = du_c
        dur_log_q[v_arr] = np.log2(np.maximum(0.0625, scaled_dur_q)).astype(np.float32)
        staff_tgt[v_arr] = ref_staff

        # Real score pitch spelling supervision (masked where unavailable or inconsistent with MIDI pitch)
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

    # O(N) hash-table multi-positive voice affinity tracking per (staff, voice)
    voice_state: Dict[Tuple[int, int], Tuple[float, List[int], float, List[int]]] = {}
    max_lb = int(voice_lookback)
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        key = (ref.staff, ref.voice)
        cur_q = ref.onset_quarter
        st = voice_state.get(key)
        if st is None:
            voice_pos[i, nv_idx] = 1.0  # new_voice
            voice_mask[i] = 1.0
            voice_state[key] = (cur_q, [i], -1e9, [])
            continue

        last_q, last_idxs, prev_q, prev_idxs = st
        if abs(cur_q - last_q) <= 1e-3:
            found_cm = False
            found_sv = False
            for j in last_idxs:
                r = i - j
                if full_window_voice_pointer:
                    if 0 <= j < i:
                        voice_pos[i, j] = 1.0
                        found_cm = True
                elif 1 <= r <= max_lb:
                    voice_pos[i, r - 1] = 1.0
                    found_cm = True
            for j in prev_idxs:
                r = i - j
                if full_window_voice_pointer:
                    if 0 <= j < i:
                        voice_pos[i, j] = 1.0
                        found_sv = True
                elif 1 <= r <= max_lb:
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
                    if 0 <= j < i:
                        voice_pos[i, j] = 1.0
                        found_sv = True
                elif 1 <= r <= max_lb:
                    voice_pos[i, r - 1] = 1.0
                    found_sv = True
            if found_sv:
                voice_mask[i] = 1.0
            voice_state[key] = (cur_q, [i], last_q, last_idxs)

    v_sum = np.sum(voice_pos, axis=-1, keepdims=True)
    voice_pos = np.where(v_sum > 0, voice_pos / np.maximum(1.0, v_sum), 0.0).astype(np.float32)

    return {
        "onset_cls": onset_cls,
        "dur_cls": dur_cls,
        "dur_log_q": dur_log_q,
        "staff_tgt": staff_tgt,
        "scale_tgt": np.asarray(int(scale_tgt), dtype=np.int32),
        "note_mask": note_mask,
        "voice_pos": voice_pos,
        "voice_mask": voice_mask,
        "spelling_tgt": spelling_tgt,
        "spelling_mask": spelling_mask,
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
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute joint Pass-1 + Pass-2 (or Pass-2-only when `freeze_pass1=True`) training loss."""
    cdtype = jnp.bfloat16 if model.config.compute_dtype == "bfloat16" else jnp.float32
    x2 = batch["x2"].astype(cdtype)
    valid_mask = batch["valid_mask"].astype(jnp.float32)

    nmask = batch["note_mask"].astype(jnp.float32) * valid_mask
    n_denom = jnp.maximum(1.0, jnp.sum(nmask))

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

    # Pass 2 losses: duration CE + Huber log_q, multi-positive voice affinity, neural pitch spelling
    loss_dur_ce = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(
            out["duration_logits"].astype(jnp.float32), batch["dur_cls"]
        ) * nmask
    ) / n_denom

    loss_dur_reg = jnp.sum(
        optax.huber_loss(
            out["duration_log_q"].astype(jnp.float32),
            batch["dur_log_q"].astype(jnp.float32),
            delta=0.25,
        ) * nmask
    ) / n_denom
    loss_dur = loss_dur_ce + 0.25 * loss_dur_reg

    v_logits = out["voice_logits"].astype(jnp.float32)
    v_log_probs = jax.nn.log_softmax(v_logits, axis=-1)
    v_ce = -jnp.sum(batch["voice_pos"].astype(jnp.float32) * v_log_probs, axis=-1)
    vmask = batch["voice_mask"].astype(jnp.float32) * nmask
    loss_voice = jnp.sum(v_ce * vmask) / jnp.maximum(1.0, jnp.sum(vmask))

    smask = batch["spelling_mask"].astype(jnp.float32) * nmask
    s_ce = optax.softmax_cross_entropy_with_integer_labels(
        out["spelling_logits"].astype(jnp.float32), batch["spelling_tgt"]
    )
    loss_spelling = jnp.sum(s_ce * smask) / jnp.maximum(1.0, jnp.sum(smask))

    total = (
        (0.0 if freeze_pass1 else (1.0 * loss_onset + 0.5 * loss_staff + 0.25 * loss_scale))
        + 1.0 * loss_dur
        + 0.5 * loss_voice
        + 0.35 * loss_spelling
    )
    return total, {
        "total": total,
        "onset": loss_onset,
        "staff": loss_staff,
        "scale": loss_scale,
        "dur": loss_dur,
        "voice": loss_voice,
        "spell": loss_spelling,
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
) -> Tuple[dict, List[str]]:
    """Strictly merge checkpoint params into a target Model 2 param tree, allowing only explicit voice-head migrations."""
    allowed_keys: set[str] = set()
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
                    skipped_keys.append(kp)
                    out[k] = v
                else:
                    raise ValueError(
                        f"Missing required parameter '{kp}' in init checkpoint "
                        f"(allow_voice_pointer_migration={allow_voice_pointer_migration}, "
                        f"allow_voice_head_resize={allow_voice_head_resize})."
                    )
            return out
        src_arr = jnp.asarray(src_node, dtype=jnp.float32)
        if tuple(src_arr.shape) == tuple(cur_node.shape):
            return src_arr
        if prefix in allowed_keys:
            skipped_keys.append(f"{prefix}({tuple(src_arr.shape)}->{tuple(cur_node.shape)})")
            return cur_node
        raise ValueError(
            f"Incompatible parameter shape at '{prefix}': checkpoint has {tuple(src_arr.shape)}, "
            f"target expects {tuple(cur_node.shape)}."
        )

    return _merge(cur_pure, src_pure), skipped_keys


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
    use_neural_spelling: bool = False,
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
    extra_full = build_pass2_extra_features(
        ordered,
        eff_grid,
        onset_beats,
        staff_ids,
        key_fifths=kf,
        key_mode=km,
        window_size=None,
    )

    # ---- PASS 2: duration_logits, duration_log_q, voice_logits, spelling_logits ----
    full_vptr = bool(getattr(model2.pass2.config, "full_window_voice_pointer", False))
    v_lb_dim = (M2_WINDOW_NOTES - 1) if full_vptr else int(getattr(model2.pass2.config, "voice_lookback", M2_VOICE_LOOKBACK))
    v_spec_off = M2_WINDOW_NOTES if full_vptr else v_lb_dim

    acc_dur = np.zeros((n_total, NUM_DURATION_CLASSES), dtype=np.float64)
    acc_dur_log = np.zeros((n_total,), dtype=np.float64)
    acc_spell = np.zeros((n_total, NUM_SPELLING_STEPS), dtype=np.float64)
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
            acc_v_spec[s : s + cnt] += vo_rel[idx_c, :cnt, v_spec_off : v_spec_off + 2] * ww[:, None]
            w_node2[s : s + cnt] += ww

            if full_vptr:
                if cnt > 1:
                    if cnt == M2_WINDOW_NOTES:
                        li, lj, d_idx = full_li_512, full_lj_512, full_didx_512
                    else:
                        li, lj = np.tril_indices(cnt, k=-1)
                        d_idx = li - lj - 1
                    w_edge = np.minimum(ww[li], ww[lj])
                    acc_v_lb[s + li, d_idx] += vo_rel[idx_c, li, lj] * w_edge
                    w_v_lb[s + li, d_idx] += w_edge
            else:
                assert valid_lag_mask is not None
                w_lag = np.where(valid_lag_mask[:cnt], ww[:, None], 0.0)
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
    del acc_dur, acc_dur_log, acc_spell
    stitched_v_lb, stitched_v_spec = _finalize_stitched_voice_log_probs(
        acc_v_lb, w_v_lb, acc_v_spec, w_node2
    )
    del acc_v_lb, w_v_lb, acc_v_spec, w_node2

    # Coupled Pass-2 decoding: top-3 duration candidates -> 3-lane voice beam -> lane-aware pedal duration refinement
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
                note_id=nt.note_id,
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
        pedals=pedals,
        offset_semantics=offset_semantics,
    )

    key_segments = estimate_key_segments(qnotes, initial_key=(kf, km))
    open_kf, open_km = (key_segments[0][2], key_segments[0][3]) if key_segments else (kf, km)
    if use_neural_spelling:
        spell_logits_eff = stitched_spell
        if len(key_segments) > 1:
            note_kfs = key_fifths_for_notes(qnotes, key_segments, default_fifths=open_kf)
            spell_logits_eff = stitched_spell.copy()
            step_tables: Dict[int, Tuple[int, ...]] = {}
            for idx_n, (qn, loc_kf) in enumerate(zip(qnotes, note_kfs)):
                if loc_kf != kf:
                    tbl = step_tables.get(loc_kf)
                    if tbl is None:
                        tbl = key_signature_pc_to_step_id(loc_kf)
                        step_tables[loc_kf] = tbl
                    # Gentle local-key diatonic tie-break for low-margin enharmonics in modulated sections
                    spell_logits_eff[idx_n, tbl[qn.pitch % 12]] += 0.75
        spellings = decode_pitch_spelling_neural([qn.pitch for qn in qnotes], spell_logits_eff, key_fifths=open_kf)
    else:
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
    res = ScoreResult(
        beat_grid=legacy_grid,
        key_fifths=open_kf,
        key_mode=open_km,
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata={
            "model2_decoded": True,
            "model2_two_pass": True,
            "scale_probs": [float(x) for x in scale_probs],
            "num_segments": len(eff_grid.metre_segments),
            "metre_segments": eff_grid.measure_time_signatures(),
            "metre_qpb_segments": metre_qpb_segments,
            "pickup_quarters": float(eff_grid.beat_to_quarter(float(eff_grid.pickup_beats))),
            "key_segments": key_segments,
            "tempo_segments": tempo_segments,
        },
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
    use_neural_spelling: bool = False,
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
        use_neural_spelling=use_neural_spelling,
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
        pass2_input_dim=config.pass2_input_dim,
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
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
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


def _build_noisy_pass2_inputs(
    sub_n: Sequence[NoteEvent],
    grid: BeatGridV2,
    bp: np.ndarray,
    sub_rp: np.ndarray,
    tw: Dict[str, np.ndarray],
    key_fifths: int,
    key_mode: str,
    rng: np.random.Generator,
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
    )


def _m2_sample_one_fork(src: str, local_rng: np.random.Generator) -> Dict[str, np.ndarray]:
    pdmx_scores = _M2_FORK_CTX["pdmx_scores"]
    train_clean = _M2_FORK_CTX["train_clean"]
    train_v050 = _M2_FORK_CTX.get("train_v050", [])
    train_v040 = _M2_FORK_CTX["train_v040"]
    train_ext_buckets = _M2_FORK_CTX.get("train_ext_buckets", [])
    pass1_oof_mix = float(_M2_FORK_CTX.get("pass1_oof_mix", 0.0))
    full_window_voice_pointer = bool(_M2_FORK_CTX.get("full_window_voice_pointer", False))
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
                        f"p{sidx}", sn.pitch, sn.onset_q, sn.dur_q, sn.onset_q, sn.dur_q,
                        sn.staff, sn.voice, step_val, alter_val, oct_val,
                    )
                )
        db_idx = [i for i, bt in enumerate(perf.beat_types) if bt == "db"] or [0]
        segs = _segments_from_time_signatures(perf.beats_sec, db_idx, perf.time_signatures)
        oracle_grid = BeatGridV2(perf.beats_sec, db_idx, segs, db_idx[0], 100.0, [1.0] * len(perf.beats_sec))
        ref_pulses, _ = compute_piece_ref_pulses(perf.notes, srefs, oracle_grid)
        grid = perturb_beatgrid_v2(oracle_grid, local_rng) if local_rng.random() < 0.55 else oracle_grid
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
        if item.pred_grid is not None and r_g < 0.50:
            grid = item.pred_grid
            oof_pair = item.oof_p1_pred
        elif r_g < 0.78:
            grid = perturb_beatgrid_v2(item.oracle_grid, local_rng)
        else:
            grid = item.oracle_grid
            oof_pair = item.oof_p1_oracle
        nts, pds, refs, ref_pulses, sem = item.notes, item.pedals, item.score_refs, item.ref_pulses, item.offset_semantics
        kf, km = item.key_fifths, item.key_mode

    if len(nts) == 0:
        return _m2_sample_one_fork("clean", local_rng)

    s = 0 if len(nts) <= M2_WINDOW_NOTES else int(local_rng.integers(0, len(nts) - M2_WINDOW_NOTES + 1))
    e = min(len(nts), s + M2_WINDOW_NOTES)
    sub_n = nts[s:e]
    sub_r = refs[s:e]
    sub_rp = ref_pulses[s:e]

    # CRITICAL FIX: Time-domain alignment whenever `grid is not oracle_grid` (zero quarter-rate drift!)
    sub_rp = align_oracle_pulses_to_grid_time_domain(sub_rp, oracle_grid, grid)
    scale_tgt, dur_scale = compute_grid_scale_relation(sub_n, pds, oracle_grid, grid, offset_semantics=sem)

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
    )
    if oof_pair is not None and pass1_oof_mix > 0.0 and local_rng.random() < pass1_oof_mix:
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
        )
    else:
        extra_w = _build_noisy_pass2_inputs(sub_n, grid, bp, sub_rp, tw, kf, km, local_rng)
    x2w = np.concatenate([x1w, extra_w], axis=-1)  # [512, 84]

    return {
        "x1": x1w.astype(np.float16),
        "x2": x2w.astype(np.float16),
        "valid_mask": mw.astype(np.float16),
        "onset_cls": tw["onset_cls"],
        "dur_cls": tw["dur_cls"],
        "dur_log_q": tw["dur_log_q"],
        "staff_tgt": tw["staff_tgt"],
        "scale_tgt": tw["scale_tgt"],
        "note_mask": tw["note_mask"].astype(np.float16),
        "voice_pos": tw["voice_pos"].astype(np.float16),
        "voice_mask": tw["voice_mask"].astype(np.float16),
        "spelling_tgt": tw["spelling_tgt"],
        "spelling_mask": tw["spelling_mask"].astype(np.float16),
    }


def _m2_fork_worker(args_tuple: Tuple[int, int, int, Tuple[str, ...], Tuple[float, ...]]) -> Dict[str, np.ndarray]:
    step_idx, seed, batch_size, src_names, src_probs = args_tuple
    lrng = np.random.default_rng(seed * 1000003 + step_idx)
    samples = [_m2_sample_one_fork(str(lrng.choice(src_names, p=src_probs)), lrng) for _ in range(batch_size)]
    return {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}


def _prebuild_static_m2_dev(items: Sequence[_M2CachedPiece], max_n: int = 35, *, use_pred_grid: bool = False):
    """Pre-encode static dev windows once at startup using exact time-domain onset LUTs & pedal masks."""
    x1s, ms, ref_durs, ref_staffs, ref_spells, spell_vms = [], [], [], [], [], []
    onset_luts, ref_phases, under_pedals, masks_valid, win_meta = [], [], [], [], []
    n_on_cls = len(ONSET_OFFSET_BEATS)

    for item in items[:max_n]:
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
                # Matches `any(p.onset_sec - 0.07 <= nt.offset_sec <= p.offset_sec + 0.07 for p in pedals)`
                up[:cnt] = np.any((offs_sub[:, None] >= p_ons[None, :]) & (offs_sub[:, None] <= p_offs[None, :]), axis=1)

            # Vectorized time-domain onset hit LUT for all `cnt` notes x 29 classes!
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
            _, dur_scale = compute_grid_scale_relation(
                sub_n, item.pedals, item.oracle_grid, grid_use, offset_semantics=item.offset_semantics
            )

            for k in range(cnt):
                ref = item.score_refs[s + k]
                if ref is not None:
                    vm[k] = True
                    rd[k] = max(0.0625, ref.duration_quarter * dur_scale)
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
    freeze_pass1: bool = False,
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
        from .splits import canonical_work_id as _canon_wid

        for ep in iter_external_asap_pieces(
            Path(external_dir),
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=external_max_perfs_per_work,
            load_score_alignment=True,
        ):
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
            train_ext_by_work[_canon_wid(ep.composer, ep.title)].append(e_item)
        print(
            f"Loaded {sum(len(v) for v in train_ext_by_work.values())} verified external pieces across "
            f"{len(train_ext_by_work)} works for Model 2 (license={external_license}).",
            flush=True,
        )
    train_ext_buckets = list(train_ext_by_work.values())
    train_ext_flat = [it for bkt in train_ext_buckets for it in bkt]

    # Precompute real Model 1 + Rust predicted grids in isolated `spawn` child BEFORE `fork`
    if model1_ckpt is not None and Path(model1_ckpt).is_file():
        t_p0 = time.perf_counter()
        all_m1_items = train_clean + train_v050 + train_v040 + train_ext_flat + dev_audio
        payload_items = [(it.piece_id, it.source_kind, it.offset_semantics, it.notes, it.pedals) for it in all_m1_items]
        spawn_ctx = mp.get_context("spawn")
        with spawn_ctx.Pool(processes=1) as sp_pool:
            grid_map = sp_pool.apply(_precompute_m1_grids_worker, (str(model1_ckpt), payload_items))
        n_ok = 0
        for item in all_m1_items:
            pg = grid_map.get((item.piece_id, item.source_kind))
            if pg is not None:
                item.pred_grid = pg
                n_ok += 1
        print(
            f"Precomputed {n_ok}/{len(all_m1_items)} Model 1 + Rust predicted grids in {time.perf_counter()-t_p0:.1f}s.",
            flush=True,
        )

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

    pdmx_scores = load_pdmx_scores(pdmx_clean_dir, manifest_path=manifest_path, max_scores=15000) if pdmx_clean_dir else []
    print(f"Loaded {len(pdmx_scores)} PDMX scores for Model 2 online expressive synthesis.", flush=True)

    dev_v040_cohort = dev_audio[:40]
    static_dev_clean = _prebuild_static_m2_dev(dev_clean[:40], max_n=40, use_pred_grid=False)
    static_dev_v040 = (
        _prebuild_static_m2_dev(dev_v040_cohort, max_n=len(dev_v040_cohort), use_pred_grid=False)
        if dev_v040_cohort
        else static_dev_clean
    )
    pred_cohort = [
        it for it in dev_v040_cohort if it.pred_grid is not None and any(r is not None for r in it.score_refs)
    ]
    print(
        f"Model 2 dev_{dev_audio_tag} predicted-grid coverage: {len(pred_cohort)}/{len(dev_v040_cohort)} pieces",
        flush=True,
    )
    static_dev_v040_pred = (
        _prebuild_static_m2_dev(pred_cohort, max_n=len(pred_cohort), use_pred_grid=True) if pred_cohort else None
    )
    static_dev_v040_ora_matched = (
        static_dev_v040
        if (not pred_cohort or len(pred_cohort) == len(dev_v040_cohort))
        else _prebuild_static_m2_dev(pred_cohort, max_n=len(pred_cohort), use_pred_grid=False)
    )

    # Resolve init_ckpt config BEFORE forking CPU workers so target shapes match `full_window_voice_pointer`
    init_payload = None
    saved_vptr = False
    saved_vdim = 32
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
            if not full_window_voice_pointer and saved_vptr:
                full_window_voice_pointer = True

    eff_voice_dim = saved_vdim if (init_payload is not None and voice_dim is None) else (32 if voice_dim is None else int(voice_dim))

    # Fork CPU workers BEFORE any JAX GPU initialization
    _M2_FORK_CTX["pdmx_scores"] = pdmx_scores
    _M2_FORK_CTX["train_clean"] = train_clean
    _M2_FORK_CTX["train_v050"] = train_v050
    _M2_FORK_CTX["train_v040"] = train_v040
    _M2_FORK_CTX["train_ext_buckets"] = train_ext_buckets
    _M2_FORK_CTX["pass1_oof_mix"] = pass1_oof_mix
    _M2_FORK_CTX["full_window_voice_pointer"] = bool(full_window_voice_pointer)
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
    )
    model = TwoPassNoteRefinerNNX(train_cfg, rngs=nnx.Rngs(seed))
    if init_payload is not None:
        gd_init, p_init, rest_init = nnx.split(model, nnx.Param, ...)
        merged_p, skipped_keys = merge_model2_init_params(
            nnx.to_pure_dict(p_init),
            init_payload["params"],
            allow_voice_pointer_migration=(bool(full_window_voice_pointer) != saved_vptr),
            allow_voice_head_resize=(eff_voice_dim != saved_vdim),
        )
        nnx.replace_by_pure_dict(p_init, merged_p)
        model = nnx.merge(gd_init, p_init, rest_init)
        skip_note = f", newly initialized={skipped_keys}" if skipped_keys else ""
        print(f"Initialized Model 2 weights from {init_ckpt} (freeze_pass1={freeze_pass1}{skip_note}).", flush=True)

    print(
        f"Initialized TwoPassNoteRefinerNNX (d={d_model}, h={num_heads}, L1={pass1_layers}, L2={pass2_layers}, "
        f"ffn={ffn_mult}x, vd={eff_voice_dim}, full_vptr={full_window_voice_pointer}, shared={shared_encoder}, "
        f"BS={batch_size}, accum={grad_accum}x{micro_bs}, BF16+Muon, "
        f"freeze_p1={freeze_pass1}, oof_mix={pass1_oof_mix:.2f}): "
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
    tx = build_muon_optimizer(schedule, weight_decay=2.5e-2, grad_clip_norm=1.0)

    graphdef, full_params_state, rest_state = nnx.split(model, nnx.Param, ...)
    p1_frozen_state = full_params_state["pass1"] if freeze_pass1 else None
    params_state = nnx.State({"pass2": full_params_state["pass2"]}) if freeze_pass1 else full_params_state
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
                    m, mb, deterministic=False, rngs=nnx.Rngs(mkey), freeze_pass1=freeze_pass1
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

    def eval_static_dev(p_state, sdev) -> Dict[str, float]:
        if sdev is None:
            return {
                "dur_strict": 0.0,
                "dur_dry": 0.0,
                "dur_pedal": 0.0,
                "staff": 0.0,
                "subbeat": 0.0,
                "spell": 0.0,
            }
        nw = sdev["x1"].shape[0]
        bs = 16
        dur_hits, dry_hits, dry_tot, ped_hits, ped_tot = 0, 0, 0, 0, 0
        staff_hits, on_hits, tot = 0, 0, 0
        spell_hits, spell_tot = 0, 0

        for b0 in range(0, nw, bs):
            b1 = min(nw, b0 + bs)
            real = b1 - b0
            x1b = sdev["x1"][b0:b1]
            mb = sdev["valid_mask"][b0:b1]
            if real < bs:
                x1b = np.concatenate([x1b, np.repeat(x1b[-1:], bs - real, axis=0)], axis=0)
                mb = np.concatenate([mb, np.repeat(mb[-1:], bs - real, axis=0)], axis=0)

            out1 = pure_eval_pass1(p_state, jnp.asarray(x1b), jnp.asarray(mb))
            on_logits_b = np.asarray(out1["onset_logits"][:real], dtype=np.float32)
            st_logits_b = np.asarray(out1["staff_logits"][:real], dtype=np.float32)
            h_logits_b = np.asarray(out1["hidden"][:real], dtype=np.float32) if shared_encoder else None

            # Production Pass-1 decoding (`decode_onsets_structured` + `decode_staves_viterbi`) -> Pass-2 inputs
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
                )
                base_feat = h_logits_b[loc_i] if h_logits_b is not None else sdev["x1"][b0 + loc_i]
                x2_list.append(np.concatenate([base_feat, ex_w], axis=-1))
                p1_decoded.append((sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1))
            while len(x2_list) < bs:
                x2_list.append(x2_list[-1])

            out2 = pure_eval_pass2(p_state, jnp.asarray(np.stack(x2_list)), jnp.asarray(mb))
            du_logits_b = np.asarray(out2["duration_logits"][:real], dtype=np.float32)
            dl_b = np.asarray(out2["duration_log_q"][:real], dtype=np.float32)
            vo_logits_b = np.asarray(out2["voice_logits"][:real], dtype=np.float32)
            pred_sp = np.asarray(jnp.argmax(out2["spelling_logits"][:real], axis=-1))

            for loc_i in range(real):
                vm_w = sdev["vm"][b0 + loc_i]
                if not np.any(vm_w):
                    continue
                sub_n, sub_peds, sub_sem, g_use, g_ora, ob_pred, st01_w, is_grace_p1 = p1_decoded[loc_i]
                cnt = len(sub_n)
                vm_c = vm_w[:cnt]
                if not np.any(vm_c):
                    continue

                # Production coupled voice-duration decoding (matches predict_piece_model2!)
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

                tot += int(np.sum(vm_c))
                dur_hits += int(np.sum(dur_ok & vm_c))

                ped_m = vm_c & up_c
                dry_m = vm_c & (~up_c)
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

        denom = max(1, tot)
        dur_strict = dur_hits / denom
        dur_dry = (dry_hits / dry_tot) if dry_tot > 0 else dur_strict
        dur_pedal = (ped_hits / ped_tot) if ped_tot > 0 else dur_strict
        return {
            "dur_strict": dur_strict,
            "dur_dry": dur_dry,
            "dur_pedal": dur_pedal,
            "staff": staff_hits / denom,
            "subbeat": on_hits / denom,
            "spell": spell_hits / max(1, spell_tot),
        }

    def _dev_selection_score(d: Dict[str, float]) -> float:
        dur_comb = 0.50 * d["dur_strict"] + 0.35 * d["dur_pedal"] + 0.15 * d["dur_dry"]
        if freeze_pass1:
            return dur_comb
        return 0.45 * dur_comb + 0.30 * d["subbeat"] + 0.25 * d["staff"]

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
    task_args = [(s, seed, batch_size, src_names, src_probs) for s in range(1, num_steps + 1)]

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

    best_score = -1.0
    best_path = output_dir / "model2_best.pkl"
    saved_this_run = False
    t0 = time.perf_counter()
    base_key = jax.random.PRNGKey(seed)

    try:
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
                print(
                    f"M2 step {step:5d}/{num_steps} ({dt:6.1f}s, {(dt/step)*1000.0:5.1f}ms/st) | "
                    f"tot={mp_m['total']:.4f} on={mp_m['onset']:.4f} st={mp_m['staff']:.4f} "
                    f"sc={mp_m['scale']:.4f} dur={mp_m['dur']:.4f} v={mp_m['voice']:.4f} sp={mp_m['spell']:.4f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                full_ema = _assemble_full_params(ema_state)
                dc = eval_static_dev(full_ema, static_dev_clean)
                dv = eval_static_dev(full_ema, static_dev_v040)
                if static_dev_v040_pred is not None:
                    dv_sel = (
                        dv
                        if static_dev_v040_ora_matched is static_dev_v040
                        else eval_static_dev(full_ema, static_dev_v040_ora_matched)
                    )
                    dp = eval_static_dev(full_ema, static_dev_v040_pred)
                    sc = 0.5 * _dev_selection_score(dv_sel) + 0.5 * _dev_selection_score(dp)
                    pred_str = (
                        f"{dev_audio_tag}-pred dur={dp['dur_strict']:.3f}(dry={dp['dur_dry']:.3f},ped={dp['dur_pedal']:.3f}) "
                        f"sub={dp['subbeat']:.3f} st={dp['staff']:.3f} sp={dp['spell']:.3f}"
                    )
                else:
                    dp = None
                    sc = _dev_selection_score(dv)
                    pred_str = f"{dev_audio_tag}-pred=N/A"
                print(
                    f"  [M2 DEV step {step}] clean dur={dc['dur_strict']:.3f}(dry={dc['dur_dry']:.3f},ped={dc['dur_pedal']:.3f}) "
                    f"sub={dc['subbeat']:.3f} st={dc['staff']:.3f} sp={dc['spell']:.3f} | "
                    f"{dev_audio_tag}-ora dur={dv['dur_strict']:.3f}(dry={dv['dur_dry']:.3f},ped={dv['dur_pedal']:.3f}) "
                    f"sub={dv['subbeat']:.3f} st={dv['staff']:.3f} sp={dv['spell']:.3f} | {pred_str}",
                    flush=True,
                )
                if sc > best_score:
                    best_score = sc
                    ema_m = nnx.merge(eval_gd, full_ema, eval_rest)
                    save_model2_checkpoint(
                        best_path,
                        ema_m,
                        eval_cfg,
                        {
                            "step": step,
                            "dev_clean": dc,
                            "dev_v040": dv,
                            "dev_v040_pred": dp,
                            "dev_v040_pred_coverage": f"{len(pred_cohort)}/{len(dev_v040_cohort)}",
                            "freeze_pass1": bool(freeze_pass1),
                            "pass1_oof_mix": float(pass1_oof_mix),
                        },
                    )
                    saved_this_run = True
    finally:
        proc_pool.terminate()
        proc_pool.join()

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
        freeze_pass1=args.freeze_pass1,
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

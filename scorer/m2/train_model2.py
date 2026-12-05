"""Flax NNX Model 2 (Beat-Conditioned Note Refiner) training, window stitching, and voice-lane decoder."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
from ..pitch import estimate_key_signature, spell_pitches_ps13
from ..quantize import simplify_pedals
from ..transcribe import AudioTranscriber, load_cached_transcription
from ..types import AsapPiece, NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult, TimeSignature
from .beatgrid_v2 import BeatGridV2, MetreSegment
from .features import M2_NOTE_FEATURE_DIM, encode_note_window_features
from .model1_nnx import build_muon_optimizer, count_parameters
from .model2_nnx import Model2Config, NoteRefinerNNX
from .synth import ScoreBar, ScoreNote, synthesize_expressive_performance
from .train_model1 import load_pdmx_scores
from .vocab import (
    DURATION_QUARTERS_VOCAB,
    M2_OVERLAP_NOTES,
    M2_STRIDE_NOTES,
    M2_VOICE_LOGITS,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_ONSET_CLASSES,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
    ONSET_OFFSET_BEATS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    nearest_duration_class,
    nearest_onset_class,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
    written_ts_quarters_per_beat,
)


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
    return BeatGridV2(
        beats_sec=beats,
        downbeat_indices=db_indices,
        metre_segments=segments,
        pickup_beats=db_indices[0],
        tempo_bpm_median=60.0 / max(float(np.median(ibis)), 1e-3),
        beat_confidences=[1.0] * len(beats),
    )


def compute_piece_ref_pulses(
    notes: Sequence[NoteEvent],
    score_refs: Sequence[Optional[ScoreNoteRef]],
    oracle_grid: BeatGridV2,
) -> Tuple[np.ndarray, float]:
    """Map piece-level cumulative score quarters onto continuous pulse coordinates via `oracle_grid.quarter_to_beat`.

    Aligns once at the piece level before slicing windows so mixed-metre changes (e.g. 4/4 -> 6/8)
    never rescale preceding bars.
    """
    n = len(notes)
    ref_pulses = np.zeros((n,), dtype=np.float64)
    valid_idx = [i for i in range(n) if score_refs[i] is not None]
    if not valid_idx or not oracle_grid.beats_sec:
        return ref_pulses, 0.0

    oracle_q = np.array(
        [oracle_grid.beat_to_quarter(oracle_grid.sec_to_beat(notes[i].onset_sec)) for i in valid_idx],
        dtype=np.float64,
    )
    ref_q = np.array([score_refs[i].onset_quarter for i in valid_idx], dtype=np.float64)
    raw_q_shift = float(np.median(ref_q - oracle_q))
    # Snap constant score-to-grid quarter offset to nearest 16th-note (0.25q) so rubato bias does not leak
    q_shift = round(raw_q_shift * 4.0) / 4.0

    for i, rq in zip(valid_idx, ref_q):
        ref_pulses[i] = oracle_grid.quarter_to_beat(float(rq) - q_shift)
    return ref_pulses, q_shift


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
        ("4-sim", (("2-sim", "2/4"), ("2-sim", "2/2"))),
        ("2-sim", (("4-sim", "4/4"),)),
        ("3-sim", (("2-cmp", "6/8"), ("3-cmp", "9/8"))),
        ("2-cmp", (("3-sim", "3/4"), ("4-cmp", "12/8"))),
        ("3-cmp", (("3-sim", "3/4"), ("2-cmp", "6/8"))),
        ("4-cmp", (("2-cmp", "6/8"), ("4-sim", "4/4"))),
    )
}


def perturb_beatgrid_v2(grid: BeatGridV2, rng: np.random.Generator) -> BeatGridV2:
    """Perturb an oracle BeatGridV2 (timing jitter + real bar-phase and grouping/written-TS perturbations)."""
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

    # 1. Real bar-phase shift (30%): shift downbeats by 1..bpb-1 beats (only for bpb >= 2)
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

    # 2. Real grouping / written-TS confusion (20%): swap to realistic compatible confusable metre
    if segs and rng.random() < 0.20:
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
        tempo_bpm_median=grid.tempo_bpm_median,
        beat_confidences=confs,
    )


def extract_note_grid_inputs(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-note BeatGrid v2 conditioning arrays aligned with `notes` (vectorized O(N log B))."""
    n = len(notes)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    onsets = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    nb = len(beats)
    if nb == 0:
        b_pos = onsets / 0.5
        ibis = np.full(n, 0.5, dtype=np.float64)
    elif nb == 1:
        b_pos = (onsets - beats[0]) / 0.5
        ibis = np.full(n, 0.5, dtype=np.float64)
    else:
        idx = np.searchsorted(beats, onsets, side="right") - 1
        idx_c = np.clip(idx, 0, nb - 2)
        d0 = np.maximum(1e-4, beats[idx_c + 1] - beats[idx_c])
        b_pos = idx_c + (onsets - beats[idx_c]) / d0
        # Edge extrapolation matching BeatGridV2.sec_to_beat
        lo_m = onsets <= beats[0]
        if np.any(lo_m):
            dt0 = max(1e-4, float(beats[1] - beats[0]))
            b_pos[lo_m] = (onsets[lo_m] - beats[0]) / dt0
        hi_m = onsets >= beats[-1]
        if np.any(hi_m):
            dtn = max(1e-4, float(beats[-1] - beats[-2]))
            b_pos[hi_m] = (nb - 1) + (onsets[hi_m] - beats[-1]) / dtn
        ibis = d0.copy()
        ibis[lo_m] = max(1e-4, float(beats[1] - beats[0]))
        ibis[hi_m] = max(1e-4, float(beats[-1] - beats[-2]))

    # Vectorized bar, beat_in_bar, grouping_id, and quarters_per_beat lookup
    db_arr = np.asarray(grid.downbeat_indices, dtype=np.float64) if grid.downbeat_indices else np.array([0.0])
    num_bars = len(db_arr)
    bar_idx = np.searchsorted(db_arr, b_pos + 1e-6, side="right") - 1
    bib = np.empty(n, dtype=np.float64)
    g_ids = np.empty(n, dtype=np.int32)
    qpbs = np.empty(n, dtype=np.float64)

    # Map each bar_idx -> segment properties once
    bar_g = np.full(max(1, num_bars), grid.metre_segments[0].pulse_grouping_id, dtype=np.int32)
    bar_qpb = np.full(max(1, num_bars), grid.metre_segments[0].quarters_per_beat, dtype=np.float64)
    for seg in grid.metre_segments:
        lo_b = max(0, seg.start_bar)
        hi_b = min(num_bars, seg.end_bar)
        if hi_b > lo_b:
            bar_g[lo_b:hi_b] = seg.pulse_grouping_id
            bar_qpb[lo_b:hi_b] = seg.quarters_per_beat

    neg_bar = bar_idx < 0
    if np.any(neg_bar):
        seg0 = grid.metre_segments[0]
        bpb0 = max(1, seg0.beats_per_bar)
        bib[neg_bar] = (b_pos[neg_bar] - db_arr[0]) % bpb0
        g_ids[neg_bar] = seg0.pulse_grouping_id
        qpbs[neg_bar] = seg0.quarters_per_beat

    pos_bar = ~neg_bar
    if np.any(pos_bar):
        b_cl = np.minimum(bar_idx[pos_bar], num_bars - 1)
        bib[pos_bar] = np.maximum(0.0, b_pos[pos_bar] - db_arr[b_cl])
        g_ids[pos_bar] = bar_g[b_cl]
        qpbs[pos_bar] = bar_qpb[b_cl]

    if grid.beat_confidences:
        c_arr = np.asarray(grid.beat_confidences, dtype=np.float64)
        b_idx_c = np.clip(np.rint(b_pos).astype(np.int32), 0, len(c_arr) - 1)
        confs = c_arr[b_idx_c]
    else:
        confs = np.full(n, 0.8, dtype=np.float64)

    return b_pos, bib, ibis, g_ids, qpbs, confs


def build_model2_window_targets(
    notes_win: Sequence[NoteEvent],
    score_refs_win: Sequence[Optional[ScoreNoteRef]],
    b_pos_win: Sequence[float],
    qpb_win: Sequence[float],
    *,
    ref_pulses_win: Optional[Sequence[float]] = None,
    oracle_grid: Optional[BeatGridV2] = None,
    window_size: int = M2_WINDOW_NOTES,
) -> Dict[str, np.ndarray]:
    """Build Model 2 training targets for one `[window_size]` note window (O(N) dict voice lookback)."""
    n = min(len(notes_win), window_size)
    onset_cls = np.zeros((window_size,), dtype=np.int32)
    dur_cls = np.full((window_size,), 9, dtype=np.int32)
    dur_log_q = np.zeros((window_size,), dtype=np.float32)
    staff_tgt = np.zeros((window_size,), dtype=np.int32)  # 0=treble(1), 1=bass(2)
    note_mask = np.zeros((window_size,), dtype=np.float32)

    voice_pos = np.zeros((window_size, M2_VOICE_LOGITS), dtype=np.float32)
    voice_mask = np.zeros((window_size,), dtype=np.float32)

    if ref_pulses_win is None and oracle_grid is not None:
        ref_pulses_win, _ = compute_piece_ref_pulses(notes_win[:n], score_refs_win[:n], oracle_grid)

    # Vectorized onset/duration/staff targets for aligned notes
    valid_idx = [i for i in range(n) if score_refs_win[i] is not None]
    if valid_idx:
        v_arr = np.asarray(valid_idx, dtype=np.int32)
        ref_on_q = np.array([score_refs_win[i].onset_quarter for i in valid_idx], dtype=np.float64)
        ref_dur_q = np.array([score_refs_win[i].duration_quarter for i in valid_idx], dtype=np.float64)
        ref_staff = np.array([0 if score_refs_win[i].staff == 1 else 1 for i in valid_idx], dtype=np.int32)
        bp_v = np.asarray([b_pos_win[i] for i in valid_idx], dtype=np.float64)
        qpb_v = np.maximum(0.25, np.asarray([qpb_win[i] for i in valid_idx], dtype=np.float64))

        if ref_pulses_win is not None:
            ref_b_raw = np.asarray([ref_pulses_win[i] for i in valid_idx], dtype=np.float64)
            # Align only integer beat-index offset (e.g. missing intro beat on pred_grid) without erasing sub-beat jitter
            global_b_shift = float(np.rint(np.median(ref_b_raw - bp_v)))
        else:
            ref_b_raw = ref_on_q / qpb_v
            global_b_shift = float(np.median(ref_b_raw - bp_v))
        delta_b = (ref_b_raw - global_b_shift) - np.rint(bp_v)
        is_grace = ref_dur_q <= 0.02

        from .vocab import DURATION_LOG2_ARR, ONSET_OFFSET_ARR, NUM_DURATION_CLASSES

        on_c = np.argmin(np.abs(delta_b[:, None] - ONSET_OFFSET_ARR[None, :]), axis=1).astype(np.int32)
        on_c = np.where(np.abs(delta_b) > 1.15, ONSET_CLASS_FALLBACK, on_c)
        on_c = np.where(is_grace, ONSET_CLASS_GRACE, on_c)

        log_q = np.log2(np.maximum(0.05, ref_dur_q))
        du_c = np.argmin(np.abs(log_q[:, None] - DURATION_LOG2_ARR[None, :]), axis=1).astype(np.int32)
        du_c = np.where(is_grace, NUM_DURATION_CLASSES - 1, du_c)

        note_mask[v_arr] = 1.0
        onset_cls[v_arr] = on_c
        dur_cls[v_arr] = du_c
        dur_log_q[v_arr] = np.log2(np.maximum(0.0625, ref_dur_q)).astype(np.float32)
        staff_tgt[v_arr] = ref_staff

    # O(N) hash-table multi-positive voice affinity tracking per (staff, voice)
    # Track: cur_onset_q -> list of indices at cur onset, prev_onset_q -> list of indices at immediately preceding onset
    voice_state: Dict[Tuple[int, int], Tuple[float, List[int], float, List[int]]] = {}
    for i in valid_idx:
        ref = score_refs_win[i]
        assert ref is not None
        key = (ref.staff, ref.voice)
        cur_q = ref.onset_quarter
        st = voice_state.get(key)
        if st is None:
            voice_pos[i, M2_VOICE_LOOKBACK] = 1.0  # new_voice
            voice_mask[i] = 1.0
            voice_state[key] = (cur_q, [i], -1e9, [])
            continue

        last_q, last_idxs, prev_q, prev_idxs = st
        if abs(cur_q - last_q) <= 1e-3:
            # Chord mate(s) at same onset + preceding onset group!
            found_cm = False
            found_sv = False
            for j in last_idxs:
                r = i - j
                if 1 <= r <= M2_VOICE_LOOKBACK:
                    voice_pos[i, r - 1] = 1.0
                    found_cm = True
            for j in prev_idxs:
                r = i - j
                if 1 <= r <= M2_VOICE_LOOKBACK:
                    voice_pos[i, r - 1] = 1.0
                    found_sv = True
            if found_cm:
                voice_pos[i, M2_VOICE_LOOKBACK + 1] = 1.0  # chord_mate
                voice_mask[i] = 1.0
            elif found_sv:
                voice_mask[i] = 1.0
            last_idxs.append(i)
        else:
            # New onset in same voice -> link to `last_idxs` (within lookback 1..32)
            found_sv = False
            for j in last_idxs:
                r = i - j
                if 1 <= r <= M2_VOICE_LOOKBACK:
                    voice_pos[i, r - 1] = 1.0
                    found_sv = True
            if found_sv:
                voice_mask[i] = 1.0
            # Shift last -> prev, start new last
            voice_state[key] = (cur_q, [i], last_q, last_idxs)

    v_sum = np.sum(voice_pos, axis=-1, keepdims=True)
    voice_pos = np.where(v_sum > 0, voice_pos / np.maximum(1.0, v_sum), 0.0).astype(np.float32)

    return {
        "onset_cls": onset_cls,
        "dur_cls": dur_cls,
        "dur_log_q": dur_log_q,
        "staff_tgt": staff_tgt,
        "note_mask": note_mask,
        "voice_pos": voice_pos,
        "voice_mask": voice_mask,
    }


def compute_model2_loss(
    model: NoteRefinerNNX,
    batch: Dict[str, jax.Array],
    *,
    deterministic: bool = False,
    rngs: Optional[nnx.Rngs] = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    x = batch["x"].astype(jnp.bfloat16)
    valid_mask = batch["valid_mask"].astype(jnp.float32)
    out = model(x, valid_mask, deterministic=deterministic, rngs=rngs)

    nmask = batch["note_mask"].astype(jnp.float32) * valid_mask
    n_denom = jnp.maximum(1.0, jnp.sum(nmask))

    loss_onset = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(out["onset_logits"].astype(jnp.float32), batch["onset_cls"]) * nmask
    ) / n_denom

    loss_dur_ce = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(out["duration_logits"].astype(jnp.float32), batch["dur_cls"]) * nmask
    ) / n_denom

    loss_dur_reg = jnp.sum(
        optax.huber_loss(out["duration_log_q"].astype(jnp.float32), batch["dur_log_q"].astype(jnp.float32), delta=0.25) * nmask
    ) / n_denom
    loss_dur = loss_dur_ce + 0.25 * loss_dur_reg

    loss_staff = jnp.sum(
        optax.softmax_cross_entropy_with_integer_labels(out["staff_logits"].astype(jnp.float32), batch["staff_tgt"]) * nmask
    ) / n_denom

    # Multi-positive softmax CE for voice affinity
    v_logits = out["voice_logits"].astype(jnp.float32)
    v_log_probs = jax.nn.log_softmax(v_logits, axis=-1)
    v_ce = -jnp.sum(batch["voice_pos"].astype(jnp.float32) * v_log_probs, axis=-1)
    vmask = batch["voice_mask"].astype(jnp.float32) * nmask
    loss_voice = jnp.sum(v_ce * vmask) / jnp.maximum(1.0, jnp.sum(vmask))

    total = 1.0 * loss_onset + 1.0 * loss_dur + 0.5 * loss_staff + 0.5 * loss_voice
    return total, {
        "total": total,
        "onset": loss_onset,
        "dur": loss_dur,
        "staff": loss_staff,
        "voice": loss_voice,
    }


@nnx.jit
def train_step_model2(
    model: NoteRefinerNNX,
    optimizer: nnx.Optimizer,
    batch: Dict[str, jax.Array],
) -> Dict[str, jax.Array]:
    def loss_fn(m):
        return compute_model2_loss(m, batch, deterministic=False)

    (_loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return metrics


@nnx.jit
def predict_batch_model2(
    model: NoteRefinerNNX,
    x: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return model(x.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


# ---------------------------------------------------------------------------
# Whole-Piece Model 2 Inference + Stitched Voice-Affinity 1-vs-2-Lane Decoder
# ---------------------------------------------------------------------------
def decode_piece_with_model2(
    model2: NoteRefinerNNX,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    title: str = "",
    composer: str = "",
    batch_size: int = 16,
) -> ScoreResult:
    """Run Model 2 across overlapping 512-note windows, stitch predictions & voice edges, and build ScoreResult."""
    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    n_total = len(ordered)
    if n_total == 0:
        return ScoreResult(grid.to_legacy_beat_grid(), 0, "major", [], [], title=title, composer=composer)

    b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(
        ordered, pedals, grid, offset_semantics=offset_semantics
    )

    # Window starts (stride 384, overlap 128)
    starts = list(range(0, max(1, n_total - M2_WINDOW_NOTES + 1), M2_STRIDE_NOTES))
    if not starts or starts[-1] + M2_WINDOW_NOTES < n_total:
        last_s = max(0, n_total - M2_WINDOW_NOTES)
        if not starts or last_s != starts[-1]:
            starts.append(last_s)

    # Center-weighted accumulation across overlapping windows
    tri_w = np.minimum(
        np.arange(1, M2_WINDOW_NOTES + 1, dtype=np.float32),
        np.arange(M2_WINDOW_NOTES, 0, -1, dtype=np.float32),
    )
    tri_w = np.maximum(0.1, tri_w / (M2_WINDOW_NOTES * 0.5))

    acc_onset = np.zeros((n_total, len(ONSET_OFFSET_BEATS) + 2), dtype=np.float64)
    acc_dur = np.zeros((n_total, len(DURATION_QUARTERS_VOCAB)), dtype=np.float64)
    acc_staff = np.zeros((n_total, 2), dtype=np.float64)
    w_node = np.zeros((n_total,), dtype=np.float64)

    # Stitched voice-affinity edges keyed by global note index pair `(i, j)` + special `{new_voice, chord_mate}`
    edge_sum: Dict[Tuple[int, int], float] = defaultdict(float)
    edge_w: Dict[Tuple[int, int], float] = defaultdict(float)
    acc_v_spec = np.zeros((n_total, 2), dtype=np.float64)

    for b0 in range(0, len(starts), batch_size):
        chunk = starts[b0 : b0 + batch_size]
        real_n = len(chunk)
        xs, ms = [], []
        for s in chunk:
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
            xs.append(xw)
            ms.append(mw)
        while len(xs) < batch_size:
            xs.append(xs[-1])
            ms.append(ms[-1])
        out = predict_batch_model2(model2, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ms)))
        on_np = np.asarray(out["onset_logits"][:real_n], dtype=np.float32)
        du_np = np.asarray(out["duration_logits"][:real_n], dtype=np.float32)
        st_np = np.asarray(out["staff_logits"][:real_n], dtype=np.float32)
        vo_np = np.asarray(jax.nn.log_softmax(out["voice_logits"][:real_n], axis=-1), dtype=np.float32)

        for idx_c, s in enumerate(chunk):
            cnt = min(M2_WINDOW_NOTES, n_total - s)
            ww = tri_w[:cnt]
            if s == 0:
                ww = np.maximum(ww, 0.5)
            if s + cnt >= n_total:
                ww = np.maximum(ww, 0.5)

            acc_onset[s : s + cnt] += on_np[idx_c, :cnt] * ww[:, None]
            acc_dur[s : s + cnt] += du_np[idx_c, :cnt] * ww[:, None]
            acc_staff[s : s + cnt] += st_np[idx_c, :cnt] * ww[:, None]
            acc_v_spec[s : s + cnt] += vo_np[idx_c, :cnt, M2_VOICE_LOOKBACK:] * ww[:, None]
            w_node[s : s + cnt] += ww

            # Stitch voice affinity edges in global note index space
            for loc_i in range(cnt):
                gi = s + loc_i
                wi = float(ww[loc_i])
                row_v = vo_np[idx_c, loc_i]
                max_r = min(M2_VOICE_LOOKBACK, loc_i)
                for r in range(1, max_r + 1):
                    gj = gi - r
                    edge_sum[(gi, gj)] += float(row_v[r - 1]) * wi
                    edge_w[(gi, gj)] += wi

    w_node = np.maximum(w_node, 1e-6)
    pred_onset_cls = np.argmax(acc_onset / w_node[:, None], axis=-1)
    pred_dur_cls = np.argmax(acc_dur / w_node[:, None], axis=-1)
    pred_staff = np.where((acc_staff[:, 1] / w_node) > (acc_staff[:, 0] / w_node), 2, 1)

    # Convert stitched onset/duration predictions into QuantizedNotes
    qnotes: List[QuantizedNote] = []
    for i, nt in enumerate(ordered):
        oc = int(pred_onset_cls[i])
        dc = int(pred_dur_cls[i])
        near_b = round(float(b_pos[i]))
        if oc < len(ONSET_OFFSET_BEATS):
            q_on_b = max(0.0, float(near_b) + ONSET_OFFSET_BEATS[oc])
            is_grace = False
        elif oc == ONSET_CLASS_GRACE:
            q_on_b = max(0.0, float(b_pos[i]))
            is_grace = True
        else:
            q_on_b = max(0.0, round(float(b_pos[i]) * 4.0) / 4.0)
            is_grace = False

        q_dur_q = float(DURATION_QUARTERS_VOCAB[dc])
        if q_dur_q <= 0.02:
            q_dur_q = 0.125
            is_grace = True

        meas, b_in_m, q_seg = grid.beat_to_bar_and_beat(q_on_b)
        qpb = max(0.25, float(q_seg.quarters_per_beat))
        q_on_q = grid.beat_to_quarter(q_on_b)
        q_dur_b = q_dur_q / qpb

        # Check under_pedal flag for diagnostic parity
        under_ped = any(p.onset_sec - 0.07 <= nt.offset_sec <= p.offset_sec + 0.07 for p in pedals)

        qnotes.append(
            QuantizedNote(
                note_id=nt.note_id,
                pitch=nt.pitch,
                onset_sec=nt.onset_sec,
                offset_sec=nt.offset_sec,
                velocity=nt.velocity,
                onset_beat=float(q_on_b),
                duration_beat=float(q_dur_b),
                onset_quarter=float(q_on_q),
                duration_quarter=float(q_dur_q),
                measure=int(meas),
                beat_in_measure=float(b_in_m),
                subdivision=4,
                staff=int(pred_staff[i]),
                voice=1,
                under_pedal=under_ped,
                is_grace=is_grace,
            )
        )

    # Whole-piece per-staff 1-vs-2-lane voice assignment using stitched voice affinity!
    _assign_voices_from_affinities(qnotes, edge_sum, edge_w)

    # Deterministic key signature + Meredith ps13 pitch spelling + mixed-metre pedal lines
    kf, km = estimate_key_signature(ordered)
    for qn, (st, al, oc) in zip(qnotes, spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=kf)):
        qn.step, qn.alter, qn.octave = st, al, oc

    legacy_grid = grid.to_legacy_beat_grid()
    pedal_lines = simplify_pedals(pedals, grid)
    return ScoreResult(
        beat_grid=legacy_grid,
        key_fifths=kf,
        key_mode=km,
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata={
            "model2_decoded": True,
            "num_segments": len(grid.metre_segments),
            "metre_segments": grid.measure_time_signatures(),
            "pickup_quarters": float(grid.beat_to_quarter(float(grid.pickup_beats))),
        },
    )


def _assign_voices_from_affinities(
    qnotes: List[QuantizedNote],
    edge_sum: Dict[Tuple[int, int], float],
    edge_w: Dict[Tuple[int, int], float],
) -> None:
    """Assign 1-or-2 voice lanes per staff using stitched learned affinities + overlap exclusion."""
    for staff in (1, 2):
        idxs = [i for i, n in enumerate(qnotes) if n.staff == staff]
        if not idxs:
            continue

        # Track last note index, end_quarter, and pitch in lane 1 and lane 2
        lane_last_idx: Dict[int, Optional[int]] = {1: None, 2: None}
        lane_end_q: Dict[int, float] = {1: -1e9, 2: -1e9}
        lane_pitch: Dict[int, float] = {1: 72.0 if staff == 1 else 52.0, 2: 64.0 if staff == 1 else 44.0}

        # Group simultaneous notes in this staff with identical quantized onset
        by_on: Dict[int, List[int]] = defaultdict(list)
        for i in idxs:
            by_on[int(round(qnotes[i].onset_quarter * 48))].append(i)

        for ok in sorted(by_on.keys()):
            group = sorted(by_on[ok], key=lambda i: -qnotes[i].pitch)
            t_on = qnotes[group[0]].onset_quarter

            # Sub-group simultaneous notes by duration (same onset & same duration -> chord unit)
            dur_groups: Dict[int, List[int]] = defaultdict(list)
            for i in group:
                dur_groups[int(round(qnotes[i].duration_quarter * 48))].append(i)

            ordered_subgroups = sorted(
                dur_groups.values(),
                key=lambda g: sum(qnotes[x].pitch for x in g) / len(g),
                reverse=True,
            )

            used_lanes = set()
            for sg in ordered_subgroups:
                best_lane = 1
                best_sc = -1e18
                for lane in (1, 2):
                    if lane in used_lanes and len(ordered_subgroups) <= 2:
                        continue
                    overlap_pen = -3.0 if (t_on < lane_end_q[lane] - 0.06) else 0.0
                    # Learned stitched affinity to lane's last note(s) + pitch continuity fallback
                    li = lane_last_idx[lane]
                    if li is not None:
                        aff_vals = []
                        for gi in sg:
                            w = edge_w.get((gi, li), 0.0)
                            if w > 0.0:
                                aff_vals.append(edge_sum[(gi, li)] / w)
                        learned_sc = float(np.mean(aff_vals)) if aff_vals else -2.5
                    else:
                        # Penalty for opening lane 2 unnecessarily
                        learned_sc = 0.0 if lane == 1 else -1.8
                    avg_p = sum(qnotes[x].pitch for x in sg) / len(sg)
                    pitch_pen = -0.06 * abs(avg_p - lane_pitch[lane])
                    # Prefer upper register in lane 1, lower in lane 2
                    reg_bonus = 0.25 if ((lane == 1 and avg_p >= lane_pitch[2]) or (lane == 2 and avg_p < lane_pitch[1])) else 0.0
                    sc = learned_sc + overlap_pen + pitch_pen + reg_bonus
                    if sc > best_sc:
                        best_sc = sc
                        best_lane = lane

                for gi in sg:
                    qnotes[gi].voice = best_lane
                used_lanes.add(best_lane)
                lane_last_idx[best_lane] = sg[0]
                lane_end_q[best_lane] = max(qnotes[x].onset_quarter + qnotes[x].duration_quarter for x in sg)
                lane_pitch[best_lane] = sum(qnotes[x].pitch for x in sg) / len(sg)


def save_model2_checkpoint(path: Path, model: NoteRefinerNNX, config: Model2Config, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    export_cfg = Model2Config(
        window_notes=config.window_notes,
        input_dim=config.input_dim,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ffn_mult=config.ffn_mult,
        voice_dim=config.voice_dim,
        voice_lookback=config.voice_lookback,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_model2_checkpoint(path: Path) -> Tuple[NoteRefinerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in Model2Config.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = Model2Config(**raw_cfg)
    model = NoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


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
    payload_items: List[Tuple[str, float, List[NoteEvent], List[PedalInterval]]],
) -> Dict[Tuple[str, float], BeatGridV2]:
    """Run Model 1 + Rust reconciler in an isolated `spawn` child process so parent remains CUDA-free before `fork`."""
    from concurrent.futures import ThreadPoolExecutor
    from .features import encode_piece_frames
    from .reconciler import ReconcilerConfig, reconcile_beats_semi_markov
    from .train_model1 import load_model1_checkpoint, predict_piece_model1

    m1_model, m1_extra = load_model1_checkpoint(Path(model1_ckpt_str))
    cal = m1_extra.get("calibration", {})
    ev_t = float(cal.get("event_temp", 1.0))
    ev_b = np.asarray(cal["event_bias"], dtype=np.float32) if cal.get("event_bias") else None
    rc_dict = cal.get("reconciler_config")
    m1_rc = ReconcilerConfig(**rc_dict) if isinstance(rc_dict, dict) else ReconcilerConfig()

    ems = []
    for pid, sem, nts, pds in payload_items:
        try:
            xf = encode_piece_frames(nts, pds, offset_semantics=sem)
            em = predict_piece_model1(m1_model, xf, batch_size=8, event_temp=ev_t, event_bias=ev_b)
            ems.append((pid, sem, em))
        except Exception:
            pass

    def _dec(row):
        pid, sem, em = row
        try:
            pg = reconcile_beats_semi_markov(em, config=m1_rc, use_rust=True)
            if len(pg.beats_sec) >= 4:
                return (pid, sem), pg
        except Exception:
            pass
        return None

    out: Dict[Tuple[str, float], BeatGridV2] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_dec, ems):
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


def _m2_sample_one_fork(src: str, local_rng: np.random.Generator) -> Dict[str, np.ndarray]:
    pdmx_scores = _M2_FORK_CTX["pdmx_scores"]
    train_clean = _M2_FORK_CTX["train_clean"]
    train_v040 = _M2_FORK_CTX["train_v040"]

    if src == "pdmx" and pdmx_scores:
        bars, snotes, _ = pdmx_scores[int(local_rng.integers(0, len(pdmx_scores)))]
        perf = synthesize_expressive_performance(bars, snotes, local_rng, target_window_notes=M2_WINDOW_NOTES)
        srefs: List[Optional[ScoreNoteRef]] = []
        for sidx in perf.perf_to_score_idx:
            if sidx is None:
                srefs.append(None)
            else:
                sn = snotes[sidx]
                srefs.append(
                    ScoreNoteRef(f"p{sidx}", sn.pitch, sn.onset_q, sn.dur_q, sn.onset_q, sn.dur_q, sn.staff, sn.voice, "C", 0, 4)
                )
        db_idx = [i for i, bt in enumerate(perf.beat_types) if bt == "db"] or [0]
        segs = _segments_from_time_signatures(perf.beats_sec, db_idx, perf.time_signatures)
        oracle_grid = BeatGridV2(perf.beats_sec, db_idx, segs, db_idx[0], 100.0, [1.0] * len(perf.beats_sec))
        ref_pulses, _ = compute_piece_ref_pulses(perf.notes, srefs, oracle_grid)
        grid = perturb_beatgrid_v2(oracle_grid, local_rng) if local_rng.random() < 0.55 else oracle_grid
        nts, pds, refs, sem = perf.notes, perf.pedals, srefs, perf.offset_semantics
    else:
        pool = train_v040 if (src == "v040" and train_v040) else train_clean
        item = pool[int(local_rng.integers(0, len(pool)))]
        oracle_grid = item.oracle_grid
        r_g = float(local_rng.random())
        if item.pred_grid is not None and r_g < 0.50:
            grid = item.pred_grid
        elif r_g < 0.75:
            grid = perturb_beatgrid_v2(item.oracle_grid, local_rng)
        else:
            grid = item.oracle_grid
        nts, pds, refs, ref_pulses, sem = item.notes, item.pedals, item.score_refs, item.ref_pulses, item.offset_semantics

    if len(nts) == 0:
        return _m2_sample_one_fork("clean", local_rng)
    s = 0 if len(nts) <= M2_WINDOW_NOTES else int(local_rng.integers(0, len(nts) - M2_WINDOW_NOTES + 1))
    e = min(len(nts), s + M2_WINDOW_NOTES)
    sub_n = nts[s:e]
    sub_r = refs[s:e]
    sub_rp = ref_pulses[s:e]
    if grid is not oracle_grid and grid.beats_sec and oracle_grid.beats_sec:
        # Express aligned oracle quarter targets in `grid` pulse coordinates so qpb mismatches stay consistent with beat_to_quarter
        origin_b = float(round(oracle_grid.sec_to_beat(grid.beats_sec[0])))
        origin_q = oracle_grid.beat_to_quarter(origin_b)
        sub_rp = np.array(
            [grid.quarter_to_beat(oracle_grid.beat_to_quarter(float(rp)) - origin_q) for rp in sub_rp],
            dtype=np.float64,
        )
    # Sustain-extension augmentation on 35% of clean MIDI windows -> doubles sustain-extended real training data
    if src == "clean" and local_rng.random() < 0.35:
        sub_n = _simulate_sustain_extension_notes(sub_n, pds, local_rng)
        sem = 1.0
    bp, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(sub_n, pds, grid, offset_semantics=sem)
    xw, mw = encode_note_window_features(sub_n, pds, bp, bib, ibis, g_ids, qpbs, confs, offset_semantics=sem)
    tw = build_model2_window_targets(sub_n, sub_r, bp, qpbs, ref_pulses_win=sub_rp)
    return {
        "x": xw.astype(np.float16),
        "valid_mask": mw.astype(np.float16),
        "onset_cls": tw["onset_cls"],
        "dur_cls": tw["dur_cls"],
        "dur_log_q": tw["dur_log_q"],
        "staff_tgt": tw["staff_tgt"],
        "note_mask": tw["note_mask"].astype(np.float16),
        "voice_pos": tw["voice_pos"].astype(np.float16),
        "voice_mask": tw["voice_mask"].astype(np.float16),
    }


def _m2_fork_worker(args_tuple: Tuple[int, int, int, Tuple[str, ...], Tuple[float, ...]]) -> Dict[str, np.ndarray]:
    step_idx, seed, batch_size, src_names, src_probs = args_tuple
    lrng = np.random.default_rng(seed * 1000003 + step_idx)
    samples = [_m2_sample_one_fork(str(lrng.choice(src_names, p=src_probs)), lrng) for _ in range(batch_size)]
    return {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}


def _prebuild_static_m2_dev(items: Sequence[_M2CachedPiece], max_n: int = 35, *, use_pred_grid: bool = False):
    """Pre-encode static dev windows once at startup so eval_dev runs in <0.05 s via batched GPU pass."""
    xs, ms, ref_durs, ref_staffs, onset_luts, masks_valid = [], [], [], [], [], []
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
        # Align `grid_use` beat-0 origin onto `oracle_grid` quarter coordinates once per piece
        origin_q = (
            0.0
            if (grid_use is item.oracle_grid or not grid_use.beats_sec or not item.oracle_grid.beats_sec)
            else item.oracle_grid.beat_to_quarter(float(round(item.oracle_grid.sec_to_beat(grid_use.beats_sec[0]))))
        )
        # Non-overlapping windows covering piece cleanly for fast exact dev monitoring
        for s in range(0, n_total, M2_WINDOW_NOTES):
            e = min(n_total, s + M2_WINDOW_NOTES)
            cnt = e - s
            xw, mw = encode_note_window_features(
                item.notes[s:e],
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
            on_lut = np.zeros((M2_WINDOW_NOTES, NUM_ONSET_CLASSES), dtype=bool)
            vm = np.zeros(M2_WINDOW_NOTES, dtype=bool)
            for k in range(cnt):
                ref = item.score_refs[s + k]
                if ref is not None:
                    vm[k] = True
                    rd[k] = max(0.0625, ref.duration_quarter)
                    rs[k] = 1 if ref.staff == 1 else 2
                    # Preserve piece-level score-to-grid alignment (`ref_pulses`) & convert decoded quarters into oracle beats
                    ref_phase = float(item.ref_pulses[s + k]) % 1.0
                    bp_k = float(bp[s + k])
                    near_b_k = float(round(bp_k))
                    for oc in range(NUM_ONSET_CLASSES):
                        if oc < n_on_cls:
                            q_on_b = max(0.0, near_b_k + ONSET_OFFSET_BEATS[oc])
                        elif oc == ONSET_CLASS_GRACE:
                            q_on_b = max(0.0, bp_k)
                        else:
                            q_on_b = max(0.0, round(bp_k * 4.0) / 4.0)
                        est_q = grid_use.beat_to_quarter(q_on_b)
                        est_ora_b = item.oracle_grid.quarter_to_beat(est_q + origin_q)
                        est_phase = float(est_ora_b) % 1.0
                        d_sub = abs(est_phase - ref_phase)
                        on_lut[k, oc] = min(d_sub, 1.0 - d_sub) <= 0.065
            xs.append(xw)
            ms.append(mw)
            ref_durs.append(rd)
            ref_staffs.append(rs)
            onset_luts.append(on_lut)
            masks_valid.append(vm)
    if not xs:
        return None
    return {
        "x": np.stack(xs, axis=0).astype(np.float32),
        "valid_mask": np.stack(ms, axis=0).astype(np.float32),
        "ref_dur": np.stack(ref_durs, axis=0),
        "ref_staff": np.stack(ref_staffs, axis=0),
        "onset_hit_lut": np.stack(onset_luts, axis=0),
        "vm": np.stack(masks_valid, axis=0),
    }


def train_model2(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Optional[Path],
    checkpoint_dir: Optional[Path],
    pdmx_clean_dir: Optional[Path],
    output_dir: Path,
    model1_ckpt: Optional[Path] = None,
    num_steps: int = 10000,
    warmup_steps: int = 500,
    batch_size: int = 64,
    lr: float = 1.4e-3,
    eval_every: int = 1000,
    d_model: int = 192,
    num_heads: int = 6,
    num_layers: int = 5,
    dropout_rate: float = 0.12,
    num_workers: int = 12,
    seed: int = 43,
) -> Path:
    """Train Flax NNX Model 2 on oracle + perturbed + predicted grids across (n)ASAP + PDMX."""
    import multiprocessing as mp
    import queue
    import threading

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    train_clean, train_v040, dev_clean, dev_v040 = [], [], [], []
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
        c_item = _M2CachedPiece(piece.piece_id, sp, ord_clean, piece.pedals, clean_refs, clean_rp, oracle, None, 0.0)
        (train_clean if sp == "train" else dev_clean).append(c_item)

        if v040_probe is not None:
            cpath = v040_probe.cache_path_for(e.piece_id)
            if cpath is not None and cpath.is_file():
                tx_notes, tx_peds, _ = load_cached_transcription(cpath)
                ord_tx = sorted(tx_notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                tx_refs = _match_tx_notes_to_score_refs(piece, ord_tx)
                tx_rp, _ = compute_piece_ref_pulses(ord_tx, tx_refs, oracle)
                v_item = _M2CachedPiece(piece.piece_id, sp, ord_tx, tx_peds, tx_refs, tx_rp, oracle, None, 1.0)
                (train_v040 if sp == "train" else dev_v040).append(v_item)
        if idx % 150 == 0 or idx == len(entries):
            print(
                f"Loaded {idx}/{len(entries)} robust pieces for Model 2 "
                f"(train clean={len(train_clean)}, v040={len(train_v040)}; dev clean={len(dev_clean)}, v040={len(dev_v040)})",
                flush=True,
            )

    # Precompute real Model 1 + Rust predicted grids (train + dev_v040) in an isolated `spawn` child BEFORE `fork`!
    if model1_ckpt is not None and Path(model1_ckpt).is_file():
        t_p0 = time.perf_counter()
        all_m1_items = train_clean + train_v040 + dev_v040
        payload_items = [(it.piece_id, it.offset_semantics, it.notes, it.pedals) for it in all_m1_items]
        spawn_ctx = mp.get_context("spawn")
        with spawn_ctx.Pool(processes=1) as sp_pool:
            grid_map = sp_pool.apply(_precompute_m1_grids_worker, (str(model1_ckpt), payload_items))
        n_ok = 0
        for item in all_m1_items:
            pg = grid_map.get((item.piece_id, item.offset_semantics))
            if pg is not None:
                item.pred_grid = pg
                n_ok += 1
        print(
            f"Precomputed {n_ok}/{len(all_m1_items)} Model 1 + Rust predicted grids for Model 2 (train+dev) in {time.perf_counter()-t_p0:.1f}s.",
            flush=True,
        )

    pdmx_scores = load_pdmx_scores(pdmx_clean_dir, manifest_path=manifest_path, max_scores=15000) if pdmx_clean_dir else []
    print(f"Loaded {len(pdmx_scores)} PDMX scores for Model 2 online expressive synthesis.", flush=True)

    # Pre-encode static dev sets on a single fixed dev cohort (full oracle diagnostic + matched oracle/pred selection)
    dev_v040_cohort = dev_v040[:40]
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
        f"Model 2 dev_v040 predicted-grid coverage: {len(pred_cohort)}/{len(dev_v040_cohort)} pieces",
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

    # Fork 12 CPU workers BEFORE any JAX GPU initialization!
    _M2_FORK_CTX["pdmx_scores"] = pdmx_scores
    _M2_FORK_CTX["train_clean"] = train_clean
    _M2_FORK_CTX["train_v040"] = train_v040
    mp_ctx = mp.get_context("fork")
    proc_pool = mp_ctx.Pool(processes=max(1, num_workers))

    # Now initialize JAX GPU with BF16 Tensor Cores + pure @jax.jit + on-GPU EMA + Muon!
    jax.config.update("jax_default_matmul_precision", "bfloat16")
    train_cfg = Model2Config(
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
        compute_dtype="bfloat16",
    )
    eval_cfg = Model2Config(
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
        compute_dtype="float32",
    )
    model = NoteRefinerNNX(train_cfg, rngs=nnx.Rngs(seed))
    print(
        f"Initialized NoteRefinerNNX (d={d_model}, h={num_heads}, L={num_layers}, BF16+Muon): "
        f"{count_parameters(model):,} trainable params",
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

    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)
    ema_decay = jnp.asarray(0.996, dtype=jnp.float32)

    @jax.jit(donate_argnums=(0, 1, 2))
    def pure_train_step_m2(p_state, o_state, e_state, batch, step_key):
        def loss_fn(ps):
            m = nnx.merge(graphdef, ps, rest_state)
            return compute_model2_loss(m, batch, deterministic=False, rngs=nnx.Rngs(step_key))

        (_loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_state)
        updates, new_o = tx.update(grads, o_state, p_state)
        new_p = optax.apply_updates(p_state, updates)
        new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        return new_p, new_o, new_e, metrics

    eval_tmpl = NoteRefinerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    @jax.jit
    def pure_eval_batch_m2(p_state, x, vm):
        m = nnx.merge(eval_gd, p_state, eval_rest)
        return m(x, vm, deterministic=True)

    dur_vocab_arr = np.asarray(DURATION_QUARTERS_VOCAB, dtype=np.float32)

    def eval_static_dev(p_state, sdev) -> Dict[str, float]:
        if sdev is None:
            return {"dur_strict": 0.0, "staff": 0.0, "subbeat": 0.0}
        nw = sdev["x"].shape[0]
        bs = 16
        dur_hits, staff_hits, on_hits, tot = 0, 0, 0, 0
        for b0 in range(0, nw, bs):
            b1 = min(nw, b0 + bs)
            real = b1 - b0
            xb = sdev["x"][b0:b1]
            mb = sdev["valid_mask"][b0:b1]
            if real < bs:
                xb = np.concatenate([xb, np.repeat(xb[-1:], bs - real, axis=0)], axis=0)
                mb = np.concatenate([mb, np.repeat(mb[-1:], bs - real, axis=0)], axis=0)
            out = pure_eval_batch_m2(p_state, jnp.asarray(xb), jnp.asarray(mb))
            pred_on = np.asarray(jnp.argmax(out["onset_logits"][:real], axis=-1))
            pred_du = np.asarray(jnp.argmax(out["duration_logits"][:real], axis=-1))
            pred_st = np.where(np.asarray(out["staff_logits"][:real, :, 1]) > np.asarray(out["staff_logits"][:real, :, 0]), 2, 1)

            vm = sdev["vm"][b0:b1]
            if not np.any(vm):
                continue
            tot += int(np.sum(vm))
            staff_hits += int(np.sum((pred_st == sdev["ref_staff"][b0:b1]) & vm))
            pd_q = np.where(dur_vocab_arr[pred_du] <= 0.02, 0.125, dur_vocab_arr[pred_du])
            rd_q = sdev["ref_dur"][b0:b1]
            dur_hits += int(np.sum((np.abs(pd_q - rd_q) <= np.maximum(0.125, 0.15 * rd_q)) & vm))

            lut = sdev["onset_hit_lut"][b0:b1]
            on_ok = np.take_along_axis(lut, pred_on[:, :, None], axis=-1)[..., 0]
            on_hits += int(np.sum(on_ok & vm))
        denom = max(1, tot)
        return {"dur_strict": dur_hits / denom, "staff": staff_hits / denom, "subbeat": on_hits / denom}

    src_names = ("pdmx", "clean", "v040")
    w_raw = [0.40 if pdmx_scores else 0.0, 0.30, 0.30 if train_v040 else 0.0]
    w_tot = sum(w_raw)
    src_probs = tuple(w / w_tot for w in w_raw)
    task_args = [(s, seed, batch_size, src_names, src_probs) for s in range(1, num_steps + 1)]

    from collections import deque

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
                    f"tot={mp_m['total']:.4f} on={mp_m['onset']:.4f} dur={mp_m['dur']:.4f} st={mp_m['staff']:.4f} v={mp_m['voice']:.4f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                dc = eval_static_dev(ema_state, static_dev_clean)
                dv = eval_static_dev(ema_state, static_dev_v040)
                if static_dev_v040_pred is not None:
                    dv_sel = (
                        dv
                        if static_dev_v040_ora_matched is static_dev_v040
                        else eval_static_dev(ema_state, static_dev_v040_ora_matched)
                    )
                    dp = eval_static_dev(ema_state, static_dev_v040_pred)
                    sc_ora = 0.4 * dv_sel["dur_strict"] + 0.3 * dv_sel["subbeat"] + 0.3 * dv_sel["staff"]
                    sc_pred = 0.4 * dp["dur_strict"] + 0.3 * dp["subbeat"] + 0.3 * dp["staff"]
                    sc = 0.5 * sc_ora + 0.5 * sc_pred
                    pred_str = f"v040-pred dur={dp['dur_strict']:.3f} sub={dp['subbeat']:.3f} st={dp['staff']:.3f}"
                else:
                    dp = None
                    sc = 0.4 * dv["dur_strict"] + 0.3 * dv["subbeat"] + 0.3 * dv["staff"]
                    pred_str = "v040-pred=N/A"
                print(
                    f"  [M2 DEV step {step}] clean dur={dc['dur_strict']:.3f} sub={dc['subbeat']:.3f} st={dc['staff']:.3f} | "
                    f"v040-ora dur={dv['dur_strict']:.3f} sub={dv['subbeat']:.3f} st={dv['staff']:.3f} | "
                    f"{pred_str}",
                    flush=True,
                )
                if sc > best_score:
                    best_score = sc
                    ema_m = nnx.merge(eval_gd, ema_state, eval_rest)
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
    p = argparse.ArgumentParser(description="Train Milestone 2 Flax NNX Model 2 (Note Refiner).")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--v040-cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v040")
    p.add_argument("--checkpoint", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--model1-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/model2_run"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--num-workers", type=int, default=12)
    args = p.parse_args()

    train_model2(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        checkpoint_dir=args.checkpoint,
        pdmx_clean_dir=args.pdmx_dir if args.pdmx_dir.is_dir() else None,
        model1_ckpt=args.model1_ckpt,
        output_dir=args.output_dir,
        num_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout_rate=args.dropout,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()

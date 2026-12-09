"""Symbolic Sheet-Music Prior LM (`log p_score(S)`, ~4.1M Flax NNX Causal RoPE Transformer).

Models the generative distribution over idiomatic quantized piano sheet music extracted from
MusicXML / `PDMX` scores or decoded `ScoreResult` objects:

    log p_score(S) = sum_{t=0}^{N-1} log p(note_t | note_{<t}, TS_t)

Factorized causal prediction at every note token covers:
  - Inter-onset interval class (`delta_onset`, 24 classes including irregular offsets)
  - Metrical onset subdivision (`onset_subdiv`, 16 classes: on-beat, 1/2, 1/4, triplets, 64th, irregular)
  - Written duration class (`duration`, 25 classes matching `DURATION_QUARTERS_VOCAB`)
  - Staff assignment (`staff`, 2 classes: RH / LH)
  - Voice layer (`voice`, 4 classes: voice 1..4+ within staff)
  - Same-staff melodic pitch interval (`pitch_interval`, 49 classes in [-24, +24])
  - Integer beat-in-bar index (`beat_in_bar`, 12 classes: 0..11)
  - Engraving structural flags (`flags`, 4 Bernoulli logits: barline crossing, short tie / 64th clutter,
    impossible simultaneous hand span > 14 semitones, downbeat alignment)

Ugly quantization (64th-note ties, broken barlines, impossible hand spans, fragmented voices,
and implausible metre-rhythm combinations) receives sharply lower `log p_score(S)` than clean,
idiomatic real sheet music.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..model1_nnx import apply_rotate_half_rope, precompute_rope_cos_sin, resolve_jnp_dtype
from ..synth import ScoreBar, ScoreNote, clean_spurious_short_ts_bars
from ..vocab import (
    DURATION_QUARTERS_VOCAB,
    NUM_DURATION_CLASSES,
    NUM_WRITTEN_TS,
    nearest_duration_class,
    ts_to_written_id,
)
from ...types import ScoreResult, TimeSignature

# ---------------------------------------------------------------------------
# Score Prior Vocabularies
# ---------------------------------------------------------------------------
SCORE_PRIOR_WINDOW_NOTES: int = 512

# 16-class beat-fraction onset subdivision vocabulary
SUBDIV_FRACTIONS: Tuple[float, ...] = (
    0.0,         # 0: on-beat
    0.5,         # 1: 1/2
    0.25,        # 2: 1/4
    0.75,        # 3: 3/4
    1.0 / 3.0,   # 4: 1/3
    2.0 / 3.0,   # 5: 2/3
    1.0 / 6.0,   # 6: 1/6
    5.0 / 6.0,   # 7: 5/6
    0.125,       # 8: 1/8
    0.375,       # 9: 3/8
    0.625,       # 10: 5/8
    0.875,       # 11: 7/8
)
SUBDIV_CLASS_TRIPLET16: int = 12  # 1/12, 5/12, 7/12, 11/12
SUBDIV_CLASS_64TH: int = 13       # odd multiples of 1/16 of a beat (64th clutter)
SUBDIV_CLASS_GRACE: int = 14      # grace / zero duration
SUBDIV_CLASS_IRREGULAR: int = 15  # non-rational / off-grid quantization artifact
NUM_SUBDIV_CLASSES: int = 16
_SUBDIV_ARR = np.asarray(SUBDIV_FRACTIONS, dtype=np.float64)
_TRIPLET16_FRACS = np.asarray([1.0 / 12.0, 5.0 / 12.0, 7.0 / 12.0, 11.0 / 12.0], dtype=np.float64)

# 24-class inter-onset delta vocabulary (quarter notes)
DELTA_Q_VOCAB: Tuple[float, ...] = (
    0.0,         # 0: simultaneous chord
    0.0625,      # 1: 64th
    1.0 / 12.0,  # 2: triplet 32nd
    0.125,       # 3: 32nd
    1.0 / 6.0,   # 4: triplet 16th
    0.25,        # 5: 16th
    1.0 / 3.0,   # 6: triplet 8th
    0.375,       # 7: dotted 16th
    0.5,         # 8: eighth
    2.0 / 3.0,   # 9: triplet quarter
    0.75,        # 10: dotted eighth
    1.0,         # 11: quarter
    1.25,        # 12: quarter + 16th
    1.5,         # 13: dotted quarter
    1.75,        # 14: double-dotted quarter
    2.0,         # 15: half
    2.5,         # 16: half + eighth
    3.0,         # 17: dotted half
    4.0,         # 18: whole
    6.0,         # 19: dotted whole
    8.0,         # 20: breve
    12.0,        # 21: >= 3 bars rest
)
DELTA_Q_IRREGULAR_SMALL: int = 22
DELTA_Q_IRREGULAR_LARGE: int = 23
NUM_DELTA_Q_CLASSES: int = 24
_DELTA_Q_ARR = np.asarray(DELTA_Q_VOCAB, dtype=np.float64)

NUM_STAFF_CLASSES: int = 2
NUM_VOICE_CLASSES: int = 4
NUM_PITCH_CLASSES_PIANO: int = 88
NUM_PITCH_INTERVAL_CLASSES: int = 49  # semitone delta in [-24, +24] -> [0, 48]
NUM_BEAT_IN_BAR_CLASSES: int = 12     # integer beat index in bar 0..11
NUM_ENGRAVING_FLAGS: int = 5          # [crosses_barline, short_tie_or_64th, impossible_hand_span, is_downbeat, is_eos]
SCORE_PRIOR_CONT_DIM: int = 11


def classify_onset_subdivision(beat_in_bar: float, *, is_grace: bool = False, dur_q: float = 0.5) -> int:
    """Classify fractional beat position `[0, 1)` into one of 16 idiomatic vs cluttered subdivision classes."""
    if is_grace or dur_q <= 0.02:
        return SUBDIV_CLASS_GRACE
    frac = float(beat_in_bar) - math.floor(float(beat_in_bar) + 1e-6)
    if frac < 0.0:
        frac = 0.0
    if abs(frac - 1.0) < 0.02:
        return 0
    diffs = np.abs(_SUBDIV_ARR - frac)
    best_i = int(np.argmin(diffs))
    if float(diffs[best_i]) <= 0.022:
        return best_i
    if float(np.min(np.abs(_TRIPLET16_FRACS - frac))) <= 0.020:
        return SUBDIV_CLASS_TRIPLET16
    # Odd 16ths of a beat (64th-note clutter in 4/4)
    nearest_16 = round(frac * 16.0) / 16.0
    if abs(frac - nearest_16) <= 0.015:
        return SUBDIV_CLASS_64TH
    return SUBDIV_CLASS_IRREGULAR


def classify_delta_quarter(dq: float) -> int:
    """Classify inter-onset quarter-note interval into one of 24 rational vs irregular classes."""
    dq = max(0.0, float(dq))
    if dq <= 1e-3:
        return 0
    if dq >= 10.5:
        return 21
    diffs = np.abs(_DELTA_Q_ARR[1:] - dq)
    best_i = int(np.argmin(diffs)) + 1
    tol = max(0.018, 0.055 * dq)
    if float(diffs[best_i - 1]) <= tol:
        return best_i
    return DELTA_Q_IRREGULAR_SMALL if dq < 1.0 else DELTA_Q_IRREGULAR_LARGE


# ---------------------------------------------------------------------------
# Score Token Extraction (Unified for PDMX `(bars, notes)` and `ScoreResult`)
# ---------------------------------------------------------------------------
def _finalize_score_token_arrays(
    onset_q: np.ndarray,
    dur_q: np.ndarray,
    pitch: np.ndarray,
    staff: np.ndarray,
    voice: np.ndarray,
    is_grace: np.ndarray,
    bar_idx: np.ndarray,
    bar_start_q: np.ndarray,
    bar_len_q: np.ndarray,
    ts_id: np.ndarray,
    bpb: np.ndarray,
    qpb: np.ndarray,
    is_pickup_bar: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute canonical sorted score token arrays & strictly causal engraving flags."""
    n = len(onset_q)
    if n == 0:
        return {
            "ts_id": np.zeros((0,), dtype=np.int32),
            "beat_in_bar_int": np.zeros((0,), dtype=np.int32),
            "onset_subdiv": np.zeros((0,), dtype=np.int32),
            "delta_onset": np.zeros((0,), dtype=np.int32),
            "duration_cls": np.zeros((0,), dtype=np.int32),
            "staff_cls": np.zeros((0,), dtype=np.int32),
            "voice_cls": np.zeros((0,), dtype=np.int32),
            "pitch_idx": np.zeros((0,), dtype=np.int32),
            "pitch_interval": np.zeros((0,), dtype=np.int32),
            "flags": np.zeros((0, NUM_ENGRAVING_FLAGS), dtype=np.float32),
            "cont_feats": np.zeros((0, SCORE_PRIOR_CONT_DIM), dtype=np.float32),
            "bar_idx": np.zeros((0,), dtype=np.int32),
        }

    # Canonical score order: onset_q ascending, staff ascending (RH before LH), voice ascending, pitch descending
    q_key = np.rint(onset_q * 48.0).astype(np.int64)
    order = np.lexsort((-pitch, voice, staff, q_key))

    onset_q = onset_q[order]
    dur_q = dur_q[order]
    pitch = pitch[order]
    staff = staff[order]
    voice = voice[order]
    is_grace = is_grace[order]
    bar_idx = bar_idx[order]
    bar_start_q = bar_start_q[order]
    bar_len_q = bar_len_q[order]
    ts_id = ts_id[order]
    bpb = np.maximum(1.0, bpb[order])
    qpb = np.maximum(0.0625, qpb[order])
    pickup_arr = (
        is_pickup_bar[order]
        if is_pickup_bar is not None
        else np.zeros((n,), dtype=bool)
    )

    staff_cls = np.where(staff == 2, 1, 0).astype(np.int32)
    voice_cls = np.clip(voice - 1, 0, NUM_VOICE_CLASSES - 1).astype(np.int32)
    pitch_idx = np.clip(pitch - 21, 0, NUM_PITCH_CLASSES_PIANO - 1).astype(np.int32)

    beat_in_bar = np.maximum(0.0, (onset_q - bar_start_q) / qpb)
    beat_in_bar_int = np.clip(np.floor(beat_in_bar + 1e-4).astype(np.int32), 0, NUM_BEAT_IN_BAR_CLASSES - 1)

    onset_subdiv = np.empty(n, dtype=np.int32)
    delta_onset = np.empty(n, dtype=np.int32)
    duration_cls = np.empty(n, dtype=np.int32)
    pitch_interval = np.empty(n, dtype=np.int32)

    last_pitch_by_staff = [-1, -1]
    prev_q = float(onset_q[0])
    for i in range(n):
        dq = float(onset_q[i] - prev_q) if i > 0 else 0.0
        prev_q = float(onset_q[i])
        delta_onset[i] = classify_delta_quarter(dq)
        onset_subdiv[i] = classify_onset_subdivision(
            float(beat_in_bar[i]),
            is_grace=bool(is_grace[i]),
            dur_q=float(dur_q[i]),
        )
        duration_cls[i] = (
            NUM_DURATION_CLASSES - 1 if bool(is_grace[i]) else nearest_duration_class(float(dur_q[i]))
        )
        sc = int(staff_cls[i])
        p_cur = int(pitch[i])
        if last_pitch_by_staff[sc] < 0:
            pitch_interval[i] = 24  # 0 semitone center
        else:
            dp = max(-24, min(24, p_cur - last_pitch_by_staff[sc]))
            pitch_interval[i] = dp + 24
        last_pitch_by_staff[sc] = p_cur

    # Strictly causal engraving structural flags (depend ONLY on notes[0..k], zero future-token leak!):
    #   0: crosses_barline
    #   1: short_tie_or_64th (short barline tie fragment < 0.25q OR 64th-note duration clutter)
    #   2: impossible_hand_span (> 14 semitones across notes[i..k] in same simultaneous same-staff chord)
    #   3: is_downbeat (False on pickup bars!)
    #   4: is_eos (1.0 on final note of piece -> sequence termination probability)
    bar_end_q = bar_start_q + np.maximum(0.25, bar_len_q)
    head_in_bar = np.maximum(0.0, bar_end_q - onset_q)
    tail_past_bar = (onset_q + dur_q) - bar_end_q
    crosses_bar = (tail_past_bar > 0.05) & (~is_grace)
    short_tie_or_64th = (
        (crosses_bar & ((head_in_bar < 0.24) | (tail_past_bar < 0.24)))
        | ((~is_grace) & (dur_q > 0.02) & (dur_q < 0.095))
    )

    impossible_span = np.zeros(n, dtype=bool)
    # Prefix-only causal span within each simultaneous same-staff chord slice
    q_sorted = q_key[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and q_sorted[j] == q_sorted[i] and staff_cls[j] == staff_cls[i]:
            j += 1
        if j - i >= 2:
            run_min = int(pitch[i])
            run_max = int(pitch[i])
            for k in range(i + 1, j):
                pk = int(pitch[k])
                if pk < run_min:
                    run_min = pk
                if pk > run_max:
                    run_max = pk
                if (run_max - run_min) > 14:
                    impossible_span[k] = True
        i = j

    is_downbeat = (beat_in_bar < 0.025) & (~pickup_arr)
    is_eos = np.zeros((n,), dtype=bool)
    is_eos[-1] = True

    flags = np.stack(
        [
            crosses_bar.astype(np.float32),
            short_tie_or_64th.astype(np.float32),
            impossible_span.astype(np.float32),
            is_downbeat.astype(np.float32),
            is_eos.astype(np.float32),
        ],
        axis=-1,
    )

    # Compact 11-dim continuous structural descriptors for input token embedding
    bib_phase = np.clip(beat_in_bar / bpb, 0.0, 1.5)
    angle = 2.0 * math.pi * bib_phase
    log_dur = np.log2(np.clip(dur_q, 0.03125, 16.0)) / 4.0
    cont_feats = np.stack(
        [
            bib_phase.astype(np.float32),
            np.sin(angle).astype(np.float32),
            np.cos(angle).astype(np.float32),
            (bpb / 4.0).astype(np.float32),
            (qpb / 2.0).astype(np.float32),
            log_dur.astype(np.float32),
            flags[:, 0],
            flags[:, 1],
            flags[:, 2],
            flags[:, 3],
            flags[:, 4],
        ],
        axis=-1,
    )

    return {
        "ts_id": ts_id.astype(np.int32),
        "beat_in_bar_int": beat_in_bar_int,
        "onset_subdiv": onset_subdiv,
        "delta_onset": delta_onset,
        "duration_cls": duration_cls,
        "staff_cls": staff_cls,
        "voice_cls": voice_cls,
        "pitch_idx": pitch_idx,
        "pitch_interval": pitch_interval,
        "flags": flags,
        "cont_feats": cont_feats,
        "bar_idx": bar_idx.astype(np.int32),
    }


def extract_score_tokens_from_bars_notes(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
) -> Dict[str, np.ndarray]:
    """Extract canonical score-prior tokens from PDMX `(bars, score_notes)`."""
    valid_notes = [sn for sn in score_notes if 21 <= sn.pitch <= 108]
    if not valid_notes:
        return _finalize_score_token_arrays(
            np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32),
            np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32), np.zeros(0), np.zeros(0),
        )

    cleaned_bars = clean_spurious_short_ts_bars(bars) if bars else [ScoreBar(0.0, 4.0, 4, 4)]
    b_starts = np.array([b.start_q for b in cleaned_bars], dtype=np.float64)
    b_lens = np.array([max(0.25, b.len_q) for b in cleaned_bars], dtype=np.float64)
    b_ts_ids = np.array([ts_to_written_id(b.time_signature) for b in cleaned_bars], dtype=np.int32)
    b_bpbs = np.array([float(b.beats_per_bar) for b in cleaned_bars], dtype=np.float64)
    b_qpbs = np.array([float(b.quarters_per_beat) for b in cleaned_bars], dtype=np.float64)

    onset_q = np.array([sn.onset_q for sn in valid_notes], dtype=np.float64)
    dur_q = np.array([max(0.0, sn.dur_q) for sn in valid_notes], dtype=np.float64)
    pitch = np.array([sn.pitch for sn in valid_notes], dtype=np.int32)
    staff = np.array([1 if sn.staff == 1 else 2 for sn in valid_notes], dtype=np.int32)
    voice = np.array([max(1, sn.voice) for sn in valid_notes], dtype=np.int32)
    is_grace = dur_q <= 0.02

    b_idx = np.clip(np.searchsorted(b_starts, onset_q + 1e-4, side="right") - 1, 0, len(cleaned_bars) - 1)
    # Extrapolate virtual bars if notes extend past the last ScoreBar
    last_end = b_starts[-1] + b_lens[-1]
    extra_bar_offset = np.where(
        onset_q >= last_end - 1e-4,
        np.floor((onset_q - b_starts[-1] + 1e-4) / b_lens[-1]).astype(np.int32),
        0,
    )
    bar_idx_eff = b_idx + np.where(b_idx == len(cleaned_bars) - 1, np.maximum(0, extra_bar_offset), 0)
    bar_start_eff = np.where(
        (b_idx == len(cleaned_bars) - 1) & (extra_bar_offset > 0),
        b_starts[-1] + extra_bar_offset * b_lens[-1],
        b_starts[b_idx],
    )

    b_is_pickup = np.zeros((len(cleaned_bars),), dtype=bool)
    if len(cleaned_bars) > 0 and cleaned_bars[0].len_q < cleaned_bars[0].time_signature.quarters_per_bar - 1e-3:
        b_is_pickup[0] = True

    return _finalize_score_token_arrays(
        onset_q=onset_q,
        dur_q=dur_q,
        pitch=pitch,
        staff=staff,
        voice=voice,
        is_grace=is_grace,
        bar_idx=bar_idx_eff.astype(np.int32),
        bar_start_q=bar_start_eff,
        bar_len_q=b_lens[b_idx],
        ts_id=b_ts_ids[b_idx],
        bpb=b_bpbs[b_idx],
        qpb=b_qpbs[b_idx],
        is_pickup_bar=b_is_pickup[b_idx] & (extra_bar_offset == 0),
    )


def extract_score_tokens_from_score_result(score_result: ScoreResult) -> Dict[str, np.ndarray]:
    """Extract canonical score-prior tokens from a decoded `ScoreResult`."""
    valid_notes = [qn for qn in score_result.notes if 21 <= qn.pitch <= 108]
    if not valid_notes:
        return _finalize_score_token_arrays(
            np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32),
            np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32), np.zeros(0), np.zeros(0),
        )

    default_ts = score_result.beat_grid.time_signature if score_result.beat_grid is not None else TimeSignature(4, 4)
    meta_segs = score_result.metadata.get("metre_segments") if isinstance(score_result.metadata, dict) else None
    meta_qpbs = score_result.metadata.get("metre_qpb_segments") if isinstance(score_result.metadata, dict) else None

    def _ts_qpb_for_measure(measure: int) -> Tuple[TimeSignature, float]:
        b0 = max(0, int(measure) - 1)
        ts = default_ts
        if isinstance(meta_segs, list) and meta_segs:
            for s_bar, e_bar, seg_ts in meta_segs:
                if int(s_bar) <= b0 < int(e_bar):
                    ts = seg_ts if isinstance(seg_ts, TimeSignature) else TimeSignature.parse(str(seg_ts))
                    break
            else:
                last_ts = meta_segs[-1][2]
                ts = last_ts if isinstance(last_ts, TimeSignature) else TimeSignature.parse(str(last_ts))
        qpb_val = float(ts.quarters_per_beat)
        if isinstance(meta_qpbs, list) and meta_qpbs:
            for s_bar, e_bar, qpb_s in meta_qpbs:
                if int(s_bar) <= b0 < int(e_bar):
                    qpb_val = float(qpb_s)
                    break
            else:
                qpb_val = float(meta_qpbs[-1][2])
        return ts, max(0.0625, qpb_val)

    n = len(valid_notes)
    onset_q = np.empty(n, dtype=np.float64)
    dur_q = np.empty(n, dtype=np.float64)
    pitch = np.empty(n, dtype=np.int32)
    staff = np.empty(n, dtype=np.int32)
    voice = np.empty(n, dtype=np.int32)
    is_grace = np.empty(n, dtype=bool)
    bar_idx = np.empty(n, dtype=np.int32)
    bar_start_q = np.empty(n, dtype=np.float64)
    bar_len_q = np.empty(n, dtype=np.float64)
    ts_id = np.empty(n, dtype=np.int32)
    bpb = np.empty(n, dtype=np.float64)
    qpb = np.empty(n, dtype=np.float64)

    is_pickup_bar = np.zeros((n,), dtype=bool)
    pickup_beats = int(score_result.beat_grid.pickup_beats) if score_result.beat_grid is not None else 0
    pickup_q_meta = (
        float(score_result.metadata["pickup_quarters"])
        if isinstance(score_result.metadata, dict) and "pickup_quarters" in score_result.metadata
        else None
    )

    for i, qn in enumerate(valid_notes):
        ts, qpb_i = _ts_qpb_for_measure(qn.measure)
        bpb_i = max(1, int(round(ts.quarters_per_bar / qpb_i)))
        onset_q[i] = float(qn.onset_quarter)
        dur_q[i] = max(0.0, float(qn.duration_quarter))
        pitch[i] = int(qn.pitch)
        staff[i] = 1 if int(qn.staff) == 1 else 2
        voice[i] = max(1, int(qn.voice))
        is_grace[i] = bool(qn.is_grace) or (dur_q[i] <= 0.02)
        bar_idx[i] = int(qn.measure)
        # Reconstruct exact bar start in quarter-note coordinates from `beat_in_measure`
        bar_start_q[i] = float(qn.onset_quarter) - max(0.0, float(qn.beat_in_measure)) * qpb_i
        is_pk = (int(qn.measure) == 0) and (pickup_beats > 0 or (pickup_q_meta is not None and pickup_q_meta > 0.0))
        is_pickup_bar[i] = is_pk
        if is_pk:
            pk_len = pickup_q_meta if (pickup_q_meta is not None and pickup_q_meta > 0.0) else (float(pickup_beats) * qpb_i)
            bar_len_q[i] = max(0.25, float(pk_len))
        else:
            bar_len_q[i] = max(0.25, float(ts.quarters_per_bar))
        ts_id[i] = ts_to_written_id(ts)
        bpb[i] = float(bpb_i)
        qpb[i] = qpb_i

    return _finalize_score_token_arrays(
        onset_q=onset_q,
        dur_q=dur_q,
        pitch=pitch,
        staff=staff,
        voice=voice,
        is_grace=is_grace,
        bar_idx=bar_idx,
        bar_start_q=bar_start_q,
        bar_len_q=bar_len_q,
        ts_id=ts_id,
        bpb=bpb,
        qpb=qpb,
        is_pickup_bar=is_pickup_bar,
    )


def compute_engraving_diagnostics(tokens: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute interpretable symbolic engraving quality statistics from extracted score tokens."""
    n = len(tokens["ts_id"])
    if n == 0:
        return {
            "num_notes": 0.0,
            "barline_cross_rate": 0.0,
            "short_tie_rate": 0.0,
            "impossible_span_rate": 0.0,
            "irregular_subdiv_rate": 0.0,
            "extreme_dur_rate": 0.0,
            "voice_frag_rate": 0.0,
            "downbeat_rate": 0.0,
        }
    flags = tokens["flags"]
    subdiv = tokens["onset_subdiv"]
    dur = tokens["duration_cls"]
    voice = tokens["voice_cls"]
    # Duration classes 0..3 are 64th / triplet-32nd / 32nd / triplet-16th
    extreme_dur = (dur <= 2)
    irregular_sub = (subdiv == SUBDIV_CLASS_IRREGULAR) | (subdiv == SUBDIV_CLASS_64TH)
    voice_frag = (voice >= 2)
    return {
        "num_notes": float(n),
        "barline_cross_rate": float(np.mean(flags[:, 0])),
        "short_tie_rate": float(np.mean(flags[:, 1])),
        "impossible_span_rate": float(np.mean(flags[:, 2])),
        "irregular_subdiv_rate": float(np.mean(irregular_sub)),
        "extreme_dur_rate": float(np.mean(extreme_dur)),
        "voice_frag_rate": float(np.mean(voice_frag)),
        "downbeat_rate": float(np.mean(flags[:, 3])),
    }


def slice_score_prior_window(
    tokens: Dict[str, np.ndarray],
    start: int,
    window_notes: int = SCORE_PRIOR_WINDOW_NOTES,
) -> Dict[str, np.ndarray]:
    """Slice and right-pad a single `[W]` window of score-prior tokens starting at `start`."""
    n = len(tokens["ts_id"])
    w = int(window_notes)
    end = min(n, max(start, 0) + w)
    s = max(0, min(start, n))
    length = max(0, end - s)

    out: Dict[str, np.ndarray] = {
        "ts_id": np.zeros((w,), dtype=np.int32),
        "beat_in_bar_int": np.zeros((w,), dtype=np.int32),
        "onset_subdiv": np.zeros((w,), dtype=np.int32),
        "delta_onset": np.zeros((w,), dtype=np.int32),
        "duration_cls": np.zeros((w,), dtype=np.int32),
        "staff_cls": np.zeros((w,), dtype=np.int32),
        "voice_cls": np.zeros((w,), dtype=np.int32),
        "pitch_idx": np.zeros((w,), dtype=np.int32),
        "pitch_interval": np.full((w,), 24, dtype=np.int32),
        "flags": np.zeros((w, NUM_ENGRAVING_FLAGS), dtype=np.float32),
        "cont_feats": np.zeros((w, SCORE_PRIOR_CONT_DIM), dtype=np.float32),
        "valid_mask": np.zeros((w,), dtype=np.float32),
    }
    if length > 0:
        for k in (
            "ts_id",
            "beat_in_bar_int",
            "onset_subdiv",
            "delta_onset",
            "duration_cls",
            "staff_cls",
            "voice_cls",
            "pitch_idx",
            "pitch_interval",
            "flags",
            "cont_feats",
        ):
            out[k][:length] = tokens[k][s:end]
        out["valid_mask"][:length] = 1.0
    return out


# ---------------------------------------------------------------------------
# Flax NNX Causal RoPE Transformer Score Prior (~4.1M params at default cfg)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScorePriorConfig:
    """Configuration for `ScorePriorNNX` (default ~4.1M parameters)."""

    window_notes: int = SCORE_PRIOR_WINDOW_NOTES  # 512
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 5
    ffn_mult: int = 4
    dropout_rate: float = 0.10
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"


class CausalRoPETransformerBlock(nnx.Module):
    """Pre-LayerNorm strictly causal RoPE Transformer block (BF16-safe LayerNorm in FP32)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 4,
        dropout_rate: float = 0.1,
        compute_dtype=None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = float(self.head_dim) ** -0.5
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        self.norm1 = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.qkv = nnx.Linear(d_model, 3 * d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.proj = nnx.Linear(d_model, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.attn_drop = nnx.Dropout(dropout_rate, rngs=rngs)

        self.norm2 = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff1 = nnx.Linear(d_model, d_model * ffn_mult, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff2 = nnx.Linear(d_model * ffn_mult, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff_drop = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        causal_mask: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        # x: [B, T, D], causal_mask: [B, 1, T, T] bool (True = allowed)
        b, t, _ = x.shape
        x_dt = x.dtype
        h_in = self.norm1(x).astype(x_dt)
        qkv = self.qkv(h_in).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = jnp.transpose(qkv[:, :, 0], (0, 2, 1, 3))
        k = jnp.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = jnp.transpose(qkv[:, :, 2], (0, 2, 1, 3))

        q = apply_rotate_half_rope(q, cos, sin)
        k = apply_rotate_half_rope(k, cos, sin)

        scores = jnp.einsum("bhtd,bhsd->bhts", q, k) * jnp.asarray(self.scale, dtype=x_dt)
        scores = jnp.where(causal_mask, scores, jnp.asarray(-1e4, dtype=scores.dtype))
        probs = jax.nn.softmax(scores, axis=-1)
        probs = self.attn_drop(probs, deterministic=deterministic, rngs=rngs)

        ctx = jnp.einsum("bhts,bhsd->bhtd", probs, v)
        ctx = jnp.transpose(ctx, (0, 2, 1, 3)).reshape(b, t, self.d_model)
        x = x + self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)

        h2 = self.norm2(x).astype(x_dt)
        h2 = self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs))
        return x + self.ff_drop(h2, deterministic=deterministic, rngs=rngs)


def _embed_one_hot(emb: nnx.Embed, idx: jax.Array, dtype) -> jax.Array:
    """Gather/scatter-free one-hot matmul embedding (eliminates GPU atomicAdd contention on small tables)."""
    w = emb.embedding[...].astype(dtype)
    oh = jax.nn.one_hot(idx, w.shape[0], dtype=dtype)
    return jnp.matmul(oh, w)


class ScorePriorNNX(nnx.Module):
    """Causal autoregressive symbolic sheet-music prior `log p_score(S)`."""

    def __init__(self, config: ScorePriorConfig = ScorePriorConfig(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype

        # Discrete attribute embeddings (summed + fused with continuous descriptors for prev note)
        self.ts_emb = nnx.Embed(NUM_WRITTEN_TS, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.bib_emb = nnx.Embed(NUM_BEAT_IN_BAR_CLASSES, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.subdiv_emb = nnx.Embed(NUM_SUBDIV_CLASSES, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.delta_emb = nnx.Embed(NUM_DELTA_Q_CLASSES, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.dur_emb = nnx.Embed(NUM_DURATION_CLASSES, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.staff_emb = nnx.Embed(NUM_STAFF_CLASSES, d // 4, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_emb = nnx.Embed(NUM_VOICE_CLASSES, d // 4, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.pitch_emb = nnx.Embed(NUM_PITCH_CLASSES_PIANO, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.interval_emb = nnx.Embed(NUM_PITCH_INTERVAL_CLASSES, d // 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        prev_cat_dim = (d // 2) * 6 + (d // 4) * 2 + SCORE_PRIOR_CONT_DIM
        self.prev_note_proj = nnx.Linear(prev_cat_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.bos_token = nnx.Param(jax.random.normal(rngs.params(), (1, 1, d), dtype=jnp.float32) * 0.02)
        self.in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        self.blocks = nnx.List(
            [
                CausalRoPETransformerBlock(
                    d_model=d,
                    num_heads=config.num_heads,
                    ffn_mult=config.ffn_mult,
                    dropout_rate=config.dropout_rate,
                    compute_dtype=cdtype,
                    rngs=rngs,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.out_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Factorized autoregressive output heads (small-variance init for calm max-entropy step-0 logits)
        head_init = nnx.initializers.normal(stddev=0.01)
        self.delta_onset_head = nnx.Linear(d, NUM_DELTA_Q_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.onset_subdiv_head = nnx.Linear(d, NUM_SUBDIV_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.duration_head = nnx.Linear(d, NUM_DURATION_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.staff_head = nnx.Linear(d, NUM_STAFF_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_head = nnx.Linear(d, NUM_VOICE_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.pitch_head = nnx.Linear(d, NUM_PITCH_CLASSES_PIANO, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.pitch_interval_head = nnx.Linear(d, NUM_PITCH_INTERVAL_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.beat_in_bar_head = nnx.Linear(d, NUM_BEAT_IN_BAR_CLASSES, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.flags_head = nnx.Linear(d, NUM_ENGRAVING_FLAGS, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        cos, sin = precompute_rope_cos_sin(config.window_notes, d // config.num_heads, theta=config.base_rope_theta)
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

    def __call__(
        self,
        batch: Dict[str, jax.Array],
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Strictly causal forward pass: position `t` sees `[BOS, note_0, ..., note_{t-1}]` + `TS_t`."""
        ts_id = batch["ts_id"]
        b, w = ts_id.shape
        dt = self.compute_dtype or jnp.float32

        # Embed every note token `0..W-1` via scatter-free one-hot GEMM, then shift right by 1 with learned BOS at t=0
        note_cat = jnp.concatenate(
            [
                _embed_one_hot(self.bib_emb, batch["beat_in_bar_int"], dt),
                _embed_one_hot(self.subdiv_emb, batch["onset_subdiv"], dt),
                _embed_one_hot(self.delta_emb, batch["delta_onset"], dt),
                _embed_one_hot(self.dur_emb, batch["duration_cls"], dt),
                _embed_one_hot(self.staff_emb, batch["staff_cls"], dt),
                _embed_one_hot(self.voice_emb, batch["voice_cls"], dt),
                _embed_one_hot(self.pitch_emb, batch["pitch_idx"], dt),
                _embed_one_hot(self.interval_emb, batch["pitch_interval"], dt),
                batch["cont_feats"].astype(dt),
            ],
            axis=-1,
        )
        note_emb = self.prev_note_proj(note_cat)  # [B, W, D]
        bos = jnp.broadcast_to(self.bos_token[...].astype(dt), (b, 1, self.config.d_model))
        shifted_prev = jnp.concatenate([bos, note_emb[:, :-1, :]], axis=1)  # position t sees note_{t-1}

        # Add declared TS_t so p(note_t | note_{<t}, TS_t) penalizes metre-rhythm mismatch
        h = self.in_norm(shifted_prev + _embed_one_hot(self.ts_emb, ts_id, dt)).astype(dt)

        valid_b = batch["valid_mask"] > 0.5
        tril = jnp.tril(jnp.ones((w, w), dtype=jnp.bool_))  # [W, W]
        key_ok = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), valid_b[:, 1:]], axis=1)
        causal_mask = tril[None, None, :, :] & key_ok[:, None, None, :]  # [B, 1, W, W]

        cos = self.rope_cos[...][:, :, :w, :]
        sin = self.rope_sin[...][:, :, :w, :]
        for block in self.blocks:
            h = block(h, causal_mask, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(dt) * batch["valid_mask"].astype(dt)[:, :, None]

        return {
            "delta_onset_logits": self.delta_onset_head(h),          # [B, W, 24]
            "onset_subdiv_logits": self.onset_subdiv_head(h),        # [B, W, 16]
            "duration_logits": self.duration_head(h),                # [B, W, 25]
            "staff_logits": self.staff_head(h),                      # [B, W, 2]
            "voice_logits": self.voice_head(h),                      # [B, W, 4]
            "pitch_logits": self.pitch_head(h),                      # [B, W, 88]
            "pitch_interval_logits": self.pitch_interval_head(h),    # [B, W, 49]
            "beat_in_bar_logits": self.beat_in_bar_head(h),          # [B, W, 12]
            "flags_logits": self.flags_head(h),                      # [B, W, 5]
        }


# ---------------------------------------------------------------------------
# Exact Factorized Per-Note NLL / Log-Likelihood
# ---------------------------------------------------------------------------
def _ce_per_token(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Exact token-level cross-entropy `-log p(target)` in float32, shape `[B, W]` (scatter-free)."""
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    oh = jax.nn.one_hot(targets.astype(jnp.int32), logits.shape[-1], dtype=jnp.float32)
    return -jnp.sum(oh * log_p, axis=-1)


def _bce_sum_per_token(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Exact sum of smooth independent Bernoulli NLLs `[B, W, F]` -> `[B, W]` (exact grad at logit=0)."""
    l = logits.astype(jnp.float32)
    t = targets.astype(jnp.float32)
    bce = jax.nn.softplus(l) - l * t
    return jnp.sum(bce, axis=-1)


def compute_score_prior_loss(
    outputs: Dict[str, jax.Array],
    batch: Dict[str, jax.Array],
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute exact masked factorized negative log-likelihood for `ScorePriorNNX`."""
    mask = batch["valid_mask"].astype(jnp.float32)
    denom = jnp.maximum(1.0, jnp.sum(mask))

    nll_delta = _ce_per_token(outputs["delta_onset_logits"], batch["delta_onset"])
    nll_subdiv = _ce_per_token(outputs["onset_subdiv_logits"], batch["onset_subdiv"])
    nll_dur = _ce_per_token(outputs["duration_logits"], batch["duration_cls"])
    nll_staff = _ce_per_token(outputs["staff_logits"], batch["staff_cls"])
    nll_voice = _ce_per_token(outputs["voice_logits"], batch["voice_cls"])
    nll_abs_pitch = _ce_per_token(outputs["pitch_logits"], batch["pitch_idx"])
    nll_pitch = _ce_per_token(outputs["pitch_interval_logits"], batch["pitch_interval"])
    nll_bib = _ce_per_token(outputs["beat_in_bar_logits"], batch["beat_in_bar_int"])
    nll_flags = _bce_sum_per_token(outputs["flags_logits"], batch["flags"])

    per_note_nll = (
        nll_delta + nll_subdiv + nll_dur + nll_staff + nll_voice
        + nll_abs_pitch + nll_pitch + nll_bib + nll_flags
    )
    total_loss = jnp.sum(per_note_nll * mask) / denom

    metrics = {
        "total": total_loss,
        "delta_onset": jnp.sum(nll_delta * mask) / denom,
        "onset_subdiv": jnp.sum(nll_subdiv * mask) / denom,
        "duration": jnp.sum(nll_dur * mask) / denom,
        "staff": jnp.sum(nll_staff * mask) / denom,
        "voice": jnp.sum(nll_voice * mask) / denom,
        "pitch": jnp.sum(nll_abs_pitch * mask) / denom,
        "pitch_interval": jnp.sum(nll_pitch * mask) / denom,
        "beat_in_bar": jnp.sum(nll_bib * mask) / denom,
        "flags": jnp.sum(nll_flags * mask) / denom,
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Checkpoint Save / Load
# ---------------------------------------------------------------------------
def save_score_prior_checkpoint(
    path: Path,
    model: ScorePriorNNX,
    config: ScorePriorConfig,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    export_cfg = ScorePriorConfig(
        window_notes=config.window_notes,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ffn_mult=config.ffn_mult,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra or {}}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_score_prior_checkpoint(path: Path) -> Tuple[ScorePriorNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in ScorePriorConfig.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = ScorePriorConfig(**raw_cfg)
    model = ScorePriorNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


# ---------------------------------------------------------------------------
# Exact Piece-Level Scoring API (`score_log_prob`)
# ---------------------------------------------------------------------------
def score_tokens_log_prob(
    model: ScorePriorNNX,
    tokens: Dict[str, np.ndarray],
    *,
    batch_size: int = 8,
    engraving_penalty_weight: float = 0.0,
) -> Dict[str, object]:
    """Evaluate exact per-note and per-bar `log p_score(S)` on extracted score tokens.

    For pieces longer than `window_notes`, slides overlapping windows (`stride = window_notes // 2`)
    so every note after the first window is scored with at least `window_notes // 2` notes of
    preceding causal context.
    """
    n = len(tokens["ts_id"])
    engraving = compute_engraving_diagnostics(tokens)
    if n == 0:
        return {
            "total_log_p": -1e3,
            "mean_log_p_per_note": -1e3,
            "mean_nll_per_note": 1e3,
            "per_note_log_p": np.zeros((0,), dtype=np.float64),
            "per_bar_log_p": {},
            "per_bar_nll": {},
            "component_nll": {},
            "engraving_stats": engraving,
            "num_notes": 0,
        }

    w = int(model.config.window_notes)
    stride = max(1, w // 2)
    starts: List[int] = [0]
    while starts[-1] + w < n:
        starts.append(starts[-1] + stride)

    # Slice all windows and run batched forward passes
    win_dicts = [slice_score_prior_window(tokens, s, window_notes=w) for s in starts]
    per_note_nll = np.zeros((n,), dtype=np.float64)
    comp_names = (
        "delta_onset",
        "onset_subdiv",
        "duration",
        "staff",
        "voice",
        "pitch",
        "pitch_interval",
        "beat_in_bar",
        "flags",
    )
    comp_per_note = {c: np.zeros((n,), dtype=np.float64) for c in comp_names}
    filled = np.zeros((n,), dtype=bool)

    bs = max(1, int(batch_size))
    for b0 in range(0, len(win_dicts), bs):
        chunk = win_dicts[b0 : b0 + bs]
        batch_jax = {
            k: jnp.asarray(np.stack([wd[k] for wd in chunk], axis=0))
            for k in chunk[0].keys()
        }
        outs = model(batch_jax, deterministic=True)

        c_nlls = {
            "delta_onset": np.asarray(_ce_per_token(outs["delta_onset_logits"], batch_jax["delta_onset"]), dtype=np.float64),
            "onset_subdiv": np.asarray(_ce_per_token(outs["onset_subdiv_logits"], batch_jax["onset_subdiv"]), dtype=np.float64),
            "duration": np.asarray(_ce_per_token(outs["duration_logits"], batch_jax["duration_cls"]), dtype=np.float64),
            "staff": np.asarray(_ce_per_token(outs["staff_logits"], batch_jax["staff_cls"]), dtype=np.float64),
            "voice": np.asarray(_ce_per_token(outs["voice_logits"], batch_jax["voice_cls"]), dtype=np.float64),
            "pitch": np.asarray(_ce_per_token(outs["pitch_logits"], batch_jax["pitch_idx"]), dtype=np.float64),
            "pitch_interval": np.asarray(_ce_per_token(outs["pitch_interval_logits"], batch_jax["pitch_interval"]), dtype=np.float64),
            "beat_in_bar": np.asarray(_ce_per_token(outs["beat_in_bar_logits"], batch_jax["beat_in_bar_int"]), dtype=np.float64),
            "flags": np.asarray(_bce_sum_per_token(outs["flags_logits"], batch_jax["flags"]), dtype=np.float64),
        }

        for ci, s_idx in enumerate(starts[b0 : b0 + bs]):
            valid_len = min(w, n - s_idx)
            # First window scores from local index 0; subsequent windows score the fresh suffix
            # `[w - stride, valid_len)` which enjoys full `w - stride` preceding context!
            loc_start = 0 if (b0 + ci == 0) else min(valid_len, w - stride)
            for loc in range(loc_start, valid_len):
                g_i = s_idx + loc
                if filled[g_i]:
                    continue
                tot_i = 0.0
                for c in comp_names:
                    v = float(c_nlls[c][ci, loc])
                    comp_per_note[c][g_i] = v
                    tot_i += v
                per_note_nll[g_i] = tot_i
                filled[g_i] = True

    # Optional explicit engraving-prior augmentation (zero by default -> pure exact LM log-prob)
    if engraving_penalty_weight > 0.0:
        flags = tokens["flags"]
        subdiv = tokens["onset_subdiv"]
        dur = tokens["duration_cls"]
        voice = tokens["voice_cls"]
        struct_pen = (
            1.2 * flags[:, 0]                                         # barline crossing
            + 2.5 * flags[:, 1]                                       # short barline tie / 64th clutter
            + 3.0 * flags[:, 2]                                       # impossible hand span
            + 2.0 * ((subdiv == SUBDIV_CLASS_IRREGULAR) | (subdiv == SUBDIV_CLASS_64TH)).astype(np.float64)
            + 1.0 * (dur <= 2).astype(np.float64)                     # extreme 32nd/64th duration clutter
            + 0.8 * (voice >= 2).astype(np.float64)                   # fragmented voices (voice 3+)
        )
        per_note_nll = per_note_nll + float(engraving_penalty_weight) * struct_pen

    per_note_log_p = -per_note_nll
    total_log_p = float(np.sum(per_note_log_p))
    mean_log_p = float(np.mean(per_note_log_p))

    bar_ids = tokens["bar_idx"]
    per_bar_log_p: Dict[int, float] = {}
    per_bar_nll: Dict[int, float] = {}
    for b_id in np.unique(bar_ids):
        m = bar_ids == b_id
        blp = float(np.mean(per_note_log_p[m]))
        per_bar_log_p[int(b_id)] = blp
        per_bar_nll[int(b_id)] = -blp

    component_nll = {c: float(np.mean(comp_per_note[c])) for c in comp_names}
    return {
        "total_log_p": total_log_p,
        "mean_log_p_per_note": mean_log_p,
        "mean_nll_per_note": -mean_log_p,
        "per_note_log_p": per_note_log_p,
        "per_bar_log_p": per_bar_log_p,
        "per_bar_nll": per_bar_nll,
        "component_nll": component_nll,
        "engraving_stats": engraving,
        "num_notes": int(n),
    }


def score_log_prob(
    model: ScorePriorNNX,
    score_result: ScoreResult,
    *,
    batch_size: int = 8,
    engraving_penalty_weight: float = 0.0,
) -> Dict[str, object]:
    """Compute exact per-note and per-bar `log p_score(S)` for a decoded `ScoreResult`."""
    tokens = extract_score_tokens_from_score_result(score_result)
    return score_tokens_log_prob(
        model,
        tokens,
        batch_size=batch_size,
        engraving_penalty_weight=engraving_penalty_weight,
    )


def score_bars_notes_log_prob(
    model: ScorePriorNNX,
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    *,
    batch_size: int = 8,
    engraving_penalty_weight: float = 0.0,
) -> Dict[str, object]:
    """Compute exact per-note and per-bar `log p_score(S)` directly on `(bars, score_notes)`."""
    tokens = extract_score_tokens_from_bars_notes(bars, score_notes)
    return score_tokens_log_prob(
        model,
        tokens,
        batch_size=batch_size,
        engraving_penalty_weight=engraving_penalty_weight,
    )

"""Beat-Synchronous Global Metre, Phase & Written-Scale Transformer (~0.68M params).

Operates directly at the beat level (`static [B, 1024, 48]`, covering an entire 8-15 minute
piano piece in a single Core ML / ANE pass!) to resolve whole-piece ambiguities that 30 s
local frame windows struggle with:
  - Global downbeat phase (`downbeat_logits [B, 1024]`)
  - Whole-piece bar grouping (`grouping_logits [B, 1024, 10]`: `2-sim` vs `4-sim`, `3-sim` vs `2-cmp`)
  - Note-density-aware written time signature (`written_ts_logits [B, 1024, 18]`: `2/2` vs `2/4`, `3/8` vs `3/4`, `12/16` vs `12/8`)
  - Beat-level tempo-octave verification (`octave_logits [B, 1024, 3]`: `0.5x / 1x / 2x`)

Usage (GPU training ~2-3 min):
    python -m scorer.m2.beat_metre_nnx --train \
        --manifest scorer/results/m2/asap_splits_manifest.json \
        --asap-dir ./datasets/asap-dataset \
        --maestro-dir ./datasets/maestro-v3.0.0 \
        --pdmx-dir scorer/results/m2/pdmx_clean \
        --output-dir scorer/results/m2/beat_metre_run
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from ..types import NoteEvent, PedalInterval, TimeSignature
from .beatgrid_v2 import BeatGridV2, MetreSegment
from .model1_nnx import (
    CoreMLTransformerBlock,
    build_muon_optimizer,
    count_parameters,
    precompute_rope_cos_sin,
    resolve_jnp_dtype,
)
from .vocab import (
    BM_FEATURE_DIM,
    BM_MAX_BEATS,
    FRAME_RATE_HZ,
    M1_STRIDE,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_BEATS_PER_BAR,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
    written_ts_quarters_per_beat,
)

# Active pulse groupings explored in bar-phase Viterbi (covers >99% of piano repertoire)
BM_DP_GROUPINGS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7)

# Precomputed denominator buckets over the 18 written TS classes for compact M1 summary features:
# bucket 0 = denom 2 (2/2, 3/2, 4/2), bucket 1 = denom 4 (4/4, 3/4, 2/4, 6/4, 5/4), bucket 2 = denom 8/16
_WTS_DENOM_BUCKETS: Tuple[Tuple[int, ...], ...] = (
    tuple(i for i, lbl in enumerate(WRITTEN_TS_NAMES) if lbl.endswith("/2")),
    tuple(i for i, lbl in enumerate(WRITTEN_TS_NAMES) if lbl.endswith("/4")),
    tuple(i for i, lbl in enumerate(WRITTEN_TS_NAMES) if lbl.endswith("/8") or lbl.endswith("/16")),
)

OCTAVE_HALF: int = 0   # Beats are 0.5x too slow (missing every other beat)
OCTAVE_ONE: int = 1    # Correct 1.0x metrical beat level
OCTAVE_DOUBLE: int = 2 # Beats are 2.0x too fast (tracking subdivisions)


@dataclass(frozen=True)
class BeatMetreConfig:
    max_beats: int = BM_MAX_BEATS       # 1024
    feature_dim: int = BM_FEATURE_DIM   # 48
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    ffn_mult: int = 3
    dropout_rate: float = 0.15
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"


class BeatMetreTransformerNNX(nnx.Module):
    """Static-shape Core ML–safe 4-layer RoPE Beat-Synchronous Transformer (~0.68M params)."""

    def __init__(self, config: BeatMetreConfig = BeatMetreConfig(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype

        self.in_proj = nnx.Linear(config.feature_dim, d, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.in_mlp = nnx.Linear(d, d, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        self.blocks = nnx.List(
            [
                CoreMLTransformerBlock(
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

        self.downbeat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.grouping_head = nnx.Linear(d, NUM_PULSE_GROUPINGS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.written_ts_head = nnx.Linear(d, NUM_WRITTEN_TS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.octave_head = nnx.Linear(d, 3, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        cos, sin = precompute_rope_cos_sin(
            config.max_beats, d // config.num_heads, theta=config.base_rope_theta
        )
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

    def __call__(
        self,
        x_beats: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Forward pass.

        Args:
            x_beats: `[B, 1024, 48]` beat-synchronous symbolic + optional Model 1 feature tensor.
            valid_mask: `[B, 1024]` float/bool validity mask (`1` valid beat, `0` pad).
        """
        b = x_beats.shape[0]
        dt = x_beats.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(dt)
        x = jnp.where(mask_b[:, :, None], x_beats, jnp.zeros_like(x_beats))

        # Guarantee at least one True key per row for NaN-free softmax on empty inputs (zero scatter ops)
        has_any = jnp.any(mask_b, axis=1, keepdims=True)
        m0_safe = jnp.where(has_any, mask_b[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        mask_safe = jnp.concatenate([m0_safe, mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x)).astype(dt))
        h = self.in_mlp(h)
        h = jnp.where(mask_b[:, :, None], h, jnp.zeros_like(h))

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(dt) * mask_f[:, :, None]
        return {
            "downbeat_logits": self.downbeat_head(h)[..., 0],     # [B, 1024]
            "grouping_logits": self.grouping_head(h),             # [B, 1024, 10]
            "written_ts_logits": self.written_ts_head(h),         # [B, 1024, 18]
            "octave_logits": self.octave_head(h),                 # [B, 1024, 3]
        }


# ---------------------------------------------------------------------------
# Beat-Synchronous Feature Extraction (`notes, pedals, beats_sec, m1_preds -> [N, 48]`)
# ---------------------------------------------------------------------------
def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(1e-12, np.sum(e, axis=-1, keepdims=True))).astype(np.float32)


def extract_beat_sync_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Extract `[N_beats, 48]` beat-synchronous symbolic & Model-1 summary features.

    Channels (`48` total):
      - `0..3`  : log2(IBI/0.625), log2(IBI_i/IBI_{i-1}), log2(IBI_{i+1}/IBI_i), log2(IBI_i/med_IBI)
      - `4..7`  : total note count, bass (<55), mid (55..71), treble (>=72) counts in beat
      - `8..10` : bass onset velocity near beat, max onset velocity near beat, chord multiplicity
      - `11..13`: min-IOI / IBI ratio, median-IOI / IBI ratio, max note duration / IBI ratio
      - `14..17`: binary sub-beat onset density histogram `[0, 1/4, 1/2, 3/4]`
      - `18..20`: ternary sub-beat onset density histogram `[0, 1/3, 2/3]`
      - `21`    : binary-vs-ternary sub-beat contrast score
      - `22..23`: sustain pedal reset count near beat, pedal held fraction over beat
      - `24..29`: beat-to-beat 12-dim chroma cosine similarity at lags `1, 2, 3, 4, 6, 8`
      - `30..31`: bass root-class change flag, lowest pitch normalized
      - `32`    : `has_m1_preds` availability flag (`1.0` if `m1_preds` provided else `0.0`)
      - `33..34`: M1 pooled `(downbeat_prob, beat_prob)` around beat
      - `35..44`: M1 pooled `grouping_probs[10]`
      - `45..47`: M1 pooled `written_ts` denominator summary (`denom=2`, `denom=4`, `denom=8/16`)
    """
    n_b = len(beats_sec)
    feats = np.zeros((n_b, BM_FEATURE_DIM), dtype=np.float32)
    if n_b == 0:
        return feats

    b_arr = np.asarray(beats_sec, dtype=np.float64)
    if n_b >= 2:
        raw_ibis = np.maximum(0.08, np.diff(b_arr))
        ibis = np.concatenate((raw_ibis, [raw_ibis[-1]]))
        prev_ibis = np.concatenate(([raw_ibis[0]], raw_ibis))
        next_ibis = np.concatenate((ibis[1:], [ibis[-1]]))
    else:
        ibis = np.array([0.5], dtype=np.float64)
        prev_ibis = ibis
        next_ibis = ibis

    med_ibi = max(0.08, float(np.median(ibis)))
    feats[:, 0] = np.clip(np.log2(ibis / 0.625) / 2.5, -1.2, 1.2).astype(np.float32)
    feats[:, 1] = np.clip(np.log2(ibis / prev_ibis) / 1.5, -1.2, 1.2).astype(np.float32)
    feats[:, 2] = np.clip(np.log2(next_ibis / ibis) / 1.5, -1.2, 1.2).astype(np.float32)
    feats[:, 3] = np.clip(np.log2(ibis / med_ibi) / 1.5, -1.2, 1.2).astype(np.float32)

    # Sort valid notes once for O(N + B) beat-window slicing via searchsorted
    valid_notes = [n for n in notes if math.isfinite(n.onset_sec)]
    chroma = np.zeros((n_b, 12), dtype=np.float64)
    bass_root_pc = np.full(n_b, -1, dtype=np.int32)

    if valid_notes:
        on_arr = np.fromiter((n.onset_sec for n in valid_notes), dtype=np.float64, count=len(valid_notes))
        off_arr = np.fromiter(
            (n.offset_sec if math.isfinite(n.offset_sec) else (n.onset_sec + 0.1) for n in valid_notes),
            dtype=np.float64,
            count=len(valid_notes),
        )
        pit_arr = np.fromiter((n.pitch for n in valid_notes), dtype=np.int32, count=len(valid_notes))
        vel_arr = np.clip(
            np.fromiter((n.velocity for n in valid_notes), dtype=np.float64, count=len(valid_notes)),
            1.0,
            127.0,
        ) / 127.0
        order = np.argsort(on_arr, kind="mergesort")
        on_s = on_arr[order]
        dur_s = np.maximum(0.02, off_arr[order] - on_s)
        pit_s = pit_arr[order]
        vel_s = vel_arr[order]

        # Precompute beat interval bounds [b_i - 0.08*ibi, b_i + 0.92*ibi)
        win_lo = b_arr - 0.08 * ibis
        win_hi = b_arr + 0.92 * ibis
        idx_lo = np.searchsorted(on_s, win_lo, side="left")
        idx_hi = np.searchsorted(on_s, win_hi, side="left")

        bin_centers = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
        ter_centers = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)

        for i in range(n_b):
            lo = int(idx_lo[i])
            hi = int(idx_hi[i])
            ibi_i = float(ibis[i])
            bt_i = float(b_arr[i])
            if hi <= lo:
                feats[i, 31] = 0.5
                continue

            seg_on = on_s[lo:hi]
            seg_dur = dur_s[lo:hi]
            seg_pit = pit_s[lo:hi]
            seg_vel = vel_s[lo:hi]
            cnt = hi - lo

            bass_m = seg_pit < 55
            mid_m = (seg_pit >= 55) & (seg_pit < 72)
            treb_m = seg_pit >= 72
            feats[i, 4] = math.log1p(cnt) / 3.0
            feats[i, 5] = math.log1p(int(np.count_nonzero(bass_m))) / 2.5
            feats[i, 6] = math.log1p(int(np.count_nonzero(mid_m))) / 2.5
            feats[i, 7] = math.log1p(int(np.count_nonzero(treb_m))) / 2.5

            near_tol = max(0.04, 0.15 * ibi_i)
            near_m = np.abs(seg_on - bt_i) <= near_tol
            if np.any(near_m):
                feats[i, 9] = float(np.max(seg_vel[near_m]))
                near_bass = near_m & bass_m
                if np.any(near_bass):
                    feats[i, 8] = float(np.max(seg_vel[near_bass]))
            chord_m = np.abs(seg_on - bt_i) <= 0.045
            feats[i, 10] = math.log1p(int(np.count_nonzero(chord_m))) / 2.5

            # Distinct onset times inside beat for min-IOI/IBI and median-IOI/IBI (key 2/2 vs 2/4 & 6/8 vs 3/4 cue!)
            if cnt >= 2:
                diffs = np.diff(seg_on)
                distinct_iois = diffs[diffs > 0.032]
            else:
                distinct_iois = np.empty((0,), dtype=np.float64)

            if distinct_iois.size > 0:
                min_ioi = float(np.min(distinct_iois))
                med_ioi = float(np.median(distinct_iois))
                feats[i, 11] = float(np.clip(math.log2(max(0.04, min_ioi / ibi_i)) / 3.0, -1.5, 0.5))
                feats[i, 12] = float(np.clip(math.log2(max(0.04, med_ioi / ibi_i)) / 3.0, -1.5, 0.5))
            else:
                # Single onset group in beat -> IOI >= 1 beat
                feats[i, 11] = 0.0
                feats[i, 12] = 0.0

            feats[i, 13] = float(np.clip(math.log2(max(0.08, float(np.max(seg_dur)) / ibi_i)) / 3.0, -1.0, 1.5))

            # Sub-beat fractional phase histograms (binary [0, 1/4, 1/2, 3/4] vs ternary [0, 1/3, 2/3])
            frac = np.mod((seg_on - bt_i) / ibi_i, 1.0)
            # Deduplicate chords before binning so a 4-note chord at beat 0 doesn't overwhelm subdivisions
            grp_s = np.concatenate(([0], np.nonzero(np.diff(seg_on) > 0.030)[0] + 1))
            g_frac = frac[grp_s]
            g_w = np.maximum.reduceat(seg_vel, grp_s)
            w_tot = max(1e-4, float(np.sum(g_w)))

            # Circular distance on [0, 1)
            d_bin = np.abs(g_frac[:, None] - bin_centers[None, :])
            d_bin = np.minimum(d_bin, 1.0 - d_bin)
            h_bin = np.sum(np.exp(-0.5 * (d_bin / 0.065) ** 2) * g_w[:, None], axis=0) / w_tot

            d_ter = np.abs(g_frac[:, None] - ter_centers[None, :])
            d_ter = np.minimum(d_ter, 1.0 - d_ter)
            h_ter = np.sum(np.exp(-0.5 * (d_ter / 0.065) ** 2) * g_w[:, None], axis=0) / w_tot

            feats[i, 14:18] = np.clip(h_bin, 0.0, 1.0).astype(np.float32)
            feats[i, 18:21] = np.clip(h_ter, 0.0, 1.0).astype(np.float32)
            # Off-beat binary (1/4, 1/2, 3/4) minus off-beat ternary (1/3, 2/3)
            feats[i, 21] = float(np.clip((h_bin[1] + h_bin[2] + h_bin[3]) - (h_ter[1] + h_ter[2]), -1.0, 1.0))

            # Chroma accumulation weighted by velocity * sqrt(duration/ibi) + lowest pitch & bass root PC
            pcs = seg_pit % 12
            cw = seg_vel * np.clip(np.sqrt(seg_dur / ibi_i), 0.3, 2.0)
            np.add.at(chroma[i], pcs, cw)
            min_p = int(np.min(seg_pit))
            feats[i, 31] = float(np.clip((min_p - 21.0) / 87.0, 0.0, 1.0))
            if np.any(bass_m):
                bass_root_pc[i] = int(np.min(seg_pit[bass_m])) % 12

    # Sustain pedal resets & held fraction per beat (channels 22..23)
    if pedals:
        valid_p = [p for p in pedals if math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec) and p.offset_sec > p.onset_sec]
        if valid_p:
            p_on = np.array([p.onset_sec for p in valid_p], dtype=np.float64)
            p_off = np.array([p.offset_sec for p in valid_p], dtype=np.float64)
            for i in range(n_b):
                bt_i = float(b_arr[i])
                ibi_i = float(ibis[i])
                tol = max(0.05, 0.20 * ibi_i)
                resets = int(np.count_nonzero(np.abs(p_on - bt_i) <= tol)) + int(
                    np.count_nonzero(np.abs(p_off - bt_i) <= tol)
                )
                feats[i, 22] = min(1.0, float(resets) / 2.0)
                ov = np.maximum(0.0, np.minimum(bt_i + ibi_i, p_off) - np.maximum(bt_i, p_on))
                feats[i, 23] = float(min(1.0, float(np.sum(ov)) / max(1e-4, ibi_i)))

    # Beat-to-beat chroma cosine similarity at lags 1, 2, 3, 4, 6, 8 (channels 24..29)
    cnorm = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma_u = np.where(cnorm > 1e-4, chroma / np.maximum(1e-4, cnorm), 0.0)
    idx_b = np.arange(n_b)
    for ch_off, lag in enumerate((1, 2, 3, 4, 6, 8)):
        if lag >= n_b:
            continue
        sim_sum = np.zeros(n_b, dtype=np.float64)
        sim_cnt = np.zeros(n_b, dtype=np.float64)
        dot = np.sum(chroma_u[lag:] * chroma_u[:-lag], axis=1)
        sim_sum[lag:] += dot
        sim_cnt[lag:] += 1.0
        sim_sum[:-lag] += dot
        sim_cnt[:-lag] += 1.0
        feats[:, 24 + ch_off] = np.where(sim_cnt > 0.0, sim_sum / np.maximum(1.0, sim_cnt), 0.0).astype(np.float32)

    # Bass root-class change flag (channel 30)
    last_root = -1
    for i in range(n_b):
        if bass_root_pc[i] >= 0:
            if last_root < 0 or bass_root_pc[i] != last_root:
                feats[i, 30] = 1.0
            last_root = int(bass_root_pc[i])

    # Optional Model 1 pooled summary features (channels 32..47)
    if m1_preds is not None:
        feats[:, 32] = 1.0
        ev_p = m1_preds.get("event_probs")
        if ev_p is not None and len(ev_p) > 0:
            n_f = len(ev_p)
            f_idx = np.clip(np.rint(b_arr * FRAME_RATE_HZ).astype(np.int32), 0, n_f - 1)
            for i in range(n_b):
                c = int(f_idx[i])
                lo = max(0, c - 2)
                hi = min(n_f, c + 3)
                feats[i, 33] = float(np.max(ev_p[lo:hi, 2]))
                feats[i, 34] = float(np.max(ev_p[lo:hi, 1] + ev_p[lo:hi, 2]))

        grp_lg = m1_preds.get("grouping_logits")
        if grp_lg is not None and len(grp_lg) > 0:
            grp_p = _softmax_np(grp_lg)
            n_t = len(grp_p)
            for i in range(n_b):
                t_lo = max(0, min(n_t - 1, int(math.floor(b_arr[i] * FRAME_RATE_HZ / M1_STRIDE))))
                t_hi = max(t_lo + 1, min(n_t, int(math.ceil((b_arr[i] + ibis[i]) * FRAME_RATE_HZ / M1_STRIDE))))
                feats[i, 35:45] = np.mean(grp_p[t_lo:t_hi], axis=0)

        wts_lg = m1_preds.get("written_ts_logits")
        if wts_lg is not None and len(wts_lg) > 0:
            wts_p = _softmax_np(wts_lg)
            n_t = len(wts_p)
            n_c = wts_p.shape[-1]
            for i in range(n_b):
                t_lo = max(0, min(n_t - 1, int(math.floor(b_arr[i] * FRAME_RATE_HZ / M1_STRIDE))))
                t_hi = max(t_lo + 1, min(n_t, int(math.ceil((b_arr[i] + ibis[i]) * FRAME_RATE_HZ / M1_STRIDE))))
                mp = np.mean(wts_p[t_lo:t_hi], axis=0)
                for b_i, bucket in enumerate(_WTS_DENOM_BUCKETS):
                    valid_ids = [idx for idx in bucket if idx < n_c]
                    feats[i, 45 + b_i] = float(np.sum(mp[valid_ids])) if valid_ids else 0.0

    return feats


# ---------------------------------------------------------------------------
# Inference & Bar-Phase Viterbi Refinement
# ---------------------------------------------------------------------------
@nnx.jit
def _predict_batch_beat_metre(
    model: BeatMetreTransformerNNX,
    x_beats: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return model(x_beats.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def predict_beat_metre(
    model: BeatMetreTransformerNNX,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    *,
    batch_size: int = 4,
) -> Dict[str, np.ndarray]:
    """Run BeatMetreTransformerNNX over a full beat sequence (single pass <=1024 beats, Hann stitch if longer)."""
    n_b = len(beats_sec)
    if n_b == 0:
        return {
            "downbeat_logits": np.zeros((0,), dtype=np.float32),
            "downbeat_probs": np.zeros((0,), dtype=np.float32),
            "grouping_logits": np.zeros((0, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "grouping_probs": np.zeros((0, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((0, NUM_WRITTEN_TS), dtype=np.float32),
            "written_ts_probs": np.zeros((0, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_logits": np.zeros((0, 3), dtype=np.float32),
            "octave_probs": np.zeros((0, 3), dtype=np.float32),
        }

    feats = extract_beat_sync_features(notes, pedals, beats_sec, m1_preds=m1_preds)
    max_b = int(model.config.max_beats)
    hop = max(1, max_b // 2)

    if n_b <= max_b:
        starts = [0]
    else:
        starts = list(range(0, max(1, n_b - max_b + 1), hop))
        if starts[-1] + max_b < n_b:
            starts.append(max(0, n_b - max_b))

    hann = np.maximum(0.05, np.hanning(max_b).astype(np.float64))
    acc_db = np.zeros((n_b,), dtype=np.float64)
    acc_grp = np.zeros((n_b, NUM_PULSE_GROUPINGS), dtype=np.float64)
    acc_wts = np.zeros((n_b, NUM_WRITTEN_TS), dtype=np.float64)
    acc_oct = np.zeros((n_b, 3), dtype=np.float64)
    acc_w = np.zeros((n_b,), dtype=np.float64)

    for b_start in range(0, len(starts), batch_size):
        chunk = starts[b_start : b_start + batch_size]
        real_n = len(chunk)
        xs, ms = [], []
        for s in chunk:
            e = min(n_b, s + max_b)
            ln = e - s
            xw = np.zeros((max_b, BM_FEATURE_DIM), dtype=np.float32)
            mw = np.zeros((max_b,), dtype=np.float32)
            xw[:ln] = feats[s:e]
            mw[:ln] = 1.0
            xs.append(xw)
            ms.append(mw)
        while len(xs) < batch_size:
            xs.append(xs[-1])
            ms.append(ms[-1])
        out = _predict_batch_beat_metre(model, jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ms)))
        db_np = np.asarray(out["downbeat_logits"][:real_n], dtype=np.float64)
        grp_np = np.asarray(out["grouping_logits"][:real_n], dtype=np.float64)
        wts_np = np.asarray(out["written_ts_logits"][:real_n], dtype=np.float64)
        oct_np = np.asarray(out["octave_logits"][:real_n], dtype=np.float64)

        for i, s in enumerate(chunk):
            ln = min(max_b, n_b - s)
            w = np.ones((ln,), dtype=np.float64) if len(starts) == 1 else hann[:ln].copy()
            if s == 0:
                w = np.maximum(w, 0.5)
            if s + ln >= n_b:
                w = np.maximum(w, 0.5)
            acc_db[s : s + ln] += db_np[i, :ln] * w
            acc_grp[s : s + ln] += grp_np[i, :ln] * w[:, None]
            acc_wts[s : s + ln] += wts_np[i, :ln] * w[:, None]
            acc_oct[s : s + ln] += oct_np[i, :ln] * w[:, None]
            acc_w[s : s + ln] += w

    w_safe = np.maximum(acc_w, 1e-6)
    db_lg = (acc_db / w_safe).astype(np.float32)
    grp_lg = (acc_grp / w_safe[:, None]).astype(np.float32)
    wts_lg = (acc_wts / w_safe[:, None]).astype(np.float32)
    oct_lg = (acc_oct / w_safe[:, None]).astype(np.float32)

    db_p = (1.0 / (1.0 + np.exp(-np.clip(db_lg.astype(np.float64), -30.0, 30.0)))).astype(np.float32)
    return {
        "downbeat_logits": db_lg,
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg,
        "grouping_probs": _softmax_np(grp_lg),
        "written_ts_logits": wts_lg,
        "written_ts_probs": _softmax_np(wts_lg),
        "octave_logits": oct_lg,
        "octave_probs": _softmax_np(oct_lg),
    }


def refine_grid_with_beat_metre(
    grid: BeatGridV2,
    bm_preds: Dict[str, np.ndarray],
    *,
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    metre_change_cost: float = 35.0,
    written_ts_change_cost: float = 18.0,
    grouping_weight: float = 1.0,
    downbeat_weight: float = 1.2,
    bm_wts_weight: float = 0.75,
) -> BeatGridV2:
    """Refine a candidate `BeatGridV2`'s bar phase, pulse grouping & written TS via exact bar-phase Viterbi."""
    beats_sec = list(grid.beats_sec)
    n_b = len(beats_sec)
    if n_b < 2 or len(bm_preds.get("downbeat_logits", ())) != n_b:
        return grid

    db_p = np.clip(bm_preds["downbeat_probs"].astype(np.float64), 1e-5, 1.0 - 1e-5)
    log_db = np.log(db_p)
    log_not_db = np.log(1.0 - db_p)

    grp_lg = bm_preds["grouping_logits"].astype(np.float64)
    grp_lg = grp_lg - np.max(grp_lg, axis=-1, keepdims=True)
    grp_lp = grp_lg - np.log(np.sum(np.exp(grp_lg), axis=-1, keepdims=True))

    # Build flat state list: (g_id, phase) for g_id in BM_DP_GROUPINGS, phase in 0..B_g-1
    states: List[Tuple[int, int]] = []
    state_to_idx: Dict[Tuple[int, int], int] = {}
    end_of_bar_states: List[int] = []
    for g_id in BM_DP_GROUPINGS:
        bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id]
        for ph in range(bpb):
            s_idx = len(states)
            states.append((g_id, ph))
            state_to_idx[(g_id, ph)] = s_idx
            if ph == bpb - 1:
                end_of_bar_states.append(s_idx)

    n_s = len(states)
    dp = np.full((n_b, n_s), -1e18, dtype=np.float64)
    bp = np.zeros((n_b, n_s), dtype=np.int32)

    # Beat 0 initialization (allow starting on any phase to accommodate pickup bars!)
    for s_idx, (g_id, ph) in enumerate(states):
        em = grouping_weight * grp_lp[0, g_id] + downbeat_weight * (log_db[0] if ph == 0 else log_not_db[0])
        dp[0, s_idx] = em

    # Exact bar-phase Viterbi DP
    for i in range(1, n_b):
        # Best end-of-bar score for metre transitions into any downbeat (ph == 0)
        best_eob_sc = -1e18
        best_eob_s = 0
        for ps in end_of_bar_states:
            if dp[i - 1, ps] > best_eob_sc:
                best_eob_sc = dp[i - 1, ps]
                best_eob_s = ps

        for s_idx, (g_id, ph) in enumerate(states):
            bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id]
            em = grouping_weight * grp_lp[i, g_id] + downbeat_weight * (log_db[i] if ph == 0 else log_not_db[i])
            prev_same = state_to_idx[(g_id, (ph - 1) % bpb)]
            best_prev_sc = dp[i - 1, prev_same]
            best_prev = prev_same
            if ph == 0:
                cand_chg = best_eob_sc - metre_change_cost
                if cand_chg > best_prev_sc:
                    best_prev_sc = cand_chg
                    best_prev = best_eob_s
            dp[i, s_idx] = best_prev_sc + em
            bp[i, s_idx] = best_prev

    path = [0] * n_b
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n_b - 2, -1, -1):
        path[i] = int(bp[i + 1, path[i + 1]])

    downbeat_indices: List[int] = []
    bar_groupings: List[int] = []
    for i, s_idx in enumerate(path):
        g_id, ph = states[s_idx]
        if ph == 0:
            downbeat_indices.append(i)
            bar_groupings.append(g_id)
    if not downbeat_indices:
        downbeat_indices = [0]
        bar_groupings = [states[path[0]][0]]

    # Bar-level written TS Viterbi over compatible written signatures per contiguous grouping run
    wts_lg = bm_preds["written_ts_logits"].astype(np.float64)
    wts_lg = wts_lg - np.max(wts_lg, axis=-1, keepdims=True)
    bm_wts_lp = wts_lg - np.log(np.sum(np.exp(wts_lg), axis=-1, keepdims=True))

    m1_wts_lp: Optional[np.ndarray] = None
    if m1_preds is not None and "written_ts_logits" in m1_preds and len(m1_preds["written_ts_logits"]) > 0:
        mw = m1_preds["written_ts_logits"].astype(np.float64)
        mw = mw - np.max(mw, axis=-1, keepdims=True)
        m1_wts_lp = mw - np.log(np.sum(np.exp(mw), axis=-1, keepdims=True))

    num_bars = len(downbeat_indices)
    raw_runs: List[Tuple[int, int, int]] = []
    cur_g = bar_groupings[0]
    cur_s = 0
    for b in range(1, num_bars):
        if bar_groupings[b] != cur_g:
            raw_runs.append((cur_s, b, cur_g))
            cur_s = b
            cur_g = bar_groupings[b]
    raw_runs.append((cur_s, num_bars, cur_g))

    segments: List[MetreSegment] = []
    for s_bar, e_bar, g_id in raw_runs:
        compat = compatible_written_ts_ids(g_id)
        if len(compat) == 1:
            w_id = compat[0]
            segments.append(
                MetreSegment(
                    start_bar=s_bar,
                    end_bar=e_bar,
                    pulse_grouping_id=g_id,
                    written_ts_id=w_id,
                    quarters_per_beat=written_ts_quarters_per_beat(w_id, g_id),
                    runner_up_ts_id=None,
                    ts_margin=10.0,
                )
            )
            continue

        n_run = e_bar - s_bar
        n_c = len(compat)
        bar_lp = np.zeros((n_run, n_c), dtype=np.float64)
        for bi in range(n_run):
            b_abs = s_bar + bi
            i_lo = downbeat_indices[b_abs]
            i_hi = downbeat_indices[b_abs + 1] if (b_abs + 1 < num_bars) else n_b
            mlp = np.mean(bm_wts_lp[i_lo : max(i_lo + 1, i_hi)], axis=0)
            if m1_wts_lp is not None:
                n_tok = len(m1_wts_lp)
                tb_s = beats_sec[i_lo]
                tb_e = beats_sec[i_hi] if i_hi < n_b else (beats_sec[-1] + 0.5)
                t_lo = max(0, min(n_tok - 1, int(round(tb_s * FRAME_RATE_HZ / M1_STRIDE))))
                t_hi = max(t_lo + 1, min(n_tok, int(round(tb_e * FRAME_RATE_HZ / M1_STRIDE))))
                m1_bar = np.mean(m1_wts_lp[t_lo:t_hi], axis=0)
                if m1_bar.shape[0] == mlp.shape[0]:
                    mlp = bm_wts_weight * mlp + (1.0 - bm_wts_weight) * m1_bar
            for ci, w_id in enumerate(compat):
                bar_lp[bi, ci] = float(mlp[w_id])

        dp_w = np.full((n_run, n_c), -1e18, dtype=np.float64)
        bp_w = np.zeros((n_run, n_c), dtype=np.int32)
        dp_w[0] = bar_lp[0]
        for bi in range(1, n_run):
            for ci in range(n_c):
                best_sc = -1e18
                best_p = 0
                for pi in range(n_c):
                    pen = 0.0 if pi == ci else written_ts_change_cost
                    cand = dp_w[bi - 1, pi] + bar_lp[bi, ci] - pen
                    if cand > best_sc:
                        best_sc = cand
                        best_p = pi
                dp_w[bi, ci] = best_sc
                bp_w[bi, ci] = best_p

        dec = [0] * n_run
        dec[-1] = int(np.argmax(dp_w[-1]))
        for bi in range(n_run - 2, -1, -1):
            dec[bi] = int(bp_w[bi + 1, dec[bi + 1]])

        sub_s = 0
        for bi in range(1, n_run + 1):
            if bi == n_run or dec[bi] != dec[sub_s]:
                w_idx = dec[sub_s]
                best_w = compat[w_idx]
                sub_means = np.mean(bar_lp[sub_s:bi], axis=0)
                best_sc = float(sub_means[w_idx])
                runners = sorted(((float(sub_means[j]), compat[j]) for j in range(n_c) if j != w_idx), reverse=True)
                runner_sc, runner_w = runners[0]
                segments.append(
                    MetreSegment(
                        start_bar=s_bar + sub_s,
                        end_bar=s_bar + bi,
                        pulse_grouping_id=g_id,
                        written_ts_id=best_w,
                        quarters_per_beat=written_ts_quarters_per_beat(best_w, g_id),
                        runner_up_ts_id=runner_w,
                        ts_margin=float(best_sc - runner_sc),
                    )
                )
                sub_s = bi

    # Summarize whole-piece octave diagnostic
    oct_p = bm_preds["octave_probs"].astype(np.float64)
    p_half, p_one, p_dbl = float(np.mean(oct_p[:, 0])), float(np.mean(oct_p[:, 1])), float(np.mean(oct_p[:, 2]))
    rec_scale = 1.0
    if p_half > 0.65 and p_half > p_one + 0.25:
        rec_scale = 2.0  # Current beats are 0.5x -> double beat density
    elif p_dbl > 0.65 and p_dbl > p_one + 0.25:
        rec_scale = 0.5  # Current beats are 2.0x -> halve beat density

    new_debug = dict(grid.debug)
    new_debug["bm_octave_p_half"] = p_half
    new_debug["bm_octave_p_1x"] = p_one
    new_debug["bm_octave_p_double"] = p_dbl
    new_debug["bm_recommended_octave_scale"] = rec_scale

    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64))
    bpm = 60.0 / max(float(np.median(ibis)), 1e-3)
    return BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=downbeat_indices,
        metre_segments=segments,
        pickup_beats=downbeat_indices[0] if downbeat_indices else 0,
        tempo_bpm_median=float(bpm),
        beat_confidences=list(grid.beat_confidences),
        locks=list(grid.locks),
        debug=new_debug,
    )


# ---------------------------------------------------------------------------
# Checkpoint Save / Load & Loss Function
# ---------------------------------------------------------------------------
def save_beat_metre_checkpoint(path: Path, model: BeatMetreTransformerNNX, config: BeatMetreConfig, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    export_cfg = BeatMetreConfig(
        max_beats=config.max_beats,
        feature_dim=config.feature_dim,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ffn_mult=config.ffn_mult,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_beat_metre_checkpoint(path: Path) -> Tuple[BeatMetreTransformerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in BeatMetreConfig.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = BeatMetreConfig(**raw_cfg)
    model = BeatMetreTransformerNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


def compute_beat_metre_loss(
    model: BeatMetreTransformerNNX,
    batch: Dict[str, jax.Array],
    *,
    deterministic: bool = False,
    rngs: Optional[nnx.Rngs] = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Multi-task loss for BeatMetreTransformerNNX (downbeat + grouping + written_ts + octave)."""
    cdtype = model.compute_dtype if model.compute_dtype is not None else jnp.float32
    x = batch["x_beats"].astype(cdtype)
    v_mask = batch["valid_mask"].astype(jnp.float32)
    m_mask = batch["metre_mask"].astype(jnp.float32) * v_mask  # 1 only on true 1x tempo sequences
    out = model(x, v_mask, deterministic=deterministic, rngs=rngs)

    # 1. Downbeat phase BCE (mildly balanced pos weight = 2.0 so 3/4 and 4/4 downbeats stay crisp)
    db_lg = out["downbeat_logits"].astype(jnp.float32)
    db_tgt = batch["downbeat"].astype(jnp.float32)
    db_bce = optax.sigmoid_binary_cross_entropy(db_lg, db_tgt)
    db_w = jnp.where(db_tgt > 0.5, 2.0, 1.0) * m_mask
    loss_db = jnp.sum(db_bce * db_w) / jnp.maximum(1.0, jnp.sum(db_w))

    # 2. Whole-piece pulse grouping (10-way, label smoothing 0.05)
    grp_oh = jax.nn.one_hot(batch["grouping"], NUM_PULSE_GROUPINGS)
    grp_sm = grp_oh * 0.95 + (0.05 / float(NUM_PULSE_GROUPINGS))
    grp_ce = optax.softmax_cross_entropy(out["grouping_logits"].astype(jnp.float32), grp_sm)
    loss_grp = jnp.sum(grp_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    # 3. Note-density-aware written TS (18-way, label smoothing 0.05)
    wts_oh = jax.nn.one_hot(batch["written_ts"], NUM_WRITTEN_TS)
    wts_sm = wts_oh * 0.95 + (0.05 / float(NUM_WRITTEN_TS))
    wts_ce = optax.softmax_cross_entropy(out["written_ts_logits"].astype(jnp.float32), wts_sm)
    loss_wts = jnp.sum(wts_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    # 4. Tempo-octave classification (0.5x / 1x / 2x) over ALL valid beats
    oct_oh = jax.nn.one_hot(batch["octave"], 3)
    oct_sm = oct_oh * 0.96 + (0.04 / 3.0)
    oct_ce = optax.softmax_cross_entropy(out["octave_logits"].astype(jnp.float32), oct_sm)
    loss_oct = jnp.sum(oct_ce * v_mask) / jnp.maximum(1.0, jnp.sum(v_mask))

    total = 1.00 * loss_db + 0.70 * loss_grp + 0.50 * loss_wts + 0.65 * loss_oct
    return total, {
        "total": total,
        "downbeat": loss_db,
        "grouping": loss_grp,
        "written_ts": loss_wts,
        "octave": loss_oct,
    }


# ---------------------------------------------------------------------------
# Training Data Builder & Self-Contained Fast GPU Training CLI
# ---------------------------------------------------------------------------
def _align_beat_targets(
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-beat `(downbeat_flags, grouping_ids, written_ts_ids)` for a true 1x beat sequence."""
    n_b = len(beats_sec)
    b_arr = np.asarray(beats_sec, dtype=np.float64)
    db_flags = np.zeros((n_b,), dtype=np.float32)
    if downbeats_sec and n_b > 0:
        db_t = np.sort(np.asarray(downbeats_sec, dtype=np.float64))
        ins = np.searchsorted(db_t, b_arr)
        dl = np.where(ins > 0, np.abs(b_arr - db_t[np.maximum(0, ins - 1)]), 1e9)
        dr = np.where(ins < db_t.size, np.abs(b_arr - db_t[np.minimum(db_t.size - 1, ins)]), 1e9)
        db_flags = (np.minimum(dl, dr) <= 0.025).astype(np.float32)

    grp_ids = np.full((n_b,), 2, dtype=np.int32)
    wts_ids = np.zeros((n_b,), dtype=np.int32)
    if time_signatures and n_b > 0:
        sorted_ts = sorted(time_signatures, key=lambda x: x[0])
        for si, (t_s, ts_obj, ann_bpb) in enumerate(sorted_ts):
            t_e = sorted_ts[si + 1][0] if (si + 1 < len(sorted_ts)) else 1e18
            lo = -1e18 if si == 0 else t_s - 0.02
            sel = (b_arr >= lo) & (b_arr < t_e - 0.02)
            grp_ids[sel] = ts_to_pulse_grouping_id(ts_obj, annotated_bpb=ann_bpb)
            wts_ids[sel] = ts_to_written_id(ts_obj)
    return db_flags, grp_ids, wts_ids


def _build_augmented_bm_example(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    rng: np.random.Generator,
    *,
    max_beats: int = BM_MAX_BEATS,
    augment: bool = True,
) -> Dict[str, np.ndarray]:
    """Build one padded `[max_beats, 48]` BeatMetre training/eval example with 0.5x/2x & jitter augs."""
    b_arr = np.asarray(beats_sec, dtype=np.float64)
    if len(b_arr) < 4:
        return {
            "x_beats": np.zeros((max_beats, BM_FEATURE_DIM), dtype=np.float32),
            "valid_mask": np.zeros((max_beats,), dtype=np.float32),
            "metre_mask": np.zeros((max_beats,), dtype=np.float32),
            "downbeat": np.zeros((max_beats,), dtype=np.float32),
            "grouping": np.zeros((max_beats,), dtype=np.int32),
            "written_ts": np.zeros((max_beats,), dtype=np.int32),
            "octave": np.ones((max_beats,), dtype=np.int32),
        }

    db_true, grp_true, wts_true = _align_beat_targets(b_arr, downbeats_sec, time_signatures)

    # Decide tempo-octave resampling mode during training: 65% true 1x, 17.5% 0.5x (too slow), 17.5% 2x (too fast)
    oct_cls = OCTAVE_ONE
    if augment:
        r_oct = float(rng.random())
        if r_oct < 0.175 and len(b_arr) >= 12:
            oct_cls = OCTAVE_HALF
            off = int(rng.integers(0, 2))
            b_use = b_arr[off::2].copy()
            db_use = np.zeros((len(b_use),), dtype=np.float32)
            grp_use = np.zeros((len(b_use),), dtype=np.int32)
            wts_use = np.zeros((len(b_use),), dtype=np.int32)
            m_valid = False
        elif r_oct < 0.35 and len(b_arr) >= 6:
            oct_cls = OCTAVE_DOUBLE
            mids = 0.5 * (b_arr[:-1] + b_arr[1:])
            b_use = np.empty((2 * len(b_arr) - 1,), dtype=np.float64)
            b_use[0::2] = b_arr
            b_use[1::2] = mids
            db_use = np.zeros((len(b_use),), dtype=np.float32)
            grp_use = np.zeros((len(b_use),), dtype=np.int32)
            wts_use = np.zeros((len(b_use),), dtype=np.int32)
            m_valid = False
        else:
            b_use = b_arr.copy()
            db_use, grp_use, wts_use = db_true, grp_true, wts_true
            m_valid = True
    else:
        b_use = b_arr.copy()
        db_use, grp_use, wts_use = db_true, grp_true, wts_true
        m_valid = True

    # Random contiguous crop if sequence exceeds max_beats (or random subsequence crop on 25% of training examples)
    n_tot = len(b_use)
    if n_tot > max_beats:
        s_i = int(rng.integers(0, n_tot - max_beats + 1)) if augment else 0
        e_i = s_i + max_beats
    elif augment and n_tot > 48 and rng.random() < 0.25:
        sub_len = int(rng.integers(32, n_tot + 1))
        s_i = int(rng.integers(0, n_tot - sub_len + 1))
        e_i = s_i + sub_len
    else:
        s_i, e_i = 0, n_tot

    b_use = b_use[s_i:e_i].copy()
    db_use = db_use[s_i:e_i]
    grp_use = grp_use[s_i:e_i]
    wts_use = wts_use[s_i:e_i]

    # Mild time-stretch + beat-jitter + pitch-transposition augmentation so model generalizes to Model 1 grids
    if augment:
        stretch = float(math.exp(rng.uniform(math.log(0.85), math.log(1.18))))
        pitch_shift = int(rng.integers(-6, 7))
        vel_scale = float(rng.uniform(0.85, 1.15))
        t_lo = float(b_use[0]) - 2.0
        t_hi = float(b_use[-1]) + 2.0
        aug_notes = [
            NoteEvent(
                (n.onset_sec - t_lo) * stretch,
                max((n.onset_sec - t_lo) * stretch + 0.02, (n.offset_sec - t_lo) * stretch),
                n.pitch + pitch_shift,
                max(1, min(127, int(round(n.velocity * vel_scale)))),
                n.note_id,
            )
            for n in notes
            if t_lo <= n.onset_sec <= t_hi and 21 <= (n.pitch + pitch_shift) <= 108
        ]
        aug_peds = [
            PedalInterval((p.onset_sec - t_lo) * stretch, (p.offset_sec - t_lo) * stretch, p.value)
            for p in pedals
            if p.offset_sec >= t_lo and p.onset_sec <= t_hi
        ]
        b_scaled = (b_use - t_lo) * stretch
        # Beat-grid jitter (N(0, 12 ms)) mimicking candidate beat grids from Model 1
        jitter = rng.normal(0.0, 0.012, size=len(b_scaled))
        b_jit = np.maximum.accumulate(b_scaled + jitter)
    else:
        aug_notes = list(notes)
        aug_peds = list(pedals)
        b_jit = b_use

    feats = extract_beat_sync_features(aug_notes, aug_peds, b_jit, m1_preds=None)

    # On 40% of training samples (across ALL octave classes 0.5x/1x/2x so channel 32 never
    # leaks the 1x label!), synthesize realistic noisy Model 1 summary channels (32..47)
    # while leaving 60% pure symbolic (channel 32 = 0) so the model excels standalone & fused!
    if augment and rng.random() < 0.40:
        n_cur = len(b_jit)
        feats[:, 32] = 1.0
        if m_valid:
            noise_db = np.clip(db_use * rng.uniform(0.55, 0.90) + rng.uniform(0.02, 0.20, size=n_cur), 0.0, 1.0)
            g_oh = np.eye(NUM_PULSE_GROUPINGS, dtype=np.float32)[grp_use]
            g_noisy = g_oh * float(rng.uniform(0.45, 0.85)) + rng.uniform(0.0, 0.12, size=(n_cur, NUM_PULSE_GROUPINGS))
            w_oh = np.eye(NUM_WRITTEN_TS, dtype=np.float32)[wts_use]
            w_noisy = w_oh * float(rng.uniform(0.40, 0.80)) + rng.uniform(0.0, 0.10, size=(n_cur, NUM_WRITTEN_TS))
        else:
            # On 0.5x / 2x octave-shifted grids, Model 1's frame summaries are noisy/misaligned
            noise_db = np.clip(rng.beta(0.6, 3.0, size=n_cur), 0.0, 1.0)
            g_noisy = rng.uniform(0.02, 0.30, size=(n_cur, NUM_PULSE_GROUPINGS)).astype(np.float32)
            w_noisy = rng.uniform(0.02, 0.30, size=(n_cur, NUM_WRITTEN_TS)).astype(np.float32)
        feats[:, 33] = noise_db.astype(np.float32)
        feats[:, 34] = np.clip(rng.uniform(0.55, 0.95, size=n_cur), 0.0, 1.0).astype(np.float32)
        g_noisy /= np.maximum(1e-6, np.sum(g_noisy, axis=-1, keepdims=True))
        feats[:, 35:45] = g_noisy.astype(np.float32)
        w_noisy /= np.maximum(1e-6, np.sum(w_noisy, axis=-1, keepdims=True))
        for b_i, bucket in enumerate(_WTS_DENOM_BUCKETS):
            feats[:, 45 + b_i] = np.sum(w_noisy[:, list(bucket)], axis=-1).astype(np.float32)

    ln = len(b_jit)
    x_pad = np.zeros((max_beats, BM_FEATURE_DIM), dtype=np.float32)
    v_pad = np.zeros((max_beats,), dtype=np.float32)
    m_pad = np.zeros((max_beats,), dtype=np.float32)
    db_pad = np.zeros((max_beats,), dtype=np.float32)
    grp_pad = np.zeros((max_beats,), dtype=np.int32)
    wts_pad = np.zeros((max_beats,), dtype=np.int32)
    oct_pad = np.full((max_beats,), OCTAVE_ONE, dtype=np.int32)

    x_pad[:ln] = feats
    v_pad[:ln] = 1.0
    if m_valid:
        m_pad[:ln] = 1.0
        db_pad[:ln] = db_use
        grp_pad[:ln] = grp_use
        wts_pad[:ln] = wts_use
    oct_pad[:ln] = oct_cls
    return {
        "x_beats": x_pad,
        "valid_mask": v_pad,
        "metre_mask": m_pad,
        "downbeat": db_pad,
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": oct_pad,
    }


def train_beat_metre(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    pdmx_clean_dir: Optional[Path] = None,
    output_dir: Path = Path("scorer/results/m2/beat_metre_run"),
    num_steps: int = 2400,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    eval_every: int = 300,
    pdmx_mix: float = 0.50,
    max_pdmx_scores: int = 12000,
    seed: int = 42,
) -> Path:
    """Fast GPU training for `BeatMetreTransformerNNX` on `(n)ASAP train` + PDMX (~2-3 min on GPU)."""
    from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
    from .synth import extract_rubato_bank, synthesize_expressive_performance
    from .train_model1 import load_pdmx_scores

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows_by_id = {r["piece_id"]: r for r in manifest["rows"] if r["split"] in ("train", "internal_dev")}
    anns = load_annotations_json(asap_dir)
    entries = [e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns) if e.piece_id in rows_by_id]

    train_by_work: Dict[str, List[dict]] = {}
    dev_items: List[dict] = []
    rubato_beats: List[List[float]] = []

    for e in entries:
        row = rows_by_id[e.piece_id]
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=False)
        if len(piece.beats_sec) < 8:
            continue
        item = {
            "piece_id": piece.piece_id,
            "work_id": row["canonical_work_id"],
            "notes": piece.notes,
            "pedals": piece.pedals,
            "beats_sec": piece.beats_sec,
            "downbeats_sec": piece.downbeats_sec,
            "time_signatures": piece.time_signatures,
        }
        if row["split"] == "train":
            train_by_work.setdefault(row["canonical_work_id"], []).append(item)
            rubato_beats.append(piece.beats_sec)
        else:
            dev_items.append(item)

    work_buckets = list(train_by_work.values())
    rubato_bank = extract_rubato_bank(rubato_beats)
    pdmx_scores = (
        load_pdmx_scores(pdmx_clean_dir, manifest_path=manifest_path, max_scores=max_pdmx_scores)
        if (pdmx_clean_dir is not None and Path(pdmx_clean_dir).is_dir())
        else []
    )
    print(
        f"BeatMetre train pool: {len(work_buckets)} ASAP works, {len(dev_items)} dev pieces, "
        f"{len(pdmx_scores)} PDMX scores",
        flush=True,
    )

    jax.config.update("jax_default_matmul_precision", "bfloat16")
    train_cfg = BeatMetreConfig(compute_dtype="bfloat16")
    eval_cfg = BeatMetreConfig(compute_dtype="float32")
    model = BeatMetreTransformerNNX(train_cfg, rngs=nnx.Rngs(seed))
    print(f"Initialized BeatMetreTransformerNNX: {count_parameters(model):,} params", flush=True)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5,
        peak_value=lr,
        warmup_steps=min(200, max(20, num_steps // 10)),
        decay_steps=max(100, num_steps),
        end_value=lr * 0.03,
    )
    tx = build_muon_optimizer(schedule, weight_decay=2e-2, grad_clip_norm=1.0)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)
    ema_decay = jnp.asarray(0.995, dtype=jnp.float32)

    @jax.jit(donate_argnums=(0, 1, 2))
    def train_step(p_state, o_state, e_state, batch, step_key):
        def loss_fn(p):
            m = nnx.merge(graphdef, p, rest_state)
            return compute_beat_metre_loss(m, batch, deterministic=False, rngs=nnx.Rngs(step_key))

        (_loss, met), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_state)
        updates, new_o = tx.update(grads, o_state, p_state)
        new_p = optax.apply_updates(p_state, updates)
        new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        return new_p, new_o, new_e, met

    eval_tmpl = BeatMetreTransformerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    rng = np.random.default_rng(seed)
    base_key = jax.random.PRNGKey(seed)
    best_score = -1.0
    best_path = output_dir / "beat_metre_best.pkl"
    history = []
    t0 = time.perf_counter()

    def _sample_batch() -> Dict[str, np.ndarray]:
        exs = []
        for _ in range(batch_size):
            use_pdmx = bool(pdmx_scores) and (rng.random() < pdmx_mix or not work_buckets)
            if use_pdmx:
                bars, snotes, _ = pdmx_scores[int(rng.integers(0, len(pdmx_scores)))]
                perf = synthesize_expressive_performance(bars, snotes, rng, rubato_bank=rubato_bank)
                ex = _build_augmented_bm_example(
                    perf.notes, perf.pedals, perf.beats_sec, perf.downbeats_sec, perf.time_signatures, rng, augment=True
                )
            else:
                bkt = work_buckets[int(rng.integers(0, len(work_buckets)))]
                it = bkt[int(rng.integers(0, len(bkt)))]
                ex = _build_augmented_bm_example(
                    it["notes"], it["pedals"], it["beats_sec"], it["downbeats_sec"], it["time_signatures"], rng, augment=True
                )
            exs.append(ex)
        return {k: np.stack([e[k] for e in exs], axis=0) for k in exs[0]}

    def _eval_dev(ema_m: BeatMetreTransformerNNX) -> Dict[str, float]:
        if not dev_items:
            return {"dev_db_acc": 0.0, "dev_grp_acc": 0.0, "dev_wts_acc": 0.0, "dev_oct_acc": 0.0}
        db_f1s, grp_accs, wts_accs, oct_accs = [], [], [], []
        eval_rng = np.random.default_rng(12345)
        for it in dev_items:
            pred = predict_beat_metre(ema_m, it["notes"], it["pedals"], it["beats_sec"], m1_preds=None)
            db_t, grp_t, wts_t = _align_beat_targets(it["beats_sec"], it["downbeats_sec"], it["time_signatures"])
            db_p = (pred["downbeat_probs"] >= 0.5).astype(np.float32)
            tp = float(np.sum((db_p > 0.5) & (db_t > 0.5)))
            fp = float(np.sum((db_p > 0.5) & (db_t < 0.5)))
            fn = float(np.sum((db_p < 0.5) & (db_t > 0.5)))
            db_f1s.append((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
            grp_accs.append(float(np.mean(np.argmax(pred["grouping_logits"], axis=-1) == grp_t)))
            wts_accs.append(float(np.mean(np.argmax(pred["written_ts_logits"], axis=-1) == wts_t)))
            oct_accs.append(float(np.mean(np.argmax(pred["octave_logits"], axis=-1) == OCTAVE_ONE)))
            # Also check 0.5x octave detection on subsampled dev beats
            if len(it["beats_sec"]) >= 12:
                b_half = it["beats_sec"][::2]
                p_half = predict_beat_metre(ema_m, it["notes"], it["pedals"], b_half, m1_preds=None)
                oct_accs.append(float(np.mean(np.argmax(p_half["octave_logits"], axis=-1) == OCTAVE_HALF)))
        _ = eval_rng
        return {
            "dev_db_f1": float(np.mean(db_f1s)),
            "dev_grp_acc": float(np.mean(grp_accs)),
            "dev_wts_acc": float(np.mean(wts_accs)),
            "dev_oct_acc": float(np.mean(oct_accs)),
        }

    for step in range(1, num_steps + 1):
        batch_np = _sample_batch()
        step_key = jax.random.fold_in(base_key, step)
        params_state, opt_state, ema_state, metrics = train_step(
            params_state, opt_state, ema_state, jax.device_put(batch_np), step_key
        )
        if step == 1 or step % 100 == 0:
            mp = {k: float(v) for k, v in metrics.items()}
            dt = time.perf_counter() - t0
            print(
                f"step {step:4d}/{num_steps} ({dt:5.1f}s) | tot={mp['total']:.4f} "
                f"db={mp['downbeat']:.4f} grp={mp['grouping']:.4f} wts={mp['written_ts']:.4f} oct={mp['octave']:.4f}",
                flush=True,
            )
        if step % eval_every == 0 or step == num_steps:
            ema_m = nnx.merge(eval_gd, ema_state, eval_rest)
            dm = _eval_dev(ema_m)
            sc = 0.35 * dm.get("dev_db_f1", 0.0) + 0.30 * dm["dev_grp_acc"] + 0.20 * dm["dev_wts_acc"] + 0.15 * dm["dev_oct_acc"]
            history.append({"step": step, **dm, "score": sc})
            print(
                f"  [DEV step {step}] DBF1={dm.get('dev_db_f1', 0.0):.3f} grp={dm['dev_grp_acc']:.3f} "
                f"wts={dm['dev_wts_acc']:.3f} oct={dm['dev_oct_acc']:.3f} score={sc:.3f}",
                flush=True,
            )
            if sc > best_score:
                best_score = sc
                save_beat_metre_checkpoint(best_path, ema_m, eval_cfg, {"step": step, "dev": dm, "score": sc})
            (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return best_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Beat-Synchronous Global Metre, Phase & Written-Scale Transformer.")
    p.add_argument("--train", action="store_true", help="Train BeatMetreTransformerNNX on (n)ASAP + PDMX.")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/beat_metre_run"))
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--pdmx-mix", type=float, default=0.50)
    p.add_argument("--max-pdmx-scores", type=int, default=12000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if args.train:
        ckpt = train_beat_metre(
            manifest_path=args.manifest,
            asap_dir=args.asap_dir,
            maestro_dir=args.maestro_dir,
            pdmx_clean_dir=args.pdmx_dir if args.pdmx_dir.is_dir() else None,
            output_dir=args.output_dir,
            num_steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            eval_every=args.eval_every,
            pdmx_mix=args.pdmx_mix,
            max_pdmx_scores=args.max_pdmx_scores,
            seed=args.seed,
        )
        print(f"Saved best BeatMetreTransformerNNX checkpoint to {ckpt}", flush=True)
    else:
        p.print_help()


if __name__ == "__main__":
    main()

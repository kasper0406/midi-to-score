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
import functools
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from scorer import _native

from ..types import NoteEvent, PedalInterval, TimeSignature
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from .model1_nnx import (
    CoreMLTransformerBlock,
    build_muon_optimizer,
    count_parameters,
    precompute_rope_cos_sin,
    resolve_jnp_dtype,
)
from .vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_RICH_138,
    BM_FEATURE_DIM_V4,
    BM_FEATURE_DIM_V7,
    BM_MAX_BEATS,
    FRAME_RATE_HZ,
    IBI_BASE_SEC,
    IBI_BIN_CENTERS_SEC,
    IBI_BINS_PER_OCTAVE,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    ibi_sec_to_bin,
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
    feature_dim: int = BM_FEATURE_DIM   # 48 (v3), 96 (v4), or 128 (v7)
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    ffn_mult: int = 3
    dropout_rate: float = 0.15
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    global_feature_dim: int = 0         # 0 -> feature_dim; for v7: 96 (trunk consumes x[..., :96])
    local_residual_dim: int = 0         # 0 = legacy BM v5; 64 = v7 Core ML-safe directional L/R branch
    num_phase_classes: int = 0          # 0 = legacy binary downbeat_head; 8 = v2.0 unified phase_head


BM_MAX_SEGS: int = 24
BM_MAX_POS_BNDS: int = 16
BM_MAX_NEG_BNDS: int = 16


def _build_compat_grp_wts_mask() -> np.ndarray:
    mask = np.zeros((NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS), dtype=np.float32)
    for g in range(NUM_PULSE_GROUPINGS):
        for w in compatible_written_ts_ids(g):
            mask[g, w] = 1.0
    return mask


_COMPAT_GRP_WTS_MASK: np.ndarray = _build_compat_grp_wts_mask()


class BeatMetreTransformerNNX(nnx.Module):
    """Static-shape Core ML–safe 4-layer RoPE Beat-Synchronous Transformer (+ optional v7 local residual branch)."""

    def __init__(self, config: BeatMetreConfig = BeatMetreConfig(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype
        eff_global_dim = (
            int(config.global_feature_dim)
            if int(config.global_feature_dim) > 0
            else int(config.feature_dim)
        )
        self.global_feature_dim = eff_global_dim
        self.local_residual_dim = max(0, int(config.local_residual_dim))

        self.in_proj = nnx.Linear(eff_global_dim, d, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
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

        self.num_phase_classes = max(0, int(config.num_phase_classes))
        if self.num_phase_classes > 0:
            self.phase_head = nnx.Linear(d, self.num_phase_classes, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        else:
            self.downbeat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.grouping_head = nnx.Linear(d, NUM_PULSE_GROUPINGS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.written_ts_head = nnx.Linear(d, NUM_WRITTEN_TS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.octave_head = nnx.Linear(d, 3, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        if self.local_residual_dim > 0:
            rdim = self.local_residual_dim
            pdim = max(16, rdim // 2)
            h_hid = max(64, rdim * 2)
            z_dim = rdim + 9 * pdim + d
            self.local_in_proj = nnx.Linear(
                config.feature_dim, rdim, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.local_in_norm = nnx.LayerNorm(rdim, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.local_pool_proj = nnx.Linear(
                rdim, pdim, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.local_mlp1 = nnx.Linear(
                z_dim, h_hid, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.local_norm1 = nnx.LayerNorm(h_hid, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.local_drop = nnx.Dropout(rate=config.dropout_rate, rngs=rngs)
            self.local_mlp2 = nnx.Linear(
                h_hid, rdim, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.local_norm2 = nnx.LayerNorm(rdim, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.local_grp_head = nnx.Linear(
                rdim,
                NUM_PULSE_GROUPINGS,
                use_bias=True,
                dtype=cdtype,
                param_dtype=jnp.float32,
                kernel_init=nnx.initializers.zeros,
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            )
            self.local_wts_head = nnx.Linear(
                rdim,
                NUM_WRITTEN_TS,
                use_bias=True,
                dtype=cdtype,
                param_dtype=jnp.float32,
                kernel_init=nnx.initializers.zeros,
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            )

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
        global_deterministic: Optional[bool] = None,
        stop_global_grad: bool = False,
    ) -> Dict[str, jax.Array]:
        """Forward pass.

        Args:
            x_beats: `[B, T, feature_dim]` beat-synchronous symbolic + optional Model 1 feature tensor.
            valid_mask: `[B, T]` float/bool validity mask (`1` valid beat, `0` pad).
            global_deterministic: Optional dropout control for the global trunk (`None -> deterministic`).
            stop_global_grad: When `True`, stop gradients from the residual branch into global hidden `h`.
        """
        b = x_beats.shape[0]
        seq_len = x_beats.shape[1]
        dt = x_beats.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(dt)
        x = jnp.where(mask_b[:, :, None], x_beats, jnp.zeros_like(x_beats))
        x_g = x[..., : self.global_feature_dim] if self.global_feature_dim < self.config.feature_dim else x
        g_det = bool(deterministic if global_deterministic is None else global_deterministic)
        g_rngs = None if g_det else rngs

        # Guarantee at least one True key per row for NaN-free softmax on empty inputs (zero scatter ops)
        has_any = jnp.any(mask_b, axis=1, keepdims=True)
        m0_safe = jnp.where(has_any, mask_b[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        mask_safe = jnp.concatenate([m0_safe, mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x_g)).astype(dt))
        h = self.in_mlp(h)
        h = jnp.where(mask_b[:, :, None], h, jnp.zeros_like(h))

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=g_det, rngs=g_rngs)

        h = self.out_norm(h).astype(dt) * mask_f[:, :, None]
        ph_lg = None
        if self.num_phase_classes > 0:
            ph_lg = self.phase_head(h)
            z_rest = ph_lg[..., 1:]
            m_rest = jnp.max(z_rest, axis=-1, keepdims=True)
            lse_rest = jnp.squeeze(m_rest, axis=-1) + jnp.log(
                jnp.maximum(jnp.asarray(1e-30, dtype=z_rest.dtype), jnp.sum(jnp.exp(z_rest - m_rest), axis=-1))
            )
            db_lg = ph_lg[..., 0] - lse_rest
        else:
            db_lg = self.downbeat_head(h)[..., 0]
        grp_lg = self.grouping_head(h)
        wts_lg = self.written_ts_head(h)
        oct_lg = self.octave_head(h)

        if self.local_residual_dim > 0:
            # Astra Variant B Core ML-safe Masked Directional L/R Pooling Branch (pure pad + fixed slices)
            u = jax.nn.gelu(self.local_in_norm(self.local_in_proj(x)).astype(dt)) * mask_f[:, :, None]
            p = self.local_pool_proj(u) * mask_f[:, :, None]
            p_pad = jnp.pad(p, ((0, 0), (8, 8), (0, 0)))
            m_pad = jnp.pad(mask_f, ((0, 0), (8, 8)))
            one_dt = jnp.asarray(1.0, dtype=dt)
            pool_feats = [u]
            for k in (2, 4, 8):
                l_sum = jnp.zeros_like(p)
                l_cnt = jnp.zeros((b, seq_len), dtype=dt)
                r_sum = jnp.zeros_like(p)
                r_cnt = jnp.zeros((b, seq_len), dtype=dt)
                for off in range(1, k + 1):
                    ls = 8 - off
                    l_sum = l_sum + p_pad[:, ls : ls + seq_len, :]
                    l_cnt = l_cnt + m_pad[:, ls : ls + seq_len]
                for off in range(0, k):
                    rs = 8 + off
                    r_sum = r_sum + p_pad[:, rs : rs + seq_len, :]
                    r_cnt = r_cnt + m_pad[:, rs : rs + seq_len]
                l_valid = (l_cnt > 0.5).astype(dt)[:, :, None] * mask_f[:, :, None]
                r_valid = (r_cnt > 0.5).astype(dt)[:, :, None] * mask_f[:, :, None]
                l_mean = (l_sum / jnp.maximum(one_dt, l_cnt[:, :, None])) * l_valid
                r_mean = (r_sum / jnp.maximum(one_dt, r_cnt[:, :, None])) * r_valid
                pool_feats.extend([l_mean, r_mean, (r_mean - l_mean) * mask_f[:, :, None]])

            h_ctx = jax.lax.stop_gradient(h) if stop_global_grad else h
            z = jnp.concatenate(pool_feats + [h_ctx], axis=-1)
            r = jax.nn.gelu(self.local_norm1(self.local_mlp1(z)).astype(dt)) * mask_f[:, :, None]
            r = self.local_drop(r, deterministic=deterministic, rngs=rngs) * mask_f[:, :, None]
            r = jax.nn.gelu(self.local_norm2(self.local_mlp2(r)).astype(dt)) * mask_f[:, :, None]
            grp_lg = grp_lg + self.local_grp_head(r) * mask_f[:, :, None]
            wts_lg = wts_lg + self.local_wts_head(r) * mask_f[:, :, None]

        res = {
            "downbeat_logits": db_lg,     # [B, T]
            "grouping_logits": grp_lg,    # [B, T, 10]
            "written_ts_logits": wts_lg,  # [B, T, 18]
            "octave_logits": oct_lg,      # [B, T, 3]
        }
        if ph_lg is not None:
            res["phase_logits"] = ph_lg   # [B, T, num_phase_classes]
        return res


# ---------------------------------------------------------------------------
# Beat-Synchronous Feature Extraction (`notes, pedals, beats_sec, m1_preds -> [N, 48]`)
# ---------------------------------------------------------------------------
def _softmax_np(logits: np.ndarray) -> np.ndarray:
    return _native.features_softmax_np(np.asarray(logits))


def _bidirectional_lag_cosine(vecs: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """Compute bidirectional cosine similarity `[N, len(lags)]` for row vectors `vecs[N, D]`."""
    return _native.features_bidirectional_lag_cosine(np.asarray(vecs), [int(lg) for lg in lags])


def extract_beat_sync_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    *,
    feature_dim: int = BM_FEATURE_DIM,
    start_beat_index: int = 0,
) -> np.ndarray:
    """Extract `[N_beats, feature_dim]` (`48` v3 or `96` v4) beat-synchronous symbolic & Model-1 summary features."""
    return _native.features_extract_beat_sync_features(
        notes,
        pedals,
        beats_sec,
        m1_preds,
        int(feature_dim),
        int(start_beat_index),
    )


def _extract_bm_features_dispatch(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    *,
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    feature_dim: int = BM_FEATURE_DIM,
    start_beat_index: int = 0,
    total_piece_beats: Optional[int] = None,
) -> np.ndarray:
    """Dispatch `feature_dim=138` to Rust `features_extract_bm_rich_138` (with true `total_piece_beats`)."""
    fd = int(feature_dim)
    if fd == BM_FEATURE_DIM_RICH_138:
        b_list = list(beats_sec)
        tot = len(b_list) if total_piece_beats is None else int(total_piece_beats)
        return np.asarray(
            _native.features_extract_bm_rich_138(
                notes,
                pedals,
                b_list,
                m1_preds=m1_preds,
                start_beat_index=int(start_beat_index),
                total_piece_beats=tot,
            ),
            dtype=np.float32,
        )
    return extract_beat_sync_features(
        notes,
        pedals,
        beats_sec,
        m1_preds=m1_preds,
        feature_dim=fd,
        start_beat_index=int(start_beat_index),
    )


def _m1_timeline_origin_sec(m1_preds: Optional[Mapping[str, Any]]) -> float:
    """Return optional native-timeline origin offset encoded inside an `m1_preds` dict."""
    if not isinstance(m1_preds, Mapping):
        return 0.0
    raw = m1_preds.get("timeline_origin_sec", m1_preds.get("trim_offset_sec", 0.0))
    if raw is None:
        return 0.0
    try:
        val = float(np.asarray(raw).reshape(-1)[0])
    except Exception:
        return 0.0
    return float(_native.features_normalize_timeline_origin_sec(val))


def _compact_m1_predictions(
    emissions: Mapping[str, np.ndarray],
    *,
    timeline_origin_sec: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Pack compact float16 Model 1 emissions preserving exact `timeline_origin_sec`."""
    compact: Dict[str, np.ndarray] = {
        "event_probs": np.asarray(emissions["event_probs"]).astype(np.float16),
        "grouping_logits": np.asarray(emissions["grouping_logits"]).astype(np.float16),
        "written_ts_logits": np.asarray(emissions["written_ts_logits"]).astype(np.float16),
        "ts_change_probs": np.asarray(emissions["ts_change_probs"]).astype(np.float16),
    }
    for opt_k in ("subframe", "subbeat_probs", "ibi_probs", "phase_sc"):
        if opt_k in emissions and emissions[opt_k] is not None:
            compact[opt_k] = np.asarray(emissions[opt_k]).astype(np.float16)
    d = float(_native.features_normalize_timeline_origin_sec(float(timeline_origin_sec)))
    compact["timeline_origin_sec"] = np.asarray(d, dtype=np.float64)
    return compact


def _fill_m1_summary_features(
    feats: np.ndarray,
    beats_sec: np.ndarray,
    m1_preds: Dict[str, np.ndarray],
) -> None:
    """Populate channels `32..47` (+ `90..95` for 96-dim v4, `96..120` for 128-dim v7) from Model 1 predictions."""
    if len(beats_sec) == 0 or m1_preds is None:
        return
    _native.features_fill_m1_summary_features(
        feats,
        np.asarray(beats_sec, dtype=np.float64),
        m1_preds,
    )


# ---------------------------------------------------------------------------
# Inference & Bar-Phase Viterbi Refinement
# ---------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnums=(0,))
def _pure_predict_batch_beat_metre(
    gdef: nnx.GraphDef,
    state: nnx.State,
    x_beats: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return nnx.merge(gdef, state)(x_beats.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def _predict_batch_beat_metre(
    model: BeatMetreTransformerNNX,
    x_beats: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    gdef, state = nnx.split(model)
    return _pure_predict_batch_beat_metre(gdef, state, x_beats, valid_mask)


_ORIG_PREDICT_BATCH_BEAT_METRE = _predict_batch_beat_metre


def _predict_beat_metre_from_feats(
    model: BeatMetreTransformerNNX,
    feats: np.ndarray,
    *,
    batch_size: int = 4,
) -> Dict[str, np.ndarray]:
    """Run BeatMetreTransformerNNX over pre-extracted `[N_beats, feature_dim]` features."""
    max_b = int(model.config.max_beats)
    feat_dim = int(model.config.feature_dim)
    n_b, starts, batches = _native.features_plan_beat_metre_windows(
        np.ascontiguousarray(feats, dtype=np.float32),
        max_b,
        feat_dim,
        int(batch_size),
    )
    if n_b == 0:
        return _native.features_stitch_beat_metre_predictions(0, max_b, [], [], [], [], [])

    use_pure_bm = isinstance(model, nnx.Module) and (_predict_batch_beat_metre is _ORIG_PREDICT_BATCH_BEAT_METRE)
    bm_gdef, bm_state = nnx.split(model) if use_pure_bm else (None, None)
    db_windows: List[np.ndarray] = []
    ph_windows: List[np.ndarray] = []
    grp_windows: List[np.ndarray] = []
    wts_windows: List[np.ndarray] = []
    oct_windows: List[np.ndarray] = []
    has_phase = False

    for x_np, m_np, real_n, _chunk in batches:
        xb_j = jnp.asarray(x_np)
        mb_j = jnp.asarray(m_np)
        out = (
            _pure_predict_batch_beat_metre(bm_gdef, bm_state, xb_j, mb_j)
            if use_pure_bm
            else _predict_batch_beat_metre(model, xb_j, mb_j)
        )
        db_np = np.asarray(out["downbeat_logits"][:real_n], dtype=np.float64)
        grp_np = np.asarray(out["grouping_logits"][:real_n], dtype=np.float64)
        wts_np = np.asarray(out["written_ts_logits"][:real_n], dtype=np.float64)
        oct_np = np.asarray(out["octave_logits"][:real_n], dtype=np.float64)
        ph_np = np.asarray(out["phase_logits"][:real_n], dtype=np.float64) if "phase_logits" in out else None
        if ph_np is not None:
            has_phase = True
        for i in range(real_n):
            db_windows.append(db_np[i])
            if ph_np is not None:
                ph_windows.append(ph_np[i])
            grp_windows.append(grp_np[i])
            wts_windows.append(wts_np[i])
            oct_windows.append(oct_np[i])

    stitched = _native.features_stitch_beat_metre_predictions(
        n_b,
        max_b,
        starts,
        db_windows,
        grp_windows,
        wts_windows,
        oct_windows,
    )
    if has_phase and len(ph_windows) == len(starts):
        n_ph = int(ph_windows[0].shape[-1])
        hann = np.maximum(0.05, np.hanning(max_b))
        acc_ph = np.zeros((n_b, n_ph), dtype=np.float64)
        acc_w = np.zeros((n_b,), dtype=np.float64)
        single = len(starts) == 1
        for wi, s in enumerate(starts):
            ln = min(max_b, n_b - int(s))
            w = np.ones((ln,), dtype=np.float64) if single else hann[:ln].copy()
            if s == 0 or (s + ln >= n_b):
                w = np.maximum(w, 0.5)
            acc_ph[s : s + ln] += ph_windows[wi][:ln] * w[:, None]
            acc_w[s : s + ln] += w
        ph_lg = (acc_ph / np.maximum(1e-6, acc_w[:, None])).astype(np.float32)
        mx = np.max(ph_lg, axis=-1, keepdims=True)
        ex = np.exp(ph_lg - mx)
        ph_p = (ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))).astype(np.float32)
        stitched["phase_logits"] = ph_lg
        stitched["phase_probs"] = ph_p
        p0 = np.clip(ph_p[:, 0].astype(np.float64), 1e-6, 1.0 - 1e-6)
        stitched["downbeat_probs"] = p0.astype(np.float32)
        stitched["downbeat_logits"] = np.log(p0 / (1.0 - p0)).astype(np.float32)
    return stitched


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
    feat_dim = int(model.config.feature_dim)
    if len(beats_sec) == 0:
        return _predict_beat_metre_from_feats(
            model,
            np.zeros((0, feat_dim), dtype=np.float32),
            batch_size=batch_size,
        )
    if feat_dim == BM_FEATURE_DIM_RICH_138:
        feats = np.asarray(
            _native.features_extract_bm_rich_138(
                notes,
                pedals,
                list(beats_sec),
                m1_preds=m1_preds,
                start_beat_index=0,
                total_piece_beats=len(beats_sec),
            ),
            dtype=np.float32,
        )
    else:
        feats = extract_beat_sync_features(notes, pedals, beats_sec, m1_preds=m1_preds, feature_dim=feat_dim)
    return _predict_beat_metre_from_feats(model, feats, batch_size=batch_size)


def score_candidate_grid_with_beat_metre(
    grid: BeatGridV2,
    bm_preds: Dict[str, np.ndarray],
    *,
    octave_weight: float = 1.0,
    downbeat_weight: float = 0.35,
    grouping_weight: float = 0.50,
    written_ts_weight: float = 0.35,
) -> float:
    """Score a candidate `BeatGridV2`'s ACTUAL assigned octave, downbeats, pulse grouping & written TS."""
    if not bm_preds or len(grid.beats_sec) == 0:
        return 0.0
    return float(
        _native.bm_score_candidate_grid_with_beat_metre(
            grid,
            bm_preds,
            float(octave_weight),
            float(downbeat_weight),
            float(grouping_weight),
            float(written_ts_weight),
        )
    )


def _extract_beat_ts_change_peaks(
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]],
) -> np.ndarray:
    """Extract per-beat local max Model 1 `ts_change_probs` within ±0.20 s of each beat."""
    return _native.bm_extract_beat_ts_change_peaks(beats_sec, m1_preds)


def _contiguous_bar_runs(bar_groupings: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Split bar-level grouping IDs into contiguous `(start_bar, end_bar, grouping_id)` runs."""
    return [tuple(r) for r in _native.bm_contiguous_bar_runs([int(g) for g in bar_groupings])]


def _extract_local_beat_onset_stats(
    beats_sec: Sequence[float],
    notes: Sequence[NoteEvent],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-beat non-smeared note onset statistics `(subdiv_cmp_minus_sim, log_ibi, atk_cnt, bass_cnt)`."""
    return _native.bm_extract_local_beat_onset_stats(beats_sec, notes)


def _refine_metre_boundaries_locally(
    downbeat_indices: Sequence[int],
    bar_groupings: Sequence[int],
    beats_sec: Sequence[float],
    grp_lp: np.ndarray,
    log_db: np.ndarray,
    log_not_db: np.ndarray,
    notes: Optional[Sequence[NoteEvent]],
    *,
    local_onset_stats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    eff_switch_cost: Optional[np.ndarray] = None,
    grouping_weight: float = 1.0,
    downbeat_weight: float = 1.2,
    incomplete_bar_switch_cost: float = 9.0,
    bar_phase_resync_cost: float = 28.0,
    max_shift_bars: int = 2,
    min_score_margin: float = 2.0,
    locked_db_beats: Optional[Sequence[int]] = None,
    beat_allowed_groupings: Optional[Sequence[Sequence[int]]] = None,
    force_db_boundaries: Optional[Sequence[bool]] = None,
    beat_locked_wts: Optional[Sequence[frozenset[int]]] = None,
) -> Tuple[List[int], List[int]]:
    """Locally refine compound<->simple grouping change boundaries using non-smeared note onsets."""
    return _native.bm_refine_metre_boundaries_locally(
        [int(x) for x in downbeat_indices],
        [int(x) for x in bar_groupings],
        beats_sec,
        np.asarray(grp_lp, dtype=np.float64),
        np.asarray(log_db, dtype=np.float64),
        np.asarray(log_not_db, dtype=np.float64),
        notes,
        local_onset_stats=local_onset_stats,
        eff_switch_cost=eff_switch_cost,
        grouping_weight=float(grouping_weight),
        downbeat_weight=float(downbeat_weight),
        incomplete_bar_switch_cost=float(incomplete_bar_switch_cost),
        max_shift_bars=int(max_shift_bars),
        min_score_margin=float(min_score_margin),
        locked_db_beats=None if locked_db_beats is None else [int(x) for x in locked_db_beats],
        beat_allowed_groupings=(
            None
            if beat_allowed_groupings is None
            else [[int(g) for g in s] for s in beat_allowed_groupings]
        ),
        force_db_boundaries=(
            None if force_db_boundaries is None else [bool(x) for x in force_db_boundaries]
        ),
        beat_locked_wts=(
            None
            if beat_locked_wts is None
            else [[int(w) for w in s] for s in beat_locked_wts]
        ),
        bar_phase_resync_cost=float(bar_phase_resync_cost),
    )


def refine_grid_with_beat_metre(
    grid: BeatGridV2,
    bm_preds: Dict[str, np.ndarray],
    *,
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    locks: Sequence[UserOverrideLock] = (),
    metre_change_cost: float = 120.0,
    boundary_bonus: float = 10.0,
    min_dwell_bars: int = 6,
    strong_boundary_thresh: float = 0.25,
    written_ts_change_cost: float = 65.0,
    written_ts_min_dwell_bars: int = 6,
    grouping_weight: float = 1.0,
    downbeat_weight: float = 1.2,
    bm_wts_weight: float = 0.75,
    wts_rel_weight: float = 0.5,
    joint_wts_change_frac: float = 0.25,
    incomplete_bar_switch_cost: float = 9.0,
    notes: Optional[Sequence[NoteEvent]] = None,
    local_boundary_max_shift_bars: int = 2,
    local_onset_stats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    bar_phase_resync_cost: float = 28.0,
    bar_phase_resync_min_dwell_bars: int = 6,
    phase_prior_alpha: float = 0.0,
    phase_log_prior: Optional[Sequence[float]] = None,
    phase_bpb_log_bonus: float = 0.0,
    renorm_active_groupings: bool = False,
) -> BeatGridV2:
    """Refine a candidate `BeatGridV2`'s bar phase, pulse grouping & written TS via conservative conditional Viterbi."""
    from .reconciler import _grid_from_native

    raw = _native.bm_refine_grid_with_beat_metre(
        grid,
        bm_preds,
        m1_preds=m1_preds,
        locks=list(locks),
        metre_change_cost=float(metre_change_cost),
        boundary_bonus=float(boundary_bonus),
        min_dwell_bars=int(min_dwell_bars),
        strong_boundary_thresh=float(strong_boundary_thresh),
        written_ts_change_cost=float(written_ts_change_cost),
        written_ts_min_dwell_bars=int(written_ts_min_dwell_bars),
        grouping_weight=float(grouping_weight),
        downbeat_weight=float(downbeat_weight),
        bm_wts_weight=float(bm_wts_weight),
        wts_rel_weight=float(wts_rel_weight),
        joint_wts_change_frac=float(joint_wts_change_frac),
        incomplete_bar_switch_cost=float(incomplete_bar_switch_cost),
        notes=notes,
        local_boundary_max_shift_bars=int(local_boundary_max_shift_bars),
        local_onset_stats=local_onset_stats,
        bar_phase_resync_cost=float(bar_phase_resync_cost),
        bar_phase_resync_min_dwell_bars=int(bar_phase_resync_min_dwell_bars),
        phase_prior_alpha=float(phase_prior_alpha),
        phase_log_prior=([float(x) for x in phase_log_prior] if phase_log_prior is not None else None),
        phase_bpb_log_bonus=float(phase_bpb_log_bonus),
        renorm_active_groupings=bool(renorm_active_groupings),
    )
    out_grid = _grid_from_native(raw)
    merged_debug = dict(grid.debug)
    merged_debug.update(out_grid.debug)
    out_grid.debug = merged_debug
    return out_grid


# ---------------------------------------------------------------------------
# Checkpoint Save / Load & Loss Function
# ---------------------------------------------------------------------------
def save_beat_metre_checkpoint(path: Path, model: nnx.Module, config: Any, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    if isinstance(config, BeatMetreV8Config):
        export_cfg: Any = BeatMetreV8Config(
            max_beats=config.max_beats,
            feature_dim=config.feature_dim,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            ffn_mult=config.ffn_mult,
            dropout_rate=config.dropout_rate,
            feat_dropout_rate=config.feat_dropout_rate,
            conv_layers=config.conv_layers,
            base_rope_theta=config.base_rope_theta,
            compute_dtype="float32",
        )
        payload = {
            "arch": "BeatMetreTransformerV8NNX",
            "config": asdict(export_cfg),
            "params": params_np,
            "extra": extra,
        }
    else:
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
            global_feature_dim=int(config.global_feature_dim),
            local_residual_dim=int(config.local_residual_dim),
        )
        payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


@dataclass(frozen=True)
class BeatMetreV8Config:
    max_beats: int = BM_MAX_BEATS
    feature_dim: int = 138
    d_model: int = 160
    num_heads: int = 4
    num_layers: int = 4
    ffn_mult: int = 3
    dropout_rate: float = 0.20
    feat_dropout_rate: float = 0.10
    conv_layers: int = 2
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    num_phase_classes: int = 0


class MultiScaleBeatConvBlock(nnx.Module):
    """CoreML-safe parallel dilated depthwise-separable Conv1D block with strict padding mask isolation."""

    def __init__(
        self,
        d_model: int,
        dropout_rate: float = 0.20,
        compute_dtype: Any = None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None
        self.norm = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.conv_d1 = nnx.Conv(
            d_model, d_model, kernel_size=(3,), feature_group_count=d_model, kernel_dilation=(1,),
            padding="SAME", dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs,
        )
        self.conv_d2 = nnx.Conv(
            d_model, d_model, kernel_size=(3,), feature_group_count=d_model, kernel_dilation=(2,),
            padding="SAME", dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs,
        )
        self.conv_d4 = nnx.Conv(
            d_model, d_model, kernel_size=(3,), feature_group_count=d_model, kernel_dilation=(4,),
            padding="SAME", dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs,
        )
        self.proj_mix = nnx.Linear(
            3 * d_model, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
        )
        self.drop = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        mask_f: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        dt = x.dtype
        m = mask_f[:, :, None]
        u = self.norm(x).astype(dt) * m
        cat = jnp.concatenate([self.conv_d1(u), self.conv_d2(u), self.conv_d4(u)], axis=-1) * m
        delta = jax.nn.gelu(self.proj_mix(cat))
        delta = self.drop(delta, deterministic=deterministic, rngs=rngs)
        return x + delta * m


class BeatMetreTransformerV8NNX(nnx.Module):
    """Static-shape CoreML-safe BeatMetre v8 (`conv_blocks` + RoPE Transformer)."""

    def __init__(self, config: BeatMetreV8Config = BeatMetreV8Config(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = int(config.d_model)
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype
        self.d_model = d

        self.in_proj = nnx.Linear(int(config.feature_dim), d, use_bias=True, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.feat_drop = nnx.Dropout(rate=float(config.feat_dropout_rate), broadcast_dims=(1,), rngs=rngs)

        self.conv_blocks = nnx.List(
            [
                MultiScaleBeatConvBlock(d_model=d, dropout_rate=float(config.dropout_rate), compute_dtype=cdtype, rngs=rngs)
                for _ in range(int(config.conv_layers))
            ]
        )
        self.blocks = nnx.List(
            [
                CoreMLTransformerBlock(
                    d_model=d,
                    num_heads=int(config.num_heads),
                    ffn_mult=int(config.ffn_mult),
                    dropout_rate=float(config.dropout_rate),
                    compute_dtype=cdtype,
                    rngs=rngs,
                )
                for _ in range(int(config.num_layers))
            ]
        )
        self.out_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.num_phase_classes = max(0, int(config.num_phase_classes))
        if self.num_phase_classes > 0:
            self.phase_head = nnx.Linear(d, self.num_phase_classes, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        else:
            self.downbeat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.grouping_head = nnx.Linear(d, NUM_PULSE_GROUPINGS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.written_ts_head = nnx.Linear(d, NUM_WRITTEN_TS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.octave_head = nnx.Linear(d, 3, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        cos, sin = precompute_rope_cos_sin(config.max_beats, d // int(config.num_heads), theta=config.base_rope_theta)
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
        b, _seq_len, _ = x_beats.shape
        dt = x_beats.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(dt)
        x = jnp.where(mask_b[:, :, None], x_beats, jnp.zeros_like(x_beats))

        has_any = jnp.any(mask_b, axis=1, keepdims=True)
        m0_safe = jnp.where(has_any, mask_b[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        mask_safe = jnp.concatenate([m0_safe, mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x)).astype(dt))
        h = self.feat_drop(h, deterministic=deterministic, rngs=rngs)
        h = h * mask_f[:, :, None]

        for cb in self.conv_blocks:
            h = cb(h, mask_f, deterministic=deterministic, rngs=rngs)

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(dt) * mask_f[:, :, None]
        if self.num_phase_classes > 0:
            ph_lg = self.phase_head(h)
            z_rest = ph_lg[..., 1:]
            m_rest = jnp.max(z_rest, axis=-1, keepdims=True)
            lse_rest = jnp.squeeze(m_rest, axis=-1) + jnp.log(
                jnp.maximum(jnp.asarray(1e-30, dtype=z_rest.dtype), jnp.sum(jnp.exp(z_rest - m_rest), axis=-1))
            )
            return {
                "downbeat_logits": ph_lg[..., 0] - lse_rest,
                "phase_logits": ph_lg,
                "grouping_logits": self.grouping_head(h),
                "written_ts_logits": self.written_ts_head(h),
                "octave_logits": self.octave_head(h),
            }
        return {
            "downbeat_logits": self.downbeat_head(h)[..., 0],
            "grouping_logits": self.grouping_head(h),
            "written_ts_logits": self.written_ts_head(h),
            "octave_logits": self.octave_head(h),
        }


BM_ENSEMBLE_ARCH: str = "BeatMetreEnsembleV9b"


@dataclass(frozen=True)
class BeatMetreEnsembleConfig:
    max_beats: int = BM_MAX_BEATS
    feature_dim: int = 138
    compute_dtype: str = "float32"
    member_names: Tuple[str, ...] = ("bm_v9b_conv", "bm_v7c_conv", "bm_v7_rich")
    num_phase_classes: int = 0


class BeatMetreEnsembleNNX(nnx.Module):
    """FP32 fused BeatMetre ensemble matching `p6_9_bm_v9b_conv._blend_equal_n` exactly."""

    def __init__(
        self,
        members: Sequence[nnx.Module],
        config: BeatMetreEnsembleConfig = BeatMetreEnsembleConfig(),
    ) -> None:
        self.config = config
        self.compute_dtype = jnp.float32
        self.members = nnx.List(list(members))

    def __call__(
        self,
        x_beats: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        del rngs
        xb = x_beats.astype(jnp.float32)
        vm = valid_mask.astype(jnp.float32)
        n = len(self.members)
        inv_n = jnp.float32(1.0 / float(n))
        outs = [m(xb, vm, deterministic=deterministic) for m in self.members]

        # Exact `_blend_equal_n` semantics in FP32:
        #   - downbeat: average sigmoid(clip(logit, -30, 30)), clip [1e-6, 1-1e-6], log(p/(1-p))
        #   - octave: average softmax(logit), clip [1e-7, 1.0], renorm by max(1e-12, sum), log(clip(p, 1e-7, 1.0))
        #   - grouping_logits / written_ts_logits: equal-weight logit average
        has_phase = all("phase_logits" in o for o in outs)
        if has_phase:
            ph_p = jnp.zeros_like(outs[0]["phase_logits"], dtype=jnp.float32)
            oct_p = jnp.zeros_like(outs[0]["octave_logits"], dtype=jnp.float32)
            grp_l = jnp.zeros_like(outs[0]["grouping_logits"], dtype=jnp.float32)
            wts_l = jnp.zeros_like(outs[0]["written_ts_logits"], dtype=jnp.float32)
            for o in outs:
                ph_p = ph_p + inv_n * jax.nn.softmax(o["phase_logits"].astype(jnp.float32), axis=-1)
                oct_p = oct_p + inv_n * jax.nn.softmax(o["octave_logits"].astype(jnp.float32), axis=-1)
                grp_l = grp_l + inv_n * o["grouping_logits"].astype(jnp.float32)
                wts_l = wts_l + inv_n * o["written_ts_logits"].astype(jnp.float32)
            ph_p = jnp.clip(ph_p, 1e-7, 1.0)
            ph_p = ph_p / jnp.maximum(jnp.float32(1e-12), jnp.sum(ph_p, axis=-1, keepdims=True))
            ph_l = jnp.log(jnp.clip(ph_p, 1e-7, 1.0))
            db_p = jnp.clip(ph_p[..., 0], 1e-6, 1.0 - 1e-6)
            db_l = jnp.log(db_p / (jnp.float32(1.0) - db_p))
            oct_p = jnp.clip(oct_p, 1e-7, 1.0)
            oct_p = oct_p / jnp.maximum(jnp.float32(1e-12), jnp.sum(oct_p, axis=-1, keepdims=True))
            oct_l = jnp.log(jnp.clip(oct_p, 1e-7, 1.0))
            return {
                "downbeat_logits": db_l,
                "phase_logits": ph_l,
                "grouping_logits": grp_l,
                "written_ts_logits": wts_l,
                "octave_logits": oct_l,
            }

        db_p = jnp.zeros_like(outs[0]["downbeat_logits"], dtype=jnp.float32)
        oct_p = jnp.zeros_like(outs[0]["octave_logits"], dtype=jnp.float32)
        grp_l = jnp.zeros_like(outs[0]["grouping_logits"], dtype=jnp.float32)
        wts_l = jnp.zeros_like(outs[0]["written_ts_logits"], dtype=jnp.float32)
        for o in outs:
            db_l_i = jnp.clip(o["downbeat_logits"].astype(jnp.float32), -30.0, 30.0)
            db_p = db_p + inv_n * jax.nn.sigmoid(db_l_i)
            oct_p = oct_p + inv_n * jax.nn.softmax(o["octave_logits"].astype(jnp.float32), axis=-1)
            grp_l = grp_l + inv_n * o["grouping_logits"].astype(jnp.float32)
            wts_l = wts_l + inv_n * o["written_ts_logits"].astype(jnp.float32)

        db_p = jnp.clip(db_p, 1e-6, 1.0 - 1e-6)
        db_l = jnp.log(db_p / (jnp.float32(1.0) - db_p))

        oct_p = jnp.clip(oct_p, 1e-7, 1.0)
        oct_p = oct_p / jnp.maximum(jnp.float32(1e-12), jnp.sum(oct_p, axis=-1, keepdims=True))
        oct_l = jnp.log(jnp.clip(oct_p, 1e-7, 1.0))

        return {
            "downbeat_logits": db_l,
            "grouping_logits": grp_l,
            "written_ts_logits": wts_l,
            "octave_logits": oct_l,
        }


def save_beat_metre_ensemble_checkpoint(
    path: Path | str,
    member_paths: Sequence[Tuple[str, Path | str]],
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[BeatMetreEnsembleNNX, dict]:
    """Build and persist a fused `BeatMetreEnsembleV9b` checkpoint from trained member `.pkl` paths."""
    members_payload = []
    members_mod = []
    names = []
    max_b = BM_MAX_BEATS
    feat_d = 138
    n_ph = 0
    for name, mp in member_paths:
        pl = pickle.loads(Path(mp).read_bytes())
        raw_cfg = dict(pl["config"])
        raw_cfg["compute_dtype"] = "float32"
        max_b = int(raw_cfg.get("max_beats", max_b))
        feat_d = int(raw_cfg.get("feature_dim", feat_d))
        n_ph = int(raw_cfg.get("num_phase_classes", n_ph) or 0)
        is_v8 = ("conv_layers" in raw_cfg) or ("conv_blocks" in pl.get("params", {}))
        members_payload.append(
            {
                "name": str(name),
                "arch": "BeatMetreTransformerV8NNX" if is_v8 else "BeatMetreTransformerNNX",
                "config": raw_cfg,
                "params": jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), pl["params"]),
                "extra": dict(pl.get("extra", {}) or {}),
            }
        )
        m_obj, _ = load_beat_metre_checkpoint(Path(mp))
        members_mod.append(m_obj)
        names.append(str(name))

    ens_cfg = BeatMetreEnsembleConfig(
        max_beats=max_b,
        feature_dim=feat_d,
        compute_dtype="float32",
        member_names=tuple(names),
        num_phase_classes=n_ph,
    )
    ens = BeatMetreEnsembleNNX(members_mod, ens_cfg)
    ens_extra = dict(extra or {})
    ens_extra["member_names"] = list(names)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": BM_ENSEMBLE_ARCH,
        "config": asdict(ens_cfg),
        "members": members_payload,
        "extra": ens_extra,
    }
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(p)
    return ens, ens_extra


_RETIRED_BM_PARAM_KEYS = frozenset(
    {"grouping_change_head", "written_change_head", "transition_mlp_in", "transition_mlp_out"}
)


def _instantiate_bm_member(
    raw_cfg_in: Mapping[str, Any],
    raw_params_in: Mapping[str, Any],
    *,
    force_v8: Optional[bool] = None,
    allow_legacy_downbeat_init: bool = False,
) -> nnx.Module:
    is_v8 = (
        bool(force_v8)
        if force_v8 is not None
        else (("conv_layers" in raw_cfg_in) or ("conv_blocks" in raw_params_in))
    )
    if is_v8:
        rc = {k: v for k, v in raw_cfg_in.items() if k in BeatMetreV8Config.__dataclass_fields__}
        rc["compute_dtype"] = "float32"
        model: nnx.Module = BeatMetreTransformerV8NNX(BeatMetreV8Config(**rc), rngs=nnx.Rngs(0))
        rp = dict(raw_params_in)
    else:
        rc = {k: v for k, v in raw_cfg_in.items() if k in BeatMetreConfig.__dataclass_fields__}
        rc["compute_dtype"] = "float32"
        model = BeatMetreTransformerNNX(BeatMetreConfig(**rc), rngs=nnx.Rngs(0))
        rp = {k: v for k, v in raw_params_in.items() if k not in _RETIRED_BM_PARAM_KEYS}
    n_ph = int(rc.get("num_phase_classes", 0) or 0)
    if n_ph > 0 and "phase_head" not in rp:
        if not allow_legacy_downbeat_init or "downbeat_head" not in rp:
            raise ValueError(
                f"BeatMetre checkpoint declares num_phase_classes={n_ph} but is missing 'phase_head'"
            )
        db_h = rp.pop("downbeat_head")
        db_k = np.asarray(db_h["kernel"], dtype=np.float32)
        db_b = np.asarray(db_h["bias"], dtype=np.float32)
        ph_k = np.zeros((db_k.shape[0], n_ph), dtype=np.float32)
        ph_k[:, 0] = db_k[:, 0]
        ph_b = np.full((n_ph,), -math.log(max(1, n_ph - 1)), dtype=np.float32)
        ph_b[0] = float(db_b[0])
        rp["phase_head"] = {"kernel": ph_k, "bias": ph_b}
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), rp)
    nnx.replace_by_pure_dict(params, loaded)
    return nnx.merge(graphdef, params, rest)


def load_beat_metre_checkpoint(path: Path) -> Tuple[nnx.Module, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    extra = dict(payload.get("extra", {}) or {})
    if payload.get("arch") == BM_ENSEMBLE_ARCH:
        raw_cfg = {k: v for k, v in payload["config"].items() if k in BeatMetreEnsembleConfig.__dataclass_fields__}
        if "member_names" in raw_cfg:
            raw_cfg["member_names"] = tuple(raw_cfg["member_names"])
        raw_cfg["compute_dtype"] = "float32"
        ens_cfg = BeatMetreEnsembleConfig(**raw_cfg)
        members = [
            _instantiate_bm_member(
                m["config"],
                m["params"],
                force_v8=(m.get("arch") == "BeatMetreTransformerV8NNX"),
            )
            for m in payload["members"]
        ]
        return BeatMetreEnsembleNNX(members, ens_cfg), extra
    model = _instantiate_bm_member(payload["config"], payload["params"])
    return model, extra


def _merge_matching_param_dict(
    dst: dict,
    src: Mapping[Any, Any],
    prefix: str = "",
    *,
    allow_missing_top_prefixes: Tuple[str, ...] = ("local_",),
) -> None:
    """Recursively copy matching array leaves from `src` into `dst` (for v5->v7a & v7a->v7b warm-start)."""
    if prefix:
        extra_keys = sorted(str(k) for k in src.keys() if k not in dst)
        if extra_keys:
            raise ValueError(
                f"Checkpoint param subtree {prefix!r} has unexpected keys not in target: {extra_keys}"
            )
    for k, dv in dst.items():
        p_name = f"{prefix}.{k}" if prefix else str(k)
        if k not in src:
            if (not prefix) and any(str(k).startswith(pfx) for pfx in allow_missing_top_prefixes):
                continue
            raise ValueError(f"--init-from-ckpt missing required global parameter {p_name!r}")
        sv = src[k]
        if isinstance(dv, dict):
            if not isinstance(sv, Mapping):
                raise ValueError(f"Checkpoint param subtree {p_name!r} expected dict, got {type(sv).__name__}")
            _merge_matching_param_dict(dv, sv, prefix=p_name, allow_missing_top_prefixes=())
        else:
            arr = np.asarray(sv, dtype=np.float32)
            if tuple(arr.shape) != tuple(dv.shape):
                raise ValueError(
                    f"Checkpoint param {p_name!r} shape mismatch: checkpoint {arr.shape} vs target {tuple(dv.shape)}"
                )
            dst[k] = jnp.asarray(arr, dtype=jnp.float32)


def load_or_init_beat_metre_v7(
    init_from_ckpt: Optional[Path],
    target_cfg: BeatMetreConfig,
    *,
    rngs: nnx.Rngs,
) -> Tuple[BeatMetreTransformerNNX, dict]:
    """Initialize a BeatMetre model cleanly or warm-start global (v5) / full (v7a) weights from `init_from_ckpt`."""
    model = BeatMetreTransformerNNX(target_cfg, rngs=rngs)
    if init_from_ckpt is None:
        return model, {}
    with Path(init_from_ckpt).open("rb") as f:
        payload = pickle.load(f)
    src_cfg = payload.get("config", {}) or {}
    src_global_dim = int(src_cfg.get("global_feature_dim") or src_cfg.get("feature_dim", 0) or 0)
    tgt_global_dim = (
        int(target_cfg.global_feature_dim) if int(target_cfg.global_feature_dim) > 0 else int(target_cfg.feature_dim)
    )
    if src_global_dim != tgt_global_dim:
        raise ValueError(
            f"--init-from-ckpt global feature dim {src_global_dim} != target global dim {tgt_global_dim}"
        )
    if "num_layers" in src_cfg and int(src_cfg["num_layers"]) != int(target_cfg.num_layers):
        raise ValueError(
            f"--init-from-ckpt num_layers {int(src_cfg['num_layers'])} != target num_layers {int(target_cfg.num_layers)}"
        )
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    dst_pure = nnx.to_pure_dict(params)
    raw_src = {k: v for k, v in payload["params"].items() if k not in _RETIRED_BM_PARAM_KEYS}
    _merge_matching_param_dict(dst_pure, raw_src)
    nnx.replace_by_pure_dict(params, dst_pure)
    model = nnx.merge(graphdef, params, rest)
    return model, dict(payload.get("extra", {}) or {})


def _param_path_parts(path: Sequence[Any]) -> Tuple[str, ...]:
    parts: List[str] = []
    for elem in path:
        if hasattr(elem, "name") and elem.name is not None:
            parts.append(str(elem.name))
        elif hasattr(elem, "key") and elem.key is not None:
            parts.append(str(elem.key))
        elif hasattr(elem, "idx") and elem.idx is not None:
            parts.append(str(elem.idx))
        else:
            parts.append(str(elem))
    return tuple(parts)


def build_beat_metre_stage_optimizer(
    params_state: Any,
    *,
    train_stage: str,
    schedule: optax.Schedule,
    num_layers: int,
    trunk_ft_scale: float = 0.30,
    weight_decay: float = 1e-2,
    grad_clip_norm: float = 1.0,
) -> Tuple[optax.GradientTransformation, Any]:
    """Build stage-specific optimizer & exact leaf label tree (`trainable` / `trunk_ft` / `frozen`)."""
    stage = str(train_stage).strip().lower()
    if stage not in ("scratch", "v7a", "v7b"):
        raise ValueError(f"Unsupported train_stage={train_stage!r} (expected scratch|v7a|v7b)")

    last_block_key = str(max(0, int(num_layers) - 1))

    def _classify(path: Sequence[Any], _leaf: Any) -> str:
        parts = _param_path_parts(path)
        top = parts[0] if parts else ""
        if stage == "scratch":
            return "trainable"
        if top.startswith("local_"):
            return "trainable"
        if stage == "v7a":
            return "frozen"
        # stage == "v7b": unfreeze local_* + blocks[-1], out_norm, grouping_head, written_ts_head
        if top in ("out_norm", "grouping_head", "written_ts_head"):
            return "trunk_ft"
        if top == "blocks" and len(parts) > 1 and parts[1] == last_block_key:
            return "trunk_ft"
        return "frozen"

    param_labels = jax.tree_util.tree_map_with_path(_classify, params_state)
    if not any(lbl != "frozen" for lbl in jax.tree_util.tree_leaves(param_labels)):
        raise ValueError(f"train_stage={stage!r} produced zero trainable parameters")
    if stage == "scratch":
        return build_muon_optimizer(schedule, weight_decay=2e-2, grad_clip_norm=grad_clip_norm), param_labels

    local_tx = optax.chain(
        optax.clip_by_global_norm(float(grad_clip_norm)),
        optax.adamw(learning_rate=schedule, weight_decay=float(weight_decay)),
    )
    if stage == "v7a":
        tx = optax.multi_transform(
            {"trainable": local_tx, "frozen": optax.set_to_zero()},
            param_labels,
        )
        return tx, param_labels

    def _trunk_sched(count: Any) -> Any:
        return float(trunk_ft_scale) * schedule(count)

    trunk_tx = optax.chain(
        optax.clip_by_global_norm(float(grad_clip_norm)),
        optax.adamw(learning_rate=_trunk_sched, weight_decay=float(weight_decay)),
    )
    tx = optax.multi_transform(
        {"trainable": local_tx, "trunk_ft": trunk_tx, "frozen": optax.set_to_zero()},
        param_labels,
    )
    return tx, param_labels


def _probs_sym_js(pa: jax.Array, pb: jax.Array) -> jax.Array:
    """Symmetric Jensen-Shannon divergence between probability vectors `[..., C]`."""
    pa_f = pa.astype(jnp.float32)
    pb_f = pb.astype(jnp.float32)
    pa_s = jnp.maximum(1e-7, pa_f)
    pb_s = jnp.maximum(1e-7, pb_f)
    m_s = jnp.maximum(1e-7, 0.5 * (pa_f + pb_f))
    log_m = jnp.log(m_s)
    return 0.5 * (jnp.sum(pa_f * (jnp.log(pa_s) - log_m), axis=-1) + jnp.sum(pb_f * (jnp.log(pb_s) - log_m), axis=-1))


def _symmetric_js_divergence(
    logits_a: jax.Array,
    logits_b: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Compute masked symmetric Jensen-Shannon divergence between two logit tensors `[B, N, C]`."""
    log_pa = jax.nn.log_softmax(logits_a.astype(jnp.float32), axis=-1)
    log_pb = jax.nn.log_softmax(logits_b.astype(jnp.float32), axis=-1)
    pa = jnp.exp(log_pa)
    pb = jnp.exp(log_pb)
    m = jnp.maximum(1e-7, 0.5 * (pa + pb))
    log_m = jnp.log(m)
    kl_am = jnp.sum(pa * (log_pa - log_m), axis=-1)
    kl_bm = jnp.sum(pb * (log_pb - log_m), axis=-1)
    js = 0.5 * (kl_am + kl_bm)
    return jnp.sum(js * mask) / jnp.maximum(1.0, jnp.sum(mask))


def compute_beat_metre_loss(
    model: BeatMetreTransformerNNX,
    batch: Dict[str, jax.Array],
    *,
    deterministic: bool = False,
    rngs: Optional[nnx.Rngs] = None,
    jitter_consistency_weight: float = 0.0,
    w_downbeat: Optional[float] = None,
    w_grouping: Optional[float] = None,
    w_written_ts: Optional[float] = None,
    w_octave: Optional[float] = None,
    w_seg: float = 0.0,
    w_bnd: float = 0.0,
    w_neg_bnd: float = 0.0,
    bnd_margin: float = 0.5,
    w_kl_anchor: float = 0.0,
    ref_out: Optional[Dict[str, jax.Array]] = None,
    global_deterministic: Optional[bool] = None,
    stop_global_grad: bool = False,
    return_v7_metrics: bool = False,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Multi-task loss for BeatMetreTransformerNNX (per-beat heads, segment balance, +/- boundaries, & jitter)."""
    cdtype = model.compute_dtype if model.compute_dtype is not None else jnp.float32
    eff_w_db = float(1.00 if w_downbeat is None else w_downbeat)
    eff_w_grp = float(0.70 if w_grouping is None else w_grouping)
    eff_w_wts = float(0.50 if w_written_ts is None else w_written_ts)
    eff_w_oct = float(0.65 if w_octave is None else w_octave)

    x = batch["x_beats"].astype(cdtype)
    v_mask = batch["valid_mask"].astype(jnp.float32)
    m_mask = batch["metre_mask"].astype(jnp.float32) * v_mask  # 1 only on true aligned 1x beats
    o_mask = (batch["octave_mask"].astype(jnp.float32) if "octave_mask" in batch else v_mask) * v_mask
    is_v8_model = isinstance(model, BeatMetreTransformerV8NNX)
    if is_v8_model:
        out = model(x, v_mask, deterministic=deterministic, rngs=rngs)
    else:
        out = model(
            x,
            v_mask,
            deterministic=deterministic,
            rngs=rngs,
            global_deterministic=global_deterministic,
            stop_global_grad=stop_global_grad,
        )

    # 1. Downbeat phase BCE (mildly balanced pos weight = 2.0 so 3/4 and 4/4 downbeats stay crisp)
    db_lg = out["downbeat_logits"].astype(jnp.float32)
    db_tgt = batch["downbeat"].astype(jnp.float32)
    db_bce = optax.sigmoid_binary_cross_entropy(db_lg, db_tgt)
    db_w = jnp.where(db_tgt > 0.5, 2.0, 1.0) * m_mask
    loss_db = jnp.sum(db_bce * db_w) / jnp.maximum(1.0, jnp.sum(db_w))

    # 2. Whole-piece pulse grouping (10-way, label smoothing 0.05)
    grp_lg = out["grouping_logits"].astype(jnp.float32)
    grp_oh = jax.nn.one_hot(batch["grouping"], NUM_PULSE_GROUPINGS)
    grp_sm = grp_oh * 0.95 + (0.05 / float(NUM_PULSE_GROUPINGS))
    grp_ce = optax.softmax_cross_entropy(grp_lg, grp_sm)
    loss_grp = jnp.sum(grp_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    # 3. Note-density-aware written TS (18-way, label smoothing 0.05)
    wts_lg = out["written_ts_logits"].astype(jnp.float32)
    wts_oh = jax.nn.one_hot(batch["written_ts"], NUM_WRITTEN_TS)
    wts_sm = wts_oh * 0.95 + (0.05 / float(NUM_WRITTEN_TS))
    wts_ce = optax.softmax_cross_entropy(wts_lg, wts_sm)
    loss_wts = jnp.sum(wts_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    # 4. Tempo-octave classification (0.5x / 1x / 2x) over valid octave-labeled beats
    oct_lg = out["octave_logits"].astype(jnp.float32)
    oct_oh = jax.nn.one_hot(batch["octave"], 3)
    oct_sm = oct_oh * 0.96 + (0.04 / 3.0)
    oct_ce = optax.softmax_cross_entropy(oct_lg, oct_sm)
    loss_oct = jnp.sum(oct_ce * o_mask) / jnp.maximum(1.0, jnp.sum(o_mask))

    # 5. Optional paired audio-jitter consistency regularization (always deterministic=True on both clean & jitter!)
    loss_jit = jnp.asarray(0.0, dtype=jnp.float32)
    j_weight = float(jitter_consistency_weight)
    if j_weight > 0.0 and "x_beats_jitter" in batch:
        if is_v8_model:
            out_c_det = out if deterministic else model(x, v_mask, deterministic=True)
            x_j = batch["x_beats_jitter"].astype(cdtype)
            out_j_det = model(x_j, v_mask, deterministic=True)
        else:
            out_c_det = (
                out
                if (deterministic and (global_deterministic is None or bool(global_deterministic)))
                else model(
                    x,
                    v_mask,
                    deterministic=True,
                    global_deterministic=True,
                    stop_global_grad=stop_global_grad,
                )
            )
            x_j = batch["x_beats_jitter"].astype(cdtype)
            out_j_det = model(
                x_j,
                v_mask,
                deterministic=True,
                global_deterministic=True,
                stop_global_grad=stop_global_grad,
            )
        js_grp = _symmetric_js_divergence(out_c_det["grouping_logits"], out_j_det["grouping_logits"], m_mask)
        js_wts = _symmetric_js_divergence(out_c_det["written_ts_logits"], out_j_det["written_ts_logits"], m_mask)
        loss_jit = 0.5 * (js_grp + js_wts)

    total = (
        eff_w_db * loss_db
        + eff_w_grp * loss_grp
        + eff_w_wts * loss_wts
        + eff_w_oct * loss_oct
        + j_weight * loss_jit
    )

    aux: Dict[str, jax.Array] = {
        "total": total,
        "downbeat": loss_db,
        "grouping": loss_grp,
        "written_ts": loss_wts,
        "octave": loss_oct,
        "jitter_consistency": loss_jit,
    }

    want_v7_aux = bool(
        return_v7_metrics
        or float(w_seg) > 0.0
        or float(w_bnd) > 0.0
        or float(w_neg_bnd) > 0.0
        or float(w_kl_anchor) > 0.0
    )
    if not want_v7_aux:
        return total, aux

    # 6. L_seg: Per-piece normalized segment-balanced CE (strictly over segments with >=2 valid aligned beats)
    loss_seg = jnp.asarray(0.0, dtype=jnp.float32)
    if float(w_seg) > 0.0 and "seg_ids" in batch and "seg_valid" in batch and "seg_weights" in batch:
        seg_ids = batch["seg_ids"].astype(jnp.int32)
        seg_valid = batch["seg_valid"].astype(jnp.float32)
        seg_weights = batch["seg_weights"].astype(jnp.float32)
        s_range = jnp.arange(BM_MAX_SEGS, dtype=jnp.int32)[None, None, :]
        seg_mask = (seg_ids[:, :, None] == s_range).astype(jnp.float32) * m_mask[:, :, None]
        seg_cnt = jnp.sum(seg_mask, axis=1)
        beat_ce = 0.5 * (grp_ce + wts_ce)
        seg_ce_mean = jnp.sum(beat_ce[:, :, None] * seg_mask, axis=1) / jnp.maximum(1.0, seg_cnt)
        w_bs = seg_valid * seg_weights * (seg_cnt >= 1.5).astype(jnp.float32)
        w_piece = jnp.sum(w_bs, axis=1)
        has_piece = (w_piece > 0.5).astype(jnp.float32)
        piece_seg_ce = jnp.sum(seg_ce_mean * w_bs, axis=1) / jnp.maximum(1e-6, w_piece)
        loss_seg = jnp.sum(piece_seg_ce * has_piece) / jnp.maximum(1.0, jnp.sum(has_piece))

    # 7. L_bnd: Destination-specific clipped-window log_softmax hinge (written always when w_old!=w_new; grouping ONLY when g_old!=g_new)
    loss_bnd = jnp.asarray(0.0, dtype=jnp.float32)
    seq_len = x.shape[1]
    beat_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, None, :]
    log_p_grp = jax.nn.log_softmax(grp_lg, axis=-1)
    log_p_wts = jax.nn.log_softmax(wts_lg, axis=-1)
    if float(w_bnd) > 0.0 and "pos_bnds" in batch:
        pb = batch["pos_bnds"].astype(jnp.int32)
        p_pre_lo, p_pre_hi = pb[..., 0], pb[..., 1]
        p_post_lo, p_post_hi = pb[..., 2], pb[..., 3]
        g_old, g_new = pb[..., 4], pb[..., 5]
        w_old, w_new = pb[..., 6], pb[..., 7]
        p_valid = (pb[..., 8] > 0).astype(jnp.float32)

        pre_m = ((beat_idx >= p_pre_lo[:, :, None]) & (beat_idx < p_pre_hi[:, :, None])).astype(jnp.float32) * m_mask[:, None, :]
        post_m = ((beat_idx >= p_post_lo[:, :, None]) & (beat_idx < p_post_hi[:, :, None])).astype(jnp.float32) * m_mask[:, None, :]
        pre_cnt = jnp.sum(pre_m, axis=-1)
        post_cnt = jnp.sum(post_m, axis=-1)
        both_ok = p_valid * ((pre_cnt >= 1.5) & (post_cnt >= 1.5)).astype(jnp.float32)

        # Clipped-window mean log_softmax
        lp_pre_w = jnp.einsum("bnc,bkn->bkc", log_p_wts, pre_m) / jnp.maximum(1.0, pre_cnt[:, :, None])
        lp_post_w = jnp.einsum("bnc,bkn->bkc", log_p_wts, post_m) / jnp.maximum(1.0, post_cnt[:, :, None])
        oh_w_old = jax.nn.one_hot(w_old, NUM_WRITTEN_TS)
        oh_w_new = jax.nn.one_hot(w_new, NUM_WRITTEN_TS)
        pre_diff_w = jnp.sum(lp_pre_w * (oh_w_old - oh_w_new), axis=-1)
        post_diff_w = jnp.sum(lp_post_w * (oh_w_new - oh_w_old), axis=-1)
        hinge_w = 0.5 * (jax.nn.relu(float(bnd_margin) - pre_diff_w) + jax.nn.relu(float(bnd_margin) - post_diff_w))
        w_act = both_ok * (w_old != w_new).astype(jnp.float32)

        lp_pre_g = jnp.einsum("bnc,bkn->bkc", log_p_grp, pre_m) / jnp.maximum(1.0, pre_cnt[:, :, None])
        lp_post_g = jnp.einsum("bnc,bkn->bkc", log_p_grp, post_m) / jnp.maximum(1.0, post_cnt[:, :, None])
        oh_g_old = jax.nn.one_hot(g_old, NUM_PULSE_GROUPINGS)
        oh_g_new = jax.nn.one_hot(g_new, NUM_PULSE_GROUPINGS)
        pre_diff_g = jnp.sum(lp_pre_g * (oh_g_old - oh_g_new), axis=-1)
        post_diff_g = jnp.sum(lp_post_g * (oh_g_new - oh_g_old), axis=-1)
        hinge_g = 0.5 * (jax.nn.relu(float(bnd_margin) - pre_diff_g) + jax.nn.relu(float(bnd_margin) - post_diff_g))
        g_act = both_ok * (g_old != g_new).astype(jnp.float32)

        loss_bnd = (jnp.sum(hinge_w * w_act) + jnp.sum(hinge_g * g_act)) / jnp.maximum(
            1.0, jnp.sum(w_act) + jnp.sum(g_act)
        )

    # 8. L_neg_bnd: Symmetric JS between masked-mean pre and post distributions at hard-negative downbeats
    loss_neg_bnd = jnp.asarray(0.0, dtype=jnp.float32)
    p_grp = jnp.exp(log_p_grp)
    p_wts = jnp.exp(log_p_wts)
    if float(w_neg_bnd) > 0.0 and "neg_bnds" in batch:
        nb = batch["neg_bnds"].astype(jnp.int32)
        n_pre_lo, n_pre_hi = nb[..., 0], nb[..., 1]
        n_post_lo, n_post_hi = nb[..., 2], nb[..., 3]
        n_valid = (nb[..., 4] > 0).astype(jnp.float32)

        n_pre_m = ((beat_idx >= n_pre_lo[:, :, None]) & (beat_idx < n_pre_hi[:, :, None])).astype(jnp.float32) * m_mask[:, None, :]
        n_post_m = ((beat_idx >= n_post_lo[:, :, None]) & (beat_idx < n_post_hi[:, :, None])).astype(jnp.float32) * m_mask[:, None, :]
        n_pre_cnt = jnp.sum(n_pre_m, axis=-1)
        n_post_cnt = jnp.sum(n_post_m, axis=-1)
        n_ok = n_valid * ((n_pre_cnt >= 1.5) & (n_post_cnt >= 1.5)).astype(jnp.float32)

        p_pre_g = jnp.einsum("bnc,bkn->bkc", p_grp, n_pre_m) / jnp.maximum(1.0, n_pre_cnt[:, :, None])
        p_post_g = jnp.einsum("bnc,bkn->bkc", p_grp, n_post_m) / jnp.maximum(1.0, n_post_cnt[:, :, None])
        p_pre_w = jnp.einsum("bnc,bkn->bkc", p_wts, n_pre_m) / jnp.maximum(1.0, n_pre_cnt[:, :, None])
        p_post_w = jnp.einsum("bnc,bkn->bkc", p_wts, n_post_m) / jnp.maximum(1.0, n_post_cnt[:, :, None])
        js_neg = 0.5 * (_probs_sym_js(p_pre_g, p_post_g) + _probs_sym_js(p_pre_w, p_post_w))
        loss_neg_bnd = jnp.sum(js_neg * n_ok) / jnp.maximum(1.0, jnp.sum(n_ok))

    # 9. v7b KL anchor toward reference v5 downbeat & octave predictions over valid mask
    loss_kl_anchor = jnp.asarray(0.0, dtype=jnp.float32)
    if float(w_kl_anchor) > 0.0 and ref_out is not None:
        ref_db_p = jax.lax.stop_gradient(jax.nn.sigmoid(ref_out["downbeat_logits"].astype(jnp.float32)))
        log_cur_db = jax.nn.log_sigmoid(db_lg)
        log_cur_not_db = jax.nn.log_sigmoid(-db_lg)
        kl_db = ref_db_p * (jnp.log(jnp.maximum(1e-7, ref_db_p)) - log_cur_db) + (1.0 - ref_db_p) * (
            jnp.log(jnp.maximum(1e-7, 1.0 - ref_db_p)) - log_cur_not_db
        )
        log_ref_oct = jax.lax.stop_gradient(jax.nn.log_softmax(ref_out["octave_logits"].astype(jnp.float32), axis=-1))
        ref_oct_p = jnp.exp(log_ref_oct)
        log_cur_oct = jax.nn.log_softmax(oct_lg, axis=-1)
        kl_oct = jnp.sum(ref_oct_p * (log_ref_oct - log_cur_oct), axis=-1)
        loss_kl_anchor = 0.5 * (
            jnp.sum(kl_db * v_mask) / jnp.maximum(1.0, jnp.sum(v_mask))
            + jnp.sum(kl_oct * v_mask) / jnp.maximum(1.0, jnp.sum(v_mask))
        )

    # Non-backpropped logging metrics: unsmoothed WTS NLL & incompatible (grouping, written_ts) mass
    wts_nll_vec = optax.softmax_cross_entropy_with_integer_labels(wts_lg, batch["written_ts"].astype(jnp.int32))
    raw_wts_nll = jax.lax.stop_gradient(jnp.sum(wts_nll_vec * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask)))
    compat_tbl = jnp.asarray(_COMPAT_GRP_WTS_MASK, dtype=jnp.float32)
    compat_p = jnp.einsum("bng,gw,bnw->bn", p_grp, compat_tbl, p_wts)
    incompat_mass = jax.lax.stop_gradient(
        jnp.sum((1.0 - compat_p) * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))
    )

    total_v7 = (
        total
        + float(w_seg) * loss_seg
        + float(w_bnd) * loss_bnd
        + float(w_neg_bnd) * loss_neg_bnd
        + float(w_kl_anchor) * loss_kl_anchor
    )
    aux["total"] = total_v7
    aux["seg_ce"] = loss_seg
    aux["bnd_hinge"] = loss_bnd
    aux["neg_bnd_js"] = loss_neg_bnd
    aux["kl_anchor"] = loss_kl_anchor
    aux["wts_raw_nll"] = raw_wts_nll
    aux["incompat_mass"] = incompat_mass
    return total_v7, aux


# ---------------------------------------------------------------------------
# Training Data Builder & Self-Contained Fast GPU Training CLI
ALIGNMENT_VERSION = "v2_direct_transition_proj"
DEFAULT_OFFSET_SEMANTICS = "est_beat_sec_direct_v2"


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


def _compute_ref_beat_phases(
    ref_arr: np.ndarray,
    ref_db: np.ndarray,
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
) -> np.ndarray:
    """Compute normalized `[0, 1)` within-bar beat phase for each reference beat."""
    n_r = len(ref_arr)
    phases = np.zeros((n_r,), dtype=np.float32)
    if n_r == 0:
        return phases
    bpb_arr = np.full((n_r,), 4, dtype=np.int32)
    if time_signatures:
        sorted_ts = sorted(time_signatures, key=lambda x: x[0])
        for si, (t_s, ts_obj, ann_bpb) in enumerate(sorted_ts):
            t_e = sorted_ts[si + 1][0] if (si + 1 < len(sorted_ts)) else 1e18
            lo = -1e18 if si == 0 else t_s - 0.02
            sel = (ref_arr >= lo) & (ref_arr < t_e - 0.02)
            bpb_val = int(ann_bpb) if int(ann_bpb) > 0 else max(1, int(ts_obj.numerator))
            bpb_arr[sel] = bpb_val

    db_indices = np.flatnonzero(ref_db > 0.5)
    if len(db_indices) == 0:
        for k in range(n_r):
            bpb = max(1, int(bpb_arr[k]))
            phases[k] = float(k % bpb) / float(bpb)
        return phases

    last_db = int(db_indices[0])
    for k in range(n_r):
        if ref_db[k] > 0.5:
            last_db = k
        bpb = max(1, int(bpb_arr[k]))
        phases[k] = float((k - last_db) % bpb) / float(bpb)
    return phases


def project_ts_transitions(
    est_arr: np.ndarray,
    ref_arr: np.ndarray,
    ref_grp: np.ndarray,
    ref_wts: np.ndarray,
    *,
    ref_beat_types: Optional[Sequence[str]] = None,
    tol_ibi_frac: float = 0.65,
    window_beats: int = 4,
    max_cands_per_transition: int = 12,
) -> Tuple[list[Tuple[int, int]], np.ndarray, list[int]]:
    """Project ground-truth TS/grouping change beats directly onto estimated beats.

    Uses `±tol_ibi_frac * local_ref_ibi` tolerance and exact monotonic DP per overlapping
    transition component so distinct transitions only collapse onto the same estimated beat
    when physically impossible within `<1` estimated beat or `>1.5x` octave mismatch.

    Returns:
        `(projected, ts_chg_win, eligible_transitions)` where `projected` is a list of
        `(r_chg, e_chg)` tuples, `ts_chg_win` marks `±window_beats` around each `e_chg`,
        and `eligible_transitions` lists all non-`bR` transition beat indices in `ref_arr`.
    """
    n_e, n_r = len(est_arr), len(ref_arr)
    ts_chg_win = np.zeros((n_e,), dtype=np.float32)
    if n_e < 2 or n_r < 2:
        return [], ts_chg_win, []

    ref_raw = np.maximum(0.05, np.diff(ref_arr))
    r_chgs = [
        r for r in range(1, n_r)
        if (ref_grp[r] != ref_grp[r - 1] or ref_wts[r] != ref_wts[r - 1])
    ]
    if ref_beat_types is not None:
        r_chgs = [
            r for r in r_chgs
            if not (
                (r < len(ref_beat_types) and ref_beat_types[r] == "bR")
                or (r - 1 < len(ref_beat_types) and ref_beat_types[r - 1] == "bR")
            )
        ]
    if not r_chgs:
        return [], ts_chg_win, []

    cand_entries: list[Tuple[int, list[Tuple[int, float]], int, int]] = []
    for r in r_chgs:
        t_r = float(ref_arr[r])
        loc_ibi = float(np.median(ref_raw[max(0, r - 1) : min(n_r - 1, r + 1)]))
        tol = float(tol_ibi_frac) * max(0.05, loc_ibi)
        lo_e = int(np.searchsorted(est_arr, t_r - tol, side="left"))
        hi_e = int(np.searchsorted(est_arr, t_r + tol, side="right"))
        cands = [(e, abs(float(est_arr[e]) - t_r)) for e in range(lo_e, hi_e)]
        if not cands:
            continue
        cands.sort(key=lambda x: (x[1], x[0]))
        if len(cands) > max_cands_per_transition:
            cands = cands[:max_cands_per_transition]
        cands.sort(key=lambda x: x[0])
        cand_entries.append((r, cands, cands[0][0], cands[-1][0]))

    if not cand_entries:
        return [], ts_chg_win, r_chgs

    # Partition consecutive non-empty entries whose estimated-beat candidate spans overlap
    components: list[list[Tuple[int, list[Tuple[int, float]]]]] = []
    cur_comp: list[Tuple[int, list[Tuple[int, float]]]] = [(cand_entries[0][0], cand_entries[0][1])]
    cur_max_e = cand_entries[0][3]
    for r, cands, c_min_e, c_max_e in cand_entries[1:]:
        if c_min_e <= cur_max_e:
            cur_comp.append((r, cands))
            cur_max_e = max(cur_max_e, c_max_e)
        else:
            components.append(cur_comp)
            cur_comp = [(r, cands)]
            cur_max_e = c_max_e
    components.append(cur_comp)

    projected: list[Tuple[int, int]] = []
    for comp in components:
        if len(comp) == 1:
            r0, cands0 = comp[0]
            e_best = min(cands0, key=lambda x: (x[1], x[0]))[0]
            projected.append((r0, e_best))
            continue

        # Exact DP over component maximizing (strict_monotonic_steps, -collapse_cnt, -skip_cnt, -sum_dist)
        # Strictly forbids backwards steps (cur_e < prev_e).
        dp: dict[int, Tuple[Tuple[int, int, int, float], list[Tuple[int, int]]]] = {}
        r0, cands0 = comp[0]
        for e, dist in cands0:
            dp[e] = ((0, 0, 0, -dist), [(r0, e)])

        for r_t, cands_t in comp[1:]:
            nxt_dp: dict[int, Tuple[Tuple[int, int, int, float], list[Tuple[int, int]]]] = {}
            for cur_e, cur_dist in cands_t:
                best_state = None
                for prev_e, (prev_score, prev_path) in dp.items():
                    if cur_e < prev_e:
                        continue
                    s_cnt, c_neg, sk_neg, d_neg = prev_score
                    if cur_e > prev_e:
                        cand_score = (s_cnt + 1, c_neg, sk_neg, d_neg - cur_dist)
                    else:
                        cand_score = (s_cnt, c_neg - 1, sk_neg, d_neg - cur_dist)
                    if best_state is None or cand_score > best_state[0]:
                        best_state = (cand_score, prev_path + [(r_t, cur_e)])
                if best_state is not None:
                    nxt_dp[cur_e] = best_state
            if not nxt_dp:
                # Non-decreasing carry-over skip if every prev_e strictly exceeded max(cands_t)
                for prev_e, (prev_score, prev_path) in dp.items():
                    s_cnt, c_neg, sk_neg, d_neg = prev_score
                    nxt_dp[prev_e] = ((s_cnt, c_neg, sk_neg - 1, d_neg), list(prev_path))
            dp = nxt_dp

        best_end = max(dp.values(), key=lambda v: v[0])[1]
        for pair_re in best_end:
            projected.append(pair_re)

    wb = max(0, int(window_beats))
    for _r, e_chg in projected:
        lo = max(0, e_chg - wb)
        hi = min(n_e, e_chg + wb + 1)
        ts_chg_win[lo:hi] = 1.0
    return projected, ts_chg_win, r_chgs


def _align_predicted_grid_targets(
    est_beats: Sequence[float],
    ref_beats: Sequence[float],
    ref_downbeats: Sequence[float],
    ref_time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    *,
    ref_beat_types: Optional[Sequence[str]] = None,
    tol_sec: float = 0.070,
    return_details: bool = False,
):
    """Directly match predicted beats to reference beats and project TS transitions.

    Replaces midpoint-interval anchoring and duplicated end-IBI estimation with direct
    beat-timestamp nearest matching, symmetric incoming/outgoing local IBIs, local-IBI
    scaled tolerances, one-sided verified-`1x` tempo-jump rescue, and dedicated
    `project_ts_transitions` alignment.

    Returns:
        `(db_tgt, grp_tgt, wts_tgt, metre_mask, oct_tgt, oct_mask)` when
        `return_details=False` (default), or adds a 7th `details` dict when
        `return_details=True` with `"beat_phase"`, `"octave_ratio"`, `"ts_change"`,
        `"projected_transitions"`, `"eligible_transitions"`, `"matched_ref_indices"`,
        and `"alignment_version"`.
    """
    n_e = len(est_beats)
    db_tgt = np.zeros((n_e,), dtype=np.float32)
    grp_tgt = np.zeros((n_e,), dtype=np.int32)
    wts_tgt = np.zeros((n_e,), dtype=np.int32)
    metre_mask = np.zeros((n_e,), dtype=np.float32)
    oct_tgt = np.full((n_e,), OCTAVE_ONE, dtype=np.int32)
    oct_mask = np.zeros((n_e,), dtype=np.float32)
    beat_phase = np.zeros((n_e,), dtype=np.float32)
    oct_ratio = np.ones((n_e,), dtype=np.float32)
    ts_chg_win = np.zeros((n_e,), dtype=np.float32)
    k_match = np.full((n_e,), -1, dtype=np.int32)

    if n_e < 2 or len(ref_beats) < 2:
        if return_details:
            return db_tgt, grp_tgt, wts_tgt, metre_mask, oct_tgt, oct_mask, {
                "beat_phase": beat_phase,
                "octave_ratio": oct_ratio,
                "ts_change": ts_chg_win,
                "projected_transitions": [],
                "eligible_transitions": [],
                "matched_ref_indices": k_match,
                "alignment_version": ALIGNMENT_VERSION,
            }
        return db_tgt, grp_tgt, wts_tgt, metre_mask, oct_tgt, oct_mask

    est_arr = np.asarray(est_beats, dtype=np.float64)
    ref_arr = np.asarray(ref_beats, dtype=np.float64)
    n_r = len(ref_arr)
    ref_db, ref_grp, ref_wts = _align_beat_targets(ref_arr, ref_downbeats, ref_time_signatures)
    ref_phases = _compute_ref_beat_phases(ref_arr, ref_db, ref_time_signatures)

    est_raw = np.maximum(0.05, np.diff(est_arr))
    ref_raw = np.maximum(0.05, np.diff(ref_arr))

    # Symmetric incoming/outgoing IBIs with exact boundary handling (no duplicated end IBI)
    est_in = np.empty((n_e,), dtype=np.float64)
    est_in[0] = est_raw[0]
    est_in[1:] = est_raw
    est_out = np.empty((n_e,), dtype=np.float64)
    est_out[:-1] = est_raw
    est_out[-1] = est_raw[-1]
    est_loc = np.array(
        [float(np.median(est_raw[max(0, i - 1) : min(n_e - 1, i + 1)])) for i in range(n_e)],
        dtype=np.float64,
    )

    ref_in = np.empty((n_r,), dtype=np.float64)
    ref_in[0] = ref_raw[0]
    ref_in[1:] = ref_raw
    ref_out = np.empty((n_r,), dtype=np.float64)
    ref_out[:-1] = ref_raw
    ref_out[-1] = ref_raw[-1]
    ref_loc = np.array(
        [float(np.median(ref_raw[max(0, k - 1) : min(n_r - 1, k + 1)])) for k in range(n_r)],
        dtype=np.float64,
    )

    span_lo = float(ref_arr[0]) - max(0.5, 0.65 * float(ref_raw[0]))
    span_hi = float(ref_arr[-1]) + max(0.5, 0.65 * float(ref_raw[-1]))
    ref_ins = np.searchsorted(ref_arr, est_arr)

    def _is_br_at(k_idx: int) -> bool:
        if ref_beat_types is None:
            return False
        n_bt = len(ref_beat_types)
        if 0 <= k_idx < n_bt and ref_beat_types[k_idx] == "bR":
            return True
        b_lo = max(0, k_idx - 1)
        b_hi = min(n_bt, k_idx + 2)
        return any(ref_beat_types[bi] == "bR" for bi in range(b_lo, b_hi))

    projected, ts_chg_win, eligible_chgs = project_ts_transitions(
        est_arr,
        ref_arr,
        ref_grp,
        ref_wts,
        ref_beat_types=ref_beat_types,
    )

    is_1x = np.zeros((n_e,), dtype=bool)
    side_in_1x = np.zeros((n_e,), dtype=bool)
    side_out_1x = np.zeros((n_e,), dtype=bool)

    for i in range(n_e):
        t_i = float(est_arr[i])
        if t_i < span_lo or t_i > span_hi:
            continue
        ri = int(ref_ins[i])
        if ri <= 0:
            k = 0
        elif ri >= n_r:
            k = n_r - 1
        else:
            k = ri if abs(ref_arr[ri] - t_i) < abs(ref_arr[ri - 1] - t_i) else (ri - 1)
        if _is_br_at(k):
            continue
        k_match[i] = k

        r_sym = float(est_loc[i] / max(1e-4, ref_loc[k]))
        oct_ratio[i] = np.float32(r_sym)
        r_in = float(est_in[i] / max(1e-4, ref_in[k])) if (i > 0 and k > 0) else r_sym
        r_out = float(est_out[i] / max(1e-4, ref_out[k])) if (i + 1 < n_e and k + 1 < n_r) else r_sym
        side_in_1x[i] = 0.75 <= r_in <= 1.33
        side_out_1x[i] = 0.75 <= r_out <= 1.33

        if 0.74 <= r_sym <= 1.35:
            oct_tgt[i] = OCTAVE_ONE
            oct_mask[i] = 1.0
            is_1x[i] = True
        elif 1.65 <= r_sym <= 2.40:
            # est_ibi is ~2x ref_ibi -> predicted grid is 0.5x too slow
            oct_tgt[i] = OCTAVE_HALF
            oct_mask[i] = 1.0
        elif 0.40 <= r_sym <= 0.62:
            # est_ibi is ~0.5x ref_ibi -> predicted grid is 2.0x too fast
            oct_tgt[i] = OCTAVE_DOUBLE
            oct_mask[i] = 1.0

    # Tempo-jump / single-fermata rescue on verified 1x side continuation
    # (never rescues already-classified 0.5x/2x octave beats)
    tol_base = max(0.0, float(tol_sec))
    for i in range(n_e):
        k = int(k_match[i])
        if k < 0 or oct_mask[i] > 0.5:
            continue
        r_m = float(ref_loc[k])
        tol_tight = min(0.35 * r_m, max(tol_base, (tol_base / 0.28) * r_m))
        if abs(float(ref_arr[k]) - float(est_arr[i])) <= tol_tight:
            in_cont = side_in_1x[i] and (i > 0 and is_1x[i - 1])
            out_cont = side_out_1x[i] and (i + 1 < n_e and is_1x[i + 1])
            if in_cont or out_cont:
                oct_tgt[i] = OCTAVE_ONE
                oct_mask[i] = 1.0
                is_1x[i] = True

    from bisect import bisect_right

    proj_es = [e_chg for _r_chg, e_chg in projected]
    proj_rs = [r_chg for r_chg, _e_chg in projected]

    def _seg_ref_label_index(est_i: int, k_ref: int) -> int:
        if not proj_es:
            return k_ref
        seg = bisect_right(proj_es, est_i)
        r_seg_lo = proj_rs[seg - 1] if seg > 0 else 0
        r_seg_hi = proj_rs[seg] if seg < len(proj_rs) else n_r
        if r_seg_lo >= r_seg_hi:
            return min(max(k_ref, 0), n_r - 1)
        return min(max(k_ref, r_seg_lo), r_seg_hi - 1)

    for i in range(n_e):
        if not is_1x[i]:
            continue
        k = int(k_match[i])
        if k < 0:
            continue
        t_i = float(est_arr[i])
        r_m = float(ref_loc[k])
        tol = min(0.45 * r_m, max(tol_base, (tol_base / 0.20) * r_m))
        if abs(float(ref_arr[k]) - t_i) <= tol:
            k_lbl = _seg_ref_label_index(i, k)
            db_tgt[i] = ref_db[k]
            grp_tgt[i] = ref_grp[k_lbl]
            wts_tgt[i] = ref_wts[k_lbl]
            beat_phase[i] = ref_phases[k]
            metre_mask[i] = 1.0

    # Segment-consistent labels near projected TS transitions on verified 1x beats
    if projected and tol_base > 0.0:
        proj_tol_scale = min(0.55, 0.55 * (tol_base / 0.070)) if tol_base < 0.070 else 0.55
        for _r_chg, e_chg in projected:
            for i in range(max(0, e_chg - 4), min(n_e, e_chg + 5)):
                if is_1x[i] and metre_mask[i] == 0.0:
                    k = int(k_match[i])
                    if k >= 0 and abs(float(ref_arr[k]) - float(est_arr[i])) <= proj_tol_scale * ref_loc[k]:
                        k_lbl = _seg_ref_label_index(i, k)
                        db_tgt[i] = ref_db[k]
                        grp_tgt[i] = ref_grp[k_lbl]
                        wts_tgt[i] = ref_wts[k_lbl]
                        beat_phase[i] = ref_phases[k]
                        metre_mask[i] = 1.0

    if return_details:
        return db_tgt, grp_tgt, wts_tgt, metre_mask, oct_tgt, oct_mask, {
            "beat_phase": beat_phase,
            "octave_ratio": oct_ratio,
            "ts_change": ts_chg_win,
            "projected_transitions": projected,
            "eligible_transitions": eligible_chgs,
            "matched_ref_indices": k_match,
            "alignment_version": ALIGNMENT_VERSION,
        }
    return db_tgt, grp_tgt, wts_tgt, metre_mask, oct_tgt, oct_mask


def _empty_bm_example(max_beats: int = BM_MAX_BEATS, feature_dim: int = BM_FEATURE_DIM) -> Dict[str, np.ndarray]:
    return {
        "x_beats": np.zeros((max_beats, feature_dim), dtype=np.float32),
        "valid_mask": np.zeros((max_beats,), dtype=np.float32),
        "metre_mask": np.zeros((max_beats,), dtype=np.float32),
        "octave_mask": np.zeros((max_beats,), dtype=np.float32),
        "downbeat": np.zeros((max_beats,), dtype=np.float32),
        "grouping": np.zeros((max_beats,), dtype=np.int32),
        "written_ts": np.zeros((max_beats,), dtype=np.int32),
        "octave": np.ones((max_beats,), dtype=np.int32),
        "seg_ids": np.full((max_beats,), -1, dtype=np.int32),
        "seg_valid": np.zeros((BM_MAX_SEGS,), dtype=np.float32),
        "seg_weights": np.ones((BM_MAX_SEGS,), dtype=np.float32),
        "pos_bnds": np.zeros((BM_MAX_POS_BNDS, 9), dtype=np.int32),
        "neg_bnds": np.zeros((BM_MAX_NEG_BNDS, 5), dtype=np.int32),
    }


def _copy_m1_channels_to_jitter(feats_jit: Optional[np.ndarray], feats: np.ndarray) -> None:
    """Synchronize all Model 1 channels (`116:138` for rich-138; else `32:48`, `90:96`, `96:121`)."""
    if feats_jit is None or feats.shape[1] < BM_FEATURE_DIM:
        return
    if feats.shape[1] == BM_FEATURE_DIM_RICH_138:
        feats_jit[:, 116:138] = feats[:, 116:138]
        return
    feats_jit[:, 32:48] = feats[:, 32:48]
    if feats.shape[1] >= BM_FEATURE_DIM_V4:
        feats_jit[:, 90:96] = feats[:, 90:96]
    if feats.shape[1] >= BM_FEATURE_DIM_V7:
        feats_jit[:, 96:121] = feats[:, 96:121]


def _regularize_m1_preds_for_training(
    m1_preds: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    ts_change_dropout: float = 0.25,
    temp_range: Tuple[float, float] = (1.0, 2.0),
    logit_noise_std: float = 0.25,
) -> Dict[str, Any]:
    """Return a shallow, non-mutating copy of `m1_preds` with mild logit softening/noise & ts_change dropout."""
    out = dict(m1_preds)
    if rng.random() < float(ts_change_dropout):
        out["ts_change_probs"] = None
    temp = float(rng.uniform(float(temp_range[0]), float(temp_range[1])))
    inv_t = 1.0 / max(1e-3, temp)
    sigma = max(0.0, float(logit_noise_std))
    for lg_key in ("grouping_logits", "written_ts_logits"):
        raw = out.get(lg_key)
        if raw is not None:
            arr = np.asarray(raw, dtype=np.float32)
            scaled = arr * inv_t
            if sigma > 0.0:
                scaled = scaled + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            out[lg_key] = scaled.astype(np.float32)
    return out


def _extract_segment_and_boundary_metadata(
    ln: int,
    max_beats: int,
    start_beat_index: int,
    m_use: np.ndarray,
    db_use: np.ndarray,
    grp_use: np.ndarray,
    wts_use: np.ndarray,
    projected_cuts_full: Sequence[int],
    *,
    feats: Optional[np.ndarray] = None,
    is_true_piece_start: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract segment balance IDs/weights and clipped +/- transition boundary windows without crossing masks."""
    seg_ids = np.full((max_beats,), -1, dtype=np.int32)
    seg_valid = np.zeros((BM_MAX_SEGS,), dtype=np.float32)
    seg_weights = np.ones((BM_MAX_SEGS,), dtype=np.float32)
    pos_bnds = np.zeros((BM_MAX_POS_BNDS, 9), dtype=np.int32)
    neg_bnds = np.zeros((BM_MAX_NEG_BNDS, 5), dtype=np.int32)
    if ln < 2:
        return {
            "seg_ids": seg_ids,
            "seg_valid": seg_valid,
            "seg_weights": seg_weights,
            "pos_bnds": pos_bnds,
            "neg_bnds": neg_bnds,
        }

    s_off = int(start_beat_index)
    all_cuts_local = sorted({int(c) - s_off for c in projected_cuts_full})
    cuts_in = [c for c in all_cuts_local if 0 < c < ln]
    bounds = [0] + cuts_in + [ln]

    seg_ranges: List[Tuple[int, int, int]] = []
    for k in range(min(BM_MAX_SEGS, len(bounds) - 1)):
        s_lo = int(bounds[k])
        s_hi = int(bounds[k + 1])
        if s_hi <= s_lo:
            continue
        v_rel = np.flatnonzero(m_use[s_lo:s_hi] > 0.5)
        n_val = int(len(v_rel))
        if n_val > 0:
            seg_ids[s_lo + v_rel] = k
        if n_val >= 2:
            seg_valid[k] = 1.0
            if k == 0 and s_off == 0 and bool(is_true_piece_start):
                seg_weights[k] = 1.5
        seg_ranges.append((k, s_lo, s_hi))

    pos_cnt = 0
    for idx in range(len(seg_ranges) - 1):
        if pos_cnt >= BM_MAX_POS_BNDS:
            break
        _, s_prev_lo, cut = seg_ranges[idx]
        _, post_s_lo, s_next_hi = seg_ranges[idx + 1]
        if post_s_lo != cut:
            continue
        pre_lo = max(s_prev_lo, cut - 8)
        pre_hi = cut
        post_lo = cut
        post_hi = min(s_next_hi, cut + 8)
        pre_v = pre_lo + np.flatnonzero(m_use[pre_lo:pre_hi] > 0.5)
        post_v = post_lo + np.flatnonzero(m_use[post_lo:post_hi] > 0.5)
        if len(pre_v) < 2 or len(post_v) < 2:
            continue
        g_old = int(np.bincount(grp_use[pre_v]).argmax())
        g_new = int(np.bincount(grp_use[post_v]).argmax())
        w_old = int(np.bincount(wts_use[pre_v]).argmax())
        w_new = int(np.bincount(wts_use[post_v]).argmax())
        if g_old == g_new and w_old == w_new:
            continue
        pos_bnds[pos_cnt] = [pre_lo, pre_hi, post_lo, post_hi, g_old, g_new, w_old, w_new, 1]
        pos_cnt += 1

    neg_cands: List[Tuple[float, int, int, int, int, int]] = []
    n_feats_cols = int(feats.shape[1]) if feats is not None else 0
    for _k, s_lo, s_hi in seg_ranges:
        for d in range(s_lo + 2, s_hi - 1):
            if db_use[d] <= 0.5 or m_use[d] <= 0.5:
                continue
            if any(abs(d - c) < 8 for c in all_cuts_local):
                continue
            pre_lo = max(s_lo, d - 8)
            pre_hi = d
            post_lo = d
            post_hi = min(s_hi, d + 8)
            pre_v = pre_lo + np.flatnonzero(m_use[pre_lo:pre_hi] > 0.5)
            post_v = post_lo + np.flatnonzero(m_use[post_lo:post_hi] > 0.5)
            if len(pre_v) < 2 or len(post_v) < 2:
                continue
            g0 = int(grp_use[pre_v[0]])
            w0 = int(wts_use[pre_v[0]])
            if (
                np.any(grp_use[pre_v] != g0)
                or np.any(grp_use[post_v] != g0)
                or np.any(wts_use[pre_v] != w0)
                or np.any(wts_use[post_v] != w0)
            ):
                continue
            if feats is not None and n_feats_cols >= BM_FEATURE_DIM_V7:
                c_score = float(
                    abs(feats[d, 121])
                    + abs(feats[d, 123])
                    + max(0.0, float(feats[d, 125]))
                    + max(0.0, float(feats[d, 114]))
                    + max(0.0, float(feats[d, 117]))
                    + max(0.0, float(feats[d, 119]))
                )
            elif feats is not None and n_feats_cols >= BM_FEATURE_DIM_V4:
                c_score = float(abs(feats[d, 82]) + abs(feats[d, 83]) + max(0.0, float(feats[d, 86])))
            else:
                c_score = 0.0
            neg_cands.append((c_score, d, pre_lo, pre_hi, post_lo, post_hi))

    if neg_cands:
        neg_cands.sort(key=lambda t: (-t[0], t[1]))
        chosen: List[Tuple[float, int, int, int, int, int]] = []
        chosen_ds: List[int] = []
        for cand in neg_cands:
            if all(abs(cand[1] - prev_d) >= 4 for prev_d in chosen_ds):
                chosen.append(cand)
                chosen_ds.append(cand[1])
                if len(chosen) >= BM_MAX_NEG_BNDS:
                    break
        if len(chosen) < BM_MAX_NEG_BNDS:
            used_set = set(chosen_ds)
            for cand in neg_cands:
                if cand[1] not in used_set:
                    chosen.append(cand)
                    if len(chosen) >= BM_MAX_NEG_BNDS:
                        break
        for idx, (_cs, _d, pre_lo, pre_hi, post_lo, post_hi) in enumerate(chosen[:BM_MAX_NEG_BNDS]):
            neg_bnds[idx] = [pre_lo, pre_hi, post_lo, post_hi, 1]

    return {
        "seg_ids": seg_ids,
        "seg_valid": seg_valid,
        "seg_weights": seg_weights,
        "pos_bnds": pos_bnds,
        "neg_bnds": neg_bnds,
    }


def jitter_performance_for_consistency(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    rng: np.random.Generator,
    *,
    onset_jitter_ms: float = 11.0,
    vel_jitter_std: float = 0.05,
    dur_jitter_std: float = 0.04,
) -> Tuple[List[NoteEvent], List[PedalInterval]]:
    """Apply realism-calibrated audio timing/velocity/duration jitter with ZERO note drops or inserts."""
    sigma_on = max(0.0, float(onset_jitter_ms) * 1e-3)
    sigma_vel = max(0.0, float(vel_jitter_std))
    sigma_dur = max(0.0, float(dur_jitter_std))
    jit_notes: List[NoteEvent] = []
    for n in notes:
        dt = float(rng.normal(0.0, sigma_on)) if sigma_on > 0.0 else 0.0
        on_j = max(0.0, float(n.onset_sec) + dt)
        dur = max(0.02, float(n.offset_sec) - float(n.onset_sec))
        dur_j = max(0.02, dur * (math.exp(float(rng.normal(0.0, sigma_dur))) if sigma_dur > 0.0 else 1.0))
        vel_scale = math.exp(float(rng.normal(0.0, sigma_vel))) if sigma_vel > 0.0 else 1.0
        vel_j = max(1, min(127, int(round(float(n.velocity) * vel_scale))))
        jit_notes.append(NoteEvent(on_j, on_j + dur_j, int(n.pitch), vel_j, n.note_id))

    sigma_ped = 0.7 * sigma_on
    jit_peds: List[PedalInterval] = []
    for p in pedals:
        dp0 = float(rng.normal(0.0, sigma_ped)) if sigma_ped > 0.0 else 0.0
        dp1 = float(rng.normal(0.0, sigma_ped)) if sigma_ped > 0.0 else 0.0
        ps = max(0.0, float(p.onset_sec) + dp0)
        pe = max(ps + 0.02, float(p.offset_sec) + dp1)
        jit_peds.append(PedalInterval(ps, pe, int(p.value)))
    return jit_notes, jit_peds


def _select_boundary_centered_beat_crop(
    n_tot: int,
    max_beats: int,
    transition_indices: Sequence[int],
    rng: np.random.Generator,
    *,
    boundary_crop_prob: float = 0.0,
    augment: bool = True,
) -> Tuple[int, int]:
    """Select `[s_i, e_i)` beat crop, centering around TS boundaries with offset jitter when selected."""
    if n_tot > max_beats:
        win_len = max_beats
    elif augment and n_tot > 48 and rng.random() < 0.25:
        win_len = int(rng.integers(32, n_tot + 1))
    else:
        return 0, n_tot

    if transition_indices and boundary_crop_prob > 0.0 and rng.random() < float(boundary_crop_prob):
        c = int(transition_indices[int(rng.integers(0, len(transition_indices)))])
        margin = min(win_len // 4, max(8, win_len // 6))
        raw_lo = c - win_len + margin + 1
        raw_hi = c - margin
        s_lo = max(0, min(n_tot - win_len, raw_lo))
        s_hi = max(s_lo, min(n_tot - win_len, raw_hi))
        s_i = int(rng.integers(s_lo, s_hi + 1))
        return s_i, s_i + win_len

    s_i = int(rng.integers(0, n_tot - win_len + 1)) if augment else 0
    return s_i, s_i + win_len


def _build_augmented_bm_example(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    rng: np.random.Generator,
    *,
    beat_types: Optional[Sequence[str]] = None,
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    m1_dropout: float = 0.30,
    max_beats: int = BM_MAX_BEATS,
    feature_dim: int = BM_FEATURE_DIM,
    augment: bool = True,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    emit_jitter_pair: bool = False,
    jitter_onset_ms: float = 11.0,
    is_piece_start: bool = True,
    regularize_m1: Optional[bool] = None,
    ts_change_dropout: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Build one padded `[max_beats, feature_dim]` BeatMetre training/eval example with whole/local 0.5x/2x augs & `bR` masking."""
    m1_preds_use = m1_preds
    if augment and rubato_aug_prob > 0.0 and len(beats_sec) >= 6 and rng.random() < float(rubato_aug_prob):
        from .train_model1 import warp_performance_with_rubato_curve

        notes, pedals, beats_sec, downbeats_sec, time_signatures = warp_performance_with_rubato_curve(
            notes, pedals, beats_sec, downbeats_sec, time_signatures, rng
        )
        m1_preds_use = None

    b_arr = np.asarray(beats_sec, dtype=np.float64)
    if len(b_arr) < 4:
        ex_empty = _empty_bm_example(max_beats, feature_dim)
        if emit_jitter_pair:
            ex_empty["x_beats_jitter"] = ex_empty["x_beats"].copy()
        return ex_empty

    db_true, grp_true, wts_true = _align_beat_targets(b_arr, downbeats_sec, time_signatures)
    if beat_types is not None and len(beat_types) == len(b_arr):
        rel_true = np.asarray([0.0 if bt == "bR" else 1.0 for bt in beat_types], dtype=np.float32)
    else:
        rel_true = np.ones((len(b_arr),), dtype=np.float32)

    # Tempo-octave augmentation: whole-piece 0.5x/2x, local mid-piece 0.5x/2x flip spans (for 2-pass repair!), & 1x
    oct_arr: Optional[np.ndarray] = None
    m_mask_arr: Optional[np.ndarray] = None
    oct_cls = OCTAVE_ONE
    if augment:
        r_oct = float(rng.random())
        if r_oct < 0.16 and len(b_arr) >= 12:
            oct_cls = OCTAVE_HALF
            off = int(rng.integers(0, 2))
            b_use = b_arr[off::2].copy()
            rel_use = rel_true[off::2].copy()
            db_use = np.zeros((len(b_use),), dtype=np.float32)
            grp_use = np.zeros((len(b_use),), dtype=np.int32)
            wts_use = np.zeros((len(b_use),), dtype=np.int32)
            m_valid = False
        elif r_oct < 0.32 and len(b_arr) >= 6:
            oct_cls = OCTAVE_DOUBLE
            mids = 0.5 * (b_arr[:-1] + b_arr[1:])
            b_use = np.empty((2 * len(b_arr) - 1,), dtype=np.float64)
            b_use[0::2] = b_arr
            b_use[1::2] = mids
            rel_use = np.empty((2 * len(b_arr) - 1,), dtype=np.float32)
            rel_use[0::2] = rel_true
            rel_use[1::2] = np.minimum(rel_true[:-1], rel_true[1:])
            db_use = np.zeros((len(b_use),), dtype=np.float32)
            grp_use = np.zeros((len(b_use),), dtype=np.int32)
            wts_use = np.zeros((len(b_use),), dtype=np.int32)
            m_valid = False
        elif r_oct < 0.44 and len(b_arr) >= 24:
            # Local mid-piece octave-flip span (teaches BeatMetre sharp local 0.5x/2x span boundaries!)
            span_len = int(rng.integers(6, min(28, len(b_arr) // 2) + 1))
            s0 = int(rng.integers(4, max(5, len(b_arr) - span_len - 4)))
            e0 = min(len(b_arr) - 2, s0 + span_len)
            pre_b, mid_b, post_b = b_arr[:s0], b_arr[s0:e0], b_arr[e0:]
            if rng.random() < 0.5 and len(mid_b) >= 8:
                # Local 0.5x (too slow) span: keep even beats only (ensure even length so exit interval is clean 2x)
                even_len = (len(mid_b) // 2) * 2
                mid_sub = mid_b[:even_len:2]
                mid_rel = rel_true[s0 : s0 + even_len : 2]
                post_b = b_arr[s0 + even_len :]
                e0 = s0 + even_len
                mid_cls = OCTAVE_HALF
            else:
                # Local 2.0x (too fast) span: subdivide every interval including the exit interval to post_b[0]
                m_mids = 0.5 * (mid_b[:-1] + mid_b[1:])
                exit_mid = np.array([0.5 * (mid_b[-1] + post_b[0])], dtype=np.float64)
                mid_sub = np.empty((2 * len(mid_b),), dtype=np.float64)
                mid_sub[0::2] = mid_b
                mid_sub[1:-1:2] = m_mids
                mid_sub[-1] = exit_mid[0]
                mid_r = rel_true[s0:e0]
                mid_rel = np.empty((2 * len(mid_b),), dtype=np.float32)
                mid_rel[0::2] = mid_r
                mid_rel[1:-1:2] = np.minimum(mid_r[:-1], mid_r[1:])
                mid_rel[-1] = min(float(mid_r[-1]), float(rel_true[e0]))
                mid_cls = OCTAVE_DOUBLE
            b_use = np.concatenate([pre_b, mid_sub, post_b])
            rel_use = np.concatenate([rel_true[:s0], mid_rel, rel_true[e0:]])
            db_use = np.concatenate([db_true[:s0], np.zeros(len(mid_sub), dtype=np.float32), db_true[e0:]])
            grp_use = np.concatenate([grp_true[:s0], np.zeros(len(mid_sub), dtype=np.int32), grp_true[e0:]])
            wts_use = np.concatenate([wts_true[:s0], np.zeros(len(mid_sub), dtype=np.int32), wts_true[e0:]])
            m_mask_arr = np.concatenate([
                np.ones(len(pre_b), dtype=np.float32),
                np.zeros(len(mid_sub), dtype=np.float32),
                np.ones(len(post_b), dtype=np.float32),
            ])
            oct_arr = np.concatenate([
                np.full(len(pre_b), OCTAVE_ONE, dtype=np.int32),
                np.full(len(mid_sub), mid_cls, dtype=np.int32),
                np.full(len(post_b), OCTAVE_ONE, dtype=np.int32),
            ])
            m_valid = True
        else:
            b_use = b_arr.copy()
            rel_use = rel_true.copy()
            db_use, grp_use, wts_use = db_true, grp_true, wts_true
            m_valid = True
    else:
        b_use = b_arr.copy()
        rel_use = rel_true.copy()
        db_use, grp_use, wts_use = db_true, grp_true, wts_true
        m_valid = True

    # Boundary-centered or random contiguous crop
    n_tot = len(b_use)
    trans_indices = [
        i for i in range(1, n_tot)
        if (m_valid and (m_mask_arr is None or (m_mask_arr[i] > 0.5 and m_mask_arr[i - 1] > 0.5))
            and (grp_use[i] != grp_use[i - 1] or wts_use[i] != wts_use[i - 1]))
    ]
    s_i, e_i = _select_boundary_centered_beat_crop(
        n_tot,
        max_beats,
        trans_indices,
        rng,
        boundary_crop_prob=float(boundary_crop_prob),
        augment=augment,
    )

    b_use = b_use[s_i:e_i].copy()
    rel_use = rel_use[s_i:e_i]
    db_use = db_use[s_i:e_i]
    grp_use = grp_use[s_i:e_i]
    wts_use = wts_use[s_i:e_i]
    if oct_arr is not None:
        oct_arr = oct_arr[s_i:e_i]
    if m_mask_arr is not None:
        m_mask_arr = m_mask_arr[s_i:e_i]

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

    eff_start_beat_idx = int(s_i) if bool(is_piece_start) else max(32, int(s_i))
    eff_total_piece_beats = max(int(n_tot), int(eff_start_beat_idx) + len(b_jit))
    eff_reg_m1 = bool(int(feature_dim) >= BM_FEATURE_DIM_V7) if regularize_m1 is None else bool(regularize_m1)
    m1_eff_aug: Optional[Dict[str, np.ndarray]] = None
    if m1_preds_use is not None and ((not augment) or (rng.random() >= m1_dropout)):
        m1_eff_aug = (
            _regularize_m1_preds_for_training(
                m1_preds_use, rng, ts_change_dropout=float(ts_change_dropout)
            )
            if (augment and eff_reg_m1)
            else m1_preds_use
        )
    direct_m1 = m1_eff_aug if (int(feature_dim) == BM_FEATURE_DIM_RICH_138 and not augment) else None
    feats = _extract_bm_features_dispatch(
        aug_notes,
        aug_peds,
        b_jit,
        m1_preds=direct_m1,
        feature_dim=feature_dim,
        start_beat_index=eff_start_beat_idx,
        total_piece_beats=eff_total_piece_beats,
    )
    feats_jit: Optional[np.ndarray] = None
    if emit_jitter_pair:
        jit_notes, jit_peds = jitter_performance_for_consistency(
            aug_notes, aug_peds, rng, onset_jitter_ms=float(jitter_onset_ms)
        )
        feats_jit = _extract_bm_features_dispatch(
            jit_notes,
            jit_peds,
            b_jit,
            m1_preds=None,
            feature_dim=feature_dim,
            start_beat_index=eff_start_beat_idx,
            total_piece_beats=eff_total_piece_beats,
        )

    if m1_eff_aug is not None and direct_m1 is None:
        # Use REAL Model 1 emissions indexed at aligned pre-stretch timestamps `b_use`
        if int(feature_dim) == BM_FEATURE_DIM_RICH_138:
            tmp96 = np.zeros((len(b_use), BM_FEATURE_DIM_V4), dtype=np.float32)
            _fill_m1_summary_features(tmp96, b_use, m1_eff_aug)
            feats[:, 116:132] = tmp96[:, 32:48]
            feats[:, 132:138] = tmp96[:, 90:96]
        else:
            _fill_m1_summary_features(feats, b_use, m1_eff_aug)
    elif m1_preds_use is None and augment and int(feature_dim) < BM_FEATURE_DIM_V7 and rng.random() < 0.40:
        # On 40% of synthetic/standalone samples (legacy <128-dim ONLY; disabled for v7 >=128!),
        # synthesize noisy Model 1 summary channels (32..47).
        n_cur = len(b_jit)
        feats[:, 32] = 1.0
        if m_valid and oct_arr is None:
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

    _copy_m1_channels_to_jitter(feats_jit, feats)

    ln = len(b_jit)
    x_pad = np.zeros((max_beats, feature_dim), dtype=np.float32)
    v_pad = np.zeros((max_beats,), dtype=np.float32)
    m_pad = np.zeros((max_beats,), dtype=np.float32)
    o_pad = np.zeros((max_beats,), dtype=np.float32)
    db_pad = np.zeros((max_beats,), dtype=np.float32)
    grp_pad = np.zeros((max_beats,), dtype=np.int32)
    wts_pad = np.zeros((max_beats,), dtype=np.int32)
    oct_pad = np.full((max_beats,), OCTAVE_ONE, dtype=np.int32)

    x_pad[:ln] = feats
    v_pad[:ln] = 1.0
    o_pad[:ln] = rel_use
    if m_valid:
        m_pad[:ln] = rel_use * m_mask_arr if m_mask_arr is not None else rel_use
        db_pad[:ln] = db_use
        grp_pad[:ln] = grp_use
        wts_pad[:ln] = wts_use
    oct_pad[:ln] = oct_arr if oct_arr is not None else oct_cls
    meta_b = _extract_segment_and_boundary_metadata(
        ln,
        max_beats,
        s_i,
        m_pad[:ln],
        db_pad[:ln],
        grp_pad[:ln],
        wts_pad[:ln],
        trans_indices if m_valid else (),
        feats=feats,
        is_true_piece_start=bool(is_piece_start),
    )
    out_ex: Dict[str, np.ndarray] = {
        "x_beats": x_pad,
        "valid_mask": v_pad,
        "metre_mask": m_pad,
        "octave_mask": o_pad,
        "downbeat": db_pad,
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": oct_pad,
        **meta_b,
    }
    if feats_jit is not None:
        xj_pad = np.zeros((max_beats, feature_dim), dtype=np.float32)
        xj_pad[:ln] = feats_jit
        out_ex["x_beats_jitter"] = xj_pad
    return out_ex


def _build_real_grid_bm_example(
    item: dict,
    rng: np.random.Generator,
    *,
    max_beats: int = BM_MAX_BEATS,
    feature_dim: int = BM_FEATURE_DIM,
    m1_dropout: float = 0.15,
    tol_sec: float = 0.070,
    boundary_crop_prob: float = 0.0,
    emit_jitter_pair: bool = False,
    jitter_onset_ms: float = 11.0,
    regularize_m1: Optional[bool] = None,
    ts_change_dropout: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Build one padded training example from a REAL Model 1 + Rust predicted grid + real Model 1 emissions."""
    pred_grid: Optional[BeatGridV2] = item.get("pred_grid")
    m1_preds: Optional[Dict[str, np.ndarray]] = item.get("m1_preds")
    if pred_grid is None or len(pred_grid.beats_sec) < 4:
        fallback_drop = 0.50 if int(feature_dim) >= BM_FEATURE_DIM_V7 else 0.30
        return _build_augmented_bm_example(
            item["notes"],
            item["pedals"],
            item["beats_sec"],
            item["downbeats_sec"],
            item["time_signatures"],
            rng,
            beat_types=item.get("beat_types"),
            m1_preds=m1_preds,
            m1_dropout=fallback_drop,
            max_beats=max_beats,
            feature_dim=feature_dim,
            augment=True,
            boundary_crop_prob=boundary_crop_prob,
            emit_jitter_pair=emit_jitter_pair,
            jitter_onset_ms=jitter_onset_ms,
            regularize_m1=regularize_m1,
            ts_change_dropout=ts_change_dropout,
        )

    b_arr = np.asarray(pred_grid.beats_sec, dtype=np.float64)
    # On 20% of real-grid samples, also resample to 0.5x/2x (simulating Top-K octave hypotheses with real M1!)
    r_res = float(rng.random())
    if r_res < 0.10 and len(b_arr) >= 12:
        off = int(rng.integers(0, 2))
        b_use = b_arr[off::2].copy()
    elif r_res < 0.20 and len(b_arr) >= 6:
        mids = 0.5 * (b_arr[:-1] + b_arr[1:])
        b_use = np.empty((2 * len(b_arr) - 1,), dtype=np.float64)
        b_use[0::2] = b_arr
        b_use[1::2] = mids
    else:
        b_use = b_arr.copy()

    db_use, grp_use, wts_use, m_use, oct_use, o_use, align_details = _align_predicted_grid_targets(
        b_use,
        item["beats_sec"],
        item["downbeats_sec"],
        item["time_signatures"],
        ref_beat_types=item.get("beat_types"),
        tol_sec=tol_sec,
        return_details=True,
    )

    n_tot = len(b_use)
    proj_cuts_full = [int(e_chg) for _r_chg, e_chg in align_details.get("projected_transitions", [])]
    trans_indices = list(proj_cuts_full)
    if not trans_indices:
        trans_indices = [
            i for i in range(1, n_tot)
            if m_use[i] > 0.5 and m_use[i - 1] > 0.5 and (grp_use[i] != grp_use[i - 1] or wts_use[i] != wts_use[i - 1])
        ]
    s_i, e_i = _select_boundary_centered_beat_crop(
        n_tot,
        max_beats,
        trans_indices,
        rng,
        boundary_crop_prob=float(boundary_crop_prob),
        augment=True,
    )

    b_use = b_use[s_i:e_i].copy()
    db_use = db_use[s_i:e_i]
    grp_use = grp_use[s_i:e_i]
    wts_use = wts_use[s_i:e_i]
    m_use = m_use[s_i:e_i]
    oct_use = oct_use[s_i:e_i]
    o_use = o_use[s_i:e_i]

    # Mild pitch transposition, velocity scaling, and gentle stretch while preserving real M1 alignment
    stretch = float(math.exp(rng.uniform(math.log(0.90), math.log(1.12))))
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
        for n in item["notes"]
        if t_lo <= n.onset_sec <= t_hi and 21 <= (n.pitch + pitch_shift) <= 108
    ]
    aug_peds = [
        PedalInterval((p.onset_sec - t_lo) * stretch, (p.offset_sec - t_lo) * stretch, p.value)
        for p in item["pedals"]
        if p.offset_sec >= t_lo and p.onset_sec <= t_hi
    ]
    b_scaled = (b_use - t_lo) * stretch
    jitter = rng.normal(0.0, 0.004, size=len(b_scaled))
    b_jit = np.maximum.accumulate(b_scaled + jitter)

    feats = _extract_bm_features_dispatch(
        aug_notes,
        aug_peds,
        b_jit,
        m1_preds=None,
        feature_dim=feature_dim,
        start_beat_index=s_i,
        total_piece_beats=n_tot,
    )
    feats_jit: Optional[np.ndarray] = None
    if emit_jitter_pair:
        jit_notes, jit_peds = jitter_performance_for_consistency(
            aug_notes, aug_peds, rng, onset_jitter_ms=float(jitter_onset_ms)
        )
        feats_jit = _extract_bm_features_dispatch(
            jit_notes,
            jit_peds,
            b_jit,
            m1_preds=None,
            feature_dim=feature_dim,
            start_beat_index=s_i,
            total_piece_beats=n_tot,
        )
    eff_reg_m1 = bool(int(feature_dim) >= BM_FEATURE_DIM_V7) if regularize_m1 is None else bool(regularize_m1)
    if m1_preds is not None and rng.random() >= m1_dropout:
        m1_eff = (
            _regularize_m1_preds_for_training(
                m1_preds, rng, ts_change_dropout=float(ts_change_dropout)
            )
            if eff_reg_m1
            else m1_preds
        )
        if int(feature_dim) == BM_FEATURE_DIM_RICH_138:
            tmp96 = np.zeros((len(b_use), BM_FEATURE_DIM_V4), dtype=np.float32)
            _fill_m1_summary_features(tmp96, b_use, m1_eff)
            feats[:, 116:132] = tmp96[:, 32:48]
            feats[:, 132:138] = tmp96[:, 90:96]
        else:
            _fill_m1_summary_features(feats, b_use, m1_eff)
    _copy_m1_channels_to_jitter(feats_jit, feats)

    ln = len(b_jit)
    x_pad = np.zeros((max_beats, feature_dim), dtype=np.float32)
    v_pad = np.zeros((max_beats,), dtype=np.float32)
    m_pad = np.zeros((max_beats,), dtype=np.float32)
    o_pad = np.zeros((max_beats,), dtype=np.float32)
    db_pad = np.zeros((max_beats,), dtype=np.float32)
    grp_pad = np.zeros((max_beats,), dtype=np.int32)
    wts_pad = np.zeros((max_beats,), dtype=np.int32)
    oct_pad = np.full((max_beats,), OCTAVE_ONE, dtype=np.int32)

    x_pad[:ln] = feats
    v_pad[:ln] = 1.0
    m_pad[:ln] = m_use
    o_pad[:ln] = o_use
    db_pad[:ln] = db_use
    grp_pad[:ln] = grp_use
    wts_pad[:ln] = wts_use
    oct_pad[:ln] = oct_use
    meta_b = _extract_segment_and_boundary_metadata(
        ln,
        max_beats,
        s_i,
        m_pad[:ln],
        db_pad[:ln],
        grp_pad[:ln],
        wts_pad[:ln],
        proj_cuts_full,
        feats=feats,
        is_true_piece_start=bool(r_res >= 0.20),
    )
    out_ex: Dict[str, np.ndarray] = {
        "x_beats": x_pad,
        "valid_mask": v_pad,
        "metre_mask": m_pad,
        "octave_mask": o_pad,
        "downbeat": db_pad,
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": oct_pad,
        **meta_b,
    }
    if feats_jit is not None:
        xj_pad = np.zeros((max_beats, feature_dim), dtype=np.float32)
        xj_pad[:ln] = feats_jit
        out_ex["x_beats_jitter"] = xj_pad
    return out_ex


def _precompute_m1_subprocess(model1_ckpt_str: str, in_path_str: str, out_path_str: str) -> None:
    """Spawn-isolated GPU worker that precomputes Model 1 emissions + Rust BeatGridV2s before main-process fork()."""
    from concurrent.futures import ThreadPoolExecutor

    from ..silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence
    from .eval_m2 import _resolve_reconciler_config, infer_production_beatgrid
    from .features import encode_piece_frames
    from .train_model1 import load_model1_checkpoint, predict_piece_model1
    from .vocab import M1_INPUT_DIM_V7

    with Path(in_path_str).open("rb") as f:
        specs: List[Tuple[Tuple[str, str], List[NoteEvent], List[PedalInterval], float]] = pickle.load(f)

    model1, m1_extra = load_model1_checkpoint(Path(model1_ckpt_str))
    cal = m1_extra.get("calibration", {}) if isinstance(m1_extra, dict) else {}
    ev_temp = float(cal.get("event_temp", 1.0)) if isinstance(cal, dict) else 1.0
    ev_bias_raw = cal.get("event_bias", None) if isinstance(cal, dict) else None
    ev_bias = (
        np.asarray(ev_bias_raw, dtype=np.float32)
        if (ev_bias_raw is not None and len(ev_bias_raw) > 0)
        else None
    )
    rec_cfg = _resolve_reconciler_config(None, m1_extra)

    print(
        f"[M1 precompute] Running Model 1 + Rust reconciler on {len(specs)} pieces "
        f"(temp={ev_temp:.3f}, bias={ev_bias_raw})...",
        flush=True,
    )
    t0 = time.perf_counter()
    use_cp = bool(int(getattr(getattr(model1, "config", None), "input_dim", 0)) >= M1_INPUT_DIM_V7)
    raw_results: List[Tuple[Tuple[str, str], List[NoteEvent], List[PedalInterval], float, float, Dict[str, np.ndarray]]] = []
    for idx, (key, notes, pedals, offset_sem) in enumerate(specs, start=1):
        ordered = sorted(sanitize_note_events(notes), key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        ordered_p = sorted(sanitize_pedal_intervals(pedals), key=lambda p: (p.onset_sec, p.offset_sec))
        work_notes, work_pedals, _trim_off = trim_performance_silence(ordered, ordered_p)
        if not work_notes:
            continue
        x_full = encode_piece_frames(
            work_notes, work_pedals, offset_semantics=offset_sem, include_cluster_periodicity=use_cp
        )
        em = predict_piece_model1(model1, x_full, batch_size=8, event_temp=ev_temp, event_bias=ev_bias)
        raw_results.append((key, ordered, ordered_p, offset_sem, float(_trim_off), em))
        if idx % 200 == 0 or idx == len(specs):
            print(
                f"[M1 precompute] Forward {idx}/{len(specs)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    def _reconcile_one(
        row: Tuple[Tuple[str, str], List[NoteEvent], List[PedalInterval], float, float, Dict[str, np.ndarray]]
    ):
        key, ordered, ordered_p, offset_sem, trim_off, em = row
        em_with_origin = dict(em)
        em_with_origin["timeline_origin_sec"] = np.asarray(float(trim_off), dtype=np.float64)
        grid, aux = infer_production_beatgrid(
            ordered,
            ordered_p,
            model1=None,
            model1_extra=m1_extra,
            reconciler_cfg=None,
            offset_semantics=offset_sem,
            precomputed_emissions=em_with_origin,
            return_aux=True,
        )
        compact = _compact_m1_predictions(em, timeline_origin_sec=float(aux["trim_offset_sec"]))
        return key, {"m1_preds": compact, "pred_grid": grid}

    out_map: Dict[Tuple[str, str], dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for key, val in ex.map(_reconcile_one, raw_results):
            out_map[key] = val

    print(
        f"[M1 precompute] Completed {len(out_map)} pieces in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    tmp_out = Path(out_path_str).with_suffix(".tmp")
    with tmp_out.open("wb") as f:
        pickle.dump(out_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_out.replace(out_path_str)


def _read_cached_tx_meta(cache_path: Path) -> Optional[dict]:
    """Read metadata header from a JSON or pickle transcription cache; return `None` if unreadable."""
    try:
        if cache_path.suffix == ".pkl":
            with cache_path.open("rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                return dict(payload.get("meta") or {})
            if isinstance(payload, tuple) and len(payload) >= 3 and isinstance(payload[2], dict):
                return dict(payload[2])
            return {}
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return dict(data.get("meta") or {})
    except Exception:
        return None
    return None


def _cached_tx_matches_expectations(
    cache_path: Path,
    piece_id: str,
    *,
    expected_finger_release: Optional[bool] = None,
    expected_offset_semantics: Optional[float] = None,
) -> bool:
    meta = _read_cached_tx_meta(cache_path)
    if meta is None:
        return False
    if "piece_id" in meta and str(meta["piece_id"]) != str(piece_id):
        return False
    if expected_finger_release is not None:
        if "finger_release" in meta:
            if bool(meta["finger_release"]) != bool(expected_finger_release):
                return False
        elif expected_finger_release and ("checkpoint" in meta or "decoder" in meta):
            return False
    if expected_offset_semantics is not None and "offset_semantics" in meta:
        if abs(float(meta["offset_semantics"]) - float(expected_offset_semantics)) > 1e-4:
            return False
    return True


def _resolve_cached_transcription_path(
    cache_dir: Optional[Path],
    piece_id: str,
    probe: Optional[object] = None,
    *,
    expected_finger_release: Optional[bool] = None,
    expected_offset_semantics: Optional[float] = None,
) -> Optional[Path]:
    """Resolve a cached audio-to-MIDI transcription path safely with strict checkpoint/meta validation."""
    if probe is not None:
        cpath = probe.cache_path_for(piece_id)
        if cpath is not None and Path(cpath).is_file():
            return Path(cpath)
        return None
    if cache_dir is None:
        return None
    cdir = Path(cache_dir)
    if not cdir.is_dir():
        return None
    p_under = str(piece_id).replace("/", "__")
    stem = p_under.removesuffix(".mid")
    exact_cands = [
        cdir / f"{stem}.json",
        cdir / f"{p_under}.json",
        cdir / f"{piece_id}.json",
        cdir / f"{stem}.pkl",
        cdir / f"{piece_id}.pkl",
    ]
    seen_resolved: set[Path] = set()
    valid_exact: List[Path] = []
    for cand in exact_cands:
        if cand.is_file():
            rc = cand.resolve()
            if rc in seen_resolved:
                continue
            seen_resolved.add(rc)
            if _cached_tx_matches_expectations(
                cand,
                piece_id,
                expected_finger_release=expected_finger_release,
                expected_offset_semantics=expected_offset_semantics,
            ):
                valid_exact.append(cand)
    if len(valid_exact) > 1:
        raise ValueError(
            f"Ambiguous cached transcriptions for {piece_id} in {cdir}: {[p.name for p in valid_exact]}"
        )
    if len(valid_exact) == 1:
        return valid_exact[0]

    valid_hashed: List[Path] = []
    for pattern in (f"{p_under}__*.json", f"{stem}__*.json"):
        for match in sorted(cdir.glob(pattern)):
            rm = match.resolve()
            if rm in seen_resolved:
                continue
            seen_resolved.add(rm)
            if _cached_tx_matches_expectations(
                match,
                piece_id,
                expected_finger_release=expected_finger_release,
                expected_offset_semantics=expected_offset_semantics,
            ):
                valid_hashed.append(match)
    if len(valid_hashed) > 1:
        raise ValueError(
            f"Ambiguous hashed cached transcriptions for {piece_id} in {cdir}: "
            f"{[p.name for p in valid_hashed]}; pass the checkpoint directory explicitly."
        )
    if len(valid_hashed) == 1:
        return valid_hashed[0]
    return None


def _load_cached_tx_any(cache_path: Path) -> Tuple[List[NoteEvent], List[PedalInterval], dict]:
    """Load cached transcription from JSON (standard `transcribe.py` format) or pickle."""
    from ..transcribe import load_cached_transcription

    if cache_path.suffix == ".pkl":
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict):
            return list(payload.get("notes", ())), list(payload.get("pedals", ())), dict(payload.get("meta", {}))
        if isinstance(payload, tuple) and len(payload) >= 2:
            meta = dict(payload[2]) if len(payload) >= 3 and isinstance(payload[2], dict) else {}
            return list(payload[0]), list(payload[1]), meta
    return load_cached_transcription(cache_path)


def _item_m1_input_sig(it_d: Mapping[str, Any]) -> Tuple[int, float, float, int, float]:
    nts = it_d["notes"]
    pds = it_d["pedals"]
    first_on = round(float(nts[0].onset_sec), 4) if nts else 0.0
    last_on = round(float(nts[-1].onset_sec), 4) if nts else 0.0
    return (len(nts), first_on, last_on, len(pds), round(float(it_d.get("offset_semantics", 0.0)), 3))


def _load_m1_seed_cache_readonly(
    seed_cache_path: Path,
    items: Sequence[dict],
    *,
    expected_ckpt: Optional[Path] = None,
) -> Dict[Tuple[str, str], dict]:
    """Load eligible Model 1 precomputations read-only from `seed_cache_path` (strictly filtered to `items`)."""
    seed_path = Path(seed_cache_path)
    if not seed_path.is_file():
        return {}
    try:
        with seed_path.open("rb") as f:
            payload = pickle.load(f)
    except Exception as exc:
        print(f"Ignoring unreadable M1 seed cache {seed_path} ({exc})", flush=True)
        return {}
    if not isinstance(payload, dict):
        return {}
    fp = payload.get("fingerprint")
    if not isinstance(fp, dict) or int(fp.get("schema_version", -1)) != 4:
        print(f"Ignoring M1 seed cache {seed_path} with incompatible schema_version.", flush=True)
        return {}
    if expected_ckpt is not None:
        resolved_ckpt = Path(expected_ckpt).resolve()
        st = resolved_ckpt.stat()
        exact_fp = (
            str(fp.get("ckpt", "")) == str(resolved_ckpt)
            and float(fp.get("mtime", -1.0)) == float(st.st_mtime)
            and int(fp.get("size", -1)) == int(st.st_size)
        )
        same_ckpt_file = (
            Path(str(fp.get("ckpt", ""))).name == resolved_ckpt.name
            and int(fp.get("size", -1)) == int(st.st_size)
            and abs(float(fp.get("mtime", -1.0)) - float(st.st_mtime)) < 1e-3
        )
        if not (exact_fp or same_ckpt_file):
            print(f"Ignoring M1 seed cache {seed_path} (checkpoint fingerprint mismatch).", flush=True)
            return {}

    raw_items = payload.get("items", {})
    if not isinstance(raw_items, dict):
        return {}
    out: Dict[Tuple[str, str], dict] = {}
    for it in items:
        key = (str(it["piece_id"]), str(it["source_kind"]))
        if key in out:
            continue
        rec = raw_items.get(key)
        if not isinstance(rec, dict):
            continue
        m1_p = rec.get("m1_preds")
        if not (isinstance(m1_p, dict) and "timeline_origin_sec" in m1_p):
            continue
        if rec.get("input_sig") != _item_m1_input_sig(it):
            continue
        out[key] = rec
    return out


def _precompute_or_load_m1_cache(
    model1_ckpt: Path,
    items: Sequence[dict],
    cache_path: Path,
    *,
    seed_cache_path: Optional[Path] = None,
) -> Dict[Tuple[str, str], dict]:
    """Load or precompute Model 1 emissions + Rust BeatGridV2s in a spawn subprocess (safe before fork!)."""
    import multiprocessing as mp

    model1_ckpt = Path(model1_ckpt).resolve()
    st = model1_ckpt.stat()
    fingerprint = {
        "schema_version": 4,
        "ckpt": str(model1_ckpt),
        "mtime": float(st.st_mtime),
        "size": int(st.st_size),
    }

    cached_items: Dict[Tuple[str, str], dict] = {}
    if cache_path.is_file():
        try:
            with cache_path.open("rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict) and payload.get("fingerprint") == fingerprint:
                cached_items = dict(payload.get("items", {}))
                print(f"Loaded {len(cached_items)} cached Model 1 precomputations from {cache_path}", flush=True)
        except Exception as exc:
            print(f"Ignoring unreadable M1 precompute cache ({exc}); recomputing...", flush=True)

    if seed_cache_path is not None:
        if Path(seed_cache_path).resolve() == Path(cache_path).resolve():
            raise ValueError(
                f"Read-only seed cache ({seed_cache_path}) cannot alias writable output cache ({cache_path})."
            )
        seeded = _load_m1_seed_cache_readonly(Path(seed_cache_path), items, expected_ckpt=model1_ckpt)
        n_added = 0
        for k_s, v_s in seeded.items():
            if k_s not in cached_items:
                cached_items[k_s] = v_s
                n_added += 1
        if n_added > 0:
            print(
                f"Seeded {n_added} Model 1 precomputations read-only from {seed_cache_path}",
                flush=True,
            )

    missing_specs: List[Tuple[Tuple[str, str], List[NoteEvent], List[PedalInterval], float]] = []
    seen_keys = set()
    key_sigs: Dict[Tuple[str, str], Tuple[int, float, float, int, float]] = {}
    for it in items:
        key = (str(it["piece_id"]), str(it["source_kind"]))
        sig = _item_m1_input_sig(it)
        key_sigs[key] = sig
        existing = cached_items.get(key)
        existing_m1 = existing.get("m1_preds") if isinstance(existing, dict) else None
        if (
            existing is not None
            and existing.get("input_sig") == sig
            and isinstance(existing_m1, dict)
            and "timeline_origin_sec" in existing_m1
        ) or key in seen_keys:
            continue
        seen_keys.add(key)
        missing_specs.append((key, it["notes"], it["pedals"], float(it.get("offset_semantics", 0.0))))

    if missing_specs:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        in_path = cache_path.parent / f".m1_precompute_in_{int(time.time() * 1000)}.pkl"
        out_path = cache_path.parent / f".m1_precompute_out_{int(time.time() * 1000)}.pkl"
        try:
            with in_path.open("wb") as f:
                pickle.dump(missing_specs, f, protocol=pickle.HIGHEST_PROTOCOL)
            spawn_ctx = mp.get_context("spawn")
            proc = spawn_ctx.Process(
                target=_precompute_m1_subprocess,
                args=(str(model1_ckpt), str(in_path), str(out_path)),
            )
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Model 1 precompute subprocess failed with exit code {proc.exitcode}")
            with out_path.open("rb") as f:
                new_items = pickle.load(f)
            for k_new, v_new in new_items.items():
                if isinstance(v_new, dict):
                    v_new["input_sig"] = key_sigs.get(k_new)
            cached_items.update(new_items)
            tmp_cache = cache_path.with_suffix(".tmp")
            with tmp_cache.open("wb") as f:
                pickle.dump({"fingerprint": fingerprint, "items": cached_items}, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_cache.replace(cache_path)
        finally:
            for p_tmp in (in_path, out_path):
                if p_tmp.exists():
                    try:
                        p_tmp.unlink()
                    except OSError:
                        pass

    return cached_items


# Module-level fork context shared copy-on-write with CPU prefetch workers (populated BEFORE JAX GPU init!)
_BM_FORK_CTX: Dict[str, object] = {}


def _item_has_multi_ts(item: Mapping[str, Any]) -> bool:
    ts_list = sorted(item.get("time_signatures", []) or [], key=lambda x: x[0])
    if len(ts_list) <= 1:
        return False
    prev_w = int(ts_to_written_id(ts_list[0][1]))
    prev_g = int(ts_to_pulse_grouping_id(ts_list[0][1], annotated_bpb=ts_list[0][2]))
    for _t, ts_o, bpb in ts_list[1:]:
        cur_w = int(ts_to_written_id(ts_o))
        cur_g = int(ts_to_pulse_grouping_id(ts_o, annotated_bpb=bpb))
        if cur_w != prev_w or cur_g != prev_g:
            return True
    return False


def _filter_multi_ts_work_buckets(work_buckets: Sequence[Sequence[dict]]) -> List[List[dict]]:
    out: List[List[dict]] = []
    for bkt in work_buckets:
        mts_items = [it for it in bkt if _item_has_multi_ts(it)]
        if mts_items:
            out.append(mts_items)
    return out


def _sample_bm_batch(
    oracle_work_buckets: Sequence[Sequence[dict]],
    real_grid_work_buckets: Sequence[Sequence[dict]],
    pdmx_scores: Sequence[Tuple[list, list, bool]],
    rubato_bank: Optional[Sequence[np.ndarray]],
    batch_size: int,
    rng: np.random.Generator,
    *,
    mix_weights: Tuple[float, float, float],
    pdmx_window_sec: float = 240.0,
    feature_dim: int = BM_FEATURE_DIM,
    pdmx_rare_indices: Optional[Sequence[int]] = None,
    pdmx_common_indices: Optional[Sequence[int]] = None,
    rare_metre_prob: float = 0.48,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    jitter_consistency_weight: float = 0.0,
    jitter_onset_ms: float = 11.0,
    oracle_multi_ts_buckets: Optional[Sequence[Sequence[dict]]] = None,
    real_grid_multi_ts_buckets: Optional[Sequence[Sequence[dict]]] = None,
    multi_ts_sample_prob: float = 0.0,
    regularize_m1: Optional[bool] = None,
) -> Dict[str, np.ndarray]:
    """Sample one work-balanced `[B, 1024, feature_dim]` batch mixing real predicted grids, ASAP oracle+M1, and PDMX."""
    from .synth import synthesize_expressive_performance

    if pdmx_scores and (pdmx_rare_indices is None or pdmx_common_indices is None):
        pdmx_rare_indices = [i for i, sc in enumerate(pdmx_scores) if sc[2]]
        pdmx_common_indices = [i for i, sc in enumerate(pdmx_scores) if not sc[2]]

    w_real, w_ora, w_pdmx = mix_weights
    avail = [
        ("real_grid", w_real if len(real_grid_work_buckets) > 0 else 0.0),
        ("oracle", w_ora if len(oracle_work_buckets) > 0 else 0.0),
        ("pdmx", w_pdmx if len(pdmx_scores) > 0 else 0.0),
    ]
    tot_w = sum(w for _, w in avail)
    if tot_w <= 0.0:
        raise RuntimeError("No training sources available for BeatMetre batch sampling.")
    names = [n for n, _ in avail]
    probs = [w / tot_w for _, w in avail]
    emit_jitter = bool(float(jitter_consistency_weight) > 0.0)
    is_v7 = int(feature_dim) >= BM_FEATURE_DIM_V7
    real_m1_drop = 0.35 if is_v7 else 0.15
    ora_m1_drop = 0.50 if is_v7 else 0.30
    mts_prob = max(0.0, min(1.0, float(multi_ts_sample_prob)))

    exs: List[Dict[str, np.ndarray]] = []
    src_ids: List[int] = []
    for _ in range(batch_size):
        src = str(rng.choice(names, p=probs))
        if src == "real_grid":
            src_ids.append(0)
            use_mts = bool(real_grid_multi_ts_buckets) and (mts_prob > 0.0) and (rng.random() < mts_prob)
            pool_r = real_grid_multi_ts_buckets if use_mts else real_grid_work_buckets
            bkt = pool_r[int(rng.integers(0, len(pool_r)))]
            it = bkt[int(rng.integers(0, len(bkt)))]
            ex = _build_real_grid_bm_example(
                it,
                rng,
                feature_dim=feature_dim,
                m1_dropout=real_m1_drop,
                boundary_crop_prob=boundary_crop_prob,
                emit_jitter_pair=emit_jitter,
                jitter_onset_ms=jitter_onset_ms,
                regularize_m1=regularize_m1,
            )
        elif src == "pdmx":
            src_ids.append(2)
            if pdmx_rare_indices and pdmx_common_indices:
                if rng.random() < float(rare_metre_prob):
                    p_idx = int(pdmx_rare_indices[int(rng.integers(0, len(pdmx_rare_indices)))])
                else:
                    p_idx = int(pdmx_common_indices[int(rng.integers(0, len(pdmx_common_indices)))])
            elif pdmx_rare_indices:
                p_idx = int(pdmx_rare_indices[int(rng.integers(0, len(pdmx_rare_indices)))])
            else:
                p_idx = int(rng.integers(0, len(pdmx_scores)))
            bars_orig, snotes, _ = pdmx_scores[p_idx]
            bars = bars_orig
            eff_pdmx_win: Optional[float] = pdmx_window_sec
            if boundary_crop_prob > 0.0 and rng.random() < float(boundary_crop_prob):
                from .train_model1 import get_pdmx_eligible_transition_quarters, slice_score_window_centered

                if get_pdmx_eligible_transition_quarters(bars):
                    bars, snotes = slice_score_window_centered(
                        bars, snotes, rng, target_window_sec=max(40.0, float(pdmx_window_sec))
                    )
                    eff_pdmx_win = None
            if rubato_aug_prob > 0.0 and rng.random() < float(rubato_aug_prob):
                from .rubato_aug import RubatoTrajectoryConfig

                perf = synthesize_expressive_performance(
                    bars,
                    snotes,
                    rng,
                    rubato_bank=rubato_bank,
                    target_window_sec=eff_pdmx_win,
                    rubato_aug_config=RubatoTrajectoryConfig(mode="mixed"),
                    corrupt_transcription=False,
                    corruption_config=None,
                )
            else:
                perf = synthesize_expressive_performance(
                    bars, snotes, rng, rubato_bank=rubato_bank, target_window_sec=eff_pdmx_win
                )
            is_full_opening = bool(
                bars_orig and bars and (bars[0] is bars_orig[0]) and len(perf.downbeats_sec) >= len(bars_orig)
            )
            ex = _build_augmented_bm_example(
                perf.notes,
                perf.pedals,
                perf.beats_sec,
                perf.downbeats_sec,
                perf.time_signatures,
                rng,
                m1_preds=None,
                feature_dim=feature_dim,
                augment=True,
                boundary_crop_prob=boundary_crop_prob,
                rubato_aug_prob=0.0,
                emit_jitter_pair=emit_jitter,
                jitter_onset_ms=jitter_onset_ms,
                is_piece_start=is_full_opening,
                regularize_m1=regularize_m1,
            )
        else:
            src_ids.append(1)
            use_mts = bool(oracle_multi_ts_buckets) and (mts_prob > 0.0) and (rng.random() < mts_prob)
            pool_o = oracle_multi_ts_buckets if use_mts else oracle_work_buckets
            bkt = pool_o[int(rng.integers(0, len(pool_o)))]
            it = bkt[int(rng.integers(0, len(bkt)))]
            ex = _build_augmented_bm_example(
                it["notes"],
                it["pedals"],
                it["beats_sec"],
                it["downbeats_sec"],
                it["time_signatures"],
                rng,
                beat_types=it.get("beat_types"),
                m1_preds=it.get("m1_preds"),
                m1_dropout=ora_m1_drop,
                feature_dim=feature_dim,
                augment=True,
                boundary_crop_prob=boundary_crop_prob,
                rubato_aug_prob=0.0,
                emit_jitter_pair=emit_jitter,
                jitter_onset_ms=jitter_onset_ms,
                regularize_m1=regularize_m1,
            )
        exs.append(ex)
    out = {k: np.stack([e[k] for e in exs], axis=0) for k in exs[0]}
    out["source_id"] = np.asarray(src_ids, dtype=np.int32)
    return out


def _bm_fork_worker(args_tuple: Tuple[int, int, int, Tuple[float, float, float], float, int]) -> Dict[str, np.ndarray]:
    step_idx, seed, batch_size, mix_weights, pdmx_window_sec, feature_dim = args_tuple
    local_rng = np.random.default_rng(seed * 1000003 + step_idx)
    return _sample_bm_batch(
        _BM_FORK_CTX["oracle_work_buckets"],  # type: ignore[arg-type]
        _BM_FORK_CTX["real_grid_work_buckets"],  # type: ignore[arg-type]
        _BM_FORK_CTX["pdmx_scores"],  # type: ignore[arg-type]
        _BM_FORK_CTX.get("rubato_bank"),  # type: ignore[arg-type]
        batch_size,
        local_rng,
        mix_weights=mix_weights,
        pdmx_window_sec=pdmx_window_sec,
        feature_dim=feature_dim,
        pdmx_rare_indices=_BM_FORK_CTX.get("pdmx_rare_indices"),  # type: ignore[arg-type]
        pdmx_common_indices=_BM_FORK_CTX.get("pdmx_common_indices"),  # type: ignore[arg-type]
        boundary_crop_prob=float(_BM_FORK_CTX.get("boundary_crop_prob", 0.0)),  # type: ignore[arg-type]
        rubato_aug_prob=float(_BM_FORK_CTX.get("rubato_aug_prob", 0.0)),  # type: ignore[arg-type]
        jitter_consistency_weight=float(_BM_FORK_CTX.get("jitter_consistency_weight", 0.0)),  # type: ignore[arg-type]
        jitter_onset_ms=float(_BM_FORK_CTX.get("jitter_onset_ms", 11.0)),  # type: ignore[arg-type]
        oracle_multi_ts_buckets=_BM_FORK_CTX.get("oracle_multi_ts_buckets"),  # type: ignore[arg-type]
        real_grid_multi_ts_buckets=_BM_FORK_CTX.get("real_grid_multi_ts_buckets"),  # type: ignore[arg-type]
        multi_ts_sample_prob=float(_BM_FORK_CTX.get("multi_ts_sample_prob", 0.0)),  # type: ignore[arg-type]
        regularize_m1=_BM_FORK_CTX.get("regularize_m1"),  # type: ignore[arg-type]
    )


VALID_OOF_ARTIFACT_KINDS: Tuple[str, ...] = (
    "true_oof",
    "frozen_teacher_prediction",
    "production_dev_prediction",
    "oracle_or_perturbed",
)
REQUIRED_OOF_PROVENANCE_KEYS = (
    "split_manifest_sha256",
    "fold_id",
    "m1_ckpt_hash",
    "bm_ckpt_hash",
    "m2_ckpt_hash",
    "reconciler_config_hash",
    "rerank_config_hash",
    "alignment_version",
    "offset_semantics",
    "artifact_kind",
)
FORBIDDEN_OOF_SPLITS = ("heldout_eval", "excluded_overlap")
_VALID_OOF_EVIDENCE_KEYS: Tuple[str, ...] = (
    "train_piece_ids",
    "seen_piece_ids",
    "train_work_ids",
    "seen_work_ids",
    "oof_piece_ids",
    "oof_work_ids",
)


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def compute_reconciler_config_hash(reconciler_config: object) -> str:
    """Compute canonical SHA256 digest of a ReconcilerConfig dataclass or dict."""
    import dataclasses
    import hashlib

    if dataclasses.is_dataclass(reconciler_config):
        cfg_dict = dataclasses.asdict(reconciler_config)
    elif isinstance(reconciler_config, dict):
        cfg_dict = dict(reconciler_config)
    else:
        cfg_dict = {"value": repr(reconciler_config)}
    canonical = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_manifest_anti_leakage_index(manifest_path: Path) -> Tuple[str, Dict[str, dict], set[str], set[str]]:
    import hashlib

    raw_bytes = Path(manifest_path).read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    manifest = json.loads(raw_bytes.decode("utf-8"))
    rows = manifest.get("rows", [])
    rows_by_id: Dict[str, dict] = {}
    forbidden_pieces: set[str] = set()
    forbidden_works: set[str] = set()
    for row in rows:
        pid = str(row.get("piece_id", ""))
        wid = str(row.get("canonical_work_id", ""))
        spl = str(row.get("split", ""))
        if pid:
            rows_by_id[pid] = row
        if spl in FORBIDDEN_OOF_SPLITS:
            if pid:
                forbidden_pieces.add(pid)
            if wid:
                forbidden_works.add(wid)
    return manifest_sha256, rows_by_id, forbidden_pieces, forbidden_works


def validate_oof_production_grid_cache(
    cache_or_path: object,
    *,
    manifest_path: Path,
    expected_m1_ckpt_hash: Optional[str] = None,
    expected_bm_ckpt_hash: Optional[str] = None,
    expected_m2_ckpt_hash: Optional[str] = None,
    expected_reconciler_config_hash: Optional[str] = None,
    expected_rerank_config_hash: Optional[str] = None,
    expected_topk_rerank: Optional[int] = None,
    expected_use_rust: Optional[bool] = None,
    model1_ckpt: Optional[Path] = None,
    bm_ckpt: Optional[Path] = None,
    model2_ckpt: Optional[Path] = None,
    reject_ckpt_hash_overrides: bool = False,
    expected_fold_id: Optional[str] = None,
    expected_alignment_version: str = ALIGNMENT_VERSION,
    expected_offset_semantics: str = DEFAULT_OFFSET_SEMANTICS,
    expected_artifact_kind: Optional[str] = None,
    allowed_artifact_kinds: Optional[Sequence[str]] = None,
    expected_split_policy_sha256: Optional[str] = None,
    allowed_splits: Tuple[str, ...] = ("train", "internal_dev"),
) -> dict:
    """Validate OOF production grid cache provenance hashes, artifact_kind, and anti-leakage boundaries."""
    if any(s in FORBIDDEN_OOF_SPLITS for s in allowed_splits):
        raise ValueError(f"allowed_splits must never include {FORBIDDEN_OOF_SPLITS}; got {allowed_splits}")

    if isinstance(cache_or_path, (str, Path)):
        payload = pickle.loads(Path(cache_or_path).read_bytes())
    elif isinstance(cache_or_path, dict):
        payload = cache_or_path
    else:
        raise TypeError(f"Expected Path or dict payload, got {type(cache_or_path).__name__}")

    prov = payload.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("OOF grid cache missing provenance metadata dict.")
    for req_k in REQUIRED_OOF_PROVENANCE_KEYS:
        val = prov.get(req_k)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"OOF grid cache provenance missing or empty required field '{req_k}'.")

    eff_k_val = prov.get("effective_topk_rerank")
    if isinstance(eff_k_val, bool) or not isinstance(eff_k_val, int) or eff_k_val < 1:
        raise ValueError(
            f"OOF grid cache provenance missing or invalid 'effective_topk_rerank': {eff_k_val!r}."
        )
    use_rust_val = prov.get("use_rust")
    if not isinstance(use_rust_val, bool):
        raise ValueError(f"OOF grid cache provenance missing or invalid boolean 'use_rust': {use_rust_val!r}.")

    art_kind = prov["artifact_kind"]
    if art_kind not in VALID_OOF_ARTIFACT_KINDS:
        raise ValueError(
            f"Invalid OOF artifact_kind={art_kind!r}; must be one of {VALID_OOF_ARTIFACT_KINDS}."
        )
    if allowed_artifact_kinds is not None:
        allowed_ak = tuple(str(k) for k in allowed_artifact_kinds)
        invalid_ak = [k for k in allowed_ak if k not in VALID_OOF_ARTIFACT_KINDS]
        if not allowed_ak or invalid_ak:
            raise ValueError(f"Invalid allowed_artifact_kinds={allowed_artifact_kinds!r}.")
        if art_kind not in allowed_ak:
            raise ValueError(
                f"OOF artifact_kind {art_kind!r} not in allowed_artifact_kinds={allowed_ak}."
            )
    if expected_artifact_kind is not None:
        exp_ak = str(expected_artifact_kind)
        if exp_ak not in VALID_OOF_ARTIFACT_KINDS:
            raise ValueError(f"Invalid expected_artifact_kind={expected_artifact_kind!r}.")
        if art_kind != exp_ak:
            raise ValueError(
                f"OOF artifact_kind mismatch: expected {exp_ak!r}, got {art_kind!r}."
            )

    sp_sha = prov.get("split_policy_sha256")
    if sp_sha is not None and (not isinstance(sp_sha, str) or not sp_sha.strip()):
        raise ValueError("OOF grid cache provenance field 'split_policy_sha256' must be a non-empty string or None.")
    if expected_split_policy_sha256 is not None and sp_sha != str(expected_split_policy_sha256):
        raise ValueError(
            f"OOF split_policy_sha256 mismatch: expected {expected_split_policy_sha256!r}, got {sp_sha!r}."
        )

    manifest_sha256, rows_by_id, forbidden_pieces, forbidden_works = _load_manifest_anti_leakage_index(Path(manifest_path))
    if prov["split_manifest_sha256"] != manifest_sha256:
        raise ValueError(
            f"OOF split_manifest_sha256 mismatch: cache has {prov['split_manifest_sha256']}, "
            f"manifest {manifest_path} has {manifest_sha256}."
        )
    if prov["alignment_version"] != expected_alignment_version:
        raise ValueError(
            f"OOF alignment_version mismatch: expected {expected_alignment_version!r}, got {prov['alignment_version']!r}."
        )
    if prov["offset_semantics"] != expected_offset_semantics:
        raise ValueError(
            f"OOF offset_semantics mismatch: expected {expected_offset_semantics!r}, got {prov['offset_semantics']!r}."
        )
    if expected_fold_id is not None and prov["fold_id"] != str(expected_fold_id):
        raise ValueError(f"OOF fold_id mismatch: expected {expected_fold_id!r}, got {prov['fold_id']!r}.")
    if expected_m1_ckpt_hash is not None and prov["m1_ckpt_hash"] != str(expected_m1_ckpt_hash):
        raise ValueError(
            f"OOF m1_ckpt_hash mismatch: expected {expected_m1_ckpt_hash!r}, got {prov['m1_ckpt_hash']!r}."
        )
    if expected_bm_ckpt_hash is not None and prov["bm_ckpt_hash"] != str(expected_bm_ckpt_hash):
        raise ValueError(
            f"OOF bm_ckpt_hash mismatch: expected {expected_bm_ckpt_hash!r}, got {prov['bm_ckpt_hash']!r}."
        )
    if expected_m2_ckpt_hash is not None and prov["m2_ckpt_hash"] != str(expected_m2_ckpt_hash):
        raise ValueError(
            f"OOF m2_ckpt_hash mismatch: expected {expected_m2_ckpt_hash!r}, got {prov['m2_ckpt_hash']!r}."
        )
    if expected_reconciler_config_hash is not None and prov["reconciler_config_hash"] != str(expected_reconciler_config_hash):
        raise ValueError(
            f"OOF reconciler_config_hash mismatch: expected {expected_reconciler_config_hash!r}, "
            f"got {prov['reconciler_config_hash']!r}."
        )
    if expected_rerank_config_hash is not None and prov["rerank_config_hash"] != str(expected_rerank_config_hash):
        raise ValueError(
            f"OOF rerank_config_hash mismatch: expected {expected_rerank_config_hash!r}, "
            f"got {prov['rerank_config_hash']!r}."
        )
    prov_k_vals = prov.get("effective_topk_rerank_values")
    if prov_k_vals is not None:
        if (
            not isinstance(prov_k_vals, (list, tuple))
            or len(prov_k_vals) == 0
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in prov_k_vals)
        ):
            raise ValueError(
                f"OOF grid cache provenance invalid 'effective_topk_rerank_values': {prov_k_vals!r}."
            )
        if sorted(set(prov_k_vals)) != list(prov_k_vals) or eff_k_val != min(prov_k_vals):
            raise ValueError(
                f"OOF provenance effective_topk_rerank={eff_k_val!r} inconsistent with effective_topk_rerank_values={prov_k_vals!r}."
            )
    if prov.get("rerank_executed") is False and (eff_k_val != 1 or (prov_k_vals is not None and list(prov_k_vals) != [1])):
        raise ValueError(
            f"OOF provenance claims rerank_executed=False with non-unit effective_topk_rerank={eff_k_val!r}."
        )
    if prov.get("grid_inference_executed") is False and (prov.get("rerank_executed") is True or eff_k_val != 1):
        raise ValueError(
            "OOF provenance claims grid_inference_executed=False alongside reranking/top-K > 1."
        )
    if expected_topk_rerank is not None:
        exp_k = int(expected_topk_rerank)
        if eff_k_val != exp_k:
            raise ValueError(
                f"OOF effective_topk_rerank mismatch: expected {exp_k!r}, got {eff_k_val!r}."
            )
        if prov_k_vals is not None and [int(v) for v in prov_k_vals] != [exp_k]:
            raise ValueError(
                f"OOF effective_topk_rerank_values {prov_k_vals!r} is not uniformly [{exp_k}]."
            )
        if exp_k > 1 and prov.get("rerank_executed") is False:
            raise ValueError(
                f"OOF cache claims effective_topk_rerank={exp_k}, but provenance records rerank_executed=False."
            )
    if expected_use_rust is not None and use_rust_val is not bool(expected_use_rust):
        raise ValueError(
            f"OOF use_rust mismatch: expected {bool(expected_use_rust)!r}, got {use_rust_val!r}."
        )
    if reject_ckpt_hash_overrides and prov.get("ckpt_hash_overridden"):
        raise ValueError(
            f"OOF cache provenance used symbolic checkpoint hash overrides: {prov.get('ckpt_hash_overrides')!r}."
        )

    for label, ckpt_path_opt, exp_hash_opt, hash_key, fsha_key in (
        ("model1_ckpt", model1_ckpt, expected_m1_ckpt_hash, "m1_ckpt_hash", "m1_ckpt_file_sha256"),
        ("bm_ckpt", bm_ckpt, expected_bm_ckpt_hash, "bm_ckpt_hash", "bm_ckpt_file_sha256"),
        ("model2_ckpt", model2_ckpt, expected_m2_ckpt_hash, "m2_ckpt_hash", "m2_ckpt_file_sha256"),
    ):
        if ckpt_path_opt is not None:
            cp = Path(ckpt_path_opt)
            if not cp.is_file():
                raise FileNotFoundError(f"Checkpoint file not found for {label}: {cp}")
            actual_sha = _sha256_file(cp)
            if exp_hash_opt is not None and str(exp_hash_opt) != actual_sha:
                raise ValueError(
                    f"Supplied {label} SHA256 ({actual_sha}) mismatches expected {hash_key} ({exp_hash_opt})."
                )
            if prov.get(fsha_key) is not None and str(prov[fsha_key]) != actual_sha:
                raise ValueError(
                    f"OOF {fsha_key} mismatch against supplied {label}: expected {actual_sha}, got {prov[fsha_key]!r}."
                )
            if str(prov.get(hash_key)) != actual_sha:
                raise ValueError(
                    f"OOF {hash_key} mismatch against supplied {label}: expected {actual_sha}, got {prov.get(hash_key)!r}."
                )

    for pid in prov.get("piece_ids", []):
        pid_s = str(pid)
        if pid_s in forbidden_pieces:
            raise ValueError(f"OOF cache leakage violation: forbidden heldout/excluded piece_id {pid_s!r} in provenance.")
    for wid in prov.get("work_ids", []):
        wid_s = str(wid)
        if wid_s in forbidden_works:
            raise ValueError(f"OOF cache leakage violation: forbidden heldout/excluded work_id {wid_s!r} in provenance.")

    items = payload.get("items", [])
    seen_item_keys: set[Tuple[str, str]] = set()
    prov_fold_pieces = {str(p) for p in prov.get("fold_piece_ids", [])} if prov.get("fold_piece_ids") else None
    prov_fold_works = {str(w) for w in prov.get("fold_work_ids", [])} if prov.get("fold_work_ids") else None
    has_train_items = False
    has_item_exec_fields = False
    missing_item_exec_fields = False
    item_eff_ks: List[int] = []
    item_reranked_flags: List[bool] = []
    item_inferred_flags: List[bool] = []
    item_rerank_methods: List[str] = []

    for idx, it in enumerate(items):
        pid = str(it.get("piece_id", ""))
        wid = str(it.get("work_id", ""))
        spl = str(it.get("split", ""))
        skind = str(it.get("source_kind", "")).strip()
        if not skind:
            raise ValueError(f"OOF cache item {idx} missing non-empty source_kind.")
        ikey = (pid, skind)
        if ikey in seen_item_keys:
            raise ValueError(f"OOF cache duplicate item key (piece_id, source_kind)={ikey!r} at index {idx}.")
        seen_item_keys.add(ikey)

        if pid in forbidden_pieces or wid in forbidden_works or spl in FORBIDDEN_OOF_SPLITS:
            raise ValueError(
                f"OOF cache anti-leakage violation at item {idx}: piece_id={pid!r}, work_id={wid!r}, split={spl!r}."
            )
        row = rows_by_id.get(pid)
        if row is None:
            raise ValueError(f"OOF cache item {idx} has unknown piece_id={pid!r} not in manifest {manifest_path}.")
        row_split = str(row.get("split", ""))
        manifest_wid = str(row.get("canonical_work_id", ""))
        if wid and manifest_wid and wid != manifest_wid:
            raise ValueError(
                f"OOF cache item {idx} work_id mismatch for {pid!r}: item has {wid!r}, manifest has {manifest_wid!r}."
            )
        eff_wid = manifest_wid or wid
        if eff_wid in forbidden_works:
            raise ValueError(
                f"OOF cache anti-leakage violation at item {idx}: piece_id={pid!r}, canonical_work_id={eff_wid!r}."
            )
        if spl != row_split:
            raise ValueError(
                f"OOF cache item {idx} split spoofing/mismatch for {pid!r}: item has {spl!r}, manifest has {row_split!r}."
            )
        if row_split not in allowed_splits:
            raise ValueError(
                f"OOF cache item {idx} piece_id={pid!r} belongs to split {row_split!r} outside allowed_splits={allowed_splits}."
            )
        if row_split == "train":
            has_train_items = True
        if prov_fold_pieces is not None and pid not in prov_fold_pieces:
            raise ValueError(f"OOF item {idx} piece_id={pid!r} not in declared fold_piece_ids.")
        if prov_fold_works is not None and eff_wid not in prov_fold_works:
            raise ValueError(f"OOF item {idx} work_id={eff_wid!r} not in declared fold_work_ids.")
        if str(it.get("alignment_version", prov["alignment_version"])) != prov["alignment_version"]:
            raise ValueError(f"OOF item {idx} alignment_version mismatch.")
        if str(it.get("offset_semantics", prov["offset_semantics"])) != prov["offset_semantics"]:
            raise ValueError(f"OOF item {idx} offset_semantics mismatch.")
        if str(it.get("fold_id", prov["fold_id"])) != prov["fold_id"]:
            raise ValueError(f"OOF item {idx} fold_id mismatch.")

        has_exec_any = any(
            k in it for k in ("effective_topk_rerank", "rerank_executed", "grid_inference_executed")
        )
        if has_exec_any:
            if not all(k in it for k in ("effective_topk_rerank", "rerank_executed", "grid_inference_executed")):
                raise ValueError(
                    f"OOF item {idx} has partial execution tracking keys; expected all or none."
                )
            has_item_exec_fields = True
            it_k = it["effective_topk_rerank"]
            it_rr = it["rerank_executed"]
            it_inf = it["grid_inference_executed"]
            if isinstance(it_k, bool) or not isinstance(it_k, int) or it_k < 1:
                raise ValueError(f"OOF item {idx} invalid effective_topk_rerank={it_k!r}.")
            if not isinstance(it_rr, bool) or not isinstance(it_inf, bool):
                raise ValueError(f"OOF item {idx} invalid boolean rerank_executed/grid_inference_executed.")
            if (not it_inf) and (it_rr or it_k != 1):
                raise ValueError(
                    f"OOF item {idx} claims rerank_executed={it_rr!r}, effective_topk_rerank={it_k!r} with grid_inference_executed=False."
                )
            if (not it_rr) and it_k != 1:
                raise ValueError(f"OOF item {idx} claims effective_topk_rerank={it_k!r} with rerank_executed=False.")
            if it_rr and it_k <= 1:
                raise ValueError(f"OOF item {idx} claims rerank_executed=True with effective_topk_rerank={it_k!r}.")
            item_eff_ks.append(int(it_k))
            item_reranked_flags.append(bool(it_rr))
            item_inferred_flags.append(bool(it_inf))
            if "rerank_method" in it:
                item_rerank_methods.append(str(it["rerank_method"]))
        elif has_item_exec_fields:
            missing_item_exec_fields = True

    if missing_item_exec_fields:
        raise ValueError("OOF cache items are inconsistent in execution tracking provenance fields.")
    if has_item_exec_fields:
        calc_k_vals = sorted(set(item_eff_ks))
        if eff_k_val != min(calc_k_vals):
            raise ValueError(
                f"OOF provenance effective_topk_rerank={eff_k_val!r} mismatches per-item minimum {min(calc_k_vals)!r}."
            )
        if prov_k_vals is not None and [int(v) for v in prov_k_vals] != calc_k_vals:
            raise ValueError(
                f"OOF provenance effective_topk_rerank_values={prov_k_vals!r} mismatches per-item values {calc_k_vals!r}."
            )
        calc_any_rr = any(item_reranked_flags)
        calc_all_rr = bool(items) and all(item_reranked_flags)
        calc_any_inf = any(item_inferred_flags)
        calc_all_inf = bool(items) and all(item_inferred_flags)
        if "rerank_executed" in prov and prov["rerank_executed"] is not calc_any_rr:
            raise ValueError(
                f"OOF provenance rerank_executed={prov['rerank_executed']!r} mismatches per-item flags ({calc_any_rr!r})."
            )
        if "all_reranked" in prov and prov["all_reranked"] is not calc_all_rr:
            raise ValueError(
                f"OOF provenance all_reranked={prov['all_reranked']!r} mismatches per-item flags ({calc_all_rr!r})."
            )
        if "grid_inference_executed" in prov and prov["grid_inference_executed"] is not calc_any_inf:
            raise ValueError(
                f"OOF provenance grid_inference_executed={prov['grid_inference_executed']!r} mismatches per-item flags ({calc_any_inf!r})."
            )
        if "all_grids_inferred" in prov and prov["all_grids_inferred"] is not calc_all_inf:
            raise ValueError(
                f"OOF provenance all_grids_inferred={prov['all_grids_inferred']!r} mismatches per-item flags ({calc_all_inf!r})."
            )
        if item_rerank_methods and "rerank_methods" in prov:
            if list(prov["rerank_methods"]) != sorted(set(item_rerank_methods)):
                raise ValueError(
                    f"OOF provenance rerank_methods={prov['rerank_methods']!r} mismatches per-item methods."
                )

    if has_train_items and art_kind == "production_dev_prediction":
        raise ValueError(
            "OOF cache with artifact_kind='production_dev_prediction' cannot contain 'train' split items."
        )
    if (
        has_train_items
        and allowed_artifact_kinds is None
        and expected_artifact_kind is None
        and art_kind != "true_oof"
    ):
        raise ValueError(
            f"OOF cache containing 'train' split items requires artifact_kind='true_oof' unless explicitly allowed; got {art_kind!r}."
        )
    if has_train_items and art_kind == "true_oof":
        if prov.get("oof_membership_verified") is not True:
            raise ValueError("OOF cache contains 'train' split items without verified out-of-fold fold membership.")
        ev_map = prov.get("checkpoint_oof_evidence")
        if not isinstance(ev_map, dict):
            raise ValueError("OOF cache with artifact_kind='true_oof' missing checkpoint_oof_evidence dict.")
        recognized_specs = (
            ("model1_ckpt", "m1_ckpt_file_sha256"),
            ("bm_ckpt", "bm_ckpt_file_sha256"),
            ("model2_ckpt", "m2_ckpt_file_sha256"),
        )
        extra_lbls = set(ev_map.keys()) - {lbl for lbl, _ in recognized_specs}
        if extra_lbls:
            raise ValueError(
                f"OOF cache checkpoint_oof_evidence contains unrecognized checkpoint key(s): {sorted(extra_lbls)!r}."
            )
        verified_ckpts = 0
        for lbl, fsha_key in recognized_specs:
            fsha_val = prov.get(fsha_key)
            ev_lbl = ev_map.get(lbl)
            if ev_lbl is not None:
                if not isinstance(ev_lbl, (list, tuple)) or len(ev_lbl) == 0:
                    raise ValueError(
                        f"OOF cache with artifact_kind='true_oof' has empty checkpoint_oof_evidence for '{lbl}'."
                    )
                invalid_ev = [ek for ek in ev_lbl if ek not in _VALID_OOF_EVIDENCE_KEYS]
                if invalid_ev:
                    raise ValueError(
                        f"OOF cache checkpoint_oof_evidence for '{lbl}' has unrecognized evidence key(s): {invalid_ev!r}."
                    )
                if not _is_valid_sha256_hex(fsha_val):
                    raise ValueError(
                        f"OOF cache with artifact_kind='true_oof' has evidence for '{lbl}' without valid 64-hex {fsha_key}."
                    )
                verified_ckpts += 1
            elif fsha_val is not None:
                if not _is_valid_sha256_hex(fsha_val):
                    raise ValueError(
                        f"OOF cache provenance {fsha_key} must be a valid 64-hex SHA256 digest, got {fsha_val!r}."
                    )
                raise ValueError(
                    f"OOF cache with artifact_kind='true_oof' missing checkpoint OOF evidence for '{lbl}'."
                )
        if verified_ckpts == 0:
            raise ValueError(
                "OOF cache with artifact_kind='true_oof' containing 'train' split items requires "
                "at least one recognized checkpoint with both valid 64-hex *_ckpt_file_sha256 and recognized evidence."
            )

    return prov


def load_oof_production_grid_cache(
    cache_path: Path,
    *,
    manifest_path: Path,
    expected_m1_ckpt_hash: Optional[str] = None,
    expected_bm_ckpt_hash: Optional[str] = None,
    expected_m2_ckpt_hash: Optional[str] = None,
    expected_reconciler_config_hash: Optional[str] = None,
    expected_rerank_config_hash: Optional[str] = None,
    expected_topk_rerank: Optional[int] = None,
    expected_use_rust: Optional[bool] = None,
    model1_ckpt: Optional[Path] = None,
    bm_ckpt: Optional[Path] = None,
    model2_ckpt: Optional[Path] = None,
    reject_ckpt_hash_overrides: bool = False,
    expected_fold_id: Optional[str] = None,
    expected_alignment_version: str = ALIGNMENT_VERSION,
    expected_offset_semantics: str = DEFAULT_OFFSET_SEMANTICS,
    expected_artifact_kind: Optional[str] = None,
    allowed_artifact_kinds: Optional[Sequence[str]] = None,
    expected_split_policy_sha256: Optional[str] = None,
    allowed_splits: Tuple[str, ...] = ("train", "internal_dev"),
) -> dict:
    """Load and validate an OOF production grid cache pickle payload."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"OOF grid cache not found: {cache_path}")
    payload = pickle.loads(cache_path.read_bytes())
    validate_oof_production_grid_cache(
        payload,
        manifest_path=manifest_path,
        expected_m1_ckpt_hash=expected_m1_ckpt_hash,
        expected_bm_ckpt_hash=expected_bm_ckpt_hash,
        expected_m2_ckpt_hash=expected_m2_ckpt_hash,
        expected_reconciler_config_hash=expected_reconciler_config_hash,
        expected_rerank_config_hash=expected_rerank_config_hash,
        expected_topk_rerank=expected_topk_rerank,
        expected_use_rust=expected_use_rust,
        model1_ckpt=model1_ckpt,
        bm_ckpt=bm_ckpt,
        model2_ckpt=model2_ckpt,
        reject_ckpt_hash_overrides=reject_ckpt_hash_overrides,
        expected_fold_id=expected_fold_id,
        expected_alignment_version=expected_alignment_version,
        expected_offset_semantics=expected_offset_semantics,
        expected_artifact_kind=expected_artifact_kind,
        allowed_artifact_kinds=allowed_artifact_kinds,
        expected_split_policy_sha256=expected_split_policy_sha256,
        allowed_splits=allowed_splits,
    )
    return payload


def _extract_checkpoint_membership(
    extra: Optional[Mapping[str, Any]],
) -> Tuple[set[str], set[str], Optional[set[str]], Optional[set[str]], Tuple[str, ...]]:
    """Extract training-exclusion and OOF membership evidence from a single checkpoint's `extra` dict."""
    train_p: set[str] = set()
    train_w: set[str] = set()
    oof_p: Optional[set[str]] = None
    oof_w: Optional[set[str]] = None
    ev_keys: List[str] = []
    if not isinstance(extra, Mapping):
        return train_p, train_w, oof_p, oof_w, ()
    for k in ("train_piece_ids", "seen_piece_ids"):
        val = extra.get(k)
        if isinstance(val, (list, tuple, set)) and len(val) > 0:
            train_p.update(str(x) for x in val)
            ev_keys.append(k)
    for k in ("train_work_ids", "seen_work_ids"):
        val = extra.get(k)
        if isinstance(val, (list, tuple, set)) and len(val) > 0:
            train_w.update(str(x) for x in val)
            ev_keys.append(k)
    if isinstance(extra.get("oof_piece_ids"), (list, tuple, set)):
        oof_p = {str(x) for x in extra["oof_piece_ids"]}
        ev_keys.append("oof_piece_ids")
    if isinstance(extra.get("oof_work_ids"), (list, tuple, set)):
        oof_w = {str(x) for x in extra["oof_work_ids"]}
        ev_keys.append("oof_work_ids")
    return train_p, train_w, oof_p, oof_w, tuple(ev_keys)


def _resolve_fold_membership(
    fold_id: str,
    fold_piece_ids: Optional[Sequence[str]],
    fold_work_ids: Optional[Sequence[str]],
    fold_spec_path: Optional[Path],
    m1_extra: dict,
    bm_extra: dict,
    m2_extra: Optional[dict] = None,
) -> Tuple[Optional[set[str]], Optional[set[str]], set[str], set[str]]:
    """Resolve and intersect fold OOF targets and checkpoint training-exclusion sets."""
    explicit_pieces: Optional[set[str]] = {str(p) for p in fold_piece_ids} if fold_piece_ids is not None else None
    explicit_works: Optional[set[str]] = {str(w) for w in fold_work_ids} if fold_work_ids is not None else None

    if fold_spec_path is not None:
        spec = json.loads(Path(fold_spec_path).read_text(encoding="utf-8"))
        if isinstance(spec, dict) and str(fold_id) in spec and isinstance(spec[str(fold_id)], (dict, list)):
            entry = spec[str(fold_id)]
        else:
            entry = spec
        if isinstance(entry, dict):
            if entry.get("piece_ids") is not None:
                spec_p = {str(x) for x in entry["piece_ids"]}
                explicit_pieces = spec_p if explicit_pieces is None else (explicit_pieces & spec_p)
            if entry.get("work_ids") is not None:
                spec_w = {str(x) for x in entry["work_ids"]}
                explicit_works = spec_w if explicit_works is None else (explicit_works & spec_w)
        elif isinstance(entry, list):
            spec_p = {str(x) for x in entry}
            explicit_pieces = spec_p if explicit_pieces is None else (explicit_pieces & spec_p)

    ckpt_train_pieces: set[str] = set()
    ckpt_train_works: set[str] = set()
    ckpt_oof_pieces: Optional[set[str]] = None
    ckpt_oof_works: Optional[set[str]] = None

    for extra in (m1_extra, bm_extra, m2_extra):
        tp, tw, op, ow, _ = _extract_checkpoint_membership(extra)
        ckpt_train_pieces.update(tp)
        ckpt_train_works.update(tw)
        if op is not None:
            ckpt_oof_pieces = op if ckpt_oof_pieces is None else (ckpt_oof_pieces & op)
        if ow is not None:
            ckpt_oof_works = ow if ckpt_oof_works is None else (ckpt_oof_works & ow)

    if explicit_pieces is not None and ckpt_oof_pieces is not None:
        outside_p = explicit_pieces - ckpt_oof_pieces
        if outside_p:
            raise ValueError(
                f"Explicit fold_piece_ids include pieces outside checkpoint oof_piece_ids intersection: {sorted(outside_p)[:5]}"
            )
    if explicit_works is not None and ckpt_oof_works is not None:
        outside_w = explicit_works - ckpt_oof_works
        if outside_w:
            raise ValueError(
                f"Explicit fold_work_ids include works outside checkpoint oof_work_ids intersection: {sorted(outside_w)[:5]}"
            )

    if explicit_pieces is not None and ckpt_oof_pieces is not None:
        fold_pieces: Optional[set[str]] = explicit_pieces & ckpt_oof_pieces
    else:
        fold_pieces = explicit_pieces if explicit_pieces is not None else ckpt_oof_pieces

    if explicit_works is not None and ckpt_oof_works is not None:
        fold_works: Optional[set[str]] = explicit_works & ckpt_oof_works
    else:
        fold_works = explicit_works if explicit_works is not None else ckpt_oof_works

    return fold_pieces, fold_works, ckpt_train_pieces, ckpt_train_works


def build_oof_production_grid_cache(
    *,
    manifest_path: Path,
    output_path: Path,
    fold_id: str = "fold_0",
    asap_dir: Optional[Path] = None,
    maestro_dir: Optional[Path] = None,
    model1_ckpt: Optional[Path] = None,
    bm_ckpt: Optional[Path] = None,
    model2_ckpt: Optional[Path] = None,
    v050_cache_dir: Optional[Path] = None,
    v050_checkpoint_dir: Optional[Path] = None,
    v040_cache_dir: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
    items: Optional[Sequence[dict]] = None,
    reconciler_config: Optional[object] = None,
    m1_ckpt_hash: Optional[str] = None,
    bm_ckpt_hash: Optional[str] = None,
    model2_ckpt_hash: Optional[str] = None,
    allowed_splits: Tuple[str, ...] = ("train", "internal_dev"),
    fold_piece_ids: Optional[Sequence[str]] = None,
    fold_work_ids: Optional[Sequence[str]] = None,
    fold_spec_path: Optional[Path] = None,
    offset_semantics: str = DEFAULT_OFFSET_SEMANTICS,
    max_items: Optional[int] = None,
    artifact_kind: Optional[str] = None,
    split_policy_sha256: Optional[str] = None,
    split_policy_path: Optional[Path] = None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[object] = None,
    use_rust: bool = True,
    runtime_version: Optional[str] = None,
    enable_dn_level_selector: Optional[bool] = None,
    dn_selector_ambig_thresh: Optional[float] = None,
) -> Path:
    """Build and validate a manifest-provenance OOF production beat-grid cache."""
    import dataclasses

    from .eval_m2 import (
        _extract_reconciler_override_map,
        _resolve_reconciler_config,
        _resolve_rerank_config,
        infer_production_beatgrid,
    )

    if any(s in FORBIDDEN_OOF_SPLITS for s in allowed_splits):
        raise ValueError(f"allowed_splits cannot include {FORBIDDEN_OOF_SPLITS}; got {allowed_splits}")

    if artifact_kind is None:
        eff_artifact_kind = (
            "production_dev_prediction"
            if set(allowed_splits).issubset({"internal_dev"})
            else "true_oof"
        )
    else:
        eff_artifact_kind = str(artifact_kind)
    if eff_artifact_kind not in VALID_OOF_ARTIFACT_KINDS:
        raise ValueError(
            f"Invalid artifact_kind={eff_artifact_kind!r}; must be one of {VALID_OOF_ARTIFACT_KINDS}."
        )

    resolved_split_policy_sha256: Optional[str] = None
    if split_policy_path is not None:
        sp_p = Path(split_policy_path)
        if not sp_p.is_file():
            raise FileNotFoundError(f"Split policy file not found: {sp_p}")
        resolved_split_policy_sha256 = _sha256_file(sp_p)
    if split_policy_sha256 is not None:
        sp_s = str(split_policy_sha256).strip()
        if not sp_s:
            raise ValueError("split_policy_sha256 must be non-empty when provided.")
        if resolved_split_policy_sha256 is not None and sp_s != resolved_split_policy_sha256:
            raise ValueError(
                f"split_policy_sha256 ({sp_s!r}) mismatches split_policy_path SHA256 ({resolved_split_policy_sha256!r})."
            )
        resolved_split_policy_sha256 = sp_s

    manifest_path = Path(manifest_path)
    output_path = Path(output_path)
    manifest_sha256, rows_by_id, forbidden_pieces, forbidden_works = _load_manifest_anti_leakage_index(manifest_path)

    m1_model = None
    m1_extra: dict = {}
    m1_file_sha: Optional[str] = None
    if model1_ckpt is not None:
        m1_path = Path(model1_ckpt)
        if not m1_path.is_file():
            raise FileNotFoundError(f"Model 1 checkpoint not found: {m1_path}")
        m1_file_sha = _sha256_file(m1_path)
        resolved_m1_hash = str(m1_ckpt_hash) if m1_ckpt_hash else m1_file_sha
        if items is None:
            from .train_model1 import load_model1_checkpoint

            m1_model, m1_extra = load_model1_checkpoint(m1_path)
        else:
            with m1_path.open("rb") as f:
                m1_extra = pickle.load(f).get("extra", {})
    else:
        resolved_m1_hash = str(m1_ckpt_hash or "none")

    bm_model = None
    bm_extra: dict = {}
    bm_file_sha: Optional[str] = None
    if bm_ckpt is not None:
        bm_path = Path(bm_ckpt)
        if not bm_path.is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {bm_path}")
        bm_file_sha = _sha256_file(bm_path)
        resolved_bm_hash = str(bm_ckpt_hash) if bm_ckpt_hash else bm_file_sha
        bm_model, bm_extra = load_beat_metre_checkpoint(bm_path)
    else:
        resolved_bm_hash = str(bm_ckpt_hash or "none")

    m2_model = None
    m2_extra: dict = {}
    m2_file_sha: Optional[str] = None
    if model2_ckpt is not None:
        m2_path = Path(model2_ckpt)
        if not m2_path.is_file():
            raise FileNotFoundError(f"Model 2 checkpoint not found: {m2_path}")
        m2_file_sha = _sha256_file(m2_path)
        resolved_m2_hash = str(model2_ckpt_hash) if model2_ckpt_hash else m2_file_sha
        from .train_model2 import load_model2_checkpoint

        m2_model, m2_extra = load_model2_checkpoint(m2_path)
    else:
        resolved_m2_hash = str(model2_ckpt_hash or "none")

    fold_pieces, fold_works, ckpt_train_pieces, ckpt_train_works = _resolve_fold_membership(
        str(fold_id),
        fold_piece_ids,
        fold_work_ids,
        fold_spec_path,
        m1_extra,
        bm_extra,
        m2_extra,
    )
    # Propagate piece-level exclusions to canonical work level across the manifest
    for tp_pid in list(ckpt_train_pieces):
        tp_row = rows_by_id.get(tp_pid)
        if tp_row is not None:
            tp_wid = str(tp_row.get("canonical_work_id", ""))
            if tp_wid:
                ckpt_train_works.add(tp_wid)

    ckpt_specs = (
        ("model1_ckpt", model1_ckpt is not None, _extract_checkpoint_membership(m1_extra)[4]),
        ("bm_ckpt", bm_ckpt is not None, _extract_checkpoint_membership(bm_extra)[4]),
        ("model2_ckpt", model2_ckpt is not None, _extract_checkpoint_membership(m2_extra)[4]),
    )
    checkpoint_oof_evidence = {lbl: (list(ev) if sup else None) for lbl, sup, ev in ckpt_specs}
    has_any_ckpt_evidence = any(bool(ev) for _lbl, sup, ev in ckpt_specs if sup)
    all_ckpts_have_evidence = bool(has_any_ckpt_evidence) and all(
        bool(ev) for _lbl, sup, ev in ckpt_specs if sup
    )

    if "train" in allowed_splits:
        if eff_artifact_kind == "true_oof":
            if fold_pieces is None and fold_works is None and not ckpt_train_pieces and not ckpt_train_works:
                raise ValueError(
                    "Building an OOF cache over 'train' split requires explicit fold membership "
                    "(fold_piece_ids, fold_work_ids, or --oof-fold-spec) or checkpoint training-exclusion metadata."
                )
            for lbl, sup, ev in ckpt_specs:
                if sup and not ev:
                    raise ValueError(
                        f"Building 'true_oof' cache over 'train' split requires training-exclusion or OOF membership "
                        f"metadata on contributing checkpoint '{lbl}'."
                    )

    rec_override_map = _extract_reconciler_override_map(reconciler_config, m1_extra)
    rec_cfg = _resolve_reconciler_config(reconciler_config, m1_extra)
    eff_rerank_cfg = _resolve_rerank_config(rerank_cfg)
    rec_hash_payload = dict(dataclasses.asdict(rec_cfg))
    if runtime_version is not None:
        rec_hash_payload["runtime_version"] = str(runtime_version)
    if enable_dn_level_selector is not None:
        rec_hash_payload["enable_dn_level_selector"] = bool(enable_dn_level_selector)
    elif runtime_version == "v1.2.0":
        rec_hash_payload["enable_dn_level_selector"] = True
    if dn_selector_ambig_thresh is not None:
        rec_hash_payload["dn_selector_ambig_thresh"] = float(dn_selector_ambig_thresh)
    elif runtime_version == "v1.2.0":
        rec_hash_payload["dn_selector_ambig_thresh"] = 0.0
    rec_hash = compute_reconciler_config_hash(rec_hash_payload)
    rerank_hash = compute_reconciler_config_hash(dataclasses.asdict(eff_rerank_cfg))

    raw_entries: List[Tuple[dict, Optional[dict]]] = []
    if items is not None:
        raw_entries = [(dict(it), None) for it in items]
    else:
        if asap_dir is None or maestro_dir is None or m1_model is None:
            raise ValueError("asap_dir, maestro_dir, and model1_ckpt are required when items=None.")
        from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
        from ..transcribe import AudioTranscriber, load_cached_transcription

        anns = load_annotations_json(Path(asap_dir))
        v050_probe = (
            AudioTranscriber(
                Path(v050_checkpoint_dir),
                cache_dir=Path(v050_cache_dir),
                pedal_extend_threshold=None,
                decoder="rust",
                finger_release=True,
            )
            if (v050_cache_dir is not None and Path(v050_cache_dir).is_dir() and v050_checkpoint_dir is not None)
            else None
        )
        v040_probe = (
            AudioTranscriber(
                Path(checkpoint_dir),
                cache_dir=Path(v040_cache_dir),
                pedal_extend_threshold=None,
                decoder="rust",
            )
            if (v040_cache_dir is not None and Path(v040_cache_dir).is_dir() and checkpoint_dir is not None)
            else None
        )

        for e in list_asap_entries(Path(asap_dir), Path(maestro_dir), annotations=anns):
            if e.piece_id in forbidden_pieces:
                continue
            row = rows_by_id.get(e.piece_id)
            if row is None or str(row.get("split", "")) not in allowed_splits:
                continue
            wid_e = str(row.get("canonical_work_id", ""))
            if wid_e in forbidden_works:
                continue
            if fold_pieces is not None and e.piece_id not in fold_pieces:
                continue
            if fold_works is not None and wid_e not in fold_works:
                continue
            if e.piece_id in ckpt_train_pieces or wid_e in ckpt_train_works:
                raise ValueError(
                    f"In-sample checkpoint leakage: piece_id={e.piece_id!r} (work_id={wid_e!r}) "
                    "was in checkpoint training membership."
                )

            piece = load_asap_piece(e, Path(asap_dir), Path(maestro_dir), annotations=anns, load_score_alignment=False)
            if len(piece.beats_sec) < 8:
                continue

            source_views: List[Tuple[str, float, List[NoteEvent], List[PedalInterval]]] = [
                ("asap_clean", 0.0, piece.notes, piece.pedals),
            ]
            if v050_probe is not None:
                cpath5 = v050_probe.cache_path_for(e.piece_id)
                if cpath5 is not None and cpath5.is_file():
                    tx5_notes, tx5_peds, _ = load_cached_transcription(cpath5)
                    if tx5_notes:
                        source_views.append(("asap_v050_fr", 0.0, tx5_notes, tx5_peds))
            if v040_probe is not None:
                cpath4 = v040_probe.cache_path_for(e.piece_id)
                if cpath4 is not None and cpath4.is_file():
                    tx4_notes, tx4_peds, _ = load_cached_transcription(cpath4)
                    if tx4_notes:
                        source_views.append(("asap_v040", 1.0, tx4_notes, tx4_peds))

            for skind, off_sem, use_notes, use_pedals in source_views:
                pg, aux = infer_production_beatgrid(
                    use_notes,
                    use_pedals,
                    model1=m1_model,
                    model1_extra=m1_extra,
                    model2=m2_model,
                    beat_metre_model=bm_model,
                    topk_rerank=int(topk_rerank),
                    rerank_cfg=eff_rerank_cfg,
                    offset_semantics=off_sem,
                    reconciler_cfg=rec_override_map,
                    use_rust=bool(use_rust),
                    return_aux=True,
                    runtime_version=runtime_version,
                    enable_dn_level_selector=enable_dn_level_selector,
                    dn_selector_ambig_thresh=dn_selector_ambig_thresh,
                )
                em_trim = aux.get("emissions")
                trim_off = float(aux.get("trim_offset_sec", 0.0))
                m1_preds_native = (
                    _compact_m1_predictions(em_trim, timeline_origin_sec=trim_off)
                    if em_trim is not None
                    else None
                )
                raw_entries.append(
                    (
                        {
                            "piece_id": piece.piece_id,
                            "work_id": wid_e,
                            "split": str(row["split"]),
                            "source_kind": skind,
                            "source_offset_semantics": float(off_sem),
                            "notes": use_notes,
                            "pedals": use_pedals,
                            "beats_sec": piece.beats_sec,
                            "downbeats_sec": piece.downbeats_sec,
                            "beat_types": piece.beat_types,
                            "time_signatures": piece.time_signatures,
                            "m1_preds": m1_preds_native,
                            "pred_grid": pg,
                            "trim_offset_sec": trim_off,
                        },
                        {
                            "rerank_executed": bool(aux["rerank_executed"]),
                            "effective_topk_rerank": int(aux["effective_topk_rerank"]),
                            "rerank_method": str(aux["rerank_method"]),
                        },
                    )
                )
                if max_items is not None and len(raw_entries) >= int(max_items):
                    break
            if max_items is not None and len(raw_entries) >= int(max_items):
                break

    records: List[dict] = []
    seen_keys: set[Tuple[str, str]] = set()
    for it, builder_aux in raw_entries:
        rec_in = dict(it)
        for spoof_k in (
            "_grid_finalized",
            "_grid_inference_executed",
            "_rerank_executed",
            "_effective_topk_rerank",
            "_rerank_method",
        ):
            rec_in.pop(spoof_k, None)
        if builder_aux is not None:
            grid_finalized = True
            item_grid_inferred = True
            item_rerank_executed = bool(builder_aux["rerank_executed"])
            item_eff_k = int(builder_aux["effective_topk_rerank"])
            item_rerank_method = str(builder_aux["rerank_method"])
        else:
            grid_finalized = False
            item_grid_inferred = False
            item_rerank_executed = False
            item_eff_k = 1
            item_rerank_method = "none"
        pid = str(rec_in.get("piece_id", ""))
        row = rows_by_id.get(pid)
        if pid in forbidden_pieces or row is None:
            raise ValueError(f"Rejected piece_id={pid!r}: forbidden or absent from manifest {manifest_path}.")
        row_split = str(row.get("split", ""))
        manifest_wid = str(row.get("canonical_work_id", ""))
        supplied_wid = str(rec_in.get("work_id") or "")
        if supplied_wid and manifest_wid and supplied_wid != manifest_wid:
            raise ValueError(
                f"Rejected piece_id={pid!r}: work_id={supplied_wid!r} mismatches manifest canonical_work_id={manifest_wid!r}."
            )
        wid = manifest_wid or supplied_wid
        spl = str(rec_in.get("split") or row_split)
        skind = str(rec_in.get("source_kind", "asap_clean")).strip() or "asap_clean"
        if row_split in FORBIDDEN_OOF_SPLITS or spl in FORBIDDEN_OOF_SPLITS or wid in forbidden_works:
            raise ValueError(f"Rejected piece_id={pid!r} (work_id={wid!r}, split={spl!r}): heldout/excluded overlap.")
        if spl != row_split or row_split not in allowed_splits:
            raise ValueError(f"Rejected piece_id={pid!r}: split={spl!r} mismatches manifest={row_split!r} or not allowed.")
        if pid in ckpt_train_pieces or wid in ckpt_train_works:
            raise ValueError(
                f"In-sample checkpoint leakage: piece_id={pid!r} (work_id={wid!r}) belongs to checkpoint training membership."
            )
        if fold_pieces is not None and pid not in fold_pieces:
            continue
        if fold_works is not None and wid not in fold_works:
            continue
        if (pid, skind) in seen_keys:
            raise ValueError(f"Duplicate OOF item for (piece_id, source_kind)={(pid, skind)!r}.")
        seen_keys.add((pid, skind))

        pg = rec_in.get("pred_grid")
        m1_p = rec_in.get("m1_preds")
        item_locks = tuple(rec_in.get("locks", ()))
        if not grid_finalized:
            if pg is None:
                if m1_p is None:
                    raise ValueError(f"Item {pid!r} must include either 'pred_grid' or 'm1_preds'.")
                pg, item_aux = infer_production_beatgrid(
                    rec_in.get("notes", ()),
                    rec_in.get("pedals", ()),
                    model1=None,
                    model1_extra=m1_extra,
                    model2=m2_model,
                    beat_metre_model=bm_model,
                    topk_rerank=int(topk_rerank),
                    rerank_cfg=eff_rerank_cfg,
                    offset_semantics=float(rec_in.get("source_offset_semantics", 0.0)),
                    reconciler_cfg=rec_cfg,
                    locks=item_locks,
                    use_rust=bool(use_rust),
                    precomputed_emissions=m1_p,
                    trim_silence=False,
                    return_aux=True,
                )
                item_grid_inferred = True
                item_rerank_executed = bool(item_aux["rerank_executed"])
                item_eff_k = int(item_aux["effective_topk_rerank"])
                item_rerank_method = str(item_aux["rerank_method"])
            elif bm_model is not None and len(pg.beats_sec) >= 2:
                pg_debug = dict(getattr(pg, "debug", {}) or {})
                pg_locks = tuple(getattr(pg, "locks", ()) or ())
                all_item_locks = item_locks + pg_locks
                has_metre_or_phase_lock = any(
                    getattr(lk, "kind", None) in ("downbeat", "beat", "grouping", "written_ts")
                    for lk in all_item_locks
                )
                hyp = str(pg_debug.get("hypothesis_kind", pg_debug.get("hypothesis", "primary")))
                already_refined = (
                    bool(rec_in.get("grid_is_production_finalized", False))
                    or bool(pg_debug.get("beat_metre_refined"))
                    or ("bm_dp_score" in pg_debug and "bm_num_segments" in pg_debug)
                )
                if (
                    not has_metre_or_phase_lock
                    and not already_refined
                    and not hyp.startswith("written_ts_")
                    and not hyp.startswith("grouping_")
                ):
                    bm_p = predict_beat_metre(
                        bm_model,
                        rec_in.get("notes", ()),
                        rec_in.get("pedals", ()),
                        pg.beats_sec,
                        m1_preds=m1_p,
                    )
                    pg = refine_grid_with_beat_metre(pg, bm_p, m1_preds=m1_p, notes=rec_in.get("notes"))

        db_t, grp_t, wts_t, m_t, oct_t, o_t, details = _align_predicted_grid_targets(
            pg.beats_sec,
            rec_in["beats_sec"],
            rec_in["downbeats_sec"],
            rec_in["time_signatures"],
            ref_beat_types=rec_in.get("beat_types"),
            return_details=True,
        )
        rec = dict(rec_in)
        rec.update(
            {
                "piece_id": pid,
                "work_id": wid,
                "split": row_split,
                "source_kind": skind,
                "fold_id": str(fold_id),
                "pred_grid": pg,
                "grid_inference_executed": bool(item_grid_inferred),
                "rerank_executed": bool(item_rerank_executed),
                "effective_topk_rerank": int(item_eff_k),
                "rerank_method": item_rerank_method,
                "aligned_targets": {
                    "downbeat": db_t,
                    "grouping": grp_t,
                    "written_ts": wts_t,
                    "metre_mask": m_t,
                    "octave": oct_t,
                    "octave_mask": o_t,
                    **details,
                },
                "alignment_version": ALIGNMENT_VERSION,
                "offset_semantics": str(offset_semantics),
            }
        )
        records.append(rec)
        if max_items is not None and len(records) >= int(max_items):
            break

    has_train_records = any(r["split"] == "train" for r in records)
    if has_train_records and eff_artifact_kind == "true_oof":
        if not has_any_ckpt_evidence:
            raise ValueError(
                "Building 'true_oof' cache with 'train' split records requires verifiable OOF/exclusion "
                "metadata from at least one contributing checkpoint (none were supplied with evidence)."
            )
        for lbl, sup, ev in ckpt_specs:
            if sup and not ev:
                raise ValueError(
                    f"Building 'true_oof' cache with 'train' split records requires training-exclusion or OOF membership "
                    f"metadata on contributing checkpoint '{lbl}'."
                )
        if fold_pieces is None and fold_works is None and not ckpt_train_pieces and not ckpt_train_works:
            raise ValueError(
                "Building an OOF cache with 'train' split records requires explicit fold membership or checkpoint exclusion metadata."
            )
    any_grid_inferred = any(bool(r["grid_inference_executed"]) for r in records)
    all_grids_inferred = bool(records) and all(bool(r["grid_inference_executed"]) for r in records)
    any_reranked = any(bool(r["rerank_executed"]) for r in records)
    all_reranked = bool(records) and all(bool(r["rerank_executed"]) for r in records)
    eff_k_values = sorted({int(r["effective_topk_rerank"]) for r in records}) if records else [1]
    rerank_methods = sorted({str(r["rerank_method"]) for r in records}) if records else ["none"]
    eff_topk_rerank = eff_k_values[0] if len(eff_k_values) == 1 else min(eff_k_values)
    ckpt_hash_overrides = [
        lbl
        for lbl, fsha, rhash in (
            ("model1_ckpt", m1_file_sha, resolved_m1_hash),
            ("bm_ckpt", bm_file_sha, resolved_bm_hash),
            ("model2_ckpt", m2_file_sha, resolved_m2_hash),
        )
        if fsha is not None and rhash != fsha
    ]
    oof_verified = bool(
        (not has_train_records)
        or (
            eff_artifact_kind == "true_oof"
            and all_ckpts_have_evidence
            and (fold_pieces is not None or fold_works is not None or ckpt_train_pieces or ckpt_train_works)
        )
    )
    payload = {
        "provenance": {
            "split_manifest_sha256": manifest_sha256,
            "fold_id": str(fold_id),
            "m1_ckpt_hash": resolved_m1_hash,
            "bm_ckpt_hash": resolved_bm_hash,
            "m2_ckpt_hash": resolved_m2_hash,
            "m1_ckpt_file_sha256": m1_file_sha,
            "bm_ckpt_file_sha256": bm_file_sha,
            "m2_ckpt_file_sha256": m2_file_sha,
            "ckpt_hash_overrides": ckpt_hash_overrides,
            "ckpt_hash_overridden": bool(ckpt_hash_overrides),
            "reconciler_config_hash": rec_hash,
            "rerank_config_hash": rerank_hash,
            "topk_rerank": int(topk_rerank),
            "effective_topk_rerank": int(eff_topk_rerank),
            "effective_topk_rerank_values": eff_k_values,
            "grid_inference_executed": bool(any_grid_inferred),
            "all_grids_inferred": bool(all_grids_inferred),
            "rerank_executed": bool(any_reranked),
            "all_reranked": bool(all_reranked),
            "rerank_methods": rerank_methods,
            "use_rust": bool(use_rust),
            "checkpoint_oof_evidence": checkpoint_oof_evidence,
            "alignment_version": ALIGNMENT_VERSION,
            "offset_semantics": str(offset_semantics),
            "artifact_kind": eff_artifact_kind,
            "split_policy_sha256": resolved_split_policy_sha256,
            "allowed_splits": list(allowed_splits),
            "num_items": len(records),
            "piece_ids": [r["piece_id"] for r in records],
            "work_ids": sorted({r["work_id"] for r in records if r["work_id"]}),
            "source_kinds": sorted({r["source_kind"] for r in records}),
            "fold_piece_ids": sorted(fold_pieces) if fold_pieces is not None else sorted({r["piece_id"] for r in records}),
            "fold_work_ids": sorted(fold_works) if fold_works is not None else sorted({r["work_id"] for r in records if r["work_id"]}),
            "oof_membership_verified": oof_verified,
        },
        "items": records,
    }
    validate_oof_production_grid_cache(
        payload,
        manifest_path=manifest_path,
        expected_m1_ckpt_hash=resolved_m1_hash,
        expected_bm_ckpt_hash=resolved_bm_hash,
        expected_m2_ckpt_hash=resolved_m2_hash,
        expected_reconciler_config_hash=rec_hash,
        expected_rerank_config_hash=rerank_hash,
        expected_topk_rerank=int(eff_topk_rerank) if len(eff_k_values) == 1 else None,
        expected_use_rust=bool(use_rust),
        expected_fold_id=str(fold_id),
        expected_offset_semantics=str(offset_semantics),
        expected_artifact_kind=eff_artifact_kind,
        expected_split_policy_sha256=resolved_split_policy_sha256,
        allowed_splits=allowed_splits,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f".{output_path.name}.tmp")
    with tmp_out.open("wb") as f:
        pickle.dump(payload, f)
    tmp_out.replace(output_path)
    return output_path


def _apply_oof_cache_to_items(
    oof_grid_cache: Path,
    manifest_path: Path,
    train_items: Sequence[dict],
    dev_items: Sequence[dict],
    *,
    allowed_artifact_kinds: Optional[Sequence[str]] = None,
) -> dict:
    """Validate OOF grid cache, scrub non-OOF train predictions, and apply cached grids/emissions to train & dev."""
    eff_allowed = (
        tuple(allowed_artifact_kinds)
        if allowed_artifact_kinds is not None
        else ("true_oof", "production_dev_prediction")
    )
    oof_payload = load_oof_production_grid_cache(
        oof_grid_cache,
        manifest_path=manifest_path,
        allowed_artifact_kinds=eff_allowed,
        allowed_splits=("train", "internal_dev"),
    )
    oof_prov = oof_payload["provenance"]
    oof_by_key = {
        (str(r["piece_id"]), str(r.get("source_kind", "asap_clean"))): r
        for r in oof_payload.get("items", [])
    }
    matched_train = 0
    for it in train_items:
        # Strictly strip any precomputed non-OOF checkpoint predictions so partial OOF caches never leak in-sample grids
        it.pop("m1_preds", None)
        it.pop("pred_grid", None)
        o_rec = oof_by_key.get((str(it["piece_id"]), str(it["source_kind"])))
        if o_rec is not None and str(o_rec.get("split", "")) == "train":
            it["m1_preds"] = o_rec.get("m1_preds")
            it["pred_grid"] = o_rec.get("pred_grid")
            matched_train += 1

    matched_dev = 0
    for it in dev_items:
        o_rec = oof_by_key.get((str(it["piece_id"]), str(it["source_kind"])))
        if o_rec is not None and str(o_rec.get("split", "")) == "internal_dev":
            if o_rec.get("m1_preds") is not None:
                it["m1_preds"] = o_rec["m1_preds"]
            if o_rec.get("pred_grid") is not None:
                it["pred_grid"] = o_rec["pred_grid"]
            matched_dev += 1

    return {
        "provenance": oof_prov,
        "matched_train": matched_train,
        "matched_dev": matched_dev,
    }


def _work_macro_mean(by_work: Dict[str, List[float]]) -> float:
    if not by_work:
        return 0.0
    return float(np.mean([float(np.mean(vs)) for vs in by_work.values() if vs]))


from .diagnostics import (
    compute_written_to_counts,
    evaluate_campaign_grid_item,
    extract_campaign_ref_transitions,
    summarize_campaign_rows,
)


def _compute_written_to_counts(
    time_signatures: Sequence[Tuple[float, Any, Any]],
    ref_grid: BeatGridV2,
    est_db: Sequence[float],
    med_ibi_ref: float,
) -> Tuple[int, int, int]:
    """Return `(hits, n_ref, n_pred)` matching `(time_sec, destination written_ts_id)` transitions."""
    return compute_written_to_counts(time_signatures, ref_grid, est_db, med_ibi_ref)


def _compat_top1_top3_and_nll(
    bm_p: Mapping[str, np.ndarray],
    pg_db_t: np.ndarray,
    pg_wts_t: np.ndarray,
    pg_m_mask: np.ndarray,
    pg_oct_t: np.ndarray,
    pg_oct_m: np.ndarray,
) -> Dict[str, Any]:
    """Compute raw aligned-beat DB F1, Oct acc, WTS acc/top3/NLL, and incompatible mass."""
    m = pg_m_mask > 0.5
    n_m = int(np.sum(m))
    db_p = bm_p["downbeat_probs"] >= 0.5
    tp = float(np.sum((db_p > 0.5) & (pg_db_t > 0.5) & m))
    fp = float(np.sum((db_p > 0.5) & (pg_db_t < 0.5) & m))
    fn = float(np.sum((db_p < 0.5) & (pg_db_t > 0.5) & m))
    db_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn) if n_m > 0 else 0.0

    om = pg_oct_m > 0.5
    oct_acc = float(np.mean(np.argmax(bm_p["octave_logits"], axis=-1)[om] == pg_oct_t[om])) if np.any(om) else 0.0

    wts_lg = np.asarray(bm_p["written_ts_logits"], dtype=np.float64)
    wts_p = np.asarray(bm_p["written_ts_probs"], dtype=np.float64)
    grp_p = np.asarray(bm_p["grouping_probs"], dtype=np.float64)
    if n_m > 0:
        w_m = pg_wts_t[m]
        lg_m = wts_lg[m]
        wts_pred = np.argmax(lg_m, axis=-1)
        wts_acc = float(np.mean(wts_pred == w_m))
        top3 = np.argpartition(lg_m, -3, axis=-1)[:, -3:]
        wts_top3 = float(np.mean(np.any(top3 == w_m[:, None], axis=-1)))
        lse = np.max(lg_m, axis=-1, keepdims=True) + np.log(np.sum(np.exp(lg_m - np.max(lg_m, axis=-1, keepdims=True)), axis=-1, keepdims=True))
        nll = -(lg_m[np.arange(n_m), w_m] - lse[:, 0])
        wts_nll = float(np.mean(nll))
        compat_p = np.einsum("ng,gw,nw->n", grp_p[m], _COMPAT_GRP_WTS_MASK, wts_p[m])
        incompat_mass = float(np.mean(1.0 - compat_p))
    else:
        wts_acc, wts_top3, wts_nll, incompat_mass = 0.0, 0.0, 0.0, 0.0
    return {
        "n_aligned": n_m,
        "raw_db_f1": db_f1,
        "raw_oct_acc": oct_acc,
        "raw_wts_acc": wts_acc,
        "raw_wts_top3": wts_top3,
        "raw_wts_nll": wts_nll,
        "incompat_mass": incompat_mass,
    }


def train_beat_metre(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    pdmx_clean_dir: Optional[Path] = None,
    model1_ckpt: Optional[Path] = None,
    m1_precompute_cache: Optional[Path] = None,
    v040_cache_dir: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
    v050_cache_dir: Optional[Path] = None,
    v050_checkpoint_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    external_license: str = "all",
    external_max_perfs_per_work: int = 6,
    output_dir: Path = Path("scorer/results/m2/beat_metre_run"),
    num_steps: int = 4000,
    batch_size: int = 32,
    grad_accum: int = 1,
    num_workers: int = 8,
    use_bf16: Optional[bool] = None,
    lr: float = 1.5e-3,
    eval_every: int = 300,
    pdmx_mix: float = 0.35,
    max_pdmx_scores: int = 12000,
    pdmx_window_sec: float = 240.0,
    feature_dim: Optional[int] = None,
    global_feature_dim: Optional[int] = None,
    local_residual_dim: Optional[int] = None,
    train_stage: str = "scratch",
    model_arch: Optional[str] = None,
    init_from_ckpt: Optional[Path] = None,
    real_grid_mix: Optional[float] = None,
    multi_ts_sample_prob: Optional[float] = None,
    boundary_crop_prob: Optional[float] = None,
    rubato_aug_prob: float = 0.0,
    jitter_consistency_weight: Optional[float] = None,
    jitter_onset_ms: float = 11.0,
    filter_pdmx_multi_ts: bool = False,
    min_segment_bars: int = 2,
    oof_grid_cache: Optional[Path] = None,
    oof_allowed_artifact_kinds: Optional[Sequence[str]] = None,
    split_policy_path: Optional[Path] = None,
    allow_no_split_policy: bool = False,
    exclude_works_manifest: Optional[Path] = None,
    w_downbeat: Optional[float] = None,
    w_grouping: Optional[float] = None,
    w_written_ts: Optional[float] = None,
    w_octave: Optional[float] = None,
    w_seg: Optional[float] = None,
    w_bnd: Optional[float] = None,
    w_neg_bnd: Optional[float] = None,
    bnd_margin: float = 0.5,
    w_kl_anchor: Optional[float] = None,
    seed: int = 42,
) -> Path:
    """Fast GPU training for `BeatMetreTransformerNNX` on real Model 1 grids + `(n)ASAP` + PDMX.

    When `model1_ckpt` is provided:
      - Precomputes real Model 1 emissions + Rust predicted grids in a spawn subprocess BEFORE
        forking CPU prefetch workers (avoiding CUDA-after-fork hazards).
      - Trains on ~35% real Model 1 predicted grids + real M1 emissions, ~30% (n)ASAP oracle +
        octave-augmented beats with real M1 emissions (30% M1-channel dropout), and ~35% PDMX
        synthetic scores (`target_window_sec=240s`).
      - Selects the best EMA checkpoint using BOTH `internal_dev` oracle grids AND `internal_dev`
        real Model 1 predicted grids + real M1 emissions (post-`refine_grid_with_beat_metre`
        work-macro DB F1, pulse_grouping_acc, written_ts_acc, and octave_acc!).
    """
    from collections import deque
    import multiprocessing as mp
    import queue
    import threading

    import mir_eval

    from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
    from ..transcribe import AudioTranscriber, load_cached_transcription
    from .diagnostics import compute_metre_diagnostics
    from .synth import extract_rubato_bank
    from .train_model1 import load_pdmx_multi_ts_scores, load_pdmx_scores

    stage = str(train_stage).strip().lower()
    if stage not in ("scratch", "v7a", "v7b"):
        raise ValueError(f"Unsupported train_stage={train_stage!r}")
    is_v7_stage = stage in ("v7a", "v7b")

    # Resolve init checkpoint architecture and effective feature_dim BEFORE preparing examples/caches!
    init_payload_peek: Optional[Mapping[str, Any]] = None
    if init_from_ckpt is not None:
        init_payload_peek = pickle.loads(Path(init_from_ckpt).read_bytes())
    is_v8_arch = (
        str(model_arch or "").strip() == "BeatMetreTransformerV8NNX"
        or (
            init_payload_peek is not None
            and (
                init_payload_peek.get("arch") == "BeatMetreTransformerV8NNX"
                or "conv_layers" in (init_payload_peek.get("config") or {})
                or "conv_blocks" in (init_payload_peek.get("params") or {})
            )
        )
    )
    if is_v8_arch and stage != "scratch":
        raise ValueError("BeatMetreTransformerV8NNX training supports train_stage='scratch' only")

    init_ckpt_cfg = dict((init_payload_peek or {}).get("config") or {})
    if feature_dim is not None:
        eff_feature_dim = int(feature_dim)
        if is_v8_arch and init_payload_peek is not None and "feature_dim" in init_ckpt_cfg:
            ckpt_fd = int(init_ckpt_cfg["feature_dim"])
            if eff_feature_dim != ckpt_fd:
                raise ValueError(
                    f"--init-from-ckpt V8 feature_dim {ckpt_fd} != requested feature_dim {eff_feature_dim}"
                )
    elif init_payload_peek is not None and "feature_dim" in init_ckpt_cfg:
        eff_feature_dim = int(init_ckpt_cfg["feature_dim"])
    elif is_v7_stage:
        eff_feature_dim = BM_FEATURE_DIM_V7
    elif is_v8_arch:
        eff_feature_dim = BM_FEATURE_DIM_RICH_138
    else:
        eff_feature_dim = BM_FEATURE_DIM

    eff_local_res_dim = (
        (64 if (is_v7_stage and eff_feature_dim >= BM_FEATURE_DIM_V7) else 0)
        if local_residual_dim is None
        else int(local_residual_dim)
    )
    if stage == "v7a" and (eff_feature_dim < BM_FEATURE_DIM_V7 or eff_local_res_dim <= 0):
        raise ValueError(
            f"train_stage='v7a' requires feature_dim >= {BM_FEATURE_DIM_V7} and local_residual_dim > 0 "
            f"(got feature_dim={eff_feature_dim}, local_residual_dim={eff_local_res_dim})"
        )
    if split_policy_path is None and not allow_no_split_policy:
        raise ValueError(
            "train_beat_metre requires split_policy_path (--split-policy) for fail-closed leakage protection. "
            "Pass allow_no_split_policy=True (--allow-no-split-policy) to explicitly opt out."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load CPU datasets (clean MIDI + optional v0.4.0 cached transcriptions) BEFORE any JAX GPU call!
    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            asap_train_mode=True,
        )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows_by_id = {r["piece_id"]: r for r in manifest["rows"] if r["split"] in ("train", "internal_dev")}
    anns = load_annotations_json(asap_dir)
    entries = [e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns) if e.piece_id in rows_by_id]

    eff_ckpt_dir = checkpoint_dir
    if eff_ckpt_dir is None and v040_cache_dir is not None and Path("./audio_to_midi_checkpoints").is_dir():
        eff_ckpt_dir = Path("./audio_to_midi_checkpoints")
    v040_probe = (
        AudioTranscriber(eff_ckpt_dir, cache_dir=v040_cache_dir, pedal_extend_threshold=None, decoder="rust")
        if (v040_cache_dir is not None and Path(v040_cache_dir).is_dir() and eff_ckpt_dir is not None)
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
        if (v050_cache_dir is not None and Path(v050_cache_dir).is_dir() and v050_checkpoint_dir is not None)
        else None
    )

    train_items: List[dict] = []
    dev_clean_items: List[dict] = []
    dev_v050_items: List[dict] = []
    dev_v040_items: List[dict] = []
    rubato_beats: List[List[float]] = []

    for e in entries:
        row = rows_by_id[e.piece_id]
        if row["split"] == "train" and exclusion_filter is not None and exclusion_filter.is_excluded(
            row["canonical_work_id"], asap_train_mode=True
        ):
            continue
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=False)
        if len(piece.beats_sec) < 8:
            continue
        clean_it = {
            "piece_id": piece.piece_id,
            "work_id": row["canonical_work_id"],
            "source_kind": "asap_clean",
            "offset_semantics": 0.0,
            "notes": piece.notes,
            "pedals": piece.pedals,
            "beats_sec": piece.beats_sec,
            "downbeats_sec": piece.downbeats_sec,
            "beat_types": piece.beat_types,
            "time_signatures": piece.time_signatures,
        }
        if row["split"] == "train":
            train_items.append(clean_it)
            rubato_beats.append(piece.beats_sec)
        else:
            dev_clean_items.append(clean_it)

        cpath5 = _resolve_cached_transcription_path(
            v050_cache_dir,
            e.piece_id,
            v050_probe,
            expected_finger_release=True,
            expected_offset_semantics=0.0,
        )
        if cpath5 is not None and cpath5.is_file():
            tx5_notes, tx5_peds, _ = _load_cached_tx_any(cpath5)
            v050_it = {
                "piece_id": piece.piece_id,
                "work_id": row["canonical_work_id"],
                "source_kind": "asap_v050_fr",
                "offset_semantics": 0.0,
                "notes": tx5_notes,
                "pedals": tx5_peds,
                "beats_sec": piece.beats_sec,
                "downbeats_sec": piece.downbeats_sec,
                "beat_types": piece.beat_types,
                "time_signatures": piece.time_signatures,
            }
            if row["split"] == "train":
                train_items.append(v050_it)
            else:
                dev_v050_items.append(v050_it)

        cpath = _resolve_cached_transcription_path(
            v040_cache_dir,
            e.piece_id,
            v040_probe,
            expected_finger_release=False,
            expected_offset_semantics=1.0,
        )
        if cpath is not None and cpath.is_file():
            tx_notes, tx_peds, _ = _load_cached_tx_any(cpath)
            v040_it = {
                "piece_id": piece.piece_id,
                "work_id": row["canonical_work_id"],
                "source_kind": "asap_v040",
                "offset_semantics": 1.0,
                "notes": tx_notes,
                "pedals": tx_peds,
                "beats_sec": piece.beats_sec,
                "downbeats_sec": piece.downbeats_sec,
                "beat_types": piece.beat_types,
                "time_signatures": piece.time_signatures,
            }
            if row["split"] == "train":
                train_items.append(v040_it)
            else:
                dev_v040_items.append(v040_it)

    ext_loaded = 0
    if external_dir is not None and Path(external_dir).is_dir():
        from .external_corpus import load_external_asap_pieces
        from .splits import canonical_work_id as _canon_wid

        ext_pieces = load_external_asap_pieces(
            Path(external_dir),
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=external_max_perfs_per_work,
            load_score_alignment=False,
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
        )
        for ep in ext_pieces:
            if len(ep.beats_sec) < 8:
                continue
            train_items.append(
                {
                    "piece_id": ep.piece_id,
                    "work_id": _canon_wid(ep.composer, ep.title),
                    "source_kind": f"ext_{ep.corpus_source}",
                    "offset_semantics": 0.0,
                    "notes": ep.notes,
                    "pedals": ep.pedals,
                    "beats_sec": ep.beats_sec,
                    "downbeats_sec": ep.downbeats_sec,
                    "beat_types": ep.beat_types,
                    "time_signatures": ep.time_signatures,
                    "license_tag": ep.license_tag,
                }
            )
            ext_loaded += 1
        print(
            f"Loaded {ext_loaded} verified external pieces for BeatMetre (license={external_license}).",
            flush=True,
        )

    dev_primary_items = dev_v050_items if dev_v050_items else (dev_v040_items if dev_v040_items else dev_clean_items)
    dev_primary_tag = "v050" if dev_v050_items else ("v040" if dev_v040_items else "clean")
    dev_audio_items = dev_v050_items if dev_v050_items else dev_v040_items
    dev_all_items = list(dev_v050_items) + list(dev_v040_items) + list(dev_clean_items)

    # 2. If Model 1 checkpoint or precompute seed cache is provided, load/precompute real M1 emissions + Rust grids!
    # When oof_grid_cache is active, restrict checkpoint precompute to dev items so train never sees in-sample M1 grids.
    all_for_m1 = dev_all_items if oof_grid_cache is not None else (list(train_items) + dev_all_items)
    if model1_ckpt is not None:
        if not Path(model1_ckpt).is_file():
            raise FileNotFoundError(f"Model 1 checkpoint not found: {model1_ckpt}")
        m1_cache_path = output_dir / "m1_precompute_cache.pkl"
        if m1_precompute_cache is not None and Path(m1_precompute_cache).resolve() == m1_cache_path.resolve():
            m1_cache_path = output_dir / "m1_precompute_cache_run.pkl"
        if all_for_m1:
            m1_map = _precompute_or_load_m1_cache(
                Path(model1_ckpt),
                all_for_m1,
                m1_cache_path,
                seed_cache_path=m1_precompute_cache,
            )
            for it in all_for_m1:
                rec = m1_map.get((str(it["piece_id"]), str(it["source_kind"])))
                if rec is not None:
                    it["m1_preds"] = rec["m1_preds"]
                    it["pred_grid"] = rec["pred_grid"]
    elif m1_precompute_cache is not None and all_for_m1:
        m1_map = _load_m1_seed_cache_readonly(Path(m1_precompute_cache), all_for_m1)
        if m1_map:
            print(
                f"Loaded {len(m1_map)} Model 1 precomputations read-only from {m1_precompute_cache}",
                flush=True,
            )
        for it in all_for_m1:
            rec = m1_map.get((str(it["piece_id"]), str(it["source_kind"])))
            if rec is not None:
                it["m1_preds"] = rec["m1_preds"]
                it["pred_grid"] = rec["pred_grid"]

    if oof_grid_cache is not None:
        oof_res = _apply_oof_cache_to_items(
            oof_grid_cache,
            manifest_path,
            train_items,
            list(dev_clean_items) + list(dev_v050_items) + list(dev_v040_items),
            allowed_artifact_kinds=oof_allowed_artifact_kinds,
        )
        oof_prov = oof_res["provenance"]
        print(
            f"Validated OOF grid cache ({oof_grid_cache}): fold={oof_prov['fold_id']}, "
            f"align={oof_prov['alignment_version']}, matched_train={oof_res['matched_train']}, "
            f"matched_dev={oof_res['matched_dev']} / {oof_prov['num_items']}",
            flush=True,
        )

    oracle_by_work: Dict[str, List[dict]] = {}
    real_grid_by_work: Dict[str, List[dict]] = {}
    for it in train_items:
        oracle_by_work.setdefault(it["work_id"], []).append(it)
        if it.get("pred_grid") is not None and len(it["pred_grid"].beats_sec) >= 4:
            real_grid_by_work.setdefault(it["work_id"], []).append(it)

    eff_use_bf16 = (stage == "scratch" and eff_feature_dim < BM_FEATURE_DIM_V7) if use_bf16 is None else bool(use_bf16)
    eff_global_dim = (
        (BM_FEATURE_DIM_V4 if (is_v7_stage and eff_feature_dim >= BM_FEATURE_DIM_V7) else 0)
        if global_feature_dim is None
        else int(global_feature_dim)
    )
    eff_boundary_crop_prob = (0.65 if is_v7_stage else 0.0) if boundary_crop_prob is None else float(boundary_crop_prob)
    eff_jitter_weight = (0.03 if is_v7_stage else 0.0) if jitter_consistency_weight is None else float(jitter_consistency_weight)
    eff_multi_ts_prob = (0.35 if is_v7_stage else 0.0) if multi_ts_sample_prob is None else float(multi_ts_sample_prob)
    eff_reg_m1 = bool(eff_feature_dim >= BM_FEATURE_DIM_V7)

    eff_w_db = (0.0 if stage == "v7a" else 1.00) if w_downbeat is None else float(w_downbeat)
    eff_w_grp = 0.70 if w_grouping is None else float(w_grouping)
    eff_w_wts = (0.60 if is_v7_stage else 0.50) if w_written_ts is None else float(w_written_ts)
    eff_w_oct = (0.0 if stage == "v7a" else 0.65) if w_octave is None else float(w_octave)
    eff_w_seg = (0.35 if is_v7_stage else 0.0) if w_seg is None else float(w_seg)
    eff_w_bnd = (0.25 if is_v7_stage else 0.0) if w_bnd is None else float(w_bnd)
    eff_w_neg_bnd = (0.15 if is_v7_stage else 0.0) if w_neg_bnd is None else float(w_neg_bnd)
    eff_w_kl_anchor = (0.05 if stage == "v7b" else 0.0) if w_kl_anchor is None else float(w_kl_anchor)

    oracle_work_buckets = list(oracle_by_work.values())
    real_grid_work_buckets = list(real_grid_by_work.values())
    oracle_multi_ts_buckets = _filter_multi_ts_work_buckets(oracle_work_buckets)
    real_grid_multi_ts_buckets = _filter_multi_ts_work_buckets(real_grid_work_buckets)
    rubato_bank = extract_rubato_bank(rubato_beats)
    if pdmx_clean_dir is not None and Path(pdmx_clean_dir).is_dir():
        if filter_pdmx_multi_ts:
            from .train_model1 import extract_pdmx_ts_segments

            pdmx_scores = load_pdmx_multi_ts_scores(
                pdmx_clean_dir,
                manifest_path=manifest_path,
                max_scores=max_pdmx_scores,
                min_segment_bars=int(min_segment_bars),
                dedup=True,
                multi_ts_only=False,
                split_policy_path=split_policy_path,
                exclude_works_manifest=exclude_works_manifest,
            )
            is_mts_flags = [len(extract_pdmx_ts_segments(b)) >= 2 for b, _, _ in pdmx_scores]
            multi_cnt = sum(is_mts_flags)
            target_multi = min(len(pdmx_scores) // 4 + 50, max_pdmx_scores // 4) if max_pdmx_scores > 0 else 0
            if multi_cnt < target_multi and max_pdmx_scores > 0:
                extra_mts = load_pdmx_multi_ts_scores(
                    pdmx_clean_dir,
                    manifest_path=manifest_path,
                    max_scores=target_multi,
                    min_segment_bars=int(min_segment_bars),
                    dedup=True,
                    multi_ts_only=True,
                    split_policy_path=split_policy_path,
                    exclude_works_manifest=exclude_works_manifest,
                )
                seen_sigs = {(len(b), len(sn), b[0].ts_num if b else 0, b[-1].ts_den if b else 0) for b, sn, _ in pdmx_scores}
                single_indices = [i for i, flag in enumerate(is_mts_flags) if not flag]
                for ent in extra_mts:
                    if multi_cnt >= target_multi:
                        break
                    sig = (len(ent[0]), len(ent[1]), ent[0][0].ts_num if ent[0] else 0, ent[0][-1].ts_den if ent[0] else 0)
                    if sig in seen_sigs:
                        continue
                    if len(pdmx_scores) < max_pdmx_scores:
                        pdmx_scores.append(ent)
                    elif single_indices:
                        pdmx_scores[single_indices.pop()] = ent
                    else:
                        break
                    seen_sigs.add(sig)
                    multi_cnt += 1
        else:
            pdmx_scores = load_pdmx_scores(
                pdmx_clean_dir,
                manifest_path=manifest_path,
                max_scores=max_pdmx_scores,
                split_policy_path=split_policy_path,
                exclude_works_manifest=exclude_works_manifest,
            )
    else:
        pdmx_scores = []
    pdmx_rare_indices = [i for i, (_, _, is_rare) in enumerate(pdmx_scores) if is_rare]
    pdmx_common_indices = [i for i, (_, _, is_rare) in enumerate(pdmx_scores) if not is_rare]

    if real_grid_work_buckets:
        w_pdmx = float(max(0.0, min(0.90, pdmx_mix))) if pdmx_scores else 0.0
        rem = max(0.0, 1.0 - w_pdmx)
        if real_grid_mix is not None:
            w_real = min(rem, max(0.0, float(real_grid_mix)))
            w_ora = max(0.0, rem - w_real)
        elif is_v7_stage:
            w_real = rem * (0.40 / 0.70)
            w_ora = rem * (0.30 / 0.70)
        else:
            w_real = rem * (0.35 / 0.65)
            w_ora = rem * (0.30 / 0.65)
        mix_weights = (w_real, w_ora, w_pdmx)
    else:
        w_pdmx = float(max(0.0, min(0.95, pdmx_mix))) if pdmx_scores else 0.0
        mix_weights = (0.0, 1.0 - w_pdmx, w_pdmx)

    print(
        f"BeatMetre train pool: {len(oracle_work_buckets)} ASAP works ({len(oracle_multi_ts_buckets)} multi-TS, {len(train_items)} views), "
        f"{len(real_grid_work_buckets)} real-M1 works ({len(real_grid_multi_ts_buckets)} multi-TS), "
        f"dev(audio={len(dev_audio_items)}, clean={len(dev_clean_items)}, primary={dev_primary_tag}), "
        f"{len(pdmx_scores)} PDMX scores ({len(pdmx_rare_indices)} rare) | "
        f"stage={stage} feature_dim={eff_feature_dim} global_dim={eff_global_dim} local_res={eff_local_res_dim} "
        f"| mix(real/ora/pdmx)=({mix_weights[0]:.2f}/{mix_weights[1]:.2f}/{mix_weights[2]:.2f})",
        flush=True,
    )

    # 3. Precompute static dev feature caches on CPU (Audio + Clean cohorts + precomputed local_onset_stats!)
    dev_ora_cache: List[dict] = []
    rust_base_db: Dict[str, List[float]] = {}
    rust_base_grp: Dict[str, List[float]] = {}
    rust_base_wts: Dict[str, List[float]] = {}
    rust_base_segs: List[int] = []

    for it in dev_primary_items:
        m1_p = it.get("m1_preds")
        b_ref = np.asarray(it["beats_sec"], dtype=np.float64)
        db_t, grp_t, wts_t = _align_beat_targets(b_ref, it["downbeats_sec"], it["time_signatures"])
        f_1x = _extract_bm_features_dispatch(
            it["notes"], it["pedals"], b_ref, m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(b_ref)
        )
        f_half = (
            _extract_bm_features_dispatch(
                it["notes"], it["pedals"], b_ref[::2], m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(b_ref[::2])
            )
            if len(b_ref) >= 12
            else None
        )
        if len(b_ref) >= 6:
            mids = 0.5 * (b_ref[:-1] + b_ref[1:])
            b_dbl = np.empty((2 * len(b_ref) - 1,), dtype=np.float64)
            b_dbl[0::2] = b_ref
            b_dbl[1::2] = mids
            f_dbl = _extract_bm_features_dispatch(
                it["notes"], it["pedals"], b_dbl, m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(b_dbl)
            )
        else:
            f_dbl = None

        dev_ora_cache.append(
            {
                "work_id": it["work_id"],
                "feats_1x": f_1x,
                "feats_half": f_half,
                "feats_dbl": f_dbl,
                "db_t": db_t,
                "grp_t": grp_t,
                "wts_t": wts_t,
            }
        )

    def _build_e2e_cache_list(src_items: Sequence[dict], record_rust_base: bool) -> List[dict]:
        out_cache: List[dict] = []
        for it in src_items:
            pg: Optional[BeatGridV2] = it.get("pred_grid")
            if pg is None or len(pg.beats_sec) < 4:
                continue
            m1_p = it.get("m1_preds")
            est_b = np.asarray(pg.beats_sec, dtype=np.float64)
            f_pg = _extract_bm_features_dispatch(
                it["notes"], it["pedals"], est_b, m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(est_b)
            )
            f_pg_half = (
                _extract_bm_features_dispatch(
                    it["notes"], it["pedals"], est_b[::2], m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(est_b[::2])
                )
                if len(est_b) >= 12
                else None
            )
            if len(est_b) >= 6:
                pg_mids = 0.5 * (est_b[:-1] + est_b[1:])
                est_dbl = np.empty((2 * len(est_b) - 1,), dtype=np.float64)
                est_dbl[0::2] = est_b
                est_dbl[1::2] = pg_mids
                f_pg_dbl = _extract_bm_features_dispatch(
                    it["notes"], it["pedals"], est_dbl, m1_preds=m1_p, feature_dim=eff_feature_dim, total_piece_beats=len(est_dbl)
                )
                _, _, _, _, pg_dbl_oct_t, pg_dbl_oct_m = _align_predicted_grid_targets(
                    est_dbl,
                    it["beats_sec"],
                    it["downbeats_sec"],
                    it["time_signatures"],
                    ref_beat_types=it.get("beat_types"),
                    tol_sec=0.070,
                )
            else:
                f_pg_dbl = None
                pg_dbl_oct_t = None
                pg_dbl_oct_m = None
            if f_pg_half is not None:
                _, _, _, _, pg_half_oct_t, pg_half_oct_m = _align_predicted_grid_targets(
                    est_b[::2],
                    it["beats_sec"],
                    it["downbeats_sec"],
                    it["time_signatures"],
                    ref_beat_types=it.get("beat_types"),
                    tol_sec=0.070,
                )
            else:
                pg_half_oct_t = None
                pg_half_oct_m = None

            pg_db_t, pg_grp_t, pg_wts_t, pg_m_mask, pg_oct_t, pg_oct_m = _align_predicted_grid_targets(
                est_b,
                it["beats_sec"],
                it["downbeats_sec"],
                it["time_signatures"],
                ref_beat_types=it.get("beat_types"),
                tol_sec=0.070,
            )
            loc_stats = _extract_local_beat_onset_stats(est_b, it["notes"])
            ref_trs = extract_campaign_ref_transitions(it["time_signatures"], it["beats_sec"])
            ref_db_arr = np.asarray(it["downbeats_sec"], dtype=np.float64)
            wid = it["work_id"]
            if record_rust_base:
                est_db_arr = np.asarray(pg.downbeats_sec, dtype=np.float64)
                r_dbf1 = (
                    float(mir_eval.beat.f_measure(ref_db_arr, est_db_arr))
                    if (len(est_db_arr) >= 1 and len(ref_db_arr) >= 1)
                    else 0.0
                )
                r_md = compute_metre_diagnostics(it["beats_sec"], it["time_signatures"], pg)
                rust_base_db.setdefault(wid, []).append(r_dbf1)
                rust_base_grp.setdefault(wid, []).append(r_md.pulse_grouping_acc)
                rust_base_wts.setdefault(wid, []).append(r_md.written_ts_acc)
                rust_base_segs.append(len(pg.metre_segments))

            out_cache.append(
                {
                    "piece_id": it["piece_id"],
                    "work_id": wid,
                    "source_kind": it["source_kind"],
                    "beats_sec": it["beats_sec"],
                    "downbeats_sec": ref_db_arr,
                    "time_signatures": it["time_signatures"],
                    "m1_preds": m1_p,
                    "pred_grid": pg,
                    "local_onset_stats": loc_stats,
                    "ref_trs": ref_trs,
                    "is_multi_ts": bool(len(ref_trs) > 0),
                    "feats_pg": f_pg,
                    "feats_pg_half": f_pg_half,
                    "feats_pg_dbl": f_pg_dbl,
                    "pg_db_t": pg_db_t,
                    "pg_grp_t": pg_grp_t,
                    "pg_wts_t": pg_wts_t,
                    "pg_m_mask": pg_m_mask,
                    "pg_oct_t": pg_oct_t,
                    "pg_oct_m": pg_oct_m,
                    "pg_half_oct_t": pg_half_oct_t,
                    "pg_half_oct_m": pg_half_oct_m,
                    "pg_dbl_oct_t": pg_dbl_oct_t,
                    "pg_dbl_oct_m": pg_dbl_oct_m,
                }
            )
        return out_cache

    dev_e2e_audio_cache = _build_e2e_cache_list(dev_audio_items, record_rust_base=True)
    dev_e2e_clean_cache = _build_e2e_cache_list(dev_clean_items, record_rust_base=(not dev_audio_items))
    dev_e2e_cache = dev_e2e_audio_cache if dev_e2e_audio_cache else dev_e2e_clean_cache

    if dev_e2e_cache:
        print(
            f"Raw Model 1 + Rust baseline on dev (audio={len(dev_e2e_audio_cache)}, clean={len(dev_e2e_clean_cache)}): "
            f"wDBF1={_work_macro_mean(rust_base_db):.3f} wGrp={_work_macro_mean(rust_base_grp):.3f} "
            f"wWts={_work_macro_mean(rust_base_wts):.3f} avgSegs={float(np.mean(rust_base_segs)):.2f}",
            flush=True,
        )

    # 4. Fork CPU prefetch worker pool BEFORE JAX touches GPU!
    _BM_FORK_CTX["oracle_work_buckets"] = oracle_work_buckets
    _BM_FORK_CTX["real_grid_work_buckets"] = real_grid_work_buckets
    _BM_FORK_CTX["oracle_multi_ts_buckets"] = oracle_multi_ts_buckets
    _BM_FORK_CTX["real_grid_multi_ts_buckets"] = real_grid_multi_ts_buckets
    _BM_FORK_CTX["pdmx_scores"] = pdmx_scores
    _BM_FORK_CTX["pdmx_rare_indices"] = pdmx_rare_indices
    _BM_FORK_CTX["pdmx_common_indices"] = pdmx_common_indices
    _BM_FORK_CTX["rubato_bank"] = rubato_bank
    _BM_FORK_CTX["boundary_crop_prob"] = float(eff_boundary_crop_prob)
    _BM_FORK_CTX["rubato_aug_prob"] = float(rubato_aug_prob)
    _BM_FORK_CTX["jitter_consistency_weight"] = float(eff_jitter_weight)
    _BM_FORK_CTX["jitter_onset_ms"] = float(jitter_onset_ms)
    _BM_FORK_CTX["multi_ts_sample_prob"] = float(eff_multi_ts_prob)
    _BM_FORK_CTX["regularize_m1"] = bool(eff_reg_m1)

    num_workers = max(0, int(num_workers))
    proc_pool = mp.get_context("fork").Pool(processes=num_workers) if num_workers > 0 else None

    # 5. Initialize JAX GPU model, optimizer, EMA & optional gradient accumulation
    if eff_use_bf16:
        jax.config.update("jax_default_matmul_precision", "bfloat16")
    else:
        jax.config.update("jax_default_matmul_precision", "highest")

    if is_v8_arch:
        if init_payload_peek is not None:
            rc_v8 = {k: v for k, v in init_ckpt_cfg.items() if k in BeatMetreV8Config.__dataclass_fields__}
            rc_v8["feature_dim"] = eff_feature_dim
            rc_v8_train = {**rc_v8, "compute_dtype": "bfloat16" if eff_use_bf16 else "float32"}
            rc_v8_eval = {**rc_v8, "compute_dtype": "float32"}
            train_cfg: Any = BeatMetreV8Config(**rc_v8_train)
            eval_cfg: Any = BeatMetreV8Config(**rc_v8_eval)
            model: nnx.Module = _instantiate_bm_member(
                rc_v8_train, init_payload_peek["params"], force_v8=True
            )
            init_extra = dict(init_payload_peek.get("extra", {}) or {})
        else:
            train_cfg = BeatMetreV8Config(
                feature_dim=eff_feature_dim,
                compute_dtype="bfloat16" if eff_use_bf16 else "float32",
            )
            eval_cfg = BeatMetreV8Config(
                feature_dim=eff_feature_dim,
                compute_dtype="float32",
            )
            model = BeatMetreTransformerV8NNX(train_cfg, rngs=nnx.Rngs(seed))
            init_extra = {}
        arch_label = "BeatMetreTransformerV8NNX"
    else:
        train_cfg = BeatMetreConfig(
            feature_dim=eff_feature_dim,
            compute_dtype="bfloat16" if eff_use_bf16 else "float32",
            global_feature_dim=int(eff_global_dim),
            local_residual_dim=int(eff_local_res_dim),
        )
        eval_cfg = BeatMetreConfig(
            feature_dim=eff_feature_dim,
            compute_dtype="float32",
            global_feature_dim=int(eff_global_dim),
            local_residual_dim=int(eff_local_res_dim),
        )
        model, init_extra = load_or_init_beat_metre_v7(init_from_ckpt, train_cfg, rngs=nnx.Rngs(seed))
        arch_label = "BeatMetreTransformerNNX"
    print(
        f"Initialized {arch_label} (stage={stage}, {'BF16' if eff_use_bf16 else 'FP32'}, "
        f"bs={batch_size}, grad_accum={grad_accum}, workers={num_workers}, init={init_from_ckpt}): "
        f"{count_parameters(model):,} params",
        flush=True,
    )

    grad_accum = max(1, int(grad_accum))
    if batch_size % grad_accum != 0:
        if proc_pool is not None:
            proc_pool.terminate()
            proc_pool.join()
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")
    micro_bs = batch_size // grad_accum

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=max(1e-6, lr * 0.05),
        peak_value=lr,
        warmup_steps=min(250, max(20, num_steps // 10)),
        decay_steps=max(100, num_steps),
        end_value=lr * 0.03,
    )
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    tx, param_labels = build_beat_metre_stage_optimizer(
        params_state,
        train_stage=stage,
        schedule=schedule,
        num_layers=train_cfg.num_layers,
        trunk_ft_scale=0.30,
        weight_decay=1e-2,
        grad_clip_norm=1.0,
    )
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)
    ema_decay = jnp.asarray(0.995, dtype=jnp.float32)

    ref_params_state = jax.tree.map(lambda x: x.astype(jnp.float32).copy(), params_state) if (stage == "v7b" and eff_w_kl_anchor > 0.0) else None
    ref_tmpl = (
        (BeatMetreTransformerV8NNX(eval_cfg, rngs=nnx.Rngs(0)) if is_v8_arch else BeatMetreTransformerNNX(eval_cfg, rngs=nnx.Rngs(0)))
        if ref_params_state is not None
        else None
    )
    ref_gd, _, ref_rest = nnx.split(ref_tmpl, nnx.Param, ...) if ref_tmpl is not None else (None, None, None)

    frozen_global = stage == "v7a"
    want_v7_losses = bool(is_v7_stage or eff_w_seg > 0.0 or eff_w_bnd > 0.0 or eff_w_neg_bnd > 0.0)

    @jax.jit(donate_argnums=(0, 1, 2))
    def train_step(p_state, o_state, e_state, batch, step_key):
        ref_out = None
        if ref_params_state is not None and ref_gd is not None and ref_rest is not None:
            ref_m = nnx.merge(ref_gd, ref_params_state, ref_rest)
            ref_out = jax.lax.stop_gradient(
                ref_m(
                    batch["x_beats"].astype(jnp.float32),
                    batch["valid_mask"].astype(jnp.float32),
                    deterministic=True,
                    global_deterministic=True,
                )
            )

        def _micro_grad(ps, mb, mkey, mb_ref):
            def loss_fn(p):
                m = nnx.merge(graphdef, p, rest_state)
                return compute_beat_metre_loss(
                    m,
                    mb,
                    deterministic=False,
                    rngs=nnx.Rngs(mkey),
                    jitter_consistency_weight=float(eff_jitter_weight),
                    w_downbeat=eff_w_db,
                    w_grouping=eff_w_grp,
                    w_written_ts=eff_w_wts,
                    w_octave=eff_w_oct,
                    w_seg=float(eff_w_seg),
                    w_bnd=float(eff_w_bnd),
                    w_neg_bnd=float(eff_w_neg_bnd),
                    bnd_margin=float(bnd_margin),
                    w_kl_anchor=float(eff_w_kl_anchor),
                    ref_out=mb_ref,
                    global_deterministic=True if frozen_global else None,
                    stop_global_grad=frozen_global,
                    return_v7_metrics=want_v7_losses,
                )

            (_loss, met), g = jax.value_and_grad(loss_fn, has_aux=True)(ps)
            return g, met

        if grad_accum == 1:
            grads, met = _micro_grad(p_state, batch, step_key, ref_out)
        else:
            mb_seq = jax.tree.map(lambda a: a.reshape((grad_accum, micro_bs) + a.shape[1:]), batch)
            ref_seq = (
                jax.tree.map(lambda a: a.reshape((grad_accum, micro_bs) + a.shape[1:]), ref_out)
                if ref_out is not None
                else None
            )
            mkeys = jax.random.split(step_key, grad_accum)
            g_zero = jax.tree.map(jnp.zeros_like, p_state)

            def _accum_body(g_acc, xs):
                mb, mk, mref = xs
                g, m_aux = _micro_grad(p_state, mb, mk, mref)
                return jax.tree.map(lambda a, b: a + b, g_acc, g), m_aux

            g_sum, met_seq = jax.lax.scan(_accum_body, g_zero, (mb_seq, mkeys, ref_seq))
            grads = jax.tree.map(lambda g: g / float(grad_accum), g_sum)
            met = jax.tree.map(lambda v: jnp.mean(v, axis=0), met_seq)

        updates, new_o = tx.update(grads, o_state, p_state)
        applied_p = optax.apply_updates(p_state, updates)
        if stage == "scratch":
            new_p = applied_p
            new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        else:
            new_p = jax.tree.map(
                lambda old, nxt, lbl: old if lbl == "frozen" else nxt,
                p_state,
                applied_p,
                param_labels,
            )
            new_e = jax.tree.map(
                lambda e, p, lbl: e if lbl == "frozen" else (ema_decay * e + (1.0 - ema_decay) * p),
                e_state,
                new_p,
                param_labels,
            )
        return new_p, new_o, new_e, met

    eval_tmpl = BeatMetreTransformerV8NNX(eval_cfg, rngs=nnx.Rngs(0)) if is_v8_arch else BeatMetreTransformerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    def _eval_e2e_cohort(ema_m: BeatMetreTransformerNNX, cache_list: Sequence[dict], prefix: str) -> Dict[str, Any]:
        if not cache_list:
            return {}
        camp_rows: List[Dict[str, Any]] = []
        raw_db_vals: List[float] = []
        raw_oct_vals: List[float] = []
        raw_wts_acc_vals: List[float] = []
        raw_wts_nll_vals: List[float] = []
        raw_incompat_vals: List[float] = []
        ns_top1_hits = 0
        ns_top3_hits = 0
        ns_beats_tot = 0
        e2e_segs: List[int] = []
        wts_to_hits = 0
        wts_to_ref = 0
        wts_to_pred = 0
        e2e_db_w: Dict[str, List[float]] = {}
        e2e_grp_w: Dict[str, List[float]] = {}
        e2e_wts_w: Dict[str, List[float]] = {}
        e2e_oct_w: Dict[str, List[float]] = {}

        for it in cache_list:
            wid = it["work_id"]
            bm_p = _predict_beat_metre_from_feats(ema_m, it["feats_pg"], batch_size=4)
            ref_grid = refine_grid_with_beat_metre(
                it["pred_grid"],
                bm_p,
                m1_preds=it["m1_preds"],
                local_onset_stats=it["local_onset_stats"],
            )
            c_row = evaluate_campaign_grid_item(
                piece_id=it["piece_id"],
                work_id=wid,
                beats_sec=it["beats_sec"],
                downbeats_sec=it["downbeats_sec"],
                time_signatures=it["time_signatures"],
                est_grid_perf=ref_grid,
                input_source=it["source_kind"],
            )
            camp_rows.append(c_row)
            e2e_segs.append(len(ref_grid.metre_segments))
            e2e_db_w.setdefault(wid, []).append(float(c_row["db_f1"]))
            e2e_grp_w.setdefault(wid, []).append(float(c_row["grp_acc"]))
            e2e_wts_w.setdefault(wid, []).append(float(c_row["wts_acc"]))
            wts_to_hits += int(c_row["off_wt_hits"])
            wts_to_ref += int(c_row["off_wt_ref"])
            wts_to_pred += int(c_row["off_wt_pred"])

            raw_m = _compat_top1_top3_and_nll(
                bm_p,
                it["pg_db_t"],
                it["pg_wts_t"],
                it["pg_m_mask"],
                it["pg_oct_t"],
                it["pg_oct_m"],
            )
            if raw_m["n_aligned"] > 0:
                raw_db_vals.append(raw_m["raw_db_f1"])
                raw_wts_acc_vals.append(raw_m["raw_wts_acc"])
                raw_wts_nll_vals.append(raw_m["raw_wts_nll"])
                raw_incompat_vals.append(raw_m["incompat_mass"])
                if it["is_multi_ts"]:
                    n_al = int(raw_m["n_aligned"])
                    ns_beats_tot += n_al
                    ns_top1_hits += int(round(raw_m["raw_wts_acc"] * n_al))
                    ns_top3_hits += int(round(raw_m["raw_wts_top3"] * n_al))

            oct_parts: List[float] = []
            o_mask = it["pg_oct_m"] > 0.5
            if np.any(o_mask):
                oct_parts.append(
                    float(np.mean(np.argmax(bm_p["octave_logits"], axis=-1)[o_mask] == it["pg_oct_t"][o_mask]))
                )
            if it["feats_pg_half"] is not None and it["pg_half_oct_m"] is not None:
                h_mask = it["pg_half_oct_m"] > 0.5
                if np.any(h_mask):
                    p_h = _predict_beat_metre_from_feats(ema_m, it["feats_pg_half"], batch_size=4)
                    oct_parts.append(
                        float(np.mean(np.argmax(p_h["octave_logits"], axis=-1)[h_mask] == it["pg_half_oct_t"][h_mask]))
                    )
            if it["feats_pg_dbl"] is not None and it["pg_dbl_oct_m"] is not None:
                d_mask = it["pg_dbl_oct_m"] > 0.5
                if np.any(d_mask):
                    p_d = _predict_beat_metre_from_feats(ema_m, it["feats_pg_dbl"], batch_size=4)
                    oct_parts.append(
                        float(np.mean(np.argmax(p_d["octave_logits"], axis=-1)[d_mask] == it["pg_dbl_oct_t"][d_mask]))
                    )
            if oct_parts:
                ov = float(np.mean(oct_parts))
                raw_oct_vals.append(ov)
                e2e_oct_w.setdefault(wid, []).append(ov)

        csum = summarize_campaign_rows(camp_rows)
        multi_sub = csum.get("multi_ts", {}) or {}
        off_f1 = (
            1.0
            if (wts_to_ref == 0 and wts_to_pred == 0)
            else (2.0 * wts_to_hits / max(1, wts_to_ref + wts_to_pred))
        )
        return {
            f"{prefix}_n": int(csum.get("n", 0)),
            f"{prefix}_wm_ts_ex": float(csum.get("wm_ts_ex", 0.0)),
            f"{prefix}_wm_db_f1": float(csum.get("wm_db_f1", 0.0)),
            f"{prefix}_wm_grp": float(csum.get("wm_grp", 0.0)),
            f"{prefix}_wm_wts": float(csum.get("wm_wts", 0.0)),
            f"{prefix}_wm_oct": _work_macro_mean(e2e_oct_w) if e2e_oct_w else 0.0,
            f"{prefix}_all_wt_f1": float(csum.get("all_wt_f1", 0.0)),
            f"{prefix}_bo_f1": float(csum.get("bo_f1", 0.0)),
            f"{prefix}_const_false": int(csum.get("const_false_trans", 0)),
            f"{prefix}_const_false_per_100b": float(csum.get("const_false_per_100b", 0.0)),
            f"{prefix}_multi_ts_wt_f1": float(multi_sub.get("wt_f1", 0.0)),
            f"{prefix}_multi_ts_bo_f1": float(multi_sub.get("bo_f1", 0.0)),
            f"{prefix}_multi_ts_pre_wts_acc": float(multi_sub.get("pre_wts_acc", 0.0)),
            f"{prefix}_multi_ts_post_wts_acc": float(multi_sub.get("post_wts_acc", 0.0)),
            f"{prefix}_raw_db_f1": float(np.mean(raw_db_vals)) if raw_db_vals else 0.0,
            f"{prefix}_raw_oct_acc": float(np.mean(raw_oct_vals)) if raw_oct_vals else 0.0,
            f"{prefix}_raw_wts_acc": float(np.mean(raw_wts_acc_vals)) if raw_wts_acc_vals else 0.0,
            f"{prefix}_raw_wts_nll": float(np.mean(raw_wts_nll_vals)) if raw_wts_nll_vals else 0.0,
            f"{prefix}_incompat_mass": float(np.mean(raw_incompat_vals)) if raw_incompat_vals else 0.0,
            f"{prefix}_raw_multi_ts_top1": (ns_top1_hits / ns_beats_tot) if ns_beats_tot > 0 else 0.0,
            f"{prefix}_raw_multi_ts_top3": (ns_top3_hits / ns_beats_tot) if ns_beats_tot > 0 else 0.0,
            f"{prefix}_avg_segs": float(np.mean(e2e_segs)) if e2e_segs else 0.0,
            f"{prefix}_written_to_f1": float(off_f1),
        }

    def _eval_dev(ema_m: BeatMetreTransformerNNX) -> Dict[str, float]:
        with jax.default_matmul_precision("highest"):
            ora_db_w: Dict[str, List[float]] = {}
            ora_grp_w: Dict[str, List[float]] = {}
            ora_wts_w: Dict[str, List[float]] = {}
            ora_oct_w: Dict[str, List[float]] = {}

            for it in dev_ora_cache:
                wid = it["work_id"]
                pred = _predict_beat_metre_from_feats(ema_m, it["feats_1x"], batch_size=4)
                db_t = it["db_t"]
                db_p = (pred["downbeat_probs"] >= 0.5).astype(np.float32)
                tp = float(np.sum((db_p > 0.5) & (db_t > 0.5)))
                fp = float(np.sum((db_p > 0.5) & (db_t < 0.5)))
                fn = float(np.sum((db_p < 0.5) & (db_t > 0.5)))
                ora_db_w.setdefault(wid, []).append((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
                ora_grp_w.setdefault(wid, []).append(float(np.mean(np.argmax(pred["grouping_logits"], axis=-1) == it["grp_t"])))
                ora_wts_w.setdefault(wid, []).append(float(np.mean(np.argmax(pred["written_ts_logits"], axis=-1) == it["wts_t"])))

                oct_parts = [float(np.mean(np.argmax(pred["octave_logits"], axis=-1) == OCTAVE_ONE))]
                if it["feats_half"] is not None:
                    p_h = _predict_beat_metre_from_feats(ema_m, it["feats_half"], batch_size=4)
                    oct_parts.append(float(np.mean(np.argmax(p_h["octave_logits"], axis=-1) == OCTAVE_HALF)))
                if it["feats_dbl"] is not None:
                    p_d = _predict_beat_metre_from_feats(ema_m, it["feats_dbl"], batch_size=4)
                    oct_parts.append(float(np.mean(np.argmax(p_d["octave_logits"], axis=-1) == OCTAVE_DOUBLE)))
                ora_oct_w.setdefault(wid, []).append(float(np.mean(oct_parts)))

            out_m: Dict[str, Any] = {
                "dev_db_f1": _work_macro_mean(ora_db_w),
                "dev_grp_acc": _work_macro_mean(ora_grp_w),
                "dev_wts_acc": _work_macro_mean(ora_wts_w),
                "dev_oct_acc": _work_macro_mean(ora_oct_w),
            }

            aud_m = _eval_e2e_cohort(ema_m, dev_e2e_audio_cache, "audio")
            cln_m = _eval_e2e_cohort(ema_m, dev_e2e_clean_cache, "clean")
            out_m.update(aud_m)
            out_m.update(cln_m)

            primary_prefix = "audio" if aud_m else ("clean" if cln_m else "")
            if primary_prefix:
                out_m["dev_e2e_work_db_f1"] = float(out_m[f"{primary_prefix}_wm_db_f1"])
                out_m["dev_e2e_work_grp"] = float(out_m[f"{primary_prefix}_wm_grp"])
                out_m["dev_e2e_work_wts"] = float(out_m[f"{primary_prefix}_wm_wts"])
                out_m["dev_e2e_work_oct"] = float(out_m[f"{primary_prefix}_wm_oct"])
                out_m["dev_e2e_avg_segs"] = float(out_m[f"{primary_prefix}_avg_segs"])
                out_m["dev_e2e_written_to_f1"] = float(out_m[f"{primary_prefix}_written_to_f1"])

            return out_m

    # 6. Bounded asynchronous batch prefetch stream
    cpu_q: Optional["queue.Queue[Tuple[Optional[Dict[str, np.ndarray]], Optional[BaseException]]]"] = None
    if proc_pool is not None:
        task_args = [
            (s, seed, batch_size, mix_weights, float(pdmx_window_sec), eff_feature_dim)
            for s in range(1, num_steps + 1)
        ]
        cpu_q = queue.Queue(maxsize=4)
        max_in_flight = max(4, num_workers + 4)

        def _prefetch_worker() -> None:
            err: Optional[BaseException] = None
            try:
                pending = deque()
                idx_sub = 0
                n_tot = len(task_args)
                while idx_sub < n_tot and len(pending) < max_in_flight:
                    pending.append(proc_pool.apply_async(_bm_fork_worker, (task_args[idx_sub],)))
                    idx_sub += 1
                while pending:
                    b_np = pending.popleft().get(timeout=180.0)
                    cpu_q.put((b_np, None))
                    if idx_sub < n_tot:
                        pending.append(proc_pool.apply_async(_bm_fork_worker, (task_args[idx_sub],)))
                        idx_sub += 1
            except BaseException as exc:
                err = exc
            finally:
                cpu_q.put((None, err))

        pf_thread = threading.Thread(target=_prefetch_worker, daemon=True)
        pf_thread.start()

    sync_rng = np.random.default_rng(seed)
    base_key = jax.random.PRNGKey(seed)
    best_path = output_dir / "beat_metre_best.pkl"
    last_path = output_dir / "beat_metre_last.pkl"
    history = []
    t0 = time.perf_counter()

    def _score_eval(dm: Mapping[str, Any]) -> float:
        ora_sc = (
            0.35 * float(dm["dev_db_f1"])
            + 0.30 * float(dm["dev_grp_acc"])
            + 0.20 * float(dm["dev_wts_acc"])
            + 0.15 * float(dm["dev_oct_acc"])
        )
        if is_v7_stage:
            has_aud = "audio_n" in dm
            has_cln = "clean_n" in dm
            if has_aud and has_cln:
                ns_wtf1 = 0.5 * (float(dm["audio_multi_ts_wt_f1"]) + float(dm["clean_multi_ts_wt_f1"]))
                all_wtf1 = 0.5 * (float(dm["audio_all_wt_f1"]) + float(dm["clean_all_wt_f1"]))
                tie_m = 0.25 * (
                    float(dm["audio_wm_wts"]) + float(dm["clean_wm_wts"])
                    + float(dm["audio_wm_ts_ex"]) + float(dm["clean_wm_ts_ex"])
                )
                return ns_wtf1 + 0.25 * all_wtf1 + 0.05 * tie_m
            if has_aud or has_cln:
                pref = "audio" if has_aud else "clean"
                return (
                    float(dm[f"{pref}_multi_ts_wt_f1"])
                    + 0.25 * float(dm[f"{pref}_all_wt_f1"])
                    + 0.05 * 0.5 * (float(dm[f"{pref}_wm_wts"]) + float(dm[f"{pref}_wm_ts_ex"]))
                )
            return ora_sc
        if "dev_e2e_work_db_f1" in dm:
            e2e_sc = (
                0.35 * float(dm["dev_e2e_work_db_f1"])
                + 0.30 * float(dm["dev_e2e_work_grp"])
                + 0.20 * float(dm["dev_e2e_work_wts"])
                + 0.15 * float(dm["dev_e2e_work_oct"])
            )
            return 0.75 * e2e_sc + 0.25 * ora_sc
        return ora_sc

    def _passes_guardrails(dm: Mapping[str, Any], s0: Mapping[str, Any]) -> Tuple[bool, List[str]]:
        if not is_v7_stage:
            return True, []
        fails: List[str] = []
        if "audio_n" in s0:
            if float(dm["audio_wm_db_f1"]) < float(s0["audio_wm_db_f1"]) - 0.0020:
                fails.append("aud_db")
            if float(dm["audio_wm_ts_ex"]) < float(s0["audio_wm_ts_ex"]) - 0.0050:
                fails.append("aud_ts_ex")
            if int(dm["audio_const_false"]) > int(s0["audio_const_false"]) + 5:
                fails.append("aud_cf")
        if "clean_n" in s0:
            if float(dm["clean_wm_db_f1"]) < float(s0["clean_wm_db_f1"]) - 0.0020:
                fails.append("cln_db")
            if float(dm["clean_wm_ts_ex"]) < float(s0["clean_wm_ts_ex"]) - 0.0050:
                fails.append("cln_ts_ex")
            if int(dm["clean_const_false"]) > int(s0["clean_const_false"]) + 8:
                fails.append("cln_cf")
        raw_db_k = "audio_raw_db_f1" if "audio_raw_db_f1" in s0 else ("clean_raw_db_f1" if "clean_raw_db_f1" in s0 else "dev_db_f1")
        raw_oct_k = "audio_raw_oct_acc" if "audio_raw_oct_acc" in s0 else ("clean_raw_oct_acc" if "clean_raw_oct_acc" in s0 else "dev_oct_acc")
        if float(dm[raw_db_k]) < float(s0[raw_db_k]) - 0.0050:
            fails.append("raw_db")
        if float(dm[raw_oct_k]) < float(s0[raw_oct_k]) - 0.0050:
            fails.append("raw_oct")
        return len(fails) == 0, fails

    def _log_dev_summary(step_i: int, dm: Mapping[str, Any], sc: float, eligible: bool, fails: Sequence[str]) -> None:
        parts: List[str] = []
        if "audio_n" in dm:
            parts.append(
                f"AUD TS_Ex={100.0 * dm['audio_wm_ts_ex']:.3f}% DB={100.0 * dm['audio_wm_db_f1']:.3f}% "
                f"Grp={100.0 * dm['audio_wm_grp']:.3f}% WTS={100.0 * dm['audio_wm_wts']:.3f}% "
                f"wtF1={dm['audio_all_wt_f1']:.4f} MT_wtF1={dm['audio_multi_ts_wt_f1']:.4f} "
                f"boF1={dm['audio_bo_f1']:.4f} cf={dm['audio_const_false']} "
                f"pre/post={100.0 * dm['audio_multi_ts_pre_wts_acc']:.1f}/{100.0 * dm['audio_multi_ts_post_wts_acc']:.1f}% "
                f"top1/3={100.0 * dm['audio_raw_multi_ts_top1']:.1f}/{100.0 * dm['audio_raw_multi_ts_top3']:.1f}% "
                f"nll={dm['audio_raw_wts_nll']:.3f} inc={100.0 * dm['audio_incompat_mass']:.2f}%"
            )
        if "clean_n" in dm:
            parts.append(
                f"CLN TS_Ex={100.0 * dm['clean_wm_ts_ex']:.3f}% DB={100.0 * dm['clean_wm_db_f1']:.3f}% "
                f"wtF1={dm['clean_all_wt_f1']:.4f} MT_wtF1={dm['clean_multi_ts_wt_f1']:.4f} "
                f"cf={dm['clean_const_false']} pre/post={100.0 * dm['clean_multi_ts_pre_wts_acc']:.1f}/{100.0 * dm['clean_multi_ts_post_wts_acc']:.1f}%"
            )
        parts.append(
            f"ORA wDBF1={dm['dev_db_f1']:.3f} wGrp={dm['dev_grp_acc']:.3f} wWts={dm['dev_wts_acc']:.3f} wOct={dm['dev_oct_acc']:.3f}"
        )
        g_tag = "OK" if eligible else f"FAIL({','.join(fails)})"
        print(f"  [DEV step {step_i}] score={sc:.5f} [{g_tag}] | " + " | ".join(parts), flush=True)

    # Evaluate Step 0 BEFORE Step 1 so Step 0 is baseline & always eligible in guarded selection
    ema_m0 = nnx.merge(eval_gd, ema_state, eval_rest)
    step0_m = _eval_dev(ema_m0)
    step0_sc = _score_eval(step0_m)
    _log_dev_summary(0, step0_m, step0_sc, True, ())
    step0_rec = {"step": 0, **step0_m, "score": step0_sc, "eligible": True, "guardrail_fails": []}
    history.append(step0_rec)
    best_score = step0_sc if is_v7_stage else -1.0
    best_rec: Optional[Dict[str, Any]] = step0_rec if is_v7_stage else None
    if is_v7_stage:
        save_beat_metre_checkpoint(best_path, ema_m0, eval_cfg, {**init_extra, "step": 0, "dev": step0_m, "score": step0_sc})
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    try:
        for step in range(1, num_steps + 1):
            if cpu_q is not None:
                batch_np, worker_err = cpu_q.get()
                if worker_err is not None:
                    raise RuntimeError(f"BeatMetre prefetch worker failed at step {step}") from worker_err
                if batch_np is None:
                    raise RuntimeError(f"BeatMetre prefetch stream ended prematurely at step {step}/{num_steps}")
            else:
                batch_np = _sample_bm_batch(
                    oracle_work_buckets,
                    real_grid_work_buckets,
                    pdmx_scores,
                    rubato_bank,
                    batch_size,
                    sync_rng,
                    mix_weights=mix_weights,
                    pdmx_window_sec=pdmx_window_sec,
                    feature_dim=eff_feature_dim,
                    pdmx_rare_indices=pdmx_rare_indices,
                    pdmx_common_indices=pdmx_common_indices,
                    boundary_crop_prob=float(eff_boundary_crop_prob),
                    rubato_aug_prob=float(rubato_aug_prob),
                    jitter_consistency_weight=float(eff_jitter_weight),
                    jitter_onset_ms=float(jitter_onset_ms),
                    oracle_multi_ts_buckets=oracle_multi_ts_buckets,
                    real_grid_multi_ts_buckets=real_grid_multi_ts_buckets,
                    multi_ts_sample_prob=float(eff_multi_ts_prob),
                    regularize_m1=eff_reg_m1,
                )

            src_arr = batch_np.pop("source_id", None)
            want_log = (step == 1 or step % 100 == 0)
            batch_tel = ""
            if want_log:
                bs_cur = max(1, int(batch_np["x_beats"].shape[0]))
                if src_arr is not None:
                    f_real = float(np.mean(src_arr == 0))
                    f_ora = float(np.mean(src_arr == 1))
                    f_pdmx = float(np.mean(src_arr == 2))
                else:
                    f_real, f_ora, f_pdmx = 0.0, 0.0, 0.0
                n_1x = int(np.sum(batch_np["metre_mask"] > 0.5))
                m1_col = 116 if eff_feature_dim == BM_FEATURE_DIM_RICH_138 else 32
                n_m1_cov = int(np.sum((batch_np["metre_mask"] > 0.5) & (batch_np["x_beats"][:, :, m1_col] > 0.5)))
                n_pos = int(np.sum(batch_np["pos_bnds"][..., 8] > 0)) if "pos_bnds" in batch_np else 0
                n_neg = int(np.sum(batch_np["neg_bnds"][..., 4] > 0)) if "neg_bnds" in batch_np else 0
                n_open = int(np.sum(batch_np["seg_weights"][:, 0] > 1.25)) if "seg_weights" in batch_np else 0
                batch_tel = (
                    f" | src=({f_real:.2f}/{f_ora:.2f}/{f_pdmx:.2f}) "
                    f"1x={n_1x} m1={n_m1_cov} +bnd={n_pos} -bnd={n_neg} open={n_open}/{bs_cur}"
                )

            step_key = jax.random.fold_in(base_key, step)
            params_state, opt_state, ema_state, metrics = train_step(
                params_state, opt_state, ema_state, jax.device_put(batch_np), step_key
            )

            if want_log:
                mp_m = {k: float(v) for k, v in metrics.items()}
                dt = time.perf_counter() - t0
                ms_step = (dt / step) * 1000.0
                v7_msg = ""
                if "seg_ce" in mp_m:
                    v7_msg = (
                        f" seg={mp_m['seg_ce']:.4f} bnd={mp_m['bnd_hinge']:.4f} "
                        f"nbnd={mp_m['neg_bnd_js']:.4f} jit={mp_m['jitter_consistency']:.4f} "
                        f"nll={mp_m['wts_raw_nll']:.4f} inc={100.0 * mp_m['incompat_mass']:.2f}%"
                    )
                    if mp_m.get("kl_anchor", 0.0) > 0.0:
                        v7_msg += f" kl={mp_m['kl_anchor']:.4f}"
                print(
                    f"step {step:4d}/{num_steps} ({dt:5.1f}s, {ms_step:5.1f}ms/st) | tot={mp_m['total']:.4f} "
                    f"db={mp_m['downbeat']:.4f} grp={mp_m['grouping']:.4f} wts={mp_m['written_ts']:.4f} "
                    f"oct={mp_m['octave']:.4f}{v7_msg}{batch_tel}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                ema_m = nnx.merge(eval_gd, ema_state, eval_rest)
                dm = _eval_dev(ema_m)
                sc = _score_eval(dm)
                eligible, fails = _passes_guardrails(dm, step0_m)
                _log_dev_summary(step, dm, sc, eligible, fails)
                cur_rec = {
                    "step": step,
                    **dm,
                    "score": sc,
                    "eligible": bool(eligible),
                    "guardrail_fails": list(fails),
                }
                history.append(cur_rec)
                if (eligible and sc > best_score) or (not best_path.exists()):
                    best_score = sc
                    best_rec = cur_rec
                    save_beat_metre_checkpoint(best_path, ema_m, eval_cfg, {**init_extra, "step": step, "dev": dm, "score": sc})
                (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    finally:
        if proc_pool is not None:
            proc_pool.terminate()
            proc_pool.join()

    final_ema = nnx.merge(eval_gd, ema_state, eval_rest)
    save_beat_metre_checkpoint(last_path, final_ema, eval_cfg, {**init_extra, "step": num_steps})
    if best_rec is not None:
        (output_dir / "val_metrics.json").write_text(json.dumps(best_rec, indent=2), encoding="utf-8")
    elif history:
        saved_hist = [r for r in history if is_v7_stage or int(r.get("step", 0)) > 0] or history
        elig_hist = [r for r in saved_hist if r.get("eligible", True)] or saved_hist
        fallback_rec = max(elig_hist, key=lambda r: float(r.get("score", -1.0)))
        (output_dir / "val_metrics.json").write_text(json.dumps(fallback_rec, indent=2), encoding="utf-8")

    return best_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Beat-Synchronous Global Metre, Phase & Written-Scale Transformer.")
    p.add_argument("--train", action="store_true", help="Train BeatMetreTransformerNNX on (n)ASAP + PDMX.")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--external-dir", type=Path, default=None, help="Optional compiled external aligned corpus directory.")
    p.add_argument("--external-license", type=str, default="all", choices=["all", "cc_by", "nc"], help="License filter for external corpus.")
    p.add_argument("--external-max-perfs-per-work", type=int, default=6, help="Max performances loaded per external canonical work.")
    p.add_argument("--model1-ckpt", type=Path, default=None, help="Optional Model 1 checkpoint for real M1 grids/emissions.")
    p.add_argument("--m1-precompute-cache", type=Path, default=None, help="Optional read-only Model 1 precompute cache pkl seed.")
    p.add_argument("--v040-cache", type=Path, default=None, help="Optional v0.4.0 cached transcription directory.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional v0.4.0 audio-to-MIDI checkpoint directory.")
    p.add_argument("--v050-cache", type=Path, default=None, help="Optional v0.5.0 --finger-release cached transcription directory.")
    p.add_argument("--v050-checkpoint", type=Path, default=None, help="Optional v0.5.0 audio-to-MIDI checkpoint directory.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/beat_metre_run"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--pdmx-mix", type=float, default=0.35)
    p.add_argument("--max-pdmx-scores", type=int, default=12000)
    p.add_argument("--pdmx-window-sec", type=float, default=240.0)
    p.add_argument(
        "--feature-dim",
        type=int,
        default=None,
        choices=(BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, BM_FEATURE_DIM_RICH_138),
        help="Beat-synchronous feature dimension (48=v3, 96=v4, 128=v7, 138=rich; auto-selects 128 for v7a/v7b).",
    )
    p.add_argument(
        "--model-arch",
        type=str,
        default=None,
        choices=("BeatMetreTransformerNNX", "BeatMetreTransformerV8NNX"),
        help="Explicit model architecture (auto-detects from --init-from-ckpt when omitted).",
    )
    p.add_argument("--global-feature-dim", type=int, default=None, help="Override global trunk feature dim (default auto: 96 for v7).")
    p.add_argument("--local-residual-dim", type=int, default=None, help="Override local directional residual branch dim (default auto: 64 for v7).")
    p.add_argument("--train-stage", type=str, default="scratch", choices=("scratch", "v7a", "v7b"), help="Training stage (scratch | v7a frozen-trunk | v7b unfreeze last block+heads).")
    p.add_argument("--init-from-ckpt", type=Path, default=None, help="Optional BeatMetre checkpoint to warm-start from (e.g. BM v5 -> v7a, or v7a -> v7b).")
    p.add_argument("--real-grid-mix", type=float, default=None, help="Optional explicit fraction of batch from real M1 grids.")
    p.add_argument("--multi-ts-sample-prob", type=float, default=None, help="Stratified probability of sampling from multi-TS work pools within real/oracle.")
    p.add_argument("--boundary-crop-prob", type=float, default=None, help="Probability of centering crops around TS transitions.")
    p.add_argument("--rubato-aug-prob", type=float, default=0.0, help="Probability of applying 1C expressive tempo-curve warping.")
    p.add_argument("--jitter-consistency-weight", type=float, default=None, help="Weight on paired audio-jitter symmetric JS consistency loss.")
    p.add_argument("--jitter-onset-ms", type=float, default=11.0, help="Gaussian onset jitter sigma in ms for paired consistency loss.")
    p.add_argument("--filter-pdmx-multi-ts", action="store_true", help="Filter PDMX multi-TS scores to >=min-segment-bars contiguous segments and deduplicate.")
    p.add_argument("--min-segment-bars", type=int, default=2, help="Minimum contiguous bars per TS segment for multi-TS eligibility.")
    p.add_argument("--oof-grid-cache", type=Path, default=None, help="Optional provenance-validated OOF production grid cache pickle.")
    p.add_argument("--build-oof-grid-cache", action="store_true", help="Build and validate an OOF production grid cache with provenance metadata.")
    p.add_argument("--oof-grid-cache-out", type=Path, default=Path("scorer/results/m2/oof_prod_grid_cache.pkl"), help="Output path when using --build-oof-grid-cache.")
    p.add_argument("--oof-fold-id", type=str, default="fold_0", help="Fold identifier recorded in OOF grid cache provenance.")
    p.add_argument("--oof-bm-ckpt", type=Path, default=None, help="Optional pass-1 BeatMetre checkpoint for OOF cache building.")
    p.add_argument("--oof-model2-ckpt", type=Path, default=None, help="Optional Model 2 checkpoint for OOF cache reranking/effective-grid.")
    p.add_argument("--oof-topk-rerank", type=int, default=1, help="Top-K hypotheses for OOF cache generation (1 = primary + BeatMetre).")
    p.add_argument("--oof-splits", nargs="+", default=["train"], choices=["train", "internal_dev"], help="Allowed non-heldout splits for OOF grid cache building.")
    p.add_argument("--oof-fold-spec", type=Path, default=None, help="Optional JSON mapping fold_id -> {piece_ids, work_ids} for strict OOF isolation.")
    p.add_argument("--oof-fold-pieces", nargs="+", default=None, help="Explicit piece_ids belonging to this OOF fold.")
    p.add_argument("--oof-fold-works", nargs="+", default=None, help="Explicit canonical_work_ids belonging to this OOF fold.")
    p.add_argument(
        "--oof-artifact-kind",
        type=str,
        default=None,
        choices=list(VALID_OOF_ARTIFACT_KINDS),
        help="Explicit provenance artifact_kind tag for the built OOF/production grid cache.",
    )
    p.add_argument(
        "--oof-allowed-artifact-kinds",
        nargs="+",
        default=None,
        choices=list(VALID_OOF_ARTIFACT_KINDS),
        help="Optional explicit override of allowed OOF cache artifact_kind values during BeatMetre training.",
    )
    p.add_argument("--oof-split-policy", type=Path, default=None, help="Optional split policy file to SHA256-tag in OOF provenance.")
    p.add_argument("--oof-split-policy-sha256", type=str, default=None, help="Optional explicit split policy SHA256 tag in OOF provenance.")
    p.add_argument("--split-policy", type=Path, default=None, help="Fail-closed split_policy.json path enforcing cross-corpus work exclusions (required unless --allow-no-split-policy).")
    p.add_argument("--allow-no-split-policy", action="store_true", help="Explicitly opt out of requiring --split-policy.")
    p.add_argument("--exclude-works-manifest", type=Path, default=None, help="Optional JSON manifest of extra canonical work_ids to exclude from training.")
    p.add_argument("--w-downbeat", type=float, default=None)
    p.add_argument("--w-grouping", type=float, default=None)
    p.add_argument("--w-written-ts", type=float, default=None)
    p.add_argument("--w-octave", type=float, default=None)
    p.add_argument("--w-seg", type=float, default=None)
    p.add_argument("--w-bnd", type=float, default=None)
    p.add_argument("--w-neg-bnd", type=float, default=None)
    p.add_argument("--bnd-margin", type=float, default=0.5)
    p.add_argument("--w-kl-anchor", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if args.build_oof_grid_cache:
        cache_path = build_oof_production_grid_cache(
            manifest_path=args.manifest,
            output_path=args.oof_grid_cache_out,
            fold_id=args.oof_fold_id,
            asap_dir=args.asap_dir,
            maestro_dir=args.maestro_dir,
            model1_ckpt=args.model1_ckpt,
            bm_ckpt=args.oof_bm_ckpt,
            model2_ckpt=args.oof_model2_ckpt,
            v050_cache_dir=args.v050_cache,
            v050_checkpoint_dir=args.v050_checkpoint,
            v040_cache_dir=args.v040_cache,
            checkpoint_dir=args.checkpoint,
            allowed_splits=tuple(args.oof_splits),
            fold_piece_ids=args.oof_fold_pieces,
            fold_work_ids=args.oof_fold_works,
            fold_spec_path=args.oof_fold_spec,
            artifact_kind=args.oof_artifact_kind,
            split_policy_sha256=args.oof_split_policy_sha256,
            split_policy_path=args.oof_split_policy,
            topk_rerank=int(args.oof_topk_rerank),
        )
        print(f"Built and validated OOF production grid cache at {cache_path}", flush=True)
    elif args.train:
        if args.feature_dim is not None:
            eff_cli_feature_dim: Optional[int] = int(args.feature_dim)
        elif args.init_from_ckpt is not None:
            eff_cli_feature_dim = None
        elif str(args.train_stage).strip().lower() in ("v7a", "v7b"):
            eff_cli_feature_dim = BM_FEATURE_DIM_V7
        elif str(args.model_arch or "").strip() == "BeatMetreTransformerV8NNX":
            eff_cli_feature_dim = BM_FEATURE_DIM_RICH_138
        else:
            eff_cli_feature_dim = BM_FEATURE_DIM
        ckpt = train_beat_metre(
            manifest_path=args.manifest,
            asap_dir=args.asap_dir,
            maestro_dir=args.maestro_dir,
            pdmx_clean_dir=args.pdmx_dir if (args.pdmx_dir is not None and args.pdmx_dir.is_dir()) else None,
            model1_ckpt=args.model1_ckpt,
            m1_precompute_cache=args.m1_precompute_cache,
            v040_cache_dir=args.v040_cache,
            checkpoint_dir=args.checkpoint,
            v050_cache_dir=args.v050_cache,
            v050_checkpoint_dir=args.v050_checkpoint,
            external_dir=args.external_dir,
            external_license=args.external_license,
            external_max_perfs_per_work=args.external_max_perfs_per_work,
            output_dir=args.output_dir,
            num_steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            num_workers=args.num_workers,
            use_bf16=args.bf16,
            lr=args.lr,
            eval_every=args.eval_every,
            pdmx_mix=args.pdmx_mix,
            max_pdmx_scores=args.max_pdmx_scores,
            pdmx_window_sec=args.pdmx_window_sec,
            feature_dim=eff_cli_feature_dim,
            global_feature_dim=args.global_feature_dim,
            local_residual_dim=args.local_residual_dim,
            train_stage=str(args.train_stage),
            model_arch=args.model_arch,
            init_from_ckpt=args.init_from_ckpt,
            real_grid_mix=args.real_grid_mix,
            multi_ts_sample_prob=args.multi_ts_sample_prob,
            boundary_crop_prob=args.boundary_crop_prob,
            rubato_aug_prob=float(args.rubato_aug_prob),
            jitter_consistency_weight=args.jitter_consistency_weight,
            jitter_onset_ms=float(args.jitter_onset_ms),
            filter_pdmx_multi_ts=bool(args.filter_pdmx_multi_ts),
            min_segment_bars=int(args.min_segment_bars),
            oof_grid_cache=args.oof_grid_cache,
            oof_allowed_artifact_kinds=args.oof_allowed_artifact_kinds,
            split_policy_path=args.split_policy or args.oof_split_policy,
            allow_no_split_policy=bool(args.allow_no_split_policy),
            exclude_works_manifest=args.exclude_works_manifest,
            w_downbeat=args.w_downbeat,
            w_grouping=args.w_grouping,
            w_written_ts=args.w_written_ts,
            w_octave=args.w_octave,
            w_seg=args.w_seg,
            w_bnd=args.w_bnd,
            w_neg_bnd=args.w_neg_bnd,
            bnd_margin=float(args.bnd_margin),
            w_kl_anchor=args.w_kl_anchor,
            seed=args.seed,
        )
        print(f"Saved best BeatMetreTransformerNNX checkpoint to {ckpt}", flush=True)
    else:
        p.print_help()


if __name__ == "__main__":
    main()

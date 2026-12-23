"""Self-contained 5-input `LongHorizonM1V14v2` trainer (290-dim frames, event clusters, 55-bin IBI).

Key properties:
- Zero top-level JAX imports (fork-safe CPU workers).
- Zero hardcoded user or sealed-split paths.
- Wires `_native.features_encode_piece_frames_with_dim(..., 290)` +
  `_native.features_extract_event_clusters_window_v14(...)` + 55-bin targets.
- Provides explicit `deterministic=False` dropout and stochastic depth (drop-path) training
  modules matching `scorer/m2/model1_long_nnx.py` parameter names 1:1 (so checkpoints load
  directly via `load_model1_long_checkpoint` without modifying `model1_long_nnx.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ... import _native
from ...types import NoteEvent, PedalInterval, TimeSignature
from ..vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    IBI_BASE_SEC,
    IBI_BINS_PER_OCTAVE,
    M1_CLUSTER_GAP_SEC,
    M1_EVENT_DIM,
    M1_EVENT_TOKENS_LONG_BASE,
    M1_INPUT_DIM_V13,
    M1_STRIDE,
    NUM_EVENT_CLASSES,
    NUM_IBI_BINS_55,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)

WIN_FRAMES_DEFAULT: int = 3072
EVENT_TOKENS_DEFAULT: int = M1_EVENT_TOKENS_LONG_BASE
DEFAULT_IBI_SPARSE_SIGMA: float = 0.75
DEFAULT_IBI_DENSE_SIGMA: float = 1.00
DEFAULT_IBI_SPARSE_WEIGHT: float = 0.45
DEFAULT_IBI_DENSE_WEIGHT: float = 0.15

_REQUIRED_BATCH_KEYS: Tuple[str, ...] = (
    "x",
    "valid_mask",
    "ev_feats",
    "ev_times",
    "ev_mask",
    "event",
    "event_mask",
    "subbeat",
    "subbeat_mask",
    "subframe",
    "subframe_mask",
    "ibi_pos",
    "ibi_bin",
    "ibi_mask",
    "phase_sc",
    "phase_mask",
    "grouping",
    "written_ts",
    "metre_mask",
    "ts_change",
)
_OPTIONAL_BATCH_KEYS: Tuple[str, ...] = (
    "ibi_soft",
    "is_soft_distill_mask",
    "teacher_beat_prob",
    "teacher_ibi_probs_55",
)


# ---------------------------------------------------------------------------
# 1. Pure-CPU Feature & 55-Bin Target Builders
# ---------------------------------------------------------------------------
def _native_supports_num_ibi_bins() -> bool:
    try:
        return "num_ibi_bins" in inspect.signature(_native.features_build_model1_targets).parameters
    except (TypeError, ValueError):
        return False


def _fill_55_bin_ibi_targets_np(
    targets: Dict[str, np.ndarray],
    num_frames: int,
    beats_sec: Sequence[float],
    beat_types: Sequence[str],
    sigma_bins: float = 0.6,
) -> Dict[str, np.ndarray]:
    """Compute exact 55-bin `ibi_pos/ibi_bin/ibi_mask/ibi_soft` matching Rust `targets.rs`."""
    n_bins = NUM_IBI_BINS_55
    ibi_pos = np.zeros((num_frames,), dtype=np.float32)
    ibi_bin = np.zeros((num_frames,), dtype=np.int32)
    ibi_mask = np.zeros((num_frames,), dtype=np.float32)
    ibi_soft = np.zeros((num_frames, n_bins), dtype=np.float32)
    min_ibi = 0.12
    max_bin_sec = IBI_BASE_SEC * (2.0 ** (((n_bins - 1) - 24.0) / IBI_BINS_PER_OCTAVE))
    log2_base = math.log2(IBI_BASE_SEC)
    ks = np.arange(n_bins, dtype=np.float32)
    sig = max(1e-6, float(sigma_bins))

    for i in range(1, len(beats_sec)):
        b_type = str(beat_types[i]) if i < len(beat_types) else "b"
        p_type = str(beat_types[i - 1]) if (i - 1) < len(beat_types) else "b"
        if b_type == "bR" or p_type == "bR":
            continue
        dt = float(beats_sec[i]) - float(beats_sec[i - 1])
        if not (min_ibi <= dt <= max_bin_sec):
            continue
        fu = int(round(float(beats_sec[i]) * FRAME_RATE_HZ))
        if not (0 <= fu < num_frames):
            continue
        pos = max(0.0, min(float(n_bins - 1), 24.0 + IBI_BINS_PER_OCTAVE * (math.log2(dt) - log2_base)))
        bt = int(round(pos))
        logits = -0.5 * ((ks - np.float32(pos)) / np.float32(sig)) ** 2
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= max(1e-12, float(np.sum(probs)))

        ibi_pos[fu] = np.float32(pos)
        ibi_bin[fu] = np.int32(bt)
        ibi_mask[fu] = np.float32(1.0)
        ibi_soft[fu] = probs.astype(np.float32)
        for nb in (fu - 1, fu + 1):
            if 0 <= nb < num_frames and ibi_mask[nb] == 0.0:
                ibi_pos[nb] = np.float32(pos)
                ibi_bin[nb] = np.int32(bt)
                ibi_mask[nb] = np.float32(0.5)
                ibi_soft[nb] = probs.astype(np.float32)

    out = dict(targets)
    out["ibi_pos"] = ibi_pos
    out["ibi_bin"] = ibi_bin
    out["ibi_mask"] = ibi_mask
    out["ibi_soft"] = ibi_soft
    return out


def build_model1_long_targets_55(
    num_frames: int,
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    beat_types: Sequence[str],
    time_signatures: Sequence[Tuple[float, TimeSignature, Optional[int]]],
    *,
    compute_ibi_soft: bool = True,
) -> Dict[str, np.ndarray]:
    """Build 55-bin Model 1 targets using Rust `_native.features_build_model1_targets` when available."""
    if _native_supports_num_ibi_bins():
        return _native.features_build_model1_targets(
            int(num_frames),
            list(beats_sec),
            list(downbeats_sec),
            [str(b) for b in beat_types],
            list(time_signatures),
            compute_ibi_soft=bool(compute_ibi_soft),
            num_ibi_bins=NUM_IBI_BINS_55,
        )
    tgts = _native.features_build_model1_targets(
        int(num_frames),
        list(beats_sec),
        list(downbeats_sec),
        [str(b) for b in beat_types],
        list(time_signatures),
        compute_ibi_soft=False,
    )
    return _fill_55_bin_ibi_targets_np(tgts, int(num_frames), beats_sec, beat_types)


def build_model1_long_window_example(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    beat_types: Sequence[str],
    time_signatures: Sequence[Tuple[float, TimeSignature, Optional[int]]],
    *,
    start_frame: int = 0,
    window_frames: int = WIN_FRAMES_DEFAULT,
    max_events: int = EVENT_TOKENS_DEFAULT,
    total_duration_sec: Optional[float] = None,
    gap_sec: float = M1_CLUSTER_GAP_SEC,
) -> Dict[str, np.ndarray]:
    """Build one 5-input `LongHorizonM1V14v2` window example (`[T, 290]`, `[E, 48]`, 55-bin targets)."""
    wf = int(window_frames)
    me = int(max_events)
    if wf % M1_STRIDE != 0:
        raise ValueError(f"window_frames ({wf}) must be divisible by M1_STRIDE ({M1_STRIDE})")
    m_len = wf // M1_STRIDE

    x_full = np.asarray(
        _native.features_encode_piece_frames_with_dim(
            list(notes),
            list(pedals),
            M1_INPUT_DIM_V13,
            offset_semantics=0.0,
            has_pedal_channel=True,
            total_duration_sec=total_duration_sec,
        ),
        dtype=np.float32,
    )
    n_f = int(x_full.shape[0])
    tgts_full = build_model1_long_targets_55(
        n_f,
        beats_sec,
        downbeats_sec,
        beat_types,
        time_signatures,
        compute_ibi_soft=True,
    )

    s_snap = int(start_frame) - (int(start_frame) % M1_STRIDE)
    src_lo = max(0, s_snap)
    src_hi = min(n_f, s_snap + wf)
    copy_len = max(0, src_hi - src_lo)
    dst_lo = src_lo - s_snap

    x_win = np.zeros((wf, M1_INPUT_DIM_V13), dtype=np.float32)
    valid_mask = np.zeros((wf,), dtype=np.float32)
    if copy_len > 0:
        x_win[dst_lo : dst_lo + copy_len] = x_full[src_lo:src_hi]
        valid_mask[dst_lo : dst_lo + copy_len] = 1.0

    def _slice_f(key: str, dtype: Any, cols: Optional[int] = None) -> np.ndarray:
        arr = np.asarray(tgts_full[key], dtype=dtype)
        out = np.zeros((wf,) if cols is None else (wf, cols), dtype=dtype)
        if copy_len > 0:
            out[dst_lo : dst_lo + copy_len] = arr[src_lo:src_hi]
        return out

    tok_src_lo = src_lo // M1_STRIDE
    tok_dst_lo = dst_lo // M1_STRIDE
    tok_tot = int(tgts_full["grouping"].shape[0])
    tok_src_hi = min(tok_tot, (src_hi + M1_STRIDE - 1) // M1_STRIDE) if copy_len > 0 else tok_src_lo
    tok_len = min(m_len - tok_dst_lo, max(0, tok_src_hi - tok_src_lo)) if copy_len > 0 else 0

    def _slice_t(key: str, dtype: Any) -> np.ndarray:
        arr = np.asarray(tgts_full[key], dtype=dtype)
        out = np.zeros((m_len,), dtype=dtype)
        if tok_len > 0:
            out[tok_dst_lo : tok_dst_lo + tok_len] = arr[tok_src_lo : tok_src_lo + tok_len]
        return out

    ev_feats, ev_times, ev_mask, _raw_c, _kept_c, _ovf = _native.features_extract_event_clusters_window_v14(
        list(notes),
        list(pedals),
        local_start_sec=float(s_snap) * FRAME_HOP_SEC,
        valid_frames=wf,
        max_events=me,
        gap_sec=float(gap_sec),
    )

    return {
        "x": x_win,
        "valid_mask": valid_mask,
        "ev_feats": np.asarray(ev_feats, dtype=np.float32),
        "ev_times": np.asarray(ev_times, dtype=np.float32),
        "ev_mask": np.asarray(ev_mask, dtype=np.float32),
        "event": _slice_f("event", np.int32),
        "event_mask": _slice_f("event_mask", np.float32),
        "subbeat": _slice_f("subbeat", np.float32),
        "subbeat_mask": _slice_f("subbeat_mask", np.float32),
        "subframe": _slice_f("subframe", np.float32),
        "subframe_mask": _slice_f("subframe_mask", np.float32),
        "ibi_pos": _slice_f("ibi_pos", np.float32),
        "ibi_bin": _slice_f("ibi_bin", np.int32),
        "ibi_mask": _slice_f("ibi_mask", np.float32),
        "ibi_soft": _slice_f("ibi_soft", np.float32, cols=NUM_IBI_BINS_55),
        "phase_sc": _slice_f("phase_sc", np.float32, cols=2),
        "phase_mask": _slice_f("phase_mask", np.float32),
        "grouping": _slice_t("grouping", np.int32),
        "written_ts": _slice_t("written_ts", np.int32),
        "metre_mask": _slice_t("metre_mask", np.float32),
        "ts_change": _slice_t("ts_change", np.float32),
    }


# ---------------------------------------------------------------------------
# 2. Lazy-Built Trainable `LongHorizonM1V14v2` (exact param-tree parity!)
# ---------------------------------------------------------------------------
def build_trainable_m1_long_classes() -> Dict[str, Any]:
    """Construct NNX training subclasses mirroring `model1_long_nnx.py` with active dropout & drop-path."""
    import jax
    import jax.numpy as jnp
    from flax import nnx

    from ..model1_long_nnx import (
        LongHorizonM1V14v2Config,
        _apply_rope_btnh_f32,
        precompute_rope_cos_sin_v14_traced,
        save_model1_long_checkpoint,
    )
    from ..model1_nnx import resolve_jnp_dtype

    def _drop_path(x: jax.Array, rate: float, *, deterministic: bool, rngs: Optional[nnx.Rngs]) -> jax.Array:
        if deterministic or rate <= 0.0 or rngs is None:
            return x
        keep = 1.0 - float(rate)
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = jax.random.bernoulli(rngs.dropout(), p=keep, shape=shape).astype(x.dtype)
        return (x / jnp.asarray(keep, dtype=x.dtype)) * mask

    class TrainableRoPETransformerBlockV14(nnx.Module):
        def __init__(
            self,
            d_model: int,
            num_heads: int,
            ffn_mult: int = 4,
            dropout_rate: float = 0.20,
            drop_path_rate: float = 0.0,
            compute_dtype: Any = None,
            *,
            rngs: nnx.Rngs,
        ) -> None:
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.head_dim = self.d_model // self.num_heads
            self.scale = float(self.head_dim) ** -0.5
            self.drop_path_rate = float(drop_path_rate)
            norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

            self.norm1 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.qkv = nnx.Linear(
                self.d_model, 3 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.proj = nnx.Linear(
                self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=rngs)
            self.norm2 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.ff1 = nnx.Linear(
                self.d_model, self.d_model * int(ffn_mult), use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.ff2 = nnx.Linear(
                self.d_model * int(ffn_mult), self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=rngs)

        def __call__(
            self,
            x: jax.Array,
            mask_bool: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            mscale: Optional[jax.Array] = None,
            *,
            deterministic: bool = False,
            rngs: Optional[nnx.Rngs] = None,
        ) -> jax.Array:
            b, t, _ = x.shape
            dt = x.dtype
            h1 = self.norm1(x).astype(dt)
            qkv = self.qkv(h1).reshape(b, t, 3, self.num_heads, self.head_dim)
            q = _apply_rope_btnh_f32(qkv[:, :, 0], cos, sin)
            k = _apply_rope_btnh_f32(qkv[:, :, 1], cos, sin)
            if mscale is not None:
                q = q * mscale.astype(jnp.float32)[:, None, None, None]
            v = qkv[:, :, 2].astype(jnp.float32)

            scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) * jnp.float32(self.scale)
            scores = jnp.where(mask_bool[:, None, None, :], scores, jnp.float32(-1e9))
            probs = jax.nn.softmax(scores, axis=-1)
            ctx = jnp.einsum("bhqk,bkhd->bqhd", probs, v).astype(dt)
            ctx = jnp.where(mask_bool[:, :, None, None], ctx, jnp.zeros_like(ctx)).reshape(b, t, self.d_model)

            attn_delta = self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)
            x = x + _drop_path(attn_delta, self.drop_path_rate, deterministic=deterministic, rngs=rngs)

            h2 = self.norm2(x).astype(dt)
            ff_delta = self.ff_drop(self.ff2(jax.nn.gelu(self.ff1(h2))), deterministic=deterministic, rngs=rngs)
            return x + _drop_path(ff_delta, self.drop_path_rate, deterministic=deterministic, rngs=rngs)

    class TrainableEventToFrameCrossBlockV14v2(nnx.Module):
        def __init__(
            self,
            d_model: int,
            num_heads: int,
            ffn_mult: int = 2,
            dropout_rate: float = 0.20,
            attn_drop_rate: float = 0.10,
            pos_dim: int = 64,
            compute_dtype: Any = None,
            *,
            gate_init: float = -2.0,
            tau_min_sec: float = 0.02,
            tau_max_sec: float = 8.5,
            tau_init_min_sec: float = 0.03,
            tau_init_max_sec: float = 2.5,
            max_dt_sec: float = 16.0,
            rngs: nnx.Rngs,
        ) -> None:
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.head_dim = self.d_model // self.num_heads
            self.scale = float(self.head_dim) ** -0.5
            self.tau_min_sec = float(tau_min_sec)
            self.tau_max_sec = float(tau_max_sec)
            self.max_dt_sec = float(max_dt_sec)
            self.attn_drop_rate = float(attn_drop_rate)
            norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

            half_p = max(1, (int(pos_dim) - 1) // 2)
            self.rel_dim = 2 * half_p + 1
            log_p = np.linspace(math.log(0.25), math.log(max(1.0, 2.0 * float(max_dt_sec))), half_p, dtype=np.float64)
            self._omega_rel_vals = tuple(float((2.0 * math.pi) / math.exp(v)) for v in log_p)

            self.norm_q = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.norm_kv = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.kv_proj = nnx.Linear(self.d_model, 2 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
            small_init = nnx.initializers.normal(stddev=0.01)
            self.rel_bias_proj = nnx.Linear(
                self.rel_dim, self.num_heads, use_bias=True, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.rel_v_proj = nnx.Linear(
                self.rel_dim, self.d_model, use_bias=False, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.proj = nnx.Linear(
                self.d_model, self.d_model, use_bias=True, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=rngs)
            self.prox_log_alpha = nnx.Param(jnp.full((num_heads,), math.log(math.expm1(0.8)), dtype=jnp.float32))
            self.prox_log_tau = nnx.Param(
                jnp.linspace(math.log(tau_init_min_sec), math.log(tau_init_max_sec), num_heads, dtype=jnp.float32)
            )
            self.gate = nnx.Param(jnp.full((self.d_model,), float(gate_init), dtype=jnp.float32))
            self.norm2 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.ff1 = nnx.Linear(self.d_model, self.d_model * int(ffn_mult), use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.ff2 = nnx.Linear(
                self.d_model * int(ffn_mult), self.d_model, use_bias=True, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=rngs)

        def __call__(
            self,
            q_in: jax.Array,
            kv_in: jax.Array,
            ev_mask_bool: jax.Array,
            t_tok_sec: jax.Array,
            ev_times: jax.Array,
            *,
            deterministic: bool = False,
            rngs: Optional[nnx.Rngs] = None,
        ) -> jax.Array:
            b, t, _ = q_in.shape
            e = int(kv_in.shape[1])
            dt = q_in.dtype

            q = jnp.transpose(self.q_proj(self.norm_q(q_in).astype(dt)).reshape(b, t, self.num_heads, self.head_dim), (0, 2, 1, 3))
            kv = self.kv_proj(self.norm_kv(kv_in).astype(dt))
            k = jnp.transpose(kv[..., : self.d_model].reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))
            v = jnp.transpose(kv[..., self.d_model :].reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))

            alpha = jax.nn.softplus(self.prox_log_alpha[...].astype(jnp.float32))
            tau = jnp.exp(jnp.clip(self.prox_log_tau[...].astype(jnp.float32), math.log(self.tau_min_sec), math.log(self.tau_max_sec)))
            omega = jnp.asarray(self._omega_rel_vals, dtype=jnp.float32)

            dt_signed = ev_times.astype(jnp.float32)[:, None, :] - t_tok_sec.astype(jnp.float32)[None, :, None]
            abs_dt = jnp.abs(dt_signed)
            loc_ok = ev_mask_bool[:, None, :] & (abs_dt <= jnp.float32(self.max_dt_sec))
            has_loc = jnp.any(loc_ok, axis=-1, keepdims=True)
            ev_idx = jnp.arange(e, dtype=jnp.int32)[None, None, :]
            safe_ok = jnp.where(has_loc, loc_ok, ev_idx == 0)
            safe_dt = jnp.where(loc_ok, dt_signed, jnp.float32(0.0))
            safe_abs = jnp.where(loc_ok, abs_dt, jnp.float32(0.0))

            ang = safe_dt[:, :, :, None] * omega[None, None, None, :]
            rel_feat = jnp.concatenate(
                [jnp.sin(ang), jnp.cos(ang), (safe_dt / jnp.float32(max(1e-6, self.max_dt_sec)))[..., None]],
                axis=-1,
            ).astype(jnp.float32)
            rel_bias = jnp.einsum(
                "bqer,rh->bhqe",
                rel_feat,
                self.rel_bias_proj.kernel[...].astype(jnp.float32),
            ) + self.rel_bias_proj.bias[...].astype(jnp.float32)[None, :, None, None]
            prox_bias = jnp.clip(
                -alpha[None, :, None, None] * jnp.log1p(safe_abs[:, None, :, :] / tau[None, :, None, None]),
                -12.0,
                0.0,
            )

            sc = jnp.einsum("bhqd,bhed->bhqe", q.astype(jnp.float32), k.astype(jnp.float32)) * jnp.float32(self.scale)
            sc = jnp.where(safe_ok[:, None, :, :], sc + prox_bias + rel_bias, jnp.float32(-1e9))
            probs = jax.nn.softmax(sc, axis=-1)
            if (not deterministic) and self.attn_drop_rate > 0.0 and rngs is not None:
                keep = 1.0 - self.attn_drop_rate
                amask = jax.random.bernoulli(rngs.dropout(), p=keep, shape=probs.shape).astype(probs.dtype)
                probs = probs * amask / jnp.float32(keep)

            ctx_bh = jnp.einsum("bhqe,bhed->bhqd", probs.astype(dt), v)
            rel_ctx = jnp.einsum("bhqe,bqer->bhqr", probs, rel_feat)
            w_rv = self.rel_v_proj.kernel[...].astype(jnp.float32).reshape(self.rel_dim, self.num_heads, self.head_dim)
            ctx_bh = ctx_bh + jnp.einsum("bhqr,rhd->bhqd", rel_ctx, w_rv).astype(dt)
            ctx_bh = jnp.where(has_loc[:, None, :, :], ctx_bh, jnp.zeros_like(ctx_bh))

            ctx = jnp.transpose(ctx_bh, (0, 2, 1, 3)).reshape(b, t, self.d_model)
            attn_delta = self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)
            x = q_in + attn_delta
            ff_delta = self.ff_drop(
                self.ff2(jax.nn.gelu(self.ff1(self.norm2(x).astype(dt)))),
                deterministic=deterministic,
                rngs=rngs,
            )
            g = jax.nn.sigmoid(self.gate[...].astype(jnp.float32)).astype(dt)[None, None, :]
            delta = g * (attn_delta + ff_delta)
            return jnp.where(has_loc[:, :, 0:1], delta, jnp.zeros_like(delta))

    class TrainableLongHorizonM1V14v2(nnx.Module):
        def __init__(
            self,
            config: LongHorizonM1V14v2Config,
            *,
            rngs: nnx.Rngs,
            rope_extrap: str = "yarn",
        ) -> None:
            self.config = config
            self.rope_extrap = str(rope_extrap)
            d = int(config.d_model)
            s = int(config.skip_dim)
            n_layers = int(config.num_layers)
            e_layers = int(config.event_layers)
            cdtype = resolve_jnp_dtype(config.compute_dtype)
            norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
            self.compute_dtype = cdtype
            self.train_num_tokens = int(config.window_frames) // M1_STRIDE
            self.train_event_tokens = int(config.event_tokens)
            self.ev_cross_1_idx = min(n_layers - 1, max(1, n_layers // 4))

            self.stem_skip = nnx.Conv(int(config.input_dim), s, (5,), (1,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.stem_skip_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.down1 = nnx.Conv(s, d, (5,), (M1_STRIDE,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.down1_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.down2 = nnx.Conv(d, d, (3,), (1,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.down2_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

            main_dp = np.linspace(0.0, float(config.main_drop_path_max), n_layers) if n_layers > 1 else np.zeros((1,))
            self.blocks = nnx.List([
                TrainableRoPETransformerBlockV14(
                    d, config.num_heads, config.ffn_mult, config.dropout_rate, float(main_dp[bi]), cdtype, rngs=rngs
                )
                for bi in range(n_layers)
            ])
            self.tok_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.beat_tok_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.up_proj = nnx.Linear(d, M1_STRIDE * s, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.fuse_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.fuse_mlp = nnx.Linear(s, s, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

            self.event_head = nnx.Linear(s, NUM_EVENT_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ibi_head = nnx.Linear(s, int(config.num_ibi_bins), dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.phase_head = nnx.Linear(s, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.subframe_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.subbeat_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.rubato_sigma_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.delta_log_ibi_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

            self.grouping_head = nnx.Linear(d, NUM_PULSE_GROUPINGS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.written_ts_head = nnx.Linear(d, NUM_WRITTEN_TS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ts_change_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

            ev_dp = np.linspace(0.0, float(config.event_drop_path_max), e_layers) if e_layers > 1 else np.zeros((1,))
            self.ev_proj = nnx.Linear(int(config.event_dim), d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_proj_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_blocks = nnx.List([
                TrainableRoPETransformerBlockV14(
                    d, config.num_heads, config.event_ffn_mult, config.dropout_rate, float(ev_dp[ei]), cdtype, rngs=rngs
                )
                for ei in range(e_layers)
            ])
            self.ev_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_beat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_db_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_ibi_head = nnx.Linear(d, int(config.num_ibi_bins), dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.ev_phase_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

            self.ev_cross_1 = TrainableEventToFrameCrossBlockV14v2(
                d, config.num_heads, 2, config.dropout_rate, config.ecross_attn_drop_rate,
                config.cross_pos_dim, cdtype, gate_init=config.gate_init,
                tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
                tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
                max_dt_sec=config.ecross_max_dt_sec, rngs=rngs,
            )
            self.ev_cross_top = TrainableEventToFrameCrossBlockV14v2(
                d, config.num_heads, 2, config.dropout_rate, config.ecross_attn_drop_rate,
                config.cross_pos_dim, cdtype, gate_init=config.gate_init,
                tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
                tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
                max_dt_sec=config.ecross_max_dt_sec, rngs=rngs,
            )

        def __call__(
            self,
            x: jax.Array,
            valid_mask: jax.Array,
            ev_feats: jax.Array,
            ev_times: jax.Array,
            ev_mask: jax.Array,
            *,
            deterministic: bool = False,
            rngs: Optional[nnx.Rngs] = None,
        ) -> Dict[str, jax.Array]:
            b, t, _ = x.shape
            t_tok = int(t) // M1_STRIDE
            x_dt = x.dtype
            mask_b = valid_mask > 0.5
            mask_f = mask_b.astype(x_dt)
            x = jnp.where(mask_b[:, :, None], x, jnp.zeros_like(x))

            tok_mask_f = jnp.max(mask_f.reshape(b, t_tok, M1_STRIDE), axis=-1)
            skip = jax.nn.gelu(self.stem_skip_norm(self.stem_skip(x)).astype(x_dt)) * mask_f[:, :, None]
            h = jax.nn.gelu(self.down1_norm(self.down1(skip)).astype(x_dt)) * tok_mask_f[:, :, None]
            h = jax.nn.gelu(self.down2_norm(self.down2(h)).astype(x_dt)) * tok_mask_f[:, :, None]

            tok_mask = tok_mask_f > 0.5
            has_any_t = jnp.any(tok_mask, axis=1, keepdims=True)
            tok0_safe = jnp.where(has_any_t, tok_mask[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
            tok_mask_safe = jnp.concatenate([tok0_safe, tok_mask[:, 1:]], axis=1)

            e_len = int(ev_feats.shape[1])
            ev_bool = ev_mask > 0.5
            has_any_ev = jnp.any(ev_bool, axis=1, keepdims=True)
            ev0_safe = jnp.where(has_any_ev, ev_bool[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
            ev_mask_safe = jnp.concatenate([ev0_safe, ev_bool[:, 1:]], axis=1)

            ev_clean = jnp.where(
                ev_bool[:, :, None],
                ev_feats.astype(x_dt),
                jnp.zeros((b, e_len, self.config.event_dim), dtype=x_dt),
            )
            eh = self.ev_proj_norm(jax.nn.gelu(self.ev_proj(ev_clean))).astype(x_dt)
            eh = jnp.where(ev_bool[:, :, None], eh, jnp.zeros_like(eh))

            head_dim = int(self.config.d_model) // int(self.config.num_heads)
            ev_seq_lens = jnp.maximum(1, jnp.sum(ev_mask_safe.astype(jnp.int32), axis=1))
            ev_cos, ev_sin, ev_mscale = precompute_rope_cos_sin_v14_traced(
                e_len, head_dim, ev_seq_lens,
                base_theta=self.config.base_rope_theta,
                train_len=self.train_event_tokens,
                mode=self.rope_extrap,
            )
            for eblk in self.ev_blocks:
                eh = eblk(eh, ev_mask_safe, ev_cos, ev_sin, ev_mscale, deterministic=deterministic, rngs=rngs)
            ev_tok = jnp.where(ev_bool[:, :, None], self.ev_norm(eh).astype(x_dt), jnp.zeros_like(eh))

            t_tok_sec = (jnp.arange(t_tok, dtype=jnp.float32) + 0.5) * jnp.float32(FRAME_HOP_SEC * M1_STRIDE)
            ev_times_clean = jnp.where(ev_bool, ev_times.astype(jnp.float32), jnp.zeros((b, e_len), dtype=jnp.float32))
            tok_seq_lens = jnp.maximum(1, jnp.sum(tok_mask_safe.astype(jnp.int32), axis=1))
            cos, sin, mscale = precompute_rope_cos_sin_v14_traced(
                t_tok, head_dim, tok_seq_lens,
                base_theta=self.config.base_rope_theta,
                train_len=self.train_num_tokens,
                mode=self.rope_extrap,
            )
            for bi, block in enumerate(self.blocks):
                h = block(h, tok_mask_safe, cos, sin, mscale, deterministic=deterministic, rngs=rngs)
                if bi == self.ev_cross_1_idx:
                    d1 = self.ev_cross_1(
                        h, ev_tok, ev_bool, t_tok_sec, ev_times_clean, deterministic=deterministic, rngs=rngs
                    )
                    h = h + jnp.where(has_any_ev[:, :, None], d1, jnp.zeros_like(d1))

            h_tok = self.tok_norm(h).astype(x_dt) * tok_mask.astype(x_dt)[:, :, None]
            dt_top = self.ev_cross_top(
                h, ev_tok, ev_bool, t_tok_sec, ev_times_clean, deterministic=deterministic, rngs=rngs
            )
            h_beat_tok = self.beat_tok_norm(h + jnp.where(has_any_ev[:, :, None], dt_top, jnp.zeros_like(dt_top))).astype(x_dt)

            up = self.up_proj(h_beat_tok).reshape(b, t, int(self.config.skip_dim))
            fused = jax.nn.gelu(self.fuse_mlp(self.fuse_norm(up + skip).astype(x_dt))) * mask_f[:, :, None]
            return {
                "event_logits": self.event_head(fused),
                "grouping_logits": self.grouping_head(h_tok),
                "ibi_logits": self.ibi_head(fused),
                "phase_sc": jnp.tanh(self.phase_head(fused)),
                "subbeat_logits": self.subbeat_head(fused)[..., 0],
                "subframe": 0.5 * jnp.tanh(self.subframe_head(fused)[..., 0]),
                "ts_change_logits": self.ts_change_head(h_tok)[..., 0],
                "written_ts_logits": self.written_ts_head(h_tok),
                "rubato_sigma": jax.nn.softplus(self.rubato_sigma_head(fused)[..., 0].astype(jnp.float32)),
                "delta_log_ibi": jnp.float32(1.5) * jnp.tanh(self.delta_log_ibi_head(fused)[..., 0].astype(jnp.float32)),
                "ev_beat_logits": self.ev_beat_head(ev_tok)[..., 0],
                "ev_db_logits": self.ev_db_head(ev_tok)[..., 0],
                "ev_ibi_logits": self.ev_ibi_head(ev_tok),
                "ev_phase_sc": jnp.tanh(self.ev_phase_head(ev_tok)),
            }

    return {
        "Config": LongHorizonM1V14v2Config,
        "Model": TrainableLongHorizonM1V14v2,
        "save_checkpoint": save_model1_long_checkpoint,
    }


# ---------------------------------------------------------------------------
# 3. 55-Bin Multi-Task + Optional Soft KL Loss
# ---------------------------------------------------------------------------
def compute_model1_long_loss(
    model: Any,
    batch: Mapping[str, Any],
    *,
    core_loss_only: bool = False,
    deterministic: bool = False,
    rngs: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """5-input masked FP32 loss with 55-bin IBI soft CE and optional soft teacher KL."""
    import jax
    import jax.numpy as jnp
    import optax

    def _gaussian_peak_smooth(imp: jax.Array, sigma: float = 1.25, radius: int = 4) -> jax.Array:
        out = imp
        t_len_i = int(imp.shape[1])
        for d in range(1, min(radius + 1, t_len_i)):
            w = float(math.exp(-0.5 * (d / sigma) ** 2))
            left = jnp.pad(imp[:, :-d], ((0, 0), (d, 0))) * w
            right = jnp.pad(imp[:, d:], ((0, 0), (0, d))) * w
            out = jnp.maximum(out, jnp.maximum(left, right))
        return out

    def _masked_mean(loss_bt: jax.Array, w_bt: jax.Array) -> jax.Array:
        w = jnp.where(w_bt > 0.0, w_bt, jnp.float32(0.0))
        ws = jnp.sum(w, axis=1)
        has = (ws > 0.5).astype(jnp.float32)
        wm = jnp.sum(jnp.where(w > 0.0, loss_bt, jnp.float32(0.0)) * w, axis=1) / jnp.where(
            has > 0.5, ws, jnp.float32(1.0)
        )
        ht = jnp.sum(has)
        return jnp.where(ht > 0.5, jnp.sum(wm * has) / jnp.maximum(jnp.float32(1.0), ht), jnp.float32(0.0))

    def _soft_focal_bce(logits: jax.Array, targets: jax.Array, w: jax.Array, gamma: float = 1.5) -> jax.Array:
        probs = jax.nn.sigmoid(logits)
        bce = optax.sigmoid_binary_cross_entropy(logits, targets)
        focal = (jnp.clip(jnp.abs(targets - probs), jnp.float32(1e-6), jnp.float32(1.0)) ** gamma) * bce
        return _masked_mean(focal, w)

    cdtype = model.compute_dtype if getattr(model, "compute_dtype", None) is not None else jnp.float32
    x = batch["x"].astype(cdtype)
    vm = batch["valid_mask"].astype(jnp.float32)
    b_sz, t_len = vm.shape
    ev_feats = batch["ev_feats"].astype(cdtype)
    ev_times = batch["ev_times"].astype(jnp.float32)
    ev_mask = batch["ev_mask"].astype(jnp.float32)

    is_sd_1d = (
        (batch["is_soft_distill_mask"].astype(jnp.float32) > 0.5).astype(jnp.float32)
        if "is_soft_distill_mask" in batch
        else jnp.zeros((b_sz,), dtype=jnp.float32)
    )
    is_lab = (jnp.float32(1.0) - is_sd_1d)[:, None]
    vm_lab = vm * is_lab

    out = model(x, vm, ev_feats, ev_times, ev_mask, deterministic=deterministic, rngs=rngs)

    ev_lg = out["event_logits"].astype(jnp.float32)
    ev_tgt = batch["event"].astype(jnp.int32)
    f_ev_m = batch["event_mask"].astype(jnp.float32) * vm_lab
    beat_soft = _gaussian_peak_smooth((ev_tgt != 0).astype(jnp.float32) * is_lab)
    db_soft = _gaussian_peak_smooth((ev_tgt == 2).astype(jnp.float32) * is_lab)
    soft_m = jnp.where((f_ev_m > 0.5) | (beat_soft > 0.05), vm_lab, jnp.float32(0.0))

    beat_lg = jnp.logaddexp(ev_lg[..., 1], ev_lg[..., 2]) - ev_lg[..., 0]
    db_lg = ev_lg[..., 2] - jnp.logaddexp(ev_lg[..., 0], ev_lg[..., 1])
    loss_beat = 10.0 * _soft_focal_bce(beat_lg, beat_soft, soft_m)
    loss_db = 16.0 * _soft_focal_bce(db_lg, db_soft, soft_m)
    ce3 = optax.softmax_cross_entropy_with_integer_labels(ev_lg, ev_tgt)
    w3 = jnp.where(ev_tgt == 2, 2.5, jnp.where(ev_tgt == 1, 1.8, 1.0)) * f_ev_m
    loss_event = loss_beat + loss_db + 0.40 * _masked_mean(ce3, w3)

    sb_lg = out["subbeat_logits"].astype(jnp.float32)
    sb_m = batch["subbeat_mask"].astype(jnp.float32) * vm_lab
    sb_soft = _gaussian_peak_smooth(batch["subbeat"].astype(jnp.float32) * is_lab)
    loss_subbeat = 8.0 * _soft_focal_bce(sb_lg, sb_soft, sb_m)

    ibi_lg = out["ibi_logits"].astype(jnp.float32)
    n_ibi = int(ibi_lg.shape[-1])
    ibi_lp = jax.nn.log_softmax(ibi_lg, axis=-1)
    ibi_m = batch["ibi_mask"].astype(jnp.float32) * vm_lab
    if "ibi_soft" in batch:
        ibi_tgt = batch["ibi_soft"].astype(jnp.float32)
    else:
        ks = jnp.arange(n_ibi, dtype=jnp.float32)[None, None, :]
        ibi_pos = batch["ibi_pos"].astype(jnp.float32)
        ibi_tgt = jax.nn.softmax(-0.5 * ((ks - ibi_pos[:, :, None]) / DEFAULT_IBI_SPARSE_SIGMA) ** 2, axis=-1)
    loss_ibi = _masked_mean(-jnp.sum(ibi_tgt * ibi_lp, axis=-1), ibi_m)

    loss_phase = _masked_mean(
        jnp.mean(optax.huber_loss(out["phase_sc"].astype(jnp.float32), batch["phase_sc"].astype(jnp.float32), delta=0.2), axis=-1),
        batch["phase_mask"].astype(jnp.float32) * vm_lab,
    )
    loss_subframe = _masked_mean(
        optax.huber_loss(out["subframe"].astype(jnp.float32), batch["subframe"].astype(jnp.float32), delta=0.1),
        batch["subframe_mask"].astype(jnp.float32) * vm_lab,
    )

    m_raw = batch["metre_mask"].astype(jnp.float32)
    m_len = int(m_raw.shape[1])
    vm_ds = jnp.min(vm_lab.reshape((b_sz, m_len, t_len // m_len)), axis=-1) if m_len != t_len else vm_lab
    m_mask = m_raw * vm_ds
    grp_oh = jax.nn.one_hot(batch["grouping"].astype(jnp.int32), NUM_PULSE_GROUPINGS)
    loss_grp = _masked_mean(
        optax.softmax_cross_entropy(out["grouping_logits"].astype(jnp.float32), grp_oh * 0.94 + (0.06 / float(NUM_PULSE_GROUPINGS))),
        m_mask,
    )
    wts_oh = jax.nn.one_hot(batch["written_ts"].astype(jnp.int32), NUM_WRITTEN_TS)
    loss_wts = _masked_mean(
        optax.softmax_cross_entropy(out["written_ts_logits"].astype(jnp.float32), wts_oh * 0.94 + (0.06 / float(NUM_WRITTEN_TS))),
        m_mask,
    )

    loss_hard = (
        loss_event
        + 0.25 * loss_subbeat
        + (DEFAULT_IBI_SPARSE_WEIGHT + DEFAULT_IBI_DENSE_WEIGHT) * loss_ibi
        + 0.28 * loss_grp
        + 0.16 * loss_wts
        + 0.20 * loss_phase
        + 0.05 * loss_subframe
    )
    if not core_loss_only:
        chg_tgt = batch["ts_change"].astype(jnp.float32)
        loss_chg = _masked_mean(
            optax.sigmoid_binary_cross_entropy(out["ts_change_logits"].astype(jnp.float32), chg_tgt),
            jnp.where(chg_tgt > 0.1, 3.0, 1.0) * m_mask,
        )
        loss_hard = loss_hard + 0.08 * loss_chg

    if "teacher_beat_prob" in batch and "teacher_ibi_probs_55" in batch:
        sd_w = vm * is_sd_1d[:, None]
        t_beat = jnp.clip(batch["teacher_beat_prob"].astype(jnp.float32), 0.0, 1.0)
        t_ibi_raw = jnp.maximum(jnp.float32(0.0), batch["teacher_ibi_probs_55"].astype(jnp.float32))
        t_ibi = t_ibi_raw / jnp.maximum(jnp.float32(1e-6), jnp.sum(t_ibi_raw, axis=-1, keepdims=True))
        sd_beat = _masked_mean(optax.sigmoid_binary_cross_entropy(beat_lg, t_beat), sd_w)
        sd_ibi = _masked_mean(
            jnp.sum(
                jnp.where(t_ibi > 0.0, t_ibi * (jnp.log(jnp.maximum(jnp.float32(1e-7), t_ibi)) - ibi_lp), jnp.float32(0.0)),
                axis=-1,
            ),
            sd_w,
        )
        sd_frac = jnp.mean(is_sd_1d)
        total = (jnp.float32(1.0) - sd_frac) * loss_hard + sd_frac * (sd_beat + sd_ibi)
    else:
        sd_beat = jnp.float32(0.0)
        sd_ibi = jnp.float32(0.0)
        total = loss_hard

    return total, {
        "total": total,
        "event": loss_event,
        "ibi": loss_ibi,
        "subbeat": loss_subbeat,
        "grouping": loss_grp,
        "written_ts": loss_wts,
        "phase": loss_phase,
        "subframe": loss_subframe,
        "sd_beat": sd_beat,
        "sd_ibi": sd_ibi,
    }


def _enforce_split_policy(
    raw_examples: Sequence[Any],
    split_policy_path: Optional[Path],
    *,
    allow_no_split_policy: bool,
) -> str:
    if split_policy_path is None:
        if not allow_no_split_policy:
            raise ValueError(
                "train_model1_long requires --split-policy for fail-closed leakage protection "
                "(pass --allow-no-split-policy to explicitly opt out)."
            )
        return ""
    pp = Path(split_policy_path)
    if not pp.is_file():
        raise FileNotFoundError(f"Split policy file not found: {pp}")

    from ..split_policy import build_exclusion_filter

    excl = build_exclusion_filter(split_policy_path=pp, asap_train_mode=True)
    for idx, ex in enumerate(raw_examples):
        if not isinstance(ex, Mapping):
            raise ValueError(f"Training example at index {idx} must be a mapping carrying work_id or entry_id")
        wid = str(ex.get("work_id") or "").strip()
        cwid = str(ex.get("canonical_work_id") or "").strip()
        eid = str(ex.get("entry_id") or "").strip()
        if not (wid or cwid or eid):
            raise ValueError(
                f"Training example at index {idx} missing required 'work_id' or 'entry_id' under --split-policy"
            )
        ids_to_check = [v for v in (wid, cwid) if v] or [eid]
        for cand_id in ids_to_check:
            if excl.is_excluded(cand_id, asap_train_mode=True):
                raise ValueError(
                    f"Excluded work detected in training dataset at index {idx}: {cand_id!r}"
                )
        comp = str(ex.get("composer") or "").strip()
        title = str(ex.get("title") or "").strip()
        if (comp or title) and excl.is_excluded(comp, title, asap_train_mode=True):
            raise ValueError(
                f"Excluded work metadata detected in training dataset at index {idx}: {comp!r} :: {title!r}"
            )
    return excl.split_policy_sha256


def _validate_param_tree_shapes(dst: Any, src: Any, prefix: str = "") -> None:
    if isinstance(dst, Mapping):
        if not isinstance(src, Mapping):
            raise ValueError(f"init_ckpt param subtree {prefix!r} expected dict, got {type(src).__name__}")
        missing = sorted(set(dst.keys()) - set(src.keys()))
        extra = sorted(set(src.keys()) - set(dst.keys()))
        if missing or extra:
            raise ValueError(
                f"init_ckpt param key mismatch at {prefix or '<root>'!r}: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for k in dst.keys():
            _validate_param_tree_shapes(dst[k], src[k], f"{prefix}.{k}" if prefix else str(k))
        return
    dst_shape = tuple(np.shape(dst))
    src_shape = tuple(np.shape(src))
    if dst_shape != src_shape:
        raise ValueError(
            f"init_ckpt param shape mismatch at {prefix!r}: checkpoint {src_shape} vs model {dst_shape}"
        )


def train_model1_long(
    batch_fn: Callable[[int, np.random.Generator], Dict[str, np.ndarray]],
    output_dir: Path,
    *,
    num_steps: int = 1000,
    lr: float = 3e-4,
    dropout_rate: float = 0.25,
    core_loss_only: bool = False,
    window_frames: Optional[int] = None,
    event_tokens: Optional[int] = None,
    d_model: Optional[int] = None,
    skip_dim: Optional[int] = None,
    num_heads: Optional[int] = None,
    num_layers: Optional[int] = None,
    event_layers: Optional[int] = None,
    seed: int = 42,
    ema_decay: float = 0.995,
    init_ckpt: Optional[Path] = None,
    allow_cpu: bool = False,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Train a 5-input `LongHorizonM1V14v2` model and save an inference-compatible EMA checkpoint."""
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    if not allow_cpu and jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU backend, got {jax.default_backend()!r} (pass --allow-cpu to override)")

    cls_d = build_trainable_m1_long_classes()
    cfg_cls = cls_d["Config"]
    compute_dt = "bfloat16" if jax.default_backend() == "gpu" else "float32"

    init_payload: Optional[Mapping[str, Any]] = None
    rope_extrap = "yarn"
    if init_ckpt is not None:
        init_payload = pickle.loads(Path(init_ckpt).read_bytes())
        if not isinstance(init_payload, Mapping) or "config" not in init_payload or "params" not in init_payload:
            raise ValueError(f"Malformed init_ckpt payload at {init_ckpt}: expected mapping with 'config' and 'params'")
        ckpt_arch = init_payload.get("arch")
        if ckpt_arch is not None and str(ckpt_arch) != "LongHorizonM1V14v2":
            raise ValueError(f"Unsupported init_ckpt arch {ckpt_arch!r}; expected 'LongHorizonM1V14v2'")
        ckpt_cfg = dict(init_payload["config"])
        ecross_mode = str(ckpt_cfg.get("ecross_mode", "rel_bias"))
        if ecross_mode != "rel_bias":
            raise ValueError(
                f"train_model1_long supports ecross_mode='rel_bias' only, got {ecross_mode!r} in {init_ckpt}"
            )
        explicit_checks = {
            "window_frames": window_frames,
            "event_tokens": event_tokens,
            "d_model": d_model,
            "skip_dim": skip_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "event_layers": event_layers,
        }
        for field_name, caller_val in explicit_checks.items():
            if caller_val is not None and field_name in ckpt_cfg and int(caller_val) != int(ckpt_cfg[field_name]):
                raise ValueError(
                    f"init_ckpt {field_name}={int(ckpt_cfg[field_name])} != requested {field_name}={int(caller_val)}"
                )
        cfg_kwargs = {k: v for k, v in ckpt_cfg.items() if k in cfg_cls.__dataclass_fields__}
        cfg_kwargs["dropout_rate"] = float(dropout_rate)
        cfg_kwargs["compute_dtype"] = compute_dt
        cfg = cfg_cls(**cfg_kwargs)
        if int(cfg.d_model) % int(cfg.num_heads) != 0:
            raise ValueError(f"init_ckpt d_model ({cfg.d_model}) must be divisible by num_heads ({cfg.num_heads})")
        if int(cfg.window_frames) % M1_STRIDE != 0:
            raise ValueError(f"init_ckpt window_frames ({cfg.window_frames}) must be divisible by M1_STRIDE ({M1_STRIDE})")
        ckpt_extra = init_payload.get("extra") if isinstance(init_payload.get("extra"), Mapping) else {}
        rope_extrap = str(ckpt_extra.get("rope_extrap", ckpt_cfg.get("rope_extrap", "yarn")))
    else:
        cfg = cfg_cls(
            model_size="custom",
            window_frames=int(WIN_FRAMES_DEFAULT if window_frames is None else window_frames),
            input_dim=M1_INPUT_DIM_V13,
            skip_dim=int(64 if skip_dim is None else skip_dim),
            d_model=int(192 if d_model is None else d_model),
            num_heads=int(6 if num_heads is None else num_heads),
            num_layers=int(6 if num_layers is None else num_layers),
            dropout_rate=float(dropout_rate),
            event_tokens=int(EVENT_TOKENS_DEFAULT if event_tokens is None else event_tokens),
            event_dim=M1_EVENT_DIM,
            event_layers=int(4 if event_layers is None else event_layers),
            num_ibi_bins=NUM_IBI_BINS_55,
            compute_dtype=compute_dt,
        )

    model = cls_d["Model"](cfg, rngs=nnx.Rngs(int(seed)), rope_extrap=rope_extrap)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    if init_payload is not None:
        loaded = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), init_payload["params"])
        _validate_param_tree_shapes(nnx.to_pure_dict(params_state), loaded)
        nnx.replace_by_pure_dict(params_state, loaded)

    warmup = min(150, max(1, int(num_steps) // 10))
    sched = optax.warmup_cosine_decay_schedule(
        init_value=max(1e-6, lr * 0.05),
        peak_value=float(lr),
        warmup_steps=warmup,
        decay_steps=max(warmup + 1, int(num_steps)),
        end_value=float(lr) * 0.05,
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=sched, weight_decay=0.0))
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda a: a.copy(), params_state)
    ema_d = jnp.float32(ema_decay)

    @jax.jit(donate_argnums=(0, 1, 2))
    def train_step(p_st, o_st, e_st, batch, step_key):
        def _loss(p):
            m = nnx.merge(graphdef, p, rest_state)
            return compute_model1_long_loss(
                m, batch, core_loss_only=core_loss_only, deterministic=False, rngs=nnx.Rngs(step_key)
            )

        (_lv, met), grads = jax.value_and_grad(_loss, has_aux=True)(p_st)
        upd, new_o = tx.update(grads, o_st, p_st)
        new_p = optax.apply_updates(p_st, upd)
        new_e = jax.tree.map(lambda e, p: ema_d * e + (jnp.float32(1.0) - ema_d) * p, e_st, new_p)
        return new_p, new_o, new_e, met

    rng = np.random.default_rng(int(seed))
    base_key = jax.random.PRNGKey(int(seed))
    t0 = time.perf_counter()
    for step in range(1, int(num_steps) + 1):
        b_np = batch_fn(step, rng)
        step_key = jax.random.fold_in(base_key, step)
        params_state, opt_state, ema_state, met = train_step(
            params_state, opt_state, ema_state, jax.device_put(b_np), step_key
        )
        if step == 1 or step % 100 == 0 or step == int(num_steps):
            print(
                f"[M1-Long] step {step:5d}/{num_steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"loss={float(met['total']):.4f} ev={float(met['event']):.3f} ibi={float(met['ibi']):.3f}",
                flush=True,
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model1_long_ema.pkl"
    ema_model = nnx.merge(graphdef, ema_state, rest_state)
    cls_d["save_checkpoint"](
        ckpt_path,
        ema_model,
        cfg,
        extra={
            **dict(extra_meta or {}),
            "core_loss_only": bool(core_loss_only),
            "num_steps": int(num_steps),
            "seed": int(seed),
            "rope_extrap": rope_extrap,
        },
    )
    return ckpt_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Clean 5-input LongHorizonM1V14v2 trainer (55-bin IBI)")
    ap.add_argument("--dataset-pkl", type=Path, required=True, help="Pickle containing prebuilt M1-Long window examples")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout-rate", type=float, default=0.25)
    ap.add_argument("--core-loss-only", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--split-policy", type=Path, default=None, help="Fail-closed split_policy.json path (required unless --allow-no-split-policy).")
    ap.add_argument("--allow-no-split-policy", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    ds_bytes = Path(args.dataset_pkl).read_bytes()
    dataset_sha256 = hashlib.sha256(ds_bytes).hexdigest()
    blob = pickle.loads(ds_bytes)
    examples = blob["examples"] if isinstance(blob, Mapping) and "examples" in blob else blob
    if not examples:
        raise ValueError("Empty M1-Long training dataset")

    split_policy_sha256 = _enforce_split_policy(
        examples,
        args.split_policy,
        allow_no_split_policy=bool(args.allow_no_split_policy),
    )

    missing_keys = [k for k in _REQUIRED_BATCH_KEYS if k not in examples[0]]
    if missing_keys:
        raise ValueError(f"M1-Long dataset missing required numeric array key(s): {missing_keys}")
    batch_keys = _REQUIRED_BATCH_KEYS + tuple(k for k in _OPTIONAL_BATCH_KEYS if k in examples[0])

    def _sample_batch(_step: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idxs = rng.integers(0, len(examples), size=int(args.batch_size))
        return {k: np.stack([np.asarray(examples[int(i)][k]) for i in idxs], axis=0) for k in batch_keys}

    extra_meta = {
        "split_policy_sha256": split_policy_sha256,
        "dataset_sha256": dataset_sha256,
    }
    ckpt_p = train_model1_long(
        _sample_batch,
        args.output_dir,
        num_steps=int(args.steps),
        lr=float(args.lr),
        dropout_rate=float(args.dropout_rate),
        core_loss_only=bool(args.core_loss_only),
        seed=int(args.seed),
        init_ckpt=args.init_ckpt,
        allow_cpu=bool(args.allow_cpu),
        extra_meta=extra_meta,
    )
    (Path(args.output_dir) / "train_summary.json").write_text(
        json.dumps(
            {
                "ckpt_path": str(ckpt_p),
                "steps": int(args.steps),
                "core_loss_only": bool(args.core_loss_only),
                "split_policy_sha256": split_policy_sha256,
                "dataset_sha256": dataset_sha256,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

"""Production Flax NNX port of `LongHorizonM1V14v2` (`W7-3c1`, 20.91M, 55-bin IBI).

Supports both eager/JIT research parity (`export_mode=False`) and Core ML / StableHLO export
(`export_mode=True`):
  - Exact 5 inputs `(x, valid_mask, ev_feats, ev_times, ev_mask)` (no `x_global`/`global_mask`)
  - Exact 8 canonical outputs (no `rubato_sigma`, `delta_log_ibi`, `ev_*_logits`)
  - Python-unrolled chunked-Q SDPA (`q_chunk=512`) inside `RoPETransformerBlockV14` and
    Python-unrolled chunks inside `EventToFrameCrossBlockV14v2` (0 `stablehlo.while`, 0 `custom_call`)
  - Strict FP32 guards around YaRN/RoPE trig, `t_rel`/`e_rel` subtraction, masks, `prox_bias`,
    `rel_bias`, and softmax.
"""

from __future__ import annotations

import math
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from .model1_nnx import resolve_jnp_dtype
from .vocab import (
    FRAME_HOP_SEC,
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

CHECKPOINT_ARCH_V14V2: str = "LongHorizonM1V14v2"
ROPE_EXTRAP_CHOICES: Tuple[str, ...] = ("none", "yarn", "log_n")
ECROSS_MODE_CHOICES: Tuple[str, ...] = ("rel_bias", "partial_rope")
V14V2_WINDOW_FRAMES: int = 3072
V14V2_EVENT_TOKENS: int = M1_EVENT_TOKENS_LONG_BASE
V14V2_ECROSS_CHUNK_Q: int = 128
V14V2_ECROSS_MAX_DT_SEC: float = 16.0
V14V2_DROPOUT_RATE: float = 0.20
V14V2_ECROSS_ATTN_DROP_RATE: float = 0.10
V14V2_MAIN_DROP_PATH_MAX: float = 0.14
V14V2_EVENT_DROP_PATH_MAX: float = 0.08
V14V2_ROPE_ECROSS_MIN_PERIOD_SEC: float = 0.08
V14V2_ROPE_ECROSS_MAX_PERIOD_SEC: float = 32.0

CANONICAL_M1_LONG_OUTPUTS: Tuple[str, ...] = (
    "event_logits",
    "grouping_logits",
    "ibi_logits",
    "phase_sc",
    "subbeat_logits",
    "subframe",
    "ts_change_logits",
    "written_ts_logits",
)


def precompute_rope_cos_sin_v14_traced(
    seq_len: int,
    head_dim: int,
    seq_lens: jax.Array,
    *,
    base_theta: float = 10000.0,
    train_len: int = 1536,
    mode: str = "yarn",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Content-length traced FP32 RoPE `(cos, sin, mscale)` matching `p7_s4_w7_2_long_horizon_m1_v14`."""
    mode_s = str(mode)
    if mode_s not in ROPE_EXTRAP_CHOICES:
        raise ValueError(f"Unsupported rope_extrap mode {mode_s!r}; expected one of {ROPE_EXTRAP_CHOICES}")
    sl = int(seq_len)
    hd = int(head_dim)
    tl = max(2, int(train_len))
    b = int(seq_lens.shape[0])
    half = hd // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq_np = 1.0 / (float(base_theta) ** (idx / float(half)))

    pos_np = np.arange(sl, dtype=np.float64)
    emb_np = np.concatenate([pos_np[:, None] * inv_freq_np[None, :]] * 2, axis=-1)
    cos_std = jnp.broadcast_to(jnp.asarray(np.cos(emb_np), dtype=jnp.float32)[None, :, None, :], (b, sl, 1, hd))
    sin_std = jnp.broadcast_to(jnp.asarray(np.sin(emb_np), dtype=jnp.float32)[None, :, None, :], (b, sl, 1, hd))

    if mode_s == "none":
        return cos_std, sin_std, jnp.ones((b,), dtype=jnp.float32)

    s = jnp.maximum(jnp.float32(1.0), seq_lens.astype(jnp.float32) / jnp.float32(tl))
    if mode_s == "yarn":
        lam_np = (2.0 * math.pi) / inv_freq_np
        r_np = float(tl) / lam_np
        gamma_np = np.clip((r_np - 1.0) / (2.0 - 1.0), 0.0, 1.0)
        inv_freq_j = jnp.asarray(inv_freq_np, dtype=jnp.float32)[None, :]
        gamma_j = jnp.asarray(gamma_np, dtype=jnp.float32)[None, :]
        inv_eff = (jnp.float32(1.0) - gamma_j) * (inv_freq_j / s[:, None]) + gamma_j * inv_freq_j
        pos_j = jnp.arange(sl, dtype=jnp.float32)[None, :, None]
        freqs = pos_j * inv_eff[:, None, :]
        emb = jnp.concatenate([freqs, freqs], axis=-1)[:, :, None, :]
        ext = (s > jnp.float32(1.0))[:, None, None, None]
        cos = jnp.where(ext, jnp.cos(emb), cos_std)
        sin = jnp.where(ext, jnp.sin(emb), sin_std)
        mscale = (jnp.float32(0.1) * jnp.log(s) + jnp.float32(1.0)) ** 2
        return cos, sin, mscale

    eff_len = jnp.maximum(jnp.float32(tl), seq_lens.astype(jnp.float32))
    mscale = jnp.log(eff_len) / jnp.float32(math.log(float(tl)))
    return cos_std, sin_std, mscale


def _apply_rope_btnh_f32(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    half = xf.shape[-1] // 2
    rotated = jnp.concatenate([-xf[..., half:], xf[..., :half]], axis=-1)
    return xf * cos + rotated * sin


def _unrolled_chunked_sdpa_btnh(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask_bool: jax.Array,
    scale: float,
    *,
    q_chunk: int = 512,
) -> jax.Array:
    """Python-unrolled chunked-Q bidirectional SDPA in FP32 (0 `stablehlo.while`, 0 `custom_call`).

    Args:
        q, k, v: `[B, T, H, Dh]` (already RoPE'd and mscaled in FP32 for `q, k`).
        mask_bool: `[B, T]` boolean prefix validity mask (at least one True per row).
    """
    b, t, h, dh = q.shape
    v_dt = v.dtype
    k_f = k.astype(jnp.float32)
    v_f = v.astype(jnp.float32)
    sc_f = jnp.float32(scale)
    eff_c = min(int(t), max(1, int(q_chunk)))

    chunks = []
    for s in range(0, int(t), eff_c):
        e = min(int(t), s + eff_c)
        qc = q[:, s:e].astype(jnp.float32)
        scores = jnp.einsum("bqhd,bkhd->bhqk", qc, k_f) * sc_f
        scores = jnp.where(mask_bool[:, None, None, :], scores, jnp.float32(-1e9))
        probs = jax.nn.softmax(scores, axis=-1)
        out_c = jnp.einsum("bhqk,bkhd->bqhd", probs, v_f).astype(v_dt)
        chunks.append(out_c)
    return jnp.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]


def _chunked_ecross_attn_v2(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    t_tok_sec: jax.Array,
    ev_times: jax.Array,
    ev_mask_bool: jax.Array,
    alpha: jax.Array,
    tau: jax.Array,
    omega_rel: jax.Array,
    w_rel_bias: jax.Array,
    b_rel_bias: jax.Array,
    w_rel_v: jax.Array,
    scale: float,
    *,
    chunk_q: int = V14V2_ECROSS_CHUNK_Q,
    max_dt_sec: float = V14V2_ECROSS_MAX_DT_SEC,
    unroll: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Shift-invariant FP32 local-band cross-attention with optional Python chunk unrolling for Core ML."""
    b, h, t_tok, dh = q.shape
    e_len = int(k.shape[2])
    rel_dim = int(w_rel_bias.shape[0])
    half_p = (rel_dim - 1) // 2
    eff_cq = math.gcd(int(t_tok), max(1, int(chunk_q)))
    n_chunks = int(t_tok) // eff_cq
    max_dt_f = jnp.float32(max_dt_sec)
    inv_max_dt = jnp.float32(1.0 / max(1e-6, float(max_dt_sec)))
    sc_f = jnp.float32(scale)
    ev_idx = jnp.arange(e_len, dtype=jnp.int32)[None, None, :]
    q_c = jnp.transpose(q.reshape(b, h, n_chunks, eff_cq, dh), (2, 0, 1, 3, 4))
    t_bt = jnp.broadcast_to(t_tok_sec[None, :], (b, int(t_tok))) if t_tok_sec.ndim == 1 else t_tok_sec
    t_c = jnp.transpose(t_bt.reshape(b, n_chunks, eff_cq), (1, 0, 2))
    v_dt = v.dtype
    w_dt = w_rel_bias.dtype
    w_rel_bias_f = w_rel_bias.astype(jnp.float32)
    w_sin = w_rel_bias_f[:half_p, :]
    w_cos = w_rel_bias_f[half_p : 2 * half_p, :]
    w_dt_lin = w_rel_bias_f[2 * half_p, :]
    b_rel_bias_f = b_rel_bias.astype(jnp.float32)[None, :, None, None]
    w_rel_v_3d = w_rel_v.reshape(rel_dim, h, dh)
    omega_f = omega_rel.astype(jnp.float32)
    ev_times_f = ev_times.astype(jnp.float32)
    alpha_f = alpha.astype(jnp.float32)
    tau_f = tau.astype(jnp.float32)

    def _one_chunk(inp: Tuple[jax.Array, jax.Array]) -> Tuple[jax.Array, jax.Array]:
        qc, tc = inp
        tc_f = tc.astype(jnp.float32)
        t_anchor = tc_f[:, :1]
        t_rel = tc_f - t_anchor
        e_rel = ev_times_f - t_anchor
        dt_signed = e_rel[:, None, :] - t_rel[:, :, None]
        abs_dt = jnp.abs(dt_signed)
        loc_ok = ev_mask_bool[:, None, :] & (abs_dt <= max_dt_f)
        has_loc = jnp.any(loc_ok, axis=-1, keepdims=True)
        safe_ok = jnp.where(has_loc, loc_ok, ev_idx == 0)

        safe_dt = jnp.where(loc_ok, dt_signed, jnp.float32(0.0))
        safe_abs = jnp.where(loc_ok, abs_dt, jnp.float32(0.0))
        chunk_span = jnp.max(t_rel, axis=-1, keepdims=True) - jnp.min(t_rel, axis=-1, keepdims=True)
        e_trig_ok = ev_mask_bool & (jnp.abs(e_rel) <= (max_dt_f + chunk_span + jnp.float32(1.0)))
        e_rel_safe = jnp.where(e_trig_ok, e_rel, jnp.float32(0.0))

        ang_e = e_rel_safe[:, :, None] * omega_f[None, None, :]
        ang_t = t_rel[:, :, None] * omega_f[None, None, :]
        sin_e, cos_e = jnp.sin(ang_e), jnp.cos(ang_e)
        sin_t, cos_t = jnp.sin(ang_t), jnp.cos(ang_t)

        a_sin = (
            cos_t[:, None, :, :] * w_sin.T[None, :, None, :]
            + sin_t[:, None, :, :] * w_cos.T[None, :, None, :]
        )
        a_cos = (
            -sin_t[:, None, :, :] * w_sin.T[None, :, None, :]
            + cos_t[:, None, :, :] * w_cos.T[None, :, None, :]
        )
        a_sc = jnp.concatenate([a_sin, a_cos], axis=-1)
        sc_e = jnp.concatenate([sin_e, cos_e], axis=-1)
        rel_bias = (
            jnp.einsum("bhqk,bek->bhqe", a_sc, sc_e)
            + w_dt_lin[None, :, None, None] * (safe_dt[:, None, :, :] * inv_max_dt)
            + b_rel_bias_f
        )

        sc = jnp.einsum("bhqd,bhed->bhqe", qc.astype(jnp.float32), k.astype(jnp.float32)) * sc_f
        prox_bias = jnp.clip(
            -alpha_f[None, :, None, None] * jnp.log1p(safe_abs[:, None, :, :] / tau_f[None, :, None, None]),
            -12.0,
            0.0,
        )
        sc = jnp.where(safe_ok[:, None, :, :], sc + prox_bias + rel_bias, jnp.float32(-1e9))
        probs = jax.nn.softmax(sc, axis=-1)

        probs_v = probs.astype(v_dt)
        out_c = jnp.einsum("bhqe,bhed->bhqd", probs_v, v)

        s_p = jnp.einsum("bhqe,bek->bhqk", probs, sin_e)
        c_p = jnp.einsum("bhqe,bek->bhqk", probs, cos_e)
        e_p = jnp.einsum("bhqe,be->bhq", probs, e_rel_safe * inv_max_dt)
        sum_p = jnp.sum(probs, axis=-1)
        rel_sin_ctx = s_p * cos_t[:, None, :, :] - c_p * sin_t[:, None, :, :]
        rel_cos_ctx = c_p * cos_t[:, None, :, :] + s_p * sin_t[:, None, :, :]
        rel_dt_ctx = (e_p - sum_p * (t_rel[:, None, :] * inv_max_dt))[..., None]
        rel_ctx = jnp.concatenate([rel_sin_ctx, rel_cos_ctx, rel_dt_ctx], axis=-1).astype(w_dt)
        rel_v_out = jnp.einsum("bhqr,rhd->bhqd", rel_ctx, w_rel_v_3d).astype(v_dt)
        out_c = jnp.where(has_loc[:, None, :, :], out_c + rel_v_out, jnp.zeros_like(out_c))
        return out_c, has_loc[..., 0]

    if unroll:
        out_list = []
        has_list = []
        for ci in range(n_chunks):
            oc, hl = _one_chunk((q_c[ci], t_c[ci]))
            out_list.append(oc)
            has_list.append(hl)
        outs = jnp.stack(out_list, axis=0)
        has_locs = jnp.stack(has_list, axis=0)
    else:
        outs, has_locs = jax.lax.map(_one_chunk, (q_c, t_c))
    ctx = jnp.transpose(outs, (1, 2, 0, 3, 4)).reshape(b, h, t_tok, dh)
    has_loc_bt = jnp.transpose(has_locs, (1, 0, 2)).reshape(b, t_tok)
    return ctx, has_loc_bt


def _chunked_ecross_attn_partial_rope(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    t_tok_sec: jax.Array,
    ev_times: jax.Array,
    ev_mask_bool: jax.Array,
    alpha: jax.Array,
    tau: jax.Array,
    omega_rope: jax.Array,
    scale: float,
    *,
    chunk_q: int = V14V2_ECROSS_CHUNK_Q,
    max_dt_sec: float = V14V2_ECROSS_MAX_DT_SEC,
    unroll: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Shift-invariant FP32 partial continuous-time RoPE chunked local-band cross-attention."""
    b, h, t_tok, dh = q.shape
    e_len = int(k.shape[2])
    n_rot = int(omega_rope.shape[0])
    r2 = 2 * n_rot
    if r2 > dh:
        raise ValueError(f"partial_rope requires 2*n_rot_pairs ({r2}) <= head_dim ({dh})")
    eff_cq = math.gcd(int(t_tok), max(1, int(chunk_q)))
    n_chunks = int(t_tok) // eff_cq
    max_dt_f = jnp.float32(max_dt_sec)
    sc_f = jnp.float32(scale)
    ev_idx = jnp.arange(e_len, dtype=jnp.int32)[None, None, :]
    q_c = jnp.transpose(q.reshape(b, h, n_chunks, eff_cq, dh), (2, 0, 1, 3, 4))
    t_bt = jnp.broadcast_to(t_tok_sec[None, :], (b, int(t_tok))) if t_tok_sec.ndim == 1 else t_tok_sec
    t_c = jnp.transpose(t_bt.reshape(b, n_chunks, eff_cq), (1, 0, 2))
    v_dt = v.dtype
    omega_f = omega_rope.astype(jnp.float32)
    ev_times_f = ev_times.astype(jnp.float32)
    k_f = k.astype(jnp.float32)
    alpha_f = alpha.astype(jnp.float32)
    tau_f = tau.astype(jnp.float32)

    def _one_chunk(inp: Tuple[jax.Array, jax.Array]) -> Tuple[jax.Array, jax.Array]:
        qc, tc = inp
        tc_f = tc.astype(jnp.float32)
        qc_f = qc.astype(jnp.float32)
        t_anchor = jnp.float32(0.5) * (tc_f[:, :1] + tc_f[:, -1:])
        t_rel = tc_f - t_anchor
        e_rel = ev_times_f - t_anchor
        dt_signed = e_rel[:, None, :] - t_rel[:, :, None]
        abs_dt = jnp.abs(dt_signed)
        loc_ok = ev_mask_bool[:, None, :] & (abs_dt <= max_dt_f)
        has_loc = jnp.any(loc_ok, axis=-1, keepdims=True)
        safe_ok = jnp.where(has_loc, loc_ok, ev_idx == 0)
        safe_abs = jnp.where(loc_ok, abs_dt, jnp.float32(0.0))

        chunk_span = jnp.max(t_rel, axis=-1, keepdims=True) - jnp.min(t_rel, axis=-1, keepdims=True)
        e_trig_ok = ev_mask_bool & (jnp.abs(e_rel) <= (max_dt_f + chunk_span + jnp.float32(1.0)))
        e_rel_safe = jnp.where(e_trig_ok, e_rel, jnp.float32(0.0))

        ang_q = t_rel[:, None, :, None] * omega_f[None, None, None, :]
        ang_k = e_rel_safe[:, None, :, None] * omega_f[None, None, None, :]
        cos_q, sin_q = jnp.cos(ang_q), jnp.sin(ang_q)
        cos_k, sin_k = jnp.cos(ang_k), jnp.sin(ang_k)

        q_even, q_odd = qc_f[..., 0:r2:2], qc_f[..., 1:r2:2]
        qr_even = q_even * cos_q - q_odd * sin_q
        qr_odd = q_even * sin_q + q_odd * cos_q

        k_even, k_odd = k_f[..., 0:r2:2], k_f[..., 1:r2:2]
        kr_even = k_even * cos_k - k_odd * sin_k
        kr_odd = k_even * sin_k + k_odd * cos_k

        sc = jnp.einsum("bhqr,bher->bhqe", qr_even, kr_even) + jnp.einsum("bhqr,bher->bhqe", qr_odd, kr_odd)
        if r2 < dh:
            sc = sc + jnp.einsum("bhqu,bheu->bhqe", qc_f[..., r2:], k_f[..., r2:])
        sc = sc * sc_f
        prox_bias = jnp.clip(
            -alpha_f[None, :, None, None] * jnp.log1p(safe_abs[:, None, :, :] / tau_f[None, :, None, None]),
            -12.0,
            0.0,
        )
        sc = jnp.where(safe_ok[:, None, :, :], sc + prox_bias, jnp.float32(-1e9))
        probs = jax.nn.softmax(sc, axis=-1)
        out_c = jnp.einsum("bhqe,bhed->bhqd", probs.astype(v_dt), v)
        out_c = jnp.where(has_loc[:, None, :, :], out_c, jnp.zeros_like(out_c))
        return out_c, has_loc[..., 0]

    if unroll:
        out_list = []
        has_list = []
        for ci in range(n_chunks):
            oc, hl = _one_chunk((q_c[ci], t_c[ci]))
            out_list.append(oc)
            has_list.append(hl)
        outs = jnp.stack(out_list, axis=0)
        has_locs = jnp.stack(has_list, axis=0)
    else:
        outs, has_locs = jax.lax.map(_one_chunk, (q_c, t_c))
    ctx = jnp.transpose(outs, (1, 2, 0, 3, 4)).reshape(b, h, t_tok, dh)
    has_loc_bt = jnp.transpose(has_locs, (1, 0, 2)).reshape(b, t_tok)
    return ctx, has_loc_bt


class RoPETransformerBlockV14(nnx.Module):
    """Pre-LN RoPE Transformer block matching `p7_s4_w7_2_long_horizon_m1_v14.RoPETransformerBlockV14`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 4,
        dropout_rate: float = V14V2_DROPOUT_RATE,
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
        self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=None)

        self.norm2 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff1 = nnx.Linear(
            self.d_model, self.d_model * int(ffn_mult), use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
        )
        self.ff2 = nnx.Linear(
            self.d_model * int(ffn_mult), self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
        )
        self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=None)

    def __call__(
        self,
        x: jax.Array,
        mask_bool: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        mscale: Optional[jax.Array] = None,
        *,
        deterministic: bool = True,
        export_mode: bool = False,
        export_q_chunk: int = 512,
    ) -> jax.Array:
        if not deterministic:
            raise ValueError(
                "RoPETransformerBlockV14 in model1_long_nnx.py is inference/export-only; "
                "use scorer/m2/v12/train_model1_long.py for training."
            )
        b, t, _ = x.shape
        dt = x.dtype
        h1 = self.norm1(x).astype(dt)
        qkv = self.qkv(h1).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = _apply_rope_btnh_f32(qkv[:, :, 0], cos, sin)
        k = _apply_rope_btnh_f32(qkv[:, :, 1], cos, sin)
        if mscale is not None:
            q = q * mscale.astype(jnp.float32)[:, None, None, None]
        v = qkv[:, :, 2]

        if export_mode:
            ctx = _unrolled_chunked_sdpa_btnh(q, k, v, mask_bool, self.scale, q_chunk=export_q_chunk)
        else:
            seq_lens = jnp.maximum(1, jnp.sum(mask_bool.astype(jnp.int32), axis=1))
            ctx = jax.nn.dot_product_attention(
                q,
                k,
                v.astype(jnp.float32),
                scale=float(self.scale),
                query_seq_lengths=seq_lens,
                key_value_seq_lengths=seq_lens,
                implementation="xla",
            ).astype(dt)

        ctx = jnp.where(mask_bool[:, :, None, None], ctx, jnp.zeros_like(ctx)).reshape(b, t, self.d_model)
        x = x + self.proj(ctx)
        h2 = self.norm2(x).astype(dt)
        ff_delta = self.ff2(jax.nn.gelu(self.ff1(h2)))
        return x + ff_delta


class EventToFrameCrossBlockV14v2(nnx.Module):
    """Shift-invariant gated chunked local-band event-to-frame cross-attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout_rate: float = V14V2_DROPOUT_RATE,
        attn_drop_rate: float = V14V2_ECROSS_ATTN_DROP_RATE,
        pos_dim: int = 64,
        compute_dtype: Any = None,
        *,
        gate_init: float = -2.0,
        tau_min_sec: float = 0.02,
        tau_max_sec: float = 8.5,
        tau_init_min_sec: float = 0.03,
        tau_init_max_sec: float = 2.5,
        chunk_q: int = V14V2_ECROSS_CHUNK_Q,
        max_dt_sec: float = V14V2_ECROSS_MAX_DT_SEC,
        ecross_mode: str = "rel_bias",
        rngs: nnx.Rngs,
    ) -> None:
        em_str = str(ecross_mode)
        if em_str not in ECROSS_MODE_CHOICES:
            raise ValueError(f"Unsupported ecross_mode {em_str!r}; expected one of {ECROSS_MODE_CHOICES}")
        self.ecross_mode = em_str
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.tau_min_sec = float(tau_min_sec)
        self.tau_max_sec = float(tau_max_sec)
        self.chunk_q = int(chunk_q)
        self.max_dt_sec = float(max_dt_sec)
        self.attn_drop_rate = float(attn_drop_rate)
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        half_p = max(1, (int(pos_dim) - 1) // 2)
        self.rel_dim = 2 * half_p + 1
        log_p = np.linspace(math.log(0.25), math.log(max(1.0, 2.0 * float(max_dt_sec))), half_p, dtype=np.float64)
        self._omega_rel_vals = tuple(float((2.0 * math.pi) / math.exp(v)) for v in log_p)

        n_pairs = max(1, self.head_dim // 2)
        self.n_rot_pairs = max(1, (n_pairs * 4) // 5)
        log_p_rope = np.linspace(
            math.log(V14V2_ROPE_ECROSS_MIN_PERIOD_SEC),
            math.log(V14V2_ROPE_ECROSS_MAX_PERIOD_SEC),
            self.n_rot_pairs,
            dtype=np.float64,
        )
        self._rope_omega_vals = tuple(float((2.0 * math.pi) / math.exp(v)) for v in log_p_rope)

        self.norm_q = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.norm_kv = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.kv_proj = nnx.Linear(self.d_model, 2 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)

        small_init = nnx.initializers.normal(stddev=0.01)
        if self.ecross_mode == "rel_bias":
            self.rel_bias_proj = nnx.Linear(
                self.rel_dim, self.num_heads, use_bias=True, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
            self.rel_v_proj = nnx.Linear(
                self.rel_dim, self.d_model, use_bias=False, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
            )
        else:
            self.rel_bias_proj = None
            self.rel_v_proj = None
        self.proj = nnx.Linear(
            self.d_model, self.d_model, use_bias=True, kernel_init=small_init, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs
        )
        self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=None)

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
        self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=None)

    def __call__(
        self,
        q_in: jax.Array,
        kv_in: jax.Array,
        ev_mask_bool: jax.Array,
        t_tok_sec: jax.Array,
        ev_times: jax.Array,
        *,
        deterministic: bool = True,
        export_mode: bool = False,
        export_q_chunk: int = 512,
    ) -> jax.Array:
        if not deterministic:
            raise ValueError(
                "EventToFrameCrossBlockV14v2 in model1_long_nnx.py is inference/export-only; "
                "use scorer/m2/v12/train_model1_long.py for training."
            )
        b, t, _ = q_in.shape
        e = kv_in.shape[1]
        dt = q_in.dtype

        q_lin = self.q_proj(self.norm_q(q_in).astype(dt))
        q = jnp.transpose(q_lin.reshape(b, t, self.num_heads, self.head_dim), (0, 2, 1, 3))
        kv_lin = self.kv_proj(self.norm_kv(kv_in).astype(dt))
        k_lin, v_lin = kv_lin[..., : self.d_model], kv_lin[..., self.d_model :]
        k = jnp.transpose(k_lin.reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v_lin.reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))

        alpha = jax.nn.softplus(self.prox_log_alpha[...].astype(jnp.float32))
        tau = jnp.exp(jnp.clip(self.prox_log_tau[...].astype(jnp.float32), math.log(self.tau_min_sec), math.log(self.tau_max_sec)))
        cq = math.gcd(int(t), max(1, int(export_q_chunk))) if export_mode else self.chunk_q

        if self.ecross_mode == "partial_rope":
            ctx_bh, has_loc = _chunked_ecross_attn_partial_rope(
                q, k, v, t_tok_sec, ev_times, ev_mask_bool, alpha, tau,
                jnp.asarray(self._rope_omega_vals, dtype=jnp.float32),
                self.scale,
                chunk_q=cq, max_dt_sec=self.max_dt_sec, unroll=export_mode,
            )
        else:
            ctx_bh, has_loc = _chunked_ecross_attn_v2(
                q, k, v, t_tok_sec, ev_times, ev_mask_bool, alpha, tau,
                jnp.asarray(self._omega_rel_vals, dtype=jnp.float32),
                self.rel_bias_proj.kernel[...].astype(dt),
                self.rel_bias_proj.bias[...].astype(dt),
                self.rel_v_proj.kernel[...].astype(dt),
                self.scale,
                chunk_q=cq, max_dt_sec=self.max_dt_sec, unroll=export_mode,
            )

        ctx = jnp.transpose(ctx_bh, (0, 2, 1, 3)).reshape(b, t, self.d_model)
        attn_delta = self.proj(ctx)
        x = q_in + attn_delta
        h2 = self.norm2(x).astype(dt)
        ff_delta = self.ff2(jax.nn.gelu(self.ff1(h2)))
        g = jax.nn.sigmoid(self.gate[...].astype(jnp.float32)).astype(dt)[None, None, :]
        delta = g * (attn_delta + ff_delta)
        return jnp.where(has_loc[:, :, None], delta, jnp.zeros_like(delta))


@dataclass(frozen=True)
class LongHorizonM1V14v2Config:
    model_size: str = "large"
    window_frames: int = V14V2_WINDOW_FRAMES
    input_dim: int = M1_INPUT_DIM_V13
    skip_dim: int = 96
    d_model: int = 320
    num_heads: int = 8
    num_layers: int = 10
    ffn_mult: int = 4
    dropout_rate: float = V14V2_DROPOUT_RATE
    main_drop_path_max: float = V14V2_MAIN_DROP_PATH_MAX
    event_drop_path_max: float = V14V2_EVENT_DROP_PATH_MAX
    ecross_attn_drop_rate: float = V14V2_ECROSS_ATTN_DROP_RATE
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    cross_pos_dim: int = 64
    event_tokens: int = V14V2_EVENT_TOKENS
    event_dim: int = M1_EVENT_DIM
    event_layers: int = 6
    event_ffn_mult: int = 3
    cluster_gap_sec: float = M1_CLUSTER_GAP_SEC
    num_ibi_bins: int = NUM_IBI_BINS_55
    gate_init: float = -2.0
    tau_min_sec: float = 0.02
    tau_max_sec: float = 8.5
    tau_init_min_sec: float = 0.03
    tau_init_max_sec: float = 2.5
    ecross_chunk_q: int = V14V2_ECROSS_CHUNK_Q
    ecross_max_dt_sec: float = V14V2_ECROSS_MAX_DT_SEC
    ecross_mode: str = "rel_bias"
    use_remat: bool = False


class LongHorizonM1V14v2(nnx.Module):
    """Production `LongHorizonM1V14v2` (`W7-3c1`) supporting `XS/S/M/L` Core ML export."""

    def __init__(
        self,
        config: LongHorizonM1V14v2Config = LongHorizonM1V14v2Config(),
        *,
        rngs: nnx.Rngs,
        rope_extrap: str = "yarn",
        export_mode: bool = False,
        export_q_chunk: int = 512,
    ) -> None:
        if int(config.window_frames) % M1_STRIDE != 0:
            raise ValueError(f"window_frames ({config.window_frames}) must be divisible by M1_STRIDE ({M1_STRIDE})")
        if int(config.d_model) % int(config.num_heads) != 0:
            raise ValueError(f"d_model ({config.d_model}) must be divisible by num_heads ({config.num_heads})")
        self.config = config
        self.rope_extrap = str(rope_extrap)
        self.export_mode = bool(export_mode)
        self.export_q_chunk = int(export_q_chunk)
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

        self.stem_skip = nnx.Conv(
            in_features=int(config.input_dim), out_features=s, kernel_size=(5,), strides=(1,),
            padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs,
        )
        self.stem_skip_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.down1 = nnx.Conv(s, d, kernel_size=(5,), strides=(M1_STRIDE,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down1_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2 = nnx.Conv(d, d, kernel_size=(3,), strides=(1,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        main_dp = np.linspace(0.0, float(config.main_drop_path_max), n_layers) if n_layers > 1 else np.zeros((1,))
        self.blocks = nnx.List(
            [
                RoPETransformerBlockV14(
                    d_model=d, num_heads=config.num_heads, ffn_mult=config.ffn_mult,
                    dropout_rate=config.dropout_rate, drop_path_rate=float(main_dp[bi]),
                    compute_dtype=cdtype, rngs=rngs,
                )
                for bi in range(n_layers)
            ]
        )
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
        self.ev_blocks = nnx.List(
            [
                RoPETransformerBlockV14(
                    d_model=d, num_heads=config.num_heads, ffn_mult=config.event_ffn_mult,
                    dropout_rate=config.dropout_rate, drop_path_rate=float(ev_dp[ei]),
                    compute_dtype=cdtype, rngs=rngs,
                )
                for ei in range(e_layers)
            ]
        )
        self.ev_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        self.ev_beat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_db_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_ibi_head = nnx.Linear(d, int(config.num_ibi_bins), dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_phase_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        self.ev_cross_1 = EventToFrameCrossBlockV14v2(
            d_model=d, num_heads=config.num_heads, ffn_mult=2,
            dropout_rate=config.dropout_rate, attn_drop_rate=config.ecross_attn_drop_rate,
            pos_dim=config.cross_pos_dim, compute_dtype=cdtype, gate_init=config.gate_init,
            tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
            tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
            chunk_q=config.ecross_chunk_q, max_dt_sec=config.ecross_max_dt_sec,
            ecross_mode=config.ecross_mode, rngs=rngs,
        )
        self.ev_cross_top = EventToFrameCrossBlockV14v2(
            d_model=d, num_heads=config.num_heads, ffn_mult=2,
            dropout_rate=config.dropout_rate, attn_drop_rate=config.ecross_attn_drop_rate,
            pos_dim=config.cross_pos_dim, compute_dtype=cdtype, gate_init=config.gate_init,
            tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
            tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
            chunk_q=config.ecross_chunk_q, max_dt_sec=config.ecross_max_dt_sec,
            ecross_mode=config.ecross_mode, rngs=rngs,
        )

    def _encode_stem(self, x: jax.Array, mask_f: jax.Array) -> Tuple[jax.Array, jax.Array]:
        b, t, _ = x.shape
        t_tok = t // M1_STRIDE
        x_dt = x.dtype
        tok_mask_f = jnp.max(mask_f.reshape(b, t_tok, M1_STRIDE), axis=-1)
        skip = jax.nn.gelu(self.stem_skip_norm(self.stem_skip(x)).astype(x_dt)) * mask_f[:, :, None]
        h = jax.nn.gelu(self.down1_norm(self.down1(skip)).astype(x_dt)) * tok_mask_f[:, :, None]
        h = jax.nn.gelu(self.down2_norm(self.down2(h)).astype(x_dt)) * tok_mask_f[:, :, None]
        return skip, h

    def __call__(
        self,
        x: jax.Array,
        valid_mask: jax.Array,
        ev_feats: jax.Array,
        ev_times: jax.Array,
        ev_mask: jax.Array,
        *,
        deterministic: bool = True,
        rope_extrap: Optional[str] = None,
        export_mode: Optional[bool] = None,
        export_q_chunk: Optional[int] = None,
    ) -> Dict[str, jax.Array]:
        if not deterministic:
            raise ValueError(
                "LongHorizonM1V14v2 in model1_long_nnx.py is inference/export-only; "
                "use scorer/m2/v12/train_model1_long.py for training."
            )
        use_export = self.export_mode if export_mode is None else bool(export_mode)
        q_chunk = self.export_q_chunk if export_q_chunk is None else int(export_q_chunk)
        mode = self.rope_extrap if rope_extrap is None else str(rope_extrap)

        b, t, _ = x.shape
        if (int(t) % M1_STRIDE) != 0:
            raise ValueError(f"Runtime sequence length T={t} must be divisible by M1_STRIDE={M1_STRIDE}")
        t_tok = int(t) // M1_STRIDE
        x_dt = x.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(x_dt)
        x = jnp.where(mask_b[:, :, None], x, jnp.zeros_like(x))

        skip, h = self._encode_stem(x, mask_f)

        tok_mask = jnp.max(mask_f.reshape(b, t_tok, M1_STRIDE), axis=-1) > 0.5
        has_any_t = jnp.any(tok_mask, axis=1, keepdims=True)
        tok0_safe = jnp.where(has_any_t, tok_mask[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        tok_mask_safe = jnp.concatenate([tok0_safe, tok_mask[:, 1:]], axis=1)

        e_len = int(ev_feats.shape[1])
        ev_bool = ev_mask > 0.5
        has_any_ev = jnp.any(ev_bool, axis=1, keepdims=True)
        ev0_safe = jnp.where(has_any_ev, ev_bool[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        ev_mask_safe = jnp.concatenate([ev0_safe, ev_bool[:, 1:]], axis=1)

        ev_clean = jnp.where(ev_bool[:, :, None], ev_feats.astype(x_dt), jnp.zeros((b, e_len, self.config.event_dim), dtype=x_dt))
        eh = self.ev_proj_norm(jax.nn.gelu(self.ev_proj(ev_clean))).astype(x_dt)
        eh = jnp.where(ev_bool[:, :, None], eh, jnp.zeros_like(eh))

        head_dim = int(self.config.d_model) // int(self.config.num_heads)
        ev_seq_lens = jnp.maximum(1, jnp.sum(ev_mask_safe.astype(jnp.int32), axis=1))
        ev_cos, ev_sin, ev_mscale = precompute_rope_cos_sin_v14_traced(
            e_len, head_dim, ev_seq_lens,
            base_theta=self.config.base_rope_theta,
            train_len=self.train_event_tokens,
            mode=mode,
        )
        for eblk in self.ev_blocks:
            eh = eblk(
                eh, ev_mask_safe, ev_cos, ev_sin, ev_mscale,
                deterministic=True, export_mode=use_export, export_q_chunk=q_chunk,
            )
        ev_tok = jnp.where(ev_bool[:, :, None], self.ev_norm(eh).astype(x_dt), jnp.zeros_like(eh))

        t_tok_sec = (jnp.arange(t_tok, dtype=jnp.float32) + 0.5) * jnp.float32(FRAME_HOP_SEC * M1_STRIDE)
        ev_times_clean = jnp.where(ev_bool, ev_times.astype(jnp.float32), jnp.zeros((b, e_len), dtype=jnp.float32))

        tok_seq_lens = jnp.maximum(1, jnp.sum(tok_mask_safe.astype(jnp.int32), axis=1))
        cos, sin, mscale = precompute_rope_cos_sin_v14_traced(
            t_tok, head_dim, tok_seq_lens,
            base_theta=self.config.base_rope_theta,
            train_len=self.train_num_tokens,
            mode=mode,
        )
        for bi, block in enumerate(self.blocks):
            h = block(
                h, tok_mask_safe, cos, sin, mscale,
                deterministic=True, export_mode=use_export, export_q_chunk=q_chunk,
            )
            if bi == self.ev_cross_1_idx:
                delta1 = self.ev_cross_1(
                    h, ev_tok, ev_bool, t_tok_sec, ev_times_clean,
                    deterministic=True, export_mode=use_export, export_q_chunk=q_chunk,
                )
                h = h + jnp.where(has_any_ev[:, :, None], delta1, jnp.zeros_like(delta1))

        h_tok = self.tok_norm(h).astype(x_dt)
        h_tok_masked = h_tok * tok_mask.astype(x_dt)[:, :, None]

        delta_top = self.ev_cross_top(
            h, ev_tok, ev_bool, t_tok_sec, ev_times_clean,
            deterministic=True, export_mode=use_export, export_q_chunk=q_chunk,
        )
        h_beat = h + jnp.where(has_any_ev[:, :, None], delta_top, jnp.zeros_like(delta_top))
        h_beat_tok = self.beat_tok_norm(h_beat).astype(x_dt)

        up = self.up_proj(h_beat_tok).reshape(b, t, int(self.config.skip_dim))
        fused = jax.nn.gelu(self.fuse_mlp(self.fuse_norm(up + skip).astype(x_dt)))
        fused = fused * mask_f[:, :, None]

        canonical: Dict[str, jax.Array] = {
            "event_logits": self.event_head(fused),
            "grouping_logits": self.grouping_head(h_tok_masked),
            "ibi_logits": self.ibi_head(fused),
            "phase_sc": jnp.tanh(self.phase_head(fused)),
            "subbeat_logits": self.subbeat_head(fused)[..., 0],
            "subframe": 0.5 * jnp.tanh(self.subframe_head(fused)[..., 0]),
            "ts_change_logits": self.ts_change_head(h_tok_masked)[..., 0],
            "written_ts_logits": self.written_ts_head(h_tok_masked),
        }
        if use_export:
            return canonical

        canonical.update(
            {
                "rubato_sigma": jax.nn.softplus(self.rubato_sigma_head(fused)[..., 0].astype(jnp.float32)),
                "delta_log_ibi": jnp.float32(1.5) * jnp.tanh(self.delta_log_ibi_head(fused)[..., 0].astype(jnp.float32)),
                "ev_beat_logits": self.ev_beat_head(ev_tok)[..., 0],
                "ev_db_logits": self.ev_db_head(ev_tok)[..., 0],
                "ev_ibi_logits": self.ev_ibi_head(ev_tok),
                "ev_phase_sc": jnp.tanh(self.ev_phase_head(ev_tok)),
            }
        )
        return canonical


def save_model1_long_checkpoint(
    path: Path | str,
    model: LongHorizonM1V14v2,
    config: LongHorizonM1V14v2Config,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), nnx.to_pure_dict(params))
    cfg_d = asdict(config)
    cfg_d["compute_dtype"] = "float32"
    ext = dict(extra or {})
    ext["model_size"] = str(config.model_size)
    ext["config"] = dict(cfg_d)
    ext.setdefault("rope_extrap", str(model.rope_extrap))
    payload = {
        "arch": CHECKPOINT_ARCH_V14V2,
        "config": cfg_d,
        "params": params_np,
        "extra": ext,
    }
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(payload, fh)
    tmp.replace(p)


def load_model1_long_checkpoint(
    path: Path | str,
    *,
    export_mode: bool = False,
    export_q_chunk: int = 512,
    rope_extrap: Optional[str] = None,
) -> Tuple[LongHorizonM1V14v2, Dict[str, Any]]:
    payload = pickle.loads(Path(path).read_bytes())
    if payload.get("arch") != CHECKPOINT_ARCH_V14V2:
        raise ValueError(
            f"Checkpoint arch mismatch for {path}: expected {CHECKPOINT_ARCH_V14V2!r}, got {payload.get('arch')!r}"
        )
    raw_cfg = {k: v for k, v in payload["config"].items() if k in LongHorizonM1V14v2Config.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = LongHorizonM1V14v2Config(**raw_cfg)
    extra = dict(payload.get("extra", {}) or {})
    eff_rope = str(rope_extrap if rope_extrap is not None else extra.get("rope_extrap", "yarn"))
    model = LongHorizonM1V14v2(
        cfg,
        rngs=nnx.Rngs(0),
        rope_extrap=eff_rope,
        export_mode=export_mode,
        export_q_chunk=export_q_chunk,
    )
    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    return nnx.merge(gdef, params, rest), extra

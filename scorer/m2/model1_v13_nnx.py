"""Production Flax NNX port of `DualDomainBeatTrackerNNXV13` (26.06M, 55-bin IBI).

Matches `p7_s4_w6_2_m1_v13.DualDomainBeatTrackerNNXV13` parameter-for-parameter and numerically
to `< 1e-5`, with `export_mode=True` emitting strictly the 8 canonical StableHLO / Core ML heads
and explicit FP32 guards around event-time subtraction, trig PE, proximity bias, mask, and softmax.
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

from .model1_nnx import (
    apply_rotate_half_rope,
    precompute_rope_cos_sin,
    precompute_sinusoidal_time_pe,
    resolve_jnp_dtype,
)
from .vocab import (
    FRAME_HOP_SEC,
    M1_CLUSTER_GAP_SEC,
    M1_EVENT_DIM,
    M1_EVENT_TOKENS_V13,
    M1_GLOBAL_DIM_V13,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM_V13,
    M1_STRIDE,
    M1_WINDOW_FRAMES,
    NUM_EVENT_CLASSES,
    NUM_IBI_BINS_55,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)

CHECKPOINT_ARCH_V13: str = "DualDomainM1V13"

CANONICAL_M1_V13_OUTPUTS: Tuple[str, ...] = (
    "event_logits",
    "grouping_logits",
    "ibi_logits",
    "phase_sc",
    "subbeat_logits",
    "subframe",
    "ts_change_logits",
    "written_ts_logits",
)


class RoPETransformerBlockV13(nnx.Module):
    """Pre-LN RoPE Transformer block matching `p7_s4_w6_2_m1_v13.RoPETransformerBlockV13`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 4,
        dropout_rate: float = 0.15,
        compute_dtype: Any = None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        self.norm1 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.qkv = nnx.Linear(self.d_model, 3 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=None)

        self.norm2 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff1 = nnx.Linear(self.d_model, self.d_model * int(ffn_mult), use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff2 = nnx.Linear(self.d_model * int(ffn_mult), self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=None)

    def __call__(
        self,
        x: jax.Array,
        key_valid_mask: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        *,
        deterministic: bool = True,
        rngs: Optional[nnx.Rngs] = None,
    ) -> jax.Array:
        b, t, _ = x.shape
        dt = x.dtype
        h1 = self.norm1(x).astype(dt)
        qkv = self.qkv(h1).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = apply_rotate_half_rope(jnp.transpose(qkv[:, :, 0], (0, 2, 1, 3)), cos, sin)
        k = apply_rotate_half_rope(jnp.transpose(qkv[:, :, 1], (0, 2, 1, 3)), cos, sin)
        v = jnp.transpose(qkv[:, :, 2], (0, 2, 1, 3))

        scores = jnp.einsum("bhtd,bhsd->bhts", q, k) * jnp.asarray(self.scale, dtype=dt)
        scores = jnp.where(key_valid_mask[:, None, None, :], scores, jnp.asarray(-1e4, dtype=scores.dtype))
        probs = self.attn_drop(jax.nn.softmax(scores, axis=-1), deterministic=deterministic, rngs=rngs)
        ctx = jnp.transpose(jnp.einsum("bhts,bhsd->bhtd", probs, v), (0, 2, 1, 3)).reshape(b, t, self.d_model)
        x = x + self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)

        h2 = self.norm2(x).astype(dt)
        ff = self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs))
        return x + self.ff_drop(ff, deterministic=deterministic, rngs=rngs)


class GlobalCrossBlockV13(nnx.Module):
    """Position-aware global cross-attention block matching `p7_s4_w6_2_m1_v13.GlobalCrossBlockV13`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout_rate: float = 0.15,
        pos_dim: int = 64,
        compute_dtype: Any = None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        self.norm_q = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.norm_kv = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.kv_proj = nnx.Linear(self.d_model, 2 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_pos_proj = nnx.Linear(pos_dim, self.d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.k_pos_proj = nnx.Linear(pos_dim, self.d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.attn_drop = nnx.Dropout(float(dropout_rate), rngs=None)

        self.norm2 = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff1 = nnx.Linear(self.d_model, self.d_model * int(ffn_mult), use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff2 = nnx.Linear(self.d_model * int(ffn_mult), self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff_drop = nnx.Dropout(float(dropout_rate), rngs=None)

    def __call__(
        self,
        q_in: jax.Array,
        kv_in: jax.Array,
        kv_valid_mask: jax.Array,
        q_pos: jax.Array,
        k_pos: jax.Array,
        *,
        deterministic: bool = True,
        rngs: Optional[nnx.Rngs] = None,
    ) -> jax.Array:
        b, t, _ = q_in.shape
        g = kv_in.shape[1]
        dt = q_in.dtype

        q_lin = self.q_proj(self.norm_q(q_in).astype(dt)) + self.q_pos_proj(q_pos.astype(dt))
        q = jnp.transpose(q_lin.reshape(b, t, self.num_heads, self.head_dim), (0, 2, 1, 3))

        kv_lin = self.kv_proj(self.norm_kv(kv_in).astype(dt))
        k_lin = kv_lin[..., : self.d_model] + self.k_pos_proj(k_pos.astype(dt))
        v_lin = kv_lin[..., self.d_model :]
        k = jnp.transpose(k_lin.reshape(b, g, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v_lin.reshape(b, g, self.num_heads, self.head_dim), (0, 2, 1, 3))

        scores = jnp.einsum("bhtd,bhgd->bhtg", q, k) * jnp.asarray(self.scale, dtype=dt)
        scores = jnp.where(kv_valid_mask[:, None, None, :], scores, jnp.asarray(-1e4, dtype=scores.dtype))
        probs = self.attn_drop(jax.nn.softmax(scores, axis=-1), deterministic=deterministic, rngs=rngs)
        ctx = jnp.transpose(jnp.einsum("bhtg,bhgd->bhtd", probs, v), (0, 2, 1, 3)).reshape(b, t, self.d_model)
        x = q_in + self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)

        h2 = self.norm2(x).astype(dt)
        ff = self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs))
        return x + self.ff_drop(ff, deterministic=deterministic, rngs=rngs)


class EventToFrameCrossBlockV13(nnx.Module):
    """Gated multi-scale cross-attention with FP32 proximity bias, mask, and softmax."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout_rate: float = 0.15,
        pos_dim: int = 64,
        compute_dtype: Any = None,
        *,
        gate_init: float = -2.0,
        tau_min_sec: float = 0.02,
        tau_max_sec: float = 8.5,
        tau_init_min_sec: float = 0.03,
        tau_init_max_sec: float = 2.5,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.tau_min_sec = float(tau_min_sec)
        self.tau_max_sec = float(tau_max_sec)
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        self.norm_q = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.norm_kv = nnx.LayerNorm(self.d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.kv_proj = nnx.Linear(self.d_model, 2 * self.d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_pos_proj = nnx.Linear(pos_dim, self.d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.k_pos_proj = nnx.Linear(pos_dim, self.d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        small_init = nnx.initializers.normal(stddev=0.01)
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
        kv_valid_mask: jax.Array,
        dt_sec: jax.Array,
        q_pos: jax.Array,
        k_pos: jax.Array,
        *,
        deterministic: bool = True,
        rngs: Optional[nnx.Rngs] = None,
    ) -> jax.Array:
        b, t, _ = q_in.shape
        e = kv_in.shape[1]
        dt = q_in.dtype

        q_lin = self.q_proj(self.norm_q(q_in).astype(dt)) + self.q_pos_proj(q_pos.astype(dt))
        q = jnp.transpose(q_lin.reshape(b, t, self.num_heads, self.head_dim), (0, 2, 1, 3))

        kv_lin = self.kv_proj(self.norm_kv(kv_in).astype(dt))
        k_lin = kv_lin[..., : self.d_model] + self.k_pos_proj(k_pos.astype(dt))
        v_lin = kv_lin[..., self.d_model :]
        k = jnp.transpose(k_lin.reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v_lin.reshape(b, e, self.num_heads, self.head_dim), (0, 2, 1, 3))

        # Strictly FP32 proximity bias, mask, and softmax.
        scores_f32 = jnp.einsum("bhtd,bhed->bhte", q.astype(jnp.float32), k.astype(jnp.float32)) * jnp.float32(self.scale)
        alpha = jax.nn.softplus(self.prox_log_alpha[...].astype(jnp.float32))
        tau = jnp.exp(jnp.clip(self.prox_log_tau[...].astype(jnp.float32), math.log(self.tau_min_sec), math.log(self.tau_max_sec)))
        dt_f32 = dt_sec.astype(jnp.float32)
        prox_bias = jnp.clip(-alpha[None, :, None, None] * jnp.log1p(dt_f32[:, None, :, :] / tau[None, :, None, None]), -12.0, 0.0)
        scores_f32 = jnp.where(kv_valid_mask[:, None, None, :], scores_f32 + prox_bias, jnp.float32(-1e9))
        probs = self.attn_drop(jax.nn.softmax(scores_f32, axis=-1).astype(dt), deterministic=deterministic, rngs=rngs)

        ctx = jnp.transpose(jnp.einsum("bhte,bhed->bhtd", probs, v), (0, 2, 1, 3)).reshape(b, t, self.d_model)
        attn_delta = self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)
        x = q_in + attn_delta

        h2 = self.norm2(x).astype(dt)
        ff_delta = self.ff_drop(
            self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs)),
            deterministic=deterministic,
            rngs=rngs,
        )
        g = jax.nn.sigmoid(self.gate[...].astype(jnp.float32)).astype(dt)[None, None, :]
        return g * (attn_delta + ff_delta)


@dataclass(frozen=True)
class DualDomainV13Config:
    window_frames: int = M1_WINDOW_FRAMES
    input_dim: int = M1_INPUT_DIM_V13
    skip_dim: int = 96
    d_model: int = 320
    num_heads: int = 8
    num_layers: int = 10
    ffn_mult: int = 4
    dropout_rate: float = 0.15
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    global_tokens: int = M1_GLOBAL_TOKENS
    global_dim: int = M1_GLOBAL_DIM_V13
    cross_pos_dim: int = 64
    global_layers: int = 4
    event_tokens: int = M1_EVENT_TOKENS_V13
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
    use_remat: bool = False


class DualDomainBeatTrackerNNXV13(nnx.Module):
    """Production M1 v13 Dual-Domain 55-bin beat/downbeat/IBI/metre tracker."""

    def __init__(self, config: DualDomainV13Config = DualDomainV13Config(), *, rngs: nnx.Rngs, export_mode: bool = False) -> None:
        if config.window_frames % M1_STRIDE != 0:
            raise ValueError(f"window_frames ({config.window_frames}) must be divisible by M1_STRIDE ({M1_STRIDE})")
        if config.d_model % config.num_heads != 0:
            raise ValueError(f"d_model ({config.d_model}) must be divisible by num_heads ({config.num_heads})")
        self.config = config
        self.export_mode = bool(export_mode)
        d = int(config.d_model)
        s = int(config.skip_dim)
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype
        self.num_tokens = int(config.window_frames) // M1_STRIDE
        self.ev_cross_1_idx = min(int(config.num_layers) - 1, max(1, int(config.num_layers) // 4))
        self.cross_mid_idx = max(0, int(config.num_layers) // 2 - 1)

        self.stem_skip = nnx.Conv(
            in_features=int(config.input_dim), out_features=s, kernel_size=(5,), strides=(1,),
            padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs,
        )
        self.stem_skip_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.down1 = nnx.Conv(s, d, kernel_size=(5,), strides=(M1_STRIDE,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down1_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2 = nnx.Conv(d, d, kernel_size=(3,), strides=(1,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        self.blocks = nnx.List(
            [
                RoPETransformerBlockV13(
                    d_model=d, num_heads=config.num_heads, ffn_mult=config.ffn_mult,
                    dropout_rate=config.dropout_rate, compute_dtype=cdtype, rngs=rngs,
                )
                for _ in range(int(config.num_layers))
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

        cos, sin = precompute_rope_cos_sin(self.num_tokens, d // config.num_heads, theta=config.base_rope_theta)
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

        if config.global_tokens > 0:
            self.global_proj = nnx.Linear(int(config.global_dim), d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.global_pos = nnx.Param(
                jax.random.normal(rngs.params(), (1, int(config.global_tokens), d), dtype=jnp.float32) * 0.02
            )
            self.global_blocks = nnx.List(
                [
                    RoPETransformerBlockV13(
                        d_model=d, num_heads=config.num_heads, ffn_mult=2,
                        dropout_rate=config.dropout_rate, compute_dtype=cdtype, rngs=rngs,
                    )
                    for _ in range(int(config.global_layers))
                ]
            )
            self.global_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            g_cos, g_sin = precompute_rope_cos_sin(int(config.global_tokens), d // config.num_heads, theta=config.base_rope_theta)
            self.global_rope_cos = nnx.Variable(g_cos)
            self.global_rope_sin = nnx.Variable(g_sin)

            t_local = ((jnp.arange(self.num_tokens, dtype=jnp.float32) + 0.5) - 0.5 * float(self.num_tokens)) * float(FRAME_HOP_SEC * M1_STRIDE)
            t_global = ((jnp.arange(int(config.global_tokens), dtype=jnp.float32) + 0.5) - 0.5 * float(config.global_tokens)) * float(FRAME_HOP_SEC * M1_GLOBAL_STRIDE)
            self.local_cross_pos = nnx.Variable(precompute_sinusoidal_time_pe(t_local, int(config.cross_pos_dim)))
            self.global_cross_pos = nnx.Variable(precompute_sinusoidal_time_pe(t_global, int(config.cross_pos_dim)))

            self.cross_mid = GlobalCrossBlockV13(
                d_model=d, num_heads=config.num_heads, ffn_mult=2,
                dropout_rate=config.dropout_rate, pos_dim=config.cross_pos_dim,
                compute_dtype=cdtype, rngs=rngs,
            )
            self.cross_top = GlobalCrossBlockV13(
                d_model=d, num_heads=config.num_heads, ffn_mult=2,
                dropout_rate=config.dropout_rate, pos_dim=config.cross_pos_dim,
                compute_dtype=cdtype, rngs=rngs,
            )

        self.ev_proj = nnx.Linear(int(config.event_dim), d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_proj_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_blocks = nnx.List(
            [
                RoPETransformerBlockV13(
                    d_model=d, num_heads=config.num_heads, ffn_mult=config.event_ffn_mult,
                    dropout_rate=config.dropout_rate, compute_dtype=cdtype, rngs=rngs,
                )
                for _ in range(int(config.event_layers))
            ]
        )
        self.ev_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        ev_cos, ev_sin = precompute_rope_cos_sin(int(config.event_tokens), d // config.num_heads, theta=config.base_rope_theta)
        self.ev_rope_cos = nnx.Variable(ev_cos)
        self.ev_rope_sin = nnx.Variable(ev_sin)

        self.ev_beat_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_db_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_ibi_head = nnx.Linear(d, int(config.num_ibi_bins), dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ev_phase_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        t_tok_sec = (jnp.arange(self.num_tokens, dtype=jnp.float32) + 0.5) * float(FRAME_HOP_SEC * M1_STRIDE)
        self.t_tok_sec = nnx.Variable(t_tok_sec)
        half_p = int(config.cross_pos_dim) // 2
        log_p = jnp.linspace(math.log(0.5), math.log(128.0), half_p, dtype=jnp.float32)
        self.ev_pe_omega = nnx.Variable((2.0 * jnp.pi) / jnp.exp(log_p))

        self.ev_cross_1 = EventToFrameCrossBlockV13(
            d_model=d, num_heads=config.num_heads, ffn_mult=2, dropout_rate=config.dropout_rate,
            pos_dim=config.cross_pos_dim, compute_dtype=cdtype, gate_init=config.gate_init,
            tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
            tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
            rngs=rngs,
        )
        self.ev_cross_top = EventToFrameCrossBlockV13(
            d_model=d, num_heads=config.num_heads, ffn_mult=2, dropout_rate=config.dropout_rate,
            pos_dim=config.cross_pos_dim, compute_dtype=cdtype, gate_init=config.gate_init,
            tau_min_sec=config.tau_min_sec, tau_max_sec=config.tau_max_sec,
            tau_init_min_sec=config.tau_init_min_sec, tau_init_max_sec=config.tau_init_max_sec,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        valid_mask: jax.Array,
        x_global: Optional[jax.Array] = None,
        global_mask: Optional[jax.Array] = None,
        ev_feats: Optional[jax.Array] = None,
        ev_times: Optional[jax.Array] = None,
        ev_mask: Optional[jax.Array] = None,
        *,
        deterministic: bool = True,
        rngs: Optional[nnx.Rngs] = None,
        export_mode: Optional[bool] = None,
    ) -> Dict[str, jax.Array]:
        use_export = self.export_mode if export_mode is None else bool(export_mode)
        b, t, _ = x.shape
        x_dt = x.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(x_dt)
        x = jnp.where(mask_b[:, :, None], x, jnp.zeros_like(x))

        skip = jax.nn.gelu(self.stem_skip_norm(self.stem_skip(x)).astype(x_dt))
        h = jax.nn.gelu(self.down1_norm(self.down1(skip)).astype(x_dt))
        h = jax.nn.gelu(self.down2_norm(self.down2(h)).astype(x_dt))

        tok_mask = jnp.max(mask_f.reshape(b, self.num_tokens, M1_STRIDE), axis=-1) > 0.5
        has_any_t = jnp.any(tok_mask, axis=1, keepdims=True)
        tok0_safe = jnp.where(has_any_t, tok_mask[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        tok_mask_safe = jnp.concatenate([tok0_safe, tok_mask[:, 1:]], axis=1)

        g_tok = None
        g_mask_safe = None
        has_any_g = None
        q_pos = None
        k_pos = None
        if self.config.global_tokens > 0:
            if x_global is None:
                x_global = jnp.zeros((b, self.config.global_tokens, self.config.global_dim), dtype=x_dt)
            if global_mask is None:
                global_mask = jnp.zeros((b, self.config.global_tokens), dtype=x_dt)
            g_bool = global_mask > 0.5
            has_any_g = jnp.any(g_bool, axis=1, keepdims=True)
            g0_safe = jnp.where(has_any_g, g_bool[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
            g_mask_safe = jnp.concatenate([g0_safe, g_bool[:, 1:]], axis=1)
            xg_clean = jnp.where(
                g_bool[:, :, None],
                x_global.astype(x_dt),
                jnp.zeros((b, self.config.global_tokens, self.config.global_dim), dtype=x_dt),
            )
            gh_raw = self.global_proj(xg_clean) + self.global_pos[...].astype(x_dt)
            gh = jnp.where(g_bool[:, :, None], gh_raw, jnp.zeros_like(gh_raw))
            g_cos = self.global_rope_cos[...]
            g_sin = self.global_rope_sin[...]
            for gblk in self.global_blocks:
                gh = gblk(gh, g_mask_safe, g_cos, g_sin, deterministic=deterministic, rngs=rngs)
            g_tok = self.global_norm(gh).astype(x_dt)
            q_pos = self.local_cross_pos[...]
            k_pos = self.global_cross_pos[...]

        e_len = int(self.config.event_tokens)
        if ev_feats is None:
            ev_feats = jnp.zeros((b, e_len, self.config.event_dim), dtype=x_dt)
        if ev_times is None:
            ev_times = jnp.zeros((b, e_len), dtype=jnp.float32)
        if ev_mask is None:
            ev_mask = jnp.zeros((b, e_len), dtype=x_dt)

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
        ev_cos = self.ev_rope_cos[...]
        ev_sin = self.ev_rope_sin[...]
        for eblk in self.ev_blocks:
            eh = eblk(eh, ev_mask_safe, ev_cos, ev_sin, deterministic=deterministic, rngs=rngs)
        ev_tok = jnp.where(ev_bool[:, :, None], self.ev_norm(eh).astype(x_dt), jnp.zeros_like(eh))

        # Strictly FP32 event-time subtraction & sinusoidal trig PE.
        t_tok_sec = self.t_tok_sec[...].astype(jnp.float32)
        ev_times_clean = jnp.where(ev_bool, ev_times.astype(jnp.float32), jnp.zeros((b, e_len), dtype=jnp.float32))
        dt_sec = jnp.abs(t_tok_sec[None, :, None] - ev_times_clean[:, None, :])
        half_win = jnp.float32(0.5 * float(self.config.window_frames) * FRAME_HOP_SEC)
        omega = self.ev_pe_omega[...].astype(jnp.float32)
        ang_q = (t_tok_sec - half_win)[:, None] * omega[None, :]
        ev_q_pos = jnp.broadcast_to(
            jnp.concatenate([jnp.sin(ang_q), jnp.cos(ang_q)], axis=-1)[None, :, :],
            (b, self.num_tokens, self.config.cross_pos_dim),
        )
        ang_k = (ev_times_clean - half_win)[:, :, None] * omega[None, None, :]
        ev_k_pos = jnp.where(
            ev_bool[:, :, None],
            jnp.concatenate([jnp.sin(ang_k), jnp.cos(ang_k)], axis=-1),
            jnp.float32(0.0),
        )

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for bi, block in enumerate(self.blocks):
            h = block(h, tok_mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)
            if bi == self.ev_cross_1_idx:
                delta1 = self.ev_cross_1(
                    h, ev_tok, ev_mask_safe, dt_sec, ev_q_pos, ev_k_pos, deterministic=deterministic, rngs=rngs
                )
                h = h + jnp.where(has_any_ev[:, :, None], delta1, jnp.zeros_like(delta1))
            if g_tok is not None and has_any_g is not None and bi == self.cross_mid_idx:
                h_cross = self.cross_mid(h, g_tok, g_mask_safe, q_pos, k_pos, deterministic=deterministic, rngs=rngs)
                h = jnp.where(has_any_g[:, :, None], h_cross, h)

        if g_tok is not None and has_any_g is not None:
            h_cross = self.cross_top(h, g_tok, g_mask_safe, q_pos, k_pos, deterministic=deterministic, rngs=rngs)
            h = jnp.where(has_any_g[:, :, None], h_cross, h)

        h_tok = self.tok_norm(h).astype(x_dt)
        h_tok_masked = h_tok * tok_mask.astype(x_dt)[:, :, None]

        delta_top = self.ev_cross_top(
            h, ev_tok, ev_mask_safe, dt_sec, ev_q_pos, ev_k_pos, deterministic=deterministic, rngs=rngs
        )
        h_beat = h + jnp.where(has_any_ev[:, :, None], delta_top, jnp.zeros_like(delta_top))
        h_beat_tok = self.beat_tok_norm(h_beat).astype(x_dt)

        up = self.up_proj(h_beat_tok).reshape(b, t, self.config.skip_dim)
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


def save_model1_v13_checkpoint(
    path: Path | str,
    model: DualDomainBeatTrackerNNXV13,
    config: DualDomainV13Config,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), nnx.to_pure_dict(params))
    cfg_d = asdict(config)
    cfg_d["compute_dtype"] = "float32"
    payload = {
        "arch": CHECKPOINT_ARCH_V13,
        "config": cfg_d,
        "params": params_np,
        "extra": dict(extra or {}),
    }
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(payload, fh)
    tmp.replace(p)


def load_model1_v13_checkpoint(
    path: Path | str,
    *,
    export_mode: bool = False,
) -> Tuple[DualDomainBeatTrackerNNXV13, Dict[str, Any]]:
    payload = pickle.loads(Path(path).read_bytes())
    if payload.get("arch") != CHECKPOINT_ARCH_V13:
        raise ValueError(
            f"Checkpoint arch mismatch for {path}: expected {CHECKPOINT_ARCH_V13!r}, got {payload.get('arch')!r}"
        )
    raw_cfg = {k: v for k, v in payload["config"].items() if k in DualDomainV13Config.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = DualDomainV13Config(**raw_cfg)
    model = DualDomainBeatTrackerNNXV13(cfg, rngs=nnx.Rngs(0), export_mode=export_mode)
    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    return nnx.merge(gdef, params, rest), dict(payload.get("extra", {}))

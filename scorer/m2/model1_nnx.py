"""Flax NNX Model 1 v6: 50 Hz / 25 Hz Position-Aware Two-Scale Symbolic Beat Tracker.

Designed from day 1 for clean static-shape Core ML / ANE export via
`jax.export(..., platforms=("cpu",))` -> `stablehlo-coreml`:
  - Static local input `[B, 1536, 272]` + `valid_mask[B, 1536]`
  - Optional global phrase context `[B, 192, 64]` + `global_mask[B, 192]` (~123 s centered)
  - Stride-2 NWC Conv1D stem (50 Hz -> 25 Hz, 768 tokens, 40 ms resolution) + 50 Hz skip connection
  - 6 Python-unrolled Bidirectional RoPE Transformer blocks (no `lax.scan` / `while_loop`)
  - Position-aware cross-attention with continuous relative-time sinusoidal encodings
  - Learned 2-phase linear upsampling (no transposed conv) + auxiliary sub-beat pulse head
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from .vocab import (
    FRAME_HOP_SEC,
    M1_GLOBAL_DIM,
    M1_GLOBAL_STRIDE,
    M1_INPUT_DIM,
    M1_STRIDE,
    M1_TOKENS,
    M1_WINDOW_FRAMES,
    NUM_EVENT_CLASSES,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)


@dataclass(frozen=True)
class Model1Config:
    window_frames: int = M1_WINDOW_FRAMES  # 1536
    input_dim: int = M1_INPUT_DIM  # 272
    skip_dim: int = 64
    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 6
    ffn_mult: int = 4
    dropout_rate: float = 0.15
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"  # "bfloat16" during training, "float32" for eval/Core ML export
    global_tokens: int = 0  # 0 = local-only, 192 = two-scale ~123 s global phrase context (v6 default in train_model1)
    global_dim: int = M1_GLOBAL_DIM  # 64
    cross_pos_dim: int = 64  # continuous relative-time sinusoidal encoding dim for cross-attention


def resolve_jnp_dtype(name: str):
    return {"float32": None, "bfloat16": jnp.bfloat16, "float16": jnp.float16}[name]


def precompute_rope_cos_sin(seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[jax.Array, jax.Array]:
    """Precompute rotate-half RoPE `(cos, sin)` tables of shape `[1, 1, seq_len, head_dim]`."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("t,d->td", pos, inv_freq)  # [T, half]
    emb = jnp.concatenate([freqs, freqs], axis=-1)  # [T, head_dim]
    return jnp.cos(emb)[None, None, :, :], jnp.sin(emb)[None, None, :, :]


def precompute_sinusoidal_time_pe(
    times_sec: jax.Array,
    dim: int,
    *,
    min_period_sec: float = 0.5,
    max_period_sec: float = 128.0,
) -> jax.Array:
    """Precompute fixed continuous-time sinusoidal positional encodings `[1, L, dim]`."""
    half = dim // 2
    log_p = jnp.linspace(jnp.log(min_period_sec), jnp.log(max_period_sec), half, dtype=jnp.float32)
    periods = jnp.exp(log_p)
    omega = (2.0 * jnp.pi) / periods
    angles = jnp.einsum("t,d->td", times_sec.astype(jnp.float32), omega)
    pe = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)
    return pe[None, :, :]


def apply_rotate_half_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply rotate-half RoPE to `x` of shape `[B, H, T, D_h]` (ANE-friendly)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = jnp.concatenate([-x2, x1], axis=-1)
    return x * cos.astype(x.dtype) + rotated * sin.astype(x.dtype)


class CoreMLTransformerBlock(nnx.Module):
    """Pre-LayerNorm Bidirectional Transformer block using Core ML/ANE-friendly ops."""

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
        key_valid_mask: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        # x: [B, T, D], key_valid_mask: [B, T] bool (at least one True per row guaranteed)
        b, t, _ = x.shape
        x_dtype = x.dtype
        h_in = self.norm1(x).astype(x_dtype)
        qkv = self.qkv(h_in).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = jnp.transpose(qkv[:, :, 0], (0, 2, 1, 3))  # [B, H, T, Dh]
        k = jnp.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = jnp.transpose(qkv[:, :, 2], (0, 2, 1, 3))

        q = apply_rotate_half_rope(q, cos, sin)
        k = apply_rotate_half_rope(k, cos, sin)

        scores = jnp.einsum("bhtd,bhsd->bhts", q, k) * jnp.asarray(self.scale, dtype=x_dtype)
        mask_4d = key_valid_mask[:, None, None, :]  # [B, 1, 1, T]
        scores = jnp.where(mask_4d, scores, jnp.asarray(-1e4, dtype=scores.dtype))
        probs = jax.nn.softmax(scores, axis=-1)
        probs = self.attn_drop(probs, deterministic=deterministic, rngs=rngs)

        ctx = jnp.einsum("bhts,bhsd->bhtd", probs, v)
        ctx = jnp.transpose(ctx, (0, 2, 1, 3)).reshape(b, t, self.d_model)
        x = x + self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)

        h2 = self.norm2(x).astype(x_dtype)
        h2 = self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs))
        x = x + self.ff_drop(h2, deterministic=deterministic, rngs=rngs)
        return x


class CoreMLCrossAttentionBlock(nnx.Module):
    """Position-aware Pre-LayerNorm Cross-Attention + FFN block (local queries attending to global context)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout_rate: float = 0.1,
        pos_dim: int = 64,
        compute_dtype=None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.pos_dim = pos_dim
        norm_dtype = jnp.float32 if compute_dtype == jnp.bfloat16 else None

        self.norm_q = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.norm_kv = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.q_proj = nnx.Linear(d_model, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.kv_proj = nnx.Linear(d_model, 2 * d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        # Learned projections of continuous relative-time sinusoidal encodings into q and k (100% Core ML safe)
        self.q_pos_proj = nnx.Linear(pos_dim, d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.k_pos_proj = nnx.Linear(pos_dim, d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.proj = nnx.Linear(d_model, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.attn_drop = nnx.Dropout(dropout_rate, rngs=rngs)

        self.norm2 = nnx.LayerNorm(d_model, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff1 = nnx.Linear(d_model, d_model * ffn_mult, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff2 = nnx.Linear(d_model * ffn_mult, d_model, use_bias=True, dtype=compute_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.ff_drop = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(
        self,
        q_in: jax.Array,
        kv_in: jax.Array,
        kv_valid_mask: jax.Array,
        q_pos: jax.Array | None = None,
        k_pos: jax.Array | None = None,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        b, t, _ = q_in.shape
        g = kv_in.shape[1]
        dt = q_in.dtype

        q_lin = self.q_proj(self.norm_q(q_in).astype(dt))
        if q_pos is not None:
            q_lin = q_lin + self.q_pos_proj(q_pos.astype(dt))
        q = jnp.transpose(q_lin.reshape(b, t, self.num_heads, self.head_dim), (0, 2, 1, 3))  # [B, H, T, Dh]

        kv_lin = self.kv_proj(self.norm_kv(kv_in).astype(dt))
        k_lin = kv_lin[..., : self.d_model]
        v_lin = kv_lin[..., self.d_model :]
        if k_pos is not None:
            k_lin = k_lin + self.k_pos_proj(k_pos.astype(dt))
        k = jnp.transpose(k_lin.reshape(b, g, self.num_heads, self.head_dim), (0, 2, 1, 3))  # [B, H, G, Dh]
        v = jnp.transpose(v_lin.reshape(b, g, self.num_heads, self.head_dim), (0, 2, 1, 3))

        scores = jnp.einsum("bhtd,bhgd->bhtg", q, k) * jnp.asarray(self.scale, dtype=dt)
        scores = jnp.where(kv_valid_mask[:, None, None, :], scores, jnp.asarray(-1e4, dtype=scores.dtype))
        probs = self.attn_drop(jax.nn.softmax(scores, axis=-1), deterministic=deterministic, rngs=rngs)

        ctx = jnp.einsum("bhtg,bhgd->bhtd", probs, v)
        ctx = jnp.transpose(ctx, (0, 2, 1, 3)).reshape(b, t, self.d_model)
        x = q_in + self.attn_drop(self.proj(ctx), deterministic=deterministic, rngs=rngs)

        h2 = self.norm2(x).astype(dt)
        h2 = self.ff2(self.ff_drop(jax.nn.gelu(self.ff1(h2)), deterministic=deterministic, rngs=rngs))
        return x + self.ff_drop(h2, deterministic=deterministic, rngs=rngs)


class SymbolicBeatTrackerNNX(nnx.Module):
    """50 Hz / 25 Hz symbolic frame tracker outputting calibrated beat/downbeat/subbeat/IBI/phase/metre heads."""

    def __init__(self, config: Model1Config = Model1Config(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        s = config.skip_dim
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype
        self.num_tokens = config.window_frames // M1_STRIDE

        # Full-rate 50 Hz local skip stem (NWC layout)
        self.stem_skip = nnx.Conv(
            in_features=config.input_dim,
            out_features=s,
            kernel_size=(5,),
            strides=(1,),
            padding="SAME",
            dtype=cdtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.stem_skip_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Stride-2 downsampling stem (50 Hz -> 25 Hz: 1536 -> 768 tokens, 40 ms resolution!)
        self.down1 = nnx.Conv(s, d, kernel_size=(5,), strides=(M1_STRIDE,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down1_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2 = nnx.Conv(d, d, kernel_size=(3,), strides=(1,), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.down2_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Python-unrolled Transformer layers (stored in nnx.List for clean NNX state tracking)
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
        self.tok_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Learned 2-phase upsample (25 Hz -> 50 Hz) + full-rate 50 Hz skip fusion
        self.up_proj = nnx.Linear(d, M1_STRIDE * s, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.fuse_norm = nnx.LayerNorm(s, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
        self.fuse_mlp = nnx.Linear(s, s, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # 50 Hz frame heads (keep logits in compute_dtype -> cast cleanly in loss/export)
        self.event_head = nnx.Linear(s, NUM_EVENT_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ibi_head = nnx.Linear(s, NUM_IBI_BINS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.phase_head = nnx.Linear(s, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.subframe_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.subbeat_head = nnx.Linear(s, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # 25 Hz bar-scale metre heads (aligned at M1_TOKENS = 768)
        self.grouping_head = nnx.Linear(d, NUM_PULSE_GROUPINGS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.written_ts_head = nnx.Linear(d, NUM_WRITTEN_TS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ts_change_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # Precompute static RoPE tables (non-trainable constants)
        cos, sin = precompute_rope_cos_sin(
            self.num_tokens, d // config.num_heads, theta=config.base_rope_theta
        )
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

        # Optional two-scale global phrase-context encoder + position-aware mid/top cross-attention (v6)
        if config.global_tokens > 0:
            self.global_proj = nnx.Linear(config.global_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.global_pos = nnx.Param(
                jax.random.normal(rngs.params(), (1, config.global_tokens, d), dtype=jnp.float32) * 0.02
            )
            self.global_blocks = nnx.List(
                [
                    CoreMLTransformerBlock(
                        d_model=d,
                        num_heads=config.num_heads,
                        ffn_mult=2,
                        dropout_rate=config.dropout_rate,
                        compute_dtype=cdtype,
                        rngs=rngs,
                    )
                    for _ in range(2)
                ]
            )
            self.global_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)
            g_cos, g_sin = precompute_rope_cos_sin(
                config.global_tokens, d // config.num_heads, theta=config.base_rope_theta
            )
            self.global_rope_cos = nnx.Variable(g_cos)
            self.global_rope_sin = nnx.Variable(g_sin)

            # Fixed continuous relative-time sinusoidal positional encodings for query ([-15.36s, +15.36s])
            # and key ([-61.44s, +61.44s]) so local token t aligns directly with global bars at +/-4s, 8s, 16s!
            t_local = (
                (jnp.arange(self.num_tokens, dtype=jnp.float32) + 0.5) - 0.5 * float(self.num_tokens)
            ) * float(FRAME_HOP_SEC * M1_STRIDE)
            t_global = (
                (jnp.arange(config.global_tokens, dtype=jnp.float32) + 0.5) - 0.5 * float(config.global_tokens)
            ) * float(FRAME_HOP_SEC * M1_GLOBAL_STRIDE)
            self.local_cross_pos = nnx.Variable(precompute_sinusoidal_time_pe(t_local, config.cross_pos_dim))
            self.global_cross_pos = nnx.Variable(precompute_sinusoidal_time_pe(t_global, config.cross_pos_dim))

            self.cross_mid = CoreMLCrossAttentionBlock(
                d_model=d,
                num_heads=config.num_heads,
                ffn_mult=2,
                dropout_rate=config.dropout_rate,
                pos_dim=config.cross_pos_dim,
                compute_dtype=cdtype,
                rngs=rngs,
            )
            self.cross_top = CoreMLCrossAttentionBlock(
                d_model=d,
                num_heads=config.num_heads,
                ffn_mult=2,
                dropout_rate=config.dropout_rate,
                pos_dim=config.cross_pos_dim,
                compute_dtype=cdtype,
                rngs=rngs,
            )

    def __call__(
        self,
        x: jax.Array,
        valid_mask: jax.Array,
        x_global: jax.Array | None = None,
        global_mask: jax.Array | None = None,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Forward pass.

        Args:
            x: `[B, 1536, 272]` float32/bfloat16/float16 symbolic frame tensor.
            valid_mask: `[B, 1536]` float/bool validity mask (`1` valid, `0` pad).
            x_global: Optional `[B, 192, 64]` centered coarse global phrase context (when `global_tokens > 0`).
            global_mask: Optional `[B, 192]` global validity mask (`1` valid, `0` pad).
        """
        b, t, _ = x.shape
        x_dt = x.dtype
        mask_b = valid_mask > 0.5
        mask_f = mask_b.astype(x_dt)
        x = jnp.where(mask_b[:, :, None], x, jnp.zeros_like(x))

        # 1. Full-rate 50 Hz skip stem
        skip = jax.nn.gelu(self.stem_skip_norm(self.stem_skip(x)).astype(x_dt))  # [B, 1536, 64]

        # 2. Stride-2 downsample -> [B, 768, D] @ 25 Hz
        h = jax.nn.gelu(self.down1_norm(self.down1(skip)).astype(x_dt))
        h = jax.nn.gelu(self.down2_norm(self.down2(h)).astype(x_dt))

        # Pool valid_mask to 25 Hz tokens; fall back to token 0 ONLY for all-empty rows (no scatter ops)
        tok_mask = jnp.max(mask_f.reshape(b, self.num_tokens, M1_STRIDE), axis=-1) > 0.5
        has_any_t = jnp.any(tok_mask, axis=1, keepdims=True)
        tok0_safe = jnp.where(has_any_t, tok_mask[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
        tok_mask_safe = jnp.concatenate([tok0_safe, tok_mask[:, 1:]], axis=1)

        # Optional two-scale global context encoding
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

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        mid_idx = max(0, len(self.blocks) // 2 - 1)
        for bi, block in enumerate(self.blocks):
            h = block(h, tok_mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)
            if g_tok is not None and has_any_g is not None and bi == mid_idx:
                h_cross = self.cross_mid(
                    h, g_tok, g_mask_safe, q_pos=q_pos, k_pos=k_pos, deterministic=deterministic, rngs=rngs
                )
                h = jnp.where(has_any_g[:, :, None], h_cross, h)

        if g_tok is not None and has_any_g is not None:
            h_cross = self.cross_top(
                h, g_tok, g_mask_safe, q_pos=q_pos, k_pos=k_pos, deterministic=deterministic, rngs=rngs
            )
            h = jnp.where(has_any_g[:, :, None], h_cross, h)

        h_tok = self.tok_norm(h).astype(x_dt)  # [B, 768, D]
        h_tok_masked = h_tok * tok_mask.astype(x_dt)[:, :, None]

        # 3. Learned 2-phase upsample + 50 Hz skip fusion -> [B, 1536, 64]
        up = self.up_proj(h_tok).reshape(b, t, self.config.skip_dim)
        fused = jax.nn.gelu(self.fuse_mlp(self.fuse_norm(up + skip).astype(x_dt)))
        fused = fused * mask_f[:, :, None]

        return {
            "event_logits": self.event_head(fused),                           # [B, 1536, 3]
            "ibi_logits": self.ibi_head(fused),                               # [B, 1536, 49]
            "phase_sc": jnp.tanh(self.phase_head(fused)),                     # [B, 1536, 2]
            "subframe": 0.5 * jnp.tanh(self.subframe_head(fused)[..., 0]),    # [B, 1536]
            "subbeat_logits": self.subbeat_head(fused)[..., 0],               # [B, 1536]
            "grouping_logits": self.grouping_head(h_tok_masked),              # [B, 768, 10]
            "written_ts_logits": self.written_ts_head(h_tok_masked),          # [B, 768, 18]
            "ts_change_logits": self.ts_change_head(h_tok_masked)[..., 0],    # [B, 768]
        }


def count_parameters(model: nnx.Module) -> int:
    _, params, _ = nnx.split(model, nnx.Param, ...)
    return int(sum(int(x.size) for x in jax.tree.leaves(params)))


def build_muon_optimizer(
    schedule,
    *,
    weight_decay: float = 2e-2,
    grad_clip_norm: float = 1.0,
):
    """Build Muon+AdamW hybrid optimizer (`consistent_rms=0.2`).

    Applies Newton-Schulz orthogonalized momentum to all 2D hidden Transformer/MLP linear
    kernels while routing 1D biases/LayerNorm scales, Conv1D stems, and output heads to AdamW.
    """
    import optax

    dim_nums_2d = optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)

    def _muon_dim_spec(params):
        def _classify(path, leaf):
            if getattr(leaf, "ndim", 0) != 2:
                return None
            path_str = "/".join(str(getattr(k, "key", k)) for k in path)
            if "_head/" in path_str or path_str.endswith("_head") or "_emb/" in path_str or path_str.endswith("_emb"):
                return None
            return dim_nums_2d

        return jax.tree_util.tree_map_with_path(_classify, params)

    return optax.chain(
        optax.clip_by_global_norm(grad_clip_norm),
        optax.contrib.muon(
            learning_rate=schedule,
            adam_learning_rate=schedule,
            weight_decay=weight_decay,
            adam_weight_decay=weight_decay,
            consistent_rms=0.2,
            muon_weight_dimension_numbers=_muon_dim_spec,
        ),
    )

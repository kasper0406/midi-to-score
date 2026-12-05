"""Flax NNX Model 2: Beat-Conditioned Note-Level Score Refiner (~1.05M params).

Static-shape `[B, 512, 64]` note transformer outputting:
  - Signed rational onset placement `[B, 512, 27]`
  - Written quarter-note duration `[B, 512, 24]` + log-quarter residual `[B, 512]`
  - Staff assignment `[B, 512, 2]` (treble / bass)
  - Static `[B, 512, 34]` voice affinity via 32 constant left-padded shifted bilinear slices
    (`Q_i^T K_{i-r} / sqrt(32) + b_r` for `r = 1..32`) + `{new_voice, chord_mate}`, with zero dynamic gathers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import jax
import jax.numpy as jnp
from flax import nnx

from .features import M2_NOTE_FEATURE_DIM
from .model1_nnx import CoreMLTransformerBlock, precompute_rope_cos_sin, resolve_jnp_dtype
from .vocab import (
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
)


@dataclass(frozen=True)
class Model2Config:
    window_notes: int = M2_WINDOW_NOTES  # 512
    input_dim: int = M2_NOTE_FEATURE_DIM  # 64
    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 5
    ffn_mult: int = 4
    voice_dim: int = 32
    voice_lookback: int = M2_VOICE_LOOKBACK  # 32
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"


class NoteRefinerNNX(nnx.Module):
    """Beat-conditioned note transformer with static-slice voice affinity head."""

    def __init__(self, config: Model2Config = Model2Config(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None

        self.in_proj = nnx.Linear(config.input_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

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

        # Per-note heads
        self.onset_head = nnx.Linear(d, NUM_ONSET_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.duration_head = nnx.Linear(d, NUM_DURATION_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.duration_log_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.staff_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # Static constant-slice bilinear voice affinity head (zero dynamic gathers!)
        vd = config.voice_dim
        self.voice_q = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_k = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_rel_bias = nnx.Param(jnp.zeros((config.voice_lookback,), dtype=jnp.float32))
        self.voice_special_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)  # [new_voice, chord_mate]

        cos, sin = precompute_rope_cos_sin(
            config.window_notes, d // config.num_heads, theta=config.base_rope_theta
        )
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

    def __call__(
        self,
        x: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Forward pass on `[B, 512, 64]` note features + `[B, 512]` validity mask."""
        b, n, _ = x.shape
        x_dt = x.dtype
        mask_f = valid_mask.astype(x_dt)
        mask_b = valid_mask > 0.5
        mask_safe = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x * mask_f[:, :, None])).astype(x_dt))

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(x_dt) * mask_f[:, :, None]  # Zero padded query outputs

        # Static shifted bilinear voice affinity: `[B, N, 32]` + `[B, N, 2]` -> `[B, N, 34]`
        lb = self.config.voice_lookback
        vd = self.config.voice_dim
        scale = jnp.asarray(float(vd) ** -0.5, dtype=h.dtype)

        vq = self.voice_q(h)  # [B, N, vd]
        vk = self.voice_k(h)  # [B, N, vd]
        # Left-pad K and mask by `lb` zeros so every lookback offset r=1..lb is a static slice!
        vk_pad = jnp.pad(vk, ((0, 0), (lb, 0), (0, 0)), mode="constant")
        vm_pad = jnp.pad(mask_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)

        bias = self.voice_rel_bias[...].astype(h.dtype)
        neg_val = jnp.asarray(-1e4, dtype=h.dtype)

        # Build [B, N, lb] via constant static slices (100% static in StableHLO / Core ML)
        aff_slices = []
        for r in range(1, lb + 1):
            start = lb - r
            k_shift = vk_pad[:, start : start + n, :]  # [B, N, vd]
            m_shift = vm_pad[:, start : start + n]     # [B, N]
            score_r = jnp.sum(vq * k_shift, axis=-1) * scale + bias[r - 1]
            score_r = jnp.where(m_shift, score_r, neg_val)
            aff_slices.append(score_r)

        aff_lookback = jnp.stack(aff_slices, axis=-1)  # [B, N, 32]
        aff_special = self.voice_special_head(h)       # [B, N, 2] -> [new_voice, chord_mate]
        voice_logits = jnp.concatenate([aff_lookback, aff_special], axis=-1)  # [B, N, 34]

        return {
            "onset_logits": self.onset_head(h),            # [B, 512, 27]
            "duration_logits": self.duration_head(h),      # [B, 512, 24]
            "duration_log_q": self.duration_log_head(h)[..., 0],  # [B, 512]
            "staff_logits": self.staff_head(h),            # [B, 512, 2]
            "voice_logits": voice_logits,                  # [B, 512, 34]
        }

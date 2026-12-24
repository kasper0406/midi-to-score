"""Flax NNX Model 2: Two-Pass Beat-Conditioned Note-Level Score Refiner (Core ML / StableHLO safe).

Pass 1 (`NoteRefinerPass1NNX`, static `[B, 512, 64]`, 3-layer RoPE Transformer `d=192, h=6`):
  - Signed rational onset placement `[B, 512, 29]`
  - Staff assignment `[B, 512, 2]` (0=RH/treble, 1=LH/bass)
  - Window-level written-scale consistency `[B, 3]` (`0.5x / 1.0x / 2.0x`) via masked mean-pool

Deterministic inter-pass feature builder (`build_pass2_extra_features`, pure NumPy, 20 dims):
  - Per-staff melodic intervals, same-staff IOIs, chord structure, bar-relative positions,
    same-pitch & bass re-attack horizons, and Temperley key context.

Pass 2 (`NoteRefinerPass2NNX`, static `[B, 512, 84]`, 4-layer RoPE Transformer `d=192, h=6`):
  - Written quarter-note duration `[B, 512, 25]` + continuous log2-quarter `[B, 512]`
  - Static constant-slice shifted bilinear voice affinity `[B, 512, 34]` (32 lookback + `{new_voice, chord_mate}`)
  - Neural pitch spelling diatonic step `[B, 512, 7]` (C..B; accidental uniquely determined by MIDI pitch)

Zero `while`, `gather`, `scatter`, or `custom_call` ops in exported StableHLO MLIR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..pitch import estimate_key_signature
from ..types import NoteEvent, PedalInterval
from .beatgrid_v2 import BeatGridV2
from .model1_nnx import CoreMLTransformerBlock, precompute_rope_cos_sin, resolve_jnp_dtype
from .pedal_utils import compute_effective_sounding_offsets
from .vocab import (
    M2_PASS1_DIM,
    M2_PASS1_UNC_DIM,
    M2_PASS2_DIM,
    M2_PASS2_DIM_V3,
    M2_PASS2_DIM_V4,
    M2_PASS2_DIM_V5,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_PASS2_EXTRA_DIM_V5,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_OTTAVA_CLASSES,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
)

NUM_SCALE_CLASSES: int = 3  # 0 = 0.5x, 1 = 1.0x, 2 = 2.0x

# Static quarter-note onset gap buckets for pairwise voice relational bias (v3)
VOICE_GAP_BUCKETS: tuple[tuple[float, Optional[float]], ...] = (
    (-1.0, 0.025),    # 0: simultaneous (|donset| <= 0.025q)
    (0.025, 0.255),   # 1: 16th / tuplets
    (0.255, 0.55),    # 2: eighth
    (0.55, 1.05),     # 3: quarter
    (1.05, 2.05),     # 4: half
    (2.05, 4.05),     # 5: 1 bar
    (4.05, 8.05),     # 6: 2 bars
    (8.05, None),     # 7: distant
)
NUM_VOICE_GAP_BUCKETS: int = len(VOICE_GAP_BUCKETS)

# Log-spaced causal distance buckets `d = i - j >= 1` for full-window `[B, 512, 514]` voice pointer
VOICE_DIST_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 6),
    (7, 8),
    (9, 12),
    (13, 16),
    (17, 24),
    (25, 32),
    (33, 48),
    (49, 64),
    (65, 96),
    (97, 128),
    (129, 256),
    (257, 1 << 20),
)
NUM_VOICE_DIST_BUCKETS: int = len(VOICE_DIST_BUCKETS)


@dataclass(frozen=True)
class Model2Pass1Config:
    window_notes: int = M2_WINDOW_NOTES  # 512
    input_dim: int = M2_PASS1_DIM  # 64
    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 3
    ffn_mult: int = 4
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    return_hidden: bool = False


@dataclass(frozen=True)
class Model2Pass2Config:
    window_notes: int = M2_WINDOW_NOTES  # 512
    input_dim: int = M2_PASS2_DIM_V4  # 102
    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 4
    ffn_mult: int = 4
    voice_dim: int = 32
    voice_lookback: int = M2_VOICE_LOOKBACK  # 32
    full_window_voice_pointer: bool = True
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    enable_ottava_head: bool = True
    use_voice_rel_bias: bool = True
    pass2_extra_dim: int = M2_PASS2_EXTRA_DIM_V4  # 38

    def __post_init__(self) -> None:
        if int(self.pass2_extra_dim) not in (
            M2_PASS2_EXTRA_DIM,
            M2_PASS2_EXTRA_DIM_V3,
            M2_PASS2_EXTRA_DIM_V4,
            M2_PASS2_EXTRA_DIM_V5,
        ):
            raise ValueError(
                f"Model2Pass2Config: unsupported pass2_extra_dim={self.pass2_extra_dim}; expected 20, 33, 38, or 43."
            )
        if self.use_voice_rel_bias and int(self.pass2_extra_dim) < M2_PASS2_EXTRA_DIM_V3:
            raise ValueError(
                "Model2Pass2Config: use_voice_rel_bias=True requires pass2_extra_dim >= 33 "
                "for real pitch and onset coordinates."
            )


@dataclass(frozen=True)
class Model2Config:
    """Unified configuration for `TwoPassNoteRefinerNNX`."""

    window_notes: int = M2_WINDOW_NOTES  # 512
    pass1_input_dim: int = M2_PASS1_DIM  # 64
    pass2_input_dim: int = M2_PASS2_DIM_V4  # 102
    d_model: int = 192
    num_heads: int = 6
    pass1_layers: int = 3
    pass2_layers: int = 4
    ffn_mult: int = 4
    voice_dim: int = 32
    voice_lookback: int = M2_VOICE_LOOKBACK  # 32
    full_window_voice_pointer: bool = True
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    shared_encoder: bool = False
    enable_ottava_head: bool = True
    use_voice_rel_bias: bool = True

    def __post_init__(self) -> None:
        extra = self.effective_extra_dim
        if self.use_voice_rel_bias and extra < M2_PASS2_EXTRA_DIM_V3:
            raise ValueError(
                "Model2Config: use_voice_rel_bias=True requires pass2_extra_dim >= 33 "
                "(pass2_input_dim >= 97) so pitch and onset coordinates are valid."
            )

    @property
    def effective_extra_dim(self) -> int:
        allowed = (
            M2_PASS2_EXTRA_DIM,
            M2_PASS2_EXTRA_DIM_V3,
            M2_PASS2_EXTRA_DIM_V4,
            M2_PASS2_EXTRA_DIM_V5,
        )
        p2_in = int(self.pass2_input_dim)
        raw_ext = p2_in - int(self.pass1_input_dim)
        if raw_ext in allowed:
            return raw_ext
        if self.shared_encoder:
            sh_ext = p2_in - int(self.d_model)
            if sh_ext in allowed:
                return sh_ext
        raise ValueError(
            f"Unsupported Model2Config pass2_input_dim={p2_in} "
            f"(pass1_input_dim={self.pass1_input_dim}, shared_encoder={self.shared_encoder}, d_model={self.d_model})."
        )

    @property
    def effective_pass2_input_dim(self) -> int:
        if self.shared_encoder:
            return int(self.d_model) + self.effective_extra_dim
        return int(self.pass1_input_dim) + self.effective_extra_dim

    @property
    def pass1_config(self) -> Model2Pass1Config:
        return Model2Pass1Config(
            window_notes=self.window_notes,
            input_dim=self.pass1_input_dim,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.pass1_layers,
            ffn_mult=self.ffn_mult,
            dropout_rate=self.dropout_rate,
            base_rope_theta=self.base_rope_theta,
            compute_dtype=self.compute_dtype,
            return_hidden=self.shared_encoder,
        )

    @property
    def pass2_config(self) -> Model2Pass2Config:
        p2_extra = self.effective_extra_dim
        p2_in = self.effective_pass2_input_dim
        return Model2Pass2Config(
            window_notes=self.window_notes,
            input_dim=p2_in,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.pass2_layers,
            ffn_mult=self.ffn_mult,
            voice_dim=self.voice_dim,
            voice_lookback=self.voice_lookback,
            full_window_voice_pointer=self.full_window_voice_pointer,
            dropout_rate=self.dropout_rate,
            base_rope_theta=self.base_rope_theta,
            compute_dtype=self.compute_dtype,
            enable_ottava_head=self.enable_ottava_head,
            use_voice_rel_bias=self.use_voice_rel_bias,
            pass2_extra_dim=p2_extra,
        )


class NoteRefinerPass1NNX(nnx.Module):
    """Pass 1: Static `[B, 512, 64]` RoPE Transformer predicting onset, staff, and window written scale."""

    def __init__(self, config: Model2Pass1Config = Model2Pass1Config(), *, rngs: nnx.Rngs) -> None:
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

        self.onset_head = nnx.Linear(d, NUM_ONSET_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.staff_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.scale_head = nnx.Linear(d, NUM_SCALE_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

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
        b, _n, _ = x.shape
        x_dt = x.dtype
        mask_f = valid_mask.astype(x_dt)
        mask_b = valid_mask > 0.5
        mask_safe = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x * mask_f[:, :, None])).astype(x_dt))

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(x_dt) * mask_f[:, :, None]

        # Window-level written-scale consistency (`0.5x / 1.0x / 2.0x`) via masked mean-pool
        denom = jnp.maximum(jnp.asarray(1.0, dtype=x_dt), jnp.sum(mask_f, axis=1, keepdims=True))
        pooled = jnp.sum(h, axis=1) / denom  # [B, d]

        out = {
            "onset_logits": self.onset_head(h),    # [B, 512, 29]
            "staff_logits": self.staff_head(h),    # [B, 512, 2]
            "scale_logits": self.scale_head(pooled),  # [B, 3]
        }
        if self.config.return_hidden:
            out["hidden"] = h  # [B, 512, d_model]
        return out


class NoteRefinerPass2NNX(nnx.Module):
    """Pass 2: Static `[B, 512, 84]` RoPE Transformer predicting duration, voice affinity, and pitch spelling."""

    def __init__(self, config: Model2Pass2Config = Model2Pass2Config(), *, rngs: nnx.Rngs) -> None:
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

        # Duration & optional ottava heads (v2.0 dropped unused duration_log_head & spelling_head)
        self.duration_head = nnx.Linear(d, NUM_DURATION_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.ottava_head = (
            nnx.Linear(d, NUM_OTTAVA_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            if config.enable_ottava_head
            else None
        )

        # Bilinear voice affinity head (zero dynamic gathers!)
        vd = config.voice_dim
        self.voice_q = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_k = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        if config.full_window_voice_pointer:
            self.voice_dist_bias = nnx.Param(jnp.zeros((NUM_VOICE_DIST_BUCKETS,), dtype=jnp.float32))
        else:
            self.voice_rel_bias = nnx.Param(jnp.zeros((config.voice_lookback,), dtype=jnp.float32))
        if config.use_voice_rel_bias:
            self.voice_rel_pair_w = nnx.Param(jnp.zeros((5,), dtype=jnp.float32))
            self.voice_rel_gap_bias = nnx.Param(jnp.zeros((NUM_VOICE_GAP_BUCKETS,), dtype=jnp.float32))
        else:
            self.voice_rel_pair_w = None
            self.voice_rel_gap_bias = None
        self.voice_special_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)  # [new_voice, chord_mate]

        cos, sin = precompute_rope_cos_sin(
            config.window_notes, d // config.num_heads, theta=config.base_rope_theta
        )
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

    def _compute_rel_pair_and_gap_bias(
        self,
        staff_i: jax.Array,
        staff_j: jax.Array,
        p_i: jax.Array,
        p_j: jax.Array,
        oc_i: jax.Array,
        oc_j: jax.Array,
        of_i: jax.Array,
        of_j: jax.Array,
        dtype: Any,
    ) -> Tuple[jax.Array, jax.Array]:
        """Compute same-staff boolean mask and zero-initialized pairwise + onset-gap relational bias."""
        same_staff = staff_i == staff_j
        dp = p_i - p_j
        abs_dp = jnp.abs(dp)
        signed_dp_norm = jnp.clip(dp / jnp.asarray(24.0, dtype=dtype), -1.5, 1.5)
        neg_abs_dp_norm = -jnp.clip(abs_dp / jnp.asarray(24.0, dtype=dtype), 0.0, 2.0)
        abs_dp_le12 = (abs_dp <= jnp.asarray(12.2, dtype=dtype)).astype(dtype)

        df_raw = jnp.abs(of_i - of_j)
        df = jnp.minimum(df_raw, jnp.asarray(2.0, dtype=dtype) - df_raw)
        d_coarse = jnp.abs(oc_i - oc_j)
        donset_q = jnp.where(d_coarse < jnp.asarray(0.75, dtype=dtype), df, d_coarse)
        is_simul = (donset_q <= jnp.asarray(0.025, dtype=dtype)).astype(dtype)

        pw = self.voice_rel_pair_w[...].astype(dtype)
        pair_bias = (
            pw[0] * same_staff.astype(dtype)
            + pw[1] * signed_dp_norm
            + pw[2] * neg_abs_dp_norm
            + pw[3] * abs_dp_le12
            + pw[4] * is_simul
        )
        gw = self.voice_rel_gap_bias[...].astype(dtype)
        gap_bias = jnp.zeros_like(donset_q, dtype=dtype)
        for g_i, (glo, ghi) in enumerate(VOICE_GAP_BUCKETS):
            ge_lo = donset_q >= jnp.asarray(glo, dtype=dtype)
            in_g = ge_lo if ghi is None else (ge_lo & (donset_q < jnp.asarray(ghi, dtype=dtype)))
            gap_bias = jnp.where(in_g, gw[g_i], gap_bias)
        return same_staff, pair_bias + gap_bias

    def __call__(
        self,
        x2: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Forward pass on `[B, 512, 84]` Pass-2 features + `[B, 512]` validity mask."""
        b, n, _ = x2.shape
        x_dt = x2.dtype
        mask_f = valid_mask.astype(x_dt)
        mask_b = valid_mask > 0.5
        mask_safe = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), mask_b[:, 1:]], axis=1)

        h = jax.nn.gelu(self.in_norm(self.in_proj(x2 * mask_f[:, :, None])).astype(x_dt))

        cos = self.rope_cos[...]
        sin = self.rope_sin[...]
        for block in self.blocks:
            h = block(h, mask_safe, cos, sin, deterministic=deterministic, rngs=rngs)

        h = self.out_norm(h).astype(x_dt) * mask_f[:, :, None]

        vd = self.config.voice_dim
        scale = jnp.asarray(float(vd) ** -0.5, dtype=h.dtype)

        vq = self.voice_q(h)
        vk = self.voice_k(h)
        neg_val = jnp.asarray(-1e4, dtype=h.dtype)
        aff_special = self.voice_special_head(h)  # [B, N, 2] -> [new_voice, chord_mate]

        if self.config.use_voice_rel_bias:
            extra_dim = int(self.config.pass2_extra_dim)
            if extra_dim < M2_PASS2_EXTRA_DIM_V3:
                raise ValueError(
                    "NoteRefinerPass2NNX requires pass2_extra_dim >= 33 "
                    "when use_voice_rel_bias=True."
                )
            extra_f = x2[..., -extra_dim:].astype(h.dtype)
            staff_b = extra_f[..., 0] >= jnp.asarray(0.5, dtype=h.dtype)
            pitch_semis = extra_f[..., 30] * jnp.asarray(32.0, dtype=h.dtype) + jnp.asarray(60.0, dtype=h.dtype)
            on_coarse_q = extra_f[..., 31] * jnp.asarray(128.0, dtype=h.dtype)
            on_fine_q = extra_f[..., 32]

        if self.config.full_window_voice_pointer:
            # Causal full-window bilinear voice pointer: `[B, N, N]` + `[B, N, 2]` -> `[B, N, N + 2]`
            # Uses pure einsum + static distance-bucket broadcast (zero while/gather/scatter/custom_call!).
            raw_aff = jnp.einsum("bid,bjd->bij", vq, vk) * scale
            idx = jnp.arange(n, dtype=jnp.int32)
            diff = idx[:, None] - idx[None, :]  # [N, N], > 0 iff j < i
            dbias = self.voice_dist_bias[...].astype(h.dtype)
            rel_bias = jnp.zeros((n, n), dtype=h.dtype)
            for b_i, (lo, hi) in enumerate(VOICE_DIST_BUCKETS):
                rel_bias = jnp.where((diff >= lo) & (diff <= hi), dbias[b_i], rel_bias)
            causal_valid = (diff[None, :, :] > 0) & mask_b[:, None, :]
            if self.config.use_voice_rel_bias:
                same_staff, pg_bias = self._compute_rel_pair_and_gap_bias(
                    staff_b[:, :, None],
                    staff_b[:, None, :],
                    pitch_semis[:, :, None],
                    pitch_semis[:, None, :],
                    on_coarse_q[:, :, None],
                    on_coarse_q[:, None, :],
                    on_fine_q[:, :, None],
                    on_fine_q[:, None, :],
                    h.dtype,
                )
                valid_ptr = causal_valid & same_staff
                aff_ptr = jnp.where(valid_ptr, raw_aff + rel_bias[None, :, :] + pg_bias, neg_val)
            else:
                aff_ptr = jnp.where(causal_valid, raw_aff + rel_bias[None, :, :], neg_val)
            voice_logits = jnp.concatenate([aff_ptr, aff_special], axis=-1)  # [B, 512, 514]
        else:
            # Static shifted bilinear voice affinity: `[B, N, 32]` + `[B, N, 2]` -> `[B, N, 34]`
            lb = self.config.voice_lookback
            vk_pad = jnp.pad(vk, ((0, 0), (lb, 0), (0, 0)), mode="constant")
            vm_pad = jnp.pad(mask_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)
            if self.config.use_voice_rel_bias:
                st_pad = jnp.pad(staff_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)
                p_pad = jnp.pad(pitch_semis, ((0, 0), (lb, 0)), mode="constant")
                oc_pad = jnp.pad(on_coarse_q, ((0, 0), (lb, 0)), mode="constant")
                of_pad = jnp.pad(on_fine_q, ((0, 0), (lb, 0)), mode="constant")

            bias = self.voice_rel_bias[...].astype(h.dtype)

            aff_slices = []
            for r in range(1, lb + 1):
                start = lb - r
                k_shift = vk_pad[:, start : start + n, :]
                m_shift = vm_pad[:, start : start + n]
                score_r = jnp.sum(vq * k_shift, axis=-1) * scale + bias[r - 1]
                if self.config.use_voice_rel_bias:
                    same_st_r, pg_bias_r = self._compute_rel_pair_and_gap_bias(
                        staff_b,
                        st_pad[:, start : start + n],
                        pitch_semis,
                        p_pad[:, start : start + n],
                        on_coarse_q,
                        oc_pad[:, start : start + n],
                        on_fine_q,
                        of_pad[:, start : start + n],
                        h.dtype,
                    )
                    m_shift = m_shift & same_st_r
                    score_r = score_r + pg_bias_r
                score_r = jnp.where(m_shift, score_r, neg_val)
                aff_slices.append(score_r)

            aff_lookback = jnp.stack(aff_slices, axis=-1)  # [B, N, 32]
            voice_logits = jnp.concatenate([aff_lookback, aff_special], axis=-1)  # [B, N, 34]

        out = {
            "duration_logits": self.duration_head(h),             # [B, 512, 25]
            "voice_logits": voice_logits,                         # [B, 512, 34] or [B, 512, 514]
        }
        if self.ottava_head is not None:
            out["ottava_logits"] = self.ottava_head(h)            # [B, 512, 3]
        return out


class TwoPassNoteRefinerNNX(nnx.Module):
    """Wrapper combining `NoteRefinerPass1NNX` and `NoteRefinerPass2NNX` for joint training & inference."""

    def __init__(self, config: Model2Config = Model2Config(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.pass1 = NoteRefinerPass1NNX(config.pass1_config, rngs=rngs)
        self.pass2 = NoteRefinerPass2NNX(config.pass2_config, rngs=rngs)

    def run_pass1(
        self,
        x1: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        return self.pass1(x1, valid_mask, deterministic=deterministic, rngs=rngs)

    def run_pass2(
        self,
        x2: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        return self.pass2(x2, valid_mask, deterministic=deterministic, rngs=rngs)

    def __call__(
        self,
        x1: jax.Array,
        x2: jax.Array,
        valid_mask: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        """Joint forward pass running Pass 1 on `x1 [B, 512, 64]` and Pass 2 on `x2` (or `[hidden, extra]`)."""
        out1 = self.pass1(x1, valid_mask, deterministic=deterministic, rngs=rngs)
        if self.config.shared_encoder:
            extra = x2[..., M2_PASS1_DIM:]
            p2_in = jnp.concatenate([out1["hidden"], extra], axis=-1)
            out2 = self.pass2(p2_in, valid_mask, deterministic=deterministic, rngs=rngs)
        else:
            out2 = self.pass2(x2, valid_mask, deterministic=deterministic, rngs=rngs)
        return {**out1, **out2}


# Clean alias so existing module-level imports (e.g. export_nnx.py) resolve cleanly
NoteRefinerNNX = TwoPassNoteRefinerNNX


# ---------------------------------------------------------------------------
# Deterministic Inter-Pass Feature Builder (20 dims, pure NumPy, FP16-safe)
# ---------------------------------------------------------------------------
def compute_pass1_uncertainty_5(
    onset_logits: np.ndarray,
    staff_logits: np.ndarray,
) -> np.ndarray:
    """Compute exact 5 Pass-1 uncertainty channels `[N, 5]` float32 matching Rust `pass2_extra.rs`:
    `[p_lh, onset_top1_prob, onset_entropy_norm, p_fallback, p_grace]`.
    """
    on = np.asarray(onset_logits, dtype=np.float64)
    st = np.asarray(staff_logits, dtype=np.float64)
    if on.ndim != 2 or on.shape[1] != NUM_ONSET_CLASSES:
        raise ValueError(f"onset_logits expected shape [N, {NUM_ONSET_CLASSES}], got {on.shape}")
    if st.ndim != 2 or st.shape[1] != 2 or st.shape[0] != on.shape[0]:
        raise ValueError(f"staff_logits expected shape [{on.shape[0]}, 2], got {st.shape}")
    n = int(on.shape[0])
    if n == 0:
        return np.zeros((0, M2_PASS1_UNC_DIM), dtype=np.float32)
    if not (np.all(np.isfinite(on)) and np.all(np.isfinite(st))):
        raise ValueError("compute_pass1_uncertainty_5 received non-finite logits")
    ms = np.max(st, axis=1, keepdims=True)
    es = np.exp(np.clip(st - ms, -60.0, 0.0))
    p_lh = es[:, 1] / np.maximum(1e-30, np.sum(es, axis=1))
    mo = np.max(on, axis=1, keepdims=True)
    eo = np.exp(np.clip(on - mo, -60.0, 0.0))
    po = eo / np.maximum(1e-30, np.sum(eo, axis=1, keepdims=True))
    top1 = np.max(po, axis=1)
    ent = -np.sum(po * np.log(np.maximum(po, 1e-12)), axis=1)
    ent_norm = np.clip(ent / np.log(float(NUM_ONSET_CLASSES)), 0.0, 1.0)
    out = np.stack(
        [p_lh, top1, ent_norm, po[:, ONSET_CLASS_FALLBACK], po[:, ONSET_CLASS_GRACE]],
        axis=1,
    ).astype(np.float32)
    out[out == 0.0] = 0.0
    return out


def build_pass2_extra_features(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: Sequence[float] | np.ndarray,
    staff_ids: Sequence[int] | np.ndarray,
    *,
    key_fifths: Optional[int] = None,
    key_mode: Optional[str] = None,
    window_size: Optional[int] = M2_WINDOW_NOTES,
    extra_dim: int = M2_PASS2_EXTRA_DIM_V4,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    return_aux: bool = False,
    pass1_unc: Optional[np.ndarray] = None,
) -> np.ndarray | tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute 20/33/38/43-dim Pass-2 extra features conditioned on Pass-1 outputs."""
    out_dim = int(extra_dim)
    if out_dim not in (
        M2_PASS2_EXTRA_DIM,
        M2_PASS2_EXTRA_DIM_V3,
        M2_PASS2_EXTRA_DIM_V4,
        M2_PASS2_EXTRA_DIM_V5,
    ):
        raise ValueError(
            f"Unsupported build_pass2_extra_features extra_dim={out_dim}; expected 20, 33, 38, or 43."
        )
    if return_aux and out_dim < M2_PASS2_EXTRA_DIM_V3:
        raise ValueError(f"build_pass2_extra_features(return_aux=True) requires extra_dim >= 33, got {out_dim}.")
    n_notes = len(notes)
    n = n_notes if window_size is None else min(n_notes, int(window_size))
    out_rows = n_notes if window_size is None else int(window_size)
    if out_dim >= M2_PASS2_EXTRA_DIM_V5 and n > 0:
        if pass1_unc is None:
            raise ValueError("build_pass2_extra_features extra_dim=43 requires pass1_unc [n, 5] (no zero-fill).")
        unc_arr = np.asarray(pass1_unc, dtype=np.float32)
        if unc_arr.ndim != 2 or unc_arr.shape[1] != M2_PASS1_UNC_DIM or unc_arr.shape[0] < n:
            raise ValueError(
                f"pass1_unc expected shape [>= {n}, {M2_PASS1_UNC_DIM}], got {unc_arr.shape}"
            )
        if not np.all(np.isfinite(unc_arr[:n])):
            raise ValueError("pass1_unc contains non-finite values")
    extra = np.zeros((out_rows, out_dim), dtype=np.float32)
    if n == 0:
        if return_aux:
            return extra, {
                "ob": np.empty(0, dtype=np.float64),
                "on_q": np.empty(0, dtype=np.float32),
                "bar_rem_q": np.empty(0, dtype=np.float32),
                "next_same_staff_gap_q": np.empty(0, dtype=np.float32),
                "has_next_same": np.empty(0, dtype=bool),
                "eff_sound_dur_q": np.empty(0, dtype=np.float32),
            }
        return extra

    pitches = np.array([notes[i].pitch for i in range(n)], dtype=np.int32)
    on_sec = np.array([notes[i].onset_sec for i in range(n)], dtype=np.float64)
    off_sec = np.array([notes[i].offset_sec for i in range(n)], dtype=np.float64)
    dur_sec = np.maximum(0.01, off_sec - on_sec)

    ob = np.asarray(onset_beats[:n], dtype=np.float64)
    st = np.asarray(staff_ids[:n], dtype=np.int32)
    st = np.clip(st, 0, 1)

    # Vectorized bar, beat_in_bar, and bpb lookup on `grid` from quantized `onset_beats`
    db_arr = np.asarray(grid.downbeat_indices, dtype=np.float64) if grid.downbeat_indices else np.array([0.0])
    num_bars = len(db_arr)
    seg0 = grid.segment_at_beat(0)
    bar_bpb = np.full(max(1, num_bars), float(max(1, seg0.beats_per_bar)), dtype=np.float64)
    for seg in grid.metre_segments:
        lo_b = max(0, seg.start_bar)
        hi_b = min(num_bars, seg.end_bar)
        if hi_b > lo_b:
            bar_bpb[lo_b:hi_b] = float(max(1, seg.beats_per_bar))

    bar_idx = np.searchsorted(db_arr, ob + 1e-4, side="right") - 1
    bib = np.empty(n, dtype=np.float64)
    bpb = np.empty(n, dtype=np.float64)

    neg_bar = bar_idx < 0
    if np.any(neg_bar):
        bpb0 = float(max(1, seg0.beats_per_bar))
        bib[neg_bar] = (ob[neg_bar] - db_arr[0]) % bpb0
        bpb[neg_bar] = bpb0

    pos_bar = ~neg_bar
    if np.any(pos_bar):
        b_cl = np.minimum(bar_idx[pos_bar], num_bars - 1)
        bpb_pos = bar_bpb[b_cl]
        rel = np.maximum(0.0, ob[pos_bar] - db_arr[b_cl])
        # Wrap trailing notes past the final downbeat bar cleanly
        last_m = b_cl == (num_bars - 1)
        if np.any(last_m):
            rel[last_m] = np.mod(rel[last_m], bpb_pos[last_m])
        bib[pos_bar] = rel
        bpb[pos_bar] = bpb_pos

    # Quantized onset fractional beat & metrical indicators
    ob_frac = np.mod(ob, 1.0)
    dist_int = np.minimum(ob_frac, 1.0 - ob_frac)
    dist_db = np.minimum(bib, np.maximum(0.0, bpb - bib))

    # Same-pitch next onset in beats (O(N) reverse pass over quantized onset order)
    ob_key = np.rint(ob * 48.0).astype(np.int64)
    same_pitch_next_b = np.full(n, 8.0, dtype=np.float64)
    # Process in ascending quantized-onset order so ties share the exact next distinct strike
    time_order = np.argsort(ob_key, kind="stable")
    last_pitch_beat: Dict[int, float] = {}
    idx_pos = n - 1
    while idx_pos >= 0:
        k_val = ob_key[time_order[idx_pos]]
        start_pos = idx_pos
        while start_pos > 0 and ob_key[time_order[start_pos - 1]] == k_val:
            start_pos -= 1
        # Query before updating so simultaneous duplicates look to strictly later strikes
        for p_i in range(start_pos, idx_pos + 1):
            ni = int(time_order[p_i])
            nxt_b = last_pitch_beat.get(int(pitches[ni]))
            if nxt_b is not None:
                same_pitch_next_b[ni] = min(8.0, max(0.0, nxt_b - ob[ni]))
        for p_i in range(start_pos, idx_pos + 1):
            ni = int(time_order[p_i])
            last_pitch_beat[int(pitches[ni])] = float(ob[ni])
        idx_pos = start_pos - 1

    # Next bass (<55) onset in beats (O(N) reverse scan in quantized-onset order)
    next_bass_b = np.full(n, 8.0, dtype=np.float64)
    next_bass_val: Optional[float] = None
    idx_pos = n - 1
    while idx_pos >= 0:
        k_val = ob_key[time_order[idx_pos]]
        start_pos = idx_pos
        while start_pos > 0 and ob_key[time_order[start_pos - 1]] == k_val:
            start_pos -= 1
        has_bass = False
        grp_beat = float(ob[time_order[start_pos]])
        for p_i in range(start_pos, idx_pos + 1):
            ni = int(time_order[p_i])
            if next_bass_val is not None:
                next_bass_b[ni] = min(8.0, max(0.0, next_bass_val - ob[ni]))
            if pitches[ni] < 55:
                has_bass = True
        if has_bass:
            next_bass_val = grp_beat
        idx_pos = start_pos - 1

    # Per-staff chord & melodic/rhythmic context across distinct quantized onset groups
    dp_prev = np.zeros(n, dtype=np.float64)
    dp_next = np.zeros(n, dtype=np.float64)
    ioi_prev_b = np.ones(n, dtype=np.float64)
    ioi_next_b = np.ones(n, dtype=np.float64)
    gap_next_s = np.full(n, 0.5, dtype=np.float64)
    dur_over_ioi = np.ones(n, dtype=np.float64)
    chord_sz = np.ones(n, dtype=np.float64)
    chord_rk = np.full(n, 0.5, dtype=np.float64)
    is_top = np.ones(n, dtype=np.float64)
    is_bot = np.ones(n, dtype=np.float64)

    for s_id in (0, 1):
        s_idx = np.flatnonzero(st == s_id)
        if s_idx.size == 0:
            continue
        # Order same-staff notes by (quantized onset key, ascending pitch)
        sub_ord = np.lexsort((pitches[s_idx], ob_key[s_idx]))
        s_idx = s_idx[sub_ord]
        s_keys = ob_key[s_idx]

        # Split into contiguous simultaneous quantized-onset groups (fully vectorized)
        m_s = s_idx.size
        split_pts = np.flatnonzero(np.diff(s_keys) != 0) + 1
        starts = np.concatenate(([0], split_pts))
        ends = np.concatenate((split_pts, [m_s]))
        n_grp = starts.size
        grp_sizes = ends - starts  # [n_grp]
        grp_id = np.repeat(np.arange(n_grp, dtype=np.int64), grp_sizes)  # [m_s]
        pos_in_grp = np.arange(m_s, dtype=np.int64) - np.repeat(starts, grp_sizes)

        s_ob = ob[s_idx]
        s_on_sec = on_sec[s_idx]
        s_dur_sec = dur_sec[s_idx]
        s_pitches = pitches[s_idx]

        grp_beats = np.add.reduceat(s_ob, starts) / grp_sizes
        grp_secs = np.minimum.reduceat(s_on_sec, starts)

        sz_per_note = grp_sizes[grp_id]
        chord_sz[s_idx] = np.minimum(sz_per_note, 6).astype(np.float64) / 6.0
        single_mask = sz_per_note == 1
        chord_rk[s_idx] = np.where(
            single_mask,
            0.5,
            pos_in_grp.astype(np.float64) / np.maximum(1.0, (sz_per_note - 1).astype(np.float64)),
        )
        is_bot[s_idx] = (pos_in_grp == 0).astype(np.float64)
        is_top[s_idx] = (pos_in_grp == (sz_per_note - 1)).astype(np.float64)

        if n_grp > 1:
            g_ioi_prev = np.maximum(0.0, np.diff(grp_beats))
            mask_prev = grp_id > 0
            ioi_prev_b[s_idx[mask_prev]] = g_ioi_prev[grp_id[mask_prev] - 1]

            mask_next = grp_id < (n_grp - 1)
            idx_next = s_idx[mask_next]
            gid_next = grp_id[mask_next]
            ioi_next_b[idx_next] = g_ioi_prev[gid_next]
            g_sec = np.maximum(0.0, grp_secs[gid_next + 1] - s_on_sec[mask_next])
            gap_next_s[idx_next] = g_sec
            dur_over_ioi[idx_next] = np.clip(s_dur_sec[mask_next] / np.maximum(0.05, g_sec), 0.0, 4.0) / 4.0

            mask_last = ~mask_next
            dur_over_ioi[s_idx[mask_last]] = np.clip(s_dur_sec[mask_last] / 0.5, 0.0, 4.0) / 4.0

            # Vectorized voice-leading pitch deltas: fast path when adjacent group has size 1,
            # exact nearest-pitch lookup only for adjacent multi-note chords.
            s_dp_prev = np.zeros(m_s, dtype=np.float64)
            s_dp_next = np.zeros(m_s, dtype=np.float64)

            # Previous group pitch delta
            prev_sz = grp_sizes[np.maximum(0, grp_id - 1)]
            fast_prev = mask_prev & (prev_sz == 1)
            if np.any(fast_prev):
                prev_p0 = s_pitches[starts[grp_id[fast_prev] - 1]]
                s_dp_prev[fast_prev] = np.clip((s_pitches[fast_prev] - prev_p0) / 24.0, -1.0, 1.0)
            for g in np.flatnonzero(grp_sizes[:-1] > 1) + 1:
                a0, a1 = int(starts[g]), int(ends[g])
                p0, p1 = int(starts[g - 1]), int(ends[g - 1])
                gp = s_pitches[a0:a1]
                prev_p = s_pitches[p0:p1]
                diff_mat = gp[:, None] - prev_p[None, :]
                best_j = np.argmin(np.abs(diff_mat), axis=1)
                s_dp_prev[a0:a1] = np.clip(diff_mat[np.arange(a1 - a0), best_j] / 24.0, -1.0, 1.0)
            dp_prev[s_idx[mask_prev]] = s_dp_prev[mask_prev]

            # Next group pitch delta
            next_sz = grp_sizes[np.minimum(n_grp - 1, grp_id + 1)]
            fast_next = mask_next & (next_sz == 1)
            if np.any(fast_next):
                next_p0 = s_pitches[starts[grp_id[fast_next] + 1]]
                s_dp_next[fast_next] = np.clip((next_p0 - s_pitches[fast_next]) / 24.0, -1.0, 1.0)
            for g in np.flatnonzero(grp_sizes[1:] > 1):
                a0, a1 = int(starts[g]), int(ends[g])
                q0, q1 = int(starts[g + 1]), int(ends[g + 1])
                gp = s_pitches[a0:a1]
                next_p = s_pitches[q0:q1]
                diff_mat = next_p[None, :] - gp[:, None]
                best_j = np.argmin(np.abs(diff_mat), axis=1)
                s_dp_next[a0:a1] = np.clip(diff_mat[np.arange(a1 - a0), best_j] / 24.0, -1.0, 1.0)
            dp_next[s_idx[mask_next]] = s_dp_next[mask_next]
        else:
            dur_over_ioi[s_idx] = np.clip(s_dur_sec / 0.5, 0.0, 4.0) / 4.0

    # Key signature context (for neural pitch spelling in Pass 2)
    if key_fifths is None or key_mode is None:
        est_kf, est_km = estimate_key_signature(notes[:n])
        if key_fifths is None:
            key_fifths = est_kf
        if key_mode is None:
            key_mode = est_km
    kf_norm = float(np.clip(float(key_fifths) / 7.0, -1.0, 1.0))
    km_val = 1.0 if str(key_mode).lower() == "minor" else 0.0

    f = extra[:n]
    f[:, 0] = st.astype(np.float32)
    f[:, 1] = ob_frac.astype(np.float32)
    f[:, 2] = np.clip((bpb - bib) / np.maximum(1.0, bpb), 0.0, 1.0).astype(np.float32)
    f[:, 3] = dp_prev.astype(np.float32)
    f[:, 4] = dp_next.astype(np.float32)
    f[:, 5] = np.clip(np.log1p(np.maximum(0.0, ioi_prev_b)) / 3.0, 0.0, 2.0).astype(np.float32)
    f[:, 6] = np.clip(np.log1p(np.maximum(0.0, ioi_next_b)) / 3.0, 0.0, 2.0).astype(np.float32)
    f[:, 7] = np.clip(np.log1p(np.maximum(0.0, gap_next_s)) / 2.0, 0.0, 2.0).astype(np.float32)
    f[:, 8] = (same_pitch_next_b / 8.0).astype(np.float32)
    f[:, 9] = (next_bass_b / 8.0).astype(np.float32)
    f[:, 10] = chord_sz.astype(np.float32)
    f[:, 11] = chord_rk.astype(np.float32)
    f[:, 12] = is_top.astype(np.float32)
    f[:, 13] = is_bot.astype(np.float32)
    f[:, 14] = dur_over_ioi.astype(np.float32)
    f[:, 15] = np.clip(bib / np.maximum(1.0, bpb), 0.0, 1.0).astype(np.float32)
    f[:, 16] = (dist_db < 1e-3).astype(np.float32)
    f[:, 17] = (dist_int < 1e-3).astype(np.float32)
    f[:, 18] = kf_norm
    f[:, 19] = km_val

    if out_dim >= M2_PASS2_EXTRA_DIM_V3:
        on_q = grid.beats_to_quarters(ob)
        perf_dur_q = np.maximum(
            1.0 / 64.0,
            grid.beats_to_quarters(grid.secs_to_beats(off_sec))
            - grid.beats_to_quarters(grid.secs_to_beats(on_sec)),
        )

        # Local bar quarters_per_beat for remaining quarters in bar
        bar_qpb = np.full(max(1, num_bars), float(max(0.25, seg0.quarters_per_beat)), dtype=np.float64)
        for seg in grid.metre_segments:
            lo_b = max(0, seg.start_bar)
            hi_b = min(num_bars, seg.end_bar)
            if hi_b > lo_b:
                bar_qpb[lo_b:hi_b] = float(max(0.25, seg.quarters_per_beat))
        note_qpb = np.empty(n, dtype=np.float64)
        if np.any(neg_bar):
            note_qpb[neg_bar] = float(max(0.25, seg0.quarters_per_beat))
        if np.any(pos_bar):
            b_cl_q = np.minimum(bar_idx[pos_bar], num_bars - 1)
            note_qpb[pos_bar] = bar_qpb[b_cl_q]
        bar_rem_q = np.maximum(1.0 / 32.0, np.maximum(0.0, bpb - bib) * note_qpb)

        next_same_staff_gap_q = np.full(n, 4.0, dtype=np.float64)
        next_prox_gap_q = np.full(n, 4.0, dtype=np.float64)
        has_next_same = np.zeros(n, dtype=np.float64)

        for s_id in (0, 1):
            s_idx = np.flatnonzero(st == s_id)
            if s_idx.size == 0:
                continue
            sub_ord = np.lexsort((pitches[s_idx], ob_key[s_idx]))
            s_idx = s_idx[sub_ord]
            s_keys = ob_key[s_idx]
            m_s = s_idx.size
            split_pts = np.flatnonzero(np.diff(s_keys) != 0) + 1
            starts = np.concatenate(([0], split_pts))
            ends = np.concatenate((split_pts, [m_s]))
            n_grp = starts.size
            grp_id = np.repeat(np.arange(n_grp, dtype=np.int64), ends - starts)
            grp_sizes = ends - starts
            grp_q = grid.beats_to_quarters(np.add.reduceat(ob[s_idx], starts) / grp_sizes)

            if n_grp > 1:
                g_gap_next = np.maximum(1.0 / 32.0, np.diff(grp_q))
                mask_next = grp_id < (n_grp - 1)
                idx_next = s_idx[mask_next]
                gid_next = grp_id[mask_next]
                next_same_staff_gap_q[idx_next] = g_gap_next[gid_next]
                has_next_same[idx_next] = 1.0

                # Nearest future pitch-proximate (|dp| <= 7 or octave) onset gap on same staff
                p_list = pitches.tolist()
                s_idx_l = s_idx.tolist()
                grp_q_l = grp_q.tolist()
                grp_pitch_lists = [
                    [p_list[s_idx_l[k]] for k in range(int(starts[g]), int(ends[g]))]
                    for g in range(n_grp)
                ]
                for g in range(n_grp - 1):
                    q_cur = grp_q_l[g]
                    a0, a1 = int(starts[g]), int(ends[g])
                    max_g2 = min(n_grp, g + 33)
                    for pos_s in range(a0, a1):
                        ni = s_idx_l[pos_s]
                        p_i = p_list[ni]
                        found_q = float(next_same_staff_gap_q[ni])
                        for g2 in range(g + 1, max_g2):
                            dq_cand = grp_q_l[g2] - q_cur
                            if dq_cand > 32.0:
                                break
                            for p_c in grp_pitch_lists[g2]:
                                dp_c = p_c - p_i
                                if dp_c < 0:
                                    dp_c = -dp_c
                                if dp_c <= 7 or (dp_c > 0 and (dp_c % 12) == 0):
                                    found_q = dq_cand if dq_cand > (1.0 / 32.0) else (1.0 / 32.0)
                                    break
                            else:
                                continue
                            break
                        next_prox_gap_q[ni] = found_q

        ped_ov = np.zeros(n, dtype=np.float64)
        if pedals:
            t_min = float(np.min(on_sec)) - 5.0
            t_max = float(np.max(off_sec)) + 5.0
            loc_p = sorted(
                (
                    (float(p.onset_sec), float(p.offset_sec))
                    for p in pedals
                    if p.offset_sec >= t_min and p.onset_sec <= t_max and p.offset_sec > p.onset_sec
                ),
                key=lambda iv: (iv[0], iv[1]),
            )
            if loc_p:
                import heapq

                order = np.argsort(on_sec, kind="mergesort")
                active: List[Tuple[float, float]] = []
                p_idx = 0
                n_p = len(loc_p)
                for ni_np in order:
                    ni = int(ni_np)
                    ns = float(on_sec[ni])
                    ne = float(off_sec[ni])
                    if ne <= ns:
                        continue
                    while active and active[0][0] <= ns:
                        heapq.heappop(active)
                    while p_idx < n_p and loc_p[p_idx][0] < ne:
                        po_s, po_e = loc_p[p_idx]
                        p_idx += 1
                        if po_e > ns:
                            heapq.heappush(active, (po_e, po_s))
                    if active:
                        ov_sum = 0.0
                        for po_e, po_s in active:
                            lo = ns if ns > po_s else po_s
                            hi = ne if ne < po_e else po_e
                            if hi > lo:
                                ov_sum += hi - lo
                        ped_ov[ni] = min(1.0, ov_sum / max(0.02, float(dur_sec[ni])))

        on0_q = float(on_q[0]) if n > 0 else 0.0
        f[:, 20] = (np.log2(np.clip(next_same_staff_gap_q, 1.0 / 32.0, 32.0)) / 5.0).astype(np.float32)
        f[:, 21] = (np.log2(np.clip(next_prox_gap_q, 1.0 / 32.0, 32.0)) / 5.0).astype(np.float32)
        f[:, 22] = (np.log2(np.clip(bar_rem_q, 1.0 / 32.0, 16.0)) / 4.0).astype(np.float32)
        f[:, 23] = np.sin(2.0 * np.pi * ob_frac).astype(np.float32)
        f[:, 24] = np.cos(2.0 * np.pi * ob_frac).astype(np.float32)
        f[:, 25] = (np.abs(ob_frac - 0.5) <= 0.08).astype(np.float32)
        f[:, 26] = (np.minimum(np.abs(ob_frac - 0.25), np.abs(ob_frac - 0.75)) <= 0.08).astype(np.float32)
        f[:, 27] = (
            np.clip(np.log2(np.maximum(1.0 / 64.0, perf_dur_q) / np.maximum(0.05, next_same_staff_gap_q)), -4.0, 4.0)
            / 4.0
        ).astype(np.float32)
        f[:, 28] = ped_ov.astype(np.float32)
        f[:, 29] = has_next_same.astype(np.float32)
        f[:, 30] = ((pitches.astype(np.float64) - 60.0) / 32.0).astype(np.float32)
        # Keep whole-piece (`window_size=None`) coarse onset unclipped so window slicing resets origin past 1,024q
        f[:, 31] = (
            np.maximum(0.0, (on_q - on0_q) / 128.0).astype(np.float32)
            if window_size is None
            else np.clip((on_q - on0_q) / 128.0, 0.0, 8.0).astype(np.float32)
        )
        f[:, 32] = (np.mod(on_q, 2.0) - 1.0).astype(np.float32)

        eff_sound_dur_q = perf_dur_q
        if out_dim >= M2_PASS2_EXTRA_DIM_V4 or return_aux:
            eff_off_sec, under_ped, _ = compute_effective_sounding_offsets(
                notes[:n],
                pedals,
                offset_semantics=offset_semantics,
                onset_order_keys=ob_key,
                return_details=True,
            )
            eff_sound_dur_q = np.maximum(
                1.0 / 64.0,
                grid.beats_to_quarters(grid.secs_to_beats(eff_off_sec))
                - grid.beats_to_quarters(grid.secs_to_beats(on_sec)),
            )

        if out_dim >= M2_PASS2_EXTRA_DIM_V4:
            f[:, 33] = (np.clip(np.log2(eff_sound_dur_q), -4.0, 5.0) / 5.0).astype(np.float32)
            f[:, 34] = (np.clip(np.log2(eff_sound_dur_q / np.maximum(1.0 / 64.0, perf_dur_q)), 0.0, 6.0) / 6.0).astype(np.float32)
            f[:, 35] = (np.clip(eff_sound_dur_q / np.maximum(0.25, bar_rem_q), 0.0, 4.0) / 4.0).astype(np.float32)
            f[:, 36] = np.where(
                has_next_same > 0.5,
                np.clip(eff_sound_dur_q / np.maximum(0.125, next_same_staff_gap_q), 0.0, 4.0) / 4.0,
                0.0,
            ).astype(np.float32)
            f[:, 37] = under_ped.astype(np.float32)
        if out_dim >= M2_PASS2_EXTRA_DIM_V5:
            assert pass1_unc is not None
            f[:, 38:43] = np.asarray(pass1_unc, dtype=np.float32)[:n]

        if return_aux:
            return extra, {
                "ob": ob.astype(np.float64),
                "on_q": on_q.astype(np.float32),
                "bar_rem_q": bar_rem_q.astype(np.float32),
                "next_same_staff_gap_q": next_same_staff_gap_q.astype(np.float32),
                "has_next_same": (has_next_same > 0.5),
                "eff_sound_dur_q": eff_sound_dur_q.astype(np.float32),
            }

    return extra

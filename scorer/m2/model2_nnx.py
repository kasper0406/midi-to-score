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
from ..types import NoteEvent
from .beatgrid_v2 import BeatGridV2
from .model1_nnx import CoreMLTransformerBlock, precompute_rope_cos_sin, resolve_jnp_dtype
from .vocab import (
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_PASS2_EXTRA_DIM,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_SPELLING_STEPS,
)

NUM_SCALE_CLASSES: int = 3  # 0 = 0.5x, 1 = 1.0x, 2 = 2.0x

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
    input_dim: int = M2_PASS2_DIM  # 84
    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 4
    ffn_mult: int = 4
    voice_dim: int = 32
    voice_lookback: int = M2_VOICE_LOOKBACK  # 32
    full_window_voice_pointer: bool = False
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"


@dataclass(frozen=True)
class Model2Config:
    """Unified configuration for `TwoPassNoteRefinerNNX`."""

    window_notes: int = M2_WINDOW_NOTES  # 512
    pass1_input_dim: int = M2_PASS1_DIM  # 64
    pass2_input_dim: int = M2_PASS2_DIM  # 84
    d_model: int = 192
    num_heads: int = 6
    pass1_layers: int = 3
    pass2_layers: int = 4
    ffn_mult: int = 4
    voice_dim: int = 32
    voice_lookback: int = M2_VOICE_LOOKBACK  # 32
    full_window_voice_pointer: bool = False
    dropout_rate: float = 0.12
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"
    shared_encoder: bool = False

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
        p2_in = (self.d_model + M2_PASS2_EXTRA_DIM) if self.shared_encoder else self.pass2_input_dim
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

        # Duration & pitch spelling heads
        self.duration_head = nnx.Linear(d, NUM_DURATION_CLASSES, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.duration_log_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.spelling_head = nnx.Linear(d, NUM_SPELLING_STEPS, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # Bilinear voice affinity head (zero dynamic gathers!)
        vd = config.voice_dim
        self.voice_q = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.voice_k = nnx.Linear(d, vd, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        if config.full_window_voice_pointer:
            self.voice_dist_bias = nnx.Param(jnp.zeros((NUM_VOICE_DIST_BUCKETS,), dtype=jnp.float32))
        else:
            self.voice_rel_bias = nnx.Param(jnp.zeros((config.voice_lookback,), dtype=jnp.float32))
        self.voice_special_head = nnx.Linear(d, 2, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)  # [new_voice, chord_mate]

        cos, sin = precompute_rope_cos_sin(
            config.window_notes, d // config.num_heads, theta=config.base_rope_theta
        )
        self.rope_cos = nnx.Variable(cos)
        self.rope_sin = nnx.Variable(sin)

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
            aff_ptr = jnp.where(causal_valid, raw_aff + rel_bias[None, :, :], neg_val)
            voice_logits = jnp.concatenate([aff_ptr, aff_special], axis=-1)  # [B, 512, 514]
        else:
            # Static shifted bilinear voice affinity: `[B, N, 32]` + `[B, N, 2]` -> `[B, N, 34]`
            lb = self.config.voice_lookback
            vk_pad = jnp.pad(vk, ((0, 0), (lb, 0), (0, 0)), mode="constant")
            vm_pad = jnp.pad(mask_b, ((0, 0), (lb, 0)), mode="constant", constant_values=False)

            bias = self.voice_rel_bias[...].astype(h.dtype)

            aff_slices = []
            for r in range(1, lb + 1):
                start = lb - r
                k_shift = vk_pad[:, start : start + n, :]
                m_shift = vm_pad[:, start : start + n]
                score_r = jnp.sum(vq * k_shift, axis=-1) * scale + bias[r - 1]
                score_r = jnp.where(m_shift, score_r, neg_val)
                aff_slices.append(score_r)

            aff_lookback = jnp.stack(aff_slices, axis=-1)  # [B, N, 32]
            voice_logits = jnp.concatenate([aff_lookback, aff_special], axis=-1)  # [B, N, 34]

        return {
            "duration_logits": self.duration_head(h),             # [B, 512, 25]
            "duration_log_q": self.duration_log_head(h)[..., 0],  # [B, 512]
            "voice_logits": voice_logits,                         # [B, 512, 34] or [B, 512, 514]
            "spelling_logits": self.spelling_head(h),             # [B, 512, 7]
        }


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
def build_pass2_extra_features(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: Sequence[float] | np.ndarray,
    staff_ids: Sequence[int] | np.ndarray,
    *,
    key_fifths: Optional[int] = None,
    key_mode: Optional[str] = None,
    window_size: Optional[int] = M2_WINDOW_NOTES,
) -> np.ndarray:
    """Compute 20-dim Pass-2 extra features conditioned on Pass-1 quantized onsets & staff IDs.

    Args:
        notes: Time-ordered sequence of `NoteEvent`.
        grid: Active `BeatGridV2`.
        onset_beats: Quantized onset positions in continuous beats (length >= len(notes)).
        staff_ids: Staff assignments in `{0, 1}` where `0 = RH (treble)` and `1 = LH (bass)`.
        key_fifths: Optional Temperley estimated key signature fifths in `[-7, +7]`.
        key_mode: Optional `'major'` or `'minor'`.
        window_size: If an `int` (default `512`), returns `[window_size, 20]` zero-padded/truncated;
            if `None`, returns `[len(notes), 20]` for full-piece inference without window truncation.

    Feature layout (20 dims, all bounded and FP16-safe):
      0. `staff_id` (0.0 RH / 1.0 LH)
      1. `quant_onset_frac_beat` (onset mod 1 beat)
      2. `beats_to_bar_end` (normalized by local `bpb`)
      3. `dp_prev_same_staff` (semitone delta / 24, clipped [-1, 1])
      4. `dp_next_same_staff` (semitone delta / 24, clipped [-1, 1])
      5. `ioi_prev_same_staff` (log1p(beats) / 3)
      6. `ioi_next_same_staff` (log1p(beats) / 3)
      7. `gap_to_next_same_staff_onset_sec` (log1p(sec) / 2)
      8. `same_pitch_next_onset_beats` (beats until next identical MIDI pitch, capped 8 / 8)
      9. `next_bass_onset_beats` (beats until next low-register <55 onset, capped 8 / 8)
     10. `chord_size_same_staff` (min(size, 6) / 6)
     11. `chord_rank_same_staff` (0..1 bottom-to-top within simultaneous same-staff chord)
     12. `is_chord_top_same_staff` (0/1)
     13. `is_chord_bottom_same_staff` (0/1)
     14. `dur_over_ioi_next_same_staff` (ratio of sounding dur to next same-staff IOI, clipped [0, 4] / 4)
     15. `onset_in_bar_frac` (beat_in_bar / bpb)
     16. `is_downbeat_quant` (0/1 if quantized onset on bar beat 0)
     17. `is_onbeat_quant` (0/1 if quantized onset on integer beat)
     18. `piece_key_fifths_norm` (Temperley key_fifths / 7.0)
     19. `piece_key_mode` (0.0 major / 1.0 minor)
    """
    n_notes = len(notes)
    n = n_notes if window_size is None else min(n_notes, int(window_size))
    out_rows = n_notes if window_size is None else int(window_size)
    extra = np.zeros((out_rows, M2_PASS2_EXTRA_DIM), dtype=np.float32)
    if n == 0:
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
    time_order = np.argsort(ob_key, kind="mergesort")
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

    return extra

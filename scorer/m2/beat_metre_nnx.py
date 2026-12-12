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
    BM_FEATURE_DIM_V4,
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
MAX_BM_SEGS: int = 6   # Maximum contiguous segment-pooled metre targets per crop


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
    use_transition_heads: bool = False
    grp_chg_calib: Tuple[float, float] = (1.0, 0.0)
    wts_chg_calib: Tuple[float, float] = (1.0, 0.0)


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
        if config.use_transition_heads:
            self.grouping_change_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
            self.written_change_head = nnx.Linear(d, 1, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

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
        out: Dict[str, jax.Array] = {
            "downbeat_logits": self.downbeat_head(h)[..., 0],     # [B, 1024]
            "grouping_logits": self.grouping_head(h),             # [B, 1024, 10]
            "written_ts_logits": self.written_ts_head(h),         # [B, 1024, 18]
            "octave_logits": self.octave_head(h),                 # [B, 1024, 3]
        }
        if self.config.use_transition_heads:
            out["grouping_change_logits"] = self.grouping_change_head(h)[..., 0]  # [B, 1024]
            out["written_change_logits"] = self.written_change_head(h)[..., 0]    # [B, 1024]
        return out


# ---------------------------------------------------------------------------
# Beat-Synchronous Feature Extraction (`notes, pedals, beats_sec, m1_preds -> [N, 48]`)
# ---------------------------------------------------------------------------
def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(1e-12, np.sum(e, axis=-1, keepdims=True))).astype(np.float32)


def _bidirectional_lag_cosine(vecs: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """Compute bidirectional cosine similarity `[N, len(lags)]` for row vectors `vecs[N, D]`."""
    n = vecs.shape[0]
    out = np.zeros((n, len(lags)), dtype=np.float32)
    if n < 2:
        return out
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    u = np.where(norms > 1e-4, vecs / np.maximum(1e-4, norms), 0.0)
    for col, lag in enumerate(lags):
        if lag >= n:
            continue
        dot = np.sum(u[lag:] * u[:-lag], axis=1)
        sim_sum = np.zeros(n, dtype=np.float64)
        sim_cnt = np.zeros(n, dtype=np.float64)
        sim_sum[lag:] += dot
        sim_cnt[lag:] += 1.0
        sim_sum[:-lag] += dot
        sim_cnt[:-lag] += 1.0
        out[:, col] = np.where(sim_cnt > 0.0, sim_sum / np.maximum(1.0, sim_cnt), 0.0).astype(np.float32)
    return out


def extract_beat_sync_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    *,
    feature_dim: int = BM_FEATURE_DIM,
    start_beat_index: int = 0,
) -> np.ndarray:
    """Extract `[N_beats, feature_dim]` (`48` v3 or `96` v4) beat-synchronous symbolic & Model-1 summary features.

    Channels (`48` base + `48` v4 expanded when `feature_dim >= 96`):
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
      - `48..55`: accompaniment-contour lag similarity (`lags 1, 2, 3, 4, 6, 8, 12, 16`)
      - `56..63`: rhythm-histogram lag similarity (`lags 1, 2, 3, 4, 6, 8, 12, 16`)
      - `64..65`: extended chroma cosine similarity (`lags 12, 16`)
      - `66..69`: functional bass `V->I`, `I->V`, `IV->I` arrivals & signed bass leap
      - `70..73`: pre-beat rest flag, pre-beat gap ratio, pickup candidate flag, opening decay
      - `74..81`: quantized IOI entropy (local/piece) x absolute `log(IBI)` percentiles (`p10, p50, p90`) & density
      - `82..89`: neighbor salience contrasts (count, bass vel, chord, agogic), 1/2-beat chroma novelty, syncopation, melody delta
      - `90..95`: extended M1 summaries (subbeat mid/thirds/on-beat, IBI 1x/0.5x/2x support)
    """
    dim = max(BM_FEATURE_DIM, int(feature_dim))
    n_b = len(beats_sec)
    feats = np.zeros((n_b, dim), dtype=np.float32)
    if n_b == 0:
        return feats
    want_v4 = dim >= BM_FEATURE_DIM_V4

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
    bass_min_pitch = np.full(n_b, -1, dtype=np.int32)
    treb_max_pitch = np.full(n_b, -1, dtype=np.int32)
    accomp_vec = np.zeros((n_b, 8), dtype=np.float64) if want_v4 else None
    rhythm_vec = np.zeros((n_b, 8), dtype=np.float64) if want_v4 else None
    ioi_hist = np.zeros((n_b, 8), dtype=np.float64) if want_v4 else None
    distinct_on_cnt = np.zeros((n_b,), dtype=np.float64) if want_v4 else None
    pre_gap_sec = np.zeros((n_b,), dtype=np.float64) if want_v4 else None
    offbeat_frac = np.zeros((n_b,), dtype=np.float64) if want_v4 else None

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
        order = np.argsort(on_arr, kind="stable")
        on_s = on_arr[order]
        off_s = off_arr[order]
        dur_s = np.maximum(0.02, off_s - on_s)
        pit_s = pit_arr[order]
        vel_s = vel_arr[order]

        # Precompute beat interval bounds [b_i - 0.08*ibi, b_i + 0.92*ibi)
        win_lo = b_arr - 0.08 * ibis
        win_hi = b_arr + 0.92 * ibis
        idx_lo = np.searchsorted(on_s, win_lo, side="left")
        idx_hi = np.searchsorted(on_s, win_hi, side="left")

        bin_centers = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
        ter_centers = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
        # 8 quantized log2(IOI/IBI) bin edges covering 1/8, 1/6, 1/4, 1/3, 1/2, 2/3, 1, >=2 beats
        ioi_bin_edges = np.array([-2.8, -2.3, -1.8, -1.3, -0.8, -0.35, 0.35], dtype=np.float64)
        max_off_prefix = np.maximum.accumulate(off_s) if want_v4 else None

        on_l = on_s.tolist()
        dur_l = dur_s.tolist()
        pit_l = pit_s.tolist()
        vel_l = vel_s.tolist()
        pcs_l = (pit_s % 12).tolist()
        b_l = b_arr.tolist()
        ibi_l = ibis.tolist()
        idx_lo_l = idx_lo.tolist()
        idx_hi_l = idx_hi.tolist()

        if want_v4 and pre_gap_sec is not None:
            prev_idx = np.searchsorted(on_s, b_arr - 0.05 * ibis, side="left") - 1
            has_prev = prev_idx >= 0
            safe_p = np.maximum(0, prev_idx)
            last_act = (
                np.maximum(on_s[safe_p], max_off_prefix[safe_p])
                if max_off_prefix is not None
                else on_s[safe_p]
            )
            pre_gap_sec[:] = np.where(has_prev, np.maximum(0.0, b_arr - last_act), 2.0 * ibis)

        _exp = math.exp
        _log1p = math.log1p
        _log2 = math.log2
        _sqrt = math.sqrt
        bin_centers_t = (0.0, 0.25, 0.5, 0.75)
        ter_centers_t = (0.0, 1.0 / 3.0, 2.0 / 3.0)
        inv_gauss = -0.5 / (0.065 * 0.065)
        e0, e1, e2, e3, e4, e5, e6 = -2.8, -2.3, -1.8, -1.3, -0.8, -0.35, 0.35

        for i in range(n_b):
            lo = idx_lo_l[i]
            hi = idx_hi_l[i]
            if hi <= lo:
                feats[i, 31] = 0.5
                continue

            ibi_i = ibi_l[i]
            bt_i = b_l[i]
            cnt = hi - lo
            near_tol = 0.04 if 0.15 * ibi_i < 0.04 else 0.15 * ibi_i

            bass_cnt = 0
            mid_cnt = 0
            treb_cnt = 0
            near_cnt = 0
            near_vel_max = -1.0
            near_bass_max = -1.0
            chord_cnt = 0
            max_dur = 0.0
            min_p = 1000
            bass_min_p = 1000
            bass_sum = 0
            mid_sum = 0
            treb_max_p = -1

            distinct_iois: List[float] = []
            prev_on = on_l[lo]
            cur_gf = ((prev_on - bt_i) / ibi_i) % 1.0
            cur_gw = vel_l[lo]
            n_groups = 1
            gf_list: List[float] = []
            gw_list: List[float] = []

            ch_row = [0.0] * 12

            for j in range(lo, hi):
                on_j = on_l[j]
                dur_j = dur_l[j]
                pit_j = pit_l[j]
                vel_j = vel_l[j]

                if j > lo:
                    d_on = on_j - prev_on
                    if d_on > 0.032:
                        distinct_iois.append(d_on)
                    if d_on > 0.030:
                        gf_list.append(cur_gf)
                        gw_list.append(cur_gw)
                        cur_gf = ((on_j - bt_i) / ibi_i) % 1.0
                        cur_gw = vel_j
                        n_groups += 1
                    elif vel_j > cur_gw:
                        cur_gw = vel_j
                    prev_on = on_j

                if dur_j > max_dur:
                    max_dur = dur_j
                if pit_j < min_p:
                    min_p = pit_j

                is_bass = pit_j < 55
                if is_bass:
                    bass_cnt += 1
                    bass_sum += pit_j
                    if pit_j < bass_min_p:
                        bass_min_p = pit_j
                elif pit_j < 72:
                    mid_cnt += 1
                    mid_sum += pit_j
                else:
                    treb_cnt += 1
                    if pit_j > treb_max_p:
                        treb_max_p = pit_j

                dt = on_j - bt_i
                if dt < 0.0:
                    dt = -dt
                if dt <= near_tol:
                    near_cnt += 1
                    if vel_j > near_vel_max:
                        near_vel_max = vel_j
                    if is_bass and vel_j > near_bass_max:
                        near_bass_max = vel_j
                if dt <= 0.045:
                    chord_cnt += 1

                r_dur = _sqrt(dur_j / ibi_i)
                if r_dur < 0.3:
                    r_dur = 0.3
                elif r_dur > 2.0:
                    r_dur = 2.0
                ch_row[pcs_l[j]] += vel_j * r_dur

            gf_list.append(cur_gf)
            gw_list.append(cur_gw)
            chroma[i] = ch_row

            feats[i, 4] = _log1p(cnt) / 3.0
            feats[i, 5] = _log1p(bass_cnt) / 2.5
            feats[i, 6] = _log1p(mid_cnt) / 2.5
            feats[i, 7] = _log1p(treb_cnt) / 2.5
            if near_bass_max >= 0.0:
                feats[i, 8] = near_bass_max
            if near_vel_max >= 0.0:
                feats[i, 9] = near_vel_max
            feats[i, 10] = _log1p(chord_cnt) / 2.5

            if distinct_iois:
                if len(distinct_iois) == 1:
                    min_ioi = med_ioi = distinct_iois[0]
                else:
                    distinct_iois.sort()
                    min_ioi = distinct_iois[0]
                    mid_pos = len(distinct_iois) // 2
                    med_ioi = (
                        distinct_iois[mid_pos]
                        if (len(distinct_iois) & 1)
                        else 0.5 * (distinct_iois[mid_pos - 1] + distinct_iois[mid_pos])
                    )
                v11 = _log2(0.04 if (min_ioi / ibi_i) < 0.04 else (min_ioi / ibi_i)) / 3.0
                v12 = _log2(0.04 if (med_ioi / ibi_i) < 0.04 else (med_ioi / ibi_i)) / 3.0
                feats[i, 11] = -1.5 if v11 < -1.5 else (0.5 if v11 > 0.5 else v11)
                feats[i, 12] = -1.5 if v12 < -1.5 else (0.5 if v12 > 0.5 else v12)
            else:
                feats[i, 11] = 0.0
                feats[i, 12] = 0.0

            v13 = _log2(0.08 if (max_dur / ibi_i) < 0.08 else (max_dur / ibi_i)) / 3.0
            feats[i, 13] = -1.0 if v13 < -1.0 else (1.5 if v13 > 1.5 else v13)

            w_tot = sum(gw_list)
            if w_tot < 1e-4:
                w_tot = 1e-4

            hb0 = hb1 = hb2 = hb3 = 0.0
            ht0 = ht1 = ht2 = 0.0
            for gf, gw in zip(gf_list, gw_list):
                d0 = gf
                if d0 > 0.5:
                    d0 = 1.0 - d0
                d1 = abs(gf - 0.25)
                if d1 > 0.5:
                    d1 = 1.0 - d1
                d2 = abs(gf - 0.5)
                if d2 > 0.5:
                    d2 = 1.0 - d2
                d3 = abs(gf - 0.75)
                if d3 > 0.5:
                    d3 = 1.0 - d3
                hb0 += _exp(inv_gauss * d0 * d0) * gw
                hb1 += _exp(inv_gauss * d1 * d1) * gw
                hb2 += _exp(inv_gauss * d2 * d2) * gw
                hb3 += _exp(inv_gauss * d3 * d3) * gw

                dt1 = abs(gf - ter_centers_t[1])
                if dt1 > 0.5:
                    dt1 = 1.0 - dt1
                dt2 = abs(gf - ter_centers_t[2])
                if dt2 > 0.5:
                    dt2 = 1.0 - dt2
                ht0 += _exp(inv_gauss * d0 * d0) * gw
                ht1 += _exp(inv_gauss * dt1 * dt1) * gw
                ht2 += _exp(inv_gauss * dt2 * dt2) * gw

            hb0 /= w_tot
            hb1 /= w_tot
            hb2 /= w_tot
            hb3 /= w_tot
            ht0 /= w_tot
            ht1 /= w_tot
            ht2 /= w_tot
            if hb0 > 1.0:
                hb0 = 1.0
            if hb1 > 1.0:
                hb1 = 1.0
            if hb2 > 1.0:
                hb2 = 1.0
            if hb3 > 1.0:
                hb3 = 1.0
            if ht0 > 1.0:
                ht0 = 1.0
            if ht1 > 1.0:
                ht1 = 1.0
            if ht2 > 1.0:
                ht2 = 1.0

            feats[i, 14] = hb0
            feats[i, 15] = hb1
            feats[i, 16] = hb2
            feats[i, 17] = hb3
            feats[i, 18] = ht0
            feats[i, 19] = ht1
            feats[i, 20] = ht2
            v21 = (feats[i, 15] + feats[i, 16] + feats[i, 17]) - (feats[i, 19] + feats[i, 20])
            feats[i, 21] = -1.0 if v21 < -1.0 else (1.0 if v21 > 1.0 else v21)

            v31 = (min_p - 21.0) / 87.0
            feats[i, 31] = 0.0 if v31 < 0.0 else (1.0 if v31 > 1.0 else v31)
            if bass_cnt > 0:
                bass_root_pc[i] = bass_min_p % 12
                bass_min_pitch[i] = bass_min_p
            if treb_cnt > 0:
                treb_max_pitch[i] = treb_max_p

            if want_v4:
                assert accomp_vec is not None and rhythm_vec is not None and ioi_hist is not None
                assert distinct_on_cnt is not None and offbeat_frac is not None
                distinct_on_cnt[i] = float(n_groups)
                offbeat_frac[i] = float(1.0 - (near_cnt / cnt))
                b_mean = ((bass_sum / bass_cnt) - 21.0) / 87.0 if bass_cnt > 0 else 0.0
                b_min_n = (float(bass_min_pitch[i]) - 21.0) / 87.0 if bass_min_pitch[i] >= 0 else 0.0
                m_mean = ((mid_sum / mid_cnt) - 21.0) / 87.0 if mid_cnt > 0 else 0.0
                accomp_vec[i, 0] = b_mean
                accomp_vec[i, 1] = b_min_n
                accomp_vec[i, 2] = m_mean
                accomp_vec[i, 3] = float(feats[i, 5])
                accomp_vec[i, 4] = float(feats[i, 6])
                accomp_vec[i, 5] = float(feats[i, 7])
                accomp_vec[i, 6] = float(feats[i, 10])
                accomp_vec[i, 7] = float(feats[i, 9])
                rhythm_vec[i, 0] = hb0
                rhythm_vec[i, 1] = hb1
                rhythm_vec[i, 2] = hb2
                rhythm_vec[i, 3] = hb3
                rhythm_vec[i, 4] = ht0
                rhythm_vec[i, 5] = ht1
                rhythm_vec[i, 6] = ht2
                rhythm_vec[i, 7] = _log1p(n_groups) / 2.5
                if distinct_iois:
                    ih_row = ioi_hist[i]
                    for d_on in distinct_iois:
                        r_ioi = d_on / ibi_i
                        lr = _log2(0.03 if r_ioi < 0.03 else r_ioi)
                        if lr <= e0:
                            b_k = 0
                        elif lr <= e1:
                            b_k = 1
                        elif lr <= e2:
                            b_k = 2
                        elif lr <= e3:
                            b_k = 3
                        elif lr <= e4:
                            b_k = 4
                        elif lr <= e5:
                            b_k = 5
                        elif lr <= e6:
                            b_k = 6
                        else:
                            b_k = 7
                        ih_row[b_k] += 1.0
                else:
                    # Single onset group -> >= 1 beat IOI (bin 6)
                    ioi_hist[i, 6] += 1.0

    # Sustain pedal resets & held fraction per beat (channels 22..23)
    if pedals:
        valid_p = [p for p in pedals if math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec) and p.offset_sec > p.onset_sec]
        if valid_p:
            p_on = np.array([p.onset_sec for p in valid_p], dtype=np.float64)
            p_off = np.array([p.offset_sec for p in valid_p], dtype=np.float64)
            if len(valid_p) * n_b <= 500_000:
                tols = np.maximum(0.05, 0.20 * ibis)[:, None]
                b_col = b_arr[:, None]
                resets = np.count_nonzero(np.abs(p_on[None, :] - b_col) <= tols, axis=1) + np.count_nonzero(
                    np.abs(p_off[None, :] - b_col) <= tols, axis=1
                )
                feats[:, 22] = np.minimum(1.0, resets.astype(np.float64) / 2.0).astype(np.float32)
                ov = np.maximum(
                    0.0,
                    np.minimum((b_arr + ibis)[:, None], p_off[None, :]) - np.maximum(b_col, p_on[None, :]),
                )
                feats[:, 23] = np.minimum(1.0, np.sum(ov, axis=1) / np.maximum(1e-4, ibis)).astype(np.float32)
            else:
                for i in range(n_b):
                    bt_i = float(b_arr[i])
                    ibi_i = float(ibis[i])
                    tol = max(0.05, 0.20 * ibi_i)
                    resets_i = int(np.count_nonzero(np.abs(p_on - bt_i) <= tol)) + int(
                        np.count_nonzero(np.abs(p_off - bt_i) <= tol)
                    )
                    feats[i, 22] = min(1.0, float(resets_i) / 2.0)
                    ov_i = np.maximum(0.0, np.minimum(bt_i + ibi_i, p_off) - np.maximum(bt_i, p_on))
                    feats[i, 23] = float(min(1.0, float(np.sum(ov_i)) / max(1e-4, ibi_i)))

    # Beat-to-beat chroma cosine similarity at lags 1, 2, 3, 4, 6, 8 (channels 24..29)
    cnorm = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma_u = np.where(cnorm > 1e-4, chroma / np.maximum(1e-4, cnorm), 0.0)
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

    # Bass root-class change flag (channel 30) + optional v4 functional bass arrivals (channels 66..69)
    last_root = -1
    last_bass_p = -1
    for i in range(n_b):
        if bass_root_pc[i] >= 0:
            if last_root < 0 or bass_root_pc[i] != last_root:
                feats[i, 30] = 1.0
            if want_v4 and last_root >= 0:
                diff_pc = (last_root - int(bass_root_pc[i])) % 12
                if diff_pc == 7:
                    feats[i, 66] = 1.0  # V -> I descending-5th bass resolution
                elif diff_pc == 5:
                    feats[i, 67] = 1.0  # ascending-5th / descending-4th (I -> V or IV -> I)
                if last_bass_p >= 0 and bass_min_pitch[i] >= 0:
                    if last_bass_p - int(bass_min_pitch[i]) >= 5:
                        feats[i, 68] = 1.0  # strong bass register drop onto structural beat
                    feats[i, 69] = float(np.clip((bass_min_pitch[i] - last_bass_p) / 24.0, -1.0, 1.0))
            last_root = int(bass_root_pc[i])
            if bass_min_pitch[i] >= 0:
                last_bass_p = int(bass_min_pitch[i])

    # Expanded v4 beat-synchronous symbolic features (channels 48..89)
    if want_v4:
        assert accomp_vec is not None and rhythm_vec is not None and ioi_hist is not None
        assert distinct_on_cnt is not None and pre_gap_sec is not None and offbeat_frac is not None
        lags_v4 = (1, 2, 3, 4, 6, 8, 12, 16)
        # 48..55: Accompaniment-contour lag similarity (centered per-piece for texture contrast)
        acc_c = accomp_vec - np.mean(accomp_vec, axis=0, keepdims=True)
        feats[:, 48:56] = _bidirectional_lag_cosine(acc_c, lags_v4)
        # 56..63: Rhythm-histogram lag similarity
        feats[:, 56:64] = _bidirectional_lag_cosine(rhythm_vec, lags_v4)
        # 64..65: Extended chroma cosine similarity at lags 12, 16
        feats[:, 64:66] = _bidirectional_lag_cosine(chroma, (12, 16))

        # 70..73: Pre-beat rest / gap / pickup flags & opening decay (respecting piece-level start_beat_index!)
        gap_ratio = pre_gap_sec / np.maximum(0.08, ibis)
        feats[:, 70] = (gap_ratio >= 0.45).astype(np.float32)
        feats[:, 71] = np.clip(gap_ratio / 2.0, 0.0, 1.0).astype(np.float32)
        s_off = max(0, int(start_beat_index))
        if s_off < 4:
            for i in range(min(4 - s_off, n_b - 1)):
                # Opening pickup candidate: lighter texture/velocity than immediately following beat
                if feats[i, 9] < feats[i + 1, 9] - 0.08 or (feats[i, 5] < 0.05 and feats[i + 1, 5] > 0.20):
                    feats[i, 72] = 1.0
        feats[:, 73] = np.exp(-(np.arange(n_b, dtype=np.float64) + float(s_off)) / 4.0).astype(np.float32)

        # 74..81: Quantized IOI entropy x absolute log(IBI) percentiles & density interaction
        log_ibi_abs = np.clip(np.log2(ibis / 0.625) / 2.5, -1.2, 1.2)
        p10, p50, p90 = np.percentile(log_ibi_abs, [10, 50, 90])
        inv_log8 = 1.0 / math.log(8.0)

        cs_ioi = np.zeros((n_b + 1, 8), dtype=np.float64)
        np.cumsum(ioi_hist, axis=0, out=cs_ioi[1:])
        idx_b = np.arange(n_b)
        lo_e = np.maximum(0, idx_b - 2)
        hi_e = np.minimum(n_b, idx_b + 3)
        win_h = cs_ioi[hi_e] - cs_ioi[lo_e]
        win_tot = np.maximum(1.0, np.sum(win_h, axis=1, keepdims=True))
        wp = win_h / win_tot
        loc_ent = -np.sum(np.where(wp > 1e-9, wp * np.log(np.maximum(1e-9, wp)), 0.0), axis=1) * inv_log8
        # Canonicalize IEEE-754 -0.0 -> +0.0 after np.clip (np.clip preserves -0.0 in NumPy).
        loc_ent = np.where(loc_ent == 0.0, 0.0, np.clip(loc_ent, 0.0, 1.0))

        piece_h = np.sum(ioi_hist, axis=0)
        piece_p = piece_h / max(1.0, float(np.sum(piece_h)))
        piece_ent = float(-np.sum(np.where(piece_p > 1e-9, piece_p * np.log(np.maximum(1e-9, piece_p)), 0.0)) * inv_log8)
        piece_ent = 0.0 if piece_ent == 0.0 else float(np.clip(piece_ent, 0.0, 1.0))
        mean_d_on = float(np.mean(distinct_on_cnt))

        feats[:, 74] = loc_ent.astype(np.float32)
        feats[:, 75] = piece_ent
        feats[:, 76] = 0.0 if float(p10) == 0.0 else float(p10)
        feats[:, 77] = 0.0 if float(p50) == 0.0 else float(p50)
        feats[:, 78] = 0.0 if float(p90) == 0.0 else float(p90)
        loc_ent_p50 = np.clip(loc_ent * p50, -1.5, 1.5)
        feats[:, 79] = np.where(loc_ent_p50 == 0.0, 0.0, loc_ent_p50).astype(np.float32)
        piece_ent_p50 = float(np.clip(piece_ent * p50, -1.5, 1.5))
        feats[:, 80] = 0.0 if piece_ent_p50 == 0.0 else piece_ent_p50
        raw_81 = float(np.clip(math.log2(med_ibi / 0.625) * (mean_d_on - 2.0) / 4.0, -1.5, 1.5))
        feats[:, 81] = 0.0 if raw_81 == 0.0 else raw_81

        # 82..89: Multi-beat neighbor salience contrasts, harmonic novelty, syncopation & melody delta
        def _nb_contrast(arr_1d: np.ndarray) -> np.ndarray:
            if n_b < 2:
                return np.zeros(n_b, dtype=np.float32)
            left = np.concatenate(([arr_1d[0]], arr_1d[:-1]))
            right = np.concatenate((arr_1d[1:], [arr_1d[-1]]))
            return np.clip(arr_1d - 0.5 * (left + right), -1.5, 1.5).astype(np.float32)

        feats[:, 82] = _nb_contrast(feats[:, 4].astype(np.float64))
        feats[:, 83] = _nb_contrast(feats[:, 8].astype(np.float64))
        feats[:, 84] = _nb_contrast(feats[:, 10].astype(np.float64))
        feats[:, 85] = _nb_contrast(feats[:, 13].astype(np.float64))
        if n_b >= 2:
            c1 = np.sum(chroma_u[1:] * chroma_u[:-1], axis=1)
            feats[1:, 86] = np.clip(1.0 - c1, 0.0, 1.0).astype(np.float32)
        if n_b >= 4:
            ch_prev2 = chroma[:-3] + chroma[1:-2]
            ch_next2 = chroma[2:-1] + chroma[3:]
            pn2 = np.linalg.norm(ch_prev2, axis=1)
            nn2 = np.linalg.norm(ch_next2, axis=1)
            ok2 = (pn2 > 1e-4) & (nn2 > 1e-4)
            c2 = np.ones(n_b - 3, dtype=np.float64)
            c2[ok2] = np.sum(ch_prev2[ok2] * ch_next2[ok2], axis=1) / (pn2[ok2] * nn2[ok2])
            feats[2:-1, 87] = np.clip(1.0 - c2, 0.0, 1.0).astype(np.float32)
        feats[:, 88] = np.clip(offbeat_frac, 0.0, 1.0).astype(np.float32)
        last_tp = -1
        for i in range(n_b):
            if treb_max_pitch[i] >= 0:
                if last_tp >= 0:
                    feats[i, 89] = float(np.clip((treb_max_pitch[i] - last_tp) / 12.0, -1.0, 1.0))
                last_tp = int(treb_max_pitch[i])

    # Optional Model 1 pooled summary features (channels 32..47, + 90..95 when feature_dim >= 96)
    if m1_preds is not None:
        _fill_m1_summary_features(feats, b_arr, m1_preds)

    if np.any(feats == 0.0):
        feats[feats == 0.0] = 0.0
    return feats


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
    return val if (math.isfinite(val) and val > 0.0) else 0.0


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
    d = float(timeline_origin_sec)
    if not math.isfinite(d) or d < 0.0:
        d = 0.0
    compact["timeline_origin_sec"] = np.asarray(d, dtype=np.float64)
    return compact


def _fill_m1_summary_features(
    feats: np.ndarray,
    beats_sec: np.ndarray,
    m1_preds: Dict[str, np.ndarray],
) -> None:
    """Populate channels `32..47` (+ `90..95` for 96-dim v4) from Model 1 frame/token predictions."""
    n_b = len(beats_sec)
    if n_b == 0:
        return
    b_arr = np.asarray(beats_sec, dtype=np.float64)
    m1_origin = _m1_timeline_origin_sec(m1_preds)
    b_m1 = np.round(np.maximum(0.0, b_arr - m1_origin), 12)
    if n_b >= 2:
        raw_ibis = np.maximum(0.08, np.diff(b_arr))
        ibis = np.concatenate((raw_ibis, [raw_ibis[-1]]))
    else:
        ibis = np.array([0.5], dtype=np.float64)

    feats[:, 32] = 1.0
    ev_p = m1_preds.get("event_probs")
    n_f = len(ev_p) if (ev_p is not None and len(ev_p) > 0) else 0
    if n_f > 0:
        ev_arr = np.asarray(ev_p)
        f_idx = np.clip(np.rint(np.round(b_m1 * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_f - 1)
        offsets = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
        win_idx = np.clip(f_idx[:, None] + offsets[None, :], 0, n_f - 1)
        feats[:, 33] = np.max(ev_arr[:, 2][win_idx], axis=1).astype(np.float32)
        ev_12 = ev_arr[:, 1] + ev_arr[:, 2]
        feats[:, 34] = np.max(ev_12[win_idx], axis=1).astype(np.float32)

    grp_lg = m1_preds.get("grouping_logits")
    if grp_lg is not None and len(grp_lg) > 0:
        grp_p = _softmax_np(grp_lg)
        n_t = len(grp_p)
        tok_stride = max(1, int(round(n_f / n_t))) if n_f > 0 else M1_STRIDE
        t_lo = np.clip(np.floor(np.round(b_m1 * FRAME_RATE_HZ / tok_stride, 9)).astype(np.int64), 0, n_t - 1)
        t_hi = np.maximum(
            t_lo + 1,
            np.minimum(n_t, np.ceil(np.round((b_m1 + ibis) * FRAME_RATE_HZ / tok_stride, 9)).astype(np.int64)),
        )
        cs_g = np.zeros((n_t + 1, grp_p.shape[-1]), dtype=np.float64)
        np.cumsum(grp_p, axis=0, dtype=np.float64, out=cs_g[1:])
        feats[:, 35:45] = ((cs_g[t_hi] - cs_g[t_lo]) / (t_hi - t_lo)[:, None]).astype(np.float32)

    wts_lg = m1_preds.get("written_ts_logits")
    if wts_lg is not None and len(wts_lg) > 0:
        wts_p = _softmax_np(wts_lg)
        n_t = len(wts_p)
        n_c = wts_p.shape[-1]
        tok_stride = max(1, int(round(n_f / n_t))) if n_f > 0 else M1_STRIDE
        t_lo = np.clip(np.floor(np.round(b_m1 * FRAME_RATE_HZ / tok_stride, 9)).astype(np.int64), 0, n_t - 1)
        t_hi = np.maximum(
            t_lo + 1,
            np.minimum(n_t, np.ceil(np.round((b_m1 + ibis) * FRAME_RATE_HZ / tok_stride, 9)).astype(np.int64)),
        )
        wts_b = np.zeros((n_t, len(_WTS_DENOM_BUCKETS)), dtype=np.float64)
        for b_i, bucket in enumerate(_WTS_DENOM_BUCKETS):
            valid_ids = [idx for idx in bucket if idx < n_c]
            if valid_ids:
                wts_b[:, b_i] = np.sum(wts_p[:, valid_ids], axis=1, dtype=np.float64)
        cs_w = np.zeros((n_t + 1, len(_WTS_DENOM_BUCKETS)), dtype=np.float64)
        np.cumsum(wts_b, axis=0, out=cs_w[1:])
        feats[:, 45:48] = ((cs_w[t_hi] - cs_w[t_lo]) / (t_hi - t_lo)[:, None]).astype(np.float32)

    # Extended v4 Model 1 octave/subbeat cues (channels 90..95)
    if feats.shape[1] >= BM_FEATURE_DIM_V4:
        sb_p = m1_preds.get("subbeat_probs")
        if sb_p is not None and len(sb_p) > 0:
            sb_arr = np.clip(np.asarray(sb_p, dtype=np.float64), 0.0, 1.0)
            n_sb = len(sb_arr)
            f_on = np.clip(np.rint(np.round(b_m1 * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_sb - 1)
            f_mid = np.clip(np.rint(np.round((b_m1 + 0.5 * ibis) * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_sb - 1)
            f_13 = np.clip(np.rint(np.round((b_m1 + ibis / 3.0) * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_sb - 1)
            f_23 = np.clip(np.rint(np.round((b_m1 + 2.0 * ibis / 3.0) * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_sb - 1)
            feats[:, 90] = sb_arr[f_mid].astype(np.float32)
            feats[:, 91] = (0.5 * (sb_arr[f_13] + sb_arr[f_23])).astype(np.float32)
            feats[:, 92] = sb_arr[f_on].astype(np.float32)

        ibi_p = m1_preds.get("ibi_probs")
        if ibi_p is not None and len(ibi_p) > 0 and ibi_p.shape[-1] == NUM_IBI_BINS and n_b >= 2:
            n_ib = len(ibi_p)
            # Model 1 `ibi_probs[f_i]` predicts the IBI *ending* at beat `i` (incoming interval);
            # beat 0 has no incoming interval and explicitly stays 0.0 (missing-evidence convention).
            f_c = np.clip(np.rint(np.round(b_m1[1:] * FRAME_RATE_HZ, 9)).astype(np.int64), 0, n_ib - 1)
            rows = np.asarray(ibi_p)[f_c]
            cs_r = np.zeros((n_b - 1, NUM_IBI_BINS + 1), dtype=np.float64)
            np.cumsum(rows, axis=1, dtype=np.float64, out=cs_r[:, 1:])
            in_val = np.clip(raw_ibis, float(IBI_BIN_CENTERS_SEC[0]), float(IBI_BIN_CENTERS_SEC[-1]))
            k_1x = np.clip(
                np.rint(24.0 + IBI_BINS_PER_OCTAVE * np.log2(in_val / IBI_BASE_SEC)).astype(np.int64),
                0,
                NUM_IBI_BINS - 1,
            )
            k_half = np.maximum(0, k_1x - 12)
            k_dbl = np.minimum(NUM_IBI_BINS - 1, k_1x + 12)
            row_ar = np.arange(n_b - 1, dtype=np.int64)
            for col_off, k_arr in ((93, k_1x), (94, k_half), (95, k_dbl)):
                lo_k = np.maximum(0, k_arr - 1)
                hi_k = np.minimum(NUM_IBI_BINS, k_arr + 2)
                feats[1:, col_off] = np.clip(cs_r[row_ar, hi_k] - cs_r[row_ar, lo_k], 0.0, 1.0).astype(np.float32)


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


def _resolve_model_transition_calib(
    model: BeatMetreTransformerNNX,
    explicit_calib: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Tuple[float, float]]]:
    """Resolve transition calibration dict from explicit mapping or model config."""
    if isinstance(explicit_calib, Mapping):
        return {
            "grp_chg": _resolve_transition_calib_pair(explicit_calib, "grp_chg", (1.0, 0.0)),
            "wts_chg": _resolve_transition_calib_pair(explicit_calib, "wts_chg", (1.0, 0.0)),
        }
    g_raw = getattr(model.config, "grp_chg_calib", (1.0, 0.0))
    w_raw = getattr(model.config, "wts_chg_calib", (1.0, 0.0))
    g_c = (float(g_raw[0]), float(g_raw[1]))
    w_c = (float(w_raw[0]), float(w_raw[1]))
    if g_c != (1.0, 0.0) or w_c != (1.0, 0.0):
        return {"grp_chg": g_c, "wts_chg": w_c}
    return None


def _predict_beat_metre_from_feats(
    model: BeatMetreTransformerNNX,
    feats: np.ndarray,
    *,
    batch_size: int = 4,
    transition_calibration: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Run BeatMetreTransformerNNX over pre-extracted `[N_beats, feature_dim]` features."""
    n_b = len(feats)
    has_trans_heads = bool(getattr(model.config, "use_transition_heads", False))
    eff_calib = _resolve_model_transition_calib(model, transition_calibration)
    if n_b == 0:
        empty_out: Dict[str, Any] = {
            "downbeat_logits": np.zeros((0,), dtype=np.float32),
            "downbeat_probs": np.zeros((0,), dtype=np.float32),
            "grouping_logits": np.zeros((0, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "grouping_probs": np.zeros((0, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((0, NUM_WRITTEN_TS), dtype=np.float32),
            "written_ts_probs": np.zeros((0, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_logits": np.zeros((0, 3), dtype=np.float32),
            "octave_probs": np.zeros((0, 3), dtype=np.float32),
        }
        if has_trans_heads:
            empty_out["grouping_change_logits"] = np.zeros((0,), dtype=np.float32)
            empty_out["grouping_change_probs"] = np.zeros((0,), dtype=np.float32)
            empty_out["written_change_logits"] = np.zeros((0,), dtype=np.float32)
            empty_out["written_change_probs"] = np.zeros((0,), dtype=np.float32)
        if eff_calib is not None:
            empty_out["transition_calibration"] = eff_calib
        return empty_out

    max_b = int(model.config.max_beats)
    feat_dim = int(model.config.feature_dim)
    hop = max(1, max_b // 2)
    if feats.shape[1] < feat_dim:
        raise ValueError(f"BeatMetreTransformerNNX expects {feat_dim} features, got {feats.shape[1]}")
    if feats.shape[1] > feat_dim:
        feats = feats[:, :feat_dim]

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
    acc_gchg = np.zeros((n_b,), dtype=np.float64) if has_trans_heads else None
    acc_wchg = np.zeros((n_b,), dtype=np.float64) if has_trans_heads else None
    saw_gchg = False
    saw_wchg = False
    acc_w = np.zeros((n_b,), dtype=np.float64)

    use_pure_bm = isinstance(model, nnx.Module) and (_predict_batch_beat_metre is _ORIG_PREDICT_BATCH_BEAT_METRE)
    bm_gdef, bm_state = nnx.split(model) if use_pure_bm else (None, None)
    for b_start in range(0, len(starts), batch_size):
        chunk = starts[b_start : b_start + batch_size]
        real_n = len(chunk)
        xs, ms = [], []
        for s in chunk:
            e = min(n_b, s + max_b)
            ln = e - s
            xw = np.zeros((max_b, feat_dim), dtype=np.float32)
            mw = np.zeros((max_b,), dtype=np.float32)
            xw[:ln] = feats[s:e]
            mw[:ln] = 1.0
            xs.append(xw)
            ms.append(mw)
        pad_b = batch_size
        for b_cap in (1, 2, 4):
            if real_n <= b_cap <= batch_size:
                pad_b = b_cap
                break
        while len(xs) < pad_b:
            xs.append(xs[-1])
            ms.append(ms[-1])
        xb_j = jnp.asarray(np.stack(xs))
        mb_j = jnp.asarray(np.stack(ms))
        out = (
            _pure_predict_batch_beat_metre(bm_gdef, bm_state, xb_j, mb_j)
            if use_pure_bm
            else _predict_batch_beat_metre(model, xb_j, mb_j)
        )
        db_np = np.asarray(out["downbeat_logits"][:real_n], dtype=np.float64)
        grp_np = np.asarray(out["grouping_logits"][:real_n], dtype=np.float64)
        wts_np = np.asarray(out["written_ts_logits"][:real_n], dtype=np.float64)
        oct_np = np.asarray(out["octave_logits"][:real_n], dtype=np.float64)
        gchg_np = np.asarray(out["grouping_change_logits"][:real_n], dtype=np.float64) if "grouping_change_logits" in out else None
        wchg_np = np.asarray(out["written_change_logits"][:real_n], dtype=np.float64) if "written_change_logits" in out else None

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
            if gchg_np is not None:
                if acc_gchg is None:
                    acc_gchg = np.zeros((n_b,), dtype=np.float64)
                acc_gchg[s : s + ln] += gchg_np[i, :ln] * w
                saw_gchg = True
            if wchg_np is not None:
                if acc_wchg is None:
                    acc_wchg = np.zeros((n_b,), dtype=np.float64)
                acc_wchg[s : s + ln] += wchg_np[i, :ln] * w
                saw_wchg = True
            acc_w[s : s + ln] += w

    w_safe = np.maximum(acc_w, 1e-6)
    db_lg = (acc_db / w_safe).astype(np.float32)
    grp_lg = (acc_grp / w_safe[:, None]).astype(np.float32)
    wts_lg = (acc_wts / w_safe[:, None]).astype(np.float32)
    oct_lg = (acc_oct / w_safe[:, None]).astype(np.float32)

    db_p = (1.0 / (1.0 + np.exp(-np.clip(db_lg.astype(np.float64), -30.0, 30.0)))).astype(np.float32)
    preds_out: Dict[str, Any] = {
        "downbeat_logits": db_lg,
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg,
        "grouping_probs": _softmax_np(grp_lg),
        "written_ts_logits": wts_lg,
        "written_ts_probs": _softmax_np(wts_lg),
        "octave_logits": oct_lg,
        "octave_probs": _softmax_np(oct_lg),
    }
    if saw_gchg and acc_gchg is not None:
        gchg_lg = (acc_gchg / w_safe).astype(np.float32)
        preds_out["grouping_change_logits"] = gchg_lg
        preds_out["grouping_change_probs"] = (
            1.0 / (1.0 + np.exp(-np.clip(gchg_lg.astype(np.float64), -30.0, 30.0)))
        ).astype(np.float32)
    if saw_wchg and acc_wchg is not None:
        wchg_lg = (acc_wchg / w_safe).astype(np.float32)
        preds_out["written_change_logits"] = wchg_lg
        preds_out["written_change_probs"] = (
            1.0 / (1.0 + np.exp(-np.clip(wchg_lg.astype(np.float64), -30.0, 30.0)))
        ).astype(np.float32)
    if eff_calib is not None:
        preds_out["transition_calibration"] = eff_calib
    return preds_out


def predict_beat_metre(
    model: BeatMetreTransformerNNX,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]] = None,
    *,
    batch_size: int = 4,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Run BeatMetreTransformerNNX over a full beat sequence (single pass <=1024 beats, Hann stitch if longer)."""
    feat_dim = int(model.config.feature_dim)
    raw_calib = extra.get("transition_calibration") if isinstance(extra, Mapping) else None
    calib = _resolve_model_transition_calib(model, raw_calib if isinstance(raw_calib, Mapping) else None)
    if len(beats_sec) == 0:
        return _predict_beat_metre_from_feats(
            model,
            np.zeros((0, feat_dim), dtype=np.float32),
            batch_size=batch_size,
            transition_calibration=calib,
        )
    feats = extract_beat_sync_features(notes, pedals, beats_sec, m1_preds=m1_preds, feature_dim=feat_dim)
    return _predict_beat_metre_from_feats(model, feats, batch_size=batch_size, transition_calibration=calib)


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
    n_b = len(grid.beats_sec)
    if n_b == 0 or not bm_preds:
        return 0.0

    idx = np.arange(n_b, dtype=np.int64)
    total = 0.0

    # 1. 1x octave log-prob: mean(log(p_octave[:, 1]))
    oct_p = bm_preds.get("octave_probs")
    if oct_p is None and "octave_logits" in bm_preds:
        oct_p = _softmax_np(np.asarray(bm_preds["octave_logits"]))
    if oct_p is not None and len(oct_p) == n_b:
        p_1x = np.clip(np.asarray(oct_p, dtype=np.float64)[:, OCTAVE_ONE], 1e-4, 1.0)
        total += float(octave_weight) * float(np.mean(np.log(p_1x)))

    # 2. Actual beat downbeat alignment: mean(is_db * log(p_db) + (1 - is_db) * log(1 - p_db))
    db_p = bm_preds.get("downbeat_probs")
    if db_p is None and "downbeat_logits" in bm_preds:
        db_lg = np.clip(np.asarray(bm_preds["downbeat_logits"], dtype=np.float64), -30.0, 30.0)
        db_p = 1.0 / (1.0 + np.exp(-db_lg))
    if db_p is not None and len(db_p) == n_b:
        p_db = np.clip(np.asarray(db_p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        is_db = np.zeros((n_b,), dtype=np.float64)
        for di in grid.downbeat_indices:
            if 0 <= int(di) < n_b:
                is_db[int(di)] = 1.0
        db_ll = float(np.mean(is_db * np.log(p_db) + (1.0 - is_db) * np.log(1.0 - p_db)))
        total += float(downbeat_weight) * db_ll

    # 3. Actual per-beat pulse grouping: mean(log(p_grouping[i, grid_grouping[i]]))
    grp_p = bm_preds.get("grouping_probs")
    if grp_p is None and "grouping_logits" in bm_preds:
        grp_p = _softmax_np(np.asarray(bm_preds["grouping_logits"]))
    has_seg_lut = bool(grid.metre_segments and len(grid._beat_seg) == n_b)
    if grp_p is not None and len(grp_p) == n_b:
        p_g = np.clip(np.asarray(grp_p, dtype=np.float64), 1e-4, 1.0)
        n_gc = p_g.shape[-1]
        if has_seg_lut:
            seg_grp = np.array(
                [max(0, min(n_gc - 1, int(s.pulse_grouping_id))) for s in grid.metre_segments],
                dtype=np.int64,
            )
            grid_grp = seg_grp[np.asarray(grid._beat_seg, dtype=np.int64)]
        else:
            grid_grp = np.array(
                [max(0, min(n_gc - 1, int(grid.segment_at_beat(i).pulse_grouping_id))) for i in range(n_b)],
                dtype=np.int64,
            )
        grp_ll = float(np.mean(np.log(p_g[idx, grid_grp])))
        total += float(grouping_weight) * grp_ll

    # 4. Actual per-beat written TS: mean(log(p_written_ts[i, grid_written_ts[i]]))
    wts_p = bm_preds.get("written_ts_probs")
    if wts_p is None and "written_ts_logits" in bm_preds:
        wts_p = _softmax_np(np.asarray(bm_preds["written_ts_logits"]))
    if wts_p is not None and len(wts_p) == n_b:
        p_w = np.clip(np.asarray(wts_p, dtype=np.float64), 1e-4, 1.0)
        n_wc = p_w.shape[-1]
        if has_seg_lut:
            seg_wts = np.array(
                [max(0, min(n_wc - 1, int(s.written_ts_id))) for s in grid.metre_segments],
                dtype=np.int64,
            )
            grid_wts = seg_wts[np.asarray(grid._beat_seg, dtype=np.int64)]
        else:
            grid_wts = np.array(
                [max(0, min(n_wc - 1, int(grid.segment_at_beat(i).written_ts_id))) for i in range(n_b)],
                dtype=np.int64,
            )
        wts_ll = float(np.mean(np.log(p_w[idx, grid_wts])))
        total += float(written_ts_weight) * wts_ll

    return float(total) if math.isfinite(total) else 0.0


def _extract_beat_ts_change_peaks(
    beats_sec: Sequence[float],
    m1_preds: Optional[Dict[str, np.ndarray]],
) -> np.ndarray:
    """Extract per-beat local max Model 1 `ts_change_probs` within ±0.20 s of each beat."""
    n_b = len(beats_sec)
    if n_b == 0:
        return np.zeros((0,), dtype=np.float64)
    if m1_preds is None or "ts_change_probs" not in m1_preds:
        return np.full((n_b,), 0.02, dtype=np.float64)
    chg_raw = m1_preds["ts_change_probs"]
    if chg_raw is None or len(chg_raw) == 0:
        return np.full((n_b,), 0.02, dtype=np.float64)

    chg_arr = np.asarray(chg_raw, dtype=np.float64)
    n_tok = len(chg_arr)
    ev_p = m1_preds.get("event_probs")
    tok_stride = max(1, int(round(len(ev_p) / n_tok))) if (ev_p is not None and len(ev_p) > 0) else M1_STRIDE
    tok_hop = float(tok_stride) / FRAME_RATE_HZ
    rad = max(2, int(round(0.20 / max(1e-4, tok_hop))))
    m1_origin = _m1_timeline_origin_sec(m1_preds)

    peaks = np.empty((n_b,), dtype=np.float64)
    for i, bt in enumerate(beats_sec):
        bt_m1 = round(max(0.0, float(bt) - m1_origin), 12)
        c = int(round(round(bt_m1 / tok_hop, 9)))
        lo = max(0, c - rad)
        hi = min(n_tok, c + rad + 1)
        if hi > lo:
            peaks[i] = float(np.clip(np.max(chg_arr[lo:hi]), 0.0, 1.0))
        else:
            peaks[i] = 0.01
    return peaks


def decode_octave_viterbi_and_locks(
    beats_sec: Sequence[float],
    octave_logits: np.ndarray,
    *,
    min_dwell_beats: int = 4,
    switch_cost: float = 1.5,
    non_1x_prior_penalty: float = 0.0,
    min_span_conf: float = 0.50,
    span_pad_sec: float = 0.10,
) -> Tuple[List[int], List[UserOverrideLock]]:
    """Decode a 3-state (`0.5x, 1x, 2x`, `min_dwell >= 4` beats) Viterbi path over BeatMetre `octave_logits`.

    Returns `(oct_path, tempo_scale_locks)` where any decoded `0.5x` (too slow) span emits
    `tempo_scale = 2.0` (double beat density / halve IBI) and any decoded `2x` (too fast) span
    emits `tempo_scale = 0.5` (halve beat density / double IBI).
    """
    n_b = len(beats_sec)
    dwell = max(1, int(min_dwell_beats))
    if n_b == 0 or octave_logits is None or len(octave_logits) != n_b:
        return [OCTAVE_ONE] * n_b, []
    if n_b < dwell:
        return [OCTAVE_ONE] * n_b, []

    lg = np.asarray(octave_logits, dtype=np.float64)
    if lg.ndim != 2 or lg.shape[1] < 3:
        return [OCTAVE_ONE] * n_b, []
    lg = lg[:, :3] - np.max(lg[:, :3], axis=-1, keepdims=True)
    lp = lg - np.log(np.sum(np.exp(lg), axis=-1, keepdims=True))
    probs = np.exp(lp)

    em = lp.copy()
    em[:, OCTAVE_HALF] -= float(non_1x_prior_penalty)
    em[:, OCTAVE_DOUBLE] -= float(non_1x_prior_penalty)

    neg_inf = -1e18
    dp_prev = np.full((3, dwell), neg_inf, dtype=np.float64)
    bp = np.zeros((n_b, 3, dwell), dtype=np.int32)
    dp_prev[:, 0] = em[0]

    for i in range(1, n_b):
        dp_cur = np.full((3, dwell), neg_inf, dtype=np.float64)
        rem = n_b - i
        # Stay in same octave state
        for s in range(3):
            e_v = float(em[i, s])
            if dwell >= 2:
                for d in range(1, dwell - 1):
                    dp_cur[s, d] = dp_prev[s, d - 1] + e_v
                    bp[i, s, d] = s * dwell + (d - 1)
                s_dm1 = float(dp_prev[s, dwell - 2])
                s_d = float(dp_prev[s, dwell - 1])
                if s_d >= s_dm1:
                    dp_cur[s, dwell - 1] = s_d + e_v
                    bp[i, s, dwell - 1] = s * dwell + (dwell - 1)
                else:
                    dp_cur[s, dwell - 1] = s_dm1 + e_v
                    bp[i, s, dwell - 1] = s * dwell + (dwell - 2)
            else:
                dp_cur[s, 0] = dp_prev[s, 0] + e_v
                bp[i, s, 0] = s

        # Switch state only after min_dwell beats AND with >= min_dwell beats remaining
        if rem >= dwell:
            for s_new in range(3):
                e_v = float(em[i, s_new])
                best_sc = neg_inf
                best_prev = 0
                for s_old in range(3):
                    if s_old == s_new:
                        continue
                    cand = float(dp_prev[s_old, dwell - 1]) - float(switch_cost)
                    if cand > best_sc:
                        best_sc = cand
                        best_prev = s_old * dwell + (dwell - 1)
                tot = best_sc + e_v
                if tot > float(dp_cur[s_new, 0]):
                    dp_cur[s_new, 0] = tot
                    bp[i, s_new, 0] = best_prev
        dp_prev = dp_cur

    # End in a fully-dwelled state so every segment has length >= dwell
    end_scores = dp_prev[:, dwell - 1]
    best_s = int(np.argmax(end_scores))
    path = [OCTAVE_ONE] * n_b
    cur_flat = best_s * dwell + (dwell - 1)
    for i in range(n_b - 1, -1, -1):
        s_i = cur_flat // dwell
        path[i] = int(s_i)
        if i > 0:
            cur_flat = int(bp[i, s_i, cur_flat % dwell])

    # Convert decoded non-1x spans (>= dwell beats & confident) into non-overlapping tempo_scale locks
    raw_spans: List[Tuple[int, int, float]] = []
    i = 0
    while i < n_b:
        cls = path[i]
        if cls == OCTAVE_ONE:
            i += 1
            continue
        j = i + 1
        while j < n_b and path[j] == cls:
            j += 1
        if (j - i) >= dwell:
            mean_conf = float(np.mean(probs[i:j, cls]))
            if mean_conf >= float(min_span_conf):
                scale = 2.0 if cls == OCTAVE_HALF else 0.5
                raw_spans.append((i, j, scale))
        i = j

    locks: List[UserOverrideLock] = []
    for sp_idx, (sp_i, sp_j, scale) in enumerate(raw_spans):
        if sp_i == 0 and sp_j == n_b:
            locks.append(UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=None, value=scale))
            continue
        t_start = max(0.0, float(beats_sec[sp_i]) - float(span_pad_sec))
        t_end: Optional[float] = None if sp_j == n_b else (float(beats_sec[sp_j - 1]) + float(span_pad_sec))
        # Clamp adjacent non-1x spans at their exact beat-time midpoint so opposite locks NEVER overlap
        if sp_idx > 0:
            prev_j = raw_spans[sp_idx - 1][1]
            mid_prev = 0.5 * (float(beats_sec[prev_j - 1]) + float(beats_sec[sp_i]))
            if t_start < mid_prev:
                t_start = mid_prev
        if sp_idx + 1 < len(raw_spans) and t_end is not None:
            next_i = raw_spans[sp_idx + 1][0]
            mid_next = 0.5 * (float(beats_sec[sp_j - 1]) + float(beats_sec[next_i]))
            if t_end > mid_next:
                t_end = mid_next
        if t_end is None or t_end > t_start + 1e-4:
            locks.append(UserOverrideLock(kind="tempo_scale", time_sec=t_start, end_time_sec=t_end, value=scale))

    return path, locks


def repair_grid_local_octaves_two_pass(
    grid: BeatGridV2,
    bm_preds: Dict[str, np.ndarray],
    emissions: Dict[str, np.ndarray],
    work_notes: Sequence[NoteEvent],
    work_pedals: Sequence[PedalInterval],
    beat_metre_model: BeatMetreTransformerNNX,
    reconciler_cfg,
    *,
    locks: Sequence[UserOverrideLock] = (),
    min_dwell_beats: int = 4,
    switch_cost: float = 1.5,
    non_1x_prior_penalty: float = 0.0,
    min_span_conf: float = 0.50,
    min_p1x_gain: float = 0.005,
    use_rust: bool = True,
) -> Tuple[BeatGridV2, Dict[str, np.ndarray], bool]:
    """Closed-loop 2-pass local octave repair using BeatMetre `octave_logits` -> Rust DP `tempo_scale` locks."""
    from dataclasses import replace as _dc_replace

    from .reconciler import (
        _respects_user_locks,
        _subtract_intervals,
        prepend_opening_beats_for_notes,
        reconcile_beats_semi_markov,
    )
    from .vocab import NUM_IBI_BINS, ibi_sec_to_bin

    if not grid.beats_sec or "octave_logits" not in bm_preds:
        return grid, bm_preds, False

    _oct_path, raw_local_locks = decode_octave_viterbi_and_locks(
        grid.beats_sec,
        bm_preds["octave_logits"],
        min_dwell_beats=min_dwell_beats,
        switch_cost=switch_cost,
        non_1x_prior_penalty=non_1x_prior_penalty,
        min_span_conf=min_span_conf,
    )
    if not raw_local_locks:
        return grid, bm_preds, False

    # Exclude/clip auto-octave intervals overlapping explicit user tempo_scale, downbeat, or beat locks
    b_arr = np.asarray(grid.beats_sec, dtype=np.float64)
    med_ibi = max(0.05, float(np.median(np.diff(b_arr)))) if len(b_arr) >= 2 else 0.5
    t_horizon = float(b_arr[-1]) + max(1.0, med_ibi)
    has_user_tempo_or_anchor_lock = any(lk.kind in ("tempo_scale", "downbeat", "beat") for lk in locks)
    if has_user_tempo_or_anchor_lock:
        pad_anchor = max(0.12, min(1.0, 0.6 * med_ibi))
        blocked_spans: List[Tuple[float, float]] = []
        for lk in locks:
            t0 = float(lk.time_sec)
            if not math.isfinite(t0):
                continue
            if lk.kind == "tempo_scale":
                t1 = float(lk.end_time_sec) if lk.end_time_sec is not None else (t_horizon + 10.0)
                if math.isfinite(t1) and t1 > t0 + 1e-9:
                    blocked_spans.append((t0, t1))
            elif lk.kind in ("downbeat", "beat"):
                blocked_spans.append((max(0.0, t0 - pad_anchor), t0 + pad_anchor))
        local_locks: List[UserOverrideLock] = []
        min_beats_req = max(2, int(min_dwell_beats))
        for lk in raw_local_locks:
            was_open_end = lk.end_time_sec is None
            lk_lo = float(lk.time_sec)
            lk_hi = (t_horizon + 10.0) if was_open_end else float(lk.end_time_sec)
            for s0, s1 in _subtract_intervals(lk_lo, lk_hi, blocked_spans):
                if s1 <= s0 + 0.05:
                    continue
                n_in = int(np.count_nonzero((b_arr >= s0 - 1e-6) & (b_arr <= s1 + 1e-6)))
                if n_in < min_beats_req:
                    continue
                end_v: Optional[float] = None if (was_open_end and s1 >= t_horizon + 9.5) else float(s1)
                local_locks.append(
                    UserOverrideLock(
                        kind="tempo_scale",
                        time_sec=float(s0),
                        end_time_sec=end_v,
                        value=lk.value,
                    )
                )
        if not local_locks:
            return grid, bm_preds, False
    else:
        local_locks = list(raw_local_locks)

    pass2_cfg = reconciler_cfg
    # When a single lock covers the entire piece (and no user tempo/anchor lock exists),
    # intersect the tempo band with caller's band
    if (
        (not has_user_tempo_or_anchor_lock)
        and len(local_locks) == 1
        and local_locks[0].time_sec <= 0.01
        and local_locks[0].end_time_sec is None
    ):
        primary_ibi = 60.0 / max(grid.tempo_bpm_median, 1e-3)
        primary_bin = ibi_sec_to_bin(primary_ibi)
        sc = float(local_locks[0].value or 1.0)
        cfg_lo = max(0, int(getattr(reconciler_cfg, "tempo_band_min_bin", 0)))
        cfg_hi = min(NUM_IBI_BINS - 1, int(getattr(reconciler_cfg, "tempo_band_max_bin", NUM_IBI_BINS - 1)))
        if sc < 0.75 and primary_bin + 6 <= NUM_IBI_BINS - 1:
            new_lo = max(cfg_lo, min(NUM_IBI_BINS - 1, primary_bin + 6))
            new_hi = cfg_hi
            if new_lo > new_hi:
                return grid, bm_preds, False
            pass2_cfg = _dc_replace(
                reconciler_cfg,
                tempo_band_min_bin=new_lo,
                tempo_band_max_bin=new_hi,
            )
        elif sc > 1.35 and primary_bin >= 6:
            new_lo = cfg_lo
            new_hi = min(cfg_hi, max(0, primary_bin - 6))
            if new_lo > new_hi:
                return grid, bm_preds, False
            pass2_cfg = _dc_replace(
                reconciler_cfg,
                tempo_band_min_bin=new_lo,
                tempo_band_max_bin=new_hi,
            )

    try:
        g2 = reconcile_beats_semi_markov(
            emissions,
            locks=list(locks) + local_locks,
            config=pass2_cfg,
            use_rust=use_rust,
        )
    except ValueError:
        return grid, bm_preds, False

    if len(g2.beats_sec) < 2:
        return grid, bm_preds, False

    g2 = prepend_opening_beats_for_notes(g2, work_notes, locks=locks)
    g2.locks = list(locks)
    if not _respects_user_locks(g2, locks, emissions=emissions):
        return grid, bm_preds, False
    calib_extra = (
        {"transition_calibration": bm_preds["transition_calibration"]}
        if isinstance(bm_preds, Mapping) and "transition_calibration" in bm_preds
        else None
    )
    bm_preds2 = predict_beat_metre(
        beat_metre_model,
        work_notes,
        work_pedals,
        g2.beats_sec,
        m1_preds=emissions,
        extra=calib_extra,
    )

    # Strict acceptance on common time samples: require finite octave_probs, density move in requested
    # direction inside proposed spans, span-level p_1x gain >= min_p1x_gain, and no outside regression.
    oct_p1 = bm_preds.get("octave_probs")
    oct_p2 = bm_preds2.get("octave_probs")
    if oct_p1 is None or oct_p2 is None:
        return grid, bm_preds, False
    op1 = np.asarray(oct_p1, dtype=np.float64)
    op2 = np.asarray(oct_p2, dtype=np.float64)
    b1 = np.asarray(grid.beats_sec, dtype=np.float64)
    b2 = np.asarray(g2.beats_sec, dtype=np.float64)
    if (
        op1.ndim != 2
        or op2.ndim != 2
        or op1.shape[1] < 3
        or op2.shape[1] < 3
        or len(op1) != len(b1)
        or len(op2) != len(b2)
        or not (np.all(np.isfinite(op1[:, OCTAVE_ONE])) and np.all(np.isfinite(op2[:, OCTAVE_ONE])))
    ):
        return grid, bm_preds, False

    t_max_all = max(float(b1[-1]), float(b2[-1]))
    span_gains: List[float] = []
    span_weights: List[float] = []
    any_requested_density_move = False
    for lk in local_locks:
        lo_t = float(lk.time_sec)
        hi_t = float(lk.end_time_sec) if lk.end_time_sec is not None else t_max_all
        if hi_t <= lo_t + 0.05:
            continue
        sc_req = float(lk.value or 1.0)
        n1_in = int(np.count_nonzero((b1 >= lo_t) & (b1 <= hi_t)))
        n2_in = int(np.count_nonzero((b2 >= lo_t) & (b2 <= hi_t)))
        if (sc_req > 1.25 and n2_in > n1_in) or (sc_req < 0.80 and n2_in < n1_in):
            any_requested_density_move = True
        n_grid = max(4, int(round((hi_t - lo_t) / 0.10)) + 1)
        t_eval = np.linspace(lo_t, hi_t, n_grid)
        p1_eval = np.interp(t_eval, b1, op1[:, OCTAVE_ONE])
        p2_eval = np.interp(t_eval, b2, op2[:, OCTAVE_ONE])
        span_gains.append(float(np.mean(p2_eval - p1_eval)))
        span_weights.append(float(hi_t - lo_t))

    if not span_gains or not any_requested_density_move:
        return grid, bm_preds, False
    mean_span_gain = float(np.average(span_gains, weights=span_weights))
    if not math.isfinite(mean_span_gain) or mean_span_gain < float(min_p1x_gain):
        return grid, bm_preds, False

    # Also verify time-weighted whole-piece p_1x did not regress outside the repaired spans
    t_piece = np.linspace(min(float(b1[0]), float(b2[0])), t_max_all, max(16, int(round(t_max_all / 0.25)) + 1))
    p1_whole = float(np.mean(np.interp(t_piece, b1, op1[:, OCTAVE_ONE])))
    p2_whole = float(np.mean(np.interp(t_piece, b2, op2[:, OCTAVE_ONE])))
    if not (math.isfinite(p1_whole) and math.isfinite(p2_whole)) or p2_whole < p1_whole - 0.005:
        return grid, bm_preds, False

    g2.debug["local_octave_repaired"] = 1.0
    g2.debug["local_octave_locks_count"] = float(len(local_locks))
    return g2, bm_preds2, True


def _contiguous_bar_runs(bar_groupings: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Split bar-level grouping IDs into contiguous `(start_bar, end_bar, grouping_id)` runs."""
    if not bar_groupings:
        return []
    runs: List[Tuple[int, int, int]] = []
    cur_s = 0
    cur_g = int(bar_groupings[0])
    for b in range(1, len(bar_groupings)):
        g_b = int(bar_groupings[b])
        if g_b != cur_g:
            runs.append((cur_s, b, cur_g))
            cur_s = b
            cur_g = g_b
    runs.append((cur_s, len(bar_groupings), cur_g))
    return runs


def _extract_local_beat_onset_stats(
    beats_sec: Sequence[float],
    notes: Sequence[NoteEvent],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-beat non-smeared note onset statistics `(subdiv_cmp_minus_sim, log_ibi, atk_cnt, bass_cnt)`."""
    n_b = len(beats_sec)
    if n_b == 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z, z, z

    b_arr = np.asarray(beats_sec, dtype=np.float64)
    med_ibi = max(0.05, float(np.median(np.diff(b_arr)))) if n_b >= 2 else 0.5
    b_end = np.empty((n_b,), dtype=np.float64)
    if n_b >= 2:
        b_end[:-1] = b_arr[1:]
    b_end[-1] = b_arr[-1] + med_ibi
    ibi_arr = np.maximum(0.05, b_end - b_arr)
    log_ibi = np.log(ibi_arr)

    subdiv = np.zeros((n_b,), dtype=np.float64)
    atk_cnt = np.zeros((n_b,), dtype=np.float64)
    bass_cnt = np.zeros((n_b,), dtype=np.float64)
    if not notes:
        return subdiv, log_ibi, atk_cnt, bass_cnt

    # Cluster simultaneous chord onsets within 20 ms without smearing adjacent beats
    raw_pairs = sorted((float(n.onset_sec), int(n.pitch)) for n in notes)
    atk_t_list: List[float] = []
    atk_bass_list: List[bool] = []
    cur_t = raw_pairs[0][0]
    cur_bass = raw_pairs[0][1] <= 59
    for on_t, p in raw_pairs[1:]:
        if on_t - cur_t <= 0.020:
            if p <= 59:
                cur_bass = True
        else:
            atk_t_list.append(cur_t)
            atk_bass_list.append(cur_bass)
            cur_t = on_t
            cur_bass = p <= 59
    atk_t_list.append(cur_t)
    atk_bass_list.append(cur_bass)

    atk_times = np.asarray(atk_t_list, dtype=np.float64)
    atk_bass = np.asarray(atk_bass_list, dtype=bool)

    tri_pts = np.array([[1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
    dup_pts = np.array([[0.25, 0.50, 0.75]], dtype=np.float64)
    sex_pts = np.array([[1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0]], dtype=np.float64)
    sex_edge_pts = np.array([[1.0 / 6.0, 5.0 / 6.0]], dtype=np.float64)
    oct_pts = (np.arange(1, 8, dtype=np.float64) / 8.0)[None, :]

    # Share a single boundary cutoff between adjacent beats so attacks never double-count or drop
    cut_t = np.empty((n_b + 1,), dtype=np.float64)
    cut_t[0] = float(b_arr[0]) - min(0.03, 0.06 * float(ibi_arr[0]))
    for k in range(1, n_b):
        tol_k = min(0.03, 0.06 * min(float(ibi_arr[k - 1]), float(ibi_arr[k])))
        cut_t[k] = float(b_arr[k]) - tol_k
    cut_t[n_b] = float(b_end[-1]) - min(0.03, 0.06 * float(ibi_arr[-1]))
    cut_idxs = np.searchsorted(atk_times, cut_t, side="left")

    for i in range(n_b):
        t0 = float(b_arr[i])
        ibi = float(ibi_arr[i])
        lo = int(cut_idxs[i])
        hi = int(cut_idxs[i + 1])
        if hi <= lo:
            continue
        atk_cnt[i] = float(hi - lo)
        bass_cnt[i] = float(np.count_nonzero(atk_bass[lo:hi]))
        rel = (atk_times[lo:hi] - t0) / ibi
        off = rel[(rel >= 0.08) & (rel <= 0.92)]
        if off.size == 0:
            continue
        off_col = off[:, None]
        tri_hit = float(np.mean(np.min(np.abs(off_col - tri_pts), axis=1) <= 0.07))
        dup_hit = float(np.mean(np.min(np.abs(off_col - dup_pts), axis=1) <= 0.07))
        sc = tri_hit - dup_hit
        if off.size >= 4:
            # Distinguish compound sixteenths (6/8, 6 notes/beat) from duple 16ths/32nds
            err6 = float(np.mean(np.min(np.abs(off_col - sex_pts), axis=1)))
            err4 = float(np.mean(np.min(np.abs(off_col - dup_pts), axis=1)))
            err8 = float(np.mean(np.min(np.abs(off_col - oct_pts), axis=1)))
            sixth_edge = float(np.mean(np.min(np.abs(off_col - sex_edge_pts), axis=1) <= 0.055))
            if (err6 + 0.01 < min(err4, err8)) and sixth_edge >= 0.20:
                sc = max(sc, min(1.0, 2.0 * (err4 - err6) / 0.06))
        subdiv[i] = float(np.clip(sc, -1.0, 1.0))
    return subdiv, log_ibi, atk_cnt, bass_cnt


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
    max_shift_bars: int = 2,
    min_score_margin: float = 2.0,
    locked_db_beats: Optional[Sequence[int]] = None,
    beat_allowed_groupings: Optional[Sequence[Sequence[int]]] = None,
    force_db_boundaries: Optional[Sequence[bool]] = None,
    beat_locked_wts: Optional[Sequence[frozenset[int]]] = None,
) -> Tuple[List[int], List[int]]:
    """Locally refine compound<->simple grouping change boundaries using non-smeared note onsets."""
    dbs = [int(x) for x in downbeat_indices]
    grps = [int(x) for x in bar_groupings]
    n_b = len(beats_sec)
    has_stats = local_onset_stats is not None and len(local_onset_stats) == 4 and len(local_onset_stats[0]) == n_b
    has_notes = notes is not None and len(notes) > 0
    if (
        (not has_notes and not has_stats)
        or int(max_shift_bars) <= 0
        or len(dbs) < 3
        or len(dbs) != len(grps)
        or n_b < 4
    ):
        return dbs, grps

    subdiv, log_ibi, atk_cnt, bass_cnt = (
        local_onset_stats if has_stats else _extract_local_beat_onset_stats(beats_sec, notes or ())
    )
    incomp_cost = float(incomplete_bar_switch_cost)
    shift_w = max(1, int(max_shift_bars))

    r_idx = 0
    while True:
        runs = _contiguous_bar_runs(grps)
        if r_idx + 1 >= len(runs):
            break
        s_left, b_chg, g_left = runs[r_idx]
        _, e_right, g_right = runs[r_idx + 1]
        r_idx += 1

        if bool(PULSE_GROUPING_IS_COMPOUND[g_left]) == bool(PULSE_GROUPING_IS_COMPOUND[g_right]):
            continue
        w_lo = max(s_left + 1, b_chg - shift_w)
        w_hi = min(e_right - 1, b_chg + shift_w)
        if w_lo >= w_hi:
            continue

        beat_w_lo = dbs[w_lo]
        beat_w_hi = dbs[w_hi]
        if beat_w_lo >= beat_w_hi:
            continue

        bpb_l = PULSE_GROUPING_BEATS_PER_BAR[g_left]
        bpb_r = PULSE_GROUPING_BEATS_PER_BAR[g_right]
        cmp_l = 1.0 if PULSE_GROUPING_IS_COMPOUND[g_left] else -1.0
        cmp_r = 1.0 if PULSE_GROUPING_IS_COMPOUND[g_right] else -1.0

        # Anchor texture medians immediately outside [w_lo, w_hi)
        l_anchor_s = dbs[max(s_left, w_lo - 8)]
        l_anchor_e = beat_w_lo
        r_anchor_s = beat_w_hi
        r_anchor_e = dbs[e_right] if e_right < len(dbs) else n_b
        if e_right > w_hi + 8:
            r_anchor_e = dbs[w_hi + 8]
        has_anchors = (l_anchor_e > l_anchor_s) and (r_anchor_e > r_anchor_s)
        if has_anchors:
            med_ibi_l = float(np.median(log_ibi[l_anchor_s:l_anchor_e]))
            med_ibi_r = float(np.median(log_ibi[r_anchor_s:r_anchor_e]))
            med_atk_l = float(np.median(atk_cnt[l_anchor_s:l_anchor_e]))
            med_atk_r = float(np.median(atk_cnt[r_anchor_s:r_anchor_e]))
            med_bass_l = float(np.median(bass_cnt[l_anchor_s:l_anchor_e]))
            med_bass_r = float(np.median(bass_cnt[r_anchor_s:r_anchor_e]))
            d_ibi = abs(med_ibi_l - med_ibi_r)
            d_atk = abs(med_atk_l - med_atk_r)
            d_bass = abs(med_bass_l - med_bass_r)
        else:
            med_ibi_l = med_ibi_r = med_atk_l = med_atk_r = med_bass_l = med_bass_r = 0.0
            d_ibi = d_atk = d_bass = 0.0

        # Precompute per-beat score for belonging to g_left vs g_right (independent of downbeat placement)
        beat_assign_l = np.empty((beat_w_hi - beat_w_lo,), dtype=np.float64)
        beat_assign_r = np.empty((beat_w_hi - beat_w_lo,), dtype=np.float64)
        for off_i, i in enumerate(range(beat_w_lo, beat_w_hi)):
            sl = float(grouping_weight) * float(grp_lp[i, g_left]) + 1.5 * cmp_l * float(subdiv[i])
            sr = float(grouping_weight) * float(grp_lp[i, g_right]) + 1.5 * cmp_r * float(subdiv[i])
            if has_anchors:
                if d_ibi > 0.18:
                    diff_ibi = abs(float(log_ibi[i]) - med_ibi_r) - abs(float(log_ibi[i]) - med_ibi_l)
                    t_ibi = 1.2 * max(-0.6, min(0.6, diff_ibi))
                    sl += t_ibi
                    sr -= t_ibi
                if d_atk > 0.7:
                    diff_atk = (abs(float(atk_cnt[i]) - med_atk_r) - abs(float(atk_cnt[i]) - med_atk_l)) / max(1.0, d_atk)
                    t_atk = 0.9 * max(-0.6, min(0.6, diff_atk))
                    sl += t_atk
                    sr -= t_atk
                if d_bass > 0.4:
                    diff_bass = (abs(float(bass_cnt[i]) - med_bass_r) - abs(float(bass_cnt[i]) - med_bass_l)) / max(0.5, d_bass)
                    t_bass = 0.7 * max(-0.6, min(0.6, diff_bass))
                    sl += t_bass
                    sr -= t_bass
            beat_assign_l[off_i] = sl
            beat_assign_r[off_i] = sr

        def _score_window(cand_dbs: List[int], cand_grps: List[int], cut_beat: int) -> float:
            sc = 0.0
            if eff_switch_cost is not None and 0 <= cut_beat < len(eff_switch_cost):
                sc -= float(eff_switch_cost[cut_beat])
            db_local = set(cand_dbs)
            for j, db_s in enumerate(cand_dbs):
                db_e = cand_dbs[j + 1] if (j + 1 < len(cand_dbs)) else beat_w_hi
                g_bar = cand_grps[j]
                exp_bpb = bpb_l if g_bar == g_left else bpb_r
                is_left = (g_bar == g_left)
                if (db_e - db_s) != exp_bpb:
                    sc -= incomp_cost
                for i in range(db_s, db_e):
                    off_i = i - beat_w_lo
                    sc += float(beat_assign_l[off_i] if is_left else beat_assign_r[off_i])
                    sc += float(downbeat_weight) * float(log_db[i] if i in db_local else log_not_db[i])
            return sc

        base_dbs = dbs[w_lo:w_hi]
        base_grps = grps[w_lo:w_hi]
        base_cut = dbs[b_chg] if b_chg < len(dbs) else beat_w_hi
        base_sc = _score_window(base_dbs, base_grps, base_cut)
        best_sc = base_sc
        best_dbs = base_dbs
        best_grps = base_grps

        candidates: List[Tuple[List[int], List[int], int]] = []
        if bpb_l == bpb_r:
            for b_cut in range(w_lo, w_hi + 1):
                c_grps = [g_left] * (b_cut - w_lo) + [g_right] * (w_hi - b_cut)
                cb = dbs[b_cut] if b_cut < len(dbs) else beat_w_hi
                candidates.append((list(base_dbs), c_grps, cb))
        else:
            for cut_b in range(beat_w_lo, beat_w_hi + 1):
                if cut_b < beat_w_hi and ((beat_w_hi - cut_b) % bpb_r) != 0:
                    continue
                l_dbs = list(range(beat_w_lo, cut_b, bpb_l))
                r_dbs = list(range(cut_b, beat_w_hi, bpb_r))
                candidates.append((l_dbs + r_dbs, [g_left] * len(l_dbs) + [g_right] * len(r_dbs), cut_b))

        locked_db_win = (
            {int(x) for x in locked_db_beats if beat_w_lo <= int(x) < beat_w_hi}
            if locked_db_beats is not None
            else set()
        )
        forced_db_win = (
            {i for i in range(beat_w_lo, beat_w_hi) if force_db_boundaries[i]}
            if force_db_boundaries is not None
            else set()
        )
        req_dbs_win = locked_db_win | forced_db_win
        allowed_g_sets = (
            [set(beat_allowed_groupings[i]) for i in range(beat_w_lo, beat_w_hi)]
            if beat_allowed_groupings is not None
            else None
        )

        for c_dbs, c_grps, c_cut in candidates:
            if not c_dbs or (c_dbs == base_dbs and c_grps == base_grps):
                continue
            if req_dbs_win and not req_dbs_win.issubset(c_dbs):
                continue
            if allowed_g_sets is not None or beat_locked_wts is not None:
                valid_g = True
                for j, db_s in enumerate(c_dbs):
                    k_start = 0 if (w_lo == 0 and j == 0 and db_s > 0) else db_s
                    db_e = c_dbs[j + 1] if (j + 1 < len(c_dbs)) else beat_w_hi
                    g_bar = c_grps[j]
                    bar_wts: set[int] = set()
                    for i in range(k_start, db_e):
                        if allowed_g_sets is not None:
                            allowed_i = (
                                beat_allowed_groupings[i]
                                if i < beat_w_lo
                                else allowed_g_sets[i - beat_w_lo]
                            )
                            if g_bar not in allowed_i:
                                valid_g = False
                                break
                        if beat_locked_wts is not None:
                            bar_wts.update(beat_locked_wts[i])
                            if len(bar_wts) > 1:
                                valid_g = False
                                break
                    if not valid_g:
                        break
                if not valid_g:
                    continue
            c_sc = _score_window(c_dbs, c_grps, c_cut)
            if c_sc > best_sc:
                best_sc = c_sc
                best_dbs = c_dbs
                best_grps = c_grps

        if best_sc > base_sc + float(min_score_margin) and (best_dbs != base_dbs or best_grps != base_grps):
            dbs[w_lo:w_hi] = best_dbs
            grps[w_lo:w_hi] = best_grps

    return dbs, grps


@dataclass(frozen=True)
class BeatMetreDecodeConfig:
    """Parameters for joint boundary-conditioned `(grouping, phase, written_ts)` decoding."""

    use_joint_decoder: Optional[bool] = None
    top_m_paths: int = 4
    alpha_g: float = 20.0
    alpha_w: float = 20.0
    g_cost_base: float = 120.0
    g_cost_min: float = 8.0
    g_cost_max: float = 140.0
    w_cost_base: float = 65.0
    w_cost_min: float = 4.0
    w_cost_max: float = 85.0
    allow_joint_incomp_at_trans_prob: float = 0.55
    grp_chg_calib: Tuple[float, float] = (1.0, 0.0)
    wts_chg_calib: Tuple[float, float] = (1.0, 0.0)
    wts_lookahead_weight: float = 0.85


def _resolve_transition_calib_pair(
    raw_calib: object,
    key: str,
    cfg_pair: Tuple[float, float],
) -> Tuple[float, float]:
    if cfg_pair != (1.0, 0.0):
        return (float(cfg_pair[0]), float(cfg_pair[1]))
    if isinstance(raw_calib, Mapping):
        entry = raw_calib.get(key)
        if isinstance(entry, Mapping):
            return (float(entry.get("slope", 1.0)), float(entry.get("intercept", 0.0)))
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            return (float(entry[0]), float(entry[1]))
    return (1.0, 0.0)


def _extract_transition_log_odds(
    bm_preds: Mapping[str, Any],
    n_b: int,
    dcfg: BeatMetreDecodeConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract calibrated boundary probabilities and log-odds for grouping & written-TS transitions."""
    raw_calib = bm_preds.get("transition_calibration")
    g_slope, g_bias = _resolve_transition_calib_pair(raw_calib, "grp_chg", dcfg.grp_chg_calib)
    w_slope, w_bias = _resolve_transition_calib_pair(raw_calib, "wts_chg", dcfg.wts_chg_calib)

    def _one(prob_k: str, logit_k: str, slope: float, bias: float) -> Tuple[np.ndarray, np.ndarray]:
        if prob_k in bm_preds and len(bm_preds[prob_k]) == n_b:
            p_raw = np.clip(np.asarray(bm_preds[prob_k], dtype=np.float64), 1e-5, 1.0 - 1e-5)
            raw_lo = np.log(p_raw / (1.0 - p_raw))
            cal_lo = slope * raw_lo + bias
            p_cal = 1.0 / (1.0 + np.exp(-np.clip(cal_lo, -30.0, 30.0)))
            return p_cal, cal_lo
        if logit_k in bm_preds and len(bm_preds[logit_k]) == n_b:
            raw_lo = np.asarray(bm_preds[logit_k], dtype=np.float64)
            cal_lo = slope * raw_lo + bias
            p_cal = 1.0 / (1.0 + np.exp(-np.clip(cal_lo, -30.0, 30.0)))
            return p_cal, cal_lo
        return np.zeros((n_b,), dtype=np.float64), np.zeros((n_b,), dtype=np.float64)

    gp, glo = _one("grouping_change_probs", "grouping_change_logits", g_slope, g_bias)
    wp, wlo = _one("written_change_probs", "written_change_logits", w_slope, w_bias)
    return gp, glo, wp, wlo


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
    incomplete_bar_switch_cost: float = 9.0,
    notes: Optional[Sequence[NoteEvent]] = None,
    local_boundary_max_shift_bars: int = 2,
    local_onset_stats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    decode_cfg: Optional[BeatMetreDecodeConfig] = None,
) -> BeatGridV2:
    """Refine a candidate `BeatGridV2`'s bar phase, pulse grouping & written TS via dwell- & boundary-gated Viterbi.

    Explicitly evaluates in contention under the exact same objective:
      1. The best global constant-metre `(g_id, phase_0)` candidate across the entire piece.
      2. The incoming Rust `grid`'s bar-phase & metre sequence.
      3. The dwell- and `ts_change_probs`-boundary-gated multi-metre Viterbi path.
    User locks (`downbeat`, `beat`, `grouping`, `written_ts`, `tempo_scale`) are enforced locally.
    """
    eff_locks: List[UserOverrideLock] = list(locks) if locks else list(grid.locks)
    beats_sec = list(grid.beats_sec)
    n_b = len(beats_sec)

    # Parse and validate user locks upfront (even on short grids so conflicts always fail closed)
    n_gc_avail = int(bm_preds["grouping_logits"].shape[1]) if "grouping_logits" in bm_preds else NUM_PULSE_GROUPINGS
    grp_spans: List[Tuple[float, float, int]] = []
    wts_spans: List[Tuple[float, float, int]] = []
    tempo_spans: List[Tuple[float, float, float]] = []
    locked_db_beats: set[int] = set()
    beat_end_horizon = (float(beats_sec[-1]) + 1.0) if n_b > 0 else 1e9

    for lk in eff_locks:
        t0 = float(lk.time_sec)
        if not math.isfinite(t0):
            raise ValueError(f"Non-finite lock time_sec={lk.time_sec!r} for {lk.kind}.")
        if lk.end_time_sec is not None:
            t1_raw = float(lk.end_time_sec)
            if not math.isfinite(t1_raw):
                raise ValueError(f"Non-finite lock end_time_sec={lk.end_time_sec!r} for {lk.kind}.")
            if lk.kind not in ("downbeat", "beat") and t1_raw <= t0 + 1e-9:
                continue
            t1 = t1_raw
        else:
            t1 = max(beat_end_horizon, t0 + 1.0)

        if lk.kind in ("downbeat", "beat") and n_b > 0:
            best_bi = min(range(n_b), key=lambda k: abs(float(beats_sec[k]) - t0))
            dist = abs(float(beats_sec[best_bi]) - t0)
            if dist > 0.05:
                raise ValueError(f"{lk.kind.capitalize()} lock at {t0:.3f}s has no matching beat within 50ms.")
            if lk.kind == "downbeat":
                locked_db_beats.add(int(best_bi))
        elif lk.kind == "grouping" and lk.value is not None:
            g_id = int(lk.value)
            if not (0 <= g_id < min(NUM_PULSE_GROUPINGS, n_gc_avail)):
                raise ValueError(f"Invalid grouping lock value={lk.value!r}.")
            grp_spans.append((t0, t1, g_id))
        elif lk.kind == "written_ts" and lk.value is not None:
            w_id = int(lk.value)
            if not (0 <= w_id < len(WRITTEN_TS_NAMES)):
                raise ValueError(f"Invalid written_ts lock value={lk.value!r}.")
            wts_spans.append((t0, t1, w_id))
        elif lk.kind == "tempo_scale" and lk.value is not None:
            sc = float(lk.value)
            if not math.isfinite(sc) or sc <= 0.0:
                raise ValueError(f"Invalid tempo_scale lock value={lk.value!r}.")
            tempo_spans.append((t0, t1, sc))

    for i in range(len(grp_spans)):
        a0, a1, ga = grp_spans[i]
        for j in range(i + 1, len(grp_spans)):
            b0, b1, gb = grp_spans[j]
            if ga != gb and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping grouping locks ({ga} vs {gb}).")
    for i in range(len(wts_spans)):
        a0, a1, wa = wts_spans[i]
        for j in range(i + 1, len(wts_spans)):
            b0, b1, wb = wts_spans[j]
            if wa != wb and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping written_ts locks ({wa} vs {wb}).")
    for i in range(len(tempo_spans)):
        a0, a1, sa = tempo_spans[i]
        for j in range(i + 1, len(tempo_spans)):
            b0, b1, sb = tempo_spans[j]
            if abs(sa - sb) > 1e-6 and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping tempo_scale locks ({sa} vs {sb}).")
    for g0, g1, g_id in grp_spans:
        compat_g = compatible_written_ts_ids(g_id)
        for w0, w1, w_id in wts_spans:
            if max(g0, w0) < min(g1, w1) - 1e-6 and w_id not in compat_g:
                raise ValueError(f"Incompatible overlapping grouping={g_id} and written_ts={w_id} locks.")

    if n_b < 2 or len(bm_preds.get("downbeat_logits", ())) != n_b:
        return BeatGridV2(
            beats_sec=list(grid.beats_sec),
            downbeat_indices=list(grid.downbeat_indices),
            metre_segments=list(grid.metre_segments),
            pickup_beats=grid.pickup_beats,
            tempo_bpm_median=float(grid.tempo_bpm_median),
            beat_confidences=list(grid.beat_confidences),
            locks=list(eff_locks),
            debug=dict(grid.debug),
        )

    db_p = np.clip(bm_preds["downbeat_probs"].astype(np.float64), 1e-5, 1.0 - 1e-5)
    log_db = np.log(db_p)
    log_not_db = np.log(1.0 - db_p)

    grp_lg = bm_preds["grouping_logits"].astype(np.float64)
    grp_lg = grp_lg - np.max(grp_lg, axis=-1, keepdims=True)
    grp_lp = grp_lg - np.log(np.sum(np.exp(grp_lg), axis=-1, keepdims=True))
    grp_p = np.exp(grp_lp)

    # Per-beat Model 1 ts_change boundary peak and boundary-conditioned switch penalties
    has_trans_preds = any(
        k in bm_preds and len(bm_preds[k]) == n_b
        for k in ("grouping_change_probs", "written_change_probs", "grouping_change_logits", "written_change_logits")
    )
    if decode_cfg is not None and decode_cfg.use_joint_decoder is not None:
        use_joint = bool(decode_cfg.use_joint_decoder)
    else:
        use_joint = bool(has_trans_preds)
    dcfg = decode_cfg if decode_cfg is not None else BeatMetreDecodeConfig(use_joint_decoder=use_joint)

    ts_chg = _extract_beat_ts_change_peaks(beats_sec, m1_preds)
    log_ts_chg = np.log(np.maximum(ts_chg, 0.01) / 0.05)
    if use_joint:
        grp_chg_p, grp_chg_lo, wts_chg_p, wts_chg_lo = _extract_transition_log_odds(bm_preds, n_b, dcfg)
        cg_base = float(dcfg.g_cost_base) if (decode_cfg is not None and decode_cfg.g_cost_base != 120.0) else float(metre_change_cost)
        cw_base = float(dcfg.w_cost_base) if (decode_cfg is not None and decode_cfg.w_cost_base != 65.0) else float(written_ts_change_cost)
        eff_switch_cost = np.clip(
            cg_base - float(dcfg.alpha_g) * grp_chg_lo - 0.5 * float(boundary_bonus) * log_ts_chg,
            float(dcfg.g_cost_min),
            float(dcfg.g_cost_max),
        )
        eff_w_cost_vec = np.clip(
            cw_base - float(dcfg.alpha_w) * wts_chg_lo - 0.5 * float(boundary_bonus) * log_ts_chg,
            float(dcfg.w_cost_min),
            float(dcfg.w_cost_max),
        )
        strong_g_peak_vec = (ts_chg >= strong_boundary_thresh) | (
            grp_chg_p >= float(dcfg.allow_joint_incomp_at_trans_prob)
        )
        strong_w_peak_vec = (ts_chg >= strong_boundary_thresh) | (
            wts_chg_p >= float(dcfg.allow_joint_incomp_at_trans_prob)
        )
    else:
        grp_chg_p = np.zeros((n_b,), dtype=np.float64)
        wts_chg_p = np.zeros((n_b,), dtype=np.float64)
        eff_switch_cost = np.maximum(
            6.0,
            float(metre_change_cost) - float(boundary_bonus) * log_ts_chg,
        )
        eff_w_cost_vec = np.maximum(
            4.0,
            float(written_ts_change_cost) - 0.5 * float(boundary_bonus) * log_ts_chg,
        )
        strong_g_peak_vec = ts_chg >= strong_boundary_thresh
        strong_w_peak_vec = ts_chg >= strong_boundary_thresh

    # Active groupings: BM_DP_GROUPINGS plus any groupings required/unlocked by explicit grouping or written_ts locks
    active_groupings_list: List[int] = [g for g in BM_DP_GROUPINGS if g < grp_lp.shape[1]]
    for _g0, _g1, g_locked in grp_spans:
        if g_locked not in active_groupings_list and 0 <= g_locked < grp_lp.shape[1]:
            active_groupings_list.append(g_locked)
    for _w0, _w1, w_locked in wts_spans:
        if WRITTEN_TS_NAMES[w_locked] == "other":
            continue
        for g_cand in range(min(NUM_PULSE_GROUPINGS - 1, grp_lp.shape[1])):
            if g_cand not in active_groupings_list and w_locked in compatible_written_ts_ids(g_cand):
                active_groupings_list.append(g_cand)
    active_groupings: Tuple[int, ...] = tuple(active_groupings_list)

    # Compute per-beat allowed groupings and boundary forcing from locks
    beat_locked_g: List[Optional[int]] = [None] * n_b
    beat_locked_wts: List[frozenset[int]] = [frozenset()] * n_b
    beat_allowed_g: List[set[int]] = []
    force_db_boundary: List[bool] = [False] * n_b
    constraint_changed: List[bool] = [False] * n_b

    for i in range(n_b):
        bt = float(beats_sec[i])
        next_bt = float(beats_sec[i + 1]) if (i + 1 < n_b) else (bt + 0.5)
        g_req: Optional[int] = None
        for g0, g1, g_id in grp_spans:
            if g0 - 0.03 <= bt < g1 - 0.03:
                g_req = g_id
                break
        w_reqs = {
            w_id
            for w0, w1, w_id in wts_spans
            if next_bt > w0 + 1e-6 and bt < w1 - 1e-6
        }
        if len(w_reqs) > 1:
            raise ValueError(f"Multiple conflicting written_ts locks intersect beat {i} ({bt:.3f}s).")
        beat_locked_g[i] = g_req
        beat_locked_wts[i] = frozenset(w_reqs)
        allowed = set(active_groupings)
        if g_req is not None:
            allowed &= {g_req}
        if w_reqs:
            allowed = {g for g in allowed if all(w in compatible_written_ts_ids(g) for w in w_reqs)}
        if not allowed:
            raise ValueError(f"Conflicting grouping/written_ts locks leave no compatible grouping at beat {i} ({bt:.3f}s).")
        beat_allowed_g.append(allowed)
        if i > 0:
            if beat_locked_g[i] != beat_locked_g[i - 1] or beat_locked_wts[i] != beat_locked_wts[i - 1]:
                constraint_changed[i] = True
            if beat_locked_wts[i - 1] and beat_locked_wts[i] and beat_locked_wts[i - 1] != beat_locked_wts[i]:
                force_db_boundary[i] = True

    in_wts_split_zone: List[bool] = [False] * n_b
    prev_nonempty_wts: Optional[frozenset[int]] = None
    prev_wts_idx = -1
    for i in range(n_b):
        if beat_locked_wts[i]:
            if prev_nonempty_wts is not None and beat_locked_wts[i] != prev_nonempty_wts:
                for k in range(prev_wts_idx + 1, i + 1):
                    in_wts_split_zone[k] = True
            prev_nonempty_wts = beat_locked_wts[i]
            prev_wts_idx = i

    is_beat_constrained = [
        (beat_locked_g[i] is not None) or bool(beat_locked_wts[i]) or (i in locked_db_beats) or force_db_boundary[i]
        for i in range(n_b)
    ]
    future_locked = [False] * n_b
    seen_lock = False
    for i in range(n_b - 1, -1, -1):
        seen_lock = seen_lock or is_beat_constrained[i]
        future_locked[i] = seen_lock

    # Build flat (g_id, phase) state table
    states: List[Tuple[int, int]] = []
    state_to_idx: Dict[Tuple[int, int], int] = {}
    db_state_of_g: Dict[int, int] = {}
    eob_state_of_g: Dict[int, int] = {}
    for g_id in active_groupings:
        bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id]
        for ph in range(bpb):
            s_idx = len(states)
            states.append((g_id, ph))
            state_to_idx[(g_id, ph)] = s_idx
            if ph == 0:
                db_state_of_g[g_id] = s_idx
            if ph == bpb - 1:
                eob_state_of_g[g_id] = s_idx

    n_s = len(states)
    em_mat = np.empty((n_b, n_s), dtype=np.float64)
    state_allowed = np.ones((n_b, n_s), dtype=bool)
    for s_idx, (g_id, ph) in enumerate(states):
        em_mat[:, s_idx] = grouping_weight * grp_lp[:, g_id] + downbeat_weight * (
            log_db if ph == 0 else log_not_db
        )
        for i in range(n_b):
            ok = g_id in beat_allowed_g[i]
            if ok and (i in locked_db_beats or force_db_boundary[i]) and ph != 0:
                ok = False
            if ok and ph > 0 and wts_spans:
                bar_wts = {w for k in range(max(0, i - ph), i + 1) for w in beat_locked_wts[k]}
                if len(bar_wts) > 1:
                    ok = False
            if not ok:
                state_allowed[i, s_idx] = False
                em_mat[i, s_idx] = -1e12

    def _bars_separate_wts_locks(db_list: Sequence[int]) -> bool:
        if not wts_spans or not db_list:
            return True
        for b_j, db_s in enumerate(db_list):
            k_start = 0 if b_j == 0 else db_s
            db_e = db_list[b_j + 1] if (b_j + 1 < len(db_list)) else n_b
            if len({w for k in range(k_start, db_e) for w in beat_locked_wts[k]}) > 1:
                return False
        return True

    has_eff_locks = bool(eff_locks)
    prefix_wts_count: List[int] = [0] * n_b
    prefix_g_allowed: List[set[int]] = []
    if has_eff_locks:
        seen_pref_w: set[int] = set()
        pref_g: set[int] = set(active_groupings)
        for i in range(n_b):
            seen_pref_w.update(beat_locked_wts[i])
            pref_g = pref_g & beat_allowed_g[i]
            prefix_wts_count[i] = len(seen_pref_w)
            prefix_g_allowed.append(set(pref_g))

    def _candidate_satisfies_pickup_and_wts(db_list: Sequence[int], g_list: Sequence[int]) -> bool:
        if not db_list or not g_list:
            return False
        if not _bars_separate_wts_locks(db_list):
            return False
        if has_eff_locks and db_list[0] > 0:
            g0 = g_list[0]
            if not all(g0 in beat_allowed_g[k] for k in range(db_list[0])):
                return False
        return True

    # 1. Global constant-metre candidate (best single (g_id, phase_0) over entire piece that obeys all locks)
    beat_idx_arr = np.arange(n_b, dtype=np.int64)
    const_sc = -1e18
    const_g = active_groupings[0]
    const_ph0 = 0
    const_valid = False
    for g_id in active_groupings:
        if not all(g_id in beat_allowed_g[i] for i in range(n_b)):
            continue
        bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id]
        g_sum = float(np.sum(grouping_weight * grp_lp[:, g_id]))
        for ph0 in range(bpb):
            is_db_c = ((beat_idx_arr + ph0) % bpb) == 0
            if locked_db_beats and not all(bool(is_db_c[bi]) for bi in locked_db_beats):
                continue
            if any(force_db_boundary[bi] and not bool(is_db_c[bi]) for bi in range(n_b)):
                continue
            cand_dbs_c = [i for i in range(n_b) if bool(is_db_c[i])]
            if not _bars_separate_wts_locks(cand_dbs_c):
                continue
            sc = g_sum + float(np.sum(downbeat_weight * np.where(is_db_c, log_db, log_not_db)))
            if sc > const_sc:
                const_sc = sc
                const_g = g_id
                const_ph0 = ph0
                const_valid = True
    const_bpb = PULSE_GROUPING_BEATS_PER_BAR[const_g]
    const_db_indices = [i for i in range(n_b) if (i + const_ph0) % const_bpb == 0]
    if not const_db_indices:
        const_db_indices = [0]
    const_bar_groupings = [const_g] * len(const_db_indices)
    if has_eff_locks and const_valid and not _candidate_satisfies_pickup_and_wts(const_db_indices, const_bar_groupings):
        const_valid = False
        const_sc = -1e18

    # 2. Incoming Rust grid candidate evaluated under the exact same objective (if lock-compatible)
    inc_valid = False
    inc_sc = -1e18
    inc_dbs: List[int] = []
    inc_bar_groupings: List[int] = []
    if grid.downbeat_indices and grid.metre_segments:
        raw_inc_dbs = sorted({int(di) for di in grid.downbeat_indices if 0 <= int(di) < n_b})
        if raw_inc_dbs:
            db_set = set(raw_inc_dbs)
            n_gc = grp_lp.shape[1]
            inc_g = [
                max(0, min(n_gc - 1, int(grid.segment_at_beat(i).pulse_grouping_id)))
                for i in range(n_b)
            ]
            inc_locks_ok = (
                locked_db_beats.issubset(db_set)
                and all((not force_db_boundary[i]) or (i in db_set) for i in range(n_b))
                and all(inc_g[i] in beat_allowed_g[i] for i in range(n_b))
                and _bars_separate_wts_locks(raw_inc_dbs)
            )
            if inc_locks_ok:
                inc_valid = True
                inc_dbs = raw_inc_dbs
                inc_sc = 0.0
                prev_db_i = -1
                for i in range(n_b):
                    is_db = i in db_set
                    inc_sc += grouping_weight * float(grp_lp[i, inc_g[i]]) + downbeat_weight * float(
                        log_db[i] if is_db else log_not_db[i]
                    )
                    if i > 0 and inc_g[i] != inc_g[i - 1]:
                        sw_pen = 0.0 if constraint_changed[i] else float(eff_switch_cost[i])
                        inc_sc -= sw_pen
                    if is_db:
                        if prev_db_i >= 0:
                            prev_g = inc_g[prev_db_i]
                            exp_bpb = PULSE_GROUPING_BEATS_PER_BAR[prev_g]
                            if (i - prev_db_i) != exp_bpb and not (i in locked_db_beats or force_db_boundary[i]):
                                inc_sc -= float(incomplete_bar_switch_cost)
                        prev_db_i = i
                inc_bar_groupings = [inc_g[di] for di in inc_dbs]
                if has_eff_locks and not _candidate_satisfies_pickup_and_wts(inc_dbs, inc_bar_groupings):
                    inc_valid = False
                    inc_sc = -1e18

    # 3. Dwell- and boundary-gated bar-aligned Viterbi DP over (g_id, ph, dwell_bars in 0..D)
    dwell_cap = max(1, int(min_dwell_bars))
    n_d = dwell_cap + 1  # d=0: pickup before bar 1; d=1..dwell_cap: full bars completed/active in current grouping
    d_arange = np.arange(n_d, dtype=np.int32)
    non_db_pairs = [
        (s_idx, state_to_idx[(g_id, ph - 1)])
        for s_idx, (g_id, ph) in enumerate(states)
        if ph > 0
    ]

    def _run_bm_dp(
        *,
        no_pickup: bool = False,
        em_mat_override: Optional[np.ndarray] = None,
        switch_cost_vec: Optional[np.ndarray] = None,
        strong_peak_override: Optional[np.ndarray] = None,
        dwell_override: Optional[int] = None,
    ) -> Tuple[float, bool, List[int], List[int]]:
        em_src = em_mat if em_mat_override is None else em_mat_override
        sw_vec_src = eff_switch_cost if switch_cost_vec is None else switch_cost_vec
        sp_vec_src = strong_g_peak_vec if strong_peak_override is None else strong_peak_override
        eff_dwell_cap = max(1, int(dwell_override)) if dwell_override is not None else dwell_cap
        eff_nd = eff_dwell_cap + 1
        eff_d_arange = np.arange(eff_nd, dtype=np.int32)

        dp_prev = np.full((n_s, eff_nd), -1e18, dtype=np.float64)
        bp = np.zeros((n_b, n_s, eff_nd), dtype=np.int32)

        for s_idx, (g_id, ph) in enumerate(states):
            if not state_allowed[0, s_idx]:
                continue
            if no_pickup and ph > 0:
                continue
            d0 = 1 if ph == 0 else 0
            if has_eff_locks and d0 == 0 and (prefix_wts_count[0] > 1 or g_id not in prefix_g_allowed[0]):
                continue
            dp_prev[s_idx, d0] = em_src[0, s_idx]

        for i in range(1, n_b):
            dp_cur = np.full((n_s, eff_nd), -1e18, dtype=np.float64)
            relax_here = (
                (i in locked_db_beats)
                or constraint_changed[i]
                or force_db_boundary[i]
                or in_wts_split_zone[i]
            )
            allow_same_g_resync = (i in locked_db_beats) or force_db_boundary[i] or in_wts_split_zone[i]

            # (a) Within-bar continuation (ph > 0): preserve dwell count unless forbidden at beat i
            for s_idx, prev_s in non_db_pairs:
                if not state_allowed[i, s_idx]:
                    continue
                dp_cur[s_idx, :] = dp_prev[prev_s, :] + em_src[i, s_idx]
                bp[i, s_idx, :] = prev_s * eff_nd + eff_d_arange
                if has_eff_locks:
                    g_s = states[s_idx][0]
                    if prefix_wts_count[i] > 1 or g_s not in prefix_g_allowed[i]:
                        dp_cur[s_idx, 0] = -1e18

            # (b) Same-grouping next bar (ph == 0): increment dwell count up to eff_dwell_cap
            for g_id in active_groupings:
                db_s = db_state_of_g[g_id]
                if not state_allowed[i, db_s]:
                    continue
                eob_s = eob_state_of_g[g_id]
                em_v = em_src[i, db_s]
                pickup_bar0_ok = (not has_eff_locks) or (prefix_wts_count[i] <= 1 and g_id in prefix_g_allowed[i])
                if eff_dwell_cap >= 2:
                    if pickup_bar0_ok:
                        dp_cur[db_s, 1] = dp_prev[eob_s, 0] + em_v
                        bp[i, db_s, 1] = eob_s * eff_nd
                    for d in range(2, eff_dwell_cap):
                        dp_cur[db_s, d] = dp_prev[eob_s, d - 1] + em_v
                        bp[i, db_s, d] = eob_s * eff_nd + (d - 1)
                s_dm1 = float(dp_prev[eob_s, eff_dwell_cap - 1])
                if eff_dwell_cap == 1 and not pickup_bar0_ok:
                    s_dm1 = -1e18
                s_d = float(dp_prev[eob_s, eff_dwell_cap])
                if s_d >= s_dm1:
                    dp_cur[db_s, eff_dwell_cap] = s_d + em_v
                    bp[i, db_s, eff_dwell_cap] = eob_s * eff_nd + eff_dwell_cap
                else:
                    dp_cur[db_s, eff_dwell_cap] = s_dm1 + em_v
                    bp[i, db_s, eff_dwell_cap] = eob_s * eff_nd + (eff_dwell_cap - 1)

            # (c) Cross-grouping metre switch (and lock-boundary / phase-resync) at bar boundary (ph == 0)
            strong_peak = bool(sp_vec_src[i])
            sw_cost = 0.0 if constraint_changed[i] else float(sw_vec_src[i])
            incomp_pen_val = 0.0 if relax_here else float(incomplete_bar_switch_cost)
            rem_beats = n_b - i

            e1_sc = -1e18
            e1_flat = 0
            e1_g = -1
            e2_sc = -1e18
            e2_flat = 0
            a1_sc = -1e18
            a1_flat = 0
            a1_g = -1
            a2_sc = -1e18
            a2_flat = 0
            min_d_incomp = 0 if relax_here else min(eff_dwell_cap, 2)
            # Pickup (d=0) belongs to segment 0 and cannot switch grouping at the first downbeat when locks exist.
            min_d_cross = max(1, min_d_incomp) if has_eff_locks else min_d_incomp
            same_g_resync: Dict[int, Tuple[float, int]] = {}
            for g_prev in active_groupings:
                bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[g_prev]
                eob_s_p = eob_state_of_g[g_prev]
                if relax_here:
                    if has_eff_locks:
                        d_eob = 1 + int(np.argmax(dp_prev[eob_s_p, 1:]))
                    else:
                        d_eob = int(np.argmax(dp_prev[eob_s_p, :]))
                elif strong_peak:
                    d_eob = 1 + int(np.argmax(dp_prev[eob_s_p, 1:]))
                else:
                    d_eob = eff_dwell_cap
                cand_eob = float(dp_prev[eob_s_p, d_eob]) - sw_cost
                flat_eob = eob_s_p * eff_nd + d_eob
                if cand_eob > e1_sc:
                    e2_sc, e2_flat = e1_sc, e1_flat
                    e1_sc, e1_flat, e1_g = cand_eob, flat_eob, g_prev
                elif cand_eob > e2_sc:
                    e2_sc, e2_flat = cand_eob, flat_eob

                best_g_sc = cand_eob
                best_g_flat = flat_eob
                best_incomp_raw_sc = -1e18
                best_incomp_raw_flat = 0
                if incomp_pen_val < 1e5:
                    min_d_req_cross = min_d_cross if relax_here else (min_d_cross if strong_peak else eff_dwell_cap)
                    min_d_req_same = min_d_incomp if relax_here else (min_d_incomp if strong_peak else eff_dwell_cap)
                    same_d0_ok = (not has_eff_locks) or (prefix_wts_count[i] <= 1 and g_prev in prefix_g_allowed[i])
                    for ph_prev in range(bpb_prev - 1):
                        prev_s = state_to_idx[(g_prev, ph_prev)]
                        if min_d_req_cross < eff_dwell_cap:
                            d_prev_cross = min_d_req_cross + int(np.argmax(dp_prev[prev_s, min_d_req_cross:]))
                        else:
                            d_prev_cross = eff_dwell_cap
                        raw_prev_cross = float(dp_prev[prev_s, d_prev_cross])
                        cand_inc = raw_prev_cross - sw_cost - incomp_pen_val
                        if cand_inc > best_g_sc:
                            best_g_sc = cand_inc
                            best_g_flat = prev_s * eff_nd + d_prev_cross

                        start_d_same = min_d_req_same if (min_d_req_same > 0 or same_d0_ok) else min(eff_dwell_cap, 1)
                        if start_d_same < eff_dwell_cap:
                            d_prev_same = start_d_same + int(np.argmax(dp_prev[prev_s, start_d_same:]))
                        else:
                            d_prev_same = eff_dwell_cap
                        raw_prev_same = float(dp_prev[prev_s, d_prev_same])
                        if raw_prev_same - incomp_pen_val > best_incomp_raw_sc:
                            best_incomp_raw_sc = raw_prev_same - incomp_pen_val
                            best_incomp_raw_flat = prev_s * eff_nd + d_prev_same
                if allow_same_g_resync and best_incomp_raw_sc > -1e17:
                    same_g_resync[g_prev] = (best_incomp_raw_sc, best_incomp_raw_flat)
                if best_g_sc > a1_sc:
                    a2_sc, a2_flat = a1_sc, a1_flat
                    a1_sc, a1_flat, a1_g = best_g_sc, best_g_flat, g_prev
                elif best_g_sc > a2_sc:
                    a2_sc, a2_flat = best_g_sc, best_g_flat

            db_p_i = float(db_p[i])
            for g_new in active_groupings:
                db_s = db_state_of_g[g_new]
                if not state_allowed[i, db_s]:
                    continue
                bpb_new = PULSE_GROUPING_BEATS_PER_BAR[g_new]
                if (not strong_peak) and (not relax_here) and (not future_locked[i]) and (rem_beats < eff_dwell_cap * bpb_new):
                    continue
                allow_incomp = relax_here or strong_peak or (db_p_i >= 0.90 and float(grp_p[i, g_new]) >= 0.85)
                if allow_incomp:
                    best_sw_sc = a2_sc if g_new == a1_g else a1_sc
                    best_sw_flat = a2_flat if g_new == a1_g else a1_flat
                else:
                    best_sw_sc = e2_sc if g_new == e1_g else e1_sc
                    best_sw_flat = e2_flat if g_new == e1_g else e1_flat
                if allow_same_g_resync and g_new in same_g_resync:
                    sg_sc, sg_flat = same_g_resync[g_new]
                    if sg_sc > best_sw_sc:
                        best_sw_sc, best_sw_flat = sg_sc, sg_flat
                if best_sw_sc <= -1e17:
                    continue
                total_cand = best_sw_sc + em_src[i, db_s]
                if total_cand > float(dp_cur[db_s, 1]):
                    dp_cur[db_s, 1] = total_cand
                    bp[i, db_s, 1] = best_sw_flat

            dp_prev = dp_cur

        flat_last = dp_prev.reshape(-1)
        best_flat = int(np.argmax(flat_last))
        sc_out = float(flat_last[best_flat])
        valid_out = sc_out > -1e11
        db_indices_out: List[int] = []
        bar_groupings_out: List[int] = []
        if valid_out:
            dp_path = [0] * n_b
            cur_flat = best_flat
            for i in range(n_b - 1, -1, -1):
                s_idx = cur_flat // eff_nd
                dp_path[i] = s_idx
                if i > 0:
                    cur_flat = int(bp[i, s_idx, cur_flat % eff_nd])

            for i, s_idx in enumerate(dp_path):
                g_id, ph = states[s_idx]
                if ph == 0:
                    db_indices_out.append(i)
                    bar_groupings_out.append(g_id)
            if not db_indices_out:
                db_indices_out = [0]
                bar_groupings_out = [states[dp_path[0]][0]]
        return sc_out, valid_out, db_indices_out, bar_groupings_out

    def _run_dp_with_pickup_guard(
        *,
        em_mat_override: Optional[np.ndarray] = None,
        switch_cost_vec: Optional[np.ndarray] = None,
        strong_peak_override: Optional[np.ndarray] = None,
        dwell_override: Optional[int] = None,
    ) -> Tuple[float, bool, List[int], List[int]]:
        sc_r, ok_r, dbs_r, grps_r = _run_bm_dp(
            no_pickup=False,
            em_mat_override=em_mat_override,
            switch_cost_vec=switch_cost_vec,
            strong_peak_override=strong_peak_override,
            dwell_override=dwell_override,
        )
        if has_eff_locks and ((not ok_r) or not _candidate_satisfies_pickup_and_wts(dbs_r, grps_r)):
            sc_np, ok_np, dbs_np, grps_np = _run_bm_dp(
                no_pickup=True,
                em_mat_override=em_mat_override,
                switch_cost_vec=switch_cost_vec,
                strong_peak_override=strong_peak_override,
                dwell_override=dwell_override,
            )
            if ok_np and _candidate_satisfies_pickup_and_wts(dbs_np, grps_np):
                return sc_np, True, dbs_np, grps_np
            return -1e18, False, [], []
        return sc_r, ok_r, dbs_r, grps_r

    dp_sc, dp_valid, dp_db_indices, dp_bar_groupings = _run_dp_with_pickup_guard()

    # Prepare pooled written-TS log-probs upfront so joint decoding and run Viterbi share identical inputs
    wts_lg = bm_preds["written_ts_logits"].astype(np.float64)
    wts_lg = wts_lg - np.max(wts_lg, axis=-1, keepdims=True)
    bm_wts_lp = wts_lg - np.log(np.sum(np.exp(wts_lg), axis=-1, keepdims=True))

    m1_wts_lp: Optional[np.ndarray] = None
    m1_tok_stride = M1_STRIDE
    m1_origin = _m1_timeline_origin_sec(m1_preds)
    if m1_preds is not None and "written_ts_logits" in m1_preds and len(m1_preds["written_ts_logits"]) > 0:
        mw = m1_preds["written_ts_logits"].astype(np.float64)
        mw = mw - np.max(mw, axis=-1, keepdims=True)
        m1_wts_lp = mw - np.log(np.sum(np.exp(mw), axis=-1, keepdims=True))
        ev_p = m1_preds.get("event_probs")
        if ev_p is not None and len(ev_p) > 0:
            m1_tok_stride = max(1, int(round(len(ev_p) / len(m1_wts_lp))))

    def _score_gp_sequence(cand_dbs: Sequence[int], cand_grps: Sequence[int]) -> float:
        if not cand_dbs or len(cand_dbs) != len(cand_grps):
            return -1e18
        db_set_c = set(cand_dbs)
        beat_g = [cand_grps[0]] * n_b
        for b_idx, db_i in enumerate(cand_dbs):
            nxt_db = cand_dbs[b_idx + 1] if (b_idx + 1 < len(cand_dbs)) else n_b
            start_fill = 0 if b_idx == 0 else db_i
            for k in range(start_fill, nxt_db):
                beat_g[k] = cand_grps[b_idx]
        sc_tot = 0.0
        for k in range(n_b):
            sc_tot += grouping_weight * float(grp_lp[k, beat_g[k]]) + downbeat_weight * float(
                log_db[k] if k in db_set_c else log_not_db[k]
            )
        for b_idx in range(1, len(cand_dbs)):
            prev_db = cand_dbs[b_idx - 1]
            cur_db = cand_dbs[b_idx]
            g_prev = cand_grps[b_idx - 1]
            g_cur = cand_grps[b_idx]
            if g_cur != g_prev and not constraint_changed[cur_db]:
                sc_tot -= float(eff_switch_cost[cur_db])
            exp_bpb = PULSE_GROUPING_BEATS_PER_BAR[g_prev]
            relax_cur = (
                (cur_db in locked_db_beats)
                or constraint_changed[cur_db]
                or force_db_boundary[cur_db]
                or in_wts_split_zone[cur_db]
            )
            if (cur_db - prev_db) != exp_bpb and not relax_cur:
                sc_tot -= float(incomplete_bar_switch_cost)
        return sc_tot

    def _solve_written_ts_for_bars(
        cand_dbs: Sequence[int],
        cand_grps: Sequence[int],
    ) -> Tuple[List[MetreSegment], float]:
        num_bars_c = len(cand_dbs)
        runs_c: List[Tuple[int, int, int]] = []
        cur_g_c = cand_grps[0]
        cur_s_c = 0
        for b_c in range(1, num_bars_c):
            if cand_grps[b_c] != cur_g_c:
                runs_c.append((cur_s_c, b_c, cur_g_c))
                cur_s_c = b_c
                cur_g_c = cand_grps[b_c]
        runs_c.append((cur_s_c, num_bars_c, cur_g_c))

        w_dwell_cap = max(1, int(written_ts_min_dwell_bars))
        segs_out: List[MetreSegment] = []
        wts_beat_sc_tot = 0.0

        for s_bar, e_bar, g_id in runs_c:
            compat = compatible_written_ts_ids(g_id)
            n_run = e_bar - s_bar
            n_c = len(compat)
            bar_lp = np.zeros((n_run, n_c), dtype=np.float64)
            bar_lens = np.ones((n_run,), dtype=np.float64)
            bar_w_pen = np.zeros((n_run,), dtype=np.float64)
            bar_strong_w = np.zeros((n_run,), dtype=bool)
            bar_locked_ci: List[Optional[int]] = [None] * n_run

            for bi in range(n_run):
                b_abs = s_bar + bi
                i_lo = cand_dbs[b_abs]
                # Score pickup beats [0 .. cand_dbs[0]) under bar 0's signature in joint mode so
                # hypotheses with different opening downbeat offsets account for all n_b beats equally.
                i_lo_wts = 0 if (use_joint and b_abs == 0) else i_lo
                i_hi = cand_dbs[b_abs + 1] if (b_abs + 1 < num_bars_c) else n_b
                bar_lens[bi] = float(max(1, i_hi - i_lo_wts))
                bar_w_pen[bi] = float(eff_w_cost_vec[i_lo])
                bar_strong_w[bi] = bool(strong_w_peak_vec[i_lo])
                mlp = np.mean(bm_wts_lp[i_lo_wts : max(i_lo_wts + 1, i_hi)], axis=0)
                if m1_wts_lp is not None:
                    n_tok = len(m1_wts_lp)
                    tb_s = round(max(0.0, float(beats_sec[i_lo_wts]) - m1_origin), 12)
                    tb_e = round(max(tb_s, (float(beats_sec[i_hi]) if i_hi < n_b else (float(beats_sec[-1]) + 0.5)) - m1_origin), 12)
                    t_lo = max(0, min(n_tok - 1, int(round(round(tb_s * FRAME_RATE_HZ / m1_tok_stride, 9)))))
                    t_hi = max(t_lo + 1, min(n_tok, int(round(round(tb_e * FRAME_RATE_HZ / m1_tok_stride, 9)))))
                    m1_bar = np.mean(m1_wts_lp[t_lo:t_hi], axis=0)
                    if m1_bar.shape[0] == mlp.shape[0]:
                        mlp = bm_wts_weight * mlp + (1.0 - bm_wts_weight) * m1_bar

                bar_t_s = float(beats_sec[0]) if b_abs == 0 else float(beats_sec[i_lo])
                bar_t_e = float(beats_sec[i_hi]) if i_hi < n_b else (float(beats_sec[-1]) + 0.5)
                bar_w_locks = {
                    w_id
                    for w0, w1, w_id in wts_spans
                    if bar_t_e > w0 + 1e-6 and bar_t_s < w1 - 1e-6
                }
                if len(bar_w_locks) > 1:
                    raise ValueError(f"Conflicting written_ts locks {sorted(bar_w_locks)} intersect bar {b_abs}.")
                if len(bar_w_locks) == 1:
                    req_w = next(iter(bar_w_locks))
                    if req_w not in compat:
                        raise ValueError(f"Written TS lock {req_w} incompatible with bar grouping {g_id}.")
                    bar_locked_ci[bi] = compat.index(req_w)

                for ci, w_id in enumerate(compat):
                    if bar_locked_ci[bi] is not None and ci != bar_locked_ci[bi]:
                        bar_lp[bi, ci] = -1e12
                    else:
                        raw_lp = float(mlp[w_id]) if w_id < len(mlp) else -10.0
                        bar_lp[bi, ci] = raw_lp * float(bar_lens[bi]) if use_joint else raw_lp

            if n_c == 1:
                w_id = compat[0]
                wts_beat_sc_tot += (
                    float(np.sum(bar_lp[:, 0]))
                    if use_joint
                    else float(np.sum(bar_lens * bar_lp[:, 0]))
                )
                segs_out.append(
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

            # Global constant written-TS score over the run (valid only if consistent with bar locks)
            const_w_scores = np.sum(bar_lp, axis=0)
            best_const_ci = int(np.argmax(const_w_scores))
            best_const_w_sc = float(const_w_scores[best_const_ci])
            const_w_valid = all(
                (bar_locked_ci[bi] is None or bar_locked_ci[bi] == best_const_ci)
                for bi in range(n_run)
            )

            # Dwell- and boundary-conditioned written-TS Viterbi DP: states (ci, d_idx in 0..w_dwell_cap-1)
            future_w_locked = [False] * n_run
            seen_w = False
            for bi in range(n_run - 1, -1, -1):
                seen_w = seen_w or (bar_locked_ci[bi] is not None)
                future_w_locked[bi] = seen_w

            dp_w_prev = np.full((n_c, w_dwell_cap), -1e18, dtype=np.float64)
            bp_w = np.zeros((n_run, n_c, w_dwell_cap), dtype=np.int32)
            for ci in range(n_c):
                if bar_locked_ci[0] is None or ci == bar_locked_ci[0]:
                    dp_w_prev[ci, 0] = bar_lp[0, ci]

            for bi in range(1, n_run):
                dp_w_cur = np.full((n_c, w_dwell_cap), -1e18, dtype=np.float64)
                strong_w_peak = bool(bar_strong_w[bi])
                w_lock_boundary = bar_locked_ci[bi] != bar_locked_ci[bi - 1]
                w_pen = 0.0 if w_lock_boundary else float(bar_w_pen[bi])
                rem_bars = n_run - bi

                for ci in range(n_c):
                    if bar_locked_ci[bi] is not None and ci != bar_locked_ci[bi]:
                        continue
                    em_w = float(bar_lp[bi, ci])
                    if w_dwell_cap >= 2:
                        for d_i in range(1, w_dwell_cap - 1):
                            dp_w_cur[ci, d_i] = dp_w_prev[ci, d_i - 1] + em_w
                            bp_w[bi, ci, d_i] = ci * w_dwell_cap + (d_i - 1)
                        s_dm1 = float(dp_w_prev[ci, w_dwell_cap - 2])
                        s_d = float(dp_w_prev[ci, w_dwell_cap - 1])
                        if s_d >= s_dm1:
                            dp_w_cur[ci, w_dwell_cap - 1] = s_d + em_w
                            bp_w[bi, ci, w_dwell_cap - 1] = ci * w_dwell_cap + (w_dwell_cap - 1)
                        else:
                            dp_w_cur[ci, w_dwell_cap - 1] = s_dm1 + em_w
                            bp_w[bi, ci, w_dwell_cap - 1] = ci * w_dwell_cap + (w_dwell_cap - 2)
                    else:
                        dp_w_cur[ci, 0] = dp_w_prev[ci, 0] + em_w
                        bp_w[bi, ci, 0] = ci

                if strong_w_peak or w_lock_boundary or future_w_locked[bi] or rem_bars >= w_dwell_cap:
                    for ci in range(n_c):
                        if bar_locked_ci[bi] is not None and ci != bar_locked_ci[bi]:
                            continue
                        em_w = float(bar_lp[bi, ci])
                        best_sw_w = -1e18
                        best_sw_w_flat = 0
                        for pi in range(n_c):
                            if pi == ci:
                                continue
                            if strong_w_peak or w_lock_boundary:
                                p_di = int(np.argmax(dp_w_prev[pi]))
                                cand = float(dp_w_prev[pi, p_di]) - w_pen
                            else:
                                p_di = w_dwell_cap - 1
                                cand = float(dp_w_prev[pi, p_di]) - w_pen
                            if cand > best_sw_w:
                                best_sw_w = cand
                                best_sw_w_flat = pi * w_dwell_cap + p_di
                        cand_tot = best_sw_w + em_w
                        if cand_tot > float(dp_w_cur[ci, 0]):
                            dp_w_cur[ci, 0] = cand_tot
                            bp_w[bi, ci, 0] = best_sw_w_flat

                dp_w_prev = dp_w_cur

            w_flat = dp_w_prev.reshape(-1)
            best_w_flat = int(np.argmax(w_flat))
            best_dp_w_sc = float(w_flat[best_w_flat])

            if (not const_w_valid) or best_dp_w_sc > best_const_w_sc + 1e-6:
                dec = [0] * n_run
                cur_wf = best_w_flat
                for bi in range(n_run - 1, -1, -1):
                    c_i = cur_wf // w_dwell_cap
                    dec[bi] = c_i
                    if bi > 0:
                        cur_wf = int(bp_w[bi, c_i, cur_wf % w_dwell_cap])
            else:
                dec = [best_const_ci] * n_run

            for bi in range(n_run):
                wts_beat_sc_tot += (
                    float(bar_lp[bi, dec[bi]])
                    if use_joint
                    else float(bar_lens[bi]) * float(bar_lp[bi, dec[bi]])
                )
                if bi > 0 and dec[bi] != dec[bi - 1]:
                    w_lock_b = bar_locked_ci[bi] != bar_locked_ci[bi - 1]
                    if not w_lock_b:
                        wts_beat_sc_tot -= float(bar_w_pen[bi])

            sub_s = 0
            for bi in range(1, n_run + 1):
                if bi == n_run or dec[bi] != dec[sub_s]:
                    w_idx = dec[sub_s]
                    best_w = compat[w_idx]
                    if use_joint:
                        sub_denom = max(1.0, float(np.sum(bar_lens[sub_s:bi])))
                        sub_means = np.sum(bar_lp[sub_s:bi], axis=0) / sub_denom
                    else:
                        sub_means = np.mean(bar_lp[sub_s:bi], axis=0)
                    best_sc_w = float(sub_means[w_idx])
                    runners = sorted(((float(sub_means[j]), compat[j]) for j in range(n_c) if j != w_idx), reverse=True)
                    runner_sc, runner_w = runners[0]
                    segs_out.append(
                        MetreSegment(
                            start_bar=s_bar + sub_s,
                            end_bar=s_bar + bi,
                            pulse_grouping_id=g_id,
                            written_ts_id=best_w,
                            quarters_per_beat=written_ts_quarters_per_beat(best_w, g_id),
                            runner_up_ts_id=runner_w,
                            ts_margin=float(best_sc_w - runner_sc),
                        )
                    )
                    sub_s = bi
        return segs_out, float(wts_beat_sc_tot)

    has_local_notes_or_stats = (notes is not None and len(notes) > 0) or (
        local_onset_stats is not None and len(local_onset_stats) == 4 and len(local_onset_stats[0]) == n_b
    )

    extra_joint_debug: Dict[str, float] = {}
    if not use_joint:
        # Pick winner among valid constant-metre, incoming Rust grid, and dwell/boundary-gated DP
        best_sc = const_sc if const_valid else -1e18
        downbeat_indices = const_db_indices if const_valid else []
        bar_groupings = const_bar_groupings if const_valid else []
        if inc_valid and inc_sc > best_sc + 1e-6:
            best_sc = inc_sc
            downbeat_indices = inc_dbs
            bar_groupings = inc_bar_groupings
        if dp_valid and dp_sc > best_sc + 1e-6:
            best_sc = dp_sc
            downbeat_indices = dp_db_indices
            bar_groupings = dp_bar_groupings

        if not downbeat_indices:
            raise ValueError("No feasible downbeat/metre path satisfies user locks in refine_grid_with_beat_metre.")

        if has_local_notes_or_stats and int(local_boundary_max_shift_bars) > 0:
            downbeat_indices, bar_groupings = _refine_metre_boundaries_locally(
                downbeat_indices,
                bar_groupings,
                beats_sec,
                grp_lp,
                log_db,
                log_not_db,
                notes,
                local_onset_stats=local_onset_stats,
                eff_switch_cost=eff_switch_cost,
                grouping_weight=float(grouping_weight),
                downbeat_weight=float(downbeat_weight),
                incomplete_bar_switch_cost=float(incomplete_bar_switch_cost),
                max_shift_bars=int(local_boundary_max_shift_bars),
                locked_db_beats=locked_db_beats,
                beat_allowed_groupings=beat_allowed_g,
                force_db_boundaries=force_db_boundary,
                beat_locked_wts=beat_locked_wts,
            )

        segments, _ = _solve_written_ts_for_bars(downbeat_indices, bar_groupings)
    else:
        # Joint Boundary-Conditioned Destination Selection over top-M diverse (grouping, phase) hypotheses
        comb_wts_beat = bm_wts_lp
        if m1_wts_lp is not None:
            n_tok_w = len(m1_wts_lp)
            m1_beat_wts = np.zeros_like(bm_wts_lp)
            for bi_w in range(n_b):
                tb_s = round(max(0.0, float(beats_sec[bi_w]) - m1_origin), 12)
                tb_e = round(
                    max(tb_s, (float(beats_sec[bi_w + 1]) if bi_w + 1 < n_b else (float(beats_sec[-1]) + 0.5)) - m1_origin),
                    12,
                )
                t_lo = max(0, min(n_tok_w - 1, int(round(round(tb_s * FRAME_RATE_HZ / m1_tok_stride, 9)))))
                t_hi = max(t_lo + 1, min(n_tok_w, int(round(round(tb_e * FRAME_RATE_HZ / m1_tok_stride, 9)))))
                m1_b_mean = np.mean(m1_wts_lp[t_lo:t_hi], axis=0)
                if m1_b_mean.shape[0] == bm_wts_lp.shape[1]:
                    m1_beat_wts[bi_w] = m1_b_mean
            comb_wts_beat = float(bm_wts_weight) * bm_wts_lp + (1.0 - float(bm_wts_weight)) * m1_beat_wts

        best_g_wts_lp = np.full((n_b, NUM_PULSE_GROUPINGS), -10.0, dtype=np.float64)
        for g_cand in active_groupings:
            compat_c = [w for w in compatible_written_ts_ids(g_cand) if w < comb_wts_beat.shape[1]]
            if compat_c:
                best_g_wts_lp[:, g_cand] = np.max(comb_wts_beat[:, compat_c], axis=1)

        em_wts_aware = em_mat.copy()
        w_look = float(dcfg.wts_lookahead_weight)
        for s_idx, (g_id, _ph) in enumerate(states):
            valid_mask_s = state_allowed[:, s_idx]
            em_wts_aware[valid_mask_s, s_idx] += w_look * best_g_wts_lp[valid_mask_s, g_id]

        raw_hypotheses: List[Tuple[List[int], List[int]]] = []
        if dp_valid and dp_db_indices:
            raw_hypotheses.append((dp_db_indices, dp_bar_groupings))
        if const_valid and const_db_indices:
            raw_hypotheses.append((const_db_indices, const_bar_groupings))
        if inc_valid and inc_dbs:
            raw_hypotheses.append((inc_dbs, inc_bar_groupings))

        _, ok_wa, dbs_wa, grps_wa = _run_dp_with_pickup_guard(em_mat_override=em_wts_aware)
        if ok_wa and dbs_wa:
            raw_hypotheses.append((dbs_wa, grps_wa))

        soft_sw = np.minimum(
            eff_switch_cost,
            np.clip(0.35 * eff_switch_cost, float(dcfg.g_cost_min), float(dcfg.g_cost_max)),
        )
        soft_sp = strong_g_peak_vec | (wts_chg_p >= float(dcfg.allow_joint_incomp_at_trans_prob))
        _, ok_soft, dbs_soft, grps_soft = _run_dp_with_pickup_guard(
            em_mat_override=em_wts_aware,
            switch_cost_vec=soft_sw,
            strong_peak_override=soft_sp,
            dwell_override=min(dwell_cap, 2),
        )
        if ok_soft and dbs_soft:
            raw_hypotheses.append((dbs_soft, grps_soft))

        # Best constant-metre grouping under joint grouping + written_ts affinity (if different from const_g)
        c2_sc = -1e18
        c2_dbs: List[int] = []
        c2_grps: List[int] = []
        for g_id in active_groupings:
            if not all(g_id in beat_allowed_g[i] for i in range(n_b)):
                continue
            bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id]
            g_sum = float(np.sum(grouping_weight * grp_lp[:, g_id] + w_look * best_g_wts_lp[:, g_id]))
            for ph0 in range(bpb):
                is_db_c = ((beat_idx_arr + ph0) % bpb) == 0
                if locked_db_beats and not all(bool(is_db_c[bi]) for bi in locked_db_beats):
                    continue
                if any(force_db_boundary[bi] and not bool(is_db_c[bi]) for bi in range(n_b)):
                    continue
                cand_dbs_c = [i for i in range(n_b) if bool(is_db_c[i])]
                if not _bars_separate_wts_locks(cand_dbs_c):
                    continue
                cand_grps_c = [g_id] * len(cand_dbs_c)
                if has_eff_locks and not _candidate_satisfies_pickup_and_wts(cand_dbs_c, cand_grps_c):
                    continue
                sc = g_sum + float(np.sum(downbeat_weight * np.where(is_db_c, log_db, log_not_db)))
                if sc > c2_sc:
                    c2_sc = sc
                    c2_dbs = cand_dbs_c
                    c2_grps = cand_grps_c
        if c2_dbs:
            raw_hypotheses.append((c2_dbs, c2_grps))

        top_m = max(1, int(dcfg.top_m_paths))
        all_dedup_hyps: List[Tuple[List[int], List[int]]] = []
        seen_sigs: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
        for h_dbs, h_grps in raw_hypotheses:
            sig = (tuple(h_dbs), tuple(h_grps))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            all_dedup_hyps.append((list(h_dbs), list(h_grps)))

        def _fast_joint_proxy(h_dbs: Sequence[int], h_grps: Sequence[int]) -> float:
            gp_p = _score_gp_sequence(h_dbs, h_grps)
            beat_g_p = [h_grps[0]] * n_b
            for b_idx, db_i in enumerate(h_dbs):
                nxt_db = h_dbs[b_idx + 1] if (b_idx + 1 < len(h_dbs)) else n_b
                start_fill = 0 if b_idx == 0 else db_i
                for k in range(start_fill, nxt_db):
                    beat_g_p[k] = h_grps[b_idx]
            wts_p = 0.0
            for k in range(n_b):
                if beat_locked_wts[k]:
                    w_req_k = next(iter(beat_locked_wts[k]))
                    wts_p += float(comb_wts_beat[k, w_req_k]) if w_req_k < comb_wts_beat.shape[1] else -10.0
                else:
                    wts_p += float(best_g_wts_lp[k, beat_g_p[k]])
            return float(gp_p + wts_p)

        scored_hyps = [
            (_fast_joint_proxy(h_d, h_g), -idx_h, h_d, h_g)
            for idx_h, (h_d, h_g) in enumerate(all_dedup_hyps)
        ]
        scored_hyps.sort(key=lambda item: (item[0], item[1]), reverse=True)
        dedup_hyps = [(item[2], item[3]) for item in scored_hyps[:top_m]]

        if not dedup_hyps:
            raise ValueError("No feasible downbeat/metre path satisfies user locks in refine_grid_with_beat_metre.")

        best_joint_sc = -1e18
        best_wts_sc = -1e18
        downbeat_indices = dedup_hyps[0][0]
        bar_groupings = dedup_hyps[0][1]
        segments = []
        for h_dbs, h_grps in dedup_hyps:
            c_dbs, c_grps = h_dbs, h_grps
            if has_local_notes_or_stats and int(local_boundary_max_shift_bars) > 0:
                c_dbs, c_grps = _refine_metre_boundaries_locally(
                    c_dbs,
                    c_grps,
                    beats_sec,
                    grp_lp,
                    log_db,
                    log_not_db,
                    notes,
                    local_onset_stats=local_onset_stats,
                    eff_switch_cost=eff_switch_cost,
                    grouping_weight=float(grouping_weight),
                    downbeat_weight=float(downbeat_weight),
                    incomplete_bar_switch_cost=float(incomplete_bar_switch_cost),
                    max_shift_bars=int(local_boundary_max_shift_bars),
                    locked_db_beats=locked_db_beats,
                    beat_allowed_groupings=beat_allowed_g,
                    force_db_boundaries=force_db_boundary,
                    beat_locked_wts=beat_locked_wts,
                )
            gp_sc_c = _score_gp_sequence(c_dbs, c_grps)
            segs_c, wts_sc_c = _solve_written_ts_for_bars(c_dbs, c_grps)
            joint_sc_c = gp_sc_c + wts_sc_c
            if joint_sc_c > best_joint_sc + 1e-6 or not segments:
                best_joint_sc = joint_sc_c
                best_wts_sc = wts_sc_c
                downbeat_indices = c_dbs
                bar_groupings = c_grps
                segments = segs_c

        extra_joint_debug = {
            "bm_joint_decoder": 1.0,
            "bm_joint_candidates": float(len(dedup_hyps)),
            "bm_joint_best_score": float(best_joint_sc),
            "bm_joint_wts_score": float(best_wts_sc),
        }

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
    new_debug["bm_const_score"] = float(const_sc)
    new_debug["bm_incoming_score"] = float(inc_sc) if inc_valid else float("nan")
    new_debug["bm_dp_score"] = float(dp_sc)
    new_debug["bm_num_segments"] = float(len(segments))
    new_debug["beat_metre_refined"] = 1.0
    if extra_joint_debug:
        new_debug.update(extra_joint_debug)

    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64))
    bpm = 60.0 / max(float(np.median(ibis)), 1e-3)
    out_grid = BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=downbeat_indices,
        metre_segments=segments,
        pickup_beats=downbeat_indices[0] if downbeat_indices else 0,
        tempo_bpm_median=float(bpm),
        beat_confidences=list(grid.beat_confidences),
        locks=list(eff_locks),
        debug=new_debug,
    )
    if eff_locks:
        from .reconciler import _respects_user_locks

        non_tempo_locks = [lk for lk in eff_locks if lk.kind != "tempo_scale"]
        if non_tempo_locks and not _respects_user_locks(out_grid, non_tempo_locks):
            raise ValueError("Refined BeatMetre grid failed user lock verification.")
    return out_grid


# ---------------------------------------------------------------------------
# Checkpoint Save / Load & Loss Function
# ---------------------------------------------------------------------------
def save_beat_metre_checkpoint(path: Path, model: BeatMetreTransformerNNX, config: BeatMetreConfig, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    raw_calib = extra.get("transition_calibration") if isinstance(extra, Mapping) else None
    g_cfg = tuple(float(v) for v in getattr(config, "grp_chg_calib", (1.0, 0.0)))
    w_cfg = tuple(float(v) for v in getattr(config, "wts_chg_calib", (1.0, 0.0)))
    g_cal = _resolve_transition_calib_pair(raw_calib, "grp_chg", g_cfg) if g_cfg == (1.0, 0.0) else g_cfg
    w_cal = _resolve_transition_calib_pair(raw_calib, "wts_chg", w_cfg) if w_cfg == (1.0, 0.0) else w_cfg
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
        use_transition_heads=bool(getattr(config, "use_transition_heads", False)),
        grp_chg_calib=g_cal,
        wts_chg_calib=w_cal,
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_beat_metre_checkpoint(path: Path) -> Tuple[BeatMetreTransformerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    extra = payload.get("extra", {}) or {}
    raw_calib = extra.get("transition_calibration") if isinstance(extra, Mapping) else None
    raw_cfg = {k: v for k, v in payload["config"].items() if k in BeatMetreConfig.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    if "grp_chg_calib" in raw_cfg and tuple(raw_cfg["grp_chg_calib"]) != (1.0, 0.0):
        raw_cfg["grp_chg_calib"] = (float(raw_cfg["grp_chg_calib"][0]), float(raw_cfg["grp_chg_calib"][1]))
    else:
        raw_cfg["grp_chg_calib"] = _resolve_transition_calib_pair(raw_calib, "grp_chg", (1.0, 0.0))
    if "wts_chg_calib" in raw_cfg and tuple(raw_cfg["wts_chg_calib"]) != (1.0, 0.0):
        raw_cfg["wts_chg_calib"] = (float(raw_cfg["wts_chg_calib"][0]), float(raw_cfg["wts_chg_calib"][1]))
    else:
        raw_cfg["wts_chg_calib"] = _resolve_transition_calib_pair(raw_calib, "wts_chg", (1.0, 0.0))
    cfg = BeatMetreConfig(**raw_cfg)
    model = BeatMetreTransformerNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, extra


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
    w_seg_pool: Optional[float] = None,
    w_piece_pool: Optional[float] = None,
    w_grp_chg: Optional[float] = None,
    w_wts_chg: Optional[float] = None,
    chg_pos_weight: float = 8.0,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Multi-task loss for BeatMetreTransformerNNX (beat, segment/piece pooling, transition boundaries, & jitter JS)."""
    cdtype = model.compute_dtype if model.compute_dtype is not None else jnp.float32
    has_trans_heads = bool(getattr(model.config, "use_transition_heads", False))
    eff_w_db = float((1.0 if has_trans_heads else 1.00) if w_downbeat is None else w_downbeat)
    eff_w_grp = float((1.0 if has_trans_heads else 0.70) if w_grouping is None else w_grouping)
    eff_w_wts = float((1.0 if has_trans_heads else 0.50) if w_written_ts is None else w_written_ts)
    eff_w_oct = float((0.5 if has_trans_heads else 0.65) if w_octave is None else w_octave)
    eff_w_seg = float((0.5 if has_trans_heads else 0.0) if w_seg_pool is None else w_seg_pool)
    eff_w_piece = float((0.25 if has_trans_heads else 0.0) if w_piece_pool is None else w_piece_pool)
    eff_w_gchg = float((0.25 if has_trans_heads else 0.0) if w_grp_chg is None else w_grp_chg)
    eff_w_wchg = float((0.25 if has_trans_heads else 0.0) if w_wts_chg is None else w_wts_chg)

    x = batch["x_beats"].astype(cdtype)
    v_mask = batch["valid_mask"].astype(jnp.float32)
    m_mask = batch["metre_mask"].astype(jnp.float32) * v_mask  # 1 only on true aligned 1x beats
    o_mask = (batch["octave_mask"].astype(jnp.float32) if "octave_mask" in batch else v_mask) * v_mask
    out = model(x, v_mask, deterministic=deterministic, rngs=rngs)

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
    oct_oh = jax.nn.one_hot(batch["octave"], 3)
    oct_sm = oct_oh * 0.96 + (0.04 / 3.0)
    oct_ce = optax.softmax_cross_entropy(out["octave_logits"].astype(jnp.float32), oct_sm)
    loss_oct = jnp.sum(oct_ce * o_mask) / jnp.maximum(1.0, jnp.sum(o_mask))

    # 5. Segment-pooled grouping + written_ts destination loss (averaged logits per contiguous constant segment)
    loss_seg = jnp.asarray(0.0, dtype=jnp.float32)
    if eff_w_seg > 0.0 and "seg_ids" in batch and "seg_grp" in batch and "seg_wts" in batch and "seg_valid" in batch:
        seg_ids = batch["seg_ids"].astype(jnp.int32)
        seg_valid = batch["seg_valid"].astype(jnp.float32)
        seg_oh = (seg_ids[:, :, None] == jnp.arange(MAX_BM_SEGS, dtype=jnp.int32)[None, None, :]).astype(jnp.float32)
        seg_oh = seg_oh * m_mask[:, :, None]
        seg_cnt = jnp.maximum(1.0, jnp.sum(seg_oh, axis=1))
        seg_grp_lg = jnp.einsum("bns,bnc->bsc", seg_oh, grp_lg) / seg_cnt[:, :, None]
        seg_wts_lg = jnp.einsum("bns,bnc->bsc", seg_oh, wts_lg) / seg_cnt[:, :, None]

        sg_oh = jax.nn.one_hot(batch["seg_grp"], NUM_PULSE_GROUPINGS)
        sg_sm = sg_oh * 0.95 + (0.05 / float(NUM_PULSE_GROUPINGS))
        sw_oh = jax.nn.one_hot(batch["seg_wts"], NUM_WRITTEN_TS)
        sw_sm = sw_oh * 0.95 + (0.05 / float(NUM_WRITTEN_TS))

        seg_has_beats = (jnp.sum(seg_oh, axis=1) > 0.5).astype(jnp.float32) * seg_valid
        seg_denom = jnp.maximum(1.0, jnp.sum(seg_has_beats))
        loss_seg_grp = jnp.sum(optax.softmax_cross_entropy(seg_grp_lg, sg_sm) * seg_has_beats) / seg_denom
        loss_seg_wts = jnp.sum(optax.softmax_cross_entropy(seg_wts_lg, sw_sm) * seg_has_beats) / seg_denom
        loss_seg = 0.5 * (loss_seg_grp + loss_seg_wts)

    # 6. Piece-pooled grouping + written_ts loss on constant-metre crops
    loss_piece = jnp.asarray(0.0, dtype=jnp.float32)
    if eff_w_piece > 0.0 and "piece_is_const" in batch and "piece_grp" in batch and "piece_wts" in batch:
        m_cnt_b = jnp.sum(m_mask, axis=1)
        p_mask = batch["piece_is_const"].astype(jnp.float32) * (m_cnt_b > 0.5).astype(jnp.float32)
        m_denom_b = jnp.maximum(1.0, m_cnt_b)
        p_grp_lg = jnp.sum(grp_lg * m_mask[:, :, None], axis=1) / m_denom_b[:, None]
        p_wts_lg = jnp.sum(wts_lg * m_mask[:, :, None], axis=1) / m_denom_b[:, None]

        pg_oh = jax.nn.one_hot(batch["piece_grp"], NUM_PULSE_GROUPINGS)
        pg_sm = pg_oh * 0.95 + (0.05 / float(NUM_PULSE_GROUPINGS))
        pw_oh = jax.nn.one_hot(batch["piece_wts"], NUM_WRITTEN_TS)
        pw_sm = pw_oh * 0.95 + (0.05 / float(NUM_WRITTEN_TS))

        p_denom = jnp.maximum(1.0, jnp.sum(p_mask))
        loss_piece_grp = jnp.sum(optax.softmax_cross_entropy(p_grp_lg, pg_sm) * p_mask) / p_denom
        loss_piece_wts = jnp.sum(optax.softmax_cross_entropy(p_wts_lg, pw_sm) * p_mask) / p_denom
        loss_piece = 0.5 * (loss_piece_grp + loss_piece_wts)

    # 7. Per-beat transition boundary BCE (grouping_change & written_change) with positive weight
    c_mask = (
        batch["change_mask"].astype(jnp.float32)
        if "change_mask" in batch
        else jnp.concatenate([jnp.zeros_like(m_mask[:, :1]), m_mask[:, 1:] * m_mask[:, :-1]], axis=1)
    ) * v_mask
    pos_w_chg = max(1.0, float(chg_pos_weight))

    loss_grp_chg = jnp.asarray(0.0, dtype=jnp.float32)
    if eff_w_gchg > 0.0 and "grouping_change_logits" in out and "grouping_change" in batch:
        gchg_lg = out["grouping_change_logits"].astype(jnp.float32)
        gchg_tgt = batch["grouping_change"].astype(jnp.float32)
        gchg_bce = optax.sigmoid_binary_cross_entropy(gchg_lg, gchg_tgt)
        gchg_w = jnp.where(gchg_tgt > 0.5, pos_w_chg, 1.0) * c_mask
        loss_grp_chg = jnp.sum(gchg_bce * gchg_w) / jnp.maximum(1.0, jnp.sum(gchg_w))

    loss_wts_chg = jnp.asarray(0.0, dtype=jnp.float32)
    if eff_w_wchg > 0.0 and "written_change_logits" in out and "written_change" in batch:
        wchg_lg = out["written_change_logits"].astype(jnp.float32)
        wchg_tgt = batch["written_change"].astype(jnp.float32)
        wchg_bce = optax.sigmoid_binary_cross_entropy(wchg_lg, wchg_tgt)
        wchg_w = jnp.where(wchg_tgt > 0.5, pos_w_chg, 1.0) * c_mask
        loss_wts_chg = jnp.sum(wchg_bce * wchg_w) / jnp.maximum(1.0, jnp.sum(wchg_w))

    # 8. Optional paired audio-jitter consistency regularization on grouping & written_ts logits
    loss_jit = jnp.asarray(0.0, dtype=jnp.float32)
    j_weight = float(jitter_consistency_weight)
    if j_weight > 0.0 and "x_beats_jitter" in batch:
        x_j = batch["x_beats_jitter"].astype(cdtype)
        out_j = model(x_j, v_mask, deterministic=deterministic, rngs=rngs)
        js_grp = _symmetric_js_divergence(out["grouping_logits"], out_j["grouping_logits"], m_mask)
        js_wts = _symmetric_js_divergence(out["written_ts_logits"], out_j["written_ts_logits"], m_mask)
        loss_jit = 0.5 * (js_grp + js_wts)

    total = (
        eff_w_db * loss_db
        + eff_w_grp * loss_grp
        + eff_w_wts * loss_wts
        + eff_w_oct * loss_oct
        + eff_w_seg * loss_seg
        + eff_w_piece * loss_piece
        + eff_w_gchg * loss_grp_chg
        + eff_w_wchg * loss_wts_chg
        + j_weight * loss_jit
    )
    return total, {
        "total": total,
        "downbeat": loss_db,
        "grouping": loss_grp,
        "written_ts": loss_wts,
        "octave": loss_oct,
        "seg_pool": loss_seg,
        "piece_pool": loss_piece,
        "grp_chg": loss_grp_chg,
        "wts_chg": loss_wts_chg,
        "jitter_consistency": loss_jit,
    }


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


def _build_bm_transition_and_segment_targets(
    m_mask: np.ndarray,
    grp_pad: np.ndarray,
    wts_pad: np.ndarray,
    max_segs: int = MAX_BM_SEGS,
) -> Dict[str, np.ndarray]:
    """Compute per-beat transition boundary targets and segment/piece-pooled metre targets."""
    n_b = len(m_mask)
    valid_b = m_mask > 0.5
    change_mask = np.zeros((n_b,), dtype=np.float32)
    grp_chg = np.zeros((n_b,), dtype=np.float32)
    wts_chg = np.zeros((n_b,), dtype=np.float32)
    if n_b >= 2:
        cm = (m_mask[1:] * m_mask[:-1]).astype(np.float32)
        cm_b = valid_b[1:] & valid_b[:-1]
        change_mask[1:] = cm
        grp_chg[1:] = ((grp_pad[1:] != grp_pad[:-1]) & cm_b).astype(np.float32)
        wts_chg[1:] = ((wts_pad[1:] != wts_pad[:-1]) & cm_b).astype(np.float32)

    seg_ids = np.full((n_b,), -1, dtype=np.int32)
    seg_grp = np.zeros((max_segs,), dtype=np.int32)
    seg_wts = np.zeros((max_segs,), dtype=np.int32)
    seg_valid = np.zeros((max_segs,), dtype=np.float32)

    cur_seg_idx = -1
    prev_was_valid = False
    prev_pair = (-1, -1)
    first_pair: Optional[Tuple[int, int]] = None
    all_same_pair = False
    for t in range(n_b):
        if not valid_b[t]:
            prev_was_valid = False
            continue
        pair = (int(grp_pad[t]), int(wts_pad[t]))
        if first_pair is None:
            first_pair = pair
            all_same_pair = True
        elif pair != first_pair:
            all_same_pair = False
        if (not prev_was_valid) or (pair != prev_pair):
            cur_seg_idx += 1
            if cur_seg_idx < max_segs:
                seg_grp[cur_seg_idx] = pair[0]
                seg_wts[cur_seg_idx] = pair[1]
                seg_valid[cur_seg_idx] = 1.0
        if 0 <= cur_seg_idx < max_segs:
            seg_ids[t] = cur_seg_idx
        prev_was_valid = True
        prev_pair = pair

    if first_pair is not None and all_same_pair:
        piece_is_const = np.float32(1.0)
        piece_grp = np.int32(first_pair[0])
        piece_wts = np.int32(first_pair[1])
    else:
        piece_is_const = np.float32(0.0)
        piece_grp = np.int32(0)
        piece_wts = np.int32(0)

    return {
        "grouping_change": grp_chg,
        "written_change": wts_chg,
        "change_mask": change_mask,
        "seg_ids": seg_ids,
        "seg_grp": seg_grp,
        "seg_wts": seg_wts,
        "seg_valid": seg_valid,
        "piece_is_const": piece_is_const,
        "piece_grp": piece_grp,
        "piece_wts": piece_wts,
    }


def _empty_bm_example(max_beats: int = BM_MAX_BEATS, feature_dim: int = BM_FEATURE_DIM) -> Dict[str, np.ndarray]:
    m_pad = np.zeros((max_beats,), dtype=np.float32)
    grp_pad = np.zeros((max_beats,), dtype=np.int32)
    wts_pad = np.zeros((max_beats,), dtype=np.int32)
    out = {
        "x_beats": np.zeros((max_beats, feature_dim), dtype=np.float32),
        "valid_mask": np.zeros((max_beats,), dtype=np.float32),
        "metre_mask": m_pad,
        "octave_mask": np.zeros((max_beats,), dtype=np.float32),
        "downbeat": np.zeros((max_beats,), dtype=np.float32),
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": np.ones((max_beats,), dtype=np.int32),
    }
    out.update(_build_bm_transition_and_segment_targets(m_pad, grp_pad, wts_pad))
    return out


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

    feats = extract_beat_sync_features(
        aug_notes, aug_peds, b_jit, m1_preds=None, feature_dim=feature_dim, start_beat_index=s_i
    )
    feats_jit: Optional[np.ndarray] = None
    if emit_jitter_pair:
        jit_notes, jit_peds = jitter_performance_for_consistency(
            aug_notes, aug_peds, rng, onset_jitter_ms=float(jitter_onset_ms)
        )
        feats_jit = extract_beat_sync_features(
            jit_notes, jit_peds, b_jit, m1_preds=None, feature_dim=feature_dim, start_beat_index=s_i
        )

    if m1_preds_use is not None:
        # Use REAL Model 1 emissions indexed at aligned pre-stretch timestamps `b_use`
        # (with `m1_dropout` during training so standalone symbolic inference stays sharp!)
        if (not augment) or (rng.random() >= m1_dropout):
            _fill_m1_summary_features(feats, b_use, m1_preds_use)
    elif augment and rng.random() < 0.40:
        # On 40% of synthetic/standalone samples (across ALL octave classes 0.5x/1x/2x so channel 32
        # never leaks the 1x label!), synthesize realistic noisy Model 1 summary channels (32..47).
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

    if feats_jit is not None:
        feats_jit[:, 32:48] = feats[:, 32:48]
        if feats.shape[1] >= 96:
            feats_jit[:, 90:96] = feats[:, 90:96]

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
    out_ex: Dict[str, np.ndarray] = {
        "x_beats": x_pad,
        "valid_mask": v_pad,
        "metre_mask": m_pad,
        "octave_mask": o_pad,
        "downbeat": db_pad,
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": oct_pad,
    }
    out_ex.update(_build_bm_transition_and_segment_targets(m_pad, grp_pad, wts_pad))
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
) -> Dict[str, np.ndarray]:
    """Build one padded training example from a REAL Model 1 + Rust predicted grid + real Model 1 emissions."""
    pred_grid: Optional[BeatGridV2] = item.get("pred_grid")
    m1_preds: Optional[Dict[str, np.ndarray]] = item.get("m1_preds")
    if pred_grid is None or len(pred_grid.beats_sec) < 4:
        return _build_augmented_bm_example(
            item["notes"],
            item["pedals"],
            item["beats_sec"],
            item["downbeats_sec"],
            item["time_signatures"],
            rng,
            beat_types=item.get("beat_types"),
            m1_preds=m1_preds,
            m1_dropout=0.30,
            max_beats=max_beats,
            feature_dim=feature_dim,
            augment=True,
            boundary_crop_prob=boundary_crop_prob,
            emit_jitter_pair=emit_jitter_pair,
            jitter_onset_ms=jitter_onset_ms,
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
    trans_indices = [e_chg for _r_chg, e_chg in align_details.get("projected_transitions", [])]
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

    feats = extract_beat_sync_features(
        aug_notes, aug_peds, b_jit, m1_preds=None, feature_dim=feature_dim, start_beat_index=s_i
    )
    feats_jit: Optional[np.ndarray] = None
    if emit_jitter_pair:
        jit_notes, jit_peds = jitter_performance_for_consistency(
            aug_notes, aug_peds, rng, onset_jitter_ms=float(jitter_onset_ms)
        )
        feats_jit = extract_beat_sync_features(
            jit_notes, jit_peds, b_jit, m1_preds=None, feature_dim=feature_dim, start_beat_index=s_i
        )
    if m1_preds is not None and rng.random() >= m1_dropout:
        _fill_m1_summary_features(feats, b_use, m1_preds)
    if feats_jit is not None:
        feats_jit[:, 32:48] = feats[:, 32:48]
        if feats.shape[1] >= 96:
            feats_jit[:, 90:96] = feats[:, 90:96]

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
    out_ex: Dict[str, np.ndarray] = {
        "x_beats": x_pad,
        "valid_mask": v_pad,
        "metre_mask": m_pad,
        "octave_mask": o_pad,
        "downbeat": db_pad,
        "grouping": grp_pad,
        "written_ts": wts_pad,
        "octave": oct_pad,
    }
    out_ex.update(_build_bm_transition_and_segment_targets(m_pad, grp_pad, wts_pad))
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
            reconciler_cfg=rec_cfg,
            offset_semantics=offset_sem,
            use_rust=True,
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

    exs: List[Dict[str, np.ndarray]] = []
    for _ in range(batch_size):
        src = str(rng.choice(names, p=probs))
        if src == "real_grid":
            bkt = real_grid_work_buckets[int(rng.integers(0, len(real_grid_work_buckets)))]
            it = bkt[int(rng.integers(0, len(bkt)))]
            ex = _build_real_grid_bm_example(
                it,
                rng,
                feature_dim=feature_dim,
                m1_dropout=0.15,
                boundary_crop_prob=boundary_crop_prob,
                emit_jitter_pair=emit_jitter,
                jitter_onset_ms=jitter_onset_ms,
            )
        elif src == "pdmx":
            if pdmx_rare_indices and pdmx_common_indices:
                if rng.random() < float(rare_metre_prob):
                    p_idx = int(pdmx_rare_indices[int(rng.integers(0, len(pdmx_rare_indices)))])
                else:
                    p_idx = int(pdmx_common_indices[int(rng.integers(0, len(pdmx_common_indices)))])
            elif pdmx_rare_indices:
                p_idx = int(pdmx_rare_indices[int(rng.integers(0, len(pdmx_rare_indices)))])
            else:
                p_idx = int(rng.integers(0, len(pdmx_scores)))
            bars, snotes, _ = pdmx_scores[p_idx]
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
            )
        else:
            bkt = oracle_work_buckets[int(rng.integers(0, len(oracle_work_buckets)))]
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
                m1_dropout=0.30,
                feature_dim=feature_dim,
                augment=True,
                boundary_crop_prob=boundary_crop_prob,
                # Keep real ASAP/external human timing intact and preserve exact 30% M1-dropout rate;
                # synthetic 1C trajectory rubato is applied only on PDMX scores above.
                rubato_aug_prob=0.0,
                emit_jitter_pair=emit_jitter,
                jitter_onset_ms=jitter_onset_ms,
            )
        exs.append(ex)
    return {k: np.stack([e[k] for e in exs], axis=0) for k in exs[0]}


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
) -> Path:
    """Build and validate a manifest-provenance OOF production beat-grid cache."""
    import dataclasses

    from .eval_m2 import _resolve_reconciler_config, _resolve_rerank_config, infer_production_beatgrid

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

    rec_cfg = _resolve_reconciler_config(reconciler_config, m1_extra)
    eff_rerank_cfg = _resolve_rerank_config(rerank_cfg)
    rec_hash = compute_reconciler_config_hash(dataclasses.asdict(rec_cfg))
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
                    reconciler_cfg=rec_cfg,
                    use_rust=bool(use_rust),
                    return_aux=True,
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


def _compute_written_to_counts(
    time_signatures: Sequence[Tuple[float, Any, Any]],
    ref_grid: BeatGridV2,
    est_db: Sequence[float],
    med_ibi_ref: float,
) -> Tuple[int, int, int]:
    """Return `(hits, n_ref, n_pred)` matching `(time_sec, destination written_ts_id)` transitions."""
    sorted_ts = sorted(time_signatures, key=lambda x: x[0])
    ref_w_chg: List[Tuple[float, int]] = []
    if sorted_ts:
        prev_rw = int(ts_to_written_id(sorted_ts[0][1]))
        for ts_t, ts_obj, *_rest in sorted_ts[1:]:
            cur_rw = int(ts_to_written_id(ts_obj))
            if cur_rw != prev_rw:
                ref_w_chg.append((float(ts_t), cur_rw))
                prev_rw = cur_rw

    est_w_chg: List[Tuple[float, int]] = []
    for seg_i in range(1, len(ref_grid.metre_segments)):
        prev_seg = ref_grid.metre_segments[seg_i - 1]
        cur_seg = ref_grid.metre_segments[seg_i]
        if int(cur_seg.written_ts_id) != int(prev_seg.written_ts_id) and 0 <= cur_seg.start_bar < len(est_db):
            est_w_chg.append((float(est_db[cur_seg.start_bar]), int(cur_seg.written_ts_id)))

    tol_w = 0.5 * float(med_ibi_ref)
    used_ew: set[int] = set()
    hits = 0
    for rc_t, rc_w in ref_w_chg:
        best_j = -1
        best_d = tol_w + 1.0
        for j_e, (ec_t, ec_w) in enumerate(est_w_chg):
            if j_e in used_ew or ec_w != rc_w:
                continue
            d_ew = abs(ec_t - rc_t)
            if d_ew <= tol_w and d_ew < best_d:
                best_d = d_ew
                best_j = j_e
        if best_j >= 0:
            used_ew.add(best_j)
            hits += 1
    return hits, len(ref_w_chg), len(est_w_chg)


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
    use_bf16: bool = True,
    lr: float = 1.5e-3,
    eval_every: int = 300,
    pdmx_mix: float = 0.35,
    max_pdmx_scores: int = 12000,
    pdmx_window_sec: float = 240.0,
    feature_dim: int = BM_FEATURE_DIM,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    jitter_consistency_weight: float = 0.0,
    jitter_onset_ms: float = 11.0,
    filter_pdmx_multi_ts: bool = False,
    min_segment_bars: int = 2,
    oof_grid_cache: Optional[Path] = None,
    oof_allowed_artifact_kinds: Optional[Sequence[str]] = None,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
    use_transition_heads: bool = False,
    w_downbeat: Optional[float] = None,
    w_grouping: Optional[float] = None,
    w_written_ts: Optional[float] = None,
    w_octave: Optional[float] = None,
    w_seg_pool: Optional[float] = None,
    w_piece_pool: Optional[float] = None,
    w_grp_chg: Optional[float] = None,
    w_wts_chg: Optional[float] = None,
    chg_pos_weight: float = 8.0,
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

    # 2. If Model 1 checkpoint or precompute seed cache is provided, load/precompute real M1 emissions + Rust grids!
    # When oof_grid_cache is active, restrict checkpoint precompute to dev items so train never sees in-sample M1 grids.
    all_for_m1 = list(dev_primary_items) if oof_grid_cache is not None else (list(train_items) + list(dev_primary_items))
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

    oracle_work_buckets = list(oracle_by_work.values())
    real_grid_work_buckets = list(real_grid_by_work.values())
    rubato_bank = extract_rubato_bank(rubato_beats)
    if pdmx_clean_dir is not None and Path(pdmx_clean_dir).is_dir():
        if filter_pdmx_multi_ts:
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
        w_real = rem * (0.35 / 0.65)
        w_ora = rem * (0.30 / 0.65)
        mix_weights = (w_real, w_ora, w_pdmx)
    else:
        w_pdmx = float(max(0.0, min(0.95, pdmx_mix))) if pdmx_scores else 0.0
        mix_weights = (0.0, 1.0 - w_pdmx, w_pdmx)

    print(
        f"BeatMetre train pool: {len(oracle_work_buckets)} ASAP works ({len(train_items)} views), "
        f"{len(real_grid_work_buckets)} real-M1-grid works, {len(dev_primary_items)} dev pieces "
        f"({dev_primary_tag}), {len(pdmx_scores)} PDMX scores ({len(pdmx_rare_indices)} rare) | "
        f"feature_dim={int(feature_dim)} | "
        f"mix(real/ora/pdmx)=({mix_weights[0]:.2f}/{mix_weights[1]:.2f}/{mix_weights[2]:.2f})",
        flush=True,
    )

    # 3. Precompute static dev feature caches on CPU (so every dev eval runs in <1 s!)
    dev_ora_cache: List[dict] = []
    dev_e2e_cache: List[dict] = []
    rust_base_db: Dict[str, List[float]] = {}
    rust_base_grp: Dict[str, List[float]] = {}
    rust_base_wts: Dict[str, List[float]] = {}
    rust_base_segs: List[int] = []

    for it in dev_primary_items:
        m1_p = it.get("m1_preds")
        b_ref = np.asarray(it["beats_sec"], dtype=np.float64)
        db_t, grp_t, wts_t = _align_beat_targets(b_ref, it["downbeats_sec"], it["time_signatures"])
        f_1x = extract_beat_sync_features(
            it["notes"], it["pedals"], b_ref, m1_preds=m1_p, feature_dim=int(feature_dim)
        )
        f_half = (
            extract_beat_sync_features(
                it["notes"], it["pedals"], b_ref[::2], m1_preds=m1_p, feature_dim=int(feature_dim)
            )
            if len(b_ref) >= 12
            else None
        )
        if len(b_ref) >= 6:
            mids = 0.5 * (b_ref[:-1] + b_ref[1:])
            b_dbl = np.empty((2 * len(b_ref) - 1,), dtype=np.float64)
            b_dbl[0::2] = b_ref
            b_dbl[1::2] = mids
            f_dbl = extract_beat_sync_features(
                it["notes"], it["pedals"], b_dbl, m1_preds=m1_p, feature_dim=int(feature_dim)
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

        pg: Optional[BeatGridV2] = it.get("pred_grid")
        if pg is not None and len(pg.beats_sec) >= 4:
            est_b = np.asarray(pg.beats_sec, dtype=np.float64)
            f_pg = extract_beat_sync_features(
                it["notes"], it["pedals"], est_b, m1_preds=m1_p, feature_dim=int(feature_dim)
            )
            f_pg_half = (
                extract_beat_sync_features(
                    it["notes"], it["pedals"], est_b[::2], m1_preds=m1_p, feature_dim=int(feature_dim)
                )
                if len(est_b) >= 12
                else None
            )
            if len(est_b) >= 6:
                pg_mids = 0.5 * (est_b[:-1] + est_b[1:])
                est_dbl = np.empty((2 * len(est_b) - 1,), dtype=np.float64)
                est_dbl[0::2] = est_b
                est_dbl[1::2] = pg_mids
                f_pg_dbl = extract_beat_sync_features(
                    it["notes"], it["pedals"], est_dbl, m1_preds=m1_p, feature_dim=int(feature_dim)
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

            _, _, _, _, pg_oct_t, pg_oct_m = _align_predicted_grid_targets(
                est_b,
                it["beats_sec"],
                it["downbeats_sec"],
                it["time_signatures"],
                ref_beat_types=it.get("beat_types"),
                tol_sec=0.070,
            )
            ref_db_arr = np.asarray(it["downbeats_sec"], dtype=np.float64)
            est_db_arr = np.asarray(pg.downbeats_sec, dtype=np.float64)
            r_dbf1 = (
                float(mir_eval.beat.f_measure(ref_db_arr, est_db_arr))
                if (len(est_db_arr) >= 1 and len(ref_db_arr) >= 1)
                else 0.0
            )
            r_md = compute_metre_diagnostics(it["beats_sec"], it["time_signatures"], pg)
            wid = it["work_id"]
            rust_base_db.setdefault(wid, []).append(r_dbf1)
            rust_base_grp.setdefault(wid, []).append(r_md.pulse_grouping_acc)
            rust_base_wts.setdefault(wid, []).append(r_md.written_ts_acc)
            rust_base_segs.append(len(pg.metre_segments))

            dev_e2e_cache.append(
                {
                    "work_id": wid,
                    "beats_sec": it["beats_sec"],
                    "downbeats_sec": ref_db_arr,
                    "time_signatures": it["time_signatures"],
                    "m1_preds": m1_p,
                    "pred_grid": pg,
                    "feats_pg": f_pg,
                    "feats_pg_half": f_pg_half,
                    "feats_pg_dbl": f_pg_dbl,
                    "pg_oct_t": pg_oct_t,
                    "pg_oct_m": pg_oct_m,
                    "pg_half_oct_t": pg_half_oct_t,
                    "pg_half_oct_m": pg_half_oct_m,
                    "pg_dbl_oct_t": pg_dbl_oct_t,
                    "pg_dbl_oct_m": pg_dbl_oct_m,
                }
            )

    if dev_e2e_cache:
        print(
            f"Raw Model 1 + Rust baseline on dev ({len(dev_e2e_cache)} pieces): "
            f"wDBF1={_work_macro_mean(rust_base_db):.3f} wGrp={_work_macro_mean(rust_base_grp):.3f} "
            f"wWts={_work_macro_mean(rust_base_wts):.3f} avgSegs={float(np.mean(rust_base_segs)):.2f}",
            flush=True,
        )

    # 4. Fork CPU prefetch worker pool BEFORE JAX touches GPU!
    _BM_FORK_CTX["oracle_work_buckets"] = oracle_work_buckets
    _BM_FORK_CTX["real_grid_work_buckets"] = real_grid_work_buckets
    _BM_FORK_CTX["pdmx_scores"] = pdmx_scores
    _BM_FORK_CTX["pdmx_rare_indices"] = pdmx_rare_indices
    _BM_FORK_CTX["pdmx_common_indices"] = pdmx_common_indices
    _BM_FORK_CTX["rubato_bank"] = rubato_bank
    _BM_FORK_CTX["boundary_crop_prob"] = float(boundary_crop_prob)
    _BM_FORK_CTX["rubato_aug_prob"] = float(rubato_aug_prob)
    _BM_FORK_CTX["jitter_consistency_weight"] = float(jitter_consistency_weight)
    _BM_FORK_CTX["jitter_onset_ms"] = float(jitter_onset_ms)

    num_workers = max(0, int(num_workers))
    proc_pool = mp.get_context("fork").Pool(processes=num_workers) if num_workers > 0 else None

    # 5. Initialize JAX GPU model, optimizer, EMA & optional gradient accumulation
    if use_bf16:
        jax.config.update("jax_default_matmul_precision", "bfloat16")
    train_cfg = BeatMetreConfig(
        feature_dim=int(feature_dim),
        compute_dtype="bfloat16" if use_bf16 else "float32",
        use_transition_heads=bool(use_transition_heads),
    )
    eval_cfg = BeatMetreConfig(
        feature_dim=int(feature_dim),
        compute_dtype="float32",
        use_transition_heads=bool(use_transition_heads),
    )
    model = BeatMetreTransformerNNX(train_cfg, rngs=nnx.Rngs(seed))
    print(
        f"Initialized BeatMetreTransformerNNX ({'BF16' if use_bf16 else 'FP32'}+Muon, "
        f"bs={batch_size}, grad_accum={grad_accum}, workers={num_workers}): {count_parameters(model):,} params",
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
        init_value=1e-5,
        peak_value=lr,
        warmup_steps=min(250, max(20, num_steps // 10)),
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
        def _micro_grad(ps, mb, mkey):
            def loss_fn(p):
                m = nnx.merge(graphdef, p, rest_state)
                return compute_beat_metre_loss(
                    m,
                    mb,
                    deterministic=False,
                    rngs=nnx.Rngs(mkey),
                    jitter_consistency_weight=float(jitter_consistency_weight),
                    w_downbeat=w_downbeat,
                    w_grouping=w_grouping,
                    w_written_ts=w_written_ts,
                    w_octave=w_octave,
                    w_seg_pool=w_seg_pool,
                    w_piece_pool=w_piece_pool,
                    w_grp_chg=w_grp_chg,
                    w_wts_chg=w_wts_chg,
                    chg_pos_weight=float(chg_pos_weight),
                )

            (_loss, met), g = jax.value_and_grad(loss_fn, has_aux=True)(ps)
            return g, met

        if grad_accum == 1:
            grads, met = _micro_grad(p_state, batch, step_key)
        else:
            mb_seq = jax.tree.map(lambda a: a.reshape((grad_accum, micro_bs) + a.shape[1:]), batch)
            mkeys = jax.random.split(step_key, grad_accum)
            g_zero = jax.tree.map(jnp.zeros_like, p_state)

            def _accum_body(g_acc, xs):
                mb, mk = xs
                g, m_aux = _micro_grad(p_state, mb, mk)
                return jax.tree.map(lambda a, b: a + b, g_acc, g), m_aux

            g_sum, met_seq = jax.lax.scan(_accum_body, g_zero, (mb_seq, mkeys))
            grads = jax.tree.map(lambda g: g / float(grad_accum), g_sum)
            met = jax.tree.map(lambda v: jnp.mean(v, axis=0), met_seq)

        updates, new_o = tx.update(grads, o_state, p_state)
        new_p = optax.apply_updates(p_state, updates)
        new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        return new_p, new_o, new_e, met

    eval_tmpl = BeatMetreTransformerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    def _eval_dev(ema_m: BeatMetreTransformerNNX) -> Dict[str, float]:
        ora_db_w: Dict[str, List[float]] = {}
        ora_grp_w: Dict[str, List[float]] = {}
        ora_wts_w: Dict[str, List[float]] = {}
        ora_oct_w: Dict[str, List[float]] = {}
        gchg_tp = gchg_fp = gchg_fn = 0
        wchg_tp = wchg_fp = wchg_fn = 0
        saw_trans_preds = False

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
            if "grouping_change_probs" in pred and len(it["grp_t"]) >= 2:
                saw_trans_preds = True
                gt_gc = it["grp_t"][1:] != it["grp_t"][:-1]
                pr_gc = np.asarray(pred["grouping_change_probs"])[1:] >= 0.5
                gchg_tp += int(np.sum(pr_gc & gt_gc))
                gchg_fp += int(np.sum(pr_gc & (~gt_gc)))
                gchg_fn += int(np.sum((~pr_gc) & gt_gc))
            if "written_change_probs" in pred and len(it["wts_t"]) >= 2:
                saw_trans_preds = True
                gt_wc = it["wts_t"][1:] != it["wts_t"][:-1]
                pr_wc = np.asarray(pred["written_change_probs"])[1:] >= 0.5
                wchg_tp += int(np.sum(pr_wc & gt_wc))
                wchg_fp += int(np.sum(pr_wc & (~gt_wc)))
                wchg_fn += int(np.sum((~pr_wc) & gt_wc))

            oct_parts = [float(np.mean(np.argmax(pred["octave_logits"], axis=-1) == OCTAVE_ONE))]
            if it["feats_half"] is not None:
                p_h = _predict_beat_metre_from_feats(ema_m, it["feats_half"], batch_size=4)
                oct_parts.append(float(np.mean(np.argmax(p_h["octave_logits"], axis=-1) == OCTAVE_HALF)))
            if it["feats_dbl"] is not None:
                p_d = _predict_beat_metre_from_feats(ema_m, it["feats_dbl"], batch_size=4)
                oct_parts.append(float(np.mean(np.argmax(p_d["octave_logits"], axis=-1) == OCTAVE_DOUBLE)))
            ora_oct_w.setdefault(wid, []).append(float(np.mean(oct_parts)))

        out_m: Dict[str, float] = {
            "dev_db_f1": _work_macro_mean(ora_db_w),
            "dev_grp_acc": _work_macro_mean(ora_grp_w),
            "dev_wts_acc": _work_macro_mean(ora_wts_w),
            "dev_oct_acc": _work_macro_mean(ora_oct_w),
            "dev_grp_chg_f1": (
                (2.0 * gchg_tp / max(1, 2 * gchg_tp + gchg_fp + gchg_fn)) if saw_trans_preds else 0.0
            ),
            "dev_wts_chg_f1": (
                (2.0 * wchg_tp / max(1, 2 * wchg_tp + wchg_fp + wchg_fn)) if saw_trans_preds else 0.0
            ),
        }

        if dev_e2e_cache:
            e2e_db_w: Dict[str, List[float]] = {}
            e2e_grp_w: Dict[str, List[float]] = {}
            e2e_wts_w: Dict[str, List[float]] = {}
            e2e_oct_w: Dict[str, List[float]] = {}
            e2e_segs: List[int] = []
            wts_to_hits = 0
            wts_to_ref = 0
            wts_to_pred = 0

            for it in dev_e2e_cache:
                wid = it["work_id"]
                bm_p = _predict_beat_metre_from_feats(ema_m, it["feats_pg"], batch_size=4)
                ref_grid = refine_grid_with_beat_metre(it["pred_grid"], bm_p, m1_preds=it["m1_preds"])
                est_db = np.asarray(ref_grid.downbeats_sec, dtype=np.float64)
                ref_db = it["downbeats_sec"]
                dbf1 = (
                    float(mir_eval.beat.f_measure(ref_db, est_db))
                    if (len(est_db) >= 1 and len(ref_db) >= 1)
                    else 0.0
                )
                md = compute_metre_diagnostics(it["beats_sec"], it["time_signatures"], ref_grid)
                e2e_db_w.setdefault(wid, []).append(dbf1)
                e2e_grp_w.setdefault(wid, []).append(md.pulse_grouping_acc)
                e2e_wts_w.setdefault(wid, []).append(md.written_ts_acc)
                e2e_segs.append(len(ref_grid.metre_segments))

                med_ibi_ref = float(np.median(np.diff(it["beats_sec"]))) if len(it["beats_sec"]) > 1 else 0.5
                h_w, r_w, p_w = _compute_written_to_counts(it["time_signatures"], ref_grid, est_db, med_ibi_ref)
                wts_to_hits += h_w
                wts_to_ref += r_w
                wts_to_pred += p_w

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
                    e2e_oct_w.setdefault(wid, []).append(float(np.mean(oct_parts)))

            out_m["dev_e2e_work_db_f1"] = _work_macro_mean(e2e_db_w)
            out_m["dev_e2e_work_grp"] = _work_macro_mean(e2e_grp_w)
            out_m["dev_e2e_work_wts"] = _work_macro_mean(e2e_wts_w)
            out_m["dev_e2e_work_oct"] = _work_macro_mean(e2e_oct_w)
            out_m["dev_e2e_avg_segs"] = float(np.mean(e2e_segs)) if e2e_segs else 0.0
            out_m["dev_e2e_written_to_f1"] = (
                1.0
                if (wts_to_ref == 0 and wts_to_pred == 0)
                else (2.0 * wts_to_hits / max(1, wts_to_ref + wts_to_pred))
            )

        return out_m

    # 6. Bounded asynchronous batch prefetch stream
    cpu_q: Optional["queue.Queue[Tuple[Optional[Dict[str, np.ndarray]], Optional[BaseException]]]"] = None
    if proc_pool is not None:
        task_args = [
            (s, seed, batch_size, mix_weights, float(pdmx_window_sec), int(feature_dim))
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
    best_score = -1.0
    best_path = output_dir / "beat_metre_best.pkl"
    history = []
    t0 = time.perf_counter()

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
                    feature_dim=int(feature_dim),
                    pdmx_rare_indices=pdmx_rare_indices,
                    pdmx_common_indices=pdmx_common_indices,
                    boundary_crop_prob=float(boundary_crop_prob),
                    rubato_aug_prob=float(rubato_aug_prob),
                    jitter_consistency_weight=float(jitter_consistency_weight),
                    jitter_onset_ms=float(jitter_onset_ms),
                )

            step_key = jax.random.fold_in(base_key, step)
            params_state, opt_state, ema_state, metrics = train_step(
                params_state, opt_state, ema_state, jax.device_put(batch_np), step_key
            )

            if step == 1 or step % 100 == 0:
                mp_m = {k: float(v) for k, v in metrics.items()}
                dt = time.perf_counter() - t0
                ms_step = (dt / step) * 1000.0
                extra_log = (
                    f" seg={mp_m['seg_pool']:.4f} pc={mp_m['piece_pool']:.4f} "
                    f"gc={mp_m['grp_chg']:.4f} wc={mp_m['wts_chg']:.4f}"
                    if use_transition_heads
                    else ""
                )
                print(
                    f"step {step:4d}/{num_steps} ({dt:5.1f}s, {ms_step:5.1f}ms/st) | tot={mp_m['total']:.4f} "
                    f"db={mp_m['downbeat']:.4f} grp={mp_m['grouping']:.4f} wts={mp_m['written_ts']:.4f} "
                    f"oct={mp_m['octave']:.4f}{extra_log}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                ema_m = nnx.merge(eval_gd, ema_state, eval_rest)
                dm = _eval_dev(ema_m)
                ora_sc = (
                    0.35 * dm["dev_db_f1"]
                    + 0.30 * dm["dev_grp_acc"]
                    + 0.20 * dm["dev_wts_acc"]
                    + 0.15 * dm["dev_oct_acc"]
                )
                if "dev_e2e_work_db_f1" in dm:
                    e2e_sc = (
                        0.35 * dm["dev_e2e_work_db_f1"]
                        + 0.30 * dm["dev_e2e_work_grp"]
                        + 0.20 * dm["dev_e2e_work_wts"]
                        + 0.15 * dm["dev_e2e_work_oct"]
                    )
                    sc = 0.75 * e2e_sc + 0.25 * ora_sc
                    print(
                        f"  [DEV step {step}] E2E wDBF1={dm['dev_e2e_work_db_f1']:.3f} "
                        f"wGrp={dm['dev_e2e_work_grp']:.3f} wWts={dm['dev_e2e_work_wts']:.3f} "
                        f"wOct={dm['dev_e2e_work_oct']:.3f} wToF1={dm['dev_e2e_written_to_f1']:.3f} "
                        f"segs={dm['dev_e2e_avg_segs']:.2f} | "
                        f"ORA wDBF1={dm['dev_db_f1']:.3f} wGrp={dm['dev_grp_acc']:.3f} "
                        f"wWts={dm['dev_wts_acc']:.3f} wOct={dm['dev_oct_acc']:.3f} "
                        f"gcF1={dm['dev_grp_chg_f1']:.3f} wcF1={dm['dev_wts_chg_f1']:.3f} | score={sc:.3f}",
                        flush=True,
                    )
                else:
                    sc = ora_sc
                    print(
                        f"  [DEV step {step}] ORA wDBF1={dm['dev_db_f1']:.3f} wGrp={dm['dev_grp_acc']:.3f} "
                        f"wWts={dm['dev_wts_acc']:.3f} wOct={dm['dev_oct_acc']:.3f} "
                        f"gcF1={dm['dev_grp_chg_f1']:.3f} wcF1={dm['dev_wts_chg_f1']:.3f} score={sc:.3f}",
                        flush=True,
                    )
                history.append({"step": step, **dm, "score": sc})
                if sc > best_score:
                    best_score = sc
                    save_beat_metre_checkpoint(best_path, ema_m, eval_cfg, {"step": step, "dev": dm, "score": sc})
                (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    finally:
        if proc_pool is not None:
            proc_pool.terminate()
            proc_pool.join()

    if history:
        best_rec = max(history, key=lambda r: float(r.get("score", -1.0)))
        (output_dir / "val_metrics.json").write_text(json.dumps(best_rec, indent=2), encoding="utf-8")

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
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--pdmx-mix", type=float, default=0.35)
    p.add_argument("--max-pdmx-scores", type=int, default=12000)
    p.add_argument("--pdmx-window-sec", type=float, default=240.0)
    p.add_argument(
        "--feature-dim",
        type=int,
        default=BM_FEATURE_DIM,
        choices=(BM_FEATURE_DIM, BM_FEATURE_DIM_V4),
        help="Beat-synchronous feature dimension (48=v3 legacy, 96=v4 with lag contour/rhythm/V->I/entropy).",
    )
    p.add_argument("--boundary-crop-prob", type=float, default=0.0, help="Probability of centering crops around TS transitions.")
    p.add_argument("--rubato-aug-prob", type=float, default=0.0, help="Probability of applying 1C expressive tempo-curve warping.")
    p.add_argument("--jitter-consistency-weight", type=float, default=0.0, help="Weight on paired audio-jitter symmetric JS consistency loss.")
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
    p.add_argument("--split-policy", type=Path, default=None, help="Optional fail-closed split_policy.json path enforcing cross-corpus work exclusions.")
    p.add_argument("--exclude-works-manifest", type=Path, default=None, help="Optional JSON manifest of extra canonical work_ids to exclude from training.")
    p.add_argument("--use-transition-heads", action=argparse.BooleanOptionalAction, default=False, help="Enable BM v6 boundary transition heads & multi-task losses.")
    p.add_argument("--w-downbeat", type=float, default=None)
    p.add_argument("--w-grouping", type=float, default=None)
    p.add_argument("--w-written-ts", type=float, default=None)
    p.add_argument("--w-octave", type=float, default=None)
    p.add_argument("--w-seg-pool", type=float, default=None)
    p.add_argument("--w-piece-pool", type=float, default=None)
    p.add_argument("--w-grp-chg", type=float, default=None)
    p.add_argument("--w-wts-chg", type=float, default=None)
    p.add_argument("--chg-pos-weight", type=float, default=8.0)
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
            use_bf16=bool(args.bf16),
            lr=args.lr,
            eval_every=args.eval_every,
            pdmx_mix=args.pdmx_mix,
            max_pdmx_scores=args.max_pdmx_scores,
            pdmx_window_sec=args.pdmx_window_sec,
            feature_dim=int(args.feature_dim),
            boundary_crop_prob=float(args.boundary_crop_prob),
            rubato_aug_prob=float(args.rubato_aug_prob),
            jitter_consistency_weight=float(args.jitter_consistency_weight),
            jitter_onset_ms=float(args.jitter_onset_ms),
            filter_pdmx_multi_ts=bool(args.filter_pdmx_multi_ts),
            min_segment_bars=int(args.min_segment_bars),
            oof_grid_cache=args.oof_grid_cache,
            oof_allowed_artifact_kinds=args.oof_allowed_artifact_kinds,
            split_policy_path=args.split_policy or args.oof_split_policy,
            exclude_works_manifest=args.exclude_works_manifest,
            use_transition_heads=bool(args.use_transition_heads),
            w_downbeat=args.w_downbeat,
            w_grouping=args.w_grouping,
            w_written_ts=args.w_written_ts,
            w_octave=args.w_octave,
            w_seg_pool=args.w_seg_pool,
            w_piece_pool=args.w_piece_pool,
            w_grp_chg=args.w_grp_chg,
            w_wts_chg=args.w_wts_chg,
            chg_pos_weight=float(args.chg_pos_weight),
            seed=args.seed,
        )
        print(f"Saved best BeatMetreTransformerNNX checkpoint to {ckpt}", flush=True)
    else:
        p.print_help()


if __name__ == "__main__":
    main()

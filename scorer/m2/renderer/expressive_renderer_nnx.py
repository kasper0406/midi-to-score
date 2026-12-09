"""Structure-Conditioned Neural Expressive Performance Renderer (`Score -> Human MIDI + Pedal`).

~7.1M-parameter Flax NNX Bidirectional RoPE Transformer (6 note-level layers + 2 beat-level layers)
with style/steadiness FiLM conditioning `(steadiness_bucket, style_z)` and exact probabilistic heads:

  - Piece/window base tempo: `base_log_ibi` Gaussian `(mu, log_sigma)`
  - Per-beat relative rubato: `log(IBI_b / base_IBI)` 2-component Gaussian MDN `(pi, mu, log_sigma)`
  - Per-beat rubato smoothness: `delta_log_ibi = log(IBI_b) - log(IBI_{b-1})` Gaussian `(mu, log_sigma)`
  - Beat-synchronous sustain pedal: `CC64` `(onset_logit, hold_logit)` Bernoulli probabilities
  - Per-note microtiming residual: `dt_beat` Gaussian `(mu, log_sigma)` (melody lead & chord rolls)
  - Per-note velocity: `(vel - 64) / 32` Gaussian `(mu, log_sigma)` (metrical accents & phrase arches)
  - Per-note key-release articulation: `log(dur_ratio)` Gaussian `(mu, log_sigma)` (calibrated to raw key-up)

Provides TWO clean public APIs:
  1. `render_score_to_performance(renderer, bars, score_notes, rng, style=...) -> SynthPerformance`
     Drop-in replacement for `synth.synthesize_expressive_performance` compatible with M1 & M2 trainers.
  2. `score_performance_likelihood(renderer, score_result, orig_notes, orig_pedals) -> Dict[str, float]`
     Exact `log p(MIDI_orig | S)` for the Bayes Cycle Critic (`cycle_critic.py`).
"""

from __future__ import annotations

import math
import pickle
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..model1_nnx import CoreMLTransformerBlock, precompute_rope_cos_sin, resolve_jnp_dtype
from ..synth import ScoreBar, ScoreNote, SynthPerformance, _build_score_beat_grid, _warp_q_array_to_sec
from ..vocab import (
    NUM_DURATION_CLASSES,
    NUM_WRITTEN_TS,
    nearest_duration_class,
    ts_to_written_id,
)
from ...types import NoteEvent, PedalInterval, ScoreResult, TimeSignature
from .score_prior_nnx import NUM_SUBDIV_CLASSES, classify_onset_subdivision

# ---------------------------------------------------------------------------
# Constants & Style Conditioning
# ---------------------------------------------------------------------------
RENDERER_MAX_NOTES: int = 512
RENDERER_MAX_BEATS: int = 256
RENDERER_NOTE_FEAT_DIM: int = 48
RENDERER_BEAT_FEAT_DIM: int = 24
RENDERER_STYLE_Z_DIM: int = 8
NUM_STEADINESS_BUCKETS: int = 4  # 0=metronomic, 1=moderate, 2=rubato, 3=neutral/unconditioned
STEADINESS_NAME_TO_ID: Dict[str, int] = {
    "metronomic": 0,
    "moderate": 1,
    "rubato": 2,
    "neutral": 3,
}
STEADINESS_ID_TO_NAME: Tuple[str, ...] = ("metronomic", "moderate", "rubato", "neutral")

_LOG_2PI: float = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class PerformanceStyle:
    """Controllable style / expressivity conditioning for `ExpressiveRendererNNX`."""

    steadiness_bucket: int = 1  # 0=metronomic, 1=moderate, 2=rubato, 3=neutral
    tempo_offset_log: float = 0.0   # shift in log(IBI): <0 faster, >0 slower
    rubato_scale: float = 0.0       # -1=metronomic, 0=moderate, +1=extreme Romantic rubato
    vel_mean_norm: float = 0.0      # (mean_vel - 68) / 20
    vel_std_norm: float = 0.0       # (std_vel - 14) / 10
    artic_log_mean: float = -0.15   # mean log(key_dur / written_dur): -0.8 staccato .. +0.1 legato
    roll_tendency: float = 0.0      # chord roll / microtiming spread
    hand_async: float = 0.0         # RH melody lead bias
    pedal_density: float = 0.0      # centered [-0.5, +0.5]
    base_ibi_override_sec: Optional[float] = None

    def to_style_z(self) -> np.ndarray:
        return np.array(
            [
                self.tempo_offset_log,
                self.rubato_scale,
                self.vel_mean_norm,
                self.vel_std_norm,
                self.artic_log_mean,
                self.roll_tendency,
                self.hand_async,
                self.pedal_density,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_preset(cls, preset: str, rng: Optional[np.random.Generator] = None) -> "PerformanceStyle":
        """Create a preset style ('metronomic', 'moderate', 'rubato', 'romantic', 'staccato', 'neutral')."""
        name = preset.strip().lower()
        jit = (lambda s: float(rng.normal(0.0, s))) if rng is not None else (lambda _s: 0.0)
        if name == "metronomic":
            return cls(
                steadiness_bucket=0,
                tempo_offset_log=jit(0.12),
                rubato_scale=-0.85 + jit(0.15),
                vel_mean_norm=jit(0.25),
                vel_std_norm=-0.3 + jit(0.2),
                artic_log_mean=-0.20 + jit(0.15),
                roll_tendency=-0.4 + jit(0.15),
                hand_async=jit(0.15),
                pedal_density=-0.25 + jit(0.2),
            )
        if name in ("rubato", "romantic", "extreme_rubato"):
            scale = 1.25 if name == "extreme_rubato" else 0.90
            return cls(
                steadiness_bucket=2,
                tempo_offset_log=0.08 + jit(0.18),
                rubato_scale=scale + jit(0.20),
                vel_mean_norm=jit(0.30),
                vel_std_norm=0.45 + jit(0.25),
                artic_log_mean=-0.05 + jit(0.18),
                roll_tendency=0.55 + jit(0.25),
                hand_async=0.25 + jit(0.25),
                pedal_density=0.25 + jit(0.20),
            )
        if name == "staccato":
            return cls(
                steadiness_bucket=0,
                tempo_offset_log=-0.10 + jit(0.12),
                rubato_scale=-0.4 + jit(0.2),
                vel_mean_norm=0.1 + jit(0.2),
                vel_std_norm=0.1 + jit(0.2),
                artic_log_mean=-0.90 + jit(0.15),
                roll_tendency=-0.5 + jit(0.1),
                hand_async=jit(0.1),
                pedal_density=-0.40 + jit(0.1),
            )
        if name == "neutral":
            return cls(steadiness_bucket=3)
        # Default: moderate
        return cls(
            steadiness_bucket=1,
            tempo_offset_log=jit(0.15),
            rubato_scale=0.0 + jit(0.20),
            vel_mean_norm=jit(0.25),
            vel_std_norm=0.0 + jit(0.20),
            artic_log_mean=-0.15 + jit(0.18),
            roll_tendency=0.0 + jit(0.20),
            hand_async=0.05 + jit(0.20),
            pedal_density=0.0 + jit(0.25),
        )


def resolve_style(
    style: Optional[Union[str, PerformanceStyle]],
    rng: Optional[np.random.Generator] = None,
) -> PerformanceStyle:
    if isinstance(style, PerformanceStyle):
        return style
    if isinstance(style, str):
        return PerformanceStyle.from_preset(style, rng=rng)
    if rng is not None:
        r = float(rng.random())
        preset = "metronomic" if r < 0.30 else ("moderate" if r < 0.70 else "rubato")
        return PerformanceStyle.from_preset(preset, rng=rng)
    return PerformanceStyle.from_preset("neutral")


# ---------------------------------------------------------------------------
# Score-Structure Feature Extraction (Notes + Beats, Unified for PDMX & ScoreResult)
# ---------------------------------------------------------------------------
def _extract_renderer_structure_arrays(
    beat_qs: np.ndarray,
    beat_is_db: np.ndarray,
    beat_ts_ids: np.ndarray,
    beat_bpbs: np.ndarray,
    beat_qpbs: np.ndarray,
    beat_is_cmp: np.ndarray,
    note_onset_q: np.ndarray,
    note_dur_q: np.ndarray,
    note_pitch: np.ndarray,
    note_staff: np.ndarray,
    note_voice: np.ndarray,
    note_is_grace: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Build rich per-note `[N, 48]` and per-beat `[B, 24]` score-structure features."""
    n_beats = len(beat_qs)
    n_notes = len(note_onset_q)
    if n_beats == 0:
        beat_qs = np.array([0.0, 1.0], dtype=np.float64)
        beat_is_db = np.array([True, False], dtype=bool)
        beat_ts_ids = np.array([0, 0], dtype=np.int32)
        beat_bpbs = np.array([4.0, 4.0], dtype=np.float64)
        beat_qpbs = np.array([1.0, 1.0], dtype=np.float64)
        beat_is_cmp = np.array([0.0, 0.0], dtype=np.float32)
        n_beats = 2

    # Compute per-beat bar_idx and beat_in_bar
    beat_bar_idx = np.zeros((n_beats,), dtype=np.int32)
    beat_bib = np.zeros((n_beats,), dtype=np.float64)
    bar_i = 0
    bib_i = 0
    for b in range(n_beats):
        if b > 0 and beat_is_db[b]:
            bar_i += 1
            bib_i = 0
        beat_bar_idx[b] = bar_i
        beat_bib[b] = float(bib_i)
        bib_i += 1
    num_bars = max(1, int(beat_bar_idx[-1]) + 1)

    # Sort notes canonically by (onset_q, staff, -pitch) while preserving orig_order map
    if n_notes > 0:
        q_key = np.rint(note_onset_q * 48.0).astype(np.int64)
        order = np.lexsort((-note_pitch, note_voice, note_staff, q_key))
    else:
        order = np.zeros((0,), dtype=np.int64)

    onset_q = note_onset_q[order]
    dur_q = np.maximum(0.0, note_dur_q[order])
    pitch = note_pitch[order]
    staff = note_staff[order]
    voice = note_voice[order]
    is_grace = note_is_grace[order]

    # Map each note to its enclosing beat index in [0, n_beats - 1]
    if n_notes > 0:
        note_beat_idx = np.clip(np.searchsorted(beat_qs, onset_q + 1e-4, side="right") - 1, 0, n_beats - 1).astype(np.int32)
    else:
        note_beat_idx = np.zeros((0,), dtype=np.int32)

    # First pass over beats: compute per-beat chroma, bass pitch, note density, register
    beat_chroma = np.zeros((n_beats, 12), dtype=np.float32)
    beat_bass_pitch = np.full((n_beats,), -1, dtype=np.int32)
    beat_min_pitch = np.full((n_beats,), 128, dtype=np.int32)
    beat_max_pitch = np.full((n_beats,), 0, dtype=np.int32)
    beat_note_count = np.zeros((n_beats,), dtype=np.int32)
    beat_rh_count = np.zeros((n_beats,), dtype=np.int32)
    beat_lh_count = np.zeros((n_beats,), dtype=np.int32)
    beat_log_dur_sum = np.zeros((n_beats,), dtype=np.float32)
    beat_onset_sets: List[set] = [set() for _ in range(n_beats)]

    for i in range(n_notes):
        bi = int(note_beat_idx[i])
        p = int(pitch[i])
        beat_chroma[bi, p % 12] += 1.0
        beat_note_count[bi] += 1
        if staff[i] == 1:
            beat_rh_count[bi] += 1
        else:
            beat_lh_count[bi] += 1
        if p < beat_min_pitch[bi]:
            beat_min_pitch[bi] = p
        if p > beat_max_pitch[bi]:
            beat_max_pitch[bi] = p
        if beat_bass_pitch[bi] < 0 or p < beat_bass_pitch[bi]:
            beat_bass_pitch[bi] = p
        beat_log_dur_sum[bi] += float(math.log2(max(0.03125, min(16.0, float(dur_q[i])))) / 4.0)
        beat_onset_sets[bi].add(int(round(float(onset_q[i]) * 24.0)))

    # Normalize chroma per beat & compute harmonic/bass change indicators
    chroma_norm = beat_chroma / np.maximum(1.0, np.sum(beat_chroma, axis=-1, keepdims=True))
    beat_bass_change = np.zeros((n_beats,), dtype=np.float32)
    beat_chroma_change = np.zeros((n_beats,), dtype=np.float32)
    last_bass = -1
    last_chroma = np.zeros((12,), dtype=np.float32)
    for b in range(n_beats):
        if beat_note_count[b] > 0:
            if last_bass >= 0 and beat_bass_pitch[b] != last_bass:
                beat_bass_change[b] = 1.0
            if np.sum(last_chroma) > 0.0:
                beat_chroma_change[b] = float(0.5 * np.sum(np.abs(chroma_norm[b] - last_chroma)))
            last_bass = int(beat_bass_pitch[b])
            last_chroma = chroma_norm[b]

    # Assemble per-beat feature matrix `[n_beats, 24]`
    beat_feats = np.zeros((n_beats, RENDERER_BEAT_FEAT_DIM), dtype=np.float32)
    for b in range(n_beats):
        bpb_b = max(1.0, float(beat_bpbs[b]))
        qpb_b = max(0.0625, float(beat_qpbs[b]))
        bib_ph = beat_bib[b] / bpb_b
        bar_b = int(beat_bar_idx[b])
        pre_db = 1.0 if (b + 1 < n_beats and beat_is_db[b + 1]) else 0.0
        cnt = int(beat_note_count[b])
        uniq_ons = len(beat_onset_sets[b])
        beat_feats[b, 0] = bib_ph
        beat_feats[b, 1] = math.sin(2.0 * math.pi * bib_ph)
        beat_feats[b, 2] = math.cos(2.0 * math.pi * bib_ph)
        beat_feats[b, 3] = 1.0 if beat_is_db[b] else 0.0
        beat_feats[b, 4] = pre_db
        beat_feats[b, 5] = bar_b / float(num_bars)
        beat_feats[b, 6] = math.sin(2.0 * math.pi * (bar_b % 4) / 4.0)
        beat_feats[b, 7] = math.cos(2.0 * math.pi * (bar_b % 4) / 4.0)
        beat_feats[b, 8] = math.sin(2.0 * math.pi * (bar_b % 8) / 8.0)
        beat_feats[b, 9] = math.cos(2.0 * math.pi * (bar_b % 8) / 8.0)
        beat_feats[b, 10] = bpb_b / 4.0
        beat_feats[b, 11] = qpb_b / 2.0
        beat_feats[b, 12] = float(beat_is_cmp[b])
        beat_feats[b, 13] = math.log1p(cnt) / 3.0
        beat_feats[b, 14] = math.log1p(uniq_ons) / 3.0
        beat_feats[b, 15] = float(beat_rh_count[b]) / max(1.0, float(cnt))
        beat_feats[b, 16] = float(beat_lh_count[b]) / max(1.0, float(cnt))
        beat_feats[b, 17] = beat_bass_change[b]
        beat_feats[b, 18] = beat_chroma_change[b]
        beat_feats[b, 19] = (beat_log_dur_sum[b] / max(1.0, float(cnt))) if cnt > 0 else 0.0
        beat_feats[b, 20] = 1.0 if cnt == 0 else 0.0
        if cnt > 0:
            beat_feats[b, 21] = (float(beat_min_pitch[b]) - 60.0) / 24.0
            beat_feats[b, 22] = (float(beat_max_pitch[b]) - 60.0) / 24.0
            beat_feats[b, 23] = float(beat_max_pitch[b] - beat_min_pitch[b]) / 48.0

    # Assemble per-note feature matrix `[n_notes, 48]` + discrete IDs
    note_feats = np.zeros((n_notes, RENDERER_NOTE_FEAT_DIM), dtype=np.float32)
    note_ts_id = np.zeros((n_notes,), dtype=np.int32)
    note_subdiv_cls = np.zeros((n_notes,), dtype=np.int32)
    note_dur_cls = np.zeros((n_notes,), dtype=np.int32)

    # Precompute simultaneous chord groups (within 1/48 quarter) for melody-top / bass-bottom / chord-size / rest-ahead
    chord_size = np.ones((n_notes,), dtype=np.int32)
    is_melody_top = np.zeros((n_notes,), dtype=np.float32)
    is_bass_bottom = np.zeros((n_notes,), dtype=np.float32)
    rest_ahead_q = np.zeros((n_notes,), dtype=np.float32)

    if n_notes > 0:
        q_buckets = np.rint(onset_q * 48.0).astype(np.int64)
        idx = 0
        while idx < n_notes:
            j = idx + 1
            while j < n_notes and q_buckets[j] == q_buckets[idx]:
                j += 1
            sz = j - idx
            chord_size[idx:j] = sz
            p_slice = pitch[idx:j]
            s_slice = staff[idx:j]
            max_p = int(np.max(p_slice))
            min_p = int(np.min(p_slice))
            rh_mask = s_slice == 1
            lh_mask = s_slice == 2
            rh_max = int(np.max(p_slice[rh_mask])) if np.any(rh_mask) else max_p
            lh_min = int(np.min(p_slice[lh_mask])) if np.any(lh_mask) else min_p
            for k in range(idx, j):
                if pitch[k] == rh_max and (staff[k] == 1 or not np.any(rh_mask)):
                    is_melody_top[k] = 1.0
                if pitch[k] == lh_min and (staff[k] == 2 or not np.any(lh_mask)):
                    is_bass_bottom[k] = 1.0
            next_gap = float(onset_q[j] - onset_q[idx]) if j < n_notes else 4.0
            # Gap past the chord's typical duration indicates a phrase breath / rest ahead
            min_end_gap = max(0.0, next_gap - float(np.median(dur_q[idx:j])))
            rest_ahead_q[idx:j] = min(4.0, min_end_gap)
            idx = j

    last_pitch_staff = [-1, -1]
    for i in range(n_notes):
        bi = int(note_beat_idx[i])
        p = int(pitch[i])
        sc = 0 if staff[i] == 1 else 1
        vc = min(3, max(0, int(voice[i]) - 1))
        bpb_i = max(1.0, float(beat_bpbs[bi]))
        qpb_i = max(0.0625, float(beat_qpbs[bi]))
        frac_in_beat = max(0.0, (float(onset_q[i]) - float(beat_qs[bi])) / qpb_i)
        bib_i = beat_bib[bi] + frac_in_beat
        bib_ph = bib_i / bpb_i
        bar_i_n = int(beat_bar_idx[bi])

        note_ts_id[i] = int(beat_ts_ids[bi])
        note_subdiv_cls[i] = classify_onset_subdivision(bib_i, is_grace=bool(is_grace[i]), dur_q=float(dur_q[i]))
        note_dur_cls[i] = (
            NUM_DURATION_CLASSES - 1 if bool(is_grace[i]) else nearest_duration_class(float(dur_q[i]))
        )

        # Melodic interval in same staff
        dp = 0 if last_pitch_staff[sc] < 0 else max(-24, min(24, p - last_pitch_staff[sc]))
        last_pitch_staff[sc] = p

        is_db_n = 1.0 if (beat_is_db[bi] and frac_in_beat < 0.025) else 0.0
        is_half_strong = 1.0 if (abs(bib_ph - 0.5) < 0.03) else 0.0
        is_long = 1.0 if float(dur_q[i]) >= 1.5 else 0.0
        cadence_prox = 1.0 if ((bar_i_n % 4 == 3) and (is_long > 0.5 or rest_ahead_q[i] > 0.25 or beat_bass_change[bi] > 0.5)) else 0.0

        f = note_feats[i]
        f[0] = (p - 60.0) / 24.0
        f[1 + (p % 12)] = 1.0
        f[13] = 1.0 if p < 48 else 0.0
        f[14] = 1.0 if 48 <= p < 60 else 0.0
        f[15] = 1.0 if 60 <= p < 72 else 0.0
        f[16] = 1.0 if p >= 72 else 0.0
        f[17 + sc] = 1.0
        f[19 + vc] = 1.0
        f[23] = min(1.5, bib_ph)
        f[24] = math.sin(2.0 * math.pi * bib_ph)
        f[25] = math.cos(2.0 * math.pi * bib_ph)
        f[26] = is_db_n
        f[27] = is_half_strong
        f[28] = bar_i_n / float(num_bars)
        f[29] = math.sin(2.0 * math.pi * (bar_i_n % 4) / 4.0)
        f[30] = math.cos(2.0 * math.pi * (bar_i_n % 4) / 4.0)
        f[31] = math.sin(2.0 * math.pi * (bar_i_n % 8) / 8.0)
        f[32] = math.cos(2.0 * math.pi * (bar_i_n % 8) / 8.0)
        f[33] = bpb_i / 4.0
        f[34] = qpb_i / 2.0
        f[35] = float(beat_is_cmp[bi])
        f[36] = min(1.0, frac_in_beat)
        f[37] = 1.0 if frac_in_beat < 0.03 else 0.0
        f[38] = math.log2(max(0.03125, min(16.0, float(dur_q[i])))) / 4.0
        f[39] = is_long
        f[40] = beat_bass_change[bi]
        f[41] = math.log1p(float(chord_size[i])) / 2.5
        f[42] = is_melody_top[i]
        f[43] = is_bass_bottom[i]
        f[44] = float(dp) / 12.0
        f[45] = abs(float(dp)) / 12.0
        f[46] = float(rest_ahead_q[i]) / 4.0
        f[47] = cadence_prox

    return {
        "note_feats": note_feats,          # [N, 48]
        "note_ts_id": note_ts_id,          # [N]
        "note_subdiv_cls": note_subdiv_cls,  # [N]
        "note_dur_cls": note_dur_cls,      # [N]
        "note_beat_idx": note_beat_idx,    # [N]
        "note_order": order,               # [N] index into original note list
        "note_onset_q": onset_q,           # [N]
        "note_dur_q": dur_q,               # [N]
        "note_pitch": pitch,               # [N]
        "note_staff": staff,               # [N]
        "beat_feats": beat_feats,          # [B, 24]
        "beat_ts_id": beat_ts_ids.astype(np.int32),  # [B]
        "beat_qs": beat_qs,                # [B]
        "beat_is_db": beat_is_db,          # [B]
    }


def extract_renderer_inputs_from_bars_notes(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
) -> Tuple[Dict[str, np.ndarray], List[Tuple[int, TimeSignature, int]]]:
    """Extract renderer score-structure tensors from PDMX `(bars, score_notes)`."""
    beat_qs, is_db_list, ts_changes = _build_score_beat_grid(bars)
    n_b = len(beat_qs)
    beat_ts_ids = np.zeros((n_b,), dtype=np.int32)
    beat_bpbs = np.full((n_b,), 4.0, dtype=np.float64)
    beat_qpbs = np.full((n_b,), 1.0, dtype=np.float64)
    beat_is_cmp = np.zeros((n_b,), dtype=np.float32)

    cur_ts = ts_changes[0][1] if ts_changes else TimeSignature(4, 4)
    cur_bpb = ts_changes[0][2] if ts_changes else 4
    tc_i = 0
    for b in range(n_b):
        while tc_i + 1 < len(ts_changes) and ts_changes[tc_i + 1][0] <= b:
            tc_i += 1
            cur_ts = ts_changes[tc_i][1]
            cur_bpb = ts_changes[tc_i][2]
        beat_ts_ids[b] = ts_to_written_id(cur_ts)
        beat_bpbs[b] = float(max(1, cur_bpb))
        beat_qpbs[b] = float(max(0.0625, cur_ts.quarters_per_beat))
        beat_is_cmp[b] = 1.0 if cur_ts.is_compound else 0.0

    valid_idx = [i for i, sn in enumerate(score_notes) if 21 <= sn.pitch <= 108]
    onset_q = np.array([score_notes[i].onset_q for i in valid_idx], dtype=np.float64)
    dur_q = np.array([max(0.0, score_notes[i].dur_q) for i in valid_idx], dtype=np.float64)
    pitch = np.array([score_notes[i].pitch for i in valid_idx], dtype=np.int32)
    staff = np.array([1 if score_notes[i].staff == 1 else 2 for i in valid_idx], dtype=np.int32)
    voice = np.array([max(1, score_notes[i].voice) for i in valid_idx], dtype=np.int32)
    is_grace = dur_q <= 0.02

    feats = _extract_renderer_structure_arrays(
        beat_qs=beat_qs,
        beat_is_db=np.asarray(is_db_list, dtype=bool),
        beat_ts_ids=beat_ts_ids,
        beat_bpbs=beat_bpbs,
        beat_qpbs=beat_qpbs,
        beat_is_cmp=beat_is_cmp,
        note_onset_q=onset_q,
        note_dur_q=dur_q,
        note_pitch=pitch,
        note_staff=staff,
        note_voice=voice,
        note_is_grace=is_grace,
    )
    # Map sorted note indices back to original score_notes indices
    orig_map = np.asarray(valid_idx, dtype=np.int64)
    feats["source_note_idx"] = orig_map[feats["note_order"]] if len(valid_idx) > 0 else np.zeros((0,), dtype=np.int64)
    return feats, ts_changes


def extract_renderer_inputs_from_score_result(score_result: ScoreResult) -> Dict[str, np.ndarray]:
    """Extract renderer score-structure tensors from a decoded `ScoreResult`."""
    grid = score_result.beat_grid
    n_b = len(grid.beats_sec) if grid is not None else 0
    if n_b < 2:
        # Synthesize minimal 2-beat grid from note span
        max_q = max((qn.onset_quarter + qn.duration_quarter for qn in score_result.notes), default=4.0)
        n_b = max(2, int(math.ceil(max_q)) + 1)
        beat_qs = np.arange(n_b, dtype=np.float64)
        beat_is_db = (np.arange(n_b) % 4) == 0
        default_ts = grid.time_signature if grid is not None else TimeSignature(4, 4)
        beat_ts_ids = np.full((n_b,), ts_to_written_id(default_ts), dtype=np.int32)
        beat_bpbs = np.full((n_b,), float(default_ts.beats_per_bar), dtype=np.float64)
        beat_qpbs = np.full((n_b,), float(default_ts.quarters_per_beat), dtype=np.float64)
        beat_is_cmp = np.full((n_b,), 1.0 if default_ts.is_compound else 0.0, dtype=np.float32)
    else:
        db_set = set(int(i) for i in grid.downbeat_indices)
        beat_is_db = np.array([b in db_set for b in range(n_b)], dtype=bool)
        default_ts = grid.time_signature
        meta_segs = score_result.metadata.get("metre_segments") if isinstance(score_result.metadata, dict) else None
        meta_qpbs = score_result.metadata.get("metre_qpb_segments") if isinstance(score_result.metadata, dict) else None

        beat_ts_ids = np.zeros((n_b,), dtype=np.int32)
        beat_bpbs = np.zeros((n_b,), dtype=np.float64)
        beat_qpbs = np.zeros((n_b,), dtype=np.float64)
        beat_is_cmp = np.zeros((n_b,), dtype=np.float32)
        beat_qs = np.zeros((n_b,), dtype=np.float64)

        # Start bar_num at -1 unconditionally so the first downbeat (even at beat 0) enters bar 0,
        # and any leading pickup beats before downbeat_indices[0] stay at bar_num=-1 -> b0=0.
        bar_num = -1
        cum_q = 0.0
        for b in range(n_b):
            if b in db_set:
                bar_num = 0 if bar_num < 0 else (bar_num + 1)
            b0 = max(0, bar_num)
            ts = default_ts
            if isinstance(meta_segs, list) and meta_segs:
                for sb, eb, sts in meta_segs:
                    if int(sb) <= b0 < int(eb):
                        ts = sts if isinstance(sts, TimeSignature) else TimeSignature.parse(str(sts))
                        break
                else:
                    lt = meta_segs[-1][2]
                    ts = lt if isinstance(lt, TimeSignature) else TimeSignature.parse(str(lt))
            qpb = float(ts.quarters_per_beat)
            if isinstance(meta_qpbs, list) and meta_qpbs:
                for sb, eb, qv in meta_qpbs:
                    if int(sb) <= b0 < int(eb):
                        qpb = float(qv)
                        break
                else:
                    qpb = float(meta_qpbs[-1][2])
            qpb = max(0.0625, qpb)
            bpb = max(1, int(round(ts.quarters_per_bar / qpb)))
            beat_ts_ids[b] = ts_to_written_id(ts)
            beat_bpbs[b] = float(bpb)
            beat_qpbs[b] = qpb
            beat_is_cmp[b] = 1.0 if ts.is_compound else 0.0
            beat_qs[b] = cum_q
            cum_q += qpb

    valid_idx = [i for i, qn in enumerate(score_result.notes) if 21 <= qn.pitch <= 108]
    onset_q = np.array([score_result.notes[i].onset_quarter for i in valid_idx], dtype=np.float64)
    dur_q = np.array([max(0.0, score_result.notes[i].duration_quarter) for i in valid_idx], dtype=np.float64)
    pitch = np.array([score_result.notes[i].pitch for i in valid_idx], dtype=np.int32)
    staff = np.array([1 if score_result.notes[i].staff == 1 else 2 for i in valid_idx], dtype=np.int32)
    voice = np.array([max(1, score_result.notes[i].voice) for i in valid_idx], dtype=np.int32)
    is_grace = np.array([bool(score_result.notes[i].is_grace) or score_result.notes[i].duration_quarter <= 0.02 for i in valid_idx], dtype=bool)

    feats = _extract_renderer_structure_arrays(
        beat_qs=beat_qs,
        beat_is_db=beat_is_db,
        beat_ts_ids=beat_ts_ids,
        beat_bpbs=beat_bpbs,
        beat_qpbs=beat_qpbs,
        beat_is_cmp=beat_is_cmp,
        note_onset_q=onset_q,
        note_dur_q=dur_q,
        note_pitch=pitch,
        note_staff=staff,
        note_voice=voice,
        note_is_grace=is_grace,
    )
    orig_map = np.asarray(valid_idx, dtype=np.int64)
    feats["source_note_idx"] = orig_map[feats["note_order"]] if len(valid_idx) > 0 else np.zeros((0,), dtype=np.int64)
    return feats


def pack_renderer_window(
    feats: Dict[str, np.ndarray],
    beat_start: int,
    beat_end: int,
    note_indices: np.ndarray,
    *,
    max_notes: int = RENDERER_MAX_NOTES,
    max_beats: int = RENDERER_MAX_BEATS,
    style: PerformanceStyle = PerformanceStyle(),
) -> Dict[str, np.ndarray]:
    """Pack a contiguous `[beat_start, beat_end)` beat slice & its notes into static `[N, ...]` / `[T_b, ...]` arrays."""
    nb = max(0, min(max_beats, beat_end - beat_start))
    nn = max(0, min(max_notes, len(note_indices)))
    sel_notes = note_indices[:nn]

    note_feats = np.zeros((max_notes, RENDERER_NOTE_FEAT_DIM), dtype=np.float32)
    note_ts_id = np.zeros((max_notes,), dtype=np.int32)
    note_subdiv_cls = np.zeros((max_notes,), dtype=np.int32)
    note_dur_cls = np.zeros((max_notes,), dtype=np.int32)
    note_beat_idx = np.zeros((max_notes,), dtype=np.int32)
    note_mask = np.zeros((max_notes,), dtype=np.float32)

    beat_feats = np.zeros((max_beats, RENDERER_BEAT_FEAT_DIM), dtype=np.float32)
    beat_ts_id = np.zeros((max_beats,), dtype=np.int32)
    beat_mask = np.zeros((max_beats,), dtype=np.float32)

    if nb > 0:
        beat_feats[:nb] = feats["beat_feats"][beat_start : beat_start + nb]
        beat_ts_id[:nb] = feats["beat_ts_id"][beat_start : beat_start + nb]
        beat_mask[:nb] = 1.0

    if nn > 0 and nb > 0:
        note_feats[:nn] = feats["note_feats"][sel_notes]
        note_ts_id[:nn] = feats["note_ts_id"][sel_notes]
        note_subdiv_cls[:nn] = feats["note_subdiv_cls"][sel_notes]
        note_dur_cls[:nn] = feats["note_dur_cls"][sel_notes]
        rel_bi = np.clip(feats["note_beat_idx"][sel_notes] - beat_start, 0, nb - 1)
        note_beat_idx[:nn] = rel_bi.astype(np.int32)
        note_mask[:nn] = 1.0

    return {
        "note_feats": note_feats,
        "note_ts_id": note_ts_id,
        "note_subdiv_cls": note_subdiv_cls,
        "note_dur_cls": note_dur_cls,
        "note_beat_idx": note_beat_idx,
        "note_mask": note_mask,
        "beat_feats": beat_feats,
        "beat_ts_id": beat_ts_id,
        "beat_mask": beat_mask,
        "steadiness_bucket": np.int32(max(0, min(NUM_STEADINESS_BUCKETS - 1, int(style.steadiness_bucket)))),
        "style_z": style.to_style_z(),
    }


# ---------------------------------------------------------------------------
# Flax NNX Neural Expressive Performance Renderer (~7.1M params default)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpressiveRendererConfig:
    """Configuration for `ExpressiveRendererNNX` (default ~7.1M parameters)."""

    max_notes: int = RENDERER_MAX_NOTES  # 512
    max_beats: int = RENDERER_MAX_BEATS  # 256
    note_feat_dim: int = RENDERER_NOTE_FEAT_DIM  # 48
    beat_feat_dim: int = RENDERER_BEAT_FEAT_DIM  # 24
    style_z_dim: int = RENDERER_STYLE_Z_DIM  # 8
    d_model: int = 256
    num_heads: int = 8
    num_note_layers: int = 6
    num_beat_layers: int = 2
    ffn_mult: int = 4
    num_ibi_mix: int = 2
    dropout_rate: float = 0.10
    base_rope_theta: float = 10000.0
    compute_dtype: str = "float32"


def _embed_one_hot(emb: nnx.Embed, idx: jax.Array, dtype) -> jax.Array:
    """Gather/scatter-free one-hot matmul embedding (eliminates GPU atomicAdd contention on small tables)."""
    w = emb.embedding[...].astype(dtype)
    oh = jax.nn.one_hot(idx, w.shape[0], dtype=dtype)
    return jnp.matmul(oh, w)


class ExpressiveRendererNNX(nnx.Module):
    """Bidirectional RoPE Note+Beat Transformer mapping score structure + style -> probabilistic MIDI."""

    def __init__(self, config: ExpressiveRendererConfig = ExpressiveRendererConfig(), *, rngs: nnx.Rngs) -> None:
        self.config = config
        d = config.d_model
        cdtype = resolve_jnp_dtype(config.compute_dtype)
        norm_dtype = jnp.float32 if cdtype == jnp.bfloat16 else None
        self.compute_dtype = cdtype

        # Style / steadiness conditioning -> FiLM (gamma, beta) for note & beat streams
        self.steadiness_emb = nnx.Embed(NUM_STEADINESS_BUCKETS, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.style_z_proj = nnx.Linear(config.style_z_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.style_mlp = nnx.Linear(d, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_film = nnx.Linear(d, 2 * d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.beat_film = nnx.Linear(d, 2 * d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)

        # Note stream embeddings & encoder (6 Bidirectional RoPE Transformer layers)
        self.note_in_proj = nnx.Linear(config.note_feat_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_ts_emb = nnx.Embed(NUM_WRITTEN_TS, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_subdiv_emb = nnx.Embed(NUM_SUBDIV_CLASSES, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_dur_emb = nnx.Embed(NUM_DURATION_CLASSES, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        self.note_blocks = nnx.List(
            [
                CoreMLTransformerBlock(
                    d_model=d,
                    num_heads=config.num_heads,
                    ffn_mult=config.ffn_mult,
                    dropout_rate=config.dropout_rate,
                    compute_dtype=cdtype,
                    rngs=rngs,
                )
                for _ in range(config.num_note_layers)
            ]
        )
        self.note_out_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Beat stream embeddings, note->beat fusion & 2-layer Beat RoPE Transformer
        self.beat_in_proj = nnx.Linear(config.beat_feat_dim, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.beat_ts_emb = nnx.Embed(NUM_WRITTEN_TS, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_to_beat_proj = nnx.Linear(d, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.beat_in_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        self.beat_blocks = nnx.List(
            [
                CoreMLTransformerBlock(
                    d_model=d,
                    num_heads=config.num_heads,
                    ffn_mult=config.ffn_mult,
                    dropout_rate=config.dropout_rate,
                    compute_dtype=cdtype,
                    rngs=rngs,
                )
                for _ in range(config.num_beat_layers)
            ]
        )
        self.beat_out_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Beat -> Note context fusion for expressive note heads
        self.beat_to_note_proj = nnx.Linear(d, d, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)
        self.note_fuse_norm = nnx.LayerNorm(d, dtype=norm_dtype, param_dtype=jnp.float32, rngs=rngs)

        # Beat-level probabilistic heads (small-variance init prevents step-0 z^2/sigma^2 NLL spikes)
        head_init = nnx.initializers.normal(stddev=0.01)
        k_mix = int(config.num_ibi_mix)
        self.base_ibi_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)           # (mu, log_sigma)
        self.ibi_mdn_head = nnx.Linear(d, 3 * k_mix, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)    # (pi, mu, log_sigma)
        self.dibi_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)               # (mu, log_sigma)
        self.pedal_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)              # (onset_logit, hold_logit)

        # Note-level probabilistic heads
        self.microtiming_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)        # (mu, log_sigma)
        self.velocity_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)           # (mu, log_sigma)
        self.articulation_head = nnx.Linear(d, 2, kernel_init=head_init, dtype=cdtype, param_dtype=jnp.float32, rngs=rngs)       # (mu, log_sigma)

        # Static RoPE tables
        n_cos, n_sin = precompute_rope_cos_sin(config.max_notes, d // config.num_heads, theta=config.base_rope_theta)
        b_cos, b_sin = precompute_rope_cos_sin(config.max_beats, d // config.num_heads, theta=config.base_rope_theta)
        self.note_rope_cos = nnx.Variable(n_cos)
        self.note_rope_sin = nnx.Variable(n_sin)
        self.beat_rope_cos = nnx.Variable(b_cos)
        self.beat_rope_sin = nnx.Variable(b_sin)

    def __call__(
        self,
        batch: Dict[str, jax.Array],
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> Dict[str, jax.Array]:
        dt = self.compute_dtype or jnp.float32
        note_feats = batch["note_feats"].astype(dt)
        beat_feats = batch["beat_feats"].astype(dt)
        b, n_notes, _ = note_feats.shape
        n_beats = beat_feats.shape[1]

        note_mask_f = batch["note_mask"].astype(dt)
        note_mask_b = batch["note_mask"] > 0.5
        note_mask_safe = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), note_mask_b[:, 1:]], axis=1)

        beat_mask_f = batch["beat_mask"].astype(dt)
        beat_mask_b = batch["beat_mask"] > 0.5
        beat_mask_safe = jnp.concatenate([jnp.ones((b, 1), dtype=jnp.bool_), beat_mask_b[:, 1:]], axis=1)

        # 1. Style / steadiness conditioning FiLM vectors
        s_vec = jax.nn.gelu(
            self.style_mlp(
                _embed_one_hot(self.steadiness_emb, batch["steadiness_bucket"], dt)
                + self.style_z_proj(batch["style_z"].astype(dt))
            )
        )  # [B, D]
        n_film = self.note_film(s_vec)
        n_gamma, n_beta = n_film[:, None, : self.config.d_model], n_film[:, None, self.config.d_model :]
        b_film = self.beat_film(s_vec)
        b_gamma, b_beta = b_film[:, None, : self.config.d_model], b_film[:, None, self.config.d_model :]

        # 2. Note-level Bidirectional RoPE Transformer
        h_n = (
            self.note_in_proj(note_feats)
            + _embed_one_hot(self.note_ts_emb, batch["note_ts_id"], dt)
            + _embed_one_hot(self.note_subdiv_emb, batch["note_subdiv_cls"], dt)
            + _embed_one_hot(self.note_dur_emb, batch["note_dur_cls"], dt)
        )
        h_n = self.note_in_norm(h_n).astype(dt)
        h_n = (h_n * (1.0 + 0.1 * jnp.tanh(n_gamma)) + n_beta) * note_mask_f[:, :, None]

        n_cos = self.note_rope_cos[...][:, :, :n_notes, :]
        n_sin = self.note_rope_sin[...][:, :, :n_notes, :]
        for blk in self.note_blocks:
            h_n = blk(h_n, note_mask_safe, n_cos, n_sin, deterministic=deterministic, rngs=rngs)
        h_n = self.note_out_norm(h_n).astype(dt) * note_mask_f[:, :, None]

        # 3. Vectorized Note -> Beat pooling via static assignment matrix A: [B, N, T_b]
        nb_idx = batch["note_beat_idx"].astype(jnp.int32)
        beat_arange = jnp.arange(n_beats, dtype=jnp.int32)[None, None, :]
        assign = (nb_idx[:, :, None] == beat_arange).astype(dt) * note_mask_f[:, :, None]  # [B, N, T_b]
        counts = jnp.maximum(jnp.asarray(1.0, dtype=dt), jnp.sum(assign, axis=1, keepdims=False))  # [B, T_b]
        pooled_notes_per_beat = jnp.einsum("bnt,bnd->btd", assign, h_n) / counts[:, :, None]

        # 4. Beat-level Bidirectional RoPE Transformer
        h_b = (
            self.beat_in_proj(beat_feats)
            + _embed_one_hot(self.beat_ts_emb, batch["beat_ts_id"], dt)
            + self.note_to_beat_proj(pooled_notes_per_beat)
        )
        h_b = self.beat_in_norm(h_b).astype(dt)
        h_b = (h_b * (1.0 + 0.1 * jnp.tanh(b_gamma)) + b_beta) * beat_mask_f[:, :, None]

        b_cos = self.beat_rope_cos[...][:, :, :n_beats, :]
        b_sin = self.beat_rope_sin[...][:, :, :n_beats, :]
        for blk in self.beat_blocks:
            h_b = blk(h_b, beat_mask_safe, b_cos, b_sin, deterministic=deterministic, rngs=rngs)
        h_b = self.beat_out_norm(h_b).astype(dt) * beat_mask_f[:, :, None]

        # 5. Beat -> Note broadcast for expressive note heads
        note_beat_ctx = jnp.einsum("bnt,btd->bnd", assign, h_b)
        h_n_fused = self.note_fuse_norm(h_n + self.beat_to_note_proj(note_beat_ctx)).astype(dt) * note_mask_f[:, :, None]

        # 6. Beat-level probabilistic heads (compute final outputs cleanly in float32)
        b_denom = jnp.maximum(jnp.asarray(1.0, dtype=dt), jnp.sum(beat_mask_f, axis=1, keepdims=True))
        piece_h = jnp.sum(h_b, axis=1) / b_denom  # [B, D]
        base_raw = self.base_ibi_head(piece_h).astype(jnp.float32)  # [B, 2]
        # Center base_log_ibi around log(0.55) ~ -0.60 at init
        base_mu = base_raw[:, 0] - 0.60
        base_log_sigma = jnp.clip(base_raw[:, 1] - 0.8, -3.0, 0.8)

        k_mix = int(self.config.num_ibi_mix)
        mdn_raw = self.ibi_mdn_head(h_b).astype(jnp.float32)  # [B, T_b, 3*K]
        ibi_pi_logits = mdn_raw[..., :k_mix]
        ibi_mu = mdn_raw[..., k_mix : 2 * k_mix]
        ibi_log_sigma = jnp.clip(mdn_raw[..., 2 * k_mix :] - 1.5, -3.5, 0.5)

        dibi_raw = self.dibi_head(h_b).astype(jnp.float32)
        dibi_mu = dibi_raw[..., 0]
        dibi_log_sigma = jnp.clip(dibi_raw[..., 1] - 2.0, -3.5, 0.5)

        pedal_logits = self.pedal_head(h_b).astype(jnp.float32)  # [B, T_b, 2]

        # 7. Note-level probabilistic heads
        dt_raw = self.microtiming_head(h_n_fused).astype(jnp.float32)
        dt_mu = 0.35 * jnp.tanh(dt_raw[..., 0])
        dt_log_sigma = jnp.clip(dt_raw[..., 1] - 2.5, -4.5, -0.5)

        vel_raw = self.velocity_head(h_n_fused).astype(jnp.float32)
        vel_mu = vel_raw[..., 0]
        vel_log_sigma = jnp.clip(vel_raw[..., 1] - 0.9, -3.0, 0.5)

        art_raw = self.articulation_head(h_n_fused).astype(jnp.float32)
        art_mu = art_raw[..., 0] - 0.15
        art_log_sigma = jnp.clip(art_raw[..., 1] - 0.9, -3.0, 0.5)

        return {
            "base_ibi_mu": base_mu,                  # [B]
            "base_ibi_log_sigma": base_log_sigma,    # [B]
            "ibi_pi_logits": ibi_pi_logits,          # [B, T_b, K]
            "ibi_mu": ibi_mu,                        # [B, T_b, K]
            "ibi_log_sigma": ibi_log_sigma,          # [B, T_b, K]
            "dibi_mu": dibi_mu,                      # [B, T_b]
            "dibi_log_sigma": dibi_log_sigma,        # [B, T_b]
            "pedal_logits": pedal_logits,            # [B, T_b, 2] (onset, hold)
            "dt_mu": dt_mu,                          # [B, N]
            "dt_log_sigma": dt_log_sigma,            # [B, N]
            "vel_mu": vel_mu,                        # [B, N]
            "vel_log_sigma": vel_log_sigma,          # [B, N]
            "art_mu": art_mu,                        # [B, N]
            "art_log_sigma": art_log_sigma,          # [B, N]
        }


# ---------------------------------------------------------------------------
# Exact Probabilistic Log-Likelihoods & Training Loss
# ---------------------------------------------------------------------------
def gaussian_log_prob(y: jax.Array, mu: jax.Array, log_sigma: jax.Array) -> jax.Array:
    """Exact Gaussian log-density `log N(y | mu, exp(log_sigma)^2)` in float32."""
    y32 = y.astype(jnp.float32)
    mu32 = mu.astype(jnp.float32)
    ls32 = log_sigma.astype(jnp.float32)
    inv_var = jnp.exp(-2.0 * ls32)
    return -0.5 * (_LOG_2PI + 2.0 * ls32 + ((y32 - mu32) ** 2) * inv_var)


def mdn_log_prob(y: jax.Array, pi_logits: jax.Array, mu: jax.Array, log_sigma: jax.Array) -> jax.Array:
    """Exact Gaussian Mixture (MDN) log-density `[B, T]` from `[B, T, K]` params."""
    log_pi = jax.nn.log_softmax(pi_logits.astype(jnp.float32), axis=-1)
    comp_lp = gaussian_log_prob(y[..., None], mu, log_sigma)
    return jax.scipy.special.logsumexp(log_pi + comp_lp, axis=-1)


def bernoulli_log_prob(y: jax.Array, logits: jax.Array) -> jax.Array:
    """Exact smooth Bernoulli log-probability `log p(y | logits)` (exact derivative at logit=0)."""
    l = logits.astype(jnp.float32)
    t = y.astype(jnp.float32)
    return -(jax.nn.softplus(l) - l * t)


def compute_renderer_loss(
    outputs: Dict[str, jax.Array],
    batch: Dict[str, jax.Array],
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute exact masked negative log-likelihood across all beat and note expressive targets."""
    b_mask = batch["beat_mask"].astype(jnp.float32)
    ibi_mask = batch["ibi_valid_mask"].astype(jnp.float32) * b_mask
    dibi_mask = batch["dibi_valid_mask"].astype(jnp.float32) * b_mask
    n_mask = batch["note_mask"].astype(jnp.float32) * batch["note_aligned_mask"].astype(jnp.float32)
    ped_mask = batch["has_pedal_mask"].astype(jnp.float32)[:, None] * b_mask

    b_denom = jnp.maximum(1.0, jnp.sum(ibi_mask))
    db_denom = jnp.maximum(1.0, jnp.sum(dibi_mask))
    n_denom = jnp.maximum(1.0, jnp.sum(n_mask))
    p_denom = jnp.maximum(1.0, jnp.sum(ped_mask))

    nll_base = -jnp.mean(
        gaussian_log_prob(batch["target_base_log_ibi"], outputs["base_ibi_mu"], outputs["base_ibi_log_sigma"])
    )
    nll_ibi = -jnp.sum(
        mdn_log_prob(batch["target_ibi_rel"], outputs["ibi_pi_logits"], outputs["ibi_mu"], outputs["ibi_log_sigma"])
        * ibi_mask
    ) / b_denom
    nll_dibi = -jnp.sum(
        gaussian_log_prob(batch["target_dibi"], outputs["dibi_mu"], outputs["dibi_log_sigma"]) * dibi_mask
    ) / db_denom
    nll_ped = -jnp.sum(
        jnp.sum(bernoulli_log_prob(batch["target_pedal"], outputs["pedal_logits"]), axis=-1) * ped_mask
    ) / p_denom

    nll_dt = -jnp.sum(
        gaussian_log_prob(batch["target_dt_beat"], outputs["dt_mu"], outputs["dt_log_sigma"]) * n_mask
    ) / n_denom
    nll_vel = -jnp.sum(
        gaussian_log_prob(batch["target_vel_norm"], outputs["vel_mu"], outputs["vel_log_sigma"]) * n_mask
    ) / n_denom
    nll_art = -jnp.sum(
        gaussian_log_prob(batch["target_art_log_ratio"], outputs["art_mu"], outputs["art_log_sigma"]) * n_mask
    ) / n_denom

    total = (
        0.50 * nll_base
        + 1.00 * nll_ibi
        + 0.75 * nll_dibi
        + 0.60 * nll_ped
        + 1.00 * nll_dt
        + 0.80 * nll_vel
        + 0.80 * nll_art
    )
    metrics = {
        "total": total,
        "base_ibi": nll_base,
        "ibi_mdn": nll_ibi,
        "dibi": nll_dibi,
        "pedal": nll_ped,
        "dt_beat": nll_dt,
        "velocity": nll_vel,
        "articulation": nll_art,
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Checkpoint Save / Load
# ---------------------------------------------------------------------------
def save_renderer_checkpoint(
    path: Path,
    model: ExpressiveRendererNNX,
    config: ExpressiveRendererConfig,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    export_cfg = ExpressiveRendererConfig(
        max_notes=config.max_notes,
        max_beats=config.max_beats,
        note_feat_dim=config.note_feat_dim,
        beat_feat_dim=config.beat_feat_dim,
        style_z_dim=config.style_z_dim,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_note_layers=config.num_note_layers,
        num_beat_layers=config.num_beat_layers,
        ffn_mult=config.ffn_mult,
        num_ibi_mix=config.num_ibi_mix,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra or {}}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_renderer_checkpoint(path: Path) -> Tuple[ExpressiveRendererNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in ExpressiveRendererConfig.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = ExpressiveRendererConfig(**raw_cfg)
    model = ExpressiveRendererNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


# ---------------------------------------------------------------------------
# Internal Windowed Inference Helper (supports arbitrary piece length)
# ---------------------------------------------------------------------------
def _plan_renderer_windows(
    note_beat_idx: np.ndarray,
    n_beats: int,
    max_notes: int,
    max_beats: int,
) -> List[Tuple[int, int, np.ndarray]]:
    """Partition a full piece into contiguous `(beat_start, beat_end, note_indices)` windows with zero skipped notes."""
    if n_beats <= 0:
        return []
    windows: List[Tuple[int, int, np.ndarray]] = []
    b_cur = 0
    while b_cur < n_beats:
        b_hi = min(n_beats, b_cur + max_beats)
        in_range = np.where((note_beat_idx >= b_cur) & (note_beat_idx < b_hi))[0]
        if len(in_range) <= max_notes:
            windows.append((b_cur, b_hi, in_range))
            b_cur = b_hi
        else:
            # Find the beat of the first overflowing note so we never truncate a beat mid-way
            overflow_beat = int(note_beat_idx[in_range[max_notes]])
            if overflow_beat > b_cur:
                b_hi = min(b_hi, overflow_beat)
                fit_notes = np.where((note_beat_idx >= b_cur) & (note_beat_idx < b_hi))[0]
                windows.append((b_cur, b_hi, fit_notes))
                b_cur = b_hi
            else:
                # Extreme edge case: a single beat alone contains > max_notes notes -> chunk it cleanly
                beat_notes = np.where(note_beat_idx == b_cur)[0]
                for s in range(0, len(beat_notes), max_notes):
                    windows.append((b_cur, b_cur + 1, beat_notes[s : s + max_notes]))
                b_cur = b_cur + 1
    return windows


def _run_renderer_over_piece(
    renderer: ExpressiveRendererNNX,
    feats: Dict[str, np.ndarray],
    style: PerformanceStyle,
    *,
    batch_size: int = 8,
) -> Dict[str, np.ndarray]:
    """Run `renderer` over all windows of a piece and stitch beat-level & note-level distributions."""
    cfg = renderer.config
    n_beats = len(feats["beat_qs"])
    n_notes = len(feats["note_onset_q"])
    k_mix = int(cfg.num_ibi_mix)

    windows = _plan_renderer_windows(feats["note_beat_idx"], n_beats, cfg.max_notes, cfg.max_beats)
    if not windows:
        return {}

    packed = [
        pack_renderer_window(feats, bs, be, n_idx, max_notes=cfg.max_notes, max_beats=cfg.max_beats, style=style)
        for bs, be, n_idx in windows
    ]

    ibi_pi_logits = np.zeros((n_beats, k_mix), dtype=np.float64)
    ibi_mu = np.zeros((n_beats, k_mix), dtype=np.float64)
    ibi_log_sigma = np.full((n_beats, k_mix), -1.5, dtype=np.float64)
    dibi_mu = np.zeros((n_beats,), dtype=np.float64)
    dibi_log_sigma = np.full((n_beats,), -2.0, dtype=np.float64)
    pedal_logits = np.zeros((n_beats, 2), dtype=np.float64)

    dt_mu = np.zeros((n_notes,), dtype=np.float64)
    dt_log_sigma = np.full((n_notes,), -2.5, dtype=np.float64)
    vel_mu = np.zeros((n_notes,), dtype=np.float64)
    vel_log_sigma = np.full((n_notes,), -0.9, dtype=np.float64)
    art_mu = np.full((n_notes,), -0.15, dtype=np.float64)
    art_log_sigma = np.full((n_notes,), -0.9, dtype=np.float64)

    base_mus: List[float] = []
    base_ls: List[float] = []
    base_wts: List[float] = []

    bsz = max(1, int(batch_size))
    for w0 in range(0, len(packed), bsz):
        chunk = packed[w0 : w0 + bsz]
        batch_jax = {
            k: jnp.asarray(np.stack([p[k] for p in chunk], axis=0))
            for k in chunk[0].keys()
        }
        outs = renderer(batch_jax, deterministic=True)
        outs_np = {k: np.asarray(v, dtype=np.float64) for k, v in outs.items()}

        for ci, (b_s, b_e, n_idx) in enumerate(windows[w0 : w0 + bsz]):
            nb = b_e - b_s
            nn = len(n_idx)
            base_mus.append(float(outs_np["base_ibi_mu"][ci]))
            base_ls.append(float(outs_np["base_ibi_log_sigma"][ci]))
            base_wts.append(float(max(1, nb)))

            ibi_pi_logits[b_s:b_e] = outs_np["ibi_pi_logits"][ci, :nb]
            ibi_mu[b_s:b_e] = outs_np["ibi_mu"][ci, :nb]
            ibi_log_sigma[b_s:b_e] = outs_np["ibi_log_sigma"][ci, :nb]
            dibi_mu[b_s:b_e] = outs_np["dibi_mu"][ci, :nb]
            dibi_log_sigma[b_s:b_e] = outs_np["dibi_log_sigma"][ci, :nb]
            pedal_logits[b_s:b_e] = outs_np["pedal_logits"][ci, :nb]

            if nn > 0:
                dt_mu[n_idx] = outs_np["dt_mu"][ci, :nn]
                dt_log_sigma[n_idx] = outs_np["dt_log_sigma"][ci, :nn]
                vel_mu[n_idx] = outs_np["vel_mu"][ci, :nn]
                vel_log_sigma[n_idx] = outs_np["vel_log_sigma"][ci, :nn]
                art_mu[n_idx] = outs_np["art_mu"][ci, :nn]
                art_log_sigma[n_idx] = outs_np["art_log_sigma"][ci, :nn]

    wts = np.asarray(base_wts, dtype=np.float64)
    wts = wts / np.maximum(1e-6, np.sum(wts))
    base_mu_agg = float(np.sum(np.asarray(base_mus) * wts))
    base_ls_agg = float(np.sum(np.asarray(base_ls) * wts))

    return {
        "base_ibi_mu": np.array(base_mu_agg, dtype=np.float64),
        "base_ibi_log_sigma": np.array(base_ls_agg, dtype=np.float64),
        "ibi_pi_logits": ibi_pi_logits,
        "ibi_mu": ibi_mu,
        "ibi_log_sigma": ibi_log_sigma,
        "dibi_mu": dibi_mu,
        "dibi_log_sigma": dibi_log_sigma,
        "pedal_logits": pedal_logits,
        "dt_mu": dt_mu,
        "dt_log_sigma": dt_log_sigma,
        "vel_mu": vel_mu,
        "vel_log_sigma": vel_log_sigma,
        "art_mu": art_mu,
        "art_log_sigma": art_log_sigma,
    }


# ---------------------------------------------------------------------------
# Public API 1: Drop-In Neural Score -> Expressive Performance Renderer
# ---------------------------------------------------------------------------
def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(1e-30, np.sum(e, axis=axis, keepdims=True))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def render_score_to_performance(
    renderer: ExpressiveRendererNNX,
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    style: Optional[Union[str, PerformanceStyle]] = None,
    rubato_regime: Optional[str] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    temperature: float = 1.0,
    simulate_v040_acoustics: Optional[bool] = False,
    corrupt_transcription: Optional[bool] = False,
    target_window_sec: Optional[float] = None,
    target_window_notes: Optional[int] = None,
    batch_size: int = 8,
) -> SynthPerformance:
    """Render `(bars, score_notes)` into an expressive human `SynthPerformance` via `ExpressiveRendererNNX`.

    Drop-in replacement for `scorer.m2.synth.synthesize_expressive_performance`: accepts identical
    keyword arguments (`rubato_regime`, `rubato_bank`, `simulate_v040_acoustics`,
    `corrupt_transcription`, `target_window_sec`, `target_window_notes`) so
    `functools.partial(render_score_to_performance, renderer)` plugs directly into
    `train_model1.py` and `train_model2.py`.
    """
    del rubato_bank  # Neural renderer generates causally score-conditioned rubato directly
    if simulate_v040_acoustics is None:
        simulate_v040_acoustics = bool(rng.random() < 0.35)
    if corrupt_transcription is None:
        corrupt_transcription = (
            bool(rng.random() < 0.80) if simulate_v040_acoustics else bool(rng.random() < 0.55)
        )
    eff_style = resolve_style(style if style is not None else rubato_regime, rng=rng)
    temp = max(0.0, float(temperature))

    feats, ts_changes = extract_renderer_inputs_from_bars_notes(bars, score_notes)
    beat_qs = feats["beat_qs"]
    is_db = feats["beat_is_db"]
    n_beats = len(beat_qs)
    n_notes = len(feats["note_onset_q"])

    preds = _run_renderer_over_piece(renderer, feats, eff_style, batch_size=batch_size)
    if not preds:
        downbeats_sec = [0.5] if (n_beats > 0 and is_db[0]) else []
        return SynthPerformance(
            notes=[],
            pedals=[],
            beats_sec=[0.5, 1.0][: max(1, n_beats)],
            downbeats_sec=downbeats_sec,
            beat_types=["db" if d else "b" for d in is_db],
            time_signatures=[(0.5, ts_changes[0][1], ts_changes[0][2])] if ts_changes else [(0.5, TimeSignature(4, 4), 4)],
            offset_semantics=1.0 if simulate_v040_acoustics else 0.0,
            perf_to_score_idx=[],
        )

    # 1. Sample smooth causally score-conditioned log-IBI trajectory
    #    Note: `base_ibi_head` is already FiLM-conditioned on `style_z[0] = tempo_offset_log`.
    if eff_style.base_ibi_override_sec is not None:
        base_log_ibi = math.log(max(0.16, min(2.2, float(eff_style.base_ibi_override_sec))))
    else:
        b_mu = float(preds["base_ibi_mu"])
        b_sig = math.exp(float(preds["base_ibi_log_sigma"])) * temp
        base_log_ibi = float(b_mu + rng.normal(0.0, b_sig)) if b_sig > 0.0 else b_mu
        base_log_ibi = max(math.log(0.16), min(math.log(2.2), base_log_ibi))

    log_pi = preds["ibi_pi_logits"] - np.max(preds["ibi_pi_logits"], axis=-1, keepdims=True)
    log_pi = log_pi - np.log(np.sum(np.exp(log_pi), axis=-1, keepdims=True))
    ibi_mu = preds["ibi_mu"]
    ibi_var = np.maximum(1e-4, np.exp(2.0 * preds["ibi_log_sigma"]))
    dibi_mu = preds["dibi_mu"]
    dibi_var = np.maximum(1e-4, np.exp(2.0 * preds["dibi_log_sigma"]))

    # Exact normalized MDN x AR-1 Gaussian product sampling:
    # Component weights incorporate the exact Gaussian overlap Z_k = N(m_ar; m_marg_k, v_marg_k + v_ar).
    log_ibi_rel = np.zeros((n_beats,), dtype=np.float64)
    k_mix = log_pi.shape[-1]
    for b in range(n_beats):
        if b == 0:
            post_p = np.exp(log_pi[b])
            post_p = post_p / np.maximum(1e-12, np.sum(post_p))
            comp = int(rng.choice(k_mix, p=post_p)) if (k_mix > 1 and temp > 0.0) else int(np.argmax(post_p))
            mean_b = float(ibi_mu[b, comp])
            std_b = math.sqrt(float(ibi_var[b, comp])) * temp
        else:
            m_ar = float(log_ibi_rel[b - 1] + dibi_mu[b])
            v_ar = float(dibi_var[b])
            v_sum = ibi_var[b] + v_ar
            log_z = -0.5 * (_LOG_2PI + np.log(v_sum) + ((m_ar - ibi_mu[b]) ** 2) / v_sum)
            log_w = log_pi[b] + log_z
            log_w = log_w - np.max(log_w)
            post_p = np.exp(log_w)
            post_p = post_p / np.maximum(1e-12, np.sum(post_p))
            comp = int(rng.choice(k_mix, p=post_p)) if (k_mix > 1 and temp > 0.0) else int(np.argmax(post_p))
            m_marg = float(ibi_mu[b, comp])
            v_marg = float(ibi_var[b, comp])
            prec = (1.0 / v_marg) + (1.0 / v_ar)
            mean_b = ((m_marg / v_marg) + (m_ar / v_ar)) / prec
            std_b = math.sqrt(1.0 / prec) * temp
        sample_b = mean_b + (float(rng.normal(0.0, std_b)) if std_b > 0.0 else 0.0)
        log_ibi_rel[b] = max(-1.35, min(1.35, sample_b))

    # Integrate elapsed seconds per beat directly (matching training targets `diff(beats_sec)` across mixed metres)
    ibis = np.clip(np.exp(base_log_ibi + log_ibi_rel), 0.16, 2.2)
    t0 = float(rng.uniform(0.2, 1.2))
    beats_sec = np.empty((n_beats,), dtype=np.float64)
    beats_sec[0] = t0
    if n_beats > 1:
        beats_sec[1:] = t0 + np.cumsum(ibis[:-1])

    # 2. Sample beat-synchronous sustain pedal (CC64) intervals
    p_onset = _sigmoid_np(preds["pedal_logits"][:, 0])
    p_hold = _sigmoid_np(preds["pedal_logits"][:, 1])
    pedals: List[PedalInterval] = []
    ped_active_start: Optional[float] = None
    for b in range(n_beats - 1):
        t_b = float(beats_sec[b])
        t_next = float(beats_sec[b + 1])
        onset_hit = (float(rng.random()) < float(p_onset[b])) if temp > 0.0 else (float(p_onset[b]) >= 0.5)
        hold_hit = (float(rng.random()) < float(p_hold[b])) if temp > 0.0 else (float(p_hold[b]) >= 0.5)

        if onset_hit:
            # Close existing pedal interval with clean re-pedaling gap
            if ped_active_start is not None:
                t_close = max(ped_active_start + 0.05, t_b - 0.015)
                if t_close > ped_active_start + 0.04:
                    pedals.append(PedalInterval(ped_active_start, t_close, 1.0))
            ped_active_start = t_b + (float(rng.uniform(-0.02, 0.04)) if temp > 0.0 else 0.01)
            if not hold_hit:
                t_close = max(ped_active_start + 0.06, t_next - 0.02)
                pedals.append(PedalInterval(ped_active_start, t_close, 1.0))
                ped_active_start = None
        elif hold_hit:
            if ped_active_start is None:
                ped_active_start = t_b
        else:
            if ped_active_start is not None:
                t_close = max(ped_active_start + 0.05, t_b - 0.01)
                if t_close > ped_active_start + 0.04:
                    pedals.append(PedalInterval(ped_active_start, t_close, 1.0))
                ped_active_start = None
    if ped_active_start is not None and n_beats >= 2:
        t_close = max(ped_active_start + 0.06, float(beats_sec[-1]))
        pedals.append(PedalInterval(ped_active_start, t_close, 1.0))

    # 3. Sample per-note microtiming, velocity, and key-release articulation
    perf_notes: List[NoteEvent] = []
    perf_to_score: List[Optional[int]] = []

    if n_notes > 0:
        q_ons = feats["note_onset_q"]
        q_durs = np.maximum(0.03125, feats["note_dur_q"])
        pitches = feats["note_pitch"]
        src_idxs = feats["source_note_idx"]
        nb_idx = feats["note_beat_idx"]

        t_nom = _warp_q_array_to_sec(q_ons, beat_qs, beats_sec)
        t_off_written = _warp_q_array_to_sec(q_ons + q_durs, beat_qs, beats_sec)
        written_durs = np.maximum(0.032, t_off_written - t_nom)
        local_ibis = ibis[np.clip(nb_idx, 0, n_beats - 1)]

        dt_std = np.exp(preds["dt_log_sigma"]) * temp
        dt_beat = preds["dt_mu"] + (rng.normal(0.0, dt_std) if temp > 0.0 else 0.0)
        dt_beat = np.clip(dt_beat, -0.35, 0.35)
        t_ons = np.maximum(0.0, t_nom + dt_beat * local_ibis)

        vel_std = np.exp(preds["vel_log_sigma"]) * temp
        vel_norm = preds["vel_mu"] + (rng.normal(0.0, vel_std) if temp > 0.0 else 0.0)
        vel_ints = np.clip(np.rint(64.0 + 32.0 * vel_norm).astype(np.int32), 12, 124)

        art_std = np.exp(preds["art_log_sigma"]) * temp
        log_ratio = preds["art_mu"] + (rng.normal(0.0, art_std) if temp > 0.0 else 0.0)
        dur_ratio = np.clip(np.exp(log_ratio), 0.12, 2.5)
        raw_durs = np.clip(written_durs * dur_ratio, 0.032, 12.0)
        t_offs = t_ons + raw_durs

        # Optional acoustic sustain-pedal extension (matching v0.4.0 --apply-sustain)
        if simulate_v040_acoustics and pedals:
            ped_on = np.array([p.onset_sec for p in pedals], dtype=np.float64)
            ped_off = np.array([p.offset_sec for p in pedals], dtype=np.float64)
            p_idx = np.searchsorted(ped_on, t_offs + 0.02, side="right") - 1
            in_p = (p_idx >= 0) & (t_offs <= ped_off[np.maximum(0, p_idx)])
            t_offs = np.where(in_p, np.maximum(t_offs, ped_off[np.maximum(0, p_idx)]), t_offs)

            # Cap at next onset of same pitch
            order_p = np.lexsort((t_ons, pitches))
            sp_pitches = pitches[order_p]
            sp_ons = t_ons[order_p]
            same_next = sp_pitches[:-1] == sp_pitches[1:]
            if np.any(same_next):
                cur_i = order_p[:-1][same_next]
                cap_v = np.maximum(t_ons[cur_i] + 0.03, sp_ons[1:][same_next] - 0.01)
                t_offs[cur_i] = np.minimum(t_offs[cur_i], cap_v)

        ord_idx = np.lexsort((pitches, t_ons))
        perf_notes = [
            NoteEvent(float(t_ons[k]), float(t_offs[k]), int(pitches[k]), int(vel_ints[k]), f"s{int(src_idxs[k])}")
            for k in ord_idx
        ]
        perf_to_score = [int(src_idxs[k]) for k in ord_idx]

    # 4. Optional transcription-error corruption layer (matching synth.py)
    if corrupt_transcription and perf_notes:
        miss_rate = float(rng.uniform(0.005, 0.040))
        ghost_rate = float(rng.uniform(0.003, 0.020))
        onset_jitter = float(rng.uniform(0.005, 0.016))
        noisy_notes: List[NoteEvent] = []
        noisy_map: List[Optional[int]] = []
        for nt, sidx in zip(perf_notes, perf_to_score):
            if rng.random() < miss_rate * (1.8 if nt.velocity < 45 else 0.8):
                continue
            on = max(0.0, nt.onset_sec + float(rng.normal(0.0, onset_jitter)))
            off = max(on + 0.03, nt.offset_sec + float(rng.normal(0.0, 0.022)))
            vel = max(1, min(127, int(round(nt.velocity + rng.normal(0.0, 7.0)))))
            noisy_notes.append(NoteEvent(on, off, nt.pitch, vel, nt.note_id))
            noisy_map.append(sidx)
            if rng.random() < ghost_rate:
                gp = nt.pitch + int(rng.choice([-12, 12, 19]))
                if 21 <= gp <= 108:
                    g_on = max(0.0, on + float(rng.uniform(-0.02, 0.03)))
                    noisy_notes.append(
                        NoteEvent(g_on, g_on + float(rng.uniform(0.08, 0.28)), gp, max(10, vel - 25), f"g_{nt.note_id}")
                    )
                    noisy_map.append(None)
        comb = sorted(zip(noisy_notes, noisy_map), key=lambda pair: (pair[0].onset_sec, pair[0].pitch))
        perf_notes = [c[0] for c in comb]
        perf_to_score = [c[1] for c in comb]

    # 5. Optional window slicing (if caller requests a time/note slice)
    if target_window_sec is not None and len(beats_sec) >= 2:
        total_sec = float(beats_sec[-1])
        win_span = float(target_window_sec) + 1.0
        if total_sec > win_span:
            t_lo = float(rng.uniform(0.0, total_sec - win_span))
            t_hi = t_lo + win_span
            b_keep = [i for i, t in enumerate(beats_sec) if t_lo - 1.0 <= t <= t_hi + 1.0]
            if len(b_keep) >= 2:
                b_lo, b_hi = b_keep[0], b_keep[-1] + 1
                active_ts = ts_changes[0] if ts_changes else (0, TimeSignature(4, 4), 4)
                for ts_e in ts_changes:
                    if ts_e[0] <= b_lo:
                        active_ts = ts_e
                    else:
                        break
                new_ts = [(0, active_ts[1], active_ts[2])]
                for bi, ts_o, bpb in ts_changes:
                    if b_lo < bi < b_hi:
                        new_ts.append((bi - b_lo, ts_o, bpb))
                ts_changes = new_ts
                beats_sec = beats_sec[b_lo:b_hi] - t_lo
                is_db = is_db[b_lo:b_hi]
                kept_pairs = [
                    (NoteEvent(nt.onset_sec - t_lo, nt.offset_sec - t_lo, nt.pitch, nt.velocity, nt.note_id), si)
                    for nt, si in zip(perf_notes, perf_to_score)
                    if nt.offset_sec > t_lo and nt.onset_sec < t_hi
                ]
                perf_notes = [p[0] for p in kept_pairs]
                perf_to_score = [p[1] for p in kept_pairs]
                pedals = [
                    PedalInterval(max(0.0, p.onset_sec - t_lo), p.offset_sec - t_lo, p.value)
                    for p in pedals
                    if p.offset_sec > t_lo and p.onset_sec < t_hi
                ]

    if target_window_notes is not None and len(perf_notes) > target_window_notes + 48:
        span_n = target_window_notes + 32
        s_off = int(rng.integers(0, len(perf_notes) - span_n + 1))
        perf_notes = perf_notes[s_off : s_off + span_n]
        perf_to_score = perf_to_score[s_off : s_off + span_n]

    downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
    beat_types = ["db" if d else "b" for d in is_db]
    time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]

    return SynthPerformance(
        notes=perf_notes,
        pedals=pedals,
        beats_sec=[float(x) for x in beats_sec],
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        offset_semantics=1.0 if simulate_v040_acoustics else 0.0,
        perf_to_score_idx=perf_to_score,
    )


# ---------------------------------------------------------------------------
# Public API 2: Exact Likelihood `log p(MIDI_orig | S)` for Bayes Cycle Critic
# ---------------------------------------------------------------------------
def _align_score_notes_to_orig(
    score_result: ScoreResult,
    orig_notes: Sequence[NoteEvent],
    sorted_src_indices: np.ndarray,
) -> Tuple[List[Optional[NoteEvent]], float]:
    """Align each canonically-sorted `ScoreResult` note to its corresponding `orig_notes` `NoteEvent`."""
    n_score = len(sorted_src_indices)
    if n_score == 0 or not orig_notes:
        return [None] * n_score, 0.0

    by_id: Dict[str, List[int]] = {}
    by_pitch: Dict[int, List[int]] = {}
    for oi, nt in enumerate(orig_notes):
        if nt.note_id:
            by_id.setdefault(nt.note_id, []).append(oi)
        by_pitch.setdefault(int(nt.pitch), []).append(oi)

    used_orig = np.zeros((len(orig_notes),), dtype=bool)
    matched: List[Optional[NoteEvent]] = [None] * n_score
    n_matched = 0

    for si_pos, src_i in enumerate(sorted_src_indices):
        qn = score_result.notes[int(src_i)]
        chosen: Optional[int] = None
        # Pass 1: exact note_id + pitch match
        if qn.note_id and qn.note_id in by_id:
            for oi in by_id[qn.note_id]:
                if not used_orig[oi] and orig_notes[oi].pitch == qn.pitch:
                    chosen = oi
                    break
        # Pass 2: nearest unused same-pitch note within 180 ms
        if chosen is None:
            best_dt = 0.18
            for oi in by_pitch.get(int(qn.pitch), ()):
                if used_orig[oi]:
                    continue
                dt = abs(orig_notes[oi].onset_sec - qn.onset_sec)
                if dt < best_dt:
                    best_dt = dt
                    chosen = oi
        if chosen is not None:
            used_orig[chosen] = True
            matched[si_pos] = orig_notes[chosen]
            n_matched += 1

    # Return recall against `orig_notes` (so deleting difficult notes never inflates coverage!)
    recall_rate = float(n_matched) / float(max(1, len(orig_notes)))
    return matched, recall_rate


def _extract_beat_pedal_targets(
    beats_sec: np.ndarray,
    pedals: Sequence[PedalInterval],
) -> np.ndarray:
    """Extract beat-synchronous `[B, 2]` `(pedal_onset, pedal_hold)` binary targets from `PedalInterval`s."""
    n_b = len(beats_sec)
    out = np.zeros((n_b, 2), dtype=np.float64)
    if n_b < 2 or not pedals:
        return out
    for b in range(n_b - 1):
        t0 = float(beats_sec[b])
        t1 = float(beats_sec[b + 1])
        span = max(1e-4, t1 - t0)
        onset_flag = 0.0
        overlap = 0.0
        for p in pedals:
            if p.offset_sec <= t0 - 0.05:
                continue
            if p.onset_sec >= t1 + 0.05:
                continue
            if t0 - 0.06 <= p.onset_sec < t1 - 0.02:
                onset_flag = 1.0
            ov = min(t1, p.offset_sec) - max(t0, p.onset_sec)
            if ov > 0.0:
                overlap += ov
        out[b, 0] = onset_flag
        out[b, 1] = 1.0 if (overlap / span) >= 0.45 else 0.0
    return out


def _gaussian_lp_np(y: np.ndarray, mu: np.ndarray, log_sigma: np.ndarray) -> np.ndarray:
    inv_var = np.exp(-2.0 * log_sigma)
    return -0.5 * (_LOG_2PI + 2.0 * log_sigma + ((y - mu) ** 2) * inv_var)


def _mdn_lp_np(y: np.ndarray, pi_logits: np.ndarray, mu: np.ndarray, log_sigma: np.ndarray) -> np.ndarray:
    m_pi = np.max(pi_logits, axis=-1, keepdims=True)
    log_pi = (pi_logits - m_pi) - np.log(np.sum(np.exp(pi_logits - m_pi), axis=-1, keepdims=True))
    comp = _gaussian_lp_np(y[..., None], mu, log_sigma)
    tot = log_pi + comp
    m_t = np.max(tot, axis=-1)
    return m_t + np.log(np.sum(np.exp(tot - m_t[..., None]), axis=-1))


def _bernoulli_lp_np(y: np.ndarray, logits: np.ndarray) -> np.ndarray:
    return -(np.logaddexp(0.0, logits) - logits * y)


def score_performance_likelihood(
    renderer: ExpressiveRendererNNX,
    score_result: ScoreResult,
    orig_notes: Sequence[NoteEvent],
    orig_pedals: Sequence[PedalInterval],
    *,
    style: Optional[Union[str, PerformanceStyle]] = None,
    marginalize_steadiness: bool = True,
    batch_size: int = 8,
) -> Dict[str, object]:
    """Compute seconds-domain performance log-likelihood + beat-grid tempo/pedal score `log p(MIDI_orig | S)`.

    Note-level terms (`log_p_microtiming`, `log_p_velocity`, `log_p_articulation`) are exact
    seconds-domain log-densities (including the `-log(local_ibi)` change-of-variables Jacobian on
    onset microtiming and `-log(dur_sec)` on key-release duration) summed over ALL `len(orig_notes)`
    with explicit background penalties for any deleted/unexplained original notes or extra spurious
    score notes, so candidates with different beat grids or note counts are compared fairly.

    When `style is None` and `marginalize_steadiness=True`, computes exact posterior weights across
    the 3 steadiness buckets (`metronomic`, `moderate`, `rubato`) on the fixed candidate `S`.
    """
    feats = extract_renderer_inputs_from_score_result(score_result)
    grid = score_result.beat_grid
    beats_sec = np.asarray(grid.beats_sec, dtype=np.float64) if (grid is not None and grid.beats_sec) else np.zeros((0,), dtype=np.float64)
    n_b = len(feats["beat_qs"])
    n_notes = len(feats["note_onset_q"])
    n_orig = len(orig_notes)

    if len(beats_sec) < 2 or n_b < 2 or n_notes == 0 or n_orig == 0:
        return {
            "log_p_total": -1e3,
            "log_p_base_tempo": -50.0,
            "log_p_ibi": -50.0,
            "log_p_ibi_smooth": -50.0,
            "log_p_microtiming": -50.0,
            "log_p_velocity": -50.0,
            "log_p_articulation": -50.0,
            "log_p_pedal": 0.0,
            "n_beats_scored": 0,
            "n_notes_scored": 0,
            "match_rate": 0.0,
            "precision_rate": 0.0,
            "best_steadiness_bucket": "neutral",
        }

    # Ensure beats_sec length matches n_b
    n_b_eff = min(n_b, len(beats_sec))
    ibis = np.clip(np.diff(beats_sec[:n_b_eff]), 0.06, 5.0)
    obs_base_log_ibi = float(math.log(max(0.06, float(np.median(ibis)))))
    obs_ibi_rel = np.clip(np.log(ibis) - obs_base_log_ibi, -4.0, 4.0)  # [n_b_eff - 1]
    obs_dibi = np.zeros((n_b_eff - 1,), dtype=np.float64)
    if len(ibis) >= 2:
        obs_dibi[1:] = np.clip(np.diff(np.log(ibis)), -4.0, 4.0)

    # Extract beat-synchronous pedal targets
    has_pedals = len(orig_pedals) > 0
    obs_pedal = _extract_beat_pedal_targets(beats_sec[:n_b_eff], orig_pedals)

    # Align score notes to original performance notes & compute empirical targets
    matched_orig, recall_rate = _align_score_notes_to_orig(score_result, orig_notes, feats["source_note_idx"])
    beat_qs = feats["beat_qs"]
    t_nom = _warp_q_array_to_sec(feats["note_onset_q"], beat_qs[:n_b_eff], beats_sec[:n_b_eff])
    t_off_written = _warp_q_array_to_sec(
        feats["note_onset_q"] + np.maximum(0.03125, feats["note_dur_q"]),
        beat_qs[:n_b_eff],
        beats_sec[:n_b_eff],
    )
    written_durs = np.maximum(0.032, t_off_written - t_nom)
    nb_idx = np.clip(feats["note_beat_idx"], 0, max(0, len(ibis) - 1))
    local_ibis = np.maximum(0.05, ibis[nb_idx])

    aligned_mask = np.zeros((n_notes,), dtype=bool)
    obs_dt_beat = np.zeros((n_notes,), dtype=np.float64)
    obs_vel_norm = np.zeros((n_notes,), dtype=np.float64)
    obs_art_log = np.zeros((n_notes,), dtype=np.float64)
    obs_dur_sec = np.full((n_notes,), 0.25, dtype=np.float64)

    for i, orig_nt in enumerate(matched_orig):
        if orig_nt is None:
            continue
        aligned_mask[i] = True
        # Wide safety cap (±20 beats) preserves monotonic tail penalty for distant onsets
        obs_dt_beat[i] = float(np.clip((orig_nt.onset_sec - t_nom[i]) / float(local_ibis[i]), -20.0, 20.0))
        obs_vel_norm[i] = (float(orig_nt.velocity) - 64.0) / 32.0
        d_sec = max(0.02, float(orig_nt.duration_sec))
        obs_dur_sec[i] = d_sec
        obs_art_log[i] = float(math.log(max(0.02, min(10.0, d_sec / float(written_durs[i])))))

    n_aligned = int(np.sum(aligned_mask))
    n_missing_orig = max(0, n_orig - n_aligned)
    n_extra_score = max(0, n_notes - n_aligned)
    precision_rate = float(n_aligned) / float(max(1, n_notes))

    if style is not None:
        eval_styles = [resolve_style(style)]
    elif marginalize_steadiness:
        eval_styles = [
            PerformanceStyle(steadiness_bucket=0),
            PerformanceStyle(steadiness_bucket=1),
            PerformanceStyle(steadiness_bucket=2),
        ]
    else:
        eval_styles = [PerformanceStyle(steadiness_bucket=3)]

    # Background log-likelihood per missing original note (prevents deleting hard notes to boost avg)
    _BG_DT_LP = -12.0
    _BG_VEL_LP = -4.0
    _BG_ART_LP = -4.0

    def _eval_one_style(st: PerformanceStyle) -> Tuple[float, Dict[str, float]]:
        preds = _run_renderer_over_piece(renderer, feats, st, batch_size=batch_size)
        lp_base = float(_gaussian_lp_np(np.array(obs_base_log_ibi), preds["base_ibi_mu"], preds["base_ibi_log_sigma"]))
        m_b = len(ibis)
        ibi_arr = _mdn_lp_np(
            obs_ibi_rel,
            preds["ibi_pi_logits"][:m_b],
            preds["ibi_mu"][:m_b],
            preds["ibi_log_sigma"][:m_b],
        )
        lp_ibi = float(np.mean(ibi_arr))
        if m_b >= 2:
            dibi_arr = _gaussian_lp_np(
                obs_dibi[1:],
                preds["dibi_mu"][1:m_b],
                preds["dibi_log_sigma"][1:m_b],
            )
            lp_dibi = float(np.mean(dibi_arr))
        else:
            dibi_arr = np.zeros((0,), dtype=np.float64)
            lp_dibi = 0.0

        if has_pedals and m_b > 0:
            ped_arr = np.sum(_bernoulli_lp_np(obs_pedal[:m_b], preds["pedal_logits"][:m_b]), axis=-1)
            lp_ped = float(np.mean(ped_arr))
        else:
            ped_arr = np.zeros((0,), dtype=np.float64)
            lp_ped = 0.0

        if n_aligned > 0:
            # Exact seconds-domain onset density: log p(r) - log(local_ibi)
            dt_sec_arr = (
                _gaussian_lp_np(obs_dt_beat[aligned_mask], preds["dt_mu"][aligned_mask], preds["dt_log_sigma"][aligned_mask])
                - np.log(local_ibis[aligned_mask])
            )
            vel_arr = _gaussian_lp_np(obs_vel_norm[aligned_mask], preds["vel_mu"][aligned_mask], preds["vel_log_sigma"][aligned_mask])
            # Exact seconds-domain duration density: log p(log_ratio) - log(dur_sec)
            art_sec_arr = (
                _gaussian_lp_np(obs_art_log[aligned_mask], preds["art_mu"][aligned_mask], preds["art_log_sigma"][aligned_mask])
                - np.log(obs_dur_sec[aligned_mask])
            )
            lp_dt = float((np.sum(dt_sec_arr) + n_missing_orig * _BG_DT_LP) / float(n_orig))
            lp_vel = float((np.sum(vel_arr) + n_missing_orig * _BG_VEL_LP) / float(n_orig))
            lp_art = float((np.sum(art_sec_arr) + n_missing_orig * _BG_ART_LP) / float(n_orig))
        else:
            lp_dt, lp_vel, lp_art = _BG_DT_LP, _BG_VEL_LP, _BG_ART_LP

        # Explicit insertion penalty for spurious extra score notes not present in orig_notes
        extra_pen = -2.0 * (float(n_extra_score) / float(n_orig))

        lp_tot = (
            0.75 * lp_base
            + 1.00 * lp_ibi
            + 0.75 * lp_dibi
            + 0.50 * lp_ped
            + 1.25 * lp_dt
            + 0.75 * lp_vel
            + 0.75 * lp_art
            + extra_pen
        )
        # Whole-piece unnormalized log-likelihood on this fixed candidate S for exact bucket posterior weights
        full_ll = (
            lp_base
            + float(np.sum(ibi_arr))
            + float(np.sum(dibi_arr))
            + float(np.sum(ped_arr))
            + float(n_orig) * (lp_dt + lp_vel + lp_art)
        )
        return full_ll, {
            "log_p_total": lp_tot,
            "log_p_base_tempo": lp_base,
            "log_p_ibi": lp_ibi,
            "log_p_ibi_smooth": lp_dibi,
            "log_p_microtiming": lp_dt,
            "log_p_velocity": lp_vel,
            "log_p_articulation": lp_art,
            "log_p_pedal": lp_ped,
        }

    eval_out = [_eval_one_style(st) for st in eval_styles]
    full_lls = np.array([x[0] for x in eval_out], dtype=np.float64)
    per_style = [x[1] for x in eval_out]
    best_i = int(np.argmax(full_lls))
    best_bucket_name = STEADINESS_ID_TO_NAME[eval_styles[best_i].steadiness_bucket]

    if len(per_style) == 1:
        agg = dict(per_style[0])
    else:
        # Exact posterior weights over steadiness buckets given the full piece on this candidate S
        m_ll = float(np.max(full_lls))
        w_post = np.exp(full_lls - m_ll)
        w_post = w_post / np.maximum(1e-12, np.sum(w_post))
        agg = {
            k: float(np.sum(w_post * np.array([d[k] for d in per_style], dtype=np.float64)))
            for k in per_style[0].keys()
        }

    return {
        **agg,
        "n_beats_scored": int(len(ibis)),
        "n_notes_scored": int(n_aligned),
        "match_rate": float(recall_rate),
        "precision_rate": float(precision_rate),
        "best_steadiness_bucket": best_bucket_name,
    }

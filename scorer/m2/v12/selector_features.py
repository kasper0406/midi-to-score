"""Pure CPU, Rust-mirrorable per-candidate feature extractor for the v1.2 Level Selector.

Hard invariants:
- ZERO `jax`, `jaxlib`, `flax`, or `optax` imports (strictly CPU-only & fork-safe).
- Zero hardcoded user or sealed-split paths.
- Clean modular schema shared across Ablation A (`dp_sym_bm`) and Ablation B (`dp_sym_bm_m2`):
    * Block `dp`  (16 features): exact duration-normalized DP score terms,
                                 `ibi_probs_55` band mass & peak distance, M1 phase cosine,
                                 and candidate provenance metadata.
    * Block `sym` (18 features): whole-piece symbolic piano hierarchy on trimmed `(notes, pedals)`.
    * Block `bm`  (14 features): BeatMetre v2.0 candidate signals (8 core + 6 phase_logits).
    * Block `m2`  ( 6 features): Model 2 Pass-1 notation-simplicity features.
  Total base features per candidate: `16 + 18 + 14 + 6 = 54`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..beatgrid_v2 import BeatGridV2
from ..reconciler import (
    MAX_FERMATA_FRAMES,
    MAX_IBI_FRAMES,
    MIN_IBI_FRAMES,
    TAIL_STOP_BONUS_PER_SEC,
    TAIL_STOP_MISS_WEIGHT,
    TAIL_STOP_SILENT_MASS,
    ReconcilerConfig,
    score_beatgrid_under_emissions,
)
from ..rerank import compute_beat_metre_candidate_score
from ..vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    IBI_BASE_SEC,
    IBI_BIN_CENTERS_55_SEC,
    IBI_BIN_CENTERS_SEC,
    IBI_BINS_PER_OCTAVE,
    NUM_IBI_BINS,
    NUM_IBI_BINS_55,
    NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
)
from ...types import NoteEvent, PedalInterval

# ---------------------------------------------------------------------------
# Feature Schema Definition (single source of truth for Python, tests & Rust)
# ---------------------------------------------------------------------------
CLUSTER_GAP_SEC: float = 0.030
BASS_PITCH_MAX_EXCL: int = 55  # pitch < 55 (< G3)
CHROMA_SSM_LAGS: Tuple[int, ...] = (1, 2, 3, 4, 6)

DP_TERM_NAMES: Tuple[str, ...] = (
    "event_logodds",
    "ibi",
    "subbeat",
    "phase",
    "missed_beat",
    "grouping",
    "huber",
    "rubato_extra",
    "fermata",
    "metre_change",
    "phase_resync",
    "seed_offset",
    "tail_stop",
    "written_ts",
    "written_ts_change",
)

DP_FEATURE_NAMES: Tuple[str, ...] = (
    "ibi_dn",
    "event_lo_dn",
    "subbeat_dn",
    "phase_dn",
    "missed_dn",
    "grouping_dn",
    "huber_pb",
    "total_dn",
    "ibi55_band_mass",
    "ibi55_dist_to_peak_log2",
    "m1_phase_cos_mean",
    "is_primary",
    "is_dn_true",
    "log2_ibi_ratio_vs_prim",
    "log2_cand_ibi",
    "n_beats_ratio",
)

SYM_FEATURE_NAMES: Tuple[str, ...] = (
    "sym_clusters_per_beat",
    "sym_notes_per_beat",
    "sym_log2_med_ioi_over_ibi",
    "sym_log2_med_dur_over_ibi",
    "sym_ph_onbeat",
    "sym_ph_half",
    "sym_ph_ternary",
    "sym_ph_quarter",
    "sym_bass55_onbeat_hit",
    "sym_bass55_contrast",
    "sym_bass55_new_pc_rate",
    "sym_vel_contrast",
    "sym_chroma_ssm_lag1",
    "sym_chroma_ssm_lag2",
    "sym_chroma_ssm_lag3",
    "sym_chroma_ssm_lag4",
    "sym_chroma_ssm_lag6",
    "sym_pedal_change_contrast",
)

BM_FEATURE_NAMES: Tuple[str, ...] = (
    "bm_p_oct_half",
    "bm_p_oct_one",
    "bm_p_oct_double",
    "bm_cand_score",
    "bm_grp_max",
    "bm_grp_entropy",
    "bm_wts_max",
    "bm_db_sharpness",
    "bm_ph_max_mean",
    "bm_ph_ent_mean",
    "bm_ph_p0_qsharp",
    "bm_ph_adv_coh",
    "bm_ph_top_phase_frac",
    "bm_ph_high_mass",
)

M2_FEATURE_NAMES: Tuple[str, ...] = (
    "m2_mean_onset_nll",
    "m2_fallback_rate",
    "m2_extreme_subdiv_rate",
    "m2_p_scale_half",
    "m2_p_scale_one",
    "m2_p_scale_double",
)

ALL_BASE_FEATURE_NAMES: Tuple[str, ...] = (
    DP_FEATURE_NAMES + SYM_FEATURE_NAMES + BM_FEATURE_NAMES + M2_FEATURE_NAMES
)
BASE_FEATURE_INDEX: Dict[str, int] = {k: i for i, k in enumerate(ALL_BASE_FEATURE_NAMES)}

NO_DELTA_FEATURES: frozenset[str] = frozenset(
    {
        "is_primary",
        "is_dn_true",
        "log2_ibi_ratio_vs_prim",
        "log2_cand_ibi",
        "n_beats_ratio",
    }
)

COMPACT_CONTEXT_FEATURES: Tuple[str, ...] = (
    "is_primary",
    "is_dn_true",
    "log2_ibi_ratio_vs_prim",
    "log2_cand_ibi",
    "n_beats_ratio",
)

ABLATION_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "dp_sym": ("dp", "sym"),
    "dp_sym_bm": ("dp", "sym", "bm"),
    "dp_sym_bm_m2": ("dp", "sym", "bm", "m2"),
}

BLOCK_TO_FEATURES: Dict[str, Tuple[str, ...]] = {
    "dp": DP_FEATURE_NAMES,
    "sym": SYM_FEATURE_NAMES,
    "bm": BM_FEATURE_NAMES,
    "m2": M2_FEATURE_NAMES,
}

_MIN_IBI_SEC_F32 = float(IBI_BIN_CENTERS_SEC[0])
_MAX_IBI_SEC_F32 = float(IBI_BIN_CENTERS_SEC[NUM_IBI_BINS - 1])


def make_default_dn_config() -> ReconcilerConfig:
    """Build the default duration-normalized reconciler config matching v1.1.0 (`bs=2, cap=8000`)."""
    return dataclasses.replace(
        ReconcilerConfig(),
        duration_normalize=True,
        candidate_block_size=2,
        max_candidates_per_5min=8000,
    )


DEFAULT_DN_CFG: ReconcilerConfig = make_default_dn_config()


def get_schema_feature_names(
    ablation: str = "dp_sym_bm_m2",
    feature_mode: str = "raw_plus_delta",
) -> List[str]:
    """Return ordered feature column names for a given ablation and representation mode."""
    if ablation not in ABLATION_BLOCKS:
        raise ValueError(f"Unknown ablation={ablation!r}; expected one of {sorted(ABLATION_BLOCKS)}")
    blocks = ABLATION_BLOCKS[ablation]
    raw_names: List[str] = []
    for blk in blocks:
        raw_names.extend(BLOCK_TO_FEATURES[blk])
    delta_names = [f"d_{nm}" for nm in raw_names if nm not in NO_DELTA_FEATURES]
    if feature_mode == "raw":
        return raw_names
    if feature_mode == "delta_plus_ctx":
        return [nm for nm in COMPACT_CONTEXT_FEATURES if nm in raw_names] + delta_names
    if feature_mode == "raw_plus_delta":
        return raw_names + delta_names
    raise ValueError(
        f"Unknown feature_mode={feature_mode!r}; expected 'raw', 'delta_plus_ctx', or 'raw_plus_delta'"
    )


def _safe_float(x: float, lo: float = -1e4, hi: float = 1e4, default: float = 0.0) -> float:
    v = float(x)
    if not math.isfinite(v):
        return float(default)
    if v < lo:
        return float(lo)
    if v > hi:
        return float(hi)
    return v


def _median_positive_ibi(beats_sec: np.ndarray, default: float = 0.5) -> float:
    if beats_sec.size < 2:
        return float(default)
    dt = np.diff(beats_sec)
    pos = dt[dt > 1e-4]
    if pos.size == 0:
        return float(default)
    med = float(np.median(pos))
    return med if (math.isfinite(med) and med > 1e-4) else float(default)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.size == 0:
        return x
    m = np.max(x, axis=-1, keepdims=True)
    ex = np.exp(np.clip(x - m, -60.0, 60.0))
    return ex / np.maximum(1e-30, np.sum(ex, axis=-1, keepdims=True))


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Self-Contained Exact DP Term Decomposition (matches Rust `rescore.rs`)
# ---------------------------------------------------------------------------
def _compute_tok_stride(n_frames: int, n_tok: int) -> int:
    if n_tok == 0:
        return 2
    return max(1, int(round(float(n_frames) / float(n_tok))))


def _frames_to_coarse_bin(d_frames: int) -> int:
    ibi_sec = max(float(d_frames) * FRAME_HOP_SEC, 0.10)
    val = min(max(ibi_sec, _MIN_IBI_SEC_F32), _MAX_IBI_SEC_F32)
    idx = int(round(24.0 + IBI_BINS_PER_OCTAVE * math.log2(val / IBI_BASE_SEC)))
    return max(0, min(NUM_IBI_BINS - 1, idx))


def _huber(x: float, delta: float) -> float:
    ax = abs(x)
    if ax <= delta:
        return 0.5 * ax * ax
    return delta * (ax - 0.5 * delta)


def _log_softmax_rows(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(logits, dtype=np.float64)
    if x.size == 0:
        return x, np.zeros((x.shape[-1] if x.ndim == 2 else 0,), dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    ex = np.exp(x - m)
    ls = np.log(np.sum(ex, axis=1, keepdims=True))
    lp = (x - m) - ls
    return lp, np.mean(lp, axis=0)


def _build_missed_beat_prefix(p_ev: np.ndarray, subbeat: Optional[np.ndarray]) -> np.ndarray:
    n_f = int(p_ev.shape[0])
    cs = np.zeros((n_f + 1,), dtype=np.float64)
    acc = 0.0
    ln2 = math.log(2.0)
    for f in range(n_f):
        v = 0.0
        if 1 <= f < n_f - 1 and p_ev[f] >= p_ev[f - 1] and p_ev[f] > p_ev[f + 1] and p_ev[f] > 0.50:
            sb_v = float(np.clip(float(subbeat[f]), 0.0, 1.0)) if subbeat is not None else 0.0
            p_eff = min(max(float(p_ev[f]) - 0.5 * sb_v, 0.0), 0.98)
            if p_eff > 0.50:
                v = -math.log(1.0 - p_eff) - ln2
        acc += v
        cs[f + 1] = acc
    return cs


def decompose_beatgrid_score(
    grid: BeatGridV2,
    emissions: Mapping[str, Any],
    config: ReconcilerConfig,
    *,
    ibi_prior: Optional[np.ndarray] = None,
    assert_rust_parity: bool = False,
    parity_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Exact pure-Python per-term mirror of Rust `score_beatgrid_under_emissions`."""
    n_beats = len(grid.beats_sec)
    ev_raw = np.asarray(emissions["event_probs"], dtype=np.float64)
    ibi_raw = np.asarray(emissions["ibi_probs"], dtype=np.float64)
    grp_raw = np.asarray(emissions["grouping_logits"], dtype=np.float64)
    chg_raw = np.asarray(emissions["ts_change_probs"], dtype=np.float64)
    n_frames = int(ev_raw.shape[0])
    n_tok = int(grp_raw.shape[0])

    if n_beats == 0 or n_frames < 20 or n_tok == 0:
        empty = {k: 0.0 for k in DP_TERM_NAMES}
        empty["total"] = 0.0
        return {"terms": empty, "rust_total": 0.0, "parity_abs_err": 0.0}

    tok_stride = _compute_tok_stride(n_frames, n_tok)
    chg_is_frame_rate = (int(chg_raw.shape[0]) == n_frames) and (n_tok != n_frames)

    grp_lp, mean_grp = _log_softmax_rows(grp_raw)
    grp_lp_adj = grp_lp + mean_grp[None, :]
    m_adj = np.max(grp_lp_adj, axis=1, keepdims=True)
    grp_lp = (grp_lp_adj - m_adj) - np.log(np.sum(np.exp(grp_lp_adj - m_adj), axis=1, keepdims=True))

    p0 = np.clip(ev_raw[:, 0], 1e-6, 1.0)
    p1 = np.clip(ev_raw[:, 1], 1e-6, 1.0)
    p2 = np.clip(ev_raw[:, 2], 1e-6, 1.0)
    lp0 = np.log(p0)
    lo_beat = (np.log(p1) - lp0) * float(config.event_logodds_scale)
    lo_db = (np.log(p2) - lp0) * float(config.event_logodds_scale) + float(config.downbeat_bonus)
    p_ev_all = np.clip(p1 + p2, 0.0, 1.0)

    if ibi_prior is not None:
        pr = np.clip(np.asarray(ibi_prior, dtype=np.float64), 1e-5, 1.0)
        prior_log = np.log(pr / float(np.sum(pr)))
    else:
        prior_log = np.full((NUM_IBI_BINS,), -math.log(float(NUM_IBI_BINS)), dtype=np.float64)

    phase_sc = (
        np.asarray(emissions["phase_sc"], dtype=np.float64)
        if (config.phase_weight > 0.0 and emissions.get("phase_sc") is not None)
        else None
    )
    subbeat = (
        np.asarray(emissions["subbeat_probs"], dtype=np.float64)
        if (config.subbeat_weight > 0.0 and emissions.get("subbeat_probs") is not None)
        else None
    )

    max_delta = max(1, min(NUM_IBI_BINS - 1, int(config.max_ibi_delta_bins)))
    db_set = set(int(i) for i in grid.downbeat_indices)
    beat_frames = [max(0, min(n_frames - 1, int(round(float(t) * FRAME_RATE_HZ)))) for t in grid.beats_sec]
    beat_grps = [max(0, min(NUM_PULSE_GROUPINGS - 1, int(grid.segment_at_beat(b).pulse_grouping_id))) for b in range(n_beats)]

    use_missed_beat = float(config.missed_beat_weight) > 0.0
    cs_miss = _build_missed_beat_prefix(p1 + p2, subbeat) if use_missed_beat else np.zeros((0,), dtype=np.float64)

    def _sb_end_pen(f_idx: int) -> float:
        if subbeat is None:
            return 0.0
        return 0.5 * float(config.subbeat_weight) * max(
            0.0, min(max(float(subbeat[f_idx]), 0.0), 1.0) - float(p_ev_all[f_idx])
        )

    f0 = beat_frames[0]
    m0 = beat_grps[0]
    tok0 = min(n_tok - 1, f0 // tok_stride)
    ev0 = float(lo_db[f0] if 0 in db_set else lo_beat[f0])
    grp0 = float(config.grouping_weight) * float(grp_lp[tok0, m0])
    seed_off = -0.02 * (float(f0) / FRAME_RATE_HZ)
    sb0 = -_sb_end_pen(f0)
    seed_sc = ev0 + grp0 + seed_off + sb0

    dur_norm = bool(getattr(config, "duration_normalize", False))
    anchor_max_drift = min(int(config.anchor_max_drift_bins), max_delta)
    anchor_barline_drift = max(anchor_max_drift, min(int(config.anchor_barline_drift_bins), max_delta))
    smooth_lut = [float(config.huber_weight) * _huber(float(dk), float(config.huber_delta_bins)) for dk in range(NUM_IBI_BINS)]
    bin_centers = [float(x) for x in IBI_BIN_CENTERS_SEC]

    cs_ev_excess = np.zeros((n_frames + 1,), dtype=np.float64)
    cs_ev_excess[1:] = np.cumsum(np.maximum(p_ev_all - TAIL_STOP_SILENT_MASS, 0.0))

    d0 = max(1, beat_frames[1] - beat_frames[0]) if n_beats >= 2 else 25
    k_init = _frames_to_coarse_bin(min(d0, MAX_IBI_FRAMES))

    n_states = NUM_IBI_BINS * 2
    neg_inf = float("-inf")
    dp_st = [neg_inf] * n_states
    dp_st[k_init * 2] = seed_sc
    if config.anchor_tempo:
        for k_s in range(max(0, k_init - max_delta), min(NUM_IBI_BINS - 1, k_init + max_delta) + 1):
            dp_st[k_s * 2] = seed_sc

    prev_db_idx = 0 if 0 in db_set else -1
    bp_prev_slot: List[List[int]] = []
    bp_edge_kind: List[List[int]] = []
    bp_edge_dk: List[List[int]] = []
    edge_recs: List[Dict[str, float]] = []

    for b in range(1, n_beats):
        f_s = beat_frames[b - 1]
        f_t = beat_frames[b]
        d = f_t - f_s
        m_prev = beat_grps[b - 1]
        m_cur = beat_grps[b]
        is_db = b in db_set
        tok_t = min(n_tok - 1, f_t // tok_stride)
        chg_idx = f_t if chg_is_frame_rate else tok_t
        ev_term = float(lo_db[f_t] if is_db else lo_beat[f_t])
        d_clamp = min(max(1, d), MAX_IBI_FRAMES)
        kp = _frames_to_coarse_bin(d_clamp)

        bar_len = (b - prev_db_idx) if prev_db_idx >= 0 else -1
        is_resync = is_db and prev_db_idx >= 0 and (bar_len != int(PULSE_GROUPING_BEATS_PER_BAR[m_prev]))
        chg_p_raw = float(chg_raw[chg_idx])
        chg_p = min(max(chg_p_raw, 1e-5), 1.0 - 1e-5)
        metre_pen = 0.0
        resync_pen = 0.0
        if is_db:
            if m_cur != m_prev:
                metre_pen = float(config.metre_change_cost) * (1.0 - 0.20 * chg_p)
            if is_resync:
                resync_pen = float(config.phase_resync_cost) if float(config.phase_resync_cost) < 1e8 else 9.0
            prev_db_idx = b
        bar_pen = metre_pen + resync_pen

        if use_missed_beat and d > 0:
            margin = min(3, d // 3)
            lo_m = min(f_s + margin, n_frames)
            hi_m = min(max(0, f_t - margin), n_frames - 1)
            miss_pen = float(config.missed_beat_weight) * float(cs_miss[hi_m + 1] - cs_miss[lo_m]) if hi_m >= lo_m else 0.0
        else:
            miss_pen = 0.0

        dur_scale = (float(d_clamp) * FRAME_HOP_SEC) if dur_norm else 1.0
        ibi_term = float(config.ibi_weight) * (
            math.log(min(max(float(ibi_raw[f_t, kp]), 1e-6), 1.0)) - float(prior_log[kp])
        ) * dur_scale
        grp_term = float(config.grouping_weight) * float(grp_lp[tok_t, m_cur]) * (float(d_clamp) * FRAME_HOP_SEC)

        if phase_sc is not None:
            f14 = min(f_s + d_clamp // 4, n_frames - 1)
            f12 = min(f_s + d_clamp // 2, n_frames - 1)
            f34 = min(f_s + (3 * d_clamp) // 4, n_frames - 1)
            cos_mid = float(phase_sc[f12, 1])
            interior = (float(phase_sc[f14, 0]) - cos_mid - float(phase_sc[f34, 0])) / 3.0
            cos_u = float(phase_sc[f_s, 1])
            cos_v = float(phase_sc[f_t, 1])
            ep_mid = 0.5 * (cos_u + cos_v) - cos_mid
            sub_pen = min(cos_u, cos_v, 0.0)
            ph_term = float(config.phase_weight) * (interior + 0.5 * ep_mid + 0.5 * sub_pen) * dur_scale
        else:
            ph_term = 0.0

        if subbeat is not None:
            if PULSE_GROUPING_IS_COMPOUND[m_prev]:
                f13 = min(f_s + d_clamp // 3, n_frames - 1)
                f23 = min(f_s + (2 * d_clamp) // 3, n_frames - 1)
                sb_mid = 0.5 * (min(max(float(subbeat[f13]), 0.0), 1.0) + min(max(float(subbeat[f23]), 0.0), 1.0))
            else:
                f12 = min(f_s + d_clamp // 2, n_frames - 1)
                sb_mid = min(max(float(subbeat[f12]), 0.0), 1.0)
            sb_term = float(config.subbeat_weight) * sb_mid * dur_scale - _sb_end_pen(f_t)
        else:
            sb_term = 0.0

        edge_emit_base = ev_term + ibi_term + grp_term + ph_term + sb_term - miss_pen - bar_pen
        ferm_emit = ev_term - float(config.fermata_cost) - miss_pen - bar_pen
        rub_scale_t = float(config.rubato_extra_cost) * (1.0 - float(p_ev_all[f_t])) if float(config.rubato_extra_cost) > 0.0 else 0.0
        in_norm = MIN_IBI_FRAMES <= d <= MAX_IBI_FRAMES
        in_ferm = (not is_resync) and (MIN_IBI_FRAMES <= d <= MAX_FERMATA_FRAMES)
        edge_recs.append({
            "ev": ev_term, "ibi": ibi_term, "sb": sb_term, "ph": ph_term,
            "miss": -miss_pen, "grp": grp_term, "metre": -metre_pen, "resync": -resync_pen,
            "rub_scale": rub_scale_t, "ferm_cost": -float(config.fermata_cost),
        })

        next_dp = [neg_inf] * n_states
        prev_row = [-1] * n_states
        kind_row = [-1] * n_states
        dk_row = [0] * n_states
        next_any = False

        for k_prev in range(NUM_IBI_BINS):
            for ff_prev in (0, 1):
                slot_prev = k_prev * 2 + ff_prev
                cur_sc = dp_st[slot_prev]
                if cur_sc == neg_inf:
                    continue
                dk = abs(kp - k_prev)
                if in_norm and dk <= max_delta:
                    rub_pen = rub_scale_t * float(dk - 3) if dk > 3 else 0.0
                    n_sc = cur_sc + edge_emit_base - smooth_lut[dk] - rub_pen
                    if config.anchor_tempo:
                        is_cad = (
                            is_db or (ff_prev != 0) or (chg_p_raw >= 0.20)
                            or (float(d) >= 1.25 * bin_centers[k_prev] * FRAME_RATE_HZ)
                        )
                        m_step = anchor_barline_drift if is_cad else anchor_max_drift
                        k_dr = min(kp, k_prev + m_step) if kp > k_prev else max(kp, max(0, k_prev - m_step))
                        targets = (k_dr,) if k_dr == k_prev else (k_dr, k_prev)
                        for k_nxt in targets:
                            slot = k_nxt * 2
                            if n_sc > next_dp[slot]:
                                next_dp[slot] = n_sc
                                prev_row[slot] = slot_prev
                                kind_row[slot] = 0
                                dk_row[slot] = dk
                                next_any = True
                    else:
                        slot = kp * 2
                        if n_sc > next_dp[slot]:
                            next_dp[slot] = n_sc
                            prev_row[slot] = slot_prev
                            kind_row[slot] = 0
                            dk_row[slot] = dk
                            next_any = True
                if ff_prev == 0 and in_ferm:
                    nom_d = bin_centers[k_prev] * FRAME_RATE_HZ
                    df = float(d)
                    if 1.25 * nom_d <= df <= 2.55 * nom_d:
                        f_sc = cur_sc + ferm_emit
                        slot = k_prev * 2 + 1
                        if f_sc > next_dp[slot]:
                            next_dp[slot] = f_sc
                            prev_row[slot] = slot_prev
                            kind_row[slot] = 1
                            dk_row[slot] = dk
                            next_any = True

        if not next_any:
            best_sc_fb = -1e18
            best_prev_fb = -1
            best_dk_fb = 0
            for k_prev in range(NUM_IBI_BINS):
                for ff_prev in (0, 1):
                    slot_prev = k_prev * 2 + ff_prev
                    cur_sc = dp_st[slot_prev]
                    if cur_sc == neg_inf:
                        continue
                    dk = abs(kp - k_prev)
                    rub_pen = rub_scale_t * float(dk - 3) if dk > 3 else 0.0
                    cand_fb = cur_sc + edge_emit_base - smooth_lut[dk] - rub_pen
                    if cand_fb > best_sc_fb:
                        best_sc_fb = cand_fb
                        best_prev_fb = slot_prev
                        best_dk_fb = dk
            slot = kp * 2
            next_dp[slot] = best_sc_fb
            prev_row[slot] = best_prev_fb
            kind_row[slot] = 2
            dk_row[slot] = best_dk_fb

        dp_st = next_dp
        bp_prev_slot.append(prev_row)
        bp_edge_kind.append(kind_row)
        bp_edge_dk.append(dk_row)

    best_final_slot = -1
    total = neg_inf
    for sl, v in enumerate(dp_st):
        if v > total:
            total = v
            best_final_slot = sl

    terms = {k: 0.0 for k in DP_TERM_NAMES}
    terms["event_logodds"] = ev0
    terms["grouping"] = grp0
    terms["seed_offset"] = seed_off
    terms["subbeat"] = sb0

    if best_final_slot >= 0 and total > neg_inf:
        sl = best_final_slot
        for b_idx in range(n_beats - 2, -1, -1):
            kind = bp_edge_kind[b_idx][sl]
            dk = bp_edge_dk[b_idx][sl]
            rec = edge_recs[b_idx]
            terms["event_logodds"] += rec["ev"]
            terms["missed_beat"] += rec["miss"]
            terms["metre_change"] += rec["metre"]
            terms["phase_resync"] += rec["resync"]
            if kind == 1:
                terms["fermata"] += rec["ferm_cost"]
            else:
                terms["ibi"] += rec["ibi"]
                terms["subbeat"] += rec["sb"]
                terms["phase"] += rec["ph"]
                terms["grouping"] += rec["grp"]
                terms["huber"] -= smooth_lut[dk]
                if dk > 3:
                    terms["rubato_extra"] -= rec["rub_scale"] * float(dk - 3)
            sl = bp_prev_slot[b_idx][sl]

    if total == neg_inf:
        total = seed_sc

    # Tail stop term matching Rust `rescore.rs`
    f_end_last = beat_frames[n_beats - 1]
    f_after = min(n_frames, f_end_last + 4)
    rem_excess = float(cs_ev_excess[n_frames] - cs_ev_excess[f_after])
    rem_sec = float(n_frames - f_end_last) / FRAME_RATE_HZ
    if rem_excess <= TAIL_STOP_SILENT_MASS:
        tail_val = TAIL_STOP_BONUS_PER_SEC * rem_sec
    else:
        tail_val = -TAIL_STOP_MISS_WEIGHT * (rem_excess - TAIL_STOP_SILENT_MASS)
    total += tail_val
    terms["tail_stop"] = tail_val

    # Bar-level written-TS emission score matching Rust `rescore.rs`
    wts_raw = emissions.get("written_ts_logits")
    if wts_raw is not None and len(grid.downbeat_indices) > 0:
        wts_arr = np.asarray(wts_raw, dtype=np.float64)
        if wts_arr.ndim == 2 and wts_arr.shape[0] > 0 and wts_arr.shape[1] > 0:
            wts_lp, _ = _log_softmax_rows(wts_arr)
            n_wts_tok, n_wts_cls = int(wts_arr.shape[0]), int(wts_arr.shape[1])
            wts_stride = _compute_tok_stride(n_frames, n_wts_tok)
            num_bars = len(grid.downbeat_indices)
            prev_bar_g: Optional[int] = None
            prev_bar_w: Optional[int] = None
            for bi in range(num_bars):
                db_b = int(grid.downbeat_indices[bi])
                if db_b >= n_beats:
                    continue
                tb_s = float(grid.beats_sec[db_b])
                if bi + 1 < num_bars and int(grid.downbeat_indices[bi + 1]) < n_beats:
                    tb_e = float(grid.beats_sec[int(grid.downbeat_indices[bi + 1])])
                else:
                    tb_e = float(grid.beats_sec[n_beats - 1]) + 0.5
                t_lo = max(0, min(n_wts_tok - 1, int(round(tb_s * FRAME_RATE_HZ / float(wts_stride)))))
                t_hi = max(t_lo + 1, min(n_wts_tok, int(round(tb_e * FRAME_RATE_HZ / float(wts_stride)))))
                seg = grid.segment_at_beat(db_b)
                g_id = int(seg.pulse_grouping_id)
                w_id = int(seg.written_ts_id)
                if 0 <= w_id < n_wts_cls:
                    w_sc = float(np.mean(wts_lp[t_lo:t_hi, w_id]))
                    total += w_sc
                    terms["written_ts"] += w_sc
                if prev_bar_g is not None and prev_bar_w is not None:
                    if prev_bar_g == g_id and prev_bar_w != w_id:
                        w_chg = float(config.written_ts_change_cost)
                        total -= w_chg
                        terms["written_ts_change"] -= w_chg
                prev_bar_g = g_id
                prev_bar_w = w_id

    terms["total"] = float(total if math.isfinite(total) else 0.0)
    rust_total = float(terms["total"])
    parity_err = 0.0
    if assert_rust_parity:
        rust_tot_val, _ = score_beatgrid_under_emissions(grid, emissions, config, ibi_prior=ibi_prior)
        rust_total = float(rust_tot_val)
        parity_err = abs(rust_total - terms["total"])
        if parity_err > float(parity_tol):
            raise AssertionError(
                f"DP score decomposition parity error {parity_err:.3e} > tol {parity_tol:.3e} "
                f"(py={terms['total']:.6f}, rust={rust_total:.6f})"
            )
    return {"terms": terms, "rust_total": rust_total, "parity_abs_err": parity_err}


# ---------------------------------------------------------------------------
# Block 1: Exact Duration-Normalized DP Terms + IBI-55 + Provenance
# ---------------------------------------------------------------------------
def _compute_ibi_band_features(
    emissions: Mapping[str, Any],
    cand_ibi_sec: float,
) -> Tuple[float, float]:
    if "ibi_probs_55" in emissions and emissions["ibi_probs_55"] is not None:
        arr = np.asarray(emissions["ibi_probs_55"], dtype=np.float64)
        centers = IBI_BIN_CENTERS_55_SEC
        n_bins = NUM_IBI_BINS_55
    elif "ibi_probs" in emissions and emissions["ibi_probs"] is not None:
        arr = np.asarray(emissions["ibi_probs"], dtype=np.float64)
        centers = np.asarray(IBI_BIN_CENTERS_SEC, dtype=np.float64)
        n_bins = NUM_IBI_BINS
    else:
        return 0.0, 0.0

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < n_bins:
        return 0.0, 0.0

    a = np.where(np.isfinite(arr[:, :n_bins]), np.clip(arr[:, :n_bins], 0.0, 1.0), 0.0)
    row_sum = np.sum(a, axis=1, keepdims=True)
    a = np.where(row_sum > 1e-12, a / np.maximum(1e-12, row_sum), 1.0 / float(n_bins))
    mean_hist = np.mean(a, axis=0)

    val = max(float(centers[0]), min(float(centers[-1]), float(cand_ibi_sec)))
    k_c = int(round(24.0 + IBI_BINS_PER_OCTAVE * math.log2(val / IBI_BASE_SEC)))
    k_c = max(0, min(n_bins - 1, k_c))
    band_mass = float(np.sum(mean_hist[max(0, k_c - 1) : min(n_bins, k_c + 2)]))

    peak_ibi = float(centers[int(np.argmax(mean_hist))])
    dist_log2 = abs(math.log2(max(1e-4, float(cand_ibi_sec)) / max(1e-4, peak_ibi)))
    return _safe_float(band_mass, 0.0, 1.0), _safe_float(dist_log2, 0.0, 5.0)


def extract_dp_features(
    grid: BeatGridV2,
    emissions: Mapping[str, Any],
    *,
    prim_ibi_sec: float,
    prim_n_beats: int,
    is_primary: bool = False,
    is_dn_true: bool = False,
    cfg_dn: ReconcilerConfig = DEFAULT_DN_CFG,
    assert_rust_parity: bool = False,
) -> Dict[str, float]:
    """Extract the 16 exact duration-normalized DP, IBI-55, M1 phase, and metadata features."""
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    n_b = int(beats.size)
    cand_ibi = _median_positive_ibi(beats, default=max(0.1, float(prim_ibi_sec)))
    dur_span = max(1.0, float(beats[-1] - beats[0])) if n_b >= 2 else 1.0

    decomp = decompose_beatgrid_score(grid, emissions, cfg_dn, assert_rust_parity=assert_rust_parity)
    terms = decomp["terms"]
    ibi_mass, ibi_dist = _compute_ibi_band_features(emissions, cand_ibi)

    m1_phase_cos = 0.0
    ph_raw = emissions.get("phase_sc")
    if ph_raw is not None and n_b > 0:
        ph_arr = np.asarray(ph_raw, dtype=np.float64)
        if ph_arr.ndim == 2 and ph_arr.shape[0] > 0 and ph_arr.shape[1] >= 2:
            bf = np.clip(np.rint(beats * FRAME_RATE_HZ).astype(np.int64), 0, ph_arr.shape[0] - 1)
            m1_phase_cos = float(np.mean(ph_arr[bf, 1]))

    p_ibi = max(0.05, float(prim_ibi_sec))
    p_nb = max(1, int(prim_n_beats))
    return {
        "ibi_dn": _safe_float(terms["ibi"] / dur_span, -50.0, 50.0),
        "event_lo_dn": _safe_float(terms["event_logodds"] / dur_span, -50.0, 50.0),
        "subbeat_dn": _safe_float(terms["subbeat"] / dur_span, -20.0, 20.0),
        "phase_dn": _safe_float(terms["phase"] / dur_span, -30.0, 30.0),
        "missed_dn": _safe_float(terms["missed_beat"] / dur_span, -50.0, 5.0),
        "grouping_dn": _safe_float(terms["grouping"] / dur_span, -30.0, 5.0),
        "huber_pb": _safe_float(terms["huber"] / float(max(1, n_b)), -50.0, 5.0),
        "total_dn": _safe_float(terms["total"] / dur_span, -100.0, 100.0),
        "ibi55_band_mass": ibi_mass,
        "ibi55_dist_to_peak_log2": ibi_dist,
        "m1_phase_cos_mean": _safe_float(m1_phase_cos, -1.0, 1.0),
        "is_primary": 1.0 if is_primary else 0.0,
        "is_dn_true": 1.0 if is_dn_true else 0.0,
        "log2_ibi_ratio_vs_prim": _safe_float(math.log2(max(0.05, cand_ibi) / p_ibi), -3.0, 3.0),
        "log2_cand_ibi": _safe_float(math.log2(max(0.05, cand_ibi)), -4.0, 3.5),
        "n_beats_ratio": _safe_float(float(n_b) / float(p_nb), 0.1, 5.0),
    }


# ---------------------------------------------------------------------------
# Block 2: Whole-Piece Symbolic Piano Hierarchy Features
# ---------------------------------------------------------------------------
def prepare_symbolic_cache(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval] = (),
    *,
    cluster_gap_sec: float = CLUSTER_GAP_SEC,
) -> Dict[str, Any]:
    """Precompute sorted note & 30 ms onset-cluster arrays once per piece."""
    if not notes:
        empty_f = np.zeros((0,), dtype=np.float64)
        empty_i = np.zeros((0,), dtype=np.int32)
        return {
            "ons": empty_f, "offs": empty_f, "durs": empty_f, "pits": empty_i, "vels": empty_f,
            "cl_ons": empty_f, "cl_vel_max": empty_f, "med_ioi": 0.5, "med_dur": 0.25,
            "bass_ons": empty_f, "bass_low_pc": empty_i, "pedal_events": empty_f,
        }

    n_sorted = sorted(notes, key=lambda n: (float(n.onset_sec), int(n.pitch)))
    ons = np.asarray([float(n.onset_sec) for n in n_sorted], dtype=np.float64)
    offs = np.asarray([max(float(n.onset_sec) + 0.01, float(n.offset_sec)) for n in n_sorted], dtype=np.float64)
    durs = np.clip(offs - ons, 0.01, 16.0)
    pits = np.asarray([int(n.pitch) for n in n_sorted], dtype=np.int32)
    vels = np.clip(np.asarray([float(n.velocity) for n in n_sorted], dtype=np.float64) / 127.0, 0.0, 1.0)

    gap = float(cluster_gap_sec)
    cl_ons_list: List[float] = []
    cl_vel_list: List[float] = []
    cur_t = float(ons[0])
    cur_last = float(ons[0])
    cur_v = float(vels[0])
    for i in range(1, int(ons.size)):
        ti = float(ons[i])
        if ti - cur_last <= gap:
            cur_last = ti
            if float(vels[i]) > cur_v:
                cur_v = float(vels[i])
        else:
            cl_ons_list.append(cur_t)
            cl_vel_list.append(cur_v)
            cur_t = ti
            cur_last = ti
            cur_v = float(vels[i])
    cl_ons_list.append(cur_t)
    cl_vel_list.append(cur_v)
    cl_ons = np.asarray(cl_ons_list, dtype=np.float64)
    cl_vel_max = np.asarray(cl_vel_list, dtype=np.float64)

    iois = np.diff(cl_ons) if cl_ons.size >= 2 else np.zeros((0,), dtype=np.float64)
    iois_pos = iois[(iois >= gap) & (iois <= 5.0)]
    med_ioi = float(np.median(iois_pos)) if iois_pos.size > 0 else 0.5
    med_dur = float(np.median(durs)) if durs.size > 0 else 0.25

    b_mask = pits < BASS_PITCH_MAX_EXCL
    if np.any(b_mask):
        b_ons = ons[b_mask]
        b_pits = pits[b_mask]
        bo_l: List[float] = []
        bp_l: List[int] = []
        bt = float(b_ons[0])
        bl = float(b_ons[0])
        bmin = int(b_pits[0])
        for i in range(1, int(b_ons.size)):
            ti = float(b_ons[i])
            if ti - bl <= gap:
                bl = ti
                if int(b_pits[i]) < bmin:
                    bmin = int(b_pits[i])
            else:
                bo_l.append(bt)
                bp_l.append(bmin % 12)
                bt = ti
                bl = ti
                bmin = int(b_pits[i])
        bo_l.append(bt)
        bp_l.append(bmin % 12)
        bass_ons = np.asarray(bo_l, dtype=np.float64)
        bass_low_pc = np.asarray(bp_l, dtype=np.int32)
    else:
        bass_ons = np.zeros((0,), dtype=np.float64)
        bass_low_pc = np.zeros((0,), dtype=np.int32)

    pedal_events = (
        np.asarray(sorted(float(p.onset_sec) for p in pedals if float(p.offset_sec) > float(p.onset_sec)), dtype=np.float64)
        if pedals
        else np.zeros((0,), dtype=np.float64)
    )
    return {
        "ons": ons, "offs": offs, "durs": durs, "pits": pits, "vels": vels,
        "cl_ons": cl_ons, "cl_vel_max": cl_vel_max, "med_ioi": med_ioi, "med_dur": med_dur,
        "bass_ons": bass_ons, "bass_low_pc": bass_low_pc, "pedal_events": pedal_events,
    }


def _compute_beat_chroma_ssm(
    beats: np.ndarray,
    ons: np.ndarray,
    offs: np.ndarray,
    pits: np.ndarray,
    lags: Sequence[int] = CHROMA_SSM_LAGS,
) -> Dict[int, float]:
    n_iv = int(beats.size) - 1
    out = {int(lg): 0.0 for lg in lags}
    if n_iv < 2 or ons.size == 0:
        return out

    chroma = np.zeros((n_iv, 12), dtype=np.float64)
    pcs = pits % 12
    i_starts = np.searchsorted(beats, ons, side="right") - 1
    i_ends = np.searchsorted(beats, offs, side="left")
    for k in range(int(ons.size)):
        s_i = max(0, int(i_starts[k]))
        e_i = min(n_iv, int(i_ends[k]) + 1)
        t0 = float(ons[k])
        t1 = float(offs[k])
        pc = int(pcs[k])
        for bi in range(s_i, e_i):
            ov = min(t1, float(beats[bi + 1])) - max(t0, float(beats[bi]))
            if ov > 0.0:
                chroma[bi, pc] += ov

    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    chroma_n = np.where(norms > 1e-8, chroma / np.maximum(1e-8, norms), 0.0)
    for lg in lags:
        lg_i = int(lg)
        if lg_i >= n_iv:
            continue
        pair_ok = valid[:-lg_i] & valid[lg_i:]
        if np.any(pair_ok):
            dots = np.sum(chroma_n[:-lg_i] * chroma_n[lg_i:], axis=1)
            out[lg_i] = _safe_float(float(np.mean(dots[pair_ok])), 0.0, 1.0)
    return out


def extract_symbolic_features(
    beats_sec: Sequence[float],
    sym_cache: Mapping[str, Any],
) -> Dict[str, float]:
    """Extract the 18 whole-piece symbolic piano hierarchy features for one candidate beat grid."""
    beats = np.asarray(beats_sec, dtype=np.float64)
    n_b = int(beats.size)
    if n_b < 2 or int(sym_cache["ons"].size) == 0:
        return {nm: 0.0 for nm in SYM_FEATURE_NAMES}

    cand_ibi = _median_positive_ibi(beats, default=0.5)
    t_lo = float(beats[0]) - 0.5 * cand_ibi
    t_hi = float(beats[-1]) + 0.5 * cand_ibi

    ons = sym_cache["ons"]
    offs = sym_cache["offs"]
    pits = sym_cache["pits"]
    cl_ons = sym_cache["cl_ons"]
    cl_vel_max = sym_cache["cl_vel_max"]
    bass_ons = sym_cache["bass_ons"]
    bass_low_pc = sym_cache["bass_low_pc"]
    ped_ev = sym_cache["pedal_events"]

    clusters_per_beat = float(
        int(np.searchsorted(cl_ons, t_hi, side="right")) - int(np.searchsorted(cl_ons, t_lo, side="left"))
    ) / float(n_b)
    notes_per_beat = float(
        int(np.searchsorted(ons, t_hi, side="right")) - int(np.searchsorted(ons, t_lo, side="left"))
    ) / float(n_b)
    log2_med_ioi_over_ibi = math.log2(max(1.0 / 16.0, min(16.0, float(sym_cache["med_ioi"]) / max(1e-4, cand_ibi))))
    log2_med_dur_over_ibi = math.log2(max(1.0 / 16.0, min(16.0, float(sym_cache["med_dur"]) / max(1e-4, cand_ibi))))

    in_c = (cl_ons >= beats[0]) & (cl_ons < beats[-1])
    if np.any(in_c):
        tc = cl_ons[in_c]
        vc = cl_vel_max[in_c]
        idx = np.clip(np.searchsorted(beats, tc, side="right") - 1, 0, n_b - 2)
        t0 = beats[idx]
        span = np.maximum(1e-4, beats[idx + 1] - t0)
        ph = (tc - t0) / span
        dist_beat = np.minimum(ph, 1.0 - ph)
        ph_onbeat = float(np.mean(dist_beat < 0.10))
        ph_half = float(np.mean(np.abs(ph - 0.50) < 0.10))
        ph_ternary = float(np.mean((np.abs(ph - (1.0 / 3.0)) < 0.06) | (np.abs(ph - (2.0 / 3.0)) < 0.06)))
        ph_quarter = float(np.mean((np.abs(ph - 0.25) < 0.06) | (np.abs(ph - 0.75) < 0.06)))
        on_vel_m = dist_beat < 0.12
        off_vel_m = (ph >= 0.20) & (ph <= 0.80)
        v_on = float(np.mean(vc[on_vel_m])) if np.any(on_vel_m) else 0.0
        v_off = float(np.mean(vc[off_vel_m])) if np.any(off_vel_m) else v_on
        vel_contrast = v_on - v_off
    else:
        ph_onbeat = ph_half = ph_ternary = ph_quarter = vel_contrast = 0.0

    tol = float(np.clip(0.15 * cand_ibi, 0.025, 0.065))
    if bass_ons.size > 0:
        b_lo = np.searchsorted(bass_ons, beats - tol, side="left")
        b_hi = np.searchsorted(bass_ons, beats + tol, side="right")
        hits = 0
        new_pc = 0
        prev_pc: Optional[int] = None
        for bi in range(n_b):
            l0, h0 = int(b_lo[bi]), int(b_hi[bi])
            if h0 > l0:
                hits += 1
                pc = int(bass_low_pc[l0])
                if prev_pc is None or pc != prev_pc:
                    new_pc += 1
                prev_pc = pc
        bass_hit = float(hits) / float(n_b)
        bass_new_pc = float(new_pc) / float(n_b)
        mids = 0.5 * (beats[:-1] + beats[1:])
        m_lo = np.searchsorted(bass_ons, mids - tol, side="left")
        m_hi = np.searchsorted(bass_ons, mids + tol, side="right")
        bass_contrast = bass_hit - (float(np.mean(m_hi > m_lo)) if mids.size > 0 else 0.0)
    else:
        bass_hit = bass_contrast = bass_new_pc = 0.0

    ssm = _compute_beat_chroma_ssm(beats, ons, offs, pits, CHROMA_SSM_LAGS)

    in_p = (ped_ev >= beats[0]) & (ped_ev < beats[-1])
    if np.any(in_p):
        tp = ped_ev[in_p]
        p_idx = np.clip(np.searchsorted(beats, tp, side="right") - 1, 0, n_b - 2)
        p_ph = (tp - beats[p_idx]) / np.maximum(1e-4, beats[p_idx + 1] - beats[p_idx])
        ped_contrast = float(np.mean(np.minimum(p_ph, 1.0 - p_ph) < 0.15)) - float(
            np.mean(np.abs(p_ph - 0.50) < 0.15)
        )
    else:
        ped_contrast = 0.0

    return {
        "sym_clusters_per_beat": _safe_float(clusters_per_beat, 0.0, 24.0),
        "sym_notes_per_beat": _safe_float(notes_per_beat, 0.0, 64.0),
        "sym_log2_med_ioi_over_ibi": _safe_float(log2_med_ioi_over_ibi, -4.0, 4.0),
        "sym_log2_med_dur_over_ibi": _safe_float(log2_med_dur_over_ibi, -4.0, 4.0),
        "sym_ph_onbeat": _safe_float(ph_onbeat, 0.0, 1.0),
        "sym_ph_half": _safe_float(ph_half, 0.0, 1.0),
        "sym_ph_ternary": _safe_float(ph_ternary, 0.0, 1.0),
        "sym_ph_quarter": _safe_float(ph_quarter, 0.0, 1.0),
        "sym_bass55_onbeat_hit": _safe_float(bass_hit, 0.0, 1.0),
        "sym_bass55_contrast": _safe_float(bass_contrast, -1.0, 1.0),
        "sym_bass55_new_pc_rate": _safe_float(bass_new_pc, 0.0, 1.0),
        "sym_vel_contrast": _safe_float(vel_contrast, -1.0, 1.0),
        "sym_chroma_ssm_lag1": ssm[1],
        "sym_chroma_ssm_lag2": ssm[2],
        "sym_chroma_ssm_lag3": ssm[3],
        "sym_chroma_ssm_lag4": ssm[4],
        "sym_chroma_ssm_lag6": ssm[6],
        "sym_pedal_change_contrast": _safe_float(ped_contrast, -1.0, 1.0),
    }


# ---------------------------------------------------------------------------
# Block 3: BeatMetre v1.2 Candidate Features (optional)
# ---------------------------------------------------------------------------
def _normalize_prob_rows(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return a
    a = np.where(np.isfinite(a), np.maximum(0.0, a), 0.0)
    if a.ndim == 1:
        s = float(np.sum(a))
        return (a / s) if s > 1e-12 else np.full_like(a, 1.0 / float(max(1, a.size)))
    s = np.sum(a, axis=-1, keepdims=True)
    n_c = max(1, int(a.shape[-1]))
    return np.where(s > 1e-12, a / np.maximum(1e-12, s), 1.0 / float(n_c))


def _resolve_bm_probs(bm_preds: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Normalize BeatMetre logits or probs into canonical probability arrays once."""
    resolved: Dict[str, np.ndarray] = {}
    for head in ("octave", "grouping", "written_ts", "phase"):
        p_raw = bm_preds.get(f"{head}_probs")
        l_raw = bm_preds.get(f"{head}_logits")
        if p_raw is not None and np.asarray(p_raw).size > 0:
            resolved[f"{head}_probs"] = _normalize_prob_rows(np.asarray(p_raw, dtype=np.float64))
        elif l_raw is not None and np.asarray(l_raw).size > 0:
            resolved[f"{head}_probs"] = _softmax_np(np.asarray(l_raw, dtype=np.float64))
    db_p_raw = bm_preds.get("downbeat_probs")
    db_l_raw = bm_preds.get("downbeat_logits")
    if db_p_raw is not None and np.asarray(db_p_raw).size > 0:
        arr = np.asarray(db_p_raw, dtype=np.float64).reshape(-1)
        resolved["downbeat_probs"] = np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, 1.0)
    elif db_l_raw is not None and np.asarray(db_l_raw).size > 0:
        resolved["downbeat_probs"] = _sigmoid_np(np.asarray(db_l_raw, dtype=np.float64).reshape(-1))
    return resolved


def extract_bm_features(
    grid: BeatGridV2,
    bm_preds: Optional[Mapping[str, np.ndarray]],
    *,
    written_ts_weight: float = 0.35,
) -> Dict[str, float]:
    """Extract the 8 BeatMetre v1.2 summary features (zeros when `bm_preds` is absent)."""
    if not bm_preds or len(grid.beats_sec) == 0:
        return {nm: 0.0 for nm in BM_FEATURE_NAMES}

    bm_probs = _resolve_bm_probs(bm_preds)

    oct_p = bm_probs.get("octave_probs")
    if oct_p is not None and oct_p.size > 0:
        oct_2d = oct_p.reshape(1, -1) if oct_p.ndim == 1 else oct_p
        p_half = float(np.mean(oct_2d[:, 0])) if oct_2d.shape[1] >= 1 else 0.0
        p_one = float(np.mean(oct_2d[:, 1])) if oct_2d.shape[1] >= 2 else 1.0
        p_dbl = float(np.mean(oct_2d[:, 2])) if oct_2d.shape[1] >= 3 else 0.0
    else:
        p_half, p_one, p_dbl = 0.0, 1.0, 0.0

    grp_arr = bm_probs.get("grouping_probs")
    if grp_arr is not None and grp_arr.size > 0:
        grp_2d = grp_arr.reshape(1, -1) if grp_arr.ndim == 1 else grp_arr
        grp_p = np.mean(grp_2d, axis=0)
        grp_max = float(np.max(grp_p))
        grp_ent = float(-np.sum(grp_p * np.log(np.clip(grp_p, 1e-12, 1.0))))
    else:
        grp_max, grp_ent = 0.0, 0.0

    wts_arr = bm_probs.get("written_ts_probs")
    if wts_arr is not None and wts_arr.size > 0:
        wts_2d = wts_arr.reshape(1, -1) if wts_arr.ndim == 1 else wts_arr
        wts_max = float(np.max(np.mean(wts_2d, axis=0)))
    else:
        wts_max = 0.0

    db_p = bm_probs.get("downbeat_probs")
    if db_p is not None and db_p.size >= 4:
        q25, q75 = np.percentile(db_p, [25.0, 75.0])
        db_sharp = float(np.mean(db_p[db_p >= q75])) - float(np.mean(db_p[db_p <= q25]))
    elif db_p is not None and db_p.size > 0:
        db_sharp = float(np.max(db_p) - np.min(db_p))
    else:
        db_sharp = 0.0

    try:
        bm_sc = float(
            compute_beat_metre_candidate_score(grid, bm_probs, written_ts_weight=float(written_ts_weight))
        )
    except Exception:
        bm_sc = 0.0

    ph_max_mean = 0.0
    ph_ent_mean = 0.0
    ph_p0_qsharp = 0.0
    ph_adv_coh = 0.0
    ph_top_phase_frac = 0.0
    ph_high_mass = 0.0
    ph_arr = bm_probs.get("phase_probs")
    if ph_arr is not None and ph_arr.size > 0:
        ph_2d = ph_arr.reshape(1, -1) if ph_arr.ndim == 1 else ph_arr
        if ph_2d.shape[1] >= 8 and ph_2d.shape[0] >= 1:
            ph8 = ph_2d[:, :8]
            ph_max_mean = float(np.mean(np.max(ph8, axis=1)))
            ph_ent_mean = float(np.mean(-np.sum(ph8 * np.log(np.clip(ph8, 1e-12, 1.0)), axis=1)))
            p0 = ph8[:, 0]
            if p0.size >= 4:
                q25, q75 = np.percentile(p0, [25.0, 75.0])
                ph_p0_qsharp = float(np.mean(p0[p0 >= q75])) - float(np.mean(p0[p0 <= q25]))
            else:
                ph_p0_qsharp = float(np.max(p0) - np.min(p0))
            if ph8.shape[0] >= 2:
                # sum_{k=0..6} P_t(k) * (P_{t+1}(k+1) + P_{t+1}(0)) + P_t(7) * P_{t+1}(0)
                p_cur = ph8[:-1]
                p_nxt = ph8[1:]
                adv_step = np.sum(p_cur[:, :7] * (p_nxt[:, 1:8] + p_nxt[:, 0:1]), axis=1) + p_cur[:, 7] * p_nxt[:, 0]
                ph_adv_coh = float(np.mean(adv_step))
            mean_ph = np.mean(ph8, axis=0)
            ph_top_phase_frac = float(np.max(mean_ph))
            ph_high_mass = float(np.mean(np.sum(ph8[:, 4:8], axis=1)))

    return {
        "bm_p_oct_half": _safe_float(p_half, 0.0, 1.0),
        "bm_p_oct_one": _safe_float(p_one, 0.0, 1.0),
        "bm_p_oct_double": _safe_float(p_dbl, 0.0, 1.0),
        "bm_cand_score": _safe_float(bm_sc, -20.0, 20.0),
        "bm_grp_max": _safe_float(grp_max, 0.0, 1.0),
        "bm_grp_entropy": _safe_float(grp_ent, 0.0, 4.0),
        "bm_wts_max": _safe_float(wts_max, 0.0, 1.0),
        "bm_db_sharpness": _safe_float(db_sharp, 0.0, 1.0),
        "bm_ph_max_mean": _safe_float(ph_max_mean, 0.0, 1.0),
        "bm_ph_ent_mean": _safe_float(ph_ent_mean, 0.0, 3.0),
        "bm_ph_p0_qsharp": _safe_float(ph_p0_qsharp, 0.0, 1.0),
        "bm_ph_adv_coh": _safe_float(ph_adv_coh, 0.0, 1.0),
        "bm_ph_top_phase_frac": _safe_float(ph_top_phase_frac, 0.0, 1.0),
        "bm_ph_high_mass": _safe_float(ph_high_mass, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# Block 4: Model 2 Pass-1 Notation-Simplicity Features (optional)
# ---------------------------------------------------------------------------
def extract_m2_features(
    m2_tuple: Optional[Tuple[float, float, float, Optional[Sequence[float]]]],
) -> Dict[str, float]:
    """Pack `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` into 6 features."""
    if m2_tuple is None:
        return {nm: 0.0 for nm in M2_FEATURE_NAMES}
    nll, fb, ext, sc = m2_tuple
    if sc is None or len(sc) < 3:
        p0, p1, p2 = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    else:
        arr = np.asarray([float(sc[0]), float(sc[1]), float(sc[2])], dtype=np.float64)
        arr = np.where(np.isfinite(arr), np.maximum(0.0, arr), 0.0)
        s = float(np.sum(arr))
        if s > 1e-12:
            arr /= s
            p0, p1, p2 = float(arr[0]), float(arr[1]), float(arr[2])
        else:
            p0, p1, p2 = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    return {
        "m2_mean_onset_nll": _safe_float(float(nll), 0.0, 20.0),
        "m2_fallback_rate": _safe_float(float(fb), 0.0, 1.0),
        "m2_extreme_subdiv_rate": _safe_float(float(ext), 0.0, 1.0),
        "m2_p_scale_half": _safe_float(p0, 0.0, 1.0),
        "m2_p_scale_one": _safe_float(p1, 0.0, 1.0),
        "m2_p_scale_double": _safe_float(p2, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# Unified Per-Piece Feature Table Assembly (base + exact delta-to-primary)
# ---------------------------------------------------------------------------
def dict_to_base_vector(feat_dict: Mapping[str, float]) -> np.ndarray:
    """Convert a feature dict to the canonical `[48]` float32 base feature vector."""
    vec = np.zeros((len(ALL_BASE_FEATURE_NAMES),), dtype=np.float32)
    for nm, idx in BASE_FEATURE_INDEX.items():
        if nm in feat_dict:
            vec[idx] = np.float32(_safe_float(float(feat_dict[nm]), -1e4, 1e4))
    return vec


def build_candidate_feature_matrix(
    base_rows: np.ndarray,
    primary_idx: int,
    *,
    ablation: str = "dp_sym_bm_m2",
    feature_mode: str = "raw_plus_delta",
) -> Tuple[np.ndarray, List[str]]:
    """Build `[K, F]` float32 matrix from `[K, 48]` base rows using exact delta-to-primary math."""
    arr = np.asarray(base_rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(ALL_BASE_FEATURE_NAMES):
        raise ValueError(f"Expected base_rows shape [K, {len(ALL_BASE_FEATURE_NAMES)}], got {arr.shape}")
    k = int(arr.shape[0])
    if k == 0:
        names = get_schema_feature_names(ablation, feature_mode)
        return np.zeros((0, len(names)), dtype=np.float32), names
    p_idx = int(primary_idx)
    if not (0 <= p_idx < k):
        raise ValueError(f"primary_idx={p_idx} out of bounds for K={k}")

    blocks = ABLATION_BLOCKS[ablation]
    active_raw_names: List[str] = []
    for blk in blocks:
        active_raw_names.extend(BLOCK_TO_FEATURES[blk])
    raw_idxs = [BASE_FEATURE_INDEX[nm] for nm in active_raw_names]
    raw_mat = arr[:, raw_idxs]

    delta_src_names = [nm for nm in active_raw_names if nm not in NO_DELTA_FEATURES]
    delta_idxs = [BASE_FEATURE_INDEX[nm] for nm in delta_src_names]
    delta_mat = arr[:, delta_idxs] - arr[p_idx : p_idx + 1, delta_idxs]

    if feature_mode == "raw":
        out = raw_mat
    elif feature_mode == "delta_plus_ctx":
        ctx_names = [nm for nm in COMPACT_CONTEXT_FEATURES if nm in active_raw_names]
        ctx_idxs = [BASE_FEATURE_INDEX[nm] for nm in ctx_names]
        out = np.concatenate([arr[:, ctx_idxs], delta_mat], axis=1)
    elif feature_mode == "raw_plus_delta":
        out = np.concatenate([raw_mat, delta_mat], axis=1)
    else:
        raise ValueError(f"Unknown feature_mode={feature_mode!r}")

    out_f32 = np.asarray(out, dtype=np.float32)
    if not np.all(np.isfinite(out_f32)):
        raise ValueError("Non-finite values detected in assembled selector feature matrix")
    return out_f32, get_schema_feature_names(ablation, feature_mode)


def extract_piece_base_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    emissions: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    primary_idx: int = 0,
    bm_preds_list: Optional[Sequence[Optional[Mapping[str, np.ndarray]]]] = None,
    m2_tuples_list: Optional[Sequence[Optional[Tuple[float, float, float, Optional[Sequence[float]]]]]] = None,
    cfg_dn: ReconcilerConfig = DEFAULT_DN_CFG,
    assert_rust_parity: bool = False,
) -> Tuple[np.ndarray, bool, bool]:
    """Extract canonical `[K, 48]` base feature matrix for one piece's candidate grids."""
    k = len(candidates)
    if k == 0:
        return np.zeros((0, len(ALL_BASE_FEATURE_NAMES)), dtype=np.float32), False, False
    p_idx = int(primary_idx)
    if not (0 <= p_idx < k):
        raise ValueError(f"primary_idx={p_idx} out of bounds for K={k}")
    if bm_preds_list is not None and len(bm_preds_list) != k:
        raise ValueError(f"bm_preds_list length {len(bm_preds_list)} != K={k}")
    if m2_tuples_list is not None and len(m2_tuples_list) != k:
        raise ValueError(f"m2_tuples_list length {len(m2_tuples_list)} != K={k}")

    prim_grid: BeatGridV2 = candidates[p_idx]["grid"]
    prim_beats = np.asarray(prim_grid.beats_sec, dtype=np.float64)
    prim_ibi = _median_positive_ibi(prim_beats, default=0.5)
    prim_n_beats = max(1, int(prim_beats.size))
    sym_cache = prepare_symbolic_cache(notes, pedals)

    has_bm = bm_preds_list is not None and any(x is not None for x in bm_preds_list)
    has_m2 = m2_tuples_list is not None and any(x is not None for x in m2_tuples_list)

    rows = np.zeros((k, len(ALL_BASE_FEATURE_NAMES)), dtype=np.float32)
    for ci, cand in enumerate(candidates):
        grid: BeatGridV2 = cand["grid"]
        fam = str(cand.get("family") or "")
        is_prim = bool(cand.get("is_primary", ci == p_idx))
        is_dn = bool(cand.get("is_dn_true", fam == "dn_true" or ("dn_true" in cand.get("families", ()))))

        d_dp = extract_dp_features(
            grid,
            emissions,
            prim_ibi_sec=prim_ibi,
            prim_n_beats=prim_n_beats,
            is_primary=is_prim,
            is_dn_true=is_dn,
            cfg_dn=cfg_dn,
            assert_rust_parity=assert_rust_parity,
        )
        d_sym = extract_symbolic_features(grid.beats_sec, sym_cache)
        d_bm = extract_bm_features(grid, bm_preds_list[ci] if bm_preds_list is not None else None)
        d_m2 = extract_m2_features(m2_tuples_list[ci] if m2_tuples_list is not None else None)

        merged: Dict[str, float] = {}
        merged.update(d_dp)
        merged.update(d_sym)
        merged.update(d_bm)
        merged.update(d_m2)
        rows[ci] = dict_to_base_vector(merged)

    if not np.all(np.isfinite(rows)):
        raise ValueError("Non-finite values detected in extracted base feature rows")
    return rows, has_bm, has_m2

"""Global bounded semi-Markov Viterbi reconciler + bar-level written-TS resolver + top-K hypotheses.

Python reference implementation matching the exact mathematical objective of our shared Rust core
(`scorer/rust_reconciler/src/core.rs`):
  - Dynamic token stride (`stride = max(1, round(T_frames / T_tokens))`) supporting both 25 Hz
    (Model 1 v6) and 12.5 Hz emissions.
  - Tight candidate thinning (`block_size = 4`, 80 ms) unlocking fast Presto Scherzos (~180 ms IBI),
    with reserved user-locked slots and 320 ms coarse-bridge connectivity protection.
  - Relative log-odds event scoring (`log p_t^c - log p_t^0`) + downbeat bonus.
  - Interior + endpoint-vs-midpoint phase scoring (`cos(u), cos(v), cos(mid)`) rejecting `0.5x`
    half-IBI subdivision locks.
  - Coarse DP tempo state (12 bins/octave, 8..125 frames/beat) evaluating 49-bin incoming IBI
    emissions (normalized by training prior) + Huber smoothness + 1-bit non-consecutive fermatas +
    optional tempo-band constraints for top-K octave exploration.
  - Diverse beam pruning (default width 32) retaining best states across `(tempo_band, grouping)`
    AND all bar phases `phi` for leading groupings to prevent early bar-phase lock-in.
  - Post-DP exact `bpb`-state global bar-phase alignment Viterbi over the decoded beat sequence
    resolving unaccompanied fugue pickups while respecting user downbeat locks & metre barlines.
  - Post-DP bar-level Viterbi resolving written TS denominators (`2/2` vs `2/4`, `3/8` vs `3/4`).
  - `reconcile_beats_topk`: generates up to `K` genuinely distinct `BeatGridV2` hypotheses
    (primary, alternative tempo-octaves, competing bar groupings, written-scale siblings) for
    closed-loop Model 2 score-consistency reranking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import NoteEvent
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from .vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    IBI_BIN_CENTERS_SEC,
    IBI_BINS_PER_OCTAVE,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    PULSE_GROUPING_NAMES,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_DEFAULT_GROUPING,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    ibi_sec_to_bin,
    written_ts_quarters_per_beat,
)

try:
    import inspect as _inspect
    from scorer_reconciler import reconcile_beats_v2 as _reconcile_dp_rust_candidate

    try:
        _sig_params = _inspect.signature(_reconcile_dp_rust_candidate).parameters
        _reconcile_dp_rust = (
            _reconcile_dp_rust_candidate if "max_ibi_delta_bins" in _sig_params else None
        )
        _rust_supports_v4_next = "anchor_tempo" in _sig_params
        _rust_supports_v6 = "enable_local_rubato_gate" in _sig_params
    except (TypeError, ValueError):
        _reconcile_dp_rust = _reconcile_dp_rust_candidate
        _rust_supports_v4_next = False
        _rust_supports_v6 = False
except ImportError:
    _reconcile_dp_rust = None
    _rust_supports_v4_next = False
    _rust_supports_v6 = False

# Active pulse groupings explored in the main semi-Markov DP (covers >99% of piano repertoire)
DP_GROUPINGS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7)  # 2-sim, 3-sim, 4-sim, 2-cmp, 3-cmp, 4-cmp, 5-sim

# Coarse tempo bins: 12 bins/octave over [8..125] frames (~24..375 BPM)
MIN_IBI_FRAMES: int = 8
MAX_IBI_FRAMES: int = 125
MAX_FERMATA_FRAMES: int = 250
COARSE_BRIDGE_BLOCK: int = 16  # 320 ms coarse connectivity guarantee

# Repertoire-level confusable bar-grouping siblings for top-K hypothesis generation
_GROUPING_SIBLINGS: Dict[int, Tuple[int, ...]] = {
    0: (2, 3, 1),  # 2-sim -> 4-sim, 2-cmp (6/8), 3-sim
    1: (3, 2, 4),  # 3-sim -> 2-cmp (6/8), 4-sim, 3-cmp (9/8)
    2: (0, 1, 5),  # 4-sim -> 2-sim, 3-sim, 4-cmp (12/8)
    3: (1, 5, 0),  # 2-cmp -> 3-sim, 4-cmp, 2-sim
    4: (1, 3, 5),  # 3-cmp -> 3-sim, 2-cmp, 4-cmp
    5: (3, 2, 4),  # 4-cmp -> 2-cmp, 4-sim, 3-cmp
    7: (2, 1, 0),  # 5-sim -> 4-sim, 3-sim, 2-sim
}


@dataclass(frozen=True)
class ReconcilerConfig:
    max_candidates_per_5min: int = 2500
    candidate_block_size: int = 4  # 80 ms (unlocks Presto ~180 ms IBI Scherzos)
    beam_width: int = 32
    ibi_weight: float = 0.65
    grouping_weight: float = 0.80
    huber_weight: float = 0.50
    huber_delta_bins: float = 1.5  # ~0.125 octaves/beat knee
    fermata_cost: float = 4.5
    metre_change_cost: float = 60.0
    written_ts_change_cost: float = 18.0
    event_logodds_scale: float = 1.0
    downbeat_bonus: float = 0.0
    phase_weight: float = 1.0
    phase_resync_cost: float = 9.0
    tempo_band_min_bin: int = 0
    tempo_band_max_bin: int = NUM_IBI_BINS - 1
    global_phase_align: bool = True
    max_ibi_delta_bins: int = 5
    rubato_extra_cost: float = 1.0
    subbeat_weight: float = 0.35
    duration_normalize: bool = False
    missed_beat_weight: float = 0.0
    anchor_tempo: bool = False
    anchor_max_drift_bins: int = 1
    anchor_barline_drift_bins: int = 2
    enable_local_rubato_gate: bool = False
    flex_max_ibi_delta_bins: int = 7
    flex_rubato_extra_cost: float = 0.0
    flex_huber_weight: float = 0.25
    flex_peak_thresh: float = 0.35
    flex_enter_thresh: float = 0.65
    flex_exit_thresh: float = 0.40
    enable_fermata_gate: bool = False
    fermata_max_interior_peak: float = 0.45
    fermata_max_interior_density: float = 0.20
    fermata_min_dest_ev_lo: float = -0.25
    fermata_min_dest_ibi_mass: float = 0.08
    enable_tail_stop: bool = False
    tail_stop_silent_mass: float = 0.35
    tail_stop_bonus_per_sec: float = 2.80
    tail_stop_miss_weight: float = 3.50
    prepend_require_attack_support: bool = False


def _quantile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    pos = min(1.0, max(0.0, q)) * float(len(vals) - 1)
    lo = min(len(vals) - 1, int(math.floor(pos)))
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(vals[lo]) * (1.0 - frac) + float(vals[hi]) * frac


def _compute_local_flex_flags(
    p_ev: np.ndarray,
    ibi_probs: np.ndarray,
    n_frames: int,
    config: ReconcilerConfig,
) -> List[bool]:
    flags = [False] * n_frames
    if n_frames < 8:
        return flags

    peaks: List[int] = []
    peak_thresh = float(config.flex_peak_thresh)
    for f in range(1, n_frames - 1):
        pv = float(p_ev[f])
        if pv >= peak_thresh and pv >= float(p_ev[f - 1]) and pv > float(p_ev[f + 1]):
            if peaks and (f - peaks[-1]) < 4:
                if pv > float(p_ev[peaks[-1]]):
                    peaks[-1] = f
                continue
            peaks.append(f)
    if len(peaks) < 4:
        return flags

    inv_ln49 = 1.0 / math.log(float(NUM_IBI_BINS))
    peak_k1: List[float] = []
    peak_ent: List[float] = []
    for f in peaks:
        row = np.clip(ibi_probs[f].astype(np.float64), 1e-6, 1.0)
        best_k = 0
        best_q = -1.0
        sum_q = 0.0
        for b in range(NUM_IBI_BINS):
            q = float(row[b])
            sum_q += q
            if q > best_q:
                best_q = q
                best_k = b
        inv_s = 1.0 / max(1e-12, sum_q)
        h = 0.0
        for b in range(NUM_IBI_BINS):
            p = float(row[b]) * inv_s
            if p > 0.0:
                h -= p * math.log(p)
        peak_k1.append(float(best_k))
        peak_ent.append(min(1.0, max(0.0, h * inv_ln49)))

    raw_scores: List[float] = [0.0] * len(peaks)
    for i, f_i in enumerate(peaks):
        lo = i
        while lo > 0 and (i - lo) < 4 and (f_i - peaks[lo - 1] <= 110 or (i - lo) < 2):
            lo -= 1
        hi = i
        while hi + 1 < len(peaks) and (hi - i) < 4 and (peaks[hi + 1] - f_i <= 110 or (hi - i) < 2):
            hi += 1
        w = hi - lo + 1
        win_sorted = sorted(peak_k1[lo : hi + 1])
        spread_k = max(0.0, _quantile_sorted(win_sorted, 0.83) - _quantile_sorted(win_sorted, 0.17))

        if w >= 4:
            mid = lo + w // 2
            half_a = sorted(peak_k1[lo:mid])
            half_b = sorted(peak_k1[mid : hi + 1])
            trend_k = abs(_quantile_sorted(half_b, 0.5) - _quantile_sorted(half_a, 0.5))
        else:
            trend_k = 0.0

        mean_ent = sum(peak_ent[lo : hi + 1]) / float(w)
        disp_term = max(0.0, spread_k - 1.0) / 1.4
        trend_term = max(0.0, trend_k - 1.0) / 1.8
        ent_term = max(0.0, mean_ent - 0.50) / 0.25
        raw_scores[i] = 0.60 * disp_term + 0.50 * trend_term + 0.30 * ent_term

    enter_thresh = max(1e-6, float(config.flex_enter_thresh))
    exit_thresh = min(enter_thresh, float(config.flex_exit_thresh))
    active = [False] * len(peaks)
    in_flex = False
    consec_hi = 0
    consec_lo = 0
    for i, s in enumerate(raw_scores):
        if not in_flex:
            if s >= enter_thresh:
                consec_hi += 1
                if consec_hi >= 2:
                    in_flex = True
                    active[i - 1] = True
                    active[i] = True
                    consec_lo = 0
            else:
                consec_hi = 0
        elif s < exit_thresh:
            consec_lo += 1
            if consec_lo >= 3:
                in_flex = False
                consec_hi = 0
            else:
                active[i] = True
        else:
            consec_lo = 0
            active[i] = True

    for i, is_act in enumerate(active):
        if not is_act:
            continue
        l_f = 0 if i == 0 else (peaks[i - 1] + peaks[i]) // 2
        r_f = n_frames if i + 1 >= len(peaks) else (peaks[i] + peaks[i + 1]) // 2
        for f in range(l_f, r_f):
            flags[f] = True
    return flags


def _huber(x: float, delta: float) -> float:
    ax = abs(x)
    if ax <= delta:
        return 0.5 * ax * ax
    return delta * (ax - 0.5 * delta)


def _frames_to_coarse_bin(d_frames: int) -> int:
    """Map frame delta `d_frames` to bin index in [0, 48] (12 bins/octave)."""
    return ibi_sec_to_bin(max(0.10, d_frames * FRAME_HOP_SEC))


def _compute_tok_stride(n_frames: int, n_tok: int) -> int:
    if n_tok <= 0:
        return M1_STRIDE
    return max(1, int(round(n_frames / n_tok)))


def _select_candidates(
    event_probs: np.ndarray,
    subframe: np.ndarray,
    *,
    max_candidates: int,
    locked_frames: Sequence[int],
    block_size: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select bounded beat candidate frame indices (sorted) and exact continuous timestamps.

    Always reserves slots for user-locked frames first, keeps the top event frame in every
    `block_size` (default 4 = 80 ms) block, fills remaining budget with local beat/downbeat peaks,
    and protects 320 ms coarse bridges if trimming is ever triggered.
    """
    n = len(event_probs)
    p_ev = event_probs[:, 1] + event_probs[:, 2]
    bs = max(1, int(block_size))

    chosen = set()
    locked_set = set()
    for lf in locked_frames:
        lfi = int(lf)
        if 0 <= lfi < n:
            chosen.add(lfi)
            locked_set.add(lfi)

    # 1. Keep highest event proposal in every `bs`-frame block (default 80 ms)
    for start in range(0, n, bs):
        end = min(n, start + bs)
        best = start + int(np.argmax(p_ev[start:end]))
        chosen.add(best)

    # 2. Fill remaining budget with local maxima ranked by event probability
    if len(chosen) < max_candidates:
        peaks: List[Tuple[float, int]] = []
        for t in range(1, n - 1):
            if t in chosen:
                continue
            if p_ev[t] >= p_ev[t - 1] and p_ev[t] >= p_ev[t + 1] and p_ev[t] > 0.02:
                peaks.append((float(p_ev[t]), t))
        peaks.sort(key=lambda x: (-x[0], x[1]))
        for _sc, t in peaks:
            if len(chosen) >= max_candidates:
                break
            chosen.add(t)

    # 3. Trim non-locked candidates if piece exceeds budget, protecting 320 ms coarse bridges
    if len(chosen) > max_candidates:
        protected = set(locked_set)
        num_coarse_blocks = (n + COARSE_BRIDGE_BLOCK - 1) // COARSE_BRIDGE_BLOCK
        if len(protected) + num_coarse_blocks <= max_candidates:
            for start in range(0, n, COARSE_BRIDGE_BLOCK):
                end = min(n, start + COARSE_BRIDGE_BLOCK)
                best_f = start
                best_v = -1.0
                for f in range(start, end):
                    if f in chosen and float(p_ev[f]) > best_v:
                        best_v = float(p_ev[f])
                        best_f = f
                if best_v >= 0.0:
                    protected.add(best_f)
        unlocked = sorted((t for t in chosen if t not in protected), key=lambda t: (-float(p_ev[t]), t))
        keep_n = max(0, max_candidates - max(len(protected), len(locked_set)))
        chosen = protected | set(unlocked[:keep_n])

    cand_frames = np.array(sorted(chosen), dtype=np.int32)
    cand_times = (cand_frames.astype(np.float64) + subframe[cand_frames].astype(np.float64)) * FRAME_HOP_SEC
    return cand_frames, cand_times


def _build_missed_beat_prefix(p_ev_arr: np.ndarray, subbeat: Optional[np.ndarray]) -> np.ndarray:
    """Shared O(1)-query prefix sum of clear interior beat peaks (`p_ev > 0.50`, subbeat-discounted)."""
    n_f = len(p_ev_arr)
    cs = np.zeros(n_f + 1, dtype=np.float64)
    acc = 0.0
    for f_m in range(n_f):
        v_m = 0.0
        if (
            1 <= f_m < n_f - 1
            and p_ev_arr[f_m] >= p_ev_arr[f_m - 1]
            and p_ev_arr[f_m] > p_ev_arr[f_m + 1]
            and p_ev_arr[f_m] > 0.50
        ):
            sb_v = min(1.0, max(0.0, float(subbeat[f_m]))) if subbeat is not None else 0.0
            p_eff = min(0.98, max(0.0, float(p_ev_arr[f_m]) - 0.5 * sb_v))
            if p_eff > 0.50:
                v_m = -math.log(1.0 - p_eff) - math.log(2.0)
        acc += v_m
        cs[f_m + 1] = acc
    return cs


def _align_global_bar_phase(
    path_ci: Sequence[int],
    path_m: Sequence[int],
    orig_phi: Sequence[int],
    lo_beat_cand: Sequence[float],
    lo_db_cand: Sequence[float],
    cand_is_locked_db: Sequence[bool],
    phase_resync_cost: float,
) -> Optional[Tuple[List[int], float]]:
    """Exact `bpb`-state Viterbi over decoded beat sequence for global bar-phase alignment."""
    n_beats = len(path_ci)
    if n_beats < 2:
        return None

    neg_inf = -1e18

    def trans_pen(
        m_prev: int, m_cur: int, prev_phi: int, phi: int, cur_locked_db: bool
    ) -> Optional[float]:
        bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev]
        expected_phi = (prev_phi + 1) % bpb_prev
        if m_cur == m_prev:
            if phi == expected_phi:
                return 0.0
            if phi == 0 and (prev_phi >= 1 or cur_locked_db):
                if phase_resync_cost < 1e8:
                    return phase_resync_cost
                if cur_locked_db:
                    return 9.0
                return None
            return None
        if phi == 0:
            if prev_phi + 1 == bpb_prev:
                return 0.0
            if prev_phi >= 1 or cur_locked_db:
                return min(phase_resync_cost, 9.0)
            return None
        return None

    # Evaluate original path under the exact same objective
    ci0 = path_ci[0]
    p0 = orig_phi[0]
    if cand_is_locked_db[ci0] and p0 != 0:
        orig_sc = neg_inf
    else:
        orig_sc = lo_db_cand[ci0] if p0 == 0 else lo_beat_cand[ci0]

    if orig_sc > neg_inf * 0.5:
        for b in range(1, n_beats):
            ci = path_ci[b]
            p_cur = orig_phi[b]
            if cand_is_locked_db[ci] and p_cur != 0:
                orig_sc = neg_inf
                break
            pen = trans_pen(path_m[b - 1], path_m[b], orig_phi[b - 1], p_cur, bool(cand_is_locked_db[ci]))
            if pen is None:
                orig_sc = neg_inf
                break
            ev_sc = lo_db_cand[ci] if p_cur == 0 else lo_beat_cand[ci]
            orig_sc += ev_sc - pen

    prev_dp = [neg_inf] * 8
    bp = [[0] * 8 for _ in range(n_beats)]

    bpb0 = PULSE_GROUPING_BEATS_PER_BAR[path_m[0]]
    for phi in range(bpb0):
        if cand_is_locked_db[ci0] and phi != 0:
            continue
        prev_dp[phi] = lo_db_cand[ci0] if phi == 0 else lo_beat_cand[ci0]

    for b in range(1, n_beats):
        cur_dp = [neg_inf] * 8
        ci = path_ci[b]
        m_prev = path_m[b - 1]
        m_cur = path_m[b]
        bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev]
        bpb_cur = PULSE_GROUPING_BEATS_PER_BAR[m_cur]
        locked = bool(cand_is_locked_db[ci])

        for phi in range(bpb_cur):
            if locked and phi != 0:
                continue
            if m_cur != m_prev and phi != 0:
                continue
            ev_sc = lo_db_cand[ci] if phi == 0 else lo_beat_cand[ci]
            best_sc = neg_inf
            best_prev = 0
            for prev_phi in range(bpb_prev):
                ps = prev_dp[prev_phi]
                if ps <= neg_inf * 0.5:
                    continue
                pen = trans_pen(m_prev, m_cur, prev_phi, phi, locked)
                if pen is not None:
                    cand = ps + ev_sc - pen
                    if cand > best_sc:
                        best_sc = cand
                        best_prev = prev_phi
            cur_dp[phi] = best_sc
            bp[b][phi] = best_prev
        prev_dp = cur_dp

    last_bpb = PULSE_GROUPING_BEATS_PER_BAR[path_m[n_beats - 1]]
    best_end_sc = neg_inf
    best_last_phi = 0
    for phi in range(last_bpb):
        if prev_dp[phi] > best_end_sc:
            best_end_sc = prev_dp[phi]
            best_last_phi = phi

    if best_end_sc <= neg_inf * 0.5 or best_end_sc <= orig_sc + 1e-12:
        return None

    aligned = [0] * n_beats
    aligned[n_beats - 1] = best_last_phi
    for b in range(n_beats - 1, 0, -1):
        aligned[b - 1] = bp[b][aligned[b]]

    delta = (best_end_sc - orig_sc) if orig_sc > neg_inf * 0.5 else 0.0
    return aligned, delta


def _resolve_written_ts_per_segment(
    beats_sec: Sequence[float],
    downbeat_indices: Sequence[int],
    bar_groupings: Sequence[int],
    written_ts_logits: np.ndarray,
    locks: Sequence[UserOverrideLock],
    cfg: ReconcilerConfig,
    *,
    n_frames: Optional[int] = None,
) -> List[MetreSegment]:
    """Resolve exact written TS (`2/2` vs `2/4`, `12/16` vs `12/8`) via bar-level Viterbi per segment."""
    num_bars = len(downbeat_indices)
    if num_bars == 0:
        return [MetreSegment(0, 1, 2, 0, 1.0)]

    # Group contiguous bars sharing the same pulse_grouping_id
    raw_runs: List[Tuple[int, int, int]] = []  # (start_bar, end_bar, grouping_id)
    cur_g = bar_groupings[0]
    cur_s = 0
    for b in range(1, num_bars):
        if bar_groupings[b] != cur_g:
            raw_runs.append((cur_s, b, cur_g))
            cur_s = b
            cur_g = bar_groupings[b]
    raw_runs.append((cur_s, num_bars, cur_g))

    # Precompute log-softmax of written_ts_logits at dynamic token rate (25 Hz or 12.5 Hz)
    wts = written_ts_logits.astype(np.float64)
    wts = wts - np.max(wts, axis=-1, keepdims=True)
    wts_lp = wts - np.log(np.sum(np.exp(wts), axis=-1, keepdims=True))
    n_tok = len(wts_lp)
    n_wts_classes = wts_lp.shape[-1]
    tok_stride = _compute_tok_stride(n_frames, n_tok) if n_frames is not None else M1_STRIDE

    segments: List[MetreSegment] = []
    for s_bar, e_bar, g_id in raw_runs:
        compat_all = compatible_written_ts_ids(g_id)
        compat = tuple(w_id for w_id in compat_all if w_id < n_wts_classes) or (0,)
        if len(compat) == 1:
            w_id = compat[0]
            segments.append(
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

        # Per-bar written_ts log-probabilities + optional bar-level user written_ts locks
        n_run = e_bar - s_bar
        n_c = len(compat)
        bar_lp = np.zeros((n_run, n_c), dtype=np.float64)
        bar_locked: List[Optional[int]] = [None] * n_run
        for bi in range(n_run):
            b_abs = s_bar + bi
            tb_s = beats_sec[downbeat_indices[b_abs]]
            tb_e = (
                beats_sec[downbeat_indices[b_abs + 1]]
                if b_abs + 1 < num_bars
                else (beats_sec[-1] + 0.5)
            )
            t_lo = max(0, min(n_tok - 1, int(round(tb_s * FRAME_RATE_HZ / tok_stride))))
            t_hi = max(t_lo + 1, min(n_tok, int(round(tb_e * FRAME_RATE_HZ / tok_stride))))
            mlp = np.mean(wts_lp[t_lo:t_hi], axis=0)
            for ci_w, w_id in enumerate(compat):
                bar_lp[bi, ci_w] = float(mlp[w_id])
            lock_tb_s = beats_sec[0] if b_abs == 0 else tb_s
            matched_compat: set[int] = set()
            for lk in locks:
                if lk.kind == "written_ts" and lk.value is not None:
                    lk_end = lk.end_time_sec if lk.end_time_sec is not None else 1e9
                    if tb_e > lk.time_sec + 1e-6 and lock_tb_s < lk_end - 1e-6 and int(lk.value) in compat:
                        matched_compat.add(int(lk.value))
            if len(matched_compat) > 1:
                raise ValueError(f"Conflicting written_ts locks {sorted(matched_compat)} intersect bar {b_abs}.")
            if len(matched_compat) == 1:
                bar_locked[bi] = compat.index(next(iter(matched_compat)))

        # Exact bar-level Viterbi over compatible written signatures using `written_ts_change_cost`
        dp_w = np.full((n_run, n_c), -1e18, dtype=np.float64)
        bp_w = np.zeros((n_run, n_c), dtype=np.int32)
        for ci_w in range(n_c):
            if bar_locked[0] is not None and bar_locked[0] != ci_w:
                continue
            dp_w[0, ci_w] = bar_lp[0, ci_w]

        for bi in range(1, n_run):
            for ci_w in range(n_c):
                if bar_locked[bi] is not None and bar_locked[bi] != ci_w:
                    continue
                best_sc = -1e18
                best_prev = 0
                for prev_w in range(n_c):
                    pen = 0.0 if (prev_w == ci_w or bar_locked[bi] is not None) else cfg.written_ts_change_cost
                    cand = dp_w[bi - 1, prev_w] + bar_lp[bi, ci_w] - pen
                    if cand > best_sc:
                        best_sc = cand
                        best_prev = prev_w
                dp_w[bi, ci_w] = best_sc
                bp_w[bi, ci_w] = best_prev

        decoded_ci = [0] * n_run
        decoded_ci[-1] = int(np.argmax(dp_w[-1]))
        for bi in range(n_run - 2, -1, -1):
            decoded_ci[bi] = int(bp_w[bi + 1, decoded_ci[bi + 1]])

        # Split contiguous runs of identical decoded written TS into MetreSegments
        sub_s = 0
        for bi in range(1, n_run + 1):
            if bi == n_run or decoded_ci[bi] != decoded_ci[sub_s]:
                w_idx = decoded_ci[sub_s]
                best_w = compat[w_idx]
                sub_means = np.mean(bar_lp[sub_s:bi], axis=0)
                best_score = float(sub_means[w_idx])
                runner_candidates = sorted(
                    ((float(sub_means[j]), compat[j]) for j in range(n_c) if j != w_idx),
                    reverse=True,
                )
                runner_score, runner_w = runner_candidates[0]
                segments.append(
                    MetreSegment(
                        start_bar=s_bar + sub_s,
                        end_bar=s_bar + bi,
                        pulse_grouping_id=g_id,
                        written_ts_id=best_w,
                        quarters_per_beat=written_ts_quarters_per_beat(best_w, g_id),
                        runner_up_ts_id=runner_w,
                        ts_margin=float(best_score - runner_score),
                    )
                )
                sub_s = bi

    return segments


def _extract_n_wts_classes(emissions: Dict[str, np.ndarray]) -> int:
    wts_raw = emissions.get("written_ts_logits")
    if wts_raw is not None:
        arr = np.asarray(wts_raw)
        if arr.ndim == 2 and arr.shape[-1] > 0:
            return int(arr.shape[-1])
    return len(WRITTEN_TS_NAMES)


def _subtract_intervals(lo: float, hi: float, blocked: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Return disjoint sub-intervals of `[lo, hi)` outside every `[b0, b1)` in `blocked`."""
    spans: List[Tuple[float, float]] = [(lo, hi)]
    for b0, b1 in blocked:
        nxt: List[Tuple[float, float]] = []
        for s0, s1 in spans:
            if b1 <= s0 + 1e-9 or b0 >= s1 - 1e-9:
                nxt.append((s0, s1))
            else:
                if b0 > s0 + 1e-9:
                    nxt.append((s0, b0))
                if b1 < s1 - 1e-9:
                    nxt.append((b1, s1))
        spans = nxt
        if not spans:
            break
    return spans


def _parse_user_locks(
    locks: Sequence[UserOverrideLock],
    n_frames: int,
    *,
    n_wts_classes: Optional[int] = None,
) -> Tuple[
    Dict[int, float],
    Dict[int, float],
    List[Tuple[int, int, int]],
    List[Tuple[int, int, float]],
]:
    locked_db_frames: Dict[int, float] = {}
    locked_beat_frames: Dict[int, float] = {}
    grouping_locks: List[Tuple[int, int, int]] = []
    implied_grouping_locks: List[Tuple[int, int, int]] = []
    tempo_scale_locks: List[Tuple[int, int, float]] = []
    wts_vocab_limit = (
        len(WRITTEN_TS_NAMES)
        if n_wts_classes is None
        else min(len(WRITTEN_TS_NAMES), max(0, int(n_wts_classes)))
    )
    horizon_sec = float(n_frames) * FRAME_HOP_SEC

    grp_spans: List[Tuple[float, float, int]] = []
    wts_spans: List[Tuple[float, float, int]] = []
    tempo_spans: List[Tuple[float, float, float]] = []
    anchor_times: List[Tuple[float, bool]] = []

    for lk in locks:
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
            t1 = max(horizon_sec, t0 + 1.0)

        f_idx = max(0, min(n_frames - 1, int(round(t0 * FRAME_RATE_HZ))))
        f_end = (
            max(f_idx + 1, min(n_frames, int(round(t1 * FRAME_RATE_HZ))))
            if lk.end_time_sec is not None
            else n_frames
        )

        if lk.kind == "downbeat":
            locked_db_frames[f_idx] = t0
            anchor_times.append((t0, True))
        elif lk.kind == "beat":
            locked_beat_frames[f_idx] = t0
            anchor_times.append((t0, False))
        elif lk.kind == "grouping" and lk.value is not None:
            g_id = int(lk.value)
            if not (0 <= g_id < NUM_PULSE_GROUPINGS):
                raise ValueError(f"Invalid grouping lock value={lk.value!r}.")
            grp_spans.append((t0, t1, g_id))
            grouping_locks.append((f_idx, f_end, g_id))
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
            tempo_scale_locks.append((f_idx, f_end, sc))

    # Fail closed on conflicting overlapping span locks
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
                raise ValueError(f"Conflicting overlapping written_ts locks ({WRITTEN_TS_NAMES[wa]} vs {WRITTEN_TS_NAMES[wb]}).")
    for i in range(len(tempo_spans)):
        a0, a1, sa = tempo_spans[i]
        for j in range(i + 1, len(tempo_spans)):
            b0, b1, sb = tempo_spans[j]
            if abs(sa - sb) > 1e-6 and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping tempo_scale locks ({sa} vs {sb}).")
    for g0, g1, g_id in grp_spans:
        compat = compatible_written_ts_ids(g_id)
        for w0, w1, w_id in wts_spans:
            if max(g0, w0) < min(g1, w1) - 1e-6 and w_id not in compat:
                raise ValueError(
                    f"Incompatible overlapping grouping={PULSE_GROUPING_NAMES[g_id]} "
                    f"and written_ts={WRITTEN_TS_NAMES[w_id]} locks."
                )

    # Inject implied default grouping ONLY on sub-intervals not already covered by explicit compatible grouping locks
    explicit_blocked = [(g0, g1) for g0, g1, _ in grp_spans]
    for w0, w1, w_id in wts_spans:
        if w_id >= wts_vocab_limit:
            continue
        w_name = WRITTEN_TS_NAMES[w_id]
        default_g_name = WRITTEN_TS_DEFAULT_GROUPING.get(w_name)
        if w_name == "other" or not default_g_name or default_g_name not in PULSE_GROUPING_TO_ID or default_g_name == "other":
            continue
        target_g = int(PULSE_GROUPING_TO_ID[default_g_name])
        for u0, u1 in _subtract_intervals(w0, min(w1, horizon_sec) if w1 > w0 else w0, explicit_blocked):
            uf_idx = max(0, min(n_frames - 1, int(round(u0 * FRAME_RATE_HZ))))
            uf_end = max(uf_idx, min(n_frames, int(round(u1 * FRAME_RATE_HZ))))
            if uf_end > uf_idx:
                implied_grouping_locks.append((uf_idx, uf_end, target_g))

    grouping_locks.extend(implied_grouping_locks)
    return locked_db_frames, locked_beat_frames, grouping_locks, tempo_scale_locks


def _build_beat_grid_v2(
    beats_sec: List[float],
    downbeat_indices: List[int],
    bar_groupings: List[int],
    beat_confs: List[float],
    wts_logits: np.ndarray,
    locks: Sequence[UserOverrideLock],
    config: ReconcilerConfig,
    best_end_sc: float,
    num_c: int,
    *,
    n_frames: Optional[int] = None,
) -> BeatGridV2:
    segments = _resolve_written_ts_per_segment(
        beats_sec,
        downbeat_indices,
        bar_groupings,
        wts_logits,
        locks,
        config,
        n_frames=n_frames,
    )
    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64)) if len(beats_sec) > 1 else np.array([0.5])
    bpm = 60.0 / max(float(np.median(ibis)), 1e-3)
    n_b = len(beats_sec)

    debug_dict = {
        "dp_score": float(best_end_sc),
        "dp_score_per_beat": float(best_end_sc / max(1, n_b)),
        "num_candidates": float(num_c),
        "num_beats": float(n_b),
        "num_bars": float(len(downbeat_indices)),
        "num_segments": float(len(segments)),
    }
    if config.prepend_require_attack_support:
        debug_dict["prepend_require_attack_support"] = 1.0

    return BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=downbeat_indices,
        metre_segments=segments,
        pickup_beats=downbeat_indices[0] if downbeat_indices else 0,
        tempo_bpm_median=float(bpm),
        beat_confidences=beat_confs,
        locks=list(locks),
        debug=debug_dict,
    )


def reconcile_beats_semi_markov(
    emissions: Dict[str, np.ndarray],
    *,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
    use_rust: bool = True,
) -> BeatGridV2:
    """Decode globally consistent beats, downbeats, and multi-metre segments from Model 1 emissions.

    Args:
        emissions: Output dict from `predict_piece_model1` (`event_probs`, `ibi_probs`, `subframe`,
            `grouping_logits`, `written_ts_logits`, `ts_change_probs`, optional `phase_sc`).
        locks: Optional user override locks (`downbeat`, `beat`, `grouping`, `tempo_scale`, `written_ts`).
        use_rust: Dispatch DP decoding to the compiled `scorer_reconciler` Rust extension when available.
    """
    grid = _reconcile_beats_semi_markov_core(
        emissions,
        locks=locks,
        config=config,
        ibi_prior=ibi_prior,
        use_rust=use_rust,
    )
    if not locks or len(grid.beats_sec) < 2 or not grid.downbeat_indices:
        return grid

    n_wts_classes = _extract_n_wts_classes(emissions)
    wts_vocab_limit = min(len(WRITTEN_TS_NAMES), n_wts_classes)
    wts_locks = [
        lk
        for lk in locks
        if lk.kind == "written_ts"
        and lk.value is not None
        and 0 <= int(lk.value) < wts_vocab_limit
    ]
    if not wts_locks:
        return grid

    explicit_grp_ranges = [
        (float(lk.time_sec), float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9)
        for lk in locks
        if lk.kind == "grouping" and lk.value is not None
    ]
    extra_bar_locks: List[UserOverrideLock] = []
    seen_ranges: set[Tuple[float, float, int]] = set()
    offending_runs: List[Tuple[int, float, float]] = []  # (g_id, run_lo_sec, run_hi_sec)
    num_bars = len(grid.downbeat_indices)
    beats = grid.beats_sec
    for b_idx in range(num_bars):
        tb_s = float(beats[0]) if b_idx == 0 else float(beats[grid.downbeat_indices[b_idx]])
        tb_e = (
            float(beats[grid.downbeat_indices[b_idx + 1]])
            if b_idx + 1 < num_bars
            else (float(beats[-1]) + 0.5)
        )
        matched_g: Optional[int] = None
        for lk in wts_locks:
            t_s = float(lk.time_sec)
            t_e = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            if not (tb_e > t_s + 1e-6 and tb_s < t_e - 1e-6):
                continue
            w_id = int(lk.value)
            if grid.segment_at_beat(grid.downbeat_indices[b_idx]).written_ts_id == w_id:
                continue
            if any(tb_e > lo + 1e-6 and tb_s < hi - 1e-6 for lo, hi in explicit_grp_ranges):
                continue
            default_g_name = WRITTEN_TS_DEFAULT_GROUPING.get(WRITTEN_TS_NAMES[w_id])
            if default_g_name is None or default_g_name not in PULSE_GROUPING_TO_ID:
                continue
            matched_g = int(PULSE_GROUPING_TO_ID[default_g_name])
            break
        if matched_g is not None:
            if offending_runs and offending_runs[-1][0] == matched_g and abs(offending_runs[-1][2] - tb_s) <= 0.05:
                prev_g, prev_lo, _ = offending_runs[-1]
                offending_runs[-1] = (prev_g, prev_lo, tb_e)
            else:
                offending_runs.append((matched_g, tb_s, tb_e))

    existing_db_times = [float(lk.time_sec) for lk in locks if lk.kind == "downbeat"]
    for g_id, run_tb_s, run_tb_e in offending_runs:
        lo_b = max(0.0, run_tb_s - 0.03)
        hi_b = max(lo_b + 0.05, run_tb_e - 0.03)
        key = (round(lo_b, 4), round(hi_b, 4), g_id)
        if key not in seen_ranges:
            seen_ranges.add(key)
            if not any(abs(t_db - run_tb_s) <= 0.04 for t_db in existing_db_times):
                extra_bar_locks.append(UserOverrideLock(kind="downbeat", time_sec=run_tb_s))
            extra_bar_locks.append(
                UserOverrideLock(kind="grouping", time_sec=lo_b, end_time_sec=hi_b, value=g_id)
            )

    if not extra_bar_locks:
        return grid

    explicit_grps = [lk for lk in locks if lk.kind == "grouping"]
    other_locks = [lk for lk in locks if lk.kind != "grouping"]
    retried = _reconcile_beats_semi_markov_core(
        emissions,
        locks=explicit_grps + extra_bar_locks + other_locks,
        config=config,
        ibi_prior=ibi_prior,
        use_rust=use_rust,
    )
    retried.locks = list(locks)
    return retried


def _reconcile_beats_semi_markov_core(
    emissions: Dict[str, np.ndarray],
    *,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
    use_rust: bool = True,
) -> BeatGridV2:
    """Single-pass semi-Markov DP beat, downbeat, and multi-metre decoder."""
    n_frames = len(emissions["event_probs"])
    if n_frames < 20:
        return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])

    tb_min = min(max(0, int(config.tempo_band_min_bin)), NUM_IBI_BINS - 1)
    tb_max = min(max(0, int(config.tempo_band_max_bin)), NUM_IBI_BINS - 1)
    if tb_min > tb_max:
        raise ValueError("tempo_band_min_bin must be <= tempo_band_max_bin")

    n_wts_classes = _extract_n_wts_classes(emissions)
    locked_db_frames, locked_beat_frames, grouping_locks, tempo_scale_locks = _parse_user_locks(
        locks, n_frames, n_wts_classes=n_wts_classes
    )

    phase_raw = emissions.get("phase_sc")
    if phase_raw is not None:
        phase_arr = np.asarray(phase_raw)
        if phase_arr.ndim != 2 or phase_arr.shape != (n_frames, 2):
            raise ValueError(f"phase_sc expected shape ({n_frames}, 2), got {phase_arr.shape}")
        phase_raw = phase_arr

    subbeat_raw = emissions.get("subbeat_probs")
    if subbeat_raw is not None:
        subbeat_arr = np.asarray(subbeat_raw)
        if subbeat_arr.ndim != 1 or subbeat_arr.shape != (n_frames,):
            raise ValueError(f"subbeat_probs expected shape ({n_frames},), got {subbeat_arr.shape}")
        subbeat_raw = subbeat_arr

    max_delta = max(1, min(NUM_IBI_BINS - 1, int(config.max_ibi_delta_bins)))

    has_non_unit_tempo_lock = any(abs(sc - 1.0) > 1e-6 for _, _, sc in tempo_scale_locks)
    needs_v4_next = bool(
        config.duration_normalize
        or config.missed_beat_weight > 0.0
        or config.anchor_tempo
        or has_non_unit_tempo_lock
    )
    needs_v6 = bool(
        config.enable_local_rubato_gate
        or config.enable_fermata_gate
        or config.enable_tail_stop
    )
    if (
        use_rust
        and _reconcile_dp_rust is not None
        and (not needs_v4_next or _rust_supports_v4_next)
        and (not needs_v6 or _rust_supports_v6)
    ):
        extra_kwargs = {}
        if _rust_supports_v4_next:
            extra_kwargs.update(
                {
                    "duration_normalize": config.duration_normalize,
                    "missed_beat_weight": config.missed_beat_weight,
                    "anchor_tempo": config.anchor_tempo,
                    "anchor_max_drift_bins": max(0, int(config.anchor_max_drift_bins)),
                    "anchor_barline_drift_bins": max(0, int(config.anchor_barline_drift_bins)),
                }
            )
        if _rust_supports_v6:
            extra_kwargs.update(
                {
                    "enable_local_rubato_gate": bool(config.enable_local_rubato_gate),
                    "flex_max_ibi_delta_bins": max(1, min(NUM_IBI_BINS - 1, int(config.flex_max_ibi_delta_bins))),
                    "flex_rubato_extra_cost": float(config.flex_rubato_extra_cost),
                    "flex_huber_weight": float(config.flex_huber_weight),
                    "flex_peak_thresh": float(config.flex_peak_thresh),
                    "flex_enter_thresh": float(config.flex_enter_thresh),
                    "flex_exit_thresh": float(config.flex_exit_thresh),
                    "enable_fermata_gate": bool(config.enable_fermata_gate),
                    "fermata_max_interior_peak": float(config.fermata_max_interior_peak),
                    "fermata_max_interior_density": float(config.fermata_max_interior_density),
                    "fermata_min_dest_ev_lo": float(config.fermata_min_dest_ev_lo),
                    "fermata_min_dest_ibi_mass": float(config.fermata_min_dest_ibi_mass),
                    "enable_tail_stop": bool(config.enable_tail_stop),
                    "tail_stop_silent_mass": float(config.tail_stop_silent_mass),
                    "tail_stop_bonus_per_sec": float(config.tail_stop_bonus_per_sec),
                    "tail_stop_miss_weight": float(config.tail_stop_miss_weight),
                }
            )
        beats_sec, downbeat_indices, bar_groupings, beat_confs, best_end_sc, num_c = _reconcile_dp_rust(
            np.ascontiguousarray(emissions["event_probs"]),
            np.ascontiguousarray(emissions["ibi_probs"]),
            np.ascontiguousarray(emissions["subframe"]),
            np.ascontiguousarray(emissions["grouping_logits"]),
            np.ascontiguousarray(emissions["ts_change_probs"]),
            list(locked_db_frames.keys()),
            list(locked_db_frames.values()),
            list(locked_beat_frames.keys()),
            list(locked_beat_frames.values()),
            grouping_locks,
            tempo_scale_locks,
            np.ascontiguousarray(ibi_prior) if ibi_prior is not None else None,
            np.ascontiguousarray(phase_raw) if phase_raw is not None else None,
            np.ascontiguousarray(subbeat_raw) if subbeat_raw is not None else None,
            max_candidates_per_5min=config.max_candidates_per_5min,
            candidate_block_size=config.candidate_block_size,
            beam_width=config.beam_width,
            ibi_weight=config.ibi_weight,
            grouping_weight=config.grouping_weight,
            huber_weight=config.huber_weight,
            huber_delta_bins=config.huber_delta_bins,
            fermata_cost=config.fermata_cost,
            metre_change_cost=config.metre_change_cost,
            event_logodds_scale=config.event_logodds_scale,
            downbeat_bonus=config.downbeat_bonus,
            phase_weight=config.phase_weight,
            phase_resync_cost=config.phase_resync_cost,
            tempo_band_min_bin=tb_min,
            tempo_band_max_bin=tb_max,
            global_phase_align=config.global_phase_align,
            max_ibi_delta_bins=max_delta,
            rubato_extra_cost=config.rubato_extra_cost,
            subbeat_weight=config.subbeat_weight,
            **extra_kwargs,
        )
        if num_c < 2:
            return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])
        return _build_beat_grid_v2(
            beats_sec,
            downbeat_indices,
            bar_groupings,
            beat_confs,
            emissions["written_ts_logits"],
            locks,
            config,
            best_end_sc,
            num_c,
            n_frames=n_frames,
        )

    event_probs = np.clip(emissions["event_probs"].astype(np.float64), 1e-6, 1.0)
    ibi_probs = np.clip(emissions["ibi_probs"].astype(np.float64), 1e-6, 1.0)
    subframe = emissions["subframe"].astype(np.float64)
    grp_logits = emissions["grouping_logits"].astype(np.float64)
    wts_logits = emissions["written_ts_logits"].astype(np.float64)
    chg_probs = np.clip(emissions["ts_change_probs"].astype(np.float64), 1e-5, 1.0 - 1e-5)

    n_tok = len(grp_logits)
    if n_tok == 0:
        return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])
    tok_stride = _compute_tok_stride(n_frames, n_tok)
    beam_width = max(1, int(config.beam_width))
    has_tempo_band = tb_min > 0 or tb_max < NUM_IBI_BINS - 1

    # Normalized grouping log-probs at dynamic token rate + soft piece-level prior when unlocked
    grp_shift = grp_logits - np.max(grp_logits, axis=-1, keepdims=True)
    grp_lp = grp_shift - np.log(np.sum(np.exp(grp_shift), axis=-1, keepdims=True))
    mean_grp = np.mean(grp_lp, axis=0)
    if not grouping_locks:
        grp_p_shift = grp_lp + mean_grp[None, :]
        grp_p_shift = grp_p_shift - np.max(grp_p_shift, axis=-1, keepdims=True)
        grp_lp = grp_p_shift - np.log(np.sum(np.exp(grp_p_shift), axis=-1, keepdims=True))
    phase_sc = phase_raw.astype(np.float64) if phase_raw is not None else None
    subbeat = subbeat_raw.astype(np.float64) if subbeat_raw is not None else None
    use_subbeat = subbeat is not None and config.subbeat_weight > 0.0

    # Relative log-odds vs all-no-event baseline
    log_p0 = np.log(event_probs[:, 0])
    log_p1 = np.log(event_probs[:, 1])
    log_p2 = np.log(event_probs[:, 2])
    lo_beat = (log_p1 - log_p0) * config.event_logodds_scale
    lo_db = (log_p2 - log_p0) * config.event_logodds_scale + config.downbeat_bonus

    # IBI prior normalization (uniform if not supplied)
    if ibi_prior is None:
        log_ibi_ratio = np.log(ibi_probs) + math.log(NUM_IBI_BINS)
    else:
        pr = np.clip(np.asarray(ibi_prior, dtype=np.float64), 1e-5, 1.0)
        pr /= pr.sum()
        log_ibi_ratio = np.log(ibi_probs) - np.log(pr)[None, :]

    all_locked_frames = sorted(set(locked_db_frames.keys()) | set(locked_beat_frames.keys()))

    # Candidate thinning proportional to duration (default <= 4,000 per 5 min with 80 ms blocks)
    dur_min = max(0.5, (n_frames * FRAME_HOP_SEC) / 60.0)
    max_cands = max(300, int(round(config.max_candidates_per_5min * (dur_min / 5.0))))
    cand_frames, cand_times = _select_candidates(
        event_probs,
        subframe,
        max_candidates=max_cands,
        locked_frames=all_locked_frames,
        block_size=config.candidate_block_size,
    )
    # Enforce exact user sub-frame timestamps on locked candidates
    for ci, f in enumerate(cand_frames):
        fi = int(f)
        if fi in locked_db_frames:
            cand_times[ci] = locked_db_frames[fi]
        elif fi in locked_beat_frames:
            cand_times[ci] = locked_beat_frames[fi]

    num_c = len(cand_frames)
    if num_c < 2:
        return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])

    # Keep all 7 core repertoire groupings active (plus any extra user-locked groupings)
    active_groupings = list(DP_GROUPINGS)
    for _, _, lg in grouping_locks:
        if lg < NUM_PULSE_GROUPINGS and lg not in active_groupings:
            active_groupings.append(lg)

    # Precompute mandatory lock indices & candidate-indexed log-odds
    cand_is_locked_db = np.array([int(f) in locked_db_frames for f in cand_frames], dtype=bool)
    cand_is_locked_beat = np.array([int(f) in locked_beat_frames for f in cand_frames], dtype=bool)
    locked_cand_positions = [ci for ci in range(num_c) if cand_is_locked_db[ci] or cand_is_locked_beat[ci]]
    lo_beat_cand = [float(lo_beat[int(f)]) for f in cand_frames]
    lo_db_cand = [float(lo_db[int(f)]) for f in cand_frames]
    cand_p_ev = [float(event_probs[int(f), 1] + event_probs[int(f), 2]) for f in cand_frames]
    smooth_lut = [config.huber_weight * _huber(float(dk), config.huber_delta_bins) for dk in range(NUM_IBI_BINS)]
    cand_sb_end_pen = [0.0] * num_c
    if use_subbeat and subbeat is not None:
        for ci_sb, f_sb in enumerate(cand_frames):
            sb_v = min(1.0, max(0.0, float(subbeat[int(f_sb)])))
            p_b = min(1.0, max(0.0, cand_p_ev[ci_sb]))
            cand_sb_end_pen[ci_sb] = 0.5 * config.subbeat_weight * max(0.0, sb_v - p_b)
    cand_rubato_scale = [0.0] * num_c
    if config.rubato_extra_cost > 0.0 and max_delta > 3:
        for ci_r in range(num_c):
            p_b = min(1.0, max(0.0, cand_p_ev[ci_r]))
            cand_rubato_scale[ci_r] = config.rubato_extra_cost * (1.0 - p_b)

    use_missed_beat = config.missed_beat_weight > 0.0
    cs_miss = (
        _build_missed_beat_prefix(event_probs[:, 1] + event_probs[:, 2], subbeat)
        if use_missed_beat
        else np.zeros(1, dtype=np.float64)
    )
    anchor_max_drift = min(max_delta, max(0, int(config.anchor_max_drift_bins)))
    anchor_barline_drift = max(anchor_max_drift, min(max_delta, max(0, int(config.anchor_barline_drift_bins))))

    # v0.7.0 optional gated intervention precomputations (matching Rust core identically)
    flex_max_delta = (
        max(1, min(NUM_IBI_BINS - 1, int(config.flex_max_ibi_delta_bins)))
        if config.enable_local_rubato_gate
        else max_delta
    )
    union_max_delta = max(max_delta, flex_max_delta)
    flex_smooth_lut = (
        [float(config.flex_huber_weight) * _huber(float(dk), config.huber_delta_bins) for dk in range(NUM_IBI_BINS)]
        if config.enable_local_rubato_gate
        else []
    )
    flex_cand_rubato_scale: List[float] = []
    if config.enable_local_rubato_gate and float(config.flex_rubato_extra_cost) > 0.0 and flex_max_delta > 3:
        flex_cand_rubato_scale = [
            float(config.flex_rubato_extra_cost) * (1.0 - min(1.0, max(0.0, cand_p_ev[ci_r])))
            for ci_r in range(num_c)
        ]

    cand_is_flex: List[bool] = []
    cand_any_flex_reach: List[bool] = []
    if config.enable_local_rubato_gate:
        p_ev_arr = event_probs[:, 1] + event_probs[:, 2]
        flex_flags = _compute_local_flex_flags(p_ev_arr, ibi_probs, n_frames, config)
        cand_is_flex = [flex_flags[int(f)] for f in cand_frames]
        cand_any_flex_reach = [False] * num_c
        next_flex_f = -1
        for ci_rev in range(num_c - 1, -1, -1):
            f_rev = int(cand_frames[ci_rev])
            if cand_is_flex[ci_rev]:
                next_flex_f = f_rev
                cand_any_flex_reach[ci_rev] = True
            elif next_flex_f >= 0 and (next_flex_f - f_rev) <= MAX_IBI_FRAMES:
                cand_any_flex_reach[ci_rev] = True

    cs_ferm_high_peak: List[int] = []
    cs_ferm_active: List[int] = []
    if config.enable_fermata_gate:
        p_ev_arr = event_probs[:, 1] + event_probs[:, 2]
        cs_ferm_high_peak = [0] * (n_frames + 1)
        cs_ferm_active = [0] * (n_frames + 1)
        h_acc = 0
        a_acc = 0
        for f in range(n_frames):
            pv = float(p_ev_arr[f])
            if pv >= float(config.fermata_max_interior_peak):
                h_acc += 1
            if pv >= 0.25:
                a_acc += 1
            cs_ferm_high_peak[f + 1] = h_acc
            cs_ferm_active[f + 1] = a_acc

    def _fermata_pre_ok(f_s_in: int, f_t_in: int, cj_in: int) -> bool:
        if not config.enable_fermata_gate:
            return True
        if cand_is_locked_db[cj_in] or cand_is_locked_beat[cj_in]:
            return True
        if max(lo_beat_cand[cj_in], lo_db_cand[cj_in]) < float(config.fermata_min_dest_ev_lo):
            return False
        d_in = max(0, f_t_in - f_s_in)
        margin = min(4, d_in // 4)
        lo = f_s_in + margin
        hi = max(0, f_t_in - margin)
        if hi >= lo:
            if cs_ferm_high_peak[hi + 1] > cs_ferm_high_peak[lo]:
                return False
            n_int = float(hi - lo + 1)
            active_cnt = float(cs_ferm_active[hi + 1] - cs_ferm_active[lo])
            if (active_cnt / n_int) > float(config.fermata_max_interior_density):
                return False
        return True

    def _fermata_dest_ibi_ok(cj_in: int, k_f_st: int) -> bool:
        if not config.enable_fermata_gate:
            return True
        if cand_is_locked_db[cj_in] or cand_is_locked_beat[cj_in]:
            return True
        f_t_in = int(cand_frames[cj_in])
        t_sc_in = tempo_scale_at(f_t_in)
        if abs(t_sc_in - 1.0) > 1e-12 and t_sc_in > 0.0:
            sh = int(round(IBI_BINS_PER_OCTAVE * math.log2(t_sc_in)))
            k_center = max(0, min(NUM_IBI_BINS - 1, k_f_st + sh))
        else:
            k_center = k_f_st
        lo_b = max(0, k_center - 3)
        hi_b = min(NUM_IBI_BINS - 1, k_center + 3)
        mass = float(np.sum(ibi_probs[f_t_in, lo_b : hi_b + 1]))
        return mass >= float(config.fermata_min_dest_ibi_mass)

    cs_ev_excess: List[float] = []
    if config.enable_tail_stop:
        p_ev_arr = event_probs[:, 1] + event_probs[:, 2]
        cs_ev_excess = [0.0] * (n_frames + 1)
        ex_acc = 0.0
        for f in range(n_frames):
            ex_acc += max(0.0, float(p_ev_arr[f]) - 0.35)
            cs_ev_excess[f + 1] = ex_acc

    def allowed_groupings_at(frame_idx: int) -> List[int]:
        for lo_f, hi_f, g_id in grouping_locks:
            if lo_f <= frame_idx < hi_f:
                return [g_id]
        return active_groupings

    def tempo_scale_at(frame_idx: int) -> float:
        for lo_f, hi_f, sc in tempo_scale_locks:
            if lo_f <= frame_idx < hi_f:
                return sc
        return 1.0

    # DP state key: (coarse_bin k, grouping m, phase phi, fermata_flag)
    dp: List[Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]] = [
        {} for _ in range(num_c)
    ]

    # Nominal opening tempo bins from first 30 s IBI mass (respecting tempo-band constraints)
    init_window = min(n_frames, int(30.0 * FRAME_RATE_HZ))
    init_ibi = np.mean(ibi_probs[:init_window], axis=0)
    seed_k_lo, seed_k_hi = (tb_min, tb_max) if has_tempo_band else (0, NUM_IBI_BINS - 1)
    t_sc0 = tempo_scale_at(int(cand_frames[0]))
    seed_ibi_shift = (
        int(round(IBI_BINS_PER_OCTAVE * math.log2(t_sc0)))
        if (abs(t_sc0 - 1.0) > 1e-12 and t_sc0 > 0.0)
        else 0
    )

    def _init_ibi_phys(b: int) -> float:
        k_ibi = max(0, min(NUM_IBI_BINS - 1, b + seed_ibi_shift))
        return float(init_ibi[k_ibi])

    bin_order = sorted(range(seed_k_lo, seed_k_hi + 1), key=lambda b: (_init_ibi_phys(b), b))
    seed_bins = sorted(
        set(
            b
            for b in bin_order[-8:]
            if MIN_IBI_FRAMES <= int(round(float(IBI_BIN_CENTERS_SEC[b]) * FRAME_RATE_HZ)) <= MAX_IBI_FRAMES
        )
    )
    if not seed_bins:
        if has_tempo_band:
            mid = (seed_k_lo + seed_k_hi) // 2
            seed_bins = sorted({seed_k_lo, mid, seed_k_hi})
        else:
            seed_bins = [18, 24, 30]

    # Precompute coarse bin LUT for d in [0..MAX_IBI_FRAMES]
    coarse_bin_lut = [_frames_to_coarse_bin(d) for d in range(MAX_IBI_FRAMES + 1)]

    # Seed opening states across early candidates (within first 5.0 s, or up to first user lock)
    first_lock_ci = locked_cand_positions[0] if locked_cand_positions else num_c
    seed_end_frame = int(5.0 * FRAME_RATE_HZ)

    def seed_candidate(ci: int) -> None:
        f = int(cand_frames[ci])
        allowed_g = allowed_groupings_at(f)
        tok = min(n_tok - 1, f // tok_stride)
        t_sci = tempo_scale_at(f)
        seed_rebase = (
            int(round(IBI_BINS_PER_OCTAVE * math.log2(t_sc0 / t_sci)))
            if (abs(t_sci - t_sc0) > 1e-6 and t_sc0 > 0.0 and t_sci > 0.0)
            else 0
        )
        time_pen = 0.02 * (f / FRAME_RATE_HZ)
        for m in allowed_g:
            if m >= NUM_PULSE_GROUPINGS:
                continue
            bpb = PULSE_GROUPING_BEATS_PER_BAR[m]
            g_score = config.grouping_weight * float(grp_lp[tok, m])
            for phi in range(bpb):
                if cand_is_locked_db[ci] and phi != 0:
                    continue
                ev_sc = lo_db_cand[ci] if phi == 0 else lo_beat_cand[ci]
                base_sc = ev_sc + g_score - time_pen - cand_sb_end_pen[ci]
                for k_raw in seed_bins:
                    k = max(0, min(NUM_IBI_BINS - 1, k_raw + seed_rebase)) if seed_rebase != 0 else k_raw
                    st = (k, m, phi, 0)
                    prev = dp[ci].get(st)
                    if prev is None or base_sc > prev[0]:
                        dp[ci][st] = (base_sc, -1, None)

    for ci in range(num_c):
        if ci > first_lock_ci:
            break
        if int(cand_frames[ci]) > seed_end_frame:
            continue
        seed_candidate(ci)

    def _encode_st(st: Tuple[int, int, int, int]) -> int:
        k, m, phi, ff = st
        return ((k * NUM_PULSE_GROUPINGS + m) * 8 + phi) * 2 + ff

    # Diverse beam pruning preserving best state per tempo band (k // 6), per grouping (m),
    # AND all bar phases `phi` for top-2 leading groupings, bit-exact with Rust!
    def prune_beam(
        states: Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]
    ) -> Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]:
        if len(states) <= beam_width:
            return {st: states[st] for st in sorted(states.keys(), key=_encode_st)}
        by_band: Dict[int, Tuple[float, int, Tuple[int, int, int, int]]] = {}
        by_grp: Dict[int, Tuple[float, int, Tuple[int, int, int, int]]] = {}
        by_gp: Dict[Tuple[int, int], Tuple[float, int, Tuple[int, int, int, int]]] = {}
        for st, (sc, _, _) in states.items():
            band = st[0] // 6
            m_g = st[1]
            phi = st[2]
            enc = _encode_st(st)
            cur = by_band.get(band)
            if cur is None or sc > cur[0] or (sc == cur[0] and enc < cur[1]):
                by_band[band] = (sc, enc, st)
            if m_g < NUM_PULSE_GROUPINGS:
                cur_g = by_grp.get(m_g)
                if cur_g is None or sc > cur_g[0] or (sc == cur_g[0] and enc < cur_g[1]):
                    by_grp[m_g] = (sc, enc, st)
                gp_key = (m_g, phi & 7)
                cur_gp = by_gp.get(gp_key)
                if cur_gp is None or sc > cur_gp[0] or (sc == cur_gp[0] and enc < cur_gp[1]):
                    by_gp[gp_key] = (sc, enc, st)

        kept = set()
        # Pass 1: best per tempo band
        for _sc, _enc, st in sorted(by_band.values(), key=lambda x: (-x[0], x[1])):
            if len(kept) >= beam_width:
                break
            kept.add(st)

        # Pass 2: best per grouping
        grp_order = sorted(by_grp.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
        for _g, (_sc, _enc, st) in grp_order:
            if len(kept) >= beam_width:
                break
            kept.add(st)

        # Pass 3: reserve all bar phases `phi` for top-2 leading groupings
        if len(kept) < beam_width:
            phi_order: List[Tuple[float, int, Tuple[int, int, int, int]]] = []
            for g, _ in grp_order[:2]:
                bpb = PULSE_GROUPING_BEATS_PER_BAR[g]
                for phi in range(bpb):
                    entry = by_gp.get((g, phi))
                    if entry is not None and entry[2] not in kept:
                        phi_order.append(entry)
            phi_order.sort(key=lambda x: (-x[0], x[1]))
            for _sc, _enc, st in phi_order:
                if len(kept) >= beam_width:
                    break
                kept.add(st)

        # Pass 4: fill remaining slots by global rank
        if len(kept) < beam_width:
            ranked = sorted(states.items(), key=lambda kv: (-kv[1][0], _encode_st(kv[0])))
            for st, _ in ranked:
                if len(kept) >= beam_width:
                    break
                kept.add(st)
        return {st: states[st] for st in sorted(kept, key=_encode_st)}

    # Forward semi-Markov DP over candidate frames
    lock_ptr = 0
    for ci in range(num_c):
        if lock_ptr < len(locked_cand_positions) and locked_cand_positions[lock_ptr] < ci:
            lock_ptr += 1
        next_mandatory_ci = (
            locked_cand_positions[lock_ptr + 1]
            if (
                lock_ptr < len(locked_cand_positions)
                and locked_cand_positions[lock_ptr] == ci
                and lock_ptr + 1 < len(locked_cand_positions)
            )
            else (
                locked_cand_positions[lock_ptr]
                if lock_ptr < len(locked_cand_positions) and locked_cand_positions[lock_ptr] > ci
                else num_c
            )
        )

        # Mirror Rust: if first_lock_ci was beyond seed_end_frame, inject its seed right before pruning
        if ci == first_lock_ci and int(cand_frames[ci]) > seed_end_frame:
            seed_candidate(ci)

        states_ci = prune_beam(dp[ci])
        dp[ci] = states_ci
        if not states_ci:
            continue

        f_s = int(cand_frames[ci])
        t_scale = tempo_scale_at(f_s)
        is_unit_scale = abs(t_scale - 1.0) < 1e-12

        max_cj = min(num_c - 1, next_mandatory_ci)
        dest_by_bin: Dict[int, List[Tuple[float, int, int, float, float, float, float, float]]] = {}
        fermata_dests: List[Tuple[float, int, int, float]] = []

        cj = ci + 1
        while cj <= max_cj:
            f_t = int(cand_frames[cj])
            d = f_t - f_s
            if d > MAX_FERMATA_FRAMES:
                break
            if d >= MIN_IBI_FRAMES:
                suppress_miss = (not is_unit_scale) and t_scale < 0.75
                if use_missed_beat and not suppress_miss:
                    margin = min(3, d // 3)
                    lo_m = f_s + margin
                    hi_m = max(0, f_t - margin)
                    miss_pen = (
                        config.missed_beat_weight * float(cs_miss[hi_m + 1] - cs_miss[lo_m])
                        if hi_m >= lo_m
                        else 0.0
                    )
                else:
                    miss_pen = 0.0
                if d <= MAX_IBI_FRAMES:
                    raw_bin = coarse_bin_lut[d]
                    if has_tempo_band and (raw_bin < tb_min or raw_bin > tb_max):
                        cj += 1
                        continue
                    kp = raw_bin
                    kp_ibi = raw_bin if is_unit_scale else _frames_to_coarse_bin(int(round(d * t_scale)))
                    dur_scale = (float(d) * FRAME_HOP_SEC) if config.duration_normalize else 1.0
                    ev_max = max(lo_beat_cand[cj], lo_db_cand[cj])
                    ibi_sc = config.ibi_weight * float(log_ibi_ratio[f_t, kp_ibi]) * dur_scale
                    if phase_sc is not None and config.phase_weight > 0.0 and is_unit_scale:
                        f14 = f_s + d // 4
                        f12 = f_s + d // 2
                        f34 = f_s + (3 * d) // 4
                        interior = (
                            float(phase_sc[f14, 0]) - float(phase_sc[f12, 1]) - float(phase_sc[f34, 0])
                        ) / 3.0
                        cos_u = float(phase_sc[f_s, 1])
                        cos_v = float(phase_sc[f_t, 1])
                        cos_mid = float(phase_sc[f12, 1])
                        ep_mid = 0.5 * (cos_u + cos_v) - cos_mid
                        sub_pen = min(cos_u, cos_v, 0.0)
                        ph_term = config.phase_weight * (interior + 0.5 * ep_mid + 0.5 * sub_pen) * dur_scale
                    else:
                        ph_term = 0.0
                    if use_subbeat and subbeat is not None and is_unit_scale:
                        sb_mid_sim = min(1.0, max(0.0, float(subbeat[f_s + d // 2])))
                        sb_mid_cmp = 0.5 * (
                            min(1.0, max(0.0, float(subbeat[f_s + d // 3])))
                            + min(1.0, max(0.0, float(subbeat[f_s + (2 * d) // 3])))
                        )
                        end_pen = cand_sb_end_pen[cj]
                        sb_sim_term = config.subbeat_weight * sb_mid_sim * dur_scale - end_pen
                        sb_cmp_term = config.subbeat_weight * sb_mid_cmp * dur_scale - end_pen
                    else:
                        sb_sim_term = 0.0
                        sb_cmp_term = 0.0
                    rank_sc = ev_max + ibi_sc + ph_term + max(sb_sim_term, sb_cmp_term) - miss_pen
                    lst = dest_by_bin.setdefault(kp, [])
                    lst.append((rank_sc, cj, d, ibi_sc, ph_term, sb_sim_term, sb_cmp_term, miss_pen))
                else:
                    if _fermata_pre_ok(f_s, f_t, cj):
                        ev_max = max(lo_beat_cand[cj], lo_db_cand[cj]) - miss_pen
                        fermata_dests.append((ev_max, cj, d, miss_pen))
            cj += 1

        # Keep top-2 destinations per neighbor bin (plus always keep mandatory lock if in range)
        for kp, lst in dest_by_bin.items():
            if len(lst) > 2:
                lst.sort(key=lambda x: (-x[0], -x[1], -x[2]))
                top2 = lst[:2]
                if next_mandatory_ci <= max_cj:
                    for item in lst[2:]:
                        if item[1] == next_mandatory_ci:
                            top2.append(item)
                            break
                dest_by_bin[kp] = top2
        if len(fermata_dests) > 2:
            fermata_dests.sort(key=lambda x: (-x[0], -x[1], -x[2]))
            top_f = fermata_dests[:2]
            if next_mandatory_ci <= max_cj:
                for item in fermata_dests[2:]:
                    if item[1] == next_mandatory_ci:
                        top_f.append(item)
                        break
            fermata_dests = top_f

        use_step_flex = bool(config.enable_local_rubato_gate and cand_any_flex_reach[ci])
        step_max_delta = union_max_delta if use_step_flex else max_delta

        for st, (cur_sc, _, _) in states_ci.items():
            k, m, phi, fermata_flag = st
            bpb = PULSE_GROUPING_BEATS_PER_BAR[m]
            next_phi = (phi + 1) % bpb
            is_cmp_m = PULSE_GROUPING_IS_COMPOUND[m]

            # Normal transitions: k' in [k - step_max_delta, k + step_max_delta]
            for kp in range(max(0, k - step_max_delta), min(NUM_IBI_BINS, k + step_max_delta + 1)):
                dests = dest_by_bin.get(kp)
                if not dests:
                    continue
                dk = abs(kp - k)
                norm_sc = cur_sc - smooth_lut[dk]
                for _rank, cj_idx, d, ibi_sc, ph_term, sb_sim_term, sb_cmp_term, miss_pen in dests:
                    edge_is_flex = bool(use_step_flex and (cand_is_flex[ci] or cand_is_flex[cj_idx]))
                    if use_step_flex:
                        edge_max_delta = flex_max_delta if edge_is_flex else max_delta
                        if dk > edge_max_delta:
                            continue
                    edge_norm_sc = (cur_sc - flex_smooth_lut[dk]) if edge_is_flex else norm_sc
                    edge_rub_scale = (
                        (flex_cand_rubato_scale[cj_idx] if flex_cand_rubato_scale else 0.0)
                        if edge_is_flex
                        else cand_rubato_scale[cj_idx]
                    )
                    f_t = int(cand_frames[cj_idx])
                    t_scale_t = tempo_scale_at(f_t)
                    k_rebase_shift = (
                        int(round(IBI_BINS_PER_OCTAVE * math.log2(t_scale / t_scale_t)))
                        if (abs(t_scale_t - t_scale) > 1e-6 and t_scale > 0.0 and t_scale_t > 0.0)
                        else 0
                    )

                    def _rebase_k(k_in: int) -> int:
                        if k_rebase_shift == 0:
                            return k_in
                        return max(0, min(NUM_IBI_BINS - 1, k_in + k_rebase_shift))

                    kp_stored = _rebase_k(kp)
                    tok_t = min(n_tok - 1, f_t // tok_stride)
                    d_sec = float(d) * FRAME_HOP_SEC
                    ibi_plus_ph = ibi_sc + ph_term - miss_pen
                    d_sec_grp = config.grouping_weight * d_sec
                    rub_pen = edge_rub_scale * float(dk - 3) if dk > 3 else 0.0
                    sb_term = sb_cmp_term if is_cmp_m else sb_sim_term
                    base_sc = (edge_norm_sc - rub_pen) + ibi_plus_ph + sb_term

                    if config.anchor_tempo:
                        def _drift_for(max_step: int) -> Tuple[int, ...]:
                            if kp > k:
                                k_drifted = min(kp, k + max_step)
                            else:
                                k_drifted = max(kp, k - max_step)
                            k_d_st = _rebase_k(k_drifted)
                            k_h_st = _rebase_k(k)
                            return (k_d_st,) if k_d_st == k_h_st else (k_d_st, k_h_st)

                        kt_db = _drift_for(anchor_barline_drift)
                        is_cadence_non_db = (
                            fermata_flag != 0
                            or float(chg_probs[tok_t]) >= 0.20
                            or float(d) >= 1.25 * (float(IBI_BIN_CENTERS_SEC[k]) * FRAME_RATE_HZ)
                        )
                        kt_nb = kt_db if is_cadence_non_db else _drift_for(anchor_max_drift)
                    else:
                        kt_db = (kp_stored,)
                        kt_nb = (kp_stored,)

                    if next_phi == 0:
                        cand_ms = allowed_groupings_at(f_t)
                        base_db = base_sc + lo_db_cand[cj_idx]
                        for m_next in cand_ms:
                            if m_next >= NUM_PULSE_GROUPINGS:
                                continue
                            grp_term = float(grp_lp[tok_t, m_next]) * d_sec_grp
                            if m_next != m:
                                chg_p = float(chg_probs[tok_t])
                                chg_pen = config.metre_change_cost * (1.0 - 0.20 * chg_p)
                                if any(lo_f <= f_t < hi_f and lg == m_next for lo_f, hi_f, lg in grouping_locks):
                                    chg_pen = 0.0
                            else:
                                chg_pen = 0.0
                            new_sc = base_db + grp_term - chg_pen
                            for k_next in kt_db:
                                new_st = (k_next, m_next, 0, 0)
                                prev = dp[cj_idx].get(new_st)
                                if prev is None or new_sc > prev[0]:
                                    dp[cj_idx][new_st] = (new_sc, ci, st)
                    else:
                        if not cand_is_locked_db[cj_idx]:
                            grp_term = float(grp_lp[tok_t, m]) * d_sec_grp
                            new_sc = base_sc + lo_beat_cand[cj_idx] + grp_term
                            for k_next in kt_nb:
                                new_st = (k_next, m, next_phi, 0)
                                prev = dp[cj_idx].get(new_st)
                                if prev is None or new_sc > prev[0]:
                                    dp[cj_idx][new_st] = (new_sc, ci, st)
                        if phi >= 1 and config.phase_resync_cost < 1e8:
                            m_resync = m
                            for lo_f, hi_f, lg in grouping_locks:
                                if lo_f <= f_t < hi_f:
                                    m_resync = lg
                                    break
                            grp_term = float(grp_lp[tok_t, m_resync]) * d_sec_grp
                            new_sc = base_sc + lo_db_cand[cj_idx] + grp_term - config.phase_resync_cost
                            for k_next in kt_db:
                                new_st = (k_next, m_resync, 0, 0)
                                prev = dp[cj_idx].get(new_st)
                                if prev is None or new_sc > prev[0]:
                                    dp[cj_idx][new_st] = (new_sc, ci, st)

            # Non-consecutive fermata edges (1.25x..2.55x nominal IBI)
            if fermata_flag == 0:
                nom_d = float(IBI_BIN_CENTERS_SEC[k]) * FRAME_RATE_HZ
                d_lo = 1.25 * nom_d
                d_hi = 2.55 * nom_d
                for kp_f in range(min(NUM_IBI_BINS, k + 4), min(NUM_IBI_BINS, k + 18)):
                    f_dests_k = dest_by_bin.get(kp_f)
                    if not f_dests_k:
                        continue
                    for _rank, cj_idx, d, _ibis, _ph, _sbs, _sbc, miss_pen in f_dests_k:
                        if not (d_lo <= d <= d_hi):
                            continue
                        f_t = int(cand_frames[cj_idx])
                        if cand_is_locked_db[cj_idx] and next_phi != 0:
                            continue
                        t_scale_t = tempo_scale_at(f_t)
                        if abs(t_scale_t - t_scale) > 1e-6 and t_scale > 0.0 and t_scale_t > 0.0:
                            sh = int(round(IBI_BINS_PER_OCTAVE * math.log2(t_scale / t_scale_t)))
                            k_f_st = max(0, min(NUM_IBI_BINS - 1, k + sh))
                        else:
                            k_f_st = k
                        if config.enable_fermata_gate and not (
                            _fermata_pre_ok(f_s, f_t, cj_idx) and _fermata_dest_ibi_ok(cj_idx, k_f_st)
                        ):
                            continue
                        m_next_f = m
                        if next_phi == 0 and grouping_locks:
                            for lo_f, hi_f, lg in grouping_locks:
                                if lo_f <= f_t < hi_f:
                                    m_next_f = lg
                                    break
                        ev_term = lo_db_cand[cj_idx] if next_phi == 0 else lo_beat_cand[cj_idx]
                        new_sc = (cur_sc + ev_term) - config.fermata_cost - miss_pen
                        new_st = (k_f_st, m_next_f, next_phi, 1)
                        prev = dp[cj_idx].get(new_st)
                        if prev is None or new_sc > prev[0]:
                            dp[cj_idx][new_st] = (new_sc, ci, st)
                for _ev_m, cj_idx, d, miss_pen in fermata_dests:
                    if not (d_lo <= d <= d_hi):
                        continue
                    f_t = int(cand_frames[cj_idx])
                    if cand_is_locked_db[cj_idx] and next_phi != 0:
                        continue
                    t_scale_t = tempo_scale_at(f_t)
                    if abs(t_scale_t - t_scale) > 1e-6 and t_scale > 0.0 and t_scale_t > 0.0:
                        sh = int(round(IBI_BINS_PER_OCTAVE * math.log2(t_scale / t_scale_t)))
                        k_f_st = max(0, min(NUM_IBI_BINS - 1, k + sh))
                    else:
                        k_f_st = k
                    if config.enable_fermata_gate and not (
                        _fermata_pre_ok(f_s, f_t, cj_idx) and _fermata_dest_ibi_ok(cj_idx, k_f_st)
                    ):
                        continue
                    m_next_f = m
                    if next_phi == 0 and grouping_locks:
                        for lo_f, hi_f, lg in grouping_locks:
                            if lo_f <= f_t < hi_f:
                                m_next_f = lg
                                break
                    ev_term = lo_db_cand[cj_idx] if next_phi == 0 else lo_beat_cand[cj_idx]
                    new_sc = (cur_sc + ev_term) - config.fermata_cost - miss_pen
                    new_st = (k_f_st, m_next_f, next_phi, 1)
                    prev = dp[cj_idx].get(new_st)
                    if prev is None or new_sc > prev[0]:
                        dp[cj_idx][new_st] = (new_sc, ci, st)

    # Pick best terminal state across trailing candidates (must be >= last user lock!)
    last_lock_ci = locked_cand_positions[-1] if locked_cand_positions else 0
    end_min_frame = max(0, n_frames - int((10.0 if config.enable_tail_stop else 4.0) * FRAME_RATE_HZ))
    best_end_sc = -1e18
    best_end_ci = -1
    best_end_st = None

    for ci in range(num_c - 1, last_lock_ci - 1, -1):
        f_s_end = int(cand_frames[ci])
        if config.enable_tail_stop:
            f_after = min(n_frames, f_s_end + 4)
            rem_excess = cs_ev_excess[n_frames] - cs_ev_excess[f_after]
        else:
            rem_excess = 0.0
        if (
            f_s_end < end_min_frame
            and ci > last_lock_ci
            and best_end_ci >= 0
            and (not config.enable_tail_stop or rem_excess > float(config.tail_stop_silent_mass))
        ):
            break
        if config.enable_tail_stop:
            rem_sec = float(n_frames - f_s_end) / FRAME_RATE_HZ
            if rem_excess <= float(config.tail_stop_silent_mass):
                tail_term = float(config.tail_stop_bonus_per_sec) * rem_sec
            else:
                tail_term = -float(config.tail_stop_miss_weight) * (
                    rem_excess - float(config.tail_stop_silent_mass)
                )
        else:
            tail_term = -0.02 * ((n_frames - f_s_end) / FRAME_RATE_HZ)
        for st, (sc, _, _) in dp[ci].items():
            tot = sc + tail_term
            if tot > best_end_sc:
                best_end_sc = tot
                best_end_ci = ci
                best_end_st = st

    if best_end_ci < 0 or best_end_st is None:
        raise ValueError("Infeasible user override locks: no valid beat path satisfies all locks.")

    # Backtrack optimal path
    path: List[Tuple[int, Tuple[int, int, int, int]]] = []
    cur_ci = best_end_ci
    cur_st: Optional[Tuple[int, int, int, int]] = best_end_st
    while cur_ci >= 0 and cur_st is not None:
        path.append((cur_ci, cur_st))
        _, prev_ci, prev_st = dp[cur_ci][cur_st]
        cur_ci = prev_ci
        cur_st = prev_st
    path.reverse()

    path_ci = [ci for ci, _ in path]
    path_m = [int(st[1]) for _, st in path]
    path_phi = [int(st[2]) for _, st in path]

    # Post-DP exact `bpb`-state global bar-phase alignment pass
    if config.global_phase_align and len(path_ci) >= 2:
        aligned_res = _align_global_bar_phase(
            path_ci,
            path_m,
            path_phi,
            lo_beat_cand,
            lo_db_cand,
            cand_is_locked_db,
            config.phase_resync_cost,
        )
        if aligned_res is not None:
            path_phi, delta_sc = aligned_res
            best_end_sc += delta_sc

    beats_sec: List[float] = []
    downbeat_indices: List[int] = []
    bar_groupings: List[int] = []
    beat_confs: List[float] = []

    for b_idx, ci in enumerate(path_ci):
        f = int(cand_frames[ci])
        beats_sec.append(float(cand_times[ci]))
        beat_confs.append(float(event_probs[f, 1] + event_probs[f, 2]))
        if path_phi[b_idx] == 0:
            downbeat_indices.append(b_idx)
            bar_groupings.append(path_m[b_idx])

    if not downbeat_indices and beats_sec:
        downbeat_indices = [0]
        bar_groupings = [path_m[0]]

    return _build_beat_grid_v2(
        beats_sec,
        downbeat_indices,
        bar_groupings,
        beat_confs,
        wts_logits,
        locks,
        config,
        best_end_sc,
        num_c,
        n_frames=n_frames,
    )


def score_beatgrid_under_emissions(
    grid: BeatGridV2,
    emissions: Dict[str, np.ndarray],
    config: ReconcilerConfig = ReconcilerConfig(),
    *,
    ibi_prior: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Evaluate ANY `BeatGridV2` under the exact unconstrained DP + written-TS objective.

    Makes scores directly comparable across hypotheses generated with different tempo-band,
    grouping, or written-TS constraints (fixing the mixed-objective comparison bug in top-K
    reranking).

    Returns:
        `(comparable_dp_score, comparable_dp_score_per_beat)`.
    """
    n_beats = len(grid.beats_sec)
    event_probs_raw = emissions.get("event_probs")
    if n_beats == 0 or event_probs_raw is None or len(event_probs_raw) < 20:
        return 0.0, 0.0

    event_probs = np.clip(np.asarray(event_probs_raw, dtype=np.float64), 1e-6, 1.0)
    ibi_probs = np.clip(np.asarray(emissions["ibi_probs"], dtype=np.float64), 1e-6, 1.0)
    grp_logits = np.asarray(emissions["grouping_logits"], dtype=np.float64)
    chg_probs = np.clip(np.asarray(emissions["ts_change_probs"], dtype=np.float64), 1e-5, 1.0 - 1e-5)

    n_frames = len(event_probs)
    n_tok = len(grp_logits)
    if n_tok == 0:
        return 0.0, 0.0
    tok_stride = _compute_tok_stride(n_frames, n_tok)

    # Unconstrained grouping log-probs with soft piece-level prior (matches unconstrained DP)
    grp_shift = grp_logits - np.max(grp_logits, axis=-1, keepdims=True)
    grp_lp = grp_shift - np.log(np.sum(np.exp(grp_shift), axis=-1, keepdims=True))
    mean_grp = np.mean(grp_lp, axis=0)
    grp_p_shift = grp_lp + mean_grp[None, :]
    grp_p_shift = grp_p_shift - np.max(grp_p_shift, axis=-1, keepdims=True)
    grp_lp = grp_p_shift - np.log(np.sum(np.exp(grp_p_shift), axis=-1, keepdims=True))

    # Relative event log-odds
    log_p0 = np.log(event_probs[:, 0])
    log_p1 = np.log(event_probs[:, 1])
    log_p2 = np.log(event_probs[:, 2])
    lo_beat = (log_p1 - log_p0) * config.event_logodds_scale
    lo_db = (log_p2 - log_p0) * config.event_logodds_scale + config.downbeat_bonus
    p_ev_all = np.clip(event_probs[:, 1] + event_probs[:, 2], 0.0, 1.0)

    # IBI prior normalization
    if ibi_prior is None:
        log_ibi_ratio = np.log(ibi_probs) + math.log(NUM_IBI_BINS)
    else:
        pr = np.clip(np.asarray(ibi_prior, dtype=np.float64), 1e-5, 1.0)
        pr /= pr.sum()
        log_ibi_ratio = np.log(ibi_probs) - np.log(pr)[None, :]

    phase_raw = emissions.get("phase_sc")
    phase_sc: Optional[np.ndarray] = None
    if phase_raw is not None and config.phase_weight > 0.0:
        ph_arr = np.asarray(phase_raw, dtype=np.float64)
        if ph_arr.ndim == 2 and ph_arr.shape == (n_frames, 2):
            phase_sc = ph_arr

    subbeat_raw = emissions.get("subbeat_probs")
    subbeat: Optional[np.ndarray] = None
    if subbeat_raw is not None and config.subbeat_weight > 0.0:
        sb_arr = np.asarray(subbeat_raw, dtype=np.float64)
        if sb_arr.ndim == 1 and sb_arr.shape == (n_frames,):
            subbeat = np.clip(sb_arr, 0.0, 1.0)

    max_delta = max(1, min(NUM_IBI_BINS - 1, int(config.max_ibi_delta_bins)))
    db_set = set(int(i) for i in grid.downbeat_indices)
    first_db = int(grid.downbeat_indices[0]) if grid.downbeat_indices else 0

    beat_frames = [
        max(0, min(n_frames - 1, int(round(float(t) * FRAME_RATE_HZ))))
        for t in grid.beats_sec
    ]
    beat_grps = [
        min(NUM_PULSE_GROUPINGS - 1, max(0, int(grid.segment_at_beat(b).pulse_grouping_id)))
        for b in range(n_beats)
    ]

    use_missed_beat = config.missed_beat_weight > 0.0
    cs_miss = (
        _build_missed_beat_prefix(event_probs[:, 1] + event_probs[:, 2], subbeat)
        if use_missed_beat
        else np.zeros((1,), dtype=np.float64)
    )

    def _sb_end_pen(f_idx: int) -> float:
        if subbeat is None:
            return 0.0
        return 0.5 * config.subbeat_weight * max(0.0, float(subbeat[f_idx]) - float(p_ev_all[f_idx]))

    # Opening seed score at beat 0
    f0 = beat_frames[0]
    m0 = beat_grps[0]
    tok0 = min(n_tok - 1, f0 // tok_stride)
    ev0 = float(lo_db[f0]) if (0 in db_set) else float(lo_beat[f0])
    seed_sc = ev0 + config.grouping_weight * float(grp_lp[tok0, m0]) - 0.02 * (f0 / FRAME_RATE_HZ) - _sb_end_pen(f0)

    # Fixed-beat DP over `(k_state, fermata_flag)` so anchor-tempo & fermata transitions score consistently
    anchor_max_drift = min(max_delta, max(0, int(config.anchor_max_drift_bins)))
    anchor_barline_drift = max(anchor_max_drift, min(max_delta, max(0, int(config.anchor_barline_drift_bins))))

    flex_max_delta = (
        max(1, min(NUM_IBI_BINS - 1, int(config.flex_max_ibi_delta_bins)))
        if config.enable_local_rubato_gate
        else max_delta
    )
    flex_flags = (
        _compute_local_flex_flags(p_ev_all, ibi_probs, n_frames, config)
        if config.enable_local_rubato_gate
        else []
    )
    flex_smooth_lut = (
        [float(config.flex_huber_weight) * _huber(float(dk), config.huber_delta_bins) for dk in range(NUM_IBI_BINS)]
        if config.enable_local_rubato_gate
        else []
    )
    cs_ev_excess: List[float] = []
    if config.enable_tail_stop:
        cs_ev_excess = [0.0] * (n_frames + 1)
        ex_acc = 0.0
        for f in range(n_frames):
            ex_acc += max(0.0, float(p_ev_all[f]) - 0.35)
            cs_ev_excess[f + 1] = ex_acc
    cs_ferm_high_peak_sg: List[int] = []
    cs_ferm_active_sg: List[int] = []
    locked_frames_sg: set[int] = set()
    tempo_scale_locks_sg: List[Tuple[int, int, float]] = []
    if config.enable_fermata_gate:
        cs_ferm_high_peak_sg = [0] * (n_frames + 1)
        cs_ferm_active_sg = [0] * (n_frames + 1)
        h_acc_sg = 0
        a_acc_sg = 0
        for f in range(n_frames):
            pv = float(p_ev_all[f])
            if pv >= float(config.fermata_max_interior_peak):
                h_acc_sg += 1
            if pv >= 0.25:
                a_acc_sg += 1
            cs_ferm_high_peak_sg[f + 1] = h_acc_sg
            cs_ferm_active_sg[f + 1] = a_acc_sg
        for lk in getattr(grid, "locks", ()) or ():
            if lk.kind in ("beat", "downbeat") and math.isfinite(lk.time_sec):
                locked_frames_sg.add(max(0, min(n_frames - 1, int(round(float(lk.time_sec) * FRAME_RATE_HZ)))))
            elif lk.kind == "tempo_scale" and lk.value is not None and math.isfinite(lk.time_sec):
                lo_f = max(0, int(round(float(lk.time_sec) * FRAME_RATE_HZ)))
                hi_f = (
                    max(lo_f + 1, int(round(float(lk.end_time_sec) * FRAME_RATE_HZ)))
                    if (lk.end_time_sec is not None and math.isfinite(lk.end_time_sec))
                    else n_frames
                )
                tempo_scale_locks_sg.append((lo_f, hi_f, float(lk.value)))

    def _fermata_allowed_sg(f_s_in: int, f_t_in: int, k_f_st: int) -> bool:
        if not config.enable_fermata_gate:
            return True
        if f_t_in in locked_frames_sg:
            return True
        if max(float(lo_beat[f_t_in]), float(lo_db[f_t_in])) < float(config.fermata_min_dest_ev_lo):
            return False
        d_in = max(0, f_t_in - f_s_in)
        margin = min(4, d_in // 4)
        lo_i = f_s_in + margin
        hi_i = max(0, f_t_in - margin)
        if hi_i >= lo_i:
            if cs_ferm_high_peak_sg[hi_i + 1] > cs_ferm_high_peak_sg[lo_i]:
                return False
            n_int = float(hi_i - lo_i + 1)
            active_cnt = float(cs_ferm_active_sg[hi_i + 1] - cs_ferm_active_sg[lo_i])
            if (active_cnt / n_int) > float(config.fermata_max_interior_density):
                return False
        t_sc_in = 1.0
        for lo_f, hi_f, sc_v in tempo_scale_locks_sg:
            if lo_f <= f_t_in < hi_f:
                t_sc_in = sc_v
                break
        if abs(t_sc_in - 1.0) > 1e-12 and t_sc_in > 0.0:
            sh = int(round(IBI_BINS_PER_OCTAVE * math.log2(t_sc_in)))
            k_center = max(0, min(NUM_IBI_BINS - 1, k_f_st + sh))
        else:
            k_center = k_f_st
        lo_b = max(0, k_center - 3)
        hi_b = min(NUM_IBI_BINS - 1, k_center + 3)
        return float(np.sum(ibi_probs[f_t_in, lo_b : hi_b + 1])) >= float(config.fermata_min_dest_ibi_mass)

    smooth_lut = [config.huber_weight * _huber(float(dk), config.huber_delta_bins) for dk in range(NUM_IBI_BINS)]
    d0 = max(1, beat_frames[1] - beat_frames[0]) if n_beats >= 2 else 25
    k_init = _frames_to_coarse_bin(min(d0, MAX_IBI_FRAMES))
    dp_st: Dict[Tuple[int, int], float] = {(k_init, 0): seed_sc}
    if config.anchor_tempo:
        for k_s in range(max(0, k_init - max_delta), min(NUM_IBI_BINS, k_init + max_delta + 1)):
            dp_st[(k_s, 0)] = seed_sc

    prev_db_idx = 0 if (0 in db_set) else -1

    for b in range(1, n_beats):
        f_s = beat_frames[b - 1]
        f_t = beat_frames[b]
        d = f_t - f_s
        m_prev = beat_grps[b - 1]
        m_cur = beat_grps[b]
        is_db = b in db_set
        tok_t = min(n_tok - 1, f_t // tok_stride)
        ev_term = float(lo_db[f_t]) if is_db else float(lo_beat[f_t])
        d_eff = max(1, d)
        kp = _frames_to_coarse_bin(min(d_eff, MAX_IBI_FRAMES))

        # Exact bar-length check using downbeat-index difference (no off-by-one on opening bar!)
        bar_len = (b - prev_db_idx) if prev_db_idx >= 0 else -1
        is_resync = bool(
            is_db and prev_db_idx >= 0 and bar_len != PULSE_GROUPING_BEATS_PER_BAR[m_prev]
        )
        bar_pen = 0.0
        if is_db:
            if m_cur != m_prev:
                chg_p = float(chg_probs[tok_t])
                bar_pen += config.metre_change_cost * (1.0 - 0.20 * chg_p)
            if is_resync:
                bar_pen += config.phase_resync_cost if config.phase_resync_cost < 1e8 else 9.0
            prev_db_idx = b

        if use_missed_beat and d > 0:
            margin = min(3, d // 3)
            lo_m = min(n_frames, max(0, f_s + margin))
            hi_m = min(n_frames - 1, max(0, f_t - margin))
            miss_pen = (
                config.missed_beat_weight * float(cs_miss[hi_m + 1] - cs_miss[lo_m])
                if hi_m >= lo_m
                else 0.0
            )
        else:
            miss_pen = 0.0

        d_clamp = min(d_eff, MAX_IBI_FRAMES)
        dur_scale = (float(d_clamp) * FRAME_HOP_SEC) if config.duration_normalize else 1.0
        ibi_term = config.ibi_weight * float(log_ibi_ratio[f_t, kp]) * dur_scale
        grp_term = config.grouping_weight * float(grp_lp[tok_t, m_cur]) * (float(d_clamp) * FRAME_HOP_SEC)
        if phase_sc is not None and d_clamp > 0:
            f14 = min(n_frames - 1, f_s + d_clamp // 4)
            f12 = min(n_frames - 1, f_s + d_clamp // 2)
            f34 = min(n_frames - 1, f_s + (3 * d_clamp) // 4)
            interior = (
                float(phase_sc[f14, 0]) - float(phase_sc[f12, 1]) - float(phase_sc[f34, 0])
            ) / 3.0
            cos_u = float(phase_sc[f_s, 1])
            cos_v = float(phase_sc[f_t, 1])
            cos_mid = float(phase_sc[f12, 1])
            ep_mid = 0.5 * (cos_u + cos_v) - cos_mid
            sub_pen = min(cos_u, cos_v, 0.0)
            ph_term = config.phase_weight * (interior + 0.5 * ep_mid + 0.5 * sub_pen) * dur_scale
        else:
            ph_term = 0.0
        if subbeat is not None and d_clamp > 0:
            if PULSE_GROUPING_IS_COMPOUND[m_prev]:
                f13 = min(n_frames - 1, f_s + d_clamp // 3)
                f23 = min(n_frames - 1, f_s + (2 * d_clamp) // 3)
                sb_mid = 0.5 * (float(subbeat[f13]) + float(subbeat[f23]))
            else:
                f12 = min(n_frames - 1, f_s + d_clamp // 2)
                sb_mid = float(subbeat[f12])
            sb_term = config.subbeat_weight * sb_mid * dur_scale - _sb_end_pen(f_t)
        else:
            sb_term = 0.0

        edge_emit_base = ev_term + ibi_term + grp_term + ph_term + sb_term - miss_pen - bar_pen
        ferm_emit = ev_term - config.fermata_cost - miss_pen - bar_pen
        edge_is_flex = bool(config.enable_local_rubato_gate and (flex_flags[f_s] or flex_flags[f_t]))
        edge_max_delta = flex_max_delta if edge_is_flex else max_delta
        edge_smooth_lut = flex_smooth_lut if edge_is_flex else smooth_lut
        rub_scale_t = (
            (float(config.flex_rubato_extra_cost) * (1.0 - float(p_ev_all[f_t])) if float(config.flex_rubato_extra_cost) > 0.0 else 0.0)
            if edge_is_flex
            else (config.rubato_extra_cost * (1.0 - float(p_ev_all[f_t])) if config.rubato_extra_cost > 0.0 else 0.0)
        )
        in_norm_range = MIN_IBI_FRAMES <= d <= MAX_IBI_FRAMES
        in_ferm_range = (not is_resync) and (MIN_IBI_FRAMES <= d <= MAX_FERMATA_FRAMES)
        chg_p_t = float(chg_probs[tok_t])

        next_dp: Dict[Tuple[int, int], float] = {}
        for (k_prev, ff_prev), cur_sc in dp_st.items():
            dk = abs(kp - k_prev)
            if in_norm_range and dk <= edge_max_delta:
                rub_pen = rub_scale_t * float(dk - 3) if dk > 3 else 0.0
                n_sc = cur_sc + edge_emit_base - edge_smooth_lut[dk] - rub_pen
                if config.anchor_tempo:
                    is_cad = (
                        is_db
                        or ff_prev != 0
                        or chg_p_t >= 0.20
                        or float(d) >= 1.25 * (float(IBI_BIN_CENTERS_SEC[k_prev]) * FRAME_RATE_HZ)
                    )
                    m_step = anchor_barline_drift if is_cad else anchor_max_drift
                    k_dr = min(kp, k_prev + m_step) if kp > k_prev else max(kp, k_prev - m_step)
                    for k_nxt in ((k_dr,) if k_dr == k_prev else (k_dr, k_prev)):
                        prev_v = next_dp.get((k_nxt, 0))
                        if prev_v is None or n_sc > prev_v:
                            next_dp[(k_nxt, 0)] = n_sc
                else:
                    prev_v = next_dp.get((kp, 0))
                    if prev_v is None or n_sc > prev_v:
                        next_dp[(kp, 0)] = n_sc

            if ff_prev == 0 and in_ferm_range:
                nom_d = float(IBI_BIN_CENTERS_SEC[k_prev]) * FRAME_RATE_HZ
                if 1.25 * nom_d <= d <= 2.55 * nom_d and _fermata_allowed_sg(f_s, f_t, k_prev):
                    f_sc = cur_sc + ferm_emit
                    prev_v = next_dp.get((k_prev, 1))
                    if prev_v is None or f_sc > prev_v:
                        next_dp[(k_prev, 1)] = f_sc

        if not next_dp:
            # Smooth out-of-band fallback (never returns -inf for perturbed / external grids)
            disallowed_ferm_pen = config.fermata_cost if (config.enable_fermata_gate and in_ferm_range) else 0.0
            best_sc_fb = -1e18
            for (k_prev, _ff_prev), cur_sc in dp_st.items():
                dk = abs(kp - k_prev)
                rub_pen = rub_scale_t * float(dk - 3) if dk > 3 else 0.0
                cand_fb = cur_sc + edge_emit_base - edge_smooth_lut[dk] - rub_pen - disallowed_ferm_pen
                if cand_fb > best_sc_fb:
                    best_sc_fb = cand_fb
            next_dp[(kp, 0)] = best_sc_fb
        dp_st = next_dp

    total = max(dp_st.values()) if dp_st else seed_sc

    # Tail stop or legacy tail penalty
    if config.enable_tail_stop:
        f_end_last = beat_frames[-1]
        f_after = min(n_frames, f_end_last + 4)
        rem_excess = cs_ev_excess[n_frames] - cs_ev_excess[f_after]
        rem_sec = float(n_frames - f_end_last) / FRAME_RATE_HZ
        if rem_excess <= float(config.tail_stop_silent_mass):
            total += float(config.tail_stop_bonus_per_sec) * rem_sec
        else:
            total -= float(config.tail_stop_miss_weight) * (rem_excess - float(config.tail_stop_silent_mass))
    else:
        total -= 0.02 * ((n_frames - beat_frames[-1]) / FRAME_RATE_HZ)

    # Bar-level written-TS emission score (matches `_resolve_written_ts_per_segment`)
    wts_raw = emissions.get("written_ts_logits")
    if wts_raw is not None and grid.downbeat_indices:
        wts = np.asarray(wts_raw, dtype=np.float64)
        if wts.ndim == 2 and len(wts) > 0:
            wts_shift = wts - np.max(wts, axis=-1, keepdims=True)
            wts_lp = wts_shift - np.log(np.sum(np.exp(wts_shift), axis=-1, keepdims=True))
            n_wts_tok = len(wts_lp)
            n_wts_cls = wts_lp.shape[-1]
            wts_stride = _compute_tok_stride(n_frames, n_wts_tok)
            num_bars = len(grid.downbeat_indices)
            prev_bar_g: Optional[int] = None
            prev_bar_w: Optional[int] = None
            for bi in range(num_bars):
                db_b = int(grid.downbeat_indices[bi])
                if db_b < 0 or db_b >= n_beats:
                    continue
                tb_s = float(grid.beats_sec[db_b])
                tb_e = (
                    float(grid.beats_sec[grid.downbeat_indices[bi + 1]])
                    if (bi + 1 < num_bars and grid.downbeat_indices[bi + 1] < n_beats)
                    else (float(grid.beats_sec[-1]) + 0.5)
                )
                t_lo = max(0, min(n_wts_tok - 1, int(round(tb_s * FRAME_RATE_HZ / wts_stride))))
                t_hi = max(t_lo + 1, min(n_wts_tok, int(round(tb_e * FRAME_RATE_HZ / wts_stride))))
                seg = grid.segment_at_beat(db_b)
                g_id = int(seg.pulse_grouping_id)
                w_id = int(seg.written_ts_id)
                if 0 <= w_id < n_wts_cls:
                    total += float(np.mean(wts_lp[t_lo:t_hi, w_id]))
                if prev_bar_g is not None and prev_bar_g == g_id and prev_bar_w is not None and prev_bar_w != w_id:
                    total -= config.written_ts_change_cost
                prev_bar_g = g_id
                prev_bar_w = w_id

    return float(total), float(total / max(1, n_beats))


def _dominant_segment(grid: BeatGridV2) -> MetreSegment:
    if not grid.metre_segments:
        return MetreSegment(0, 1, 2, 0, 1.0)
    return max(grid.metre_segments, key=lambda seg: max(1, seg.end_bar - seg.start_bar))


def _downbeat_overlap_ratio(a: Sequence[float], b: Sequence[float], tol_sec: float = 0.06) -> float:
    if not a or not b:
        return 0.0
    arr_b = np.asarray(b, dtype=np.float64)
    hits = 0
    for t in a:
        idx = int(np.searchsorted(arr_b, t))
        d = 1e9
        if idx < len(arr_b):
            d = min(d, abs(float(arr_b[idx]) - t))
        if idx > 0:
            d = min(d, abs(float(arr_b[idx - 1]) - t))
        if d <= tol_sec:
            hits += 1
    return float(hits) / float(max(len(a), len(b)))


def _point_recall(src: Sequence[float], dst: Sequence[float], tol_sec: float = 0.06) -> float:
    if not src or not dst:
        return 0.0
    arr_dst = np.asarray(dst, dtype=np.float64)
    hits = 0
    for t in src:
        idx = int(np.searchsorted(arr_dst, t))
        d = 1e9
        if idx < len(arr_dst):
            d = min(d, abs(float(arr_dst[idx]) - float(t)))
        if idx > 0:
            d = min(d, abs(float(arr_dst[idx - 1]) - float(t)))
        if d <= tol_sec:
            hits += 1
    return float(hits) / float(len(src))


def _is_distinct_grid(cand: BeatGridV2, existing: Sequence[BeatGridV2]) -> bool:
    """Return True iff `cand` differs meaningfully in tempo octave, grouping, written TS, barlines, or opening phase."""
    c_seg = _dominant_segment(cand)
    c_bpm = max(cand.tempo_bpm_median, 1e-3)
    c_ibi = 60.0 / c_bpm
    c_dbs = cand.downbeats_sec
    for ex in existing:
        e_seg = _dominant_segment(ex)
        if c_seg.pulse_grouping_id != e_seg.pulse_grouping_id:
            continue
        if c_seg.written_ts_id != e_seg.written_ts_id:
            continue
        e_bpm = max(ex.tempo_bpm_median, 1e-3)
        if abs(math.log2(c_bpm / e_bpm)) >= 0.11:
            continue
        if abs(len(cand.beats_sec) - len(ex.beats_sec)) > max(2, int(0.05 * max(len(cand.beats_sec), len(ex.beats_sec)))):
            continue
        if _downbeat_overlap_ratio(c_dbs, ex.downbeats_sec) < 0.90:
            continue
        n_open = min(6, len(cand.beats_sec), len(ex.beats_sec))
        if n_open >= 2:
            e_ibi = 60.0 / e_bpm
            open_tol = min(0.06, 0.22 * min(c_ibi, e_ibi))
            ext = min(max(len(cand.beats_sec), len(ex.beats_sec)), n_open + 4)
            fwd = _point_recall(cand.beats_sec[:n_open], ex.beats_sec[:ext], tol_sec=open_tol)
            rev = _point_recall(ex.beats_sec[:n_open], cand.beats_sec[:ext], tol_sec=open_tol)
            if min(fwd, rev) < 0.75:
                continue
        return False
    return True


def _respects_user_locks(
    grid: BeatGridV2,
    locks: Sequence[UserOverrideLock],
    *,
    emissions: Optional[Mapping[str, np.ndarray]] = None,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
) -> bool:
    """Return True iff `grid` satisfies all user beat, downbeat, grouping, written_ts, and tempo_scale locks."""
    if not locks:
        return True
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    dbs = np.asarray(grid.downbeats_sec, dtype=np.float64)

    tempo_intervals: List[Tuple[float, float, float]] = []
    for lk in locks:
        if lk.kind == "tempo_scale" and lk.value is not None:
            t0 = float(lk.time_sec)
            t1 = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            sc = float(lk.value)
            if not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(sc) and sc > 0.0):
                return False
            tempo_intervals.append((t0, t1, sc))

    # Reject conflicting tempo_scale intervals upfront cleanly
    for i in range(len(tempo_intervals)):
        a0, a1, sa = tempo_intervals[i]
        for j in range(i + 1, len(tempo_intervals)):
            b0, b1, sb = tempo_intervals[j]
            if abs(sa - sb) > 1e-6 and max(a0, b0) < min(a1, b1) - 1e-6:
                return False

    ibi_probs_arr = (
        np.asarray(emissions["ibi_probs"], dtype=np.float64)
        if (emissions is not None and "ibi_probs" in emissions and len(emissions["ibi_probs"]) > 0)
        else None
    )
    ref_beats = (
        np.asarray(reference_grid.beats_sec, dtype=np.float64)
        if (reference_grid is not None and len(reference_grid.beats_sec) >= 2)
        else None
    )

    for lk in locks:
        t = float(lk.time_sec)
        if not math.isfinite(t):
            return False
        if lk.kind == "beat":
            if beats.size == 0 or float(np.min(np.abs(beats - t))) > 0.05:
                return False
        elif lk.kind == "downbeat":
            if dbs.size == 0 or float(np.min(np.abs(dbs - t))) > 0.05:
                return False
        elif lk.kind == "grouping" and lk.value is not None and beats.size > 0:
            t_end = float(lk.end_time_sec) if lk.end_time_sec is not None else float(beats[-1]) + 1.0
            for bi, bt in enumerate(grid.beats_sec):
                if t - 0.03 <= bt < t_end - 0.03:
                    if grid.segment_at_beat(bi).pulse_grouping_id != int(lk.value):
                        return False
        elif lk.kind == "written_ts" and lk.value is not None and beats.size > 0:
            t_end = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            num_bars = len(grid.downbeat_indices)
            if num_bars > 0:
                for b_idx in range(num_bars):
                    tb_s = float(beats[0]) if b_idx == 0 else float(beats[grid.downbeat_indices[b_idx]])
                    tb_e = (
                        float(beats[grid.downbeat_indices[b_idx + 1]])
                        if b_idx + 1 < num_bars
                        else (float(beats[-1]) + 0.5)
                    )
                    if tb_e > t + 1e-6 and tb_s < t_end - 1e-6:
                        bar_beat = 0 if b_idx == 0 else grid.downbeat_indices[b_idx]
                        if grid.segment_at_beat(bar_beat).written_ts_id != int(lk.value):
                            return False
            else:
                t_beat_end = float(lk.end_time_sec) if lk.end_time_sec is not None else float(beats[-1]) + 1.0
                for bi, bt in enumerate(grid.beats_sec):
                    if t - 0.03 <= bt < t_beat_end - 0.03:
                        if grid.segment_at_beat(bi).written_ts_id != int(lk.value):
                            return False
        elif lk.kind == "tempo_scale" and lk.value is not None:
            sc = float(lk.value)
            t_end = (
                float(lk.end_time_sec)
                if lk.end_time_sec is not None
                else (float(beats[-1]) + 1.0 if beats.size > 0 else 1e9)
            )
            if t_end <= t + 1e-9:
                continue
            if beats.size < 2:
                return False
            in_ibis: List[float] = []
            in_dest_sec: List[float] = []
            for bi in range(len(beats) - 1):
                b_lo = float(beats[bi])
                b_hi = float(beats[bi + 1])
                dt = b_hi - b_lo
                if not (math.isfinite(dt) and dt > 1e-4):
                    return False
                t_mid = 0.5 * (b_lo + b_hi)
                if t <= t_mid < t_end:
                    in_ibis.append(dt)
                    in_dest_sec.append(b_hi)
            ref_in: List[float] = []
            if ref_beats is not None:
                ref_in = [
                    float(ref_beats[ri + 1] - ref_beats[ri])
                    for ri in range(len(ref_beats) - 1)
                    if t <= 0.5 * float(ref_beats[ri] + ref_beats[ri + 1]) < t_end
                    and (ref_beats[ri + 1] - ref_beats[ri]) > 1e-4
                ]
            overlaps_grid = (
                (t < float(beats[-1]) + 0.05 and t_end > float(beats[0]) - 0.05)
                or (lk.end_time_sec is None)
            )
            if not in_ibis:
                if overlaps_grid or ref_in:
                    return False
                continue
            med_in = float(np.median(in_ibis))
            if ref_beats is not None and ref_in:
                covered_sec = float(sum(in_ibis))
                ref_covered = float(sum(ref_in))
                overlap_span = max(0.0, min(t_end, float(beats[-1])) - max(t, float(beats[0])))
                if len(ref_in) >= 2 and overlap_span >= 1.0:
                    if covered_sec < max(0.25, 0.35 * min(overlap_span, ref_covered)):
                        return False
                    if len(in_ibis) < max(1, int(math.floor(0.25 * len(ref_in) * sc))):
                        return False
                med_ref = max(1e-4, float(np.median(ref_in)))
                if abs(math.log2((med_in / med_ref) * sc)) > 0.60:
                    return False
            elif ibi_probs_arr is not None:
                n_f_em = len(ibi_probs_arr)
                dest_frames = sorted(
                    {max(0, min(n_f_em - 1, int(round(b_hi * FRAME_RATE_HZ)))) for b_hi in in_dest_sec}
                )
                if dest_frames:
                    mean_ibi = np.mean(ibi_probs_arr[dest_frames], axis=0)
                    max_mass = float(np.max(mean_ibi))
                else:
                    mean_ibi = np.zeros((ibi_probs_arr.shape[1],), dtype=np.float64)
                    max_mass = 0.0
                if max_mass < (2.5 / float(NUM_IBI_BINS)):
                    f_lo = max(0, min(n_f_em - 1, int(round(t * FRAME_RATE_HZ))))
                    f_hi = max(f_lo + 1, min(n_f_em, int(round(min(t_end, n_f_em * FRAME_HOP_SEC) * FRAME_RATE_HZ))))
                    sub_ibi = ibi_probs_arr[f_lo:f_hi]
                    if len(sub_ibi) > 0:
                        peaked = sub_ibi[np.max(sub_ibi, axis=1) >= (2.5 / float(NUM_IBI_BINS))]
                        mean_ibi = np.mean(peaked if len(peaked) > 0 else sub_ibi, axis=0)
                        max_mass = float(np.max(mean_ibi))
                if max_mass >= (2.5 / float(NUM_IBI_BINS)):
                    ok_bins = [
                        b_i for b_i in range(len(mean_ibi)) if float(mean_ibi[b_i]) >= 0.5 * max_mass
                    ]
                    if not any(
                        abs(math.log2((med_in / max(1e-4, float(IBI_BIN_CENTERS_SEC[b_i]))) * sc)) <= 0.75
                        for b_i in ok_bins
                    ):
                        return False
                elif require_tempo_evidence and abs(sc - 1.0) > 1e-6:
                    return False
            elif require_tempo_evidence and abs(sc - 1.0) > 1e-6:
                return False
    return True


def _analyze_opening_phase_context(
    primary: BeatGridV2,
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]],
    locks: Sequence[UserOverrideLock],
) -> Optional[Tuple[BeatGridV2, float, float, float, float, bool]]:
    """Evaluate local opening beat-phase ambiguity without triggering on clear openings or locked bars."""
    n_frames = len(emissions.get("event_probs", ()))
    if n_frames < 40 or len(primary.beats_sec) < 3:
        return None

    open_ref = (
        prepend_opening_beats_for_notes(primary, notes, locks=locks)  # type: ignore[arg-type]
        if (notes is not None and len(notes) > 0)
        else primary
    )
    if len(open_ref.beats_sec) < 4:
        return None

    open_ibis = np.diff(np.asarray(open_ref.beats_sec[: min(8, len(open_ref.beats_sec))], dtype=np.float64))
    pos_ibis = open_ibis[np.isfinite(open_ibis) & (open_ibis > 1e-3)]
    ibi0 = float(np.median(pos_ibis)) if pos_ibis.size > 0 else 60.0 / max(primary.tempo_bpm_median, 20.0)
    if not (MIN_IBI_FRAMES * FRAME_HOP_SEC <= ibi0 <= MAX_IBI_FRAMES * FRAME_HOP_SEC):
        return None

    open_guard_end = float(open_ref.beats_sec[min(4, len(open_ref.beats_sec) - 1)]) + 0.5 * max(0.25, ibi0)
    for lk in locks:
        if lk.kind in ("beat", "downbeat") and float(lk.time_sec) <= open_guard_end:
            return None

    skipped = len(open_ref.beats_sec) > len(primary.beats_sec)
    if not skipped and notes is not None and len(notes) > 0:
        finite_onsets = [float(getattr(n, "onset_sec", 0.0)) for n in notes]
        if finite_onsets:
            t_first = min(finite_onsets)
            skipped = (float(primary.beats_sec[0]) - t_first) > max(0.35, 0.85 * ibi0)

    ev = np.clip(np.asarray(emissions["event_probs"], dtype=np.float64), 1e-6, 1.0)
    p_ev = ev[:, 1] + ev[:, 2]
    lo_ev = np.log(np.clip(p_ev, 1e-6, 1.0)) - np.log(ev[:, 0])
    ph_raw = emissions.get("phase_sc")
    ph: Optional[np.ndarray] = None
    if ph_raw is not None:
        ph_arr = np.asarray(ph_raw, dtype=np.float64)
        if ph_arr.ndim == 2 and ph_arr.shape == (n_frames, 2):
            ph = ph_arr

    lo_margins: List[float] = []
    p_ons: List[float] = []
    cos_ons: List[float] = []
    cos_mids: List[float] = []
    beats = open_ref.beats_sec
    for i in range(min(4, len(beats) - 1)):
        ta = float(beats[i])
        tb = float(beats[i + 1])
        dt = tb - ta
        if tb < 0.05 or dt < 0.16:
            continue
        fa = max(0, min(n_frames - 1, int(round(ta * FRAME_RATE_HZ))))
        f_lo = max(0, int(round((ta + 0.25 * dt) * FRAME_RATE_HZ)))
        f_hi = min(n_frames, int(round((tb - 0.25 * dt) * FRAME_RATE_HZ)) + 1)
        f_mid = max(0, min(n_frames - 1, int(round(0.5 * (ta + tb) * FRAME_RATE_HZ))))
        lo_on = float(np.max(lo_ev[max(0, fa - 1) : min(n_frames, fa + 2)]))
        lo_mid = float(np.max(lo_ev[f_lo:f_hi])) if f_hi > f_lo else -10.0
        lo_margins.append(lo_on - lo_mid)
        p_ons.append(float(np.max(p_ev[max(0, fa - 1) : min(n_frames, fa + 2)])))
        if ph is not None:
            cos_ons.append(float(ph[fa, 1]))
            cos_mids.append(float(ph[f_mid, 1]))

    if not lo_margins:
        return None
    m_lo = float(np.mean(lo_margins))
    m_pon = float(np.mean(p_ons))
    m_cos = float(np.mean(cos_ons)) if cos_ons else 1.0
    m_cmid = float(np.mean(cos_mids)) if cos_mids else -1.0

    triggered = bool(
        (m_lo < 1.10 and (m_pon < 0.62 or (ph is not None and m_cos < 0.50)))
        or (m_pon < 0.55 and m_lo < 2.0)
        or (skipped and (m_lo < 1.80 or (ph is not None and m_cos < 0.65)))
        or (ph is not None and m_cos < 0.50 and m_cmid > -0.35)
    )
    if not triggered:
        return None
    return open_ref, ibi0, m_lo, m_pon, m_cos, skipped


def _build_opening_phase_half_shift_candidate(
    primary: BeatGridV2,
    open_ref: BeatGridV2,
    ibi0: float,
    emissions: Dict[str, np.ndarray],
    locks: Sequence[UserOverrideLock],
    config: ReconcilerConfig,
    run_candidate_fn,
) -> Optional[BeatGridV2]:
    """Build a same-tempo opposite half-beat opening phase hypothesis via DP anchor locks."""
    beats = open_ref.beats_sec
    if len(beats) < 4:
        return None

    ev = np.clip(np.asarray(emissions["event_probs"], dtype=np.float64), 1e-6, 1.0)
    p_ev = ev[:, 1] + ev[:, 2]
    sf = np.asarray(emissions["subframe"], dtype=np.float64)
    ph_raw = emissions.get("phase_sc")
    ph = (
        np.asarray(ph_raw, dtype=np.float64)
        if ph_raw is not None and np.asarray(ph_raw).shape == (len(ev), 2)
        else None
    )
    n_f = len(p_ev)
    b0 = ibi_sec_to_bin(ibi0)

    # Preserve beat 0 only when beat 0 itself is late enough and unambiguously confident.
    start_i = 0
    if beats[0] >= 0.05 and len(beats) >= 5:
        f0 = max(0, min(n_f - 1, int(round(beats[0] * FRAME_RATE_HZ))))
        p0 = float(np.max(p_ev[max(0, f0 - 1) : min(n_f, f0 + 2)]))
        cos0 = float(ph[f0, 1]) if ph is not None else 0.0
        if p0 >= 0.62 and cos0 >= 0.60:
            start_i = 1

    max_step_bins = min(4, max(1, int(config.max_ibi_delta_bins)))

    def _can_append_anchor(acc: List[float], t_new: float, d_local: float) -> bool:
        if t_new < 0.04 or t_new >= (n_f - 1) * FRAME_HOP_SEC:
            return False
        for lk in locks:
            if lk.kind in ("beat", "downbeat"):
                if abs(t_new - float(lk.time_sec)) < max(0.20, MIN_IBI_FRAMES * FRAME_HOP_SEC, 0.70 * d_local):
                    return False
        if not acc:
            return True
        f_prev = max(0, min(n_f - 1, int(round(acc[-1] * FRAME_RATE_HZ))))
        f_cur = max(0, min(n_f - 1, int(round(t_new * FRAME_RATE_HZ))))
        df = f_cur - f_prev
        if not (MIN_IBI_FRAMES <= df <= MAX_IBI_FRAMES):
            return False
        d_sec = df * FRAME_HOP_SEC
        if abs(ibi_sec_to_bin(d_sec) - b0) > 5:
            return False
        if len(acc) >= 2:
            f_prev2 = max(0, min(n_f - 1, int(round(acc[-2] * FRAME_RATE_HZ))))
            prev_df = f_prev - f_prev2
            if prev_df > 0 and abs(ibi_sec_to_bin(d_sec) - ibi_sec_to_bin(prev_df * FRAME_HOP_SEC)) > max_step_bins:
                return False
        return True

    anc_pk: List[float] = []
    anc_ex: List[float] = []
    for i in range(start_i, min(start_i + 4, len(beats) - 1)):
        ta = float(beats[i])
        tb = float(beats[i + 1])
        dt = tb - ta
        if dt < 0.16 or dt > 3.50:
            break
        t_ex = 0.5 * (ta + tb)
        f_mid = max(0, min(n_f - 1, int(round(t_ex * FRAME_RATE_HZ))))
        f_lo = max(0, int(round((ta + 0.25 * dt) * FRAME_RATE_HZ)))
        f_hi = min(n_f - 1, int(round((tb - 0.25 * dt) * FRAME_RATE_HZ)))
        t_pk = t_ex
        if f_hi >= f_lo:
            f_pk = f_lo + int(np.argmax(p_ev[f_lo : f_hi + 1]))
            if float(p_ev[f_pk]) >= 0.28 and float(p_ev[f_pk]) >= float(p_ev[f_mid]) + 0.12:
                cand_t = (float(f_pk) + float(sf[f_pk])) * FRAME_HOP_SEC
                t_pk = min(tb - 0.20 * dt, max(ta + 0.20 * dt, cand_t))

        if _can_append_anchor(anc_ex, t_ex, dt):
            anc_ex.append(t_ex)
        if _can_append_anchor(anc_pk, t_pk, dt):
            anc_pk.append(t_pk)

    shift_tol = min(0.06, 0.22 * ibi0)
    prim_bpm = max(float(primary.tempo_bpm_median), 1e-3)
    seen_seqs: set = set()
    # Try 3 -> 2 -> 1 anchors without sorting by DP score (avoids 1-lock snap-back defeating 2/3-lock shifts).
    for count in (3, 2, 1):
        for anc_list in (anc_pk, anc_ex):
            if len(anc_list) < count:
                continue
            anc_sub = anc_list[:count]
            key = tuple(int(round(t * FRAME_RATE_HZ)) for t in anc_sub)
            if key in seen_seqs:
                continue
            seen_seqs.add(key)

            cand_locks = list(locks) + [UserOverrideLock(kind="beat", time_sec=float(t)) for t in anc_sub]
            g = run_candidate_fn(cand_locks, config, "opening_phase_half_shift")
            if g is None or len(g.beats_sec) < 3:
                continue
            if not _respects_user_locks(g, locks):
                continue
            cand_bpm = max(float(g.tempo_bpm_median), 1e-3)
            if abs(math.log2(cand_bpm / prim_bpm)) >= 0.11:
                continue
            shifts = sum(
                1
                for b in g.beats_sec[:4]
                if min(abs(float(b) - float(pb)) for pb in beats[: min(8, len(beats))]) > shift_tol
            )
            if shifts < min(2, count):
                continue
            if _is_distinct_grid(g, [primary]):
                return g
    return None


def _attach_comparable_dp_score(
    grid: BeatGridV2,
    emissions: Dict[str, np.ndarray],
    config: ReconcilerConfig,
    ibi_prior: Optional[np.ndarray],
) -> BeatGridV2:
    comp_tot, comp_pb = score_beatgrid_under_emissions(grid, emissions, config, ibi_prior=ibi_prior)
    grid.debug["comparable_dp_score"] = comp_tot
    grid.debug["comparable_dp_score_per_beat"] = comp_pb
    return grid


def _run_reconcile_candidate(
    emissions: Dict[str, np.ndarray],
    locks: Sequence[UserOverrideLock],
    cand_locks: Sequence[UserOverrideLock],
    cand_cfg: ReconcilerConfig,
    kind: str,
    ibi_prior: Optional[np.ndarray],
    use_rust: bool,
    *,
    score_config: Optional[ReconcilerConfig] = None,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
) -> Optional[BeatGridV2]:
    try:
        g = reconcile_beats_semi_markov(
            emissions,
            locks=cand_locks,
            config=cand_cfg,
            ibi_prior=ibi_prior,
            use_rust=use_rust,
        )
    except ValueError:
        return None
    if len(g.beats_sec) < 2:
        return None
    # Keep only actual user locks on the returned BeatGridV2 and verify every lock holds
    g.locks = list(locks)
    if locks and not _respects_user_locks(
        g,
        locks,
        emissions=emissions,
        reference_grid=reference_grid,
        require_tempo_evidence=require_tempo_evidence,
    ):
        return None
    g.debug["hypothesis_kind"] = kind  # type: ignore[assignment]
    return _attach_comparable_dp_score(
        g,
        emissions,
        score_config if score_config is not None else cand_cfg,
        ibi_prior,
    )


def reconcile_beats_with_opening_parity(
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]] = None,
    *,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
    use_rust: bool = True,
) -> List[BeatGridV2]:
    """Run primary DP and conditionally add only the opening-phase opposite-parity candidate.

    Returns `[primary]` with zero extra DP calls when opening phase evidence is unambiguous
    or constrained by opening beat/downbeat locks, and `[primary, opening_phase_half_shift]`
    when sparse/ambiguous opening parity triggers without running octave/grouping DP searches.
    """
    primary = reconcile_beats_semi_markov(
        emissions,
        locks=locks,
        config=config,
        ibi_prior=ibi_prior,
        use_rust=use_rust,
    )
    primary.debug["hypothesis_kind"] = "primary"  # type: ignore[assignment]
    _attach_comparable_dp_score(primary, emissions, config, ibi_prior)
    if len(primary.beats_sec) < 2:
        return [primary]

    phase_ctx = _analyze_opening_phase_context(primary, emissions, notes, locks)
    if phase_ctx is None:
        return [primary]

    open_ref, ibi0, _m_lo, _m_pon, _m_cos, _skipped = phase_ctx

    def _run_cand(
        cand_locks: Sequence[UserOverrideLock],
        cand_cfg: ReconcilerConfig,
        kind: str,
    ) -> Optional[BeatGridV2]:
        return _run_reconcile_candidate(emissions, locks, cand_locks, cand_cfg, kind, ibi_prior, use_rust)

    p_grid = _build_opening_phase_half_shift_candidate(
        primary,
        open_ref,
        ibi0,
        emissions,
        locks,
        config,
        _run_cand,
    )
    if p_grid is not None:
        return [primary, p_grid]
    return [primary]


def reconcile_beats_topk(
    emissions: Dict[str, np.ndarray],
    notes: Optional[Sequence[object]] = None,
    *,
    k: int = 4,
    locks: Sequence[UserOverrideLock] = (),
    config: ReconcilerConfig = ReconcilerConfig(),
    ibi_prior: Optional[np.ndarray] = None,
    use_rust: bool = True,
    gate_by_ambiguity: bool = True,
) -> List[BeatGridV2]:
    """Generate up to `k` genuinely distinct `BeatGridV2` hypotheses lazily (always honoring `locks`).

    Hypothesis families explored lazily with ambiguity gating & early-stop at `k`:
      1. Primary unconstrained DP solution (returns immediately for `k <= 1`).
      2. Zero-DP same-beat written-scale sibling (e.g., `2/2` vs `2/4`, `3/8` vs `3/4`) checked first.
      3. Conditional opening half-beat phase hypothesis when `_analyze_opening_phase_context` triggers.
      4. Ambiguity-gated tempo-octave hypotheses (`2x` slower / `0.5x` faster IBI).
      5. Ambiguity-gated competing bar groupings.
    """
    def _attach_comparable_score(g: BeatGridV2) -> BeatGridV2:
        return _attach_comparable_dp_score(g, emissions, config, ibi_prior)

    primary = reconcile_beats_semi_markov(
        emissions,
        locks=locks,
        config=config,
        ibi_prior=ibi_prior,
        use_rust=use_rust,
    )
    primary.debug["hypothesis_kind"] = "primary"  # type: ignore[assignment]
    if k <= 1 or len(primary.beats_sec) < 2:
        _attach_comparable_score(primary)
        return [primary]
    _attach_comparable_score(primary)

    has_tempo_lock = any(lk.kind == "tempo_scale" and lk.value is not None for lk in locks)
    has_grouping_lock = any(lk.kind == "grouping" for lk in locks)
    has_written_ts_lock = any(lk.kind == "written_ts" for lk in locks)
    tempo_ref_grid: Optional[BeatGridV2] = None
    if has_tempo_lock and len(emissions.get("event_probs", ())) >= 20:
        tempo_ref_grid = reconcile_beats_semi_markov(
            emissions,
            locks=(),
            config=config,
            ibi_prior=ibi_prior,
            use_rust=use_rust,
        )
    req_tempo_ev = bool(has_tempo_lock and tempo_ref_grid is not None)

    dom_seg = _dominant_segment(primary)
    primary_grp = dom_seg.pulse_grouping_id
    primary_wts = dom_seg.written_ts_id
    primary_ibi = 60.0 / max(primary.tempo_bpm_median, 1e-3)
    primary_bin = ibi_sec_to_bin(primary_ibi)

    # Piece-mean emissions for prioritizing & gating written-TS, octave, and grouping candidates
    wts_logits = np.asarray(emissions["written_ts_logits"], dtype=np.float64)
    wts_shift = wts_logits - np.max(wts_logits, axis=-1, keepdims=True)
    wts_probs = np.exp(wts_shift - np.log(np.sum(np.exp(wts_shift), axis=-1, keepdims=True)))
    mean_wts_p = np.mean(wts_probs, axis=0)
    n_wts_classes = mean_wts_p.shape[-1]

    # 1. Zero-DP same-beat written-scale sibling FIRST (before any extra Rust DP calls!)
    written_cands: List[BeatGridV2] = []
    if not has_written_ts_lock:
        compat = tuple(w for w in compatible_written_ts_ids(primary_grp) if w < n_wts_classes)
        alt_wts = [w for w in compat if w != primary_wts]
        if alt_wts:
            compat_mass = float(sum(mean_wts_p[w] for w in compat))
            alt_wts.sort(key=lambda w: -float(mean_wts_p[w]))
            best_alt_w = alt_wts[0]
            rel_mass = float(mean_wts_p[best_alt_w]) / max(compat_mass, 1e-9)
            if rel_mass >= 0.05 or (dom_seg.runner_up_ts_id == best_alt_w and dom_seg.ts_margin < 3.0):
                sib_grid = primary
                for seg in primary.metre_segments:
                    if seg.pulse_grouping_id == primary_grp and seg.written_ts_id != best_alt_w:
                        sib_grid = sib_grid.rescale_segment_denominator(
                            seg.start_bar, seg.end_bar, best_alt_w
                        )
                sib_grid.locks = list(locks)
                sib_grid.debug["hypothesis_kind"] = f"written_ts_{WRITTEN_TS_NAMES[best_alt_w]}"  # type: ignore[assignment]
                if _is_distinct_grid(sib_grid, [primary]):
                    written_cands.append(sib_grid)

    extra_cand_kw = (
        {"reference_grid": tempo_ref_grid, "require_tempo_evidence": req_tempo_ev}
        if tempo_ref_grid is not None
        else {}
    )

    def _run_candidate(
        cand_locks: Sequence[UserOverrideLock],
        cand_cfg: ReconcilerConfig,
        kind: str,
    ) -> Optional[BeatGridV2]:
        return _run_reconcile_candidate(
            emissions,
            locks,
            cand_locks,
            cand_cfg,
            kind,
            ibi_prior,
            use_rust,
            score_config=config,
            **extra_cand_kw,
        )

    # 2. Sparse/ambiguous opening opposite half-beat phase parity candidate (cheap pre-gate; slot 1 if triggered)
    selected: List[BeatGridV2] = [primary]
    phase_cands: List[BeatGridV2] = []
    phase_ctx = _analyze_opening_phase_context(primary, emissions, notes, locks)
    if phase_ctx is not None:
        open_ref, ibi0, _m_lo, _m_pon, _m_cos, _skipped = phase_ctx
        p_grid = _build_opening_phase_half_shift_candidate(
            primary,
            open_ref,
            ibi0,
            emissions,
            locks,
            config,
            _run_candidate,
        )
        if p_grid is not None and _is_distinct_grid(p_grid, selected):
            phase_cands.append(p_grid)
            selected.append(p_grid)
            if len(selected) >= k:
                return selected[:k]

    # 3. Prepare ambiguity-gated lazy queues for tempo-octave and bar-grouping DPs (0 DPs executed yet)
    ibi_probs = np.asarray(emissions["ibi_probs"], dtype=np.float64)
    mean_ibi = np.mean(np.clip(ibi_probs, 1e-6, 1.0), axis=0)
    primary_ibi_mass = float(
        np.sum(mean_ibi[max(0, primary_bin - 2) : min(NUM_IBI_BINS, primary_bin + 3)])
    )

    octave_specs: List[Tuple[float, str, float, int, int]] = []
    if not has_tempo_lock:
        median_ioi: Optional[float] = None
        if notes is not None and len(notes) >= 8:
            onsets = sorted(float(getattr(n, "onset_sec", 0.0)) for n in notes)
            diffs = [b - a for a, b in zip(onsets[:-1], onsets[1:]) if (b - a) > 0.03]
            if diffs:
                median_ioi = float(np.median(diffs))

        # 2x slower (double IBI, tempo_scale=0.5)
        if primary_ibi * 2.0 <= 2.35 and primary_bin + 6 <= NUM_IBI_BINS - 1:
            slow_center = min(NUM_IBI_BINS - 1, primary_bin + 12)
            slow_mass = float(np.sum(mean_ibi[max(0, slow_center - 2) : min(NUM_IBI_BINS, slow_center + 3)]))
            slow_ratio = slow_mass / max(primary_ibi_mass, 1e-6)
            ioi_slow = median_ioi is not None and primary_ibi < 0.85 * median_ioi
            if (not gate_by_ambiguity) or slow_ratio >= 0.025 or slow_mass >= 0.015 or ioi_slow:
                prio_slow = slow_mass + (0.10 if ioi_slow else 0.0)
                octave_specs.append(
                    (prio_slow, "octave_2x_slower", 0.5, min(NUM_IBI_BINS - 1, primary_bin + 6), NUM_IBI_BINS - 1)
                )

        # 0.5x faster (half IBI, tempo_scale=2.0)
        if primary_ibi * 0.5 >= 0.16 and primary_bin >= 6:
            fast_center = max(0, primary_bin - 12)
            fast_mass = float(np.sum(mean_ibi[max(0, fast_center - 2) : min(NUM_IBI_BINS, fast_center + 3)]))
            fast_ratio = fast_mass / max(primary_ibi_mass, 1e-6)
            ioi_fast = median_ioi is not None and primary_ibi > 4.5 * median_ioi
            if (not gate_by_ambiguity) or fast_ratio >= 0.025 or fast_mass >= 0.015 or ioi_fast:
                prio_fast = fast_mass + (0.10 if ioi_fast else 0.0)
                octave_specs.append(
                    (prio_fast, "octave_0.5x_faster", 2.0, 0, max(0, primary_bin - 6))
                )
        octave_specs.sort(key=lambda x: -x[0])

    grouping_specs: List[int] = []
    if not has_grouping_lock:
        grp_logits = np.asarray(emissions["grouping_logits"], dtype=np.float64)
        grp_shift = grp_logits - np.max(grp_logits, axis=-1, keepdims=True)
        grp_lp = grp_shift - np.log(np.sum(np.exp(grp_shift), axis=-1, keepdims=True))
        mean_grp_lp = np.mean(grp_lp, axis=0)
        prim_grp_lp = float(mean_grp_lp[primary_grp])

        posterior_ranked = sorted(
            (g for g in DP_GROUPINGS if g != primary_grp),
            key=lambda g: -float(mean_grp_lp[g]),
        )
        ordered_alt_grps: List[int] = []
        if posterior_ranked:
            ordered_alt_grps.append(posterior_ranked[0])
        for sib in _GROUPING_SIBLINGS.get(primary_grp, ()):
            if sib != primary_grp and sib not in ordered_alt_grps:
                ordered_alt_grps.append(sib)
        for g in posterior_ranked[1:]:
            if g not in ordered_alt_grps:
                ordered_alt_grps.append(g)

        wts_lock_vals = {
            int(lk.value)
            for lk in locks
            if lk.kind == "written_ts" and lk.value is not None
        }
        compatible_alt_grps = [
            alt_g
            for alt_g in ordered_alt_grps
            if all(w in compatible_written_ts_ids(alt_g) for w in wts_lock_vals)
        ]
        max_grp_probe = max(2, k - 2)
        for alt_g in compatible_alt_grps[:max_grp_probe]:
            margin = prim_grp_lp - float(mean_grp_lp[alt_g])
            if (not gate_by_ambiguity) or margin <= 3.5:
                grouping_specs.append(alt_g)

    # 4. Lazy round-robin DP execution: stop immediately once `len(selected) >= k`!
    oct_cursor = 0
    grp_cursor = 0
    w_cursor = 0
    octave_cands: List[BeatGridV2] = []
    grouping_cands: List[BeatGridV2] = []

    def _pull_next_octave() -> Optional[BeatGridV2]:
        nonlocal oct_cursor
        while oct_cursor < len(octave_specs):
            _prio, kind, t_scale, b_lo, b_hi = octave_specs[oct_cursor]
            oct_cursor += 1
            cand_locks = list(locks) + [UserOverrideLock(kind="tempo_scale", time_sec=0.0, value=t_scale)]
            cand_cfg = replace(config, tempo_band_min_bin=b_lo, tempo_band_max_bin=b_hi)
            g = _run_candidate(cand_locks, cand_cfg, kind)
            if g is not None and _is_distinct_grid(g, selected + octave_cands + grouping_cands):
                octave_cands.append(g)
                return g
        return None

    def _pull_next_grouping() -> Optional[BeatGridV2]:
        nonlocal grp_cursor
        while grp_cursor < len(grouping_specs):
            alt_g = grouping_specs[grp_cursor]
            grp_cursor += 1
            cand_locks = list(locks) + [UserOverrideLock(kind="grouping", time_sec=0.0, value=alt_g)]
            g = _run_candidate(cand_locks, config, f"grouping_{PULSE_GROUPING_NAMES[alt_g]}")
            if g is not None and _is_distinct_grid(g, selected + octave_cands + grouping_cands):
                grouping_cands.append(g)
                return g
        return None

    def _pull_next_written() -> Optional[BeatGridV2]:
        nonlocal w_cursor
        while w_cursor < len(written_cands):
            sib_g = written_cands[w_cursor]
            w_cursor += 1
            if _is_distinct_grid(sib_g, selected):
                _attach_comparable_score(sib_g)
                return sib_g
        return None

    # Emit zero-DP compatible written-TS siblings FIRST (before running any extra DPs!)
    while len(selected) < k:
        w_cand = _pull_next_written()
        if w_cand is None:
            break
        selected.append(w_cand)
        if len(selected) >= k:
            return selected[:k]

    # Round 1: pick the #1 distinct candidate from each remaining DP family in priority order
    for pull_fn in (_pull_next_octave, _pull_next_grouping):
        if len(selected) >= k:
            return selected[:k]
        cand = pull_fn()
        if cand is not None:
            selected.append(cand)
            if len(selected) >= k:
                return selected[:k]

    # Round 2: pull remaining slots lazily up to `k` without evaluating unused trailing specs
    for pull_fn in (_pull_next_octave, _pull_next_grouping):
        while len(selected) < k:
            cand = pull_fn()
            if cand is None:
                break
            selected.append(cand)
        if len(selected) >= k:
            return selected[:k]

    return selected[:k]


def prepend_opening_beats_for_notes(
    grid: BeatGridV2,
    notes: Sequence[NoteEvent],
    *,
    locks: Sequence[UserOverrideLock] = (),
    trigger_tol_beats: float = 0.25,
    min_trigger_sec: float = 0.15,
    stop_tol_beats: float = 0.08,
    max_prepend: int = 8,
    reference_grid: Optional[BeatGridV2] = None,
    require_tempo_evidence: bool = False,
    require_attack_support: Optional[bool] = None,
    config: Optional[ReconcilerConfig] = None,
) -> BeatGridV2:
    """Backward-extrapolate opening beat(s) when real opening attacks precede `grid.beats_sec[0]`.

    The semi-Markov beat tracker can anchor `beats_sec[0]` on the first high-confidence beat
    (skipping an unaccompanied pickup or sparse opening attack 0.3–1.5 s earlier). Without
    opening beat coverage, earlier notes receive `b_pos < 0` and collapse onto beat `0.0`.
    """
    if not notes or len(grid.beats_sec) < 2:
        return grid

    finite_onsets = [float(n.onset_sec) for n in notes if math.isfinite(n.onset_sec)]
    if not finite_onsets:
        return grid
    t_first = min(finite_onsets)
    b0 = float(grid.beats_sec[0])

    eff_locks: List[UserOverrideLock] = list(locks) if locks else list(getattr(grid, "locks", ()) or ())
    # Respect explicit user beat/downbeat locks at or before the opening beat
    for lk in eff_locks:
        if lk.kind in ("beat", "downbeat") and math.isfinite(lk.time_sec) and float(lk.time_sec) <= b0 + 0.05:
            return grid

    open_ibis = np.diff(np.asarray(grid.beats_sec[: min(8, len(grid.beats_sec))], dtype=np.float64))
    valid_ibis = open_ibis[np.isfinite(open_ibis) & (open_ibis > 1e-3)]
    if valid_ibis.size > 0:
        ibi0 = float(np.clip(float(np.median(valid_ibis)), 0.15, 3.0))
    else:
        ibi0 = float(np.clip(60.0 / max(float(grid.tempo_bpm_median), 20.0), 0.15, 3.0))

    trigger_gap = max(float(min_trigger_sec), float(trigger_tol_beats) * ibi0)
    if t_first > b0 - trigger_gap:
        return grid

    # Determine minimum safe timestamp permitted by active span locks touching [t_first - ibi0, b0 + 0.05)
    seg0 = grid.segment_at_beat(0)
    bpb0 = max(1, int(seg0.beats_per_bar))
    open_end = float(grid.beats_sec[min(7, len(grid.beats_sec) - 1)])
    min_allowed_t = t_first - ibi0 - 1e-3
    for lk in eff_locks:
        if lk.kind not in ("grouping", "written_ts", "tempo_scale") or lk.value is None:
            continue
        lk0 = float(lk.time_sec)
        lk1 = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
        if lk1 <= lk0 + 1e-9 or lk1 <= t_first - ibi0 or lk0 >= b0 + 0.05:
            continue
        if lk.kind == "grouping" and int(lk.value) != int(seg0.pulse_grouping_id):
            if lk1 >= b0 - 0.03:
                return grid
            min_allowed_t = max(min_allowed_t, lk1 + 0.031)
        elif lk.kind == "written_ts" and int(lk.value) != int(seg0.written_ts_id):
            if lk1 >= b0 - 1e-6:
                return grid
            min_allowed_t = max(min_allowed_t, lk1 + 1e-4)
        elif lk.kind == "tempo_scale":
            sc = float(lk.value)
            # Only safe if uniform across both the opening window and prepended span
            is_uniform_opening = abs(sc - 1.0) <= 1e-6 or (lk0 <= min_allowed_t + 1e-3 and lk1 >= open_end - 1e-3)
            if not is_uniform_opening:
                if lk1 >= b0 - 1e-3:
                    return grid
                min_allowed_t = max(min_allowed_t, lk1 + 1e-4)

    prep: List[float] = []
    cur = b0
    stop_thresh = max(t_first + float(stop_tol_beats) * ibi0, min_allowed_t)
    while cur > stop_thresh and len(prep) < int(max_prepend):
        nxt = cur - ibi0
        if nxt < min_allowed_t:
            break
        cur = nxt
        prep.append(cur)
    if not prep:
        return grid
    prep.reverse()

    if require_attack_support is not None:
        use_attack_support = bool(require_attack_support)
    elif config is not None:
        use_attack_support = bool(config.prepend_require_attack_support)
    else:
        use_attack_support = bool(grid.debug.get("prepend_require_attack_support", 0.0) > 0.5)

    if use_attack_support:
        win_lo = prep[0] - 0.25 * ibi0
        win_hi = b0 - 0.12 * ibi0
        opening_notes: List[Tuple[float, float]] = []
        for n in notes:
            if not math.isfinite(n.onset_sec):
                continue
            on_s = float(n.onset_sec)
            if win_lo <= on_s < win_hi:
                raw_off = getattr(n, "offset_sec", None)
                if raw_off is not None and math.isfinite(raw_off):
                    dur_s = max(0.01, float(raw_off) - on_s)
                else:
                    dur_s = max(0.05, 0.20 * ibi0)
                opening_notes.append((on_s, dur_s))
        if not opening_notes:
            return grid
        opening_notes.sort(key=lambda x: x[0])
        clusters: List[Tuple[float, float, int]] = []
        c_on, c_dur, c_cnt = opening_notes[0][0], opening_notes[0][1], 1
        c_sum_t = c_on
        for on_s, dur_s in opening_notes[1:]:
            if on_s - c_on <= 0.030:
                c_sum_t += on_s
                c_cnt += 1
                c_dur = max(c_dur, dur_s)
            else:
                clusters.append((c_sum_t / float(c_cnt), c_dur, c_cnt))
                c_on = on_s
                c_sum_t = on_s
                c_dur = dur_s
                c_cnt = 1
        clusters.append((c_sum_t / float(c_cnt), c_dur, c_cnt))

        sub_fracs = (0.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0)
        supported_times: List[float] = []
        for t_c, c_dur, c_size in clusters:
            beats_back = (b0 - t_c) / ibi0
            frac = beats_back - math.floor(beats_back)
            d_beat = min(frac, 1.0 - frac)
            d_sub = min(abs(frac - sf) for sf in sub_fracs)
            aligned = (d_beat <= 0.16) or (d_sub <= 0.07)
            substantive = (c_dur >= max(0.05, 0.10 * ibi0)) or (c_size >= 2)
            is_pre_db_grace = (
                len(clusters) == 1
                and c_size == 1
                and c_dur < max(0.06, 0.15 * ibi0)
                and (b0 - t_c) < 0.40 * ibi0
            )
            if aligned and substantive and not is_pre_db_grace:
                supported_times.append(t_c)
        if not supported_times:
            return grid
        t_sup_first = min(supported_times)
        sup_stop_thresh = max(t_sup_first + float(stop_tol_beats) * ibi0, min_allowed_t)
        prep_sup: List[float] = []
        cur_s = b0
        while cur_s > sup_stop_thresh and len(prep_sup) < int(max_prepend):
            nxt_s = cur_s - ibi0
            if nxt_s < min_allowed_t:
                break
            cur_s = nxt_s
            prep_sup.append(cur_s)
        if not prep_sup:
            return grid
        prep_sup.reverse()
        prep = prep_sup

    def _build_prepended(prep_slice: Sequence[float]) -> BeatGridV2:
        n_add = len(prep_slice)
        new_beats = list(prep_slice) + list(grid.beats_sec)
        new_dbs = [int(di) + n_add for di in grid.downbeat_indices]
        extra_bars = 0
        if new_dbs:
            while new_dbs[0] >= bpb0:
                new_dbs.insert(0, new_dbs[0] - bpb0)
                extra_bars += 1

        new_segs = list(grid.metre_segments)
        if extra_bars > 0 and new_segs:
            shifted: List[MetreSegment] = []
            for idx_s, seg in enumerate(new_segs):
                if idx_s == 0:
                    shifted.append(replace(seg, start_bar=0, end_bar=seg.end_bar + extra_bars))
                else:
                    shifted.append(
                        replace(seg, start_bar=seg.start_bar + extra_bars, end_bar=seg.end_bar + extra_bars)
                    )
            new_segs = shifted

        new_confs = ([0.5] * n_add + list(grid.beat_confidences)) if grid.beat_confidences else []
        new_debug = dict(grid.debug)
        new_debug["prepended_opening_beats"] = float(n_add)
        return BeatGridV2(
            beats_sec=new_beats,
            downbeat_indices=new_dbs,
            metre_segments=new_segs,
            pickup_beats=new_dbs[0] if new_dbs else 0,
            tempo_bpm_median=grid.tempo_bpm_median,
            beat_confidences=new_confs,
            locks=list(grid.locks),
            debug=new_debug,
        )

    # Trim leading prepended beats if any span lock forbids earlier segment coverage
    while prep:
        cand = _build_prepended(prep)
        if not eff_locks or _respects_user_locks(
            cand,
            eff_locks,
            reference_grid=reference_grid,
            require_tempo_evidence=require_tempo_evidence,
        ):
            return cand
        prep = prep[1:]
    return grid

"""Global bounded semi-Markov Viterbi reconciler + bar-level written-TS resolver + M3 override engine.

Python reference implementation matching the exact mathematical objective designed for
our shared Rust core (`rust-plugins/src/reconciler.rs`):
  - Exact prefix no-event log-odds scoring: even frames dropped by candidate thinning contribute
    their `log p_t^0`, preventing beat skipping or subdivision hallucination.
  - Candidate thinning (<= 2,500 frames per 5 min) with reserved M3 user-locked slots.
  - Coarse DP tempo state (12 bins/octave, 8..125 frames/beat) evaluating exact 49-bin incoming IBI
    emissions (divided by training prior) + Huber smoothness + 1-bit non-consecutive fermata flag.
  - Tempo-band-preserving beam (width 16) retaining competing half-octave hypotheses across
    ambiguous passages until cadential/accompaniment evidence resolves them.
  - Post-DP bar-level Viterbi resolving written TS denominators (`2/2` vs `2/4`, `12/16` vs `12/8`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from .vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    IBI_BIN_CENTERS_SEC,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    ibi_sec_to_bin,
    written_ts_quarters_per_beat,
)

try:
    from scorer_reconciler import reconcile_dp_rust as _reconcile_dp_rust
except ImportError:
    _reconcile_dp_rust = None

# Active pulse groupings explored in the main semi-Markov DP (covers >99% of piano repertoire)
DP_GROUPINGS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7)  # 2-sim, 3-sim, 4-sim, 2-cmp, 3-cmp, 4-cmp, 5-sim

# Coarse tempo bins: 12 bins/octave over [8..125] frames (~24..375 BPM)
MIN_IBI_FRAMES: int = 8
MAX_IBI_FRAMES: int = 125
MAX_FERMATA_FRAMES: int = 250


@dataclass(frozen=True)
class ReconcilerConfig:
    max_candidates_per_5min: int = 2500
    beam_width: int = 24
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


def _huber(x: float, delta: float) -> float:
    ax = abs(x)
    if ax <= delta:
        return 0.5 * ax * ax
    return delta * (ax - 0.5 * delta)


def _frames_to_coarse_bin(d_frames: int) -> int:
    """Map frame delta `d_frames` to bin index in [0, 48] (12 bins/octave)."""
    return ibi_sec_to_bin(max(0.10, d_frames * FRAME_HOP_SEC))


def _select_candidates(
    event_probs: np.ndarray,
    subframe: np.ndarray,
    *,
    max_candidates: int,
    locked_frames: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Select bounded beat candidate frame indices (sorted) and exact continuous timestamps.

    Always reserves slots for user-locked frames first, then keeps the top event frame in every
    200 ms (10-frame) block, then fills remaining budget with local beat/downbeat peaks.
    """
    n = len(event_probs)
    p_ev = event_probs[:, 1] + event_probs[:, 2]

    chosen = set()
    for lf in locked_frames:
        if 0 <= lf < n:
            chosen.add(int(lf))

    # 1. Keep highest event proposal in every 160 ms (8-frame) block so fast Presto beats & silent spans remain traversable
    block_size = 8
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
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

    # Trim non-locked candidates if piece is extremely long
    if len(chosen) > max_candidates:
        locked_set = set(int(lf) for lf in locked_frames if 0 <= lf < n)
        unlocked = sorted((t for t in chosen if t not in locked_set), key=lambda t: (-float(p_ev[t]), t))
        keep_n = max(0, max_candidates - len(locked_set))
        chosen = locked_set | set(unlocked[:keep_n])

    cand_frames = np.array(sorted(chosen), dtype=np.int32)
    cand_times = (cand_frames.astype(np.float64) + subframe[cand_frames].astype(np.float64)) * FRAME_HOP_SEC
    return cand_frames, cand_times


def _resolve_written_ts_per_segment(
    beats_sec: Sequence[float],
    downbeat_indices: Sequence[int],
    bar_groupings: Sequence[int],
    written_ts_logits: np.ndarray,
    locks: Sequence[UserOverrideLock],
    cfg: ReconcilerConfig,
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

    # Precompute log-softmax of written_ts_logits at 12.5 Hz
    wts = written_ts_logits.astype(np.float64)
    wts = wts - np.max(wts, axis=-1, keepdims=True)
    wts_lp = wts - np.log(np.sum(np.exp(wts), axis=-1, keepdims=True))
    n_tok = len(wts_lp)

    segments: List[MetreSegment] = []
    for s_bar, e_bar, g_id in raw_runs:
        compat = compatible_written_ts_ids(g_id)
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
            t_lo = max(0, min(n_tok - 1, int(round(tb_s * FRAME_RATE_HZ / M1_STRIDE))))
            t_hi = max(t_lo + 1, min(n_tok, int(round(tb_e * FRAME_RATE_HZ / M1_STRIDE))))
            mlp = np.mean(wts_lp[t_lo:t_hi], axis=0)
            for ci_w, w_id in enumerate(compat):
                bar_lp[bi, ci_w] = float(mlp[w_id])
            for lk in locks:
                if lk.kind == "written_ts" and lk.value is not None:
                    lk_end = lk.end_time_sec if lk.end_time_sec is not None else 1e9
                    if tb_e > lk.time_sec + 1e-6 and tb_s < lk_end - 1e-6 and int(lk.value) in compat:
                        bar_locked[bi] = compat.index(int(lk.value))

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


def _parse_user_locks(
    locks: Sequence[UserOverrideLock],
    n_frames: int,
) -> Tuple[
    Dict[int, float],
    Dict[int, float],
    List[Tuple[int, int, int]],
    List[Tuple[int, int, float]],
]:
    locked_db_frames: Dict[int, float] = {}
    locked_beat_frames: Dict[int, float] = {}
    grouping_locks: List[Tuple[int, int, int]] = []
    tempo_scale_locks: List[Tuple[int, int, float]] = []

    for lk in locks:
        f_exact = lk.time_sec * FRAME_RATE_HZ
        f_idx = max(0, min(n_frames - 1, int(round(f_exact))))
        f_end = (
            max(f_idx + 1, min(n_frames, int(round(lk.end_time_sec * FRAME_RATE_HZ))))
            if lk.end_time_sec is not None
            else n_frames
        )
        if lk.kind == "downbeat":
            locked_db_frames[f_idx] = lk.time_sec
        elif lk.kind == "beat":
            locked_beat_frames[f_idx] = lk.time_sec
        elif lk.kind == "grouping" and lk.value is not None:
            grouping_locks.append((f_idx, f_end, int(lk.value)))
        elif lk.kind == "tempo_scale" and lk.value is not None:
            tempo_scale_locks.append((f_idx, f_end, float(lk.value)))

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
) -> BeatGridV2:
    segments = _resolve_written_ts_per_segment(
        beats_sec, downbeat_indices, bar_groupings, wts_logits, locks, config
    )
    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64)) if len(beats_sec) > 1 else np.array([0.5])
    bpm = 60.0 / max(float(np.median(ibis)), 1e-3)

    return BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=downbeat_indices,
        metre_segments=segments,
        pickup_beats=downbeat_indices[0] if downbeat_indices else 0,
        tempo_bpm_median=float(bpm),
        beat_confidences=beat_confs,
        locks=list(locks),
        debug={
            "dp_score": float(best_end_sc),
            "num_candidates": float(num_c),
            "num_beats": float(len(beats_sec)),
            "num_bars": float(len(downbeat_indices)),
            "num_segments": float(len(segments)),
        },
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
            `grouping_logits`, `written_ts_logits`, `ts_change_probs`).
        locks: Optional Milestone 3 user override locks (`downbeat`, `beat`, `grouping`, `tempo_scale`, `written_ts`).
        use_rust: Dispatch DP decoding to the compiled `scorer_reconciler` Rust extension when available.
    """
    n_frames = len(emissions["event_probs"])
    if n_frames < 20:
        return BeatGridV2([], [], [MetreSegment(0, 1, 2, 0, 1.0)])

    locked_db_frames, locked_beat_frames, grouping_locks, tempo_scale_locks = _parse_user_locks(
        locks, n_frames
    )

    phase_raw = emissions.get("phase_sc")
    if phase_raw is not None:
        phase_arr = np.asarray(phase_raw)
        if phase_arr.ndim != 2 or phase_arr.shape != (n_frames, 2):
            raise ValueError(f"phase_sc expected shape ({n_frames}, 2), got {phase_arr.shape}")
        phase_raw = phase_arr
    if use_rust and _reconcile_dp_rust is not None:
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
            max_candidates_per_5min=config.max_candidates_per_5min,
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
        )

    event_probs = np.clip(emissions["event_probs"].astype(np.float64), 1e-6, 1.0)
    ibi_probs = np.clip(emissions["ibi_probs"].astype(np.float64), 1e-6, 1.0)
    subframe = emissions["subframe"].astype(np.float64)
    grp_logits = emissions["grouping_logits"].astype(np.float64)
    wts_logits = emissions["written_ts_logits"].astype(np.float64)
    chg_probs = np.clip(emissions["ts_change_probs"].astype(np.float64), 1e-5, 1.0 - 1e-5)

    # Normalized grouping log-probs at 12.5 Hz + soft piece-level prior when unlocked
    grp_shift = grp_logits - np.max(grp_logits, axis=-1, keepdims=True)
    grp_lp = grp_shift - np.log(np.sum(np.exp(grp_shift), axis=-1, keepdims=True))
    n_tok = len(grp_lp)
    mean_grp = np.mean(grp_lp, axis=0)
    if not grouping_locks:
        grp_p_shift = (grp_lp + mean_grp[None, :])
        grp_p_shift = grp_p_shift - np.max(grp_p_shift, axis=-1, keepdims=True)
        grp_lp = grp_p_shift - np.log(np.sum(np.exp(grp_p_shift), axis=-1, keepdims=True))
    phase_sc = phase_raw.astype(np.float64) if phase_raw is not None else None

    # Log probabilities & exact prefix sum of no-event log-probabilities
    log_p0 = np.log(event_probs[:, 0])
    log_p1 = np.log(event_probs[:, 1])
    log_p2 = np.log(event_probs[:, 2])
    # Relative log-odds vs all-no-event baseline:
    # Score(sequence) - sum(log p0) = sum_{beat t} (log p_t^{c_t} - log p_t^0) + transition_terms!
    # Notice: subtracting the constant sum_{u=0}^{N-1} log p_u^0 is mathematically IDENTICAL
    # to exact prefix-sum scoring P(t-1) - P(s) + log p_t^{c_t}, and keeps all numbers well-conditioned!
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

    # Candidate thinning proportional to duration (<= 2,500 per 5 min)
    dur_min = max(0.5, (n_frames * FRAME_HOP_SEC) / 60.0)
    max_cands = max(300, int(round(config.max_candidates_per_5min * (dur_min / 5.0))))
    cand_frames, cand_times = _select_candidates(
        event_probs, subframe, max_candidates=max_cands, locked_frames=all_locked_frames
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
        if lg not in active_groupings:
            active_groupings.append(lg)

    # Precompute mandatory lock indices in cand_frames
    cand_is_locked_db = np.array([int(f) in locked_db_frames for f in cand_frames], dtype=bool)
    cand_is_locked_beat = np.array([int(f) in locked_beat_frames for f in cand_frames], dtype=bool)
    locked_cand_positions = [ci for ci in range(num_c) if cand_is_locked_db[ci] or cand_is_locked_beat[ci]]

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
    # Store per candidate `ci`: dict[state_key -> (score, prev_cand_idx, prev_state_key)]
    dp: List[Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]] = [
        {} for _ in range(num_c)
    ]

    # Precompute nominal opening tempo bins from first 30 s IBI mass (seeding multiple half-octave bands!)
    init_window = min(n_frames, int(30.0 * FRAME_RATE_HZ))
    init_ibi = np.mean(ibi_probs[:init_window], axis=0)
    seed_bins = sorted(set(int(b) for b in np.argsort(init_ibi)[-8:] if 8 <= int(round(IBI_BIN_CENTERS_SEC[b] * FRAME_RATE_HZ)) <= 125))
    if not seed_bins:
        seed_bins = [18, 24, 30]

    # Seed opening states across early candidates (within first 3.5 s, or up to first user lock)
    first_lock_ci = locked_cand_positions[0] if locked_cand_positions else num_c
    seed_end_frame = int(3.5 * FRAME_RATE_HZ)
    for ci in range(num_c):
        f = int(cand_frames[ci])
        if ci > first_lock_ci:
            break
        if f > seed_end_frame and ci < first_lock_ci:
            continue
        allowed_g = allowed_groupings_at(f)
        tok = min(n_tok - 1, f // M1_STRIDE)
        for m in allowed_g:
            bpb = PULSE_GROUPING_BEATS_PER_BAR[m]
            g_score = config.grouping_weight * float(grp_lp[tok, m])
            for phi in range(bpb):
                if cand_is_locked_db[ci] and phi != 0:
                    continue
                ev_sc = float(lo_db[f] if phi == 0 else lo_beat[f])
                for k in seed_bins:
                    st = (k, m, phi, 0)
                    sc = ev_sc + g_score - 0.02 * (f / FRAME_RATE_HZ)
                    prev = dp[ci].get(st)
                    if prev is None or sc > prev[0]:
                        dp[ci][st] = (sc, -1, None)

    def _encode_st(st: Tuple[int, int, int, int]) -> int:
        k, m, phi, ff = st
        return ((k * NUM_PULSE_GROUPINGS + m) * 8 + phi) * 2 + ff

    # Beam pruning helper preserving best state per tempo band (k // 6) AND per grouping (m),
    # with explicit total ordering (-score, encoded_state) matching Rust bit-for-bit even on ties.
    def prune_beam(
        states: Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]
    ) -> Dict[Tuple[int, int, int, int], Tuple[float, int, Optional[Tuple[int, int, int, int]]]]:
        if len(states) <= config.beam_width:
            return {st: states[st] for st in sorted(states.keys(), key=_encode_st)}
        by_band: Dict[int, Tuple[float, int, Tuple[int, int, int, int]]] = {}
        by_grp: Dict[int, Tuple[float, int, Tuple[int, int, int, int]]] = {}
        for st, (sc, _, _) in states.items():
            band = st[0] // 6
            m_g = st[1]
            enc = _encode_st(st)
            cur = by_band.get(band)
            if cur is None or sc > cur[0] or (sc == cur[0] and enc < cur[1]):
                by_band[band] = (sc, enc, st)
            cur_g = by_grp.get(m_g)
            if cur_g is None or sc > cur_g[0] or (sc == cur_g[0] and enc < cur_g[1]):
                by_grp[m_g] = (sc, enc, st)
        kept = set()
        for _sc, _enc, st in sorted(by_band.values(), key=lambda x: (-x[0], x[1])):
            if len(kept) >= config.beam_width:
                break
            kept.add(st)
        for _sc, _enc, st in sorted(by_grp.values(), key=lambda x: (-x[0], x[1])):
            if len(kept) >= config.beam_width:
                break
            kept.add(st)
        if len(kept) < config.beam_width:
            ranked = sorted(states.items(), key=lambda kv: (-kv[1][0], _encode_st(kv[0])))
            for st, _ in ranked:
                if len(kept) >= config.beam_width:
                    break
                kept.add(st)
        return {st: states[st] for st in sorted(kept, key=_encode_st)}

    # Forward semi-Markov DP over candidate frames
    # Use pointer `next_lock_ptr` so no transition ever jumps OVER a user-locked candidate!
    lock_ptr = 0
    for ci in range(num_c):
        if lock_ptr < len(locked_cand_positions) and locked_cand_positions[lock_ptr] < ci:
            lock_ptr += 1
        next_mandatory_ci = (
            locked_cand_positions[lock_ptr + 1]
            if (lock_ptr < len(locked_cand_positions) and locked_cand_positions[lock_ptr] == ci and lock_ptr + 1 < len(locked_cand_positions))
            else (locked_cand_positions[lock_ptr] if lock_ptr < len(locked_cand_positions) and locked_cand_positions[lock_ptr] > ci else num_c)
        )

        states_ci = prune_beam(dp[ci])
        dp[ci] = states_ci
        if not states_ci:
            continue

        f_s = int(cand_frames[ci])
        t_scale = tempo_scale_at(f_s)

        # Pre-gather candidate destinations cj > ci within [MIN_IBI_FRAMES, MAX_FERMATA_FRAMES],
        # never skipping over a mandatory user lock!
        max_cj = min(num_c - 1, next_mandatory_ci)
        dest_by_bin: Dict[int, List[Tuple[float, int, int, float]]] = {}  # k' -> [(rank_score, cj, d_frames, ph_term)]
        fermata_dests: List[Tuple[float, int, int]] = []

        cj = ci + 1
        while cj <= max_cj:
            f_t = int(cand_frames[cj])
            d = f_t - f_s
            if d > MAX_FERMATA_FRAMES:
                break
            if d >= MIN_IBI_FRAMES:
                kp = _frames_to_coarse_bin(int(round(d * t_scale)))
                ev_max = max(float(lo_beat[f_t]), float(lo_db[f_t]))
                if d <= MAX_IBI_FRAMES:
                    ibi_sc = config.ibi_weight * float(log_ibi_ratio[f_t, kp])
                    if phase_sc is not None and config.phase_weight > 0.0:
                        f14 = f_s + d // 4
                        f12 = f_s + d // 2
                        f34 = f_s + (3 * d) // 4
                        ph_term = (
                            config.phase_weight
                            * (float(phase_sc[f14, 0]) - float(phase_sc[f12, 1]) - float(phase_sc[f34, 0]))
                            / 3.0
                        )
                    else:
                        ph_term = 0.0
                    rank_sc = ev_max + ibi_sc + ph_term
                    lst = dest_by_bin.setdefault(kp, [])
                    lst.append((rank_sc, cj, d, ph_term))
                else:
                    fermata_dests.append((ev_max, cj, d))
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
            fermata_dests.sort(reverse=True)
            top_f = fermata_dests[:2]
            if next_mandatory_ci <= max_cj:
                for item in fermata_dests[2:]:
                    if item[1] == next_mandatory_ci:
                        top_f.append(item)
                        break
            fermata_dests = top_f

        for st, (cur_sc, _, _) in states_ci.items():
            k, m, phi, fermata_flag = st
            bpb = PULSE_GROUPING_BEATS_PER_BAR[m]
            next_phi = (phi + 1) % bpb

            # Normal transitions: k' in [k-3, k+3]
            for kp in range(max(0, k - 3), min(NUM_IBI_BINS, k + 4)):
                dests = dest_by_bin.get(kp)
                if not dests:
                    continue
                smooth_pen = config.huber_weight * _huber(float(kp - k), config.huber_delta_bins)
                for _rank, cj_idx, d, ph_term in dests:
                    f_t = int(cand_frames[cj_idx])
                    tok_t = min(n_tok - 1, f_t // M1_STRIDE)
                    ibi_term = config.ibi_weight * float(log_ibi_ratio[f_t, kp])

                    if next_phi == 0:
                        cand_ms = allowed_groupings_at(f_t)
                        ev_term = float(lo_db[f_t])
                        for m_next in cand_ms:
                            grp_term = config.grouping_weight * float(grp_lp[tok_t, m_next]) * (float(d) * FRAME_HOP_SEC)
                            if m_next != m:
                                chg_p = float(chg_probs[tok_t])
                                chg_pen = config.metre_change_cost * (1.0 - 0.20 * chg_p)
                                if any(lo_f <= f_t < hi_f and lg == m_next for lo_f, hi_f, lg in grouping_locks):
                                    chg_pen = 0.0
                            else:
                                chg_pen = 0.0
                            new_sc = cur_sc + ev_term + ibi_term + grp_term + ph_term - smooth_pen - chg_pen
                            new_st = (kp, m_next, 0, 0)
                            prev = dp[cj_idx].get(new_st)
                            if prev is None or new_sc > prev[0]:
                                dp[cj_idx][new_st] = (new_sc, ci, st)
                    else:
                        if not cand_is_locked_db[cj_idx]:
                            ev_term = float(lo_beat[f_t])
                            grp_term = config.grouping_weight * float(grp_lp[tok_t, m]) * (float(d) * FRAME_HOP_SEC)
                            new_sc = cur_sc + ev_term + ibi_term + grp_term + ph_term - smooth_pen
                            new_st = (kp, m, next_phi, 0)
                            prev = dp[cj_idx].get(new_st)
                            if prev is None or new_sc > prev[0]:
                                dp[cj_idx][new_st] = (new_sc, ci, st)
                        # Penalized bar-phase resync (recovers downbeat phase after a beat slip without switching metre;
                        # requires phi >= 1 so consecutive 1-beat bars are never emitted under multi-beat metres)
                        if phi >= 1 and config.phase_resync_cost < 1e8:
                            m_resync = m
                            for lo_f, hi_f, lg in grouping_locks:
                                if lo_f <= f_t < hi_f:
                                    m_resync = lg
                                    break
                            ev_term = float(lo_db[f_t])
                            grp_term = config.grouping_weight * float(grp_lp[tok_t, m_resync]) * (float(d) * FRAME_HOP_SEC)
                            new_sc = cur_sc + ev_term + ibi_term + grp_term + ph_term - smooth_pen - config.phase_resync_cost
                            new_st = (kp, m_resync, 0, 0)
                            prev = dp[cj_idx].get(new_st)
                            if prev is None or new_sc > prev[0]:
                                dp[cj_idx][new_st] = (new_sc, ci, st)

            # Non-consecutive fermata edges (1.25x..2.55x nominal IBI, carrying old k forward)
            # Search BOTH normal-range bins beyond k+3 (covering ordinary fermatas at 0.4-1.0s IBI!)
            # AND >MAX_IBI_FRAMES destinations (`fermata_dests`).
            if fermata_flag == 0:
                nom_d = IBI_BIN_CENTERS_SEC[k] * FRAME_RATE_HZ
                d_lo = 1.25 * nom_d
                d_hi = 2.55 * nom_d
                for kp_f in range(min(NUM_IBI_BINS, k + 4), min(NUM_IBI_BINS, k + 18)):
                    f_dests_k = dest_by_bin.get(kp_f)
                    if not f_dests_k:
                        continue
                    for _rank, cj_idx, d, _ph in f_dests_k:
                        if not (d_lo <= d <= d_hi):
                            continue
                        f_t = int(cand_frames[cj_idx])
                        if cand_is_locked_db[cj_idx] and next_phi != 0:
                            continue
                        m_next_f = m
                        if next_phi == 0 and grouping_locks:
                            for lo_f, hi_f, lg in grouping_locks:
                                if lo_f <= f_t < hi_f:
                                    m_next_f = lg
                                    break
                        ev_term = float(lo_db[f_t] if next_phi == 0 else lo_beat[f_t])
                        new_sc = cur_sc + ev_term - config.fermata_cost
                        new_st = (k, m_next_f, next_phi, 1)
                        prev = dp[cj_idx].get(new_st)
                        if prev is None or new_sc > prev[0]:
                            dp[cj_idx][new_st] = (new_sc, ci, st)
                for _ev_m, cj_idx, d in fermata_dests:
                    if not (d_lo <= d <= d_hi):
                        continue
                    f_t = int(cand_frames[cj_idx])
                    if cand_is_locked_db[cj_idx] and next_phi != 0:
                        continue
                    m_next_f = m
                    if next_phi == 0 and grouping_locks:
                        for lo_f, hi_f, lg in grouping_locks:
                            if lo_f <= f_t < hi_f:
                                m_next_f = lg
                                break
                    ev_term = float(lo_db[f_t] if next_phi == 0 else lo_beat[f_t])
                    new_sc = cur_sc + ev_term - config.fermata_cost
                    new_st = (k, m_next_f, next_phi, 1)
                    prev = dp[cj_idx].get(new_st)
                    if prev is None or new_sc > prev[0]:
                        dp[cj_idx][new_st] = (new_sc, ci, st)

    # Pick best terminal state across trailing candidates (must be >= last user lock!)
    last_lock_ci = locked_cand_positions[-1] if locked_cand_positions else 0
    end_min_frame = max(0, n_frames - int(4.0 * FRAME_RATE_HZ))
    best_end_sc = -1e18
    best_end_ci = -1
    best_end_st = None

    for ci in range(num_c - 1, last_lock_ci - 1, -1):
        if int(cand_frames[ci]) < end_min_frame and ci > last_lock_ci and best_end_ci >= 0:
            break
        for st, (sc, _, _) in dp[ci].items():
            tail_pen = 0.02 * ((n_frames - int(cand_frames[ci])) / FRAME_RATE_HZ)
            tot = sc - tail_pen
            if tot > best_end_sc:
                best_end_sc = tot
                best_end_ci = ci
                best_end_st = st

    if best_end_ci < 0 or best_end_st is None:
        # Fallback if contradictory locks made DP infeasible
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

    beats_sec: List[float] = []
    downbeat_indices: List[int] = []
    bar_groupings: List[int] = []
    beat_confs: List[float] = []

    for b_idx, (ci, (k, m, phi, _ff)) in enumerate(path):
        f = int(cand_frames[ci])
        beats_sec.append(float(cand_times[ci]))
        beat_confs.append(float(event_probs[f, 1] + event_probs[f, 2]))
        if phi == 0:
            downbeat_indices.append(b_idx)
            bar_groupings.append(int(m))

    if not downbeat_indices and beats_sec:
        downbeat_indices = [0]
        bar_groupings = [int(path[0][1][1])]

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
    )

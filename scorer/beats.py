"""Rule-based beat, downbeat, tempo map, and metre estimation from symbolic piano events."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import BeatGrid, NoteEvent, PedalInterval, TimeSignature

CANDIDATE_METRES: Tuple[TimeSignature, ...] = (
    TimeSignature(4, 4),
    TimeSignature(3, 4),
    TimeSignature(2, 4),
    TimeSignature(6, 8),
    TimeSignature(9, 8),
)


@dataclass
class _OnsetCluster:
    time: float
    pitches: List[int]
    max_vel: int
    mean_vel: float
    lowest_pitch: int
    salience: float
    downbeat_salience: float
    under_pedal: bool


def _is_under_pedal(t: float, pedals: Sequence[PedalInterval], tol: float = 0.05) -> bool:
    for p in pedals:
        if p.onset_sec - tol <= t <= p.offset_sec + tol:
            return True
    return False


def _pedal_change_near(t: float, pedal_onsets: np.ndarray, tol: float = 0.09) -> bool:
    if pedal_onsets.size == 0:
        return False
    idx = int(np.searchsorted(pedal_onsets, t))
    if idx < pedal_onsets.size and abs(pedal_onsets[idx] - t) <= tol:
        return True
    if idx > 0 and abs(pedal_onsets[idx - 1] - t) <= tol:
        return True
    return False


def build_onset_clusters(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    cluster_tol_sec: float = 0.038,
) -> List[_OnsetCluster]:
    """Group near-simultaneous attacks into onset clusters with beat & downbeat salience."""
    if not notes:
        return []

    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch))
    raw_groups: List[List[NoteEvent]] = [[ordered[0]]]
    anchor = ordered[0].onset_sec
    for n in ordered[1:]:
        if n.onset_sec - anchor <= cluster_tol_sec:
            raw_groups[-1].append(n)
        else:
            raw_groups.append([n])
            anchor = n.onset_sec

    vels = np.array([max(n.velocity for n in g) for g in raw_groups], dtype=np.float64)
    med_vel = float(np.median(vels)) if len(vels) else 64.0
    std_vel = float(np.std(vels)) + 8.0

    # Compute weighted mean onset time per cluster (favoring stronger notes)
    times = []
    for g in raw_groups:
        w = np.array([max(1.0, float(n.velocity)) for n in g], dtype=np.float64)
        ts = np.array([n.onset_sec for n in g], dtype=np.float64)
        times.append(float(np.dot(w, ts) / np.sum(w)))

    pedal_onsets = np.array(sorted(p.onset_sec for p in pedals), dtype=np.float64)

    clusters: List[_OnsetCluster] = []
    prev_bass_pitch: Optional[int] = None
    prev_bass_time: float = -1e9

    for idx, g in enumerate(raw_groups):
        t = times[idx]
        pitches = sorted(n.pitch for n in g)
        lowest = pitches[0]
        max_v = max(n.velocity for n in g)
        mean_v = sum(n.velocity for n in g) / len(g)
        under_ped = _is_under_pedal(t, pedals)

        # Inter-onset gap after this cluster (agogic accent; robust to sustain pedal)
        ioi_after = (times[idx + 1] - t) if (idx + 1 < len(times)) else 0.5
        ioi_before = (t - times[idx - 1]) if idx > 0 else 0.5
        agogic = min(1.5, math.log1p(max(0.0, ioi_after) / 0.18))

        # Duration evidence ONLY when not under sustain pedal
        if not under_ped:
            max_dur = max(n.duration_sec for n in g)
            dur_cue = min(1.0, math.log1p(max_dur / 0.25))
        else:
            dur_cue = 0.0

        # Chord multiplicity & relative velocity
        chord_cue = math.log1p(len(g))
        vel_z = max(-1.0, min(2.5, (max_v - med_vel) / std_vel))
        vel_cue = 0.6 + 0.35 * max(0.0, vel_z)

        # Bass presence and bass-pitch-change cues
        has_bass = lowest <= 55
        bass_change = 0.0
        if has_bass:
            if prev_bass_pitch is None or lowest != prev_bass_pitch or (t - prev_bass_time) > 0.35:
                bass_change = 1.0
                if lowest <= 48:
                    bass_change += 0.4
            prev_bass_pitch = lowest
            prev_bass_time = t

        # Pedal re-attack cue (pianists clear pedal at harmonic/bar boundaries)
        pedal_cue = 0.55 if _pedal_change_near(t, pedal_onsets) else 0.0

        # Beat salience emphasizes chord attacks, velocity, agogic weight, and bass presence
        beat_sal = (
            0.75
            + 0.65 * chord_cue
            + 0.55 * vel_cue
            + 0.45 * agogic
            + 0.20 * dur_cue
            + (0.55 if has_bass else 0.0)
            + 0.35 * bass_change
        )

        # Downbeat salience emphasizes bass changes, low register, chords, pedal changes, gap before
        gap_before_cue = min(0.8, max(0.0, ioi_before - 0.18))
        db_sal = (
            0.40 * chord_cue
            + 0.50 * max(0.0, vel_z)
            + 1.35 * bass_change
            + (0.60 if lowest <= 50 else (0.25 if has_bass else 0.0))
            + 0.65 * pedal_cue
            + 0.30 * agogic
            + 0.25 * gap_before_cue
        )

        clusters.append(
            _OnsetCluster(
                time=t,
                pitches=pitches,
                max_vel=max_v,
                mean_vel=mean_v,
                lowest_pitch=lowest,
                salience=float(beat_sal),
                downbeat_salience=float(db_sal),
                under_pedal=under_ped,
            )
        )

    return clusters


def _tempo_prior(period_sec: float) -> float:
    """Log-normal perceptual tempo prior peaking around ~85 BPM (0.70 s beat period)."""
    if period_sec <= 0.20 or period_sec >= 2.2:
        return -10.0
    # Center at 0.70 s (~86 BPM), sigma = 0.42 (~56..130 BPM within 1 sigma)
    log_err = math.log(period_sec / 0.70)
    return -0.5 * (log_err / 0.42) ** 2


def estimate_candidate_periods(
    clusters: Sequence[_OnsetCluster],
    *,
    min_period: float = 0.26,
    max_period: float = 1.45,
    max_candidates: int = 8,
) -> List[float]:
    """Generate candidate base beat periods (seconds) via onset-salience autocorrelation + IOIs."""
    if len(clusters) < 4:
        return [0.5]

    t0 = clusters[0].time
    t1 = clusters[-1].time
    dur = max(1.0, t1 - t0)
    # Build 100 Hz (10 ms) salience envelope with narrow Gaussian smoothing (sigma = 20 ms)
    fs = 100.0
    n_bins = int(math.ceil(dur * fs)) + 16
    env = np.zeros(n_bins, dtype=np.float64)
    for cl in clusters:
        idx = int(round((cl.time - t0) * fs))
        if 0 <= idx < n_bins:
            env[idx] += cl.salience

    # Smooth with sigma=2 bins (20 ms)
    kx = np.arange(-6, 7, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 2.0) ** 2)
    kern /= kern.sum()
    env = np.convolve(env, kern, mode="same")

    # FFT autocorrelation (fast O(N log N))
    n_fft = 1 << (2 * n_bins - 1).bit_length()
    spec = np.fft.rfft(env, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n_bins]

    lo_lag = max(1, int(round(min_period * fs)))
    hi_lag = min(n_bins - 1, int(round(max_period * fs)))
    if hi_lag <= lo_lag + 2:
        return [0.5]

    lags = np.arange(lo_lag, hi_lag + 1)
    ac_slice = ac[lo_lag : hi_lag + 1].copy()
    ac_max = float(np.max(ac_slice)) if ac_slice.size else 1.0
    if ac_max > 0:
        ac_slice /= ac_max

    # Comb-boost harmonics (period T supported by 2T and 3T) + gentle tempo prior
    comb = np.zeros_like(ac_slice)
    for i, lag in enumerate(lags):
        val = ac_slice[i]
        if 2 * lag < n_bins and ac_max > 0:
            val += 0.45 * (ac[2 * lag] / ac_max)
        if 3 * lag < n_bins and ac_max > 0:
            val += 0.20 * (ac[3 * lag] / ac_max)
        p_sec = lag / fs
        comb[i] = val * math.exp(0.35 * _tempo_prior(p_sec))

    # Find local peaks in comb score
    peaks: List[Tuple[float, float]] = []
    for i in range(1, len(comb) - 1):
        if comb[i] >= comb[i - 1] and comb[i] >= comb[i + 1]:
            peaks.append((float(comb[i]), float(lags[i] / fs)))
    peaks.sort(reverse=True)

    # Deduplicate peaks within 6% ratio and expand harmonic multiples (0.5x, 2x, 1.5x, 2/3x)
    base_periods: List[float] = []
    for _score, p in peaks:
        if all(abs(math.log(p / bp)) > 0.06 for bp in base_periods):
            base_periods.append(p)
        if len(base_periods) >= 4:
            break

    if not base_periods:
        base_periods = [0.5, 0.75]

    expanded: List[float] = []
    for bp in base_periods[:3]:
        for mult in (1.0, 2.0, 0.5, 1.5, 2.0 / 3.0):
            cand = bp * mult
            if min_period <= cand <= max_period:
                if all(abs(math.log(cand / ep)) > 0.055 for ep in expanded):
                    expanded.append(cand)
    # Also ensure top base peaks are present
    for bp in base_periods:
        if min_period <= bp <= max_period and all(abs(math.log(bp / ep)) > 0.055 for ep in expanded):
            expanded.append(bp)

    return expanded[:max_candidates]


def _estimate_local_period_curve(
    clusters: Sequence[_OnsetCluster],
    base_period: float,
    window_sec: float = 12.0,
    hop_sec: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Track slow local tempo drift around `base_period` using windowed autocorrelation."""
    t0 = clusters[0].time
    t1 = clusters[-1].time
    if t1 - t0 < window_sec * 1.2:
        return np.array([t0, t1]), np.array([base_period, base_period])

    fs = 100.0
    n_bins = int(math.ceil((t1 - t0) * fs)) + 16
    env = np.zeros(n_bins, dtype=np.float64)
    for cl in clusters:
        idx = int(round((cl.time - t0) * fs))
        if 0 <= idx < n_bins:
            env[idx] += cl.salience
    kx = np.arange(-5, 6, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 1.8) ** 2)
    kern /= kern.sum()
    env = np.convolve(env, kern, mode="same")

    lo_lag = max(10, int(round(base_period * 0.72 * fs)))
    hi_lag = min(n_bins - 1, int(round(base_period * 1.38 * fs)))
    if hi_lag <= lo_lag + 2:
        return np.array([t0, t1]), np.array([base_period, base_period])

    centers: List[float] = []
    periods: List[float] = []
    win_bins = int(round(window_sec * fs))
    hop_bins = max(1, int(round(hop_sec * fs)))
    lags = np.arange(lo_lag, hi_lag + 1)
    prior_w = np.exp(-0.5 * (np.log((lags / fs) / base_period) / 0.25) ** 2)

    for start in range(0, max(1, n_bins - win_bins // 2), hop_bins):
        end = min(n_bins, start + win_bins)
        seg = env[start:end]
        if seg.size < hi_lag + 4 or float(np.sum(seg)) < 1e-6:
            centers.append(t0 + (start + end) * 0.5 / fs)
            periods.append(base_period)
            continue
        n_fft = 1 << (2 * seg.size - 1).bit_length()
        sp = np.fft.rfft(seg, n=n_fft)
        ac = np.fft.irfft(sp * np.conj(sp), n=n_fft)
        scores = ac[lo_lag : hi_lag + 1] * prior_w
        best_lag = int(lags[int(np.argmax(scores))])
        centers.append(t0 + (start + end) * 0.5 / fs)
        periods.append(best_lag / fs)

    arr_p = np.array(periods, dtype=np.float64)
    # 3-point median filter for robustness against local ornaments/fermatas
    if arr_p.size >= 3:
        smoothed = arr_p.copy()
        for i in range(1, arr_p.size - 1):
            smoothed[i] = float(np.median(arr_p[i - 1 : i + 2]))
        arr_p = smoothed

    return np.array(centers, dtype=np.float64), arr_p


def _track_beats_dp(
    clusters: Sequence[_OnsetCluster],
    base_period: float,
    *,
    tempo_penalty: float = 55.0,
    smooth_penalty: float = 28.0,
) -> Tuple[List[float], List[float], List[float]]:
    """Track beat times using Ellis-style DP directly over onset clusters + silence filler nodes.

    Returns `(beats_sec, beat_salience, beat_db_salience)`.
    """
    if not clusters:
        return [], [], []

    t_centers, p_curve = _estimate_local_period_curve(clusters, base_period)

    def local_period(t: float) -> float:
        return float(np.interp(t, t_centers, p_curve))

    # Build DP node list: real onset clusters + regular virtual filler nodes (spacing <= 0.33 * T)
    # so syncopated/unplayed beats in dense passages still have a zero-salience candidate node.
    node_t: List[float] = []
    node_sal: List[float] = []
    node_db: List[float] = []

    for idx, cl in enumerate(clusters):
        if idx > 0:
            prev_t = clusters[idx - 1].time
            gap = cl.time - prev_t
            t_loc = local_period(0.5 * (prev_t + cl.time))
            max_step = max(0.12, 0.33 * t_loc)
            if gap > max_step * 1.25:
                n_fill = int(math.floor(gap / max_step))
                for k in range(1, n_fill + 1):
                    ft = prev_t + k * (gap / (n_fill + 1))
                    if prev_t + 0.03 < ft < cl.time - 0.03:
                        node_t.append(ft)
                        node_sal.append(0.0)
                        node_db.append(0.0)
        node_t.append(cl.time)
        node_sal.append(cl.salience)
        node_db.append(cl.downbeat_salience)

    # Normalize & cap salience so single chords cannot induce double-beat jumps
    pos_sal = [s for s in node_sal if s > 0]
    sal_scale = float(np.median(pos_sal)) if pos_sal else 1.0
    norm_sal = [min(2.5, s / sal_scale) for s in node_sal]

    n = len(node_t)
    dp = np.full(n, -1e18, dtype=np.float64)
    back = np.full(n, -1, dtype=np.int32)
    prev_ibi = np.full(n, base_period, dtype=np.float64)

    t_start = node_t[0]
    left_ptr = 0

    for j in range(n):
        tj = node_t[j]
        t_loc = local_period(tj)
        min_dt = 0.62 * t_loc
        max_dt = 1.55 * t_loc

        # Allow starting a beat chain anywhere within the first 2.5 beats of the piece
        best_val = norm_sal[j] - 0.15 * max(0.0, (tj - t_start) / t_loc) if (tj - t_start) <= 2.5 * t_loc else -1e18
        best_i = -1
        best_dt = t_loc

        while left_ptr < j and (tj - node_t[left_ptr]) > max_dt:
            left_ptr += 1

        for i in range(left_ptr, j):
            dt = tj - node_t[i]
            if dt < min_dt:
                break
            if dp[i] <= -1e17:
                continue
            log_dev = math.log(dt / t_loc)
            log_smooth = math.log(dt / max(prev_ibi[i], 0.15))
            # Scale beat reward gently by (dt / t_loc) so shorter steps never collect free extra salience
            step_reward = norm_sal[j] * min(1.15, dt / t_loc)
            cand = dp[i] + step_reward - tempo_penalty * (log_dev * log_dev) - smooth_penalty * (log_smooth * log_smooth)
            if cand > best_val:
                best_val = cand
                best_i = i
                best_dt = dt

        dp[j] = best_val
        back[j] = best_i
        prev_ibi[j] = best_dt

    # Pick best ending node within last 2.2 beats of the piece
    t_end = node_t[-1]
    end_t_loc = local_period(t_end)
    best_end = n - 1
    best_end_val = -1e18
    for j in range(n - 1, -1, -1):
        if t_end - node_t[j] > 2.2 * end_t_loc:
            break
        val = dp[j] - 0.15 * max(0.0, (t_end - node_t[j]) / end_t_loc)
        if val > best_end_val:
            best_end_val = val
            best_end = j

    # Backtrack
    idxs: List[int] = []
    cur = best_end
    while cur >= 0:
        idxs.append(cur)
        cur = int(back[cur])
    idxs.reverse()

    beats_sec = [node_t[i] for i in idxs]
    beat_sal = [node_sal[i] for i in idxs]
    beat_db = [node_db[i] for i in idxs]

    # Extrapolate missing leading/trailing beats if piece starts/ends > 0.85 * T outside tracked range
    if len(beats_sec) >= 2:
        ibi0 = max(0.2, beats_sec[1] - beats_sec[0])
        while beats_sec[0] - ibi0 >= clusters[0].time - 0.25 * ibi0:
            beats_sec.insert(0, beats_sec[0] - ibi0)
            beat_sal.insert(0, 0.0)
            beat_db.insert(0, 0.0)
        ibil = max(0.2, beats_sec[-1] - beats_sec[-2])
        while beats_sec[-1] + ibil <= clusters[-1].time + 0.25 * ibil:
            beats_sec.append(beats_sec[-1] + ibil)
            beat_sal.append(0.0)
            beat_db.append(0.0)

    return beats_sec, beat_sal, beat_db


def _score_beat_grid_and_metre(
    clusters: Sequence[_OnsetCluster],
    beats_sec: Sequence[float],
    beat_sal: Sequence[float],
    beat_db: Sequence[float],
) -> Tuple[float, TimeSignature, int, Dict[str, float]]:
    """Score a candidate beat sequence jointly across candidate metres and downbeat phases."""
    if len(beats_sec) < 3:
        return -1e9, TimeSignature(4, 4), 0, {}

    beats = np.asarray(beats_sec, dtype=np.float64)
    ibis = np.diff(beats)
    med_ibi = float(np.median(ibis))

    # Map every cluster to its beat coordinate and accumulate beat/subdivision alignment stats
    cl_times = np.array([c.time for c in clusters], dtype=np.float64)
    cl_sal = np.array([c.salience for c in clusters], dtype=np.float64)
    cl_db = np.array([c.downbeat_salience for c in clusters], dtype=np.float64)
    total_sal = float(np.sum(cl_sal)) + 1e-9

    # Re-aggregate per-beat salience & downbeat features directly from clusters within +/-12% IBI
    n_beats = len(beats)
    agg_sal = np.zeros(n_beats, dtype=np.float64)
    agg_db = np.zeros(n_beats, dtype=np.float64)
    on_beat_sal = 0.0
    on_beat_cnt = 0
    off_beat_sal = 0.0
    off_beat_cnt = 0
    sub_u: List[float] = []
    sub_w: List[float] = []

    for t, sal, dbs in zip(cl_times, cl_sal, cl_db):
        idx = int(np.searchsorted(beats, t)) - 1
        if idx < 0:
            if abs(t - beats[0]) <= 0.13 * med_ibi:
                agg_sal[0] += sal
                agg_db[0] += dbs
                on_beat_sal += sal
                on_beat_cnt += 1
            continue
        if idx >= n_beats - 1:
            if abs(t - beats[-1]) <= 0.13 * med_ibi:
                agg_sal[-1] += sal
                agg_db[-1] += dbs
                on_beat_sal += sal
                on_beat_cnt += 1
            continue
        span = max(beats[idx + 1] - beats[idx], 1e-4)
        u = (t - beats[idx]) / span
        if u <= 0.13:
            agg_sal[idx] += sal
            agg_db[idx] += dbs
            on_beat_sal += sal
            on_beat_cnt += 1
        elif u >= 0.87:
            agg_sal[idx + 1] += sal
            agg_db[idx + 1] += dbs
            on_beat_sal += sal
            on_beat_cnt += 1
        else:
            off_beat_sal += sal
            off_beat_cnt += 1
            sub_u.append(u)
            sub_w.append(sal)

    on_beat_frac = on_beat_sal / total_sal
    active_beat_frac = float(np.mean(agg_sal > 0.0))

    # Mean salience contrast between on-beat attacks and subdivision attacks (tactus vs tatum!)
    mean_on = on_beat_sal / max(1, on_beat_cnt)
    mean_off = off_beat_sal / max(1, off_beat_cnt) if off_beat_cnt > 0 else mean_on
    accent_contrast = (mean_on - mean_off) / (mean_on + mean_off + 1e-6) if off_beat_cnt > 0 else 0.0

    # Grid fit for binary {0, 0.25, 0.5, 0.75} and ternary {0, 1/3, 2/3} subdivisions
    bin_grid_sal = on_beat_sal
    tri_grid_sal = on_beat_sal
    ternary_adv = 0.0
    if sub_u:
        u_arr = np.asarray(sub_u, dtype=np.float64)
        w_arr = np.asarray(sub_w, dtype=np.float64)
        w_sum = float(np.sum(w_arr)) + 1e-9
        d_bin = np.minimum(np.abs(u_arr - 0.5), np.minimum(np.abs(u_arr - 0.25), np.abs(u_arr - 0.75)))
        d_tri = np.minimum(np.abs(u_arr - 1.0 / 3.0), np.abs(u_arr - 2.0 / 3.0))
        bin_sub_sal = float(np.sum(w_arr[d_bin < 0.08]))
        tri_sub_sal = float(np.sum(w_arr[d_tri < 0.08]))
        bin_grid_sal += bin_sub_sal
        tri_grid_sal += tri_sub_sal
        ternary_adv = (tri_sub_sal - bin_sub_sal) / w_sum

    bin_grid_fit = bin_grid_sal / total_sal
    tri_grid_fit = tri_grid_sal / total_sal

    # Per-beat onset cluster density prior: gently disfavors extreme <1 or >7 clusters/beat
    clusters_per_beat = len(clusters) / max(1.0, float(n_beats))
    density_prior = -0.5 * (math.log(max(0.5, clusters_per_beat) / 2.2) / 0.90) ** 2

    # Regularity of tracked IBIs
    ibi_cv = float(np.std(ibis) / (np.mean(ibis) + 1e-6))

    # Base beat-level quality score (octave-fair: relies on grid fit + accent contrast + density + tempo prior)
    beat_score = (
        1.10 * active_beat_frac
        + 1.35 * accent_contrast
        + 0.45 * density_prior
        + 1.35 * _tempo_prior(med_ibi)
        - 0.65 * min(ibi_cv, 0.8)
    )

    # Jointly evaluate candidate metres and downbeat phases
    db_std = float(np.std(agg_db)) + 1e-4
    sal_std = float(np.std(agg_sal)) + 1e-4

    best_total = -1e18
    best_ts = TimeSignature(4, 4)
    best_phase = 0
    best_debug: Dict[str, float] = {}

    for ts in CANDIDATE_METRES:
        bpb = ts.beats_per_bar
        if n_beats < bpb * 2:
            continue

        # Compound vs simple grid fit & subdivision compatibility.
        # Guard against artificial 3x grouping of unaccented binary streams: compound metres
        # only earn a strong ternary bonus when on-beat accents actually exceed off-beat ones.
        if ts.is_compound:
            eff_tri_adv = ternary_adv * (1.0 if accent_contrast > 0.04 else 0.25)
            grid_fit_bonus = 1.65 * tri_grid_fit + 0.65 * eff_tri_adv - 0.22
        else:
            grid_fit_bonus = 1.65 * bin_grid_fit - 0.40 * max(0.0, ternary_adv - 0.12)

        # Mild prior reflecting prevalence in piano repertoire
        metre_prior = {
            (4, 4): 0.12,
            (3, 4): 0.06,
            (2, 4): 0.03,
            (6, 8): 0.04,
            (9, 8): -0.06,
        }.get((ts.numerator, ts.denominator), 0.0)

        for phase in range(bpb):
            db_mask = (np.arange(n_beats) % bpb) == phase
            non_mask = ~db_mask

            db_contrast = (float(np.mean(agg_db[db_mask])) - float(np.mean(agg_db[non_mask]))) / db_std
            sal_contrast = (float(np.mean(agg_sal[db_mask])) - float(np.mean(agg_sal[non_mask]))) / sal_std

            # For 4/4, reward secondary accent on beat 3 vs weak beats 2 & 4
            secondary_bonus = 0.0
            if bpb == 4:
                b3_mask = ((np.arange(n_beats) - phase) % 4) == 2
                weak_mask = (((np.arange(n_beats) - phase) % 4) == 1) | (((np.arange(n_beats) - phase) % 4) == 3)
                if np.any(b3_mask) and np.any(weak_mask):
                    sec = (float(np.mean(agg_db[b3_mask])) - float(np.mean(agg_db[weak_mask]))) / db_std
                    secondary_bonus = 0.25 * sec

            # Slight preference for phase=0 (no pickup) when evidence is close
            pickup_prior = 0.05 if phase == 0 else 0.0

            metre_score = (
                0.85 * db_contrast
                + 0.45 * sal_contrast
                + secondary_bonus
                + grid_fit_bonus
                + metre_prior
                + pickup_prior
            )
            total = beat_score + metre_score
            if total > best_total:
                best_total = total
                best_ts = ts
                best_phase = phase
                best_debug = {
                    "total_score": float(total),
                    "beat_score": float(beat_score),
                    "metre_score": float(metre_score),
                    "on_beat_frac": float(on_beat_frac),
                    "active_beat_frac": float(active_beat_frac),
                    "accent_contrast": float(accent_contrast),
                    "clusters_per_beat": float(clusters_per_beat),
                    "bin_grid_fit": float(bin_grid_fit),
                    "tri_grid_fit": float(tri_grid_fit),
                    "ternary_adv": float(ternary_adv),
                    "db_contrast": float(db_contrast),
                    "med_ibi_sec": float(med_ibi),
                }

    return best_total, best_ts, best_phase, best_debug


def estimate_beats_and_metre(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
) -> BeatGrid:
    """Estimate beat times, downbeats, metre, pickup length, and tempo from notes & pedals."""
    clusters = build_onset_clusters(notes, pedals)
    if len(clusters) < 3:
        t0 = notes[0].onset_sec if notes else 0.0
        t1 = max((n.offset_sec for n in notes), default=t0 + 2.0)
        beats = list(np.arange(t0, t1 + 0.5, 0.5))
        db_idx = list(range(0, len(beats), 4))
        return BeatGrid(
            beats_sec=beats,
            downbeats_sec=[beats[i] for i in db_idx],
            downbeat_indices=db_idx,
            time_signature=TimeSignature(4, 4),
            pickup_beats=0,
            tempo_bpm_median=120.0,
        )

    candidates = estimate_candidate_periods(clusters)
    best_score = -1e18
    best_result: Optional[Tuple[List[float], TimeSignature, int, Dict[str, float]]] = None

    for cand_period in candidates:
        beats_sec, beat_sal, beat_db = _track_beats_dp(clusters, cand_period)
        if len(beats_sec) < 3:
            continue
        score, ts, phase, debug = _score_beat_grid_and_metre(clusters, beats_sec, beat_sal, beat_db)
        if score > best_score:
            best_score = score
            best_result = (beats_sec, ts, phase, debug)

    if best_result is None:
        t0 = clusters[0].time
        t1 = clusters[-1].time
        beats = list(np.arange(t0, t1 + 0.5, 0.5))
        db_idx = list(range(0, len(beats), 4))
        return BeatGrid(
            beats_sec=beats,
            downbeats_sec=[beats[i] for i in db_idx],
            downbeat_indices=db_idx,
            time_signature=TimeSignature(4, 4),
            pickup_beats=0,
            tempo_bpm_median=120.0,
        )

    beats_sec, ts, phase, debug = best_result
    bpb = ts.beats_per_bar
    db_indices = list(range(phase, len(beats_sec), bpb))
    downbeats_sec = [beats_sec[i] for i in db_indices]
    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64))
    med_ibi = float(np.median(ibis)) if len(ibis) else 0.5
    bpm = 60.0 / max(med_ibi, 1e-3)

    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        downbeat_indices=db_indices,
        time_signature=ts,
        pickup_beats=int(phase),
        tempo_bpm_median=float(bpm),
        debug=debug,
    )

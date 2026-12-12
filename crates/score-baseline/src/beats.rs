//! Rule-based beat, downbeat, tempo map, and metre estimation from symbolic piano events.

use std::collections::BTreeMap;

use score_domain::events::{NoteEvent, PedalInterval, TimeSignature};
use score_domain::numeric::{
    argmax_first_f64, cmp_f64_numpy, median_f64, np_interp, round_ties_even, searchsorted_left,
};

pub const CANDIDATE_METRES: [TimeSignature; 5] = [
    TimeSignature {
        numerator: 4,
        denominator: 4,
    },
    TimeSignature {
        numerator: 3,
        denominator: 4,
    },
    TimeSignature {
        numerator: 2,
        denominator: 4,
    },
    TimeSignature {
        numerator: 6,
        denominator: 8,
    },
    TimeSignature {
        numerator: 9,
        denominator: 8,
    },
];

/// An onset cluster of near-simultaneous note attacks with beat and downbeat salience.
#[derive(Debug, Clone, PartialEq)]
pub struct OnsetCluster {
    pub time: f64,
    pub pitches: Vec<i32>,
    pub max_vel: i32,
    pub mean_vel: f64,
    pub lowest_pitch: i32,
    pub salience: f64,
    pub downbeat_salience: f64,
    pub under_pedal: bool,
}

/// Estimated beat/downbeat timeline, metre, and local tempo summary (M1 baseline).
#[derive(Debug, Clone, PartialEq)]
pub struct BeatGrid {
    pub beats_sec: Vec<f64>,
    pub downbeats_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
    pub time_signature: TimeSignature,
    pub pickup_beats: usize,
    pub tempo_bpm_median: f64,
    pub debug: BTreeMap<String, f64>,
}

fn pop_std(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

fn fft_inplace(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = (if inverse { 2.0 } else { -2.0 }) * std::f64::consts::PI / (len as f64);
        let wlen = (angle.cos(), angle.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0f64, 0.0f64);
            for k in 0..half {
                let u = buf[i + k];
                let vr = buf[i + k + half];
                let v = (vr.0 * w.0 - vr.1 * w.1, vr.0 * w.1 + vr.1 * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + half] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

fn autocorrelation_fft(signal: &[f64]) -> Vec<f64> {
    let m = signal.len();
    if m == 0 {
        return Vec::new();
    }
    let shift = usize::BITS - (2 * m - 1).leading_zeros();
    let n_fft = 1usize << shift;
    let mut buf = vec![(0.0f64, 0.0f64); n_fft];
    for (i, &v) in signal.iter().enumerate() {
        buf[i].0 = v;
    }
    fft_inplace(&mut buf, false);
    for c in &mut buf {
        *c = (c.0 * c.0 + c.1 * c.1, 0.0);
    }
    fft_inplace(&mut buf, true);
    buf[..m].iter().map(|c| c.0).collect()
}

fn convolve_same_symmetric(signal: &[f64], kern: &[f64]) -> Vec<f64> {
    let n = signal.len();
    let k_len = kern.len();
    if n == 0 || k_len == 0 {
        return Vec::new();
    }
    let half = (k_len / 2) as isize;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for (kj, &kv) in kern.iter().enumerate() {
            let si = (i as isize) + half - (kj as isize);
            if si >= 0 && (si as usize) < n {
                acc += signal[si as usize] * kv;
            }
        }
        out[i] = acc;
    }
    out
}

fn is_under_pedal(t: f64, pedals: &[PedalInterval], tol: f64) -> bool {
    pedals
        .iter()
        .any(|p| p.onset_sec - tol <= t && t <= p.offset_sec + tol)
}

fn pedal_change_near(t: f64, pedal_onsets: &[f64], tol: f64) -> bool {
    if pedal_onsets.is_empty() {
        return false;
    }
    let idx = searchsorted_left(pedal_onsets, t);
    if idx < pedal_onsets.len() && (pedal_onsets[idx] - t).abs() <= tol {
        return true;
    }
    if idx > 0 && (pedal_onsets[idx - 1] - t).abs() <= tol {
        return true;
    }
    false
}

/// Group near-simultaneous attacks into onset clusters with beat & downbeat salience.
pub fn build_onset_clusters(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    cluster_tol_sec: f64,
) -> Vec<OnsetCluster> {
    if notes.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<&NoteEvent> = notes.iter().collect();
    ordered.sort_by(|a, b| cmp_f64_numpy(a.onset_sec, b.onset_sec).then_with(|| a.pitch.cmp(&b.pitch)));

    let mut raw_groups: Vec<Vec<&NoteEvent>> = vec![vec![ordered[0]]];
    let mut anchor = ordered[0].onset_sec;
    for &n in &ordered[1..] {
        if n.onset_sec - anchor <= cluster_tol_sec {
            raw_groups.last_mut().unwrap().push(n);
        } else {
            raw_groups.push(vec![n]);
            anchor = n.onset_sec;
        }
    }

    let vels: Vec<f64> = raw_groups
        .iter()
        .map(|g| g.iter().map(|n| n.velocity).max().unwrap_or(0) as f64)
        .collect();
    let med_vel = median_f64(&vels).unwrap_or(64.0);
    let std_vel = pop_std(&vels) + 8.0;

    let times: Vec<f64> = raw_groups
        .iter()
        .map(|g| {
            let mut wsum = 0.0f64;
            let mut wt_sum = 0.0f64;
            for n in g {
                let w = (n.velocity as f64).max(1.0);
                wsum += w;
                wt_sum += w * n.onset_sec;
            }
            wt_sum / wsum
        })
        .collect();

    let mut pedal_onsets: Vec<f64> = pedals.iter().map(|p| p.onset_sec).collect();
    pedal_onsets.sort_by(|&a, &b| cmp_f64_numpy(a, b));

    let mut clusters = Vec::with_capacity(raw_groups.len());
    let mut prev_bass_pitch: Option<i32> = None;
    let mut prev_bass_time: f64 = -1e9;

    for (idx, g) in raw_groups.iter().enumerate() {
        let t = times[idx];
        let mut pitches: Vec<i32> = g.iter().map(|n| n.pitch).collect();
        pitches.sort_unstable();
        let lowest = pitches[0];
        let max_v = g.iter().map(|n| n.velocity).max().unwrap_or(0);
        let mean_v = (g.iter().map(|n| n.velocity as i64).sum::<i64>() as f64) / (g.len() as f64);
        let under_ped = is_under_pedal(t, pedals, 0.05);

        let ioi_after = if idx + 1 < times.len() {
            times[idx + 1] - t
        } else {
            0.5
        };
        let ioi_before = if idx > 0 { t - times[idx - 1] } else { 0.5 };
        let agogic = (ioi_after.max(0.0) / 0.18).ln_1p().min(1.5);

        let dur_cue = if !under_ped {
            let max_dur = g.iter().map(|n| n.duration_sec()).fold(0.0f64, f64::max);
            (max_dur / 0.25).ln_1p().min(1.0)
        } else {
            0.0
        };

        let chord_cue = (g.len() as f64).ln_1p();
        let vel_z = (((max_v as f64) - med_vel) / std_vel).clamp(-1.0, 2.5);
        let vel_cue = 0.6 + 0.35 * vel_z.max(0.0);

        let has_bass = lowest <= 55;
        let mut bass_change = 0.0f64;
        if has_bass {
            if prev_bass_pitch.is_none()
                || prev_bass_pitch != Some(lowest)
                || (t - prev_bass_time) > 0.35
            {
                bass_change = 1.0;
                if lowest <= 48 {
                    bass_change += 0.4;
                }
            }
            prev_bass_pitch = Some(lowest);
            prev_bass_time = t;
        }

        let pedal_cue = if pedal_change_near(t, &pedal_onsets, 0.09) {
            0.55
        } else {
            0.0
        };

        let beat_sal = 0.75
            + 0.65 * chord_cue
            + 0.55 * vel_cue
            + 0.45 * agogic
            + 0.20 * dur_cue
            + (if has_bass { 0.55 } else { 0.0 })
            + 0.35 * bass_change;

        let gap_before_cue = (ioi_before - 0.18).max(0.0).min(0.8);
        let db_sal = 0.40 * chord_cue
            + 0.50 * vel_z.max(0.0)
            + 1.35 * bass_change
            + (if lowest <= 50 {
                0.60
            } else if has_bass {
                0.25
            } else {
                0.0
            })
            + 0.65 * pedal_cue
            + 0.30 * agogic
            + 0.25 * gap_before_cue;

        clusters.push(OnsetCluster {
            time: t,
            pitches,
            max_vel: max_v,
            mean_vel: mean_v,
            lowest_pitch: lowest,
            salience: beat_sal,
            downbeat_salience: db_sal,
            under_pedal: under_ped,
        });
    }

    clusters
}

#[inline]
fn tempo_prior(period_sec: f64) -> f64 {
    if period_sec <= 0.20 || period_sec >= 2.2 {
        return -10.0;
    }
    let log_err = (period_sec / 0.70).ln();
    -0.5 * (log_err / 0.42).powi(2)
}

fn expand_base_periods(
    base_periods: &[f64],
    min_period: f64,
    max_period: f64,
    max_candidates: usize,
) -> Vec<f64> {
    let mut expanded: Vec<f64> = Vec::new();
    for &bp in base_periods.iter().take(3) {
        for mult in [1.0, 2.0, 0.5, 1.5, 2.0 / 3.0] {
            let cand = bp * mult;
            if min_period <= cand
                && cand <= max_period
                && expanded.iter().all(|&ep| (cand / ep).ln().abs() > 0.055)
            {
                expanded.push(cand);
            }
        }
    }
    for &bp in base_periods {
        if min_period <= bp
            && bp <= max_period
            && expanded.iter().all(|&ep| (bp / ep).ln().abs() > 0.055)
        {
            expanded.push(bp);
        }
    }
    expanded.truncate(max_candidates);
    expanded
}

/// Generate candidate base beat periods (seconds) via onset-salience autocorrelation + IOIs.
pub fn estimate_candidate_periods(
    clusters: &[OnsetCluster],
    min_period: f64,
    max_period: f64,
    max_candidates: usize,
) -> Vec<f64> {
    if clusters.len() < 4 {
        return vec![0.5].into_iter().take(max_candidates).collect();
    }

    let t0 = clusters[0].time;
    let t1 = clusters.last().unwrap().time;
    let dur = (t1 - t0).max(1.0);
    let fs = 100.0f64;
    let n_bins = (dur * fs).ceil() as usize + 16;
    let mut env = vec![0.0f64; n_bins];
    for cl in clusters {
        let idx = round_ties_even((cl.time - t0) * fs) as isize;
        if idx >= 0 && (idx as usize) < n_bins {
            env[idx as usize] += cl.salience;
        }
    }

    let mut kern = [0.0f64; 13];
    let mut ksum = 0.0f64;
    for (i, kx) in (-6..=6).enumerate() {
        let v = (-0.5 * ((kx as f64) / 2.0).powi(2)).exp();
        kern[i] = v;
        ksum += v;
    }
    for v in &mut kern {
        *v /= ksum;
    }
    let env = convolve_same_symmetric(&env, &kern);
    let ac = autocorrelation_fft(&env);

    let lo_lag = (round_ties_even(min_period * fs) as isize).max(1) as usize;
    let hi_lag = (round_ties_even(max_period * fs) as isize)
        .min((n_bins - 1) as isize)
        .max(0) as usize;
    if hi_lag <= lo_lag + 2 {
        return vec![0.5].into_iter().take(max_candidates).collect();
    }

    let lags: Vec<usize> = (lo_lag..=hi_lag).collect();
    let mut ac_slice: Vec<f64> = ac[lo_lag..=hi_lag].to_vec();
    let ac_zero = ac.first().copied().unwrap_or(0.0).max(1e-12);
    let ac_max = ac_slice.iter().copied().reduce(f64::max).unwrap_or(0.0);
    if ac_max <= 1e-9 * ac_zero {
        return expand_base_periods(&[0.5, 0.75], min_period, max_period, max_candidates);
    }
    if ac_max > 0.0 {
        for v in &mut ac_slice {
            *v /= ac_max;
        }
    }

    let mut comb = vec![0.0f64; lags.len()];
    for (i, &lag) in lags.iter().enumerate() {
        let mut val = ac_slice[i];
        if 2 * lag < n_bins && ac_max > 0.0 {
            val += 0.45 * (ac[2 * lag] / ac_max);
        }
        if 3 * lag < n_bins && ac_max > 0.0 {
            val += 0.20 * (ac[3 * lag] / ac_max);
        }
        let p_sec = (lag as f64) / fs;
        comb[i] = val * (0.35 * tempo_prior(p_sec)).exp();
    }

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    if comb.len() >= 3 {
        for i in 1..(comb.len() - 1) {
            if comb[i] >= comb[i - 1] && comb[i] >= comb[i + 1] {
                peaks.push((comb[i], (lags[i] as f64) / fs));
            }
        }
    }
    peaks.sort_by(|a, b| cmp_f64_numpy(b.0, a.0).then_with(|| cmp_f64_numpy(b.1, a.1)));

    let mut base_periods: Vec<f64> = Vec::new();
    for &(_score, p) in &peaks {
        if base_periods.iter().all(|&bp| (p / bp).ln().abs() > 0.06) {
            base_periods.push(p);
        }
        if base_periods.len() >= 4 {
            break;
        }
    }
    if base_periods.is_empty() {
        base_periods = vec![0.5, 0.75];
    }

    expand_base_periods(&base_periods, min_period, max_period, max_candidates)
}

fn estimate_local_period_curve(
    clusters: &[OnsetCluster],
    base_period: f64,
    window_sec: f64,
    hop_sec: f64,
) -> (Vec<f64>, Vec<f64>) {
    let t0 = clusters[0].time;
    let t1 = clusters.last().unwrap().time;
    if t1 - t0 < window_sec * 1.2 {
        return (vec![t0, t1], vec![base_period, base_period]);
    }

    let fs = 100.0f64;
    let n_bins = ((t1 - t0) * fs).ceil() as usize + 16;
    let mut env = vec![0.0f64; n_bins];
    for cl in clusters {
        let idx = round_ties_even((cl.time - t0) * fs) as isize;
        if idx >= 0 && (idx as usize) < n_bins {
            env[idx as usize] += cl.salience;
        }
    }

    let mut kern = [0.0f64; 11];
    let mut ksum = 0.0f64;
    for (i, kx) in (-5..=5).enumerate() {
        let v = (-0.5 * ((kx as f64) / 1.8).powi(2)).exp();
        kern[i] = v;
        ksum += v;
    }
    for v in &mut kern {
        *v /= ksum;
    }
    let env = convolve_same_symmetric(&env, &kern);

    let lo_lag = (round_ties_even(base_period * 0.72 * fs) as isize).max(10) as usize;
    let hi_lag = (round_ties_even(base_period * 1.38 * fs) as isize)
        .min((n_bins - 1) as isize)
        .max(0) as usize;
    if hi_lag <= lo_lag + 2 {
        return (vec![t0, t1], vec![base_period, base_period]);
    }

    let lags: Vec<usize> = (lo_lag..=hi_lag).collect();
    let prior_w: Vec<f64> = lags
        .iter()
        .map(|&lag| (-0.5 * (((lag as f64) / fs / base_period).ln() / 0.25).powi(2)).exp())
        .collect();

    let win_bins = round_ties_even(window_sec * fs).max(0.0) as usize;
    let hop_bins = (round_ties_even(hop_sec * fs) as isize).max(1) as usize;
    let limit = ((n_bins as isize) - ((win_bins / 2) as isize)).max(1) as usize;

    let mut centers = Vec::new();
    let mut periods = Vec::new();
    let mut start = 0usize;
    while start < limit {
        let end = (start + win_bins).min(n_bins);
        let seg = &env[start..end];
        let center_t = t0 + ((start + end) as f64) * 0.5 / fs;
        if seg.len() < hi_lag + 4 || seg.iter().sum::<f64>() < 1e-6 {
            centers.push(center_t);
            periods.push(base_period);
        } else {
            let ac = autocorrelation_fft(seg);
            let ac_zero = ac.first().copied().unwrap_or(0.0).max(1e-12);
            let max_raw_ac = (lo_lag..=hi_lag)
                .map(|lag| ac[lag])
                .fold(f64::NEG_INFINITY, f64::max);
            if max_raw_ac <= 1e-9 * ac_zero {
                centers.push(center_t);
                periods.push(base_period);
            } else {
                let scores: Vec<f64> = (lo_lag..=hi_lag)
                    .enumerate()
                    .map(|(k, lag)| ac[lag] * prior_w[k])
                    .collect();
                let best_k = argmax_first_f64(&scores).unwrap_or(0);
                let best_lag = lags[best_k];
                centers.push(center_t);
                periods.push((best_lag as f64) / fs);
            }
        }
        start += hop_bins;
    }

    if periods.len() >= 3 {
        let mut smoothed = periods.clone();
        for i in 1..(periods.len() - 1) {
            smoothed[i] = median_f64(&periods[(i - 1)..=(i + 1)]).unwrap_or(periods[i]);
        }
        periods = smoothed;
    }

    (centers, periods)
}

/// Track beat times using Ellis-style DP directly over onset clusters + silence filler nodes.
/// Returns `(beats_sec, beat_salience, beat_db_salience)`.
pub fn track_beats_dp(
    clusters: &[OnsetCluster],
    base_period: f64,
    tempo_penalty: f64,
    smooth_penalty: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if clusters.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let (t_centers, p_curve) = estimate_local_period_curve(clusters, base_period, 12.0, 4.0);
    let local_period = |t: f64| -> f64 {
        np_interp(&[t], &t_centers, &p_curve)
            .ok()
            .and_then(|v| v.into_iter().next())
            .unwrap_or(base_period)
    };

    let mut node_t: Vec<f64> = Vec::with_capacity(clusters.len());
    let mut node_sal: Vec<f64> = Vec::with_capacity(clusters.len());
    let mut node_db: Vec<f64> = Vec::with_capacity(clusters.len());

    for (idx, cl) in clusters.iter().enumerate() {
        if idx > 0 {
            let prev_t = clusters[idx - 1].time;
            let gap = cl.time - prev_t;
            let t_loc = local_period(0.5 * (prev_t + cl.time));
            let max_step = (0.33 * t_loc).max(0.12);
            if gap > max_step * 1.25 {
                let n_fill = (gap / max_step).floor() as usize;
                for k in 1..=n_fill {
                    let ft = prev_t + (k as f64) * (gap / ((n_fill + 1) as f64));
                    if prev_t + 0.03 < ft && ft < cl.time - 0.03 {
                        node_t.push(ft);
                        node_sal.push(0.0);
                        node_db.push(0.0);
                    }
                }
            }
        }
        node_t.push(cl.time);
        node_sal.push(cl.salience);
        node_db.push(cl.downbeat_salience);
    }

    let pos_sal: Vec<f64> = node_sal.iter().copied().filter(|&s| s > 0.0).collect();
    let sal_scale = if pos_sal.is_empty() {
        1.0
    } else {
        median_f64(&pos_sal).unwrap_or(1.0)
    };
    let norm_sal: Vec<f64> = node_sal.iter().map(|&s| (s / sal_scale).min(2.5)).collect();

    let n = node_t.len();
    let mut dp = vec![-1e18_f64; n];
    let mut back = vec![-1_i32; n];
    let mut prev_ibi = vec![base_period; n];

    let t_start = node_t[0];
    let mut left_ptr = 0usize;

    for j in 0..n {
        let tj = node_t[j];
        let t_loc = local_period(tj);
        let min_dt = 0.62 * t_loc;
        let max_dt = 1.55 * t_loc;

        let mut best_val = if (tj - t_start) <= 2.5 * t_loc {
            norm_sal[j] - 0.15 * ((tj - t_start) / t_loc).max(0.0)
        } else {
            -1e18_f64
        };
        let mut best_i: i32 = -1;
        let mut best_dt = t_loc;

        while left_ptr < j && (tj - node_t[left_ptr]) > max_dt {
            left_ptr += 1;
        }

        for i in left_ptr..j {
            let dt = tj - node_t[i];
            if dt < min_dt {
                break;
            }
            if dp[i] <= -1e17 {
                continue;
            }
            let log_dev = (dt / t_loc).ln();
            let log_smooth = (dt / prev_ibi[i].max(0.15)).ln();
            let step_reward = norm_sal[j] * (dt / t_loc).min(1.15);
            let cand = dp[i] + step_reward
                - tempo_penalty * (log_dev * log_dev)
                - smooth_penalty * (log_smooth * log_smooth);
            if cand > best_val {
                best_val = cand;
                best_i = i as i32;
                best_dt = dt;
            }
        }

        dp[j] = best_val;
        back[j] = best_i;
        prev_ibi[j] = best_dt;
    }

    let t_end = node_t[n - 1];
    let end_t_loc = local_period(t_end);
    let mut best_end = n - 1;
    let mut best_end_val = -1e18_f64;
    for j in (0..n).rev() {
        if t_end - node_t[j] > 2.2 * end_t_loc {
            break;
        }
        let val = dp[j] - 0.15 * ((t_end - node_t[j]) / end_t_loc).max(0.0);
        if val > best_end_val {
            best_end_val = val;
            best_end = j;
        }
    }

    let mut idxs: Vec<usize> = Vec::new();
    let mut cur = best_end as i32;
    while cur >= 0 {
        let cu = cur as usize;
        idxs.push(cu);
        cur = back[cu];
    }
    idxs.reverse();

    let mut beats_sec: Vec<f64> = idxs.iter().map(|&i| node_t[i]).collect();
    let mut beat_sal: Vec<f64> = idxs.iter().map(|&i| node_sal[i]).collect();
    let mut beat_db: Vec<f64> = idxs.iter().map(|&i| node_db[i]).collect();

    if beats_sec.len() >= 2 {
        let ibi0 = (beats_sec[1] - beats_sec[0]).max(0.2);
        while beats_sec[0] - ibi0 >= clusters[0].time - 0.25 * ibi0 {
            beats_sec.insert(0, beats_sec[0] - ibi0);
            beat_sal.insert(0, 0.0);
            beat_db.insert(0, 0.0);
        }
        let ibil = (beats_sec[beats_sec.len() - 1] - beats_sec[beats_sec.len() - 2]).max(0.2);
        while beats_sec[beats_sec.len() - 1] + ibil <= clusters.last().unwrap().time + 0.25 * ibil
        {
            let next_t = beats_sec[beats_sec.len() - 1] + ibil;
            beats_sec.push(next_t);
            beat_sal.push(0.0);
            beat_db.push(0.0);
        }
    }

    (beats_sec, beat_sal, beat_db)
}

fn score_beat_grid_and_metre(
    clusters: &[OnsetCluster],
    beats_sec: &[f64],
) -> (f64, TimeSignature, usize, BTreeMap<String, f64>) {
    if beats_sec.len() < 3 {
        return (
            -1e9,
            TimeSignature {
                numerator: 4,
                denominator: 4,
            },
            0,
            BTreeMap::new(),
        );
    }

    let ibis: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
    let med_ibi = median_f64(&ibis).unwrap_or(0.5);
    let total_sal = clusters.iter().map(|c| c.salience).sum::<f64>() + 1e-9;

    let n_beats = beats_sec.len();
    let mut agg_sal = vec![0.0f64; n_beats];
    let mut agg_db = vec![0.0f64; n_beats];
    let mut on_beat_sal = 0.0f64;
    let mut on_beat_cnt = 0usize;
    let mut off_beat_sal = 0.0f64;
    let mut off_beat_cnt = 0usize;
    let mut sub_u: Vec<f64> = Vec::new();
    let mut sub_w: Vec<f64> = Vec::new();

    for cl in clusters {
        let t = cl.time;
        let sal = cl.salience;
        let dbs = cl.downbeat_salience;
        let idx = (searchsorted_left(beats_sec, t) as isize) - 1;
        if idx < 0 {
            if (t - beats_sec[0]).abs() <= 0.13 * med_ibi {
                agg_sal[0] += sal;
                agg_db[0] += dbs;
                on_beat_sal += sal;
                on_beat_cnt += 1;
            }
            continue;
        }
        let idx_u = idx as usize;
        if idx_u >= n_beats - 1 {
            if (t - beats_sec[n_beats - 1]).abs() <= 0.13 * med_ibi {
                agg_sal[n_beats - 1] += sal;
                agg_db[n_beats - 1] += dbs;
                on_beat_sal += sal;
                on_beat_cnt += 1;
            }
            continue;
        }
        let span = (beats_sec[idx_u + 1] - beats_sec[idx_u]).max(1e-4);
        let u = (t - beats_sec[idx_u]) / span;
        if u <= 0.13 {
            agg_sal[idx_u] += sal;
            agg_db[idx_u] += dbs;
            on_beat_sal += sal;
            on_beat_cnt += 1;
        } else if u >= 0.87 {
            agg_sal[idx_u + 1] += sal;
            agg_db[idx_u + 1] += dbs;
            on_beat_sal += sal;
            on_beat_cnt += 1;
        } else {
            off_beat_sal += sal;
            off_beat_cnt += 1;
            sub_u.push(u);
            sub_w.push(sal);
        }
    }

    let on_beat_frac = on_beat_sal / total_sal;
    let active_beat_frac =
        (agg_sal.iter().filter(|&&s| s > 0.0).count() as f64) / (n_beats as f64);

    let mean_on = on_beat_sal / (on_beat_cnt.max(1) as f64);
    let mean_off = if off_beat_cnt > 0 {
        off_beat_sal / (off_beat_cnt as f64)
    } else {
        mean_on
    };
    let accent_contrast = if off_beat_cnt > 0 {
        (mean_on - mean_off) / (mean_on + mean_off + 1e-6)
    } else {
        0.0
    };

    let mut bin_grid_sal = on_beat_sal;
    let mut tri_grid_sal = on_beat_sal;
    let mut ternary_adv = 0.0f64;
    if !sub_u.is_empty() {
        let w_sum = sub_w.iter().sum::<f64>() + 1e-9;
        let mut bin_sub_sal = 0.0f64;
        let mut tri_sub_sal = 0.0f64;
        for (&u, &w) in sub_u.iter().zip(sub_w.iter()) {
            let d_bin = (u - 0.5)
                .abs()
                .min((u - 0.25).abs().min((u - 0.75).abs()));
            let d_tri = (u - (1.0 / 3.0)).abs().min((u - (2.0 / 3.0)).abs());
            if d_bin < 0.08 {
                bin_sub_sal += w;
            }
            if d_tri < 0.08 {
                tri_sub_sal += w;
            }
        }
        bin_grid_sal += bin_sub_sal;
        tri_grid_sal += tri_sub_sal;
        ternary_adv = (tri_sub_sal - bin_sub_sal) / w_sum;
    }

    let bin_grid_fit = bin_grid_sal / total_sal;
    let tri_grid_fit = tri_grid_sal / total_sal;

    let clusters_per_beat = (clusters.len() as f64) / (n_beats as f64).max(1.0);
    let density_prior = -0.5 * ((clusters_per_beat.max(0.5) / 2.2).ln() / 0.90).powi(2);

    let mean_ibi = ibis.iter().sum::<f64>() / (ibis.len() as f64);
    let ibi_cv = pop_std(&ibis) / (mean_ibi + 1e-6);

    let beat_score = 1.10 * active_beat_frac
        + 1.35 * accent_contrast
        + 0.45 * density_prior
        + 1.35 * tempo_prior(med_ibi)
        - 0.65 * ibi_cv.min(0.8);

    let db_std = pop_std(&agg_db) + 1e-4;
    let sal_std = pop_std(&agg_sal) + 1e-4;

    let mut best_total = -1e18_f64;
    let mut best_ts = TimeSignature {
        numerator: 4,
        denominator: 4,
    };
    let mut best_phase = 0usize;
    let mut best_debug = BTreeMap::new();

    for ts in CANDIDATE_METRES {
        let bpb = ts.beats_per_bar() as usize;
        if n_beats < bpb * 2 {
            continue;
        }

        let grid_fit_bonus = if ts.is_compound() {
            let eff_tri_adv = ternary_adv * (if accent_contrast > 0.04 { 1.0 } else { 0.25 });
            1.65 * tri_grid_fit + 0.65 * eff_tri_adv - 0.22
        } else {
            1.65 * bin_grid_fit - 0.40 * (ternary_adv - 0.12).max(0.0)
        };

        let metre_prior = match (ts.numerator, ts.denominator) {
            (4, 4) => 0.12,
            (3, 4) => 0.06,
            (2, 4) => 0.03,
            (6, 8) => 0.04,
            (9, 8) => -0.06,
            _ => 0.0,
        };

        for phase in 0..bpb {
            let mut db_sum = 0.0f64;
            let mut db_cnt = 0usize;
            let mut non_db_sum = 0.0f64;
            let mut non_db_cnt = 0usize;
            let mut sal_db_sum = 0.0f64;
            let mut sal_non_sum = 0.0f64;

            for b in 0..n_beats {
                if b % bpb == phase {
                    db_sum += agg_db[b];
                    sal_db_sum += agg_sal[b];
                    db_cnt += 1;
                } else {
                    non_db_sum += agg_db[b];
                    sal_non_sum += agg_sal[b];
                    non_db_cnt += 1;
                }
            }
            let db_contrast =
                (db_sum / (db_cnt as f64) - non_db_sum / (non_db_cnt as f64)) / db_std;
            let sal_contrast =
                (sal_db_sum / (db_cnt as f64) - sal_non_sum / (non_db_cnt as f64)) / sal_std;

            let mut secondary_bonus = 0.0f64;
            if bpb == 4 {
                let mut b3_sum = 0.0f64;
                let mut b3_cnt = 0usize;
                let mut wk_sum = 0.0f64;
                let mut wk_cnt = 0usize;
                for b in 0..n_beats {
                    let pos = ((b as isize) - (phase as isize)).rem_euclid(4);
                    if pos == 2 {
                        b3_sum += agg_db[b];
                        b3_cnt += 1;
                    } else if pos == 1 || pos == 3 {
                        wk_sum += agg_db[b];
                        wk_cnt += 1;
                    }
                }
                if b3_cnt > 0 && wk_cnt > 0 {
                    let sec = (b3_sum / (b3_cnt as f64) - wk_sum / (wk_cnt as f64)) / db_std;
                    secondary_bonus = 0.25 * sec;
                }
            }

            let pickup_prior = if phase == 0 { 0.05 } else { 0.0 };
            let metre_score = 0.85 * db_contrast
                + 0.45 * sal_contrast
                + secondary_bonus
                + grid_fit_bonus
                + metre_prior
                + pickup_prior;
            let total = beat_score + metre_score;

            if total > best_total {
                best_total = total;
                best_ts = ts;
                best_phase = phase;
                best_debug.clear();
                best_debug.insert("total_score".to_string(), total);
                best_debug.insert("beat_score".to_string(), beat_score);
                best_debug.insert("metre_score".to_string(), metre_score);
                best_debug.insert("on_beat_frac".to_string(), on_beat_frac);
                best_debug.insert("active_beat_frac".to_string(), active_beat_frac);
                best_debug.insert("accent_contrast".to_string(), accent_contrast);
                best_debug.insert("clusters_per_beat".to_string(), clusters_per_beat);
                best_debug.insert("bin_grid_fit".to_string(), bin_grid_fit);
                best_debug.insert("tri_grid_fit".to_string(), tri_grid_fit);
                best_debug.insert("ternary_adv".to_string(), ternary_adv);
                best_debug.insert("db_contrast".to_string(), db_contrast);
                best_debug.insert("med_ibi_sec".to_string(), med_ibi);
            }
        }
    }

    (best_total, best_ts, best_phase, best_debug)
}

fn fallback_beat_grid(t0: f64, t1: f64) -> BeatGrid {
    let count = ((t1 + 0.5 - t0) / 0.5).ceil().max(0.0) as usize;
    let beats: Vec<f64> = (0..count).map(|i| t0 + 0.5 * (i as f64)).collect();
    let db_idx: Vec<usize> = (0..beats.len()).step_by(4).collect();
    let downbeats_sec: Vec<f64> = db_idx.iter().map(|&i| beats[i]).collect();
    BeatGrid {
        beats_sec: beats,
        downbeats_sec,
        downbeat_indices: db_idx,
        time_signature: TimeSignature {
            numerator: 4,
            denominator: 4,
        },
        pickup_beats: 0,
        tempo_bpm_median: 120.0,
        debug: BTreeMap::new(),
    }
}

/// Estimate beat times, downbeats, metre, pickup length, and tempo from notes & pedals.
pub fn estimate_beats_and_metre(notes: &[NoteEvent], pedals: &[PedalInterval]) -> BeatGrid {
    let clusters = build_onset_clusters(notes, pedals, 0.038);
    if clusters.len() < 3 {
        let t0 = notes.first().map_or(0.0, |n| n.onset_sec);
        let t1 = notes
            .iter()
            .map(|n| n.offset_sec)
            .reduce(f64::max)
            .unwrap_or(t0 + 2.0);
        return fallback_beat_grid(t0, t1);
    }

    let candidates = estimate_candidate_periods(&clusters, 0.26, 1.45, 8);
    let mut best_score = -1e18_f64;
    let mut best_result: Option<(Vec<f64>, TimeSignature, usize, BTreeMap<String, f64>)> = None;

    for cand_period in candidates {
        let (beats_sec, _beat_sal, _beat_db) = track_beats_dp(&clusters, cand_period, 55.0, 28.0);
        if beats_sec.len() < 3 {
            continue;
        }
        let (score, ts, phase, debug) = score_beat_grid_and_metre(&clusters, &beats_sec);
        if score > best_score {
            best_score = score;
            best_result = Some((beats_sec, ts, phase, debug));
        }
    }

    let Some((beats_sec, ts, phase, debug)) = best_result else {
        let t0 = clusters[0].time;
        let t1 = clusters.last().unwrap().time;
        return fallback_beat_grid(t0, t1);
    };

    let bpb = (ts.beats_per_bar().max(1)) as usize;
    let db_indices: Vec<usize> = (phase..beats_sec.len()).step_by(bpb).collect();
    let downbeats_sec: Vec<f64> = db_indices.iter().map(|&i| beats_sec[i]).collect();
    let ibis: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
    let med_ibi = if ibis.is_empty() {
        0.5
    } else {
        median_f64(&ibis).unwrap_or(0.5)
    };
    let bpm = 60.0 / med_ibi.max(1e-3);

    BeatGrid {
        beats_sec,
        downbeats_sec,
        downbeat_indices: db_indices,
        time_signature: ts,
        pickup_beats: phase,
        tempo_bpm_median: bpm,
        debug,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_autocorrelation_matches_direct_sum() {
        let sig = [0.2, 1.5, 0.0, -0.4, 2.1, 0.7, 0.3, 1.1, 0.0, 0.9];
        let fft_ac = autocorrelation_fft(&sig);
        assert_eq!(fft_ac.len(), sig.len());
        for lag in 0..sig.len() {
            let direct: f64 = (0..(sig.len() - lag)).map(|i| sig[i] * sig[i + lag]).sum();
            assert!((fft_ac[lag] - direct).abs() < 1e-11, "lag {lag}: {} vs {direct}", fft_ac[lag]);
        }
    }

    #[test]
    fn local_period_curve_ignores_fft_roundoff_on_sparse_regular_attacks() {
        let notes: Vec<NoteEvent> = (0..16)
            .map(|i| NoteEvent {
                onset_sec: i as f64,
                offset_sec: (i as f64) + 0.1,
                pitch: 60,
                velocity: 64,
                note_id: format!("n{i}"),
            })
            .collect();
        let clusters = build_onset_clusters(&notes, &[], 0.038);
        let (_centers, periods) = estimate_local_period_curve(&clusters, 0.5, 12.0, 4.0);
        for p in periods {
            assert!((p - 0.5).abs() < 1e-12, "expected exact base_period 0.5, got {p}");
        }
    }
}

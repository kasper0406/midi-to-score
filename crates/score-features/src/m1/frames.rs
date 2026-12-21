//! 50 Hz symbolic piano-roll & pre-grid periodicity frame encoder for Model 1.

use score_domain::numeric::{
    argsort_stable_f64, median_f64, median_filter_nearest_1d, np_interp, round_ties_even,
    searchsorted_left,
};
use score_domain::vocabulary::{
    ibi_bin_centers_f32, FRAME_HOP_SEC, FRAME_RATE_HZ, M1_CLUSTER_PERIODICITY_LAGS, M1_INPUT_DIM,
    M1_INPUT_DIM_V13, M1_INPUT_DIM_V7, M1_SLOW_COMB_LAGS, NUM_IBI_BINS, SLOW_COMB_LAGS_50HZ,
    SLOW_COMB_WIN_HALF,
};
use score_domain::{NoteEvent, PedalInterval, ScoreError, ScoreResult};

use crate::MatrixF32;

#[inline]
pub(crate) fn normalize_zero_f32(x: f32) -> f32 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

#[inline]
fn sum_f32_simd8(xs: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    let mut chunks = xs.chunks_exact(8);
    for ch in &mut chunks {
        for j in 0..8 {
            lanes[j] += ch[j];
        }
    }
    for (j, &v) in chunks.remainder().iter().enumerate() {
        lanes[j] += v;
    }
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

#[inline]
fn f32_max_nan_prop(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

#[inline]
fn frame_index_clamped(t_sec: f64, num_frames: usize) -> usize {
    let f = (t_sec * FRAME_RATE_HZ).floor() as isize;
    f.clamp(0, (num_frames - 1) as isize) as usize
}

fn ibi_lags_50hz() -> [usize; NUM_IBI_BINS] {
    let centers = ibi_bin_centers_f32();
    let mut lags = [1usize; NUM_IBI_BINS];
    for (k, &v) in centers.iter().enumerate() {
        let r = round_ties_even((v as f64) * FRAME_RATE_HZ) as isize;
        lags[k] = r.max(1) as usize;
    }
    lags
}

/// Compute sliding-window local mean log-IOI and binary-vs-ternary salience for one sorted note stream.
pub fn compute_stream_ioi_and_bt(
    on_s: &[f64],
    vel_s: &[f32],
    num_frames: usize,
    lo_w: &[usize],
    hi_w: &[usize],
    cluster_gap_sec: f64,
) -> ScoreResult<(Vec<f32>, Vec<f32>)> {
    if on_s.len() != vel_s.len() {
        return Err(ScoreError::InvalidArgument(format!(
            "on_s len ({}) != vel_s len ({})",
            on_s.len(),
            vel_s.len()
        )));
    }
    if lo_w.len() != num_frames || hi_w.len() != num_frames {
        return Err(ScoreError::InvalidArgument(format!(
            "lo_w/hi_w lengths ({}, {}) must equal num_frames ({num_frames})",
            lo_w.len(),
            hi_w.len()
        )));
    }
    for f in 0..num_frames {
        if lo_w[f] > hi_w[f] || hi_w[f] > num_frames {
            return Err(ScoreError::InvalidArgument(format!(
                "invalid window bounds at frame {f}: lo={}, hi={}, num_frames={num_frames}",
                lo_w[f], hi_w[f]
            )));
        }
    }

    let mut loc_ioi = vec![0.0_f32; num_frames];
    let mut loc_bt = vec![0.0_f32; num_frames];
    if num_frames == 0 || on_s.len() < 2 {
        return Ok((loc_ioi, loc_bt));
    }

    let mut grp_starts = Vec::with_capacity(on_s.len());
    grp_starts.push(0usize);
    for i in 0..(on_s.len() - 1) {
        if on_s[i + 1] - on_s[i] > cluster_gap_sec {
            grp_starts.push(i + 1);
        }
    }
    let n_g = grp_starts.len();
    if n_g < 2 {
        return Ok((loc_ioi, loc_bt));
    }

    let mut g_t = Vec::with_capacity(n_g);
    let mut g_f = Vec::with_capacity(n_g);
    let mut g_vel = Vec::with_capacity(n_g);
    let mut g_cnt = Vec::with_capacity(n_g);
    for gi in 0..n_g {
        let start = grp_starts[gi];
        let end = if gi + 1 < n_g {
            grp_starts[gi + 1]
        } else {
            on_s.len()
        };
        let t = on_s[start];
        g_t.push(t);
        g_f.push(frame_index_clamped(t, num_frames));
        let mut mv = vel_s[start];
        for &v in &vel_s[(start + 1)..end] {
            mv = f32_max_nan_prop(mv, v);
        }
        g_vel.push(mv);
        g_cnt.push((end - start) as f32);
    }

    let mut g_ioi = Vec::with_capacity(n_g - 1);
    for gi in 0..(n_g - 1) {
        g_ioi.push(g_t[gi + 1] - g_t[gi]);
    }
    let mut next_ioi = Vec::with_capacity(n_g);
    next_ioi.extend_from_slice(&g_ioi);
    next_ioi.push(*g_ioi.last().unwrap());

    let mut on_imp = vec![0.0_f64; num_frames];
    let mut lioi_imp = vec![0.0_f64; num_frames];
    for gi in 0..n_g {
        let f = g_f[gi];
        on_imp[f] += 1.0;
        let log_ioi = ((next_ioi[gi].max(0.03) / 0.35).log2() / 3.0).clamp(-1.0, 1.0);
        lioi_imp[f] += log_ioi;
    }

    let mut cs_on = vec![0.0_f64; num_frames + 1];
    let mut cs_l = vec![0.0_f64; num_frames + 1];
    for f in 0..num_frames {
        cs_on[f + 1] = cs_on[f] + on_imp[f];
        cs_l[f + 1] = cs_l[f] + lioi_imp[f];
    }

    // Combine consecutive IOI ratios (2:1 / 4:1 vs 3:1 / 3:2) with isochronous 2-step vs 3-step accent periodicity
    let mut bt_group = vec![0.0_f64; n_g];
    if n_g >= 3 {
        for i in 0..(n_g - 2) {
            let ratio = (g_ioi[i + 1].max(0.03) / g_ioi[i].max(0.03)).log2();
            let ar = ratio.abs();
            let is_bin = if (ar - 1.0).abs() < 0.22 || (ar - 2.0).abs() < 0.22 {
                1.0
            } else {
                0.0
            };
            let is_ter = if (ar - 1.585).abs() < 0.22 || (ar - 0.585).abs() < 0.18 {
                1.0
            } else {
                0.0
            };
            bt_group[i + 1] += 0.65 * (is_bin - is_ter);
        }
    }

    if n_g >= 7 {
        let mut acc = Vec::with_capacity(n_g);
        let mut cs_a = vec![0.0_f64; n_g + 1];
        for gi in 0..n_g {
            let a = (g_vel[gi] as f64)
                + 0.25 * (g_cnt[gi].ln_1p() as f64)
                + 0.35 * ((next_ioi[gi].max(0.03) / 0.25).log2()).clamp(-1.0, 1.5);
            acc.push(a);
            cs_a[gi + 1] = cs_a[gi] + a;
        }
        let mut acc_c = Vec::with_capacity(n_g);
        let mut sq_sum = 0.0_f64;
        for gi in 0..n_g {
            let alo = gi.saturating_sub(2);
            let ahi = (gi + 3).min(n_g);
            let c = acc[gi] - (cs_a[ahi] - cs_a[alo]) / ((ahi - alo) as f64);
            sq_sum += c * c;
            acc_c.push(c);
        }
        let rms = (sq_sum / (n_g as f64)).sqrt();
        if rms > 1e-4 {
            let an: Vec<f64> = acc_c.into_iter().map(|c| c / rms).collect();
            for gi in 0..n_g {
                let sim2 = if gi >= 2 && gi + 2 < n_g {
                    0.5 * (an[gi] * an[gi - 2] + an[gi] * an[gi + 2])
                } else {
                    0.0
                };
                let sim3 = if gi >= 3 && gi + 3 < n_g {
                    0.5 * (an[gi] * an[gi - 3] + an[gi] * an[gi + 3])
                } else {
                    0.0
                };
                bt_group[gi] += 0.35 * (sim2 - sim3).clamp(-1.0, 1.0);
            }
        }
    }

    let mut bt_imp = vec![0.0_f64; num_frames];
    for gi in 0..n_g {
        bt_imp[g_f[gi]] += bt_group[gi];
    }
    let mut cs_bt = vec![0.0_f64; num_frames + 1];
    for f in 0..num_frames {
        cs_bt[f + 1] = cs_bt[f] + bt_imp[f];
    }

    for f in 0..num_frames {
        let lo = lo_w[f];
        let hi = hi_w[f];
        let cnt_w = (cs_on[hi] - cs_on[lo]).max(1.0);
        loc_ioi[f] = normalize_zero_f32((((cs_l[hi] - cs_l[lo]) / cnt_w).clamp(-1.0, 1.0)) as f32);
        loc_bt[f] = normalize_zero_f32((((cs_bt[hi] - cs_bt[lo]) / cnt_w).clamp(-1.0, 1.0)) as f32);
    }

    Ok((loc_ioi, loc_bt))
}

/// Compute rubato-invariant onset-cluster-index periodicity (lags `1..=num_lags`) projected to 50 Hz frames.
pub fn compute_cluster_index_periodicity(
    g_t: &[f64],
    g_max_vel: &[f32],
    g_lo_pit: &[f64],
    next_ioi: &[f64],
    med_g_ioi: &[f64],
    frame_times: &[f64],
    num_lags: usize,
) -> ScoreResult<MatrixF32> {
    let n_g = g_t.len();
    if g_max_vel.len() != n_g
        || g_lo_pit.len() != n_g
        || next_ioi.len() != n_g
        || med_g_ioi.len() != n_g
    {
        return Err(ScoreError::InvalidArgument(
            "cluster arrays g_t, g_max_vel, g_lo_pit, next_ioi, med_g_ioi must have equal length"
                .to_string(),
        ));
    }

    let num_frames = frame_times.len();
    let mut out = MatrixF32::zeros(num_frames, num_lags);
    if n_g < 4 || num_frames == 0 || num_lags == 0 {
        return Ok(out);
    }

    // 3-dim rubato-invariant cluster descriptor: [velocity, bass pitch delta, relative log-next-IOI]
    let mut sig = Vec::with_capacity(n_g);
    let mut cs_s = vec![[0.0_f64; 3]; n_g + 1];
    for i in 0..n_g {
        let c_vel = g_max_vel[i] as f64;
        let c_dp = if i == 0 {
            0.0
        } else {
            let raw_dp = ((g_lo_pit[i] - g_lo_pit[i - 1]) / 12.0).clamp(-2.0, 2.0);
            let bass_w = if g_lo_pit[i] < 55.0 { 1.4 } else { 0.7 };
            raw_dp * bass_w
        };
        let c_lioi = (next_ioi[i].max(0.03) / med_g_ioi[i].max(0.03))
            .log2()
            .clamp(-2.0, 2.0);
        let row = [c_vel, c_dp, c_lioi];
        sig.push(row);
        for d in 0..3 {
            cs_s[i + 1][d] = cs_s[i][d] + row[d];
        }
    }

    let w_norm = 12usize;
    let mut sig_c = Vec::with_capacity(n_g);
    let mut cs_s2 = vec![[0.0_f64; 3]; n_g + 1];
    for i in 0..n_g {
        let lo = i.saturating_sub(w_norm);
        let hi = (i + w_norm + 1).min(n_g);
        let cnt = ((hi - lo) as f64).max(1.0);
        let mut row_c = [0.0_f64; 3];
        for d in 0..3 {
            row_c[d] = sig[i][d] - (cs_s[hi][d] - cs_s[lo][d]) / cnt;
            cs_s2[i + 1][d] = cs_s2[i][d] + row_c[d] * row_c[d];
        }
        sig_c.push(row_c);
    }

    let inv_sqrt3 = 1.0_f64 / 3.0_f64.sqrt();
    let mut sig_n = Vec::with_capacity(n_g);
    for i in 0..n_g {
        let lo = i.saturating_sub(w_norm);
        let hi = (i + w_norm + 1).min(n_g);
        let cnt = ((hi - lo) as f64).max(1.0);
        let mut row_n = [0.0_f64; 3];
        for d in 0..3 {
            let rms = (((cs_s2[hi][d] - cs_s2[lo][d]) / cnt).max(1e-6)).sqrt();
            if rms > 1e-3 {
                row_n[d] = (sig_c[i][d] / rms.max(1e-3)) * inv_sqrt3;
            }
        }
        sig_n.push(row_n);
    }

    let g_first = g_t[0];
    let g_last = g_t[n_g - 1];
    let mut in_active = Vec::with_capacity(num_frames);
    for &ft in frame_times {
        let ins = searchsorted_left(g_t, ft);
        let d_left = if ins > 0 {
            (ft - g_t[ins - 1]).abs()
        } else {
            1e9
        };
        let d_right = if ins < n_g {
            (g_t[ins] - ft).abs()
        } else {
            1e9
        };
        in_active.push(ft >= g_first - 0.5 && ft <= g_last + 0.5 && d_left.min(d_right) <= 1.0);
    }

    let w_sm = 6usize;
    let mut sim_sum = vec![0.0_f64; n_g];
    let mut sim_cnt = vec![0.0_f64; n_g];
    let mut raw_lag = vec![0.0_f64; n_g];
    let mut cs_prod = vec![0.0_f64; n_g + 1];
    let mut sm_lag = vec![0.0_f64; n_g];

    for lag in 1..=num_lags {
        if lag >= n_g {
            continue;
        }
        sim_sum.fill(0.0);
        sim_cnt.fill(0.0);
        for i in 0..(n_g - lag) {
            let dot = sig_n[i + lag][0] * sig_n[i][0]
                + sig_n[i + lag][1] * sig_n[i][1]
                + sig_n[i + lag][2] * sig_n[i][2];
            sim_sum[i + lag] += dot;
            sim_cnt[i + lag] += 1.0;
            sim_sum[i] += dot;
            sim_cnt[i] += 1.0;
        }
        for i in 0..n_g {
            raw_lag[i] = if sim_cnt[i] > 0.0 {
                sim_sum[i] / sim_cnt[i].max(1.0)
            } else {
                0.0
            };
            cs_prod[i + 1] = cs_prod[i] + raw_lag[i];
        }
        for i in 0..n_g {
            let lo_s = i.saturating_sub(w_sm);
            let hi_s = (i + w_sm + 1).min(n_g);
            let cnt_s = ((hi_s - lo_s) as f64).max(1.0);
            sm_lag[i] = ((cs_prod[hi_s] - cs_prod[lo_s]) / cnt_s).clamp(-1.0, 1.0);
        }
        let proj = np_interp(frame_times, g_t, &sm_lag)?;
        for f in 0..num_frames {
            if in_active[f] {
                out.set(f, lag - 1, normalize_zero_f32(proj[f] as f32));
            }
        }
    }

    Ok(out)
}

/// Encode a full piece of notes and pedals into a 50 Hz symbolic piano-roll tensor `[T, 272]` (or `[T, 284]`).
pub fn encode_piece_frames(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    offset_semantics: f64,
    has_pedal_channel: bool,
    total_duration_sec: Option<f64>,
    include_cluster_periodicity: bool,
) -> MatrixF32 {
    let mut raw_on = Vec::with_capacity(notes.len());
    let mut raw_off = Vec::with_capacity(notes.len());
    let mut safe_off = Vec::with_capacity(notes.len());
    let mut raw_pit = Vec::with_capacity(notes.len());
    let mut raw_vel = Vec::with_capacity(notes.len());

    for n in notes {
        if !n.onset_sec.is_finite() {
            continue;
        }
        let off = n.offset_sec;
        let s_off = if off.is_finite() {
            off
        } else {
            n.onset_sec + 0.1
        };
        raw_on.push(n.onset_sec);
        raw_off.push(off);
        safe_off.push(s_off);
        raw_pit.push(n.pitch);
        raw_vel.push(n.velocity as f32);
    }

    let mut max_t = 0.0_f64;
    for i in 0..raw_on.len() {
        if raw_on[i] > max_t {
            max_t = raw_on[i];
        }
        if raw_off[i].is_finite() && raw_off[i] > max_t {
            max_t = raw_off[i];
        }
    }
    for p in pedals {
        if p.offset_sec.is_finite() && p.offset_sec > max_t {
            max_t = p.offset_sec;
        }
    }
    if let Some(td) = total_duration_sec {
        if td.is_finite() && td > max_t {
            max_t = td;
        }
    }

    let num_frames = (((max_t + 0.5) * FRAME_RATE_HZ).ceil() as isize).max(16) as usize;
    let out_dim = if include_cluster_periodicity {
        M1_INPUT_DIM_V7
    } else {
        M1_INPUT_DIM
    };
    let mut x = MatrixF32::zeros(num_frames, out_dim);

    let pedal_flag = if has_pedal_channel { 1.0_f32 } else { 0.0_f32 };
    let sem_flag = offset_semantics as f32;
    for f in 0..num_frames {
        let row = x.row_mut(f);
        row[176] = 1.0;
        row[178] = pedal_flag;
        row[179] = sem_flag;
    }

    // 1. Piano-roll onset + fractional active occupancy + per-frame scalar stats
    if !raw_on.is_empty() {
        let mut has_any_in_f = false;
        let mut onset_count = vec![0_i32; num_frames];
        let mut vel_sum = vec![0.0_f32; num_frames];
        let mut sub_sum = vec![0.0_f32; num_frames];
        let mut lo_pitch = vec![128_i32; num_frames];
        let mut hi_pitch = vec![-1_i32; num_frames];
        let mut reg_counts = vec![[0.0_f32; 4]; num_frames];

        for i in 0..raw_on.len() {
            let pit = raw_pit[i];
            let key = pit - 21;
            if !(0..88).contains(&key) {
                continue;
            }
            let fk = key as usize;
            let on_k = raw_on[i];
            let off_k = safe_off[i];
            let fv = raw_vel[i].clamp(1.0, 127.0) / 127.0;

            let f_on_exact = on_k * FRAME_RATE_HZ;
            let f_on = f_on_exact.floor() as isize;
            if f_on >= 0 && (f_on as usize) < num_frames {
                has_any_in_f = true;
                let fo = f_on as usize;
                let fsub = ((f_on_exact - (fo as f64)) as f32) - 0.5;
                let row = x.row_mut(fo);
                if fv > row[fk] {
                    row[fk] = fv;
                }
                if fv > row[189] {
                    row[189] = fv;
                }
                onset_count[fo] += 1;
                vel_sum[fo] += fv;
                sub_sum[fo] += fsub;
                if pit < lo_pitch[fo] {
                    lo_pitch[fo] = pit;
                }
                if pit > hi_pitch[fo] {
                    hi_pitch[fo] = pit;
                }
                let r_idx = if pit < 48 {
                    0
                } else if pit < 60 {
                    1
                } else if pit < 72 {
                    2
                } else {
                    3
                };
                reg_counts[fo][r_idx] += 1.0;
            }

            let f_start = f_on.max(0);
            let f_on_clamped = f_on_exact.max(0.0);
            let f_end_exact = (f_on_exact + 0.25).max(off_k * FRAME_RATE_HZ);
            let f_end = ((num_frames - 1) as isize).min(f_end_exact.floor() as isize);
            if f_start <= f_end && f_end_exact > 0.0 {
                let fs = f_start as usize;
                let fe = f_end as usize;
                if fs == fe {
                    let occ_s = ((f_end_exact - f_on_clamped).clamp(0.1, 1.0)) as f32;
                    let cur = x.get(fs, 88 + fk);
                    if occ_s > cur {
                        x.set(fs, 88 + fk, occ_s);
                    }
                } else {
                    let first_occ = (((fs + 1) as f64 - f_on_clamped).clamp(0.0, 1.0)) as f32;
                    let last_occ = ((f_end_exact - (fe as f64)).clamp(0.0, 1.0)) as f32;
                    let cur_s = x.get(fs, 88 + fk);
                    if first_occ > cur_s {
                        x.set(fs, 88 + fk, first_occ);
                    }
                    let cur_e = x.get(fe, 88 + fk);
                    if last_occ > cur_e {
                        x.set(fe, 88 + fk, last_occ);
                    }
                    for fm in (fs + 1)..fe {
                        x.set(fm, 88 + fk, 1.0);
                    }
                }
            }
        }

        if has_any_in_f {
            for f in 0..num_frames {
                let row = x.row_mut(f);
                for r in 0..4 {
                    row[182 + r] = reg_counts[f][r].ln_1p() / 3.0;
                }
                let cnt = onset_count[f];
                if cnt > 0 {
                    row[186] = (((lo_pitch[f] as f64) - 21.0) / 87.0) as f32;
                    row[187] = (((hi_pitch[f] as f64) - 21.0) / 87.0) as f32;
                    row[188] = (((hi_pitch[f] - lo_pitch[f]) as f64) / 87.0) as f32;
                    row[190] = ((vel_sum[f] as f64) / (cnt as f64)) as f32;
                    row[191] = ((sub_sum[f] as f64) / (cnt as f64)) as f32;
                }
            }
        }
    }

    // 2. Sustain pedal channels
    if has_pedal_channel && !pedals.is_empty() {
        for p in pedals {
            if !(p.onset_sec.is_finite() && p.offset_sec.is_finite()) || p.offset_sec <= p.onset_sec {
                continue;
            }
            let val = p.value.clamp(0.0, 1.0) as f32;
            let raw_s = (p.onset_sec * FRAME_RATE_HZ).floor() as isize;
            let raw_e = (p.offset_sec * FRAME_RATE_HZ).floor() as isize;
            let s_idx = raw_s.max(0);
            let e_idx = ((num_frames - 1) as isize).min(raw_e);
            if s_idx <= e_idx {
                for f in (s_idx as usize)..=(e_idx as usize) {
                    let cur = x.get(f, 177);
                    if val > cur {
                        x.set(f, 177, val);
                    }
                }
                if raw_s >= 0 && (raw_s as usize) < num_frames {
                    x.set(raw_s as usize, 180, 1.0);
                }
                if raw_e >= 0 && (raw_e as usize) < num_frames {
                    x.set(raw_e as usize, 181, 1.0);
                }
            }
        }
    }

    // 3. Pre-grid note/IOI/bass/chroma-flux/periodicity/register features (channels 192..271 / 283)
    if !raw_on.is_empty() && M1_INPUT_DIM >= 208 {
        let win_half = 75usize;
        let mut lo_w = Vec::with_capacity(num_frames);
        let mut hi_w = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            lo_w.push(f.saturating_sub(win_half));
            hi_w.push((f + win_half + 1).min(num_frames));
        }

        let max_in_sec = (num_frames as f64) * FRAME_HOP_SEC;
        let mut in_span_on = Vec::new();
        let mut in_span_off = Vec::new();
        let mut in_span_pit = Vec::new();
        let mut in_span_vel = Vec::new();
        for i in 0..raw_on.len() {
            let on = raw_on[i];
            if on >= 0.0 && on < max_in_sec {
                in_span_on.push(on);
                in_span_off.push(safe_off[i]);
                in_span_pit.push(raw_pit[i]);
                in_span_vel.push(raw_vel[i].clamp(0.0, 127.0) / 127.0);
            }
        }

        let mut loc_ioi_sec = vec![0.40_f32; num_frames];

        if !in_span_on.is_empty() {
            let order = argsort_stable_f64(&in_span_on);
            let n_span = order.len();
            let mut on_s = Vec::with_capacity(n_span);
            let mut dur_s = Vec::with_capacity(n_span);
            let mut pit_s = Vec::with_capacity(n_span);
            let mut vel_s = Vec::with_capacity(n_span);
            for &idx in &order {
                let on = in_span_on[idx];
                on_s.push(on);
                dur_s.push((in_span_off[idx] - on).max(0.03));
                pit_s.push(in_span_pit[idx]);
                let v = in_span_vel[idx];
                let v_clean = if v.is_nan() {
                    0.5
                } else if v == f32::INFINITY {
                    1.0
                } else if v == f32::NEG_INFINITY {
                    0.0
                } else {
                    v
                };
                vel_s.push(v_clean);
            }

            // Group onsets separated by > 0.035 s
            let mut grp_starts = Vec::with_capacity(n_span);
            grp_starts.push(0usize);
            for i in 0..(n_span - 1) {
                if on_s[i + 1] - on_s[i] > 0.035 {
                    grp_starts.push(i + 1);
                }
            }
            let n_g = grp_starts.len();
            let mut g_t = Vec::with_capacity(n_g);
            let mut g_f = Vec::with_capacity(n_g);
            let mut g_max_dur = Vec::with_capacity(n_g);
            let mut g_max_vel = Vec::with_capacity(n_g);
            let mut on_imp = vec![0.0_f64; num_frames];

            for gi in 0..n_g {
                let start = grp_starts[gi];
                let end = if gi + 1 < n_g {
                    grp_starts[gi + 1]
                } else {
                    n_span
                };
                let t = on_s[start];
                let f = frame_index_clamped(t, num_frames);
                g_t.push(t);
                g_f.push(f);
                let mut md = dur_s[start];
                for &d in &dur_s[(start + 1)..end] {
                    if d.is_nan() || md.is_nan() {
                        md = f64::NAN;
                    } else {
                        md = md.max(d);
                    }
                }
                g_max_dur.push(md);
                let mut mv = vel_s[start];
                for &v in &vel_s[(start + 1)..end] {
                    mv = f32_max_nan_prop(mv, v);
                }
                g_max_vel.push(mv);
                x.set(
                    f,
                    195,
                    (((md.max(0.03) / 0.5).log2() / 3.0).clamp(-1.0, 1.0)) as f32,
                );
                on_imp[f] += 1.0;
            }

            let mut cs_on = vec![0.0_f64; num_frames + 1];
            for f in 0..num_frames {
                cs_on[f + 1] = cs_on[f] + on_imp[f];
            }
            for f in 0..num_frames {
                let denom = (((hi_w[f] - lo_w[f]) as f64) * FRAME_HOP_SEC).max(0.2);
                let loc_rate = (cs_on[hi_w[f]] - cs_on[lo_w[f]]) / denom;
                x.set(f, 203, ((loc_rate.ln_1p() / 3.0).clamp(0.0, 1.0)) as f32);
            }

            if n_g >= 2 {
                let mut g_ioi = Vec::with_capacity(n_g - 1);
                for gi in 0..(n_g - 1) {
                    g_ioi.push(g_t[gi + 1] - g_t[gi]);
                }
                let mut prev_ioi = Vec::with_capacity(n_g);
                prev_ioi.push(g_ioi[0]);
                prev_ioi.extend_from_slice(&g_ioi);

                let mut next_ioi = Vec::with_capacity(n_g);
                next_ioi.extend_from_slice(&g_ioi);
                next_ioi.push(*g_ioi.last().unwrap());

                let mut sal = Vec::with_capacity(n_g);
                for gi in 0..n_g {
                    let f = g_f[gi];
                    x.set(
                        f,
                        192,
                        (((prev_ioi[gi].max(0.03) / 0.5).log2() / 3.0).clamp(-1.0, 1.0)) as f32,
                    );
                    x.set(
                        f,
                        193,
                        (((next_ioi[gi].max(0.03) / 0.5).log2() / 3.0).clamp(-1.0, 1.0)) as f32,
                    );
                    x.set(
                        f,
                        194,
                        (((next_ioi[gi].max(0.03) / prev_ioi[gi].max(0.03)).log2() / 2.0)
                            .clamp(-1.0, 1.0)) as f32,
                    );
                    let s = (g_max_vel[gi] as f64)
                        + 0.5 * ((next_ioi[gi].max(0.03) / 0.25).log2()).clamp(-1.0, 2.0);
                    sal.push(s);
                }

                for gi in 0..n_g {
                    let is_pk = if n_g >= 3 && gi > 0 && gi + 1 < n_g {
                        sal[gi] >= sal[gi - 1] && sal[gi] >= sal[gi + 1]
                    } else {
                        true
                    };
                    if is_pk {
                        x.set(g_f[gi], 205, 1.0);
                    }
                }

                let med_ioi = median_f64(&g_ioi).unwrap_or(0.5);
                let span_sec = (g_t[n_g - 1] - g_t[0]).max(1.0);
                let c206 = (((med_ioi.max(0.03) / 0.25).log2() / 3.0).clamp(-1.0, 1.0)) as f32;
                let c207 = ((((n_g as f64) / span_sec).ln_1p() / 3.0).clamp(0.0, 1.0)) as f32;
                for f in 0..num_frames {
                    x.set(f, 206, c206);
                    x.set(f, 207, c207);
                }

                if let Ok((all_loc_ioi, all_loc_bt)) =
                    compute_stream_ioi_and_bt(&on_s, &vel_s, num_frames, &lo_w, &hi_w, 0.035)
                {
                    for f in 0..num_frames {
                        x.set(f, 202, all_loc_ioi[f]);
                        x.set(f, 204, all_loc_bt[f]);
                    }
                }

                let mf_size = 9usize.min(n_g.max(1));
                let med_g_ioi =
                    median_filter_nearest_1d(&next_ioi, mf_size).unwrap_or_else(|_| next_ioi.clone());
                let frame_times: Vec<f64> =
                    (0..num_frames).map(|f| (f as f64) * FRAME_HOP_SEC).collect();
                if let Ok(interp_ioi) = np_interp(&frame_times, &g_t, &med_g_ioi) {
                    for f in 0..num_frames {
                        loc_ioi_sec[f] = interp_ioi[f].clamp(0.12, 1.5) as f32;
                    }
                }

                if include_cluster_periodicity {
                    let mut g_lo_pit = Vec::with_capacity(n_g);
                    for gi in 0..n_g {
                        let start = grp_starts[gi];
                        let end = if gi + 1 < n_g {
                            grp_starts[gi + 1]
                        } else {
                            n_span
                        };
                        let lo_p = pit_s[start..end].iter().copied().min().unwrap_or(60);
                        g_lo_pit.push(lo_p as f64);
                    }
                    if let Ok(cp) = compute_cluster_index_periodicity(
                        &g_t,
                        &g_max_vel,
                        &g_lo_pit,
                        &next_ioi,
                        &med_g_ioi,
                        &frame_times,
                        M1_CLUSTER_PERIODICITY_LAGS,
                    ) {
                        for f in 0..num_frames {
                            let src_row = cp.row(f);
                            let dst_row = x.row_mut(f);
                            dst_row[M1_INPUT_DIM..M1_INPUT_DIM_V7].copy_from_slice(src_row);
                        }
                    }
                }
            }

            // Bass-voice (pitch < 55) IOIs and bass-pitch root-change arrivals
            let mut b_on = Vec::new();
            let mut b_pit = Vec::new();
            let mut b_vel = Vec::new();
            let mut m_on = Vec::new();
            let mut m_vel = Vec::new();
            let mut t_on = Vec::new();
            let mut t_vel = Vec::new();
            for i in 0..n_span {
                let p = pit_s[i];
                if p < 55 {
                    b_on.push(on_s[i]);
                    b_pit.push(p);
                    b_vel.push(vel_s[i]);
                } else if p < 72 {
                    m_on.push(on_s[i]);
                    m_vel.push(vel_s[i]);
                } else {
                    t_on.push(on_s[i]);
                    t_vel.push(vel_s[i]);
                }
            }

            if !b_on.is_empty() {
                let mut b_starts = Vec::with_capacity(b_on.len());
                b_starts.push(0usize);
                for i in 0..(b_on.len() - 1) {
                    if b_on[i + 1] - b_on[i] > 0.045 {
                        b_starts.push(i + 1);
                    }
                }
                let n_bg = b_starts.len();
                let mut bg_t = Vec::with_capacity(n_bg);
                let mut bg_lo_p = Vec::with_capacity(n_bg);
                let mut bg_f = Vec::with_capacity(n_bg);
                for gi in 0..n_bg {
                    let start = b_starts[gi];
                    let end = if gi + 1 < n_bg {
                        b_starts[gi + 1]
                    } else {
                        b_on.len()
                    };
                    let t = b_on[start];
                    bg_t.push(t);
                    bg_lo_p.push(b_pit[start..end].iter().copied().min().unwrap_or(48));
                    bg_f.push(frame_index_clamped(t, num_frames));
                }
                if n_bg >= 2 {
                    let mut b_ioi = Vec::with_capacity(n_bg - 1);
                    for gi in 0..(n_bg - 1) {
                        b_ioi.push(bg_t[gi + 1] - bg_t[gi]);
                    }
                    let mut b_prev = Vec::with_capacity(n_bg);
                    b_prev.push(b_ioi[0]);
                    b_prev.extend_from_slice(&b_ioi);
                    let mut b_next = Vec::with_capacity(n_bg);
                    b_next.extend_from_slice(&b_ioi);
                    b_next.push(*b_ioi.last().unwrap());
                    for gi in 0..n_bg {
                        let f = bg_f[gi];
                        x.set(
                            f,
                            196,
                            (((b_prev[gi].max(0.05) / 0.5).log2() / 3.0).clamp(-1.0, 1.0)) as f32,
                        );
                        x.set(
                            f,
                            197,
                            (((b_next[gi].max(0.05) / 0.5).log2() / 3.0).clamp(-1.0, 1.0)) as f32,
                        );
                        let root_chg = if gi == 0 {
                            true
                        } else {
                            bg_lo_p[gi].rem_euclid(12) != bg_lo_p[gi - 1].rem_euclid(12)
                        };
                        if root_chg {
                            x.set(f, 198, 1.0);
                        }
                    }
                } else {
                    x.set(bg_f[0], 198, 1.0);
                }
            }

            // Register-separated (bass <55, mid 55..72, treble >=72) IOI & B/T salience (263..268)
            if M1_INPUT_DIM >= 269 {
                for (ch_base, r_on, r_vel) in [
                    (263usize, &b_on, &b_vel),
                    (265usize, &m_on, &m_vel),
                    (267usize, &t_on, &t_vel),
                ] {
                    if r_on.len() >= 2 {
                        if let Ok((r_ioi, r_bt)) =
                            compute_stream_ioi_and_bt(r_on, r_vel, num_frames, &lo_w, &hi_w, 0.040)
                        {
                            for f in 0..num_frames {
                                x.set(f, ch_base, r_ioi[f]);
                                x.set(f, ch_base + 1, r_bt[f]);
                            }
                        }
                    }
                }
            }
        }

        // 4. Harmonic / 12-dim onset+active chroma cosine novelty (199..200) + register novelty (201)
        let mut cs_c = vec![[0.0_f32; 12]; num_frames + 1];
        let mut cs_r = vec![[0.0_f32; 4]; num_frames + 1];
        for f in 0..num_frames {
            let row = x.row(f);
            let mut chroma_raw = [0.0_f32; 12];
            for oct_start in (0..84).step_by(12) {
                for pc in 0..12 {
                    chroma_raw[pc] += row[88 + oct_start + pc];
                    chroma_raw[pc] += 2.0_f32 * row[oct_start + pc];
                }
            }
            for pc in 0..4 {
                chroma_raw[pc] += row[88 + 84 + pc] + 2.0_f32 * row[84 + pc];
            }
            for pc in 0..12 {
                let rolled_pc = (pc + 9) % 12;
                cs_c[f + 1][rolled_pc] = cs_c[f][rolled_pc] + chroma_raw[pc];
            }

            let m0: f32 = row[88..115].iter().sum::<f32>() / 27.0_f32;
            let m1: f32 = row[115..127].iter().sum::<f32>() / 12.0_f32;
            let m2: f32 = row[127..139].iter().sum::<f32>() / 12.0_f32;
            let m3: f32 = row[139..176].iter().sum::<f32>() / 37.0_f32;
            cs_r[f + 1][0] = cs_r[f][0] + m0;
            cs_r[f + 1][1] = cs_r[f][1] + m1;
            cs_r[f + 1][2] = cs_r[f][2] + m2;
            cs_r[f + 1][3] = cs_r[f][3] + m3;
        }

        for f in 0..num_frames {
            for (ch_col, w_back, w_fwd) in [(199usize, 25usize, 25usize), (200usize, 75usize, 75usize)] {
                let lo = f.saturating_sub(w_back);
                let hi = (f + w_fwd).min(num_frames);
                let mut pn2 = 0.0_f32;
                let mut nn2 = 0.0_f32;
                let mut dot = 0.0_f32;
                for pc in 0..12 {
                    let pv = cs_c[f][pc] - cs_c[lo][pc];
                    let nv = cs_c[hi][pc] - cs_c[f][pc];
                    pn2 += pv * pv;
                    nn2 += nv * nv;
                    dot += pv * nv;
                }
                let pn = pn2.sqrt();
                let nn = nn2.sqrt();
                let cos_sim = if pn > 1e-4_f32 && nn > 1e-4_f32 {
                    dot / (pn * nn)
                } else {
                    1.0_f32
                };
                x.set(f, ch_col, (1.0_f32 - cos_sim).clamp(0.0, 1.0));
            }

            let lo_r = f.saturating_sub(10);
            let hi_r = (f + 10).min(num_frames);
            let cnt_p = (f - lo_r).max(1) as f32;
            let cnt_n = (hi_r - f).max(1) as f32;
            let mut l1 = 0.0_f32;
            for r in 0..4 {
                let rp = (cs_r[f][r] - cs_r[lo_r][r]) / cnt_p;
                let rn = (cs_r[hi_r][r] - cs_r[f][r]) / cnt_n;
                l1 += (rn - rp).abs();
            }
            x.set(f, 201, (l1 * 4.0_f32).clamp(0.0, 1.0));
        }

        // 5. Multi-lag onset-strength comb-filter periodicity profile (channels 208..256)
        if M1_INPUT_DIM >= 263 {
            let mut raw_env = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let row = x.row(f);
                let s88 = sum_f32_simd8(&row[..88]);
                let s34 = sum_f32_simd8(&row[..34]);
                raw_env.push((s88 + 0.8_f32 * s34).ln_1p());
            }
            let mut env = raw_env.clone();
            if num_frames >= 3 {
                for f in 1..(num_frames - 1) {
                    env[f] = 0.25_f32 * raw_env[f - 1]
                        + 0.50_f32 * raw_env[f]
                        + 0.25_f32 * raw_env[f + 1];
                }
            }

            let w_comb = 100usize;
            let mut lo_c = Vec::with_capacity(num_frames);
            let mut hi_c = Vec::with_capacity(num_frames);
            let mut win_len = Vec::with_capacity(num_frames);
            let mut cs_e = vec![0.0_f32; num_frames + 1];
            for f in 0..num_frames {
                let lo = f.saturating_sub(w_comb);
                let hi = (f + w_comb + 1).min(num_frames);
                lo_c.push(lo);
                hi_c.push(hi);
                win_len.push((hi - lo) as f32);
                cs_e[f + 1] = cs_e[f] + env[f];
            }

            let mut env_c = Vec::with_capacity(num_frames);
            let mut cs_e2 = vec![0.0_f32; num_frames + 1];
            for f in 0..num_frames {
                let ec = env[f] - (cs_e[hi_c[f]] - cs_e[lo_c[f]]) / win_len[f];
                env_c.push(ec);
                cs_e2[f + 1] = cs_e2[f] + ec * ec;
            }

            let mut inv_norm = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let e2_sum = (cs_e2[hi_c[f]] - cs_e2[lo_c[f]]).max(0.0_f32);
                inv_norm.push(if e2_sum > 1e-4_f32 {
                    1.0_f32 / (1.5_f32 * e2_sum).max(1e-4_f32)
                } else {
                    0.0_f32
                });
            }

            let ibi_lags = ibi_lags_50hz();
            let mut comb = vec![0.0_f32; num_frames];
            let mut cs_tmp = vec![0.0_f32; num_frames + 1];
            for (k, &lag) in ibi_lags.iter().enumerate() {
                let lag2 = 2 * lag;
                comb.fill(0.0_f32);
                if lag < num_frames {
                    for f in lag..num_frames {
                        comb[f] += 0.5_f32 * env_c[f - lag];
                    }
                    for f in 0..(num_frames - lag) {
                        comb[f] += 0.5_f32 * env_c[f + lag];
                    }
                }
                if lag2 < num_frames {
                    for f in lag2..num_frames {
                        comb[f] += 0.25_f32 * env_c[f - lag2];
                    }
                    for f in 0..(num_frames - lag2) {
                        comb[f] += 0.25_f32 * env_c[f + lag2];
                    }
                }
                for f in 0..num_frames {
                    cs_tmp[f + 1] = cs_tmp[f] + env_c[f] * comb[f];
                }
                for f in 0..num_frames {
                    let val = ((cs_tmp[hi_c[f]] - cs_tmp[lo_c[f]]) * inv_norm[f]).clamp(-1.0, 1.0);
                    x.set(f, 208 + k, val);
                }
            }

            // 6. Sub-harmonic / metrical ratio periodicity summary (channels 257..262)
            let deltas = [12_isize, 19, 24, -12, -19, -7];
            for f in 0..num_frames {
                let row = x.row_mut(f);
                let mut pos_corr = [0.0_f32; NUM_IBI_BINS];
                let mut k_peak = 0usize;
                let mut c_1x = 0.0_f32;
                for k in 0..NUM_IBI_BINS {
                    let v = row[208 + k].max(0.0_f32);
                    pos_corr[k] = v;
                    if k == 0 || v > c_1x {
                        c_1x = v;
                        k_peak = k;
                    }
                }
                let has_pk = c_1x > 0.05_f32;
                let denom_1x = c_1x.max(0.05_f32);
                for (ch_off, &delta) in deltas.iter().enumerate() {
                    if !has_pk {
                        row[257 + ch_off] = 0.0;
                        continue;
                    }
                    let mut best_v = 0.0_f32;
                    for jit in -1_isize..=1 {
                        let kt = (k_peak as isize) + delta + jit;
                        if (0..(NUM_IBI_BINS as isize)).contains(&kt) {
                            let v = pos_corr[kt as usize];
                            if v > best_v {
                                best_v = v;
                            }
                        }
                    }
                    row[257 + ch_off] = (best_v / denom_1x).clamp(0.0, 1.0);
                }
            }
        }

        // 7. Tempo-adaptive chroma self-similarity at 1x, 2x, 4x local median IOI (channels 269..271)
        if M1_INPUT_DIM >= 272 {
            let mut chroma_unit = vec![[0.0_f32; 12]; num_frames];
            for f in 0..num_frames {
                let lo_ch = f.saturating_sub(5);
                let hi_ch = (f + 6).min(num_frames);
                let mut sm = [0.0_f32; 12];
                let mut norm2 = 0.0_f32;
                for pc in 0..12 {
                    let v = cs_c[hi_ch][pc] - cs_c[lo_ch][pc];
                    sm[pc] = v;
                    norm2 += v * v;
                }
                let norm = norm2.sqrt();
                if norm > 1e-4_f32 {
                    let denom = norm.max(1e-4_f32);
                    for pc in 0..12 {
                        chroma_unit[f][pc] = sm[pc] / denom;
                    }
                }
            }

            for f in 0..num_frames {
                let scaled_lag = loc_ioi_sec[f] * (FRAME_RATE_HZ as f32);
                let lag_1x = (round_ties_even(scaled_lag as f64) as isize).clamp(6, 75) as usize;
                for (ch_off, mult) in [(0usize, 1usize), (1usize, 2usize), (2usize, 4usize)] {
                    let lag = lag_1x * mult;
                    let has_p = f >= lag;
                    let has_n = f + lag < num_frames;
                    if !has_p && !has_n {
                        continue;
                    }
                    let mut sim_p = 0.0_f32;
                    if has_p {
                        let p_idx = f - lag;
                        for pc in 0..12 {
                            sim_p += chroma_unit[f][pc] * chroma_unit[p_idx][pc];
                        }
                    }
                    let mut sim_n = 0.0_f32;
                    if has_n {
                        let n_idx = f + lag;
                        for pc in 0..12 {
                            sim_n += chroma_unit[f][pc] * chroma_unit[n_idx][pc];
                        }
                    }
                    let cnt_pn = (if has_p { 1.0_f64 } else { 0.0 })
                        + (if has_n { 1.0_f64 } else { 0.0 });
                    let val = if cnt_pn > 0.0 {
                        (((sim_p + sim_n) as f64 / cnt_pn.max(1.0)).clamp(0.0, 1.0)) as f32
                    } else {
                        0.0
                    };
                    x.set(f, 269 + ch_off, val);
                }
            }
        }
    }

    x.normalize_neg_zero();
    x
}

/// Exact port of `p7_s4_w6_2_m1_v13.compute_slow_comb_6` for slow IBI bins `49..54` (`w_comb=200`).
pub fn compute_slow_comb_6(x_frames: &MatrixF32) -> ScoreResult<MatrixF32> {
    let n_f = x_frames.rows;
    if n_f > 0 && x_frames.cols < 88 {
        return Err(ScoreError::InvalidArgument(format!(
            "compute_slow_comb_6 requires >= 88 channels, got {}",
            x_frames.cols
        )));
    }
    let mut out = MatrixF32::zeros(n_f, M1_SLOW_COMB_LAGS);
    if n_f == 0 {
        return Ok(out);
    }

    let mut raw_env = Vec::with_capacity(n_f);
    for f in 0..n_f {
        let row = x_frames.row(f);
        let mut s88 = 0.0_f64;
        for &v in &row[..88] {
            s88 += v as f64;
        }
        let mut s34 = 0.0_f64;
        for &v in &row[..34] {
            s34 += v as f64;
        }
        raw_env.push((s88 + 0.8 * s34).max(0.0).ln_1p());
    }
    let mut env = raw_env.clone();
    if n_f >= 3 {
        for f in 1..(n_f - 1) {
            env[f] = 0.25 * raw_env[f - 1] + 0.50 * raw_env[f] + 0.25 * raw_env[f + 1];
        }
    }

    let wc = SLOW_COMB_WIN_HALF.max(1);
    let mut lo_c = Vec::with_capacity(n_f);
    let mut hi_c = Vec::with_capacity(n_f);
    let mut win_len = Vec::with_capacity(n_f);
    let mut cs_e = vec![0.0_f64; n_f + 1];
    for f in 0..n_f {
        let lo = f.saturating_sub(wc);
        let hi = (f + wc + 1).min(n_f);
        lo_c.push(lo);
        hi_c.push(hi);
        win_len.push((hi - lo) as f64);
        cs_e[f + 1] = cs_e[f] + env[f];
    }

    let mut env_c = Vec::with_capacity(n_f);
    let mut cs_e2 = vec![0.0_f64; n_f + 1];
    for f in 0..n_f {
        let ec = env[f] - (cs_e[hi_c[f]] - cs_e[lo_c[f]]) / win_len[f];
        env_c.push(ec);
        cs_e2[f + 1] = cs_e2[f] + ec * ec;
    }

    let mut inv_norm = Vec::with_capacity(n_f);
    for f in 0..n_f {
        let e2_sum = (cs_e2[hi_c[f]] - cs_e2[lo_c[f]]).max(0.0);
        inv_norm.push(if e2_sum > 1e-4 {
            1.0 / (1.5 * e2_sum).max(1e-4)
        } else {
            0.0
        });
    }

    let mut comb = vec![0.0_f64; n_f];
    let mut cs_tmp = vec![0.0_f64; n_f + 1];
    for (k, &lag) in SLOW_COMB_LAGS_50HZ.iter().enumerate() {
        let lag2 = 2 * lag;
        comb.fill(0.0);
        if lag > 0 && lag < n_f {
            for f in lag..n_f {
                comb[f] += 0.5 * env_c[f - lag];
            }
            for f in 0..(n_f - lag) {
                comb[f] += 0.5 * env_c[f + lag];
            }
        }
        if lag2 > 0 && lag2 < n_f {
            for f in lag2..n_f {
                comb[f] += 0.25 * env_c[f - lag2];
            }
            for f in 0..(n_f - lag2) {
                comb[f] += 0.25 * env_c[f + lag2];
            }
        }
        for f in 0..n_f {
            cs_tmp[f + 1] = cs_tmp[f] + env_c[f] * comb[f];
        }
        for f in 0..n_f {
            let val = ((cs_tmp[hi_c[f]] - cs_tmp[lo_c[f]]) * inv_norm[f]).clamp(-1.0, 1.0);
            out.set(f, k, normalize_zero_f32(val as f32));
        }
    }

    Ok(out)
}

/// Encode a full piece of notes and pedals into `[T, 272]`, `[T, 284]`, or `[T, 290]`.
pub fn encode_piece_frames_with_dim(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    offset_semantics: f64,
    has_pedal_channel: bool,
    total_duration_sec: Option<f64>,
    feature_dim: usize,
) -> ScoreResult<MatrixF32> {
    match feature_dim {
        M1_INPUT_DIM => Ok(encode_piece_frames(
            notes,
            pedals,
            offset_semantics,
            has_pedal_channel,
            total_duration_sec,
            false,
        )),
        M1_INPUT_DIM_V7 => Ok(encode_piece_frames(
            notes,
            pedals,
            offset_semantics,
            has_pedal_channel,
            total_duration_sec,
            true,
        )),
        M1_INPUT_DIM_V13 => {
            let x284 = encode_piece_frames(
                notes,
                pedals,
                offset_semantics,
                has_pedal_channel,
                total_duration_sec,
                true,
            );
            let c6 = compute_slow_comb_6(&x284)?;
            let n_f = x284.rows;
            let mut x290 = MatrixF32::zeros(n_f, M1_INPUT_DIM_V13);
            for f in 0..n_f {
                let dst = x290.row_mut(f);
                dst[..M1_INPUT_DIM_V7].copy_from_slice(x284.row(f));
                dst[M1_INPUT_DIM_V7..M1_INPUT_DIM_V13].copy_from_slice(c6.row(f));
            }
            x290.normalize_neg_zero();
            Ok(x290)
        }
        other => Err(ScoreError::InvalidArgument(format!(
            "unsupported Model 1 feature_dim {other} (expected 272, 284, or 290)"
        ))),
    }
}

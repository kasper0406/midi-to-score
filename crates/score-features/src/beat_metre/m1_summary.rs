//! Model 1 prediction summary pooling into BeatMetre feature channels (`32..47`, `90..95`, and `96..120`).

use score_domain::numeric::{median_f64, round_decimal_12, round_ties_even};
use score_domain::vocabulary::{
    ibi_bin_centers_f32, BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, FRAME_RATE_HZ,
    IBI_BASE_SEC, IBI_BINS_PER_OCTAVE, M1_STRIDE, NUM_IBI_BINS, WRITTEN_TS_NAMES,
};
use score_domain::{ScoreError, ScoreResult};

use crate::MatrixF32;

/// Borrowed Model 1 prediction tensors for beat-synchronous summary extraction.
#[derive(Debug, Clone, Copy, Default)]
pub struct M1SummaryInput<'a> {
    pub event_probs: Option<(&'a [f32], usize, usize)>,
    pub grouping_logits: Option<(&'a [f32], usize, usize)>,
    pub written_ts_logits: Option<(&'a [f32], usize, usize)>,
    pub subbeat_probs: Option<&'a [f32]>,
    pub ibi_probs: Option<(&'a [f32], usize, usize)>,
    pub ts_change_probs: Option<&'a [f32]>,
    pub timeline_origin_sec: f64,
}

/// Half-open beat window bounds `(l_lo, l_hi, r_lo, r_hi, support)` for L/R change contrasts.
#[inline]
pub(crate) fn half_open_lr_bounds(
    i: usize,
    k: usize,
    n_b: usize,
) -> Option<(usize, usize, usize, usize, f64)> {
    if k == 0 || i == 0 || i >= n_b {
        return None;
    }
    let l_lo = i.saturating_sub(k);
    let l_hi = i;
    let r_lo = i;
    let r_hi = (i + k).min(n_b);
    let n_l = l_hi - l_lo;
    let n_r = r_hi - r_lo;
    if n_l == 0 || n_r == 0 {
        return None;
    }
    let support = (n_l.min(n_r) as f64) / (k as f64);
    Some((l_lo, l_hi, r_lo, r_hi, support))
}

/// Support-weighted scalar difference `((mean_R - mean_L) * support).clamp(lo, hi)` at lag `k`.
pub(crate) fn compute_lr_scalar_contrast(
    feats: &MatrixF32,
    col: usize,
    k: usize,
    lo: f64,
    hi: f64,
) -> Vec<f32> {
    let n_b = feats.rows;
    let mut out = vec![0.0_f32; n_b];
    if n_b < 2 || col >= feats.cols || k == 0 {
        return out;
    }
    let mut cs = vec![0.0_f64; n_b + 1];
    for i in 0..n_b {
        let v = feats.get(i, col) as f64;
        cs[i + 1] = cs[i] + if v.is_finite() { v } else { 0.0 };
    }
    for i in 0..n_b {
        if let Some((l_lo, l_hi, r_lo, r_hi, support)) = half_open_lr_bounds(i, k, n_b) {
            let mean_l = (cs[l_hi] - cs[l_lo]) / ((l_hi - l_lo) as f64);
            let mean_r = (cs[r_hi] - cs[r_lo]) / ((r_hi - r_lo) as f64);
            out[i] = ((mean_r - mean_l) * support).clamp(lo, hi) as f32;
        }
    }
    out
}

/// Support-weighted total variation distance `0.5 * ||mean_L - mean_R||_1 * support` over probability slice.
fn compute_lr_tv_distances(
    feats: &MatrixF32,
    col_start: usize,
    col_count: usize,
    k: usize,
) -> Vec<f32> {
    let n_b = feats.rows;
    let mut out = vec![0.0_f32; n_b];
    if n_b < 2 || col_count == 0 || col_start + col_count > feats.cols || k == 0 {
        return out;
    }
    let mut cs = vec![0.0_f64; (n_b + 1) * col_count];
    for i in 0..n_b {
        let row = &feats.data[i * feats.cols + col_start..i * feats.cols + col_start + col_count];
        let prev = i * col_count;
        let cur = (i + 1) * col_count;
        for c in 0..col_count {
            let v = row[c] as f64;
            cs[cur + c] = cs[prev + c] + if v.is_finite() { v } else { 0.0 };
        }
    }
    for i in 0..n_b {
        if let Some((l_lo, l_hi, r_lo, r_hi, support)) = half_open_lr_bounds(i, k, n_b) {
            let inv_l = 1.0 / ((l_hi - l_lo) as f64);
            let inv_r = 1.0 / ((r_hi - r_lo) as f64);
            let l_lo_base = l_lo * col_count;
            let l_hi_base = l_hi * col_count;
            let r_lo_base = r_lo * col_count;
            let r_hi_base = r_hi * col_count;
            let mut l1 = 0.0_f64;
            for c in 0..col_count {
                let ml = (cs[l_hi_base + c] - cs[l_lo_base + c]) * inv_l;
                let mr = (cs[r_hi_base + c] - cs[r_lo_base + c]) * inv_r;
                l1 += (ml - mr).abs();
            }
            out[i] = (0.5 * l1 * support) as f32;
        }
    }
    out
}

/// Round to 9 decimal places using round-half-to-even, matching Python `np.round(x, 9)`.
#[inline]
pub fn round_decimal_9(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    const SCALE: f64 = 1_000_000_000.0;
    let out = (x * SCALE).round_ties_even() / SCALE;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

/// Canonicalize an optional `timeline_origin_sec` value (`val > 0.0 && is_finite`, else `0.0`).
#[inline]
pub fn normalize_timeline_origin_sec(raw: Option<f64>) -> f64 {
    match raw {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => 0.0,
    }
}

/// Row-wise numerically stable softmax evaluated in `f64`, returning `f32`.
pub fn softmax_rows_f64_to_f32(logits: &[f64], rows: usize, cols: usize) -> ScoreResult<Vec<f32>> {
    if logits.len() != rows * cols {
        return Err(ScoreError::InvalidArgument(format!(
            "softmax_rows_f64_to_f32 length {} does not match shape ({rows}, {cols})",
            logits.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * cols];
    if rows == 0 || cols == 0 {
        return Ok(out);
    }
    let mut exp_buf = vec![0.0_f64; cols];
    for r in 0..rows {
        let base = r * cols;
        let mut max_v = f64::NEG_INFINITY;
        for c in 0..cols {
            let v = logits[base + c];
            if v > max_v || v.is_nan() {
                max_v = v;
            }
        }
        let mut sum_e = 0.0_f64;
        for c in 0..cols {
            let e = (logits[base + c] - max_v).exp();
            exp_buf[c] = e;
            sum_e += e;
        }
        let denom = sum_e.max(1e-12);
        for c in 0..cols {
            out[base + c] = (exp_buf[c] / denom) as f32;
        }
    }
    Ok(out)
}

/// Row-wise numerically stable softmax on `f32` logits evaluated in `f64`, returning `f32`.
pub fn softmax_rows_f32(logits: &[f32], rows: usize, cols: usize) -> ScoreResult<Vec<f32>> {
    if logits.len() != rows * cols {
        return Err(ScoreError::InvalidArgument(format!(
            "softmax_rows_f32 length {} does not match shape ({rows}, {cols})",
            logits.len()
        )));
    }
    let as_f64: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    softmax_rows_f64_to_f32(&as_f64, rows, cols)
}

/// Precomputed written-TS denominator buckets (`/2`, `/4`, `/8`+`/16`) over `WRITTEN_TS_NAMES`.
pub fn wts_denom_buckets() -> [Vec<usize>; 3] {
    let mut b0 = Vec::new();
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    for (idx, lbl) in WRITTEN_TS_NAMES.iter().enumerate() {
        if lbl.ends_with("/2") {
            b0.push(idx);
        } else if lbl.ends_with("/4") {
            b1.push(idx);
        } else if lbl.ends_with("/8") || lbl.ends_with("/16") {
            b2.push(idx);
        }
    }
    [b0, b1, b2]
}

#[inline]
fn tok_span_for_beat(b_m1: f64, ibi: f64, tok_stride: usize, n_t: usize) -> (usize, usize) {
    let scale = FRAME_RATE_HZ / (tok_stride as f64);
    let t_lo_f = round_decimal_9(b_m1 * scale).floor();
    let t_lo = (t_lo_f as isize).clamp(0, (n_t - 1) as isize) as usize;
    let t_hi_f = round_decimal_9((b_m1 + ibi) * scale).ceil();
    let t_hi = (t_hi_f as isize).min(n_t as isize).max((t_lo + 1) as isize) as usize;
    (t_lo, t_hi)
}

#[inline]
fn frame_idx_for_time(t_sec: f64, n_f: usize) -> usize {
    let f = round_ties_even(round_decimal_9(t_sec * FRAME_RATE_HZ)) as isize;
    f.clamp(0, (n_f - 1) as isize) as usize
}

/// Populate BeatMetre feature channels `32..47` (+ `90..95` when `>= 96`, `96..120` when `>= 128`) from Model 1 predictions.
pub fn fill_m1_summary_features(
    feats: &mut MatrixF32,
    beats_sec: &[f64],
    m1: &M1SummaryInput<'_>,
) -> ScoreResult<()> {
    let n_b = beats_sec.len();
    if feats.rows != n_b || feats.cols < BM_FEATURE_DIM {
        return Err(ScoreError::InvalidArgument(format!(
            "fill_m1_summary_features expected feats shape ({n_b}, >={BM_FEATURE_DIM}), got ({}, {})",
            feats.rows, feats.cols
        )));
    }
    if n_b == 0 {
        return Ok(());
    }

    let origin = normalize_timeline_origin_sec(Some(m1.timeline_origin_sec));
    let mut b_m1 = Vec::with_capacity(n_b);
    for &b in beats_sec {
        b_m1.push(round_decimal_12((b - origin).max(0.0)));
    }

    let mut raw_ibis = Vec::with_capacity(n_b.saturating_sub(1));
    let mut ibis = Vec::with_capacity(n_b);
    if n_b >= 2 {
        for i in 0..(n_b - 1) {
            let dt = (beats_sec[i + 1] - beats_sec[i]).max(0.08);
            raw_ibis.push(dt);
            ibis.push(dt);
        }
        ibis.push(*raw_ibis.last().unwrap());
    } else {
        ibis.push(0.5);
    }

    for i in 0..n_b {
        feats.set(i, 32, 1.0);
    }

    let n_f = match m1.event_probs {
        Some((ev, r, c)) if r > 0 => {
            if c < 3 || ev.len() != r * c {
                return Err(ScoreError::InvalidArgument(format!(
                    "event_probs length {} does not match shape ({r}, {c}) with c>=3",
                    ev.len()
                )));
            }
            for (i, &bm_t) in b_m1.iter().enumerate() {
                let f_idx = frame_idx_for_time(bm_t, r) as isize;
                let mut max_db = f32::NEG_INFINITY;
                let mut max_ev = f32::NEG_INFINITY;
                for off in -2_isize..=2_isize {
                    let wf = (f_idx + off).clamp(0, (r - 1) as isize) as usize;
                    let base = wf * c;
                    let db_v = ev[base + 2];
                    let ev12_v = ev[base + 1] + ev[base + 2];
                    if db_v > max_db || db_v.is_nan() {
                        max_db = db_v;
                    }
                    if ev12_v > max_ev || ev12_v.is_nan() {
                        max_ev = ev12_v;
                    }
                }
                feats.set(i, 33, max_db);
                feats.set(i, 34, max_ev);
            }
            r
        }
        _ => 0,
    };

    let mut has_m1_grp = false;
    if let Some((grp_lg, n_t, n_c)) = m1.grouping_logits {
        if n_t > 0 && n_c > 0 {
            has_m1_grp = true;
            let grp_p = softmax_rows_f32(grp_lg, n_t, n_c)?;
            let tok_stride = if n_f > 0 {
                (round_ties_even((n_f as f64) / (n_t as f64)) as usize).max(1)
            } else {
                M1_STRIDE
            };
            let mut cs_g = vec![0.0_f64; (n_t + 1) * n_c];
            for t in 0..n_t {
                let src = &grp_p[t * n_c..(t + 1) * n_c];
                let prev = t * n_c;
                let cur = (t + 1) * n_c;
                for c in 0..n_c {
                    cs_g[cur + c] = cs_g[prev + c] + (src[c] as f64);
                }
            }
            let copy_c = n_c.min(10);
            for i in 0..n_b {
                let (t_lo, t_hi) = tok_span_for_beat(b_m1[i], ibis[i], tok_stride, n_t);
                let inv_cnt = 1.0 / ((t_hi - t_lo) as f64);
                let row = feats.row_mut(i);
                for c in 0..copy_c {
                    row[35 + c] =
                        ((cs_g[t_hi * n_c + c] - cs_g[t_lo * n_c + c]) * inv_cnt) as f32;
                }
            }
        }
    }

    let mut has_m1_wts = false;
    if let Some((wts_lg, n_t, n_c)) = m1.written_ts_logits {
        if n_t > 0 && n_c > 0 {
            has_m1_wts = true;
            let wts_p = softmax_rows_f32(wts_lg, n_t, n_c)?;
            let tok_stride = if n_f > 0 {
                (round_ties_even((n_f as f64) / (n_t as f64)) as usize).max(1)
            } else {
                M1_STRIDE
            };
            let buckets = wts_denom_buckets();
            let mut cs_w = vec![0.0_f64; (n_t + 1) * 3];
            for t in 0..n_t {
                let row = &wts_p[t * n_c..(t + 1) * n_c];
                for b_i in 0..3 {
                    let mut sum_b = 0.0_f64;
                    for &cls_id in &buckets[b_i] {
                        if cls_id < n_c {
                            sum_b += row[cls_id] as f64;
                        }
                    }
                    cs_w[(t + 1) * 3 + b_i] = cs_w[t * 3 + b_i] + sum_b;
                }
            }
            let copy_wts_c = n_c.min(18);
            let cs_w_full = if feats.cols >= BM_FEATURE_DIM_V7 && copy_wts_c > 0 {
                let mut cs = vec![0.0_f64; (n_t + 1) * copy_wts_c];
                for t in 0..n_t {
                    let src = &wts_p[t * n_c..(t + 1) * n_c];
                    let prev = t * copy_wts_c;
                    let cur = (t + 1) * copy_wts_c;
                    for c in 0..copy_wts_c {
                        cs[cur + c] = cs[prev + c] + (src[c] as f64);
                    }
                }
                Some(cs)
            } else {
                None
            };
            for i in 0..n_b {
                let (t_lo, t_hi) = tok_span_for_beat(b_m1[i], ibis[i], tok_stride, n_t);
                let inv_cnt = 1.0 / ((t_hi - t_lo) as f64);
                let row = feats.row_mut(i);
                for b_i in 0..3 {
                    row[45 + b_i] =
                        ((cs_w[t_hi * 3 + b_i] - cs_w[t_lo * 3 + b_i]) * inv_cnt) as f32;
                }
                if let Some(ref cs) = cs_w_full {
                    for c in 0..copy_wts_c {
                        row[96 + c] = ((cs[t_hi * copy_wts_c + c] - cs[t_lo * copy_wts_c + c])
                            * inv_cnt) as f32;
                    }
                }
            }
        }
    }

    if feats.cols >= BM_FEATURE_DIM_V4 {
        if let Some(sb_p) = m1.subbeat_probs {
            let n_sb = sb_p.len();
            if n_sb > 0 {
                for i in 0..n_b {
                    let bm_i = b_m1[i];
                    let ibi_i = ibis[i];
                    let f_on = frame_idx_for_time(bm_i, n_sb);
                    let f_mid = frame_idx_for_time(bm_i + 0.5 * ibi_i, n_sb);
                    let f_13 = frame_idx_for_time(bm_i + ibi_i / 3.0, n_sb);
                    let f_23 = frame_idx_for_time(bm_i + (2.0 * ibi_i) / 3.0, n_sb);
                    let v_on = (sb_p[f_on] as f64).clamp(0.0, 1.0);
                    let v_mid = (sb_p[f_mid] as f64).clamp(0.0, 1.0);
                    let v_13 = (sb_p[f_13] as f64).clamp(0.0, 1.0);
                    let v_23 = (sb_p[f_23] as f64).clamp(0.0, 1.0);
                    let row = feats.row_mut(i);
                    row[90] = v_mid as f32;
                    row[91] = (0.5 * (v_13 + v_23)) as f32;
                    row[92] = v_on as f32;
                }
            }
        }

        if let Some((ibi_p, n_ib, n_bins)) = m1.ibi_probs {
            if n_ib > 0 && n_bins == NUM_IBI_BINS && n_b >= 2 {
                if ibi_p.len() != n_ib * NUM_IBI_BINS {
                    return Err(ScoreError::InvalidArgument(format!(
                        "ibi_probs length {} does not match shape ({n_ib}, {NUM_IBI_BINS})",
                        ibi_p.len()
                    )));
                }
                let centers = ibi_bin_centers_f32();
                let min_c = centers[0] as f64;
                let max_c = centers[NUM_IBI_BINS - 1] as f64;
                let mut cs_row = [0.0_f64; NUM_IBI_BINS + 1];
                for i in 1..n_b {
                    let f_c = frame_idx_for_time(b_m1[i], n_ib);
                    let src = &ibi_p[f_c * NUM_IBI_BINS..(f_c + 1) * NUM_IBI_BINS];
                    cs_row[0] = 0.0;
                    for k in 0..NUM_IBI_BINS {
                        cs_row[k + 1] = cs_row[k] + (src[k] as f64);
                    }
                    let in_val = raw_ibis[i - 1].clamp(min_c, max_c);
                    let k_1x = (round_ties_even(
                        24.0 + IBI_BINS_PER_OCTAVE * (in_val / IBI_BASE_SEC).log2(),
                    ) as isize)
                        .clamp(0, (NUM_IBI_BINS - 1) as isize) as usize;
                    let k_half = k_1x.saturating_sub(12);
                    let k_dbl = (NUM_IBI_BINS - 1).min(k_1x + 12);
                    let row = feats.row_mut(i);
                    for (col_off, k_val) in [(93usize, k_1x), (94usize, k_half), (95usize, k_dbl)] {
                        let lo_k = k_val.saturating_sub(1);
                        let hi_k = NUM_IBI_BINS.min(k_val + 2);
                        row[col_off] = (cs_row[hi_k] - cs_row[lo_k]).clamp(0.0, 1.0) as f32;
                    }
                }
            }
        }
    }

    if feats.cols >= BM_FEATURE_DIM_V7 {
        let mut peaks = vec![0.0_f64; n_b];
        let has_ts_chg = m1.ts_change_probs.is_some_and(|s| !s.is_empty());
        if let Some(chg_p) = m1.ts_change_probs.filter(|s| !s.is_empty()) {
            let n_tok = chg_p.len();
            let tok_stride = if n_f > 0 {
                (round_ties_even((n_f as f64) / (n_tok as f64)) as usize).max(1)
            } else {
                M1_STRIDE
            };
            let tok_hop = (tok_stride as f64) / FRAME_RATE_HZ;
            let scale = FRAME_RATE_HZ / (tok_stride as f64);
            let max_tok_t = ((n_tok - 1) as f64) * tok_hop;
            for i in 0..n_b {
                let half_win = (0.45 * ibis[i]).max(0.20).clamp(0.20, 0.50);
                if !b_m1[i].is_finite() || b_m1[i] > max_tok_t + half_win + tok_hop {
                    continue;
                }
                let t_lo_f = round_decimal_9((b_m1[i] - half_win) * scale).floor();
                let t_lo = t_lo_f.clamp(0.0, n_tok as f64) as usize;
                let t_hi_f = round_decimal_9((b_m1[i] + half_win) * scale).ceil();
                let t_hi = t_hi_f.clamp(0.0, n_tok as f64) as usize;
                if t_lo < t_hi && t_lo < n_tok {
                    let mut max_v: Option<f64> = None;
                    for &raw in &chg_p[t_lo..t_hi] {
                        let v = raw as f64;
                        if v.is_finite() {
                            let vc = v.clamp(0.0, 1.0);
                            max_v = Some(match max_v {
                                Some(prev) => prev.max(vc),
                                None => vc,
                            });
                        }
                    }
                    if let Some(mv) = max_v {
                        peaks[i] = mv;
                    }
                }
            }
        }
        for i in 0..n_b {
            let row = feats.row_mut(i);
            row[114] = peaks[i] as f32;
            row[116] = if has_ts_chg { 1.0 } else { 0.0 };
        }
        let mut surr = Vec::with_capacity(10);
        for i in 0..n_b {
            surr.clear();
            let l_lo = i.saturating_sub(6);
            let l_hi = i.saturating_sub(1);
            for j in l_lo..l_hi {
                surr.push(peaks[j]);
            }
            let r_lo = (i + 2).min(n_b);
            let r_hi = (i + 7).min(n_b);
            for j in r_lo..r_hi {
                surr.push(peaks[j]);
            }
            let base = if surr.is_empty() {
                0.0
            } else {
                median_f64(&surr)?
            };
            feats.set(i, 115, (peaks[i] - base).clamp(0.0, 1.0) as f32);
        }
        if has_m1_grp {
            let tv4 = compute_lr_tv_distances(feats, 35, 10, 4);
            let tv8 = compute_lr_tv_distances(feats, 35, 10, 8);
            for i in 0..n_b {
                feats.set(i, 117, tv4[i]);
                feats.set(i, 118, tv8[i]);
            }
        }
        if has_m1_wts {
            let tv4 = compute_lr_tv_distances(feats, 96, 18, 4);
            let tv8 = compute_lr_tv_distances(feats, 96, 18, 8);
            for i in 0..n_b {
                feats.set(i, 119, tv4[i]);
                feats.set(i, 120, tv8[i]);
            }
        }
    }

    Ok(())
}

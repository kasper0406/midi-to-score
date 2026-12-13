//! Conditional written time-signature DP and Model 1 + BeatMetre probability fusion.

use std::collections::BTreeSet;

use score_domain::metre::MetreSegment;
use score_domain::numeric::{cmp_f64_numpy, round_decimal_12, round_ties_even};
use score_domain::vocabulary::{
    compatible_written_ts_ids, written_ts_quarters_per_beat, FRAME_RATE_HZ, M1_STRIDE,
};
use score_features::{normalize_timeline_origin_sec, round_decimal_9};

use crate::reconcile::config::ReconcilerError;

use super::boundaries::contiguous_bar_runs;
use super::grouping::LockSpanInt;
use super::predictions::{log_softmax_rows_f64, M1RefinerInputs};

/// Precompute fused per-beat written-TS log-probabilities combining BeatMetre and Model 1 logits.
pub(crate) fn compute_fused_beat_wts_log_probs(
    beats_sec: &[f64],
    bm_wts_logits: &[f64],
    n_wc: usize,
    m1: &M1RefinerInputs<'_>,
    bm_wts_weight: f64,
) -> Vec<f64> {
    let n_b = beats_sec.len();
    let mut q_wts = log_softmax_rows_f64(bm_wts_logits, n_b, n_wc);
    let Some((mw_logits, n_tok_w, mw_cols)) = m1.written_ts_logits else {
        return q_wts;
    };
    if n_b == 0 || n_tok_w == 0 || mw_cols != n_wc || mw_logits.len() != n_tok_w * mw_cols {
        return q_wts;
    }

    let m1_wts_lp = log_softmax_rows_f64(mw_logits, n_tok_w, mw_cols);
    let m1_tok_stride = match m1.n_event_frames.filter(|&n| n > 0) {
        Some(n_f) => (round_ties_even((n_f as f64) / (n_tok_w as f64)) as usize).max(1),
        None => M1_STRIDE,
    };
    let m1_origin = normalize_timeline_origin_sec(Some(m1.timeline_origin_sec));
    let last_bt_plus = beats_sec[n_b - 1] + 0.5;

    for bi_w in 0..n_b {
        let tb_s = round_decimal_12((beats_sec[bi_w] - m1_origin).max(0.0));
        let next_bt = if bi_w + 1 < n_b {
            beats_sec[bi_w + 1]
        } else {
            last_bt_plus
        };
        let tb_e = round_decimal_12((next_bt - m1_origin).max(tb_s));

        let t_lo_raw = round_ties_even(round_decimal_9(
            tb_s * FRAME_RATE_HZ / (m1_tok_stride as f64),
        )) as isize;
        let t_lo = t_lo_raw.clamp(0, (n_tok_w - 1) as isize) as usize;
        let t_hi_raw = round_ties_even(round_decimal_9(
            tb_e * FRAME_RATE_HZ / (m1_tok_stride as f64),
        )) as isize;
        let t_hi = t_hi_raw.min(n_tok_w as isize).max((t_lo + 1) as isize) as usize;

        let count = (t_hi - t_lo) as f64;
        for c in 0..n_wc {
            let mut sum_c = 0.0_f64;
            for t in t_lo..t_hi {
                sum_c += m1_wts_lp[t * n_wc + c];
            }
            let mean_c = sum_c / count;
            q_wts[bi_w * n_wc + c] =
                bm_wts_weight * q_wts[bi_w * n_wc + c] + (1.0 - bm_wts_weight) * mean_c;
        }
    }

    q_wts
}

/// Solve written time signatures for each contiguous grouping run using conditional relative-regret DP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_written_ts_for_bars(
    beats_sec: &[f64],
    q_wts: &[f64],
    n_wc: usize,
    cand_dbs: &[usize],
    cand_grps: &[usize],
    wts_spans: &[LockSpanInt],
    eff_w_cost_vec: &[f64],
    strong_w_peak_vec: &[bool],
    written_ts_min_dwell_bars: usize,
) -> Result<(Vec<MetreSegment>, f64), ReconcilerError> {
    let n_b = beats_sec.len();
    let num_bars_c = cand_dbs.len();
    let runs_c = contiguous_bar_runs(cand_grps);
    let w_dwell_cap = written_ts_min_dwell_bars.max(1);

    let mut segs_out: Vec<MetreSegment> = Vec::new();
    let mut wts_beat_sc_tot = 0.0_f64;
    let last_bt_plus = if n_b > 0 { beats_sec[n_b - 1] + 0.5 } else { 0.5 };

    for (s_bar, e_bar, g_id) in runs_c {
        let compat = compatible_written_ts_ids(g_id);
        let n_run = e_bar - s_bar;
        let n_c = compat.len();

        let mut bar_lp = vec![0.0_f64; n_run * n_c];
        let mut bar_w_pen = vec![0.0_f64; n_run];
        let mut bar_strong_w = vec![false; n_run];
        let mut bar_locked_ci: Vec<Option<usize>> = vec![None; n_run];

        let compat_idx: Vec<usize> = compat.iter().copied().filter(|&w| w < n_wc).collect();
        let n_comp_avail = compat_idx.len();
        let mut r_comp = if n_comp_avail > 0 {
            vec![0.0_f64; n_b * n_comp_avail]
        } else {
            vec![-10.0_f64; n_b * n_c]
        };
        let r_cols = if n_comp_avail > 0 { n_comp_avail } else { n_c };

        if n_comp_avail > 0 {
            for b_i in 0..n_b {
                let mut row_max = f64::NEG_INFINITY;
                for &w in &compat_idx {
                    let v = q_wts[b_i * n_wc + w];
                    if v > row_max || v.is_nan() {
                        row_max = v;
                    }
                }
                for (ci, &w) in compat_idx.iter().enumerate() {
                    r_comp[b_i * n_comp_avail + ci] = q_wts[b_i * n_wc + w] - row_max;
                }
            }
        }

        for bi in 0..n_run {
            let b_abs = s_bar + bi;
            let i_lo = cand_dbs[b_abs];
            let i_lo_wts = if b_abs == 0 { 0 } else { i_lo };
            let i_hi = if b_abs + 1 < num_bars_c {
                cand_dbs[b_abs + 1]
            } else {
                n_b
            };
            let i_hi_wts = i_hi.max(i_lo_wts + 1);
            bar_w_pen[bi] = eff_w_cost_vec[i_lo];
            bar_strong_w[bi] = strong_w_peak_vec[i_lo];

            let bar_t_s = if b_abs == 0 {
                beats_sec[0]
            } else {
                beats_sec[i_lo]
            };
            let bar_t_e = if i_hi < n_b {
                beats_sec[i_hi]
            } else {
                last_bt_plus
            };
            let mut bar_w_locks: BTreeSet<usize> = BTreeSet::new();
            for &sp in wts_spans {
                if bar_t_e > sp.t0 + 1e-6 && bar_t_s < sp.t1 - 1e-6 {
                    bar_w_locks.insert(sp.val);
                }
            }
            if bar_w_locks.len() > 1 {
                let sorted: Vec<usize> = bar_w_locks.into_iter().collect();
                return Err(ReconcilerError::InfeasibleLocks(format!(
                    "Conflicting written_ts locks {sorted:?} intersect bar {b_abs}."
                )));
            }
            if let Some(&req_w) = bar_w_locks.iter().next() {
                let Some(ci_match) = compat.iter().position(|&w| w == req_w) else {
                    return Err(ReconcilerError::InfeasibleLocks(format!(
                        "Written TS lock {req_w} incompatible with bar grouping {g_id}."
                    )));
                };
                bar_locked_ci[bi] = Some(ci_match);
            }

            let span_len = (i_hi_wts - i_lo_wts) as f64;
            for ci in 0..n_c {
                if bar_locked_ci[bi].is_some_and(|locked_ci| ci != locked_ci) {
                    bar_lp[bi * n_c + ci] = -1e12;
                } else if ci < n_comp_avail {
                    let mut sum_r = 0.0_f64;
                    for b_k in i_lo_wts..i_hi_wts {
                        sum_r += r_comp[b_k * r_cols + ci];
                    }
                    bar_lp[bi * n_c + ci] = sum_r / span_len;
                } else {
                    bar_lp[bi * n_c + ci] = -10.0;
                }
            }
        }

        if n_c == 1 {
            let w_id = compat[0];
            for bi in 0..n_run {
                wts_beat_sc_tot += bar_lp[bi * n_c];
            }
            segs_out.push(MetreSegment {
                start_bar: s_bar as i32,
                end_bar: e_bar as i32,
                pulse_grouping_id: g_id,
                written_ts_id: w_id,
                quarters_per_beat: written_ts_quarters_per_beat(w_id, Some(g_id)),
                runner_up_ts_id: None,
                ts_margin: 10.0,
            });
            continue;
        }

        let mut best_const_ci = 0usize;
        let mut best_const_w_sc = f64::NEG_INFINITY;
        for ci in 0..n_c {
            let mut s = 0.0_f64;
            for bi in 0..n_run {
                s += bar_lp[bi * n_c + ci];
            }
            if s > best_const_w_sc {
                best_const_w_sc = s;
                best_const_ci = ci;
            }
        }
        let const_w_valid = bar_locked_ci
            .iter()
            .all(|lock_opt| lock_opt.is_none_or(|locked| locked == best_const_ci));

        let mut future_w_locked = vec![false; n_run];
        let mut seen_w = false;
        for bi in (0..n_run).rev() {
            seen_w = seen_w || bar_locked_ci[bi].is_some();
            future_w_locked[bi] = seen_w;
        }

        let neg_inf = -1e18_f64;
        let mut dp_w_prev = vec![neg_inf; n_c * w_dwell_cap];
        let mut dp_w_cur = vec![neg_inf; n_c * w_dwell_cap];
        let mut bp_w = vec![0_i32; n_run * n_c * w_dwell_cap];

        for ci in 0..n_c {
            if bar_locked_ci[0].is_none_or(|locked| ci == locked) {
                dp_w_prev[ci * w_dwell_cap] = bar_lp[ci];
            }
        }

        for bi in 1..n_run {
            dp_w_cur.fill(neg_inf);
            let strong_w_peak = bar_strong_w[bi];
            let w_lock_boundary = bar_locked_ci[bi] != bar_locked_ci[bi - 1];
            let w_pen = if w_lock_boundary { 0.0 } else { bar_w_pen[bi] };
            let rem_bars = n_run - bi;

            for ci in 0..n_c {
                if bar_locked_ci[bi].is_some_and(|locked| ci != locked) {
                    continue;
                }
                let em_w = bar_lp[bi * n_c + ci];
                if w_dwell_cap >= 2 {
                    for d_i in 1..(w_dwell_cap - 1) {
                        dp_w_cur[ci * w_dwell_cap + d_i] =
                            dp_w_prev[ci * w_dwell_cap + (d_i - 1)] + em_w;
                        bp_w[(bi * n_c + ci) * w_dwell_cap + d_i] =
                            (ci * w_dwell_cap + (d_i - 1)) as i32;
                    }
                    let s_dm1 = dp_w_prev[ci * w_dwell_cap + (w_dwell_cap - 2)];
                    let s_d = dp_w_prev[ci * w_dwell_cap + (w_dwell_cap - 1)];
                    if s_d >= s_dm1 {
                        dp_w_cur[ci * w_dwell_cap + (w_dwell_cap - 1)] = s_d + em_w;
                        bp_w[(bi * n_c + ci) * w_dwell_cap + (w_dwell_cap - 1)] =
                            (ci * w_dwell_cap + (w_dwell_cap - 1)) as i32;
                    } else {
                        dp_w_cur[ci * w_dwell_cap + (w_dwell_cap - 1)] = s_dm1 + em_w;
                        bp_w[(bi * n_c + ci) * w_dwell_cap + (w_dwell_cap - 1)] =
                            (ci * w_dwell_cap + (w_dwell_cap - 2)) as i32;
                    }
                } else {
                    dp_w_cur[ci] = dp_w_prev[ci] + em_w;
                    bp_w[bi * n_c + ci] = ci as i32;
                }
            }

            if strong_w_peak || w_lock_boundary || future_w_locked[bi] || rem_bars >= w_dwell_cap {
                for ci in 0..n_c {
                    if bar_locked_ci[bi].is_some_and(|locked| ci != locked) {
                        continue;
                    }
                    let em_w = bar_lp[bi * n_c + ci];
                    let mut best_sw_w = neg_inf;
                    let mut best_sw_w_flat = 0_i32;
                    for pi in 0..n_c {
                        if pi == ci {
                            continue;
                        }
                        let p_di = if strong_w_peak || w_lock_boundary {
                            let mut bd = 0usize;
                            let mut bv = dp_w_prev[pi * w_dwell_cap];
                            for d in 1..w_dwell_cap {
                                let v = dp_w_prev[pi * w_dwell_cap + d];
                                if v > bv {
                                    bv = v;
                                    bd = d;
                                }
                            }
                            bd
                        } else {
                            w_dwell_cap - 1
                        };
                        let cand = dp_w_prev[pi * w_dwell_cap + p_di] - w_pen;
                        if cand > best_sw_w {
                            best_sw_w = cand;
                            best_sw_w_flat = (pi * w_dwell_cap + p_di) as i32;
                        }
                    }
                    let cand_tot = best_sw_w + em_w;
                    if cand_tot > dp_w_cur[ci * w_dwell_cap] {
                        dp_w_cur[ci * w_dwell_cap] = cand_tot;
                        bp_w[(bi * n_c + ci) * w_dwell_cap] = best_sw_w_flat;
                    }
                }
            }

            std::mem::swap(&mut dp_w_prev, &mut dp_w_cur);
        }

        let mut best_w_flat = 0usize;
        let mut best_dp_w_sc = dp_w_prev[0];
        for (idx, &v) in dp_w_prev.iter().enumerate().skip(1) {
            if v > best_dp_w_sc {
                best_dp_w_sc = v;
                best_w_flat = idx;
            }
        }

        let dec: Vec<usize> = if !const_w_valid || best_dp_w_sc > best_const_w_sc + 1e-6 {
            let mut d_vec = vec![0usize; n_run];
            let mut cur_wf = best_w_flat;
            for bi in (0..n_run).rev() {
                let c_i = cur_wf / w_dwell_cap;
                d_vec[bi] = c_i;
                if bi > 0 {
                    cur_wf = bp_w[(bi * n_c + c_i) * w_dwell_cap + (cur_wf % w_dwell_cap)] as usize;
                }
            }
            d_vec
        } else {
            vec![best_const_ci; n_run]
        };

        for bi in 0..n_run {
            wts_beat_sc_tot += bar_lp[bi * n_c + dec[bi]];
            if bi > 0 && dec[bi] != dec[bi - 1] && bar_locked_ci[bi] == bar_locked_ci[bi - 1] {
                wts_beat_sc_tot -= bar_w_pen[bi];
            }
        }

        let mut sub_s = 0usize;
        for bi in 1..=n_run {
            if bi == n_run || dec[bi] != dec[sub_s] {
                let w_idx = dec[sub_s];
                let best_w = compat[w_idx];
                let sub_len = (bi - sub_s) as f64;
                let mut sub_means = vec![0.0_f64; n_c];
                for j in 0..n_c {
                    let mut sum_j = 0.0_f64;
                    for b_k in sub_s..bi {
                        sum_j += bar_lp[b_k * n_c + j];
                    }
                    sub_means[j] = sum_j / sub_len;
                }
                let best_sc_w = sub_means[w_idx];
                let mut runners: Vec<(f64, usize)> = (0..n_c)
                    .filter(|&j| j != w_idx)
                    .map(|j| (sub_means[j], compat[j]))
                    .collect();
                runners.sort_by(|a, b| cmp_f64_numpy(b.0, a.0).then_with(|| b.1.cmp(&a.1)));
                let (runner_sc, runner_w) = runners[0];
                segs_out.push(MetreSegment {
                    start_bar: (s_bar + sub_s) as i32,
                    end_bar: (s_bar + bi) as i32,
                    pulse_grouping_id: g_id,
                    written_ts_id: best_w,
                    quarters_per_beat: written_ts_quarters_per_beat(best_w, Some(g_id)),
                    runner_up_ts_id: Some(runner_w),
                    ts_margin: best_sc_w - runner_sc,
                });
                sub_s = bi;
            }
        }
    }

    Ok((segs_out, wts_beat_sc_tot))
}

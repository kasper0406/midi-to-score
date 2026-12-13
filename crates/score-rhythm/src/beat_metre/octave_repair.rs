//! Closed-loop two-pass local octave repair via BeatMetre `octave_logits` and `tempo_scale` locks.

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, UserOverrideLock};
use score_domain::numeric::{median_f64, np_interp};
use score_domain::vocabulary::{ibi_sec_to_bin, NUM_IBI_BINS};

use crate::opening::prepend_opening_beats_for_notes;
use crate::reconcile::config::{ReconcilerConfig, ReconcilerError};
use crate::reconcile::locks::{lock_value_as_float, respects_user_locks, subtract_intervals};

use super::octave::decode_octave_viterbi_and_locks;
use super::predictions::OCTAVE_ONE;

/// Proposed Pass-2 `tempo_scale` locks and tempo-band bounds from BeatMetre octave decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct OctaveRepairPlan {
    pub local_locks: Vec<UserOverrideLock>,
    pub pass2_config: ReconcilerConfig,
}

fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    let step = (hi - lo) / ((n - 1) as f64);
    (0..n).map(|k| lo + (k as f64) * step).collect()
}

/// Decode octave Viterbi spans, clip around user tempo/anchor locks, and narrow whole-piece tempo band.
#[allow(clippy::too_many_arguments)]
pub fn prepare_octave_repair_pass2(
    grid: &BeatGridV2,
    octave_logits: &[f64],
    n_oct_cols: usize,
    reconciler_cfg: &ReconcilerConfig,
    locks: &[UserOverrideLock],
    min_dwell_beats: usize,
    switch_cost: f64,
    non_1x_prior_penalty: f64,
    min_span_conf: f64,
) -> Option<OctaveRepairPlan> {
    let n_b = grid.beats_sec.len();
    if n_b == 0 || n_oct_cols < 3 || octave_logits.len() != n_b * n_oct_cols {
        return None;
    }

    let (_oct_path, raw_local_locks) = decode_octave_viterbi_and_locks(
        &grid.beats_sec,
        octave_logits,
        n_oct_cols,
        min_dwell_beats,
        switch_cost,
        non_1x_prior_penalty,
        min_span_conf,
        0.10,
    );
    if raw_local_locks.is_empty() {
        return None;
    }

    let med_ibi = if n_b >= 2 {
        let diffs: Vec<f64> = grid.beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
        median_f64(&diffs).unwrap_or(0.5).max(0.05)
    } else {
        0.5
    };
    let t_horizon = grid.beats_sec[n_b - 1] + med_ibi.max(1.0);
    let has_user_tempo_or_anchor_lock = locks
        .iter()
        .any(|lk| matches!(lk.kind, LockKind::TempoScale | LockKind::Downbeat | LockKind::Beat));

    let local_locks: Vec<UserOverrideLock> = if has_user_tempo_or_anchor_lock {
        let pad_anchor = (0.6 * med_ibi).clamp(0.12, 1.0);
        let mut blocked_spans: Vec<(f64, f64)> = Vec::new();
        for lk in locks {
            let t0 = lk.time_sec;
            if !t0.is_finite() {
                continue;
            }
            match lk.kind {
                LockKind::TempoScale => {
                    let t1 = lk.end_time_sec.unwrap_or(t_horizon + 10.0);
                    if t1.is_finite() && t1 > t0 + 1e-9 {
                        blocked_spans.push((t0, t1));
                    }
                }
                LockKind::Downbeat | LockKind::Beat => {
                    blocked_spans.push(((t0 - pad_anchor).max(0.0), t0 + pad_anchor));
                }
                _ => {}
            }
        }
        let min_beats_req = min_dwell_beats.max(2);
        let mut clipped = Vec::new();
        for lk in &raw_local_locks {
            let was_open_end = lk.end_time_sec.is_none();
            let lk_lo = lk.time_sec;
            let lk_hi = lk.end_time_sec.unwrap_or(t_horizon + 10.0);
            for (s0, s1) in subtract_intervals(lk_lo, lk_hi, &blocked_spans) {
                if s1 <= s0 + 0.05 {
                    continue;
                }
                let n_in = grid
                    .beats_sec
                    .iter()
                    .filter(|&&bt| bt >= s0 - 1e-6 && bt <= s1 + 1e-6)
                    .count();
                if n_in < min_beats_req {
                    continue;
                }
                let end_v = if was_open_end && s1 >= t_horizon + 9.5 {
                    None
                } else {
                    Some(s1)
                };
                clipped.push(UserOverrideLock {
                    kind: LockKind::TempoScale,
                    time_sec: s0,
                    end_time_sec: end_v,
                    value: lk.value,
                });
            }
        }
        if clipped.is_empty() {
            return None;
        }
        clipped
    } else {
        raw_local_locks
    };

    let mut pass2_cfg = *reconciler_cfg;
    if !has_user_tempo_or_anchor_lock
        && local_locks.len() == 1
        && local_locks[0].time_sec <= 0.01
        && local_locks[0].end_time_sec.is_none()
    {
        let primary_ibi = 60.0 / grid.tempo_bpm_median.max(1e-3);
        let primary_bin = ibi_sec_to_bin(primary_ibi);
        let sc = lock_value_as_float(local_locks[0].value).unwrap_or(1.0);
        let cfg_lo = reconciler_cfg.tempo_band_min_bin.min(NUM_IBI_BINS - 1);
        let cfg_hi = reconciler_cfg.tempo_band_max_bin.min(NUM_IBI_BINS - 1);
        if sc < 0.75 && primary_bin + 6 <= NUM_IBI_BINS - 1 {
            let new_lo = cfg_lo.max((primary_bin + 6).min(NUM_IBI_BINS - 1));
            if new_lo > cfg_hi {
                return None;
            }
            pass2_cfg.tempo_band_min_bin = new_lo;
            pass2_cfg.tempo_band_max_bin = cfg_hi;
        } else if sc > 1.35 && primary_bin >= 6 {
            let new_hi = cfg_hi.min(primary_bin - 6);
            if cfg_lo > new_hi {
                return None;
            }
            pass2_cfg.tempo_band_min_bin = cfg_lo;
            pass2_cfg.tempo_band_max_bin = new_hi;
        }
    }

    Some(OctaveRepairPlan {
        local_locks,
        pass2_config: pass2_cfg,
    })
}

/// Evaluate strict common-time-sample acceptance of a Pass-2 repaired grid against `p_1x`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_octave_repair_acceptance(
    grid1: &BeatGridV2,
    oct_probs1: &[f64],
    n_oct1_cols: usize,
    grid2: &BeatGridV2,
    oct_probs2: &[f64],
    n_oct2_cols: usize,
    local_locks: &[UserOverrideLock],
    min_p1x_gain: f64,
) -> Option<BeatGridV2> {
    let b1 = &grid1.beats_sec;
    let b2 = &grid2.beats_sec;
    if b1.is_empty()
        || b2.len() < 2
        || n_oct1_cols < 3
        || n_oct2_cols < 3
        || oct_probs1.len() != b1.len() * n_oct1_cols
        || oct_probs2.len() != b2.len() * n_oct2_cols
    {
        return None;
    }

    let p1_1x: Vec<f64> = (0..b1.len())
        .map(|i| oct_probs1[i * n_oct1_cols + OCTAVE_ONE])
        .collect();
    let p2_1x: Vec<f64> = (0..b2.len())
        .map(|i| oct_probs2[i * n_oct2_cols + OCTAVE_ONE])
        .collect();
    if !p1_1x.iter().all(|v| v.is_finite()) || !p2_1x.iter().all(|v| v.is_finite()) {
        return None;
    }

    let t_max_all = b1[b1.len() - 1].max(b2[b2.len() - 1]);
    let mut span_gains: Vec<f64> = Vec::new();
    let mut span_weights: Vec<f64> = Vec::new();
    let mut any_requested_density_move = false;

    for lk in local_locks {
        let lo_t = lk.time_sec;
        let hi_t = lk.end_time_sec.unwrap_or(t_max_all);
        if hi_t <= lo_t + 0.05 {
            continue;
        }
        let sc_req = lock_value_as_float(lk.value).unwrap_or(1.0);
        let n1_in = b1.iter().filter(|&&b| b >= lo_t && b <= hi_t).count();
        let n2_in = b2.iter().filter(|&&b| b >= lo_t && b <= hi_t).count();
        if (sc_req > 1.25 && n2_in > n1_in) || (sc_req < 0.80 && n2_in < n1_in) {
            any_requested_density_move = true;
        }
        let n_grid = ((((hi_t - lo_t) / 0.10).round_ties_even() as usize) + 1).max(4);
        let t_eval = linspace(lo_t, hi_t, n_grid);
        let p1_eval = np_interp(&t_eval, b1, &p1_1x).ok()?;
        let p2_eval = np_interp(&t_eval, b2, &p2_1x).ok()?;
        let mean_gain = p1_eval
            .iter()
            .zip(p2_eval.iter())
            .map(|(a, b)| b - a)
            .sum::<f64>()
            / (n_grid as f64);
        span_gains.push(mean_gain);
        span_weights.push(hi_t - lo_t);
    }

    if span_gains.is_empty() || !any_requested_density_move {
        return None;
    }
    let w_sum: f64 = span_weights.iter().sum();
    if !(w_sum.is_finite() && w_sum > 0.0) {
        return None;
    }
    let mean_span_gain: f64 = span_gains
        .iter()
        .zip(span_weights.iter())
        .map(|(g, w)| g * w)
        .sum::<f64>()
        / w_sum;
    if !mean_span_gain.is_finite() || mean_span_gain < min_p1x_gain {
        return None;
    }

    let n_piece = ((((t_max_all / 0.25).round_ties_even() as isize) + 1).max(16)) as usize;
    let t_piece = linspace(b1[0].min(b2[0]), t_max_all, n_piece);
    let p1_whole_vec = np_interp(&t_piece, b1, &p1_1x).ok()?;
    let p2_whole_vec = np_interp(&t_piece, b2, &p2_1x).ok()?;
    let p1_whole = p1_whole_vec.iter().sum::<f64>() / (n_piece as f64);
    let p2_whole = p2_whole_vec.iter().sum::<f64>() / (n_piece as f64);
    if !(p1_whole.is_finite() && p2_whole.is_finite()) || p2_whole < p1_whole - 0.005 {
        return None;
    }

    let mut out = grid2.clone();
    out.debug.insert("local_octave_repaired".to_string(), 1.0);
    out.debug
        .insert("local_octave_locks_count".to_string(), local_locks.len() as f64);
    Some(out)
}

/// Orchestrate closed-loop 2-pass octave repair using caller-provided reconciler and BeatMetre predictor hooks.
#[allow(clippy::too_many_arguments)]
pub fn repair_grid_local_octaves_two_pass<FRec, FPred, E>(
    grid: &BeatGridV2,
    octave_logits1: &[f64],
    octave_probs1: &[f64],
    n_oct1_cols: usize,
    ibi_probs_flat: Option<&[f64]>,
    n_ibi_frames: usize,
    work_notes: &[NoteEvent],
    reconciler_cfg: &ReconcilerConfig,
    locks: &[UserOverrideLock],
    min_dwell_beats: usize,
    switch_cost: f64,
    non_1x_prior_penalty: f64,
    min_span_conf: f64,
    min_p1x_gain: f64,
    mut reconcile_fn: FRec,
    mut predict_bm_fn: FPred,
) -> Result<Option<(BeatGridV2, usize)>, E>
where
    FRec: FnMut(&[UserOverrideLock], &ReconcilerConfig) -> Result<Result<BeatGridV2, ReconcilerError>, E>,
    FPred: FnMut(&[f64]) -> Result<(Vec<f64>, usize), E>,
{
    let Some(plan) = prepare_octave_repair_pass2(
        grid,
        octave_logits1,
        n_oct1_cols,
        reconciler_cfg,
        locks,
        min_dwell_beats,
        switch_cost,
        non_1x_prior_penalty,
        min_span_conf,
    ) else {
        return Ok(None);
    };

    let mut combined_locks = locks.to_vec();
    combined_locks.extend(plan.local_locks.iter().cloned());

    let mut g2 = match reconcile_fn(&combined_locks, &plan.pass2_config)? {
        Ok(g) => g,
        Err(_) => return Ok(None),
    };
    if g2.beats_sec.len() < 2 {
        return Ok(None);
    }

    g2 = prepend_opening_beats_for_notes(&g2, work_notes, locks, 0.25, 0.15, 0.08, 8, None, false);
    g2.locks = locks.to_vec();
    if !respects_user_locks(&g2, locks, ibi_probs_flat, n_ibi_frames, None, false) {
        return Ok(None);
    }

    let (oct_probs2, n_oct2_cols) = predict_bm_fn(&g2.beats_sec)?;
    Ok(evaluate_octave_repair_acceptance(
        grid,
        octave_probs1,
        n_oct1_cols,
        &g2,
        &oct_probs2,
        n_oct2_cols,
        &plan.local_locks,
        min_p1x_gain,
    )
    .map(|accepted| (accepted, plan.local_locks.len())))
}

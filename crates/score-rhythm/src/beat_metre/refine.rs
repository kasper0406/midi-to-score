//! Conditional BeatMetre bar-phase, pulse-grouping, and written time-signature refinement.

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, UserOverrideLock};
use score_domain::numeric::median_f64;
use score_domain::vocabulary::NUM_PULSE_GROUPINGS;

use crate::reconcile::config::ReconcilerError;
use crate::reconcile::locks::respects_user_locks;

use super::boundaries::{refine_metre_boundaries_locally_with_relax, LocalBeatOnsetStats};
use super::grouping::{
    build_beat_constraint_table, candidate_satisfies_pickup_and_wts,
    enumerate_constant_metre_hypotheses, evaluate_incoming_grid_hypothesis,
    parse_and_validate_refiner_locks, run_dp_with_pickup_guard, score_gp_sequence,
};
use super::predictions::{
    extract_beat_ts_change_peaks, log_softmax_rows_f64, resolve_downbeat_probs_calibrated,
    resolve_probs_2d, BeatMetrePredsView, M1RefinerInputs, PhaseEmissionTable, NUM_PHASE_CLASSES,
    OCTAVE_DOUBLE, OCTAVE_HALF, OCTAVE_ONE,
};
use super::written_scale::{compute_fused_beat_wts_log_probs, solve_written_ts_for_bars};

/// Configuration parameters for [`refine_grid_with_beat_metre`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeatMetreRefinerConfig {
    pub metre_change_cost: f64,
    pub boundary_bonus: f64,
    pub min_dwell_bars: usize,
    pub strong_boundary_thresh: f64,
    pub written_ts_change_cost: f64,
    pub written_ts_min_dwell_bars: usize,
    pub grouping_weight: f64,
    pub downbeat_weight: f64,
    pub bm_wts_weight: f64,
    pub wts_rel_weight: f64,
    pub joint_wts_change_frac: f64,
    pub incomplete_bar_switch_cost: f64,
    pub local_boundary_max_shift_bars: usize,
    pub bar_phase_resync_cost: f64,
    pub bar_phase_resync_min_dwell_bars: usize,
    pub downbeat_logit_bias: f64,
    pub downbeat_logit_temp: f64,
    pub phase_prior_alpha: f64,
    pub phase_log_prior: Option<[f64; NUM_PHASE_CLASSES]>,
    pub phase_bpb_log_bonus: f64,
    pub renorm_active_groupings: bool,
}

impl Default for BeatMetreRefinerConfig {
    fn default() -> Self {
        Self {
            metre_change_cost: 120.0,
            boundary_bonus: 10.0,
            min_dwell_bars: 6,
            strong_boundary_thresh: 0.25,
            written_ts_change_cost: 65.0,
            written_ts_min_dwell_bars: 6,
            grouping_weight: 1.0,
            downbeat_weight: 1.2,
            bm_wts_weight: 0.75,
            wts_rel_weight: 0.5,
            joint_wts_change_frac: 0.25,
            incomplete_bar_switch_cost: 9.0,
            local_boundary_max_shift_bars: 2,
            bar_phase_resync_cost: 28.0,
            bar_phase_resync_min_dwell_bars: 6,
            downbeat_logit_bias: 0.0,
            downbeat_logit_temp: 1.0,
            phase_prior_alpha: 0.0,
            phase_log_prior: None,
            phase_bpb_log_bonus: 0.0,
            renorm_active_groupings: false,
        }
    }
}

/// Renormalize per-beat grouping log-probabilities over `active_groupings` only.
/// Inactive classes are set to `f64::NEG_INFINITY` so `exp(grp_lp)` sums to `1.0`.
pub(crate) fn renorm_log_probs_active(
    grp_lp: &mut [f64],
    n_b: usize,
    n_gc: usize,
    active_groupings: &[usize],
) {
    if n_b == 0 || n_gc == 0 || active_groupings.is_empty() {
        return;
    }
    let mut is_active = vec![false; n_gc];
    for &g in active_groupings {
        if g < n_gc {
            is_active[g] = true;
        }
    }
    for i in 0..n_b {
        let base = i * n_gc;
        let mut max_v = f64::NEG_INFINITY;
        for &g in active_groupings {
            if g < n_gc {
                let v = grp_lp[base + g];
                if v > max_v || v.is_nan() {
                    max_v = v;
                }
            }
        }
        let mut sum_e = 0.0_f64;
        for &g in active_groupings {
            if g < n_gc {
                sum_e += (grp_lp[base + g] - max_v).exp();
            }
        }
        let lse = max_v + sum_e.ln();
        for c in 0..n_gc {
            if is_active[c] {
                grp_lp[base + c] -= lse;
            } else {
                grp_lp[base + c] = f64::NEG_INFINITY;
            }
        }
    }
}

/// Refine a candidate `BeatGridV2`'s bar phase, pulse grouping, and written time signature
/// via conservative conditional Viterbi jointly scored against constant-metre and incoming paths.
pub fn refine_grid_with_beat_metre(
    grid: &BeatGridV2,
    bm_preds: &BeatMetrePredsView<'_>,
    m1_preds: &M1RefinerInputs<'_>,
    locks: &[UserOverrideLock],
    cfg: &BeatMetreRefinerConfig,
    notes: Option<&[NoteEvent]>,
    local_onset_stats: Option<&LocalBeatOnsetStats>,
) -> Result<BeatGridV2, ReconcilerError> {
    let beats_sec = grid.beats_sec.clone();
    let n_b = beats_sec.len();
    let n_gc_avail = bm_preds
        .grouping_logits
        .map(|(_, c)| c)
        .or_else(|| bm_preds.grouping_probs.map(|(_, c)| c))
        .unwrap_or(NUM_PULSE_GROUPINGS);

    let parsed = parse_and_validate_refiner_locks(&beats_sec, locks, &grid.locks, n_gc_avail)?;

    let has_db_logits = bm_preds.downbeat_logits.is_some_and(|d| d.len() == n_b);
    let has_phase_8_logits = bm_preds
        .phase_logits
        .is_some_and(|(p, c)| c == NUM_PHASE_CLASSES && p.len() == n_b * NUM_PHASE_CLASSES);
    let has_phase_8_probs = bm_preds
        .phase_probs
        .is_some_and(|(p, c)| c == NUM_PHASE_CLASSES && p.len() == n_b * NUM_PHASE_CLASSES);
    if n_b < 2 || (!has_db_logits && !has_phase_8_logits && !has_phase_8_probs) {
        return Ok(BeatGridV2::new(
            beats_sec,
            grid.downbeat_indices.clone(),
            grid.metre_segments.clone(),
            grid.pickup_beats,
            grid.tempo_bpm_median,
            grid.beat_confidences.clone(),
            parsed.eff_locks,
            grid.debug.clone(),
        ));
    }

    if !cfg.phase_prior_alpha.is_finite()
        || !cfg.phase_bpb_log_bonus.is_finite()
        || cfg
            .phase_log_prior
            .is_some_and(|lp| lp.iter().any(|v| !v.is_finite()))
    {
        return Err(ReconcilerError::InvalidArgument(
            "Non-finite phase_prior_alpha, phase_bpb_log_bonus, or phase_log_prior".to_string(),
        ));
    }

    let (raw_db_p, db_len) = {
        if !cfg.downbeat_logit_bias.is_finite()
            || !cfg.downbeat_logit_temp.is_finite()
            || cfg.downbeat_logit_temp <= 0.0
        {
            return Err(ReconcilerError::InvalidArgument(format!(
                "Invalid downbeat logit calibration: bias={}, temp={}",
                cfg.downbeat_logit_bias, cfg.downbeat_logit_temp
            )));
        }
        resolve_downbeat_probs_calibrated(
            bm_preds,
            cfg.downbeat_logit_bias,
            cfg.downbeat_logit_temp,
        )
        .ok_or_else(|| {
            ReconcilerError::InvalidShape("Missing BeatMetre downbeat predictions".to_string())
        })?
    };
    if db_len != n_b {
        return Err(ReconcilerError::InvalidShape(format!(
            "downbeat_probs length {db_len} != n_beats {n_b}"
        )));
    }
    let mut db_p = vec![0.0_f64; n_b];
    let mut log_db = vec![0.0_f64; n_b];
    let mut log_not_db = vec![0.0_f64; n_b];
    for i in 0..n_b {
        let p = raw_db_p[i].clamp(1e-5, 1.0 - 1e-5);
        db_p[i] = p;
        log_db[i] = p.ln();
        log_not_db[i] = (1.0 - p).ln();
    }

    let phase_tbl = if let Some((pl, c)) = bm_preds.phase_logits {
        if c != NUM_PHASE_CLASSES || pl.len() != n_b * NUM_PHASE_CLASSES {
            return Err(ReconcilerError::InvalidShape(format!(
                "phase_logits shape mismatch for n_beats={n_b}, n_pc={c}"
            )));
        }
        if pl.iter().any(|v| !v.is_finite()) {
            return Err(ReconcilerError::InvalidArgument(
                "Non-finite value in phase_logits".to_string(),
            ));
        }
        PhaseEmissionTable::from_phase_8(
            log_softmax_rows_f64(pl, n_b, NUM_PHASE_CLASSES),
            cfg.phase_prior_alpha,
            cfg.phase_log_prior.as_ref(),
        )
        .with_bpb_log_bonus(cfg.phase_bpb_log_bonus)
    } else if let Some((pp, c)) = bm_preds.phase_probs {
        if c != NUM_PHASE_CLASSES || pp.len() != n_b * NUM_PHASE_CLASSES {
            return Err(ReconcilerError::InvalidShape(format!(
                "phase_probs shape mismatch for n_beats={n_b}, n_pc={c}"
            )));
        }
        if pp.iter().any(|v| !v.is_finite()) {
            return Err(ReconcilerError::InvalidArgument(
                "Non-finite value in phase_probs".to_string(),
            ));
        }
        let phase_lp_8: Vec<f64> = pp.iter().map(|&v| v.clamp(1e-5, 1.0).ln()).collect();
        PhaseEmissionTable::from_phase_8(
            phase_lp_8,
            cfg.phase_prior_alpha,
            cfg.phase_log_prior.as_ref(),
        )
        .with_bpb_log_bonus(cfg.phase_bpb_log_bonus)
    } else {
        PhaseEmissionTable::from_binary(log_db, log_not_db)
    };

    let (grp_lg_slice, n_gc) = bm_preds.grouping_logits.ok_or_else(|| {
        ReconcilerError::InvalidShape("Missing BeatMetre grouping_logits".to_string())
    })?;
    if grp_lg_slice.len() != n_b * n_gc || n_gc == 0 {
        return Err(ReconcilerError::InvalidShape(format!(
            "grouping_logits shape mismatch for n_beats={n_b}, n_gc={n_gc}"
        )));
    }
    let tbl = build_beat_constraint_table(&beats_sec, &parsed, n_gc)?;
    let mut grp_lp = log_softmax_rows_f64(grp_lg_slice, n_b, n_gc);
    if cfg.renorm_active_groupings {
        renorm_log_probs_active(&mut grp_lp, n_b, n_gc, &tbl.active_groupings);
    }
    let grp_p: Vec<f64> = grp_lp.iter().map(|&v| v.exp()).collect();

    let (wts_lg_slice, n_wc) = bm_preds.written_ts_logits.ok_or_else(|| {
        ReconcilerError::InvalidShape("Missing BeatMetre written_ts_logits".to_string())
    })?;
    if wts_lg_slice.len() != n_b * n_wc || n_wc == 0 {
        return Err(ReconcilerError::InvalidShape(format!(
            "written_ts_logits shape mismatch for n_beats={n_b}, n_wc={n_wc}"
        )));
    }

    let (oct_p, oct_rows, oct_cols) = resolve_probs_2d(bm_preds.octave_probs, bm_preds.octave_logits)
        .ok_or_else(|| {
            ReconcilerError::InvalidShape("Missing BeatMetre octave predictions".to_string())
        })?;
    if oct_rows != n_b || oct_cols < 3 {
        return Err(ReconcilerError::InvalidShape(format!(
            "octave_probs shape mismatch for n_beats={n_b}: ({oct_rows}, {oct_cols})"
        )));
    }

    // Per-beat Model 1 ts_change boundary peak and bounded switch penalties
    let ts_chg = extract_beat_ts_change_peaks(
        &beats_sec,
        m1_preds.ts_change_probs,
        m1_preds.n_event_frames,
        m1_preds.timeline_origin_sec,
    );
    let mut eff_switch_cost = Vec::with_capacity(n_b);
    let mut eff_w_cost_vec = Vec::with_capacity(n_b);
    let mut strong_g_peak_vec = Vec::with_capacity(n_b);
    let mut strong_w_peak_vec = Vec::with_capacity(n_b);
    for &c_v in &ts_chg {
        let b_m1 = (c_v.max(0.01) / 0.05).ln().clamp(-1.6, 3.0);
        eff_switch_cost.push(12.0_f64.max(cfg.metre_change_cost - cfg.boundary_bonus * b_m1));
        eff_w_cost_vec.push(6.0_f64.max(cfg.written_ts_change_cost - 0.5 * cfg.boundary_bonus * b_m1));
        let is_strong = c_v >= cfg.strong_boundary_thresh;
        strong_g_peak_vec.push(is_strong);
        strong_w_peak_vec.push(is_strong);
    }

    // 1. Best lock-feasible global constant-metre candidate per grouping
    let (const_sc, const_hyps) = enumerate_constant_metre_hypotheses(
        n_b,
        &grp_lp,
        n_gc,
        &phase_tbl,
        cfg.grouping_weight,
        cfg.downbeat_weight,
        &parsed,
        &tbl,
    );

    // 2. Incoming grid candidate evaluated under exact same objective
    let (inc_valid, inc_sc, inc_dbs, inc_bar_grps) = evaluate_incoming_grid_hypothesis(
        grid,
        n_b,
        &grp_lp,
        n_gc,
        &phase_tbl,
        &eff_switch_cost,
        cfg.grouping_weight,
        cfg.downbeat_weight,
        cfg.incomplete_bar_switch_cost,
        cfg.bar_phase_resync_cost,
        &parsed,
        &tbl,
    );

    // 3. Dwell- and boundary-gated bar-aligned Viterbi DP
    let (mut dp_sc, dp_valid, dp_db_indices, dp_bar_groupings) = run_dp_with_pickup_guard(
        n_b,
        &db_p,
        &grp_lp,
        &grp_p,
        n_gc,
        &phase_tbl,
        &eff_switch_cost,
        &strong_g_peak_vec,
        cfg.grouping_weight,
        cfg.downbeat_weight,
        cfg.min_dwell_bars,
        cfg.incomplete_bar_switch_cost,
        cfg.bar_phase_resync_cost,
        cfg.bar_phase_resync_min_dwell_bars,
        &parsed,
        &tbl,
    );

    let q_wts =
        compute_fused_beat_wts_log_probs(&beats_sec, wts_lg_slice, n_wc, m1_preds, cfg.bm_wts_weight);

    let has_local_notes_or_stats = notes.is_some_and(|ns| !ns.is_empty())
        || local_onset_stats.is_some_and(|s| s.subdiv.len() == n_b);

    let mut raw_hypotheses: Vec<(Vec<usize>, Vec<usize>)> = const_hyps;
    if inc_valid && !inc_dbs.is_empty() {
        raw_hypotheses.push((inc_dbs, inc_bar_grps));
    }
    let mut dp_dropped_post_refine = 0.0_f64;
    if dp_valid && !dp_db_indices.is_empty() {
        let relax_mask: Vec<bool> = (0..n_b)
            .map(|i| {
                parsed.locked_db_beats.contains(&i)
                    || tbl.constraint_changed[i]
                    || tbl.force_db_boundary[i]
                    || tbl.in_wts_split_zone[i]
            })
            .collect();
        let (dp_ref_dbs, dp_ref_grps) =
            if has_local_notes_or_stats && cfg.local_boundary_max_shift_bars > 0 {
                refine_metre_boundaries_locally_with_relax(
                    &dp_db_indices,
                    &dp_bar_groupings,
                    &beats_sec,
                    &grp_lp,
                    n_gc,
                    &phase_tbl,
                    notes,
                    local_onset_stats,
                    Some(&eff_switch_cost),
                    cfg.grouping_weight,
                    cfg.downbeat_weight,
                    cfg.incomplete_bar_switch_cost,
                    cfg.bar_phase_resync_cost,
                    cfg.local_boundary_max_shift_bars,
                    2.0,
                    Some(&parsed.locked_db_beats),
                    Some(&tbl.beat_allowed_g),
                    Some(&tbl.force_db_boundary),
                    Some(&tbl.beat_locked_wts),
                    Some(&relax_mask),
                )
            } else {
                (dp_db_indices.clone(), dp_bar_groupings.clone())
            };
        let chosen_dp = if !tbl.has_eff_locks
            || candidate_satisfies_pickup_and_wts(&dp_ref_dbs, &dp_ref_grps, &parsed, &tbl, n_b)
        {
            Some((dp_ref_dbs, dp_ref_grps))
        } else if candidate_satisfies_pickup_and_wts(
            &dp_db_indices,
            &dp_bar_groupings,
            &parsed,
            &tbl,
            n_b,
        ) {
            Some((dp_db_indices, dp_bar_groupings))
        } else {
            dp_dropped_post_refine = 1.0;
            dp_sc = f64::NAN;
            None
        };
        if let Some((use_dbs, use_grps)) = chosen_dp {
            dp_sc = score_gp_sequence(
                &use_dbs,
                &use_grps,
                n_b,
                &grp_lp,
                n_gc,
                &phase_tbl,
                &eff_switch_cost,
                cfg.grouping_weight,
                cfg.downbeat_weight,
                cfg.incomplete_bar_switch_cost,
                cfg.bar_phase_resync_cost,
                &parsed,
                &tbl,
            );
            raw_hypotheses.push((use_dbs, use_grps));
        }
    }

    let mut dedup_hyps: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(raw_hypotheses.len());
    for hyp in raw_hypotheses {
        if !dedup_hyps.iter().any(|existing| existing == &hyp) {
            dedup_hyps.push(hyp);
        }
    }
    if dedup_hyps.is_empty() {
        return Err(ReconcilerError::InfeasibleLocks(
            "No feasible downbeat/metre path satisfies user locks in refine_grid_with_beat_metre."
                .to_string(),
        ));
    }

    let mut best_joint_sc = -1e18_f64;
    let mut best_wts_sc = -1e18_f64;
    let mut downbeat_indices: Vec<usize> = Vec::new();
    let mut segments = Vec::new();
    for (c_dbs, c_grps) in &dedup_hyps {
        let gp_sc_c = score_gp_sequence(
            c_dbs,
            c_grps,
            n_b,
            &grp_lp,
            n_gc,
            &phase_tbl,
            &eff_switch_cost,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            cfg.incomplete_bar_switch_cost,
            cfg.bar_phase_resync_cost,
            &parsed,
            &tbl,
        );
        let (segs_c, wts_sc_c) = solve_written_ts_for_bars(
            &beats_sec,
            &q_wts,
            n_wc,
            c_dbs,
            c_grps,
            &parsed.wts_spans,
            &eff_w_cost_vec,
            &strong_w_peak_vec,
            cfg.written_ts_min_dwell_bars,
        )?;
        let mut cross_wts_pen = 0.0_f64;
        for s_i in 1..segs_c.len() {
            let prev_s = segs_c[s_i - 1];
            let cur_s = segs_c[s_i];
            if cur_s.written_ts_id != prev_s.written_ts_id
                && cur_s.pulse_grouping_id != prev_s.pulse_grouping_id
            {
                let b_beat = if cur_s.start_bar >= 0 && (cur_s.start_bar as usize) < c_dbs.len() {
                    c_dbs[cur_s.start_bar as usize]
                } else {
                    0
                };
                if b_beat < n_b && !tbl.constraint_changed[b_beat] {
                    cross_wts_pen +=
                        cfg.joint_wts_change_frac * cfg.wts_rel_weight * eff_w_cost_vec[b_beat];
                }
            }
        }
        let joint_sc_c = gp_sc_c + cfg.wts_rel_weight * wts_sc_c - cross_wts_pen;
        if joint_sc_c > best_joint_sc + 1e-6 || segments.is_empty() {
            best_joint_sc = joint_sc_c;
            best_wts_sc = wts_sc_c;
            downbeat_indices = c_dbs.clone();
            segments = segs_c;
        }
    }

    let (mut sum_half, mut sum_one, mut sum_dbl) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n_b {
        sum_half += oct_p[i * oct_cols + OCTAVE_HALF];
        sum_one += oct_p[i * oct_cols + OCTAVE_ONE];
        sum_dbl += oct_p[i * oct_cols + OCTAVE_DOUBLE];
    }
    let inv_nb = 1.0 / (n_b as f64);
    let p_half = sum_half * inv_nb;
    let p_one = sum_one * inv_nb;
    let p_dbl = sum_dbl * inv_nb;

    let mut new_debug = grid.debug.clone();
    new_debug.insert("bm_octave_p_half".to_string(), p_half);
    new_debug.insert("bm_octave_p_1x".to_string(), p_one);
    new_debug.insert("bm_octave_p_double".to_string(), p_dbl);
    new_debug.insert("bm_const_score".to_string(), const_sc);
    new_debug.insert(
        "bm_incoming_score".to_string(),
        if inc_valid { inc_sc } else { f64::NAN },
    );
    new_debug.insert("bm_dp_score".to_string(), dp_sc);
    new_debug.insert(
        "bm_dp_dropped_post_refine".to_string(),
        dp_dropped_post_refine,
    );
    new_debug.insert("bm_num_segments".to_string(), segments.len() as f64);
    new_debug.insert("beat_metre_refined".to_string(), 1.0);
    new_debug.insert("bm_joint_decoder".to_string(), 1.0);
    new_debug.insert("bm_joint_candidates".to_string(), dedup_hyps.len() as f64);
    new_debug.insert("bm_joint_best_score".to_string(), best_joint_sc);
    new_debug.insert("bm_joint_wts_score".to_string(), best_wts_sc);

    let ibis: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
    let med_ibi = median_f64(&ibis).unwrap_or(0.5);
    let bpm = 60.0 / med_ibi.max(1e-3);

    let pickup_beats = downbeat_indices.first().copied().unwrap_or(0);
    let out_grid = BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        segments,
        pickup_beats,
        bpm,
        grid.beat_confidences.clone(),
        parsed.eff_locks.clone(),
        new_debug,
    );
    if !parsed.eff_locks.is_empty() {
        let non_tempo_locks: Vec<UserOverrideLock> = parsed
            .eff_locks
            .iter()
            .filter(|lk| lk.kind != LockKind::TempoScale)
            .cloned()
            .collect();
        if !non_tempo_locks.is_empty()
            && !respects_user_locks(&out_grid, &non_tempo_locks, None, 0, None, false)
        {
            return Err(ReconcilerError::InfeasibleLocks(
                "Refined BeatMetre grid failed user lock verification.".to_string(),
            ));
        }
    }

    Ok(out_grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beat_metre::candidate_score::score_candidate_grid_with_beat_metre;
    use crate::beat_metre::predictions::{
        resolve_downbeat_probs, softmax_rows_f64, BM_DP_GROUPINGS,
    };
    use score_domain::metre::MetreSegment;
    use score_domain::vocabulary::NUM_WRITTEN_TS;

    fn next_f64_signed(state: &mut u64, scale: f64) -> f64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        let u = (x as f64) / (u64::MAX as f64);
        (u * 2.0 - 1.0) * scale
    }

    #[test]
    fn phase_8_dp_vs_rescore_parity() {
        let n_b = 24usize;
        let n_gc = NUM_PULSE_GROUPINGS;
        let n_wc = NUM_WRITTEN_TS;
        let beats_sec: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();

        let mut rng = 0x5EED_CAFE_1234_5678_u64;
        let mut phase_logits = vec![0.0_f64; n_b * NUM_PHASE_CLASSES];
        for v in &mut phase_logits {
            *v = next_f64_signed(&mut rng, 4.0);
        }
        // Strongly favor a pickup grid with db0 = 2 in 4/4 for the incoming-grid test case.
        let mut grp_logits = vec![0.0_f64; n_b * n_gc];
        for i in 0..n_b {
            for g in 0..n_gc {
                grp_logits[i * n_gc + g] = next_f64_signed(&mut rng, 1.5);
            }
            grp_logits[i * n_gc + 2] += 2.0; // grouping 2 (4/4)
        }
        let wts_logits = vec![0.0_f64; n_b * n_wc];
        let oct_logits: Vec<f64> = (0..n_b).flat_map(|_| [-4.0, 4.0, -4.0]).collect();

        let preds = BeatMetrePredsView {
            n_beats: n_b,
            phase_logits: Some((&phase_logits, NUM_PHASE_CLASSES)),
            grouping_logits: Some((&grp_logits, n_gc)),
            written_ts_logits: Some((&wts_logits, n_wc)),
            octave_logits: Some((&oct_logits, 3)),
            ..BeatMetrePredsView::default()
        };

        // 1. Derived downbeat_probs matches softmax(phase_logits)[i, 0] to < 1e-12.
        let (db_derived, len_d) = resolve_downbeat_probs(&preds).unwrap();
        assert_eq!(len_d, n_b);
        let sm = softmax_rows_f64(&phase_logits, n_b, NUM_PHASE_CLASSES);
        for i in 0..n_b {
            let row = &phase_logits[i * NUM_PHASE_CLASSES..(i + 1) * NUM_PHASE_CLASSES];
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exp_sum: f64 = row.iter().map(|&v| (v - max_v).exp()).sum();
            let manual_p0 = (row[0] - max_v).exp() / exp_sum;
            assert!((db_derived[i] - manual_p0).abs() < 1e-12);
            assert!((db_derived[i] - sm[i * NUM_PHASE_CLASSES]).abs() < 1e-12);
        }
        // Calibrated non-default bias/temp derives from log(p0 / (1 - p0)).
        let (db_cal, len_c) = resolve_downbeat_probs_calibrated(&preds, 0.35, 1.4).unwrap();
        assert_eq!(len_c, n_b);
        for i in 0..n_b {
            let pc = db_derived[i].clamp(1e-5, 1.0 - 1e-5);
            let lg = (pc / (1.0 - pc)).ln();
            let c = ((lg / 1.4) + 0.35).clamp(-30.0, 30.0);
            let exp_cal = 1.0 / (1.0 + (-c).exp());
            assert!((db_cal[i] - exp_cal).abs() < 1e-12);
        }

        // 2. Direct parity across constant-metre, incoming grid (with pickup db0=2),
        //    Viterbi DP, and score_gp_sequence.
        let cfg = BeatMetreRefinerConfig {
            min_dwell_bars: 2,
            bar_phase_resync_min_dwell_bars: 2,
            ..BeatMetreRefinerConfig::default()
        };
        let grp_lp = log_softmax_rows_f64(&grp_logits, n_b, n_gc);
        let grp_p: Vec<f64> = grp_lp.iter().map(|&v| v.exp()).collect();
        let phase_lp = log_softmax_rows_f64(&phase_logits, n_b, NUM_PHASE_CLASSES);
        let phase_tbl = PhaseEmissionTable::from_phase_8(phase_lp, 0.0, None);
        let parsed = parse_and_validate_refiner_locks(&beats_sec, &[], &[], n_gc).unwrap();
        let tbl = build_beat_constraint_table(&beats_sec, &parsed, n_gc).unwrap();
        let eff_sw = vec![cfg.metre_change_cost; n_b];
        let strong = vec![false; n_b];

        let (const_sc, const_hyps) = enumerate_constant_metre_hypotheses(
            n_b,
            &grp_lp,
            n_gc,
            &phase_tbl,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            &parsed,
            &tbl,
        );
        assert!(!const_hyps.is_empty());
        let mut best_const_rescore = -1e18_f64;
        for (c_dbs, c_grps) in &const_hyps {
            let sc = score_gp_sequence(
                c_dbs,
                c_grps,
                n_b,
                &grp_lp,
                n_gc,
                &phase_tbl,
                &eff_sw,
                cfg.grouping_weight,
                cfg.downbeat_weight,
                cfg.incomplete_bar_switch_cost,
                cfg.bar_phase_resync_cost,
                &parsed,
                &tbl,
            );
            best_const_rescore = best_const_rescore.max(sc);
        }
        assert!((const_sc - best_const_rescore).abs() < 1e-9);

        let pickup_dbs: Vec<usize> = (2..n_b).step_by(4).collect();
        let pickup_grid = BeatGridV2::new(
            beats_sec.clone(),
            pickup_dbs.clone(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: pickup_dbs.len() as i32,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            2,
            120.0,
            vec![1.0; n_b],
            vec![],
            Default::default(),
        );
        let (inc_ok, inc_sc, inc_dbs, inc_grps) = evaluate_incoming_grid_hypothesis(
            &pickup_grid,
            n_b,
            &grp_lp,
            n_gc,
            &phase_tbl,
            &eff_sw,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            cfg.incomplete_bar_switch_cost,
            cfg.bar_phase_resync_cost,
            &parsed,
            &tbl,
        );
        assert!(inc_ok);
        let inc_rescore = score_gp_sequence(
            &inc_dbs,
            &inc_grps,
            n_b,
            &grp_lp,
            n_gc,
            &phase_tbl,
            &eff_sw,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            cfg.incomplete_bar_switch_cost,
            cfg.bar_phase_resync_cost,
            &parsed,
            &tbl,
        );
        assert!((inc_sc - inc_rescore).abs() < 1e-9);

        let (dp_sc, dp_ok, dp_dbs, dp_grps) = run_dp_with_pickup_guard(
            n_b,
            &db_derived,
            &grp_lp,
            &grp_p,
            n_gc,
            &phase_tbl,
            &eff_sw,
            &strong,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            cfg.min_dwell_bars,
            cfg.incomplete_bar_switch_cost,
            cfg.bar_phase_resync_cost,
            cfg.bar_phase_resync_min_dwell_bars,
            &parsed,
            &tbl,
        );
        assert!(dp_ok);
        let dp_rescore = score_gp_sequence(
            &dp_dbs,
            &dp_grps,
            n_b,
            &grp_lp,
            n_gc,
            &phase_tbl,
            &eff_sw,
            cfg.grouping_weight,
            cfg.downbeat_weight,
            cfg.incomplete_bar_switch_cost,
            cfg.bar_phase_resync_cost,
            &parsed,
            &tbl,
        );
        assert!((dp_sc - dp_rescore).abs() < 1e-9);

        // 3. Full refine_grid_with_beat_metre parity with downbeat_logits=None + boundary refiner active.
        let mut onset_stats = LocalBeatOnsetStats {
            subdiv: vec![-0.8; n_b],
            log_ibi: vec![0.5_f64.ln(); n_b],
            atk_cnt: vec![2.0; n_b],
            bass_cnt: vec![1.0; n_b],
        };
        for s in &mut onset_stats.subdiv[12..] {
            *s = 0.8;
        }
        let out_grid = refine_grid_with_beat_metre(
            &pickup_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &cfg,
            None,
            Some(&onset_stats),
        )
        .unwrap();
        assert_eq!(out_grid.debug.get("beat_metre_refined"), Some(&1.0));
        assert!((out_grid.debug["bm_const_score"] - const_sc).abs() < 1e-9);
        assert!((out_grid.debug["bm_incoming_score"] - inc_sc).abs() < 1e-9);
        assert!((out_grid.debug["bm_dp_score"] - dp_rescore).abs() < 1e-9);

        // 3b. Site 5 (boundary refiner) directly exercises 8-way phase emissions across a
        //     4/4 -> 3/4 (simple -> compound) transition so shifting the cut beat is verified.
        let mut bnd_phase_logits = vec![-4.0_f64; n_b * NUM_PHASE_CLASSES];
        // Beats 0..12 in 4/4 (phase 0 at 0, 4, 8), beats 12..24 in 3/4 (phase 0 at 12, 15, 18, 21).
        for i in 0..12 {
            bnd_phase_logits[i * NUM_PHASE_CLASSES + (i % 4)] = 4.0;
        }
        for i in 12..n_b {
            bnd_phase_logits[i * NUM_PHASE_CLASSES + ((i - 12) % 3)] = 4.0;
        }
        let bnd_phase_tbl = PhaseEmissionTable::from_phase_8(
            log_softmax_rows_f64(&bnd_phase_logits, n_b, NUM_PHASE_CLASSES),
            0.0,
            None,
        );
        // Start with misplaced boundary at beat 15 (bars [0,4,8,12] in 4/4, [15,18,21] in 3/4).
        let init_bnd_dbs = vec![0, 4, 8, 12, 15, 18, 21];
        let init_bnd_grps = vec![2, 2, 2, 2, 4, 4, 4]; // 2=simple 4-beat, 4=compound 3-beat
        let bnd_grp_lp = vec![0.0_f64; n_b * n_gc];
        let bnd_stats = LocalBeatOnsetStats {
            subdiv: (0..n_b).map(|i| if i < 12 { -0.6 } else { 0.6 }).collect(),
            log_ibi: vec![0.5_f64.ln(); n_b],
            atk_cnt: vec![2.0; n_b],
            bass_cnt: vec![1.0; n_b],
        };
        let (ref_dbs, ref_grps) = refine_metre_boundaries_locally_with_relax(
            &init_bnd_dbs,
            &init_bnd_grps,
            &beats_sec,
            &bnd_grp_lp,
            n_gc,
            &bnd_phase_tbl,
            None,
            Some(&bnd_stats),
            Some(&eff_sw),
            0.0,
            1.2,
            9.0,
            28.0,
            2,
            1.0,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(ref_dbs, vec![0, 4, 8, 12, 15, 18, 21]);
        assert_eq!(ref_grps, vec![2, 2, 2, 4, 4, 4, 4]);

        // 4. Site 6 (candidate_score): phase_logits matches equivalent phase_probs and manual pickup formula.
        let preds_probs = BeatMetrePredsView {
            n_beats: n_b,
            phase_probs: Some((&sm, NUM_PHASE_CLASSES)),
            grouping_logits: Some((&grp_logits, n_gc)),
            written_ts_logits: Some((&wts_logits, n_wc)),
            octave_logits: Some((&oct_logits, 3)),
            ..BeatMetrePredsView::default()
        };
        let sc_lg = score_candidate_grid_with_beat_metre(&pickup_grid, &preds, 0.0, 1.0, 0.0, 0.0);
        let sc_pr =
            score_candidate_grid_with_beat_metre(&pickup_grid, &preds_probs, 0.0, 1.0, 0.0, 0.0);
        assert!((sc_lg - sc_pr).abs() < 1e-12);
        let manual_mean_ll: f64 = (0..n_b)
            .map(|i| {
                let ph = (i + 2) % 4; // db0=2, bpb=4 => i=0:2, i=1:3, i=2:0, ...
                sm[i * NUM_PHASE_CLASSES + ph].clamp(1e-4, 1.0).ln()
            })
            .sum::<f64>()
            / (n_b as f64);
        assert!((sc_lg - manual_mean_ll).abs() < 1e-12);

        // Ensure all BM_DP_GROUPINGS are in range and have bpb <= NUM_PHASE_CLASSES.
        assert!(BM_DP_GROUPINGS.iter().all(|&g| {
            g < n_gc
                && (score_domain::vocabulary::PULSE_GROUPING_BEATS_PER_BAR[g] as usize)
                    <= NUM_PHASE_CLASSES
        }));
    }

    #[test]
    fn phase_8_prior_correction_and_active_grp_renorm() {
        let n_b = 16usize;
        let n_gc = NUM_PULSE_GROUPINGS;
        let n_wc = NUM_WRITTEN_TS;
        let beats_sec: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();

        // Non-uniform 8-way logits favoring grouping 2 (4/4), phase 0 at multiples of 4.
        let mut phase_logits = vec![-2.0_f64; n_b * NUM_PHASE_CLASSES];
        for i in 0..n_b {
            phase_logits[i * NUM_PHASE_CLASSES + (i % 4)] = 3.0;
        }
        let log_pi = [-1.4_f64, -1.6, -1.8, -2.0, -2.5, -3.0, -3.5, -4.0];
        let phase_lp = log_softmax_rows_f64(&phase_logits, n_b, NUM_PHASE_CLASSES);

        let tbl_raw = PhaseEmissionTable::from_phase_8(phase_lp.clone(), 0.0, None);
        let alpha = 0.75_f64;
        let tbl_adj = PhaseEmissionTable::from_phase_8(phase_lp.clone(), alpha, Some(&log_pi));
        for i in 0..n_b {
            for ph in 0..NUM_PHASE_CLASSES {
                let e3 = tbl_adj.emission(i, ph, 3);
                let e4 = tbl_adj.emission(i, ph, 4);
                let e5 = tbl_adj.emission(i, ph, 5);
                // No per-bpb renormalization.
                assert!((e3 - e4).abs() < 1e-15);
                assert!((e4 - e5).abs() < 1e-15);
                let expected = tbl_raw.emission(i, ph, 4) - alpha * log_pi[ph];
                assert!((e4 - expected).abs() < 1e-12);
            }
        }

        // Active-grouping renormalization excludes inactive classes [6, 8, 9] which carry large logits.
        let mut grp_logits = vec![-1.0_f64; n_b * n_gc];
        for i in 0..n_b {
            grp_logits[i * n_gc + 2] = 2.0; // active 4/4
            grp_logits[i * n_gc + 6] = 5.0; // inactive 1/4
            grp_logits[i * n_gc + 8] = 4.0; // inactive 8-beat
            grp_logits[i * n_gc + 9] = 3.0; // inactive other
        }
        let parsed = parse_and_validate_refiner_locks(&beats_sec, &[], &[], n_gc).unwrap();
        let ctbl = build_beat_constraint_table(&beats_sec, &parsed, n_gc).unwrap();
        let mut grp_lp = log_softmax_rows_f64(&grp_logits, n_b, n_gc);
        renorm_log_probs_active(&mut grp_lp, n_b, n_gc, &ctbl.active_groupings);
        for i in 0..n_b {
            let row_sum: f64 = ctbl
                .active_groupings
                .iter()
                .map(|&g| grp_lp[i * n_gc + g].exp())
                .sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-12,
                "row {i} active sum = {row_sum}"
            );
            for c in 0..n_gc {
                if !ctbl.active_groupings.contains(&c) {
                    assert!(grp_lp[i * n_gc + c] == f64::NEG_INFINITY);
                }
            }
        }

        // End-to-end check inside refine_grid_with_beat_metre.
        let wts_logits = vec![0.0_f64; n_b * n_wc];
        let oct_logits: Vec<f64> = (0..n_b).flat_map(|_| [-4.0, 4.0, -4.0]).collect();
        let preds = BeatMetrePredsView {
            n_beats: n_b,
            phase_logits: Some((&phase_logits, NUM_PHASE_CLASSES)),
            grouping_logits: Some((&grp_logits, n_gc)),
            written_ts_logits: Some((&wts_logits, n_wc)),
            octave_logits: Some((&oct_logits, 3)),
            ..BeatMetrePredsView::default()
        };
        let init_grid = BeatGridV2::new(
            beats_sec,
            (0..n_b).step_by(4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 4,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![1.0; n_b],
            vec![],
            Default::default(),
        );
        let cfg_raw = BeatMetreRefinerConfig::default();
        let cfg_adj = BeatMetreRefinerConfig {
            phase_prior_alpha: alpha,
            phase_log_prior: Some(log_pi),
            renorm_active_groupings: true,
            ..BeatMetreRefinerConfig::default()
        };
        let out_raw = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &cfg_raw,
            None,
            None,
        )
        .unwrap();
        let out_adj = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &cfg_adj,
            None,
            None,
        )
        .unwrap();
        let expected_prior_shift: f64 = (0..n_b)
            .map(|i| -cfg_adj.downbeat_weight * alpha * log_pi[i % 4])
            .sum();
        let raw_grp_lp = log_softmax_rows_f64(&grp_logits, n_b, n_gc);
        let expected_grp_shift: f64 = (0..n_b)
            .map(|i| cfg_adj.grouping_weight * (grp_lp[i * n_gc + 2] - raw_grp_lp[i * n_gc + 2]))
            .sum();
        assert!(expected_grp_shift > 10.0);
        let actual_shift = out_adj.debug["bm_const_score"] - out_raw.debug["bm_const_score"];
        assert!(
            (actual_shift - (expected_prior_shift + expected_grp_shift)).abs() < 1e-9,
            "actual_shift={actual_shift}, expected={}",
            expected_prior_shift + expected_grp_shift
        );
    }
}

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
    resolve_probs_2d, BeatMetrePredsView, M1RefinerInputs, OCTAVE_DOUBLE, OCTAVE_HALF, OCTAVE_ONE,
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

    if n_b < 2 || bm_preds.downbeat_logits.is_none_or(|d| d.len() != n_b) {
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

    let (grp_lg_slice, n_gc) = bm_preds.grouping_logits.ok_or_else(|| {
        ReconcilerError::InvalidShape("Missing BeatMetre grouping_logits".to_string())
    })?;
    if grp_lg_slice.len() != n_b * n_gc || n_gc == 0 {
        return Err(ReconcilerError::InvalidShape(format!(
            "grouping_logits shape mismatch for n_beats={n_b}, n_gc={n_gc}"
        )));
    }
    let grp_lp = log_softmax_rows_f64(grp_lg_slice, n_b, n_gc);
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

    let tbl = build_beat_constraint_table(&beats_sec, &parsed, n_gc)?;

    // 1. Best lock-feasible global constant-metre candidate per grouping
    let (const_sc, const_hyps) = enumerate_constant_metre_hypotheses(
        n_b,
        &grp_lp,
        n_gc,
        &log_db,
        &log_not_db,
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
        &log_db,
        &log_not_db,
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
        &log_db,
        &log_not_db,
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
                    &log_db,
                    &log_not_db,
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
                &log_db,
                &log_not_db,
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
            &log_db,
            &log_not_db,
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

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{cmp_f64_numpy, median_f64};
use score_domain::vocabulary::{
    compatible_written_ts_ids, ibi_sec_to_bin, FRAME_HOP_SEC, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS, PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};

use crate::opening::{
    accepts_opening_phase_half_shift, analyze_opening_phase_context,
    generate_opening_phase_anchor_sequences,
};

use super::config::{
    grouping_siblings, log_softmax_rows, EmissionsView, FloatElem, ReconcilerConfig,
    ReconcilerError, DP_GROUPINGS, WRITTEN_TS_DEFAULT_GROUPING_ID,
};
use super::dp::reconcile_dp_core;
use super::locks::{lock_value_as_int, parse_user_locks, respects_user_locks};
use super::rescore::{dominant_segment, is_distinct_grid, score_beatgrid_under_emissions};
use super::written_ts::build_beat_grid_v2;

/// A candidate `BeatGridV2` paired with its generation family label (`hypothesis_kind`).
#[derive(Clone, Debug)]
pub struct BeatGridHypothesis {
    pub grid: BeatGridV2,
    pub kind: String,
}

/// Diagnostic counter tracking native DP executions performed by lazy Top-K search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpInvocationStats {
    pub primary_dp_calls: usize,
    pub tempo_ref_dp_calls: usize,
    pub candidate_dp_calls: usize,
    pub total_dp_calls: usize,
}

fn round4(v: f64) -> i64 {
    score_domain::numeric::round_ties_even(v * 1e4) as i64
}

fn empty_grid(locks: &[UserOverrideLock]) -> BeatGridV2 {
    BeatGridV2::new(
        Vec::new(),
        Vec::new(),
        vec![MetreSegment {
            start_bar: 0,
            end_bar: 1,
            pulse_grouping_id: 2,
            written_ts_id: 0,
            quarters_per_beat: 1.0,
            runner_up_ts_id: None,
            ts_margin: 0.0,
        }],
        0,
        120.0,
        Vec::new(),
        locks.to_vec(),
        BTreeMap::new(),
    )
}

fn reconcile_beats_semi_markov_core<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    dp_counter: &mut usize,
) -> Result<BeatGridV2, ReconcilerError> {
    if emissions.n_frames < 20 || emissions.n_tok == 0 {
        return Ok(empty_grid(&[]));
    }
    emissions.validate()?;
    if let Some(pr) = ibi_prior {
        if pr.len() != NUM_IBI_BINS {
            return Err(ReconcilerError::InvalidShape(
                "ibi_prior length mismatch".into(),
            ));
        }
    }

    let tb_min = config.tempo_band_min_bin.min(NUM_IBI_BINS - 1);
    let tb_max = config.tempo_band_max_bin.min(NUM_IBI_BINS - 1);
    if tb_min > tb_max {
        return Err(ReconcilerError::InvalidArgument(
            "tempo_band_min_bin must be <= tempo_band_max_bin".into(),
        ));
    }

    let n_wts_opt = if emissions.n_wts_classes > 0 {
        Some(emissions.n_wts_classes)
    } else {
        None
    };
    let parsed = parse_user_locks(locks, emissions.n_frames, n_wts_opt)?;

    let mut cfg_dp = *config;
    cfg_dp.tempo_band_min_bin = tb_min;
    cfg_dp.tempo_band_max_bin = tb_max;
    cfg_dp.max_ibi_delta_bins = config.max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1);

    *dp_counter += 1;
    let out = reconcile_dp_core(
        emissions.event_probs,
        emissions.ibi_probs,
        emissions.subframe,
        emissions.grouping_logits,
        emissions.ts_change_probs,
        emissions.phase_sc,
        emissions.subbeat_probs,
        emissions.n_frames,
        emissions.n_tok,
        &parsed.locked_db_frames,
        &parsed.locked_db_times,
        &parsed.locked_beat_frames,
        &parsed.locked_beat_times,
        &parsed.grouping_locks,
        &parsed.tempo_scale_locks,
        ibi_prior,
        &cfg_dp,
    )?;

    if out.num_candidates < 2 {
        return Ok(empty_grid(&[]));
    }

    build_beat_grid_v2(
        out.beats_sec,
        out.downbeat_indices,
        &out.bar_groupings,
        out.beat_confs,
        emissions.written_ts_logits,
        emissions.n_wts_tok,
        emissions.n_wts_classes,
        locks,
        &cfg_dp,
        out.dp_score,
        out.num_candidates,
        Some(emissions.n_frames),
    )
}

fn reconcile_beats_semi_markov_with_calls<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    dp_calls: &mut usize,
) -> Result<BeatGridV2, ReconcilerError> {
    let grid = reconcile_beats_semi_markov_core(emissions, locks, config, ibi_prior, dp_calls)?;
    if locks.is_empty() || grid.beats_sec.len() < 2 || grid.downbeat_indices.is_empty() {
        return Ok(grid);
    }

    let n_wts_classes = if emissions.n_wts_classes > 0 {
        emissions.n_wts_classes
    } else {
        NUM_WRITTEN_TS
    };
    let wts_vocab_limit = NUM_WRITTEN_TS.min(n_wts_classes);
    let wts_locks: Vec<&UserOverrideLock> = locks
        .iter()
        .filter(|lk| {
            lk.kind == LockKind::WrittenTs
                && lock_value_as_int(lk.value)
                    .is_some_and(|v| v >= 0 && (v as usize) < wts_vocab_limit)
        })
        .collect();
    if wts_locks.is_empty() {
        return Ok(grid);
    }

    let explicit_grp_ranges: Vec<(f64, f64)> = locks
        .iter()
        .filter(|lk| lk.kind == LockKind::Grouping && !matches!(lk.value, LockValue::None))
        .map(|lk| (lk.time_sec, lk.end_time_sec.unwrap_or(1e9)))
        .collect();

    let mut offending_runs: Vec<(usize, f64, f64)> = Vec::new();
    let num_bars = grid.downbeat_indices.len();
    let beats = &grid.beats_sec;
    for b_idx in 0..num_bars {
        let tb_s = if b_idx == 0 {
            beats[0]
        } else {
            beats[grid.downbeat_indices[b_idx]]
        };
        let tb_e = if b_idx + 1 < num_bars {
            beats[grid.downbeat_indices[b_idx + 1]]
        } else {
            beats[beats.len() - 1] + 0.5
        };
        let mut matched_g: Option<usize> = None;
        for lk in &wts_locks {
            let t_s = lk.time_sec;
            let t_e = lk.end_time_sec.unwrap_or(1e9);
            if !(tb_e > t_s + 1e-6 && tb_s < t_e - 1e-6) {
                continue;
            }
            let w_id = lock_value_as_int(lk.value).unwrap_or(-1) as usize;
            if grid
                .segment_at_beat(grid.downbeat_indices[b_idx] as isize)
                .written_ts_id
                == w_id
            {
                continue;
            }
            if explicit_grp_ranges
                .iter()
                .any(|&(lo, hi)| tb_e > lo + 1e-6 && tb_s < hi - 1e-6)
            {
                continue;
            }
            if w_id >= WRITTEN_TS_NAMES.len() {
                continue;
            }
            let target_g = WRITTEN_TS_DEFAULT_GROUPING_ID[w_id];
            if target_g >= NUM_PULSE_GROUPINGS {
                continue;
            }
            matched_g = Some(target_g);
            break;
        }
        if let Some(mg) = matched_g {
            if let Some(last) = offending_runs.last_mut() {
                if last.0 == mg && (last.2 - tb_s).abs() <= 0.05 {
                    last.2 = tb_e;
                    continue;
                }
            }
            offending_runs.push((mg, tb_s, tb_e));
        }
    }

    let existing_db_times: Vec<f64> = locks
        .iter()
        .filter(|lk| lk.kind == LockKind::Downbeat)
        .map(|lk| lk.time_sec)
        .collect();
    let mut seen_ranges: BTreeSet<(i64, i64, usize)> = BTreeSet::new();
    let mut extra_bar_locks = Vec::new();
    for (g_id, run_tb_s, run_tb_e) in offending_runs {
        let lo_b = (run_tb_s - 0.03).max(0.0);
        let hi_b = (run_tb_e - 0.03).max(lo_b + 0.05);
        let key = (round4(lo_b), round4(hi_b), g_id);
        if seen_ranges.insert(key) {
            if !existing_db_times
                .iter()
                .any(|&t_db| (t_db - run_tb_s).abs() <= 0.04)
            {
                extra_bar_locks.push(UserOverrideLock {
                    kind: LockKind::Downbeat,
                    time_sec: run_tb_s,
                    end_time_sec: None,
                    value: LockValue::None,
                });
            }
            extra_bar_locks.push(UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: lo_b,
                end_time_sec: Some(hi_b),
                value: LockValue::Int(g_id as i32),
            });
        }
    }

    if extra_bar_locks.is_empty() {
        return Ok(grid);
    }

    let mut retry_locks: Vec<UserOverrideLock> = locks
        .iter()
        .filter(|lk| lk.kind == LockKind::Grouping)
        .cloned()
        .collect();
    retry_locks.extend(extra_bar_locks);
    retry_locks.extend(locks.iter().filter(|lk| lk.kind != LockKind::Grouping).cloned());

    let mut retried =
        reconcile_beats_semi_markov_core(emissions, &retry_locks, config, ibi_prior, dp_calls)?;
    retried.locks = locks.to_vec();
    Ok(retried)
}

/// Decode globally consistent beats, downbeats, and multi-metre segments from Model 1 emissions.
pub fn reconcile_beats_semi_markov<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<BeatGridV2, ReconcilerError> {
    let mut dp_calls = 0usize;
    reconcile_beats_semi_markov_with_calls(emissions, locks, config, ibi_prior, &mut dp_calls)
}

fn attach_comparable_dp_score<T: FloatElem>(
    grid: &mut BeatGridV2,
    emissions: &EmissionsView<'_, T>,
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<(), ReconcilerError> {
    let (comp_tot, comp_pb) = score_beatgrid_under_emissions(grid, emissions, config, ibi_prior)?;
    grid.debug.insert("comparable_dp_score".to_string(), comp_tot);
    grid.debug
        .insert("comparable_dp_score_per_beat".to_string(), comp_pb);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_reconcile_candidate<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    cand_locks: &[UserOverrideLock],
    cand_cfg: &ReconcilerConfig,
    kind: &str,
    ibi_prior: Option<&[T]>,
    score_config: &ReconcilerConfig,
    reference_grid: Option<&BeatGridV2>,
    require_tempo_evidence: bool,
    dp_counter: &mut usize,
) -> Option<BeatGridHypothesis> {
    let mut g = match reconcile_beats_semi_markov_with_calls(
        emissions,
        cand_locks,
        cand_cfg,
        ibi_prior,
        dp_counter,
    ) {
        Ok(g) => g,
        Err(_) => return None,
    };
    if g.beats_sec.len() < 2 {
        return None;
    }
    g.locks = locks.to_vec();

    let ibi_f64: Option<Vec<f64>> = if !locks.is_empty() && !emissions.ibi_probs.is_empty() {
        Some(emissions.ibi_probs.iter().map(|x| x.to_f64()).collect())
    } else {
        None
    };

    if !locks.is_empty()
        && !respects_user_locks(
            &g,
            locks,
            ibi_f64.as_deref(),
            emissions.n_frames,
            reference_grid,
            require_tempo_evidence,
        )
    {
        return None;
    }
    if attach_comparable_dp_score(&mut g, emissions, score_config, ibi_prior).is_err() {
        return None;
    }
    Some(BeatGridHypothesis {
        grid: g,
        kind: kind.to_string(),
    })
}

/// Run primary DP and conditionally add only the opening-phase opposite-parity candidate.
pub fn reconcile_beats_with_opening_parity<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    notes: Option<&[NoteEvent]>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<Vec<BeatGridHypothesis>, ReconcilerError> {
    let mut dp_calls = 0usize;
    let mut primary = reconcile_beats_semi_markov_with_calls(
        emissions,
        locks,
        config,
        ibi_prior,
        &mut dp_calls,
    )?;
    attach_comparable_dp_score(&mut primary, emissions, config, ibi_prior)?;
    let prim_hyp = BeatGridHypothesis {
        grid: primary.clone(),
        kind: "primary".to_string(),
    };
    if primary.beats_sec.len() < 2 {
        return Ok(vec![prim_hyp]);
    }

    let phase_ctx = match analyze_opening_phase_context(
        &primary,
        emissions.event_probs,
        emissions.phase_sc,
        emissions.n_frames,
        notes,
        locks,
    ) {
        Some(ctx) => ctx,
        None => return Ok(vec![prim_hyp]),
    };

    let anchor_seqs = generate_opening_phase_anchor_sequences(
        &phase_ctx.open_ref,
        phase_ctx.ibi0,
        emissions.event_probs,
        emissions.subframe,
        emissions.phase_sc,
        emissions.n_frames,
        locks,
        config,
    );
    for (count, cand_locks) in anchor_seqs {
        if let Some(hyp) = run_reconcile_candidate(
            emissions,
            locks,
            &cand_locks,
            config,
            "opening_phase_half_shift",
            ibi_prior,
            config,
            None,
            false,
            &mut dp_calls,
        ) {
            if accepts_opening_phase_half_shift(
                &primary,
                &phase_ctx.open_ref,
                phase_ctx.ibi0,
                &hyp.grid,
                locks,
                count,
            ) {
                return Ok(vec![prim_hyp, hyp]);
            }
        }
    }

    Ok(vec![prim_hyp])
}

/// Generate up to `k` genuinely distinct `BeatGridHypothesis` variants lazily while returning DP invocation counts.
pub fn reconcile_beats_topk_with_stats<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    notes: Option<&[NoteEvent]>,
    k: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    gate_by_ambiguity: bool,
) -> Result<(Vec<BeatGridHypothesis>, DpInvocationStats), ReconcilerError> {
    let mut stats = DpInvocationStats::default();

    let mut primary = reconcile_beats_semi_markov_with_calls(
        emissions,
        locks,
        config,
        ibi_prior,
        &mut stats.primary_dp_calls,
    )?;
    attach_comparable_dp_score(&mut primary, emissions, config, ibi_prior)?;
    let prim_hyp = BeatGridHypothesis {
        grid: primary.clone(),
        kind: "primary".to_string(),
    };

    if k <= 1 || primary.beats_sec.len() < 2 {
        stats.total_dp_calls =
            stats.primary_dp_calls + stats.tempo_ref_dp_calls + stats.candidate_dp_calls;
        return Ok((vec![prim_hyp], stats));
    }

    let has_tempo_lock = locks
        .iter()
        .any(|lk| lk.kind == LockKind::TempoScale && !matches!(lk.value, LockValue::None));
    let has_grouping_lock = locks.iter().any(|lk| lk.kind == LockKind::Grouping);
    let has_written_ts_lock = locks.iter().any(|lk| lk.kind == LockKind::WrittenTs);

    let tempo_ref_grid = if has_tempo_lock && emissions.n_frames >= 20 {
        Some(reconcile_beats_semi_markov_with_calls(
            emissions,
            &[],
            config,
            ibi_prior,
            &mut stats.tempo_ref_dp_calls,
        )?)
    } else {
        None
    };
    let req_tempo_ev = has_tempo_lock && tempo_ref_grid.is_some();

    let dom_seg = dominant_segment(&primary);
    let primary_grp = dom_seg.pulse_grouping_id;
    let primary_wts = dom_seg.written_ts_id;
    let primary_ibi = 60.0 / primary.tempo_bpm_median.max(1e-3);
    let primary_bin = ibi_sec_to_bin(primary_ibi);

    // 1. Zero-DP same-beat written-scale sibling FIRST
    let mut written_cands: Vec<BeatGridHypothesis> = Vec::new();
    if !has_written_ts_lock
        && !emissions.written_ts_logits.is_empty()
        && emissions.n_wts_tok > 0
        && emissions.n_wts_classes > 0
    {
        let (wts_lp, _) = log_softmax_rows(
            emissions.written_ts_logits,
            emissions.n_wts_tok,
            emissions.n_wts_classes,
        );
        let mut mean_wts_p = vec![0.0_f64; emissions.n_wts_classes];
        for tok in 0..emissions.n_wts_tok {
            let base = tok * emissions.n_wts_classes;
            for c in 0..emissions.n_wts_classes {
                mean_wts_p[c] += wts_lp[base + c].exp();
            }
        }
        let inv = 1.0 / (emissions.n_wts_tok as f64);
        for v in &mut mean_wts_p {
            *v *= inv;
        }

        let compat: Vec<usize> = compatible_written_ts_ids(primary_grp)
            .iter()
            .copied()
            .filter(|&w| w < emissions.n_wts_classes)
            .collect();
        let mut alt_wts: Vec<usize> = compat
            .iter()
            .copied()
            .filter(|&w| w != primary_wts)
            .collect();
        if !alt_wts.is_empty() {
            let compat_mass: f64 = compat.iter().map(|&w| mean_wts_p[w]).sum();
            alt_wts.sort_by(|&a, &b| cmp_f64_numpy(mean_wts_p[b], mean_wts_p[a]));
            let best_alt_w = alt_wts[0];
            let rel_mass = mean_wts_p[best_alt_w] / compat_mass.max(1e-9);
            if rel_mass >= 0.05 || (dom_seg.runner_up_ts_id == Some(best_alt_w) && dom_seg.ts_margin < 3.0) {
                let mut sib_grid = primary.clone();
                for seg in &primary.metre_segments {
                    if seg.pulse_grouping_id == primary_grp && seg.written_ts_id != best_alt_w {
                        sib_grid =
                            sib_grid.rescale_segment_denominator(seg.start_bar, seg.end_bar, best_alt_w);
                    }
                }
                sib_grid.locks = locks.to_vec();
                if is_distinct_grid(&sib_grid, std::slice::from_ref(&primary)) {
                    written_cands.push(BeatGridHypothesis {
                        grid: sib_grid,
                        kind: format!("written_ts_{}", WRITTEN_TS_NAMES[best_alt_w]),
                    });
                }
            }
        }
    }

    // 2. Sparse/ambiguous opening opposite half-beat phase parity candidate
    let mut selected: Vec<BeatGridHypothesis> = vec![prim_hyp];
    let selected_grids = |sel: &[BeatGridHypothesis]| -> Vec<BeatGridV2> {
        sel.iter().map(|h| h.grid.clone()).collect()
    };

    if let Some(phase_ctx) = analyze_opening_phase_context(
        &primary,
        emissions.event_probs,
        emissions.phase_sc,
        emissions.n_frames,
        notes,
        locks,
    ) {
        let anchor_seqs = generate_opening_phase_anchor_sequences(
            &phase_ctx.open_ref,
            phase_ctx.ibi0,
            emissions.event_probs,
            emissions.subframe,
            emissions.phase_sc,
            emissions.n_frames,
            locks,
            config,
        );
        for (count, cand_locks) in anchor_seqs {
            if let Some(hyp) = run_reconcile_candidate(
                emissions,
                locks,
                &cand_locks,
                config,
                "opening_phase_half_shift",
                ibi_prior,
                config,
                tempo_ref_grid.as_ref(),
                req_tempo_ev,
                &mut stats.candidate_dp_calls,
            ) {
                if accepts_opening_phase_half_shift(
                    &primary,
                    &phase_ctx.open_ref,
                    phase_ctx.ibi0,
                    &hyp.grid,
                    locks,
                    count,
                ) && is_distinct_grid(&hyp.grid, &selected_grids(&selected))
                {
                    selected.push(hyp);
                    if selected.len() >= k {
                        stats.total_dp_calls = stats.primary_dp_calls
                            + stats.tempo_ref_dp_calls
                            + stats.candidate_dp_calls;
                        return Ok((selected.into_iter().take(k).collect(), stats));
                    }
                    break;
                }
            }
        }
    }

    // 3. Ambiguity-gated lazy queues for tempo-octave & bar-grouping DPs (0 DPs run yet)
    let mut mean_ibi = [0.0_f64; NUM_IBI_BINS];
    for f in 0..emissions.n_frames {
        let base = f * NUM_IBI_BINS;
        for b in 0..NUM_IBI_BINS {
            mean_ibi[b] += emissions.ibi_probs[base + b].to_f64().clamp(1e-6, 1.0);
        }
    }
    let inv_f = 1.0 / (emissions.n_frames as f64);
    for v in &mut mean_ibi {
        *v *= inv_f;
    }
    let lo_p = primary_bin.saturating_sub(2);
    let hi_p = NUM_IBI_BINS.min(primary_bin + 3);
    let primary_ibi_mass: f64 = mean_ibi[lo_p..hi_p].iter().sum();

    let mut octave_specs: Vec<(f64, &'static str, f64, usize, usize)> = Vec::new();
    if !has_tempo_lock {
        let mut median_ioi: Option<f64> = None;
        if let Some(ns) = notes {
            if ns.len() >= 8 {
                let mut onsets: Vec<f64> = ns.iter().map(|n| n.onset_sec).collect();
                onsets.sort_by(|&a, &b| cmp_f64_numpy(a, b));
                let diffs: Vec<f64> = onsets
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .filter(|&d| d > 0.03)
                    .collect();
                if !diffs.is_empty() {
                    median_ioi = median_f64(&diffs).ok();
                }
            }
        }

        if primary_ibi * 2.0 <= 2.35 && primary_bin + 6 <= NUM_IBI_BINS - 1 {
            let slow_center = (NUM_IBI_BINS - 1).min(primary_bin + 12);
            let s_lo = slow_center.saturating_sub(2);
            let s_hi = NUM_IBI_BINS.min(slow_center + 3);
            let slow_mass: f64 = mean_ibi[s_lo..s_hi].iter().sum();
            let slow_ratio = slow_mass / primary_ibi_mass.max(1e-6);
            let ioi_slow = median_ioi.is_some_and(|m| primary_ibi < 0.85 * m);
            if !gate_by_ambiguity || slow_ratio >= 0.025 || slow_mass >= 0.015 || ioi_slow {
                let prio_slow = slow_mass + if ioi_slow { 0.10 } else { 0.0 };
                octave_specs.push((
                    prio_slow,
                    "octave_2x_slower",
                    0.5,
                    (NUM_IBI_BINS - 1).min(primary_bin + 6),
                    NUM_IBI_BINS - 1,
                ));
            }
        }

        if primary_ibi * 0.5 >= 0.16 && primary_bin >= 6 {
            let fast_center = primary_bin.saturating_sub(12);
            let f_lo = fast_center.saturating_sub(2);
            let f_hi = NUM_IBI_BINS.min(fast_center + 3);
            let fast_mass: f64 = mean_ibi[f_lo..f_hi].iter().sum();
            let fast_ratio = fast_mass / primary_ibi_mass.max(1e-6);
            let ioi_fast = median_ioi.is_some_and(|m| primary_ibi > 4.5 * m);
            if !gate_by_ambiguity || fast_ratio >= 0.025 || fast_mass >= 0.015 || ioi_fast {
                let prio_fast = fast_mass + if ioi_fast { 0.10 } else { 0.0 };
                octave_specs.push((
                    prio_fast,
                    "octave_0.5x_faster",
                    2.0,
                    0,
                    primary_bin.saturating_sub(6),
                ));
            }
        }
        octave_specs.sort_by(|a, b| cmp_f64_numpy(b.0, a.0));
    }

    let mut grouping_specs: Vec<usize> = Vec::new();
    if !has_grouping_lock {
        let (_, mean_grp_lp) =
            log_softmax_rows(emissions.grouping_logits, emissions.n_tok, NUM_PULSE_GROUPINGS);
        let prim_grp_lp = mean_grp_lp[primary_grp];

        let mut posterior_ranked: Vec<usize> = DP_GROUPINGS
            .iter()
            .copied()
            .filter(|&g| g != primary_grp)
            .collect();
        posterior_ranked.sort_by(|&a, &b| cmp_f64_numpy(mean_grp_lp[b], mean_grp_lp[a]));

        let mut ordered_alt_grps = Vec::new();
        if !posterior_ranked.is_empty() {
            ordered_alt_grps.push(posterior_ranked[0]);
        }
        for &sib in grouping_siblings(primary_grp) {
            if sib != primary_grp && !ordered_alt_grps.contains(&sib) {
                ordered_alt_grps.push(sib);
            }
        }
        for &g in posterior_ranked.iter().skip(1) {
            if !ordered_alt_grps.contains(&g) {
                ordered_alt_grps.push(g);
            }
        }

        let wts_lock_vals: Vec<usize> = locks
            .iter()
            .filter(|lk| lk.kind == LockKind::WrittenTs)
            .filter_map(|lk| lock_value_as_int(lk.value))
            .filter(|&v| v >= 0)
            .map(|v| v as usize)
            .collect();
        let compatible_alt_grps: Vec<usize> = ordered_alt_grps
            .into_iter()
            .filter(|&alt_g| {
                let compat = compatible_written_ts_ids(alt_g);
                wts_lock_vals.iter().all(|w| compat.contains(w))
            })
            .collect();

        let max_grp_probe = 2usize.max(k.saturating_sub(2));
        for alt_g in compatible_alt_grps.into_iter().take(max_grp_probe) {
            let margin = prim_grp_lp - mean_grp_lp[alt_g];
            if !gate_by_ambiguity || margin <= 3.5 {
                grouping_specs.push(alt_g);
            }
        }
    }

    // 4. Lazy execution
    for mut w_hyp in written_cands {
        if selected.len() >= k {
            break;
        }
        if is_distinct_grid(&w_hyp.grid, &selected_grids(&selected)) {
            attach_comparable_dp_score(&mut w_hyp.grid, emissions, config, ibi_prior)?;
            selected.push(w_hyp);
        }
    }
    if selected.len() >= k {
        stats.total_dp_calls =
            stats.primary_dp_calls + stats.tempo_ref_dp_calls + stats.candidate_dp_calls;
        return Ok((selected.into_iter().take(k).collect(), stats));
    }

    let mut oct_cursor = 0usize;
    let mut grp_cursor = 0usize;
    let mut all_existing = selected_grids(&selected);

    let mut pull_next_octave = |all_ex: &mut Vec<BeatGridV2>, stats: &mut DpInvocationStats| -> Option<BeatGridHypothesis> {
        while oct_cursor < octave_specs.len() {
            let (_prio, kind, t_scale, b_lo, b_hi) = octave_specs[oct_cursor];
            oct_cursor += 1;
            let mut cand_locks = locks.to_vec();
            cand_locks.push(UserOverrideLock {
                kind: LockKind::TempoScale,
                time_sec: 0.0,
                end_time_sec: None,
                value: LockValue::Float(t_scale),
            });
            let cand_cfg = ReconcilerConfig {
                tempo_band_min_bin: b_lo,
                tempo_band_max_bin: b_hi,
                ..*config
            };
            if let Some(hyp) = run_reconcile_candidate(
                emissions,
                locks,
                &cand_locks,
                &cand_cfg,
                kind,
                ibi_prior,
                config,
                tempo_ref_grid.as_ref(),
                req_tempo_ev,
                &mut stats.candidate_dp_calls,
            ) {
                if is_distinct_grid(&hyp.grid, all_ex) {
                    all_ex.push(hyp.grid.clone());
                    return Some(hyp);
                }
            }
        }
        None
    };

    let mut pull_next_grouping = |all_ex: &mut Vec<BeatGridV2>, stats: &mut DpInvocationStats| -> Option<BeatGridHypothesis> {
        while grp_cursor < grouping_specs.len() {
            let alt_g = grouping_specs[grp_cursor];
            grp_cursor += 1;
            let mut cand_locks = locks.to_vec();
            cand_locks.push(UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 0.0,
                end_time_sec: None,
                value: LockValue::Int(alt_g as i32),
            });
            let kind = format!("grouping_{}", PULSE_GROUPING_NAMES[alt_g]);
            if let Some(hyp) = run_reconcile_candidate(
                emissions,
                locks,
                &cand_locks,
                config,
                &kind,
                ibi_prior,
                config,
                tempo_ref_grid.as_ref(),
                req_tempo_ev,
                &mut stats.candidate_dp_calls,
            ) {
                if is_distinct_grid(&hyp.grid, all_ex) {
                    all_ex.push(hyp.grid.clone());
                    return Some(hyp);
                }
            }
        }
        None
    };

    // Round 1: #1 from each family
    if selected.len() < k {
        if let Some(cand) = pull_next_octave(&mut all_existing, &mut stats) {
            selected.push(cand);
        }
    }
    if selected.len() < k {
        if let Some(cand) = pull_next_grouping(&mut all_existing, &mut stats) {
            selected.push(cand);
        }
    }

    // Round 2: remaining slots lazily up to k
    while selected.len() < k {
        if let Some(cand) = pull_next_octave(&mut all_existing, &mut stats) {
            selected.push(cand);
        } else {
            break;
        }
    }
    while selected.len() < k {
        if let Some(cand) = pull_next_grouping(&mut all_existing, &mut stats) {
            selected.push(cand);
        } else {
            break;
        }
    }

    let _ = FRAME_HOP_SEC;
    stats.total_dp_calls =
        stats.primary_dp_calls + stats.tempo_ref_dp_calls + stats.candidate_dp_calls;
    Ok((selected.into_iter().take(k).collect(), stats))
}

/// Generate up to `k` genuinely distinct `BeatGridHypothesis` variants lazily.
pub fn reconcile_beats_topk<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    notes: Option<&[NoteEvent]>,
    k: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    gate_by_ambiguity: bool,
) -> Result<Vec<BeatGridHypothesis>, ReconcilerError> {
    let (hyps, _stats) = reconcile_beats_topk_with_stats(
        emissions,
        notes,
        k,
        locks,
        config,
        ibi_prior,
        gate_by_ambiguity,
    )?;
    Ok(hyps)
}

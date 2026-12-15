use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{cmp_f64_numpy, median_f64};
use score_domain::vocabulary::{
    compatible_written_ts_ids, ibi_bin_centers_f32, ibi_sec_to_bin, FRAME_HOP_SEC, FRAME_RATE_HZ,
    IBI_BASE_SEC, IBI_BINS_PER_OCTAVE, NUM_IBI_BINS, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
    PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};

use crate::opening::{
    accepts_opening_phase_half_shift, analyze_opening_phase_context,
    generate_opening_phase_anchor_sequences,
};

use super::config::{
    grouping_siblings, log_softmax_rows, EmissionsView, FloatElem, ReconcilerConfig,
    ReconcilerError, DP_GROUPINGS, WRITTEN_TS_DEFAULT_GROUPING_ID,
};
use super::dp::reconcile_dp_core_with_ref;
use super::locks::{
    assign_beat_written_ts_locks, lock_value_as_float, lock_value_as_int, parse_user_locks,
    respects_user_locks, subtract_intervals,
};
use super::rescore::{dominant_segment, is_distinct_grid, score_beatgrid_under_emissions};
use super::written_ts::build_beat_grid_v2_provisional;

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

fn has_peaked_non_unit_tempo_span<T: FloatElem>(
    ibi_probs: &[T],
    n_frames: usize,
    tempo_scale_locks: &[(usize, usize, f64)],
) -> bool {
    if n_frames == 0 || ibi_probs.len() != n_frames * NUM_IBI_BINS || tempo_scale_locks.is_empty()
    {
        return false;
    }
    let thresh = 2.5 / (NUM_IBI_BINS as f64);
    for &(lo_f, hi_f, sc) in tempo_scale_locks {
        if (sc - 1.0).abs() <= 1e-6 || !sc.is_finite() || sc <= 0.0 {
            continue;
        }
        let lo = lo_f.min(n_frames);
        let hi = hi_f.min(n_frames);
        if hi <= lo {
            continue;
        }
        let mut peaked_cnt = 0usize;
        for f in lo..hi {
            let base = f * NUM_IBI_BINS;
            let mut row_max = 0.0_f64;
            for b in 0..NUM_IBI_BINS {
                let v = ibi_probs[base + b].to_f64();
                if v > row_max {
                    row_max = v;
                }
            }
            if row_max >= thresh {
                peaked_cnt += 1;
            }
        }
        if (peaked_cnt as f64) / ((hi - lo) as f64) >= 0.10 {
            return true;
        }
    }
    false
}

pub(crate) fn build_ref_ibi_bin_per_frame<T: FloatElem>(
    ibi_probs: &[T],
    n_frames: usize,
    tempo_scale_locks: &[(usize, usize, f64)],
    ref_grid: &BeatGridV2,
) -> Option<(Vec<f32>, usize)> {
    if n_frames == 0
        || ibi_probs.len() != n_frames * NUM_IBI_BINS
        || ref_grid.beats_sec.len() < 2
        || !tempo_scale_locks
            .iter()
            .any(|&(_, _, sc)| (sc - 1.0).abs() > 1e-6 && sc.is_finite() && sc > 0.0)
    {
        return None;
    }
    let mut ref_intervals: Vec<(f64, f64)> = Vec::with_capacity(ref_grid.beats_sec.len() - 1);
    let mut all_dts: Vec<f64> = Vec::with_capacity(ref_grid.beats_sec.len() - 1);
    for w in ref_grid.beats_sec.windows(2) {
        let dt = w[1] - w[0];
        if dt.is_finite() && dt > 1e-4 {
            ref_intervals.push((0.5 * (w[0] + w[1]), dt));
            all_dts.push(dt);
        }
    }
    if all_dts.is_empty() {
        return None;
    }
    let global_ref_ibi = median_f64(&all_dts).unwrap_or(0.5);
    let bin_centers = ibi_bin_centers_f32();
    let min_center_sec = bin_centers[0] as f64;
    let max_center_sec = bin_centers[NUM_IBI_BINS - 1] as f64;
    let thresh = 2.5 / (NUM_IBI_BINS as f64);

    let mut out = vec![f32::NAN; n_frames];
    let mut any_filled = false;
    let mut local_dts: Vec<f64> = Vec::with_capacity(64);
    let mut span_dts: Vec<f64> = Vec::with_capacity(256);

    for &(lo_f, hi_f, sc) in tempo_scale_locks {
        if (sc - 1.0).abs() <= 1e-6 || !sc.is_finite() || sc <= 0.0 {
            continue;
        }
        let lo = lo_f.min(n_frames);
        let hi = hi_f.min(n_frames);
        if hi <= lo {
            continue;
        }
        let mut peaked_cnt = 0usize;
        for f in lo..hi {
            let base = f * NUM_IBI_BINS;
            let mut row_max = 0.0_f64;
            for b in 0..NUM_IBI_BINS {
                let v = ibi_probs[base + b].to_f64();
                if v > row_max {
                    row_max = v;
                }
            }
            if row_max >= thresh {
                peaked_cnt += 1;
            }
        }
        if (peaked_cnt as f64) / ((hi - lo) as f64) < 0.10 {
            continue;
        }

        let t_lo = (lo as f64) * FRAME_HOP_SEC;
        let t_hi = (hi as f64) * FRAME_HOP_SEC;
        let sp_start = ref_intervals.partition_point(|&(mid, _)| mid < t_lo);
        let sp_end = ref_intervals.partition_point(|&(mid, _)| mid < t_hi);
        span_dts.clear();
        for &(_, dt) in &ref_intervals[sp_start..sp_end] {
            span_dts.push(dt);
        }
        let span_ref_ibi = if !span_dts.is_empty() {
            median_f64(&span_dts).unwrap_or(global_ref_ibi)
        } else {
            global_ref_ibi
        };

        let mut chunk_s = lo;
        while chunk_s < hi {
            let chunk_e = (chunk_s + 25).min(hi);
            let t_c = 0.5 * ((chunk_s + chunk_e) as f64) * FRAME_HOP_SEC;
            let w_lo = (t_c - 10.0).max(t_lo);
            let w_hi = (t_c + 10.0).min(t_hi);
            let w_start = ref_intervals.partition_point(|&(mid, _)| mid < w_lo);
            let w_end = ref_intervals.partition_point(|&(mid, _)| mid < w_hi);
            local_dts.clear();
            for &(_, dt) in &ref_intervals[w_start..w_end] {
                local_dts.push(dt);
            }
            let loc_ibi = if local_dts.len() >= 2 {
                median_f64(&local_dts).unwrap_or(span_ref_ibi)
            } else {
                span_ref_ibi
            };
            let tgt_sec = (loc_ibi / sc).clamp(min_center_sec, max_center_sec);
            let k_tgt_f = (24.0 + IBI_BINS_PER_OCTAVE * (tgt_sec / IBI_BASE_SEC).log2())
                .clamp(0.0, (NUM_IBI_BINS - 1) as f64) as f32;
            for slot in &mut out[chunk_s..chunk_e] {
                if slot.is_nan() {
                    *slot = k_tgt_f;
                }
            }
            any_filled = true;
            chunk_s = chunk_e;
        }
    }

    if !any_filled {
        return None;
    }
    let ref_start_frame =
        (score_domain::numeric::round_ties_even(ref_grid.beats_sec[0] * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames - 1) as isize) as usize;
    Some((out, ref_start_frame))
}

fn reconcile_beats_semi_markov_core<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    tempo_ref_grid: Option<&BeatGridV2>,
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

    let ref_info = tempo_ref_grid.and_then(|rg| {
        build_ref_ibi_bin_per_frame(
            emissions.ibi_probs,
            emissions.n_frames,
            &parsed.tempo_scale_locks,
            rg,
        )
    });

    *dp_counter += 1;
    let out = reconcile_dp_core_with_ref(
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
        ref_info.as_ref().map(|(v, _)| v.as_slice()),
        ref_info.as_ref().map(|&(_, rsf)| rsf),
        Some(&parsed.grouping_spans_sec),
    )?;

    if out.num_candidates < 2 {
        return Ok(empty_grid(&[]));
    }

    build_beat_grid_v2_provisional(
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

#[allow(clippy::too_many_arguments)]
fn reconcile_beats_semi_markov_with_calls<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    tempo_ref_grid: Option<&BeatGridV2>,
    auto_tempo_ref: bool,
    dp_calls: &mut usize,
    tempo_ref_dp_calls: Option<&mut usize>,
) -> Result<BeatGridV2, ReconcilerError> {
    let mut owned_ref: Option<BeatGridV2> = None;
    if auto_tempo_ref
        && tempo_ref_grid.is_none()
        && emissions.n_frames >= 20
        && emissions.n_tok > 0
        && locks.iter().any(|lk| {
            lk.kind == LockKind::TempoScale
                && lock_value_as_float(lk.value)
                    .is_some_and(|sc| sc.is_finite() && sc > 0.0 && (sc - 1.0).abs() > 1e-6)
        })
    {
        emissions.validate()?;
        let n_wts_opt = if emissions.n_wts_classes > 0 {
            Some(emissions.n_wts_classes)
        } else {
            None
        };
        let parsed = parse_user_locks(locks, emissions.n_frames, n_wts_opt)?;
        if has_peaked_non_unit_tempo_span(
            emissions.ibi_probs,
            emissions.n_frames,
            &parsed.tempo_scale_locks,
        ) {
            let ref_counter: &mut usize = match tempo_ref_dp_calls {
                Some(rc) => rc,
                None => dp_calls,
            };
            owned_ref = Some(reconcile_beats_semi_markov_core(
                emissions,
                &[],
                config,
                ibi_prior,
                None,
                ref_counter,
            )?);
        }
    }
    let eff_ref_grid = tempo_ref_grid.or(owned_ref.as_ref());

    let mut grid = reconcile_beats_semi_markov_core(
        emissions,
        locks,
        config,
        ibi_prior,
        eff_ref_grid,
        dp_calls,
    )?;
    if locks.is_empty() || grid.beats_sec.len() < 2 || grid.downbeat_indices.is_empty() {
        return Ok(grid);
    }

    let n_wts_classes = if emissions.n_wts_classes > 0 {
        emissions.n_wts_classes
    } else {
        NUM_WRITTEN_TS
    };
    let wts_vocab_limit = NUM_WRITTEN_TS.min(n_wts_classes);
    let mut wts_raw: Vec<(f64, f64, usize)> = Vec::new();
    for lk in locks {
        if lk.kind == LockKind::WrittenTs {
            if let Some(v) = lock_value_as_int(lk.value) {
                if v >= 0 && (v as usize) < wts_vocab_limit {
                    let t0 = lk.time_sec;
                    let t1 = lk.end_time_sec.unwrap_or(1e9);
                    if t0.is_finite() && t1.is_finite() && t1 > t0 + 1e-9 {
                        wts_raw.push((t0, t1, v as usize));
                    }
                }
            }
        }
    }
    if wts_raw.is_empty() {
        return Ok(grid);
    }

    let mut explicit_grp_ranges: Vec<(f64, f64)> = locks
        .iter()
        .filter(|lk| lk.kind == LockKind::Grouping && !matches!(lk.value, LockValue::None))
        .map(|lk| (lk.time_sec, lk.end_time_sec.unwrap_or(1e9)))
        .collect();
    let user_db_times: Vec<f64> = locks
        .iter()
        .filter(|lk| lk.kind == LockKind::Downbeat)
        .map(|lk| lk.time_sec)
        .collect();
    let mut extra_db_times: Vec<f64> = Vec::new();
    let mut seen_grp_ranges: BTreeSet<(i64, i64, usize)> = BTreeSet::new();
    let mut extra_grp_locks: Vec<UserOverrideLock> = Vec::new();

    for _retry_pass in 0..3 {
        if grid.beats_sec.len() < 2 || grid.downbeat_indices.is_empty() {
            break;
        }
        let beats = &grid.beats_sec;
        let n_b = beats.len();
        let num_bars = grid.downbeat_indices.len();
        let beat_wts = assign_beat_written_ts_locks(beats, &wts_raw);

        let mut beat_bar_range = vec![(0usize, n_b); n_b];
        for b_idx in 0..num_bars {
            let i_lo = if b_idx == 0 {
                0
            } else {
                grid.downbeat_indices[b_idx]
            };
            let i_hi = if b_idx + 1 < num_bars {
                grid.downbeat_indices[b_idx + 1]
            } else {
                n_b
            };
            for k in i_lo..i_hi.min(n_b) {
                beat_bar_range[k] = (i_lo, i_hi);
            }
        }

        let mut violated_runs: Vec<(usize, usize, usize, bool)> = Vec::new();
        for bi in 0..n_b {
            if beat_wts[bi].len() != 1 {
                continue;
            }
            let req_w = *beat_wts[bi].iter().next().unwrap();
            let seg = grid.segment_at_beat(bi as isize);
            if seg.written_ts_id == req_w {
                continue;
            }
            let needs_grp = !compatible_written_ts_ids(seg.pulse_grouping_id).contains(&req_w);
            if let Some(last) = violated_runs.last_mut() {
                if last.0 == req_w && last.2 == bi {
                    last.2 = bi + 1;
                    last.3 = last.3 || needs_grp;
                    continue;
                }
            }
            violated_runs.push((req_w, bi, bi + 1, needs_grp));
        }

        if violated_runs.is_empty() {
            break;
        }

        let mut changed = false;
        let has_wts_boundary_between = |t_a: f64, t_b: f64| -> bool {
            wts_raw.iter().any(|&(w0, w1, _)| {
                (w0 > t_a + 0.03 && w0 <= t_b + 0.03)
                    || (w1 < 1e8 && w1 > t_a + 0.03 && w1 <= t_b + 0.03)
            })
        };
        for (w_id, bi_s, bi_e, needs_grp) in violated_runs {
            let (bar_lo, bar_hi) = beat_bar_range[bi_s];
            let mut split_times: Vec<f64> = vec![beats[bi_s]];
            if bar_lo == 0
                && bi_s > 0
                && (0..bi_s).any(|bk| !beat_wts[bk].is_empty() && !beat_wts[bk].contains(&w_id))
            {
                split_times.push(beats[0]);
            }
            for bk in bi_e..bar_hi.min(n_b) {
                if !beat_wts[bk].is_empty() && !beat_wts[bk].contains(&w_id) {
                    split_times.push(beats[bk]);
                    break;
                }
            }
            for t_db_new in split_times {
                if user_db_times
                    .iter()
                    .any(|&t_db| (t_db - t_db_new).abs() <= 0.04)
                {
                    continue;
                }
                if extra_db_times
                    .iter()
                    .any(|&t_db| (t_db - t_db_new).abs() <= 0.04)
                {
                    continue;
                }
                extra_db_times.retain(|&td| {
                    !(td > t_db_new + 0.04
                        && td <= t_db_new + 1.5
                        && !has_wts_boundary_between(t_db_new, td))
                });
                extra_db_times.push(t_db_new);
                changed = true;
            }

            if needs_grp && w_id < WRITTEN_TS_DEFAULT_GROUPING_ID.len() {
                let target_g = WRITTEN_TS_DEFAULT_GROUPING_ID[w_id];
                if target_g < NUM_PULSE_GROUPINGS && target_g != 9 {
                    let grp_end_bi = if bi_s == bar_lo && bi_e < bar_hi {
                        let all_rest_ok = (bi_e..bar_hi.min(n_b)).all(|bk| {
                            beat_wts[bk].is_empty()
                                || (beat_wts[bk].len() == 1 && beat_wts[bk].contains(&w_id))
                        });
                        if all_rest_ok {
                            bar_hi.min(n_b)
                        } else {
                            bi_e
                        }
                    } else {
                        bi_e
                    };
                    let run_t_s = beats[bi_s];
                    let run_t_e = if grp_end_bi < n_b {
                        beats[grp_end_bi]
                    } else {
                        beats[n_b - 1] + 0.5
                    };
                    let lo_b = run_t_s.max(0.0);
                    let hi_b = run_t_e.max(lo_b + 0.05);
                    let compat_for_target = compatible_written_ts_ids(target_g);
                    let mut blocked = explicit_grp_ranges.clone();
                    for &(w0, w1, w_other) in &wts_raw {
                        if !compat_for_target.contains(&w_other) {
                            blocked.push((w0, w1));
                        }
                    }
                    for (u0, u1) in subtract_intervals(lo_b, hi_b, &blocked) {
                        if u1 <= u0 + 1e-4 {
                            continue;
                        }
                        let key = (round4(u0), round4(u1), target_g);
                        if seen_grp_ranges.insert(key) {
                            explicit_grp_ranges.push((u0, u1));
                            extra_grp_locks.push(UserOverrideLock {
                                kind: LockKind::Grouping,
                                time_sec: u0,
                                end_time_sec: Some(u1),
                                value: LockValue::Int(target_g as i32),
                            });
                            changed = true;
                        }
                    }
                }
            }
        }

        if !changed {
            break;
        }

        let mut retry_locks: Vec<UserOverrideLock> = locks
            .iter()
            .filter(|lk| lk.kind == LockKind::Grouping)
            .cloned()
            .collect();
        retry_locks.extend(extra_grp_locks.iter().cloned());
        for &t_db in &extra_db_times {
            retry_locks.push(UserOverrideLock {
                kind: LockKind::Downbeat,
                time_sec: t_db,
                end_time_sec: None,
                value: LockValue::None,
            });
        }
        retry_locks.extend(locks.iter().filter(|lk| lk.kind != LockKind::Grouping).cloned());

        grid = reconcile_beats_semi_markov_core(
            emissions,
            &retry_locks,
            config,
            ibi_prior,
            eff_ref_grid,
            dp_calls,
        )?;
        grid.locks = locks.to_vec();
    }

    if grid.beats_sec.len() >= 2 && !grid.downbeat_indices.is_empty() {
        let final_beat_wts = assign_beat_written_ts_locks(&grid.beats_sec, &wts_raw);
        for (bi, wset) in final_beat_wts.iter().enumerate() {
            if wset.len() > 1 {
                let sorted_ids: Vec<usize> = wset.iter().copied().collect();
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting written_ts locks {:?} intersect beat {bi}.",
                    sorted_ids
                )));
            }
            if let Some(&req_w) = wset.iter().next() {
                if grid.segment_at_beat(bi as isize).written_ts_id != req_w {
                    return Err(ReconcilerError::InvalidArgument(format!(
                        "Unable to satisfy written_ts lock at beat {bi} (t={:.3}s).",
                        grid.beats_sec[bi]
                    )));
                }
            }
        }
    }

    Ok(grid)
}

/// Decode globally consistent beats, downbeats, and multi-metre segments from Model 1 emissions
/// with an optional precomputed unlocked reference grid for local `TempoScale` guidance.
pub fn reconcile_beats_semi_markov_with_ref<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    tempo_ref_grid: Option<&BeatGridV2>,
) -> Result<BeatGridV2, ReconcilerError> {
    let mut dp_calls = 0usize;
    reconcile_beats_semi_markov_with_calls(
        emissions,
        locks,
        config,
        ibi_prior,
        tempo_ref_grid,
        true,
        &mut dp_calls,
        None,
    )
}

/// Decode globally consistent beats, downbeats, and multi-metre segments from Model 1 emissions.
pub fn reconcile_beats_semi_markov<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<BeatGridV2, ReconcilerError> {
    let mut dp_calls = 0usize;
    reconcile_beats_semi_markov_with_calls(
        emissions,
        locks,
        config,
        ibi_prior,
        None,
        true,
        &mut dp_calls,
        None,
    )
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
    auto_tempo_ref: bool,
    dp_counter: &mut usize,
) -> Option<BeatGridHypothesis> {
    let mut g = match reconcile_beats_semi_markov_with_calls(
        emissions,
        cand_locks,
        cand_cfg,
        ibi_prior,
        if auto_tempo_ref { reference_grid } else { None },
        auto_tempo_ref,
        dp_counter,
        None,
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
        None,
        true,
        &mut dp_calls,
        None,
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
            true,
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

/// Generate up to `k` genuinely distinct `BeatGridHypothesis` variants lazily while returning DP invocation counts,
/// reusing `tempo_ref_grid` when already computed.
#[allow(clippy::too_many_arguments)]
pub fn reconcile_beats_topk_with_stats_with_ref<T: FloatElem>(
    emissions: &EmissionsView<'_, T>,
    notes: Option<&[NoteEvent]>,
    k: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
    gate_by_ambiguity: bool,
    tempo_ref_grid: Option<&BeatGridV2>,
) -> Result<(Vec<BeatGridHypothesis>, DpInvocationStats), ReconcilerError> {
    let mut stats = DpInvocationStats::default();
    let has_tempo_lock = locks
        .iter()
        .any(|lk| lk.kind == LockKind::TempoScale && !matches!(lk.value, LockValue::None));
    let has_grouping_lock = locks.iter().any(|lk| lk.kind == LockKind::Grouping);
    let has_written_ts_lock = locks.iter().any(|lk| lk.kind == LockKind::WrittenTs);

    let owned_tempo_ref = if k > 1
        && has_tempo_lock
        && tempo_ref_grid.is_none()
        && emissions.n_frames >= 20
        && emissions.n_tok > 0
    {
        emissions.validate()?;
        let n_wts_opt = if emissions.n_wts_classes > 0 {
            Some(emissions.n_wts_classes)
        } else {
            None
        };
        let _ = parse_user_locks(locks, emissions.n_frames, n_wts_opt)?;
        Some(reconcile_beats_semi_markov_core(
            emissions,
            &[],
            config,
            ibi_prior,
            None,
            &mut stats.tempo_ref_dp_calls,
        )?)
    } else {
        None
    };
    let eff_tempo_ref = tempo_ref_grid.or(owned_tempo_ref.as_ref());

    let mut primary = reconcile_beats_semi_markov_with_calls(
        emissions,
        locks,
        config,
        ibi_prior,
        eff_tempo_ref,
        true,
        &mut stats.primary_dp_calls,
        Some(&mut stats.tempo_ref_dp_calls),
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

    let req_tempo_ev = has_tempo_lock && eff_tempo_ref.is_some();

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
                eff_tempo_ref,
                req_tempo_ev,
                true,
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
                eff_tempo_ref,
                req_tempo_ev,
                has_tempo_lock,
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
                eff_tempo_ref,
                req_tempo_ev,
                true,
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
    reconcile_beats_topk_with_stats_with_ref(
        emissions,
        notes,
        k,
        locks,
        config,
        ibi_prior,
        gate_by_ambiguity,
        None,
    )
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

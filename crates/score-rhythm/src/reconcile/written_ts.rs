use std::collections::{BTreeMap, BTreeSet};

use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{median_f64, round_ties_even};
use score_domain::vocabulary::{
    compatible_written_ts_ids, written_ts_quarters_per_beat, FRAME_RATE_HZ, M1_STRIDE,
};

use super::config::{compute_tok_stride, log_softmax_rows, FloatElem, ReconcilerConfig, ReconcilerError};
use super::locks::{
    argmax_first, assign_beat_written_ts_locks, check_conflicting_overlapping_span_locks,
    parse_lock_int, sort_runner_up_desc,
};
use score_domain::vocabulary::NUM_WRITTEN_TS;

/// Resolve exact written time signature per bar run via exact bar-level Viterbi (strict bar conflict checking).
#[allow(clippy::too_many_arguments)]
pub fn resolve_written_ts_per_segment<T: FloatElem>(
    beats_sec: &[f64],
    downbeat_indices: &[usize],
    bar_groupings: &[usize],
    wts_logits: &[T],
    n_wts_tok: usize,
    n_wts_classes: usize,
    locks: &[UserOverrideLock],
    cfg: &ReconcilerConfig,
    n_frames: Option<usize>,
) -> Result<Vec<MetreSegment>, ReconcilerError> {
    resolve_written_ts_per_segment_inner(
        beats_sec,
        downbeat_indices,
        bar_groupings,
        wts_logits,
        n_wts_tok,
        n_wts_classes,
        locks,
        cfg,
        n_frames,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_written_ts_per_segment_inner<T: FloatElem>(
    beats_sec: &[f64],
    downbeat_indices: &[usize],
    bar_groupings: &[usize],
    wts_logits: &[T],
    n_wts_tok: usize,
    n_wts_classes: usize,
    locks: &[UserOverrideLock],
    cfg: &ReconcilerConfig,
    n_frames: Option<usize>,
    allow_mixed_bar_majority: bool,
) -> Result<Vec<MetreSegment>, ReconcilerError> {
    let num_bars = downbeat_indices.len();
    if num_bars == 0 {
        return Ok(vec![MetreSegment {
            start_bar: 0,
            end_bar: 1,
            pulse_grouping_id: 2,
            written_ts_id: 0,
            quarters_per_beat: 1.0,
            runner_up_ts_id: None,
            ts_margin: 0.0,
        }]);
    }

    // Group contiguous bars sharing the same pulse_grouping_id
    let mut raw_runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_g = bar_groupings[0];
    let mut cur_s = 0usize;
    for b in 1..num_bars {
        if bar_groupings[b] != cur_g {
            raw_runs.push((cur_s, b, cur_g));
            cur_s = b;
            cur_g = bar_groupings[b];
        }
    }
    raw_runs.push((cur_s, num_bars, cur_g));

    if n_wts_tok == 0 || n_wts_classes == 0 || wts_logits.len() != n_wts_tok * n_wts_classes {
        return Err(ReconcilerError::InvalidShape(
            "written_ts_logits shape mismatch in resolve_written_ts_per_segment".into(),
        ));
    }

    let (wts_lp, _) = log_softmax_rows(wts_logits, n_wts_tok, n_wts_classes);
    let tok_stride = match n_frames {
        Some(nf) => compute_tok_stride(nf, n_wts_tok),
        None => M1_STRIDE,
    };

    let mut wts_raw: Vec<(f64, f64, usize)> = Vec::new();
    for lk in locks {
        if lk.kind == LockKind::WrittenTs {
            let t0 = lk.time_sec;
            if !t0.is_finite() {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Non-finite written_ts lock time_sec={t0}."
                )));
            }
            let t1 = match lk.end_time_sec {
                Some(te) => {
                    if !te.is_finite() {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Non-finite written_ts lock end_time_sec={te}."
                        )));
                    }
                    if te <= t0 + 1e-9 {
                        continue;
                    }
                    te
                }
                None => 1e9,
            };
            if let Some(w_raw) = parse_lock_int(lk.value)? {
                if w_raw >= 0 {
                    wts_raw.push((t0, t1, w_raw as usize));
                }
            }
        }
    }
    if !allow_mixed_bar_majority {
        let max_wid = NUM_WRITTEN_TS.min(n_wts_classes);
        let wts_valid: Vec<(f64, f64, usize)> = wts_raw
            .iter()
            .copied()
            .filter(|&(_, _, w_id)| w_id < max_wid)
            .collect();
        check_conflicting_overlapping_span_locks(&[], &wts_valid, &[])?;
    }
    let beat_wts = assign_beat_written_ts_locks(beats_sec, &wts_raw);
    for (bi, wset) in beat_wts.iter().enumerate() {
        if wset.len() > 1 {
            let sorted_ids: Vec<usize> = wset.iter().copied().collect();
            return Err(ReconcilerError::InvalidArgument(format!(
                "Conflicting written_ts locks {:?} intersect beat {bi}.",
                sorted_ids
            )));
        }
    }

    let mut segments = Vec::with_capacity(raw_runs.len());
    for (s_bar, e_bar, g_id) in raw_runs {
        let compat_all = compatible_written_ts_ids(g_id);
        let mut compat: Vec<usize> = compat_all
            .iter()
            .copied()
            .filter(|&w_id| w_id < n_wts_classes)
            .collect();
        if compat.is_empty() {
            compat.push(0);
        }
        if !allow_mixed_bar_majority {
            for b_abs in s_bar..e_bar {
                let i_lo_bar = if b_abs == 0 {
                    0
                } else {
                    downbeat_indices[b_abs]
                };
                let i_hi_bar = if b_abs + 1 < num_bars {
                    downbeat_indices[b_abs + 1]
                } else {
                    beats_sec.len()
                };
                let mut distinct_bar_wids: BTreeSet<usize> = BTreeSet::new();
                for bk in i_lo_bar..i_hi_bar.min(beat_wts.len()) {
                    for &w_id in &beat_wts[bk] {
                        if w_id < n_wts_classes {
                            distinct_bar_wids.insert(w_id);
                        }
                    }
                }
                if distinct_bar_wids.len() > 1 {
                    let sorted_wids: Vec<usize> = distinct_bar_wids.into_iter().collect();
                    return Err(ReconcilerError::InvalidArgument(format!(
                        "Conflicting written_ts locks {sorted_wids:?} intersect bar {b_abs}."
                    )));
                }
            }
        }
        if compat.len() == 1 {
            let w_id = compat[0];
            segments.push(MetreSegment {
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

        let n_run = e_bar - s_bar;
        let n_c = compat.len();
        let mut bar_lp = vec![0.0_f64; n_run * n_c];
        let mut bar_locked: Vec<Option<usize>> = vec![None; n_run];

        for bi in 0..n_run {
            let b_abs = s_bar + bi;
            let tb_s = beats_sec[downbeat_indices[b_abs]];
            let tb_e = if b_abs + 1 < num_bars {
                beats_sec[downbeat_indices[b_abs + 1]]
            } else {
                beats_sec[beats_sec.len() - 1] + 0.5
            };
            let t_lo = (round_ties_even(tb_s * FRAME_RATE_HZ / (tok_stride as f64)) as isize)
                .clamp(0, (n_wts_tok - 1) as isize) as usize;
            let t_hi = (round_ties_even(tb_e * FRAME_RATE_HZ / (tok_stride as f64)) as isize)
                .clamp((t_lo + 1) as isize, n_wts_tok as isize) as usize;
            let span_len = (t_hi - t_lo) as f64;
            for (ci_w, &w_id) in compat.iter().enumerate() {
                let mut acc = 0.0_f64;
                for tok in t_lo..t_hi {
                    acc += wts_lp[tok * n_wts_classes + w_id];
                }
                bar_lp[bi * n_c + ci_w] = acc / span_len;
            }

            let i_lo_bar = if b_abs == 0 {
                0
            } else {
                downbeat_indices[b_abs]
            };
            let i_hi_bar = if b_abs + 1 < num_bars {
                downbeat_indices[b_abs + 1]
            } else {
                beats_sec.len()
            };
            // Count per-beat written_ts locks inside the bar (provisional majority vote pre-BM;
            // api.rs retry / BeatMetre force_db_boundary splits any straddling bar afterwards).
            let mut compat_counts: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
            for bk in i_lo_bar..i_hi_bar.min(beat_wts.len()) {
                for &w_id in &beat_wts[bk] {
                    if let Some(ci_pos) = compat.iter().position(|&c| c == w_id) {
                        let entry = compat_counts.entry(ci_pos).or_insert((0, bk));
                        entry.0 += 1;
                    }
                }
            }
            if let Some((&best_ci, _)) = compat_counts.iter().max_by(|(ci_a, &(cnt_a, first_a)), (ci_b, &(cnt_b, first_b))| {
                cnt_a
                    .cmp(&cnt_b)
                    .then_with(|| first_b.cmp(&first_a))
                    .then_with(|| ci_b.cmp(ci_a))
            }) {
                bar_locked[bi] = Some(best_ci);
            }
        }

        // Exact bar-level Viterbi over compatible written signatures
        let mut dp_w = vec![-1e18_f64; n_run * n_c];
        let mut bp_w = vec![0usize; n_run * n_c];
        for ci_w in 0..n_c {
            if let Some(locked_ci) = bar_locked[0] {
                if locked_ci != ci_w {
                    continue;
                }
            }
            dp_w[ci_w] = bar_lp[ci_w];
        }

        for bi in 1..n_run {
            let row = bi * n_c;
            let prev_row = (bi - 1) * n_c;
            for ci_w in 0..n_c {
                if let Some(locked_ci) = bar_locked[bi] {
                    if locked_ci != ci_w {
                        continue;
                    }
                }
                let mut best_sc = -1e18_f64;
                let mut best_prev = 0usize;
                for prev_w in 0..n_c {
                    let pen = if prev_w == ci_w || bar_locked[bi].is_some() {
                        0.0
                    } else {
                        cfg.written_ts_change_cost
                    };
                    let cand = dp_w[prev_row + prev_w] + bar_lp[row + ci_w] - pen;
                    if cand > best_sc {
                        best_sc = cand;
                        best_prev = prev_w;
                    }
                }
                dp_w[row + ci_w] = best_sc;
                bp_w[row + ci_w] = best_prev;
            }
        }

        let mut decoded_ci = vec![0usize; n_run];
        decoded_ci[n_run - 1] = argmax_first(&dp_w[((n_run - 1) * n_c)..(n_run * n_c)]);
        for bi in (0..(n_run - 1)).rev() {
            decoded_ci[bi] = bp_w[(bi + 1) * n_c + decoded_ci[bi + 1]];
        }

        let mut sub_s = 0usize;
        for bi in 1..=n_run {
            if bi == n_run || decoded_ci[bi] != decoded_ci[sub_s] {
                let w_idx = decoded_ci[sub_s];
                let best_w = compat[w_idx];
                let n_sub = (bi - sub_s) as f64;
                let mut sub_means = vec![0.0_f64; n_c];
                for r in sub_s..bi {
                    for c in 0..n_c {
                        sub_means[c] += bar_lp[r * n_c + c];
                    }
                }
                for m in &mut sub_means {
                    *m /= n_sub;
                }
                let best_score = sub_means[w_idx];
                let mut runner_candidates: Vec<(f64, usize)> = (0..n_c)
                    .filter(|&j| j != w_idx)
                    .map(|j| (sub_means[j], compat[j]))
                    .collect();
                sort_runner_up_desc(&mut runner_candidates);
                let (runner_score, runner_w) = runner_candidates[0];
                segments.push(MetreSegment {
                    start_bar: (s_bar + sub_s) as i32,
                    end_bar: (s_bar + bi) as i32,
                    pulse_grouping_id: g_id,
                    written_ts_id: best_w,
                    quarters_per_beat: written_ts_quarters_per_beat(best_w, Some(g_id)),
                    runner_up_ts_id: Some(runner_w),
                    ts_margin: best_score - runner_score,
                });
                sub_s = bi;
            }
        }
    }

    Ok(segments)
}

/// Assemble a `BeatGridV2` from decoded beat timestamps, downbeats, groupings, and written TS logits.
#[allow(clippy::too_many_arguments)]
pub fn build_beat_grid_v2<T: FloatElem>(
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    bar_groupings: &[usize],
    beat_confs: Vec<f64>,
    wts_logits: &[T],
    n_wts_tok: usize,
    n_wts_classes: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    best_end_sc: f64,
    num_c: usize,
    n_frames: Option<usize>,
) -> Result<BeatGridV2, ReconcilerError> {
    build_beat_grid_v2_inner(
        beats_sec,
        downbeat_indices,
        bar_groupings,
        beat_confs,
        wts_logits,
        n_wts_tok,
        n_wts_classes,
        locks,
        config,
        best_end_sc,
        num_c,
        n_frames,
        false,
    )
}

/// Internal reconciler helper allowing provisional majority voting inside a bar before boundary-split retries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_beat_grid_v2_provisional<T: FloatElem>(
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    bar_groupings: &[usize],
    beat_confs: Vec<f64>,
    wts_logits: &[T],
    n_wts_tok: usize,
    n_wts_classes: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    best_end_sc: f64,
    num_c: usize,
    n_frames: Option<usize>,
) -> Result<BeatGridV2, ReconcilerError> {
    build_beat_grid_v2_inner(
        beats_sec,
        downbeat_indices,
        bar_groupings,
        beat_confs,
        wts_logits,
        n_wts_tok,
        n_wts_classes,
        locks,
        config,
        best_end_sc,
        num_c,
        n_frames,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_beat_grid_v2_inner<T: FloatElem>(
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    bar_groupings: &[usize],
    beat_confs: Vec<f64>,
    wts_logits: &[T],
    n_wts_tok: usize,
    n_wts_classes: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
    best_end_sc: f64,
    num_c: usize,
    n_frames: Option<usize>,
    allow_mixed_bar_majority: bool,
) -> Result<BeatGridV2, ReconcilerError> {
    let segments = resolve_written_ts_per_segment_inner(
        &beats_sec,
        &downbeat_indices,
        bar_groupings,
        wts_logits,
        n_wts_tok,
        n_wts_classes,
        locks,
        config,
        n_frames,
        allow_mixed_bar_majority,
    )?;

    let med_ibi = if beats_sec.len() > 1 {
        let ibis: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
        median_f64(&ibis).unwrap_or(0.5)
    } else {
        0.5
    };
    let bpm = 60.0 / med_ibi.max(1e-3);
    let n_b = beats_sec.len();
    let n_bars = downbeat_indices.len();
    let n_segs = segments.len();
    let pickup = downbeat_indices.first().copied().unwrap_or(0);

    let mut debug = BTreeMap::new();
    debug.insert("dp_score".to_string(), best_end_sc);
    debug.insert(
        "dp_score_per_beat".to_string(),
        best_end_sc / (n_b.max(1) as f64),
    );
    debug.insert("num_candidates".to_string(), num_c as f64);
    debug.insert("num_beats".to_string(), n_b as f64);
    debug.insert("num_bars".to_string(), n_bars as f64);
    debug.insert("num_segments".to_string(), n_segs as f64);

    Ok(BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        segments,
        pickup,
        bpm,
        beat_confs,
        locks.to_vec(),
        debug,
    ))
}

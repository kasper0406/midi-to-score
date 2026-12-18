//! Zero-DP-cost written time-signature denominator selector (`2/2` vs `2/4`, `3/8` vs `3/4`, etc.).

use std::collections::BTreeSet;

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::locks::LockKind;
use score_domain::metre::MetreSegment;
use score_domain::numeric::cmp_f64_numpy;
use score_domain::vocabulary::{
    compatible_written_ts_ids, pulse_grouping_id, written_ts_id, written_ts_quarters_per_beat,
    PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};

use crate::beat_metre::predictions::log_softmax_rows_f64;
use crate::reconcile::config::ReconcilerError;
use crate::reconcile::rescore::dominant_segment;

use super::disputed_windows::{select_representative_note_windows, NotePedalWindow};
use super::metrics::{
    extract_mean_written_ts_log_probs, has_finite_scale_evidence, parse_scale_probs,
    scale_mismatch_penalty, Model2GridMetrics,
};
use super::rerank::{CandidateRerankDiagnostic, M1PriorInputs, RerankConfig};

/// Metadata recorded when `select_best_written_scale_sibling` switches written denominator.
#[derive(Debug, Clone, PartialEq)]
pub struct WrittenScaleDecision {
    pub from_ts: String,
    pub to_ts: String,
    pub margin: f64,
    pub original_hypothesis_kind: String,
}

/// Output from [`select_best_written_scale_sibling`].
#[derive(Debug, Clone)]
pub struct WrittenScaleSelection {
    pub chosen_grid: Option<BeatGridV2>,
    pub diagnostics: Vec<CandidateRerankDiagnostic>,
    pub decision: Option<WrittenScaleDecision>,
}

/// Select the best compatible same-beat written-scale sibling for a homogeneous `BeatGridV2`.
#[allow(clippy::too_many_arguments)]
pub fn select_best_written_scale_sibling<FEval>(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    grid: &BeatGridV2,
    orig_hypothesis_kind: Option<&str>,
    m1_inputs: &M1PriorInputs<'_>,
    config: &RerankConfig,
    min_margin: f64,
    mut eval_m2_fn: FEval,
) -> Result<WrittenScaleSelection, ReconcilerError>
where
    FEval: FnMut(&[NotePedalWindow], &[BeatGridV2]) -> Result<Vec<Model2GridMetrics>, ReconcilerError>,
{
    if grid.beats_sec.is_empty()
        || grid.metre_segments.is_empty()
        || grid.locks.iter().any(|lk| lk.kind == LockKind::WrittenTs)
    {
        return Ok(WrittenScaleSelection {
            chosen_grid: None,
            diagnostics: Vec::new(),
            decision: None,
        });
    }

    let seg_keys: BTreeSet<(usize, usize)> = grid
        .metre_segments
        .iter()
        .map(|s| (s.pulse_grouping_id, s.written_ts_id))
        .collect();
    if seg_keys.len() != 1 {
        return Ok(WrittenScaleSelection {
            chosen_grid: None,
            diagnostics: Vec::new(),
            decision: None,
        });
    }

    let dom_seg = dominant_segment(grid);
    let primary_grp = dom_seg.pulse_grouping_id;
    let primary_wts = dom_seg.written_ts_id;
    let orig_hyp_kind = orig_hypothesis_kind.unwrap_or("primary");

    let m1_summary = extract_mean_written_ts_log_probs(
        m1_inputs.written_ts_logits,
        m1_inputs.n_event_frames,
        m1_inputs.timeline_origin_sec,
    );
    let n_wts_classes = m1_summary.n_wts_classes;
    let mean_wts_lp = m1_summary.mean_wts_lp.as_deref();

    let alt_wts: Vec<usize> = compatible_written_ts_ids(primary_grp)
        .iter()
        .copied()
        .filter(|&w| w < n_wts_classes && w != primary_wts)
        .collect();
    if alt_wts.is_empty() {
        return Ok(WrittenScaleSelection {
            chosen_grid: None,
            diagnostics: Vec::new(),
            decision: None,
        });
    }

    let mut siblings: Vec<BeatGridV2> = Vec::with_capacity(1 + alt_wts.len());
    let mut sib_wts_ids: Vec<usize> = Vec::with_capacity(1 + alt_wts.len());
    siblings.push(grid.clone());
    sib_wts_ids.push(primary_wts);

    for &alt_w in &alt_wts {
        let mut sib = grid.clone();
        for seg in &grid.metre_segments {
            if seg.pulse_grouping_id == primary_grp && seg.written_ts_id != alt_w {
                sib = sib.rescale_segment_denominator(seg.start_bar, seg.end_bar, alt_w);
            }
        }
        siblings.push(sib);
        sib_wts_ids.push(alt_w);
    }

    let windows =
        select_representative_note_windows(notes, pedals, config.window_notes, config.max_windows);
    let m2_scores = eval_m2_fn(&windows, &siblings)?;
    if m2_scores.is_empty() || m2_scores.len() != siblings.len() {
        return Err(ReconcilerError::InvalidShape(format!(
            "Model 2 evaluator returned {} scores for {} siblings",
            m2_scores.len(),
            siblings.len()
        )));
    }

    let primary_metrics = m2_scores[0];
    if !(primary_metrics.mean_onset_nll.is_finite()
        && primary_metrics.fallback_rate.is_finite()
        && primary_metrics.extreme_subdiv_rate.is_finite())
        || !has_finite_scale_evidence(primary_metrics.scale_probs)
    {
        return Ok(WrittenScaleSelection {
            chosen_grid: None,
            diagnostics: Vec::new(),
            decision: None,
        });
    }

    let grp_label = PULSE_GROUPING_NAMES
        .get(primary_grp)
        .copied()
        .unwrap_or("unknown");
    let n_beats = grid.beats_sec.len();
    let n_bars = grid.downbeat_indices.len();

    let mut scored: Vec<(f64, usize, CandidateRerankDiagnostic)> = Vec::new();
    let mut primary_total = 0.0_f64;
    for (ci, (sib, &w_id)) in siblings.iter().zip(sib_wts_ids.iter()).enumerate() {
        let m2 = m2_scores[ci];
        if !(m2.mean_onset_nll.is_finite()
            && m2.fallback_rate.is_finite()
            && m2.extreme_subdiv_rate.is_finite())
            || !has_finite_scale_evidence(m2.scale_probs)
        {
            continue;
        }
        let sp = parse_scale_probs(m2.scale_probs);
        let scale_pen = scale_mismatch_penalty(sp);
        let wts_prior = mean_wts_lp
            .and_then(|arr| arr.get(w_id).copied())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let parsimony_pen = config.fallback_weight * m2.fallback_rate
            + config.extreme_subdiv_weight * m2.extreme_subdiv_rate
            + config.scale_mismatch_weight * scale_pen;
        let total_sc = config.written_ts_prior_weight * wts_prior
            - config.onset_nll_weight * m2.mean_onset_nll
            - parsimony_pen;
        if ci == 0 {
            primary_total = total_sc;
        }
        let hyp_kind = if ci == 0 {
            orig_hyp_kind.to_string()
        } else {
            format!("written_ts_{}", WRITTEN_TS_NAMES[w_id])
        };

        let diag = CandidateRerankDiagnostic {
            rank: 0,
            candidate_index: ci,
            hypothesis_kind: hyp_kind,
            time_signature: sib.time_signature().label(),
            pulse_grouping: grp_label.to_string(),
            tempo_bpm_median: sib.tempo_bpm_median,
            num_beats: n_beats,
            num_bars: n_bars,
            dp_score_norm: wts_prior,
            beat_metre_score: 0.0,
            mean_onset_nll: m2.mean_onset_nll,
            fallback_rate: m2.fallback_rate,
            extreme_subdiv_rate: m2.extreme_subdiv_rate,
            scale_probs: sp,
            scale_mismatch_penalty: scale_pen,
            parsimony_penalty: parsimony_pen,
            total_score: total_sc,
            written_ts_prior: wts_prior,
        };
        scored.push((total_sc, ci, diag));
    }

    if scored.is_empty() {
        return Ok(WrittenScaleSelection {
            chosen_grid: None,
            diagnostics: Vec::new(),
            decision: None,
        });
    }

    scored.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
        (true, true) => a.1.cmp(&b.1),
        (false, false) => cmp_f64_numpy(b.0, a.0).then_with(|| a.1.cmp(&b.1)),
    });

    let mut ranked_diags = Vec::with_capacity(scored.len());
    for (rank_idx, (_tot, _ci, mut diag)) in scored.into_iter().enumerate() {
        diag.rank = rank_idx + 1;
        ranked_diags.push(diag);
    }

    let best_idx = ranked_diags[0].candidate_index;
    let margin = ranked_diags[0].total_score - primary_total;
    if best_idx != 0 && margin > min_margin {
        let decision = WrittenScaleDecision {
            from_ts: WRITTEN_TS_NAMES[primary_wts].to_string(),
            to_ts: WRITTEN_TS_NAMES[sib_wts_ids[best_idx]].to_string(),
            margin,
            original_hypothesis_kind: orig_hyp_kind.to_string(),
        };
        return Ok(WrittenScaleSelection {
            chosen_grid: Some(siblings.swap_remove(best_idx)),
            diagnostics: ranked_diags,
            decision: Some(decision),
        });
    }

    Ok(WrittenScaleSelection {
        chosen_grid: None,
        diagnostics: ranked_diags,
        decision: None,
    })
}

/// Scale direction detected from Model 2 Pass-1 `scale_head` predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpbScaleDirection {
    Half,
    Double,
}

/// Configuration for unified Pass-1 Model 2 `scale_head` `qpb` scale repair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QpbScaleRepairConfig {
    pub trigger_thresh: f64,
    pub min_dir_margin: f64,
    pub min_p1x_gain: f64,
    pub min_p1x_new: f64,
    pub m2_scale_weight: f64,
    pub wts_prior_weight: f64,
    pub min_margin: f64,
    pub bar_preserve_bonus: f64,
    pub db_tie_weight: f64,
    pub downbeat_weight: f64,
}

impl Default for QpbScaleRepairConfig {
    fn default() -> Self {
        Self {
            trigger_thresh: 0.45,
            min_dir_margin: 0.15,
            min_p1x_gain: 0.20,
            min_p1x_new: 0.65,
            m2_scale_weight: 2.0,
            wts_prior_weight: 0.50,
            min_margin: 0.15,
            bar_preserve_bonus: 0.35,
            db_tie_weight: 0.50,
            downbeat_weight: 1.2,
        }
    }
}

/// Candidate `BeatGridV2` generated for Pass-1 `scale_head` `qpb` repair.
#[derive(Debug, Clone)]
pub struct QpbScaleCandidate {
    pub tag: String,
    pub grid: BeatGridV2,
    pub preserves_bar_quarters: bool,
}

/// Decision metadata recorded when [`select_qpb_scale_candidate`] accepts a scale repair.
#[derive(Debug, Clone, PartialEq)]
pub struct QpbScaleDecision {
    pub from_ts: String,
    pub to_ts: String,
    pub tag: String,
    pub p1x_old: f64,
    pub p1x_new: f64,
    pub gate_margin: f64,
}

/// Detect whether Model 2 Pass-1 `scale_probs = [p_half, p_1x, p_double]` triggers `Half` or `Double` repair.
pub fn detect_qpb_scale_direction(
    scale_probs: [f64; 3],
    cfg: &QpbScaleRepairConfig,
) -> Option<QpbScaleDirection> {
    if !scale_probs.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return None;
    }
    let sum = scale_probs[0] + scale_probs[1] + scale_probs[2];
    if sum <= 0.0 {
        return None;
    }
    let p_half = scale_probs[0] / sum;
    let p_dbl = scale_probs[2] / sum;
    if (p_half - p_dbl).abs() < cfg.min_dir_margin {
        return None;
    }
    if p_half > cfg.trigger_thresh && p_half > p_dbl {
        Some(QpbScaleDirection::Half)
    } else if p_dbl > cfg.trigger_thresh && p_dbl > p_half {
        Some(QpbScaleDirection::Double)
    } else {
        None
    }
}

fn build_best_const_phase_grid(
    grid: &BeatGridV2,
    g_id: usize,
    w_id: usize,
    log_db: &[f64],
    log_not_db: &[f64],
) -> BeatGridV2 {
    let n_b = grid.beats_sec.len();
    let orig_w = grid.metre_segments[0].written_ts_id;
    let bpb = (PULSE_GROUPING_BEATS_PER_BAR[g_id] as usize).max(1);
    let mut best_sc = -1e18_f64;
    let mut best_dbs: Vec<usize> = Vec::new();
    for ph0 in 0..bpb {
        let mut is_db = vec![false; n_b];
        let mut cand_dbs = Vec::new();
        for (i, slot) in is_db.iter_mut().enumerate() {
            if (i + ph0).is_multiple_of(bpb) {
                *slot = true;
                cand_dbs.push(i);
            }
        }
        if cand_dbs.is_empty() {
            continue;
        }
        let sc: f64 = (0..n_b)
            .map(|i| if is_db[i] { log_db[i] } else { log_not_db[i] })
            .sum();
        if sc > best_sc || best_dbs.is_empty() {
            best_sc = sc;
            best_dbs = cand_dbs;
        }
    }
    let pickup_beats = best_dbs.first().copied().unwrap_or(0);
    let seg = MetreSegment {
        start_bar: 0,
        end_bar: best_dbs.len().max(1) as i32,
        pulse_grouping_id: g_id,
        written_ts_id: w_id,
        quarters_per_beat: written_ts_quarters_per_beat(w_id, Some(g_id)),
        runner_up_ts_id: Some(orig_w),
        ts_margin: 0.0,
    };
    BeatGridV2::new(
        grid.beats_sec.clone(),
        best_dbs,
        vec![seg],
        pickup_beats,
        grid.tempo_bpm_median,
        grid.beat_confidences.clone(),
        grid.locks.clone(),
        grid.debug.clone(),
    )
}

fn build_same_db_wts_grid(grid: &BeatGridV2, w_id: usize) -> BeatGridV2 {
    let orig_w = grid.metre_segments[0].written_ts_id;
    let new_segs: Vec<MetreSegment> = grid
        .metre_segments
        .iter()
        .map(|s| MetreSegment {
            start_bar: s.start_bar,
            end_bar: s.end_bar,
            pulse_grouping_id: s.pulse_grouping_id,
            written_ts_id: w_id,
            quarters_per_beat: written_ts_quarters_per_beat(w_id, Some(s.pulse_grouping_id)),
            runner_up_ts_id: Some(orig_w),
            ts_margin: s.ts_margin,
        })
        .collect();
    BeatGridV2::new(
        grid.beats_sec.clone(),
        grid.downbeat_indices.clone(),
        new_segs,
        grid.pickup_beats,
        grid.tempo_bpm_median,
        grid.beat_confidences.clone(),
        grid.locks.clone(),
        grid.debug.clone(),
    )
}

fn grid_bar_quarters(grid: &BeatGridV2) -> Option<f64> {
    let s0 = grid.metre_segments.first()?;
    let &bpb = PULSE_GROUPING_BEATS_PER_BAR.get(s0.pulse_grouping_id)?;
    Some((bpb as f64) * s0.quarters_per_beat)
}

/// Build same-beat half/double `qpb` scale repair candidates for a homogeneous `BeatGridV2`.
pub fn build_qpb_scale_candidates(
    grid: &BeatGridV2,
    log_db: &[f64],
    log_not_db: &[f64],
    direction: QpbScaleDirection,
    n_wts_classes: usize,
) -> Vec<QpbScaleCandidate> {
    let n_b = grid.beats_sec.len();
    if n_b < 4
        || grid.metre_segments.is_empty()
        || log_db.len() != n_b
        || log_not_db.len() != n_b
    {
        return Vec::new();
    }
    let seg_keys: BTreeSet<(usize, usize)> = grid
        .metre_segments
        .iter()
        .map(|s| (s.pulse_grouping_id, s.written_ts_id))
        .collect();
    if seg_keys.len() != 1 {
        return Vec::new();
    }
    let s0 = grid.metre_segments[0];
    let orig_g = s0.pulse_grouping_id;
    let orig_w = s0.written_ts_id;
    if orig_g >= PULSE_GROUPING_BEATS_PER_BAR.len() || orig_w >= WRITTEN_TS_NAMES.len() {
        return Vec::new();
    }
    let orig_lbl = WRITTEN_TS_NAMES[orig_w];
    let cap_w = n_wts_classes.min(WRITTEN_TS_NAMES.len());
    let orig_bar_q = (PULSE_GROUPING_BEATS_PER_BAR[orig_g] as f64) * s0.quarters_per_beat;

    enum CandSpec {
        SameDb(&'static str, &'static str),
        CrossGroup(&'static str, &'static str, &'static str),
    }

    let specs: &[CandSpec] = match (direction, orig_lbl) {
        (QpbScaleDirection::Half, "2/2") => &[
            CandSpec::CrossGroup("2/2->4/4", "4-sim", "4/4"),
            CandSpec::SameDb("2/2->2/4", "2/4"),
        ],
        (QpbScaleDirection::Half, "3/4") => &[CandSpec::SameDb("3/4->3/8", "3/8")],
        (QpbScaleDirection::Half, "6/4") => &[
            CandSpec::SameDb("6/4->6/8", "6/8"),
            CandSpec::CrossGroup("6/4->12/8", "4-cmp", "12/8"),
        ],
        (QpbScaleDirection::Half, "4/2") => &[CandSpec::SameDb("4/2->4/4", "4/4")],
        (QpbScaleDirection::Half, "3/2") => &[CandSpec::SameDb("3/2->3/4", "3/4")],
        (QpbScaleDirection::Half, "12/8") => &[CandSpec::SameDb("12/8->12/16", "12/16")],
        (QpbScaleDirection::Half, "6/8") => &[CandSpec::SameDb("6/8->6/16", "6/16")],
        // Deliberately conservative Cycle 1.5 table: Double excludes rare inverses (e.g. 2/2->4/2, 3/4->3/2, 6/4->6/2).
        (QpbScaleDirection::Double, "3/8") => &[CandSpec::SameDb("3/8->3/4", "3/4")],
        (QpbScaleDirection::Double, "2/4") => &[CandSpec::SameDb("2/4->2/2", "2/2")],
        (QpbScaleDirection::Double, "4/4") => &[CandSpec::CrossGroup("4/4->2/2", "2-sim", "2/2")],
        (QpbScaleDirection::Double, "6/8") => &[CandSpec::SameDb("6/8->6/4", "6/4")],
        (QpbScaleDirection::Double, "12/16") => &[CandSpec::SameDb("12/16->12/8", "12/8")],
        (QpbScaleDirection::Double, "6/16") => &[CandSpec::SameDb("6/16->6/8", "6/8")],
        _ => &[],
    };

    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let cand_opt = match *spec {
            CandSpec::SameDb(tag, w_lbl) => written_ts_id(w_lbl)
                .filter(|&w_id| w_id < cap_w && w_id != orig_w)
                .map(|w_id| (tag, build_same_db_wts_grid(grid, w_id))),
            CandSpec::CrossGroup(tag, g_lbl, w_lbl) => pulse_grouping_id(g_lbl)
                .zip(written_ts_id(w_lbl))
                .filter(|&(g_id, w_id)| g_id < PULSE_GROUPING_BEATS_PER_BAR.len() && w_id < cap_w)
                .map(|(g_id, w_id)| (tag, build_best_const_phase_grid(grid, g_id, w_id, log_db, log_not_db))),
        };
        if let Some((tag, cand_grid)) = cand_opt {
            let preserves_bar_quarters = grid_bar_quarters(&cand_grid)
                .is_some_and(|nq| (nq - orig_bar_q).abs() < 1e-6);
            out.push(QpbScaleCandidate {
                tag: tag.to_string(),
                grid: cand_grid,
                preserves_bar_quarters,
            });
        }
    }
    out
}

fn mean_db_lp(grid: &BeatGridV2, log_db: &[f64], log_not_db: &[f64], downbeat_weight: f64) -> f64 {
    let n_b = log_db.len();
    if n_b == 0 || log_not_db.len() != n_b {
        return 0.0;
    }
    let mut is_db = vec![false; n_b];
    for &di in &grid.downbeat_indices {
        if di < n_b {
            is_db[di] = true;
        }
    }
    let sum: f64 = (0..n_b)
        .map(|i| if is_db[i] { log_db[i] } else { log_not_db[i] })
        .sum();
    downbeat_weight * (sum / (n_b as f64))
}

/// Select the best gated same-beat `qpb` scale repair candidate scored purely by `scale_head`
/// `log(p_1x)` + BeatMetre written-TS log-prior (zero `onset_nll` / `extreme_subdiv` bias).
#[allow(clippy::too_many_arguments)]
pub fn select_qpb_scale_candidate(
    orig_grid: &BeatGridV2,
    orig_scale_probs: [f64; 3],
    candidates: &[QpbScaleCandidate],
    cand_scale_probs: &[Option<[f64; 3]>],
    bm_wts_logits: &[f64],
    n_wts_classes: usize,
    log_db: &[f64],
    log_not_db: &[f64],
    cfg: &QpbScaleRepairConfig,
) -> Option<(BeatGridV2, QpbScaleDecision)> {
    let n_b = orig_grid.beats_sec.len();
    if candidates.is_empty()
        || candidates.len() != cand_scale_probs.len()
        || orig_grid.metre_segments.is_empty()
        || n_b == 0
        || log_db.len() != n_b
        || log_not_db.len() != n_b
        || n_wts_classes == 0
        || bm_wts_logits.len() != n_b * n_wts_classes
    {
        return None;
    }

    let sp0 = parse_scale_probs(Some(orig_scale_probs))?;
    let p1x_0 = sp0[1];
    let w_0 = orig_grid.metre_segments[0].written_ts_id;

    let wts_lp_opt = if bm_wts_logits.iter().all(|v| v.is_finite()) {
        Some(log_softmax_rows_f64(bm_wts_logits, n_b, n_wts_classes))
    } else {
        None
    };
    let mean_wts_col = |w_id: usize| -> f64 {
        let Some(ref lp) = wts_lp_opt else {
            return 0.0;
        };
        if w_id >= n_wts_classes {
            return 0.0;
        }
        let sum: f64 = (0..n_b).map(|b| lp[b * n_wts_classes + w_id]).sum();
        sum / (n_b as f64)
    };

    let mean_w0 = mean_wts_col(w_0);
    let base_gate = cfg.m2_scale_weight * p1x_0.max(1e-4).ln() + cfg.wts_prior_weight * mean_w0;

    let mut best_tie = f64::NEG_INFINITY;
    let mut best_idx: Option<usize> = None;
    let mut best_p1x = 0.0_f64;
    let mut best_margin = 0.0_f64;

    for (ci, cand) in candidates.iter().enumerate() {
        let Some(sp_c) = parse_scale_probs(cand_scale_probs[ci]) else {
            continue;
        };
        let Some(seg0) = cand.grid.metre_segments.first() else {
            continue;
        };
        let p1x_c = sp_c[1];
        if p1x_c < p1x_0 + cfg.min_p1x_gain || p1x_c < cfg.min_p1x_new {
            continue;
        }
        let w_c = seg0.written_ts_id;
        let mean_wc = mean_wts_col(w_c);
        let gate_c = cfg.m2_scale_weight * p1x_c.max(1e-4).ln() + cfg.wts_prior_weight * mean_wc;
        let gate_margin = gate_c - base_gate;
        if gate_margin <= cfg.min_margin {
            continue;
        }

        let db_term = mean_db_lp(&cand.grid, log_db, log_not_db, cfg.downbeat_weight);
        let bp_bonus = if cand.preserves_bar_quarters {
            cfg.bar_preserve_bonus
        } else {
            0.0
        };
        let tie_sc = gate_c + cfg.db_tie_weight * db_term + bp_bonus;
        if tie_sc.is_finite() && (best_idx.is_none() || tie_sc > best_tie) {
            best_tie = tie_sc;
            best_idx = Some(ci);
            best_p1x = p1x_c;
            best_margin = gate_margin;
        }
    }

    let win_i = best_idx?;
    let mut out_grid = candidates[win_i].grid.clone();
    out_grid.debug.insert("qpb_scale_repaired".to_string(), 1.0);
    out_grid.debug.insert("qpb_scale_p1x_old".to_string(), p1x_0);
    out_grid.debug.insert("qpb_scale_p1x_new".to_string(), best_p1x);
    out_grid.debug.insert("qpb_scale_margin".to_string(), best_margin);

    let to_w = out_grid.metre_segments[0].written_ts_id;
    let from_ts = WRITTEN_TS_NAMES.get(w_0).copied().unwrap_or("other").to_string();
    let to_ts = WRITTEN_TS_NAMES.get(to_w).copied().unwrap_or("other").to_string();
    let decision = QpbScaleDecision {
        from_ts,
        to_ts,
        tag: candidates[win_i].tag.clone(),
        p1x_old: p1x_0,
        p1x_new: best_p1x,
        gate_margin: best_margin,
    };
    Some((out_grid, decision))
}

//! Zero-DP-cost written time-signature denominator selector (`2/2` vs `2/4`, `3/8` vs `3/4`, etc.).

use std::collections::BTreeSet;

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::locks::LockKind;
use score_domain::numeric::cmp_f64_numpy;
use score_domain::vocabulary::{
    compatible_written_ts_ids, PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};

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

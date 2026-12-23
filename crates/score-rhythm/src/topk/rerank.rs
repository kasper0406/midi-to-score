//! Closed-loop Top-K BeatGridV2 hypothesis reranking using Model 2 consistency and parsimony.

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::cmp_f64_numpy;
use score_domain::vocabulary::{M2_WINDOW_NOTES, PULSE_GROUPING_NAMES};
use serde::{Deserialize, Serialize};

use crate::beat_metre::predictions::BeatMetrePredsView;
use crate::reconcile::config::ReconcilerError;
use crate::reconcile::rescore::dominant_segment;

use super::disputed_windows::{
    select_disputed_note_windows, select_representative_note_windows, DisputedGridRef,
    NotePedalWindow,
};
use super::metrics::{
    compute_beat_metre_candidate_score, extract_mean_written_ts_log_probs,
    grid_written_ts_log_prior, has_finite_scale_evidence, parse_scale_probs,
    resolve_comparable_dp_norms, scale_mismatch_penalty, Model2GridMetrics,
};

/// Calibrated weights and windowing settings for closed-loop Model 2 hypothesis reranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankConfig {
    /// Weight on `dp_score_norm`.
    ///
    /// NOTE: `dp_score_norm` is now strictly per-candidate per-beat (`total / cand_n_beats`)
    /// rather than divided by `cand[0].n_beats`, so `dp_weight` must be re-tuned on dev before
    /// enabling `topk_rerank > 1`.
    pub dp_weight: f64,
    pub beat_metre_weight: f64,
    pub onset_nll_weight: f64,
    pub fallback_weight: f64,
    pub extreme_subdiv_weight: f64,
    pub scale_mismatch_weight: f64,
    pub written_ts_prior_weight: f64,
    pub max_windows: usize,
    pub window_notes: usize,
    pub normalize_dp_scores: bool,
    pub enable_disputed_windowing: bool,
    pub disputed_window_min_notes: usize,
    pub disputed_window_weight: f64,
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            dp_weight: 1.00,
            beat_metre_weight: 1.00,
            onset_nll_weight: 0.35,
            fallback_weight: 2.00,
            extreme_subdiv_weight: 1.00,
            scale_mismatch_weight: 1.50,
            written_ts_prior_weight: 0.35,
            max_windows: 2,
            window_notes: M2_WINDOW_NOTES,
            normalize_dp_scores: true,
            enable_disputed_windowing: true,
            disputed_window_min_notes: 48,
            disputed_window_weight: 0.35,
        }
    }
}

/// Transparent per-candidate scoring breakdown for validation and debugging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateRerankDiagnostic {
    pub rank: usize,
    pub candidate_index: usize,
    pub hypothesis_kind: String,
    pub time_signature: String,
    pub pulse_grouping: String,
    pub tempo_bpm_median: f64,
    pub num_beats: usize,
    pub num_bars: usize,
    /// Strictly per-candidate per-beat DP score (`total / cand_n_beats`) when
    /// `normalize_dp_scores` is enabled (no longer divided by `cand[0].n_beats`).
    pub dp_score_norm: f64,
    pub beat_metre_score: f64,
    pub mean_onset_nll: f64,
    pub fallback_rate: f64,
    pub extreme_subdiv_rate: f64,
    pub scale_probs: Option<[f64; 3]>,
    pub scale_mismatch_penalty: f64,
    pub parsimony_penalty: f64,
    pub total_score: f64,
    pub written_ts_prior: f64,
}

/// Borrowed candidate grid plus optional non-numeric provenance string.
#[derive(Debug, Clone, Copy)]
pub struct RerankCandidate<'a> {
    pub grid: &'a BeatGridV2,
    pub hypothesis_kind: Option<&'a str>,
}

/// Optional Model 1 written-TS input buffers for reranking and written-scale selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct M1PriorInputs<'a> {
    pub written_ts_logits: Option<(&'a [f64], usize, usize)>,
    pub n_event_frames: Option<usize>,
    pub timeline_origin_sec: Option<f64>,
}

/// Rank top-K `BeatGridV2` hypotheses using comparable DP, BeatMetre, and caller-provided Model 2 metrics.
///
/// Returns `(best_candidate_index, ranked_diagnostics)` sorted best-first.
#[allow(clippy::too_many_arguments)]
pub fn rerank_beatgrids_with_model2<FEval>(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    candidates: &[RerankCandidate<'_>],
    dp_scores: Option<&[f64]>,
    beat_metre_scores: Option<&[f64]>,
    beat_metre_preds: Option<&[Option<BeatMetrePredsView<'_>>]>,
    m1_inputs: &M1PriorInputs<'_>,
    config: &RerankConfig,
    mut eval_m2_fn: FEval,
) -> Result<(usize, Vec<CandidateRerankDiagnostic>), ReconcilerError>
where
    FEval: FnMut(&[NotePedalWindow], Option<&[f64]>) -> Result<Vec<Model2GridMetrics>, ReconcilerError>,
{
    let n_cands = candidates.len();
    if n_cands == 0 {
        return Err(ReconcilerError::InvalidArgument(
            "candidate_grids must be non-empty".to_string(),
        ));
    }
    if let Some(ds) = dp_scores {
        if ds.len() != n_cands {
            return Err(ReconcilerError::InvalidArgument(format!(
                "dp_scores length ({}) != candidate_grids length ({n_cands})",
                ds.len()
            )));
        }
    }
    if let Some(bms) = beat_metre_scores {
        if bms.len() != n_cands {
            return Err(ReconcilerError::InvalidArgument(format!(
                "beat_metre_scores length ({}) != candidate_grids length ({n_cands})",
                bms.len()
            )));
        }
    }
    if let Some(bmp) = beat_metre_preds {
        if bmp.len() != n_cands {
            return Err(ReconcilerError::InvalidArgument(format!(
                "beat_metre_preds length ({}) != candidate_grids length ({n_cands})",
                bmp.len()
            )));
        }
    }

    let (windows, window_weights) = if config.enable_disputed_windowing && n_cands >= 2 {
        let disp_refs: Vec<DisputedGridRef<'_>> = candidates
            .iter()
            .map(|c| DisputedGridRef {
                grid: c.grid,
                hypothesis_kind: c.hypothesis_kind,
            })
            .collect();
        select_disputed_note_windows(
            notes,
            pedals,
            &disp_refs,
            config.window_notes,
            config.max_windows,
            config.disputed_window_min_notes,
            config.disputed_window_weight,
        )
    } else {
        (
            select_representative_note_windows(notes, pedals, config.window_notes, config.max_windows),
            None,
        )
    };

    let m2_scores = eval_m2_fn(&windows, window_weights.as_deref())?;
    if m2_scores.len() != n_cands {
        return Err(ReconcilerError::InvalidShape(format!(
            "Model 2 evaluator returned {} scores for {n_cands} candidates",
            m2_scores.len()
        )));
    }

    let grid_refs: Vec<&BeatGridV2> = candidates.iter().map(|c| c.grid).collect();
    let dp_norms = resolve_comparable_dp_norms(&grid_refs, dp_scores, config.normalize_dp_scores);

    let parsed_scales: Vec<Option<[f64; 3]>> = m2_scores
        .iter()
        .map(|m| {
            if has_finite_scale_evidence(m.scale_probs) {
                parse_scale_probs(m.scale_probs)
            } else {
                None
            }
        })
        .collect();
    let mut max_valid_scale_pen = f64::NEG_INFINITY;
    let mut any_valid_scale = false;
    for sp_opt in &parsed_scales {
        if sp_opt.is_some() {
            any_valid_scale = true;
            max_valid_scale_pen = max_valid_scale_pen.max(scale_mismatch_penalty(*sp_opt));
        }
    }
    let missing_scale_pen = if any_valid_scale {
        (-(1.0_f64 / 3.0).ln()).max(max_valid_scale_pen)
    } else {
        0.0
    };

    let m1_summary = extract_mean_written_ts_log_probs(
        m1_inputs.written_ts_logits,
        m1_inputs.n_event_frames,
        m1_inputs.timeline_origin_sec,
    );
    let m1_summary_opt = m1_summary.mean_wts_lp.as_ref().map(|_| &m1_summary);

    let mut scored: Vec<(f64, usize, CandidateRerankDiagnostic)> = Vec::with_capacity(n_cands);
    for (ci, cand) in candidates.iter().enumerate() {
        let grid = cand.grid;
        let n_beats = grid.beats_sec.len();
        let n_bars = grid.downbeat_indices.len();
        let dp_norm = dp_norms[ci];

        let bm_pred_i: Option<&BeatMetrePredsView<'_>> =
            beat_metre_preds.and_then(|arr| arr[ci].as_ref());
        let bm_sc = if let Some(bms) = beat_metre_scores {
            bms[ci]
        } else if bm_pred_i.is_some() {
            let bm_wts_w = if m1_summary_opt.is_none() && config.written_ts_prior_weight != 0.0 {
                0.0
            } else {
                0.35
            };
            compute_beat_metre_candidate_score(grid, bm_pred_i, bm_wts_w)
        } else {
            0.0
        };

        let wts_prior = if config.written_ts_prior_weight != 0.0 {
            if m1_summary_opt.is_some() {
                grid_written_ts_log_prior(grid, m1_summary_opt, None)
            } else if beat_metre_scores.is_none() && bm_pred_i.is_some() {
                grid_written_ts_log_prior(grid, None, bm_pred_i)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let m2 = m2_scores[ci];
        let sp = parsed_scales[ci];
        let scale_pen = if sp.is_some() {
            scale_mismatch_penalty(sp)
        } else {
            missing_scale_pen
        };
        let parsimony_pen = config.fallback_weight * m2.fallback_rate
            + config.extreme_subdiv_weight * m2.extreme_subdiv_rate
            + config.scale_mismatch_weight * scale_pen;
        let total_sc = config.dp_weight * dp_norm
            + config.beat_metre_weight * bm_sc
            + config.written_ts_prior_weight * wts_prior
            - config.onset_nll_weight * m2.mean_onset_nll
            - parsimony_pen;

        let grp_label = if !grid.metre_segments.is_empty() {
            let dom_seg = dominant_segment(grid);
            PULSE_GROUPING_NAMES
                .get(dom_seg.pulse_grouping_id)
                .copied()
                .unwrap_or("unknown")
        } else {
            "unknown"
        };
        let hyp_kind = cand
            .hypothesis_kind
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("cand_{ci}"));

        let diag = CandidateRerankDiagnostic {
            rank: 0,
            candidate_index: ci,
            hypothesis_kind: hyp_kind,
            time_signature: grid.time_signature().label(),
            pulse_grouping: grp_label.to_string(),
            tempo_bpm_median: grid.tempo_bpm_median,
            num_beats: n_beats,
            num_bars: n_bars,
            dp_score_norm: dp_norm,
            beat_metre_score: bm_sc,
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
    Ok((best_idx, ranked_diags))
}

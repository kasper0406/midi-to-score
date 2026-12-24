//! Deterministic 16-stage resumable [`Session`] state machine driving Model 1, BeatMetre,
//! Top-K Model 2 reranking, Final Two-Pass Model 2 decoding, confidence, measure maps, and engraving.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use score_decode::{
    decode_durations_and_voices_coupled, decode_onsets_structured, decode_staves_viterbi,
    plan_parsimony_windows, prepare_voice_edge_tables, resolve_negative_lead_effective_grid,
    CoupledDecodeConfig, OnsetDecodeConfig,
};
use score_decode::pitch::{
    estimate_key_segments, estimate_key_signature, fix_simultaneous_augmented_unisons,
    key_fifths_for_notes, spell_pitches_ps13, KeySegmentConfig,
};
use score_domain::events::{NoteEvent, PedalInterval, QuantizedNote};
use score_domain::grid::BeatGridV2;
use score_domain::locks::{shift_user_locks, LockKind, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::round_ties_even;
use score_domain::pedal::simplify_pedals;
use score_domain::score::Score;
use score_domain::silence::{
    sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence,
    DEFAULT_FALLBACK_NOTE_DUR_SEC,
};
use score_domain::vocabulary::{
    nearest_onset_class, BM_FEATURE_DIM_RICH_138, FRAME_HOP_SEC, M1_HOP_FRAMES, M1_INPUT_DIM_V13,
    M1_INPUT_DIM_V7, M1_STRIDE, M1_WINDOW_FRAMES, M2_PASS1_DIM, M2_PASS2_EXTRA_DIM_V5,
    M2_STRIDE_NOTES, M2_WINDOW_NOTES, NUM_DURATION_CLASSES, NUM_EVENT_CLASSES, NUM_IBI_BINS,
    NUM_IBI_BINS_55, NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
};
use score_domain::config::OttavaRuntimeConfig;
use score_domain::{RuntimeConfig, ScoreError, ScoreResult};
use crate::notation_locks::{
    clef_lock_ranges, overlay_key_locks, resolve_notation_locks,
    validate_notation_locks, ResolvedNotationLock,
};
use score_decode::pitch::KeySegment;
use score_domain::locks::NotationLockKind;
use score_engraving::{
    build_measure_map, MeasureMapEntry, engrave_score_to_musicxml_bytes, estimate_tempo_segments,
    DIVISIONS_PER_QUARTER, GridInput, LayoutMetadata,
};
use score_features::{
    apply_m1_calibration_once, blend_m1_emissions_log_domain, build_model2_pass1_plan,
    build_pass2_extra_features, compute_pass1_uncertainty_5, encode_note_window_features,
    encode_piece_frames_with_dim,
    extract_beat_sync_features, extract_bm_rich_138, extract_note_grid_inputs,
    plan_beat_metre_windows, plan_model1_long_windows, plan_model1_windows,
    plan_model1_windows_v13, plan_model2_pass2_batches, stitch_beat_metre_predictions,
    stitch_beat_metre_predictions_with_phase, stitch_model1_predictions, stitch_model1_v13_55,
    stitch_model1_v14_log_55, stitch_model2_pass1_predictions, stitch_model2_pass2_predictions,
    BeatMetreWindowPlan, BM_NUM_PHASE_CLASSES, M1SummaryInput, MatrixF32, Model1LongWindowPlan, Model1StitchedPredictions55, Model1WindowPlan,
    Model1WindowPlanV13, Model2Pass1Plan, Model2Pass1Stitched, Model2Pass2Batch,
    Model2Pass2Stitched,
};
use score_rhythm::{
    aggregate_candidate_window_metrics, beat_sequence_key, build_beat_level_confidence,
    build_qpb_scale_candidates, build_short_piece_fallback_grid,
    compute_model2_grid_metrics_from_logits, compute_pre_ambiguity, detect_qpb_scale_direction,
    grids_near_identical, prepend_opening_beats_for_notes, reconcile_beats_semi_markov,
    reconcile_beats_semi_markov_with_ref, reconcile_beats_topk_with_stats_with_ref,
    refine_grid_with_beat_metre, rerank_beatgrids_with_model2, resolve_downbeat_log_probs,
    respects_user_locks, score_beatgrid_under_emissions, score_candidate_grid_with_beat_metre,
    select_best_level_candidate, select_disputed_note_windows, select_qpb_scale_candidate,
    LevelCandidateInput,
    select_representative_note_windows, BeatMetrePredsView, BeatMetreRefinerConfig,
    CandidateRerankDiagnostic, EmissionsView, M1PriorInputs, M1RefinerInputs, MeasureSpanRow,
    QpbScaleCandidate, QpbScaleDirection, QpbScaleRepairConfig, ReconcilerConfig, ReconcilerError,
    ReconciliationContext, RerankCandidate, RerankConfig,
};

use crate::timeline::{restore_score_timestamps_native, shift_events_by_origin};
use crate::types::{
    BeatMetreOutputsOwned, M1EmissionsOwned, ModelKind, ModelOutputs, ModelRequest, NextAction,
    PipelineResult, RequestId, ScoreMetadata, SessionConfig, SessionMode,
};

type PostBmGridSig = (
    [u8; 16],
    Vec<usize>,
    Vec<(i32, i32, usize, usize)>,
);

#[derive(Default)]
struct M1Collector {
    total_frames: usize,
    window_frames: usize,
    starts: Vec<usize>,
    event_logits: Vec<f32>,
    ibi_logits: Vec<f32>,
    phase_sc: Vec<f32>,
    subframe: Vec<f32>,
    subbeat_logits: Option<Vec<f32>>,
    grouping_logits: Vec<f32>,
    written_ts_logits: Vec<f32>,
    ts_change_logits: Vec<f32>,
}

struct BmCandidateRun {
    plan: BeatMetreWindowPlan,
    batch_idx: usize,
    db_windows: Vec<Vec<f64>>,
    grp_windows: Vec<Vec<f64>>,
    wts_windows: Vec<Vec<f64>>,
    oct_windows: Vec<Vec<f64>>,
    phase_windows: Option<Vec<Vec<f64>>>,
    target_key: [u8; 16],
    beats_sec: Vec<f64>,
    is_nom1_pass: bool,
    saved_full: Option<BeatMetreOutputsOwned>,
}

struct RerankBatchState {
    n_cands: usize,
    n_wins: usize,
    window_notes: usize,
    pad_b: usize,
    total_b: usize,
    window_note_counts: Vec<f64>,
    window_weights: Option<Vec<f64>>,
    valid_masks_f64: Vec<Vec<f64>>,
    snap_classes: Vec<Vec<i64>>,
}

struct Pass1Collect {
    plan: Model2Pass1Plan,
    batch_idx: usize,
    onset_windows: Vec<f32>,
    staff_windows: Vec<f32>,
    scale_windows: Vec<f32>,
    hidden_windows: Vec<MatrixF32>,
}

struct Pass2State {
    eff_grid: BeatGridV2,
    onset_beats: Vec<f64>,
    is_grace_p1: Vec<bool>,
    beat_modes: BTreeMap<i64, score_decode::BeatMode>,
    staff_ids: Vec<i32>,
    key_fifths_init: i32,
    key_mode_init: String,
    scale_probs: [f32; 3],
    full_vptr: bool,
    v_lb_dim: usize,
    starts: Vec<usize>,
    batches: Vec<Model2Pass2Batch>,
    batch_idx: usize,
    dur_windows: Vec<f32>,
    voice_windows: Vec<f32>,
    ottava_windows: Option<Vec<f32>>,
}

struct QpbScaleRepairState {
    direction: QpbScaleDirection,
    orig_grid: BeatGridV2,
    candidates: Vec<QpbScaleCandidate>,
    n_wins: usize,
    window_notes: usize,
    pad_b: usize,
    window_note_counts: Vec<f64>,
    x_batch: Vec<f32>,
    m_batch: Vec<f32>,
}

#[derive(Clone, Copy)]
struct DnSelectorState {
    win_idx: usize,
    sel_ran: f64,
    sel_mlp_ran: f64,
    sel_dedup: f64,
    sel_err: f64,
    sel_diff: f64,
    sel_sc_p: Option<f64>,
    sel_sc_d: Option<f64>,
}

enum EngineState {
    RunModel1Long {
        plan: Model1LongWindowPlan,
        batch_idx: usize,
        collect: M1Collector,
        x_full: MatrixF32,
    },
    RunModel1V13 {
        plan: Model1WindowPlanV13,
        batch_idx: usize,
        collect: M1Collector,
        long_emissions: Option<Model1StitchedPredictions55>,
    },
    RunModel1 {
        plan: Model1WindowPlan,
        batch_idx: usize,
        collect: M1Collector,
    },
    RunBeatMetreForCandidates {
        cand_idx: usize,
        pre_sigs: Vec<PostBmGridSig>,
        bm_scores: Option<Vec<f64>>,
        active: Option<BmCandidateRun>,
    },
    RunDnSelectorNom1 {
        dn_state: DnSelectorState,
        active: BmCandidateRun,
    },
    RunRerankPass1 {
        state: RerankBatchState,
        bm_scores: Option<Vec<f64>>,
    },
    RunFinalPass1 {
        collect: Pass1Collect,
    },
    RunQpbScaleRepairPass1 {
        state: QpbScaleRepairState,
        saved_collect: Pass1Collect,
    },
    RunFinalPass2 {
        state: Pass2State,
    },
    RunFinalBeatMetre {
        active: BmCandidateRun,
        score_wip: Option<(Score, ScoreMetadata)>,
    },
    Done,
    Cancelled,
    Taken,
}

fn to_reconciler_config(c: &score_domain::ReconcilerRuntimeConfig) -> ReconcilerConfig {
    ReconcilerConfig {
        max_candidates_per_5min: c.max_candidates_per_5min,
        candidate_block_size: c.candidate_block_size,
        beam_width: c.beam_width,
        ibi_weight: c.ibi_weight,
        grouping_weight: c.grouping_weight,
        huber_weight: c.huber_weight,
        huber_delta_bins: c.huber_delta_bins,
        fermata_cost: c.fermata_cost,
        metre_change_cost: c.metre_change_cost,
        written_ts_change_cost: c.written_ts_change_cost,
        event_logodds_scale: c.event_logodds_scale,
        downbeat_bonus: c.downbeat_bonus,
        phase_weight: c.phase_weight,
        phase_resync_cost: c.phase_resync_cost,
        tempo_band_min_bin: c.tempo_band_min_bin,
        tempo_band_max_bin: c.tempo_band_max_bin,
        global_phase_align: c.global_phase_align,
        max_ibi_delta_bins: c.max_ibi_delta_bins,
        rubato_extra_cost: c.rubato_extra_cost,
        subbeat_weight: c.subbeat_weight,
        duration_normalize: c.duration_normalize,
        missed_beat_weight: c.missed_beat_weight,
        anchor_tempo: c.anchor_tempo,
        anchor_max_drift_bins: c.anchor_max_drift_bins,
        anchor_barline_drift_bins: c.anchor_barline_drift_bins,
        enable_dn_level_selector: c.enable_dn_level_selector,
        dn_selector_ambig_thresh: c.dn_selector_ambig_thresh,
        apply_grouping_piece_prior: true,
    }
}

fn to_bm_refiner_config(
    c: &score_domain::BeatMetreRefinerRuntimeConfig,
    bm: &score_domain::BeatMetreRuntimeConfig,
) -> BeatMetreRefinerConfig {
    BeatMetreRefinerConfig {
        metre_change_cost: c.metre_change_cost,
        boundary_bonus: c.boundary_bonus,
        min_dwell_bars: c.min_dwell_bars,
        strong_boundary_thresh: c.strong_boundary_thresh,
        written_ts_change_cost: c.written_ts_change_cost,
        written_ts_min_dwell_bars: c.written_ts_min_dwell_bars,
        grouping_weight: c.grouping_weight,
        downbeat_weight: c.downbeat_weight,
        bm_wts_weight: c.bm_wts_weight,
        wts_rel_weight: c.wts_rel_weight,
        joint_wts_change_frac: c.joint_wts_change_frac,
        incomplete_bar_switch_cost: c.incomplete_bar_switch_cost,
        local_boundary_max_shift_bars: c.local_boundary_max_shift_bars,
        bar_phase_resync_cost: c.bar_phase_resync_cost,
        bar_phase_resync_min_dwell_bars: c.bar_phase_resync_min_dwell_bars,
        downbeat_logit_bias: bm.downbeat_logit_bias,
        downbeat_logit_temp: bm.downbeat_logit_temp,
        phase_prior_alpha: c.phase_prior_alpha,
        phase_log_prior: c.phase_log_prior,
        phase_bpb_log_bonus: c.phase_bpb_log_bonus,
        renorm_active_groupings: c.renorm_active_groupings,
    }
}

fn to_rerank_config(c: &score_domain::RerankRuntimeConfig) -> RerankConfig {
    RerankConfig {
        dp_weight: c.dp_weight,
        beat_metre_weight: c.beat_metre_weight,
        onset_nll_weight: c.onset_nll_weight,
        fallback_weight: c.fallback_weight,
        extreme_subdiv_weight: c.extreme_subdiv_weight,
        scale_mismatch_weight: c.scale_mismatch_weight,
        written_ts_prior_weight: c.written_ts_prior_weight,
        max_windows: c.max_windows,
        window_notes: c.window_notes,
        normalize_dp_scores: c.normalize_dp_scores,
        enable_disputed_windowing: c.enable_disputed_windowing,
        disputed_window_min_notes: c.disputed_window_min_notes,
        disputed_window_weight: c.disputed_window_weight,
    }
}

fn map_rhythm_err(e: ReconcilerError) -> ScoreError {
    ScoreError::InvalidArgument(e.to_string())
}

fn post_bm_grid_sig(grid: &BeatGridV2) -> PostBmGridSig {
    let seg_sigs: Vec<(i32, i32, usize, usize)> = grid
        .metre_segments
        .iter()
        .map(|s| {
            (
                s.start_bar,
                s.end_bar,
                s.pulse_grouping_id,
                s.written_ts_id,
            )
        })
        .collect();
    (
        beat_sequence_key(&grid.beats_sec),
        grid.downbeat_indices.clone(),
        seg_sigs,
    )
}

fn sort_events_canonical(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
) -> (Vec<NoteEvent>, Vec<PedalInterval>) {
    let mut ordered = sanitize_note_events(notes, DEFAULT_FALLBACK_NOTE_DUR_SEC);
    ordered.sort_by(|a, b| {
        a.onset_sec
            .total_cmp(&b.onset_sec)
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });
    let mut ordered_p = sanitize_pedal_intervals(pedals);
    ordered_p.sort_by(|a, b| {
        a.onset_sec
            .total_cmp(&b.onset_sec)
            .then_with(|| a.offset_sec.total_cmp(&b.offset_sec))
    });
    (ordered, ordered_p)
}

fn emissions_view(em: &M1EmissionsOwned) -> EmissionsView<'_, f32> {
    EmissionsView {
        event_probs: &em.event_probs,
        ibi_probs: &em.ibi_probs,
        subframe: &em.subframe,
        grouping_logits: &em.grouping_logits,
        written_ts_logits: &em.written_ts_logits,
        ts_change_probs: &em.ts_change_probs,
        phase_sc: if em.phase_sc.is_empty() {
            None
        } else {
            Some(&em.phase_sc)
        },
        subbeat_probs: if em.subbeat_probs.is_empty() {
            None
        } else {
            Some(&em.subbeat_probs)
        },
        n_frames: em.total_frames,
        n_tok: em.total_tokens,
        n_wts_tok: em.total_tokens,
        n_wts_classes: em.num_written_ts_classes,
    }
}

fn bm_outputs_from_stitched(s: &score_features::BeatMetrePredictions) -> BeatMetreOutputsOwned {
    BeatMetreOutputsOwned {
        n_beats: s.downbeat_logits.len(),
        downbeat_logits: s.downbeat_logits.clone(),
        downbeat_probs: s.downbeat_probs.clone(),
        grouping_logits: s.grouping_logits.data.clone(),
        grouping_probs: s.grouping_probs.data.clone(),
        written_ts_logits: s.written_ts_logits.data.clone(),
        written_ts_probs: s.written_ts_probs.data.clone(),
        octave_logits: s.octave_logits.data.clone(),
        octave_probs: s.octave_probs.data.clone(),
        phase_logits: s.phase_logits.as_ref().map(|m| m.data.clone()),
        phase_probs: s.phase_probs.as_ref().map(|m| m.data.clone()),
    }
}

/// Exact Rust port of `p7_s4_w7_0_dp_and_taxonomy._blend_bm_weighted`.
fn blend_bm_weighted(
    full: &BeatMetreOutputsOwned,
    nom1: &BeatMetreOutputsOwned,
    w_nom1: f64,
) -> ScoreResult<BeatMetreOutputsOwned> {
    let w_n = w_nom1.clamp(0.0, 1.0);
    let w_f = 1.0 - w_n;
    let n_b = full.n_beats.min(nom1.n_beats);

    let mut db_p = vec![0.0_f32; n_b];
    let mut db_l = vec![0.0_f32; n_b];
    for i in 0..n_b {
        let p = (w_f * (full.downbeat_probs[i] as f64) + w_n * (nom1.downbeat_probs[i] as f64))
            .clamp(1e-6, 1.0 - 1e-6);
        db_p[i] = p as f32;
        db_l[i] = (p / (1.0 - p)).ln() as f32;
    }

    let mut oct_p = vec![0.0_f32; n_b * 3];
    let mut oct_l = vec![0.0_f32; n_b * 3];
    for i in 0..n_b {
        let b = i * 3;
        let mut row = [0.0_f64; 3];
        for c in 0..3 {
            row[c] = (w_f * (full.octave_probs[b + c] as f64)
                + w_n * (nom1.octave_probs[b + c] as f64))
                .clamp(1e-7, 1.0);
        }
        let s = (row[0] + row[1] + row[2]).max(1e-12);
        for c in 0..3 {
            let p = row[c] / s;
            oct_p[b + c] = p as f32;
            oct_l[b + c] = p.clamp(1e-7, 1.0).ln() as f32;
        }
    }

    let blend_logit_softmax = |a: &[f32], b: &[f32], cols: usize| -> (Vec<f32>, Vec<f32>) {
        let mut lg = vec![0.0_f32; n_b * cols];
        let mut pr = vec![0.0_f32; n_b * cols];
        let mut tmp = vec![0.0_f64; cols];
        for i in 0..n_b {
            let base = i * cols;
            let mut mx = f64::NEG_INFINITY;
            for c in 0..cols {
                let v = w_f * (a[base + c] as f64) + w_n * (b[base + c] as f64);
                lg[base + c] = v as f32;
                tmp[c] = v;
                if v > mx {
                    mx = v;
                }
            }
            let mut s = 0.0_f64;
            for c in 0..cols {
                let e = (tmp[c] - mx).exp();
                tmp[c] = e;
                s += e;
            }
            let inv = 1.0 / s.max(1e-300);
            for c in 0..cols {
                pr[base + c] = (tmp[c] * inv) as f32;
            }
        }
        (lg, pr)
    };

    let (grp_l, grp_p) = blend_logit_softmax(
        &full.grouping_logits,
        &nom1.grouping_logits,
        NUM_PULSE_GROUPINGS,
    );
    let (wts_l, wts_p) = blend_logit_softmax(
        &full.written_ts_logits,
        &nom1.written_ts_logits,
        NUM_WRITTEN_TS,
    );

    let (db_l, db_p, phase_logits, phase_probs) = match (&full.phase_probs, &nom1.phase_probs) {
        (Some(pf), Some(pn)) => {
            let mut ph_p = vec![0.0_f32; n_b * BM_NUM_PHASE_CLASSES];
            let mut ph_l = vec![0.0_f32; n_b * BM_NUM_PHASE_CLASSES];
            let mut db_p_out = vec![0.0_f32; n_b];
            let mut db_l_out = vec![0.0_f32; n_b];
            for i in 0..n_b {
                let b = i * BM_NUM_PHASE_CLASSES;
                let mut row = [0.0_f64; BM_NUM_PHASE_CLASSES];
                let mut s = 0.0_f64;
                for c in 0..BM_NUM_PHASE_CLASSES {
                    let v = (w_f * (pf[b + c] as f64) + w_n * (pn[b + c] as f64)).clamp(1e-7, 1.0);
                    row[c] = v;
                    s += v;
                }
                let inv = 1.0 / s.max(1e-12);
                for c in 0..BM_NUM_PHASE_CLASSES {
                    let p = (row[c] * inv).clamp(1e-7, 1.0);
                    ph_p[b + c] = p as f32;
                    ph_l[b + c] = p.ln() as f32;
                }
                let p0 = (row[0] * inv).clamp(1e-6, 1.0 - 1e-6);
                db_p_out[i] = p0 as f32;
                db_l_out[i] = (p0 / (1.0 - p0)).ln() as f32;
            }
            (db_l_out, db_p_out, Some(ph_l), Some(ph_p))
        }
        (None, None) => (db_l, db_p, None, None),
        _ => {
            return Err(ScoreError::InvalidArgument(
                "blend_bm_weighted requires both full and nom1 BeatMetre passes to match on phase_probs presence".to_string(),
            ));
        }
    };

    Ok(BeatMetreOutputsOwned {
        n_beats: n_b,
        downbeat_logits: db_l,
        downbeat_probs: db_p,
        grouping_logits: grp_l,
        grouping_probs: grp_p,
        written_ts_logits: wts_l,
        written_ts_probs: wts_p,
        octave_logits: oct_l,
        octave_probs: oct_p,
        phase_logits,
        phase_probs,
    })
}

fn make_collision_free_note_ids(ordered: &[NoteEvent]) -> Vec<String> {
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(ordered.len());
    let mut out = Vec::with_capacity(ordered.len());
    for (i, nt) in ordered.iter().enumerate() {
        let raw = nt.note_id.trim();
        if raw.is_empty() {
            let mut cand = format!("__m2_note_{i}");
            while seen.contains_key(&cand) {
                cand.push_str("_u");
            }
            seen.insert(cand.clone(), 1);
            out.push(cand);
        } else if let Some(&occ_prev) = seen.get(raw) {
            let mut occ = occ_prev;
            seen.insert(raw.to_string(), occ + 1);
            let mut cand = format!("{raw}__dup{occ}");
            while seen.contains_key(&cand) {
                occ += 1;
                cand = format!("{raw}__dup{occ}");
            }
            seen.insert(cand.clone(), 1);
            out.push(cand);
        } else {
            seen.insert(raw.to_string(), 1);
            out.push(raw.to_string());
        }
    }
    out
}

fn compute_under_pedal_flags(ordered: &[NoteEvent], pedals: &[PedalInterval]) -> Vec<bool> {
    let n = ordered.len();
    let mut out = vec![false; n];
    if n == 0 || pedals.is_empty() {
        return out;
    }
    let mut ivs: Vec<(f64, f64)> = pedals
        .iter()
        .filter_map(|p| {
            let lo = p.onset_sec - 0.07;
            let hi = p.offset_sec + 0.07;
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                Some((lo, hi))
            } else {
                None
            }
        })
        .collect();
    if ivs.is_empty() {
        return out;
    }
    ivs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = vec![ivs[0]];
    for (ps, pe) in ivs.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if ps <= last.1 {
            if pe > last.1 {
                last.1 = pe;
            }
        } else {
            merged.push((ps, pe));
        }
    }
    for (i, nt) in ordered.iter().enumerate() {
        let idx_p = merged.partition_point(|&(lo, _)| lo <= nt.offset_sec);
        if idx_p > 0 {
            let (_lo, hi) = merged[idx_p - 1];
            if nt.offset_sec <= hi {
                out[i] = true;
            }
        }
    }
    out
}

/// Resumable 16-stage production transcription session driven via pull/submit.
pub struct Session {
    runtime_config: RuntimeConfig,
    session_config: SessionConfig,
    orig_notes: Vec<NoteEvent>,
    work_notes: Vec<NoteEvent>,
    work_pedals: Vec<PedalInterval>,
    orig_locks: Vec<UserOverrideLock>,
    work_locks: Vec<UserOverrideLock>,
    trim_offset_sec: f64,
    m1_emissions: Option<M1EmissionsOwned>,
    reconcile_ctx: Option<ReconciliationContext>,
    tempo_ref_grid: Option<BeatGridV2>,
    req_tempo_ev: bool,
    cand_grids: Vec<BeatGridV2>,
    cand_kinds: Vec<String>,
    bm_cache: HashMap<[u8; 16], BeatMetreOutputsOwned>,
    bm_full_cache: HashMap<[u8; 16], BeatMetreOutputsOwned>,
    work_grid_v2: Option<BeatGridV2>,
    qpb_scale_repaired: bool,
    rerank_diagnostics: Option<Vec<CandidateRerankDiagnostic>>,
    effective_topk_rerank: usize,
    rerank_executed: bool,
    rerank_method: String,
    dn_selector_active: bool,
    final_result: Option<PipelineResult>,
    state: EngineState,
    next_request_seq: u64,
    pending_request: Option<ModelRequest>,
}

impl Session {
    fn base_session(
        config: RuntimeConfig,
        session_config: SessionConfig,
        orig_notes: Vec<NoteEvent>,
        work_notes: Vec<NoteEvent>,
        work_pedals: Vec<PedalInterval>,
        orig_locks: Vec<UserOverrideLock>,
        trim_offset_sec: f64,
    ) -> Self {
        Self {
            runtime_config: config,
            session_config,
            orig_notes,
            work_notes,
            work_pedals,
            orig_locks,
            work_locks: Vec::new(),
            trim_offset_sec,
            m1_emissions: None,
            reconcile_ctx: None,
            tempo_ref_grid: None,
            req_tempo_ev: false,
            cand_grids: Vec::new(),
            cand_kinds: Vec::new(),
            bm_cache: HashMap::new(),
            bm_full_cache: HashMap::new(),
            work_grid_v2: None,
            qpb_scale_repaired: false,
            rerank_diagnostics: None,
            effective_topk_rerank: 1,
            rerank_executed: false,
            rerank_method: "none".to_string(),
            dn_selector_active: false,
            final_result: None,
            state: EngineState::Done,
            next_request_seq: 1,
            pending_request: None,
        }
    }

    /// Start a resumable full-pipeline session from raw note, pedal, and user-lock events.
    pub fn from_events(
        config: RuntimeConfig,
        mut session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
    ) -> ScoreResult<Self> {
        config.validate()?;
        validate_notation_locks(&session_config.notation_locks)?;
        session_config.mode = SessionMode::FullScore;
        Self::init_from_events(config, session_config, notes, pedals, locks)
    }

    /// Start a resumable beatgrid-only inference session matching `eval_m2.infer_production_beatgrid`.
    pub fn infer_production_grid(
        config: RuntimeConfig,
        mut session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
    ) -> ScoreResult<Self> {
        config.validate()?;
        validate_notation_locks(&session_config.notation_locks)?;
        session_config.mode = SessionMode::GridOnly;
        Self::init_from_events(config, session_config, notes, pedals, locks)
    }

    fn init_from_events(
        config: RuntimeConfig,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
    ) -> ScoreResult<Self> {
        let (ordered, ordered_p) = sort_events_canonical(&notes, &pedals);
        let (work_notes, work_pedals, trim_offset_sec) = if session_config.trim_silence {
            trim_performance_silence(
                &ordered,
                &ordered_p,
                session_config.lead_margin_sec,
                session_config.tail_margin_sec,
            )?
        } else {
            (ordered.clone(), ordered_p, 0.0)
        };

        let mut sess = Self::base_session(
            config.clone(),
            session_config.clone(),
            ordered,
            work_notes,
            work_pedals,
            locks,
            trim_offset_sec,
        );

        if sess.work_notes.is_empty() {
            sess.finish_empty_piece();
            return Ok(sess);
        }

        let m1_dim = config.feature_schema.model1_input_dim;
        let x_full = encode_piece_frames_with_dim(
            &sess.work_notes,
            &sess.work_pedals,
            config.offset_semantics,
            true,
            None,
            m1_dim,
        )?;
        if config.model1.model1_long_enabled {
            let plan = plan_model1_long_windows(
                &x_full,
                &sess.work_notes,
                &sess.work_pedals,
                &config.model1.model1_long_buckets,
                config.model1.cluster_gap_sec,
            )?;
            let total_frames = plan.total_frames;
            let window_frames = plan.window_frames;
            let starts = plan.starts.clone();
            sess.state = EngineState::RunModel1Long {
                plan,
                batch_idx: 0,
                collect: M1Collector {
                    total_frames,
                    window_frames,
                    starts,
                    ..M1Collector::default()
                },
                x_full,
            };
        } else if m1_dim == M1_INPUT_DIM_V13 && config.feature_schema.model1_event_dim > 0 {
            let plan = plan_model1_windows_v13(
                &x_full,
                &sess.work_notes,
                &sess.work_pedals,
                M1_WINDOW_FRAMES,
                M1_HOP_FRAMES,
                session_config.model1_batch_size,
                m1_dim,
                session_config.model1_global_tokens,
                config.feature_schema.model1_global_dim,
                session_config.model1_event_tokens,
                config.model1.cluster_gap_sec,
            )?;
            let total_frames = plan.total_frames;
            let window_frames = plan.window_frames;
            let starts = plan.starts.clone();
            sess.state = EngineState::RunModel1V13 {
                plan,
                batch_idx: 0,
                collect: M1Collector {
                    total_frames,
                    window_frames,
                    starts,
                    ..M1Collector::default()
                },
                long_emissions: None,
            };
        } else {
            let _ = M1_INPUT_DIM_V7;
            let plan = plan_model1_windows(
                &x_full,
                M1_WINDOW_FRAMES,
                M1_HOP_FRAMES,
                session_config.model1_batch_size,
                m1_dim,
                session_config.model1_global_tokens,
            )?;
            let total_frames = plan.total_frames;
            let window_frames = plan.window_frames;
            let starts = plan.starts.clone();
            sess.state = EngineState::RunModel1 {
                plan,
                batch_idx: 0,
                collect: M1Collector {
                    total_frames,
                    window_frames,
                    starts,
                    ..M1Collector::default()
                },
            };
        }
        sess.prepare_next_request()?;
        Ok(sess)
    }

    /// Resume from precomputed Model 1 emissions (`precomputed_emissions` / fixture replay).
    pub fn infer_from_emissions(
        config: RuntimeConfig,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
        mut emissions: M1EmissionsOwned,
    ) -> ScoreResult<Self> {
        config.validate()?;
        validate_notation_locks(&session_config.notation_locks)?;
        let (ordered, ordered_p) = sort_events_canonical(&notes, &pedals);
        let em_origin = if emissions.timeline_origin_sec.is_finite()
            && emissions.timeline_origin_sec >= 0.0
        {
            emissions.timeline_origin_sec
        } else {
            0.0
        };
        emissions.timeline_origin_sec = 0.0;
        let (work_notes, work_pedals) = shift_events_by_origin(
            &ordered,
            &ordered_p,
            em_origin,
            session_config.tail_margin_sec,
        );

        let mut sess = Self::base_session(
            config,
            session_config,
            ordered,
            work_notes,
            work_pedals,
            locks,
            em_origin,
        );
        sess.m1_emissions = Some(emissions);
        sess.enter_after_model1()?;
        Ok(sess)
    }

    /// Decode a piece directly against an existing `BeatGridV2` (e.g. `decode_piece_with_model2`).
    pub fn decode_with_grid(
        config: RuntimeConfig,
        mut session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        work_grid: BeatGridV2,
        tempo_reference_grid: Option<BeatGridV2>,
        trim_offset_sec: f64,
    ) -> ScoreResult<Self> {
        config.validate()?;
        validate_notation_locks(&session_config.notation_locks)?;
        session_config.mode = SessionMode::DecodeWithGrid;
        session_config.has_model2 = true;
        let (ordered, ordered_p) = sort_events_canonical(&notes, &pedals);
        let mut sess = Self::base_session(
            config,
            session_config,
            ordered.clone(),
            ordered,
            ordered_p,
            work_grid.locks.clone(),
            trim_offset_sec,
        );
        sess.tempo_ref_grid = tempo_reference_grid;
        sess.work_grid_v2 = Some(work_grid);
        if sess.work_notes.is_empty() {
            sess.finish_empty_notes_with_grid()?;
            return Ok(sess);
        }
        sess.start_final_model2_pass1()?;
        Ok(sess)
    }

    /// Inspect active session hyperparameters.
    pub fn session_config(&self) -> &SessionConfig {
        &self.session_config
    }

    /// Expected final axis dimension of `voice_logits` for [`ModelKind::Model2Pass2`].
    pub fn expected_pass2_voice_dim(&self) -> usize {
        if self.session_config.model2_full_window_voice_pointer {
            M2_WINDOW_NOTES + 2
        } else {
            self.session_config.model2_voice_lookback + 2
        }
    }

    /// Whether the configured `beat_metre_transformer` contract requires `phase_logits`.
    pub fn requires_bm_phase_logits(&self) -> bool {
        self.runtime_config
            .models
            .get("beat_metre_transformer")
            .is_some_and(|m| m.output_names.iter().any(|n| n == "phase_logits"))
    }

    /// Whether the configured `model2_pass2` contract requires `ottava_logits`.
    pub fn requires_pass2_ottava_logits(&self) -> bool {
        self.runtime_config
            .models
            .get("model2_pass2")
            .is_some_and(|m| m.output_names.iter().any(|n| n == "ottava_logits"))
    }

    /// Return the next pending action (`RunModel`, `Done`, or `Cancelled`). Calling `next()`
    /// repeatedly without submitting does not advance state or issue duplicate requests.
    pub fn next(&self) -> ScoreResult<NextAction> {
        match &self.state {
            EngineState::Cancelled => Ok(NextAction::Cancelled),
            EngineState::Done | EngineState::Taken => Ok(NextAction::Done),
            _ => match &self.pending_request {
                Some(req) => Ok(NextAction::RunModel(req.clone())),
                None => Err(ScoreError::InvalidArgument(
                    "Session internal state missing pending ModelRequest".to_string(),
                )),
            },
        }
    }

    /// Submit model outputs corresponding to the active `RequestId` and advance the state machine.
    pub fn submit(&mut self, req_id: RequestId, outputs: ModelOutputs) -> ScoreResult<()> {
        if matches!(self.state, EngineState::Cancelled) {
            return Err(ScoreError::InvalidArgument(
                "cannot submit to a cancelled Session".to_string(),
            ));
        }
        if matches!(self.state, EngineState::Done | EngineState::Taken) {
            return Err(ScoreError::InvalidArgument(
                "cannot submit to a completed Session".to_string(),
            ));
        }
        let pending = self.pending_request.as_ref().ok_or_else(|| {
            ScoreError::InvalidArgument("no ModelRequest is currently pending".to_string())
        })?;
        if req_id != pending.request_id {
            return Err(ScoreError::InvalidArgument(format!(
                "stale or mismatched RequestId {:?} (expected {:?})",
                req_id, pending.request_id
            )));
        }

        let expected_kind = pending.model_kind;
        let pad_b = pending.batch_size;

        match (&mut self.state, expected_kind, outputs) {
            (
                EngineState::RunModel1Long {
                    plan,
                    batch_idx,
                    collect,
                    x_full,
                },
                ModelKind::Model1Long,
                ModelOutputs::Model1 {
                    event_logits,
                    ibi_logits,
                    phase_sc,
                    subframe,
                    subbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    ts_change_logits,
                },
            ) => {
                let batch = &plan.batches[*batch_idx];
                let real_n = batch.real_n;
                let wf = plan.window_frames;
                let tw = wf / M1_STRIDE;

                check_exact_len("event_logits", event_logits.len(), pad_b * wf * NUM_EVENT_CLASSES)?;
                check_exact_len("ibi_logits", ibi_logits.len(), pad_b * wf * NUM_IBI_BINS_55)?;
                check_exact_len("phase_sc", phase_sc.len(), pad_b * wf * 2)?;
                check_exact_len("subframe", subframe.len(), pad_b * wf)?;
                if let Some(ref sb) = subbeat_logits {
                    check_exact_len("subbeat_logits", sb.len(), pad_b * wf)?;
                }
                check_exact_len("grouping_logits", grouping_logits.len(), pad_b * tw * NUM_PULSE_GROUPINGS)?;
                check_exact_len("written_ts_logits", written_ts_logits.len(), pad_b * tw * NUM_WRITTEN_TS)?;
                check_exact_len("ts_change_logits", ts_change_logits.len(), pad_b * tw)?;

                self.pending_request = None;
                collect.event_logits.extend_from_slice(&event_logits[..real_n * wf * NUM_EVENT_CLASSES]);
                collect.ibi_logits.extend_from_slice(&ibi_logits[..real_n * wf * NUM_IBI_BINS_55]);
                collect.phase_sc.extend_from_slice(&phase_sc[..real_n * wf * 2]);
                collect.subframe.extend_from_slice(&subframe[..real_n * wf]);
                if let Some(sb) = subbeat_logits {
                    collect.subbeat_logits.get_or_insert_with(Vec::new).extend_from_slice(&sb[..real_n * wf]);
                }
                collect.grouping_logits.extend_from_slice(&grouping_logits[..real_n * tw * NUM_PULSE_GROUPINGS]);
                collect.written_ts_logits.extend_from_slice(&written_ts_logits[..real_n * tw * NUM_WRITTEN_TS]);
                collect.ts_change_logits.extend_from_slice(&ts_change_logits[..real_n * tw]);

                *batch_idx += 1;
                if *batch_idx >= plan.batches.len() {
                    // Stitch Model1Long with temp=1.0, bias=[0,0,0] before standalone calibration or blending.
                    let mut em_long = stitch_model1_v14_log_55(
                        collect.total_frames,
                        collect.window_frames,
                        &collect.starts,
                        &score_features::Model1WindowOutputs {
                            event_logits: &collect.event_logits,
                            ibi_logits: &collect.ibi_logits,
                            phase_sc: &collect.phase_sc,
                            subframe: &collect.subframe,
                            subbeat_logits: collect.subbeat_logits.as_deref(),
                            grouping_logits: &collect.grouping_logits,
                            written_ts_logits: &collect.written_ts_logits,
                            ts_change_logits: &collect.ts_change_logits,
                        },
                        1.0,
                        None,
                    )?;
                    if self.runtime_config.model1.long_blend_weight == 0.0 {
                        apply_m1_calibration_once(
                            &mut em_long,
                            self.runtime_config.model1.event_calib.event_temp,
                            self.runtime_config.model1.event_calib.event_bias,
                            Some(&self.runtime_config.model1.prior_logit_offsets),
                        )?;
                        self.m1_emissions = Some(M1EmissionsOwned {
                            total_frames: em_long.total_frames,
                            total_tokens: em_long.total_tokens,
                            num_written_ts_classes: NUM_WRITTEN_TS,
                            event_logits: em_long.event_logits.data,
                            event_probs: em_long.event_probs.data,
                            ibi_probs: em_long.ibi_probs.data,
                            ibi_probs_55: Some(em_long.ibi_probs_55.data),
                            phase_sc: em_long.phase_sc.data,
                            subframe: em_long.subframe,
                            subbeat_probs: em_long.subbeat_probs,
                            grouping_logits: em_long.grouping_logits.data,
                            written_ts_logits: em_long.written_ts_logits.data,
                            ts_change_probs: em_long.ts_change_probs,
                            timeline_origin_sec: 0.0,
                        });
                        self.enter_after_model1()?;
                    } else {
                        let v13_plan = plan_model1_windows_v13(
                            x_full,
                            &self.work_notes,
                            &self.work_pedals,
                            M1_WINDOW_FRAMES,
                            M1_HOP_FRAMES,
                            self.session_config.model1_batch_size,
                            self.runtime_config.feature_schema.model1_input_dim,
                            self.session_config.model1_global_tokens,
                            self.runtime_config.feature_schema.model1_global_dim,
                            self.session_config.model1_event_tokens,
                            self.runtime_config.model1.cluster_gap_sec,
                        )?;
                        let tf = v13_plan.total_frames;
                        let wf_v = v13_plan.window_frames;
                        let st_v = v13_plan.starts.clone();
                        self.state = EngineState::RunModel1V13 {
                            plan: v13_plan,
                            batch_idx: 0,
                            collect: M1Collector {
                                total_frames: tf,
                                window_frames: wf_v,
                                starts: st_v,
                                ..M1Collector::default()
                            },
                            long_emissions: Some(em_long),
                        };
                        self.prepare_next_request()?;
                    }
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunModel1V13 {
                    plan,
                    batch_idx,
                    collect,
                    long_emissions,
                },
                ModelKind::Model1,
                ModelOutputs::Model1 {
                    event_logits,
                    ibi_logits,
                    phase_sc,
                    subframe,
                    subbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    ts_change_logits,
                },
            ) => {
                let batch = &plan.batches[*batch_idx];
                let real_n = batch.real_n;
                let wf = plan.window_frames;
                let tw = wf / M1_STRIDE;

                check_exact_len("event_logits", event_logits.len(), pad_b * wf * NUM_EVENT_CLASSES)?;
                check_exact_len("ibi_logits", ibi_logits.len(), pad_b * wf * NUM_IBI_BINS_55)?;
                check_exact_len("phase_sc", phase_sc.len(), pad_b * wf * 2)?;
                check_exact_len("subframe", subframe.len(), pad_b * wf)?;
                if let Some(ref sb) = subbeat_logits {
                    check_exact_len("subbeat_logits", sb.len(), pad_b * wf)?;
                }
                check_exact_len("grouping_logits", grouping_logits.len(), pad_b * tw * NUM_PULSE_GROUPINGS)?;
                check_exact_len("written_ts_logits", written_ts_logits.len(), pad_b * tw * NUM_WRITTEN_TS)?;
                check_exact_len("ts_change_logits", ts_change_logits.len(), pad_b * tw)?;

                self.pending_request = None;
                collect.event_logits.extend_from_slice(&event_logits[..real_n * wf * NUM_EVENT_CLASSES]);
                collect.ibi_logits.extend_from_slice(&ibi_logits[..real_n * wf * NUM_IBI_BINS_55]);
                collect.phase_sc.extend_from_slice(&phase_sc[..real_n * wf * 2]);
                collect.subframe.extend_from_slice(&subframe[..real_n * wf]);
                if let Some(sb) = subbeat_logits {
                    collect.subbeat_logits.get_or_insert_with(Vec::new).extend_from_slice(&sb[..real_n * wf]);
                }
                collect.grouping_logits.extend_from_slice(&grouping_logits[..real_n * tw * NUM_PULSE_GROUPINGS]);
                collect.written_ts_logits.extend_from_slice(&written_ts_logits[..real_n * tw * NUM_WRITTEN_TS]);
                collect.ts_change_logits.extend_from_slice(&ts_change_logits[..real_n * tw]);

                *batch_idx += 1;
                if *batch_idx >= plan.batches.len() {
                    let mut em_v13 = stitch_model1_v13_55(
                        collect.total_frames,
                        collect.window_frames,
                        &collect.starts,
                        &score_features::Model1WindowOutputs {
                            event_logits: &collect.event_logits,
                            ibi_logits: &collect.ibi_logits,
                            phase_sc: &collect.phase_sc,
                            subframe: &collect.subframe,
                            subbeat_logits: collect.subbeat_logits.as_deref(),
                            grouping_logits: &collect.grouping_logits,
                            written_ts_logits: &collect.written_ts_logits,
                            ts_change_logits: &collect.ts_change_logits,
                        },
                        1.0,
                        None,
                    )?;
                    let final_em = if let Some(em_long) = long_emissions.take() {
                        let mut blended = blend_m1_emissions_log_domain(
                            &em_long,
                            &em_v13,
                            self.runtime_config.model1.long_blend_weight,
                        )?;
                        apply_m1_calibration_once(
                            &mut blended,
                            self.runtime_config.model1.event_calib.event_temp,
                            self.runtime_config.model1.event_calib.event_bias,
                            Some(&self.runtime_config.model1.prior_logit_offsets),
                        )?;
                        blended
                    } else {
                        apply_m1_calibration_once(
                            &mut em_v13,
                            self.runtime_config.model1.event_calib.event_temp,
                            self.runtime_config.model1.event_calib.event_bias,
                            Some(&self.runtime_config.model1.prior_logit_offsets),
                        )?;
                        em_v13
                    };
                    self.m1_emissions = Some(M1EmissionsOwned {
                        total_frames: final_em.total_frames,
                        total_tokens: final_em.total_tokens,
                        num_written_ts_classes: NUM_WRITTEN_TS,
                        event_logits: final_em.event_logits.data,
                        event_probs: final_em.event_probs.data,
                        ibi_probs: final_em.ibi_probs.data,
                        ibi_probs_55: Some(final_em.ibi_probs_55.data),
                        phase_sc: final_em.phase_sc.data,
                        subframe: final_em.subframe,
                        subbeat_probs: final_em.subbeat_probs,
                        grouping_logits: final_em.grouping_logits.data,
                        written_ts_logits: final_em.written_ts_logits.data,
                        ts_change_probs: final_em.ts_change_probs,
                        timeline_origin_sec: 0.0,
                    });
                    self.enter_after_model1()?;
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunModel1 {
                    plan,
                    batch_idx,
                    collect,
                },
                ModelKind::Model1,
                ModelOutputs::Model1 {
                    event_logits,
                    ibi_logits,
                    phase_sc,
                    subframe,
                    subbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    ts_change_logits,
                },
            ) => {
                let batch = &plan.batches[*batch_idx];
                let real_n = batch.real_n;
                let wf = plan.window_frames;
                let tw = wf / M1_STRIDE;

                check_exact_len("event_logits", event_logits.len(), pad_b * wf * NUM_EVENT_CLASSES)?;
                check_exact_len("ibi_logits", ibi_logits.len(), pad_b * wf * NUM_IBI_BINS)?;
                check_exact_len("phase_sc", phase_sc.len(), pad_b * wf * 2)?;
                check_exact_len("subframe", subframe.len(), pad_b * wf)?;
                if let Some(ref sb) = subbeat_logits {
                    check_exact_len("subbeat_logits", sb.len(), pad_b * wf)?;
                }
                check_exact_len(
                    "grouping_logits",
                    grouping_logits.len(),
                    pad_b * tw * NUM_PULSE_GROUPINGS,
                )?;
                check_exact_len(
                    "written_ts_logits",
                    written_ts_logits.len(),
                    pad_b * tw * NUM_WRITTEN_TS,
                )?;
                check_exact_len("ts_change_logits", ts_change_logits.len(), pad_b * tw)?;

                self.pending_request = None;
                collect
                    .event_logits
                    .extend_from_slice(&event_logits[..real_n * wf * NUM_EVENT_CLASSES]);
                collect
                    .ibi_logits
                    .extend_from_slice(&ibi_logits[..real_n * wf * NUM_IBI_BINS]);
                collect
                    .phase_sc
                    .extend_from_slice(&phase_sc[..real_n * wf * 2]);
                collect.subframe.extend_from_slice(&subframe[..real_n * wf]);
                if let Some(sb) = subbeat_logits {
                    collect
                        .subbeat_logits
                        .get_or_insert_with(Vec::new)
                        .extend_from_slice(&sb[..real_n * wf]);
                }
                collect
                    .grouping_logits
                    .extend_from_slice(&grouping_logits[..real_n * tw * NUM_PULSE_GROUPINGS]);
                collect
                    .written_ts_logits
                    .extend_from_slice(&written_ts_logits[..real_n * tw * NUM_WRITTEN_TS]);
                collect
                    .ts_change_logits
                    .extend_from_slice(&ts_change_logits[..real_n * tw]);

                *batch_idx += 1;
                if *batch_idx >= plan.batches.len() {
                    let stitched = stitch_model1_predictions(
                        collect.total_frames,
                        collect.window_frames,
                        &collect.starts,
                        &score_features::Model1WindowOutputs {
                            event_logits: &collect.event_logits,
                            ibi_logits: &collect.ibi_logits,
                            phase_sc: &collect.phase_sc,
                            subframe: &collect.subframe,
                            subbeat_logits: collect.subbeat_logits.as_deref(),
                            grouping_logits: &collect.grouping_logits,
                            written_ts_logits: &collect.written_ts_logits,
                            ts_change_logits: &collect.ts_change_logits,
                        },
                        self.runtime_config.model1.event_calib.event_temp,
                        Some(self.runtime_config.model1.event_calib.event_bias),
                        Some(&self.runtime_config.model1.prior_logit_offsets),
                    )?;
                    self.m1_emissions = Some(M1EmissionsOwned {
                        total_frames: stitched.total_frames,
                        total_tokens: stitched.total_tokens,
                        num_written_ts_classes: NUM_WRITTEN_TS,
                        event_logits: stitched.event_logits.data,
                        event_probs: stitched.event_probs.data,
                        ibi_probs: stitched.ibi_probs.data,
                        ibi_probs_55: None,
                        phase_sc: stitched.phase_sc.data,
                        subframe: stitched.subframe,
                        subbeat_probs: stitched.subbeat_probs,
                        grouping_logits: stitched.grouping_logits.data,
                        written_ts_logits: stitched.written_ts_logits.data,
                        ts_change_probs: stitched.ts_change_probs,
                        timeline_origin_sec: 0.0,
                    });
                    self.enter_after_model1()?;
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunBeatMetreForCandidates {
                    cand_idx,
                    pre_sigs,
                    bm_scores,
                    active,
                },
                ModelKind::BeatMetre,
                ModelOutputs::BeatMetre {
                    downbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    octave_logits,
                    phase_logits,
                },
            ) => {
                let require_phase = self.runtime_config
                    .models
                    .get("beat_metre_transformer")
                    .is_some_and(|m| m.output_names.iter().any(|n| n == "phase_logits"));
                let run = active.as_mut().ok_or_else(|| {
                    ScoreError::InvalidArgument("BeatMetre run missing".to_string())
                })?;
                Self::ingest_bm_batch(
                    run,
                    pad_b,
                    &downbeat_logits,
                    &grouping_logits,
                    &written_ts_logits,
                    &octave_logits,
                    phase_logits.as_deref(),
                    require_phase,
                )?;
                self.pending_request = None;
                if run.batch_idx >= run.plan.batches.len() {
                    let completed_pass = Self::finalize_bm_run(run)?;
                    let w_nom1 = self.runtime_config.beat_metre.nom1_blend_weight;
                    let defer_nom1 = self.dn_selector_active && self.cand_grids.len() == 2;
                    if !run.is_nom1_pass {
                        self.bm_full_cache
                            .insert(run.target_key, completed_pass.clone());
                    }
                    if !run.is_nom1_pass && w_nom1 > 0.0 && !defer_nom1 {
                        let beats = run.beats_sec.clone();
                        let tkey = run.target_key;
                        let next_idx_cur = *cand_idx;
                        let pre = std::mem::take(pre_sigs);
                        let sc = bm_scores.take();
                        let mut next_run = self.plan_bm_run(&beats, false)?;
                        next_run.target_key = tkey;
                        next_run.is_nom1_pass = true;
                        next_run.saved_full = Some(completed_pass);
                        if next_run.plan.batches.is_empty() {
                            let nom1_out = Self::finalize_bm_run(&next_run)?;
                            let blended = blend_bm_weighted(
                                next_run.saved_full.as_ref().unwrap(),
                                &nom1_out,
                                w_nom1,
                            )?;
                            self.bm_cache.insert(tkey, blended);
                            self.advance_bm_candidate_loop(next_idx_cur + 1, pre, sc)?;
                        } else {
                            self.state = EngineState::RunBeatMetreForCandidates {
                                cand_idx: next_idx_cur,
                                pre_sigs: pre,
                                bm_scores: sc,
                                active: Some(next_run),
                            };
                            self.prepare_next_request()?;
                        }
                    } else {
                        let completed = active.take().unwrap();
                        if completed.is_nom1_pass {
                            let blended = blend_bm_weighted(
                                completed.saved_full.as_ref().unwrap(),
                                &completed_pass,
                                w_nom1,
                            )?;
                            self.bm_cache.insert(completed.target_key, blended);
                        } else if !defer_nom1 || w_nom1 == 0.0 {
                            self.bm_cache.insert(completed.target_key, completed_pass);
                        }
                        let next_idx = *cand_idx + 1;
                        *cand_idx = next_idx;
                        let pre = std::mem::take(pre_sigs);
                        let sc = bm_scores.take();
                        self.advance_bm_candidate_loop(next_idx, pre, sc)?;
                    }
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunDnSelectorNom1 { dn_state, active },
                ModelKind::BeatMetre,
                ModelOutputs::BeatMetre {
                    downbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    octave_logits,
                    phase_logits,
                },
            ) => {
                let require_phase = self.runtime_config
                    .models
                    .get("beat_metre_transformer")
                    .is_some_and(|m| m.output_names.iter().any(|n| n == "phase_logits"));
                Self::ingest_bm_batch(
                    active,
                    pad_b,
                    &downbeat_logits,
                    &grouping_logits,
                    &written_ts_logits,
                    &octave_logits,
                    phase_logits.as_deref(),
                    require_phase,
                )?;
                self.pending_request = None;
                if active.batch_idx >= active.plan.batches.len() {
                    let nom1_out = Self::finalize_bm_run(active)?;
                    let w_nom1 = self.runtime_config.beat_metre.nom1_blend_weight;
                    let blended = blend_bm_weighted(
                        active.saved_full.as_ref().unwrap(),
                        &nom1_out,
                        w_nom1,
                    )?;
                    self.bm_cache.insert(active.target_key, blended);
                    let st = *dn_state;
                    self.finish_dn_selector(st)?;
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunRerankPass1 { state, bm_scores },
                ModelKind::Model2Pass1,
                ModelOutputs::Model2Pass1 {
                    onset_logits,
                    staff_logits,
                    scale_logits,
                    hidden: _,
                },
            ) => {
                let st = state;
                let wn = st.window_notes;
                let total_b = st.total_b;
                check_exact_len(
                    "rerank onset_logits",
                    onset_logits.len(),
                    st.pad_b * wn * NUM_ONSET_CLASSES,
                )?;
                check_exact_len("rerank staff_logits", staff_logits.len(), st.pad_b * wn * 2)?;
                check_exact_len("rerank scale_logits", scale_logits.len(), st.pad_b * 3)?;

                self.pending_request = None;
                let bm_s = bm_scores.take();
                let mut cand_metrics = Vec::with_capacity(st.n_cands);
                let mut cursor = 0usize;
                for _ci in 0..st.n_cands {
                    let mut win_metrics = Vec::with_capacity(st.n_wins);
                    for wi in 0..st.n_wins {
                        let on_slice = &onset_logits
                            [cursor * wn * NUM_ONSET_CLASSES..(cursor + 1) * wn * NUM_ONSET_CLASSES];
                        let on_f64: Vec<f64> = on_slice.iter().map(|&v| v as f64).collect();
                        let sc_slice = &scale_logits[cursor * 3..(cursor + 1) * 3];
                        let sc_f64: Vec<f64> = sc_slice.iter().map(|&v| v as f64).collect();
                        let m = compute_model2_grid_metrics_from_logits(
                            &on_f64,
                            wn,
                            NUM_ONSET_CLASSES,
                            &st.valid_masks_f64[cursor],
                            &st.snap_classes[cursor],
                            None,
                            Some(&sc_f64),
                        );
                        win_metrics.push(m);
                        cursor += 1;
                        let _ = wi;
                    }
                    cand_metrics.push(aggregate_candidate_window_metrics(
                        &win_metrics,
                        &st.window_note_counts,
                        st.window_weights.as_deref(),
                    ));
                }
                debug_assert_eq!(cursor, total_b);

                let cands: Vec<RerankCandidate<'_>> = self
                    .cand_grids
                    .iter()
                    .zip(self.cand_kinds.iter())
                    .map(|(g, k)| RerankCandidate {
                        grid: g,
                        hypothesis_kind: Some(k.as_str()),
                    })
                    .collect();
                let em = self.m1_emissions.as_ref();
                let m1_prior = M1PriorInputs {
                    written_ts_logits: None,
                    n_event_frames: em.map(|e| e.total_frames),
                    timeline_origin_sec: Some(0.0),
                };
                // Rerank expects optional f64 M1 written_ts logits when present.
                let wts_f64: Option<Vec<f64>> = em.map(|e| e.written_ts_logits.iter().map(|&v| v as f64).collect());
                let m1_prior_with_wts = M1PriorInputs {
                    written_ts_logits: wts_f64.as_deref().map(|v| {
                        let e = em.unwrap();
                        (v, e.total_tokens, e.num_written_ts_classes)
                    }),
                    n_event_frames: m1_prior.n_event_frames,
                    timeline_origin_sec: m1_prior.timeline_origin_sec,
                };
                let rerank_cfg = to_rerank_config(&self.runtime_config.rerank);
                let (best_idx, diags) = rerank_beatgrids_with_model2(
                    &self.work_notes,
                    &self.work_pedals,
                    &cands,
                    None,
                    bm_s.as_deref(),
                    None,
                    &m1_prior_with_wts,
                    &rerank_cfg,
                    |_w, _ww| Ok(cand_metrics.clone()),
                )
                .map_err(map_rhythm_err)?;

                self.work_grid_v2 = Some(self.cand_grids[best_idx].clone());
                self.rerank_diagnostics = Some(diags);
                self.rerank_executed = true;
                self.rerank_method = "model2_rerank".to_string();
                self.effective_topk_rerank = self.cand_grids.len();
                self.after_rerank()?;
            }
            (
                EngineState::RunFinalPass1 { collect },
                ModelKind::Model2Pass1,
                ModelOutputs::Model2Pass1 {
                    onset_logits,
                    staff_logits,
                    scale_logits,
                    hidden,
                },
            ) => {
                let batch = &collect.plan.batches[collect.batch_idx];
                let real_n = batch.real_n;
                check_exact_len(
                    "pass1 onset_logits",
                    onset_logits.len(),
                    pad_b * M2_WINDOW_NOTES * NUM_ONSET_CLASSES,
                )?;
                check_exact_len(
                    "pass1 staff_logits",
                    staff_logits.len(),
                    pad_b * M2_WINDOW_NOTES * 2,
                )?;
                check_exact_len("pass1 scale_logits", scale_logits.len(), pad_b * 3)?;
                let dm = self.session_config.model2_d_model;
                if self.session_config.model2_shared_encoder {
                    let h_ref = hidden.as_ref().ok_or_else(|| {
                        ScoreError::InvalidArgument(
                            "shared_encoder Model 2 Pass-1 output missing 'hidden'".to_string(),
                        )
                    })?;
                    check_exact_len("pass1 hidden", h_ref.len(), pad_b * M2_WINDOW_NOTES * dm)?;
                }

                self.pending_request = None;
                collect
                    .onset_windows
                    .extend_from_slice(&onset_logits[..real_n * M2_WINDOW_NOTES * NUM_ONSET_CLASSES]);
                collect
                    .staff_windows
                    .extend_from_slice(&staff_logits[..real_n * M2_WINDOW_NOTES * 2]);
                collect
                    .scale_windows
                    .extend_from_slice(&scale_logits[..real_n * 3]);
                if self.session_config.model2_shared_encoder {
                    let h = hidden.unwrap();
                    for idx_c in 0..real_n {
                        let lo = idx_c * M2_WINDOW_NOTES * dm;
                        let hi = (idx_c + 1) * M2_WINDOW_NOTES * dm;
                        collect.hidden_windows.push(MatrixF32::from_vec(
                            h[lo..hi].to_vec(),
                            M2_WINDOW_NOTES,
                            dm,
                        )?);
                    }
                }
                collect.batch_idx += 1;
                if collect.batch_idx >= collect.plan.batches.len() {
                    self.transition_pass1_to_pass2()?;
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunQpbScaleRepairPass1 { state, .. },
                ModelKind::Model2Pass1,
                ModelOutputs::Model2Pass1 {
                    onset_logits,
                    staff_logits,
                    scale_logits,
                    hidden: _,
                },
            ) => {
                let wn = state.window_notes;
                check_exact_len(
                    "qpb repair onset_logits",
                    onset_logits.len(),
                    pad_b * wn * NUM_ONSET_CLASSES,
                )?;
                check_exact_len(
                    "qpb repair staff_logits",
                    staff_logits.len(),
                    pad_b * wn * 2,
                )?;
                check_exact_len("qpb repair scale_logits", scale_logits.len(), pad_b * 3)?;

                self.pending_request = None;
                let (repair_state, saved_collect) =
                    match std::mem::replace(&mut self.state, EngineState::Taken) {
                        EngineState::RunQpbScaleRepairPass1 {
                            state,
                            saved_collect,
                        } => (state, saved_collect),
                        _ => {
                            return Err(ScoreError::InvalidArgument(
                                "Unexpected engine state in RunQpbScaleRepairPass1".to_string(),
                            ));
                        }
                    };
                self.finish_qpb_scale_repair(repair_state, saved_collect, &scale_logits)?;
            }
            (
                EngineState::RunFinalPass2 { state },
                ModelKind::Model2Pass2,
                ModelOutputs::Model2Pass2 {
                    duration_logits,
                    voice_logits,
                    ottava_logits,
                },
            ) => {
                let batch = &state.batches[state.batch_idx];
                let real_n = batch.real_n;
                let expected_v_dim = if state.full_vptr {
                    M2_WINDOW_NOTES + 2
                } else {
                    state.v_lb_dim + 2
                };
                check_exact_len(
                    "pass2 duration_logits",
                    duration_logits.len(),
                    pad_b * M2_WINDOW_NOTES * NUM_DURATION_CLASSES,
                )?;
                check_exact_len(
                    "pass2 voice_logits",
                    voice_logits.len(),
                    pad_b * M2_WINDOW_NOTES * expected_v_dim,
                )?;
                let require_ottava = self.runtime_config
                    .models
                    .get("model2_pass2")
                    .is_some_and(|m| m.output_names.iter().any(|n| n == "ottava_logits"));
                if require_ottava && ottava_logits.is_none() {
                    return Err(ScoreError::InvalidArgument(
                        "Model2Pass2 output missing required 'ottava_logits'".to_string(),
                    ));
                }
                if let Some(ref ott) = ottava_logits {
                    check_exact_len(
                        "pass2 ottava_logits",
                        ott.len(),
                        pad_b * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES,
                    )?;
                }

                self.pending_request = None;
                state.dur_windows.extend_from_slice(
                    &duration_logits[..real_n * M2_WINDOW_NOTES * NUM_DURATION_CLASSES],
                );
                state
                    .voice_windows
                    .extend_from_slice(&voice_logits[..real_n * M2_WINDOW_NOTES * expected_v_dim]);
                if let Some(ott) = ottava_logits {
                    state
                        .ottava_windows
                        .get_or_insert_with(Vec::new)
                        .extend_from_slice(&ott[..real_n * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]);
                }

                state.batch_idx += 1;
                if state.batch_idx >= state.batches.len() {
                    self.finish_model2_decode()?;
                } else {
                    self.prepare_next_request()?;
                }
            }
            (
                EngineState::RunFinalBeatMetre { active, score_wip },
                ModelKind::BeatMetre,
                ModelOutputs::BeatMetre {
                    downbeat_logits,
                    grouping_logits,
                    written_ts_logits,
                    octave_logits,
                    phase_logits,
                },
            ) => {
                let require_phase = self.runtime_config
                    .models
                    .get("beat_metre_transformer")
                    .is_some_and(|m| m.output_names.iter().any(|n| n == "phase_logits"));
                Self::ingest_bm_batch(
                    active,
                    pad_b,
                    &downbeat_logits,
                    &grouping_logits,
                    &written_ts_logits,
                    &octave_logits,
                    phase_logits.as_deref(),
                    require_phase,
                )?;
                self.pending_request = None;
                if active.batch_idx >= active.plan.batches.len() {
                    let completed_pass = Self::finalize_bm_run(active)?;
                    let w_nom1 = self.runtime_config.beat_metre.nom1_blend_weight;
                    if !active.is_nom1_pass && w_nom1 > 0.0 {
                        let beats = active.beats_sec.clone();
                        let tkey = active.target_key;
                        let sw = score_wip.take();
                        let mut next_run = self.plan_bm_run(&beats, false)?;
                        next_run.target_key = tkey;
                        next_run.is_nom1_pass = true;
                        next_run.saved_full = Some(completed_pass);
                        if next_run.plan.batches.is_empty() {
                            let nom1_out = Self::finalize_bm_run(&next_run)?;
                            let blended = blend_bm_weighted(
                                next_run.saved_full.as_ref().unwrap(),
                                &nom1_out,
                                w_nom1,
                            )?;
                            self.bm_cache.insert(tkey, blended.clone());
                            self.finalize_grid_and_post(Some(blended), sw)?;
                        } else {
                            self.state = EngineState::RunFinalBeatMetre {
                                active: next_run,
                                score_wip: sw,
                            };
                            self.prepare_next_request()?;
                        }
                    } else {
                        let final_bm_out = if active.is_nom1_pass {
                            blend_bm_weighted(
                                active.saved_full.as_ref().unwrap(),
                                &completed_pass,
                                w_nom1,
                            )?
                        } else {
                            completed_pass
                        };
                        self.bm_cache
                            .insert(active.target_key, final_bm_out.clone());
                        let sw = score_wip.take();
                        self.finalize_grid_and_post(Some(final_bm_out), sw)?;
                    }
                } else {
                    self.prepare_next_request()?;
                }
            }
            _ => {
                return Err(ScoreError::InvalidArgument(format!(
                    "ModelOutputs variant did not match expected ModelKind::{expected_kind:?}"
                )));
            }
        }

        Ok(())
    }

    /// Cancel the active session immediately; any subsequent `next()` returns `NextAction::Cancelled`.
    pub fn cancel(&mut self) {
        self.pending_request = None;
        self.state = EngineState::Cancelled;
    }

    /// Consume and return the completed [`PipelineResult`].
    pub fn take_result(&mut self) -> ScoreResult<PipelineResult> {
        match self.state {
            EngineState::Done => {
                self.state = EngineState::Taken;
                self.final_result.take().ok_or_else(|| {
                    ScoreError::InvalidArgument("Session completed without result".to_string())
                })
            }
            EngineState::Cancelled => Err(ScoreError::InvalidArgument(
                "Session was cancelled".to_string(),
            )),
            EngineState::Taken => Err(ScoreError::InvalidArgument(
                "Session result has already been taken".to_string(),
            )),
            _ => Err(ScoreError::InvalidArgument(
                "Session has not finished yet".to_string(),
            )),
        }
    }

    fn alloc_req_id(&mut self) -> RequestId {
        let id = RequestId(self.next_request_seq);
        self.next_request_seq += 1;
        id
    }

    fn prepare_next_request(&mut self) -> ScoreResult<()> {
        let req_id = self.alloc_req_id();
        let req = match &self.state {
            EngineState::RunModel1Long { plan, batch_idx, .. } => {
                let b = &plan.batches[*batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model1Long,
                    contract_key: plan.contract_key.clone(),
                    batch_size: b.pad_b,
                    seq_len: plan.window_frames,
                    feature_dim: plan.feature_dim,
                    global_tokens: None,
                    global_dim: None,
                    event_tokens: Some(plan.max_events),
                    event_dim: Some(self.runtime_config.feature_schema.model1_event_dim),
                    x: Arc::clone(&b.x),
                    valid_mask: Arc::clone(&b.valid_mask),
                    x_global: None,
                    global_mask: None,
                    ev_feats: b.ev_feats.clone(),
                    ev_times: b.ev_times.clone(),
                    ev_mask: b.ev_mask.clone(),
                }
            }
            EngineState::RunModel1V13 { plan, batch_idx, .. } => {
                let b = &plan.batches[*batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model1,
                    contract_key: ModelKind::Model1.contract_key().to_string(),
                    batch_size: b.pad_b,
                    seq_len: plan.window_frames,
                    feature_dim: plan.feature_dim,
                    global_tokens: (plan.global_tokens > 0).then_some(plan.global_tokens),
                    global_dim: (plan.global_tokens > 0).then_some(plan.global_dim),
                    event_tokens: (plan.event_tokens > 0).then_some(plan.event_tokens),
                    event_dim: (plan.event_tokens > 0)
                        .then_some(self.runtime_config.feature_schema.model1_event_dim),
                    x: Arc::clone(&b.x),
                    valid_mask: Arc::clone(&b.valid_mask),
                    x_global: b.x_global.clone(),
                    global_mask: b.global_mask.clone(),
                    ev_feats: b.ev_feats.clone(),
                    ev_times: b.ev_times.clone(),
                    ev_mask: b.ev_mask.clone(),
                }
            }
            EngineState::RunModel1 { plan, batch_idx, .. } => {
                let b = &plan.batches[*batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model1,
                    contract_key: ModelKind::Model1.contract_key().to_string(),
                    batch_size: b.pad_b,
                    seq_len: plan.window_frames,
                    feature_dim: plan.feature_dim,
                    global_tokens: if plan.global_tokens > 0 {
                        Some(plan.global_tokens)
                    } else {
                        None
                    },
                    global_dim: if plan.global_tokens > 0 {
                        Some(self.runtime_config.feature_schema.model1_global_dim)
                    } else {
                        None
                    },
                    event_tokens: None,
                    event_dim: None,
                    x: Arc::new(b.x.clone()),
                    valid_mask: Arc::new(b.valid_mask.clone()),
                    x_global: b.x_global.clone().map(Arc::new),
                    global_mask: b.global_mask.clone().map(Arc::new),
                    ev_feats: None,
                    ev_times: None,
                    ev_mask: None,
                }
            }
            EngineState::RunBeatMetreForCandidates {
                active: Some(run), ..
            }
            | EngineState::RunDnSelectorNom1 { active: run, .. }
            | EngineState::RunFinalBeatMetre { active: run, .. } => {
                let b = &run.plan.batches[run.batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::BeatMetre,
                    contract_key: ModelKind::BeatMetre.contract_key().to_string(),
                    batch_size: b.pad_b,
                    seq_len: b.max_beats,
                    feature_dim: b.feat_dim,
                    global_tokens: None,
                    global_dim: None,
                    event_tokens: None,
                    event_dim: None,
                    x: Arc::new(b.x_batch.clone()),
                    valid_mask: Arc::new(b.mask_batch.clone()),
                    x_global: None,
                    global_mask: None,
                    ev_feats: None,
                    ev_times: None,
                    ev_mask: None,
                }
            }
            EngineState::RunRerankPass1 { state, .. } => {
                let wn = state.window_notes;
                let (x_batch, m_batch) = self.build_rerank_batch_tensors(state)?;
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model2Pass1,
                    contract_key: ModelKind::Model2Pass1.contract_key().to_string(),
                    batch_size: state.pad_b,
                    seq_len: wn,
                    feature_dim: M2_PASS1_DIM,
                    global_tokens: None,
                    global_dim: None,
                    event_tokens: None,
                    event_dim: None,
                    x: Arc::new(x_batch),
                    valid_mask: Arc::new(m_batch),
                    x_global: None,
                    global_mask: None,
                    ev_feats: None,
                    ev_times: None,
                    ev_mask: None,
                }
            }
            EngineState::RunFinalPass1 { collect } => {
                let b = &collect.plan.batches[collect.batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model2Pass1,
                    contract_key: ModelKind::Model2Pass1.contract_key().to_string(),
                    batch_size: b.pad_b,
                    seq_len: M2_WINDOW_NOTES,
                    feature_dim: M2_PASS1_DIM,
                    global_tokens: None,
                    global_dim: None,
                    event_tokens: None,
                    event_dim: None,
                    x: Arc::new(b.x.clone()),
                    valid_mask: Arc::new(b.valid_mask.clone()),
                    x_global: None,
                    global_mask: None,
                    ev_feats: None,
                    ev_times: None,
                    ev_mask: None,
                }
            }
            EngineState::RunQpbScaleRepairPass1 { state, .. } => ModelRequest {
                request_id: req_id,
                model_kind: ModelKind::Model2Pass1,
                contract_key: ModelKind::Model2Pass1.contract_key().to_string(),
                batch_size: state.pad_b,
                seq_len: state.window_notes,
                feature_dim: M2_PASS1_DIM,
                global_tokens: None,
                global_dim: None,
                event_tokens: None,
                event_dim: None,
                x: Arc::new(state.x_batch.clone()),
                valid_mask: Arc::new(state.m_batch.clone()),
                x_global: None,
                global_mask: None,
                ev_feats: None,
                ev_times: None,
                ev_mask: None,
            },
            EngineState::RunFinalPass2 { state } => {
                let b = &state.batches[state.batch_idx];
                ModelRequest {
                    request_id: req_id,
                    model_kind: ModelKind::Model2Pass2,
                    contract_key: ModelKind::Model2Pass2.contract_key().to_string(),
                    batch_size: b.pad_b,
                    seq_len: M2_WINDOW_NOTES,
                    feature_dim: b.pass2_dim,
                    global_tokens: None,
                    global_dim: None,
                    event_tokens: None,
                    event_dim: None,
                    x: Arc::new(b.x.clone()),
                    valid_mask: Arc::new(b.valid_mask.clone()),
                    x_global: None,
                    global_mask: None,
                    ev_feats: None,
                    ev_times: None,
                    ev_mask: None,
                }
            }
            _ => return Ok(()),
        };
        self.pending_request = Some(req);
        Ok(())
    }

    fn build_rerank_batch_tensors(
        &self,
        st: &RerankBatchState,
    ) -> ScoreResult<(Vec<f32>, Vec<f32>)> {
        let rerank_cfg = to_rerank_config(&self.runtime_config.rerank);
        let disp_refs: Vec<score_rhythm::DisputedGridRef<'_>> = self
            .cand_grids
            .iter()
            .zip(self.cand_kinds.iter())
            .map(|(g, k)| score_rhythm::DisputedGridRef {
                grid: g,
                hypothesis_kind: Some(k.as_str()),
            })
            .collect();
        let (windows, _) = if rerank_cfg.enable_disputed_windowing && self.cand_grids.len() >= 2 {
            select_disputed_note_windows(
                &self.work_notes,
                &self.work_pedals,
                &disp_refs,
                rerank_cfg.window_notes,
                rerank_cfg.max_windows,
                rerank_cfg.disputed_window_min_notes,
                rerank_cfg.disputed_window_weight,
            )
        } else {
            (
                select_representative_note_windows(
                    &self.work_notes,
                    &self.work_pedals,
                    rerank_cfg.window_notes,
                    rerank_cfg.max_windows,
                ),
                None,
            )
        };

        let wn = st.window_notes;
        let mut x_batch = Vec::with_capacity(st.pad_b * wn * M2_PASS1_DIM);
        let mut m_batch = Vec::with_capacity(st.pad_b * wn);
        let mut last_x: Option<Vec<f32>> = None;
        let mut last_m: Option<Vec<f32>> = None;

        for g in &self.cand_grids {
            for win in &windows {
                let n = win.notes.len().min(wn);
                let sub = &win.notes[..n];
                let ngi = extract_note_grid_inputs(sub, g);
                let nwf = encode_note_window_features(
                    sub,
                    &win.pedals,
                    &ngi.beat_positions,
                    &ngi.beat_in_bar,
                    &ngi.local_ibis,
                    &ngi.pulse_grouping_ids,
                    &ngi.quarters_per_beat,
                    &ngi.grid_confidence,
                    self.runtime_config.offset_semantics,
                    wn,
                )?;
                x_batch.extend_from_slice(&nwf.features.data);
                m_batch.extend_from_slice(&nwf.mask);
                last_x = Some(nwf.features.data);
                last_m = Some(nwf.mask);
            }
        }
        if let (Some(lx), Some(lm)) = (&last_x, &last_m) {
            for _ in st.total_b..st.pad_b {
                x_batch.extend_from_slice(lx);
                m_batch.extend_from_slice(lm);
            }
        }
        Ok((x_batch, m_batch))
    }

    /// Resolve the session's notation locks against THE measure timeline (`mmap`: the measure
    /// map in recording time, built exactly as the published `metadata.measure_map`).
    fn resolve_session_notation_locks(&self, mmap: &[MeasureMapEntry]) -> Vec<ResolvedNotationLock> {
        if self.session_config.notation_locks.is_empty() {
            return Vec::new();
        }
        resolve_notation_locks(mmap, &self.session_config.notation_locks)
    }

    /// The measure map in recording time, built the same way `finalize_grid_and_post` builds the
    /// published one (restored grid and notes, same layout metadata), for lock resolution before
    /// the final metadata exists. Empty when there are no notation locks.
    fn notation_lock_measure_map(
        &self,
        work_grid: &BeatGridV2,
        notes: &[QuantizedNote],
        pedal_lines: &[score_domain::events::PedalLine],
    ) -> Vec<MeasureMapEntry> {
        if self.session_config.notation_locks.is_empty() {
            return Vec::new();
        }
        let Ok(grid_v2) = work_grid.shift_time(self.trim_offset_sec) else {
            return Vec::new();
        };
        let mut shifted: Vec<QuantizedNote> = notes.to_vec();
        if self.trim_offset_sec != 0.0 {
            for qn in &mut shifted {
                if qn.onset_sec.is_finite() {
                    qn.onset_sec += self.trim_offset_sec;
                }
                if qn.offset_sec.is_finite() {
                    qn.offset_sec += self.trim_offset_sec;
                }
            }
        }
        let metre_segments = work_grid.measure_time_signatures();
        let metre_qpb: Vec<(i32, i32, f64)> = work_grid
            .metre_segments
            .iter()
            .map(|s| (s.start_bar, s.end_bar, s.quarters_per_beat))
            .collect();
        let bar_starts: Vec<f64> = work_grid
            .downbeat_indices
            .iter()
            .map(|&db| work_grid.beat_to_quarter(db as f64))
            .collect();
        let lmeta = LayoutMetadata {
            metre_segments: if metre_segments.is_empty() { None } else { Some(&metre_segments) },
            metre_qpb_segments: if metre_qpb.is_empty() { None } else { Some(&metre_qpb) },
            pickup_quarters: Some(work_grid.beat_to_quarter(work_grid.pickup_beats as f64)),
            bar_start_quarters: if bar_starts.is_empty() { None } else { Some(&bar_starts) },
        };
        build_measure_map(
            &shifted,
            pedal_lines,
            &GridInput::from_v2(&grid_v2),
            Some(&grid_v2),
            &lmeta,
        )
    }

    fn finish_empty_piece(&mut self) {
        let empty_grid = BeatGridV2::new(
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
            self.orig_locks.clone(),
            BTreeMap::new(),
        );
        let resolved_locks = self.resolve_session_notation_locks(&[]);
        let meta = ScoreMetadata {
            metre_segments: empty_grid.measure_time_signatures(),
            metre_qpb_segments: vec![(0, 1, 1.0)],
            pickup_quarters: 0.0,
            trim_offset_sec: 0.0,
            clef_locks: clef_lock_ranges(&resolved_locks),
            notation_locks: resolved_locks,
            ..ScoreMetadata::default()
        };
        let score = if self.session_config.mode == SessionMode::GridOnly {
            None
        } else {
            Some(Score {
                beat_grid: empty_grid.clone(),
                key_fifths: 0,
                key_mode: "major".to_string(),
                notes: Vec::new(),
                pedal_lines: Vec::new(),
                title: self.session_config.title.clone(),
                composer: self.session_config.composer.clone(),
                trim_offset_sec: 0.0,
            })
        };
        let xml_bytes = if self.session_config.engrave_musicxml {
            score.as_ref().and_then(|sc| {
                let grid_inp = GridInput::from_v2(&sc.beat_grid);
                let lmeta = LayoutMetadata {
                    metre_segments: Some(&meta.metre_segments),
                    metre_qpb_segments: Some(&meta.metre_qpb_segments),
                    pickup_quarters: Some(0.0),
                    bar_start_quarters: None,
                };
                engrave_score_to_musicxml_bytes(
                    &sc.notes,
                    &sc.pedal_lines,
                    sc.key_fifths,
                    &sc.key_mode,
                    Some(&sc.title),
                    Some(&sc.composer),
                    &grid_inp,
                    &lmeta,
                    Some(&sc.beat_grid),
                    &meta.to_engraving_metadata(),
                    &self.session_config.engraving_options,
                )
                .ok()
                .map(|o| o.xml_bytes)
            })
        } else {
            None
        };
        self.final_result = Some(PipelineResult {
            work_grid_v2: empty_grid.clone(),
            grid_v2: empty_grid,
            score,
            metadata: meta,
            work_notes: Vec::new(),
            work_pedals: Vec::new(),
            work_locks: self.orig_locks.clone(),
            trim_offset_sec: 0.0,
            m1_emissions: None,
            final_bm: None,
            cand_grids: Vec::new(),
            cand_kinds: Vec::new(),
            rerank_diagnostics: None,
            requested_topk_rerank: self.session_config.topk_rerank,
            effective_topk_rerank: 1,
            rerank_executed: false,
            rerank_method: "none".to_string(),
            musicxml_bytes: xml_bytes,
        });
        self.state = EngineState::Done;
        self.pending_request = None;
    }

    fn finish_empty_notes_with_grid(&mut self) -> ScoreResult<()> {
        let work_grid = self.work_grid_v2.clone().unwrap();
        let grid_v2 = work_grid.shift_time(self.trim_offset_sec)?;
        let metre_qpb_segments: Vec<(i32, i32, f64)> = work_grid
            .metre_segments
            .iter()
            .map(|s| (s.start_bar, s.end_bar, s.quarters_per_beat))
            .collect();
        let lock_mmap = self.notation_lock_measure_map(&work_grid, &[], &[]);
        let resolved_locks = self.resolve_session_notation_locks(&lock_mmap);
        // No notes to estimate from: the estimate is C major, key locks overlay it.
        let mut key_segments: Vec<(i32, i32, i32, String)> = Vec::new();
        let (mut open_kf, mut open_km) = (0i32, "major".to_string());
        if resolved_locks
            .iter()
            .any(|r| r.bars.is_some() && matches!(r.lock.kind, NotationLockKind::Key { .. }))
        {
            let segs = overlay_key_locks(
                vec![KeySegment {
                    start_bar: 0,
                    end_bar: 1,
                    fifths: 0,
                    mode: "major".to_string(),
                }],
                &resolved_locks,
            );
            if let Some(first) = segs.first() {
                open_kf = first.fifths;
                open_km = first.mode.clone();
            }
            key_segments = segs
                .into_iter()
                .map(|s| (s.start_bar as i32, s.end_bar as i32, s.fifths, s.mode))
                .collect();
        }
        let meta = ScoreMetadata {
            key_segments,
            model2_decoded: true,
            model2_two_pass: true,
            scale_probs: Some([0.0, 1.0, 0.0]),
            num_segments: work_grid.metre_segments.len(),
            metre_segments: grid_v2.measure_time_signatures(),
            metre_qpb_segments,
            pickup_quarters: grid_v2.beat_to_quarter(grid_v2.pickup_beats as f64),
            trim_offset_sec: self.trim_offset_sec,
            clef_locks: clef_lock_ranges(&resolved_locks),
            notation_locks: resolved_locks,
            // locks are reported against this map, so publish it (lock-free: stays empty)
            measure_map: lock_mmap,
            ..ScoreMetadata::default()
        };
        let score = Score {
            beat_grid: grid_v2.clone(),
            key_fifths: open_kf,
            key_mode: open_km,
            notes: Vec::new(),
            pedal_lines: Vec::new(),
            title: self.session_config.title.clone(),
            composer: self.session_config.composer.clone(),
            trim_offset_sec: self.trim_offset_sec,
        };
        let mut final_meta = meta;
        if let Some(ref bm) = self.bm_cache.get(&beat_sequence_key(&work_grid.beats_sec)) {
            let blc = build_beat_level_confidence(
                &grid_v2,
                &bm.octave_probs.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                bm.n_beats,
                3,
                None,
            );
            final_meta.beat_level_confidence = Some(blc);
        }
        let xml_bytes = if self.session_config.engrave_musicxml {
            let grid_inp = GridInput::from_v2(&score.beat_grid);
            let lmeta = LayoutMetadata {
                metre_segments: Some(&final_meta.metre_segments),
                metre_qpb_segments: Some(&final_meta.metre_qpb_segments),
                pickup_quarters: Some(final_meta.pickup_quarters),
                bar_start_quarters: None,
            };
            let out = engrave_score_to_musicxml_bytes(
                &score.notes,
                &score.pedal_lines,
                score.key_fifths,
                &score.key_mode,
                Some(&score.title),
                Some(&score.composer),
                &grid_inp,
                &lmeta,
                Some(&score.beat_grid),
                &final_meta.to_engraving_metadata(),
                &self.session_config.engraving_options,
            )
            .map_err(|e| ScoreError::InvalidArgument(e.to_string()))?;
            if let Some(rm) = out.updated_repeat_map {
                final_meta.repeat_map = Some(rm);
            }
            Some(out.xml_bytes)
        } else {
            None
        };
        self.final_result = Some(PipelineResult {
            work_grid_v2: work_grid,
            grid_v2,
            score: Some(score),
            metadata: final_meta,
            work_notes: Vec::new(),
            work_pedals: Vec::new(),
            work_locks: self.work_locks.clone(),
            trim_offset_sec: self.trim_offset_sec,
            m1_emissions: self.m1_emissions.clone(),
            final_bm: None,
            cand_grids: Vec::new(),
            cand_kinds: Vec::new(),
            rerank_diagnostics: None,
            requested_topk_rerank: self.session_config.topk_rerank,
            effective_topk_rerank: 1,
            rerank_executed: false,
            rerank_method: "none".to_string(),
            musicxml_bytes: xml_bytes,
        });
        self.state = EngineState::Done;
        self.pending_request = None;
        Ok(())
    }

    fn enter_after_model1(&mut self) -> ScoreResult<()> {
        if self.work_notes.is_empty()
            && self
                .m1_emissions
                .as_ref()
                .is_none_or(|e| e.total_frames == 0)
        {
            self.finish_empty_piece();
            return Ok(());
        }
        let em = self.m1_emissions.as_ref().ok_or_else(|| {
            ScoreError::InvalidArgument("M1 emissions missing before reconciliation".to_string())
        })?;
        let frame_horizon_sec = (em.total_frames as f64) * FRAME_HOP_SEC;
        let max_note_t = self
            .work_notes
            .iter()
            .map(|n| n.onset_sec.max(n.offset_sec))
            .fold(0.0_f64, f64::max);
        let max_ped_t = self
            .work_pedals
            .iter()
            .map(|p| p.offset_sec)
            .fold(0.0_f64, f64::max);
        let content_horizon_sec =
            max_note_t.max(max_ped_t) + self.session_config.tail_margin_sec.max(0.5);
        let trimmed_horizon_sec = frame_horizon_sec.max(content_horizon_sec);

        self.work_locks = if self.orig_locks.is_empty() {
            Vec::new()
        } else {
            shift_user_locks(
                &self.orig_locks,
                -self.trim_offset_sec,
                Some(trimmed_horizon_sec),
            )?
        };

        let has_tempo_scale = self
            .work_locks
            .iter()
            .any(|lk| lk.kind == LockKind::TempoScale);
        let ev_len = em.total_frames;
        let reconciler_cfg = to_reconciler_config(&self.runtime_config.reconciler);

        // Build ReconciliationContext ONCE per piece from post-blend 55-bin IBI (Astra C2).
        let mut ctx = if let Some(ref ibi55) = em.ibi_probs_55 {
            ReconciliationContext::from_emissions_55(
                &em.event_probs,
                ibi55,
                &em.phase_sc,
                &em.subframe,
                &em.subbeat_probs,
                &em.grouping_logits,
                &em.written_ts_logits,
                &em.ts_change_probs,
                em.total_frames,
                em.total_tokens,
                0.0,
                &self.work_notes,
                &self.work_locks,
                reconciler_cfg,
                self.runtime_config.model1.auto_slow_tail_prob_thresh,
            )
        } else {
            ReconciliationContext::identity(0.0, reconciler_cfg, 0.0)
        };

        let run_reconcile = |c: &ReconciliationContext| -> ScoreResult<(
            Option<BeatGridV2>,
            bool,
            Vec<BeatGridV2>,
            Vec<BeatGridV2>,
            Vec<String>,
        )> {
            let view_phys = emissions_view(em);
            let view = match &c.virtual_emissions {
                Some(ve) => ve.as_view(),
                None => view_phys,
            };
            let eff_notes = c.effective_notes(&self.work_notes);
            let eff_locks = c.effective_locks(&self.work_locks);

            let (t_ref, req_te) = if has_tempo_scale && view.n_frames >= 20 {
                (
                    Some(
                        reconcile_beats_semi_markov(&view, &[], &c.config, None)
                            .map_err(map_rhythm_err)?,
                    ),
                    true,
                )
            } else {
                (None, false)
            };

            let use_topk = self.session_config.topk_rerank > 1
                && (self.session_config.has_model2 || self.session_config.has_beat_metre);
            let (raw_grids, raw_kinds): (Vec<BeatGridV2>, Vec<String>) = if use_topk {
                let (hyps, _stats) = reconcile_beats_topk_with_stats_with_ref(
                    &view,
                    if eff_notes.is_empty() {
                        None
                    } else {
                        Some(eff_notes)
                    },
                    self.session_config.topk_rerank,
                    eff_locks,
                    &c.config,
                    None,
                    true,
                    t_ref.as_ref(),
                )
                .map_err(map_rhythm_err)?;
                hyps.into_iter().map(|h| (h.grid, h.kind)).unzip()
            } else {
                let g = reconcile_beats_semi_markov_with_ref(
                    &view,
                    eff_locks,
                    &c.config,
                    None,
                    t_ref.as_ref(),
                )
                .map_err(map_rhythm_err)?;
                (vec![g], vec!["primary".to_string()])
            };
            let prepped: Vec<BeatGridV2> = raw_grids
                .iter()
                .map(|g| {
                    prepend_opening_beats_for_notes(
                        g,
                        eff_notes,
                        eff_locks,
                        0.25,
                        0.15,
                        0.08,
                        8,
                        t_ref.as_ref(),
                        req_te,
                    )
                })
                .collect();
            Ok((t_ref, req_te, raw_grids, prepped, raw_kinds))
        };

        let orig_ctx = ctx.clone();
        let (t_ref_opt, req_te, raw_grids_virt, prepped_grids, raw_kinds) = if ctx.triggered {
            match run_reconcile(&ctx) {
                Ok(res) if res.3.first().is_some_and(|g| g.beats_sec.len() >= 4) => res,
                _ => {
                    ctx = ReconciliationContext::identity(0.0, reconciler_cfg, ctx.tail_prob_47_55);
                    run_reconcile(&ctx)?
                }
            }
        } else {
            run_reconcile(&ctx)?
        };
        let _ = ev_len;

        self.tempo_ref_grid = t_ref_opt.map(|rg| ctx.to_physical_grid(&rg, &[]));
        self.req_tempo_ev = req_te;
        let mut pre_sigs: Vec<PostBmGridSig> = raw_grids_virt
            .iter()
            .map(|g| post_bm_grid_sig(&ctx.to_physical_grid(g, &self.work_locks)))
            .collect();
        let mut phys_grids: Vec<BeatGridV2> = prepped_grids
            .into_iter()
            .map(|g| ctx.to_physical_grid(&g, &self.work_locks))
            .collect();
        let mut kinds = raw_kinds;
        let mut dn_sel_active = false;

        let beats_finite_mono = |g: &BeatGridV2| -> bool {
            g.beats_sec.len() >= 2
                && g.beats_sec.iter().all(|b| b.is_finite())
                && g.beats_sec.windows(2).all(|w| w[1] > w[0])
        };
        let record_dn_skip = |g: &mut BeatGridV2, ran: f64, mlp_ran: f64, dedup_skip: f64| {
            g.debug.insert("dn_selector_ran".to_string(), ran);
            g.debug.insert("dn_selector_mlp_ran".to_string(), mlp_ran);
            g.debug
                .insert("dn_selector_dedup_skip".to_string(), dedup_skip);
            g.debug.insert("dn_selector_winner".to_string(), 0.0);
            g.debug.insert("dn_selector_score_diff".to_string(), 0.0);
        };

        let use_topk = self.session_config.topk_rerank > 1
            && (self.session_config.has_model2 || self.session_config.has_beat_metre);
        if reconciler_cfg.enable_dn_level_selector && !phys_grids.is_empty() {
            let can_run_gate = !use_topk
                && !has_tempo_scale
                && self.session_config.has_beat_metre
                && em.total_frames >= 20
                && !self.work_notes.is_empty()
                && beats_finite_mono(&phys_grids[0]);
            if !can_run_gate {
                record_dn_skip(&mut phys_grids[0], 0.0, 0.0, 0.0);
            } else {
                let view_phys = emissions_view(em);
                let ambig_thresh = reconciler_cfg.dn_selector_ambig_thresh;
                let should_run_dn = if ambig_thresh > 0.0 {
                    compute_pre_ambiguity(&phys_grids[0], &view_phys, em.ibi_probs_55.as_deref())
                        >= ambig_thresh
                } else {
                    true
                };

                if should_run_dn {
                    // Retain `orig_ctx` independently of whether primary fell back to physical space
                    // (matching `dp_common.py:decode_primary_auto_slow` + `run_dp_half_rate_slow_55_grid`).
                    let dn_virt_opt = if orig_ctx.triggered {
                        let eff_notes_ctx = orig_ctx.effective_notes(&self.work_notes);
                        let eff_locks_ctx = orig_ctx.effective_locks(&self.work_locks);
                        let mut cfg_dn_ctx = orig_ctx.config;
                        cfg_dn_ctx.duration_normalize = true;
                        let view_ctx = match &orig_ctx.virtual_emissions {
                            Some(ve) => ve.as_view(),
                            None => view_phys,
                        };
                        reconcile_beats_semi_markov_with_ref(
                            &view_ctx,
                            eff_locks_ctx,
                            &cfg_dn_ctx,
                            None,
                            None,
                        )
                        .ok()
                        .and_then(|raw_dn| {
                            let prep_dn = prepend_opening_beats_for_notes(
                                &raw_dn,
                                eff_notes_ctx,
                                eff_locks_ctx,
                                0.25,
                                0.15,
                                0.08,
                                8,
                                None,
                                false,
                            );
                            if prep_dn.beats_sec.len() < 4 {
                                return None;
                            }
                            let raw_phys = orig_ctx.to_physical_grid(&raw_dn, &self.work_locks);
                            let prep_phys = orig_ctx.to_physical_grid(&prep_dn, &self.work_locks);
                            if beats_finite_mono(&prep_phys) {
                                Some((raw_phys, prep_phys))
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };
                    let dn_pair_opt = dn_virt_opt.or_else(|| {
                        let mut cfg_dn_phys = reconciler_cfg;
                        cfg_dn_phys.duration_normalize = true;
                        reconcile_beats_semi_markov_with_ref(
                            &view_phys,
                            &self.work_locks,
                            &cfg_dn_phys,
                            None,
                            None,
                        )
                        .ok()
                        .and_then(|raw_dn| {
                            let prep_dn = prepend_opening_beats_for_notes(
                                &raw_dn,
                                &self.work_notes,
                                &self.work_locks,
                                0.25,
                                0.15,
                                0.08,
                                8,
                                None,
                                false,
                            );
                            if beats_finite_mono(&prep_dn) {
                                Some((raw_dn, prep_dn))
                            } else {
                                None
                            }
                        })
                    });

                    if let Some((raw_dn_phys, prep_dn_phys)) = dn_pair_opt {
                        let locks_ok = self.work_locks.is_empty() || {
                            let ibi_f64: Vec<f64> = em.ibi_probs.iter().map(|&v| v as f64).collect();
                            respects_user_locks(
                                &prep_dn_phys,
                                &self.work_locks,
                                Some(&ibi_f64),
                                em.total_frames,
                                None,
                                false,
                            )
                        };
                        if locks_ok {
                            let dedup_same = grids_near_identical(&phys_grids[0], &prep_dn_phys)
                                || beat_sequence_key(&phys_grids[0].beats_sec)
                                    == beat_sequence_key(&prep_dn_phys.beats_sec);
                            if dedup_same {
                                record_dn_skip(&mut phys_grids[0], 1.0, 0.0, 1.0);
                            } else {
                                pre_sigs.push(post_bm_grid_sig(&raw_dn_phys));
                                phys_grids.push(prep_dn_phys);
                                kinds.push("dn_true".to_string());
                                dn_sel_active = true;
                            }
                        } else {
                            record_dn_skip(&mut phys_grids[0], 0.0, 0.0, 0.0);
                        }
                    } else {
                        record_dn_skip(&mut phys_grids[0], 0.0, 0.0, 0.0);
                    }
                } else {
                    record_dn_skip(&mut phys_grids[0], 0.0, 0.0, 0.0);
                }
            }
        }

        self.dn_selector_active = dn_sel_active;
        self.cand_grids = phys_grids;
        self.cand_kinds = kinds;
        self.reconcile_ctx = Some(ctx);

        if self.session_config.has_beat_metre {
            let collect_bm_scores = self.cand_grids.len() > 1 && !self.dn_selector_active;
            let bm_scores = if collect_bm_scores {
                Some(Vec::with_capacity(self.cand_grids.len()))
            } else {
                None
            };
            self.advance_bm_candidate_loop(0, pre_sigs, bm_scores)?;
        } else {
            self.after_beat_metre(pre_sigs, None)?;
        }
        Ok(())
    }

    fn plan_bm_run(&self, beats_sec: &[f64], use_m1: bool) -> ScoreResult<BmCandidateRun> {
        let em = if use_m1 {
            self.m1_emissions.as_ref()
        } else {
            None
        };
        let m1_sum = em.map(|e| M1SummaryInput {
            event_probs: Some((&e.event_probs, e.total_frames, NUM_EVENT_CLASSES)),
            grouping_logits: Some((&e.grouping_logits, e.total_tokens, NUM_PULSE_GROUPINGS)),
            written_ts_logits: Some((
                &e.written_ts_logits,
                e.total_tokens,
                e.num_written_ts_classes,
            )),
            subbeat_probs: Some(&e.subbeat_probs),
            ibi_probs: Some((&e.ibi_probs, e.total_frames, NUM_IBI_BINS)),
            ts_change_probs: Some(&e.ts_change_probs),
            timeline_origin_sec: e.timeline_origin_sec,
        });
        let feat_dim = self.runtime_config.feature_schema.beat_metre_feature_dim;
        let feats = if feat_dim == BM_FEATURE_DIM_RICH_138 {
            extract_bm_rich_138(
                &self.work_notes,
                &self.work_pedals,
                beats_sec,
                m1_sum.as_ref(),
                0,
                Some(beats_sec.len()),
            )?
        } else {
            extract_beat_sync_features(
                &self.work_notes,
                &self.work_pedals,
                beats_sec,
                m1_sum.as_ref(),
                feat_dim,
                0,
            )?
        };
        let max_beats = self
            .runtime_config
            .models
            .get("beat_metre_transformer")
            .and_then(|c| {
                c.input_shapes
                    .get("x")
                    .or_else(|| c.input_shapes.get("x_beats"))
            })
            .and_then(|s| s.get(1))
            .copied()
            .unwrap_or(score_domain::vocabulary::BM_MAX_BEATS);
        let plan = plan_beat_metre_windows(
            &feats,
            max_beats,
            feat_dim,
            self.session_config.beat_metre_batch_size,
        )?;
        Ok(BmCandidateRun {
            plan,
            batch_idx: 0,
            db_windows: Vec::new(),
            grp_windows: Vec::new(),
            wts_windows: Vec::new(),
            oct_windows: Vec::new(),
            phase_windows: None,
            target_key: beat_sequence_key(beats_sec),
            beats_sec: beats_sec.to_vec(),
            is_nom1_pass: !use_m1,
            saved_full: None,
        })
    }

    fn ingest_bm_batch(
        run: &mut BmCandidateRun,
        pad_b: usize,
        downbeat_logits: &[f32],
        grouping_logits: &[f32],
        written_ts_logits: &[f32],
        octave_logits: &[f32],
        phase_logits: Option<&[f32]>,
        require_phase: bool,
    ) -> ScoreResult<()> {
        let batch = &run.plan.batches[run.batch_idx];
        let real_n = batch.real_n;
        let mb = batch.max_beats;
        check_exact_len("bm downbeat_logits", downbeat_logits.len(), pad_b * mb)?;
        check_exact_len(
            "bm grouping_logits",
            grouping_logits.len(),
            pad_b * mb * NUM_PULSE_GROUPINGS,
        )?;
        check_exact_len(
            "bm written_ts_logits",
            written_ts_logits.len(),
            pad_b * mb * NUM_WRITTEN_TS,
        )?;
        check_exact_len("bm octave_logits", octave_logits.len(), pad_b * mb * 3)?;
        if require_phase && phase_logits.is_none() {
            return Err(ScoreError::InvalidArgument(
                "BeatMetre output missing required 'phase_logits'".to_string(),
            ));
        }
        if !require_phase && run.batch_idx > 0 && run.phase_windows.is_some() != phase_logits.is_some() {
            return Err(ScoreError::InvalidArgument(
                "BeatMetre batch mismatch: inconsistent 'phase_logits' presence across batches".to_string(),
            ));
        }
        if let Some(pl) = phase_logits {
            check_exact_len("bm phase_logits", pl.len(), pad_b * mb * BM_NUM_PHASE_CLASSES)?;
            let pw = run.phase_windows.get_or_insert_with(Vec::new);
            for i in 0..real_n {
                pw.push(
                    pl[i * mb * BM_NUM_PHASE_CLASSES..(i + 1) * mb * BM_NUM_PHASE_CLASSES]
                        .iter()
                        .map(|&v| v as f64)
                        .collect(),
                );
            }
        }

        for i in 0..real_n {
            run.db_windows.push(
                downbeat_logits[i * mb..(i + 1) * mb]
                    .iter()
                    .map(|&v| v as f64)
                    .collect(),
            );
            run.grp_windows.push(
                grouping_logits[i * mb * NUM_PULSE_GROUPINGS..(i + 1) * mb * NUM_PULSE_GROUPINGS]
                    .iter()
                    .map(|&v| v as f64)
                    .collect(),
            );
            run.wts_windows.push(
                written_ts_logits[i * mb * NUM_WRITTEN_TS..(i + 1) * mb * NUM_WRITTEN_TS]
                    .iter()
                    .map(|&v| v as f64)
                    .collect(),
            );
            run.oct_windows.push(
                octave_logits[i * mb * 3..(i + 1) * mb * 3]
                    .iter()
                    .map(|&v| v as f64)
                    .collect(),
            );
        }
        run.batch_idx += 1;
        Ok(())
    }

    fn finalize_bm_run(run: &BmCandidateRun) -> ScoreResult<BeatMetreOutputsOwned> {
        let db_refs: Vec<&[f64]> = run.db_windows.iter().map(Vec::as_slice).collect();
        let grp_refs: Vec<&[f64]> = run.grp_windows.iter().map(Vec::as_slice).collect();
        let wts_refs: Vec<&[f64]> = run.wts_windows.iter().map(Vec::as_slice).collect();
        let oct_refs: Vec<&[f64]> = run.oct_windows.iter().map(Vec::as_slice).collect();
        let ph_refs: Option<Vec<&[f64]>> = run
            .phase_windows
            .as_ref()
            .map(|pw| pw.iter().map(Vec::as_slice).collect());
        let stitched = stitch_beat_metre_predictions_with_phase(
            run.plan.n_beats,
            run.plan.max_beats,
            &run.plan.starts,
            &db_refs,
            &grp_refs,
            &wts_refs,
            &oct_refs,
            ph_refs.as_deref(),
        )?;
        Ok(bm_outputs_from_stitched(&stitched))
    }

    fn advance_bm_candidate_loop(
        &mut self,
        mut cand_idx: usize,
        pre_sigs: Vec<PostBmGridSig>,
        bm_scores: Option<Vec<f64>>,
    ) -> ScoreResult<()> {
        let defer_nom1 = self.dn_selector_active && self.cand_grids.len() == 2;
        while cand_idx < self.cand_grids.len() {
            let beats = &self.cand_grids[cand_idx].beats_sec;
            let bkey = beat_sequence_key(beats);
            let already_cached = if defer_nom1 {
                self.bm_full_cache.contains_key(&bkey)
            } else {
                self.bm_cache.contains_key(&bkey)
            };
            if already_cached {
                cand_idx += 1;
                continue;
            }
            if beats.is_empty() {
                let empty = stitch_beat_metre_predictions(
                    0,
                    score_domain::vocabulary::BM_MAX_BEATS,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                )?;
                let empty_bm = bm_outputs_from_stitched(&empty);
                self.bm_cache.insert(bkey, empty_bm.clone());
                self.bm_full_cache.insert(bkey, empty_bm);
                cand_idx += 1;
                continue;
            }
            let run = self.plan_bm_run(beats, true)?;
            if run.plan.batches.is_empty() {
                let empty_bm = Self::finalize_bm_run(&run)?;
                self.bm_cache.insert(bkey, empty_bm.clone());
                self.bm_full_cache.insert(bkey, empty_bm);
                cand_idx += 1;
                continue;
            }
            self.state = EngineState::RunBeatMetreForCandidates {
                cand_idx,
                pre_sigs,
                bm_scores,
                active: Some(run),
            };
            self.prepare_next_request()?;
            return Ok(());
        }

        // All candidate grids now have cached BeatMetre predictions.
        let refiner_cfg = to_bm_refiner_config(
            &self.runtime_config.beat_metre_refiner,
            &self.runtime_config.beat_metre,
        );
        let em = self.m1_emissions.as_ref().unwrap();
        let ts_change_f64: Vec<f64> = em.ts_change_probs.iter().map(|&v| v as f64).collect();
        let wts_f64: Vec<f64> = em.written_ts_logits.iter().map(|&v| v as f64).collect();
        let m1_ref = M1RefinerInputs {
            ts_change_probs: Some(&ts_change_f64),
            n_event_frames: Some(em.total_frames),
            written_ts_logits: Some((&wts_f64, em.total_tokens, em.num_written_ts_classes)),
            timeline_origin_sec: 0.0,
        };

        if self.dn_selector_active && self.cand_grids.len() == 2 {
            let key0 = beat_sequence_key(&self.cand_grids[0].beats_sec);
            let key1 = beat_sequence_key(&self.cand_grids[1].beats_sec);
            // Selector consumes the un-blended full M1-conditioned BM predictions (matching
            // Python `dp_sym_bm` training / golden parity), NEVER shifted by downbeat_logit_bias.
            // Lazy `nom1` runs only on the selected winner (and on candidate 0 only if fallback occurs).
            let bm0_sel = self.bm_full_cache.get(&key0).ok_or_else(|| {
                ScoreError::InvalidArgument(
                    "missing bm_full_cache entry for candidate 0".to_string(),
                )
            })?;
            let bm1_sel = self.bm_full_cache.get(&key1).ok_or_else(|| {
                ScoreError::InvalidArgument(
                    "missing bm_full_cache entry for candidate 1".to_string(),
                )
            })?;
            let to_f64_bufs = |bm: &BeatMetreOutputsOwned| {
                (
                    bm.n_beats,
                    bm.downbeat_logits.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.downbeat_probs.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.grouping_logits.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.grouping_probs.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.written_ts_logits.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.written_ts_probs.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.octave_logits.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.octave_probs.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    bm.phase_logits.as_ref().map(|v| v.iter().map(|&x| x as f64).collect::<Vec<_>>()),
                    bm.phase_probs.as_ref().map(|v| v.iter().map(|&x| x as f64).collect::<Vec<_>>()),
                )
            };
            let b0_sel = to_f64_bufs(bm0_sel);
            let b1_sel = to_f64_bufs(bm1_sel);
            let view0_sel = BeatMetrePredsView {
                n_beats: b0_sel.0,
                downbeat_logits: Some(&b0_sel.1),
                downbeat_probs: Some(&b0_sel.2),
                grouping_logits: Some((&b0_sel.3, NUM_PULSE_GROUPINGS)),
                grouping_probs: Some((&b0_sel.4, NUM_PULSE_GROUPINGS)),
                written_ts_logits: Some((&b0_sel.5, NUM_WRITTEN_TS)),
                written_ts_probs: Some((&b0_sel.6, NUM_WRITTEN_TS)),
                octave_logits: Some((&b0_sel.7, 3)),
                octave_probs: Some((&b0_sel.8, 3)),
                phase_logits: b0_sel.9.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
                phase_probs: b0_sel.10.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
            };
            let view1_sel = BeatMetrePredsView {
                n_beats: b1_sel.0,
                downbeat_logits: Some(&b1_sel.1),
                downbeat_probs: Some(&b1_sel.2),
                grouping_logits: Some((&b1_sel.3, NUM_PULSE_GROUPINGS)),
                grouping_probs: Some((&b1_sel.4, NUM_PULSE_GROUPINGS)),
                written_ts_logits: Some((&b1_sel.5, NUM_WRITTEN_TS)),
                written_ts_probs: Some((&b1_sel.6, NUM_WRITTEN_TS)),
                octave_logits: Some((&b1_sel.7, 3)),
                octave_probs: Some((&b1_sel.8, 3)),
                phase_logits: b1_sel.9.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
                phase_probs: b1_sel.10.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
            };
            let view_phys = emissions_view(em);
            let mut cfg_dn = to_reconciler_config(&self.runtime_config.reconciler);
            cfg_dn.duration_normalize = true;
            let (win_idx, sel_ran, sel_mlp_ran, sel_dedup, sel_err, sel_diff, sel_sc_p, sel_sc_d) = {
                let cands = [
                    LevelCandidateInput {
                        grid: &self.cand_grids[0],
                        bm_preds: Some(&view0_sel),
                        is_primary: true,
                        is_dn_true: false,
                    },
                    LevelCandidateInput {
                        grid: &self.cand_grids[1],
                        bm_preds: Some(&view1_sel),
                        is_primary: false,
                        is_dn_true: true,
                    },
                ];
                match select_best_level_candidate(
                    &self.work_notes,
                    &self.work_pedals,
                    &view_phys,
                    em.ibi_probs_55.as_deref(),
                    &cands,
                    0,
                    &cfg_dn,
                ) {
                    Ok(decision) => {
                        let wi = if decision.dedup_same {
                            0
                        } else {
                            decision.winner_idx.min(1)
                        };
                        let mlp_ran = if decision.dedup_same { 0.0 } else { 1.0 };
                        let dedup = if decision.dedup_same { 1.0 } else { 0.0 };
                        (
                            wi,
                            1.0,
                            mlp_ran,
                            dedup,
                            0.0,
                            decision.score_diff,
                            Some(decision.score_primary),
                            Some(decision.score_best_alt),
                        )
                    }
                    Err(_) => (0, 1.0, 0.0, 0.0, 1.0, 0.0, None, None),
                }
            };

            return self.finish_dn_selector(DnSelectorState {
                win_idx,
                sel_ran,
                sel_mlp_ran,
                sel_dedup,
                sel_err,
                sel_diff,
                sel_sc_p,
                sel_sc_d,
            });
        }

        let mut refined_grids = Vec::with_capacity(self.cand_grids.len());
        let mut out_bm_scores = bm_scores;

        for (g, hyp) in self.cand_grids.iter().zip(self.cand_kinds.iter()) {
            let bkey = beat_sequence_key(&g.beats_sec);
            let bm = self.bm_cache.get(&bkey).ok_or_else(|| {
                ScoreError::InvalidArgument(
                    "missing bm_cache entry for candidate grid".to_string(),
                )
            })?;
            let n_b = bm.n_beats;
            let db_l: Vec<f64> = bm.downbeat_logits.iter().map(|&v| v as f64).collect();
            let db_p: Vec<f64> = bm.downbeat_probs.iter().map(|&v| v as f64).collect();
            let grp_l: Vec<f64> = bm.grouping_logits.iter().map(|&v| v as f64).collect();
            let grp_p: Vec<f64> = bm.grouping_probs.iter().map(|&v| v as f64).collect();
            let wts_l: Vec<f64> = bm.written_ts_logits.iter().map(|&v| v as f64).collect();
            let wts_p: Vec<f64> = bm.written_ts_probs.iter().map(|&v| v as f64).collect();
            let oct_l: Vec<f64> = bm.octave_logits.iter().map(|&v| v as f64).collect();
            let oct_p: Vec<f64> = bm.octave_probs.iter().map(|&v| v as f64).collect();
            let ph_l: Option<Vec<f64>> = bm
                .phase_logits
                .as_ref()
                .map(|v| v.iter().map(|&x| x as f64).collect());
            let ph_p: Option<Vec<f64>> = bm
                .phase_probs
                .as_ref()
                .map(|v| v.iter().map(|&x| x as f64).collect());
            let view = BeatMetrePredsView {
                n_beats: n_b,
                downbeat_logits: Some(&db_l),
                downbeat_probs: Some(&db_p),
                grouping_logits: Some((&grp_l, NUM_PULSE_GROUPINGS)),
                grouping_probs: Some((&grp_p, NUM_PULSE_GROUPINGS)),
                written_ts_logits: Some((&wts_l, NUM_WRITTEN_TS)),
                written_ts_probs: Some((&wts_p, NUM_WRITTEN_TS)),
                octave_logits: Some((&oct_l, 3)),
                octave_probs: Some((&oct_p, 3)),
                phase_logits: ph_l.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
                phase_probs: ph_p.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
            };
            let mut eff_refiner_cfg = refiner_cfg;
            if view.phase_logits.is_some() || view.phase_probs.is_some() {
                eff_refiner_cfg.downbeat_logit_bias = 0.0;
            }

            let mut g_ref =
                if hyp.starts_with("written_ts_") || hyp.starts_with("grouping_") {
                    g.clone()
                } else {
                    let mut gr = refine_grid_with_beat_metre(
                        g,
                        &view,
                        &m1_ref,
                        &self.work_locks,
                        &eff_refiner_cfg,
                        Some(&self.work_notes),
                        None,
                    )
                    .map_err(map_rhythm_err)?;
                    gr.debug
                        .insert("dp_score".to_string(), g.debug.get("dp_score").copied().unwrap_or(0.0));
                    if let Some(&dpb) = g.debug.get("dp_score_per_beat") {
                        gr.debug.insert("dp_score_per_beat".to_string(), dpb);
                    }
                    gr
                };
            if let Some(ref mut scs) = out_bm_scores {
                scs.push(score_candidate_grid_with_beat_metre(
                    &g_ref, &view, 1.0, 0.35, 0.50, 0.35,
                ));
            }
            let _ = &mut g_ref;
            refined_grids.push(g_ref);
        }
        self.cand_grids = refined_grids;
        self.after_beat_metre(pre_sigs, out_bm_scores)
    }

    fn finish_dn_selector(&mut self, mut dn_state: DnSelectorState) -> ScoreResult<()> {
        let w_nom1 = self.runtime_config.beat_metre.nom1_blend_weight;
        let win_key = beat_sequence_key(&self.cand_grids[dn_state.win_idx].beats_sec);
        if w_nom1 > 0.0 && !self.bm_cache.contains_key(&win_key) {
            let beats = self.cand_grids[dn_state.win_idx].beats_sec.clone();
            let saved_full = self.bm_full_cache.get(&win_key).cloned().ok_or_else(|| {
                ScoreError::InvalidArgument(format!(
                    "missing bm_full_cache entry for dn_selector winner {}",
                    dn_state.win_idx
                ))
            })?;
            let mut next_run = self.plan_bm_run(&beats, false)?;
            next_run.target_key = win_key;
            next_run.is_nom1_pass = true;
            next_run.saved_full = Some(saved_full);
            if next_run.plan.batches.is_empty() {
                let nom1_out = Self::finalize_bm_run(&next_run)?;
                let blended =
                    blend_bm_weighted(next_run.saved_full.as_ref().unwrap(), &nom1_out, w_nom1)?;
                self.bm_cache.insert(win_key, blended);
            } else {
                self.state = EngineState::RunDnSelectorNom1 {
                    dn_state,
                    active: next_run,
                };
                self.prepare_next_request()?;
                return Ok(());
            }
        }

        let refiner_cfg = to_bm_refiner_config(
            &self.runtime_config.beat_metre_refiner,
            &self.runtime_config.beat_metre,
        );
        let em = self.m1_emissions.as_ref().unwrap();
        let ts_change_f64: Vec<f64> = em.ts_change_probs.iter().map(|&v| v as f64).collect();
        let wts_f64: Vec<f64> = em.written_ts_logits.iter().map(|&v| v as f64).collect();
        let m1_ref = M1RefinerInputs {
            ts_change_probs: Some(&ts_change_f64),
            n_event_frames: Some(em.total_frames),
            written_ts_logits: Some((&wts_f64, em.total_tokens, em.num_written_ts_classes)),
            timeline_origin_sec: 0.0,
        };

        let bm_win = self.bm_cache.get(&win_key).ok_or_else(|| {
            ScoreError::InvalidArgument(format!(
                "missing bm_cache entry for dn_selector winner {}",
                dn_state.win_idx
            ))
        })?;
        let db_l: Vec<f64> = bm_win.downbeat_logits.iter().map(|&v| v as f64).collect();
        let db_p: Vec<f64> = bm_win.downbeat_probs.iter().map(|&v| v as f64).collect();
        let grp_l: Vec<f64> = bm_win.grouping_logits.iter().map(|&v| v as f64).collect();
        let grp_p: Vec<f64> = bm_win.grouping_probs.iter().map(|&v| v as f64).collect();
        let wts_l: Vec<f64> = bm_win.written_ts_logits.iter().map(|&v| v as f64).collect();
        let wts_p: Vec<f64> = bm_win.written_ts_probs.iter().map(|&v| v as f64).collect();
        let oct_l: Vec<f64> = bm_win.octave_logits.iter().map(|&v| v as f64).collect();
        let oct_p: Vec<f64> = bm_win.octave_probs.iter().map(|&v| v as f64).collect();
        let ph_l: Option<Vec<f64>> = bm_win
            .phase_logits
            .as_ref()
            .map(|v| v.iter().map(|&x| x as f64).collect());
        let ph_p: Option<Vec<f64>> = bm_win
            .phase_probs
            .as_ref()
            .map(|v| v.iter().map(|&x| x as f64).collect());
        let view_ref = BeatMetrePredsView {
            n_beats: bm_win.n_beats,
            downbeat_logits: Some(&db_l),
            downbeat_probs: Some(&db_p),
            grouping_logits: Some((&grp_l, NUM_PULSE_GROUPINGS)),
            grouping_probs: Some((&grp_p, NUM_PULSE_GROUPINGS)),
            written_ts_logits: Some((&wts_l, NUM_WRITTEN_TS)),
            written_ts_probs: Some((&wts_p, NUM_WRITTEN_TS)),
            octave_logits: Some((&oct_l, 3)),
            octave_probs: Some((&oct_p, 3)),
            phase_logits: ph_l.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
            phase_probs: ph_p.as_deref().map(|s| (s, BM_NUM_PHASE_CLASSES)),
        };
        let mut eff_refiner_cfg = refiner_cfg;
        if view_ref.phase_logits.is_some() || view_ref.phase_probs.is_some() {
            eff_refiner_cfg.downbeat_logit_bias = 0.0;
        }

        let cand_res = refine_grid_with_beat_metre(
            &self.cand_grids[dn_state.win_idx],
            &view_ref,
            &m1_ref,
            &self.work_locks,
            &eff_refiner_cfg,
            Some(&self.work_notes),
            None,
        )
        .map_err(map_rhythm_err);

        let mut g_ref = if dn_state.win_idx == 1 {
            let locks_ok = cand_res.as_ref().is_ok_and(|gr| {
                self.work_locks.is_empty() || {
                    let ibi_f64: Vec<f64> = em.ibi_probs.iter().map(|&v| v as f64).collect();
                    respects_user_locks(
                        gr,
                        &self.work_locks,
                        Some(&ibi_f64),
                        em.total_frames,
                        self.tempo_ref_grid.as_ref(),
                        self.req_tempo_ev,
                    )
                }
            });
            match cand_res {
                Ok(gr) if locks_ok => gr,
                _ => {
                    dn_state.win_idx = 0;
                    dn_state.sel_err = 1.0;
                    return self.finish_dn_selector(dn_state);
                }
            }
        } else {
            cand_res?
        };

        let win_idx = dn_state.win_idx;
        let win_grid = &self.cand_grids[win_idx];
        let win_kind = self.cand_kinds[win_idx].clone();
        g_ref.debug.insert(
            "dp_score".to_string(),
            win_grid.debug.get("dp_score").copied().unwrap_or(0.0),
        );
        if let Some(&dpb) = win_grid.debug.get("dp_score_per_beat") {
            g_ref.debug.insert("dp_score_per_beat".to_string(), dpb);
        }
        g_ref
            .debug
            .insert("dn_selector_ran".to_string(), dn_state.sel_ran);
        g_ref
            .debug
            .insert("dn_selector_mlp_ran".to_string(), dn_state.sel_mlp_ran);
        g_ref
            .debug
            .insert("dn_selector_dedup_skip".to_string(), dn_state.sel_dedup);
        g_ref
            .debug
            .insert("dn_selector_winner".to_string(), win_idx as f64);
        g_ref
            .debug
            .insert("dn_selector_score_diff".to_string(), dn_state.sel_diff);
        if dn_state.sel_err > 0.0 {
            g_ref
                .debug
                .insert("dn_selector_error".to_string(), dn_state.sel_err);
        }
        if let Some(sp) = dn_state.sel_sc_p {
            g_ref
                .debug
                .insert("dn_selector_score_primary".to_string(), sp);
        }
        if let Some(sd) = dn_state.sel_sc_d {
            g_ref
                .debug
                .insert("dn_selector_score_dn_true".to_string(), sd);
        }

        // Preserve top-K=1 / rerank_executed=false contract so `validate_oof_production_grid_cache(expected_topk_rerank=1)` passes.
        self.cand_grids = vec![g_ref.clone()];
        self.cand_kinds = vec![win_kind];
        self.work_grid_v2 = Some(g_ref);
        self.rerank_executed = false;
        self.rerank_method = "none".to_string();
        self.effective_topk_rerank = 1;
        self.dn_selector_active = false;
        self.after_rerank()
    }

    #[cfg(test)]
    pub(crate) fn test_pending_bm_cand_idx(&self) -> Option<usize> {
        match &self.state {
            EngineState::RunBeatMetreForCandidates { cand_idx, .. } => Some(*cand_idx),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_inject_dn_fallback_downbeat_lock(&mut self) -> Option<(f64, usize, usize)> {
        if self.cand_grids.len() != 2 {
            return None;
        }
        let b0 = &self.cand_grids[0].beats_sec;
        let b1 = &self.cand_grids[1].beats_sec;
        let t = b0
            .iter()
            .copied()
            .find(|&t0| b1.iter().all(|&t1| (t0 - t1).abs() > 0.055))?;
        self.work_locks.push(UserOverrideLock {
            kind: score_domain::locks::LockKind::Downbeat,
            time_sec: t,
            end_time_sec: None,
            value: score_domain::locks::LockValue::None,
        });
        Some((t, b0.len(), b1.len()))
    }

    fn after_beat_metre(
        &mut self,
        pre_sigs: Vec<PostBmGridSig>,
        mut bm_scores: Option<Vec<f64>>,
    ) -> ScoreResult<()> {
        if self.cand_grids.len() > 1 {
            let reconciler_cfg = to_reconciler_config(&self.runtime_config.reconciler);
            let em = self.m1_emissions.as_ref().unwrap();
            let view_phys = emissions_view(em);
            let ctx = self.reconcile_ctx.as_ref();
            for (ci, g_cand) in self.cand_grids.iter_mut().enumerate() {
                if post_bm_grid_sig(g_cand) != pre_sigs[ci]
                    || !g_cand.debug.contains_key("comparable_dp_score")
                {
                    let (comp_tot, comp_pb) = if let Some(c) = ctx.filter(|c| c.triggered) {
                        let g_v = c.to_virtual_grid(g_cand);
                        let ve = c.virtual_emissions.as_ref().unwrap().as_view();
                        score_beatgrid_under_emissions(&g_v, &ve, &c.config, None)
                            .map_err(map_rhythm_err)?
                    } else {
                        score_beatgrid_under_emissions(g_cand, &view_phys, &reconciler_cfg, None)
                            .map_err(map_rhythm_err)?
                    };
                    g_cand.debug.insert("comparable_dp_score".to_string(), comp_tot);
                    g_cand
                        .debug
                        .insert("comparable_dp_score_per_beat".to_string(), comp_pb);
                }
            }

            let mut dedup_grids: Vec<BeatGridV2> = Vec::with_capacity(self.cand_grids.len());
            let mut dedup_kinds: Vec<String> = Vec::with_capacity(self.cand_grids.len());
            let mut dedup_bm: Option<Vec<f64>> = bm_scores.as_ref().map(|_| Vec::new());
            let mut seen_post: HashMap<PostBmGridSig, usize> = HashMap::new();

            let old_grids = std::mem::take(&mut self.cand_grids);
            let old_kinds = std::mem::take(&mut self.cand_kinds);
            for (ci, (g_cand, k_cand)) in old_grids.into_iter().zip(old_kinds.into_iter()).enumerate() {
                let sig = post_bm_grid_sig(&g_cand);
                let bm_v = bm_scores.as_ref().map(|v| v[ci]).unwrap_or(0.0);
                if let Some(&prev_pos) = seen_post.get(&sig) {
                    let prev_bm = dedup_bm.as_ref().map(|v| v[prev_pos]).unwrap_or(0.0);
                    let cur_dp = g_cand
                        .debug
                        .get("comparable_dp_score_per_beat")
                        .copied()
                        .or_else(|| g_cand.debug.get("dp_score_per_beat").copied())
                        .unwrap_or(-1e9);
                    let prev_dp = dedup_grids[prev_pos]
                        .debug
                        .get("comparable_dp_score_per_beat")
                        .copied()
                        .or_else(|| dedup_grids[prev_pos].debug.get("dp_score_per_beat").copied())
                        .unwrap_or(-1e9);
                    if (cur_dp + bm_v) > (prev_dp + prev_bm) + 1e-6 {
                        dedup_grids[prev_pos] = g_cand;
                        dedup_kinds[prev_pos] = k_cand;
                        if let Some(ref mut db) = dedup_bm {
                            db[prev_pos] = bm_v;
                        }
                    }
                } else {
                    let pos = dedup_grids.len();
                    seen_post.insert(sig, pos);
                    dedup_grids.push(g_cand);
                    dedup_kinds.push(k_cand);
                    if let Some(ref mut db) = dedup_bm {
                        db.push(bm_v);
                    }
                }
            }
            self.cand_grids = dedup_grids;
            self.cand_kinds = dedup_kinds;
            bm_scores = dedup_bm;
        }

        if self.cand_grids.len() > 1 && self.session_config.has_model2 && !self.work_notes.is_empty() {
            let rerank_cfg = to_rerank_config(&self.runtime_config.rerank);
            let disp_refs: Vec<score_rhythm::DisputedGridRef<'_>> = self
                .cand_grids
                .iter()
                .zip(self.cand_kinds.iter())
                .map(|(g, k)| score_rhythm::DisputedGridRef {
                    grid: g,
                    hypothesis_kind: Some(k.as_str()),
                })
                .collect();
            let (windows, window_weights) = if rerank_cfg.enable_disputed_windowing {
                select_disputed_note_windows(
                    &self.work_notes,
                    &self.work_pedals,
                    &disp_refs,
                    rerank_cfg.window_notes,
                    rerank_cfg.max_windows,
                    rerank_cfg.disputed_window_min_notes,
                    rerank_cfg.disputed_window_weight,
                )
            } else {
                (
                    select_representative_note_windows(
                        &self.work_notes,
                        &self.work_pedals,
                        rerank_cfg.window_notes,
                        rerank_cfg.max_windows,
                    ),
                    None,
                )
            };

            let n_cands = self.cand_grids.len();
            let n_wins = windows.len();
            let wn = rerank_cfg.window_notes;
            if n_wins == 0 {
                self.work_grid_v2 = Some(self.cand_grids[0].clone());
                self.rerank_executed = false;
                self.rerank_method = "none".to_string();
                self.effective_topk_rerank = 1;
                return self.after_rerank();
            }

            let window_note_counts: Vec<f64> = windows
                .iter()
                .map(|w| w.notes.len().min(wn).max(1) as f64)
                .collect();
            let total_b = n_cands * n_wins;
            let pad_b = if total_b <= 2 {
                2
            } else if total_b <= 4 {
                4
            } else if total_b <= 8 {
                8
            } else {
                total_b.div_ceil(8) * 8
            };

            let mut valid_masks_f64 = Vec::with_capacity(total_b);
            let mut snap_classes = Vec::with_capacity(total_b);
            for g in &self.cand_grids {
                for win in &windows {
                    let n = win.notes.len().min(wn);
                    let sub = &win.notes[..n];
                    let ngi = extract_note_grid_inputs(sub, g);
                    let mut mask_v = vec![0.0_f64; wn];
                    let mut snap_v = vec![0_i64; wn];
                    for i in 0..n {
                        mask_v[i] = 1.0;
                        let bp = ngi.beat_positions[i];
                        snap_v[i] = nearest_onset_class(bp - round_ties_even(bp), false) as i64;
                    }
                    valid_masks_f64.push(mask_v);
                    snap_classes.push(snap_v);
                }
            }
            self.state = EngineState::RunRerankPass1 {
                state: RerankBatchState {
                    n_cands,
                    n_wins,
                    window_notes: wn,
                    pad_b,
                    total_b,
                    window_note_counts,
                    window_weights,
                    valid_masks_f64,
                    snap_classes,
                },
                bm_scores,
            };
            self.prepare_next_request()?;
            return Ok(());
        } else if self.cand_grids.len() > 1 {
            if let Some(ref bms) = bm_scores {
                let mut best_idx = 0usize;
                let mut best_val = f64::NEG_INFINITY;
                for (i, &v) in bms.iter().enumerate() {
                    if v > best_val || (best_val == f64::NEG_INFINITY && i == 0) {
                        best_val = v;
                        best_idx = i;
                    }
                }
                self.work_grid_v2 = Some(self.cand_grids[best_idx].clone());
                self.rerank_executed = true;
                self.rerank_method = "beat_metre_argmax".to_string();
                self.effective_topk_rerank = self.cand_grids.len();
            } else {
                self.work_grid_v2 = Some(self.cand_grids[0].clone());
                self.rerank_executed = false;
                self.rerank_method = "none".to_string();
                self.effective_topk_rerank = 1;
            }
        } else {
            self.work_grid_v2 = Some(self.cand_grids[0].clone());
            self.rerank_executed = false;
            self.rerank_method = "none".to_string();
            self.effective_topk_rerank = 1;
        }

        self.after_rerank()
    }

    fn after_rerank(&mut self) -> ScoreResult<()> {
        let mut grid = self.work_grid_v2.take().unwrap();
        if grid.beats_sec.is_empty() && !self.work_notes.is_empty() {
            grid = build_short_piece_fallback_grid(&self.work_notes, &self.work_locks, grid.debug)
                .map_err(map_rhythm_err)?;
        }
        if !self.work_locks.is_empty() && (!grid.beats_sec.is_empty() || !self.work_notes.is_empty())
        {
            let em = self.m1_emissions.as_ref();
            let ibi_f64: Option<Vec<f64>> = em.map(|e| e.ibi_probs.iter().map(|&v| v as f64).collect());
            if !respects_user_locks(
                &grid,
                &self.work_locks,
                ibi_f64.as_deref(),
                em.map(|e| e.total_frames).unwrap_or(0),
                self.tempo_ref_grid.as_ref(),
                self.req_tempo_ev,
            ) {
                return Err(ScoreError::InvalidArgument(
                    "Inferred beatgrid failed user lock verification.".to_string(),
                ));
            }
        }
        self.work_grid_v2 = Some(grid);

        if self.session_config.has_model2 && !self.work_notes.is_empty() {
            self.start_final_model2_pass1()?;
        } else {
            self.maybe_start_final_bm(None)?;
        }
        Ok(())
    }

    fn start_final_model2_pass1(&mut self) -> ScoreResult<()> {
        let grid = self.work_grid_v2.as_ref().unwrap();
        let plan = build_model2_pass1_plan(
            &self.work_notes,
            &self.work_pedals,
            grid,
            self.runtime_config.offset_semantics,
            M2_WINDOW_NOTES,
            M2_STRIDE_NOTES,
            self.session_config.model2_batch_size,
        )?;
        let no_batches = plan.batches.is_empty();
        self.state = EngineState::RunFinalPass1 {
            collect: Pass1Collect {
                plan,
                batch_idx: 0,
                onset_windows: Vec::new(),
                staff_windows: Vec::new(),
                scale_windows: Vec::new(),
                hidden_windows: Vec::new(),
            },
        };
        if no_batches {
            self.transition_pass1_to_pass2()?;
        } else {
            self.prepare_next_request()?;
        }
        Ok(())
    }

    fn transition_pass1_to_pass2(&mut self) -> ScoreResult<()> {
        let collect = match std::mem::replace(&mut self.state, EngineState::Taken) {
            EngineState::RunFinalPass1 { collect } => collect,
            _ => {
                return Err(ScoreError::InvalidArgument(
                    "Unexpected engine state in transition_pass1_to_pass2".to_string(),
                ));
            }
        };
        let n_total = self.work_notes.len();
        let stitched_p1 = stitch_model2_pass1_predictions(
            n_total,
            &collect.plan.starts,
            &collect.onset_windows,
            &collect.staff_windows,
            &collect.scale_windows,
        )?;

        if !self.qpb_scale_repaired
            && self.session_config.mode != SessionMode::DecodeWithGrid
            && !self.work_notes.is_empty()
            && !collect.scale_windows.is_empty()
        {
            if let Some(repair_state) = self.try_prepare_qpb_scale_repair(&collect, &stitched_p1)?
            {
                self.state = EngineState::RunQpbScaleRepairPass1 {
                    state: repair_state,
                    saved_collect: collect,
                };
                self.prepare_next_request()?;
                return Ok(());
            }
        }

        self.finish_pass1_into_pass2(collect, Some(stitched_p1))
    }

    fn try_prepare_qpb_scale_repair(
        &self,
        collect: &Pass1Collect,
        stitched_p1: &Model2Pass1Stitched,
    ) -> ScoreResult<Option<QpbScaleRepairState>> {
        let Some(orig_grid) = self.work_grid_v2.as_ref() else {
            return Ok(None);
        };
        let bkey = beat_sequence_key(&orig_grid.beats_sec);
        let Some(bm) = self.bm_cache.get(&bkey) else {
            return Ok(None);
        };
        let n_b = orig_grid.beats_sec.len();
        if n_b < 4 || bm.n_beats != n_b || bm.written_ts_logits.len() != n_b * NUM_WRITTEN_TS {
            return Ok(None);
        }
        let Some((log_db, log_not_db)) = bm_db_log_probs(bm) else {
            return Ok(None);
        };

        let qpb_cfg = QpbScaleRepairConfig::default();
        let stitched_sp = stitched_p1.scale_probs.map(|v| v as f64);
        let rep2_sp = compute_rep2_scale_probs_from_collect(self.work_notes.len(), collect);
        let Some(direction) = detect_qpb_scale_direction(stitched_sp, &qpb_cfg)
            .or_else(|| rep2_sp.and_then(|sp| detect_qpb_scale_direction(sp, &qpb_cfg)))
        else {
            return Ok(None);
        };

        let raw_cands = build_qpb_scale_candidates(
            orig_grid,
            &log_db,
            &log_not_db,
            direction,
            NUM_WRITTEN_TS,
        );
        if raw_cands.is_empty() {
            return Ok(None);
        }

        let valid_cands: Vec<QpbScaleCandidate> = if self.work_locks.is_empty() {
            raw_cands
        } else {
            let em = self.m1_emissions.as_ref();
            let ibi_f64: Option<Vec<f64>> =
                em.map(|e| e.ibi_probs.iter().map(|&v| v as f64).collect());
            let em_frames = em.map(|e| e.total_frames).unwrap_or(0);
            raw_cands
                .into_iter()
                .filter(|cand| {
                    respects_user_locks(
                        &cand.grid,
                        &self.work_locks,
                        ibi_f64.as_deref(),
                        em_frames,
                        self.tempo_ref_grid.as_ref(),
                        self.req_tempo_ev,
                    )
                })
                .collect()
        };
        if valid_cands.is_empty() {
            return Ok(None);
        }

        let rerank_max_wins = self.runtime_config.rerank.max_windows.clamp(1, 2);
        let wn = M2_WINDOW_NOTES;
        let windows = select_representative_note_windows(
            &self.work_notes,
            &self.work_pedals,
            wn,
            rerank_max_wins,
        );
        if windows.is_empty() {
            return Ok(None);
        }
        let n_wins = windows.len();
        let window_note_counts: Vec<f64> = windows
            .iter()
            .map(|w| w.notes.len().min(wn).max(1) as f64)
            .collect();
        let n_eval_grids = 1 + valid_cands.len();
        let total_b = n_eval_grids * n_wins;
        let pad_b = if total_b <= 2 {
            2
        } else if total_b <= 4 {
            4
        } else if total_b <= 8 {
            8
        } else {
            total_b.div_ceil(8) * 8
        };

        let mut x_batch = Vec::with_capacity(pad_b * wn * M2_PASS1_DIM);
        let mut m_batch = Vec::with_capacity(pad_b * wn);
        let mut last_x: Option<Vec<f32>> = None;
        let mut last_m: Option<Vec<f32>> = None;
        for g in std::iter::once(orig_grid).chain(valid_cands.iter().map(|c| &c.grid)) {
            for win in &windows {
                let n = win.notes.len().min(wn);
                let sub = &win.notes[..n];
                let ngi = extract_note_grid_inputs(sub, g);
                let nwf = encode_note_window_features(
                    sub,
                    &win.pedals,
                    &ngi.beat_positions,
                    &ngi.beat_in_bar,
                    &ngi.local_ibis,
                    &ngi.pulse_grouping_ids,
                    &ngi.quarters_per_beat,
                    &ngi.grid_confidence,
                    self.runtime_config.offset_semantics,
                    wn,
                )?;
                x_batch.extend_from_slice(&nwf.features.data);
                m_batch.extend_from_slice(&nwf.mask);
                last_x = Some(nwf.features.data);
                last_m = Some(nwf.mask);
            }
        }
        if let (Some(lx), Some(lm)) = (&last_x, &last_m) {
            for _ in total_b..pad_b {
                x_batch.extend_from_slice(lx);
                m_batch.extend_from_slice(lm);
            }
        }

        Ok(Some(QpbScaleRepairState {
            direction,
            orig_grid: orig_grid.clone(),
            candidates: valid_cands,
            n_wins,
            window_notes: wn,
            pad_b,
            window_note_counts,
            x_batch,
            m_batch,
        }))
    }

    fn finish_qpb_scale_repair(
        &mut self,
        state: QpbScaleRepairState,
        saved_collect: Pass1Collect,
        scale_logits: &[f32],
    ) -> ScoreResult<()> {
        self.qpb_scale_repaired = true;
        let n_eval_grids = 1 + state.candidates.len();
        let grid_sps = aggregate_qpb_scale_probs(
            scale_logits,
            n_eval_grids,
            state.n_wins,
            &state.window_note_counts,
        );

        let orig_sp = grid_sps.first().and_then(|v| *v);
        let accepted_grid = if let Some(orig_sp_v) = orig_sp {
            let qpb_cfg = QpbScaleRepairConfig::default();
            if detect_qpb_scale_direction(orig_sp_v, &qpb_cfg) == Some(state.direction) {
                let bkey = beat_sequence_key(&state.orig_grid.beats_sec);
                if let Some(bm) = self.bm_cache.get(&bkey) {
                    if let Some((log_db, log_not_db)) = bm_db_log_probs(bm) {
                        let bm_wts_f64: Vec<f64> =
                            bm.written_ts_logits.iter().map(|&v| v as f64).collect();
                        select_qpb_scale_candidate(
                            &state.orig_grid,
                            orig_sp_v,
                            &state.candidates,
                            &grid_sps[1..],
                            &bm_wts_f64,
                            NUM_WRITTEN_TS,
                            &log_db,
                            &log_not_db,
                            &qpb_cfg,
                        )
                        .map(|(repaired_grid, _decision)| repaired_grid)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(mut repaired_grid) = accepted_grid {
            let final_ok = if self.work_locks.is_empty() {
                true
            } else {
                let em = self.m1_emissions.as_ref();
                let ibi_f64: Option<Vec<f64>> =
                    em.map(|e| e.ibi_probs.iter().map(|&v| v as f64).collect());
                respects_user_locks(
                    &repaired_grid,
                    &self.work_locks,
                    ibi_f64.as_deref(),
                    em.map(|e| e.total_frames).unwrap_or(0),
                    self.tempo_ref_grid.as_ref(),
                    self.req_tempo_ev,
                )
            };
            if final_ok {
                repaired_grid
                    .debug
                    .insert("qpb_scale_probe_ran".to_string(), 1.0);
                self.work_grid_v2 = Some(repaired_grid);
                drop(saved_collect);
                return self.start_final_model2_pass1();
            }
        }

        if let Some(ref mut wg) = self.work_grid_v2 {
            wg.debug.insert("qpb_scale_probe_ran".to_string(), 1.0);
            wg.debug.insert("qpb_scale_rejected".to_string(), 1.0);
            if let Some(sp0) = orig_sp {
                wg.debug.insert("qpb_scale_p1x_old".to_string(), sp0[1]);
            }
        }
        self.finish_pass1_into_pass2(saved_collect, None)
    }

    fn finish_pass1_into_pass2(
        &mut self,
        collect: Pass1Collect,
        pre_stitched: Option<Model2Pass1Stitched>,
    ) -> ScoreResult<()> {
        let n_total = self.work_notes.len();
        let stitched_p1 = match pre_stitched {
            Some(s) => s,
            None => stitch_model2_pass1_predictions(
                n_total,
                &collect.plan.starts,
                &collect.onset_windows,
                &collect.staff_windows,
                &collect.scale_windows,
            )?,
        };

        let grid = self.work_grid_v2.as_ref().unwrap();
        let ngi = extract_note_grid_inputs(&self.work_notes, grid);
        let onset_cfg = OnsetDecodeConfig {
            allow_negative_lead: true,
            ..OnsetDecodeConfig::default()
        };
        let p1_onset = decode_onsets_structured(
            &self.work_notes,
            &ngi.beat_positions,
            &stitched_p1.onset_logits,
            grid,
            &onset_cfg,
        )?;
        let nl = resolve_negative_lead_effective_grid(
            grid,
            &p1_onset.onset_beats,
            &p1_onset.is_grace,
            &p1_onset.beat_modes,
            self.tempo_ref_grid.as_ref(),
        )?;
        let staff_ids =
            decode_staves_viterbi(&self.work_notes, &nl.onset_beats, &stitched_p1.staff_logits)?;
        let (kf, km) = estimate_key_signature(&self.work_notes);

        let pass1_unc = if self.session_config.model2_extra_dim >= M2_PASS2_EXTRA_DIM_V5 {
            Some(compute_pass1_uncertainty_5(
                &stitched_p1.onset_logits,
                &stitched_p1.staff_logits,
                n_total,
            )?)
        } else {
            None
        };
        let (extra_full, _) = build_pass2_extra_features(
            &self.work_notes,
            &nl.effective_grid,
            &nl.onset_beats,
            &staff_ids,
            Some(kf),
            Some(km),
            None,
            self.session_config.model2_extra_dim,
            &self.work_pedals,
            self.runtime_config.offset_semantics,
            false,
            pass1_unc.as_deref(),
        )?;

        let base_windows = if self.session_config.model2_shared_encoder {
            &collect.hidden_windows
        } else {
            &collect.plan.x1_windows
        };
        let p2_batches = plan_model2_pass2_batches(
            &collect.plan.starts,
            base_windows,
            &collect.plan.mask_windows,
            &extra_full,
            M2_WINDOW_NOTES,
            self.session_config.model2_batch_size,
        )?;
        let full_vptr = self.session_config.model2_full_window_voice_pointer;
        let v_lb_dim = if full_vptr {
            M2_WINDOW_NOTES - 1
        } else {
            self.session_config.model2_voice_lookback
        };

        let no_batches = p2_batches.is_empty();
        self.state = EngineState::RunFinalPass2 {
            state: Pass2State {
                eff_grid: nl.effective_grid,
                onset_beats: nl.onset_beats,
                is_grace_p1: p1_onset.is_grace,
                beat_modes: nl.beat_modes,
                staff_ids,
                key_fifths_init: kf,
                key_mode_init: km.to_string(),
                scale_probs: stitched_p1.scale_probs,
                full_vptr,
                v_lb_dim,
                starts: collect.plan.starts,
                batches: p2_batches,
                batch_idx: 0,
                dur_windows: Vec::new(),
                voice_windows: Vec::new(),
                ottava_windows: None,
            },
        };
        if no_batches {
            self.finish_model2_decode()?;
        } else {
            self.prepare_next_request()?;
        }
        Ok(())
    }

    fn finish_model2_decode(&mut self) -> ScoreResult<()> {
        let p2 = match std::mem::replace(&mut self.state, EngineState::Taken) {
            EngineState::RunFinalPass2 { state } => state,
            _ => {
                return Err(ScoreError::InvalidArgument(
                    "Unexpected engine state in finish_model2_decode".to_string(),
                ));
            }
        };

        let n_total = self.work_notes.len();
        let stitched_p2: Model2Pass2Stitched = stitch_model2_pass2_predictions(
            n_total,
            &p2.starts,
            &p2.staff_ids,
            p2.full_vptr,
            p2.v_lb_dim,
            &p2.dur_windows,
            &p2.voice_windows,
            p2.ottava_windows.as_deref(),
        )?;

        let eff_note_ids = make_collision_free_note_ids(&self.work_notes);
        let (meas_arr, bib_arr, _, _) = p2.eff_grid.beats_to_bars_and_beats(&p2.onset_beats);
        let q_on_q_arr = p2.eff_grid.beats_to_quarters(&p2.onset_beats);
        let under_ped_arr = compute_under_pedal_flags(&self.work_notes, &self.work_pedals);

        let mut qnotes = Vec::with_capacity(n_total);
        for i in 0..n_total {
            let nt = &self.work_notes[i];
            let q_on_b = p2.onset_beats[i];
            let b_mode = p2
                .beat_modes
                .get(&(q_on_b.floor() as i64))
                .copied()
                .unwrap_or(score_decode::BeatMode::Binary);
            let subdiv = match b_mode {
                score_decode::BeatMode::Ternary => 3,
                score_decode::BeatMode::Binary => 4,
            };
            qnotes.push(QuantizedNote {
                note_id: eff_note_ids[i].clone(),
                pitch: nt.pitch,
                onset_sec: nt.onset_sec,
                offset_sec: nt.offset_sec,
                velocity: nt.velocity,
                onset_beat: q_on_b,
                duration_beat: 1.0,
                onset_quarter: q_on_q_arr[i],
                duration_quarter: 1.0,
                measure: meas_arr[i],
                beat_in_measure: bib_arr[i],
                subdivision: subdiv,
                staff: p2.staff_ids[i] + 1,
                voice: 1,
                step: "C".to_string(),
                alter: 0,
                octave: 4,
                is_grace: p2.is_grace_p1[i],
                is_staccato: false,
                under_pedal: under_ped_arr[i],
            });
        }

        let staves_1_2: Vec<i32> = qnotes.iter().map(|q| q.staff).collect();
        let v_spec_f64: Vec<f64> = stitched_p2.voice_spec_logp.iter().map(|&v| v as f64).collect();
        let tables = prepare_voice_edge_tables(
            n_total,
            &staves_1_2,
            Some(&v_spec_f64),
            Some((&stitched_p2.voice_lookback_logp, p2.v_lb_dim)),
            None,
            Some(p2.full_vptr),
            None,
        )?;
        let staff_ids_i64: Vec<i64> = p2.staff_ids.iter().map(|&s| s as i64).collect();
        let mut coupled_cfg = CoupledDecodeConfig::default();
        coupled_cfg.candidates.offset_semantics = self.runtime_config.offset_semantics;

        decode_durations_and_voices_coupled(
            &self.work_notes,
            &p2.eff_grid,
            &p2.onset_beats,
            &staff_ids_i64,
            &stitched_p2.duration_logits,
            &p2.is_grace_p1,
            &mut qnotes,
            Some(&tables),
            &self.work_pedals,
            &coupled_cfg,
        )?;

        let mut key_segs = estimate_key_segments(
            &qnotes,
            &KeySegmentConfig {
                initial_key: Some((p2.key_fifths_init, p2.key_mode_init.clone())),
                ..KeySegmentConfig::default()
            },
        );
        // User notation locks are resolved once, on the final grid, and applied to notation only:
        // key locks replace the estimated segments here (before spelling); clef locks travel in
        // the metadata and are overlaid by the engraver.
        let pedal_lines = simplify_pedals(
            &self.work_pedals,
            &p2.eff_grid.beats_sec,
            p2.eff_grid.tempo_bpm_median,
            p2.eff_grid.time_signature().quarters_per_beat(),
            Some(&p2.eff_grid),
            0.08,
            0.12,
        );
        let nl_mmap = if self.session_config.notation_locks.is_empty() {
            Vec::new()
        } else {
            self.notation_lock_measure_map(&p2.eff_grid, &qnotes, &pedal_lines)
        };
        let resolved_locks = self.resolve_session_notation_locks(&nl_mmap);
        let has_key_locks = resolved_locks
            .iter()
            .any(|r| r.bars.is_some() && matches!(r.lock.kind, NotationLockKind::Key { .. }));
        if has_key_locks {
            key_segs = overlay_key_locks(key_segs, &resolved_locks);
        }
        let (open_kf, open_km): (i32, String) = key_segs
            .first()
            .map(|s| (s.fifths, s.mode.clone()))
            .unwrap_or((p2.key_fifths_init, p2.key_mode_init.clone()));
        let note_kfs = if key_segs.len() > 1 || has_key_locks {
            Some(key_fifths_for_notes(&qnotes, &key_segs, open_kf))
        } else {
            None
        };
        let pitches: Vec<i32> = qnotes.iter().map(|q| q.pitch).collect();
        let spellings = spell_pitches_ps13(&pitches, open_kf, note_kfs.as_deref(), 10, 40, 2.0)?;
        for (qn, (st_ch, al, oc)) in qnotes.iter_mut().zip(spellings.into_iter()) {
            qn.step = st_ch.to_string();
            qn.alter = al;
            qn.octave = oc;
        }
        fix_simultaneous_augmented_unisons(
            &mut qnotes,
            open_kf,
            &open_km,
            if key_segs.is_empty() {
                None
            } else {
                Some(&key_segs)
            },
            DIVISIONS_PER_QUARTER,
        );

        let metre_qpb_segments: Vec<(i32, i32, f64)> = p2
            .eff_grid
            .metre_segments
            .iter()
            .map(|s| (s.start_bar, s.end_bar, s.quarters_per_beat))
            .collect();
        let grid_inp = GridInput::from_v2(&p2.eff_grid);
        let tempo_segments =
            estimate_tempo_segments(&grid_inp, 4, 0.15, 0.060, Some(&metre_qpb_segments));
        let bar_start_quarters: Vec<f64> = p2
            .eff_grid
            .downbeat_indices
            .iter()
            .map(|&db| p2.eff_grid.beat_to_quarter(db as f64))
            .collect();

        let note_ottava_probs = stitched_p2.ottava_probs.map(|ott_flat| {
            let mut map = HashMap::with_capacity(n_total);
            for i in 0..n_total {
                map.insert(
                    qnotes[i].note_id.clone(),
                    [ott_flat[i * 3], ott_flat[i * 3 + 1], ott_flat[i * 3 + 2]],
                );
            }
            map
        });

        let key_seg_tuples: Vec<(i32, i32, i32, String)> = key_segs
            .into_iter()
            .map(|s| (s.start_bar as i32, s.end_bar as i32, s.fifths, s.mode))
            .collect();

        let meta = ScoreMetadata {
            model2_decoded: true,
            model2_two_pass: true,
            scale_probs: Some(p2.scale_probs),
            num_segments: p2.eff_grid.metre_segments.len(),
            metre_segments: p2.eff_grid.measure_time_signatures(),
            metre_qpb_segments,
            pickup_quarters: p2.eff_grid.beat_to_quarter(p2.eff_grid.pickup_beats as f64),
            bar_start_quarters,
            key_segments: key_seg_tuples,
            tempo_segments,
            note_ottava_probs,
            ottava_config: if self.runtime_config.ottava != OttavaRuntimeConfig::default() {
                Some(self.runtime_config.ottava.clone())
            } else {
                None
            },
            clef_locks: clef_lock_ranges(&resolved_locks),
            notation_locks: resolved_locks,
            ..ScoreMetadata::default()
        };

        let score = Score {
            beat_grid: p2.eff_grid.clone(),
            key_fifths: open_kf,
            key_mode: open_km,
            notes: qnotes,
            pedal_lines,
            title: self.session_config.title.clone(),
            composer: self.session_config.composer.clone(),
            trim_offset_sec: 0.0,
        };

        if self.session_config.mode != SessionMode::DecodeWithGrid && !self.work_locks.is_empty() {
            let em = self.m1_emissions.as_ref();
            let ibi_f64: Option<Vec<f64>> = em.map(|e| e.ibi_probs.iter().map(|&v| v as f64).collect());
            if !respects_user_locks(
                &p2.eff_grid,
                &self.work_locks,
                ibi_f64.as_deref(),
                em.map(|e| e.total_frames).unwrap_or(0),
                self.tempo_ref_grid.as_ref(),
                self.req_tempo_ev,
            ) {
                return Err(ScoreError::InvalidArgument(
                    "Model 2 effective beatgrid failed user lock verification.".to_string(),
                ));
            }
        }
        self.work_grid_v2 = Some(p2.eff_grid);

        if self.session_config.mode == SessionMode::GridOnly {
            self.maybe_start_final_bm(Some((score, meta)))
        } else if self.session_config.mode == SessionMode::DecodeWithGrid {
            // DecodeWithGrid does not re-run BeatMetre unless requested; restore & return directly.
            self.finalize_grid_and_post(None, Some((score, meta)))
        } else {
            self.maybe_start_final_bm(Some((score, meta)))
        }
    }

    fn maybe_start_final_bm(
        &mut self,
        score_wip: Option<(Score, ScoreMetadata)>,
    ) -> ScoreResult<()> {
        let work_grid = self.work_grid_v2.as_ref().unwrap();
        if self.session_config.has_beat_metre && !work_grid.beats_sec.is_empty() {
            let bkey = beat_sequence_key(&work_grid.beats_sec);
            if let Some(cached) = self.bm_cache.get(&bkey).cloned() {
                return self.finalize_grid_and_post(Some(cached), score_wip);
            }
            let run = self.plan_bm_run(&work_grid.beats_sec, true)?;
            if !run.plan.batches.is_empty() {
                self.state = EngineState::RunFinalBeatMetre {
                    active: run,
                    score_wip,
                };
                self.prepare_next_request()?;
                return Ok(());
            }
        }
        self.finalize_grid_and_post(None, score_wip)
    }

    fn finalize_grid_and_post(
        &mut self,
        final_bm: Option<BeatMetreOutputsOwned>,
        score_wip: Option<(Score, ScoreMetadata)>,
    ) -> ScoreResult<()> {
        let work_grid = self.work_grid_v2.clone().unwrap();
        let grid_v2 = work_grid.shift_time(self.trim_offset_sec)?;
        let restored_ref_grid = match &self.tempo_ref_grid {
            Some(rg) => Some(rg.shift_time(self.trim_offset_sec)?),
            None => None,
        };
        if !grid_v2.locks.is_empty() && (!grid_v2.beats_sec.is_empty() || !self.orig_notes.is_empty())
        {
            if !respects_user_locks(
                &grid_v2,
                &grid_v2.locks,
                None,
                0,
                restored_ref_grid.as_ref(),
                self.req_tempo_ev,
            ) {
                return Err(ScoreError::InvalidArgument(
                    "Restored beatgrid failed user lock verification.".to_string(),
                ));
            }
        }

        let (final_score, mut final_meta) = if let Some((sc, mut meta)) = score_wip {
            let (mut restored_sc, restored_meta) =
                restore_score_timestamps_native(&sc, &meta, self.trim_offset_sec)?;
            meta = restored_meta;
            let grid_inp = GridInput::from_v2(&grid_v2);
            let lmeta = LayoutMetadata {
                metre_segments: if meta.metre_segments.is_empty() {
                    None
                } else {
                    Some(&meta.metre_segments)
                },
                metre_qpb_segments: if meta.metre_qpb_segments.is_empty() {
                    None
                } else {
                    Some(&meta.metre_qpb_segments)
                },
                pickup_quarters: Some(meta.pickup_quarters),
                bar_start_quarters: if meta.bar_start_quarters.is_empty() {
                    None
                } else {
                    Some(&meta.bar_start_quarters)
                },
            };
            let mmap = build_measure_map(
                &restored_sc.notes,
                &restored_sc.pedal_lines,
                &grid_inp,
                Some(&grid_v2),
                &lmeta,
            );
            if let Some(ref bm) = final_bm {
                let oct_f64: Vec<f64> = bm.octave_probs.iter().map(|&v| v as f64).collect();
                let span_rows: Vec<MeasureSpanRow> = mmap
                    .iter()
                    .map(|e| MeasureSpanRow {
                        measure: e.measure,
                        start_beat: e.start_beat,
                        end_beat: e.end_beat,
                    })
                    .collect();
                let blc = build_beat_level_confidence(
                    &grid_v2,
                    &oct_f64,
                    bm.n_beats,
                    3,
                    Some(&span_rows),
                );
                meta.beat_level_confidence = Some(blc);
            }
            meta.measure_map = mmap;
            restored_sc.beat_grid = grid_v2.clone();
            (Some(restored_sc), meta)
        } else {
            (None, ScoreMetadata::default())
        };

        let xml_bytes = if self.session_config.engrave_musicxml {
            if let Some(ref sc) = final_score {
                let grid_inp = GridInput::from_v2(&sc.beat_grid);
                let lmeta = LayoutMetadata {
                    metre_segments: if final_meta.metre_segments.is_empty() {
                        None
                    } else {
                        Some(&final_meta.metre_segments)
                    },
                    metre_qpb_segments: if final_meta.metre_qpb_segments.is_empty() {
                        None
                    } else {
                        Some(&final_meta.metre_qpb_segments)
                    },
                    pickup_quarters: Some(final_meta.pickup_quarters),
                    bar_start_quarters: if final_meta.bar_start_quarters.is_empty() {
                        None
                    } else {
                        Some(&final_meta.bar_start_quarters)
                    },
                };
                let eng = engrave_score_to_musicxml_bytes(
                    &sc.notes,
                    &sc.pedal_lines,
                    sc.key_fifths,
                    &sc.key_mode,
                    if sc.title.is_empty() {
                        None
                    } else {
                        Some(sc.title.as_str())
                    },
                    if sc.composer.is_empty() {
                        None
                    } else {
                        Some(sc.composer.as_str())
                    },
                    &grid_inp,
                    &lmeta,
                    Some(&sc.beat_grid),
                    &final_meta.to_engraving_metadata(),
                    &self.session_config.engraving_options,
                )
                .map_err(|e| ScoreError::InvalidArgument(e.to_string()))?;
                if let Some(rm) = eng.updated_repeat_map {
                    final_meta.repeat_map = Some(rm);
                }
                Some(eng.xml_bytes)
            } else {
                None
            }
        } else {
            None
        };

        let mut out_em = self.m1_emissions.take();
        if let Some(ref mut e) = out_em {
            e.timeline_origin_sec = self.trim_offset_sec;
        }
        self.final_result = Some(PipelineResult {
            work_grid_v2: work_grid,
            grid_v2,
            score: final_score,
            metadata: final_meta,
            work_notes: std::mem::take(&mut self.work_notes),
            work_pedals: std::mem::take(&mut self.work_pedals),
            work_locks: std::mem::take(&mut self.work_locks),
            trim_offset_sec: self.trim_offset_sec,
            m1_emissions: out_em,
            final_bm,
            cand_grids: std::mem::take(&mut self.cand_grids),
            cand_kinds: std::mem::take(&mut self.cand_kinds),
            rerank_diagnostics: self.rerank_diagnostics.take(),
            requested_topk_rerank: self.session_config.topk_rerank,
            effective_topk_rerank: self.effective_topk_rerank,
            rerank_executed: self.rerank_executed,
            rerank_method: std::mem::take(&mut self.rerank_method),
            musicxml_bytes: xml_bytes,
        });
        self.state = EngineState::Done;
        self.pending_request = None;
        Ok(())
    }
}

fn check_exact_len(name: &str, actual: usize, expected: usize) -> ScoreResult<()> {
    if actual != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "submitted '{name}' length {actual} != expected {expected}"
        )));
    }
    Ok(())
}

/// Optional parsable `window_notes` helper re-exported for tests/callers.
pub fn parsimony_window_count(n_notes: usize, max_windows: Option<usize>) -> usize {
    plan_parsimony_windows(n_notes, max_windows).len()
}

fn bm_db_log_probs(bm: &BeatMetreOutputsOwned) -> Option<(Vec<f64>, Vec<f64>)> {
    let n_b = bm.n_beats;
    let p_opt = (!bm.downbeat_probs.is_empty())
        .then(|| bm.downbeat_probs.iter().map(|&v| v as f64).collect::<Vec<f64>>());
    let l_opt = (!bm.downbeat_logits.is_empty())
        .then(|| bm.downbeat_logits.iter().map(|&v| v as f64).collect::<Vec<f64>>());
    resolve_downbeat_log_probs(p_opt.as_deref(), l_opt.as_deref(), n_b)
}

#[inline]
fn softmax_scale3(logits: &[f32]) -> Option<[f64; 3]> {
    if logits.len() < 3 || !logits[..3].iter().all(|v| v.is_finite()) {
        return None;
    }
    let a = logits[0] as f64;
    let b = logits[1] as f64;
    let c = logits[2] as f64;
    let m = a.max(b).max(c);
    let ea = (a - m).exp();
    let eb = (b - m).exp();
    let ec = (c - m).exp();
    let s = ea + eb + ec;
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    Some([ea / s, eb / s, ec / s])
}

fn compute_rep2_scale_probs_from_collect(
    n_total: usize,
    collect: &Pass1Collect,
) -> Option<[f64; 3]> {
    let w_count = collect.plan.starts.len();
    if w_count == 0 || collect.scale_windows.len() != w_count * 3 {
        return None;
    }
    let idxs: Vec<usize> = if w_count == 1 {
        vec![0]
    } else {
        vec![0, w_count / 2]
    };
    let mut acc = [0.0_f64; 3];
    let mut w_sum = 0.0_f64;
    for wi in idxs {
        let sp = softmax_scale3(&collect.scale_windows[wi * 3..(wi + 1) * 3])?;
        let s = collect.plan.starts[wi];
        let cnt = n_total.saturating_sub(s).clamp(1, M2_WINDOW_NOTES) as f64;
        acc[0] += cnt * sp[0];
        acc[1] += cnt * sp[1];
        acc[2] += cnt * sp[2];
        w_sum += cnt;
    }
    if w_sum <= 0.0 {
        return None;
    }
    Some([acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum])
}

fn aggregate_qpb_scale_probs(
    scale_logits: &[f32],
    n_grids: usize,
    n_wins: usize,
    window_note_counts: &[f64],
) -> Vec<Option<[f64; 3]>> {
    let mut out = Vec::with_capacity(n_grids);
    let mut cursor = 0usize;
    for _gi in 0..n_grids {
        let mut acc = [0.0_f64; 3];
        let mut w_sum = 0.0_f64;
        let mut all_valid = n_wins > 0;
        for &w_cnt in window_note_counts.iter().take(n_wins) {
            if cursor * 3 + 3 > scale_logits.len() {
                all_valid = false;
                break;
            }
            match softmax_scale3(&scale_logits[cursor * 3..cursor * 3 + 3]) {
                Some(sp) => {
                    acc[0] += w_cnt * sp[0];
                    acc[1] += w_cnt * sp[1];
                    acc[2] += w_cnt * sp[2];
                    w_sum += w_cnt;
                }
                None => all_valid = false,
            }
            cursor += 1;
        }
        if all_valid && w_sum > 0.0 {
            out.push(Some([acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]));
        } else {
            out.push(None);
        }
    }
    out
}

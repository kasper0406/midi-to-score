//! Deterministic beat & metre reconciliation, opening-phase resolution, short-piece fallback,
//! and beat-level octave confidence aggregation.

pub mod beat_metre;
pub mod confidence;
pub mod fallback;
pub mod opening;
pub mod reconcile;
pub mod topk;

pub use beat_metre::{
    contiguous_bar_runs, extract_beat_ts_change_peaks, extract_local_beat_onset_stats,
    log_softmax_rows_f64, refine_grid_with_beat_metre, refine_metre_boundaries_locally,
    resolve_downbeat_log_probs, resolve_downbeat_probs, resolve_downbeat_probs_calibrated,
    resolve_probs_2d, score_candidate_grid_with_beat_metre, softmax_rows_f64, BeatMetrePredsView,
    BeatMetreRefinerConfig, LocalBeatOnsetStats, M1RefinerInputs, BM_DP_GROUPINGS, OCTAVE_DOUBLE,
    OCTAVE_HALF, OCTAVE_ONE,
};
pub use confidence::{
    build_beat_level_confidence, BarConfidence, BeatLevelConfidence, MeasureSpanRow,
    SectionConfidence, SliceConfidence,
};
pub use fallback::build_short_piece_fallback_grid;
pub use opening::{
    accepts_opening_phase_half_shift, analyze_opening_phase_context,
    generate_opening_phase_anchor_sequences, prepend_opening_beats_for_notes, OpeningPhaseContext,
};
pub use reconcile::{
    align_global_bar_phase, assign_beat_written_ts_locks, build_beat_grid_v2,
    build_delta_plus_ctx_48, build_missed_beat_prefix, check_conflicting_overlapping_span_locks,
    compute_ibi_55_tail_prob, compute_pre_ambiguity, compute_tok_stride,
    decompose_beatgrid_under_emissions, dominant_segment, downbeat_overlap_ratio,
    dp_features_from_terms, extract_bm_features_14, extract_dp_features_16,
    extract_symbolic_features_18, frames_to_coarse_bin, grids_near_identical, huber,
    is_distinct_grid, parse_user_locks, point_recall, prepare_symbolic_cache,
    reconcile_beats_semi_markov, reconcile_beats_semi_markov_with_ref, reconcile_beats_topk,
    reconcile_beats_topk_with_stats, reconcile_beats_topk_with_stats_with_ref,
    reconcile_beats_with_opening_parity, reconcile_dp_core, resolve_written_ts_per_segment,
    respects_user_locks, score_beatgrid_under_emissions, score_selector_mlp,
    select_best_level_candidate, subtract_intervals, BeatGridHypothesis, DpInvocationStats,
    DpScoreTerms, EmissionsView, FloatElem, LevelCandidateInput, LevelSelectorDecision,
    ParsedUserLocks, ReconcileDpOutput, ReconcilerConfig,
    ReconcilerError, ReconciliationContext, SymbolicCache, VirtualEmissions, COARSE_BRIDGE_BLOCK,
    DP_GROUPINGS, LEVEL_SELECTOR_HIDDEN_DIM, LEVEL_SELECTOR_IN_DIM, LEVEL_SELECTOR_TAU,
    LEVEL_SELECTOR_Z_CLIP, MAX_FERMATA_FRAMES, MAX_IBI_FRAMES, MIN_IBI_FRAMES,
    WRITTEN_TS_DEFAULT_GROUPING_ID,
};
pub use topk::{
    aggregate_candidate_window_metrics, beat_sequence_key, blake2b_128, build_qpb_scale_candidates,
    compute_beat_metre_candidate_score, compute_model2_grid_metrics_from_logits,
    detect_disputed_time_span, detect_qpb_scale_direction, extract_mean_written_ts_log_probs,
    grid_written_ts_log_prior, has_finite_scale_evidence, parse_scale_probs,
    rerank_beatgrids_with_model2, resolve_comparable_dp_norms, scale_mismatch_penalty,
    select_best_written_scale_sibling, select_disputed_note_windows, select_qpb_scale_candidate,
    select_representative_note_windows, slice_pedals_for_notes, CandidateRerankDiagnostic,
    DisputedGridRef, M1PriorInputs, Model1WrittenTsSummary, Model2GridMetrics, NotePedalWindow,
    QpbScaleCandidate, QpbScaleDecision, QpbScaleDirection, QpbScaleRepairConfig, RerankCandidate,
    RerankConfig, WrittenScaleDecision, WrittenScaleSelection,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use score_domain::events::NoteEvent;
    use score_domain::grid::BeatGridV2;
    use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
    use score_domain::metre::MetreSegment;
    use score_domain::vocabulary::{
        FRAME_RATE_HZ, NUM_IBI_BINS, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
    };

    use super::*;

    fn synthetic_4_4_emissions(
        num_beats: usize,
        ibi_sec: f64,
        stride: usize,
        wts_logit_idx: usize,
    ) -> (
        usize,
        usize,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        let dur_sec = 0.6 + (num_beats + 2) as f64 * ibi_sec;
        let n_f = (dur_sec * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(stride);

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let pos = 24.0 + 12.0 * (ibi_sec / 0.625).log2();
        let mut soft = [0.0_f32; NUM_IBI_BINS];
        let mut sum = 0.0_f64;
        for (k, slot) in soft.iter_mut().enumerate() {
            let d = (k as f64 - pos) / 0.8;
            let v = (-0.5 * d * d).exp();
            *slot = v as f32;
            sum += v;
        }
        for v in &mut soft {
            *v /= sum as f32;
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for k in 0..num_beats {
            let f = ((0.5 + k as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 4 == 0 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.08;
                    ev[f * 3 + 2] = 0.88;
                } else {
                    ev[f * 3] = 0.05;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.07;
                }
                ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0; // 4-sim
        }
        let mut wts = vec![-4.0_f32; n_tok * NUM_WRITTEN_TS];
        for tok in 0..n_tok {
            wts[tok * NUM_WRITTEN_TS + wts_logit_idx] = 4.0;
        }
        let chg = vec![0.01_f32; n_tok];
        (n_f, n_tok, ev, ibi, sub, grp, wts, chg)
    }

    #[test]
    fn test_parse_locks_conflict_and_interval_subtraction() {
        let spans = subtract_intervals(0.0, 10.0, &[(2.0, 4.0), (7.0, 8.0)]);
        assert_eq!(spans, vec![(0.0, 2.0), (4.0, 7.0), (8.0, 10.0)]);

        let conflicting = [
            UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 1.0,
                end_time_sec: Some(4.0),
                value: LockValue::Int(1),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 2.0,
                end_time_sec: Some(5.0),
                value: LockValue::Int(0), // 4/4 incompatible with 3-sim
            },
        ];
        let err = parse_user_locks(&conflicting, 500, Some(NUM_WRITTEN_TS)).unwrap_err();
        assert!(matches!(err, ReconcilerError::InvalidArgument(_)));

        let nan_grp = [UserOverrideLock {
            kind: LockKind::Grouping,
            time_sec: 1.0,
            end_time_sec: Some(3.0),
            value: LockValue::Float(f64::NAN),
        }];
        assert!(matches!(
            parse_user_locks(&nan_grp, 500, Some(NUM_WRITTEN_TS)),
            Err(ReconcilerError::InvalidArgument(_))
        ));

        let inf_wts = [UserOverrideLock {
            kind: LockKind::WrittenTs,
            time_sec: 1.0,
            end_time_sec: Some(3.0),
            value: LockValue::Float(f64::INFINITY),
        }];
        assert!(matches!(
            parse_user_locks(&inf_wts, 500, Some(NUM_WRITTEN_TS)),
            Err(ReconcilerError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_lazy_topk_zero_redundant_dp_written_ts_first() {
        // 2-sim strongly ambiguous between 2/4 (id 2) and 2/2 (id 4)
        let num_beats = 16usize;
        let ibi_sec = 0.5_f64;
        let n_f = ((0.6 + (num_beats + 2) as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);
        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let pos = 24.0 + 12.0 * (ibi_sec / 0.625).log2();
        let mut soft = [0.0_f32; NUM_IBI_BINS];
        let mut sum = 0.0_f64;
        for (k, slot) in soft.iter_mut().enumerate() {
            let d = (k as f64 - pos) / 0.8;
            let v = (-0.5 * d * d).exp();
            *slot = v as f32;
            sum += v;
        }
        for v in &mut soft {
            *v /= sum as f32;
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for k in 0..num_beats {
            let f = ((0.4 + k as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 2 == 0 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.08;
                    ev[f * 3 + 2] = 0.88;
                } else {
                    ev[f * 3] = 0.05;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.07;
                }
                ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS] = 4.0; // 2-sim
        }
        let mut wts = vec![-4.0_f32; n_tok * NUM_WRITTEN_TS];
        for tok in 0..n_tok {
            wts[tok * NUM_WRITTEN_TS + 2] = 2.0; // 2/4
            wts[tok * NUM_WRITTEN_TS + 4] = 1.8; // 2/2 close sibling
        }
        let chg = vec![0.01_f32; n_tok];

        let view = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            subframe: &sub,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &chg,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let cfg = ReconcilerConfig::default();
        let (hyps, stats) =
            reconcile_beats_topk_with_stats(&view, None, 2, &[], &cfg, None, true).unwrap();
        assert_eq!(hyps.len(), 2);
        assert_eq!(hyps[0].kind, "primary");
        assert_eq!(hyps[1].kind, "written_ts_2/2");
        assert_eq!(stats.primary_dp_calls, 1);
        assert_eq!(stats.candidate_dp_calls, 0);
        assert_eq!(stats.total_dp_calls, 1);
    }

    #[test]
    fn test_rescore_prepend_fallback_and_confidence() {
        let (n_f, n_tok, ev, ibi, sub, grp, wts, chg) = synthetic_4_4_emissions(20, 0.5, 2, 0);
        let view = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            subframe: &sub,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &chg,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let cfg = ReconcilerConfig::default();
        let grid = reconcile_beats_semi_markov(&view, &[], &cfg, None).unwrap();
        let (sc_tot, sc_pb) = score_beatgrid_under_emissions(&grid, &view, &cfg, None).unwrap();
        assert!(sc_tot.is_finite() && sc_pb.is_finite());

        // Prepend opening beat when first note precedes beats_sec[0]
        let early_notes = vec![NoteEvent {
            onset_sec: (grid.beats_sec[0] - 0.50).max(0.0),
            offset_sec: grid.beats_sec[0] + 0.1,
            pitch: 60,
            velocity: 80,
            note_id: "n0".to_string(),
        }];
        let prep = prepend_opening_beats_for_notes(
            &grid,
            &early_notes,
            &[],
            0.25,
            0.15,
            0.08,
            8,
            None,
            false,
        );
        if grid.beats_sec[0] >= 0.50 {
            assert!(prep.beats_sec.len() > grid.beats_sec.len());
            assert!(prep.debug.contains_key("prepended_opening_beats"));
        }

        // Short piece fallback with 3/4 lock
        let fb_notes = vec![
            NoteEvent {
                onset_sec: 0.1,
                offset_sec: 0.3,
                pitch: 60,
                velocity: 80,
                note_id: "0".into(),
            },
            NoteEvent {
                onset_sec: 0.6,
                offset_sec: 1.9,
                pitch: 64,
                velocity: 80,
                note_id: "1".into(),
            },
        ];
        let fb_locks = vec![UserOverrideLock {
            kind: LockKind::WrittenTs,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Int(1), // 3/4
        }];
        let fb = build_short_piece_fallback_grid(&fb_notes, &fb_locks, BTreeMap::new()).unwrap();
        assert_eq!(fb.metre_segments[0].written_ts_id, 1);
        assert!(respects_user_locks(&fb, &fb_locks, None, 0, None, false));

        // Beat level confidence aggregation
        let n_b = grid.beats_sec.len();
        let mut probs = Vec::with_capacity(n_b * 3);
        for _ in 0..n_b {
            probs.extend_from_slice(&[0.10, 0.80, 0.10]);
        }
        let conf = build_beat_level_confidence(&grid, &probs, n_b, 3, None);
        assert_eq!(conf.overall.predicted_class, "1x");
        assert!(!conf.sections.is_empty());
        assert!(!conf.bars.is_empty());

        let _ = BeatGridV2::new;
    }

    #[test]
    fn beat_metre_refiner_octave_boundaries_and_topk_rerank() {
        // 1. BLAKE2b-128 & beat_sequence_key (-0.0 canonicalization and interior beat sensitivity)
        assert_eq!(
            blake2b_128(b""),
            [
                0xca, 0xe6, 0x69, 0x41, 0xd9, 0xef, 0xbd, 0x40, 0x4e, 0x4d, 0x88, 0x75, 0x8e, 0xa6,
                0x76, 0x70
            ]
        );
        let k_neg0 = beat_sequence_key(&[-0.0, 0.5, 1.0]);
        let k_pos0 = beat_sequence_key(&[0.0, 0.5, 1.0]);
        let k_diff = beat_sequence_key(&[0.0, 0.51, 1.0]);
        assert_eq!(k_neg0, k_pos0);
        assert_ne!(k_pos0, k_diff);

        // 2. refine_grid_with_beat_metre (6/8 -> 4/4 boundary + local boundary refinement + written TS)
        let mut b_seq = Vec::new();
        let mut t = 0.0;
        for _ in 0..16 {
            b_seq.push(t);
            t += 0.90;
        }
        for _ in 0..32 {
            b_seq.push(t);
            t += 0.45;
        }
        let n_b = b_seq.len();
        let mut notes = Vec::new();
        let mut nid = 0usize;
        for b in 0..n_b {
            let ibi = if b < 16 { 0.90 } else { 0.45 };
            let subs: &[f64] = if b < 16 {
                &[0.0, 1.0 / 3.0, 2.0 / 3.0]
            } else {
                &[0.0, 0.25, 0.5, 0.75]
            };
            for &phi in subs {
                let on = b_seq[b] + phi * ibi;
                notes.push(NoteEvent {
                    onset_sec: on,
                    offset_sec: on + 0.1,
                    pitch: if b < 16 && phi.abs() < 1e-6 { 48 } else { 72 },
                    velocity: 80,
                    note_id: format!("n{nid}"),
                });
                nid += 1;
            }
        }
        let mut db_p = vec![0.02_f64; n_b];
        for b in (0..16).step_by(2).chain((16..n_b).step_by(4)) {
            db_p[b] = 0.95;
        }
        let db_lg: Vec<f64> = db_p.iter().map(|&p| (p / (1.0 - p)).ln()).collect();
        let mut grp_lg = vec![-6.0_f64; n_b * NUM_PULSE_GROUPINGS];
        for b in 0..n_b {
            if b < 12 {
                grp_lg[b * NUM_PULSE_GROUPINGS + 3] = 5.0; // 2-cmp
            } else if b < 16 {
                grp_lg[b * NUM_PULSE_GROUPINGS + 3] = 0.2;
                grp_lg[b * NUM_PULSE_GROUPINGS + 2] = 0.6; // smeared early
            } else {
                grp_lg[b * NUM_PULSE_GROUPINGS + 2] = 5.0; // 4-sim
            }
        }
        let mut wts_lg = vec![-6.0_f64; n_b * NUM_WRITTEN_TS];
        for b in 0..n_b {
            wts_lg[b * NUM_WRITTEN_TS + if b < 16 { 3 } else { 0 }] = 5.0;
        }
        let mut oct_p = Vec::with_capacity(n_b * 3);
        let mut oct_lg_ref = Vec::with_capacity(n_b * 3);
        for _ in 0..n_b {
            oct_p.extend_from_slice(&[0.01, 0.98, 0.01]);
            oct_lg_ref.extend_from_slice(&[-5.0, 5.0, -5.0]);
        }
        let init_dbs: Vec<usize> = (0..16).step_by(2).chain((16..n_b).step_by(4)).collect();
        let init_grid = BeatGridV2::new(
            b_seq.clone(),
            init_dbs,
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 16,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            100.0,
            vec![0.9; n_b],
            Vec::new(),
            BTreeMap::new(),
        );
        let preds = BeatMetrePredsView {
            n_beats: n_b,
            downbeat_logits: Some(&db_lg),
            downbeat_probs: Some(&db_p),
            grouping_logits: Some((&grp_lg, NUM_PULSE_GROUPINGS)),
            grouping_probs: None,
            written_ts_logits: Some((&wts_lg, NUM_WRITTEN_TS)),
            written_ts_probs: None,
            octave_logits: Some((&oct_lg_ref, 3)),
            octave_probs: Some((&oct_p, 3)),
            ..BeatMetrePredsView::default()
        };
        let mut chg_probs = vec![0.02_f64; n_b * 10];
        chg_probs[16 * 10] = 0.85;
        let m1_in = M1RefinerInputs {
            ts_change_probs: Some(&chg_probs),
            n_event_frames: Some(n_b * 20),
            written_ts_logits: None,
            timeline_origin_sec: 0.0,
        };
        let mut cfg_bm = BeatMetreRefinerConfig::default();
        cfg_bm.metre_change_cost = 12.0;
        let ref_grid = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &m1_in,
            &[],
            &cfg_bm,
            Some(&notes),
            None,
        )
        .unwrap();
        assert_eq!(ref_grid.metre_segments.len(), 2);
        assert_eq!(ref_grid.metre_segments[0].written_ts_id, 3); // 6/8
        assert_eq!(ref_grid.metre_segments[0].end_bar, 8);
        assert_eq!(ref_grid.metre_segments[1].written_ts_id, 0); // 4/4

        // 4. Disputed windows, Model 2 metrics, rerank & written-scale sibling switch
        let sc_bm = score_candidate_grid_with_beat_metre(&ref_grid, &preds, 1.0, 0.35, 0.50, 0.35);
        assert!(sc_bm.is_finite());

        let homo_24 = BeatGridV2::new(
            (0..32).map(|i| i as f64 * 0.5).collect(),
            (0..32).step_by(2).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 16,
                pulse_grouping_id: 0, // 2-sim
                written_ts_id: 2,     // 2/4
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9; 32],
            Vec::new(),
            BTreeMap::new(),
        );
        let sel = select_best_written_scale_sibling(
            &notes,
            &[],
            &homo_24,
            Some("primary"),
            &M1PriorInputs::default(),
            &RerankConfig::default(),
            0.05,
            |_wins, sibs| {
                Ok(sibs
                    .iter()
                    .map(|g| {
                        let is_22 = g.metre_segments[0].written_ts_id == 4;
                        Model2GridMetrics {
                            mean_onset_nll: if is_22 { 0.3 } else { 1.4 },
                            fallback_rate: 0.01,
                            extreme_subdiv_rate: 0.01,
                            scale_probs: Some(if is_22 {
                                [0.02, 0.96, 0.02]
                            } else {
                                [0.05, 0.30, 0.65]
                            }),
                        }
                    })
                    .collect())
            },
        )
        .unwrap();
        assert_eq!(sel.decision.unwrap().to_ts, "2/2");

        let g_alt = sel.chosen_grid.unwrap();
        let cands = [
            RerankCandidate {
                grid: &homo_24,
                hypothesis_kind: Some("primary"),
            },
            RerankCandidate {
                grid: &g_alt,
                hypothesis_kind: Some("written_ts_2/2"),
            },
        ];
        let (best_i, diags) = rerank_beatgrids_with_model2(
            &notes,
            &[],
            &cands,
            Some(&[0.0, 0.0]),
            None,
            None,
            &M1PriorInputs::default(),
            &RerankConfig::default(),
            |_wins, _w| {
                Ok(vec![
                    Model2GridMetrics {
                        mean_onset_nll: 1.4,
                        fallback_rate: 0.01,
                        extreme_subdiv_rate: 0.01,
                        scale_probs: Some([0.05, 0.30, 0.65]),
                    },
                    Model2GridMetrics {
                        mean_onset_nll: 0.3,
                        fallback_rate: 0.01,
                        extreme_subdiv_rate: 0.01,
                        scale_probs: Some([0.02, 0.96, 0.02]),
                    },
                ])
            },
        )
        .unwrap();
        assert_eq!(best_i, 1);
        assert_eq!(diags[0].rank, 1);
        assert_eq!(diags[0].hypothesis_kind, "written_ts_2/2");

        // Regression check: a NaN candidate score must never outrank a finite candidate.
        let (best_non_nan, nan_diags) = rerank_beatgrids_with_model2(
            &notes,
            &[],
            &cands,
            Some(&[0.0, 0.0]),
            None,
            None,
            &M1PriorInputs::default(),
            &RerankConfig::default(),
            |_wins, _w| {
                Ok(vec![
                    Model2GridMetrics {
                        mean_onset_nll: 1.4,
                        fallback_rate: 0.01,
                        extreme_subdiv_rate: 0.01,
                        scale_probs: Some([0.05, 0.30, 0.65]),
                    },
                    Model2GridMetrics {
                        mean_onset_nll: f64::NAN,
                        fallback_rate: 0.01,
                        extreme_subdiv_rate: 0.01,
                        scale_probs: Some([0.02, 0.96, 0.02]),
                    },
                ])
            },
        )
        .unwrap();
        assert_eq!(best_non_nan, 0);
        assert!(nan_diags[0].total_score.is_finite());
        assert!(nan_diags[1].total_score.is_nan());

        let sel_nan = select_best_written_scale_sibling(
            &notes,
            &[],
            &homo_24,
            Some("primary"),
            &M1PriorInputs::default(),
            &RerankConfig::default(),
            0.05,
            |_wins, sibs| {
                Ok(sibs
                    .iter()
                    .map(|g| {
                        let is_22 = g.metre_segments[0].written_ts_id == 4;
                        Model2GridMetrics {
                            mean_onset_nll: if is_22 { f64::NAN } else { 1.4 },
                            fallback_rate: 0.01,
                            extreme_subdiv_rate: 0.01,
                            scale_probs: Some([0.05, 0.30, 0.65]),
                        }
                    })
                    .collect())
            },
        )
        .unwrap();
        assert!(sel_nan.decision.is_none());
    }

    #[test]
    fn test_contiguous_written_ts_tempo_scale_and_tap_lock_fixes() {
        // 1. Contiguous WrittenTs spans (2/4 -> 2/2 and 3/4 -> 4/4) whose boundary T lands inside a beat/bar
        //    must succeed in both reconcile_beats_semi_markov and refine_grid_with_beat_metre, while
        //    sub-beat conflicts on the same beat continue to fail closed.
        let (n_f, n_tok, ev, ibi, sub, mut grp, mut wts, chg) =
            synthetic_4_4_emissions(24, 0.50, 2, 2);
        // Set first 11 beats (~0.5..6.0s) to 2-sim (0) and remaining to 2-sim (0), boundary T=4.35s
        // falls strictly inside beat [4.0, 4.5)!
        for tok in 0..n_tok {
            for g in 0..NUM_PULSE_GROUPINGS {
                grp[tok * NUM_PULSE_GROUPINGS + g] = -3.0;
            }
            grp[tok * NUM_PULSE_GROUPINGS] = 3.5; // 2-sim
            for w in 0..NUM_WRITTEN_TS {
                wts[tok * NUM_WRITTEN_TS + w] = -4.0;
            }
            wts[tok * NUM_WRITTEN_TS + 2] = 2.0; // 2/4
        }
        let view = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            subframe: &sub,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &chg,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let cfg = ReconcilerConfig::default();

        let contig_same_grp = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(4.35),
                value: LockValue::Int(2), // 2/4
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 4.35,
                end_time_sec: None,
                value: LockValue::Int(4), // 2/2
            },
        ];
        let g_same = reconcile_beats_semi_markov(&view, &contig_same_grp, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_same, &contig_same_grp, None, 0, None, false));

        // Contiguous cross-grouping transition (3/4 -> 4/4 at T=4.35s) through DP + BeatMetre
        let contig_cross_grp = [
            UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 0.0,
                end_time_sec: Some(4.35),
                value: LockValue::Int(1), // 3-sim
            },
            UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 4.35,
                end_time_sec: None,
                value: LockValue::Int(2), // 4-sim
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(4.35),
                value: LockValue::Int(1), // 3/4
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 4.35,
                end_time_sec: None,
                value: LockValue::Int(0), // 4/4
            },
        ];
        let g_cross = reconcile_beats_semi_markov(&view, &contig_cross_grp, &cfg, None).unwrap();
        assert!(respects_user_locks(
            &g_cross,
            &contig_cross_grp,
            None,
            0,
            None,
            false
        ));
        let n_bc = g_cross.beats_sec.len();
        let db_p = vec![0.5_f64; n_bc];
        let db_lg = vec![0.0_f64; n_bc];
        let bm_grp = vec![0.0_f64; n_bc * NUM_PULSE_GROUPINGS];
        let bm_wts = vec![0.0_f64; n_bc * NUM_WRITTEN_TS];
        let mut oct_p = Vec::with_capacity(n_bc * 3);
        let mut oct_lg = Vec::with_capacity(n_bc * 3);
        for _ in 0..n_bc {
            oct_p.extend_from_slice(&[0.05, 0.90, 0.05]);
            oct_lg.extend_from_slice(&[-3.0, 3.0, -3.0]);
        }
        let bm_preds = BeatMetrePredsView {
            n_beats: n_bc,
            downbeat_logits: Some(&db_lg),
            downbeat_probs: Some(&db_p),
            grouping_logits: Some((&bm_grp, NUM_PULSE_GROUPINGS)),
            grouping_probs: None,
            written_ts_logits: Some((&bm_wts, NUM_WRITTEN_TS)),
            written_ts_probs: None,
            octave_logits: Some((&oct_lg, 3)),
            octave_probs: Some((&oct_p, 3)),
            ..BeatMetrePredsView::default()
        };
        let ts_chg_f = vec![0.02_f64; n_tok];
        let m1_in = M1RefinerInputs {
            ts_change_probs: Some(&ts_chg_f),
            n_event_frames: Some(n_f),
            written_ts_logits: None,
            timeline_origin_sec: 0.0,
        };
        let bm_ref = refine_grid_with_beat_metre(
            &g_cross,
            &bm_preds,
            &m1_in,
            &contig_cross_grp,
            &BeatMetreRefinerConfig::default(),
            None,
            None,
        )
        .unwrap();
        assert!(respects_user_locks(
            &bm_ref,
            &contig_cross_grp,
            None,
            0,
            None,
            false
        ));

        // Sub-beat conflict strictly inside an actual beat [6.00, 6.50) must still fail closed
        // in both reconcile_beats_semi_markov and refine_grid_with_beat_metre.
        let subbeat_conflict = [
            UserOverrideLock {
                kind: LockKind::Beat,
                time_sec: 6.00,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::Beat,
                time_sec: 6.50,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 6.00,
                end_time_sec: Some(6.20),
                value: LockValue::Int(1),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 6.22,
                end_time_sec: Some(6.45),
                value: LockValue::Int(0),
            },
        ];
        assert!(reconcile_beats_semi_markov(&view, &subbeat_conflict, &cfg, None).is_err());
        assert!(refine_grid_with_beat_metre(
            &g_cross,
            &bm_preds,
            &m1_in,
            &subbeat_conflict,
            &BeatMetreRefinerConfig::default(),
            None,
            None,
        )
        .is_err());

        // Overlapping incompatible WrittenTs must return false from respects_user_locks
        assert!(!respects_user_locks(
            &g_cross,
            &subbeat_conflict,
            None,
            0,
            None,
            false
        ));

        // 2. Truncated open-ended TempoScale grid must fail respects_user_locks against full reference_grid
        let full_ref = BeatGridV2::new(
            (0..60).map(|i| 0.5 * (i as f64)).collect(),
            (0..60).step_by(4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 15,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9; 60],
            Vec::new(),
            BTreeMap::new(),
        );
        let trunc_grid = BeatGridV2::new(
            (0..8).map(|i| 0.25 * (i as f64)).collect(),
            (0..8).step_by(4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            240.0,
            vec![0.9; 8],
            Vec::new(),
            BTreeMap::new(),
        );
        let ts_open = [UserOverrideLock {
            kind: LockKind::TempoScale,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Float(2.0),
        }];
        assert!(!respects_user_locks(
            &trunc_grid,
            &ts_open,
            None,
            0,
            Some(&full_ref),
            false
        ));

        // 3. Bar-1 fast tap (Downbeat + Beat2 > max_delta bins faster than opening IBI) must succeed
        // Put Beat1 at 0.50s and Beat2 at 0.72s (0.22s = 11 frames, bin 10 vs 0.65s bin 25 -> dist 15 > 5)
        let mut ev_tap = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev_tap[f * 3] = 0.90;
            ev_tap[f * 3 + 1] = 0.08;
            ev_tap[f * 3 + 2] = 0.02;
        }
        let ibi_slow_center = 24.0 + 12.0 * (0.65_f64 / 0.625).log2();
        let mut soft_slow = [0.0_f32; NUM_IBI_BINS];
        let mut s_sum = 0.0_f64;
        for (k, sl) in soft_slow.iter_mut().enumerate() {
            let d = (k as f64 - ibi_slow_center) / 0.7;
            let v = (-0.5 * d * d).exp();
            *sl = v as f32;
            s_sum += v;
        }
        for sl in &mut soft_slow {
            *sl /= s_sum as f32;
        }
        let mut ibi_tap = vec![0.0_f32; n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            ibi_tap[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_slow);
        }
        for k in 0..45 {
            let f = ((0.5 + k as f64 * 0.22) * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                ev_tap[f * 3] = 0.15;
                ev_tap[f * 3 + 1] = 0.70;
                ev_tap[f * 3 + 2] = 0.15;
            }
        }
        let tap_view = EmissionsView {
            event_probs: &ev_tap,
            ibi_probs: &ibi_tap,
            subframe: &sub,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &chg,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let tap_locks = [
            UserOverrideLock {
                kind: LockKind::Downbeat,
                time_sec: 0.50,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::Beat,
                time_sec: 0.72,
                end_time_sec: None,
                value: LockValue::None,
            },
        ];
        let g_tap = reconcile_beats_semi_markov(&tap_view, &tap_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_tap, &tap_locks, None, 0, None, false));

        // 4. Boundary-tolerance continuous grouping/WTS match (beat 10ms before boundary T=4.01s),
        //    mid-piece Downbeat lock (>5s) preserving opening beats, and skipped sub-beat WTS span.
        let (n_f4, n_tok4, ev4, ibi4, sub4, grp4, wts4, chg4) =
            synthetic_4_4_emissions(24, 0.50, 2, 0); // beats at 0.5, 1.0, ..., 4.0, 4.5, ...
        let view4 = EmissionsView {
            event_probs: &ev4,
            ibi_probs: &ibi4,
            subframe: &sub4,
            grouping_logits: &grp4,
            written_ts_logits: &wts4,
            ts_change_probs: &chg4,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f4,
            n_tok: n_tok4,
            n_wts_tok: n_tok4,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let boundary_locks = [
            UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 0.0,
                end_time_sec: Some(4.01),
                value: LockValue::Int(1), // 3-sim
            },
            UserOverrideLock {
                kind: LockKind::Grouping,
                time_sec: 4.01,
                end_time_sec: None,
                value: LockValue::Int(2), // 4-sim
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(4.01),
                value: LockValue::Int(1), // 3/4
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 4.01,
                end_time_sec: None,
                value: LockValue::Int(0), // 4/4
            },
        ];
        let g_bnd = reconcile_beats_semi_markov(&view4, &boundary_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_bnd, &boundary_locks, None, 0, None, false));

        let mid_db_lock = [UserOverrideLock {
            kind: LockKind::Downbeat,
            time_sec: 7.50,
            end_time_sec: None,
            value: LockValue::None,
        }];
        let g_mid_db = reconcile_beats_semi_markov(&view4, &mid_db_lock, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_mid_db, &mid_db_lock, None, 0, None, false));
        assert!(
            g_mid_db.beats_sec[0] < 1.5,
            "mid-piece downbeat lock dropped opening beats: b[0]={}",
            g_mid_db.beats_sec[0]
        );

        let beats_half: Vec<f64> = (1..=20).map(|i| 0.5 * (i as f64)).collect();
        let subbeat_spans = [(0.0, 4.05, 2), (4.05, 4.20, 6), (4.20, 12.0, 0)];
        let bw = assign_beat_written_ts_locks(&beats_half, &subbeat_spans);
        assert!(bw.iter().all(|s| s.len() <= 1));
        assert_eq!(bw[7], std::collections::BTreeSet::from([2])); // beat at 4.0s stays 2 without conflicting with skipped [4.05, 4.20)
        let subbeat_locks = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(4.05),
                value: LockValue::Int(2),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 4.05,
                end_time_sec: Some(4.20),
                value: LockValue::Int(6),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 4.20,
                end_time_sec: None,
                value: LockValue::Int(0),
            },
        ];
        let g_sub = reconcile_beats_semi_markov(&view4, &subbeat_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_sub, &subbeat_locks, None, 0, None, false));

        // 5. Mid-piece tail overlap into a matched WTS span without covering b_lo must NOT pull b_lo
        //    into the later WTS (e.g. Scriabin 1-sim -> 6/8 gap), while an outer-anchored beat spanning
        //    two interior short bars cleanly keeps the outer WTS without a false conflict.
        let tail_beats = [1.0, 2.0, 3.0];
        let bw_tail = assign_beat_written_ts_locks(&tail_beats, &[(1.99, 5.0, 3)]);
        assert!(bw_tail[0].is_empty()); // beat at 1.0..2.0 has only 10ms tail overlap with matched [1.99, 5.0)
        assert_eq!(bw_tail[1], std::collections::BTreeSet::from([3]));

        let outer_beats = [2.0, 5.0, 6.0];
        let outer_spans = [(0.5, 2.4, 3), (2.4, 3.2, 12), (3.2, 4.0, 3), (4.0, 7.0, 12)];
        let bw_outer = assign_beat_written_ts_locks(&outer_beats, &outer_spans);
        assert!(bw_outer.iter().all(|s| s.len() <= 1));
        assert_eq!(bw_outer[0], std::collections::BTreeSet::from([3]));
    }

    #[test]
    fn test_codex_review_lock_regressions() {
        let cfg = ReconcilerConfig::default();

        // 1. P1#1: [0, 1.5) 4/4, [1.5, 2.0) 4/8, [2.0, end) 4/4 with Downbeat(0.0) converges via retry,
        //    and unresolvable WTS conflicts fail closed instead of returning Ok(noncompliant grid).
        let (n_f, n_tok, ev, ibi, sub, grp, mut wts, chg) =
            synthetic_4_4_emissions(16, 0.50, 2, 0);
        // Zero-based 0.5s beats: shift ev by -1 beat? No, synthetic_4_4_emissions places beats at 0.5, 1.0, ...,
        // so shift lock boundaries to beat-grid coordinates [0, 2.0), [2.0, 2.5), [2.5, None) after DB(0.5):
        let view = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            subframe: &sub,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &chg,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let p1_locks = [
            UserOverrideLock {
                kind: LockKind::Downbeat,
                time_sec: 0.5,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(2.0),
                value: LockValue::Int(0), // 4/4 (beats 0.5, 1.0, 1.5)
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 2.0,
                end_time_sec: Some(2.5),
                value: LockValue::Int(14), // 4/8 (single beat 2.0)
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 2.5,
                end_time_sec: None,
                value: LockValue::Int(0), // 4/4 (beats 2.5..)
            },
        ];
        let g_p1 = reconcile_beats_semi_markov(&view, &p1_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_p1, &p1_locks, None, 0, None, false));
        assert_eq!(g_p1.segment_at_beat(3).written_ts_id, 14);
        assert_eq!(g_p1.segment_at_beat(4).written_ts_id, 0);

        // Even with huge phase_resync_cost, retry Downbeat locks must converge & pass respects_user_locks;
        // genuine sub-beat WTS conflicts must fail closed instead of returning Ok(noncompliant).
        let mut strict_cfg = cfg;
        strict_cfg.phase_resync_cost = 1e9;
        let g_p1_strict = reconcile_beats_semi_markov(&view, &p1_locks, &strict_cfg, None).unwrap();
        assert!(respects_user_locks(&g_p1_strict, &p1_locks, None, 0, None, false));
        let infeasible_wts = [
            UserOverrideLock {
                kind: LockKind::Beat,
                time_sec: 1.0,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::Beat,
                time_sec: 1.5,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.0,
                end_time_sec: Some(1.2),
                value: LockValue::Int(14),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.2,
                end_time_sec: Some(1.4),
                value: LockValue::Int(0),
            },
        ];
        assert!(reconcile_beats_semi_markov(&view, &infeasible_wts, &cfg, None).is_err());

        // 2. P1#2: Candidate [0..2s] vs ref [2.0..6.0s] with require_tempo_evidence=true and no emissions -> false
        let cand_short = BeatGridV2::new(
            vec![0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75],
            vec![0, 4],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            240.0,
            vec![0.9; 7],
            Vec::new(),
            BTreeMap::new(),
        );
        let ref_late = BeatGridV2::new(
            vec![2.0, 2.75, 3.5, 4.25, 5.0],
            vec![0, 4],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            80.0,
            vec![0.9; 5],
            Vec::new(),
            BTreeMap::new(),
        );
        let t_out = [UserOverrideLock {
            kind: LockKind::TempoScale,
            time_sec: 0.0,
            end_time_sec: Some(1.75),
            value: LockValue::Float(3.0),
        }];
        assert!(!respects_user_locks(
            &cand_short,
            &t_out,
            None,
            0,
            Some(&ref_late),
            true
        ));

        // 3. P2#1: Short 4s 0.5x lock over 0.4s reference surrounded by 1.0s reference stays near 0.8s (not 2.0s)
        let mut ref_beats = Vec::new();
        let mut cur_t = 0.5_f64;
        for _ in 0..10 {
            ref_beats.push(cur_t);
            cur_t += 1.0;
        }
        // Fast section 10.5..14.5 with 0.4s beats
        let mut f_t = cur_t;
        while f_t < 14.5 {
            ref_beats.push(f_t);
            f_t += 0.4;
        }
        let mut s_t = f_t;
        for _ in 0..10 {
            ref_beats.push(s_t);
            s_t += 1.0;
        }
        let n_p2 = ((s_t + 1.0) * FRAME_RATE_HZ) as usize;
        let ibi_p2: Vec<f32> = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_p2 * NUM_IBI_BINS];
        // Make fast span peaked at 0.4s IBI (bin ~ 16)
        let mut ibi_p2 = ibi_p2;
        let k_04 = (24.0 + 12.0 * (0.4_f64 / 0.625).log2()).round() as usize;
        for f in (10 * 50)..=(15 * 50).min(n_p2 - 1) {
            for b in 0..NUM_IBI_BINS {
                ibi_p2[f * NUM_IBI_BINS + b] = if b == k_04 { 0.85 } else { 0.15 / 48.0 };
            }
        }
        let ref_short_grid = BeatGridV2::new(
            ref_beats.clone(),
            vec![0],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 1,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            60.0,
            vec![0.9; ref_beats.len()],
            Vec::new(),
            BTreeMap::new(),
        );
        let ref_bins = crate::reconcile::api::build_ref_ibi_bin_per_frame(
            &ibi_p2,
            n_p2,
            &[(10 * 50, 15 * 50, 0.5)],
            &ref_short_grid,
        )
        .unwrap()
        .0;
        // Center of 0.4s / 0.5 = 0.8s -> bin ~ 24 + 12*log2(0.8/0.625) ≈ 28.3 (NOT 2.0s bin ~ 44!)
        let mid_k = ref_bins[12 * 50];
        assert!(mid_k.is_finite() && (mid_k - 28.3).abs() < 1.5, "got {mid_k}");

        // 4. P2#2: WrittenTs(0, 2.0, 4/4) + isolated orphan WrittenTs(2.1, 2.3, 3/4) cleanly succeeds
        let p2_orphan_locks = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(2.0),
                value: LockValue::Int(0), // 4/4
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 2.1,
                end_time_sec: Some(2.3),
                value: LockValue::Int(1), // 3/4 (beats at 2.0..2.5)
            },
        ];
        let g_p2_orf = reconcile_beats_semi_markov(&view, &p2_orphan_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(&g_p2_orf, &p2_orphan_locks, None, 0, None, false));

        // 5. P2#3: Standalone resolve_written_ts_per_segment rejects conflicting WTS within a fixed bar
        wts.fill(-4.0);
        for tok in 0..n_tok {
            wts[tok * NUM_WRITTEN_TS] = 2.0;
        }
        let standalone_conflict = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(1.0),
                value: LockValue::Int(14), // beats 0.5 (and 1.0?) -> make exact beats 0.5, 1.0 vs 1.5, 2.0
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.5,
                end_time_sec: Some(2.5),
                value: LockValue::Int(0),
            },
        ];
        assert!(resolve_written_ts_per_segment(
            &[0.5, 1.0, 1.5, 2.0],
            &[0],
            &[2],
            &wts,
            n_tok,
            NUM_WRITTEN_TS,
            &standalone_conflict,
            &cfg,
            Some(n_f),
        )
        .is_err());

        // 6. P3: k=1 with peaked 2.0x lock attributes owned_ref call to tempo_ref_dp_calls
        let (n_f3, n_t3, mut ev3, mut ibi3, sub3, grp3, wts3, chg3) =
            synthetic_4_4_emissions(20, 0.25, 2, 0);
        for f in 0..n_f3 {
            ev3[f * 3] = 0.15;
            ev3[f * 3 + 1] = 0.70;
            ev3[f * 3 + 2] = 0.15;
        }
        let k_05 = (24.0 + 12.0 * (0.5_f64 / 0.625).log2()).round() as usize;
        for f in 0..n_f3 {
            for b in 0..NUM_IBI_BINS {
                ibi3[f * NUM_IBI_BINS + b] = if b == k_05 { 0.85 } else { 0.15 / 48.0 };
            }
        }
        let view3 = EmissionsView {
            event_probs: &ev3,
            ibi_probs: &ibi3,
            subframe: &sub3,
            grouping_logits: &grp3,
            written_ts_logits: &wts3,
            ts_change_probs: &chg3,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f3,
            n_tok: n_t3,
            n_wts_tok: n_t3,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let ts_2x = [UserOverrideLock {
            kind: LockKind::TempoScale,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Float(2.0),
        }];
        let (_hyps_k1, stats_k1) =
            reconcile_beats_topk_with_stats(&view3, None, 1, &ts_2x, &cfg, None, true).unwrap();
        assert_eq!(stats_k1.primary_dp_calls, 1);
        assert_eq!(stats_k1.tempo_ref_dp_calls, 1);

        // 7. Follow-up Codex P3: out-of-range grouping/written_ts IDs return Err cleanly.
        assert!(crate::reconcile::locks::check_conflicting_overlapping_span_locks(
            &[(0.0, 2.0, NUM_PULSE_GROUPINGS)],
            &[],
            &[],
        )
        .is_err());
        assert!(crate::reconcile::locks::check_conflicting_overlapping_span_locks(
            &[],
            &[(0.0, 2.0, NUM_WRITTEN_TS)],
            &[],
        )
        .is_err());

        // 8. Follow-up Codex P1#1: unmatched confined orphan + non-confined sibling preserves orphan.
        let bw_p1_orphan = assign_beat_written_ts_locks(
            &[1.0, 2.0, 3.0],
            &[(2.1, 2.3, 1), (2.4, 1e9, 0)],
        );
        assert_eq!(bw_p1_orphan[1], std::collections::BTreeSet::from([1]));
        assert_eq!(bw_p1_orphan[2], std::collections::BTreeSet::from([0]));
        let bw_p1_both_unmatched = assign_beat_written_ts_locks(
            &[1.0, 2.0, 3.0],
            &[(2.1, 2.3, 1), (2.4, 2.6, 0)],
        );
        assert_eq!(
            bw_p1_both_unmatched[1],
            std::collections::BTreeSet::from([0, 1])
        );

        // 9. Follow-up Codex P1#2: opening WTS split [0, 1.5) 4/8 + [1.5, None) 4/4 without Downbeat(0.5)
        let (n_f_o, n_tok_o, ev_o, ibi_o, sub_o, grp_o, wts_o, chg_o) =
            synthetic_4_4_emissions(16, 0.50, 2, 0);
        let view_open = EmissionsView {
            event_probs: &ev_o,
            ibi_probs: &ibi_o,
            subframe: &sub_o,
            grouping_logits: &grp_o,
            written_ts_logits: &wts_o,
            ts_change_probs: &chg_o,
            phase_sc: None,
            subbeat_probs: None,
            n_frames: n_f_o,
            n_tok: n_tok_o,
            n_wts_tok: n_tok_o,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let open_split_locks = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 0.0,
                end_time_sec: Some(1.5),
                value: LockValue::Int(14),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.5,
                end_time_sec: None,
                value: LockValue::Int(0),
            },
        ];
        let g_open_split =
            reconcile_beats_semi_markov(&view_open, &open_split_locks, &cfg, None).unwrap();
        assert!(respects_user_locks(
            &g_open_split,
            &open_split_locks,
            None,
            0,
            None,
            false
        ));
        assert_eq!(g_open_split.segment_at_beat(0).written_ts_id, 14);
        assert_eq!(g_open_split.segment_at_beat(2).written_ts_id, 0);

        // 10. Follow-up Codex P2#1: standalone resolve_written_ts_per_segment rejects overlapping
        //     conflicting spans even when their beat assignments don't share a single beat index.
        let standalone_span_overlap = [
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.1,
                end_time_sec: Some(1.8),
                value: LockValue::Int(14),
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: 1.2,
                end_time_sec: Some(2.5),
                value: LockValue::Int(0),
            },
        ];
        assert!(resolve_written_ts_per_segment(
            &[0.5, 1.0, 2.0, 3.0],
            &[0],
            &[0],
            &wts,
            n_tok,
            NUM_WRITTEN_TS,
            &standalone_span_overlap,
            &cfg,
            Some(n_f),
        )
        .is_err());

        // 11. Follow-up Codex P2#2: open-ended TempoScale on 1-beat degenerate grid returns false.
        let one_beat_grid = BeatGridV2::new(
            vec![0.5],
            vec![0],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 1,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9],
            Vec::new(),
            BTreeMap::new(),
        );
        assert!(!respects_user_locks(
            &one_beat_grid,
            &ts_2x,
            None,
            0,
            None,
            false
        ));

        // 12. Follow-up Codex P1#3: disjoint ref_grid inside broad TempoScale span does not count as
        //     shared reference overlap; falls back to base emissions (0.5s / 0.25s = 2.0 -> true).
        let cand_fast_early = BeatGridV2::new(
            vec![0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75],
            vec![0, 4],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            240.0,
            vec![0.9; 7],
            Vec::new(),
            BTreeMap::new(),
        );
        let ref_fast_disjoint = BeatGridV2::new(
            vec![4.0, 4.25, 4.50, 4.75, 5.0],
            vec![0, 4],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            240.0,
            vec![0.9; 5],
            Vec::new(),
            BTreeMap::new(),
        );
        let ts_2x_broad = [UserOverrideLock {
            kind: LockKind::TempoScale,
            time_sec: 0.0,
            end_time_sec: Some(6.0),
            value: LockValue::Float(2.0),
        }];
        let ibi3_f64: Vec<f64> = ibi3.iter().map(|&x| x as f64).collect();
        assert!(respects_user_locks(
            &cand_fast_early,
            &ts_2x_broad,
            Some(&ibi3_f64),
            n_f3,
            Some(&ref_fast_disjoint),
            false
        ));
    }

    #[test]
    fn bar_phase_resync_inert_and_lock_feasibility() {
        // 88 beats of 4/4: 12 bars (0..48) at phase 0, then 10 bars (50..88) shifted by +2 beats
        // so phase-0 constant metre (12 matching DBs) strictly dominates phase-2 (10 matching DBs).
        let n_b = 88usize;
        let beats_sec: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();
        let mut db_p = vec![0.02_f64; n_b];
        for b in (0..48).step_by(4).chain((50..n_b).step_by(4)) {
            db_p[b] = 0.94;
        }
        let db_lg: Vec<f64> = db_p.iter().map(|&p| (p / (1.0 - p)).ln()).collect();
        let mut grp_lg = vec![-6.0_f64; n_b * NUM_PULSE_GROUPINGS];
        let mut wts_lg = vec![-6.0_f64; n_b * NUM_WRITTEN_TS];
        for b in 0..n_b {
            grp_lg[b * NUM_PULSE_GROUPINGS + 2] = 5.0; // 4-sim
            wts_lg[b * NUM_WRITTEN_TS] = 5.0; // 4/4
        }
        let oct_p: Vec<f64> = (0..n_b).flat_map(|_| [0.01, 0.98, 0.01]).collect();
        let oct_lg: Vec<f64> = (0..n_b).flat_map(|_| [-5.0, 5.0, -5.0]).collect();
        let preds = BeatMetrePredsView {
            n_beats: n_b,
            downbeat_logits: Some(&db_lg),
            downbeat_probs: Some(&db_p),
            grouping_logits: Some((&grp_lg, NUM_PULSE_GROUPINGS)),
            grouping_probs: None,
            written_ts_logits: Some((&wts_lg, NUM_WRITTEN_TS)),
            written_ts_probs: None,
            octave_logits: Some((&oct_lg, 3)),
            octave_probs: Some((&oct_p, 3)),
            ..BeatMetrePredsView::default()
        };
        let init_grid = BeatGridV2::new(
            beats_sec.clone(),
            (0..n_b).step_by(4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 22,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9; n_b],
            Vec::new(),
            BTreeMap::new(),
        );
        let m1_empty = M1RefinerInputs::default();

        // Default config (bar_phase_resync_cost=28.0) recovers beat 50 phase slip cleanly
        let cfg_on = BeatMetreRefinerConfig::default();
        let g_resync = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &m1_empty,
            &[],
            &cfg_on,
            None,
            None,
        )
        .unwrap();
        assert!(g_resync.downbeat_indices.contains(&44));
        assert!(g_resync.downbeat_indices.contains(&50));
        assert_eq!(g_resync.debug.get("bm_dp_dropped_post_refine").copied(), Some(0.0));

        // Setting 1e9 or INFINITY disables paid resync (falls back to single constant 4/4 phase 0)
        for &off_cost in &[1e9_f64, f64::INFINITY] {
            let mut cfg_off = cfg_on;
            cfg_off.bar_phase_resync_cost = off_cost;
            let g_off = refine_grid_with_beat_metre(
                &init_grid,
                &preds,
                &m1_empty,
                &[],
                &cfg_off,
                None,
                None,
            )
            .unwrap();
            assert!(!g_off.downbeat_indices.contains(&50));
            assert_eq!(g_off.downbeat_indices, (0..n_b).step_by(4).collect::<Vec<_>>());
        }

        // Tail lock in the final 3 bars must converge cleanly without InfeasibleLocks
        let tail_locks = [UserOverrideLock {
            kind: LockKind::Downbeat,
            time_sec: beats_sec[n_b - 2],
            end_time_sec: None,
            value: LockValue::None,
        }];
        let g_tail = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &m1_empty,
            &tail_locks,
            &cfg_on,
            None,
            None,
        )
        .unwrap();
        assert!(respects_user_locks(&g_tail, &tail_locks, None, 0, None, false));

        // Prefix/pickup + wts_spans lock converges cleanly and honors written TS
        let wts_locks = [
            UserOverrideLock {
                kind: LockKind::Downbeat,
                time_sec: beats_sec[2],
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: beats_sec[2],
                end_time_sec: Some(beats_sec[47]),
                value: LockValue::Int(0), // 4/4
            },
            UserOverrideLock {
                kind: LockKind::WrittenTs,
                time_sec: beats_sec[50],
                end_time_sec: None,
                value: LockValue::Int(1), // 3/4
            },
        ];
        let g_split_in = init_grid;
        let g_wts = refine_grid_with_beat_metre(
            &g_split_in,
            &preds,
            &m1_empty,
            &wts_locks,
            &cfg_on,
            None,
            None,
        )
        .unwrap();
        assert!(respects_user_locks(&g_wts, &wts_locks, None, 0, None, false));
        assert_eq!(g_wts.segment_at_beat(2).written_ts_id, 0);
        assert_eq!(g_wts.segment_at_beat(50).written_ts_id, 1);
    }

    #[test]
    fn qpb_scale_repair_candidates_and_selection() {
        let cfg = QpbScaleRepairConfig::default();

        // Ambiguous p_half ≈ p_dbl (0.46 vs 0.46) must not trigger
        assert_eq!(detect_qpb_scale_direction([0.46, 0.08, 0.46], &cfg), None);
        assert_eq!(
            detect_qpb_scale_direction([0.80, 0.15, 0.05], &cfg),
            Some(QpbScaleDirection::Half)
        );
        assert_eq!(
            detect_qpb_scale_direction([0.05, 0.15, 0.80], &cfg),
            Some(QpbScaleDirection::Double)
        );
        assert_eq!(detect_qpb_scale_direction([f64::NAN, 0.5, 0.5], &cfg), None);

        // Build 2/2 homogeneous grid with 1-beat pickup so beat 1 aligns 4/4 downbeats!
        let n_b = 16usize;
        let mut is_db4 = vec![false; n_b];
        for i in (1..n_b).step_by(4) {
            is_db4[i] = true;
        }
        let log_db: Vec<f64> = (0..n_b)
            .map(|i| if is_db4[i] { -0.05 } else { -3.5 })
            .collect();
        let log_not_db: Vec<f64> = (0..n_b)
            .map(|i| if is_db4[i] { -3.5 } else { -0.05 })
            .collect();
        let g22 = BeatGridV2::new(
            (0..n_b).map(|i| i as f64 * 0.5).collect(),
            (1..n_b).step_by(2).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 8,
                pulse_grouping_id: 0, // 2-sim
                written_ts_id: 4,     // 2/2
                quarters_per_beat: 2.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            1,
            120.0,
            vec![0.9; n_b],
            Vec::new(),
            BTreeMap::new(),
        );

        let cands_22 = build_qpb_scale_candidates(
            &g22,
            &log_db,
            &log_not_db,
            QpbScaleDirection::Half,
            NUM_WRITTEN_TS,
        );
        assert_eq!(cands_22.len(), 2);
        assert_eq!(cands_22[0].tag, "2/2->4/4");
        assert!(cands_22[0].preserves_bar_quarters);
        assert_eq!(cands_22[0].grid.pickup_beats, 1);
        assert_eq!(cands_22[0].grid.downbeat_indices, vec![1, 5, 9, 13]);
        assert_eq!(cands_22[1].tag, "2/2->2/4");
        assert!(!cands_22[1].preserves_bar_quarters);

        let mut bm_wts_logits = vec![-2.0_f64; n_b * NUM_WRITTEN_TS];
        for b in 0..n_b {
            bm_wts_logits[b * NUM_WRITTEN_TS + 4] = 2.0; // 2/2 slight BM prior
            bm_wts_logits[b * NUM_WRITTEN_TS] = 2.5; // 4/4
            bm_wts_logits[b * NUM_WRITTEN_TS + 2] = 2.5; // 2/4
        }

        // Guard rejects p_1x_c = 0.60 (< 0.65 min_p1x_new) even if +0.45 gain over p_1x_0 = 0.15
        assert!(select_qpb_scale_candidate(
            &g22,
            [0.80, 0.15, 0.05],
            &cands_22,
            &[Some([0.30, 0.60, 0.10]), Some([0.30, 0.60, 0.10])],
            &bm_wts_logits,
            NUM_WRITTEN_TS,
            &log_db,
            &log_not_db,
            &cfg,
        )
        .is_none());

        // Guard rejects small gain (< +0.20) when p_1x_0 = 0.50 -> 0.68
        assert!(select_qpb_scale_candidate(
            &g22,
            [0.48, 0.50, 0.02],
            &cands_22,
            &[Some([0.28, 0.68, 0.04]), Some([0.28, 0.68, 0.04])],
            &bm_wts_logits,
            NUM_WRITTEN_TS,
            &log_db,
            &log_not_db,
            &cfg,
        )
        .is_none());

        // Tied p_1x_c = 0.90 selects 2/2->4/4 via bar-quarters preservation + DB tie-break
        let (chosen_44, dec_44) = select_qpb_scale_candidate(
            &g22,
            [0.80, 0.15, 0.05],
            &cands_22,
            &[Some([0.05, 0.90, 0.05]), Some([0.05, 0.90, 0.05])],
            &bm_wts_logits,
            NUM_WRITTEN_TS,
            &log_db,
            &log_not_db,
            &cfg,
        )
        .expect("should select 4/4");
        assert_eq!(dec_44.to_ts, "4/4");
        assert_eq!(dec_44.tag, "2/2->4/4");
        assert_eq!(chosen_44.debug.get("qpb_scale_repaired"), Some(&1.0));

        // 4/4 Double builds 4/4->2/2 with preserves_bar_quarters=true
        let g44 = &cands_22[0].grid;
        let cands_44 = build_qpb_scale_candidates(
            g44,
            &log_db,
            &log_not_db,
            QpbScaleDirection::Double,
            NUM_WRITTEN_TS,
        );
        assert_eq!(cands_44.len(), 1);
        assert_eq!(cands_44[0].tag, "4/4->2/2");
        assert!(cands_44[0].preserves_bar_quarters);

        // 6/4 Half builds 6/4->6/8 (false) and 6/4->12/8 (true)
        let g64 = BeatGridV2::new(
            (0..n_b).map(|i| i as f64 * 0.5).collect(),
            (0..n_b).step_by(2).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 8,
                pulse_grouping_id: 3, // 2-cmp
                written_ts_id: 10,    // 6/4
                quarters_per_beat: 3.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9; n_b],
            Vec::new(),
            BTreeMap::new(),
        );
        let cands_64 = build_qpb_scale_candidates(
            &g64,
            &log_db,
            &log_not_db,
            QpbScaleDirection::Half,
            NUM_WRITTEN_TS,
        );
        assert_eq!(cands_64.len(), 2);
        assert_eq!(cands_64[0].tag, "6/4->6/8");
        assert!(!cands_64[0].preserves_bar_quarters);
        assert_eq!(cands_64[1].tag, "6/4->12/8");
        assert!(cands_64[1].preserves_bar_quarters);
    }

    #[test]
    fn resolve_comparable_dp_norms_unequal_lengths_all_branches() {
        let mk_grid = |n_beats: usize, dbg: BTreeMap<String, f64>| -> BeatGridV2 {
            BeatGridV2::new(
                (0..n_beats).map(|i| i as f64 * 0.5).collect(),
                (0..n_beats).step_by(4).collect(),
                vec![MetreSegment {
                    start_bar: 0,
                    end_bar: (n_beats / 4) as i32,
                    pulse_grouping_id: 2,
                    written_ts_id: 0,
                    quarters_per_beat: 1.0,
                    runner_up_ts_id: None,
                    ts_margin: 1.0,
                }],
                0,
                120.0,
                vec![0.9; n_beats],
                Vec::new(),
                dbg,
            )
        };

        // Branch 1: explicit dp_scores normalized by each candidate's own beat count
        let g16 = mk_grid(16, BTreeMap::new());
        let g32 = mk_grid(32, BTreeMap::new());
        let norms_explicit = resolve_comparable_dp_norms(&[&g16, &g32], Some(&[-16.0, -64.0]), true);
        assert!((norms_explicit[0] - (-1.0)).abs() < 1e-12);
        assert!((norms_explicit[1] - (-2.0)).abs() < 1e-12);
        let raw_explicit = resolve_comparable_dp_norms(&[&g16, &g32], Some(&[-16.0, -64.0]), false);
        assert_eq!(raw_explicit, vec![-16.0, -64.0]);

        // Branch 2: all_have_comp_tot
        let mut d16 = BTreeMap::new();
        d16.insert("comparable_dp_score".to_string(), -32.0);
        let mut d32 = BTreeMap::new();
        d32.insert("comparable_dp_score".to_string(), -32.0);
        let gc16 = mk_grid(16, d16);
        let gc32 = mk_grid(32, d32);
        let norms_comp = resolve_comparable_dp_norms(&[&gc16, &gc32], None, true);
        assert!((norms_comp[0] - (-2.0)).abs() < 1e-12);
        assert!((norms_comp[1] - (-1.0)).abs() < 1e-12);

        // Branch 3: fallback (comparable_dp_score_per_beat preferred; else dp_score / own n_b)
        let mut f16 = BTreeMap::new();
        f16.insert("comparable_dp_score_per_beat".to_string(), -1.5);
        let mut f32 = BTreeMap::new();
        f32.insert("dp_score".to_string(), -96.0);
        let gf16 = mk_grid(16, f16);
        let gf32 = mk_grid(32, f32);
        let norms_fb = resolve_comparable_dp_norms(&[&gf16, &gf32], None, true);
        assert!((norms_fb[0] - (-1.5)).abs() < 1e-12);
        assert!((norms_fb[1] - (-3.0)).abs() < 1e-12);
    }

    #[test]
    fn downbeat_logit_bias_shifts_refine_probs_and_validates_calibration() {
        let n_b = 16usize;
        let beats: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();
        let db_lg = vec![0.0_f64; n_b];
        let grp_lg = vec![0.0_f64; n_b * NUM_PULSE_GROUPINGS];
        let wts_lg = vec![0.0_f64; n_b * NUM_WRITTEN_TS];
        let oct_p: Vec<f64> = (0..n_b).flat_map(|_| [0.05, 0.90, 0.05]).collect();
        let preds = BeatMetrePredsView {
            n_beats: n_b,
            downbeat_logits: Some(&db_lg),
            downbeat_probs: None,
            grouping_logits: Some((&grp_lg, NUM_PULSE_GROUPINGS)),
            grouping_probs: None,
            written_ts_logits: Some((&wts_lg, NUM_WRITTEN_TS)),
            written_ts_probs: None,
            octave_logits: None,
            octave_probs: Some((&oct_p, 3)),
            ..BeatMetrePredsView::default()
        };

        let (p_uncal, _) = resolve_downbeat_probs_calibrated(&preds, 0.0, 1.0).unwrap();
        let (p_bias, _) =
            resolve_downbeat_probs_calibrated(&preds, -std::f64::consts::LN_2, 1.0).unwrap();
        assert!((p_uncal[0] - 0.5).abs() < 1e-12);
        // sigmoid(-ln(2)) = 1 / (1 + 2) = 1/3
        assert!((p_bias[0] - (1.0 / 3.0)).abs() < 1e-12);

        // Verify refine_grid_with_beat_metre shifts bm_const_score under downbeat_logit_bias = -LN_2
        let init_grid = BeatGridV2::new(
            beats,
            vec![0, 4, 8, 12],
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
            vec![0.9; n_b],
            Vec::new(),
            BTreeMap::new(),
        );
        let cfg_uncal = BeatMetreRefinerConfig::default();
        let cfg_bias = BeatMetreRefinerConfig {
            downbeat_logit_bias: -std::f64::consts::LN_2,
            downbeat_logit_temp: 1.0,
            ..BeatMetreRefinerConfig::default()
        };
        let g_uncal = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &cfg_uncal,
            None,
            None,
        )
        .unwrap();
        let g_bias = refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &cfg_bias,
            None,
            None,
        )
        .unwrap();
        assert!(g_bias.debug["bm_const_score"] > g_uncal.debug["bm_const_score"]);
        // Input preds remain unmutated (logits still 0.0)
        assert_eq!(preds.downbeat_logits.unwrap()[0], 0.0);
        // Legacy debug key bm_recommended_octave_scale is removed
        assert!(!g_uncal.debug.contains_key("bm_recommended_octave_scale"));

        // Invalid calibration rejected in refine_grid_with_beat_metre
        for bad_temp in [0.0, -1.0, f64::NAN] {
            let bad_cfg = BeatMetreRefinerConfig {
                downbeat_logit_temp: bad_temp,
                ..BeatMetreRefinerConfig::default()
            };
            assert!(refine_grid_with_beat_metre(
                &init_grid,
                &preds,
                &M1RefinerInputs::default(),
                &[],
                &bad_cfg,
                None,
                None,
            )
            .is_err());
        }
        let bad_bias_cfg = BeatMetreRefinerConfig {
            downbeat_logit_bias: f64::INFINITY,
            ..BeatMetreRefinerConfig::default()
        };
        assert!(refine_grid_with_beat_metre(
            &init_grid,
            &preds,
            &M1RefinerInputs::default(),
            &[],
            &bad_bias_cfg,
            None,
            None,
        )
        .is_err());
    }
}

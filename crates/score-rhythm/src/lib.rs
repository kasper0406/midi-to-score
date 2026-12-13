//! Deterministic beat & metre reconciliation, opening-phase resolution, short-piece fallback,
//! and beat-level octave confidence aggregation.

pub mod beat_metre;
pub mod confidence;
pub mod fallback;
pub mod opening;
pub mod reconcile;
pub mod topk;

pub use beat_metre::{
    contiguous_bar_runs, decode_octave_viterbi_and_locks, evaluate_octave_repair_acceptance,
    extract_beat_ts_change_peaks, extract_local_beat_onset_stats, log_softmax_rows_f64,
    prepare_octave_repair_pass2, refine_grid_with_beat_metre, refine_metre_boundaries_locally,
    repair_grid_local_octaves_two_pass, resolve_downbeat_probs, resolve_probs_2d,
    score_candidate_grid_with_beat_metre, softmax_rows_f64, BeatMetrePredsView,
    BeatMetreRefinerConfig, LocalBeatOnsetStats, M1RefinerInputs, OctaveRepairPlan,
    BM_DP_GROUPINGS, OCTAVE_DOUBLE, OCTAVE_HALF, OCTAVE_ONE,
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
    align_global_bar_phase, build_beat_grid_v2, build_missed_beat_prefix, compute_tok_stride,
    dominant_segment, downbeat_overlap_ratio, frames_to_coarse_bin, huber, is_distinct_grid,
    parse_user_locks, point_recall, reconcile_beats_semi_markov, reconcile_beats_topk,
    reconcile_beats_topk_with_stats, reconcile_beats_with_opening_parity, reconcile_dp_core,
    resolve_written_ts_per_segment, respects_user_locks, score_beatgrid_under_emissions,
    subtract_intervals, BeatGridHypothesis, DpInvocationStats, EmissionsView, FloatElem,
    ParsedUserLocks, ReconcileDpOutput, ReconcilerConfig, ReconcilerError, COARSE_BRIDGE_BLOCK,
    DP_GROUPINGS, MAX_FERMATA_FRAMES, MAX_IBI_FRAMES, MIN_IBI_FRAMES,
    WRITTEN_TS_DEFAULT_GROUPING_ID,
};
pub use topk::{
    aggregate_candidate_window_metrics, beat_sequence_key, blake2b_128,
    compute_beat_metre_candidate_score, compute_model2_grid_metrics_from_logits,
    detect_disputed_time_span, extract_mean_written_ts_log_probs, grid_written_ts_log_prior,
    has_finite_scale_evidence, parse_scale_probs, rerank_beatgrids_with_model2,
    resolve_comparable_dp_norms, scale_mismatch_penalty, select_best_written_scale_sibling,
    select_disputed_note_windows, select_representative_note_windows, slice_pedals_for_notes,
    CandidateRerankDiagnostic, DisputedGridRef, M1PriorInputs, Model1WrittenTsSummary,
    Model2GridMetrics, NotePedalWindow, RerankCandidate, RerankConfig, WrittenScaleDecision,
    WrittenScaleSelection,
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

        // 2. Octave Viterbi decoding -> TempoScale locks and non-overlapping midpoint clamping
        let n_oct_b = 12usize;
        let beats_oct: Vec<f64> = (0..n_oct_b).map(|i| i as f64 * 0.5).collect();
        let mut oct_lg = Vec::with_capacity(n_oct_b * 3);
        for i in 0..n_oct_b {
            if i < 6 {
                oct_lg.extend_from_slice(&[5.0, -4.0, -4.0]); // 0.5x -> scale 2.0
            } else {
                oct_lg.extend_from_slice(&[-4.0, -4.0, 5.0]); // 2x -> scale 0.5
            }
        }
        let (oct_path, oct_locks) =
            decode_octave_viterbi_and_locks(&beats_oct, &oct_lg, 3, 4, 1.5, 0.0, 0.5, 0.10);
        assert_eq!(oct_path[..6], [OCTAVE_HALF; 6]);
        assert_eq!(oct_path[6..], [OCTAVE_DOUBLE; 6]);
        assert_eq!(oct_locks.len(), 2);
        assert_eq!(oct_locks[0].value, LockValue::Float(2.0));
        assert_eq!(oct_locks[1].value, LockValue::Float(0.5));
        assert!(oct_locks[0].end_time_sec.unwrap() <= oct_locks[1].time_sec + 1e-9);

        // 3. refine_grid_with_beat_metre (6/8 -> 4/4 boundary + local boundary refinement + written TS)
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
}

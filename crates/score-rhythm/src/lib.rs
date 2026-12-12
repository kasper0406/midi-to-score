//! Deterministic beat & metre reconciliation, opening-phase resolution, short-piece fallback,
//! and beat-level octave confidence aggregation.

pub mod confidence;
pub mod fallback;
pub mod opening;
pub mod reconcile;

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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use score_domain::events::NoteEvent;
    use score_domain::grid::BeatGridV2;
    use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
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
}

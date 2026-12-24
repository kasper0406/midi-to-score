//! Feature builders and overlap window stitching for Model 1, BeatMetre, and Model 2.

pub mod beat_metre;
pub mod m1;
pub mod m2;
#[path = "m2/pass2_extra.rs"]
pub mod m2_pass2_extra;
pub mod stitching;

use crate::m1::frames::normalize_zero_f32;

/// Row-major dense `f32` 2D feature matrix `[rows, cols]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixF32 {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl MatrixF32 {
    /// Allocate a zero-initialized `[rows, cols]` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0_f32; rows * cols],
            rows,
            cols,
        }
    }

    /// Construct from an existing row-major `Vec<f32>`.
    pub fn from_vec(data: Vec<f32>, rows: usize, cols: usize) -> score_domain::ScoreResult<Self> {
        if data.len() != rows * cols {
            return Err(score_domain::ScoreError::InvalidArgument(format!(
                "MatrixF32 length {} does not match shape ({rows}, {cols})",
                data.len()
            )));
        }
        Ok(Self { data, rows, cols })
    }

    /// Immutable slice for row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Mutable slice for row `r`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Read element `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    /// Write element `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f32) {
        self.data[r * self.cols + c] = val;
    }

    /// Normalize `-0.0` entries to `+0.0` across the entire buffer.
    pub fn normalize_neg_zero(&mut self) {
        for v in &mut self.data {
            *v = normalize_zero_f32(*v);
        }
    }
}

pub use beat_metre::{
    bidirectional_lag_cosine, extract_beat_sync_features, extract_bm_rich_138,
    fill_m1_summary_features, normalize_timeline_origin_sec, plan_beat_metre_windows,
    round_decimal_9, softmax_rows_f32, softmax_rows_f64_to_f32, stitch_beat_metre_predictions,
    stitch_beat_metre_predictions_with_phase, wts_denom_buckets, BeatMetrePredictions,
    BeatMetreWindowBatch, BeatMetreWindowPlan, BM_NUM_PHASE_CLASSES, M1SummaryInput,
};
pub use m1::{
    build_model1_targets, compute_cluster_index_periodicity, compute_slow_comb_6,
    compute_stream_ioi_and_bt, encode_piece_frames, encode_piece_frames_with_dim,
    extract_event_clusters_window_v14, extract_global_context_frames,
    extract_global_context_frames_70, ibi_sec_to_soft_target, model1_global_slice_bounds,
    model1_window_slice_bounds, slice_model1_global_window, slice_model1_window,
    EventClusterWindow, GlobalContextWindow, GlobalSliceBounds, Model1Targets, Model1Window,
    WindowSliceBounds,
};
pub use m2::{
    encode_note_window_features, encode_note_window_features_for_grid, extract_note_grid_inputs,
    NoteGridInputs, NoteWindowFeatures,
};
pub use m2_pass2_extra::{
    build_dev_window_pass2_extra, build_pass2_extra_features, compute_pass1_uncertainty_5,
    slice_pass2_window_extras, Pass2ExtraAux,
};
pub use stitching::{
    apply_m1_calibration_once, apply_m1_event_bias_once, batch_pad_bucket, blend_m1_emissions_log_domain,
    build_model2_pass1_plan, finalize_stitched_voice_log_probs, plan_model1_long_windows,
    plan_model1_starts, plan_model1_windows, plan_model1_windows_v13, plan_model2_pass2_batches,
    plan_model2_starts, stitch_model1_predictions, stitch_model1_v13_55, stitch_model1_v14_log_55,
    stitch_model2_pass1_predictions, stitch_model2_pass2_predictions, Model1LongWindowPlan,
    Model1StitchedPredictions, Model1StitchedPredictions55, Model1WindowBatch,
    Model1WindowBatchV13, Model1WindowOutputs, Model1WindowPlan, Model1WindowPlanV13,
    Model2Pass1Batch, Model2Pass1Plan, Model2Pass1Stitched, Model2Pass2Batch, Model2Pass2Stitched,
};

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::vocabulary::{
        EVENT_DOWNBEAT, EVENT_NO_EVENT, EVENT_OTHER_BEAT, FRAME_RATE_HZ, M1_GLOBAL_DIM,
        M1_GLOBAL_STRIDE, M1_GLOBAL_TOKENS, M1_INPUT_DIM, M1_INPUT_DIM_V7, M1_STRIDE,
        M1_WINDOW_FRAMES, M2_PASS1_DIM, M2_WINDOW_NOTES, NUM_IBI_BINS,
    };
    use score_domain::{BeatGridV2, MetreSegment, NoteEvent, PedalInterval, TimeSignature};
    use std::collections::BTreeMap;

    #[test]
    fn encode_piece_frames_edge_cases_and_held_boundaries() {
        // Empty piece -> >= 16 frames, valid/pedal/sem flags, finite, no -0.0
        let empty = encode_piece_frames(&[], &[], -0.0, false, None, true);
        assert!(empty.rows >= 16 && empty.cols == M1_INPUT_DIM_V7);
        for f in 0..empty.rows {
            assert_eq!(empty.get(f, 176), 1.0);
            assert_eq!(empty.get(f, 178), 0.0);
            assert_eq!(empty.get(f, 179), 0.0);
        }
        assert!(empty.data.iter().all(|v| v.is_finite() && !(v.is_sign_negative() && *v == 0.0)));

        // Held note/pedal before t=0 preserves occupancy/sustain without fake frame-0 onset
        let held_notes = vec![
            NoteEvent {
                onset_sec: -0.5,
                offset_sec: 0.3,
                pitch: 60,
                velocity: 80,
                note_id: "h0".into(),
            },
            NoteEvent {
                onset_sec: 0.6,
                offset_sec: f64::NAN,
                pitch: 64,
                velocity: 80,
                note_id: "i1".into(),
            },
            NoteEvent {
                onset_sec: 0.8,
                offset_sec: 1.0,
                pitch: 120, // out of 88-key range
                velocity: 80,
                note_id: "hi".into(),
            },
        ];
        let held_pedals = vec![PedalInterval {
            onset_sec: -0.4,
            offset_sec: 0.5,
            value: 0.9,
        }];
        let x_held = encode_piece_frames(&held_notes, &held_pedals, 0.0, true, Some(1.5), false);
        assert_eq!(x_held.cols, M1_INPUT_DIM);
        assert_eq!(x_held.get(0, 60 - 21), 0.0);
        assert!(x_held.get(0, 88 + 60 - 21) > 0.9);
        assert!((x_held.get(0, 177) - 0.9).abs() < 1e-6);
        assert_eq!(x_held.get(0, 180), 0.0);
        assert!(x_held.data.iter().all(|v| v.is_finite()));
        // Out-of-range pitch note at 0.8s (frame 40) has no 88-key onset, but increases onset rate ch 203
        assert_eq!(x_held.get(40, 189), 0.0);
        assert!(x_held.get(40, 203) > 0.0);

        // Single-onset chord stays finite and non-zero on rate ch 203
        let single_chord = vec![
            NoteEvent {
                onset_sec: 0.5,
                offset_sec: 1.5,
                pitch: 60,
                velocity: 80,
                note_id: "c0".into(),
            },
            NoteEvent {
                onset_sec: 0.51,
                offset_sec: 1.5,
                pitch: 64,
                velocity: 80,
                note_id: "c1".into(),
            },
        ];
        let x_one = encode_piece_frames(&single_chord, &[], 0.0, true, None, true);
        assert!(x_one.data.iter().all(|v| v.is_finite()));
        assert!(x_one.get(25, 203) > 0.0);
    }

    #[test]
    fn cluster_periodicity_detects_waltz_lag3_under_rubato() {
        let make_waltz = |warped: bool| -> Vec<NoteEvent> {
            let mut notes = Vec::new();
            let mut t = 0.25_f64;
            for i in 0..48 {
                let step = i % 3;
                if step == 0 {
                    notes.push(NoteEvent {
                        onset_sec: t,
                        offset_sec: t + 0.35,
                        pitch: 43,
                        velocity: 98,
                        note_id: format!("b{i}"),
                    });
                    notes.push(NoteEvent {
                        onset_sec: t + 0.005,
                        offset_sec: t + 0.35,
                        pitch: 67,
                        velocity: 88,
                        note_id: format!("m{i}"),
                    });
                } else {
                    notes.push(NoteEvent {
                        onset_sec: t,
                        offset_sec: t + 0.20,
                        pitch: 60,
                        velocity: if step == 1 { 62 } else { 58 },
                        note_id: format!("c1_{i}"),
                    });
                    notes.push(NoteEvent {
                        onset_sec: t + 0.004,
                        offset_sec: t + 0.20,
                        pitch: 64,
                        velocity: if step == 1 { 60 } else { 56 },
                        note_id: format!("c2_{i}"),
                    });
                }
                let dt = if warped {
                    0.40 * (1.0 + 0.45 * (2.0 * std::f64::consts::PI * (i as f64) / 11.0).sin())
                } else {
                    0.40
                };
                t += dt;
            }
            notes
        };

        let x272 = encode_piece_frames(&make_waltz(false), &[], 0.0, true, None, false);
        let x284_s = encode_piece_frames(&make_waltz(false), &[], 0.0, true, None, true);
        let x284_w = encode_piece_frames(&make_waltz(true), &[], 0.0, true, None, true);
        assert_eq!(x272.cols, M1_INPUT_DIM);
        assert_eq!(x284_s.cols, M1_INPUT_DIM_V7);
        for f in 0..x272.rows {
            assert_eq!(&x284_s.row(f)[..M1_INPUT_DIM], x272.row(f));
        }

        let mean_lag = |mat: &MatrixF32, lag_idx: usize| -> f64 {
            let lo = 100usize;
            let hi = mat.rows - 100;
            let sum: f64 = (lo..hi).map(|f| mat.get(f, M1_INPUT_DIM + lag_idx) as f64).sum();
            sum / ((hi - lo) as f64)
        };
        assert!(mean_lag(&x284_s, 2) > mean_lag(&x284_s, 0));
        assert!(mean_lag(&x284_s, 2) > mean_lag(&x284_s, 1));
        assert!(mean_lag(&x284_s, 2) > mean_lag(&x284_s, 3));
        assert!(mean_lag(&x284_w, 2) > mean_lag(&x284_w, 0));
        assert!(mean_lag(&x284_w, 2) > mean_lag(&x284_w, 1));
        assert!(mean_lag(&x284_w, 2) > mean_lag(&x284_w, 3));
    }

    #[test]
    fn stream_ioi_and_cluster_periodicity_validation() {
        assert!(compute_stream_ioi_and_bt(&[0.0], &[0.5, 0.6], 10, &[0; 10], &[1; 10], 0.038).is_err());
        assert!(compute_stream_ioi_and_bt(&[0.0, 0.5], &[0.5, 0.6], 4, &[2, 0, 0, 0], &[1, 1, 1, 1], 0.038).is_err());
        let (z_ioi, z_bt) = compute_stream_ioi_and_bt(&[0.1], &[0.5], 8, &[0; 8], &[1; 8], 0.038).unwrap();
        assert_eq!(z_ioi, vec![0.0; 8]);
        assert_eq!(z_bt, vec![0.0; 8]);

        let cp_short = compute_cluster_index_periodicity(
            &[0.1, 0.5, 0.9],
            &[0.5, 0.5, 0.5],
            &[60.0, 62.0, 64.0],
            &[0.4, 0.4, 0.4],
            &[0.4, 0.4, 0.4],
            &[0.0, 0.5],
            12,
        )
        .unwrap();
        assert!(cp_short.data.iter().all(|&v| v == 0.0));
        assert!(compute_cluster_index_periodicity(&[0.1], &[0.5, 0.6], &[60.0], &[0.4], &[0.4], &[0.0], 12).is_err());
    }

    #[test]
    fn targets_and_window_slicing_boundaries() {
        let empty_t = build_model1_targets::<&str>(0, &[], &[], &[], &[], false);
        assert_eq!(empty_t.num_frames, 0);
        assert_eq!(empty_t.num_tokens, 0);
        assert!(empty_t.ibi_soft.is_none());

        // Beats with bR unreliable span and compound->simple TS change
        let beats: Vec<f64> = (0..12).map(|k| 1.0 + 0.6 * (k as f64)).collect();
        let dbs = vec![1.0, 2.2, 3.4, 5.8];
        let btypes = vec!["db", "b", "db", "b", "bR", "bR", "b", "b", "db", "b", "b", "b"];
        let tss = vec![
            (0.0, TimeSignature { numerator: 6, denominator: 8 }, Some(2)),
            (beats[6], TimeSignature { numerator: 4, denominator: 4 }, Some(4)),
        ];
        let num_frames = ((beats.last().unwrap() + 2.0) * FRAME_RATE_HZ).ceil() as usize;
        let tgts = build_model1_targets(num_frames, &beats, &dbs, &btypes, &tss, true);

        assert_eq!(tgts.event[(1.0 * FRAME_RATE_HZ).round() as usize], EVENT_DOWNBEAT as i32);
        assert_eq!(tgts.event[(1.6 * FRAME_RATE_HZ).round() as usize], EVENT_OTHER_BEAT as i32);
        // Leading/trailing tails masked out
        assert_eq!(tgts.event_mask[0], 0.0);
        assert_eq!(tgts.event_mask[num_frames - 1], 0.0);
        // bR frame masked out
        let br_f = (beats[4] * FRAME_RATE_HZ).round() as usize;
        assert_eq!(tgts.event_mask[br_f], 0.0);
        assert_eq!(tgts.event[br_f], EVENT_NO_EVENT as i32);
        // ibi_soft row sums to 1.0 at reliable beat[1]
        let b1_f = (beats[1] * FRAME_RATE_HZ).round() as usize;
        let soft_sum: f32 = tgts.ibi_soft.as_ref().unwrap().row(b1_f).iter().sum();
        assert!((soft_sum - 1.0).abs() < 1e-5);
        assert_eq!(tgts.ibi_soft.as_ref().unwrap().cols, NUM_IBI_BINS);
        // Compound subbeat pulse at 1/3 and 2/3 between beats[0] and beats[1]
        let sb_third = ((beats[0] + (1.0 / 3.0) * 0.6) * FRAME_RATE_HZ).round() as usize;
        assert_eq!(tgts.subbeat[sb_third], 1.0);
        // ts_change peaks near beats[6]
        let chg_tok = ((beats[6] * FRAME_RATE_HZ / (M1_STRIDE as f64)).floor() as usize).min(tgts.num_tokens - 1);
        assert!(tgts.ts_change[chg_tok] > 0.9);

        // Negative odd start_frame snaps down (-3 -> -4) cleanly
        let x_full = MatrixF32::zeros(num_frames, M1_INPUT_DIM);
        let win = slice_model1_window(&x_full, Some(&tgts), -3, M1_WINDOW_FRAMES).unwrap();
        assert_eq!(win.x_win.rows, M1_WINDOW_FRAMES);
        assert_eq!(win.valid_mask[..4], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(win.valid_mask[4], 1.0);
        let wt = win.targets.unwrap();
        assert_eq!(wt.event.len(), M1_WINDOW_FRAMES);
        assert_eq!(wt.grouping.len(), M1_WINDOW_FRAMES / M1_STRIDE);
        assert_eq!(wt.event[4 + (1.0 * FRAME_RATE_HZ).round() as usize], EVENT_DOWNBEAT as i32);
    }

    #[test]
    fn global_context_pooling_and_window_slicing() {
        let mut x_full = MatrixF32::zeros(35, M1_INPUT_DIM);
        // Frame 34 is in bin 1 (valid frames 32..35 -> v_cnt = 3, NOT 32!)
        x_full.set(34, 0, 0.9); // A0 onset
        x_full.set(34, 88, 0.6); // A0 active -> mean across 3 frames = 0.2
        x_full.set(34, 177, 0.75); // pedal -> mean across 3 frames = 0.25
        let g = extract_global_context_frames(&x_full, M1_GLOBAL_STRIDE).unwrap();
        assert_eq!(g.rows, 2);
        assert_eq!(g.cols, M1_GLOBAL_DIM);
        // Key 0 is A0 (MIDI 21 -> pitch class 9)
        assert!((g.get(1, 9) - 0.9).abs() < 1e-6);
        assert!((g.get(1, 12 + 9) - 0.2).abs() < 1e-6);
        assert!((g.get(1, 32) - 0.25).abs() < 1e-6);

        let gw = slice_model1_global_window(Some(&g), 0, M1_WINDOW_FRAMES, M1_GLOBAL_TOKENS, M1_GLOBAL_STRIDE).unwrap();
        assert_eq!(gw.x_global.rows, M1_GLOBAL_TOKENS);
        assert_eq!(gw.x_global.cols, M1_GLOBAL_DIM);
        // center_g = (0 + 768) / 32 = 24; g_start = 24 - 96 = -72 -> dst 72..74 valid
        assert_eq!(gw.global_mask[71], 0.0);
        assert_eq!(gw.global_mask[72], 1.0);
        assert_eq!(gw.global_mask[73], 1.0);
        assert_eq!(gw.global_mask[74], 0.0);

        let gw_empty = slice_model1_global_window(None, 0, M1_WINDOW_FRAMES, M1_GLOBAL_TOKENS, M1_GLOBAL_STRIDE).unwrap();
        assert_eq!(gw_empty.x_global.cols, M1_GLOBAL_DIM);
        assert!(gw_empty.global_mask.iter().all(|&m| m == 0.0));
    }

    #[test]
    fn note_window_features_for_grid_and_stable_chord_ranks() {
        let grid = BeatGridV2::new(
            (0..12).map(|i| 0.5 * (i as f64)).collect(),
            vec![1, 5, 9],
            vec![
                MetreSegment {
                    start_bar: 0,
                    end_bar: 1,
                    pulse_grouping_id: 2,
                    written_ts_id: 0,
                    quarters_per_beat: 1.0,
                    runner_up_ts_id: None,
                    ts_margin: 0.0,
                },
                MetreSegment {
                    start_bar: 1,
                    end_bar: 3,
                    pulse_grouping_id: 3,
                    written_ts_id: 3,
                    quarters_per_beat: 1.5,
                    runner_up_ts_id: None,
                    ts_margin: 0.0,
                },
            ],
            1,
            120.0,
            vec![0.9; 12],
            vec![],
            BTreeMap::new(),
        );

        let mut notes: Vec<NoteEvent> = (0..24)
            .map(|k| NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.25,
                pitch: if k < 20 { 60 } else { 64 },
                velocity: 70 + (k % 30),
                note_id: format!("c{k}"),
            })
            .collect();
        notes.push(NoteEvent {
            onset_sec: 2.5, // beat 5 -> bar 2 -> 6/8 (pulse_grouping_id 3, qpb 1.5)
            offset_sec: 3.0,
            pitch: 48,
            velocity: 90,
            note_id: "b5".into(),
        });

        let out = encode_note_window_features_for_grid(
            &notes,
            &[PedalInterval {
                onset_sec: 0.0,
                offset_sec: 0.4,
                value: 1.0,
            }],
            &grid,
            0.0,
            M2_WINDOW_NOTES,
        )
        .unwrap();
        assert_eq!(out.features.rows, M2_WINDOW_NOTES);
        assert_eq!(out.features.cols, M2_PASS1_DIM);
        assert_eq!(out.mask[24], 1.0);
        assert_eq!(out.mask[25], 0.0);
        for k in 0..20 {
            assert!((out.features.get(k, 21) - (k as f32) / 23.0).abs() < 1e-6);
        }
        // Note 24 at beat 5: pulse_grouping_id == 3 -> one-hot at col 47+3 = 50, qpb=1.5 -> log2(1.5)
        assert_eq!(out.features.get(24, 50), 1.0);
        assert!((out.features.get(24, 46) - 1.5_f32.log2()).abs() < 1e-6);
        assert!((out.features.get(24, 57) - 0.9_f32).abs() < 1e-6);
    }

    #[test]
    fn constant_velocity_512_notes_and_half_frame_chroma_lag_rounding() {
        // 1. 512 constant-velocity (vel=100) notes must yield zero normalized velocity in channel 15
        let const_notes: Vec<NoteEvent> = (0..M2_WINDOW_NOTES)
            .map(|k| NoteEvent {
                onset_sec: 0.25 * (k as f64),
                offset_sec: 0.25 * (k as f64) + 0.15,
                pitch: 60 + ((k % 12) as i32),
                velocity: 100,
                note_id: format!("v{k}"),
            })
            .collect();
        let zeros = vec![0.0; M2_WINDOW_NOTES];
        let ones = vec![1.0; M2_WINDOW_NOTES];
        let gids = vec![2_i32; M2_WINDOW_NOTES];
        let feats = encode_note_window_features(
            &const_notes,
            &[],
            &zeros,
            &zeros,
            &ones,
            &gids,
            &ones,
            &ones,
            0.0,
            M2_WINDOW_NOTES,
        )
        .unwrap();
        for idx in 0..M2_WINDOW_NOTES {
            assert!(
                feats.features.get(idx, 15).abs() < 1e-7,
                "constant velocity ch15 non-zero at {idx}: {}",
                feats.features.get(idx, 15)
            );
        }

        // 2. Regular 0.33 s IOI -> 0.33_f32 * 50.0_f32 == 16.5_f32 -> lag 16 (0.5), whereas lag 17 gives 0.0
        let ioi_notes: Vec<NoteEvent> = (0..24)
            .map(|k| NoteEvent {
                onset_sec: (k as f64) * 0.33,
                offset_sec: (k as f64) * 0.33 + 0.01,
                pitch: if (k / 2) % 2 == 0 { 60 } else { 61 },
                velocity: 80,
                note_id: format!("i{k}"),
            })
            .collect();
        let x_ioi = encode_piece_frames(&ioi_notes, &[], 0.0, false, None, false);
        assert!(
            (x_ioi.get(176, 269) - 0.5_f32).abs() < 1e-6,
            "expected half-frame lag=16 similarity 0.5 at frame 176, got {}",
            x_ioi.get(176, 269)
        );
    }

    #[test]
    fn beat_metre_features_m1_summary_and_window_stitching() {
        use score_domain::vocabulary::{
            BM_FEATURE_DIM, BM_FEATURE_DIM_V4, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
        };
        let beats: Vec<f64> = (0..14).map(|i| 0.25 + 0.5 * (i as f64)).collect();
        let mut notes = Vec::new();
        for (i, &b) in beats.iter().enumerate() {
            for (j, &off) in [0.0_f64, 0.25].iter().enumerate() {
                notes.push(NoteEvent {
                    onset_sec: b + off,
                    offset_sec: b + off + 0.12,
                    pitch: 48 + (((i + j) % 24) as i32),
                    velocity: 70 + ((j * 10) as i32),
                    note_id: format!("n_{i}_{j}"),
                });
            }
        }
        let pedals = vec![PedalInterval {
            onset_sec: 0.2,
            offset_sec: 2.0,
            value: 0.85,
        }];

        // 1. Bidirectional lag cosine symmetry and zero-norm safety
        let sim = bidirectional_lag_cosine(&[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 4, 2, &[1, 2, 10])
            .unwrap();
        assert_eq!(sim.rows, 4);
        assert_eq!(sim.cols, 3);
        assert!((sim.get(0, 0) - 1.0).abs() < 1e-6);
        assert_eq!(sim.get(3, 2), 0.0);

        // 2. Beat-sync feature extraction (48 & 96 dims) + M1 summary + opening decay shift
        let mut ev_p = vec![0.1_f32; 500 * 3];
        for f in 0..500 {
            ev_p[f * 3 + 2] = 0.8;
        }
        let mut grp_lg = vec![0.0_f32; 250 * NUM_PULSE_GROUPINGS];
        for t in 0..250 {
            grp_lg[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let wts_lg = vec![0.0_f32; 250 * NUM_WRITTEN_TS];
        let sb_p = vec![0.5_f32; 500];
        let ibi_p = vec![1.0_f32 / (NUM_IBI_BINS as f32); 500 * NUM_IBI_BINS];
        let m1_in = M1SummaryInput {
            event_probs: Some((&ev_p, 500, 3)),
            grouping_logits: Some((&grp_lg, 250, NUM_PULSE_GROUPINGS)),
            written_ts_logits: Some((&wts_lg, 250, NUM_WRITTEN_TS)),
            subbeat_probs: Some(&sb_p),
            ibi_probs: Some((&ibi_p, 500, NUM_IBI_BINS)),
            ts_change_probs: None,
            timeline_origin_sec: 0.25,
        };
        let feats_v3 =
            extract_beat_sync_features(&notes, &pedals, &beats, Some(&m1_in), BM_FEATURE_DIM, 2)
                .unwrap();
        let feats_v4 = extract_beat_sync_features(
            &notes,
            &pedals,
            &beats,
            Some(&m1_in),
            BM_FEATURE_DIM_V4,
            2,
        )
        .unwrap();
        assert_eq!(feats_v3.rows, 14);
        assert_eq!(feats_v3.cols, 48);
        assert_eq!(feats_v4.cols, 96);
        assert_eq!(feats_v4.get(0, 32), 1.0);
        assert!((feats_v4.get(0, 33) - 0.8).abs() < 1e-6);
        assert_eq!(feats_v4.get(0, 93), 0.0);
        assert!((feats_v4.get(0, 73) - (-2.0_f32 / 4.0).exp()).abs() < 1e-6);

        // 3. Window planning + Hann overlap stitching reconstruction on constant logits
        let plan = plan_beat_metre_windows(&feats_v3, 8, 48, 2).unwrap();
        assert_eq!(plan.starts, vec![0, 4, 6]);
        assert_eq!(plan.batches.len(), 2);
        assert_eq!(plan.batches[0].pad_b, 2);
        assert_eq!(plan.batches[1].pad_b, 1);

        let n_win = plan.starts.len();
        let db_w = vec![1.25_f64; 8];
        let grp_w = vec![0.5_f64; 8 * NUM_PULSE_GROUPINGS];
        let wts_w = vec![0.25_f64; 8 * NUM_WRITTEN_TS];
        let oct_w = vec![0.0_f64; 8 * 3];
        let db_refs: Vec<&[f64]> = vec![db_w.as_slice(); n_win];
        let grp_refs: Vec<&[f64]> = vec![grp_w.as_slice(); n_win];
        let wts_refs: Vec<&[f64]> = vec![wts_w.as_slice(); n_win];
        let oct_refs: Vec<&[f64]> = vec![oct_w.as_slice(); n_win];
        let preds = stitch_beat_metre_predictions(
            14,
            8,
            &plan.starts,
            &db_refs,
            &grp_refs,
            &wts_refs,
            &oct_refs,
        )
        .unwrap();
        assert_eq!(preds.downbeat_logits.len(), 14);
        for &v in &preds.downbeat_logits {
            assert!((v - 1.25_f32).abs() < 1e-5);
        }
        assert_eq!(preds.octave_probs.rows, 14);
        assert!((preds.octave_probs.get(0, 1) - (1.0_f32 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn beat_metre_v7_128_features_parity_edge_lengths_and_invariants() {
        use score_domain::vocabulary::{
            BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, FRAME_RATE_HZ, M1_STRIDE, NUM_PULSE_GROUPINGS,
            NUM_WRITTEN_TS,
        };

        // 1. Edge sequence lengths (0, 1, 2, 7, 8, 15, 16, 1024, 1025)
        for &n_len in &[0_usize, 1, 2, 7, 8, 15, 16, 1024, 1025] {
            let beats: Vec<f64> = (0..n_len).map(|i| 0.5 * (i as f64)).collect();
            let mut notes = Vec::with_capacity(n_len);
            for (i, &b) in beats.iter().enumerate() {
                notes.push(NoteEvent {
                    onset_sec: b,
                    offset_sec: b + 0.25,
                    pitch: 60 + ((i % 12) as i32),
                    velocity: 80,
                    note_id: format!("n_{i}"),
                });
            }
            let n_tok = n_len.max(4) * 8;
            let ev_p = vec![0.3_f32; (n_tok * M1_STRIDE) * 3];
            let grp_lg = vec![0.0_f32; n_tok * NUM_PULSE_GROUPINGS];
            let wts_lg = vec![0.0_f32; n_tok * NUM_WRITTEN_TS];
            let ts_chg = vec![0.1_f32; n_tok];
            let m1_in = M1SummaryInput {
                event_probs: Some((&ev_p, n_tok * M1_STRIDE, 3)),
                grouping_logits: Some((&grp_lg, n_tok, NUM_PULSE_GROUPINGS)),
                written_ts_logits: Some((&wts_lg, n_tok, NUM_WRITTEN_TS)),
                subbeat_probs: None,
                ibi_probs: None,
                ts_change_probs: Some(&ts_chg),
                timeline_origin_sec: 0.0,
            };
            let feats_v4 = extract_beat_sync_features(
                &notes,
                &[],
                &beats,
                Some(&m1_in),
                BM_FEATURE_DIM_V4,
                0,
            )
            .unwrap();
            let feats_v7 = extract_beat_sync_features(
                &notes,
                &[],
                &beats,
                Some(&m1_in),
                BM_FEATURE_DIM_V7,
                0,
            )
            .unwrap();
            assert_eq!(feats_v7.rows, n_len);
            assert_eq!(feats_v7.cols, 128);
            for i in 0..n_len {
                for c in 0..128 {
                    assert!(feats_v7.get(i, c).is_finite());
                }
                for c in 0..96 {
                    assert_eq!(
                        feats_v7.get(i, c).to_bits(),
                        feats_v4.get(i, c).to_bits(),
                        "v4/v7 mismatch at row={i} col={c} for n_len={n_len}"
                    );
                }
            }
        }

        // 2. Bucket sums of 96..113 match 45..47, regime shift contrasts & opening ramp
        let n_b = 20;
        let origin = 1.0_f64;
        let beats: Vec<f64> = (0..n_b).map(|i| origin + 0.5 * (i as f64)).collect();
        let mut notes = Vec::new();
        for (i, &b) in beats.iter().enumerate() {
            let n_sub = if i < 10 { 1 } else { 4 };
            let pc_base = if i < 10 { 60 } else { 61 };
            for s in 0..n_sub {
                notes.push(NoteEvent {
                    onset_sec: b + (s as f64) * (0.5 / (n_sub as f64)),
                    offset_sec: b + (s as f64) * (0.5 / (n_sub as f64)) + 0.1,
                    pitch: pc_base + ((s % 2) as i32),
                    velocity: 80,
                    note_id: format!("m_{i}_{s}"),
                });
            }
        }
        // n_tok covers first 16 beats (0.0..8.0s at 0.04s/tok = 200 tokens -> max_tok_t = 7.96s)
        // Beat 19 (9.5s) sits well beyond token end to test out-of-range guard -> col[114] == 0.0
        let n_tok = 200_usize;
        let n_f = n_tok * M1_STRIDE;
        let ev_p = vec![0.25_f32; n_f * 3];
        let mut grp_lg = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        let mut wts_lg = vec![-3.0_f32; n_tok * NUM_WRITTEN_TS];
        let mut ts_chg = vec![0.0_f32; n_tok];
        let tok_10 = 125_usize; // 5.0s / (2 / 50Hz) = 125
        for t in 0..n_tok {
            if t < tok_10 {
                // Before beat 10 (5.0s -> tok 125): grouping 2, WTS 1
                grp_lg[t * NUM_PULSE_GROUPINGS + 2] = 4.0;
                wts_lg[t * NUM_WRITTEN_TS + 1] = 4.0;
            } else {
                // From beat 10 onward: grouping 3, WTS 6
                grp_lg[t * NUM_PULSE_GROUPINGS + 3] = 4.0;
                wts_lg[t * NUM_WRITTEN_TS + 6] = 4.0;
            }
        }
        // Spike at beat 10 (tok 125), plus trailing spike at last token 199 and NaN/clamping checks
        ts_chg[tok_10] = 1.4; // should clamp to 1.0
        ts_chg[tok_10 + 1] = f32::NAN;
        ts_chg[tok_10 - 1] = -0.2; // should clamp to 0.0
        ts_chg[n_tok - 1] = 0.9; // should NOT leak into out-of-range beat 19
        let tok_hop = (M1_STRIDE as f64) / FRAME_RATE_HZ;
        assert!(beats[19] - origin > ((n_tok - 1) as f64) * tok_hop + 0.50 + tok_hop);

        let m1_full = M1SummaryInput {
            event_probs: Some((&ev_p, n_f, 3)),
            grouping_logits: Some((&grp_lg, n_tok, NUM_PULSE_GROUPINGS)),
            written_ts_logits: Some((&wts_lg, n_tok, NUM_WRITTEN_TS)),
            subbeat_probs: None,
            ibi_probs: None,
            ts_change_probs: Some(&ts_chg),
            timeline_origin_sec: origin,
        };
        let feats_v4 = extract_beat_sync_features(
            &notes,
            &[],
            &beats,
            Some(&m1_full),
            BM_FEATURE_DIM_V4,
            5,
        )
        .unwrap();
        let feats_v7 = extract_beat_sync_features(
            &notes,
            &[],
            &beats,
            Some(&m1_full),
            BM_FEATURE_DIM_V7,
            5,
        )
        .unwrap();

        let buckets = wts_denom_buckets();
        for i in 0..n_b {
            for c in 0..96 {
                assert_eq!(feats_v7.get(i, c).to_bits(), feats_v4.get(i, c).to_bits());
            }
            for b_i in 0..3 {
                let mut sum_cls = 0.0_f64;
                for &cls_id in &buckets[b_i] {
                    sum_cls += feats_v7.get(i, 96 + cls_id) as f64;
                }
                assert!(
                    (sum_cls - (feats_v7.get(i, 45 + b_i) as f64)).abs() < 1e-5,
                    "bucket {b_i} mismatch at beat {i}"
                );
            }
            assert_eq!(feats_v7.get(i, 116), 1.0);
            let exp_ramp = (((i + 5) as f64) / 32.0).min(1.0) as f32;
            assert!((feats_v7.get(i, 127) - exp_ramp).abs() < 1e-6);
        }
        // Check out-of-range beat 19 is strictly 0.0 (never clamped to tok 99)
        assert_eq!(feats_v7.get(19, 114), 0.0);
        // Check beat 10 has clamped peak 1.0 and prominence 1.0
        assert_eq!(feats_v7.get(10, 114), 1.0);
        assert_eq!(feats_v7.get(10, 115), 1.0);
        // Check beat 0 has zero L/R boundary contrasts (|L| == 0)
        for c in 117..=126 {
            assert_eq!(feats_v7.get(0, c), 0.0);
        }
        // Check M1 & symbolic boundary signals peak cleanly and match exact L/R window math at beat 10
        assert!(feats_v7.get(10, 117) > 0.7);
        assert!(feats_v7.get(10, 119) > 0.7);
        assert!(feats_v7.get(10, 121) > 0.2);
        assert!(feats_v7.get(10, 123) > 0.1);
        assert!(feats_v7.get(10, 125) > 0.2);
        let mean_col = |col: usize, lo: usize, hi: usize| -> f64 {
            ((lo..hi).map(|idx| feats_v7.get(idx, col) as f64).sum::<f64>()) / ((hi - lo) as f64)
        };
        let exp_121 = (mean_col(21, 10, 14) - mean_col(21, 6, 10)).clamp(-2.0, 2.0) as f32;
        let exp_123 = (mean_col(4, 10, 14) - mean_col(4, 6, 10)).clamp(-2.0, 2.0) as f32;
        let exp_124 = (mean_col(4, 10, 18) - mean_col(4, 2, 10)).clamp(-2.0, 2.0) as f32;
        let exp_126 = (mean_col(0, 10, 14) - mean_col(0, 6, 10)).clamp(-1.5, 1.5) as f32;
        assert!((feats_v7.get(10, 121) - exp_121).abs() < 1e-6);
        assert!((feats_v7.get(10, 123) - exp_123).abs() < 1e-6);
        assert!((feats_v7.get(10, 124) - exp_124).abs() < 1e-6);
        assert!((feats_v7.get(10, 126) - exp_126).abs() < 1e-6);

        // 3. Prominence strict exclusion of [i-1, i, i+1]
        let mut ts_adj = vec![0.0_f32; n_tok];
        // Place huge peaks ONLY at beat 9 (4.5s -> tok 112), beat 10 (5.0s -> tok 125), and beat 11 (5.5s -> tok 137)
        ts_adj[112] = 0.8;
        ts_adj[125] = 0.8;
        ts_adj[137] = 0.8;
        let m1_adj = M1SummaryInput {
            ts_change_probs: Some(&ts_adj),
            timeline_origin_sec: origin,
            ..Default::default()
        };
        let feats_adj =
            extract_beat_sync_features(&notes, &[], &beats, Some(&m1_adj), BM_FEATURE_DIM_V7, 0)
                .unwrap();
        // Adjacent peak at beat 9 MUST be excluded from beat 10 baseline => prominence at beat 10 stays 0.8
        assert!((feats_adj.get(10, 114) - 0.8).abs() < 1e-6);
        assert!((feats_adj.get(10, 115) - 0.8).abs() < 1e-6);
        // Also missing written_ts_logits / grouping_logits leave 96..113 & 117..120 strictly 0.0, while 116 == 1.0
        for c in 96..114 {
            assert_eq!(feats_adj.get(10, c), 0.0);
        }
        for c in 117..=120 {
            assert_eq!(feats_adj.get(10, c), 0.0);
        }
        assert_eq!(feats_adj.get(10, 116), 1.0);

        // 4. Missing ts_change_probs keeps 114..116 at 0.0 independently while written_ts populates 96..113,119..120
        let m1_no_chg = M1SummaryInput {
            written_ts_logits: Some((&wts_lg, n_tok, NUM_WRITTEN_TS)),
            timeline_origin_sec: origin,
            ..Default::default()
        };
        let feats_no_chg = extract_beat_sync_features(
            &notes,
            &[],
            &beats,
            Some(&m1_no_chg),
            BM_FEATURE_DIM_V7,
            0,
        )
        .unwrap();
        assert_eq!(feats_no_chg.get(10, 114), 0.0);
        assert_eq!(feats_no_chg.get(10, 115), 0.0);
        assert_eq!(feats_no_chg.get(10, 116), 0.0);
        assert!(feats_no_chg.get(10, 119) > 0.7);

        // 5. No m1_preds still populates symbolic 121..127 and keeps M1 96..120 strictly 0.0
        let feats_sym =
            extract_beat_sync_features(&notes, &[], &beats, None, BM_FEATURE_DIM_V7, 0).unwrap();
        for c in 96..121 {
            assert_eq!(feats_sym.get(10, c), 0.0);
        }
        assert!(feats_sym.get(10, 121) > 0.5);
        assert_eq!(feats_sym.get(0, 127), 0.0);
    }
}

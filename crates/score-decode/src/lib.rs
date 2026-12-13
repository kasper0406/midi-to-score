//! Model 2 Pass 1/2 structured decoders, pitch estimation, PS13 spelling, and unison repair.

pub mod duration;
pub mod math;
pub mod onset;
pub mod parsimony;
pub mod pitch;
pub mod spelling;
pub mod staff;
pub mod voice;

pub use duration::{
    compute_duration_candidates, compute_next_group_gaps, decode_durations_structured,
    refine_durations_by_voice_lane, DurationCandidates, DurationCandidatesConfig,
    DurationDecodeResult, LaneRefinementConfig, NUM_VALID_DURATIONS,
};
pub use math::{seq_mean_f64, softmax_masked_rows};
pub use onset::{
    decode_onsets_structured, onset_mode_tables, resolve_negative_lead_effective_grid, BeatMode,
    NegativeLeadResolution, OnsetDecodeConfig, OnsetDecodeResult, OnsetModeTables,
};
pub use parsimony::{
    extract_note_grid_inputs_for_decode, plan_parsimony_windows, score_grid_parsimony_with_pass1,
    score_pass1_parsimony_from_windows, triangular_window_weights, ParsimonyScores,
};
pub use spelling::{decode_pitch_spelling_neural, valid_spelling_mask};
pub use staff::{decode_staves_viterbi, hand_span_penalty};
pub use voice::{
    assign_voices_structured, build_partition_meta, decode_durations_and_voices_coupled,
    decode_durations_and_voices_coupled_with, generate_dynamic_chord_partitions,
    generate_static_chord_partitions, get_cached_static_partition_meta, prepare_voice_edge_tables,
    unpack_voice_logits_to_lag_probs, ActiveNote, ChordPartition, CoupledDecodeConfig,
    PartitionMeta, SurvivalTable, VoiceAssignConfig, VoiceEdgeTables, VoiceNoteInput,
    CHORD_PARTITIONS_CACHE_MAXSIZE, VOICE_TIE_EPS,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use score_domain::events::{NoteEvent, PedalInterval, QuantizedNote};
    use score_domain::grid::BeatGridV2;
    use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
    use score_domain::metre::MetreSegment;
    use score_domain::vocabulary::{
        DURATION_QUARTERS_VOCAB, M2_WINDOW_NOTES, NUM_DURATION_CLASSES, NUM_ONSET_CLASSES,
        NUM_SPELLING_STEPS, ONSET_CLASS_FALLBACK, ONSET_CLASS_GRACE, ONSET_OFFSET_BEATS,
    };

    use super::*;

    fn make_4_4_grid(num_bars: usize, ibi: f64, pickup_beats: usize) -> BeatGridV2 {
        let nb = num_bars * 4 + 1 + pickup_beats;
        let beats: Vec<f64> = (0..nb).map(|i| (i as f64) * ibi).collect();
        let dbs: Vec<usize> = (pickup_beats..nb).step_by(4).collect();
        let segs = vec![MetreSegment {
            start_bar: 0,
            end_bar: (dbs.len() + 2) as i32,
            pulse_grouping_id: 2,
            written_ts_id: 0,
            quarters_per_beat: 1.0,
            runner_up_ts_id: None,
            ts_margin: 0.0,
        }];
        BeatGridV2::new(
            beats,
            dbs,
            segs,
            pickup_beats,
            60.0 / ibi,
            vec![1.0; nb],
            Vec::new(),
            BTreeMap::new(),
        )
    }

    #[test]
    fn onset_clustering_binary_ternary_fallback_and_negative_lead() {
        let grid = make_4_4_grid(4, 0.5, 0);
        let idx_zero = ONSET_OFFSET_BEATS
            .iter()
            .position(|&x| x.abs() < 1e-6)
            .unwrap();
        let idx_m1 = ONSET_OFFSET_BEATS
            .iter()
            .position(|&x| (x - (-1.0)).abs() < 1e-6)
            .unwrap();
        let idx_half = ONSET_OFFSET_BEATS
            .iter()
            .position(|&x| (x - 0.5).abs() < 1e-6)
            .unwrap();

        let notes = vec![
            NoteEvent {
                onset_sec: 0.5,
                offset_sec: 0.7,
                pitch: 60,
                velocity: 80,
                note_id: "n0".into(),
            },
            NoteEvent {
                onset_sec: 0.51,
                offset_sec: 0.7,
                pitch: 64,
                velocity: 80,
                note_id: "n1".into(),
            },
            NoteEvent {
                onset_sec: 0.625,
                offset_sec: 0.8,
                pitch: 67,
                velocity: 75,
                note_id: "fb".into(),
            },
            NoteEvent {
                onset_sec: 1.0,
                offset_sec: 1.2,
                pitch: 69,
                velocity: 80,
                note_id: "n3".into(),
            },
            NoteEvent {
                onset_sec: 1.25,
                offset_sec: 1.4,
                pitch: 71,
                velocity: 80,
                note_id: "n4".into(),
            },
        ];
        let b_pos = vec![1.0, 1.02, 1.25, 2.0, 2.5];
        let mut logits = vec![-6.0_f64; notes.len() * NUM_ONSET_CLASSES];
        logits[idx_m1] = 6.0;
        logits[NUM_ONSET_CLASSES + idx_m1] = 6.0;
        logits[2 * NUM_ONSET_CLASSES + ONSET_CLASS_FALLBACK] = 6.0;
        logits[3 * NUM_ONSET_CLASSES + idx_m1] = 6.0;
        logits[4 * NUM_ONSET_CLASSES + idx_m1] = 6.0;
        let cfg = OnsetDecodeConfig {
            allow_negative_lead: true,
            ..Default::default()
        };
        let dec = decode_onsets_structured(&notes, &b_pos, &logits, &grid, &cfg).unwrap();
        assert!((dec.onset_beats[0] - 0.0).abs() < 1e-9);
        assert_eq!(dec.onset_beats[0], dec.onset_beats[1]);
        assert!(dec.onset_beats[2] >= dec.onset_beats[0] - 1e-9);
        assert!(dec.onset_beats[2] <= dec.onset_beats[3] + 1e-9);

        // Negative lead effective grid extension and lock rejection
        let neg_notes: Vec<NoteEvent> = [0.125, 0.25, 0.5, 0.75, 1.0]
            .iter()
            .enumerate()
            .map(|(i, &t)| NoteEvent {
                onset_sec: t,
                offset_sec: t + 0.1,
                pitch: 60 + (i as i32),
                velocity: 80,
                note_id: format!("neg{i}"),
            })
            .collect();
        let mut neg_logits = vec![-6.0_f64; neg_notes.len() * NUM_ONSET_CLASSES];
        neg_logits[idx_m1] = 8.0; // round(0.25) - 1 -> -1.0
        for i in 1..neg_notes.len() {
            neg_logits[i * NUM_ONSET_CLASSES + idx_zero] = 6.0;
        }
        let b_pos_neg = vec![0.25, 0.50, 1.0, 1.5, 2.0];
        let dec_neg =
            decode_onsets_structured(&neg_notes, &b_pos_neg, &neg_logits, &grid, &cfg).unwrap();
        assert!(dec_neg.onset_beats[0] < 0.0);
        let res_free = resolve_negative_lead_effective_grid(
            &grid,
            &dec_neg.onset_beats,
            &dec_neg.is_grace,
            &dec_neg.beat_modes,
            None,
        )
        .unwrap();
        assert_eq!(res_free.lead_shift, 1);
        assert_eq!(res_free.effective_grid.beats_sec.len(), grid.beats_sec.len() + 1);
        assert!(res_free.onset_beats.iter().all(|&v| v >= 0.0));

        let mut locked_grid = grid.clone();
        locked_grid.locks.push(UserOverrideLock {
            kind: LockKind::Downbeat,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::None,
        });
        let res_locked = resolve_negative_lead_effective_grid(
            &locked_grid,
            &dec_neg.onset_beats,
            &dec_neg.is_grace,
            &dec_neg.beat_modes,
            None,
        )
        .unwrap();
        assert_eq!(res_locked.lead_shift, 0);
        assert_eq!(res_locked.effective_grid.beats_sec.len(), grid.beats_sec.len());

        // Grace detachment inside chord
        let mut g_logits = vec![-6.0_f64; 2 * NUM_ONSET_CLASSES];
        g_logits[ONSET_CLASS_GRACE] = 6.0;
        g_logits[NUM_ONSET_CLASSES + idx_half] = 6.0;
        let dec_g = decode_onsets_structured(
            &notes[..2],
            &[0.48, 0.50],
            &g_logits,
            &grid,
            &OnsetDecodeConfig::default(),
        )
        .unwrap();
        assert_eq!(dec_g.is_grace, vec![true, false]);
    }

    #[test]
    fn staff_viterbi_monophonic_continuity_and_rolled_chord_bounds() {
        let scale_pitches = [60, 62, 64, 65, 67, 69, 71, 72];
        let notes: Vec<NoteEvent> = scale_pitches
            .iter()
            .enumerate()
            .map(|(i, &p)| NoteEvent {
                onset_sec: (i as f64) * 0.42,
                offset_sec: (i as f64) * 0.42 + 0.38,
                pitch: p,
                velocity: 80,
                note_id: format!("s{i}"),
            })
            .collect();
        let on_b: Vec<f64> = (0..notes.len()).map(|i| i as f64).collect();
        let mut logits = Vec::with_capacity(notes.len() * 2);
        for i in 0..notes.len() {
            if i < 2 {
                logits.extend_from_slice(&[0.0, 0.25]);
            } else {
                logits.extend_from_slice(&[1.5, 0.0]);
            }
        }
        let st = decode_staves_viterbi(&notes, &on_b, &logits).unwrap();
        assert_eq!(st, vec![0; notes.len()]);
    }

    #[test]
    fn coupled_voice_duration_held_bass_and_three_lane_fugue() {
        let grid = make_4_4_grid(4, 0.5, 0);
        let idx_eighth = DURATION_QUARTERS_VOCAB
            .iter()
            .position(|&x| (x - 0.5).abs() < 1e-6)
            .unwrap();
        let idx_half = DURATION_QUARTERS_VOCAB
            .iter()
            .position(|&x| (x - 2.0).abs() < 1e-6)
            .unwrap();

        let spec = [
            (0.0_f64, 0.22_f64, 36_i32, 2_i32),
            (0.5, 0.20, 55, 1),
            (1.0, 0.20, 60, 1),
            (1.5, 0.20, 64, 1),
            (2.0, 0.22, 43, 2),
            (2.5, 0.20, 62, 1),
            (3.0, 0.20, 55, 1),
            (3.5, 0.20, 59, 1),
            (4.0, 0.50, 36, 2),
        ];
        let notes: Vec<NoteEvent> = spec
            .iter()
            .enumerate()
            .map(|(i, &(on_q, fd, p, _))| NoteEvent {
                onset_sec: on_q * 0.5,
                offset_sec: on_q * 0.5 + fd,
                pitch: p,
                velocity: 82,
                note_id: format!("n{i}"),
            })
            .collect();
        let pedals = vec![
            PedalInterval {
                onset_sec: 0.0,
                offset_sec: 0.98,
                value: 1.0,
            },
            PedalInterval {
                onset_sec: 1.0,
                offset_sec: 1.98,
                value: 1.0,
            },
        ];
        let n = notes.len();
        let on_b: Vec<f64> = spec.iter().map(|s| s.0).collect();
        let st_ids = vec![1_i64; n];
        let is_gr = vec![false; n];
        let mut dur_logits = vec![-5.0_f64; n * NUM_DURATION_CLASSES];
        let mut dur_log_q = vec![0.0_f64; n];
        for (i, &(_, _, _, gt_v)) in spec.iter().enumerate() {
            if gt_v == 2 {
                dur_logits[i * NUM_DURATION_CLASSES + idx_eighth] = 1.6;
                dur_logits[i * NUM_DURATION_CLASSES + idx_half] = 1.35;
                dur_log_q[i] = 0.0;
            } else {
                dur_logits[i * NUM_DURATION_CLASSES + idx_eighth] = 3.0;
                dur_log_q[i] = 0.5_f64.log2();
            }
        }
        let mut v_logits = vec![-5.0_f64; n * 34];
        let mut last_v: BTreeMap<i32, usize> = BTreeMap::new();
        for (i, &(_, _, _, gt_v)) in spec.iter().enumerate() {
            if let Some(&prev_i) = last_v.get(&gt_v) {
                let lag = i - prev_i;
                v_logits[i * 34 + (lag - 1)] = 4.0;
            } else {
                v_logits[i * 34 + 32] = 3.0;
            }
            last_v.insert(gt_v, i);
        }

        let mut qnotes: Vec<QuantizedNote> = notes
            .iter()
            .enumerate()
            .map(|(i, nt)| {
                let (m, bib, _) = grid.beat_to_bar_and_beat(on_b[i]);
                QuantizedNote {
                    note_id: nt.note_id.clone(),
                    pitch: nt.pitch,
                    onset_sec: nt.onset_sec,
                    offset_sec: nt.offset_sec,
                    velocity: nt.velocity,
                    onset_beat: on_b[i],
                    duration_beat: 1.0,
                    onset_quarter: on_b[i],
                    duration_quarter: 1.0,
                    measure: m,
                    beat_in_measure: bib,
                    subdivision: 4,
                    staff: 2,
                    voice: 1,
                    step: "C".into(),
                    alter: 0,
                    octave: 4,
                    is_grace: false,
                    is_staccato: false,
                    under_pedal: i == 0 || i == 4,
                }
            })
            .collect();

        let staves_i32 = vec![2_i32; n];
        let tables = prepare_voice_edge_tables(
            n,
            &staves_i32,
            None,
            None,
            Some((&v_logits, 34)),
            Some(false),
            None,
        )
        .unwrap();
        let res = decode_durations_and_voices_coupled(
            &notes,
            &grid,
            &on_b,
            &st_ids,
            &dur_logits,
            &dur_log_q,
            &is_gr,
            &mut qnotes,
            Some(&tables),
            &pedals,
            &CoupledDecodeConfig::default(),
        )
        .unwrap();
        assert!((res.dur_quarters[0] - 2.0).abs() < 1e-9);
        assert!((res.dur_quarters[4] - 2.0).abs() < 1e-9);
        assert_eq!(qnotes[0].voice, qnotes[4].voice);
        assert_ne!(qnotes[0].voice, qnotes[1].voice);
    }

    #[test]
    fn neural_spelling_and_parsimony_smoke() {
        let mask = valid_spelling_mask();
        assert!(mask[0][0]); // C natural on pc 0
        assert!(!mask[0][2]); // E is 4 semitones from C -> |alter| > 2

        let mut logits = vec![-5.0_f64; 2 * NUM_SPELLING_STEPS];
        logits[2] = 10.0; // invalid E for MIDI 60 -> masked out
        logits[0] = 2.0; // C natural
        logits[NUM_SPELLING_STEPS + 3] = 5.0; // F# for MIDI 66
        let sp = decode_pitch_spelling_neural(&[60, 66], Some((&logits, NUM_SPELLING_STEPS)), 0, None)
            .unwrap();
        assert_eq!(sp, vec![("C", 0, 4), ("F", 1, 4)]);

        let sp_fb = decode_pitch_spelling_neural(&[61, 63, 65, 66], None, -5, None).unwrap();
        assert_eq!(
            sp_fb,
            vec![("D", -1, 4), ("E", -1, 4), ("F", 0, 4), ("G", -1, 4)]
        );

        let grid = make_4_4_grid(2, 0.5, 0);
        let notes: Vec<NoteEvent> = (0..4)
            .map(|i| NoteEvent {
                onset_sec: (i as f64) * 0.5,
                offset_sec: (i as f64) * 0.5 + 0.3,
                pitch: 60 + (i as i32),
                velocity: 80,
                note_id: format!("p{i}"),
            })
            .collect();
        let scores = score_grid_parsimony_with_pass1(
            &notes,
            &[],
            &grid,
            0.0,
            2,
            None,
            |_xs, _ms, real_n, _bs| {
                let mut on = vec![-4.0_f32; real_n * M2_WINDOW_NOTES * NUM_ONSET_CLASSES];
                for w in 0..real_n {
                    for r in 0..notes.len() {
                        on[w * M2_WINDOW_NOTES * NUM_ONSET_CLASSES
                            + r * NUM_ONSET_CLASSES
                            + 13] = 4.0;
                    }
                }
                let sc = vec![0.0_f32, 2.0, -1.0].repeat(real_n);
                Ok((on, sc))
            },
        )
        .unwrap();
        assert!(scores.mean_onset_nll < 0.05);
        assert_eq!(scores.fallback_rate, 0.0);
        assert_eq!(scores.extreme_subdiv_rate, 0.0);
        assert!(scores.scale_probs[1] > scores.scale_probs[0]);
    }

    #[test]
    fn duration_gaps_partition_lru_and_pointer_unpack_edge_cases() {
        let gk = [0_i64, 0, 0, 0];
        let obk = [0_i64, 0, 10_000, 20_000];
        let oq = [0.0_f64, 0.0, 1.0, 2.0];
        let os = [0.0_f64, 0.0, 0.5, 1.0];
        let ig = [false, false, true, false];
        let (nq, ns) = compute_next_group_gaps(&gk, &obk, &oq, &os, Some(&ig)).unwrap();
        assert!((nq[0] - 2.0).abs() < 1e-12 && (ns[0] - 1.0).abs() < 1e-12);
        assert!((nq[2] - 16.0).abs() < 1e-12 && (nq[3] - 16.0).abs() < 1e-12);

        let p3 = generate_static_chord_partitions(3, false);
        assert!(!p3.is_empty());
        let cached = get_cached_static_partition_meta(3, false);
        assert_eq!(cached.0.len(), p3.len());
        let dyn5 = generate_dynamic_chord_partitions(5, false, &[4.0, 0.5, 0.5, 0.5, 4.0]);
        assert!(dyn5
            .iter()
            .all(|part| part.0.len() + part.1.len() + part.2.len() == 5));

        let dim = M2_WINDOW_NOTES + 2;
        let mut vl = vec![-6.0_f64; 3 * dim];
        vl[M2_WINDOW_NOTES] = 4.0;
        vl[dim] = 5.0; // full-window target 0 for note 1
        vl[2 * dim + 1] = 5.0; // full-window target 1 for note 2
        let (lag_lp, lb, _) =
            unpack_voice_logits_to_lag_probs(&vl, 3, dim, Some(true), Some(&[1, 1, 2])).unwrap();
        assert_eq!(lb, 2);
        // Same-staff (0->1) stays higher log-prob than cross-staff (1->2)
        assert!(lag_lp[lb] > lag_lp[2 * lb]);
    }
}

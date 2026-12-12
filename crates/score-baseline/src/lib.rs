//! Legacy Milestone 1 rule-based baseline pipeline (Python/evaluation only, excluded from iOS).

pub mod beats;
pub mod quantize;
pub mod staff;
pub mod voices;

use score_decode::pitch::{
    estimate_key_segments, estimate_key_signature, fix_simultaneous_augmented_unisons,
    key_fifths_for_notes, spell_pitches_ps13, KeySegment, KeySegmentConfig,
};
use score_domain::events::{NoteEvent, PedalInterval, PedalLine, QuantizedNote, TimeSignature};
use score_domain::pedal::simplify_pedals;
use score_domain::silence::{
    sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence,
    DEFAULT_LEAD_MARGIN_SEC, DEFAULT_TAIL_MARGIN_SEC,
};

pub use beats::{
    build_onset_clusters, estimate_beats_and_metre, estimate_candidate_periods, track_beats_dp,
    BeatGrid, OnsetCluster, CANDIDATE_METRES,
};
pub use quantize::{
    choose_subdivisions_per_beat, quantize_notes, snap_duration_quarter, DIVISIONS_PER_QUARTER,
};
pub use staff::assign_staves;
pub use voices::assign_voices_in_staves;

/// Result of running the core M1 rule-based pipeline (without MusicXML tempo segment export).
#[derive(Debug, Clone, PartialEq)]
pub struct BaselineScoreCore {
    pub beat_grid: BeatGrid,
    pub key_fifths: i32,
    pub key_mode: String,
    pub key_segments: Vec<KeySegment>,
    pub notes: Vec<QuantizedNote>,
    pub pedal_lines: Vec<PedalLine>,
    pub trim_offset_sec: f64,
}

/// Run the full M1 rule-based pipeline up to pedal simplification and wall-clock restoration.
pub fn score_piece_core(notes: &[NoteEvent], pedals: &[PedalInterval]) -> BaselineScoreCore {
    let mut ordered_notes = sanitize_note_events(notes, 0.10);
    ordered_notes.sort_by(|a, b| {
        score_domain::numeric::cmp_f64_numpy(a.onset_sec, b.onset_sec)
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });
    let mut ordered_pedals = sanitize_pedal_intervals(pedals);
    ordered_pedals.sort_by(|a, b| {
        score_domain::numeric::cmp_f64_numpy(a.onset_sec, b.onset_sec)
            .then_with(|| score_domain::numeric::cmp_f64_numpy(a.offset_sec, b.offset_sec))
    });

    let (work_notes, work_pedals, trim_offset_sec) = trim_performance_silence(
        &ordered_notes,
        &ordered_pedals,
        DEFAULT_LEAD_MARGIN_SEC,
        DEFAULT_TAIL_MARGIN_SEC,
    )
    .unwrap_or_else(|_| (Vec::new(), Vec::new(), 0.0));

    if work_notes.is_empty() {
        return BaselineScoreCore {
            beat_grid: BeatGrid {
                beats_sec: Vec::new(),
                downbeats_sec: Vec::new(),
                downbeat_indices: Vec::new(),
                time_signature: TimeSignature {
                    numerator: 4,
                    denominator: 4,
                },
                pickup_beats: 0,
                tempo_bpm_median: 120.0,
                debug: Default::default(),
            },
            key_fifths: 0,
            key_mode: "major".to_string(),
            key_segments: Vec::new(),
            notes: Vec::new(),
            pedal_lines: Vec::new(),
            trim_offset_sec: 0.0,
        };
    }

    let mut beat_grid = estimate_beats_and_metre(&work_notes, &work_pedals);
    let staves = assign_staves(&work_notes, 0.035, 0.45, 0.75, 6.0);
    let mut qnotes = quantize_notes(
        &work_notes,
        &work_pedals,
        &beat_grid.beats_sec,
        beat_grid.tempo_bpm_median,
        beat_grid.time_signature,
        beat_grid.pickup_beats,
        &staves,
        0.035,
        0.075,
    );
    assign_voices_in_staves(&mut qnotes);

    let (key_fifths, key_mode) = estimate_key_signature(&work_notes);
    let key_segments = estimate_key_segments(
        &qnotes,
        &KeySegmentConfig {
            initial_key: Some((key_fifths, key_mode.to_string())),
            ..Default::default()
        },
    );
    let (open_kf, open_km) = key_segments
        .first()
        .map_or((key_fifths, key_mode.to_string()), |s| {
            (s.fifths, s.mode.clone())
        });
    let note_kfs = if key_segments.len() > 1 {
        Some(key_fifths_for_notes(&qnotes, &key_segments, open_kf))
    } else {
        None
    };
    let pitches: Vec<i32> = qnotes.iter().map(|n| n.pitch).collect();
    if let Ok(spellings) = spell_pitches_ps13(&pitches, open_kf, note_kfs.as_deref(), 10, 40, 2.0)
    {
        for (qn, (step, alter, octave)) in qnotes.iter_mut().zip(spellings) {
            qn.step = step.to_string();
            qn.alter = alter;
            qn.octave = octave;
        }
    }
    fix_simultaneous_augmented_unisons(
        &mut qnotes,
        open_kf,
        &open_km,
        Some(&key_segments),
        DIVISIONS_PER_QUARTER,
    );

    let pedal_lines = simplify_pedals(
        &work_pedals,
        &beat_grid.beats_sec,
        beat_grid.tempo_bpm_median,
        beat_grid.time_signature.quarters_per_beat(),
        None,
        0.08,
        0.12,
    );

    if trim_offset_sec != 0.0 {
        for b in &mut beat_grid.beats_sec {
            *b += trim_offset_sec;
        }
        for db in &mut beat_grid.downbeats_sec {
            *db += trim_offset_sec;
        }
        for qn in &mut qnotes {
            if qn.onset_sec.is_finite() {
                qn.onset_sec += trim_offset_sec;
            }
            if qn.offset_sec.is_finite() {
                qn.offset_sec += trim_offset_sec;
            }
        }
    }

    BaselineScoreCore {
        beat_grid,
        key_fifths: open_kf,
        key_mode: open_km,
        key_segments,
        notes: qnotes,
        pedal_lines,
        trim_offset_sec,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn make_4_4_notes() -> (Vec<NoteEvent>, Vec<PedalInterval>) {
        let ibi = 0.6;
        let mut notes = Vec::new();
        let mut pedals = Vec::new();
        let mut nid = 0usize;
        let prog = [
            (48, [60, 64, 67]),
            (45, [60, 64, 69]),
            (41, [60, 65, 69]),
            (43, [59, 62, 67]),
        ];
        for bar in 0..8 {
            let (bass, triad) = prog[bar % 4];
            let t_bar = 0.5 + (bar as f64) * 4.0 * ibi;
            pedals.push(PedalInterval {
                onset_sec: t_bar,
                offset_sec: t_bar + 3.9 * ibi,
                value: 1.0,
            });
            for beat in 0..4 {
                let t = t_bar + (beat as f64) * ibi;
                if beat == 0 {
                    notes.push(NoteEvent {
                        onset_sec: t,
                        offset_sec: t + 3.9 * ibi,
                        pitch: bass,
                        velocity: 92,
                        note_id: format!("n{nid}"),
                    });
                    nid += 1;
                    for p in triad {
                        notes.push(NoteEvent {
                            onset_sec: t,
                            offset_sec: t + 3.9 * ibi,
                            pitch: p,
                            velocity: 84,
                            note_id: format!("n{nid}"),
                        });
                        nid += 1;
                    }
                } else {
                    for sub in [0.0, 0.5] {
                        let ts = t + sub * ibi;
                        let p = triad[((sub * 2.0) as usize) % 3] + 12;
                        notes.push(NoteEvent {
                            onset_sec: ts,
                            offset_sec: ts + (3.9 - (beat as f64 + sub)) * ibi,
                            pitch: p,
                            velocity: 68,
                            note_id: format!("n{nid}"),
                        });
                        nid += 1;
                    }
                }
            }
        }
        (notes, pedals)
    }

    #[test]
    fn beats_staff_quantize_voices_end_to_end() {
        let (notes, pedals) = make_4_4_notes();
        let core = score_piece_core(&notes, &pedals);
        assert!((core.beat_grid.tempo_bpm_median - 100.0).abs() < 6.0);
        assert!(matches!(core.beat_grid.time_signature.beats_per_bar(), 2 | 4));
        assert_eq!(core.notes.len(), notes.len());
        assert_eq!(core.key_fifths, 0);
        assert!(!core.pedal_lines.is_empty());
    }

    #[test]
    fn subdivision_32nd_reachable_and_staff_wide_chords() {
        let mut fracs = BTreeMap::new();
        fracs.insert(0usize, vec![0.125, 0.375, 0.625, 0.875]);
        assert_eq!(choose_subdivisions_per_beat(&fracs, 1, false, 0.009), vec![8]);

        let chord_notes = vec![
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.5,
                pitch: 43,
                velocity: 80,
                note_id: "0".into(),
            },
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.5,
                pitch: 50,
                velocity: 80,
                note_id: "1".into(),
            },
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.5,
                pitch: 67,
                velocity: 80,
                note_id: "2".into(),
            },
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.5,
                pitch: 71,
                velocity: 80,
                note_id: "3".into(),
            },
        ];
        assert_eq!(
            assign_staves(&chord_notes, 0.035, 0.45, 0.75, 6.0),
            vec![2, 2, 1, 1]
        );

        let mut v_notes = vec![
            QuantizedNote {
                note_id: "v0".into(),
                pitch: 72,
                onset_sec: 0.0,
                offset_sec: 1.0,
                velocity: 80,
                onset_beat: 0.0,
                duration_beat: 2.0,
                onset_quarter: 0.0,
                duration_quarter: 2.0,
                measure: 1,
                beat_in_measure: 0.0,
                subdivision: 1,
                staff: 1,
                voice: 1,
                step: "C".into(),
                alter: 0,
                octave: 5,
                is_grace: false,
                is_staccato: false,
                under_pedal: false,
            },
            QuantizedNote {
                note_id: "v1".into(),
                pitch: 64,
                onset_sec: 0.0,
                offset_sec: 0.25,
                velocity: 70,
                onset_beat: 0.0,
                duration_beat: 0.5,
                onset_quarter: 0.0,
                duration_quarter: 0.5,
                measure: 1,
                beat_in_measure: 0.0,
                subdivision: 2,
                staff: 1,
                voice: 1,
                step: "E".into(),
                alter: 0,
                octave: 4,
                is_grace: false,
                is_staccato: false,
                under_pedal: false,
            },
            QuantizedNote {
                note_id: "v2".into(),
                pitch: 67,
                onset_sec: 0.25,
                offset_sec: 0.5,
                velocity: 70,
                onset_beat: 0.5,
                duration_beat: 0.5,
                onset_quarter: 0.5,
                duration_quarter: 0.5,
                measure: 1,
                beat_in_measure: 0.5,
                subdivision: 2,
                staff: 1,
                voice: 1,
                step: "G".into(),
                alter: 0,
                octave: 4,
                is_grace: false,
                is_staccato: false,
                under_pedal: false,
            },
        ];
        assign_voices_in_staves(&mut v_notes);
        assert_eq!(
            v_notes.iter().map(|n| n.voice).collect::<Vec<_>>(),
            vec![1, 2, 2]
        );
    }
}

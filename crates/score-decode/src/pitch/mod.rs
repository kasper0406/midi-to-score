//! Key estimation, key-segment DP, Meredith ps13 spelling, and augmented-unison repair.

pub mod key;
pub mod ps13;
pub mod segments;
pub mod unisons;

pub use key::{
    estimate_key_signature, key_sig_alters, key_sig_pc_set, key_signature_pc_to_step_id,
    minor_leading_tone_spelling, morph_to_exact_spelling, morph_to_spelling,
    resolve_written_fifths,
};
pub use ps13::spell_pitches_ps13;
pub use segments::{
    estimate_key_segments, estimate_key_segments_summary, key_fifths_for_measures,
    key_fifths_for_notes, KeyNoteSummary, KeySegment, KeySegmentConfig,
};
pub use unisons::{fix_simultaneous_augmented_unisons, resolve_chord_augmented_unison_spellings};

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::events::{NoteEvent, QuantizedNote};

    fn make_bar_qnotes(bar_0idx: i32, pitches: &[i32]) -> Vec<QuantizedNote> {
        let mut out = Vec::with_capacity(pitches.len());
        for (i, &p) in pitches.iter().enumerate() {
            let beat_in_m = (i % 4) as f64;
            let on_q = (bar_0idx * 4) as f64 + beat_in_m;
            let on_s = on_q * 0.5;
            out.push(QuantizedNote {
                note_id: format!("q_{bar_0idx}_{i}"),
                pitch: p,
                onset_sec: on_s,
                offset_sec: on_s + 0.45,
                velocity: 80,
                onset_beat: on_q,
                duration_beat: 1.0,
                onset_quarter: on_q,
                duration_quarter: 1.0,
                measure: bar_0idx + 1,
                beat_in_measure: beat_in_m,
                subdivision: 1,
                staff: 1,
                voice: 1,
                step: "C".to_string(),
                alter: 0,
                octave: 4,
                is_grace: false,
                is_staccato: false,
                under_pedal: false,
            });
        }
        out
    }

    #[test]
    fn key_signature_and_ps13_db_major() {
        let db_major = [61, 63, 65, 66, 68, 70, 72, 73];
        let notes: Vec<NoteEvent> = (0..4)
            .flat_map(|rep| db_major.iter().enumerate().map(move |(i, &p)| (rep * 8 + i, p)))
            .map(|(idx, p)| NoteEvent {
                onset_sec: (idx as f64) * 0.4,
                offset_sec: (idx as f64) * 0.4 + 0.35,
                pitch: p,
                velocity: 72,
                note_id: format!("n{idx}"),
            })
            .collect();
        let (fifths, mode) = estimate_key_signature(&notes);
        assert_eq!(fifths, -5);
        assert_eq!(mode, "major");

        let spelled = spell_pitches_ps13(&db_major, fifths, None, 10, 40, 2.0).unwrap();
        let names: Vec<(&str, i32)> = spelled.into_iter().map(|(s, a, _)| (s, a)).collect();
        assert_eq!(
            names,
            vec![
                ("D", -1),
                ("E", -1),
                ("F", 0),
                ("G", -1),
                ("A", -1),
                ("B", -1),
                ("C", 0),
                ("D", -1)
            ]
        );
    }

    #[test]
    fn key_segments_c_to_e_modulation_and_relative_stability() {
        let c_a = [48, 60, 64, 67, 65, 69, 62, 71];
        let c_b = [43, 59, 62, 67, 60, 64, 65, 67];
        let e_a = [52, 64, 68, 71, 66, 69, 61, 63];
        let e_b = [47, 63, 66, 71, 64, 68, 61, 64];

        let mut qnotes = Vec::new();
        for b in 0..12 {
            qnotes.extend(make_bar_qnotes(b, if b % 2 == 0 { &c_a } else { &c_b }));
        }
        for b in 12..24 {
            qnotes.extend(make_bar_qnotes(b, if b % 2 == 0 { &e_a } else { &e_b }));
        }
        let segs = estimate_key_segments(
            &qnotes,
            &KeySegmentConfig {
                initial_key: Some((0, "major".to_string())),
                ..Default::default()
            },
        );
        assert_eq!(
            segs,
            vec![
                KeySegment {
                    start_bar: 0,
                    end_bar: 12,
                    fifths: 0,
                    mode: "major".to_string(),
                },
                KeySegment {
                    start_bar: 12,
                    end_bar: 24,
                    fifths: 4,
                    mode: "major".to_string(),
                },
            ]
        );

        let f_sharp_bar = [54, 66, 70, 73, 68, 71, 61, 65];
        let eb_min_bar = [51, 63, 66, 70, 65, 68, 71, 63];
        let mut enh_notes = Vec::new();
        for b in 0..24 {
            enh_notes.extend(make_bar_qnotes(
                b,
                if b < 12 { &f_sharp_bar } else { &eb_min_bar },
            ));
        }
        let enh_segs = estimate_key_segments(
            &enh_notes,
            &KeySegmentConfig {
                initial_key: Some((6, "major".to_string())),
                ..Default::default()
            },
        );
        assert_eq!(enh_segs.len(), 1);
        assert_eq!(enh_segs[0].fifths, 6);
    }

    #[test]
    fn augmented_unisons_and_leading_tone_preservation() {
        let sp = resolve_chord_augmented_unison_spellings(
            &[76, 77, 83, 84],
            &[
                ("E".into(), 0, 5),
                ("E".into(), 1, 5),
                ("B".into(), 0, 5),
                ("B".into(), 1, 5),
            ],
            4,
            "major",
            None,
        )
        .unwrap();
        assert_eq!(
            sp,
            vec![
                ("E".into(), 0, 5),
                ("F".into(), 0, 5),
                ("B".into(), 0, 5),
                ("C".into(), 0, 6),
            ]
        );

        // G# minor (+5): #7 = F##
        let gs = resolve_chord_augmented_unison_spellings(
            &[67, 68],
            &[("G".into(), 0, 4), ("G".into(), 1, 4)],
            5,
            "minor",
            None,
        )
        .unwrap();
        assert_eq!(gs, vec![("F".into(), 2, 4), ("G".into(), 1, 4)]);
    }

    #[test]
    fn key_signature_deterministic_near_tie_prefers_fewest_accidentals() {
        let dyad = vec![
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 1.0,
                pitch: 66,
                velocity: 64,
                note_id: "a".into(),
            },
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 1.0,
                pitch: 68,
                velocity: 64,
                note_id: "b".into(),
            },
        ];
        // Profile correlations tie across F#m (+3), C#m (+4), DbM (-5), Ebm (-6), F#M (+6); fewest accidentals wins.
        assert_eq!(estimate_key_signature(&dyad), (3, "minor"));
    }
}

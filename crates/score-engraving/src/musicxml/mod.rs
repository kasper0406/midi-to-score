//! Streaming `quick-xml` MusicXML 3.1 serializer.

pub mod attributes;
pub mod barlines;
pub mod directions;
pub mod notes;
pub mod writer;

pub use writer::{
    write_musicxml, write_musicxml_body, write_musicxml_with_notes, WrittenNote, XmlWriter,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};

    use crate::interpretation::clefs::{
        clef_for_bar, estimate_clef_segments, validate_clef_segments, ClefEstimationConfig,
    };
    use crate::interpretation::tempo::{
        estimate_tempo_segments, format_sound_tempo, metronome_beat_unit,
        resolve_tempo_by_measure,
    };
    use crate::layout::bar_positions::GridInput;
    use crate::layout::measure_map::build_measure_map;
    use crate::layout::measures::{build_measure_layout, LayoutMetadata};
    use crate::layout::metre::{key_for_bar, sync_time_sig_for_measure_length};
    use crate::notation::accidentals::{assign_measure_accidentals, resolve_note_spelling};
    use crate::notation::beams::compute_beam_levels;
    use crate::notation::chord_records::{build_reconciled_chord_records, ChordRecord};
    use crate::notation::grace::extract_grace_notes;
    use crate::notation::rests::decompose_span_for_metre;
    use crate::notation::secondary_voices::plan_secondary_voice_events;
    use crate::notation::split::{split_notes_into_measures, MeasureNoteSeg};
    use crate::notation::tuplets::compute_tuplet_brackets;
    use crate::planning::{
        build_engraving_document, EngravingInput, RepeatMapSpec, RepeatSectionSpec,
    };

    use super::write_musicxml;

    #[allow(clippy::too_many_arguments)]
    fn mk_note(
        id: &str,
        pitch: i32,
        onset_q: f64,
        dur_q: f64,
        measure: i32,
        beat_in_m: f64,
        staff: i32,
        voice: i32,
        vel: i32,
    ) -> QuantizedNote {
        let step_names = ["C", "C", "D", "E", "E", "F", "F", "G", "A", "A", "B", "B"];
        let alters = [0, 1, 0, -1, 0, 0, 1, 0, -1, 0, -1, 0];
        let pc = pitch.rem_euclid(12) as usize;
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: onset_q * 0.5,
            offset_sec: (onset_q + dur_q) * 0.5,
            velocity: vel,
            onset_beat: onset_q,
            duration_beat: dur_q,
            onset_quarter: onset_q,
            duration_quarter: dur_q,
            measure,
            beat_in_measure: beat_in_m,
            subdivision: 1,
            staff,
            voice,
            step: step_names[pc].to_string(),
            alter: alters[pc],
            octave: pitch.div_euclid(12) - 1,
            is_grace: false,
            is_staccato: false,
            under_pedal: false,
        }
    }

    #[test]
    fn layout_pickup_tempo_and_clefs() {
        let notes = vec![
            mk_note("n0", 60, 0.0, 1.0, 0, 0.0, 1, 1, 72),
            mk_note("n1", 62, 1.0, 4.0, 1, 0.0, 1, 1, 72),
            mk_note("n2", 48, 1.0, 4.0, 1, 0.0, 2, 1, 70),
            // High passage in bar 2-3 shifts LH clef to treble cleanly.
            mk_note("n3", 76, 5.0, 4.0, 2, 0.0, 2, 1, 75),
            mk_note("n4", 79, 9.0, 4.0, 3, 0.0, 2, 1, 75),
        ];
        let grid = GridInput {
            beats_sec: &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
            downbeat_indices: &[1, 5, 9],
            time_signature: TimeSignature {
                numerator: 4,
                denominator: 4,
            },
            pickup_beats: 1,
            tempo_bpm_median: 120.0,
            grid_v2: None,
        };
        let meta = LayoutMetadata::default();
        let layout = build_measure_layout(&notes, &[], &grid, &meta);
        assert_eq!(layout.first_measure, 0);
        assert_eq!(layout.last_measure, 3);
        assert_eq!(layout.length(0), 24);
        assert_eq!(layout.length(1), 96);
        assert_eq!(layout.grid_qpb[&0], 1.0);
        assert_eq!(layout.pickup_phase_div, 0);

        let mmap = build_measure_map(&notes, &[], &grid, None, &meta);
        assert_eq!(mmap.len(), 4);
        assert_eq!(mmap[0].measure, 0);
        assert_eq!(mmap[1].measure, 1);

        let (unit, dotted) = metronome_beat_unit(
            TimeSignature {
                numerator: 6,
                denominator: 8,
            },
            Some(1.5),
        );
        assert_eq!(unit, "quarter");
        assert!(dotted);
        assert_eq!(format_sound_tempo(80.0, 1.5), "120");

        let clef_segs = estimate_clef_segments(&notes, &ClefEstimationConfig::default());
        assert_eq!(clef_for_bar(0, "bass", Some(&clef_segs[&2])), "bass");
        assert_eq!(clef_for_bar(2, "bass", Some(&clef_segs[&2])), "treble");
        let validated = validate_clef_segments(clef_segs, 3).expect("valid clef segments");
        assert_eq!(validated[&1][0].clef, "treble");

        let ts_sync = sync_time_sig_for_measure_length(
            72,
            TimeSignature {
                numerator: 4,
                denominator: 4,
            },
        );
        assert_eq!(ts_sync.numerator, 3);
        assert_eq!(ts_sync.denominator, 4);
        let (kf, km) = key_for_bar(2, 0, "major", Some(&[]));
        assert_eq!((kf, km.as_str()), (0, "major"));

        let t_segs = estimate_tempo_segments(&grid, 2, 0.20, 0.08, None);
        assert!(!t_segs.is_empty());
        let resolved = resolve_tempo_by_measure(&grid, None, &layout, &[(0, 0), (1, 1)], None);
        assert_eq!(resolved[&0], 120.0);
    }

    #[test]
    fn notation_split_rests_beams_tuplets_and_accidentals() {
        let ts44 = TimeSignature {
            numerator: 4,
            denominator: 4,
        };
        let ts68 = TimeSignature {
            numerator: 6,
            denominator: 8,
        };
        // Note across mid-bar 4/4 (half-bar 48..72 + 24) splits cleanly into 12+... without invalid dotted cross-beat
        let parts44 = decompose_span_for_metre(12, 60, ts44, 24, 96, false, false, 0);
        assert_eq!(parts44, vec![(12, 12), (24, 24), (48, 12)]);

        let parts68 = decompose_span_for_metre(0, 72, ts68, 36, 72, true, false, 0);
        assert_eq!(parts68, vec![(0, 72)]);

        // Eighth notes beamed across one beat + tuplets
        let chord_recs = vec![
            ChordRecord {
                onset_div: 0,
                dur_div: 12,
                notes: vec![],
            },
            ChordRecord {
                onset_div: 12,
                dur_div: 12,
                notes: vec![],
            },
            ChordRecord {
                onset_div: 24,
                dur_div: 8,
                notes: vec![],
            },
            ChordRecord {
                onset_div: 32,
                dur_div: 8,
                notes: vec![],
            },
            ChordRecord {
                onset_div: 40,
                dur_div: 8,
                notes: vec![],
            },
        ];
        let beams = compute_beam_levels(&chord_recs, 24, 0);
        assert_eq!(beams[0], vec![(1, "begin")]);
        assert_eq!(beams[1], vec![(1, "end")]);
        let tups = compute_tuplet_brackets(
            &chord_recs
                .iter()
                .map(|r| (r.onset_div, r.dur_div))
                .collect::<Vec<_>>(),
            0,
            None,
        );
        assert_eq!(tups.0, vec![false, false, true, false, false]);
        assert_eq!(tups.1, vec![false, false, false, false, true]);

        // Accidental state isolation & spell check
        let sp = resolve_note_spelling(66, "F", 1, 4);
        assert_eq!(sp, ("F".to_string(), 1, 4));
        let mut recs_msv: BTreeMap<(i32, i32, i32), Vec<ChordRecord>> = BTreeMap::new();
        recs_msv.insert(
            (1, 1, 1),
            vec![
                ChordRecord {
                    onset_div: 0,
                    dur_div: 24,
                    notes: vec![MeasureNoteSeg {
                        measure: 1,
                        onset_div: 0,
                        global_onset_div: 0,
                        dur_div: 24,
                        pitch: 66,
                        step: "F".to_string(),
                        alter: 1,
                        octave: 4,
                        staff: 1,
                        voice: 1,
                        tie_group_id: 0,
                        tie_start: false,
                        tie_stop: false,
                        accidental: None,
                        staccato: false,
                        arpeggiate_dir: None,
                        arpeggiate_group_id: None,
                    }],
                },
                ChordRecord {
                    onset_div: 24,
                    dur_div: 24,
                    notes: vec![MeasureNoteSeg {
                        measure: 1,
                        onset_div: 24,
                        global_onset_div: 24,
                        dur_div: 24,
                        pitch: 66,
                        step: "F".to_string(),
                        alter: 1,
                        octave: 4,
                        staff: 1,
                        voice: 1,
                        tie_group_id: 1,
                        tie_start: false,
                        tie_stop: false,
                        accidental: None,
                        staccato: false,
                        arpeggiate_dir: None,
                        arpeggiate_group_id: None,
                    }],
                },
                ChordRecord {
                    onset_div: 48,
                    dur_div: 24,
                    notes: vec![MeasureNoteSeg {
                        measure: 1,
                        onset_div: 48,
                        global_onset_div: 48,
                        dur_div: 24,
                        pitch: 65,
                        step: "F".to_string(),
                        alter: 0,
                        octave: 4,
                        staff: 1,
                        voice: 1,
                        tie_group_id: 2,
                        tie_start: false,
                        tie_stop: false,
                        accidental: None,
                        staccato: false,
                        arpeggiate_dir: None,
                        arpeggiate_group_id: None,
                    }],
                },
            ],
        );
        let notes_dummy = vec![mk_note("a", 66, 0.0, 1.0, 1, 0.0, 1, 1, 70)];
        let grid = GridInput {
            beats_sec: &[0.0, 0.5, 1.0, 1.5, 2.0],
            downbeat_indices: &[0],
            time_signature: ts44,
            pickup_beats: 0,
            tempo_bpm_median: 120.0,
            grid_v2: None,
        };
        let layout = build_measure_layout(&notes_dummy, &[], &grid, &LayoutMetadata::default());
        let mut keys = BTreeMap::new();
        keys.insert(1, (0, "major".to_string()));
        assign_measure_accidentals(&mut recs_msv, &layout, &keys, None, None);
        let recs_out = &recs_msv[&(1, 1, 1)];
        assert_eq!(recs_out[0].notes[0].accidental, Some("sharp"));
        assert_eq!(recs_out[1].notes[0].accidental, None);
        assert_eq!(recs_out[2].notes[0].accidental, Some("natural"));

        let sec_plan = plan_secondary_voice_events(&recs_out[2..], &[], 96, 24, ts44, false, 0, &[]);
        assert!(!sec_plan.events.is_empty());
    }

    #[test]
    fn musicxml_end_to_end_formatting_repeats_and_xml_invariants() {
        let mut notes = vec![
            // Pickup + cross-bar tied note + secondary voice + high 8va note + grace note
            mk_note("g0", 72, 0.0, 0.1, 0, 0.0, 1, 1, 75),
            mk_note("n0", 74, 0.0, 1.0, 0, 0.0, 1, 1, 75),
            // M1: beat 0..4 plus cross-bar tie into M2, secondary voice inside M1
            mk_note("n1", 88, 1.0, 3.0, 1, 0.0, 1, 1, 88),
            mk_note("n2", 64, 2.0, 2.0, 1, 1.0, 1, 2, 70),
            mk_note("n3", 91, 4.0, 2.0, 1, 3.0, 1, 1, 90),
            // M2 & M3 identical body for folded repeat test
            mk_note("n4", 48, 5.0, 4.0, 2, 0.0, 2, 1, 60),
            mk_note("n5", 60, 9.0, 4.0, 3, 0.0, 1, 1, 80),
            mk_note("n6", 60, 13.0, 4.0, 4, 0.0, 1, 1, 80),
        ];
        notes[0].is_grace = true;
        let pedals = vec![PedalLine {
            onset_beat: 1.0,
            offset_beat: 8.5,
            onset_quarter: 1.0,
            offset_quarter: 8.5,
        }];
        let grid = GridInput {
            beats_sec: &[
                0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
                8.0, 8.5,
            ],
            downbeat_indices: &[1, 5, 9, 13],
            time_signature: TimeSignature {
                numerator: 4,
                denominator: 4,
            },
            pickup_beats: 1,
            tempo_bpm_median: 120.0,
            grid_v2: None,
        };
        let meta = LayoutMetadata::default();
        let rep = RepeatMapSpec {
            folded: true,
            repeats: vec![RepeatSectionSpec {
                unfolded_pass1: (1, 2),
                unfolded_pass2: (3, 4),
                volta1_unfolded: None,
                volta2_unfolded: None,
                kept_pass: 1,
            }],
        };

        let layout = build_measure_layout(&notes, &pedals, &grid, &meta);
        let segs = split_notes_into_measures(&notes, &layout, None, None);
        let recs = build_reconciled_chord_records(&segs, &layout);
        let graces = extract_grace_notes(&notes, &layout);
        assert!(recs.contains_key(&(1, 1, 1)));
        assert!(graces.contains_key(&(0, 1, 1)));

        let doc = build_engraving_document(&EngravingInput {
            notes: &notes,
            arpeggiate_by_index: None,
            arpeggiate_group_by_index: None,
            pedal_lines: &pedals,
            key_fifths: 0,
            key_mode: "major",
            title: Some("A & B's <Waltz>"),
            composer: Some("Test & Composer"),
            grid: &grid,
            layout_meta: &meta,
            explicit_grid_v2: None,
            key_segments: None,
            tempo_segments: None,
            explicit_clef_segments: None,
            clef_locks: None,
            mode_aware_key_changes: false,
            note_ottava_probs: None,
            ottava_config: None,
            repeat_map: Some(&rep),
        });
        let xml_bytes = write_musicxml(&doc).expect("write xml");
        let xml = String::from_utf8(xml_bytes).expect("utf8");

        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE score-partwise"));
        assert!(xml.ends_with("</score-partwise>\n"));
        // Verify ET-compatible trailing space before `/>` and no `&apos;` in CDATA text
        assert!(xml.contains("<grace slash=\"yes\" />"));
        assert!(xml.contains("<rest />"));
        assert!(xml.contains("A &amp; B's &lt;Waltz&gt;"));
        assert!(xml.contains("<repeat direction=\"forward\" />"));
        assert!(xml.contains("<repeat direction=\"backward\" />"));
        assert_eq!(
            xml.matches("<tie type=\"start\" />").count(),
            xml.matches("<tie type=\"stop\" />").count()
        );
        assert_eq!(
            xml.matches("<tied type=\"start\" />").count(),
            xml.matches("<tied type=\"stop\" />").count()
        );
    }
}

//! Notation modules: measure splitting, chord records, voice lanes, ties, rests, beams, tuplets, accidentals.

pub mod accidentals;
pub mod beams;
pub mod chord_records;
pub mod grace;
pub mod rests;
pub mod secondary_voices;
pub mod split;
pub mod ties;
pub mod tuplets;
pub mod voice_lanes;

pub use accidentals::{
    alter_to_accidental, assign_measure_accidentals, fix_chord_augmented_unisons_in_records,
    key_sig_alters, resolve_chord_augmented_unison_spellings, resolve_note_spelling,
    step_to_diatonic, step_to_pc,
};
pub use beams::{beam_depth_for_div, beam_depth_for_sym_type, compute_beam_levels};
pub use chord_records::{
    build_reconciled_chord_records, build_reconciled_qnotes_for_layout, ChordRecord, RecordsByMsv,
};
pub use grace::{
    cluster_grace_note_indices, cluster_grace_notes, extract_grace_notes,
    relocate_grace_notes_inside_held_notes, GraceByMsv, MeasureGraceNote,
};
pub use rests::{
    allowed_decompose_order, decompose_divs, decompose_rest_span, decompose_span_for_metre,
    div_to_symbol, div_to_symbol_or_default, SymbolSpec, DECOMPOSE_ORDER,
};
pub use secondary_voices::{
    plan_secondary_voice_events, plan_secondary_voice_gap, SecondaryEvent, SecondaryEventKind,
    SecondaryPlan,
};
pub use split::{split_notes_into_measures, MeasureNoteSeg};
pub use ties::tidy_micro_rests;
pub use tuplets::{collect_tuplet_spans, compute_tuplet_brackets, tuplet_span_for_record};
pub use voice_lanes::{resolve_same_onset_voice_lanes, xml_voice_number};

//! Engraving IR, layout, notation, interpretation (clefs/dynamics/ottava/ornaments/repeats/simplify), and MusicXML 3.1 writer.

pub mod interpretation;

pub use interpretation::dynamics::{
    estimate_dynamics_and_wedges, DynamicEvent, DynamicsConfig, WedgeEvent, DYNAMIC_MARKINGS,
};
pub use interpretation::ornaments::{
    detect_rolled_chords, BeatGridContext, RolledChordConfig, RolledChordGroup,
    RolledChordNoteAdjustment, RolledChordResult,
};
pub use interpretation::ottava::{
    clef_for_bar, clone_note_ottava_probs, estimate_ottava_spans, resolve_diatonic,
    resolve_note_ottava_probs, ClefSegment, OttavaConfig, OttavaSpan, DEFAULT_OTTAVA_BIAS_8VA,
    DEFAULT_OTTAVA_BIAS_8VB, DEFAULT_OTTAVA_COST_8VA, DEFAULT_OTTAVA_COST_8VB,
    DEFAULT_OTTAVA_NEURAL_WEIGHT, DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB,
};
pub use interpretation::{EngravingError, MeasureLayout, DIVISIONS_PER_QUARTER};
pub use interpretation::repeats::{
    build_repeat_map_payload, detect_repeat_sections, detect_repeat_sections_with_clef_locks,
    repeat_map_violates_clef_locks, repeat_map_violates_velocity_contrast, ClefLockSigs,
    ArpeggiateDirection, PlaythroughSegment, RepeatBarInput, RepeatConfig, RepeatMapPayload,
    RepeatPassTime, RepeatSection, RepeatSectionPayload, RepeatSimilarity, RepeatSpan,
    VisualMeasureTime, REPEAT_MAP_SCHEMA_VERSION,
};
pub use interpretation::simplify::{
    get_simplify_config, simplify_notes, simplify_notes_with_indices, SimplifyConfig, SimplifyGrid,
    SimplifyGridCallbacks, SimplifyNotesOutput,
};

pub mod layout;
pub mod musicxml;
pub mod notation;
pub mod pipeline;
pub mod planning;
pub mod rendition;

pub use interpretation::clefs::{
    clef_lock_signature, clef_segments_from_by_measure, clef_xml_spec, default_staff_clef,
    estimate_clef_segments, lock_clef_for_bar, overlay_clef_locks,
    estimate_clef_segments_from_records, ledger_lines, sweepline_interval_costs,
    validate_clef_segments, ClefEstimationConfig,
};
pub use interpretation::tempo::{
    estimate_tempo_segments, format_sound_tempo, lookup_bar_qpb, metronome_beat_unit,
    resolve_tempo_by_measure, resolve_tempo_by_measure_with, tempo_for_bar,
};
pub use layout::{
    beat_to_sec_for_grid, beat_to_sec_with, build_measure_layout, build_measure_map,
    build_measure_map_with, key_for_bar, sync_time_sig_for_measure_length, time_sig_for_bar,
    GridInput, LayoutMetadata, MeasureMapEntry, UnfoldedLayout,
};
pub use musicxml::{
    write_musicxml, write_musicxml_body, write_musicxml_with_notes, WrittenNote, XmlWriter,
};
pub use notation::{
    assign_measure_accidentals, build_reconciled_chord_records, build_reconciled_qnotes_for_layout,
    compute_beam_levels, compute_tuplet_brackets, decompose_rest_span, decompose_span_for_metre,
    extract_grace_notes, fix_chord_augmented_unisons_in_records, plan_secondary_voice_events,
    resolve_note_spelling, resolve_same_onset_voice_lanes, split_notes_into_measures,
    tidy_micro_rests, xml_voice_number, ChordRecord, GraceByMsv, MeasureGraceNote, MeasureNoteSeg,
    RecordsByMsv, SecondaryEvent, SecondaryEventKind, SecondaryPlan,
};
pub use pipeline::{
    detect_repeat_sections_native, detect_repeat_sections_native_with,
    engrave_score_to_musicxml_bytes, engrave_score_to_musicxml_bytes_with,
    repeat_map_violates_velocity_contrast_native, EngravedMusicXmlOutput, EngravingOptions,
    EngravingPipelineMetadata, PipelineGridCallbacks,
};
pub use planning::{
    allocate_doc_span_numbers, apply_arpeggio_detection_with, assign_arpeggio_numbers,
    build_engraving_document, build_engraving_document_with, find_suppressed_arpeggio_groups,
    reconcile_arpeggios_for_osmd, schedule_measure_directions, EngravingDocument, EngravingInput,
    MeasureBarline, MeasureOutputPlan, RepeatMapSpec, RepeatSectionSpec, ScheduledDirection,
    TempoMarkingSpec, VoiceStreamPlan,
};
pub use rendition::{
    build_engraving_layout, EngravingLayout, LayoutNote, MeasurePass, PrintedMeasure,
    ENGRAVING_LAYOUT_SCHEMA_VERSION,
};

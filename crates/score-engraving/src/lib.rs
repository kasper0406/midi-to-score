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

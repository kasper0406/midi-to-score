//! Engraving planning pipeline transforming unfolded notes/grid into an [`EngravingDocument`].

pub mod arpeggio_reconciliation;
pub mod direction_schedule;
pub mod document;
pub mod span_numbers;
pub mod voice_reachability;

pub use arpeggio_reconciliation::{
    apply_arpeggio_detection_with, assign_arpeggio_numbers, find_suppressed_arpeggio_groups,
    reconcile_arpeggios_for_osmd,
};
pub use direction_schedule::{
    schedule_measure_directions, DirectionPayload, ScheduleResult, ScheduledDirection,
};
pub use document::{
    build_engraving_document, build_engraving_document_with, EngravingDocument, EngravingInput,
    MeasureBarline, MeasureOutputPlan, RepeatMapSpec, RepeatSectionSpec, TempoMarkingSpec,
    VoiceStreamPlan,
};
pub use span_numbers::{allocate_doc_span_numbers, DocOrderKey};
pub use voice_reachability::{
    build_sv_reachability, resolve_ottava_span_voices, SvReachability,
};

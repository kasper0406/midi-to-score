pub mod config;
pub mod error;
pub mod events;
pub mod grid;
pub mod locks;
pub mod metre;
pub mod numeric;
pub mod pedal;
pub mod score;
pub mod silence;
pub mod vocabulary;

pub use config::{
    default_v1_0_0_buckets, BeatMetreRefinerRuntimeConfig, BeatMetreRuntimeConfig,
    FeatureSchemaConfig, Model1EventCalibration, Model1RuntimeConfig, ModelBucketContract,
    ModelContract, OttavaRuntimeConfig, ReconcilerRuntimeConfig, RerankRuntimeConfig,
    RuntimeConfig,
};
pub use error::{ScoreError, ScoreResult};
pub use events::{NoteEvent, PedalInterval, PedalLine, QuantizedNote, TimeSignature};
pub use grid::{legacy_beat_to_sec, legacy_sec_to_beat, BeatGridV2};
pub use locks::{shift_user_locks, LockKind, LockValue, UserOverrideLock};
pub use metre::MetreSegment;
pub use pedal::{compute_effective_sounding_offsets, merge_pedal_intervals, simplify_pedals};
pub use score::Score;
pub use silence::{
    sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence, DEFAULT_LEAD_MARGIN_SEC,
    DEFAULT_TAIL_MARGIN_SEC,
};

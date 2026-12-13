//! 3-lane per-staff voice beam assignment, chord partition caching, and coupled decoding.

pub mod active_notes;
pub mod beam;
pub mod coupled;
pub mod partitions;
pub mod pointers;

pub use active_notes::{
    act_sig, idle_bkt, idle_info, prune_active_notes, update_active_multi, update_active_single,
    ActiveNote, SurvivalTable,
};
pub use beam::{assign_voices_structured, VoiceAssignConfig, VoiceNoteInput, VOICE_TIE_EPS};
pub use coupled::{
    decode_durations_and_voices_coupled, decode_durations_and_voices_coupled_with,
    CoupledDecodeConfig,
};
pub use partitions::{
    build_partition_meta, generate_dynamic_chord_partitions, generate_static_chord_partitions,
    get_cached_static_partition_meta, ChordPartition, PartitionMeta,
    CHORD_PARTITIONS_CACHE_MAXSIZE,
};
pub use pointers::{
    prepare_voice_edge_tables, unpack_voice_logits_to_lag_probs, VoiceEdgeTables,
};

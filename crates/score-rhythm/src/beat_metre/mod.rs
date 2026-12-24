//! Deterministic BeatMetre candidate scoring, boundary refinement,
//! and conditional bar-phase/metre Viterbi refinement.

pub mod boundaries;
pub mod candidate_score;
pub(crate) mod grouping;
pub mod predictions;
pub mod refine;
pub(crate) mod written_scale;

pub use boundaries::{
    contiguous_bar_runs, extract_local_beat_onset_stats, refine_metre_boundaries_locally,
    LocalBeatOnsetStats,
};
pub use candidate_score::score_candidate_grid_with_beat_metre;
pub use predictions::{
    extract_beat_ts_change_peaks, log_softmax_rows_f64, resolve_downbeat_log_probs,
    resolve_downbeat_probs, resolve_downbeat_probs_calibrated, resolve_probs_2d, softmax_rows_f64,
    BeatMetrePredsView, M1RefinerInputs, BM_DP_GROUPINGS, NUM_PHASE_CLASSES, OCTAVE_DOUBLE,
    OCTAVE_HALF, OCTAVE_ONE,
};
pub use refine::{refine_grid_with_beat_metre, BeatMetreRefinerConfig};

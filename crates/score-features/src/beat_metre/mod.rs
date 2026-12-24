//! BeatMetre beat-synchronous symbolic feature extraction, M1 pooling, and window stitching.

pub mod beat_sync;
pub mod lag_similarity;
pub mod m1_summary;
pub mod rich_138;
pub mod windows;

pub use beat_sync::extract_beat_sync_features;
pub use lag_similarity::bidirectional_lag_cosine;
pub use m1_summary::{
    fill_m1_summary_features, normalize_timeline_origin_sec, round_decimal_9, softmax_rows_f32,
    softmax_rows_f64_to_f32, wts_denom_buckets, M1SummaryInput,
};
pub use rich_138::extract_bm_rich_138;
pub use windows::{
    plan_beat_metre_windows, stitch_beat_metre_predictions,
    stitch_beat_metre_predictions_with_phase, BeatMetrePredictions, BeatMetreWindowBatch,
    BeatMetreWindowPlan, BM_NUM_PHASE_CLASSES,
};

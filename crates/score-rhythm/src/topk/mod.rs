//! Closed-loop Top-K BeatGridV2 hypothesis reranking, disputed windowing, and written-scale selection.

pub mod disputed_windows;
pub mod metrics;
pub mod rerank;
pub mod scale;

pub use disputed_windows::{
    detect_disputed_time_span, select_disputed_note_windows, select_representative_note_windows,
    slice_pedals_for_notes, DisputedGridRef, NotePedalWindow,
};
pub use metrics::{
    aggregate_candidate_window_metrics, beat_sequence_key, blake2b_128,
    compute_beat_metre_candidate_score, compute_model2_grid_metrics_from_logits,
    extract_mean_written_ts_log_probs, grid_written_ts_log_prior, has_finite_scale_evidence,
    parse_scale_probs, resolve_comparable_dp_norms, scale_mismatch_penalty, Model1WrittenTsSummary,
    Model2GridMetrics,
};
pub use rerank::{
    rerank_beatgrids_with_model2, CandidateRerankDiagnostic, M1PriorInputs, RerankCandidate,
    RerankConfig,
};
pub use scale::{
    build_qpb_scale_candidates, detect_qpb_scale_direction, select_best_written_scale_sibling,
    select_qpb_scale_candidate, QpbScaleCandidate, QpbScaleDecision, QpbScaleDirection,
    QpbScaleRepairConfig, WrittenScaleDecision, WrittenScaleSelection,
};

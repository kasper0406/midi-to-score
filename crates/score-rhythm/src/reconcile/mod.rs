pub mod api;
pub mod auto_slow;
pub mod config;
pub mod dp;
pub mod level_selector;
pub mod locks;
pub mod rescore;
pub mod written_ts;

pub use api::{
    reconcile_beats_semi_markov, reconcile_beats_semi_markov_with_ref, reconcile_beats_topk,
    reconcile_beats_topk_with_stats, reconcile_beats_topk_with_stats_with_ref,
    reconcile_beats_with_opening_parity, BeatGridHypothesis, DpInvocationStats,
};
pub use auto_slow::{compute_ibi_55_tail_prob, ReconciliationContext, VirtualEmissions};
pub use config::{
    build_missed_beat_prefix, compute_tok_stride, frames_to_coarse_bin, huber, EmissionsView,
    FloatElem, ReconcilerConfig, ReconcilerError, COARSE_BRIDGE_BLOCK, DP_GROUPINGS,
    MAX_FERMATA_FRAMES, MAX_IBI_FRAMES, MIN_IBI_FRAMES, WRITTEN_TS_DEFAULT_GROUPING_ID,
};
pub use dp::{align_global_bar_phase, reconcile_dp_core, ReconcileDpOutput};
pub use level_selector::{
    build_delta_plus_ctx_48, compute_pre_ambiguity, dp_features_from_terms, extract_bm_features_14,
    extract_dp_features_16, extract_symbolic_features_18, grids_near_identical,
    prepare_symbolic_cache, score_selector_mlp, select_best_level_candidate, LevelCandidateInput,
    LevelSelectorDecision, SymbolicCache, LEVEL_SELECTOR_HIDDEN_DIM, LEVEL_SELECTOR_IN_DIM,
    LEVEL_SELECTOR_TAU, LEVEL_SELECTOR_Z_CLIP,
};
pub use locks::{
    assign_beat_written_ts_locks, check_conflicting_overlapping_span_locks, parse_user_locks,
    respects_user_locks, subtract_intervals, ParsedUserLocks,
};
pub use rescore::{
    decompose_beatgrid_under_emissions, dominant_segment, downbeat_overlap_ratio, is_distinct_grid,
    point_recall, score_beatgrid_under_emissions, DpScoreTerms,
};
pub use written_ts::{build_beat_grid_v2, resolve_written_ts_per_segment};

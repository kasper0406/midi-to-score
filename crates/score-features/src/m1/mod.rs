//! Model 1 (50 Hz frame / 25 Hz token / 1.56 Hz global context) encoders and window slicers.

pub mod events;
pub mod frames;
pub mod global;
pub mod targets;

pub use events::{extract_event_clusters_window_v14, EventClusterWindow};
pub use frames::{
    compute_cluster_index_periodicity, compute_slow_comb_6, compute_stream_ioi_and_bt,
    encode_piece_frames, encode_piece_frames_with_dim,
};
pub use global::{
    extract_global_context_frames, extract_global_context_frames_70, model1_global_slice_bounds,
    slice_model1_global_window, GlobalContextWindow, GlobalSliceBounds,
};
pub use targets::{
    build_model1_targets, ibi_sec_to_soft_target, model1_window_slice_bounds, slice_model1_window,
    Model1Targets, Model1Window, WindowSliceBounds,
};

//! Measure layout, pickup trimming, metre synchronization, beat-grid views, and measure maps.

pub mod bar_positions;
pub mod measure_map;
pub mod measures;
pub mod metre;
pub mod pickup;

pub use bar_positions::{beat_to_sec_for_grid, beat_to_sec_with, GridInput};
pub use measure_map::{build_measure_map, build_measure_map_with, MeasureMapEntry};
pub use measures::{build_measure_layout, LayoutMetadata, UnfoldedLayout};
pub use metre::{key_for_bar, sync_time_sig_for_measure_length, time_sig_for_bar};
pub use pickup::{resolve_pickup_bounds, PickupBounds};

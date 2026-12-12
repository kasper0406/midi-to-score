use serde::{Deserialize, Serialize};

use crate::events::{PedalLine, QuantizedNote};
use crate::grid::BeatGridV2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub beat_grid: BeatGridV2,
    pub key_fifths: i32,
    pub key_mode: String,
    pub notes: Vec<QuantizedNote>,
    pub pedal_lines: Vec<PedalLine>,
    pub title: String,
    pub composer: String,
    pub trim_offset_sec: f64,
}

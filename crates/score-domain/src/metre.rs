use serde::{Deserialize, Serialize};

use crate::events::TimeSignature;
use crate::vocabulary::{
    parse_ts_label, PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_IS_COMPOUND, PULSE_GROUPING_NAMES,
    WRITTEN_TS_NAMES,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MetreSegment {
    pub start_bar: i32,
    pub end_bar: i32,
    pub pulse_grouping_id: usize,
    pub written_ts_id: usize,
    pub quarters_per_beat: f64,
    pub runner_up_ts_id: Option<usize>,
    pub ts_margin: f64,
}

impl MetreSegment {
    #[inline]
    pub fn beats_per_bar(&self) -> i32 {
        PULSE_GROUPING_BEATS_PER_BAR
            .get(self.pulse_grouping_id)
            .copied()
            .unwrap_or(4)
    }

    #[inline]
    pub fn is_compound(&self) -> bool {
        PULSE_GROUPING_IS_COMPOUND
            .get(self.pulse_grouping_id)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn pulse_grouping_label(&self) -> &'static str {
        PULSE_GROUPING_NAMES
            .get(self.pulse_grouping_id)
            .copied()
            .unwrap_or("other")
    }

    pub fn time_signature(&self) -> TimeSignature {
        let label = WRITTEN_TS_NAMES
            .get(self.written_ts_id)
            .copied()
            .unwrap_or("other");
        if label == "other" {
            return TimeSignature {
                numerator: self.beats_per_bar(),
                denominator: 4,
            };
        }
        if let Some((n, d)) = parse_ts_label(label) {
            TimeSignature {
                numerator: n,
                denominator: d,
            }
        } else {
            TimeSignature {
                numerator: 4,
                denominator: 4,
            }
        }
    }
}

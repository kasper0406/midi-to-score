use serde::{Deserialize, Serialize};

use crate::vocabulary::{ts_beats_per_bar, ts_is_compound, ts_quarters_per_bar, ts_quarters_per_beat};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSignature {
    pub numerator: i32,
    pub denominator: i32,
}

impl TimeSignature {
    #[inline]
    pub fn is_compound(self) -> bool {
        ts_is_compound(self.numerator, self.denominator)
    }

    #[inline]
    pub fn beats_per_bar(self) -> i32 {
        ts_beats_per_bar(self.numerator, self.denominator)
    }

    #[inline]
    pub fn quarters_per_beat(self) -> f64 {
        ts_quarters_per_beat(self.numerator, self.denominator)
    }

    #[inline]
    pub fn quarters_per_bar(self) -> f64 {
        ts_quarters_per_bar(self.numerator, self.denominator)
    }

    pub fn label(self) -> String {
        format!("{}/{}", self.numerator, self.denominator)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteEvent {
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub pitch: i32,
    pub velocity: i32,
    pub note_id: String,
}

impl NoteEvent {
    #[inline]
    pub fn duration_sec(&self) -> f64 {
        (self.offset_sec - self.onset_sec).max(0.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PedalInterval {
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub value: f64,
}

impl PedalInterval {
    #[inline]
    pub fn duration_sec(self) -> f64 {
        (self.offset_sec - self.onset_sec).max(0.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PedalLine {
    pub onset_beat: f64,
    pub offset_beat: f64,
    pub onset_quarter: f64,
    pub offset_quarter: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedNote {
    pub note_id: String,
    pub pitch: i32,
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub velocity: i32,
    pub onset_beat: f64,
    pub duration_beat: f64,
    pub onset_quarter: f64,
    pub duration_quarter: f64,
    pub measure: i32,
    pub beat_in_measure: f64,
    pub subdivision: i32,
    pub staff: i32,
    pub voice: i32,
    pub step: String,
    pub alter: i32,
    pub octave: i32,
    pub is_grace: bool,
    pub is_staccato: bool,
    pub under_pedal: bool,
}

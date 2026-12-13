//! Musical interpretation modules (`dynamics`, `ottava`, `ornaments`) and shared measure layout.

pub mod clefs;
pub mod dynamics;
pub mod ornaments;
pub mod ottava;
pub mod repeats;
pub mod simplify;
pub mod tempo;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Divisions per quarter note used across quantization, interpretation, and MusicXML export.
pub const DIVISIONS_PER_QUARTER: i32 = 24;

/// Errors returned when constructing or validating engraving interpretation structures.
#[derive(Debug, Error)]
pub enum EngravingError {
    #[error("invalid measure layout: {0}")]
    InvalidLayout(String),
    #[error("{0}")]
    InvalidSimplifyMode(String),
}

/// Contiguous per-measure global division bounds and metrical beat lengths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasureLayout {
    pub first_measure: i32,
    pub last_measure: i32,
    pub total_divs: i32,
    pub starts: Vec<i32>,
    pub ends: Vec<i32>,
    pub beat_divs: Vec<i32>,
}

impl MeasureLayout {
    /// Construct and validate a contiguous measure layout covering `first_measure..=last_measure`.
    pub fn new(
        first_measure: i32,
        last_measure: i32,
        total_divs: i32,
        starts: Vec<i32>,
        ends: Vec<i32>,
        beat_divs: Vec<i32>,
    ) -> Result<Self, EngravingError> {
        if last_measure < first_measure {
            if !starts.is_empty() || !ends.is_empty() || !beat_divs.is_empty() {
                return Err(EngravingError::InvalidLayout(
                    "empty measure range must have empty bounds".to_string(),
                ));
            }
            return Ok(Self {
                first_measure,
                last_measure,
                total_divs,
                starts,
                ends,
                beat_divs,
            });
        }
        let expected = (last_measure - first_measure + 1) as usize;
        if starts.len() != expected || ends.len() != expected || beat_divs.len() != expected {
            return Err(EngravingError::InvalidLayout(format!(
                "expected {expected} measures, got starts={}, ends={}, beat_divs={}",
                starts.len(),
                ends.len(),
                beat_divs.len()
            )));
        }
        Ok(Self {
            first_measure,
            last_measure,
            total_divs,
            starts,
            ends,
            beat_divs: beat_divs.into_iter().map(|b| b.max(1)).collect(),
        })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.last_measure < self.first_measure || self.starts.is_empty()
    }

    #[inline]
    pub fn measure_index(&self, m: i32) -> Option<usize> {
        if m < self.first_measure || m > self.last_measure {
            return None;
        }
        let idx = (m - self.first_measure) as usize;
        (idx < self.starts.len()).then_some(idx)
    }

    #[inline]
    pub fn start(&self, m: i32) -> i32 {
        self.measure_index(m).map_or(0, |i| self.starts[i])
    }

    #[inline]
    pub fn end(&self, m: i32) -> i32 {
        self.measure_index(m).map_or(0, |i| self.ends[i])
    }

    #[inline]
    pub fn length(&self, m: i32) -> i32 {
        self.measure_index(m)
            .map_or(0, |i| self.ends[i] - self.starts[i])
    }

    #[inline]
    pub fn beat_divs_for(&self, m: i32) -> i32 {
        self.measure_index(m)
            .map_or(DIVISIONS_PER_QUARTER, |i| self.beat_divs[i].max(1))
    }

    /// Map global division `d` into `(measure, rel_div)` clamped to `[first_start, total_divs]`.
    pub fn div_to_measure_rel(&self, d: i32) -> (i32, i32) {
        if self.is_empty() {
            return (self.first_measure, 0);
        }
        let first_start = self.starts[0];
        let d_clamped = d.clamp(first_start, self.total_divs);
        if d_clamped == self.total_divs {
            let last_idx = self.starts.len() - 1;
            return (
                self.last_measure,
                self.ends[last_idx] - self.starts[last_idx],
            );
        }
        let mut lo: usize = 0;
        let mut hi: usize = self.starts.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if d_clamped < self.ends[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let m = self.first_measure + (lo as i32);
        let m_len = self.ends[lo] - self.starts[lo];
        let rel = (d_clamped - self.starts[lo]).clamp(0, m_len);
        (m, rel)
    }

    /// Map an exclusive global end division `[start, g_end)` into `(end_measure, end_div in 1..=m_len)`.
    pub fn end_div_to_measure_rel(&self, g_end: i32) -> (i32, i32) {
        if self.is_empty() {
            return (self.first_measure, 0);
        }
        let first_start = self.starts[0];
        let clamped = (g_end.min(self.total_divs)).max(first_start + 1);
        let (m_end, rel_m1) = self.div_to_measure_rel(clamped - 1);
        (m_end, rel_m1 + 1)
    }

    /// Exact duration of `[a, b)` in metrical beats respecting metre changes.
    pub fn span_beats(&self, a: i32, b: i32) -> f64 {
        if b <= a || self.is_empty() {
            return 0.0;
        }
        let (mut m_cur, _) = self.div_to_measure_rel(a);
        let mut pos = a;
        let mut acc = 0.0;
        while pos < b && m_cur <= self.last_measure {
            let m_end = self.end(m_cur);
            let seg_e = b.min(m_end);
            if seg_e > pos {
                let b_divs = self.beat_divs_for(m_cur).max(1);
                acc += (seg_e - pos) as f64 / (b_divs as f64);
                pos = seg_e;
            }
            m_cur += 1;
        }
        acc
    }
}

#[inline]
pub(crate) fn crosses_any_boundary(start_g: i32, end_g: i32, boundaries: &[i32]) -> bool {
    boundaries.iter().any(|&b| start_g < b && b < end_g)
}

//! Unified beat-grid view supporting both legacy `BeatGrid` and `BeatGridV2` timing queries.

use score_domain::events::TimeSignature;
use score_domain::grid::{legacy_beat_to_sec, BeatGridV2};

/// Borrowed view of either a legacy `BeatGrid` or an authoritative `BeatGridV2`.
#[derive(Debug, Clone)]
pub struct GridInput<'a> {
    pub beats_sec: &'a [f64],
    pub downbeat_indices: &'a [usize],
    pub time_signature: TimeSignature,
    pub pickup_beats: usize,
    pub tempo_bpm_median: f64,
    pub grid_v2: Option<&'a BeatGridV2>,
}

impl<'a> GridInput<'a> {
    /// Wrap an authoritative [`BeatGridV2`] as a [`GridInput`].
    pub fn from_v2(grid: &'a BeatGridV2) -> Self {
        Self {
            beats_sec: &grid.beats_sec,
            downbeat_indices: &grid.downbeat_indices,
            time_signature: grid.time_signature(),
            pickup_beats: grid.pickup_beats,
            tempo_bpm_median: grid.tempo_bpm_median,
            grid_v2: Some(grid),
        }
    }

    /// Evaluate `beat_to_sec` uniformly on either `BeatGrid` or `BeatGridV2`.
    #[inline]
    pub fn beat_to_sec(&self, beat_pos: f64) -> f64 {
        if let Some(gv2) = self.grid_v2 {
            gv2.beat_to_sec(beat_pos)
        } else {
            legacy_beat_to_sec(self.beats_sec, self.tempo_bpm_median, beat_pos)
        }
    }
}

/// Evaluate `beat_to_sec` on a [`GridInput`], delegating to an optional custom timing callback first.
#[inline]
pub fn beat_to_sec_with<'a, F>(
    grid: &GridInput<'a>,
    beat_pos: f64,
    custom_beat_to_sec: &mut Option<F>,
) -> f64
where
    F: FnMut(f64) -> Option<f64>,
{
    if let Some(ref mut cb) = custom_beat_to_sec {
        if let Some(val) = cb(beat_pos) {
            return val;
        }
    }
    grid.beat_to_sec(beat_pos)
}

/// Evaluate `beat_to_sec` on a legacy or v2 beat grid without a Python callback.
#[inline]
pub fn beat_to_sec_for_grid(grid: &GridInput<'_>, beat_pos: f64) -> f64 {
    grid.beat_to_sec(beat_pos)
}

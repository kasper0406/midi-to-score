use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{ScoreError, ScoreResult};
use crate::events::TimeSignature;
use crate::locks::{shift_user_locks, UserOverrideLock};
use crate::metre::MetreSegment;
use crate::numeric::searchsorted_right;
use crate::vocabulary::written_ts_quarters_per_beat;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatGridV2 {
    pub beats_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
    pub metre_segments: Vec<MetreSegment>,
    pub pickup_beats: usize,
    pub tempo_bpm_median: f64,
    pub beat_confidences: Vec<f64>,
    pub locks: Vec<UserOverrideLock>,
    pub debug: BTreeMap<String, f64>,
    beat_bar: Vec<i32>,
    beat_in_bar: Vec<i32>,
    beat_seg: Vec<usize>,
    beat_cum_q: Vec<f64>,
}

/// Legacy single-TS `sec_to_beat` formula matching `BeatGrid.sec_to_beat`.
pub fn legacy_sec_to_beat(beats: &[f64], tempo_bpm_median: f64, t_sec: f64) -> f64 {
    let n = beats.len();
    if n == 0 {
        return t_sec * (tempo_bpm_median / 60.0);
    }
    if n == 1 {
        let ibi = 60.0 / tempo_bpm_median.max(1e-3);
        return (t_sec - beats[0]) / ibi;
    }
    if t_sec <= beats[0] {
        let ibi0 = (beats[1] - beats[0]).max(1e-3);
        return (t_sec - beats[0]) / ibi0;
    }
    if t_sec >= beats[n - 1] {
        let ibil = (beats[n - 1] - beats[n - 2]).max(1e-3);
        return ((n - 1) as f64) + (t_sec - beats[n - 1]) / ibil;
    }
    let lo = searchsorted_right(beats, t_sec).saturating_sub(1).min(n - 2);
    let span = (beats[lo + 1] - beats[lo]).max(1e-6);
    (lo as f64) + (t_sec - beats[lo]) / span
}

/// Legacy single-TS `beat_to_sec` formula matching `BeatGrid.beat_to_sec`.
pub fn legacy_beat_to_sec(beats: &[f64], tempo_bpm_median: f64, beat_pos: f64) -> f64 {
    let n = beats.len();
    if n == 0 {
        return beat_pos * (60.0 / tempo_bpm_median.max(1e-3));
    }
    if n == 1 {
        return beats[0] + beat_pos * (60.0 / tempo_bpm_median.max(1e-3));
    }
    if beat_pos <= 0.0 {
        return beats[0] + beat_pos * (beats[1] - beats[0]).max(1e-3);
    }
    if beat_pos >= (n - 1) as f64 {
        return beats[n - 1] + (beat_pos - ((n - 1) as f64)) * (beats[n - 1] - beats[n - 2]).max(1e-3);
    }
    let idx = (beat_pos as usize).min(n - 2);
    let frac = beat_pos - (idx as f64);
    beats[idx] + frac * (beats[idx + 1] - beats[idx])
}

impl BeatGridV2 {
    pub fn new(
        beats_sec: Vec<f64>,
        downbeat_indices: Vec<usize>,
        metre_segments: Vec<MetreSegment>,
        pickup_beats: usize,
        tempo_bpm_median: f64,
        beat_confidences: Vec<f64>,
        locks: Vec<UserOverrideLock>,
        debug: BTreeMap<String, f64>,
    ) -> Self {
        let n_b = beats_sec.len();
        let mut beat_bar = vec![0i32; n_b];
        let mut beat_in_bar = vec![0i32; n_b];
        let mut beat_seg = vec![0usize; n_b];
        let mut beat_cum_q = vec![0.0f64; n_b];

        let mut realized_pickup = pickup_beats;
        if n_b > 0 {
            let db_set: HashSet<usize> = downbeat_indices.iter().copied().collect();
            let first_db = downbeat_indices.first().copied().unwrap_or(0);
            realized_pickup = first_db;

            let mut bar_idx: i32 = if first_db > 0 { 0 } else { 1 };
            let mut bib: i32 = 0;
            for i in 0..n_b {
                if db_set.contains(&i) {
                    bar_idx = if i == first_db { 1 } else { bar_idx + 1 };
                    bib = 0;
                }
                beat_bar[i] = bar_idx;
                beat_in_bar[i] = bib;
                bib += 1;
            }

            for i in 0..n_b {
                let b_num = (beat_bar[i] - 1).max(0);
                let mut seg_i = 0usize;
                let mut matched = false;
                for (si, seg) in metre_segments.iter().enumerate() {
                    if seg.start_bar <= b_num && b_num < seg.end_bar {
                        seg_i = si;
                        matched = true;
                        break;
                    }
                }
                if !matched && !metre_segments.is_empty() {
                    seg_i = metre_segments.len() - 1;
                }
                beat_seg[i] = seg_i;
            }

            let mut cum = 0.0f64;
            for i in 0..n_b {
                beat_cum_q[i] = cum;
                let qpb = metre_segments
                    .get(beat_seg[i])
                    .map(|s| s.quarters_per_beat)
                    .unwrap_or(1.0);
                cum += qpb;
            }
        }

        Self {
            beats_sec,
            downbeat_indices,
            metre_segments,
            pickup_beats: realized_pickup,
            tempo_bpm_median,
            beat_confidences,
            locks,
            debug,
            beat_bar,
            beat_in_bar,
            beat_seg,
            beat_cum_q,
        }
    }

    pub fn downbeats_sec(&self) -> Vec<f64> {
        self.downbeat_indices
            .iter()
            .filter_map(|&i| self.beats_sec.get(i).copied())
            .collect()
    }

    pub fn time_signature(&self) -> TimeSignature {
        self.metre_segments
            .first()
            .map(|s| s.time_signature())
            .unwrap_or(TimeSignature {
                numerator: 4,
                denominator: 4,
            })
    }

    pub fn segment_at_beat(&self, beat_idx: isize) -> MetreSegment {
        if self.metre_segments.is_empty() {
            return MetreSegment {
                start_bar: 0,
                end_bar: 1_000_000,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 0.0,
            };
        }
        if self.beat_seg.is_empty() {
            return self.metre_segments[0];
        }
        let i = beat_idx.clamp(0, (self.beat_seg.len() - 1) as isize) as usize;
        self.metre_segments[self.beat_seg[i]]
    }

    #[inline]
    pub fn sec_to_beat(&self, t_sec: f64) -> f64 {
        legacy_sec_to_beat(&self.beats_sec, self.tempo_bpm_median, t_sec)
    }

    pub fn secs_to_beats(&self, times_sec: &[f64]) -> Vec<f64> {
        times_sec.iter().map(|&t| self.sec_to_beat(t)).collect()
    }

    #[inline]
    pub fn beat_to_sec(&self, beat_pos: f64) -> f64 {
        legacy_beat_to_sec(&self.beats_sec, self.tempo_bpm_median, beat_pos)
    }

    pub fn beat_to_quarter(&self, beat_pos: f64) -> f64 {
        let n = self.beat_cum_q.len();
        if n == 0 {
            return beat_pos;
        }
        if beat_pos <= 0.0 {
            let qpb0 = self.segment_at_beat(0).quarters_per_beat;
            return self.beat_cum_q[0] + beat_pos * qpb0;
        }
        if beat_pos >= (n - 1) as f64 {
            let qpbl = self.segment_at_beat((n - 1) as isize).quarters_per_beat;
            return self.beat_cum_q[n - 1] + (beat_pos - ((n - 1) as f64)) * qpbl;
        }
        let lo = (beat_pos as usize).min(n - 2);
        let frac = beat_pos - (lo as f64);
        self.beat_cum_q[lo] + frac * (self.beat_cum_q[lo + 1] - self.beat_cum_q[lo])
    }

    pub fn beats_to_quarters(&self, beat_positions: &[f64]) -> Vec<f64> {
        beat_positions.iter().map(|&b| self.beat_to_quarter(b)).collect()
    }

    pub fn quarter_to_beat(&self, quarter_pos: f64) -> f64 {
        let n = self.beat_cum_q.len();
        if n == 0 {
            return quarter_pos;
        }
        let q0 = self.beat_cum_q[0];
        if quarter_pos <= q0 {
            let qpb0 = self.segment_at_beat(0).quarters_per_beat.max(1e-6);
            return (quarter_pos - q0) / qpb0;
        }
        let ql = self.beat_cum_q[n - 1];
        if quarter_pos >= ql {
            let qpbl = self.segment_at_beat((n - 1) as isize).quarters_per_beat.max(1e-6);
            return ((n - 1) as f64) + (quarter_pos - ql) / qpbl;
        }
        let lo = searchsorted_right(&self.beat_cum_q, quarter_pos)
            .saturating_sub(1)
            .min(n - 2);
        let span = (self.beat_cum_q[lo + 1] - self.beat_cum_q[lo]).max(1e-6);
        (lo as f64) + (quarter_pos - self.beat_cum_q[lo]) / span
    }

    pub fn beat_to_bar_and_beat(&self, beat_pos: f64) -> (i32, f64, MetreSegment) {
        let n = self.beats_sec.len();
        if n == 0 || self.downbeat_indices.is_empty() {
            let seg0 = self.segment_at_beat(0);
            let bpb0 = seg0.beats_per_bar().max(1);
            let m = 1 + ((beat_pos + 1e-5).max(0.0) / (bpb0 as f64)).floor() as i32;
            let bib = (beat_pos - (((m - 1) * bpb0) as f64)).max(0.0);
            return (m, bib, seg0);
        }

        let db0 = self.downbeat_indices[0];
        if db0 > 0 && beat_pos < (db0 as f64) - 1e-5 {
            return (0, beat_pos.max(0.0), self.segment_at_beat(0));
        }

        let lo = self
            .downbeat_indices
            .partition_point(|&db| (db as f64) <= beat_pos + 1e-5)
            .saturating_sub(1)
            .min(self.downbeat_indices.len() - 1);

        let db_b = self.downbeat_indices[lo];
        let mut seg = self.segment_at_beat(db_b as isize);
        let mut rel = (beat_pos - (db_b as f64)).max(0.0);
        let mut measure = (lo + 1) as i32;
        if lo == self.downbeat_indices.len() - 1 {
            let bpb = seg.beats_per_bar().max(1);
            if rel >= (bpb as f64) - 1e-5 {
                let extra_bars = ((rel + 1e-5) / (bpb as f64)).floor() as i32;
                measure += extra_bars;
                rel = (rel - ((extra_bars * bpb) as f64)).max(0.0);
                seg = self.segment_at_beat((n - 1) as isize);
            }
        }
        (measure, rel, seg)
    }

    pub fn beats_to_bars_and_beats(&self, beat_positions: &[f64]) -> (Vec<i32>, Vec<f64>, Vec<f64>, Vec<i32>) {
        let len = beat_positions.len();
        let mut meas = Vec::with_capacity(len);
        let mut bib = Vec::with_capacity(len);
        let mut qpbs = Vec::with_capacity(len);
        let mut bpbs = Vec::with_capacity(len);
        for &bp in beat_positions {
            let (m, b, seg) = self.beat_to_bar_and_beat(bp);
            meas.push(m);
            bib.push(b);
            qpbs.push(seg.quarters_per_beat);
            bpbs.push(seg.beats_per_bar().max(1));
        }
        (meas, bib, qpbs, bpbs)
    }

    pub fn beats_to_bar_rem_q(&self, beat_positions: &[f64]) -> Vec<f64> {
        let db0 = self.downbeat_indices.first().copied().unwrap_or(0) as f64;
        beat_positions
            .iter()
            .map(|&bp| {
                let (m, bib, seg) = self.beat_to_bar_and_beat(bp);
                let bpb = seg.beats_per_bar().max(1) as f64;
                let rem_b = if db0 > 0.0 && m == 0 {
                    (db0 - bp).max(0.0)
                } else {
                    (bpb - bib).max(0.0)
                };
                rem_b * seg.quarters_per_beat.max(0.0625)
            })
            .collect()
    }

    pub fn sec_to_bar_and_beat(&self, t_sec: f64) -> (i32, f64, MetreSegment, f64) {
        let b_pos = self.sec_to_beat(t_sec);
        let n = self.beats_sec.len();
        if n == 0 {
            let ibi = 60.0 / self.tempo_bpm_median.max(1.0);
            return (1, b_pos.max(0.0), self.segment_at_beat(0), ibi);
        }
        let b_floor = (b_pos.floor() as isize).clamp(0, (n - 1) as isize) as usize;
        let (measure, bib, seg) = self.beat_to_bar_and_beat(b_pos);
        let ibi = if b_floor + 1 < n {
            (self.beats_sec[b_floor + 1] - self.beats_sec[b_floor]).max(0.1)
        } else if b_floor > 0 {
            (self.beats_sec[b_floor] - self.beats_sec[b_floor - 1]).max(0.1)
        } else {
            60.0 / self.tempo_bpm_median.max(1.0)
        };
        (measure, bib, seg, ibi)
    }

    pub fn measure_time_signatures(&self) -> Vec<(i32, i32, TimeSignature)> {
        if self.metre_segments.is_empty() {
            return vec![(0, 1_000_000, self.time_signature())];
        }
        self.metre_segments
            .iter()
            .map(|seg| (seg.start_bar, seg.end_bar, seg.time_signature()))
            .collect()
    }

    pub fn rescale_segment_denominator(
        &self,
        start_bar: i32,
        end_bar: i32,
        new_written_ts_id: usize,
    ) -> Self {
        let mut new_segs = Vec::with_capacity(self.metre_segments.len() + 2);
        for seg in &self.metre_segments {
            if seg.end_bar <= start_bar || seg.start_bar >= end_bar {
                new_segs.push(*seg);
            } else {
                if seg.start_bar < start_bar {
                    new_segs.push(MetreSegment {
                        start_bar: seg.start_bar,
                        end_bar: start_bar,
                        ..*seg
                    });
                }
                let ov_lo = seg.start_bar.max(start_bar);
                let ov_hi = seg.end_bar.min(end_bar);
                let new_qpb = written_ts_quarters_per_beat(new_written_ts_id, Some(seg.pulse_grouping_id));
                new_segs.push(MetreSegment {
                    start_bar: ov_lo,
                    end_bar: ov_hi,
                    pulse_grouping_id: seg.pulse_grouping_id,
                    written_ts_id: new_written_ts_id,
                    quarters_per_beat: new_qpb,
                    runner_up_ts_id: Some(seg.written_ts_id),
                    ts_margin: 0.0,
                });
                if seg.end_bar > end_bar {
                    new_segs.push(MetreSegment {
                        start_bar: end_bar,
                        end_bar: seg.end_bar,
                        ..*seg
                    });
                }
            }
        }
        Self::new(
            self.beats_sec.clone(),
            self.downbeat_indices.clone(),
            new_segs,
            self.pickup_beats,
            self.tempo_bpm_median,
            self.beat_confidences.clone(),
            self.locks.clone(),
            self.debug.clone(),
        )
    }

    pub fn shift_time(&self, delta_sec: f64) -> ScoreResult<Self> {
        if !delta_sec.is_finite() {
            return Err(ScoreError::InvalidArgument(format!(
                "delta_sec must be finite, got {delta_sec}"
            )));
        }
        if delta_sec == 0.0 {
            return Ok(self.clone());
        }
        let shifted_beats: Vec<f64> = self.beats_sec.iter().map(|&t| t + delta_sec).collect();
        let shifted_locks = shift_user_locks(&self.locks, delta_sec, None)?;
        Ok(Self::new(
            shifted_beats,
            self.downbeat_indices.clone(),
            self.metre_segments.clone(),
            self.pickup_beats,
            self.tempo_bpm_median,
            self.beat_confidences.clone(),
            shifted_locks,
            self.debug.clone(),
        ))
    }

    pub fn beat_bar(&self) -> &[i32] {
        &self.beat_bar
    }

    pub fn beat_in_bar(&self) -> &[i32] {
        &self.beat_in_bar
    }

    pub fn beat_seg(&self) -> &[usize] {
        &self.beat_seg
    }

    pub fn beat_cum_q(&self) -> &[f64] {
        &self.beat_cum_q
    }
}

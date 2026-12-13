//! Negative-lead opening beat extension and lock-aware effective BeatGridV2 construction.

use std::collections::BTreeMap;

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::grid::BeatGridV2;
use score_domain::locks::LockKind;
use score_domain::metre::MetreSegment;
use score_domain::numeric::median_f64;
use score_rhythm::respects_user_locks;

use super::BeatMode;

/// Resolved negative-lead extension output (effective grid, shifted non-negative onsets & beat modes).
#[derive(Debug, Clone, PartialEq)]
pub struct NegativeLeadResolution {
    pub effective_grid: BeatGridV2,
    pub onset_beats: Vec<f64>,
    pub beat_modes: BTreeMap<i64, BeatMode>,
    pub lead_shift: usize,
}

fn locks_overlap_opening_window(grid: &BeatGridV2, win_lo: float_t, win_hi: float_t) -> bool {
    let anchor_hi = grid
        .downbeat_indices
        .first()
        .and_then(|&di| grid.beats_sec.get(di))
        .map(|&db_t| win_hi.max(db_t + 0.05))
        .unwrap_or(win_hi);

    for lk in &grid.locks {
        let t0 = lk.time_sec;
        if !t0.is_finite() {
            return true;
        }
        match lk.kind {
            LockKind::Beat | LockKind::Downbeat => {
                if win_lo - 0.05 <= t0 && t0 <= anchor_hi {
                    return true;
                }
            }
            LockKind::Grouping | LockKind::WrittenTs | LockKind::TempoScale => {
                let t1 = lk.end_time_sec.unwrap_or(1e9);
                if !t1.is_finite() {
                    return true;
                }
                if t1 > t0 + 1e-9 && t0 <= win_hi && t1 > win_lo + 1e-6 {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(non_camel_case_types)]
type float_t = f64;

/// Resolve Model 2 negative-lead opening onsets into an effective BeatGridV2 when permitted by user locks.
pub fn resolve_negative_lead_effective_grid(
    grid: &BeatGridV2,
    onset_beats: &[f64],
    is_grace: &[bool],
    beat_modes: &BTreeMap<i64, BeatMode>,
    tempo_reference_grid: Option<&BeatGridV2>,
) -> ScoreResult<NegativeLeadResolution> {
    if onset_beats.len() != is_grace.len() {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_beats length ({}) != is_grace length ({})",
            onset_beats.len(),
            is_grace.len()
        )));
    }

    let mut min_non_grace = f64::INFINITY;
    let mut has_non_grace = false;
    for (&ob, &gr) in onset_beats.iter().zip(is_grace.iter()) {
        if !gr {
            if !has_non_grace || ob < min_non_grace {
                min_non_grace = ob;
            }
            has_non_grace = true;
        }
    }

    let clamp_fallback = || NegativeLeadResolution {
        effective_grid: grid.clone(),
        onset_beats: onset_beats.iter().map(|&v| v.max(0.0)).collect(),
        beat_modes: beat_modes.clone(),
        lead_shift: 0,
    };

    if !has_non_grace || min_non_grace >= -1e-4 || grid.beats_sec.len() < 2 {
        return Ok(clamp_fallback());
    }

    let lead_shift_i = ((-min_non_grace) - 1e-4).ceil() as isize;
    if lead_shift_i <= 0 {
        return Ok(clamp_fallback());
    }
    let lead_shift = (lead_shift_i as usize).min(4);

    let head_len = grid.beats_sec.len().min(8);
    let mut valid_ibis = Vec::with_capacity(head_len.saturating_sub(1));
    for w in grid.beats_sec[..head_len].windows(2) {
        let dt = w[1] - w[0];
        if dt.is_finite() && dt > 1e-3 {
            valid_ibis.push(dt);
        }
    }
    let ibi0 = if !valid_ibis.is_empty() {
        median_f64(&valid_ibis)?.clamp(0.15, 3.0)
    } else {
        (60.0 / grid.tempo_bpm_median.max(20.0)).clamp(0.15, 3.0)
    };

    let b0 = grid.beats_sec[0];
    let prep_beats: Vec<f64> = (0..lead_shift)
        .map(|k| b0 - ibi0 * ((lead_shift - k) as f64))
        .collect();
    if locks_overlap_opening_window(grid, prep_beats[0], b0 + 0.05) {
        return Ok(clamp_fallback());
    }

    let mut new_dbs: Vec<usize> = grid
        .downbeat_indices
        .iter()
        .map(|&di| di + lead_shift)
        .collect();
    let bpb0 = grid.segment_at_beat(0).beats_per_bar().max(1) as usize;
    let mut extra_bars = 0usize;
    if !new_dbs.is_empty() {
        while new_dbs[0] >= bpb0 {
            let next_db = new_dbs[0] - bpb0;
            new_dbs.insert(0, next_db);
            extra_bars += 1;
        }
    }

    let new_segs: Vec<MetreSegment> = if extra_bars > 0 && !grid.metre_segments.is_empty() {
        let eb = extra_bars as i32;
        grid.metre_segments
            .iter()
            .enumerate()
            .map(|(idx_s, seg)| {
                if idx_s == 0 {
                    MetreSegment {
                        start_bar: 0,
                        end_bar: seg.end_bar + eb,
                        ..*seg
                    }
                } else {
                    MetreSegment {
                        start_bar: seg.start_bar + eb,
                        end_bar: seg.end_bar + eb,
                        ..*seg
                    }
                }
            })
            .collect()
    } else {
        grid.metre_segments.clone()
    };

    let new_confs = if !grid.beat_confidences.is_empty() {
        let mut c = vec![0.5_f64; lead_shift];
        c.extend_from_slice(&grid.beat_confidences);
        c
    } else {
        Vec::new()
    };

    let mut eff_beats = prep_beats;
    eff_beats.extend_from_slice(&grid.beats_sec);
    let pickup_beats = new_dbs.first().copied().unwrap_or(0);
    let cand_eff_grid = BeatGridV2::new(
        eff_beats,
        new_dbs,
        new_segs,
        pickup_beats,
        grid.tempo_bpm_median,
        new_confs,
        grid.locks.clone(),
        grid.debug.clone(),
    );

    let locks_ok = grid.locks.is_empty()
        || respects_user_locks(
            &cand_eff_grid,
            &grid.locks,
            None,
            0,
            tempo_reference_grid,
            tempo_reference_grid.is_some(),
        );
    if !locks_ok {
        return Ok(clamp_fallback());
    }

    let shift_f = lead_shift as f64;
    let shifted_onsets: Vec<f64> = onset_beats
        .iter()
        .map(|&v| (v + shift_f).max(0.0))
        .collect();
    let shifted_modes: BTreeMap<i64, BeatMode> = beat_modes
        .iter()
        .map(|(&k, &v)| (k + (lead_shift as i64), v))
        .collect();

    Ok(NegativeLeadResolution {
        effective_grid: cand_eff_grid,
        onset_beats: shifted_onsets,
        beat_modes: shifted_modes,
        lead_shift,
    })
}

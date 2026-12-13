//! Candidate BeatGridV2 scoring against BeatMetre beat-synchronous posteriors.

use score_domain::grid::BeatGridV2;

use super::predictions::{
    resolve_downbeat_probs, resolve_probs_2d, BeatMetrePredsView, OCTAVE_ONE,
};

/// Score a candidate `BeatGridV2`'s actual octave, downbeats, pulse grouping, and written TS under BeatMetre.
pub fn score_candidate_grid_with_beat_metre(
    grid: &BeatGridV2,
    bm_preds: &BeatMetrePredsView<'_>,
    octave_weight: f64,
    downbeat_weight: f64,
    grouping_weight: f64,
    written_ts_weight: f64,
) -> f64 {
    let n_b = grid.beats_sec.len();
    if n_b == 0 {
        return 0.0;
    }

    let mut total = 0.0_f64;

    // 1. 1x octave log-prob: mean(log(p_octave[:, 1]))
    if let Some((oct_p, rows, cols)) = resolve_probs_2d(bm_preds.octave_probs, bm_preds.octave_logits) {
        if rows == n_b && cols > OCTAVE_ONE {
            let mut sum_lp = 0.0_f64;
            for i in 0..n_b {
                let p_1x = oct_p[i * cols + OCTAVE_ONE].clamp(1e-4, 1.0);
                sum_lp += p_1x.ln();
            }
            total += octave_weight * (sum_lp / (n_b as f64));
        }
    }

    // 2. Actual beat downbeat alignment
    if let Some((db_p, len_db)) = resolve_downbeat_probs(bm_preds) {
        if len_db == n_b {
            let mut is_db = vec![false; n_b];
            for &di in &grid.downbeat_indices {
                if di < n_b {
                    is_db[di] = true;
                }
            }
            let mut sum_ll = 0.0_f64;
            for i in 0..n_b {
                let p = db_p[i].clamp(1e-4, 1.0 - 1e-4);
                sum_ll += if is_db[i] { p.ln() } else { (1.0 - p).ln() };
            }
            total += downbeat_weight * (sum_ll / (n_b as f64));
        }
    }

    let beat_seg = grid.beat_seg();
    let has_seg_lut = !grid.metre_segments.is_empty() && beat_seg.len() == n_b;

    // 3. Actual per-beat pulse grouping
    if let Some((grp_p, rows, n_gc)) = resolve_probs_2d(bm_preds.grouping_probs, bm_preds.grouping_logits) {
        if rows == n_b && n_gc > 0 {
            let mut sum_ll = 0.0_f64;
            for i in 0..n_b {
                let g_raw = if has_seg_lut {
                    grid.metre_segments[beat_seg[i]].pulse_grouping_id
                } else {
                    grid.segment_at_beat(i as isize).pulse_grouping_id
                };
                let g_id = g_raw.min(n_gc - 1);
                let p = grp_p[i * n_gc + g_id].clamp(1e-4, 1.0);
                sum_ll += p.ln();
            }
            total += grouping_weight * (sum_ll / (n_b as f64));
        }
    }

    // 4. Actual per-beat written TS
    if let Some((wts_p, rows, n_wc)) =
        resolve_probs_2d(bm_preds.written_ts_probs, bm_preds.written_ts_logits)
    {
        if rows == n_b && n_wc > 0 {
            let mut sum_ll = 0.0_f64;
            for i in 0..n_b {
                let w_raw = if has_seg_lut {
                    grid.metre_segments[beat_seg[i]].written_ts_id
                } else {
                    grid.segment_at_beat(i as isize).written_ts_id
                };
                let w_id = w_raw.min(n_wc - 1);
                let p = wts_p[i * n_wc + w_id].clamp(1e-4, 1.0);
                sum_ll += p.ln();
            }
            total += written_ts_weight * (sum_ll / (n_b as f64));
        }
    }

    if total.is_finite() {
        total
    } else {
        0.0
    }
}

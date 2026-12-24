//! Candidate BeatGridV2 scoring against BeatMetre beat-synchronous posteriors.

use score_domain::grid::BeatGridV2;

use super::predictions::{
    pickup_phase, resolve_downbeat_probs, resolve_probs_2d, softmax_rows_f64, BeatMetrePredsView,
    NUM_PHASE_CLASSES, OCTAVE_ONE,
};
use score_domain::vocabulary::PULSE_GROUPING_BEATS_PER_BAR;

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

    let beat_seg = grid.beat_seg();
    let has_seg_lut = !grid.metre_segments.is_empty() && beat_seg.len() == n_b;

    // 2. Actual beat bar-phase (8-way when present) or downbeat alignment
    let phase_p_8: Option<Vec<f64>> = if let Some((pp, cols)) = bm_preds.phase_probs {
        if cols == NUM_PHASE_CLASSES && pp.len() == n_b * NUM_PHASE_CLASSES {
            Some(pp.to_vec())
        } else {
            None
        }
    } else if let Some((pl, cols)) = bm_preds.phase_logits {
        if cols == NUM_PHASE_CLASSES && pl.len() == n_b * NUM_PHASE_CLASSES {
            Some(softmax_rows_f64(pl, n_b, NUM_PHASE_CLASSES))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(phase_p) = phase_p_8 {
        let mut db_set = std::collections::BTreeSet::new();
        for &di in &grid.downbeat_indices {
            if di < n_b {
                db_set.insert(di);
            }
        }
        let mut sum_ll = 0.0_f64;
        if let Some(&db0) = db_set.first() {
            let g0_raw = if has_seg_lut {
                grid.metre_segments[beat_seg[db0]].pulse_grouping_id
            } else {
                grid.segment_at_beat(db0 as isize).pulse_grouping_id
            };
            let bpb0 = PULSE_GROUPING_BEATS_PER_BAR
                [g0_raw.min(PULSE_GROUPING_BEATS_PER_BAR.len() - 1)]
            .max(1) as usize;
            let mut cur_ph = 0usize;
            for i in 0..n_b {
                let ph_i = if i < db0 {
                    pickup_phase(i, db0, bpb0)
                } else if db_set.contains(&i) {
                    cur_ph = 0;
                    0
                } else {
                    cur_ph += 1;
                    cur_ph
                };
                let k = ph_i.min(NUM_PHASE_CLASSES - 1);
                let p = phase_p[i * NUM_PHASE_CLASSES + k].clamp(1e-4, 1.0);
                sum_ll += p.ln();
            }
        } else {
            for i in 0..n_b {
                let p_not_db = (1.0 - phase_p[i * NUM_PHASE_CLASSES]).clamp(1e-4, 1.0);
                sum_ll += p_not_db.ln();
            }
        }
        total += downbeat_weight * (sum_ll / (n_b as f64));
    } else if let Some((db_p, len_db)) = resolve_downbeat_probs(bm_preds) {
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

//! Simultaneous-attack chord clustering and precomputed binary/ternary onset mode tables.

use std::collections::HashSet;
use std::sync::OnceLock;

use score_domain::events::NoteEvent;
use score_domain::numeric::{argmax_first_f64, argmin_first_f64, median_f64, round_ties_even};
use score_domain::vocabulary::{
    NUM_ONSET_CLASSES, ONSET_CLASS_FALLBACK, ONSET_CLASS_GRACE, ONSET_OFFSET_BEATS,
};

use super::OnsetDecodeConfig;

pub const NUM_OFFSET_CLASSES: usize = ONSET_OFFSET_BEATS.len();

/// Precomputed onset-class mode penalties and extreme-subdivision mask.
#[derive(Debug, Clone)]
pub struct OnsetModeTables {
    pub binary_pen: [f64; NUM_ONSET_CLASSES],
    pub ternary_pen: [f64; NUM_ONSET_CLASSES],
    pub extreme_mask: [bool; NUM_ONSET_CLASSES],
}

static MODE_TABLES: OnceLock<OnsetModeTables> = OnceLock::new();

/// Return the cached `(binary_pen, ternary_pen, extreme_mask)` tables over all 29 onset classes.
pub fn onset_mode_tables() -> &'static OnsetModeTables {
    MODE_TABLES.get_or_init(|| {
        let mut binary_pen = [0.0_f64; NUM_ONSET_CLASSES];
        let mut ternary_pen = [0.0_f64; NUM_ONSET_CLASSES];
        let mut extreme_mask = [false; NUM_ONSET_CLASSES];

        for (idx, &val) in ONSET_OFFSET_BEATS.iter().enumerate() {
            let av = val.abs();
            if av < 1e-4 || (av - 1.0).abs() < 1e-4 {
                continue;
            }
            if (av - 0.5).abs() < 1e-4 {
                ternary_pen[idx] = -0.10;
                continue;
            }
            let is_quarter_sub = (av * 4.0 - round_ties_even(av * 4.0)).abs() < 1e-3;
            let is_eighth_sub = (av * 8.0 - round_ties_even(av * 8.0)).abs() < 1e-3;
            let is_third_sub = (av * 3.0 - round_ties_even(av * 3.0)).abs() < 1e-3;
            let is_sixth_sub = (av * 6.0 - round_ties_even(av * 6.0)).abs() < 1e-3;
            let is_twelfth_sub = (av * 12.0 - round_ties_even(av * 12.0)).abs() < 1e-3;

            if is_quarter_sub || is_eighth_sub {
                ternary_pen[idx] = -0.85;
                if !is_quarter_sub {
                    extreme_mask[idx] = true;
                }
            } else if is_third_sub || is_sixth_sub || is_twelfth_sub {
                binary_pen[idx] = -0.85;
                if !is_third_sub && !is_sixth_sub {
                    extreme_mask[idx] = true;
                }
            }
        }

        binary_pen[ONSET_CLASS_FALLBACK] = -0.45;
        ternary_pen[ONSET_CLASS_FALLBACK] = -0.45;
        OnsetModeTables {
            binary_pen,
            ternary_pen,
            extreme_mask,
        }
    })
}

/// Pooled onset clusters aligned in chronological order.
#[derive(Debug, Clone)]
pub(crate) struct PooledOnsetClusters {
    pub clusters: Vec<Vec<usize>>,
    pub near_b: Vec<i64>,
    pub med_bp: Vec<f64>,
    pub is_grace: Vec<bool>,
    pub scores: Vec<[f64; NUM_ONSET_CLASSES]>,
}

/// Cluster simultaneous attacks (`<= chord_window_sec`, `<= max_step_sec`) and pool log-probabilities.
pub(crate) fn build_and_pool_onset_clusters(
    notes: &[NoteEvent],
    b_pos: &[f64],
    log_probs: &[f64],
    cfg: &OnsetDecodeConfig,
) -> PooledOnsetClusters {
    let n = notes.len();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut seen_pitches: HashSet<i32> = HashSet::with_capacity(16);

    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        let t_anchor = notes[i].onset_sec;
        seen_pitches.clear();
        seen_pitches.insert(notes[i].pitch);
        while j < n
            && (notes[j].onset_sec - t_anchor) <= cfg.chord_window_sec
            && (notes[j].onset_sec - notes[j - 1].onset_sec) <= cfg.max_step_sec
            && !seen_pitches.contains(&notes[j].pitch)
        {
            seen_pitches.insert(notes[j].pitch);
            j += 1;
        }
        if j - i > 1 {
            let mut main_grp = Vec::with_capacity(j - i);
            let mut grace_grp = Vec::new();
            for idx in i..j {
                let p_grace = log_probs[idx * NUM_ONSET_CLASSES + ONSET_CLASS_GRACE].exp();
                if p_grace <= cfg.grace_detach_prob {
                    main_grp.push(idx);
                } else {
                    grace_grp.push(idx);
                }
            }
            for gi in grace_grp {
                clusters.push(vec![gi]);
            }
            if !main_grp.is_empty() {
                clusters.push(main_grp);
            }
        } else {
            clusters.push(vec![i]);
        }
        i = j;
    }

    let n_c = clusters.len();
    let mut near_b = Vec::with_capacity(n_c);
    let mut med_bp = Vec::with_capacity(n_c);
    let mut is_grace = vec![false; n_c];
    let mut scores = vec![[-1e9_f64; NUM_ONSET_CLASSES]; n_c];
    let mut bp_buf: Vec<f64> = Vec::with_capacity(16);
    let mut dists = [0.0_f64; NUM_OFFSET_CLASSES];

    for (ci, grp) in clusters.iter().enumerate() {
        bp_buf.clear();
        for &ni in grp {
            bp_buf.push(b_pos[ni]);
        }
        let m_bp = median_f64(&bp_buf).unwrap_or(0.0);
        let n_b = round_ties_even(m_bp) as i64;
        med_bp.push(m_bp);
        near_b.push(n_b);

        if grp.len() == 1 {
            let row_lo = grp[0] * NUM_ONSET_CLASSES;
            let row = &log_probs[row_lo..row_lo + NUM_ONSET_CLASSES];
            if argmax_first_f64(row) == Some(ONSET_CLASS_GRACE) {
                is_grace[ci] = true;
                scores[ci].copy_from_slice(row);
                continue;
            }
        }

        let mut acc = [0.0_f64; NUM_ONSET_CLASSES];
        let mut cnt = [0.0_f64; NUM_ONSET_CLASSES];
        for &ni in grp {
            let ni_near = round_ties_even(b_pos[ni]) as i64;
            let shift = ni_near - n_b;
            let lp = &log_probs[ni * NUM_ONSET_CLASSES..(ni + 1) * NUM_ONSET_CLASSES];
            if shift == 0 {
                for oc in 0..NUM_OFFSET_CLASSES {
                    acc[oc] += lp[oc];
                    cnt[oc] += 1.0;
                }
            } else {
                for oc in 0..NUM_OFFSET_CLASSES {
                    let shifted_off = ONSET_OFFSET_BEATS[oc] + (shift as f64);
                    for k in 0..NUM_OFFSET_CLASSES {
                        dists[k] = (ONSET_OFFSET_BEATS[k] - shifted_off).abs();
                    }
                    if let Some(k_match) = argmin_first_f64(&dists) {
                        if dists[k_match] < 1e-3 {
                            acc[k_match] += lp[oc];
                            cnt[k_match] += 1.0;
                        }
                    }
                }
            }
            acc[ONSET_CLASS_GRACE] += lp[ONSET_CLASS_GRACE];
            cnt[ONSET_CLASS_GRACE] += 1.0;
            acc[ONSET_CLASS_FALLBACK] += lp[ONSET_CLASS_FALLBACK];
            cnt[ONSET_CLASS_FALLBACK] += 1.0;
        }

        let sz = grp.len() as f64;
        for k in 0..NUM_ONSET_CLASSES {
            let missing = (sz - cnt[k]).max(0.0);
            scores[ci][k] = (acc[k] - 4.0 * missing) / sz;
        }
        if grp.len() > 1 {
            scores[ci][ONSET_CLASS_GRACE] = -1e9;
        }
    }

    PooledOnsetClusters {
        clusters,
        near_b,
        med_bp,
        is_grace,
        scores,
    }
}

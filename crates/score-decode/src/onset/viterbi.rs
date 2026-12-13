//! 2-state binary/ternary beat-subdivision Viterbi DP and order-preserving fallback resolution.

use std::collections::BTreeMap;

use score_domain::grid::BeatGridV2;
use score_domain::numeric::{argmax_first_f64, median_f64, round_ties_even};
use score_domain::vocabulary::{NUM_ONSET_CLASSES, ONSET_CLASS_GRACE, ONSET_OFFSET_BEATS};

use super::clusters::{onset_mode_tables, PooledOnsetClusters, NUM_OFFSET_CLASSES};
use super::BeatMode;

/// Decode per-beat binary/ternary subdivision modes via 2-state Viterbi DP.
pub(crate) fn decode_beat_subdivision_modes(
    pooled: &PooledOnsetClusters,
    grid: &BeatGridV2,
    mode_switch_pen: f64,
) -> BTreeMap<i64, BeatMode> {
    let tables = onset_mode_tables();
    let mut beat_to_clusters: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for ci in 0..pooled.clusters.len() {
        if !pooled.is_grace[ci] {
            let b_idx = pooled.med_bp[ci].floor() as i64;
            beat_to_clusters.entry(b_idx).or_default().push(ci);
        }
    }

    let mut beat_modes = BTreeMap::new();
    if beat_to_clusters.is_empty() {
        return beat_modes;
    }

    let active_beats: Vec<i64> = beat_to_clusters.keys().copied().collect();
    let nb_act = active_beats.len();
    let mut dp = vec![[0.0_f64; 2]; nb_act];
    let mut back = vec![[0usize; 2]; nb_act];

    for (t_i, &b_idx) in active_beats.iter().enumerate() {
        let seg = grid.segment_at_beat(b_idx.max(0) as isize);
        let mut em_bin = if seg.is_compound() { 0.0 } else { 0.15 };
        let mut em_ter = if seg.is_compound() { 0.25 } else { 0.0 };

        for &ci in &beat_to_clusters[&b_idx] {
            let sc = &pooled.scores[ci];
            let w_c = (pooled.clusters[ci].len() as f64).sqrt();
            let mut max_bin = f64::NEG_INFINITY;
            let mut max_ter = f64::NEG_INFINITY;
            for k in 0..NUM_ONSET_CLASSES {
                let vb = sc[k] + tables.binary_pen[k];
                if vb > max_bin {
                    max_bin = vb;
                }
                let vt = sc[k] + tables.ternary_pen[k];
                if vt > max_ter {
                    max_ter = vt;
                }
            }
            em_bin += w_c * max_bin;
            em_ter += w_c * max_ter;
        }

        if t_i == 0 {
            dp[0][0] = em_bin;
            dp[0][1] = em_ter;
        } else {
            let gap_beats = active_beats[t_i] - active_beats[t_i - 1];
            let t_pen = if gap_beats <= 2 { mode_switch_pen } else { 0.10 };
            for (cur_m, em) in [(0usize, em_bin), (1usize, em_ter)] {
                let s0 = dp[t_i - 1][0] - if cur_m == 0 { 0.0 } else { t_pen };
                let s1 = dp[t_i - 1][1] - if cur_m == 1 { 0.0 } else { t_pen };
                if s0 >= s1 {
                    dp[t_i][cur_m] = s0 + em;
                    back[t_i][cur_m] = 0;
                } else {
                    dp[t_i][cur_m] = s1 + em;
                    back[t_i][cur_m] = 1;
                }
            }
        }
    }

    let mut modes_arr = vec![0usize; nb_act];
    modes_arr[nb_act - 1] = argmax_first_f64(&dp[nb_act - 1]).unwrap_or(0);
    for t_i in (0..nb_act - 1).rev() {
        modes_arr[t_i] = back[t_i + 1][modes_arr[t_i + 1]];
    }
    for (t_i, &b_idx) in active_beats.iter().enumerate() {
        beat_modes.insert(
            b_idx,
            if modes_arr[t_i] == 1 {
                BeatMode::Ternary
            } else {
                BeatMode::Binary
            },
        );
    }
    beat_modes
}

/// Decode per-cluster onset classes and resolve fallback clusters using local beat shift & neighbor bounds.
pub(crate) fn decode_cluster_onsets(
    pooled: &PooledOnsetClusters,
    beat_modes: &BTreeMap<i64, BeatMode>,
) -> (Vec<i32>, Vec<f64>) {
    let tables = onset_mode_tables();
    let n_c = pooled.clusters.len();
    let mut cluster_best_oc = vec![0_i32; n_c];
    let mut cluster_raw_q = vec![0.0_f64; n_c];
    let mut cluster_is_fb = vec![false; n_c];
    let mut sc = [0.0_f64; NUM_ONSET_CLASSES];

    for ci in 0..n_c {
        if pooled.is_grace[ci] {
            cluster_best_oc[ci] = ONSET_CLASS_GRACE as i32;
            cluster_raw_q[ci] = pooled.med_bp[ci];
            continue;
        }
        let b_idx = pooled.med_bp[ci].floor() as i64;
        let mode = beat_modes.get(&b_idx).copied().unwrap_or(BeatMode::Binary);
        let pen = match mode {
            BeatMode::Ternary => &tables.ternary_pen,
            BeatMode::Binary => &tables.binary_pen,
        };
        for k in 0..NUM_ONSET_CLASSES {
            sc[k] = pooled.scores[ci][k] + pen[k];
        }
        sc[ONSET_CLASS_GRACE] = -1e9;
        let best_oc = argmax_first_f64(&sc).unwrap_or(0);
        cluster_best_oc[ci] = best_oc as i32;
        if best_oc < NUM_OFFSET_CLASSES {
            cluster_raw_q[ci] = (pooled.near_b[ci] as f64) + ONSET_OFFSET_BEATS[best_oc];
        } else {
            cluster_is_fb[ci] = true;
            cluster_raw_q[ci] = pooled.med_bp[ci];
        }
    }

    if cluster_is_fb.iter().any(|&v| v) {
        let mut deltas = Vec::with_capacity(13);
        for ci in 0..n_c {
            if !cluster_is_fb[ci] {
                continue;
            }
            let bp_i = pooled.med_bp[ci];
            deltas.clear();
            let lo_k = ci.saturating_sub(6);
            let hi_k = (ci + 7).min(n_c);
            for k in lo_k..hi_k {
                if k == ci || pooled.is_grace[k] || cluster_is_fb[k] {
                    continue;
                }
                if (pooled.med_bp[k] - bp_i).abs() <= 4.0 {
                    deltas.push(cluster_raw_q[k] - pooled.med_bp[k]);
                }
            }
            let shift_int = if !deltas.is_empty() {
                let med_delta = median_f64(&deltas).unwrap_or(0.0);
                if med_delta.abs() >= 0.45 {
                    round_ties_even(med_delta)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let b_idx = bp_i.floor() as i64;
            let mode = beat_modes.get(&b_idx).copied().unwrap_or(BeatMode::Binary);
            let sub_div = if mode == BeatMode::Ternary { 3.0 } else { 4.0 };
            let mut cand_q = round_ties_even((bp_i + shift_int) * sub_div) / sub_div;

            let mut prev_q: Option<f64> = None;
            for k in (0..ci).rev() {
                if !pooled.is_grace[k] && !cluster_is_fb[k] {
                    prev_q = Some(cluster_raw_q[k]);
                    break;
                }
            }
            let mut next_q: Option<f64> = None;
            for k in (ci + 1)..n_c {
                if !pooled.is_grace[k] && !cluster_is_fb[k] {
                    next_q = Some(cluster_raw_q[k]);
                    break;
                }
            }
            match (prev_q, next_q) {
                (Some(pq), Some(nq)) if pq <= nq => {
                    cand_q = cand_q.max(pq).min(nq);
                }
                (Some(pq), _) if cand_q < pq => {
                    cand_q = pq;
                }
                (_, Some(nq)) if cand_q > nq => {
                    cand_q = nq;
                }
                _ => {}
            }
            cluster_raw_q[ci] = cand_q;
        }
    }

    (cluster_best_oc, cluster_raw_q)
}

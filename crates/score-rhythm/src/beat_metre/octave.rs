//! Beat-level 3-state (`0.5x / 1x / 2x`, min-dwell) Viterbi decoding for tempo-octave repair.

use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
use score_domain::numeric::argmax_first_f64;

use super::predictions::{log_softmax_rows_f64, OCTAVE_HALF, OCTAVE_ONE};

/// Decode a 3-state (`0.5x, 1x, 2x`, `min_dwell >= 4` beats) Viterbi path over `octave_logits`
/// and emit non-overlapping `tempo_scale` override locks for confident non-1x spans.
#[allow(clippy::too_many_arguments)]
pub fn decode_octave_viterbi_and_locks(
    beats_sec: &[f64],
    octave_logits: &[f64],
    n_oct_cols: usize,
    min_dwell_beats: usize,
    switch_cost: f64,
    non_1x_prior_penalty: f64,
    min_span_conf: f64,
    span_pad_sec: f64,
) -> (Vec<usize>, Vec<UserOverrideLock>) {
    let n_b = beats_sec.len();
    let dwell = min_dwell_beats.max(1);
    if n_b == 0
        || n_oct_cols < 3
        || octave_logits.len() != n_b * n_oct_cols
        || n_b < dwell
    {
        return (vec![OCTAVE_ONE; n_b], Vec::new());
    }

    // Slice first 3 columns per beat
    let mut lg3 = Vec::with_capacity(n_b * 3);
    for i in 0..n_b {
        let base = i * n_oct_cols;
        lg3.extend_from_slice(&octave_logits[base..base + 3]);
    }
    let lp = log_softmax_rows_f64(&lg3, n_b, 3);
    let probs: Vec<f64> = lp.iter().map(|&v| v.exp()).collect();

    let mut em = lp.clone();
    for i in 0..n_b {
        em[i * 3] -= non_1x_prior_penalty;
        em[i * 3 + 2] -= non_1x_prior_penalty;
    }

    let neg_inf = -1e18_f64;
    let n_states = 3 * dwell;
    let mut dp_prev = vec![neg_inf; n_states];
    let mut dp_cur = vec![neg_inf; n_states];
    let mut bp = vec![0_i32; n_b * n_states];
    for s in 0..3 {
        dp_prev[s * dwell] = em[s];
    }

    for i in 1..n_b {
        dp_cur.fill(neg_inf);
        let rem = n_b - i;

        for s in 0..3 {
            let e_v = em[i * 3 + s];
            if dwell >= 2 {
                for d in 1..(dwell - 1) {
                    dp_cur[s * dwell + d] = dp_prev[s * dwell + (d - 1)] + e_v;
                    bp[i * n_states + s * dwell + d] = (s * dwell + (d - 1)) as i32;
                }
                let s_dm1 = dp_prev[s * dwell + (dwell - 2)];
                let s_d = dp_prev[s * dwell + (dwell - 1)];
                if s_d >= s_dm1 {
                    dp_cur[s * dwell + (dwell - 1)] = s_d + e_v;
                    bp[i * n_states + s * dwell + (dwell - 1)] = (s * dwell + (dwell - 1)) as i32;
                } else {
                    dp_cur[s * dwell + (dwell - 1)] = s_dm1 + e_v;
                    bp[i * n_states + s * dwell + (dwell - 1)] = (s * dwell + (dwell - 2)) as i32;
                }
            } else {
                dp_cur[s * dwell] = dp_prev[s * dwell] + e_v;
                bp[i * n_states + s * dwell] = s as i32;
            }
        }

        if rem >= dwell {
            for s_new in 0..3 {
                let e_v = em[i * 3 + s_new];
                let mut best_sc = neg_inf;
                let mut best_prev = 0_i32;
                for s_old in 0..3 {
                    if s_old == s_new {
                        continue;
                    }
                    let cand = dp_prev[s_old * dwell + (dwell - 1)] - switch_cost;
                    if cand > best_sc {
                        best_sc = cand;
                        best_prev = (s_old * dwell + (dwell - 1)) as i32;
                    }
                }
                let tot = best_sc + e_v;
                if tot > dp_cur[s_new * dwell] {
                    dp_cur[s_new * dwell] = tot;
                    bp[i * n_states + s_new * dwell] = best_prev;
                }
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_cur);
    }

    let end_scores = [
        dp_prev[dwell - 1],
        dp_prev[dwell + dwell - 1],
        dp_prev[2 * dwell + dwell - 1],
    ];
    let best_s = argmax_first_f64(&end_scores).unwrap_or(OCTAVE_ONE);
    let mut path = vec![OCTAVE_ONE; n_b];
    let mut cur_flat = (best_s * dwell + (dwell - 1)) as i32;
    for i in (0..n_b).rev() {
        let cf = cur_flat as usize;
        let s_i = cf / dwell;
        path[i] = s_i;
        if i > 0 {
            cur_flat = bp[i * n_states + cf];
        }
    }

    let mut raw_spans: Vec<(usize, usize, f64)> = Vec::new();
    let mut i = 0usize;
    while i < n_b {
        let cls = path[i];
        if cls == OCTAVE_ONE {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n_b && path[j] == cls {
            j += 1;
        }
        if j - i >= dwell {
            let sum_conf: f64 = (i..j).map(|k| probs[k * 3 + cls]).sum();
            let mean_conf = sum_conf / ((j - i) as f64);
            if mean_conf >= min_span_conf {
                let scale = if cls == OCTAVE_HALF { 2.0 } else { 0.5 };
                raw_spans.push((i, j, scale));
            }
        }
        i = j;
    }

    let mut locks = Vec::with_capacity(raw_spans.len());
    for (sp_idx, &(sp_i, sp_j, scale)) in raw_spans.iter().enumerate() {
        if sp_i == 0 && sp_j == n_b {
            locks.push(UserOverrideLock {
                kind: LockKind::TempoScale,
                time_sec: 0.0,
                end_time_sec: None,
                value: LockValue::Float(scale),
            });
            continue;
        }
        let mut t_start = (beats_sec[sp_i] - span_pad_sec).max(0.0);
        let mut t_end = if sp_j == n_b {
            None
        } else {
            Some(beats_sec[sp_j - 1] + span_pad_sec)
        };
        if sp_idx > 0 {
            let prev_j = raw_spans[sp_idx - 1].1;
            let mid_prev = 0.5 * (beats_sec[prev_j - 1] + beats_sec[sp_i]);
            if t_start < mid_prev {
                t_start = mid_prev;
            }
        }
        if sp_idx + 1 < raw_spans.len() {
            if let Some(te) = t_end {
                let next_i = raw_spans[sp_idx + 1].0;
                let mid_next = 0.5 * (beats_sec[sp_j - 1] + beats_sec[next_i]);
                if te > mid_next {
                    t_end = Some(mid_next);
                }
            }
        }
        if t_end.is_none_or(|te| te > t_start + 1e-4) {
            locks.push(UserOverrideLock {
                kind: LockKind::TempoScale,
                time_sec: t_start,
                end_time_sec: t_end,
                value: LockValue::Float(scale),
            });
        }
    }

    (path, locks)
}

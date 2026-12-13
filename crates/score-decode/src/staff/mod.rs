//! Slice-level Viterbi hybrid staff decoder with physical hand-span and crossing costs.

use std::collections::{BTreeMap, HashSet};

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::NoteEvent;
use score_domain::numeric::{argmax_first_f64, cmp_f64_numpy, round_ties_even};

use crate::math::log_softmax_rows;

/// Soft physical hand-span penalty for spans exceeding an octave (12 semitones).
#[inline]
pub fn hand_span_penalty(span: i32) -> f64 {
    if span <= 12 {
        return 0.0;
    }
    let mut pen = -0.60 * ((span - 12) as f64);
    if span > 15 {
        pen -= 1.50 * ((span - 15) as f64);
    }
    pen
}

#[derive(Clone)]
struct StaffCand {
    assign: Vec<u8>,
    em: f64,
    rh_min: Option<i32>,
    rh_max: Option<i32>,
    rh_mid: f64,
    lh_min: Option<i32>,
    lh_max: Option<i32>,
    lh_mid: f64,
}

/// Slice-level Viterbi staff decoder returning `staff_ids` in `{0 = RH, 1 = LH}`.
pub fn decode_staves_viterbi(
    notes: &[NoteEvent],
    onset_beats: &[f64],
    staff_logits: &[f64],
) -> ScoreResult<Vec<i32>> {
    let n = notes.len();
    if onset_beats.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_beats length ({}) != notes length ({n})",
            onset_beats.len()
        )));
    }
    if n == 0 {
        if !staff_logits.is_empty() {
            return Err(ScoreError::InvalidArgument(format!(
                "staff_logits length ({}) != 0 for empty notes",
                staff_logits.len()
            )));
        }
        return Ok(Vec::new());
    }

    let log_p = log_softmax_rows(staff_logits, n, 2)?;
    let mut by_slice: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, &ob) in onset_beats.iter().enumerate() {
        let key = round_ties_even(ob * 48.0) as i64;
        by_slice.entry(key).or_default().push(i);
    }

    let mut slices: Vec<Vec<usize>> = Vec::with_capacity(by_slice.len());
    for mut grp in by_slice.into_values() {
        grp.sort_by(|&a, &b| notes[a].pitch.cmp(&notes[b].pitch).then_with(|| a.cmp(&b)));
        slices.push(grp);
    }

    let m_slices = slices.len();
    let mut cand_states: Vec<Vec<StaffCand>> = Vec::with_capacity(m_slices);
    let mut slice_sec: Vec<f64> = Vec::with_capacity(m_slices);

    for idxs in &slices {
        let mut s_min = f64::INFINITY;
        for &idx in idxs {
            if notes[idx].onset_sec < s_min {
                s_min = notes[idx].onset_sec;
            }
        }
        slice_sec.push(s_min);

        let k_len = idxs.len();
        let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(k_len + 2);
        let mut raw_cands: Vec<Vec<u8>> = Vec::with_capacity(k_len + 2);
        for split_i in 0..=k_len {
            let a: Vec<u8> = (0..k_len).map(|r| u8::from(r < split_i)).collect();
            if seen.insert(a.clone()) {
                raw_cands.push(a);
            }
        }
        let argmax_a: Vec<u8> = idxs
            .iter()
            .map(|&idx| u8::from(log_p[idx * 2 + 1] > log_p[idx * 2]))
            .collect();
        if seen.insert(argmax_a.clone()) {
            raw_cands.push(argmax_a);
        }

        let mut scored = Vec::with_capacity(raw_cands.len());
        for a in raw_cands {
            let mut em = 0.0_f64;
            let mut rh_min: Option<i32> = None;
            let mut rh_max: Option<i32> = None;
            let mut lh_min: Option<i32> = None;
            let mut lh_max: Option<i32> = None;

            for (r, &idx) in idxs.iter().enumerate() {
                let st = a[r] as usize;
                em += log_p[idx * 2 + st];
                let p = notes[idx].pitch;
                if st == 0 {
                    rh_min = Some(rh_min.map_or(p, |m| m.min(p)));
                    rh_max = Some(rh_max.map_or(p, |m| m.max(p)));
                } else {
                    lh_min = Some(lh_min.map_or(p, |m| m.min(p)));
                    lh_max = Some(lh_max.map_or(p, |m| m.max(p)));
                }
            }

            let rh_mid = match (rh_min, rh_max) {
                (Some(lo), Some(hi)) => {
                    em += hand_span_penalty(hi - lo);
                    0.5 * ((lo + hi) as f64)
                }
                _ => 0.0,
            };
            let lh_mid = match (lh_min, lh_max) {
                (Some(lo), Some(hi)) => {
                    em += hand_span_penalty(hi - lo);
                    0.5 * ((lo + hi) as f64)
                }
                _ => 0.0,
            };
            if let (Some(l_hi), Some(r_lo)) = (lh_max, rh_min) {
                if l_hi > r_lo {
                    em -= 1.20 + 0.15 * ((l_hi - r_lo) as f64);
                }
            }

            scored.push(StaffCand {
                assign: a,
                em,
                rh_min,
                rh_max,
                rh_mid,
                lh_min,
                lh_max,
                lh_mid,
            });
        }
        cand_states.push(scored);
    }

    let mut dp_scores: Vec<Vec<f64>> = Vec::with_capacity(m_slices);
    let mut back_ptrs: Vec<Vec<usize>> = Vec::with_capacity(m_slices);
    dp_scores.push(cand_states[0].iter().map(|c| c.em).collect());
    back_ptrs.push(vec![0; cand_states[0].len()]);

    let mut order_p: Vec<usize> = Vec::new();
    for si in 1..m_slices {
        let dt = (slice_sec[si] - slice_sec[si - 1]).max(0.0);
        let prev_cands = &cand_states[si - 1];
        let cur_cands = &cand_states[si];
        let prev_dp = &dp_scores[si - 1];
        let both_mono = slices[si].len() == 1 && slices[si - 1].len() == 1;
        let mono_step_dist = if both_mono {
            (notes[slices[si][0]].pitch - notes[slices[si - 1][0]].pitch).abs()
        } else {
            999
        };
        let mono_switch_pen = if both_mono && dt <= 1.20 && mono_step_dist <= 4 {
            1.50
        } else if both_mono && dt <= 1.20 && mono_step_dist <= 7 {
            0.70
        } else {
            0.0
        };

        if dt > 0.30 && mono_switch_pen == 0.0 {
            let best_pi = argmax_first_f64(prev_dp).unwrap_or(0);
            let best_p = prev_dp[best_pi];
            let cur_dp: Vec<f64> = cur_cands.iter().map(|c| best_p + c.em).collect();
            let cur_bp = vec![best_pi; cur_cands.len()];
            dp_scores.push(cur_dp);
            back_ptrs.push(cur_bp);
            continue;
        }

        order_p.clear();
        order_p.extend(0..prev_cands.len());
        order_p.sort_by(|&a, &b| cmp_f64_numpy(prev_dp[b], prev_dp[a]).then_with(|| a.cmp(&b)));

        let chk_08 = dt <= 0.08;
        let chk_25 = dt <= 0.25;
        let chk_20 = dt <= 0.20;
        let mut cur_dp = Vec::with_capacity(cur_cands.len());
        let mut cur_bp = Vec::with_capacity(cur_cands.len());

        for cur in cur_cands {
            let mut best_val = -1e18_f64;
            let mut best_pi = 0usize;
            let has_rh_c = cur.rh_min.is_some();
            let has_lh_c = cur.lh_min.is_some();

            for &pi in &order_p {
                let p_dp = prev_dp[pi];
                if p_dp + cur.em < best_val - 1e-12 {
                    break;
                }
                let prev = &prev_cands[pi];
                let mut trans = 0.0_f64;
                if mono_switch_pen > 0.0 && (has_rh_c != prev.rh_min.is_some()) {
                    trans -= mono_switch_pen;
                }
                if chk_25 {
                    if chk_08 {
                        if let (Some(rc_lo), Some(rc_hi), Some(rp_lo), Some(rp_hi)) =
                            (cur.rh_min, cur.rh_max, prev.rh_min, prev.rh_max)
                        {
                            let comb = rc_hi.max(rp_hi) - rc_lo.min(rp_lo);
                            if comb > 13 {
                                trans -= 0.40 * ((comb - 13) as f64);
                            }
                        }
                        if let (Some(lc_lo), Some(lc_hi), Some(lp_lo), Some(lp_hi)) =
                            (cur.lh_min, cur.lh_max, prev.lh_min, prev.lh_max)
                        {
                            let comb = lc_hi.max(lp_hi) - lc_lo.min(lp_lo);
                            if comb > 13 {
                                trans -= 0.40 * ((comb - 13) as f64);
                            }
                        }
                    }
                    if has_rh_c && prev.rh_min.is_some() {
                        let jump = (cur.rh_mid - prev.rh_mid).abs();
                        if jump > 14.0 {
                            trans -= 0.12 * (jump - 14.0);
                        }
                    }
                    if has_lh_c && prev.lh_min.is_some() {
                        let jump = (cur.lh_mid - prev.lh_mid).abs();
                        if jump > 14.0 {
                            trans -= 0.12 * (jump - 14.0);
                        }
                    }
                    if chk_20 {
                        if let (Some(rc_lo), Some(lp_hi)) = (cur.rh_min, prev.lh_max) {
                            if rc_lo < lp_hi {
                                trans -= 0.25;
                            }
                        }
                        if let (Some(lc_hi), Some(rp_lo)) = (cur.lh_max, prev.rh_min) {
                            if lc_hi > rp_lo {
                                trans -= 0.25;
                            }
                        }
                    }
                }

                let val = p_dp + trans + cur.em;
                if val > best_val || (val == best_val && pi < best_pi) {
                    best_val = val;
                    best_pi = pi;
                }
            }

            cur_dp.push(best_val);
            cur_bp.push(best_pi);
        }

        dp_scores.push(cur_dp);
        back_ptrs.push(cur_bp);
    }

    let mut chosen = vec![0usize; m_slices];
    chosen[m_slices - 1] = argmax_first_f64(&dp_scores[m_slices - 1]).unwrap_or(0);
    for si in (0..m_slices - 1).rev() {
        chosen[si] = back_ptrs[si + 1][chosen[si + 1]];
    }

    let mut staff_ids = vec![0_i32; n];
    for (si, idxs) in slices.iter().enumerate() {
        let assign = &cand_states[si][chosen[si]].assign;
        for (r, &idx) in idxs.iter().enumerate() {
            staff_ids[idx] = assign[r] as i32;
        }
    }
    Ok(staff_ids)
}

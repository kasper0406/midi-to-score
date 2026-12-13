//! Active-note tracking, posterior duration survival, and musical-time inactivity helpers.

use score_domain::numeric::searchsorted_right;
use score_domain::vocabulary::{DURATION_QUARTERS_VOCAB, NUM_DURATION_CLASSES};

pub const NUM_VALID_DURATIONS: usize = NUM_DURATION_CLASSES - 1;

/// One active sounding note `(global_note_idx, pitch, max_end_q)` in a voice lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveNote {
    pub gi: usize,
    pub pitch: i32,
    pub max_end_q: f64,
}

#[inline]
pub fn prune_active_notes(act: &[ActiveNote], thr: f64) -> Vec<ActiveNote> {
    if act.is_empty() {
        return Vec::new();
    }
    act.iter().copied().filter(|x| x.max_end_q > thr).collect()
}

#[inline]
pub fn update_active_single(still: &[ActiveNote], gi: usize, gp: i32, ge: f64) -> (Vec<ActiveNote>, f64) {
    let mut res = Vec::with_capacity(still.len() + 1);
    let mut max_e = ge;
    for &x in still {
        if x.pitch != gp {
            res.push(x);
            if x.max_end_q > max_e {
                max_e = x.max_end_q;
            }
        }
    }
    res.push(ActiveNote {
        gi,
        pitch: gp,
        max_end_q: ge,
    });
    (res, max_e)
}

#[inline]
pub fn update_active_multi(
    still: &[ActiveNote],
    p_pts: &[i32],
    new_a: &[ActiveNote],
    new_max_end: f64,
) -> (Vec<ActiveNote>, f64) {
    if still.is_empty() {
        return (new_a.to_vec(), new_max_end);
    }
    let mut res = Vec::with_capacity(still.len() + new_a.len());
    let mut max_e = new_max_end;
    for &x in still {
        if !p_pts.contains(&x.pitch) {
            res.push(x);
            if x.max_end_q > max_e {
                max_e = x.max_end_q;
            }
        }
    }
    res.extend_from_slice(new_a);
    (res, max_e)
}

#[inline]
pub fn act_sig(act: &[ActiveNote]) -> Vec<usize> {
    let n = act.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![act[0].gi];
    }
    if n == 2 {
        let a0 = act[0].gi;
        let a1 = act[1].gi;
        return if a0 <= a1 { vec![a0, a1] } else { vec![a1, a0] };
    }
    let mut out: Vec<usize> = act.iter().map(|x| x.gi).collect();
    out.sort_unstable();
    out
}

#[inline]
pub fn idle_info(opened: bool, t_cur: float_t, rel_k: float_t) -> (float_t, bool, bool) {
    if !opened {
        return (1.0, false, false);
    }
    let gap_k = t_cur - rel_k;
    if gap_k > 8.0 {
        return (0.0, true, true);
    }
    if gap_k > 4.0 {
        return (0.5, true, false);
    }
    (1.0, false, false)
}

#[inline]
pub fn idle_bkt(opened: bool, t_cur: float_t, rel_k: float_t, act: &[ActiveNote]) -> u8 {
    if !opened || !act.is_empty() || (t_cur - rel_k) <= 4.0 {
        return 0;
    }
    if (t_cur - rel_k) > 8.0 {
        return 2;
    }
    1
}

#[allow(non_camel_case_types)]
type float_t = f64;

/// Posterior duration survival curves `S_i(Delta)` and derived `(max_end_q, rel_end_q)` bounds.
pub struct SurvivalTable {
    surv_rows: Option<Vec<Option<[f64; NUM_VALID_DURATIONS]>>>,
    on_qs: Vec<f64>,
    end_qs: Vec<f64>,
    pub max_end_qs: Vec<f64>,
    pub rel_end_qs: Vec<f64>,
}

impl SurvivalTable {
    pub fn new(
        on_qs: Vec<f64>,
        end_qs: Vec<f64>,
        is_grace: &[bool],
        dur_probs: Option<(&[f64], usize)>,
    ) -> Self {
        let n = on_qs.len();
        let mut max_end_qs = end_qs.clone();
        let mut rel_end_qs = end_qs.clone();
        let mut surv_rows: Option<Vec<Option<[f64; NUM_VALID_DURATIONS]>>> = None;

        if let Some((dp_arr, dp_cols)) = dur_probs {
            if dp_cols >= NUM_VALID_DURATIONS && dp_arr.len() == n * dp_cols {
                let mut rows = vec![None; n];
                for i in 0..n {
                    if is_grace[i] {
                        max_end_qs[i] = on_qs[i];
                        rel_end_qs[i] = on_qs[i];
                        continue;
                    }
                    let src = &dp_arr[i * dp_cols..i * dp_cols + NUM_VALID_DURATIONS];
                    let mut dp24 = [0.0_f64; NUM_VALID_DURATIONS];
                    let mut row_sum = 0.0_f64;
                    for (dst, &v) in dp24.iter_mut().zip(src.iter()) {
                        let c = v.max(0.0);
                        *dst = c;
                        row_sum += c;
                    }
                    if row_sum <= 1e-6 {
                        max_end_qs[i] = on_qs[i];
                        rel_end_qs[i] = on_qs[i];
                        continue;
                    }
                    let mut s_row = [0.0_f64; NUM_VALID_DURATIONS];
                    let mut acc = 0.0_f64;
                    for k in (0..NUM_VALID_DURATIONS).rev() {
                        acc += dp24[k];
                        s_row[k] = acc;
                    }
                    let mut gt05_last: Option<usize> = None;
                    let mut ge50_last: Option<usize> = None;
                    for (k, &sv) in s_row.iter().enumerate() {
                        if sv > 0.05 {
                            gt05_last = Some(k);
                        }
                        if sv >= 0.50 {
                            ge50_last = Some(k);
                        }
                    }
                    let on_i = on_qs[i];
                    max_end_qs[i] = gt05_last.map_or(on_i, |k| on_i + DURATION_QUARTERS_VOCAB[k]);
                    rel_end_qs[i] = ge50_last.map_or(on_i, |k| on_i + DURATION_QUARTERS_VOCAB[k]);
                    rows[i] = Some(s_row);
                }
                surv_rows = Some(rows);
            }
        }

        Self {
            surv_rows,
            on_qs,
            end_qs,
            max_end_qs,
            rel_end_qs,
        }
    }

    #[inline]
    pub fn surv_at(&self, ni: usize, t_on_cur: f64) -> f64 {
        let Some(rows) = &self.surv_rows else {
            return if self.end_qs[ni] > (t_on_cur + 0.05) {
                1.0
            } else {
                0.0
            };
        };
        let Some(s_row) = &rows[ni] else {
            return 0.0;
        };
        let query = (t_on_cur - self.on_qs[ni]) + 0.05;
        let k_idx = searchsorted_right(&DURATION_QUARTERS_VOCAB[..NUM_VALID_DURATIONS], query);
        if k_idx < NUM_VALID_DURATIONS {
            s_row[k_idx]
        } else {
            0.0
        }
    }
}

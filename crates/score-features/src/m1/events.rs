//! Shift-equivariant onset-cluster event feature extractor (`[E, 48]`) for `M1_v13` and `Model1Long`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use score_domain::numeric::median_f64;
use score_domain::vocabulary::{
    FRAME_HOP_SEC, M1_CLUSTER_GAP_SEC, M1_EVENT_DIM, M1_MAX_CLUSTER_SPAN_SEC,
};
use score_domain::{NoteEvent, PedalInterval, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::MatrixF32;

/// Output of [`extract_event_clusters_window_v14`].
#[derive(Debug, Clone, PartialEq)]
pub struct EventClusterWindow {
    /// Window-relative onset-cluster features `[max_events, 48]` (`f32`).
    pub ev_feats: MatrixF32,
    /// Window-relative velocity-weighted cluster timestamps `[max_events]` in seconds (`f32`).
    pub ev_times: Vec<f32>,
    /// Binary validity mask `[max_events]` (`1.0` active, `0.0` pad).
    pub ev_mask: Vec<f32>,
    /// Raw cluster count prior to `max_events` salience capping.
    pub raw_count: usize,
    /// Kept cluster count (`min(raw_count, max_events)`).
    pub kept_count: usize,
    /// Whether `raw_count > max_events`.
    pub overflow: bool,
}

#[derive(Clone, Copy)]
struct RelNote {
    rel_on: f64,
    rel_off: f64,
    pitch: i32,
    vel: f64,
}

#[derive(Clone, Copy, PartialEq)]
struct MinF64(f64);

impl Eq for MinF64 {}

impl PartialOrd for MinF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0)
    }
}

fn searchsorted_left_f64(arr: &[f64], x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn searchsorted_right_f64(arr: &[f64], x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] <= x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Exact port of `p7_s4_w7_2_long_horizon_m1_v14.extract_event_clusters_window_v14` (without 1536 clamp).
///
/// Uses `gap_sec` (default `0.030`) and `M1_MAX_CLUSTER_SPAN_SEC = 0.075`.
/// Note: research casts `ev_feats` to `float16` before feeding to JAX/CoreML as `float32`; we keep
/// `f32` precision here (max diff vs `f16` roundtrip is `< 5e-4`, well inside float tolerance).
pub fn extract_event_clusters_window_v14(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    local_start_sec: f64,
    valid_frames: usize,
    max_events: usize,
    gap_sec: f64,
) -> ScoreResult<EventClusterWindow> {
    let mut ev_feats = MatrixF32::zeros(max_events, M1_EVENT_DIM);
    let mut ev_times = vec![0.0_f32; max_events];
    let mut ev_mask = vec![0.0_f32; max_events];

    if valid_frames == 0 || max_events == 0 || notes.is_empty() {
        return Ok(EventClusterWindow {
            ev_feats,
            ev_times,
            ev_mask,
            raw_count: 0,
            kept_count: 0,
            overflow: false,
        });
    }

    let eff_gap = if gap_sec.is_finite() && gap_sec > 0.0 {
        gap_sec
    } else {
        M1_CLUSTER_GAP_SEC
    };
    let valid_dur_sec = (valid_frames as f64) * FRAME_HOP_SEC;
    let t0 = local_start_sec;
    let t1 = t0 + valid_dur_sec;

    let mut win_notes: Vec<RelNote> = Vec::new();
    let mut prior_off_heap: BinaryHeap<MinF64> = BinaryHeap::new();
    for n in notes {
        if !n.onset_sec.is_finite() {
            continue;
        }
        let on = n.onset_sec;
        let off = if n.offset_sec.is_finite() {
            n.offset_sec.max(on + 0.02)
        } else {
            on + 0.02
        };
        if on < t0 - 1e-5 {
            if off > t0 + 0.005 {
                let pe_rel = off - t0;
                if pe_rel > 0.005 {
                    prior_off_heap.push(MinF64(pe_rel));
                }
            }
        } else if on < t1 + 1e-5 {
            let rel_on = (on - t0).max(0.0).min(valid_dur_sec - 1e-5);
            let rel_off = (off - t0).max(rel_on + 0.02);
            win_notes.push(RelNote {
                rel_on,
                rel_off,
                pitch: n.pitch,
                vel: n.velocity as f64,
            });
        }
    }

    if win_notes.is_empty() {
        return Ok(EventClusterWindow {
            ev_feats,
            ev_times,
            ev_mask,
            raw_count: 0,
            kept_count: 0,
            overflow: false,
        });
    }

    win_notes.sort_by(|a, b| {
        a.rel_on
            .total_cmp(&b.rel_on)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });

    let mut clusters: Vec<Vec<RelNote>> = Vec::new();
    let mut cur: Vec<RelNote> = Vec::new();
    for nt in win_notes {
        if cur.is_empty() {
            cur.push(nt);
            continue;
        }
        let prev_on = cur[cur.len() - 1].rel_on;
        let first_on = cur[0].rel_on;
        if (nt.rel_on - prev_on) <= eff_gap && (nt.rel_on - first_on) <= M1_MAX_CLUSTER_SPAN_SEC {
            cur.push(nt);
        } else {
            clusters.push(cur);
            cur = vec![nt];
        }
    }
    if !cur.is_empty() {
        clusters.push(cur);
    }

    let raw_count = clusters.len();
    let overflow = raw_count > max_events;
    if overflow {
        let mut indices: Vec<usize> = (0..raw_count).collect();
        indices.sort_by(|&a, &b| {
            let ca = &clusters[a];
            let cb = &clusters[b];
            let sa: f64 = ca.iter().map(|x| x.vel).sum();
            let sb: f64 = cb.iter().map(|x| x.vel).sum();
            let ma = ca.iter().map(|x| x.vel).fold(f64::NEG_INFINITY, f64::max);
            let mb = cb.iter().map(|x| x.vel).fold(f64::NEG_INFINITY, f64::max);
            sb.total_cmp(&sa)
                .then_with(|| cb.len().cmp(&ca.len()))
                .then_with(|| mb.total_cmp(&ma))
                .then_with(|| a.cmp(&b))
        });
        indices.truncate(max_events);
        indices.sort_unstable();
        clusters = indices.into_iter().map(|idx| clusters[idx].clone()).collect();
    }

    let e_n = clusters.len();
    let mut t_arr = vec![0.0_f64; e_n];
    let mut min_p = vec![0.0_f64; e_n];
    let mut max_p = vec![0.0_f64; e_n];
    let mut mean_p = vec![0.0_f64; e_n];
    let mut mean_v = vec![0.0_f64; e_n];
    let mut max_v = vec![0.0_f64; e_n];
    let mut max_dur = vec![0.0_f64; e_n];
    let mut mean_dur = vec![0.0_f64; e_n];
    let mut n_cnt = vec![0.0_f64; e_n];
    let mut chroma = vec![[0.0_f64; 12]; e_n];
    let mut active_poly = vec![0.0_f64; e_n];

    let mut off_heap = prior_off_heap;
    for (i, grp) in clusters.iter().enumerate() {
        let mut v_sum = 0.0_f64;
        let mut vt_sum = 0.0_f64;
        let mut p_sum = 0.0_f64;
        let mut d_sum = 0.0_f64;
        let mut vel_raw_sum = 0.0_f64;
        let mut p_lo = 128_i32;
        let mut p_hi = -1_i32;
        let mut v_hi = 0.0_f64;
        let mut d_hi = 0.0_f64;
        for nt in grp {
            let w_v = nt.vel.max(1.0);
            v_sum += w_v;
            vt_sum += w_v * nt.rel_on;
            p_sum += nt.pitch as f64;
            vel_raw_sum += nt.vel;
            let dur = (nt.rel_off - nt.rel_on).max(0.02);
            d_sum += dur;
            if nt.pitch < p_lo {
                p_lo = nt.pitch;
            }
            if nt.pitch > p_hi {
                p_hi = nt.pitch;
            }
            if nt.vel > v_hi {
                v_hi = nt.vel;
            }
            if dur > d_hi {
                d_hi = dur;
            }
            let pc = nt.pitch.rem_euclid(12) as usize;
            chroma[i][pc] += w_v;
        }
        let tc = (vt_sum / v_sum.max(1e-6)).clamp(0.0, valid_dur_sec);
        t_arr[i] = tc;
        while let Some(&MinF64(top)) = off_heap.peek() {
            if top <= tc + 0.005 {
                off_heap.pop();
            } else {
                break;
            }
        }
        active_poly[i] = off_heap.len() as f64;
        for nt in grp {
            if nt.rel_off > tc + 0.005 {
                off_heap.push(MinF64(nt.rel_off));
            }
        }
        let cnt = grp.len() as f64;
        n_cnt[i] = cnt;
        min_p[i] = p_lo as f64;
        max_p[i] = p_hi as f64;
        mean_p[i] = p_sum / cnt;
        mean_v[i] = vel_raw_sum / cnt;
        max_v[i] = v_hi;
        max_dur[i] = d_hi;
        mean_dur[i] = d_sum / cnt;
        let c_max = chroma[i].iter().copied().fold(0.0_f64, f64::max);
        if c_max > 0.0 {
            for c in &mut chroma[i] {
                *c /= c_max;
            }
        }
    }

    let mut ped_active = vec![0.0_f64; e_n];
    if !pedals.is_empty() {
        let mut ped_rel: Vec<(f64, f64)> = pedals
            .iter()
            .filter(|p| {
                p.onset_sec.is_finite()
                    && p.offset_sec.is_finite()
                    && p.offset_sec > t0
                    && p.onset_sec < t1
                    && p.offset_sec > p.onset_sec + 0.02
            })
            .map(|p| (p.onset_sec - t0, p.offset_sec - t0))
            .collect();
        ped_rel.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut pi = 0usize;
        for (i, &tc) in t_arr.iter().enumerate() {
            while pi < ped_rel.len() && ped_rel[pi].1 < tc {
                pi += 1;
            }
            let mut pj = pi;
            while pj < ped_rel.len() && ped_rel[pj].0 <= tc {
                if ped_rel[pj].1 >= tc {
                    ped_active[i] = 1.0;
                    break;
                }
                pj += 1;
            }
        }
    }

    let mut ioi_prev1 = vec![0.5_f64; e_n];
    let mut ioi_next1 = vec![0.5_f64; e_n];
    let mut ioi_prev2 = vec![1.0_f64; e_n];
    let mut ioi_next2 = vec![1.0_f64; e_n];
    let mut overlap_next = vec![0.0_f64; e_n];
    if e_n > 1 {
        for i in 0..(e_n - 1) {
            let d = (t_arr[i + 1] - t_arr[i]).max(0.015);
            ioi_prev1[i + 1] = d;
            ioi_next1[i] = d;
        }
        ioi_prev1[0] = ioi_prev1[1];
        ioi_next1[e_n - 1] = ioi_next1[e_n - 2];
        if e_n >= 3 {
            for i in 0..(e_n - 2) {
                let d2 = (t_arr[i + 2] - t_arr[i]).max(0.030);
                ioi_prev2[i + 2] = d2;
                ioi_next2[i] = d2;
            }
            ioi_prev2[0] = 2.0 * ioi_prev1[0];
            ioi_prev2[1] = 2.0 * ioi_prev1[1];
            ioi_next2[e_n - 2] = 2.0 * ioi_next1[e_n - 2];
            ioi_next2[e_n - 1] = 2.0 * ioi_next1[e_n - 1];
        } else {
            for i in 0..e_n {
                ioi_prev2[i] = 2.0 * ioi_prev1[i];
                ioi_next2[i] = 2.0 * ioi_next1[i];
            }
        }
        for i in 0..(e_n - 1) {
            let t_next = t_arr[i + 1];
            let ov = clusters[i]
                .iter()
                .filter(|x| x.rel_off > t_next + 0.005)
                .count();
            overlap_next[i] = (ov as f64) / n_cnt[i].max(1.0);
        }
        overlap_next[e_n - 1] = (mean_dur[e_n - 1] / ioi_prev1[e_n - 1].max(0.05)).clamp(0.0, 1.0);
    }

    for i in 0..e_n {
        ioi_prev1[i] = ioi_prev1[i].clamp(0.015, 8.0);
        ioi_next1[i] = ioi_next1[i].clamp(0.015, 8.0);
        ioi_prev2[i] = ioi_prev2[i].clamp(0.030, 16.0);
        ioi_next2[i] = ioi_next2[i].clamp(0.030, 16.0);
    }

    let mut local_med_ioi = vec![0.5_f64; e_n];
    let mut local_mean_vel = vec![0.0_f64; e_n];
    for i in 0..e_n {
        let lo = i.saturating_sub(4);
        let hi = (i + 5).min(e_n);
        local_med_ioi[i] = median_f64(&ioi_prev1[lo..hi])?.max(0.015);
        let vs: f64 = max_v[lo..hi].iter().sum();
        local_mean_vel[i] = vs / ((hi - lo) as f64);
    }

    let ln_025 = 0.25_f64.ln();
    let ln_050 = 0.50_f64.ln();
    for i in 0..e_n {
        let tc = t_arr[i];
        let dens_1s = ((searchsorted_right_f64(&t_arr, tc + 0.5)
            - searchsorted_left_f64(&t_arr, tc - 0.5)) as f64
            - 1.0)
            .max(0.0);
        let dens_4s = ((searchsorted_right_f64(&t_arr, tc + 2.0)
            - searchsorted_left_f64(&t_arr, tc - 2.0)) as f64
            - 1.0)
            .max(0.0);
        let (bass_leap, mel_leap, vel_jump) = if i > 0 {
            (
                min_p[i] - min_p[i - 1],
                max_p[i] - max_p[i - 1],
                max_v[i] - max_v[i - 1],
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let row = ev_feats.row_mut(i);
        let set_clean = |v: f64| -> f32 {
            if v.is_nan() {
                0.0
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    2.5
                } else {
                    -2.5
                }
            } else {
                normalize_zero_f32(v as f32)
            }
        };
        row[0] = set_clean(((ioi_prev1[i].ln() - ln_025) * 0.5).clamp(-2.5, 2.5));
        row[1] = set_clean(((ioi_next1[i].ln() - ln_025) * 0.5).clamp(-2.5, 2.5));
        row[2] = set_clean(((ioi_prev2[i].ln() - ln_050) * 0.5).clamp(-2.5, 2.5));
        row[3] = set_clean(((ioi_next2[i].ln() - ln_050) * 0.5).clamp(-2.5, 2.5));
        row[4] = set_clean(((ioi_next1[i] / ioi_prev1[i]).ln() / 1.5).clamp(-2.5, 2.5));
        row[5] = set_clean(((ioi_next2[i] / ioi_prev2[i]).ln() / 1.5).clamp(-2.5, 2.5));
        row[6] = set_clean(
            (((ioi_prev1[i] + ioi_next1[i]) / (2.0 * local_med_ioi[i])).ln() / 1.5).clamp(-2.5, 2.5),
        );
        row[7] = set_clean((max_dur[i].ln_1p() * 0.5).clamp(0.0, 2.0));
        row[8] = set_clean((mean_dur[i].ln_1p() * 0.5).clamp(0.0, 2.0));
        row[9] = set_clean(overlap_next[i].clamp(0.0, 1.0));
        row[10] = set_clean((n_cnt[i].ln_1p() / 2.5).clamp(0.0, 2.0));
        row[11] = set_clean((dens_1s.ln_1p() / 3.0).clamp(0.0, 2.0));
        row[12] = set_clean((dens_4s.ln_1p() / 4.0).clamp(0.0, 2.0));
        row[13] = set_clean((min_p[i] - 60.0) / 24.0);
        row[14] = set_clean((max_p[i] - 60.0) / 24.0);
        row[15] = set_clean((mean_p[i] - 60.0) / 24.0);
        row[16] = set_clean((max_p[i] - min_p[i]) / 36.0);
        row[17] = set_clean((bass_leap / 12.0).clamp(-2.5, 2.5));
        row[18] = set_clean((mel_leap / 12.0).clamp(-2.5, 2.5));
        row[19] = set_clean((active_poly[i].ln_1p() / 2.5).clamp(0.0, 2.0));
        row[20] = set_clean(mean_v[i] / 127.0);
        row[21] = set_clean(((max_v[i] - local_mean_vel[i]) / 40.0).clamp(-2.0, 2.0));
        row[22] = set_clean((vel_jump / 64.0).clamp(-2.0, 2.0));
        row[23] = set_clean(ped_active[i]);
        for pc in 0..12 {
            row[24 + pc] = set_clean(chroma[i][pc]);
            let chg = if i > 0 {
                chroma[i][pc] - chroma[i - 1][pc]
            } else {
                chroma[i][pc]
            };
            row[36 + pc] = set_clean(chg.clamp(-1.0, 1.0));
        }

        ev_times[i] = normalize_zero_f32(t_arr[i] as f32);
        ev_mask[i] = 1.0;
    }

    Ok(EventClusterWindow {
        ev_feats,
        ev_times,
        ev_mask,
        raw_count,
        kept_count: e_n,
        overflow,
    })
}

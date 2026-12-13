//! Beat-synchronous symbolic feature extraction (`48` base + `48` v4 channels) for BeatMetre.

use score_domain::numeric::{
    argsort_stable_f64, cmp_f64_numpy, median_f64, percentile_linear_f64, searchsorted_left,
};
use score_domain::vocabulary::{BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7};
use score_domain::{NoteEvent, PedalInterval, ScoreResult};

use crate::MatrixF32;

use super::lag_similarity::bidirectional_lag_cosine;
use super::m1_summary::{
    compute_lr_scalar_contrast, fill_m1_summary_features, half_open_lr_bounds, M1SummaryInput,
};

#[inline]
fn neighbor_contrast(arr: &[f32], stride: usize, col: usize) -> Vec<f32> {
    let n = arr.len() / stride;
    if n < 2 {
        return vec![0.0_f32; n];
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let cur = arr[i * stride + col] as f64;
        let left = arr[i.saturating_sub(1) * stride + col] as f64;
        let right = arr[(i + 1).min(n - 1) * stride + col] as f64;
        let v = (cur - 0.5 * (left + right)).clamp(-1.5, 1.5) as f32;
        out.push(v);
    }
    out
}

#[inline]
fn ioi_hist_bin(lr: f64) -> usize {
    if lr <= -2.8 {
        0
    } else if lr <= -2.3 {
        1
    } else if lr <= -1.8 {
        2
    } else if lr <= -1.3 {
        3
    } else if lr <= -0.8 {
        4
    } else if lr <= -0.35 {
        5
    } else if lr <= 0.35 {
        6
    } else {
        7
    }
}

/// Extract `[N_beats, feature_dim]` (`>=48` v3 or `>=96` v4) beat-synchronous symbolic & Model 1 features.
pub fn extract_beat_sync_features(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    beats_sec: &[f64],
    m1_preds: Option<&M1SummaryInput<'_>>,
    feature_dim: usize,
    start_beat_index: usize,
) -> ScoreResult<MatrixF32> {
    let dim = feature_dim.max(BM_FEATURE_DIM);
    let n_b = beats_sec.len();
    let mut feats = MatrixF32::zeros(n_b, dim);
    if n_b == 0 {
        return Ok(feats);
    }
    let want_v4 = dim >= BM_FEATURE_DIM_V4;
    let want_v7 = dim >= BM_FEATURE_DIM_V7;

    let mut ibis = Vec::with_capacity(n_b);
    let mut prev_ibis = Vec::with_capacity(n_b);
    let mut next_ibis = Vec::with_capacity(n_b);
    if n_b >= 2 {
        let mut raw_ibis = Vec::with_capacity(n_b - 1);
        for i in 0..(n_b - 1) {
            raw_ibis.push((beats_sec[i + 1] - beats_sec[i]).max(0.08));
        }
        ibis.extend_from_slice(&raw_ibis);
        ibis.push(*raw_ibis.last().unwrap());
        prev_ibis.push(raw_ibis[0]);
        prev_ibis.extend_from_slice(&raw_ibis);
        next_ibis.extend_from_slice(&ibis[1..]);
        next_ibis.push(*ibis.last().unwrap());
    } else {
        ibis.push(0.5);
        prev_ibis.push(0.5);
        next_ibis.push(0.5);
    }

    let med_ibi = median_f64(&ibis)?.max(0.08);
    for i in 0..n_b {
        let row = feats.row_mut(i);
        row[0] = (((ibis[i] / 0.625).log2() / 2.5).clamp(-1.2, 1.2)) as f32;
        row[1] = (((ibis[i] / prev_ibis[i]).log2() / 1.5).clamp(-1.2, 1.2)) as f32;
        row[2] = (((next_ibis[i] / ibis[i]).log2() / 1.5).clamp(-1.2, 1.2)) as f32;
        row[3] = (((ibis[i] / med_ibi).log2() / 1.5).clamp(-1.2, 1.2)) as f32;
    }

    let mut on_raw = Vec::with_capacity(notes.len());
    let mut off_raw = Vec::with_capacity(notes.len());
    let mut pit_raw = Vec::with_capacity(notes.len());
    let mut vel_raw = Vec::with_capacity(notes.len());
    for n in notes {
        if n.onset_sec.is_finite() {
            on_raw.push(n.onset_sec);
            off_raw.push(if n.offset_sec.is_finite() {
                n.offset_sec
            } else {
                n.onset_sec + 0.1
            });
            pit_raw.push(n.pitch);
            vel_raw.push((n.velocity as f64).clamp(1.0, 127.0) / 127.0);
        }
    }

    let mut chroma = vec![0.0_f64; n_b * 12];
    let mut bass_root_pc = vec![-1_i32; n_b];
    let mut bass_min_pitch = vec![-1_i32; n_b];
    let mut treb_max_pitch = vec![-1_i32; n_b];
    let mut accomp_vec = if want_v4 {
        vec![0.0_f64; n_b * 8]
    } else {
        Vec::new()
    };
    let mut rhythm_vec = if want_v4 {
        vec![0.0_f64; n_b * 8]
    } else {
        Vec::new()
    };
    let mut ioi_hist = if want_v4 {
        vec![0.0_f64; n_b * 8]
    } else {
        Vec::new()
    };
    let mut distinct_on_cnt = if want_v4 {
        vec![0.0_f64; n_b]
    } else {
        Vec::new()
    };
    let mut pre_gap_sec = if want_v4 {
        vec![0.0_f64; n_b]
    } else {
        Vec::new()
    };
    let mut offbeat_frac = if want_v4 {
        vec![0.0_f64; n_b]
    } else {
        Vec::new()
    };

    if !on_raw.is_empty() {
        let order = argsort_stable_f64(&on_raw);
        let n_notes = order.len();
        let mut on_s = Vec::with_capacity(n_notes);
        let mut dur_s = Vec::with_capacity(n_notes);
        let mut pit_s = Vec::with_capacity(n_notes);
        let mut vel_s = Vec::with_capacity(n_notes);
        let mut pcs_s = Vec::with_capacity(n_notes);
        let mut max_off_prefix = if want_v4 {
            Vec::with_capacity(n_notes)
        } else {
            Vec::new()
        };

        let mut running_max_off = f64::NEG_INFINITY;
        for &idx in &order {
            let on_v = on_raw[idx];
            let off_v = off_raw[idx];
            on_s.push(on_v);
            dur_s.push((off_v - on_v).max(0.02));
            let p_v = pit_raw[idx];
            pit_s.push(p_v);
            vel_s.push(vel_raw[idx]);
            pcs_s.push(p_v.rem_euclid(12) as usize);
            if want_v4 {
                if off_v > running_max_off || running_max_off.is_nan() {
                    running_max_off = off_v;
                }
                max_off_prefix.push(running_max_off);
            }
        }

        if want_v4 {
            for i in 0..n_b {
                let probe = beats_sec[i] - 0.05 * ibis[i];
                let p_idx = searchsorted_left(&on_s, probe) as isize - 1;
                if p_idx >= 0 {
                    let pu = p_idx as usize;
                    let last_act = on_s[pu].max(max_off_prefix[pu]);
                    pre_gap_sec[i] = (beats_sec[i] - last_act).max(0.0);
                } else {
                    pre_gap_sec[i] = 2.0 * ibis[i];
                }
            }
        }

        let inv_gauss = -0.5 / (0.065 * 0.065);
        let t13 = 1.0 / 3.0;
        let t23 = 2.0 / 3.0;

        let mut distinct_iois = Vec::new();
        let mut gf_list = Vec::new();
        let mut gw_list = Vec::new();

        for i in 0..n_b {
            let ibi_i = ibis[i];
            let bt_i = beats_sec[i];
            let lo = searchsorted_left(&on_s, bt_i - 0.08 * ibi_i);
            let hi = searchsorted_left(&on_s, bt_i + 0.92 * ibi_i);
            if hi <= lo {
                feats.set(i, 31, 0.5);
                continue;
            }

            let cnt = hi - lo;
            let near_tol = (0.15 * ibi_i).max(0.04);

            let mut bass_cnt = 0usize;
            let mut mid_cnt = 0usize;
            let mut treb_cnt = 0usize;
            let mut near_cnt = 0usize;
            let mut near_vel_max = -1.0_f64;
            let mut near_bass_max = -1.0_f64;
            let mut chord_cnt = 0usize;
            let mut max_dur = 0.0_f64;
            let mut min_p = 1000_i32;
            let mut bass_min_p = 1000_i32;
            let mut bass_sum = 0_i64;
            let mut mid_sum = 0_i64;
            let mut treb_max_p = -1_i32;

            distinct_iois.clear();
            gf_list.clear();
            gw_list.clear();

            let mut prev_on = on_s[lo];
            let mut cur_gf = ((prev_on - bt_i) / ibi_i).rem_euclid(1.0);
            let mut cur_gw = vel_s[lo];
            let mut n_groups = 1usize;
            let mut ch_row = [0.0_f64; 12];

            for j in lo..hi {
                let on_j = on_s[j];
                let dur_j = dur_s[j];
                let pit_j = pit_s[j];
                let vel_j = vel_s[j];

                if j > lo {
                    let d_on = on_j - prev_on;
                    if d_on > 0.032 {
                        distinct_iois.push(d_on);
                    }
                    if d_on > 0.030 {
                        gf_list.push(cur_gf);
                        gw_list.push(cur_gw);
                        cur_gf = ((on_j - bt_i) / ibi_i).rem_euclid(1.0);
                        cur_gw = vel_j;
                        n_groups += 1;
                    } else if vel_j > cur_gw {
                        cur_gw = vel_j;
                    }
                    prev_on = on_j;
                }

                if dur_j > max_dur {
                    max_dur = dur_j;
                }
                if pit_j < min_p {
                    min_p = pit_j;
                }

                let is_bass = pit_j < 55;
                if is_bass {
                    bass_cnt += 1;
                    bass_sum += pit_j as i64;
                    if pit_j < bass_min_p {
                        bass_min_p = pit_j;
                    }
                } else if pit_j < 72 {
                    mid_cnt += 1;
                    mid_sum += pit_j as i64;
                } else {
                    treb_cnt += 1;
                    if pit_j > treb_max_p {
                        treb_max_p = pit_j;
                    }
                }

                let dt = (on_j - bt_i).abs();
                if dt <= near_tol {
                    near_cnt += 1;
                    if vel_j > near_vel_max {
                        near_vel_max = vel_j;
                    }
                    if is_bass && vel_j > near_bass_max {
                        near_bass_max = vel_j;
                    }
                }
                if dt <= 0.045 {
                    chord_cnt += 1;
                }

                let r_dur = (dur_j / ibi_i).sqrt().clamp(0.3, 2.0);
                ch_row[pcs_s[j]] += vel_j * r_dur;
            }

            gf_list.push(cur_gf);
            gw_list.push(cur_gw);
            chroma[i * 12..(i + 1) * 12].copy_from_slice(&ch_row);

            let mut w_tot = gw_list.iter().sum::<f64>();
            if w_tot < 1e-4 {
                w_tot = 1e-4;
            }

            let mut hb0 = 0.0_f64;
            let mut hb1 = 0.0_f64;
            let mut hb2 = 0.0_f64;
            let mut hb3 = 0.0_f64;
            let mut ht0 = 0.0_f64;
            let mut ht1 = 0.0_f64;
            let mut ht2 = 0.0_f64;
            for (&gf, &gw) in gf_list.iter().zip(gw_list.iter()) {
                let d0 = if gf > 0.5 { 1.0 - gf } else { gf };
                let mut d1 = (gf - 0.25).abs();
                if d1 > 0.5 {
                    d1 = 1.0 - d1;
                }
                let mut d2 = (gf - 0.5).abs();
                if d2 > 0.5 {
                    d2 = 1.0 - d2;
                }
                let mut d3 = (gf - 0.75).abs();
                if d3 > 0.5 {
                    d3 = 1.0 - d3;
                }
                let g0 = (inv_gauss * d0 * d0).exp() * gw;
                hb0 += g0;
                hb1 += (inv_gauss * d1 * d1).exp() * gw;
                hb2 += (inv_gauss * d2 * d2).exp() * gw;
                hb3 += (inv_gauss * d3 * d3).exp() * gw;

                let mut dt1 = (gf - t13).abs();
                if dt1 > 0.5 {
                    dt1 = 1.0 - dt1;
                }
                let mut dt2 = (gf - t23).abs();
                if dt2 > 0.5 {
                    dt2 = 1.0 - dt2;
                }
                ht0 += g0;
                ht1 += (inv_gauss * dt1 * dt1).exp() * gw;
                ht2 += (inv_gauss * dt2 * dt2).exp() * gw;
            }
            hb0 = (hb0 / w_tot).min(1.0);
            hb1 = (hb1 / w_tot).min(1.0);
            hb2 = (hb2 / w_tot).min(1.0);
            hb3 = (hb3 / w_tot).min(1.0);
            ht0 = (ht0 / w_tot).min(1.0);
            ht1 = (ht1 / w_tot).min(1.0);
            ht2 = (ht2 / w_tot).min(1.0);

            let (v11, v12) = if !distinct_iois.is_empty() {
                let (min_ioi, med_ioi) = if distinct_iois.len() == 1 {
                    (distinct_iois[0], distinct_iois[0])
                } else {
                    distinct_iois.sort_by(|&a, &b| cmp_f64_numpy(a, b));
                    let mid_pos = distinct_iois.len() / 2;
                    let med = if (distinct_iois.len() & 1) == 1 {
                        distinct_iois[mid_pos]
                    } else {
                        0.5 * (distinct_iois[mid_pos - 1] + distinct_iois[mid_pos])
                    };
                    (distinct_iois[0], med)
                };
                let r11 = ((min_ioi / ibi_i).max(0.04).log2() / 3.0).clamp(-1.5, 0.5);
                let r12 = ((med_ioi / ibi_i).max(0.04).log2() / 3.0).clamp(-1.5, 0.5);
                (r11, r12)
            } else {
                (0.0, 0.0)
            };
            let v13 = ((max_dur / ibi_i).max(0.08).log2() / 3.0).clamp(-1.0, 1.5);
            let v31 = (((min_p as f64) - 21.0) / 87.0).clamp(0.0, 1.0);

            {
                let row = feats.row_mut(i);
                row[4] = ((cnt as f64).ln_1p() / 3.0) as f32;
                row[5] = ((bass_cnt as f64).ln_1p() / 2.5) as f32;
                row[6] = ((mid_cnt as f64).ln_1p() / 2.5) as f32;
                row[7] = ((treb_cnt as f64).ln_1p() / 2.5) as f32;
                if near_bass_max >= 0.0 {
                    row[8] = near_bass_max as f32;
                }
                if near_vel_max >= 0.0 {
                    row[9] = near_vel_max as f32;
                }
                row[10] = ((chord_cnt as f64).ln_1p() / 2.5) as f32;
                row[11] = v11 as f32;
                row[12] = v12 as f32;
                row[13] = v13 as f32;
                row[14] = hb0 as f32;
                row[15] = hb1 as f32;
                row[16] = hb2 as f32;
                row[17] = hb3 as f32;
                row[18] = ht0 as f32;
                row[19] = ht1 as f32;
                row[20] = ht2 as f32;
                let v21 = ((row[15] as f64) + (row[16] as f64) + (row[17] as f64))
                    - ((row[19] as f64) + (row[20] as f64));
                row[21] = v21.clamp(-1.0, 1.0) as f32;
                row[31] = v31 as f32;
            }

            if bass_cnt > 0 {
                bass_root_pc[i] = bass_min_p.rem_euclid(12);
                bass_min_pitch[i] = bass_min_p;
            }
            if treb_cnt > 0 {
                treb_max_pitch[i] = treb_max_p;
            }

            if want_v4 {
                distinct_on_cnt[i] = n_groups as f64;
                offbeat_frac[i] = 1.0 - (near_cnt as f64) / (cnt as f64);
                let b_mean = if bass_cnt > 0 {
                    ((bass_sum as f64 / bass_cnt as f64) - 21.0) / 87.0
                } else {
                    0.0
                };
                let b_min_n = if bass_min_pitch[i] >= 0 {
                    ((bass_min_pitch[i] as f64) - 21.0) / 87.0
                } else {
                    0.0
                };
                let m_mean = if mid_cnt > 0 {
                    ((mid_sum as f64 / mid_cnt as f64) - 21.0) / 87.0
                } else {
                    0.0
                };
                let row = feats.row(i);
                let acc = &mut accomp_vec[i * 8..(i + 1) * 8];
                acc[0] = b_mean;
                acc[1] = b_min_n;
                acc[2] = m_mean;
                acc[3] = row[5] as f64;
                acc[4] = row[6] as f64;
                acc[5] = row[7] as f64;
                acc[6] = row[10] as f64;
                acc[7] = row[9] as f64;

                let rhy = &mut rhythm_vec[i * 8..(i + 1) * 8];
                rhy[0] = hb0;
                rhy[1] = hb1;
                rhy[2] = hb2;
                rhy[3] = hb3;
                rhy[4] = ht0;
                rhy[5] = ht1;
                rhy[6] = ht2;
                rhy[7] = (n_groups as f64).ln_1p() / 2.5;

                let ih = &mut ioi_hist[i * 8..(i + 1) * 8];
                if !distinct_iois.is_empty() {
                    for &d_on in &distinct_iois {
                        let lr = (d_on / ibi_i).max(0.03).log2();
                        ih[ioi_hist_bin(lr)] += 1.0;
                    }
                } else {
                    ih[6] += 1.0;
                }
            }
        }
    } else {
        for i in 0..n_b {
            feats.set(i, 31, 0.5);
        }
    }

    // Sustain pedal resets & held fraction per beat (channels 22..23)
    if !pedals.is_empty() {
        let valid_p: Vec<(f64, f64)> = pedals
            .iter()
            .filter(|p| {
                p.onset_sec.is_finite() && p.offset_sec.is_finite() && p.offset_sec > p.onset_sec
            })
            .map(|p| (p.onset_sec, p.offset_sec))
            .collect();
        if !valid_p.is_empty() {
            for i in 0..n_b {
                let bt_i = beats_sec[i];
                let ibi_i = ibis[i];
                let tol = (0.20 * ibi_i).max(0.05);
                let mut resets = 0usize;
                let mut ov_sum = 0.0_f64;
                for &(pon, poff) in &valid_p {
                    if (pon - bt_i).abs() <= tol {
                        resets += 1;
                    }
                    if (poff - bt_i).abs() <= tol {
                        resets += 1;
                    }
                    let ov = poff.min(bt_i + ibi_i) - pon.max(bt_i);
                    if ov > 0.0 {
                        ov_sum += ov;
                    }
                }
                let row = feats.row_mut(i);
                row[22] = ((resets as f64) / 2.0).min(1.0) as f32;
                row[23] = (ov_sum / ibi_i.max(1e-4)).min(1.0) as f32;
            }
        }
    }

    // Beat-to-beat chroma cosine similarity at lags 1, 2, 3, 4, 6, 8 (channels 24..29)
    let chroma_sim = bidirectional_lag_cosine(&chroma, n_b, 12, &[1, 2, 3, 4, 6, 8])?;
    for i in 0..n_b {
        let src = chroma_sim.row(i);
        let dst = &mut feats.row_mut(i)[24..30];
        dst.copy_from_slice(src);
    }

    // Bass root-class change flag (channel 30) + optional v4 functional bass (channels 66..69)
    let mut last_root = -1_i32;
    let mut last_bass_p = -1_i32;
    for i in 0..n_b {
        let r_pc = bass_root_pc[i];
        if r_pc >= 0 {
            if last_root < 0 || r_pc != last_root {
                feats.set(i, 30, 1.0);
            }
            if want_v4 && last_root >= 0 {
                let diff_pc = (last_root - r_pc).rem_euclid(12);
                if diff_pc == 7 {
                    feats.set(i, 66, 1.0);
                } else if diff_pc == 5 {
                    feats.set(i, 67, 1.0);
                }
                if last_bass_p >= 0 && bass_min_pitch[i] >= 0 {
                    if last_bass_p - bass_min_pitch[i] >= 5 {
                        feats.set(i, 68, 1.0);
                    }
                    let leap = (((bass_min_pitch[i] - last_bass_p) as f64) / 24.0).clamp(-1.0, 1.0);
                    feats.set(i, 69, leap as f32);
                }
            }
            last_root = r_pc;
            if bass_min_pitch[i] >= 0 {
                last_bass_p = bass_min_pitch[i];
            }
        }
    }

    // Expanded v4 beat-synchronous symbolic features (channels 48..89)
    if want_v4 {
        let mut acc_means = [0.0_f64; 8];
        for i in 0..n_b {
            for c in 0..8 {
                acc_means[c] += accomp_vec[i * 8 + c];
            }
        }
        let inv_nb = 1.0 / (n_b as f64);
        for m in &mut acc_means {
            *m *= inv_nb;
        }
        let mut acc_c = vec![0.0_f64; n_b * 8];
        for i in 0..n_b {
            for c in 0..8 {
                acc_c[i * 8 + c] = accomp_vec[i * 8 + c] - acc_means[c];
            }
        }
        let lags_v4 = [1usize, 2, 3, 4, 6, 8, 12, 16];
        let acc_sim = bidirectional_lag_cosine(&acc_c, n_b, 8, &lags_v4)?;
        let rhy_sim = bidirectional_lag_cosine(&rhythm_vec, n_b, 8, &lags_v4)?;
        let chr_ext = bidirectional_lag_cosine(&chroma, n_b, 12, &[12, 16])?;
        for i in 0..n_b {
            let row = feats.row_mut(i);
            row[48..56].copy_from_slice(acc_sim.row(i));
            row[56..64].copy_from_slice(rhy_sim.row(i));
            row[64..66].copy_from_slice(chr_ext.row(i));
        }

        // 70..73: Pre-beat rest / gap / pickup flags & opening decay
        for i in 0..n_b {
            let gap_ratio = pre_gap_sec[i] / ibis[i].max(0.08);
            feats.set(i, 70, if gap_ratio >= 0.45 { 1.0 } else { 0.0 });
            feats.set(i, 71, (gap_ratio / 2.0).clamp(0.0, 1.0) as f32);
            feats.set(
                i,
                73,
                (-((i + start_beat_index) as f64) / 4.0).exp() as f32,
            );
        }
        if start_beat_index < 4 && n_b >= 2 {
            let limit = (4 - start_beat_index).min(n_b - 1);
            for i in 0..limit {
                if (feats.get(i, 9) as f64) < (feats.get(i + 1, 9) as f64) - 0.08
                    || ((feats.get(i, 5) as f64) < 0.05 && (feats.get(i + 1, 5) as f64) > 0.20)
                {
                    feats.set(i, 72, 1.0);
                }
            }
        }

        // 74..81: Quantized IOI entropy x log(IBI) percentiles & density interaction
        let log_ibi_abs: Vec<f64> = ibis
            .iter()
            .map(|&ibi| ((ibi / 0.625).log2() / 2.5).clamp(-1.2, 1.2))
            .collect();
        let p10 = percentile_linear_f64(&log_ibi_abs, 10.0)?;
        let p50 = percentile_linear_f64(&log_ibi_abs, 50.0)?;
        let p90 = percentile_linear_f64(&log_ibi_abs, 90.0)?;
        let inv_log8 = 1.0 / 8.0_f64.ln();

        let mut cs_ioi = vec![0.0_f64; (n_b + 1) * 8];
        let mut piece_h = [0.0_f64; 8];
        for i in 0..n_b {
            for c in 0..8 {
                let v = ioi_hist[i * 8 + c];
                cs_ioi[(i + 1) * 8 + c] = cs_ioi[i * 8 + c] + v;
                piece_h[c] += v;
            }
        }
        let piece_tot = piece_h.iter().sum::<f64>().max(1.0);
        let mut piece_ent = 0.0_f64;
        for &ph in &piece_h {
            let wp = ph / piece_tot;
            if wp > 1e-9 {
                piece_ent -= wp * wp.max(1e-9).ln();
            }
        }
        piece_ent = (piece_ent * inv_log8).clamp(0.0, 1.0);
        if piece_ent == 0.0 {
            piece_ent = 0.0;
        }
        let mean_d_on = distinct_on_cnt.iter().sum::<f64>() * inv_nb;
        let piece_ent_p50 = (piece_ent * p50).clamp(-1.5, 1.5);
        let raw_81 = ((med_ibi / 0.625).log2() * (mean_d_on - 2.0) / 4.0).clamp(-1.5, 1.5);

        for i in 0..n_b {
            let lo_e = i.saturating_sub(2);
            let hi_e = (i + 3).min(n_b);
            let mut win_h = [0.0_f64; 8];
            let mut win_tot = 0.0_f64;
            for c in 0..8 {
                let v = cs_ioi[hi_e * 8 + c] - cs_ioi[lo_e * 8 + c];
                win_h[c] = v;
                win_tot += v;
            }
            let denom = win_tot.max(1.0);
            let mut loc_ent = 0.0_f64;
            for &wh in &win_h {
                let wp = wh / denom;
                if wp > 1e-9 {
                    loc_ent -= wp * wp.max(1e-9).ln();
                }
            }
            loc_ent = (loc_ent * inv_log8).clamp(0.0, 1.0);
            let row = feats.row_mut(i);
            row[74] = loc_ent as f32;
            row[75] = piece_ent as f32;
            row[76] = p10 as f32;
            row[77] = p50 as f32;
            row[78] = p90 as f32;
            row[79] = (loc_ent * p50).clamp(-1.5, 1.5) as f32;
            row[80] = piece_ent_p50 as f32;
            row[81] = raw_81 as f32;
        }

        // 82..89: Multi-beat neighbor salience contrasts, harmonic novelty, syncopation & melody delta
        let nb4 = neighbor_contrast(&feats.data, dim, 4);
        let nb8 = neighbor_contrast(&feats.data, dim, 8);
        let nb10 = neighbor_contrast(&feats.data, dim, 10);
        let nb13 = neighbor_contrast(&feats.data, dim, 13);
        for i in 0..n_b {
            let row = feats.row_mut(i);
            row[82] = nb4[i];
            row[83] = nb8[i];
            row[84] = nb10[i];
            row[85] = nb13[i];
            row[88] = offbeat_frac[i].clamp(0.0, 1.0) as f32;
        }

        if n_b >= 2 {
            let mut chroma_u = vec![0.0_f64; n_b * 12];
            for i in 0..n_b {
                let src = &chroma[i * 12..(i + 1) * 12];
                let norm = src.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if norm > 1e-4 {
                    let inv = 1.0 / norm.max(1e-4);
                    for c in 0..12 {
                        chroma_u[i * 12 + c] = src[c] * inv;
                    }
                }
            }
            for i in 1..n_b {
                let mut c1 = 0.0_f64;
                for c in 0..12 {
                    c1 += chroma_u[i * 12 + c] * chroma_u[(i - 1) * 12 + c];
                }
                feats.set(i, 86, (1.0 - c1).clamp(0.0, 1.0) as f32);
            }
        }

        if n_b >= 4 {
            for k in 0..(n_b - 3) {
                let mut p_sq = 0.0_f64;
                let mut n_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                for c in 0..12 {
                    let pv = chroma[k * 12 + c] + chroma[(k + 1) * 12 + c];
                    let nv = chroma[(k + 2) * 12 + c] + chroma[(k + 3) * 12 + c];
                    p_sq += pv * pv;
                    n_sq += nv * nv;
                    dot += pv * nv;
                }
                let pn = p_sq.sqrt();
                let nn = n_sq.sqrt();
                let c2 = if pn > 1e-4 && nn > 1e-4 {
                    dot / (pn * nn)
                } else {
                    1.0
                };
                feats.set(k + 2, 87, (1.0 - c2).clamp(0.0, 1.0) as f32);
            }
        }

        let mut last_tp = -1_i32;
        for i in 0..n_b {
            let tp = treb_max_pitch[i];
            if tp >= 0 {
                if last_tp >= 0 {
                    let delta = (((tp - last_tp) as f64) / 12.0).clamp(-1.0, 1.0);
                    feats.set(i, 89, delta as f32);
                }
                last_tp = tp;
            }
        }
    }

    if want_v7 {
        let sub4 = compute_lr_scalar_contrast(&feats, 21, 4, -2.0, 2.0);
        let sub8 = compute_lr_scalar_contrast(&feats, 21, 8, -2.0, 2.0);
        let ons4 = compute_lr_scalar_contrast(&feats, 4, 4, -2.0, 2.0);
        let ons8 = compute_lr_scalar_contrast(&feats, 4, 8, -2.0, 2.0);
        let ibi4 = compute_lr_scalar_contrast(&feats, 0, 4, -1.5, 1.5);

        let mut cs_ch = vec![0.0_f64; (n_b + 1) * 12];
        for i in 0..n_b {
            let src = &chroma[i * 12..(i + 1) * 12];
            let prev = i * 12;
            let cur = (i + 1) * 12;
            for c in 0..12 {
                cs_ch[cur + c] = cs_ch[prev + c] + src[c];
            }
        }

        for i in 0..n_b {
            let row = feats.row_mut(i);
            row[121] = sub4[i];
            row[122] = sub8[i];
            row[123] = ons4[i];
            row[124] = ons8[i];
            if let Some((l_lo, l_hi, r_lo, r_hi, support)) = half_open_lr_bounds(i, 8, n_b) {
                let mut norm_l_sq = 0.0_f64;
                let mut norm_r_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                let l_lo_base = l_lo * 12;
                let l_hi_base = l_hi * 12;
                let r_lo_base = r_lo * 12;
                let r_hi_base = r_hi * 12;
                for c in 0..12 {
                    let lv = cs_ch[l_hi_base + c] - cs_ch[l_lo_base + c];
                    let rv = cs_ch[r_hi_base + c] - cs_ch[r_lo_base + c];
                    norm_l_sq += lv * lv;
                    norm_r_sq += rv * rv;
                    dot += lv * rv;
                }
                let norm_l = norm_l_sq.sqrt();
                let norm_r = norm_r_sq.sqrt();
                if norm_l > 1e-4 && norm_r > 1e-4 {
                    let cos_v = (dot / (norm_l * norm_r)).clamp(-1.0, 1.0);
                    row[125] = ((1.0 - cos_v) * support).clamp(0.0, 2.0) as f32;
                }
            }
            row[126] = ibi4[i];
            row[127] = (((i + start_beat_index) as f64) / 32.0).min(1.0) as f32;
        }
    }

    if let Some(m1) = m1_preds {
        fill_m1_summary_features(&mut feats, beats_sec, m1)?;
    }

    feats.normalize_neg_zero();
    Ok(feats)
}

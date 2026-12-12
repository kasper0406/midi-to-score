use std::collections::BTreeSet;

use score_domain::grid::BeatGridV2;
use score_domain::metre::MetreSegment;
use score_domain::numeric::{round_ties_even, searchsorted_left};
use score_domain::vocabulary::{
    ibi_bin_centers_f32, FRAME_HOP_SEC, FRAME_RATE_HZ, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_IS_COMPOUND,
};

use super::config::{
    build_missed_beat_prefix, compute_tok_stride, frames_to_coarse_bin, huber, log_softmax_rows,
    EmissionsView, FloatElem, ReconcilerConfig, ReconcilerError, MAX_FERMATA_FRAMES,
    MAX_IBI_FRAMES, MIN_IBI_FRAMES, TAIL_STOP_BONUS_PER_SEC, TAIL_STOP_MISS_WEIGHT,
    TAIL_STOP_SILENT_MASS,
};

/// Return the dominant (longest bar-count) `MetreSegment` in `grid`.
pub fn dominant_segment(grid: &BeatGridV2) -> MetreSegment {
    if grid.metre_segments.is_empty() {
        return MetreSegment {
            start_bar: 0,
            end_bar: 1,
            pulse_grouping_id: 2,
            written_ts_id: 0,
            quarters_per_beat: 1.0,
            runner_up_ts_id: None,
            ts_margin: 0.0,
        };
    }
    let mut best = grid.metre_segments[0];
    let mut best_len = (best.end_bar - best.start_bar).max(1);
    for &seg in grid.metre_segments.iter().skip(1) {
        let len = (seg.end_bar - seg.start_bar).max(1);
        if len > best_len {
            best = seg;
            best_len = len;
        }
    }
    best
}

/// Fraction of matched points over `max(|a|, |b|)` within `tol_sec`.
pub fn downbeat_overlap_ratio(a: &[f64], b: &[f64], tol_sec: f64) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for &t in a {
        let idx = searchsorted_left(b, t);
        let mut d = 1e9_f64;
        if idx < b.len() {
            d = d.min((b[idx] - t).abs());
        }
        if idx > 0 {
            d = d.min((b[idx - 1] - t).abs());
        }
        if d <= tol_sec {
            hits += 1;
        }
    }
    (hits as f64) / (a.len().max(b.len()) as f64)
}

/// Fraction of points in `src` matched in `dst` within `tol_sec`.
pub fn point_recall(src: &[f64], dst: &[f64], tol_sec: f64) -> f64 {
    if src.is_empty() || dst.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for &t in src {
        let idx = searchsorted_left(dst, t);
        let mut d = 1e9_f64;
        if idx < dst.len() {
            d = d.min((dst[idx] - t).abs());
        }
        if idx > 0 {
            d = d.min((dst[idx - 1] - t).abs());
        }
        if d <= tol_sec {
            hits += 1;
        }
    }
    (hits as f64) / (src.len() as f64)
}

/// Return true iff `cand` differs meaningfully in tempo octave, grouping, written TS, barlines, or opening phase.
pub fn is_distinct_grid(cand: &BeatGridV2, existing: &[BeatGridV2]) -> bool {
    let c_seg = dominant_segment(cand);
    let c_bpm = cand.tempo_bpm_median.max(1e-3);
    let c_ibi = 60.0 / c_bpm;
    let c_dbs = cand.downbeats_sec();
    for ex in existing {
        let e_seg = dominant_segment(ex);
        if c_seg.pulse_grouping_id != e_seg.pulse_grouping_id {
            continue;
        }
        if c_seg.written_ts_id != e_seg.written_ts_id {
            continue;
        }
        let e_bpm = ex.tempo_bpm_median.max(1e-3);
        if (c_bpm / e_bpm).log2().abs() >= 0.11 {
            continue;
        }
        let max_len = cand.beats_sec.len().max(ex.beats_sec.len());
        let len_diff = cand.beats_sec.len().abs_diff(ex.beats_sec.len());
        if len_diff > 2usize.max((0.05 * (max_len as f64)) as usize) {
            continue;
        }
        let e_dbs = ex.downbeats_sec();
        if downbeat_overlap_ratio(&c_dbs, &e_dbs, 0.06) < 0.90 {
            continue;
        }
        let n_open = 6usize.min(cand.beats_sec.len()).min(ex.beats_sec.len());
        if n_open >= 2 {
            let e_ibi = 60.0 / e_bpm;
            let open_tol = 0.06_f64.min(0.22 * c_ibi.min(e_ibi));
            let ext = max_len.min(n_open + 4);
            let fwd = point_recall(
                &cand.beats_sec[..n_open],
                &ex.beats_sec[..ext.min(ex.beats_sec.len())],
                open_tol,
            );
            let rev = point_recall(
                &ex.beats_sec[..n_open],
                &cand.beats_sec[..ext.min(cand.beats_sec.len())],
                open_tol,
            );
            if fwd.min(rev) < 0.75 {
                continue;
            }
        }
        return false;
    }
    true
}

/// Evaluate ANY `BeatGridV2` under the exact unconstrained DP + written-TS objective.
pub fn score_beatgrid_under_emissions<T: FloatElem>(
    grid: &BeatGridV2,
    emissions: &EmissionsView<'_, T>,
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<(f64, f64), ReconcilerError> {
    let n_beats = grid.beats_sec.len();
    let n_frames = emissions.n_frames;
    let n_tok = emissions.n_tok;
    if n_beats == 0 || n_frames < 20 || n_tok == 0 {
        return Ok((0.0, 0.0));
    }
    emissions.validate_for_rescore()?;
    if let Some(pr) = ibi_prior {
        if pr.len() != NUM_IBI_BINS {
            return Err(ReconcilerError::InvalidShape(
                "ibi_prior length mismatch".into(),
            ));
        }
    }

    let tok_stride = compute_tok_stride(n_frames, n_tok);
    let chg_is_frame_rate = emissions.ts_change_probs.len() == n_frames && n_tok != n_frames;

    // Unconstrained grouping log-probs with soft piece-level prior
    let (mut grp_lp, mean_grp) =
        log_softmax_rows(emissions.grouping_logits, n_tok, NUM_PULSE_GROUPINGS);
    for tok in 0..n_tok {
        let base = tok * NUM_PULSE_GROUPINGS;
        let mut max_v = f64::NEG_INFINITY;
        for g in 0..NUM_PULSE_GROUPINGS {
            let v = grp_lp[base + g] + mean_grp[g];
            grp_lp[base + g] = v;
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum_exp = 0.0_f64;
        for g in 0..NUM_PULSE_GROUPINGS {
            sum_exp += (grp_lp[base + g] - max_v).exp();
        }
        let log_sum = sum_exp.ln();
        for g in 0..NUM_PULSE_GROUPINGS {
            grp_lp[base + g] = (grp_lp[base + g] - max_v) - log_sum;
        }
    }

    // Event log-odds and total event prob
    let mut lo_beat = Vec::with_capacity(n_frames);
    let mut lo_db = Vec::with_capacity(n_frames);
    let mut p_ev_all = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let b = f * 3;
        let p0 = emissions.event_probs[b].to_f64().clamp(1e-6, 1.0);
        let p1 = emissions.event_probs[b + 1].to_f64().clamp(1e-6, 1.0);
        let p2 = emissions.event_probs[b + 2].to_f64().clamp(1e-6, 1.0);
        let lp0 = p0.ln();
        lo_beat.push((p1.ln() - lp0) * config.event_logodds_scale);
        lo_db.push((p2.ln() - lp0) * config.event_logodds_scale + config.downbeat_bonus);
        p_ev_all.push((p1 + p2).clamp(0.0, 1.0));
    }

    // IBI prior normalization
    let mut prior_log = [0.0_f64; NUM_IBI_BINS];
    if let Some(pr) = ibi_prior {
        let mut clamped = [0.0_f64; NUM_IBI_BINS];
        let mut sum_pr = 0.0_f64;
        for k in 0..NUM_IBI_BINS {
            let v = pr[k].to_f64().clamp(1e-5, 1.0);
            clamped[k] = v;
            sum_pr += v;
        }
        for k in 0..NUM_IBI_BINS {
            prior_log[k] = (clamped[k] / sum_pr).ln();
        }
    } else {
        prior_log.fill(-(NUM_IBI_BINS as f64).ln());
    }

    let phase_sc = if config.phase_weight > 0.0 {
        emissions.phase_sc
    } else {
        None
    };
    let subbeat = if config.subbeat_weight > 0.0 {
        emissions.subbeat_probs
    } else {
        None
    };

    let max_delta = config.max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1);
    let db_set: BTreeSet<usize> = grid.downbeat_indices.iter().copied().collect();

    let beat_frames: Vec<usize> = grid
        .beats_sec
        .iter()
        .map(|&t| {
            (round_ties_even(t * FRAME_RATE_HZ) as isize).clamp(0, (n_frames - 1) as isize) as usize
        })
        .collect();
    let beat_grps: Vec<usize> = (0..n_beats)
        .map(|b| {
            grid.segment_at_beat(b as isize)
                .pulse_grouping_id
                .clamp(0, NUM_PULSE_GROUPINGS - 1)
        })
        .collect();

    let use_missed_beat = config.missed_beat_weight > 0.0;
    let cs_miss = if use_missed_beat {
        let raw_pev: Vec<f64> = (0..n_frames)
            .map(|f| {
                let b = f * 3;
                emissions.event_probs[b + 1].to_f64().clamp(1e-6, 1.0)
                    + emissions.event_probs[b + 2].to_f64().clamp(1e-6, 1.0)
            })
            .collect();
        build_missed_beat_prefix(&raw_pev, subbeat)
    } else {
        Vec::new()
    };

    let sb_end_pen = |f_idx: usize| -> f64 {
        match subbeat {
            None => 0.0,
            Some(sb) => {
                0.5 * config.subbeat_weight
                    * (sb[f_idx].to_f64().clamp(0.0, 1.0) - p_ev_all[f_idx]).max(0.0)
            }
        }
    };

    let f0 = beat_frames[0];
    let m0 = beat_grps[0];
    let tok0 = (n_tok - 1).min(f0 / tok_stride);
    let ev0 = if db_set.contains(&0) {
        lo_db[f0]
    } else {
        lo_beat[f0]
    };
    let seed_sc = ev0 + config.grouping_weight * grp_lp[tok0 * NUM_PULSE_GROUPINGS + m0]
        - 0.02 * (f0 as f64 / FRAME_RATE_HZ)
        - sb_end_pen(f0);

    let anchor_max_drift = config.anchor_max_drift_bins.min(max_delta);
    let anchor_barline_drift = config
        .anchor_barline_drift_bins
        .min(max_delta)
        .max(anchor_max_drift);

    let mut cs_ev_excess = vec![0.0_f64; n_frames + 1];
    let mut ex_acc = 0.0_f64;
    for f in 0..n_frames {
        ex_acc += (p_ev_all[f] - TAIL_STOP_SILENT_MASS).max(0.0);
        cs_ev_excess[f + 1] = ex_acc;
    }

    let mut smooth_lut = [0.0_f64; NUM_IBI_BINS];
    for (dk, slot) in smooth_lut.iter_mut().enumerate() {
        *slot = config.huber_weight * huber(dk as f64, config.huber_delta_bins);
    }

    let bin_centers = ibi_bin_centers_f32();
    let d0 = if n_beats >= 2 {
        (beat_frames[1] as isize - beat_frames[0] as isize).max(1) as i32
    } else {
        25
    };
    let k_init = frames_to_coarse_bin(d0.min(MAX_IBI_FRAMES));

    let mut dp_st = [f64::NEG_INFINITY; NUM_IBI_BINS * 2];
    dp_st[k_init * 2] = seed_sc;
    if config.anchor_tempo {
        let lo_s = k_init.saturating_sub(max_delta);
        let hi_s = (NUM_IBI_BINS - 1).min(k_init + max_delta);
        for k_s in lo_s..=hi_s {
            dp_st[k_s * 2] = seed_sc;
        }
    }

    let mut prev_db_idx: isize = if db_set.contains(&0) { 0 } else { -1 };

    for b in 1..n_beats {
        let f_s = beat_frames[b - 1];
        let f_t = beat_frames[b];
        let d = (f_t as i32) - (f_s as i32);
        let m_prev = beat_grps[b - 1];
        let m_cur = beat_grps[b];
        let is_db = db_set.contains(&b);
        let tok_t = (n_tok - 1).min(f_t / tok_stride);
        let chg_idx = if chg_is_frame_rate { f_t } else { tok_t };
        let ev_term = if is_db { lo_db[f_t] } else { lo_beat[f_t] };
        let d_eff = d.max(1);
        let d_clamp = d_eff.min(MAX_IBI_FRAMES);
        let kp = frames_to_coarse_bin(d_clamp);

        let bar_len = if prev_db_idx >= 0 {
            (b as isize) - prev_db_idx
        } else {
            -1
        };
        let is_resync = is_db
            && prev_db_idx >= 0
            && bar_len != PULSE_GROUPING_BEATS_PER_BAR[m_prev] as isize;
        let chg_p_raw = emissions.ts_change_probs[chg_idx].to_f64();
        let chg_p = chg_p_raw.clamp(1e-5, 1.0 - 1e-5);
        let mut bar_pen = 0.0;
        if is_db {
            if m_cur != m_prev {
                bar_pen += config.metre_change_cost * (1.0 - 0.20 * chg_p);
            }
            if is_resync {
                bar_pen += if config.phase_resync_cost < 1e8 {
                    config.phase_resync_cost
                } else {
                    9.0
                };
            }
            prev_db_idx = b as isize;
        }

        let miss_pen = if use_missed_beat && d > 0 {
            let margin = 3usize.min((d as usize) / 3);
            let lo_m = (f_s + margin).min(n_frames);
            let hi_m = f_t.saturating_sub(margin).min(n_frames - 1);
            if hi_m >= lo_m {
                config.missed_beat_weight * (cs_miss[hi_m + 1] - cs_miss[lo_m])
            } else {
                0.0
            }
        } else {
            0.0
        };

        let dur_scale = if config.duration_normalize {
            (d_clamp as f64) * FRAME_HOP_SEC
        } else {
            1.0
        };
        let log_ibi_ratio = emissions.ibi_probs[f_t * NUM_IBI_BINS + kp]
            .to_f64()
            .clamp(1e-6, 1.0)
            .ln()
            - prior_log[kp];
        let ibi_term = config.ibi_weight * log_ibi_ratio * dur_scale;
        let grp_term = config.grouping_weight
            * grp_lp[tok_t * NUM_PULSE_GROUPINGS + m_cur]
            * ((d_clamp as f64) * FRAME_HOP_SEC);

        let ph_term = if let Some(ph) = phase_sc {
            let du = d_clamp as usize;
            let f14 = (f_s + du / 4).min(n_frames - 1);
            let f12 = (f_s + du / 2).min(n_frames - 1);
            let f34 = (f_s + (3 * du) / 4).min(n_frames - 1);
            let cos_mid = ph[f12 * 2 + 1].to_f64();
            let interior = (ph[f14 * 2].to_f64() - cos_mid - ph[f34 * 2].to_f64()) / 3.0;
            let cos_u = ph[f_s * 2 + 1].to_f64();
            let cos_v = ph[f_t * 2 + 1].to_f64();
            let ep_mid = 0.5 * (cos_u + cos_v) - cos_mid;
            let sub_pen = cos_u.min(cos_v).min(0.0);
            config.phase_weight * (interior + 0.5 * ep_mid + 0.5 * sub_pen) * dur_scale
        } else {
            0.0
        };

        let sb_term = if let Some(sb) = subbeat {
            let du = d_clamp as usize;
            let sb_mid = if PULSE_GROUPING_IS_COMPOUND[m_prev] {
                let f13 = (f_s + du / 3).min(n_frames - 1);
                let f23 = (f_s + (2 * du) / 3).min(n_frames - 1);
                0.5 * (sb[f13].to_f64().clamp(0.0, 1.0) + sb[f23].to_f64().clamp(0.0, 1.0))
            } else {
                let f12 = (f_s + du / 2).min(n_frames - 1);
                sb[f12].to_f64().clamp(0.0, 1.0)
            };
            config.subbeat_weight * sb_mid * dur_scale - sb_end_pen(f_t)
        } else {
            0.0
        };

        let edge_emit_base = ev_term + ibi_term + grp_term + ph_term + sb_term - miss_pen - bar_pen;
        let ferm_emit = ev_term - config.fermata_cost - miss_pen - bar_pen;
        let rub_scale_t = if config.rubato_extra_cost > 0.0 {
            config.rubato_extra_cost * (1.0 - p_ev_all[f_t])
        } else {
            0.0
        };
        let in_norm_range = (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&d);
        let in_ferm_range = (!is_resync) && (MIN_IBI_FRAMES..=MAX_FERMATA_FRAMES).contains(&d);

        let mut next_dp = [f64::NEG_INFINITY; NUM_IBI_BINS * 2];
        let mut next_any = false;

        for k_prev in 0..NUM_IBI_BINS {
            for ff_prev in 0..2 {
                let cur_sc = dp_st[k_prev * 2 + ff_prev];
                if cur_sc == f64::NEG_INFINITY {
                    continue;
                }
                let dk = kp.abs_diff(k_prev);
                if in_norm_range && dk <= max_delta {
                    let rub_pen = if dk > 3 {
                        rub_scale_t * ((dk - 3) as f64)
                    } else {
                        0.0
                    };
                    let n_sc = cur_sc + edge_emit_base - smooth_lut[dk] - rub_pen;
                    if config.anchor_tempo {
                        let is_cad = is_db
                            || ff_prev != 0
                            || chg_p_raw >= 0.20
                            || (d as f64) >= 1.25 * (bin_centers[k_prev] as f64) * FRAME_RATE_HZ;
                        let m_step = if is_cad {
                            anchor_barline_drift
                        } else {
                            anchor_max_drift
                        };
                        let k_dr = if kp > k_prev {
                            kp.min(k_prev + m_step)
                        } else {
                            kp.max(k_prev.saturating_sub(m_step))
                        };
                        let targets = if k_dr == k_prev { 1 } else { 2 };
                        let pair = [k_dr, k_prev];
                        for &k_nxt in &pair[..targets] {
                            let slot = k_nxt * 2;
                            if n_sc > next_dp[slot] {
                                next_dp[slot] = n_sc;
                                next_any = true;
                            }
                        }
                    } else {
                        let slot = kp * 2;
                        if n_sc > next_dp[slot] {
                            next_dp[slot] = n_sc;
                            next_any = true;
                        }
                    }
                }
                if ff_prev == 0 && in_ferm_range {
                    let nom_d = (bin_centers[k_prev] as f64) * FRAME_RATE_HZ;
                    let df = d as f64;
                    if df >= 1.25 * nom_d && df <= 2.55 * nom_d {
                        let f_sc = cur_sc + ferm_emit;
                        let slot = k_prev * 2 + 1;
                        if f_sc > next_dp[slot] {
                            next_dp[slot] = f_sc;
                            next_any = true;
                        }
                    }
                }
            }
        }

        if !next_any {
            let mut best_sc_fb = -1e18_f64;
            for k_prev in 0..NUM_IBI_BINS {
                for ff_prev in 0..2 {
                    let cur_sc = dp_st[k_prev * 2 + ff_prev];
                    if cur_sc == f64::NEG_INFINITY {
                        continue;
                    }
                    let dk = kp.abs_diff(k_prev);
                    let rub_pen = if dk > 3 {
                        rub_scale_t * ((dk - 3) as f64)
                    } else {
                        0.0
                    };
                    let cand_fb = cur_sc + edge_emit_base - smooth_lut[dk] - rub_pen;
                    if cand_fb > best_sc_fb {
                        best_sc_fb = cand_fb;
                    }
                }
            }
            next_dp[kp * 2] = best_sc_fb;
        }
        dp_st = next_dp;
    }

    let mut total = dp_st
        .iter()
        .copied()
        .filter(|&v| v > f64::NEG_INFINITY)
        .fold(f64::NEG_INFINITY, f64::max);
    if total == f64::NEG_INFINITY {
        total = seed_sc;
    }

    let f_end_last = beat_frames[n_beats - 1];
    let f_after = n_frames.min(f_end_last + 4);
    let rem_excess = cs_ev_excess[n_frames] - cs_ev_excess[f_after];
    let rem_sec = (n_frames - f_end_last) as f64 / FRAME_RATE_HZ;
    if rem_excess <= TAIL_STOP_SILENT_MASS {
        total += TAIL_STOP_BONUS_PER_SEC * rem_sec;
    } else {
        total -= TAIL_STOP_MISS_WEIGHT * (rem_excess - TAIL_STOP_SILENT_MASS);
    }

    // Bar-level written-TS emission score
    if !emissions.written_ts_logits.is_empty()
        && emissions.n_wts_tok > 0
        && emissions.n_wts_classes > 0
        && !grid.downbeat_indices.is_empty()
    {
        let (wts_lp, _) = log_softmax_rows(
            emissions.written_ts_logits,
            emissions.n_wts_tok,
            emissions.n_wts_classes,
        );
        let n_wts_tok = emissions.n_wts_tok;
        let n_wts_cls = emissions.n_wts_classes;
        let wts_stride = compute_tok_stride(n_frames, n_wts_tok);
        let num_bars = grid.downbeat_indices.len();
        let mut prev_bar_g: Option<usize> = None;
        let mut prev_bar_w: Option<usize> = None;
        for bi in 0..num_bars {
            let db_b = grid.downbeat_indices[bi];
            if db_b >= n_beats {
                continue;
            }
            let tb_s = grid.beats_sec[db_b];
            let tb_e = if bi + 1 < num_bars && grid.downbeat_indices[bi + 1] < n_beats {
                grid.beats_sec[grid.downbeat_indices[bi + 1]]
            } else {
                grid.beats_sec[n_beats - 1] + 0.5
            };
            let t_lo = (round_ties_even(tb_s * FRAME_RATE_HZ / (wts_stride as f64)) as isize)
                .clamp(0, (n_wts_tok - 1) as isize) as usize;
            let t_hi = (round_ties_even(tb_e * FRAME_RATE_HZ / (wts_stride as f64)) as isize)
                .clamp((t_lo + 1) as isize, n_wts_tok as isize) as usize;
            let seg = grid.segment_at_beat(db_b as isize);
            let g_id = seg.pulse_grouping_id;
            let w_id = seg.written_ts_id;
            if w_id < n_wts_cls {
                let mut acc = 0.0_f64;
                for tok in t_lo..t_hi {
                    acc += wts_lp[tok * n_wts_cls + w_id];
                }
                total += acc / ((t_hi - t_lo) as f64);
            }
            if let (Some(pg), Some(pw)) = (prev_bar_g, prev_bar_w) {
                if pg == g_id && pw != w_id {
                    total -= config.written_ts_change_cost;
                }
            }
            prev_bar_g = Some(g_id);
            prev_bar_w = Some(w_id);
        }
    }

    Ok((total, total / (n_beats.max(1) as f64)))
}

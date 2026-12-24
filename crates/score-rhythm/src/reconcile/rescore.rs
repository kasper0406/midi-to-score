use std::collections::BTreeSet;

use score_domain::grid::BeatGridV2;
use score_domain::metre::MetreSegment;
use score_domain::numeric::{round_ties_even, searchsorted_left};
use score_domain::vocabulary::{
    ibi_bin_centers_f32, FRAME_HOP_SEC, FRAME_RATE_HZ, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_IS_COMPOUND,
};

use super::config::{
    build_missed_beat_prefix, compute_grouping_log_probs, compute_tok_stride,
    frames_to_coarse_bin, huber, log_softmax_rows, EmissionsView, FloatElem, ReconcilerConfig,
    ReconcilerError, MAX_FERMATA_FRAMES, MAX_IBI_FRAMES, MIN_IBI_FRAMES, TAIL_STOP_BONUS_PER_SEC,
    TAIL_STOP_MISS_WEIGHT, TAIL_STOP_SILENT_MASS,
};
use super::locks::has_active_grouping_locks;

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

/// Per-term decomposition of the unconstrained DP + written-TS rescore objective.
/// Mirrors `dp_score_decomp.py::decompose_beatgrid_score` along the winning state trace.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DpScoreTerms {
    pub event_logodds: f64,
    pub ibi: f64,
    pub subbeat: f64,
    pub phase: f64,
    pub missed_beat: f64,
    pub grouping: f64,
    pub huber: f64,
    pub rubato_extra: f64,
    pub fermata: f64,
    pub metre_change: f64,
    pub phase_resync: f64,
    pub seed_offset: f64,
    pub tail_stop: f64,
    pub written_ts: f64,
    pub written_ts_change: f64,
    pub total: f64,
    pub per_beat: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct EdgeBaseTerms {
    ev: f64,
    ibi: f64,
    sb: f64,
    ph: f64,
    miss: f64,
    grp: f64,
    metre: f64,
    resync: f64,
    rub_scale: f64,
    ferm_cost: f64,
}

/// Evaluate ANY `BeatGridV2` under the exact unconstrained DP + written-TS objective.
pub fn score_beatgrid_under_emissions<T: FloatElem>(
    grid: &BeatGridV2,
    emissions: &EmissionsView<'_, T>,
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<(f64, f64), ReconcilerError> {
    let terms = score_beatgrid_impl::<false, T>(grid, emissions, config, ibi_prior)?;
    Ok((terms.total, terms.per_beat))
}

/// Evaluate ANY `BeatGridV2` and return exact backpointer-traced per-term DP score contributions.
pub fn decompose_beatgrid_under_emissions<T: FloatElem>(
    grid: &BeatGridV2,
    emissions: &EmissionsView<'_, T>,
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<DpScoreTerms, ReconcilerError> {
    score_beatgrid_impl::<true, T>(grid, emissions, config, ibi_prior)
}

fn score_beatgrid_impl<const TRACK_TERMS: bool, T: FloatElem>(
    grid: &BeatGridV2,
    emissions: &EmissionsView<'_, T>,
    config: &ReconcilerConfig,
    ibi_prior: Option<&[T]>,
) -> Result<DpScoreTerms, ReconcilerError> {
    let n_beats = grid.beats_sec.len();
    let n_frames = emissions.n_frames;
    let n_tok = emissions.n_tok;
    if n_beats == 0 || n_frames < 20 || n_tok == 0 {
        return Ok(DpScoreTerms::default());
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

    // Grouping log-probs match dp.rs: disable soft piece-level prior when grouping locks are active
    let n_wts_opt = if emissions.n_wts_classes > 0 {
        Some(emissions.n_wts_classes)
    } else {
        None
    };
    let has_grp_locks = has_active_grouping_locks(&grid.locks, n_frames, n_wts_opt);
    let (grp_lp, _mean_grp) = compute_grouping_log_probs(
        emissions.grouping_logits,
        n_tok,
        config.apply_grouping_piece_prior && !has_grp_locks,
    );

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
    let grp0 = config.grouping_weight * grp_lp[tok0 * NUM_PULSE_GROUPINGS + m0];
    let seed_off = -0.02 * (f0 as f64 / FRAME_RATE_HZ);
    let sb0 = -sb_end_pen(f0);
    let seed_sc = ev0 + grp0 + seed_off + sb0;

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
    let n_edges = n_beats.saturating_sub(1);
    let mut bp_prev_slot: Vec<[i16; NUM_IBI_BINS * 2]> = if TRACK_TERMS {
        Vec::with_capacity(n_edges)
    } else {
        Vec::new()
    };
    let mut bp_edge_kind: Vec<[u8; NUM_IBI_BINS * 2]> = if TRACK_TERMS {
        Vec::with_capacity(n_edges)
    } else {
        Vec::new()
    };
    let mut bp_edge_dk: Vec<[u8; NUM_IBI_BINS * 2]> = if TRACK_TERMS {
        Vec::with_capacity(n_edges)
    } else {
        Vec::new()
    };
    let mut edge_base_records: Vec<EdgeBaseTerms> = if TRACK_TERMS {
        Vec::with_capacity(n_edges)
    } else {
        Vec::new()
    };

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
        let mut metre_pen = 0.0;
        let mut resync_pen = 0.0;
        if is_db {
            if m_cur != m_prev {
                metre_pen = config.metre_change_cost * (1.0 - 0.20 * chg_p);
            }
            if is_resync {
                resync_pen = if config.phase_resync_cost < 1e8 {
                    config.phase_resync_cost
                } else {
                    9.0
                };
            }
            prev_db_idx = b as isize;
        }
        let bar_pen = metre_pen + resync_pen;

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
        if TRACK_TERMS {
            edge_base_records.push(EdgeBaseTerms {
                ev: ev_term,
                ibi: ibi_term,
                sb: sb_term,
                ph: ph_term,
                miss: -miss_pen,
                grp: grp_term,
                metre: -metre_pen,
                resync: -resync_pen,
                rub_scale: rub_scale_t,
                ferm_cost: -config.fermata_cost,
            });
        }
        let in_norm_range = (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&d);
        let in_ferm_range = (!is_resync) && (MIN_IBI_FRAMES..=MAX_FERMATA_FRAMES).contains(&d);

        let mut next_dp = [f64::NEG_INFINITY; NUM_IBI_BINS * 2];
        let mut prev_slot_row = [-1_i16; NUM_IBI_BINS * 2];
        let mut kind_row = [255_u8; NUM_IBI_BINS * 2];
        let mut dk_row = [0_u8; NUM_IBI_BINS * 2];
        let mut next_any = false;

        for k_prev in 0..NUM_IBI_BINS {
            for ff_prev in 0..2 {
                let slot_prev = k_prev * 2 + ff_prev;
                let cur_sc = dp_st[slot_prev];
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
                                if TRACK_TERMS {
                                    prev_slot_row[slot] = slot_prev as i16;
                                    kind_row[slot] = 0;
                                    dk_row[slot] = dk as u8;
                                }
                                next_any = true;
                            }
                        }
                    } else {
                        let slot = kp * 2;
                        if n_sc > next_dp[slot] {
                            next_dp[slot] = n_sc;
                            if TRACK_TERMS {
                                prev_slot_row[slot] = slot_prev as i16;
                                kind_row[slot] = 0;
                                dk_row[slot] = dk as u8;
                            }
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
                            if TRACK_TERMS {
                                prev_slot_row[slot] = slot_prev as i16;
                                kind_row[slot] = 1;
                                dk_row[slot] = dk as u8;
                            }
                            next_any = true;
                        }
                    }
                }
            }
        }

        if !next_any {
            let mut best_sc_fb = -1e18_f64;
            let mut found_fb = false;
            let mut best_prev_fb = -1_i16;
            let mut best_dk_fb = 0_u8;
            for k_prev in 0..NUM_IBI_BINS {
                for ff_prev in 0..2 {
                    let slot_prev = k_prev * 2 + ff_prev;
                    let cur_sc = dp_st[slot_prev];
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
                        found_fb = true;
                        if TRACK_TERMS {
                            best_prev_fb = slot_prev as i16;
                            best_dk_fb = dk as u8;
                        }
                    }
                }
            }
            let slot = kp * 2;
            if !found_fb {
                return Err(ReconcilerError::InvalidArgument(
                    "DP rescore fallback had no finite predecessor (possible non-finite emissions)"
                        .into(),
                ));
            }
            next_dp[slot] = best_sc_fb;
            if TRACK_TERMS {
                prev_slot_row[slot] = best_prev_fb;
                kind_row[slot] = 2;
                dk_row[slot] = best_dk_fb;
            }
        }
        dp_st = next_dp;
        if TRACK_TERMS {
            bp_prev_slot.push(prev_slot_row);
            bp_edge_kind.push(kind_row);
            bp_edge_dk.push(dk_row);
        }
    }

    let mut best_final_slot: isize = -1;
    let mut total = f64::NEG_INFINITY;
    for (sl, &v) in dp_st.iter().enumerate() {
        if v > total {
            total = v;
            best_final_slot = sl as isize;
        }
    }

    let mut terms = DpScoreTerms::default();
    if TRACK_TERMS {
        terms.event_logodds = ev0;
        terms.grouping = grp0;
        terms.seed_offset = seed_off;
        terms.subbeat = sb0;
        if best_final_slot >= 0 && total > f64::NEG_INFINITY {
            let mut sl = best_final_slot as usize;
            for b_idx in (0..n_edges).rev() {
                let kind = bp_edge_kind[b_idx][sl];
                let dk = bp_edge_dk[b_idx][sl] as usize;
                let rec = edge_base_records[b_idx];
                terms.event_logodds += rec.ev;
                terms.missed_beat += rec.miss;
                terms.metre_change += rec.metre;
                terms.phase_resync += rec.resync;
                if kind == 1 {
                    terms.fermata += rec.ferm_cost;
                } else {
                    terms.ibi += rec.ibi;
                    terms.subbeat += rec.sb;
                    terms.phase += rec.ph;
                    terms.grouping += rec.grp;
                    terms.huber -= smooth_lut[dk];
                    if dk > 3 {
                        terms.rubato_extra -= rec.rub_scale * ((dk - 3) as f64);
                    }
                }
                let prev_sl = bp_prev_slot[b_idx][sl];
                debug_assert!(
                    prev_sl >= 0,
                    "unexpected missing backpointer at edge {b_idx}, slot {sl}"
                );
                if prev_sl < 0 {
                    break;
                }
                sl = prev_sl as usize;
            }
        }
    }
    if total == f64::NEG_INFINITY {
        total = seed_sc;
    }

    let f_end_last = beat_frames[n_beats - 1];
    let f_after = n_frames.min(f_end_last + 4);
    let rem_excess = cs_ev_excess[n_frames] - cs_ev_excess[f_after];
    let rem_sec = (n_frames - f_end_last) as f64 / FRAME_RATE_HZ;
    let tail_val = if rem_excess <= TAIL_STOP_SILENT_MASS {
        TAIL_STOP_BONUS_PER_SEC * rem_sec
    } else {
        -TAIL_STOP_MISS_WEIGHT * (rem_excess - TAIL_STOP_SILENT_MASS)
    };
    total += tail_val;
    if TRACK_TERMS {
        terms.tail_stop = tail_val;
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
                let w_sc = acc / ((t_hi - t_lo) as f64);
                total += w_sc;
                if TRACK_TERMS {
                    terms.written_ts += w_sc;
                }
            }
            if let (Some(pg), Some(pw)) = (prev_bar_g, prev_bar_w) {
                if pg == g_id && pw != w_id {
                    total -= config.written_ts_change_cost;
                    if TRACK_TERMS {
                        terms.written_ts_change -= config.written_ts_change_cost;
                    }
                }
            }
            prev_bar_g = Some(g_id);
            prev_bar_w = Some(w_id);
        }
    }

    terms.total = total;
    terms.per_beat = total / (n_beats.max(1) as f64);
    Ok(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reconcile::config::MIN_IBI_FRAMES;
    use score_domain::grid::BeatGridV2;
    use score_domain::metre::MetreSegment;
    use score_domain::vocabulary::{NUM_EVENT_CLASSES, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS};
    use std::collections::BTreeMap;

    #[test]
    fn decompose_terms_sum_matches_total_and_rejects_nan_fallback() {
        // Build emissions with a clean 0.5s beat pulse (25 frames) plus a long fermata gap
        // and a deliberately abrupt jump to hit normal (0), fermata (1), and fallback (2) edges.
        let n_frames = 400usize;
        let n_tok = n_frames / 2;
        let mut ev = vec![0.02_f32; n_frames * NUM_EVENT_CLASSES];
        for f in 0..n_frames {
            if f % 25 == 0 {
                ev[f * 3 + 1] = 0.70;
                ev[f * 3 + 2] = 0.25;
                ev[f * 3] = 0.05;
            } else {
                ev[f * 3] = 0.96;
            }
        }
        let mut ibi = vec![1e-4_f32; n_frames * NUM_IBI_BINS];
        for f in 0..n_frames {
            ibi[f * NUM_IBI_BINS + 20] = 0.95;
        }
        let sf = vec![0.0_f32; n_frames];
        let grp = vec![0.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        let wts = vec![0.0_f32; n_tok * NUM_WRITTEN_TS];
        let tsch = vec![0.01_f32; n_tok];
        let em = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &tsch,
            phase_sc: None,
            subframe: &sf,
            subbeat_probs: None,
            n_frames,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        // Beats exercising all 3 edge kinds deterministically:
        // - normal (0.5s = 25 frames)
        // - fermata (1.5 -> 2.5 = 50 frames, inside 1.25..=2.55 * 24.8)
        // - fallback (3.0 -> 3.0 + min_dt, jump > max_ibi_delta_bins=1)
        let min_dt = (MIN_IBI_FRAMES as f64) / 50.0;
        let beats = vec![
            0.0,
            0.5,
            1.0,
            1.5,
            2.5, // 1.0s fermata gap (50 frames)
            3.0,
            3.0 + min_dt, // abrupt step > max_ibi_delta_bins=1 -> forces fallback (kind 2)
            3.5 + min_dt,
            4.0 + min_dt,
        ];
        let grid = BeatGridV2::new(
            beats,
            vec![0, 4],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 2,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 0.0,
            }],
            0,
            120.0,
            Vec::new(),
            Vec::new(),
            BTreeMap::new(),
        );
        let cfg = ReconcilerConfig {
            max_ibi_delta_bins: 1, // tighten max_delta so jumping from 0.5s to min_dt forces fallback (kind 2)!
            ..ReconcilerConfig::default()
        };
        let terms = decompose_beatgrid_under_emissions(&grid, &em, &cfg, None).unwrap();
        let (tot_no_track, pb_no_track) = score_beatgrid_under_emissions(&grid, &em, &cfg, None).unwrap();
        assert!((terms.total - tot_no_track).abs() < 1e-12);
        assert!((terms.per_beat - pb_no_track).abs() < 1e-12);
        let sum = terms.event_logodds
            + terms.ibi
            + terms.subbeat
            + terms.phase
            + terms.missed_beat
            + terms.grouping
            + terms.huber
            + terms.rubato_extra
            + terms.fermata
            + terms.metre_change
            + terms.phase_resync
            + terms.seed_offset
            + terms.tail_stop
            + terms.written_ts
            + terms.written_ts_change;
        assert!(
            (sum - terms.total).abs() < 1e-9,
            "DpScoreTerms sum={sum} != total={}",
            terms.total
        );
        assert!(terms.fermata < 0.0, "expected fermata edge penalty to be exercised: {:?}", terms);

        // Non-finite emissions contaminating DP transition must return Err, not -1e18 sentinel.
        let mut ev_nan = ev.clone();
        ev_nan[25 * 3 + 1] = f32::NAN;
        let em_nan = EmissionsView {
            event_probs: &ev_nan,
            ..em
        };
        assert!(decompose_beatgrid_under_emissions(&grid, &em_nan, &cfg, None).is_err());

        // Shipped v1.2.0 config (bs=2, cap=8000, phase=0.80, miss=0.50, anchor=true)
        let cfg_v12 = ReconcilerConfig {
            candidate_block_size: 2,
            max_candidates_per_5min: 8000,
            phase_weight: 0.80,
            missed_beat_weight: 0.50,
            anchor_tempo: true,
            max_ibi_delta_bins: 1,
            ..ReconcilerConfig::default()
        };
        let terms_v12 = decompose_beatgrid_under_emissions(&grid, &em, &cfg_v12, None).unwrap();
        let (tot_v12, pb_v12) = score_beatgrid_under_emissions(&grid, &em, &cfg_v12, None).unwrap();
        assert!((terms_v12.total - tot_v12).abs() < 1e-12);
        assert!((terms_v12.per_beat - pb_v12).abs() < 1e-12);
        assert!(terms_v12.total.is_finite());
    }

    #[test]
    fn locked_grouping_dp_vs_rescore_parity() {
        use crate::reconcile::api::reconcile_beats_topk_with_stats;
        use crate::reconcile::dp::reconcile_dp_core;
        use score_domain::locks::{LockKind, LockValue, UserOverrideLock};

        // Build clean 3-beat bar sequence at 0.5s (25 frames) with strongly skewed grouping logits
        // across time so the piece-level prior materially shifts grp_lp[tok, 1].
        let n_beats = 18usize;
        let n_frames = 500usize;
        let n_tok = n_frames / 2;
        let mut ev = vec![0.0_f32; n_frames * NUM_EVENT_CLASSES];
        for f in 0..n_frames {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        for b in 0..n_beats {
            let f = 20 + b * 25;
            if b % 3 == 0 {
                ev[f * 3] = 0.05;
                ev[f * 3 + 1] = 0.10;
                ev[f * 3 + 2] = 0.85;
            } else {
                ev[f * 3] = 0.08;
                ev[f * 3 + 1] = 0.85;
                ev[f * 3 + 2] = 0.07;
            }
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_frames * NUM_IBI_BINS];
        let pos = 24.0 + 12.0 * (0.5_f64 / 0.625).log2();
        let mut soft = [0.0_f32; NUM_IBI_BINS];
        let mut s = 0.0_f64;
        for (k, slot) in soft.iter_mut().enumerate() {
            let d = (k as f64 - pos) / 0.8;
            let v = (-0.5 * d * d).exp();
            *slot = v as f32;
            s += v;
        }
        for v in &mut soft {
            *v /= s as f32;
        }
        for f in 0..n_frames {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
        }
        let sf = vec![0.0_f32; n_frames];
        let mut grp = vec![-2.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            let base = tok * NUM_PULSE_GROUPINGS;
            if tok < n_tok / 2 {
                grp[base + 1] = 2.0; // 3-sim
                grp[base + 2] = -3.0; // 4-sim
            } else {
                grp[base + 1] = -0.5; // 3-sim
                grp[base + 2] = 4.0; // 4-sim (strongly shifts mean_grp!)
            }
        }
        let wts = vec![0.0_f32; n_tok * NUM_WRITTEN_TS];
        let tsch = vec![0.01_f32; n_tok];
        let em = EmissionsView {
            event_probs: &ev,
            ibi_probs: &ibi,
            subframe: &sf,
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_probs: &tsch,
            phase_sc: None,
            subbeat_probs: None,
            n_frames,
            n_tok,
            n_wts_tok: n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };
        let cfg = ReconcilerConfig {
            apply_grouping_piece_prior: true,
            ..ReconcilerConfig::default()
        };

        // 1. Explicit full-piece grouping lock (3-sim = 1)
        let grp_locks = vec![UserOverrideLock {
            kind: LockKind::Grouping,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Int(1),
        }];
        let (hyps, _stats) =
            reconcile_beats_topk_with_stats(&em, None, 1, &grp_locks, &cfg, None, true).unwrap();
        let grid = &hyps[0].grid;
        let dp_out = reconcile_dp_core(
            &ev,
            &ibi,
            &sf,
            &grp,
            &tsch,
            None,
            None,
            n_frames,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[(0, n_frames, 1)],
            &[],
            None,
            &cfg,
        )
        .unwrap();
        let terms = decompose_beatgrid_under_emissions(grid, &em, &cfg, None).unwrap();
        let comp_score = grid.debug["comparable_dp_score"];
        assert!((comp_score - terms.total).abs() < 1e-12);
        let dp_part = terms.total - terms.written_ts - terms.written_ts_change;
        assert!(
            (dp_part - dp_out.dp_score).abs() < 1e-9,
            "locked-grouping rescore dp_part={dp_part} != dp_out.dp_score={}",
            dp_out.dp_score
        );

        // Stripping locks with apply_grouping_piece_prior=false matches the locked score identically;
        // stripping locks with apply_grouping_piece_prior=true diverges materially (proves #17 fixed).
        let mut unlocked_grid = grid.clone();
        unlocked_grid.locks.clear();
        let cfg_no_prior = ReconcilerConfig {
            apply_grouping_piece_prior: false,
            ..cfg
        };
        let (tot_no_prior, _) =
            score_beatgrid_under_emissions(&unlocked_grid, &em, &cfg_no_prior, None).unwrap();
        let (tot_with_prior, _) =
            score_beatgrid_under_emissions(&unlocked_grid, &em, &cfg, None).unwrap();
        assert!((comp_score - tot_no_prior).abs() < 1e-12);
        assert!(
            (comp_score - tot_with_prior).abs() > 0.1,
            "expected piece prior to shift skewed grouping score: comp={comp_score}, with_prior={tot_with_prior}"
        );

        // 2. Implied grouping lock via WrittenTs(3/4 = 1) matches dp_score; WrittenTs("other" = 17) does not lock.
        let wts_locks = vec![UserOverrideLock {
            kind: LockKind::WrittenTs,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Int(1),
        }];
        assert!(has_active_grouping_locks(&wts_locks, n_frames, Some(NUM_WRITTEN_TS)));
        let (wts_hyps, _) =
            reconcile_beats_topk_with_stats(&em, None, 1, &wts_locks, &cfg, None, true).unwrap();
        let wts_terms = decompose_beatgrid_under_emissions(&wts_hyps[0].grid, &em, &cfg, None).unwrap();
        let wts_dp_part = wts_terms.total - wts_terms.written_ts - wts_terms.written_ts_change;
        assert!((wts_hyps[0].grid.debug["comparable_dp_score"] - wts_terms.total).abs() < 1e-12);
        assert!((wts_dp_part - dp_out.dp_score).abs() < 1e-9);

        let other_locks = vec![UserOverrideLock {
            kind: LockKind::WrittenTs,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Int(17),
        }];
        assert!(!has_active_grouping_locks(&other_locks, n_frames, Some(NUM_WRITTEN_TS)));
    }
}

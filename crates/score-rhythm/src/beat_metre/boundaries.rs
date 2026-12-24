//! Non-smeared per-beat note onset statistics and local compound<->simple boundary refinement.

use std::collections::BTreeSet;

use score_domain::events::NoteEvent;
use score_domain::numeric::{cmp_f64_numpy, median_f64, searchsorted_left};
use score_domain::vocabulary::{PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_IS_COMPOUND};

use super::predictions::{pickup_phase, PhaseEmissionTable};

/// Non-smeared per-beat note onset summary vectors used for boundary refinement.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalBeatOnsetStats {
    pub subdiv: Vec<f64>,
    pub log_ibi: Vec<f64>,
    pub atk_cnt: Vec<f64>,
    pub bass_cnt: Vec<f64>,
}

/// Split bar-level grouping IDs into contiguous `(start_bar, end_bar, grouping_id)` runs.
pub fn contiguous_bar_runs(bar_groupings: &[usize]) -> Vec<(usize, usize, usize)> {
    if bar_groupings.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut cur_s = 0usize;
    let mut cur_g = bar_groupings[0];
    for (b, &g_b) in bar_groupings.iter().enumerate().skip(1) {
        if g_b != cur_g {
            runs.push((cur_s, b, cur_g));
            cur_s = b;
            cur_g = g_b;
        }
    }
    runs.push((cur_s, bar_groupings.len(), cur_g));
    runs
}

/// Compute per-beat non-smeared note onset statistics `(subdiv_cmp_minus_sim, log_ibi, atk_cnt, bass_cnt)`.
pub fn extract_local_beat_onset_stats(
    beats_sec: &[f64],
    notes: &[NoteEvent],
) -> LocalBeatOnsetStats {
    let n_b = beats_sec.len();
    if n_b == 0 {
        return LocalBeatOnsetStats {
            subdiv: Vec::new(),
            log_ibi: Vec::new(),
            atk_cnt: Vec::new(),
            bass_cnt: Vec::new(),
        };
    }

    let med_ibi = if n_b >= 2 {
        let diffs: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
        median_f64(&diffs).unwrap_or(0.5).max(0.05)
    } else {
        0.5
    };
    let mut b_end = Vec::with_capacity(n_b);
    if n_b >= 2 {
        b_end.extend_from_slice(&beats_sec[1..]);
    }
    b_end.push(beats_sec[n_b - 1] + med_ibi);

    let mut ibi_arr = Vec::with_capacity(n_b);
    let mut log_ibi = Vec::with_capacity(n_b);
    for i in 0..n_b {
        let ibi = (b_end[i] - beats_sec[i]).max(0.05);
        ibi_arr.push(ibi);
        log_ibi.push(ibi.ln());
    }

    let mut subdiv = vec![0.0_f64; n_b];
    let mut atk_cnt = vec![0.0_f64; n_b];
    let mut bass_cnt = vec![0.0_f64; n_b];
    if notes.is_empty() {
        return LocalBeatOnsetStats {
            subdiv,
            log_ibi,
            atk_cnt,
            bass_cnt,
        };
    }

    let mut raw_pairs: Vec<(f64, i32)> = notes.iter().map(|n| (n.onset_sec, n.pitch)).collect();
    raw_pairs.sort_by(|a, b| cmp_f64_numpy(a.0, b.0).then_with(|| a.1.cmp(&b.1)));

    let mut atk_times = Vec::new();
    let mut atk_bass = Vec::new();
    let mut cur_t = raw_pairs[0].0;
    let mut cur_bass = raw_pairs[0].1 <= 59;
    for &(on_t, p) in raw_pairs.iter().skip(1) {
        if on_t - cur_t <= 0.020 {
            if p <= 59 {
                cur_bass = true;
            }
        } else {
            atk_times.push(cur_t);
            atk_bass.push(cur_bass);
            cur_t = on_t;
            cur_bass = p <= 59;
        }
    }
    atk_times.push(cur_t);
    atk_bass.push(cur_bass);

    let mut cut_t = Vec::with_capacity(n_b + 1);
    cut_t.push(beats_sec[0] - (0.06 * ibi_arr[0]).min(0.03));
    for k in 1..n_b {
        let tol_k = (0.06 * ibi_arr[k - 1].min(ibi_arr[k])).min(0.03);
        cut_t.push(beats_sec[k] - tol_k);
    }
    cut_t.push(b_end[n_b - 1] - (0.06 * ibi_arr[n_b - 1]).min(0.03));
    let cut_idxs: Vec<usize> = cut_t
        .iter()
        .map(|&ct| searchsorted_left(&atk_times, ct))
        .collect();

    let tri_pts = [1.0 / 3.0, 2.0 / 3.0];
    let dup_pts = [0.25, 0.50, 0.75];
    let sex_pts = [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0];
    let sex_edge_pts = [1.0 / 6.0, 5.0 / 6.0];
    let oct_pts = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];

    for i in 0..n_b {
        let t0 = beats_sec[i];
        let ibi = ibi_arr[i];
        let lo = cut_idxs[i];
        let hi = cut_idxs[i + 1];
        if hi <= lo {
            continue;
        }
        atk_cnt[i] = (hi - lo) as f64;
        bass_cnt[i] = atk_bass[lo..hi].iter().filter(|&&b| b).count() as f64;

        let off: Vec<f64> = atk_times[lo..hi]
            .iter()
            .map(|&t| (t - t0) / ibi)
            .filter(|&r| (0.08..=0.92).contains(&r))
            .collect();
        if off.is_empty() {
            continue;
        }

        let inv_n = 1.0 / (off.len() as f64);
        let mean_min_dist = |pts: &[f64]| -> f64 {
            off.iter()
                .map(|&r| {
                    pts.iter()
                        .map(|&p| (r - p).abs())
                        .fold(f64::INFINITY, f64::min)
                })
                .sum::<f64>()
                * inv_n
        };
        let frac_within = |pts: &[f64], tol: f64| -> f64 {
            off.iter()
                .filter(|&&r| {
                    pts.iter()
                        .map(|&p| (r - p).abs())
                        .fold(f64::INFINITY, f64::min)
                        <= tol
                })
                .count() as f64
                * inv_n
        };

        let tri_hit = frac_within(&tri_pts, 0.07);
        let dup_hit = frac_within(&dup_pts, 0.07);
        let mut sc = tri_hit - dup_hit;
        if off.len() >= 4 {
            let err6 = mean_min_dist(&sex_pts);
            let err4 = mean_min_dist(&dup_pts);
            let err8 = mean_min_dist(&oct_pts);
            let sixth_edge = frac_within(&sex_edge_pts, 0.055);
            if (err6 + 0.01 < err4.min(err8)) && sixth_edge >= 0.20 {
                sc = sc.max((2.0 * (err4 - err6) / 0.06).min(1.0));
            }
        }
        subdiv[i] = sc.clamp(-1.0, 1.0);
    }

    LocalBeatOnsetStats {
        subdiv,
        log_ibi,
        atk_cnt,
        bass_cnt,
    }
}

struct WindowBeatScores {
    assign_l: Vec<f64>,
    assign_r: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn compute_window_beat_scores(
    beat_w_lo: usize,
    beat_w_hi: usize,
    s_left: usize,
    w_lo: usize,
    w_hi: usize,
    e_right: usize,
    g_left: usize,
    g_right: usize,
    dbs: &[usize],
    n_b: usize,
    grp_lp: &[f64],
    n_gc: usize,
    stats: &LocalBeatOnsetStats,
    grouping_weight: f64,
) -> WindowBeatScores {
    let cmp_l = if PULSE_GROUPING_IS_COMPOUND[g_left] {
        1.0
    } else {
        -1.0
    };
    let cmp_r = if PULSE_GROUPING_IS_COMPOUND[g_right] {
        1.0
    } else {
        -1.0
    };

    let l_anchor_s = dbs[s_left.max(w_lo.saturating_sub(8))];
    let l_anchor_e = beat_w_lo;
    let r_anchor_s = beat_w_hi;
    let r_anchor_e = if e_right > w_hi + 8 {
        dbs[w_hi + 8]
    } else if e_right < dbs.len() {
        dbs[e_right]
    } else {
        n_b
    };
    let has_anchors = l_anchor_e > l_anchor_s && r_anchor_e > r_anchor_s;
    let (med_ibi_l, med_ibi_r, med_atk_l, med_atk_r, med_bass_l, med_bass_r, d_ibi, d_atk, d_bass) =
        if has_anchors {
            let mil = median_f64(&stats.log_ibi[l_anchor_s..l_anchor_e]).unwrap_or(0.0);
            let mir = median_f64(&stats.log_ibi[r_anchor_s..r_anchor_e]).unwrap_or(0.0);
            let mal = median_f64(&stats.atk_cnt[l_anchor_s..l_anchor_e]).unwrap_or(0.0);
            let mar = median_f64(&stats.atk_cnt[r_anchor_s..r_anchor_e]).unwrap_or(0.0);
            let mbl = median_f64(&stats.bass_cnt[l_anchor_s..l_anchor_e]).unwrap_or(0.0);
            let mbr = median_f64(&stats.bass_cnt[r_anchor_s..r_anchor_e]).unwrap_or(0.0);
            (
                mil,
                mir,
                mal,
                mar,
                mbl,
                mbr,
                (mil - mir).abs(),
                (mal - mar).abs(),
                (mbl - mbr).abs(),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    let len = beat_w_hi - beat_w_lo;
    let mut assign_l = Vec::with_capacity(len);
    let mut assign_r = Vec::with_capacity(len);
    for i in beat_w_lo..beat_w_hi {
        let mut sl = grouping_weight * grp_lp[i * n_gc + g_left] + 1.5 * cmp_l * stats.subdiv[i];
        let mut sr = grouping_weight * grp_lp[i * n_gc + g_right] + 1.5 * cmp_r * stats.subdiv[i];
        if has_anchors {
            if d_ibi > 0.18 {
                let diff_ibi = (stats.log_ibi[i] - med_ibi_r).abs() - (stats.log_ibi[i] - med_ibi_l).abs();
                let t_ibi = 1.2 * diff_ibi.clamp(-0.6, 0.6);
                sl += t_ibi;
                sr -= t_ibi;
            }
            if d_atk > 0.7 {
                let diff_atk = ((stats.atk_cnt[i] - med_atk_r).abs() - (stats.atk_cnt[i] - med_atk_l).abs())
                    / d_atk.max(1.0);
                let t_atk = 0.9 * diff_atk.clamp(-0.6, 0.6);
                sl += t_atk;
                sr -= t_atk;
            }
            if d_bass > 0.4 {
                let diff_bass = ((stats.bass_cnt[i] - med_bass_r).abs()
                    - (stats.bass_cnt[i] - med_bass_l).abs())
                    / d_bass.max(0.5);
                let t_bass = 0.7 * diff_bass.clamp(-0.6, 0.6);
                sl += t_bass;
                sr -= t_bass;
            }
        }
        assign_l.push(sl);
        assign_r.push(sr);
    }
    WindowBeatScores { assign_l, assign_r }
}

#[allow(clippy::too_many_arguments)]
fn score_boundary_window(
    cand_dbs: &[usize],
    cand_grps: &[usize],
    cut_beat: usize,
    beat_w_lo: usize,
    beat_w_hi: usize,
    g_left: usize,
    g_right: usize,
    bpb_l: usize,
    bpb_r: usize,
    scores: &WindowBeatScores,
    eff_switch_cost: Option<&[f64]>,
    phase_tbl: &PhaseEmissionTable,
    downbeat_weight: f64,
    incomp_cost: f64,
    bar_phase_resync_cost: f64,
    relax_cur: Option<&[bool]>,
) -> f64 {
    let mut sc = 0.0_f64;
    if let Some(esc) = eff_switch_cost {
        if cut_beat < esc.len() {
            sc -= esc[cut_beat];
        }
    }
    if let Some(&db0) = cand_dbs.first() {
        if beat_w_lo < db0 {
            let is_left0 = cand_grps[0] == g_left;
            let bpb0 = if is_left0 { bpb_l } else { bpb_r }.max(1);
            for i in beat_w_lo..db0 {
                let off_i = i - beat_w_lo;
                sc += if is_left0 {
                    scores.assign_l[off_i]
                } else {
                    scores.assign_r[off_i]
                };
                let ph = pickup_phase(i, db0, bpb0);
                sc += downbeat_weight * phase_tbl.emission(i, ph, bpb0);
            }
        }
    }
    for (j, &db_s) in cand_dbs.iter().enumerate() {
        let db_e = if j + 1 < cand_dbs.len() {
            cand_dbs[j + 1]
        } else {
            beat_w_hi
        };
        let is_left = cand_grps[j] == g_left;
        let exp_bpb = if is_left { bpb_l } else { bpb_r };
        let is_relaxed = relax_cur.is_some_and(|r| db_e < r.len() && r[db_e]);
        if db_e - db_s != exp_bpb && !is_relaxed {
            let next_g = cand_grps.get(j + 1).copied().unwrap_or(g_right);
            if cand_grps[j] == next_g {
                sc -= super::grouping::same_grouping_incomp_penalty(
                    bar_phase_resync_cost,
                    incomp_cost,
                );
            } else {
                sc -= incomp_cost;
            }
        }
        for i in db_s..db_e {
            let off_i = i - beat_w_lo;
            sc += if is_left {
                scores.assign_l[off_i]
            } else {
                scores.assign_r[off_i]
            };
            sc += downbeat_weight * phase_tbl.emission(i, i - db_s, exp_bpb);
        }
    }
    sc
}

/// Locally refine compound<->simple grouping change boundaries using non-smeared note onsets.
#[allow(clippy::too_many_arguments)]
pub fn refine_metre_boundaries_locally(
    downbeat_indices: &[usize],
    bar_groupings: &[usize],
    beats_sec: &[f64],
    grp_lp: &[f64],
    n_gc: usize,
    log_db: &[f64],
    log_not_db: &[f64],
    notes: Option<&[NoteEvent]>,
    local_onset_stats: Option<&LocalBeatOnsetStats>,
    eff_switch_cost: Option<&[f64]>,
    grouping_weight: f64,
    downbeat_weight: f64,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    max_shift_bars: usize,
    min_score_margin: f64,
    locked_db_beats: Option<&BTreeSet<usize>>,
    beat_allowed_groupings: Option<&[BTreeSet<usize>]>,
    force_db_boundaries: Option<&[bool]>,
    beat_locked_wts: Option<&[BTreeSet<usize>]>,
) -> (Vec<usize>, Vec<usize>) {
    let phase_tbl = PhaseEmissionTable::from_binary(log_db.to_vec(), log_not_db.to_vec());
    refine_metre_boundaries_locally_with_relax(
        downbeat_indices,
        bar_groupings,
        beats_sec,
        grp_lp,
        n_gc,
        &phase_tbl,
        notes,
        local_onset_stats,
        eff_switch_cost,
        grouping_weight,
        downbeat_weight,
        incomplete_bar_switch_cost,
        bar_phase_resync_cost,
        max_shift_bars,
        min_score_margin,
        locked_db_beats,
        beat_allowed_groupings,
        force_db_boundaries,
        beat_locked_wts,
        None,
    )
}

/// Locally refine compound<->simple grouping change boundaries with optional full relax mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_metre_boundaries_locally_with_relax(
    downbeat_indices: &[usize],
    bar_groupings: &[usize],
    beats_sec: &[f64],
    grp_lp: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    notes: Option<&[NoteEvent]>,
    local_onset_stats: Option<&LocalBeatOnsetStats>,
    eff_switch_cost: Option<&[f64]>,
    grouping_weight: f64,
    downbeat_weight: f64,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    max_shift_bars: usize,
    min_score_margin: f64,
    locked_db_beats: Option<&BTreeSet<usize>>,
    beat_allowed_groupings: Option<&[BTreeSet<usize>]>,
    force_db_boundaries: Option<&[bool]>,
    beat_locked_wts: Option<&[BTreeSet<usize>]>,
    relax_mask: Option<&[bool]>,
) -> (Vec<usize>, Vec<usize>) {
    let mut dbs = downbeat_indices.to_vec();
    let mut grps = bar_groupings.to_vec();
    let n_b = beats_sec.len();
    let owned_relax: Vec<bool>;
    let relax_cur_slice: &[bool] = match relax_mask {
        Some(r) => r,
        None => {
            let mut r = vec![false; n_b];
            if let Some(ldb) = locked_db_beats {
                for &x in ldb {
                    if x < n_b {
                        r[x] = true;
                    }
                }
            }
            if let Some(fdb) = force_db_boundaries {
                for (i, &v) in fdb.iter().take(n_b).enumerate() {
                    if v {
                        r[i] = true;
                    }
                }
            }
            owned_relax = r;
            &owned_relax
        }
    };
    let has_stats = local_onset_stats.is_some_and(|s| s.subdiv.len() == n_b);
    let has_notes = notes.is_some_and(|ns| !ns.is_empty());
    if (!has_notes && !has_stats)
        || max_shift_bars == 0
        || dbs.len() < 3
        || dbs.len() != grps.len()
        || n_b < 4
    {
        return (dbs, grps);
    }

    let owned_stats;
    let stats: &LocalBeatOnsetStats = match local_onset_stats.filter(|_| has_stats) {
        Some(s) => s,
        None => {
            owned_stats = extract_local_beat_onset_stats(beats_sec, notes.unwrap_or(&[]));
            &owned_stats
        }
    };
    let shift_w = max_shift_bars.max(1);

    let mut r_idx = 0usize;
    loop {
        let runs = contiguous_bar_runs(&grps);
        if r_idx + 1 >= runs.len() {
            break;
        }
        let (s_left, b_chg, g_left) = runs[r_idx];
        let (_, e_right, g_right) = runs[r_idx + 1];
        r_idx += 1;

        if PULSE_GROUPING_IS_COMPOUND[g_left] == PULSE_GROUPING_IS_COMPOUND[g_right] {
            continue;
        }
        let w_lo = (s_left + 1).max(b_chg.saturating_sub(shift_w));
        let w_hi = (e_right - 1).min(b_chg + shift_w);
        if w_lo >= w_hi {
            continue;
        }
        let beat_w_lo = dbs[w_lo];
        let beat_w_hi = dbs[w_hi];
        if beat_w_lo >= beat_w_hi {
            continue;
        }

        let bpb_l = PULSE_GROUPING_BEATS_PER_BAR[g_left] as usize;
        let bpb_r = PULSE_GROUPING_BEATS_PER_BAR[g_right] as usize;
        let scores = compute_window_beat_scores(
            beat_w_lo,
            beat_w_hi,
            s_left,
            w_lo,
            w_hi,
            e_right,
            g_left,
            g_right,
            &dbs,
            n_b,
            grp_lp,
            n_gc,
            stats,
            grouping_weight,
        );

        let base_dbs = dbs[w_lo..w_hi].to_vec();
        let base_grps = grps[w_lo..w_hi].to_vec();
        let base_cut = if b_chg < dbs.len() { dbs[b_chg] } else { beat_w_hi };
        let base_sc = score_boundary_window(
            &base_dbs,
            &base_grps,
            base_cut,
            beat_w_lo,
            beat_w_hi,
            g_left,
            g_right,
            bpb_l,
            bpb_r,
            &scores,
            eff_switch_cost,
            phase_tbl,
            downbeat_weight,
            incomplete_bar_switch_cost,
            bar_phase_resync_cost,
            Some(relax_cur_slice),
        );
        let mut best_sc = base_sc;
        let mut best_dbs = base_dbs.clone();
        let mut best_grps = base_grps.clone();

        let mut candidates: Vec<(Vec<usize>, Vec<usize>, usize)> = Vec::new();
        if bpb_l == bpb_r {
            for b_cut in w_lo..=w_hi {
                let mut c_grps = vec![g_left; b_cut - w_lo];
                c_grps.extend(std::iter::repeat_n(g_right, w_hi - b_cut));
                let cb = if b_cut < dbs.len() { dbs[b_cut] } else { beat_w_hi };
                candidates.push((base_dbs.clone(), c_grps, cb));
            }
        } else {
            for cut_b in beat_w_lo..=beat_w_hi {
                if cut_b < beat_w_hi && (beat_w_hi - cut_b) % bpb_r != 0 {
                    continue;
                }
                let l_dbs: Vec<usize> = (beat_w_lo..cut_b).step_by(bpb_l).collect();
                let r_dbs: Vec<usize> = (cut_b..beat_w_hi).step_by(bpb_r).collect();
                let mut c_grps = vec![g_left; l_dbs.len()];
                c_grps.extend(std::iter::repeat_n(g_right, r_dbs.len()));
                let mut c_dbs = l_dbs;
                c_dbs.extend(r_dbs);
                candidates.push((c_dbs, c_grps, cut_b));
            }
        }

        let mut req_dbs_win: BTreeSet<usize> = BTreeSet::new();
        if let Some(ldb) = locked_db_beats {
            for &x in ldb {
                if beat_w_lo <= x && x < beat_w_hi {
                    req_dbs_win.insert(x);
                }
            }
        }
        if let Some(fdb) = force_db_boundaries {
            for i in beat_w_lo..beat_w_hi {
                if fdb[i] {
                    req_dbs_win.insert(i);
                }
            }
        }

        for (c_dbs, c_grps, c_cut) in candidates {
            if c_dbs.is_empty() || (c_dbs == base_dbs && c_grps == base_grps) {
                continue;
            }
            if !req_dbs_win.iter().all(|r| c_dbs.contains(r)) {
                continue;
            }
            if beat_allowed_groupings.is_some() || beat_locked_wts.is_some() {
                let mut valid_g = true;
                for (j, &db_s) in c_dbs.iter().enumerate() {
                    let k_start = if w_lo == 0 && j == 0 && db_s > 0 { 0 } else { db_s };
                    let db_e = if j + 1 < c_dbs.len() {
                        c_dbs[j + 1]
                    } else {
                        beat_w_hi
                    };
                    let g_bar = c_grps[j];
                    let mut bar_wts: BTreeSet<usize> = BTreeSet::new();
                    for i in k_start..db_e {
                        if let Some(bag) = beat_allowed_groupings {
                            if !bag[i].contains(&g_bar) {
                                valid_g = false;
                                break;
                            }
                        }
                        if let Some(blw) = beat_locked_wts {
                            bar_wts.extend(blw[i].iter().copied());
                            if bar_wts.len() > 1 {
                                valid_g = false;
                                break;
                            }
                        }
                    }
                    if !valid_g {
                        break;
                    }
                }
                if !valid_g {
                    continue;
                }
            }
            let c_sc = score_boundary_window(
                &c_dbs,
                &c_grps,
                c_cut,
                beat_w_lo,
                beat_w_hi,
                g_left,
                g_right,
                bpb_l,
                bpb_r,
                &scores,
                eff_switch_cost,
                phase_tbl,
                downbeat_weight,
                incomplete_bar_switch_cost,
                bar_phase_resync_cost,
                Some(relax_cur_slice),
            );
            if c_sc > best_sc {
                best_sc = c_sc;
                best_dbs = c_dbs;
                best_grps = c_grps;
            }
        }

        if best_sc > base_sc + min_score_margin && (best_dbs != base_dbs || best_grps != base_grps) {
            dbs.splice(w_lo..w_hi, best_dbs);
            grps.splice(w_lo..w_hi, best_grps);
        }
    }

    (dbs, grps)
}

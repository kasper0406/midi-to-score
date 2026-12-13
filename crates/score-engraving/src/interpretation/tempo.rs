//! Tempo segmentation (delayed-PELT in log quarter-BPM), metronome formatting, and per-measure resolution.

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::TimeSignature;
use score_domain::grid::BeatGridV2;
use score_domain::numeric::{median_f64, round_ties_even};

use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::{beat_to_sec_with, GridInput, UnfoldedLayout};

/// Lookup 0-based bar `quarters_per_beat` from half-open `(start_bar, end_bar, qpb)` segments.
pub fn lookup_bar_qpb(
    bar_0based: i32,
    default_qpb: f64,
    qpb_segments: Option<&[(i32, i32, f64)]>,
) -> f64 {
    let Some(segs) = qpb_segments else {
        return default_qpb.max(0.0625);
    };
    if segs.is_empty() {
        return default_qpb.max(0.0625);
    }
    for &(s_b, e_b, seg_q) in segs {
        if s_b <= bar_0based && bar_0based < e_b {
            return seg_q.max(0.0625);
        }
    }
    segs[segs.len() - 1].2.max(0.0625)
}

/// Return `(musicxml_beat_unit, dotted)` for the active metrical pulse duration.
pub fn metronome_beat_unit(ts: TimeSignature, qpb: Option<f64>) -> (&'static str, bool) {
    let q = match qpb {
        Some(v) if v > 0.0 => v,
        _ => ts.quarters_per_beat(),
    };
    const CANDIDATES: [(f64, (&str, bool)); 9] = [
        (4.0, ("whole", false)),
        (3.0, ("half", true)),
        (2.0, ("half", false)),
        (1.5, ("quarter", true)),
        (1.0, ("quarter", false)),
        (0.75, ("eighth", true)),
        (0.5, ("eighth", false)),
        (0.375, ("16th", true)),
        (0.25, ("16th", false)),
    ];
    for &(ref_q, spec) in &CANDIDATES {
        if (q - ref_q).abs() <= 1e-3 {
            return spec;
        }
    }
    if ts.is_compound() {
        if ts.denominator == 16 {
            ("eighth", true)
        } else {
            ("quarter", true)
        }
    } else if ts.denominator == 2 {
        ("half", false)
    } else if ts.denominator == 8 {
        ("eighth", false)
    } else if ts.denominator == 16 {
        ("16th", false)
    } else {
        ("quarter", false)
    }
}

/// Format MusicXML `<sound tempo=...>` in quarter-notes/min without double-rounding.
pub fn format_sound_tempo(beat_bpm: f64, qpb: f64) -> String {
    let clamped = (beat_bpm * qpb).clamp(5.0, 1200.0);
    let rounded_str = format!("{clamped:.2}");
    let val: f64 = rounded_str.parse().unwrap_or(clamped);
    let val_round = round_ties_even(val);
    if (val - val_round).abs() < 1e-6 {
        format!("{}", val_round as i64)
    } else {
        rounded_str
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Resolve tempo BPM for `bar_0based` from half-open tempo segments clipped to `[20, 300]`.
pub fn tempo_for_bar(
    bar_0based: i32,
    default_bpm: f64,
    tempo_segments: Option<&[(i32, i32, f64)]>,
) -> f64 {
    let Some(segs) = tempo_segments else {
        return default_bpm.clamp(20.0, 300.0);
    };
    if segs.is_empty() {
        return default_bpm.clamp(20.0, 300.0);
    }
    for &(s_b, e_b, seg_bpm) in segs {
        if s_b <= bar_0based && bar_0based < e_b {
            return seg_bpm.clamp(20.0, 300.0);
        }
    }
    segs[segs.len() - 1].2.clamp(20.0, 300.0)
}

#[inline]
fn median_slice_or(vals: &[f64], fallback: f64) -> f64 {
    median_f64(vals).unwrap_or(fallback)
}

/// Optimal 1D delayed-PELT segmentation in log quarter-BPM with rubato/fermata rejection.
pub fn segment_log_tempo_runs(
    bar_qbpm: &[f64],
    min_segment_bars: usize,
    min_rel_jump: f64,
    l2_penalty: f64,
    require_smooth_edge: bool,
) -> Vec<(usize, usize)> {
    let n_bars = bar_qbpm.len();
    if n_bars == 0 {
        return Vec::new();
    }
    let l = min_segment_bars.max(1);
    if n_bars < 2 * l {
        return vec![(0, n_bars)];
    }

    let mut smooth_qbpm = bar_qbpm.to_vec();
    if n_bars >= 3 {
        smooth_qbpm[0] = median_slice_or(&bar_qbpm[0..3], bar_qbpm[0]);
        for b in 1..(n_bars - 1) {
            smooth_qbpm[b] = median_slice_or(&bar_qbpm[(b - 1)..=(b + 1)], bar_qbpm[b]);
        }
        smooth_qbpm[n_bars - 1] =
            median_slice_or(&bar_qbpm[(n_bars - 3)..n_bars], bar_qbpm[n_bars - 1]);
    }

    let mut p1 = vec![0.0_f64; n_bars + 1];
    let mut p2 = vec![0.0_f64; n_bars + 1];
    for i in 0..n_bars {
        let y = smooth_qbpm[i].max(1e-3).ln();
        p1[i + 1] = p1[i] + y;
        p2[i + 1] = p2[i] + y * y;
    }

    let seg_sse = |a: usize, b: usize| -> f64 {
        let cnt = b.saturating_sub(a);
        if cnt <= 1 {
            return 0.0;
        }
        let s1 = p1[b] - p1[a];
        let s2 = p2[b] - p2[a];
        (s2 - (s1 * s1) / (cnt as f64)).max(0.0)
    };

    let pen = l2_penalty.max(0.0);
    if seg_sse(0, n_bars) <= pen + 1e-12 {
        return vec![(0, n_bars)];
    }

    let inf = 1e18_f64;
    let mut dp = vec![inf; n_bars + 1];
    let mut prev_idx = vec![-1isize; n_bars + 1];
    dp[0] = -pen;

    let mut cand_starts = vec![0usize];
    for b in l..=n_bars {
        if b >= 2 * l {
            let k = b - l;
            if dp[k] < inf * 0.5 {
                cand_starts.retain(|&s| (dp[s] + seg_sse(s, k)) <= (dp[k] + 1e-12));
                cand_starts.push(k);
            }
        }
        let mut best_pos = 0usize;
        let mut best_cost = f64::INFINITY;
        for (idx, &s) in cand_starts.iter().enumerate() {
            let cost = dp[s] + seg_sse(s, b) + pen;
            if cost < best_cost {
                best_cost = cost;
                best_pos = idx;
            }
        }
        dp[b] = best_cost;
        prev_idx[b] = cand_starts[best_pos] as isize;
    }

    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut cur = n_bars;
    while cur > 0 {
        let a = prev_idx[cur];
        if a < 0 {
            segs = vec![(0, n_bars)];
            break;
        }
        let au = a as usize;
        segs.push((au, cur));
        cur = au;
    }
    segs.reverse();

    let min_ratio = 1.0 + min_rel_jump.max(0.0);
    let min_local_ratio = 1.0 + 0.65 * min_rel_jump.max(0.0);
    while segs.len() > 1 {
        let meds: Vec<f64> = segs
            .iter()
            .map(|&(s, e)| median_slice_or(&bar_qbpm[s..e], bar_qbpm[s]))
            .collect();
        let mut best_i: Option<usize> = None;
        let mut best_dsse = inf;
        for i in 0..(segs.len() - 1) {
            let (s0, e0) = segs[i];
            let (s1, e1) = segs[i + 1];
            let lo_m = meds[i].min(meds[i + 1]);
            let hi_m = meds[i].max(meds[i + 1]);
            let ratio = hi_m / lo_m.max(1e-6);
            let loc_l = median_slice_or(&bar_qbpm[s0.max(e0.saturating_sub(2))..e0], bar_qbpm[e0 - 1]);
            let loc_r = median_slice_or(&bar_qbpm[s1..e1.min(s1 + 2)], bar_qbpm[s1]);
            let local_ratio = loc_l.max(loc_r) / loc_l.min(loc_r).max(1e-6);
            let edge_l = smooth_qbpm[e0 - 1];
            let edge_r = smooth_qbpm[s1];
            let edge_ratio = edge_l.max(edge_r) / edge_l.min(edge_r).max(1e-6);
            if ratio < min_ratio
                || local_ratio < min_local_ratio
                || (require_smooth_edge && edge_ratio < min_ratio)
            {
                let dsse = seg_sse(s0, e1) - (seg_sse(s0, e0) + seg_sse(s1, e1));
                if dsse < best_dsse - 1e-12 {
                    best_dsse = dsse;
                    best_i = Some(i);
                }
            }
        }
        let Some(bi) = best_i else {
            break;
        };
        let merged = (segs[bi].0, segs[bi + 1].1);
        segs.splice(bi..=(bi + 1), std::iter::once(merged));
    }

    segs
}

/// Detect sustained mid-piece section tempo changes from a `BeatGrid` or `BeatGridV2`.
pub fn estimate_tempo_segments(
    grid: &GridInput<'_>,
    min_segment_bars: usize,
    min_rel_jump: f64,
    l2_penalty: f64,
    metre_qpb_segments: Option<&[(i32, i32, f64)]>,
) -> Vec<(i32, i32, f64)> {
    let raw_bpm = grid.tempo_bpm_median;
    let default_bpm = if raw_bpm.is_finite() {
        raw_bpm.clamp(20.0, 300.0)
    } else {
        120.0
    };
    let default_ts = grid.time_signature;

    let qpb_segs: Vec<(i32, i32, f64)> = if let Some(mqs) = metre_qpb_segments {
        mqs.iter()
            .map(|&(s, e, q)| (s, e, q.max(0.0625)))
            .collect()
    } else if let Some(gv2) = grid.grid_v2.filter(|g| !g.metre_segments.is_empty()) {
        gv2.metre_segments
            .iter()
            .map(|seg| (seg.start_bar, seg.end_bar, seg.quarters_per_beat.max(0.0625)))
            .collect()
    } else {
        vec![(0, 1_000_000, default_ts.quarters_per_beat().max(0.0625))]
    };

    let n_beats = grid.beats_sec.len();
    let mut valid_dbs: Vec<usize> = {
        let mut set = BTreeSet::new();
        for &idx in grid.downbeat_indices {
            if idx < n_beats {
                set.insert(idx);
            }
        }
        set.into_iter().collect()
    };

    if n_beats < 2 {
        return vec![(0, valid_dbs.len().max(1) as i32, default_bpm)];
    }

    if valid_dbs.is_empty() {
        let bpb = default_ts.beats_per_bar().max(1) as usize;
        let pickup = grid.pickup_beats;
        if pickup < n_beats {
            valid_dbs = (pickup..n_beats).step_by(bpb).collect();
        } else {
            valid_dbs = vec![0];
        }
    }

    let n_bars = valid_dbs.len();
    let mut ibis = Vec::with_capacity(n_beats - 1);
    for i in 0..(n_beats - 1) {
        ibis.push(grid.beats_sec[i + 1] - grid.beats_sec[i]);
    }

    let mut bar_beat_bpm = vec![f64::NAN; n_bars];
    let mut has_evidence = vec![false; n_bars];
    for b in 0..n_bars {
        let d_start = valid_dbs[b];
        let d_end = if b + 1 < n_bars {
            valid_dbs[b + 1]
        } else {
            n_beats - 1
        };
        if d_end <= d_start {
            continue;
        }
        let good: Vec<f64> = ibis[d_start..d_end]
            .iter()
            .copied()
            .filter(|&v| v.is_finite() && v > 1e-3)
            .collect();
        if !good.is_empty() {
            let med_ibi = median_slice_or(&good, 0.5);
            bar_beat_bpm[b] = (60.0 / med_ibi).clamp(20.0, 300.0);
            has_evidence[b] = true;
        }
    }

    let Some(first_valid) = has_evidence.iter().position(|&v| v) else {
        return vec![(0, n_bars as i32, default_bpm)];
    };

    let mut last_val = f64::NAN;
    for b in 0..n_bars {
        if has_evidence[b] {
            last_val = bar_beat_bpm[b];
        } else if last_val.is_finite() {
            bar_beat_bpm[b] = last_val;
        }
    }
    if first_valid > 0 {
        let fv = bar_beat_bpm[first_valid];
        for v in &mut bar_beat_bpm[..first_valid] {
            *v = fv;
        }
    }

    let mut bar_qpb = Vec::with_capacity(n_bars);
    let mut bar_qbpm = Vec::with_capacity(n_bars);
    let mut min_qpb = f64::INFINITY;
    let mut max_qpb = f64::NEG_INFINITY;
    for b in 0..n_bars {
        let q = lookup_bar_qpb(b as i32, default_ts.quarters_per_beat(), Some(&qpb_segs));
        min_qpb = min_qpb.min(q);
        max_qpb = max_qpb.max(q);
        bar_qpb.push(q);
        bar_qbpm.push(bar_beat_bpm[b] * q);
    }
    let homogeneous_qpb = (max_qpb - min_qpb) < 1e-6;

    let segs = segment_log_tempo_runs(
        &bar_qbpm,
        min_segment_bars,
        min_rel_jump,
        l2_penalty,
        false,
    );
    if segs.len() == 1 && homogeneous_qpb {
        return vec![(0, n_bars as i32, default_bpm)];
    }

    let mut out = Vec::new();
    for (s_b, e_b) in segs {
        let mut sub_s = s_b;
        while sub_s < e_b {
            let q_cur = bar_qpb[sub_s];
            let mut sub_e = sub_s + 1;
            while sub_e < e_b && (bar_qpb[sub_e] - q_cur).abs() < 1e-6 {
                sub_e += 1;
            }
            let loc_beat_bpm =
                median_slice_or(&bar_beat_bpm[sub_s..sub_e], default_bpm).clamp(20.0, 300.0);
            out.push((sub_s as i32, sub_e as i32, loc_beat_bpm));
            sub_s = sub_e;
        }
    }
    out
}

#[inline]
fn round_4(x: f64) -> i64 {
    round_ties_even(x * 10_000.0) as i64
}

/// Resolve display-beat BPM per output measure aligned to `<metronome><beat-unit>`.
pub fn resolve_tempo_by_measure_with<F>(
    grid: &GridInput<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    unfolded_layout: &UnfoldedLayout,
    measure_pairs: &[(i32, i32)],
    tempo_segments: Option<&[(i32, i32, f64)]>,
    mut custom_beat_to_sec: Option<F>,
) -> BTreeMap<i32, f64>
where
    F: FnMut(f64) -> Option<f64>,
{
    let raw_default = if grid.tempo_bpm_median.is_finite() {
        grid.tempo_bpm_median
    } else {
        120.0
    };

    if let Some(segs) = tempo_segments.filter(|s| !s.is_empty()) {
        return measure_pairs
            .iter()
            .map(|&(out_m, um_k)| {
                (
                    out_m,
                    tempo_for_bar((um_k - 1).max(0), raw_default, Some(segs)),
                )
            })
            .collect();
    }

    if measure_pairs.is_empty() {
        return BTreeMap::new();
    }

    let base_bpm = raw_default.clamp(20.0, 300.0);
    let u_first = unfolded_layout.first_measure;
    let u_last = unfolded_layout.last_measure;
    let u_all: Vec<i32> = (u_first..=u_last).collect();
    let u_pos_bars: Vec<i32> = u_all.iter().copied().filter(|&um| um >= 1).collect();

    let has_pulse_mismatch = u_all.iter().any(|&um| {
        (unfolded_layout.grid_qpb_for(um) - unfolded_layout.tempo_qpb_for(um)).abs() > 1e-4
    });
    if !has_pulse_mismatch && u_pos_bars.len() < 8 {
        return measure_pairs
            .iter()
            .map(|&(out_m, _)| (out_m, base_bpm))
            .collect();
    }

    let grid_v2 = explicit_grid_v2.or(grid.grid_v2);
    let good_ibis: Vec<f64> = if grid.beats_sec.len() >= 2 {
        grid.beats_sec
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&v| v.is_finite() && v > 1e-3)
            .collect()
    } else {
        Vec::new()
    };
    let med_ibi_bpm = if !good_ibis.is_empty() {
        Some(60.0 / median_slice_or(&good_ibis, 0.5))
    } else {
        None
    };

    let div_q = DIVISIONS_PER_QUARTER as f64;
    let mut u_bar_grid_bpm: BTreeMap<i32, f64> = BTreeMap::new();
    if med_ibi_bpm.is_some() {
        let mut b_pos: BTreeMap<i32, f64> = BTreeMap::new();
        if let Some(gv2) = grid_v2 {
            for &um in &u_all {
                b_pos.insert(
                    um,
                    gv2.quarter_to_beat((unfolded_layout.starts[&um] as f64) / div_q),
                );
            }
            b_pos.insert(
                u_last + 1,
                gv2.quarter_to_beat((unfolded_layout.total_divs as f64) / div_q),
            );
        } else {
            let q0 = unfolded_layout
                .grid_qpb_for(if u_first == 1 { 0 } else { u_first })
                .max(0.0625);
            let mut cur_b = ((unfolded_layout.starts[&u_first] as f64) / div_q) / q0;
            b_pos.insert(u_first, cur_b);
            for &um in &u_all {
                cur_b += ((unfolded_layout.length(um) as f64) / div_q)
                    / unfolded_layout.grid_qpb_for(um).max(0.0625);
                b_pos.insert(um + 1, cur_b);
            }
        }

        for &um in &u_pos_bars {
            let d_beats = b_pos[&(um + 1)] - b_pos[&um];
            let s1 = beat_to_sec_with(grid, b_pos[&(um + 1)], &mut custom_beat_to_sec);
            let s0 = beat_to_sec_with(grid, b_pos[&um], &mut custom_beat_to_sec);
            let d_sec = s1 - s0;
            if d_beats > 1e-4 && d_sec > 1e-3 && d_sec.is_finite() {
                u_bar_grid_bpm.insert(um, ((60.0 * d_beats) / d_sec).clamp(5.0, 1200.0));
            }
        }
    }

    let raw_base_bpm = raw_default.clamp(5.0, 1200.0);
    let ref_um = u_pos_bars
        .iter()
        .copied()
        .find(|&um| {
            (unfolded_layout.grid_qpb_for(um) - unfolded_layout.tempo_qpb_for(um)).abs() > 1e-4
        })
        .unwrap_or_else(|| u_pos_bars.first().copied().unwrap_or(u_first));
    let ref_ratio = unfolded_layout.grid_qpb_for(ref_um)
        / unfolded_layout.tempo_qpb_for(ref_um).max(0.0625);
    let ref_grid_bpm = u_bar_grid_bpm.get(&ref_um).copied().or(med_ibi_bpm);
    let mut base_is_display_unit = false;
    if let (Some(_m_bpm), Some(rg_bpm)) = (med_ibi_bpm, ref_grid_bpm) {
        if (ref_ratio - 1.0).abs() > 1e-4
            && (raw_base_bpm - rg_bpm).abs() > 0.15 * raw_base_bpm.max(rg_bpm)
            && (raw_base_bpm - rg_bpm * ref_ratio).abs() <= 0.10 * raw_base_bpm.max(1.0)
        {
            base_is_display_unit = true;
        }
    }

    let grid_matches_ibi = med_ibi_bpm.is_some_and(|m_bpm| {
        (raw_base_bpm - m_bpm).abs() <= 0.15 * raw_base_bpm.max(m_bpm)
            || u_bar_grid_bpm
                .values()
                .any(|&v| (v - raw_base_bpm).abs() <= 0.15 * v.max(raw_base_bpm))
    });

    let mut u_grid_bpm_out: BTreeMap<i32, f64> = BTreeMap::new();
    if !u_pos_bars.is_empty() && u_pos_bars.iter().all(|um| u_bar_grid_bpm.contains_key(um)) {
        let u_qbpm: Vec<f64> = u_pos_bars
            .iter()
            .map(|&um| u_bar_grid_bpm[&um] * unfolded_layout.grid_qpb_for(um))
            .collect();
        let pelt_segs = segment_log_tempo_runs(&u_qbpm, 4, 0.30, 0.060, true);
        let is_multi_seg = pelt_segs.len() > 1;
        if !has_pulse_mismatch && !(grid_matches_ibi && is_multi_seg) {
            return measure_pairs
                .iter()
                .map(|&(out_m, _)| (out_m, base_bpm))
                .collect();
        }
        for (s_idx, e_idx) in pelt_segs {
            let mut sub_s = s_idx;
            while sub_s < e_idx {
                let um_s = u_pos_bars[sub_s];
                let rk_s = (
                    round_4(unfolded_layout.grid_qpb_for(um_s)),
                    round_4(unfolded_layout.tempo_qpb_for(um_s)),
                );
                let mut sub_e = sub_s + 1;
                while sub_e < e_idx {
                    let um_cur = u_pos_bars[sub_e];
                    let rk_cur = (
                        round_4(unfolded_layout.grid_qpb_for(um_cur)),
                        round_4(unfolded_layout.tempo_qpb_for(um_cur)),
                    );
                    if rk_cur != rk_s {
                        break;
                    }
                    sub_e += 1;
                }
                let seg_vals: Vec<f64> = (sub_s..sub_e)
                    .map(|k| u_bar_grid_bpm[&u_pos_bars[k]])
                    .collect();
                let seg_med = median_slice_or(&seg_vals, raw_base_bpm);
                let g_bpm = if base_is_display_unit || (grid_matches_ibi && is_multi_seg) {
                    seg_med
                } else if grid_matches_ibi
                    && (seg_med - raw_base_bpm).abs() > 0.15 * seg_med.max(raw_base_bpm)
                {
                    seg_med
                } else {
                    raw_base_bpm
                };
                for &um in &u_pos_bars[sub_s..sub_e] {
                    u_grid_bpm_out.insert(um, g_bpm);
                }
                sub_s = sub_e;
            }
        }
    } else {
        if !has_pulse_mismatch {
            return measure_pairs
                .iter()
                .map(|&(out_m, _)| (out_m, base_bpm))
                .collect();
        }
        for &um in &u_pos_bars {
            u_grid_bpm_out.insert(um, raw_base_bpm);
        }
    }

    let mut u_out: BTreeMap<i32, f64> = BTreeMap::new();
    for um in u_all {
        let d_q = unfolded_layout.tempo_qpb_for(um);
        if base_is_display_unit
            && !u_bar_grid_bpm.contains_key(&um)
            && (um == 0 && !u_bar_grid_bpm.contains_key(&1))
        {
            u_out.insert(um, raw_base_bpm);
        } else {
            let ref_u = if um == 0 && u_grid_bpm_out.contains_key(&1) {
                1
            } else {
                um
            };
            let g_bpm = u_grid_bpm_out.get(&ref_u).copied().unwrap_or(raw_base_bpm);
            let g_q_ref = unfolded_layout.grid_qpb_for(ref_u);
            u_out.insert(um, (g_bpm * g_q_ref) / d_q.max(0.0625));
        }
    }

    measure_pairs
        .iter()
        .map(|&(out_m, um_k)| (out_m, u_out.get(&um_k).copied().unwrap_or(base_bpm)))
        .collect()
}

/// Resolve display-beat BPM per output measure without a custom Python callback.
pub fn resolve_tempo_by_measure(
    grid: &GridInput<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    unfolded_layout: &UnfoldedLayout,
    measure_pairs: &[(i32, i32)],
    tempo_segments: Option<&[(i32, i32, f64)]>,
) -> BTreeMap<i32, f64> {
    resolve_tempo_by_measure_with(
        grid,
        explicit_grid_v2,
        unfolded_layout,
        measure_pairs,
        tempo_segments,
        None::<fn(f64) -> Option<f64>>,
    )
}

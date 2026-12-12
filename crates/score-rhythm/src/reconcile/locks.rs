use std::collections::{BTreeMap, BTreeSet};

use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
use score_domain::numeric::{argmax_first_f64, cmp_f64_numpy, median_f64, round_ties_even};
use score_domain::vocabulary::{
    compatible_written_ts_ids, ibi_bin_centers_f32, FRAME_HOP_SEC, FRAME_RATE_HZ, NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};

use super::config::{ReconcilerError, WRITTEN_TS_DEFAULT_GROUPING_ID};

/// Validated, DP-ready user lock representation matching `reconciler._parse_user_locks`.
#[derive(Clone, Debug, Default)]
pub struct ParsedUserLocks {
    pub locked_db_frames: Vec<usize>,
    pub locked_db_times: Vec<f64>,
    pub locked_beat_frames: Vec<usize>,
    pub locked_beat_times: Vec<f64>,
    pub grouping_locks: Vec<(usize, usize, usize)>,
    pub tempo_scale_locks: Vec<(usize, usize, f64)>,
}

/// Parse integer payload from `LockValue`, rejecting non-finite floats (matching Python `int(lk.value)`).
#[inline]
pub fn parse_lock_int(val: LockValue) -> Result<Option<i32>, ReconcilerError> {
    match val {
        LockValue::None => Ok(None),
        LockValue::Int(i) => Ok(Some(i)),
        LockValue::Float(f) => {
            if !f.is_finite() {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Non-finite integer lock value={f}."
                )));
            }
            if f < (i32::MIN as f64) || f > (i32::MAX as f64) {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Out-of-range integer lock value={f}."
                )));
            }
            Ok(Some(f.trunc() as i32))
        }
    }
}

/// Extract integer payload from `LockValue` when valid/finite, or `None` if absent/non-finite.
#[inline]
pub fn lock_value_as_int(val: LockValue) -> Option<i32> {
    parse_lock_int(val).ok().flatten()
}

/// Extract float payload from `LockValue`, matching Python `float(lk.value)`.
#[inline]
pub fn lock_value_as_float(val: LockValue) -> Option<f64> {
    match val {
        LockValue::Float(f) => Some(f),
        LockValue::Int(i) => Some(i as f64),
        LockValue::None => None,
    }
}

/// Return disjoint sub-intervals of `[lo, hi)` outside every `[b0, b1)` in `blocked`.
pub fn subtract_intervals(lo: f64, hi: f64, blocked: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut spans = vec![(lo, hi)];
    for &(b0, b1) in blocked {
        let mut nxt = Vec::with_capacity(spans.len() + 1);
        for (s0, s1) in spans {
            if b1 <= s0 + 1e-9 || b0 >= s1 - 1e-9 {
                nxt.push((s0, s1));
            } else {
                if b0 > s0 + 1e-9 {
                    nxt.push((s0, b0));
                }
                if b1 < s1 - 1e-9 {
                    nxt.push((b1, s1));
                }
            }
        }
        spans = nxt;
        if spans.is_empty() {
            break;
        }
    }
    spans
}

/// Validate user override locks, detect conflicts, and project to 50 Hz DP frame spans.
pub fn parse_user_locks(
    locks: &[UserOverrideLock],
    n_frames: usize,
    n_wts_classes: Option<usize>,
) -> Result<ParsedUserLocks, ReconcilerError> {
    let mut locked_db: BTreeMap<usize, f64> = BTreeMap::new();
    let mut locked_beat: BTreeMap<usize, f64> = BTreeMap::new();
    let mut grouping_locks: Vec<(usize, usize, usize)> = Vec::new();
    let mut implied_grouping_locks: Vec<(usize, usize, usize)> = Vec::new();
    let mut tempo_scale_locks: Vec<(usize, usize, f64)> = Vec::new();

    let wts_vocab_limit = match n_wts_classes {
        Some(n) => NUM_WRITTEN_TS.min(n),
        None => NUM_WRITTEN_TS,
    };
    let horizon_sec = (n_frames as f64) * FRAME_HOP_SEC;

    let mut grp_spans: Vec<(f64, f64, usize)> = Vec::new();
    let mut wts_spans: Vec<(f64, f64, usize)> = Vec::new();
    let mut tempo_spans: Vec<(f64, f64, f64)> = Vec::new();

    for lk in locks {
        let t0 = lk.time_sec;
        if !t0.is_finite() {
            return Err(ReconcilerError::InvalidArgument(format!(
                "Non-finite lock time_sec={t0} for {}.",
                lk.kind.as_str()
            )));
        }
        let t1 = if let Some(t1_raw) = lk.end_time_sec {
            if !t1_raw.is_finite() {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Non-finite lock end_time_sec={t1_raw} for {}.",
                    lk.kind.as_str()
                )));
            }
            if !matches!(lk.kind, LockKind::Downbeat | LockKind::Beat) && t1_raw <= t0 + 1e-9 {
                continue;
            }
            t1_raw
        } else {
            horizon_sec.max(t0 + 1.0)
        };

        let f_idx = (round_ties_even(t0 * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames.saturating_sub(1)) as isize) as usize;
        let f_end = if lk.end_time_sec.is_some() {
            (round_ties_even(t1 * FRAME_RATE_HZ) as isize)
                .clamp((f_idx + 1) as isize, n_frames as isize) as usize
        } else {
            n_frames
        };

        match lk.kind {
            LockKind::Downbeat => {
                locked_db.insert(f_idx, t0);
            }
            LockKind::Beat => {
                locked_beat.insert(f_idx, t0);
            }
            LockKind::Grouping => {
                if let Some(g_raw) = parse_lock_int(lk.value)? {
                    if g_raw < 0 || (g_raw as usize) >= NUM_PULSE_GROUPINGS {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid grouping lock value={g_raw}."
                        )));
                    }
                    let g_id = g_raw as usize;
                    grp_spans.push((t0, t1, g_id));
                    grouping_locks.push((f_idx, f_end, g_id));
                }
            }
            LockKind::WrittenTs => {
                if let Some(w_raw) = parse_lock_int(lk.value)? {
                    if w_raw < 0 || (w_raw as usize) >= NUM_WRITTEN_TS {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid written_ts lock value={w_raw}."
                        )));
                    }
                    wts_spans.push((t0, t1, w_raw as usize));
                }
            }
            LockKind::TempoScale => {
                if let Some(sc) = lock_value_as_float(lk.value) {
                    if !sc.is_finite() || sc <= 0.0 {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid tempo_scale lock value={sc}."
                        )));
                    }
                    tempo_spans.push((t0, t1, sc));
                    tempo_scale_locks.push((f_idx, f_end, sc));
                }
            }
        }
    }

    // Fail closed on conflicting overlapping span locks
    for i in 0..grp_spans.len() {
        let (a0, a1, ga) = grp_spans[i];
        for &(b0, b1, gb) in &grp_spans[(i + 1)..] {
            if ga != gb && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping grouping locks ({ga} vs {gb})."
                )));
            }
        }
    }
    for i in 0..wts_spans.len() {
        let (a0, a1, wa) = wts_spans[i];
        for &(b0, b1, wb) in &wts_spans[(i + 1)..] {
            if wa != wb && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping written_ts locks ({} vs {}).",
                    WRITTEN_TS_NAMES[wa], WRITTEN_TS_NAMES[wb]
                )));
            }
        }
    }
    for i in 0..tempo_spans.len() {
        let (a0, a1, sa) = tempo_spans[i];
        for &(b0, b1, sb) in &tempo_spans[(i + 1)..] {
            if (sa - sb).abs() > 1e-6 && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping tempo_scale locks ({sa} vs {sb})."
                )));
            }
        }
    }
    for &(g0, g1, g_id) in &grp_spans {
        let compat = compatible_written_ts_ids(g_id);
        for &(w0, w1, w_id) in &wts_spans {
            if g0.max(w0) < g1.min(w1) - 1e-6 && !compat.contains(&w_id) {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Incompatible overlapping grouping={} and written_ts={} locks.",
                    PULSE_GROUPING_NAMES[g_id], WRITTEN_TS_NAMES[w_id]
                )));
            }
        }
    }

    // Inject implied default grouping ONLY on sub-intervals not covered by explicit compatible grouping locks
    let explicit_blocked: Vec<(f64, f64)> = grp_spans.iter().map(|&(g0, g1, _)| (g0, g1)).collect();
    for &(w0, w1, w_id) in &wts_spans {
        if w_id >= wts_vocab_limit {
            continue;
        }
        let target_g = WRITTEN_TS_DEFAULT_GROUPING_ID[w_id];
        // Skip "other" (written_ts == 17 or grouping == 9)
        if w_id == 17 || target_g == 9 {
            continue;
        }
        let hi_bound = if w1 > w0 { w1.min(horizon_sec) } else { w0 };
        for (u0, u1) in subtract_intervals(w0, hi_bound, &explicit_blocked) {
            let uf_idx = (round_ties_even(u0 * FRAME_RATE_HZ) as isize)
                .clamp(0, (n_frames.saturating_sub(1)) as isize) as usize;
            let uf_end = (round_ties_even(u1 * FRAME_RATE_HZ) as isize)
                .clamp(uf_idx as isize, n_frames as isize) as usize;
            if uf_end > uf_idx {
                implied_grouping_locks.push((uf_idx, uf_end, target_g));
            }
        }
    }
    grouping_locks.extend(implied_grouping_locks);

    Ok(ParsedUserLocks {
        locked_db_frames: locked_db.keys().copied().collect(),
        locked_db_times: locked_db.values().copied().collect(),
        locked_beat_frames: locked_beat.keys().copied().collect(),
        locked_beat_times: locked_beat.values().copied().collect(),
        grouping_locks,
        tempo_scale_locks,
    })
}

/// Return true iff `grid` satisfies all user beat, downbeat, grouping, written_ts, and tempo_scale locks.
pub fn respects_user_locks(
    grid: &BeatGridV2,
    locks: &[UserOverrideLock],
    ibi_probs_flat: Option<&[f64]>,
    n_ibi_frames: usize,
    reference_grid: Option<&BeatGridV2>,
    require_tempo_evidence: bool,
) -> bool {
    if locks.is_empty() {
        return true;
    }
    let beats = &grid.beats_sec;
    let dbs = grid.downbeats_sec();

    let mut tempo_intervals: Vec<(f64, f64, f64)> = Vec::new();
    for lk in locks {
        if lk.kind == LockKind::TempoScale {
            if let Some(sc) = lock_value_as_float(lk.value) {
                let t0 = lk.time_sec;
                let t1 = lk.end_time_sec.unwrap_or(1e9);
                if !(t0.is_finite() && t1.is_finite() && sc.is_finite() && sc > 0.0) {
                    return false;
                }
                tempo_intervals.push((t0, t1, sc));
            }
        }
    }

    for i in 0..tempo_intervals.len() {
        let (a0, a1, sa) = tempo_intervals[i];
        for &(b0, b1, sb) in &tempo_intervals[(i + 1)..] {
            if (sa - sb).abs() > 1e-6 && a0.max(b0) < a1.min(b1) - 1e-6 {
                return false;
            }
        }
    }

    let has_ibi_em = ibi_probs_flat.is_some() && n_ibi_frames > 0;
    let ref_beats = reference_grid
        .filter(|rg| rg.beats_sec.len() >= 2)
        .map(|rg| rg.beats_sec.as_slice());
    let bin_centers = ibi_bin_centers_f32();

    for lk in locks {
        let t = lk.time_sec;
        if !t.is_finite() {
            return false;
        }
        match lk.kind {
            LockKind::Beat => {
                if beats.is_empty()
                    || beats
                        .iter()
                        .map(|&b| (b - t).abs())
                        .fold(f64::INFINITY, f64::min)
                        > 0.05
                {
                    return false;
                }
            }
            LockKind::Downbeat => {
                if dbs.is_empty()
                    || dbs
                        .iter()
                        .map(|&d| (d - t).abs())
                        .fold(f64::INFINITY, f64::min)
                        > 0.05
                {
                    return false;
                }
            }
            LockKind::Grouping => {
                let parsed = match parse_lock_int(lk.value) {
                    Ok(v) => v,
                    Err(_) => return false,
                };
                if let Some(g_val) = parsed {
                    if !beats.is_empty() {
                        let t_end = lk.end_time_sec.unwrap_or_else(|| beats[beats.len() - 1] + 1.0);
                        for (bi, &bt) in beats.iter().enumerate() {
                            if t - 0.03 <= bt && bt < t_end - 0.03 {
                                if grid.segment_at_beat(bi as isize).pulse_grouping_id as i32 != g_val
                                {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            LockKind::WrittenTs => {
                let parsed = match parse_lock_int(lk.value) {
                    Ok(v) => v,
                    Err(_) => return false,
                };
                if let Some(w_val) = parsed {
                    if !beats.is_empty() {
                        let t_end = lk.end_time_sec.unwrap_or(1e9);
                        let num_bars = grid.downbeat_indices.len();
                        if num_bars > 0 {
                            for b_idx in 0..num_bars {
                                let tb_s = if b_idx == 0 {
                                    beats[0]
                                } else {
                                    beats[grid.downbeat_indices[b_idx]]
                                };
                                let tb_e = if b_idx + 1 < num_bars {
                                    beats[grid.downbeat_indices[b_idx + 1]]
                                } else {
                                    beats[beats.len() - 1] + 0.5
                                };
                                if tb_e > t + 1e-6 && tb_s < t_end - 1e-6 {
                                    let bar_beat = if b_idx == 0 {
                                        0
                                    } else {
                                        grid.downbeat_indices[b_idx] as isize
                                    };
                                    if grid.segment_at_beat(bar_beat).written_ts_id as i32 != w_val {
                                        return false;
                                    }
                                }
                            }
                        } else {
                            let t_beat_end =
                                lk.end_time_sec.unwrap_or_else(|| beats[beats.len() - 1] + 1.0);
                            for (bi, &bt) in beats.iter().enumerate() {
                                if t - 0.03 <= bt && bt < t_beat_end - 0.03 {
                                    if grid.segment_at_beat(bi as isize).written_ts_id as i32
                                        != w_val
                                    {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            LockKind::TempoScale => {
                if let Some(sc) = lock_value_as_float(lk.value) {
                    let t_end = match lk.end_time_sec {
                        Some(te) => te,
                        None => {
                            if !beats.is_empty() {
                                beats[beats.len() - 1] + 1.0
                            } else {
                                1e9
                            }
                        }
                    };
                    if t_end <= t + 1e-9 {
                        continue;
                    }
                    if beats.len() < 2 {
                        return false;
                    }
                    let mut in_ibis = Vec::new();
                    let mut in_dest_sec = Vec::new();
                    for bi in 0..(beats.len() - 1) {
                        let b_lo = beats[bi];
                        let b_hi = beats[bi + 1];
                        let dt = b_hi - b_lo;
                        if !(dt.is_finite() && dt > 1e-4) {
                            return false;
                        }
                        let t_mid = 0.5 * (b_lo + b_hi);
                        if t <= t_mid && t_mid < t_end {
                            in_ibis.push(dt);
                            in_dest_sec.push(b_hi);
                        }
                    }
                    let mut ref_in = Vec::new();
                    if let Some(rb) = ref_beats {
                        for ri in 0..(rb.len() - 1) {
                            let dt = rb[ri + 1] - rb[ri];
                            let mid = 0.5 * (rb[ri] + rb[ri + 1]);
                            if t <= mid && mid < t_end && dt > 1e-4 {
                                ref_in.push(dt);
                            }
                        }
                    }
                    let overlaps_grid =
                        (t < beats[beats.len() - 1] + 0.05 && t_end > beats[0] - 0.05)
                            || lk.end_time_sec.is_none();
                    if in_ibis.is_empty() {
                        if overlaps_grid || !ref_in.is_empty() {
                            return false;
                        }
                        continue;
                    }
                    let med_in = median_f64(&in_ibis).unwrap_or(0.5);
                    if ref_beats.is_some() && !ref_in.is_empty() {
                        let covered_sec: f64 = in_ibis.iter().sum();
                        let ref_covered: f64 = ref_in.iter().sum();
                        let overlap_span =
                            (t_end.min(beats[beats.len() - 1]) - t.max(beats[0])).max(0.0);
                        if ref_in.len() >= 2 && overlap_span >= 1.0 {
                            if covered_sec < 0.25_f64.max(0.35 * overlap_span.min(ref_covered)) {
                                return false;
                            }
                            let min_req =
                                ((0.25 * (ref_in.len() as f64) * sc).floor() as usize).max(1);
                            if in_ibis.len() < min_req {
                                return false;
                            }
                        }
                        let med_ref = median_f64(&ref_in).unwrap_or(0.5).max(1e-4);
                        if ((med_in / med_ref) * sc).log2().abs() > 0.60 {
                            return false;
                        }
                    } else if has_ibi_em {
                        let ibi_em = ibi_probs_flat.unwrap();
                        let mut dest_frames = BTreeSet::new();
                        for b_hi in in_dest_sec {
                            let f = (round_ties_even(b_hi * FRAME_RATE_HZ) as isize)
                                .clamp(0, (n_ibi_frames - 1) as isize)
                                as usize;
                            dest_frames.insert(f);
                        }
                        let mut mean_ibi = [0.0_f64; NUM_IBI_BINS];
                        if !dest_frames.is_empty() {
                            let inv = 1.0 / (dest_frames.len() as f64);
                            for &df in &dest_frames {
                                let base = df * NUM_IBI_BINS;
                                for b in 0..NUM_IBI_BINS {
                                    mean_ibi[b] += ibi_em[base + b] * inv;
                                }
                            }
                        }
                        let mut max_mass = mean_ibi
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max);
                        let thresh = 2.5 / (NUM_IBI_BINS as f64);
                        if max_mass < thresh {
                            let f_lo = (round_ties_even(t * FRAME_RATE_HZ) as isize)
                                .clamp(0, (n_ibi_frames - 1) as isize)
                                as usize;
                            let f_hi = (round_ties_even(
                                t_end.min(n_ibi_frames as f64 * FRAME_HOP_SEC) * FRAME_RATE_HZ,
                            ) as isize)
                                .clamp((f_lo + 1) as isize, n_ibi_frames as isize)
                                as usize;
                            if f_hi > f_lo {
                                let mut peaked_cnt = 0usize;
                                let mut peaked_sum = [0.0_f64; NUM_IBI_BINS];
                                let mut all_sum = [0.0_f64; NUM_IBI_BINS];
                                for f in f_lo..f_hi {
                                    let base = f * NUM_IBI_BINS;
                                    let mut row_max = f64::NEG_INFINITY;
                                    for b in 0..NUM_IBI_BINS {
                                        let v = ibi_em[base + b];
                                        all_sum[b] += v;
                                        if v > row_max {
                                            row_max = v;
                                        }
                                    }
                                    if row_max >= thresh {
                                        peaked_cnt += 1;
                                        for b in 0..NUM_IBI_BINS {
                                            peaked_sum[b] += ibi_em[base + b];
                                        }
                                    }
                                }
                                if peaked_cnt > 0 {
                                    let inv = 1.0 / (peaked_cnt as f64);
                                    for b in 0..NUM_IBI_BINS {
                                        mean_ibi[b] = peaked_sum[b] * inv;
                                    }
                                } else {
                                    let inv = 1.0 / ((f_hi - f_lo) as f64);
                                    for b in 0..NUM_IBI_BINS {
                                        mean_ibi[b] = all_sum[b] * inv;
                                    }
                                }
                                max_mass = mean_ibi
                                    .iter()
                                    .copied()
                                    .fold(f64::NEG_INFINITY, f64::max);
                            }
                        }
                        if max_mass >= thresh {
                            let mut any_ok = false;
                            for (b_i, &mass) in mean_ibi.iter().enumerate() {
                                if mass >= 0.5 * max_mass {
                                    let ratio =
                                        (med_in / (bin_centers[b_i] as f64).max(1e-4)) * sc;
                                    if ratio.log2().abs() <= 0.75 {
                                        any_ok = true;
                                        break;
                                    }
                                }
                            }
                            if !any_ok {
                                return false;
                            }
                        } else if require_tempo_evidence && (sc - 1.0).abs() > 1e-6 {
                            return false;
                        }
                    } else if require_tempo_evidence && (sc - 1.0).abs() > 1e-6 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Rank runner-up scores descending matching Python `sorted((mean, w_id), reverse=True)`.
pub(crate) fn sort_runner_up_desc(candidates: &mut Vec<(f64, usize)>) {
    candidates.sort_by(|a, b| cmp_f64_numpy(b.0, a.0).then_with(|| b.1.cmp(&a.1)));
}

#[inline]
pub(crate) fn argmax_first(values: &[f64]) -> usize {
    argmax_first_f64(values).unwrap_or(0)
}

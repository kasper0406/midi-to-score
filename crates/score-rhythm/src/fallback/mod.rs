use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{cmp_f64_numpy, median_f64, round_decimal_12, round_ties_even};
use score_domain::vocabulary::{
    compatible_written_ts_ids, pulse_grouping_id, written_ts_id, written_ts_quarters_per_beat,
    NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_BEATS_PER_BAR, WRITTEN_TS_NAMES,
};

use crate::reconcile::config::{ReconcilerError, WRITTEN_TS_DEFAULT_GROUPING_ID};
use crate::reconcile::locks::{lock_value_as_float, parse_lock_int};

fn best_interval_match(locks_list: &[(f64, f64, usize)], t_lo: f64, t_hi: f64) -> Option<usize> {
    let hi_eff = t_hi.max(t_lo + 1e-3);
    let mut best_val = None;
    let mut best_ov = 0.0_f64;
    for &(a0, a1, val) in locks_list {
        let ov = a1.min(hi_eff) - a0.max(t_lo);
        if ov > 1e-6 && ov > best_ov + 1e-9 {
            best_ov = ov;
            best_val = Some(val);
        }
    }
    best_val
}

fn bpb_to_default_grouping(span_beats: usize) -> Option<usize> {
    match span_beats {
        1 => pulse_grouping_id("1-sim"),
        2 => pulse_grouping_id("2-sim"),
        3 => pulse_grouping_id("3-sim"),
        4 => pulse_grouping_id("4-sim"),
        5 => pulse_grouping_id("5-sim"),
        _ => None,
    }
}

/// Build a lock-consistent fallback `BeatGridV2` when an ultra-short piece yields `< 20` frames.
pub fn build_short_piece_fallback_grid(
    work_notes: &[NoteEvent],
    work_locks: &[UserOverrideLock],
    debug: BTreeMap<String, f64>,
) -> Result<BeatGridV2, ReconcilerError> {
    if work_notes.is_empty() {
        return Err(ReconcilerError::InvalidArgument(
            "build_short_piece_fallback_grid requires at least one NoteEvent.".into(),
        ));
    }
    let t_start = work_notes[0].onset_sec;
    let max_off = work_notes
        .iter()
        .map(|n| n.offset_sec)
        .fold(f64::NEG_INFINITY, f64::max);
    let t_end = max_off.max(t_start + 0.5);

    let mut grp_locks: Vec<(f64, f64, usize)> = Vec::new();
    let mut wts_locks: Vec<(f64, f64, usize)> = Vec::new();
    let mut tempo_locks: Vec<(f64, f64, f64)> = Vec::new();
    let mut raw_anchors: Vec<(f64, bool)> = Vec::new();

    for lk in work_locks {
        match lk.kind {
            LockKind::Downbeat => raw_anchors.push((lk.time_sec, true)),
            LockKind::Beat => raw_anchors.push((lk.time_sec, false)),
            LockKind::Grouping => {
                if let Some(g_raw) = parse_lock_int(lk.value)? {
                    if g_raw < 0 || (g_raw as usize) >= NUM_PULSE_GROUPINGS {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid grouping lock value={g_raw} in short-piece fallback."
                        )));
                    }
                    let t0 = lk.time_sec;
                    let t1 = lk.end_time_sec.unwrap_or(1e9);
                    grp_locks.push((t0, t1, g_raw as usize));
                }
            }
            LockKind::WrittenTs => {
                if let Some(w_raw) = parse_lock_int(lk.value)? {
                    if w_raw < 0 || (w_raw as usize) >= NUM_WRITTEN_TS {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid written_ts lock value={w_raw} in short-piece fallback."
                        )));
                    }
                    let t0 = lk.time_sec;
                    let t1 = lk.end_time_sec.unwrap_or(1e9);
                    wts_locks.push((t0, t1, w_raw as usize));
                }
            }
            LockKind::TempoScale => {
                if let Some(sc_val) = lock_value_as_float(lk.value) {
                    if !sc_val.is_finite() || sc_val <= 0.0 {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid tempo_scale lock value={sc_val} in short-piece fallback."
                        )));
                    }
                    let t0 = lk.time_sec;
                    let t1 = lk.end_time_sec.unwrap_or(1e9);
                    tempo_locks.push((t0, t1, sc_val));
                }
            }
        }
    }

    for i in 0..grp_locks.len() {
        let (a0, a1, ga) = grp_locks[i];
        for &(b0, b1, gb) in &grp_locks[(i + 1)..] {
            if ga != gb && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping grouping locks ({ga} vs {gb}) in short-piece fallback."
                )));
            }
        }
    }
    for i in 0..wts_locks.len() {
        let (a0, a1, wa) = wts_locks[i];
        for &(b0, b1, wb) in &wts_locks[(i + 1)..] {
            if wa != wb && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping written_ts locks ({wa} vs {wb}) in short-piece fallback."
                )));
            }
        }
    }
    for i in 0..tempo_locks.len() {
        let (a0, a1, sa) = tempo_locks[i];
        for &(b0, b1, sb) in &tempo_locks[(i + 1)..] {
            if (sa - sb).abs() > 1e-6 && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Conflicting overlapping tempo_scale locks ({sa} vs {sb}) in short-piece fallback."
                )));
            }
        }
    }
    for &(g0, g1, g_id) in &grp_locks {
        let compat = compatible_written_ts_ids(g_id);
        for &(w0, w1, w_id) in &wts_locks {
            if g0.max(w0) < g1.min(w1) - 1e-6 && !compat.contains(&w_id) {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Incompatible overlapping grouping={g_id} and written_ts={} locks in short-piece fallback.",
                    WRITTEN_TS_NAMES[w_id]
                )));
            }
        }
    }

    let step_at_time = |t_q: f64| -> f64 {
        for &(a0, a1, sc_val) in &tempo_locks {
            if a0 - 1e-6 <= t_q && t_q < a1 - 1e-6 {
                let sc = sc_val.clamp(0.25, 4.0);
                return (0.5 / sc).clamp(0.08, 2.0);
            }
        }
        0.5
    };

    let resolve_bar_metre = |bar_start: f64,
                             bar_end: f64,
                             span_beats: Option<usize>|
     -> Result<(usize, usize), ReconcilerError> {
        let g_match = best_interval_match(&grp_locks, bar_start, bar_end);
        let w_match = best_interval_match(&wts_locks, bar_start, bar_end);
        if let Some(g_id) = g_match {
            let compat = compatible_written_ts_ids(g_id);
            if let Some(w_id) = w_match {
                if !compat.contains(&w_id) {
                    return Err(ReconcilerError::InvalidArgument(format!(
                        "Incompatible grouping={g_id} and written_ts={w_id} on [{bar_start:.3}s, {bar_end:.3}s)."
                    )));
                }
                return Ok((g_id, w_id));
            }
            return Ok((g_id, compat[0]));
        }
        if let Some(w_id) = w_match {
            if let Some(sb) = span_beats {
                for g_cand in 0..NUM_PULSE_GROUPINGS {
                    if PULSE_GROUPING_BEATS_PER_BAR[g_cand] as usize == sb
                        && compatible_written_ts_ids(g_cand).contains(&w_id)
                    {
                        return Ok((g_cand, w_id));
                    }
                }
            }
            let def_g = if w_id < WRITTEN_TS_DEFAULT_GROUPING_ID.len() {
                WRITTEN_TS_DEFAULT_GROUPING_ID[w_id]
            } else {
                2
            };
            return Ok((def_g, w_id));
        }
        if let Some(sb) = span_beats {
            if let Some(g_sp) = bpb_to_default_grouping(sb) {
                return Ok((g_sp, compatible_written_ts_ids(g_sp)[0]));
            }
        }
        Ok((
            pulse_grouping_id("4-sim").unwrap_or(2),
            written_ts_id("4/4").unwrap_or(0),
        ))
    };

    let explicit_bpb_for_interval = |t_lo: f64, t_hi: f64| -> Result<Option<usize>, ReconcilerError> {
        let g_m = best_interval_match(&grp_locks, t_lo, t_hi);
        let w_m = best_interval_match(&wts_locks, t_lo, t_hi);
        if g_m.is_none() && w_m.is_none() {
            return Ok(None);
        }
        let (g_res, _) = resolve_bar_metre(t_lo, t_hi, None)?;
        Ok(Some((PULSE_GROUPING_BEATS_PER_BAR[g_res] as usize).max(1)))
    };

    // Merge beat/downbeat anchors within 20 ms; reject infeasible tighter spacing (< 80 ms)
    raw_anchors.sort_by(|a, b| cmp_f64_numpy(a.0, b.0));
    let mut anchors: Vec<(f64, bool)> = Vec::new();
    for (t_a, is_db) in raw_anchors {
        if let Some(last) = anchors.last_mut() {
            let dt = t_a - last.0;
            if dt <= 0.02 + 1e-9 {
                let (prev_t, prev_db) = *last;
                *last = (if is_db && !prev_db { t_a } else { prev_t }, prev_db || is_db);
            } else if dt < 0.08 - 1e-9 {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Infeasible beat/downbeat locks at {:.3}s and {:.3}s (<80 ms spacing).",
                    last.0, t_a
                )));
            } else {
                anchors.push((t_a, is_db));
            }
        } else {
            anchors.push((t_a, is_db));
        }
    }

    let mut fb_beats: Vec<f64> = Vec::new();
    let mut fb_dbs: Vec<usize> = Vec::new();

    if anchors.is_empty() {
        let mut cur_t = t_start;
        while cur_t < t_end + 1e-9 || fb_beats.len() < 2 {
            fb_beats.push(round_decimal_12(cur_t));
            cur_t += step_at_time(cur_t);
        }
        let mut cur_db = 0usize;
        while cur_db < fb_beats.len() {
            fb_dbs.push(cur_db);
            let bar_s = fb_beats[cur_db];
            let probe_step = step_at_time(bar_s);
            let bpb = explicit_bpb_for_interval(bar_s, bar_s + 4.0 * probe_step)?.unwrap_or(4);
            cur_db += bpb.max(1);
        }
    } else {
        let mut locked_db_indices: Vec<usize> = Vec::new();

        let t_first = anchors[0].0;
        let step_pre0 = step_at_time((t_first - 1e-3).max(0.0));
        if t_first > t_start + 0.5 * step_pre0 {
            let mut pre_ts = Vec::new();
            let mut cur_t = t_first - step_pre0;
            while cur_t >= (t_start - 0.1 * step_pre0).max(0.0) {
                pre_ts.push(round_decimal_12(cur_t));
                let step_p = step_at_time((cur_t - 1e-3).max(0.0));
                cur_t -= step_p;
            }
            pre_ts.reverse();
            fb_beats.extend(pre_ts);
        }

        let db_anchor_positions: Vec<usize> = anchors
            .iter()
            .enumerate()
            .filter_map(|(i, &(_, is_db))| if is_db { Some(i) } else { None })
            .collect();
        let mut seg_subdivs: BTreeMap<usize, usize> = BTreeMap::new();
        for w in db_anchor_positions.windows(2) {
            let p0 = w[0];
            let p1 = w[1];
            let t_db0 = anchors[p0].0;
            let t_db1 = anchors[p1].0;
            let bpb_req = match explicit_bpb_for_interval(t_db0, t_db1)? {
                Some(v) => v,
                None => continue,
            };
            let n_sub_spans = p1 - p0;
            if bpb_req < n_sub_spans {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Infeasible downbeat/beat/metre locks in short-piece fallback: {n_sub_spans} intervals between {t_db0:.3}s and {t_db1:.3}s exceed expected {bpb_req}."
                )));
            }
            let need = bpb_req - n_sub_spans;
            let mut counts = vec![1usize; n_sub_spans];
            let gaps: Vec<f64> = (p0..p1)
                .map(|r| anchors[r + 1].0 - anchors[r].0)
                .collect();
            for _ in 0..need {
                let mut best_r: Option<usize> = None;
                let mut best_step = 0.0_f64;
                for r_i in 0..n_sub_spans {
                    let cand_step = gaps[r_i] / ((counts[r_i] + 1) as f64);
                    if cand_step >= 0.08 - 1e-9 && cand_step > best_step {
                        best_step = cand_step;
                        best_r = Some(r_i);
                    }
                }
                match best_r {
                    Some(idx) => counts[idx] += 1,
                    None => {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Infeasible downbeat/metre locks in short-piece fallback: interval [{t_db0:.3}s, {t_db1:.3}s) cannot accommodate {bpb_req} beats >= 80 ms."
                        )));
                    }
                }
            }
            for r_i in 0..n_sub_spans {
                seg_subdivs.insert(p0 + r_i, counts[r_i]);
            }
        }

        for (a_idx, &(t_a, is_db)) in anchors.iter().enumerate() {
            if a_idx > 0 {
                let prev_t_a = anchors[a_idx - 1].0;
                if let Some(&n_sub_ex) = seg_subdivs.get(&(a_idx - 1)) {
                    let step_ex = (t_a - prev_t_a) / (n_sub_ex as f64);
                    for k_sub in 1..n_sub_ex {
                        fb_beats.push(round_decimal_12(prev_t_a + (k_sub as f64) * step_ex));
                    }
                } else {
                    let gap = t_a - prev_t_a;
                    let step_loc = step_at_time(0.5 * (prev_t_a + t_a));
                    if gap > 1.5 * step_loc {
                        let mut n_sub = (round_ties_even(gap / step_loc) as usize).max(2);
                        let mut step_g = gap / (n_sub as f64);
                        if step_g < 0.08 - 1e-9 {
                            n_sub = ((gap / 0.08) as usize).max(1);
                            step_g = gap / (n_sub as f64);
                        }
                        for k in 1..n_sub {
                            fb_beats.push(round_decimal_12(prev_t_a + (k as f64) * step_g));
                        }
                    }
                }
            }
            let cur_bi = fb_beats.len();
            fb_beats.push(t_a);
            if is_db {
                locked_db_indices.push(cur_bi);
            }
        }

        let mut t_last = fb_beats[fb_beats.len() - 1];
        let anchor_last = anchors[anchors.len() - 1].0;
        while t_last < t_end.max(anchor_last) || fb_beats.len() < 2 {
            t_last = round_decimal_12(t_last + step_at_time(t_last));
            fb_beats.push(t_last);
        }

        if locked_db_indices.is_empty() {
            let mut cur_db = 0usize;
            while cur_db < fb_beats.len() {
                fb_dbs.push(cur_db);
                let bar_s = fb_beats[cur_db];
                let bpb =
                    explicit_bpb_for_interval(bar_s, bar_s + 4.0 * step_at_time(bar_s))?.unwrap_or(4);
                cur_db += bpb.max(1);
            }
        } else {
            for w in locked_db_indices.windows(2) {
                let d0 = w[0];
                let d1 = w[1];
                let span = d1 - d0;
                let bar_s = fb_beats[d0];
                let bar_e = fb_beats[d1];
                let (g_bar, _) = resolve_bar_metre(bar_s, bar_e, Some(span))?;
                let bpb_req = (PULSE_GROUPING_BEATS_PER_BAR[g_bar] as usize).max(1);
                if span != bpb_req {
                    let has_explicit = explicit_bpb_for_interval(bar_s, bar_e)?.is_some();
                    if has_explicit || !(1..=5).contains(&span) {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Infeasible downbeat/metre locks in short-piece fallback: downbeats at {bar_s:.3}s and {bar_e:.3}s span {span} beats, expected {bpb_req}."
                        )));
                    }
                }
            }

            let mut fb_dbs_set: BTreeSet<usize> = locked_db_indices.iter().copied().collect();
            let mut cur_db = locked_db_indices[0];
            while cur_db > 0 {
                let t_hi_b = fb_beats[cur_db];
                let t_lo_probe = fb_beats[cur_db.saturating_sub(4)];
                let bpb_prev = explicit_bpb_for_interval(t_lo_probe, t_hi_b)?.unwrap_or(4).max(1);
                if cur_db < bpb_prev {
                    break;
                }
                cur_db -= bpb_prev;
                fb_dbs_set.insert(cur_db);
            }
            let mut cur_db = locked_db_indices[locked_db_indices.len() - 1];
            loop {
                let bar_s = fb_beats[cur_db];
                let probe_hi = t_end.max(fb_beats[fb_beats.len() - 1] + step_at_time(bar_s));
                let bpb_next = explicit_bpb_for_interval(bar_s, probe_hi)?.unwrap_or(4).max(1);
                cur_db += bpb_next;
                if cur_db < fb_beats.len() {
                    fb_dbs_set.insert(cur_db);
                } else {
                    break;
                }
            }
            fb_dbs = fb_dbs_set.into_iter().collect();
        }
    }

    if fb_dbs.is_empty() {
        fb_dbs.push(0);
    }

    let num_bars = fb_dbs.len();
    let mut bar_gw = Vec::with_capacity(num_bars);
    for bi in 0..num_bars {
        let d0 = fb_dbs[bi];
        let d1 = if bi + 1 < num_bars {
            Some(fb_dbs[bi + 1])
        } else {
            None
        };
        let span_b = d1.map(|end_i| end_i - d0);
        let bar_s = if bi == 0 { fb_beats[0] } else { fb_beats[d0] };
        let bar_e = match d1 {
            Some(end_i) => fb_beats[end_i],
            None => (bar_s + 0.08)
                .max(t_end)
                .max(fb_beats[fb_beats.len() - 1] + step_at_time(fb_beats[fb_beats.len() - 1])),
        };
        bar_gw.push(resolve_bar_metre(bar_s, bar_e, span_b)?);
    }

    let mut segments = Vec::new();
    let mut cur_s = 0usize;
    let mut cur_gw = bar_gw[0];
    for (bi, &gw) in bar_gw.iter().enumerate().skip(1) {
        if gw != cur_gw {
            let (g_s, w_s) = cur_gw;
            segments.push(MetreSegment {
                start_bar: cur_s as i32,
                end_bar: bi as i32,
                pulse_grouping_id: g_s,
                written_ts_id: w_s,
                quarters_per_beat: written_ts_quarters_per_beat(w_s, Some(g_s)),
                runner_up_ts_id: None,
                ts_margin: 0.0,
            });
            cur_s = bi;
            cur_gw = gw;
        }
    }
    let (g_s, w_s) = cur_gw;
    segments.push(MetreSegment {
        start_bar: cur_s as i32,
        end_bar: num_bars as i32,
        pulse_grouping_id: g_s,
        written_ts_id: w_s,
        quarters_per_beat: written_ts_quarters_per_beat(w_s, Some(g_s)),
        runner_up_ts_id: None,
        ts_margin: 0.0,
    });

    let med_ibi = if fb_beats.len() > 1 {
        let ibis: Vec<f64> = fb_beats.windows(2).map(|w| w[1] - w[0]).collect();
        median_f64(&ibis).unwrap_or(0.5)
    } else {
        0.5
    };
    let bpm = 60.0 / med_ibi.max(1e-3);
    let pickup = fb_dbs[0];
    let n_beats = fb_beats.len();

    Ok(BeatGridV2::new(
        fb_beats,
        fb_dbs,
        segments,
        pickup,
        bpm,
        vec![1.0; n_beats],
        work_locks.to_vec(),
        debug,
    ))
}

//! BeatMetre grouping constraints, constant/incoming hypotheses, and bar-aligned grouping Viterbi DP.

use std::collections::BTreeSet;

use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, UserOverrideLock};
use score_domain::vocabulary::{
    compatible_written_ts_ids, NUM_PULSE_GROUPINGS, PULSE_GROUPING_BEATS_PER_BAR, WRITTEN_TS_NAMES,
};

use crate::reconcile::config::ReconcilerError;
use crate::reconcile::locks::{
    assign_beat_written_ts_locks, lock_value_as_float, lock_value_as_int,
};

use super::predictions::{pickup_phase, PhaseEmissionTable, BM_DP_GROUPINGS};

#[derive(Debug, Clone, Copy)]
pub(crate) struct LockSpanInt {
    pub t0: f64,
    pub t1: f64,
    pub val: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedRefinerLocks {
    pub eff_locks: Vec<UserOverrideLock>,
    pub grp_spans: Vec<LockSpanInt>,
    pub wts_spans: Vec<LockSpanInt>,
    pub locked_db_beats: BTreeSet<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct BeatMetreConstraintTable {
    pub active_groupings: Vec<usize>,
    pub beat_locked_wts: Vec<BTreeSet<usize>>,
    pub beat_allowed_g: Vec<BTreeSet<usize>>,
    pub force_db_boundary: Vec<bool>,
    pub constraint_changed: Vec<bool>,
    pub in_wts_split_zone: Vec<bool>,
    pub future_locked: Vec<bool>,
    pub has_eff_locks: bool,
    pub prefix_wts_count: Vec<usize>,
    pub prefix_g_allowed: Vec<BTreeSet<usize>>,
}

/// Parse and validate user locks upfront (fails closed even on short grids).
pub(crate) fn parse_and_validate_refiner_locks(
    beats_sec: &[f64],
    locks: &[UserOverrideLock],
    grid_locks: &[UserOverrideLock],
    n_gc_avail: usize,
) -> Result<ParsedRefinerLocks, ReconcilerError> {
    let eff_locks: Vec<UserOverrideLock> = if !locks.is_empty() {
        locks.to_vec()
    } else {
        grid_locks.to_vec()
    };
    let n_b = beats_sec.len();
    let beat_end_horizon = if n_b > 0 {
        beats_sec[n_b - 1] + 1.0
    } else {
        1e9
    };

    let mut grp_spans: Vec<LockSpanInt> = Vec::new();
    let mut wts_spans: Vec<LockSpanInt> = Vec::new();
    let mut tempo_spans: Vec<(f64, f64, f64)> = Vec::new();
    let mut locked_db_beats: BTreeSet<usize> = BTreeSet::new();

    for lk in &eff_locks {
        let t0 = lk.time_sec;
        if !t0.is_finite() {
            return Err(ReconcilerError::InvalidArgument(format!(
                "Non-finite lock time_sec={t0:?} for {:?}.",
                lk.kind
            )));
        }
        let t1 = if let Some(t1_raw) = lk.end_time_sec {
            if !t1_raw.is_finite() {
                return Err(ReconcilerError::InvalidArgument(format!(
                    "Non-finite lock end_time_sec={t1_raw:?} for {:?}.",
                    lk.kind
                )));
            }
            if !matches!(lk.kind, LockKind::Downbeat | LockKind::Beat) && t1_raw <= t0 + 1e-9 {
                continue;
            }
            t1_raw
        } else {
            beat_end_horizon.max(t0 + 1.0)
        };

        match lk.kind {
            LockKind::Downbeat | LockKind::Beat if n_b > 0 => {
                let mut best_bi = 0usize;
                let mut best_dist = (beats_sec[0] - t0).abs();
                for (k, &bt) in beats_sec.iter().enumerate().skip(1) {
                    let d = (bt - t0).abs();
                    if d < best_dist {
                        best_dist = d;
                        best_bi = k;
                    }
                }
                if best_dist > 0.05 {
                    let kind_label = if lk.kind == LockKind::Downbeat {
                        "Downbeat"
                    } else {
                        "Beat"
                    };
                    return Err(ReconcilerError::InfeasibleLocks(format!(
                        "{kind_label} lock at {t0:.3}s has no matching beat within 50ms."
                    )));
                }
                if lk.kind == LockKind::Downbeat {
                    locked_db_beats.insert(best_bi);
                }
            }
            LockKind::Grouping => {
                if let Some(g_id) = lock_value_as_int(lk.value) {
                    let max_g = NUM_PULSE_GROUPINGS.min(n_gc_avail) as i32;
                    if g_id < 0 || g_id >= max_g {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid grouping lock value={g_id}."
                        )));
                    }
                    grp_spans.push(LockSpanInt {
                        t0,
                        t1,
                        val: g_id as usize,
                    });
                }
            }
            LockKind::WrittenTs => {
                if let Some(w_id) = lock_value_as_int(lk.value) {
                    if w_id < 0 || w_id >= WRITTEN_TS_NAMES.len() as i32 {
                        return Err(ReconcilerError::InvalidArgument(format!(
                            "Invalid written_ts lock value={w_id}."
                        )));
                    }
                    wts_spans.push(LockSpanInt {
                        t0,
                        t1,
                        val: w_id as usize,
                    });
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
                }
            }
            LockKind::Downbeat | LockKind::Beat => {}
        }
    }

    for i in 0..grp_spans.len() {
        let a = grp_spans[i];
        for b in grp_spans.iter().skip(i + 1) {
            if a.val != b.val && a.t0.max(b.t0) < a.t1.min(b.t1) - 1e-6 {
                return Err(ReconcilerError::InfeasibleLocks(format!(
                    "Conflicting overlapping grouping locks ({} vs {}).",
                    a.val, b.val
                )));
            }
        }
    }
    for i in 0..wts_spans.len() {
        let a = wts_spans[i];
        for b in wts_spans.iter().skip(i + 1) {
            if a.val != b.val && a.t0.max(b.t0) < a.t1.min(b.t1) - 1e-6 {
                return Err(ReconcilerError::InfeasibleLocks(format!(
                    "Conflicting overlapping written_ts locks ({} vs {}).",
                    a.val, b.val
                )));
            }
        }
    }
    for i in 0..tempo_spans.len() {
        let (a0, a1, sa) = tempo_spans[i];
        for &(b0, b1, sb) in tempo_spans.iter().skip(i + 1) {
            if (sa - sb).abs() > 1e-6 && a0.max(b0) < a1.min(b1) - 1e-6 {
                return Err(ReconcilerError::InfeasibleLocks(format!(
                    "Conflicting overlapping tempo_scale locks ({sa} vs {sb})."
                )));
            }
        }
    }
    for &g_sp in &grp_spans {
        let compat_g = compatible_written_ts_ids(g_sp.val);
        for &w_sp in &wts_spans {
            if g_sp.t0.max(w_sp.t0) < g_sp.t1.min(w_sp.t1) - 1e-6 && !compat_g.contains(&w_sp.val) {
                return Err(ReconcilerError::InfeasibleLocks(format!(
                    "Incompatible overlapping grouping={} and written_ts={} locks.",
                    g_sp.val, w_sp.val
                )));
            }
        }
    }

    Ok(ParsedRefinerLocks {
        eff_locks,
        grp_spans,
        wts_spans,
        locked_db_beats,
    })
}

/// Build active grouping set and per-beat grouping/written-TS lock constraints.
pub(crate) fn build_beat_constraint_table(
    beats_sec: &[f64],
    parsed: &ParsedRefinerLocks,
    n_gc: usize,
) -> Result<BeatMetreConstraintTable, ReconcilerError> {
    let n_b = beats_sec.len();
    let mut active_groupings: Vec<usize> = BM_DP_GROUPINGS
        .iter()
        .copied()
        .filter(|&g| g < n_gc)
        .collect();
    for &sp in &parsed.grp_spans {
        if sp.val < n_gc && !active_groupings.contains(&sp.val) {
            active_groupings.push(sp.val);
        }
    }
    let other_wts_id = WRITTEN_TS_NAMES.len().saturating_sub(1);
    for &sp in &parsed.wts_spans {
        if sp.val == other_wts_id {
            continue;
        }
        let max_g = (NUM_PULSE_GROUPINGS - 1).min(n_gc);
        for g_cand in 0..max_g {
            if !active_groupings.contains(&g_cand) && compatible_written_ts_ids(g_cand).contains(&sp.val) {
                active_groupings.push(g_cand);
            }
        }
    }

    let mut beat_locked_g: Vec<Option<usize>> = vec![None; n_b];
    let wts_raw: Vec<(f64, f64, usize)> = parsed
        .wts_spans
        .iter()
        .map(|sp| (sp.t0, sp.t1, sp.val))
        .collect();
    let beat_locked_wts: Vec<BTreeSet<usize>> = assign_beat_written_ts_locks(beats_sec, &wts_raw);
    let mut beat_allowed_g: Vec<BTreeSet<usize>> = Vec::with_capacity(n_b);
    let mut force_db_boundary: Vec<bool> = vec![false; n_b];
    let mut constraint_changed: Vec<bool> = vec![false; n_b];

    for i in 0..n_b {
        let bt = beats_sec[i];

        let mut g_req: Option<usize> = None;
        for &sp in &parsed.grp_spans {
            if sp.t0 - 0.03 <= bt && bt < sp.t1 - 0.03 {
                g_req = Some(sp.val);
                break;
            }
        }

        let w_reqs = &beat_locked_wts[i];
        if w_reqs.len() > 1 {
            return Err(ReconcilerError::InfeasibleLocks(format!(
                "Multiple conflicting written_ts locks intersect beat {i} ({bt:.3}s)."
            )));
        }

        let mut allowed: BTreeSet<usize> = if let Some(gr) = g_req {
            if active_groupings.contains(&gr) {
                BTreeSet::from([gr])
            } else {
                BTreeSet::new()
            }
        } else {
            active_groupings.iter().copied().collect()
        };
        if !w_reqs.is_empty() {
            allowed.retain(|&g| {
                let compat = compatible_written_ts_ids(g);
                w_reqs.iter().all(|w| compat.contains(w))
            });
        }
        if allowed.is_empty() {
            return Err(ReconcilerError::InfeasibleLocks(format!(
                "Conflicting grouping/written_ts locks leave no compatible grouping at beat {i} ({bt:.3}s)."
            )));
        }

        beat_locked_g[i] = g_req;
        beat_allowed_g.push(allowed);

        if i > 0 {
            if beat_locked_g[i] != beat_locked_g[i - 1]
                || beat_locked_wts[i] != beat_locked_wts[i - 1]
            {
                constraint_changed[i] = true;
            }
            if !beat_locked_wts[i - 1].is_empty()
                && !beat_locked_wts[i].is_empty()
                && beat_locked_wts[i - 1] != beat_locked_wts[i]
            {
                force_db_boundary[i] = true;
            }
        }
    }

    let mut in_wts_split_zone: Vec<bool> = vec![false; n_b];
    let mut prev_nonempty_wts: Option<usize> = None;
    let mut prev_wts_idx = 0usize;
    for i in 0..n_b {
        if let Some(&w_cur) = beat_locked_wts[i].iter().next() {
            if let Some(w_prev) = prev_nonempty_wts {
                if w_cur != w_prev {
                    for slot in &mut in_wts_split_zone[(prev_wts_idx + 1)..=i] {
                        *slot = true;
                    }
                }
            }
            prev_nonempty_wts = Some(w_cur);
            prev_wts_idx = i;
        }
    }

    let mut future_locked = vec![false; n_b];
    let mut seen_lock = false;
    for i in (0..n_b).rev() {
        let constrained = beat_locked_g[i].is_some()
            || !beat_locked_wts[i].is_empty()
            || parsed.locked_db_beats.contains(&i)
            || force_db_boundary[i];
        seen_lock = seen_lock || constrained;
        future_locked[i] = seen_lock;
    }

    let has_eff_locks = !parsed.eff_locks.is_empty();
    let mut prefix_wts_count = vec![0usize; n_b];
    let mut prefix_g_allowed = Vec::with_capacity(if has_eff_locks { n_b } else { 0 });
    if has_eff_locks {
        let mut seen_pref_w: BTreeSet<usize> = BTreeSet::new();
        let mut pref_g: BTreeSet<usize> = active_groupings.iter().copied().collect();
        for i in 0..n_b {
            seen_pref_w.extend(beat_locked_wts[i].iter().copied());
            pref_g.retain(|g| beat_allowed_g[i].contains(g));
            prefix_wts_count[i] = seen_pref_w.len();
            prefix_g_allowed.push(pref_g.clone());
        }
    }

    Ok(BeatMetreConstraintTable {
        active_groupings,
        beat_locked_wts,
        beat_allowed_g,
        force_db_boundary,
        constraint_changed,
        in_wts_split_zone,
        future_locked,
        has_eff_locks,
        prefix_wts_count,
        prefix_g_allowed,
    })
}

pub(crate) fn bars_separate_wts_locks(
    db_list: &[usize],
    wts_spans: &[LockSpanInt],
    beat_locked_wts: &[BTreeSet<usize>],
    n_b: usize,
) -> bool {
    if wts_spans.is_empty() || db_list.is_empty() {
        return true;
    }
    for (b_j, &db_s) in db_list.iter().enumerate() {
        let k_start = if b_j == 0 { 0 } else { db_s };
        let db_e = if b_j + 1 < db_list.len() {
            db_list[b_j + 1]
        } else {
            n_b
        };
        let mut seen_w: Option<usize> = None;
        for wset in &beat_locked_wts[k_start..db_e] {
            for &w in wset {
                match seen_w {
                    None => seen_w = Some(w),
                    Some(prev) if prev != w => return false,
                    _ => {}
                }
            }
        }
    }
    true
}

pub(crate) fn candidate_satisfies_pickup_and_wts(
    db_list: &[usize],
    g_list: &[usize],
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
    n_b: usize,
) -> bool {
    if db_list.is_empty() || g_list.is_empty() {
        return false;
    }
    if !bars_separate_wts_locks(db_list, &parsed.wts_spans, &tbl.beat_locked_wts, n_b) {
        return false;
    }
    if tbl.has_eff_locks && db_list[0] > 0 {
        let g0 = g_list[0];
        if !(0..db_list[0]).all(|k| tbl.beat_allowed_g[k].contains(&g0)) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn enumerate_constant_metre_hypotheses(
    n_b: usize,
    grp_lp: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    grouping_weight: f64,
    downbeat_weight: f64,
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
) -> (f64, Vec<(Vec<usize>, Vec<usize>)>) {
    let mut const_sc = -1e18_f64;
    let mut const_hyps: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    for &g_id in &tbl.active_groupings {
        if !(0..n_b).all(|i| tbl.beat_allowed_g[i].contains(&g_id)) {
            continue;
        }
        let bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id] as usize;
        let g_sum: f64 = (0..n_b).map(|i| grouping_weight * grp_lp[i * n_gc + g_id]).sum();
        let mut best_g_const_sc = -1e18_f64;
        let mut best_g_dbs: Option<Vec<usize>> = None;

        for ph0 in 0..bpb {
            let mut cand_dbs_c: Vec<usize> = Vec::new();
            let mut db_mask = vec![false; n_b];
            for (i, slot) in db_mask.iter_mut().enumerate() {
                if (i + ph0).is_multiple_of(bpb) {
                    *slot = true;
                    cand_dbs_c.push(i);
                }
            }
            if cand_dbs_c.is_empty() {
                continue;
            }
            if !parsed.locked_db_beats.iter().all(|&bi| db_mask[bi]) {
                continue;
            }
            if (0..n_b).any(|bi| tbl.force_db_boundary[bi] && !db_mask[bi]) {
                continue;
            }
            if !bars_separate_wts_locks(&cand_dbs_c, &parsed.wts_spans, &tbl.beat_locked_wts, n_b) {
                continue;
            }
            let cand_grps_c = vec![g_id; cand_dbs_c.len()];
            if tbl.has_eff_locks
                && !candidate_satisfies_pickup_and_wts(&cand_dbs_c, &cand_grps_c, parsed, tbl, n_b)
            {
                continue;
            }
            let db_sum: f64 = (0..n_b)
                .map(|i| downbeat_weight * phase_tbl.emission(i, (i + ph0) % bpb, bpb))
                .sum();
            let sc = g_sum + db_sum;
            if sc > best_g_const_sc {
                best_g_const_sc = sc;
                best_g_dbs = Some(cand_dbs_c);
            }
        }
        if let Some(best_dbs) = best_g_dbs {
            let n_bars = best_dbs.len();
            const_hyps.push((best_dbs, vec![g_id; n_bars]));
            if best_g_const_sc > const_sc {
                const_sc = best_g_const_sc;
            }
        }
    }

    (const_sc, const_hyps)
}

/// Shared same-grouping incomplete-bar penalty used identically by the DP, boundary local
/// refiner, and sequence scorer.
#[inline]
pub(crate) fn paid_resync_enabled(bar_phase_resync_cost: f64, incomplete_bar_switch_cost: f64) -> bool {
    incomplete_bar_switch_cost.is_finite()
        && incomplete_bar_switch_cost < 1e5
        && bar_phase_resync_cost.is_finite()
        && bar_phase_resync_cost < 1e5
}

pub(crate) fn same_grouping_incomp_penalty(
    bar_phase_resync_cost: f64,
    incomplete_bar_switch_cost: f64,
) -> f64 {
    if paid_resync_enabled(bar_phase_resync_cost, incomplete_bar_switch_cost) {
        bar_phase_resync_cost
    } else {
        incomplete_bar_switch_cost
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_incoming_grid_hypothesis(
    grid: &BeatGridV2,
    n_b: usize,
    grp_lp: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    eff_switch_cost: &[f64],
    grouping_weight: f64,
    downbeat_weight: f64,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
) -> (bool, f64, Vec<usize>, Vec<usize>) {
    if grid.downbeat_indices.is_empty() || grid.metre_segments.is_empty() {
        return (false, -1e18, Vec::new(), Vec::new());
    }
    let mut db_set: BTreeSet<usize> = BTreeSet::new();
    for &di in &grid.downbeat_indices {
        if di < n_b {
            db_set.insert(di);
        }
    }
    if db_set.is_empty() {
        return (false, -1e18, Vec::new(), Vec::new());
    }
    let raw_inc_dbs: Vec<usize> = db_set.iter().copied().collect();
    let beat_seg = grid.beat_seg();
    let use_lut = beat_seg.len() == n_b;
    let inc_g: Vec<usize> = (0..n_b)
        .map(|i| {
            let g_raw = if use_lut {
                grid.metre_segments[beat_seg[i]].pulse_grouping_id
            } else {
                grid.segment_at_beat(i as isize).pulse_grouping_id
            };
            g_raw.min(n_gc - 1)
        })
        .collect();

    let inc_locks_ok = parsed.locked_db_beats.is_subset(&db_set)
        && (0..n_b).all(|i| !tbl.force_db_boundary[i] || db_set.contains(&i))
        && (0..n_b).all(|i| tbl.beat_allowed_g[i].contains(&inc_g[i]))
        && bars_separate_wts_locks(&raw_inc_dbs, &parsed.wts_spans, &tbl.beat_locked_wts, n_b);

    if !inc_locks_ok {
        return (false, -1e18, Vec::new(), Vec::new());
    }

    let mut inc_sc = 0.0_f64;
    let db0 = raw_inc_dbs[0];
    let bpb0 = (PULSE_GROUPING_BEATS_PER_BAR[inc_g[db0]] as usize).max(1);
    let mut cur_ph = 0usize;
    let mut prev_db_i: Option<usize> = None;
    for i in 0..n_b {
        let is_db = db_set.contains(&i);
        let ph_i = if i < db0 {
            pickup_phase(i, db0, bpb0)
        } else if is_db {
            cur_ph = 0;
            0
        } else {
            cur_ph += 1;
            cur_ph
        };
        let bpb_i = (PULSE_GROUPING_BEATS_PER_BAR[inc_g[i]] as usize).max(1);
        inc_sc += grouping_weight * grp_lp[i * n_gc + inc_g[i]]
            + downbeat_weight * phase_tbl.emission(i, ph_i, bpb_i);
        if i > 0 && inc_g[i] != inc_g[i - 1] && !tbl.constraint_changed[i] {
            inc_sc -= eff_switch_cost[i];
        }
        if is_db {
            if let Some(p_db) = prev_db_i {
                let prev_g = inc_g[p_db];
                let exp_bpb = PULSE_GROUPING_BEATS_PER_BAR[prev_g] as usize;
                let relax_cur = parsed.locked_db_beats.contains(&i)
                    || tbl.constraint_changed[i]
                    || tbl.force_db_boundary[i]
                    || tbl.in_wts_split_zone[i];
                if (i - p_db) != exp_bpb && !relax_cur {
                    inc_sc -= if inc_g[i] == prev_g {
                        same_grouping_incomp_penalty(
                            bar_phase_resync_cost,
                            incomplete_bar_switch_cost,
                        )
                    } else {
                        incomplete_bar_switch_cost
                    };
                }
            }
            prev_db_i = Some(i);
        }
    }
    let inc_bar_groupings: Vec<usize> = raw_inc_dbs.iter().map(|&di| inc_g[di]).collect();
    if tbl.has_eff_locks
        && !candidate_satisfies_pickup_and_wts(&raw_inc_dbs, &inc_bar_groupings, parsed, tbl, n_b)
    {
        return (false, -1e18, Vec::new(), Vec::new());
    }
    (true, inc_sc, raw_inc_dbs, inc_bar_groupings)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_gp_sequence(
    cand_dbs: &[usize],
    cand_grps: &[usize],
    n_b: usize,
    grp_lp: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    eff_switch_cost: &[f64],
    grouping_weight: f64,
    downbeat_weight: f64,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
) -> f64 {
    if cand_dbs.is_empty() || cand_dbs.len() != cand_grps.len() {
        return -1e18;
    }
    let mut is_db = vec![false; n_b];
    for &di in cand_dbs {
        if di < n_b {
            is_db[di] = true;
        }
    }
    let mut beat_g = vec![cand_grps[0]; n_b];
    for (b_idx, &db_i) in cand_dbs.iter().enumerate() {
        let nxt_db = if b_idx + 1 < cand_dbs.len() {
            cand_dbs[b_idx + 1]
        } else {
            n_b
        };
        let start_fill = if b_idx == 0 { 0 } else { db_i };
        for slot in &mut beat_g[start_fill..nxt_db] {
            *slot = cand_grps[b_idx];
        }
    }

    let mut sc_tot = 0.0_f64;
    let db0 = cand_dbs.iter().copied().find(|&di| di < n_b);
    let bpb0 = db0
        .map(|d0| (PULSE_GROUPING_BEATS_PER_BAR[beat_g[d0]] as usize).max(1))
        .unwrap_or_else(|| (PULSE_GROUPING_BEATS_PER_BAR[cand_grps[0]] as usize).max(1));
    let mut cur_ph = 0usize;
    for k in 0..n_b {
        let ph_k = match db0 {
            Some(d0) if k < d0 => pickup_phase(k, d0, bpb0),
            Some(_) if is_db[k] => {
                cur_ph = 0;
                0
            }
            Some(_) => {
                cur_ph += 1;
                cur_ph
            }
            None => 1,
        };
        let bpb_k = (PULSE_GROUPING_BEATS_PER_BAR[beat_g[k]] as usize).max(1);
        sc_tot += grouping_weight * grp_lp[k * n_gc + beat_g[k]]
            + downbeat_weight * phase_tbl.emission(k, ph_k, bpb_k);
    }
    for b_idx in 1..cand_dbs.len() {
        let prev_db = cand_dbs[b_idx - 1];
        let cur_db = cand_dbs[b_idx];
        let g_prev = cand_grps[b_idx - 1];
        let g_cur = cand_grps[b_idx];
        if g_cur != g_prev && !tbl.constraint_changed[cur_db] {
            sc_tot -= eff_switch_cost[cur_db];
        }
        let exp_bpb = PULSE_GROUPING_BEATS_PER_BAR[g_prev] as usize;
        let relax_cur = parsed.locked_db_beats.contains(&cur_db)
            || tbl.constraint_changed[cur_db]
            || tbl.force_db_boundary[cur_db]
            || tbl.in_wts_split_zone[cur_db];
        if (cur_db - prev_db) != exp_bpb && !relax_cur {
            sc_tot -= if g_cur == g_prev {
                same_grouping_incomp_penalty(bar_phase_resync_cost, incomplete_bar_switch_cost)
            } else {
                incomplete_bar_switch_cost
            };
        }
    }
    sc_tot
}

#[allow(clippy::too_many_arguments)]
fn run_bm_grouping_dp_single(
    n_b: usize,
    db_p: &[f64],
    grp_lp: &[f64],
    grp_p: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    eff_switch_cost: &[f64],
    strong_g_peak_vec: &[bool],
    grouping_weight: f64,
    downbeat_weight: f64,
    min_dwell_bars: usize,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    bar_phase_resync_min_dwell_bars: usize,
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
    no_pickup: bool,
) -> (f64, bool, Vec<usize>, Vec<usize>) {
    let mut states: Vec<(usize, usize)> = Vec::new();
    let mut db_state_of_g = [usize::MAX; NUM_PULSE_GROUPINGS];
    let mut eob_state_of_g = [usize::MAX; NUM_PULSE_GROUPINGS];
    let mut state_lookup = vec![usize::MAX; NUM_PULSE_GROUPINGS * 16];

    for &g_id in &tbl.active_groupings {
        let bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id] as usize;
        for ph in 0..bpb {
            let s_idx = states.len();
            states.push((g_id, ph));
            state_lookup[g_id * 16 + ph] = s_idx;
            if ph == 0 {
                db_state_of_g[g_id] = s_idx;
            }
            if ph + 1 == bpb {
                eob_state_of_g[g_id] = s_idx;
            }
        }
    }
    let n_s = states.len();
    let mut em_mat = vec![0.0_f64; n_b * n_s];
    let mut state_allowed = vec![true; n_b * n_s];

    for (s_idx, &(g_id, ph)) in states.iter().enumerate() {
        let bpb = PULSE_GROUPING_BEATS_PER_BAR[g_id] as usize;
        for i in 0..n_b {
            let mut ok = tbl.beat_allowed_g[i].contains(&g_id);
            if ok
                && (parsed.locked_db_beats.contains(&i) || tbl.force_db_boundary[i])
                && ph != 0
            {
                ok = false;
            }
            if ok && ph > 0 && !parsed.wts_spans.is_empty() {
                let k_lo = i.saturating_sub(ph);
                let mut seen_w: Option<usize> = None;
                for wset in &tbl.beat_locked_wts[k_lo..=i] {
                    for &w in wset {
                        match seen_w {
                            None => seen_w = Some(w),
                            Some(prev) if prev != w => {
                                ok = false;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !ok {
                        break;
                    }
                }
            }
            if ok {
                em_mat[i * n_s + s_idx] = grouping_weight * grp_lp[i * n_gc + g_id]
                    + downbeat_weight * phase_tbl.emission(i, ph, bpb);
            } else {
                state_allowed[i * n_s + s_idx] = false;
                em_mat[i * n_s + s_idx] = -1e12;
            }
        }
    }

    let eff_dwell_cap = min_dwell_bars.max(1);
    let use_paid_resync = paid_resync_enabled(bar_phase_resync_cost, incomplete_bar_switch_cost);
    let req_d_resync = bar_phase_resync_min_dwell_bars.max(1);
    let dp_dwell_cap = if use_paid_resync {
        eff_dwell_cap.max(req_d_resync)
    } else {
        eff_dwell_cap
    };
    let eff_nd = dp_dwell_cap + 1;
    let non_db_pairs: Vec<(usize, usize)> = states
        .iter()
        .enumerate()
        .filter_map(|(s_idx, &(g_id, ph))| {
            if ph > 0 {
                Some((s_idx, state_lookup[g_id * 16 + (ph - 1)]))
            } else {
                None
            }
        })
        .collect();

    let neg_inf = -1e18_f64;
    let mut dp_prev = vec![neg_inf; n_s * eff_nd];
    let mut dp_cur = vec![neg_inf; n_s * eff_nd];
    let mut bp = vec![0_i32; n_b * n_s * eff_nd];

    for (s_idx, &(g_id, ph)) in states.iter().enumerate() {
        if !state_allowed[s_idx] || (no_pickup && ph > 0) {
            continue;
        }
        let d0 = if ph == 0 { 1 } else { 0 };
        if tbl.has_eff_locks
            && d0 == 0
            && (tbl.prefix_wts_count[0] > 1 || !tbl.prefix_g_allowed[0].contains(&g_id))
        {
            continue;
        }
        dp_prev[s_idx * eff_nd + d0] = em_mat[s_idx];
    }

    for i in 1..n_b {
        dp_cur.fill(neg_inf);
        let relax_here = parsed.locked_db_beats.contains(&i)
            || tbl.constraint_changed[i]
            || tbl.force_db_boundary[i]
            || tbl.in_wts_split_zone[i];
        let allow_same_g_resync = parsed.locked_db_beats.contains(&i)
            || tbl.force_db_boundary[i]
            || tbl.in_wts_split_zone[i];

        // (a) Within-bar continuation (ph > 0)
        for &(s_idx, prev_s) in &non_db_pairs {
            if !state_allowed[i * n_s + s_idx] {
                continue;
            }
            let em_v = em_mat[i * n_s + s_idx];
            for d in 0..eff_nd {
                dp_cur[s_idx * eff_nd + d] = dp_prev[prev_s * eff_nd + d] + em_v;
                bp[(i * n_s + s_idx) * eff_nd + d] = (prev_s * eff_nd + d) as i32;
            }
            if tbl.has_eff_locks {
                let g_s = states[s_idx].0;
                if tbl.prefix_wts_count[i] > 1 || !tbl.prefix_g_allowed[i].contains(&g_s) {
                    dp_cur[s_idx * eff_nd] = neg_inf;
                }
            }
        }

        // (b) Same-grouping next bar (ph == 0)
        for &g_id in &tbl.active_groupings {
            let db_s = db_state_of_g[g_id];
            if !state_allowed[i * n_s + db_s] {
                continue;
            }
            let eob_s = eob_state_of_g[g_id];
            let em_v = em_mat[i * n_s + db_s];
            let pickup_bar0_ok = !tbl.has_eff_locks
                || (tbl.prefix_wts_count[i] <= 1 && tbl.prefix_g_allowed[i].contains(&g_id));

            if dp_dwell_cap >= 2 {
                if pickup_bar0_ok {
                    dp_cur[db_s * eff_nd + 1] = dp_prev[eob_s * eff_nd] + em_v;
                    bp[(i * n_s + db_s) * eff_nd + 1] = (eob_s * eff_nd) as i32;
                }
                for d in 2..dp_dwell_cap {
                    dp_cur[db_s * eff_nd + d] = dp_prev[eob_s * eff_nd + (d - 1)] + em_v;
                    bp[(i * n_s + db_s) * eff_nd + d] = (eob_s * eff_nd + (d - 1)) as i32;
                }
            }
            let s_dm1 = if dp_dwell_cap == 1 && !pickup_bar0_ok {
                neg_inf
            } else {
                dp_prev[eob_s * eff_nd + (dp_dwell_cap - 1)]
            };
            let s_d = dp_prev[eob_s * eff_nd + dp_dwell_cap];
            if s_d >= s_dm1 {
                dp_cur[db_s * eff_nd + dp_dwell_cap] = s_d + em_v;
                bp[(i * n_s + db_s) * eff_nd + dp_dwell_cap] =
                    (eob_s * eff_nd + dp_dwell_cap) as i32;
            } else {
                dp_cur[db_s * eff_nd + dp_dwell_cap] = s_dm1 + em_v;
                bp[(i * n_s + db_s) * eff_nd + dp_dwell_cap] =
                    (eob_s * eff_nd + (dp_dwell_cap - 1)) as i32;
            }
        }

        // (c) Cross-grouping metre switch & lock-boundary / phase-resync at ph == 0
        let strong_peak = strong_g_peak_vec[i];
        let sw_cost = if tbl.constraint_changed[i] {
            0.0
        } else {
            eff_switch_cost[i]
        };
        let incomp_pen_val = if relax_here {
            0.0
        } else {
            incomplete_bar_switch_cost
        };
        let rem_beats = n_b - i;

        let mut e1_sc = neg_inf;
        let mut e1_flat = 0_i32;
        let mut e1_g = usize::MAX;
        let mut e2_sc = neg_inf;
        let mut e2_flat = 0_i32;

        let mut a1_sc = neg_inf;
        let mut a1_flat = 0_i32;
        let mut a1_g = usize::MAX;
        let mut a2_sc = neg_inf;
        let mut a2_flat = 0_i32;

        let min_d_incomp = if relax_here { 0 } else { eff_dwell_cap.min(2) };
        let min_d_cross = if tbl.has_eff_locks {
            min_d_incomp.max(1)
        } else {
            min_d_incomp
        };
        let mut same_g_resync: [Option<(f64, i32)>; NUM_PULSE_GROUPINGS] =
            [None; NUM_PULSE_GROUPINGS];

        let argmax_range = |row_s: usize, d_start: usize| -> usize {
            let base = row_s * eff_nd;
            let mut best_d = d_start;
            let mut best_v = dp_prev[base + d_start];
            for d in (d_start + 1)..eff_nd {
                let v = dp_prev[base + d];
                if v > best_v {
                    best_v = v;
                    best_d = d;
                }
            }
            best_d
        };

        for &g_prev in &tbl.active_groupings {
            let bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[g_prev] as usize;
            let eob_s_p = eob_state_of_g[g_prev];
            let d_eob = if relax_here {
                if tbl.has_eff_locks {
                    argmax_range(eob_s_p, 1)
                } else {
                    argmax_range(eob_s_p, 0)
                }
            } else if strong_peak {
                argmax_range(eob_s_p, 1)
            } else {
                argmax_range(eob_s_p, eff_dwell_cap)
            };
            let cand_eob = dp_prev[eob_s_p * eff_nd + d_eob] - sw_cost;
            let flat_eob = (eob_s_p * eff_nd + d_eob) as i32;
            if cand_eob > e1_sc {
                e2_sc = e1_sc;
                e2_flat = e1_flat;
                e1_sc = cand_eob;
                e1_flat = flat_eob;
                e1_g = g_prev;
            } else if cand_eob > e2_sc {
                e2_sc = cand_eob;
                e2_flat = flat_eob;
            }

            let mut best_g_sc = cand_eob;
            let mut best_g_flat = flat_eob;
            let mut best_incomp_raw_sc = neg_inf;
            let mut best_incomp_raw_flat = 0_i32;

            if incomp_pen_val < 1e5 {
                let min_d_req_cross = if relax_here || strong_peak {
                    min_d_cross
                } else {
                    eff_dwell_cap
                };
                let min_d_req_same = if relax_here || strong_peak {
                    min_d_incomp
                } else {
                    eff_dwell_cap
                };
                let same_d0_ok = !tbl.has_eff_locks
                    || (tbl.prefix_wts_count[i] <= 1 && tbl.prefix_g_allowed[i].contains(&g_prev));

                for ph_prev in 0..(bpb_prev - 1) {
                    let prev_s = state_lookup[g_prev * 16 + ph_prev];
                    let d_prev_cross = if min_d_req_cross < dp_dwell_cap {
                        argmax_range(prev_s, min_d_req_cross)
                    } else {
                        dp_dwell_cap
                    };
                    let raw_prev_cross = dp_prev[prev_s * eff_nd + d_prev_cross];
                    let cand_inc = raw_prev_cross - sw_cost - incomp_pen_val;
                    if cand_inc > best_g_sc {
                        best_g_sc = cand_inc;
                        best_g_flat = (prev_s * eff_nd + d_prev_cross) as i32;
                    }

                    let start_d_same = if min_d_req_same > 0 || same_d0_ok {
                        min_d_req_same
                    } else {
                        eff_dwell_cap.min(1)
                    };
                    let d_prev_same = if start_d_same < dp_dwell_cap {
                        argmax_range(prev_s, start_d_same)
                    } else {
                        dp_dwell_cap
                    };
                    let raw_prev_same = dp_prev[prev_s * eff_nd + d_prev_same];
                    if raw_prev_same - incomp_pen_val > best_incomp_raw_sc {
                        best_incomp_raw_sc = raw_prev_same - incomp_pen_val;
                        best_incomp_raw_flat = (prev_s * eff_nd + d_prev_same) as i32;
                    }
                }
            }
            if allow_same_g_resync && best_incomp_raw_sc > -1e17 {
                same_g_resync[g_prev] = Some((best_incomp_raw_sc, best_incomp_raw_flat));
            }
            if best_g_sc > a1_sc {
                a2_sc = a1_sc;
                a2_flat = a1_flat;
                a1_sc = best_g_sc;
                a1_flat = best_g_flat;
                a1_g = g_prev;
            } else if best_g_sc > a2_sc {
                a2_sc = best_g_sc;
                a2_flat = best_g_flat;
            }
        }

        let db_p_i = db_p[i];
        for &g_new in &tbl.active_groupings {
            let db_s = db_state_of_g[g_new];
            if !state_allowed[i * n_s + db_s] {
                continue;
            }
            let bpb_new = PULSE_GROUPING_BEATS_PER_BAR[g_new] as usize;
            if strong_peak
                || relax_here
                || tbl.future_locked[i]
                || rem_beats >= eff_dwell_cap * bpb_new
            {
                let allow_incomp =
                    relax_here || strong_peak || (db_p_i >= 0.90 && grp_p[i * n_gc + g_new] >= 0.85);
                let (mut best_sw_sc, mut best_sw_flat) = if allow_incomp {
                    if g_new == a1_g {
                        (a2_sc, a2_flat)
                    } else {
                        (a1_sc, a1_flat)
                    }
                } else if g_new == e1_g {
                    (e2_sc, e2_flat)
                } else {
                    (e1_sc, e1_flat)
                };
                if allow_same_g_resync {
                    if let Some((sg_sc, sg_flat)) = same_g_resync[g_new] {
                        if sg_sc > best_sw_sc {
                            best_sw_sc = sg_sc;
                            best_sw_flat = sg_flat;
                        }
                    }
                }
                if best_sw_sc > -1e17 {
                    let total_cand = best_sw_sc + em_mat[i * n_s + db_s];
                    if total_cand > dp_cur[db_s * eff_nd + 1] {
                        dp_cur[db_s * eff_nd + 1] = total_cand;
                        bp[(i * n_s + db_s) * eff_nd + 1] = best_sw_flat;
                    }
                }
            }

            // (d) Bounded same-grouping phase-slip resync
            if use_paid_resync
                && !relax_here
                && bpb_new >= 2
                && rem_beats >= req_d_resync * bpb_new
            {
                debug_assert!(!allow_same_g_resync);
                let mut best_raw = neg_inf;
                let mut best_flat_r = 0_i32;
                for ph_prev in 0..(bpb_new - 1) {
                    let prev_s = state_lookup[g_new * 16 + ph_prev];
                    let base = prev_s * eff_nd;
                    for d_p in req_d_resync..eff_nd {
                        let v = dp_prev[base + d_p];
                        if v > best_raw {
                            best_raw = v;
                            best_flat_r = (base + d_p) as i32;
                        }
                    }
                }
                if best_raw > -1e17 {
                    let tot_r = best_raw - bar_phase_resync_cost + em_mat[i * n_s + db_s];
                    if tot_r > dp_cur[db_s * eff_nd + 1] {
                        dp_cur[db_s * eff_nd + 1] = tot_r;
                        bp[(i * n_s + db_s) * eff_nd + 1] = best_flat_r;
                    }
                }
            }
        }

        std::mem::swap(&mut dp_prev, &mut dp_cur);
    }

    let mut best_flat = 0usize;
    let mut sc_out = dp_prev[0];
    for (idx, &v) in dp_prev.iter().enumerate().skip(1) {
        if v > sc_out {
            sc_out = v;
            best_flat = idx;
        }
    }
    let valid_out = sc_out > -1e11;
    let mut db_indices_out: Vec<usize> = Vec::new();
    let mut bar_groupings_out: Vec<usize> = Vec::new();

    if valid_out {
        let mut dp_path = vec![0usize; n_b];
        let mut cur_flat = best_flat;
        for i in (0..n_b).rev() {
            let s_idx = cur_flat / eff_nd;
            dp_path[i] = s_idx;
            if i > 0 {
                let d_idx = cur_flat % eff_nd;
                cur_flat = bp[(i * n_s + s_idx) * eff_nd + d_idx] as usize;
            }
        }
        for (i, &s_idx) in dp_path.iter().enumerate() {
            let (g_id, ph) = states[s_idx];
            if ph == 0 {
                db_indices_out.push(i);
                bar_groupings_out.push(g_id);
            }
        }
        if db_indices_out.is_empty() {
            db_indices_out.push(0);
            bar_groupings_out.push(states[dp_path[0]].0);
        }
    }

    (sc_out, valid_out, db_indices_out, bar_groupings_out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dp_with_pickup_guard(
    n_b: usize,
    db_p: &[f64],
    grp_lp: &[f64],
    grp_p: &[f64],
    n_gc: usize,
    phase_tbl: &PhaseEmissionTable,
    eff_switch_cost: &[f64],
    strong_g_peak_vec: &[bool],
    grouping_weight: f64,
    downbeat_weight: f64,
    min_dwell_bars: usize,
    incomplete_bar_switch_cost: f64,
    bar_phase_resync_cost: f64,
    bar_phase_resync_min_dwell_bars: usize,
    parsed: &ParsedRefinerLocks,
    tbl: &BeatMetreConstraintTable,
) -> (f64, bool, Vec<usize>, Vec<usize>) {
    let (sc_r, ok_r, dbs_r, grps_r) = run_bm_grouping_dp_single(
        n_b,
        db_p,
        grp_lp,
        grp_p,
        n_gc,
        phase_tbl,
        eff_switch_cost,
        strong_g_peak_vec,
        grouping_weight,
        downbeat_weight,
        min_dwell_bars,
        incomplete_bar_switch_cost,
        bar_phase_resync_cost,
        bar_phase_resync_min_dwell_bars,
        parsed,
        tbl,
        false,
    );
    if tbl.has_eff_locks
        && (!ok_r || !candidate_satisfies_pickup_and_wts(&dbs_r, &grps_r, parsed, tbl, n_b))
    {
        let (sc_np, ok_np, dbs_np, grps_np) = run_bm_grouping_dp_single(
            n_b,
            db_p,
            grp_lp,
            grp_p,
            n_gc,
            phase_tbl,
            eff_switch_cost,
            strong_g_peak_vec,
            grouping_weight,
            downbeat_weight,
            min_dwell_bars,
            incomplete_bar_switch_cost,
            bar_phase_resync_cost,
            bar_phase_resync_min_dwell_bars,
            parsed,
            tbl,
            true,
        );
        if ok_np && candidate_satisfies_pickup_and_wts(&dbs_np, &grps_np, parsed, tbl, n_b) {
            return (sc_np, true, dbs_np, grps_np);
        }
        return (-1e18, false, Vec::new(), Vec::new());
    }
    (sc_r, ok_r, dbs_r, grps_r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::locks::{LockKind, LockValue};
    use score_domain::vocabulary::NUM_WRITTEN_TS;

    #[test]
    fn dp_score_gp_sequence_exact_penalty_parity_and_dwell_floor() {
        let n_b = 96usize; // 24 bars of 4/4
        let n_gc = NUM_PULSE_GROUPINGS;
        let grp_4s = 2usize;

        let build_fixture = |slip_beat: usize, strong_peak_at_slip: bool| {
            let mut db_p = vec![0.02_f64; n_b];
            for b in (0..slip_beat).step_by(4) {
                db_p[b] = 0.94;
            }
            for b in (slip_beat..n_b).step_by(4) {
                db_p[b] = 0.94;
            }
            let log_db: Vec<f64> = db_p.iter().map(|&p| p.ln()).collect();
            let log_not_db: Vec<f64> = db_p.iter().map(|&p| (1.0 - p).ln()).collect();
            let mut grp_lp = vec![-6.0_f64; n_b * n_gc];
            let mut grp_p = vec![0.0_f64; n_b * n_gc];
            for i in 0..n_b {
                grp_lp[i * n_gc + grp_4s] = -0.05;
                grp_p[i * n_gc + grp_4s] = 0.95;
            }
            let mut eff_sw = vec![120.0_f64; n_b];
            let mut strong = vec![false; n_b];
            if strong_peak_at_slip {
                eff_sw[slip_beat] = 80.0;
                strong[slip_beat] = true;
            }
            (db_p, grp_lp, grp_p, log_db, log_not_db, eff_sw, strong)
        };

        // 1. Half-bar 4/4 slip (2 beats, at beat 34 after 8.5 bars) + ±1-beat slip (beat 35)
        //    under strong_peak on/off, locked_db (relax_here on/off), wts_change / constraint_changed on/off.
        for &(slip_b, strong_pk, use_db_lock, use_wts_change, use_grp_end) in &[
            (34, false, false, false, false),
            (34, true, false, false, false),
            (35, false, false, false, false),
            (34, false, true, false, false),
            (34, false, false, true, false),
            (34, false, false, false, true),
        ] {
            let (db_p, grp_lp, grp_p, log_db, log_not_db, eff_sw, strong) =
                build_fixture(slip_b, strong_pk);
            let beats: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();
            let mut locks = Vec::new();
            if use_db_lock {
                locks.push(UserOverrideLock {
                    kind: LockKind::Downbeat,
                    time_sec: beats[slip_b],
                    end_time_sec: None,
                    value: LockValue::None,
                });
            }
            if use_wts_change {
                locks.push(UserOverrideLock {
                    kind: LockKind::WrittenTs,
                    time_sec: 0.0,
                    end_time_sec: Some(beats[slip_b] - 0.1),
                    value: LockValue::Int(0), // 4/4
                });
                locks.push(UserOverrideLock {
                    kind: LockKind::WrittenTs,
                    time_sec: beats[slip_b],
                    end_time_sec: None,
                    value: LockValue::Int(4), // 2/2
                });
            }
            if use_grp_end {
                locks.push(UserOverrideLock {
                    kind: LockKind::Grouping,
                    time_sec: 0.0,
                    end_time_sec: Some(beats[slip_b] + 0.01),
                    value: LockValue::Int(grp_4s as i32), // constraint_changed at slip_b, same g
                });
            }
            let parsed = parse_and_validate_refiner_locks(&beats, &locks, &[], n_gc).unwrap();
            let tbl = build_beat_constraint_table(&beats, &parsed, n_gc).unwrap();
            let phase_tbl = PhaseEmissionTable::from_binary(log_db, log_not_db);

            let (dp_sc, ok, dbs, grps) = run_dp_with_pickup_guard(
                n_b,
                &db_p,
                &grp_lp,
                &grp_p,
                n_gc,
                &phase_tbl,
                &eff_sw,
                &strong,
                1.0,
                1.2,
                6,
                9.0,
                28.0,
                6,
                &parsed,
                &tbl,
            );
            assert!(ok && !dbs.is_empty());
            let scored = score_gp_sequence(
                &dbs,
                &grps,
                n_b,
                &grp_lp,
                n_gc,
                &phase_tbl,
                &eff_sw,
                1.0,
                1.2,
                9.0,
                28.0,
                &parsed,
                &tbl,
            );
            assert!(
                (dp_sc - scored).abs() < 1e-9,
                "DP vs scorer mismatch: dp={dp_sc}, scored={scored} (slip={slip_b}, strong={strong_pk}, db_lk={use_db_lock}, wts_chg={use_wts_change})"
            );
        }

        // 2. When bar_phase_resync_min_dwell_bars (8) > min_dwell_bars (6), a strong_peak slip at
        //    beat 26 (bar 6, dwell=7 < 8) is blocked by req_d_resync=8, while a slip at beat 34
        //    (bar 8, dwell=9 >= 8) succeeds, and DP still matches score_gp_sequence within 1e-9.
        let beats: Vec<f64> = (0..n_b).map(|i| i as f64 * 0.5).collect();
        let parsed_empty = parse_and_validate_refiner_locks(&beats, &[], &[], n_gc).unwrap();
        let tbl_empty = build_beat_constraint_table(&beats, &parsed_empty, n_gc).unwrap();

        let (db_p6, grp_lp6, grp_p6, log_db6, log_not_db6, eff_sw6, strong6) =
            build_fixture(26, true);
        let phase_tbl6 = PhaseEmissionTable::from_binary(log_db6, log_not_db6);
        let (_sc6, ok6, dbs6, grps6) = run_dp_with_pickup_guard(
            n_b,
            &db_p6,
            &grp_lp6,
            &grp_p6,
            n_gc,
            &phase_tbl6,
            &eff_sw6,
            &strong6,
            1.0,
            1.2,
            6,
            9.0,
            28.0,
            8,
            &parsed_empty,
            &tbl_empty,
        );
        assert!(ok6);
        assert!(
            !dbs6.contains(&26),
            "dwell 7 < resync_min_dwell=8 must block same-g resync even with strong_peak"
        );
        let scored6 = score_gp_sequence(
            &dbs6,
            &grps6,
            n_b,
            &grp_lp6,
            n_gc,
            &phase_tbl6,
            &eff_sw6,
            1.0,
            1.2,
            9.0,
            28.0,
            &parsed_empty,
            &tbl_empty,
        );
        assert!((_sc6 - scored6).abs() < 1e-9);

        let (db_p8, grp_lp8, grp_p8, log_db8, log_not_db8, eff_sw8, strong8) =
            build_fixture(34, false);
        let phase_tbl8 = PhaseEmissionTable::from_binary(log_db8, log_not_db8);
        let (sc8, ok8, dbs8, grps8) = run_dp_with_pickup_guard(
            n_b,
            &db_p8,
            &grp_lp8,
            &grp_p8,
            n_gc,
            &phase_tbl8,
            &eff_sw8,
            &strong8,
            1.0,
            1.2,
            6,
            9.0,
            28.0,
            8,
            &parsed_empty,
            &tbl_empty,
        );
        assert!(ok8 && dbs8.contains(&34));
        let scored8 = score_gp_sequence(
            &dbs8,
            &grps8,
            n_b,
            &grp_lp8,
            n_gc,
            &phase_tbl8,
            &eff_sw8,
            1.0,
            1.2,
            9.0,
            28.0,
            &parsed_empty,
            &tbl_empty,
        );
        assert!((sc8 - scored8).abs() < 1e-9);

        // 3. Tail lock feasibility: locked downbeat in final 3 beats must NOT be blocked by
        //    paid-resync tail gate.
        let tail_lock = [UserOverrideLock {
            kind: LockKind::Downbeat,
            time_sec: beats[n_b - 2],
            end_time_sec: None,
            value: LockValue::None,
        }];
        let parsed_tail = parse_and_validate_refiner_locks(&beats, &tail_lock, &[], n_gc).unwrap();
        let tbl_tail = build_beat_constraint_table(&beats, &parsed_tail, n_gc).unwrap();
        let (db_pt, grp_lpt, grp_pt, log_dbt, log_not_dbt, eff_swt, strongt) =
            build_fixture(n_b - 2, false);
        let phase_tblt = PhaseEmissionTable::from_binary(log_dbt, log_not_dbt);
        let (sct, okt, dbst, grpst) = run_dp_with_pickup_guard(
            n_b,
            &db_pt,
            &grp_lpt,
            &grp_pt,
            n_gc,
            &phase_tblt,
            &eff_swt,
            &strongt,
            1.0,
            1.2,
            6,
            9.0,
            28.0,
            6,
            &parsed_tail,
            &tbl_tail,
        );
        assert!(okt && dbst.contains(&(n_b - 2)));
        let scoredt = score_gp_sequence(
            &dbst,
            &grpst,
            n_b,
            &grp_lpt,
            n_gc,
            &phase_tblt,
            &eff_swt,
            1.0,
            1.2,
            9.0,
            28.0,
            &parsed_tail,
            &tbl_tail,
        );
        assert!((sct - scoredt).abs() < 1e-9);

        // 4. no_pickup=true forces beat 0 as initial downbeat even with strong pickup DB at beat 2,
        //    while still allowing a downstream paid phase resync with exact penalty parity.
        let (db_pnp, grp_lpnp, grp_pnp, log_dbnp, log_not_dbnp, eff_swnp, strongnp) =
            build_fixture(34, false);
        let phase_tblnp = PhaseEmissionTable::from_binary(log_dbnp, log_not_dbnp);
        let (scnp, oknp, dbsnp, grpsnp) = run_bm_grouping_dp_single(
            n_b,
            &db_pnp,
            &grp_lpnp,
            &grp_pnp,
            n_gc,
            &phase_tblnp,
            &eff_swnp,
            &strongnp,
            1.0,
            1.2,
            6,
            9.0,
            28.0,
            6,
            &parsed_empty,
            &tbl_empty,
            true,
        );
        assert!(oknp && dbsnp.first() == Some(&0));
        let scorednp = score_gp_sequence(
            &dbsnp,
            &grpsnp,
            n_b,
            &grp_lpnp,
            n_gc,
            &phase_tblnp,
            &eff_swnp,
            1.0,
            1.2,
            9.0,
            28.0,
            &parsed_empty,
            &tbl_empty,
        );
        assert!((scnp - scorednp).abs() < 1e-9);

        // 5. Prohibitive incomplete_bar_switch_cost (e.g. 1e6) disables paid same-grouping resync
        //    even when bar_phase_resync_cost < 1e5; min_dwell_bars=1 preserves DP/scorer parity.
        let (db_p5, grp_lp5, grp_p5, log_db5, log_not_db5, eff_sw5, strong5) =
            build_fixture(34, false);
        let phase_tbl5 = PhaseEmissionTable::from_binary(log_db5, log_not_db5);
        let (sc_incomp_off, ok_incomp_off, dbs_incomp_off, grps_incomp_off) = run_bm_grouping_dp_single(
            n_b,
            &db_p5,
            &grp_lp5,
            &grp_p5,
            n_gc,
            &phase_tbl5,
            &eff_sw5,
            &strong5,
            1.0,
            1.2,
            6,
            1e6,
            28.0,
            6,
            &parsed_empty,
            &tbl_empty,
            false,
        );
        assert!(
            ok_incomp_off && dbs_incomp_off.windows(2).all(|w| w[1] - w[0] == 4),
            "incomplete_bar_switch_cost=1e6 must block same-grouping incomplete-bar resync"
        );
        let scored_incomp_off = score_gp_sequence(
            &dbs_incomp_off,
            &grps_incomp_off,
            n_b,
            &grp_lp5,
            n_gc,
            &phase_tbl5,
            &eff_sw5,
            1.0,
            1.2,
            1e6,
            28.0,
            &parsed_empty,
            &tbl_empty,
        );
        assert!((sc_incomp_off - scored_incomp_off).abs() < 1e-9);

        let (sc_dw1, ok_dw1, dbs_dw1, grps_dw1) = run_bm_grouping_dp_single(
            n_b,
            &db_p5,
            &grp_lp5,
            &grp_p5,
            n_gc,
            &phase_tbl5,
            &eff_sw5,
            &strong5,
            1.0,
            1.2,
            1,
            9.0,
            28.0,
            6,
            &parsed_empty,
            &tbl_empty,
            false,
        );
        assert!(ok_dw1 && dbs_dw1.contains(&0) && dbs_dw1.contains(&34));
        let scored_dw1 = score_gp_sequence(
            &dbs_dw1,
            &grps_dw1,
            n_b,
            &grp_lp5,
            n_gc,
            &phase_tbl5,
            &eff_sw5,
            1.0,
            1.2,
            9.0,
            28.0,
            &parsed_empty,
            &tbl_empty,
        );
        assert!((sc_dw1 - scored_dw1).abs() < 1e-9);
        let _ = NUM_WRITTEN_TS;
    }
}

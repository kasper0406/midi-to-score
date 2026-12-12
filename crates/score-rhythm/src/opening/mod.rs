use std::collections::BTreeSet;

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, LockValue, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{argmax_first_f64, median_f64, round_ties_even};
use score_domain::vocabulary::{
    ibi_sec_to_bin, FRAME_HOP_SEC, FRAME_RATE_HZ, NUM_IBI_BINS, NUM_WRITTEN_TS,
    WRITTEN_TS_NAMES,
};

use crate::reconcile::config::{FloatElem, ReconcilerConfig, MAX_IBI_FRAMES, MIN_IBI_FRAMES};
use crate::reconcile::locks::{
    lock_value_as_float, lock_value_as_int, respects_user_locks,
};
use crate::reconcile::rescore::is_distinct_grid;

/// Summary of local opening beat-phase ambiguity for conditional hypothesis generation.
#[derive(Clone, Debug)]
pub struct OpeningPhaseContext {
    pub open_ref: BeatGridV2,
    pub ibi0: f64,
    pub mean_logodds_margin: f64,
    pub mean_onset_prob: f64,
    pub mean_phase_cos: f64,
    pub skipped: bool,
}

/// Evaluate local opening beat-phase ambiguity without triggering on clear openings or locked bars.
pub fn analyze_opening_phase_context<T: FloatElem>(
    primary: &BeatGridV2,
    event_probs: &[T],
    phase_sc: Option<&[T]>,
    n_frames: usize,
    notes: Option<&[NoteEvent]>,
    locks: &[UserOverrideLock],
) -> Option<OpeningPhaseContext> {
    if n_frames < 40 || primary.beats_sec.len() < 3 || event_probs.len() < n_frames * 3 {
        return None;
    }

    let open_ref = match notes {
        Some(ns) if !ns.is_empty() => {
            prepend_opening_beats_for_notes(primary, ns, locks, 0.25, 0.15, 0.08, 8, None, false)
        }
        _ => primary.clone(),
    };
    if open_ref.beats_sec.len() < 4 {
        return None;
    }

    let n_open = open_ref.beats_sec.len().min(8);
    let pos_ibis: Vec<f64> = open_ref.beats_sec[..n_open]
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&dt| dt.is_finite() && dt > 1e-3)
        .collect();
    let ibi0 = if !pos_ibis.is_empty() {
        median_f64(&pos_ibis).unwrap_or(0.5)
    } else {
        60.0 / primary.tempo_bpm_median.max(20.0)
    };
    let min_sec = (MIN_IBI_FRAMES as f64) * FRAME_HOP_SEC;
    let max_sec = (MAX_IBI_FRAMES as f64) * FRAME_HOP_SEC;
    if !(min_sec..=max_sec).contains(&ibi0) {
        return None;
    }

    let idx_guard = (open_ref.beats_sec.len() - 1).min(4);
    let open_guard_end = open_ref.beats_sec[idx_guard] + 0.5 * ibi0.max(0.25);
    for lk in locks {
        if matches!(lk.kind, LockKind::Beat | LockKind::Downbeat) && lk.time_sec <= open_guard_end {
            return None;
        }
    }

    let mut skipped = open_ref.beats_sec.len() > primary.beats_sec.len();
    if !skipped {
        if let Some(ns) = notes {
            if !ns.is_empty() {
                let t_first = ns
                    .iter()
                    .map(|n| n.onset_sec)
                    .fold(f64::INFINITY, f64::min);
                skipped = (primary.beats_sec[0] - t_first) > (0.35_f64).max(0.85 * ibi0);
            }
        }
    }

    let has_ph = phase_sc.is_some_and(|p| p.len() == n_frames * 2);
    let ph = phase_sc.filter(|_| has_ph);

    let mut lo_margins = Vec::new();
    let mut p_ons = Vec::new();
    let mut cos_ons = Vec::new();
    let mut cos_mids = Vec::new();

    let n_check = (open_ref.beats_sec.len() - 1).min(4);
    for i in 0..n_check {
        let ta = open_ref.beats_sec[i];
        let tb = open_ref.beats_sec[i + 1];
        let dt = tb - ta;
        if tb < 0.05 || dt < 0.16 {
            continue;
        }
        let fa = (round_ties_even(ta * FRAME_RATE_HZ) as isize).clamp(0, (n_frames - 1) as isize)
            as usize;
        let f_lo = (round_ties_even((ta + 0.25 * dt) * FRAME_RATE_HZ) as isize).max(0) as usize;
        let f_hi = ((round_ties_even((tb - 0.25 * dt) * FRAME_RATE_HZ) as isize) + 1)
            .clamp(0, n_frames as isize) as usize;
        let f_mid = (round_ties_even(0.5 * (ta + tb) * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames - 1) as isize) as usize;

        let win_lo = fa.saturating_sub(1);
        let win_hi = (fa + 2).min(n_frames);
        let mut lo_on = f64::NEG_INFINITY;
        let mut p_on = f64::NEG_INFINITY;
        for f in win_lo..win_hi {
            let base = f * 3;
            let p0 = event_probs[base].to_f64().clamp(1e-6, 1.0);
            let p_ev = (event_probs[base + 1].to_f64().clamp(1e-6, 1.0)
                + event_probs[base + 2].to_f64().clamp(1e-6, 1.0))
            .clamp(1e-6, 1.0);
            let lo = p_ev.ln() - p0.ln();
            if lo > lo_on {
                lo_on = lo;
            }
            if p_ev > p_on {
                p_on = p_ev;
            }
        }
        let lo_mid = if f_hi > f_lo {
            let mut m = f64::NEG_INFINITY;
            for f in f_lo..f_hi {
                let base = f * 3;
                let p0 = event_probs[base].to_f64().clamp(1e-6, 1.0);
                let p_ev = (event_probs[base + 1].to_f64().clamp(1e-6, 1.0)
                    + event_probs[base + 2].to_f64().clamp(1e-6, 1.0))
                .clamp(1e-6, 1.0);
                let lo = p_ev.ln() - p0.ln();
                if lo > m {
                    m = lo;
                }
            }
            m
        } else {
            -10.0
        };
        lo_margins.push(lo_on - lo_mid);
        p_ons.push(p_on);
        if let Some(p_arr) = ph {
            cos_ons.push(p_arr[fa * 2 + 1].to_f64());
            cos_mids.push(p_arr[f_mid * 2 + 1].to_f64());
        }
    }

    if lo_margins.is_empty() {
        return None;
    }
    let m_lo = lo_margins.iter().sum::<f64>() / (lo_margins.len() as f64);
    let m_pon = p_ons.iter().sum::<f64>() / (p_ons.len() as f64);
    let m_cos = if cos_ons.is_empty() {
        1.0
    } else {
        cos_ons.iter().sum::<f64>() / (cos_ons.len() as f64)
    };
    let m_cmid = if cos_mids.is_empty() {
        -1.0
    } else {
        cos_mids.iter().sum::<f64>() / (cos_mids.len() as f64)
    };

    let triggered = (m_lo < 1.10 && (m_pon < 0.62 || (ph.is_some() && m_cos < 0.50)))
        || (m_pon < 0.55 && m_lo < 2.0)
        || (skipped && (m_lo < 1.80 || (ph.is_some() && m_cos < 0.65)))
        || (ph.is_some() && m_cos < 0.50 && m_cmid > -0.35);
    if !triggered {
        return None;
    }
    Some(OpeningPhaseContext {
        open_ref,
        ibi0,
        mean_logodds_margin: m_lo,
        mean_onset_prob: m_pon,
        mean_phase_cos: m_cos,
        skipped,
    })
}

/// Generate candidate opposite half-beat opening anchor lock sequences in priority order (`3 -> 2 -> 1`).
#[allow(clippy::too_many_arguments)]
pub fn generate_opening_phase_anchor_sequences<T: FloatElem>(
    open_ref: &BeatGridV2,
    ibi0: f64,
    event_probs: &[T],
    subframe: &[T],
    phase_sc: Option<&[T]>,
    n_frames: usize,
    locks: &[UserOverrideLock],
    config: &ReconcilerConfig,
) -> Vec<(usize, Vec<UserOverrideLock>)> {
    let beats = &open_ref.beats_sec;
    if beats.len() < 4 || event_probs.len() < n_frames * 3 || subframe.len() != n_frames {
        return Vec::new();
    }
    let ph = phase_sc.filter(|p| p.len() == n_frames * 2);
    let b0 = ibi_sec_to_bin(ibi0) as isize;

    let mut p_ev = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = f * 3;
        p_ev.push(
            event_probs[base + 1].to_f64().clamp(1e-6, 1.0)
                + event_probs[base + 2].to_f64().clamp(1e-6, 1.0),
        );
    }

    let mut start_i = 0usize;
    if beats[0] >= 0.05 && beats.len() >= 5 {
        let f0 = (round_ties_even(beats[0] * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames - 1) as isize) as usize;
        let lo0 = f0.saturating_sub(1);
        let hi0 = (f0 + 2).min(n_frames);
        let p0 = p_ev[lo0..hi0]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let cos0 = ph.map(|p| p[f0 * 2 + 1].to_f64()).unwrap_or(0.0);
        if p0 >= 0.62 && cos0 >= 0.60 {
            start_i = 1;
        }
    }

    let max_step_bins = config.max_ibi_delta_bins.clamp(1, 4) as isize;
    let can_append_anchor = |acc: &[f64], t_new: f64, d_local: f64| -> bool {
        if t_new < 0.04 || t_new >= ((n_frames - 1) as f64) * FRAME_HOP_SEC {
            return false;
        }
        let min_sep = 0.20_f64
            .max((MIN_IBI_FRAMES as f64) * FRAME_HOP_SEC)
            .max(0.70 * d_local);
        for lk in locks {
            if matches!(lk.kind, LockKind::Beat | LockKind::Downbeat)
                && (t_new - lk.time_sec).abs() < min_sep
            {
                return false;
            }
        }
        if acc.is_empty() {
            return true;
        }
        let f_prev = (round_ties_even(acc[acc.len() - 1] * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames - 1) as isize);
        let f_cur =
            (round_ties_even(t_new * FRAME_RATE_HZ) as isize).clamp(0, (n_frames - 1) as isize);
        let df = (f_cur - f_prev) as i32;
        if !(MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&df) {
            return false;
        }
        let d_sec = (df as f64) * FRAME_HOP_SEC;
        if ((ibi_sec_to_bin(d_sec) as isize) - b0).abs() > 5 {
            return false;
        }
        if acc.len() >= 2 {
            let f_prev2 = (round_ties_even(acc[acc.len() - 2] * FRAME_RATE_HZ) as isize)
                .clamp(0, (n_frames - 1) as isize);
            let prev_df = f_prev - f_prev2;
            if prev_df > 0 {
                let d_prev = (prev_df as f64) * FRAME_HOP_SEC;
                if ((ibi_sec_to_bin(d_sec) as isize) - (ibi_sec_to_bin(d_prev) as isize)).abs()
                    > max_step_bins
                {
                    return false;
                }
            }
        }
        true
    };

    let mut anc_pk = Vec::new();
    let mut anc_ex = Vec::new();
    let end_i = (start_i + 4).min(beats.len() - 1);
    for i in start_i..end_i {
        let ta = beats[i];
        let tb = beats[i + 1];
        let dt = tb - ta;
        if !(0.16..=3.50).contains(&dt) {
            break;
        }
        let t_ex = 0.5 * (ta + tb);
        let f_mid = (round_ties_even(t_ex * FRAME_RATE_HZ) as isize)
            .clamp(0, (n_frames - 1) as isize) as usize;
        let f_lo = (round_ties_even((ta + 0.25 * dt) * FRAME_RATE_HZ) as isize).max(0) as usize;
        let f_hi = (round_ties_even((tb - 0.25 * dt) * FRAME_RATE_HZ) as isize)
            .min((n_frames - 1) as isize);
        let mut t_pk = t_ex;
        if f_hi >= f_lo as isize {
            let f_hi_u = f_hi as usize;
            let rel_pk = argmax_first_f64(&p_ev[f_lo..=f_hi_u]).unwrap_or(0);
            let f_pk = f_lo + rel_pk;
            if p_ev[f_pk] >= 0.28 && p_ev[f_pk] >= p_ev[f_mid] + 0.12 {
                let cand_t = ((f_pk as f64) + subframe[f_pk].to_f64()) * FRAME_HOP_SEC;
                t_pk = cand_t.max(ta + 0.20 * dt).min(tb - 0.20 * dt);
            }
        }
        if can_append_anchor(&anc_ex, t_ex, dt) {
            anc_ex.push(t_ex);
        }
        if can_append_anchor(&anc_pk, t_pk, dt) {
            anc_pk.push(t_pk);
        }
    }

    let mut seen_seqs: BTreeSet<Vec<isize>> = BTreeSet::new();
    let mut out = Vec::new();
    for count in [3usize, 2, 1] {
        for anc_list in [&anc_pk, &anc_ex] {
            if anc_list.len() < count {
                continue;
            }
            let anc_sub = &anc_list[..count];
            let key: Vec<isize> = anc_sub
                .iter()
                .map(|&t| round_ties_even(t * FRAME_RATE_HZ) as isize)
                .collect();
            if !seen_seqs.insert(key) {
                continue;
            }
            let mut cand_locks = locks.to_vec();
            for &t in anc_sub {
                cand_locks.push(UserOverrideLock {
                    kind: LockKind::Beat,
                    time_sec: t,
                    end_time_sec: None,
                    value: LockValue::None,
                });
            }
            out.push((count, cand_locks));
        }
    }
    out
}

/// Check if an opening-phase half-shift candidate satisfies locks, tempo stability, shift count, and distinctness.
pub fn accepts_opening_phase_half_shift(
    primary: &BeatGridV2,
    open_ref: &BeatGridV2,
    ibi0: f64,
    cand: &BeatGridV2,
    locks: &[UserOverrideLock],
    anchor_count: usize,
) -> bool {
    if cand.beats_sec.len() < 3 {
        return false;
    }
    if !respects_user_locks(cand, locks, None, 0, None, false) {
        return false;
    }
    let prim_bpm = primary.tempo_bpm_median.max(1e-3);
    let cand_bpm = cand.tempo_bpm_median.max(1e-3);
    if (cand_bpm / prim_bpm).log2().abs() >= 0.11 {
        return false;
    }
    let shift_tol = 0.06_f64.min(0.22 * ibi0);
    let ref_slice = &open_ref.beats_sec[..open_ref.beats_sec.len().min(8)];
    let shifts = cand
        .beats_sec
        .iter()
        .take(4)
        .filter(|&&b| {
            let min_d = ref_slice
                .iter()
                .map(|&pb| (b - pb).abs())
                .fold(f64::INFINITY, f64::min);
            min_d > shift_tol
        })
        .count();
    if shifts < anchor_count.min(2) {
        return false;
    }
    is_distinct_grid(cand, std::slice::from_ref(primary))
}

/// Backward-extrapolate opening beat(s) when real opening attacks precede `grid.beats_sec[0]`.
#[allow(clippy::too_many_arguments)]
pub fn prepend_opening_beats_for_notes(
    grid: &BeatGridV2,
    notes: &[NoteEvent],
    locks: &[UserOverrideLock],
    trigger_tol_beats: f64,
    min_trigger_sec: f64,
    stop_tol_beats: f64,
    max_prepend: usize,
    reference_grid: Option<&BeatGridV2>,
    require_tempo_evidence: bool,
) -> BeatGridV2 {
    if notes.is_empty() || grid.beats_sec.len() < 2 {
        return grid.clone();
    }
    let finite_onsets: Vec<f64> = notes
        .iter()
        .map(|n| n.onset_sec)
        .filter(|t| t.is_finite())
        .collect();
    if finite_onsets.is_empty() {
        return grid.clone();
    }
    let t_first = finite_onsets.iter().copied().fold(f64::INFINITY, f64::min);
    let b0 = grid.beats_sec[0];

    let eff_locks: &[UserOverrideLock] = if locks.is_empty() {
        &grid.locks
    } else {
        locks
    };
    for lk in eff_locks {
        if matches!(lk.kind, LockKind::Beat | LockKind::Downbeat)
            && lk.time_sec.is_finite()
            && lk.time_sec <= b0 + 0.05
        {
            return grid.clone();
        }
    }

    let open_n = grid.beats_sec.len().min(8);
    let valid_ibis: Vec<f64> = grid.beats_sec[..open_n]
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&dt| dt.is_finite() && dt > 1e-3)
        .collect();
    let ibi0 = if !valid_ibis.is_empty() {
        median_f64(&valid_ibis).unwrap_or(0.5).clamp(0.15, 3.0)
    } else {
        (60.0 / grid.tempo_bpm_median.max(20.0)).clamp(0.15, 3.0)
    };

    let trigger_gap = min_trigger_sec.max(trigger_tol_beats * ibi0);
    if t_first > b0 - trigger_gap {
        return grid.clone();
    }

    let seg0 = grid.segment_at_beat(0);
    let bpb0 = seg0.beats_per_bar().max(1) as usize;
    let open_end = grid.beats_sec[grid.beats_sec.len().min(8) - 1];
    let mut min_allowed_t = t_first - ibi0 - 1e-3;
    for lk in eff_locks {
        if !matches!(
            lk.kind,
            LockKind::Grouping | LockKind::WrittenTs | LockKind::TempoScale
        ) {
            continue;
        }
        if matches!(lk.value, LockValue::None) {
            continue;
        }
        let lk0 = lk.time_sec;
        let lk1 = lk.end_time_sec.unwrap_or(1e9);
        if lk1 <= lk0 + 1e-9 || lk1 <= t_first - ibi0 || lk0 >= b0 + 0.05 {
            continue;
        }
        match lk.kind {
            LockKind::Grouping => {
                if lock_value_as_int(lk.value).map(|v| v as usize) != Some(seg0.pulse_grouping_id)
                {
                    if lk1 >= b0 - 0.03 {
                        return grid.clone();
                    }
                    min_allowed_t = min_allowed_t.max(lk1 + 0.031);
                }
            }
            LockKind::WrittenTs => {
                if lock_value_as_int(lk.value).map(|v| v as usize) != Some(seg0.written_ts_id) {
                    if lk1 >= b0 - 1e-6 {
                        return grid.clone();
                    }
                    min_allowed_t = min_allowed_t.max(lk1 + 1e-4);
                }
            }
            LockKind::TempoScale => {
                if let Some(sc) = lock_value_as_float(lk.value) {
                    let is_uniform_opening = (sc - 1.0).abs() <= 1e-6
                        || (lk0 <= min_allowed_t + 1e-3 && lk1 >= open_end - 1e-3);
                    if !is_uniform_opening {
                        if lk1 >= b0 - 1e-3 {
                            return grid.clone();
                        }
                        min_allowed_t = min_allowed_t.max(lk1 + 1e-4);
                    }
                }
            }
            _ => {}
        }
    }

    let mut prep = Vec::new();
    let mut cur = b0;
    let stop_thresh = (t_first + stop_tol_beats * ibi0).max(min_allowed_t);
    while cur > stop_thresh && prep.len() < max_prepend {
        let nxt = cur - ibi0;
        if nxt < min_allowed_t {
            break;
        }
        cur = nxt;
        prep.push(cur);
    }
    if prep.is_empty() {
        return grid.clone();
    }
    prep.reverse();

    let build_prepended = |prep_slice: &[f64]| -> BeatGridV2 {
        let n_add = prep_slice.len();
        let mut new_beats = Vec::with_capacity(n_add + grid.beats_sec.len());
        new_beats.extend_from_slice(prep_slice);
        new_beats.extend_from_slice(&grid.beats_sec);

        let mut new_dbs: Vec<usize> = grid.downbeat_indices.iter().map(|&di| di + n_add).collect();
        let mut extra_bars = 0i32;
        if !new_dbs.is_empty() {
            while new_dbs[0] >= bpb0 {
                new_dbs.insert(0, new_dbs[0] - bpb0);
                extra_bars += 1;
            }
        }

        let mut new_segs = grid.metre_segments.clone();
        if extra_bars > 0 && !new_segs.is_empty() {
            for (idx_s, seg) in new_segs.iter_mut().enumerate() {
                if idx_s == 0 {
                    *seg = MetreSegment {
                        start_bar: 0,
                        end_bar: seg.end_bar + extra_bars,
                        ..*seg
                    };
                } else {
                    *seg = MetreSegment {
                        start_bar: seg.start_bar + extra_bars,
                        end_bar: seg.end_bar + extra_bars,
                        ..*seg
                    };
                }
            }
        }

        let new_confs = if !grid.beat_confidences.is_empty() {
            let mut c = vec![0.5_f64; n_add];
            c.extend_from_slice(&grid.beat_confidences);
            c
        } else {
            Vec::new()
        };
        let mut new_debug = grid.debug.clone();
        new_debug.insert("prepended_opening_beats".to_string(), n_add as f64);
        let pickup = new_dbs.first().copied().unwrap_or(0);
        BeatGridV2::new(
            new_beats,
            new_dbs,
            new_segs,
            pickup,
            grid.tempo_bpm_median,
            new_confs,
            grid.locks.clone(),
            new_debug,
        )
    };

    let mut start = 0usize;
    while start < prep.len() {
        let cand = build_prepended(&prep[start..]);
        if eff_locks.is_empty()
            || respects_user_locks(&cand, eff_locks, None, 0, reference_grid, require_tempo_evidence)
        {
            return cand;
        }
        start += 1;
    }
    let _ = (NUM_IBI_BINS, NUM_WRITTEN_TS, WRITTEN_TS_NAMES);
    grid.clone()
}

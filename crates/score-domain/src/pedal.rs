use std::collections::HashMap;

use crate::events::{NoteEvent, PedalInterval, PedalLine};
use crate::grid::BeatGridV2;
use crate::numeric::{
    argsort_stable_f64, argsort_stable_i64, cmp_f64_numpy, round_ties_even, searchsorted_right,
};

pub const PEDAL_MARK_TOL_SEC: f64 = 0.07;
pub const PEDAL_EXTEND_TOL_SEC: f64 = 0.04;
pub const PEDAL_MIN_DUR_SEC: f64 = 1e-3;
pub const SAME_PITCH_EPS_SEC: f64 = 1e-4;

/// Return sorted disjoint active `(onset_sec, offset_sec)` pedal intervals.
pub fn merge_pedal_intervals(pedals: &[PedalInterval], min_value: f64) -> Vec<(f64, f64)> {
    let mut raw: Vec<(f64, f64)> = pedals
        .iter()
        .filter(|p| p.offset_sec > p.onset_sec + PEDAL_MIN_DUR_SEC && p.value >= min_value)
        .map(|p| (p.onset_sec, p.offset_sec))
        .collect();
    if raw.is_empty() {
        return raw;
    }
    raw.sort_by(|a, b| cmp_f64_numpy(a.0, b.0).then_with(|| cmp_f64_numpy(a.1, b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(raw.len());
    merged.push(raw[0]);
    for (ps, pe) in raw.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if ps <= last.1 {
            if pe > last.1 {
                last.1 = pe;
            }
        } else {
            merged.push((ps, pe));
        }
    }
    merged
}

/// Compute next strictly later same-pitch onset (or `+inf`) per note index.
pub fn compute_next_same_pitch_sec(
    onsets: &[f64],
    pitches: &[i32],
    onset_order_keys: Option<&[i64]>,
) -> Vec<f64> {
    let n = onsets.len();
    let mut out = vec![f64::INFINITY; n];
    if n <= 1 {
        return out;
    }

    if let Some(keys) = onset_order_keys {
        let order = argsort_stable_i64(keys);
        let mut last_on: HashMap<i32, f64> = HashMap::new();
        let mut strict_next: HashMap<i32, f64> = HashMap::new();
        let mut grp_min: HashMap<i32, f64> = HashMap::new();
        let mut pos_opt: Option<usize> = Some(n - 1);
        while let Some(pos) = pos_opt {
            let kv = keys[order[pos]];
            let mut lo = pos;
            while lo > 0 && keys[order[lo - 1]] == kv {
                lo -= 1;
            }
            for &ni in &order[lo..=pos] {
                let t_on = onsets[ni];
                let p_val = pitches[ni];
                if let Some(&cur) = last_on.get(&p_val) {
                    if cur > t_on + SAME_PITCH_EPS_SEC {
                        out[ni] = cur;
                    } else {
                        let sn = strict_next.get(&p_val).copied().unwrap_or(f64::INFINITY);
                        if sn > t_on + SAME_PITCH_EPS_SEC {
                            out[ni] = sn;
                        }
                    }
                }
            }
            grp_min.clear();
            for &ni in &order[lo..=pos] {
                let t_on = onsets[ni];
                let p_val = pitches[ni];
                grp_min
                    .entry(p_val)
                    .and_modify(|prev| {
                        if t_on < *prev {
                            *prev = t_on;
                        }
                    })
                    .or_insert(t_on);
            }
            for (&p_val, &t_min) in &grp_min {
                if let Some(&cur_last) = last_on.get(&p_val) {
                    if t_min < cur_last - SAME_PITCH_EPS_SEC {
                        strict_next.insert(p_val, cur_last);
                        last_on.insert(p_val, t_min);
                    } else if t_min < cur_last {
                        last_on.insert(p_val, t_min);
                    }
                } else {
                    last_on.insert(p_val, t_min);
                    strict_next.insert(p_val, f64::INFINITY);
                }
            }
            pos_opt = lo.checked_sub(1);
        }
        return out;
    }

    let order = argsort_stable_f64(onsets);
    let mut last_on: HashMap<i32, f64> = HashMap::new();
    let mut strict_next: HashMap<i32, f64> = HashMap::new();
    for &idx in order.iter().rev() {
        let t_on = onsets[idx];
        let p_val = pitches[idx];
        if let Some(&cur) = last_on.get(&p_val) {
            if t_on < cur - SAME_PITCH_EPS_SEC {
                strict_next.insert(p_val, cur);
                last_on.insert(p_val, t_on);
            }
        } else {
            last_on.insert(p_val, t_on);
            strict_next.insert(p_val, f64::INFINITY);
        }
        out[idx] = strict_next[&p_val];
    }
    out
}

/// Effective sounding offsets under sustain pedal & same-pitch re-strike.
/// Returns `(eff_off_sec, under_pedal, next_same_pitch_sec)`.
pub fn compute_effective_sounding_offsets(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    offset_semantics: f64,
    onset_order_keys: Option<&[i64]>,
) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    let n = notes.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut onsets = Vec::with_capacity(n);
    let mut raw_off = Vec::with_capacity(n);
    let mut pitches = Vec::with_capacity(n);
    for nt in notes {
        onsets.push(nt.onset_sec);
        raw_off.push(nt.offset_sec.max(nt.onset_sec));
        pitches.push(nt.pitch);
    }

    let next_same_pitch_sec = compute_next_same_pitch_sec(&onsets, &pitches, onset_order_keys);
    let mut eff_off = raw_off.clone();
    let mut under_pedal = vec![false; n];

    let merged = merge_pedal_intervals(pedals, 0.25);
    if !merged.is_empty() {
        let p_starts: Vec<f64> = merged.iter().map(|&(s, _)| s).collect();
        let p_ends: Vec<f64> = merged.iter().map(|&(_, e)| e).collect();
        for i in 0..n {
            let idx_up = searchsorted_right(&p_starts, raw_off[i] + PEDAL_MARK_TOL_SEC);
            if let Some(pi) = idx_up.checked_sub(1) {
                if raw_off[i] <= p_ends[pi] + PEDAL_MARK_TOL_SEC {
                    under_pedal[i] = true;
                }
            }
        }
        if offset_semantics < 0.5 {
            for i in 0..n {
                let idx_p = searchsorted_right(&p_starts, raw_off[i] + PEDAL_EXTEND_TOL_SEC);
                if let Some(pi) = idx_p.checked_sub(1) {
                    if p_ends[pi] > raw_off[i] {
                        let eff_end = p_ends[pi].min(next_same_pitch_sec[i]);
                        if eff_end > raw_off[i] {
                            eff_off[i] = eff_end;
                        }
                    }
                }
            }
        }
    }

    (eff_off, under_pedal, next_same_pitch_sec)
}

/// Merge short pedal gaps, drop blips, and quantize pedal lines onto a beat timeline.
pub fn simplify_pedals(
    pedals: &[PedalInterval],
    beats_sec: &[f64],
    tempo_bpm_median: f64,
    fallback_qpb: f64,
    grid_v2: Option<&BeatGridV2>,
    min_duration_sec: f64,
    merge_gap_sec: f64,
) -> Vec<PedalLine> {
    if pedals.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<(f64, f64)> = pedals
        .iter()
        .filter(|p| p.offset_sec > p.onset_sec)
        .map(|p| (p.onset_sec, p.offset_sec))
        .collect();
    if ordered.is_empty() {
        return Vec::new();
    }
    ordered.sort_by(|a, b| cmp_f64_numpy(a.0, b.0).then_with(|| cmp_f64_numpy(a.1, b.1)));

    let mut merged: Vec<(f64, f64)> = vec![ordered[0]];
    for (on_s, off_s) in ordered.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if on_s - last.1 <= merge_gap_sec {
            if off_s > last.1 {
                last.1 = off_s;
            }
        } else {
            merged.push((on_s, off_s));
        }
    }

    let sec_to_beat_fn = |t: f64| -> f64 {
        if let Some(g) = grid_v2 {
            g.sec_to_beat(t)
        } else {
            crate::grid::legacy_sec_to_beat(beats_sec, tempo_bpm_median, t)
        }
    };

    let mut snapped: Vec<(f64, f64)> = Vec::new();
    for (on_s, off_s) in merged {
        if off_s - on_s < min_duration_sec {
            continue;
        }
        let raw_on_b = sec_to_beat_fn(on_s);
        let raw_off_b = sec_to_beat_fn(off_s);
        if raw_off_b - raw_on_b < 0.25 {
            continue;
        }
        let on_b = (round_ties_even(raw_on_b * 2.0) / 2.0).max(0.0);
        let off_b = round_ties_even(raw_off_b * 2.0) / 2.0;
        if off_b - on_b < 0.25 {
            continue;
        }
        snapped.push((on_b, off_b));
    }

    snapped.sort_by(|a, b| cmp_f64_numpy(a.0, b.0).then_with(|| cmp_f64_numpy(a.1, b.1)));
    let mut norm_beats: Vec<(f64, f64)> = Vec::new();
    for (on_b, off_b) in snapped {
        if let Some(last) = norm_beats.last_mut() {
            if on_b <= last.1 + 1e-6 {
                if off_b > last.1 {
                    last.1 = off_b;
                }
                continue;
            }
        }
        norm_beats.push((on_b, off_b));
    }

    let mut lines = Vec::with_capacity(norm_beats.len());
    for (on_b, off_b) in norm_beats {
        let (on_q, off_q) = if let Some(g) = grid_v2 {
            (g.beat_to_quarter(on_b), g.beat_to_quarter(off_b))
        } else {
            (on_b * fallback_qpb, off_b * fallback_qpb)
        };
        if off_q <= on_q + 1e-6 {
            continue;
        }
        lines.push(PedalLine {
            onset_beat: on_b,
            offset_beat: off_b,
            onset_quarter: on_q,
            offset_quarter: off_q,
        });
    }
    lines
}

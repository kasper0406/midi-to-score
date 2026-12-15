//! Deterministic per-staff clef (`treble` G2 / `bass` F4) Viterbi estimation and validation.

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::QuantizedNote;
use score_domain::numeric::round_ties_even;

use super::ottava::ClefSegment;
use super::DIVISIONS_PER_QUARTER;
use crate::layout::measures::UnfoldedLayout;
use crate::notation::accidentals::{resolve_note_spelling, step_to_diatonic};
use crate::notation::chord_records::RecordsByMsv;

/// Supported clef XML `(sign, line)` attributes indexed by label (`"treble"` | `"bass"`).
#[inline]
pub fn clef_xml_spec(clef_name: &str) -> Option<(&'static str, &'static str)> {
    match clef_name {
        "treble" => Some(("G", "2")),
        "bass" => Some(("F", "4")),
        _ => None,
    }
}

/// Default clef name for staff `1` (`"treble"`) or `2` (`"bass"`).
#[inline]
pub fn default_staff_clef(staff: i32) -> &'static str {
    match staff {
        2 => "bass",
        _ => "treble",
    }
}

/// Bottom and top staff-line diatonic step bounds (`C4 = 28`) for `"treble"` and `"bass"`.
#[inline]
pub fn clef_line_bounds(clef: &str) -> (i32, i32) {
    match clef {
        "bass" => (18, 26),
        _ => (30, 38),
    }
}

#[inline]
fn diatonic_step(step: &str, octave: i32) -> i32 {
    octave * 7 + step_to_diatonic(step).unwrap_or(0) as i32
}

/// Exact diatonic ledger-line count for `diatonic` in `'treble'` or `'bass'` clef.
#[inline]
pub fn ledger_lines(diatonic: i32, clef: &str) -> i32 {
    let (bottom, top) = clef_line_bounds(clef);
    if diatonic > top {
        (diatonic - top) / 2
    } else if diatonic < bottom {
        (bottom - diatonic) / 2
    } else {
        0
    }
}

/// Compute duration-normalized `(treble_cost, bass_cost)` over `(start, end, pitch, diatonic)` intervals.
pub fn sweepline_interval_costs(intervals: &[(i32, i32, i32, i32)], denom: f64) -> (f64, f64) {
    if intervals.is_empty() || denom <= 0.0 {
        return (0.0, 0.0);
    }
    let mut events: Vec<(i32, i32, (i32, i32))> = Vec::with_capacity(intervals.len() * 2);
    for &(s, e, pitch, d) in intervals {
        if e > s {
            let key = (pitch, d);
            events.push((s, 1, key));
            events.push((e, -1, key));
        }
    }
    if events.is_empty() {
        return (0.0, 0.0);
    }
    events.sort_by_key(|ev| ev.0);

    let mut active: BTreeMap<(i32, i32), i32> = BTreeMap::new();
    let mut cost_t = 0.0;
    let mut cost_b = 0.0;
    let mut idx = 0usize;
    let n_ev = events.len();
    let mut t_prev = events[0].0;

    while idx < n_ev {
        let t_cur = events[idx].0;
        if t_cur > t_prev && !active.is_empty() {
            let w = ((t_cur - t_prev) as f64) / denom;
            let inv_n = 1.0 / (active.len() as f64);
            let sum_t: i32 = active.keys().map(|&(_, d)| ledger_lines(d, "treble")).sum();
            let sum_b: i32 = active.keys().map(|&(_, d)| ledger_lines(d, "bass")).sum();
            cost_t += w * inv_n * (sum_t as f64);
            cost_b += w * inv_n * (sum_b as f64);
        }
        while idx < n_ev && events[idx].0 == t_cur {
            let (_, delta, key) = events[idx];
            let nxt = active.get(&key).copied().unwrap_or(0) + delta;
            if nxt <= 0 {
                active.remove(&key);
            } else {
                active.insert(key, nxt);
            }
            idx += 1;
        }
        t_prev = t_cur;
    }

    (cost_t, cost_b)
}

/// Resolve the clef name for 0-based `bar_0based` from optional clef segments.
pub fn clef_for_bar(
    bar_0based: i32,
    default_clef: &str,
    clef_segments: Option<&[ClefSegment]>,
) -> String {
    let Some(segs) = clef_segments else {
        return default_clef.to_string();
    };
    if segs.is_empty() {
        return default_clef.to_string();
    }
    for seg in segs {
        if seg.start_bar <= bar_0based && bar_0based < seg.end_bar {
            return seg.clef.clone();
        }
    }
    segs.last()
        .map(|s| s.clef.clone())
        .unwrap_or_else(|| default_clef.to_string())
}

/// Locked clef label for 0-based `bar_0based`, if a lock range covers it.
pub fn lock_clef_for_bar(lock_segs: Option<&[ClefSegment]>, bar_0based: i32) -> Option<&str> {
    lock_segs?
        .iter()
        .find(|s| s.start_bar <= bar_0based && bar_0based < s.end_bar)
        .map(|s| s.clef.as_str())
}

/// Overlay user clef-lock ranges onto resolved per-staff clef segments: locked bars take the lock's
/// clef, every other bar keeps `base`. The result covers `[0, base end)` (lock ranges are clipped
/// to the bars `base` spans) and adjacent equal clefs are merged.
pub fn overlay_clef_locks(base: &[ClefSegment], lock_segs: &[ClefSegment]) -> Vec<ClefSegment> {
    let Some(base_end) = base.iter().map(|s| s.end_bar).max() else {
        return base.to_vec();
    };
    let mut cuts: Vec<i32> = vec![0, base_end];
    for s in base.iter().chain(lock_segs.iter()) {
        cuts.push(s.start_bar.clamp(0, base_end));
        cuts.push(s.end_bar.clamp(0, base_end));
    }
    cuts.sort_unstable();
    cuts.dedup();
    let mut out: Vec<ClefSegment> = Vec::new();
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let clef = lock_clef_for_bar(Some(lock_segs), lo)
            .map(str::to_string)
            .unwrap_or_else(|| clef_for_bar(lo, "treble", Some(base)));
        if let Some(last) = out.last_mut() {
            if last.clef == clef {
                last.end_bar = hi;
                continue;
            }
        }
        out.push(ClefSegment {
            start_bar: lo,
            end_bar: hi,
            clef,
        });
    }
    out
}

/// Per-staff clef-lock signature of 1-based `measure`: `[staff 1, staff 2]` with `0` = not locked,
/// `1` = treble, `2` = bass. Used to keep repeat folding from merging passes that print differently.
pub fn clef_lock_signature(locks: &BTreeMap<i32, Vec<ClefSegment>>, measure: i32) -> [u8; 2] {
    let bar = (measure - 1).max(0);
    let mut sig = [0u8; 2];
    for staff in [1i32, 2i32] {
        sig[(staff - 1) as usize] =
            match lock_clef_for_bar(locks.get(&staff).map(|v| v.as_slice()), bar) {
                Some("treble") => 1,
                Some(_) => 2,
                None => 0,
            };
    }
    sig
}

/// Validate normalized explicit `clef_segments` overrides against `[0, num_bars)`.
pub fn validate_clef_segments(
    raw_by_staff: BTreeMap<i32, Vec<ClefSegment>>,
    num_bars: i32,
) -> Result<BTreeMap<i32, Vec<ClefSegment>>, String> {
    let mut out = BTreeMap::new();
    for (staff, segs) in raw_by_staff {
        if staff != 1 && staff != 2 {
            return Err(format!(
                "Invalid staff key in clef_segments: {staff} (expected 1 or 2)"
            ));
        }
        if segs.is_empty() {
            return Err(format!(
                "clef_segments[{staff}] must be a non-empty sequence of (start, end, clef)"
            ));
        }
        let mut prev_end = 0i32;
        for (idx, seg) in segs.iter().enumerate() {
            if seg.start_bar < 0 || seg.end_bar <= seg.start_bar {
                return Err(format!(
                    "clef_segments[{staff}][{idx}] must satisfy 0 <= start < end, got ({}, {})",
                    seg.start_bar, seg.end_bar
                ));
            }
            if clef_xml_spec(&seg.clef).is_none() {
                return Err(format!(
                    "clef_segments[{staff}][{idx}] clef must be 'treble' or 'bass', got {:?}",
                    seg.clef
                ));
            }
            if idx == 0 && seg.start_bar != 0 {
                return Err(format!(
                    "clef_segments[{staff}] must start at bar 0, got {}",
                    seg.start_bar
                ));
            }
            if idx > 0 && seg.start_bar != prev_end {
                return Err(format!(
                    "clef_segments[{staff}] must be sorted and contiguous: expected start {prev_end}, got {}",
                    seg.start_bar
                ));
            }
            prev_end = seg.end_bar;
        }
        if prev_end < num_bars {
            return Err(format!(
                "clef_segments[{staff}] must cover [0, {num_bars}), ended at {prev_end}"
            ));
        }
        out.insert(staff, segs);
    }
    Ok(out)
}

/// Compress per-measure `(c1, c2)` clef assignments into contiguous `(start_bar, end_bar, clef)` runs.
pub fn clef_segments_from_by_measure(
    clef_by_measure: &BTreeMap<i32, (String, String)>,
    _first_m: i32,
    last_m: i32,
) -> BTreeMap<i32, Vec<ClefSegment>> {
    let n_bars = last_m.max(1) as usize;
    let mut out = BTreeMap::new();
    for staff in [1i32, 2i32] {
        let def_c = default_staff_clef(staff);
        let mut bar_clefs: Vec<String> = Vec::with_capacity(n_bars);
        for b0 in 0..n_bars {
            let m = (b0 as i32) + 1;
            let c = if let Some(pair) = clef_by_measure.get(&m) {
                if staff == 1 {
                    pair.0.clone()
                } else {
                    pair.1.clone()
                }
            } else if b0 == 0 {
                if let Some(pair) = clef_by_measure.get(&0) {
                    if staff == 1 {
                        pair.0.clone()
                    } else {
                        pair.1.clone()
                    }
                } else {
                    def_c.to_string()
                }
            } else {
                def_c.to_string()
            };
            bar_clefs.push(c);
        }
        let mut segs = Vec::new();
        let mut run_s = 0i32;
        let mut run_c = bar_clefs[0].clone();
        for (b0, bar_clef) in bar_clefs.iter().enumerate().skip(1) {
            if *bar_clef != run_c {
                segs.push(ClefSegment {
                    start_bar: run_s,
                    end_bar: b0 as i32,
                    clef: run_c,
                });
                run_s = b0 as i32;
                run_c = bar_clef.clone();
            }
        }
        segs.push(ClefSegment {
            start_bar: run_s,
            end_bar: n_bars as i32,
            clef: run_c,
        });
        out.insert(staff, segs);
    }
    out
}

/// Configuration parameters for [`estimate_clef_segments`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClefEstimationConfig {
    pub num_bars: Option<i32>,
    pub quarters_per_bar: f64,
    pub pickup_quarters: Option<f64>,
    pub switch_cost: f64,
    pub init_penalty: Option<f64>,
    pub terminal_penalty: Option<f64>,
}

impl Default for ClefEstimationConfig {
    fn default() -> Self {
        Self {
            num_bars: None,
            quarters_per_bar: 4.0,
            pickup_quarters: None,
            switch_cost: 1.5,
            init_penalty: None,
            terminal_penalty: None,
        }
    }
}

#[inline]
fn is_better_clef_path(
    cand_cost: f64,
    cand_sw: i32,
    best_cost: f64,
    best_sw: i32,
    prefer_cand_on_tie: bool,
) -> bool {
    let eps = 1e-9;
    if cand_cost < best_cost - eps {
        return true;
    }
    if cand_cost > best_cost + eps {
        return false;
    }
    if cand_sw < best_sw {
        return true;
    }
    if cand_sw > best_sw {
        return false;
    }
    prefer_cand_on_tie
}

fn solve_clef_viterbi(
    emissions: &[Vec<(f64, f64)>; 2],
    n_bars: usize,
    sw: f64,
    init_pen: f64,
    term_pen: f64,
) -> BTreeMap<i32, Vec<ClefSegment>> {
    let mut result_segs = BTreeMap::new();
    let state_names = ["treble", "bass"];

    for staff in [1i32, 2i32] {
        let default_state = if staff == 1 { 0usize } else { 1usize };
        let em = &emissions[(staff - 1) as usize];

        let mut dp_cost = vec![[0.0f64; 2]; n_bars];
        let mut dp_sw = vec![[0i32; 2]; n_bars];
        let mut prev_st = vec![[-1i32; 2]; n_bars];

        for c in 0..2usize {
            let em_c = if c == 0 { em[0].0 } else { em[0].1 };
            dp_cost[0][c] = em_c + if c == default_state { 0.0 } else { init_pen };
            dp_sw[0][c] = 0;
        }

        for b in 1..n_bars {
            for c in 0..2usize {
                let em_c = if c == 0 { em[b].0 } else { em[b].1 };
                let stay_cost = dp_cost[b - 1][c] + em_c;
                let stay_sw = dp_sw[b - 1][c];
                let sw_cost = dp_cost[b - 1][1 - c] + sw + em_c;
                let sw_sw = dp_sw[b - 1][1 - c] + 1;
                if is_better_clef_path(sw_cost, sw_sw, stay_cost, stay_sw, true) {
                    dp_cost[b][c] = sw_cost;
                    dp_sw[b][c] = sw_sw;
                    prev_st[b][c] = (1 - c) as i32;
                } else {
                    dp_cost[b][c] = stay_cost;
                    dp_sw[b][c] = stay_sw;
                    prev_st[b][c] = c as i32;
                }
            }
        }

        let final_cost = [
            dp_cost[n_bars - 1][0] + if default_state == 0 { 0.0 } else { term_pen },
            dp_cost[n_bars - 1][1] + if default_state == 1 { 0.0 } else { term_pen },
        ];
        let final_sw = [dp_sw[n_bars - 1][0], dp_sw[n_bars - 1][1]];

        let mut best_c = default_state;
        let other_c = 1 - default_state;
        if is_better_clef_path(
            final_cost[other_c],
            final_sw[other_c],
            final_cost[default_state],
            final_sw[default_state],
            false,
        ) {
            best_c = other_c;
        }

        let mut path = vec![0usize; n_bars];
        let mut cur_c = best_c;
        for b in (0..n_bars).rev() {
            path[b] = cur_c;
            if b > 0 {
                cur_c = prev_st[b][cur_c] as usize;
            }
        }

        let mut segs = Vec::new();
        let mut run_start = 0i32;
        let mut run_state = path[0];
        for (b, &st) in path.iter().enumerate().skip(1) {
            if st != run_state {
                segs.push(ClefSegment {
                    start_bar: run_start,
                    end_bar: b as i32,
                    clef: state_names[run_state].to_string(),
                });
                run_start = b as i32;
                run_state = st;
            }
        }
        segs.push(ClefSegment {
            start_bar: run_start,
            end_bar: n_bars as i32,
            clef: state_names[run_state].to_string(),
        });
        result_segs.insert(staff, segs);
    }

    result_segs
}

/// Estimate per-staff clef segments via 2-state Viterbi DP using pre-built `(layout, records_by_msv)`.
pub fn estimate_clef_segments_from_records(
    layout: &UnfoldedLayout,
    records_by_msv: &RecordsByMsv,
    cfg: &ClefEstimationConfig,
) -> BTreeMap<i32, Vec<ClefSegment>> {
    let sw = cfg.switch_cost.max(0.0);
    let init_pen = cfg.init_penalty.map_or(sw, |v| v.max(0.0));
    let term_pen = cfg.terminal_penalty.map_or(sw, |v| v.max(0.0));

    let n_bars = layout.last_measure.max(1) as usize;
    let mut emissions = [vec![(0.0f64, 0.0f64); n_bars], vec![(0.0f64, 0.0f64); n_bars]];
    let m1_len = layout.length(1).max(1) as f64;

    let mut voices_by_ms: BTreeMap<(i32, i32), BTreeSet<i32>> = BTreeMap::new();
    for &(m_k, st_k, v_k) in records_by_msv.keys() {
        voices_by_ms.entry((m_k, st_k)).or_default().insert(v_k);
    }

    for m in layout.first_measure..=layout.last_measure {
        let bar_0 = (m - 1).max(0) as usize;
        if bar_0 >= n_bars {
            continue;
        }
        let denom = if m == 0 {
            m1_len
        } else {
            layout.length(m).max(1) as f64
        };
        for staff in [1i32, 2i32] {
            let mut ivs: Vec<(i32, i32, i32, i32)> = Vec::new();
            if let Some(voices) = voices_by_ms.get(&(m, staff)) {
                for &voice in voices {
                    if let Some(recs) = records_by_msv.get(&(m, staff, voice)) {
                        for rec in recs {
                            let end_d = rec.onset_div + rec.dur_div;
                            for seg in &rec.notes {
                                ivs.push((
                                    rec.onset_div,
                                    end_d,
                                    seg.pitch,
                                    diatonic_step(&seg.step, seg.octave),
                                ));
                            }
                        }
                    }
                }
            }
            if !ivs.is_empty() {
                let (ct, cb) = sweepline_interval_costs(&ivs, denom);
                let (prev_t, prev_b) = emissions[(staff - 1) as usize][bar_0];
                emissions[(staff - 1) as usize][bar_0] = (prev_t + ct, prev_b + cb);
            }
        }
    }

    solve_clef_viterbi(&emissions, n_bars, sw, init_pen, term_pen)
}

/// Estimate per-staff clef segments via 2-state Viterbi DP directly from `QuantizedNote`s.
pub fn estimate_clef_segments(
    notes: &[QuantizedNote],
    cfg: &ClefEstimationConfig,
) -> BTreeMap<i32, Vec<ClefSegment>> {
    let sw = cfg.switch_cost.max(0.0);
    let init_pen = cfg.init_penalty.map_or(sw, |v| v.max(0.0));
    let term_pen = cfg.terminal_penalty.map_or(sw, |v| v.max(0.0));

    if notes.is_empty() {
        let n_bars = cfg.num_bars.unwrap_or(1).max(1);
        let mut out = BTreeMap::new();
        out.insert(
            1,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: n_bars,
                clef: "treble".to_string(),
            }],
        );
        out.insert(
            2,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: n_bars,
                clef: "bass".to_string(),
            }],
        );
        return out;
    }

    let qpb_bar = cfg.quarters_per_bar.max(0.25);
    let bar_divs = (round_ties_even(qpb_bar * (DIVISIONS_PER_QUARTER as f64)) as i32).max(1);
    let denom = bar_divs as f64;
    let bar_cap = cfg.num_bars.map(|v| v.max(1));

    let has_pickup = notes.iter().any(|nt| nt.measure == 0);
    let pickup_divs: i32 = if let Some(pq) = cfg.pickup_quarters {
        (round_ties_even(pq * (DIVISIONS_PER_QUARTER as f64)) as i32).max(0)
    } else if has_pickup {
        let mut min_full_b0: Option<f64> = None;
        let mut min_full_any: Option<f64> = None;
        let mut max_p_end = 0i32;
        for nt in notes {
            if nt.measure >= 1 {
                let est_q = nt.onset_quarter - ((nt.measure - 1) as f64) * qpb_bar;
                min_full_any = Some(min_full_any.map_or(est_q, |m| m.min(est_q)));
                if nt.beat_in_measure.abs() < 1e-6 {
                    min_full_b0 = Some(min_full_b0.map_or(est_q, |m| m.min(est_q)));
                }
            } else if nt.measure == 0 {
                let p_on = (round_ties_even(nt.onset_quarter * (DIVISIONS_PER_QUARTER as f64))
                    as i32)
                    .max(0);
                let p_dur = (round_ties_even(nt.duration_quarter * (DIVISIONS_PER_QUARTER as f64))
                    as i32)
                    .max(1);
                max_p_end = max_p_end.max(p_on + p_dur);
            }
        }
        if let Some(est_q) = min_full_b0.or(min_full_any) {
            (round_ties_even(est_q * (DIVISIONS_PER_QUARTER as f64)) as i32).clamp(0, bar_divs)
        } else if max_p_end <= bar_divs {
            max_p_end
        } else {
            let rem = max_p_end % bar_divs;
            if rem > 0 { rem } else { bar_divs }
        }
    } else {
        0
    };

    let mut bar_ivs: BTreeMap<(i32, i32), Vec<(i32, i32, i32, i32)>> = BTreeMap::new();
    let mut pickup_ivs: [Vec<(i32, i32, i32, i32)>; 2] = [Vec::new(), Vec::new()];
    let mut max_seen_bar = notes
        .iter()
        .map(|nt| (nt.measure - 1).max(0))
        .max()
        .unwrap_or(0);

    let mut append_full_bar_span =
        |staff: i32, mut cur_g: i32, end_g: i32, pitch: i32, d_step: i32| {
            while cur_g < end_g {
                let b = cur_g.div_euclid(bar_divs);
                if let Some(cap) = bar_cap {
                    if b >= cap {
                        break;
                    }
                }
                let b_start = b * bar_divs;
                let seg_end = end_g.min(b_start + bar_divs);
                if seg_end > cur_g {
                    bar_ivs
                        .entry((staff, b))
                        .or_default()
                        .push((cur_g - b_start, seg_end - b_start, pitch, d_step));
                    if b > max_seen_bar {
                        max_seen_bar = b;
                    }
                }
                cur_g = seg_end;
            }
        };

    for nt in notes {
        let staff = nt.staff;
        if staff != 1 && staff != 2 {
            continue;
        }
        let p_int = nt.pitch;
        let (step, _, octave) = resolve_note_spelling(p_int, &nt.step, nt.alter, nt.octave);
        let d_step = diatonic_step(&step, octave);
        let dur_d =
            (round_ties_even(nt.duration_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32).max(1);
        if nt.measure == 0 {
            let on_d =
                (round_ties_even(nt.onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32).max(0);
            let end_d = on_d + dur_d;
            if pickup_divs > 0 && on_d < pickup_divs {
                let p_end = end_d.min(pickup_divs);
                if p_end > on_d {
                    pickup_ivs[(staff - 1) as usize].push((on_d, p_end, p_int, d_step));
                }
            }
            if end_d > pickup_divs {
                append_full_bar_span(
                    staff,
                    (on_d - pickup_divs).max(0),
                    end_d - pickup_divs,
                    p_int,
                    d_step,
                );
            }
            continue;
        }

        let bar_0 = nt.measure - 1;
        if bar_0 < 0 || bar_cap.is_some_and(|cap| bar_0 >= cap) {
            continue;
        }
        let raw_on_d =
            (round_ties_even(nt.onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32) - pickup_divs;
        let mut rel_on = raw_on_d - bar_0 * bar_divs;
        if !(0..bar_divs).contains(&rel_on) {
            rel_on = 0;
        }
        let cur_g = bar_0 * bar_divs + rel_on;
        append_full_bar_span(staff, cur_g, cur_g + dur_d, p_int, d_step);
    }

    let n_bars = bar_cap.unwrap_or_else(|| (max_seen_bar + 1).max(1)) as usize;
    let mut emissions = [vec![(0.0f64, 0.0f64); n_bars], vec![(0.0f64, 0.0f64); n_bars]];

    for staff in [1i32, 2i32] {
        let s_idx = (staff - 1) as usize;
        if !pickup_ivs[s_idx].is_empty() {
            let (pt, pb) = sweepline_interval_costs(&pickup_ivs[s_idx], denom);
            emissions[s_idx][0] = (pt, pb);
        }
        for b in 0..n_bars {
            if let Some(ivs) = bar_ivs.get(&(staff, b as i32)) {
                let (ct, cb) = sweepline_interval_costs(ivs, denom);
                let (prev_t, prev_b) = emissions[s_idx][b];
                emissions[s_idx][b] = (prev_t + ct, prev_b + cb);
            }
        }
    }

    solve_clef_viterbi(&emissions, n_bars, sw, init_pen, term_pen)
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    fn seg(s: i32, e: i32, c: &str) -> ClefSegment {
        ClefSegment { start_bar: s, end_bar: e, clef: c.to_string() }
    }

    #[test]
    fn overlay_replaces_only_locked_bars_and_merges() {
        let base = vec![seg(0, 3, "treble"), seg(3, 8, "bass")];
        // lock spans the base boundary
        assert_eq!(
            overlay_clef_locks(&base, &[seg(2, 5, "treble")]),
            vec![seg(0, 5, "treble"), seg(5, 8, "bass")]
        );
        // lock equal to its surroundings changes nothing
        assert_eq!(overlay_clef_locks(&base, &[seg(4, 6, "bass")]), base);
        // lock in the middle of a segment splits it; lock past the end is clipped
        assert_eq!(
            overlay_clef_locks(&base, &[seg(5, 6, "treble"), seg(7, 20, "treble")]),
            vec![seg(0, 3, "treble"), seg(3, 5, "bass"), seg(5, 6, "treble"), seg(6, 7, "bass"), seg(7, 8, "treble")]
        );
        assert_eq!(overlay_clef_locks(&base, &[]), base);
    }

    #[test]
    fn lock_lookup_and_signature() {
        let locks = BTreeMap::from([(1, vec![seg(1, 2, "bass")]), (2, vec![seg(0, 3, "treble")])]);
        assert_eq!(lock_clef_for_bar(locks.get(&1).map(|v| v.as_slice()), 1), Some("bass"));
        assert_eq!(lock_clef_for_bar(locks.get(&1).map(|v| v.as_slice()), 2), None);
        assert_eq!(lock_clef_for_bar(None, 0), None);
        // measure 0 (pickup) and measure 1 both map to bar 0
        assert_eq!(clef_lock_signature(&locks, 0), [0, 1]);
        assert_eq!(clef_lock_signature(&locks, 1), [0, 1]);
        assert_eq!(clef_lock_signature(&locks, 2), [2, 1]);
        assert_eq!(clef_lock_signature(&locks, 4), [0, 0]);
    }
}

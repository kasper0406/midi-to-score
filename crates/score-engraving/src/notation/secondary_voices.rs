//! Secondary-voice timeline planning (`<forward>` vs hidden rests inside triplet spans).

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::TimeSignature;

use super::chord_records::ChordRecord;
use super::rests::{decompose_rest_span, div_to_symbol_or_default};
use super::tuplets::{collect_tuplet_spans, compute_tuplet_brackets};

/// Kind of event in a planned secondary-voice timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecondaryEventKind {
    Forward,
    HiddenRest,
    Chord,
}

/// One planned secondary-voice timeline item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecondaryEvent {
    pub kind: SecondaryEventKind,
    pub onset_div: i32,
    pub dur_div: i32,
    pub chord_idx: Option<usize>,
}

/// Full secondary-voice plan including unified tuplet start/stop flags over timed events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecondaryPlan {
    pub events: Vec<SecondaryEvent>,
    pub tuplet_starts: Vec<bool>,
    pub tuplet_stops: Vec<bool>,
    pub timed_ev_map: BTreeMap<usize, usize>,
}

/// Split a secondary-voice silent gap `[cur, target)` into `'forward'` vs `'hidden_rest'`.
#[allow(clippy::too_many_arguments)]
pub fn plan_secondary_voice_gap(
    cur: i32,
    target: i32,
    tuplet_spans: &[(i32, i32)],
    ts_m: TimeSignature,
    beat_divs: i32,
    m_len: i32,
    is_pickup: bool,
    phase_offset: i32,
) -> Vec<(SecondaryEventKind, i32, i32)> {
    let a0 = cur;
    let b0 = target;
    if b0 <= a0 {
        return Vec::new();
    }
    let ph = phase_offset;
    let b_divs = beat_divs.max(1);

    let mut cuts_set: BTreeSet<i32> = BTreeSet::new();
    for &(ta, tb) in tuplet_spans {
        if a0 < ta && ta < b0 {
            cuts_set.insert(ta);
        }
        if a0 < tb && tb < b0 {
            cuts_set.insert(tb);
        }
    }
    let mut bounds = vec![a0];
    bounds.extend(cuts_set);
    bounds.push(b0);

    let mut raw_items: Vec<(SecondaryEventKind, i32, i32)> = Vec::new();
    for w in bounds.windows(2) {
        let (sa, sb) = (w[0], w[1]);
        if sb <= sa {
            continue;
        }
        if tuplet_spans.iter().any(|&(ta, tb)| ta < sb && sa < tb) {
            for (r_on, r_dur) in decompose_rest_span(
                sa,
                sb,
                b_divs,
                Some(ts_m),
                Some(m_len),
                is_pickup,
                ph,
            ) {
                raw_items.push((SecondaryEventKind::HiddenRest, r_on, r_dur));
            }
            continue;
        }

        let mut b_cuts = vec![sa];
        if !is_pickup && ph == 0 && b_divs > 0 {
            let mut step_b = (((sa + ph) / b_divs) + 1) * b_divs - ph;
            while step_b < sb {
                if step_b > *b_cuts.last().unwrap() {
                    b_cuts.push(step_b);
                }
                step_b += b_divs;
            }
        }
        b_cuts.push(sb);

        for bw in b_cuts.windows(2) {
            let (ca, cb) = (bw[0], bw[1]);
            if cb <= ca {
                continue;
            }
            let off_triplet = ((cb - ca).rem_euclid(3) != 0)
                || (ca.rem_euclid(3) != 0)
                || ((ca + ph).rem_euclid(3) != 0)
                || ((cb + ph).rem_euclid(3) != 0);
            let r_parts = decompose_rest_span(
                ca,
                cb,
                b_divs,
                Some(ts_m),
                Some(m_len),
                is_pickup,
                ph,
            );
            let has_tmod = r_parts
                .iter()
                .any(|&(_, d)| div_to_symbol_or_default(d).time_mod.is_some());
            if off_triplet || has_tmod {
                for (r_on, r_dur) in r_parts {
                    raw_items.push((SecondaryEventKind::HiddenRest, r_on, r_dur));
                }
            } else {
                raw_items.push((SecondaryEventKind::Forward, ca, cb - ca));
            }
        }
    }

    let mut merged: Vec<(SecondaryEventKind, i32, i32)> = Vec::with_capacity(raw_items.len());
    for (kind, on_d, dur_d) in raw_items {
        if kind == SecondaryEventKind::Forward {
            if let Some(last) = merged.last_mut() {
                if last.0 == SecondaryEventKind::Forward && last.1 + last.2 == on_d {
                    last.2 += dur_d;
                    continue;
                }
            }
        }
        merged.push((kind, on_d, dur_d));
    }
    merged
}

/// Plan secondary-voice timeline (`Forward`, `HiddenRest`, `Chord`) and unified tuplets.
#[allow(clippy::too_many_arguments)]
pub fn plan_secondary_voice_events(
    chord_records: &[ChordRecord],
    grace_onsets: &[i32],
    m_len: i32,
    beat_divs: i32,
    ts_m: TimeSignature,
    is_pickup_m: bool,
    phase_off: i32,
    dir_cut_divs: &[i32],
) -> SecondaryPlan {
    let simple_recs: Vec<(i32, i32)> = chord_records
        .iter()
        .map(|r| (r.onset_div, r.dur_div))
        .collect();
    let tuplet_spans = collect_tuplet_spans(&simple_recs, phase_off, m_len);
    let cuts_sorted: Vec<i32> = {
        let mut set = BTreeSet::new();
        for &c in dir_cut_divs {
            if 0 < c && c < m_len {
                set.insert(c);
            }
        }
        set.into_iter().collect()
    };

    let mut sec_events: Vec<SecondaryEvent> = Vec::new();
    let append_planned_gap = |sec_events: &mut Vec<SecondaryEvent>, start_g: i32, end_g: i32| {
        let mut sub_pts = vec![start_g];
        for &c in &cuts_sorted {
            if start_g < c && c < end_g {
                sub_pts.push(c);
            }
        }
        sub_pts.push(end_g);
        for w in sub_pts.windows(2) {
            let (sa, sb) = (w[0], w[1]);
            if sb <= sa {
                continue;
            }
            for (gk, g_st, g_du) in plan_secondary_voice_gap(
                sa,
                sb,
                &tuplet_spans,
                ts_m,
                beat_divs,
                m_len,
                is_pickup_m,
                phase_off,
            ) {
                sec_events.push(SecondaryEvent {
                    kind: gk,
                    onset_div: g_st,
                    dur_div: g_du,
                    chord_idx: None,
                });
            }
        }
    };

    let mut cur_plan = 0i32;
    let mut gp_plan = 0usize;
    for (idx_r, rec) in chord_records.iter().enumerate() {
        let on_d = rec.onset_div;
        let dur_d = rec.dur_div;
        while gp_plan < grace_onsets.len() && grace_onsets[gp_plan] < on_d {
            let g_on = grace_onsets[gp_plan];
            if g_on > cur_plan {
                append_planned_gap(&mut sec_events, cur_plan, g_on);
                cur_plan = g_on;
            }
            gp_plan += 1;
        }
        if on_d > cur_plan {
            append_planned_gap(&mut sec_events, cur_plan, on_d);
        }
        while gp_plan < grace_onsets.len() && grace_onsets[gp_plan] <= on_d {
            gp_plan += 1;
        }
        sec_events.push(SecondaryEvent {
            kind: SecondaryEventKind::Chord,
            onset_div: on_d,
            dur_div: dur_d,
            chord_idx: Some(idx_r),
        });
        cur_plan = on_d + dur_d;
    }

    while gp_plan < grace_onsets.len() {
        let g_on = m_len.min(grace_onsets[gp_plan]);
        if g_on > cur_plan {
            append_planned_gap(&mut sec_events, cur_plan, g_on);
            cur_plan = g_on;
        }
        gp_plan += 1;
    }
    if cur_plan < m_len {
        append_planned_gap(&mut sec_events, cur_plan, m_len);
    }

    let mut timed_ev_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut timed_recs: Vec<(i32, i32)> = Vec::new();
    let mut timed_rest_flags: Vec<bool> = Vec::new();
    for (ev_i, ev) in sec_events.iter().enumerate() {
        if ev.kind != SecondaryEventKind::Forward {
            timed_ev_map.insert(ev_i, timed_recs.len());
            timed_recs.push((ev.onset_div, ev.dur_div));
            timed_rest_flags.push(ev.kind != SecondaryEventKind::Chord);
        }
    }
    let (tuplet_starts, tuplet_stops) =
        compute_tuplet_brackets(&timed_recs, phase_off, Some(&timed_rest_flags));

    SecondaryPlan {
        events: sec_events,
        tuplet_starts,
        tuplet_stops,
        timed_ev_map,
    }
}

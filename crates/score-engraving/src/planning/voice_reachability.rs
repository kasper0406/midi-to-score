//! Cursor reachability sets per `(measure, staff, voice)` and ottava span voice selection.

use std::collections::{BTreeMap, BTreeSet};

use crate::interpretation::ottava::OttavaSpan;
use crate::layout::measures::UnfoldedLayout;
use crate::notation::chord_records::{ChordRecord, RecordsByMsv};
use crate::notation::grace::GraceByMsv;
use crate::notation::secondary_voices::{SecondaryEvent, SecondaryEventKind};

/// Exact cursor boundaries, primary-voice rest gaps, and secondary-voice `<forward>` gaps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SvReachability {
    pub exact_ticks: BTreeSet<i32>,
    pub rest_gaps: Vec<(i32, i32)>,
    pub forward_gaps: Vec<(i32, i32)>,
}

/// Collect exact cursor boundaries, primary-rest gaps, and secondary `<forward>` gaps.
pub fn build_sv_reachability(
    chord_records: &[ChordRecord],
    grace_onsets: &[i32],
    m_len: i32,
    is_secondary_voice: bool,
    sec_events: Option<&[SecondaryEvent]>,
) -> SvReachability {
    let mut exact_ticks = BTreeSet::from([0, m_len]);
    for rec in chord_records {
        exact_ticks.insert(rec.onset_div);
        exact_ticks.insert(rec.onset_div + rec.dur_div);
    }
    for &g_on in grace_onsets {
        exact_ticks.insert(g_on.min(m_len));
    }

    let mut rest_gaps = Vec::new();
    let mut forward_gaps = Vec::new();

    if is_secondary_voice {
        if let Some(evs) = sec_events {
            for ev in evs {
                if ev.kind == SecondaryEventKind::Forward && ev.dur_div > 0 {
                    forward_gaps.push((ev.onset_div, ev.onset_div + ev.dur_div));
                }
            }
            return SvReachability {
                exact_ticks,
                rest_gaps,
                forward_gaps,
            };
        }
    }

    let mut cur = 0i32;
    let mut gp = 0usize;
    let target_gaps = if is_secondary_voice {
        &mut forward_gaps
    } else {
        &mut rest_gaps
    };

    for rec in chord_records {
        while gp < grace_onsets.len() && grace_onsets[gp] < rec.onset_div {
            let g_on = grace_onsets[gp];
            if g_on > cur {
                target_gaps.push((cur, g_on));
                cur = g_on;
            }
            gp += 1;
        }
        if rec.onset_div > cur {
            target_gaps.push((cur, rec.onset_div));
            cur = rec.onset_div;
        }
        while gp < grace_onsets.len() && grace_onsets[gp] <= rec.onset_div {
            gp += 1;
        }
        cur += rec.dur_div;
    }

    while gp < grace_onsets.len() {
        let g_on = grace_onsets[gp].min(m_len);
        if g_on > cur {
            target_gaps.push((cur, g_on));
            cur = g_on;
        }
        gp += 1;
    }

    if cur < m_len {
        target_gaps.push((cur, m_len));
    }

    SvReachability {
        exact_ticks,
        rest_gaps,
        forward_gaps,
    }
}

/// Select `(start_voice, end_voice, grace_stop_div)` on `sp.staff`, covering latest attacks & graces.
pub fn resolve_ottava_span_voices(
    sp: &OttavaSpan,
    sv_order_by_m: &BTreeMap<i32, Vec<(i32, i32)>>,
    records_by_msv: &RecordsByMsv,
    grace_by_msv: &GraceByMsv,
    layout: &UnfoldedLayout,
) -> (i32, i32, Option<i32>) {
    let st = if sp.staff == 1 || sp.staff == 2 {
        sp.staff
    } else {
        1
    };
    let end_bound_s = if sp.start_measure == sp.end_measure {
        sp.end_div
    } else {
        layout.length(sp.start_measure)
    };

    let mut covered_s = Vec::new();
    let mut exact_start_s = Vec::new();
    if let Some(svs) = sv_order_by_m.get(&sp.start_measure) {
        for &(s_i, v) in svs {
            if s_i != st {
                continue;
            }
            let recs_s = records_by_msv
                .get(&(sp.start_measure, st, v))
                .map_or(&[][..], |r| r.as_slice());
            let gmap_s = grace_by_msv.get(&(sp.start_measure, st, v));
            let has_note = recs_s
                .iter()
                .any(|r| r.onset_div < end_bound_s && r.onset_div + r.dur_div > sp.start_div)
                || gmap_s.is_some_and(|gm| {
                    gm.keys()
                        .any(|&g_on| sp.start_div <= g_on && g_on < end_bound_s)
                });
            if has_note {
                covered_s.push(v);
                let has_exact = recs_s.iter().any(|r| r.onset_div == sp.start_div)
                    || gmap_s.is_some_and(|gm| gm.contains_key(&sp.start_div));
                if has_exact {
                    exact_start_s.push(v);
                }
            }
        }
    }

    let pick_v_stop = |min_voice_allowed: i32| -> (Option<i32>, Option<i32>) {
        let start_bound_e = if sp.start_measure == sp.end_measure {
            sp.start_div
        } else {
            0
        };
        let mut best_key: Option<(i32, i32, i32, i32)> = None;
        let mut best_v: Option<i32> = None;
        let mut best_grace_div: Option<i32> = None;

        if let Some(svs) = sv_order_by_m.get(&sp.end_measure) {
            for &(s_i, v) in svs {
                if s_i != st || v < min_voice_allowed {
                    continue;
                }
                if let Some(recs_e) = records_by_msv.get(&(sp.end_measure, st, v)) {
                    for r in recs_e {
                        if r.onset_div >= start_bound_e && r.onset_div < sp.end_div {
                            let cand_key = (
                                r.onset_div,
                                (r.onset_div + r.dur_div).min(sp.end_div),
                                1,
                                v,
                            );
                            if best_key.is_none_or(|bk| cand_key > bk) {
                                best_key = Some(cand_key);
                                best_v = Some(v);
                                best_grace_div = None;
                            }
                        }
                    }
                }
                if let Some(gmap_e) = grace_by_msv.get(&(sp.end_measure, st, v)) {
                    for &g_on in gmap_e.keys() {
                        if start_bound_e <= g_on && g_on < sp.end_div {
                            let cand_key = (g_on, g_on, 0, v);
                            if best_key.is_none_or(|bk| cand_key > bk) {
                                best_key = Some(cand_key);
                                best_v = Some(v);
                                best_grace_div = Some(g_on);
                            }
                        }
                    }
                }
            }

            if best_v.is_none() {
                for &(s_i, v) in svs {
                    if s_i != st || v < min_voice_allowed {
                        continue;
                    }
                    if let Some(gmap_e) = grace_by_msv.get(&(sp.end_measure, st, v)) {
                        for &g_on in gmap_e.keys() {
                            if g_on == sp.end_div && g_on >= start_bound_e {
                                let cand_key = (g_on, g_on, 0, v);
                                if best_key.is_none_or(|bk| cand_key > bk) {
                                    best_key = Some(cand_key);
                                    best_v = Some(v);
                                    best_grace_div = Some(g_on);
                                }
                            }
                        }
                    }
                }
            }
        }
        (best_v, best_grace_div)
    };

    let (raw_stop, raw_grace_div) = pick_v_stop(1);
    if sp.start_measure < sp.end_measure {
        let v_start = exact_start_s
            .iter()
            .copied()
            .min()
            .or_else(|| covered_s.iter().copied().min())
            .unwrap_or(1);
        let v_stop = raw_stop.unwrap_or(1);
        (v_start, v_stop, raw_grace_div)
    } else {
        let v_start = exact_start_s
            .iter()
            .copied()
            .filter(|&v| raw_stop.is_none_or(|rs| v <= rs))
            .min()
            .or_else(|| covered_s.iter().copied().min())
            .unwrap_or(1);
        let (v_stop_opt, grace_stop_div) = pick_v_stop(v_start);
        match v_stop_opt {
            Some(vs) => (v_start, vs, grace_stop_div),
            None => (v_start, v_start, None),
        }
    }
}

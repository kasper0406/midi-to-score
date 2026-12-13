//! Measure voice ordering, secondary-voice plans, and clean cursor-hosted direction schedules.

use std::collections::{BTreeMap, BTreeSet};

use crate::interpretation::dynamics::{DynamicEvent, WedgeEvent};
use crate::interpretation::ottava::OttavaSpan;
use crate::layout::measures::UnfoldedLayout;
use crate::notation::chord_records::RecordsByMsv;
use crate::notation::grace::GraceByMsv;
use crate::notation::rests::{decompose_rest_span, div_to_symbol_or_default};
use crate::notation::secondary_voices::{plan_secondary_voice_events, SecondaryPlan};

use super::span_numbers::{allocate_doc_span_numbers, DocOrderKey};
use super::voice_reachability::{build_sv_reachability, resolve_ottava_span_voices, SvReachability};

/// Payload carried by a scheduled MusicXML `<direction>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectionPayload {
    Pedal(String),
    Dynamics(String),
    Wedge { kind: String, number: i32 },
    OctaveShift {
        shift_type: String,
        placement: String,
        size: i32,
        number: i32,
    },
    ArpeggioText {
        text: String,
        placement: String,
        font_style: Option<String>,
    },
}

/// A cursor-hosted MusicXML direction scheduled within `(measure, staff, voice)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledDirection {
    pub ev_div: i32,
    pub rank: i32,
    pub payload: DirectionPayload,
    pub payload_staff: i32,
}

/// Output of [`schedule_measure_directions`].
#[derive(Debug, Clone, Default)]
pub struct ScheduleResult {
    pub sv_order_by_m: BTreeMap<i32, Vec<(i32, i32)>>,
    pub sec_plan_by_msv: BTreeMap<(i32, i32, i32), SecondaryPlan>,
    pub dir_events_by_msv: BTreeMap<(i32, i32, i32), Vec<ScheduledDirection>>,
}

/// Compute measure voice order, secondary-voice plans, and clean cursor-hosted direction schedules.
#[allow(clippy::too_many_arguments)]
pub fn schedule_measure_directions(
    first_m: i32,
    last_m: i32,
    layout: &UnfoldedLayout,
    records_by_msv: &RecordsByMsv,
    grace_by_msv: &GraceByMsv,
    pedal_events_by_measure: &BTreeMap<i32, Vec<(i32, String)>>,
    dyn_events_out: &[DynamicEvent],
    wedge_events_out: &[WedgeEvent],
    ottava_spans_out: &[OttavaSpan],
    arpeggio_text_events: &[(i32, i32, i32)],
) -> ScheduleResult {
    let mut sv_order_by_m: BTreeMap<i32, Vec<(i32, i32)>> = BTreeMap::new();
    let mut sv_pos_by_m: BTreeMap<i32, BTreeMap<(i32, i32), usize>> = BTreeMap::new();
    let mut sec_plan_by_msv: BTreeMap<(i32, i32, i32), SecondaryPlan> = BTreeMap::new();
    let mut reach_by_msv: BTreeMap<(i32, i32, i32), SvReachability> = BTreeMap::new();

    for m in first_m..=last_m {
        let mut extra_s1 = BTreeSet::new();
        let mut extra_s2 = BTreeSet::new();
        for (&(mk, st, v), recs) in records_by_msv {
            if mk == m && v > 1 && !recs.is_empty() {
                if st == 1 {
                    extra_s1.insert(v);
                } else if st == 2 {
                    extra_s2.insert(v);
                }
            }
        }
        for (&(mk, st, v), gmap) in grace_by_msv {
            if mk == m && v > 1 && !gmap.is_empty() {
                if st == 1 {
                    extra_s1.insert(v);
                } else if st == 2 {
                    extra_s2.insert(v);
                }
            }
        }

        let mut sv_order = Vec::with_capacity(2 + extra_s1.len() + extra_s2.len());
        sv_order.push((1, 1));
        for v in extra_s1 {
            sv_order.push((1, v));
        }
        sv_order.push((2, 1));
        for v in extra_s2 {
            sv_order.push((2, v));
        }

        let pos_map: BTreeMap<(i32, i32), usize> =
            sv_order.iter().enumerate().map(|(i, &sv)| (sv, i)).collect();
        sv_pos_by_m.insert(m, pos_map);

        let m_len = layout.length(m);
        let ts_m = layout.time_sigs[&m];
        let beat_divs = layout.beat_divs_for(m);
        let phase_off = layout.phase_offset_for(m);
        let is_pickup_m = m == 0;

        for &(st, vo) in &sv_order {
            let recs = records_by_msv
                .get(&(m, st, vo))
                .map_or(&[][..], |r| r.as_slice());
            let g_onsets: Vec<i32> = grace_by_msv
                .get(&(m, st, vo))
                .map_or_else(Vec::new, |gm| gm.keys().copied().collect());
            let is_sec = vo > 1;
            let reach = if is_sec {
                let plan = plan_secondary_voice_events(
                    recs,
                    &g_onsets,
                    m_len,
                    beat_divs,
                    ts_m,
                    is_pickup_m,
                    phase_off,
                    &[],
                );
                let r = build_sv_reachability(
                    recs,
                    &g_onsets,
                    m_len,
                    true,
                    Some(&plan.events),
                );
                sec_plan_by_msv.insert((m, st, vo), plan);
                r
            } else {
                build_sv_reachability(recs, &g_onsets, m_len, false, None)
            };
            reach_by_msv.insert((m, st, vo), reach);
        }

        sv_order_by_m.insert(m, sv_order);
    }

    let mut accepted_splits_by_gap: BTreeMap<(i32, i32, i32, i32, i32), Vec<i32>> =
        BTreeMap::new();

    let split_is_tuplet_free = |m_k: i32, a: i32, b: i32| -> bool {
        let parts = decompose_rest_span(
            a,
            b,
            layout.beat_divs_for(m_k),
            Some(layout.time_sigs[&m_k]),
            Some(layout.length(m_k)),
            m_k == 0,
            layout.phase_offset_for(m_k),
        );
        parts
            .into_iter()
            .all(|(_, d)| div_to_symbol_or_default(d).time_mod.is_none())
    };

    let try_accept_rest_split =
        |m_k: i32, sv: (i32, i32), ev_div: i32, accepted: &mut BTreeMap<(i32, i32, i32, i32, i32), Vec<i32>>| -> bool {
            let Some(reach) = reach_by_msv.get(&(m_k, sv.0, sv.1)) else {
                return false;
            };
            for &(g_a, g_b) in &reach.rest_gaps {
                if !(g_a < ev_div && ev_div < g_b) {
                    continue;
                }
                let gap_key = (m_k, sv.0, sv.1, g_a, g_b);
                let prev_splits = accepted.get(&gap_key).cloned().unwrap_or_default();
                let mut cand_set: BTreeSet<i32> = prev_splits.iter().copied().collect();
                cand_set.insert(ev_div);
                let cand_splits: Vec<i32> = cand_set.into_iter().collect();

                let mut sub_bounds = vec![g_a];
                for &sp in &cand_splits {
                    if split_is_tuplet_free(m_k, *sub_bounds.last().unwrap(), sp)
                        && split_is_tuplet_free(m_k, sp, g_b)
                    {
                        sub_bounds.push(sp);
                    }
                }
                if sub_bounds.contains(&ev_div)
                    && prev_splits.iter().all(|sp| sub_bounds.contains(sp))
                {
                    accepted.insert(gap_key, cand_splits);
                    return true;
                }
                return false;
            }
            false
        };

    let can_reach_cleanly_now =
        |m_k: i32, sv: (i32, i32), ev_div: i32, accepted: &mut BTreeMap<(i32, i32, i32, i32, i32), Vec<i32>>| -> bool {
            let Some(reach) = reach_by_msv.get(&(m_k, sv.0, sv.1)) else {
                return false;
            };
            if reach.exact_ticks.contains(&ev_div) {
                return true;
            }
            if reach
                .forward_gaps
                .iter()
                .any(|&(f_a, f_b)| f_a < ev_div && ev_div < f_b)
            {
                return true;
            }
            if sv.1 == 1
                && reach
                    .rest_gaps
                    .iter()
                    .any(|&(g_a, g_b)| g_a < ev_div && ev_div < g_b)
            {
                return try_accept_rest_split(m_k, sv, ev_div, accepted);
            }
            false
        };

    let default_sv_list = vec![(1, 1), (2, 1)];
    let pick_clean_sv =
        |m_k: i32, ev_div: i32, preferred_st: i32, accepted: &mut BTreeMap<(i32, i32, i32, i32, i32), Vec<i32>>| -> (i32, i32) {
            let sv_list = sv_order_by_m.get(&m_k).unwrap_or(&default_sv_list);
            let cand_pref = (preferred_st, 1);
            let pref_sv = if sv_list.contains(&cand_pref) {
                cand_pref
            } else {
                (1, 1)
            };

            if reach_by_msv
                .get(&(m_k, pref_sv.0, pref_sv.1))
                .is_some_and(|r| r.exact_ticks.contains(&ev_div))
                || try_accept_rest_split(m_k, pref_sv, ev_div, accepted)
            {
                return pref_sv;
            }

            // Tier 1: exact structural cursor on any other voice/staff in this measure (prefer same staff first)
            for &sv in sv_list.iter().filter(|&&x| x != pref_sv && x.0 == preferred_st) {
                if reach_by_msv
                    .get(&(m_k, sv.0, sv.1))
                    .is_some_and(|r| r.exact_ticks.contains(&ev_div))
                {
                    return sv;
                }
            }
            for &sv in sv_list.iter().filter(|&&x| x != pref_sv && x.0 != preferred_st) {
                if reach_by_msv
                    .get(&(m_k, sv.0, sv.1))
                    .is_some_and(|r| r.exact_ticks.contains(&ev_div))
                {
                    return sv;
                }
            }

            // Tier 2: clean tuplet-free rest split on opposite staff voice 1
            for &sv in sv_list {
                if sv == pref_sv || sv.1 != 1 {
                    continue;
                }
                if try_accept_rest_split(m_k, sv, ev_div, accepted) {
                    return sv;
                }
            }

            // Tier 3: secondary voice `<forward>` interior split
            for &sv in sv_list {
                if sv == pref_sv {
                    continue;
                }
                if reach_by_msv.get(&(m_k, sv.0, sv.1)).is_some_and(|r| {
                    r.forward_gaps
                        .iter()
                        .any(|&(f_a, f_b)| f_a < ev_div && ev_div < f_b)
                }) {
                    return sv;
                }
            }

            pref_sv
        };

    let mut dir_events_by_msv: BTreeMap<(i32, i32, i32), Vec<ScheduledDirection>> = BTreeMap::new();

    for (&pm, pevs) in pedal_events_by_measure {
        for (ev_div, ptype) in pevs {
            let rk = if ptype == "stop" { 0 } else { 6 };
            dir_events_by_msv
                .entry((pm, 2, 1))
                .or_default()
                .push(ScheduledDirection {
                    ev_div: *ev_div,
                    rank: rk,
                    payload: DirectionPayload::Pedal(ptype.clone()),
                    payload_staff: 2,
                });
        }
    }

    for de in dyn_events_out {
        let st_d = if de.staff == 1 || de.staff == 2 {
            de.staff
        } else {
            1
        };
        let host_sv = pick_clean_sv(
            de.measure,
            de.onset_div,
            st_d,
            &mut accepted_splits_by_gap,
        );
        dir_events_by_msv
            .entry((de.measure, host_sv.0, host_sv.1))
            .or_default()
            .push(ScheduledDirection {
                ev_div: de.onset_div,
                rank: 3,
                payload: DirectionPayload::Dynamics(de.marking.clone()),
                payload_staff: st_d,
            });
    }

    let mut wedge_hosts: Vec<(i32, (i32, i32), i32, (i32, i32))> =
        Vec::with_capacity(wedge_events_out.len());
    let mut wedge_intervals: Vec<(DocOrderKey, DocOrderKey, usize)> =
        Vec::with_capacity(wedge_events_out.len());
    for (idx_w, w) in wedge_events_out.iter().enumerate() {
        let sm = w.start_measure;
        let sdiv = w.start_div;
        let em = w.end_measure;
        let ediv = w.end_div;
        let mut host_s = pick_clean_sv(sm, sdiv, 1, &mut accepted_splits_by_gap);
        let mut host_e = pick_clean_sv(em, ediv, 1, &mut accepted_splits_by_gap);
        if sm == em && sv_pos_by_m[&sm][&host_s] > sv_pos_by_m[&em][&host_e] {
            if can_reach_cleanly_now(em, host_s, ediv, &mut accepted_splits_by_gap) {
                host_e = host_s;
            } else {
                host_s = (1, 1);
            }
        }
        let s_key = (sm, sv_pos_by_m[&sm][&host_s], sdiv, 1);
        let e_key = (em, sv_pos_by_m[&em][&host_e], ediv, 0);
        wedge_hosts.push((sm, host_s, em, host_e));
        wedge_intervals.push((s_key, e_key, idx_w));
    }

    let wedge_nums = allocate_doc_span_numbers(&wedge_intervals, 6);
    for (idx_w, w) in wedge_events_out.iter().enumerate() {
        let (sm, host_s, em, host_e) = wedge_hosts[idx_w];
        let w_num = wedge_nums[&idx_w];
        dir_events_by_msv
            .entry((sm, host_s.0, host_s.1))
            .or_default()
            .push(ScheduledDirection {
                ev_div: w.start_div,
                rank: 5,
                payload: DirectionPayload::Wedge {
                    kind: w.kind.clone(),
                    number: w_num,
                },
                payload_staff: 1,
            });
        dir_events_by_msv
            .entry((em, host_e.0, host_e.1))
            .or_default()
            .push(ScheduledDirection {
                ev_div: w.end_div,
                rank: 1,
                payload: DirectionPayload::Wedge {
                    kind: "stop".to_string(),
                    number: w_num,
                },
                payload_staff: 1,
            });
    }

    let mut ottava_voices: Vec<(i32, i32, i32, Option<i32>)> =
        Vec::with_capacity(ottava_spans_out.len());
    let mut ottava_intervals: Vec<(DocOrderKey, DocOrderKey, usize)> =
        Vec::with_capacity(ottava_spans_out.len());
    for (idx_o, sp) in ottava_spans_out.iter().enumerate() {
        let st_o = if sp.staff == 1 || sp.staff == 2 {
            sp.staff
        } else {
            1
        };
        let (v_start, v_stop, grace_stop_div) =
            resolve_ottava_span_voices(sp, &sv_order_by_m, records_by_msv, grace_by_msv, layout);
        let sm = sp.start_measure;
        let em = sp.end_measure;
        let stop_div_eff = grace_stop_div.unwrap_or(sp.end_div);
        let s_pos = sv_pos_by_m
            .get(&sm)
            .and_then(|pm| pm.get(&(st_o, v_start)))
            .copied()
            .unwrap_or(0);
        let e_pos = sv_pos_by_m
            .get(&em)
            .and_then(|pm| pm.get(&(st_o, v_stop)))
            .copied()
            .unwrap_or(0);
        let s_key = (sm, s_pos, sp.start_div, 1);
        let e_key = (em, e_pos, stop_div_eff, 0);
        ottava_voices.push((st_o, v_start, v_stop, grace_stop_div));
        ottava_intervals.push((s_key, e_key, idx_o));
    }

    let ottava_nums = allocate_doc_span_numbers(&ottava_intervals, 6);
    for (idx_o, sp) in ottava_spans_out.iter().enumerate() {
        let (st_o, v_start, v_stop, grace_stop_div) = ottava_voices[idx_o];
        let o_num = ottava_nums[&idx_o];
        let place_o = if sp.shift_type == "up" {
            "below"
        } else {
            "above"
        };
        dir_events_by_msv
            .entry((sp.start_measure, st_o, v_start))
            .or_default()
            .push(ScheduledDirection {
                ev_div: sp.start_div,
                rank: 4,
                payload: DirectionPayload::OctaveShift {
                    shift_type: sp.shift_type.clone(),
                    placement: place_o.to_string(),
                    size: sp.size,
                    number: o_num,
                },
                payload_staff: st_o,
            });
        let stop_div_eff = grace_stop_div.unwrap_or(sp.end_div);
        let stop_rank = if grace_stop_div.is_none() { 2 } else { 7 };
        dir_events_by_msv
            .entry((sp.end_measure, st_o, v_stop))
            .or_default()
            .push(ScheduledDirection {
                ev_div: stop_div_eff,
                rank: stop_rank,
                payload: DirectionPayload::OctaveShift {
                    shift_type: "stop".to_string(),
                    placement: place_o.to_string(),
                    size: sp.size,
                    number: o_num,
                },
                payload_staff: st_o,
            });
    }

    for &(m_a, on_a, st_a) in arpeggio_text_events {
        let st_eff = if st_a == 1 || st_a == 2 { st_a } else { 1 };
        let host_sv = pick_clean_sv(m_a, on_a, st_eff, &mut accepted_splits_by_gap);
        let place_a = if st_eff == 1 { "above" } else { "below" };
        dir_events_by_msv
            .entry((m_a, host_sv.0, host_sv.1))
            .or_default()
            .push(ScheduledDirection {
                ev_div: on_a,
                rank: 5,
                payload: DirectionPayload::ArpeggioText {
                    text: "arp.".to_string(),
                    placement: place_a.to_string(),
                    font_style: Some("italic".to_string()),
                },
                payload_staff: st_eff,
            });
    }

    // Re-plan secondary voices that host interior non-pedal directions so triplet cuts get hidden_rests.
    let dir_keys: Vec<(i32, i32, i32)> = dir_events_by_msv.keys().copied().collect();
    for (m, st, vo) in dir_keys {
        if vo <= 1 || !sec_plan_by_msv.contains_key(&(m, st, vo)) {
            continue;
        }
        let m_len_m = layout.length(m);
        let d_evs = &dir_events_by_msv[&(m, st, vo)];
        let mut cuts = BTreeSet::new();
        for de in d_evs {
            if 0 < de.ev_div
                && de.ev_div < m_len_m
                && !matches!(de.payload, DirectionPayload::Pedal(_))
            {
                cuts.insert(de.ev_div);
            }
        }
        if cuts.is_empty() {
            continue;
        }
        let cuts_vec: Vec<i32> = cuts.into_iter().collect();
        let recs = records_by_msv
            .get(&(m, st, vo))
            .map_or(&[][..], |r| r.as_slice());
        let g_onsets: Vec<i32> = grace_by_msv
            .get(&(m, st, vo))
            .map_or_else(Vec::new, |gm| gm.keys().copied().collect());
        let updated_plan = plan_secondary_voice_events(
            recs,
            &g_onsets,
            m_len_m,
            layout.beat_divs_for(m),
            layout.time_sigs[&m],
            m == 0,
            layout.phase_offset_for(m),
            &cuts_vec,
        );
        sec_plan_by_msv.insert((m, st, vo), updated_plan);
    }

    ScheduleResult {
        sv_order_by_m,
        sec_plan_by_msv,
        dir_events_by_msv,
    }
}

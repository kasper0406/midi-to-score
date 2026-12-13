//! Reconciled per-(measure, staff, voice) chord records and contiguous tie chain reconciliation.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use score_domain::events::QuantizedNote;

use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::UnfoldedLayout;

use super::grace::GraceByMsv;
use super::rests::{decompose_span_for_metre, div_to_symbol};
use super::split::MeasureNoteSeg;

/// A single chord or single-note slot at `(onset_div, dur_div)` within one `(measure, staff, voice)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChordRecord {
    pub onset_div: i32,
    pub dur_div: i32,
    pub notes: Vec<MeasureNoteSeg>,
}

pub type RecordsByMsv = BTreeMap<(i32, i32, i32), Vec<ChordRecord>>;

#[inline]
fn lane_interval_free(intervals: &[(i32, i32)], start_d: i32, end_d: i32) -> bool {
    !intervals
        .iter()
        .any(|&(os_d, oe_d)| os_d < end_d && oe_d > start_d)
}

#[allow(clippy::too_many_arguments)]
fn clone_seg_with(
    seg: &MeasureNoteSeg,
    onset_div: Option<i32>,
    global_onset_div: Option<i32>,
    dur_div: Option<i32>,
    voice: Option<i32>,
    tie_start: Option<bool>,
    tie_stop: Option<bool>,
) -> MeasureNoteSeg {
    MeasureNoteSeg {
        measure: seg.measure,
        onset_div: onset_div.unwrap_or(seg.onset_div),
        global_onset_div: global_onset_div.unwrap_or(seg.global_onset_div),
        dur_div: dur_div.unwrap_or(seg.dur_div),
        pitch: seg.pitch,
        step: seg.step.clone(),
        alter: seg.alter,
        octave: seg.octave,
        staff: seg.staff,
        voice: voice.unwrap_or(seg.voice),
        tie_group_id: seg.tie_group_id,
        tie_start: tie_start.unwrap_or(seg.tie_start),
        tie_stop: tie_stop.unwrap_or(seg.tie_stop),
        accidental: seg.accidental,
        staccato: seg.staccato,
        arpeggiate_dir: seg.arpeggiate_dir.clone(),
        arpeggiate_group_id: seg.arpeggiate_group_id,
    }
}

/// Build non-overlapping chord records per `(measure, staff, voice)` and reconcile exact contiguous ties.
pub fn build_reconciled_chord_records(
    segs_by_measure: &BTreeMap<i32, Vec<MeasureNoteSeg>>,
    layout: &UnfoldedLayout,
) -> RecordsByMsv {
    let mut records_by_msv: RecordsByMsv = BTreeMap::new();
    let mut seg_uids_by_msv: BTreeMap<(i32, i32, i32), Vec<Vec<usize>>> = BTreeMap::new();
    // Key: (tie_group_id, pitch, staff, voice) -> Vec<(uid, global_onset_div, dur_div)>
    let mut all_emitted_by_group: BTreeMap<(i32, i32, i32, i32), Vec<(usize, i32, i32)>> =
        BTreeMap::new();

    let mut first_g_on_by_group: BTreeMap<i32, i32> = BTreeMap::new();
    let mut max_g_end_by_group: BTreeMap<i32, i32> = BTreeMap::new();
    let mut orig_spans_by_msv: BTreeMap<(i32, i32, i32), Vec<(i32, i32, i32)>> = BTreeMap::new();
    let mut reserved_spans_by_msv: BTreeMap<(i32, i32, i32), Vec<(i32, i32, i32)>> =
        BTreeMap::new();

    for (&m_k, m_segs) in segs_by_measure {
        for seg in m_segs {
            let gid = seg.tie_group_id;
            first_g_on_by_group
                .entry(gid)
                .and_modify(|prev| {
                    if seg.global_onset_div < *prev {
                        *prev = seg.global_onset_div;
                    }
                })
                .or_insert(seg.global_onset_div);
            let seg_g_end = seg.global_onset_div + seg.dur_div;
            max_g_end_by_group
                .entry(gid)
                .and_modify(|prev| {
                    if seg_g_end > *prev {
                        *prev = seg_g_end;
                    }
                })
                .or_insert(seg_g_end);
            orig_spans_by_msv
                .entry((m_k, seg.staff, seg.voice.max(1)))
                .or_default()
                .push((seg.onset_div, seg.onset_div + seg.dur_div, gid));
        }
    }

    let future_lane_free = |reserved: &BTreeMap<(i32, i32, i32), Vec<(i32, i32, i32)>>,
                            staff: i32,
                            cand_v: i32,
                            m_from: i32,
                            g_end_target: i32,
                            exclude_gids: &HashSet<i32>|
     -> bool {
        for mk in (m_from + 1)..=layout.last_measure {
            let (mk_s, mk_e) = layout.bounds(mk);
            if mk_s >= g_end_target {
                break;
            }
            let rel_e = (mk_e - mk_s).min(g_end_target - mk_s);
            if rel_e <= 0 {
                continue;
            }
            if let Some(spans) = orig_spans_by_msv.get(&(mk, staff, cand_v)) {
                for &(os_d, oe_d, gid) in spans {
                    if !exclude_gids.contains(&gid) && os_d < rel_e && oe_d > 0 {
                        return false;
                    }
                }
            }
            if let Some(spans) = reserved.get(&(mk, staff, cand_v)) {
                for &(os_d, oe_d, gid) in spans {
                    if !exclude_gids.contains(&gid) && os_d < rel_e && oe_d > 0 {
                        return false;
                    }
                }
            }
        }
        true
    };

    let reserve_future_lane = |reserved: &mut BTreeMap<(i32, i32, i32), Vec<(i32, i32, i32)>>,
                               staff: i32,
                               cand_v: i32,
                               m_from: i32,
                               g_end_target: i32,
                               gid: i32| {
        for mk in (m_from + 1)..=layout.last_measure {
            let (mk_s, mk_e) = layout.bounds(mk);
            if mk_s >= g_end_target {
                break;
            }
            let rel_e = (mk_e - mk_s).min(g_end_target - mk_s);
            if rel_e > 0 {
                reserved
                    .entry((mk, staff, cand_v))
                    .or_default()
                    .push((0, rel_e, gid));
            }
        }
    };

    let is_fresh = |seg: &MeasureNoteSeg| -> bool {
        seg.global_onset_div
            == first_g_on_by_group
                .get(&seg.tie_group_id)
                .copied()
                .unwrap_or(seg.global_onset_div)
    };

    let mut next_uid = 0usize;
    let mut last_bar_end_voice: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();

    for m in layout.first_measure..=layout.last_measure {
        let (m_start, m_end) = layout.bounds(m);
        let m_len = m_end - m_start;
        if m_len <= 0 {
            continue;
        }
        let ts_m = layout.time_sigs[&m];
        let beat_divs = layout.beat_divs_for(m);

        let mut by_staff: BTreeMap<i32, Vec<MeasureNoteSeg>> = BTreeMap::new();
        if let Some(m_segs) = segs_by_measure.get(&m) {
            for seg in m_segs {
                by_staff.entry(seg.staff).or_default().push(seg.clone());
            }
        }

        let mut new_bar_end_voice: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();

        for (staff, mut staff_segs) in by_staff {
            let has_fresh_in_bar: HashSet<(i32, i32)> = staff_segs
                .iter()
                .filter(|seg| is_fresh(seg))
                .map(|seg| (seg.tie_group_id, seg.pitch))
                .collect();

            let mut live_entry_voice: BTreeMap<(i32, i32), i32> = BTreeMap::new();
            for seg in &mut staff_segs {
                if seg.onset_div < 0 {
                    seg.onset_div = 0;
                    seg.global_onset_div = m_start;
                } else if seg.onset_div >= m_len {
                    seg.onset_div = (m_len - 1).max(0);
                    seg.dur_div = seg.dur_div.min(m_len - seg.onset_div);
                    seg.global_onset_div = m_start + seg.onset_div;
                }
                if !is_fresh(seg) && seg.onset_div == 0 {
                    if let Some(&prev_v) =
                        last_bar_end_voice.get(&(seg.tie_group_id, seg.pitch, staff))
                    {
                        live_entry_voice.insert((seg.tie_group_id, seg.pitch), prev_v);
                    }
                }
            }

            let mut live_staff_segs: Vec<MeasureNoteSeg> = Vec::with_capacity(staff_segs.len());
            for mut seg in staff_segs {
                let g_key = (seg.tie_group_id, seg.pitch);
                if !is_fresh(&seg) && !has_fresh_in_bar.contains(&g_key) {
                    let Some(&entry_v) = live_entry_voice.get(&g_key) else {
                        continue;
                    };
                    seg.voice = entry_v;
                }
                live_staff_segs.push(seg);
            }

            let mut by_v: BTreeMap<i32, Vec<MeasureNoteSeg>> = BTreeMap::new();
            for seg in live_staff_segs {
                by_v.entry(seg.voice.max(1)).or_default().push(seg);
            }

            // Hold (ChordRecord, uids) per lane so we can sort together cleanly
            let mut lane_records: BTreeMap<i32, Vec<(ChordRecord, Vec<usize>)>> = BTreeMap::new();
            let mut lane_intervals: BTreeMap<i32, Vec<(i32, i32)>> = BTreeMap::new();
            let mut overflow_segs: Vec<MeasureNoteSeg> = Vec::new();
            let phase_m = layout.phase_offset_for(m);

            // Stage A: resolve primary voices in ascending order
            for (orig_v, v_segs) in by_v {
                let mut by_on: BTreeMap<i32, Vec<MeasureNoteSeg>> = BTreeMap::new();
                for s in v_segs {
                    by_on.entry(s.onset_div).or_default().push(s);
                }
                let onsets: Vec<i32> = by_on.keys().copied().collect();
                let mut rerouted_chains: HashSet<(i32, i32)> = HashSet::new();
                let mut live_end_in_orig: BTreeMap<(i32, i32), i32> = live_entry_voice
                    .iter()
                    .filter(|(g_key, &ev)| ev == orig_v && !has_fresh_in_bar.contains(g_key))
                    .map(|(&g_key, _)| (g_key, 0))
                    .collect();
                let mut cursor = 0i32;

                for (idx_o, &on_d) in onsets.iter().enumerate() {
                    let mut raw_segs: Vec<MeasureNoteSeg> = Vec::new();
                    for s in &by_on[&on_d] {
                        let g_key = (s.tie_group_id, s.pitch);
                        if rerouted_chains.contains(&g_key) {
                            if is_fresh(s) || s.onset_div > 0 {
                                overflow_segs.push(s.clone());
                            }
                        } else if !is_fresh(s) && live_end_in_orig.get(&g_key) != Some(&on_d) {
                            continue;
                        } else {
                            raw_segs.push(s.clone());
                        }
                    }
                    if raw_segs.is_empty() {
                        continue;
                    }

                    if on_d < cursor {
                        for s in raw_segs {
                            let g_key = (s.tie_group_id, s.pitch);
                            if !is_fresh(&s) && live_end_in_orig.contains_key(&g_key) {
                                live_end_in_orig.remove(&g_key);
                                continue;
                            }
                            rerouted_chains.insert(g_key);
                            overflow_segs.push(s);
                        }
                        continue;
                    }

                    raw_segs.sort_by_key(|x| {
                        (
                            if is_fresh(x) { 0 } else { 1 },
                            x.pitch,
                            x.dur_div,
                            x.tie_group_id,
                        )
                    });

                    // Deduplicate identical pitches at this exact (staff, voice, onset) BEFORE lookahead
                    let mut deduped: Vec<MeasureNoteSeg> = Vec::new();
                    let mut seen_by_pitch: BTreeMap<i32, usize> = BTreeMap::new();
                    for seg in raw_segs {
                        if let Some(&prev_idx) = seen_by_pitch.get(&seg.pitch) {
                            if is_fresh(&deduped[prev_idx]) && !is_fresh(&seg) {
                                live_end_in_orig.remove(&(seg.tie_group_id, seg.pitch));
                                continue;
                            } else {
                                rerouted_chains.insert((seg.tie_group_id, seg.pitch));
                                overflow_segs.push(seg);
                            }
                        } else {
                            seen_by_pitch.insert(seg.pitch, deduped.len());
                            deduped.push(seg);
                        }
                    }

                    // Next onset strictly ahead that still has non-rerouted, live segments
                    let mut nxt_on = m_len;
                    for &cand_on in &onsets[(idx_o + 1)..] {
                        if by_on[&cand_on].iter().any(|s| {
                            !rerouted_chains.contains(&(s.tie_group_id, s.pitch))
                                && (is_fresh(s)
                                    || live_end_in_orig.contains_key(&(s.tie_group_id, s.pitch)))
                        }) {
                            nxt_on = cand_on;
                            break;
                        }
                    }

                    let max_avail = (m_len - on_d).min((nxt_on - on_d).max(1));
                    let distinct_durs: BTreeSet<i32> = deduped.iter().map(|s| s.dur_div).collect();
                    let mut stay_chord: Vec<MeasureNoteSeg> = if distinct_durs.len() > 1 {
                        let all_cont_durs: BTreeSet<i32> = deduped
                            .iter()
                            .filter(|s| !is_fresh(s))
                            .map(|s| s.dur_div)
                            .collect();
                        let keep_dur = if !all_cont_durs.is_empty() {
                            all_cont_durs
                                .iter()
                                .copied()
                                .filter(|&d| d <= max_avail)
                                .max()
                                .unwrap_or_else(|| *all_cont_durs.iter().next().unwrap())
                        } else {
                            distinct_durs
                                .iter()
                                .copied()
                                .filter(|&d| d <= max_avail)
                                .max()
                                .unwrap_or_else(|| *distinct_durs.iter().next().unwrap())
                        };
                        let mut stay = Vec::new();
                        for seg in deduped {
                            if seg.dur_div == keep_dur {
                                stay.push(seg);
                            } else {
                                let g_key = (seg.tie_group_id, seg.pitch);
                                if !is_fresh(&seg) {
                                    live_end_in_orig.remove(&g_key);
                                } else {
                                    rerouted_chains.insert(g_key);
                                    overflow_segs.push(seg);
                                }
                            }
                        }
                        stay
                    } else {
                        deduped
                    };

                    if stay_chord.len() > 1 {
                        let cont_g_ends: Vec<i32> = stay_chord
                            .iter()
                            .filter(|s| !is_fresh(s))
                            .map(|s| {
                                max_g_end_by_group
                                    .get(&s.tie_group_id)
                                    .copied()
                                    .unwrap_or(m_end)
                            })
                            .collect();
                        if let Some(&keep_g_end) = cont_g_ends.first() {
                            let mut filtered = Vec::with_capacity(stay_chord.len());
                            for seg in stay_chord {
                                let seg_g_end = max_g_end_by_group
                                    .get(&seg.tie_group_id)
                                    .copied()
                                    .unwrap_or(m_end);
                                if is_fresh(&seg) && seg_g_end != keep_g_end {
                                    rerouted_chains.insert((seg.tie_group_id, seg.pitch));
                                    overflow_segs.push(seg);
                                } else {
                                    filtered.push(seg);
                                }
                            }
                            stay_chord = filtered;
                        }
                    }

                    if stay_chord.is_empty() {
                        continue;
                    }

                    let raw_dur = stay_chord[0].dur_div;
                    let eff_dur = raw_dur.min(max_avail).max(1);
                    let emit_parts = if eff_dur == raw_dur && div_to_symbol(raw_dur).is_some() {
                        vec![(on_d, raw_dur)]
                    } else {
                        decompose_span_for_metre(
                            on_d,
                            on_d + eff_dur,
                            ts_m,
                            beat_divs,
                            m_len,
                            false,
                            m == 0,
                            phase_m,
                        )
                    };

                    for (p_on, p_dur) in emit_parts {
                        let mut part_segs = Vec::with_capacity(stay_chord.len());
                        let mut part_uids = Vec::with_capacity(stay_chord.len());
                        let g_on = m_start + p_on;
                        for c in &stay_chord {
                            let cloned = clone_seg_with(
                                c,
                                Some(p_on),
                                Some(g_on),
                                Some(p_dur),
                                Some(orig_v),
                                Some(false),
                                Some(false),
                            );
                            let uid = next_uid;
                            next_uid += 1;
                            all_emitted_by_group
                                .entry((cloned.tie_group_id, cloned.pitch, staff, orig_v))
                                .or_default()
                                .push((uid, cloned.global_onset_div, cloned.dur_div));
                            if p_on + p_dur == m_len {
                                new_bar_end_voice
                                    .insert((cloned.tie_group_id, cloned.pitch, staff), orig_v);
                            }
                            part_segs.push(cloned);
                            part_uids.push(uid);
                        }
                        lane_records.entry(orig_v).or_default().push((
                            ChordRecord {
                                onset_div: p_on,
                                dur_div: p_dur,
                                notes: part_segs,
                            },
                            part_uids,
                        ));
                        lane_intervals
                            .entry(orig_v)
                            .or_default()
                            .push((p_on, p_on + p_dur));
                    }

                    cursor = on_d + eff_dur;
                    for c in &stay_chord {
                        let g_key = (c.tie_group_id, c.pitch);
                        if eff_dur == raw_dur {
                            live_end_in_orig.insert(g_key, cursor);
                        } else {
                            live_end_in_orig.remove(&g_key);
                        }
                    }
                }
            }

            // Stage B: place overflowing / duplicate-pitch chains into free voice lanes on the same staff
            if !overflow_segs.is_empty() {
                let mut chain_map: BTreeMap<(i32, i32, i32), Vec<MeasureNoteSeg>> =
                    BTreeMap::new();
                for s in overflow_segs {
                    chain_map
                        .entry((s.tie_group_id, s.pitch, s.voice.max(1)))
                        .or_default()
                        .push(s);
                }

                let mut chains: Vec<Vec<MeasureNoteSeg>> = chain_map.into_values().collect();
                chains.sort_by_key(|ch| {
                    let min_on = ch.iter().map(|s| s.onset_div).min().unwrap_or(0);
                    let sum_dur: i32 = ch.iter().map(|s| s.dur_div).sum();
                    (min_on, -sum_dur, ch[0].pitch, ch[0].tie_group_id)
                });

                // Index `(lv, r_on, r_dur) -> rec_idx` inside `lane_records[lv]`
                let mut slot_lookup: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
                for (&lv, recs) in &lane_records {
                    for (rec_idx, (rec, _)) in recs.iter().enumerate() {
                        slot_lookup.insert((lv, rec.onset_div, rec.dur_div), rec_idx);
                    }
                }

                for mut ch in chains {
                    ch.sort_by_key(|s| s.onset_div);
                    let mut norm_segs: Vec<MeasureNoteSeg> = Vec::new();
                    for s in ch {
                        let s_end = m_len.min((s.onset_div + s.dur_div).max(s.onset_div + 1));
                        if s.dur_div == (s_end - s.onset_div) && div_to_symbol(s.dur_div).is_some()
                        {
                            norm_segs.push(s);
                        } else {
                            for (p_on, p_dur) in decompose_span_for_metre(
                                s.onset_div,
                                s_end,
                                ts_m,
                                beat_divs,
                                m_len,
                                false,
                                m == 0,
                                phase_m,
                            ) {
                                norm_segs.push(clone_seg_with(
                                    &s,
                                    Some(p_on),
                                    Some(m_start + p_on),
                                    Some(p_dur),
                                    None,
                                    None,
                                    None,
                                ));
                            }
                        }
                    }
                    if norm_segs.is_empty() {
                        continue;
                    }

                    let c_on = norm_segs[0].onset_div;
                    let c_end = norm_segs
                        .iter()
                        .map(|s| s.onset_div + s.dur_div)
                        .max()
                        .unwrap_or(c_on);
                    let orig_v = norm_segs[0].voice.max(1);
                    let pred_v = last_bar_end_voice
                        .get(&(norm_segs[0].tie_group_id, norm_segs[0].pitch, staff))
                        .copied();

                    let mut base_prefs: Vec<i32> = [1, 2, 3, 4]
                        .into_iter()
                        .filter(|&v| v != orig_v)
                        .chain(std::iter::once(orig_v))
                        .collect();
                    if let Some(pv) = pred_v {
                        let mut reordered = vec![pv];
                        for v in base_prefs {
                            if v != pv {
                                reordered.push(v);
                            }
                        }
                        base_prefs = reordered;
                    }

                    let mut joined_slot = false;
                    if norm_segs.len() == 1 {
                        let seg0 = &norm_segs[0];
                        let seg0_bar_end = seg0.onset_div + seg0.dur_div == m_len;
                        let seg0_g_end = max_g_end_by_group
                            .get(&seg0.tie_group_id)
                            .copied()
                            .unwrap_or(m_end);
                        let seg0_rem_after = (seg0_g_end - m_end).max(0);
                        let mut join_candidates: Vec<i32> =
                            lane_records.keys().copied().filter(|&v| v > 1).collect();
                        if let Some(pv) = pred_v {
                            if join_candidates.contains(&pv) {
                                let mut jc = vec![pv];
                                for v in join_candidates {
                                    if v != pv {
                                        jc.push(v);
                                    }
                                }
                                join_candidates = jc;
                            }
                        }

                        for cand_v in join_candidates {
                            let Some(&rec_idx) =
                                slot_lookup.get(&(cand_v, seg0.onset_div, seg0.dur_div))
                            else {
                                continue;
                            };
                            let slot_notes = &lane_records[&cand_v][rec_idx].0.notes;
                            let pitch_free = slot_notes.iter().all(|x| x.pitch != seg0.pitch);
                            if !pitch_free {
                                continue;
                            }
                            let bar_end_ok = if !seg0_bar_end {
                                true
                            } else {
                                let same_rem = slot_notes.iter().all(|x| {
                                    let xg = max_g_end_by_group
                                        .get(&x.tie_group_id)
                                        .copied()
                                        .unwrap_or(m_end);
                                    (xg - m_end).max(0) == seg0_rem_after
                                });
                                if !same_rem {
                                    false
                                } else if seg0_rem_after == 0 {
                                    true
                                } else {
                                    let mut excl: HashSet<i32> =
                                        slot_notes.iter().map(|x| x.tie_group_id).collect();
                                    excl.insert(seg0.tie_group_id);
                                    future_lane_free(
                                        &reserved_spans_by_msv,
                                        staff,
                                        cand_v,
                                        m,
                                        seg0_g_end,
                                        &excl,
                                    )
                                }
                            };
                            if !bar_end_ok {
                                continue;
                            }

                            let placed = clone_seg_with(
                                seg0,
                                None,
                                None,
                                None,
                                Some(cand_v),
                                Some(false),
                                Some(false),
                            );
                            let uid = next_uid;
                            next_uid += 1;
                            let placed_on = placed.global_onset_div;
                            let placed_dur = placed.dur_div;
                            let placed_gid = placed.tie_group_id;
                            let placed_pitch = placed.pitch;
                            let placed_rel_end = placed.onset_div + placed.dur_div;

                            let entry = &mut lane_records.get_mut(&cand_v).unwrap()[rec_idx];
                            let mut combined: Vec<(MeasureNoteSeg, usize)> = entry
                                .0
                                .notes
                                .drain(..)
                                .zip(entry.1.drain(..))
                                .collect();
                            combined.push((placed, uid));
                            combined.sort_by_key(|(s, _)| s.pitch);
                            for (s, u) in combined {
                                entry.0.notes.push(s);
                                entry.1.push(u);
                            }

                            all_emitted_by_group
                                .entry((placed_gid, placed_pitch, staff, cand_v))
                                .or_default()
                                .push((uid, placed_on, placed_dur));
                            if placed_rel_end == m_len {
                                new_bar_end_voice
                                    .insert((placed_gid, placed_pitch, staff), cand_v);
                                if seg0_rem_after > 0 {
                                    reserve_future_lane(
                                        &mut reserved_spans_by_msv,
                                        staff,
                                        cand_v,
                                        m,
                                        seg0_g_end,
                                        placed_gid,
                                    );
                                }
                            }
                            joined_slot = true;
                            break;
                        }
                    }
                    if joined_slot {
                        continue;
                    }

                    let tail_g_end = max_g_end_by_group
                        .get(&norm_segs[0].tie_group_id)
                        .copied()
                        .unwrap_or(m_end);
                    let crosses_bar_out = c_end == m_len && tail_g_end > m_end;
                    let mut own_gids = HashSet::new();
                    own_gids.insert(norm_segs[0].tie_group_id);

                    let mut chosen_lane: Option<i32> = None;
                    for &cand_v in &base_prefs {
                        let iv_free = lane_intervals
                            .get(&cand_v)
                            .is_none_or(|ivs| lane_interval_free(ivs, c_on, c_end));
                        if iv_free
                            && (!crosses_bar_out
                                || future_lane_free(
                                    &reserved_spans_by_msv,
                                    staff,
                                    cand_v,
                                    m,
                                    tail_g_end,
                                    &own_gids,
                                ))
                        {
                            chosen_lane = Some(cand_v);
                            break;
                        }
                    }
                    let chosen_lane = match chosen_lane {
                        Some(v) => v,
                        None => {
                            let mut cand_v = 5i32;
                            loop {
                                let iv_free = lane_intervals
                                    .get(&cand_v)
                                    .is_none_or(|ivs| lane_interval_free(ivs, c_on, c_end));
                                if iv_free
                                    && (!crosses_bar_out
                                        || future_lane_free(
                                            &reserved_spans_by_msv,
                                            staff,
                                            cand_v,
                                            m,
                                            tail_g_end,
                                            &own_gids,
                                        ))
                                {
                                    break cand_v;
                                }
                                cand_v += 1;
                            }
                        }
                    };
                    if crosses_bar_out {
                        reserve_future_lane(
                            &mut reserved_spans_by_msv,
                            staff,
                            chosen_lane,
                            m,
                            tail_g_end,
                            norm_segs[0].tie_group_id,
                        );
                    }

                    for seg in norm_segs {
                        let placed = clone_seg_with(
                            &seg,
                            None,
                            None,
                            None,
                            Some(chosen_lane),
                            Some(false),
                            Some(false),
                        );
                        let uid = next_uid;
                        next_uid += 1;
                        let p_on = placed.onset_div;
                        let p_dur = placed.dur_div;
                        let g_on = placed.global_onset_div;
                        let gid = placed.tie_group_id;
                        let pitch = placed.pitch;

                        let lane_vec = lane_records.entry(chosen_lane).or_default();
                        let rec_idx = lane_vec.len();
                        lane_vec.push((
                            ChordRecord {
                                onset_div: p_on,
                                dur_div: p_dur,
                                notes: vec![placed],
                            },
                            vec![uid],
                        ));
                        slot_lookup.insert((chosen_lane, p_on, p_dur), rec_idx);
                        lane_intervals
                            .entry(chosen_lane)
                            .or_default()
                            .push((p_on, p_on + p_dur));
                        all_emitted_by_group
                            .entry((gid, pitch, staff, chosen_lane))
                            .or_default()
                            .push((uid, g_on, p_dur));
                        if p_on + p_dur == m_len {
                            new_bar_end_voice.insert((gid, pitch, staff), chosen_lane);
                        }
                    }
                }
            }

            for (v_lane, mut recs) in lane_records {
                if !recs.is_empty() {
                    recs.sort_by_key(|(rec, _)| rec.onset_div);
                    let mut out_recs = Vec::with_capacity(recs.len());
                    let mut out_uids = Vec::with_capacity(recs.len());
                    for (rec, uids) in recs {
                        out_recs.push(rec);
                        out_uids.push(uids);
                    }
                    records_by_msv.insert((m, staff, v_lane), out_recs);
                    seg_uids_by_msv.insert((m, staff, v_lane), out_uids);
                }
            }
        }

        last_bar_end_voice = new_bar_end_voice;
    }

    // Reconcile ties strictly on realized contiguous segments
    let mut tie_starts: HashSet<usize> = HashSet::new();
    let mut tie_stops: HashSet<usize> = HashSet::new();
    let mut dropped_uids: HashSet<usize> = HashSet::new();

    for ((gid, _pitch, _staff, _voice), mut seg_list) in all_emitted_by_group {
        if seg_list.is_empty() {
            continue;
        }
        seg_list.sort_by_key(|&(_uid, g_on, _dur)| g_on);
        let first_g_on = first_g_on_by_group.get(&gid).copied().unwrap_or(seg_list[0].1);
        if seg_list[0].1 != first_g_on {
            for (uid, _, _) in seg_list {
                dropped_uids.insert(uid);
            }
            continue;
        }
        if seg_list.len() < 2 {
            continue;
        }
        let mut broken = false;
        for i in 0..(seg_list.len() - 1) {
            let (uid_a, g_on_a, dur_a) = seg_list[i];
            let (uid_b, g_on_b, _) = seg_list[i + 1];
            if !broken && g_on_a + dur_a == g_on_b {
                tie_starts.insert(uid_a);
                tie_stops.insert(uid_b);
            } else {
                broken = true;
                dropped_uids.insert(uid_b);
            }
        }
    }

    let keys: Vec<(i32, i32, i32)> = records_by_msv.keys().copied().collect();
    for key in keys {
        let recs = records_by_msv.remove(&key).unwrap();
        let uids_per_rec = seg_uids_by_msv.remove(&key).unwrap();
        let mut cleaned = Vec::with_capacity(recs.len());
        for (mut rec, uids) in recs.into_iter().zip(uids_per_rec.into_iter()) {
            let mut kept_notes = Vec::with_capacity(rec.notes.len());
            for (mut seg, uid) in rec.notes.into_iter().zip(uids.into_iter()) {
                if dropped_uids.contains(&uid) {
                    continue;
                }
                if tie_starts.contains(&uid) {
                    seg.tie_start = true;
                }
                if tie_stops.contains(&uid) {
                    seg.tie_stop = true;
                }
                kept_notes.push(seg);
            }
            if !kept_notes.is_empty() {
                rec.notes = kept_notes;
                cleaned.push(rec);
            }
        }
        if !cleaned.is_empty() {
            records_by_msv.insert(key, cleaned);
        }
    }

    records_by_msv
}

/// Build reconciled `QuantizedNote` spans matching `layout` and `records_by_msv` exactly.
pub fn build_reconciled_qnotes_for_layout(
    records_by_msv: &RecordsByMsv,
    grace_by_msv: &GraceByMsv,
    layout: &UnfoldedLayout,
    blocked_boundary_divs: &[i32],
    source_notes: Option<&[QuantizedNote]>,
) -> Vec<QuantizedNote> {
    let blocked_set: HashSet<i32> = blocked_boundary_divs.iter().copied().collect();
    let div_q = DIVISIONS_PER_QUARTER as f64;

    struct SpanItem<'a> {
        g_on: i32,
        g_end: i32,
        first_seg: &'a MeasureNoteSeg,
    }
    let mut grouped: BTreeMap<(i32, i32, i32, i32), Vec<SpanItem<'_>>> = BTreeMap::new();

    for (&(m, staff, voice), recs) in records_by_msv {
        if !(layout.first_measure <= m && m <= layout.last_measure) {
            continue;
        }
        let m_start = layout.starts[&m];
        for rec in recs {
            for seg in &rec.notes {
                let g_on = m_start + seg.onset_div;
                let g_end = g_on + seg.dur_div;
                let spans = grouped
                    .entry((seg.tie_group_id, seg.pitch, staff, voice))
                    .or_default();
                let merge = spans.last().is_some_and(|last| {
                    seg.tie_stop && last.g_end == g_on && !blocked_set.contains(&g_on)
                });
                if merge {
                    spans.last_mut().unwrap().g_end = g_end;
                } else {
                    spans.push(SpanItem {
                        g_on,
                        g_end,
                        first_seg: seg,
                    });
                }
            }
        }
    }

    let mut out = Vec::new();
    for ((gid, pitch, staff, voice), spans) in grouped {
        for (sp_idx, sp) in spans.into_iter().enumerate() {
            let (m_on, _) = layout.div_to_measure_rel(sp.g_on);
            let dur_q = (sp.g_end - sp.g_on).max(1) as f64 / div_q;
            let on_q = (sp.g_on as f64) / div_q;
            let rec_id = source_notes
                .and_then(|sn| usize::try_from(gid).ok().and_then(|idx| sn.get(idx)))
                .map(|n| n.note_id.clone())
                .unwrap_or_else(|| format!("rec_{gid}_{sp_idx}"));
            out.push(QuantizedNote {
                note_id: rec_id,
                pitch,
                onset_sec: 0.0,
                offset_sec: 0.0,
                velocity: 80,
                onset_beat: on_q,
                duration_beat: dur_q,
                onset_quarter: on_q,
                duration_quarter: dur_q,
                measure: m_on,
                beat_in_measure: 0.0,
                subdivision: 1,
                staff,
                voice,
                step: sp.first_seg.step.clone(),
                alter: sp.first_seg.alter,
                octave: sp.first_seg.octave,
                is_grace: false,
                is_staccato: false,
                under_pedal: false,
            });
        }
    }

    for (&(m, staff, voice), gmap) in grace_by_msv {
        if !(layout.first_measure <= m && m <= layout.last_measure) {
            continue;
        }
        let m_start = layout.starts[&m];
        for g_list in gmap.values() {
            for g in g_list {
                let on_q = ((m_start + g.onset_div) as f64) / div_q;
                let gr_id = source_notes
                    .and_then(|sn| sn.get(g.order_idx))
                    .map(|n| n.note_id.clone())
                    .unwrap_or_else(|| format!("rec_gr_{m}_{staff}_{voice}_{}", g.order_idx));
                out.push(QuantizedNote {
                    note_id: gr_id,
                    pitch: g.pitch,
                    onset_sec: g.onset_sec,
                    offset_sec: g.onset_sec,
                    velocity: 80,
                    onset_beat: on_q,
                    duration_beat: 0.0,
                    onset_quarter: on_q,
                    duration_quarter: 0.0,
                    measure: m,
                    beat_in_measure: 0.0,
                    subdivision: 1,
                    staff,
                    voice,
                    step: g.step.clone(),
                    alter: g.alter,
                    octave: g.octave,
                    is_grace: true,
                    is_staccato: false,
                    under_pedal: false,
                });
            }
        }
    }

    out.sort_by(|a, b| {
        a.onset_quarter
            .total_cmp(&b.onset_quarter)
            .then_with(|| a.is_grace.cmp(&b.is_grace).reverse())
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.staff.cmp(&b.staff))
            .then_with(|| a.voice.cmp(&b.voice))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });
    out
}

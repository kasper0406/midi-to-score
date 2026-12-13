//! Micro-rest absorption into readable durations/staccatos and micro-offset grace snapping.

use std::collections::HashSet;

use crate::layout::UnfoldedLayout;

use super::chord_records::{ChordRecord, RecordsByMsv};
use super::grace::GraceByMsv;
use super::rests::{decompose_rest_span, decompose_span_for_metre};
use super::split::MeasureNoteSeg;

/// Absorb tiny post-release gaps into readable durations/staccatos and snap micro-offset grace notes.
pub fn tidy_micro_rests(
    records_by_msv: &mut RecordsByMsv,
    grace_by_msv: &mut GraceByMsv,
    layout: &UnfoldedLayout,
    blocked_cross_bar_measures: &HashSet<i32>,
    merged_pedals: &[(i32, i32)],
) {
    // Phase 1: snap grace notes sitting 1..3 ticks before next chord onset / beat / barline
    for m in layout.first_measure..=layout.last_measure {
        let m_start = layout.starts[&m];
        let m_len = layout.length(m);
        if m_len <= 0 {
            continue;
        }
        let beat_divs = layout.beat_divs_for(m);
        let phase_off = layout.phase_offset_for(m);
        let grace_keys: Vec<(i32, i32, i32)> = grace_by_msv
            .keys()
            .copied()
            .filter(|&(mk, _, _)| mk == m)
            .collect();

        for (mk, staff, voice) in grace_keys {
            if grace_by_msv
                .get(&(mk, staff, voice))
                .is_none_or(|gm| gm.is_empty())
            {
                continue;
            }
            let spans: Vec<(i32, i32)> = records_by_msv
                .get(&(m, staff, voice))
                .map(|recs| recs.iter().map(|r| (r.onset_div, r.onset_div + r.dur_div)).collect())
                .unwrap_or_default();
            let g_ons: Vec<i32> = grace_by_msv[&(mk, staff, voice)].keys().copied().collect();

            for g_on in g_ons {
                if spans.iter().any(|&(c_on, c_end)| c_on <= g_on && g_on < c_end) {
                    continue;
                }
                let nxt_on = spans
                    .iter()
                    .filter(|&&(c_on, _)| c_on > g_on)
                    .map(|&(c_on, _)| c_on)
                    .min();

                if let Some(nx) = nxt_on {
                    if 0 < nx - g_on && nx - g_on <= 3 {
                        if let Some(mut moved) = grace_by_msv
                            .get_mut(&(mk, staff, voice))
                            .and_then(|gm| gm.remove(&g_on))
                        {
                            for g in &mut moved {
                                g.onset_div = nx;
                                g.global_onset_div = m_start + nx;
                            }
                            grace_by_msv
                                .entry((mk, staff, voice))
                                .or_default()
                                .entry(nx)
                                .or_default()
                                .extend(moved);
                        }
                    }
                } else {
                    let can_cross_bar = !blocked_cross_bar_measures.contains(&m)
                        && 0 < m_len - g_on
                        && m_len - g_on <= 2
                        && m < layout.last_measure
                        && records_by_msv
                            .get(&(m + 1, staff, voice))
                            .is_some_and(|nr| !nr.is_empty() && nr[0].onset_div == 0);
                    if can_cross_bar {
                        if let Some(mut moved) = grace_by_msv
                            .get_mut(&(mk, staff, voice))
                            .and_then(|gm| gm.remove(&g_on))
                        {
                            let nxt_start = layout.starts[&(m + 1)];
                            for g in &mut moved {
                                g.measure = m + 1;
                                g.onset_div = 0;
                                g.global_onset_div = nxt_start;
                            }
                            grace_by_msv
                                .entry((m + 1, staff, voice))
                                .or_default()
                                .entry(0)
                                .or_default()
                                .extend(moved);
                        }
                    } else {
                        let beat_next =
                            m_len.min((((g_on + phase_off) / beat_divs) + 1) * beat_divs - phase_off);
                        if 0 < beat_next - g_on && beat_next - g_on <= 3 {
                            if let Some(mut moved) = grace_by_msv
                                .get_mut(&(mk, staff, voice))
                                .and_then(|gm| gm.remove(&g_on))
                            {
                                for g in &mut moved {
                                    g.onset_div = beat_next;
                                    g.global_onset_div = m_start + beat_next;
                                }
                                grace_by_msv
                                    .entry((mk, staff, voice))
                                    .or_default()
                                    .entry(beat_next)
                                    .or_default()
                                    .extend(moved);
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 2: absorb micro-gaps and short detached tails within each (measure, staff, voice)
    let msv_keys: Vec<(i32, i32, i32)> = records_by_msv.keys().copied().collect();
    for (m, staff, voice) in msv_keys {
        let recs = records_by_msv.get(&(m, staff, voice)).unwrap();
        if recs.is_empty() {
            continue;
        }
        let m_start = layout.starts[&m];
        let m_len = layout.length(m);
        if m_len <= 0 {
            continue;
        }
        let ts_m = layout.time_sigs[&m];
        let beat_divs = layout.beat_divs_for(m);
        let phase_off = layout.phase_offset_for(m);
        let is_secondary = voice > 1;
        let max_detach_gap = (beat_divs / 4).max(3).min(6);
        let grace_ons: Vec<i32> = grace_by_msv
            .get(&(m, staff, voice))
            .map(|gm| gm.keys().copied().collect())
            .unwrap_or_default();

        // Group contiguous tied chord chains inside this measure/voice
        let mut chains: Vec<Vec<ChordRecord>> = Vec::new();
        for rec in recs {
            let can_chain = chains.last().is_some_and(|prev_ch| {
                let prev_rec = prev_ch.last().unwrap();
                if prev_rec.onset_div + prev_rec.dur_div != rec.onset_div
                    || prev_rec.notes.len() != rec.notes.len()
                    || !prev_rec.notes.iter().all(|s| s.tie_start)
                    || !rec.notes.iter().all(|s| s.tie_stop)
                {
                    return false;
                }
                let p_set: HashSet<(i32, i32)> = prev_rec
                    .notes
                    .iter()
                    .map(|s| (s.tie_group_id, s.pitch))
                    .collect();
                let c_set: HashSet<(i32, i32)> = rec
                    .notes
                    .iter()
                    .map(|s| (s.tie_group_id, s.pitch))
                    .collect();
                p_set == c_set
            });
            if can_chain {
                chains.last_mut().unwrap().push(rec.clone());
            } else {
                chains.push(vec![rec.clone()]);
            }
        }

        let mut new_recs: Vec<ChordRecord> = Vec::new();
        for (idx_c, ch) in chains.iter().enumerate() {
            let c_on = ch[0].onset_div;
            let last_rec = ch.last().unwrap();
            let c_end = last_rec.onset_div + last_rec.dur_div;
            let orig_total = c_end - c_on;
            let has_barline_tie_in = ch[0].notes.iter().any(|s| s.tie_stop);
            let has_barline_tie_out = last_rec.notes.iter().any(|s| s.tie_start);
            if has_barline_tie_out {
                new_recs.extend(ch.iter().cloned());
                continue;
            }

            let nxt_chain_on = if idx_c + 1 < chains.len() {
                chains[idx_c + 1][0].onset_div
            } else {
                m_len
            };
            let grace_barrier = grace_ons
                .iter()
                .copied()
                .filter(|&g| c_end <= g && g < nxt_chain_on)
                .min()
                .unwrap_or(m_len);
            let nxt_lim = nxt_chain_on.min(grace_barrier).min(m_len);
            if nxt_lim <= c_end {
                new_recs.extend(ch.iter().cloned());
                continue;
            }

            let abs_end = c_end + phase_off;
            let beat_end = if abs_end % beat_divs != 0 {
                m_len.min((((abs_end / beat_divs) + 1) * beat_divs) - phase_off)
            } else {
                m_len.min(c_end + beat_divs)
            };

            let mut candidates: Vec<i32> = Vec::new();
            if nxt_lim - c_end <= max_detach_gap
                && (((c_end - 1 + phase_off) / beat_divs == (nxt_lim - 1 + phase_off) / beat_divs)
                    || (nxt_lim - c_end <= 3))
            {
                candidates.push(nxt_lim);
            }
            if abs_end % beat_divs != 0 && beat_end <= nxt_lim && (beat_end - c_end) <= max_detach_gap
            {
                if !candidates.contains(&beat_end) {
                    candidates.push(beat_end);
                }
            }
            if !is_secondary && abs_end % beat_divs != 0 && matches!(beat_divs, 24 | 36) {
                let sub_next = (((abs_end / 12) + 1) * 12) - phase_off;
                if sub_next < beat_end
                    && sub_next <= nxt_lim
                    && (sub_next - c_end) <= max_detach_gap
                    && !candidates.contains(&sub_next)
                {
                    candidates.push(sub_next);
                }
            }

            let mut chosen_parts: Option<Vec<(i32, i32)>> = None;
            let mut chosen_end = c_end;
            let old_min_dur = ch.iter().map(|r| r.dur_div).min().unwrap_or(1);
            let old_parts_len = ch.len();

            for cand_end in candidates {
                let gap = cand_end - c_end;
                if !(1 <= gap && gap <= max_detach_gap) {
                    continue;
                }
                if is_secondary && cand_end != nxt_lim {
                    continue;
                }
                if cand_end < nxt_lim && !is_secondary {
                    let rest_hor = nxt_lim.min(beat_end);
                    let old_r = decompose_rest_span(
                        c_end,
                        rest_hor,
                        beat_divs,
                        Some(ts_m),
                        Some(m_len),
                        m == 0,
                        phase_off,
                    );
                    let new_r = decompose_rest_span(
                        cand_end,
                        rest_hor,
                        beat_divs,
                        Some(ts_m),
                        Some(m_len),
                        m == 0,
                        phase_off,
                    );
                    if new_r.len() >= old_r.len() {
                        continue;
                    }
                }

                let new_parts = decompose_span_for_metre(
                    c_on,
                    cand_end,
                    ts_m,
                    beat_divs,
                    m_len,
                    false,
                    m == 0,
                    phase_off,
                );
                let new_min_dur = new_parts.iter().map(|&(_, pd)| pd).min().unwrap_or(1);
                let clean_simplify = new_parts.len() < old_parts_len
                    || (new_parts.len() == old_parts_len && new_min_dur >= old_min_dur);
                let clean_beat_closure = gap <= 3
                    && cand_end == nxt_lim.min(beat_end)
                    && ((c_on + phase_off) / beat_divs == (cand_end - 1 + phase_off) / beat_divs)
                    && new_min_dur >= 6;
                if clean_simplify || clean_beat_closure {
                    chosen_parts = Some(new_parts);
                    chosen_end = cand_end;
                    break;
                }
            }

            let Some(parts) = chosen_parts else {
                new_recs.extend(ch.iter().cloned());
                continue;
            };

            let chosen_total = chosen_end - c_on;
            let gap_g_start = m_start + c_end;
            let gap_g_end = m_start + chosen_end;
            let gap_under_pedal = !merged_pedals.is_empty()
                && merged_pedals
                    .iter()
                    .any(|&(ps, pe)| ps <= gap_g_start && gap_g_end <= pe);
            let is_staccato = !is_secondary
                && !has_barline_tie_in
                && !has_barline_tie_out
                && parts.len() == 1
                && chosen_total >= 12
                && !gap_under_pedal
                && (orig_total as f64) < 0.55 * (chosen_total as f64);

            let tmpl_segs = &ch[0].notes;
            let n_parts = parts.len();
            for (p_idx, (p_on, p_dur)) in parts.into_iter().enumerate() {
                let t_start = p_idx + 1 < n_parts;
                let part_segs: Vec<MeasureNoteSeg> = tmpl_segs
                    .iter()
                    .map(|s| MeasureNoteSeg {
                        measure: s.measure,
                        onset_div: p_on,
                        global_onset_div: m_start + p_on,
                        dur_div: p_dur,
                        pitch: s.pitch,
                        step: s.step.clone(),
                        alter: s.alter,
                        octave: s.octave,
                        staff: s.staff,
                        voice: s.voice,
                        tie_group_id: s.tie_group_id,
                        tie_start: t_start,
                        tie_stop: if p_idx == 0 { s.tie_stop } else { true },
                        accidental: s.accidental,
                        staccato: is_staccato && p_idx == 0,
                        arpeggiate_dir: s.arpeggiate_dir.clone(),
                        arpeggiate_group_id: s.arpeggiate_group_id,
                    })
                    .collect();
                new_recs.push(ChordRecord {
                    onset_div: p_on,
                    dur_div: p_dur,
                    notes: part_segs,
                });
            }
        }

        records_by_msv.insert((m, staff, voice), new_recs);
    }
}

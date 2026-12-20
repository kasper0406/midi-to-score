//! End-to-end MusicXML 3.1 engraving plan (`EngravingDocument`) unifying layout, interpretation, and notation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::round_ties_even;

use crate::interpretation::clefs::{
    clef_for_bar, clef_segments_from_by_measure, default_staff_clef,
    estimate_clef_segments_from_records, lock_clef_for_bar, overlay_clef_locks,
    ClefEstimationConfig,
};
use crate::interpretation::dynamics::{
    estimate_dynamics_and_wedges, DynamicEvent, DynamicsConfig, WedgeEvent,
};
use crate::interpretation::ottava::{estimate_ottava_spans, ClefSegment, OttavaConfig};
use crate::interpretation::tempo::{
    format_sound_tempo, metronome_beat_unit, resolve_tempo_by_measure_with,
};
use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::bar_positions::GridInput;
use crate::layout::measures::{build_measure_layout, LayoutMetadata, UnfoldedLayout};
use crate::layout::metre::key_for_bar;
use crate::notation::accidentals::{
    assign_measure_accidentals, fix_chord_augmented_unisons_in_records,
};
use crate::notation::beams::compute_beam_levels;
use crate::notation::chord_records::{
    build_reconciled_chord_records, build_reconciled_qnotes_for_layout, ChordRecord, RecordsByMsv,
};
use crate::notation::grace::{
    extract_grace_notes, relocate_grace_notes_inside_held_notes, GraceByMsv, MeasureGraceNote,
};
use crate::notation::secondary_voices::SecondaryPlan;
use crate::notation::split::split_notes_into_measures;
use crate::notation::ties::tidy_micro_rests;
use crate::notation::voice_lanes::xml_voice_number;

use super::arpeggio_reconciliation::{assign_arpeggio_numbers, reconcile_arpeggios_for_osmd};
use super::direction_schedule::{schedule_measure_directions, ScheduledDirection};

/// One folded repeat section with unfolded pass bounds and optional volta brackets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatSectionSpec {
    pub unfolded_pass1: (i32, i32),
    pub unfolded_pass2: (i32, i32),
    pub volta1_unfolded: Option<(i32, i32)>,
    pub volta2_unfolded: Option<(i32, i32)>,
    pub kept_pass: i32,
}

/// Optional pre-resolved folded repeat map.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RepeatMapSpec {
    pub folded: bool,
    pub repeats: Vec<RepeatSectionSpec>,
}

/// Repeat / volta barline decoration attached to the left or right of one visual measure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasureBarline {
    pub location: &'static str, // "left" | "right"
    pub bar_style: Option<&'static str>,
    pub ending: Option<(&'static str, &'static str)>, // (number, type)
    pub repeat_dir: Option<&'static str>,            // "forward" | "backward"
}

/// Metronome + MIDI `<sound tempo=...>` direction placed at measure start on change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TempoMarkingSpec {
    pub beat_unit: &'static str,
    pub dotted: bool,
    pub bpm_int: i32,
    pub sound_tempo: String,
}

/// Complete planned stream for a single `(measure, staff, voice)` voice pass.
#[derive(Debug, Clone)]
pub struct VoiceStreamPlan {
    pub staff: i32,
    pub voice: i32,
    pub xml_voice: i32,
    pub is_secondary_voice: bool,
    pub chord_records: Vec<ChordRecord>,
    pub beams: Vec<Vec<(i32, &'static str)>>,
    pub grace_by_on: BTreeMap<i32, Vec<MeasureGraceNote>>,
    pub dir_events: Vec<ScheduledDirection>,
    pub sec_plan: Option<SecondaryPlan>,
}

/// Complete planned measure ready for streaming into MusicXML 3.1.
#[derive(Debug, Clone)]
pub struct MeasureOutputPlan {
    pub measure_num: i32,
    /// Unfolded measure whose content this printed measure carries (itself when not folded; the
    /// kept pass's measure inside a folded repeat).
    pub source_measure: i32,
    /// Clef in force on staff 1 and staff 2 at the start of this measure (not only changes).
    pub staff_clefs: (String, String),
    pub implicit: bool,
    pub length_div: i32,
    pub time_sig: TimeSignature,
    pub beat_divs: i32,
    pub phase_off: i32,
    pub left_barline: Option<MeasureBarline>,
    pub right_barline: Option<MeasureBarline>,
    pub emit_divisions: bool,
    pub emit_staves: bool,
    pub key: Option<(i32, String)>,
    pub time: Option<TimeSignature>,
    pub clefs: Vec<(i32, String)>,
    pub tempo: Option<TempoMarkingSpec>,
    pub streams: Vec<VoiceStreamPlan>,
}

/// Complete IR document emitted by [`build_engraving_document_with`] and consumed by `musicxml::writer`.
#[derive(Debug, Clone)]
pub struct EngravingDocument {
    pub title: String,
    pub composer: Option<String>,
    pub software: String,
    pub measures: Vec<MeasureOutputPlan>,
    pub arp_number_by_group: BTreeMap<(i32, i32, i32), i32>,
}

/// Full input bundle required to plan an [`EngravingDocument`].
pub struct EngravingInput<'a> {
    pub notes: &'a [QuantizedNote],
    pub arpeggiate_by_index: Option<&'a HashMap<usize, String>>,
    pub arpeggiate_group_by_index: Option<&'a HashMap<usize, i32>>,
    pub pedal_lines: &'a [PedalLine],
    pub key_fifths: i32,
    pub key_mode: &'a str,
    pub title: Option<&'a str>,
    pub composer: Option<&'a str>,
    pub grid: &'a GridInput<'a>,
    pub layout_meta: &'a LayoutMetadata<'a>,
    pub explicit_grid_v2: Option<&'a BeatGridV2>,
    pub key_segments: Option<&'a [(i32, i32, i32, String)]>,
    pub tempo_segments: Option<&'a [(i32, i32, f64)]>,
    pub explicit_clef_segments: Option<BTreeMap<i32, Vec<ClefSegment>>>,
    /// User clef pins per staff in 0-based *unfolded* bars; applied after clef estimation, so only
    /// pinned bars change (and they win over `explicit_clef_segments`).
    pub clef_locks: Option<&'a BTreeMap<i32, Vec<ClefSegment>>>,
    /// Print a new `<key>` when only the mode changes (set when user key locks are present).
    pub mode_aware_key_changes: bool,
    pub note_ottava_probs: Option<&'a HashMap<String, [f64; 3]>>,
    pub ottava_config: Option<&'a OttavaConfig>,
    pub repeat_map: Option<&'a RepeatMapSpec>,
}

/// Split disjoint `(start, end)` intervals at every sorted interior boundary point.
pub fn split_intervals_at_boundaries(
    intervals: &[(i32, i32)],
    boundaries: &[i32],
) -> Vec<(i32, i32)> {
    if intervals.is_empty() || boundaries.is_empty() {
        return intervals.to_vec();
    }
    let mut out = Vec::with_capacity(intervals.len());
    for &(s, e) in intervals {
        let mut cur = s;
        for &b in boundaries {
            if b <= cur {
                continue;
            }
            if b >= e {
                break;
            }
            out.push((cur, b));
            cur = b;
        }
        if cur < e {
            out.push((cur, e));
        }
    }
    out
}

/// Build an [`EngravingDocument`] from score events, grid metadata, and optional repeats/custom timing.
pub fn build_engraving_document(input: &EngravingInput<'_>) -> EngravingDocument {
    build_engraving_document_with(input, None::<fn(f64) -> Option<f64>>)
}

/// Build an [`EngravingDocument`] with an optional custom `beat_to_sec` callback for grid timing.
pub fn build_engraving_document_with<F>(
    input: &EngravingInput<'_>,
    mut custom_beat_to_sec: Option<F>,
) -> EngravingDocument
where
    F: FnMut(f64) -> Option<f64>,
{
    let unfolded_layout = build_measure_layout(
        input.notes,
        input.pedal_lines,
        input.grid,
        input.layout_meta,
    );
    let segs_by_measure = split_notes_into_measures(
        input.notes,
        &unfolded_layout,
        input.arpeggiate_by_index,
        input.arpeggiate_group_by_index,
    );
    let mut unfolded_records_by_msv =
        build_reconciled_chord_records(&segs_by_measure, &unfolded_layout);
    let mut unfolded_grace_by_msv = extract_grace_notes(input.notes, &unfolded_layout);
    let unfolded_first_m = unfolded_layout.first_measure;
    let unfolded_last_m = unfolded_layout.last_measure;
    let total_start_div = unfolded_layout.starts[&unfolded_first_m];
    let total_piece_divs = unfolded_layout.total_divs;

    let is_folded = input
        .repeat_map
        .is_some_and(|rm| rm.folded && !rm.repeats.is_empty());

    let mut blocked_cross_bar = HashSet::new();
    if is_folded {
        if let Some(rm) = input.repeat_map {
            for rep in &rm.repeats {
                blocked_cross_bar.insert(rep.unfolded_pass1.0 - 1);
                blocked_cross_bar.insert(rep.unfolded_pass1.1);
                blocked_cross_bar.insert(rep.unfolded_pass2.0 - 1);
                blocked_cross_bar.insert(rep.unfolded_pass2.1);
                if let Some((vs, ve)) = rep.volta1_unfolded {
                    blocked_cross_bar.insert(vs - 1);
                    blocked_cross_bar.insert(ve);
                }
                if let Some((vs, ve)) = rep.volta2_unfolded {
                    blocked_cross_bar.insert(vs - 1);
                    blocked_cross_bar.insert(ve);
                }
            }
        }
    }

    let div_q = DIVISIONS_PER_QUARTER as f64;
    let mut raw_pedal_divs: Vec<(i32, i32)> = Vec::new();
    for pl in input.pedal_lines {
        let on_d = (round_ties_even(pl.onset_quarter * div_q) as i32)
            .clamp(total_start_div, total_piece_divs);
        let off_d = (round_ties_even(pl.offset_quarter * div_q) as i32)
            .clamp(total_start_div, total_piece_divs);
        if off_d > on_d {
            raw_pedal_divs.push((on_d, off_d));
        }
    }
    raw_pedal_divs.sort();
    let mut merged_pedal_divs: Vec<(i32, i32)> = Vec::new();
    for (on_d, off_d) in raw_pedal_divs {
        if let Some(last) = merged_pedal_divs.last_mut() {
            if on_d <= last.1 {
                last.1 = last.1.max(off_d);
                continue;
            }
        }
        merged_pedal_divs.push((on_d, off_d));
    }

    tidy_micro_rests(
        &mut unfolded_records_by_msv,
        &mut unfolded_grace_by_msv,
        &unfolded_layout,
        &blocked_cross_bar,
        &merged_pedal_divs,
    );

    relocate_grace_notes_inside_held_notes(
        &mut unfolded_records_by_msv,
        &mut unfolded_grace_by_msv,
        &unfolded_layout,
    );

    let explicit_clef_segs = input.explicit_clef_segments.clone().unwrap_or_default();
    let key_segments_opt = input.key_segments.filter(|ks| !ks.is_empty());

    let mut left_barlines: BTreeMap<i32, MeasureBarline> = BTreeMap::new();
    let mut right_barlines: BTreeMap<i32, MeasureBarline> = BTreeMap::new();
    let mut repeat_clef_reset_src: BTreeMap<i32, i32> = BTreeMap::new();

    let layout: UnfoldedLayout;
    let mut records_by_msv: RecordsByMsv;
    let mut grace_by_msv: GraceByMsv;
    let first_m: i32;
    let last_m: i32;
    let mut key_by_measure: BTreeMap<i32, (i32, String)> = BTreeMap::new();
    let tempo_by_measure: BTreeMap<i32, f64>;
    let mut qpb_by_measure: BTreeMap<i32, f64> = BTreeMap::new();
    let mut clef_by_measure: BTreeMap<i32, (String, String)> = BTreeMap::new();
    let mut source_by_measure: BTreeMap<i32, i32> = BTreeMap::new();
    let mut pedal_events_by_measure: BTreeMap<i32, Vec<(i32, String)>> = BTreeMap::new();
    let mut visual_blocked_boundaries: Vec<i32> = Vec::new();
    let eff_clef_segs_for_ottava: BTreeMap<i32, Vec<ClefSegment>>;
    let mut dyn_events_out: Vec<DynamicEvent> = Vec::new();
    let mut wedge_events_out: Vec<WedgeEvent> = Vec::new();

    if !is_folded {
        layout = unfolded_layout.clone();
        records_by_msv = unfolded_records_by_msv;
        grace_by_msv = unfolded_grace_by_msv;
        first_m = unfolded_first_m;
        last_m = unfolded_last_m;

        let auto_clef_segs = if explicit_clef_segs.len() < 2 {
            Some(estimate_clef_segments_from_records(
                &layout,
                &records_by_msv,
                &ClefEstimationConfig::default(),
            ))
        } else {
            None
        };

        let mut resolved_clef_segs: BTreeMap<i32, Vec<ClefSegment>> = BTreeMap::new();
        for staff in [1i32, 2i32] {
            if let Some(segs) = explicit_clef_segs.get(&staff) {
                resolved_clef_segs.insert(staff, segs.clone());
            } else if let Some(ref ac) = auto_clef_segs {
                resolved_clef_segs.insert(staff, ac[&staff].clone());
            } else {
                resolved_clef_segs.insert(
                    staff,
                    vec![ClefSegment {
                        start_bar: 0,
                        end_bar: last_m,
                        clef: default_staff_clef(staff).to_string(),
                    }],
                );
            }
        }
        if let Some(locks) = input.clef_locks {
            for staff in [1i32, 2i32] {
                if let Some(lock_segs) = locks.get(&staff).filter(|l| !l.is_empty()) {
                    let base = resolved_clef_segs.get(&staff).cloned().unwrap_or_default();
                    resolved_clef_segs.insert(staff, overlay_clef_locks(&base, lock_segs));
                }
            }
        }

        let pairs: Vec<(i32, i32)> = (first_m..=last_m).map(|m| (m, m)).collect();
        source_by_measure.extend(pairs.iter().copied());
        tempo_by_measure = resolve_tempo_by_measure_with(
            input.grid,
            input.explicit_grid_v2,
            &unfolded_layout,
            &pairs,
            input.tempo_segments,
            custom_beat_to_sec.as_mut(),
        );
        for m in first_m..=last_m {
            let bar_0 = (m - 1).max(0);
            key_by_measure.insert(
                m,
                key_for_bar(bar_0, input.key_fifths, input.key_mode, key_segments_opt),
            );
            qpb_by_measure.insert(m, layout.tempo_qpb_for(m));
            clef_by_measure.insert(
                m,
                (
                    clef_for_bar(
                        bar_0,
                        default_staff_clef(1),
                        resolved_clef_segs.get(&1).map(|v| v.as_slice()),
                    ),
                    clef_for_bar(
                        bar_0,
                        default_staff_clef(2),
                        resolved_clef_segs.get(&2).map(|v| v.as_slice()),
                    ),
                ),
            );
        }

        fix_chord_augmented_unisons_in_records(
            &mut records_by_msv,
            &key_by_measure,
            Some(&mut grace_by_msv),
        );

        for (on_d, off_d) in merged_pedal_divs {
            let (m_on, rel_on) = layout.div_to_measure_rel(on_d);
            let (m_off, rel_off) = layout.div_to_measure_rel(off_d);
            pedal_events_by_measure
                .entry(m_on)
                .or_default()
                .push((rel_on, "start".to_string()));
            pedal_events_by_measure
                .entry(m_off)
                .or_default()
                .push((rel_off, "stop".to_string()));
        }

        eff_clef_segs_for_ottava = resolved_clef_segs;
        let m_layout = layout.to_measure_layout();
        let (dyns, wedges) =
            estimate_dynamics_and_wedges(input.notes, &m_layout, &DynamicsConfig::default(), None);
        dyn_events_out = dyns;
        wedge_events_out = wedges;
    } else {
        let mut sorted_reps = input
            .repeat_map
            .map(|rm| rm.repeats.clone())
            .unwrap_or_default();
        sorted_reps.sort_by_key(|r| r.unfolded_pass1.0);
        let rep_by_start: BTreeMap<i32, RepeatSectionSpec> = sorted_reps
            .into_iter()
            .map(|r| (r.unfolded_pass1.0, r))
            .collect();

        let mut kept_pairs: Vec<(i32, i32)> = Vec::new();
        let mut unfolded_to_kept_visual: BTreeMap<i32, i32> = BTreeMap::new();
        let mut dropped_unfolded: BTreeSet<i32> = BTreeSet::new();
        let mut boundary_divs_set: BTreeSet<i32> = BTreeSet::new();
        struct VisRepeatSpec {
            body: (i32, i32),
            v1: Option<(i32, i32)>,
            v2: Option<(i32, i32)>,
        }
        let mut repeat_visual_specs: Vec<VisRepeatSpec> = Vec::new();

        if unfolded_first_m == 0 {
            kept_pairs.push((0, 0));
            unfolded_to_kept_visual.insert(0, 0);
        }

        let mut next_vis = 1i32;
        let mut u_m = 1i32;
        while u_m <= unfolded_last_m {
            let Some(rep) = rep_by_start.get(&u_m) else {
                kept_pairs.push((next_vis, u_m));
                unfolded_to_kept_visual.insert(u_m, next_vis);
                next_vis += 1;
                u_m += 1;
                continue;
            };

            let p1 = rep.unfolded_pass1;
            let p2 = rep.unfolded_pass2;
            let v1_rng = rep.volta1_unfolded;
            let v2_rng = rep.volta2_unfolded;

            let (body_src, drop_src) = if rep.kept_pass == 1 {
                (p1, p2)
            } else {
                (p2, p1)
            };
            for dm in drop_src.0..=drop_src.1 {
                dropped_unfolded.insert(dm);
            }

            boundary_divs_set.insert(unfolded_layout.starts[&p1.0]);
            boundary_divs_set.insert(unfolded_layout.ends[&p1.1]);
            boundary_divs_set.insert(unfolded_layout.starts[&p2.0]);
            boundary_divs_set.insert(unfolded_layout.ends[&p2.1]);
            if let Some((vs, ve)) = v1_rng {
                boundary_divs_set.insert(unfolded_layout.starts[&vs]);
                boundary_divs_set.insert(unfolded_layout.ends[&ve]);
            }
            if let Some((vs, ve)) = v2_rng {
                boundary_divs_set.insert(unfolded_layout.starts[&vs]);
                boundary_divs_set.insert(unfolded_layout.ends[&ve]);
            }

            let vis_body_s = next_vis;
            for um_k in body_src.0..=body_src.1 {
                kept_pairs.push((next_vis, um_k));
                unfolded_to_kept_visual.insert(um_k, next_vis);
                next_vis += 1;
            }
            let vis_body_e = next_vis - 1;

            let vis_v1 = v1_rng.map(|(vs, ve)| {
                let s = next_vis;
                for um_k in vs..=ve {
                    kept_pairs.push((next_vis, um_k));
                    unfolded_to_kept_visual.insert(um_k, next_vis);
                    next_vis += 1;
                }
                (s, next_vis - 1)
            });

            let vis_v2 = v2_rng.map(|(vs, ve)| {
                let s = next_vis;
                for um_k in vs..=ve {
                    kept_pairs.push((next_vis, um_k));
                    unfolded_to_kept_visual.insert(um_k, next_vis);
                    next_vis += 1;
                }
                (s, next_vis - 1)
            });

            repeat_visual_specs.push(VisRepeatSpec {
                body: (vis_body_s, vis_body_e),
                v1: vis_v1,
                v2: vis_v2,
            });
            let span_last = v2_rng.map_or(p2.1, |(_, ve)| ve);
            u_m = span_last + 1;
        }

        let mut v_starts = BTreeMap::new();
        let mut v_ends = BTreeMap::new();
        let mut v_time_sigs = BTreeMap::new();
        let mut v_beat_divs = BTreeMap::new();
        let mut v_tempo_qpb = BTreeMap::new();
        let mut v_grid_qpb = BTreeMap::new();
        let mut v_cur = 0i32;

        for &(v_m, um_k) in &kept_pairs {
            let m_len = unfolded_layout.length(um_k);
            v_starts.insert(v_m, v_cur);
            v_ends.insert(v_m, v_cur + m_len);
            v_time_sigs.insert(v_m, unfolded_layout.time_sigs[&um_k]);
            v_beat_divs.insert(v_m, unfolded_layout.beat_divs_for(um_k));
            v_tempo_qpb.insert(v_m, unfolded_layout.tempo_qpb_for(um_k));
            v_grid_qpb.insert(v_m, unfolded_layout.grid_qpb_for(um_k));
            v_cur += m_len;
        }

        first_m = kept_pairs[0].0;
        last_m = kept_pairs.last().unwrap().0;
        source_by_measure.extend(kept_pairs.iter().copied());
        layout = UnfoldedLayout {
            first_measure: first_m,
            last_measure: last_m,
            starts: v_starts,
            ends: v_ends,
            time_sigs: v_time_sigs,
            total_divs: v_cur,
            beat_divs: v_beat_divs,
            tempo_qpb: v_tempo_qpb,
            grid_qpb: v_grid_qpb,
            pickup_phase_div: unfolded_layout.pickup_phase_div,
        };

        for spec in &repeat_visual_specs {
            left_barlines.insert(
                spec.body.0,
                MeasureBarline {
                    location: "left",
                    bar_style: Some("heavy-light"),
                    ending: None,
                    repeat_dir: Some("forward"),
                },
            );
            match spec.v1 {
                None => {
                    right_barlines.insert(
                        spec.body.1,
                        MeasureBarline {
                            location: "right",
                            bar_style: Some("light-heavy"),
                            ending: None,
                            repeat_dir: Some("backward"),
                        },
                    );
                    repeat_clef_reset_src.insert(spec.body.0, spec.body.1);
                }
                Some(v1) => {
                    left_barlines.insert(
                        v1.0,
                        MeasureBarline {
                            location: "left",
                            bar_style: None,
                            ending: Some(("1", "start")),
                            repeat_dir: None,
                        },
                    );
                    right_barlines.insert(
                        v1.1,
                        MeasureBarline {
                            location: "right",
                            bar_style: Some("light-heavy"),
                            ending: Some(("1", "stop")),
                            repeat_dir: Some("backward"),
                        },
                    );
                    repeat_clef_reset_src.insert(spec.body.0, v1.1);
                    if let Some(v2) = spec.v2 {
                        left_barlines.insert(
                            v2.0,
                            MeasureBarline {
                                location: "left",
                                bar_style: None,
                                ending: Some(("2", "start")),
                                repeat_dir: None,
                            },
                        );
                        if v2.1 == last_m {
                            right_barlines.insert(
                                v2.1,
                                MeasureBarline {
                                    location: "right",
                                    bar_style: Some("light-heavy"),
                                    ending: Some(("2", "stop")),
                                    repeat_dir: None,
                                },
                            );
                        } else {
                            right_barlines.insert(
                                v2.1,
                                MeasureBarline {
                                    location: "right",
                                    bar_style: None,
                                    ending: Some(("2", "discontinue")),
                                    repeat_dir: None,
                                },
                            );
                        }
                        repeat_clef_reset_src.insert(v2.0, spec.body.1);
                    }
                }
            }
        }

        records_by_msv = BTreeMap::new();
        grace_by_msv = BTreeMap::new();
        let mut prev_u_for_v: BTreeMap<i32, Option<i32>> = BTreeMap::new();
        let mut next_u_for_v: BTreeMap<i32, Option<i32>> = BTreeMap::new();
        for (idx_p, &(v_m, _um_k)) in kept_pairs.iter().enumerate() {
            prev_u_for_v.insert(
                v_m,
                if idx_p > 0 {
                    Some(kept_pairs[idx_p - 1].1)
                } else {
                    None
                },
            );
            next_u_for_v.insert(
                v_m,
                if idx_p + 1 < kept_pairs.len() {
                    Some(kept_pairs[idx_p + 1].1)
                } else {
                    None
                },
            );
        }

        for ((um_k, st_k, vo_k), mut recs) in unfolded_records_by_msv {
            let Some(&v_m) = unfolded_to_kept_visual.get(&um_k) else {
                continue;
            };
            let m_len = layout.length(v_m);
            let seam_before = prev_u_for_v[&v_m].is_none_or(|p| p != um_k - 1);
            let seam_after = next_u_for_v[&v_m].is_none_or(|n| n != um_k + 1);
            if seam_before || seam_after {
                for rec in &mut recs {
                    if seam_before && rec.onset_div == 0 {
                        for seg in &mut rec.notes {
                            if seg.tie_stop {
                                seg.tie_stop = false;
                                seg.arpeggiate_dir = None;
                                seg.arpeggiate_group_id = None;
                            }
                        }
                    }
                    if seam_after && rec.onset_div + rec.dur_div == m_len {
                        for seg in &mut rec.notes {
                            seg.tie_start = false;
                        }
                    }
                }
            }
            records_by_msv.insert((v_m, st_k, vo_k), recs);
        }

        for ((um_k, st_k, vo_k), gmap) in unfolded_grace_by_msv {
            if let Some(&v_m) = unfolded_to_kept_visual.get(&um_k) {
                grace_by_msv.insert((v_m, st_k, vo_k), gmap);
            }
        }

        let auto_clef_segs = if explicit_clef_segs.len() < 2 {
            Some(estimate_clef_segments_from_records(
                &layout,
                &records_by_msv,
                &ClefEstimationConfig::default(),
            ))
        } else {
            None
        };

        tempo_by_measure = resolve_tempo_by_measure_with(
            input.grid,
            input.explicit_grid_v2,
            &unfolded_layout,
            &kept_pairs,
            input.tempo_segments,
            custom_beat_to_sec.as_mut(),
        );
        for &(v_m, um_k) in &kept_pairs {
            let u_bar_0 = (um_k - 1).max(0);
            let v_bar_0 = (v_m - 1).max(0);
            key_by_measure.insert(
                v_m,
                key_for_bar(u_bar_0, input.key_fifths, input.key_mode, key_segments_opt),
            );
            qpb_by_measure.insert(v_m, layout.tempo_qpb_for(v_m));
            let mut c_pair = [String::new(), String::new()];
            for staff in [1i32, 2i32] {
                let s_idx = (staff - 1) as usize;
                if let Some(segs) = explicit_clef_segs.get(&staff) {
                    c_pair[s_idx] =
                        clef_for_bar(u_bar_0, default_staff_clef(staff), Some(segs));
                } else if let Some(ref ac) = auto_clef_segs {
                    c_pair[s_idx] =
                        clef_for_bar(v_bar_0, default_staff_clef(staff), ac.get(&staff).map(|v| v.as_slice()));
                } else {
                    c_pair[s_idx] = default_staff_clef(staff).to_string();
                }
                // User pins are keyed by the unfolded bar a printed measure came from.
                if let Some(c) = lock_clef_for_bar(
                    input
                        .clef_locks
                        .and_then(|l| l.get(&staff))
                        .map(|v| v.as_slice()),
                    u_bar_0,
                ) {
                    c_pair[s_idx] = c.to_string();
                }
            }
            clef_by_measure.insert(v_m, (c_pair[0].clone(), c_pair[1].clone()));
        }

        fix_chord_augmented_unisons_in_records(
            &mut records_by_msv,
            &key_by_measure,
            Some(&mut grace_by_msv),
        );

        let sorted_boundaries: Vec<i32> = boundary_divs_set
            .into_iter()
            .filter(|&b| 0 < b && b < total_piece_divs)
            .collect();
        let clipped_pedals = split_intervals_at_boundaries(&merged_pedal_divs, &sorted_boundaries);
        for (s_on, s_off) in clipped_pedals {
            if s_off <= s_on {
                continue;
            }
            let (um_on, rel_on) = unfolded_layout.div_to_measure_rel(s_on);
            if dropped_unfolded.contains(&um_on) {
                continue;
            }
            let (um_off, rel_off_m1) = unfolded_layout.div_to_measure_rel(s_off - 1);
            if dropped_unfolded.contains(&um_off) {
                continue;
            }
            let (Some(&v_on), Some(&v_off)) = (
                unfolded_to_kept_visual.get(&um_on),
                unfolded_to_kept_visual.get(&um_off),
            ) else {
                continue;
            };
            pedal_events_by_measure
                .entry(v_on)
                .or_default()
                .push((rel_on, "start".to_string()));
            pedal_events_by_measure
                .entry(v_off)
                .or_default()
                .push((rel_off_m1 + 1, "stop".to_string()));
        }

        let mut vis_b_set = BTreeSet::new();
        for &v_m in left_barlines.keys() {
            if layout.starts[&v_m] > layout.starts[&first_m] {
                vis_b_set.insert(layout.starts[&v_m]);
            }
        }
        for &v_m in right_barlines.keys() {
            if layout.ends[&v_m] < layout.total_divs {
                vis_b_set.insert(layout.ends[&v_m]);
            }
        }
        for &(v_m, um_k) in &kept_pairs {
            if prev_u_for_v.get(&v_m).and_then(|x| *x).is_some_and(|pu| pu != um_k - 1) {
                vis_b_set.insert(layout.starts[&v_m]);
            }
        }
        visual_blocked_boundaries = vis_b_set.into_iter().collect();
        eff_clef_segs_for_ottava =
            clef_segments_from_by_measure(&clef_by_measure, first_m, last_m);

        let u_m_layout = unfolded_layout.to_measure_layout();
        let (unf_dyns, unf_wedges) = estimate_dynamics_and_wedges(
            input.notes,
            &u_m_layout,
            &DynamicsConfig::default(),
            Some(&sorted_boundaries),
        );

        let mut unf_dyn_by_m: BTreeMap<i32, Vec<&DynamicEvent>> = BTreeMap::new();
        for de in &unf_dyns {
            unf_dyn_by_m.entry(de.measure).or_default().push(de);
        }
        let mut unf_entry_marking: BTreeMap<i32, Option<String>> = BTreeMap::new();
        let mut unf_exit_marking: BTreeMap<i32, Option<String>> = BTreeMap::new();
        let mut cur_mk: Option<String> = None;
        for um in unfolded_first_m..=unfolded_last_m {
            unf_entry_marking.insert(um, cur_mk.clone());
            if let Some(evs) = unf_dyn_by_m.get_mut(&um) {
                evs.sort_by_key(|x| x.onset_div);
                for de in evs.iter() {
                    cur_mk = Some(de.marking.clone());
                }
            }
            unf_exit_marking.insert(um, cur_mk.clone());
        }

        let kept_u_by_v: BTreeMap<i32, i32> = kept_pairs.iter().copied().collect();
        for de in &unf_dyns {
            if let Some(&v_m) = unfolded_to_kept_visual.get(&de.measure) {
                dyn_events_out.push(DynamicEvent {
                    measure: v_m,
                    onset_div: de.onset_div,
                    staff: de.staff,
                    marking: de.marking.clone(),
                });
            }
        }

        let mut kept_dyn_by_vm: BTreeMap<i32, Vec<DynamicEvent>> = BTreeMap::new();
        for de in &dyn_events_out {
            kept_dyn_by_vm.entry(de.measure).or_default().push(de.clone());
        }
        let mut vis_active_marking: Option<String> = None;
        for &(v_m, um_k) in &kept_pairs {
            let prev_u = prev_u_for_v.get(&v_m).and_then(|x| *x);
            let seam_before = (prev_u.is_none() && um_k > unfolded_first_m)
                || prev_u.is_some_and(|p| p != um_k - 1);
            let reset_src = repeat_clef_reset_src.get(&v_m).copied();

            let mut m_evs = kept_dyn_by_vm.remove(&v_m).unwrap_or_default();
            m_evs.sort_by_key(|d| d.onset_div);
            let has_start_dyn = m_evs.iter().any(|d| d.onset_div == 0);
            let desired_entry = unf_entry_marking.get(&um_k).and_then(|x| x.as_ref());

            let mut need_restate = false;
            if !has_start_dyn {
                if let Some(des) = desired_entry {
                    if seam_before && vis_active_marking.as_ref() != Some(des) {
                        need_restate = true;
                    } else if let Some(rs) = reset_src {
                        if let Some(&u_src) = kept_u_by_v.get(&rs) {
                            if let Some(Some(mk_exit)) = unf_exit_marking.get(&u_src) {
                                if des != mk_exit {
                                    need_restate = true;
                                }
                            }
                        }
                    }
                }
            }
            if need_restate {
                if let Some(des) = desired_entry {
                    let ev_restate = DynamicEvent {
                        measure: v_m,
                        onset_div: 0,
                        staff: 1,
                        marking: des.clone(),
                    };
                    dyn_events_out.push(ev_restate.clone());
                    m_evs.insert(0, ev_restate);
                }
            }
            for de in m_evs {
                vis_active_marking = Some(de.marking);
            }
        }

        for w in &unf_wedges {
            let (Some(&v_sm), Some(&v_em)) = (
                unfolded_to_kept_visual.get(&w.start_measure),
                unfolded_to_kept_visual.get(&w.end_measure),
            ) else {
                continue;
            };
            if v_sm > v_em {
                continue;
            }
            let contiguous = (v_sm..v_em).all(|vk| {
                kept_u_by_v.get(&(vk + 1)).copied()
                    == Some(kept_u_by_v.get(&vk).copied().unwrap_or(-999) + 1)
            });
            if contiguous {
                wedge_events_out.push(WedgeEvent {
                    start_measure: v_sm,
                    start_div: w.start_div,
                    end_measure: v_em,
                    end_div: w.end_div,
                    kind: w.kind.clone(),
                });
            }
        }
    }

    let source_notes_opt = input.note_ottava_probs.filter(|m| !m.is_empty()).map(|_| input.notes);
    let rec_qnotes = build_reconciled_qnotes_for_layout(
        &records_by_msv,
        &grace_by_msv,
        &layout,
        &visual_blocked_boundaries,
        source_notes_opt,
    );
    let v_m_layout = layout.to_measure_layout();
    let default_ottava_cfg = OttavaConfig::default();
    let ottava_cfg = input.ottava_config.unwrap_or(&default_ottava_cfg);
    let ottava_spans_out = estimate_ottava_spans(
        &rec_qnotes,
        Some(&eff_clef_segs_for_ottava),
        &v_m_layout,
        Some(&visual_blocked_boundaries),
        input.note_ottava_probs,
        ottava_cfg,
    );

    assign_measure_accidentals(
        &mut records_by_msv,
        &layout,
        &key_by_measure,
        Some(&mut grace_by_msv),
        Some(&ottava_spans_out),
    );

    let arpeggio_text_events = reconcile_arpeggios_for_osmd(&mut records_by_msv);

    let schedule = schedule_measure_directions(
        first_m,
        last_m,
        &layout,
        &records_by_msv,
        &grace_by_msv,
        &pedal_events_by_measure,
        &dyn_events_out,
        &wedge_events_out,
        &ottava_spans_out,
        &arpeggio_text_events,
    );
    let mut sec_plan_by_msv = schedule.sec_plan_by_msv;
    let mut dir_events_by_msv = schedule.dir_events_by_msv;

    let arp_number_by_group = assign_arpeggio_numbers(&records_by_msv);

    let mut measures = Vec::with_capacity((last_m - first_m + 1).max(0) as usize);
    let mut prev_ts: Option<TimeSignature> = None;
    let mut prev_kf: Option<i32> = None;
    let mut prev_km: Option<String> = None;
    let mut prev_tempo_sig: Option<(String, bool, i32, String)> = None;
    let mut prev_clefs: Option<(String, String)> = None;

    for m in first_m..=last_m {
        let m_len = layout.length(m);
        let ts_m = layout.time_sigs[&m];
        let qpb_m = qpb_by_measure[&m];
        let (ref kf_m, ref km_m) = key_by_measure[&m];
        let (ref c1_m, ref c2_m) = clef_by_measure[&m];

        let raw_tempo_m = tempo_by_measure[&m].clamp(5.0, 1200.0);
        let bpm_int = round_ties_even(raw_tempo_m) as i32;
        let (beat_unit, dotted) = metronome_beat_unit(ts_m, Some(qpb_m));
        let sound_tempo = format_sound_tempo(raw_tempo_m, qpb_m);
        let tempo_sig = (beat_unit.to_string(), dotted, bpm_int, sound_tempo.clone());

        let beat_divs = layout.beat_divs_for(m);
        let phase_off = layout.phase_offset_for(m);
        let ts_len = (round_ties_even(ts_m.quarters_per_bar() * div_q) as i32).max(1);
        let implicit = m == 0 || m_len != ts_len;

        let (emit_divisions, emit_staves, key_attr, time_attr, clefs_attr, tempo_attr) =
            if m == first_m {
                (
                    true,
                    true,
                    Some((*kf_m, km_m.clone())),
                    Some(ts_m),
                    vec![(1, c1_m.clone()), (2, c2_m.clone())],
                    Some(TempoMarkingSpec {
                        beat_unit,
                        dotted,
                        bpm_int,
                        sound_tempo,
                    }),
                )
            } else {
                // Historically only `fifths` triggered a new <key>. With user key locks present a
                // mode-only change (e.g. -2 major -> -2 minor) must print one too; the mode-aware
                // comparison is gated so default output stays byte-identical.
                let key_changed = prev_kf.is_some_and(|pk| *kf_m != pk)
                    || (input.mode_aware_key_changes
                        && prev_km.as_deref().is_some_and(|pm| pm != km_m.as_str()));
                let ts_changed = prev_ts.is_some_and(|pts| {
                    (ts_m.numerator, ts_m.denominator) != (pts.numerator, pts.denominator)
                });
                let reset_clefs = repeat_clef_reset_src
                    .get(&m)
                    .and_then(|rs| clef_by_measure.get(rs));
                let mut changed_clefs = Vec::new();
                if prev_clefs.as_ref().is_some_and(|pc| c1_m != &pc.0)
                    || reset_clefs.is_some_and(|rc| c1_m != &rc.0)
                {
                    changed_clefs.push((1, c1_m.clone()));
                }
                if prev_clefs.as_ref().is_some_and(|pc| c2_m != &pc.1)
                    || reset_clefs.is_some_and(|rc| c2_m != &rc.1)
                {
                    changed_clefs.push((2, c2_m.clone()));
                }
                let tempo_changed = prev_tempo_sig
                    .as_ref()
                    .is_some_and(|pt| *pt != tempo_sig);
                (
                    false,
                    false,
                    if key_changed {
                        Some((*kf_m, km_m.clone()))
                    } else {
                        None
                    },
                    if ts_changed { Some(ts_m) } else { None },
                    changed_clefs,
                    if tempo_changed {
                        Some(TempoMarkingSpec {
                            beat_unit,
                            dotted,
                            bpm_int,
                            sound_tempo,
                        })
                    } else {
                        None
                    },
                )
            };

        prev_ts = Some(ts_m);
        prev_kf = Some(*kf_m);
        prev_km = Some(km_m.clone());
        prev_tempo_sig = Some(tempo_sig);
        prev_clefs = Some((c1_m.clone(), c2_m.clone()));

        let sv_order = &schedule.sv_order_by_m[&m];
        let mut streams = Vec::with_capacity(sv_order.len());
        for &(staff, voice) in sv_order {
            let xml_voice = xml_voice_number(staff, voice);
            let chord_records = records_by_msv.remove(&(m, staff, voice)).unwrap_or_default();
            let grace_by_on = grace_by_msv.remove(&(m, staff, voice)).unwrap_or_default();
            let mut dir_events = dir_events_by_msv.remove(&(m, staff, voice)).unwrap_or_default();
            dir_events.sort_by_key(|ev| (ev.ev_div, ev.rank));
            let beams = compute_beam_levels(&chord_records, beat_divs, phase_off);
            let is_secondary_voice = voice > 1;
            let sec_plan = if is_secondary_voice {
                sec_plan_by_msv.remove(&(m, staff, voice))
            } else {
                None
            };
            streams.push(VoiceStreamPlan {
                staff,
                voice,
                xml_voice,
                is_secondary_voice,
                chord_records,
                beams,
                grace_by_on,
                dir_events,
                sec_plan,
            });
        }

        measures.push(MeasureOutputPlan {
            measure_num: m,
            source_measure: source_by_measure.get(&m).copied().unwrap_or(m),
            staff_clefs: (c1_m.clone(), c2_m.clone()),
            implicit,
            length_div: m_len,
            time_sig: ts_m,
            beat_divs,
            phase_off,
            left_barline: left_barlines.remove(&m),
            right_barline: right_barlines.remove(&m),
            emit_divisions,
            emit_staves,
            key: key_attr,
            time: time_attr,
            clefs: clefs_attr,
            tempo: tempo_attr,
            streams,
        });
    }

    let title = input
        .title
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled Transcription")
        .to_string();
    let composer = input
        .composer
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    EngravingDocument {
        title,
        composer,
        software: "audio-to-midi symbolic scorer".to_string(),
        measures,
        arp_number_by_group,
    }
}

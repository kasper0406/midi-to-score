//! Grace-note extraction, chronological clustering, and relocation out of held-note interiors.

use std::collections::BTreeMap;

use score_domain::events::QuantizedNote;
use score_domain::numeric::{cmp_f64_numpy, round_ties_even};

use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::UnfoldedLayout;

use super::accidentals::resolve_note_spelling;
use super::chord_records::ChordRecord;

/// A single grace note scheduled at a metrical onset inside a measure/staff/voice.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasureGraceNote {
    pub measure: i32,
    pub onset_div: i32,
    pub global_onset_div: i32,
    pub onset_sec: f64,
    pub pitch: i32,
    pub step: String,
    pub alter: i32,
    pub octave: i32,
    pub staff: i32,
    pub voice: i32,
    pub order_idx: usize,
    pub accidental: Option<&'static str>,
}

pub type GraceByMsv = BTreeMap<(i32, i32, i32), BTreeMap<i32, Vec<MeasureGraceNote>>>;

/// Extract `is_grace=true` notes indexed by `(measure, staff, voice) -> onset_div -> Vec<MeasureGraceNote>`.
pub fn extract_grace_notes(notes: &[QuantizedNote], layout: &UnfoldedLayout) -> GraceByMsv {
    let div_q = DIVISIONS_PER_QUARTER as f64;
    let mut grace_by_msv: GraceByMsv = BTreeMap::new();
    for (order_idx, nt) in notes.iter().enumerate() {
        if !nt.is_grace {
            continue;
        }
        let (step, alter, octave) = resolve_note_spelling(nt.pitch, &nt.step, nt.alter, nt.octave);
        let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
        let (m, rel_on) = layout.div_to_measure_rel(on_d);
        let staff = nt.staff;
        let voice = nt.voice.max(1);
        grace_by_msv
            .entry((m, staff, voice))
            .or_default()
            .entry(rel_on)
            .or_default()
            .push(MeasureGraceNote {
                measure: m,
                onset_div: rel_on,
                global_onset_div: on_d,
                onset_sec: nt.onset_sec,
                pitch: nt.pitch,
                step,
                alter,
                octave,
                staff,
                voice,
                order_idx,
                accidental: None,
            });
    }
    grace_by_msv
}

/// Group grace notes at one metrical onset into chronological clusters (simultaneous chords vs runs),
/// returning clusters of indices into `grace_notes`.
pub fn cluster_grace_note_indices(grace_notes: &[MeasureGraceNote]) -> Vec<Vec<usize>> {
    let mut ordered: Vec<usize> = (0..grace_notes.len()).collect();
    ordered.sort_by(|&a, &b| {
        cmp_f64_numpy(grace_notes[a].onset_sec, grace_notes[b].onset_sec)
            .then_with(|| grace_notes[a].order_idx.cmp(&grace_notes[b].order_idx))
            .then_with(|| grace_notes[a].pitch.cmp(&grace_notes[b].pitch))
    });

    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for idx in ordered {
        let g = &grace_notes[idx];
        let can_join = clusters.last().is_some_and(|cur| {
            (g.onset_sec - grace_notes[cur[0]].onset_sec).abs() <= 0.030
                && cur.iter().all(|&k| grace_notes[k].pitch != g.pitch)
        });
        if can_join {
            clusters.last_mut().unwrap().push(idx);
        } else {
            clusters.push(vec![idx]);
        }
    }
    for cl in &mut clusters {
        cl.sort_by_key(|&idx| grace_notes[idx].pitch);
    }
    clusters
}

/// Group grace notes at one metrical onset into chronological cloned clusters.
pub fn cluster_grace_notes(grace_notes: &[MeasureGraceNote]) -> Vec<Vec<MeasureGraceNote>> {
    cluster_grace_note_indices(grace_notes)
        .into_iter()
        .map(|cl| cl.into_iter().map(|idx| grace_notes[idx].clone()).collect())
        .collect()
}

/// Move grace notes lying strictly inside a same-voice held note to a free voice lane so onset is exact.
pub fn relocate_grace_notes_inside_held_notes(
    records_by_msv: &BTreeMap<(i32, i32, i32), Vec<ChordRecord>>,
    grace_by_msv: &mut GraceByMsv,
    layout: &UnfoldedLayout,
) {
    let spans_onset = |recs: &[ChordRecord], g_on: i32| -> bool {
        recs.iter()
            .any(|rec| rec.onset_div < g_on && g_on < rec.onset_div + rec.dur_div)
    };

    let keys: Vec<(i32, i32, i32)> = grace_by_msv.keys().copied().collect();
    for (m, staff, voice) in keys {
        if !(layout.first_measure <= m && m <= layout.last_measure) {
            continue;
        }
        let Some(own_recs) = records_by_msv.get(&(m, staff, voice)) else {
            continue;
        };
        if own_recs.is_empty() {
            continue;
        }
        let g_ons: Vec<i32> = grace_by_msv
            .get(&(m, staff, voice))
            .map(|gm| gm.keys().copied().collect())
            .unwrap_or_default();
        for g_on in g_ons {
            if !spans_onset(own_recs, g_on) {
                continue;
            }
            let mut cand_v = 1i32;
            while cand_v == voice
                || records_by_msv
                    .get(&(m, staff, cand_v))
                    .is_some_and(|r| spans_onset(r, g_on))
            {
                cand_v += 1;
            }
            if let Some(mut moved) = grace_by_msv
                .get_mut(&(m, staff, voice))
                .and_then(|gm| gm.remove(&g_on))
            {
                for g in &mut moved {
                    g.voice = cand_v;
                }
                grace_by_msv
                    .entry((m, staff, cand_v))
                    .or_default()
                    .entry(g_on)
                    .or_default()
                    .extend(moved);
            }
        }
        if grace_by_msv
            .get(&(m, staff, voice))
            .is_some_and(|gm| gm.is_empty())
        {
            grace_by_msv.remove(&(m, staff, voice));
        }
    }
}

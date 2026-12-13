//! Splitting quantized notes across measure barlines and metrical beat boundaries.

use std::collections::{BTreeMap, HashMap};

use score_domain::events::QuantizedNote;
use score_domain::numeric::round_ties_even;

use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::UnfoldedLayout;

use super::accidentals::resolve_note_spelling;
use super::rests::decompose_span_for_metre;
use super::voice_lanes::resolve_same_onset_voice_lanes;

/// A single measure-aligned note segment tied back to an input `QuantizedNote` (`tie_group_id`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasureNoteSeg {
    pub measure: i32,
    pub onset_div: i32,
    pub global_onset_div: i32,
    pub dur_div: i32,
    pub pitch: i32,
    pub step: String,
    pub alter: i32,
    pub octave: i32,
    pub staff: i32,
    pub voice: i32,
    pub tie_group_id: i32,
    pub tie_start: bool,
    pub tie_stop: bool,
    pub accidental: Option<&'static str>,
    pub staccato: bool,
    pub arpeggiate_dir: Option<String>,
    pub arpeggiate_group_id: Option<i32>,
}

/// Split all non-grace quantized notes into measure-aligned segments, tagging each with `tie_group_id`.
pub fn split_notes_into_measures(
    notes: &[QuantizedNote],
    layout: &UnfoldedLayout,
    arpeggiate_by_index: Option<&HashMap<usize, String>>,
    arpeggiate_group_by_index: Option<&HashMap<usize, i32>>,
) -> BTreeMap<i32, Vec<MeasureNoteSeg>> {
    let mut segs_by_measure: BTreeMap<i32, Vec<MeasureNoteSeg>> = BTreeMap::new();
    if notes.is_empty() {
        return segs_by_measure;
    }

    let eff_voices = resolve_same_onset_voice_lanes(notes);
    let div_q = DIVISIONS_PER_QUARTER as f64;

    for (group_id, nt) in notes.iter().enumerate() {
        if nt.is_grace {
            continue;
        }
        let (step, alter, octave) = resolve_note_spelling(nt.pitch, &nt.step, nt.alter, nt.octave);
        let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
        let dur_d = (round_ties_even(nt.duration_quarter * div_q) as i32).max(1);
        let end_d = on_d + dur_d;
        let v_lane = eff_voices[group_id];
        let arp_dir = arpeggiate_by_index.and_then(|m| m.get(&group_id).cloned());
        let arp_gid = arpeggiate_group_by_index.and_then(|m| m.get(&group_id).copied());

        let mut cur_d = on_d;
        let mut is_first_seg = true;
        while cur_d < end_d {
            let (m, _) = layout.div_to_measure_rel(cur_d);
            let (m_start, m_end) = layout.bounds(m);
            if cur_d < m_start {
                cur_d = m_start;
            }
            let seg_end = end_d.min(m_end);
            if seg_end <= cur_d {
                break;
            }
            let ts_m = layout.time_sigs[&m];
            let b_divs = layout.beat_divs_for(m);
            let m_len = m_end - m_start;
            let parts = decompose_span_for_metre(
                cur_d - m_start,
                seg_end - m_start,
                ts_m,
                b_divs,
                m_len,
                false,
                m == 0,
                layout.phase_offset_for(m),
            );
            for (p_on, pdur) in parts {
                segs_by_measure.entry(m).or_default().push(MeasureNoteSeg {
                    measure: m,
                    onset_div: p_on,
                    global_onset_div: m_start + p_on,
                    dur_div: pdur,
                    pitch: nt.pitch,
                    step: step.clone(),
                    alter,
                    octave,
                    staff: nt.staff,
                    voice: v_lane,
                    tie_group_id: group_id as i32,
                    tie_start: false,
                    tie_stop: false,
                    accidental: None,
                    staccato: false,
                    arpeggiate_dir: if is_first_seg { arp_dir.clone() } else { None },
                    arpeggiate_group_id: if is_first_seg { arp_gid } else { None },
                });
                is_first_seg = false;
            }
            cur_d = seg_end;
        }
    }

    segs_by_measure
}

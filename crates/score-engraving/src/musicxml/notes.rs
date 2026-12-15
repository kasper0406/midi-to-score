//! MusicXML 3.1 `<note>` (pitched/rest/grace), `<forward>`, and beat-aligned rest emission.

use std::collections::BTreeSet;
use std::io;

use score_domain::events::TimeSignature;

use crate::notation::beams::beam_depth_for_sym_type;
use crate::notation::grace::{cluster_grace_notes, MeasureGraceNote};
use crate::notation::rests::{decompose_rest_span, div_to_symbol_or_default};
use crate::notation::tuplets::compute_tuplet_brackets;
use crate::planning::{DirectionPayload, ScheduledDirection};

use super::directions::emit_direction;
use super::writer::{WrittenNote, XmlWriter};

#[allow(clippy::too_many_arguments)]
fn append_grace_note_element(
    w: &mut XmlWriter,
    staff: i32,
    xml_voice: i32,
    g: &MeasureGraceNote,
    sym_type: &str,
    slash: bool,
    is_chord: bool,
    beam_state: Option<&str>,
) -> io::Result<()> {
    if w.note_logging() {
        w.note_log_push(WrittenNote {
            measure_index: 0,
            measure_number: 0,
            staff,
            voice: xml_voice,
            onset_div: g.onset_div,
            duration_div: 0,
            pitch: g.pitch,
            step: g.step.clone(),
            alter: g.alter,
            octave: g.octave,
            grace: true,
            chord: is_chord,
            tie_start: false,
            tie_stop: false,
            source_index: Some(g.order_idx),
        });
    }
    let alt_s = g.alter.to_string();
    let oct_s = g.octave.to_string();
    let voice_s = xml_voice.to_string();
    let staff_s = staff.to_string();

    w.start_tag("note", &[])?;
    if slash {
        w.empty_tag("grace", &[("slash", "yes")])?;
    } else {
        w.empty_tag("grace", &[])?;
    }
    if is_chord {
        w.empty_tag("chord", &[])?;
    }
    w.start_tag("pitch", &[])?;
    w.text_tag("step", &g.step)?;
    if g.alter != 0 {
        w.text_tag("alter", &alt_s)?;
    }
    w.text_tag("octave", &oct_s)?;
    w.end_tag("pitch")?;
    w.text_tag("voice", &voice_s)?;
    w.text_tag("type", sym_type)?;
    if let Some(acc) = g.accidental {
        w.text_tag("accidental", acc)?;
    }
    w.text_tag("staff", &staff_s)?;
    if let Some(bs) = beam_state {
        let depth = beam_depth_for_sym_type(sym_type);
        for b_num in 1..=depth {
            let b_num_s = b_num.to_string();
            w.text_tag_attrs("beam", bs, &[("number", b_num_s.as_str())])?;
        }
    }
    w.end_tag("note")
}

/// Emit all grace notes at one metrical onset without advancing cursor.
pub fn emit_grace_at_onset(
    w: &mut XmlWriter,
    grace_notes: &[MeasureGraceNote],
    staff: i32,
    xml_voice: i32,
) -> io::Result<()> {
    let clusters = cluster_grace_notes(grace_notes);
    let n_ev = clusters.len();
    let sym_type = if n_ev == 1 { "eighth" } else { "16th" };
    let slash = n_ev == 1;
    for (ev_idx, cl) in clusters.iter().enumerate() {
        let beam_st = if n_ev == 1 {
            None
        } else if ev_idx == 0 {
            Some("begin")
        } else if ev_idx == n_ev - 1 {
            Some("end")
        } else {
            Some("continue")
        };
        for (c_idx, g) in cl.iter().enumerate() {
            append_grace_note_element(
                w,
                staff,
                xml_voice,
                g,
                sym_type,
                slash,
                c_idx > 0,
                if c_idx == 0 { beam_st } else { None },
            )?;
        }
    }
    Ok(())
}

/// Arguments for [`append_note_element`].
pub struct NoteElementArgs<'a> {
    pub is_rest: bool,
    pub dur_div: i32,
    pub staff: i32,
    pub xml_voice: i32,
    pub step: &'a str,
    pub alter: i32,
    pub octave: i32,
    pub is_chord: bool,
    pub tie_start: bool,
    pub tie_stop: bool,
    pub accidental: Option<&'a str>,
    pub beam_states: Option<&'a [(i32, &'static str)]>,
    pub tuplet_start: bool,
    pub tuplet_stop: bool,
    pub staccato: bool,
    pub arpeggiate_dir: Option<&'a str>,
    pub arpeggiate_number: Option<i32>,
    pub print_object: bool,
    /// Onset within the measure (only used for the optional note log; not written).
    pub onset_div: i32,
    /// Sounding MIDI pitch (only used for the optional note log; not written).
    pub pitch: i32,
    /// Index of the source note in the engraved note slice (note log only; not written).
    pub source_index: Option<usize>,
}

/// Emit a MusicXML 3.1 DTD-compliant `<note>` (pitched or `<rest />`).
pub fn append_note_element(w: &mut XmlWriter, a: &NoteElementArgs<'_>) -> io::Result<()> {
    if !a.is_rest && w.note_logging() {
        w.note_log_push(WrittenNote {
            measure_index: 0,
            measure_number: 0,
            staff: a.staff,
            voice: a.xml_voice,
            onset_div: a.onset_div,
            duration_div: a.dur_div,
            pitch: a.pitch,
            step: a.step.to_string(),
            alter: a.alter,
            octave: a.octave,
            grace: false,
            chord: a.is_chord,
            tie_start: a.tie_start,
            tie_stop: a.tie_stop,
            source_index: a.source_index,
        });
    }
    let dur_s = a.dur_div.to_string();
    let voice_s = a.xml_voice.to_string();
    let staff_s = a.staff.to_string();
    let spec = div_to_symbol_or_default(a.dur_div);

    if !a.print_object {
        w.start_tag("note", &[("print-object", "no")])?;
    } else {
        w.start_tag("note", &[])?;
    }
    if a.is_chord {
        w.empty_tag("chord", &[])?;
    }
    if a.is_rest {
        w.empty_tag("rest", &[])?;
    } else {
        let alt_s = a.alter.to_string();
        let oct_s = a.octave.to_string();
        w.start_tag("pitch", &[])?;
        w.text_tag("step", a.step)?;
        if a.alter != 0 {
            w.text_tag("alter", &alt_s)?;
        }
        w.text_tag("octave", &oct_s)?;
        w.end_tag("pitch")?;
    }

    w.text_tag("duration", &dur_s)?;
    if a.tie_stop {
        w.empty_tag("tie", &[("type", "stop")])?;
    }
    if a.tie_start {
        w.empty_tag("tie", &[("type", "start")])?;
    }
    w.text_tag("voice", &voice_s)?;
    w.text_tag("type", spec.sym_type)?;
    for _ in 0..spec.dots {
        w.empty_tag("dot", &[])?;
    }
    if !a.is_rest {
        if let Some(acc) = a.accidental {
            w.text_tag("accidental", acc)?;
        }
    }
    if let Some((actual, normal)) = spec.time_mod {
        let act_s = actual.to_string();
        let norm_s = normal.to_string();
        w.start_tag("time-modification", &[])?;
        w.text_tag("actual-notes", &act_s)?;
        w.text_tag("normal-notes", &norm_s)?;
        w.end_tag("time-modification")?;
    }
    w.text_tag("staff", &staff_s)?;
    if !a.is_rest {
        if let Some(beams) = a.beam_states {
            let max_depth = beam_depth_for_sym_type(spec.sym_type);
            if max_depth > 0 {
                for &(b_num, b_state) in beams {
                    if 1 <= b_num && b_num <= max_depth {
                        let b_num_s = b_num.to_string();
                        w.text_tag_attrs("beam", b_state, &[("number", b_num_s.as_str())])?;
                    }
                }
            }
        }
    }

    let emit_staccato = a.staccato && !a.is_rest && !a.is_chord;
    let arp_dir_valid = a
        .arpeggiate_dir
        .filter(|d| *d == "up" || *d == "down");
    let emit_arpeggiate = arp_dir_valid.is_some() && !a.is_rest && !a.tie_stop;
    if a.tie_start || a.tie_stop || a.tuplet_start || a.tuplet_stop || emit_staccato || emit_arpeggiate {
        w.start_tag("notations", &[])?;
        if a.tie_stop {
            w.empty_tag("tied", &[("type", "stop")])?;
        }
        if a.tie_start {
            w.empty_tag("tied", &[("type", "start")])?;
        }
        if a.tuplet_start {
            w.empty_tag("tuplet", &[("type", "start")])?;
        }
        if a.tuplet_stop {
            w.empty_tag("tuplet", &[("type", "stop")])?;
        }
        if emit_staccato {
            w.start_tag("articulations", &[])?;
            w.empty_tag("staccato", &[])?;
            w.end_tag("articulations")?;
        }
        if emit_arpeggiate {
            let adir = arp_dir_valid.unwrap();
            if let Some(anum) = a.arpeggiate_number {
                let anum_s = anum.to_string();
                w.empty_tag("arpeggiate", &[("direction", adir), ("number", anum_s.as_str())])?;
            } else {
                w.empty_tag("arpeggiate", &[("direction", adir)])?;
            }
        }
        w.end_tag("notations")?;
    }

    w.end_tag("note")
}

/// Emit `<forward><duration>...</duration><voice>...</voice><staff>...</staff></forward>`.
pub fn emit_forward(w: &mut XmlWriter, gap_divs: i32, staff: i32, xml_voice: i32) -> io::Result<()> {
    if gap_divs <= 0 {
        return Ok(());
    }
    let dur_s = gap_divs.to_string();
    let voice_s = xml_voice.to_string();
    let staff_s = staff.to_string();
    w.start_tag("forward", &[])?;
    w.text_tag("duration", &dur_s)?;
    w.text_tag("voice", &voice_s)?;
    w.text_tag("staff", &staff_s)?;
    w.end_tag("forward")
}

/// Advance `<forward>` across `[start_div, end_div)`, splitting cleanly at interior directions.
pub fn emit_forward_with_directions(
    w: &mut XmlWriter,
    start_div: i32,
    end_div: i32,
    staff: i32,
    xml_voice: i32,
    d_events: &[ScheduledDirection],
    mut d_ptr: usize,
) -> io::Result<usize> {
    let mut fwd_cur = start_div;
    while d_ptr < d_events.len() && d_events[d_ptr].ev_div < end_div {
        let ev = &d_events[d_ptr];
        if ev.ev_div > fwd_cur {
            emit_forward(w, ev.ev_div - fwd_cur, staff, xml_voice)?;
            fwd_cur = ev.ev_div;
        }
        emit_direction(w, ev, 0)?;
        d_ptr += 1;
    }
    if fwd_cur < end_div {
        emit_forward(w, end_div - fwd_cur, staff, xml_voice)?;
    }
    Ok(d_ptr)
}

/// Emit silent time over `[start_div, end_div)` with beat-aligned rests and interior direction `<offset>`.
#[allow(clippy::too_many_arguments)]
pub fn emit_rests_with_directions(
    w: &mut XmlWriter,
    start_div: i32,
    end_div: i32,
    staff: i32,
    xml_voice: i32,
    beat_divs: i32,
    d_events: &[ScheduledDirection],
    mut d_ptr: usize,
    use_forward: bool,
    ts_m: TimeSignature,
    m_len: i32,
    is_pickup: bool,
    phase_offset: i32,
) -> io::Result<usize> {
    if use_forward {
        return emit_forward_with_directions(w, start_div, end_div, staff, xml_voice, d_events, d_ptr);
    }

    while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= start_div {
        emit_direction(w, &d_events[d_ptr], 0)?;
        d_ptr += 1;
    }

    let split_is_tuplet_free = |a: i32, b: i32| -> bool {
        let parts = decompose_rest_span(a, b, beat_divs, Some(ts_m), Some(m_len), is_pickup, phase_offset);
        parts
            .into_iter()
            .all(|(_, d)| div_to_symbol_or_default(d).time_mod.is_none())
    };

    let mut forced_splits = BTreeSet::new();
    let mut cand_splits_set = BTreeSet::new();
    for ev in &d_events[d_ptr..] {
        if start_div < ev.ev_div && ev.ev_div < end_div {
            if matches!(ev.payload, DirectionPayload::OctaveShift { .. }) {
                forced_splits.insert(ev.ev_div);
            }
            if !matches!(ev.payload, DirectionPayload::Pedal(_)) {
                cand_splits_set.insert(ev.ev_div);
            }
        }
    }

    let mut sub_bounds = vec![start_div];
    for sp in cand_splits_set {
        if forced_splits.contains(&sp)
            || (split_is_tuplet_free(*sub_bounds.last().unwrap(), sp)
                && split_is_tuplet_free(sp, end_div))
        {
            sub_bounds.push(sp);
        }
    }
    sub_bounds.push(end_div);

    let decompose_sub_rests = |a: i32, b: i32| -> Vec<(i32, i32)> {
        if forced_splits.is_empty() || split_is_tuplet_free(a, b) {
            return decompose_rest_span(a, b, beat_divs, Some(ts_m), Some(m_len), is_pickup, phase_offset);
        }
        let ph = phase_offset;
        let b_divs = beat_divs.max(1);
        let mut b_cuts = vec![a];
        if b_divs > 0 {
            let mut step_b = ((a + ph).div_euclid(b_divs) + 1) * b_divs - ph;
            while step_b < b {
                if step_b > *b_cuts.last().unwrap() {
                    b_cuts.push(step_b);
                }
                step_b += b_divs;
            }
        }
        b_cuts.push(b);
        let mut chunks = Vec::new();
        for win in b_cuts.windows(2) {
            chunks.extend(decompose_rest_span(
                win[0],
                win[1],
                beat_divs,
                Some(ts_m),
                Some(m_len),
                is_pickup,
                phase_offset,
            ));
        }
        chunks
    };

    let mut sub_parts: Vec<(i32, Vec<(i32, i32)>)> = Vec::with_capacity(sub_bounds.len() - 1);
    let mut flat_recs: Vec<(i32, i32)> = Vec::new();
    for win in sub_bounds.windows(2) {
        let sub_a = win[0];
        let sub_b = win[1];
        let parts = decompose_sub_rests(sub_a, sub_b);
        for &(r_start, r_dur) in &parts {
            flat_recs.push((r_start, r_dur));
        }
        sub_parts.push((sub_a, parts));
    }

    let has_triplet_rest = flat_recs
        .iter()
        .any(|&(_, d)| div_to_symbol_or_default(d).time_mod.is_some());
    let (t_starts_r, t_stops_r) = if has_triplet_rest && !flat_recs.is_empty() {
        let is_rest_flags = vec![true; flat_recs.len()];
        compute_tuplet_brackets(&flat_recs, phase_offset, Some(&is_rest_flags))
    } else {
        (vec![false; flat_recs.len()], vec![false; flat_recs.len()])
    };

    let mut r_flat_idx = 0usize;
    for (sub_a, parts) in sub_parts {
        while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= sub_a {
            emit_direction(w, &d_events[d_ptr], 0)?;
            d_ptr += 1;
        }
        for (r_start, r_dur) in parts {
            let r_end = r_start + r_dur;
            while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= r_start {
                emit_direction(w, &d_events[d_ptr], 0)?;
                d_ptr += 1;
            }
            while d_ptr < d_events.len()
                && r_start < d_events[d_ptr].ev_div
                && d_events[d_ptr].ev_div < r_end
            {
                let off = d_events[d_ptr].ev_div - r_start;
                emit_direction(w, &d_events[d_ptr], off)?;
                d_ptr += 1;
            }
            append_note_element(
                w,
                &NoteElementArgs {
                    is_rest: true,
                    dur_div: r_dur,
                    staff,
                    xml_voice,
                    step: "C",
                    alter: 0,
                    octave: 4,
                    is_chord: false,
                    tie_start: false,
                    tie_stop: false,
                    accidental: None,
                    beam_states: None,
                    tuplet_start: t_starts_r[r_flat_idx],
                    tuplet_stop: t_stops_r[r_flat_idx],
                    staccato: false,
                    arpeggiate_dir: None,
                    arpeggiate_number: None,
                    print_object: true,
                    onset_div: r_start,
                    pitch: 0,
                    source_index: None,
                },
            )?;
            r_flat_idx += 1;
        }
    }
    Ok(d_ptr)
}

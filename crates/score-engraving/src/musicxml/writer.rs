//! Streaming `quick-xml` MusicXML 3.1 writer matching Python ElementTree formatting identically.

use std::io;

use quick_xml::escape::{escape, partial_escape};
use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::Writer;
use serde::{Deserialize, Serialize};

use crate::notation::secondary_voices::SecondaryEventKind;
use crate::notation::tuplets::compute_tuplet_brackets;
use crate::planning::EngravingDocument;

use super::attributes::{emit_measure_attributes, emit_tempo_direction};
use super::barlines::emit_barline;
use super::directions::emit_direction;
use super::notes::{
    append_note_element, emit_forward_with_directions, emit_grace_at_onset,
    emit_rests_with_directions, NoteElementArgs,
};

const MUSICXML_HEADER: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 3.1 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n";

/// One pitched `<note>` element exactly as written, in document order
/// (see [`write_musicxml_with_notes`]). Rests and hidden rests are not listed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenNote {
    /// 0-based index of the containing `<measure>` element in the document.
    pub measure_index: usize,
    /// The containing measure's `number` attribute.
    pub measure_number: i32,
    pub staff: i32,
    /// The `<voice>` value written for the note.
    pub voice: i32,
    /// Onset within the measure, in `<divisions>` units (grace notes: the onset they precede).
    pub onset_div: i32,
    /// Written `<duration>` (0 for grace notes).
    pub duration_div: i32,
    /// Sounding MIDI pitch of the source note (the written step/octave may differ under an ottava).
    pub pitch: i32,
    pub step: String,
    pub alter: i32,
    pub octave: i32,
    pub grace: bool,
    pub chord: bool,
    pub tie_start: bool,
    pub tie_stop: bool,
    /// Index of the source note in the note slice that was engraved.
    pub source_index: Option<usize>,
}

struct NoteLog {
    measure_index: usize,
    measure_number: i32,
    rows: Vec<WrittenNote>,
}

/// Indented `quick-xml` writer producing ElementTree-identical `<empty />` spacing & CDATA escaping.
pub struct XmlWriter {
    inner: Writer<Vec<u8>>,
    note_log: Option<NoteLog>,
}

impl XmlWriter {
    /// Create a new 2-space-indented MusicXML writer.
    pub fn new() -> Self {
        Self {
            inner: Writer::new_with_indent(Vec::new(), b' ', 2),
            note_log: None,
        }
    }

    /// Record every pitched `<note>` written from now on (does not change the bytes written).
    pub fn enable_note_log(&mut self) {
        self.note_log = Some(NoteLog {
            measure_index: 0,
            measure_number: 0,
            rows: Vec::new(),
        });
    }

    pub(crate) fn note_log_enter_measure(&mut self, measure_index: usize, measure_number: i32) {
        if let Some(log) = self.note_log.as_mut() {
            log.measure_index = measure_index;
            log.measure_number = measure_number;
        }
    }

    /// Log one pitched note; `row` gets the current measure filled in.
    pub(crate) fn note_log_push(&mut self, mut row: WrittenNote) {
        if let Some(log) = self.note_log.as_mut() {
            row.measure_index = log.measure_index;
            row.measure_number = log.measure_number;
            log.rows.push(row);
        }
    }

    pub(crate) fn note_logging(&self) -> bool {
        self.note_log.is_some()
    }

    /// Take the recorded notes (empty when logging was never enabled).
    pub fn take_note_log(&mut self) -> Vec<WrittenNote> {
        self.note_log
            .as_mut()
            .map(|l| std::mem::take(&mut l.rows))
            .unwrap_or_default()
    }

    fn make_start(tag: &str, attrs: &[(&str, &str)]) -> BytesStart<'static> {
        let mut el = BytesStart::new(tag.to_string());
        for &(k, v) in attrs {
            // `escape` matches ET attribute escaping on all standard MusicXML attribute values.
            let escaped = escape(v);
            el.push_attribute((k, escaped.as_ref()));
        }
        el
    }

    /// Emit `<tag ...>`.
    pub fn start_tag(&mut self, tag: &str, attrs: &[(&str, &str)]) -> io::Result<()> {
        let el = Self::make_start(tag, attrs);
        self.inner.write_event(Event::Start(el))
    }

    /// Emit `</tag>`.
    pub fn end_tag(&mut self, tag: &str) -> io::Result<()> {
        self.inner
            .write_event(Event::End(BytesEnd::new(tag.to_string())))
    }

    /// Emit `<tag ... />` (always with single leading space before `/>` to match `ET.tostring`).
    pub fn empty_tag(&mut self, tag: &str, attrs: &[(&str, &str)]) -> io::Result<()> {
        let el = Self::make_start(tag, attrs);
        self.inner.write_event(Event::Empty(el))?;
        let buf = self.inner.get_mut();
        if buf.ends_with(b"/>") && !buf.ends_with(b" />") {
            buf.truncate(buf.len() - 2);
            buf.extend_from_slice(b" />");
        }
        Ok(())
    }

    /// Emit `<tag>text</tag>` using minimal `&<>` escaping (`ET._escape_cdata` parity).
    pub fn text_tag(&mut self, tag: &str, text: &str) -> io::Result<()> {
        self.text_tag_attrs(tag, text, &[])
    }

    /// Emit `<tag attr="...">text</tag>`.
    pub fn text_tag_attrs(
        &mut self,
        tag: &str,
        text: &str,
        attrs: &[(&str, &str)],
    ) -> io::Result<()> {
        self.start_tag(tag, attrs)?;
        let escaped = partial_escape(text);
        self.inner
            .write_event(Event::Text(BytesText::from_escaped(escaped.as_ref())))?;
        self.end_tag(tag)
    }

    /// Consume the writer and return the raw XML element body bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.inner.into_inner()
    }
}

impl Default for XmlWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialize `doc` to MusicXML 3.1 `<score-partwise>` body bytes (without XML decl / DOCTYPE).
pub fn write_musicxml_body(doc: &EngravingDocument) -> io::Result<Vec<u8>> {
    let mut w = XmlWriter::new();
    write_musicxml_body_into(&mut w, doc)?;
    Ok(w.into_bytes())
}

fn write_musicxml_body_into(w: &mut XmlWriter, doc: &EngravingDocument) -> io::Result<()> {

    w.start_tag("score-partwise", &[("version", "3.1")])?;
    w.start_tag("work", &[])?;
    w.text_tag("work-title", &doc.title)?;
    w.end_tag("work")?;

    w.start_tag("identification", &[])?;
    if let Some(ref composer) = doc.composer {
        w.text_tag_attrs("creator", composer, &[("type", "composer")])?;
    }
    w.start_tag("encoding", &[])?;
    w.text_tag("software", &doc.software)?;
    w.end_tag("encoding")?;
    w.end_tag("identification")?;

    w.start_tag("part-list", &[])?;
    w.start_tag("score-part", &[("id", "P1")])?;
    w.text_tag("part-name", "Piano")?;
    w.end_tag("score-part")?;
    w.end_tag("part-list")?;

    w.start_tag("part", &[("id", "P1")])?;

    for (m_idx, m) in doc.measures.iter().enumerate() {
        w.note_log_enter_measure(m_idx, m.measure_num);
        let m_num_s = m.measure_num.to_string();
        if m.implicit {
            w.start_tag(
                "measure",
                &[("number", m_num_s.as_str()), ("implicit", "yes")],
            )?;
        } else {
            w.start_tag("measure", &[("number", m_num_s.as_str())])?;
        }

        if let Some(ref lb) = m.left_barline {
            emit_barline(w, lb)?;
        }

        emit_measure_attributes(w, m)?;
        if let Some(ref tempo) = m.tempo {
            emit_tempo_direction(w, tempo)?;
        }

        let m_len_s = m.length_div.to_string();
        for (sv_idx, stream) in m.streams.iter().enumerate() {
            if sv_idx > 0 {
                w.start_tag("backup", &[])?;
                w.text_tag("duration", &m_len_s)?;
                w.end_tag("backup")?;
            }

            let staff = stream.staff;
            let xml_voice = stream.xml_voice;
            let grace_onsets: Vec<i32> = stream.grace_by_on.keys().copied().collect();
            let mut g_ptr = 0usize;
            let d_events = &stream.dir_events;
            let mut d_ptr = 0usize;

            if stream.is_secondary_voice {
                let Some(ref sec_plan) = stream.sec_plan else {
                    continue;
                };
                let mut cur = 0i32;
                for (ev_i, sev) in sec_plan.events.iter().enumerate() {
                    while g_ptr < grace_onsets.len() && grace_onsets[g_ptr] <= sev.onset_div {
                        while d_ptr < d_events.len()
                            && (d_events[d_ptr].ev_div < cur
                                || (d_events[d_ptr].ev_div == cur && d_events[d_ptr].rank < 7))
                        {
                            emit_direction(w, &d_events[d_ptr], 0)?;
                            d_ptr += 1;
                        }
                        emit_grace_at_onset(
                            w,
                            &stream.grace_by_on[&grace_onsets[g_ptr]],
                            staff,
                            xml_voice,
                        )?;
                        g_ptr += 1;
                    }
                    while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= sev.onset_div {
                        emit_direction(w, &d_events[d_ptr], 0)?;
                        d_ptr += 1;
                    }

                    match sev.kind {
                        SecondaryEventKind::Forward => {
                            d_ptr = emit_forward_with_directions(
                                w,
                                cur,
                                cur + sev.dur_div,
                                staff,
                                xml_voice,
                                d_events,
                                d_ptr,
                            )?;
                        }
                        SecondaryEventKind::HiddenRest => {
                            let ti = sec_plan.timed_ev_map[&ev_i];
                            while d_ptr < d_events.len()
                                && cur < d_events[d_ptr].ev_div
                                && d_events[d_ptr].ev_div < cur + sev.dur_div
                            {
                                let off = d_events[d_ptr].ev_div - cur;
                                emit_direction(w, &d_events[d_ptr], off)?;
                                d_ptr += 1;
                            }
                            append_note_element(
                                w,
                                &NoteElementArgs {
                                    is_rest: true,
                                    dur_div: sev.dur_div,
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
                                    tuplet_start: sec_plan.tuplet_starts[ti],
                                    tuplet_stop: sec_plan.tuplet_stops[ti],
                                    staccato: false,
                                    arpeggiate_dir: None,
                                    arpeggiate_number: None,
                                    print_object: false,
                                    onset_div: sev.onset_div,
                                    pitch: 0,
                                    source_index: None,
                                },
                            )?;
                        }
                        SecondaryEventKind::Chord => {
                            let ti = sec_plan.timed_ev_map[&ev_i];
                            let cidx = sev.chord_idx.unwrap();
                            let rec = &stream.chord_records[cidx];
                            while d_ptr < d_events.len()
                                && cur < d_events[d_ptr].ev_div
                                && d_events[d_ptr].ev_div < cur + sev.dur_div
                            {
                                let off = d_events[d_ptr].ev_div - cur;
                                emit_direction(w, &d_events[d_ptr], off)?;
                                d_ptr += 1;
                            }
                            let beam_slice = stream.beams[cidx].as_slice();
                            for (c_idx, seg) in rec.notes.iter().enumerate() {
                                let arp_num = seg.arpeggiate_group_id.and_then(|gid| {
                                    doc.arp_number_by_group
                                        .get(&(m.measure_num, sev.onset_div, gid))
                                        .copied()
                                });
                                append_note_element(
                                    w,
                                    &NoteElementArgs {
                                        is_rest: false,
                                        dur_div: sev.dur_div,
                                        staff,
                                        xml_voice,
                                        step: &seg.step,
                                        alter: seg.alter,
                                        octave: seg.octave,
                                        is_chord: c_idx > 0,
                                        tie_start: seg.tie_start,
                                        tie_stop: seg.tie_stop,
                                        accidental: seg.accidental,
                                        beam_states: if c_idx == 0 { Some(beam_slice) } else { None },
                                        tuplet_start: if c_idx == 0 {
                                            sec_plan.tuplet_starts[ti]
                                        } else {
                                            false
                                        },
                                        tuplet_stop: if c_idx == 0 {
                                            sec_plan.tuplet_stops[ti]
                                        } else {
                                            false
                                        },
                                        staccato: if c_idx == 0 { seg.staccato } else { false },
                                        arpeggiate_dir: seg.arpeggiate_dir.as_deref(),
                                        arpeggiate_number: arp_num,
                                        print_object: true,
                                        onset_div: sev.onset_div,
                                        pitch: seg.pitch,
                                        source_index: usize::try_from(seg.tie_group_id).ok(),
                                    },
                                )?;
                            }
                        }
                    }
                    cur = sev.onset_div + sev.dur_div;
                }

                while g_ptr < grace_onsets.len() {
                    while d_ptr < d_events.len()
                        && (d_events[d_ptr].ev_div < cur
                            || (d_events[d_ptr].ev_div == cur && d_events[d_ptr].rank < 7))
                    {
                        emit_direction(w, &d_events[d_ptr], 0)?;
                        d_ptr += 1;
                    }
                    emit_grace_at_onset(
                        w,
                        &stream.grace_by_on[&grace_onsets[g_ptr]],
                        staff,
                        xml_voice,
                    )?;
                    g_ptr += 1;
                    while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= cur {
                        emit_direction(w, &d_events[d_ptr], 0)?;
                        d_ptr += 1;
                    }
                }
                while d_ptr < d_events.len() {
                    emit_direction(w, &d_events[d_ptr], 0)?;
                    d_ptr += 1;
                }
                continue;
            }

            let rec_spans: Vec<(i32, i32)> = stream
                .chord_records
                .iter()
                .map(|r| (r.onset_div, r.dur_div))
                .collect();
            let (tuplet_starts, tuplet_stops) =
                compute_tuplet_brackets(&rec_spans, m.phase_off, None);
            let is_pickup_m = m.measure_num == 0;
            let mut cur = 0i32;

            for (idx_r, rec) in stream.chord_records.iter().enumerate() {
                while g_ptr < grace_onsets.len() && grace_onsets[g_ptr] < rec.onset_div {
                    let g_on = grace_onsets[g_ptr];
                    if g_on > cur {
                        d_ptr = emit_rests_with_directions(
                            w,
                            cur,
                            g_on,
                            staff,
                            xml_voice,
                            m.beat_divs,
                            d_events,
                            d_ptr,
                            false,
                            m.time_sig,
                            m.length_div,
                            is_pickup_m,
                            m.phase_off,
                        )?;
                        cur = g_on;
                    }
                    while d_ptr < d_events.len()
                        && (d_events[d_ptr].ev_div < cur
                            || (d_events[d_ptr].ev_div == cur && d_events[d_ptr].rank < 7))
                    {
                        emit_direction(w, &d_events[d_ptr], 0)?;
                        d_ptr += 1;
                    }
                    emit_grace_at_onset(w, &stream.grace_by_on[&g_on], staff, xml_voice)?;
                    g_ptr += 1;
                    while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= cur {
                        emit_direction(w, &d_events[d_ptr], 0)?;
                        d_ptr += 1;
                    }
                }

                if rec.onset_div > cur {
                    d_ptr = emit_rests_with_directions(
                        w,
                        cur,
                        rec.onset_div,
                        staff,
                        xml_voice,
                        m.beat_divs,
                        d_events,
                        d_ptr,
                        false,
                        m.time_sig,
                        m.length_div,
                        is_pickup_m,
                        m.phase_off,
                    )?;
                    cur = rec.onset_div;
                }
                while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= cur {
                    emit_direction(w, &d_events[d_ptr], 0)?;
                    d_ptr += 1;
                }

                while g_ptr < grace_onsets.len() && grace_onsets[g_ptr] <= rec.onset_div {
                    emit_grace_at_onset(
                        w,
                        &stream.grace_by_on[&grace_onsets[g_ptr]],
                        staff,
                        xml_voice,
                    )?;
                    g_ptr += 1;
                }

                while d_ptr < d_events.len()
                    && cur < d_events[d_ptr].ev_div
                    && d_events[d_ptr].ev_div < cur + rec.dur_div
                {
                    let off = d_events[d_ptr].ev_div - cur;
                    emit_direction(w, &d_events[d_ptr], off)?;
                    d_ptr += 1;
                }

                let beam_slice = stream.beams[idx_r].as_slice();
                for (c_idx, seg) in rec.notes.iter().enumerate() {
                    let arp_num = seg.arpeggiate_group_id.and_then(|gid| {
                        doc.arp_number_by_group
                            .get(&(m.measure_num, rec.onset_div, gid))
                            .copied()
                    });
                    append_note_element(
                        w,
                        &NoteElementArgs {
                            is_rest: false,
                            dur_div: rec.dur_div,
                            staff,
                            xml_voice,
                            step: &seg.step,
                            alter: seg.alter,
                            octave: seg.octave,
                            is_chord: c_idx > 0,
                            tie_start: seg.tie_start,
                            tie_stop: seg.tie_stop,
                            accidental: seg.accidental,
                            beam_states: if c_idx == 0 { Some(beam_slice) } else { None },
                            tuplet_start: if c_idx == 0 {
                                tuplet_starts[idx_r]
                            } else {
                                false
                            },
                            tuplet_stop: if c_idx == 0 {
                                tuplet_stops[idx_r]
                            } else {
                                false
                            },
                            staccato: if c_idx == 0 { seg.staccato } else { false },
                            arpeggiate_dir: seg.arpeggiate_dir.as_deref(),
                            arpeggiate_number: arp_num,
                            print_object: true,
                            onset_div: rec.onset_div,
                            pitch: seg.pitch,
                            source_index: usize::try_from(seg.tie_group_id).ok(),
                        },
                    )?;
                }
                cur += rec.dur_div;
            }

            while g_ptr < grace_onsets.len() {
                let g_on = grace_onsets[g_ptr].min(m.length_div);
                if g_on > cur {
                    d_ptr = emit_rests_with_directions(
                        w,
                        cur,
                        g_on,
                        staff,
                        xml_voice,
                        m.beat_divs,
                        d_events,
                        d_ptr,
                        false,
                        m.time_sig,
                        m.length_div,
                        is_pickup_m,
                        m.phase_off,
                    )?;
                    cur = g_on;
                }
                while d_ptr < d_events.len()
                    && (d_events[d_ptr].ev_div < cur
                        || (d_events[d_ptr].ev_div == cur && d_events[d_ptr].rank < 7))
                {
                    emit_direction(w, &d_events[d_ptr], 0)?;
                    d_ptr += 1;
                }
                emit_grace_at_onset(
                    w,
                    &stream.grace_by_on[&grace_onsets[g_ptr]],
                    staff,
                    xml_voice,
                )?;
                g_ptr += 1;
                while d_ptr < d_events.len() && d_events[d_ptr].ev_div <= cur {
                    emit_direction(w, &d_events[d_ptr], 0)?;
                    d_ptr += 1;
                }
            }

            if cur < m.length_div {
                d_ptr = emit_rests_with_directions(
                    w,
                    cur,
                    m.length_div,
                    staff,
                    xml_voice,
                    m.beat_divs,
                    d_events,
                    d_ptr,
                    false,
                    m.time_sig,
                    m.length_div,
                    is_pickup_m,
                    m.phase_off,
                )?;
                let _ = m.length_div;
            }

            while d_ptr < d_events.len() {
                emit_direction(w, &d_events[d_ptr], 0)?;
                d_ptr += 1;
            }
        }

        if let Some(ref rb) = m.right_barline {
            emit_barline(w, rb)?;
        }
        w.end_tag("measure")?;
    }

    w.end_tag("part")?;
    w.end_tag("score-partwise")?;
    Ok(())
}

/// Serialize `doc` into a complete MusicXML 3.1 UTF-8 document (XML decl + DOCTYPE + body + `\n`).
pub fn write_musicxml(doc: &EngravingDocument) -> io::Result<Vec<u8>> {
    let body = write_musicxml_body(doc)?;
    Ok(wrap_document(&body))
}

/// [`write_musicxml`] plus one [`WrittenNote`] per pitched `<note>`, in document order. The bytes
/// are identical to [`write_musicxml`]'s.
pub fn write_musicxml_with_notes(doc: &EngravingDocument) -> io::Result<(Vec<u8>, Vec<WrittenNote>)> {
    let mut w = XmlWriter::new();
    w.enable_note_log();
    write_musicxml_body_into(&mut w, doc)?;
    let notes = w.take_note_log();
    Ok((wrap_document(&w.into_bytes()), notes))
}

fn wrap_document(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MUSICXML_HEADER.len() + body.len() + 1);
    out.extend_from_slice(MUSICXML_HEADER.as_bytes());
    out.extend_from_slice(body);
    out.push(b'\n');
    out
}

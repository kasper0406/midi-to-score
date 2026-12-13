//! MusicXML 3.1 `<attributes>`, `<clef>`, and metronome `<direction>` serialization.

use std::io;

use crate::interpretation::clefs::clef_xml_spec;
use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::planning::{MeasureOutputPlan, TempoMarkingSpec};

use super::writer::XmlWriter;

/// Emit `<clef number="k"><sign>...</sign><line>...</line></clef>` inside `<attributes>`.
pub fn emit_clef_element(w: &mut XmlWriter, staff: i32, clef_name: &str) -> io::Result<()> {
    let (sign, line) = clef_xml_spec(clef_name).unwrap_or(("G", "2"));
    let staff_s = staff.to_string();
    w.start_tag("clef", &[("number", staff_s.as_str())])?;
    w.text_tag("sign", sign)?;
    w.text_tag("line", line)?;
    w.end_tag("clef")
}

/// Emit measure `<attributes>` if any attribute field is active for this measure.
pub fn emit_measure_attributes(w: &mut XmlWriter, m: &MeasureOutputPlan) -> io::Result<()> {
    let has_any = m.emit_divisions
        || m.key.is_some()
        || m.time.is_some()
        || m.emit_staves
        || !m.clefs.is_empty();
    if !has_any {
        return Ok(());
    }

    w.start_tag("attributes", &[])?;
    if m.emit_divisions {
        let div_s = DIVISIONS_PER_QUARTER.to_string();
        w.text_tag("divisions", &div_s)?;
    }
    if let Some((kf, ref km)) = m.key {
        let kf_s = kf.to_string();
        w.start_tag("key", &[])?;
        w.text_tag("fifths", &kf_s)?;
        w.text_tag("mode", km)?;
        w.end_tag("key")?;
    }
    if let Some(ts) = m.time {
        let beats_s = ts.numerator.to_string();
        let btype_s = ts.denominator.to_string();
        w.start_tag("time", &[])?;
        w.text_tag("beats", &beats_s)?;
        w.text_tag("beat-type", &btype_s)?;
        w.end_tag("time")?;
    }
    if m.emit_staves {
        w.text_tag("staves", "2")?;
    }
    for (staff_num, clef_name) in &m.clefs {
        emit_clef_element(w, *staff_num, clef_name)?;
    }
    w.end_tag("attributes")
}

/// Emit a MusicXML 3.1 metronome `<direction>` with `<sound tempo=...>`.
pub fn emit_tempo_direction(w: &mut XmlWriter, tempo: &TempoMarkingSpec) -> io::Result<()> {
    let bpm_s = tempo.bpm_int.to_string();
    w.start_tag("direction", &[("placement", "above")])?;
    w.start_tag("direction-type", &[])?;
    w.start_tag("metronome", &[])?;
    w.text_tag("beat-unit", tempo.beat_unit)?;
    if tempo.dotted {
        w.empty_tag("beat-unit-dot", &[])?;
    }
    w.text_tag("per-minute", &bpm_s)?;
    w.end_tag("metronome")?;
    w.end_tag("direction-type")?;
    w.text_tag("staff", "1")?;
    w.empty_tag("sound", &[("tempo", tempo.sound_tempo.as_str())])?;
    w.end_tag("direction")
}

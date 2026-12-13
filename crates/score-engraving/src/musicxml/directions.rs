//! MusicXML 3.1 `<direction>` serialization (`pedal`, `dynamics`, `wedge`, `octave-shift`, `words`).

use std::io;

use crate::planning::{DirectionPayload, ScheduledDirection};

use super::writer::XmlWriter;

fn emit_offset_if_nonzero(w: &mut XmlWriter, offset_div: i32) -> io::Result<()> {
    if offset_div != 0 {
        let off_s = offset_div.to_string();
        w.text_tag_attrs("offset", &off_s, &[("sound", "yes")])?;
    }
    Ok(())
}

/// Emit `<direction placement="below"><direction-type><pedal .../></direction-type>...</direction>`.
pub fn emit_pedal_direction(w: &mut XmlWriter, ptype: &str, offset_div: i32) -> io::Result<()> {
    w.start_tag("direction", &[("placement", "below")])?;
    w.start_tag("direction-type", &[])?;
    w.empty_tag("pedal", &[("type", ptype), ("line", "yes")])?;
    w.end_tag("direction-type")?;
    emit_offset_if_nonzero(w, offset_div)?;
    w.text_tag("staff", "2")?;
    w.end_tag("direction")
}

/// Emit `<direction placement="below"><direction-type><dynamics><xx /></dynamics></direction-type>...</direction>`.
pub fn emit_dynamic_direction(
    w: &mut XmlWriter,
    marking: &str,
    staff: i32,
    offset_div: i32,
) -> io::Result<()> {
    let staff_s = staff.to_string();
    w.start_tag("direction", &[("placement", "below")])?;
    w.start_tag("direction-type", &[])?;
    w.start_tag("dynamics", &[])?;
    w.empty_tag(marking, &[])?;
    w.end_tag("dynamics")?;
    w.end_tag("direction-type")?;
    emit_offset_if_nonzero(w, offset_div)?;
    w.text_tag("staff", &staff_s)?;
    w.end_tag("direction")
}

/// Emit `<direction placement="below"><direction-type><wedge .../></direction-type>...</direction>`.
pub fn emit_wedge_direction(
    w: &mut XmlWriter,
    wtype: &str,
    staff: i32,
    offset_div: i32,
    number: i32,
) -> io::Result<()> {
    let staff_s = staff.to_string();
    w.start_tag("direction", &[("placement", "below")])?;
    w.start_tag("direction-type", &[])?;
    if number > 1 {
        let num_s = number.to_string();
        w.empty_tag("wedge", &[("type", wtype), ("number", num_s.as_str())])?;
    } else {
        w.empty_tag("wedge", &[("type", wtype)])?;
    }
    w.end_tag("direction-type")?;
    emit_offset_if_nonzero(w, offset_div)?;
    w.text_tag("staff", &staff_s)?;
    w.end_tag("direction")
}

/// Emit `<direction placement="above|below"><direction-type><octave-shift .../></direction-type>...</direction>`.
pub fn emit_octave_shift_direction(
    w: &mut XmlWriter,
    shift_type: &str,
    placement: &str,
    staff: i32,
    size: i32,
    offset_div: i32,
    number: i32,
) -> io::Result<()> {
    let staff_s = staff.to_string();
    let size_s = size.to_string();
    let num_s = number.to_string();
    w.start_tag("direction", &[("placement", placement)])?;
    w.start_tag("direction-type", &[])?;
    w.empty_tag(
        "octave-shift",
        &[
            ("type", shift_type),
            ("size", size_s.as_str()),
            ("number", num_s.as_str()),
        ],
    )?;
    w.end_tag("direction-type")?;
    emit_offset_if_nonzero(w, offset_div)?;
    w.text_tag("staff", &staff_s)?;
    w.end_tag("direction")
}

/// Emit `<direction placement="above|below"><direction-type><words ...>...</words></direction-type>...</direction>`.
pub fn emit_words_direction(
    w: &mut XmlWriter,
    text: &str,
    placement: &str,
    staff: i32,
    font_style: Option<&str>,
    offset_div: i32,
) -> io::Result<()> {
    let staff_s = staff.to_string();
    w.start_tag("direction", &[("placement", placement)])?;
    w.start_tag("direction-type", &[])?;
    match font_style {
        Some(fs) if !fs.is_empty() => {
            w.text_tag_attrs("words", text, &[("font-style", fs)])?;
        }
        _ => {
            w.text_tag("words", text)?;
        }
    }
    w.end_tag("direction-type")?;
    emit_offset_if_nonzero(w, offset_div)?;
    w.text_tag("staff", &staff_s)?;
    w.end_tag("direction")
}

/// Emit any [`ScheduledDirection`] with optional interior `offset_div`.
pub fn emit_direction(
    w: &mut XmlWriter,
    dir: &ScheduledDirection,
    offset_div: i32,
) -> io::Result<()> {
    match &dir.payload {
        DirectionPayload::Pedal(ptype) => emit_pedal_direction(w, ptype, offset_div),
        DirectionPayload::Dynamics(marking) => {
            emit_dynamic_direction(w, marking, dir.payload_staff, offset_div)
        }
        DirectionPayload::Wedge { kind, number } => {
            emit_wedge_direction(w, kind, dir.payload_staff, offset_div, *number)
        }
        DirectionPayload::OctaveShift {
            shift_type,
            placement,
            size,
            number,
        } => emit_octave_shift_direction(
            w,
            shift_type,
            placement,
            dir.payload_staff,
            *size,
            offset_div,
            *number,
        ),
        DirectionPayload::ArpeggioText {
            text,
            placement,
            font_style,
        } => emit_words_direction(
            w,
            text,
            placement,
            dir.payload_staff,
            font_style.as_deref(),
            offset_div,
        ),
    }
}

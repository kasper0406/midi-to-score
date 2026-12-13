//! MusicXML 3.1 DTD-compliant `<barline>` serialization (`bar-style` -> `ending` -> `repeat`).

use std::io;

use crate::planning::MeasureBarline;

use super::writer::XmlWriter;

/// Emit `<barline location="...">` with `bar-style`, `ending`, and `repeat` in exact DTD order.
pub fn emit_barline(w: &mut XmlWriter, barline: &MeasureBarline) -> io::Result<()> {
    w.start_tag("barline", &[("location", barline.location)])?;
    if let Some(style) = barline.bar_style {
        w.text_tag("bar-style", style)?;
    }
    if let Some((num, etype)) = barline.ending {
        w.empty_tag("ending", &[("number", num), ("type", etype)])?;
    }
    if let Some(rdir) = barline.repeat_dir {
        w.empty_tag("repeat", &[("direction", rdir)])?;
    }
    w.end_tag("barline")
}

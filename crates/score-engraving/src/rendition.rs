//! Description of one engraved rendition: what each printed measure holds, when it is played in
//! the recording, which clefs are in force, and (optionally) which source note each written note
//! comes from. Built from the planned document and the writer's note log, so it cannot disagree
//! with the MusicXML it accompanies.

use serde::{Deserialize, Serialize};

use score_domain::events::QuantizedNote;

use crate::interpretation::repeats::RepeatMapPayload;
use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::measure_map::MeasureMapEntry;
use crate::musicxml::WrittenNote;
use crate::planning::EngravingDocument;

/// Schema version of [`EngravingLayout`] as serialized at the C interface.
pub const ENGRAVING_LAYOUT_SCHEMA_VERSION: u32 = 1;

/// One time a printed measure is played in the recording.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurePass {
    /// 1 for the first time through, 2 for the repeat.
    pub pass_index: i32,
    /// The unfolded measure played on this pass.
    pub unfolded_measure: i32,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// One `<measure>` element of the document, in document order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrintedMeasure {
    /// The `number` attribute written (0 for a pickup).
    pub number: i32,
    /// `implicit="yes"` (pickup or a measure shorter than its time signature).
    pub implicit: bool,
    pub time_signature: String,
    /// Clef in force at the start of the measure on staff 1 and staff 2 (`"treble"` / `"bass"`).
    pub clefs: [String; 2],
    /// Unfolded measure whose notes are printed here.
    pub source_measure: i32,
    /// Every time this measure is played, in order (two entries inside a folded repeat).
    pub passes: Vec<MeasurePass>,
}

/// One pitched `<note>` element with the source note it was written from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutNote {
    /// 0-based position among the pitched `<note>` elements of the document.
    pub index: usize,
    /// 0-based index into [`EngravingLayout::printed_measures`].
    pub measure_index: usize,
    /// The containing measure's `number` attribute.
    pub measure: i32,
    pub staff: i32,
    pub voice: i32,
    /// Onset within the measure in `divisions` units (grace notes: the onset they precede).
    pub onset_div: i32,
    /// Written duration in `divisions` units (0 for grace notes).
    pub duration_div: i32,
    /// Sounding MIDI pitch.
    pub pitch: i32,
    pub step: String,
    pub alter: i32,
    pub octave: i32,
    pub grace: bool,
    pub chord: bool,
    pub tie_start: bool,
    pub tie_stop: bool,
    /// Index of the source note among the notes engraved for this rendition.
    pub note_index: Option<usize>,
    /// `note_id` of that source note (the score's note id).
    pub note_id: Option<String>,
}

/// Measures, timing and repeats of one engraving (see module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngravingLayout {
    pub schema_version: u32,
    /// MusicXML `<divisions>` per quarter note used by the document.
    pub divisions: i32,
    /// Whether any repeat is folded in this rendition.
    pub folded: bool,
    pub printed_measures: Vec<PrintedMeasure>,
    /// Unfolded measures of this rendition with their recording times.
    pub measure_map: Vec<MeasureMapEntry>,
    /// Repeat structure of this rendition (`folded: false` and no repeats when nothing is folded).
    pub repeat_map: RepeatMapPayload,
    /// Present only when notes were requested.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub notes: Option<Vec<LayoutNote>>,
}

/// Assemble the layout of `doc`. `written` is the writer's note log for the same document,
/// `notes` the note slice that was engraved, `repeat_map` the repeat payload the document was
/// planned with and `measure_map` the unfolded measure map of `notes`.
pub fn build_engraving_layout(
    doc: &EngravingDocument,
    written: Option<&[WrittenNote]>,
    notes: &[QuantizedNote],
    repeat_map: RepeatMapPayload,
    measure_map: Vec<MeasureMapEntry>,
) -> EngravingLayout {
    let folded = repeat_map.folded && !repeat_map.repeats.is_empty();
    let printed_measures = doc
        .measures
        .iter()
        .map(|m| {
            let from_repeats = if folded {
                repeat_map
                    .visual_measure_times
                    .iter()
                    .find(|v| v.visual_measure == m.measure_num)
                    .map(|v| {
                        v.passes
                            .iter()
                            .map(|p| MeasurePass {
                                pass_index: p.pass_index,
                                unfolded_measure: p.unfolded_measure,
                                start_sec: p.start_sec,
                                end_sec: p.end_sec,
                            })
                            .collect::<Vec<_>>()
                    })
            } else {
                None
            };
            let passes = from_repeats.unwrap_or_else(|| {
                measure_map
                    .iter()
                    .find(|e| e.measure == m.source_measure)
                    .map(|e| {
                        vec![MeasurePass {
                            pass_index: 1,
                            unfolded_measure: e.measure,
                            start_sec: e.start_sec,
                            end_sec: e.end_sec,
                        }]
                    })
                    .unwrap_or_default()
            });
            PrintedMeasure {
                number: m.measure_num,
                implicit: m.implicit,
                time_signature: m.time_sig.label(),
                clefs: [m.staff_clefs.0.clone(), m.staff_clefs.1.clone()],
                source_measure: m.source_measure,
                passes,
            }
        })
        .collect();

    let notes_out = written.map(|rows| {
        rows.iter()
            .enumerate()
            .map(|(index, w)| LayoutNote {
                index,
                measure_index: w.measure_index,
                measure: w.measure_number,
                staff: w.staff,
                voice: w.voice,
                onset_div: w.onset_div,
                duration_div: w.duration_div,
                pitch: w.pitch,
                step: w.step.clone(),
                alter: w.alter,
                octave: w.octave,
                grace: w.grace,
                chord: w.chord,
                tie_start: w.tie_start,
                tie_stop: w.tie_stop,
                note_index: w.source_index,
                note_id: w
                    .source_index
                    .and_then(|i| notes.get(i))
                    .map(|n| n.note_id.clone()),
            })
            .collect()
    });

    EngravingLayout {
        schema_version: ENGRAVING_LAYOUT_SCHEMA_VERSION,
        divisions: DIVISIONS_PER_QUARTER,
        folded,
        printed_measures,
        measure_map,
        repeat_map,
        notes: notes_out,
    }
}

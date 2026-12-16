//! Description of one engraved rendition: what each printed measure holds, when it is played in
//! the recording, which clefs are in force, and (optionally) which source note each written note
//! comes from. Built from the planned document and the writer's note log, so it cannot disagree
//! with the MusicXML it accompanies.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use score_domain::events::QuantizedNote;

use crate::interpretation::repeats::RepeatMapPayload;
use crate::interpretation::DIVISIONS_PER_QUARTER;
use crate::layout::measure_map::MeasureMapEntry;
use crate::musicxml::WrittenNote;
use crate::planning::EngravingDocument;

/// Schema version of [`EngravingLayout`] as serialized at the C interface.
pub const ENGRAVING_LAYOUT_SCHEMA_VERSION: u32 = 1;

/// One time a printed measure is played in the recording (the repeat map's own pass record:
/// `pass_index` 1 for the first time through, 2 for the repeat).
pub use crate::interpretation::repeats::RepeatPassTime as MeasurePass;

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
    /// Index of the source note in the score's notes (the notes this engraving was made from,
    /// in score-JSON order), matched by `note_id`; `None` if that id is empty or not unique there
    /// (engine scores always have unique ids).
    pub note_index: Option<usize>,
    /// `note_id` of the source note.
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
    /// Unfolded measures of this rendition with their recording times (empty without notes).
    pub measure_map: Vec<MeasureMapEntry>,
    /// Repeat structure of this rendition (`folded: false` and no repeats when nothing is folded).
    /// The repeat payload exactly as the engraving used it (the same payload the score stores).
    /// Its times come from the engraving's timing grid; `printed_measures[].passes` and
    /// `measure_map` use the measure map's times. The engine always engraves with one grid, so
    /// they agree; a Rust caller passing an explicit grid that differs from its timing grid gets
    /// each from its own grid.
    pub repeat_map: RepeatMapPayload,
    /// Present only when notes were requested.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub notes: Option<Vec<LayoutNote>>,
}

/// Assemble the layout of `doc`. `written` is the writer's note log for the same document,
/// `engraved` the note slice the writer's source indices refer to, `score_notes` the score's notes
/// (for `note_index`), `repeat_map` the repeat payload the document was planned with and
/// `measure_map` the unfolded measure map of `engraved`.
pub fn build_engraving_layout(
    doc: &EngravingDocument,
    written: Option<&[WrittenNote]>,
    engraved: &[QuantizedNote],
    score_notes: &[QuantizedNote],
    repeat_map: RepeatMapPayload,
    measure_map: Vec<MeasureMapEntry>,
) -> EngravingLayout {
    let folded = repeat_map.folded && !repeat_map.repeats.is_empty();
    // The repeat payload says which unfolded measures each printed measure plays (folded or
    // not); their times come from the measure map, so passes and measure map always agree (the
    // payload's own times are used only for measures the measure map does not list).
    let visual_passes: HashMap<i32, &[MeasurePass]> = repeat_map
        .visual_measure_times
        .iter()
        .map(|v| (v.visual_measure, v.passes.as_slice()))
        .collect();
    let mm_by_measure: HashMap<i32, &MeasureMapEntry> =
        measure_map.iter().map(|e| (e.measure, e)).collect();
    let printed_measures = doc
        .measures
        .iter()
        .map(|m| {
            let passes = match visual_passes.get(&m.measure_num) {
                Some(p) => p
                    .iter()
                    .map(|pass| match mm_by_measure.get(&pass.unfolded_measure) {
                        Some(e) => MeasurePass {
                            start_sec: e.start_sec,
                            end_sec: e.end_sec,
                            ..pass.clone()
                        },
                        None => pass.clone(),
                    })
                    .collect(),
                None => mm_by_measure
                    .get(&m.source_measure)
                    .map(|e| {
                        vec![MeasurePass {
                            pass_index: 1,
                            unfolded_measure: e.measure,
                            start_sec: e.start_sec,
                            end_sec: e.end_sec,
                        }]
                    })
                    .unwrap_or_default(),
            };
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
        // Index by id; an id that is empty or not unique among the score's notes resolves to no
        // index rather than to an arbitrary one of its notes.
        let mut score_index: HashMap<&str, Option<usize>> = HashMap::new();
        for (i, n) in score_notes.iter().enumerate() {
            score_index
                .entry(n.note_id.as_str())
                .and_modify(|slot| *slot = None)
                .or_insert(Some(i));
        }
        score_index.remove("");
        rows.iter()
            .enumerate()
            .map(|(index, w)| {
                let note_id = w
                    .source_index
                    .and_then(|i| engraved.get(i))
                    .map(|n| n.note_id.clone());
                let note_index = note_id
                    .as_deref()
                    .and_then(|id| score_index.get(id).copied().flatten());
                LayoutNote {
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
                    note_index,
                    note_id,
                }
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

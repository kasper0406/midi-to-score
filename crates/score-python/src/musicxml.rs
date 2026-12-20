//! PyO3 wrappers exposing `score-engraving` MusicXML 3.1 layout, notation, interpretation, planning, and streaming writer.

use std::collections::{BTreeMap, HashMap};

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyBytes, PyDict, PyMapping, PySequence, PyString};

use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::locks::UserOverrideLock;
use score_domain::metre::MetreSegment;
use score_engraving::interpretation::clefs::{
    clef_xml_spec, estimate_clef_segments as rs_estimate_clef_segments,
    estimate_clef_segments_from_records as rs_estimate_clef_segments_from_records,
    ledger_lines as rs_ledger_lines, sweepline_interval_costs as rs_sweepline_interval_costs,
    validate_clef_segments as rs_validate_clef_segments, ClefEstimationConfig,
};
use score_engraving::interpretation::ornaments::{BeatGridContext, RolledChordConfig};
use score_engraving::interpretation::ottava::ClefSegment;
use score_engraving::interpretation::tempo::{
    estimate_tempo_segments as rs_estimate_tempo_segments,
    format_sound_tempo as rs_format_sound_tempo, metronome_beat_unit as rs_metronome_beat_unit,
    resolve_tempo_by_measure_with as rs_resolve_tempo_by_measure_with,
};
use score_engraving::layout::bar_positions::GridInput;
use score_engraving::layout::measure_map::build_measure_map_with as rs_build_measure_map_with;
use score_engraving::layout::measures::{
    build_measure_layout as rs_build_measure_layout, LayoutMetadata, UnfoldedLayout,
};
use score_engraving::layout::metre::{
    key_for_bar as rs_key_for_bar,
    sync_time_sig_for_measure_length as rs_sync_time_sig_for_measure_length,
    time_sig_for_bar as rs_time_sig_for_bar,
};
use score_engraving::musicxml::write_musicxml;
use score_engraving::notation::accidentals::step_to_diatonic;
use score_engraving::notation::chord_records::{
    build_reconciled_chord_records as rs_build_reconciled_chord_records,
    build_reconciled_qnotes_for_layout as rs_build_reconciled_qnotes_for_layout, ChordRecord,
    RecordsByMsv,
};
use score_engraving::notation::grace::{GraceByMsv, MeasureGraceNote};
use score_engraving::notation::rests::decompose_span_for_metre as rs_decompose_span_for_metre;
use score_engraving::notation::split::{split_notes_into_measures as rs_split_notes_into_measures, MeasureNoteSeg};
use score_engraving::planning::{
    apply_arpeggio_detection_with, build_engraving_document_with, reconcile_arpeggios_for_osmd,
    EngravingInput, RepeatMapSpec, RepeatSectionSpec,
};

type SegTuple = (
    (i32, i32, i32, i32, i32, String, i32, i32, i32),
    (i32, i32, bool, bool, Option<String>, bool, Option<String>, Option<i32>),
);

type QNoteTuple = (
    (String, i32, f64, f64, i32, f64, f64, f64, f64, i32),
    (f64, i32, i32, i32, String, i32, i32, bool, bool, bool),
);

type ArpAdjTuple = (usize, f64, f64, f64, f64, i32, f64, i32);

fn extract_f64_seq(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq);
    }
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a 1D numeric sequence"))
    })? {
        out.push(item?.extract::<f64>()?);
    }
    Ok(out)
}

fn extract_usize_seq(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr
            .as_array()
            .iter()
            .filter(|&&v| v >= 0)
            .map(|&v| v as usize)
            .collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr
            .as_array()
            .iter()
            .filter(|&&v| v >= 0)
            .map(|&v| v as usize)
            .collect());
    }
    if let Ok(seq) = obj.extract::<Vec<isize>>() {
        return Ok(seq.into_iter().filter(|&v| v >= 0).map(|v| v as usize).collect());
    }
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!("{name} must be an integer sequence"))
    })? {
        let v = item?.extract::<isize>()?;
        if v >= 0 {
            out.push(v as usize);
        }
    }
    Ok(out)
}

fn parse_ts_string(s: &str) -> PyResult<TimeSignature> {
    let parts: Vec<&str> = s.trim().split('/').collect();
    if parts.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "Invalid time signature string: {s:?}"
        )));
    }
    let num: i32 = parts[0]
        .trim()
        .parse()
        .map_err(|_| PyValueError::new_err(format!("Invalid time signature string: {s:?}")))?;
    let den: i32 = parts[1]
        .trim()
        .parse()
        .map_err(|_| PyValueError::new_err(format!("Invalid time signature string: {s:?}")))?;
    Ok(TimeSignature {
        numerator: num,
        denominator: den,
    })
}

fn extract_pair_i32(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(i32, i32)> {
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2-element sequence")))?
        .collect::<PyResult<_>>()?;
    if items.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 2, got {}",
            items.len()
        )));
    }
    Ok((items[0].extract::<i32>()?, items[1].extract::<i32>()?))
}

fn extract_ts(obj: &Bound<'_, PyAny>) -> PyResult<TimeSignature> {
    if let Ok(s) = obj.extract::<String>() {
        return parse_ts_string(&s);
    }
    let py = obj.py();
    if let (Ok(num), Ok(den)) = (
        obj.getattr(intern!(py, "numerator")).and_then(|v| v.extract::<i32>()),
        obj.getattr(intern!(py, "denominator")).and_then(|v| v.extract::<i32>()),
    ) {
        return Ok(TimeSignature {
            numerator: num,
            denominator: den,
        });
    }
    if let Ok((num, den)) = extract_pair_i32(obj, "TimeSignature") {
        return Ok(TimeSignature {
            numerator: num,
            denominator: den,
        });
    }
    Err(PyValueError::new_err("Invalid TimeSignature object"))
}

fn extract_opt_int_not_bool(obj: &Bound<'_, PyAny>) -> Option<i32> {
    if obj.is_none() || obj.is_instance_of::<PyBool>() {
        return None;
    }
    obj.extract::<i32>().ok()
}

fn extract_qnotes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<QuantizedNote>> {
    let a_id = intern!(py, "note_id");
    let a_pitch = intern!(py, "pitch");
    let a_on_s = intern!(py, "onset_sec");
    let a_off_s = intern!(py, "offset_sec");
    let a_vel = intern!(py, "velocity");
    let a_on_b = intern!(py, "onset_beat");
    let a_dur_b = intern!(py, "duration_beat");
    let a_on_q = intern!(py, "onset_quarter");
    let a_dur_q = intern!(py, "duration_quarter");
    let a_meas = intern!(py, "measure");
    let a_bim = intern!(py, "beat_in_measure");
    let a_sub = intern!(py, "subdivision");
    let a_staff = intern!(py, "staff");
    let a_voice = intern!(py, "voice");
    let a_step = intern!(py, "step");
    let a_alter = intern!(py, "alter");
    let a_oct = intern!(py, "octave");
    let a_grace = intern!(py, "is_grace");
    let a_stacc = intern!(py, "is_staccato");
    let a_ped = intern!(py, "under_pedal");

    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let step_raw = obj.getattr(a_step).ok().and_then(|v| v.extract::<String>().ok());
        let alter_raw = obj.getattr(a_alter).ok().and_then(|v| extract_opt_int_not_bool(&v));
        let oct_raw = obj.getattr(a_oct).ok().and_then(|v| extract_opt_int_not_bool(&v));
        let (step, alter, octave) = match (step_raw, alter_raw, oct_raw) {
            (Some(s), Some(a), Some(o)) if (-2..=2).contains(&a) => (s, a, o),
            _ => (String::new(), 999, 0),
        };
        let is_grace = obj
            .getattr(a_grace)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        let is_staccato = obj
            .getattr(a_stacc)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        let under_pedal = obj
            .getattr(a_ped)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);

        out.push(QuantizedNote {
            note_id: obj.getattr(a_id)?.extract()?,
            pitch: obj.getattr(a_pitch)?.extract()?,
            onset_sec: obj.getattr(a_on_s)?.extract()?,
            offset_sec: obj.getattr(a_off_s)?.extract()?,
            velocity: obj.getattr(a_vel)?.extract()?,
            onset_beat: obj.getattr(a_on_b)?.extract()?,
            duration_beat: obj.getattr(a_dur_b)?.extract()?,
            onset_quarter: obj.getattr(a_on_q)?.extract()?,
            duration_quarter: obj.getattr(a_dur_q)?.extract()?,
            measure: obj.getattr(a_meas)?.extract()?,
            beat_in_measure: obj.getattr(a_bim)?.extract()?,
            subdivision: obj.getattr(a_sub)?.extract()?,
            staff: obj.getattr(a_staff)?.extract()?,
            voice: obj.getattr(a_voice)?.extract()?,
            step,
            alter,
            octave,
            is_grace,
            is_staccato,
            under_pedal,
        });
    }
    Ok(out)
}

fn extract_pedals(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<PedalLine>> {
    let a_on_b = intern!(py, "onset_beat");
    let a_off_b = intern!(py, "offset_beat");
    let a_on_q = intern!(py, "onset_quarter");
    let a_off_q = intern!(py, "offset_quarter");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let on_q: f64 = obj.getattr(a_on_q)?.extract()?;
        let off_q: f64 = obj.getattr(a_off_q)?.extract()?;
        let on_b: f64 = obj
            .getattr(a_on_b)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(on_q);
        let off_b: f64 = obj
            .getattr(a_off_b)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(off_q);
        out.push(PedalLine {
            onset_beat: on_b,
            offset_beat: off_b,
            onset_quarter: on_q,
            offset_quarter: off_q,
        });
    }
    Ok(out)
}

fn is_custom_beat_grid_obj(py: Python<'_>, grid: &Bound<'_, PyAny>) -> bool {
    let Ok(tp) = grid.get_type().name() else {
        return false;
    };
    let name = tp.to_string();
    if name == "BeatGrid" || name == "BeatGridV2" {
        return false;
    }
    grid.getattr(intern!(py, "beat_to_sec"))
        .ok()
        .is_some_and(|m| m.is_callable())
}

fn try_extract_beat_grid_v2(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<BeatGridV2>> {
    if obj.is_none() {
        return Ok(None);
    }
    let has_q2b = obj.hasattr(intern!(py, "quarter_to_beat")).unwrap_or(false)
        || obj.hasattr(intern!(py, "beat_to_quarter")).unwrap_or(false);
    let has_ms = obj.hasattr(intern!(py, "metre_segments")).unwrap_or(false);
    let has_dbs = obj.hasattr(intern!(py, "downbeat_indices")).unwrap_or(false);
    let has_beats = obj.hasattr(intern!(py, "beats_sec")).unwrap_or(false);
    if !(has_q2b && has_ms && has_dbs && has_beats) {
        return Ok(None);
    }

    let beats_sec = extract_f64_seq(&obj.getattr(intern!(py, "beats_sec"))?, "beats_sec")?;
    let downbeat_indices = extract_usize_seq(
        &obj.getattr(intern!(py, "downbeat_indices"))?,
        "downbeat_indices",
    )?;
    let raw_ms = obj.getattr(intern!(py, "metre_segments"))?;
    let mut metre_segments = Vec::new();
    for seg_item in raw_ms.try_iter()? {
        let seg = seg_item?;
        metre_segments.push(MetreSegment {
            start_bar: seg.getattr(intern!(py, "start_bar"))?.extract()?,
            end_bar: seg.getattr(intern!(py, "end_bar"))?.extract()?,
            pulse_grouping_id: seg.getattr(intern!(py, "pulse_grouping_id"))?.extract()?,
            written_ts_id: seg.getattr(intern!(py, "written_ts_id"))?.extract()?,
            quarters_per_beat: seg.getattr(intern!(py, "quarters_per_beat"))?.extract()?,
            runner_up_ts_id: seg
                .getattr(intern!(py, "runner_up_ts_id"))
                .ok()
                .and_then(|v| if v.is_none() { None } else { v.extract().ok() }),
            ts_margin: seg
                .getattr(intern!(py, "ts_margin"))
                .ok()
                .and_then(|v| v.extract().ok())
                .unwrap_or(0.0),
        });
    }
    let pickup_beats: usize = obj
        .getattr(intern!(py, "pickup_beats"))
        .ok()
        .and_then(|v| v.extract::<isize>().ok())
        .unwrap_or(0)
        .max(0) as usize;
    let tempo_bpm_median: f64 = obj
        .getattr(intern!(py, "tempo_bpm_median"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or(120.0);
    let beat_confidences: Vec<f64> = obj
        .getattr(intern!(py, "beat_confidences"))
        .ok()
        .and_then(|v| extract_f64_seq(&v, "beat_confidences").ok())
        .unwrap_or_default();

    Ok(Some(BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        metre_segments,
        pickup_beats,
        tempo_bpm_median,
        beat_confidences,
        Vec::<UserOverrideLock>::new(),
        BTreeMap::new(),
    )))
}

struct OwnedGridData {
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    time_signature: TimeSignature,
    pickup_beats: usize,
    tempo_bpm_median: f64,
    grid_v2: Option<BeatGridV2>,
}

impl OwnedGridData {
    fn as_input(&self) -> GridInput<'_> {
        GridInput {
            beats_sec: &self.beats_sec,
            downbeat_indices: &self.downbeat_indices,
            time_signature: self.time_signature,
            pickup_beats: self.pickup_beats,
            tempo_bpm_median: self.tempo_bpm_median,
            grid_v2: self.grid_v2.as_ref(),
        }
    }
}

fn extract_owned_grid(py: Python<'_>, grid: &Bound<'_, PyAny>) -> PyResult<OwnedGridData> {
    let beats_sec = match grid.getattr(intern!(py, "beats_sec")) {
        Ok(b) if !b.is_none() => extract_f64_seq(&b, "beats_sec")?,
        _ => Vec::new(),
    };
    let downbeat_indices = match grid.getattr(intern!(py, "downbeat_indices")) {
        Ok(d) if !d.is_none() => extract_usize_seq(&d, "downbeat_indices")?,
        _ => Vec::new(),
    };
    let grid_v2 = try_extract_beat_grid_v2(py, grid)?;
    let time_signature = match grid.getattr(intern!(py, "time_signature")) {
        Ok(ts_obj) if !ts_obj.is_none() => extract_ts(&ts_obj)?,
        _ => grid_v2
            .as_ref()
            .map(|gv2| gv2.time_signature())
            .unwrap_or(TimeSignature {
                numerator: 4,
                denominator: 4,
            }),
    };
    let pickup_beats = grid
        .getattr(intern!(py, "pickup_beats"))
        .ok()
        .and_then(|v| v.extract::<isize>().ok())
        .unwrap_or(0)
        .max(0) as usize;
    let tempo_bpm_median = grid
        .getattr(intern!(py, "tempo_bpm_median"))
        .ok()
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(120.0);

    Ok(OwnedGridData {
        beats_sec,
        downbeat_indices,
        time_signature,
        pickup_beats,
        tempo_bpm_median,
        grid_v2,
    })
}

struct OwnedLayoutMeta {
    metre_segments: Option<Vec<(i32, i32, TimeSignature)>>,
    metre_qpb_segments: Option<Vec<(i32, i32, f64)>>,
    pickup_quarters: Option<f64>,
    bar_start_quarters: Option<Vec<f64>>,
    explicit_grid_v2: Option<BeatGridV2>,
    key_segments: Option<Vec<(i32, i32, i32, String)>>,
    tempo_segments: Option<Vec<(i32, i32, f64)>>,
    note_ottava_probs: Option<HashMap<String, [f64; 3]>>,
}

impl OwnedLayoutMeta {
    fn as_layout_meta(&self) -> LayoutMetadata<'_> {
        LayoutMetadata {
            metre_segments: self.metre_segments.as_deref(),
            metre_qpb_segments: self.metre_qpb_segments.as_deref(),
            pickup_quarters: self.pickup_quarters,
            bar_start_quarters: self.bar_start_quarters.as_deref(),
        }
    }
}

fn extract_meta_and_grid<'py>(
    py: Python<'py>,
    result: &Bound<'py, PyAny>,
    explicit_grid_v2_obj: Option<&Bound<'py, PyAny>>,
    apply_explicit_v2_to_layout: bool,
) -> PyResult<(
    OwnedGridData,
    OwnedLayoutMeta,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
)> {
    let grid_obj = result.getattr(intern!(py, "beat_grid"))?;
    let mut owned_grid = extract_owned_grid(py, &grid_obj)?;
    let custom_cb = if is_custom_beat_grid_obj(py, &grid_obj) {
        Some(grid_obj.clone())
    } else {
        None
    };

    let meta_obj = result.getattr(intern!(py, "metadata")).ok();
    let meta_dict = meta_obj
        .as_ref()
        .and_then(|m| m.downcast::<PyDict>().ok());

    let mut result_gv2_py: Option<Bound<'py, PyAny>> = None;
    if let Some(d) = meta_dict {
        if let Some(g) = d.get_item(intern!(py, "beat_grid_v2"))? {
            if !g.is_none() {
                result_gv2_py = Some(g);
            }
        }
    }
    if result_gv2_py.is_none()
        && (grid_obj.hasattr(intern!(py, "beat_to_quarter")).unwrap_or(false)
            || grid_obj.hasattr(intern!(py, "quarter_to_beat")).unwrap_or(false))
        && grid_obj.hasattr(intern!(py, "metre_segments")).unwrap_or(false)
    {
        result_gv2_py = Some(grid_obj.clone());
    }

    let explicit_opt = explicit_grid_v2_obj.filter(|g| !g.is_none()).cloned();
    let sec_gv2_py = explicit_opt.clone().or_else(|| result_gv2_py.clone());
    let layout_gv2_py = if apply_explicit_v2_to_layout {
        sec_gv2_py.as_ref()
    } else {
        result_gv2_py.as_ref()
    };

    if owned_grid.grid_v2.is_none() {
        if let Some(lg) = layout_gv2_py {
            owned_grid.grid_v2 = try_extract_beat_grid_v2(py, lg)?;
        }
    }
    let explicit_grid_v2 = match sec_gv2_py.as_ref() {
        Some(g) => try_extract_beat_grid_v2(py, g)?,
        None => None,
    };

    let mut metre_segments: Option<Vec<(i32, i32, TimeSignature)>> = None;
    let mut metre_qpb_segments: Option<Vec<(i32, i32, f64)>> = None;
    let mut pickup_quarters: Option<f64> = None;
    let mut bar_start_quarters: Option<Vec<f64>> = None;
    let mut key_segments: Option<Vec<(i32, i32, i32, String)>> = None;
    let mut tempo_segments: Option<Vec<(i32, i32, f64)>> = None;
    let mut note_ottava_probs: Option<HashMap<String, [f64; 3]>> = None;

    if let Some(d) = meta_dict {
        if let Some(raw_ms) = d.get_item(intern!(py, "metre_segments"))? {
            if !raw_ms.is_none() {
                let mut vec = Vec::new();
                for item in raw_ms.try_iter()? {
                    let seq = item?;
                    let it: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
                    if it.len() != 3 {
                        return Err(PyValueError::new_err(
                            "metre_segments item must have 3 entries",
                        ));
                    }
                    vec.push((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        extract_ts(&it[2])?,
                    ));
                }
                if !vec.is_empty() {
                    metre_segments = Some(vec);
                }
            }
        }
        if let Some(raw_qs) = d.get_item(intern!(py, "metre_qpb_segments"))? {
            if !raw_qs.is_none() {
                let mut vec = Vec::new();
                for item in raw_qs.try_iter()? {
                    let seq = item?;
                    let it: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
                    if it.len() != 3 {
                        return Err(PyValueError::new_err(
                            "metre_qpb_segments item must have 3 entries",
                        ));
                    }
                    vec.push((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        it[2].extract::<f64>()?.max(0.0625),
                    ));
                }
                if !vec.is_empty() {
                    metre_qpb_segments = Some(vec);
                }
            }
        }
        if let Some(pq) = d.get_item(intern!(py, "pickup_quarters"))? {
            if !pq.is_none() {
                pickup_quarters = Some(pq.extract::<f64>()?);
            }
        }
        if let Some(bs) = d.get_item(intern!(py, "bar_start_quarters"))? {
            if !bs.is_none() && !bs.is_instance_of::<PyString>() && !bs.is_instance_of::<pyo3::types::PyBytes>() {
                bar_start_quarters = Some(extract_f64_seq(&bs, "bar_start_quarters")?);
            }
        }
        if let Some(ks) = d.get_item(intern!(py, "key_segments"))? {
            if !ks.is_none() {
                let mut vec = Vec::new();
                for item in ks.try_iter()? {
                    let seq = item?;
                    let it: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
                    if it.len() != 4 {
                        return Err(PyValueError::new_err(
                            "key_segments item must have 4 entries",
                        ));
                    }
                    vec.push((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        it[2].extract::<i32>()?,
                        it[3].extract::<String>()?,
                    ));
                }
                if !vec.is_empty() {
                    key_segments = Some(vec);
                }
            }
        }
        if let Some(ts) = d.get_item(intern!(py, "tempo_segments"))? {
            if !ts.is_none() {
                let mut vec = Vec::new();
                for item in ts.try_iter()? {
                    let seq = item?;
                    let it: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
                    if it.len() != 3 {
                        return Err(PyValueError::new_err(
                            "tempo_segments item must have 3 entries",
                        ));
                    }
                    vec.push((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        it[2].extract::<f64>()?,
                    ));
                }
                if !vec.is_empty() {
                    tempo_segments = Some(vec);
                }
            }
        }
        if let Some(nop) = d.get_item(intern!(py, "note_ottava_probs"))? {
            if note_ottava_probs.is_none() && !nop.is_none() {
                if let Ok(m) = nop.downcast::<PyMapping>() {
                    let mut out = HashMap::new();
                    for item in m.items()?.iter() {
                        let (nid, vals): (String, [f64; 3]) = item.extract()?;
                        out.insert(nid, vals);
                    }
                    if !out.is_empty() {
                        note_ottava_probs = Some(out);
                    }
                }
            }
        }
    }

    if let Ok(res_nop) = result.getattr(intern!(py, "note_ottava_probs")) {
        if !res_nop.is_none() {
            if let Ok(m) = res_nop.downcast::<PyMapping>() {
                let mut out = HashMap::new();
                for item in m.items()?.iter() {
                    let (nid, vals): (String, [f64; 3]) = item.extract()?;
                    out.insert(nid, vals);
                }
                if !out.is_empty() {
                    note_ottava_probs = Some(out);
                }
            }
        }
    }

    if metre_segments.is_none() {
        if let Some(g2) = layout_gv2_py {
            if let Ok(mts) = g2.call_method0(intern!(py, "measure_time_signatures")) {
                if !mts.is_none() {
                    let mut vec = Vec::new();
                    for item in mts.try_iter()? {
                        let seq = item?;
                        let it: Vec<Bound<'_, PyAny>> =
                            seq.try_iter()?.collect::<PyResult<_>>()?;
                        if it.len() == 3 {
                            vec.push((
                                it[0].extract::<i32>()?,
                                it[1].extract::<i32>()?,
                                extract_ts(&it[2])?,
                            ));
                        }
                    }
                    if !vec.is_empty() {
                        metre_segments = Some(vec);
                    }
                }
            }
        }
    }

    let sec_custom_cb = if let Some(ref sg) = sec_gv2_py {
        if is_custom_beat_grid_obj(py, sg) {
            Some(sg.clone())
        } else {
            None
        }
    } else {
        custom_cb
    };

    Ok((
        owned_grid,
        OwnedLayoutMeta {
            metre_segments,
            metre_qpb_segments,
            pickup_quarters,
            bar_start_quarters,
            explicit_grid_v2,
            key_segments,
            tempo_segments,
            note_ottava_probs,
        },
        sec_gv2_py,
        sec_custom_cb,
    ))
}

fn seg_to_tuple(seg: &MeasureNoteSeg) -> SegTuple {
    (
        (
            seg.measure,
            seg.onset_div,
            seg.global_onset_div,
            seg.dur_div,
            seg.pitch,
            seg.step.clone(),
            seg.alter,
            seg.octave,
            seg.staff,
        ),
        (
            seg.voice,
            seg.tie_group_id,
            seg.tie_start,
            seg.tie_stop,
            seg.accidental.map(str::to_string),
            seg.staccato,
            seg.arpeggiate_dir.clone(),
            seg.arpeggiate_group_id,
        ),
    )
}

fn intern_accidental(s: Option<&str>) -> Option<&'static str> {
    match s {
        Some("flat-flat") => Some("flat-flat"),
        Some("flat") => Some("flat"),
        Some("natural") => Some("natural"),
        Some("sharp") => Some("sharp"),
        Some("double-sharp") => Some("double-sharp"),
        _ => None,
    }
}

fn seg_from_py(obj: &Bound<'_, PyAny>) -> PyResult<MeasureNoteSeg> {
    if let Ok((a, b)) = obj.extract::<SegTuple>() {
        return Ok(MeasureNoteSeg {
            measure: a.0,
            onset_div: a.1,
            global_onset_div: a.2,
            dur_div: a.3,
            pitch: a.4,
            step: a.5,
            alter: a.6,
            octave: a.7,
            staff: a.8,
            voice: b.0,
            tie_group_id: b.1,
            tie_start: b.2,
            tie_stop: b.3,
            accidental: intern_accidental(b.4.as_deref()),
            staccato: b.5,
            arpeggiate_dir: b.6,
            arpeggiate_group_id: b.7,
        });
    }
    let py = obj.py();
    let acc: Option<String> = obj.getattr(intern!(py, "accidental"))?.extract()?;
    Ok(MeasureNoteSeg {
        measure: obj.getattr(intern!(py, "measure"))?.extract()?,
        onset_div: obj.getattr(intern!(py, "onset_div"))?.extract()?,
        global_onset_div: obj.getattr(intern!(py, "global_onset_div"))?.extract()?,
        dur_div: obj.getattr(intern!(py, "dur_div"))?.extract()?,
        pitch: obj.getattr(intern!(py, "pitch"))?.extract()?,
        step: obj.getattr(intern!(py, "step"))?.extract()?,
        alter: obj.getattr(intern!(py, "alter"))?.extract()?,
        octave: obj.getattr(intern!(py, "octave"))?.extract()?,
        staff: obj.getattr(intern!(py, "staff"))?.extract()?,
        voice: obj.getattr(intern!(py, "voice"))?.extract()?,
        tie_group_id: obj.getattr(intern!(py, "tie_group_id"))?.extract()?,
        tie_start: obj.getattr(intern!(py, "tie_start"))?.extract()?,
        tie_stop: obj.getattr(intern!(py, "tie_stop"))?.extract()?,
        accidental: intern_accidental(acc.as_deref()),
        staccato: obj.getattr(intern!(py, "staccato"))?.extract()?,
        arpeggiate_dir: obj.getattr(intern!(py, "arpeggiate_dir"))?.extract()?,
        arpeggiate_group_id: obj.getattr(intern!(py, "arpeggiate_group_id"))?.extract()?,
    })
}

fn extract_unfolded_layout(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<UnfoldedLayout> {
    let first_measure: i32 = obj.getattr(intern!(py, "first_measure"))?.extract()?;
    let last_measure: i32 = obj.getattr(intern!(py, "last_measure"))?.extract()?;
    let starts: BTreeMap<i32, i32> = obj.getattr(intern!(py, "starts"))?.extract()?;
    let ends: BTreeMap<i32, i32> = obj.getattr(intern!(py, "ends"))?.extract()?;
    let total_divs: i32 = obj.getattr(intern!(py, "total_divs"))?.extract()?;
    let pickup_phase_div: i32 = obj
        .getattr(intern!(py, "pickup_phase_div"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or(0);

    let ts_dict = obj.getattr(intern!(py, "time_sigs"))?;
    let ts_map = ts_dict.downcast::<PyDict>()?;
    let mut time_sigs = BTreeMap::new();
    for (k, v) in ts_map.iter() {
        time_sigs.insert(k.extract::<i32>()?, extract_ts(&v)?);
    }

    let beat_divs: BTreeMap<i32, i32> = obj
        .getattr(intern!(py, "beat_divs"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() })
        .unwrap_or_default();
    let tempo_qpb: BTreeMap<i32, f64> = obj
        .getattr(intern!(py, "tempo_qpb"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() })
        .unwrap_or_default();
    let grid_qpb: BTreeMap<i32, f64> = obj
        .getattr(intern!(py, "grid_qpb"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() })
        .unwrap_or_default();

    Ok(UnfoldedLayout {
        first_measure,
        last_measure,
        starts,
        ends,
        time_sigs,
        total_divs,
        beat_divs,
        tempo_qpb,
        grid_qpb,
        pickup_phase_div,
    })
}

fn extract_records_by_msv(obj: &Bound<'_, PyAny>) -> PyResult<RecordsByMsv> {
    let dict = obj.downcast::<PyDict>()?;
    let mut out = BTreeMap::new();
    for (k, v) in dict.iter() {
        let key: (i32, i32, i32) = k.extract()?;
        let mut recs = Vec::new();
        for rec_item in v.try_iter()? {
            let rec_seq = rec_item?;
            let items: Vec<Bound<'_, PyAny>> = rec_seq.try_iter()?.collect::<PyResult<_>>()?;
            if items.len() != 3 {
                return Err(PyValueError::new_err(
                    "chord record entry must be (on_d, dur_d, segs)",
                ));
            }
            let on_d: i32 = items[0].extract()?;
            let dur_d: i32 = items[1].extract()?;
            let mut segs = Vec::new();
            for s in items[2].try_iter()? {
                segs.push(seg_from_py(&s?)?);
            }
            recs.push(ChordRecord {
                onset_div: on_d,
                dur_div: dur_d,
                notes: segs,
            });
        }
        out.insert(key, recs);
    }
    Ok(out)
}

fn extract_grace_by_msv(obj: &Bound<'_, PyAny>) -> PyResult<GraceByMsv> {
    if obj.is_none() {
        return Ok(BTreeMap::new());
    }
    let py = obj.py();
    let dict = obj.downcast::<PyDict>()?;
    let mut out = BTreeMap::new();
    for (k, v) in dict.iter() {
        let key: (i32, i32, i32) = k.extract()?;
        let gmap_dict = v.downcast::<PyDict>()?;
        let mut gmap = BTreeMap::new();
        for (gk, gv) in gmap_dict.iter() {
            let onset = gk.extract::<i32>()?;
            let mut glist = Vec::new();
            for gitem in gv.try_iter()? {
                let g = gitem?;
                let acc: Option<String> = g.getattr(intern!(py, "accidental"))?.extract()?;
                glist.push(MeasureGraceNote {
                    measure: g.getattr(intern!(py, "measure"))?.extract()?,
                    onset_div: g.getattr(intern!(py, "onset_div"))?.extract()?,
                    global_onset_div: g.getattr(intern!(py, "global_onset_div"))?.extract()?,
                    onset_sec: g.getattr(intern!(py, "onset_sec"))?.extract()?,
                    pitch: g.getattr(intern!(py, "pitch"))?.extract()?,
                    step: g.getattr(intern!(py, "step"))?.extract()?,
                    alter: g.getattr(intern!(py, "alter"))?.extract()?,
                    octave: g.getattr(intern!(py, "octave"))?.extract()?,
                    staff: g.getattr(intern!(py, "staff"))?.extract()?,
                    voice: g.getattr(intern!(py, "voice"))?.extract()?,
                    order_idx: g.getattr(intern!(py, "order_idx"))?.extract()?,
                    accidental: intern_accidental(acc.as_deref()),
                });
            }
            gmap.insert(onset, glist);
        }
        out.insert(key, gmap);
    }
    Ok(out)
}

pub(crate) fn parse_clef_segments_metadata_raw(
    raw_clef_segs: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<i32, Vec<ClefSegment>>> {
    if raw_clef_segs.is_none() {
        return Ok(BTreeMap::new());
    }
    let mapping = raw_clef_segs.downcast::<PyMapping>().map_err(|_| {
        PyValueError::new_err(
            "metadata['clef_segments'] must be a mapping of staff (1 or 2) to segment lists",
        )
    })?;

    let mut parsed_by_staff: BTreeMap<i32, Vec<ClefSegment>> = BTreeMap::new();
    for entry in mapping.items()?.iter() {
        let (raw_staff, raw_segs) = entry.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        if raw_staff.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "Invalid staff key in clef_segments: {}",
                raw_staff.repr()?
            )));
        }
        let staff = if let Ok(s_int) = raw_staff.extract::<i32>() {
            if s_int == 1 || s_int == 2 {
                s_int
            } else {
                return Err(PyValueError::new_err(format!(
                    "Invalid staff key in clef_segments: {} (expected 1 or 2)",
                    raw_staff.repr()?
                )));
            }
        } else if let Ok(s_str) = raw_staff.extract::<String>() {
            if s_str == "1" {
                1
            } else if s_str == "2" {
                2
            } else {
                return Err(PyValueError::new_err(format!(
                    "Invalid staff key in clef_segments: {} (expected 1 or 2)",
                    raw_staff.repr()?
                )));
            }
        } else {
            return Err(PyValueError::new_err(format!(
                "Invalid staff key in clef_segments: {} (expected 1 or 2)",
                raw_staff.repr()?
            )));
        };

        if parsed_by_staff.contains_key(&staff) {
            return Err(PyValueError::new_err(format!(
                "Duplicate staff key in clef_segments for staff {staff}"
            )));
        }

        if raw_segs.is_instance_of::<PyString>()
            || raw_segs.is_instance_of::<PyBytes>()
            || raw_segs.downcast::<PySequence>().is_err()
        {
            return Err(PyValueError::new_err(format!(
                "clef_segments[{staff}] must be a non-empty sequence of (start, end, clef)"
            )));
        }
        let seq = raw_segs.downcast::<PySequence>()?;
        if seq.len()? == 0 {
            return Err(PyValueError::new_err(format!(
                "clef_segments[{staff}] must be a non-empty sequence of (start, end, clef)"
            )));
        }

        let mut segs = Vec::with_capacity(seq.len()?);
        for idx in 0..seq.len()? {
            let item = seq.get_item(idx)?;
            if item.is_instance_of::<PyString>()
                || item.is_instance_of::<PyBytes>()
                || item.downcast::<PySequence>().is_err()
            {
                return Err(PyValueError::new_err(format!(
                    "clef_segments[{staff}][{idx}] must be a 3-tuple (start_bar, end_bar, clef)"
                )));
            }
            let item_seq = item.downcast::<PySequence>()?;
            if item_seq.len()? != 3 {
                return Err(PyValueError::new_err(format!(
                    "clef_segments[{staff}][{idx}] must be a 3-tuple (start_bar, end_bar, clef)"
                )));
            }
            let s_obj = item_seq.get_item(0)?;
            let e_obj = item_seq.get_item(1)?;
            let l_obj = item_seq.get_item(2)?;
            if s_obj.is_instance_of::<PyBool>()
                || e_obj.is_instance_of::<PyBool>()
                || s_obj.extract::<i32>().is_err()
                || e_obj.extract::<i32>().is_err()
            {
                return Err(PyValueError::new_err(format!(
                    "clef_segments[{staff}][{idx}] bar bounds must be ints, got ({}, {})",
                    s_obj.repr()?,
                    e_obj.repr()?
                )));
            }
            let s_b = s_obj.extract::<i32>()?;
            let e_b = e_obj.extract::<i32>()?;
            if s_b < 0 || e_b <= s_b {
                return Err(PyValueError::new_err(format!(
                    "clef_segments[{staff}][{idx}] must satisfy 0 <= start < end, got ({s_b}, {e_b})"
                )));
            }
            let label = match l_obj.extract::<String>() {
                Ok(lbl) if clef_xml_spec(&lbl).is_some() => lbl,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "clef_segments[{staff}][{idx}] clef must be 'treble' or 'bass', got {}",
                        l_obj.repr()?
                    )));
                }
            };
            if idx == 0 && s_b != 0 {
                return Err(PyValueError::new_err(format!(
                    "clef_segments[{staff}] must start at bar 0, got {s_b}"
                )));
            }
            if let Some(prev) = segs.last() {
                let prev: &ClefSegment = prev;
                if s_b != prev.end_bar {
                    return Err(PyValueError::new_err(format!(
                        "clef_segments[{staff}] must be sorted and contiguous: expected start {}, got {s_b}",
                        prev.end_bar
                    )));
                }
            }
            segs.push(ClefSegment {
                start_bar: s_b,
                end_bar: e_b,
                clef: label,
            });
        }
        parsed_by_staff.insert(staff, segs);
    }

    Ok(parsed_by_staff)
}

fn parse_clef_segments_metadata_strict(
    raw_clef_segs: &Bound<'_, PyAny>,
    num_bars: i32,
) -> PyResult<BTreeMap<i32, Vec<ClefSegment>>> {
    let parsed_by_staff = parse_clef_segments_metadata_raw(raw_clef_segs)?;
    rs_validate_clef_segments(parsed_by_staff, num_bars).map_err(PyValueError::new_err)
}

fn extract_repeat_map_spec(
    py: Python<'_>,
    rm_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RepeatMapSpec>> {
    let Some(rm) = rm_obj else {
        return Ok(None);
    };
    if rm.is_none() {
        return Ok(None);
    }
    let m = rm.downcast::<PyMapping>().map_err(|_| {
        PyValueError::new_err("repeat_map must be a mapping")
    })?;
    let folded: bool = m
        .get_item(intern!(py, "folded"))
        .ok()
        .and_then(|v| v.extract::<bool>().ok())
        .unwrap_or(false);
    let mut repeats = Vec::new();
    if let Ok(raw_reps) = m.get_item(intern!(py, "repeats")) {
        if !raw_reps.is_none() {
            for r_item in raw_reps.try_iter()? {
                let r_obj = r_item?;
                let rm = r_obj.downcast::<PyMapping>()?;
                let p1 = extract_pair_i32(&rm.get_item(intern!(py, "unfolded_pass1"))?, "unfolded_pass1")?;
                let p2 = extract_pair_i32(&rm.get_item(intern!(py, "unfolded_pass2"))?, "unfolded_pass2")?;
                let v1 = match rm.get_item(intern!(py, "volta1_unfolded")) {
                    Ok(v) if !v.is_none() => Some(extract_pair_i32(&v, "volta1_unfolded")?),
                    _ => None,
                };
                let v2 = match rm.get_item(intern!(py, "volta2_unfolded")) {
                    Ok(v) if !v.is_none() => Some(extract_pair_i32(&v, "volta2_unfolded")?),
                    _ => None,
                };
                let kept_pass: i32 = rm
                    .get_item(intern!(py, "kept_pass"))
                    .ok()
                    .and_then(|v| v.extract().ok())
                    .unwrap_or(1);
                repeats.push(RepeatSectionSpec {
                    unfolded_pass1: p1,
                    unfolded_pass2: p2,
                    volta1_unfolded: v1,
                    volta2_unfolded: v2,
                    kept_pass,
                });
            }
        }
    }
    Ok(Some(RepeatMapSpec { folded, repeats }))
}

fn extract_rolled_config(py: Python<'_>, cfg_opt: Option<&Bound<'_, PyAny>>) -> PyResult<Option<RolledChordConfig>> {
    let Some(cfg) = cfg_opt else {
        return Ok(None);
    };
    if cfg.is_none() {
        return Ok(None);
    }
    Ok(Some(RolledChordConfig {
        min_notes: cfg.getattr(intern!(py, "min_notes"))?.extract()?,
        min_step_sec: cfg.getattr(intern!(py, "min_step_sec"))?.extract()?,
        max_step_sec: cfg.getattr(intern!(py, "max_step_sec"))?.extract()?,
        max_span_sec: cfg.getattr(intern!(py, "max_span_sec"))?.extract()?,
        max_ibi_fraction: cfg.getattr(intern!(py, "max_ibi_fraction"))?.extract()?,
        min_pitch_span: cfg.getattr(intern!(py, "min_pitch_span"))?.extract()?,
        min_max_interval: cfg.getattr(intern!(py, "min_max_interval"))?.extract()?,
        max_bar_anticipation_sec: cfg.getattr(intern!(py, "max_bar_anticipation_sec"))?.extract()?,
        max_onset_quarter_spread: cfg.getattr(intern!(py, "max_onset_quarter_spread"))?.extract()?,
        overlap_tol_sec: cfg.getattr(intern!(py, "overlap_tol_sec"))?.extract()?,
        pedal_overlap_tol_sec: cfg.getattr(intern!(py, "pedal_overlap_tol_sec"))?.extract()?,
        min_hold_past_last_sec: cfg.getattr(intern!(py, "min_hold_past_last_sec"))?.extract()?,
        min_median_hold_past_last_sec: cfg
            .getattr(intern!(py, "min_median_hold_past_last_sec"))?
            .extract()?,
    }))
}

#[pyfunction]
#[pyo3(signature = (bar_0based, default_ts, metre_segments=None))]
fn musicxml_time_sig_for_bar(
    bar_0based: i32,
    default_ts: &Bound<'_, PyAny>,
    metre_segments: Option<&Bound<'_, PyAny>>,
) -> PyResult<(i32, i32)> {
    let def_ts = extract_ts(default_ts)?;
    let mut segs_vec = Vec::new();
    let segs_opt = if let Some(ms) = metre_segments.filter(|o| !o.is_none()) {
        for item in ms.try_iter()? {
            let seq = item?;
            let it: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
            if it.len() != 3 {
                return Err(PyValueError::new_err("metre_segments element must have 3 items"));
            }
            segs_vec.push((
                it[0].extract::<i32>()?,
                it[1].extract::<i32>()?,
                extract_ts(&it[2])?,
            ));
        }
        Some(segs_vec.as_slice())
    } else {
        None
    };
    let out = rs_time_sig_for_bar(bar_0based, def_ts, segs_opt);
    Ok((out.numerator, out.denominator))
}

#[pyfunction]
fn musicxml_sync_time_sig_for_measure_length(
    m_len: i32,
    nominal_ts: &Bound<'_, PyAny>,
) -> PyResult<(i32, i32)> {
    let nom = extract_ts(nominal_ts)?;
    let out = rs_sync_time_sig_for_measure_length(m_len, nom);
    Ok((out.numerator, out.denominator))
}

#[pyfunction]
#[pyo3(signature = (bar_0based, default_fifths, default_mode="major", key_segments=None))]
fn musicxml_key_for_bar(
    bar_0based: i32,
    default_fifths: i32,
    default_mode: &str,
    key_segments: Option<Vec<(i32, i32, i32, String)>>,
) -> (i32, String) {
    rs_key_for_bar(
        bar_0based,
        default_fifths,
        default_mode,
        key_segments.as_deref(),
    )
}

#[pyfunction]
#[pyo3(signature = (ts, qpb=None))]
fn musicxml_metronome_beat_unit(ts: &Bound<'_, PyAny>, qpb: Option<f64>) -> PyResult<(String, bool)> {
    let ts_obj = extract_ts(ts)?;
    let (u, d) = rs_metronome_beat_unit(ts_obj, qpb);
    Ok((u.to_string(), d))
}

#[pyfunction]
fn musicxml_format_sound_tempo(beat_bpm: f64, qpb: f64) -> String {
    rs_format_sound_tempo(beat_bpm, qpb)
}

#[pyfunction]
#[pyo3(signature = (grid, min_segment_bars=4, min_rel_jump=0.15, l2_penalty=0.060, metre_qpb_segments=None))]
fn musicxml_estimate_tempo_segments(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    min_segment_bars: usize,
    min_rel_jump: f64,
    l2_penalty: f64,
    metre_qpb_segments: Option<Vec<(i32, i32, f64)>>,
) -> PyResult<Vec<(i32, i32, f64)>> {
    let owned = extract_owned_grid(py, grid)?;
    let inp = owned.as_input();
    Ok(rs_estimate_tempo_segments(
        &inp,
        min_segment_bars,
        min_rel_jump,
        l2_penalty,
        metre_qpb_segments.as_deref(),
    ))
}

#[inline]
fn eval_beats_seq_at_pos(beats: &Bound<'_, PyAny>, med_bpm: f64, beat_pos: f64) -> PyResult<f64> {
    if let Ok(arr) = beats.extract::<PyReadonlyArray1<'_, f64>>() {
        let s = arr.as_slice()?;
        return Ok(score_domain::grid::legacy_beat_to_sec(s, med_bpm, beat_pos));
    }
    if let Ok(seq) = beats.downcast::<PySequence>() {
        let n = seq.len()?;
        if n == 0 {
            return Ok(beat_pos * (60.0 / med_bpm.max(1e-3)));
        }
        if n == 1 {
            let b0 = seq.get_item(0)?.extract::<f64>()?;
            return Ok(b0 + beat_pos * (60.0 / med_bpm.max(1e-3)));
        }
        if beat_pos <= 0.0 {
            let b0 = seq.get_item(0)?.extract::<f64>()?;
            let b1 = seq.get_item(1)?.extract::<f64>()?;
            return Ok(b0 + beat_pos * (b1 - b0).max(1e-3));
        }
        let last_f = (n - 1) as f64;
        if beat_pos >= last_f {
            let bn1 = seq.get_item(n - 1)?.extract::<f64>()?;
            let bn2 = seq.get_item(n - 2)?.extract::<f64>()?;
            return Ok(bn1 + (beat_pos - last_f) * (bn1 - bn2).max(1e-3));
        }
        let idx = beat_pos as usize;
        let frac = beat_pos - (idx as f64);
        let b_cur = seq.get_item(idx)?.extract::<f64>()?;
        let b_nxt = seq.get_item(idx + 1)?.extract::<f64>()?;
        return Ok(b_cur + frac * (b_nxt - b_cur));
    }
    let vec = extract_f64_seq(beats, "beats_sec")?;
    Ok(score_domain::grid::legacy_beat_to_sec(&vec, med_bpm, beat_pos))
}

#[pyfunction]
fn musicxml_beat_to_sec_for_grid(py: Python<'_>, grid: &Bound<'_, PyAny>, beat_pos: f64) -> PyResult<f64> {
    if is_custom_beat_grid_obj(py, grid) {
        return grid
            .call_method1(intern!(py, "beat_to_sec"), (beat_pos,))?
            .extract::<f64>();
    }
    let med_bpm = grid
        .getattr(intern!(py, "tempo_bpm_median"))
        .ok()
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(120.0);
    if let Ok(beats_obj) = grid.getattr(intern!(py, "beats_sec")) {
        if !beats_obj.is_none() {
            return eval_beats_seq_at_pos(&beats_obj, med_bpm, beat_pos);
        }
    }
    Ok(beat_pos * (60.0 / med_bpm.max(1e-3)))
}

/// Fast O(log M) binary-search layout handle cached on Python `_MeasureLayout`.
#[pyclass(module = "scorer._native")]
#[derive(Clone)]
pub struct NativeMeasureLayout {
    first_measure: i32,
    last_measure: i32,
    total_divs: i32,
    starts: Vec<i32>,
    ends: Vec<i32>,
}

impl NativeMeasureLayout {
    fn from_unfolded(layout: &UnfoldedLayout) -> Self {
        let count = (layout.last_measure - layout.first_measure + 1).max(0) as usize;
        let mut starts = Vec::with_capacity(count);
        let mut ends = Vec::with_capacity(count);
        for m in layout.first_measure..=layout.last_measure {
            starts.push(layout.starts.get(&m).copied().unwrap_or(0));
            ends.push(layout.ends.get(&m).copied().unwrap_or(0));
        }
        Self {
            first_measure: layout.first_measure,
            last_measure: layout.last_measure,
            total_divs: layout.total_divs,
            starts,
            ends,
        }
    }
}

#[pymethods]
impl NativeMeasureLayout {
    #[new]
    fn new(
        first_measure: i32,
        last_measure: i32,
        starts: &Bound<'_, PyDict>,
        ends: &Bound<'_, PyDict>,
        total_divs: i32,
    ) -> PyResult<Self> {
        let count = (last_measure - first_measure + 1).max(0) as usize;
        let mut s_vec = Vec::with_capacity(count);
        let mut e_vec = Vec::with_capacity(count);
        for m in first_measure..=last_measure {
            let s_val = match starts.get_item(m)? {
                Some(v) => v.extract::<i32>()?,
                None => 0,
            };
            let e_val = match ends.get_item(m)? {
                Some(v) => v.extract::<i32>()?,
                None => 0,
            };
            s_vec.push(s_val);
            e_vec.push(e_val);
        }
        Ok(Self {
            first_measure,
            last_measure,
            total_divs,
            starts: s_vec,
            ends: e_vec,
        })
    }

    #[inline]
    fn div_to_measure_rel(&self, d: i32) -> (i32, i32) {
        if self.starts.is_empty() {
            return (self.first_measure, 0);
        }
        let first_start = self.starts[0];
        let d_clamped = d.clamp(first_start, self.total_divs);
        if d_clamped == self.total_divs {
            let last_idx = self.starts.len() - 1;
            return (self.last_measure, (self.ends[last_idx] - self.starts[last_idx]).max(0));
        }
        let mut lo = 0usize;
        let mut hi = self.starts.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if d_clamped < self.ends[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let m_len = (self.ends[lo] - self.starts[lo]).max(0);
        (
            self.first_measure + (lo as i32),
            (d_clamped - self.starts[lo]).clamp(0, m_len),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (result, unfolded_layout, measure_pairs, tempo_segments=None))]
fn musicxml_resolve_tempo_by_measure(
    py: Python<'_>,
    result: &Bound<'_, PyAny>,
    unfolded_layout: &Bound<'_, PyAny>,
    measure_pairs: Vec<(i32, i32)>,
    tempo_segments: Option<Vec<(i32, i32, f64)>>,
) -> PyResult<BTreeMap<i32, f64>> {
    let (owned_grid, lmeta, _gv2_py, custom_cb) = extract_meta_and_grid(py, result, None, true)?;
    let layout = extract_unfolded_layout(py, unfolded_layout)?;
    let t_segs = tempo_segments.as_deref().or(lmeta.tempo_segments.as_deref());
    let cb = custom_cb.as_ref().map(|obj| {
        move |bp: f64| -> Option<f64> {
            obj.call_method1(intern!(py, "beat_to_sec"), (bp,))
                .ok()?
                .extract::<f64>()
                .ok()
        }
    });
    Ok(rs_resolve_tempo_by_measure_with(
        &owned_grid.as_input(),
        lmeta.explicit_grid_v2.as_ref(),
        &layout,
        &measure_pairs,
        t_segs,
        cb,
    ))
}

#[pyfunction]
#[pyo3(signature = (result, grid_v2=None))]
#[allow(clippy::type_complexity)]
fn musicxml_build_measure_layout(
    py: Python<'_>,
    result: &Bound<'_, PyAny>,
    grid_v2: Option<&Bound<'_, PyAny>>,
) -> PyResult<(
    i32,
    i32,
    BTreeMap<i32, i32>,
    BTreeMap<i32, i32>,
    BTreeMap<i32, (i32, i32)>,
    i32,
    BTreeMap<i32, i32>,
    BTreeMap<i32, f64>,
    BTreeMap<i32, f64>,
    i32,
    NativeMeasureLayout,
)> {
    let notes = extract_qnotes(py, &result.getattr(intern!(py, "notes"))?)?;
    let pedals = extract_pedals(py, &result.getattr(intern!(py, "pedal_lines"))?)?;
    let (owned_grid, lmeta, _gv2_py, _cb) = extract_meta_and_grid(py, result, grid_v2, true)?;
    let layout = rs_build_measure_layout(
        &notes,
        &pedals,
        &owned_grid.as_input(),
        &lmeta.as_layout_meta(),
    );
    let native_handle = NativeMeasureLayout::from_unfolded(&layout);
    let ts_pairs: BTreeMap<i32, (i32, i32)> = layout
        .time_sigs
        .into_iter()
        .map(|(m, ts)| (m, (ts.numerator, ts.denominator)))
        .collect();
    Ok((
        layout.first_measure,
        layout.last_measure,
        layout.starts,
        layout.ends,
        ts_pairs,
        layout.total_divs,
        layout.beat_divs,
        layout.tempo_qpb,
        layout.grid_qpb,
        layout.pickup_phase_div,
        native_handle,
    ))
}

#[pyfunction]
fn musicxml_layout_div_to_measure_rel(
    first_measure: i32,
    last_measure: i32,
    starts: BTreeMap<i32, i32>,
    ends: BTreeMap<i32, i32>,
    total_divs: i32,
    d: i32,
) -> (i32, i32) {
    let layout = UnfoldedLayout {
        first_measure,
        last_measure,
        starts,
        ends,
        time_sigs: BTreeMap::new(),
        total_divs,
        beat_divs: BTreeMap::new(),
        tempo_qpb: BTreeMap::new(),
        grid_qpb: BTreeMap::new(),
        pickup_phase_div: 0,
    };
    layout.div_to_measure_rel(d)
}

#[pyfunction]
#[pyo3(signature = (score_result, grid_v2=None))]
fn musicxml_build_measure_map<'py>(
    py: Python<'py>,
    score_result: &Bound<'py, PyAny>,
    grid_v2: Option<&Bound<'py, PyAny>>,
) -> PyResult<Vec<Py<PyDict>>> {
    let notes = extract_qnotes(py, &score_result.getattr(intern!(py, "notes"))?)?;
    let pedals = extract_pedals(py, &score_result.getattr(intern!(py, "pedal_lines"))?)?;
    let (owned_grid, lmeta, _gv2_py, custom_cb) =
        extract_meta_and_grid(py, score_result, grid_v2, false)?;
    let cb = custom_cb.as_ref().map(|obj| {
        move |bp: f64| -> Option<f64> {
            obj.call_method1(intern!(py, "beat_to_sec"), (bp,))
                .ok()?
                .extract::<f64>()
                .ok()
        }
    });
    let entries = rs_build_measure_map_with(
        &notes,
        &pedals,
        &owned_grid.as_input(),
        lmeta.explicit_grid_v2.as_ref(),
        &lmeta.as_layout_meta(),
        cb,
    );
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        let d = PyDict::new(py);
        d.set_item(intern!(py, "measure"), e.measure)?;
        d.set_item(intern!(py, "is_pickup"), e.is_pickup)?;
        d.set_item(intern!(py, "display_time_signature"), e.display_time_signature)?;
        d.set_item(intern!(py, "nominal_time_signature"), e.nominal_time_signature)?;
        d.set_item(intern!(py, "start_beat"), e.start_beat)?;
        d.set_item(intern!(py, "end_beat"), e.end_beat)?;
        d.set_item(intern!(py, "start_quarter"), e.start_quarter)?;
        d.set_item(intern!(py, "end_quarter"), e.end_quarter)?;
        d.set_item(intern!(py, "start_sec"), e.start_sec)?;
        d.set_item(intern!(py, "end_sec"), e.end_sec)?;
        out.push(d.unbind());
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (start_div, end_div, ts_m, beat_divs, m_len, is_rest=false, is_pickup=false, phase_offset=0))]
#[allow(clippy::too_many_arguments)]
fn musicxml_decompose_span_for_metre(
    start_div: i32,
    end_div: i32,
    ts_m: &Bound<'_, PyAny>,
    beat_divs: i32,
    m_len: i32,
    is_rest: bool,
    is_pickup: bool,
    phase_offset: i32,
) -> PyResult<Vec<(i32, i32)>> {
    let ts = extract_ts(ts_m)?;
    Ok(rs_decompose_span_for_metre(
        start_div,
        end_div,
        ts,
        beat_divs,
        m_len,
        is_rest,
        is_pickup,
        phase_offset,
    ))
}

#[pyfunction]
#[pyo3(signature = (result, layout=None, arpeggiate_by_index=None, arpeggiate_group_by_index=None))]
#[allow(clippy::type_complexity)]
fn musicxml_split_notes_into_measures(
    py: Python<'_>,
    result: &Bound<'_, PyAny>,
    layout: Option<&Bound<'_, PyAny>>,
    arpeggiate_by_index: Option<HashMap<usize, String>>,
    arpeggiate_group_by_index: Option<HashMap<usize, i32>>,
) -> PyResult<(
    BTreeMap<i32, Vec<SegTuple>>,
    Option<(
        i32,
        i32,
        BTreeMap<i32, i32>,
        BTreeMap<i32, i32>,
        BTreeMap<i32, (i32, i32)>,
        i32,
        BTreeMap<i32, i32>,
        BTreeMap<i32, f64>,
        BTreeMap<i32, f64>,
        i32,
        NativeMeasureLayout,
    )>,
)> {
    let notes = extract_qnotes(py, &result.getattr(intern!(py, "notes"))?)?;
    let (rs_layout, built_new) = if let Some(l_obj) = layout.filter(|o| !o.is_none()) {
        (extract_unfolded_layout(py, l_obj)?, false)
    } else {
        let pedals = extract_pedals(py, &result.getattr(intern!(py, "pedal_lines"))?)?;
        let (owned_grid, lmeta, _, _) = extract_meta_and_grid(py, result, None, true)?;
        (
            rs_build_measure_layout(
                &notes,
                &pedals,
                &owned_grid.as_input(),
                &lmeta.as_layout_meta(),
            ),
            true,
        )
    };

    let segs_map = rs_split_notes_into_measures(
        &notes,
        &rs_layout,
        arpeggiate_by_index.as_ref(),
        arpeggiate_group_by_index.as_ref(),
    );
    let out_segs: BTreeMap<i32, Vec<SegTuple>> = segs_map
        .into_iter()
        .map(|(m, v)| (m, v.iter().map(seg_to_tuple).collect()))
        .collect();
    let out_layout = if built_new {
        let native_handle = NativeMeasureLayout::from_unfolded(&rs_layout);
        let ts_pairs: BTreeMap<i32, (i32, i32)> = rs_layout
            .time_sigs
            .into_iter()
            .map(|(m, ts)| (m, (ts.numerator, ts.denominator)))
            .collect();
        Some((
            rs_layout.first_measure,
            rs_layout.last_measure,
            rs_layout.starts,
            rs_layout.ends,
            ts_pairs,
            rs_layout.total_divs,
            rs_layout.beat_divs,
            rs_layout.tempo_qpb,
            rs_layout.grid_qpb,
            rs_layout.pickup_phase_div,
            native_handle,
        ))
    } else {
        None
    };
    Ok((out_segs, out_layout))
}

#[pyfunction]
fn musicxml_build_reconciled_chord_records(
    py: Python<'_>,
    segs_by_measure: &Bound<'_, PyDict>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<(i32, i32, i32), Vec<(i32, i32, Vec<SegTuple>)>>> {
    let rs_layout = extract_unfolded_layout(py, layout)?;
    let mut segs_map: BTreeMap<i32, Vec<MeasureNoteSeg>> = BTreeMap::new();
    for (k, v) in segs_by_measure.iter() {
        let m = k.extract::<i32>()?;
        let mut vec = Vec::new();
        for item in v.try_iter()? {
            vec.push(seg_from_py(&item?)?);
        }
        segs_map.insert(m, vec);
    }
    let recs_by_msv = rs_build_reconciled_chord_records(&segs_map, &rs_layout);
    Ok(recs_by_msv
        .into_iter()
        .map(|(k, recs)| {
            let v = recs
                .into_iter()
                .map(|r| {
                    (
                        r.onset_div,
                        r.dur_div,
                        r.notes.iter().map(seg_to_tuple).collect(),
                    )
                })
                .collect();
            (k, v)
        })
        .collect())
}

#[pyfunction]
fn musicxml_reconcile_arpeggios_for_osmd(
    records_by_msv: &Bound<'_, PyAny>,
) -> PyResult<(
    BTreeMap<(i32, i32, i32), Vec<(i32, i32, Vec<SegTuple>)>>,
    Vec<(i32, i32, i32)>,
)> {
    let mut rs_recs = extract_records_by_msv(records_by_msv)?;
    let arp_text = reconcile_arpeggios_for_osmd(&mut rs_recs);
    let out_recs = rs_recs
        .into_iter()
        .map(|(k, recs)| {
            let v = recs
                .into_iter()
                .map(|r| {
                    (
                        r.onset_div,
                        r.dur_div,
                        r.notes.iter().map(seg_to_tuple).collect(),
                    )
                })
                .collect();
            (k, v)
        })
        .collect();
    Ok((out_recs, arp_text))
}

#[pyfunction]
#[pyo3(signature = (score_result, arpeggio_config=None))]
fn musicxml_apply_arpeggio_detection(
    py: Python<'_>,
    score_result: &Bound<'_, PyAny>,
    arpeggio_config: Option<&Bound<'_, PyAny>>,
) -> PyResult<(
    Vec<ArpAdjTuple>,
    Option<HashMap<usize, String>>,
    Option<HashMap<usize, i32>>,
)> {
    let notes = extract_qnotes(py, &score_result.getattr(intern!(py, "notes"))?)?;
    if notes.is_empty() {
        return Ok((Vec::new(), None, None));
    }
    let pedals = extract_pedals(py, &score_result.getattr(intern!(py, "pedal_lines"))?)?;
    let (owned_grid, lmeta, _, custom_cb) = extract_meta_and_grid(py, score_result, None, true)?;
    let cfg = extract_rolled_config(py, arpeggio_config)?;

    let meta_obj = score_result.getattr(intern!(py, "metadata")).ok();
    let meta_dict = meta_obj
        .as_ref()
        .and_then(|m| m.downcast::<PyDict>().ok());
    let mut grid_arp_obj = score_result.getattr(intern!(py, "beat_grid"))?;
    if let Some(d) = meta_dict {
        if let Some(bg2) = d.get_item(intern!(py, "beat_grid_v2"))? {
            if !bg2.is_none() {
                grid_arp_obj = bg2;
            }
        }
    }

    let bg_ctx = if !grid_arp_obj.is_none() {
        let beats_sec = grid_arp_obj
            .getattr(intern!(py, "beats_sec"))
            .ok()
            .and_then(|v| if v.is_none() { None } else { extract_f64_seq(&v, "beats_sec").ok() });
        let downbeats_sec = grid_arp_obj
            .getattr(intern!(py, "downbeats_sec"))
            .ok()
            .and_then(|v| {
                if v.is_none() {
                    None
                } else {
                    extract_f64_seq(&v, "downbeats_sec").ok()
                }
            });
        let tempo_bpm_median = grid_arp_obj
            .getattr(intern!(py, "tempo_bpm_median"))
            .ok()
            .and_then(|v| v.extract::<f64>().ok());
        let has_b2s = grid_arp_obj
            .getattr(intern!(py, "beat_to_sec"))
            .ok()
            .is_some_and(|m| m.is_callable());
        Some(BeatGridContext {
            beats_sec,
            downbeats_sec,
            tempo_bpm_median,
            has_beat_to_sec: has_b2s,
        })
    } else {
        None
    };

    let mut mmap_vec: Vec<(i32, f64)> = Vec::new();
    if let Some(d) = meta_dict {
        if let Some(raw_mm) = d.get_item(intern!(py, "measure_map"))? {
            if !raw_mm.is_none() {
                for row in raw_mm.try_iter()? {
                    let item = row?;
                    if let Ok(m_dict) = item.downcast::<PyMapping>() {
                        if let (Ok(m_num), Ok(s_sec)) = (
                            m_dict.get_item(intern!(py, "measure")).and_then(|v| v.extract::<i32>()),
                            m_dict.get_item(intern!(py, "start_sec")).and_then(|v| v.extract::<f64>()),
                        ) {
                            mmap_vec.push((m_num, s_sec));
                        }
                    } else if let (Ok(m_num), Ok(s_sec)) = (
                        item.getattr(intern!(py, "measure")).and_then(|v| v.extract::<i32>()),
                        item.getattr(intern!(py, "start_sec")).and_then(|v| v.extract::<f64>()),
                    ) {
                        mmap_vec.push((m_num, s_sec));
                    }
                }
            }
        }
    }

    let custom_arp_grid = if !grid_arp_obj.is_none() && is_custom_beat_grid_obj(py, &grid_arp_obj) {
        Some(grid_arp_obj)
    } else {
        custom_cb
    };
    let cb = custom_arp_grid.as_ref().map(|obj| {
        move |bp: f64| -> Option<f64> {
            obj.call_method1(intern!(py, "beat_to_sec"), (bp,))
                .ok()?
                .extract::<f64>()
                .ok()
        }
    });

    let layout_meta = lmeta.as_layout_meta();
    let grid_inp = owned_grid.as_input();
    let (adj_notes, arp_by_idx, gid_by_idx) = apply_arpeggio_detection_with(
        &notes,
        &grid_inp,
        &layout_meta,
        bg_ctx.as_ref(),
        &pedals,
        &mmap_vec,
        cfg,
        cb,
    );

    let mut deltas = Vec::new();
    if arp_by_idx.is_some() {
        for (idx, (orig, adj)) in notes.iter().zip(adj_notes.iter()).enumerate() {
            if orig != adj {
                deltas.push((
                    idx,
                    adj.onset_beat,
                    adj.duration_beat,
                    adj.onset_quarter,
                    adj.duration_quarter,
                    adj.measure,
                    adj.beat_in_measure,
                    adj.subdivision,
                ));
            }
        }
    }
    Ok((deltas, arp_by_idx, gid_by_idx))
}

#[pyfunction]
fn musicxml_diatonic_step(step: &str, octave: i32) -> PyResult<i32> {
    let idx = step_to_diatonic(step)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown diatonic step: {step:?}")))?;
    Ok(octave * 7 + (idx as i32))
}

#[pyfunction]
fn musicxml_ledger_lines(diatonic: i32, clef: &str) -> PyResult<i32> {
    if clef_xml_spec(clef).is_none() {
        return Err(PyValueError::new_err(format!("Unknown clef: {clef:?}")));
    }
    Ok(rs_ledger_lines(diatonic, clef))
}

#[pyfunction]
fn musicxml_sweepline_interval_costs(
    intervals: Vec<(i32, i32, i32, i32)>,
    denom: f64,
) -> (f64, f64) {
    rs_sweepline_interval_costs(&intervals, denom)
}

#[pyfunction]
fn musicxml_parse_clef_segments_metadata(
    raw_clef_segs: &Bound<'_, PyAny>,
    num_bars: i32,
) -> PyResult<BTreeMap<i32, Vec<(i32, i32, String)>>> {
    let parsed = parse_clef_segments_metadata_strict(raw_clef_segs, num_bars)?;
    Ok(parsed
        .into_iter()
        .map(|(st, segs)| {
            (
                st,
                segs.into_iter()
                    .map(|s| (s.start_bar, s.end_bar, s.clef))
                    .collect(),
                )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (notes, num_bars=None, quarters_per_bar=4.0, pickup_quarters=None, switch_cost=1.5, init_penalty=None, terminal_penalty=None, layout=None, records_by_msv=None))]
#[allow(clippy::too_many_arguments)]
fn musicxml_estimate_clef_segments(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    num_bars: Option<i32>,
    quarters_per_bar: f64,
    pickup_quarters: Option<f64>,
    switch_cost: f64,
    init_penalty: Option<f64>,
    terminal_penalty: Option<f64>,
    layout: Option<&Bound<'_, PyAny>>,
    records_by_msv: Option<&Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<i32, Vec<(i32, i32, String)>>> {
    let cfg = ClefEstimationConfig {
        num_bars,
        quarters_per_bar,
        pickup_quarters,
        switch_cost,
        init_penalty,
        terminal_penalty,
    };
    let map = if let (Some(l_obj), Some(r_obj)) = (
        layout.filter(|o| !o.is_none()),
        records_by_msv.filter(|o| !o.is_none()),
    ) {
        let rs_layout = extract_unfolded_layout(py, l_obj)?;
        let rs_recs = extract_records_by_msv(r_obj)?;
        rs_estimate_clef_segments_from_records(&rs_layout, &rs_recs, &cfg)
    } else {
        let rs_notes = extract_qnotes(py, notes)?;
        rs_estimate_clef_segments(&rs_notes, &cfg)
    };
    Ok(map
        .into_iter()
        .map(|(st, segs)| {
            (
                st,
                segs.into_iter()
                    .map(|s| (s.start_bar, s.end_bar, s.clef))
                    .collect(),
            )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (records_by_msv, grace_by_msv, layout, blocked_boundary_divs=None, source_notes=None))]
fn musicxml_build_reconciled_qnotes_for_layout(
    py: Python<'_>,
    records_by_msv: &Bound<'_, PyAny>,
    grace_by_msv: &Bound<'_, PyAny>,
    layout: &Bound<'_, PyAny>,
    blocked_boundary_divs: Option<Vec<i32>>,
    source_notes: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<QNoteTuple>> {
    let rs_recs = extract_records_by_msv(records_by_msv)?;
    let rs_grace = extract_grace_by_msv(grace_by_msv)?;
    let rs_layout = extract_unfolded_layout(py, layout)?;
    let blocked = blocked_boundary_divs.unwrap_or_default();
    let rs_src = match source_notes.filter(|o| !o.is_none()) {
        Some(sn) => Some(extract_qnotes(py, sn)?),
        None => None,
    };
    let qnotes = rs_build_reconciled_qnotes_for_layout(
        &rs_recs,
        &rs_grace,
        &rs_layout,
        &blocked,
        rs_src.as_deref(),
    );
    Ok(qnotes
        .into_iter()
        .map(|n| {
            (
                (
                    n.note_id,
                    n.pitch,
                    n.onset_sec,
                    n.offset_sec,
                    n.velocity,
                    n.onset_beat,
                    n.duration_beat,
                    n.onset_quarter,
                    n.duration_quarter,
                    n.measure,
                ),
                (
                    n.beat_in_measure,
                    n.subdivision,
                    n.staff,
                    n.voice,
                    n.step,
                    n.alter,
                    n.octave,
                    n.is_grace,
                    n.is_staccato,
                    n.under_pedal,
                ),
            )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (result, arpeggiate_by_index=None, arpeggiate_group_by_index=None, repeat_map=None))]
fn musicxml_render_bytes<'py>(
    py: Python<'py>,
    result: &Bound<'py, PyAny>,
    arpeggiate_by_index: Option<HashMap<usize, String>>,
    arpeggiate_group_by_index: Option<HashMap<usize, i32>>,
    repeat_map: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let notes = extract_qnotes(py, &result.getattr(intern!(py, "notes"))?)?;
    let pedals = extract_pedals(py, &result.getattr(intern!(py, "pedal_lines"))?)?;
    let key_fifths: i32 = result.getattr(intern!(py, "key_fifths"))?.extract()?;
    let key_mode: String = result
        .getattr(intern!(py, "key_mode"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or_else(|| "major".to_string());
    let title: Option<String> = result
        .getattr(intern!(py, "title"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() });
    let composer: Option<String> = result
        .getattr(intern!(py, "composer"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() });

    let (owned_grid, lmeta, _gv2_py, custom_cb) = extract_meta_and_grid(py, result, None, true)?;
    let layout_meta = lmeta.as_layout_meta();
    let grid_inp = owned_grid.as_input();

    let unfolded_layout = rs_build_measure_layout(&notes, &pedals, &grid_inp, &layout_meta);

    let meta_obj = result.getattr(intern!(py, "metadata")).ok();
    let meta_dict = meta_obj
        .as_ref()
        .and_then(|m| m.downcast::<PyDict>().ok());
    let explicit_clef_segments = if let Some(d) = meta_dict {
        if let Some(raw_cs) = d.get_item(intern!(py, "clef_segments"))? {
            if !raw_cs.is_none() {
                Some(parse_clef_segments_metadata_strict(
                    &raw_cs,
                    unfolded_layout.last_measure,
                )?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let rep_spec = extract_repeat_map_spec(py, repeat_map)?;

    let cb = custom_cb.as_ref().map(|obj| {
        move |bp: f64| -> Option<f64> {
            obj.call_method1(intern!(py, "beat_to_sec"), (bp,))
                .ok()?
                .extract::<f64>()
                .ok()
        }
    });

    let doc = build_engraving_document_with(
        &EngravingInput {
            notes: &notes,
            arpeggiate_by_index: arpeggiate_by_index.as_ref(),
            arpeggiate_group_by_index: arpeggiate_group_by_index.as_ref(),
            pedal_lines: &pedals,
            key_fifths,
            key_mode: &key_mode,
            title: title.as_deref(),
            composer: composer.as_deref(),
            grid: &grid_inp,
            layout_meta: &layout_meta,
            explicit_grid_v2: lmeta.explicit_grid_v2.as_ref(),
            key_segments: lmeta.key_segments.as_deref(),
            tempo_segments: lmeta.tempo_segments.as_deref(),
            explicit_clef_segments,
            clef_locks: None,
            mode_aware_key_changes: false,
            note_ottava_probs: lmeta.note_ottava_probs.as_ref(),
            ottava_config: None,
            repeat_map: rep_spec.as_ref(),
        },
        cb,
    );

    let xml_bytes = write_musicxml(&doc).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &xml_bytes))
}

/// Register MusicXML layout, notation, interpretation, planning, and serializer functions on `m`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeMeasureLayout>()?;
    m.add_function(wrap_pyfunction!(musicxml_time_sig_for_bar, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_sync_time_sig_for_measure_length, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_key_for_bar, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_metronome_beat_unit, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_format_sound_tempo, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_estimate_tempo_segments, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_beat_to_sec_for_grid, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_resolve_tempo_by_measure, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_build_measure_layout, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_layout_div_to_measure_rel, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_build_measure_map, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_decompose_span_for_metre, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_split_notes_into_measures, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_build_reconciled_chord_records, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_reconcile_arpeggios_for_osmd, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_apply_arpeggio_detection, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_diatonic_step, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_ledger_lines, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_sweepline_interval_costs, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_parse_clef_segments_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_estimate_clef_segments, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_build_reconciled_qnotes_for_layout, m)?)?;
    m.add_function(wrap_pyfunction!(musicxml_render_bytes, m)?)?;
    Ok(())
}

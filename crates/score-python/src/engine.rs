//! PyO3 bindings for `score-engine`, `score-features` stitching / Pass-2 extras,
//! `score-engraving` native pipeline, and `RuntimeConfig` v2.

use std::collections::{BTreeMap, HashMap};

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyMapping, PyString, PyTuple};

use score_domain::config::OttavaRuntimeConfig;
use score_domain::events::{NoteEvent, PedalLine, QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::locks::{LockKind, LockValue};
use score_domain::metre::MetreSegment;
use score_domain::score::Score;
use score_domain::vocabulary::{
    ts_to_written_id, M1_HOP_FRAMES, M1_INPUT_DIM_V7, M1_STRIDE, M1_WINDOW_FRAMES,
    M2_PASS2_EXTRA_DIM_V4, M2_STRIDE_NOTES, M2_WINDOW_NOTES, NUM_DURATION_CLASSES,
    NUM_EVENT_CLASSES, NUM_IBI_BINS, NUM_IBI_BINS_55, NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES,
    NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
};
use score_domain::RuntimeConfig;

use score_engine::{
    default_runtime_config_json as rs_default_runtime_config_json,
    default_runtime_config_v1_1_json as rs_default_runtime_config_v1_1_json,
    default_runtime_config_v1_2_json as rs_default_runtime_config_v1_2_json,
    default_runtime_config_v1_json as rs_default_runtime_config_v1_json,
    default_runtime_config_v2_json as rs_default_runtime_config_v2_json,
    ottava_config_from_runtime,
    parse_runtime_config_json as rs_parse_runtime_config_json, restore_score_timestamps_native,
    validate_runtime_config_json as rs_validate_runtime_config_json, Engine, M1EmissionsOwned,
    ModelKind, ModelOutputs, ModelRequest, NextAction, PipelineResult, RequestId, ScoreMetadata,
    Session, SessionConfig, SessionMode,
};
use score_engraving::{
    detect_repeat_sections_native_with, engrave_score_to_musicxml_bytes_with,
    repeat_map_violates_velocity_contrast_native as rs_repeat_map_violates_velocity_contrast_native,
    EngravingError, EngravingOptions, EngravingPipelineMetadata, GridInput, LayoutMetadata,
    MeasureMapEntry, OttavaConfig, PipelineGridCallbacks, PlaythroughSegment, RepeatConfig,
    RepeatMapPayload, RepeatPassTime, RepeatSectionPayload, RepeatSimilarity, RolledChordConfig,
    SimplifyConfig, SimplifyGridCallbacks, VisualMeasureTime, REPEAT_MAP_SCHEMA_VERSION,
};
use score_features::{
    blend_m1_emissions_log_domain as rs_blend_m1_emissions_log_domain,
    build_dev_window_pass2_extra as rs_build_dev_window_pass2_extra,
    build_model2_pass1_plan as rs_build_model2_pass1_plan,
    build_pass2_extra_features as rs_build_pass2_extra_features,
    compute_pass1_uncertainty_5 as rs_compute_pass1_uncertainty_5,
    finalize_stitched_voice_log_probs as rs_finalize_stitched_voice_log_probs,
    plan_model1_windows as rs_plan_model1_windows,
    plan_model2_pass2_batches as rs_plan_model2_pass2_batches,
    stitch_model1_predictions as rs_stitch_model1_predictions,
    stitch_model1_v13_55 as rs_stitch_model1_v13_55,
    stitch_model1_v14_log_55 as rs_stitch_model1_v14_log_55,
    stitch_model2_pass1_predictions as rs_stitch_model2_pass1_predictions,
    stitch_model2_pass2_predictions as rs_stitch_model2_pass2_predictions, MatrixF32,
    Model1StitchedPredictions55, Model1WindowOutputs,
};
use score_rhythm::CandidateRerankDiagnostic;

use crate::{extract_notes, extract_pedals, lock_value_to_py, parse_locks, to_py_err, NativeBeatGrid};

type M1BatchPyTuple<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray2<f32>>,
    Option<Bound<'py, PyArray3<f32>>>,
    Option<Bound<'py, PyArray2<f32>>>,
    usize,
    usize,
);

type M2Pass2BatchPyTuple<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray2<f32>>,
    usize,
    usize,
);

type LockRawTuple = (String, f64, Option<f64>, PyObject);
type SegRawTuple = (i32, i32, usize, usize, f64, Option<usize>, f64);
type GridRawTuple = (
    Vec<f64>,
    Vec<usize>,
    Vec<SegRawTuple>,
    usize,
    f64,
    Vec<f64>,
    Vec<LockRawTuple>,
    HashMap<String, f64>,
);

type QuantizedNoteTuple = (
    (String, i32, f64, f64, i32, f64, f64, f64, f64),
    (i32, f64, i32, i32, i32, String, i32, i32, bool, bool),
);

type PedalLineTuple = (f64, f64, f64, f64);

#[inline]
fn engr_err(err: EngravingError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn vec_to_py1_f32<'py>(py: Python<'py>, data: Vec<f32>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, data)
}

fn vec_to_py2_f32<'py>(
    py: Python<'py>,
    data: Vec<f32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec_to_py3_f32<'py>(
    py: Python<'py>,
    data: Vec<f32>,
    b: usize,
    s: usize,
    d: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    PyArray1::from_vec(py, data)
        .reshape((b, s, d))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec_to_py2_f64<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn extract_f32_flat_and_shape(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f32>, Vec<usize>)> {
    let np = PyModule::import(py, intern!(py, "numpy"))?;
    let arr_any = np.call_method1(intern!(py, "ascontiguousarray"), (obj, "float32"))?;
    let shape: Vec<usize> = arr_any.getattr(intern!(py, "shape"))?.extract()?;
    if let Ok(r1) = arr_any.extract::<PyReadonlyArray1<f32>>() {
        return Ok((r1.as_slice()?.to_vec(), shape));
    }
    if let Ok(r2) = arr_any.extract::<PyReadonlyArray2<f32>>() {
        return Ok((r2.as_slice()?.to_vec(), shape));
    }
    let flat_any = arr_any.call_method0(intern!(py, "ravel"))?;
    let flat_ro = flat_any.extract::<PyReadonlyArray1<f32>>()?;
    Ok((flat_ro.as_slice()?.to_vec(), shape))
}

fn extract_f64_flat_and_shape(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, Vec<usize>)> {
    let np = PyModule::import(py, intern!(py, "numpy"))?;
    let arr_any = np.call_method1(intern!(py, "ascontiguousarray"), (obj, "float64"))?;
    let shape: Vec<usize> = arr_any.getattr(intern!(py, "shape"))?.extract()?;
    if let Ok(r1) = arr_any.extract::<PyReadonlyArray1<f64>>() {
        return Ok((r1.as_slice()?.to_vec(), shape));
    }
    if let Ok(r2) = arr_any.extract::<PyReadonlyArray2<f64>>() {
        return Ok((r2.as_slice()?.to_vec(), shape));
    }
    let flat_any = arr_any.call_method0(intern!(py, "ravel"))?;
    let flat_ro = flat_any.extract::<PyReadonlyArray1<f64>>()?;
    Ok((flat_ro.as_slice()?.to_vec(), shape))
}

fn extract_i32_flat(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    let np = PyModule::import(py, intern!(py, "numpy"))?;
    let arr_any = np.call_method1(intern!(py, "ascontiguousarray"), (obj, "int32"))?;
    let flat_any = arr_any.call_method0(intern!(py, "ravel"))?;
    let ro = flat_any.extract::<PyReadonlyArray1<i32>>()?;
    Ok(ro.as_slice()?.to_vec())
}

fn flatten_f32_windows(py: Python<'_>, windows: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if windows.getattr(intern!(py, "shape")).is_ok() {
        let (v, _) = extract_f32_flat_and_shape(py, windows)?;
        return Ok(v);
    }
    let mut out = Vec::new();
    for item in windows.try_iter()? {
        let (v, _) = extract_f32_flat_and_shape(py, &item?)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

fn extract_beat_grid_v2(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<BeatGridV2> {
    if let Ok(nbg) = obj.extract::<PyRef<NativeBeatGrid>>() {
        return Ok(nbg.inner.clone());
    }
    if let Ok(native_attr) = obj.getattr(intern!(py, "_native")) {
        if !native_attr.is_none() {
            if let Ok(nbg) = native_attr.extract::<PyRef<NativeBeatGrid>>() {
                return Ok(nbg.inner.clone());
            }
        }
    }

    let beats_sec: Vec<f64> = obj
        .getattr(intern!(py, "beats_sec"))?
        .try_iter()?
        .map(|r| r?.extract::<f64>())
        .collect::<PyResult<_>>()?;
    let downbeat_indices: Vec<usize> = obj
        .getattr(intern!(py, "downbeat_indices"))?
        .try_iter()?
        .map(|r| r?.extract::<usize>())
        .collect::<PyResult<_>>()?;
    let mut metre_segments = Vec::new();
    if let Ok(ms_obj) = obj.getattr(intern!(py, "metre_segments")) {
        for item in ms_obj.try_iter()? {
            let s = item?;
            let start_bar: i32 = s.getattr(intern!(py, "start_bar"))?.extract()?;
            let end_bar: i32 = s.getattr(intern!(py, "end_bar"))?.extract()?;
            let pulse_grouping_id: usize = s.getattr(intern!(py, "pulse_grouping_id"))?.extract()?;
            let written_ts_id: usize = s.getattr(intern!(py, "written_ts_id"))?.extract()?;
            let quarters_per_beat: f64 = s.getattr(intern!(py, "quarters_per_beat"))?.extract()?;
            let runner_up_ts_id: Option<usize> =
                s.getattr(intern!(py, "runner_up_ts_id"))?.extract()?;
            let ts_margin: f64 = s.getattr(intern!(py, "ts_margin"))?.extract()?;
            metre_segments.push(MetreSegment {
                start_bar,
                end_bar,
                pulse_grouping_id,
                written_ts_id,
                quarters_per_beat,
                runner_up_ts_id,
                ts_margin,
            });
        }
    }
    let pickup_beats: usize = obj
        .getattr(intern!(py, "pickup_beats"))
        .and_then(|v| v.extract())
        .unwrap_or(0);
    let tempo_bpm_median: f64 = obj
        .getattr(intern!(py, "tempo_bpm_median"))
        .and_then(|v| v.extract())
        .unwrap_or(120.0);
    let beat_confidences: Vec<f64> = match obj.getattr(intern!(py, "beat_confidences")) {
        Ok(bc) if !bc.is_none() => bc
            .try_iter()?
            .map(|r| r?.extract::<f64>())
            .collect::<PyResult<_>>()?,
        _ => Vec::new(),
    };
    let locks = match obj.getattr(intern!(py, "locks")) {
        Ok(lk) if !lk.is_none() => parse_locks(py, &lk)?,
        _ => Vec::new(),
    };
    let mut debug = BTreeMap::new();
    if let Ok(dbg) = obj.getattr(intern!(py, "debug")) {
        if let Ok(d) = dbg.downcast::<PyDict>() {
            for (k, v) in d.iter() {
                if let (Ok(ks), Ok(vf)) = (k.extract::<String>(), v.extract::<f64>()) {
                    debug.insert(ks, vf);
                }
            }
        }
    }
    Ok(BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        metre_segments,
        pickup_beats,
        tempo_bpm_median,
        beat_confidences,
        locks,
        debug,
    ))
}

fn grid_to_raw_tuple(py: Python<'_>, grid: &BeatGridV2) -> PyResult<GridRawTuple> {
    let segs: Vec<SegRawTuple> = grid
        .metre_segments
        .iter()
        .map(|s| {
            (
                s.start_bar,
                s.end_bar,
                s.pulse_grouping_id,
                s.written_ts_id,
                s.quarters_per_beat,
                s.runner_up_ts_id,
                s.ts_margin,
            )
        })
        .collect();
    let mut locks = Vec::with_capacity(grid.locks.len());
    for lk in &grid.locks {
        locks.push((
            lk.kind.as_str().to_string(),
            lk.time_sec,
            lk.end_time_sec,
            lock_value_to_py(py, lk.value)?,
        ));
    }
    let debug: HashMap<String, f64> = grid.debug.iter().map(|(k, &v)| (k.clone(), v)).collect();
    Ok((
        grid.beats_sec.clone(),
        grid.downbeat_indices.clone(),
        segs,
        grid.pickup_beats,
        grid.tempo_bpm_median,
        grid.beat_confidences.clone(),
        locks,
        debug,
    ))
}

fn extract_segment_rows<T>(
    seq: &Bound<'_, PyAny>,
    expected_len: usize,
    field: &str,
    mut parse: impl FnMut(&[Bound<'_, PyAny>]) -> PyResult<T>,
) -> PyResult<Option<Vec<T>>> {
    if seq.is_none() {
        return Ok(None);
    }
    let mut vec = Vec::new();
    for row in seq.try_iter()? {
        let items: Vec<Bound<'_, PyAny>> = row?.try_iter()?.collect::<PyResult<_>>()?;
        if items.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "{field} item must have {expected_len} entries, got {}",
                items.len()
            )));
        }
        vec.push(parse(&items)?);
    }
    Ok(if vec.is_empty() { None } else { Some(vec) })
}

fn extract_ts_any(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<TimeSignature> {
    if let Ok((n, d)) = obj.extract::<(i32, i32)>() {
        return Ok(TimeSignature {
            numerator: n,
            denominator: d,
        });
    }
    if !obj.is_instance_of::<PyString>()
        && !obj.is_instance_of::<PyBytes>()
        && obj.downcast::<PyMapping>().is_err()
    {
        if let Ok(iter) = obj.try_iter() {
            if let Ok(items) = iter.collect::<PyResult<Vec<_>>>() {
                if items.len() == 2 {
                    if let (Ok(n), Ok(d)) = (items[0].extract::<i32>(), items[1].extract::<i32>()) {
                        return Ok(TimeSignature {
                            numerator: n,
                            denominator: d,
                        });
                    }
                }
            }
        }
    }
    if let Ok(d) = obj.downcast::<PyMapping>() {
        if let (Ok(n), Ok(den)) = (
            d.get_item(intern!(py, "numerator")).and_then(|v| v.extract::<i32>()),
            d.get_item(intern!(py, "denominator")).and_then(|v| v.extract::<i32>()),
        ) {
            return Ok(TimeSignature {
                numerator: n,
                denominator: den,
            });
        }
    }
    if let Ok(s) = obj.extract::<String>() {
        if let Some((a, b)) = s.split_once('/') {
            if let (Ok(n), Ok(d)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
                return Ok(TimeSignature {
                    numerator: n,
                    denominator: d,
                });
            }
        }
    }
    let numerator: i32 = obj.getattr(intern!(py, "numerator"))?.extract()?;
    let denominator: i32 = obj.getattr(intern!(py, "denominator"))?.extract()?;
    Ok(TimeSignature {
        numerator,
        denominator,
    })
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
    let a_bib = intern!(py, "beat_in_measure");
    let a_sub = intern!(py, "subdivision");
    let a_st = intern!(py, "staff");
    let a_vo = intern!(py, "voice");
    let a_step = intern!(py, "step");
    let a_alter = intern!(py, "alter");
    let a_oct = intern!(py, "octave");
    let a_gr = intern!(py, "is_grace");
    let a_stac = intern!(py, "is_staccato");
    let a_ped = intern!(py, "under_pedal");

    let mut out = Vec::new();
    for item in seq.try_iter()? {
        let o = item?;
        let is_staccato = o
            .getattr(a_stac)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        let under_pedal = o
            .getattr(a_ped)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        let is_grace = o
            .getattr(a_gr)
            .ok()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false);
        out.push(QuantizedNote {
            note_id: o.getattr(a_id)?.extract()?,
            pitch: o.getattr(a_pitch)?.extract()?,
            onset_sec: o.getattr(a_on_s)?.extract()?,
            offset_sec: o.getattr(a_off_s)?.extract()?,
            velocity: o.getattr(a_vel)?.extract()?,
            onset_beat: o.getattr(a_on_b)?.extract()?,
            duration_beat: o.getattr(a_dur_b)?.extract()?,
            onset_quarter: o.getattr(a_on_q)?.extract()?,
            duration_quarter: o.getattr(a_dur_q)?.extract()?,
            measure: o.getattr(a_meas)?.extract()?,
            beat_in_measure: o.getattr(a_bib)?.extract()?,
            subdivision: o.getattr(a_sub)?.extract()?,
            staff: o.getattr(a_st)?.extract()?,
            voice: o.getattr(a_vo)?.extract()?,
            step: o.getattr(a_step)?.extract()?,
            alter: o.getattr(a_alter)?.extract()?,
            octave: o.getattr(a_oct)?.extract()?,
            is_grace,
            is_staccato,
            under_pedal,
        });
    }
    Ok(out)
}

fn extract_pedal_lines(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<PedalLine>> {
    let a_ob = intern!(py, "onset_beat");
    let a_eb = intern!(py, "offset_beat");
    let a_oq = intern!(py, "onset_quarter");
    let a_eq = intern!(py, "offset_quarter");
    let mut out = Vec::new();
    for item in seq.try_iter()? {
        let o = item?;
        out.push(PedalLine {
            onset_beat: o.getattr(a_ob)?.extract()?,
            offset_beat: o.getattr(a_eb)?.extract()?,
            onset_quarter: o.getattr(a_oq)?.extract()?,
            offset_quarter: o.getattr(a_eq)?.extract()?,
        });
    }
    Ok(out)
}

fn is_custom_py_grid(py: Python<'_>, grid: &Bound<'_, PyAny>) -> bool {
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

struct PyGridCallbacks<'py> {
    py: Python<'py>,
    obj: PyObject,
    has_b2s: bool,
    has_q2b: bool,
    has_b2bb: bool,
}

impl<'py> SimplifyGridCallbacks for PyGridCallbacks<'py> {
    fn quarter_to_beat(&mut self, quarter: f64) -> Result<Option<f64>, EngravingError> {
        if !self.has_q2b {
            return Ok(None);
        }
        let val = self
            .obj
            .bind(self.py)
            .call_method1(intern!(self.py, "quarter_to_beat"), (quarter,))
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        val.extract::<Option<f64>>()
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))
    }

    fn beat_to_bar_and_beat(
        &mut self,
        beat: f64,
    ) -> Result<Option<(i32, f64)>, EngravingError> {
        if !self.has_b2bb {
            return Ok(None);
        }
        let val = self
            .obj
            .bind(self.py)
            .call_method1(intern!(self.py, "beat_to_bar_and_beat"), (beat,))
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        if val.is_none() {
            return Ok(None);
        }
        let m: i32 = val
            .get_item(0)
            .and_then(|v| v.extract())
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        let bib: f64 = val
            .get_item(1)
            .and_then(|v| v.extract())
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        Ok(Some((m, bib)))
    }
}

impl<'py> PipelineGridCallbacks for PyGridCallbacks<'py> {
    fn beat_to_sec(&mut self, beat: f64) -> Option<f64> {
        if !self.has_b2s {
            return None;
        }
        self.obj
            .bind(self.py)
            .call_method1(intern!(self.py, "beat_to_sec"), (beat,))
            .ok()?
            .extract::<f64>()
            .ok()
    }

    fn has_beat_to_sec(&self) -> bool {
        self.has_b2s
    }
}

fn repeat_payload_to_py_dict(py: Python<'_>, payload: &RepeatMapPayload) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item(intern!(py, "schema_version"), payload.schema_version)?;
    out.set_item(intern!(py, "folded"), payload.folded)?;

    let repeats_list = PyList::empty(py);
    let opt_pair = |p: Option<[i32; 2]>| -> PyResult<PyObject> {
        match p {
            Some([a, b]) => Ok(PyList::new(py, [a, b])?.into_any().unbind()),
            None => Ok(py.None()),
        }
    };
    for r in &payload.repeats {
        let rd = PyDict::new(py);
        rd.set_item(intern!(py, "unfolded_pass1"), PyList::new(py, r.unfolded_pass1)?)?;
        rd.set_item(intern!(py, "unfolded_pass2"), PyList::new(py, r.unfolded_pass2)?)?;
        rd.set_item(intern!(py, "volta1_unfolded"), opt_pair(r.volta1_unfolded)?)?;
        rd.set_item(intern!(py, "volta2_unfolded"), opt_pair(r.volta2_unfolded)?)?;
        rd.set_item(intern!(py, "visual_body"), PyList::new(py, r.visual_body)?)?;
        rd.set_item(intern!(py, "visual_volta1"), opt_pair(r.visual_volta1)?)?;
        rd.set_item(intern!(py, "visual_volta2"), opt_pair(r.visual_volta2)?)?;
        rd.set_item(intern!(py, "kept_pass"), r.kept_pass)?;
        rd.set_item(intern!(py, "times"), r.times)?;
        let sim = PyDict::new(py);
        sim.set_item(intern!(py, "pitch_onset_f1"), r.similarity.pitch_onset_f1)?;
        sim.set_item(intern!(py, "pitch_f1"), r.similarity.pitch_f1)?;
        sim.set_item(intern!(py, "rh_f1"), r.similarity.rh_f1)?;
        sim.set_item(intern!(py, "lh_f1"), r.similarity.lh_f1)?;
        sim.set_item(intern!(py, "min_bar_f1"), r.similarity.min_bar_f1)?;
        rd.set_item(intern!(py, "similarity"), sim)?;
        repeats_list.append(rd)?;
    }
    out.set_item(intern!(py, "repeats"), repeats_list)?;

    let tl_list = PyList::empty(py);
    for seg in &payload.playthrough_timeline {
        let sd = PyDict::new(py);
        sd.set_item(intern!(py, "pass_index"), seg.pass_index)?;
        sd.set_item(intern!(py, "unfolded_measures"), PyList::new(py, seg.unfolded_measures)?)?;
        sd.set_item(intern!(py, "visual_measures"), PyList::new(py, seg.visual_measures)?)?;
        sd.set_item(intern!(py, "start_sec"), seg.start_sec)?;
        sd.set_item(intern!(py, "end_sec"), seg.end_sec)?;
        tl_list.append(sd)?;
    }
    out.set_item(intern!(py, "playthrough_timeline"), tl_list)?;

    let u2v = PyDict::new(py);
    for (k, v) in &payload.unfolded_to_visual {
        u2v.set_item(k, *v)?;
    }
    out.set_item(intern!(py, "unfolded_to_visual"), u2v)?;

    let v2u = PyDict::new(py);
    for (k, vals) in &payload.visual_to_unfolded {
        v2u.set_item(k, PyList::new(py, vals)?)?;
    }
    out.set_item(intern!(py, "visual_to_unfolded"), v2u)?;

    let vmt_list = PyList::empty(py);
    for row in &payload.visual_measure_times {
        let rd = PyDict::new(py);
        rd.set_item(intern!(py, "visual_measure"), row.visual_measure)?;
        rd.set_item(intern!(py, "unfolded_measures"), PyList::new(py, &row.unfolded_measures)?)?;
        let passes = PyList::empty(py);
        for p in &row.passes {
            let pd = PyDict::new(py);
            pd.set_item(intern!(py, "pass_index"), p.pass_index)?;
            pd.set_item(intern!(py, "unfolded_measure"), p.unfolded_measure)?;
            pd.set_item(intern!(py, "start_sec"), p.start_sec)?;
            pd.set_item(intern!(py, "end_sec"), p.end_sec)?;
            passes.append(pd)?;
        }
        rd.set_item(intern!(py, "passes"), passes)?;
        vmt_list.append(rd)?;
    }
    out.set_item(intern!(py, "visual_measure_times"), vmt_list)?;
    Ok(out.unbind())
}

fn parse_pair_i32(obj: &Bound<'_, PyAny>) -> PyResult<[i32; 2]> {
    let a: i32 = obj.get_item(0)?.extract()?;
    let b: i32 = obj.get_item(1)?.extract()?;
    Ok([a, b])
}

fn parse_opt_pair_i32(obj: Option<Bound<'_, PyAny>>) -> PyResult<Option<[i32; 2]>> {
    match obj {
        Some(v) if !v.is_none() => Ok(Some(parse_pair_i32(&v)?)),
        _ => Ok(None),
    }
}

fn extract_repeat_payload_from_py(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<RepeatMapPayload>> {
    if obj.is_none() {
        return Ok(None);
    }
    let m = obj.downcast::<PyMapping>()?;
    let schema_version: u32 = m
        .get_item(intern!(py, "schema_version"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or(REPEAT_MAP_SCHEMA_VERSION);
    let folded: bool = m
        .get_item(intern!(py, "folded"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or(false);

    let mut repeats = Vec::new();
    if let Ok(rep_seq) = m.get_item(intern!(py, "repeats")) {
        if !rep_seq.is_none() {
            for item in rep_seq.try_iter()? {
                let it = item?;
                let rm = it.downcast::<PyMapping>()?;
                let sim = if let Ok(s_obj) = rm.get_item(intern!(py, "similarity")) {
                    if let Ok(sm) = s_obj.downcast::<PyMapping>() {
                        RepeatSimilarity {
                            pitch_onset_f1: sm.get_item("pitch_onset_f1").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                            pitch_f1: sm.get_item("pitch_f1").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                            rh_f1: sm.get_item("rh_f1").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                            lh_f1: sm.get_item("lh_f1").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                            min_bar_f1: sm.get_item("min_bar_f1").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                        }
                    } else {
                        RepeatSimilarity {
                            pitch_onset_f1: 0.0,
                            pitch_f1: 0.0,
                            rh_f1: 0.0,
                            lh_f1: 0.0,
                            min_bar_f1: 0.0,
                        }
                    }
                } else {
                    RepeatSimilarity {
                        pitch_onset_f1: 0.0,
                        pitch_f1: 0.0,
                        rh_f1: 0.0,
                        lh_f1: 0.0,
                        min_bar_f1: 0.0,
                    }
                };
                repeats.push(RepeatSectionPayload {
                    unfolded_pass1: parse_pair_i32(&rm.get_item(intern!(py, "unfolded_pass1"))?)?,
                    unfolded_pass2: parse_pair_i32(&rm.get_item(intern!(py, "unfolded_pass2"))?)?,
                    volta1_unfolded: parse_opt_pair_i32(rm.get_item(intern!(py, "volta1_unfolded")).ok())?,
                    volta2_unfolded: parse_opt_pair_i32(rm.get_item(intern!(py, "volta2_unfolded")).ok())?,
                    visual_body: rm
                        .get_item(intern!(py, "visual_body"))
                        .ok()
                        .and_then(|v| parse_pair_i32(&v).ok())
                        .unwrap_or([0, 0]),
                    visual_volta1: parse_opt_pair_i32(rm.get_item(intern!(py, "visual_volta1")).ok())?,
                    visual_volta2: parse_opt_pair_i32(rm.get_item(intern!(py, "visual_volta2")).ok())?,
                    kept_pass: rm.get_item(intern!(py, "kept_pass")).ok().and_then(|v| v.extract().ok()).unwrap_or(1),
                    times: rm.get_item(intern!(py, "times")).ok().and_then(|v| v.extract().ok()).unwrap_or(2),
                    similarity: sim,
                });
            }
        }
    }

    let mut playthrough_timeline = Vec::new();
    if let Ok(tl_seq) = m.get_item(intern!(py, "playthrough_timeline")) {
        if !tl_seq.is_none() {
            for item in tl_seq.try_iter()? {
                let it = item?;
                let sm = it.downcast::<PyMapping>()?;
                playthrough_timeline.push(PlaythroughSegment {
                    pass_index: sm.get_item(intern!(py, "pass_index"))?.extract()?,
                    unfolded_measures: sm
                        .get_item(intern!(py, "unfolded_measures"))
                        .ok()
                        .and_then(|v| parse_pair_i32(&v).ok())
                        .unwrap_or([0, 0]),
                    visual_measures: sm
                        .get_item(intern!(py, "visual_measures"))
                        .ok()
                        .and_then(|v| parse_pair_i32(&v).ok())
                        .unwrap_or([0, 0]),
                    start_sec: sm.get_item(intern!(py, "start_sec"))?.extract()?,
                    end_sec: sm.get_item(intern!(py, "end_sec"))?.extract()?,
                });
            }
        }
    }

    let mut unfolded_to_visual = BTreeMap::new();
    if let Ok(u2v) = m.get_item(intern!(py, "unfolded_to_visual")) {
        if let Ok(d) = u2v.downcast::<PyDict>() {
            for (k, v) in d.iter() {
                if let (Ok(ks), Ok(vi)) = (k.extract::<String>(), v.extract::<i32>()) {
                    unfolded_to_visual.insert(ks, vi);
                }
            }
        }
    }

    let mut visual_to_unfolded = BTreeMap::new();
    if let Ok(v2u) = m.get_item(intern!(py, "visual_to_unfolded")) {
        if let Ok(d) = v2u.downcast::<PyDict>() {
            for (k, v) in d.iter() {
                if let (Ok(ks), Ok(vi)) = (k.extract::<String>(), v.extract::<Vec<i32>>()) {
                    visual_to_unfolded.insert(ks, vi);
                }
            }
        }
    }

    let mut visual_measure_times = Vec::new();
    if let Ok(vmt_seq) = m.get_item(intern!(py, "visual_measure_times")) {
        if !vmt_seq.is_none() {
            for item in vmt_seq.try_iter()? {
                let it = item?;
                let vm = it.downcast::<PyMapping>()?;
                let mut passes = Vec::new();
                if let Ok(p_seq) = vm.get_item(intern!(py, "passes")) {
                    for p_item in p_seq.try_iter()? {
                        let pi = p_item?;
                        let pm = pi.downcast::<PyMapping>()?;
                        passes.push(RepeatPassTime {
                            pass_index: pm.get_item(intern!(py, "pass_index"))?.extract()?,
                            unfolded_measure: pm.get_item(intern!(py, "unfolded_measure"))?.extract()?,
                            start_sec: pm.get_item(intern!(py, "start_sec"))?.extract()?,
                            end_sec: pm.get_item(intern!(py, "end_sec"))?.extract()?,
                        });
                    }
                }
                visual_measure_times.push(VisualMeasureTime {
                    visual_measure: vm.get_item(intern!(py, "visual_measure"))?.extract()?,
                    unfolded_measures: vm.get_item(intern!(py, "unfolded_measures"))?.extract()?,
                    passes,
                });
            }
        }
    }

    Ok(Some(RepeatMapPayload {
        schema_version,
        folded,
        repeats,
        playthrough_timeline,
        unfolded_to_visual,
        visual_to_unfolded,
        visual_measure_times,
    }))
}

struct ExtractedScoreForEngraving {
    notes: Vec<QuantizedNote>,
    pedal_lines: Vec<PedalLine>,
    key_fifths: i32,
    key_mode: String,
    title: Option<String>,
    composer: Option<String>,
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    time_signature: TimeSignature,
    pickup_beats: usize,
    tempo_bpm_median: f64,
    explicit_grid_v2: Option<BeatGridV2>,
    pipeline_meta: EngravingPipelineMetadata,
    custom_callbacks: Option<PyObject>,
}

fn extract_ottava_probs_map(
    _py: Python<'_>,
    obj_opt: Option<&Bound<'_, PyAny>>,
) -> Option<HashMap<String, [f64; 3]>> {
    let obj = obj_opt?;
    if obj.is_none() {
        return None;
    }
    let dict = obj.downcast::<PyDict>().ok()?;
    let mut map = HashMap::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let Ok(nid) = k.extract::<String>() else {
            continue;
        };
        let Ok(vals) = v.extract::<[f64; 3]>() else {
            continue;
        };
        if vals.iter().all(|x| x.is_finite()) {
            map.insert(nid, vals);
        }
    }
    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

fn extract_score_for_engraving(
    py: Python<'_>,
    score_result: &Bound<'_, PyAny>,
) -> PyResult<ExtractedScoreForEngraving> {
    let notes = extract_qnotes(py, &score_result.getattr(intern!(py, "notes"))?)?;
    let pedal_lines = extract_pedal_lines(py, &score_result.getattr(intern!(py, "pedal_lines"))?)?;
    let key_fifths: i32 = score_result.getattr(intern!(py, "key_fifths"))?.extract()?;
    let key_mode: String = score_result
        .getattr(intern!(py, "key_mode"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or_else(|| "major".to_string());
    let title: Option<String> = score_result
        .getattr(intern!(py, "title"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() });
    let composer: Option<String> = score_result
        .getattr(intern!(py, "composer"))
        .ok()
        .and_then(|v| if v.is_none() { None } else { v.extract().ok() });

    let raw_grid = score_result.getattr(intern!(py, "beat_grid"))?;
    let meta_obj = score_result.getattr(intern!(py, "metadata")).ok();
    let meta_dict = meta_obj
        .as_ref()
        .and_then(|m| m.downcast::<PyDict>().ok());

    let mut explicit_grid_v2: Option<BeatGridV2> = None;
    if raw_grid.getattr(intern!(py, "metre_segments")).is_ok()
        && raw_grid.getattr(intern!(py, "beat_to_quarter")).is_ok()
    {
        explicit_grid_v2 = extract_beat_grid_v2(py, &raw_grid).ok();
    }
    if explicit_grid_v2.is_none() {
        if let Some(d) = meta_dict {
            if let Ok(Some(bg2)) = d.get_item(intern!(py, "beat_grid_v2")) {
                if !bg2.is_none() {
                    explicit_grid_v2 = extract_beat_grid_v2(py, &bg2).ok();
                }
            }
        }
    }

    let custom_callbacks = if is_custom_py_grid(py, &raw_grid) {
        Some(raw_grid.clone().unbind())
    } else {
        None
    };

    let (beats_sec, downbeat_indices, time_signature, pickup_beats, tempo_bpm_median) =
        if let Some(ref gv2) = explicit_grid_v2 {
            (
                gv2.beats_sec.clone(),
                gv2.downbeat_indices.clone(),
                gv2.time_signature(),
                gv2.pickup_beats,
                gv2.tempo_bpm_median,
            )
        } else {
            let bs: Vec<f64> = raw_grid
                .getattr(intern!(py, "beats_sec"))?
                .try_iter()?
                .map(|r| r?.extract::<f64>())
                .collect::<PyResult<_>>()?;
            let dbs: Vec<usize> = raw_grid
                .getattr(intern!(py, "downbeat_indices"))?
                .try_iter()?
                .map(|r| r?.extract::<usize>())
                .collect::<PyResult<_>>()?;
            let ts = extract_ts_any(py, &raw_grid.getattr(intern!(py, "time_signature"))?)?;
            let pb: usize = raw_grid
                .getattr(intern!(py, "pickup_beats"))
                .and_then(|v| v.extract())
                .unwrap_or(0);
            let bpm: f64 = raw_grid
                .getattr(intern!(py, "tempo_bpm_median"))
                .and_then(|v| v.extract())
                .unwrap_or(120.0);
            (bs, dbs, ts, pb, bpm)
        };

    let mut pipeline_meta = EngravingPipelineMetadata::default();
    if let Ok(top_ott) = score_result.getattr(intern!(py, "note_ottava_probs")) {
        pipeline_meta.note_ottava_probs = extract_ottava_probs_map(py, Some(&top_ott));
    }

    if let Some(d) = meta_dict {
        if let Ok(Some(ms)) = d.get_item(intern!(py, "metre_segments")) {
            pipeline_meta.metre_segments = extract_segment_rows(&ms, 3, "metre_segments", |it| {
                Ok((
                    it[0].extract::<i32>()?,
                    it[1].extract::<i32>()?,
                    extract_ts_any(py, &it[2])?,
                ))
            })?;
        }
        if let Ok(Some(mq)) = d.get_item(intern!(py, "metre_qpb_segments")) {
            pipeline_meta.metre_qpb_segments =
                extract_segment_rows(&mq, 3, "metre_qpb_segments", |it| {
                    Ok((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        it[2].extract::<f64>()?.max(0.0625),
                    ))
                })?;
        }
        if let Ok(Some(pq)) = d.get_item(intern!(py, "pickup_quarters")) {
            if !pq.is_none() {
                pipeline_meta.pickup_quarters = Some(pq.extract()?);
            }
        }
        if let Ok(Some(bsq)) = d.get_item(intern!(py, "bar_start_quarters")) {
            if !bsq.is_none()
                && !bsq.is_instance_of::<PyString>()
                && !bsq.is_instance_of::<PyBytes>()
            {
                pipeline_meta.bar_start_quarters = Some(bsq.extract()?);
            }
        }
        if let Ok(Some(ks)) = d.get_item(intern!(py, "key_segments")) {
            pipeline_meta.key_segments = extract_segment_rows(&ks, 4, "key_segments", |it| {
                Ok((
                    it[0].extract::<i32>()?,
                    it[1].extract::<i32>()?,
                    it[2].extract::<i32>()?,
                    it[3].extract::<String>()?,
                ))
            })?;
        }
        if let Ok(Some(ts_s)) = d.get_item(intern!(py, "tempo_segments")) {
            pipeline_meta.tempo_segments =
                extract_segment_rows(&ts_s, 3, "tempo_segments", |it| {
                    Ok((
                        it[0].extract::<i32>()?,
                        it[1].extract::<i32>()?,
                        it[2].extract::<f64>()?,
                    ))
                })?;
        }
        if pipeline_meta.note_ottava_probs.is_none() {
            if let Ok(Some(mo)) = d.get_item(intern!(py, "note_ottava_probs")) {
                pipeline_meta.note_ottava_probs = extract_ottava_probs_map(py, Some(&mo));
            }
        }
        if let Ok(Some(cs)) = d.get_item(intern!(py, "clef_segments")) {
            if !cs.is_none() {
                pipeline_meta.explicit_clef_segments =
                    Some(crate::musicxml::parse_clef_segments_metadata_raw(&cs)?);
            }
        }
        let ott_obj = d
            .get_item(intern!(py, "ottava_config"))
            .ok()
            .flatten()
            .filter(|v| !v.is_none())
            .or_else(|| {
                d.get_item(intern!(py, "ottava"))
                    .ok()
                    .flatten()
                    .filter(|v| !v.is_none())
            });
        if let Some(ref oo) = ott_obj {
            pipeline_meta.ottava_config = extract_ottava_config(Some(oo))?;
        }
        if let Ok(Some(rm_obj)) = d.get_item(intern!(py, "repeat_map")) {
            if let Ok(rm) = extract_repeat_payload_from_py(py, &rm_obj) {
                pipeline_meta.repeat_map = rm;
            }
        }
        if let Ok(Some(mm_obj)) = d.get_item(intern!(py, "measure_map")) {
            if !mm_obj.is_none() {
                let mut rows = Vec::new();
                for item in mm_obj.try_iter()? {
                    let it = item?;
                    if let Ok(md) = it.downcast::<PyMapping>() {
                        if let (Ok(m), Ok(ss)) = (
                            md.get_item(intern!(py, "measure")).and_then(|v| v.extract::<i32>()),
                            md.get_item(intern!(py, "start_sec")).and_then(|v| v.extract::<f64>()),
                        ) {
                            rows.push(MeasureMapEntry {
                                measure: m,
                                is_pickup: md.get_item("is_pickup").ok().and_then(|v| v.extract().ok()).unwrap_or(m == 0),
                                display_time_signature: md.get_item("display_time_signature").ok().and_then(|v| v.extract().ok()).unwrap_or_else(|| "4/4".to_string()),
                                nominal_time_signature: md.get_item("nominal_time_signature").ok().and_then(|v| v.extract().ok()).unwrap_or_else(|| "4/4".to_string()),
                                start_beat: md.get_item("start_beat").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                                end_beat: md.get_item("end_beat").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                                start_quarter: md.get_item("start_quarter").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                                end_quarter: md.get_item("end_quarter").ok().and_then(|v| v.extract().ok()).unwrap_or(0.0),
                                start_sec: ss,
                                end_sec: md.get_item("end_sec").ok().and_then(|v| v.extract().ok()).unwrap_or(ss),
                            });
                        }
                    }
                }
                if !rows.is_empty() {
                    pipeline_meta.measure_map = Some(rows);
                }
            }
        }
    }

    Ok(ExtractedScoreForEngraving {
        notes,
        pedal_lines,
        key_fifths,
        key_mode,
        title,
        composer,
        beats_sec,
        downbeat_indices,
        time_signature,
        pickup_beats,
        tempo_bpm_median,
        explicit_grid_v2,
        pipeline_meta,
        custom_callbacks,
    })
}

fn extract_repeat_config(
    _py: Python<'_>,
    obj_opt: Option<&Bound<'_, PyAny>>,
) -> PyResult<RepeatConfig> {
    let mut cfg = RepeatConfig::default();
    let Some(obj) = obj_opt else {
        return Ok(cfg);
    };
    if obj.is_none() {
        return Ok(cfg);
    }
    let get_f64 = |k: &str| -> PyResult<Option<f64>> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            Ok(d.get_item(k).ok().and_then(|v| v.extract().ok()))
        } else {
            Ok(obj.getattr(k).ok().and_then(|v| v.extract().ok()))
        }
    };
    let get_usize = |k: &str| -> PyResult<Option<usize>> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            Ok(d.get_item(k).ok().and_then(|v| v.extract().ok()))
        } else {
            Ok(obj.getattr(k).ok().and_then(|v| v.extract().ok()))
        }
    };
    if let Some(v) = get_usize("min_bars")? { cfg.min_bars = v; }
    if let Some(v) = get_usize("max_volta_bars")? { cfg.max_volta_bars = v; }
    if let Some(v) = get_f64("min_mean_notes_per_bar")? { cfg.min_mean_notes_per_bar = v; }
    if let Some(v) = get_usize("min_total_notes_per_pass")? { cfg.min_total_notes_per_pass = v; }
    if let Some(v) = get_f64("coarse_cosine_thresh")? { cfg.coarse_cosine_thresh = v; }
    if let Some(v) = get_f64("pitch_onset_f1_thresh")? { cfg.pitch_onset_f1_thresh = v; }
    if let Some(v) = get_f64("pitch_f1_thresh")? { cfg.pitch_f1_thresh = v; }
    if let Some(v) = get_f64("min_bar_pitch_f1_thresh")? { cfg.min_bar_pitch_f1_thresh = v; }
    if let Some(v) = get_f64("per_staff_f1_thresh")? { cfg.per_staff_f1_thresh = v; }
    if let Some(v) = get_f64("volta_distinct_f1_max")? { cfg.volta_distinct_f1_max = v; }
    Ok(cfg)
}

fn extract_ottava_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<Option<OttavaConfig>> {
    let Some(obj) = obj_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let get_item_any = |k: &str| -> Option<Bound<'_, PyAny>> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok()
        } else {
            obj.getattr(k).ok()
        }
    };
    let mut cfg = OttavaConfig::default();
    if let Some(v) = get_item_any("min_notes").and_then(|v| v.extract::<usize>().ok()) { cfg.min_notes = v; }
    if let Some(v) = get_item_any("min_quarters").and_then(|v| v.extract::<f64>().ok()) { cfg.min_quarters = v; }
    if let Some(v) = get_item_any("treble_min_pitch").and_then(|v| v.extract::<i32>().ok()) { cfg.treble_min_pitch = v; }
    if let Some(v) = get_item_any("treble_high_median").and_then(|v| v.extract::<i32>().ok()) { cfg.treble_high_median = v; }
    if let Some(v) = get_item_any("treble_high_peak").and_then(|v| v.extract::<i32>().ok()) { cfg.treble_high_peak = v; }
    if let Some(v) = get_item_any("bass_max_pitch").and_then(|v| v.extract::<i32>().ok()) { cfg.bass_max_pitch = v; }
    if let Some(v) = get_item_any("bass_low_median").and_then(|v| v.extract::<i32>().ok()) { cfg.bass_low_median = v; }
    if let Some(v) = get_item_any("bass_low_trough").and_then(|v| v.extract::<i32>().ok()) { cfg.bass_low_trough = v; }
    if let Some(v) = get_item_any("switch_cost").and_then(|v| v.extract::<f64>().ok()) { cfg.switch_cost = v; }
    if let Some(v) = get_item_any("neural_weight") {
        if !v.is_none() {
            cfg.neural_weight = Some(v.extract::<f64>()?);
        }
    }
    if let Some(v) = get_item_any("neural_weight_8va") {
        if !v.is_none() {
            cfg.neural_weight_8va = Some(v.extract::<f64>()?);
        }
    }
    if let Some(v) = get_item_any("neural_weight_8vb") {
        if !v.is_none() {
            cfg.neural_weight_8vb = Some(v.extract::<f64>()?);
        }
    }
    if let Some(v) = get_item_any("cost_8va").and_then(|v| v.extract::<f64>().ok()) { cfg.cost_8va = v; }
    if let Some(v) = get_item_any("cost_8vb").and_then(|v| v.extract::<f64>().ok()) { cfg.cost_8vb = v; }
    if let Some(v) = get_item_any("bias_8va").and_then(|v| v.extract::<f64>().ok()) { cfg.bias_8va = v; }
    if let Some(v) = get_item_any("bias_8vb").and_then(|v| v.extract::<f64>().ok()) { cfg.bias_8vb = v; }
    Ok(Some(cfg))
}

fn ottava_runtime_to_py_dict<'py>(
    py: Python<'py>,
    oc: &OttavaRuntimeConfig,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("min_notes", oc.min_notes)?;
    d.set_item("min_quarters", oc.min_quarters)?;
    d.set_item("treble_min_pitch", oc.treble_min_pitch)?;
    d.set_item("treble_high_median", oc.treble_high_median)?;
    d.set_item("treble_high_peak", oc.treble_high_peak)?;
    d.set_item("bass_max_pitch", oc.bass_max_pitch)?;
    d.set_item("bass_low_median", oc.bass_low_median)?;
    d.set_item("bass_low_trough", oc.bass_low_trough)?;
    d.set_item("switch_cost", oc.switch_cost)?;
    d.set_item("neural_weight", oc.neural_weight)?;
    d.set_item("neural_weight_8va", oc.neural_weight_8va)?;
    d.set_item("neural_weight_8vb", oc.neural_weight_8vb)?;
    d.set_item("cost_8va", oc.cost_8va)?;
    d.set_item("cost_8vb", oc.cost_8vb)?;
    d.set_item("bias_8va", oc.bias_8va)?;
    d.set_item("bias_8vb", oc.bias_8vb)?;
    Ok(d)
}

fn extract_rolled_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<RolledChordConfig> {
    let mut cfg = RolledChordConfig::default();
    let Some(obj) = obj_opt else {
        return Ok(cfg);
    };
    if obj.is_none() {
        return Ok(cfg);
    }
    let get_f64 = |k: &str| -> Option<f64> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_usize = |k: &str| -> Option<usize> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_i32 = |k: &str| -> Option<i32> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    if let Some(v) = get_usize("min_notes") { cfg.min_notes = v; }
    if let Some(v) = get_f64("min_step_sec") { cfg.min_step_sec = v; }
    if let Some(v) = get_f64("max_step_sec") { cfg.max_step_sec = v; }
    if let Some(v) = get_f64("max_span_sec") { cfg.max_span_sec = v; }
    if let Some(v) = get_f64("max_ibi_fraction") { cfg.max_ibi_fraction = v; }
    if let Some(v) = get_i32("min_pitch_span") { cfg.min_pitch_span = v; }
    if let Some(v) = get_i32("min_max_interval") { cfg.min_max_interval = v; }
    if let Some(v) = get_f64("max_bar_anticipation_sec") { cfg.max_bar_anticipation_sec = v; }
    if let Some(v) = get_f64("max_onset_quarter_spread") { cfg.max_onset_quarter_spread = v; }
    if let Some(v) = get_f64("overlap_tol_sec") { cfg.overlap_tol_sec = v; }
    if let Some(v) = get_f64("pedal_overlap_tol_sec") { cfg.pedal_overlap_tol_sec = v; }
    if let Some(v) = get_f64("min_hold_past_last_sec") { cfg.min_hold_past_last_sec = v; }
    if let Some(v) = get_f64("min_median_hold_past_last_sec") { cfg.min_median_hold_past_last_sec = v; }
    Ok(cfg)
}

fn extract_simplify_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SimplifyConfig>> {
    let Some(obj) = obj_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let get_str = |k: &str| -> Option<String> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let mode = get_str("mode").unwrap_or_else(|| "clean".to_string());
    let mut cfg = score_engraving::get_simplify_config(&mode).map_err(engr_err)?;
    let get_bool = |k: &str| -> Option<bool> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_f64 = |k: &str| -> Option<f64> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_i32 = |k: &str| -> Option<i32> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_opt_i32 = |k: &str| -> Option<Option<i32>> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    let get_usize = |k: &str| -> Option<usize> {
        if let Ok(d) = obj.downcast::<PyMapping>() {
            d.get_item(k).ok().and_then(|v| v.extract().ok())
        } else {
            obj.getattr(k).ok().and_then(|v| v.extract().ok())
        }
    };
    if let Some(v) = get_bool("drop_ghost_notes") { cfg.drop_ghost_notes = v; }
    if let Some(v) = get_i32("ghost_min_abs_vel") { cfg.ghost_min_abs_vel = v; }
    if let Some(v) = get_opt_i32("ghost_max_abs_vel") { cfg.ghost_max_abs_vel = v; }
    if let Some(v) = get_f64("ghost_percentile") { cfg.ghost_percentile = v; }
    if let Some(v) = get_i32("ghost_vel_contrast") { cfg.ghost_vel_contrast = v; }
    if let Some(v) = get_f64("ghost_window_sec") { cfg.ghost_window_sec = v; }
    if let Some(v) = get_f64("ghost_max_dur_quarter") { cfg.ghost_max_dur_quarter = v; }
    if let Some(v) = get_f64("ghost_max_dur_sec") { cfg.ghost_max_dur_sec = v; }
    if let Some(v) = get_bool("cap_chords") { cfg.cap_chords = v; }
    if let Some(v) = get_usize("max_rh_chord_notes") { cfg.max_rh_chord_notes = v; }
    if let Some(v) = get_usize("max_lh_chord_notes") { cfg.max_lh_chord_notes = v; }
    if let Some(v) = get_opt_i32("max_hand_span_semitones") { cfg.max_hand_span_semitones = v; }
    if let Some(v) = get_usize("max_voices_per_staff") { cfg.max_voices_per_staff = v; }
    Ok(Some(cfg))
}

#[pyfunction]
fn default_runtime_config_json() -> PyResult<String> {
    rs_default_runtime_config_json().map_err(to_py_err)
}

#[pyfunction]
fn default_runtime_config_v1_json() -> PyResult<String> {
    rs_default_runtime_config_v1_json().map_err(to_py_err)
}

#[pyfunction]
fn default_runtime_config_v1_1_json() -> PyResult<String> {
    rs_default_runtime_config_v1_1_json().map_err(to_py_err)
}

#[pyfunction]
fn default_runtime_config_v1_2_json() -> PyResult<String> {
    rs_default_runtime_config_v1_2_json().map_err(to_py_err)
}

#[pyfunction]
fn default_runtime_config_v2_json() -> PyResult<String> {
    rs_default_runtime_config_v2_json().map_err(to_py_err)
}

fn stitched55_to_py_dict(py: Python<'_>, st: Model1StitchedPredictions55) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    let tf = st.total_frames;
    let tt = st.total_tokens;
    out.set_item("event_logits", vec_to_py2_f32(py, st.event_logits.data, tf, NUM_EVENT_CLASSES)?)?;
    out.set_item("event_probs", vec_to_py2_f32(py, st.event_probs.data, tf, NUM_EVENT_CLASSES)?)?;
    out.set_item("ibi_probs", vec_to_py2_f32(py, st.ibi_probs.data, tf, NUM_IBI_BINS)?)?;
    out.set_item("ibi_probs_55", vec_to_py2_f32(py, st.ibi_probs_55.data, tf, NUM_IBI_BINS_55)?)?;
    out.set_item("phase_sc", vec_to_py2_f32(py, st.phase_sc.data, tf, 2)?)?;
    out.set_item("subframe", vec_to_py1_f32(py, st.subframe))?;
    out.set_item("subbeat_probs", vec_to_py1_f32(py, st.subbeat_probs))?;
    out.set_item("grouping_logits", vec_to_py2_f32(py, st.grouping_logits.data, tt, NUM_PULSE_GROUPINGS)?)?;
    out.set_item("written_ts_logits", vec_to_py2_f32(py, st.written_ts_logits.data, tt, NUM_WRITTEN_TS)?)?;
    out.set_item("ts_change_probs", vec_to_py1_f32(py, st.ts_change_probs))?;
    Ok(out.unbind())
}

fn py_dict_to_stitched55(py: Python<'_>, d: &Bound<'_, PyMapping>) -> PyResult<Model1StitchedPredictions55> {
    let (ev_l, ev_sh) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "event_logits"))?)?;
    let (ev_p, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "event_probs"))?)?;
    let (i49, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "ibi_probs"))?)?;
    let (i55, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "ibi_probs_55"))?)?;
    let (ph, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "phase_sc"))?)?;
    let (sf, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "subframe"))?)?;
    let (sb, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "subbeat_probs"))?)?;
    let (grp, grp_sh) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "grouping_logits"))?)?;
    let (wts, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "written_ts_logits"))?)?;
    let (chg, _) = extract_f32_flat_and_shape(py, &d.get_item(intern!(py, "ts_change_probs"))?)?;
    let tf = ev_sh.first().copied().unwrap_or(0);
    let tt = grp_sh.first().copied().unwrap_or(0);
    Ok(Model1StitchedPredictions55 {
        total_frames: tf,
        total_tokens: tt,
        event_logits: MatrixF32::from_vec(ev_l, tf, NUM_EVENT_CLASSES).map_err(to_py_err)?,
        event_probs: MatrixF32::from_vec(ev_p, tf, NUM_EVENT_CLASSES).map_err(to_py_err)?,
        ibi_probs: MatrixF32::from_vec(i49, tf, NUM_IBI_BINS).map_err(to_py_err)?,
        ibi_probs_55: MatrixF32::from_vec(i55, tf, NUM_IBI_BINS_55).map_err(to_py_err)?,
        phase_sc: MatrixF32::from_vec(ph, tf, 2).map_err(to_py_err)?,
        subframe: sf,
        subbeat_probs: sb,
        grouping_logits: MatrixF32::from_vec(grp, tt, NUM_PULSE_GROUPINGS).map_err(to_py_err)?,
        written_ts_logits: MatrixF32::from_vec(wts, tt, NUM_WRITTEN_TS).map_err(to_py_err)?,
        ts_change_probs: chg,
    })
}

#[pyfunction]
#[pyo3(signature = (total_frames, window_frames, starts, event_logits, ibi_logits, phase_sc, subframe, subbeat_logits, grouping_logits, written_ts_logits, ts_change_logits, *, event_temp=1.0, event_bias=None))]
#[allow(clippy::too_many_arguments)]
fn m1_stitch_v13_55<'py>(
    py: Python<'py>,
    total_frames: usize,
    window_frames: usize,
    starts: Vec<usize>,
    event_logits: &Bound<'py, PyAny>,
    ibi_logits: &Bound<'py, PyAny>,
    phase_sc: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    subbeat_logits: Option<&Bound<'py, PyAny>>,
    grouping_logits: &Bound<'py, PyAny>,
    written_ts_logits: &Bound<'py, PyAny>,
    ts_change_logits: &Bound<'py, PyAny>,
    event_temp: f64,
    event_bias: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let ev_flat = flatten_f32_windows(py, event_logits)?;
    let ibi_flat = flatten_f32_windows(py, ibi_logits)?;
    let ph_flat = flatten_f32_windows(py, phase_sc)?;
    let sf_flat = flatten_f32_windows(py, subframe)?;
    let sb_flat = match subbeat_logits {
        Some(obj) if !obj.is_none() => Some(flatten_f32_windows(py, obj)?),
        _ => None,
    };
    let grp_flat = flatten_f32_windows(py, grouping_logits)?;
    let wts_flat = flatten_f32_windows(py, written_ts_logits)?;
    let chg_flat = flatten_f32_windows(py, ts_change_logits)?;
    let bias_arr: Option<[f64; 3]> = match event_bias {
        Some(obj) if !obj.is_none() => {
            let (v, _) = extract_f64_flat_and_shape(py, obj)?;
            if v.is_empty() { None } else if v.len() == 3 { Some([v[0], v[1], v[2]]) }
            else { return Err(PyValueError::new_err(format!("event_bias must have length 3, got {}", v.len()))); }
        }
        _ => None,
    };
    let st = rs_stitch_model1_v13_55(
        total_frames,
        window_frames,
        &starts,
        &Model1WindowOutputs {
            event_logits: &ev_flat,
            ibi_logits: &ibi_flat,
            phase_sc: &ph_flat,
            subframe: &sf_flat,
            subbeat_logits: sb_flat.as_deref(),
            grouping_logits: &grp_flat,
            written_ts_logits: &wts_flat,
            ts_change_logits: &chg_flat,
        },
        event_temp,
        bias_arr,
    )
    .map_err(to_py_err)?;
    stitched55_to_py_dict(py, st)
}

#[pyfunction]
#[pyo3(signature = (total_frames, window_frames, starts, event_logits, ibi_logits, phase_sc, subframe, subbeat_logits, grouping_logits, written_ts_logits, ts_change_logits, *, event_temp=1.0, event_bias=None))]
#[allow(clippy::too_many_arguments)]
fn m1_stitch_v14_log_55<'py>(
    py: Python<'py>,
    total_frames: usize,
    window_frames: usize,
    starts: Vec<usize>,
    event_logits: &Bound<'py, PyAny>,
    ibi_logits: &Bound<'py, PyAny>,
    phase_sc: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    subbeat_logits: Option<&Bound<'py, PyAny>>,
    grouping_logits: &Bound<'py, PyAny>,
    written_ts_logits: &Bound<'py, PyAny>,
    ts_change_logits: &Bound<'py, PyAny>,
    event_temp: f64,
    event_bias: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let ev_flat = flatten_f32_windows(py, event_logits)?;
    let ibi_flat = flatten_f32_windows(py, ibi_logits)?;
    let ph_flat = flatten_f32_windows(py, phase_sc)?;
    let sf_flat = flatten_f32_windows(py, subframe)?;
    let sb_flat = match subbeat_logits {
        Some(obj) if !obj.is_none() => Some(flatten_f32_windows(py, obj)?),
        _ => None,
    };
    let grp_flat = flatten_f32_windows(py, grouping_logits)?;
    let wts_flat = flatten_f32_windows(py, written_ts_logits)?;
    let chg_flat = flatten_f32_windows(py, ts_change_logits)?;
    let bias_arr: Option<[f64; 3]> = match event_bias {
        Some(obj) if !obj.is_none() => {
            let (v, _) = extract_f64_flat_and_shape(py, obj)?;
            if v.is_empty() { None } else if v.len() == 3 { Some([v[0], v[1], v[2]]) }
            else { return Err(PyValueError::new_err(format!("event_bias must have length 3, got {}", v.len()))); }
        }
        _ => None,
    };
    let st = rs_stitch_model1_v14_log_55(
        total_frames,
        window_frames,
        &starts,
        &Model1WindowOutputs {
            event_logits: &ev_flat,
            ibi_logits: &ibi_flat,
            phase_sc: &ph_flat,
            subframe: &sf_flat,
            subbeat_logits: sb_flat.as_deref(),
            grouping_logits: &grp_flat,
            written_ts_logits: &wts_flat,
            ts_change_logits: &chg_flat,
        },
        event_temp,
        bias_arr,
    )
    .map_err(to_py_err)?;
    stitched55_to_py_dict(py, st)
}

#[pyfunction]
fn m1_blend_emissions_log_domain(
    py: Python<'_>,
    em_a: &Bound<'_, PyMapping>,
    em_b: &Bound<'_, PyMapping>,
    w_b: f64,
) -> PyResult<Py<PyDict>> {
    let a = py_dict_to_stitched55(py, em_a)?;
    let b = py_dict_to_stitched55(py, em_b)?;
    let blended = rs_blend_m1_emissions_log_domain(&a, &b, w_b).map_err(to_py_err)?;
    stitched55_to_py_dict(py, blended)
}

#[pyfunction]
fn validate_runtime_config_json(json_str: &str) -> PyResult<String> {
    rs_validate_runtime_config_json(json_str).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (x_full, window_frames=M1_WINDOW_FRAMES, hop_frames=M1_HOP_FRAMES, batch_size=8, expected_dim=M1_INPUT_DIM_V7, global_tokens=192))]
fn m1_plan_windows<'py>(
    py: Python<'py>,
    x_full: &Bound<'py, PyAny>,
    window_frames: usize,
    hop_frames: usize,
    batch_size: usize,
    expected_dim: usize,
    global_tokens: usize,
) -> PyResult<(Vec<usize>, Vec<M1BatchPyTuple<'py>>)> {
    let (flat, shape) = extract_f32_flat_and_shape(py, x_full)?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "x_full must be 2D [T, D], got shape {shape:?}"
        )));
    }
    let mat = MatrixF32::from_vec(flat, shape[0], shape[1]).map_err(to_py_err)?;
    let plan = rs_plan_model1_windows(
        &mat,
        window_frames,
        hop_frames,
        batch_size,
        expected_dim,
        global_tokens,
    )
    .map_err(to_py_err)?;

    let mut out_batches = Vec::with_capacity(plan.batches.len());
    for b in plan.batches {
        let x_arr = vec_to_py3_f32(py, b.x, b.pad_b, window_frames, plan.feature_dim)?;
        let m_arr = vec_to_py2_f32(py, b.valid_mask, b.pad_b, window_frames)?;
        let xg_arr = match b.x_global {
            Some(xg) => Some(vec_to_py3_f32(
                py,
                xg,
                b.pad_b,
                plan.global_tokens,
                score_domain::vocabulary::M1_GLOBAL_DIM,
            )?),
            None => None,
        };
        let gm_arr = match b.global_mask {
            Some(gm) => Some(vec_to_py2_f32(py, gm, b.pad_b, plan.global_tokens)?),
            None => None,
        };
        out_batches.push((x_arr, m_arr, xg_arr, gm_arr, b.real_n, b.pad_b));
    }
    Ok((plan.starts, out_batches))
}

#[pyfunction]
#[pyo3(signature = (total_frames, window_frames, starts, event_logits, ibi_logits, phase_sc, subframe, subbeat_logits, grouping_logits, written_ts_logits, ts_change_logits, *, event_temp=1.0, event_bias=None, prior_logit_offsets=None))]
#[allow(clippy::too_many_arguments)]
fn m1_stitch_predictions<'py>(
    py: Python<'py>,
    total_frames: usize,
    window_frames: usize,
    starts: Vec<usize>,
    event_logits: &Bound<'py, PyAny>,
    ibi_logits: &Bound<'py, PyAny>,
    phase_sc: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    subbeat_logits: Option<&Bound<'py, PyAny>>,
    grouping_logits: &Bound<'py, PyAny>,
    written_ts_logits: &Bound<'py, PyAny>,
    ts_change_logits: &Bound<'py, PyAny>,
    event_temp: f64,
    event_bias: Option<&Bound<'py, PyAny>>,
    prior_logit_offsets: Option<&Bound<'py, PyDict>>,
) -> PyResult<Py<PyDict>> {
    let ev_flat = flatten_f32_windows(py, event_logits)?;
    let ibi_flat = flatten_f32_windows(py, ibi_logits)?;
    let ph_flat = flatten_f32_windows(py, phase_sc)?;
    let sf_flat = flatten_f32_windows(py, subframe)?;
    let sb_flat = match subbeat_logits {
        Some(obj) if !obj.is_none() => Some(flatten_f32_windows(py, obj)?),
        _ => None,
    };
    let grp_flat = flatten_f32_windows(py, grouping_logits)?;
    let wts_flat = flatten_f32_windows(py, written_ts_logits)?;
    let chg_flat = flatten_f32_windows(py, ts_change_logits)?;

    let bias_arr: Option<[f64; 3]> = match event_bias {
        Some(obj) if !obj.is_none() => {
            let (v, _) = extract_f64_flat_and_shape(py, obj)?;
            if v.is_empty() {
                None
            } else if v.len() == 3 {
                Some([v[0], v[1], v[2]])
            } else {
                return Err(PyValueError::new_err(format!(
                    "event_bias must have length 3, got {}",
                    v.len()
                )));
            }
        }
        _ => None,
    };

    let priors: Option<BTreeMap<String, Vec<f64>>> = match prior_logit_offsets {
        Some(d) => {
            let mut m = BTreeMap::new();
            for (k, v) in d.iter() {
                let ks: String = k.extract()?;
                let (vals, _) = extract_f64_flat_and_shape(py, &v)?;
                m.insert(ks, vals);
            }
            Some(m)
        }
        None => None,
    };

    let stitched = rs_stitch_model1_predictions(
        total_frames,
        window_frames,
        &starts,
        &Model1WindowOutputs {
            event_logits: &ev_flat,
            ibi_logits: &ibi_flat,
            phase_sc: &ph_flat,
            subframe: &sf_flat,
            subbeat_logits: sb_flat.as_deref(),
            grouping_logits: &grp_flat,
            written_ts_logits: &wts_flat,
            ts_change_logits: &chg_flat,
        },
        event_temp,
        bias_arr,
        priors.as_ref(),
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let tf = stitched.total_frames;
    let tt = stitched.total_tokens;
    out.set_item("event_logits", vec_to_py2_f32(py, stitched.event_logits.data, tf, NUM_EVENT_CLASSES)?)?;
    out.set_item("event_probs", vec_to_py2_f32(py, stitched.event_probs.data, tf, NUM_EVENT_CLASSES)?)?;
    out.set_item("ibi_probs", vec_to_py2_f32(py, stitched.ibi_probs.data, tf, NUM_IBI_BINS)?)?;
    out.set_item("phase_sc", vec_to_py2_f32(py, stitched.phase_sc.data, tf, 2)?)?;
    out.set_item("subframe", vec_to_py1_f32(py, stitched.subframe))?;
    out.set_item("subbeat_probs", vec_to_py1_f32(py, stitched.subbeat_probs))?;
    out.set_item("grouping_logits", vec_to_py2_f32(py, stitched.grouping_logits.data, tt, NUM_PULSE_GROUPINGS)?)?;
    out.set_item("written_ts_logits", vec_to_py2_f32(py, stitched.written_ts_logits.data, tt, NUM_WRITTEN_TS)?)?;
    out.set_item("ts_change_probs", vec_to_py1_f32(py, stitched.ts_change_probs))?;
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (ordered_notes, pedals, grid, *, offset_semantics=0.0, window_notes=M2_WINDOW_NOTES, stride_notes=M2_STRIDE_NOTES, batch_size=16))]
#[allow(clippy::too_many_arguments)]
fn m2_build_pass1_plan<'py>(
    py: Python<'py>,
    ordered_notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    grid: &Bound<'py, PyAny>,
    offset_semantics: f64,
    window_notes: usize,
    stride_notes: usize,
    batch_size: usize,
) -> PyResult<(
    Vec<usize>,
    Vec<Bound<'py, PyArray2<f32>>>,
    Vec<Bound<'py, PyArray1<f32>>>,
    Vec<M2Pass2BatchPyTuple<'py>>,
)> {
    let n_vec = extract_notes(py, ordered_notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let g_val = extract_beat_grid_v2(py, grid)?;
    let plan = rs_build_model2_pass1_plan(
        &n_vec,
        &p_vec,
        &g_val,
        offset_semantics,
        window_notes,
        stride_notes,
        batch_size,
    )
    .map_err(to_py_err)?;

    let mut x1_wins = Vec::with_capacity(plan.x1_windows.len());
    for mat in plan.x1_windows {
        x1_wins.push(vec_to_py2_f32(py, mat.data, mat.rows, mat.cols)?);
    }
    let m_wins: Vec<_> = plan
        .mask_windows
        .into_iter()
        .map(|mv| vec_to_py1_f32(py, mv))
        .collect();
    let mut batches = Vec::with_capacity(plan.batches.len());
    for b in plan.batches {
        let xa = vec_to_py3_f32(
            py,
            b.x,
            b.pad_b,
            window_notes,
            score_domain::vocabulary::M2_PASS1_DIM,
        )?;
        let ma = vec_to_py2_f32(py, b.valid_mask, b.pad_b, window_notes)?;
        batches.push((xa, ma, b.real_n, b.pad_b));
    }
    Ok((plan.starts, x1_wins, m_wins, batches))
}

#[pyfunction]
fn m2_stitch_pass1_predictions<'py>(
    py: Python<'py>,
    n_total: usize,
    starts: Vec<usize>,
    onset_windows: &Bound<'py, PyAny>,
    staff_windows: &Bound<'py, PyAny>,
    scale_windows: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let on_flat = flatten_f32_windows(py, onset_windows)?;
    let st_flat = flatten_f32_windows(py, staff_windows)?;
    let sc_flat = flatten_f32_windows(py, scale_windows)?;
    let stitched =
        rs_stitch_model2_pass1_predictions(n_total, &starts, &on_flat, &st_flat, &sc_flat)
            .map_err(to_py_err)?;
    Ok((
        vec_to_py2_f64(py, stitched.onset_logits, n_total, NUM_ONSET_CLASSES)?,
        vec_to_py2_f64(py, stitched.staff_logits, n_total, 2)?,
        vec_to_py1_f32(py, stitched.scale_probs.to_vec()),
    ))
}

#[pyfunction]
#[pyo3(signature = (starts, base_windows, mask_windows, extra_full, *, window_notes=M2_WINDOW_NOTES, batch_size=16))]
fn m2_plan_pass2_batches<'py>(
    py: Python<'py>,
    starts: Vec<usize>,
    base_windows: &Bound<'py, PyAny>,
    mask_windows: &Bound<'py, PyAny>,
    extra_full: &Bound<'py, PyAny>,
    window_notes: usize,
    batch_size: usize,
) -> PyResult<Vec<M2Pass2BatchPyTuple<'py>>> {
    let mut base_mats = Vec::new();
    for item in base_windows.try_iter()? {
        let (flat, shape) = extract_f32_flat_and_shape(py, &item?)?;
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "base_window must be 2D, got {shape:?}"
            )));
        }
        base_mats.push(MatrixF32::from_vec(flat, shape[0], shape[1]).map_err(to_py_err)?);
    }
    let mut mask_vecs = Vec::new();
    for item in mask_windows.try_iter()? {
        let (flat, _) = extract_f32_flat_and_shape(py, &item?)?;
        mask_vecs.push(flat);
    }
    let (ex_flat, ex_shape) = extract_f32_flat_and_shape(py, extra_full)?;
    if ex_shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "extra_full must be 2D, got {ex_shape:?}"
        )));
    }
    let ex_mat = MatrixF32::from_vec(ex_flat, ex_shape[0], ex_shape[1]).map_err(to_py_err)?;
    let batches = rs_plan_model2_pass2_batches(
        &starts,
        &base_mats,
        &mask_vecs,
        &ex_mat,
        window_notes,
        batch_size,
    )
    .map_err(to_py_err)?;
    let mut out = Vec::with_capacity(batches.len());
    for b in batches {
        let xa = vec_to_py3_f32(py, b.x, b.pad_b, window_notes, b.pass2_dim)?;
        let ma = vec_to_py2_f32(py, b.valid_mask, b.pad_b, window_notes)?;
        out.push((xa, ma, b.real_n, b.pad_b));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (n_total, starts, staff_ids, full_vptr, v_lb_dim, duration_windows, voice_windows, ottava_windows=None))]
#[allow(clippy::too_many_arguments)]
fn m2_stitch_pass2_predictions<'py>(
    py: Python<'py>,
    n_total: usize,
    starts: Vec<usize>,
    staff_ids: &Bound<'py, PyAny>,
    full_vptr: bool,
    v_lb_dim: usize,
    duration_windows: &Bound<'py, PyAny>,
    voice_windows: &Bound<'py, PyAny>,
    ottava_windows: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let st_i32 = extract_i32_flat(py, staff_ids)?;
    let du_flat = flatten_f32_windows(py, duration_windows)?;
    let vo_flat = flatten_f32_windows(py, voice_windows)?;
    let ott_flat = match ottava_windows {
        Some(obj) if !obj.is_none() => Some(flatten_f32_windows(py, obj)?),
        _ => None,
    };

    let stitched = rs_stitch_model2_pass2_predictions(
        n_total,
        &starts,
        &st_i32,
        full_vptr,
        v_lb_dim,
        &du_flat,
        &vo_flat,
        ott_flat.as_deref(),
    )
    .map_err(to_py_err)?;

    let ott_arr = match stitched.ottava_probs {
        Some(v) => Some(vec_to_py2_f64(py, v, n_total, NUM_OTTAVA_CLASSES)?),
        None => None,
    };
    Ok((
        vec_to_py2_f64(py, stitched.duration_logits, n_total, NUM_DURATION_CLASSES)?,
        ott_arr,
        vec_to_py2_f32(py, stitched.voice_lookback_logp, n_total, v_lb_dim)?,
        vec_to_py2_f32(py, stitched.voice_spec_logp, n_total, 2)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (acc_v_lb, w_v_lb, acc_v_spec, w_node, *, chunk_rows=1024))]
fn m2_finalize_stitched_voice_log_probs<'py>(
    py: Python<'py>,
    acc_v_lb: &Bound<'py, PyAny>,
    w_v_lb: &Bound<'py, PyAny>,
    acc_v_spec: &Bound<'py, PyAny>,
    w_node: &Bound<'py, PyAny>,
    chunk_rows: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let (acc_lb, lb_shape) = extract_f64_flat_and_shape(py, acc_v_lb)?;
    let (w_lb, w_lb_shape) = extract_f64_flat_and_shape(py, w_v_lb)?;
    let (acc_sp, sp_shape) = extract_f64_flat_and_shape(py, acc_v_spec)?;
    let (wn, wn_shape) = extract_f64_flat_and_shape(py, w_node)?;
    if lb_shape.len() != 2 || w_lb_shape != lb_shape || sp_shape.len() != 2 || sp_shape[1] != 2 || wn_shape.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "invalid voice stitching buffer shapes: lb={lb_shape:?}, w_lb={w_lb_shape:?}, spec={sp_shape:?}, w_node={wn_shape:?}"
        )));
    }
    let n_total = lb_shape[0];
    let v_lb_dim = lb_shape[1];
    if sp_shape[0] != n_total || wn_shape[0] != n_total {
        return Err(PyValueError::new_err("mismatched n_total rows across voice buffers"));
    }
    let (out_lb, out_sp) = rs_finalize_stitched_voice_log_probs(
        &acc_lb, &w_lb, &acc_sp, &wn, n_total, v_lb_dim, chunk_rows,
    )
    .map_err(to_py_err)?;
    Ok((
        vec_to_py2_f32(py, out_lb, n_total, v_lb_dim)?,
        vec_to_py2_f32(py, out_sp, n_total, 2)?,
    ))
}

#[pyfunction]
fn m2_compute_pass1_uncertainty_5<'py>(
    py: Python<'py>,
    onset_logits: &Bound<'py, PyAny>,
    staff_logits: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (on_vec, on_sh) = extract_f64_flat_and_shape(py, onset_logits)?;
    let (st_vec, st_sh) = extract_f64_flat_and_shape(py, staff_logits)?;
    if on_sh.len() != 2 || on_sh[1] != NUM_ONSET_CLASSES {
        return Err(PyValueError::new_err(format!(
            "onset_logits expected shape (N, {NUM_ONSET_CLASSES}), got {on_sh:?}"
        )));
    }
    let n = on_sh[0];
    if st_sh.len() != 2 || st_sh[0] != n || st_sh[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "staff_logits expected shape ({n}, 2), got {st_sh:?}"
        )));
    }
    let out = rs_compute_pass1_uncertainty_5(&on_vec, &st_vec, n).map_err(to_py_err)?;
    vec_to_py2_f32(py, out, n, 5)
}

#[pyfunction]
#[pyo3(signature = (notes, grid, onset_beats, staff_ids, *, key_fifths=None, key_mode=None, window_size=Some(M2_WINDOW_NOTES), extra_dim=M2_PASS2_EXTRA_DIM_V4, pedals=None, offset_semantics=0.0, return_aux=false, pass1_unc=None))]
#[allow(clippy::too_many_arguments)]
fn m2_build_pass2_extra_features<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    staff_ids: &Bound<'py, PyAny>,
    key_fifths: Option<i32>,
    key_mode: Option<String>,
    window_size: Option<usize>,
    extra_dim: usize,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    return_aux: bool,
    pass1_unc: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyObject> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let g_val = extract_beat_grid_v2(py, grid)?;
    let (ob_vec, _) = extract_f64_flat_and_shape(py, onset_beats)?;
    let st_vec = extract_i32_flat(py, staff_ids)?;
    let unc_vec: Option<Vec<f32>> = match pass1_unc {
        Some(obj) if !obj.is_none() => {
            let (v, sh) = extract_f32_flat_and_shape(py, obj)?;
            if sh.len() != 2 || sh[1] != 5 {
                return Err(PyValueError::new_err(format!(
                    "pass1_unc expected shape (N, 5), got {sh:?}"
                )));
            }
            Some(v)
        }
        _ => None,
    };

    let (mat, aux_opt) = rs_build_pass2_extra_features(
        &n_vec,
        &g_val,
        &ob_vec,
        &st_vec,
        key_fifths,
        key_mode.as_deref(),
        window_size,
        extra_dim,
        &p_vec,
        offset_semantics,
        return_aux,
        unc_vec.as_deref(),
    )
    .map_err(to_py_err)?;

    let arr = vec_to_py2_f32(py, mat.data, mat.rows, mat.cols)?;
    if let Some(aux) = aux_opt {
        let aux_d = PyDict::new(py);
        aux_d.set_item("on_q", PyArray1::from_vec(py, aux.on_q))?;
        aux_d.set_item("bar_rem_q", PyArray1::from_vec(py, aux.bar_rem_q))?;
        aux_d.set_item("next_same_staff_gap_q", PyArray1::from_vec(py, aux.next_same_staff_gap_q))?;
        aux_d.set_item("has_next_same", PyArray1::from_vec(py, aux.has_next_same))?;
        aux_d.set_item("eff_sound_dur_q", PyArray1::from_vec(py, aux.eff_sound_dur_q))?;
        return Ok(PyTuple::new(py, [arr.into_any(), aux_d.into_any()])?.into_any().unbind());
    }
    Ok(arr.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (meta, ob_pred, st01_w, extra_dim, pass1_unc=None))]
fn m2_build_dev_window_pass2_extra<'py>(
    py: Python<'py>,
    meta: &Bound<'py, PyAny>,
    ob_pred: &Bound<'py, PyAny>,
    st01_w: &Bound<'py, PyAny>,
    extra_dim: usize,
    pass1_unc: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let sub_n = extract_notes(py, &meta.get_item(0)?)?;
    let sub_peds = extract_pedals(py, Some(&meta.get_item(1)?))?;
    let sub_sem: f64 = meta.get_item(2)?.extract()?;
    let g_use = extract_beat_grid_v2(py, &meta.get_item(3)?)?;
    let kf_i: Option<i32> = meta.get_item(6)?.extract()?;
    let km_i: Option<String> = meta.get_item(7)?.extract()?;
    let (ob_vec, _) = extract_f64_flat_and_shape(py, ob_pred)?;
    let st_vec = extract_i32_flat(py, st01_w)?;
    let unc_vec: Option<Vec<f32>> = match pass1_unc {
        Some(obj) if !obj.is_none() => {
            let (v, sh) = extract_f32_flat_and_shape(py, obj)?;
            if sh.len() != 2 || sh[1] != 5 {
                return Err(PyValueError::new_err(format!(
                    "pass1_unc expected shape (N, 5), got {sh:?}"
                )));
            }
            Some(v)
        }
        _ => None,
    };

    let meta_len = meta.len().unwrap_or(0);
    let la_owned: Option<(Vec<NoteEvent>, Vec<f64>)> = if meta_len >= 9 {
        let la_obj = meta.get_item(8)?;
        if !la_obj.is_none() {
            let la_n = extract_notes(py, &la_obj.get_item(0)?)?;
            let (la_bp, _) = extract_f64_flat_and_shape(py, &la_obj.get_item(1)?)?;
            Some((la_n, la_bp))
        } else {
            None
        }
    } else {
        None
    };

    let mat = rs_build_dev_window_pass2_extra(
        &sub_n,
        &sub_peds,
        sub_sem,
        &g_use,
        kf_i,
        km_i.as_deref(),
        &ob_vec,
        &st_vec,
        extra_dim,
        la_owned
            .as_ref()
            .map(|(n, bp)| (n.as_slice(), bp.as_slice())),
        unc_vec.as_deref(),
    )
    .map_err(to_py_err)?;
    vec_to_py2_f32(py, mat.data, mat.rows, mat.cols)
}

#[pyfunction]
#[pyo3(signature = (score_result, config=None, arpeggiate_by_index=None, max_bar_vel_diff=Some(28.0)))]
fn detect_repeat_sections_native<'py>(
    py: Python<'py>,
    score_result: &Bound<'py, PyAny>,
    config: Option<&Bound<'py, PyAny>>,
    arpeggiate_by_index: Option<HashMap<usize, String>>,
    max_bar_vel_diff: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let ex = extract_score_for_engraving(py, score_result)?;
    let cfg = extract_repeat_config(py, config)?;
    let grid_inp = GridInput {
        beats_sec: &ex.beats_sec,
        downbeat_indices: &ex.downbeat_indices,
        time_signature: ex.time_signature,
        pickup_beats: ex.pickup_beats,
        tempo_bpm_median: ex.tempo_bpm_median,
        grid_v2: ex.explicit_grid_v2.as_ref(),
    };
    let lmeta = LayoutMetadata {
        metre_segments: ex.pipeline_meta.metre_segments.as_deref(),
        metre_qpb_segments: ex.pipeline_meta.metre_qpb_segments.as_deref(),
        pickup_quarters: ex.pipeline_meta.pickup_quarters,
        bar_start_quarters: ex.pipeline_meta.bar_start_quarters.as_deref(),
    };
    let cb = ex.custom_callbacks.as_ref().map(|obj| {
        move |bp: f64| -> Option<f64> {
            obj.bind(py)
                .call_method1(intern!(py, "beat_to_sec"), (bp,))
                .ok()?
                .extract::<f64>()
                .ok()
        }
    });
    let payload = detect_repeat_sections_native_with(
        &ex.notes,
        &ex.pedal_lines,
        ex.key_fifths,
        &ex.key_mode,
        &grid_inp,
        &lmeta,
        ex.explicit_grid_v2.as_ref(),
        ex.pipeline_meta.key_segments.as_deref(),
        ex.pipeline_meta.tempo_segments.as_deref(),
        &cfg,
        arpeggiate_by_index.as_ref(),
        max_bar_vel_diff,
        cb,
    );
    repeat_payload_to_py_dict(py, &payload)
}

#[pyfunction]
#[pyo3(signature = (score_result, repeat_map, max_bar_vel_diff=28.0))]
fn repeat_map_violates_velocity_contrast_native(
    py: Python<'_>,
    score_result: &Bound<'_, PyAny>,
    repeat_map: &Bound<'_, PyAny>,
    max_bar_vel_diff: f64,
) -> PyResult<bool> {
    let Some(rm_payload) = extract_repeat_payload_from_py(py, repeat_map)? else {
        return Ok(false);
    };
    let ex = extract_score_for_engraving(py, score_result)?;
    let grid_inp = GridInput {
        beats_sec: &ex.beats_sec,
        downbeat_indices: &ex.downbeat_indices,
        time_signature: ex.time_signature,
        pickup_beats: ex.pickup_beats,
        tempo_bpm_median: ex.tempo_bpm_median,
        grid_v2: ex.explicit_grid_v2.as_ref(),
    };
    let lmeta = LayoutMetadata {
        metre_segments: ex.pipeline_meta.metre_segments.as_deref(),
        metre_qpb_segments: ex.pipeline_meta.metre_qpb_segments.as_deref(),
        pickup_quarters: ex.pipeline_meta.pickup_quarters,
        bar_start_quarters: ex.pipeline_meta.bar_start_quarters.as_deref(),
    };
    Ok(rs_repeat_map_violates_velocity_contrast_native(
        &ex.notes,
        &ex.pedal_lines,
        &grid_inp,
        &lmeta,
        &rm_payload,
        max_bar_vel_diff,
    ))
}

fn engrave_score_to_musicxml_bytes_inner<'py>(
    py: Python<'py>,
    score_result: &Bound<'py, PyAny>,
    repeat_config: Option<&Bound<'py, PyAny>>,
    arpeggio_config: Option<&Bound<'py, PyAny>>,
    simplify: Option<String>,
    simplify_config: Option<&Bound<'py, PyAny>>,
    ottava_config: Option<&Bound<'py, PyAny>>,
    max_bar_vel_diff: f64,
    engine_ottava_fallback: Option<&OttavaRuntimeConfig>,
) -> PyResult<(Bound<'py, PyBytes>, Option<Py<PyDict>>)> {
    let mut ex = extract_score_for_engraving(py, score_result)?;
    let custom_repeat_config = match repeat_config {
        Some(obj) if !obj.is_none() => Some(extract_repeat_config(py, Some(obj))?),
        _ => None,
    };
    let arpeggio_cfg = extract_rolled_config(arpeggio_config)?;
    let simp_cfg = extract_simplify_config(simplify_config)?;
    let explicit_ott_cfg = extract_ottava_config(ottava_config)?;
    if ex.pipeline_meta.ottava_config.is_none() {
        if let Some(rt_ott) = engine_ottava_fallback {
            ex.pipeline_meta.ottava_config = Some(ottava_config_from_runtime(rt_ott));
        }
    }

    let grid_inp = GridInput {
        beats_sec: &ex.beats_sec,
        downbeat_indices: &ex.downbeat_indices,
        time_signature: ex.time_signature,
        pickup_beats: ex.pickup_beats,
        tempo_bpm_median: ex.tempo_bpm_median,
        grid_v2: ex.explicit_grid_v2.as_ref(),
    };
    let lmeta = LayoutMetadata {
        metre_segments: ex.pipeline_meta.metre_segments.as_deref(),
        metre_qpb_segments: ex.pipeline_meta.metre_qpb_segments.as_deref(),
        pickup_quarters: ex.pipeline_meta.pickup_quarters,
        bar_start_quarters: ex.pipeline_meta.bar_start_quarters.as_deref(),
    };
    let mut cb_opt = ex.custom_callbacks.map(|obj| PyGridCallbacks {
        py,
        has_b2s: obj
            .bind(py)
            .getattr(intern!(py, "beat_to_sec"))
            .ok()
            .is_some_and(|m| m.is_callable()),
        has_q2b: obj
            .bind(py)
            .getattr(intern!(py, "quarter_to_beat"))
            .ok()
            .is_some_and(|m| m.is_callable()),
        has_b2bb: obj
            .bind(py)
            .getattr(intern!(py, "beat_to_bar_and_beat"))
            .ok()
            .is_some_and(|m| m.is_callable()),
        obj,
    });
    let cb_dyn: Option<&mut dyn PipelineGridCallbacks> = cb_opt
        .as_mut()
        .map(|c| c as &mut dyn PipelineGridCallbacks);

    let out = engrave_score_to_musicxml_bytes_with(
        &ex.notes,
        &ex.pedal_lines,
        ex.key_fifths,
        &ex.key_mode,
        ex.title.as_deref(),
        ex.composer.as_deref(),
        &grid_inp,
        &lmeta,
        ex.explicit_grid_v2.as_ref(),
        &ex.pipeline_meta,
        &EngravingOptions {
            custom_repeat_config,
            arpeggio_config: arpeggio_cfg,
            simplify,
            simplify_config: simp_cfg,
            ottava_config: explicit_ott_cfg,
            max_bar_vel_diff,
            ..EngravingOptions::default()
        },
        cb_dyn,
    )
    .map_err(engr_err)?;

    let py_rm = match out.updated_repeat_map {
        Some(ref rm) => Some(repeat_payload_to_py_dict(py, rm)?),
        None => None,
    };
    Ok((PyBytes::new(py, &out.xml_bytes), py_rm))
}

#[pyfunction]
#[pyo3(signature = (score_result, repeat_config=None, *, arpeggio_config=None, simplify=None, simplify_config=None, ottava_config=None, max_bar_vel_diff=28.0))]
#[allow(clippy::too_many_arguments)]
fn engrave_score_to_musicxml_bytes<'py>(
    py: Python<'py>,
    score_result: &Bound<'py, PyAny>,
    repeat_config: Option<&Bound<'py, PyAny>>,
    arpeggio_config: Option<&Bound<'py, PyAny>>,
    simplify: Option<String>,
    simplify_config: Option<&Bound<'py, PyAny>>,
    ottava_config: Option<&Bound<'py, PyAny>>,
    max_bar_vel_diff: f64,
) -> PyResult<(Bound<'py, PyBytes>, Option<Py<PyDict>>)> {
    engrave_score_to_musicxml_bytes_inner(
        py,
        score_result,
        repeat_config,
        arpeggio_config,
        simplify,
        simplify_config,
        ottava_config,
        max_bar_vel_diff,
        None,
    )
}

#[pyfunction]
fn engine_restore_score_timestamps<'py>(
    py: Python<'py>,
    score_result: &Bound<'py, PyAny>,
    trim_offset_sec: f64,
) -> PyResult<Py<PyDict>> {
    let notes = extract_qnotes(py, &score_result.getattr(intern!(py, "notes"))?)?;
    let pedal_lines = extract_pedal_lines(py, &score_result.getattr(intern!(py, "pedal_lines"))?)?;
    let key_fifths: i32 = score_result.getattr(intern!(py, "key_fifths"))?.extract()?;
    let key_mode: String = score_result
        .getattr(intern!(py, "key_mode"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or_else(|| "major".to_string());
    let title: String = score_result
        .getattr(intern!(py, "title"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or_default();
    let composer: String = score_result
        .getattr(intern!(py, "composer"))
        .ok()
        .and_then(|v| v.extract().ok())
        .unwrap_or_default();
    let grid_obj = score_result.getattr(intern!(py, "beat_grid"))?;
    let is_v2 = grid_obj.getattr(intern!(py, "metre_segments")).is_ok();
    let beat_grid = if is_v2 {
        extract_beat_grid_v2(py, &grid_obj)?
    } else {
        let bs: Vec<f64> = grid_obj
            .getattr(intern!(py, "beats_sec"))?
            .try_iter()?
            .map(|r| r?.extract::<f64>())
            .collect::<PyResult<_>>()?;
        let dbs: Vec<usize> = grid_obj
            .getattr(intern!(py, "downbeat_indices"))?
            .try_iter()?
            .map(|r| r?.extract::<usize>())
            .collect::<PyResult<_>>()?;
        let ts = extract_ts_any(py, &grid_obj.getattr(intern!(py, "time_signature"))?)?;
        let pb: usize = grid_obj.getattr(intern!(py, "pickup_beats")).and_then(|v| v.extract()).unwrap_or(0);
        let bpm: f64 = grid_obj.getattr(intern!(py, "tempo_bpm_median")).and_then(|v| v.extract()).unwrap_or(120.0);
        let seg = MetreSegment {
            start_bar: 0,
            end_bar: 1,
            pulse_grouping_id: score_domain::vocabulary::ts_to_pulse_grouping_id(ts.numerator, ts.denominator, None),
            written_ts_id: ts_to_written_id(ts.numerator, ts.denominator),
            quarters_per_beat: ts.quarters_per_beat(),
            runner_up_ts_id: None,
            ts_margin: 0.0,
        };
        BeatGridV2::new(bs, dbs, vec![seg], pb, bpm, Vec::new(), Vec::new(), BTreeMap::new())
    };

    let meta_obj = score_result.getattr(intern!(py, "metadata")).ok();
    let meta_dict = meta_obj.as_ref().and_then(|m| m.downcast::<PyDict>().ok());
    let mut s_meta = ScoreMetadata::default();
    if let Some(d) = meta_dict {
        if let Ok(Some(rm_obj)) = d.get_item(intern!(py, "repeat_map")) {
            s_meta.repeat_map = extract_repeat_payload_from_py(py, &rm_obj)?;
        }
    }

    let sc = Score {
        beat_grid,
        key_fifths,
        key_mode,
        notes,
        pedal_lines,
        title,
        composer,
        trim_offset_sec: 0.0,
    };
    let (restored_sc, restored_meta) =
        restore_score_timestamps_native(&sc, &s_meta, trim_offset_sec).map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("beat_grid_raw", grid_to_raw_tuple(py, &restored_sc.beat_grid)?)?;
    out.set_item("beats_sec", restored_sc.beat_grid.beats_sec.clone())?;
    out.set_item("downbeats_sec", restored_sc.beat_grid.downbeats_sec())?;
    let note_times: Vec<(f64, f64)> = restored_sc
        .notes
        .iter()
        .map(|n| (n.onset_sec, n.offset_sec))
        .collect();
    out.set_item("note_times", note_times)?;
    out.set_item(
        "repeat_map",
        match restored_meta.repeat_map {
            Some(ref rm) => repeat_payload_to_py_dict(py, rm)?.into_any(),
            None => py.None(),
        },
    )?;
    out.set_item("trim_offset_sec", restored_meta.trim_offset_sec)?;
    Ok(out.unbind())
}

fn score_metadata_to_py_dict(py: Python<'_>, m: &ScoreMetadata) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model2_decoded", m.model2_decoded)?;
    d.set_item("model2_two_pass", m.model2_two_pass)?;
    if let Some(sp) = m.scale_probs {
        d.set_item("scale_probs", vec![sp[0] as f64, sp[1] as f64, sp[2] as f64])?;
    }
    d.set_item("num_segments", m.num_segments)?;
    let ms_list: Vec<(i32, i32, (i32, i32))> = m
        .metre_segments
        .iter()
        .map(|&(sb, eb, ts)| (sb, eb, (ts.numerator, ts.denominator)))
        .collect();
    d.set_item("metre_segments", ms_list)?;
    d.set_item("metre_qpb_segments", m.metre_qpb_segments.clone())?;
    d.set_item("pickup_quarters", m.pickup_quarters)?;
    if !m.bar_start_quarters.is_empty() {
        d.set_item("bar_start_quarters", m.bar_start_quarters.clone())?;
    }
    d.set_item("key_segments", m.key_segments.clone())?;
    d.set_item("tempo_segments", m.tempo_segments.clone())?;
    if let Some(ref ott) = m.note_ottava_probs {
        let od = PyDict::new(py);
        for (k, v) in ott {
            od.set_item(k, (v[0], v[1], v[2]))?;
        }
        d.set_item("note_ottava_probs", od)?;
    }
    let mm_list = PyList::empty(py);
    for e in &m.measure_map {
        let md = PyDict::new(py);
        md.set_item("measure", e.measure)?;
        md.set_item("is_pickup", e.is_pickup)?;
        md.set_item("display_time_signature", &e.display_time_signature)?;
        md.set_item("nominal_time_signature", &e.nominal_time_signature)?;
        md.set_item("start_beat", e.start_beat)?;
        md.set_item("end_beat", e.end_beat)?;
        md.set_item("start_quarter", e.start_quarter)?;
        md.set_item("end_quarter", e.end_quarter)?;
        md.set_item("start_sec", e.start_sec)?;
        md.set_item("end_sec", e.end_sec)?;
        mm_list.append(md)?;
    }
    d.set_item("measure_map", mm_list)?;
    if let Some(ref blc) = m.beat_level_confidence {
        let slice_to_dict = |sc: &score_rhythm::SliceConfidence| -> PyResult<Bound<'_, PyDict>> {
            let sd = PyDict::new(py);
            sd.set_item("p_half", sc.p_half)?;
            sd.set_item("p_1x", sc.p_1x)?;
            sd.set_item("p_double", sc.p_double)?;
            sd.set_item("predicted_class", sc.predicted_class.as_str())?;
            sd.set_item("suggested_beat_scale", sc.suggested_beat_scale)?;
            Ok(sd)
        };
        let bd = PyDict::new(py);
        bd.set_item("overall", slice_to_dict(&blc.overall)?)?;
        let sec_l = PyList::empty(py);
        for s in &blc.sections {
            let sd = slice_to_dict(&s.summary)?;
            sd.set_item("start_measure", s.start_measure)?;
            sd.set_item("end_measure", s.end_measure)?;
            sd.set_item("start_bar_0based", s.start_bar_0based)?;
            sd.set_item("end_bar_0based", s.end_bar_0based)?;
            sd.set_item("time_signature", s.time_signature.as_str())?;
            sd.set_item("ambiguous", s.ambiguous)?;
            sec_l.append(sd)?;
        }
        bd.set_item("sections", sec_l)?;
        let bar_l = PyList::empty(py);
        for b in &blc.bars {
            let b_sd = slice_to_dict(&b.summary)?;
            b_sd.set_item("measure", b.measure)?;
            bar_l.append(b_sd)?;
        }
        bd.set_item("bars", bar_l)?;
        d.set_item("beat_level_confidence", bd)?;
    }
    if let Some(ref rm) = m.repeat_map {
        d.set_item("repeat_map", repeat_payload_to_py_dict(py, rm)?)?;
    }
    if let Some(ref oc) = m.ottava_config {
        d.set_item("ottava_config", ottava_runtime_to_py_dict(py, oc)?)?;
    }
    d.set_item("trim_offset_sec", m.trim_offset_sec)?;
    Ok(d.unbind())
}

fn diag_to_py_dict<'py>(
    py: Python<'py>,
    d: &CandidateRerankDiagnostic,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("rank", d.rank)?;
    out.set_item("candidate_index", d.candidate_index)?;
    out.set_item("hypothesis_kind", &d.hypothesis_kind)?;
    out.set_item("time_signature", &d.time_signature)?;
    out.set_item("pulse_grouping", &d.pulse_grouping)?;
    out.set_item("tempo_bpm_median", d.tempo_bpm_median)?;
    out.set_item("num_beats", d.num_beats)?;
    out.set_item("num_bars", d.num_bars)?;
    out.set_item("dp_score_norm", d.dp_score_norm)?;
    out.set_item("beat_metre_score", d.beat_metre_score)?;
    out.set_item("mean_onset_nll", d.mean_onset_nll)?;
    out.set_item("fallback_rate", d.fallback_rate)?;
    out.set_item("extreme_subdiv_rate", d.extreme_subdiv_rate)?;
    out.set_item("scale_probs", d.scale_probs.map(|sp| (sp[0], sp[1], sp[2])))?;
    out.set_item("scale_mismatch_penalty", d.scale_mismatch_penalty)?;
    out.set_item("parsimony_penalty", d.parsimony_penalty)?;
    out.set_item("total_score", d.total_score)?;
    out.set_item("written_ts_prior", d.written_ts_prior)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_session_config_from_py(
    cfg: &RuntimeConfig,
    mode: SessionMode,
    topk_rerank: usize,
    has_beat_metre: Option<bool>,
    has_model2: bool,
    model1_batch_size: usize,
    model1_global_tokens: Option<usize>,
    beat_metre_batch_size: usize,
    model2_batch_size: usize,
    model2_shared_encoder: Option<bool>,
    model2_d_model: Option<usize>,
    model2_full_window_voice_pointer: Option<bool>,
    model2_voice_lookback: Option<usize>,
    model2_extra_dim: Option<usize>,
    lead_margin_sec: f64,
    tail_margin_sec: f64,
    trim_silence: bool,
    engrave_musicxml: bool,
    title: String,
    composer: String,
) -> SessionConfig {
    let mut sc = SessionConfig::from_runtime_config(cfg);
    sc.mode = mode;
    sc.topk_rerank = topk_rerank.max(1);
    if let Some(v) = has_beat_metre {
        sc.has_beat_metre = v;
    }
    sc.has_model2 = has_model2;
    sc.model1_batch_size = model1_batch_size.max(1);
    if let Some(v) = model1_global_tokens {
        sc.model1_global_tokens = v;
    }
    sc.beat_metre_batch_size = beat_metre_batch_size.max(1);
    sc.model2_batch_size = model2_batch_size.max(1);
    if let Some(v) = model2_shared_encoder {
        sc.model2_shared_encoder = v;
    }
    if let Some(v) = model2_d_model {
        sc.model2_d_model = v;
    }
    if let Some(v) = model2_full_window_voice_pointer {
        sc.model2_full_window_voice_pointer = v;
    }
    if let Some(v) = model2_voice_lookback {
        sc.model2_voice_lookback = v;
    }
    if let Some(v) = model2_extra_dim {
        sc.model2_extra_dim = v;
    }
    sc.lead_margin_sec = lead_margin_sec;
    sc.tail_margin_sec = tail_margin_sec;
    sc.trim_silence = trim_silence;
    sc.engrave_musicxml = engrave_musicxml;
    sc.title = title;
    sc.composer = composer;
    sc
}

fn extract_m1_emissions_py(py: Python<'_>, em: &Bound<'_, PyMapping>) -> PyResult<M1EmissionsOwned> {
    let (ev_p, ev_shape) = extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "event_probs"))?)?;
    if ev_shape.len() != 2 || ev_shape[1] != NUM_EVENT_CLASSES {
        return Err(PyValueError::new_err(format!(
            "emissions['event_probs'] must have shape [T, 3], got {ev_shape:?}"
        )));
    }
    let total_frames = ev_shape[0];
    let ev_l = match em.get_item(intern!(py, "event_logits")) {
        Ok(obj) if !obj.is_none() => extract_f32_flat_and_shape(py, &obj)?.0,
        _ => ev_p.iter().map(|&p| p.clamp(1e-7, 1.0).ln()).collect(),
    };
    let (ibi_p, _) = extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "ibi_probs"))?)?;
    let (sf, _) = extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "subframe"))?)?;
    let ph = match em.get_item(intern!(py, "phase_sc")) {
        Ok(obj) if !obj.is_none() => extract_f32_flat_and_shape(py, &obj)?.0,
        _ => vec![0.0_f32; total_frames * 2],
    };
    let sb = match em.get_item(intern!(py, "subbeat_probs")) {
        Ok(obj) if !obj.is_none() => extract_f32_flat_and_shape(py, &obj)?.0,
        _ => vec![0.0_f32; total_frames],
    };
    let (grp_l, grp_shape) =
        extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "grouping_logits"))?)?;
    let total_tokens = grp_shape.first().copied().unwrap_or(0);
    let (wts_l, wts_shape) =
        extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "written_ts_logits"))?)?;
    let num_written_ts_classes = wts_shape.get(1).copied().unwrap_or(NUM_WRITTEN_TS);
    let (chg_p, _) = extract_f32_flat_and_shape(py, &em.get_item(intern!(py, "ts_change_probs"))?)?;
    let origin_sec = em
        .get_item(intern!(py, "timeline_origin_sec"))
        .ok()
        .and_then(|v| v.extract::<f64>().ok())
        .or_else(|| {
            em.get_item(intern!(py, "trim_offset_sec"))
                .ok()
                .and_then(|v| v.extract::<f64>().ok())
        })
        .unwrap_or(0.0);

    let ibi_55: Option<Vec<f32>> = match em.get_item(intern!(py, "ibi_probs_55")) {
        Ok(v) if !v.is_none() => {
            let (arr, sh) = extract_f32_flat_and_shape(py, &v)?;
            if sh.len() != 2 || sh[0] != total_frames || sh[1] != NUM_IBI_BINS_55 {
                return Err(PyValueError::new_err(format!(
                    "emissions['ibi_probs_55'] must have shape [{total_frames}, {NUM_IBI_BINS_55}], got {sh:?}"
                )));
            }
            Some(arr)
        }
        _ => None,
    };

    Ok(M1EmissionsOwned {
        total_frames,
        total_tokens,
        num_written_ts_classes,
        event_logits: ev_l,
        event_probs: ev_p,
        ibi_probs: ibi_p,
        ibi_probs_55: ibi_55,
        phase_sc: ph,
        subframe: sf,
        subbeat_probs: sb,
        grouping_logits: grp_l,
        written_ts_logits: wts_l,
        ts_change_probs: chg_p,
        timeline_origin_sec: origin_sec,
    })
}

fn pipeline_result_to_py_dict(py: Python<'_>, res: PipelineResult) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("grid_v2", grid_to_raw_tuple(py, &res.grid_v2)?)?;
    out.set_item("work_grid_v2", grid_to_raw_tuple(py, &res.work_grid_v2)?)?;
    let wn: Vec<(f64, f64, i32, i32, String)> = res
        .work_notes
        .iter()
        .map(|n| (n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id.clone()))
        .collect();
    out.set_item("work_notes", wn)?;
    let wp: Vec<(f64, f64, f64)> = res
        .work_pedals
        .iter()
        .map(|p| (p.onset_sec, p.offset_sec, p.value))
        .collect();
    out.set_item("work_pedals", wp)?;
    let mut wl = Vec::with_capacity(res.work_locks.len());
    for lk in &res.work_locks {
        wl.push((
            lk.kind.as_str().to_string(),
            lk.time_sec,
            lk.end_time_sec,
            lock_value_to_py(py, lk.value)?,
        ));
    }
    out.set_item("work_locks", wl)?;
    out.set_item("trim_offset_sec", res.trim_offset_sec)?;

    if let Some(em) = res.m1_emissions {
        let ed = PyDict::new(py);
        let tf = em.total_frames;
        let tt = em.total_tokens;
        ed.set_item("event_logits", vec_to_py2_f32(py, em.event_logits, tf, NUM_EVENT_CLASSES)?)?;
        ed.set_item("event_probs", vec_to_py2_f32(py, em.event_probs, tf, NUM_EVENT_CLASSES)?)?;
        ed.set_item("ibi_probs", vec_to_py2_f32(py, em.ibi_probs, tf, NUM_IBI_BINS)?)?;
        if let Some(i55) = em.ibi_probs_55 {
            ed.set_item("ibi_probs_55", vec_to_py2_f32(py, i55, tf, NUM_IBI_BINS_55)?)?;
        }
        ed.set_item("phase_sc", vec_to_py2_f32(py, em.phase_sc, tf, 2)?)?;
        ed.set_item("subframe", vec_to_py1_f32(py, em.subframe))?;
        ed.set_item("subbeat_probs", vec_to_py1_f32(py, em.subbeat_probs))?;
        ed.set_item("grouping_logits", vec_to_py2_f32(py, em.grouping_logits, tt, NUM_PULSE_GROUPINGS)?)?;
        ed.set_item("written_ts_logits", vec_to_py2_f32(py, em.written_ts_logits, tt, em.num_written_ts_classes)?)?;
        ed.set_item("ts_change_probs", vec_to_py1_f32(py, em.ts_change_probs))?;
        ed.set_item("timeline_origin_sec", em.timeline_origin_sec)?;
        out.set_item("emissions", ed)?;
    } else {
        out.set_item("emissions", py.None())?;
    }

    if let Some(bm) = res.final_bm {
        let nb = bm.n_beats;
        let bmd = PyDict::new(py);
        bmd.set_item("downbeat_logits", vec_to_py1_f32(py, bm.downbeat_logits))?;
        bmd.set_item("downbeat_probs", vec_to_py1_f32(py, bm.downbeat_probs))?;
        bmd.set_item("grouping_logits", vec_to_py2_f32(py, bm.grouping_logits, nb, NUM_PULSE_GROUPINGS)?)?;
        bmd.set_item("grouping_probs", vec_to_py2_f32(py, bm.grouping_probs, nb, NUM_PULSE_GROUPINGS)?)?;
        bmd.set_item("written_ts_logits", vec_to_py2_f32(py, bm.written_ts_logits, nb, NUM_WRITTEN_TS)?)?;
        bmd.set_item("written_ts_probs", vec_to_py2_f32(py, bm.written_ts_probs, nb, NUM_WRITTEN_TS)?)?;
        bmd.set_item("octave_logits", vec_to_py2_f32(py, bm.octave_logits, nb, 3)?)?;
        bmd.set_item("octave_probs", vec_to_py2_f32(py, bm.octave_probs, nb, 3)?)?;
        if let Some(pl) = bm.phase_logits {
            bmd.set_item("phase_logits", vec_to_py2_f32(py, pl, nb, 8)?)?;
        }
        if let Some(pp) = bm.phase_probs {
            bmd.set_item("phase_probs", vec_to_py2_f32(py, pp, nb, 8)?)?;
        }
        out.set_item("final_bm", bmd)?;
    } else {
        out.set_item("final_bm", py.None())?;
    }

    let cands_py: Vec<GridRawTuple> = res
        .cand_grids
        .iter()
        .map(|g| grid_to_raw_tuple(py, g))
        .collect::<PyResult<_>>()?;
    out.set_item("cand_grids", cands_py)?;
    out.set_item("cand_kinds", res.cand_kinds)?;
    if let Some(diags) = res.rerank_diagnostics {
        let dl = PyList::empty(py);
        for d in &diags {
            dl.append(diag_to_py_dict(py, d)?)?;
        }
        out.set_item("rerank_diagnostics", dl)?;
    } else {
        out.set_item("rerank_diagnostics", py.None())?;
    }
    out.set_item("requested_topk_rerank", res.requested_topk_rerank)?;
    out.set_item("effective_topk_rerank", res.effective_topk_rerank)?;
    out.set_item("rerank_executed", res.rerank_executed)?;
    out.set_item("rerank_method", res.rerank_method)?;

    if let Some(sc) = res.score {
        let sd = PyDict::new(py);
        sd.set_item("beat_grid_raw", grid_to_raw_tuple(py, &sc.beat_grid)?)?;
        sd.set_item("key_fifths", sc.key_fifths)?;
        sd.set_item("key_mode", sc.key_mode)?;
        let qn_rows: Vec<QuantizedNoteTuple> = sc
            .notes
            .into_iter()
            .map(|q| {
                (
                    (
                        q.note_id,
                        q.pitch,
                        q.onset_sec,
                        q.offset_sec,
                        q.velocity,
                        q.onset_beat,
                        q.duration_beat,
                        q.onset_quarter,
                        q.duration_quarter,
                    ),
                    (
                        q.measure,
                        q.beat_in_measure,
                        q.subdivision,
                        q.staff,
                        q.voice,
                        q.step,
                        q.alter,
                        q.octave,
                        q.under_pedal,
                        q.is_grace,
                    ),
                )
            })
            .collect();
        sd.set_item("notes", qn_rows)?;
        let pl_rows: Vec<PedalLineTuple> = sc
            .pedal_lines
            .into_iter()
            .map(|p| (p.onset_beat, p.offset_beat, p.onset_quarter, p.offset_quarter))
            .collect();
        sd.set_item("pedal_lines", pl_rows)?;
        sd.set_item("title", sc.title)?;
        sd.set_item("composer", sc.composer)?;
        sd.set_item("metadata", score_metadata_to_py_dict(py, &res.metadata)?)?;
        if let Some(ref ott) = res.metadata.note_ottava_probs {
            let od = PyDict::new(py);
            for (k, v) in ott {
                od.set_item(k, (v[0], v[1], v[2]))?;
            }
            sd.set_item("note_ottava_probs", od)?;
        } else {
            sd.set_item("note_ottava_probs", py.None())?;
        }
        out.set_item("score", sd)?;
    } else {
        out.set_item("score", py.None())?;
    }

    match res.musicxml_bytes {
        Some(bytes) => out.set_item("musicxml_bytes", PyBytes::new(py, &bytes))?,
        None => out.set_item("musicxml_bytes", py.None())?,
    }
    Ok(out.unbind())
}

fn expect_shape_3d(name: &str, shape: &[usize], b: usize, s: usize, d: usize) -> PyResult<()> {
    if shape != [b, s, d] {
        return Err(PyValueError::new_err(format!(
            "submitted '{name}' shape {shape:?} != expected [{b}, {s}, {d}]"
        )));
    }
    Ok(())
}

fn expect_shape_2d(name: &str, shape: &[usize], b: usize, d: usize) -> PyResult<()> {
    if shape != [b, d] {
        return Err(PyValueError::new_err(format!(
            "submitted '{name}' shape {shape:?} != expected [{b}, {d}]"
        )));
    }
    Ok(())
}

fn expect_shape_2d_or_3d1(name: &str, shape: &[usize], b: usize, s: usize) -> PyResult<()> {
    if shape != [b, s] && shape != [b, s, 1] {
        return Err(PyValueError::new_err(format!(
            "submitted '{name}' shape {shape:?} != expected [{b}, {s}]"
        )));
    }
    Ok(())
}

/// Resumable native 16-stage production transcription session exposed to Python runners.
#[pyclass]
pub struct NativeSession {
    inner: Session,
}

#[pymethods]
impl NativeSession {
    /// Return `None` when done, `"cancelled"` when cancelled, or a `ModelRequest` dict.
    fn next<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        match self.inner.next().map_err(to_py_err)? {
            NextAction::Done => Ok(py.None()),
            NextAction::Cancelled => Ok("cancelled".into_pyobject(py)?.into_any().unbind()),
            NextAction::RunModel(req) => Ok(request_to_py_dict(py, req)?.into_any()),
        }
    }

    /// Submit model outputs matching `request_id` (`dict` of numpy/array-like tensors).
    fn submit(&mut self, py: Python<'_>, request_id: u64, outputs: &Bound<'_, PyDict>) -> PyResult<()> {
        let pending = match self.inner.next().map_err(to_py_err)? {
            NextAction::RunModel(r) => r,
            NextAction::Done => {
                return Err(PyValueError::new_err("Session has already finished"));
            }
            NextAction::Cancelled => {
                return Err(PyValueError::new_err("Session was cancelled"));
            }
        };
        if RequestId(request_id) != pending.request_id {
            return Err(PyValueError::new_err(format!(
                "stale or mismatched RequestId {} (expected {})",
                request_id, pending.request_id.0
            )));
        }
        let pad_b = pending.batch_size;
        let seq_len = pending.seq_len;
        let parsed = match pending.model_kind {
            ModelKind::Model1 | ModelKind::Model1Long => {
                let tw = seq_len / M1_STRIDE;
                let (ev, ev_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "event_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'event_logits'"))?,
                )?;
                expect_shape_3d("event_logits", &ev_sh, pad_b, seq_len, NUM_EVENT_CLASSES)?;
                let (ibi, ibi_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "ibi_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'ibi_logits'"))?,
                )?;
                if pending.model_kind == ModelKind::Model1Long {
                    expect_shape_3d("ibi_logits", &ibi_sh, pad_b, seq_len, NUM_IBI_BINS_55)?;
                } else if expect_shape_3d("ibi_logits", &ibi_sh, pad_b, seq_len, NUM_IBI_BINS).is_err() {
                    expect_shape_3d("ibi_logits", &ibi_sh, pad_b, seq_len, NUM_IBI_BINS_55)?;
                }
                let ph_obj = outputs
                    .get_item(intern!(py, "phase_sc"))?
                    .ok_or_else(|| PyValueError::new_err("Model1 output missing 'phase_sc'"))?;
                let (ph, ph_sh) = extract_f32_flat_and_shape(py, &ph_obj)?;
                expect_shape_3d("phase_sc", &ph_sh, pad_b, seq_len, 2)?;
                let (sf, sf_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "subframe"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'subframe'"))?,
                )?;
                expect_shape_2d_or_3d1("subframe", &sf_sh, pad_b, seq_len)?;
                let sb = match outputs.get_item(intern!(py, "subbeat_logits"))? {
                    Some(v) if !v.is_none() => {
                        let (sb_v, sb_sh) = extract_f32_flat_and_shape(py, &v)?;
                        expect_shape_2d_or_3d1("subbeat_logits", &sb_sh, pad_b, seq_len)?;
                        Some(sb_v)
                    }
                    _ => None,
                };
                let (grp, grp_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "grouping_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'grouping_logits'"))?,
                )?;
                expect_shape_3d("grouping_logits", &grp_sh, pad_b, tw, NUM_PULSE_GROUPINGS)?;
                let (wts, wts_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "written_ts_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'written_ts_logits'"))?,
                )?;
                expect_shape_3d("written_ts_logits", &wts_sh, pad_b, tw, NUM_WRITTEN_TS)?;
                let (chg, chg_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "ts_change_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Model1 output missing 'ts_change_logits'"))?,
                )?;
                expect_shape_2d_or_3d1("ts_change_logits", &chg_sh, pad_b, tw)?;
                ModelOutputs::Model1 {
                    event_logits: ev,
                    ibi_logits: ibi,
                    phase_sc: ph,
                    subframe: sf,
                    subbeat_logits: sb,
                    grouping_logits: grp,
                    written_ts_logits: wts,
                    ts_change_logits: chg,
                }
            }
            ModelKind::BeatMetre => {
                let (db, db_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "downbeat_logits"))?
                        .ok_or_else(|| PyValueError::new_err("BeatMetre output missing 'downbeat_logits'"))?,
                )?;
                expect_shape_2d_or_3d1("downbeat_logits", &db_sh, pad_b, seq_len)?;
                let (grp, grp_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "grouping_logits"))?
                        .ok_or_else(|| PyValueError::new_err("BeatMetre output missing 'grouping_logits'"))?,
                )?;
                expect_shape_3d("grouping_logits", &grp_sh, pad_b, seq_len, NUM_PULSE_GROUPINGS)?;
                let (wts, wts_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "written_ts_logits"))?
                        .ok_or_else(|| PyValueError::new_err("BeatMetre output missing 'written_ts_logits'"))?,
                )?;
                expect_shape_3d("written_ts_logits", &wts_sh, pad_b, seq_len, NUM_WRITTEN_TS)?;
                let (oct, oct_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "octave_logits"))?
                        .ok_or_else(|| PyValueError::new_err("BeatMetre output missing 'octave_logits'"))?,
                )?;
                expect_shape_3d("octave_logits", &oct_sh, pad_b, seq_len, 3)?;
                let phase_logits = match outputs.get_item(intern!(py, "phase_logits"))? {
                    Some(v) if !v.is_none() => {
                        let (ph, ph_sh) = extract_f32_flat_and_shape(py, &v)?;
                        expect_shape_3d("phase_logits", &ph_sh, pad_b, seq_len, 8)?;
                        Some(ph)
                    }
                    _ => None,
                };
                ModelOutputs::BeatMetre {
                    downbeat_logits: db,
                    grouping_logits: grp,
                    written_ts_logits: wts,
                    octave_logits: oct,
                    phase_logits,
                }
            }
            ModelKind::Model2Pass1 => {
                let (on, on_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "onset_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Pass1 output missing 'onset_logits'"))?,
                )?;
                expect_shape_3d("onset_logits", &on_sh, pad_b, seq_len, NUM_ONSET_CLASSES)?;
                let (stf, stf_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "staff_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Pass1 output missing 'staff_logits'"))?,
                )?;
                expect_shape_3d("staff_logits", &stf_sh, pad_b, seq_len, 2)?;
                let (scl, scl_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "scale_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Pass1 output missing 'scale_logits'"))?,
                )?;
                expect_shape_2d("scale_logits", &scl_sh, pad_b, 3)?;
                let hidden = match outputs.get_item(intern!(py, "hidden"))? {
                    Some(v) if !v.is_none() => {
                        let (hv, h_sh) = extract_f32_flat_and_shape(py, &v)?;
                        let dm = self.inner.session_config().model2_d_model;
                        expect_shape_3d("hidden", &h_sh, pad_b, seq_len, dm)?;
                        Some(hv)
                    }
                    _ => None,
                };
                ModelOutputs::Model2Pass1 {
                    onset_logits: on,
                    staff_logits: stf,
                    scale_logits: scl,
                    hidden,
                }
            }
            ModelKind::Model2Pass2 => {
                let expected_v_dim = self.inner.expected_pass2_voice_dim();
                let (dur, dur_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "duration_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Pass2 output missing 'duration_logits'"))?,
                )?;
                expect_shape_3d(
                    "duration_logits",
                    &dur_sh,
                    pad_b,
                    M2_WINDOW_NOTES,
                    NUM_DURATION_CLASSES,
                )?;
                let (vo, vo_sh) = extract_f32_flat_and_shape(
                    py,
                    &outputs
                        .get_item(intern!(py, "voice_logits"))?
                        .ok_or_else(|| PyValueError::new_err("Pass2 output missing 'voice_logits'"))?,
                )?;
                expect_shape_3d("voice_logits", &vo_sh, pad_b, M2_WINDOW_NOTES, expected_v_dim)?;
                let ott = match outputs.get_item(intern!(py, "ottava_logits"))? {
                    Some(v) if !v.is_none() => {
                        let (ov, o_sh) = extract_f32_flat_and_shape(py, &v)?;
                        expect_shape_3d(
                            "ottava_logits",
                            &o_sh,
                            pad_b,
                            M2_WINDOW_NOTES,
                            NUM_OTTAVA_CLASSES,
                        )?;
                        Some(ov)
                    }
                    _ => None,
                };
                ModelOutputs::Model2Pass2 {
                    duration_logits: dur,
                    voice_logits: vo,
                    ottava_logits: ott,
                }
            }
        };
        self.inner
            .submit(RequestId(request_id), parsed)
            .map_err(to_py_err)
    }

    /// Cancel the session immediately.
    fn cancel(&mut self) {
        self.inner.cancel();
    }

    fn is_done(&self) -> bool {
        matches!(self.inner.next(), Ok(NextAction::Done))
    }

    fn is_cancelled(&self) -> bool {
        matches!(self.inner.next(), Ok(NextAction::Cancelled))
    }

    /// Consume and return the finished `PipelineResult` dictionary.
    fn take_result(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let res = self.inner.take_result().map_err(to_py_err)?;
        pipeline_result_to_py_dict(py, res)
    }
}

fn arc_to_vec_f32(arc: std::sync::Arc<Vec<f32>>) -> Vec<f32> {
    std::sync::Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())
}

fn request_to_py_dict<'py>(py: Python<'py>, req: ModelRequest) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("request_id", req.request_id.0)?;
    let mk = match req.model_kind {
        ModelKind::Model1 => "model1",
        ModelKind::BeatMetre => "beat_metre",
        ModelKind::Model2Pass1 => "model2_pass1",
        ModelKind::Model2Pass2 => "model2_pass2",
        ModelKind::Model1Long => "model1_long",
    };
    d.set_item("model_kind", mk)?;
    d.set_item("contract_key", req.contract_key)?;
    d.set_item("batch_size", req.batch_size)?;
    d.set_item("seq_len", req.seq_len)?;
    d.set_item("feature_dim", req.feature_dim)?;
    d.set_item(
        "x",
        vec_to_py3_f32(
            py,
            arc_to_vec_f32(req.x),
            req.batch_size,
            req.seq_len,
            req.feature_dim,
        )?,
    )?;
    d.set_item(
        "valid_mask",
        vec_to_py2_f32(
            py,
            arc_to_vec_f32(req.valid_mask),
            req.batch_size,
            req.seq_len,
        )?,
    )?;
    if let (Some(xg), Some(gm), Some(gt), Some(gd)) =
        (req.x_global, req.global_mask, req.global_tokens, req.global_dim)
    {
        d.set_item(
            "x_global",
            vec_to_py3_f32(py, arc_to_vec_f32(xg), req.batch_size, gt, gd)?,
        )?;
        d.set_item(
            "global_mask",
            vec_to_py2_f32(py, arc_to_vec_f32(gm), req.batch_size, gt)?,
        )?;
    } else {
        d.set_item("x_global", py.None())?;
        d.set_item("global_mask", py.None())?;
    }
    if let (Some(ef), Some(et), Some(em), Some(ev_tok), Some(ev_dim)) = (
        req.ev_feats,
        req.ev_times,
        req.ev_mask,
        req.event_tokens,
        req.event_dim,
    ) {
        d.set_item(
            "ev_feats",
            vec_to_py3_f32(py, arc_to_vec_f32(ef), req.batch_size, ev_tok, ev_dim)?,
        )?;
        d.set_item(
            "ev_times",
            vec_to_py2_f32(py, arc_to_vec_f32(et), req.batch_size, ev_tok)?,
        )?;
        d.set_item(
            "ev_mask",
            vec_to_py2_f32(py, arc_to_vec_f32(em), req.batch_size, ev_tok)?,
        )?;
    } else {
        d.set_item("ev_feats", py.None())?;
        d.set_item("ev_times", py.None())?;
        d.set_item("ev_mask", py.None())?;
    }
    Ok(d.unbind())
}

/// Authoritative native transcription & engraving engine wrapper.
#[pyclass]
pub struct NativeEngine {
    inner: Engine,
}

#[pymethods]
impl NativeEngine {
    #[new]
    #[pyo3(signature = (config_json=None))]
    fn new(config_json: Option<&str>) -> PyResult<Self> {
        let cfg = match config_json {
            Some(s) if !s.trim().is_empty() => rs_parse_runtime_config_json(s).map_err(to_py_err)?,
            _ => RuntimeConfig::default(),
        };
        let eng = Engine::try_new(cfg).map_err(to_py_err)?;
        Ok(Self { inner: eng })
    }

    #[getter]
    fn schema_version(&self) -> u32 {
        self.inner.schema_version()
    }

    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner.config)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (notes, pedals, locks=None, *, topk_rerank=1, has_beat_metre=None, has_model2=true, model1_batch_size=8, model1_global_tokens=None, beat_metre_batch_size=4, model2_batch_size=16, model2_shared_encoder=None, model2_d_model=None, model2_full_window_voice_pointer=None, model2_voice_lookback=None, model2_extra_dim=None, lead_margin_sec=score_domain::silence::DEFAULT_LEAD_MARGIN_SEC, tail_margin_sec=score_domain::silence::DEFAULT_TAIL_MARGIN_SEC, trim_silence=true, engrave_musicxml=false, title="", composer=""))]
    #[allow(clippy::too_many_arguments)]
    fn session_from_events(
        &self,
        py: Python<'_>,
        notes: &Bound<'_, PyAny>,
        pedals: Option<&Bound<'_, PyAny>>,
        locks: Option<&Bound<'_, PyAny>>,
        topk_rerank: usize,
        has_beat_metre: Option<bool>,
        has_model2: bool,
        model1_batch_size: usize,
        model1_global_tokens: Option<usize>,
        beat_metre_batch_size: usize,
        model2_batch_size: usize,
        model2_shared_encoder: Option<bool>,
        model2_d_model: Option<usize>,
        model2_full_window_voice_pointer: Option<bool>,
        model2_voice_lookback: Option<usize>,
        model2_extra_dim: Option<usize>,
        lead_margin_sec: f64,
        tail_margin_sec: f64,
        trim_silence: bool,
        engrave_musicxml: bool,
        title: &str,
        composer: &str,
    ) -> PyResult<NativeSession> {
        let n_vec = extract_notes(py, notes)?;
        let p_vec = extract_pedals(py, pedals)?;
        let l_vec = match locks {
            Some(lk) if !lk.is_none() => parse_locks(py, lk)?,
            _ => Vec::new(),
        };
        let sc = build_session_config_from_py(
            &self.inner.config,
            SessionMode::FullScore,
            topk_rerank,
            has_beat_metre,
            has_model2,
            model1_batch_size,
            model1_global_tokens,
            beat_metre_batch_size,
            model2_batch_size,
            model2_shared_encoder,
            model2_d_model,
            model2_full_window_voice_pointer,
            model2_voice_lookback,
            model2_extra_dim,
            lead_margin_sec,
            tail_margin_sec,
            trim_silence,
            engrave_musicxml,
            title.to_string(),
            composer.to_string(),
        );
        let sess = self
            .inner
            .session_from_events(sc, n_vec, p_vec, l_vec)
            .map_err(to_py_err)?;
        Ok(NativeSession { inner: sess })
    }

    #[pyo3(signature = (notes, pedals, locks=None, *, topk_rerank=1, has_beat_metre=None, has_model2=true, model1_batch_size=8, model1_global_tokens=None, beat_metre_batch_size=4, model2_batch_size=16, model2_shared_encoder=None, model2_d_model=None, model2_full_window_voice_pointer=None, model2_voice_lookback=None, model2_extra_dim=None, lead_margin_sec=score_domain::silence::DEFAULT_LEAD_MARGIN_SEC, tail_margin_sec=score_domain::silence::DEFAULT_TAIL_MARGIN_SEC, trim_silence=true, engrave_musicxml=false, title="", composer=""))]
    #[allow(clippy::too_many_arguments)]
    fn session_infer_grid(
        &self,
        py: Python<'_>,
        notes: &Bound<'_, PyAny>,
        pedals: Option<&Bound<'_, PyAny>>,
        locks: Option<&Bound<'_, PyAny>>,
        topk_rerank: usize,
        has_beat_metre: Option<bool>,
        has_model2: bool,
        model1_batch_size: usize,
        model1_global_tokens: Option<usize>,
        beat_metre_batch_size: usize,
        model2_batch_size: usize,
        model2_shared_encoder: Option<bool>,
        model2_d_model: Option<usize>,
        model2_full_window_voice_pointer: Option<bool>,
        model2_voice_lookback: Option<usize>,
        model2_extra_dim: Option<usize>,
        lead_margin_sec: f64,
        tail_margin_sec: f64,
        trim_silence: bool,
        engrave_musicxml: bool,
        title: &str,
        composer: &str,
    ) -> PyResult<NativeSession> {
        let n_vec = extract_notes(py, notes)?;
        let p_vec = extract_pedals(py, pedals)?;
        let l_vec = match locks {
            Some(lk) if !lk.is_none() => parse_locks(py, lk)?,
            _ => Vec::new(),
        };
        let sc = build_session_config_from_py(
            &self.inner.config,
            SessionMode::GridOnly,
            topk_rerank,
            has_beat_metre,
            has_model2,
            model1_batch_size,
            model1_global_tokens,
            beat_metre_batch_size,
            model2_batch_size,
            model2_shared_encoder,
            model2_d_model,
            model2_full_window_voice_pointer,
            model2_voice_lookback,
            model2_extra_dim,
            lead_margin_sec,
            tail_margin_sec,
            trim_silence,
            engrave_musicxml,
            title.to_string(),
            composer.to_string(),
        );
        let sess = self
            .inner
            .session_infer_grid(sc, n_vec, p_vec, l_vec)
            .map_err(to_py_err)?;
        Ok(NativeSession { inner: sess })
    }

    #[pyo3(signature = (notes, pedals, emissions, locks=None, *, mode="full_score", topk_rerank=1, has_beat_metre=None, has_model2=true, beat_metre_batch_size=4, model2_batch_size=16, model2_shared_encoder=None, model2_d_model=None, model2_full_window_voice_pointer=None, model2_voice_lookback=None, model2_extra_dim=None, lead_margin_sec=score_domain::silence::DEFAULT_LEAD_MARGIN_SEC, tail_margin_sec=score_domain::silence::DEFAULT_TAIL_MARGIN_SEC, engrave_musicxml=false, title="", composer=""))]
    #[allow(clippy::too_many_arguments)]
    fn session_from_emissions(
        &self,
        py: Python<'_>,
        notes: &Bound<'_, PyAny>,
        pedals: Option<&Bound<'_, PyAny>>,
        emissions: &Bound<'_, PyMapping>,
        locks: Option<&Bound<'_, PyAny>>,
        mode: &str,
        topk_rerank: usize,
        has_beat_metre: Option<bool>,
        has_model2: bool,
        beat_metre_batch_size: usize,
        model2_batch_size: usize,
        model2_shared_encoder: Option<bool>,
        model2_d_model: Option<usize>,
        model2_full_window_voice_pointer: Option<bool>,
        model2_voice_lookback: Option<usize>,
        model2_extra_dim: Option<usize>,
        lead_margin_sec: f64,
        tail_margin_sec: f64,
        engrave_musicxml: bool,
        title: &str,
        composer: &str,
    ) -> PyResult<NativeSession> {
        let n_vec = extract_notes(py, notes)?;
        let p_vec = extract_pedals(py, pedals)?;
        let em = extract_m1_emissions_py(py, emissions)?;
        let l_vec = match locks {
            Some(lk) if !lk.is_none() => parse_locks(py, lk)?,
            _ => Vec::new(),
        };
        let smode = match mode {
            "grid_only" => SessionMode::GridOnly,
            _ => SessionMode::FullScore,
        };
        let sc = build_session_config_from_py(
            &self.inner.config,
            smode,
            topk_rerank,
            has_beat_metre,
            has_model2,
            8,
            None,
            beat_metre_batch_size,
            model2_batch_size,
            model2_shared_encoder,
            model2_d_model,
            model2_full_window_voice_pointer,
            model2_voice_lookback,
            model2_extra_dim,
            lead_margin_sec,
            tail_margin_sec,
            true,
            engrave_musicxml,
            title.to_string(),
            composer.to_string(),
        );
        let sess = self
            .inner
            .session_from_emissions(sc, n_vec, p_vec, l_vec, em)
            .map_err(to_py_err)?;
        Ok(NativeSession { inner: sess })
    }

    #[pyo3(signature = (notes, pedals, work_grid, *, tempo_reference_grid=None, trim_offset_sec=0.0, model2_batch_size=16, model2_shared_encoder=None, model2_d_model=None, model2_full_window_voice_pointer=None, model2_voice_lookback=None, model2_extra_dim=None, engrave_musicxml=false, title="", composer=""))]
    #[allow(clippy::too_many_arguments)]
    fn session_decode_with_grid(
        &self,
        py: Python<'_>,
        notes: &Bound<'_, PyAny>,
        pedals: Option<&Bound<'_, PyAny>>,
        work_grid: &Bound<'_, PyAny>,
        tempo_reference_grid: Option<&Bound<'_, PyAny>>,
        trim_offset_sec: f64,
        model2_batch_size: usize,
        model2_shared_encoder: Option<bool>,
        model2_d_model: Option<usize>,
        model2_full_window_voice_pointer: Option<bool>,
        model2_voice_lookback: Option<usize>,
        model2_extra_dim: Option<usize>,
        engrave_musicxml: bool,
        title: &str,
        composer: &str,
    ) -> PyResult<NativeSession> {
        let n_vec = extract_notes(py, notes)?;
        let p_vec = extract_pedals(py, pedals)?;
        let wg = extract_beat_grid_v2(py, work_grid)?;
        let trg = match tempo_reference_grid {
            Some(obj) if !obj.is_none() => Some(extract_beat_grid_v2(py, obj)?),
            _ => None,
        };
        let sc = build_session_config_from_py(
            &self.inner.config,
            SessionMode::DecodeWithGrid,
            1,
            Some(false),
            true,
            8,
            None,
            4,
            model2_batch_size,
            model2_shared_encoder,
            model2_d_model,
            model2_full_window_voice_pointer,
            model2_voice_lookback,
            model2_extra_dim,
            score_domain::silence::DEFAULT_LEAD_MARGIN_SEC,
            score_domain::silence::DEFAULT_TAIL_MARGIN_SEC,
            false,
            engrave_musicxml,
            title.to_string(),
            composer.to_string(),
        );
        let sess = self
            .inner
            .session_decode_with_grid(sc, n_vec, p_vec, wg, trg, trim_offset_sec)
            .map_err(to_py_err)?;
        Ok(NativeSession { inner: sess })
    }

    #[pyo3(signature = (score_result, repeat_config=None, *, arpeggio_config=None, simplify=None, simplify_config=None, ottava_config=None, max_bar_vel_diff=28.0))]
    #[allow(clippy::too_many_arguments)]
    fn engrave_musicxml<'py>(
        &self,
        py: Python<'py>,
        score_result: &Bound<'py, PyAny>,
        repeat_config: Option<&Bound<'py, PyAny>>,
        arpeggio_config: Option<&Bound<'py, PyAny>>,
        simplify: Option<String>,
        simplify_config: Option<&Bound<'py, PyAny>>,
        ottava_config: Option<&Bound<'py, PyAny>>,
        max_bar_vel_diff: f64,
    ) -> PyResult<(Bound<'py, PyBytes>, Option<Py<PyDict>>)> {
        engrave_score_to_musicxml_bytes_inner(
            py,
            score_result,
            repeat_config,
            arpeggio_config,
            simplify,
            simplify_config,
            ottava_config,
            max_bar_vel_diff,
            Some(&self.inner.config.ottava),
        )
    }

    fn restore_score_timestamps<'py>(
        &self,
        py: Python<'py>,
        score_result: &Bound<'py, PyAny>,
        trim_offset_sec: f64,
    ) -> PyResult<Py<PyDict>> {
        engine_restore_score_timestamps(py, score_result, trim_offset_sec)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = (LockKind::Beat, LockValue::None);
    m.add_class::<NativeEngine>()?;
    m.add_class::<NativeSession>()?;
    m.add_function(wrap_pyfunction!(default_runtime_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_runtime_config_v1_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_runtime_config_v1_1_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_runtime_config_v1_2_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_runtime_config_v2_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_runtime_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(m1_plan_windows, m)?)?;
    m.add_function(wrap_pyfunction!(m1_stitch_predictions, m)?)?;
    m.add_function(wrap_pyfunction!(m1_stitch_v13_55, m)?)?;
    m.add_function(wrap_pyfunction!(m1_stitch_v14_log_55, m)?)?;
    m.add_function(wrap_pyfunction!(m1_blend_emissions_log_domain, m)?)?;
    m.add_function(wrap_pyfunction!(m2_build_pass1_plan, m)?)?;
    m.add_function(wrap_pyfunction!(m2_stitch_pass1_predictions, m)?)?;
    m.add_function(wrap_pyfunction!(m2_plan_pass2_batches, m)?)?;
    m.add_function(wrap_pyfunction!(m2_stitch_pass2_predictions, m)?)?;
    m.add_function(wrap_pyfunction!(m2_finalize_stitched_voice_log_probs, m)?)?;
    m.add_function(wrap_pyfunction!(m2_compute_pass1_uncertainty_5, m)?)?;
    m.add_function(wrap_pyfunction!(m2_build_pass2_extra_features, m)?)?;
    m.add_function(wrap_pyfunction!(m2_build_dev_window_pass2_extra, m)?)?;
    m.add_function(wrap_pyfunction!(engrave_score_to_musicxml_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(detect_repeat_sections_native, m)?)?;
    m.add_function(wrap_pyfunction!(repeat_map_violates_velocity_contrast_native, m)?)?;
    m.add_function(wrap_pyfunction!(engine_restore_score_timestamps, m)?)?;
    Ok(())
}

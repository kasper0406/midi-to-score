//! PyO3 bindings for `score-engraving::interpretation::{repeats, simplify}`.

use std::collections::{BTreeMap, HashMap, HashSet};

use pyo3::exceptions::{PyRecursionError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySet, PyString, PyTuple};

use score_domain::events::{QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::metre::MetreSegment;
use score_engraving::{
    build_repeat_map_payload as rs_build_repeat_map_payload,
    clone_note_ottava_probs as rs_clone_note_ottava_probs,
    detect_repeat_sections as rs_detect_repeat_sections,
    get_simplify_config as rs_get_simplify_config,
    repeat_map_violates_velocity_contrast as rs_repeat_map_violates_velocity_contrast,
    simplify_notes_with_indices as rs_simplify_notes_with_indices, ArpeggiateDirection,
    EngravingError, MeasureLayout, RepeatBarInput, RepeatConfig, RepeatMapPayload,
    RepeatSection, RepeatSimilarity, RepeatSpan, SimplifyConfig, SimplifyGrid,
    SimplifyGridCallbacks, DIVISIONS_PER_QUARTER,
};

fn to_py_err(err: EngravingError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn extract_int_coerce(obj: &Bound<'_, PyAny>) -> PyResult<i32> {
    if let Ok(v) = obj.extract::<i32>() {
        return Ok(v);
    }
    if let Ok(v) = obj.extract::<i64>() {
        return Ok(v as i32);
    }
    Ok(obj.extract::<f64>()? as i32)
}

fn extract_opt_bool_truthy(obj: &Bound<'_, PyAny>, attr: &Bound<'_, PyString>) -> bool {
    obj.getattr(attr)
        .ok()
        .and_then(|v| v.is_truthy().ok())
        .unwrap_or(false)
}

fn coerce_py_float(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(v);
    }
    py.import(intern!(py, "builtins"))?
        .getattr(intern!(py, "float"))?
        .call1((obj,))?
        .extract::<f64>()
}

fn extract_measure_layout(py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<MeasureLayout> {
    let first_m = extract_int_coerce(&layout.getattr(intern!(py, "first_measure"))?)?;
    let last_m = extract_int_coerce(&layout.getattr(intern!(py, "last_measure"))?)?;
    let total_divs = extract_int_coerce(&layout.getattr(intern!(py, "total_divs"))?)?;
    if last_m < first_m {
        return MeasureLayout::new(first_m, last_m, total_divs, Vec::new(), Vec::new(), Vec::new())
            .map_err(to_py_err);
    }

    let starts_obj = layout.getattr(intern!(py, "starts"))?;
    let ends_obj = layout.getattr(intern!(py, "ends"))?;
    let beat_divs_attr = layout.getattr(intern!(py, "beat_divs")).ok();
    let beat_divs_dict = beat_divs_attr
        .as_ref()
        .and_then(|obj| obj.downcast::<PyDict>().ok());
    let beat_divs_fn = layout.getattr(intern!(py, "beat_divs_for")).ok();
    let has_beat_divs_fn = beat_divs_fn.as_ref().is_some_and(|f| f.is_callable());

    let n = (last_m - first_m + 1) as usize;
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    let mut beat_divs = Vec::with_capacity(n);

    for m in first_m..=last_m {
        starts.push(extract_int_coerce(&starts_obj.get_item(m)?)?);
        ends.push(extract_int_coerce(&ends_obj.get_item(m)?)?);
        let bd = if let Some(d) = beat_divs_dict {
            if let Some(val) = d.get_item(m)? {
                extract_int_coerce(&val)?
            } else if has_beat_divs_fn {
                extract_int_coerce(&beat_divs_fn.as_ref().unwrap().call1((m,))?)?
            } else {
                DIVISIONS_PER_QUARTER
            }
        } else if has_beat_divs_fn {
            extract_int_coerce(&beat_divs_fn.as_ref().unwrap().call1((m,))?)?
        } else {
            DIVISIONS_PER_QUARTER
        };
        beat_divs.push(bd.max(1));
    }

    MeasureLayout::new(first_m, last_m, total_divs, starts, ends, beat_divs).map_err(to_py_err)
}

fn extract_repeat_notes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<QuantizedNote>> {
    let a_pitch = intern!(py, "pitch");
    let a_on_q = intern!(py, "onset_quarter");
    let a_dur_q = intern!(py, "duration_quarter");
    let a_vel = intern!(py, "velocity");
    let a_staff = intern!(py, "staff");
    let a_grace = intern!(py, "is_grace");

    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        out.push(QuantizedNote {
            note_id: String::new(),
            pitch: extract_int_coerce(&obj.getattr(a_pitch)?)?,
            onset_sec: 0.0,
            offset_sec: 0.0,
            velocity: extract_int_coerce(&obj.getattr(a_vel)?)?,
            onset_beat: 0.0,
            duration_beat: 0.0,
            onset_quarter: obj.getattr(a_on_q)?.extract()?,
            duration_quarter: obj.getattr(a_dur_q)?.extract()?,
            measure: 0,
            beat_in_measure: 0.0,
            subdivision: 4,
            staff: extract_int_coerce(&obj.getattr(a_staff)?)?,
            voice: 1,
            step: String::new(),
            alter: 0,
            octave: 4,
            is_grace: extract_opt_bool_truthy(&obj, a_grace),
            is_staccato: false,
            under_pedal: false,
        });
    }
    Ok(out)
}

fn extract_repeat_config(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<RepeatConfig> {
    let Some(cfg) = obj else {
        return Ok(RepeatConfig::default());
    };
    if cfg.is_none() {
        return Ok(RepeatConfig::default());
    }
    Ok(RepeatConfig {
        min_bars: extract_int_coerce(&cfg.getattr(intern!(py, "min_bars"))?)?.max(1) as usize,
        max_volta_bars: extract_int_coerce(&cfg.getattr(intern!(py, "max_volta_bars"))?)?.max(0)
            as usize,
        min_mean_notes_per_bar: cfg
            .getattr(intern!(py, "min_mean_notes_per_bar"))?
            .extract()?,
        min_total_notes_per_pass: extract_int_coerce(
            &cfg.getattr(intern!(py, "min_total_notes_per_pass"))?,
        )?
        .max(0) as usize,
        coarse_cosine_thresh: cfg
            .getattr(intern!(py, "coarse_cosine_thresh"))?
            .extract()?,
        pitch_onset_f1_thresh: cfg
            .getattr(intern!(py, "pitch_onset_f1_thresh"))?
            .extract()?,
        pitch_f1_thresh: cfg.getattr(intern!(py, "pitch_f1_thresh"))?.extract()?,
        min_bar_pitch_f1_thresh: cfg
            .getattr(intern!(py, "min_bar_pitch_f1_thresh"))?
            .extract()?,
        per_staff_f1_thresh: cfg.getattr(intern!(py, "per_staff_f1_thresh"))?.extract()?,
        volta_distinct_f1_max: cfg
            .getattr(intern!(py, "volta_distinct_f1_max"))?
            .extract()?,
    })
}

fn extract_repeat_bars(seq: &Bound<'_, PyAny>) -> PyResult<Vec<RepeatBarInput>> {
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let tup = obj.downcast::<PyTuple>()?;
        out.push(RepeatBarInput {
            measure: tup.get_item(0)?.extract()?,
            start_sec: tup.get_item(1)?.extract()?,
            end_sec: tup.get_item(2)?.extract()?,
            time_sig: TimeSignature {
                numerator: tup.get_item(3)?.extract()?,
                denominator: tup.get_item(4)?.extract()?,
            },
            nominal_time_sig: TimeSignature {
                numerator: tup.get_item(5)?.extract()?,
                denominator: tup.get_item(6)?.extract()?,
            },
            qpb: tup.get_item(7)?.extract()?,
            key_fifths: tup.get_item(8)?.extract()?,
            key_mode: tup.get_item(9)?.extract()?,
            tempo_bpm: tup.get_item(10)?.extract()?,
            beat_unit: tup.get_item(11)?.extract()?,
            dotted: tup.get_item(12)?.extract()?,
            sound_tempo: tup.get_item(13)?.extract()?,
        });
    }
    Ok(out)
}

fn extract_arpeggiate_by_index(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<HashMap<usize, ArpeggiateDirection>>> {
    let Some(raw) = obj else {
        return Ok(None);
    };
    if raw.is_none() {
        return Ok(None);
    }
    let mut map = HashMap::with_capacity(raw.len().unwrap_or(0));
    for pair_obj in raw.call_method0(intern!(py, "items"))?.try_iter()? {
        let pair = pair_obj?;
        let idx_raw = extract_int_coerce(&pair.get_item(0)?)?;
        if idx_raw < 0 {
            continue;
        }
        let dir_obj = pair.get_item(1)?;
        if let Ok(dir_s) = dir_obj.extract::<String>() {
            if let Some(dir) = ArpeggiateDirection::parse(&dir_s) {
                map.insert(idx_raw as usize, dir);
            }
        }
    }
    Ok(Some(map))
}

fn opt_pair_to_py(py: Python<'_>, pair: Option<[i32; 2]>) -> PyResult<PyObject> {
    match pair {
        Some([a, b]) => Ok(PyList::new(py, [a, b])?.into_any().unbind()),
        None => Ok(py.None()),
    }
}

fn payload_to_py_dict(py: Python<'_>, payload: &RepeatMapPayload) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item(intern!(py, "schema_version"), payload.schema_version)?;
    out.set_item(intern!(py, "folded"), payload.folded)?;

    let repeats_list = PyList::empty(py);
    for r in &payload.repeats {
        let r_dict = PyDict::new(py);
        r_dict.set_item(intern!(py, "unfolded_pass1"), PyList::new(py, r.unfolded_pass1)?)?;
        r_dict.set_item(intern!(py, "unfolded_pass2"), PyList::new(py, r.unfolded_pass2)?)?;
        r_dict.set_item(
            intern!(py, "volta1_unfolded"),
            opt_pair_to_py(py, r.volta1_unfolded)?,
        )?;
        r_dict.set_item(
            intern!(py, "volta2_unfolded"),
            opt_pair_to_py(py, r.volta2_unfolded)?,
        )?;
        r_dict.set_item(intern!(py, "visual_body"), PyList::new(py, r.visual_body)?)?;
        r_dict.set_item(
            intern!(py, "visual_volta1"),
            opt_pair_to_py(py, r.visual_volta1)?,
        )?;
        r_dict.set_item(
            intern!(py, "visual_volta2"),
            opt_pair_to_py(py, r.visual_volta2)?,
        )?;
        r_dict.set_item(intern!(py, "kept_pass"), r.kept_pass)?;
        r_dict.set_item(intern!(py, "times"), r.times)?;

        let sim_dict = PyDict::new(py);
        sim_dict.set_item(intern!(py, "pitch_onset_f1"), r.similarity.pitch_onset_f1)?;
        sim_dict.set_item(intern!(py, "pitch_f1"), r.similarity.pitch_f1)?;
        sim_dict.set_item(intern!(py, "rh_f1"), r.similarity.rh_f1)?;
        sim_dict.set_item(intern!(py, "lh_f1"), r.similarity.lh_f1)?;
        sim_dict.set_item(intern!(py, "min_bar_f1"), r.similarity.min_bar_f1)?;
        r_dict.set_item(intern!(py, "similarity"), sim_dict)?;

        repeats_list.append(r_dict)?;
    }
    out.set_item(intern!(py, "repeats"), repeats_list)?;

    let tl_list = PyList::empty(py);
    for seg in &payload.playthrough_timeline {
        let seg_dict = PyDict::new(py);
        seg_dict.set_item(intern!(py, "pass_index"), seg.pass_index)?;
        seg_dict.set_item(
            intern!(py, "unfolded_measures"),
            PyList::new(py, seg.unfolded_measures)?,
        )?;
        seg_dict.set_item(
            intern!(py, "visual_measures"),
            PyList::new(py, seg.visual_measures)?,
        )?;
        seg_dict.set_item(intern!(py, "start_sec"), seg.start_sec)?;
        seg_dict.set_item(intern!(py, "end_sec"), seg.end_sec)?;
        tl_list.append(seg_dict)?;
    }
    out.set_item(intern!(py, "playthrough_timeline"), tl_list)?;

    let vmt_list = PyList::empty(py);
    for vmt in &payload.visual_measure_times {
        let vmt_dict = PyDict::new(py);
        vmt_dict.set_item(intern!(py, "visual_measure"), vmt.visual_measure)?;
        vmt_dict.set_item(
            intern!(py, "unfolded_measures"),
            PyList::new(py, &vmt.unfolded_measures)?,
        )?;
        let passes_list = PyList::empty(py);
        for p in &vmt.passes {
            let p_dict = PyDict::new(py);
            p_dict.set_item(intern!(py, "pass_index"), p.pass_index)?;
            p_dict.set_item(intern!(py, "unfolded_measure"), p.unfolded_measure)?;
            p_dict.set_item(intern!(py, "start_sec"), p.start_sec)?;
            p_dict.set_item(intern!(py, "end_sec"), p.end_sec)?;
            passes_list.append(p_dict)?;
        }
        vmt_dict.set_item(intern!(py, "passes"), passes_list)?;
        vmt_list.append(vmt_dict)?;
    }
    out.set_item(intern!(py, "visual_measure_times"), vmt_list)?;

    let u2v = PyDict::new(py);
    for (k, v) in &payload.unfolded_to_visual {
        u2v.set_item(k, *v)?;
    }
    out.set_item(intern!(py, "unfolded_to_visual"), u2v)?;

    let v2u = PyDict::new(py);
    for (k, v) in &payload.visual_to_unfolded {
        v2u.set_item(k, PyList::new(py, v)?)?;
    }
    out.set_item(intern!(py, "visual_to_unfolded"), v2u)?;

    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (notes, measure_layout, bars, config=None, arpeggiate_by_index=None, max_bar_vel_diff=None))]
fn detect_repeat_sections(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    measure_layout: &Bound<'_, PyAny>,
    bars: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyAny>>,
    arpeggiate_by_index: Option<&Bound<'_, PyAny>>,
    max_bar_vel_diff: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let notes_vec = extract_repeat_notes(py, notes)?;
    let layout = extract_measure_layout(py, measure_layout)?;
    let bars_vec = extract_repeat_bars(bars)?;
    let cfg = extract_repeat_config(py, config)?;
    let arp_map = extract_arpeggiate_by_index(py, arpeggiate_by_index)?;

    let payload = py.allow_threads(|| {
        rs_detect_repeat_sections(
            &notes_vec,
            &layout,
            &bars_vec,
            &cfg,
            arp_map.as_ref(),
            max_bar_vel_diff,
        )
    });
    payload_to_py_dict(py, &payload)
}

#[pyfunction]
#[pyo3(signature = (notes, unfolded_layout, rmap, max_bar_vel_diff=28.0))]
fn repeat_map_violates_velocity_contrast(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    unfolded_layout: &Bound<'_, PyAny>,
    rmap: &Bound<'_, PyAny>,
    max_bar_vel_diff: f64,
) -> PyResult<bool> {
    let mapping_abc = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Mapping"))?;
    let sequence_abc = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Sequence"))?;

    if !rmap.is_instance(&mapping_abc)? {
        return Ok(false);
    }
    let folded_ok = rmap
        .call_method1(intern!(py, "get"), ("folded",))
        .ok()
        .and_then(|v| v.is_truthy().ok())
        .unwrap_or(false);
    if !folded_ok {
        return Ok(false);
    }

    let Ok(reps) = rmap.call_method1(intern!(py, "get"), ("repeats",)) else {
        return Ok(false);
    };
    if reps.is_none()
        || reps.is_instance_of::<PyString>()
        || reps.is_instance_of::<PyBytes>()
        || !reps.is_instance(&sequence_abc)?
        || reps.len().unwrap_or(0) == 0
    {
        return Ok(false);
    }

    let k_p1 = intern!(py, "unfolded_pass1");
    let k_p2 = intern!(py, "unfolded_pass2");
    let mut spans = Vec::with_capacity(reps.len().unwrap_or(0));
    for item in reps.try_iter()? {
        let rep = item?;
        if !rep.is_instance(&mapping_abc)? {
            continue;
        }
        let Ok(p1) = rep.call_method1(intern!(py, "get"), (k_p1,)) else {
            continue;
        };
        let Ok(p2) = rep.call_method1(intern!(py, "get"), (k_p2,)) else {
            continue;
        };
        if !p1.is_instance(&sequence_abc)? || !p2.is_instance(&sequence_abc)? {
            continue;
        }
        if p1.len().unwrap_or(0) < 2 || p2.len().unwrap_or(0) < 2 {
            continue;
        }
        let s1 = extract_int_coerce(&p1.get_item(0)?)?;
        let e1 = extract_int_coerce(&p1.get_item(1)?)?;
        let s2 = extract_int_coerce(&p2.get_item(0)?)?;
        let e2 = extract_int_coerce(&p2.get_item(1)?)?;
        spans.push(RepeatSpan {
            unfolded_pass1: (s1, e1),
            unfolded_pass2: (s2, e2),
        });
    }
    if spans.is_empty() {
        return Ok(false);
    }

    let notes_vec = extract_repeat_notes(py, notes)?;
    if notes_vec.is_empty() {
        return Ok(false);
    }
    let layout = extract_measure_layout(py, unfolded_layout)?;
    Ok(py.allow_threads(|| {
        rs_repeat_map_violates_velocity_contrast(&notes_vec, &layout, &spans, max_bar_vel_diff)
    }))
}

#[pyfunction]
fn build_repeat_map_payload(
    py: Python<'_>,
    selected: &Bound<'_, PyAny>,
    first_measure: i32,
    last_measure: i32,
    starts_sec: HashMap<i32, f64>,
    ends_sec: HashMap<i32, f64>,
) -> PyResult<Py<PyDict>> {
    let mut secs = Vec::with_capacity(selected.len().unwrap_or(0));
    for item in selected.try_iter()? {
        let obj = item?;
        let p1: (i32, i32) = obj.getattr(intern!(py, "unfolded_pass1"))?.extract()?;
        let p2: (i32, i32) = obj.getattr(intern!(py, "unfolded_pass2"))?.extract()?;
        let v1: Option<(i32, i32)> = obj.getattr(intern!(py, "volta1_unfolded"))?.extract()?;
        let v2: Option<(i32, i32)> = obj.getattr(intern!(py, "volta2_unfolded"))?.extract()?;
        let kept_pass: i32 = obj.getattr(intern!(py, "kept_pass"))?.extract()?;
        let times: i32 = obj.getattr(intern!(py, "times"))?.extract()?;
        let sim_obj = obj.getattr(intern!(py, "similarity"))?;
        let sim = RepeatSimilarity {
            pitch_onset_f1: sim_obj.get_item("pitch_onset_f1")?.extract()?,
            pitch_f1: sim_obj.get_item("pitch_f1")?.extract()?,
            rh_f1: sim_obj.get_item("rh_f1")?.extract()?,
            lh_f1: sim_obj.get_item("lh_f1")?.extract()?,
            min_bar_f1: sim_obj.get_item("min_bar_f1")?.extract()?,
        };
        secs.push(RepeatSection {
            unfolded_pass1: p1,
            unfolded_pass2: p2,
            volta1_unfolded: v1,
            volta2_unfolded: v2,
            kept_pass,
            times,
            similarity: sim,
        });
    }
    let payload = py.allow_threads(|| {
        rs_build_repeat_map_payload(&secs, first_measure, last_measure, &starts_sec, &ends_sec)
    });
    payload_to_py_dict(py, &payload)
}

fn validate_mode_arg(mode: &Bound<'_, PyAny>) -> PyResult<SimplifyConfig> {
    if !mode.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(format!(
            "Unsupported simplify mode: {}; expected 'clean' or 'easy'.",
            mode.repr()?
        )));
    }
    let mode_str = mode.extract::<String>()?;
    rs_get_simplify_config(&mode_str).map_err(to_py_err)
}

fn extract_simplify_config(
    py: Python<'_>,
    preset: SimplifyConfig,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<SimplifyConfig> {
    let Some(cfg) = obj else {
        return Ok(preset);
    };
    if cfg.is_none() {
        return Ok(preset);
    }
    let mode_obj = cfg.getattr(intern!(py, "mode"))?;
    let mode = if mode_obj.is_instance_of::<PyString>() {
        mode_obj.extract::<String>()?
    } else {
        return Err(PyValueError::new_err(format!(
            "Unsupported SimplifyConfig.mode: {}; expected 'clean' or 'easy'.",
            mode_obj.repr()?
        )));
    };
    if mode != "clean" && mode != "easy" {
        return Err(PyValueError::new_err(format!(
            "Unsupported SimplifyConfig.mode: {mode:?}; expected 'clean' or 'easy'."
        )));
    }
    let ghost_max_abs_obj = cfg.getattr(intern!(py, "ghost_max_abs_vel"))?;
    let ghost_max_abs_vel = if ghost_max_abs_obj.is_none() {
        None
    } else {
        Some(extract_int_coerce(&ghost_max_abs_obj)?)
    };
    let max_span_obj = cfg.getattr(intern!(py, "max_hand_span_semitones"))?;
    let max_hand_span_semitones = if max_span_obj.is_none() {
        None
    } else {
        Some(extract_int_coerce(&max_span_obj)?)
    };
    Ok(SimplifyConfig {
        mode,
        drop_ghost_notes: cfg.getattr(intern!(py, "drop_ghost_notes"))?.is_truthy()?,
        ghost_min_abs_vel: extract_int_coerce(&cfg.getattr(intern!(py, "ghost_min_abs_vel"))?)?,
        ghost_max_abs_vel,
        ghost_percentile: cfg.getattr(intern!(py, "ghost_percentile"))?.extract()?,
        ghost_vel_contrast: extract_int_coerce(&cfg.getattr(intern!(py, "ghost_vel_contrast"))?)?,
        ghost_window_sec: cfg.getattr(intern!(py, "ghost_window_sec"))?.extract()?,
        ghost_max_dur_quarter: cfg
            .getattr(intern!(py, "ghost_max_dur_quarter"))?
            .extract()?,
        ghost_max_dur_sec: cfg.getattr(intern!(py, "ghost_max_dur_sec"))?.extract()?,
        cap_chords: cfg.getattr(intern!(py, "cap_chords"))?.is_truthy()?,
        max_rh_chord_notes: extract_int_coerce(&cfg.getattr(intern!(py, "max_rh_chord_notes"))?)?
            .max(1) as usize,
        max_lh_chord_notes: extract_int_coerce(&cfg.getattr(intern!(py, "max_lh_chord_notes"))?)?
            .max(1) as usize,
        max_hand_span_semitones,
        max_voices_per_staff: extract_int_coerce(
            &cfg.getattr(intern!(py, "max_voices_per_staff"))?,
        )?
        .max(1) as usize,
    })
}

fn clone_meta_val(py: Python<'_>, val: &Bound<'_, PyAny>, depth: usize) -> PyResult<PyObject> {
    if depth > 128 {
        return Err(PyRecursionError::new_err(
            "metadata nesting depth exceeded while cloning",
        ));
    }
    if val.is_instance_of::<PyDict>() {
        let src = val.downcast::<PyDict>()?;
        let dst = PyDict::new(py);
        for (k, v) in src.iter() {
            dst.set_item(k, clone_meta_val(py, &v, depth + 1)?)?;
        }
        return Ok(dst.into_any().unbind());
    }
    if val.is_instance_of::<PyList>() {
        let src = val.downcast::<PyList>()?;
        let dst = PyList::empty(py);
        for item in src.iter() {
            dst.append(clone_meta_val(py, &item, depth + 1)?)?;
        }
        return Ok(dst.into_any().unbind());
    }
    if val.is_instance_of::<PySet>() {
        let src = val.downcast::<PySet>()?;
        let dst = PySet::empty(py)?;
        for item in src.iter() {
            dst.add(clone_meta_val(py, &item, depth + 1)?)?;
        }
        return Ok(dst.into_any().unbind());
    }
    if val.is_instance_of::<PyTuple>() {
        let src = val.downcast::<PyTuple>()?;
        let mut items = Vec::with_capacity(src.len());
        for item in src.iter() {
            items.push(clone_meta_val(py, &item, depth + 1)?);
        }
        return Ok(PyTuple::new(py, items)?.into_any().unbind());
    }
    Ok(val.clone().unbind())
}

fn extract_ottava_probs_map(
    py: Python<'_>,
    raw_map: &Bound<'_, PyAny>,
) -> PyResult<Option<HashMap<String, [f64; 3]>>> {
    if raw_map.is_none() {
        return Ok(None);
    }
    let mapping_abc = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Mapping"))?;
    if !raw_map.is_instance(&mapping_abc)? {
        return Ok(None);
    }
    let mut parsed = HashMap::with_capacity(raw_map.len().unwrap_or(0));
    for item in raw_map.call_method0(intern!(py, "items"))?.try_iter()? {
        let pair = item?;
        let nid_s = pair.get_item(0)?.str()?.extract::<String>()?;
        let probs = pair.get_item(1)?;
        if probs.is_instance_of::<PyString>()
            || probs.is_instance_of::<PyBytes>()
            || probs.is_instance(&mapping_abc)?
        {
            continue;
        }
        let Ok(len) = probs.len() else {
            continue;
        };
        if len < 3 {
            continue;
        }
        let Ok(v0) = probs.get_item(0).and_then(|v| coerce_py_float(py, &v)) else {
            continue;
        };
        let Ok(v1) = probs.get_item(1).and_then(|v| coerce_py_float(py, &v)) else {
            continue;
        };
        let Ok(v2) = probs.get_item(2).and_then(|v| coerce_py_float(py, &v)) else {
            continue;
        };
        parsed.insert(nid_s, [v0, v1, v2]);
    }
    Ok(Some(parsed))
}

fn resolve_simplify_ottava_probs(
    py: Python<'_>,
    score_result: &Bound<'_, PyAny>,
    raw_meta_dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<HashMap<String, [f64; 3]>>> {
    let mapping_abc = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Mapping"))?;
    let primary_obj = score_result.getattr(intern!(py, "note_ottava_probs")).ok();
    let meta_obj = match raw_meta_dict {
        Some(d) => d.get_item(intern!(py, "note_ottava_probs"))?,
        None => None,
    };

    let primary_is_map = primary_obj
        .as_ref()
        .is_some_and(|o| o.is_instance(&mapping_abc).unwrap_or(false));
    let meta_is_map = meta_obj
        .as_ref()
        .is_some_and(|o| o.is_instance(&mapping_abc).unwrap_or(false));

    if primary_is_map {
        let p = primary_obj.as_ref().unwrap();
        if p.len().unwrap_or(0) > 0 {
            return extract_ottava_probs_map(py, p);
        }
    }
    if meta_is_map {
        let m = meta_obj.as_ref().unwrap();
        if m.len().unwrap_or(0) > 0 {
            return extract_ottava_probs_map(py, m);
        }
    }
    if primary_is_map || meta_is_map {
        return Ok(Some(HashMap::new()));
    }
    Ok(None)
}

fn extract_simplify_notes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<QuantizedNote>> {
    let a_id = intern!(py, "note_id");
    let a_pitch = intern!(py, "pitch");
    let a_on_sec = intern!(py, "onset_sec");
    let a_off_sec = intern!(py, "offset_sec");
    let a_vel = intern!(py, "velocity");
    let a_on_beat = intern!(py, "onset_beat");
    let a_dur_beat = intern!(py, "duration_beat");
    let a_on_q = intern!(py, "onset_quarter");
    let a_dur_q = intern!(py, "duration_quarter");
    let a_measure = intern!(py, "measure");
    let a_bib = intern!(py, "beat_in_measure");
    let a_staff = intern!(py, "staff");
    let a_voice = intern!(py, "voice");
    let a_grace = intern!(py, "is_grace");

    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let note_id = match obj.getattr(a_id) {
            Ok(v) if !v.is_none() => v.str()?.extract::<String>()?,
            _ => String::new(),
        };
        out.push(QuantizedNote {
            note_id,
            pitch: extract_int_coerce(&obj.getattr(a_pitch)?)?,
            onset_sec: obj.getattr(a_on_sec)?.extract()?,
            offset_sec: obj.getattr(a_off_sec)?.extract()?,
            velocity: extract_int_coerce(&obj.getattr(a_vel)?)?,
            onset_beat: obj.getattr(a_on_beat)?.extract()?,
            duration_beat: obj.getattr(a_dur_beat)?.extract()?,
            onset_quarter: obj.getattr(a_on_q)?.extract()?,
            duration_quarter: obj.getattr(a_dur_q)?.extract()?,
            measure: extract_int_coerce(&obj.getattr(a_measure)?)?,
            beat_in_measure: obj.getattr(a_bib)?.extract()?,
            subdivision: 4,
            staff: extract_int_coerce(&obj.getattr(a_staff)?)?,
            voice: extract_int_coerce(&obj.getattr(a_voice)?)?,
            step: String::new(),
            alter: 0,
            octave: 4,
            is_grace: extract_opt_bool_truthy(&obj, a_grace),
            is_staccato: false,
            under_pedal: false,
        });
    }
    Ok(out)
}

enum ExtractedGrid {
    None,
    TimeSignature(TimeSignature),
    BeatGridV2(BeatGridV2),
    CustomCallbacks {
        ts: Option<TimeSignature>,
        q2b: PyObject,
        b2bb: Option<PyObject>,
    },
}

struct PySimplifyCallbacks<'py> {
    py: Python<'py>,
    q2b: Bound<'py, PyAny>,
    b2bb: Option<Bound<'py, PyAny>>,
}

impl SimplifyGridCallbacks for PySimplifyCallbacks<'_> {
    fn quarter_to_beat(&mut self, quarter: f64) -> Result<Option<f64>, EngravingError> {
        let res = self
            .q2b
            .call1((quarter,))
            .and_then(|v| coerce_py_float(self.py, &v))
            .map_err(|e| EngravingError::InvalidSimplifyMode(e.to_string()))?;
        Ok(Some(res))
    }

    fn beat_to_bar_and_beat(&mut self, beat: f64) -> Result<Option<(i32, f64)>, EngravingError> {
        let Some(ref fn_b2bb) = self.b2bb else {
            return Ok(None);
        };
        let tup = fn_b2bb
            .call1((beat,))
            .map_err(|e| EngravingError::InvalidSimplifyMode(e.to_string()))?;
        let meas = tup
            .get_item(0)
            .and_then(|v| extract_int_coerce(&v))
            .map_err(|e| EngravingError::InvalidSimplifyMode(e.to_string()))?;
        let bib = tup
            .get_item(1)
            .and_then(|v| coerce_py_float(self.py, &v))
            .map_err(|e| EngravingError::InvalidSimplifyMode(e.to_string()))?;
        Ok(Some((meas, bib)))
    }
}

fn extract_time_signature_opt(py: Python<'_>, grid: &Bound<'_, PyAny>) -> Option<TimeSignature> {
    let ts_obj = grid.getattr(intern!(py, "time_signature")).ok()?;
    if ts_obj.is_none() {
        return None;
    }
    let num = extract_int_coerce(&ts_obj.getattr(intern!(py, "numerator")).ok()?).ok()?;
    let den = extract_int_coerce(&ts_obj.getattr(intern!(py, "denominator")).ok()?).ok()?;
    Some(TimeSignature {
        numerator: num,
        denominator: den,
    })
}

fn extract_beat_grid_v2(py: Python<'_>, grid: &Bound<'_, PyAny>) -> PyResult<BeatGridV2> {
    let beats_sec: Vec<f64> = grid.getattr(intern!(py, "beats_sec"))?.extract()?;
    let downbeat_indices: Vec<usize> = grid.getattr(intern!(py, "downbeat_indices"))?.extract()?;
    let pickup_beats: usize = grid.getattr(intern!(py, "pickup_beats"))?.extract()?;
    let tempo_bpm_median: f64 = grid.getattr(intern!(py, "tempo_bpm_median"))?.extract()?;

    let raw_segs = grid.getattr(intern!(py, "metre_segments"))?;
    let a_sb = intern!(py, "start_bar");
    let a_eb = intern!(py, "end_bar");
    let a_pg = intern!(py, "pulse_grouping_id");
    let a_wt = intern!(py, "written_ts_id");
    let a_qpb = intern!(py, "quarters_per_beat");
    let a_ru = intern!(py, "runner_up_ts_id");
    let a_mg = intern!(py, "ts_margin");

    let mut segs = Vec::with_capacity(raw_segs.len().unwrap_or(0));
    for item in raw_segs.try_iter()? {
        let s = item?;
        let ru_obj = s.getattr(a_ru)?;
        let runner_up_ts_id = if ru_obj.is_none() {
            None
        } else {
            Some(ru_obj.extract::<usize>()?)
        };
        segs.push(MetreSegment {
            start_bar: s.getattr(a_sb)?.extract()?,
            end_bar: s.getattr(a_eb)?.extract()?,
            pulse_grouping_id: s.getattr(a_pg)?.extract()?,
            written_ts_id: s.getattr(a_wt)?.extract()?,
            quarters_per_beat: s.getattr(a_qpb)?.extract()?,
            runner_up_ts_id,
            ts_margin: s.getattr(a_mg)?.extract()?,
        });
    }

    Ok(BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        segs,
        pickup_beats,
        tempo_bpm_median,
        Vec::new(),
        Vec::new(),
        BTreeMap::new(),
    ))
}

fn extract_simplify_grid(py: Python<'_>, grid_opt: Option<&Bound<'_, PyAny>>) -> PyResult<ExtractedGrid> {
    let Some(grid) = grid_opt else {
        return Ok(ExtractedGrid::None);
    };
    if grid.is_none() {
        return Ok(ExtractedGrid::None);
    }

    if let Ok(bv2_mod) = py.import(intern!(py, "scorer.m2.beatgrid_v2")) {
        if let Ok(bv2_cls) = bv2_mod.getattr(intern!(py, "BeatGridV2")) {
            if grid.get_type().is(&bv2_cls) {
                return Ok(ExtractedGrid::BeatGridV2(extract_beat_grid_v2(py, grid)?));
            }
        }
    }

    let q2b_attr = grid.getattr(intern!(py, "quarter_to_beat")).ok();
    if let Some(q2b_fn) = q2b_attr.filter(|f| f.is_callable()) {
        let b2bb_fn = grid
            .getattr(intern!(py, "beat_to_bar_and_beat"))
            .ok()
            .filter(|f| f.is_callable())
            .map(|f| f.unbind());
        let ts = extract_time_signature_opt(py, grid);
        return Ok(ExtractedGrid::CustomCallbacks {
            ts,
            q2b: q2b_fn.unbind(),
            b2bb: b2bb_fn,
        });
    }

    Ok(match extract_time_signature_opt(py, grid) {
        Some(ts) => ExtractedGrid::TimeSignature(ts),
        None => ExtractedGrid::None,
    })
}

#[pyfunction]
fn simplify_validate_mode(mode: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(validate_mode_arg(mode)?.mode)
}

type SimplifiedNoteUpdate = (usize, f64, f64, f64, f64, i32, f64, i32);
type OttavaMapPy = HashMap<String, (f64, f64, f64)>;

#[pyfunction]
#[pyo3(signature = (score_result, mode, config=None))]
fn simplify_score_result(
    py: Python<'_>,
    score_result: &Bound<'_, PyAny>,
    mode: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<SimplifiedNoteUpdate>, Py<PyDict>, Option<OttavaMapPy>)> {
    let preset = validate_mode_arg(mode)?;
    let cfg = extract_simplify_config(py, preset, config)?;

    let raw_meta_obj = score_result.getattr(intern!(py, "metadata"))?;
    let raw_meta_dict = if raw_meta_obj.is_instance_of::<PyDict>() {
        Some(raw_meta_obj.downcast::<PyDict>()?)
    } else {
        None
    };

    let copied_meta_obj = match raw_meta_dict {
        Some(d) => clone_meta_val(py, d.as_any(), 0)?,
        None => PyDict::new(py).into_any().unbind(),
    };
    let copied_meta = copied_meta_obj.bind(py).downcast::<PyDict>()?;
    let k_rep = intern!(py, "repeat_map");
    if copied_meta.contains(k_rep)? {
        copied_meta.del_item(k_rep)?;
    }

    let src_ott = resolve_simplify_ottava_probs(py, score_result, raw_meta_dict)?;
    let notes_obj = score_result.getattr(intern!(py, "notes"))?;
    if notes_obj.len().unwrap_or(0) == 0 {
        let out_ott = if src_ott.is_some() {
            copied_meta.set_item(intern!(py, "note_ottava_probs"), PyDict::new(py))?;
            Some(HashMap::new())
        } else {
            None
        };
        return Ok((Vec::new(), copied_meta.clone().unbind(), out_ott));
    }

    let notes_vec = extract_simplify_notes(py, &notes_obj)?;
    let k_bv2 = intern!(py, "beat_grid_v2");
    let grid_ref_obj = if copied_meta.contains(k_bv2)? {
        copied_meta.get_item(k_bv2)?
    } else {
        Some(score_result.getattr(intern!(py, "beat_grid"))?)
    };
    let extracted_grid = extract_simplify_grid(py, grid_ref_obj.as_ref())?;

    let out = match extracted_grid {
        ExtractedGrid::None => {
            py.allow_threads(|| rs_simplify_notes_with_indices(&notes_vec, &cfg, SimplifyGrid::None, None))
                .map_err(to_py_err)?
        }
        ExtractedGrid::TimeSignature(ts) => py
            .allow_threads(|| {
                rs_simplify_notes_with_indices(&notes_vec, &cfg, SimplifyGrid::TimeSignature(ts), None)
            })
            .map_err(to_py_err)?,
        ExtractedGrid::BeatGridV2(ref bv2) => py
            .allow_threads(|| {
                rs_simplify_notes_with_indices(&notes_vec, &cfg, SimplifyGrid::BeatGridV2(bv2), None)
            })
            .map_err(to_py_err)?,
        ExtractedGrid::CustomCallbacks { ts, q2b, b2bb } => {
            let mut cb = PySimplifyCallbacks {
                py,
                q2b: q2b.into_bound(py),
                b2bb: b2bb.map(|o| o.into_bound(py)),
            };
            let grid_kind = match ts {
                Some(t) => SimplifyGrid::TimeSignature(t),
                None => SimplifyGrid::None,
            };
            rs_simplify_notes_with_indices(&notes_vec, &cfg, grid_kind, Some(&mut cb))
                .map_err(to_py_err)?
        }
    };

    let surviving_ids: HashSet<String> = out.notes.iter().map(|qn| qn.note_id.clone()).collect();
    let filtered_ott: Option<OttavaMapPy> = if let Some(ref src_map) = src_ott {
        let cloned = rs_clone_note_ottava_probs(src_map, Some(&surviving_ids));
        let meta_ott = PyDict::new(py);
        let mut py_map = HashMap::with_capacity(cloned.len());
        for (k, v) in cloned {
            let tup = (v[0], v[1], v[2]);
            meta_ott.set_item(&k, tup)?;
            py_map.insert(k, tup);
        }
        copied_meta.set_item(intern!(py, "note_ottava_probs"), meta_ott)?;
        Some(py_map)
    } else {
        None
    };

    let updates: Vec<SimplifiedNoteUpdate> = out
        .source_indices
        .into_iter()
        .zip(out.notes)
        .map(|(orig_idx, qn)| {
            (
                orig_idx,
                qn.onset_quarter,
                qn.duration_quarter,
                qn.onset_beat,
                qn.duration_beat,
                qn.measure,
                qn.beat_in_measure,
                qn.voice,
            )
        })
        .collect();

    Ok((updates, copied_meta.clone().unbind(), filtered_ott))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detect_repeat_sections, m)?)?;
    m.add_function(wrap_pyfunction!(repeat_map_violates_velocity_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(build_repeat_map_payload, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_validate_mode, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_score_result, m)?)?;
    Ok(())
}

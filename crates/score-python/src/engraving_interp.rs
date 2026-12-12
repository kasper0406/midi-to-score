//! PyO3 bindings for `score-engraving::interpretation` (`dynamics`, `ottava`, `ornaments`).

use std::collections::{BTreeMap, HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};

use score_domain::events::{PedalLine, QuantizedNote};
use score_engraving::{
    clef_for_bar, clone_note_ottava_probs as rs_clone_note_ottava_probs,
    detect_rolled_chords as rs_detect_rolled_chords,
    estimate_dynamics_and_wedges as rs_estimate_dynamics_and_wedges,
    estimate_ottava_spans as rs_estimate_ottava_spans,
    interpretation::ornaments::detect_rolled_chords_with as rs_detect_rolled_chords_with,
    BeatGridContext, ClefSegment, DynamicsConfig, EngravingError, MeasureLayout, OttavaConfig,
    RolledChordConfig, DEFAULT_OTTAVA_BIAS_8VA, DEFAULT_OTTAVA_BIAS_8VB,
    DEFAULT_OTTAVA_COST_8VA, DEFAULT_OTTAVA_COST_8VB,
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

fn extract_quantized_notes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<QuantizedNote>> {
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
    let a_sub = intern!(py, "subdivision");
    let a_staff = intern!(py, "staff");
    let a_voice = intern!(py, "voice");
    let a_step = intern!(py, "step");
    let a_alter = intern!(py, "alter");
    let a_octave = intern!(py, "octave");
    let a_grace = intern!(py, "is_grace");
    let a_staccato = intern!(py, "is_staccato");
    let a_pedal = intern!(py, "under_pedal");

    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let note_id = match obj.getattr(a_id) {
            Ok(v) if !v.is_none() => v.str()?.extract::<String>()?,
            _ => String::new(),
        };
        let pitch = extract_int_coerce(&obj.getattr(a_pitch)?)?;
        let onset_sec: f64 = obj.getattr(a_on_sec)?.extract()?;
        let offset_sec: f64 = obj.getattr(a_off_sec)?.extract()?;
        let velocity = extract_int_coerce(&obj.getattr(a_vel)?)?;
        let onset_beat: f64 = obj.getattr(a_on_beat)?.extract()?;
        let duration_beat: f64 = obj.getattr(a_dur_beat)?.extract()?;
        let onset_quarter: f64 = obj.getattr(a_on_q)?.extract()?;
        let duration_quarter: f64 = obj.getattr(a_dur_q)?.extract()?;
        let measure = extract_int_coerce(&obj.getattr(a_measure)?)?;
        let beat_in_measure: f64 = obj.getattr(a_bib)?.extract()?;
        let subdivision = extract_int_coerce(&obj.getattr(a_sub)?)?;
        let staff = extract_int_coerce(&obj.getattr(a_staff)?)?;
        let voice = extract_int_coerce(&obj.getattr(a_voice)?)?;

        let step = match obj.getattr(a_step) {
            Ok(v) if v.is_instance_of::<PyString>() => v.extract::<String>()?,
            _ => String::new(),
        };
        let alter = match obj.getattr(a_alter) {
            Ok(v) if !v.is_instance_of::<PyBool>() => v.extract::<i32>().unwrap_or(999),
            _ => 999,
        };
        let octave = match obj.getattr(a_octave) {
            Ok(v) if !v.is_instance_of::<PyBool>() => v.extract::<i32>().unwrap_or(i32::MIN),
            _ => i32::MIN,
        };

        out.push(QuantizedNote {
            note_id,
            pitch,
            onset_sec,
            offset_sec,
            velocity,
            onset_beat,
            duration_beat,
            onset_quarter,
            duration_quarter,
            measure,
            beat_in_measure,
            subdivision,
            staff,
            voice,
            step,
            alter: if octave == i32::MIN { 999 } else { alter },
            octave: if octave == i32::MIN { 0 } else { octave },
            is_grace: extract_opt_bool_truthy(&obj, a_grace),
            is_staccato: extract_opt_bool_truthy(&obj, a_staccato),
            under_pedal: extract_opt_bool_truthy(&obj, a_pedal),
        });
    }
    Ok(out)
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
    let fn_beat_divs_for = intern!(py, "beat_divs_for");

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
            } else {
                extract_int_coerce(&layout.call_method1(fn_beat_divs_for, (m,))?)?
            }
        } else {
            extract_int_coerce(&layout.call_method1(fn_beat_divs_for, (m,))?)?
        };
        beat_divs.push(bd.max(1));
    }

    MeasureLayout::new(first_m, last_m, total_divs, starts, ends, beat_divs).map_err(to_py_err)
}

fn extract_blocked_boundaries(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<i32>> {
    let Some(seq) = obj else {
        return Ok(Vec::new());
    };
    if seq.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        out.push(extract_int_coerce(&item?)?);
    }
    Ok(out)
}

fn extract_clef_segments(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<BTreeMap<i32, Vec<ClefSegment>>>> {
    let Some(raw) = obj else {
        return Ok(None);
    };
    if raw.is_none() {
        return Ok(None);
    }
    let mut out = BTreeMap::new();
    for item in raw.call_method0(intern!(py, "items"))?.try_iter()? {
        let pair = item?;
        let staff = extract_int_coerce(&pair.get_item(0)?)?;
        let segs_obj = pair.get_item(1)?;
        if segs_obj.is_none() {
            continue;
        }
        let mut segs = Vec::with_capacity(segs_obj.len().unwrap_or(0));
        for seg_item in segs_obj.try_iter()? {
            let seg = seg_item?;
            let start_bar = extract_int_coerce(&seg.get_item(0)?)?;
            let end_bar = extract_int_coerce(&seg.get_item(1)?)?;
            let clef = seg.get_item(2)?.str()?.extract::<String>()?;
            segs.push(ClefSegment {
                start_bar,
                end_bar,
                clef,
            });
        }
        out.insert(staff, segs);
    }
    Ok(Some(out))
}

fn extract_ottava_probs_map(
    py: Python<'_>,
    raw_map: &Bound<'_, PyAny>,
    surviving_ids: Option<&HashSet<String>>,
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
        if let Some(keep) = surviving_ids {
            if !keep.contains(&nid_s) {
                continue;
            }
        }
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

type DynamicEventTuple = (i32, i32, i32, String);
type WedgeEventTuple = (i32, i32, i32, i32, String);
type OttavaSpanTuple = (i32, i32, i32, i32, i32, String, i32);
type RolledGroupTuple = (usize, i32, String, Vec<usize>, Vec<String>, f64, i32, f64, f64, i32);
type RolledAdjTuple = (usize, String, i32, String, usize, f64, f64, f64, f64, i32, f64, i32);

#[pyfunction]
#[pyo3(signature = (
    qnotes,
    measure_layout,
    min_dwell_bars=2,
    switch_cost=2.4,
    subito_cost=2.8,
    blocked_boundary_divs=None,
))]
fn estimate_dynamics_and_wedges(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
    measure_layout: &Bound<'_, PyAny>,
    min_dwell_bars: i32,
    switch_cost: f64,
    subito_cost: f64,
    blocked_boundary_divs: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<DynamicEventTuple>, Vec<WedgeEventTuple>)> {
    let first_m = extract_int_coerce(&measure_layout.getattr(intern!(py, "first_measure"))?)?;
    let last_m = extract_int_coerce(&measure_layout.getattr(intern!(py, "last_measure"))?)?;
    if qnotes.len().ok() == Some(0) || last_m < first_m {
        return Ok((Vec::new(), Vec::new()));
    }
    let notes_vec = extract_quantized_notes(py, qnotes)?;
    if notes_vec.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let layout = extract_measure_layout(py, measure_layout)?;
    let blocked = extract_blocked_boundaries(blocked_boundary_divs)?;
    let cfg = DynamicsConfig {
        min_dwell_bars: min_dwell_bars.max(1) as usize,
        switch_cost,
        subito_cost,
    };
    let (dyns, wedges) = py.allow_threads(|| {
        rs_estimate_dynamics_and_wedges(&notes_vec, &layout, &cfg, Some(&blocked))
    });
    Ok((
        dyns.into_iter()
            .map(|d| (d.measure, d.onset_div, d.staff, d.marking))
            .collect(),
        wedges
            .into_iter()
            .map(|w| (w.start_measure, w.start_div, w.end_measure, w.end_div, w.kind))
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (raw_map, surviving_ids=None))]
fn ottava_clone_note_probs(
    py: Python<'_>,
    raw_map: &Bound<'_, PyAny>,
    surviving_ids: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<HashMap<String, (f64, f64, f64)>>> {
    let keep_ids = match surviving_ids {
        Some(seq) if !seq.is_none() => {
            let mut set = HashSet::with_capacity(seq.len().unwrap_or(0));
            for item in seq.try_iter()? {
                set.insert(item?.str()?.extract::<String>()?);
            }
            Some(set)
        }
        _ => None,
    };
    let Some(parsed) = extract_ottava_probs_map(py, raw_map, keep_ids.as_ref())? else {
        return Ok(None);
    };
    let cloned = rs_clone_note_ottava_probs(&parsed, keep_ids.as_ref());
    Ok(Some(
        cloned
            .into_iter()
            .map(|(k, v)| (k, (v[0], v[1], v[2])))
            .collect(),
    ))
}

#[pyfunction]
fn ottava_resolve_note_probs(
    py: Python<'_>,
    result: &Bound<'_, PyAny>,
) -> PyResult<Option<HashMap<String, (f64, f64, f64)>>> {
    let mapping_abc = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Mapping"))?;
    if let Ok(primary) = result.getattr(intern!(py, "note_ottava_probs")) {
        if primary.is_instance(&mapping_abc)? && primary.len().unwrap_or(0) > 0 {
            return ottava_clone_note_probs(py, &primary, None);
        }
    }
    if let Ok(meta) = result.getattr(intern!(py, "metadata")) {
        if meta.is_instance(&mapping_abc)? {
            if let Ok(meta_ott) = meta.get_item("note_ottava_probs") {
                if meta_ott.is_instance(&mapping_abc)? && meta_ott.len().unwrap_or(0) > 0 {
                    return ottava_clone_note_probs(py, &meta_ott, None);
                }
            }
        }
    }
    Ok(None)
}

#[pyfunction]
#[pyo3(signature = (bar_0based, default_clef, clef_segs=None))]
fn ottava_clef_for_bar(
    bar_0based: i32,
    default_clef: &str,
    clef_segs: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    let Some(raw) = clef_segs else {
        return Ok(default_clef.to_string());
    };
    if raw.is_none() {
        return Ok(default_clef.to_string());
    }
    let mut parsed = Vec::with_capacity(raw.len().unwrap_or(0));
    for item in raw.try_iter()? {
        let seg = item?;
        parsed.push(ClefSegment {
            start_bar: extract_int_coerce(&seg.get_item(0)?)?,
            end_bar: extract_int_coerce(&seg.get_item(1)?)?,
            clef: seg.get_item(2)?.str()?.extract::<String>()?,
        });
    }
    Ok(clef_for_bar(bar_0based, default_clef, Some(&parsed)))
}

#[pyfunction]
fn engraving_span_beats(
    py: Python<'_>,
    a: i32,
    b: i32,
    measure_layout: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    if b <= a {
        return Ok(0.0);
    }
    let layout = extract_measure_layout(py, measure_layout)?;
    Ok(layout.span_beats(a, b))
}

#[pyfunction]
#[pyo3(signature = (
    qnotes,
    clef_segments,
    measure_layout,
    blocked_boundary_divs=None,
    min_notes=4,
    min_quarters=1.5,
    treble_min_pitch=72,
    treble_high_median=86,
    treble_high_peak=88,
    bass_max_pitch=48,
    bass_low_median=31,
    bass_low_trough=31,
    switch_cost=4.0,
    note_ottava_probs=None,
    neural_weight=None,
    neural_weight_8va=None,
    neural_weight_8vb=None,
    cost_8va=DEFAULT_OTTAVA_COST_8VA,
    cost_8vb=DEFAULT_OTTAVA_COST_8VB,
    bias_8va=DEFAULT_OTTAVA_BIAS_8VA,
    bias_8vb=DEFAULT_OTTAVA_BIAS_8VB,
))]
#[allow(clippy::too_many_arguments)]
fn estimate_ottava_spans(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
    clef_segments: Option<&Bound<'_, PyAny>>,
    measure_layout: &Bound<'_, PyAny>,
    blocked_boundary_divs: Option<&Bound<'_, PyAny>>,
    min_notes: i32,
    min_quarters: f64,
    treble_min_pitch: i32,
    treble_high_median: i32,
    treble_high_peak: i32,
    bass_max_pitch: i32,
    bass_low_median: i32,
    bass_low_trough: i32,
    switch_cost: f64,
    note_ottava_probs: Option<&Bound<'_, PyAny>>,
    neural_weight: Option<f64>,
    neural_weight_8va: Option<f64>,
    neural_weight_8vb: Option<f64>,
    cost_8va: f64,
    cost_8vb: f64,
    bias_8va: f64,
    bias_8vb: f64,
) -> PyResult<Vec<OttavaSpanTuple>> {
    let first_m = extract_int_coerce(&measure_layout.getattr(intern!(py, "first_measure"))?)?;
    let last_m = extract_int_coerce(&measure_layout.getattr(intern!(py, "last_measure"))?)?;
    if qnotes.len().ok() == Some(0) || last_m < first_m {
        return Ok(Vec::new());
    }
    let notes_vec = extract_quantized_notes(py, qnotes)?;
    if notes_vec.is_empty() {
        return Ok(Vec::new());
    }
    let layout = extract_measure_layout(py, measure_layout)?;
    let clefs = extract_clef_segments(py, clef_segments)?;
    let blocked = extract_blocked_boundaries(blocked_boundary_divs)?;

    let eff_w_8va = neural_weight_8va
        .or(neural_weight)
        .unwrap_or(score_engraving::DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA);
    let eff_w_8vb = neural_weight_8vb
        .or(neural_weight)
        .unwrap_or(score_engraving::DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB);
    let probs_map = if eff_w_8va != 0.0 || eff_w_8vb != 0.0 {
        match note_ottava_probs {
            Some(raw) => extract_ottava_probs_map(py, raw, None)?,
            None => None,
        }
    } else {
        None
    };

    let cfg = OttavaConfig {
        min_notes: min_notes.max(0) as usize,
        min_quarters,
        treble_min_pitch,
        treble_high_median,
        treble_high_peak,
        bass_max_pitch,
        bass_low_median,
        bass_low_trough,
        switch_cost,
        neural_weight,
        neural_weight_8va,
        neural_weight_8vb,
        cost_8va,
        cost_8vb,
        bias_8va,
        bias_8vb,
    };

    let spans = py.allow_threads(|| {
        rs_estimate_ottava_spans(
            &notes_vec,
            clefs.as_ref(),
            &layout,
            Some(&blocked),
            probs_map.as_ref(),
            &cfg,
        )
    });
    Ok(spans
        .into_iter()
        .map(|sp| {
            (
                sp.staff,
                sp.start_measure,
                sp.start_div,
                sp.end_measure,
                sp.end_div,
                sp.shift_type,
                sp.size,
            )
        })
        .collect())
}

fn extract_pedal_lines(py: Python<'_>, seq: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PedalLine>> {
    let Some(raw) = seq else {
        return Ok(Vec::new());
    };
    if raw.is_none() {
        return Ok(Vec::new());
    }
    let a_on_b = intern!(py, "onset_beat");
    let a_off_b = intern!(py, "offset_beat");
    let a_on_q = intern!(py, "onset_quarter");
    let a_off_q = intern!(py, "offset_quarter");
    let mut out = Vec::with_capacity(raw.len().unwrap_or(0));
    for item in raw.try_iter()? {
        let obj = item?;
        out.push(PedalLine {
            onset_beat: obj.getattr(a_on_b)?.extract()?,
            offset_beat: obj.getattr(a_off_b)?.extract()?,
            onset_quarter: obj.getattr(a_on_q)?.extract()?,
            offset_quarter: obj.getattr(a_off_q)?.extract()?,
        });
    }
    Ok(out)
}

fn extract_beat_grid_context(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<BeatGridContext>, bool)> {
    let Some(bg) = obj else {
        return Ok((None, false));
    };
    if bg.is_none() {
        return Ok((None, false));
    }
    let beats_sec = match bg.getattr(intern!(py, "beats_sec")) {
        Ok(raw_b) if !raw_b.is_none() => {
            let mut vec = Vec::with_capacity(raw_b.len().unwrap_or(0));
            for item in raw_b.try_iter()? {
                vec.push(item?.extract::<f64>()?);
            }
            if !vec.is_empty() {
                Some(vec)
            } else {
                None
            }
        }
        _ => None,
    };
    let downbeats_sec = match bg.getattr(intern!(py, "downbeats_sec")) {
        Ok(raw_db) if !raw_db.is_none() => {
            let mut vec = Vec::with_capacity(raw_db.len().unwrap_or(0));
            for item in raw_db.try_iter()? {
                vec.push(item?.extract::<f64>()?);
            }
            Some(vec)
        }
        _ => None,
    };
    let tempo_bpm_median = match bg.getattr(intern!(py, "tempo_bpm_median")) {
        Ok(raw_bpm) if !raw_bpm.is_none() => Some(raw_bpm.extract::<f64>()?),
        _ => None,
    };
    let beat_to_sec_attr = bg.getattr(intern!(py, "beat_to_sec")).ok();
    let has_beat_to_sec = beat_to_sec_attr.as_ref().is_some_and(|f| f.is_callable());
    let is_custom_beat_to_sec = if has_beat_to_sec {
        let std_cls = py
            .import(intern!(py, "scorer.types"))?
            .getattr(intern!(py, "BeatGrid"))?;
        !bg.get_type().is(&std_cls)
    } else {
        false
    };

    Ok((
        Some(BeatGridContext {
            beats_sec,
            downbeats_sec,
            tempo_bpm_median,
            has_beat_to_sec,
        }),
        is_custom_beat_to_sec,
    ))
}

fn extract_measure_map(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(i32, f64)>> {
    let Some(raw) = obj else {
        return Ok(Vec::new());
    };
    if raw.is_none() {
        return Ok(Vec::new());
    }
    let k_meas = intern!(py, "measure");
    let k_start = intern!(py, "start_sec");
    let mut out = Vec::new();
    for item in raw.try_iter()? {
        let row = item?;
        if let Ok(start_obj) = row.get_item(k_start) {
            let m = match row.get_item(k_meas) {
                Ok(m_obj) => extract_int_coerce(&m_obj)?,
                Err(_) => -999,
            };
            out.push((m, start_obj.extract::<f64>()?));
        }
    }
    Ok(out)
}

fn extract_rolled_config(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<RolledChordConfig> {
    let Some(cfg) = obj else {
        return Ok(RolledChordConfig::default());
    };
    if cfg.is_none() {
        return Ok(RolledChordConfig::default());
    }
    Ok(RolledChordConfig {
        min_notes: extract_int_coerce(&cfg.getattr(intern!(py, "min_notes"))?)?.max(0) as usize,
        min_step_sec: cfg.getattr(intern!(py, "min_step_sec"))?.extract()?,
        max_step_sec: cfg.getattr(intern!(py, "max_step_sec"))?.extract()?,
        max_span_sec: cfg.getattr(intern!(py, "max_span_sec"))?.extract()?,
        max_ibi_fraction: cfg.getattr(intern!(py, "max_ibi_fraction"))?.extract()?,
        min_pitch_span: extract_int_coerce(&cfg.getattr(intern!(py, "min_pitch_span"))?)?,
        min_max_interval: extract_int_coerce(&cfg.getattr(intern!(py, "min_max_interval"))?)?,
        max_bar_anticipation_sec: cfg
            .getattr(intern!(py, "max_bar_anticipation_sec"))?
            .extract()?,
        max_onset_quarter_spread: cfg
            .getattr(intern!(py, "max_onset_quarter_spread"))?
            .extract()?,
        overlap_tol_sec: cfg.getattr(intern!(py, "overlap_tol_sec"))?.extract()?,
        pedal_overlap_tol_sec: cfg.getattr(intern!(py, "pedal_overlap_tol_sec"))?.extract()?,
        min_hold_past_last_sec: cfg
            .getattr(intern!(py, "min_hold_past_last_sec"))?
            .extract()?,
        min_median_hold_past_last_sec: cfg
            .getattr(intern!(py, "min_median_hold_past_last_sec"))?
            .extract()?,
    })
}

#[pyfunction]
#[pyo3(signature = (qnotes, beat_grid=None, pedal_lines=None, measure_map=None, config=None))]
fn detect_rolled_chords(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
    beat_grid: Option<&Bound<'_, PyAny>>,
    pedal_lines: Option<&Bound<'_, PyAny>>,
    measure_map: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<RolledGroupTuple>, Vec<RolledAdjTuple>)> {
    if qnotes.len().ok() == Some(0) {
        return Ok((Vec::new(), Vec::new()));
    }
    let notes_vec = extract_quantized_notes(py, qnotes)?;
    if notes_vec.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (bg_ctx, is_custom_beat_to_sec) = extract_beat_grid_context(py, beat_grid)?;
    let peds = extract_pedal_lines(py, pedal_lines)?;
    let mmap = extract_measure_map(py, measure_map)?;
    let cfg = extract_rolled_config(py, config)?;

    let res = if is_custom_beat_to_sec {
        let bg_obj = beat_grid.ok_or_else(|| PyValueError::new_err("missing beat_grid"))?;
        let cb_fn = bg_obj.getattr(intern!(py, "beat_to_sec"))?;
        let mut cb_err: Option<PyErr> = None;
        let out = rs_detect_rolled_chords_with(
            &notes_vec,
            bg_ctx.as_ref(),
            &peds,
            &mmap,
            &cfg,
            Some(|target_beat: f64| -> Option<f64> {
                if cb_err.is_some() {
                    return None;
                }
                match cb_fn.call1((target_beat,)).and_then(|v| coerce_py_float(py, &v)) {
                    Ok(sec) => Some(sec),
                    Err(e) => {
                        cb_err = Some(e);
                        None
                    }
                }
            }),
        );
        if let Some(e) = cb_err {
            return Err(e);
        }
        out
    } else {
        py.allow_threads(|| {
            rs_detect_rolled_chords(&notes_vec, bg_ctx.as_ref(), &peds, &mmap, &cfg)
        })
    };

    let groups = res
        .groups
        .into_iter()
        .map(|g| {
            (
                g.group_id,
                g.staff,
                g.direction,
                g.note_indices,
                g.note_ids,
                g.anchor_onset_quarter,
                g.anchor_measure,
                g.anchor_beat_in_measure,
                g.span_sec,
                g.pitch_span,
            )
        })
        .collect();
    let adjustments = res
        .adjustments
        .into_values()
        .map(|a| {
            (
                a.note_index,
                a.note_id,
                a.staff,
                a.direction,
                a.group_id,
                a.anchor_onset_quarter,
                a.anchor_duration_quarter,
                a.anchor_onset_beat,
                a.anchor_duration_beat,
                a.anchor_measure,
                a.anchor_beat_in_measure,
                a.anchor_subdivision,
            )
        })
        .collect();
    Ok((groups, adjustments))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(estimate_dynamics_and_wedges, m)?)?;
    m.add_function(wrap_pyfunction!(ottava_clone_note_probs, m)?)?;
    m.add_function(wrap_pyfunction!(ottava_resolve_note_probs, m)?)?;
    m.add_function(wrap_pyfunction!(ottava_clef_for_bar, m)?)?;
    m.add_function(wrap_pyfunction!(engraving_span_beats, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_ottava_spans, m)?)?;
    m.add_function(wrap_pyfunction!(detect_rolled_chords, m)?)?;
    Ok(())
}

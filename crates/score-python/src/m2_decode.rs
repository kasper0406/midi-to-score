//! PyO3 bindings for `score-decode` (Model 2 structured Pass 1/2 decoders and parsimony).

use std::collections::BTreeMap;

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use score_decode::{
    assign_voices_structured, build_partition_meta, compute_duration_candidates,
    compute_next_group_gaps, decode_durations_and_voices_coupled,
    decode_durations_and_voices_coupled_with, decode_durations_structured,
    decode_onsets_structured, decode_pitch_spelling_neural, decode_staves_viterbi,
    extract_note_grid_inputs_for_decode, generate_static_chord_partitions, onset_mode_tables,
    plan_parsimony_windows, prepare_voice_edge_tables, refine_durations_by_voice_lane,
    resolve_negative_lead_effective_grid, score_grid_parsimony_with_pass1,
    score_pass1_parsimony_from_windows, seq_mean_f64, softmax_masked_rows,
    unpack_voice_logits_to_lag_probs, valid_spelling_mask, BeatMode, ChordPartition,
    CoupledDecodeConfig, DurationCandidates, DurationCandidatesConfig, LaneRefinementConfig,
    OnsetDecodeConfig, VoiceAssignConfig, VoiceEdgeTables, VoiceNoteInput, NUM_VALID_DURATIONS,
};
use score_domain::events::{NoteEvent, QuantizedNote};
use score_domain::grid::BeatGridV2;
use score_domain::metre::MetreSegment;
use score_domain::vocabulary::{
    DURATION_QUARTERS_VOCAB, M2_PASS1_DIM, M2_WINDOW_NOTES, NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES, NUM_SPELLING_STEPS,
};

use crate::{extract_f64_1d, extract_pedals, to_py_err, NativeBeatGrid};

fn vec_to_pyarray2_f64<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec_to_pyarray2_f32<'py>(
    py: Python<'py>,
    data: Vec<f32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec_to_pyarray2_i32<'py>(
    py: Python<'py>,
    data: Vec<i32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn extract_notes_tolerant(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<NoteEvent>> {
    let a_on = intern!(py, "onset_sec");
    let a_off = intern!(py, "offset_sec");
    let a_pitch = intern!(py, "pitch");
    let a_vel = intern!(py, "velocity");
    let a_id = intern!(py, "note_id");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(tup) = obj.extract::<(f64, f64, i32, i32, String)>() {
            out.push(NoteEvent {
                onset_sec: tup.0,
                offset_sec: tup.1,
                pitch: tup.2,
                velocity: tup.3,
                note_id: tup.4,
            });
        } else {
            let onset_sec: f64 = obj.getattr(a_on)?.extract()?;
            let offset_sec: f64 = match obj.getattr(a_off) {
                Ok(v) if !v.is_none() => v.extract()?,
                _ => onset_sec,
            };
            let pitch: i32 = match obj.getattr(a_pitch) {
                Ok(v) if !v.is_none() => v.extract()?,
                _ => 60,
            };
            let velocity: i32 = match obj.getattr(a_vel) {
                Ok(v) if !v.is_none() => v.extract()?,
                _ => 64,
            };
            let note_id: String = match obj.getattr(a_id) {
                Ok(v) if !v.is_none() => v.extract()?,
                _ => String::new(),
            };
            out.push(NoteEvent {
                onset_sec,
                offset_sec,
                pitch,
                velocity,
                note_id,
            });
        }
    }
    Ok(out)
}

fn extract_grid(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<BeatGridV2> {
    if let Ok(nbg) = obj.extract::<PyRef<'_, NativeBeatGrid>>() {
        return Ok(nbg.inner.clone());
    }
    if obj.hasattr(intern!(py, "_ensure_native"))? {
        let nat = obj.call_method0(intern!(py, "_ensure_native"))?;
        let nbg = nat.extract::<PyRef<'_, NativeBeatGrid>>()?;
        let mut inner = nbg.inner.clone();
        if let Ok(dbg_obj) = obj.getattr(intern!(py, "debug")) {
            if let Ok(dbg_dict) = dbg_obj.downcast::<PyDict>() {
                for (k_any, v_any) in dbg_dict.iter() {
                    if let (Ok(k), Ok(v)) = (k_any.extract::<String>(), v_any.extract::<f64>()) {
                        inner.debug.insert(k, v);
                    }
                }
            }
        }
        return Ok(inner);
    }
    let beats_sec: Vec<f64> = obj.getattr("beats_sec")?.extract()?;
    let downbeat_indices: Vec<usize> = obj.getattr("downbeat_indices")?.extract()?;
    let pickup_beats: usize = obj.getattr("pickup_beats")?.extract()?;
    let tempo_bpm_median: f64 = obj.getattr("tempo_bpm_median")?.extract()?;
    let beat_confidences: Vec<f64> = obj.getattr("beat_confidences")?.extract()?;
    let locks_obj = obj.getattr("locks")?;
    let parsed_locks = crate::parse_locks(py, &locks_obj)?;
    let segs_obj = obj.getattr("metre_segments")?;
    let mut segs = Vec::new();
    for s_item in segs_obj.try_iter()? {
        let s = s_item?;
        segs.push(MetreSegment {
            start_bar: s.getattr("start_bar")?.extract()?,
            end_bar: s.getattr("end_bar")?.extract()?,
            pulse_grouping_id: s.getattr("pulse_grouping_id")?.extract()?,
            written_ts_id: s.getattr("written_ts_id")?.extract()?,
            quarters_per_beat: s.getattr("quarters_per_beat")?.extract()?,
            runner_up_ts_id: s.getattr("runner_up_ts_id")?.extract()?,
            ts_margin: s.getattr("ts_margin")?.extract()?,
        });
    }
    Ok(BeatGridV2::new(
        beats_sec,
        downbeat_indices,
        segs,
        pickup_beats,
        tempo_bpm_median,
        beat_confidences,
        parsed_locks,
        BTreeMap::new(),
    ))
}

fn extract_f64_2d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(Vec<f64>, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = arr.shape();
        return Ok((arr.as_array().iter().copied().collect(), sh[0], sh[1]));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let sh = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&v| v as f64).collect(),
            sh[0],
            sh[1],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let sh = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&v| v as f64).collect(),
            sh[0],
            sh[1],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let sh = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&v| v as f64).collect(),
            sh[0],
            sh[1],
        ));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 2D numeric array"
    )))
}

fn extract_f32_2d_opt(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<(Vec<f32>, usize, usize)>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let sh = arr.shape();
        return Ok(Some((arr.as_array().iter().copied().collect(), sh[0], sh[1])));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = arr.shape();
        return Ok(Some((
            arr.as_array().iter().map(|&v| v as f32).collect(),
            sh[0],
            sh[1],
        )));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 2D float array"
    )))
}

fn extract_f64_2d_opt(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<(Vec<f64>, usize, usize)>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_f64_2d(obj, name)?))
}

fn extract_i64_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i64).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<i64>>() {
        return Ok(seq);
    }
    if let Ok(seq) = obj.extract::<Vec<i32>>() {
        return Ok(seq.into_iter().map(|v| v as i64).collect());
    }
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D integer sequence")))?
    {
        out.push(item?.extract::<i64>()?);
    }
    Ok(out)
}

fn extract_i32_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i32).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<i32>>() {
        return Ok(seq);
    }
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D integer sequence")))?
    {
        out.push(item?.extract::<i32>()?);
    }
    Ok(out)
}

fn extract_bool_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(seq) = obj.extract::<Vec<bool>>() {
        return Ok(seq);
    }
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj
        .try_iter()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D boolean sequence")))?
    {
        out.push(item?.is_truthy()?);
    }
    Ok(out)
}

type SegTuple = (i32, i32, usize, usize, f64, Option<usize>, f64);

fn grid_to_py_raw<'py>(py: Python<'py>, grid: &BeatGridV2) -> PyResult<PyObject> {
    let debug_dict = PyDict::new(py);
    for (k, &v) in &grid.debug {
        debug_dict.set_item(k, v)?;
    }
    let segs: Vec<SegTuple> = grid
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
    let mut locks_py: Vec<(&'static str, f64, Option<f64>, PyObject)> =
        Vec::with_capacity(grid.locks.len());
    for lk in &grid.locks {
        locks_py.push((
            lk.kind.as_str(),
            lk.time_sec,
            lk.end_time_sec,
            crate::lock_value_to_py(py, lk.value)?,
        ));
    }
    let tup = (
        grid.beats_sec.clone(),
        grid.downbeat_indices.clone(),
        segs,
        grid.pickup_beats,
        grid.tempo_bpm_median,
        grid.beat_confidences.clone(),
        locks_py,
        debug_dict,
    );
    Ok(tup.into_pyobject(py)?.into_any().unbind())
}

fn extract_voice_note_inputs(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
) -> PyResult<(Vec<VoiceNoteInput>, Vec<i32>)> {
    let a_pitch = intern!(py, "pitch");
    let a_staff = intern!(py, "staff");
    let a_oq = intern!(py, "onset_quarter");
    let a_dq = intern!(py, "duration_quarter");
    let a_gr = intern!(py, "is_grace");
    let a_vo = intern!(py, "voice");
    let cap = qnotes.len().unwrap_or(0);
    let mut out = Vec::with_capacity(cap);
    let mut voices = Vec::with_capacity(cap);
    for item in qnotes.try_iter()? {
        let obj = item?;
        out.push(VoiceNoteInput {
            pitch: obj.getattr(a_pitch)?.extract()?,
            staff: obj.getattr(a_staff)?.extract()?,
            onset_quarter: obj.getattr(a_oq)?.extract()?,
            duration_quarter: obj.getattr(a_dq)?.extract()?,
            is_grace: obj
                .getattr(a_gr)
                .ok()
                .and_then(|v| v.is_truthy().ok())
                .unwrap_or(false),
        });
        let v = obj
            .getattr(a_vo)
            .ok()
            .and_then(|vo| vo.extract::<i32>().ok())
            .unwrap_or(1);
        voices.push(v);
    }
    Ok((out, voices))
}

fn extract_quantized_notes_for_coupled(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
) -> PyResult<Vec<QuantizedNote>> {
    let a_id = intern!(py, "note_id");
    let a_pitch = intern!(py, "pitch");
    let a_on_s = intern!(py, "onset_sec");
    let a_off_s = intern!(py, "offset_sec");
    let a_vel = intern!(py, "velocity");
    let a_ob = intern!(py, "onset_beat");
    let a_db = intern!(py, "duration_beat");
    let a_oq = intern!(py, "onset_quarter");
    let a_dq = intern!(py, "duration_quarter");
    let a_m = intern!(py, "measure");
    let a_bib = intern!(py, "beat_in_measure");
    let a_sub = intern!(py, "subdivision");
    let a_st = intern!(py, "staff");
    let a_vo = intern!(py, "voice");
    let a_gr = intern!(py, "is_grace");

    let mut out = Vec::with_capacity(qnotes.len().unwrap_or(0));
    for item in qnotes.try_iter()? {
        let obj = item?;
        let note_id: String = obj
            .getattr(a_id)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or_default();
        let onset_sec: f64 = obj
            .getattr(a_on_s)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(0.0);
        let offset_sec: f64 = obj
            .getattr(a_off_s)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(onset_sec);
        let velocity: i32 = obj
            .getattr(a_vel)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(64);
        let onset_beat: f64 = obj
            .getattr(a_ob)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(0.0);
        let duration_beat: f64 = obj
            .getattr(a_db)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(1.0);
        let onset_quarter: f64 = obj.getattr(a_oq)?.extract()?;
        let duration_quarter: f64 = obj.getattr(a_dq)?.extract()?;
        let measure: i32 = obj
            .getattr(a_m)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(1);
        let beat_in_measure: f64 = obj
            .getattr(a_bib)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(0.0);
        let subdivision: i32 = obj
            .getattr(a_sub)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(4);
        let staff: i32 = obj.getattr(a_st)?.extract()?;
        let voice: i32 = obj
            .getattr(a_vo)
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or(1);
        let is_grace: bool = obj
            .getattr(a_gr)
            .ok()
            .and_then(|v| v.is_truthy().ok())
            .unwrap_or(false);

        out.push(QuantizedNote {
            note_id,
            pitch: obj.getattr(a_pitch)?.extract()?,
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
            step: String::new(),
            alter: 0,
            octave: 4,
            is_grace,
            is_staccato: false,
            under_pedal: false,
        });
    }
    Ok(out)
}

fn extract_edge_pairs(
    edge_sum: Option<&Bound<'_, PyDict>>,
    edge_w: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Vec<(usize, usize, f64, f64)>>> {
    let (Some(es), Some(ew)) = (edge_sum, edge_w) else {
        return Ok(None);
    };
    let mut pairs = Vec::with_capacity(ew.len());
    for (k, w_val) in ew.iter() {
        let w: f64 = w_val.extract()?;
        if w <= 0.0 {
            continue;
        }
        let (gi_s, gj_s): (isize, isize) = k.extract()?;
        if gi_s < 0 || gj_s < 0 {
            continue;
        }
        if let Some(es_val) = es.get_item(k)? {
            let es_f: f64 = es_val.extract()?;
            pairs.push((gi_s as usize, gj_s as usize, es_f, w));
        }
    }
    Ok(Some(pairs))
}

fn extract_precomputed_voice_tables(
    py: Python<'_>,
    pre: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<VoiceEdgeTables> {
    let tup = pre.downcast::<PyTuple>()?;
    if tup.len() != 6 {
        return Err(PyValueError::new_err(
            "_precomputed_voice_tables must be a 6-tuple",
        ));
    }
    let vp_rows_obj = tup.get_item(0)?;
    let vp_mv_obj = tup.get_item(1)?;
    let lb: usize = tup.get_item(2)?.extract()?;
    let nv_lps: Vec<f64> = tup.get_item(3)?.extract()?;
    let cm_lps: Vec<f64> = tup.get_item(4)?.extract()?;
    let cm_probs: Vec<f64> = tup.get_item(5)?.extract()?;
    if nv_lps.len() < n || cm_lps.len() < n || cm_probs.len() < n {
        return Err(PyValueError::new_err(format!(
            "precomputed voice specials lengths ({}, {}, {}) < n ({n})",
            nv_lps.len(),
            cm_lps.len(),
            cm_probs.len()
        )));
    }

    let vp_flat = if !vp_rows_obj.is_none() {
        let rows: Vec<Vec<f64>> = vp_rows_obj.extract()?;
        if rows.len() != n {
            return Err(PyValueError::new_err(format!(
                "precomputed vp_rows len ({}) != n ({n})",
                rows.len()
            )));
        }
        let mut flat = Vec::with_capacity(n * lb);
        for (ri, row) in rows.into_iter().enumerate() {
            if row.len() != lb {
                return Err(PyValueError::new_err(format!(
                    "precomputed vp_rows[{ri}] len ({}) != lb ({lb})",
                    row.len()
                )));
            }
            for v in row {
                flat.push(v as f32);
            }
        }
        Some(flat)
    } else if !vp_mv_obj.is_none() {
        let np = py.import(intern!(py, "numpy"))?;
        let arr_obj = np.call_method1(intern!(py, "asarray"), (vp_mv_obj,))?;
        let (buf, r, c) = extract_f32_2d_opt(Some(&arr_obj), "vp_mv")?.unwrap();
        if r != n || c != lb {
            return Err(PyValueError::new_err(format!(
                "precomputed vp_mv shape ({r}, {c}) != ({n}, {lb})"
            )));
        }
        Some(buf)
    } else {
        None
    };

    Ok(VoiceEdgeTables {
        n,
        lb,
        vp_flat,
        edge_probs: None,
        nv_lps,
        cm_lps,
        cm_probs,
    })
}

fn duration_candidates_to_pydict<'py>(
    py: Python<'py>,
    c: DurationCandidates,
) -> PyResult<Bound<'py, PyDict>> {
    let n = c.n_notes;
    let k = c.top_k;
    let out = PyDict::new(py);
    out.set_item(
        "base_scores",
        vec_to_pyarray2_f64(py, c.base_scores, n, NUM_VALID_DURATIONS)?,
    )?;
    out.set_item(
        "raw_dur_probs",
        vec_to_pyarray2_f64(py, c.raw_dur_probs, n, NUM_VALID_DURATIONS)?,
    )?;
    out.set_item(
        "dur_probs",
        vec_to_pyarray2_f64(py, c.dur_probs, n, NUM_VALID_DURATIONS)?,
    )?;
    out.set_item("top_k_classes", vec_to_pyarray2_i32(py, c.top_k_classes, n, k)?)?;
    out.set_item("top_k_durs", vec_to_pyarray2_f64(py, c.top_k_durs, n, k)?)?;
    out.set_item("top_k_scores", vec_to_pyarray2_f64(py, c.top_k_scores, n, k)?)?;
    out.set_item("is_grace_out", PyArray1::from_vec(py, c.is_grace_out))?;
    out.set_item(
        "eff_sound_dur_sec",
        PyArray1::from_vec(py, c.eff_sound_dur_sec),
    )?;
    out.set_item(
        "eff_sound_dur_q",
        PyArray1::from_vec(py, c.eff_sound_dur_q),
    )?;
    out.set_item("onset_q", PyArray1::from_vec(py, c.onset_q))?;
    out.set_item("ob_key", PyArray1::from_vec(py, c.ob_key))?;
    out.set_item("bar_rem_q", PyArray1::from_vec(py, c.bar_rem_q))?;
    out.set_item("under_pedal", PyArray1::from_vec(py, c.under_pedal))?;
    out.set_item("on_sec", PyArray1::from_vec(py, c.on_sec))?;
    Ok(out)
}

fn pydict_to_duration_candidates(d: &Bound<'_, PyDict>) -> PyResult<DurationCandidates> {
    let req = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("cand_info missing key {key:?}")))
    };

    let (base_scores, n, bs_cols) = extract_f64_2d(&req("base_scores")?, "base_scores")?;
    if bs_cols != NUM_VALID_DURATIONS {
        return Err(PyValueError::new_err(format!(
            "base_scores expected {NUM_VALID_DURATIONS} cols, got {bs_cols}"
        )));
    }
    let is_grace_out = extract_bool_1d(&req("is_grace_out")?, "is_grace_out")?;
    let eff_sound_dur_sec = extract_f64_1d(&req("eff_sound_dur_sec")?, "eff_sound_dur_sec")?;
    let onset_q = extract_f64_1d(&req("onset_q")?, "onset_q")?;
    let ob_key = extract_i64_1d(&req("ob_key")?, "ob_key")?;
    let bar_rem_q = extract_f64_1d(&req("bar_rem_q")?, "bar_rem_q")?;
    let under_pedal = extract_bool_1d(&req("under_pedal")?, "under_pedal")?;
    let on_sec = extract_f64_1d(&req("on_sec")?, "on_sec")?;

    let tk_obj = req("top_k_classes")?;
    let (top_k_classes, tk_n, top_k) = if let Ok(arr) = tk_obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let sh = arr.shape();
        (arr.as_array().iter().copied().collect(), sh[0], sh[1])
    } else if let Ok(arr) = tk_obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let sh = arr.shape();
        (
            arr.as_array().iter().map(|&v| v as i32).collect(),
            sh[0],
            sh[1],
        )
    } else {
        return Err(PyValueError::new_err("top_k_classes must be a 2D int array"));
    };
    if tk_n != n {
        return Err(PyValueError::new_err(format!(
            "top_k_classes rows ({tk_n}) != base_scores rows ({n})"
        )));
    }

    let dur_probs = match d.get_item("dur_probs")? {
        Some(obj) if !obj.is_none() => {
            let (dp, r, c) = extract_f64_2d(&obj, "dur_probs")?;
            if r != n || c != NUM_VALID_DURATIONS {
                return Err(PyValueError::new_err(format!(
                    "dur_probs shape ({r}, {c}) != ({n}, {NUM_VALID_DURATIONS})"
                )));
            }
            dp
        }
        _ => softmax_masked_rows(&base_scores, n, NUM_VALID_DURATIONS, &is_grace_out)
            .map_err(to_py_err)?,
    };

    let eff_sound_dur_q = match d.get_item("eff_sound_dur_q")? {
        Some(obj) if !obj.is_none() => extract_f64_1d(&obj, "eff_sound_dur_q")?,
        _ => Vec::new(),
    };

    Ok(DurationCandidates {
        n_notes: n,
        top_k,
        base_scores,
        raw_dur_probs: Vec::new(),
        dur_probs,
        top_k_classes,
        top_k_durs: Vec::new(),
        top_k_scores: Vec::new(),
        is_grace_out,
        eff_sound_dur_sec,
        eff_sound_dur_q,
        onset_q,
        ob_key,
        bar_rem_q,
        under_pedal,
        on_sec,
    })
}

// ---------------------------------------------------------------------------
// Exposed PyO3 Functions
// ---------------------------------------------------------------------------
type OnsetTablesPyTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
);

#[pyfunction]
fn m2_onset_mode_tables<'py>(py: Python<'py>) -> OnsetTablesPyTuple<'py> {
    let t = onset_mode_tables();
    (
        PyArray1::from_vec(py, t.binary_pen.to_vec()),
        PyArray1::from_vec(py, t.ternary_pen.to_vec()),
        PyArray1::from_vec(py, t.extreme_mask.to_vec()),
    )
}

#[pyfunction]
fn m2_valid_spelling_mask<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let m = valid_spelling_mask();
    let flat: Vec<bool> = m.iter().flat_map(|row| row.iter().copied()).collect();
    PyArray1::from_vec(py, flat)
        .reshape((12, NUM_SPELLING_STEPS))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn m2_seq_mean_f64(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<f64> {
    let vals = extract_f64_1d(values, "values")?;
    if vals.is_empty() {
        return Err(PyValueError::new_err("values must be non-empty"));
    }
    Ok(py.allow_threads(|| seq_mean_f64(&vals)))
}

#[pyfunction]
fn m2_softmax_masked_rows<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    grace_mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (sc, rows, cols) = extract_f64_2d(scores, "scores")?;
    let gm = extract_bool_1d(grace_mask, "grace_mask")?;
    let out = py
        .allow_threads(|| softmax_masked_rows(&sc, rows, cols, &gm))
        .map_err(to_py_err)?;
    vec_to_pyarray2_f64(py, out, rows, cols)
}

type NoteGridInputsPyTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
fn m2_extract_note_grid_inputs<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
) -> PyResult<NoteGridInputsPyTuple<'py>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    let g_val = extract_grid(py, grid)?;
    let inp = py.allow_threads(|| extract_note_grid_inputs_for_decode(&n_vec, &g_val));
    Ok((
        PyArray1::from_vec(py, inp.beat_positions),
        PyArray1::from_vec(py, inp.beat_in_bar),
        PyArray1::from_vec(py, inp.local_ibis),
        PyArray1::from_vec(py, inp.pulse_grouping_ids),
        PyArray1::from_vec(py, inp.quarters_per_beat),
        PyArray1::from_vec(py, inp.grid_confidence),
    ))
}

type DecodeOnsetsPyTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyDict>,
);

#[pyfunction]
#[pyo3(signature = (notes, b_pos, onset_logits, grid, chord_window_sec=0.035, max_step_sec=0.025, grace_detach_prob=0.65, mode_switch_pen=0.35, allow_negative_lead=false))]
#[allow(clippy::too_many_arguments)]
fn m2_decode_onsets_structured<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    b_pos: &Bound<'py, PyAny>,
    onset_logits: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    chord_window_sec: f64,
    max_step_sec: f64,
    grace_detach_prob: f64,
    mode_switch_pen: f64,
    allow_negative_lead: bool,
) -> PyResult<DecodeOnsetsPyTuple<'py>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    if n_vec.is_empty() {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyDict::new(py),
        ));
    }
    let bp_vec = extract_f64_1d(b_pos, "b_pos")?;
    let (logits_vec, rows, cols) = extract_f64_2d(onset_logits, "onset_logits")?;
    if rows != n_vec.len() || cols != NUM_ONSET_CLASSES {
        return Err(PyValueError::new_err(format!(
            "onset_logits expected shape ({}, {NUM_ONSET_CLASSES}), got ({rows}, {cols})",
            n_vec.len()
        )));
    }
    let g_val = extract_grid(py, grid)?;
    let cfg = OnsetDecodeConfig {
        chord_window_sec,
        max_step_sec,
        grace_detach_prob,
        mode_switch_pen,
        allow_negative_lead,
    };

    let res = py
        .allow_threads(|| decode_onsets_structured(&n_vec, &bp_vec, &logits_vec, &g_val, &cfg))
        .map_err(to_py_err)?;

    let bm_dict = PyDict::new(py);
    for (k, v) in res.beat_modes {
        bm_dict.set_item(k, v.as_str())?;
    }
    Ok((
        PyArray1::from_vec(py, res.onset_beats),
        PyArray1::from_vec(py, res.is_grace),
        PyArray1::from_vec(py, res.onset_classes),
        bm_dict,
    ))
}

#[pyfunction]
#[pyo3(signature = (grid, onset_beats, is_grace, beat_modes, tempo_reference_grid=None))]
fn m2_resolve_negative_lead_effective_grid<'py>(
    py: Python<'py>,
    grid: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    is_grace: &Bound<'py, PyAny>,
    beat_modes: &Bound<'py, PyDict>,
    tempo_reference_grid: Option<&Bound<'py, PyAny>>,
) -> PyResult<(PyObject, Bound<'py, PyArray1<f64>>, Bound<'py, PyDict>, usize)> {
    let g_val = extract_grid(py, grid)?;
    let ob_vec = extract_f64_1d(onset_beats, "onset_beats")?;
    let gr_vec = extract_bool_1d(is_grace, "is_grace")?;
    let ref_val = match tempo_reference_grid {
        Some(obj) if !obj.is_none() => Some(extract_grid(py, obj)?),
        _ => None,
    };
    let mut bm_map = BTreeMap::new();
    for (k_obj, v_obj) in beat_modes.iter() {
        let k: i64 = k_obj.extract()?;
        let vs: String = v_obj.extract()?;
        let mode = match vs.as_str() {
            "ternary" => BeatMode::Ternary,
            _ => BeatMode::Binary,
        };
        bm_map.insert(k, mode);
    }

    let res = py
        .allow_threads(|| {
            resolve_negative_lead_effective_grid(
                &g_val,
                &ob_vec,
                &gr_vec,
                &bm_map,
                ref_val.as_ref(),
            )
        })
        .map_err(to_py_err)?;

    let raw_grid = grid_to_py_raw(py, &res.effective_grid)?;
    let out_bm = PyDict::new(py);
    for (k, v) in res.beat_modes {
        out_bm.set_item(k, v.as_str())?;
    }
    Ok((
        raw_grid,
        PyArray1::from_vec(py, res.onset_beats),
        out_bm,
        res.lead_shift,
    ))
}

#[pyfunction]
fn m2_decode_staves_viterbi<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    staff_logits: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    if n_vec.is_empty() {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    let ob_vec = extract_f64_1d(onset_beats, "onset_beats")?;
    let (logits_vec, rows, cols) = extract_f64_2d(staff_logits, "staff_logits")?;
    if rows != n_vec.len() || cols != 2 {
        return Err(PyValueError::new_err(format!(
            "staff_logits expected shape ({}, 2), got ({rows}, {cols})",
            n_vec.len()
        )));
    }
    let st = py
        .allow_threads(|| decode_staves_viterbi(&n_vec, &ob_vec, &logits_vec))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, st))
}

#[pyfunction]
#[pyo3(signature = (notes, grid, onset_beats, duration_logits, duration_log_q, is_grace, pedals=None, offset_semantics=0.0, reg_weight=0.0, reg_sigma=0.35, top_k=4))]
#[allow(clippy::too_many_arguments)]
fn m2_compute_duration_candidates<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    duration_logits: &Bound<'py, PyAny>,
    duration_log_q: &Bound<'py, PyAny>,
    is_grace: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    reg_weight: f64,
    reg_sigma: f64,
    top_k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    let g_val = extract_grid(py, grid)?;
    let cfg = DurationCandidatesConfig {
        offset_semantics,
        reg_weight,
        reg_sigma,
        top_k,
    };
    if n_vec.is_empty() {
        let cands = compute_duration_candidates(&[], &g_val, &[], &[], &[], &[], &[], &cfg)
            .map_err(to_py_err)?;
        return duration_candidates_to_pydict(py, cands);
    }
    let ob_vec = extract_f64_1d(onset_beats, "onset_beats")?;
    let (dl_vec, dl_r, dl_c) = extract_f64_2d(duration_logits, "duration_logits")?;
    if dl_r != n_vec.len() || dl_c != NUM_DURATION_CLASSES {
        return Err(PyValueError::new_err(format!(
            "duration_logits expected shape ({}, {NUM_DURATION_CLASSES}), got ({dl_r}, {dl_c})",
            n_vec.len()
        )));
    }
    let dlq_vec = extract_f64_1d(duration_log_q, "duration_log_q")?;
    let gr_vec = extract_bool_1d(is_grace, "is_grace")?;
    let p_vec = extract_pedals(py, pedals)?;

    let cands = py
        .allow_threads(|| {
            compute_duration_candidates(
                &n_vec, &g_val, &ob_vec, &dl_vec, &dlq_vec, &gr_vec, &p_vec, &cfg,
            )
        })
        .map_err(to_py_err)?;
    duration_candidates_to_pydict(py, cands)
}

#[pyfunction]
#[pyo3(signature = (group_keys, ob_key, onset_q, on_sec, ignore_mask=None))]
fn m2_compute_next_group_gaps<'py>(
    py: Python<'py>,
    group_keys: &Bound<'py, PyAny>,
    ob_key: &Bound<'py, PyAny>,
    onset_q: &Bound<'py, PyAny>,
    on_sec: &Bound<'py, PyAny>,
    ignore_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let gk_vec = extract_i64_1d(group_keys, "group_keys")?;
    let ob_vec = extract_i64_1d(ob_key, "ob_key")?;
    let oq_vec = extract_f64_1d(onset_q, "onset_q")?;
    let os_vec = extract_f64_1d(on_sec, "on_sec")?;
    let im_vec = match ignore_mask {
        Some(obj) if !obj.is_none() => Some(extract_bool_1d(obj, "ignore_mask")?),
        _ => None,
    };
    let (nq, ns) = py
        .allow_threads(|| {
            compute_next_group_gaps(&gk_vec, &ob_vec, &oq_vec, &os_vec, im_vec.as_deref())
        })
        .map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, nq), PyArray1::from_vec(py, ns)))
}

#[pyfunction]
#[pyo3(signature = (cand_info, staff_ids, voice_ids, lane_next_onset_bonus=2.20, pedal_lane_next_onset_bonus=Some(2.90), bar_fill_bonus=0.50, lane_overlap_pen=1.40, chord_dur_pool_w=0.0, staccato_frac=0.25, max_lane_match_q=8.05, restrict_to_top_k=true, pedal_only_lane=false, return_scores=false))]
#[allow(clippy::too_many_arguments)]
fn m2_refine_durations_by_voice_lane<'py>(
    py: Python<'py>,
    cand_info: &Bound<'py, PyDict>,
    staff_ids: &Bound<'py, PyAny>,
    voice_ids: &Bound<'py, PyAny>,
    lane_next_onset_bonus: f64,
    pedal_lane_next_onset_bonus: Option<f64>,
    bar_fill_bonus: f64,
    lane_overlap_pen: f64,
    chord_dur_pool_w: f64,
    staccato_frac: f64,
    max_lane_match_q: f64,
    restrict_to_top_k: bool,
    pedal_only_lane: bool,
    return_scores: bool,
) -> PyResult<PyObject> {
    let cands = pydict_to_duration_candidates(cand_info)?;
    let st_vec = extract_i64_1d(staff_ids, "staff_ids")?;
    let v_vec = extract_i64_1d(voice_ids, "voice_ids")?;
    let n = cands.n_notes;
    let cfg = LaneRefinementConfig {
        lane_next_onset_bonus,
        pedal_lane_next_onset_bonus,
        bar_fill_bonus,
        lane_overlap_pen,
        chord_dur_pool_w,
        staccato_frac,
        max_lane_match_q,
        restrict_to_top_k,
        pedal_only_lane,
    };

    let res = py
        .allow_threads(|| {
            refine_durations_by_voice_lane(&cands, &st_vec, &v_vec, &cfg, return_scores)
        })
        .map_err(to_py_err)?;

    let dq_arr = PyArray1::from_vec(py, res.dur_quarters);
    let ig_arr = PyArray1::from_vec(py, res.is_grace_out);
    let dc_arr = PyArray1::from_vec(py, res.dur_classes);
    if return_scores {
        let adj = vec_to_pyarray2_f64(
            py,
            res.adj_scores.unwrap_or_default(),
            n,
            NUM_VALID_DURATIONS,
        )?;
        Ok((dq_arr, ig_arr, dc_arr, adj).into_pyobject(py)?.into_any().unbind())
    } else {
        Ok((dq_arr, ig_arr, dc_arr).into_pyobject(py)?.into_any().unbind())
    }
}

type DurationTriplePyTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
);

#[pyfunction]
#[pyo3(signature = (notes, grid, onset_beats, staff_ids, duration_logits, duration_log_q, is_grace, pedals=None, offset_semantics=0.0, reg_weight=0.0, reg_sigma=0.35, next_onset_bonus=0.32, bar_fill_bonus=0.22, voice_ids=None, lane_overlap_pen=0.0, chord_dur_pool_w=0.0, restrict_to_top_k=false))]
#[allow(clippy::too_many_arguments)]
fn m2_decode_durations_structured<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    staff_ids: &Bound<'py, PyAny>,
    duration_logits: &Bound<'py, PyAny>,
    duration_log_q: &Bound<'py, PyAny>,
    is_grace: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    reg_weight: f64,
    reg_sigma: f64,
    next_onset_bonus: f64,
    bar_fill_bonus: f64,
    voice_ids: Option<&Bound<'py, PyAny>>,
    lane_overlap_pen: f64,
    chord_dur_pool_w: f64,
    restrict_to_top_k: bool,
) -> PyResult<DurationTriplePyTuple<'py>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    if n_vec.is_empty() {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let g_val = extract_grid(py, grid)?;
    let ob_vec = extract_f64_1d(onset_beats, "onset_beats")?;
    let st_vec = extract_i64_1d(staff_ids, "staff_ids")?;
    let (dl_vec, dl_r, dl_c) = extract_f64_2d(duration_logits, "duration_logits")?;
    if dl_r != n_vec.len() || dl_c != NUM_DURATION_CLASSES {
        return Err(PyValueError::new_err(format!(
            "duration_logits expected shape ({}, {NUM_DURATION_CLASSES}), got ({dl_r}, {dl_c})",
            n_vec.len()
        )));
    }
    let dlq_vec = extract_f64_1d(duration_log_q, "duration_log_q")?;
    let gr_vec = extract_bool_1d(is_grace, "is_grace")?;
    let p_vec = extract_pedals(py, pedals)?;
    let v_opt = match voice_ids {
        Some(obj) if !obj.is_none() => Some(extract_i64_1d(obj, "voice_ids")?),
        _ => None,
    };
    let cand_cfg = DurationCandidatesConfig {
        offset_semantics,
        reg_weight,
        reg_sigma,
        top_k: 4,
    };
    let res = py
        .allow_threads(|| {
            decode_durations_structured(
                &n_vec,
                &g_val,
                &ob_vec,
                &st_vec,
                &dl_vec,
                &dlq_vec,
                &gr_vec,
                &p_vec,
                &cand_cfg,
                next_onset_bonus,
                bar_fill_bonus,
                v_opt.as_deref(),
                lane_overlap_pen,
                chord_dur_pool_w,
                restrict_to_top_k,
            )
        })
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, res.dur_quarters),
        PyArray1::from_vec(py, res.is_grace_out),
        PyArray1::from_vec(py, res.dur_classes),
    ))
}

#[pyfunction]
#[pyo3(signature = (voice_logits, n, full_window_pointer=None, staff_ids=None))]
fn m2_unpack_voice_logits_to_lag_probs<'py>(
    py: Python<'py>,
    voice_logits: &Bound<'py, PyAny>,
    n: usize,
    full_window_pointer: Option<bool>,
    staff_ids: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let (vl_full, rows, dim) = extract_f64_2d(voice_logits, "voice_logits")?;
    if rows < n {
        return Err(PyValueError::new_err(format!(
            "voice_logits rows ({rows}) < n ({n})"
        )));
    }
    let vl_slice = &vl_full[..n * dim];
    let st_opt = match staff_ids {
        Some(obj) if !obj.is_none() => Some(extract_i32_1d(obj, "staff_ids")?),
        _ => None,
    };
    let (lag_lp, lb, spec_lp) = py
        .allow_threads(|| {
            unpack_voice_logits_to_lag_probs(vl_slice, n, dim, full_window_pointer, st_opt.as_deref())
        })
        .map_err(to_py_err)?;
    Ok((
        vec_to_pyarray2_f32(py, lag_lp, n, lb)?,
        vec_to_pyarray2_f32(py, spec_lp, n, 2)?,
    ))
}

#[pyfunction]
fn m2_static_chord_partitions(
    py: Python<'_>,
    k_len: usize,
    use_lane3: bool,
) -> Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    py.allow_threads(|| generate_static_chord_partitions(k_len, use_lane3))
}

type PartitionMetaPyTuple = (
    Vec<Vec<usize>>,
    (Vec<usize>, Vec<usize>, Vec<usize>),
    Vec<(usize, usize, usize)>,
);

#[pyfunction]
fn m2_build_partition_meta(
    py: Python<'_>,
    cands_seq: Vec<ChordPartition>,
) -> PartitionMetaPyTuple {
    let meta = py.allow_threads(|| build_partition_meta(&cands_seq));
    let [u1, u2, u3] = meta.used_u;
    let parts = meta
        .parts_idx
        .into_iter()
        .map(|[a, b, c]| (a, b, c))
        .collect();
    (meta.uniq_list, (u1, u2, u3), parts)
}

type VoiceEdgeTablesPyTuple<'py> = (
    Option<Bound<'py, PyArray2<f32>>>,
    usize,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

#[allow(clippy::type_complexity)]
fn validate_and_slice_voice_tables<'a>(
    n: usize,
    spec_opt: &'a Option<(Vec<f64>, usize, usize)>,
    vlb_opt: &'a Option<(Vec<f32>, usize, usize)>,
    vl_opt: &'a Option<(Vec<f64>, usize, usize)>,
) -> PyResult<(
    Option<&'a [f64]>,
    Option<(&'a [f32], usize)>,
    Option<(&'a [f64], usize)>,
)> {
    if let Some((_, r, c)) = spec_opt {
        if *r < n || *c != 2 {
            return Err(PyValueError::new_err(format!(
                "acc_v_spec expected shape (>={n}, 2), got ({r}, {c})"
            )));
        }
    }
    if let Some((_, r, _)) = vlb_opt {
        if *r < n {
            return Err(PyValueError::new_err(format!(
                "voice_lookback_logp rows ({r}) < n ({n})"
            )));
        }
    }
    if let Some((_, r, _)) = vl_opt {
        if *r < n {
            return Err(PyValueError::new_err(format!(
                "voice_logits rows ({r}) < n ({n})"
            )));
        }
    }
    Ok((
        spec_opt.as_ref().map(|(v, _, c)| &v[..n * (*c)]),
        vlb_opt.as_ref().map(|(v, _, c)| (&v[..n * (*c)], *c)),
        vl_opt.as_ref().map(|(v, _, c)| (&v[..n * (*c)], *c)),
    ))
}

#[pyfunction]
#[pyo3(signature = (n, staves, acc_v_spec=None, voice_lookback_logp=None, voice_logits=None, full_window_pointer=None))]
fn m2_prepare_voice_edge_tables<'py>(
    py: Python<'py>,
    n: usize,
    staves: &Bound<'py, PyAny>,
    acc_v_spec: Option<&Bound<'py, PyAny>>,
    voice_lookback_logp: Option<&Bound<'py, PyAny>>,
    voice_logits: Option<&Bound<'py, PyAny>>,
    full_window_pointer: Option<bool>,
) -> PyResult<VoiceEdgeTablesPyTuple<'py>> {
    let st_vec = extract_i32_1d(staves, "staves")?;
    let spec_opt = extract_f64_2d_opt(acc_v_spec, "acc_v_spec")?;
    let vlb_opt = extract_f32_2d_opt(voice_lookback_logp, "voice_lookback_logp")?;
    let vl_opt = extract_f64_2d_opt(voice_logits, "voice_logits")?;
    let (spec_sl, vlb_sl, vl_sl) = validate_and_slice_voice_tables(n, &spec_opt, &vlb_opt, &vl_opt)?;

    let tbl = py
        .allow_threads(|| {
            prepare_voice_edge_tables(
                n,
                &st_vec,
                spec_sl,
                vlb_sl,
                vl_sl,
                full_window_pointer,
                None,
            )
        })
        .map_err(to_py_err)?;

    let vp_arr = match tbl.vp_flat {
        Some(flat) => Some(vec_to_pyarray2_f32(py, flat, n, tbl.lb)?),
        None => None,
    };
    Ok((vp_arr, tbl.lb, tbl.nv_lps, tbl.cm_lps, tbl.cm_probs))
}

#[pyfunction]
#[pyo3(signature = (qnotes, edge_sum=None, edge_w=None, acc_v_spec=None, voice_lookback_logp=None, voice_logits=None, full_window_pointer=None, beam_width=8, max_voices_per_staff=3, open_voice3_penalty=1.35, l3_idle_pen=0.25, l3_homophony_pen=0.40, dur_probs=None, precomputed_voice_tables=None, active_staves=vec![1, 2]))]
#[allow(clippy::too_many_arguments)]
fn m2_assign_voices_structured(
    py: Python<'_>,
    qnotes: &Bound<'_, PyAny>,
    edge_sum: Option<&Bound<'_, PyDict>>,
    edge_w: Option<&Bound<'_, PyDict>>,
    acc_v_spec: Option<&Bound<'_, PyAny>>,
    voice_lookback_logp: Option<&Bound<'_, PyAny>>,
    voice_logits: Option<&Bound<'_, PyAny>>,
    full_window_pointer: Option<bool>,
    beam_width: isize,
    max_voices_per_staff: isize,
    open_voice3_penalty: f64,
    l3_idle_pen: f64,
    l3_homophony_pen: f64,
    dur_probs: Option<&Bound<'_, PyAny>>,
    precomputed_voice_tables: Option<&Bound<'_, PyAny>>,
    active_staves: Vec<i32>,
) -> PyResult<()> {
    let (v_inputs, mut voices) = extract_voice_note_inputs(py, qnotes)?;
    let n = v_inputs.len();
    if max_voices_per_staff < 1 {
        return Err(PyValueError::new_err(format!(
            "max_voices_per_staff must be >= 1, got {max_voices_per_staff}"
        )));
    }
    if n == 0 || active_staves.is_empty() {
        return Ok(());
    }

    let cfg = VoiceAssignConfig {
        beam_width: beam_width.max(1) as usize,
        max_voices_per_staff: max_voices_per_staff as usize,
        open_voice3_penalty,
        l3_idle_pen,
        l3_homophony_pen,
        active_staves,
    };

    if cfg.max_voices_per_staff == 1 {
        let dummy_tables = VoiceEdgeTables {
            n,
            lb: 32,
            vp_flat: None,
            edge_probs: None,
            nv_lps: Vec::new(),
            cm_lps: Vec::new(),
            cm_probs: Vec::new(),
        };
        py.allow_threads(|| {
            assign_voices_structured(&v_inputs, &mut voices, &dummy_tables, None, &cfg)
        })
        .map_err(to_py_err)?;
    } else {
        let pre_some = precomputed_voice_tables.filter(|p| !p.is_none());
        let mut tables = if let Some(pre) = pre_some {
            extract_precomputed_voice_tables(py, pre, n)?
        } else {
            let staves: Vec<i32> = v_inputs.iter().map(|q| q.staff).collect();
            let spec_opt = extract_f64_2d_opt(acc_v_spec, "acc_v_spec")?;
            let vlb_opt = extract_f32_2d_opt(voice_lookback_logp, "voice_lookback_logp")?;
            let vl_opt = extract_f64_2d_opt(voice_logits, "voice_logits")?;
            let (spec_sl, vlb_sl, vl_sl) =
                validate_and_slice_voice_tables(n, &spec_opt, &vlb_opt, &vl_opt)?;
            py.allow_threads(|| {
                prepare_voice_edge_tables(
                    n,
                    &staves,
                    spec_sl,
                    vlb_sl,
                    vl_sl,
                    full_window_pointer,
                    None,
                )
            })
            .map_err(to_py_err)?
        };
        if tables.vp_flat.is_none() && tables.edge_probs.is_none() {
            if let Some(pairs) = extract_edge_pairs(edge_sum, edge_w)? {
                tables.populate_edge_probs(&pairs);
            }
        }

        let dp_opt = extract_f64_2d_opt(dur_probs, "dur_probs")?;
        let dp_slice = dp_opt
            .as_ref()
            .and_then(|(v, r, c)| (*r == n && *c >= NUM_VALID_DURATIONS).then_some((v.as_slice(), *c)));

        py.allow_threads(|| {
            assign_voices_structured(&v_inputs, &mut voices, &tables, dp_slice, &cfg)
        })
        .map_err(to_py_err)?;
    }

    let a_vo = intern!(py, "voice");
    for (item, v) in qnotes.try_iter()?.zip(voices.into_iter()) {
        item?.setattr(a_vo, v)?;
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (notes, grid, onset_beats, staff_ids, duration_logits, duration_log_q, is_grace, qnotes, acc_v_spec=None, voice_lookback_logp=None, voice_logits=None, full_window_pointer=None, pedals=None, offset_semantics=0.0, top_k=4, reg_weight=0.0, reg_sigma=0.35, lane_next_onset_bonus=2.20, pedal_lane_next_onset_bonus=Some(2.90), bar_fill_bonus=0.50, lane_overlap_pen=1.40, chord_dur_pool_w=0.0, max_lane_match_q=8.05, restrict_to_top_k=true, pedal_only_lane=false, max_voices_per_staff=3, open_voice3_penalty=1.35, l3_homophony_pen=0.40, beam_width=8, second_voice_pass=true, voice_hook=None))]
#[allow(clippy::too_many_arguments)]
fn m2_decode_durations_and_voices_coupled<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    onset_beats: &Bound<'py, PyAny>,
    staff_ids: &Bound<'py, PyAny>,
    duration_logits: &Bound<'py, PyAny>,
    duration_log_q: &Bound<'py, PyAny>,
    is_grace: &Bound<'py, PyAny>,
    qnotes: &Bound<'py, PyAny>,
    acc_v_spec: Option<&Bound<'py, PyAny>>,
    voice_lookback_logp: Option<&Bound<'py, PyAny>>,
    voice_logits: Option<&Bound<'py, PyAny>>,
    full_window_pointer: Option<bool>,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    top_k: usize,
    reg_weight: f64,
    reg_sigma: f64,
    lane_next_onset_bonus: f64,
    pedal_lane_next_onset_bonus: Option<f64>,
    bar_fill_bonus: f64,
    lane_overlap_pen: f64,
    chord_dur_pool_w: f64,
    max_lane_match_q: f64,
    restrict_to_top_k: bool,
    pedal_only_lane: bool,
    max_voices_per_staff: isize,
    open_voice3_penalty: f64,
    l3_homophony_pen: f64,
    beam_width: isize,
    second_voice_pass: bool,
    voice_hook: Option<PyObject>,
) -> PyResult<DurationTriplePyTuple<'py>> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    let n = n_vec.len();
    if n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let g_val = extract_grid(py, grid)?;
    let ob_vec = extract_f64_1d(onset_beats, "onset_beats")?;
    let st_vec = extract_i64_1d(staff_ids, "staff_ids")?;
    let (dl_vec, dl_r, dl_c) = extract_f64_2d(duration_logits, "duration_logits")?;
    if dl_r != n || dl_c != NUM_DURATION_CLASSES {
        return Err(PyValueError::new_err(format!(
            "duration_logits expected shape ({n}, {NUM_DURATION_CLASSES}), got ({dl_r}, {dl_c})"
        )));
    }
    let dlq_vec = extract_f64_1d(duration_log_q, "duration_log_q")?;
    let gr_vec = extract_bool_1d(is_grace, "is_grace")?;
    let p_vec = extract_pedals(py, pedals)?;
    let mut rs_qnotes = extract_quantized_notes_for_coupled(py, qnotes)?;

    if max_voices_per_staff < 1 {
        return Err(PyValueError::new_err(format!(
            "max_voices_per_staff must be >= 1, got {max_voices_per_staff}"
        )));
    }

    let cfg = CoupledDecodeConfig {
        candidates: DurationCandidatesConfig {
            offset_semantics,
            reg_weight,
            reg_sigma,
            top_k,
        },
        refinement: LaneRefinementConfig {
            lane_next_onset_bonus,
            pedal_lane_next_onset_bonus,
            bar_fill_bonus,
            lane_overlap_pen,
            chord_dur_pool_w,
            staccato_frac: 0.25,
            max_lane_match_q,
            restrict_to_top_k,
            pedal_only_lane,
        },
        voice: VoiceAssignConfig {
            beam_width: beam_width.max(1) as usize,
            max_voices_per_staff: max_voices_per_staff as usize,
            open_voice3_penalty,
            l3_idle_pen: 0.25,
            l3_homophony_pen,
            active_staves: vec![1, 2],
        },
        second_voice_pass,
    };

    let q_staves: Vec<i32> = rs_qnotes.iter().map(|q| q.staff).collect();
    let res = if let Some(hook_fn) = voice_hook {
        let spec_py = match acc_v_spec {
            Some(o) => o.clone().unbind(),
            None => py.None(),
        };
        let vlb_py = match voice_lookback_logp {
            Some(o) => o.clone().unbind(),
            None => py.None(),
        };
        let vl_py = match voice_logits {
            Some(o) => o.clone().unbind(),
            None => py.None(),
        };
        let a_dq = intern!(py, "duration_quarter");
        let a_db = intern!(py, "duration_beat");
        let a_gr = intern!(py, "is_grace");
        let a_vo = intern!(py, "voice");
        let py_qnotes: Vec<PyObject> = qnotes
            .try_iter()?
            .map(|r| r.map(|o| o.unbind()))
            .collect::<PyResult<Vec<_>>>()?;
        let mut cb_err: Option<PyErr> = None;

        let out = decode_durations_and_voices_coupled_with(
            &n_vec,
            &g_val,
            &ob_vec,
            &st_vec,
            &dl_vec,
            &dlq_vec,
            &gr_vec,
            &mut rs_qnotes,
            &p_vec,
            &cfg,
            |cur_qnotes, cur_dur_probs, active_staves| {
                for (py_o, qn) in py_qnotes.iter().zip(cur_qnotes.iter()) {
                    let b = py_o.bind(py);
                    if let Err(e) = b
                        .setattr(a_dq, qn.duration_quarter)
                        .and_then(|_| b.setattr(a_db, qn.duration_beat))
                        .and_then(|_| b.setattr(a_gr, qn.is_grace))
                    {
                        cb_err = Some(e);
                        return Err(score_domain::ScoreError::InvalidArgument(
                            "Python qnotes update failed".into(),
                        ));
                    }
                }
                let dp_py = match vec_to_pyarray2_f64(py, cur_dur_probs.to_vec(), n, NUM_VALID_DURATIONS) {
                    Ok(a) => a,
                    Err(e) => {
                        cb_err = Some(e);
                        return Err(score_domain::ScoreError::InvalidArgument(
                            "dur_probs array creation failed".into(),
                        ));
                    }
                };
                let kwargs = PyDict::new(py);
                let _ = kwargs.set_item("acc_v_spec", spec_py.bind(py));
                let _ = kwargs.set_item("voice_lookback_logp", vlb_py.bind(py));
                let _ = kwargs.set_item("voice_logits", vl_py.bind(py));
                let _ = kwargs.set_item("full_window_pointer", full_window_pointer);
                let _ = kwargs.set_item("beam_width", beam_width);
                let _ = kwargs.set_item("max_voices_per_staff", max_voices_per_staff);
                let _ = kwargs.set_item("open_voice3_penalty", open_voice3_penalty);
                let _ = kwargs.set_item("l3_homophony_pen", l3_homophony_pen);
                let _ = kwargs.set_item("dur_probs", dp_py);
                let st_tup = match PyTuple::new(py, active_staves.iter().copied()) {
                    Ok(t) => t,
                    Err(e) => {
                        cb_err = Some(e);
                        return Err(score_domain::ScoreError::InvalidArgument(
                            "active_staves tuple creation failed".into(),
                        ));
                    }
                };
                let _ = kwargs.set_item("_active_staves", st_tup);
                if let Err(e) = hook_fn.call(py, (qnotes,), Some(&kwargs)) {
                    cb_err = Some(e);
                    return Err(score_domain::ScoreError::InvalidArgument(
                        "voice hook failed".into(),
                    ));
                }
                let mut voices_back = Vec::with_capacity(n);
                for py_o in &py_qnotes {
                    match py_o.bind(py).getattr(a_vo).and_then(|v| v.extract::<i32>()) {
                        Ok(v) => voices_back.push(v),
                        Err(e) => {
                            cb_err = Some(e);
                            return Err(score_domain::ScoreError::InvalidArgument(
                                "reading voice from hook failed".into(),
                            ));
                        }
                    }
                }
                Ok(voices_back)
            },
        );
        if let Some(e) = cb_err {
            return Err(e);
        }
        out.map_err(to_py_err)?
    } else {
        let spec_opt = extract_f64_2d_opt(acc_v_spec, "acc_v_spec")?;
        let vlb_opt = extract_f32_2d_opt(voice_lookback_logp, "voice_lookback_logp")?;
        let vl_opt = extract_f64_2d_opt(voice_logits, "voice_logits")?;
        let (spec_sl, vlb_sl, vl_sl) =
            validate_and_slice_voice_tables(n, &spec_opt, &vlb_opt, &vl_opt)?;
        py.allow_threads(|| {
            let tables = if cfg.voice.max_voices_per_staff > 1 {
                Some(prepare_voice_edge_tables(
                    n,
                    &q_staves,
                    spec_sl,
                    vlb_sl,
                    vl_sl,
                    full_window_pointer,
                    None,
                )?)
            } else {
                None
            };
            decode_durations_and_voices_coupled(
                &n_vec,
                &g_val,
                &ob_vec,
                &st_vec,
                &dl_vec,
                &dlq_vec,
                &gr_vec,
                &mut rs_qnotes,
                tables.as_ref(),
                &p_vec,
                &cfg,
            )
        })
        .map_err(to_py_err)?
    };

    let a_dq = intern!(py, "duration_quarter");
    let a_db = intern!(py, "duration_beat");
    let a_gr = intern!(py, "is_grace");
    let a_vo = intern!(py, "voice");
    for (item, qn) in qnotes.try_iter()?.zip(rs_qnotes.iter()) {
        let obj = item?;
        obj.setattr(a_dq, qn.duration_quarter)?;
        obj.setattr(a_db, qn.duration_beat)?;
        obj.setattr(a_gr, qn.is_grace)?;
        obj.setattr(a_vo, qn.voice)?;
    }

    Ok((
        PyArray1::from_vec(py, res.dur_quarters),
        PyArray1::from_vec(py, res.is_grace_out),
        PyArray1::from_vec(py, res.dur_classes),
    ))
}

#[pyfunction]
#[pyo3(signature = (pitches, spelling_logits=None, key_fifths=0, note_key_fifths=None))]
fn m2_decode_pitch_spelling_neural(
    py: Python<'_>,
    pitches: &Bound<'_, PyAny>,
    spelling_logits: Option<&Bound<'_, PyAny>>,
    key_fifths: i32,
    note_key_fifths: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<(&'static str, i32, i32)>> {
    let p_vec = extract_i32_1d(pitches, "pitches")?;
    let sp_opt = extract_f64_2d_opt(spelling_logits, "spelling_logits")?;
    let nkf_opt = match note_key_fifths {
        Some(obj) if !obj.is_none() => Some(extract_i32_1d(obj, "note_key_fifths")?),
        _ => None,
    };
    py.allow_threads(|| {
        decode_pitch_spelling_neural(
            &p_vec,
            sp_opt.as_ref().map(|(v, _, c)| (v.as_slice(), *c)),
            key_fifths,
            nkf_opt.as_deref(),
        )
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (n_total, max_windows=None))]
fn m2_plan_parsimony_windows(n_total: usize, max_windows: Option<usize>) -> Vec<usize> {
    plan_parsimony_windows(n_total, max_windows)
}

#[pyfunction]
fn m2_score_pass1_parsimony_from_windows<'py>(
    py: Python<'py>,
    n_total: usize,
    starts: Vec<usize>,
    onset_logits_windows: &Bound<'py, PyAny>,
    scale_logits_windows: &Bound<'py, PyAny>,
) -> PyResult<(f64, f64, f64, Bound<'py, PyArray1<f32>>)> {
    let on_arr: PyReadonlyArray1<'_, f32> = onset_logits_windows
        .call_method0(intern!(py, "ravel"))?
        .extract()?;
    let sc_arr: PyReadonlyArray1<'_, f32> = scale_logits_windows
        .call_method0(intern!(py, "ravel"))?
        .extract()?;
    let on_v: Vec<f32> = on_arr.as_array().iter().copied().collect();
    let sc_v: Vec<f32> = sc_arr.as_array().iter().copied().collect();
    let scores = py
        .allow_threads(|| score_pass1_parsimony_from_windows(n_total, &starts, &on_v, &sc_v))
        .map_err(to_py_err)?;
    Ok((
        scores.mean_onset_nll,
        scores.fallback_rate,
        scores.extreme_subdiv_rate,
        PyArray1::from_vec(py, scores.scale_probs.to_vec()),
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, grid, predict_batch_fn, offset_semantics=0.0, batch_size=16, max_windows=None))]
#[allow(clippy::too_many_arguments)]
fn m2_score_grid_parsimony_with_pass1<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    grid: &Bound<'py, PyAny>,
    predict_batch_fn: &Bound<'py, PyAny>,
    offset_semantics: f64,
    batch_size: usize,
    max_windows: Option<usize>,
) -> PyResult<(f64, f64, f64, Bound<'py, PyArray1<f32>>)> {
    let n_vec = extract_notes_tolerant(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let g_val = extract_grid(py, grid)?;
    let mut cb_err: Option<PyErr> = None;

    let res = score_grid_parsimony_with_pass1(
        &n_vec,
        &p_vec,
        &g_val,
        offset_semantics,
        batch_size,
        max_windows,
        |xs_flat, ms_flat, real_n, bs| {
            let x_arr: Bound<'_, PyArray3<f32>> = PyArray1::from_vec(py, xs_flat.to_vec())
                .reshape((bs, M2_WINDOW_NOTES, M2_PASS1_DIM))
                .map_err(|e| {
                    cb_err = Some(PyValueError::new_err(e.to_string()));
                    score_domain::ScoreError::InvalidArgument("reshape x failed".into())
                })?;
            let m_arr: Bound<'_, PyArray2<f32>> = PyArray1::from_vec(py, ms_flat.to_vec())
                .reshape((bs, M2_WINDOW_NOTES))
                .map_err(|e| {
                    cb_err = Some(PyValueError::new_err(e.to_string()));
                    score_domain::ScoreError::InvalidArgument("reshape mask failed".into())
                })?;
            let out_any = match predict_batch_fn.call1((x_arr, m_arr, real_n)) {
                Ok(v) => v,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(score_domain::ScoreError::InvalidArgument(
                        "predict_batch_fn call failed".into(),
                    ));
                }
            };
            let tup = match out_any.downcast::<PyTuple>() {
                Ok(t) => t,
                Err(e) => {
                    cb_err = Some(e.into());
                    return Err(score_domain::ScoreError::InvalidArgument(
                        "predict_batch_fn must return 2-tuple".into(),
                    ));
                }
            };
            let extract_flat_f32 = |item: Bound<'_, PyAny>| -> PyResult<Vec<f32>> {
                if let Ok(a) = item.extract::<PyReadonlyArray1<'_, f32>>() {
                    return Ok(a.as_array().iter().copied().collect());
                }
                let raveled = item.call_method0(intern!(py, "ravel"))?;
                if let Ok(a) = raveled.extract::<PyReadonlyArray1<'_, f32>>() {
                    return Ok(a.as_array().iter().copied().collect());
                }
                let np = py.import(intern!(py, "numpy"))?;
                let cast = np.call_method1(intern!(py, "ascontiguousarray"), (raveled, np.getattr(intern!(py, "float32"))?))?;
                let a: PyReadonlyArray1<'_, f32> = cast.extract()?;
                Ok(a.as_array().iter().copied().collect())
            };
            let on_vec = match tup.get_item(0).and_then(extract_flat_f32) {
                Ok(v) => v,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(score_domain::ScoreError::InvalidArgument(
                        "extract onset_logits failed".into(),
                    ));
                }
            };
            let sc_vec = match tup.get_item(1).and_then(extract_flat_f32) {
                Ok(v) => v,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(score_domain::ScoreError::InvalidArgument(
                        "extract scale_logits failed".into(),
                    ));
                }
            };
            Ok((on_vec, sc_vec))
        },
    );
    if let Some(e) = cb_err {
        return Err(e);
    }
    let scores = res.map_err(to_py_err)?;
    Ok((
        scores.mean_onset_nll,
        scores.fallback_rate,
        scores.extreme_subdiv_rate,
        PyArray1::from_vec(py, scores.scale_probs.to_vec()),
    ))
}

#[pyfunction]
fn m2_duration_vocab_24<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, DURATION_QUARTERS_VOCAB[..NUM_VALID_DURATIONS].to_vec())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(m2_onset_mode_tables, m)?)?;
    m.add_function(wrap_pyfunction!(m2_valid_spelling_mask, m)?)?;
    m.add_function(wrap_pyfunction!(m2_seq_mean_f64, m)?)?;
    m.add_function(wrap_pyfunction!(m2_softmax_masked_rows, m)?)?;
    m.add_function(wrap_pyfunction!(m2_extract_note_grid_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(m2_decode_onsets_structured, m)?)?;
    m.add_function(wrap_pyfunction!(m2_resolve_negative_lead_effective_grid, m)?)?;
    m.add_function(wrap_pyfunction!(m2_decode_staves_viterbi, m)?)?;
    m.add_function(wrap_pyfunction!(m2_compute_duration_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(m2_compute_next_group_gaps, m)?)?;
    m.add_function(wrap_pyfunction!(m2_refine_durations_by_voice_lane, m)?)?;
    m.add_function(wrap_pyfunction!(m2_decode_durations_structured, m)?)?;
    m.add_function(wrap_pyfunction!(m2_unpack_voice_logits_to_lag_probs, m)?)?;
    m.add_function(wrap_pyfunction!(m2_static_chord_partitions, m)?)?;
    m.add_function(wrap_pyfunction!(m2_build_partition_meta, m)?)?;
    m.add_function(wrap_pyfunction!(m2_prepare_voice_edge_tables, m)?)?;
    m.add_function(wrap_pyfunction!(m2_assign_voices_structured, m)?)?;
    m.add_function(wrap_pyfunction!(m2_decode_durations_and_voices_coupled, m)?)?;
    m.add_function(wrap_pyfunction!(m2_decode_pitch_spelling_neural, m)?)?;
    m.add_function(wrap_pyfunction!(m2_plan_parsimony_windows, m)?)?;
    m.add_function(wrap_pyfunction!(m2_score_pass1_parsimony_from_windows, m)?)?;
    m.add_function(wrap_pyfunction!(m2_score_grid_parsimony_with_pass1, m)?)?;
    m.add_function(wrap_pyfunction!(m2_duration_vocab_24, m)?)?;
    Ok(())
}

//! PyO3 bindings for `score-features` (Model 1 & Model 2 symbolic feature encoders).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use score_domain::vocabulary::{
    M1_CLUSTER_PERIODICITY_LAGS, M1_GLOBAL_STRIDE, M1_GLOBAL_TOKENS, M1_WINDOW_FRAMES,
    M2_WINDOW_NOTES, NUM_IBI_BINS, NUM_IBI_BINS_55,
};
use score_domain::TimeSignature;
use score_features::m1::targets::build_model1_targets_with_bins;
use score_features::{
    compute_cluster_index_periodicity, compute_slow_comb_6,
    compute_stream_ioi_and_bt, encode_note_window_features, encode_note_window_features_for_grid,
    encode_piece_frames, encode_piece_frames_with_dim, extract_bm_rich_138,
    extract_event_clusters_window_v14, extract_global_context_frames,
    extract_global_context_frames_70, extract_note_grid_inputs, model1_global_slice_bounds,
    model1_window_slice_bounds, M1SummaryInput, MatrixF32, Model1Targets,
};

use crate::{extract_f64_1d, extract_notes, extract_pedals, to_py_err, NativeBeatGrid};

fn mat_to_pyarray2<'py>(py: Python<'py>, mat: MatrixF32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_vec(py, mat.data)
        .reshape((mat.rows, mat.cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<f32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_vec(py, data)
        .reshape((rows, cols))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn extract_f32_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f32).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f32).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f32).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<f32>>() {
        return Ok(seq);
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq.into_iter().map(|v| v as f32).collect());
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 1D numeric sequence/array"
    )))
}

fn extract_i32_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i32).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i32).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i32).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<i32>>() {
        return Ok(seq);
    }
    if let Ok(seq) = obj.extract::<Vec<i64>>() {
        return Ok(seq.into_iter().map(|v| v as i32).collect());
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 1D integer sequence/array"
    )))
}

fn extract_usize_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    let parse_isize = |v: isize| -> PyResult<usize> {
        usize::try_from(v)
            .map_err(|_| PyValueError::new_err(format!("{name} values must be non-negative, got {v}")))
    };
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| parse_isize(v as isize))
            .collect();
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| parse_isize(v as isize))
            .collect();
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, usize>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(seq) = obj.extract::<Vec<isize>>() {
        return seq.into_iter().map(parse_isize).collect();
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 1D integer sequence/array"
    )))
}

fn extract_matrix_f32(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<MatrixF32> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        let data: Vec<f32> = arr.as_array().iter().copied().collect();
        return MatrixF32::from_vec(data, shape[0], shape[1]).map_err(to_py_err);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let data: Vec<f32> = arr.as_array().iter().map(|&v| v as f32).collect();
        return MatrixF32::from_vec(data, shape[0], shape[1]).map_err(to_py_err);
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 2D float array"
    )))
}

fn inspect_2d_f32_shape(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let s = arr.shape();
        return Ok((s[0], s[1]));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let s = arr.shape();
        return Ok((s[0], s[1]));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 2D float array"
    )))
}

fn copy_2d_f32_window(
    obj: &Bound<'_, PyAny>,
    name: &str,
    expected_rows: usize,
    expected_cols: Option<usize>,
    src_lo: usize,
    dst_lo: usize,
    copy_len: usize,
    out_rows: usize,
) -> PyResult<(Vec<f32>, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        if shape[0] != expected_rows {
            return Err(PyValueError::new_err(format!(
                "{name} rows ({}) != expected ({expected_rows})",
                shape[0]
            )));
        }
        if let Some(ec) = expected_cols {
            if shape[1] != ec {
                return Err(PyValueError::new_err(format!(
                    "{name} cols ({}) != expected ({ec})",
                    shape[1]
                )));
            }
        }
        let cols = shape[1];
        let mut out = vec![0.0_f32; out_rows * cols];
        if copy_len > 0 {
            let view = arr.as_array();
            for i in 0..copy_len {
                let row = view.row(src_lo + i);
                let dst_row = &mut out[(dst_lo + i) * cols..(dst_lo + i + 1) * cols];
                if let Some(sl) = row.as_slice() {
                    dst_row.copy_from_slice(sl);
                } else {
                    for (j, &v) in row.iter().enumerate() {
                        dst_row[j] = v;
                    }
                }
            }
        }
        return Ok((out, cols));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape[0] != expected_rows {
            return Err(PyValueError::new_err(format!(
                "{name} rows ({}) != expected ({expected_rows})",
                shape[0]
            )));
        }
        if let Some(ec) = expected_cols {
            if shape[1] != ec {
                return Err(PyValueError::new_err(format!(
                    "{name} cols ({}) != expected ({ec})",
                    shape[1]
                )));
            }
        }
        let cols = shape[1];
        let mut out = vec![0.0_f32; out_rows * cols];
        if copy_len > 0 {
            let view = arr.as_array();
            for i in 0..copy_len {
                let row = view.row(src_lo + i);
                let dst_row = &mut out[(dst_lo + i) * cols..(dst_lo + i + 1) * cols];
                for (j, &v) in row.iter().enumerate() {
                    dst_row[j] = v as f32;
                }
            }
        }
        return Ok((out, cols));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 2D float array"
    )))
}

fn slice_1d_f32_window(
    obj: &Bound<'_, PyAny>,
    key: &str,
    expected_len: usize,
    src_lo: usize,
    dst_lo: usize,
    copy_len: usize,
    out_len: usize,
) -> PyResult<Vec<f32>> {
    let mut out = vec![0.0_f32; out_len];
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "targets_full['{key}'] length ({}) != expected ({expected_len})",
                arr.len()
            )));
        }
        if copy_len > 0 {
            let view = arr.as_array();
            if let Some(sl) = view.as_slice() {
                out[dst_lo..dst_lo + copy_len].copy_from_slice(&sl[src_lo..src_lo + copy_len]);
            } else {
                for i in 0..copy_len {
                    out[dst_lo + i] = view[src_lo + i];
                }
            }
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "targets_full['{key}'] length ({}) != expected ({expected_len})",
                arr.len()
            )));
        }
        if copy_len > 0 {
            let view = arr.as_array();
            for i in 0..copy_len {
                out[dst_lo + i] = view[src_lo + i] as f32;
            }
        }
        return Ok(out);
    }
    Err(PyValueError::new_err(format!(
        "targets_full['{key}'] must be a 1D float array"
    )))
}

fn slice_1d_i32_window(
    obj: &Bound<'_, PyAny>,
    key: &str,
    expected_len: usize,
    src_lo: usize,
    dst_lo: usize,
    copy_len: usize,
    out_len: usize,
) -> PyResult<Vec<i32>> {
    let mut out = vec![0_i32; out_len];
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "targets_full['{key}'] length ({}) != expected ({expected_len})",
                arr.len()
            )));
        }
        if copy_len > 0 {
            let view = arr.as_array();
            if let Some(sl) = view.as_slice() {
                out[dst_lo..dst_lo + copy_len].copy_from_slice(&sl[src_lo..src_lo + copy_len]);
            } else {
                for i in 0..copy_len {
                    out[dst_lo + i] = view[src_lo + i];
                }
            }
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "targets_full['{key}'] length ({}) != expected ({expected_len})",
                arr.len()
            )));
        }
        if copy_len > 0 {
            let view = arr.as_array();
            for i in 0..copy_len {
                out[dst_lo + i] = view[src_lo + i] as i32;
            }
        }
        return Ok(out);
    }
    Err(PyValueError::new_err(format!(
        "targets_full['{key}'] must be a 1D integer array"
    )))
}

fn extract_time_signatures(
    py: Python<'_>,
    seq: &Bound<'_, PyAny>,
) -> PyResult<Vec<(f64, TimeSignature, Option<i32>)>> {
    let attr_num = intern!(py, "numerator");
    let attr_den = intern!(py, "denominator");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let tup = item?;
        let t_sec: f64 = tup.get_item(0)?.extract()?;
        let ts_obj = tup.get_item(1)?;
        let ts = if let Ok((num, den)) = ts_obj.extract::<(i32, i32)>() {
            TimeSignature {
                numerator: num,
                denominator: den,
            }
        } else {
            TimeSignature {
                numerator: ts_obj.getattr(attr_num)?.extract()?,
                denominator: ts_obj.getattr(attr_den)?.extract()?,
            }
        };
        let ann_bpb: Option<i32> = tup.get_item(2)?.extract()?;
        out.push((t_sec, ts, ann_bpb));
    }
    Ok(out)
}

fn targets_to_pydict<'py>(py: Python<'py>, tgt: Model1Targets) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("event", PyArray1::from_vec(py, tgt.event))?;
    out.set_item("event_mask", PyArray1::from_vec(py, tgt.event_mask))?;
    out.set_item("subbeat", PyArray1::from_vec(py, tgt.subbeat))?;
    out.set_item("subbeat_mask", PyArray1::from_vec(py, tgt.subbeat_mask))?;
    out.set_item("subframe", PyArray1::from_vec(py, tgt.subframe))?;
    out.set_item("subframe_mask", PyArray1::from_vec(py, tgt.subframe_mask))?;
    out.set_item("ibi_pos", PyArray1::from_vec(py, tgt.ibi_pos))?;
    out.set_item("ibi_bin", PyArray1::from_vec(py, tgt.ibi_bin))?;
    out.set_item("ibi_mask", PyArray1::from_vec(py, tgt.ibi_mask))?;
    out.set_item("phase_sc", mat_to_pyarray2(py, tgt.phase_sc)?)?;
    out.set_item("phase_mask", PyArray1::from_vec(py, tgt.phase_mask))?;
    out.set_item("grouping", PyArray1::from_vec(py, tgt.grouping))?;
    out.set_item("written_ts", PyArray1::from_vec(py, tgt.written_ts))?;
    out.set_item("metre_mask", PyArray1::from_vec(py, tgt.metre_mask))?;
    out.set_item("ts_change", PyArray1::from_vec(py, tgt.ts_change))?;
    if let Some(soft) = tgt.ibi_soft {
        out.set_item("ibi_soft", mat_to_pyarray2(py, soft)?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (on_s, vel_s, num_frames, lo_w, hi_w, cluster_gap_sec=0.038))]
fn features_compute_stream_ioi_and_bt<'py>(
    py: Python<'py>,
    on_s: &Bound<'py, PyAny>,
    vel_s: &Bound<'py, PyAny>,
    num_frames: usize,
    lo_w: &Bound<'py, PyAny>,
    hi_w: &Bound<'py, PyAny>,
    cluster_gap_sec: f64,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
    let on_v = extract_f64_1d(on_s, "on_s")?;
    let vel_v = extract_f32_1d(vel_s, "vel_s")?;
    let lo_v = extract_usize_1d(lo_w, "lo_w")?;
    let hi_v = extract_usize_1d(hi_w, "hi_w")?;
    let (loc_ioi, loc_bt) = py
        .allow_threads(|| {
            compute_stream_ioi_and_bt(&on_v, &vel_v, num_frames, &lo_v, &hi_v, cluster_gap_sec)
        })
        .map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, loc_ioi), PyArray1::from_vec(py, loc_bt)))
}

#[pyfunction]
#[pyo3(signature = (g_t, g_max_vel, g_lo_pit, next_ioi, med_g_ioi, frame_times, num_lags=M1_CLUSTER_PERIODICITY_LAGS))]
#[allow(clippy::too_many_arguments)]
fn features_compute_cluster_index_periodicity<'py>(
    py: Python<'py>,
    g_t: &Bound<'py, PyAny>,
    g_max_vel: &Bound<'py, PyAny>,
    g_lo_pit: &Bound<'py, PyAny>,
    next_ioi: &Bound<'py, PyAny>,
    med_g_ioi: &Bound<'py, PyAny>,
    frame_times: &Bound<'py, PyAny>,
    num_lags: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let gt_v = extract_f64_1d(g_t, "g_t")?;
    let vel_v = extract_f32_1d(g_max_vel, "g_max_vel")?;
    let pit_v = extract_f64_1d(g_lo_pit, "g_lo_pit")?;
    let next_v = extract_f64_1d(next_ioi, "next_ioi")?;
    let med_v = extract_f64_1d(med_g_ioi, "med_g_ioi")?;
    let ft_v = extract_f64_1d(frame_times, "frame_times")?;
    let mat = py
        .allow_threads(|| {
            compute_cluster_index_periodicity(
                &gt_v, &vel_v, &pit_v, &next_v, &med_v, &ft_v, num_lags,
            )
        })
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, mat)
}

#[pyfunction]
#[pyo3(signature = (notes, pedals=None, offset_semantics=0.0, has_pedal_channel=true, total_duration_sec=None, include_cluster_periodicity=false))]
fn features_encode_piece_frames<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    has_pedal_channel: bool,
    total_duration_sec: Option<f64>,
    include_cluster_periodicity: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let mat = py.allow_threads(|| {
        encode_piece_frames(
            &n_vec,
            &p_vec,
            offset_semantics,
            has_pedal_channel,
            total_duration_sec,
            include_cluster_periodicity,
        )
    });
    mat_to_pyarray2(py, mat)
}

#[pyfunction]
#[pyo3(signature = (num_frames, beats_sec, downbeats_sec, beat_types, time_signatures, compute_ibi_soft=true, num_ibi_bins=NUM_IBI_BINS))]
fn features_build_model1_targets<'py>(
    py: Python<'py>,
    num_frames: usize,
    beats_sec: &Bound<'py, PyAny>,
    downbeats_sec: &Bound<'py, PyAny>,
    beat_types: Vec<String>,
    time_signatures: &Bound<'py, PyAny>,
    compute_ibi_soft: bool,
    num_ibi_bins: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if !matches!(num_ibi_bins, NUM_IBI_BINS | NUM_IBI_BINS_55) {
        return Err(PyValueError::new_err(format!(
            "num_ibi_bins must be {NUM_IBI_BINS} or {NUM_IBI_BINS_55}, got {num_ibi_bins}"
        )));
    }
    let b_vec = extract_f64_1d(beats_sec, "beats_sec")?;
    let db_vec = extract_f64_1d(downbeats_sec, "downbeats_sec")?;
    let ts_vec = extract_time_signatures(py, time_signatures)?;
    let tgts = py
        .allow_threads(|| {
            build_model1_targets_with_bins(
                num_frames,
                &b_vec,
                &db_vec,
                &beat_types,
                &ts_vec,
                compute_ibi_soft,
                num_ibi_bins,
            )
        })
        .map_err(to_py_err)?;
    targets_to_pydict(py, tgts)
}

type SliceWindowPyTuple<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Option<Bound<'py, PyDict>>,
);

#[pyfunction]
#[pyo3(signature = (x_full, targets_full=None, start_frame=0, window_frames=M1_WINDOW_FRAMES))]
fn features_slice_model1_window<'py>(
    py: Python<'py>,
    x_full: &Bound<'py, PyAny>,
    targets_full: Option<&Bound<'py, PyDict>>,
    start_frame: isize,
    window_frames: usize,
) -> PyResult<SliceWindowPyTuple<'py>> {
    let (total_f, feat_dim) = inspect_2d_f32_shape(x_full, "x_full")?;
    let tok_total = match targets_full {
        Some(d) => {
            let grp_obj = d
                .get_item("grouping")?
                .ok_or_else(|| PyValueError::new_err("targets_full must contain 'grouping'"))?;
            if let Ok(a) = grp_obj.extract::<PyReadonlyArray1<'_, i32>>() {
                a.len()
            } else if let Ok(a) = grp_obj.extract::<PyReadonlyArray1<'_, i64>>() {
                a.len()
            } else {
                return Err(PyValueError::new_err(
                    "targets_full['grouping'] must be a 1D integer array",
                ));
            }
        }
        None => 0,
    };

    let b = model1_window_slice_bounds(total_f, tok_total, start_frame, window_frames);
    let (x_win_data, _) = copy_2d_f32_window(
        x_full,
        "x_full",
        total_f,
        Some(feat_dim),
        b.src_lo,
        b.dst_lo,
        b.copy_len,
        window_frames,
    )?;
    let mut valid_mask = vec![0.0_f32; window_frames];
    if b.copy_len > 0 {
        valid_mask[b.dst_lo..b.dst_lo + b.copy_len].fill(1.0);
    }

    let py_t = match targets_full {
        Some(d) => {
            let out = PyDict::new(py);
            let copy_i32 = |key: &str| -> PyResult<Vec<i32>> {
                match d.get_item(key)? {
                    Some(v) => slice_1d_i32_window(
                        &v,
                        key,
                        total_f,
                        b.src_lo,
                        b.dst_lo,
                        b.copy_len,
                        window_frames,
                    ),
                    None => Ok(vec![0_i32; window_frames]),
                }
            };
            let copy_f32 = |key: &str| -> PyResult<Vec<f32>> {
                match d.get_item(key)? {
                    Some(v) => slice_1d_f32_window(
                        &v,
                        key,
                        total_f,
                        b.src_lo,
                        b.dst_lo,
                        b.copy_len,
                        window_frames,
                    ),
                    None => Ok(vec![0.0_f32; window_frames]),
                }
            };

            out.set_item("event", PyArray1::from_vec(py, copy_i32("event")?))?;
            out.set_item("event_mask", PyArray1::from_vec(py, copy_f32("event_mask")?))?;
            out.set_item("subbeat", PyArray1::from_vec(py, copy_f32("subbeat")?))?;
            out.set_item("subbeat_mask", PyArray1::from_vec(py, copy_f32("subbeat_mask")?))?;
            out.set_item("subframe", PyArray1::from_vec(py, copy_f32("subframe")?))?;
            out.set_item("subframe_mask", PyArray1::from_vec(py, copy_f32("subframe_mask")?))?;
            out.set_item("ibi_pos", PyArray1::from_vec(py, copy_f32("ibi_pos")?))?;
            out.set_item("ibi_bin", PyArray1::from_vec(py, copy_i32("ibi_bin")?))?;
            out.set_item("ibi_mask", PyArray1::from_vec(py, copy_f32("ibi_mask")?))?;
            let phase_data = match d.get_item("phase_sc")? {
                Some(v) => {
                    copy_2d_f32_window(
                        &v,
                        "targets_full['phase_sc']",
                        total_f,
                        Some(2),
                        b.src_lo,
                        b.dst_lo,
                        b.copy_len,
                        window_frames,
                    )?
                    .0
                }
                None => vec![0.0_f32; window_frames * 2],
            };
            out.set_item("phase_sc", vec_to_pyarray2(py, phase_data, window_frames, 2)?)?;
            out.set_item("phase_mask", PyArray1::from_vec(py, copy_f32("phase_mask")?))?;

            if let Some(v) = d.get_item("ibi_soft")? {
                let (soft_data, soft_cols) = copy_2d_f32_window(
                    &v,
                    "targets_full['ibi_soft']",
                    total_f,
                    None,
                    b.src_lo,
                    b.dst_lo,
                    b.copy_len,
                    window_frames,
                )?;
                out.set_item(
                    "ibi_soft",
                    vec_to_pyarray2(py, soft_data, window_frames, soft_cols)?,
                )?;
            }

            let copy_tok_i32 = |key: &str| -> PyResult<Vec<i32>> {
                let obj = d
                    .get_item(key)?
                    .ok_or_else(|| PyValueError::new_err(format!("targets_full must contain '{key}'")))?;
                slice_1d_i32_window(
                    &obj,
                    key,
                    tok_total,
                    b.tok_src_lo,
                    b.tok_dst_lo,
                    b.tok_len,
                    b.tok_win,
                )
            };
            let copy_tok_f32 = |key: &str| -> PyResult<Vec<f32>> {
                let obj = d
                    .get_item(key)?
                    .ok_or_else(|| PyValueError::new_err(format!("targets_full must contain '{key}'")))?;
                slice_1d_f32_window(
                    &obj,
                    key,
                    tok_total,
                    b.tok_src_lo,
                    b.tok_dst_lo,
                    b.tok_len,
                    b.tok_win,
                )
            };

            out.set_item("grouping", PyArray1::from_vec(py, copy_tok_i32("grouping")?))?;
            out.set_item("written_ts", PyArray1::from_vec(py, copy_tok_i32("written_ts")?))?;
            out.set_item("metre_mask", PyArray1::from_vec(py, copy_tok_f32("metre_mask")?))?;
            out.set_item("ts_change", PyArray1::from_vec(py, copy_tok_f32("ts_change")?))?;
            Some(out)
        }
        None => None,
    };

    Ok((
        vec_to_pyarray2(py, x_win_data, window_frames, feat_dim)?,
        PyArray1::from_vec(py, valid_mask),
        py_t,
    ))
}

#[pyfunction]
#[pyo3(signature = (x_full, stride=M1_GLOBAL_STRIDE))]
fn features_extract_global_context_frames<'py>(
    py: Python<'py>,
    x_full: &Bound<'py, PyAny>,
    stride: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let x_mat = extract_matrix_f32(x_full, "x_full")?;
    let g = py
        .allow_threads(|| extract_global_context_frames(&x_mat, stride))
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, g)
}

#[pyfunction]
#[pyo3(signature = (g_full, local_start_frame, window_frames=M1_WINDOW_FRAMES, global_tokens=M1_GLOBAL_TOKENS, global_stride=M1_GLOBAL_STRIDE))]
fn features_slice_model1_global_window<'py>(
    py: Python<'py>,
    g_full: &Bound<'py, PyAny>,
    local_start_frame: isize,
    window_frames: usize,
    global_tokens: usize,
    global_stride: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>)> {
    let (total_g, cols_g, is_1d_empty) =
        if let Ok(arr1) = g_full.extract::<PyReadonlyArray1<'_, f32>>() {
            if arr1.len() == 0 {
                (0, 0, true)
            } else {
                return Err(PyValueError::new_err(
                    "g_full must be a 2D float array (or empty 1D array)",
                ));
            }
        } else {
            let (r, c) = inspect_2d_f32_shape(g_full, "g_full")?;
            (r, c, false)
        };

    let b = model1_global_slice_bounds(
        total_g,
        cols_g,
        local_start_frame,
        window_frames,
        global_tokens,
        global_stride,
    )
    .map_err(to_py_err)?;

    let xg_data = if is_1d_empty || b.copy_len == 0 {
        vec![0.0_f32; global_tokens * b.d_g]
    } else {
        copy_2d_f32_window(
            g_full,
            "g_full",
            total_g,
            Some(b.d_g),
            b.src_lo,
            b.dst_lo,
            b.copy_len,
            global_tokens,
        )?
        .0
    };
    let mut gm = vec![0.0_f32; global_tokens];
    if b.copy_len > 0 {
        gm[b.dst_lo..b.dst_lo + b.copy_len].fill(1.0);
    }

    Ok((
        vec_to_pyarray2(py, xg_data, global_tokens, b.d_g)?,
        PyArray1::from_vec(py, gm),
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, beat_positions, beat_in_bar, local_ibis, pulse_grouping_ids, quarters_per_beat, grid_confidence, offset_semantics=0.0, window_size=M2_WINDOW_NOTES))]
#[allow(clippy::too_many_arguments)]
fn features_encode_note_window_features<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    beat_positions: &Bound<'py, PyAny>,
    beat_in_bar: &Bound<'py, PyAny>,
    local_ibis: &Bound<'py, PyAny>,
    pulse_grouping_ids: &Bound<'py, PyAny>,
    quarters_per_beat: &Bound<'py, PyAny>,
    grid_confidence: &Bound<'py, PyAny>,
    offset_semantics: f64,
    window_size: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>)> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let bp_v = extract_f64_1d(beat_positions, "beat_positions")?;
    let bib_v = extract_f64_1d(beat_in_bar, "beat_in_bar")?;
    let ibi_v = extract_f64_1d(local_ibis, "local_ibis")?;
    let gid_v = extract_i32_1d(pulse_grouping_ids, "pulse_grouping_ids")?;
    let qpb_v = extract_f64_1d(quarters_per_beat, "quarters_per_beat")?;
    let conf_v = extract_f64_1d(grid_confidence, "grid_confidence")?;

    let out = py
        .allow_threads(|| {
            encode_note_window_features(
                &n_vec,
                &p_vec,
                &bp_v,
                &bib_v,
                &ibi_v,
                &gid_v,
                &qpb_v,
                &conf_v,
                offset_semantics,
                window_size,
            )
        })
        .map_err(to_py_err)?;
    Ok((
        mat_to_pyarray2(py, out.features)?,
        PyArray1::from_vec(py, out.mask),
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, grid, offset_semantics=0.0, window_size=M2_WINDOW_NOTES))]
fn features_encode_note_window_features_for_grid<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    grid: &NativeBeatGrid,
    offset_semantics: f64,
    window_size: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>)> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let out = py
        .allow_threads(|| {
            encode_note_window_features_for_grid(
                &n_vec,
                &p_vec,
                &grid.inner,
                offset_semantics,
                window_size,
            )
        })
        .map_err(to_py_err)?;
    Ok((
        mat_to_pyarray2(py, out.features)?,
        PyArray1::from_vec(py, out.mask),
    ))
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
fn features_extract_note_grid_inputs<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    grid: &NativeBeatGrid,
) -> PyResult<NoteGridInputsPyTuple<'py>> {
    let n_vec = extract_notes(py, notes)?;
    let inp = py.allow_threads(|| extract_note_grid_inputs(&n_vec, &grid.inner));
    Ok((
        PyArray1::from_vec(py, inp.beat_positions),
        PyArray1::from_vec(py, inp.beat_in_bar),
        PyArray1::from_vec(py, inp.local_ibis),
        PyArray1::from_vec(py, inp.pulse_grouping_ids),
        PyArray1::from_vec(py, inp.quarters_per_beat),
        PyArray1::from_vec(py, inp.grid_confidence),
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, feature_dim, *, offset_semantics=0.0, has_pedal_channel=true, total_duration_sec=None))]
fn features_encode_piece_frames_with_dim<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    feature_dim: usize,
    offset_semantics: f64,
    has_pedal_channel: bool,
    total_duration_sec: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let mat = py
        .allow_threads(|| {
            encode_piece_frames_with_dim(
                &n_vec,
                &p_vec,
                offset_semantics,
                has_pedal_channel,
                total_duration_sec,
                feature_dim,
            )
        })
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, mat)
}

#[pyfunction]
fn features_compute_slow_comb_6<'py>(
    py: Python<'py>,
    x_frames: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let x = extract_matrix_f32(x_frames, "x_frames")?;
    let mat = py
        .allow_threads(|| compute_slow_comb_6(&x))
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, mat)
}

#[pyfunction]
#[pyo3(signature = (x_full_290, *, stride=M1_GLOBAL_STRIDE))]
fn features_extract_global_context_frames_70<'py>(
    py: Python<'py>,
    x_full_290: &Bound<'py, PyAny>,
    stride: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let x = extract_matrix_f32(x_full_290, "x_full_290")?;
    let mat = py
        .allow_threads(|| extract_global_context_frames_70(&x, stride))
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, mat)
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, *, local_start_sec, valid_frames, max_events, gap_sec=0.030))]
fn features_extract_event_clusters_window_v14<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    local_start_sec: f64,
    valid_frames: usize,
    max_events: usize,
    gap_sec: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    usize,
    usize,
    bool,
)> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let out = py
        .allow_threads(|| {
            extract_event_clusters_window_v14(
                &n_vec,
                &p_vec,
                local_start_sec,
                valid_frames,
                max_events,
                gap_sec,
            )
        })
        .map_err(to_py_err)?;
    Ok((
        mat_to_pyarray2(py, out.ev_feats)?,
        PyArray1::from_vec(py, out.ev_times),
        PyArray1::from_vec(py, out.ev_mask),
        out.raw_count,
        out.kept_count,
        out.overflow,
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, beats_sec, *, m1_preds=None, start_beat_index=0, total_piece_beats=None))]
fn features_extract_bm_rich_138<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    beats_sec: &Bound<'py, PyAny>,
    m1_preds: Option<&Bound<'py, PyAny>>,
    start_beat_index: usize,
    total_piece_beats: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let b_vec = extract_f64_1d(beats_sec, "beats_sec")?;

    // Optional M1 summary dict (same schema as features_extract_beat_sync_features).
    let mut ev_p_opt: Option<(Vec<f32>, usize, usize)> = None;
    let mut grp_opt: Option<(Vec<f32>, usize, usize)> = None;
    let mut wts_opt: Option<(Vec<f32>, usize, usize)> = None;
    let mut sb_opt: Option<Vec<f32>> = None;
    let mut ibi_opt: Option<(Vec<f32>, usize, usize)> = None;
    let mut chg_opt: Option<Vec<f32>> = None;
    let mut origin = 0.0_f64;
    let has_m1 = match m1_preds {
        Some(obj) if !obj.is_none() => {
            let d = obj.downcast::<PyDict>()?;
            if let Some(v) = d.get_item(intern!(py, "event_probs"))? {
                let m = extract_matrix_f32(&v, "event_probs")?;
                ev_p_opt = Some((m.data, m.rows, m.cols));
            }
            if let Some(v) = d.get_item(intern!(py, "grouping_logits"))? {
                let m = extract_matrix_f32(&v, "grouping_logits")?;
                grp_opt = Some((m.data, m.rows, m.cols));
            }
            if let Some(v) = d.get_item(intern!(py, "written_ts_logits"))? {
                let m = extract_matrix_f32(&v, "written_ts_logits")?;
                wts_opt = Some((m.data, m.rows, m.cols));
            }
            if let Some(v) = d.get_item(intern!(py, "subbeat_probs"))? {
                sb_opt = Some(extract_f32_1d(&v, "subbeat_probs")?);
            }
            if let Some(v) = d.get_item(intern!(py, "ibi_probs"))? {
                let m = extract_matrix_f32(&v, "ibi_probs")?;
                ibi_opt = Some((m.data, m.rows, m.cols));
            }
            if let Some(v) = d.get_item(intern!(py, "ts_change_probs"))? {
                chg_opt = Some(extract_f32_1d(&v, "ts_change_probs")?);
            }
            if let Some(v) = d.get_item(intern!(py, "timeline_origin_sec"))? {
                if let Ok(arr) = v.extract::<PyReadonlyArray1<'_, f64>>() {
                    origin = *arr.as_array().first().unwrap_or(&0.0);
                } else {
                    origin = v.extract::<f64>().unwrap_or(0.0);
                }
            }
            true
        }
        _ => false,
    };

    let m1_view = if has_m1 {
        Some(M1SummaryInput {
            event_probs: ev_p_opt.as_ref().map(|(d, r, c)| (d.as_slice(), *r, *c)),
            grouping_logits: grp_opt.as_ref().map(|(d, r, c)| (d.as_slice(), *r, *c)),
            written_ts_logits: wts_opt.as_ref().map(|(d, r, c)| (d.as_slice(), *r, *c)),
            subbeat_probs: sb_opt.as_deref(),
            ibi_probs: ibi_opt.as_ref().map(|(d, r, c)| (d.as_slice(), *r, *c)),
            ts_change_probs: chg_opt.as_deref(),
            timeline_origin_sec: origin,
        })
    } else {
        None
    };

    let mat = py
        .allow_threads(|| {
            extract_bm_rich_138(
                &n_vec,
                &p_vec,
                &b_vec,
                m1_view.as_ref(),
                start_beat_index,
                total_piece_beats,
            )
        })
        .map_err(to_py_err)?;
    mat_to_pyarray2(py, mat)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(features_compute_stream_ioi_and_bt, m)?)?;
    m.add_function(wrap_pyfunction!(features_compute_cluster_index_periodicity, m)?)?;
    m.add_function(wrap_pyfunction!(features_encode_piece_frames, m)?)?;
    m.add_function(wrap_pyfunction!(features_encode_piece_frames_with_dim, m)?)?;
    m.add_function(wrap_pyfunction!(features_compute_slow_comb_6, m)?)?;
    m.add_function(wrap_pyfunction!(features_build_model1_targets, m)?)?;
    m.add_function(wrap_pyfunction!(features_slice_model1_window, m)?)?;
    m.add_function(wrap_pyfunction!(features_extract_global_context_frames, m)?)?;
    m.add_function(wrap_pyfunction!(features_extract_global_context_frames_70, m)?)?;
    m.add_function(wrap_pyfunction!(features_slice_model1_global_window, m)?)?;
    m.add_function(wrap_pyfunction!(features_extract_event_clusters_window_v14, m)?)?;
    m.add_function(wrap_pyfunction!(features_extract_bm_rich_138, m)?)?;
    m.add_function(wrap_pyfunction!(features_encode_note_window_features, m)?)?;
    m.add_function(wrap_pyfunction!(
        features_encode_note_window_features_for_grid,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(features_extract_note_grid_inputs, m)?)?;
    Ok(())
}

//! PyO3 bindings for BeatMetre deterministic features, refiner, octave repair, and Model 2 reranking.

use std::collections::{BTreeMap, BTreeSet};

use numpy::{
    IxDyn, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::locks::UserOverrideLock;
use score_domain::metre::MetreSegment;
use score_domain::numeric::cmp_f64_numpy;
use score_domain::vocabulary::{
    BM_FEATURE_DIM, M1_STRIDE, M2_WINDOW_NOTES, NUM_IBI_BINS, NUM_WRITTEN_TS,
};
use score_features::{
    bidirectional_lag_cosine, extract_beat_sync_features, fill_m1_summary_features,
    normalize_timeline_origin_sec, plan_beat_metre_windows, softmax_rows_f64_to_f32,
    stitch_beat_metre_predictions, M1SummaryInput, MatrixF32,
};
use score_rhythm::{
    aggregate_candidate_window_metrics, beat_sequence_key, build_qpb_scale_candidates,
    compute_beat_metre_candidate_score, compute_model2_grid_metrics_from_logits,
    contiguous_bar_runs, decode_octave_viterbi_and_locks, detect_disputed_time_span,
    detect_qpb_scale_direction, extract_beat_ts_change_peaks, extract_local_beat_onset_stats,
    extract_mean_written_ts_log_probs, grid_written_ts_log_prior, has_finite_scale_evidence,
    parse_scale_probs, refine_grid_with_beat_metre, refine_metre_boundaries_locally,
    repair_grid_local_octaves_two_pass, rerank_beatgrids_with_model2,
    resolve_comparable_dp_norms, resolve_downbeat_log_probs,
    score_candidate_grid_with_beat_metre,
    select_best_written_scale_sibling, select_disputed_note_windows, select_qpb_scale_candidate,
    select_representative_note_windows, BeatMetrePredsView, BeatMetreRefinerConfig,
    DisputedGridRef, LocalBeatOnsetStats, M1PriorInputs, M1RefinerInputs, Model1WrittenTsSummary,
    Model2GridMetrics, NotePedalWindow, QpbScaleCandidate, QpbScaleDirection,
    QpbScaleRepairConfig, ReconcilerConfig, ReconcilerError, RerankCandidate, RerankConfig,
};

fn domain_err(err: score_domain::ScoreError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn rhythm_err(err: ReconcilerError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn extract_f32_1d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f32).collect());
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float32")?))?;
    let arr: PyReadonlyArray1<'_, f32> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D float array")))?;
    Ok(arr.as_array().iter().copied().collect())
}

fn extract_f32_2d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<f32>, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let sh = arr.shape();
        return Ok((arr.as_array().iter().copied().collect(), sh[0], sh[1]));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = arr.shape();
        return Ok((arr.as_array().iter().map(|&v| v as f32).collect(), sh[0], sh[1]));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float32")?))?;
    let arr: PyReadonlyArray2<'_, f32> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D float array")))?;
    let sh = arr.shape();
    Ok((arr.as_array().iter().copied().collect(), sh[0], sh[1]))
}

fn extract_f64_1d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq);
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr: PyReadonlyArray1<'_, f64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D float array")))?;
    Ok(arr.as_array().iter().copied().collect())
}

fn extract_f64_2d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<f64>, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = arr.shape();
        return Ok((arr.as_array().iter().copied().collect(), sh[0], sh[1]));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let sh = arr.shape();
        return Ok((arr.as_array().iter().map(|&v| v as f64).collect(), sh[0], sh[1]));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr: PyReadonlyArray2<'_, f64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D float array")))?;
    let sh = arr.shape();
    Ok((arr.as_array().iter().copied().collect(), sh[0], sh[1]))
}

fn extract_i64_1d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<i64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i64).collect());
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("int64")?))?;
    let arr: PyReadonlyArray1<'_, i64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D integer array")))?;
    Ok(arr.as_array().iter().copied().collect())
}

fn mapping_get<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        return Ok(dict.get_item(key)?.filter(|v| !v.is_none()));
    }
    match obj.call_method1("get", (key,)) {
        Ok(val) => {
            if val.is_none() {
                Ok(None)
            } else {
                Ok(Some(val))
            }
        }
        Err(_) => Ok(None),
    }
}

fn extract_m1_origin(py: Python<'_>, m1_obj: &Bound<'_, PyAny>) -> f64 {
    let raw = mapping_get(m1_obj, "timeline_origin_sec")
        .ok()
        .flatten()
        .or_else(|| mapping_get(m1_obj, "trim_offset_sec").ok().flatten());
    let Some(val_obj) = raw else {
        return 0.0;
    };
    if let Ok(v) = val_obj.extract::<f64>() {
        return normalize_timeline_origin_sec(Some(v));
    }
    if let Ok(np) = py.import("numpy") {
        if let Ok(f64_dt) = np.getattr("float64") {
            if let Ok(arr_obj) = np.call_method1("asarray", (&val_obj, f64_dt)) {
                if let Ok(flat) = arr_obj.call_method1("reshape", (-1,)) {
                    if let Ok(first) = flat.get_item(0) {
                        if let Ok(v) = first.extract::<f64>() {
                            return normalize_timeline_origin_sec(Some(v));
                        }
                    }
                }
            }
        }
    }
    0.0
}

struct OwnedM1SummaryBuffers {
    event_probs: Option<(Vec<f32>, usize, usize)>,
    grouping_logits: Option<(Vec<f32>, usize, usize)>,
    written_ts_logits: Option<(Vec<f32>, usize, usize)>,
    subbeat_probs: Option<Vec<f32>>,
    ibi_probs: Option<(Vec<f32>, usize, usize)>,
    ts_change_probs: Option<Vec<f32>>,
    timeline_origin_sec: f64,
}

impl OwnedM1SummaryBuffers {
    fn from_py(py: Python<'_>, m1_obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Self>> {
        let Some(obj) = m1_obj else {
            return Ok(None);
        };
        if obj.is_none() {
            return Ok(None);
        }
        let event_probs = match mapping_get(obj, "event_probs")? {
            Some(v) => Some(extract_f32_2d_any(py, &v, "event_probs")?),
            None => None,
        };
        let grouping_logits = match mapping_get(obj, "grouping_logits")? {
            Some(v) => Some(extract_f32_2d_any(py, &v, "grouping_logits")?),
            None => None,
        };
        let written_ts_logits = match mapping_get(obj, "written_ts_logits")? {
            Some(v) => Some(extract_f32_2d_any(py, &v, "written_ts_logits")?),
            None => None,
        };
        let subbeat_probs = match mapping_get(obj, "subbeat_probs")? {
            Some(v) => Some(extract_f32_1d_any(py, &v, "subbeat_probs")?),
            None => None,
        };
        let ibi_probs = match mapping_get(obj, "ibi_probs")? {
            Some(v) => Some(extract_f32_2d_any(py, &v, "ibi_probs")?),
            None => None,
        };
        let ts_change_probs = match mapping_get(obj, "ts_change_probs")? {
            Some(v) => Some(extract_f32_1d_any(py, &v, "ts_change_probs")?),
            None => None,
        };
        let timeline_origin_sec = extract_m1_origin(py, obj);
        Ok(Some(Self {
            event_probs,
            grouping_logits,
            written_ts_logits,
            subbeat_probs,
            ibi_probs,
            ts_change_probs,
            timeline_origin_sec,
        }))
    }

    fn as_input(&self) -> M1SummaryInput<'_> {
        M1SummaryInput {
            event_probs: self.event_probs.as_ref().map(|(v, r, c)| (v.as_slice(), *r, *c)),
            grouping_logits: self
                .grouping_logits
                .as_ref()
                .map(|(v, r, c)| (v.as_slice(), *r, *c)),
            written_ts_logits: self
                .written_ts_logits
                .as_ref()
                .map(|(v, r, c)| (v.as_slice(), *r, *c)),
            subbeat_probs: self.subbeat_probs.as_deref(),
            ibi_probs: self.ibi_probs.as_ref().map(|(v, r, c)| (v.as_slice(), *r, *c)),
            ts_change_probs: self.ts_change_probs.as_deref(),
            timeline_origin_sec: self.timeline_origin_sec,
        }
    }
}

struct OwnedBmPreds {
    n_beats: usize,
    downbeat_logits: Option<Vec<f64>>,
    downbeat_probs: Option<Vec<f64>>,
    grouping_logits: Option<(Vec<f64>, usize)>,
    grouping_probs: Option<(Vec<f64>, usize)>,
    written_ts_logits: Option<(Vec<f64>, usize)>,
    written_ts_probs: Option<(Vec<f64>, usize)>,
    octave_logits: Option<(Vec<f64>, usize)>,
    octave_probs: Option<(Vec<f64>, usize)>,
}

impl OwnedBmPreds {
    fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let downbeat_logits = match mapping_get(obj, "downbeat_logits")? {
            Some(v) => Some(extract_f64_1d_any(py, &v, "downbeat_logits")?),
            None => None,
        };
        let downbeat_probs = match mapping_get(obj, "downbeat_probs")? {
            Some(v) => Some(extract_f64_1d_any(py, &v, "downbeat_probs")?),
            None => None,
        };
        let mut grouping_logits = None;
        if let Some(v) = mapping_get(obj, "grouping_logits")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "grouping_logits") {
                grouping_logits = Some((buf, c));
            }
        }
        let mut grouping_probs = None;
        if let Some(v) = mapping_get(obj, "grouping_probs")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "grouping_probs") {
                grouping_probs = Some((buf, c));
            }
        }
        let mut written_ts_logits = None;
        if let Some(v) = mapping_get(obj, "written_ts_logits")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "written_ts_logits") {
                written_ts_logits = Some((buf, c));
            }
        }
        let mut written_ts_probs = None;
        if let Some(v) = mapping_get(obj, "written_ts_probs")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "written_ts_probs") {
                written_ts_probs = Some((buf, c));
            }
        }
        let mut octave_logits = None;
        if let Some(v) = mapping_get(obj, "octave_logits")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "octave_logits") {
                octave_logits = Some((buf, c));
            }
        }
        let mut octave_probs = None;
        if let Some(v) = mapping_get(obj, "octave_probs")? {
            if let Ok((buf, _r, c)) = extract_f64_2d_any(py, &v, "octave_probs") {
                octave_probs = Some((buf, c));
            }
        }
        let n_beats = downbeat_logits
            .as_ref()
            .map(Vec::len)
            .or_else(|| downbeat_probs.as_ref().map(Vec::len))
            .unwrap_or(0);
        Ok(Self {
            n_beats,
            downbeat_logits,
            downbeat_probs,
            grouping_logits,
            grouping_probs,
            written_ts_logits,
            written_ts_probs,
            octave_logits,
            octave_probs,
        })
    }

    fn as_view(&self) -> BeatMetrePredsView<'_> {
        BeatMetrePredsView {
            n_beats: self.n_beats,
            downbeat_logits: self.downbeat_logits.as_deref(),
            downbeat_probs: self.downbeat_probs.as_deref(),
            grouping_logits: self
                .grouping_logits
                .as_ref()
                .map(|(v, c)| (v.as_slice(), *c)),
            grouping_probs: self
                .grouping_probs
                .as_ref()
                .map(|(v, c)| (v.as_slice(), *c)),
            written_ts_logits: self
                .written_ts_logits
                .as_ref()
                .map(|(v, c)| (v.as_slice(), *c)),
            written_ts_probs: self
                .written_ts_probs
                .as_ref()
                .map(|(v, c)| (v.as_slice(), *c)),
            octave_logits: self.octave_logits.as_ref().map(|(v, c)| (v.as_slice(), *c)),
            octave_probs: self.octave_probs.as_ref().map(|(v, c)| (v.as_slice(), *c)),
        }
    }
}

struct OwnedM1RefinerBuffers {
    ts_change_probs: Option<Vec<f64>>,
    n_event_frames: Option<usize>,
    written_ts_logits: Option<(Vec<f64>, usize, usize)>,
    timeline_origin_sec: f64,
}

impl OwnedM1RefinerBuffers {
    fn from_py(py: Python<'_>, obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(obj) = obj_opt.filter(|o| !o.is_none()) else {
            return Ok(Self {
                ts_change_probs: None,
                n_event_frames: None,
                written_ts_logits: None,
                timeline_origin_sec: 0.0,
            });
        };
        let ts_change_probs = match mapping_get(obj, "ts_change_probs")? {
            Some(v) => Some(extract_f64_1d_any(py, &v, "ts_change_probs")?),
            None => None,
        };
        let n_event_frames = mapping_get(obj, "event_probs")?
            .and_then(|v| v.len().ok())
            .filter(|&n| n > 0);
        let written_ts_logits = match mapping_get(obj, "written_ts_logits")? {
            Some(v) => {
                if let Ok((buf, r, c)) = extract_f64_2d_any(py, &v, "written_ts_logits") {
                    if r > 0 && c > 0 {
                        Some((buf, r, c))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            None => None,
        };
        let timeline_origin_sec = extract_m1_origin(py, obj);
        Ok(Self {
            ts_change_probs,
            n_event_frames,
            written_ts_logits,
            timeline_origin_sec,
        })
    }

    fn as_refiner_input(&self) -> M1RefinerInputs<'_> {
        M1RefinerInputs {
            ts_change_probs: self.ts_change_probs.as_deref(),
            n_event_frames: self.n_event_frames,
            written_ts_logits: self
                .written_ts_logits
                .as_ref()
                .map(|(v, r, c)| (v.as_slice(), *r, *c)),
            timeline_origin_sec: self.timeline_origin_sec,
        }
    }

    fn as_prior_input(&self) -> M1PriorInputs<'_> {
        M1PriorInputs {
            written_ts_logits: self
                .written_ts_logits
                .as_ref()
                .map(|(v, r, c)| (v.as_slice(), *r, *c)),
            n_event_frames: self.n_event_frames,
            timeline_origin_sec: Some(self.timeline_origin_sec),
        }
    }
}

fn extract_py_grid(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(BeatGridV2, Option<String>)> {
    let mut hyp_kind: Option<String> = None;
    let mut inner = if let Ok(nbg) = obj.extract::<PyRef<'_, crate::NativeBeatGrid>>() {
        nbg.inner.clone()
    } else if obj.hasattr("_ensure_native")? {
        let nat = obj.call_method0("_ensure_native")?;
        let nbg = nat.extract::<PyRef<'_, crate::NativeBeatGrid>>()?;
        nbg.inner.clone()
    } else {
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
        BeatGridV2::new(
            beats_sec,
            downbeat_indices,
            segs,
            pickup_beats,
            tempo_bpm_median,
            beat_confidences,
            parsed_locks,
            BTreeMap::new(),
        )
    };
    if let Ok(dbg_obj) = obj.getattr("debug") {
        if let Ok(dbg_dict) = dbg_obj.downcast::<PyDict>() {
            if let Ok(Some(hk)) = dbg_dict.get_item("hypothesis_kind") {
                if let Ok(s) = hk.extract::<String>() {
                    hyp_kind = Some(s);
                }
            }
            for (k_any, v_any) in dbg_dict.iter() {
                if let (Ok(k), Ok(v)) = (k_any.extract::<String>(), v_any.extract::<f64>()) {
                    inner.debug.insert(k, v);
                }
            }
        }
    }
    Ok((inner, hyp_kind))
}

fn extract_reconciler_config(c_opt: Option<&Bound<'_, PyAny>>) -> PyResult<ReconcilerConfig> {
    let mut cfg = ReconcilerConfig::default();
    let Some(c) = c_opt.filter(|v| !v.is_none()) else {
        return Ok(cfg);
    };
    let get_usize = |name: &str, lo: isize, hi: Option<isize>| -> PyResult<usize> {
        let raw: isize = c.getattr(name)?.extract()?;
        let clamped = match hi {
            Some(hi_v) => raw.clamp(lo, hi_v),
            None => raw.max(lo),
        };
        Ok(clamped as usize)
    };
    let get_f64 = |name: &str| -> PyResult<f64> { c.getattr(name)?.extract() };
    let get_bool = |name: &str| -> PyResult<bool> { c.getattr(name)?.extract() };

    cfg.max_candidates_per_5min = get_usize("max_candidates_per_5min", 1, None)?;
    cfg.candidate_block_size = get_usize("candidate_block_size", 1, None)?;
    cfg.beam_width = get_usize("beam_width", 1, None)?;
    cfg.ibi_weight = get_f64("ibi_weight")?;
    cfg.grouping_weight = get_f64("grouping_weight")?;
    cfg.huber_weight = get_f64("huber_weight")?;
    cfg.huber_delta_bins = get_f64("huber_delta_bins")?;
    cfg.fermata_cost = get_f64("fermata_cost")?;
    cfg.metre_change_cost = get_f64("metre_change_cost")?;
    if c.hasattr("written_ts_change_cost")? {
        cfg.written_ts_change_cost = get_f64("written_ts_change_cost")?;
    }
    cfg.event_logodds_scale = get_f64("event_logodds_scale")?;
    cfg.downbeat_bonus = get_f64("downbeat_bonus")?;
    cfg.phase_weight = get_f64("phase_weight")?;
    cfg.phase_resync_cost = get_f64("phase_resync_cost")?;
    let tb_min: isize = c.getattr("tempo_band_min_bin")?.extract()?;
    let tb_max: isize = c.getattr("tempo_band_max_bin")?.extract()?;
    let tb_min_c = tb_min.clamp(0, (NUM_IBI_BINS - 1) as isize) as usize;
    let tb_max_c = tb_max.clamp(0, (NUM_IBI_BINS - 1) as isize) as usize;
    if tb_min_c > tb_max_c {
        return Err(PyValueError::new_err(
            "tempo_band_min_bin must be <= tempo_band_max_bin",
        ));
    }
    cfg.tempo_band_min_bin = tb_min_c;
    cfg.tempo_band_max_bin = tb_max_c;
    cfg.global_phase_align = get_bool("global_phase_align")?;
    cfg.max_ibi_delta_bins = get_usize("max_ibi_delta_bins", 1, Some((NUM_IBI_BINS - 1) as isize))?;
    cfg.rubato_extra_cost = get_f64("rubato_extra_cost")?;
    cfg.subbeat_weight = get_f64("subbeat_weight")?;
    cfg.duration_normalize = get_bool("duration_normalize")?;
    cfg.missed_beat_weight = get_f64("missed_beat_weight")?;
    cfg.anchor_tempo = get_bool("anchor_tempo")?;
    cfg.anchor_max_drift_bins = get_usize("anchor_max_drift_bins", 0, None)?;
    cfg.anchor_barline_drift_bins = get_usize("anchor_barline_drift_bins", 0, None)?;
    Ok(cfg)
}

fn locks_to_tuples<'py>(
    py: Python<'py>,
    locks: &[UserOverrideLock],
) -> PyResult<Vec<(String, f64, Option<f64>, PyObject)>> {
    let mut out = Vec::with_capacity(locks.len());
    for lk in locks {
        out.push((
            lk.kind.as_str().to_string(),
            lk.time_sec,
            lk.end_time_sec,
            crate::lock_value_to_py(py, lk.value)?,
        ));
    }
    Ok(out)
}

fn grid_to_py_raw<'py>(py: Python<'py>, grid: &BeatGridV2) -> PyResult<PyObject> {
    let debug_dict = PyDict::new(py);
    for (k, &v) in &grid.debug {
        debug_dict.set_item(k, v)?;
    }
    let segs: Vec<(i32, i32, usize, usize, f64, Option<usize>, f64)> = grid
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
    let locks_py = locks_to_tuples(py, &grid.locks)?;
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

fn mat_to_pyarray2<'py>(py: Python<'py>, mat: MatrixF32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (rows, cols) = (mat.rows, mat.cols);
    let arr = PyArray1::from_vec(py, mat.data);
    arr.reshape([rows, cols])
}

fn extract_rerank_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<RerankConfig> {
    let mut cfg = RerankConfig::default();
    let Some(c) = obj_opt.filter(|v| !v.is_none()) else {
        return Ok(cfg);
    };
    cfg.dp_weight = c.getattr("dp_weight")?.extract()?;
    cfg.beat_metre_weight = c.getattr("beat_metre_weight")?.extract()?;
    cfg.onset_nll_weight = c.getattr("onset_nll_weight")?.extract()?;
    cfg.fallback_weight = c.getattr("fallback_weight")?.extract()?;
    cfg.extreme_subdiv_weight = c.getattr("extreme_subdiv_weight")?.extract()?;
    cfg.scale_mismatch_weight = c.getattr("scale_mismatch_weight")?.extract()?;
    cfg.written_ts_prior_weight = c.getattr("written_ts_prior_weight")?.extract()?;
    cfg.max_windows = c.getattr("max_windows")?.extract()?;
    cfg.window_notes = c.getattr("window_notes")?.extract()?;
    cfg.normalize_dp_scores = c.getattr("normalize_dp_scores")?.extract()?;
    cfg.enable_disputed_windowing = c.getattr("enable_disputed_windowing")?.extract()?;
    cfg.disputed_window_min_notes = c.getattr("disputed_window_min_notes")?.extract()?;
    cfg.disputed_window_weight = c.getattr("disputed_window_weight")?.extract()?;
    Ok(cfg)
}

fn extract_scale_probs_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 3]>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let get_k = |s_k: &str, f_k: f64| -> f64 {
            dict.get_item(s_k)
                .ok()
                .flatten()
                .or_else(|| dict.get_item(f_k).ok().flatten())
                .and_then(|v| v.extract::<f64>().ok())
                .unwrap_or(f64::NAN)
        };
        return Ok(Some([get_k("0.5x", 0.5), get_k("1x", 1.0), get_k("2x", 2.0)]));
    }
    if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let view = a.as_array();
        if view.len() >= 3 {
            let mut it = view.iter().copied();
            return Ok(Some([it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]));
        }
        return Ok(None);
    }
    if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let view = a.as_array();
        if view.len() >= 3 {
            let mut it = view.iter().map(|&v| v as f64);
            return Ok(Some([it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]));
        }
        return Ok(None);
    }
    if let Ok(v) = extract_f64_1d_any(py, obj, "scale_probs") {
        return Ok((v.len() >= 3).then(|| [v[0], v[1], v[2]]));
    }
    if let Ok(np) = py.import("numpy") {
        if let Ok(dtype) = np.getattr("float64") {
            if let Ok(arr_obj) = np.call_method1("asarray", (obj, dtype)) {
                if let Ok(flat) = arr_obj.call_method1("reshape", ((-1_isize,),)) {
                    if let Ok(arr) = flat.extract::<PyReadonlyArray1<'_, f64>>() {
                        let s = arr.as_array();
                        if s.len() >= 3 {
                            return Ok(Some([s[0], s[1], s[2]]));
                        }
                    }
                }
            }
        }
    }
    Ok(None)
}

fn parse_m2_tuple(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Model2GridMetrics> {
    let tup = obj
        .downcast::<PyTuple>()
        .map_err(|_| PyValueError::new_err("Model 2 scorer must return a 4-tuple"))?;
    if tup.len() != 4 {
        return Err(PyValueError::new_err(
            "Model 2 scorer must return (mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)",
        ));
    }
    let mean_onset_nll: f64 = tup.get_item(0)?.extract()?;
    let fallback_rate: f64 = tup.get_item(1)?.extract()?;
    let extreme_subdiv_rate: f64 = tup.get_item(2)?.extract()?;
    let sp_obj = tup.get_item(3)?;
    let scale_probs = extract_scale_probs_py(py, &sp_obj)?;
    Ok(Model2GridMetrics {
        mean_onset_nll,
        fallback_rate,
        extreme_subdiv_rate,
        scale_probs,
    })
}

fn note_window_index_plan(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    windows: &[NotePedalWindow],
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut note_sorted: Vec<(f64, i32, &str, usize)> = notes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.onset_sec, n.pitch, n.note_id.as_str(), i))
        .collect();
    note_sorted.sort_by(|a, b| {
        cmp_f64_numpy(a.0, b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut pedal_sorted: Vec<(f64, f64, usize)> = pedals
        .iter()
        .enumerate()
        .map(|(i, p)| (p.onset_sec, p.offset_sec, i))
        .collect();
    pedal_sorted.sort_by(|a, b| {
        cmp_f64_numpy(a.0, b.0)
            .then_with(|| cmp_f64_numpy(a.1, b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut plan = Vec::with_capacity(windows.len());
    for w in windows {
        let mut note_pos = 0usize;
        let mut n_idxs = Vec::with_capacity(w.notes.len());
        for wn in &w.notes {
            while note_pos < note_sorted.len() {
                let (_, _, _, orig_i) = note_sorted[note_pos];
                note_pos += 1;
                if &notes[orig_i] == wn {
                    n_idxs.push(orig_i);
                    break;
                }
            }
        }
        let mut p_idxs = Vec::with_capacity(w.pedals.len());
        let mut p_cursor = 0usize;
        for wp in &w.pedals {
            while p_cursor < pedal_sorted.len() {
                let (_, _, orig_p) = pedal_sorted[p_cursor];
                p_cursor += 1;
                if &pedals[orig_p] == wp {
                    p_idxs.push(orig_p);
                    break;
                }
            }
        }
        plan.push((n_idxs, p_idxs));
    }
    plan
}

fn diag_to_py_dict<'py>(
    py: Python<'py>,
    d: &score_rhythm::CandidateRerankDiagnostic,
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
    out.set_item(
        "scale_probs",
        d.scale_probs.map(|sp| (sp[0], sp[1], sp[2])),
    )?;
    out.set_item("scale_mismatch_penalty", d.scale_mismatch_penalty)?;
    out.set_item("parsimony_penalty", d.parsimony_penalty)?;
    out.set_item("total_score", d.total_score)?;
    out.set_item("written_ts_prior", d.written_ts_prior)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Group A: score-features BeatMetre bindings
// ---------------------------------------------------------------------------

#[pyfunction]
fn features_softmax_np<'py>(
    py: Python<'py>,
    logits: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, numpy::PyArrayDyn<f32>>> {
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (logits, np.getattr("float64")?))?;
    let arr: PyReadonlyArrayDyn<'_, f64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err("logits must be a numeric numpy array"))?;
    let shape: Vec<usize> = arr.shape().to_vec();
    if shape.is_empty() {
        return Err(PyValueError::new_err("logits must be at least 1D"));
    }
    let cols = shape[shape.len() - 1];
    let flat: Vec<f64> = arr.as_array().iter().copied().collect();
    let rows = if cols > 0 { flat.len() / cols } else { 0 };
    let out = py
        .allow_threads(|| softmax_rows_f64_to_f32(&flat, rows, cols))
        .map_err(domain_err)?;
    let out_arr = numpy::PyArray1::from_vec(py, out);
    out_arr.reshape(IxDyn(&shape))
}

#[pyfunction]
fn features_bidirectional_lag_cosine<'py>(
    py: Python<'py>,
    vecs: &Bound<'_, PyAny>,
    lags: Vec<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (v, rows, cols) = extract_f64_2d_any(py, vecs, "vecs")?;
    let out = py
        .allow_threads(|| bidirectional_lag_cosine(&v, rows, cols, &lags))
        .map_err(domain_err)?;
    mat_to_pyarray2(py, out)
}

#[pyfunction]
#[pyo3(signature = (raw_val=None))]
fn features_normalize_timeline_origin_sec(raw_val: Option<f64>) -> f64 {
    normalize_timeline_origin_sec(raw_val)
}

#[pyfunction]
fn features_fill_m1_summary_features(
    py: Python<'_>,
    feats: &Bound<'_, PyAny>,
    beats_sec: &Bound<'_, PyAny>,
    m1_preds: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let beats = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let m1_buf = OwnedM1SummaryBuffers::from_py(py, Some(m1_preds))?;
    let Some(m1) = m1_buf else {
        return Ok(());
    };
    let mut feats_arr: numpy::PyReadwriteArray2<'_, f32> = feats
        .extract()
        .map_err(|_| PyValueError::new_err("feats must be a writable 2D float32 numpy array"))?;
    let sh = feats_arr.shape().to_vec();
    if sh.len() != 2 || sh[0] != beats.len() || sh[1] < BM_FEATURE_DIM {
        return Err(PyValueError::new_err(format!(
            "feats shape {:?} incompatible with n_beats={}",
            sh,
            beats.len()
        )));
    }
    let flat_feats: Vec<f32> = feats_arr.as_array().iter().copied().collect();
    let mut mat = MatrixF32::from_vec(flat_feats, sh[0], sh[1]).map_err(domain_err)?;
    fill_m1_summary_features(&mut mat, &beats, &m1.as_input()).map_err(domain_err)?;
    mat.normalize_neg_zero();
    let mut view = feats_arr.as_array_mut();
    for r in 0..sh[0] {
        for c in 0..sh[1] {
            view[[r, c]] = mat.get(r, c);
        }
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, beats_sec, m1_preds=None, feature_dim=BM_FEATURE_DIM, start_beat_index=0))]
fn features_extract_beat_sync_features<'py>(
    py: Python<'py>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    beats_sec: &Bound<'_, PyAny>,
    m1_preds: Option<&Bound<'_, PyAny>>,
    feature_dim: usize,
    start_beat_index: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n_vec = crate::extract_notes(py, notes)?;
    let p_vec = crate::extract_pedals(py, Some(pedals))?;
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let m1_buf = OwnedM1SummaryBuffers::from_py(py, m1_preds)?;
    let mat = py
        .allow_threads(|| {
            let m1_in = m1_buf.as_ref().map(OwnedM1SummaryBuffers::as_input);
            extract_beat_sync_features(
                &n_vec,
                &p_vec,
                &b_vec,
                m1_in.as_ref(),
                feature_dim,
                start_beat_index,
            )
        })
        .map_err(domain_err)?;
    mat_to_pyarray2(py, mat)
}

type WindowBatchPyTuple = (PyObject, PyObject, usize, Vec<usize>);
type WindowPlanPyTuple = (usize, Vec<usize>, Vec<WindowBatchPyTuple>);

#[pyfunction]
fn features_plan_beat_metre_windows(
    py: Python<'_>,
    feats: &Bound<'_, PyAny>,
    max_beats: usize,
    feat_dim: usize,
    batch_size: usize,
) -> PyResult<WindowPlanPyTuple> {
    let (data, rows, cols) = extract_f32_2d_any(py, feats, "feats")?;
    let mat = MatrixF32::from_vec(data, rows, cols).map_err(domain_err)?;
    let plan = py
        .allow_threads(|| plan_beat_metre_windows(&mat, max_beats, feat_dim, batch_size))
        .map_err(domain_err)?;
    let mut batches_py = Vec::with_capacity(plan.batches.len());
    for b in plan.batches {
        let x_arr = PyArray1::from_vec(py, b.x_batch)
            .reshape([b.pad_b, b.max_beats, b.feat_dim])?
            .into_any()
            .unbind();
        let m_arr = PyArray1::from_vec(py, b.mask_batch)
            .reshape([b.pad_b, b.max_beats])?
            .into_any()
            .unbind();
        batches_py.push((x_arr, m_arr, b.real_n, b.starts));
    }
    Ok((plan.n_beats, plan.starts, batches_py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn features_stitch_beat_metre_predictions<'py>(
    py: Python<'py>,
    n_beats: usize,
    max_beats: usize,
    starts: Vec<usize>,
    db_windows: &Bound<'_, PyAny>,
    grp_windows: &Bound<'_, PyAny>,
    wts_windows: &Bound<'_, PyAny>,
    oct_windows: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let extract_1d_list = |seq: &Bound<'_, PyAny>, name: &str| -> PyResult<Vec<Vec<f64>>> {
        let mut out = Vec::new();
        for item in seq.try_iter()? {
            let ob = item?;
            out.push(extract_f64_1d_any(py, &ob, name)?);
        }
        Ok(out)
    };
    let extract_2d_list = |seq: &Bound<'_, PyAny>, name: &str| -> PyResult<Vec<Vec<f64>>> {
        let mut out = Vec::new();
        for item in seq.try_iter()? {
            let ob = item?;
            let (v, _r, _c) = extract_f64_2d_any(py, &ob, name)?;
            out.push(v);
        }
        Ok(out)
    };
    let db_v = extract_1d_list(db_windows, "db_windows")?;
    let grp_v = extract_2d_list(grp_windows, "grp_windows")?;
    let wts_v = extract_2d_list(wts_windows, "wts_windows")?;
    let oct_v = extract_2d_list(oct_windows, "oct_windows")?;

    let db_refs: Vec<&[f64]> = db_v.iter().map(Vec::as_slice).collect();
    let grp_refs: Vec<&[f64]> = grp_v.iter().map(Vec::as_slice).collect();
    let wts_refs: Vec<&[f64]> = wts_v.iter().map(Vec::as_slice).collect();
    let oct_refs: Vec<&[f64]> = oct_v.iter().map(Vec::as_slice).collect();

    let preds = py
        .allow_threads(|| {
            stitch_beat_metre_predictions(
                n_beats,
                max_beats,
                &starts,
                &db_refs,
                &grp_refs,
                &wts_refs,
                &oct_refs,
            )
        })
        .map_err(domain_err)?;

    let out = PyDict::new(py);
    out.set_item("downbeat_logits", PyArray1::from_vec(py, preds.downbeat_logits))?;
    out.set_item("downbeat_probs", PyArray1::from_vec(py, preds.downbeat_probs))?;
    out.set_item("grouping_logits", mat_to_pyarray2(py, preds.grouping_logits)?)?;
    out.set_item("grouping_probs", mat_to_pyarray2(py, preds.grouping_probs)?)?;
    out.set_item("written_ts_logits", mat_to_pyarray2(py, preds.written_ts_logits)?)?;
    out.set_item("written_ts_probs", mat_to_pyarray2(py, preds.written_ts_probs)?)?;
    out.set_item("octave_logits", mat_to_pyarray2(py, preds.octave_logits)?)?;
    out.set_item("octave_probs", mat_to_pyarray2(py, preds.octave_probs)?)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Group B: score-rhythm BeatMetre bindings
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (grid, bm_preds, octave_weight=1.0, downbeat_weight=0.35, grouping_weight=0.50, written_ts_weight=0.35))]
fn bm_score_candidate_grid_with_beat_metre(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    bm_preds: &Bound<'_, PyAny>,
    octave_weight: f64,
    downbeat_weight: f64,
    grouping_weight: f64,
    written_ts_weight: f64,
) -> PyResult<f64> {
    let (inner, _) = extract_py_grid(py, grid)?;
    if inner.beats_sec.is_empty() || bm_preds.is_none() {
        return Ok(0.0);
    }
    let preds = OwnedBmPreds::from_py(py, bm_preds)?;
    Ok(py.allow_threads(|| {
        score_candidate_grid_with_beat_metre(
            &inner,
            &preds.as_view(),
            octave_weight,
            downbeat_weight,
            grouping_weight,
            written_ts_weight,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (beats_sec, m1_preds=None))]
fn bm_extract_beat_ts_change_peaks<'py>(
    py: Python<'py>,
    beats_sec: &Bound<'_, PyAny>,
    m1_preds: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let m1 = OwnedM1RefinerBuffers::from_py(py, m1_preds)?;
    let peaks = py.allow_threads(|| {
        extract_beat_ts_change_peaks(
            &b_vec,
            m1.ts_change_probs.as_deref(),
            m1.n_event_frames,
            m1.timeline_origin_sec,
        )
    });
    Ok(PyArray1::from_vec(py, peaks))
}

#[pyfunction]
#[pyo3(signature = (beats_sec, octave_logits, min_dwell_beats=4, switch_cost=1.5, non_1x_prior_penalty=0.0, min_span_conf=0.50, span_pad_sec=0.10))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn bm_decode_octave_viterbi_and_locks(
    py: Python<'_>,
    beats_sec: &Bound<'_, PyAny>,
    octave_logits: &Bound<'_, PyAny>,
    min_dwell_beats: usize,
    switch_cost: f64,
    non_1x_prior_penalty: f64,
    min_span_conf: f64,
    span_pad_sec: f64,
) -> PyResult<(Vec<usize>, Vec<(String, f64, Option<f64>, PyObject)>)> {
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    if octave_logits.is_none() {
        let n_b = b_vec.len();
        return Ok((vec![1usize; n_b], Vec::new()));
    }
    let (lg_buf, rows, cols) = match extract_f64_2d_any(py, octave_logits, "octave_logits") {
        Ok(v) => v,
        Err(_) => {
            let n_b = b_vec.len();
            return Ok((vec![1usize; n_b], Vec::new()));
        }
    };
    if rows != b_vec.len() {
        let n_b = b_vec.len();
        return Ok((vec![1usize; n_b], Vec::new()));
    }
    let (path, locks) = py.allow_threads(|| {
        decode_octave_viterbi_and_locks(
            &b_vec,
            &lg_buf,
            cols,
            min_dwell_beats,
            switch_cost,
            non_1x_prior_penalty,
            min_span_conf,
            span_pad_sec,
        )
    });
    let locks_py = locks_to_tuples(py, &locks)?;
    Ok((path, locks_py))
}

#[pyfunction]
#[pyo3(signature = (
    grid,
    bm_preds,
    emissions,
    work_notes,
    reconciler_cfg,
    reconcile_cb,
    predict_bm_cb,
    locks=None,
    min_dwell_beats=4,
    switch_cost=1.5,
    non_1x_prior_penalty=0.0,
    min_span_conf=0.50,
    min_p1x_gain=0.005,
))]
#[allow(clippy::too_many_arguments)]
fn bm_repair_grid_local_octaves_two_pass(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    bm_preds: &Bound<'_, PyAny>,
    emissions: &Bound<'_, PyAny>,
    work_notes: &Bound<'_, PyAny>,
    reconciler_cfg: &Bound<'_, PyAny>,
    reconcile_cb: &Bound<'_, PyAny>,
    predict_bm_cb: &Bound<'_, PyAny>,
    locks: Option<&Bound<'_, PyAny>>,
    min_dwell_beats: usize,
    switch_cost: f64,
    non_1x_prior_penalty: f64,
    min_span_conf: f64,
    min_p1x_gain: f64,
) -> PyResult<(bool, Option<PyObject>, Option<PyObject>)> {
    let (inner_grid, _) = extract_py_grid(py, grid)?;
    if inner_grid.beats_sec.is_empty() {
        return Ok((false, None, None));
    }
    let preds1 = OwnedBmPreds::from_py(py, bm_preds)?;
    let (Some((oct_lg1, oct_cols1)), Some((oct_p1, oct_p_cols1))) =
        (&preds1.octave_logits, &preds1.octave_probs)
    else {
        return Ok((false, None, None));
    };
    if *oct_cols1 != *oct_p_cols1 {
        return Ok((false, None, None));
    }

    let (ibi_flat, n_ibi_frames): (Option<Vec<f64>>, usize) = match mapping_get(emissions, "ibi_probs")? {
        Some(v) => {
            if let Ok((buf, r, c)) = extract_f64_2d_any(py, &v, "ibi_probs") {
                if c == NUM_IBI_BINS {
                    (Some(buf), r)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            }
        }
        None => (None, 0),
    };

    let notes_vec = crate::extract_notes(py, work_notes)?;
    let cfg = extract_reconciler_config(Some(reconciler_cfg))?;
    let parsed_locks = match locks {
        Some(lk_obj) if !lk_obj.is_none() => crate::parse_locks(py, lk_obj)?,
        _ => Vec::new(),
    };

    let mut captured_bm2: Option<PyObject> = None;
    let res = repair_grid_local_octaves_two_pass(
        &inner_grid,
        oct_lg1,
        oct_p1,
        *oct_cols1,
        ibi_flat.as_deref(),
        n_ibi_frames,
        &notes_vec,
        &cfg,
        &parsed_locks,
        min_dwell_beats,
        switch_cost,
        non_1x_prior_penalty,
        min_span_conf,
        min_p1x_gain,
        |combined_locks, pass2_cfg| -> PyResult<Result<BeatGridV2, ReconcilerError>> {
            let locks_py = locks_to_tuples(py, combined_locks)?;
            let out_opt = reconcile_cb.call1((
                locks_py,
                pass2_cfg.tempo_band_min_bin,
                pass2_cfg.tempo_band_max_bin,
            ))?;
            if out_opt.is_none() {
                return Ok(Err(ReconcilerError::InfeasibleLocks(
                    "reconcile_beats_semi_markov failed".to_string(),
                )));
            }
            let (g2, _) = extract_py_grid(py, &out_opt)?;
            Ok(Ok(g2))
        },
        |beats2| -> PyResult<(Vec<f64>, usize)> {
            let b_list = beats2.to_vec();
            let bm2_obj = predict_bm_cb.call1((b_list,))?;
            let Some(oct2_obj) = mapping_get(&bm2_obj, "octave_probs")? else {
                return Ok((Vec::new(), 0));
            };
            let (oct2_buf, _r, c2) = extract_f64_2d_any(py, &oct2_obj, "octave_probs")?;
            captured_bm2 = Some(bm2_obj.unbind());
            Ok((oct2_buf, c2))
        },
    )?;

    match res {
        Some((accepted, _cnt)) => Ok((true, Some(grid_to_py_raw(py, &accepted)?), captured_bm2)),
        None => Ok((false, None, None)),
    }
}

#[pyfunction]
fn bm_contiguous_bar_runs(bar_groupings: Vec<usize>) -> Vec<(usize, usize, usize)> {
    contiguous_bar_runs(&bar_groupings)
}

#[pyfunction]
fn bm_extract_local_beat_onset_stats<'py>(
    py: Python<'py>,
    beats_sec: &Bound<'_, PyAny>,
    notes: &Bound<'_, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let n_vec = crate::extract_notes(py, notes)?;
    let st = py.allow_threads(|| extract_local_beat_onset_stats(&b_vec, &n_vec));
    Ok((
        PyArray1::from_vec(py, st.subdiv),
        PyArray1::from_vec(py, st.log_ibi),
        PyArray1::from_vec(py, st.atk_cnt),
        PyArray1::from_vec(py, st.bass_cnt),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    downbeat_indices,
    bar_groupings,
    beats_sec,
    grp_lp,
    log_db,
    log_not_db,
    notes,
    local_onset_stats=None,
    eff_switch_cost=None,
    grouping_weight=1.0,
    downbeat_weight=1.2,
    incomplete_bar_switch_cost=9.0,
    max_shift_bars=2,
    min_score_margin=2.0,
    locked_db_beats=None,
    beat_allowed_groupings=None,
    force_db_boundaries=None,
    beat_locked_wts=None,
    bar_phase_resync_cost=28.0,
))]
#[allow(clippy::too_many_arguments)]
fn bm_refine_metre_boundaries_locally(
    py: Python<'_>,
    downbeat_indices: Vec<usize>,
    bar_groupings: Vec<usize>,
    beats_sec: &Bound<'_, PyAny>,
    grp_lp: &Bound<'_, PyAny>,
    log_db: &Bound<'_, PyAny>,
    log_not_db: &Bound<'_, PyAny>,
    notes: Option<&Bound<'_, PyAny>>,
    local_onset_stats: Option<&Bound<'_, PyAny>>,
    eff_switch_cost: Option<&Bound<'_, PyAny>>,
    grouping_weight: f64,
    downbeat_weight: f64,
    incomplete_bar_switch_cost: f64,
    max_shift_bars: usize,
    min_score_margin: f64,
    locked_db_beats: Option<&Bound<'_, PyAny>>,
    beat_allowed_groupings: Option<&Bound<'_, PyAny>>,
    force_db_boundaries: Option<Vec<bool>>,
    beat_locked_wts: Option<&Bound<'_, PyAny>>,
    bar_phase_resync_cost: f64,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let (grp_buf, _r, n_gc) = extract_f64_2d_any(py, grp_lp, "grp_lp")?;
    let ldb = extract_f64_1d_any(py, log_db, "log_db")?;
    let lndb = extract_f64_1d_any(py, log_not_db, "log_not_db")?;
    let notes_vec = match notes {
        Some(n) if !n.is_none() => Some(crate::extract_notes(py, n)?),
        _ => None,
    };
    let stats_owned = match local_onset_stats {
        Some(tup_obj) if !tup_obj.is_none() => {
            let t = tup_obj
                .downcast::<PyTuple>()
                .map_err(|_| PyValueError::new_err("local_onset_stats must be a 4-tuple"))?;
            if t.len() != 4 {
                return Err(PyValueError::new_err("local_onset_stats must have 4 arrays"));
            }
            Some(LocalBeatOnsetStats {
                subdiv: extract_f64_1d_any(py, &t.get_item(0)?, "subdiv")?,
                log_ibi: extract_f64_1d_any(py, &t.get_item(1)?, "log_ibi")?,
                atk_cnt: extract_f64_1d_any(py, &t.get_item(2)?, "atk_cnt")?,
                bass_cnt: extract_f64_1d_any(py, &t.get_item(3)?, "bass_cnt")?,
            })
        }
        _ => None,
    };
    let sw_vec = match eff_switch_cost {
        Some(v) if !v.is_none() => Some(extract_f64_1d_any(py, v, "eff_switch_cost")?),
        _ => None,
    };
    let locked_set: Option<BTreeSet<usize>> = match locked_db_beats {
        Some(s) if !s.is_none() => {
            let mut set = BTreeSet::new();
            for item in s.try_iter()? {
                set.insert(item?.extract::<usize>()?);
            }
            Some(set)
        }
        _ => None,
    };
    let allowed_vec: Option<Vec<BTreeSet<usize>>> = match beat_allowed_groupings {
        Some(seq) if !seq.is_none() => {
            let mut v = Vec::new();
            for item in seq.try_iter()? {
                let mut s = BTreeSet::new();
                for g in item?.try_iter()? {
                    s.insert(g?.extract::<usize>()?);
                }
                v.push(s);
            }
            Some(v)
        }
        _ => None,
    };
    let wts_vec: Option<Vec<BTreeSet<usize>>> = match beat_locked_wts {
        Some(seq) if !seq.is_none() => {
            let mut v = Vec::new();
            for item in seq.try_iter()? {
                let mut s = BTreeSet::new();
                for w in item?.try_iter()? {
                    s.insert(w?.extract::<usize>()?);
                }
                v.push(s);
            }
            Some(v)
        }
        _ => None,
    };

    Ok(py.allow_threads(|| {
        refine_metre_boundaries_locally(
            &downbeat_indices,
            &bar_groupings,
            &b_vec,
            &grp_buf,
            n_gc,
            &ldb,
            &lndb,
            notes_vec.as_deref(),
            stats_owned.as_ref(),
            sw_vec.as_deref(),
            grouping_weight,
            downbeat_weight,
            incomplete_bar_switch_cost,
            bar_phase_resync_cost,
            max_shift_bars,
            min_score_margin,
            locked_set.as_ref(),
            allowed_vec.as_deref(),
            force_db_boundaries.as_deref(),
            wts_vec.as_deref(),
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (
    grid,
    bm_preds,
    m1_preds=None,
    locks=None,
    metre_change_cost=120.0,
    boundary_bonus=10.0,
    min_dwell_bars=6,
    strong_boundary_thresh=0.25,
    written_ts_change_cost=65.0,
    written_ts_min_dwell_bars=6,
    grouping_weight=1.0,
    downbeat_weight=1.2,
    bm_wts_weight=0.75,
    wts_rel_weight=0.5,
    joint_wts_change_frac=0.25,
    incomplete_bar_switch_cost=9.0,
    notes=None,
    local_boundary_max_shift_bars=2,
    local_onset_stats=None,
    bar_phase_resync_cost=28.0,
    bar_phase_resync_min_dwell_bars=6,
))]
#[allow(clippy::too_many_arguments)]
fn bm_refine_grid_with_beat_metre(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    bm_preds: &Bound<'_, PyAny>,
    m1_preds: Option<&Bound<'_, PyAny>>,
    locks: Option<&Bound<'_, PyAny>>,
    metre_change_cost: f64,
    boundary_bonus: f64,
    min_dwell_bars: usize,
    strong_boundary_thresh: f64,
    written_ts_change_cost: f64,
    written_ts_min_dwell_bars: usize,
    grouping_weight: f64,
    downbeat_weight: f64,
    bm_wts_weight: f64,
    wts_rel_weight: f64,
    joint_wts_change_frac: f64,
    incomplete_bar_switch_cost: f64,
    notes: Option<&Bound<'_, PyAny>>,
    local_boundary_max_shift_bars: usize,
    local_onset_stats: Option<&Bound<'_, PyAny>>,
    bar_phase_resync_cost: f64,
    bar_phase_resync_min_dwell_bars: usize,
) -> PyResult<PyObject> {
    let (inner_grid, _) = extract_py_grid(py, grid)?;
    let preds_owned = OwnedBmPreds::from_py(py, bm_preds)?;
    let m1_owned = OwnedM1RefinerBuffers::from_py(py, m1_preds)?;
    let locks_vec = match locks {
        Some(lk) if !lk.is_none() => crate::parse_locks(py, lk)?,
        _ => Vec::new(),
    };
    let notes_vec = match notes {
        Some(n) if !n.is_none() => Some(crate::extract_notes(py, n)?),
        _ => None,
    };
    let stats_owned = match local_onset_stats {
        Some(tup_obj) if !tup_obj.is_none() => {
            if let Ok(t) = tup_obj.downcast::<PyTuple>() {
                if t.len() == 4 {
                    Some(LocalBeatOnsetStats {
                        subdiv: extract_f64_1d_any(py, &t.get_item(0)?, "subdiv")?,
                        log_ibi: extract_f64_1d_any(py, &t.get_item(1)?, "log_ibi")?,
                        atk_cnt: extract_f64_1d_any(py, &t.get_item(2)?, "atk_cnt")?,
                        bass_cnt: extract_f64_1d_any(py, &t.get_item(3)?, "bass_cnt")?,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };
    let cfg = BeatMetreRefinerConfig {
        metre_change_cost,
        boundary_bonus,
        min_dwell_bars,
        strong_boundary_thresh,
        written_ts_change_cost,
        written_ts_min_dwell_bars,
        grouping_weight,
        downbeat_weight,
        bm_wts_weight,
        wts_rel_weight,
        joint_wts_change_frac,
        incomplete_bar_switch_cost,
        local_boundary_max_shift_bars,
        bar_phase_resync_cost,
        bar_phase_resync_min_dwell_bars,
    };

    let out_grid = py
        .allow_threads(|| {
            refine_grid_with_beat_metre(
                &inner_grid,
                &preds_owned.as_view(),
                &m1_owned.as_refiner_input(),
                &locks_vec,
                &cfg,
                notes_vec.as_deref(),
                stats_owned.as_ref(),
            )
        })
        .map_err(rhythm_err)?;

    grid_to_py_raw(py, &out_grid)
}

// ---------------------------------------------------------------------------
// Group C: score-rhythm Top-K rerank bindings
// ---------------------------------------------------------------------------

#[pyfunction]
fn rhythm_beat_sequence_key<'py>(
    py: Python<'py>,
    beats_sec: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let b_vec = extract_f64_1d_any(py, beats_sec, "beats_sec")?;
    let digest = py.allow_threads(|| beat_sequence_key(&b_vec));
    Ok(PyBytes::new(py, &digest))
}

#[pyfunction]
#[pyo3(signature = (grid, bm_preds=None, written_ts_weight=0.35))]
fn rhythm_compute_beat_metre_candidate_score(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    bm_preds: Option<&Bound<'_, PyAny>>,
    written_ts_weight: f64,
) -> PyResult<f64> {
    let Some(bm_obj) = bm_preds.filter(|o| !o.is_none()) else {
        return Ok(0.0);
    };
    let (inner, _) = extract_py_grid(py, grid)?;
    let preds = OwnedBmPreds::from_py(py, bm_obj)?;
    Ok(py.allow_threads(|| {
        compute_beat_metre_candidate_score(&inner, Some(&preds.as_view()), written_ts_weight)
    }))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, window_notes=M2_WINDOW_NOTES, max_windows=2))]
fn rhythm_select_representative_note_windows_plan(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    window_notes: usize,
    max_windows: usize,
) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
    let n_vec = crate::extract_notes(py, notes)?;
    let p_vec = crate::extract_pedals(py, Some(pedals))?;
    Ok(py.allow_threads(|| {
        let wins = select_representative_note_windows(&n_vec, &p_vec, window_notes, max_windows);
        note_window_index_plan(&n_vec, &p_vec, &wins)
    }))
}

#[pyfunction]
fn rhythm_detect_disputed_time_span(
    py: Python<'_>,
    candidate_grids: &Bound<'_, PyAny>,
) -> PyResult<Option<(f64, f64, f64)>> {
    let mut owned: Vec<(BeatGridV2, Option<String>)> = Vec::new();
    for item in candidate_grids.try_iter()? {
        owned.push(extract_py_grid(py, &item?)?);
    }
    let refs: Vec<DisputedGridRef<'_>> = owned
        .iter()
        .map(|(g, k)| DisputedGridRef {
            grid: g,
            hypothesis_kind: k.as_deref(),
        })
        .collect();
    Ok(detect_disputed_time_span(&refs))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, candidate_grids, window_notes=M2_WINDOW_NOTES, max_windows=2, min_disputed_notes=48, disputed_weight=0.35))]
#[allow(clippy::type_complexity)]
fn rhythm_select_disputed_note_windows_plan(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    candidate_grids: &Bound<'_, PyAny>,
    window_notes: usize,
    max_windows: usize,
    min_disputed_notes: usize,
    disputed_weight: f64,
) -> PyResult<(Vec<(Vec<usize>, Vec<usize>)>, Option<Vec<f64>>)> {
    let n_vec = crate::extract_notes(py, notes)?;
    let p_vec = crate::extract_pedals(py, Some(pedals))?;
    let mut owned: Vec<(BeatGridV2, Option<String>)> = Vec::new();
    for item in candidate_grids.try_iter()? {
        owned.push(extract_py_grid(py, &item?)?);
    }
    let refs: Vec<DisputedGridRef<'_>> = owned
        .iter()
        .map(|(g, k)| DisputedGridRef {
            grid: g,
            hypothesis_kind: k.as_deref(),
        })
        .collect();
    let (wins, weights) = select_disputed_note_windows(
        &n_vec,
        &p_vec,
        &refs,
        window_notes,
        max_windows,
        min_disputed_notes,
        disputed_weight,
    );
    let plan = note_window_index_plan(&n_vec, &p_vec, &wins);
    Ok((plan, weights))
}

#[pyfunction]
#[pyo3(signature = (onset_logits, valid_mask, snap_onset_classes, duration_logits=None, scale_logits=None))]
fn rhythm_compute_model2_grid_metrics_from_logits(
    py: Python<'_>,
    onset_logits: &Bound<'_, PyAny>,
    valid_mask: &Bound<'_, PyAny>,
    snap_onset_classes: &Bound<'_, PyAny>,
    duration_logits: Option<&Bound<'_, PyAny>>,
    scale_logits: Option<&Bound<'_, PyAny>>,
) -> PyResult<(f64, f64, f64, Option<(f64, f64, f64)>)> {
    let (o_buf, n_rows, n_o_cols) = extract_f64_2d_any(py, onset_logits, "onset_logits")?;
    let mask = extract_f64_1d_any(py, valid_mask, "valid_mask")?;
    let snaps = extract_i64_1d_any(py, snap_onset_classes, "snap_onset_classes")?;
    let dur_opt = match duration_logits {
        Some(d) if !d.is_none() => {
            let (buf, _r, cols) = extract_f64_2d_any(py, d, "duration_logits")?;
            Some((buf, cols))
        }
        _ => None,
    };
    let scale_opt = match scale_logits {
        Some(s) if !s.is_none() => {
            if let Ok((buf, _r, _c)) = extract_f64_2d_any(py, s, "scale_logits") {
                Some(buf)
            } else {
                Some(extract_f64_1d_any(py, s, "scale_logits")?)
            }
        }
        _ => None,
    };
    let m = py.allow_threads(|| {
        compute_model2_grid_metrics_from_logits(
            &o_buf,
            n_rows,
            n_o_cols,
            &mask,
            &snaps,
            dur_opt.as_ref().map(|(v, c)| (v.as_slice(), *c)),
            scale_opt.as_deref(),
        )
    });
    Ok((
        m.mean_onset_nll,
        m.fallback_rate,
        m.extreme_subdiv_rate,
        m.scale_probs.map(|sp| (sp[0], sp[1], sp[2])),
    ))
}

#[pyfunction]
#[pyo3(signature = (win_tuples, note_counts, window_weights=None))]
fn rhythm_aggregate_candidate_window_metrics(
    py: Python<'_>,
    win_tuples: &Bound<'_, PyAny>,
    note_counts: Vec<f64>,
    window_weights: Option<Vec<f64>>,
) -> PyResult<(f64, f64, f64, Option<(f64, f64, f64)>)> {
    let mut metrics = Vec::new();
    for item in win_tuples.try_iter()? {
        metrics.push(parse_m2_tuple(py, &item?)?);
    }
    let agg =
        aggregate_candidate_window_metrics(&metrics, &note_counts, window_weights.as_deref());
    Ok((
        agg.mean_onset_nll,
        agg.fallback_rate,
        agg.extreme_subdiv_rate,
        agg.scale_probs.map(|sp| (sp[0], sp[1], sp[2])),
    ))
}

#[pyfunction]
#[pyo3(signature = (candidate_grids, dp_scores=None, normalize_dp_scores=true))]
fn rhythm_resolve_comparable_dp_norms(
    py: Python<'_>,
    candidate_grids: &Bound<'_, PyAny>,
    dp_scores: Option<Vec<f64>>,
    normalize_dp_scores: bool,
) -> PyResult<Vec<f64>> {
    let mut grids: Vec<BeatGridV2> = Vec::new();
    for item in candidate_grids.try_iter()? {
        grids.push(extract_py_grid(py, &item?)?.0);
    }
    let refs: Vec<&BeatGridV2> = grids.iter().collect();
    Ok(resolve_comparable_dp_norms(
        &refs,
        dp_scores.as_deref(),
        normalize_dp_scores,
    ))
}

#[pyfunction]
fn rhythm_has_finite_scale_evidence(
    py: Python<'_>,
    scale_probs: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let sp = extract_scale_probs_py(py, scale_probs)?;
    Ok(has_finite_scale_evidence(sp))
}

type MeanWtsPyTuple<'py> = (
    Option<Bound<'py, PyArray2<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    usize,
    usize,
    f64,
);

#[pyfunction]
#[pyo3(signature = (emissions=None))]
fn rhythm_extract_mean_written_ts_log_probs<'py>(
    py: Python<'py>,
    emissions: Option<&Bound<'py, PyAny>>,
) -> PyResult<MeanWtsPyTuple<'py>> {
    let m1 = OwnedM1RefinerBuffers::from_py(py, emissions)?;
    let sum = py.allow_threads(|| {
        extract_mean_written_ts_log_probs(
            m1.written_ts_logits
                .as_ref()
                .map(|(v, r, c)| (v.as_slice(), *r, *c)),
            m1.n_event_frames,
            Some(m1.timeline_origin_sec),
        )
    });
    let wts_lp_arr = match sum.wts_lp {
        Some(v) => {
            let n_c = sum.n_wts_classes;
            let n_t = if n_c > 0 { v.len() / n_c } else { 0 };
            Some(PyArray1::from_vec(py, v).reshape([n_t, n_c])?)
        }
        None => None,
    };
    let mean_arr = sum.mean_wts_lp.map(|v| PyArray1::from_vec(py, v));
    Ok((
        wts_lp_arr,
        mean_arr,
        sum.n_wts_classes,
        sum.tok_stride,
        sum.origin_sec,
    ))
}

#[pyfunction]
#[pyo3(signature = (grid, m1_wts_lp=None, m1_mean_wts_lp=None, n_m1_wts=NUM_WRITTEN_TS, m1_tok_stride=M1_STRIDE, m1_origin_sec=0.0, bm_preds=None))]
#[allow(clippy::too_many_arguments)]
fn rhythm_grid_written_ts_log_prior(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    m1_wts_lp: Option<&Bound<'_, PyAny>>,
    m1_mean_wts_lp: Option<&Bound<'_, PyAny>>,
    n_m1_wts: usize,
    m1_tok_stride: usize,
    m1_origin_sec: f64,
    bm_preds: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let (inner, _) = extract_py_grid(py, grid)?;
    let wts_lp_vec = match m1_wts_lp.filter(|v| !v.is_none()) {
        Some(v) => Some(extract_f64_2d_any(py, v, "m1_wts_lp")?.0),
        None => None,
    };
    let mean_vec = match m1_mean_wts_lp.filter(|v| !v.is_none()) {
        Some(v) => Some(extract_f64_1d_any(py, v, "m1_mean_wts_lp")?),
        None => None,
    };
    let m1_sum_opt = mean_vec.map(|m_v| Model1WrittenTsSummary {
        wts_lp: wts_lp_vec,
        mean_wts_lp: Some(m_v),
        n_wts_classes: n_m1_wts,
        tok_stride: m1_tok_stride,
        origin_sec: m1_origin_sec,
    });
    let bm_owned = match bm_preds.filter(|v| !v.is_none()) {
        Some(v) => Some(OwnedBmPreds::from_py(py, v)?),
        None => None,
    };
    let bm_view = bm_owned.as_ref().map(OwnedBmPreds::as_view);
    Ok(grid_written_ts_log_prior(
        &inner,
        m1_sum_opt.as_ref(),
        bm_view.as_ref(),
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, grid, eval_cb, emissions=None, config=None, min_margin=0.05))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rhythm_select_best_written_scale_sibling<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    eval_cb: &Bound<'py, PyAny>,
    emissions: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
    min_margin: f64,
) -> PyResult<(
    bool,
    Option<PyObject>,
    Vec<Bound<'py, PyDict>>,
    Option<(String, String, f64, String)>,
)> {
    let n_vec = crate::extract_notes(py, notes)?;
    let p_vec = crate::extract_pedals(py, Some(pedals))?;
    let (inner_grid, orig_hyp) = extract_py_grid(py, grid)?;
    let m1_owned = OwnedM1RefinerBuffers::from_py(py, emissions)?;
    let cfg = extract_rerank_config(config)?;

    let mut cb_py_err: Option<PyErr> = None;
    let sel_res = select_best_written_scale_sibling(
        &n_vec,
        &p_vec,
        &inner_grid,
        orig_hyp.as_deref(),
        &m1_owned.as_prior_input(),
        &cfg,
        min_margin,
        |wins, siblings| -> Result<Vec<Model2GridMetrics>, ReconcilerError> {
            let inner = || -> PyResult<Vec<Model2GridMetrics>> {
                let win_plan = note_window_index_plan(&n_vec, &p_vec, wins);
                let sib_list = PyList::empty(py);
                for sib in siblings {
                    sib_list.append(grid_to_py_raw(py, sib)?)?;
                }
                let res_obj = eval_cb.call1((win_plan, sib_list))?;
                let mut parsed = Vec::new();
                for item in res_obj.try_iter()? {
                    parsed.push(parse_m2_tuple(py, &item?)?);
                }
                Ok(parsed)
            };
            inner().map_err(|e| {
                let msg = e.to_string();
                cb_py_err = Some(e);
                ReconcilerError::InvalidArgument(msg)
            })
        },
    );
    if let Some(e) = cb_py_err.take() {
        return Err(e);
    }
    let sel = sel_res.map_err(rhythm_err)?;

    let mut diags_py = Vec::with_capacity(sel.diagnostics.len());
    for d in &sel.diagnostics {
        diags_py.push(diag_to_py_dict(py, d)?);
    }
    let chosen_raw = match sel.chosen_grid {
        Some(ref g) => Some(grid_to_py_raw(py, g)?),
        None => None,
    };
    let decision_tup = sel
        .decision
        .map(|dec| (dec.from_ts, dec.to_ts, dec.margin, dec.original_hypothesis_kind));

    Ok((
        chosen_raw.is_some(),
        chosen_raw,
        diags_py,
        decision_tup,
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, pedals, candidate_grids, eval_cb, dp_scores=None, beat_metre_scores=None, beat_metre_preds=None, emissions=None, config=None))]
#[allow(clippy::too_many_arguments)]
fn rhythm_rerank_beatgrids_with_model2<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: &Bound<'py, PyAny>,
    candidate_grids: &Bound<'py, PyAny>,
    eval_cb: &Bound<'py, PyAny>,
    dp_scores: Option<Vec<f64>>,
    beat_metre_scores: Option<Vec<f64>>,
    beat_metre_preds: Option<&Bound<'py, PyAny>>,
    emissions: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<(usize, Vec<Bound<'py, PyDict>>)> {
    let n_vec = crate::extract_notes(py, notes)?;
    let p_vec = crate::extract_pedals(py, Some(pedals))?;
    let mut grids_owned: Vec<(BeatGridV2, Option<String>)> = Vec::new();
    for item in candidate_grids.try_iter()? {
        grids_owned.push(extract_py_grid(py, &item?)?);
    }
    let candidates: Vec<RerankCandidate<'_>> = grids_owned
        .iter()
        .map(|(g, k)| RerankCandidate {
            grid: g,
            hypothesis_kind: k.as_deref(),
        })
        .collect();

    let bm_preds_owned: Option<Vec<Option<OwnedBmPreds>>> = match beat_metre_preds {
        Some(seq) if !seq.is_none() => {
            let mut out = Vec::new();
            for item in seq.try_iter()? {
                let obj = item?;
                if obj.is_none() {
                    out.push(None);
                } else {
                    out.push(Some(OwnedBmPreds::from_py(py, &obj)?));
                }
            }
            Some(out)
        }
        _ => None,
    };
    let bm_views: Option<Vec<Option<BeatMetrePredsView<'_>>>> = bm_preds_owned
        .as_ref()
        .map(|v| v.iter().map(|opt| opt.as_ref().map(OwnedBmPreds::as_view)).collect());

    let m1_owned = OwnedM1RefinerBuffers::from_py(py, emissions)?;
    let cfg = extract_rerank_config(config)?;

    let mut cb_py_err: Option<PyErr> = None;
    let rr_res = rerank_beatgrids_with_model2(
        &n_vec,
        &p_vec,
        &candidates,
        dp_scores.as_deref(),
        beat_metre_scores.as_deref(),
        bm_views.as_deref(),
        &m1_owned.as_prior_input(),
        &cfg,
        |wins, win_weights| -> Result<Vec<Model2GridMetrics>, ReconcilerError> {
            let inner = || -> PyResult<Vec<Model2GridMetrics>> {
                let win_plan = note_window_index_plan(&n_vec, &p_vec, wins);
                let w_opt: Option<Vec<f64>> = win_weights.map(|w| w.to_vec());
                let res_obj = eval_cb.call1((win_plan, w_opt))?;
                let mut parsed = Vec::new();
                for item in res_obj.try_iter()? {
                    parsed.push(parse_m2_tuple(py, &item?)?);
                }
                Ok(parsed)
            };
            inner().map_err(|e| {
                let msg = e.to_string();
                cb_py_err = Some(e);
                ReconcilerError::InvalidArgument(msg)
            })
        },
    );
    if let Some(e) = cb_py_err.take() {
        return Err(e);
    }
    let (best_idx, ranked_diags) = rr_res.map_err(rhythm_err)?;

    let mut diags_py = Vec::with_capacity(ranked_diags.len());
    for d in &ranked_diags {
        diags_py.push(diag_to_py_dict(py, d)?);
    }
    Ok((best_idx, diags_py))
}

#[pyfunction]
fn rhythm_parse_scale_probs(
    py: Python<'_>,
    scale_probs: &Bound<'_, PyAny>,
) -> PyResult<Option<(f64, f64, f64)>> {
    let sp = extract_scale_probs_py(py, scale_probs)?;
    Ok(parse_scale_probs(sp).map(|a| (a[0], a[1], a[2])))
}

fn bm_db_log_probs_from_view(
    view: &BeatMetrePredsView<'_>,
    n_b: usize,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if n_b == 0 {
        return Err(PyValueError::new_err("BeatMetre predictions require n_beats > 0"));
    }
    if let Some(p) = view.downbeat_probs {
        if p.len() != n_b {
            return Err(PyValueError::new_err(format!(
                "downbeat_probs length {} != n_beats {n_b}",
                p.len()
            )));
        }
    }
    resolve_downbeat_log_probs(view.downbeat_probs, view.downbeat_logits, n_b).ok_or_else(|| {
        PyValueError::new_err("Missing or non-finite BeatMetre downbeat predictions")
    })
}

#[pyfunction]
fn rhythm_detect_qpb_scale_direction(
    py: Python<'_>,
    scale_probs: &Bound<'_, PyAny>,
) -> PyResult<Option<String>> {
    let Some(sp) = extract_scale_probs_py(py, scale_probs)? else {
        return Ok(None);
    };
    let cfg = QpbScaleRepairConfig::default();
    Ok(detect_qpb_scale_direction(sp, &cfg).map(|d| match d {
        QpbScaleDirection::Half => "half".to_string(),
        QpbScaleDirection::Double => "double".to_string(),
    }))
}

#[pyfunction]
#[pyo3(signature = (grid, bm_preds, direction, n_wts_classes=None))]
fn rhythm_build_qpb_scale_candidates(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    bm_preds: &Bound<'_, PyAny>,
    direction: &str,
    n_wts_classes: Option<usize>,
) -> PyResult<Vec<(String, PyObject, bool)>> {
    let (inner_grid, _) = extract_py_grid(py, grid)?;
    let preds_owned = OwnedBmPreds::from_py(py, bm_preds)?;
    let view = preds_owned.as_view();
    let n_b = inner_grid.beats_sec.len();
    let (log_db, log_not_db) = bm_db_log_probs_from_view(&view, n_b)?;
    let dir = match direction {
        "half" => QpbScaleDirection::Half,
        "double" => QpbScaleDirection::Double,
        other => {
            return Err(PyValueError::new_err(format!(
                "Invalid QPB scale direction {other:?}; expected 'half' or 'double'"
            )));
        }
    };
    let n_wc = n_wts_classes
        .or_else(|| view.written_ts_logits.map(|(_, c)| c))
        .unwrap_or(NUM_WRITTEN_TS);
    let cands = build_qpb_scale_candidates(&inner_grid, &log_db, &log_not_db, dir, n_wc);
    let mut out = Vec::with_capacity(cands.len());
    for c in cands {
        let g_obj = grid_to_py_raw(py, &c.grid)?;
        out.push((c.tag, g_obj, c.preserves_bar_quarters));
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rhythm_select_qpb_scale_candidate(
    py: Python<'_>,
    orig_grid: &Bound<'_, PyAny>,
    orig_scale_probs: &Bound<'_, PyAny>,
    cand_grids: &Bound<'_, PyAny>,
    cand_tags: Vec<String>,
    cand_preserves: Vec<bool>,
    cand_scale_probs: &Bound<'_, PyAny>,
    bm_preds: &Bound<'_, PyAny>,
) -> PyResult<Option<(PyObject, (String, String, String, f64, f64, f64))>> {
    let (inner_orig, _) = extract_py_grid(py, orig_grid)?;
    let orig_sp = extract_scale_probs_py(py, orig_scale_probs)?
        .ok_or_else(|| PyValueError::new_err("Missing or invalid orig_scale_probs"))?;
    let mut grids_vec = Vec::new();
    for item in cand_grids.try_iter()? {
        grids_vec.push(extract_py_grid(py, &item?)?.0);
    }
    if grids_vec.len() != cand_tags.len() || grids_vec.len() != cand_preserves.len() {
        return Err(PyValueError::new_err(
            "cand_grids, cand_tags, and cand_preserves length mismatch",
        ));
    }
    let mut cands = Vec::with_capacity(grids_vec.len());
    for ((g, tag), preserves) in grids_vec
        .into_iter()
        .zip(cand_tags)
        .zip(cand_preserves)
    {
        cands.push(QpbScaleCandidate {
            tag,
            grid: g,
            preserves_bar_quarters: preserves,
        });
    }
    let mut sps_vec = Vec::new();
    for item in cand_scale_probs.try_iter()? {
        sps_vec.push(extract_scale_probs_py(py, &item?)?);
    }
    if sps_vec.len() != cands.len() {
        return Err(PyValueError::new_err(
            "cand_scale_probs length mismatch vs cand_grids",
        ));
    }

    let preds_owned = OwnedBmPreds::from_py(py, bm_preds)?;
    let view = preds_owned.as_view();
    let n_b = inner_orig.beats_sec.len();
    let (log_db, log_not_db) = bm_db_log_probs_from_view(&view, n_b)?;
    let (wts_buf, n_wc) = view
        .written_ts_logits
        .ok_or_else(|| PyValueError::new_err("Missing BeatMetre written_ts_logits"))?;
    let cfg = QpbScaleRepairConfig::default();

    let sel = select_qpb_scale_candidate(
        &inner_orig,
        orig_sp,
        &cands,
        &sps_vec,
        wts_buf,
        n_wc,
        &log_db,
        &log_not_db,
        &cfg,
    );
    match sel {
        Some((chosen, dec)) => {
            let g_obj = grid_to_py_raw(py, &chosen)?;
            Ok(Some((
                g_obj,
                (
                    dec.from_ts,
                    dec.to_ts,
                    dec.tag,
                    dec.p1x_old,
                    dec.p1x_new,
                    dec.gate_margin,
                ),
            )))
        }
        None => Ok(None),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(features_softmax_np, m)?)?;
    m.add_function(wrap_pyfunction!(features_bidirectional_lag_cosine, m)?)?;
    m.add_function(wrap_pyfunction!(features_normalize_timeline_origin_sec, m)?)?;
    m.add_function(wrap_pyfunction!(features_fill_m1_summary_features, m)?)?;
    m.add_function(wrap_pyfunction!(features_extract_beat_sync_features, m)?)?;
    m.add_function(wrap_pyfunction!(features_plan_beat_metre_windows, m)?)?;
    m.add_function(wrap_pyfunction!(features_stitch_beat_metre_predictions, m)?)?;

    m.add_function(wrap_pyfunction!(bm_score_candidate_grid_with_beat_metre, m)?)?;
    m.add_function(wrap_pyfunction!(bm_extract_beat_ts_change_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(bm_decode_octave_viterbi_and_locks, m)?)?;
    m.add_function(wrap_pyfunction!(bm_repair_grid_local_octaves_two_pass, m)?)?;
    m.add_function(wrap_pyfunction!(bm_contiguous_bar_runs, m)?)?;
    m.add_function(wrap_pyfunction!(bm_extract_local_beat_onset_stats, m)?)?;
    m.add_function(wrap_pyfunction!(bm_refine_metre_boundaries_locally, m)?)?;
    m.add_function(wrap_pyfunction!(bm_refine_grid_with_beat_metre, m)?)?;

    m.add_function(wrap_pyfunction!(rhythm_beat_sequence_key, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_compute_beat_metre_candidate_score, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_select_representative_note_windows_plan, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_detect_disputed_time_span, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_select_disputed_note_windows_plan, m)?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_compute_model2_grid_metrics_from_logits,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rhythm_aggregate_candidate_window_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_resolve_comparable_dp_norms, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_has_finite_scale_evidence, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_extract_mean_written_ts_log_probs, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_grid_written_ts_log_prior, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_select_best_written_scale_sibling, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_rerank_beatgrids_with_model2, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_parse_scale_probs, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_detect_qpb_scale_direction, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_build_qpb_scale_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_select_qpb_scale_candidate, m)?)?;
    Ok(())
}

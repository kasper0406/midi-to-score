use std::collections::BTreeMap;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::UserOverrideLock;
use score_domain::metre::MetreSegment;
use score_domain::vocabulary::{
    FRAME_RATE_HZ, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
};
use score_rhythm::{
    accepts_opening_phase_half_shift, analyze_opening_phase_context, build_beat_level_confidence,
    build_short_piece_fallback_grid, generate_opening_phase_anchor_sequences, is_distinct_grid,
    parse_user_locks, prepend_opening_beats_for_notes, reconcile_beats_semi_markov,
    reconcile_beats_topk_with_stats, reconcile_beats_with_opening_parity, reconcile_dp_core,
    resolve_written_ts_per_segment, respects_user_locks, score_beatgrid_under_emissions,
    subtract_intervals, BeatGridHypothesis, DpInvocationStats, EmissionsView, MeasureSpanRow,
    ReconcilerConfig, ReconcilerError,
};

#[derive(Clone)]
enum OwnedFloatBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl OwnedFloatBuf {
    fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    fn as_f32(&self) -> &[f32] {
        match self {
            Self::F32(v) => v,
            Self::F64(_) => unreachable!("as_f32 called on F64 buffer"),
        }
    }

    fn into_f64(self) -> Vec<f64> {
        match self {
            Self::F32(v) => v.into_iter().map(|x| x as f64).collect(),
            Self::F64(v) => v,
        }
    }
}

fn reconcile_err_to_py(err: ReconcilerError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn extract_float_1d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(OwnedFloatBuf, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let len = arr.shape()[0];
        let v = arr.as_array().iter().copied().collect();
        return Ok((OwnedFloatBuf::F32(v), len));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let len = arr.shape()[0];
        let v = arr.as_array().iter().copied().collect();
        return Ok((OwnedFloatBuf::F64(v), len));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr: PyReadonlyArray1<'_, f64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D float array")))?;
    let len = arr.shape()[0];
    let v = arr.as_array().iter().copied().collect();
    Ok((OwnedFloatBuf::F64(v), len))
}

fn extract_float_2d_any(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(OwnedFloatBuf, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let sh = arr.shape();
        let v = arr.as_array().iter().copied().collect();
        return Ok((OwnedFloatBuf::F32(v), sh[0], sh[1]));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = arr.shape();
        let v = arr.as_array().iter().copied().collect();
        return Ok((OwnedFloatBuf::F64(v), sh[0], sh[1]));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?))?;
    let arr: PyReadonlyArray2<'_, f64> = arr_obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D float array")))?;
    let sh = arr.shape();
    let v = arr.as_array().iter().copied().collect();
    Ok((OwnedFloatBuf::F64(v), sh[0], sh[1]))
}

struct OwnedEmissions {
    event_probs: OwnedFloatBuf,
    ibi_probs: OwnedFloatBuf,
    subframe: OwnedFloatBuf,
    grouping_logits: OwnedFloatBuf,
    written_ts_logits: Option<OwnedFloatBuf>,
    ts_change_probs: OwnedFloatBuf,
    phase_sc: Option<OwnedFloatBuf>,
    subbeat_probs: Option<OwnedFloatBuf>,
    ibi_prior: Option<OwnedFloatBuf>,
    n_frames: usize,
    n_tok: usize,
    n_wts_tok: usize,
    n_wts_classes: usize,
}

impl OwnedEmissions {
    fn is_all_f32(&self) -> bool {
        self.event_probs.is_f32()
            && self.ibi_probs.is_f32()
            && self.subframe.is_f32()
            && self.grouping_logits.is_f32()
            && self.written_ts_logits.as_ref().is_none_or(|b| b.is_f32())
            && self.ts_change_probs.is_f32()
            && self.phase_sc.as_ref().is_none_or(|b| b.is_f32())
            && self.subbeat_probs.as_ref().is_none_or(|b| b.is_f32())
            && self.ibi_prior.as_ref().is_none_or(|b| b.is_f32())
    }
}

fn dict_req_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("emissions missing required key {key:?}")))
}

fn extract_emissions(
    py: Python<'_>,
    emissions: &Bound<'_, PyDict>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
    strict_aux_shapes: bool,
    require_wts: bool,
    require_subframe: bool,
) -> PyResult<OwnedEmissions> {
    let ev_obj = dict_req_item(emissions, "event_probs")?;
    let (event_probs, n_frames, ev_c) = extract_float_2d_any(py, &ev_obj, "event_probs")?;
    if ev_c != 3 {
        return Err(PyValueError::new_err(format!(
            "event_probs expected shape ({n_frames}, 3), got ({n_frames}, {ev_c})"
        )));
    }

    let ibi_obj = dict_req_item(emissions, "ibi_probs")?;
    let (ibi_probs, ibi_r, ibi_c) = extract_float_2d_any(py, &ibi_obj, "ibi_probs")?;
    if ibi_r != n_frames || ibi_c != NUM_IBI_BINS {
        return Err(PyValueError::new_err(format!(
            "ibi_probs expected shape ({n_frames}, {NUM_IBI_BINS}), got ({ibi_r}, {ibi_c})"
        )));
    }

    let subframe = if let Some(sf_obj) = emissions.get_item("subframe")? {
        if sf_obj.is_none() {
            if require_subframe {
                return Err(PyValueError::new_err("emissions missing required key \"subframe\""));
            }
            OwnedFloatBuf::F32(Vec::new())
        } else {
            let (sf_buf, sf_n) = extract_float_1d_any(py, &sf_obj, "subframe")?;
            if sf_n != n_frames {
                return Err(PyValueError::new_err(format!(
                    "subframe expected length {n_frames}, got {sf_n}"
                )));
            }
            sf_buf
        }
    } else if require_subframe {
        return Err(PyValueError::new_err("emissions missing required key \"subframe\""));
    } else {
        OwnedFloatBuf::F32(Vec::new())
    };

    let grp_obj = dict_req_item(emissions, "grouping_logits")?;
    let (grouping_logits, n_tok, grp_c) = extract_float_2d_any(py, &grp_obj, "grouping_logits")?;
    if grp_c != NUM_PULSE_GROUPINGS {
        return Err(PyValueError::new_err(format!(
            "grouping_logits expected {NUM_PULSE_GROUPINGS} classes, got {grp_c}"
        )));
    }

    let (written_ts_logits, n_wts_tok, n_wts_classes) =
        if let Some(wts_obj) = emissions.get_item("written_ts_logits")? {
            if wts_obj.is_none() {
                (None, 0, 0)
            } else if let Ok((buf, r, c)) = extract_float_2d_any(py, &wts_obj, "written_ts_logits") {
                if r > 0 && c > 0 {
                    (Some(buf), r, c)
                } else {
                    (None, 0, 0)
                }
            } else {
                (None, 0, 0)
            }
        } else if require_wts && n_frames >= 20 && n_tok > 0 {
            return Err(PyValueError::new_err(
                "emissions missing required key \"written_ts_logits\"",
            ));
        } else {
            (None, 0, 0)
        };

    let chg_obj = dict_req_item(emissions, "ts_change_probs")?;
    let (ts_change_probs, chg_n) = extract_float_1d_any(py, &chg_obj, "ts_change_probs")?;
    if chg_n != n_tok && chg_n != n_frames {
        return Err(PyValueError::new_err(format!(
            "ts_change_probs expected length {n_tok} or {n_frames}, got {chg_n}"
        )));
    }

    let phase_sc = if let Some(ph_obj) = emissions.get_item("phase_sc")? {
        if ph_obj.is_none() {
            None
        } else {
            match extract_float_2d_any(py, &ph_obj, "phase_sc") {
                Ok((buf, r, c)) if r == n_frames && c == 2 => Some(buf),
                Ok((_, r, c)) => {
                    if strict_aux_shapes {
                        return Err(PyValueError::new_err(format!(
                            "phase_sc expected shape ({n_frames}, 2), got ({r}, {c})"
                        )));
                    }
                    None
                }
                Err(e) => {
                    if strict_aux_shapes {
                        return Err(e);
                    }
                    None
                }
            }
        }
    } else {
        None
    };

    let subbeat_probs = if let Some(sb_obj) = emissions.get_item("subbeat_probs")? {
        if sb_obj.is_none() {
            None
        } else {
            match extract_float_1d_any(py, &sb_obj, "subbeat_probs") {
                Ok((buf, n)) if n == n_frames => Some(buf),
                Ok((_, n)) => {
                    if strict_aux_shapes {
                        return Err(PyValueError::new_err(format!(
                            "subbeat_probs expected shape ({n_frames},), got ({n},)"
                        )));
                    }
                    None
                }
                Err(e) => {
                    if strict_aux_shapes {
                        return Err(e);
                    }
                    None
                }
            }
        }
    } else {
        None
    };

    let ibi_prior_buf = if let Some(pr_obj) = ibi_prior {
        if pr_obj.is_none() {
            None
        } else {
            let (buf, n) = extract_float_1d_any(py, pr_obj, "ibi_prior")?;
            if n != NUM_IBI_BINS {
                return Err(PyValueError::new_err(format!(
                    "ibi_prior expected shape ({NUM_IBI_BINS},), got ({n},)"
                )));
            }
            Some(buf)
        }
    } else {
        None
    };

    Ok(OwnedEmissions {
        event_probs,
        ibi_probs,
        subframe,
        grouping_logits,
        written_ts_logits,
        ts_change_probs,
        phase_sc,
        subbeat_probs,
        ibi_prior: ibi_prior_buf,
        n_frames,
        n_tok,
        n_wts_tok,
        n_wts_classes,
    })
}

macro_rules! with_emissions_view {
    ($py:expr, $em:expr, |$view:ident, $prior:ident| $body:expr) => {{
        let em = $em;
        if em.is_all_f32() {
            let wts_slice: &[f32] = match &em.written_ts_logits {
                Some(b) => b.as_f32(),
                None => &[],
            };
            let ph_slice = em.phase_sc.as_ref().map(|b| b.as_f32());
            let sb_slice = em.subbeat_probs.as_ref().map(|b| b.as_f32());
            let $prior: Option<&[f32]> = em.ibi_prior.as_ref().map(|b| b.as_f32());
            let $view = EmissionsView::<f32> {
                event_probs: em.event_probs.as_f32(),
                ibi_probs: em.ibi_probs.as_f32(),
                subframe: em.subframe.as_f32(),
                grouping_logits: em.grouping_logits.as_f32(),
                written_ts_logits: wts_slice,
                ts_change_probs: em.ts_change_probs.as_f32(),
                phase_sc: ph_slice,
                subbeat_probs: sb_slice,
                n_frames: em.n_frames,
                n_tok: em.n_tok,
                n_wts_tok: em.n_wts_tok,
                n_wts_classes: em.n_wts_classes,
            };
            $py.allow_threads(|| $body)
        } else {
            let ev = em.event_probs.into_f64();
            let ibi = em.ibi_probs.into_f64();
            let sf = em.subframe.into_f64();
            let grp = em.grouping_logits.into_f64();
            let wts = em
                .written_ts_logits
                .map(|b| b.into_f64())
                .unwrap_or_default();
            let chg = em.ts_change_probs.into_f64();
            let ph = em.phase_sc.map(|b| b.into_f64());
            let sb = em.subbeat_probs.map(|b| b.into_f64());
            let pr = em.ibi_prior.map(|b| b.into_f64());
            let $prior: Option<&[f64]> = pr.as_deref();
            let $view = EmissionsView::<f64> {
                event_probs: &ev,
                ibi_probs: &ibi,
                subframe: &sf,
                grouping_logits: &grp,
                written_ts_logits: &wts,
                ts_change_probs: &chg,
                phase_sc: ph.as_deref(),
                subbeat_probs: sb.as_deref(),
                n_frames: em.n_frames,
                n_tok: em.n_tok,
                n_wts_tok: em.n_wts_tok,
                n_wts_classes: em.n_wts_classes,
            };
            $py.allow_threads(|| $body)
        }
    }};
}

fn extract_config(obj: Option<&Bound<'_, PyAny>>) -> PyResult<ReconcilerConfig> {
    let mut cfg = ReconcilerConfig::default();
    let Some(c) = obj else {
        return Ok(cfg);
    };
    if c.is_none() {
        return Ok(cfg);
    }

    let get_usize = |name: &str, min_val: isize, max_val: Option<isize>| -> PyResult<usize> {
        let v: isize = c.getattr(name)?.extract()?;
        let clamped = match max_val {
            Some(hi) => v.max(min_val).min(hi),
            None => v.max(min_val),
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
    if c.hasattr("apply_grouping_piece_prior")? {
        cfg.apply_grouping_piece_prior = get_bool("apply_grouping_piece_prior")?;
    }
    Ok(cfg)
}

fn extract_notes_lenient(py: Python<'_>, seq_opt: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NoteEvent>> {
    let Some(seq) = seq_opt else {
        return Ok(Vec::new());
    };
    if seq.is_none() {
        return Ok(Vec::new());
    }
    let attr_on = intern!(py, "onset_sec");
    let attr_off = intern!(py, "offset_sec");
    let attr_pitch = intern!(py, "pitch");
    let attr_vel = intern!(py, "velocity");
    let attr_id = intern!(py, "note_id");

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
            continue;
        }
        let onset_sec: f64 = match obj.getattr(attr_on) {
            Ok(v) => v.extract().unwrap_or(0.0),
            Err(_) => 0.0,
        };
        let offset_sec: f64 = match obj.getattr(attr_off) {
            Ok(v) if !v.is_none() => v.extract().unwrap_or(onset_sec),
            _ => onset_sec,
        };
        let pitch: i32 = match obj.getattr(attr_pitch) {
            Ok(v) if !v.is_none() => v.extract().unwrap_or(60),
            _ => 60,
        };
        let velocity: i32 = match obj.getattr(attr_vel) {
            Ok(v) if !v.is_none() => v.extract().unwrap_or(64),
            _ => 64,
        };
        let note_id: String = match obj.getattr(attr_id) {
            Ok(v) if !v.is_none() => v.extract().unwrap_or_default(),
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
    Ok(out)
}

fn extract_locks_opt(
    py: Python<'_>,
    locks_opt: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<UserOverrideLock>> {
    match locks_opt {
        Some(obj) if !obj.is_none() => crate::parse_locks(py, obj),
        _ => Ok(Vec::new()),
    }
}

fn extract_grid(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<BeatGridV2> {
    if let Ok(nbg) = obj.extract::<PyRef<'_, crate::NativeBeatGrid>>() {
        return Ok(nbg.inner.clone());
    }
    let mut inner = if obj.hasattr("_ensure_native")? {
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
            for (k_any, v_any) in dbg_dict.iter() {
                if let (Ok(k), Ok(v)) = (k_any.extract::<String>(), v_any.extract::<f64>()) {
                    inner.debug.insert(k, v);
                }
            }
        }
    }
    Ok(inner)
}

type SegTuple = (i32, i32, usize, usize, f64, Option<usize>, f64);

fn segs_to_tuples(segs: &[MetreSegment]) -> Vec<SegTuple> {
    segs.iter()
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
        .collect()
}

fn locks_to_tuples<'py>(
    py: Python<'py>,
    locks: &[UserOverrideLock],
) -> PyResult<Vec<(&'static str, f64, Option<f64>, PyObject)>> {
    let mut out = Vec::with_capacity(locks.len());
    for lk in locks {
        out.push((
            lk.kind.as_str(),
            lk.time_sec,
            lk.end_time_sec,
            crate::lock_value_to_py(py, lk.value)?,
        ));
    }
    Ok(out)
}

fn grid_to_py_raw<'py>(
    py: Python<'py>,
    grid: &BeatGridV2,
    hyp_kind: Option<&str>,
) -> PyResult<PyObject> {
    let debug_dict = PyDict::new(py);
    for (k, &v) in &grid.debug {
        debug_dict.set_item(k, v)?;
    }
    if let Some(kind) = hyp_kind {
        debug_dict.set_item("hypothesis_kind", kind)?;
    }
    let segs = segs_to_tuples(&grid.metre_segments);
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

fn hyps_to_py_list<'py>(py: Python<'py>, hyps: &[BeatGridHypothesis]) -> PyResult<PyObject> {
    let list = PyList::empty(py);
    for h in hyps {
        list.append(grid_to_py_raw(py, &h.grid, Some(h.kind.as_str()))?)?;
    }
    Ok(list.into_any().unbind())
}

fn stats_to_py_dict<'py>(py: Python<'py>, stats: DpInvocationStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("primary_dp_calls", stats.primary_dp_calls)?;
    d.set_item("tempo_ref_dp_calls", stats.tempo_ref_dp_calls)?;
    d.set_item("candidate_dp_calls", stats.candidate_dp_calls)?;
    d.set_item("total_dp_calls", stats.total_dp_calls)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    event_probs,
    ibi_probs,
    subframe,
    grouping_logits,
    ts_change_probs,
    locked_db_frames,
    locked_db_times,
    locked_beat_frames,
    locked_beat_times,
    grouping_locks,
    tempo_scale_locks,
    ibi_prior=None,
    phase_sc=None,
    subbeat_probs=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
fn rhythm_reconcile_dp_core(
    py: Python<'_>,
    event_probs: &Bound<'_, PyAny>,
    ibi_probs: &Bound<'_, PyAny>,
    subframe: &Bound<'_, PyAny>,
    grouping_logits: &Bound<'_, PyAny>,
    ts_change_probs: &Bound<'_, PyAny>,
    locked_db_frames: Vec<usize>,
    locked_db_times: Vec<f64>,
    locked_beat_frames: Vec<usize>,
    locked_beat_times: Vec<f64>,
    grouping_locks: Vec<(usize, usize, usize)>,
    tempo_scale_locks: Vec<(usize, usize, f64)>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
    phase_sc: Option<&Bound<'_, PyAny>>,
    subbeat_probs: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, f64, usize)> {
    let cfg = extract_config(config)?;
    let (ev, n_frames, ev_c) = extract_float_2d_any(py, event_probs, "event_probs")?;
    if ev_c != 3 {
        return Err(PyValueError::new_err("event_probs must have 3 columns"));
    }
    let (ibi, ibi_r, ibi_c) = extract_float_2d_any(py, ibi_probs, "ibi_probs")?;
    if ibi_r != n_frames || ibi_c != NUM_IBI_BINS {
        return Err(PyValueError::new_err("ibi_probs shape mismatch"));
    }
    let (sf, sf_n) = extract_float_1d_any(py, subframe, "subframe")?;
    if sf_n != n_frames {
        return Err(PyValueError::new_err("subframe shape mismatch"));
    }
    let (grp, n_tok, grp_c) = extract_float_2d_any(py, grouping_logits, "grouping_logits")?;
    if grp_c != NUM_PULSE_GROUPINGS {
        return Err(PyValueError::new_err("grouping_logits shape mismatch"));
    }
    let (chg, chg_n) = extract_float_1d_any(py, ts_change_probs, "ts_change_probs")?;
    if chg_n != n_tok && chg_n != n_frames {
        return Err(PyValueError::new_err("ts_change_probs length mismatch"));
    }
    let ph = match phase_sc {
        Some(obj) if !obj.is_none() => {
            let (b, r, c) = extract_float_2d_any(py, obj, "phase_sc")?;
            if r != n_frames || c != 2 {
                return Err(PyValueError::new_err("phase_sc shape mismatch"));
            }
            Some(b)
        }
        _ => None,
    };
    let sb = match subbeat_probs {
        Some(obj) if !obj.is_none() => {
            let (b, n) = extract_float_1d_any(py, obj, "subbeat_probs")?;
            if n != n_frames {
                return Err(PyValueError::new_err("subbeat_probs shape mismatch"));
            }
            Some(b)
        }
        _ => None,
    };
    let pr = match ibi_prior {
        Some(obj) if !obj.is_none() => {
            let (b, n) = extract_float_1d_any(py, obj, "ibi_prior")?;
            if n != NUM_IBI_BINS {
                return Err(PyValueError::new_err("ibi_prior shape mismatch"));
            }
            Some(b)
        }
        _ => None,
    };

    let all_f32 = ev.is_f32()
        && ibi.is_f32()
        && sf.is_f32()
        && grp.is_f32()
        && chg.is_f32()
        && ph.as_ref().is_none_or(|b| b.is_f32())
        && sb.as_ref().is_none_or(|b| b.is_f32())
        && pr.as_ref().is_none_or(|b| b.is_f32());

    let out = if all_f32 {
        py.allow_threads(|| {
            reconcile_dp_core(
                ev.as_f32(),
                ibi.as_f32(),
                sf.as_f32(),
                grp.as_f32(),
                chg.as_f32(),
                ph.as_ref().map(|b| b.as_f32()),
                sb.as_ref().map(|b| b.as_f32()),
                n_frames,
                n_tok,
                &locked_db_frames,
                &locked_db_times,
                &locked_beat_frames,
                &locked_beat_times,
                &grouping_locks,
                &tempo_scale_locks,
                pr.as_ref().map(|b| b.as_f32()),
                &cfg,
            )
        })
    } else {
        let ev64 = ev.into_f64();
        let ibi64 = ibi.into_f64();
        let sf64 = sf.into_f64();
        let grp64 = grp.into_f64();
        let chg64 = chg.into_f64();
        let ph64 = ph.map(|b| b.into_f64());
        let sb64 = sb.map(|b| b.into_f64());
        let pr64 = pr.map(|b| b.into_f64());
        py.allow_threads(|| {
            reconcile_dp_core(
                &ev64,
                &ibi64,
                &sf64,
                &grp64,
                &chg64,
                ph64.as_deref(),
                sb64.as_deref(),
                n_frames,
                n_tok,
                &locked_db_frames,
                &locked_db_times,
                &locked_beat_frames,
                &locked_beat_times,
                &grouping_locks,
                &tempo_scale_locks,
                pr64.as_deref(),
                &cfg,
            )
        })
    }
    .map_err(reconcile_err_to_py)?;

    Ok((
        out.beats_sec,
        out.downbeat_indices,
        out.bar_groupings,
        out.beat_confs,
        out.dp_score,
        out.num_candidates,
    ))
}

fn empty_grid_domain() -> BeatGridV2 {
    BeatGridV2::new(
        Vec::new(),
        Vec::new(),
        vec![MetreSegment {
            start_bar: 0,
            end_bar: 1,
            pulse_grouping_id: 2,
            written_ts_id: 0,
            quarters_per_beat: 1.0,
            runner_up_ts_id: None,
            ts_margin: 0.0,
        }],
        0,
        120.0,
        Vec::new(),
        Vec::new(),
        BTreeMap::new(),
    )
}

fn is_short_event_probs(emissions: &Bound<'_, PyDict>) -> PyResult<bool> {
    let ev_obj = dict_req_item(emissions, "event_probs")?;
    Ok(ev_obj.len().unwrap_or(0) < 20)
}

#[pyfunction]
#[pyo3(signature = (emissions, locks=None, config=None, ibi_prior=None))]
fn rhythm_reconcile_beats_semi_markov(
    py: Python<'_>,
    emissions: &Bound<'_, PyDict>,
    locks: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    let cfg = extract_config(config)?;
    let parsed_locks = extract_locks_opt(py, locks)?;
    if is_short_event_probs(emissions)? {
        return grid_to_py_raw(py, &empty_grid_domain(), None);
    }
    let em = extract_emissions(py, emissions, ibi_prior, true, true, true)?;
    let grid = with_emissions_view!(py, em, |view, prior| {
        reconcile_beats_semi_markov(&view, &parsed_locks, &cfg, prior)
    })
    .map_err(reconcile_err_to_py)?;
    grid_to_py_raw(py, &grid, None)
}

#[pyfunction]
#[pyo3(signature = (grid, emissions, config=None, ibi_prior=None))]
fn rhythm_score_beatgrid_under_emissions(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    emissions: &Bound<'_, PyDict>,
    config: Option<&Bound<'_, PyAny>>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
) -> PyResult<(f64, f64)> {
    let grid_val = extract_grid(py, grid)?;
    let cfg = extract_config(config)?;
    if grid_val.beats_sec.is_empty() {
        return Ok((0.0, 0.0));
    }
    let Some(ev_obj) = emissions.get_item("event_probs")? else {
        return Ok((0.0, 0.0));
    };
    if ev_obj.is_none() || ev_obj.len().unwrap_or(0) < 20 {
        return Ok((0.0, 0.0));
    }
    let em = extract_emissions(py, emissions, ibi_prior, false, false, false)?;
    with_emissions_view!(py, em, |view, prior| {
        score_beatgrid_under_emissions(&grid_val, &view, &cfg, prior)
    })
    .map_err(reconcile_err_to_py)
}

#[pyfunction]
#[pyo3(signature = (emissions, notes=None, locks=None, config=None, ibi_prior=None))]
fn rhythm_reconcile_beats_with_opening_parity(
    py: Python<'_>,
    emissions: &Bound<'_, PyDict>,
    notes: Option<&Bound<'_, PyAny>>,
    locks: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    let cfg = extract_config(config)?;
    let parsed_locks = extract_locks_opt(py, locks)?;
    let parsed_notes = extract_notes_lenient(py, notes)?;
    if is_short_event_probs(emissions)? {
        let mut g = empty_grid_domain();
        g.debug.insert("comparable_dp_score".to_string(), 0.0);
        g.debug.insert("comparable_dp_score_per_beat".to_string(), 0.0);
        return hyps_to_py_list(
            py,
            &[BeatGridHypothesis {
                grid: g,
                kind: "primary".to_string(),
            }],
        );
    }
    let notes_opt: Option<&[NoteEvent]> = if parsed_notes.is_empty() {
        None
    } else {
        Some(&parsed_notes)
    };
    let em = extract_emissions(py, emissions, ibi_prior, true, true, true)?;
    let hyps = with_emissions_view!(py, em, |view, prior| {
        reconcile_beats_with_opening_parity(&view, notes_opt, &parsed_locks, &cfg, prior)
    })
    .map_err(reconcile_err_to_py)?;
    hyps_to_py_list(py, &hyps)
}

#[pyfunction]
#[pyo3(signature = (emissions, notes=None, k=4, locks=None, config=None, ibi_prior=None, gate_by_ambiguity=true))]
#[allow(clippy::too_many_arguments)]
fn rhythm_reconcile_beats_topk(
    py: Python<'_>,
    emissions: &Bound<'_, PyDict>,
    notes: Option<&Bound<'_, PyAny>>,
    k: usize,
    locks: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
    ibi_prior: Option<&Bound<'_, PyAny>>,
    gate_by_ambiguity: bool,
) -> PyResult<(PyObject, PyObject)> {
    let cfg = extract_config(config)?;
    let parsed_locks = extract_locks_opt(py, locks)?;
    let parsed_notes = extract_notes_lenient(py, notes)?;
    if is_short_event_probs(emissions)? {
        let mut g = empty_grid_domain();
        g.debug.insert("comparable_dp_score".to_string(), 0.0);
        g.debug.insert("comparable_dp_score_per_beat".to_string(), 0.0);
        let py_hyps = hyps_to_py_list(
            py,
            &[BeatGridHypothesis {
                grid: g,
                kind: "primary".to_string(),
            }],
        )?;
        let py_stats = stats_to_py_dict(py, DpInvocationStats::default())?
            .into_any()
            .unbind();
        return Ok((py_hyps, py_stats));
    }
    let notes_opt: Option<&[NoteEvent]> = if parsed_notes.is_empty() {
        None
    } else {
        Some(&parsed_notes)
    };
    let em = extract_emissions(py, emissions, ibi_prior, true, true, true)?;
    let (hyps, stats) = with_emissions_view!(py, em, |view, prior| {
        reconcile_beats_topk_with_stats(
            &view,
            notes_opt,
            k,
            &parsed_locks,
            &cfg,
            prior,
            gate_by_ambiguity,
        )
    })
    .map_err(reconcile_err_to_py)?;
    let py_hyps = hyps_to_py_list(py, &hyps)?;
    let py_stats = stats_to_py_dict(py, stats)?.into_any().unbind();
    Ok((py_hyps, py_stats))
}

#[pyfunction]
#[pyo3(signature = (
    grid,
    notes,
    locks=None,
    trigger_tol_beats=0.25,
    min_trigger_sec=0.15,
    stop_tol_beats=0.08,
    max_prepend=8,
    reference_grid=None,
    require_tempo_evidence=false,
))]
#[allow(clippy::too_many_arguments)]
fn rhythm_prepend_opening_beats_for_notes(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    notes: &Bound<'_, PyAny>,
    locks: Option<&Bound<'_, PyAny>>,
    trigger_tol_beats: f64,
    min_trigger_sec: f64,
    stop_tol_beats: f64,
    max_prepend: usize,
    reference_grid: Option<&Bound<'_, PyAny>>,
    require_tempo_evidence: bool,
) -> PyResult<PyObject> {
    let grid_val = extract_grid(py, grid)?;
    let parsed_notes = extract_notes_lenient(py, Some(notes))?;
    let parsed_locks = extract_locks_opt(py, locks)?;
    let ref_val = match reference_grid {
        Some(obj) if !obj.is_none() => Some(extract_grid(py, obj)?),
        _ => None,
    };
    let out = py.allow_threads(|| {
        prepend_opening_beats_for_notes(
            &grid_val,
            &parsed_notes,
            &parsed_locks,
            trigger_tol_beats,
            min_trigger_sec,
            stop_tol_beats,
            max_prepend,
            ref_val.as_ref(),
            require_tempo_evidence,
        )
    });
    grid_to_py_raw(py, &out, None)
}

#[pyfunction]
#[pyo3(signature = (primary, emissions, notes=None, locks=None))]
fn rhythm_analyze_opening_phase_context(
    py: Python<'_>,
    primary: &Bound<'_, PyAny>,
    emissions: &Bound<'_, PyDict>,
    notes: Option<&Bound<'_, PyAny>>,
    locks: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(PyObject, f64, f64, f64, f64, bool)>> {
    let prim_val = extract_grid(py, primary)?;
    let parsed_notes = extract_notes_lenient(py, notes)?;
    let notes_opt: Option<&[NoteEvent]> = if parsed_notes.is_empty() {
        None
    } else {
        Some(&parsed_notes)
    };
    let parsed_locks = extract_locks_opt(py, locks)?;
    let Some(ev_obj) = emissions.get_item("event_probs")? else {
        return Ok(None);
    };
    if ev_obj.is_none() {
        return Ok(None);
    }
    let (ev_buf, n_frames, ev_c) = extract_float_2d_any(py, &ev_obj, "event_probs")?;
    if ev_c != 3 || n_frames < 40 {
        return Ok(None);
    }
    let ph_buf = if let Some(ph_obj) = emissions.get_item("phase_sc")? {
        if ph_obj.is_none() {
            None
        } else {
            match extract_float_2d_any(py, &ph_obj, "phase_sc") {
                Ok((b, r, c)) if r == n_frames && c == 2 => Some(b),
                _ => None,
            }
        }
    } else {
        None
    };

    let ctx_opt = if ev_buf.is_f32() && ph_buf.as_ref().is_none_or(|b| b.is_f32()) {
        py.allow_threads(|| {
            analyze_opening_phase_context(
                &prim_val,
                ev_buf.as_f32(),
                ph_buf.as_ref().map(|b| b.as_f32()),
                n_frames,
                notes_opt,
                &parsed_locks,
            )
        })
    } else {
        let ev64 = ev_buf.into_f64();
        let ph64 = ph_buf.map(|b| b.into_f64());
        py.allow_threads(|| {
            analyze_opening_phase_context(
                &prim_val,
                &ev64,
                ph64.as_deref(),
                n_frames,
                notes_opt,
                &parsed_locks,
            )
        })
    };

    match ctx_opt {
        None => Ok(None),
        Some(ctx) => {
            let raw_open = grid_to_py_raw(py, &ctx.open_ref, None)?;
            Ok(Some((
                raw_open,
                ctx.ibi0,
                ctx.mean_logodds_margin,
                ctx.mean_onset_prob,
                ctx.mean_phase_cos,
                ctx.skipped,
            )))
        }
    }
}

#[pyfunction]
#[pyo3(signature = (open_ref, ibi0, emissions, locks=None, config=None))]
fn rhythm_opening_phase_anchor_sequences(
    py: Python<'_>,
    open_ref: &Bound<'_, PyAny>,
    ibi0: f64,
    emissions: &Bound<'_, PyDict>,
    locks: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<(usize, Vec<(&'static str, f64, Option<f64>, PyObject)>)>> {
    let open_val = extract_grid(py, open_ref)?;
    let parsed_locks = extract_locks_opt(py, locks)?;
    let cfg = extract_config(config)?;
    let ev_obj = dict_req_item(emissions, "event_probs")?;
    let (ev_buf, n_frames, ev_c) = extract_float_2d_any(py, &ev_obj, "event_probs")?;
    if ev_c != 3 {
        return Err(PyValueError::new_err("event_probs shape mismatch"));
    }
    let sf_obj = dict_req_item(emissions, "subframe")?;
    let (sf_buf, sf_n) = extract_float_1d_any(py, &sf_obj, "subframe")?;
    if sf_n != n_frames {
        return Err(PyValueError::new_err("subframe shape mismatch"));
    }
    let ph_buf = if let Some(ph_obj) = emissions.get_item("phase_sc")? {
        if ph_obj.is_none() {
            None
        } else {
            match extract_float_2d_any(py, &ph_obj, "phase_sc") {
                Ok((b, r, c)) if r == n_frames && c == 2 => Some(b),
                _ => None,
            }
        }
    } else {
        None
    };

    let seqs = if ev_buf.is_f32()
        && sf_buf.is_f32()
        && ph_buf.as_ref().is_none_or(|b| b.is_f32())
    {
        py.allow_threads(|| {
            generate_opening_phase_anchor_sequences(
                &open_val,
                ibi0,
                ev_buf.as_f32(),
                sf_buf.as_f32(),
                ph_buf.as_ref().map(|b| b.as_f32()),
                n_frames,
                &parsed_locks,
                &cfg,
            )
        })
    } else {
        let ev64 = ev_buf.into_f64();
        let sf64 = sf_buf.into_f64();
        let ph64 = ph_buf.map(|b| b.into_f64());
        py.allow_threads(|| {
            generate_opening_phase_anchor_sequences(
                &open_val,
                ibi0,
                &ev64,
                &sf64,
                ph64.as_deref(),
                n_frames,
                &parsed_locks,
                &cfg,
            )
        })
    };

    let mut out = Vec::with_capacity(seqs.len());
    for (count, lks) in seqs {
        out.push((count, locks_to_tuples(py, &lks)?));
    }
    Ok(out)
}

#[pyfunction]
fn rhythm_accepts_opening_phase_half_shift(
    py: Python<'_>,
    primary: &Bound<'_, PyAny>,
    open_ref: &Bound<'_, PyAny>,
    ibi0: f64,
    cand: &Bound<'_, PyAny>,
    locks: &Bound<'_, PyAny>,
    anchor_count: usize,
) -> PyResult<bool> {
    let prim_val = extract_grid(py, primary)?;
    let open_val = extract_grid(py, open_ref)?;
    let cand_val = extract_grid(py, cand)?;
    let parsed_locks = crate::parse_locks(py, locks)?;
    Ok(py.allow_threads(|| {
        accepts_opening_phase_half_shift(
            &prim_val,
            &open_val,
            ibi0,
            &cand_val,
            &parsed_locks,
            anchor_count,
        )
    }))
}

#[pyfunction]
fn rhythm_subtract_intervals(
    lo: f64,
    hi: f64,
    blocked: Vec<(f64, f64)>,
) -> Vec<(f64, f64)> {
    subtract_intervals(lo, hi, &blocked)
}

#[pyfunction]
#[pyo3(signature = (grid, locks, emissions=None, reference_grid=None, require_tempo_evidence=false))]
fn rhythm_respects_user_locks(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    locks: &Bound<'_, PyAny>,
    emissions: Option<&Bound<'_, PyDict>>,
    reference_grid: Option<&Bound<'_, PyAny>>,
    require_tempo_evidence: bool,
) -> PyResult<bool> {
    let parsed_locks = crate::parse_locks(py, locks)?;
    if parsed_locks.is_empty() {
        return Ok(true);
    }
    let grid_val = extract_grid(py, grid)?;
    let ref_val = match reference_grid {
        Some(obj) if !obj.is_none() => Some(extract_grid(py, obj)?),
        _ => None,
    };
    let (ibi_flat, n_ibi_frames) = if let Some(em_dict) = emissions {
        if let Some(ibi_obj) = em_dict.get_item("ibi_probs")? {
            if !ibi_obj.is_none() {
                let (b, r, c) = extract_float_2d_any(py, &ibi_obj, "ibi_probs")?;
                if r > 0 && c == NUM_IBI_BINS {
                    (Some(b.into_f64()), r)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        }
    } else {
        (None, 0)
    };

    Ok(py.allow_threads(|| {
        respects_user_locks(
            &grid_val,
            &parsed_locks,
            ibi_flat.as_deref(),
            n_ibi_frames,
            ref_val.as_ref(),
            require_tempo_evidence,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (beats_sec, downbeat_indices, bar_groupings, written_ts_logits, locks=None, config=None, n_frames=None))]
#[allow(clippy::too_many_arguments)]
fn rhythm_resolve_written_ts_per_segment(
    py: Python<'_>,
    beats_sec: Vec<f64>,
    downbeat_indices: Vec<usize>,
    bar_groupings: Vec<usize>,
    written_ts_logits: &Bound<'_, PyAny>,
    locks: Option<&Bound<'_, PyAny>>,
    config: Option<&Bound<'_, PyAny>>,
    n_frames: Option<usize>,
) -> PyResult<Vec<SegTuple>> {
    let parsed_locks = extract_locks_opt(py, locks)?;
    let cfg = extract_config(config)?;
    let (wts_buf, n_wts_tok, n_wts_classes) =
        extract_float_2d_any(py, written_ts_logits, "written_ts_logits")?;
    let segs = if wts_buf.is_f32() {
        py.allow_threads(|| {
            resolve_written_ts_per_segment(
                &beats_sec,
                &downbeat_indices,
                &bar_groupings,
                wts_buf.as_f32(),
                n_wts_tok,
                n_wts_classes,
                &parsed_locks,
                &cfg,
                n_frames,
            )
        })
    } else {
        let wts64 = wts_buf.into_f64();
        py.allow_threads(|| {
            resolve_written_ts_per_segment(
                &beats_sec,
                &downbeat_indices,
                &bar_groupings,
                &wts64,
                n_wts_tok,
                n_wts_classes,
                &parsed_locks,
                &cfg,
                n_frames,
            )
        })
    }
    .map_err(reconcile_err_to_py)?;
    Ok(segs_to_tuples(&segs))
}

#[pyfunction]
fn rhythm_is_distinct_grid(
    py: Python<'_>,
    cand: &Bound<'_, PyAny>,
    existing: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let cand_val = extract_grid(py, cand)?;
    let mut ex_vals = Vec::with_capacity(existing.len().unwrap_or(0));
    for item in existing.try_iter()? {
        ex_vals.push(extract_grid(py, &item?)?);
    }
    Ok(py.allow_threads(|| is_distinct_grid(&cand_val, &ex_vals)))
}

#[pyfunction]
#[pyo3(signature = (locks, n_frames, n_wts_classes=None))]
fn rhythm_parse_user_locks<'py>(
    py: Python<'py>,
    locks: &Bound<'_, PyAny>,
    n_frames: usize,
    n_wts_classes: Option<usize>,
) -> PyResult<(
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Vec<(usize, usize, usize)>,
    Vec<(usize, usize, f64)>,
)> {
    let parsed_locks = crate::parse_locks(py, locks)?;
    let out = parse_user_locks(&parsed_locks, n_frames, n_wts_classes).map_err(reconcile_err_to_py)?;
    let db_dict = PyDict::new(py);
    for (f, t) in out.locked_db_frames.into_iter().zip(out.locked_db_times) {
        db_dict.set_item(f, t)?;
    }
    let bt_dict = PyDict::new(py);
    for (f, t) in out.locked_beat_frames.into_iter().zip(out.locked_beat_times) {
        bt_dict.set_item(f, t)?;
    }
    Ok((db_dict, bt_dict, out.grouping_locks, out.tempo_scale_locks))
}

#[pyfunction]
#[pyo3(signature = (event_probs, subframe, max_candidates, locked_frames, block_size=4))]
fn rhythm_select_candidates<'py>(
    py: Python<'py>,
    event_probs: &Bound<'_, PyAny>,
    subframe: &Bound<'_, PyAny>,
    max_candidates: usize,
    locked_frames: Vec<usize>,
    block_size: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f64>>)> {
    // Delegate candidate selection consistency via bounded DP selection rules
    let (ev, n_frames, ev_c) = extract_float_2d_any(py, event_probs, "event_probs")?;
    if ev_c != 3 {
        return Err(PyValueError::new_err("event_probs shape mismatch"));
    }
    let (sf, sf_n) = extract_float_1d_any(py, subframe, "subframe")?;
    if sf_n != n_frames {
        return Err(PyValueError::new_err("subframe shape mismatch"));
    }
    let ev64 = ev.into_f64();
    let sf64 = sf.into_f64();
    let mut chosen = vec![false; n_frames];
    let mut locked = vec![false; n_frames];
    let mut num_chosen = 0usize;
    let mut num_locked = 0usize;
    for lf in locked_frames {
        if lf < n_frames {
            if !locked[lf] {
                locked[lf] = true;
                num_locked += 1;
            }
            if !chosen[lf] {
                chosen[lf] = true;
                num_chosen += 1;
            }
        }
    }
    let mut p_ev = vec![0.0_f64; n_frames];
    for f in 0..n_frames {
        p_ev[f] = ev64[f * 3 + 1] + ev64[f * 3 + 2];
    }
    let bs = block_size.max(1);
    for start in (0..n_frames).step_by(bs) {
        let end = (start + bs).min(n_frames);
        let mut best_f = start;
        let mut best_v = p_ev[start];
        for (f, &v) in p_ev.iter().enumerate().take(end).skip(start + 1) {
            if v > best_v {
                best_v = v;
                best_f = f;
            }
        }
        if !chosen[best_f] {
            chosen[best_f] = true;
            num_chosen += 1;
        }
    }
    if num_chosen < max_candidates && n_frames >= 3 {
        let mut peaks = Vec::new();
        for t in 1..(n_frames - 1) {
            if !chosen[t] && p_ev[t] >= p_ev[t - 1] && p_ev[t] >= p_ev[t + 1] && p_ev[t] > 0.02 {
                peaks.push((p_ev[t], t));
            }
        }
        peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, t) in peaks {
            if num_chosen >= max_candidates {
                break;
            }
            chosen[t] = true;
            num_chosen += 1;
        }
    }
    if num_chosen > max_candidates {
        let mut protected = locked;
        let mut num_prot = num_locked;
        let cbb = score_rhythm::COARSE_BRIDGE_BLOCK;
        let num_coarse = n_frames.div_ceil(cbb);
        if num_prot + num_coarse <= max_candidates {
            for start in (0..n_frames).step_by(cbb) {
                let end = (start + cbb).min(n_frames);
                let mut best_f = start;
                let mut best_v = -1.0_f64;
                for (f, &v) in p_ev.iter().enumerate().take(end).skip(start) {
                    if chosen[f] && v > best_v {
                        best_v = v;
                        best_f = f;
                    }
                }
                if best_v >= 0.0 && !protected[best_f] {
                    protected[best_f] = true;
                    num_prot += 1;
                }
            }
        }
        let mut unlocked = Vec::new();
        for f in 0..n_frames {
            if chosen[f] && !protected[f] {
                unlocked.push((p_ev[f], f));
                chosen[f] = false;
            }
        }
        unlocked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let keep_n = max_candidates.saturating_sub(num_prot.max(num_locked));
        for (_, f) in unlocked.into_iter().take(keep_n) {
            chosen[f] = true;
        }
    }
    let mut frames = Vec::new();
    let mut times = Vec::new();
    for f in 0..n_frames {
        if chosen[f] {
            frames.push(f as i32);
            times.push(((f as f64) + sf64[f]) / FRAME_RATE_HZ);
        }
    }
    Ok((PyArray1::from_vec(py, frames), PyArray1::from_vec(py, times)))
}

#[pyfunction]
#[pyo3(signature = (work_notes, work_locks=None))]
fn rhythm_build_short_piece_fallback_grid(
    py: Python<'_>,
    work_notes: &Bound<'_, PyAny>,
    work_locks: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    let parsed_notes = extract_notes_lenient(py, Some(work_notes))?;
    let parsed_locks = extract_locks_opt(py, work_locks)?;
    let grid = py
        .allow_threads(|| {
            build_short_piece_fallback_grid(&parsed_notes, &parsed_locks, BTreeMap::new())
        })
        .map_err(reconcile_err_to_py)?;
    grid_to_py_raw(py, &grid, None)
}

#[pyfunction]
#[pyo3(signature = (grid, octave_probs, measure_map=None))]
fn rhythm_build_beat_level_confidence<'py>(
    py: Python<'py>,
    grid: &Bound<'_, PyAny>,
    octave_probs: &Bound<'_, PyAny>,
    measure_map: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let grid_val = extract_grid(py, grid)?;
    let (probs_flat, n_rows, n_cols) = match extract_float_2d_any(py, octave_probs, "octave_probs") {
        Ok((b, r, c)) => (b.into_f64(), r, c),
        Err(_) => (Vec::new(), 0, 0),
    };
    let m_rows: Option<Vec<MeasureSpanRow>> = match measure_map {
        Some(mm) if !mm.is_none() => {
            let mut rows = Vec::new();
            for item in mm.try_iter()? {
                let obj = item?;
                let d = obj.downcast::<PyDict>()?;
                let measure: i32 = dict_req_item(d, "measure")?.extract()?;
                let start_beat: f64 = dict_req_item(d, "start_beat")?.extract()?;
                let end_beat: f64 = dict_req_item(d, "end_beat")?.extract()?;
                rows.push(MeasureSpanRow {
                    measure,
                    start_beat,
                    end_beat,
                });
            }
            Some(rows)
        }
        _ => None,
    };

    let conf = py.allow_threads(|| {
        build_beat_level_confidence(
            &grid_val,
            &probs_flat,
            n_rows,
            n_cols,
            m_rows.as_deref(),
        )
    });

    let slice_to_dict = |sc: &score_rhythm::SliceConfidence| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("p_half", sc.p_half)?;
        d.set_item("p_1x", sc.p_1x)?;
        d.set_item("p_double", sc.p_double)?;
        d.set_item("predicted_class", sc.predicted_class.as_str())?;
        d.set_item("suggested_beat_scale", sc.suggested_beat_scale)?;
        Ok(d)
    };

    let out = PyDict::new(py);
    out.set_item("overall", slice_to_dict(&conf.overall)?)?;
    let sec_list = PyList::empty(py);
    for s in &conf.sections {
        let sd = slice_to_dict(&s.summary)?;
        sd.set_item("start_measure", s.start_measure)?;
        sd.set_item("end_measure", s.end_measure)?;
        sd.set_item("start_bar_0based", s.start_bar_0based)?;
        sd.set_item("end_bar_0based", s.end_bar_0based)?;
        sd.set_item("time_signature", s.time_signature.as_str())?;
        sd.set_item("ambiguous", s.ambiguous)?;
        sec_list.append(sd)?;
    }
    out.set_item("sections", sec_list)?;

    let bar_list = PyList::empty(py);
    for b in &conf.bars {
        let bd = slice_to_dict(&b.summary)?;
        bd.set_item("measure", b.measure)?;
        bar_list.append(bd)?;
    }
    out.set_item("bars", bar_list)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rhythm_reconcile_dp_core, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_reconcile_beats_semi_markov, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_score_beatgrid_under_emissions, m)?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_reconcile_beats_with_opening_parity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rhythm_reconcile_beats_topk, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_prepend_opening_beats_for_notes, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_analyze_opening_phase_context, m)?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_opening_phase_anchor_sequences,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_accepts_opening_phase_half_shift,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rhythm_subtract_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_respects_user_locks, m)?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_resolve_written_ts_per_segment,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rhythm_is_distinct_grid, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_parse_user_locks, m)?)?;
    m.add_function(wrap_pyfunction!(rhythm_select_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(
        rhythm_build_short_piece_fallback_grid,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(rhythm_build_beat_level_confidence, m)?)?;
    Ok(())
}

//! PyO3 bindings exposing the unified Rust engine as `scorer._native`.

use std::collections::BTreeMap;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;

use score_domain::config::RuntimeConfig;
use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::{legacy_beat_to_sec, legacy_sec_to_beat, BeatGridV2};
use score_domain::locks::{shift_user_locks as rs_shift_user_locks, LockKind, LockValue, UserOverrideLock};
use score_domain::metre::MetreSegment;
use score_domain::numeric::{
    argmax_first_f64, argmin_first_f64, argsort_desc_stable_f64, argsort_stable_f64, hanning,
    median_f64, median_filter_nearest_1d, np_interp, percentile_linear_f64, round_ties_even,
    searchsorted_left, searchsorted_right,
};
use score_domain::pedal::{
    compute_effective_sounding_offsets as rs_compute_effective_sounding_offsets,
    merge_pedal_intervals as rs_merge_pedal_intervals, simplify_pedals as rs_simplify_pedals,
};
use score_domain::silence::{
    sanitize_note_events as rs_sanitize_note_events,
    sanitize_pedal_intervals as rs_sanitize_pedal_intervals,
    trim_performance_silence as rs_trim_performance_silence,
};
use score_domain::vocabulary;

mod features;
mod rhythm;
mod pitch_baseline;
mod engraving_interp;
mod beat_metre_rerank;
mod m2_decode;
mod engraving_repeats_simplify;
mod engine;
mod musicxml;

const NATIVE_ABI_VERSION: u32 = 1;

fn to_py_err(err: score_domain::ScoreError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn extract_f64_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq);
    }
    Err(PyValueError::new_err(format!("{name} must be a 1D numeric sequence/array")))
}

fn extract_i64_opt_1d(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<i64>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(Some(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(Some(arr.as_array().iter().map(|&v| v as i64).collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(Some(arr.as_array().iter().map(|&v| v as i64).collect()));
    }
    if let Ok(seq) = obj.extract::<Vec<i64>>() {
        return Ok(Some(seq));
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(Some(seq.into_iter().map(|v| v as i64).collect()));
    }
    Err(PyValueError::new_err("onset_order_keys must be a 1D numeric sequence"))
}

fn extract_notes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<NoteEvent>> {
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
        } else {
            out.push(NoteEvent {
                onset_sec: obj.getattr(attr_on)?.extract()?,
                offset_sec: obj.getattr(attr_off)?.extract()?,
                pitch: obj.getattr(attr_pitch)?.extract()?,
                velocity: obj.getattr(attr_vel)?.extract()?,
                note_id: obj.getattr(attr_id)?.extract()?,
            });
        }
    }
    Ok(out)
}

fn extract_pedals(py: Python<'_>, seq: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PedalInterval>> {
    let Some(seq) = seq else {
        return Ok(Vec::new());
    };
    if seq.is_none() {
        return Ok(Vec::new());
    }
    let attr_on = intern!(py, "onset_sec");
    let attr_off = intern!(py, "offset_sec");
    let attr_val = intern!(py, "value");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(tup) = obj.extract::<(f64, f64, f64)>() {
            out.push(PedalInterval {
                onset_sec: tup.0,
                offset_sec: tup.1,
                value: tup.2,
            });
        } else {
            let val: f64 = match obj.getattr(attr_val) {
                Ok(v) => v.extract()?,
                Err(_) => 1.0,
            };
            out.push(PedalInterval {
                onset_sec: obj.getattr(attr_on)?.extract()?,
                offset_sec: obj.getattr(attr_off)?.extract()?,
                value: val,
            });
        }
    }
    Ok(out)
}

fn parse_locks(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<UserOverrideLock>> {
    let a_kind = intern!(py, "kind");
    let a_t0 = intern!(py, "time_sec");
    let a_t1 = intern!(py, "end_time_sec");
    let a_val = intern!(py, "value");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let kind_s: String = obj.getattr(a_kind)?.extract()?;
        let kind = LockKind::from_str_kind(&kind_s).map_err(to_py_err)?;
        let time_sec: f64 = obj.getattr(a_t0)?.extract()?;
        let end_time_sec: Option<f64> = obj.getattr(a_t1)?.extract()?;
        let val_obj = obj.getattr(a_val)?;
        let value = if val_obj.is_none() {
            LockValue::None
        } else if let Ok(v) = val_obj.extract::<i32>() {
            // Preserve integer vs float distinction (`bool` excluded in Python callers)
            if let Ok(vf) = val_obj.extract::<f64>() {
                if matches!(kind, LockKind::TempoScale) {
                    LockValue::Float(vf)
                } else {
                    LockValue::Int(v)
                }
            } else {
                LockValue::Int(v)
            }
        } else if let Ok(vf) = val_obj.extract::<f64>() {
            LockValue::Float(vf)
        } else {
            return Err(PyValueError::new_err("Unsupported lock value type"));
        };
        out.push(UserOverrideLock {
            kind,
            time_sec,
            end_time_sec,
            value,
        });
    }
    Ok(out)
}

fn lock_value_to_py(py: Python<'_>, val: LockValue) -> PyResult<PyObject> {
    match val {
        LockValue::None => Ok(py.None()),
        LockValue::Int(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        LockValue::Float(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
    }
}

#[pyfunction]
fn abi_version() -> u32 {
    NATIVE_ABI_VERSION
}

#[pyfunction]
fn build_info() -> (u32, &'static str, u32) {
    let cfg = RuntimeConfig::default();
    (NATIVE_ABI_VERSION, env!("CARGO_PKG_VERSION"), cfg.schema_version)
}

#[pyfunction]
#[pyo3(signature = (notes, default_fallback_dur_sec=0.10))]
fn sanitize_note_events(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    default_fallback_dur_sec: f64,
) -> PyResult<Vec<(f64, f64, i32, i32, String)>> {
    let parsed = extract_notes(py, notes)?;
    let sanitized = py.allow_threads(|| rs_sanitize_note_events(&parsed, default_fallback_dur_sec));
    Ok(sanitized
        .into_iter()
        .map(|n| (n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id))
        .collect())
}

#[pyfunction]
fn sanitize_pedal_intervals(
    py: Python<'_>,
    pedals: &Bound<'_, PyAny>,
) -> PyResult<Vec<(f64, f64, f64)>> {
    let parsed = extract_pedals(py, Some(pedals))?;
    let sanitized = py.allow_threads(|| rs_sanitize_pedal_intervals(&parsed));
    Ok(sanitized
        .into_iter()
        .map(|p| (p.onset_sec, p.offset_sec, p.value))
        .collect())
}

type TrimResultTuple = (Vec<(f64, f64, i32, i32, String)>, Vec<(f64, f64, f64)>, f64);

#[pyfunction]
#[pyo3(signature = (notes, pedals, lead_margin_sec=0.35, tail_margin_sec=0.50))]
fn trim_performance_silence(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    lead_margin_sec: f64,
    tail_margin_sec: f64,
) -> PyResult<TrimResultTuple> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, Some(pedals))?;
    let (tn, tp, trim_off) = py
        .allow_threads(|| rs_trim_performance_silence(&n_vec, &p_vec, lead_margin_sec, tail_margin_sec))
        .map_err(to_py_err)?;
    Ok((
        tn.into_iter()
            .map(|n| (n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id))
            .collect(),
        tp.into_iter()
            .map(|p| (p.onset_sec, p.offset_sec, p.value))
            .collect(),
        trim_off,
    ))
}

#[pyfunction]
#[pyo3(signature = (pedals=None, min_value=0.25))]
fn merge_pedal_intervals(
    py: Python<'_>,
    pedals: Option<&Bound<'_, PyAny>>,
    min_value: f64,
) -> PyResult<Vec<(f64, f64)>> {
    let parsed = extract_pedals(py, pedals)?;
    Ok(py.allow_threads(|| rs_merge_pedal_intervals(&parsed, min_value)))
}

type EffOffPyTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
#[pyo3(signature = (notes, pedals=None, offset_semantics=0.0, onset_order_keys=None))]
fn compute_effective_sounding_offsets<'py>(
    py: Python<'py>,
    notes: &Bound<'py, PyAny>,
    pedals: Option<&Bound<'py, PyAny>>,
    offset_semantics: f64,
    onset_order_keys: Option<&Bound<'py, PyAny>>,
) -> PyResult<EffOffPyTuple<'py>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let keys = extract_i64_opt_1d(onset_order_keys)?;
    let (eff, up, nxt) = py.allow_threads(|| {
        rs_compute_effective_sounding_offsets(&n_vec, &p_vec, offset_semantics, keys.as_deref())
    });
    Ok((
        PyArray1::from_vec(py, eff),
        PyArray1::from_vec(py, up),
        PyArray1::from_vec(py, nxt),
    ))
}

#[pyfunction]
#[pyo3(signature = (pedals, beats_sec, tempo_bpm_median, fallback_qpb, grid_v2=None, min_duration_sec=0.08, merge_gap_sec=0.12))]
fn simplify_pedals(
    py: Python<'_>,
    pedals: &Bound<'_, PyAny>,
    beats_sec: &Bound<'_, PyAny>,
    tempo_bpm_median: f64,
    fallback_qpb: f64,
    grid_v2: Option<&NativeBeatGrid>,
    min_duration_sec: f64,
    merge_gap_sec: f64,
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let p_vec = extract_pedals(py, Some(pedals))?;
    let b_vec = extract_f64_1d(beats_sec, "beats_sec")?;
    let lines = rs_simplify_pedals(
        &p_vec,
        &b_vec,
        tempo_bpm_median,
        fallback_qpb,
        grid_v2.map(|g| &g.inner),
        min_duration_sec,
        merge_gap_sec,
    );
    Ok(lines
        .into_iter()
        .map(|l| (l.onset_beat, l.offset_beat, l.onset_quarter, l.offset_quarter))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (locks, delta_sec, active_horizon_sec=None))]
fn shift_user_locks<'py>(
    py: Python<'py>,
    locks: &Bound<'py, PyAny>,
    delta_sec: f64,
    active_horizon_sec: Option<f64>,
) -> PyResult<Vec<(String, f64, Option<f64>, PyObject)>> {
    let parsed = parse_locks(py, locks)?;
    let shifted = rs_shift_user_locks(&parsed, delta_sec, active_horizon_sec).map_err(to_py_err)?;
    let mut out = Vec::with_capacity(shifted.len());
    for lk in shifted {
        out.push((
            lk.kind.as_str().to_string(),
            lk.time_sec,
            lk.end_time_sec,
            lock_value_to_py(py, lk.value)?,
        ));
    }
    Ok(out)
}

#[pyclass(module = "scorer._native")]
pub struct NativeBeatGrid {
    inner: BeatGridV2,
}

#[pymethods]
impl NativeBeatGrid {
    #[new]
    #[pyo3(signature = (beats_sec, downbeat_indices, metre_segments, pickup_beats, tempo_bpm_median, beat_confidences, locks))]
    fn new(
        py: Python<'_>,
        beats_sec: Vec<f64>,
        downbeat_indices: Vec<usize>,
        metre_segments: Vec<(i32, i32, usize, usize, f64, Option<usize>, f64)>,
        pickup_beats: usize,
        tempo_bpm_median: f64,
        beat_confidences: Vec<f64>,
        locks: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let segs: Vec<MetreSegment> = metre_segments
            .into_iter()
            .map(|(sb, eb, pg, wt, qpb, ru, mgn)| MetreSegment {
                start_bar: sb,
                end_bar: eb,
                pulse_grouping_id: pg,
                written_ts_id: wt,
                quarters_per_beat: qpb,
                runner_up_ts_id: ru,
                ts_margin: mgn,
            })
            .collect();
        let parsed_locks = parse_locks(py, locks)?;
        let inner = BeatGridV2::new(
            beats_sec,
            downbeat_indices,
            segs,
            pickup_beats,
            tempo_bpm_median,
            beat_confidences,
            parsed_locks,
            BTreeMap::new(),
        );
        Ok(Self { inner })
    }

    #[getter]
    fn pickup_beats(&self) -> usize {
        self.inner.pickup_beats
    }

    fn downbeats_sec(&self) -> Vec<f64> {
        self.inner.downbeats_sec()
    }

    fn beat_bar(&self) -> Vec<i32> {
        self.inner.beat_bar().to_vec()
    }

    fn beat_in_bar(&self) -> Vec<i32> {
        self.inner.beat_in_bar().to_vec()
    }

    fn beat_seg(&self) -> Vec<usize> {
        self.inner.beat_seg().to_vec()
    }

    fn beat_cum_q(&self) -> Vec<f64> {
        self.inner.beat_cum_q().to_vec()
    }

    fn sec_to_beat(&self, t_sec: f64) -> f64 {
        self.inner.sec_to_beat(t_sec)
    }

    fn secs_to_beats<'py>(
        &self,
        py: Python<'py>,
        times_sec: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vals = extract_f64_1d(times_sec, "times_sec")?;
        Ok(PyArray1::from_vec(py, self.inner.secs_to_beats(&vals)))
    }

    fn beat_to_quarter(&self, beat_pos: f64) -> f64 {
        self.inner.beat_to_quarter(beat_pos)
    }

    fn beats_to_quarters<'py>(
        &self,
        py: Python<'py>,
        beat_positions: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vals = extract_f64_1d(beat_positions, "beat_positions")?;
        Ok(PyArray1::from_vec(py, self.inner.beats_to_quarters(&vals)))
    }

    fn quarter_to_beat(&self, quarter_pos: f64) -> f64 {
        self.inner.quarter_to_beat(quarter_pos)
    }

    fn beat_to_bar_and_beat(
        &self,
        beat_pos: f64,
    ) -> (i32, f64, (i32, i32, usize, usize, f64, Option<usize>, f64)) {
        let (m, bib, seg) = self.inner.beat_to_bar_and_beat(beat_pos);
        (
            m,
            bib,
            (
                seg.start_bar,
                seg.end_bar,
                seg.pulse_grouping_id,
                seg.written_ts_id,
                seg.quarters_per_beat,
                seg.runner_up_ts_id,
                seg.ts_margin,
            ),
        )
    }

    fn beats_to_bars_and_beats<'py>(
        &self,
        py: Python<'py>,
        beat_positions: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        let vals = extract_f64_1d(beat_positions, "beat_positions")?;
        let (meas, bib, qpbs, bpbs) = self.inner.beats_to_bars_and_beats(&vals);
        Ok((
            PyArray1::from_vec(py, meas),
            PyArray1::from_vec(py, bib),
            PyArray1::from_vec(py, qpbs),
            PyArray1::from_vec(py, bpbs),
        ))
    }

    fn beats_to_bar_rem_q<'py>(
        &self,
        py: Python<'py>,
        beat_positions: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vals = extract_f64_1d(beat_positions, "beat_positions")?;
        Ok(PyArray1::from_vec(py, self.inner.beats_to_bar_rem_q(&vals)))
    }

    fn sec_to_bar_and_beat(
        &self,
        t_sec: f64,
    ) -> (i32, f64, (i32, i32, usize, usize, f64, Option<usize>, f64), f64) {
        let (m, bib, seg, ibi) = self.inner.sec_to_bar_and_beat(t_sec);
        (
            m,
            bib,
            (
                seg.start_bar,
                seg.end_bar,
                seg.pulse_grouping_id,
                seg.written_ts_id,
                seg.quarters_per_beat,
                seg.runner_up_ts_id,
                seg.ts_margin,
            ),
            ibi,
        )
    }

    fn measure_time_signatures(&self) -> Vec<(i32, i32, i32, i32)> {
        self.inner
            .measure_time_signatures()
            .into_iter()
            .map(|(s, e, ts)| (s, e, ts.numerator, ts.denominator))
            .collect()
    }

    fn rescale_segment_denominator(
        &self,
        start_bar: i32,
        end_bar: i32,
        new_written_ts_id: usize,
    ) -> Vec<(i32, i32, usize, usize, f64, Option<usize>, f64)> {
        self.inner
            .rescale_segment_denominator(start_bar, end_bar, new_written_ts_id)
            .metre_segments
            .into_iter()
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
}

#[pyfunction]
fn legacy_grid_sec_to_beat(beats_sec: Vec<f64>, tempo_bpm_median: f64, t_sec: f64) -> f64 {
    legacy_sec_to_beat(&beats_sec, tempo_bpm_median, t_sec)
}

#[pyfunction]
fn legacy_grid_beat_to_sec(beats_sec: Vec<f64>, tempo_bpm_median: f64, beat_pos: f64) -> f64 {
    legacy_beat_to_sec(&beats_sec, tempo_bpm_median, beat_pos)
}

#[pyfunction]
fn numeric_round_ties_even(values: Vec<f64>) -> Vec<f64> {
    values.into_iter().map(round_ties_even).collect()
}

#[pyfunction]
fn numeric_argsort_stable_f64(values: Vec<f64>) -> Vec<usize> {
    argsort_stable_f64(&values)
}

#[pyfunction]
fn numeric_argsort_desc_stable_f64(values: Vec<f64>) -> Vec<usize> {
    argsort_desc_stable_f64(&values)
}

#[pyfunction]
fn numeric_argmax_first_f64(values: Vec<f64>) -> Option<usize> {
    argmax_first_f64(&values)
}

#[pyfunction]
fn numeric_argmin_first_f64(values: Vec<f64>) -> Option<usize> {
    argmin_first_f64(&values)
}

#[pyfunction]
fn numeric_np_interp(queries: Vec<f64>, xp: Vec<f64>, fp: Vec<f64>) -> PyResult<Vec<f64>> {
    np_interp(&queries, &xp, &fp).map_err(to_py_err)
}

#[pyfunction]
fn numeric_searchsorted(arr: Vec<f64>, queries: Vec<f64>, right: bool) -> Vec<usize> {
    if right {
        queries.into_iter().map(|q| searchsorted_right(&arr, q)).collect()
    } else {
        queries.into_iter().map(|q| searchsorted_left(&arr, q)).collect()
    }
}

#[pyfunction]
fn numeric_median_f64(values: Vec<f64>) -> PyResult<f64> {
    median_f64(&values).map_err(to_py_err)
}

#[pyfunction]
fn numeric_percentile_linear_f64(values: Vec<f64>, pct: f64) -> PyResult<f64> {
    percentile_linear_f64(&values, pct).map_err(to_py_err)
}

#[pyfunction]
fn numeric_hanning(m: usize) -> Vec<f64> {
    hanning(m)
}

#[pyfunction]
fn numeric_median_filter_nearest_1d(values: Vec<f64>, size: usize) -> PyResult<Vec<f64>> {
    median_filter_nearest_1d(&values, size).map_err(to_py_err)
}

#[pyfunction]
fn vocab_ibi_bin_centers_f32<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, vocabulary::ibi_bin_centers_f32().to_vec())
}

#[pyfunction]
fn vocab_ibi_sec_to_bin(ibi_sec: f64) -> usize {
    vocabulary::ibi_sec_to_bin(ibi_sec)
}

#[pyfunction]
#[pyo3(signature = (num, den, annotated_bpb=None))]
fn vocab_ts_to_pulse_grouping_id(num: i32, den: i32, annotated_bpb: Option<i32>) -> usize {
    vocabulary::ts_to_pulse_grouping_id(num, den, annotated_bpb)
}

#[pyfunction]
fn vocab_ts_to_written_id(num: i32, den: i32) -> usize {
    vocabulary::ts_to_written_id(num, den)
}

#[pyfunction]
fn vocab_compatible_written_ts_ids(pulse_grouping_id: usize) -> Vec<usize> {
    vocabulary::compatible_written_ts_ids(pulse_grouping_id)
}

#[pyfunction]
#[pyo3(signature = (ts_id, pulse_grouping_id=None))]
fn vocab_written_ts_quarters_per_beat(ts_id: usize, pulse_grouping_id: Option<usize>) -> f64 {
    vocabulary::written_ts_quarters_per_beat(ts_id, pulse_grouping_id)
}

#[pyfunction]
fn vocab_ottava_shift_to_class(ottava_shift: i32) -> i32 {
    vocabulary::ottava_shift_to_class(ottava_shift)
}

#[pyfunction]
fn vocab_spelling_step_to_alter_octave(midi_pitch: i32, step_id: i32) -> (&'static str, i32, i32) {
    vocabulary::spelling_step_to_alter_octave(midi_pitch, step_id)
}

#[pyfunction]
#[pyo3(signature = (delta_beat, is_grace=false))]
fn vocab_nearest_onset_class(delta_beat: f64, is_grace: bool) -> usize {
    vocabulary::nearest_onset_class(delta_beat, is_grace)
}

#[pyfunction]
fn vocab_nearest_duration_class(dur_quarter: f64) -> usize {
    vocabulary::nearest_duration_class(dur_quarter)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeBeatGrid>()?;
    m.add_function(wrap_pyfunction!(abi_version, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(sanitize_note_events, m)?)?;
    m.add_function(wrap_pyfunction!(sanitize_pedal_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(trim_performance_silence, m)?)?;
    m.add_function(wrap_pyfunction!(merge_pedal_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(compute_effective_sounding_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_pedals, m)?)?;
    m.add_function(wrap_pyfunction!(shift_user_locks, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_grid_sec_to_beat, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_grid_beat_to_sec, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_round_ties_even, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_argsort_stable_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_argsort_desc_stable_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_argmax_first_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_argmin_first_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_np_interp, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_searchsorted, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_median_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_percentile_linear_f64, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_hanning, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_median_filter_nearest_1d, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_ibi_bin_centers_f32, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_ibi_sec_to_bin, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_ts_to_pulse_grouping_id, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_ts_to_written_id, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_compatible_written_ts_ids, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_written_ts_quarters_per_beat, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_ottava_shift_to_class, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_spelling_step_to_alter_octave, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_nearest_onset_class, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_nearest_duration_class, m)?)?;
    features::register(m)?;
    rhythm::register(m)?;
    pitch_baseline::register(m)?;
    engraving_interp::register(m)?;
    beat_metre_rerank::register(m)?;
    m2_decode::register(m)?;
    engraving_repeats_simplify::register(m)?;
    engine::register(m)?;
    musicxml::register(m)?;
    Ok(())
}

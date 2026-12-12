//! PyO3 bindings for `scorer_reconciler` (`reconcile_beats_v2` & `reconcile_dp_rust`).

use std::borrow::Cow;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::{
    reconcile_dp_core, ReconcileError, ReconcilerConfig, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
};

enum Array1Guard<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

enum Array2Guard<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    F64(PyReadonlyArray2<'py, f64>),
}

impl<'py> Array1Guard<'py> {
    fn extract(obj: &'py Bound<'py, PyAny>, name: &str) -> PyResult<(Self, usize)> {
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
            let len = arr.len();
            return Ok((Self::F32(arr), len));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            let len = arr.len();
            return Ok((Self::F64(arr), len));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a 1D float32 or float64 numpy array"
        )))
    }

    fn as_f32_cow(&self) -> Option<Cow<'_, [f32]>> {
        match self {
            Self::F32(arr) => Some(match arr.as_slice() {
                Ok(sl) => Cow::Borrowed(sl),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            }),
            Self::F64(_) => None,
        }
    }

    fn as_f64_cow(&self) -> Cow<'_, [f64]> {
        match self {
            Self::F32(arr) => Cow::Owned(arr.as_array().iter().map(|&v| v as f64).collect()),
            Self::F64(arr) => match arr.as_slice() {
                Ok(sl) => Cow::Borrowed(sl),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            },
        }
    }
}

impl<'py> Array2Guard<'py> {
    fn extract(
        obj: &'py Bound<'py, PyAny>,
        expected_cols: usize,
        name: &str,
    ) -> PyResult<(Self, usize)> {
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
            let shape = arr.shape();
            if shape[1] != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "{name} expected {expected_cols} columns, got {}",
                    shape[1]
                )));
            }
            let rows = shape[0];
            return Ok((Self::F32(arr), rows));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            let shape = arr.shape();
            if shape[1] != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "{name} expected {expected_cols} columns, got {}",
                    shape[1]
                )));
            }
            let rows = shape[0];
            return Ok((Self::F64(arr), rows));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a 2D float32 or float64 numpy array"
        )))
    }

    fn as_f32_cow(&self) -> Option<Cow<'_, [f32]>> {
        match self {
            Self::F32(arr) => Some(match arr.as_slice() {
                Ok(sl) => Cow::Borrowed(sl),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            }),
            Self::F64(_) => None,
        }
    }

    fn as_f64_cow(&self) -> Cow<'_, [f64]> {
        match self {
            Self::F32(arr) => Cow::Owned(arr.as_array().iter().map(|&v| v as f64).collect()),
            Self::F64(arr) => match arr.as_slice() {
                Ok(sl) => Cow::Borrowed(sl),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_reconcile_py<'py>(
    py: Python<'py>,
    event_probs: &Bound<'py, PyAny>,
    ibi_probs: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    grp_logits: &Bound<'py, PyAny>,
    chg_probs: &Bound<'py, PyAny>,
    locked_db_frames: Vec<usize>,
    locked_db_times: Vec<f64>,
    locked_beat_frames: Vec<usize>,
    locked_beat_times: Vec<f64>,
    grouping_locks: Vec<(usize, usize, usize)>,
    tempo_scale_locks: Vec<(usize, usize, f64)>,
    ibi_prior: Option<&Bound<'py, PyAny>>,
    phase_sc: Option<&Bound<'py, PyAny>>,
    subbeat_probs: Option<&Bound<'py, PyAny>>,
    cfg: ReconcilerConfig,
) -> PyResult<(Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, f64, usize)> {
    let (ev_arr, n_frames) = Array2Guard::extract(event_probs, 3, "event_probs")?;
    let (ibi_arr, n_ibi_rows) = Array2Guard::extract(ibi_probs, NUM_IBI_BINS, "ibi_probs")?;
    let (sub_arr, n_sub) = Array1Guard::extract(subframe, "subframe")?;
    let (grp_arr, n_tok) = Array2Guard::extract(grp_logits, NUM_PULSE_GROUPINGS, "grp_logits")?;
    let (chg_arr, n_chg) = Array1Guard::extract(chg_probs, "chg_probs")?;

    if n_ibi_rows != n_frames || n_sub != n_frames || n_chg != n_tok {
        return Err(PyValueError::new_err(
            "Input array lengths do not match n_frames / n_tok",
        ));
    }

    let phase_arr = match phase_sc {
        Some(obj) => {
            let (guard, rows) = Array2Guard::extract(obj, 2, "phase_sc")?;
            if rows != n_frames {
                return Err(PyValueError::new_err(format!(
                    "phase_sc must have {n_frames} rows, got {rows}"
                )));
            }
            Some(guard)
        }
        None => None,
    };

    let subbeat_arr = match subbeat_probs {
        Some(obj) => {
            let (guard, len) = Array1Guard::extract(obj, "subbeat_probs")?;
            if len != n_frames {
                return Err(PyValueError::new_err(format!(
                    "subbeat_probs must have length {n_frames}, got {len}"
                )));
            }
            Some(guard)
        }
        None => None,
    };

    let prior_arr = match ibi_prior {
        Some(obj) => {
            let (guard, len) = Array1Guard::extract(obj, "ibi_prior")?;
            if len != NUM_IBI_BINS {
                return Err(PyValueError::new_err(format!(
                    "ibi_prior must have length {NUM_IBI_BINS}, got {len}"
                )));
            }
            Some(guard)
        }
        None => None,
    };

    let all_f32 = matches!(ev_arr, Array2Guard::F32(_))
        && matches!(ibi_arr, Array2Guard::F32(_))
        && matches!(sub_arr, Array1Guard::F32(_))
        && matches!(grp_arr, Array2Guard::F32(_))
        && matches!(chg_arr, Array1Guard::F32(_))
        && matches!(phase_arr, None | Some(Array2Guard::F32(_)))
        && matches!(subbeat_arr, None | Some(Array1Guard::F32(_)))
        && matches!(prior_arr, None | Some(Array1Guard::F32(_)));

    let result = if all_f32 {
        let ev_c = ev_arr.as_f32_cow().unwrap();
        let ibi_c = ibi_arr.as_f32_cow().unwrap();
        let sub_c = sub_arr.as_f32_cow().unwrap();
        let grp_c = grp_arr.as_f32_cow().unwrap();
        let chg_c = chg_arr.as_f32_cow().unwrap();
        let ph_c = phase_arr.as_ref().map(|g| g.as_f32_cow().unwrap());
        let sb_c = subbeat_arr.as_ref().map(|g| g.as_f32_cow().unwrap());
        let pr_c = prior_arr.as_ref().map(|g| g.as_f32_cow().unwrap());
        py.allow_threads(|| {
            reconcile_dp_core(
                ev_c.as_ref(),
                ibi_c.as_ref(),
                sub_c.as_ref(),
                grp_c.as_ref(),
                chg_c.as_ref(),
                ph_c.as_deref(),
                sb_c.as_deref(),
                n_frames,
                n_tok,
                &locked_db_frames,
                &locked_db_times,
                &locked_beat_frames,
                &locked_beat_times,
                &grouping_locks,
                &tempo_scale_locks,
                pr_c.as_deref(),
                &cfg,
            )
        })
    } else {
        let ev_c = ev_arr.as_f64_cow();
        let ibi_c = ibi_arr.as_f64_cow();
        let sub_c = sub_arr.as_f64_cow();
        let grp_c = grp_arr.as_f64_cow();
        let chg_c = chg_arr.as_f64_cow();
        let ph_c = phase_arr.as_ref().map(|g| g.as_f64_cow());
        let sb_c = subbeat_arr.as_ref().map(|g| g.as_f64_cow());
        let pr_c = prior_arr.as_ref().map(|g| g.as_f64_cow());
        py.allow_threads(|| {
            reconcile_dp_core(
                ev_c.as_ref(),
                ibi_c.as_ref(),
                sub_c.as_ref(),
                grp_c.as_ref(),
                chg_c.as_ref(),
                ph_c.as_deref(),
                sb_c.as_deref(),
                n_frames,
                n_tok,
                &locked_db_frames,
                &locked_db_times,
                &locked_beat_frames,
                &locked_beat_times,
                &grouping_locks,
                &tempo_scale_locks,
                pr_c.as_deref(),
                &cfg,
            )
        })
    };

    match result {
        Ok(out) => Ok((
            out.beats_sec,
            out.downbeat_indices,
            out.bar_groupings,
            out.beat_confs,
            out.dp_score,
            out.num_candidates,
        )),
        Err(ReconcileError::InfeasibleLocks) => Err(PyValueError::new_err(
            "Infeasible user override locks: no valid beat path satisfies all locks.",
        )),
        Err(ReconcileError::InvalidShape(msg)) => Err(PyValueError::new_err(msg)),
    }
}

#[pyfunction]
#[pyo3(signature = (
    event_probs,
    ibi_probs,
    subframe,
    grp_logits,
    chg_probs,
    locked_db_frames,
    locked_db_times,
    locked_beat_frames,
    locked_beat_times,
    grouping_locks,
    tempo_scale_locks,
    ibi_prior = None,
    phase_sc = None,
    subbeat_probs = None,
    max_candidates_per_5min = 2500,
    candidate_block_size = 4,
    beam_width = 32,
    ibi_weight = 0.65,
    grouping_weight = 0.80,
    huber_weight = 0.50,
    huber_delta_bins = 1.5,
    fermata_cost = 4.5,
    metre_change_cost = 60.0,
    event_logodds_scale = 1.0,
    downbeat_bonus = 0.0,
    phase_weight = 1.0,
    phase_resync_cost = 9.0,
    tempo_band_min_bin = 0,
    tempo_band_max_bin = 48,
    global_phase_align = true,
    max_ibi_delta_bins = 5,
    rubato_extra_cost = 1.0,
    subbeat_weight = 0.35,
    duration_normalize = false,
    missed_beat_weight = 0.0,
    anchor_tempo = false,
    anchor_max_drift_bins = 1,
    anchor_barline_drift_bins = 2,
    enable_local_rubato_gate = false,
    flex_max_ibi_delta_bins = 7,
    flex_rubato_extra_cost = 0.0,
    flex_huber_weight = 0.25,
    flex_peak_thresh = 0.35,
    flex_enter_thresh = 0.65,
    flex_exit_thresh = 0.40,
    enable_fermata_gate = false,
    fermata_max_interior_peak = 0.45,
    fermata_max_interior_density = 0.20,
    fermata_min_dest_ev_lo = -0.25,
    fermata_min_dest_ibi_mass = 0.08,
    enable_tail_stop = false,
    tail_stop_silent_mass = 0.35,
    tail_stop_bonus_per_sec = 2.80,
    tail_stop_miss_weight = 3.50,
))]
#[allow(clippy::too_many_arguments)]
pub fn reconcile_beats_v2<'py>(
    py: Python<'py>,
    event_probs: &Bound<'py, PyAny>,
    ibi_probs: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    grp_logits: &Bound<'py, PyAny>,
    chg_probs: &Bound<'py, PyAny>,
    locked_db_frames: Vec<usize>,
    locked_db_times: Vec<f64>,
    locked_beat_frames: Vec<usize>,
    locked_beat_times: Vec<f64>,
    grouping_locks: Vec<(usize, usize, usize)>,
    tempo_scale_locks: Vec<(usize, usize, f64)>,
    ibi_prior: Option<&Bound<'py, PyAny>>,
    phase_sc: Option<&Bound<'py, PyAny>>,
    subbeat_probs: Option<&Bound<'py, PyAny>>,
    max_candidates_per_5min: usize,
    candidate_block_size: usize,
    beam_width: usize,
    ibi_weight: f64,
    grouping_weight: f64,
    huber_weight: f64,
    huber_delta_bins: f64,
    fermata_cost: f64,
    metre_change_cost: f64,
    event_logodds_scale: f64,
    downbeat_bonus: f64,
    phase_weight: f64,
    phase_resync_cost: f64,
    tempo_band_min_bin: usize,
    tempo_band_max_bin: usize,
    global_phase_align: bool,
    max_ibi_delta_bins: usize,
    rubato_extra_cost: f64,
    subbeat_weight: f64,
    duration_normalize: bool,
    missed_beat_weight: f64,
    anchor_tempo: bool,
    anchor_max_drift_bins: usize,
    anchor_barline_drift_bins: usize,
    enable_local_rubato_gate: bool,
    flex_max_ibi_delta_bins: usize,
    flex_rubato_extra_cost: f64,
    flex_huber_weight: f64,
    flex_peak_thresh: f64,
    flex_enter_thresh: f64,
    flex_exit_thresh: f64,
    enable_fermata_gate: bool,
    fermata_max_interior_peak: f64,
    fermata_max_interior_density: f64,
    fermata_min_dest_ev_lo: f64,
    fermata_min_dest_ibi_mass: f64,
    enable_tail_stop: bool,
    tail_stop_silent_mass: f64,
    tail_stop_bonus_per_sec: f64,
    tail_stop_miss_weight: f64,
) -> PyResult<(Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, f64, usize)> {
    let cfg = ReconcilerConfig {
        max_candidates_per_5min,
        candidate_block_size: candidate_block_size.max(1),
        beam_width: beam_width.max(1),
        ibi_weight,
        grouping_weight,
        huber_weight,
        huber_delta_bins,
        fermata_cost,
        metre_change_cost,
        event_logodds_scale,
        downbeat_bonus,
        phase_weight,
        phase_resync_cost,
        tempo_band_min_bin,
        tempo_band_max_bin,
        global_phase_align,
        max_ibi_delta_bins: max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1),
        rubato_extra_cost,
        subbeat_weight,
        duration_normalize,
        missed_beat_weight,
        anchor_tempo,
        anchor_max_drift_bins: anchor_max_drift_bins.max(1),
        anchor_barline_drift_bins: anchor_barline_drift_bins.max(1),
        enable_local_rubato_gate,
        flex_max_ibi_delta_bins: flex_max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1),
        flex_rubato_extra_cost,
        flex_huber_weight,
        flex_peak_thresh,
        flex_enter_thresh,
        flex_exit_thresh,
        enable_fermata_gate,
        fermata_max_interior_peak,
        fermata_max_interior_density,
        fermata_min_dest_ev_lo,
        fermata_min_dest_ibi_mass,
        enable_tail_stop,
        tail_stop_silent_mass,
        tail_stop_bonus_per_sec,
        tail_stop_miss_weight,
    };
    run_reconcile_py(
        py,
        event_probs,
        ibi_probs,
        subframe,
        grp_logits,
        chg_probs,
        locked_db_frames,
        locked_db_times,
        locked_beat_frames,
        locked_beat_times,
        grouping_locks,
        tempo_scale_locks,
        ibi_prior,
        phase_sc,
        subbeat_probs,
        cfg,
    )
}

#[pyfunction]
#[pyo3(signature = (
    event_probs,
    ibi_probs,
    subframe,
    grp_logits,
    chg_probs,
    locked_db_frames,
    locked_db_times,
    locked_beat_frames,
    locked_beat_times,
    grouping_locks,
    tempo_scale_locks,
    ibi_prior = None,
    phase_sc = None,
    subbeat_probs = None,
    max_candidates_per_5min = 2500,
    candidate_block_size = 4,
    beam_width = 32,
    ibi_weight = 0.65,
    grouping_weight = 0.80,
    huber_weight = 0.50,
    huber_delta_bins = 1.5,
    fermata_cost = 4.5,
    metre_change_cost = 60.0,
    event_logodds_scale = 1.0,
    downbeat_bonus = 0.0,
    phase_weight = 1.0,
    phase_resync_cost = 9.0,
    tempo_band_min_bin = 0,
    tempo_band_max_bin = 48,
    global_phase_align = true,
    max_ibi_delta_bins = 5,
    rubato_extra_cost = 1.0,
    subbeat_weight = 0.35,
    duration_normalize = false,
    missed_beat_weight = 0.0,
    anchor_tempo = false,
    anchor_max_drift_bins = 1,
    anchor_barline_drift_bins = 2,
    enable_local_rubato_gate = false,
    flex_max_ibi_delta_bins = 7,
    flex_rubato_extra_cost = 0.0,
    flex_huber_weight = 0.25,
    flex_peak_thresh = 0.35,
    flex_enter_thresh = 0.65,
    flex_exit_thresh = 0.40,
    enable_fermata_gate = false,
    fermata_max_interior_peak = 0.45,
    fermata_max_interior_density = 0.20,
    fermata_min_dest_ev_lo = -0.25,
    fermata_min_dest_ibi_mass = 0.08,
    enable_tail_stop = false,
    tail_stop_silent_mass = 0.35,
    tail_stop_bonus_per_sec = 2.80,
    tail_stop_miss_weight = 3.50,
))]
#[allow(clippy::too_many_arguments)]
pub fn reconcile_dp_rust<'py>(
    py: Python<'py>,
    event_probs: &Bound<'py, PyAny>,
    ibi_probs: &Bound<'py, PyAny>,
    subframe: &Bound<'py, PyAny>,
    grp_logits: &Bound<'py, PyAny>,
    chg_probs: &Bound<'py, PyAny>,
    locked_db_frames: Vec<usize>,
    locked_db_times: Vec<f64>,
    locked_beat_frames: Vec<usize>,
    locked_beat_times: Vec<f64>,
    grouping_locks: Vec<(usize, usize, usize)>,
    tempo_scale_locks: Vec<(usize, usize, f64)>,
    ibi_prior: Option<&Bound<'py, PyAny>>,
    phase_sc: Option<&Bound<'py, PyAny>>,
    subbeat_probs: Option<&Bound<'py, PyAny>>,
    max_candidates_per_5min: usize,
    candidate_block_size: usize,
    beam_width: usize,
    ibi_weight: f64,
    grouping_weight: f64,
    huber_weight: f64,
    huber_delta_bins: f64,
    fermata_cost: f64,
    metre_change_cost: f64,
    event_logodds_scale: f64,
    downbeat_bonus: f64,
    phase_weight: f64,
    phase_resync_cost: f64,
    tempo_band_min_bin: usize,
    tempo_band_max_bin: usize,
    global_phase_align: bool,
    max_ibi_delta_bins: usize,
    rubato_extra_cost: f64,
    subbeat_weight: f64,
    duration_normalize: bool,
    missed_beat_weight: f64,
    anchor_tempo: bool,
    anchor_max_drift_bins: usize,
    anchor_barline_drift_bins: usize,
    enable_local_rubato_gate: bool,
    flex_max_ibi_delta_bins: usize,
    flex_rubato_extra_cost: f64,
    flex_huber_weight: f64,
    flex_peak_thresh: f64,
    flex_enter_thresh: f64,
    flex_exit_thresh: f64,
    enable_fermata_gate: bool,
    fermata_max_interior_peak: f64,
    fermata_max_interior_density: f64,
    fermata_min_dest_ev_lo: f64,
    fermata_min_dest_ibi_mass: f64,
    enable_tail_stop: bool,
    tail_stop_silent_mass: f64,
    tail_stop_bonus_per_sec: f64,
    tail_stop_miss_weight: f64,
) -> PyResult<(Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, f64, usize)> {
    reconcile_beats_v2(
        py,
        event_probs,
        ibi_probs,
        subframe,
        grp_logits,
        chg_probs,
        locked_db_frames,
        locked_db_times,
        locked_beat_frames,
        locked_beat_times,
        grouping_locks,
        tempo_scale_locks,
        ibi_prior,
        phase_sc,
        subbeat_probs,
        max_candidates_per_5min,
        candidate_block_size,
        beam_width,
        ibi_weight,
        grouping_weight,
        huber_weight,
        huber_delta_bins,
        fermata_cost,
        metre_change_cost,
        event_logodds_scale,
        downbeat_bonus,
        phase_weight,
        phase_resync_cost,
        tempo_band_min_bin,
        tempo_band_max_bin,
        global_phase_align,
        max_ibi_delta_bins,
        rubato_extra_cost,
        subbeat_weight,
        duration_normalize,
        missed_beat_weight,
        anchor_tempo,
        anchor_max_drift_bins,
        anchor_barline_drift_bins,
        enable_local_rubato_gate,
        flex_max_ibi_delta_bins,
        flex_rubato_extra_cost,
        flex_huber_weight,
        flex_peak_thresh,
        flex_enter_thresh,
        flex_exit_thresh,
        enable_fermata_gate,
        fermata_max_interior_peak,
        fermata_max_interior_density,
        fermata_min_dest_ev_lo,
        fermata_min_dest_ibi_mass,
        enable_tail_stop,
        tail_stop_silent_mass,
        tail_stop_bonus_per_sec,
        tail_stop_miss_weight,
    )
}

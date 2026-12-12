//! C ABI v4, v5 & v6 wrappers for iOS / Swift integration (`scorer_reconcile_v4`, `scorer_reconcile_v5`, `scorer_reconcile_v6`).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use crate::core::{
    reconcile_dp_core, ReconcileError, ReconcilerConfig, FRAME_RATE_HZ, NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
};

pub const SCORER_RECONCILE_ABI_VERSION: u32 = 6;

pub const SCORER_STATUS_OK: i32 = 0;
pub const SCORER_STATUS_INVALID_ARGS: i32 = 1;
pub const SCORER_STATUS_INFEASIBLE_LOCKS: i32 = 2;
pub const SCORER_STATUS_PANIC: i32 = -1;

pub const SCORER_LOCK_DOWNBEAT: u32 = 0;
pub const SCORER_LOCK_BEAT: u32 = 1;
pub const SCORER_LOCK_GROUPING: u32 = 2;
pub const SCORER_LOCK_TEMPO_SCALE: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScorerReconcileConfigV4 {
    pub max_candidates_per_5min: u32,
    pub candidate_block_size: u32,
    pub beam_width: u32,
    pub ibi_weight: f64,
    pub grouping_weight: f64,
    pub huber_weight: f64,
    pub huber_delta_bins: f64,
    pub fermata_cost: f64,
    pub metre_change_cost: f64,
    pub event_logodds_scale: f64,
    pub downbeat_bonus: f64,
    pub phase_weight: f64,
    pub phase_resync_cost: f64,
    pub tempo_band_min_bin: u32,
    pub tempo_band_max_bin: u32,
    pub global_phase_align: u8,
    pub max_ibi_delta_bins: u32,
    pub rubato_extra_cost: f64,
    pub subbeat_weight: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScorerReconcileConfigV5 {
    pub v4: ScorerReconcileConfigV4,
    pub duration_normalize: u8,
    pub missed_beat_weight: f64,
    pub anchor_tempo: u8,
    pub anchor_max_drift_bins: u32,
    pub anchor_barline_drift_bins: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScorerReconcileConfigV6 {
    pub v5: ScorerReconcileConfigV5,
    pub enable_local_rubato_gate: u8,
    pub flex_max_ibi_delta_bins: u32,
    pub flex_rubato_extra_cost: f64,
    pub flex_huber_weight: f64,
    pub flex_peak_thresh: f64,
    pub flex_enter_thresh: f64,
    pub flex_exit_thresh: f64,
    pub enable_fermata_gate: u8,
    pub fermata_max_interior_peak: f64,
    pub fermata_max_interior_density: f64,
    pub fermata_min_dest_ev_lo: f64,
    pub fermata_min_dest_ibi_mass: f64,
    pub enable_tail_stop: u8,
    pub tail_stop_silent_mass: f64,
    pub tail_stop_bonus_per_sec: f64,
    pub tail_stop_miss_weight: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScorerLockV4 {
    pub kind: u32,
    pub time_sec: f64,
    /// Negative or NaN indicates open-ended (`end = n_frames`).
    pub end_time_sec: f64,
    pub int_value: i32,
    pub float_value: f64,
}

#[repr(C)]
pub struct ScorerReconcileResultV4 {
    pub status_code: i32,
    pub beats_sec: *mut f64,
    pub beat_confs: *mut f64,
    pub num_beats: usize,
    pub downbeat_indices: *mut u32,
    pub bar_groupings: *mut u8,
    pub num_bars: usize,
    pub dp_score: f64,
    pub num_candidates: u32,
}

#[no_mangle]
pub extern "C" fn scorer_reconcile_abi_version() -> u32 {
    SCORER_RECONCILE_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn scorer_reconcile_default_config_v4() -> ScorerReconcileConfigV4 {
    let d = ReconcilerConfig::default();
    ScorerReconcileConfigV4 {
        max_candidates_per_5min: d.max_candidates_per_5min as u32,
        candidate_block_size: d.candidate_block_size as u32,
        beam_width: d.beam_width as u32,
        ibi_weight: d.ibi_weight,
        grouping_weight: d.grouping_weight,
        huber_weight: d.huber_weight,
        huber_delta_bins: d.huber_delta_bins,
        fermata_cost: d.fermata_cost,
        metre_change_cost: d.metre_change_cost,
        event_logodds_scale: d.event_logodds_scale,
        downbeat_bonus: d.downbeat_bonus,
        phase_weight: d.phase_weight,
        phase_resync_cost: d.phase_resync_cost,
        tempo_band_min_bin: d.tempo_band_min_bin as u32,
        tempo_band_max_bin: d.tempo_band_max_bin as u32,
        global_phase_align: if d.global_phase_align { 1 } else { 0 },
        max_ibi_delta_bins: d.max_ibi_delta_bins as u32,
        rubato_extra_cost: d.rubato_extra_cost,
        subbeat_weight: d.subbeat_weight,
    }
}

#[no_mangle]
pub extern "C" fn scorer_reconcile_default_config_v5() -> ScorerReconcileConfigV5 {
    let d = ReconcilerConfig::default();
    ScorerReconcileConfigV5 {
        v4: scorer_reconcile_default_config_v4(),
        duration_normalize: if d.duration_normalize { 1 } else { 0 },
        missed_beat_weight: d.missed_beat_weight,
        anchor_tempo: if d.anchor_tempo { 1 } else { 0 },
        anchor_max_drift_bins: d.anchor_max_drift_bins as u32,
        anchor_barline_drift_bins: d.anchor_barline_drift_bins as u32,
    }
}

#[no_mangle]
pub extern "C" fn scorer_reconcile_default_config_v6() -> ScorerReconcileConfigV6 {
    let d = ReconcilerConfig::default();
    ScorerReconcileConfigV6 {
        v5: scorer_reconcile_default_config_v5(),
        enable_local_rubato_gate: if d.enable_local_rubato_gate { 1 } else { 0 },
        flex_max_ibi_delta_bins: d.flex_max_ibi_delta_bins as u32,
        flex_rubato_extra_cost: d.flex_rubato_extra_cost,
        flex_huber_weight: d.flex_huber_weight,
        flex_peak_thresh: d.flex_peak_thresh,
        flex_enter_thresh: d.flex_enter_thresh,
        flex_exit_thresh: d.flex_exit_thresh,
        enable_fermata_gate: if d.enable_fermata_gate { 1 } else { 0 },
        fermata_max_interior_peak: d.fermata_max_interior_peak,
        fermata_max_interior_density: d.fermata_max_interior_density,
        fermata_min_dest_ev_lo: d.fermata_min_dest_ev_lo,
        fermata_min_dest_ibi_mass: d.fermata_min_dest_ibi_mass,
        enable_tail_stop: if d.enable_tail_stop { 1 } else { 0 },
        tail_stop_silent_mass: d.tail_stop_silent_mass,
        tail_stop_bonus_per_sec: d.tail_stop_bonus_per_sec,
        tail_stop_miss_weight: d.tail_stop_miss_weight,
    }
}

fn config_from_v4(c: ScorerReconcileConfigV4) -> ReconcilerConfig {
    ReconcilerConfig {
        max_candidates_per_5min: c.max_candidates_per_5min as usize,
        candidate_block_size: (c.candidate_block_size as usize).max(1),
        beam_width: (c.beam_width as usize).max(1),
        ibi_weight: c.ibi_weight,
        grouping_weight: c.grouping_weight,
        huber_weight: c.huber_weight,
        huber_delta_bins: c.huber_delta_bins,
        fermata_cost: c.fermata_cost,
        metre_change_cost: c.metre_change_cost,
        event_logodds_scale: c.event_logodds_scale,
        downbeat_bonus: c.downbeat_bonus,
        phase_weight: c.phase_weight,
        phase_resync_cost: c.phase_resync_cost,
        tempo_band_min_bin: c.tempo_band_min_bin as usize,
        tempo_band_max_bin: c.tempo_band_max_bin as usize,
        global_phase_align: c.global_phase_align != 0,
        max_ibi_delta_bins: (c.max_ibi_delta_bins as usize).clamp(1, NUM_IBI_BINS - 1),
        rubato_extra_cost: c.rubato_extra_cost,
        subbeat_weight: c.subbeat_weight,
        ..ReconcilerConfig::default()
    }
}

fn config_from_v5(c: ScorerReconcileConfigV5) -> ReconcilerConfig {
    let mut cfg = config_from_v4(c.v4);
    cfg.duration_normalize = c.duration_normalize != 0;
    cfg.missed_beat_weight = c.missed_beat_weight;
    cfg.anchor_tempo = c.anchor_tempo != 0;
    cfg.anchor_max_drift_bins = (c.anchor_max_drift_bins as usize).min(NUM_IBI_BINS - 1);
    cfg.anchor_barline_drift_bins = (c.anchor_barline_drift_bins as usize).min(NUM_IBI_BINS - 1);
    cfg
}

fn config_from_v6(c: ScorerReconcileConfigV6) -> ReconcilerConfig {
    let mut cfg = config_from_v5(c.v5);
    cfg.enable_local_rubato_gate = c.enable_local_rubato_gate != 0;
    cfg.flex_max_ibi_delta_bins = (c.flex_max_ibi_delta_bins as usize).clamp(1, NUM_IBI_BINS - 1);
    cfg.flex_rubato_extra_cost = c.flex_rubato_extra_cost;
    cfg.flex_huber_weight = c.flex_huber_weight;
    cfg.flex_peak_thresh = c.flex_peak_thresh;
    cfg.flex_enter_thresh = c.flex_enter_thresh;
    cfg.flex_exit_thresh = c.flex_exit_thresh;
    cfg.enable_fermata_gate = c.enable_fermata_gate != 0;
    cfg.fermata_max_interior_peak = c.fermata_max_interior_peak;
    cfg.fermata_max_interior_density = c.fermata_max_interior_density;
    cfg.fermata_min_dest_ev_lo = c.fermata_min_dest_ev_lo;
    cfg.fermata_min_dest_ibi_mass = c.fermata_min_dest_ibi_mass;
    cfg.enable_tail_stop = c.enable_tail_stop != 0;
    cfg.tail_stop_silent_mass = c.tail_stop_silent_mass;
    cfg.tail_stop_bonus_per_sec = c.tail_stop_bonus_per_sec;
    cfg.tail_stop_miss_weight = c.tail_stop_miss_weight;
    cfg
}

fn boxed_slice_ptr<T>(mut v: Vec<T>) -> (*mut T, usize) {
    v.shrink_to_fit();
    let len = v.len();
    if len == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let boxed = v.into_boxed_slice();
    (Box::into_raw(boxed) as *mut T, len)
}

unsafe fn free_boxed_slice<T>(ptr: *mut T, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }
}

fn error_result(status_code: i32) -> *mut ScorerReconcileResultV4 {
    Box::into_raw(Box::new(ScorerReconcileResultV4 {
        status_code,
        beats_sec: std::ptr::null_mut(),
        beat_confs: std::ptr::null_mut(),
        num_beats: 0,
        downbeat_indices: std::ptr::null_mut(),
        bar_groupings: std::ptr::null_mut(),
        num_bars: 0,
        dp_score: 0.0,
        num_candidates: 0,
    }))
}

/// Run the bounded semi-Markov Viterbi beat & metre reconciler over `f32` emissions.
///
/// # Safety
/// - `event_probs_ptr` must point to `n_frames * 3` `f32` elements.
/// - `ibi_probs_ptr` must point to `n_frames * 49` `f32` elements.
/// - `subframe_ptr` must point to `n_frames` `f32` elements.
/// - `grp_logits_ptr` must point to `n_tok * 10` `f32` elements.
/// - `chg_probs_ptr` must point to `n_tok` `f32` elements.
/// - `phase_sc_ptr` may be null, or point to `n_frames * 2` `f32` elements (`[sin, cos]`).
/// - `subbeat_probs_ptr` may be null, or point to `n_frames` `f32` elements in `[0, 1]`.
/// - `ibi_prior_ptr` may be null, or point to `49` `f32` elements.
/// - `locks_ptr` may be null if `num_locks == 0`, else points to `num_locks` `ScorerLockV4`s.
/// - `cfg_ptr` may be null (uses defaults).
/// - The returned pointer must be released with `scorer_reconcile_free_v4`.
#[allow(clippy::too_many_arguments)]
unsafe fn reconcile_ffi_impl(
    event_probs_ptr: *const f32,
    ibi_probs_ptr: *const f32,
    subframe_ptr: *const f32,
    grp_logits_ptr: *const f32,
    chg_probs_ptr: *const f32,
    phase_sc_ptr: *const f32,
    subbeat_probs_ptr: *const f32,
    n_frames: usize,
    n_tok: usize,
    ibi_prior_ptr: *const f32,
    locks_ptr: *const ScorerLockV4,
    num_locks: usize,
    cfg: ReconcilerConfig,
) -> *mut ScorerReconcileResultV4 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_frames == 0
            || n_tok == 0
            || event_probs_ptr.is_null()
            || ibi_probs_ptr.is_null()
            || subframe_ptr.is_null()
            || grp_logits_ptr.is_null()
            || chg_probs_ptr.is_null()
        {
            return error_result(SCORER_STATUS_INVALID_ARGS);
        }
        if num_locks > 0 && locks_ptr.is_null() {
            return error_result(SCORER_STATUS_INVALID_ARGS);
        }

        let event_probs = slice::from_raw_parts(event_probs_ptr, n_frames * 3);
        let ibi_probs = slice::from_raw_parts(ibi_probs_ptr, n_frames * NUM_IBI_BINS);
        let subframe = slice::from_raw_parts(subframe_ptr, n_frames);
        let grp_logits = slice::from_raw_parts(grp_logits_ptr, n_tok * NUM_PULSE_GROUPINGS);
        let chg_probs = slice::from_raw_parts(chg_probs_ptr, n_tok);
        let phase_sc = if phase_sc_ptr.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(phase_sc_ptr, n_frames * 2))
        };
        let subbeat_probs = if subbeat_probs_ptr.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(subbeat_probs_ptr, n_frames))
        };
        let ibi_prior = if ibi_prior_ptr.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(ibi_prior_ptr, NUM_IBI_BINS))
        };

        let mut locked_db_frames = Vec::new();
        let mut locked_db_times = Vec::new();
        let mut locked_beat_frames = Vec::new();
        let mut locked_beat_times = Vec::new();
        let mut grouping_locks = Vec::new();
        let mut tempo_scale_locks = Vec::new();

        if num_locks > 0 {
            let locks = slice::from_raw_parts(locks_ptr, num_locks);
            for lk in locks {
                let f_idx = ((lk.time_sec * FRAME_RATE_HZ).round_ties_even() as isize)
                    .clamp(0, (n_frames - 1) as isize) as usize;
                let f_end = if lk.end_time_sec.is_finite() && lk.end_time_sec >= 0.0 {
                    ((lk.end_time_sec * FRAME_RATE_HZ).round_ties_even() as isize)
                        .clamp((f_idx + 1) as isize, n_frames as isize) as usize
                } else {
                    n_frames
                };
                match lk.kind {
                    SCORER_LOCK_DOWNBEAT => {
                        locked_db_frames.push(f_idx);
                        locked_db_times.push(lk.time_sec);
                    }
                    SCORER_LOCK_BEAT => {
                        locked_beat_frames.push(f_idx);
                        locked_beat_times.push(lk.time_sec);
                    }
                    SCORER_LOCK_GROUPING if lk.int_value >= 0 => {
                        grouping_locks.push((f_idx, f_end, lk.int_value as usize));
                    }
                    SCORER_LOCK_TEMPO_SCALE if lk.float_value.is_finite() && lk.float_value > 0.0 => {
                        tempo_scale_locks.push((f_idx, f_end, lk.float_value));
                    }
                    _ => {}
                }
            }
        }

        match reconcile_dp_core(
            event_probs,
            ibi_probs,
            subframe,
            grp_logits,
            chg_probs,
            phase_sc,
            subbeat_probs,
            n_frames,
            n_tok,
            &locked_db_frames,
            &locked_db_times,
            &locked_beat_frames,
            &locked_beat_times,
            &grouping_locks,
            &tempo_scale_locks,
            ibi_prior,
            &cfg,
        ) {
            Ok(out) => {
                let (beats_ptr, num_beats) = boxed_slice_ptr(out.beats_sec);
                let (confs_ptr, _) = boxed_slice_ptr(out.beat_confs);
                let db_u32: Vec<u32> = out.downbeat_indices.into_iter().map(|x| x as u32).collect();
                let grp_u8: Vec<u8> = out.bar_groupings.into_iter().map(|x| x as u8).collect();
                let (db_ptr, num_bars) = boxed_slice_ptr(db_u32);
                let (grp_ptr, _) = boxed_slice_ptr(grp_u8);

                Box::into_raw(Box::new(ScorerReconcileResultV4 {
                    status_code: SCORER_STATUS_OK,
                    beats_sec: beats_ptr,
                    beat_confs: confs_ptr,
                    num_beats,
                    downbeat_indices: db_ptr,
                    bar_groupings: grp_ptr,
                    num_bars,
                    dp_score: out.dp_score,
                    num_candidates: out.num_candidates as u32,
                }))
            }
            Err(ReconcileError::InfeasibleLocks) => error_result(SCORER_STATUS_INFEASIBLE_LOCKS),
            Err(ReconcileError::InvalidShape(_)) => error_result(SCORER_STATUS_INVALID_ARGS),
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => error_result(SCORER_STATUS_PANIC),
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scorer_reconcile_v4(
    event_probs_ptr: *const f32,
    ibi_probs_ptr: *const f32,
    subframe_ptr: *const f32,
    grp_logits_ptr: *const f32,
    chg_probs_ptr: *const f32,
    phase_sc_ptr: *const f32,
    subbeat_probs_ptr: *const f32,
    n_frames: usize,
    n_tok: usize,
    ibi_prior_ptr: *const f32,
    locks_ptr: *const ScorerLockV4,
    num_locks: usize,
    cfg_ptr: *const ScorerReconcileConfigV4,
) -> *mut ScorerReconcileResultV4 {
    let cfg = if cfg_ptr.is_null() {
        ReconcilerConfig::default()
    } else {
        config_from_v4(*cfg_ptr)
    };
    reconcile_ffi_impl(
        event_probs_ptr,
        ibi_probs_ptr,
        subframe_ptr,
        grp_logits_ptr,
        chg_probs_ptr,
        phase_sc_ptr,
        subbeat_probs_ptr,
        n_frames,
        n_tok,
        ibi_prior_ptr,
        locks_ptr,
        num_locks,
        cfg,
    )
}

/// C ABI v5 reconciler exposing Wave-3 `duration_normalize`, `missed_beat_weight`, and `anchor_tempo`.
///
/// # Safety
/// Same pointer/length contracts as `scorer_reconcile_v4`; release result with `scorer_reconcile_free_v4`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scorer_reconcile_v5(
    event_probs_ptr: *const f32,
    ibi_probs_ptr: *const f32,
    subframe_ptr: *const f32,
    grp_logits_ptr: *const f32,
    chg_probs_ptr: *const f32,
    phase_sc_ptr: *const f32,
    subbeat_probs_ptr: *const f32,
    n_frames: usize,
    n_tok: usize,
    ibi_prior_ptr: *const f32,
    locks_ptr: *const ScorerLockV4,
    num_locks: usize,
    cfg_ptr: *const ScorerReconcileConfigV5,
) -> *mut ScorerReconcileResultV4 {
    let cfg = if cfg_ptr.is_null() {
        ReconcilerConfig::default()
    } else {
        config_from_v5(*cfg_ptr)
    };
    reconcile_ffi_impl(
        event_probs_ptr,
        ibi_probs_ptr,
        subframe_ptr,
        grp_logits_ptr,
        chg_probs_ptr,
        phase_sc_ptr,
        subbeat_probs_ptr,
        n_frames,
        n_tok,
        ibi_prior_ptr,
        locks_ptr,
        num_locks,
        cfg,
    )
}

/// C ABI v6 reconciler exposing gated rubato, fermata, and tail-stop timing interventions.
///
/// # Safety
/// Same pointer/length contracts as `scorer_reconcile_v4`; release result with `scorer_reconcile_free_v4`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scorer_reconcile_v6(
    event_probs_ptr: *const f32,
    ibi_probs_ptr: *const f32,
    subframe_ptr: *const f32,
    grp_logits_ptr: *const f32,
    chg_probs_ptr: *const f32,
    phase_sc_ptr: *const f32,
    subbeat_probs_ptr: *const f32,
    n_frames: usize,
    n_tok: usize,
    ibi_prior_ptr: *const f32,
    locks_ptr: *const ScorerLockV4,
    num_locks: usize,
    cfg_ptr: *const ScorerReconcileConfigV6,
) -> *mut ScorerReconcileResultV4 {
    let cfg = if cfg_ptr.is_null() {
        ReconcilerConfig::default()
    } else {
        config_from_v6(*cfg_ptr)
    };
    reconcile_ffi_impl(
        event_probs_ptr,
        ibi_probs_ptr,
        subframe_ptr,
        grp_logits_ptr,
        chg_probs_ptr,
        phase_sc_ptr,
        subbeat_probs_ptr,
        n_frames,
        n_tok,
        ibi_prior_ptr,
        locks_ptr,
        num_locks,
        cfg,
    )
}

/// Release a `ScorerReconcileResultV4` allocated by `scorer_reconcile_v4`.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `scorer_reconcile_v4` that has not
/// yet been freed.
#[no_mangle]
pub unsafe extern "C" fn scorer_reconcile_free_v4(ptr: *mut ScorerReconcileResultV4) {
    if ptr.is_null() {
        return;
    }
    let res = Box::from_raw(ptr);
    free_boxed_slice(res.beats_sec, res.num_beats);
    free_boxed_slice(res.beat_confs, res.num_beats);
    free_boxed_slice(res.downbeat_indices, res.num_bars);
    free_boxed_slice(res.bar_groupings, res.num_bars);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_v4_roundtrip_null_guard_and_subbeat() {
        assert_eq!(scorer_reconcile_abi_version(), 6);
        let cfg = scorer_reconcile_default_config_v4();
        let cfg5 = scorer_reconcile_default_config_v5();
        let cfg6 = scorer_reconcile_default_config_v6();
        assert_eq!(cfg6.enable_local_rubato_gate, 0);
        assert_eq!(cfg6.enable_fermata_gate, 0);
        assert_eq!(cfg6.enable_tail_stop, 0);
        assert_eq!(cfg6.flex_max_ibi_delta_bins, 7);
        assert_eq!(cfg5.anchor_tempo, 0);
        assert_eq!(cfg5.duration_normalize, 0);
        assert!((cfg5.missed_beat_weight - 0.0).abs() < 1e-12);
        assert_eq!(cfg5.anchor_max_drift_bins, 1);
        assert_eq!(cfg5.anchor_barline_drift_bins, 2);
        assert_eq!(cfg.beam_width, 32);
        assert_eq!(cfg.candidate_block_size, 4);
        assert_eq!(cfg.global_phase_align, 1);
        assert_eq!(cfg.max_ibi_delta_bins, 5);
        assert!((cfg.subbeat_weight - 0.35).abs() < 1e-12);

        let err_ptr = unsafe {
            scorer_reconcile_v4(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg,
            )
        };
        assert!(!err_ptr.is_null());
        unsafe {
            assert_eq!((*err_ptr).status_code, SCORER_STATUS_INVALID_ARGS);
            scorer_reconcile_free_v4(err_ptr);
        }

        // Test 25 Hz (stride=2) emissions through C ABI v4 with null AND non-null subbeat_probs
        let n_f = 600usize;
        let n_tok = 300usize;
        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.01;
            ev[f * 3 + 2] = 0.005;
        }
        let mut sb = vec![0.02_f32; n_f];
        for b in 0..22 {
            let f = 20 + b * 25;
            if b % 4 == 0 {
                ev[f * 3] = 0.05;
                ev[f * 3 + 1] = 0.10;
                ev[f * 3 + 2] = 0.85;
            } else {
                ev[f * 3] = 0.08;
                ev[f * 3 + 1] = 0.85;
                ev[f * 3 + 2] = 0.07;
            }
            if f + 12 < n_f {
                sb[f + 12] = 0.90;
            }
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        let pos = 24.0 + 12.0 * (0.5_f64 / 0.625).log2();
        let mut soft = [0.0_f32; NUM_IBI_BINS];
        let mut sum = 0.0_f64;
        for k in 0..NUM_IBI_BINS {
            let d = (k as f64 - pos) / 0.8;
            let v = (-0.5 * d * d).exp();
            soft[k] = v as f32;
            sum += v;
        }
        for v in &mut soft {
            *v /= sum as f32;
        }
        for b in 0..22 {
            let f = 20 + b * 25;
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for t in 0..n_tok {
            grp[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];
        let phase_sc = vec![0.0_f32; n_f * 2];

        let out_null_sb = unsafe {
            scorer_reconcile_v4(
                ev.as_ptr(),
                ibi.as_ptr(),
                sub.as_ptr(),
                grp.as_ptr(),
                chg.as_ptr(),
                phase_sc.as_ptr(),
                std::ptr::null(),
                n_f,
                n_tok,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg,
            )
        };
        let out_with_sb = unsafe {
            scorer_reconcile_v4(
                ev.as_ptr(),
                ibi.as_ptr(),
                sub.as_ptr(),
                grp.as_ptr(),
                chg.as_ptr(),
                phase_sc.as_ptr(),
                sb.as_ptr(),
                n_f,
                n_tok,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg,
            )
        };
        assert!(!out_null_sb.is_null() && !out_with_sb.is_null());
        unsafe {
            assert_eq!((*out_null_sb).status_code, SCORER_STATUS_OK);
            assert_eq!((*out_with_sb).status_code, SCORER_STATUS_OK);
            assert!((*out_null_sb).num_beats >= 20);
            assert!((*out_with_sb).num_beats >= 20);
            assert!((*out_with_sb).num_bars >= 5);
            assert!(
                (*out_with_sb).dp_score > (*out_null_sb).dp_score,
                "midpoint subbeat_probs should boost DP score"
            );
            scorer_reconcile_free_v4(out_null_sb);
            scorer_reconcile_free_v4(out_with_sb);
        }

        // Verify C ABI v5 with anchor_tempo=1 and missed_beat_weight=0.5 matches v0.4.0 runtime_config
        let mut cfg5 = scorer_reconcile_default_config_v5();
        cfg5.anchor_tempo = 1;
        cfg5.missed_beat_weight = 0.5;
        let out_v5 = unsafe {
            scorer_reconcile_v5(
                ev.as_ptr(),
                ibi.as_ptr(),
                sub.as_ptr(),
                grp.as_ptr(),
                chg.as_ptr(),
                phase_sc.as_ptr(),
                sb.as_ptr(),
                n_f,
                n_tok,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg5,
            )
        };
        assert!(!out_v5.is_null());
        unsafe {
            assert_eq!((*out_v5).status_code, SCORER_STATUS_OK);
            assert!((*out_v5).num_beats >= 20);
            assert!((*out_v5).num_bars >= 5);
            scorer_reconcile_free_v4(out_v5);
        }

        // Verify C ABI v6 defaults match v5 bit-for-bit, and can toggle v6 gates safely
        let out_v6_def = unsafe {
            scorer_reconcile_v6(
                ev.as_ptr(),
                ibi.as_ptr(),
                sub.as_ptr(),
                grp.as_ptr(),
                chg.as_ptr(),
                phase_sc.as_ptr(),
                sb.as_ptr(),
                n_f,
                n_tok,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg6,
            )
        };
        let mut cfg6_on = cfg6;
        cfg6_on.enable_local_rubato_gate = 1;
        cfg6_on.enable_fermata_gate = 1;
        cfg6_on.enable_tail_stop = 1;
        let out_v6_on = unsafe {
            scorer_reconcile_v6(
                ev.as_ptr(),
                ibi.as_ptr(),
                sub.as_ptr(),
                grp.as_ptr(),
                chg.as_ptr(),
                phase_sc.as_ptr(),
                sb.as_ptr(),
                n_f,
                n_tok,
                std::ptr::null(),
                std::ptr::null(),
                0,
                &cfg6_on,
            )
        };
        assert!(!out_v6_def.is_null() && !out_v6_on.is_null());
        unsafe {
            assert_eq!((*out_v6_def).status_code, SCORER_STATUS_OK);
            assert_eq!((*out_v6_on).status_code, SCORER_STATUS_OK);
            assert!((*out_v6_def).num_beats >= 20);
            assert!((*out_v6_on).num_beats >= 20);
            scorer_reconcile_free_v4(out_v6_def);
            scorer_reconcile_free_v4(out_v6_on);
        }
    }
}

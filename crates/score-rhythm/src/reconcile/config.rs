use score_domain::error::ScoreError;
use score_domain::vocabulary::{
    ibi_sec_to_bin, FRAME_HOP_SEC, M1_STRIDE, NUM_IBI_BINS, NUM_PULSE_GROUPINGS,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const TAIL_STOP_SILENT_MASS: f64 = 0.35;
pub const TAIL_STOP_BONUS_PER_SEC: f64 = 2.80;
pub const TAIL_STOP_MISS_WEIGHT: f64 = 3.50;
pub const TAIL_SCAN_LOOKBACK_SEC: f64 = 10.0;

pub const DP_GROUPINGS: [usize; 7] = [0, 1, 2, 3, 4, 5, 7];

pub const MIN_IBI_FRAMES: i32 = 8;
pub const MAX_IBI_FRAMES: i32 = 125;
pub const MAX_FERMATA_FRAMES: i32 = 250;
pub const COARSE_BRIDGE_BLOCK: usize = 16;

/// Default pulse grouping ID for each of the 18 written time signatures (`WRITTEN_TS_NAMES`).
/// Matches `scorer/m2/vocab.py::WRITTEN_TS_DEFAULT_GROUPING`.
pub const WRITTEN_TS_DEFAULT_GROUPING_ID: [usize; 18] = [
    2, // 0: 4/4 -> 4-sim
    1, // 1: 3/4 -> 3-sim
    0, // 2: 2/4 -> 2-sim
    3, // 3: 6/8 -> 2-cmp
    0, // 4: 2/2 -> 2-sim
    5, // 5: 12/8 -> 4-cmp
    1, // 6: 3/8 -> 3-sim
    4, // 7: 9/8 -> 3-cmp
    5, // 8: 12/16 -> 4-cmp
    1, // 9: 3/2 -> 3-sim
    3, // 10: 6/4 -> 2-cmp
    7, // 11: 5/4 -> 5-sim
    7, // 12: 5/8 -> 5-sim
    8, // 13: 24/16 -> 8-cmp
    2, // 14: 4/8 -> 4-sim
    2, // 15: 4/2 -> 4-sim
    3, // 16: 6/16 -> 2-cmp
    9, // 17: other -> other
];

/// Sibling pulse groupings explored after the posterior-ranked alternative in lazy Top-K search.
pub fn grouping_siblings(grp_id: usize) -> &'static [usize] {
    match grp_id {
        0 => &[2, 3, 1],
        1 => &[3, 2, 4],
        2 => &[0, 1, 5],
        3 => &[1, 5, 0],
        4 => &[1, 3, 5],
        5 => &[3, 2, 4],
        7 => &[2, 1, 0],
        _ => &[],
    }
}

/// Errors returned by the rhythm reconciliation, opening-phase, and fallback engines.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReconcilerError {
    #[error("{0}")]
    InvalidShape(String),
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    InfeasibleLocks(String),
}

impl From<ScoreError> for ReconcilerError {
    fn from(err: ScoreError) -> Self {
        Self::InvalidArgument(err.to_string())
    }
}

/// Element trait allowing both `f32` and `f64` Model 1 emission buffers without intermediate copies.
pub trait FloatElem: Copy + Sync + Send {
    fn to_f64(self) -> f64;
}

impl FloatElem for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl FloatElem for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

fn default_true() -> bool {
    true
}

/// Hyperparameters for the bounded semi-Markov Viterbi beat and metre reconciler.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReconcilerConfig {
    pub max_candidates_per_5min: usize,
    pub candidate_block_size: usize,
    pub beam_width: usize,
    pub ibi_weight: f64,
    pub grouping_weight: f64,
    pub huber_weight: f64,
    pub huber_delta_bins: f64,
    pub fermata_cost: f64,
    pub metre_change_cost: f64,
    pub written_ts_change_cost: f64,
    pub event_logodds_scale: f64,
    pub downbeat_bonus: f64,
    pub phase_weight: f64,
    pub phase_resync_cost: f64,
    pub tempo_band_min_bin: usize,
    pub tempo_band_max_bin: usize,
    pub global_phase_align: bool,
    pub max_ibi_delta_bins: usize,
    pub rubato_extra_cost: f64,
    pub subbeat_weight: f64,
    pub duration_normalize: bool,
    pub missed_beat_weight: f64,
    pub anchor_tempo: bool,
    pub anchor_max_drift_bins: usize,
    pub anchor_barline_drift_bins: usize,
    #[serde(default)]
    pub enable_dn_level_selector: bool,
    #[serde(default)]
    pub dn_selector_ambig_thresh: f64,
    #[serde(default = "default_true")]
    pub apply_grouping_piece_prior: bool,
}

impl Default for ReconcilerConfig {
    fn default() -> Self {
        Self {
            max_candidates_per_5min: 2500,
            candidate_block_size: 4,
            beam_width: 32,
            ibi_weight: 0.65,
            grouping_weight: 0.80,
            huber_weight: 0.50,
            huber_delta_bins: 1.5,
            fermata_cost: 4.5,
            metre_change_cost: 60.0,
            written_ts_change_cost: 18.0,
            event_logodds_scale: 1.0,
            downbeat_bonus: 0.0,
            phase_weight: 0.80,
            phase_resync_cost: 9.0,
            tempo_band_min_bin: 0,
            tempo_band_max_bin: NUM_IBI_BINS - 1,
            global_phase_align: true,
            max_ibi_delta_bins: 5,
            rubato_extra_cost: 1.0,
            subbeat_weight: 0.35,
            duration_normalize: false,
            missed_beat_weight: 0.50,
            anchor_tempo: true,
            anchor_max_drift_bins: 1,
            anchor_barline_drift_bins: 2,
            enable_dn_level_selector: false,
            dn_selector_ambig_thresh: 0.0,
            apply_grouping_piece_prior: true,
        }
    }
}

/// Borrowed flat-slice view of Model 1 emissions produced for beat and metre decoding.
#[derive(Clone, Copy, Debug)]
pub struct EmissionsView<'a, T: FloatElem> {
    pub event_probs: &'a [T],
    pub ibi_probs: &'a [T],
    pub subframe: &'a [T],
    pub grouping_logits: &'a [T],
    pub written_ts_logits: &'a [T],
    pub ts_change_probs: &'a [T],
    pub phase_sc: Option<&'a [T]>,
    pub subbeat_probs: Option<&'a [T]>,
    pub n_frames: usize,
    pub n_tok: usize,
    pub n_wts_tok: usize,
    pub n_wts_classes: usize,
}

impl<'a, T: FloatElem> EmissionsView<'a, T> {
    fn validate_common(&self, require_subframe: bool) -> Result<(), ReconcilerError> {
        if self.event_probs.len() != self.n_frames * 3 {
            return Err(ReconcilerError::InvalidShape(
                "event_probs shape mismatch".into(),
            ));
        }
        if self.ibi_probs.len() != self.n_frames * NUM_IBI_BINS {
            return Err(ReconcilerError::InvalidShape(
                "ibi_probs shape mismatch".into(),
            ));
        }
        if require_subframe && self.subframe.len() != self.n_frames {
            return Err(ReconcilerError::InvalidShape(
                "subframe shape mismatch".into(),
            ));
        }
        if !require_subframe && !self.subframe.is_empty() && self.subframe.len() != self.n_frames {
            return Err(ReconcilerError::InvalidShape(
                "subframe shape mismatch".into(),
            ));
        }
        if self.grouping_logits.len() != self.n_tok * NUM_PULSE_GROUPINGS {
            return Err(ReconcilerError::InvalidShape(
                "grouping_logits shape mismatch".into(),
            ));
        }
        if !self.written_ts_logits.is_empty()
            && (self.n_wts_classes == 0
                || self.written_ts_logits.len() != self.n_wts_tok * self.n_wts_classes)
        {
            return Err(ReconcilerError::InvalidShape(
                "written_ts_logits shape mismatch".into(),
            ));
        }
        if self.ts_change_probs.len() != self.n_tok && self.ts_change_probs.len() != self.n_frames
        {
            return Err(ReconcilerError::InvalidShape(
                "ts_change_probs length must match n_tok or n_frames".into(),
            ));
        }
        if let Some(ph) = self.phase_sc {
            if ph.len() != self.n_frames * 2 {
                return Err(ReconcilerError::InvalidShape(
                    "phase_sc shape mismatch".into(),
                ));
            }
        }
        if let Some(sb) = self.subbeat_probs {
            if sb.len() != self.n_frames {
                return Err(ReconcilerError::InvalidShape(
                    "subbeat_probs shape mismatch".into(),
                ));
            }
        }
        Ok(())
    }

    /// Validate slice lengths for DP decoding (requires `subframe` of length `n_frames`).
    pub fn validate(&self) -> Result<(), ReconcilerError> {
        self.validate_common(true)
    }

    /// Validate slice lengths for rescoring (`subframe` is unused and optional).
    pub fn validate_for_rescore(&self) -> Result<(), ReconcilerError> {
        self.validate_common(false)
    }
}

/// Compute dynamic token stride matching `reconciler._compute_tok_stride`.
#[inline]
pub fn compute_tok_stride(n_frames: usize, n_tok: usize) -> usize {
    if n_tok == 0 {
        return M1_STRIDE;
    }
    (score_domain::numeric::round_ties_even((n_frames as f64) / (n_tok as f64)) as usize).max(1)
}

/// Map frame delta `d_frames` to IBI coarse bin index in `[0, 48]`.
#[inline(always)]
pub fn frames_to_coarse_bin(d_frames: i32) -> usize {
    let ibi_sec = (d_frames as f64 * FRAME_HOP_SEC).max(0.10);
    ibi_sec_to_bin(ibi_sec)
}

/// Symmetric Huber penalty used for tempo-smoothness regularization.
#[inline(always)]
pub fn huber(x: f64, delta: f64) -> f64 {
    let ax = x.abs();
    if ax <= delta {
        0.5 * ax * ax
    } else {
        delta * (ax - 0.5 * delta)
    }
}

/// Compute exact O(1)-query prefix sum of missed interior beat peaks (`p_ev > 0.5`).
pub fn build_missed_beat_prefix<T: FloatElem>(
    p_ev: &[f64],
    subbeat: Option<&[T]>,
) -> Vec<f64> {
    let n_f = p_ev.len();
    let mut cs = vec![0.0_f64; n_f + 1];
    let mut acc = 0.0_f64;
    for f in 0..n_f {
        let mut v = 0.0_f64;
        if f >= 1
            && f + 1 < n_f
            && p_ev[f] >= p_ev[f - 1]
            && p_ev[f] > p_ev[f + 1]
            && p_ev[f] > 0.50
        {
            let sb_v = subbeat
                .map(|sb| sb[f].to_f64().clamp(0.0, 1.0))
                .unwrap_or(0.0);
            let p_eff = (p_ev[f] - 0.5 * sb_v).clamp(0.0, 0.98);
            if p_eff > 0.50 {
                v = -(1.0 - p_eff).ln() - std::f64::consts::LN_2;
            }
        }
        acc += v;
        cs[f + 1] = acc;
    }
    cs
}

/// Row-wise log-softmax and column means over `[n_rows, n_cols]` logits.
pub(crate) fn log_softmax_rows<T: FloatElem>(
    logits: &[T],
    n_rows: usize,
    n_cols: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut lp = vec![0.0_f64; n_rows * n_cols];
    let mut mean_col = vec![0.0_f64; n_cols];
    if n_rows == 0 || n_cols == 0 {
        return (lp, mean_col);
    }
    for r in 0..n_rows {
        let base = r * n_cols;
        let mut max_v = f64::NEG_INFINITY;
        for c in 0..n_cols {
            let v = logits[base + c].to_f64();
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum_exp = 0.0_f64;
        for c in 0..n_cols {
            let e = (logits[base + c].to_f64() - max_v).exp();
            sum_exp += e;
        }
        let log_sum = sum_exp.ln();
        for c in 0..n_cols {
            let val = (logits[base + c].to_f64() - max_v) - log_sum;
            lp[base + c] = val;
            mean_col[c] += val;
        }
    }
    let inv = 1.0 / (n_rows as f64);
    for m in &mut mean_col {
        *m *= inv;
    }
    (lp, mean_col)
}

/// Row-wise pulse-grouping log-probs at token rate, optionally mixed with the soft piece-level prior.
/// Returns `(grp_lp, raw_mean_grp)` where `raw_mean_grp` is the per-class mean before prior mixing.
pub(crate) fn compute_grouping_log_probs<T: FloatElem>(
    grp_logits: &[T],
    n_tok: usize,
    apply_piece_prior: bool,
) -> (Vec<f64>, [f64; NUM_PULSE_GROUPINGS]) {
    let (mut grp_lp, mean_grp_vec) = log_softmax_rows(grp_logits, n_tok, NUM_PULSE_GROUPINGS);
    let mut mean_grp = [0.0_f64; NUM_PULSE_GROUPINGS];
    for (dst, &src) in mean_grp.iter_mut().zip(mean_grp_vec.iter()) {
        *dst = src;
    }
    if apply_piece_prior && n_tok > 0 {
        for tok in 0..n_tok {
            let base = tok * NUM_PULSE_GROUPINGS;
            let mut max_v = f64::NEG_INFINITY;
            for g in 0..NUM_PULSE_GROUPINGS {
                let v = grp_lp[base + g] + mean_grp[g];
                grp_lp[base + g] = v;
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0_f64;
            for g in 0..NUM_PULSE_GROUPINGS {
                sum_exp += (grp_lp[base + g] - max_v).exp();
            }
            let log_sum = sum_exp.ln();
            for g in 0..NUM_PULSE_GROUPINGS {
                grp_lp[base + g] = (grp_lp[base + g] - max_v) - log_sum;
            }
        }
    }
    (grp_lp, mean_grp)
}

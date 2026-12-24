//! BeatMetre prediction normalization, softmax/log-softmax helpers, and Model 1 change-peak extraction.

use score_domain::numeric::{round_decimal_12, round_ties_even};
use score_domain::vocabulary::{FRAME_RATE_HZ, M1_STRIDE};
use score_features::{normalize_timeline_origin_sec, round_decimal_9};

/// Active pulse groupings explored in BeatMetre bar-phase Viterbi (`0..=5, 7`).
pub const BM_DP_GROUPINGS: [usize; 7] = [0, 1, 2, 3, 4, 5, 7];

/// Number of classes in the unified BeatMetre bar-phase head (`0..=7`).
pub const NUM_PHASE_CLASSES: usize = 8;

/// Beat-level tempo-octave state `0.5x` (beats are half as dense as 1x).
pub const OCTAVE_HALF: usize = 0;
/// Beat-level tempo-octave state `1.0x` (correct metrical beat level).
pub const OCTAVE_ONE: usize = 1;
/// Beat-level tempo-octave state `2.0x` (beats are twice as dense as 1x).
pub const OCTAVE_DOUBLE: usize = 2;

/// Borrowed view over BeatMetre neural outputs (accepting logits and/or precomputed probs).
#[derive(Debug, Clone, Copy, Default)]
pub struct BeatMetrePredsView<'a> {
    pub n_beats: usize,
    pub downbeat_logits: Option<&'a [f64]>,
    pub downbeat_probs: Option<&'a [f64]>,
    pub grouping_logits: Option<(&'a [f64], usize)>,
    pub grouping_probs: Option<(&'a [f64], usize)>,
    pub written_ts_logits: Option<(&'a [f64], usize)>,
    pub written_ts_probs: Option<(&'a [f64], usize)>,
    pub octave_logits: Option<(&'a [f64], usize)>,
    pub octave_probs: Option<(&'a [f64], usize)>,
    pub phase_logits: Option<(&'a [f64], usize)>,
    pub phase_probs: Option<(&'a [f64], usize)>,
}

/// Precomputed per-beat bar-phase emission table supporting both binary downbeat
/// (`log_db` / `log_not_db`) and unified 8-way phase log-probabilities.
pub(crate) struct PhaseEmissionTable {
    is_phase_8: bool,
    log_db: Vec<f64>,
    log_not_db: Vec<f64>,
    phase_lp: Vec<f64>,
    prior_alpha: f64,
    log_pi: [f64; NUM_PHASE_CLASSES],
    bpb_log_bonus: f64,
}

impl PhaseEmissionTable {
    pub(crate) fn from_binary(log_db: Vec<f64>, log_not_db: Vec<f64>) -> Self {
        Self {
            is_phase_8: false,
            log_db,
            log_not_db,
            phase_lp: Vec::new(),
            prior_alpha: 0.0,
            log_pi: [0.0; NUM_PHASE_CLASSES],
            bpb_log_bonus: 0.0,
        }
    }

    pub(crate) fn from_phase_8(
        phase_lp_8: Vec<f64>,
        prior_alpha: f64,
        log_pi_phase: Option<&[f64; NUM_PHASE_CLASSES]>,
    ) -> Self {
        let (alpha, log_pi) = match log_pi_phase {
            Some(lp) if prior_alpha != 0.0 => (prior_alpha, *lp),
            _ => (0.0, [0.0; NUM_PHASE_CLASSES]),
        };
        Self {
            is_phase_8: true,
            log_db: Vec::new(),
            log_not_db: Vec::new(),
            phase_lp: phase_lp_8,
            prior_alpha: alpha,
            log_pi,
            bpb_log_bonus: 0.0,
        }
    }

    pub(crate) fn with_bpb_log_bonus(mut self, bonus: f64) -> Self {
        self.bpb_log_bonus = bonus;
        self
    }

    #[inline]
    pub(crate) fn emission(&self, beat_idx: usize, ph: usize, bpb: usize) -> f64 {
        if self.is_phase_8 {
            let k = ph.min(NUM_PHASE_CLASSES - 1);
            let bonus = if self.bpb_log_bonus != 0.0 {
                self.bpb_log_bonus * (bpb.max(1) as f64).ln()
            } else {
                0.0
            };
            self.phase_lp[beat_idx * NUM_PHASE_CLASSES + k] - self.prior_alpha * self.log_pi[k] + bonus
        } else if ph == 0 {
            self.log_db[beat_idx]
        } else {
            self.log_not_db[beat_idx]
        }
    }

    pub(crate) fn db_prob_of_phase_8(phase_logits: &[f64], n_b: usize, n_pc: usize) -> Vec<f64> {
        if n_b == 0 || n_pc == 0 || phase_logits.len() != n_b * n_pc {
            return Vec::new();
        }
        let sm = softmax_rows_f64(phase_logits, n_b, n_pc);
        (0..n_b).map(|i| sm[i * n_pc]).collect()
    }
}

/// Bar phase for a pickup beat `i < db0` aligned with first downbeat `db0` and bar length `bpb0`.
#[inline]
pub(crate) fn pickup_phase(i: usize, db0: usize, bpb0: usize) -> usize {
    let bpb = bpb0.max(1);
    (bpb - ((db0 - i) % bpb)) % bpb
}

/// Optional Model 1 emissions consumed by BeatMetre refinement (`ts_change_probs`, `written_ts_logits`).
#[derive(Debug, Clone, Copy, Default)]
pub struct M1RefinerInputs<'a> {
    pub ts_change_probs: Option<&'a [f64]>,
    pub n_event_frames: Option<usize>,
    pub written_ts_logits: Option<(&'a [f64], usize, usize)>,
    pub timeline_origin_sec: f64,
}

/// Row-wise numerically stable log-softmax over `[n_rows, n_cols]` `f64` logits.
pub fn log_softmax_rows_f64(logits: &[f64], n_rows: usize, n_cols: usize) -> Vec<f64> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; n_rows * n_cols];
    for r in 0..n_rows {
        let base = r * n_cols;
        let mut max_v = f64::NEG_INFINITY;
        for c in 0..n_cols {
            let v = logits[base + c];
            if v > max_v || v.is_nan() {
                max_v = v;
            }
        }
        let mut sum_e = 0.0_f64;
        for c in 0..n_cols {
            sum_e += (logits[base + c] - max_v).exp();
        }
        let log_sum = sum_e.ln();
        for c in 0..n_cols {
            out[base + c] = (logits[base + c] - max_v) - log_sum;
        }
    }
    out
}

/// Row-wise numerically stable softmax over `[n_rows, n_cols]` `f64` logits.
pub fn softmax_rows_f64(logits: &[f64], n_rows: usize, n_cols: usize) -> Vec<f64> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; n_rows * n_cols];
    for r in 0..n_rows {
        let base = r * n_cols;
        let mut max_v = f64::NEG_INFINITY;
        for c in 0..n_cols {
            let v = logits[base + c];
            if v > max_v || v.is_nan() {
                max_v = v;
            }
        }
        let mut sum_e = 0.0_f64;
        for c in 0..n_cols {
            let e = (logits[base + c] - max_v).exp();
            out[base + c] = e;
            sum_e += e;
        }
        let denom = sum_e.max(1e-12);
        for c in 0..n_cols {
            out[base + c] /= denom;
        }
    }
    out
}

/// Resolve `[n_beats]` downbeat probabilities from `downbeat_probs`, sigmoid of `downbeat_logits`,
/// or phase-0 probability of 8-way `phase_probs` / softmax of `phase_logits`.
pub fn resolve_downbeat_probs(preds: &BeatMetrePredsView<'_>) -> Option<(Vec<f64>, usize)> {
    if let Some(p) = preds.downbeat_probs {
        return Some((p.to_vec(), p.len()));
    }
    if let Some(lg) = preds.downbeat_logits {
        let probs = lg
            .iter()
            .map(|&v| {
                let c = v.clamp(-30.0, 30.0);
                1.0 / (1.0 + (-c).exp())
            })
            .collect();
        return Some((probs, lg.len()));
    }
    if let Some((pp, cols)) = preds.phase_probs {
        if cols == NUM_PHASE_CLASSES && pp.len() % NUM_PHASE_CLASSES == 0 {
            let n_b = pp.len() / NUM_PHASE_CLASSES;
            let probs = (0..n_b).map(|i| pp[i * NUM_PHASE_CLASSES]).collect();
            return Some((probs, n_b));
        }
    }
    if let Some((pl, cols)) = preds.phase_logits {
        if cols == NUM_PHASE_CLASSES && pl.len() % NUM_PHASE_CLASSES == 0 {
            let n_b = pl.len() / NUM_PHASE_CLASSES;
            return Some((
                PhaseEmissionTable::db_prob_of_phase_8(pl, n_b, NUM_PHASE_CLASSES),
                n_b,
            ));
        }
    }
    None
}

/// Resolve `[n_beats]` downbeat probabilities applying `sigmoid((logit / temp) + bias)`.
///
/// When `downbeat_logit_bias == 0.0 && downbeat_logit_temp == 1.0`, delegates directly to
/// [`resolve_downbeat_probs`] so uncalibrated paths stay bit-exact.
pub fn resolve_downbeat_probs_calibrated(
    preds: &BeatMetrePredsView<'_>,
    downbeat_logit_bias: f64,
    downbeat_logit_temp: f64,
) -> Option<(Vec<f64>, usize)> {
    if downbeat_logit_bias == 0.0 && downbeat_logit_temp == 1.0 {
        return resolve_downbeat_probs(preds);
    }
    let calibrate_probs = |raw_probs: &[f64]| -> Vec<f64> {
        raw_probs
            .iter()
            .map(|&raw| {
                let pc = raw.clamp(1e-5, 1.0 - 1e-5);
                let lg = (pc / (1.0 - pc)).ln();
                let c = ((lg / downbeat_logit_temp) + downbeat_logit_bias).clamp(-30.0, 30.0);
                1.0 / (1.0 + (-c).exp())
            })
            .collect()
    };
    if let Some(lg) = preds.downbeat_logits {
        let probs = lg
            .iter()
            .map(|&v| {
                let c = ((v / downbeat_logit_temp) + downbeat_logit_bias).clamp(-30.0, 30.0);
                1.0 / (1.0 + (-c).exp())
            })
            .collect();
        return Some((probs, lg.len()));
    }
    if let Some(p) = preds.downbeat_probs {
        return Some((calibrate_probs(p), p.len()));
    }
    if let Some((pp, cols)) = preds.phase_probs {
        if cols == NUM_PHASE_CLASSES && pp.len() % NUM_PHASE_CLASSES == 0 {
            let n_b = pp.len() / NUM_PHASE_CLASSES;
            let raw_p0: Vec<f64> = (0..n_b).map(|i| pp[i * NUM_PHASE_CLASSES]).collect();
            return Some((calibrate_probs(&raw_p0), n_b));
        }
    }
    if let Some((pl, cols)) = preds.phase_logits {
        if cols == NUM_PHASE_CLASSES && pl.len() % NUM_PHASE_CLASSES == 0 {
            let n_b = pl.len() / NUM_PHASE_CLASSES;
            let raw_p0 = PhaseEmissionTable::db_prob_of_phase_8(pl, n_b, NUM_PHASE_CLASSES);
            return Some((calibrate_probs(&raw_p0), n_b));
        }
    }
    None
}

/// Resolve `[rows, cols]` probability matrix from `probs` or softmax of `logits`.
pub fn resolve_probs_2d(
    probs: Option<(&[f64], usize)>,
    logits: Option<(&[f64], usize)>,
) -> Option<(Vec<f64>, usize, usize)> {
    if let Some((p, cols)) = probs {
        if cols > 0 && p.len() % cols == 0 {
            return Some((p.to_vec(), p.len() / cols, cols));
        }
    }
    if let Some((lg, cols)) = logits {
        if cols > 0 && lg.len() % cols == 0 {
            let rows = lg.len() / cols;
            return Some((softmax_rows_f64(lg, rows, cols), rows, cols));
        }
    }
    None
}

/// Extract per-beat local max Model 1 `ts_change_probs` within ±0.20 s of each beat.
pub fn extract_beat_ts_change_peaks(
    beats_sec: &[f64],
    ts_change_probs: Option<&[f64]>,
    n_event_frames: Option<usize>,
    timeline_origin_sec: f64,
) -> Vec<f64> {
    let n_b = beats_sec.len();
    if n_b == 0 {
        return Vec::new();
    }
    let Some(chg_arr) = ts_change_probs.filter(|s| !s.is_empty()) else {
        return vec![0.02; n_b];
    };

    let n_tok = chg_arr.len();
    let tok_stride = match n_event_frames.filter(|&n| n > 0) {
        Some(n_f) => (round_ties_even((n_f as f64) / (n_tok as f64)) as usize).max(1),
        None => M1_STRIDE,
    };
    let tok_hop = (tok_stride as f64) / FRAME_RATE_HZ;
    let rad = (round_ties_even(0.20 / tok_hop.max(1e-4)) as usize).max(2) as isize;
    let m1_origin = normalize_timeline_origin_sec(Some(timeline_origin_sec));

    let mut peaks = Vec::with_capacity(n_b);
    for &bt in beats_sec {
        let bt_m1 = round_decimal_12((bt - m1_origin).max(0.0));
        let c = round_ties_even(round_decimal_9(bt_m1 / tok_hop)) as isize;
        let lo = (c - rad).max(0) as usize;
        let hi = (c + rad + 1).min(n_tok as isize);
        if hi > lo as isize {
            let hi_u = hi as usize;
            let mut m = f64::NEG_INFINITY;
            for &v in &chg_arr[lo..hi_u] {
                if v > m || v.is_nan() {
                    m = v;
                }
            }
            peaks.push(m.clamp(0.0, 1.0));
        } else {
            peaks.push(0.01);
        }
    }
    peaks
}

/// Resolve `(log_db, log_not_db)` from finite `downbeat_probs` or finite `downbeat_logits`.
pub fn resolve_downbeat_log_probs(
    downbeat_probs: Option<&[f64]>,
    downbeat_logits: Option<&[f64]>,
    expected_beats: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if expected_beats == 0 {
        return None;
    }
    let probs_to_pair = |probs: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut log_db = Vec::with_capacity(expected_beats);
        let mut log_not_db = Vec::with_capacity(expected_beats);
        for &raw in probs {
            let p = raw.clamp(1e-5, 1.0 - 1e-5);
            log_db.push(p.ln());
            log_not_db.push((1.0 - p).ln());
        }
        (log_db, log_not_db)
    };
    if let Some(p) = downbeat_probs {
        if p.len() == expected_beats && p.iter().all(|v| v.is_finite()) {
            return Some(probs_to_pair(p));
        }
    }
    if let Some(lg) = downbeat_logits {
        if lg.len() == expected_beats && lg.iter().all(|v| v.is_finite()) {
            let probs: Vec<f64> = lg
                .iter()
                .map(|&raw_l| {
                    let clamped = raw_l.clamp(-30.0, 30.0);
                    1.0 / (1.0 + (-clamped).exp())
                })
                .collect();
            return Some(probs_to_pair(&probs));
        }
    }
    None
}

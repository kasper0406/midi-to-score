//! Pure-Rust bounded semi-Markov Viterbi beat & metre reconciler.
//!
//! Mirrors the exact mathematical objective of `scorer/m2/reconciler.py`:
//! - Dynamic token stride (`stride = max(1, round(n_frames / n_tok))`, supporting 25 Hz & 12.5 Hz).
//! - Tight candidate thinning (`block_size = 4`, 80 ms) unlocking Presto Scherzos (~180 ms IBI)
//!   with reserved user-locked slots and 320 ms coarse bridge protection.
//! - Relative log-odds event scoring (`log p_t^c - log p_t^0`) + downbeat bonus.
//! - Interior + endpoint-vs-midpoint phase scoring (`cos(u), cos(v), cos(mid)`) rejecting `0.5x`
//!   subdivision locks.
//! - 12-bin/octave coarse tempo state (`8..125` frames/beat) reading 49-bin IBI emissions
//!   normalized by training prior + Huber smoothness + 1-bit non-consecutive fermata edges +
//!   optional tempo-band constraints for top-K octave hypothesis extraction.
//! - Diverse beam pruning (default width 32) preserving `(tempo_band, grouping)` AND all bar phases
//!   `phi` for leading groupings to prevent early bar-phase lock-in on unaccompanied openings.
//! - Post-DP exact `bpb`-state global bar-phase alignment Viterbi over the decoded beat sequence
//!   respecting user downbeat locks and metre-change barlines.
//! - User override locks (`downbeat`, `beat`, `grouping`, `tempo_scale`) never skipped over.

use std::cmp::Ordering;

pub const FRAME_RATE_HZ: f64 = 50.0;
pub const FRAME_HOP_SEC: f64 = 1.0 / FRAME_RATE_HZ; // 0.02 s
pub const M1_STRIDE: usize = 2; // 25 Hz default (reconcile_dp_core computes dynamic stride)

pub const NUM_IBI_BINS: usize = 49;
pub const IBI_BASE_SEC: f64 = 0.625;
pub const IBI_BINS_PER_OCTAVE: f64 = 12.0;

pub const NUM_PULSE_GROUPINGS: usize = 10;
pub const DP_GROUPINGS: [usize; 7] = [0, 1, 2, 3, 4, 5, 7];
pub const PULSE_GROUPING_BEATS_PER_BAR: [usize; 10] = [2, 3, 4, 2, 3, 4, 1, 5, 8, 4];
pub const PULSE_GROUPING_IS_COMPOUND: [bool; 10] = [
    false, false, false, true, true, true, false, false, true, false,
];

pub const MIN_IBI_FRAMES: i32 = 8;
pub const MAX_IBI_FRAMES: i32 = 125;
pub const MAX_FERMATA_FRAMES: i32 = 250;

// MAX_FERMATA_FRAMES = 250 < 256 and seed_end_frame = 250 < 256 -> zero ring collisions!
const RING_SIZE: usize = 256;
const RING_MASK: usize = RING_SIZE - 1;
const NUM_TEMPO_BANDS: usize = 9; // 49 bins / 6 -> 0..=8
const COARSE_BRIDGE_BLOCK: usize = 16; // 320 ms coarse connectivity guarantee
const MAX_STATE_ID: usize = NUM_IBI_BINS * NUM_PULSE_GROUPINGS * 8 * 2; // 7840 (15.6 KB u16 LUT -> L1 cache!)

/// Trait for `f32` / `f64` input slices so both Python float32/float64 and CoreML f32
/// buffers can be consumed without intermediate Python-side float64 copies.
pub trait FloatElem: Copy {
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

#[derive(Clone, Copy, Debug)]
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
    /// Normalize interval scores (`weighted_ibi`, `ph_term`, `sb_mid`) by elapsed duration `d * FRAME_HOP_SEC`.
    pub duration_normalize: bool,
    /// Penalty weight for skipping clear interior beat peaks (`p_ev > 0.5`) inside an edge.
    pub missed_beat_weight: f64,
    /// Decouple phrase tempo anchor `k_anchor` from instantaneous rubato edge bin `kp_edge`.
    pub anchor_tempo: bool,
    /// Max `k_anchor` drift (bins) per interior beat when `anchor_tempo` is enabled.
    pub anchor_max_drift_bins: usize,
    /// Max `k_anchor` drift (bins) at barlines / fermatas / cadence resets when `anchor_tempo` is enabled.
    pub anchor_barline_drift_bins: usize,
    /// Enable audio-only local rubato gate (`v0.7.0`).
    pub enable_local_rubato_gate: bool,
    /// Local max IBI delta bins inside flexible passages when `enable_local_rubato_gate` is true.
    pub flex_max_ibi_delta_bins: usize,
    /// Local rubato extra cost inside flexible passages when `enable_local_rubato_gate` is true.
    pub flex_rubato_extra_cost: f64,
    /// Local Huber weight inside flexible passages when `enable_local_rubato_gate` is true.
    pub flex_huber_weight: f64,
    /// Minimum beat+downbeat probability to count as a peak for local rubato estimation.
    pub flex_peak_thresh: f64,
    /// Hysteresis entry threshold for rolling local flexibility score.
    pub flex_enter_thresh: f64,
    /// Hysteresis exit threshold for rolling local flexibility score.
    pub flex_exit_thresh: f64,
    /// Enable precision-first fermata / caesura interior silence + landing gate (`v0.7.0`).
    pub enable_fermata_gate: bool,
    /// Max interior beat+downbeat peak probability allowed inside a gated fermata span.
    pub fermata_max_interior_peak: f64,
    /// Max fraction of active interior frames (`p_ev >= 0.25`) allowed inside a gated fermata span.
    pub fermata_max_interior_density: f64,
    /// Minimum destination event log-odds required to land after a gated fermata.
    pub fermata_min_dest_ev_lo: f64,
    /// Minimum destination local IBI probability mass (`k_center +- 3`) for a gated fermata.
    pub fermata_min_dest_ibi_mass: f64,
    /// Enable explicit tail termination stop state (`v0.7.0`).
    pub enable_tail_stop: bool,
    /// Trailing excess beat probability mass below which stopping early is rewarded as silent.
    pub tail_stop_silent_mass: f64,
    /// Stop-state bonus per silent trailing second (capped at 6s).
    pub tail_stop_bonus_per_sec: f64,
    /// Penalty multiplier per unit of trailing excess beat mass skipped by stopping early.
    pub tail_stop_miss_weight: f64,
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
            event_logodds_scale: 1.0,
            downbeat_bonus: 0.0,
            phase_weight: 1.0,
            phase_resync_cost: 9.0,
            tempo_band_min_bin: 0,
            tempo_band_max_bin: NUM_IBI_BINS - 1,
            global_phase_align: true,
            max_ibi_delta_bins: 5,
            rubato_extra_cost: 1.0,
            subbeat_weight: 0.35,
            duration_normalize: false,
            missed_beat_weight: 0.0,
            anchor_tempo: false,
            anchor_max_drift_bins: 1,
            anchor_barline_drift_bins: 2,
            enable_local_rubato_gate: false,
            flex_max_ibi_delta_bins: 7,
            flex_rubato_extra_cost: 0.0,
            flex_huber_weight: 0.25,
            flex_peak_thresh: 0.35,
            flex_enter_thresh: 0.65,
            flex_exit_thresh: 0.40,
            enable_fermata_gate: false,
            fermata_max_interior_peak: 0.45,
            fermata_max_interior_density: 0.20,
            fermata_min_dest_ev_lo: -0.25,
            fermata_min_dest_ibi_mass: 0.08,
            enable_tail_stop: false,
            tail_stop_silent_mass: 0.35,
            tail_stop_bonus_per_sec: 2.80,
            tail_stop_miss_weight: 3.50,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReconcileDpOutput {
    pub beats_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
    pub bar_groupings: Vec<usize>,
    pub beat_confs: Vec<f64>,
    pub dp_score: f64,
    pub num_candidates: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconcileError {
    InvalidShape(&'static str),
    InfeasibleLocks,
}

#[inline(always)]
fn ibi_bin_center_sec(k: usize) -> f64 {
    // Match vocab.py: np.array([0.625 * (2.0 ** ((k - 24) / 12)) ...], dtype=np.float32)
    ((IBI_BASE_SEC * 2.0_f64.powf((k as f64 - 24.0) / IBI_BINS_PER_OCTAVE)) as f32) as f64
}

#[inline(always)]
fn ibi_sec_to_bin(ibi_sec: f64) -> usize {
    let min_c = ibi_bin_center_sec(0);
    let max_c = ibi_bin_center_sec(NUM_IBI_BINS - 1);
    let val = ibi_sec.clamp(min_c, max_c);
    let idx = (24.0 + IBI_BINS_PER_OCTAVE * (val / IBI_BASE_SEC).log2()).round_ties_even() as isize;
    idx.clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
}

#[inline(always)]
fn frames_to_coarse_bin(d_frames: i32) -> usize {
    let ibi_sec = (d_frames as f64 * FRAME_HOP_SEC).max(0.10);
    ibi_sec_to_bin(ibi_sec)
}

#[inline(always)]
fn huber(x: f64, delta: f64) -> f64 {
    let ax = x.abs();
    if ax <= delta {
        0.5 * ax * ax
    } else {
        delta * (ax - 0.5 * delta)
    }
}

#[inline(always)]
fn encode_state(k: usize, m: usize, phi: usize, ff: usize) -> u16 {
    (((k * NUM_PULSE_GROUPINGS + m) * 8 + phi) * 2 + ff) as u16
}

#[inline(always)]
fn decode_state(st: u16) -> (usize, usize, usize, usize) {
    let v = st as usize;
    let ff = v & 1;
    let v = v >> 1;
    let phi = v & 7;
    let v = v >> 3;
    let m = v % NUM_PULSE_GROUPINGS;
    let k = v / NUM_PULSE_GROUPINGS;
    (k, m, phi, ff)
}

#[derive(Clone, Copy)]
struct DpNode {
    score: f64,
    prev_node_idx: i32,
    state: u16,
}

#[derive(Clone, Copy)]
struct TempEntry {
    state: u16,
    score: f64,
    prev_node_idx: i32,
}

#[derive(Clone, Copy)]
struct BeamItem {
    score: f64,
    prev_idx: i32,
    k: usize,
    m: usize,
    phi: usize,
    next_phi: usize,
    ff: usize,
}

#[derive(Clone, Copy)]
struct DestItem {
    rank: f64,
    cj: usize,
    d: i32,
    ibi_sc: f64,
    ph_term: f64,
    sb_sim_term: f64,
    sb_cmp_term: f64,
    miss_pen: f64,
}

impl Default for DestItem {
    fn default() -> Self {
        Self {
            rank: f64::NEG_INFINITY,
            cj: 0,
            d: 0,
            ibi_sc: 0.0,
            ph_term: 0.0,
            sb_sim_term: 0.0,
            sb_cmp_term: 0.0,
            miss_pen: 0.0,
        }
    }
}

#[inline(always)]
fn dest_better(a: &DestItem, b: &DestItem) -> bool {
    match a.rank.total_cmp(&b.rank) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match a.cj.cmp(&b.cj) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => a.d > b.d,
        },
    }
}

/// Zero-allocation inline top-2 (+ optional mandatory lock) accumulator per tempo bin.
#[derive(Clone, Copy, Default)]
struct Top2Bin {
    count: u8,
    has_mandatory: bool,
    items: [DestItem; 3],
    mandatory: DestItem,
}

impl Top2Bin {
    #[inline(always)]
    fn clear(&mut self) {
        self.count = 0;
        self.has_mandatory = false;
    }

    #[inline(always)]
    fn push(&mut self, item: DestItem, mandatory_ci: usize) {
        match self.count {
            0 => {
                self.items[0] = item;
                self.count = 1;
            }
            1 => {
                if dest_better(&item, &self.items[0]) {
                    self.items[1] = self.items[0];
                    self.items[0] = item;
                } else {
                    self.items[1] = item;
                }
                self.count = 2;
            }
            _ => {
                if dest_better(&item, &self.items[0]) {
                    let evicted = self.items[1];
                    if evicted.cj == mandatory_ci {
                        self.mandatory = evicted;
                        self.has_mandatory = true;
                    }
                    self.items[1] = self.items[0];
                    self.items[0] = item;
                } else if dest_better(&item, &self.items[1]) {
                    let evicted = self.items[1];
                    if evicted.cj == mandatory_ci {
                        self.mandatory = evicted;
                        self.has_mandatory = true;
                    }
                    self.items[1] = item;
                } else if item.cj == mandatory_ci {
                    self.mandatory = item;
                    self.has_mandatory = true;
                }
            }
        }
    }

    #[inline(always)]
    fn finalize(&mut self) -> &[DestItem] {
        if self.has_mandatory && self.count == 2 {
            self.items[2] = self.mandatory;
            self.count = 3;
            self.has_mandatory = false;
        }
        &self.items[..self.count as usize]
    }
}

// Push-only ring buckets + single L1-resident `state_to_idx` dedup table are used in `reconcile_dp_core`.

/// Exact `bpb`-state Viterbi over the decoded beat sequence to find the globally optimal
/// bar-phase alignment across the entire piece (resolving unaccompanied fugue pickups and
/// preventing early bar-phase lock-in while respecting all user downbeat locks and metre boundaries).
fn align_global_bar_phase(
    path_ci: &[usize],
    path_m: &[usize],
    orig_phi: &[usize],
    lo_beat: &[f64],
    lo_db: &[f64],
    cand_is_locked_db: &[bool],
    phase_resync_cost: f64,
) -> Option<(Vec<usize>, f64)> {
    let n_beats = path_ci.len();
    if n_beats < 2 {
        return None;
    }

    const NEG_INF: f64 = -1e18;
    let mut prev_dp = [NEG_INF; 8];
    let mut cur_dp = [NEG_INF; 8];
    let mut bp = vec![[0u8; 8]; n_beats];

    let trans_pen = |m_prev: usize,
                     m_cur: usize,
                     prev_phi: usize,
                     phi: usize,
                     cur_locked_db: bool|
     -> Option<f64> {
        let bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev];
        let expected_phi = (prev_phi + 1) % bpb_prev;
        if m_cur == m_prev {
            if phi == expected_phi {
                Some(0.0)
            } else if phi == 0 && (prev_phi >= 1 || cur_locked_db) {
                if phase_resync_cost < 1e8 {
                    Some(phase_resync_cost)
                } else if cur_locked_db {
                    Some(9.0)
                } else {
                    None
                }
            } else {
                None
            }
        } else if phi == 0 {
            if prev_phi + 1 == bpb_prev {
                Some(0.0)
            } else if prev_phi >= 1 || cur_locked_db {
                Some(phase_resync_cost.min(9.0))
            } else {
                None
            }
        } else {
            None
        }
    };

    // Evaluate original path's phase score under the exact same objective
    let mut orig_sc = {
        let ci0 = path_ci[0];
        let p0 = orig_phi[0];
        if cand_is_locked_db[ci0] && p0 != 0 {
            NEG_INF
        } else if p0 == 0 {
            lo_db[ci0]
        } else {
            lo_beat[ci0]
        }
    };
    if orig_sc > NEG_INF * 0.5 {
        for b in 1..n_beats {
            let ci = path_ci[b];
            let p_cur = orig_phi[b];
            if cand_is_locked_db[ci] && p_cur != 0 {
                orig_sc = NEG_INF;
                break;
            }
            if let Some(pen) = trans_pen(
                path_m[b - 1],
                path_m[b],
                orig_phi[b - 1],
                p_cur,
                cand_is_locked_db[ci],
            ) {
                let ev_sc = if p_cur == 0 { lo_db[ci] } else { lo_beat[ci] };
                orig_sc += ev_sc - pen;
            } else {
                orig_sc = NEG_INF;
                break;
            }
        }
    }

    // Initialize b = 0 across all valid bar phases
    let bpb0 = PULSE_GROUPING_BEATS_PER_BAR[path_m[0]];
    let ci0 = path_ci[0];
    for phi in 0..bpb0 {
        if cand_is_locked_db[ci0] && phi != 0 {
            continue;
        }
        prev_dp[phi] = if phi == 0 { lo_db[ci0] } else { lo_beat[ci0] };
    }

    // Forward exact Viterbi
    for b in 1..n_beats {
        cur_dp.fill(NEG_INF);
        let ci = path_ci[b];
        let m_prev = path_m[b - 1];
        let m_cur = path_m[b];
        let bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev];
        let bpb_cur = PULSE_GROUPING_BEATS_PER_BAR[m_cur];
        let locked = cand_is_locked_db[ci];

        for phi in 0..bpb_cur {
            if locked && phi != 0 {
                continue;
            }
            if m_cur != m_prev && phi != 0 {
                continue;
            }
            let ev_sc = if phi == 0 { lo_db[ci] } else { lo_beat[ci] };
            let mut best_sc = NEG_INF;
            let mut best_prev = 0u8;
            for prev_phi in 0..bpb_prev {
                let ps = prev_dp[prev_phi];
                if ps <= NEG_INF * 0.5 {
                    continue;
                }
                if let Some(pen) = trans_pen(m_prev, m_cur, prev_phi, phi, locked) {
                    let cand = ps + ev_sc - pen;
                    if cand > best_sc {
                        best_sc = cand;
                        best_prev = prev_phi as u8;
                    }
                }
            }
            cur_dp[phi] = best_sc;
            bp[b][phi] = best_prev;
        }
        prev_dp = cur_dp;
    }

    let last_bpb = PULSE_GROUPING_BEATS_PER_BAR[path_m[n_beats - 1]];
    let mut best_end_sc = NEG_INF;
    let mut best_last_phi = 0usize;
    for phi in 0..last_bpb {
        if prev_dp[phi] > best_end_sc {
            best_end_sc = prev_dp[phi];
            best_last_phi = phi;
        }
    }

    if best_end_sc <= NEG_INF * 0.5 || best_end_sc <= orig_sc + 1e-12 {
        return None;
    }

    let mut aligned = vec![0usize; n_beats];
    aligned[n_beats - 1] = best_last_phi;
    for b in (1..n_beats).rev() {
        aligned[b - 1] = bp[b][aligned[b]] as usize;
    }

    let delta = if orig_sc > NEG_INF * 0.5 {
        best_end_sc - orig_sc
    } else {
        0.0
    };
    Some((aligned, delta))
}

/// Core semi-Markov Viterbi DP reconciler over flat slices.
///
/// Shapes:
/// - `event_probs`: `n_frames * 3`
/// - `ibi_probs`: `n_frames * 49`
/// - `subframe`: `n_frames`
/// - `grp_logits`: `n_tok * 10`
/// - `chg_probs`: `n_tok`
/// - `phase_sc`: optional `n_frames * 2` (`[sin(2*pi*phi), cos(2*pi*phi)]`)
/// - `subbeat_probs`: optional `n_frames` (values in `[0, 1]`)
/// - `ibi_prior`: optional `49`
#[inline(always)]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = (pos.floor() as usize).min(sorted.len() - 1);
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Detect flexible / rubato passages purely from Model 1 predictions (`p_ev`, `ibi_probs`)
/// using rolling top-1 IBI dispersion (IQR), local linear tempo trend, normalized IBI entropy,
/// and asymmetric entry/exit hysteresis.
fn compute_local_flex_flags<T: FloatElem>(
    p_ev: &[f64],
    ibi_probs: &[T],
    n_frames: usize,
    cfg: &ReconcilerConfig,
) -> Vec<bool> {
    let mut flags = vec![false; n_frames];
    if n_frames < 8 {
        return flags;
    }

    let mut peaks: Vec<usize> = Vec::with_capacity(n_frames / 10);
    for f in 1..(n_frames - 1) {
        let pv = p_ev[f];
        if pv >= cfg.flex_peak_thresh && pv >= p_ev[f - 1] && pv > p_ev[f + 1] {
            if let Some(&last_f) = peaks.last() {
                if f - last_f < 4 {
                    if pv > p_ev[last_f] {
                        if let Some(last_slot) = peaks.last_mut() {
                            *last_slot = f;
                        }
                    }
                    continue;
                }
            }
            peaks.push(f);
        }
    }
    if peaks.len() < 4 {
        return flags;
    }

    let inv_ln49 = 1.0 / (NUM_IBI_BINS as f64).ln();
    let mut peak_k1 = Vec::with_capacity(peaks.len());
    let mut peak_ent = Vec::with_capacity(peaks.len());
    for &f in &peaks {
        let base = f * NUM_IBI_BINS;
        let mut qs = [0.0_f64; NUM_IBI_BINS];
        let mut sum_q = 0.0_f64;
        let mut best_k = 0usize;
        let mut best_q = -1.0_f64;
        for b in 0..NUM_IBI_BINS {
            let q = ibi_probs[base + b].to_f64().clamp(1e-6, 1.0);
            qs[b] = q;
            sum_q += q;
            if q > best_q {
                best_q = q;
                best_k = b;
            }
        }
        let inv_s = 1.0 / sum_q.max(1e-12);
        let mut h = 0.0_f64;
        for b in 0..NUM_IBI_BINS {
            let p = qs[b] * inv_s;
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        peak_k1.push(best_k as f64);
        peak_ent.push((h * inv_ln49).clamp(0.0, 1.0));
    }

    let mut raw_scores = vec![0.0_f64; peaks.len()];
    let mut win_vals: Vec<f64> = Vec::with_capacity(20);
    let mut half_a: Vec<f64> = Vec::with_capacity(12);
    let mut half_b: Vec<f64> = Vec::with_capacity(12);
    for i in 0..peaks.len() {
        let f_i = peaks[i];
        let mut lo = i;
        while lo > 0 && (i - lo) < 4 && (f_i - peaks[lo - 1] <= 110 || (i - lo) < 2) {
            lo -= 1;
        }
        let mut hi = i;
        while hi + 1 < peaks.len() && (hi - i) < 4 && (peaks[hi + 1] - f_i <= 110 || (hi - i) < 2) {
            hi += 1;
        }
        let w = hi - lo + 1;
        win_vals.clear();
        win_vals.extend_from_slice(&peak_k1[lo..=hi]);
        win_vals.sort_unstable_by(|a, b| a.total_cmp(b));
        let spread_k =
            (quantile_sorted(&win_vals, 0.83) - quantile_sorted(&win_vals, 0.17)).max(0.0);

        let trend_k = if w >= 4 {
            let mid = lo + w / 2;
            half_a.clear();
            half_a.extend_from_slice(&peak_k1[lo..mid]);
            half_a.sort_unstable_by(|a, b| a.total_cmp(b));
            half_b.clear();
            half_b.extend_from_slice(&peak_k1[mid..=hi]);
            half_b.sort_unstable_by(|a, b| a.total_cmp(b));
            (quantile_sorted(&half_b, 0.5) - quantile_sorted(&half_a, 0.5)).abs()
        } else {
            0.0
        };

        let mut sum_ent = 0.0_f64;
        for idx in lo..=hi {
            sum_ent += peak_ent[idx];
        }
        let mean_ent = sum_ent / (w as f64);

        let disp_term = (spread_k - 1.0).max(0.0) / 1.4;
        let trend_term = (trend_k - 1.0).max(0.0) / 1.8;
        let ent_term = (mean_ent - 0.50).max(0.0) / 0.25;
        raw_scores[i] = 0.60 * disp_term + 0.50 * trend_term + 0.30 * ent_term;
    }

    let enter_thresh = cfg.flex_enter_thresh.max(1e-6);
    let exit_thresh = cfg.flex_exit_thresh.min(enter_thresh);
    let mut active = vec![false; peaks.len()];
    let mut in_flex = false;
    let mut consec_hi = 0usize;
    let mut consec_lo = 0usize;
    for i in 0..peaks.len() {
        let s = raw_scores[i];
        if !in_flex {
            if s >= enter_thresh {
                consec_hi += 1;
                if consec_hi >= 2 {
                    in_flex = true;
                    active[i - 1] = true;
                    active[i] = true;
                    consec_lo = 0;
                }
            } else {
                consec_hi = 0;
            }
        } else if s < exit_thresh {
            consec_lo += 1;
            if consec_lo >= 3 {
                in_flex = false;
                consec_hi = 0;
            } else {
                active[i] = true;
            }
        } else {
            consec_lo = 0;
            active[i] = true;
        }
    }

    for i in 0..peaks.len() {
        if !active[i] {
            continue;
        }
        let l_f = if i == 0 {
            0
        } else {
            (peaks[i - 1] + peaks[i]) / 2
        };
        let r_f = if i + 1 >= peaks.len() {
            n_frames
        } else {
            (peaks[i] + peaks[i + 1]) / 2
        };
        for f in l_f..r_f {
            flags[f] = true;
        }
    }
    flags
}

#[allow(clippy::too_many_arguments)]
pub fn reconcile_dp_core<T: FloatElem>(
    event_probs: &[T],
    ibi_probs: &[T],
    subframe: &[T],
    grp_logits: &[T],
    chg_probs: &[T],
    phase_sc: Option<&[T]>,
    subbeat_probs: Option<&[T]>,
    n_frames: usize,
    n_tok: usize,
    locked_db_frames: &[usize],
    locked_db_times: &[f64],
    locked_beat_frames: &[usize],
    locked_beat_times: &[f64],
    grouping_locks: &[(usize, usize, usize)],
    tempo_scale_locks: &[(usize, usize, f64)],
    ibi_prior: Option<&[T]>,
    cfg: &ReconcilerConfig,
) -> Result<ReconcileDpOutput, ReconcileError> {
    if event_probs.len() != n_frames * 3 {
        return Err(ReconcileError::InvalidShape("event_probs shape mismatch"));
    }
    if ibi_probs.len() != n_frames * NUM_IBI_BINS {
        return Err(ReconcileError::InvalidShape("ibi_probs shape mismatch"));
    }
    if subframe.len() != n_frames {
        return Err(ReconcileError::InvalidShape("subframe shape mismatch"));
    }
    if grp_logits.len() != n_tok * NUM_PULSE_GROUPINGS {
        return Err(ReconcileError::InvalidShape("grp_logits shape mismatch"));
    }
    if chg_probs.len() != n_tok {
        return Err(ReconcileError::InvalidShape("chg_probs shape mismatch"));
    }
    if let Some(ph) = phase_sc {
        if ph.len() != n_frames * 2 {
            return Err(ReconcileError::InvalidShape("phase_sc shape mismatch"));
        }
    }
    if let Some(sb) = subbeat_probs {
        if sb.len() != n_frames {
            return Err(ReconcileError::InvalidShape("subbeat_probs shape mismatch"));
        }
    }
    if locked_db_frames.len() != locked_db_times.len() {
        return Err(ReconcileError::InvalidShape("locked_db length mismatch"));
    }
    if locked_beat_frames.len() != locked_beat_times.len() {
        return Err(ReconcileError::InvalidShape("locked_beat length mismatch"));
    }
    if let Some(pr) = ibi_prior {
        if pr.len() != NUM_IBI_BINS {
            return Err(ReconcileError::InvalidShape("ibi_prior length mismatch"));
        }
    }

    if n_frames < 20 || n_tok == 0 {
        return Ok(ReconcileDpOutput {
            beats_sec: Vec::new(),
            downbeat_indices: Vec::new(),
            bar_groupings: Vec::new(),
            beat_confs: Vec::new(),
            dp_score: 0.0,
            num_candidates: 0,
        });
    }

    let tok_stride = (((n_frames as f64) / (n_tok as f64)).round_ties_even() as usize).max(1);
    let block_size = cfg.candidate_block_size.max(1);
    let beam_width = cfg.beam_width.max(1);
    let tb_min = cfg.tempo_band_min_bin.min(NUM_IBI_BINS - 1);
    let tb_max = cfg.tempo_band_max_bin.min(NUM_IBI_BINS - 1);
    if tb_min > tb_max {
        return Err(ReconcileError::InvalidShape(
            "tempo_band_min_bin must be <= tempo_band_max_bin",
        ));
    }
    let has_tempo_band = tb_min > 0 || tb_max < NUM_IBI_BINS - 1;

    // 1. Normalized grouping log-probs at dynamic token rate + mean across piece
    let mut grp_lp = vec![0.0_f64; n_tok * NUM_PULSE_GROUPINGS];
    let mut mean_grp = [0.0_f64; NUM_PULSE_GROUPINGS];
    for tok in 0..n_tok {
        let base = tok * NUM_PULSE_GROUPINGS;
        let mut max_v = f64::NEG_INFINITY;
        for g in 0..NUM_PULSE_GROUPINGS {
            let v = grp_logits[base + g].to_f64();
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum_exp = 0.0_f64;
        for g in 0..NUM_PULSE_GROUPINGS {
            let e = (grp_logits[base + g].to_f64() - max_v).exp();
            grp_lp[base + g] = e;
            sum_exp += e;
        }
        let log_sum = sum_exp.ln();
        for g in 0..NUM_PULSE_GROUPINGS {
            let lp = (grp_logits[base + g].to_f64() - max_v) - log_sum;
            grp_lp[base + g] = lp;
            mean_grp[g] += lp;
        }
    }
    let inv_n_tok = 1.0 / (n_tok as f64);
    for m in &mut mean_grp {
        *m *= inv_n_tok;
    }

    // Soft piece-level grouping prior (smooths transient local noise without hard single-metre lock-in)
    if grouping_locks.is_empty() {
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

    // Keep all 7 core repertoire groupings active + any extra user-locked groupings
    let mut active_groupings: Vec<usize> = DP_GROUPINGS.to_vec();
    for &(_, _, lg) in grouping_locks {
        if lg < NUM_PULSE_GROUPINGS && !active_groupings.contains(&lg) {
            active_groupings.push(lg);
        }
    }

    // 2. IBI prior log term
    let mut prior_log = [0.0_f64; NUM_IBI_BINS];
    if let Some(pr) = ibi_prior {
        let mut pr_clamped = [0.0_f64; NUM_IBI_BINS];
        let mut sum_pr = 0.0_f64;
        for k in 0..NUM_IBI_BINS {
            let v = pr[k].to_f64().clamp(1e-5, 1.0);
            pr_clamped[k] = v;
            sum_pr += v;
        }
        for k in 0..NUM_IBI_BINS {
            prior_log[k] = (pr_clamped[k] / sum_pr).ln();
        }
    } else {
        let uniform_log = -(NUM_IBI_BINS as f64).ln();
        prior_log.fill(uniform_log);
    }

    // 3. Parse user frame locks & compute p_ev for candidate thinning
    let mut is_locked_db = vec![false; n_frames];
    let mut is_locked_beat = vec![false; n_frames];
    let mut locked_time = vec![0.0_f64; n_frames];
    let mut chosen = vec![false; n_frames];
    let mut num_chosen = 0usize;

    for (&f, &t) in locked_beat_frames.iter().zip(locked_beat_times.iter()) {
        if f < n_frames {
            is_locked_beat[f] = true;
            locked_time[f] = t;
            if !chosen[f] {
                chosen[f] = true;
                num_chosen += 1;
            }
        }
    }
    for (&f, &t) in locked_db_frames.iter().zip(locked_db_times.iter()) {
        if f < n_frames {
            is_locked_db[f] = true;
            locked_time[f] = t;
            if !chosen[f] {
                chosen[f] = true;
                num_chosen += 1;
            }
        }
    }
    let num_locked_unique = num_chosen;

    let mut p_ev = vec![0.0_f64; n_frames];
    for f in 0..n_frames {
        let base = f * 3;
        let p1 = event_probs[base + 1].to_f64().clamp(1e-6, 1.0);
        let p2 = event_probs[base + 2].to_f64().clamp(1e-6, 1.0);
        p_ev[f] = p1 + p2;
    }

    // Candidate thinning proportional to duration (default <= 2,500 per 5 min with 80 ms blocks)
    let dur_min = ((n_frames as f64 * FRAME_HOP_SEC) / 60.0).max(0.5);
    let max_cands = ((cfg.max_candidates_per_5min as f64) * (dur_min / 5.0))
        .round_ties_even()
        .max(300.0) as usize;

    // 3a. Top event frame in every `block_size` (default 4 = 80 ms) block
    for start in (0..n_frames).step_by(block_size) {
        let end = (start + block_size).min(n_frames);
        let mut best_f = start;
        let mut best_v = p_ev[start];
        for f in (start + 1)..end {
            if p_ev[f] > best_v {
                best_v = p_ev[f];
                best_f = f;
            }
        }
        if !chosen[best_f] {
            chosen[best_f] = true;
            num_chosen += 1;
        }
    }

    // 3b. Fill remaining budget with local maxima ranked by p_ev
    if num_chosen < max_cands && n_frames >= 3 {
        let mut peaks: Vec<(f64, usize)> = Vec::with_capacity(n_frames / 4);
        for t in 1..(n_frames - 1) {
            if chosen[t] {
                continue;
            }
            let v = p_ev[t];
            if v >= p_ev[t - 1] && v >= p_ev[t + 1] && v > 0.02 {
                peaks.push((v, t));
            }
        }
        peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, t) in &peaks {
            if num_chosen >= max_cands {
                break;
            }
            chosen[t] = true;
            num_chosen += 1;
        }
    }

    // 3c. Trim non-locked candidates if piece exceeds budget, protecting 320 ms coarse bridges
    //     whenever budget allows so silent spans never disconnect the DP graph.
    if num_chosen > max_cands {
        let mut protected = vec![false; n_frames];
        let mut num_protected = 0usize;
        for f in 0..n_frames {
            if is_locked_db[f] || is_locked_beat[f] {
                protected[f] = true;
                num_protected += 1;
            }
        }
        let num_coarse_blocks = (n_frames + COARSE_BRIDGE_BLOCK - 1) / COARSE_BRIDGE_BLOCK;
        if num_protected + num_coarse_blocks <= max_cands {
            for start in (0..n_frames).step_by(COARSE_BRIDGE_BLOCK) {
                let end = (start + COARSE_BRIDGE_BLOCK).min(n_frames);
                let mut best_f = start;
                let mut best_v = -1.0_f64;
                for f in start..end {
                    if chosen[f] && p_ev[f] > best_v {
                        best_v = p_ev[f];
                        best_f = f;
                    }
                }
                if best_v >= 0.0 && !protected[best_f] {
                    protected[best_f] = true;
                    num_protected += 1;
                }
            }
        }
        let mut unlocked: Vec<(f64, usize)> = Vec::with_capacity(num_chosen);
        for f in 0..n_frames {
            if chosen[f] && !protected[f] {
                unlocked.push((p_ev[f], f));
                chosen[f] = false;
            }
        }
        unlocked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let keep_n = max_cands.saturating_sub(num_protected.max(num_locked_unique));
        for &(_, f) in unlocked.iter().take(keep_n) {
            chosen[f] = true;
        }
    }

    // Gather sorted candidate frames & exact timestamps
    let mut cand_frames: Vec<usize> = Vec::with_capacity(max_cands.min(n_frames));
    let mut cand_times: Vec<f64> = Vec::with_capacity(max_cands.min(n_frames));
    for f in 0..n_frames {
        if chosen[f] {
            cand_frames.push(f);
            if is_locked_db[f] || is_locked_beat[f] {
                cand_times.push(locked_time[f]);
            } else {
                cand_times.push((f as f64 + subframe[f].to_f64()) * FRAME_HOP_SEC);
            }
        }
    }

    let num_c = cand_frames.len();
    if num_c < 2 {
        return Ok(ReconcileDpOutput {
            beats_sec: Vec::new(),
            downbeat_indices: Vec::new(),
            bar_groupings: Vec::new(),
            beat_confs: Vec::new(),
            dp_score: 0.0,
            num_candidates: num_c,
        });
    }

    // 4. Precompute candidate-indexed log-odds, scaled IBI ratios, token indices, and lock flags
    let mut lo_beat = Vec::with_capacity(num_c);
    let mut lo_db = Vec::with_capacity(num_c);
    let mut cand_ev_max = Vec::with_capacity(num_c);
    let mut cand_p_ev = Vec::with_capacity(num_c);
    let mut cand_tok = Vec::with_capacity(num_c);
    let mut cand_chg_pen_base = Vec::with_capacity(num_c);
    let mut weighted_ibi = vec![0.0_f64; num_c * NUM_IBI_BINS];
    let mut cand_is_locked_db = Vec::with_capacity(num_c);
    let mut cand_is_locked_beat = Vec::with_capacity(num_c);
    let mut locked_cand_positions: Vec<usize> = Vec::new();
    let mut cand_locked_grp: Vec<Option<usize>> = Vec::with_capacity(num_c);
    let mut cand_tempo_scale: Vec<f64> = Vec::with_capacity(num_c);

    for (ci, &f) in cand_frames.iter().enumerate() {
        let ev_base = f * 3;
        let log_p0 = event_probs[ev_base].to_f64().clamp(1e-6, 1.0).ln();
        let log_p1 = event_probs[ev_base + 1].to_f64().clamp(1e-6, 1.0).ln();
        let log_p2 = event_probs[ev_base + 2].to_f64().clamp(1e-6, 1.0).ln();
        let lb = (log_p1 - log_p0) * cfg.event_logodds_scale;
        let ld = (log_p2 - log_p0) * cfg.event_logodds_scale + cfg.downbeat_bonus;
        lo_beat.push(lb);
        lo_db.push(ld);
        cand_ev_max.push(lb.max(ld));
        cand_p_ev.push(p_ev[f]);

        let tok_t = (n_tok - 1).min(f / tok_stride);
        cand_tok.push(tok_t);
        let chg_p = chg_probs[tok_t].to_f64().clamp(1e-5, 1.0 - 1e-5);
        cand_chg_pen_base.push(cfg.metre_change_cost * (1.0 - 0.20 * chg_p));

        let ibi_src = f * NUM_IBI_BINS;
        let ibi_dst = ci * NUM_IBI_BINS;
        for k in 0..NUM_IBI_BINS {
            weighted_ibi[ibi_dst + k] = cfg.ibi_weight
                * (ibi_probs[ibi_src + k].to_f64().clamp(1e-6, 1.0).ln() - prior_log[k]);
        }

        let db = is_locked_db[f];
        let bt = is_locked_beat[f];
        cand_is_locked_db.push(db);
        cand_is_locked_beat.push(bt);
        if db || bt {
            locked_cand_positions.push(ci);
        }

        let mut g_override = None;
        for &(lo_f, hi_f, g_id) in grouping_locks {
            if lo_f <= f && f < hi_f {
                g_override = Some(g_id);
                break;
            }
        }
        cand_locked_grp.push(g_override);

        let mut t_sc = 1.0_f64;
        for &(lo_f, hi_f, sc) in tempo_scale_locks {
            if lo_f <= f && f < hi_f {
                t_sc = sc;
                break;
            }
        }
        cand_tempo_scale.push(t_sc);
    }

    let max_delta = cfg.max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1);
    let use_subbeat = subbeat_probs.is_some() && cfg.subbeat_weight > 0.0;

    // Precompute Huber smoothness penalty table for delta in 0..NUM_IBI_BINS
    let mut smooth_lut = [0.0_f64; NUM_IBI_BINS];
    for dk in 0..NUM_IBI_BINS {
        smooth_lut[dk] = cfg.huber_weight * huber(dk as f64, cfg.huber_delta_bins);
    }

    // Precompute per-candidate sub-beat endpoint penalty & confidence-gated rubato extra scale
    let mut cand_sb_end_pen = vec![0.0_f64; num_c];
    if let Some(sb) = subbeat_probs {
        if cfg.subbeat_weight > 0.0 {
            for (ci, &f) in cand_frames.iter().enumerate() {
                let sb_v = sb[f].to_f64().clamp(0.0, 1.0);
                let p_b = cand_p_ev[ci].clamp(0.0, 1.0);
                cand_sb_end_pen[ci] = 0.5 * cfg.subbeat_weight * (sb_v - p_b).max(0.0);
            }
        }
    }
    let mut cand_rubato_scale = vec![0.0_f64; num_c];
    if cfg.rubato_extra_cost > 0.0 && max_delta > 3 {
        for ci in 0..num_c {
            let p_b = cand_p_ev[ci].clamp(0.0, 1.0);
            cand_rubato_scale[ci] = cfg.rubato_extra_cost * (1.0 - p_b);
        }
    }

    // Precompute O(1)-query prefix sum of clear interior beat peaks (`p_ev > 0.5`) for missed-beat penalty
    let use_missed_beat = cfg.missed_beat_weight > 0.0;
    let mut cs_miss = if use_missed_beat {
        vec![0.0_f64; n_frames + 1]
    } else {
        Vec::new()
    };
    if use_missed_beat {
        let mut acc = 0.0_f64;
        for f in 0..n_frames {
            let mut v = 0.0_f64;
            if f >= 1 && f + 1 < n_frames && p_ev[f] >= p_ev[f - 1] && p_ev[f] > p_ev[f + 1] && p_ev[f] > 0.50 {
                let sb_v = subbeat_probs
                    .map(|sb| sb[f].to_f64().clamp(0.0, 1.0))
                    .unwrap_or(0.0);
                let p_eff = (p_ev[f] - 0.5 * sb_v).clamp(0.0, 0.98);
                if p_eff > 0.50 {
                    v = -(1.0 - p_eff).ln() - std::f64::consts::LN_2;
                }
            }
            acc += v;
            cs_miss[f + 1] = acc;
        }
    }
    let anchor_max_drift = cfg.anchor_max_drift_bins.min(max_delta);
    let anchor_barline_drift = cfg.anchor_barline_drift_bins.min(max_delta).max(anchor_max_drift);

    // Precompute v0.7.0 optional gated intervention states (all O(N) / disabled cleanly when false)
    let flex_max_delta = if cfg.enable_local_rubato_gate {
        cfg.flex_max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1)
    } else {
        max_delta
    };
    let union_max_delta = max_delta.max(flex_max_delta);
    let mut flex_smooth_lut = [0.0_f64; NUM_IBI_BINS];
    if cfg.enable_local_rubato_gate {
        for dk in 0..NUM_IBI_BINS {
            flex_smooth_lut[dk] = cfg.flex_huber_weight * huber(dk as f64, cfg.huber_delta_bins);
        }
    }
    let flex_cand_rubato_scale =
        if cfg.enable_local_rubato_gate && cfg.flex_rubato_extra_cost > 0.0 && flex_max_delta > 3 {
            let mut v = vec![0.0_f64; num_c];
            for ci in 0..num_c {
                let p_b = cand_p_ev[ci].clamp(0.0, 1.0);
                v[ci] = cfg.flex_rubato_extra_cost * (1.0 - p_b);
            }
            v
        } else {
            Vec::new()
        };
    let mut cand_is_flex = Vec::new();
    let mut cand_any_flex_reach = Vec::new();
    if cfg.enable_local_rubato_gate {
        let flex_flags = compute_local_flex_flags(&p_ev, ibi_probs, n_frames, cfg);
        cand_is_flex = cand_frames.iter().map(|&f| flex_flags[f]).collect();
        cand_any_flex_reach = vec![false; num_c];
        let mut next_flex_f = usize::MAX;
        for ci in (0..num_c).rev() {
            if cand_is_flex[ci] {
                next_flex_f = cand_frames[ci];
                cand_any_flex_reach[ci] = true;
            } else if next_flex_f != usize::MAX
                && (next_flex_f - cand_frames[ci]) <= (MAX_IBI_FRAMES as usize)
            {
                cand_any_flex_reach[ci] = true;
            }
        }
    }

    let mut cs_ferm_high_peak = Vec::new();
    let mut cs_ferm_active = Vec::new();
    if cfg.enable_fermata_gate {
        cs_ferm_high_peak = vec![0usize; n_frames + 1];
        cs_ferm_active = vec![0usize; n_frames + 1];
        let mut h_acc = 0usize;
        let mut a_acc = 0usize;
        for f in 0..n_frames {
            if p_ev[f] >= cfg.fermata_max_interior_peak {
                h_acc += 1;
            }
            if p_ev[f] >= 0.25 {
                a_acc += 1;
            }
            cs_ferm_high_peak[f + 1] = h_acc;
            cs_ferm_active[f + 1] = a_acc;
        }
    }
    let fermata_pre_ok = |f_s: usize, f_t: usize, cj: usize| -> bool {
        if !cfg.enable_fermata_gate {
            return true;
        }
        if cand_is_locked_db[cj] || cand_is_locked_beat[cj] {
            return true;
        }
        if cand_ev_max[cj] < cfg.fermata_min_dest_ev_lo {
            return false;
        }
        let d = f_t.saturating_sub(f_s);
        let margin = 4usize.min(d / 4);
        let lo = f_s + margin;
        let hi = f_t.saturating_sub(margin);
        if hi >= lo {
            if cs_ferm_high_peak[hi + 1] > cs_ferm_high_peak[lo] {
                return false;
            }
            let n_int = (hi - lo + 1) as f64;
            let active_cnt = (cs_ferm_active[hi + 1] - cs_ferm_active[lo]) as f64;
            if (active_cnt / n_int) > cfg.fermata_max_interior_density {
                return false;
            }
        }
        true
    };
    let fermata_dest_ibi_ok = |cj: usize, k_f_st: usize| -> bool {
        if !cfg.enable_fermata_gate {
            return true;
        }
        if cand_is_locked_db[cj] || cand_is_locked_beat[cj] {
            return true;
        }
        let f_t = cand_frames[cj];
        let t_scale_t = cand_tempo_scale[cj];
        let k_center = if (t_scale_t - 1.0).abs() > 1e-12 && t_scale_t > 0.0 {
            let sh = (IBI_BINS_PER_OCTAVE * t_scale_t.log2()).round_ties_even() as isize;
            (k_f_st as isize + sh).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
        } else {
            k_f_st
        };
        let lo_b = k_center.saturating_sub(3);
        let hi_b = (k_center + 3).min(NUM_IBI_BINS - 1);
        let base = f_t * NUM_IBI_BINS;
        let mut mass = 0.0_f64;
        for b in lo_b..=hi_b {
            mass += ibi_probs[base + b].to_f64().clamp(1e-6, 1.0);
        }
        mass >= cfg.fermata_min_dest_ibi_mass
    };

    let mut cs_ev_excess = Vec::new();
    if cfg.enable_tail_stop {
        cs_ev_excess = vec![0.0_f64; n_frames + 1];
        let mut ex_acc = 0.0_f64;
        for f in 0..n_frames {
            ex_acc += (p_ev[f] - 0.35).max(0.0);
            cs_ev_excess[f + 1] = ex_acc;
        }
    }

    // 5. Nominal opening tempo bins from first 30 s IBI mass (respecting tempo-band constraints)
    let init_window = n_frames.min((30.0 * FRAME_RATE_HZ) as usize);
    let mut init_ibi = [0.0_f64; NUM_IBI_BINS];
    for f in 0..init_window {
        let base = f * NUM_IBI_BINS;
        for b in 0..NUM_IBI_BINS {
            init_ibi[b] += ibi_probs[base + b].to_f64().clamp(1e-6, 1.0);
        }
    }
    let inv_init = 1.0 / (init_window as f64);
    for v in &mut init_ibi {
        *v *= inv_init;
    }

    let (seed_k_lo, seed_k_hi) = if has_tempo_band {
        (tb_min, tb_max)
    } else {
        (0, NUM_IBI_BINS - 1)
    };
    let t_sc0 = cand_tempo_scale[0];
    let seed_ibi_shift: isize = if (t_sc0 - 1.0).abs() > 1e-12 && t_sc0 > 0.0 {
        (IBI_BINS_PER_OCTAVE * t_sc0.log2()).round_ties_even() as isize
    } else {
        0
    };
    let init_ibi_phys = |b: usize| -> f64 {
        let k_ibi = (b as isize + seed_ibi_shift).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize;
        init_ibi[k_ibi]
    };

    let mut bin_order: Vec<usize> = (seed_k_lo..=seed_k_hi).collect();
    bin_order.sort_by(|&a, &b| init_ibi_phys(a).total_cmp(&init_ibi_phys(b)).then_with(|| a.cmp(&b)));
    let take_start = bin_order.len().saturating_sub(8);
    let mut seed_bins: Vec<usize> = bin_order[take_start..]
        .iter()
        .copied()
        .filter(|&b| {
            let frames = (ibi_bin_center_sec(b) * FRAME_RATE_HZ).round_ties_even() as i32;
            (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&frames)
        })
        .collect();
    seed_bins.sort_unstable();
    seed_bins.dedup();
    if seed_bins.is_empty() {
        if has_tempo_band {
            let mid = (seed_k_lo + seed_k_hi) / 2;
            seed_bins = vec![seed_k_lo, mid, seed_k_hi];
            seed_bins.sort_unstable();
            seed_bins.dedup();
        } else {
            seed_bins = vec![18, 24, 30];
        }
    }

    // Precompute coarse bin LUT for d in [0..=MAX_IBI_FRAMES]
    let mut coarse_bin_lut = [0usize; (MAX_IBI_FRAMES as usize) + 1];
    for d in 0..=(MAX_IBI_FRAMES as usize) {
        coarse_bin_lut[d] = frames_to_coarse_bin(d as i32);
    }
    let mut bin_centers_frames = [0.0_f64; NUM_IBI_BINS];
    for k in 0..NUM_IBI_BINS {
        bin_centers_frames[k] = ibi_bin_center_sec(k) * FRAME_RATE_HZ;
    }

    // 6. Initialize push-only ring buckets, single L1-resident dedup table, & flat DP arena
    let mut ring: Vec<Vec<TempEntry>> = (0..RING_SIZE).map(|_| Vec::with_capacity(128)).collect();
    let mut state_to_idx = vec![u16::MAX; MAX_STATE_ID];
    let mut dedup: Vec<TempEntry> = Vec::with_capacity(256);
    let mut dp_nodes: Vec<DpNode> = Vec::with_capacity(num_c * beam_width.min(36));
    let mut cand_node_ranges: Vec<(usize, usize)> = vec![(0, 0); num_c];

    let first_lock_ci = locked_cand_positions.first().copied().unwrap_or(num_c);
    let seed_end_frame = (5.0 * FRAME_RATE_HZ) as usize; // 250 (< RING_SIZE=256)

    let seed_candidate = |ci: usize, slot: &mut Vec<TempEntry>| {
        let f = cand_frames[ci];
        let tok_base = cand_tok[ci] * NUM_PULSE_GROUPINGS;
        let mut single_grp = [0usize; 1];
        let allowed_g: &[usize] = if let Some(g_id) = cand_locked_grp[ci] {
            single_grp[0] = g_id;
            &single_grp
        } else {
            &active_groupings
        };
        let t_sci = cand_tempo_scale[ci];
        let seed_rebase: isize = if (t_sci - t_sc0).abs() > 1e-6 && t_sc0 > 0.0 && t_sci > 0.0 {
            (IBI_BINS_PER_OCTAVE * (t_sc0 / t_sci).log2()).round_ties_even() as isize
        } else {
            0
        };
        let time_pen = 0.02 * (f as f64 / FRAME_RATE_HZ);
        for &m in allowed_g {
            if m >= NUM_PULSE_GROUPINGS {
                continue;
            }
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[m];
            let g_score = cfg.grouping_weight * grp_lp[tok_base + m];
            for phi in 0..bpb {
                if cand_is_locked_db[ci] && phi != 0 {
                    continue;
                }
                let ev_sc = if phi == 0 { lo_db[ci] } else { lo_beat[ci] };
                let base_sc = ev_sc + g_score - time_pen - cand_sb_end_pen[ci];
                for &k_raw in &seed_bins {
                    let k = if seed_rebase == 0 {
                        k_raw
                    } else {
                        (k_raw as isize + seed_rebase).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
                    };
                    let st = encode_state(k, m, phi, 0);
                    slot.push(TempEntry {
                        state: st,
                        score: base_sc,
                        prev_node_idx: -1,
                    });
                }
            }
        }
    };

    // Seed early candidates (all have f <= 250, hence ci <= 250 < RING_SIZE=256)
    for ci in 0..num_c {
        if ci > first_lock_ci {
            break;
        }
        let f = cand_frames[ci];
        if f > seed_end_frame {
            continue;
        }
        seed_candidate(ci, &mut ring[ci & RING_MASK]);
    }

    // Reusable zero-allocation scratch buffers
    let mut dest_bins: [Top2Bin; NUM_IBI_BINS] = [Top2Bin::default(); NUM_IBI_BINS];
    let mut fermata_bin = Top2Bin::default();
    let mut beam_items: Vec<BeamItem> = Vec::with_capacity(beam_width);
    let mut kept_flags: Vec<bool> = Vec::with_capacity(256);
    let mut ranked: Vec<(f64, u16, usize)> = Vec::with_capacity(256);
    let mut kept_list: Vec<(u16, usize)> = Vec::with_capacity(beam_width);
    let mut band_order: Vec<(f64, u16, usize)> = Vec::with_capacity(NUM_TEMPO_BANDS);
    let mut grp_order: Vec<(f64, u16, usize, usize)> = Vec::with_capacity(NUM_PULSE_GROUPINGS);
    let mut phi_order: Vec<(f64, u16, usize)> = Vec::with_capacity(16);

    const ALL_49_MASK: u64 = (1u64 << NUM_IBI_BINS) - 1;
    let mut ferm_range_masks = [0u64; NUM_IBI_BINS];
    for k in 0..NUM_IBI_BINS {
        let lo = NUM_IBI_BINS.min(k + 4);
        let hi = NUM_IBI_BINS.min(k + 18);
        if lo < hi {
            ferm_range_masks[k] = (((1u64 << (hi - lo)) - 1) << lo) & ALL_49_MASK;
        }
    }

    let has_grp_locks = !grouping_locks.is_empty();
    let use_phase = phase_sc.is_some() && cfg.phase_weight > 0.0;
    let resync_enabled = cfg.phase_resync_cost < 1e8;

    // 7. Forward semi-Markov DP over candidate frames
    let mut lock_ptr = 0usize;
    for ci in 0..num_c {
        if lock_ptr < locked_cand_positions.len() && locked_cand_positions[lock_ptr] < ci {
            lock_ptr += 1;
        }
        let next_mandatory_ci = if lock_ptr < locked_cand_positions.len()
            && locked_cand_positions[lock_ptr] == ci
        {
            if lock_ptr + 1 < locked_cand_positions.len() {
                locked_cand_positions[lock_ptr + 1]
            } else {
                num_c
            }
        } else if lock_ptr < locked_cand_positions.len() && locked_cand_positions[lock_ptr] > ci {
            locked_cand_positions[lock_ptr]
        } else {
            num_c
        };

        if ci == first_lock_ci && cand_frames[ci] > seed_end_frame {
            seed_candidate(ci, &mut ring[ci & RING_MASK]);
        }

        // Deduplicate incoming pushes into `dedup` via L1-resident `state_to_idx` (zero hash probing!)
        let slot_idx = ci & RING_MASK;
        dedup.clear();
        {
            let raw = &mut ring[slot_idx];
            for &e in raw.iter() {
                let st = e.state as usize;
                let idx = state_to_idx[st];
                if idx == u16::MAX {
                    state_to_idx[st] = dedup.len() as u16;
                    dedup.push(e);
                } else {
                    let dst = &mut dedup[idx as usize];
                    if e.score > dst.score {
                        dst.score = e.score;
                        dst.prev_node_idx = e.prev_node_idx;
                    }
                }
            }
            raw.clear();
        }
        for e in &dedup {
            state_to_idx[e.state as usize] = u16::MAX;
        }

        // Prune dp[ci] preserving (tempo_band, grouping, bar-phase phi for top-2 groupings)
        let node_start = dp_nodes.len();
        if !dedup.is_empty() {
            let entries = &dedup;
            if entries.len() <= beam_width {
                ranked.clear();
                for (idx, e) in entries.iter().enumerate() {
                    ranked.push((e.score, e.state, idx));
                }
                ranked.sort_unstable_by(|a, b| a.1.cmp(&b.1));
                for &(_, _, idx) in &ranked {
                    let e = entries[idx];
                    dp_nodes.push(DpNode {
                        score: e.score,
                        prev_node_idx: e.prev_node_idx,
                        state: e.state,
                    });
                }
            } else {
                let mut band_best_sc = [f64::NEG_INFINITY; NUM_TEMPO_BANDS];
                let mut band_best_st = [u16::MAX; NUM_TEMPO_BANDS];
                let mut band_best_idx = [usize::MAX; NUM_TEMPO_BANDS];
                let mut grp_best_sc = [f64::NEG_INFINITY; NUM_PULSE_GROUPINGS];
                let mut grp_best_st = [u16::MAX; NUM_PULSE_GROUPINGS];
                let mut grp_best_idx = [usize::MAX; NUM_PULSE_GROUPINGS];
                let mut gp_best_sc = [f64::NEG_INFINITY; NUM_PULSE_GROUPINGS * 8];
                let mut gp_best_st = [u16::MAX; NUM_PULSE_GROUPINGS * 8];
                let mut gp_best_idx = [usize::MAX; NUM_PULSE_GROUPINGS * 8];

                for (idx, e) in entries.iter().enumerate() {
                    let (k, m, phi, _) = decode_state(e.state);
                    let band = k / 6;
                    if band_best_idx[band] == usize::MAX
                        || e.score > band_best_sc[band]
                        || (e.score == band_best_sc[band] && e.state < band_best_st[band])
                    {
                        band_best_sc[band] = e.score;
                        band_best_st[band] = e.state;
                        band_best_idx[band] = idx;
                    }
                    if m < NUM_PULSE_GROUPINGS {
                        if grp_best_idx[m] == usize::MAX
                            || e.score > grp_best_sc[m]
                            || (e.score == grp_best_sc[m] && e.state < grp_best_st[m])
                        {
                            grp_best_sc[m] = e.score;
                            grp_best_st[m] = e.state;
                            grp_best_idx[m] = idx;
                        }
                        let gp_slot = m * 8 + (phi & 7);
                        if gp_best_idx[gp_slot] == usize::MAX
                            || e.score > gp_best_sc[gp_slot]
                            || (e.score == gp_best_sc[gp_slot] && e.state < gp_best_st[gp_slot])
                        {
                            gp_best_sc[gp_slot] = e.score;
                            gp_best_st[gp_slot] = e.state;
                            gp_best_idx[gp_slot] = idx;
                        }
                    }
                }

                kept_flags.clear();
                kept_flags.resize(entries.len(), false);
                kept_list.clear();
                let mut kept_cnt = 0usize;

                // Pass 1: best per tempo band
                band_order.clear();
                for b in 0..NUM_TEMPO_BANDS {
                    if band_best_idx[b] != usize::MAX {
                        band_order.push((band_best_sc[b], band_best_st[b], band_best_idx[b]));
                    }
                }
                band_order
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, st, idx) in &band_order {
                    if kept_cnt >= beam_width {
                        break;
                    }
                    if !kept_flags[idx] {
                        kept_flags[idx] = true;
                        kept_list.push((st, idx));
                        kept_cnt += 1;
                    }
                }

                // Pass 2: best per grouping
                grp_order.clear();
                for g in 0..NUM_PULSE_GROUPINGS {
                    if grp_best_idx[g] != usize::MAX {
                        grp_order.push((grp_best_sc[g], grp_best_st[g], grp_best_idx[g], g));
                    }
                }
                grp_order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, st, idx, _) in &grp_order {
                    if kept_cnt >= beam_width {
                        break;
                    }
                    if !kept_flags[idx] {
                        kept_flags[idx] = true;
                        kept_list.push((st, idx));
                        kept_cnt += 1;
                    }
                }

                // Pass 3: reserve all bar phases `phi` for top-2 leading groupings
                if kept_cnt < beam_width {
                    phi_order.clear();
                    let n_lead = grp_order.len().min(2);
                    for &(_, _, _, g) in &grp_order[..n_lead] {
                        let bpb = PULSE_GROUPING_BEATS_PER_BAR[g];
                        for phi in 0..bpb {
                            let gp_slot = g * 8 + phi;
                            let idx = gp_best_idx[gp_slot];
                            if idx != usize::MAX && !kept_flags[idx] {
                                phi_order.push((gp_best_sc[gp_slot], gp_best_st[gp_slot], idx));
                            }
                        }
                    }
                    phi_order
                        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, st, idx) in &phi_order {
                        if kept_cnt >= beam_width {
                            break;
                        }
                        if !kept_flags[idx] {
                            kept_flags[idx] = true;
                            kept_list.push((st, idx));
                            kept_cnt += 1;
                        }
                    }
                }

                // Pass 4: fill remaining slots by global rank (O(N) selection, bit-exact!)
                if kept_cnt < beam_width {
                    ranked.clear();
                    for (idx, e) in entries.iter().enumerate() {
                        if !kept_flags[idx] {
                            ranked.push((e.score, e.state, idx));
                        }
                    }
                    let need = beam_width - kept_cnt;
                    if ranked.len() > need {
                        ranked.select_nth_unstable_by(need, |a, b| {
                            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                        });
                    }
                    for &(_, st, idx) in ranked.iter().take(need) {
                        kept_list.push((st, idx));
                    }
                }
                kept_list.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                for &(_, idx) in &kept_list {
                    let e = entries[idx];
                    dp_nodes.push(DpNode {
                        score: e.score,
                        prev_node_idx: e.prev_node_idx,
                        state: e.state,
                    });
                }
            }
        }
        let node_end = dp_nodes.len();
        cand_node_ranges[ci] = (node_start, node_end);
        if node_start == node_end {
            continue;
        }

        // Decode surviving beam once + compute exact reachable kp bitmasks
        beam_items.clear();
        let mut k_mask: u64 = 0;
        let mut ferm_kp_mask: u64 = 0;
        let mut any_non_fermata = false;
        for node_idx in node_start..node_end {
            let node = dp_nodes[node_idx];
            let (k, m, phi, ff) = decode_state(node.state);
            k_mask |= 1u64 << k;
            if ff == 0 {
                any_non_fermata = true;
                ferm_kp_mask |= ferm_range_masks[k];
            }
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[m];
            beam_items.push(BeamItem {
                score: node.score,
                prev_idx: node_idx as i32,
                k,
                m,
                phi,
                next_phi: (phi + 1) % bpb,
                ff,
            });
        }

        let use_step_flex = cfg.enable_local_rubato_gate && cand_any_flex_reach[ci];
        let step_max_delta = if use_step_flex {
            union_max_delta
        } else {
            max_delta
        };

        let mut norm_kp_mask = k_mask;
        for shift in 1..=step_max_delta {
            norm_kp_mask |= (k_mask << shift) | (k_mask >> shift);
        }
        norm_kp_mask &= ALL_49_MASK;
        let gather_kp_mask = norm_kp_mask | ferm_kp_mask;

        let f_s = cand_frames[ci];
        let t_scale = cand_tempo_scale[ci];
        let is_unit_scale = (t_scale - 1.0).abs() < 1e-12;

        let max_cj = (num_c - 1).min(next_mandatory_ci);
        let mandatory_in_range = if next_mandatory_ci <= max_cj {
            next_mandatory_ci
        } else {
            usize::MAX
        };

        // Pre-gather top-2 candidate destinations per reachable bin (zero heap allocs, zero sorts!)
        let mut touched_mask: u64 = 0;
        fermata_bin.clear();

        let cos_u = if let Some(ph) = phase_sc {
            ph[f_s * 2 + 1].to_f64()
        } else {
            0.0
        };

        let mut cj = ci + 1;
        while cj <= max_cj {
            let f_t = cand_frames[cj];
            let d = (f_t - f_s) as i32;
            if d > MAX_FERMATA_FRAMES {
                break;
            }
            if d >= MIN_IBI_FRAMES {
                let edge_scale = if is_unit_scale { t_scale } else { t_scale };
                let suppress_miss = !is_unit_scale && edge_scale < 0.75;
                let miss_pen = if use_missed_beat && !suppress_miss {
                    let margin = 3usize.min((d as usize) / 3);
                    let lo = f_s + margin;
                    let hi = f_t.saturating_sub(margin);
                    if hi >= lo {
                        cfg.missed_beat_weight * (cs_miss[hi + 1] - cs_miss[lo])
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if d <= MAX_IBI_FRAMES {
                    let raw_bin = coarse_bin_lut[d as usize];
                    if has_tempo_band && (raw_bin < tb_min || raw_bin > tb_max) {
                        cj += 1;
                        continue;
                    }
                    // Physical tempo bin `kp = raw_bin` keeps state continuous across local tempo_scale locks;
                    // look up Model 1 IBI emission at scaled bin `kp_ibi`.
                    let kp = raw_bin;
                    let kp_ibi = if is_unit_scale {
                        raw_bin
                    } else {
                        let d_scaled = (d as f64 * t_scale).round_ties_even() as i32;
                        frames_to_coarse_bin(d_scaled)
                    };
                    if ((gather_kp_mask >> kp) & 1) != 0 {
                        let dur_scale = if cfg.duration_normalize {
                            (d as f64) * FRAME_HOP_SEC
                        } else {
                            1.0
                        };
                        let ibi_sc = weighted_ibi[cj * NUM_IBI_BINS + kp_ibi] * dur_scale;
                        let ph_term = if use_phase && is_unit_scale {
                            let ph = phase_sc.unwrap();
                            let du = d as usize;
                            let f14 = f_s + du / 4;
                            let f12 = f_s + du / 2;
                            let f34 = f_s + (3 * du) / 4;
                            let cos_mid = ph[f12 * 2 + 1].to_f64();
                            let interior = (ph[f14 * 2].to_f64()
                                - cos_mid
                                - ph[f34 * 2].to_f64())
                                / 3.0;
                            let cos_v = ph[f_t * 2 + 1].to_f64();
                            let ep_mid = 0.5 * (cos_u + cos_v) - cos_mid;
                            let sub_pen = cos_u.min(cos_v).min(0.0);
                            cfg.phase_weight * (interior + 0.5 * ep_mid + 0.5 * sub_pen) * dur_scale
                        } else {
                            0.0
                        };
                        let (sb_sim_term, sb_cmp_term) = if use_subbeat && is_unit_scale {
                            let sb = subbeat_probs.unwrap();
                            let du = d as usize;
                            let sb_mid_sim = sb[f_s + du / 2].to_f64().clamp(0.0, 1.0);
                            let sb_mid_cmp = 0.5
                                * (sb[f_s + du / 3].to_f64().clamp(0.0, 1.0)
                                    + sb[f_s + (2 * du) / 3].to_f64().clamp(0.0, 1.0));
                            let end_pen = cand_sb_end_pen[cj];
                            (
                                cfg.subbeat_weight * sb_mid_sim * dur_scale - end_pen,
                                cfg.subbeat_weight * sb_mid_cmp * dur_scale - end_pen,
                            )
                        } else {
                            (0.0, 0.0)
                        };
                        let rank_sc = cand_ev_max[cj]
                            + ibi_sc
                            + ph_term
                            + sb_sim_term.max(sb_cmp_term)
                            - miss_pen;
                        touched_mask |= 1u64 << kp;
                        dest_bins[kp].push(
                            DestItem {
                                rank: rank_sc,
                                cj,
                                d,
                                ibi_sc,
                                ph_term,
                                sb_sim_term,
                                sb_cmp_term,
                                miss_pen,
                            },
                            mandatory_in_range,
                        );
                    }
                } else if any_non_fermata {
                    if fermata_pre_ok(f_s, f_t, cj) {
                        fermata_bin.push(
                            DestItem {
                                rank: cand_ev_max[cj] - miss_pen,
                                cj,
                                d,
                                ibi_sc: 0.0,
                                ph_term: 0.0,
                                sb_sim_term: 0.0,
                                sb_cmp_term: 0.0,
                                miss_pen,
                            },
                            mandatory_in_range,
                        );
                    }
                }
            }
            cj += 1;
        }

        // Expand normal transitions only over (touched_mask & norm_kp_mask)
        let mut norm_iter = touched_mask & norm_kp_mask;
        while norm_iter != 0 {
            let kp = norm_iter.trailing_zeros() as usize;
            norm_iter &= norm_iter - 1;
            let dests = dest_bins[kp].finalize();

            let mut norm_nodes = [0usize; 64];
            let mut norm_sc = [0.0_f64; 64];
            let mut norm_dk = [0usize; 64];
            let mut n_norm = 0usize;
            for (bi, item) in beam_items.iter().enumerate() {
                let dk = item.k.abs_diff(kp);
                if dk <= step_max_delta && n_norm < 64 {
                    norm_nodes[n_norm] = bi;
                    norm_sc[n_norm] = item.score - smooth_lut[dk];
                    norm_dk[n_norm] = dk;
                    n_norm += 1;
                }
            }
            if n_norm == 0 && beam_items.len() <= 64 {
                continue;
            }

            for &dest in dests {
                let cj_idx = dest.cj;
                let f_t = cand_frames[cj_idx];
                let t_scale_t = cand_tempo_scale[cj_idx];
                // Rebase stored physical tempo state `k` whenever an edge crosses a local tempo_scale boundary
                let k_rebase_shift: isize = if (t_scale_t - t_scale).abs() > 1e-6
                    && t_scale > 0.0
                    && t_scale_t > 0.0
                {
                    (IBI_BINS_PER_OCTAVE * (t_scale / t_scale_t).log2()).round_ties_even() as isize
                } else {
                    0
                };
                let rebase_k = |k_in: usize| -> usize {
                    if k_rebase_shift == 0 {
                        k_in
                    } else {
                        (k_in as isize + k_rebase_shift).clamp(0, (NUM_IBI_BINS - 1) as isize)
                            as usize
                    }
                };
                let kp_stored = rebase_k(kp);
                let tok_t = cand_tok[cj_idx];
                let tok_base = tok_t * NUM_PULSE_GROUPINGS;
                let d_sec = (dest.d as f64) * FRAME_HOP_SEC;
                let ibi_plus_ph = dest.ibi_sc + dest.ph_term - dest.miss_pen;
                let d_sec_grp = cfg.grouping_weight * d_sec;
                let ev_db = lo_db[cj_idx];
                let ev_bt = lo_beat[cj_idx];
                let locked_db_t = cand_is_locked_db[cj_idx];
                let locked_grp_t = cand_locked_grp[cj_idx];
                let chg_pen_base = cand_chg_pen_base[cj_idx];
                let chg_p_t = chg_probs[tok_t].to_f64();
                let rub_scale = cand_rubato_scale[cj_idx];
                let dst_slot = &mut ring[cj_idx & RING_MASK];

                let mut best_db_sc = [f64::NEG_INFINITY; NUM_PULSE_GROUPINGS];
                let mut best_db_prev = [-1i32; NUM_PULSE_GROUPINGS];
                let mut any_db = false;

                let mut single_grp = [0usize; 1];
                let cand_ms: &[usize] = if let Some(g_id) = locked_grp_t {
                    single_grp[0] = g_id;
                    &single_grp
                } else {
                    &active_groupings
                };

                let mut grp_terms = [0.0_f64; NUM_PULSE_GROUPINGS];
                for g in 0..NUM_PULSE_GROUPINGS {
                    grp_terms[g] = grp_lp[tok_base + g] * d_sec_grp;
                }

                let mut zero_chg_mask = [false; NUM_PULSE_GROUPINGS];
                if has_grp_locks {
                    for &(lo_f, hi_f, lg) in grouping_locks {
                        if lo_f <= f_t && f_t < hi_f && lg < NUM_PULSE_GROUPINGS {
                            zero_chg_mask[lg] = true;
                        }
                    }
                }

                let mut expand_item = |item: &BeamItem, pre_sc: f64, dk: usize, edge_rub_scale: f64| {
                    let rub_pen = if dk > 3 {
                        edge_rub_scale * ((dk - 3) as f64)
                    } else {
                        0.0
                    };
                    let sb_term = if PULSE_GROUPING_IS_COMPOUND[item.m] {
                        dest.sb_cmp_term
                    } else {
                        dest.sb_sim_term
                    };
                    let base_sc = (pre_sc - rub_pen) + ibi_plus_ph + sb_term;
                    if !cfg.anchor_tempo {
                        if item.next_phi == 0 {
                            let base_db = base_sc + ev_db;
                            for &m_next in cand_ms {
                                if m_next >= NUM_PULSE_GROUPINGS {
                                    continue;
                                }
                                let chg_pen = if m_next != item.m && !zero_chg_mask[m_next] {
                                    chg_pen_base
                                } else {
                                    0.0
                                };
                                let new_sc = base_db + grp_terms[m_next] - chg_pen;
                                if new_sc > best_db_sc[m_next] {
                                    best_db_sc[m_next] = new_sc;
                                    best_db_prev[m_next] = item.prev_idx;
                                    any_db = true;
                                }
                            }
                        } else {
                            if !locked_db_t {
                                let new_sc = base_sc + ev_bt + grp_terms[item.m];
                                dst_slot.push(TempEntry {
                                    state: encode_state(kp_stored, item.m, item.next_phi, 0),
                                    score: new_sc,
                                    prev_node_idx: item.prev_idx,
                                });
                            }
                            if item.phi >= 1 && resync_enabled {
                                let m_resync = locked_grp_t.unwrap_or(item.m);
                                let new_sc =
                                    base_sc + ev_db + grp_terms[m_resync] - cfg.phase_resync_cost;
                                if new_sc > best_db_sc[m_resync] {
                                    best_db_sc[m_resync] = new_sc;
                                    best_db_prev[m_resync] = item.prev_idx;
                                    any_db = true;
                                }
                            }
                        }
                    } else {
                        // Anchor-tempo state `(k_anchor, kp_edge)`:
                        // Allow instantaneous `|kp_edge - k_anchor| <= max_delta` (e.g. +-5 bins = +-35% rubato),
                        // while constraining phrase tempo anchor drift `|k_anchor_next - k_anchor| <= anchor_max_drift`
                        // (`<= anchor_barline_drift` at barlines, resync downbeats, fermatas, or cadence resets).
                        let drift_for = |max_step: usize| -> ([usize; 2], usize) {
                            let k_drifted = if kp > item.k {
                                (item.k + max_step).min(kp)
                            } else {
                                item.k.saturating_sub(max_step).max(kp)
                            };
                            let k_d_st = rebase_k(k_drifted);
                            let k_h_st = rebase_k(item.k);
                            if k_d_st == k_h_st {
                                ([k_d_st, k_h_st], 1)
                            } else {
                                ([k_d_st, k_h_st], 2)
                            }
                        };
                        let (kt_db, n_kt_db) = drift_for(anchor_barline_drift);

                        if item.next_phi == 0 {
                            let base_db = base_sc + ev_db;
                            for &m_next in cand_ms {
                                if m_next >= NUM_PULSE_GROUPINGS {
                                    continue;
                                }
                                let chg_pen = if m_next != item.m && !zero_chg_mask[m_next] {
                                    chg_pen_base
                                } else {
                                    0.0
                                };
                                let new_sc = base_db + grp_terms[m_next] - chg_pen;
                                for &k_next in &kt_db[..n_kt_db] {
                                    dst_slot.push(TempEntry {
                                        state: encode_state(k_next, m_next, 0, 0),
                                        score: new_sc,
                                        prev_node_idx: item.prev_idx,
                                    });
                                }
                            }
                        } else {
                            if !locked_db_t {
                                let is_cadence_non_db = item.ff != 0
                                    || chg_p_t >= 0.20
                                    || (dest.d as f64) >= 1.25 * bin_centers_frames[item.k];
                                let (kt_nb, n_kt_nb) = if is_cadence_non_db {
                                    (kt_db, n_kt_db)
                                } else {
                                    drift_for(anchor_max_drift)
                                };
                                let new_sc = base_sc + ev_bt + grp_terms[item.m];
                                for &k_next in &kt_nb[..n_kt_nb] {
                                    dst_slot.push(TempEntry {
                                        state: encode_state(k_next, item.m, item.next_phi, 0),
                                        score: new_sc,
                                        prev_node_idx: item.prev_idx,
                                    });
                                }
                            }
                            if item.phi >= 1 && resync_enabled {
                                let m_resync = locked_grp_t.unwrap_or(item.m);
                                let new_sc =
                                    base_sc + ev_db + grp_terms[m_resync] - cfg.phase_resync_cost;
                                for &k_next in &kt_db[..n_kt_db] {
                                    dst_slot.push(TempEntry {
                                        state: encode_state(k_next, m_resync, 0, 0),
                                        score: new_sc,
                                        prev_node_idx: item.prev_idx,
                                    });
                                }
                            }
                        }
                    }
                };

                let edge_is_flex =
                    use_step_flex && (cand_is_flex[ci] || cand_is_flex[cj_idx]);
                if edge_is_flex {
                    let flex_rub_scale = if flex_cand_rubato_scale.is_empty() {
                        0.0
                    } else {
                        flex_cand_rubato_scale[cj_idx]
                    };
                    for idx_n in 0..n_norm {
                        let dk = norm_dk[idx_n];
                        if dk > flex_max_delta {
                            continue;
                        }
                        let item = &beam_items[norm_nodes[idx_n]];
                        expand_item(item, item.score - flex_smooth_lut[dk], dk, flex_rub_scale);
                    }
                    if beam_items.len() > 64 {
                        for item in beam_items.iter().skip(64) {
                            let dk = item.k.abs_diff(kp);
                            if dk > flex_max_delta {
                                continue;
                            }
                            expand_item(item, item.score - flex_smooth_lut[dk], dk, flex_rub_scale);
                        }
                    }
                } else {
                    for idx_n in 0..n_norm {
                        let dk = norm_dk[idx_n];
                        if dk > max_delta {
                            continue;
                        }
                        let item = &beam_items[norm_nodes[idx_n]];
                        expand_item(item, norm_sc[idx_n], dk, rub_scale);
                    }

                    if beam_items.len() > 64 {
                        for item in beam_items.iter().skip(64) {
                            let dk = item.k.abs_diff(kp);
                            if dk > max_delta {
                                continue;
                            }
                            expand_item(item, item.score - smooth_lut[dk], dk, rub_scale);
                        }
                    }
                }

                if any_db {
                    for m_next in 0..NUM_PULSE_GROUPINGS {
                        if best_db_prev[m_next] >= 0 {
                            dst_slot.push(TempEntry {
                                state: encode_state(kp_stored, m_next, 0, 0),
                                score: best_db_sc[m_next],
                                prev_node_idx: best_db_prev[m_next],
                            });
                        }
                    }
                }
            }
        }

        // Expand non-consecutive fermata edges using exact bitmask dispatch
        if any_non_fermata {
            let ferm_touched = touched_mask & ferm_kp_mask;
            let f_dests = if fermata_bin.count > 0 {
                fermata_bin.finalize()
            } else {
                &[]
            };

            if ferm_touched != 0 || !f_dests.is_empty() {
                for item in &beam_items {
                    if item.ff != 0 {
                        continue;
                    }
                    let nom_d = bin_centers_frames[item.k];
                    let d_lo = 1.25 * nom_d;
                    let d_hi = 2.55 * nom_d;

                    let mut fm = ferm_touched & ferm_range_masks[item.k];
                    while fm != 0 {
                        let kp_f = fm.trailing_zeros() as usize;
                        fm &= fm - 1;
                        let f_bin_dests = dest_bins[kp_f].finalize();
                        for &dest in f_bin_dests {
                            let d_f = dest.d as f64;
                            if d_f < d_lo || d_f > d_hi {
                                continue;
                            }
                            let cj_idx = dest.cj;
                            if cand_is_locked_db[cj_idx] && item.next_phi != 0 {
                                continue;
                            }
                            let t_scale_t = cand_tempo_scale[cj_idx];
                            let k_f_st = if (t_scale_t - t_scale).abs() > 1e-6
                                && t_scale > 0.0
                                && t_scale_t > 0.0
                            {
                                let sh = (IBI_BINS_PER_OCTAVE * (t_scale / t_scale_t).log2())
                                    .round_ties_even() as isize;
                                (item.k as isize + sh).clamp(0, (NUM_IBI_BINS - 1) as isize)
                                    as usize
                            } else {
                                item.k
                            };
                            if cfg.enable_fermata_gate
                                && !(fermata_pre_ok(f_s, cand_frames[cj_idx], cj_idx)
                                    && fermata_dest_ibi_ok(cj_idx, k_f_st))
                            {
                                continue;
                            }
                            let (m_next_f, ev_term) = if item.next_phi == 0 {
                                (cand_locked_grp[cj_idx].unwrap_or(item.m), lo_db[cj_idx])
                            } else {
                                (item.m, lo_beat[cj_idx])
                            };
                            ring[cj_idx & RING_MASK].push(TempEntry {
                                state: encode_state(k_f_st, m_next_f, item.next_phi, 1),
                                score: (item.score + ev_term) - cfg.fermata_cost - dest.miss_pen,
                                prev_node_idx: item.prev_idx,
                            });
                        }
                    }

                    for &dest in f_dests {
                        let d_f = dest.d as f64;
                        if d_f < d_lo || d_f > d_hi {
                            continue;
                        }
                        let cj_idx = dest.cj;
                        if cand_is_locked_db[cj_idx] && item.next_phi != 0 {
                            continue;
                        }
                        let t_scale_t = cand_tempo_scale[cj_idx];
                        let k_f_st = if (t_scale_t - t_scale).abs() > 1e-6
                            && t_scale > 0.0
                            && t_scale_t > 0.0
                        {
                            let sh = (IBI_BINS_PER_OCTAVE * (t_scale / t_scale_t).log2())
                                .round_ties_even() as isize;
                            (item.k as isize + sh).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
                        } else {
                            item.k
                        };
                        if cfg.enable_fermata_gate
                            && !(fermata_pre_ok(f_s, cand_frames[cj_idx], cj_idx)
                                && fermata_dest_ibi_ok(cj_idx, k_f_st))
                        {
                            continue;
                        }
                        let (m_next_f, ev_term) = if item.next_phi == 0 {
                            (cand_locked_grp[cj_idx].unwrap_or(item.m), lo_db[cj_idx])
                        } else {
                            (item.m, lo_beat[cj_idx])
                        };
                        ring[cj_idx & RING_MASK].push(TempEntry {
                            state: encode_state(k_f_st, m_next_f, item.next_phi, 1),
                            score: (item.score + ev_term) - cfg.fermata_cost - dest.miss_pen,
                            prev_node_idx: item.prev_idx,
                        });
                    }
                }
            }
        }

        let mut clr = touched_mask;
        while clr != 0 {
            let kp = clr.trailing_zeros() as usize;
            clr &= clr - 1;
            dest_bins[kp].clear();
        }
    }

    // 8. Pick best terminal state across trailing candidates (>= last user lock)
    let last_lock_ci = locked_cand_positions.last().copied().unwrap_or(0);
    let end_min_frame = if cfg.enable_tail_stop {
        n_frames.saturating_sub((10.0 * FRAME_RATE_HZ) as usize)
    } else {
        n_frames.saturating_sub((4.0 * FRAME_RATE_HZ) as usize)
    };
    let mut best_end_sc = -1e18_f64;
    let mut best_end_ci: isize = -1;
    let mut best_end_node_idx: i32 = -1;

    for ci in (last_lock_ci..num_c).rev() {
        let f_s = cand_frames[ci];
        let rem_excess = if cfg.enable_tail_stop {
            let f_after = (f_s + 4).min(n_frames);
            cs_ev_excess[n_frames] - cs_ev_excess[f_after]
        } else {
            0.0
        };
        if f_s < end_min_frame
            && ci > last_lock_ci
            && best_end_ci >= 0
            && (!cfg.enable_tail_stop || rem_excess > cfg.tail_stop_silent_mass)
        {
            break;
        }
        let (start, end) = cand_node_ranges[ci];
        let tail_term = if cfg.enable_tail_stop {
            let rem_sec = (n_frames - f_s) as f64 / FRAME_RATE_HZ;
            if rem_excess <= cfg.tail_stop_silent_mass {
                cfg.tail_stop_bonus_per_sec * rem_sec
            } else {
                -cfg.tail_stop_miss_weight * (rem_excess - cfg.tail_stop_silent_mass)
            }
        } else {
            -0.02 * ((n_frames - f_s) as f64 / FRAME_RATE_HZ)
        };
        for node_idx in start..end {
            let tot = dp_nodes[node_idx].score + tail_term;
            if tot > best_end_sc {
                best_end_sc = tot;
                best_end_ci = ci as isize;
                best_end_node_idx = node_idx as i32;
            }
        }
    }

    if best_end_ci < 0 || best_end_node_idx < 0 {
        return Err(ReconcileError::InfeasibleLocks);
    }

    // 9. Backtrack optimal path
    let mut path_rev: Vec<(usize, u16)> = Vec::with_capacity(num_c / 3);
    let mut cur_node = best_end_node_idx;
    while cur_node >= 0 {
        let idx = cur_node as usize;
        let node = dp_nodes[idx];
        let ci = match cand_node_ranges.binary_search_by(|&(s, e)| {
            if idx < s {
                Ordering::Greater
            } else if idx >= e {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        }) {
            Ok(c) => c,
            Err(_) => break,
        };
        path_rev.push((ci, node.state));
        cur_node = node.prev_node_idx;
    }
    path_rev.reverse();

    let n_beats = path_rev.len();
    let mut path_ci = Vec::with_capacity(n_beats);
    let mut path_m = Vec::with_capacity(n_beats);
    let mut path_phi = Vec::with_capacity(n_beats);
    for &(ci, st) in &path_rev {
        let (_k, m, phi, _ff) = decode_state(st);
        path_ci.push(ci);
        path_m.push(m);
        path_phi.push(phi);
    }

    // 10. Post-DP exact `bpb`-state global bar-phase alignment pass
    if cfg.global_phase_align && n_beats >= 2 {
        if let Some((aligned_phi, delta_sc)) = align_global_bar_phase(
            &path_ci,
            &path_m,
            &path_phi,
            &lo_beat,
            &lo_db,
            &cand_is_locked_db,
            cfg.phase_resync_cost,
        ) {
            path_phi = aligned_phi;
            best_end_sc += delta_sc;
        }
    }

    let mut beats_sec = Vec::with_capacity(n_beats);
    let mut downbeat_indices = Vec::with_capacity(n_beats / 3 + 1);
    let mut bar_groupings = Vec::with_capacity(n_beats / 3 + 1);
    let mut beat_confs = Vec::with_capacity(n_beats);

    for b_idx in 0..n_beats {
        let ci = path_ci[b_idx];
        beats_sec.push(cand_times[ci]);
        beat_confs.push(cand_p_ev[ci]);
        if path_phi[b_idx] == 0 {
            downbeat_indices.push(b_idx);
            bar_groupings.push(path_m[b_idx]);
        }
    }

    if downbeat_indices.is_empty() && !beats_sec.is_empty() {
        downbeat_indices.push(0);
        bar_groupings.push(path_m[0]);
    }

    Ok(ReconcileDpOutput {
        beats_sec,
        downbeat_indices,
        bar_groupings,
        beat_confs,
        dp_score: best_end_sc,
        num_candidates: num_c,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_soft_ibi(ibi_sec: f64, sigma: f64) -> [f32; NUM_IBI_BINS] {
        let pos = 24.0 + 12.0 * (ibi_sec / 0.625).log2();
        let mut soft = [0.0_f32; NUM_IBI_BINS];
        let mut sum = 0.0_f64;
        for k in 0..NUM_IBI_BINS {
            let d = (k as f64 - pos) / sigma;
            let v = (-0.5 * d * d).exp();
            soft[k] = v as f32;
            sum += v;
        }
        for v in &mut soft {
            *v /= sum as f32;
        }
        soft
    }

    #[test]
    fn test_clean_4_4_smoke_25hz_and_12_5hz() {
        for stride in [2usize, 4usize] {
            let ibi_sec = 0.5_f64;
            let num_beats = 24usize;
            let dur_sec = (num_beats + 2) as f64 * ibi_sec;
            let n_f = (dur_sec * FRAME_RATE_HZ).round() as usize;
            let n_tok = (n_f + stride - 1) / stride;

            let mut ev = vec![0.0_f32; n_f * 3];
            for f in 0..n_f {
                ev[f * 3] = 0.985;
                ev[f * 3 + 1] = 0.010;
                ev[f * 3 + 2] = 0.005;
            }
            let sub = vec![0.0_f32; n_f];
            let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
            let soft = make_soft_ibi(ibi_sec, 0.8);

            for k in 0..num_beats {
                let t_sec = 0.4 + k as f64 * ibi_sec;
                let f = (t_sec * FRAME_RATE_HZ).round() as usize;
                if f < n_f {
                    if k % 4 == 0 {
                        ev[f * 3] = 0.05;
                        ev[f * 3 + 1] = 0.10;
                        ev[f * 3 + 2] = 0.85;
                    } else {
                        ev[f * 3] = 0.08;
                        ev[f * 3 + 1] = 0.85;
                        ev[f * 3 + 2] = 0.07;
                    }
                    ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
                }
            }

            let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
            for tok in 0..n_tok {
                grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0; // 4-sim
            }
            let chg = vec![0.01_f32; n_tok];

            let res = reconcile_dp_core(
                &ev,
                &ibi,
                &sub,
                &grp,
                &chg,
                None,
                None,
                n_f,
                n_tok,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                None,
                &ReconcilerConfig::default(),
            )
            .unwrap();

            assert!(res.beats_sec.len() >= 20);
            assert!(res.bar_groupings.iter().all(|&g| g == 2));
        }
    }

    #[test]
    fn test_presto_180ms_3_4_block_size_4() {
        let ibi_sec = 0.18_f64; // 9 frames/beat (Chopin Scherzo Presto!)
        let num_beats = 48usize;
        let dur_sec = 0.4 + (num_beats + 2) as f64 * ibi_sec;
        let n_f = (dur_sec * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let sub = vec![0.0_f32; n_f];
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        let soft = make_soft_ibi(ibi_sec, 0.7);

        for k in 0..num_beats {
            let t_sec = 0.4 + k as f64 * ibi_sec;
            let f = (t_sec * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 3 == 0 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.10;
                    ev[f * 3 + 2] = 0.86;
                } else {
                    ev[f * 3] = 0.06;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.06;
                }
                ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
            }
        }
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 1] = 3.0; // 3-sim
        }
        let chg = vec![0.01_f32; n_tok];

        let res = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            None,
            None,
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &ReconcilerConfig::default(),
        )
        .unwrap();

        assert_eq!(res.beats_sec.len(), num_beats);
        assert!(res.bar_groupings.iter().all(|&g| g == 1));
    }

    #[test]
    fn test_phase_rejects_half_ibi_subdivision_lock() {
        let true_ibi = 0.60_f64;
        let num_beats = 20usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let soft_1x = make_soft_ibi(true_ibi, 0.7);
        let soft_half = make_soft_ibi(true_ibi * 0.5, 0.7);
        let mut bimodal = [0.0_f32; NUM_IBI_BINS];
        for k in 0..NUM_IBI_BINS {
            bimodal[k] = 0.5 * soft_1x[k] + 0.5 * soft_half[k];
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&bimodal);
        }

        for k in 0..(num_beats * 2) {
            let t = 0.4 + k as f64 * (true_ibi * 0.5);
            let f = (t * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 2 == 0 {
                    if (k / 2) % 4 == 0 {
                        ev[f * 3] = 0.15;
                        ev[f * 3 + 1] = 0.25;
                        ev[f * 3 + 2] = 0.60;
                    } else {
                        ev[f * 3] = 0.20;
                        ev[f * 3 + 1] = 0.70;
                        ev[f * 3 + 2] = 0.10;
                    }
                } else {
                    ev[f * 3] = 0.35;
                    ev[f * 3 + 1] = 0.55;
                    ev[f * 3 + 2] = 0.10;
                }
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut phase_sc = vec![0.0_f32; n_f * 2];
        for f in 0..n_f {
            let t = f as f64 * FRAME_HOP_SEC;
            let angle = 2.0 * std::f64::consts::PI * (t - 0.4) / true_ibi;
            phase_sc[f * 2] = angle.sin() as f32;
            phase_sc[f * 2 + 1] = angle.cos() as f32;
        }
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let res_no_phase = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            None,
            None,
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &ReconcilerConfig::default(),
        )
        .unwrap();
        assert!(
            res_no_phase.beats_sec.len() >= 34,
            "control without phase_sc should lock 0.5x (~40 beats), got {}",
            res_no_phase.beats_sec.len()
        );

        let res = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            Some(&phase_sc),
            None,
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &ReconcilerConfig::default(),
        )
        .unwrap();

        assert!(
            res.beats_sec.len() <= 23 && res.beats_sec.len() >= 18,
            "expected ~20 true beats, got {}",
            res.beats_sec.len()
        );
    }

    #[test]
    fn test_fugue_unaccompanied_opening_global_bar_phase_recovery() {
        let ibi_sec = 0.5_f64;
        let num_beats = 48usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let soft = make_soft_ibi(ibi_sec, 0.7);
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];

        for k in 0..num_beats {
            let f = ((0.4 + k as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k < 12 {
                    if k % 4 == 0 {
                        ev[f * 3] = 0.05;
                        ev[f * 3 + 1] = 0.42;
                        ev[f * 3 + 2] = 0.53;
                    } else {
                        ev[f * 3] = 0.05;
                        ev[f * 3 + 1] = 0.55;
                        ev[f * 3 + 2] = 0.40;
                    }
                } else if k % 4 == 2 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.08;
                    ev[f * 3 + 2] = 0.88;
                } else {
                    ev[f * 3] = 0.05;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.07;
                }
                ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft);
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let res = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            None,
            None,
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &ReconcilerConfig::default(),
        )
        .unwrap();

        assert_eq!(res.downbeat_indices[0], 2);
        assert!(res.downbeat_indices.iter().all(|&i| i % 4 == 2));
    }

    #[test]
    fn test_confidence_gated_rubato_step_5_bins() {
        // Sudden rubato accelerando: 0.64s (bin ~24) -> 0.48s (bin ~19, -5 bins, ~-25% jump!)
        // Cannot be bridged by fermata (which only extends longer) and exceeds ±3 bin cap.
        let mut beat_times = Vec::new();
        let mut t = 0.4_f64;
        for b in 0..24 {
            beat_times.push(t);
            t += if b < 11 { 0.64 } else { 0.48 };
        }
        let n_f = ((beat_times.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let sub = vec![0.0_f32; n_f];
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        let soft_slow = make_soft_ibi(0.64, 0.8);
        let soft_fast = make_soft_ibi(0.48, 0.8);

        for (k, &bt) in beat_times.iter().enumerate() {
            let f = (bt * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 4 == 0 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.08;
                    ev[f * 3 + 2] = 0.88;
                } else {
                    ev[f * 3] = 0.05;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.07;
                }
                let s = if k <= 11 { &soft_slow } else { &soft_fast };
                ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(s);
            }
        }
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let cfg5 = ReconcilerConfig::default(); // max_ibi_delta_bins = 5
        let res5 = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg5,
        )
        .unwrap();

        let mut cfg3 = ReconcilerConfig::default();
        cfg3.max_ibi_delta_bins = 3;
        let res3 = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg3,
        )
        .unwrap();

        // Count true beats recalled within ±30ms
        let hits = |est: &[f64]| -> usize {
            beat_times
                .iter()
                .filter(|&&r| est.iter().any(|&e| (e - r).abs() <= 0.03))
                .count()
        };
        let h5 = hits(&res5.beats_sec);
        let h3 = hits(&res3.beats_sec);
        assert_eq!(h5, beat_times.len(), "max_ibi_delta_bins=5 must recover all 24 rubato beats");
        assert!(h5 > h3, "max_ibi_delta_bins=5 ({h5}) should beat capped ±3 ({h3}) on 5-bin rubato jump");
    }

    #[test]
    fn test_subbeat_probs_reinforces_1x_and_compound_subdivision() {
        // Simple 4/4 with bimodal 1x/0.5x emissions (no phase_sc!) where subbeat_probs peaks ONLY at 1x midpoints.
        let true_ibi = 0.60_f64;
        let num_beats = 20usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let soft_1x = make_soft_ibi(true_ibi, 0.7);
        let soft_half = make_soft_ibi(true_ibi * 0.5, 0.7);
        let mut bimodal = [0.0_f32; NUM_IBI_BINS];
        for k in 0..NUM_IBI_BINS {
            bimodal[k] = 0.5 * soft_1x[k] + 0.5 * soft_half[k];
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&bimodal);
        }

        let mut subbeat = vec![0.02_f32; n_f];
        for k in 0..(num_beats * 2) {
            let t = 0.4 + k as f64 * (true_ibi * 0.5);
            let f = (t * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 2 == 0 {
                    if (k / 2) % 4 == 0 {
                        ev[f * 3] = 0.15;
                        ev[f * 3 + 1] = 0.25;
                        ev[f * 3 + 2] = 0.60;
                    } else {
                        ev[f * 3] = 0.20;
                        ev[f * 3 + 1] = 0.70;
                        ev[f * 3 + 2] = 0.10;
                    }
                    subbeat[f] = 0.05;
                } else {
                    // Half-beat subdivision: moderate beat prob (weak enough to be ambiguous), very strong subbeat prob!
                    ev[f * 3] = 0.72;
                    ev[f * 3 + 1] = 0.24;
                    ev[f * 3 + 2] = 0.04;
                    for df in -1isize..=1 {
                        let ff = (f as isize + df).clamp(0, (n_f - 1) as isize) as usize;
                        subbeat[ff] = 0.95;
                    }
                }
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let res_no_sb = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &ReconcilerConfig::default(),
        )
        .unwrap();
        let res_sb = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, Some(&subbeat), n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &ReconcilerConfig::default(),
        )
        .unwrap();

        assert!(
            res_no_sb.beats_sec.len() >= 34,
            "control without subbeat_probs should lock 0.5x, got {}",
            res_no_sb.beats_sec.len()
        );
        assert!(
            res_sb.beats_sec.len() <= 23 && res_sb.beats_sec.len() >= 18,
            "subbeat_probs should recover 1x (~20 beats), got {}",
            res_sb.beats_sec.len()
        );

        // Compound 6/8 check: verify compound thirds (u + d/3, u + 2d/3) increase dp_score over neutral
        let mut grp_cmp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp_cmp[tok * NUM_PULSE_GROUPINGS + 3] = 3.0; // 2-cmp (6/8)
        }
        let mut sb_cmp = vec![0.02_f32; n_f];
        for k in 0..(num_beats - 1) {
            let t0 = 0.4 + k as f64 * true_ibi;
            let f13 = ((t0 + true_ibi / 3.0) * FRAME_RATE_HZ).round() as usize;
            let f23 = ((t0 + 2.0 * true_ibi / 3.0) * FRAME_RATE_HZ).round() as usize;
            if f13 < n_f { sb_cmp[f13] = 0.92; }
            if f23 < n_f { sb_cmp[f23] = 0.92; }
        }
        let res_cmp_0 = reconcile_dp_core(
            &ev, &ibi, &sub, &grp_cmp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &ReconcilerConfig::default(),
        )
        .unwrap();
        let res_cmp_sb = reconcile_dp_core(
            &ev, &ibi, &sub, &grp_cmp, &chg, None, Some(&sb_cmp), n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &ReconcilerConfig::default(),
        )
        .unwrap();
        assert!(res_cmp_sb.dp_score > res_cmp_0.dp_score);
    }

    #[test]
    fn test_duration_normalize_rejects_double_rate_and_missed_beat_rejects_half_rate() {
        // Bimodal 1x (0.60s) vs 2x (0.30s) IBI with NO phase_sc and NO subbeat_probs.
        // Half-beat subdivisions have p_ev = 0.30 (negative log-odds ~ -0.85), while true beats
        // have p_ev = 0.85. Legacy non-normalized DP harvests 2x weighted_ibi and locks onto 2x (~40 beats);
        // duration_normalize=true eliminates the 2x reward bias and cleanly recovers 1x (~20 beats)!
        let true_ibi = 0.60_f64;
        let num_beats = 20usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let soft_1x = make_soft_ibi(true_ibi, 0.7);
        let soft_half = make_soft_ibi(true_ibi * 0.5, 0.7);
        let mut bimodal = [0.0_f32; NUM_IBI_BINS];
        for k in 0..NUM_IBI_BINS {
            bimodal[k] = 0.5 * soft_1x[k] + 0.5 * soft_half[k];
        }
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&bimodal);
        }

        for k in 0..(num_beats * 2) {
            let t = 0.4 + k as f64 * (true_ibi * 0.5);
            let f = (t * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 2 == 0 {
                    if (k / 2) % 4 == 0 {
                        ev[f * 3] = 0.12;
                        ev[f * 3 + 1] = 0.18;
                        ev[f * 3 + 2] = 0.70;
                    } else {
                        ev[f * 3] = 0.15;
                        ev[f * 3 + 1] = 0.78;
                        ev[f * 3 + 2] = 0.07;
                    }
                } else {
                    // Weak half-beat subdivision: p_ev = 0.30 (< 0.50 -> negative log-odds)
                    ev[f * 3] = 0.70;
                    ev[f * 3 + 1] = 0.26;
                    ev[f * 3 + 2] = 0.04;
                }
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let res_legacy = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &ReconcilerConfig::default(),
        )
        .unwrap();
        assert!(
            res_legacy.beats_sec.len() >= 34,
            "legacy non-normalized DP should lock 2x (~40 beats), got {}",
            res_legacy.beats_sec.len()
        );

        let mut cfg_norm = ReconcilerConfig::default();
        cfg_norm.duration_normalize = true;
        cfg_norm.missed_beat_weight = 1.0;
        let res_norm = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg_norm,
        )
        .unwrap();
        assert!(
            (18..=22).contains(&res_norm.beats_sec.len()),
            "duration_normalize must reject 2x double-rate and recover ~20 true beats, got {}",
            res_norm.beats_sec.len()
        );

        // Also verify missed_beat_weight rejects 0.5x skipping when IBI leans toward 2x slower (1.20s)
        // despite clear 1x beats (p_ev = 0.90) every 0.60s!
        let soft_slow = make_soft_ibi(true_ibi * 2.0, 0.7);
        let mut ibi_slow = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            for k in 0..NUM_IBI_BINS {
                ibi_slow[f * NUM_IBI_BINS + k] = 0.85 * soft_slow[k] + 0.15 * soft_1x[k];
            }
        }
        let mut ev_1x = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev_1x[f * 3] = 0.985;
            ev_1x[f * 3 + 1] = 0.010;
            ev_1x[f * 3 + 2] = 0.005;
        }
        for k in 0..num_beats {
            let f = ((0.4 + k as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 4 == 0 {
                    ev_1x[f * 3] = 0.08;
                    ev_1x[f * 3 + 1] = 0.12;
                    ev_1x[f * 3 + 2] = 0.80;
                } else {
                    ev_1x[f * 3] = 0.10;
                    ev_1x[f * 3 + 1] = 0.82;
                    ev_1x[f * 3 + 2] = 0.08;
                }
            }
        }
        let mut cfg_miss = ReconcilerConfig::default();
        cfg_miss.duration_normalize = true;
        cfg_miss.missed_beat_weight = 1.5;
        let res_no_skip = reconcile_dp_core(
            &ev_1x, &ibi_slow, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg_miss,
        )
        .unwrap();
        assert!(
            res_no_skip.beats_sec.len() >= 18,
            "missed_beat_weight must prevent 0.5x skipping over clear 1x beats, got {}",
            res_no_skip.beats_sec.len()
        );
    }

    #[test]
    fn test_anchor_tempo_35pct_rubato_and_blocks_octave_random_walk() {
        // Part A: +-35% single-beat rubato excursion (0.60s -> 0.81s (+5 bins) -> 0.60s, and 0.60s -> 0.45s (-5 bins) -> 0.60s)
        // must be recovered cleanly without drifting the phrase tempo anchor!
        let mut beat_times = Vec::new();
        let mut t = 0.4_f64;
        for b in 0..24 {
            beat_times.push(t);
            let dt = if b == 8 {
                0.81 // +35% single-beat stretch (+5 bins)
            } else if b == 15 {
                0.45 // -25% single-beat compression (-5 bins)
            } else {
                0.60
            };
            t += dt;
        }
        let n_f = ((beat_times.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + 1) / 2;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let soft_nom = make_soft_ibi(0.60, 0.9);
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];
        for f in 0..n_f {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_nom);
        }
        for (k, &bt) in beat_times.iter().enumerate() {
            let f = (bt * FRAME_RATE_HZ).round() as usize;
            if f < n_f {
                if k % 4 == 0 {
                    ev[f * 3] = 0.04;
                    ev[f * 3 + 1] = 0.08;
                    ev[f * 3 + 2] = 0.88;
                } else {
                    ev[f * 3] = 0.05;
                    ev[f * 3 + 1] = 0.88;
                    ev[f * 3 + 2] = 0.07;
                }
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let mut cfg_anchor = ReconcilerConfig::default();
        cfg_anchor.duration_normalize = true;
        cfg_anchor.missed_beat_weight = 1.0;
        cfg_anchor.anchor_tempo = true;
        cfg_anchor.anchor_max_drift_bins = 1;
        cfg_anchor.anchor_barline_drift_bins = 2;

        let res_rub = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg_anchor,
        )
        .unwrap();
        let hits = beat_times
            .iter()
            .filter(|&&r| res_rub.beats_sec.iter().any(|&e| (e - r).abs() <= 0.03))
            .count();
        assert_eq!(
            hits,
            beat_times.len(),
            "anchor_tempo must recover all 24 beats across +-35% single-beat rubato (got {hits}/24)"
        );

        // Part B: 3-beat accelerating flurry trap attempting to walk k from bin 24 (0.64s) -> 19 -> 14 -> 12 (0.32s, 2x octave!).
        // Without anchor_tempo, a free ±5-bin chain jumps 12 bins in 3 beats and flips into 2x double-rate.
        // With anchor_tempo (drift <= 1/beat, <= 2/barline), the 3-beat random walk is structurally blocked!
        let mut t_walk = 0.4_f64;
        let mut true_beats_b = Vec::new();
        for _ in 0..24 {
            true_beats_b.push(t_walk);
            t_walk += 0.64;
        }
        let n_fb = ((true_beats_b.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tokb = (n_fb + 1) / 2;
        let mut ev_b = vec![0.0_f32; n_fb * 3];
        for f in 0..n_fb {
            ev_b[f * 3] = 0.985;
            ev_b[f * 3 + 1] = 0.010;
            ev_b[f * 3 + 2] = 0.005;
        }
        let soft_64 = make_soft_ibi(0.64, 0.7);
        let soft_32 = make_soft_ibi(0.32, 0.7);
        let mut ibi_b = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_fb * NUM_IBI_BINS];
        for f in 0..n_fb {
            let t_sec = f as f64 * FRAME_HOP_SEC;
            if t_sec < true_beats_b[8] {
                ibi_b[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_64);
            } else {
                // Bimodal 1x / 2x IBI after beat 8
                for k in 0..NUM_IBI_BINS {
                    ibi_b[f * NUM_IBI_BINS + k] = 0.48 * soft_64[k] + 0.52 * soft_32[k];
                }
            }
        }
        for (k, &bt) in true_beats_b.iter().enumerate() {
            let f = (bt * FRAME_RATE_HZ).round() as usize;
            if f < n_fb {
                if k % 4 == 0 {
                    ev_b[f * 3] = 0.08;
                    ev_b[f * 3 + 1] = 0.12;
                    ev_b[f * 3 + 2] = 0.80;
                } else {
                    ev_b[f * 3] = 0.12;
                    ev_b[f * 3 + 1] = 0.80;
                    ev_b[f * 3 + 2] = 0.08;
                }
            }
            // Add tempting 3-beat stepping stones (0.48 -> 0.36 -> 0.32) right after beat 8 + moderate 2x half-beats thereafter
            if k >= 10 {
                let f_mid = ((bt + 0.32) * FRAME_RATE_HZ).round() as usize;
                if f_mid < n_fb {
                    ev_b[f_mid * 3] = 0.42;
                    ev_b[f_mid * 3 + 1] = 0.52;
                    ev_b[f_mid * 3 + 2] = 0.06;
                }
            }
        }
        // Inject stepping stones at t8 + 0.48, t8 + 0.48 + 0.36, t8 + 0.48 + 0.36 + 0.32 to enable 3-beat octave walk
        for &dt_step in &[0.48_f64, 0.48 + 0.36, 0.48 + 0.36 + 0.32] {
            let f_st = ((true_beats_b[8] + dt_step) * FRAME_RATE_HZ).round() as usize;
            if f_st < n_fb {
                ev_b[f_st * 3] = 0.20;
                ev_b[f_st * 3 + 1] = 0.75;
                ev_b[f_st * 3 + 2] = 0.05;
            }
        }
        let sub_b = vec![0.0_f32; n_fb];
        let mut grp_b = vec![-3.0_f32; n_tokb * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tokb {
            grp_b[tok * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg_b = vec![0.01_f32; n_tokb];

        let mut cfg_no_anchor = cfg_anchor;
        cfg_no_anchor.anchor_tempo = false;
        let res_free = reconcile_dp_core(
            &ev_b, &ibi_b, &sub_b, &grp_b, &chg_b, None, None, n_fb, n_tokb,
            &[], &[], &[], &[], &[], &[], None, &cfg_no_anchor,
        )
        .unwrap();
        let res_anchored = reconcile_dp_core(
            &ev_b, &ibi_b, &sub_b, &grp_b, &chg_b, None, None, n_fb, n_tokb,
            &[], &[], &[], &[], &[], &[], None, &cfg_anchor,
        )
        .unwrap();

        // Check tail IBI (second half of piece): anchor_tempo must stay at ~0.64s (1x), not 0.32s (2x)!
        let tail_med_ibi = |beats: &[f64]| -> f64 {
            let half = beats.len() / 2;
            let mut diffs: Vec<f64> = beats[half..].windows(2).map(|w| w[1] - w[0]).collect();
            diffs.sort_by(|a, b| a.total_cmp(b));
            diffs[diffs.len() / 2]
        };
        let ibi_anchored = tail_med_ibi(&res_anchored.beats_sec);
        let ibi_free = tail_med_ibi(&res_free.beats_sec);
        assert!(
            (0.56..=0.72).contains(&ibi_anchored),
            "anchor_tempo must stay locked to 1x (~0.64s), got tail median IBI {ibi_anchored:.3}s (free={ibi_free:.3}s)"
        );
        assert!(
            res_anchored.beats_sec.len() <= 27,
            "anchor_tempo must not flip to 2x double-rate, got {} beats (free={})",
            res_anchored.beats_sec.len(),
            res_free.beats_sec.len()
        );
    }

    #[test]
    fn test_v070_gated_timing_interventions_core() {
        // 1. Default flags OFF: verify exact equivalence to v4_next baseline semantics
        let n_f = 900usize;
        let n_tok = 450usize;
        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.94;
            ev[f * 3 + 1] = 0.04;
            ev[f * 3 + 2] = 0.02;
        }
        let mut ibi = vec![0.0_f32; n_f * NUM_IBI_BINS];
        let soft_050 = make_soft_ibi(0.50, 0.8);
        for f in 0..n_f {
            ibi[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_050);
        }
        for b in 0..32 {
            let f = 25 + b * 25;
            if f >= n_f {
                break;
            }
            if b % 4 == 0 {
                ev[f * 3] = 0.06;
                ev[f * 3 + 1] = 0.14;
                ev[f * 3 + 2] = 0.80;
            } else {
                ev[f * 3] = 0.08;
                ev[f * 3 + 1] = 0.84;
                ev[f * 3 + 2] = 0.08;
            }
        }
        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for t in 0..n_tok {
            grp[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];

        let cfg_off = ReconcilerConfig::default();
        assert!(!cfg_off.enable_local_rubato_gate);
        assert!(!cfg_off.enable_fermata_gate);
        assert!(!cfg_off.enable_tail_stop);

        // 2. Local rubato gate: steady piece stays non-flexible; rubato piece enables flex & follows rapid accelerando
        let mut p_ev_steady = vec![0.0_f64; n_f];
        for f in 0..n_f {
            p_ev_steady[f] = (ev[f * 3 + 1] as f64).clamp(1e-6, 1.0)
                + (ev[f * 3 + 2] as f64).clamp(1e-6, 1.0);
        }
        let flags_steady = compute_local_flex_flags(&p_ev_steady, &ibi, n_f, &cfg_off);
        assert!(!flags_steady.iter().any(|&x| x));

        // Build rubato test: beat accelerates fast across 0.72s -> 0.50s -> 0.35s (>5 bin jump in middle)
        let rubato_ibis = [
            0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.74, 0.50, 0.34, 0.52, 0.75, 0.48, 0.50, 0.50,
            0.50, 0.50,
        ];
        let n_rf = 600usize;
        let n_rt = 300usize;
        let mut ev_r = vec![0.0_f32; n_rf * 3];
        for f in 0..n_rf {
            ev_r[f * 3] = 0.94;
            ev_r[f * 3 + 1] = 0.04;
            ev_r[f * 3 + 2] = 0.02;
        }
        let mut ibi_r = vec![0.0_f32; n_rf * NUM_IBI_BINS];
        for f in 0..n_rf {
            ibi_r[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_050);
        }
        let mut cur_t = 0.50_f64;
        for (i, &dt) in rubato_ibis.iter().enumerate() {
            cur_t += dt;
            let f = (cur_t * FRAME_RATE_HZ).round() as usize;
            if f >= n_rf {
                break;
            }
            ev_r[f * 3] = 0.06;
            ev_r[f * 3 + 1] = if i % 4 == 0 { 0.14 } else { 0.84 };
            ev_r[f * 3 + 2] = if i % 4 == 0 { 0.80 } else { 0.10 };
            let soft_dt = make_soft_ibi(dt, 0.9);
            let lo = f.saturating_sub(2);
            let hi = (f + 3).min(n_rf);
            for ff in lo..hi {
                ibi_r[ff * NUM_IBI_BINS..(ff + 1) * NUM_IBI_BINS].copy_from_slice(&soft_dt);
            }
        }
        let p_ev_r: Vec<f64> = (0..n_rf)
            .map(|f| (ev_r[f * 3 + 1] as f64).clamp(1e-6, 1.0) + (ev_r[f * 3 + 2] as f64).clamp(1e-6, 1.0))
            .collect();
        let flags_rub = compute_local_flex_flags(&p_ev_r, &ibi_r, n_rf, &cfg_off);
        assert!(
            flags_rub[180..420].iter().any(|&x| x),
            "flex flags must activate in rubato middle passage"
        );
        assert!(
            !flags_rub[0..60].iter().any(|&x| x),
            "opening steady region must stay non-flexible"
        );

        let sub_r = vec![0.0_f32; n_rf];
        let mut grp_r = vec![-3.0_f32; n_rt * NUM_PULSE_GROUPINGS];
        for t in 0..n_rt {
            grp_r[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg_r = vec![0.01_f32; n_rt];
        let mut cfg_rub = cfg_off;
        cfg_rub.enable_local_rubato_gate = true;
        let res_rub = reconcile_dp_core(
            &ev_r, &ibi_r, &sub_r, &grp_r, &chg_r, None, None, n_rf, n_rt,
            &[], &[], &[], &[], &[], &[], None, &cfg_rub,
        )
        .unwrap();
        assert!(res_rub.beats_sec.len() >= 12);

        // 3. Tail stop: suppress weak trailing reverb beat while keeping strong coda beat
        let mut ev_tail = ev.clone();
        // Zero tail after beat 24 (~12.5s = f 625)
        for f in 640..n_f {
            ev_tail[f * 3] = 0.94;
            ev_tail[f * 3 + 1] = 0.04;
            ev_tail[f * 3 + 2] = 0.02;
        }
        // Inject weak noisy false peak at f=675 (delta=50=1.0s) so DP might extend if tail_stop=false
        ev_tail[675 * 3] = 0.42;
        ev_tail[675 * 3 + 1] = 0.50;
        ev_tail[675 * 3 + 2] = 0.08;
        let res_no_stop = reconcile_dp_core(
            &ev_tail, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg_off,
        )
        .unwrap();
        let mut cfg_stop = cfg_off;
        cfg_stop.enable_tail_stop = true;
        let res_stop = reconcile_dp_core(
            &ev_tail, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok,
            &[], &[], &[], &[], &[], &[], None, &cfg_stop,
        )
        .unwrap();
        assert!(
            res_stop.beats_sec.last().copied().unwrap_or(99.0) <= 12.6,
            "tail stop should trim spurious trailing reverb beat, last={:?}",
            res_stop.beats_sec.last()
        );
        assert!(
            res_stop.beats_sec.len() <= res_no_stop.beats_sec.len(),
            "tail stop must not add extra trailing beats"
        );

        // 4. Fermata gate: permit true silent-interior fermata rest (d = 55 frames = 2.2x nominal),
        //    and block false mid-phrase fermata skip when interior beat peak (`p_ev >= 0.45`) is present
        let n_ff = 600usize;
        let n_ft = 300usize;
        let mut ev_f = vec![0.0_f32; n_ff * 3];
        for f in 0..n_ff {
            ev_f[f * 3] = 0.998;
            ev_f[f * 3 + 1] = 0.001;
            ev_f[f * 3 + 2] = 0.001;
        }
        let mut ibi_f = vec![0.0_f32; n_ff * NUM_IBI_BINS];
        for f in 0..n_ff {
            ibi_f[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_050);
        }
        // Inside silent rest [206..249], IBI emission is flat/uncertain
        let unif = 1.0_f32 / (NUM_IBI_BINS as f32);
        for f in 206..250 {
            ibi_f[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].fill(unif);
        }
        // 4/4 bars: downbeats at f=25, 125, 255, 355 (beat 3 of bar 2 at f=200 -> hold/fermata d=55 -> db at f=255)
        let db_fs = [25usize, 125, 255, 355];
        let bt_fs = [25usize, 50, 75, 100, 125, 150, 175, 200, 255, 280, 305, 330, 355, 380, 405, 430];
        for &f in &bt_fs {
            ev_f[f * 3] = 0.05;
            if db_fs.contains(&f) {
                ev_f[f * 3 + 1] = 0.05;
                ev_f[f * 3 + 2] = 0.90;
            } else {
                ev_f[f * 3 + 1] = 0.90;
                ev_f[f * 3 + 2] = 0.05;
            }
        }
        let sub_f = vec![0.0_f32; n_ff];
        let mut grp_f = vec![-3.0_f32; n_ft * NUM_PULSE_GROUPINGS];
        for t in 0..n_ft {
            grp_f[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg_f = vec![0.01_f32; n_ft];
        let mut cfg_fg = cfg_off;
        cfg_fg.enable_fermata_gate = true;
        let res_ferm_silent = reconcile_dp_core(
            &ev_f, &ibi_f, &sub_f, &grp_f, &chg_f, None, None, n_ff, n_ft,
            &[], &[], &[], &[], &[], &[], None, &cfg_fg,
        )
        .unwrap();
        assert!(
            res_ferm_silent.beats_sec.iter().all(|&t| t <= 4.15 || t >= 4.95),
            "true silent fermata should bridge cleanly, beats={:?}",
            res_ferm_silent.beats_sec
        );
        assert!(res_ferm_silent.beats_sec.iter().any(|&t| (t - 4.00).abs() <= 0.1));
        assert!(res_ferm_silent.beats_sec.iter().any(|&t| (t - 5.10).abs() <= 0.1));

        // Now place a clear interior beat peak at f=228 (`p_ev = 0.55 >= 0.45`) with default fermata_cost=4.5:
        // ungated uses fermata skip to avoid 9.0 phase resync at f=255, while gated blocks false fermata & keeps 4.56s!
        let mut ev_f_busy = ev_f.clone();
        ev_f_busy[228 * 3] = 0.45;
        ev_f_busy[228 * 3 + 1] = 0.45;
        ev_f_busy[228 * 3 + 2] = 0.10;
        let res_ferm_ungated = reconcile_dp_core(
            &ev_f_busy, &ibi_f, &sub_f, &grp_f, &chg_f, None, None, n_ff, n_ft,
            &[], &[], &[], &[], &[], &[], None, &cfg_off,
        )
        .unwrap();
        assert!(
            res_ferm_ungated.beats_sec.iter().all(|&t| (t - 4.56).abs() > 0.12),
            "expected ungated baseline to take fermata skip over ambiguous 4.56s beat, beats={:?}",
            res_ferm_ungated.beats_sec
        );
        let res_ferm_busy = reconcile_dp_core(
            &ev_f_busy, &ibi_f, &sub_f, &grp_f, &chg_f, None, None, n_ff, n_ft,
            &[], &[], &[], &[], &[], &[], None, &cfg_fg,
        )
        .unwrap();
        assert!(
            res_ferm_busy.beats_sec.iter().any(|&t| (t - 4.56).abs() <= 0.12),
            "fermata gate must NOT skip interior beat at 4.56s, beats={:?}",
            res_ferm_busy.beats_sec
        );
    }
}

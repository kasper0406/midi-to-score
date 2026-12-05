//! Pure-Rust bounded semi-Markov Viterbi beat & metre reconciler.
//!
//! Mirrors the exact mathematical objective of `scorer/m2/reconciler.py`:
//! - Candidate thinning (<= 2,500 per 5 min) with reserved user-locked slots.
//! - Relative log-odds event scoring (`log p_t^c - log p_t^0`) + downbeat bonus.
//! - 12-bin/octave coarse tempo state (`8..125` frames/beat) reading 49-bin IBI emissions
//!   normalized by training prior + Huber smoothness + 1-bit non-consecutive fermata edges.
//! - Tempo-band-preserving beam pruning (width 16) across half-octave bands.
//! - User override locks (`downbeat`, `beat`, `grouping`, `tempo_scale`) never skipped over.

use std::cmp::Ordering;

pub const FRAME_RATE_HZ: f64 = 50.0;
pub const FRAME_HOP_SEC: f64 = 1.0 / FRAME_RATE_HZ; // 0.02 s
pub const M1_STRIDE: usize = 4;

pub const NUM_IBI_BINS: usize = 49;
pub const IBI_BASE_SEC: f64 = 0.625;
pub const IBI_BINS_PER_OCTAVE: f64 = 12.0;

pub const NUM_PULSE_GROUPINGS: usize = 10;
pub const DP_GROUPINGS: [usize; 7] = [0, 1, 2, 3, 4, 5, 7];
pub const PULSE_GROUPING_BEATS_PER_BAR: [usize; 10] = [2, 3, 4, 2, 3, 4, 1, 5, 8, 4];

pub const MIN_IBI_FRAMES: i32 = 8;
pub const MAX_IBI_FRAMES: i32 = 125;
pub const MAX_FERMATA_FRAMES: i32 = 250;

const RING_SIZE: usize = 512;
const RING_MASK: usize = RING_SIZE - 1;
const NUM_TEMPO_BANDS: usize = 9; // 49 bins / 6 -> 0..=8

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
}

impl Default for ReconcilerConfig {
    fn default() -> Self {
        Self {
            max_candidates_per_5min: 2500,
            beam_width: 24,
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

struct RingSlot {
    entries: Vec<TempEntry>,
    /// Open-addressed hash table: 0 = empty, non-zero = ((state as u32 + 1) << 16) | (entry_idx as u32)
    table: Vec<u32>,
    mask: usize,
}

impl RingSlot {
    fn new() -> Self {
        let cap = 512;
        Self {
            entries: Vec::with_capacity(128),
            table: vec![0u32; cap],
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn hash_state(state: u16, mask: usize) -> usize {
        ((state as usize).wrapping_mul(0x9E37_79B9) >> 4) & mask
    }

    fn rehash(&mut self, new_cap: usize) {
        self.table.resize(new_cap, 0);
        self.table.fill(0);
        self.mask = new_cap - 1;
        for (idx, e) in self.entries.iter().enumerate() {
            let mut pos = Self::hash_state(e.state, self.mask);
            while self.table[pos] != 0 {
                pos = (pos + 1) & self.mask;
            }
            self.table[pos] = ((e.state as u32 + 1) << 16) | (idx as u32);
        }
    }

    #[inline]
    fn insert_max(&mut self, state: u16, score: f64, prev_node_idx: i32) {
        let key_tag = (state as u32 + 1) << 16;
        let mut pos = Self::hash_state(state, self.mask);
        loop {
            let val = self.table[pos];
            if val == 0 {
                if (self.entries.len() + 1) * 2 > self.table.len() {
                    let new_cap = self.table.len() * 2;
                    self.rehash(new_cap);
                    // Re-probe after rehash
                    pos = Self::hash_state(state, self.mask);
                    while self.table[pos] != 0 {
                        pos = (pos + 1) & self.mask;
                    }
                }
                let idx = self.entries.len();
                self.entries.push(TempEntry {
                    state,
                    score,
                    prev_node_idx,
                });
                self.table[pos] = key_tag | (idx as u32);
                return;
            }
            if (val & 0xFFFF_0000) == key_tag {
                let idx = (val & 0xFFFF) as usize;
                if score > self.entries[idx].score {
                    self.entries[idx].score = score;
                    self.entries[idx].prev_node_idx = prev_node_idx;
                }
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline]
    fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            self.table.fill(0);
        }
    }
}

/// Core semi-Markov Viterbi DP reconciler over flat slices.
///
/// Shapes:
/// - `event_probs`: `n_frames * 3`
/// - `ibi_probs`: `n_frames * 49`
/// - `subframe`: `n_frames`
/// - `grp_logits`: `n_tok * 10`
/// - `chg_probs`: `n_tok`
/// - `ibi_prior`: optional `49`
#[allow(clippy::too_many_arguments)]
pub fn reconcile_dp_core<T: FloatElem>(
    event_probs: &[T],
    ibi_probs: &[T],
    subframe: &[T],
    grp_logits: &[T],
    chg_probs: &[T],
    phase_sc: Option<&[T]>,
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

    // 1. Normalized grouping log-probs at 12.5 Hz + mean across piece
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
            locked_time[f] = t; // downbeat lock overrides beat lock time if same frame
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

    // Candidate thinning proportional to duration (<= 2,500 per 5 min)
    let dur_min = ((n_frames as f64 * FRAME_HOP_SEC) / 60.0).max(0.5);
    let max_cands = ((cfg.max_candidates_per_5min as f64) * (dur_min / 5.0))
        .round_ties_even()
        .max(300.0) as usize;

    // 3a. Top event frame in every 160 ms (8-frame) block
    let block_size = 8usize;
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

    // 3c. Trim non-locked candidates if piece exceeds budget
    if num_chosen > max_cands {
        let mut unlocked: Vec<(f64, usize)> = Vec::with_capacity(num_chosen);
        for f in 0..n_frames {
            if chosen[f] && !is_locked_db[f] && !is_locked_beat[f] {
                unlocked.push((p_ev[f], f));
                chosen[f] = false;
            }
        }
        unlocked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let keep_n = max_cands.saturating_sub(num_locked_unique);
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

    // 4. Precompute candidate-indexed log-odds, log-IBI ratios, and lock flags
    let mut lo_beat = Vec::with_capacity(num_c);
    let mut lo_db = Vec::with_capacity(num_c);
    let mut cand_p_ev = Vec::with_capacity(num_c);
    let mut log_ibi_ratio = vec![0.0_f64; num_c * NUM_IBI_BINS];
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
        lo_beat.push((log_p1 - log_p0) * cfg.event_logodds_scale);
        lo_db.push((log_p2 - log_p0) * cfg.event_logodds_scale + cfg.downbeat_bonus);
        cand_p_ev.push(p_ev[f]);

        let ibi_src = f * NUM_IBI_BINS;
        let ibi_dst = ci * NUM_IBI_BINS;
        for k in 0..NUM_IBI_BINS {
            log_ibi_ratio[ibi_dst + k] =
                ibi_probs[ibi_src + k].to_f64().clamp(1e-6, 1.0).ln() - prior_log[k];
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

    // 5. Nominal opening tempo bins from first 30 s IBI mass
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
    let mut bin_order: Vec<usize> = (0..NUM_IBI_BINS).collect();
    bin_order.sort_by(|&a, &b| init_ibi[a].total_cmp(&init_ibi[b]).then_with(|| a.cmp(&b)));
    let mut seed_bins: Vec<usize> = bin_order[NUM_IBI_BINS - 8..]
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
        seed_bins = vec![18, 24, 30];
    }

    // Precompute coarse bin LUT for t_scale == 1.0 and d in [0..=MAX_IBI_FRAMES]
    let mut coarse_bin_lut = [0usize; (MAX_IBI_FRAMES as usize) + 1];
    for d in 0..=(MAX_IBI_FRAMES as usize) {
        coarse_bin_lut[d] = frames_to_coarse_bin(d as i32);
    }
    let mut bin_centers_frames = [0.0_f64; NUM_IBI_BINS];
    for k in 0..NUM_IBI_BINS {
        bin_centers_frames[k] = ibi_bin_center_sec(k) * FRAME_RATE_HZ;
    }

    // 6. Initialize ring buffer & flat DP arena
    let mut ring: Vec<RingSlot> = (0..RING_SIZE).map(|_| RingSlot::new()).collect();
    let mut dp_nodes: Vec<DpNode> = Vec::with_capacity(num_c * cfg.beam_width.min(32));
    let mut cand_node_ranges: Vec<(usize, usize)> = vec![(0, 0); num_c];

    let first_lock_ci = locked_cand_positions.first().copied().unwrap_or(num_c);
    let seed_end_frame = (3.5 * FRAME_RATE_HZ) as usize; // 175

    let seed_candidate = |ci: usize, slot: &mut RingSlot| {
        let f = cand_frames[ci];
        let tok = (n_tok - 1).min(f / M1_STRIDE);
        let tok_base = tok * NUM_PULSE_GROUPINGS;
        let mut single_grp = [0usize; 1];
        let allowed_g: &[usize] = if let Some(g_id) = cand_locked_grp[ci] {
            single_grp[0] = g_id;
            &single_grp
        } else {
            &active_groupings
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
                let base_sc = ev_sc + g_score - time_pen;
                for &k in &seed_bins {
                    let st = encode_state(k, m, phi, 0);
                    slot.insert_max(st, base_sc, -1);
                }
            }
        }
    };

    // Seed early candidates (all have f <= 175, hence ci <= 175 < RING_SIZE)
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

    // Reusable scratch buffers for zero inner-loop heap allocation
    let mut dest_bins: [Vec<(f64, usize, i32, f64)>; NUM_IBI_BINS] =
        std::array::from_fn(|_| Vec::with_capacity(8));
    let mut touched_bins: Vec<usize> = Vec::with_capacity(NUM_IBI_BINS);
    let mut fermata_dests: Vec<(f64, usize, i32)> = Vec::with_capacity(16);
    let mut kept_flags: Vec<bool> = Vec::with_capacity(256);
    let mut ranked: Vec<(f64, u16, usize)> = Vec::with_capacity(256);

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

        // If first_lock_ci was beyond seed_end_frame, inject its seed right before pruning it
        if ci == first_lock_ci && cand_frames[ci] > seed_end_frame {
            seed_candidate(ci, &mut ring[ci & RING_MASK]);
        }

        // Prune dp[ci] and persist surviving beam states into flat `dp_nodes`
        let slot_idx = ci & RING_MASK;
        let node_start = dp_nodes.len();
        {
            let entries = &ring[slot_idx].entries;
            if !entries.is_empty() {
                if entries.len() <= cfg.beam_width {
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
                    for (idx, e) in entries.iter().enumerate() {
                        let (k, m, _, _) = decode_state(e.state);
                        let band = k / 6;
                        if band_best_idx[band] == usize::MAX
                            || e.score > band_best_sc[band]
                            || (e.score == band_best_sc[band] && e.state < band_best_st[band])
                        {
                            band_best_sc[band] = e.score;
                            band_best_st[band] = e.state;
                            band_best_idx[band] = idx;
                        }
                        if m < NUM_PULSE_GROUPINGS
                            && (grp_best_idx[m] == usize::MAX
                                || e.score > grp_best_sc[m]
                                || (e.score == grp_best_sc[m] && e.state < grp_best_st[m]))
                        {
                            grp_best_sc[m] = e.score;
                            grp_best_st[m] = e.state;
                            grp_best_idx[m] = idx;
                        }
                    }

                    kept_flags.clear();
                    kept_flags.resize(entries.len(), false);
                    let mut kept_cnt = 0usize;
                    let mut kept_list: Vec<(u16, usize)> = Vec::with_capacity(cfg.beam_width);
                    let mut band_order: Vec<(f64, u16, usize)> = Vec::with_capacity(NUM_TEMPO_BANDS);
                    for b in 0..NUM_TEMPO_BANDS {
                        if band_best_idx[b] != usize::MAX {
                            band_order.push((band_best_sc[b], band_best_st[b], band_best_idx[b]));
                        }
                    }
                    band_order.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    for &(_, st, idx) in &band_order {
                        if kept_cnt >= cfg.beam_width {
                            break;
                        }
                        if !kept_flags[idx] {
                            kept_flags[idx] = true;
                            kept_list.push((st, idx));
                            kept_cnt += 1;
                        }
                    }
                    let mut grp_order: Vec<(f64, u16, usize)> = Vec::with_capacity(NUM_PULSE_GROUPINGS);
                    for g in 0..NUM_PULSE_GROUPINGS {
                        if grp_best_idx[g] != usize::MAX {
                            grp_order.push((grp_best_sc[g], grp_best_st[g], grp_best_idx[g]));
                        }
                    }
                    grp_order.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    for &(_, st, idx) in &grp_order {
                        if kept_cnt >= cfg.beam_width {
                            break;
                        }
                        if !kept_flags[idx] {
                            kept_flags[idx] = true;
                            kept_list.push((st, idx));
                            kept_cnt += 1;
                        }
                    }

                    if kept_cnt < cfg.beam_width {
                        ranked.clear();
                        for (idx, e) in entries.iter().enumerate() {
                            if !kept_flags[idx] {
                                ranked.push((e.score, e.state, idx));
                            }
                        }
                        ranked.sort_unstable_by(|a, b| {
                            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                        });
                        let need = cfg.beam_width - kept_cnt;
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
        }
        ring[slot_idx].clear();
        let node_end = dp_nodes.len();
        cand_node_ranges[ci] = (node_start, node_end);
        if node_start == node_end {
            continue;
        }

        let f_s = cand_frames[ci];
        let t_scale = cand_tempo_scale[ci];
        let is_unit_scale = (t_scale - 1.0).abs() < 1e-12;
        let max_cj = (num_c - 1).min(next_mandatory_ci);

        // Pre-gather candidate destinations cj > ci within [MIN_IBI_FRAMES, MAX_FERMATA_FRAMES]
        touched_bins.clear();
        fermata_dests.clear();

        let mut cj = ci + 1;
        while cj <= max_cj {
            let f_t = cand_frames[cj];
            let d = (f_t - f_s) as i32;
            if d > MAX_FERMATA_FRAMES {
                break;
            }
            if d >= MIN_IBI_FRAMES {
                let kp = if is_unit_scale && d <= MAX_IBI_FRAMES {
                    coarse_bin_lut[d as usize]
                } else {
                    let d_scaled = (d as f64 * t_scale).round_ties_even() as i32;
                    frames_to_coarse_bin(d_scaled)
                };
                let ev_max = lo_beat[cj].max(lo_db[cj]);
                if d <= MAX_IBI_FRAMES {
                    let ibi_sc = cfg.ibi_weight * log_ibi_ratio[cj * NUM_IBI_BINS + kp];
                    let ph_term = if let Some(ph) = phase_sc {
                        if cfg.phase_weight > 0.0 {
                            let du = d as usize;
                            let f14 = f_s + du / 4;
                            let f12 = f_s + du / 2;
                            let f34 = f_s + (3 * du) / 4;
                            cfg.phase_weight
                                * (ph[f14 * 2].to_f64()
                                    - ph[f12 * 2 + 1].to_f64()
                                    - ph[f34 * 2].to_f64())
                                / 3.0
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let rank_sc = ev_max + ibi_sc + ph_term;
                    if dest_bins[kp].is_empty() {
                        touched_bins.push(kp);
                    }
                    dest_bins[kp].push((rank_sc, cj, d, ph_term));
                } else {
                    fermata_dests.push((ev_max, cj, d));
                }
            }
            cj += 1;
        }

        // Keep top-2 destinations per neighbor bin (plus mandatory lock if in range)
        for &kp in &touched_bins {
            let lst = &mut dest_bins[kp];
            if lst.len() > 2 {
                lst.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| b.2.cmp(&a.2))
                });
                let mut mandatory_item: Option<(f64, usize, i32, f64)> = None;
                if next_mandatory_ci <= max_cj {
                    for &item in &lst[2..] {
                        if item.1 == next_mandatory_ci {
                            mandatory_item = Some(item);
                            break;
                        }
                    }
                }
                lst.truncate(2);
                if let Some(m_item) = mandatory_item {
                    lst.push(m_item);
                }
            }
        }
        if fermata_dests.len() > 2 {
            fermata_dests.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.cmp(&a.2))
            });
            let mut mandatory_f: Option<(f64, usize, i32)> = None;
            if next_mandatory_ci <= max_cj {
                for &item in &fermata_dests[2..] {
                    if item.1 == next_mandatory_ci {
                        mandatory_f = Some(item);
                        break;
                    }
                }
            }
            fermata_dests.truncate(2);
            if let Some(m_item) = mandatory_f {
                fermata_dests.push(m_item);
            }
        }

        // Expand all surviving beam states at `ci`
        let has_grp_locks = !grouping_locks.is_empty();
        for node_idx in node_start..node_end {
            let node = dp_nodes[node_idx];
            let (k, m, phi, fermata_flag) = decode_state(node.state);
            let cur_sc = node.score;
            let prev_idx_i32 = node_idx as i32;
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[m];
            let next_phi = (phi + 1) % bpb;

            // Normal transitions: kp in [k-3, k+3]
            let kp_lo = k.saturating_sub(3);
            let kp_hi = NUM_IBI_BINS.min(k + 4);
            for kp in kp_lo..kp_hi {
                let dests = &dest_bins[kp];
                if dests.is_empty() {
                    continue;
                }
                let smooth_pen =
                    cfg.huber_weight * huber((kp as f64) - (k as f64), cfg.huber_delta_bins);
                for &(_rank, cj_idx, d, ph_term) in dests {
                    let f_t = cand_frames[cj_idx];
                    let tok_t = (n_tok - 1).min(f_t / M1_STRIDE);
                    let tok_base = tok_t * NUM_PULSE_GROUPINGS;
                    let ibi_term = cfg.ibi_weight * log_ibi_ratio[cj_idx * NUM_IBI_BINS + kp];
                    let d_sec = (d as f64) * FRAME_HOP_SEC;
                    let dst_slot = &mut ring[cj_idx & RING_MASK];

                    if next_phi == 0 {
                        let ev_term = lo_db[cj_idx];
                        let mut single_grp = [0usize; 1];
                        let cand_ms: &[usize] = if let Some(g_id) = cand_locked_grp[cj_idx] {
                            single_grp[0] = g_id;
                            &single_grp
                        } else {
                            &active_groupings
                        };
                        for &m_next in cand_ms {
                            if m_next >= NUM_PULSE_GROUPINGS {
                                continue;
                            }
                            let grp_term = cfg.grouping_weight * grp_lp[tok_base + m_next] * d_sec;
                            let chg_pen = if m_next != m {
                                let mut zero_pen = false;
                                if has_grp_locks {
                                    for &(lo_f, hi_f, lg) in grouping_locks {
                                        if lo_f <= f_t && f_t < hi_f && lg == m_next {
                                            zero_pen = true;
                                            break;
                                        }
                                    }
                                }
                                if zero_pen {
                                    0.0
                                } else {
                                    let chg_p = chg_probs[tok_t].to_f64().clamp(1e-5, 1.0 - 1e-5);
                                    cfg.metre_change_cost * (1.0 - 0.20 * chg_p)
                                }
                            } else {
                                0.0
                            };
                            let new_sc = cur_sc + ev_term + ibi_term + grp_term + ph_term
                                - smooth_pen
                                - chg_pen;
                            let new_st = encode_state(kp, m_next, 0, 0);
                            dst_slot.insert_max(new_st, new_sc, prev_idx_i32);
                        }
                    } else {
                        if !cand_is_locked_db[cj_idx] {
                            let ev_term = lo_beat[cj_idx];
                            let grp_term = cfg.grouping_weight * grp_lp[tok_base + m] * d_sec;
                            let new_sc =
                                cur_sc + ev_term + ibi_term + grp_term + ph_term - smooth_pen;
                            let new_st = encode_state(kp, m, next_phi, 0);
                            dst_slot.insert_max(new_st, new_sc, prev_idx_i32);
                        }
                        // Penalized bar-phase resync (recovers downbeat phase after a beat slip without switching metre;
                        // requires phi >= 1 so consecutive 1-beat bars are never emitted under multi-beat metres)
                        if phi >= 1 && cfg.phase_resync_cost < 1e8 {
                            let m_resync = cand_locked_grp[cj_idx].unwrap_or(m);
                            let ev_term = lo_db[cj_idx];
                            let grp_term =
                                cfg.grouping_weight * grp_lp[tok_base + m_resync] * d_sec;
                            let new_sc = cur_sc + ev_term + ibi_term + grp_term + ph_term
                                - smooth_pen
                                - cfg.phase_resync_cost;
                            let new_st = encode_state(kp, m_resync, 0, 0);
                            dst_slot.insert_max(new_st, new_sc, prev_idx_i32);
                        }
                    }
                }
            }

            // Non-consecutive fermata edges (1.25x..2.55x nominal IBI, covering both <=MAX_IBI_FRAMES
            // bins beyond k+3 and >MAX_IBI_FRAMES fermata destinations!)
            if fermata_flag == 0 {
                let nom_d = bin_centers_frames[k];
                let d_lo = 1.25 * nom_d;
                let d_hi = 2.55 * nom_d;
                let fk_lo = NUM_IBI_BINS.min(k + 4);
                let fk_hi = NUM_IBI_BINS.min(k + 18);
                for kp_f in fk_lo..fk_hi {
                    let f_dests_k = &dest_bins[kp_f];
                    if f_dests_k.is_empty() {
                        continue;
                    }
                    for &(_rank, cj_idx, d, _ph) in f_dests_k {
                        let d_f = d as f64;
                        if d_f < d_lo || d_f > d_hi {
                            continue;
                        }
                        if cand_is_locked_db[cj_idx] && next_phi != 0 {
                            continue;
                        }
                        let m_next_f = if next_phi == 0 {
                            cand_locked_grp[cj_idx].unwrap_or(m)
                        } else {
                            m
                        };
                        let ev_term = if next_phi == 0 {
                            lo_db[cj_idx]
                        } else {
                            lo_beat[cj_idx]
                        };
                        let new_sc = cur_sc + ev_term - cfg.fermata_cost;
                        let new_st = encode_state(k, m_next_f, next_phi, 1);
                        ring[cj_idx & RING_MASK].insert_max(new_st, new_sc, prev_idx_i32);
                    }
                }
                for &(_ev_m, cj_idx, d) in &fermata_dests {
                    let d_f = d as f64;
                    if d_f < d_lo || d_f > d_hi {
                        continue;
                    }
                    if cand_is_locked_db[cj_idx] && next_phi != 0 {
                        continue;
                    }
                    let m_next_f = if next_phi == 0 {
                        cand_locked_grp[cj_idx].unwrap_or(m)
                    } else {
                        m
                    };
                    let ev_term = if next_phi == 0 {
                        lo_db[cj_idx]
                    } else {
                        lo_beat[cj_idx]
                    };
                    let new_sc = cur_sc + ev_term - cfg.fermata_cost;
                    let new_st = encode_state(k, m_next_f, next_phi, 1);
                    ring[cj_idx & RING_MASK].insert_max(new_st, new_sc, prev_idx_i32);
                }
            }
        }

        for &kp in &touched_bins {
            dest_bins[kp].clear();
        }
    }

    // 8. Pick best terminal state across trailing candidates (>= last user lock)
    let last_lock_ci = locked_cand_positions.last().copied().unwrap_or(0);
    let end_min_frame = n_frames.saturating_sub((4.0 * FRAME_RATE_HZ) as usize);
    let mut best_end_sc = -1e18_f64;
    let mut best_end_ci: isize = -1;
    let mut best_end_node_idx: i32 = -1;

    for ci in (last_lock_ci..num_c).rev() {
        if cand_frames[ci] < end_min_frame && ci > last_lock_ci && best_end_ci >= 0 {
            break;
        }
        let (start, end) = cand_node_ranges[ci];
        let tail_pen = 0.02 * ((n_frames - cand_frames[ci]) as f64 / FRAME_RATE_HZ);
        for node_idx in start..end {
            let tot = dp_nodes[node_idx].score - tail_pen;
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

    // 9. Backtrack optimal path using candidate indices
    // Note: each node doesn't store its `ci`, so we look up `ci` or store `(ci, state)`?
    // Wait: we can map `node_idx` -> `ci` OR even simpler: add `ci: u32` to `DpNode` (or binary search `cand_node_ranges`)!
    // Storing `ci: u32` in `DpNode` makes backtracking pure O(num_beats) with zero searches!
    // Let's binary-search `cand_node_ranges` or wait — let's check: `cand_node_ranges` is sorted!
    // Actually, binary search over 2,500 items 600 times is ~600 * 11 comparisons (< 10 us), OR we can just
    // add `ci` to `DpNode`? Keeping `DpNode` compact (16 bytes) is great, and binary search in
    // `cand_node_ranges` takes < 5 microseconds! Let's do binary search on `cand_node_ranges`.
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
    let mut beats_sec = Vec::with_capacity(n_beats);
    let mut downbeat_indices = Vec::with_capacity(n_beats / 3 + 1);
    let mut bar_groupings = Vec::with_capacity(n_beats / 3 + 1);
    let mut beat_confs = Vec::with_capacity(n_beats);

    for (b_idx, &(ci, st)) in path_rev.iter().enumerate() {
        let (_k, m, phi, _ff) = decode_state(st);
        beats_sec.push(cand_times[ci]);
        beat_confs.push(cand_p_ev[ci]);
        if phi == 0 {
            downbeat_indices.push(b_idx);
            bar_groupings.push(m);
        }
    }

    if downbeat_indices.is_empty() && !beats_sec.is_empty() {
        let (_, m0, _, _) = decode_state(path_rev[0].1);
        downbeat_indices.push(0);
        bar_groupings.push(m0);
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

    #[test]
    fn test_clean_4_4_smoke() {
        let ibi_sec = 0.5_f64;
        let num_beats = 24usize;
        let dur_sec = (num_beats + 2) as f64 * ibi_sec;
        let n_f = (dur_sec * FRAME_RATE_HZ).round() as usize;
        let n_tok = (n_f + M1_STRIDE - 1) / M1_STRIDE;

        let mut ev = vec![0.0_f32; n_f * 3];
        for f in 0..n_f {
            ev[f * 3] = 0.985;
            ev[f * 3 + 1] = 0.010;
            ev[f * 3 + 2] = 0.005;
        }
        let sub = vec![0.0_f32; n_f];
        let mut ibi = vec![1.0_f32 / (NUM_IBI_BINS as f32); n_f * NUM_IBI_BINS];

        // Soft target at 0.5s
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

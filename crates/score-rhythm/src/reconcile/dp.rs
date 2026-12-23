//! Bounded semi-Markov Viterbi beat & metre DP kernel.
//!
//! Absorbed from `scorer/rust_reconciler/src/core.rs` and wired directly to
//! `score-domain` constants and numeric primitives.

use std::cmp::Ordering;

use score_domain::numeric::round_ties_even;
use score_domain::vocabulary::{
    ibi_bin_centers_f32, FRAME_HOP_SEC, FRAME_RATE_HZ, IBI_BASE_SEC, IBI_BINS_PER_OCTAVE,
    NUM_IBI_BINS, NUM_PULSE_GROUPINGS, PULSE_GROUPING_BEATS_PER_BAR, PULSE_GROUPING_IS_COMPOUND,
};

use super::config::{
    build_missed_beat_prefix, compute_tok_stride, frames_to_coarse_bin, huber, log_softmax_rows,
    FloatElem, ReconcilerConfig, ReconcilerError, COARSE_BRIDGE_BLOCK, DP_GROUPINGS,
    MAX_FERMATA_FRAMES, MAX_IBI_FRAMES, MIN_IBI_FRAMES, TAIL_SCAN_LOOKBACK_SEC,
    TAIL_STOP_BONUS_PER_SEC, TAIL_STOP_MISS_WEIGHT, TAIL_STOP_SILENT_MASS,
};

// MAX_FERMATA_FRAMES = 250 < 256 and seed_end_frame = 250 < 256 -> zero ring collisions.
const RING_SIZE: usize = 256;
const RING_MASK: usize = RING_SIZE - 1;
const NUM_TEMPO_BANDS: usize = 9; // 49 bins / 6 -> 0..=8
const MAX_STATE_ID: usize = NUM_IBI_BINS * NUM_PULSE_GROUPINGS * 8 * 2; // 7840

#[derive(Clone, Debug)]
pub struct ReconcileDpOutput {
    pub beats_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
    pub bar_groupings: Vec<usize>,
    pub beat_confs: Vec<f64>,
    pub dp_score: f64,
    pub num_candidates: usize,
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

/// Exact `bpb`-state Viterbi over the decoded beat sequence for global bar-phase alignment.
pub fn align_global_bar_phase(
    path_ci: &[usize],
    path_m: &[usize],
    orig_phi: &[usize],
    lo_beat: &[f64],
    lo_db: &[f64],
    cand_is_locked_db: &[bool],
    phase_resync_cost: f64,
) -> Option<(Vec<usize>, f64)> {
    align_global_bar_phase_inner(
        path_ci,
        path_m,
        orig_phi,
        lo_beat,
        lo_db,
        cand_is_locked_db,
        None,
        phase_resync_cost,
    )
}

#[allow(clippy::too_many_arguments)]
fn align_global_bar_phase_inner(
    path_ci: &[usize],
    path_m: &[usize],
    orig_phi: &[usize],
    lo_beat: &[f64],
    lo_db: &[f64],
    cand_is_locked_db: &[bool],
    cand_locked_grp: Option<&[Option<usize>]>,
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
                     cur_locked_db: bool,
                     cur_locked_grp: Option<usize>|
     -> Option<f64> {
        let bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev] as usize;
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
            } else if prev_phi >= 1 || cur_locked_db || cur_locked_grp.is_some() {
                Some(phase_resync_cost.min(9.0))
            } else {
                None
            }
        } else {
            None
        }
    };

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
                cand_locked_grp.and_then(|g| g[ci]),
            ) {
                let ev_sc = if p_cur == 0 { lo_db[ci] } else { lo_beat[ci] };
                orig_sc += ev_sc - pen;
            } else {
                orig_sc = NEG_INF;
                break;
            }
        }
    }

    let bpb0 = PULSE_GROUPING_BEATS_PER_BAR[path_m[0]] as usize;
    let ci0 = path_ci[0];
    for phi in 0..bpb0 {
        if cand_is_locked_db[ci0] && phi != 0 {
            continue;
        }
        prev_dp[phi] = if phi == 0 { lo_db[ci0] } else { lo_beat[ci0] };
    }

    for b in 1..n_beats {
        cur_dp.fill(NEG_INF);
        let ci = path_ci[b];
        let m_prev = path_m[b - 1];
        let m_cur = path_m[b];
        let bpb_prev = PULSE_GROUPING_BEATS_PER_BAR[m_prev] as usize;
        let bpb_cur = PULSE_GROUPING_BEATS_PER_BAR[m_cur] as usize;
        let locked = cand_is_locked_db[ci];
        let cur_lg = cand_locked_grp.and_then(|g| g[ci]);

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
                if let Some(pen) = trans_pen(m_prev, m_cur, prev_phi, phi, locked, cur_lg) {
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

    let last_bpb = PULSE_GROUPING_BEATS_PER_BAR[path_m[n_beats - 1]] as usize;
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

#[inline(always)]
fn push_fermata_dest(
    dest: &DestItem,
    item: &BeamItem,
    d_lo: f64,
    d_hi: f64,
    t_scale: f64,
    fermata_cost: f64,
    cand_is_locked_db: &[bool],
    cand_tempo_scale: &[f64],
    cand_locked_grp: &[Option<usize>],
    lo_db: &[f64],
    lo_beat: &[f64],
    ring: &mut [Vec<TempEntry>],
) {
    let d_f = dest.d as f64;
    if d_f < d_lo || d_f > d_hi {
        return;
    }
    let cj_idx = dest.cj;
    if cand_is_locked_db[cj_idx] && item.next_phi != 0 {
        return;
    }
    let t_scale_t = cand_tempo_scale[cj_idx];
    let k_f_st = if (t_scale_t - t_scale).abs() > 1e-6 && t_scale > 0.0 && t_scale_t > 0.0 {
        let sh = round_ties_even(IBI_BINS_PER_OCTAVE * (t_scale / t_scale_t).log2()) as isize;
        (item.k as isize + sh).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
    } else {
        item.k
    };
    let (phi_next_f, m_next_f, ev_term) = if item.next_phi == 0 {
        (0usize, cand_locked_grp[cj_idx].unwrap_or(item.m), lo_db[cj_idx])
    } else if let Some(lg) = cand_locked_grp[cj_idx] {
        if lg != item.m {
            (0usize, lg, lo_db[cj_idx])
        } else {
            (item.next_phi, item.m, lo_beat[cj_idx])
        }
    } else {
        (item.next_phi, item.m, lo_beat[cj_idx])
    };
    ring[cj_idx & RING_MASK].push(TempEntry {
        state: encode_state(k_f_st, m_next_f, phi_next_f, 1),
        score: (item.score + ev_term) - fermata_cost - dest.miss_pen,
        prev_node_idx: item.prev_idx,
    });
}

/// Core semi-Markov Viterbi DP reconciler over flat slices.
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
) -> Result<ReconcileDpOutput, ReconcilerError> {
    reconcile_dp_core_with_ref(
        event_probs,
        ibi_probs,
        subframe,
        grp_logits,
        chg_probs,
        phase_sc,
        subbeat_probs,
        n_frames,
        n_tok,
        locked_db_frames,
        locked_db_times,
        locked_beat_frames,
        locked_beat_times,
        grouping_locks,
        tempo_scale_locks,
        ibi_prior,
        cfg,
        None,
        None,
        None,
    )
}

/// Core semi-Markov Viterbi DP reconciler with optional peaked-IBI local reference tempo guidance.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconcile_dp_core_with_ref<T: FloatElem>(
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
    ref_ibi_bin_per_frame: Option<&[f32]>,
    ref_start_frame: Option<usize>,
    grouping_spans_sec: Option<&[(f64, f64, usize)]>,
) -> Result<ReconcileDpOutput, ReconcilerError> {
    if event_probs.len() != n_frames * 3 {
        return Err(ReconcilerError::InvalidShape("event_probs shape mismatch".into()));
    }
    if ibi_probs.len() != n_frames * NUM_IBI_BINS {
        return Err(ReconcilerError::InvalidShape("ibi_probs shape mismatch".into()));
    }
    if subframe.len() != n_frames {
        return Err(ReconcilerError::InvalidShape("subframe shape mismatch".into()));
    }
    if grp_logits.len() != n_tok * NUM_PULSE_GROUPINGS {
        return Err(ReconcilerError::InvalidShape("grp_logits shape mismatch".into()));
    }
    if chg_probs.len() != n_tok && chg_probs.len() != n_frames {
        return Err(ReconcilerError::InvalidShape("chg_probs shape mismatch".into()));
    }
    if let Some(ph) = phase_sc {
        if ph.len() != n_frames * 2 {
            return Err(ReconcilerError::InvalidShape("phase_sc shape mismatch".into()));
        }
    }
    if let Some(sb) = subbeat_probs {
        if sb.len() != n_frames {
            return Err(ReconcilerError::InvalidShape("subbeat_probs shape mismatch".into()));
        }
    }
    if locked_db_frames.len() != locked_db_times.len() {
        return Err(ReconcilerError::InvalidShape("locked_db length mismatch".into()));
    }
    if locked_beat_frames.len() != locked_beat_times.len() {
        return Err(ReconcilerError::InvalidShape("locked_beat length mismatch".into()));
    }
    if let Some(pr) = ibi_prior {
        if pr.len() != NUM_IBI_BINS {
            return Err(ReconcilerError::InvalidShape("ibi_prior length mismatch".into()));
        }
    }
    if let Some(rk) = ref_ibi_bin_per_frame {
        if rk.len() != n_frames {
            return Err(ReconcilerError::InvalidShape(
                "ref_ibi_bin_per_frame shape mismatch".into(),
            ));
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

    let tok_stride = compute_tok_stride(n_frames, n_tok);
    let chg_is_frame_rate = chg_probs.len() == n_frames && n_tok != n_frames;
    let block_size = cfg.candidate_block_size.max(1);
    let beam_width = cfg.beam_width.max(1);
    let tb_min = cfg.tempo_band_min_bin.min(NUM_IBI_BINS - 1);
    let tb_max = cfg.tempo_band_max_bin.min(NUM_IBI_BINS - 1);
    if tb_min > tb_max {
        return Err(ReconcilerError::InvalidArgument(
            "tempo_band_min_bin must be <= tempo_band_max_bin".into(),
        ));
    }
    let has_tempo_band = tb_min > 0 || tb_max < NUM_IBI_BINS - 1;

    let has_grp_locks =
        !grouping_locks.is_empty() || grouping_spans_sec.is_some_and(|s| !s.is_empty());

    // 1. Normalized grouping log-probs at dynamic token rate + soft piece prior when unlocked
    let (mut grp_lp, mean_grp) = log_softmax_rows(grp_logits, n_tok, NUM_PULSE_GROUPINGS);
    if !has_grp_locks {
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

    let mut active_groupings: Vec<usize> = DP_GROUPINGS.to_vec();
    for &(_, _, lg) in grouping_locks {
        if lg < NUM_PULSE_GROUPINGS && !active_groupings.contains(&lg) {
            active_groupings.push(lg);
        }
    }
    if let Some(g_spans) = grouping_spans_sec {
        for &(_, _, lg) in g_spans {
            if lg < NUM_PULSE_GROUPINGS && !active_groupings.contains(&lg) {
                active_groupings.push(lg);
            }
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
        prior_log.fill(-(NUM_IBI_BINS as f64).ln());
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

    let has_ref_guidance = ref_ibi_bin_per_frame.is_some();
    let max_tscale = tempo_scale_locks
        .iter()
        .map(|&(_, _, sc)| if sc.is_finite() && sc > 0.0 { sc } else { 1.0 })
        .fold(1.0_f64, f64::max);
    let cand_scale = if has_ref_guidance && max_tscale > 1.25 {
        (2.0 * max_tscale).min(6.0)
    } else {
        1.0
    };
    let eff_block_size = if has_ref_guidance && max_tscale > 1.25 {
        (block_size / 2).max(1)
    } else {
        block_size
    };
    let dur_min = ((n_frames as f64 * FRAME_HOP_SEC) / 60.0).max(0.5);
    let max_cands = round_ties_even((cfg.max_candidates_per_5min as f64) * cand_scale * (dur_min / 5.0))
        .max(300.0) as usize;

    // 3a. Top event frame in every `eff_block_size` block
    for start in (0..n_frames).step_by(eff_block_size) {
        let end = (start + eff_block_size).min(n_frames);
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

    // 3c. Trim non-locked candidates if piece exceeds budget, protecting coarse bridges
    if num_chosen > max_cands {
        let mut protected = vec![false; n_frames];
        let mut num_protected = 0usize;
        for f in 0..n_frames {
            if is_locked_db[f] || is_locked_beat[f] {
                protected[f] = true;
                num_protected += 1;
            }
        }
        let eff_bridge_block = if has_ref_guidance && max_tscale > 1.25 {
            ((COARSE_BRIDGE_BLOCK as f64) / max_tscale.min(3.5))
                .round()
                .clamp(4.0, COARSE_BRIDGE_BLOCK as f64) as usize
        } else {
            COARSE_BRIDGE_BLOCK
        };
        let num_coarse_blocks = (n_frames + eff_bridge_block - 1) / eff_bridge_block;
        if num_protected + num_coarse_blocks <= max_cands {
            for start in (0..n_frames).step_by(eff_bridge_block) {
                let end = (start + eff_bridge_block).min(n_frames);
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

    // 4. Precompute candidate-indexed quantities
    let mut lo_beat = Vec::with_capacity(num_c);
    let mut lo_db = Vec::with_capacity(num_c);
    let mut cand_ev_max = Vec::with_capacity(num_c);
    let mut cand_p_ev = Vec::with_capacity(num_c);
    let mut cand_tok = Vec::with_capacity(num_c);
    let mut cand_chg_p = Vec::with_capacity(num_c);
    let mut cand_chg_pen_base = Vec::with_capacity(num_c);
    let mut weighted_ibi = vec![0.0_f64; num_c * NUM_IBI_BINS];
    let mut cand_is_locked_db = Vec::with_capacity(num_c);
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
        let chg_idx = if chg_is_frame_rate { f } else { tok_t };
        let chg_p_raw = chg_probs[chg_idx].to_f64();
        let chg_p = chg_p_raw.clamp(1e-5, 1.0 - 1e-5);
        cand_chg_p.push(chg_p_raw);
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
        if db || bt {
            locked_cand_positions.push(ci);
        }

        let mut g_override = None;
        if let Some(g_spans) = grouping_spans_sec {
            let bt = cand_times[ci];
            for &(t0, t1, g_id) in g_spans {
                if t0 - 0.03 <= bt && bt < t1 - 0.03 {
                    g_override = Some(g_id);
                    break;
                }
            }
        } else {
            for &(lo_f, hi_f, g_id) in grouping_locks {
                if lo_f <= f && f < hi_f {
                    g_override = Some(g_id);
                    break;
                }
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

    let mut frame_tempo_scale = vec![1.0_f64; n_frames];
    let mut frame_tempo_set = vec![false; n_frames];
    for &(lo_f, hi_f, sc) in tempo_scale_locks {
        let lo = lo_f.min(n_frames);
        let hi = hi_f.min(n_frames);
        for f in lo..hi {
            if !frame_tempo_set[f] {
                frame_tempo_scale[f] = sc;
                frame_tempo_set[f] = true;
            }
        }
    }

    let max_delta = cfg.max_ibi_delta_bins.clamp(1, NUM_IBI_BINS - 1);
    let use_subbeat = subbeat_probs.is_some() && cfg.subbeat_weight > 0.0;

    let mut smooth_lut = [0.0_f64; NUM_IBI_BINS];
    for (dk, slot) in smooth_lut.iter_mut().enumerate() {
        *slot = cfg.huber_weight * huber(dk as f64, cfg.huber_delta_bins);
    }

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

    let use_missed_beat = cfg.missed_beat_weight > 0.0;
    let cs_miss = if use_missed_beat {
        build_missed_beat_prefix(&p_ev, subbeat_probs)
    } else {
        Vec::new()
    };
    let anchor_max_drift = cfg.anchor_max_drift_bins.min(max_delta);
    let anchor_barline_drift = cfg
        .anchor_barline_drift_bins
        .min(max_delta)
        .max(anchor_max_drift);

    let mut cs_ev_excess = vec![0.0_f64; n_frames + 1];
    let mut ex_acc = 0.0_f64;
    for f in 0..n_frames {
        ex_acc += (p_ev[f] - TAIL_STOP_SILENT_MASS).max(0.0);
        cs_ev_excess[f + 1] = ex_acc;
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

    let (seed_k_lo, seed_k_hi) = if has_tempo_band {
        (tb_min, tb_max)
    } else {
        (0, NUM_IBI_BINS - 1)
    };
    let t_sc0 = cand_tempo_scale[0];
    let seed_ibi_shift: isize = if (t_sc0 - 1.0).abs() > 1e-12 && t_sc0 > 0.0 {
        round_ties_even(IBI_BINS_PER_OCTAVE * t_sc0.log2()) as isize
    } else {
        0
    };
    let init_ibi_phys = |b: usize| -> f64 {
        let k_ibi = b as isize + seed_ibi_shift;
        if k_ibi < 0 || k_ibi >= NUM_IBI_BINS as isize {
            0.0
        } else {
            init_ibi[k_ibi as usize]
        }
    };

    let mut bin_order: Vec<usize> = (seed_k_lo..=seed_k_hi)
        .filter(|&b| {
            let k_ibi = b as isize + seed_ibi_shift;
            k_ibi >= 0 && k_ibi < NUM_IBI_BINS as isize
        })
        .collect();
    if bin_order.is_empty() {
        bin_order = (seed_k_lo..=seed_k_hi).collect();
    }
    bin_order.sort_by(|&a, &b| init_ibi_phys(a).total_cmp(&init_ibi_phys(b)).then_with(|| a.cmp(&b)));
    let take_start = bin_order.len().saturating_sub(8);
    let bin_centers_sec = ibi_bin_centers_f32();
    let mut seed_bins: Vec<usize> = bin_order[take_start..]
        .iter()
        .copied()
        .filter(|&b| {
            let frames = round_ties_even((bin_centers_sec[b] as f64) * FRAME_RATE_HZ) as i32;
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
    if let Some(ref_k_arr) = ref_ibi_bin_per_frame {
        let probe_f = ref_start_frame.unwrap_or(cand_frames[0]).min(n_frames - 1);
        let k_tgt0 = ref_k_arr[probe_f] as f64;
        if k_tgt0.is_finite() {
            let base_k = round_ties_even(k_tgt0) as isize;
            for delta in [-2isize, -1, 0, 1, 2] {
                let k_cand = base_k + delta;
                if k_cand >= (seed_k_lo as isize) && k_cand <= (seed_k_hi as isize) {
                    let ku = k_cand as usize;
                    let frames = round_ties_even((bin_centers_sec[ku] as f64) * FRAME_RATE_HZ) as i32;
                    if (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&frames) {
                        seed_bins.push(ku);
                    }
                }
            }
            seed_bins.sort_unstable();
            seed_bins.dedup();
        }
    }

    let mut tap_seed_bins_at_first_lock: Vec<usize> = Vec::new();
    if locked_cand_positions.len() >= 2 {
        let p0 = locked_cand_positions[0];
        let p1 = locked_cand_positions[1];
        if cand_frames[p0] <= (30.0 * FRAME_RATE_HZ) as usize {
            let d_01 = (cand_frames[p1] - cand_frames[p0]) as i32;
            let t_sc_p0 = cand_tempo_scale[p0];
            let seed_rebase_p0: isize =
                if (t_sc_p0 - t_sc0).abs() > 1e-6 && t_sc0 > 0.0 && t_sc_p0 > 0.0 {
                    round_ties_even(IBI_BINS_PER_OCTAVE * (t_sc0 / t_sc_p0).log2()) as isize
                } else {
                    0
                };
            let unrebase = -seed_rebase_p0;
            let already_reachable = if (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&d_01) {
                let k_01 = frames_to_coarse_bin(d_01);
                seed_bins.iter().any(|&sb| {
                    let sb_p0 =
                        (sb as isize + seed_rebase_p0).clamp(0, (NUM_IBI_BINS - 1) as isize) as usize;
                    sb_p0.abs_diff(k_01) <= max_delta
                })
            } else if d_01 > MAX_IBI_FRAMES {
                [2i32, 3, 4].iter().any(|&div| {
                    let d_step = round_ties_even((d_01 as f64) / (div as f64)) as i32;
                    (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&d_step) && {
                        let k_step = frames_to_coarse_bin(d_step);
                        seed_bins.iter().any(|&sb| {
                            let sb_p0 = (sb as isize + seed_rebase_p0)
                                .clamp(0, (NUM_IBI_BINS - 1) as isize)
                                as usize;
                            sb_p0.abs_diff(k_step) <= max_delta
                        })
                    }
                })
            } else {
                true
            };
            if !already_reachable {
                for div in [1i32, 2, 3, 4] {
                    let d_step = round_ties_even((d_01 as f64) / (div as f64)) as i32;
                    if (MIN_IBI_FRAMES..=MAX_IBI_FRAMES).contains(&d_step) {
                        let k_at_p0 = frames_to_coarse_bin(d_step);
                        if (seed_k_lo..=seed_k_hi).contains(&k_at_p0) {
                            tap_seed_bins_at_first_lock.push(k_at_p0);
                            let k_raw = (k_at_p0 as isize + unrebase)
                                .clamp(seed_k_lo as isize, seed_k_hi as isize)
                                as usize;
                            seed_bins.push(k_raw);
                        }
                    }
                }
                seed_bins.sort_unstable();
                seed_bins.dedup();
                tap_seed_bins_at_first_lock.sort_unstable();
                tap_seed_bins_at_first_lock.dedup();
            }
        }
    }

    let mut coarse_bin_lut = [0usize; (MAX_IBI_FRAMES as usize) + 1];
    for d in 0..=(MAX_IBI_FRAMES as usize) {
        coarse_bin_lut[d] = frames_to_coarse_bin(d as i32);
    }
    let mut bin_centers_frames = [0.0_f64; NUM_IBI_BINS];
    for k in 0..NUM_IBI_BINS {
        bin_centers_frames[k] = (bin_centers_sec[k] as f64) * FRAME_RATE_HZ;
    }

    // 6. Initialize push-only ring buckets, single L1-resident dedup table, & flat DP arena
    let mut ring: Vec<Vec<TempEntry>> = (0..RING_SIZE).map(|_| Vec::with_capacity(128)).collect();
    let mut state_to_idx = vec![u16::MAX; MAX_STATE_ID];
    let mut dedup: Vec<TempEntry> = Vec::with_capacity(256);
    let mut dp_nodes: Vec<DpNode> = Vec::with_capacity(num_c * beam_width.min(36));
    let mut cand_node_ranges: Vec<(usize, usize)> = vec![(0, 0); num_c];

    let first_lock_ci = locked_cand_positions.first().copied().unwrap_or(num_c);
    let mut seed_end_frame = (5.0 * FRAME_RATE_HZ) as usize;
    if let (Some(rsf), Some(ref_k_arr)) = (ref_start_frame, ref_ibi_bin_per_frame) {
        let probe = rsf.min(n_frames - 1);
        if ref_k_arr[probe].is_finite() {
            let ref_window_end = rsf.saturating_add((1.0 * FRAME_RATE_HZ) as usize);
            seed_end_frame = seed_end_frame.min(ref_window_end);
        }
    }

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
            round_ties_even(IBI_BINS_PER_OCTAVE * (t_sc0 / t_sci).log2()) as isize
        } else {
            0
        };
        let time_pen = 0.02 * (f as f64 / FRAME_RATE_HZ);
        for &m in allowed_g {
            if m >= NUM_PULSE_GROUPINGS {
                continue;
            }
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[m] as usize;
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
                    slot.push(TempEntry {
                        state: encode_state(k, m, phi, 0),
                        score: base_sc,
                        prev_node_idx: -1,
                    });
                }
            }
        }
    };

    for ci in 0..num_c {
        if ci > first_lock_ci {
            break;
        }
        if cand_frames[ci] > seed_end_frame {
            continue;
        }
        seed_candidate(ci, &mut ring[ci & RING_MASK]);
    }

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
    for (k, mask_slot) in ferm_range_masks.iter_mut().enumerate() {
        let lo = NUM_IBI_BINS.min(k + 4);
        let hi = NUM_IBI_BINS.min(k + 18);
        if lo < hi {
            *mask_slot = (((1u64 << (hi - lo)) - 1) << lo) & ALL_49_MASK;
        }
    }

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

        if ci == first_lock_ci && cand_frames[ci] > seed_end_frame && ring[ci & RING_MASK].is_empty() {
            seed_candidate(ci, &mut ring[ci & RING_MASK]);
        }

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

                if ci == first_lock_ci && !tap_seed_bins_at_first_lock.is_empty() {
                    for &k_tap in &tap_seed_bins_at_first_lock {
                        if kept_cnt >= beam_width {
                            break;
                        }
                        let mut best_sc = f64::NEG_INFINITY;
                        let mut best_st = u16::MAX;
                        let mut best_idx = usize::MAX;
                        for (idx, e) in entries.iter().enumerate() {
                            let (k, _, _, _) = decode_state(e.state);
                            if k == k_tap
                                && (best_idx == usize::MAX
                                    || e.score > best_sc
                                    || (e.score == best_sc && e.state < best_st))
                            {
                                best_sc = e.score;
                                best_st = e.state;
                                best_idx = idx;
                            }
                        }
                        if best_idx != usize::MAX && !kept_flags[best_idx] {
                            kept_flags[best_idx] = true;
                            kept_list.push((best_st, best_idx));
                            kept_cnt += 1;
                        }
                    }
                }

                band_order.clear();
                for b in 0..NUM_TEMPO_BANDS {
                    if band_best_idx[b] != usize::MAX {
                        band_order.push((band_best_sc[b], band_best_st[b], band_best_idx[b]));
                    }
                }
                band_order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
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

                if kept_cnt < beam_width {
                    phi_order.clear();
                    let n_lead = grp_order.len().min(2);
                    for &(_, _, _, g) in &grp_order[..n_lead] {
                        let bpb = PULSE_GROUPING_BEATS_PER_BAR[g] as usize;
                        for phi in 0..bpb {
                            let gp_slot = g * 8 + phi;
                            let idx = gp_best_idx[gp_slot];
                            if idx != usize::MAX && !kept_flags[idx] {
                                phi_order.push((gp_best_sc[gp_slot], gp_best_st[gp_slot], idx));
                            }
                        }
                    }
                    phi_order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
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

        beam_items.clear();
        let mut k_mask: u64 = 0;
        let mut ferm_kp_mask: u64 = 0;
        let mut any_non_fermata = false;
        for (node_idx, node) in dp_nodes.iter().enumerate().take(node_end).skip(node_start) {
            let (k, m, phi, ff) = decode_state(node.state);
            k_mask |= 1u64 << k;
            if ff == 0 {
                any_non_fermata = true;
                ferm_kp_mask |= ferm_range_masks[k];
            }
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[m] as usize;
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

        let mut norm_kp_mask = k_mask;
        for shift in 1..=max_delta {
            norm_kp_mask |= (k_mask << shift) | (k_mask >> shift);
        }
        norm_kp_mask &= ALL_49_MASK;
        let gather_kp_mask = norm_kp_mask | ferm_kp_mask;

        let f_s = cand_frames[ci];
        let t_scale = cand_tempo_scale[ci];

        let max_cj = (num_c - 1).min(next_mandatory_ci);
        let mandatory_in_range = if next_mandatory_ci <= max_cj {
            next_mandatory_ci
        } else {
            usize::MAX
        };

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
                let f_mid = (f_s + f_t) / 2;
                let edge_scale = frame_tempo_scale[f_mid];
                let edge_is_unit_scale = (edge_scale - 1.0).abs() < 1e-12;
                let suppress_miss = !edge_is_unit_scale && edge_scale < 0.75;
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
                    let kp = raw_bin;
                    if ((gather_kp_mask >> kp) & 1) != 0 {
                        let dur_scale = if cfg.duration_normalize {
                            (d as f64) * FRAME_HOP_SEC
                        } else {
                            1.0
                        };
                        let mut ibi_sc = if edge_is_unit_scale {
                            weighted_ibi[cj * NUM_IBI_BINS + raw_bin] * dur_scale
                        } else if has_ref_guidance {
                            let d_scaled_sec = (d as f64) * FRAME_HOP_SEC * edge_scale;
                            let k_scaled_f = 24.0
                                + IBI_BINS_PER_OCTAVE * (d_scaled_sec.max(1e-4) / IBI_BASE_SEC).log2();
                            if k_scaled_f < -0.5 || k_scaled_f > ((NUM_IBI_BINS - 1) as f64) + 0.5 {
                                let oor = if k_scaled_f < -0.5 {
                                    -0.5 - k_scaled_f
                                } else {
                                    k_scaled_f - (((NUM_IBI_BINS - 1) as f64) + 0.5)
                                };
                                let clamped_b = if k_scaled_f < 0.0 {
                                    0
                                } else {
                                    NUM_IBI_BINS - 1
                                };
                                let floor_ibi =
                                    cfg.ibi_weight * (1e-6_f64.ln() - prior_log[clamped_b]);
                                (floor_ibi - 0.5 * oor) * dur_scale
                            } else {
                                let kp_ibi = round_ties_even(k_scaled_f)
                                    .clamp(0.0, (NUM_IBI_BINS - 1) as f64)
                                    as usize;
                                weighted_ibi[cj * NUM_IBI_BINS + kp_ibi] * dur_scale
                            }
                        } else {
                            let d_scaled = round_ties_even(d as f64 * edge_scale) as i32;
                            let kp_ibi = frames_to_coarse_bin(d_scaled);
                            weighted_ibi[cj * NUM_IBI_BINS + kp_ibi] * dur_scale
                        };
                        if let Some(ref_k_arr) = ref_ibi_bin_per_frame {
                            let k_tgt = ref_k_arr[f_mid] as f64;
                            if k_tgt.is_finite() {
                                let raw_k_f = 24.0
                                    + IBI_BINS_PER_OCTAVE
                                        * (((d as f64) * FRAME_HOP_SEC).max(1e-4) / IBI_BASE_SEC)
                                            .log2();
                                let excess = ((raw_k_f - k_tgt).abs() - 1.5).max(0.0);
                                if excess > 0.0 {
                                    let d_sec = (d as f64) * FRAME_HOP_SEC;
                                    ibi_sc -= 4.0 * d_sec * excess;
                                }
                            }
                        }
                        let ph_term = if use_phase && edge_is_unit_scale {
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
                        let (sb_sim_term, sb_cmp_term) = if use_subbeat && edge_is_unit_scale {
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
                if dk <= max_delta && n_norm < 64 {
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
                let k_rebase_shift: isize = if (t_scale_t - t_scale).abs() > 1e-6
                    && t_scale > 0.0
                    && t_scale_t > 0.0
                {
                    round_ties_even(IBI_BINS_PER_OCTAVE * (t_scale / t_scale_t).log2()) as isize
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
                let tok_base = cand_tok[cj_idx] * NUM_PULSE_GROUPINGS;
                let d_sec = (dest.d as f64) * FRAME_HOP_SEC;
                let ibi_plus_ph = dest.ibi_sc + dest.ph_term - dest.miss_pen;
                let d_sec_grp = cfg.grouping_weight * d_sec;
                let ev_db = lo_db[cj_idx];
                let ev_bt = lo_beat[cj_idx];
                let locked_db_t = cand_is_locked_db[cj_idx];
                let locked_grp_t = cand_locked_grp[cj_idx];
                let chg_pen_base = cand_chg_pen_base[cj_idx];
                let chg_p_t = cand_chg_p[cj_idx];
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
                    if let Some(g_spans) = grouping_spans_sec {
                        let bt = cand_times[cj_idx];
                        for &(t0, t1, lg) in g_spans {
                            if lg < NUM_PULSE_GROUPINGS && t0 - 0.03 <= bt && bt < t1 - 0.03 {
                                zero_chg_mask[lg] = true;
                            }
                        }
                    } else {
                        for &(lo_f, hi_f, lg) in grouping_locks {
                            if lo_f <= f_t && f_t < hi_f && lg < NUM_PULSE_GROUPINGS {
                                zero_chg_mask[lg] = true;
                            }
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
                            let grp_conflict = locked_grp_t.is_some_and(|g| g != item.m);
                            if !locked_db_t && !grp_conflict {
                                let new_sc = base_sc + ev_bt + grp_terms[item.m];
                                dst_slot.push(TempEntry {
                                    state: encode_state(kp_stored, item.m, item.next_phi, 0),
                                    score: new_sc,
                                    prev_node_idx: item.prev_idx,
                                });
                            }
                            if (item.phi >= 1 && resync_enabled) || grp_conflict || locked_db_t {
                                let m_resync = locked_grp_t.unwrap_or(item.m);
                                let resync_pen = if grp_conflict {
                                    0.0
                                } else if locked_db_t && (item.phi == 0 || !resync_enabled) {
                                    cfg.phase_resync_cost.min(12.0)
                                } else {
                                    cfg.phase_resync_cost
                                };
                                let new_sc =
                                    base_sc + ev_db + grp_terms[m_resync] - resync_pen;
                                if new_sc > best_db_sc[m_resync] {
                                    best_db_sc[m_resync] = new_sc;
                                    best_db_prev[m_resync] = item.prev_idx;
                                    any_db = true;
                                }
                            }
                        }
                    } else {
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
                            let grp_conflict = locked_grp_t.is_some_and(|g| g != item.m);
                            if !locked_db_t && !grp_conflict {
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
                            if (item.phi >= 1 && resync_enabled) || grp_conflict || locked_db_t {
                                let m_resync = locked_grp_t.unwrap_or(item.m);
                                let resync_pen = if grp_conflict {
                                    0.0
                                } else if locked_db_t && (item.phi == 0 || !resync_enabled) {
                                    cfg.phase_resync_cost.min(12.0)
                                } else {
                                    cfg.phase_resync_cost
                                };
                                let new_sc =
                                    base_sc + ev_db + grp_terms[m_resync] - resync_pen;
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

                for idx_n in 0..n_norm {
                    let dk = norm_dk[idx_n];
                    let item = &beam_items[norm_nodes[idx_n]];
                    expand_item(item, norm_sc[idx_n], dk, rub_scale);
                }
                if beam_items.len() > 64 {
                    for item in beam_items.iter().skip(64) {
                        let dk = item.k.abs_diff(kp);
                        if dk <= max_delta {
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
                        for dest in f_bin_dests {
                            push_fermata_dest(
                                dest,
                                item,
                                d_lo,
                                d_hi,
                                t_scale,
                                cfg.fermata_cost,
                                &cand_is_locked_db,
                                &cand_tempo_scale,
                                &cand_locked_grp,
                                &lo_db,
                                &lo_beat,
                                &mut ring,
                            );
                        }
                    }

                    for dest in f_dests {
                        push_fermata_dest(
                            dest,
                            item,
                            d_lo,
                            d_hi,
                            t_scale,
                            cfg.fermata_cost,
                            &cand_is_locked_db,
                            &cand_tempo_scale,
                            &cand_locked_grp,
                            &lo_db,
                            &lo_beat,
                            &mut ring,
                        );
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
    let end_min_frame = n_frames.saturating_sub((TAIL_SCAN_LOOKBACK_SEC * FRAME_RATE_HZ) as usize);
    let mut best_end_sc = -1e18_f64;
    let mut best_end_ci: isize = -1;
    let mut best_end_node_idx: i32 = -1;

    for ci in (last_lock_ci..num_c).rev() {
        let f_s = cand_frames[ci];
        let f_after = (f_s + 4).min(n_frames);
        let rem_excess = cs_ev_excess[n_frames] - cs_ev_excess[f_after];
        if f_s < end_min_frame
            && ci > last_lock_ci
            && best_end_ci >= 0
            && rem_excess > TAIL_STOP_SILENT_MASS
        {
            break;
        }
        let (start, end) = cand_node_ranges[ci];
        let rem_sec = (n_frames - f_s) as f64 / FRAME_RATE_HZ;
        let tail_term = if rem_excess <= TAIL_STOP_SILENT_MASS {
            TAIL_STOP_BONUS_PER_SEC * rem_sec
        } else {
            -TAIL_STOP_MISS_WEIGHT * (rem_excess - TAIL_STOP_SILENT_MASS)
        };
        for (node_idx, node) in dp_nodes.iter().enumerate().take(end).skip(start) {
            let tot = node.score + tail_term;
            if tot > best_end_sc {
                best_end_sc = tot;
                best_end_ci = ci as isize;
                best_end_node_idx = node_idx as i32;
            }
        }
    }

    if best_end_ci < 0 || best_end_node_idx < 0 {
        return Err(ReconcilerError::InfeasibleLocks(
            "Infeasible user override locks: no valid beat path satisfies all locks.".into(),
        ));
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
        if let Some((aligned_phi, delta_sc)) = align_global_bar_phase_inner(
            &path_ci,
            &path_m,
            &path_phi,
            &lo_beat,
            &lo_db,
            &cand_is_locked_db,
            Some(&cand_locked_grp),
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

    if !downbeat_indices.is_empty()
        && downbeat_indices[0] > 0
        && path_m[0] != path_m[downbeat_indices[0]]
    {
        downbeat_indices.insert(0, 0);
        bar_groupings.insert(0, path_m[0]);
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
        for (k, slot) in soft.iter_mut().enumerate() {
            let d = (k as f64 - pos) / sigma;
            let v = (-0.5 * d * d).exp();
            *slot = v as f32;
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
            let n_tok = n_f.div_ceil(stride);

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

            assert!(res.beats_sec.len() >= 20);
            assert!(res.bar_groupings.iter().all(|&g| g == 2));
        }
    }

    #[test]
    fn test_presto_180ms_3_4_block_size_4() {
        let ibi_sec = 0.18_f64;
        let num_beats = 48usize;
        let dur_sec = 0.4 + (num_beats + 2) as f64 * ibi_sec;
        let n_f = (dur_sec * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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
            grp[tok * NUM_PULSE_GROUPINGS + 1] = 3.0;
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
        let n_tok = n_f.div_ceil(2);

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
        assert!(res_no_phase.beats_sec.len() >= 34);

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
        assert!(res.beats_sec.len() <= 23 && res.beats_sec.len() >= 18);
    }

    #[test]
    fn test_fugue_unaccompanied_opening_global_bar_phase_recovery() {
        let ibi_sec = 0.5_f64;
        let num_beats = 48usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * ibi_sec) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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
        let mut beat_times = Vec::new();
        let mut t = 0.4_f64;
        for b in 0..24 {
            beat_times.push(t);
            t += if b < 11 { 0.64 } else { 0.48 };
        }
        let n_f = ((beat_times.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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

        // Legacy isolation test for max_ibi_delta_bins (5 vs 3) without anchor_tempo clamping.
        let cfg5 = ReconcilerConfig {
            anchor_tempo: false,
            missed_beat_weight: 0.0,
            phase_weight: 1.0,
            ..Default::default()
        };
        let res5 = reconcile_dp_core(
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
            &cfg5,
        )
        .unwrap();

        let cfg3 = ReconcilerConfig {
            max_ibi_delta_bins: 3,
            anchor_tempo: false,
            missed_beat_weight: 0.0,
            phase_weight: 1.0,
            ..Default::default()
        };
        let res3 = reconcile_dp_core(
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
            &cfg3,
        )
        .unwrap();

        let hits = |est: &[f64]| -> usize {
            beat_times
                .iter()
                .filter(|&&r| est.iter().any(|&e| (e - r).abs() <= 0.03))
                .count()
        };
        let h5 = hits(&res5.beats_sec);
        let h3 = hits(&res3.beats_sec);
        assert_eq!(h5, beat_times.len());
        assert!(h5 > h3);
    }

    #[test]
    fn test_subbeat_probs_reinforces_1x_and_compound_subdivision() {
        let true_ibi = 0.60_f64;
        let num_beats = 20usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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
        let res_sb = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            None,
            Some(&subbeat),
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

        assert!(res_no_sb.beats_sec.len() >= 34);
        assert!(res_sb.beats_sec.len() <= 23 && res_sb.beats_sec.len() >= 18);

        let mut grp_cmp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for tok in 0..n_tok {
            grp_cmp[tok * NUM_PULSE_GROUPINGS + 3] = 3.0;
        }
        let mut sb_cmp = vec![0.02_f32; n_f];
        for k in 0..(num_beats - 1) {
            let t0 = 0.4 + k as f64 * true_ibi;
            let f13 = ((t0 + true_ibi / 3.0) * FRAME_RATE_HZ).round() as usize;
            let f23 = ((t0 + 2.0 * true_ibi / 3.0) * FRAME_RATE_HZ).round() as usize;
            if f13 < n_f {
                sb_cmp[f13] = 0.92;
            }
            if f23 < n_f {
                sb_cmp[f23] = 0.92;
            }
        }
        let res_cmp_0 = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp_cmp,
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
        let res_cmp_sb = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp_cmp,
            &chg,
            None,
            Some(&sb_cmp),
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
        assert!(res_cmp_sb.dp_score > res_cmp_0.dp_score);
    }

    #[test]
    fn test_duration_normalize_rejects_double_rate_and_missed_beat_rejects_half_rate() {
        let true_ibi = 0.60_f64;
        let num_beats = 20usize;
        let n_f = ((0.4 + (num_beats + 2) as f64 * true_ibi) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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
        assert!(res_legacy.beats_sec.len() >= 34);

        let cfg_norm = ReconcilerConfig {
            duration_normalize: true,
            missed_beat_weight: 1.0,
            ..Default::default()
        };
        let res_norm = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok, &[], &[], &[], &[], &[], &[],
            None, &cfg_norm,
        )
        .unwrap();
        assert!((18..=22).contains(&res_norm.beats_sec.len()));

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
        let cfg_miss = ReconcilerConfig {
            duration_normalize: true,
            missed_beat_weight: 1.5,
            ..Default::default()
        };
        let res_no_skip = reconcile_dp_core(
            &ev_1x,
            &ibi_slow,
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
            &cfg_miss,
        )
        .unwrap();
        assert!(res_no_skip.beats_sec.len() >= 18);
    }

    #[test]
    fn test_anchor_tempo_35pct_rubato_and_blocks_octave_random_walk() {
        let mut beat_times = Vec::new();
        let mut t = 0.4_f64;
        for b in 0..24 {
            beat_times.push(t);
            let dt = if b == 8 {
                0.81
            } else if b == 15 {
                0.45
            } else {
                0.60
            };
            t += dt;
        }
        let n_f = ((beat_times.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tok = n_f.div_ceil(2);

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

        let cfg_anchor = ReconcilerConfig {
            duration_normalize: true,
            missed_beat_weight: 1.0,
            anchor_tempo: true,
            anchor_max_drift_bins: 1,
            anchor_barline_drift_bins: 2,
            ..Default::default()
        };

        let res_rub = reconcile_dp_core(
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
            &cfg_anchor,
        )
        .unwrap();
        let hits = beat_times
            .iter()
            .filter(|&&r| res_rub.beats_sec.iter().any(|&e| (e - r).abs() <= 0.03))
            .count();
        assert_eq!(hits, beat_times.len());

        let mut t_walk = 0.4_f64;
        let mut true_beats_b = Vec::new();
        for _ in 0..24 {
            true_beats_b.push(t_walk);
            t_walk += 0.64;
        }
        let n_fb = ((true_beats_b.last().unwrap() + 1.0) * FRAME_RATE_HZ).round() as usize;
        let n_tokb = n_fb.div_ceil(2);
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
            if k >= 10 {
                let f_mid = ((bt + 0.32) * FRAME_RATE_HZ).round() as usize;
                if f_mid < n_fb {
                    ev_b[f_mid * 3] = 0.42;
                    ev_b[f_mid * 3 + 1] = 0.52;
                    ev_b[f_mid * 3 + 2] = 0.06;
                }
            }
        }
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

        let cfg_no_anchor = ReconcilerConfig {
            anchor_tempo: false,
            ..cfg_anchor
        };
        let _res_free = reconcile_dp_core(
            &ev_b,
            &ibi_b,
            &sub_b,
            &grp_b,
            &chg_b,
            None,
            None,
            n_fb,
            n_tokb,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &cfg_no_anchor,
        )
        .unwrap();
        let res_anchored = reconcile_dp_core(
            &ev_b,
            &ibi_b,
            &sub_b,
            &grp_b,
            &chg_b,
            None,
            None,
            n_fb,
            n_tokb,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &cfg_anchor,
        )
        .unwrap();

        let tail_med_ibi = |beats: &[f64]| -> f64 {
            let half = beats.len() / 2;
            let mut diffs: Vec<f64> = beats[half..].windows(2).map(|w| w[1] - w[0]).collect();
            diffs.sort_by(|a, b| a.total_cmp(b));
            diffs[diffs.len() / 2]
        };
        let ibi_anchored = tail_med_ibi(&res_anchored.beats_sec);
        assert!((0.56..=0.72).contains(&ibi_anchored));
        assert!(res_anchored.beats_sec.len() <= 27);
    }

    #[test]
    fn test_tail_stop_hardwired_core() {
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
        for b in 0..25 {
            let f = 25 + b * 25;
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
        ev[675 * 3] = 0.42;
        ev[675 * 3 + 1] = 0.50;
        ev[675 * 3 + 2] = 0.08;

        let sub = vec![0.0_f32; n_f];
        let mut grp = vec![-3.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        for t in 0..n_tok {
            grp[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg = vec![0.01_f32; n_tok];
        let cfg = ReconcilerConfig::default();

        let res_stop = reconcile_dp_core(
            &ev, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok, &[], &[], &[], &[], &[], &[],
            None, &cfg,
        )
        .unwrap();
        assert!(res_stop.beats_sec.last().copied().unwrap_or(99.0) <= 12.6);

        let mut ev_coda = ev.clone();
        for b in 25..29 {
            let f = 25 + b * 25;
            ev_coda[f * 3] = 0.06;
            ev_coda[f * 3 + 1] = if b % 4 == 0 { 0.14 } else { 0.84 };
            ev_coda[f * 3 + 2] = if b % 4 == 0 { 0.80 } else { 0.08 };
        }
        let res_coda = reconcile_dp_core(
            &ev_coda, &ibi, &sub, &grp, &chg, None, None, n_f, n_tok, &[], &[], &[], &[], &[],
            &[], None, &cfg,
        )
        .unwrap();
        assert!(res_coda.beats_sec.last().copied().unwrap_or(0.0) >= 14.4);

        let res_locked = reconcile_dp_core(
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
            &[725],
            &[14.50],
            &[],
            &[],
            None,
            &cfg,
        )
        .unwrap();
        assert!(res_locked.beats_sec.last().copied().unwrap_or(0.0) >= 14.4);

        let n_lf = 1500usize;
        let n_lt = 750usize;
        let mut ev_long = vec![0.0_f32; n_lf * 3];
        for f in 0..n_lf {
            ev_long[f * 3] = 0.94;
            ev_long[f * 3 + 1] = 0.04;
            ev_long[f * 3 + 2] = 0.02;
        }
        for b in 0..25 {
            let f = 25 + b * 25;
            ev_long[f * 3] = 0.06;
            ev_long[f * 3 + 1] = if b % 4 == 0 { 0.14 } else { 0.84 };
            ev_long[f * 3 + 2] = if b % 4 == 0 { 0.80 } else { 0.08 };
        }
        ev_long[1100 * 3] = 0.46;
        ev_long[1100 * 3 + 1] = 0.46;
        ev_long[1100 * 3 + 2] = 0.08;
        let mut ibi_long = vec![0.0_f32; n_lf * NUM_IBI_BINS];
        for f in 0..n_lf {
            ibi_long[f * NUM_IBI_BINS..(f + 1) * NUM_IBI_BINS].copy_from_slice(&soft_050);
        }
        let sub_long = vec![0.0_f32; n_lf];
        let mut grp_long = vec![-3.0_f32; n_lt * NUM_PULSE_GROUPINGS];
        for t in 0..n_lt {
            grp_long[t * NUM_PULSE_GROUPINGS + 2] = 3.0;
        }
        let chg_long = vec![0.01_f32; n_lt];
        let res_long = reconcile_dp_core(
            &ev_long, &ibi_long, &sub_long, &grp_long, &chg_long, None, None, n_lf, n_lt, &[], &[],
            &[], &[], &[], &[], None, &cfg,
        )
        .unwrap();
        assert!(res_long.beats_sec.last().copied().unwrap_or(99.0) <= 12.6);
    }

    #[test]
    fn test_subbeat_shape_guard_and_anchor_tempo_modes() {
        // Unified reconciler defaults match shipped v1.2.0 config.
        let cfg = ReconcilerConfig::default();
        assert!(cfg.anchor_tempo);
        assert!(!cfg.duration_normalize);
        assert!((cfg.phase_weight - 0.80).abs() < 1e-12);
        assert!((cfg.missed_beat_weight - 0.50).abs() < 1e-12);
        assert_eq!(cfg.anchor_max_drift_bins, 1);
        assert_eq!(cfg.anchor_barline_drift_bins, 2);
        assert_eq!(cfg.beam_width, 32);
        assert_eq!(cfg.candidate_block_size, 4);
        assert!(cfg.global_phase_align);
        assert_eq!(cfg.max_ibi_delta_bins, 5);
        assert!((cfg.subbeat_weight - 0.35).abs() < 1e-12);

        // Preserve explicit legacy isolation overrides (anchor_tempo=false, missed_beat_weight=0.0, phase_weight=1.0).
        let legacy_cfg = ReconcilerConfig {
            anchor_tempo: false,
            missed_beat_weight: 0.0,
            phase_weight: 1.0,
            ..Default::default()
        };
        assert!(!legacy_cfg.anchor_tempo);
        assert!((legacy_cfg.missed_beat_weight - 0.0).abs() < 1e-12);
        assert!((legacy_cfg.phase_weight - 1.0).abs() < 1e-12);

        let err = reconcile_dp_core(
            &[0.0_f32; 3],
            &[0.0_f32; NUM_IBI_BINS],
            &[],
            &[],
            &[],
            None,
            None,
            1,
            1,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &cfg,
        );
        assert!(matches!(err, Err(ReconcilerError::InvalidShape(_))));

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
        let soft = make_soft_ibi(0.50, 0.8);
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

        let out_null_sb = reconcile_dp_core(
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
            &legacy_cfg,
        )
        .unwrap();
        let out_with_sb = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            Some(&phase_sc),
            Some(&sb),
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &legacy_cfg,
        )
        .unwrap();

        assert!(out_null_sb.beats_sec.len() >= 20);
        assert!(out_with_sb.beats_sec.len() >= 20);
        assert!(out_with_sb.downbeat_indices.len() >= 5);
        assert!(out_with_sb.dp_score > out_null_sb.dp_score);

        // Shipped v1.2.0 config (bs=2, cap=8000, phase=0.80, miss=0.50, anchor=true)
        let cfg_v12 = ReconcilerConfig {
            candidate_block_size: 2,
            max_candidates_per_5min: 8000,
            phase_weight: 0.80,
            missed_beat_weight: 0.50,
            anchor_tempo: true,
            ..Default::default()
        };
        let out_v12 = reconcile_dp_core(
            &ev,
            &ibi,
            &sub,
            &grp,
            &chg,
            Some(&phase_sc),
            Some(&sb),
            n_f,
            n_tok,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &cfg_v12,
        )
        .unwrap();
        assert!(out_v12.beats_sec.len() >= 20);
        assert!(out_v12.downbeat_indices.len() >= 5);
        assert!(out_v12.dp_score.is_finite());
    }
}

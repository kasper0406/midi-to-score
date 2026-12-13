//! Structured and lane-refined Model 2 duration decoding.

use std::collections::{BTreeMap, HashMap};

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::{argmax_first_f64, argsort_stable_f64, argsort_stable_i64, round_ties_even};
use score_domain::pedal::compute_effective_sounding_offsets;
use score_domain::vocabulary::{DURATION_QUARTERS_VOCAB, NUM_DURATION_CLASSES};

use crate::math::{log_softmax_rows, softmax_masked_rows};

pub const NUM_VALID_DURATIONS: usize = NUM_DURATION_CLASSES - 1; // 24

/// Configuration for `compute_duration_candidates`.
#[derive(Debug, Clone, PartialEq)]
pub struct DurationCandidatesConfig {
    pub offset_semantics: f64,
    pub reg_weight: f64,
    pub reg_sigma: f64,
    pub top_k: usize,
}

impl Default for DurationCandidatesConfig {
    fn default() -> Self {
        Self {
            offset_semantics: 0.0,
            reg_weight: 0.0,
            reg_sigma: 0.35,
            top_k: 4,
        }
    }
}

/// Base duration scores, posteriors, top-K candidates, and pedal/barline metadata per note.
#[derive(Debug, Clone, PartialEq)]
pub struct DurationCandidates {
    pub n_notes: usize,
    pub top_k: usize,
    pub base_scores: Vec<f64>,       // [n_notes, 24]
    pub raw_dur_probs: Vec<f64>,     // [n_notes, 24]
    pub dur_probs: Vec<f64>,         // [n_notes, 24]
    pub top_k_classes: Vec<i32>,     // [n_notes, top_k]
    pub top_k_durs: Vec<f64>,        // [n_notes, top_k]
    pub top_k_scores: Vec<f64>,      // [n_notes, top_k]
    pub is_grace_out: Vec<bool>,     // [n_notes]
    pub eff_sound_dur_sec: Vec<f64>, // [n_notes]
    pub eff_sound_dur_q: Vec<f64>,   // [n_notes]
    pub onset_q: Vec<f64>,           // [n_notes]
    pub ob_key: Vec<i64>,            // [n_notes]
    pub bar_rem_q: Vec<f64>,         // [n_notes]
    pub under_pedal: Vec<bool>,      // [n_notes]
    pub on_sec: Vec<f64>,            // [n_notes]
}

/// Configuration for `refine_durations_by_voice_lane`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneRefinementConfig {
    pub lane_next_onset_bonus: f64,
    pub pedal_lane_next_onset_bonus: Option<f64>,
    pub bar_fill_bonus: f64,
    pub lane_overlap_pen: f64,
    pub chord_dur_pool_w: f64,
    pub staccato_frac: f64,
    pub max_lane_match_q: f64,
    pub restrict_to_top_k: bool,
    pub pedal_only_lane: bool,
}

impl Default for LaneRefinementConfig {
    fn default() -> Self {
        Self {
            lane_next_onset_bonus: 2.20,
            pedal_lane_next_onset_bonus: Some(2.90),
            bar_fill_bonus: 0.50,
            lane_overlap_pen: 1.40,
            chord_dur_pool_w: 0.0,
            staccato_frac: 0.25,
            max_lane_match_q: 8.05,
            restrict_to_top_k: true,
            pedal_only_lane: false,
        }
    }
}

/// Final decoded duration outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct DurationDecodeResult {
    pub dur_quarters: Vec<f64>,
    pub is_grace_out: Vec<bool>,
    pub dur_classes: Vec<i32>,
    pub adj_scores: Option<Vec<f64>>,
}

/// Compute base neural + same-pitch-capped duration scores, posteriors, and top-K candidates.
pub fn compute_duration_candidates(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
    onset_beats: &[f64],
    duration_logits: &[f64],
    duration_log_q: &[f64],
    is_grace: &[bool],
    pedals: &[PedalInterval],
    cfg: &DurationCandidatesConfig,
) -> ScoreResult<DurationCandidates> {
    let n = notes.len();
    let k_use = cfg.top_k.clamp(1, NUM_VALID_DURATIONS);
    if onset_beats.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_beats length ({}) != notes length ({n})",
            onset_beats.len()
        )));
    }
    if duration_log_q.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "duration_log_q length ({}) != notes length ({n})",
            duration_log_q.len()
        )));
    }
    if is_grace.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "is_grace length ({}) != notes length ({n})",
            is_grace.len()
        )));
    }
    if n == 0 {
        if !duration_logits.is_empty() && duration_logits.len() != NUM_DURATION_CLASSES {
            return Err(ScoreError::InvalidArgument(format!(
                "duration_logits length ({}) != 0 for empty notes",
                duration_logits.len()
            )));
        }
        return Ok(DurationCandidates {
            n_notes: 0,
            top_k: k_use,
            base_scores: Vec::new(),
            raw_dur_probs: Vec::new(),
            dur_probs: Vec::new(),
            top_k_classes: Vec::new(),
            top_k_durs: Vec::new(),
            top_k_scores: Vec::new(),
            is_grace_out: Vec::new(),
            eff_sound_dur_sec: Vec::new(),
            eff_sound_dur_q: Vec::new(),
            onset_q: Vec::new(),
            ob_key: Vec::new(),
            bar_rem_q: Vec::new(),
            under_pedal: Vec::new(),
            on_sec: Vec::new(),
        });
    }

    let log_p = log_softmax_rows(duration_logits, n, NUM_DURATION_CLASSES)?;
    let mut on_sec = Vec::with_capacity(n);
    let mut sound_dur_sec = Vec::with_capacity(n);
    for nt in notes {
        on_sec.push(nt.onset_sec);
        sound_dur_sec.push((nt.offset_sec - nt.onset_sec).max(0.01));
    }
    let onset_q = grid.beats_to_quarters(onset_beats);
    let ob_key: Vec<i64> = onset_beats
        .iter()
        .map(|&b| round_ties_even(b * 48.0) as i64)
        .collect();

    // Same-pitch next onset in quarters
    let mut same_pitch_gap_q = vec![16.0_f64; n];
    let time_order = argsort_stable_i64(&ob_key);
    let mut last_pitch_q: HashMap<i32, f64> = HashMap::new();
    let mut pos_opt: Option<usize> = Some(n - 1);
    while let Some(pos) = pos_opt {
        let kv = ob_key[time_order[pos]];
        let mut lo = pos;
        while lo > 0 && ob_key[time_order[lo - 1]] == kv {
            lo -= 1;
        }
        for &ni in &time_order[lo..=pos] {
            if let Some(&nxt_q) = last_pitch_q.get(&notes[ni].pitch) {
                if nxt_q > onset_q[ni] + 1e-4 {
                    same_pitch_gap_q[ni] = nxt_q - onset_q[ni];
                }
            }
        }
        for &ni in &time_order[lo..=pos] {
            last_pitch_q.insert(notes[ni].pitch, onset_q[ni]);
        }
        pos_opt = lo.checked_sub(1);
    }

    let (eff_off_sec, under_pedal, _) =
        compute_effective_sounding_offsets(notes, pedals, cfg.offset_semantics, Some(&ob_key));
    let eff_off_q = grid.beats_to_quarters(&grid.secs_to_beats(&eff_off_sec));
    let on_sec_q = grid.beats_to_quarters(&grid.secs_to_beats(&on_sec));
    let mut eff_sound_dur_sec = Vec::with_capacity(n);
    let mut eff_sound_dur_q = Vec::with_capacity(n);
    for i in 0..n {
        eff_sound_dur_sec.push(sound_dur_sec[i].max(eff_off_sec[i] - on_sec[i]));
        eff_sound_dur_q.push((eff_off_q[i] - on_sec_q[i]).max(1.0 / 64.0));
    }

    let bar_rem_q = grid.beats_to_bar_rem_q(onset_beats);

    let mut is_grace_out = is_grace.to_vec();
    for i in 0..n {
        let row = &log_p[i * NUM_DURATION_CLASSES..(i + 1) * NUM_DURATION_CLASSES];
        let is_neural_grace = argmax_first_f64(row) == Some(NUM_DURATION_CLASSES - 1)
            && row[NUM_DURATION_CLASSES - 1].exp() > 0.60;
        if is_neural_grace {
            is_grace_out[i] = true;
        }
    }

    let mut raw_logits_24 = Vec::with_capacity(n * NUM_VALID_DURATIONS);
    for i in 0..n {
        let lo = i * NUM_DURATION_CLASSES;
        raw_logits_24.extend_from_slice(&log_p[lo..lo + NUM_VALID_DURATIONS]);
    }
    let no_grace = vec![false; n];
    let raw_dur_probs = softmax_masked_rows(&raw_logits_24, n, NUM_VALID_DURATIONS, &no_grace)?;

    let mut base_scores = raw_logits_24;
    if cfg.reg_weight != 0.0 {
        let inv_2sig2 = 0.5 / (cfg.reg_sigma * cfg.reg_sigma).max(1e-4);
        let coef = cfg.reg_weight * inv_2sig2;
        let mut dur_log2 = [0.0_f64; NUM_VALID_DURATIONS];
        for (c, slot) in dur_log2.iter_mut().enumerate() {
            *slot = DURATION_QUARTERS_VOCAB[c].log2();
        }
        for i in 0..n {
            let dl = duration_log_q[i];
            let row = &mut base_scores[i * NUM_VALID_DURATIONS..(i + 1) * NUM_VALID_DURATIONS];
            for (c, val) in row.iter_mut().enumerate() {
                let diff = dur_log2[c] - dl;
                *val -= coef * (diff * diff);
            }
        }
    }

    for i in 0..n {
        let sp_cap = same_pitch_gap_q[i];
        if sp_cap < 15.0 {
            let thr = sp_cap * 1.05 + 1e-3;
            let row = &mut base_scores[i * NUM_VALID_DURATIONS..(i + 1) * NUM_VALID_DURATIONS];
            let mut over_mask = [false; NUM_VALID_DURATIONS];
            let mut over_count = 0usize;
            for (c, slot) in over_mask.iter_mut().enumerate() {
                if DURATION_QUARTERS_VOCAB[c] > thr {
                    *slot = true;
                    over_count += 1;
                }
            }
            if over_count > 0 && over_count < NUM_VALID_DURATIONS {
                for (c, val) in row.iter_mut().enumerate() {
                    if over_mask[c] {
                        *val -= 4.0 + 2.0 * (DURATION_QUARTERS_VOCAB[c] - sp_cap);
                    }
                }
            }
        }
    }

    let dur_probs = softmax_masked_rows(&base_scores, n, NUM_VALID_DURATIONS, &is_grace_out)?;

    let mut top_k_classes = vec![0_i32; n * k_use];
    let mut top_k_durs = vec![0.0_f64; n * k_use];
    let mut top_k_scores = vec![0.0_f64; n * k_use];
    let mut neg_row = [0.0_f64; NUM_VALID_DURATIONS];

    for i in 0..n {
        if is_grace_out[i] {
            let row = &mut base_scores[i * NUM_VALID_DURATIONS..(i + 1) * NUM_VALID_DURATIONS];
            row.fill(-1e9);
            let tk_lo = i * k_use;
            top_k_classes[tk_lo..tk_lo + k_use].fill((NUM_DURATION_CLASSES - 1) as i32);
            top_k_durs[tk_lo..tk_lo + k_use].fill(0.125);
            top_k_scores[tk_lo..tk_lo + k_use].fill(-1e9);
            continue;
        }
        let row = &base_scores[i * NUM_VALID_DURATIONS..(i + 1) * NUM_VALID_DURATIONS];
        for (c, &v) in row.iter().enumerate() {
            neg_row[c] = -v;
        }
        let order = argsort_stable_f64(&neg_row);
        let tk_lo = i * k_use;
        for (k, &cls) in order[..k_use].iter().enumerate() {
            top_k_classes[tk_lo + k] = cls as i32;
            top_k_durs[tk_lo + k] = DURATION_QUARTERS_VOCAB[cls];
            top_k_scores[tk_lo + k] = row[cls];
        }
    }

    Ok(DurationCandidates {
        n_notes: n,
        top_k: k_use,
        base_scores,
        raw_dur_probs,
        dur_probs,
        top_k_classes,
        top_k_durs,
        top_k_scores,
        is_grace_out,
        eff_sound_dur_sec,
        eff_sound_dur_q,
        onset_q,
        ob_key,
        bar_rem_q,
        under_pedal,
        on_sec,
    })
}

/// For each unique `group_key`, compute `(next_q, next_sec)` to the next distinct principal `ob_key`.
pub fn compute_next_group_gaps(
    group_keys: &[i64],
    ob_key: &[i64],
    onset_q: &[f64],
    on_sec: &[f64],
    ignore_mask: Option<&[bool]>,
) -> ScoreResult<(Vec<f64>, Vec<f64>)> {
    let n = ob_key.len();
    if group_keys.len() != n || onset_q.len() != n || on_sec.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "group_keys ({}), ob_key ({n}), onset_q ({}), on_sec ({}) lengths must match",
            group_keys.len(),
            onset_q.len(),
            on_sec.len()
        )));
    }
    if let Some(im) = ignore_mask {
        if im.len() != n {
            return Err(ScoreError::InvalidArgument(format!(
                "ignore_mask length ({}) != ob_key length ({n})",
                im.len()
            )));
        }
    }

    let mut next_q = vec![16.0_f64; n];
    let mut next_sec = vec![4.0_f64; n];
    if n == 0 {
        return Ok((next_q, next_sec));
    }

    let mut by_group: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        if ignore_mask.is_some_and(|im| im[i]) {
            continue;
        }
        by_group.entry(group_keys[i]).or_default().push(i);
    }

    for (_, mut s_idx) in by_group {
        if s_idx.len() <= 1 {
            continue;
        }
        s_idx.sort_by(|&a, &b| ob_key[a].cmp(&ob_key[b]).then_with(|| a.cmp(&b)));

        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut pos = 0usize;
        while pos < s_idx.len() {
            let kv = ob_key[s_idx[pos]];
            let mut end = pos + 1;
            while end < s_idx.len() && ob_key[s_idx[end]] == kv {
                end += 1;
            }
            starts.push(pos);
            ends.push(end);
            pos = end;
        }
        if starts.len() <= 1 {
            continue;
        }

        let num_runs = starts.len();
        let mut q_means = Vec::with_capacity(num_runs);
        let mut s_mins = Vec::with_capacity(num_runs);
        for g in 0..num_runs {
            let run = &s_idx[starts[g]..ends[g]];
            let mut q_sum = 0.0_f64;
            let mut s_min = f64::INFINITY;
            for &ni in run {
                q_sum += onset_q[ni];
                if on_sec[ni] < s_min {
                    s_min = on_sec[ni];
                }
            }
            q_means.push(q_sum / (run.len() as f64));
            s_mins.push(s_min);
        }

        for g in 0..(num_runs - 1) {
            let nxt_q = q_means[g + 1];
            let nxt_s = s_mins[g + 1];
            for &ni in &s_idx[starts[g]..ends[g]] {
                next_q[ni] = (nxt_q - onset_q[ni]).max(0.0625);
                next_sec[ni] = (nxt_s - on_sec[ni]).max(0.02);
            }
        }
    }

    Ok((next_q, next_sec))
}

/// Re-score duration candidates against the assigned `(staff, voice)` lane's next onset & barline.
pub fn refine_durations_by_voice_lane(
    cand_info: &DurationCandidates,
    staff_ids: &[i64],
    voice_ids: &[i64],
    cfg: &LaneRefinementConfig,
    return_scores: bool,
) -> ScoreResult<DurationDecodeResult> {
    let n = cand_info.n_notes;
    if staff_ids.len() != n || voice_ids.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "staff_ids ({}) and voice_ids ({}) must match n_notes ({n})",
            staff_ids.len(),
            voice_ids.len()
        )));
    }
    if n == 0 {
        return Ok(DurationDecodeResult {
            dur_quarters: Vec::new(),
            is_grace_out: Vec::new(),
            dur_classes: Vec::new(),
            adj_scores: if return_scores { Some(Vec::new()) } else { None },
        });
    }

    let lane_keys: Vec<i64> = staff_ids
        .iter()
        .zip(voice_ids.iter())
        .map(|(&s, &v)| s * 16 + v)
        .collect();
    let (next_lane_q, next_lane_sec) = compute_next_group_gaps(
        &lane_keys,
        &cand_info.ob_key,
        &cand_info.onset_q,
        &cand_info.on_sec,
        Some(&cand_info.is_grace_out),
    )?;

    let (use_q, use_sec) = if cfg.pedal_only_lane {
        let (next_staff_q, next_staff_sec) = compute_next_group_gaps(
            staff_ids,
            &cand_info.ob_key,
            &cand_info.onset_q,
            &cand_info.on_sec,
            Some(&cand_info.is_grace_out),
        )?;
        let uq: Vec<f64> = (0..n)
            .map(|i| if cand_info.under_pedal[i] { next_lane_q[i] } else { next_staff_q[i] })
            .collect();
        let us: Vec<f64> = (0..n)
            .map(|i| if cand_info.under_pedal[i] { next_lane_sec[i] } else { next_staff_sec[i] })
            .collect();
        (uq, us)
    } else {
        (next_lane_q, next_lane_sec)
    };

    let mut cand_mask = vec![false; n * NUM_VALID_DURATIONS];
    let mut adj_scores = vec![-1e9_f64; n * NUM_VALID_DURATIONS];
    for i in 0..n {
        if cand_info.is_grace_out[i] {
            continue;
        }
        let row_lo = i * NUM_VALID_DURATIONS;
        if cfg.restrict_to_top_k {
            let tk_lo = i * cand_info.top_k;
            for &cls in &cand_info.top_k_classes[tk_lo..tk_lo + cand_info.top_k] {
                if cls >= 0 && (cls as usize) < NUM_VALID_DURATIONS {
                    let c = cls as usize;
                    cand_mask[row_lo + c] = true;
                    adj_scores[row_lo + c] = cand_info.base_scores[row_lo + c];
                }
            }
        } else {
            cand_mask[row_lo..row_lo + NUM_VALID_DURATIONS].fill(true);
            adj_scores[row_lo..row_lo + NUM_VALID_DURATIONS]
                .copy_from_slice(&cand_info.base_scores[row_lo..row_lo + NUM_VALID_DURATIONS]);
        }
    }

    for i in 0..n {
        if cand_info.is_grace_out[i] {
            continue;
        }
        let row_lo = i * NUM_VALID_DURATIONS;
        let probs = &cand_info.dur_probs[row_lo..row_lo + NUM_VALID_DURATIONS];
        let uq = use_q[i];
        let not_staccato = cand_info.eff_sound_dur_sec[i] >= cfg.staccato_frac * use_sec[i];

        let mut p_hold_lane = 0.0_f64;
        for (c, &p) in probs.iter().enumerate() {
            if DURATION_QUARTERS_VOCAB[c] > uq + 0.05 {
                p_hold_lane += p;
            }
        }

        let eff_lnb_raw = match cfg.pedal_lane_next_onset_bonus {
            Some(pl) if cand_info.under_pedal[i] => pl,
            _ => cfg.lane_next_onset_bonus,
        };
        let eff_lnb = eff_lnb_raw * (1.0 - 0.85 * p_hold_lane).clamp(0.0, 1.0);
        if eff_lnb != 0.0 && uq <= cfg.max_lane_match_q && not_staccato {
            let tol_nl = (0.03 * uq).max(0.02);
            for c in 0..NUM_VALID_DURATIONS {
                if cand_mask[row_lo + c] && (DURATION_QUARTERS_VOCAB[c] - uq).abs() <= tol_nl {
                    adj_scores[row_lo + c] += eff_lnb;
                }
            }
        }

        if cfg.bar_fill_bonus != 0.0 {
            let bq = cand_info.bar_rem_q[i];
            let mut p_cross_bar = 0.0_f64;
            let mut p_reach_bar = 0.0_f64;
            for (c, &p) in probs.iter().enumerate() {
                if DURATION_QUARTERS_VOCAB[c] > bq + 0.05 {
                    p_cross_bar += p;
                }
                if DURATION_QUARTERS_VOCAB[c] >= bq - 0.05 {
                    p_reach_bar += p;
                }
            }
            let reach_gate = p_reach_bar >= 0.15
                || cand_info
                    .eff_sound_dur_q
                    .get(i)
                    .is_some_and(|&eq| eq >= 0.75 * bq);
            let eff_bar_bonus = cfg.bar_fill_bonus * (1.0 - p_cross_bar).clamp(0.0, 1.0);
            if bq >= 0.24 && bq <= 8.05 && uq >= bq - 0.02 && not_staccato && reach_gate {
                let tol_bar = (0.03 * bq).max(0.02);
                for c in 0..NUM_VALID_DURATIONS {
                    if cand_mask[row_lo + c] && (DURATION_QUARTERS_VOCAB[c] - bq).abs() <= tol_bar {
                        adj_scores[row_lo + c] += eff_bar_bonus;
                    }
                }
            }
        }

        if cfg.lane_overlap_pen > 0.0 && uq < 15.0 {
            let mut over = [false; NUM_VALID_DURATIONS];
            let mut has_non_over = false;
            for (c, slot) in over.iter_mut().enumerate() {
                if cand_mask[row_lo + c] {
                    if DURATION_QUARTERS_VOCAB[c] > uq + 0.05 {
                        *slot = true;
                    } else {
                        has_non_over = true;
                    }
                }
            }
            if has_non_over {
                let eff_ov_pen = cfg.lane_overlap_pen * (1.0 - 0.75 * p_hold_lane).clamp(0.0, 1.0);
                for (c, &is_ov) in over.iter().enumerate() {
                    if is_ov {
                        adj_scores[row_lo + c] -= eff_ov_pen;
                    }
                }
            }
        }
    }

    if cfg.chord_dur_pool_w > 0.0 {
        let mut by_chord: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for i in 0..n {
            if !cand_info.is_grace_out[i] {
                by_chord
                    .entry((lane_keys[i], cand_info.ob_key[i]))
                    .or_default()
                    .push(i);
            }
        }
        let mut chord_mean = [0.0_f64; NUM_VALID_DURATIONS];
        for idxs in by_chord.values() {
            if idxs.len() <= 1 {
                continue;
            }
            chord_mean.fill(0.0);
            for &ni in idxs {
                let row = &cand_info.base_scores[ni * NUM_VALID_DURATIONS..(ni + 1) * NUM_VALID_DURATIONS];
                for c in 0..NUM_VALID_DURATIONS {
                    chord_mean[c] += row[c];
                }
            }
            let inv_len = 1.0 / (idxs.len() as f64);
            for cm in chord_mean.iter_mut() {
                *cm *= inv_len;
            }
            for &ni in idxs {
                let row = &mut adj_scores[ni * NUM_VALID_DURATIONS..(ni + 1) * NUM_VALID_DURATIONS];
                for c in 0..NUM_VALID_DURATIONS {
                    if row[c] > -1e8 {
                        row[c] += cfg.chord_dur_pool_w * chord_mean[c];
                    }
                }
            }
        }
    }

    let mut dur_quarters = Vec::with_capacity(n);
    let mut dur_classes = Vec::with_capacity(n);
    for i in 0..n {
        if cand_info.is_grace_out[i] {
            dur_quarters.push(0.125);
            dur_classes.push((NUM_DURATION_CLASSES - 1) as i32);
        } else {
            let row = &adj_scores[i * NUM_VALID_DURATIONS..(i + 1) * NUM_VALID_DURATIONS];
            let best_c = argmax_first_f64(row).unwrap_or(0);
            dur_quarters.push(DURATION_QUARTERS_VOCAB[best_c]);
            dur_classes.push(best_c as i32);
        }
    }

    Ok(DurationDecodeResult {
        dur_quarters,
        is_grace_out: cand_info.is_grace_out.clone(),
        dur_classes,
        adj_scores: if return_scores { Some(adj_scores) } else { None },
    })
}

/// Uncoupled structured duration decoder (computes top-4 candidates then refines by lane/staff).
#[allow(clippy::too_many_arguments)]
pub fn decode_durations_structured(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
    onset_beats: &[f64],
    staff_ids: &[i64],
    duration_logits: &[f64],
    duration_log_q: &[f64],
    is_grace: &[bool],
    pedals: &[PedalInterval],
    cand_cfg: &DurationCandidatesConfig,
    next_onset_bonus: f64,
    bar_fill_bonus: f64,
    voice_ids: Option<&[i64]>,
    lane_overlap_pen: f64,
    chord_dur_pool_w: f64,
    restrict_to_top_k: bool,
) -> ScoreResult<DurationDecodeResult> {
    let n = notes.len();
    if n == 0 {
        return Ok(DurationDecodeResult {
            dur_quarters: Vec::new(),
            is_grace_out: Vec::new(),
            dur_classes: Vec::new(),
            adj_scores: None,
        });
    }
    let mut top4_cfg = cand_cfg.clone();
    top4_cfg.top_k = 4;
    let cand_info = compute_duration_candidates(
        notes,
        grid,
        onset_beats,
        duration_logits,
        duration_log_q,
        is_grace,
        pedals,
        &top4_cfg,
    )?;
    let default_voices;
    let v_use = match voice_ids {
        Some(v) => v,
        None => {
            default_voices = vec![1_i64; n];
            &default_voices
        }
    };
    let lane_cfg = LaneRefinementConfig {
        lane_next_onset_bonus: next_onset_bonus,
        pedal_lane_next_onset_bonus: None,
        bar_fill_bonus,
        lane_overlap_pen,
        chord_dur_pool_w,
        staccato_frac: 0.25,
        max_lane_match_q: 4.05,
        restrict_to_top_k,
        pedal_only_lane: false,
    };
    refine_durations_by_voice_lane(&cand_info, staff_ids, v_use, &lane_cfg, false)
}

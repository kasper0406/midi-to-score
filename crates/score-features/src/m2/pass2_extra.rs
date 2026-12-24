//! Model 2 Pass-2 deterministic extra feature builder (20/33/38/43 dims), Pass-1 uncertainty
//! helper, whole-piece window slicer, and static dev-window lookahead builder.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::round_ties_even;
use score_domain::pedal::compute_effective_sounding_offsets;
use score_domain::vocabulary::{
    M2_PASS1_UNC_DIM, M2_PASS2_EXTRA_DIM, M2_PASS2_EXTRA_DIM_V3, M2_PASS2_EXTRA_DIM_V4,
    M2_PASS2_EXTRA_DIM_V5, M2_WINDOW_NOTES, NUM_ONSET_CLASSES, ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
};
use score_domain::{ScoreError, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::MatrixF32;

const MAJOR_PROFILE: [f64; 12] = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0];
const MINOR_PROFILE: [f64; 12] = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0];
const MAJOR_PC_TO_FIFTHS: [i32; 12] = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5];
const MINOR_PC_TO_FIFTHS: [i32; 12] = [-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2];

fn zero_mean_unit_profile(profile: &[f64; 12]) -> [f64; 12] {
    let mean = profile.iter().sum::<f64>() / 12.0;
    let mut centered = [0.0_f64; 12];
    let mut norm_sq = 0.0_f64;
    for i in 0..12 {
        let v = profile[i] - mean;
        centered[i] = v;
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        for v in &mut centered {
            *v /= norm;
        }
    }
    centered
}

fn estimate_key_signature_local(notes: &[NoteEvent]) -> (i32, &'static str) {
    if notes.is_empty() {
        return (0, "major");
    }
    let mut pc_weights = [0.0_f64; 12];
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for n in notes {
        t_min = t_min.min(n.onset_sec);
        t_max = t_max.max(n.onset_sec);
    }
    for n in notes {
        let dur = n.duration_sec().max(0.05).min(1.5);
        let vel = n.velocity.clamp(1, 127) as f64;
        let vel_w = 0.5 + 0.5 * (vel / 127.0);
        let bass_w = if n.pitch < 52 { 1.25 } else { 1.0 };
        let cadence_w = if n.onset_sec >= t_max - 2.0 || n.onset_sec <= t_min + 2.0 {
            1.5
        } else {
            1.0
        };
        let pc = n.pitch.rem_euclid(12) as usize;
        pc_weights[pc] += dur * vel_w * bass_w * cadence_w;
    }
    let sum_w: f64 = pc_weights.iter().sum();
    if sum_w <= 0.0 {
        return (0, "major");
    }
    let mean_w = sum_w / 12.0;
    let mut pc_norm = [0.0_f64; 12];
    let mut norm_sq = 0.0_f64;
    for i in 0..12 {
        let v = pc_weights[i] - mean_w;
        pc_norm[i] = v;
        norm_sq += v * v;
    }
    let pc_std = norm_sq.sqrt();
    if pc_std <= 1e-12 {
        return (0, "major");
    }
    let maj_norm = zero_mean_unit_profile(&MAJOR_PROFILE);
    let min_norm = zero_mean_unit_profile(&MINOR_PROFILE);

    let mut best_score = f64::NEG_INFINITY;
    let mut best_fifths = 0_i32;
    let mut best_mode: &'static str = "major";
    let mut best_is_minor = false;
    const TIE_EPS: f64 = 1e-12;

    let mut consider = |corr: f64, fifths: i32, mode: &'static str, is_minor: bool| {
        let beats_score = corr > best_score + TIE_EPS;
        let near_tie = (corr - best_score).abs() <= TIE_EPS;
        let wins_tie = near_tie
            && (fifths.abs(), is_minor, fifths < 0)
                < (best_fifths.abs(), best_is_minor, best_fifths < 0);
        if beats_score || wins_tie {
            best_score = corr;
            best_fifths = fifths;
            best_mode = mode;
            best_is_minor = is_minor;
        }
    };

    for tonic in 0..12 {
        let mut maj_corr = 0.0_f64;
        let mut min_corr = 0.0_f64;
        for j in 0..12 {
            let rot_j = pc_norm[(j + tonic) % 12] / pc_std;
            maj_corr += rot_j * maj_norm[j];
            min_corr += rot_j * min_norm[j];
        }
        consider(maj_corr, MAJOR_PC_TO_FIFTHS[tonic], "major", false);
        consider(min_corr, MINOR_PC_TO_FIFTHS[tonic], "minor", true);
    }
    (best_fifths, best_mode)
}

#[inline]
fn searchsorted_right(arr: &[f64], x: f64) -> usize {
    arr.partition_point(|&v| v <= x)
}

/// Optional exact aux vectors returned by [`build_pass2_extra_features`] when requested.
#[derive(Debug, Clone, PartialEq)]
pub struct Pass2ExtraAux {
    pub on_q: Vec<f32>,
    pub bar_rem_q: Vec<f32>,
    pub next_same_staff_gap_q: Vec<f32>,
    pub has_next_same: Vec<bool>,
    pub eff_sound_dur_q: Vec<f32>,
}

/// Non-aliasing float ordered wrapper for pedal active min-heap keyed by `(offset_sec, onset_sec)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OrdFloatPair(f64, f64);

impl Eq for OrdFloatPair {}

impl Ord for OrdFloatPair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| self.1.total_cmp(&other.1))
    }
}

impl PartialOrd for OrdFloatPair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Compute the 5 Pass-1 uncertainty channels per note in `f64` and cast to `f32`:
/// `[p_lh, onset_top1_prob, onset_entropy_norm, p_fallback, p_grace]`.
pub fn compute_pass1_uncertainty_5(
    onset_logits: &[f64],
    staff_logits: &[f64],
    n: usize,
) -> ScoreResult<Vec<f32>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let exp_on = n.checked_mul(NUM_ONSET_CLASSES).ok_or_else(|| {
        ScoreError::InvalidArgument("onset_logits dimensions overflow".to_string())
    })?;
    let exp_st = n.checked_mul(2).ok_or_else(|| {
        ScoreError::InvalidArgument("staff_logits dimensions overflow".to_string())
    })?;
    if onset_logits.len() < exp_on {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_logits length ({}) < expected {exp_on}",
            onset_logits.len()
        )));
    }
    if staff_logits.len() < exp_st {
        return Err(ScoreError::InvalidArgument(format!(
            "staff_logits length ({}) < expected {exp_st}",
            staff_logits.len()
        )));
    }
    let log_n_cls = (NUM_ONSET_CLASSES as f64).ln();
    let mut out = vec![0.0_f32; n * M2_PASS1_UNC_DIM];
    let mut probs = [0.0_f64; NUM_ONSET_CLASSES];
    for i in 0..n {
        let s0 = staff_logits[i * 2];
        let s1 = staff_logits[i * 2 + 1];
        if !s0.is_finite() || !s1.is_finite() {
            return Err(ScoreError::InvalidArgument(format!(
                "non-finite staff_logits at note {i}"
            )));
        }
        let ms = s0.max(s1);
        let e0 = (s0 - ms).clamp(-60.0, 0.0).exp();
        let e1 = (s1 - ms).clamp(-60.0, 0.0).exp();
        let p_lh = e1 / (e0 + e1).max(1e-30);

        let obase = i * NUM_ONSET_CLASSES;
        let mut mx = f64::NEG_INFINITY;
        for c in 0..NUM_ONSET_CLASSES {
            let v = onset_logits[obase + c];
            if !v.is_finite() {
                return Err(ScoreError::InvalidArgument(format!(
                    "non-finite onset_logits at note {i} class {c}"
                )));
            }
            if v > mx {
                mx = v;
            }
        }
        let mut sum_e = 0.0_f64;
        for c in 0..NUM_ONSET_CLASSES {
            let e = (onset_logits[obase + c] - mx).clamp(-60.0, 0.0).exp();
            probs[c] = e;
            sum_e += e;
        }
        let inv_s = 1.0_f64 / sum_e.max(1e-30);
        let mut top1 = 0.0_f64;
        let mut ent = 0.0_f64;
        for p in &mut probs {
            *p *= inv_s;
            if *p > top1 {
                top1 = *p;
            }
            ent -= *p * p.max(1e-12).ln();
        }
        let ent_norm = (ent / log_n_cls).clamp(0.0, 1.0);
        let dst = &mut out[i * M2_PASS1_UNC_DIM..(i + 1) * M2_PASS1_UNC_DIM];
        dst[0] = normalize_zero_f32(p_lh as f32);
        dst[1] = normalize_zero_f32(top1 as f32);
        dst[2] = normalize_zero_f32(ent_norm as f32);
        dst[3] = normalize_zero_f32(probs[ONSET_CLASS_FALLBACK] as f32);
        dst[4] = normalize_zero_f32(probs[ONSET_CLASS_GRACE] as f32);
    }
    Ok(out)
}

/// Build Pass-2 structural, harmonic, voicing, metrical, pedal, and Pass-1 uncertainty features
/// matching `model2_nnx.py::build_pass2_extra_features`.
#[allow(clippy::too_many_arguments)]
pub fn build_pass2_extra_features(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
    onset_beats: &[f64],
    staff_ids: &[i32],
    key_fifths: Option<i32>,
    key_mode: Option<&str>,
    window_size: Option<usize>,
    extra_dim: usize,
    pedals: &[PedalInterval],
    offset_semantics: f64,
    return_aux: bool,
    pass1_unc: Option<&[f32]>,
) -> ScoreResult<(MatrixF32, Option<Pass2ExtraAux>)> {
    if !matches!(
        extra_dim,
        M2_PASS2_EXTRA_DIM | M2_PASS2_EXTRA_DIM_V3 | M2_PASS2_EXTRA_DIM_V4 | M2_PASS2_EXTRA_DIM_V5
    ) {
        return Err(ScoreError::InvalidArgument(format!(
            "unsupported Pass-2 extra_dim {extra_dim} (expected 20, 33, 38, or 43)"
        )));
    }
    let rows = window_size.unwrap_or(notes.len());
    let n = notes.len().min(rows);
    if extra_dim >= M2_PASS2_EXTRA_DIM_V5 && n > 0 {
        let Some(unc) = pass1_unc else {
            return Err(ScoreError::InvalidArgument(
                "Pass-2 extra_dim=43 requires pass1_unc [n, 5] (refusing silent zero-fill)"
                    .to_string(),
            ));
        };
        if unc.len() < n * M2_PASS1_UNC_DIM {
            return Err(ScoreError::InvalidArgument(format!(
                "pass1_unc length ({}) < required {} for n={n}",
                unc.len(),
                n * M2_PASS1_UNC_DIM
            )));
        }
        if !unc[..n * M2_PASS1_UNC_DIM].iter().all(|v| v.is_finite()) {
            return Err(ScoreError::InvalidArgument(
                "pass1_unc contains non-finite values".to_string(),
            ));
        }
    }
    if onset_beats.len() < n || staff_ids.len() < n {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_beats ({}) / staff_ids ({}) length < n ({n})",
            onset_beats.len(),
            staff_ids.len()
        )));
    }
    let mut extra = MatrixF32::zeros(rows, extra_dim);
    if n == 0 {
        let aux = if return_aux {
            Some(Pass2ExtraAux {
                on_q: Vec::new(),
                bar_rem_q: Vec::new(),
                next_same_staff_gap_q: Vec::new(),
                has_next_same: Vec::new(),
                eff_sound_dur_q: Vec::new(),
            })
        } else {
            None
        };
        return Ok((extra, aux));
    }

    let pitches: Vec<i32> = notes[..n].iter().map(|nt| nt.pitch).collect();
    let on_sec: Vec<f64> = notes[..n].iter().map(|nt| nt.onset_sec).collect();
    let off_sec: Vec<f64> = notes[..n].iter().map(|nt| nt.offset_sec).collect();
    let dur_sec: Vec<f64> = (0..n)
        .map(|i| (off_sec[i] - on_sec[i]).max(0.01))
        .collect();
    let ob = &onset_beats[..n];
    let st: Vec<i32> = staff_ids[..n].iter().map(|&s| s.clamp(0, 1)).collect();

    let db_arr: Vec<f64> = if grid.downbeat_indices.is_empty() {
        vec![0.0]
    } else {
        grid.downbeat_indices.iter().map(|&d| d as f64).collect()
    };
    let num_bars = db_arr.len();
    let seg0 = grid.segment_at_beat(0);
    let bpb0 = (seg0.beats_per_bar().max(1)) as f64;
    let mut bar_bpb = vec![bpb0; num_bars.max(1)];
    for seg in &grid.metre_segments {
        let lo_b = seg.start_bar.max(0) as usize;
        let hi_b = (seg.end_bar.max(0) as usize).min(num_bars);
        for b in lo_b..hi_b {
            bar_bpb[b] = (seg.beats_per_bar().max(1)) as f64;
        }
    }

    let mut bar_idx = vec![0_isize; n];
    let mut bib = vec![0.0_f64; n];
    let mut bpb = vec![0.0_f64; n];
    for i in 0..n {
        let bi = (searchsorted_right(&db_arr, ob[i] + 1e-4) as isize) - 1;
        bar_idx[i] = bi;
        if bi < 0 {
            bib[i] = (ob[i] - db_arr[0]).rem_euclid(bpb0);
            bpb[i] = bpb0;
        } else {
            let b_cl = (bi as usize).min(num_bars - 1);
            let bpb_p = bar_bpb[b_cl];
            let mut rel = (ob[i] - db_arr[b_cl]).max(0.0);
            if b_cl == num_bars - 1 {
                rel = rel.rem_euclid(bpb_p);
            }
            bib[i] = rel;
            bpb[i] = bpb_p;
        }
    }

    let ob_frac: Vec<f64> = ob.iter().map(|&v| v.rem_euclid(1.0)).collect();
    let dist_int: Vec<f64> = ob_frac.iter().map(|&f| f.min(1.0 - f)).collect();
    let dist_db: Vec<f64> = (0..n)
        .map(|i| bib[i].min((bpb[i] - bib[i]).max(0.0)))
        .collect();

    let ob_key: Vec<i64> = ob.iter().map(|&v| round_ties_even(v * 48.0) as i64).collect();
    let mut time_order: Vec<usize> = (0..n).collect();
    time_order.sort_by(|&a, &b| ob_key[a].cmp(&ob_key[b]).then_with(|| a.cmp(&b)));

    let mut same_pitch_next_b = vec![8.0_f64; n];
    let mut last_pitch_beat: HashMap<i32, f64> = HashMap::new();
    let mut idx_pos = n as isize - 1;
    while idx_pos >= 0 {
        let k_val = ob_key[time_order[idx_pos as usize]];
        let mut start_pos = idx_pos;
        while start_pos > 0 && ob_key[time_order[(start_pos - 1) as usize]] == k_val {
            start_pos -= 1;
        }
        for p_i in start_pos..=idx_pos {
            let ni = time_order[p_i as usize];
            if let Some(&nxt_b) = last_pitch_beat.get(&pitches[ni]) {
                same_pitch_next_b[ni] = (nxt_b - ob[ni]).max(0.0).min(8.0);
            }
        }
        for p_i in start_pos..=idx_pos {
            let ni = time_order[p_i as usize];
            last_pitch_beat.insert(pitches[ni], ob[ni]);
        }
        idx_pos = start_pos - 1;
    }

    let mut next_bass_b = vec![8.0_f64; n];
    let mut next_bass_val: Option<f64> = None;
    let mut idx_pos_b = n as isize - 1;
    while idx_pos_b >= 0 {
        let k_val = ob_key[time_order[idx_pos_b as usize]];
        let mut start_pos = idx_pos_b;
        while start_pos > 0 && ob_key[time_order[(start_pos - 1) as usize]] == k_val {
            start_pos -= 1;
        }
        let mut has_bass = false;
        let grp_beat = ob[time_order[start_pos as usize]];
        for p_i in start_pos..=idx_pos_b {
            let ni = time_order[p_i as usize];
            if let Some(nbv) = next_bass_val {
                next_bass_b[ni] = (nbv - ob[ni]).max(0.0).min(8.0);
            }
            if pitches[ni] < 55 {
                has_bass = true;
            }
        }
        if has_bass {
            next_bass_val = Some(grp_beat);
        }
        idx_pos_b = start_pos - 1;
    }

    let mut dp_prev = vec![0.0_f64; n];
    let mut dp_next = vec![0.0_f64; n];
    let mut ioi_prev_b = vec![1.0_f64; n];
    let mut ioi_next_b = vec![1.0_f64; n];
    let mut gap_next_s = vec![0.5_f64; n];
    let mut dur_over_ioi = vec![1.0_f64; n];
    let mut chord_sz = vec![1.0_f64; n];
    let mut chord_rk = vec![0.5_f64; n];
    let mut is_top = vec![1.0_f64; n];
    let mut is_bot = vec![1.0_f64; n];

    // Kept per staff so both first-20 and v3-only proximity passes reuse exact staff groups.
    struct StaffGroups {
        s_idx: Vec<usize>,
        starts: Vec<usize>,
        ends: Vec<usize>,
    }
    let mut staff_groups: [Option<StaffGroups>; 2] = [None, None];

    for s_id in 0..=1_i32 {
        let mut s_idx: Vec<usize> = (0..n).filter(|&i| st[i] == s_id).collect();
        if s_idx.is_empty() {
            continue;
        }
        s_idx.sort_by(|&a, &b| {
            ob_key[a]
                .cmp(&ob_key[b])
                .then_with(|| pitches[a].cmp(&pitches[b]))
                .then_with(|| a.cmp(&b))
        });
        let m_s = s_idx.len();
        let mut starts = vec![0usize];
        let mut ends = Vec::new();
        for pos in 1..m_s {
            if ob_key[s_idx[pos]] != ob_key[s_idx[pos - 1]] {
                ends.push(pos);
                starts.push(pos);
            }
        }
        ends.push(m_s);
        let n_grp = starts.len();

        let mut grp_beats = vec![0.0_f64; n_grp];
        let mut grp_secs = vec![f64::INFINITY; n_grp];
        for g in 0..n_grp {
            let a0 = starts[g];
            let a1 = ends[g];
            let g_sz = (a1 - a0) as f64;
            let mut sum_b = 0.0_f64;
            let mut min_s = f64::INFINITY;
            for pos in a0..a1 {
                let ni = s_idx[pos];
                sum_b += ob[ni];
                if on_sec[ni] < min_s {
                    min_s = on_sec[ni];
                }
            }
            grp_beats[g] = sum_b / g_sz;
            grp_secs[g] = min_s;

            let sz_norm = ((a1 - a0).min(6) as f64) / 6.0;
            for pos in a0..a1 {
                let ni = s_idx[pos];
                let pos_in = pos - a0;
                chord_sz[ni] = sz_norm;
                chord_rk[ni] = if a1 - a0 == 1 {
                    0.5
                } else {
                    (pos_in as f64) / ((a1 - a0 - 1) as f64)
                };
                is_bot[ni] = if pos_in == 0 { 1.0 } else { 0.0 };
                is_top[ni] = if pos_in == a1 - a0 - 1 { 1.0 } else { 0.0 };
            }
        }

        if n_grp > 1 {
            for g in 0..n_grp {
                let a0 = starts[g];
                let a1 = ends[g];
                if g > 0 {
                    let g_ioi_p = (grp_beats[g] - grp_beats[g - 1]).max(0.0);
                    let p0 = starts[g - 1];
                    let p1 = ends[g - 1];
                    for pos in a0..a1 {
                        let ni = s_idx[pos];
                        ioi_prev_b[ni] = g_ioi_p;
                        let gp = pitches[ni];
                        let mut best_diff = 0_i32;
                        let mut best_abs = i32::MAX;
                        for qpos in p0..p1 {
                            let d = gp - pitches[s_idx[qpos]];
                            let ad = d.abs();
                            if ad < best_abs {
                                best_abs = ad;
                                best_diff = d;
                            }
                        }
                        dp_prev[ni] = ((best_diff as f64) / 24.0).clamp(-1.0, 1.0);
                    }
                }
                if g < n_grp - 1 {
                    let g_ioi_n = (grp_beats[g + 1] - grp_beats[g]).max(0.0);
                    let q0 = starts[g + 1];
                    let q1 = ends[g + 1];
                    for pos in a0..a1 {
                        let ni = s_idx[pos];
                        ioi_next_b[ni] = g_ioi_n;
                        let g_sec = (grp_secs[g + 1] - on_sec[ni]).max(0.0);
                        gap_next_s[ni] = g_sec;
                        dur_over_ioi[ni] = (dur_sec[ni] / g_sec.max(0.05)).clamp(0.0, 4.0) / 4.0;
                        let gp = pitches[ni];
                        let mut best_diff = 0_i32;
                        let mut best_abs = i32::MAX;
                        for qpos in q0..q1 {
                            let d = pitches[s_idx[qpos]] - gp;
                            let ad = d.abs();
                            if ad < best_abs {
                                best_abs = ad;
                                best_diff = d;
                            }
                        }
                        dp_next[ni] = ((best_diff as f64) / 24.0).clamp(-1.0, 1.0);
                    }
                } else {
                    for pos in a0..a1 {
                        let ni = s_idx[pos];
                        dur_over_ioi[ni] = (dur_sec[ni] / 0.5).clamp(0.0, 4.0) / 4.0;
                    }
                }
            }
        } else {
            for &ni in &s_idx {
                dur_over_ioi[ni] = (dur_sec[ni] / 0.5).clamp(0.0, 4.0) / 4.0;
            }
        }

        staff_groups[s_id as usize] = Some(StaffGroups {
            s_idx,
            starts,
            ends,
        });
    }

    let (eff_kf, eff_km_str): (i32, &str) = match (key_fifths, key_mode) {
        (Some(kf), Some(km)) => (kf, km),
        (kf_opt, km_opt) => {
            let (est_f, est_m) = estimate_key_signature_local(&notes[..n]);
            (kf_opt.unwrap_or(est_f), km_opt.unwrap_or(est_m))
        }
    };
    let kf_norm = (((eff_kf as f64) / 7.0).clamp(-1.0, 1.0)) as f32;
    let km_val = if eff_km_str.eq_ignore_ascii_case("minor") {
        1.0_f32
    } else {
        0.0_f32
    };

    for i in 0..n {
        let row = extra.row_mut(i);
        let bpb_safe = bpb[i].max(1.0);
        row[0] = st[i] as f32;
        row[1] = ob_frac[i] as f32;
        row[2] = (((bpb[i] - bib[i]) / bpb_safe).clamp(0.0, 1.0)) as f32;
        row[3] = dp_prev[i] as f32;
        row[4] = dp_next[i] as f32;
        row[5] = ((ioi_prev_b[i].max(0.0).ln_1p() / 3.0).clamp(0.0, 2.0)) as f32;
        row[6] = ((ioi_next_b[i].max(0.0).ln_1p() / 3.0).clamp(0.0, 2.0)) as f32;
        row[7] = ((gap_next_s[i].max(0.0).ln_1p() / 2.0).clamp(0.0, 2.0)) as f32;
        row[8] = (same_pitch_next_b[i] / 8.0) as f32;
        row[9] = (next_bass_b[i] / 8.0) as f32;
        row[10] = chord_sz[i] as f32;
        row[11] = chord_rk[i] as f32;
        row[12] = is_top[i] as f32;
        row[13] = is_bot[i] as f32;
        row[14] = dur_over_ioi[i] as f32;
        row[15] = ((bib[i] / bpb_safe).clamp(0.0, 1.0)) as f32;
        row[16] = if dist_db[i] < 1e-3 { 1.0 } else { 0.0 };
        row[17] = if dist_int[i] < 1e-3 { 1.0 } else { 0.0 };
        row[18] = kf_norm;
        row[19] = km_val;
    }

    if extra_dim >= M2_PASS2_EXTRA_DIM_V3 {
        let on_q: Vec<f64> = ob.iter().map(|&b| grid.beat_to_quarter(b)).collect();
        let on_b_sec = grid.secs_to_beats(&on_sec);
        let off_b_sec = grid.secs_to_beats(&off_sec);
        let perf_dur_q: Vec<f64> = (0..n)
            .map(|i| {
                let d = grid.beat_to_quarter(off_b_sec[i]) - grid.beat_to_quarter(on_b_sec[i]);
                d.max(1.0 / 64.0)
            })
            .collect();

        let qpb0 = seg0.quarters_per_beat.max(0.25);
        let mut bar_qpb = vec![qpb0; num_bars.max(1)];
        for seg in &grid.metre_segments {
            let lo_b = seg.start_bar.max(0) as usize;
            let hi_b = (seg.end_bar.max(0) as usize).min(num_bars);
            for b in lo_b..hi_b {
                bar_qpb[b] = seg.quarters_per_beat.max(0.25);
            }
        }
        let bar_rem_q: Vec<f64> = (0..n)
            .map(|i| {
                let note_qpb = if bar_idx[i] < 0 {
                    qpb0
                } else {
                    bar_qpb[(bar_idx[i] as usize).min(num_bars - 1)]
                };
                ((bpb[i] - bib[i]).max(0.0) * note_qpb).max(1.0 / 32.0)
            })
            .collect();

        let mut next_same_staff_gap_q = vec![4.0_f64; n];
        let mut next_prox_gap_q = vec![4.0_f64; n];
        let mut has_next_same = vec![0.0_f64; n];

        for sg_opt in &staff_groups {
            let Some(sg) = sg_opt else {
                continue;
            };
            let n_grp = sg.starts.len();
            if n_grp <= 1 {
                continue;
            }
            let mut grp_q = vec![0.0_f64; n_grp];
            for g in 0..n_grp {
                let a0 = sg.starts[g];
                let a1 = sg.ends[g];
                let mut sum_b = 0.0_f64;
                for pos in a0..a1 {
                    sum_b += ob[sg.s_idx[pos]];
                }
                grp_q[g] = grid.beat_to_quarter(sum_b / ((a1 - a0) as f64));
            }
            for g in 0..(n_grp - 1) {
                let gap = (grp_q[g + 1] - grp_q[g]).max(1.0 / 32.0);
                for pos in sg.starts[g]..sg.ends[g] {
                    let ni = sg.s_idx[pos];
                    next_same_staff_gap_q[ni] = gap;
                    has_next_same[ni] = 1.0;
                }
            }
            for g in 0..(n_grp - 1) {
                let q_cur = grp_q[g];
                let a0 = sg.starts[g];
                let a1 = sg.ends[g];
                let max_g2 = n_grp.min(g + 33);
                for pos_s in a0..a1 {
                    let ni = sg.s_idx[pos_s];
                    let p_i = pitches[ni];
                    let mut found_q = next_same_staff_gap_q[ni];
                    'outer: for g2 in (g + 1)..max_g2 {
                        let dq_cand = grp_q[g2] - q_cur;
                        if dq_cand > 32.0 {
                            break;
                        }
                        for pos2 in sg.starts[g2]..sg.ends[g2] {
                            let p_c = pitches[sg.s_idx[pos2]];
                            let dp_c = (p_c - p_i).abs();
                            if dp_c <= 7 || (dp_c > 0 && dp_c % 12 == 0) {
                                found_q = dq_cand.max(1.0 / 32.0);
                                break 'outer;
                            }
                        }
                    }
                    next_prox_gap_q[ni] = found_q;
                }
            }
        }

        let mut ped_ov = vec![0.0_f64; n];
        if !pedals.is_empty() {
            let t_min = on_sec.iter().copied().fold(f64::INFINITY, f64::min) - 5.0;
            let t_max = off_sec.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 5.0;
            let mut loc_p: Vec<(f64, f64)> = pedals
                .iter()
                .filter(|p| p.offset_sec >= t_min && p.onset_sec <= t_max && p.offset_sec > p.onset_sec)
                .map(|p| (p.onset_sec, p.offset_sec))
                .collect();
            loc_p.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            if !loc_p.is_empty() {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| on_sec[a].total_cmp(&on_sec[b]).then_with(|| a.cmp(&b)));
                let mut active: BinaryHeap<Reverse<OrdFloatPair>> = BinaryHeap::new();
                let mut p_idx = 0usize;
                let n_p = loc_p.len();
                for ni in order {
                    let ns = on_sec[ni];
                    let ne = off_sec[ni];
                    if ne <= ns {
                        continue;
                    }
                    while let Some(&Reverse(OrdFloatPair(po_e, _))) = active.peek() {
                        if po_e <= ns {
                            active.pop();
                        } else {
                            break;
                        }
                    }
                    while p_idx < n_p && loc_p[p_idx].0 < ne {
                        let (po_s, po_e) = loc_p[p_idx];
                        p_idx += 1;
                        if po_e > ns {
                            active.push(Reverse(OrdFloatPair(po_e, po_s)));
                        }
                    }
                    if !active.is_empty() {
                        let mut ov_sum = 0.0_f64;
                        for &Reverse(OrdFloatPair(po_e, po_s)) in &active {
                            let lo = ns.max(po_s);
                            let hi = ne.min(po_e);
                            if hi > lo {
                                ov_sum += hi - lo;
                            }
                        }
                        ped_ov[ni] = (ov_sum / dur_sec[ni].max(0.02)).min(1.0);
                    }
                }
            }
        }

        let on0_q = on_q[0];
        let pi2 = 2.0 * std::f64::consts::PI;
        for i in 0..n {
            let row = extra.row_mut(i);
            row[20] = (next_same_staff_gap_q[i].clamp(1.0 / 32.0, 32.0).log2() / 5.0) as f32;
            row[21] = (next_prox_gap_q[i].clamp(1.0 / 32.0, 32.0).log2() / 5.0) as f32;
            row[22] = (bar_rem_q[i].clamp(1.0 / 32.0, 16.0).log2() / 4.0) as f32;
            row[23] = (pi2 * ob_frac[i]).sin() as f32;
            row[24] = (pi2 * ob_frac[i]).cos() as f32;
            row[25] = if (ob_frac[i] - 0.5).abs() <= 0.08 {
                1.0
            } else {
                0.0
            };
            row[26] = if (ob_frac[i] - 0.25)
                .abs()
                .min((ob_frac[i] - 0.75).abs())
                <= 0.08
            {
                1.0
            } else {
                0.0
            };
            let ratio_p = perf_dur_q[i].max(1.0 / 64.0) / next_same_staff_gap_q[i].max(0.05);
            row[27] = (ratio_p.log2().clamp(-4.0, 4.0) / 4.0) as f32;
            row[28] = ped_ov[i] as f32;
            row[29] = has_next_same[i] as f32;
            row[30] = (((pitches[i] as f64) - 60.0) / 32.0) as f32;
            let raw_c31 = (on_q[i] - on0_q) / 128.0;
            row[31] = if window_size.is_none() {
                raw_c31.max(0.0) as f32
            } else {
                raw_c31.clamp(0.0, 8.0) as f32
            };
            row[32] = (on_q[i].rem_euclid(2.0) - 1.0) as f32;
        }

        let mut eff_sound_dur_q = perf_dur_q.clone();
        if extra_dim >= M2_PASS2_EXTRA_DIM_V4 || return_aux {
            let (eff_off_sec, under_ped, _) = compute_effective_sounding_offsets(
                &notes[..n],
                pedals,
                offset_semantics,
                Some(&ob_key),
            );
            let eff_off_b = grid.secs_to_beats(&eff_off_sec);
            for i in 0..n {
                eff_sound_dur_q[i] =
                    (grid.beat_to_quarter(eff_off_b[i]) - grid.beat_to_quarter(on_b_sec[i]))
                        .max(1.0 / 64.0);
            }
            if extra_dim >= M2_PASS2_EXTRA_DIM_V4 {
                for i in 0..n {
                    let row = extra.row_mut(i);
                    row[33] = (eff_sound_dur_q[i].log2().clamp(-4.0, 5.0) / 5.0) as f32;
                    row[34] = ((eff_sound_dur_q[i] / perf_dur_q[i].max(1.0 / 64.0))
                        .log2()
                        .clamp(0.0, 6.0)
                        / 6.0) as f32;
                    row[35] = ((eff_sound_dur_q[i] / bar_rem_q[i].max(0.25)).clamp(0.0, 4.0) / 4.0)
                        as f32;
                    row[36] = if has_next_same[i] > 0.5 {
                        ((eff_sound_dur_q[i] / next_same_staff_gap_q[i].max(0.125)).clamp(0.0, 4.0)
                            / 4.0) as f32
                    } else {
                        0.0
                    };
                    row[37] = if under_ped[i] { 1.0 } else { 0.0 };
                }
            }
            if extra_dim >= M2_PASS2_EXTRA_DIM_V5 {
                let unc = pass1_unc.expect("validated above for extra_dim >= 43");
                for i in 0..n {
                    let row = extra.row_mut(i);
                    let src = &unc[i * M2_PASS1_UNC_DIM..(i + 1) * M2_PASS1_UNC_DIM];
                    row[38] = src[0];
                    row[39] = src[1];
                    row[40] = src[2];
                    row[41] = src[3];
                    row[42] = src[4];
                }
            }
        }

        extra.normalize_neg_zero();
        if return_aux {
            return Ok((
                extra,
                Some(Pass2ExtraAux {
                    on_q: on_q.into_iter().map(|v| normalize_zero_f32(v as f32)).collect(),
                    bar_rem_q: bar_rem_q
                        .into_iter()
                        .map(|v| normalize_zero_f32(v as f32))
                        .collect(),
                    next_same_staff_gap_q: next_same_staff_gap_q
                        .into_iter()
                        .map(|v| normalize_zero_f32(v as f32))
                        .collect(),
                    has_next_same: has_next_same.into_iter().map(|v| v > 0.5).collect(),
                    eff_sound_dur_q: eff_sound_dur_q
                        .into_iter()
                        .map(|v| normalize_zero_f32(v as f32))
                        .collect(),
                }),
            ));
        }
    }

    extra.normalize_neg_zero();
    Ok((extra, None))
}

/// Slice a `[window_notes, extra_dim]` window from whole-piece `extra_full`, resetting column 31
/// origin to `extra_full[start, 31]` and clamping to `[0.0, 8.0]`.
pub fn slice_pass2_window_extras(
    extra_full: &MatrixF32,
    start: usize,
    window_notes: usize,
    n_total: usize,
) -> MatrixF32 {
    let extra_dim = extra_full.cols;
    let mut ex_pad = MatrixF32::zeros(window_notes, extra_dim);
    if start >= n_total || start >= extra_full.rows {
        return ex_pad;
    }
    let cnt = window_notes.min(n_total - start).min(extra_full.rows - start);
    if cnt == 0 {
        return ex_pad;
    }
    let origin_c31 = if extra_dim >= M2_PASS2_EXTRA_DIM_V3 {
        extra_full.get(start, 31)
    } else {
        0.0
    };
    for loc in 0..cnt {
        let src = extra_full.row(start + loc);
        let dst = ex_pad.row_mut(loc);
        dst.copy_from_slice(src);
        if extra_dim >= M2_PASS2_EXTRA_DIM_V3 {
            dst[31] = normalize_zero_f32((src[31] - origin_c31).clamp(0.0, 8.0));
        }
    }
    ex_pad
}

/// Build deterministic Pass-2 extra features for a static dev window with optional lookahead notes.
#[allow(clippy::too_many_arguments)]
pub fn build_dev_window_pass2_extra(
    sub_notes: &[NoteEvent],
    sub_pedals: &[PedalInterval],
    offset_semantics: f64,
    grid: &BeatGridV2,
    key_fifths: Option<i32>,
    key_mode: Option<&str>,
    ob_pred: &[f64],
    st01_w: &[i32],
    extra_dim: usize,
    lookahead: Option<(&[NoteEvent], &[f64])>,
    pass1_unc: Option<&[f32]>,
) -> ScoreResult<MatrixF32> {
    let cnt = sub_notes.len();
    if let Some((sub_n_la, bp_la)) = lookahead {
        let cnt_la = sub_n_la.len();
        let (ob_la, st_la): (Vec<f64>, Vec<i32>) = if cnt_la > cnt {
            let mut ob_v = ob_pred.to_vec();
            let mut st_v = st01_w.to_vec();
            for i in cnt..cnt_la {
                ob_v.push((round_ties_even(bp_la[i] * 4.0) / 4.0).max(0.0));
                st_v.push(if sub_n_la[i].pitch < 60 { 1 } else { 0 });
            }
            (ob_v, st_v)
        } else {
            (ob_pred.to_vec(), st01_w.to_vec())
        };
        let unc_la_owned: Option<Vec<f32>> = if extra_dim >= M2_PASS2_EXTRA_DIM_V5 {
            let Some(unc) = pass1_unc else {
                return Err(ScoreError::InvalidArgument(
                    "build_dev_window_pass2_extra extra_dim=43 requires pass1_unc [cnt, 5]"
                        .to_string(),
                ));
            };
            if unc.len() < cnt * M2_PASS1_UNC_DIM {
                return Err(ScoreError::InvalidArgument(format!(
                    "pass1_unc length ({}) < required {} for cnt={cnt}",
                    unc.len(),
                    cnt * M2_PASS1_UNC_DIM
                )));
            }
            let mut v = Vec::with_capacity(cnt_la * M2_PASS1_UNC_DIM);
            v.extend_from_slice(&unc[..cnt * M2_PASS1_UNC_DIM]);
            for nt_la in &sub_n_la[cnt..cnt_la] {
                v.extend_from_slice(&[if nt_la.pitch < 60 { 1.0 } else { 0.0 }, 1.0, 0.0, 0.0, 0.0]);
            }
            Some(v)
        } else {
            pass1_unc.map(|u| u.to_vec())
        };
        let (ex_la, _) = build_pass2_extra_features(
            sub_n_la,
            grid,
            &ob_la,
            &st_la,
            key_fifths,
            key_mode,
            None,
            extra_dim,
            sub_pedals,
            offset_semantics,
            false,
            unc_la_owned.as_deref(),
        )?;
        Ok(slice_pass2_window_extras(
            &ex_la,
            0,
            M2_WINDOW_NOTES,
            cnt.min(M2_WINDOW_NOTES),
        ))
    } else {
        let (ex_w, _) = build_pass2_extra_features(
            sub_notes,
            grid,
            ob_pred,
            st01_w,
            key_fifths,
            key_mode,
            Some(M2_WINDOW_NOTES),
            extra_dim,
            sub_pedals,
            offset_semantics,
            false,
            pass1_unc,
        )?;
        Ok(ex_w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::vocabulary::ts_to_written_id;
    use score_domain::MetreSegment;
    use std::collections::BTreeMap;

    #[test]
    fn pass2_extra_38_dim_and_window_col31_origin_reset() {
        let grid = BeatGridV2::new(
            (0..20).map(|i| i as f64 * 0.5).collect(),
            vec![0, 4, 8, 12, 16],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 5,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; 20],
            Vec::new(),
            BTreeMap::new(),
        );
        let notes = vec![
            NoteEvent {
                onset_sec: 0.0,
                offset_sec: 0.5,
                pitch: 60,
                velocity: 80,
                note_id: "n0".to_string(),
            },
            NoteEvent {
                onset_sec: 1.0,
                offset_sec: 1.5,
                pitch: 64,
                velocity: 80,
                note_id: "n1".to_string(),
            },
            NoteEvent {
                onset_sec: 2.0,
                offset_sec: 3.0,
                pitch: 48,
                velocity: 75,
                note_id: "n2".to_string(),
            },
        ];
        let pedals = vec![PedalInterval {
            onset_sec: 0.0,
            offset_sec: 2.5,
            value: 1.0,
        }];
        let onsets = vec![0.0, 2.0, 4.0];
        let staves = vec![0, 0, 1];

        let (ex, aux) = build_pass2_extra_features(
            &notes,
            &grid,
            &onsets,
            &staves,
            None,
            None,
            None,
            M2_PASS2_EXTRA_DIM_V4,
            &pedals,
            0.0,
            true,
            None,
        )
        .unwrap();
        assert_eq!(ex.rows, 3);
        assert_eq!(ex.cols, M2_PASS2_EXTRA_DIM_V4);
        assert!(ex.data.iter().all(|v| v.is_finite() && !(v.to_bits() == (-0.0_f32).to_bits())));
        assert_eq!(ex.get(0, 37), 1.0); // n0 ends inside pedal
        let aux = aux.unwrap();
        assert_eq!(aux.on_q, vec![0.0, 2.0, 4.0]);

        let w = slice_pass2_window_extras(&ex, 1, M2_WINDOW_NOTES, 3);
        assert_eq!(w.rows, M2_WINDOW_NOTES);
        assert_eq!(w.get(0, 31), 0.0);
        assert!((w.get(1, 31) - ((4.0_f32 - 2.0_f32) / 128.0_f32)).abs() < 1e-6);

        // Fail-closed when extra_dim == 43 and pass1_unc is omitted
        assert!(build_pass2_extra_features(
            &notes,
            &grid,
            &onsets,
            &staves,
            None,
            None,
            None,
            M2_PASS2_EXTRA_DIM_V5,
            &pedals,
            0.0,
            false,
            None,
        )
        .is_err());

        let mut on_lg = vec![-2.0_f64; 3 * NUM_ONSET_CLASSES];
        on_lg[13] = 3.0;
        on_lg[NUM_ONSET_CLASSES + ONSET_CLASS_FALLBACK] = 2.5;
        on_lg[2 * NUM_ONSET_CLASSES + ONSET_CLASS_GRACE] = 4.0;
        let st_lg = vec![2.0_f64, -1.0, -3.0, 3.0, 0.5, 0.5];
        let unc = compute_pass1_uncertainty_5(&on_lg, &st_lg, 3).unwrap();
        assert_eq!(unc.len(), 15);
        let (ex5, _) = build_pass2_extra_features(
            &notes,
            &grid,
            &onsets,
            &staves,
            None,
            None,
            None,
            M2_PASS2_EXTRA_DIM_V5,
            &pedals,
            0.0,
            false,
            Some(&unc),
        )
        .unwrap();
        assert_eq!(ex5.cols, M2_PASS2_EXTRA_DIM_V5);
        assert!(ex5.data.iter().all(|v| v.is_finite()));
        assert!((ex5.get(0, 38) - (1.0 / (1.0 + 3.0_f64.exp())) as f32).abs() < 1e-6);
        assert!(ex5.get(1, 41) > 0.5);
        assert!(ex5.get(2, 42) > 0.8);
        assert!((ex5.get(2, 38) - 0.5).abs() < 1e-6);
    }
}

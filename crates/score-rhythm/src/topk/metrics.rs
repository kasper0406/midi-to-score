//! Reranking metrics, BLAKE2b-128 beat-sequence caching keys, BeatMetre/Model 1 priors,
//! and comparable DP normalization.

use std::collections::BTreeSet;

use score_domain::grid::BeatGridV2;
use score_domain::vocabulary::{
    DURATION_QUARTERS_VOCAB, FRAME_RATE_HZ, M1_STRIDE, NUM_WRITTEN_TS, ONSET_CLASS_FALLBACK,
    ONSET_OFFSET_BEATS,
};
use score_features::normalize_timeline_origin_sec;

use crate::beat_metre::predictions::{log_softmax_rows_f64, BeatMetrePredsView};

/// Aggregated or single-window Model 2 consistency tuple `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Model2GridMetrics {
    pub mean_onset_nll: f64,
    pub fallback_rate: f64,
    pub extreme_subdiv_rate: f64,
    pub scale_probs: Option<[f64; 3]>,
}

/// Optional Model 1 written-TS prior summaries used by `rerank_beatgrids_with_model2` and
/// `select_best_written_scale_sibling`.
#[derive(Debug, Clone)]
pub struct Model1WrittenTsSummary {
    pub wts_lp: Option<Vec<f64>>,
    pub mean_wts_lp: Option<Vec<f64>>,
    pub n_wts_classes: usize,
    pub tok_stride: usize,
    pub origin_sec: f64,
}

// RFC 7693 BLAKE2b initialization vector and message schedule permutations.
const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

#[inline(always)]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    for r in 0..12 {
        let s = &BLAKE2B_SIGMA[r % 10];
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Unkeyed RFC 7693 BLAKE2b-128 matching Python `hashlib.blake2b(digest_size=16)`.
pub fn blake2b_128(data: &[u8]) -> [u8; 16] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0010; // fanout=1, depth=1, key_len=0, out_len=16
    let mut t: u128 = 0;

    if data.is_empty() {
        let block = [0u8; 128];
        blake2b_compress(&mut h, &block, 0, true);
    } else {
        let mut offset = 0usize;
        while offset + 128 < data.len() {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[offset..offset + 128]);
            t += 128;
            blake2b_compress(&mut h, &block, t, false);
            offset += 128;
        }
        let rem = data.len() - offset;
        let mut last_block = [0u8; 128];
        last_block[..rem].copy_from_slice(&data[offset..]);
        t += rem as u128;
        blake2b_compress(&mut h, &last_block, t, true);
    }

    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h[0].to_le_bytes());
    out[8..16].copy_from_slice(&h[1].to_le_bytes());
    out
}

#[inline]
fn round_decimal_4(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    const SCALE: f64 = 10_000.0;
    let out = (x * SCALE).round_ties_even() / SCALE;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

/// Collision-free 16-byte BLAKE2b cache key hashing the 0.1 ms-quantized full beat sequence.
pub fn beat_sequence_key(beats_sec: &[f64]) -> [u8; 16] {
    let mut payload = Vec::with_capacity(8 + beats_sec.len() * 8);
    payload.extend_from_slice(&(beats_sec.len() as u64).to_le_bytes());
    for &b in beats_sec {
        payload.extend_from_slice(&round_decimal_4(b).to_le_bytes());
    }
    blake2b_128(&payload)
}

#[inline]
pub fn has_finite_scale_evidence(scale_probs: Option<[f64; 3]>) -> bool {
    let Some(arr) = scale_probs else {
        return false;
    };
    arr.iter().all(|v| v.is_finite()) && arr.iter().map(|&v| v.max(0.0)).sum::<f64>() > 0.0
}

#[inline]
pub fn parse_scale_probs(scale_probs: Option<[f64; 3]>) -> Option<[f64; 3]> {
    let arr = scale_probs?;
    if !has_finite_scale_evidence(Some(arr)) {
        return None;
    }
    let clipped = [
        arr[0].clamp(1e-6, 1.0),
        arr[1].clamp(1e-6, 1.0),
        arr[2].clamp(1e-6, 1.0),
    ];
    let tot = clipped[0] + clipped[1] + clipped[2];
    Some([clipped[0] / tot, clipped[1] / tot, clipped[2] / tot])
}

#[inline]
pub fn scale_mismatch_penalty(scale_probs: Option<[f64; 3]>) -> f64 {
    let Some(sp) = scale_probs else {
        return 0.0;
    };
    -sp[1].clamp(1e-6, 1.0).ln()
}

fn extreme_onset_indices() -> Vec<usize> {
    ONSET_OFFSET_BEATS
        .iter()
        .enumerate()
        .filter_map(|(idx, &off)| {
            if off.abs() > 1e-6
                && (off * 4.0 - (off * 4.0).round()).abs() > 1e-4
                && (off * 3.0 - (off * 3.0).round()).abs() > 1e-4
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect()
}

fn extreme_dur_indices() -> Vec<usize> {
    DURATION_QUARTERS_VOCAB
        .iter()
        .enumerate()
        .filter_map(|(idx, &q)| if q > 0.0 && q < 0.20 { Some(idx) } else { None })
        .collect()
}

/// Extract `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` from Model 2 logits.
pub fn compute_model2_grid_metrics_from_logits(
    onset_logits: &[f64],
    n_rows: usize,
    n_onset_cols: usize,
    valid_mask: &[f64],
    snap_onset_classes: &[i64],
    duration_logits: Option<(&[f64], usize)>,
    scale_logits: Option<&[f64]>,
) -> Model2GridMetrics {
    if n_rows == 0
        || n_onset_cols == 0
        || onset_logits.len() != n_rows * n_onset_cols
        || valid_mask.len() != n_rows
        || snap_onset_classes.len() != n_rows
    {
        return Model2GridMetrics {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: None,
        };
    }

    let valid_rows: Vec<usize> = valid_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| if m > 0.5 { Some(i) } else { None })
        .collect();
    let n_valid = valid_rows.len();
    if n_valid == 0 {
        return Model2GridMetrics {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: None,
        };
    }

    let ext_onset_idx: Vec<usize> = extreme_onset_indices()
        .into_iter()
        .filter(|&i| i < n_onset_cols)
        .collect();
    let fb_idx = if ONSET_CLASS_FALLBACK < n_onset_cols {
        ONSET_CLASS_FALLBACK
    } else {
        n_onset_cols - 1
    };

    let mut sum_nll = 0.0_f64;
    let mut sum_fb = 0.0_f64;
    let mut sum_ext_onset = 0.0_f64;

    for &r in &valid_rows {
        let row = &onset_logits[r * n_onset_cols..(r + 1) * n_onset_cols];
        let mut max_v = f64::NEG_INFINITY;
        for &v in row {
            if v > max_v || v.is_nan() {
                max_v = v;
            }
        }
        let mut sum_e = 0.0_f64;
        for &v in row {
            sum_e += (v - max_v).exp();
        }
        let log_sum = sum_e.ln();
        let cls = snap_onset_classes[r].clamp(0, (n_onset_cols - 1) as i64) as usize;
        sum_nll += -(row[cls] - max_v - log_sum);
        sum_fb += (row[fb_idx] - max_v - log_sum).exp();

        let mut ext_sum = 0.0_f64;
        for &ei in &ext_onset_idx {
            ext_sum += (row[ei] - max_v - log_sum).exp();
        }
        sum_ext_onset += ext_sum;
    }

    let inv_nv = 1.0 / (n_valid as f64);
    let mean_onset_nll = sum_nll * inv_nv;
    let fallback_rate = sum_fb * inv_nv;
    let ext_onset_mass = if ext_onset_idx.is_empty() {
        0.0
    } else {
        sum_ext_onset * inv_nv
    };

    let extreme_subdiv_rate = if let Some((d_lg, n_dur_cols)) = duration_logits {
        if n_dur_cols > 0 && d_lg.len() == n_rows * n_dur_cols {
            let ext_dur_idx: Vec<usize> = extreme_dur_indices()
                .into_iter()
                .filter(|&i| i < n_dur_cols)
                .collect();
            if ext_dur_idx.is_empty() {
                0.5 * ext_onset_mass
            } else {
                let mut sum_ext_dur = 0.0_f64;
                for &r in &valid_rows {
                    let row = &d_lg[r * n_dur_cols..(r + 1) * n_dur_cols];
                    let mut max_v = f64::NEG_INFINITY;
                    for &v in row {
                        if v > max_v || v.is_nan() {
                            max_v = v;
                        }
                    }
                    let mut sum_e = 0.0_f64;
                    for &v in row {
                        sum_e += (v - max_v).exp();
                    }
                    let log_sum = sum_e.ln();
                    for &ei in &ext_dur_idx {
                        sum_ext_dur += (row[ei] - max_v - log_sum).exp();
                    }
                }
                let ext_dur_mass = sum_ext_dur * inv_nv;
                0.5 * (ext_onset_mass + ext_dur_mass)
            }
        } else {
            ext_onset_mass
        }
    } else {
        ext_onset_mass
    };

    let mut scale_probs: Option<[f64; 3]> = None;
    if let Some(s_lg) = scale_logits {
        let mean_s: Option<[f64; 3]> = if s_lg.len() == n_rows * 3 {
            let mut acc = [0.0_f64; 3];
            for &r in &valid_rows {
                acc[0] += s_lg[r * 3];
                acc[1] += s_lg[r * 3 + 1];
                acc[2] += s_lg[r * 3 + 2];
            }
            Some([acc[0] * inv_nv, acc[1] * inv_nv, acc[2] * inv_nv])
        } else if s_lg.len() >= 3 && s_lg.len() != n_rows * 3 {
            Some([s_lg[0], s_lg[1], s_lg[2]])
        } else {
            None
        };
        if let Some(s_arr) = mean_s {
            if s_arr.iter().all(|v| v.is_finite()) {
                let m = s_arr[0].max(s_arr[1]).max(s_arr[2]);
                let e = [(s_arr[0] - m).exp(), (s_arr[1] - m).exp(), (s_arr[2] - m).exp()];
                let sum = e[0] + e[1] + e[2];
                if sum.is_finite() && sum > 0.0 {
                    scale_probs = Some([e[0] / sum, e[1] / sum, e[2] / sum]);
                }
            }
        }
    }

    Model2GridMetrics {
        mean_onset_nll,
        fallback_rate,
        extreme_subdiv_rate,
        scale_probs,
    }
}

/// Aggregate per-window Model 2 metrics using `window_weights` for onset/subdiv and `note_counts` for scale.
pub fn aggregate_candidate_window_metrics(
    win_metrics: &[Model2GridMetrics],
    note_counts: &[f64],
    window_weights: Option<&[f64]>,
) -> Model2GridMetrics {
    let mut w_nll = 0.0_f64;
    let mut w_fb = 0.0_f64;
    let mut w_ext = 0.0_f64;
    let mut w_scale = [0.0_f64; 3];
    let mut scale_weight_sum = 0.0_f64;
    let mut all_scale_valid = !win_metrics.is_empty();
    let mut weight_sum = 0.0_f64;

    for (wi, m) in win_metrics.iter().enumerate() {
        let w_cnt = note_counts[wi];
        let m_w = window_weights.map_or(w_cnt, |ww| ww[wi]);
        w_nll += m_w * m.mean_onset_nll;
        w_fb += m_w * m.fallback_rate;
        w_ext += m_w * m.extreme_subdiv_rate;
        match parse_scale_probs(m.scale_probs) {
            None => all_scale_valid = false,
            Some(sp) => {
                w_scale[0] += w_cnt * sp[0];
                w_scale[1] += w_cnt * sp[1];
                w_scale[2] += w_cnt * sp[2];
                scale_weight_sum += w_cnt;
            }
        }
        weight_sum += m_w;
    }

    let inv_w = 1.0 / weight_sum.max(1e-9);
    let scale_probs = if all_scale_valid && scale_weight_sum > 0.0 {
        Some([
            w_scale[0] / scale_weight_sum,
            w_scale[1] / scale_weight_sum,
            w_scale[2] / scale_weight_sum,
        ])
    } else {
        None
    };

    Model2GridMetrics {
        mean_onset_nll: w_nll * inv_w,
        fallback_rate: w_fb * inv_w,
        extreme_subdiv_rate: w_ext * inv_w,
        scale_probs,
    }
}

/// Score a candidate `BeatGridV2`'s actual grouping, written TS, and 1x-octave fit under BeatMetre.
pub fn compute_beat_metre_candidate_score(
    grid: &BeatGridV2,
    bm_preds: Option<&BeatMetrePredsView<'_>>,
    written_ts_weight: f64,
) -> f64 {
    let Some(preds) = bm_preds else {
        return 0.0;
    };
    let n_beats = grid.beats_sec.len();
    let mut score = 0.0_f64;

    if let Some((oct_arr, cols)) = preds.octave_probs {
        let rows = if cols > 0 { oct_arr.len() / cols } else { 0 };
        if rows > 0 && cols >= 2 && oct_arr.len() == rows * cols {
            let mut sum_lp = 0.0_f64;
            for r in 0..rows {
                let p1x = oct_arr[r * cols + 1].clamp(1e-4, 1.0);
                sum_lp += p1x.ln();
            }
            score += sum_lp / (rows as f64);
        }
    }

    let beat_seg = grid.beat_seg();
    let use_lut = n_beats > 0 && !grid.metre_segments.is_empty() && beat_seg.len() >= n_beats;
    let raw_ids = |b: usize| -> (usize, usize) {
        if use_lut {
            let seg = grid.metre_segments[beat_seg[b]];
            (seg.pulse_grouping_id, seg.written_ts_id)
        } else {
            let seg = grid.segment_at_beat(b as isize);
            (seg.pulse_grouping_id, seg.written_ts_id)
        }
    };

    if n_beats > 0 {
        if let Some((grp_arr, n_g)) = preds.grouping_probs {
            let rows = if n_g > 0 { grp_arr.len() / n_g } else { 0 };
            if rows > 0 && n_g > 0 && grp_arr.len() == rows * n_g {
                let n_eval = n_beats.min(rows);
                let mut sum_lp = 0.0_f64;
                for b in 0..n_eval {
                    let g_id = raw_ids(b).0.min(n_g - 1);
                    let p = grp_arr[b * n_g + g_id].clamp(1e-4, 1.0);
                    sum_lp += p.ln();
                }
                score += 0.50 * (sum_lp / (n_eval as f64));
            }
        }

        if written_ts_weight != 0.0 {
            if let Some((wts_arr, n_w)) = preds.written_ts_probs {
                let rows = if n_w > 0 { wts_arr.len() / n_w } else { 0 };
                if rows > 0 && n_w > 0 && wts_arr.len() == rows * n_w {
                    let n_eval = n_beats.min(rows);
                    let mut sum_lp = 0.0_f64;
                    for b in 0..n_eval {
                        let w_id = raw_ids(b).1.min(n_w - 1);
                        let p = wts_arr[b * n_w + w_id].clamp(1e-4, 1.0);
                        sum_lp += p.ln();
                    }
                    score += written_ts_weight * (sum_lp / (n_eval as f64));
                }
            }
        }
    }

    score
}

/// Compute length-normalized comparable DP scores across all candidates.
///
/// When `normalize_dp_scores` is true, each candidate's `dp_score_norm` is strictly per-candidate
/// per-beat (`total / cand_n_beats`) rather than divided by `cand[0].n_beats`. Because this
/// changes the relative scale across candidates with unequal beat counts, `RerankConfig::dp_weight`
/// must be re-tuned on dev before enabling `topk_rerank > 1`.
pub fn resolve_comparable_dp_norms(
    candidate_grids: &[&BeatGridV2],
    dp_scores: Option<&[f64]>,
    normalize_dp_scores: bool,
) -> Vec<f64> {
    let n_cands = candidate_grids.len();

    if let Some(scores) = dp_scores {
        return scores
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if normalize_dp_scores {
                    let n_b = candidate_grids
                        .get(i)
                        .map(|g| g.beats_sec.len().max(1) as f64)
                        .unwrap_or(1.0);
                    s / n_b
                } else {
                    s
                }
            })
            .collect();
    }

    let all_have_comp_tot = !candidate_grids.is_empty()
        && candidate_grids
            .iter()
            .all(|g| g.debug.contains_key("comparable_dp_score"));
    if all_have_comp_tot {
        return candidate_grids
            .iter()
            .map(|g| {
                let tot = g.debug["comparable_dp_score"];
                if normalize_dp_scores {
                    tot / (g.beats_sec.len().max(1) as f64)
                } else {
                    tot
                }
            })
            .collect();
    }

    let mut out = Vec::with_capacity(n_cands);
    for g in candidate_grids {
        let n_b = g.beats_sec.len().max(1) as f64;
        if normalize_dp_scores {
            if let Some(&v) = g.debug.get("comparable_dp_score_per_beat") {
                out.push(v);
            } else if let Some(&v) = g.debug.get("dp_score_per_beat") {
                out.push(v);
            } else {
                out.push(g.debug.get("dp_score").copied().unwrap_or(0.0) / n_b);
            }
        } else {
            let v = g
                .debug
                .get("comparable_dp_score")
                .or_else(|| g.debug.get("dp_score"))
                .copied()
                .unwrap_or(0.0);
            out.push(v);
        }
    }
    out
}

/// Extract Model 1 per-token and piece-mean written-TS log-probabilities.
pub fn extract_mean_written_ts_log_probs(
    written_ts_logits: Option<(&[f64], usize, usize)>,
    n_event_frames: Option<usize>,
    timeline_origin_sec: Option<f64>,
) -> Model1WrittenTsSummary {
    let default_out = Model1WrittenTsSummary {
        wts_lp: None,
        mean_wts_lp: None,
        n_wts_classes: NUM_WRITTEN_TS,
        tok_stride: M1_STRIDE,
        origin_sec: 0.0,
    };
    let Some((wts, n_t, n_c)) = written_ts_logits else {
        return default_out;
    };
    if n_c == 0 || n_t == 0 || wts.len() != n_t * n_c || !wts.iter().all(|v| v.is_finite()) {
        return Model1WrittenTsSummary {
            n_wts_classes: if n_c > 0 { n_c } else { NUM_WRITTEN_TS },
            ..default_out
        };
    }

    let wts_lp = log_softmax_rows_f64(wts, n_t, n_c);
    let mut mean_wts_lp = vec![0.0_f64; n_c];
    for t in 0..n_t {
        for c in 0..n_c {
            mean_wts_lp[c] += wts_lp[t * n_c + c];
        }
    }
    let inv_nt = 1.0 / (n_t as f64);
    for m in &mut mean_wts_lp {
        *m *= inv_nt;
    }

    let tok_stride = match n_event_frames.filter(|&nf| nf > 0) {
        Some(nf) => score_domain::numeric::round_ties_even((nf as f64) / (n_t as f64)).max(1.0)
            as usize,
        None => M1_STRIDE,
    };
    let origin_sec = normalize_timeline_origin_sec(timeline_origin_sec);

    Model1WrittenTsSummary {
        wts_lp: Some(wts_lp),
        mean_wts_lp: Some(mean_wts_lp),
        n_wts_classes: n_c,
        tok_stride,
        origin_sec,
    }
}

#[inline]
fn round_decimal_9_local(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    const SCALE: f64 = 1_000_000_000.0;
    let out = (x * SCALE).round_ties_even() / SCALE;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

/// Compute per-candidate written-TS mean log-posterior from M1 emissions or BeatMetre preds.
pub fn grid_written_ts_log_prior(
    grid: &BeatGridV2,
    m1_summary: Option<&Model1WrittenTsSummary>,
    bm_preds: Option<&BeatMetrePredsView<'_>>,
) -> f64 {
    let segs = &grid.metre_segments;
    if let Some(m1) = m1_summary {
        if let Some(mean_wts_lp) = m1.mean_wts_lp.as_deref() {
            if segs.is_empty() {
                return 0.0;
            }
            let min_mean = mean_wts_lp.iter().copied().fold(f64::INFINITY, f64::min);
            let oov_lp = min_mean.min(-((m1.n_wts_classes.max(2)) as f64).ln());
            let uniq_w: BTreeSet<usize> = segs.iter().map(|s| s.written_ts_id).collect();
            if uniq_w.len() == 1 {
                let w_id = *uniq_w.iter().next().unwrap();
                if w_id < m1.n_wts_classes && mean_wts_lp[w_id].is_finite() {
                    return mean_wts_lp[w_id];
                }
                return oov_lp;
            }
            if !grid.beats_sec.is_empty() {
                if let Some(wts_lp) = m1.wts_lp.as_deref() {
                    let n_c = m1.n_wts_classes;
                    let n_t = if n_c > 0 { wts_lp.len() / n_c } else { 0 };
                    if n_t > 0 && n_c > 0 {
                        let n_b = grid.beats_sec.len();
                        let stride_f = m1.tok_stride.max(1) as f64;
                        let beat_seg = grid.beat_seg();
                        let use_lut = beat_seg.len() >= n_b;
                        let mut sum_vals = 0.0_f64;
                        for b in 0..n_b {
                            let t_m1 = (grid.beats_sec[b] - m1.origin_sec).max(0.0);
                            let idx_f = round_decimal_9_local(t_m1 * FRAME_RATE_HZ / stride_f).floor();
                            let tok_idx = (idx_f as isize).clamp(0, (n_t - 1) as isize) as usize;
                            let w_id = if use_lut {
                                segs[beat_seg[b]].written_ts_id
                            } else {
                                grid.segment_at_beat(b as isize).written_ts_id
                            };
                            if w_id < n_c {
                                sum_vals += wts_lp[tok_idx * n_c + w_id];
                            } else {
                                sum_vals += oov_lp;
                            }
                        }
                        return sum_vals / (n_b as f64);
                    }
                }
            }
            let mut total_w = 0.0_f64;
            let mut total_bars = 0usize;
            for s in segs {
                let bars = s.end_bar.saturating_sub(s.start_bar).max(1) as usize;
                let w_id = s.written_ts_id;
                if w_id < m1.n_wts_classes && mean_wts_lp[w_id].is_finite() {
                    total_w += (bars as f64) * mean_wts_lp[w_id];
                } else {
                    total_w += (bars as f64) * oov_lp;
                }
                total_bars += bars;
            }
            return if total_bars > 0 {
                total_w / (total_bars as f64)
            } else {
                oov_lp
            };
        }
    }

    if let Some(preds) = bm_preds {
        let n_b = grid.beats_sec.len();
        if n_b > 0 {
            let owned_wts_p: Option<(Vec<f64>, usize, usize)> = if let Some((p, cols)) = preds.written_ts_probs {
                let rows = if cols > 0 { p.len() / cols } else { 0 };
                if rows > 0 && cols > 0 && p.len() == rows * cols {
                    Some((p.to_vec(), rows, cols))
                } else {
                    None
                }
            } else if let Some((lg, cols)) = preds.written_ts_logits {
                if cols > 0 && !lg.is_empty() && lg.len() % cols == 0 && lg.iter().all(|v| v.is_finite()) {
                    let rows = lg.len() / cols;
                    let lp = log_softmax_rows_f64(lg, rows, cols);
                    Some((lp.into_iter().map(|v| v.exp()).collect(), rows, cols))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((wts_arr, rows, n_w)) = owned_wts_p {
                let n_eval = n_b.min(rows);
                let oov_bm_lp = (1e-4_f64).ln();
                let beat_seg = grid.beat_seg();
                let use_lut = !segs.is_empty() && beat_seg.len() >= n_eval;
                let mut sum_lp = 0.0_f64;
                for b in 0..n_eval {
                    let w_id = if use_lut {
                        segs[beat_seg[b]].written_ts_id
                    } else {
                        grid.segment_at_beat(b as isize).written_ts_id
                    };
                    if w_id < n_w {
                        sum_lp += wts_arr[b * n_w + w_id].clamp(1e-4, 1.0).ln();
                    } else {
                        sum_lp += oov_bm_lp;
                    }
                }
                return sum_lp / (n_eval as f64);
            }
        }
    }

    0.0
}

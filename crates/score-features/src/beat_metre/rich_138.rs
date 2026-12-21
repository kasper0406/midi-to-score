//! Rich beat-relative `[N, 138]` feature extractor (`116` symbolic + `22` M1) for `ENS_v9b_eq`.
//!
//! Exact Rust port of `p5_joint_metre/p5_4_seq_features.py:extract_rich_beat_features` and
//! `p6_upstream_rtx5090/p6_1b_bm_v7_rich.py:extract_bm_rich_138`.

use score_domain::numeric::percentile_linear_f64;
use score_domain::vocabulary::{BM_FEATURE_DIM_RICH_138, BM_FEATURE_DIM_V4};
use score_domain::{NoteEvent, PedalInterval, ScoreResult};

use crate::beat_metre::{extract_beat_sync_features, M1SummaryInput};
use crate::m1::frames::normalize_zero_f32;
use crate::MatrixF32;

const SUB12_CENTERS: [f64; 12] = [
    0.0,
    1.0 / 12.0,
    2.0 / 12.0,
    3.0 / 12.0,
    4.0 / 12.0,
    5.0 / 12.0,
    6.0 / 12.0,
    7.0 / 12.0,
    8.0 / 12.0,
    9.0 / 12.0,
    10.0 / 12.0,
    11.0 / 12.0,
];
const SUB6_CENTERS: [f64; 6] = [0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0];

fn searchsorted_left(arr: &[f64], x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn searchsorted_right(arr: &[f64], x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if arr[mid] <= x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn median_f64_slice(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[inline]
fn clean_f32(v: f64) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        normalize_zero_f32(v as f32)
    }
}

/// Extract `[N, 138]` features matching `extract_bm_rich_138` (`[0:116]` rich sym + `[116:138]` M1).
///
/// Pass `m1_preds = None` for the `no_m1` pass (zeros `cols 116..138` cleanly, matching `bm_v7_rich`).
pub fn extract_bm_rich_138(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    beats_sec: &[f64],
    m1_preds: Option<&M1SummaryInput<'_>>,
    start_beat_index: usize,
    total_piece_beats: Option<usize>,
) -> ScoreResult<MatrixF32> {
    let _ = pedals;
    let n_b = beats_sec.len();
    if n_b == 0 {
        return Ok(MatrixF32::zeros(0, BM_FEATURE_DIM_RICH_138));
    }

    // Match `_extract_bm96_symbolic`: extract 96-dim BM features; if `m1_preds` is None, cols 32..48
    // and 90..96 are zeroed (extract_beat_sync_features already zeros them when m1_preds is None).
    let xbm = extract_beat_sync_features(
        notes,
        pedals,
        beats_sec,
        m1_preds,
        BM_FEATURE_DIM_V4,
        start_beat_index,
    )?;

    // Precompute sorted shift-invariant note arrays matching `p5_1_features.precompute_piece_events`
    // + `p5_4_seq_features.prepare_rich_piece_events`.
    let mut ord: Vec<(f64, f64, i32, f64)> = notes
        .iter()
        .filter(|n| n.onset_sec.is_finite())
        .map(|n| {
            let on = n.onset_sec;
            let raw_off = if n.offset_sec.is_finite() {
                n.offset_sec
            } else {
                on + 1e-4
            };
            let off = raw_off.max(on + 1e-4);
            (on, off, n.pitch, n.velocity as f64)
        })
        .collect();
    ord.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.total_cmp(&b.1))
    });

    let n_notes = ord.len();
    let mut on_s = Vec::with_capacity(n_notes);
    let mut off_s = Vec::with_capacity(n_notes);
    let mut pit = Vec::with_capacity(n_notes);
    let mut pc = Vec::with_capacity(n_notes);
    let mut is_bass = Vec::with_capacity(n_notes);
    let mut is_mid = Vec::with_capacity(n_notes);
    let mut is_treb = Vec::with_capacity(n_notes);
    let mut vel_raw = Vec::with_capacity(n_notes);
    let mut off_sorted = Vec::with_capacity(n_notes);
    let mut off_bass_sorted = Vec::new();
    let mut max_dur_piece = 1.0_f64;

    if n_notes > 0 {
        max_dur_piece = 0.0;
        for &(on, off, p, v) in &ord {
            on_s.push(on);
            off_s.push(off);
            off_sorted.push(off);
            pit.push(p);
            pc.push(p.rem_euclid(12) as usize);
            let b = p <= 55;
            let t = p >= 72;
            is_bass.push(b);
            is_treb.push(t);
            is_mid.push(!b && !t);
            if b {
                off_bass_sorted.push(off);
            }
            vel_raw.push(v);
            let d = off - on;
            if d > max_dur_piece {
                max_dur_piece = d;
            }
        }
        max_dur_piece += 1e-3;
        off_sorted.sort_by(|a, b| a.total_cmp(b));
        off_bass_sorted.sort_by(|a, b| a.total_cmp(b));
    }

    let vel_norm: Vec<f64> = if n_notes >= 4 {
        let mut sorted_v = vel_raw.clone();
        sorted_v.sort_by(|a, b| a.total_cmp(b));
        let p10 = percentile_linear_f64(&sorted_v, 10.0)?;
        let p90 = percentile_linear_f64(&sorted_v, 90.0)?;
        let span = p90 - p10;
        if span >= 5.0 {
            let denom = span.max(10.0);
            vel_raw
                .iter()
                .map(|&v| ((v - p10) / denom).clamp(0.05, 1.0))
                .collect()
        } else {
            vel_raw.iter().map(|&v| (v / 127.0).clamp(0.05, 1.0)).collect()
        }
    } else {
        vel_raw.iter().map(|&v| (v / 127.0).clamp(0.05, 1.0)).collect()
    };

    // `_compute_ibis`
    let mut ibis = vec![0.5_f64; n_b];
    if n_b >= 2 {
        for i in 0..(n_b - 1) {
            ibis[i] = (beats_sec[i + 1] - beats_sec[i]).max(0.08);
        }
        ibis[n_b - 1] = ibis[n_b - 2];
    }

    let mut rich = vec![[0.0_f64; 42]; n_b];
    let mut chroma_12 = vec![[0.0_f64; 12]; n_b];
    let mut bass_root_pc = vec![-1_i32; n_b];

    let inv_25 = 1.0 / 2.5;
    let sigma12 = 0.045_f64;
    let inv_2s12 = -0.5 / (sigma12 * sigma12);
    let sigma6 = 0.060_f64;
    let inv_2s6 = -0.5 / (sigma6 * sigma6);

    if n_notes > 0 {
        let mut dur_buf: Vec<f64> = Vec::new();
        for i in 0..n_b {
            let bt_i = beats_sec[i];
            let ibi_i = ibis[i];
            let w_lo = bt_i - 0.08 * ibi_i;
            let w_hi = bt_i + 0.92 * ibi_i;
            let olo = searchsorted_left(&on_s, w_lo);
            let ohi = searchsorted_left(&on_s, w_hi);
            let held_ta = bt_i - 0.05 * ibi_i;
            let held_tb = bt_i + 0.05 * ibi_i;
            let hlo = searchsorted_left(&on_s, held_tb - max_dur_piece);
            let hhi = searchsorted_left(&on_s, held_ta);

            let rel_lo = searchsorted_left(&off_sorted, bt_i - 0.15 * ibi_i);
            let rel_hi = searchsorted_right(&off_sorted, bt_i + 0.08 * ibi_i);
            let relb_lo = searchsorted_left(&off_bass_sorted, bt_i - 0.15 * ibi_i);
            let relb_hi = searchsorted_right(&off_bass_sorted, bt_i + 0.08 * ibi_i);
            let slo = searchsorted_left(&on_s, w_lo - max_dur_piece);
            let pon = searchsorted_left(&on_s, w_hi);

            if ohi > olo {
                let mut vel_sum = 0.0_f64;
                let mut vel_b_sum = 0.0_f64;
                let mut vel_b_raw_sum = 0.0_f64;
                let mut cnt_b = 0usize;
                let mut min_b_pit = i32::MAX;
                let mut vel_t_sum = 0.0_f64;
                let mut cnt_t = 0usize;
                let mut p_min = i32::MAX;
                let mut p_max = i32::MIN;
                let mut w12 = [0.0_f64; 12];
                let mut w6 = [0.0_f64; 6];
                dur_buf.clear();

                for j in olo..ohi {
                    let vj = vel_norm[j];
                    let pj = pit[j];
                    let gf = ((on_s[j] - bt_i) / ibi_i).rem_euclid(1.0);
                    vel_sum += vj;
                    if pj < p_min {
                        p_min = pj;
                    }
                    if pj > p_max {
                        p_max = pj;
                    }
                    dur_buf.push(off_s[j] - on_s[j]);
                    for c in 0..12 {
                        let d = (gf - SUB12_CENTERS[c]).abs();
                        let dm = d.min(1.0 - d);
                        w12[c] += (inv_2s12 * dm * dm).exp() * vj;
                    }
                    if is_bass[j] {
                        vel_b_sum += vj;
                        vel_b_raw_sum += vj;
                        cnt_b += 1;
                        if pj < min_b_pit {
                            min_b_pit = pj;
                        }
                        for c in 0..6 {
                            let d = (gf - SUB6_CENTERS[c]).abs();
                            let dm = d.min(1.0 - d);
                            w6[c] += (inv_2s6 * dm * dm).exp() * vj;
                        }
                    }
                    if is_treb[j] {
                        vel_t_sum += vj;
                        cnt_t += 1;
                    }
                }
                let vs_safe = vel_sum.max(1e-4);
                for c in 0..12 {
                    rich[i][c] = (w12[c] / vs_safe).clamp(0.0, 1.0);
                }
                if cnt_b > 0 {
                    let vb_safe = vel_b_sum.max(1e-4);
                    for c in 0..6 {
                        rich[i][12 + c] = (w6[c] / vb_safe).clamp(0.0, 1.0);
                    }
                    bass_root_pc[i] = min_b_pit.rem_euclid(12);
                    rich[i][33] = vel_b_raw_sum / (cnt_b as f64);
                }
                rich[i][31] = ((p_max - p_min) as f64 / 60.0).clamp(0.0, 2.0);
                rich[i][32] = vel_sum / ((ohi - olo) as f64);
                if cnt_t > 0 {
                    rich[i][34] = vel_t_sum / (cnt_t as f64);
                }
                let med_d = median_f64_slice(&mut dur_buf);
                rich[i][35] = ((med_d / ibi_i).max(0.08).log2() / 3.0).clamp(-1.0, 1.5);
                rich[i][37] = 0.0;
            } else {
                rich[i][37] = 1.0;
            }

            if hhi > hlo {
                let mut cnt_tot = 0usize;
                let mut cnt_b = 0usize;
                let mut cnt_m = 0usize;
                let mut cnt_t = 0usize;
                for j in hlo..hhi {
                    if off_s[j] > held_tb {
                        cnt_tot += 1;
                        if is_bass[j] {
                            cnt_b += 1;
                        } else if is_mid[j] {
                            cnt_m += 1;
                        } else if is_treb[j] {
                            cnt_t += 1;
                        }
                    }
                }
                if cnt_tot > 0 {
                    rich[i][18] = (cnt_tot as f64).ln_1p() * inv_25;
                    rich[i][19] = (cnt_b as f64).ln_1p() * inv_25;
                    rich[i][20] = (cnt_m as f64).ln_1p() * inv_25;
                    rich[i][21] = (cnt_t as f64).ln_1p() * inv_25;
                }
            }

            rich[i][22] = (rel_hi.saturating_sub(rel_lo) as f64).ln_1p() * inv_25;
            rich[i][23] = (relb_hi.saturating_sub(relb_lo) as f64).ln_1p() * inv_25;

            let mut has_bridge = false;
            if hhi > hlo {
                let b_end = bt_i + 0.95 * ibi_i;
                for j in hlo..hhi {
                    if off_s[j] > b_end {
                        has_bridge = true;
                        break;
                    }
                }
            }
            if !has_bridge {
                rich[i][36] = if pon < n_notes {
                    let gap = (on_s[pon] - (bt_i + ibi_i)).max(0.0);
                    ((gap / ibi_i) / 2.0).min(1.0)
                } else {
                    1.0
                };
            }

            if ohi > slo {
                let mut row_ch = [0.0_f64; 12];
                let mut any_act = false;
                for j in slo..ohi {
                    let ov = off_s[j].min(w_hi) - on_s[j].max(w_lo);
                    if ov > 1e-4 {
                        any_act = true;
                        row_ch[pc[j]] += vel_norm[j] * (ov / ibi_i).clamp(0.05, 1.0).sqrt();
                    }
                }
                if any_act {
                    let mut n2 = 0.0_f64;
                    for &v in &row_ch {
                        n2 += v * v;
                    }
                    let cn = n2.sqrt();
                    if cn > 1e-8 {
                        for c in 0..12 {
                            chroma_12[i][c] = row_ch[c] / cn;
                        }
                    }
                }
            }
        }
    } else {
        for r in &mut rich {
            r[36] = 1.0;
            r[37] = 1.0;
        }
    }

    // [24..28) Sustained chroma novelty k=1..4
    for (col_off, lag) in (1usize..=4).enumerate() {
        if n_b > lag {
            for i in lag..n_b {
                let mut dot = 0.0_f64;
                let mut n1 = 0.0_f64;
                let mut n0 = 0.0_f64;
                for c in 0..12 {
                    let a = chroma_12[i][c];
                    let b = chroma_12[i - lag][c];
                    dot += a * b;
                    n1 += a * a;
                    n0 += b * b;
                }
                if n1.sqrt() > 1e-6 && n0.sqrt() > 1e-6 {
                    rich[i][24 + col_off] = (1.0 - dot).clamp(0.0, 2.0);
                }
            }
        }
    }
    // [28..31) Bass pc change k=2..4
    for (col_off, lag) in (2usize..=4).enumerate() {
        if n_b > lag {
            for i in lag..n_b {
                if bass_root_pc[i] >= 0
                    && bass_root_pc[i - lag] >= 0
                    && bass_root_pc[i] != bass_root_pc[i - lag]
                {
                    rich[i][28 + col_off] = 1.0;
                }
            }
        }
    }

    // Crop-safe global boundary position channels for cols [112..116] (rich[38..42])
    let s0 = start_beat_index;
    let tot = total_piece_beats.unwrap_or(s0 + n_b).max(s0 + n_b);
    let denom = (tot.saturating_sub(1)).max(1) as f64;
    let last_idx = tot.saturating_sub(1) as f64;
    for i in 0..n_b {
        let g = (s0 + i) as f64;
        rich[i][38] = if s0 + i == 0 { 1.0 } else { 0.0 };
        rich[i][39] = if s0 + i + 1 == tot { 1.0 } else { 0.0 };
        rich[i][40] = (-((last_idx - g) / 4.0)).exp();
        rich[i][41] = g / denom;
    }

    // Assemble [N, 138]: xbm[0:32], xbm[48:90], rich[0:42], xbm[32:48], xbm[90:96]
    let mut out = MatrixF32::zeros(n_b, BM_FEATURE_DIM_RICH_138);
    for i in 0..n_b {
        let src = xbm.row(i);
        let dst = out.row_mut(i);
        dst[0..32].copy_from_slice(&src[0..32]);
        dst[32..74].copy_from_slice(&src[48..90]);
        for c in 0..42 {
            dst[74 + c] = clean_f32(rich[i][c]);
        }
        if m1_preds.is_some() {
            dst[116..132].copy_from_slice(&src[32..48]);
            dst[132..138].copy_from_slice(&src[90..96]);
        }
    }
    out.normalize_neg_zero();
    Ok(out)
}

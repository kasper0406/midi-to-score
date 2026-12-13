//! Model 1 overlapping window planning, padded batch assembly, Hann stitching, and calibration.

use std::collections::BTreeMap;

use score_domain::numeric::hanning;
use score_domain::vocabulary::{
    M1_GLOBAL_DIM, M1_GLOBAL_STRIDE, M1_STRIDE, NUM_EVENT_CLASSES, NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
};
use score_domain::{ScoreError, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::m1::{
    extract_global_context_frames, slice_model1_global_window, slice_model1_window,
};
use crate::MatrixF32;

/// Single padded inference batch ready for Model 1 execution.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1WindowBatch {
    pub x: Vec<f32>,
    pub valid_mask: Vec<f32>,
    pub x_global: Option<Vec<f32>>,
    pub global_mask: Option<Vec<f32>>,
    pub starts: Vec<usize>,
    pub real_n: usize,
    pub pad_b: usize,
}

/// Complete window schedule and padded batches for one piece under Model 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1WindowPlan {
    pub total_frames: usize,
    pub total_tokens: usize,
    pub window_frames: usize,
    pub feature_dim: usize,
    pub global_tokens: usize,
    pub starts: Vec<usize>,
    pub batches: Vec<Model1WindowBatch>,
}

/// Borrowed raw logit/prediction windows collected across all Model 1 window starts `[W, ...]`.
#[derive(Debug, Clone, Copy)]
pub struct Model1WindowOutputs<'a> {
    pub event_logits: &'a [f32],
    pub ibi_logits: &'a [f32],
    pub phase_sc: &'a [f32],
    pub subframe: &'a [f32],
    pub subbeat_logits: Option<&'a [f32]>,
    pub grouping_logits: &'a [f32],
    pub written_ts_logits: &'a [f32],
    pub ts_change_logits: &'a [f32],
}

/// Stitched piece-level 50 Hz / 25 Hz Model 1 emissions matching `predict_piece_model1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1StitchedPredictions {
    pub total_frames: usize,
    pub total_tokens: usize,
    pub event_logits: MatrixF32,
    pub event_probs: MatrixF32,
    pub ibi_probs: MatrixF32,
    pub phase_sc: MatrixF32,
    pub subframe: Vec<f32>,
    pub subbeat_probs: Vec<f32>,
    pub grouping_logits: MatrixF32,
    pub written_ts_logits: MatrixF32,
    pub ts_change_probs: Vec<f32>,
}

/// Choose the compact XLA/ANE padding bucket `(1, 2, 4, 6, 8)` capped at `batch_size`.
pub fn model1_batch_pad_bucket(real_n: usize, batch_size: usize) -> usize {
    let eff_bs = batch_size.max(real_n).max(1);
    for b_cap in [1usize, 2, 4, 6, 8] {
        if real_n <= b_cap && b_cap <= eff_bs {
            return b_cap;
        }
    }
    eff_bs
}

/// Plan stride-aligned Model 1 window starts covering `[0, total_frames)` including tail frames.
pub fn plan_model1_starts(
    total_frames: usize,
    window_frames: usize,
    hop_frames: usize,
) -> ScoreResult<Vec<usize>> {
    if window_frames == 0 || hop_frames == 0 {
        return Err(ScoreError::InvalidArgument(
            "window_frames and hop_frames must be >= 1".to_string(),
        ));
    }
    if window_frames % M1_STRIDE != 0 {
        return Err(ScoreError::InvalidArgument(format!(
            "window_frames ({window_frames}) must be a multiple of M1_STRIDE ({M1_STRIDE})"
        )));
    }
    let end = total_frames.saturating_sub(window_frames) + 1;
    let mut starts: Vec<usize> = (0..end.max(1)).step_by(hop_frames).collect();
    if starts.is_empty() || starts.last().copied().unwrap() + window_frames < total_frames {
        let raw_last = total_frames.saturating_sub(window_frames);
        let last_s = raw_last.div_ceil(M1_STRIDE) * M1_STRIDE;
        if starts.is_empty() || last_s != starts[starts.len() - 1] {
            starts.push(last_s);
        }
    }
    Ok(starts)
}

/// Slice and batch local + global Model 1 windows from whole-piece 50 Hz features `x_full`.
pub fn plan_model1_windows(
    x_full: &MatrixF32,
    window_frames: usize,
    hop_frames: usize,
    batch_size: usize,
    expected_dim: usize,
    global_tokens: usize,
) -> ScoreResult<Model1WindowPlan> {
    if batch_size == 0 {
        return Err(ScoreError::InvalidArgument(
            "batch_size must be >= 1".to_string(),
        ));
    }
    if x_full.cols < expected_dim {
        return Err(ScoreError::InvalidArgument(format!(
            "Model 1 expects {expected_dim} input channels, got {}",
            x_full.cols
        )));
    }
    let total_frames = x_full.rows;
    let total_tokens = total_frames.div_ceil(M1_STRIDE);

    // Trim extra columns when an older checkpoint expects fewer input channels (e.g. 284 -> 272).
    let trimmed_owned;
    let x_use: &MatrixF32 = if x_full.cols > expected_dim {
        let mut mat = MatrixF32::zeros(total_frames, expected_dim);
        for r in 0..total_frames {
            let src_row = x_full.row(r);
            mat.row_mut(r).copy_from_slice(&src_row[..expected_dim]);
        }
        trimmed_owned = mat;
        &trimmed_owned
    } else {
        x_full
    };

    let starts = plan_model1_starts(total_frames, window_frames, hop_frames)?;
    let g_full = if global_tokens > 0 {
        Some(extract_global_context_frames(x_use, M1_GLOBAL_STRIDE)?)
    } else {
        None
    };

    let mut batches = Vec::with_capacity(starts.len().div_ceil(batch_size));
    for chunk_starts in starts.chunks(batch_size) {
        let real_n = chunk_starts.len();
        let pad_b = model1_batch_pad_bucket(real_n, batch_size);

        let mut x_batch = Vec::with_capacity(pad_b * window_frames * expected_dim);
        let mut m_batch = Vec::with_capacity(pad_b * window_frames);
        let mut xg_batch = if global_tokens > 0 {
            Some(Vec::with_capacity(pad_b * global_tokens * M1_GLOBAL_DIM))
        } else {
            None
        };
        let mut gm_batch = if global_tokens > 0 {
            Some(Vec::with_capacity(pad_b * global_tokens))
        } else {
            None
        };

        let mut last_xw: Option<Vec<f32>> = None;
        let mut last_mw: Option<Vec<f32>> = None;
        let mut last_xg: Option<Vec<f32>> = None;
        let mut last_gm: Option<Vec<f32>> = None;

        for &s in chunk_starts {
            let win = slice_model1_window(x_use, None, s as isize, window_frames)?;
            x_batch.extend_from_slice(&win.x_win.data);
            m_batch.extend_from_slice(&win.valid_mask);
            last_xw = Some(win.x_win.data);
            last_mw = Some(win.valid_mask);

            if global_tokens > 0 {
                let gw = slice_model1_global_window(
                    g_full.as_ref(),
                    s as isize,
                    window_frames,
                    global_tokens,
                    M1_GLOBAL_STRIDE,
                )?;
                xg_batch.as_mut().unwrap().extend_from_slice(&gw.x_global.data);
                gm_batch.as_mut().unwrap().extend_from_slice(&gw.global_mask);
                last_xg = Some(gw.x_global.data);
                last_gm = Some(gw.global_mask);
            }
        }

        if let (Some(lx), Some(lm)) = (&last_xw, &last_mw) {
            while x_batch.len() < pad_b * window_frames * expected_dim {
                x_batch.extend_from_slice(lx);
                m_batch.extend_from_slice(lm);
                if let (Some(xg_b), Some(gm_b), Some(lxg), Some(lgm)) =
                    (&mut xg_batch, &mut gm_batch, &last_xg, &last_gm)
                {
                    xg_b.extend_from_slice(lxg);
                    gm_b.extend_from_slice(lgm);
                }
            }
        }

        batches.push(Model1WindowBatch {
            x: x_batch,
            valid_mask: m_batch,
            x_global: xg_batch,
            global_mask: gm_batch,
            starts: chunk_starts.to_vec(),
            real_n,
            pad_b,
        });
    }

    Ok(Model1WindowPlan {
        total_frames,
        total_tokens,
        window_frames,
        feature_dim: expected_dim,
        global_tokens,
        starts,
        batches,
    })
}

#[inline]
fn sigmoid_clamped_f32(x: f32) -> f32 {
    let clamped = x.clamp(-30.0_f32, 30.0_f32);
    1.0_f32 / (1.0_f32 + (-clamped).exp())
}

fn validate_len(name: &str, actual: usize, expected: usize) -> ScoreResult<()> {
    if actual != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "Model 1 '{name}' length {actual} != expected {expected}"
        )));
    }
    Ok(())
}

fn apply_logit_offsets_inplace(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    offsets: Option<&Vec<f64>>,
) -> ScoreResult<()> {
    let Some(off) = offsets else {
        return Ok(());
    };
    if off.is_empty() {
        return Ok(());
    }
    if off.len() != cols {
        return Err(ScoreError::InvalidArgument(format!(
            "prior_logit_offsets length {} != head dim {cols}",
            off.len()
        )));
    }
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            data[base + c] += off[c] as f32;
        }
    }
    Ok(())
}

/// Stitch overlapping Model 1 window logits onto the piece's 50 Hz / 25 Hz timeline.
pub fn stitch_model1_predictions(
    total_frames: usize,
    window_frames: usize,
    starts: &[usize],
    outputs: &Model1WindowOutputs<'_>,
    event_temp: f64,
    event_bias: Option<[f64; NUM_EVENT_CLASSES]>,
    prior_logit_offsets: Option<&BTreeMap<String, Vec<f64>>>,
) -> ScoreResult<Model1StitchedPredictions> {
    if window_frames == 0 || window_frames % M1_STRIDE != 0 {
        return Err(ScoreError::InvalidArgument(format!(
            "invalid window_frames ({window_frames})"
        )));
    }
    if !event_temp.is_finite() || event_temp <= 0.0 {
        return Err(ScoreError::InvalidArgument(format!(
            "event_temp must be finite and > 0 (got {event_temp})"
        )));
    }

    let w_count = starts.len();
    let tok_win = window_frames / M1_STRIDE;
    let total_tokens = total_frames.div_ceil(M1_STRIDE);

    validate_len(
        "event_logits",
        outputs.event_logits.len(),
        w_count * window_frames * NUM_EVENT_CLASSES,
    )?;
    validate_len(
        "ibi_logits",
        outputs.ibi_logits.len(),
        w_count * window_frames * NUM_IBI_BINS,
    )?;
    validate_len("phase_sc", outputs.phase_sc.len(), w_count * window_frames * 2)?;
    validate_len("subframe", outputs.subframe.len(), w_count * window_frames)?;
    if let Some(sb) = outputs.subbeat_logits {
        validate_len("subbeat_logits", sb.len(), w_count * window_frames)?;
    }
    validate_len(
        "grouping_logits",
        outputs.grouping_logits.len(),
        w_count * tok_win * NUM_PULSE_GROUPINGS,
    )?;
    validate_len(
        "written_ts_logits",
        outputs.written_ts_logits.len(),
        w_count * tok_win * NUM_WRITTEN_TS,
    )?;
    validate_len(
        "ts_change_logits",
        outputs.ts_change_logits.len(),
        w_count * tok_win,
    )?;

    if total_frames == 0 {
        return Ok(Model1StitchedPredictions {
            total_frames: 0,
            total_tokens: 0,
            event_logits: MatrixF32::zeros(0, NUM_EVENT_CLASSES),
            event_probs: MatrixF32::zeros(0, NUM_EVENT_CLASSES),
            ibi_probs: MatrixF32::zeros(0, NUM_IBI_BINS),
            phase_sc: MatrixF32::zeros(0, 2),
            subframe: Vec::new(),
            subbeat_probs: Vec::new(),
            grouping_logits: MatrixF32::zeros(0, NUM_PULSE_GROUPINGS),
            written_ts_logits: MatrixF32::zeros(0, NUM_WRITTEN_TS),
            ts_change_probs: Vec::new(),
        });
    }

    let hann_f: Vec<f32> = hanning(window_frames)
        .into_iter()
        .map(|v| (v as f32).max(0.05_f32))
        .collect();
    let hann_t: Vec<f32> = hanning(tok_win)
        .into_iter()
        .map(|v| (v as f32).max(0.05_f32))
        .collect();

    let mut acc_ev = vec![0.0_f64; total_frames * NUM_EVENT_CLASSES];
    let mut acc_ibi = vec![0.0_f64; total_frames * NUM_IBI_BINS];
    let mut acc_ph = vec![0.0_f64; total_frames * 2];
    let mut acc_sf = vec![0.0_f64; total_frames];
    let mut acc_sb = vec![0.0_f64; total_frames];
    let mut w_f = vec![0.0_f64; total_frames];

    let mut acc_grp = vec![0.0_f64; total_tokens * NUM_PULSE_GROUPINGS];
    let mut acc_wts = vec![0.0_f64; total_tokens * NUM_WRITTEN_TS];
    let mut acc_chg = vec![0.0_f64; total_tokens];
    let mut w_t = vec![0.0_f64; total_tokens];

    let mut ibi_probs_win = [0.0_f32; NUM_IBI_BINS];

    for (win_i, &s) in starts.iter().enumerate() {
        if s > total_frames {
            continue;
        }
        let flen = window_frames.min(total_frames - s);
        if flen == 0 {
            continue;
        }
        let at_start = s == 0;
        let at_end = s + flen >= total_frames;

        let ev_base = win_i * window_frames * NUM_EVENT_CLASSES;
        let ibi_base = win_i * window_frames * NUM_IBI_BINS;
        let ph_base = win_i * window_frames * 2;
        let sf_base = win_i * window_frames;

        for loc in 0..flen {
            let mut wf = hann_f[loc];
            if at_start {
                wf = wf.max(0.5_f32);
            }
            if at_end {
                wf = wf.max(0.5_f32);
            }
            let gf = s + loc;

            // Event logits
            let e_src = &outputs.event_logits
                [ev_base + loc * NUM_EVENT_CLASSES..ev_base + (loc + 1) * NUM_EVENT_CLASSES];
            let e_dst = &mut acc_ev[gf * NUM_EVENT_CLASSES..(gf + 1) * NUM_EVENT_CLASSES];
            for c in 0..NUM_EVENT_CLASSES {
                e_dst[c] += (e_src[c] * wf) as f64;
            }

            // Softmax IBI probabilities per frame window before Hann weighting
            let i_src =
                &outputs.ibi_logits[ibi_base + loc * NUM_IBI_BINS..ibi_base + (loc + 1) * NUM_IBI_BINS];
            let mut max_ibi = f32::NEG_INFINITY;
            for &v in i_src {
                if v > max_ibi || v.is_nan() {
                    max_ibi = v;
                }
            }
            let mut sum_exp_ibi = 0.0_f32;
            for c in 0..NUM_IBI_BINS {
                let e = (i_src[c] - max_ibi).exp();
                ibi_probs_win[c] = e;
                sum_exp_ibi += e;
            }
            let inv_sum_ibi = 1.0_f32 / sum_exp_ibi.max(1e-12_f32);
            let i_dst = &mut acc_ibi[gf * NUM_IBI_BINS..(gf + 1) * NUM_IBI_BINS];
            for c in 0..NUM_IBI_BINS {
                let p = ibi_probs_win[c] * inv_sum_ibi;
                i_dst[c] += (p * wf) as f64;
            }

            // Phase sin/cos & subframe & subbeat
            let p_src = &outputs.phase_sc[ph_base + loc * 2..ph_base + (loc + 1) * 2];
            acc_ph[gf * 2] += (p_src[0] * wf) as f64;
            acc_ph[gf * 2 + 1] += (p_src[1] * wf) as f64;
            acc_sf[gf] += (outputs.subframe[sf_base + loc] * wf) as f64;
            if let Some(sb_all) = outputs.subbeat_logits {
                let sb_p = sigmoid_clamped_f32(sb_all[sf_base + loc]);
                acc_sb[gf] += (sb_p * wf) as f64;
            }
            w_f[gf] += wf as f64;
        }

        let ts_idx = s / M1_STRIDE;
        let tlen = tok_win.min(total_tokens.saturating_sub(ts_idx));
        if tlen > 0 {
            let grp_base = win_i * tok_win * NUM_PULSE_GROUPINGS;
            let wts_base = win_i * tok_win * NUM_WRITTEN_TS;
            let chg_base = win_i * tok_win;
            for loc in 0..tlen {
                let wt = hann_t[loc];
                let gt = ts_idx + loc;

                let g_src = &outputs.grouping_logits
                    [grp_base + loc * NUM_PULSE_GROUPINGS..grp_base + (loc + 1) * NUM_PULSE_GROUPINGS];
                let g_dst = &mut acc_grp[gt * NUM_PULSE_GROUPINGS..(gt + 1) * NUM_PULSE_GROUPINGS];
                for c in 0..NUM_PULSE_GROUPINGS {
                    g_dst[c] += (g_src[c] * wt) as f64;
                }

                let w_src = &outputs.written_ts_logits
                    [wts_base + loc * NUM_WRITTEN_TS..wts_base + (loc + 1) * NUM_WRITTEN_TS];
                let w_dst = &mut acc_wts[gt * NUM_WRITTEN_TS..(gt + 1) * NUM_WRITTEN_TS];
                for c in 0..NUM_WRITTEN_TS {
                    w_dst[c] += (w_src[c] * wt) as f64;
                }

                let chg_p = sigmoid_clamped_f32(outputs.ts_change_logits[chg_base + loc]);
                acc_chg[gt] += (chg_p * wt) as f64;
                w_t[gt] += wt as f64;
            }
        }
    }

    let mut ev_logits_vec = vec![0.0_f32; total_frames * NUM_EVENT_CLASSES];
    let mut ibi_probs_vec = vec![0.0_f32; total_frames * NUM_IBI_BINS];
    let mut phase_sc_vec = vec![0.0_f32; total_frames * 2];
    let mut subframe_vec = vec![0.0_f32; total_frames];
    let mut subbeat_vec = vec![0.0_f32; total_frames];

    for f in 0..total_frames {
        let wf_safe = w_f[f].max(1e-6);
        for c in 0..NUM_EVENT_CLASSES {
            ev_logits_vec[f * NUM_EVENT_CLASSES + c] =
                (acc_ev[f * NUM_EVENT_CLASSES + c] / wf_safe) as f32;
        }
        let mut ibi_sum = 0.0_f32;
        for c in 0..NUM_IBI_BINS {
            let v = (acc_ibi[f * NUM_IBI_BINS + c] / wf_safe) as f32;
            ibi_probs_vec[f * NUM_IBI_BINS + c] = v;
            ibi_sum += v;
        }
        let ibi_denom = ibi_sum.max(1e-8_f32);
        for c in 0..NUM_IBI_BINS {
            ibi_probs_vec[f * NUM_IBI_BINS + c] =
                normalize_zero_f32(ibi_probs_vec[f * NUM_IBI_BINS + c] / ibi_denom);
        }
        phase_sc_vec[f * 2] = normalize_zero_f32((acc_ph[f * 2] / wf_safe) as f32);
        phase_sc_vec[f * 2 + 1] = normalize_zero_f32((acc_ph[f * 2 + 1] / wf_safe) as f32);
        subframe_vec[f] = normalize_zero_f32((acc_sf[f] / wf_safe) as f32);
        subbeat_vec[f] = normalize_zero_f32((acc_sb[f] / wf_safe) as f32);
    }

    if let Some(offsets) = prior_logit_offsets {
        apply_logit_offsets_inplace(
            &mut ev_logits_vec,
            total_frames,
            NUM_EVENT_CLASSES,
            offsets.get("event_logits"),
        )?;
    }

    if (event_temp - 1.0).abs() > 0.0 {
        let inv_t = 1.0_f32 / (event_temp as f32);
        for v in &mut ev_logits_vec {
            *v *= inv_t;
        }
    }
    if let Some(bias) = event_bias {
        for f in 0..total_frames {
            for c in 0..NUM_EVENT_CLASSES {
                ev_logits_vec[f * NUM_EVENT_CLASSES + c] += bias[c] as f32;
            }
        }
    }
    for v in &mut ev_logits_vec {
        *v = normalize_zero_f32(*v);
    }

    let mut ev_probs_vec = vec![0.0_f32; total_frames * NUM_EVENT_CLASSES];
    for f in 0..total_frames {
        let base = f * NUM_EVENT_CLASSES;
        let row = &ev_logits_vec[base..base + NUM_EVENT_CLASSES];
        let mut max_v = f32::NEG_INFINITY;
        for &v in row {
            if v > max_v || v.is_nan() {
                max_v = v;
            }
        }
        let mut sum_e = 0.0_f32;
        for c in 0..NUM_EVENT_CLASSES {
            let e = (row[c] - max_v).exp();
            ev_probs_vec[base + c] = e;
            sum_e += e;
        }
        for c in 0..NUM_EVENT_CLASSES {
            ev_probs_vec[base + c] = normalize_zero_f32(ev_probs_vec[base + c] / sum_e);
        }
    }

    let mut grp_vec = vec![0.0_f32; total_tokens * NUM_PULSE_GROUPINGS];
    let mut wts_vec = vec![0.0_f32; total_tokens * NUM_WRITTEN_TS];
    let mut chg_vec = vec![0.0_f32; total_tokens];
    for t in 0..total_tokens {
        let wt_safe = w_t[t].max(1e-6);
        for c in 0..NUM_PULSE_GROUPINGS {
            grp_vec[t * NUM_PULSE_GROUPINGS + c] =
                normalize_zero_f32((acc_grp[t * NUM_PULSE_GROUPINGS + c] / wt_safe) as f32);
        }
        for c in 0..NUM_WRITTEN_TS {
            wts_vec[t * NUM_WRITTEN_TS + c] =
                normalize_zero_f32((acc_wts[t * NUM_WRITTEN_TS + c] / wt_safe) as f32);
        }
        chg_vec[t] = normalize_zero_f32((acc_chg[t] / wt_safe) as f32);
    }

    if let Some(offsets) = prior_logit_offsets {
        apply_logit_offsets_inplace(
            &mut grp_vec,
            total_tokens,
            NUM_PULSE_GROUPINGS,
            offsets.get("grouping_logits"),
        )?;
        apply_logit_offsets_inplace(
            &mut wts_vec,
            total_tokens,
            NUM_WRITTEN_TS,
            offsets.get("written_ts_logits"),
        )?;
    }

    Ok(Model1StitchedPredictions {
        total_frames,
        total_tokens,
        event_logits: MatrixF32::from_vec(ev_logits_vec, total_frames, NUM_EVENT_CLASSES)?,
        event_probs: MatrixF32::from_vec(ev_probs_vec, total_frames, NUM_EVENT_CLASSES)?,
        ibi_probs: MatrixF32::from_vec(ibi_probs_vec, total_frames, NUM_IBI_BINS)?,
        phase_sc: MatrixF32::from_vec(phase_sc_vec, total_frames, 2)?,
        subframe: subframe_vec,
        subbeat_probs: subbeat_vec,
        grouping_logits: MatrixF32::from_vec(grp_vec, total_tokens, NUM_PULSE_GROUPINGS)?,
        written_ts_logits: MatrixF32::from_vec(wts_vec, total_tokens, NUM_WRITTEN_TS)?,
        ts_change_probs: chg_vec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::vocabulary::{M1_HOP_FRAMES, M1_INPUT_DIM_V7, M1_WINDOW_FRAMES};

    #[test]
    fn model1_window_starts_and_hann_stitching_calibration() {
        let starts = plan_model1_starts(2000, M1_WINDOW_FRAMES, M1_HOP_FRAMES).unwrap();
        assert_eq!(starts, vec![0, 464]);

        let x_full = MatrixF32::zeros(2000, M1_INPUT_DIM_V7);
        let plan =
            plan_model1_windows(&x_full, M1_WINDOW_FRAMES, M1_HOP_FRAMES, 8, M1_INPUT_DIM_V7, 192)
                .unwrap();
        assert_eq!(plan.batches.len(), 1);
        assert_eq!(plan.batches[0].real_n, 2);
        assert_eq!(plan.batches[0].pad_b, 2);
        assert_eq!(plan.batches[0].x.len(), 2 * M1_WINDOW_FRAMES * M1_INPUT_DIM_V7);
        assert!(plan.batches[0].x_global.is_some());

        let w_count = starts.len();
        let tok_win = M1_WINDOW_FRAMES / M1_STRIDE;
        let ev_w = vec![0.0_f32; w_count * M1_WINDOW_FRAMES * NUM_EVENT_CLASSES];
        let ibi_w = vec![0.0_f32; w_count * M1_WINDOW_FRAMES * NUM_IBI_BINS];
        let ph_w = vec![0.5_f32; w_count * M1_WINDOW_FRAMES * 2];
        let sf_w = vec![0.1_f32; w_count * M1_WINDOW_FRAMES];
        let sb_w = vec![0.0_f32; w_count * M1_WINDOW_FRAMES];
        let grp_w = vec![1.0_f32; w_count * tok_win * NUM_PULSE_GROUPINGS];
        let wts_w = vec![-0.5_f32; w_count * tok_win * NUM_WRITTEN_TS];
        let chg_w = vec![0.0_f32; w_count * tok_win];

        let out = Model1WindowOutputs {
            event_logits: &ev_w,
            ibi_logits: &ibi_w,
            phase_sc: &ph_w,
            subframe: &sf_w,
            subbeat_logits: Some(&sb_w),
            grouping_logits: &grp_w,
            written_ts_logits: &wts_w,
            ts_change_logits: &chg_w,
        };
        let stitched = stitch_model1_predictions(
            2000,
            M1_WINDOW_FRAMES,
            &starts,
            &out,
            1.0,
            Some([0.0, 0.4, 0.2]),
            None,
        )
        .unwrap();
        assert_eq!(stitched.event_logits.rows, 2000);
        assert_eq!(stitched.grouping_logits.rows, 1000);
        assert!((stitched.event_logits.get(0, 1) - 0.4_f32).abs() < 1e-6);
        assert!((stitched.subbeat_probs[0] - 0.5_f32).abs() < 1e-6);
        let p_sum: f32 = stitched.ibi_probs.row(0).iter().sum();
        assert!((p_sum - 1.0_f32).abs() < 1e-5);
    }
}

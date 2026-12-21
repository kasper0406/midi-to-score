//! Model 1 overlapping window planning, padded batch assembly, Hann stitching, and calibration.

use std::collections::BTreeMap;
use std::sync::Arc;

use score_domain::config::ModelBucketContract;
use score_domain::numeric::hanning;
use score_domain::vocabulary::{
    FRAME_HOP_SEC, M1_GLOBAL_DIM, M1_GLOBAL_DIM_V13, M1_GLOBAL_STRIDE, M1_STRIDE,
    NUM_EVENT_CLASSES, NUM_IBI_BINS, NUM_IBI_BINS_55, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
};
use score_domain::{NoteEvent, PedalInterval, ScoreError, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::m1::{
    extract_event_clusters_window_v14, extract_global_context_frames,
    extract_global_context_frames_70, slice_model1_global_window, slice_model1_window,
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
pub fn plan_model1_windows_v13(
    x_full: &MatrixF32,
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    window_frames: usize,
    hop_frames: usize,
    batch_size: usize,
    expected_dim: usize,
    global_tokens: usize,
    global_dim: usize,
    event_tokens: usize,
    gap_sec: f64,
) -> ScoreResult<Model1WindowPlanV13> {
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
    let starts = plan_model1_starts(total_frames, window_frames, hop_frames)?;
    let g_full = if global_tokens > 0 {
        if global_dim == M1_GLOBAL_DIM_V13 {
            Some(extract_global_context_frames_70(x_full, M1_GLOBAL_STRIDE)?)
        } else {
            Some(extract_global_context_frames(x_full, M1_GLOBAL_STRIDE)?)
        }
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
            Some(Vec::with_capacity(pad_b * global_tokens * global_dim))
        } else {
            None
        };
        let mut gm_batch = if global_tokens > 0 {
            Some(Vec::with_capacity(pad_b * global_tokens))
        } else {
            None
        };
        let mut ef_batch = if event_tokens > 0 {
            Some(Vec::with_capacity(pad_b * event_tokens * 48))
        } else {
            None
        };
        let mut et_batch = if event_tokens > 0 {
            Some(Vec::with_capacity(pad_b * event_tokens))
        } else {
            None
        };
        let mut em_batch = if event_tokens > 0 {
            Some(Vec::with_capacity(pad_b * event_tokens))
        } else {
            None
        };

        let mut last_xw: Option<Vec<f32>> = None;
        let mut last_mw: Option<Vec<f32>> = None;
        let mut last_xg: Option<Vec<f32>> = None;
        let mut last_gm: Option<Vec<f32>> = None;
        let mut last_ef: Option<Vec<f32>> = None;
        let mut last_et: Option<Vec<f32>> = None;
        let mut last_em: Option<Vec<f32>> = None;

        for &s in chunk_starts {
            let win = slice_model1_window(x_full, None, s as isize, window_frames)?;
            let v_frames = win.valid_mask.iter().filter(|&&v| v > 0.5).count();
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
            if event_tokens > 0 {
                let ev = extract_event_clusters_window_v14(
                    notes,
                    pedals,
                    (s as f64) * FRAME_HOP_SEC,
                    v_frames,
                    event_tokens,
                    gap_sec,
                )?;
                ef_batch.as_mut().unwrap().extend_from_slice(&ev.ev_feats.data);
                et_batch.as_mut().unwrap().extend_from_slice(&ev.ev_times);
                em_batch.as_mut().unwrap().extend_from_slice(&ev.ev_mask);
                last_ef = Some(ev.ev_feats.data);
                last_et = Some(ev.ev_times);
                last_em = Some(ev.ev_mask);
            }
        }

        if let (Some(lx), Some(lm)) = (&last_xw, &last_mw) {
            for _ in real_n..pad_b {
                x_batch.extend_from_slice(lx);
                m_batch.extend_from_slice(lm);
                if let (Some(xg_b), Some(gm_b), Some(lxg), Some(lgm)) =
                    (&mut xg_batch, &mut gm_batch, &last_xg, &last_gm)
                {
                    xg_b.extend_from_slice(lxg);
                    gm_b.extend_from_slice(lgm);
                }
                if let (Some(ef_b), Some(et_b), Some(em_b), Some(lef), Some(let_), Some(lem)) =
                    (&mut ef_batch, &mut et_batch, &mut em_batch, &last_ef, &last_et, &last_em)
                {
                    ef_b.extend_from_slice(lef);
                    et_b.extend_from_slice(let_);
                    em_b.extend_from_slice(lem);
                }
            }
        }

        batches.push(Model1WindowBatchV13 {
            x: Arc::new(x_batch),
            valid_mask: Arc::new(m_batch),
            x_global: xg_batch.map(Arc::new),
            global_mask: gm_batch.map(Arc::new),
            ev_feats: ef_batch.map(Arc::new),
            ev_times: et_batch.map(Arc::new),
            ev_mask: em_batch.map(Arc::new),
            starts: chunk_starts.to_vec(),
            real_n,
            pad_b,
        });
    }

    Ok(Model1WindowPlanV13 {
        total_frames,
        total_tokens,
        window_frames,
        feature_dim: expected_dim,
        global_tokens,
        global_dim,
        event_tokens,
        starts,
        batches,
    })
}

/// Padded batch for `M1_v13` (7 inputs) or `Model1Long` (5 inputs) using shared `Arc<Vec<f32>>` buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1WindowBatchV13 {
    pub x: Arc<Vec<f32>>,
    pub valid_mask: Arc<Vec<f32>>,
    pub x_global: Option<Arc<Vec<f32>>>,
    pub global_mask: Option<Arc<Vec<f32>>>,
    pub ev_feats: Option<Arc<Vec<f32>>>,
    pub ev_times: Option<Arc<Vec<f32>>>,
    pub ev_mask: Option<Arc<Vec<f32>>>,
    pub starts: Vec<usize>,
    pub real_n: usize,
    pub pad_b: usize,
}

/// Complete window schedule for `M1_v13`.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1WindowPlanV13 {
    pub total_frames: usize,
    pub total_tokens: usize,
    pub window_frames: usize,
    pub feature_dim: usize,
    pub global_tokens: usize,
    pub global_dim: usize,
    pub event_tokens: usize,
    pub starts: Vec<usize>,
    pub batches: Vec<Model1WindowBatchV13>,
}

/// Complete bucket-selected window schedule for `Model1Long` (`XS/S/M/L` + exact `L_slide -> M_slide -> S_slide -> stitched_61s` cascade).
#[derive(Debug, Clone, PartialEq)]
pub struct Model1LongWindowPlan {
    pub bucket_label: String,
    pub contract_key: String,
    pub window_frames: usize,
    pub max_events: usize,
    pub total_frames: usize,
    pub total_tokens: usize,
    pub feature_dim: usize,
    pub raw_clusters: usize,
    pub fallback_used: bool,
    pub starts: Vec<usize>,
    pub batches: Vec<Model1WindowBatchV13>,
}

/// Select the smallest whole-piece bucket or exact research sliding cascade (`p7_s4_w7_3_m1_v14v2.py:3541`).
pub fn plan_model1_long_windows(
    x_full: &MatrixF32,
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    buckets: &[ModelBucketContract],
    gap_sec: f64,
) -> ScoreResult<Model1LongWindowPlan> {
    if buckets.is_empty() {
        return Err(ScoreError::InvalidArgument(
            "plan_model1_long_windows requires non-empty buckets".to_string(),
        ));
    }
    let total_frames = x_full.rows;
    let total_tokens = total_frames.div_ceil(M1_STRIDE);
    let feature_dim = x_full.cols;

    // Sort ascending by window_frames for smallest-fit whole-piece selection
    let mut sorted_b: Vec<&ModelBucketContract> = buckets.iter().collect();
    sorted_b.sort_by_key(|b| (b.window_frames, b.max_events));

    let max_w = sorted_b.iter().map(|b| b.window_frames).max().unwrap();
    let max_e = sorted_b.iter().map(|b| b.max_events).max().unwrap();
    let smallest_b = sorted_b[0];

    let build_batches = |b: &ModelBucketContract,
                         starts: &[usize],
                         ev_list: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>|
     -> ScoreResult<Vec<Model1WindowBatchV13>> {
        let wf = b.window_frames;
        let mut batches = Vec::with_capacity(starts.len());
        for (i, &sf) in starts.iter().enumerate() {
            let win = slice_model1_window(x_full, None, sf as isize, wf)?;
            let (ef, et, em) = ev_list[i].clone();
            batches.push(Model1WindowBatchV13 {
                x: Arc::new(win.x_win.data),
                valid_mask: Arc::new(win.valid_mask),
                x_global: None,
                global_mask: None,
                ev_feats: Some(Arc::new(ef)),
                ev_times: Some(Arc::new(et)),
                ev_mask: Some(Arc::new(em)),
                starts: vec![sf],
                real_n: 1,
                pad_b: 1,
            });
        }
        Ok(batches)
    };

    if total_frames == 0 {
        let ev0 = extract_event_clusters_window_v14(notes, pedals, 0.0, 0, smallest_b.max_events, gap_sec)?;
        let batches = build_batches(
            smallest_b,
            &[0],
            vec![(ev0.ev_feats.data, ev0.ev_times, ev0.ev_mask)],
        )?;
        return Ok(Model1LongWindowPlan {
            bucket_label: smallest_b.name.clone(),
            contract_key: smallest_b.contract_key.clone(),
            window_frames: smallest_b.window_frames,
            max_events: smallest_b.max_events,
            total_frames,
            total_tokens,
            feature_dim,
            raw_clusters: 0,
            fallback_used: false,
            starts: vec![0],
            batches,
        });
    }

    // Whole-piece first fit using actual encoded frames and raw cluster count
    if total_frames <= max_w {
        let ev_full = extract_event_clusters_window_v14(notes, pedals, 0.0, total_frames, max_e, gap_sec)?;
        let raw_c = ev_full.raw_count;
        if raw_c <= max_e {
            for b in &sorted_b {
                if total_frames <= b.window_frames && raw_c <= b.max_events {
                    let e_max = b.max_events;
                    // Truncate padded event rows down to b.max_events (identical to Python ef_full[:e_max])
                    let mut ef_sub = Vec::with_capacity(e_max * 48);
                    for r in 0..e_max {
                        ef_sub.extend_from_slice(ev_full.ev_feats.row(r));
                    }
                    let et_sub = ev_full.ev_times[..e_max].to_vec();
                    let em_sub = ev_full.ev_mask[..e_max].to_vec();
                    let batches = build_batches(b, &[0], vec![(ef_sub, et_sub, em_sub)])?;
                    return Ok(Model1LongWindowPlan {
                        bucket_label: b.name.clone(),
                        contract_key: b.contract_key.clone(),
                        window_frames: b.window_frames,
                        max_events: b.max_events,
                        total_frames,
                        total_tokens,
                        feature_dim,
                        raw_clusters: raw_c,
                        fallback_used: false,
                        starts: vec![0],
                        batches,
                    });
                }
            }
        }
    }

    // Sliding cascade matching `p7_s4_w7_3_m1_v14v2.py:3541`: L_slide -> M_slide -> S_slide -> stitched_61s (XS)
    let mut cascade: Vec<(&ModelBucketContract, String)> = Vec::new();
    for &b in sorted_b.iter().rev() {
        if b.window_frames > smallest_b.window_frames {
            cascade.push((b, format!("{}_slide", b.name)));
        }
    }
    cascade.push((smallest_b, "stitched_61s".to_string()));

    for (b, label) in cascade {
        let starts = plan_model1_starts(total_frames, b.window_frames, b.hop_frames)?;
        let mut ev_list = Vec::with_capacity(starts.len());
        let mut overflow_any = false;
        let mut max_raw = 0usize;
        for &sf in &starts {
            let vf = b.window_frames.min(total_frames.saturating_sub(sf));
            let ev = extract_event_clusters_window_v14(
                notes,
                pedals,
                (sf as f64) * FRAME_HOP_SEC,
                vf,
                b.max_events,
                gap_sec,
            )?;
            if ev.raw_count > max_raw {
                max_raw = ev.raw_count;
            }
            if ev.overflow && label != "stitched_61s" {
                overflow_any = true;
                break;
            }
            ev_list.push((ev.ev_feats.data, ev.ev_times, ev.ev_mask));
        }
        if !overflow_any {
            let batches = build_batches(b, &starts, ev_list)?;
            return Ok(Model1LongWindowPlan {
                bucket_label: label,
                contract_key: b.contract_key.clone(),
                window_frames: b.window_frames,
                max_events: b.max_events,
                total_frames,
                total_tokens,
                feature_dim,
                raw_clusters: max_raw,
                fallback_used: true,
                starts,
                batches,
            });
        }
    }

    Err(ScoreError::InvalidArgument(
        "failed to build Model1Long window plan".to_string(),
    ))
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

/// Stitched piece-level 50 Hz / 25 Hz 55-bin Model 1 emissions (`M1_v13` / `Model1Long` / blended).
#[derive(Debug, Clone, PartialEq)]
pub struct Model1StitchedPredictions55 {
    pub total_frames: usize,
    pub total_tokens: usize,
    pub event_logits: MatrixF32,
    pub event_probs: MatrixF32,
    pub ibi_probs: MatrixF32,    // 49-bin folded
    pub ibi_probs_55: MatrixF32, // 55-bin native
    pub phase_sc: MatrixF32,
    pub subframe: Vec<f32>,
    pub subbeat_probs: Vec<f32>,
    pub grouping_logits: MatrixF32,
    pub written_ts_logits: MatrixF32,
    pub ts_change_probs: Vec<f32>,
}

fn log_softmax_row_f64(src: &[f32], dst: &mut [f64]) {
    let mut mx = f64::NEG_INFINITY;
    for &v in src {
        let fv = v as f64;
        if fv > mx || fv.is_nan() {
            mx = fv;
        }
    }
    let mut sum_e = 0.0_f64;
    for (i, &v) in src.iter().enumerate() {
        let e = (v as f64 - mx).exp();
        dst[i] = e;
        sum_e += e;
    }
    let lse = mx + sum_e.max(1e-300).ln();
    for (i, &v) in src.iter().enumerate() {
        dst[i] = v as f64 - lse;
    }
}

fn softmax_row_f64_inplace(buf: &mut [f64]) {
    let mut mx = f64::NEG_INFINITY;
    for &v in buf.iter() {
        if v > mx || v.is_nan() {
            mx = v;
        }
    }
    let mut sum_e = 0.0_f64;
    for v in buf.iter_mut() {
        let e = (*v - mx).exp();
        *v = e;
        sum_e += e;
    }
    let denom = sum_e.max(1e-300);
    for v in buf.iter_mut() {
        *v /= denom;
    }
}

/// Exact port of `p7_s4_w6_2_m1_v13.stitch_m1_v13_predictions` (prob-sum 55->49 fold + Hann prob avg).
pub fn stitch_model1_v13_55(
    total_frames: usize,
    window_frames: usize,
    starts: &[usize],
    outputs: &Model1WindowOutputs<'_>,
    event_temp: f64,
    event_bias: Option<[f64; NUM_EVENT_CLASSES]>,
) -> ScoreResult<Model1StitchedPredictions55> {
    let w_count = starts.len();
    validate_len(
        "ibi_logits_55",
        outputs.ibi_logits.len(),
        w_count * window_frames * NUM_IBI_BINS_55,
    )?;

    // Fold 55-bin logits -> 49-bin logits via logsumexp on [48:55] before calling legacy stitch_model1_predictions
    let mut ibi_49_logits = vec![0.0_f32; w_count * window_frames * NUM_IBI_BINS];
    for idx in 0..(w_count * window_frames) {
        let src = &outputs.ibi_logits[idx * NUM_IBI_BINS_55..(idx + 1) * NUM_IBI_BINS_55];
        let dst = &mut ibi_49_logits[idx * NUM_IBI_BINS..(idx + 1) * NUM_IBI_BINS];
        dst[..48].copy_from_slice(&src[..48]);
        let mut mx = f64::NEG_INFINITY;
        for &v in &src[48..NUM_IBI_BINS_55] {
            let fv = v as f64;
            if fv > mx || fv.is_nan() {
                mx = fv;
            }
        }
        let mut s = 0.0_f64;
        for &v in &src[48..NUM_IBI_BINS_55] {
            s += (v as f64 - mx).exp();
        }
        dst[48] = (mx + s.max(1e-300).ln()) as f32;
    }

    let legacy_out = Model1WindowOutputs {
        event_logits: outputs.event_logits,
        ibi_logits: &ibi_49_logits,
        phase_sc: outputs.phase_sc,
        subframe: outputs.subframe,
        subbeat_logits: outputs.subbeat_logits,
        grouping_logits: outputs.grouping_logits,
        written_ts_logits: outputs.written_ts_logits,
        ts_change_logits: outputs.ts_change_logits,
    };
    let base = stitch_model1_predictions(
        total_frames,
        window_frames,
        starts,
        &legacy_out,
        event_temp,
        event_bias,
        None,
    )?;

    if total_frames == 0 {
        return Ok(Model1StitchedPredictions55 {
            total_frames: 0,
            total_tokens: 0,
            event_logits: base.event_logits,
            event_probs: base.event_probs,
            ibi_probs: base.ibi_probs,
            ibi_probs_55: MatrixF32::zeros(0, NUM_IBI_BINS_55),
            phase_sc: base.phase_sc,
            subframe: base.subframe,
            subbeat_probs: base.subbeat_probs,
            grouping_logits: base.grouping_logits,
            written_ts_logits: base.written_ts_logits,
            ts_change_probs: base.ts_change_probs,
        });
    }

    let hann_f: Vec<f32> = hanning(window_frames)
        .into_iter()
        .map(|v| (v as f32).max(0.05_f32))
        .collect();
    let mut acc_ibi55 = vec![0.0_f64; total_frames * NUM_IBI_BINS_55];
    let mut w_f = vec![0.0_f64; total_frames];
    let mut row_p = [0.0_f64; NUM_IBI_BINS_55];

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
        let ibi_base = win_i * window_frames * NUM_IBI_BINS_55;
        for loc in 0..flen {
            let mut wf = hann_f[loc];
            if at_start {
                wf = wf.max(0.5_f32);
            }
            if at_end {
                wf = wf.max(0.5_f32);
            }
            let src = &outputs.ibi_logits
                [ibi_base + loc * NUM_IBI_BINS_55..ibi_base + (loc + 1) * NUM_IBI_BINS_55];
            let mut mx = f64::NEG_INFINITY;
            for &v in src {
                let fv = v as f64;
                if fv > mx || fv.is_nan() {
                    mx = fv;
                }
            }
            let mut sum_e = 0.0_f64;
            for c in 0..NUM_IBI_BINS_55 {
                let e = (src[c] as f64 - mx).exp();
                row_p[c] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e.max(1e-300);
            let gf = s + loc;
            let dst = &mut acc_ibi55[gf * NUM_IBI_BINS_55..(gf + 1) * NUM_IBI_BINS_55];
            let wf64 = wf as f64;
            for c in 0..NUM_IBI_BINS_55 {
                dst[c] += (row_p[c] * inv_s) * wf64;
            }
            w_f[gf] += wf64;
        }
    }

    let mut ibi55_vec = vec![0.0_f32; total_frames * NUM_IBI_BINS_55];
    for f in 0..total_frames {
        let ws = w_f[f].max(1e-6);
        let mut s = 0.0_f32;
        for c in 0..NUM_IBI_BINS_55 {
            let v = (acc_ibi55[f * NUM_IBI_BINS_55 + c] / ws) as f32;
            ibi55_vec[f * NUM_IBI_BINS_55 + c] = v;
            s += v;
        }
        let d = s.max(1e-8_f32);
        for c in 0..NUM_IBI_BINS_55 {
            ibi55_vec[f * NUM_IBI_BINS_55 + c] =
                normalize_zero_f32(ibi55_vec[f * NUM_IBI_BINS_55 + c] / d);
        }
    }

    Ok(Model1StitchedPredictions55 {
        total_frames,
        total_tokens: base.total_tokens,
        event_logits: base.event_logits,
        event_probs: base.event_probs,
        ibi_probs: base.ibi_probs,
        ibi_probs_55: MatrixF32::from_vec(ibi55_vec, total_frames, NUM_IBI_BINS_55)?,
        phase_sc: base.phase_sc,
        subframe: base.subframe,
        subbeat_probs: base.subbeat_probs,
        grouping_logits: base.grouping_logits,
        written_ts_logits: base.written_ts_logits,
        ts_change_probs: base.ts_change_probs,
    })
}

/// Exact port of `p7_s4_w7_0_dp_and_taxonomy.stitch_m1_v14_log_predictions` (Hann log-softmax PoE).
pub fn stitch_model1_v14_log_55(
    total_frames: usize,
    window_frames: usize,
    starts: &[usize],
    outputs: &Model1WindowOutputs<'_>,
    event_temp: f64,
    event_bias: Option<[f64; NUM_EVENT_CLASSES]>,
) -> ScoreResult<Model1StitchedPredictions55> {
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

    validate_len("event_logits", outputs.event_logits.len(), w_count * window_frames * NUM_EVENT_CLASSES)?;
    validate_len("ibi_logits_55", outputs.ibi_logits.len(), w_count * window_frames * NUM_IBI_BINS_55)?;
    validate_len("phase_sc", outputs.phase_sc.len(), w_count * window_frames * 2)?;
    validate_len("subframe", outputs.subframe.len(), w_count * window_frames)?;
    if let Some(sb) = outputs.subbeat_logits {
        validate_len("subbeat_logits", sb.len(), w_count * window_frames)?;
    }
    validate_len("grouping_logits", outputs.grouping_logits.len(), w_count * tok_win * NUM_PULSE_GROUPINGS)?;
    validate_len("written_ts_logits", outputs.written_ts_logits.len(), w_count * tok_win * NUM_WRITTEN_TS)?;
    validate_len("ts_change_logits", outputs.ts_change_logits.len(), w_count * tok_win)?;

    if total_frames == 0 {
        return Ok(Model1StitchedPredictions55 {
            total_frames: 0,
            total_tokens: 0,
            event_logits: MatrixF32::zeros(0, NUM_EVENT_CLASSES),
            event_probs: MatrixF32::zeros(0, NUM_EVENT_CLASSES),
            ibi_probs: MatrixF32::zeros(0, NUM_IBI_BINS),
            ibi_probs_55: MatrixF32::zeros(0, NUM_IBI_BINS_55),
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

    let mut acc_ev_lp = vec![0.0_f64; total_frames * NUM_EVENT_CLASSES];
    let mut acc_ibi_lp = vec![0.0_f64; total_frames * NUM_IBI_BINS_55];
    let mut acc_ph = vec![0.0_f64; total_frames * 2];
    let mut acc_sf = vec![0.0_f64; total_frames];
    let mut acc_sb = vec![0.0_f64; total_frames];
    let mut w_f = vec![0.0_f64; total_frames];

    let mut acc_grp_lp = vec![0.0_f64; total_tokens * NUM_PULSE_GROUPINGS];
    let mut acc_wts_lp = vec![0.0_f64; total_tokens * NUM_WRITTEN_TS];
    let mut acc_chg = vec![0.0_f64; total_tokens];
    let mut w_t = vec![0.0_f64; total_tokens];

    let inv_t = (1.0 / event_temp) as f32;
    let scale_ev = (event_temp - 1.0).abs() > 0.0;
    let mut ev_tmp = [0.0_f32; NUM_EVENT_CLASSES];
    let mut ev_lp = [0.0_f64; NUM_EVENT_CLASSES];
    let mut ibi_lp = [0.0_f64; NUM_IBI_BINS_55];
    let mut grp_lp = [0.0_f64; NUM_PULSE_GROUPINGS];
    let mut wts_lp = [0.0_f64; NUM_WRITTEN_TS];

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
        let ibi_base = win_i * window_frames * NUM_IBI_BINS_55;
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
            let wf64 = wf as f64;
            let gf = s + loc;

            let e_src = &outputs.event_logits
                [ev_base + loc * NUM_EVENT_CLASSES..ev_base + (loc + 1) * NUM_EVENT_CLASSES];
            if scale_ev {
                for c in 0..NUM_EVENT_CLASSES {
                    ev_tmp[c] = e_src[c] * inv_t;
                }
                log_softmax_row_f64(&ev_tmp, &mut ev_lp);
            } else {
                log_softmax_row_f64(e_src, &mut ev_lp);
            }
            let e_dst = &mut acc_ev_lp[gf * NUM_EVENT_CLASSES..(gf + 1) * NUM_EVENT_CLASSES];
            for c in 0..NUM_EVENT_CLASSES {
                e_dst[c] += ev_lp[c] * wf64;
            }

            let i_src = &outputs.ibi_logits
                [ibi_base + loc * NUM_IBI_BINS_55..ibi_base + (loc + 1) * NUM_IBI_BINS_55];
            log_softmax_row_f64(i_src, &mut ibi_lp);
            let i_dst = &mut acc_ibi_lp[gf * NUM_IBI_BINS_55..(gf + 1) * NUM_IBI_BINS_55];
            for c in 0..NUM_IBI_BINS_55 {
                i_dst[c] += ibi_lp[c] * wf64;
            }

            let p_src = &outputs.phase_sc[ph_base + loc * 2..ph_base + (loc + 1) * 2];
            acc_ph[gf * 2] += (p_src[0] as f64) * wf64;
            acc_ph[gf * 2 + 1] += (p_src[1] as f64) * wf64;
            acc_sf[gf] += (outputs.subframe[sf_base + loc] as f64) * wf64;
            if let Some(sb_all) = outputs.subbeat_logits {
                acc_sb[gf] += (sigmoid_clamped_f32(sb_all[sf_base + loc]) as f64) * wf64;
            }
            w_f[gf] += wf64;
        }

        // Note: NO endpoint floor on token weights, matching `model1.rs` & `stitch_m1_v14_log_predictions`.
        let ts_idx = s / M1_STRIDE;
        let tlen = tok_win.min(total_tokens.saturating_sub(ts_idx));
        if tlen > 0 {
            let grp_base = win_i * tok_win * NUM_PULSE_GROUPINGS;
            let wts_base = win_i * tok_win * NUM_WRITTEN_TS;
            let chg_base = win_i * tok_win;
            for loc in 0..tlen {
                let wt64 = hann_t[loc] as f64;
                let gt = ts_idx + loc;
                let g_src = &outputs.grouping_logits
                    [grp_base + loc * NUM_PULSE_GROUPINGS..grp_base + (loc + 1) * NUM_PULSE_GROUPINGS];
                log_softmax_row_f64(g_src, &mut grp_lp);
                let g_dst = &mut acc_grp_lp[gt * NUM_PULSE_GROUPINGS..(gt + 1) * NUM_PULSE_GROUPINGS];
                for c in 0..NUM_PULSE_GROUPINGS {
                    g_dst[c] += grp_lp[c] * wt64;
                }
                let w_src = &outputs.written_ts_logits
                    [wts_base + loc * NUM_WRITTEN_TS..wts_base + (loc + 1) * NUM_WRITTEN_TS];
                log_softmax_row_f64(w_src, &mut wts_lp);
                let w_dst = &mut acc_wts_lp[gt * NUM_WRITTEN_TS..(gt + 1) * NUM_WRITTEN_TS];
                for c in 0..NUM_WRITTEN_TS {
                    w_dst[c] += wts_lp[c] * wt64;
                }
                acc_chg[gt] += (sigmoid_clamped_f32(outputs.ts_change_logits[chg_base + loc]) as f64) * wt64;
                w_t[gt] += wt64;
            }
        }
    }

    let mut ev_logits_vec = vec![0.0_f32; total_frames * NUM_EVENT_CLASSES];
    let mut ev_probs_vec = vec![0.0_f32; total_frames * NUM_EVENT_CLASSES];
    let mut ibi55_vec = vec![0.0_f32; total_frames * NUM_IBI_BINS_55];
    let mut ibi49_vec = vec![0.0_f32; total_frames * NUM_IBI_BINS];
    let mut phase_sc_vec = vec![0.0_f32; total_frames * 2];
    let mut subframe_vec = vec![0.0_f32; total_frames];
    let mut subbeat_vec = vec![0.0_f32; total_frames];
    let mut lp_ev_row = [0.0_f64; NUM_EVENT_CLASSES];
    let mut lp_ibi55_row = [0.0_f64; NUM_IBI_BINS_55];
    let mut lp_ibi49_row = [0.0_f64; NUM_IBI_BINS];

    for f in 0..total_frames {
        let ws = w_f[f].max(1e-6);
        for c in 0..NUM_EVENT_CLASSES {
            let mut v = (acc_ev_lp[f * NUM_EVENT_CLASSES + c] / ws) as f32;
            if let Some(bias) = event_bias {
                v += bias[c] as f32;
            }
            v = normalize_zero_f32(v);
            ev_logits_vec[f * NUM_EVENT_CLASSES + c] = v;
            lp_ev_row[c] = v as f64;
        }
        softmax_row_f64_inplace(&mut lp_ev_row);
        let ev_sum: f32 = lp_ev_row.iter().map(|&x| x as f32).sum::<f32>().max(1e-8);
        for c in 0..NUM_EVENT_CLASSES {
            ev_probs_vec[f * NUM_EVENT_CLASSES + c] = normalize_zero_f32((lp_ev_row[c] as f32) / ev_sum);
        }

        for c in 0..NUM_IBI_BINS_55 {
            lp_ibi55_row[c] = acc_ibi_lp[f * NUM_IBI_BINS_55 + c] / ws;
        }
        // Fold 55 -> 49 via logsumexp on [48:55]
        lp_ibi49_row[..48].copy_from_slice(&lp_ibi55_row[..48]);
        let mut t_max = f64::NEG_INFINITY;
        for &v in &lp_ibi55_row[48..NUM_IBI_BINS_55] {
            if v > t_max {
                t_max = v;
            }
        }
        let mut t_sum = 0.0_f64;
        for &v in &lp_ibi55_row[48..NUM_IBI_BINS_55] {
            t_sum += (v - t_max).exp();
        }
        lp_ibi49_row[48] = t_max + t_sum.max(1e-300).ln();

        softmax_row_f64_inplace(&mut lp_ibi55_row);
        let s55: f32 = lp_ibi55_row.iter().map(|&x| x as f32).sum::<f32>().max(1e-8);
        for c in 0..NUM_IBI_BINS_55 {
            ibi55_vec[f * NUM_IBI_BINS_55 + c] = normalize_zero_f32((lp_ibi55_row[c] as f32) / s55);
        }

        softmax_row_f64_inplace(&mut lp_ibi49_row);
        let s49: f32 = lp_ibi49_row.iter().map(|&x| x as f32).sum::<f32>().max(1e-8);
        for c in 0..NUM_IBI_BINS {
            ibi49_vec[f * NUM_IBI_BINS + c] = normalize_zero_f32((lp_ibi49_row[c] as f32) / s49);
        }

        phase_sc_vec[f * 2] = normalize_zero_f32((acc_ph[f * 2] / ws) as f32);
        phase_sc_vec[f * 2 + 1] = normalize_zero_f32((acc_ph[f * 2 + 1] / ws) as f32);
        subframe_vec[f] = normalize_zero_f32((acc_sf[f] / ws) as f32);
        subbeat_vec[f] = normalize_zero_f32((acc_sb[f] / ws) as f32);
    }

    let mut grp_vec = vec![0.0_f32; total_tokens * NUM_PULSE_GROUPINGS];
    let mut wts_vec = vec![0.0_f32; total_tokens * NUM_WRITTEN_TS];
    let mut chg_vec = vec![0.0_f32; total_tokens];
    for t in 0..total_tokens {
        let wt = w_t[t].max(1e-6);
        for c in 0..NUM_PULSE_GROUPINGS {
            grp_vec[t * NUM_PULSE_GROUPINGS + c] =
                normalize_zero_f32((acc_grp_lp[t * NUM_PULSE_GROUPINGS + c] / wt) as f32);
        }
        for c in 0..NUM_WRITTEN_TS {
            wts_vec[t * NUM_WRITTEN_TS + c] =
                normalize_zero_f32((acc_wts_lp[t * NUM_WRITTEN_TS + c] / wt) as f32);
        }
        chg_vec[t] = normalize_zero_f32((acc_chg[t] / wt) as f32);
    }

    Ok(Model1StitchedPredictions55 {
        total_frames,
        total_tokens,
        event_logits: MatrixF32::from_vec(ev_logits_vec, total_frames, NUM_EVENT_CLASSES)?,
        event_probs: MatrixF32::from_vec(ev_probs_vec, total_frames, NUM_EVENT_CLASSES)?,
        ibi_probs: MatrixF32::from_vec(ibi49_vec, total_frames, NUM_IBI_BINS)?,
        ibi_probs_55: MatrixF32::from_vec(ibi55_vec, total_frames, NUM_IBI_BINS_55)?,
        phase_sc: MatrixF32::from_vec(phase_sc_vec, total_frames, 2)?,
        subframe: subframe_vec,
        subbeat_probs: subbeat_vec,
        grouping_logits: MatrixF32::from_vec(grp_vec, total_tokens, NUM_PULSE_GROUPINGS)?,
        written_ts_logits: MatrixF32::from_vec(wts_vec, total_tokens, NUM_WRITTEN_TS)?,
        ts_change_probs: chg_vec,
    })
}

/// Exact port of `p7_s4_w7_3_m1_v14v2.blend_emissions_log_domain`.
///
/// PoE on `event_probs` & `ibi_probs_55`, prob-sum fold `ibi_49[:, 48] = sum(ibi_55[:, 48:])`,
/// linear blend on `phase_sc`, `subframe`, `subbeat_probs`, `grouping_logits`, `written_ts_logits`, `ts_change_probs`.
pub fn blend_m1_emissions_log_domain(
    em_a: &Model1StitchedPredictions55,
    em_b: &Model1StitchedPredictions55,
    w_b: f64,
) -> ScoreResult<Model1StitchedPredictions55> {
    let wb = w_b.clamp(0.0, 1.0);
    let wa = 1.0 - wb;
    if wb <= 0.0 {
        return Ok(em_a.clone());
    }
    let t_f = em_a.total_frames.min(em_b.total_frames);
    let t_tok = em_a.total_tokens.min(em_b.total_tokens);

    let mut ev_l = vec![0.0_f32; t_f * NUM_EVENT_CLASSES];
    let mut ev_p = vec![0.0_f32; t_f * NUM_EVENT_CLASSES];
    let mut ibi55 = vec![0.0_f32; t_f * NUM_IBI_BINS_55];
    let mut ibi49 = vec![0.0_f32; t_f * NUM_IBI_BINS];
    let mut phase_sc = vec![0.0_f32; t_f * 2];
    let mut subframe = vec![0.0_f32; t_f];
    let mut subbeat = vec![0.0_f32; t_f];

    let mut ev_row = [0.0_f64; NUM_EVENT_CLASSES];
    let mut i55_row = [0.0_f64; NUM_IBI_BINS_55];
    for f in 0..t_f {
        for c in 0..NUM_EVENT_CLASSES {
            let la = (em_a.event_probs.get(f, c) as f64).clamp(1e-7, 1.0).ln();
            let lb = (em_b.event_probs.get(f, c) as f64).clamp(1e-7, 1.0).ln();
            ev_row[c] = wa * la + wb * lb;
        }
        softmax_row_f64_inplace(&mut ev_row);
        let es: f32 = ev_row.iter().map(|&x| x as f32).sum::<f32>().max(1e-8);
        for c in 0..NUM_EVENT_CLASSES {
            let p = normalize_zero_f32((ev_row[c] as f32) / es);
            ev_p[f * NUM_EVENT_CLASSES + c] = p;
            ev_l[f * NUM_EVENT_CLASSES + c] = normalize_zero_f32((p as f64).clamp(1e-7, 1.0).ln() as f32);
        }

        for c in 0..NUM_IBI_BINS_55 {
            let la = (em_a.ibi_probs_55.get(f, c) as f64).clamp(1e-7, 1.0).ln();
            let lb = (em_b.ibi_probs_55.get(f, c) as f64).clamp(1e-7, 1.0).ln();
            i55_row[c] = wa * la + wb * lb;
        }
        softmax_row_f64_inplace(&mut i55_row);
        let s55: f32 = i55_row.iter().map(|&x| x as f32).sum::<f32>().max(1e-8);
        for c in 0..NUM_IBI_BINS_55 {
            ibi55[f * NUM_IBI_BINS_55 + c] = normalize_zero_f32((i55_row[c] as f32) / s55);
        }
        // Prob-sum fold for 49-bin IBI (matching blend_emissions_log_domain)
        let base55 = f * NUM_IBI_BINS_55;
        let base49 = f * NUM_IBI_BINS;
        ibi49[base49..base49 + 48].copy_from_slice(&ibi55[base55..base55 + 48]);
        let tail_sum: f32 = ibi55[base55 + 48..base55 + NUM_IBI_BINS_55].iter().sum();
        ibi49[base49 + 48] = tail_sum;
        let s49: f32 = ibi49[base49..base49 + NUM_IBI_BINS].iter().sum::<f32>().max(1e-8);
        for c in 0..NUM_IBI_BINS {
            ibi49[base49 + c] = normalize_zero_f32(ibi49[base49 + c] / s49);
        }

        phase_sc[f * 2] = normalize_zero_f32((wa * (em_a.phase_sc.get(f, 0) as f64) + wb * (em_b.phase_sc.get(f, 0) as f64)) as f32);
        phase_sc[f * 2 + 1] = normalize_zero_f32((wa * (em_a.phase_sc.get(f, 1) as f64) + wb * (em_b.phase_sc.get(f, 1) as f64)) as f32);
        subframe[f] = normalize_zero_f32((wa * (em_a.subframe[f] as f64) + wb * (em_b.subframe[f] as f64)) as f32);
        subbeat[f] = normalize_zero_f32((wa * (em_a.subbeat_probs[f] as f64) + wb * (em_b.subbeat_probs[f] as f64)) as f32);
    }

    let mut grp = vec![0.0_f32; t_tok * NUM_PULSE_GROUPINGS];
    let mut wts = vec![0.0_f32; t_tok * NUM_WRITTEN_TS];
    let mut chg = vec![0.0_f32; t_tok];
    for t in 0..t_tok {
        for c in 0..NUM_PULSE_GROUPINGS {
            grp[t * NUM_PULSE_GROUPINGS + c] = normalize_zero_f32(
                (wa * (em_a.grouping_logits.get(t, c) as f64)
                    + wb * (em_b.grouping_logits.get(t, c) as f64)) as f32,
            );
        }
        for c in 0..NUM_WRITTEN_TS {
            wts[t * NUM_WRITTEN_TS + c] = normalize_zero_f32(
                (wa * (em_a.written_ts_logits.get(t, c) as f64)
                    + wb * (em_b.written_ts_logits.get(t, c) as f64)) as f32,
            );
        }
        chg[t] = normalize_zero_f32(
            (wa * (em_a.ts_change_probs[t] as f64) + wb * (em_b.ts_change_probs[t] as f64)) as f32,
        );
    }

    Ok(Model1StitchedPredictions55 {
        total_frames: t_f,
        total_tokens: t_tok,
        event_logits: MatrixF32::from_vec(ev_l, t_f, NUM_EVENT_CLASSES)?,
        event_probs: MatrixF32::from_vec(ev_p, t_f, NUM_EVENT_CLASSES)?,
        ibi_probs: MatrixF32::from_vec(ibi49, t_f, NUM_IBI_BINS)?,
        ibi_probs_55: MatrixF32::from_vec(ibi55, t_f, NUM_IBI_BINS_55)?,
        phase_sc: MatrixF32::from_vec(phase_sc, t_f, 2)?,
        subframe,
        subbeat_probs: subbeat,
        grouping_logits: MatrixF32::from_vec(grp, t_tok, NUM_PULSE_GROUPINGS)?,
        written_ts_logits: MatrixF32::from_vec(wts, t_tok, NUM_WRITTEN_TS)?,
        ts_change_probs: chg,
    })
}

/// Apply `event_bias` ONCE to blended `event_logits` -> `softmax` -> `event_probs`.
pub fn apply_m1_event_bias_once(
    em: &mut Model1StitchedPredictions55,
    bias: [f64; NUM_EVENT_CLASSES],
) {
    if bias == [0.0, 0.0, 0.0] {
        return;
    }
    let mut row = [0.0_f64; NUM_EVENT_CLASSES];
    for f in 0..em.total_frames {
        for c in 0..NUM_EVENT_CLASSES {
            let v = em.event_logits.get(f, c) as f64 + bias[c];
            em.event_logits.set(f, c, normalize_zero_f32(v as f32));
            row[c] = v;
        }
        softmax_row_f64_inplace(&mut row);
        for c in 0..NUM_EVENT_CLASSES {
            em.event_probs.set(f, c, normalize_zero_f32(row[c] as f32));
        }
    }
}

/// Apply `prior_logit_offsets`, `event_temp`, and `event_bias` once to stitched/blended 55-bin emissions.
pub fn apply_m1_calibration_once(
    em: &mut Model1StitchedPredictions55,
    event_temp: f64,
    event_bias: [f64; NUM_EVENT_CLASSES],
    prior_logit_offsets: Option<&BTreeMap<String, Vec<f64>>>,
) -> ScoreResult<()> {
    if !event_temp.is_finite() || event_temp <= 0.0 {
        return Err(ScoreError::InvalidArgument(format!(
            "event_temp must be finite and > 0 (got {event_temp})"
        )));
    }
    let has_ev_off = prior_logit_offsets
        .and_then(|m| m.get("event_logits"))
        .is_some_and(|v| !v.is_empty());
    let temp_changed = (event_temp - 1.0).abs() > 0.0;
    let bias_changed = event_bias != [0.0, 0.0, 0.0];
    if let Some(offsets) = prior_logit_offsets {
        apply_logit_offsets_inplace(
            &mut em.event_logits.data,
            em.total_frames,
            NUM_EVENT_CLASSES,
            offsets.get("event_logits"),
        )?;
        apply_logit_offsets_inplace(
            &mut em.grouping_logits.data,
            em.total_tokens,
            NUM_PULSE_GROUPINGS,
            offsets.get("grouping_logits"),
        )?;
        apply_logit_offsets_inplace(
            &mut em.written_ts_logits.data,
            em.total_tokens,
            NUM_WRITTEN_TS,
            offsets.get("written_ts_logits"),
        )?;
    }
    if has_ev_off || temp_changed || bias_changed {
        let inv_t = if temp_changed {
            1.0_f64 / event_temp
        } else {
            1.0_f64
        };
        let mut row = [0.0_f64; NUM_EVENT_CLASSES];
        for f in 0..em.total_frames {
            for c in 0..NUM_EVENT_CLASSES {
                let mut v = em.event_logits.get(f, c) as f64;
                if temp_changed {
                    v *= inv_t;
                }
                if bias_changed {
                    v += event_bias[c];
                }
                em.event_logits.set(f, c, normalize_zero_f32(v as f32));
                row[c] = v;
            }
            softmax_row_f64_inplace(&mut row);
            for c in 0..NUM_EVENT_CLASSES {
                em.event_probs.set(f, c, normalize_zero_f32(row[c] as f32));
            }
        }
    }
    Ok(())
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

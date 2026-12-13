//! Model 2 Pass-1 / Pass-2 overlapping 512-note window planning, triangular stitching,
//! and relative voice-pointer normalization.

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::vocabulary::{
    M2_PASS1_DIM, M2_WINDOW_NOTES, NUM_DURATION_CLASSES, NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES,
    NUM_SPELLING_STEPS,
};
use score_domain::{ScoreError, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::m2::{encode_note_window_features, extract_note_grid_inputs};
use crate::MatrixF32;

/// Padded batch inputs for Model 2 Pass 1 (`[pad_b, 512, 64]` + `[pad_b, 512]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Model2Pass1Batch {
    pub x: Vec<f32>,
    pub valid_mask: Vec<f32>,
    pub starts: Vec<usize>,
    pub real_n: usize,
    pub pad_b: usize,
}

/// Complete Model 2 Pass-1 window encoding & batch schedule for one piece.
#[derive(Debug, Clone, PartialEq)]
pub struct Model2Pass1Plan {
    pub n_total: usize,
    pub starts: Vec<usize>,
    pub x1_windows: Vec<MatrixF32>,
    pub mask_windows: Vec<Vec<f32>>,
    pub batches: Vec<Model2Pass1Batch>,
}

/// Padded batch inputs for Model 2 Pass 2 (`[pad_b, 512, pass2_dim]` + `[pad_b, 512]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Model2Pass2Batch {
    pub x: Vec<f32>,
    pub valid_mask: Vec<f32>,
    pub starts: Vec<usize>,
    pub real_n: usize,
    pub pad_b: usize,
    pub pass2_dim: usize,
}

/// Stitched piece-level Model 2 Pass-1 emissions.
#[derive(Debug, Clone, PartialEq)]
pub struct Model2Pass1Stitched {
    pub n_total: usize,
    pub onset_logits: Vec<f64>, // [n_total, 29]
    pub staff_logits: Vec<f64>, // [n_total, 2]
    pub scale_probs: [f32; 3],
}

/// Stitched piece-level Model 2 Pass-2 emissions.
#[derive(Debug, Clone, PartialEq)]
pub struct Model2Pass2Stitched {
    pub n_total: usize,
    pub duration_logits: Vec<f64>,       // [n_total, 25]
    pub duration_log_q: Vec<f64>,        // [n_total]
    pub spelling_logits: Vec<f64>,       // [n_total, 7]
    pub ottava_probs: Option<Vec<f64>>,  // [n_total, 3]
    pub voice_lookback_logp: Vec<f32>,   // [n_total, v_lb_dim]
    pub voice_spec_logp: Vec<f32>,       // [n_total, 2]
}

/// Choose padding bucket from `(1, 2, 4, 8, 12)` capped at `batch_size`.
pub fn batch_pad_bucket(real_n: usize, batch_size: usize) -> usize {
    let eff_bs = batch_size.max(real_n).max(1);
    for b_cap in [1usize, 2, 4, 8, 12] {
        if real_n <= b_cap && b_cap <= eff_bs {
            return b_cap;
        }
    }
    eff_bs
}

/// Plan sliding Model 2 window starts with tail coverage matching `predict_piece_model2`.
pub fn plan_model2_starts(
    n_total: usize,
    window_notes: usize,
    stride_notes: usize,
) -> ScoreResult<Vec<usize>> {
    if window_notes == 0 || stride_notes == 0 {
        return Err(ScoreError::InvalidArgument(
            "window_notes and stride_notes must be >= 1".to_string(),
        ));
    }
    if n_total == 0 {
        return Ok(Vec::new());
    }
    let end = n_total.saturating_sub(window_notes) + 1;
    let mut starts: Vec<usize> = (0..end.max(1)).step_by(stride_notes).collect();
    if starts.is_empty() || starts[starts.len() - 1] + window_notes < n_total {
        let last_s = n_total.saturating_sub(window_notes);
        if starts.is_empty() || last_s != starts[starts.len() - 1] {
            starts.push(last_s);
        }
    }
    Ok(starts)
}

#[inline]
fn triangular_weights_512() -> [f32; M2_WINDOW_NOTES] {
    let mut w = [0.0_f32; M2_WINDOW_NOTES];
    let half = (M2_WINDOW_NOTES as f32) * 0.5_f32;
    for (k, slot) in w.iter_mut().enumerate() {
        let d = (k + 1).min(M2_WINDOW_NOTES - k) as f32;
        *slot = (d / half).max(0.1_f32);
    }
    w
}

/// Build per-window `[512, 64]` features and padded Pass-1 batches for a note sequence + `BeatGridV2`.
pub fn build_model2_pass1_plan(
    ordered_notes: &[NoteEvent],
    pedals: &[PedalInterval],
    grid: &BeatGridV2,
    offset_semantics: f64,
    window_notes: usize,
    stride_notes: usize,
    batch_size: usize,
) -> ScoreResult<Model2Pass1Plan> {
    if batch_size == 0 {
        return Err(ScoreError::InvalidArgument(
            "batch_size must be >= 1".to_string(),
        ));
    }
    let n_total = ordered_notes.len();
    let starts = plan_model2_starts(n_total, window_notes, stride_notes)?;
    let ngi = extract_note_grid_inputs(ordered_notes, grid);

    let mut x1_windows = Vec::with_capacity(starts.len());
    let mut mask_windows = Vec::with_capacity(starts.len());
    for &s in &starts {
        let e = n_total.min(s + window_notes);
        let nwf = encode_note_window_features(
            &ordered_notes[s..e],
            pedals,
            &ngi.beat_positions[s..e],
            &ngi.beat_in_bar[s..e],
            &ngi.local_ibis[s..e],
            &ngi.pulse_grouping_ids[s..e],
            &ngi.quarters_per_beat[s..e],
            &ngi.grid_confidence[s..e],
            offset_semantics,
            window_notes,
        )?;
        x1_windows.push(nwf.features);
        mask_windows.push(nwf.mask);
    }

    let mut batches = Vec::with_capacity(starts.len().div_ceil(batch_size));
    for (chunk_idx, chunk_starts) in starts.chunks(batch_size).enumerate() {
        let b0 = chunk_idx * batch_size;
        let b1 = b0 + chunk_starts.len();
        let real_n = chunk_starts.len();
        let pad_b = batch_pad_bucket(real_n, batch_size);

        let mut x_batch = Vec::with_capacity(pad_b * window_notes * M2_PASS1_DIM);
        let mut m_batch = Vec::with_capacity(pad_b * window_notes);
        for idx in b0..b1 {
            x_batch.extend_from_slice(&x1_windows[idx].data);
            m_batch.extend_from_slice(&mask_windows[idx]);
        }
        let last_x = &x1_windows[b1 - 1].data;
        let last_m = &mask_windows[b1 - 1];
        for _ in real_n..pad_b {
            x_batch.extend_from_slice(last_x);
            m_batch.extend_from_slice(last_m);
        }

        batches.push(Model2Pass1Batch {
            x: x_batch,
            valid_mask: m_batch,
            starts: chunk_starts.to_vec(),
            real_n,
            pad_b,
        });
    }

    Ok(Model2Pass1Plan {
        n_total,
        starts,
        x1_windows,
        mask_windows,
        batches,
    })
}

/// Stitch overlapping Model 2 Pass-1 window logits (`onset_logits`, `staff_logits`, `scale_logits`).
pub fn stitch_model2_pass1_predictions(
    n_total: usize,
    starts: &[usize],
    onset_logits_windows: &[f32],
    staff_logits_windows: &[f32],
    scale_logits_windows: &[f32],
) -> ScoreResult<Model2Pass1Stitched> {
    if n_total == 0 {
        return Ok(Model2Pass1Stitched {
            n_total: 0,
            onset_logits: Vec::new(),
            staff_logits: Vec::new(),
            scale_probs: [0.0, 1.0, 0.0],
        });
    }
    let w_count = starts.len();
    if onset_logits_windows.len() != w_count * M2_WINDOW_NOTES * NUM_ONSET_CLASSES {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_logits_windows length {} != expected {}",
            onset_logits_windows.len(),
            w_count * M2_WINDOW_NOTES * NUM_ONSET_CLASSES
        )));
    }
    if staff_logits_windows.len() != w_count * M2_WINDOW_NOTES * 2 {
        return Err(ScoreError::InvalidArgument(format!(
            "staff_logits_windows length {} != expected {}",
            staff_logits_windows.len(),
            w_count * M2_WINDOW_NOTES * 2
        )));
    }
    if scale_logits_windows.len() != w_count * 3 {
        return Err(ScoreError::InvalidArgument(format!(
            "scale_logits_windows length {} != expected {}",
            scale_logits_windows.len(),
            w_count * 3
        )));
    }

    let tri_w = triangular_weights_512();
    let mut acc_onset = vec![0.0_f64; n_total * NUM_ONSET_CLASSES];
    let mut acc_staff = vec![0.0_f64; n_total * 2];
    let mut w_node = vec![0.0_f64; n_total];
    let mut scale_logit_sum = [0.0_f64; 3];
    let mut scale_w_sum = 0.0_f64;

    for (w_idx, &s) in starts.iter().enumerate() {
        if s >= n_total {
            return Err(ScoreError::InvalidArgument(format!(
                "window start {s} >= n_total ({n_total})"
            )));
        }
        let cnt = M2_WINDOW_NOTES.min(n_total - s);
        let at_start = s == 0;
        let at_end = s + cnt >= n_total;
        let on_base = w_idx * M2_WINDOW_NOTES * NUM_ONSET_CLASSES;
        let st_base = w_idx * M2_WINDOW_NOTES * 2;
        let sc_base = w_idx * 3;

        for loc in 0..cnt {
            let mut ww = tri_w[loc];
            if at_start {
                ww = ww.max(0.5_f32);
            }
            if at_end {
                ww = ww.max(0.5_f32);
            }
            let gn = s + loc;
            let on_src = &onset_logits_windows
                [on_base + loc * NUM_ONSET_CLASSES..on_base + (loc + 1) * NUM_ONSET_CLASSES];
            let on_dst = &mut acc_onset[gn * NUM_ONSET_CLASSES..(gn + 1) * NUM_ONSET_CLASSES];
            for c in 0..NUM_ONSET_CLASSES {
                on_dst[c] += (on_src[c] * ww) as f64;
            }
            let st_src = &staff_logits_windows[st_base + loc * 2..st_base + (loc + 1) * 2];
            acc_staff[gn * 2] += (st_src[0] * ww) as f64;
            acc_staff[gn * 2 + 1] += (st_src[1] * ww) as f64;
            w_node[gn] += ww as f64;
        }
        for c in 0..3 {
            scale_logit_sum[c] += (scale_logits_windows[sc_base + c] as f64) * (cnt as f64);
        }
        scale_w_sum += cnt as f64;
    }

    for n_i in 0..n_total {
        let inv_w = 1.0_f64 / w_node[n_i].max(1e-6);
        for c in 0..NUM_ONSET_CLASSES {
            acc_onset[n_i * NUM_ONSET_CLASSES + c] *= inv_w;
        }
        acc_staff[n_i * 2] *= inv_w;
        acc_staff[n_i * 2 + 1] *= inv_w;
    }

    let inv_sw = 1.0_f64 / scale_w_sum.max(1.0);
    let mut mean_sc = [
        scale_logit_sum[0] * inv_sw,
        scale_logit_sum[1] * inv_sw,
        scale_logit_sum[2] * inv_sw,
    ];
    let max_sc = mean_sc[0].max(mean_sc[1]).max(mean_sc[2]);
    let mut exp_sc = [0.0_f64; 3];
    let mut sum_sc = 0.0_f64;
    for c in 0..3 {
        let e = (mean_sc[c] - max_sc).exp();
        exp_sc[c] = e;
        sum_sc += e;
    }
    let denom_sc = sum_sc.max(1e-12);
    mean_sc = [
        exp_sc[0] / denom_sc,
        exp_sc[1] / denom_sc,
        exp_sc[2] / denom_sc,
    ];
    let scale_probs = [
        normalize_zero_f32(mean_sc[0] as f32),
        normalize_zero_f32(mean_sc[1] as f32),
        normalize_zero_f32(mean_sc[2] as f32),
    ];

    Ok(Model2Pass1Stitched {
        n_total,
        onset_logits: acc_onset,
        staff_logits: acc_staff,
        scale_probs,
    })
}

/// Concatenate Pass-1 window features (or hidden states) + Pass-2 extras `[cnt, extra_dim]` into
/// padded batches for Model 2 Pass 2.
pub fn plan_model2_pass2_batches(
    starts: &[usize],
    base_windows: &[MatrixF32],
    mask_windows: &[Vec<f32>],
    extra_full: &MatrixF32,
    window_notes: usize,
    batch_size: usize,
) -> ScoreResult<Vec<Model2Pass2Batch>> {
    if batch_size == 0 {
        return Err(ScoreError::InvalidArgument(
            "batch_size must be >= 1".to_string(),
        ));
    }
    if starts.len() != base_windows.len() || starts.len() != mask_windows.len() {
        return Err(ScoreError::InvalidArgument(format!(
            "starts ({}), base_windows ({}), mask_windows ({}) lengths mismatch",
            starts.len(),
            base_windows.len(),
            mask_windows.len()
        )));
    }
    if starts.is_empty() {
        return Ok(Vec::new());
    }
    let n_total = extra_full.rows;
    let extra_dim = extra_full.cols;
    let base_dim = base_windows[0].cols;
    let pass2_dim = base_dim + extra_dim;

    let mut x2_windows: Vec<Vec<f32>> = Vec::with_capacity(starts.len());
    for (w_idx, &s) in starts.iter().enumerate() {
        let base_w = &base_windows[w_idx];
        if base_w.rows != window_notes || base_w.cols != base_dim {
            return Err(ScoreError::InvalidArgument(format!(
                "base_windows[{w_idx}] shape ({}, {}) != ({window_notes}, {base_dim})",
                base_w.rows, base_w.cols
            )));
        }
        let ex_win = crate::m2_pass2_extra::slice_pass2_window_extras(
            extra_full,
            s,
            window_notes,
            n_total,
        );
        let mut combined = vec![0.0_f32; window_notes * pass2_dim];
        for r in 0..window_notes {
            let dst = &mut combined[r * pass2_dim..(r + 1) * pass2_dim];
            dst[..base_dim].copy_from_slice(base_w.row(r));
            dst[base_dim..].copy_from_slice(ex_win.row(r));
        }
        x2_windows.push(combined);
    }

    let mut batches = Vec::with_capacity(starts.len().div_ceil(batch_size));
    for (chunk_idx, chunk_starts) in starts.chunks(batch_size).enumerate() {
        let b0 = chunk_idx * batch_size;
        let b1 = b0 + chunk_starts.len();
        let real_n = chunk_starts.len();
        let pad_b = batch_pad_bucket(real_n, batch_size);

        let mut x_batch = Vec::with_capacity(pad_b * window_notes * pass2_dim);
        let mut m_batch = Vec::with_capacity(pad_b * window_notes);
        for idx in b0..b1 {
            x_batch.extend_from_slice(&x2_windows[idx]);
            m_batch.extend_from_slice(&mask_windows[idx]);
        }
        let last_x = &x2_windows[b1 - 1];
        let last_m = &mask_windows[b1 - 1];
        for _ in real_n..pad_b {
            x_batch.extend_from_slice(last_x);
            m_batch.extend_from_slice(last_m);
        }

        batches.push(Model2Pass2Batch {
            x: x_batch,
            valid_mask: m_batch,
            starts: chunk_starts.to_vec(),
            real_n,
            pad_b,
            pass2_dim,
        });
    }
    Ok(batches)
}

/// Normalize stitched relative voice logits (anchored to `new_voice`) in row chunks matching
/// `_finalize_stitched_voice_log_probs`.
pub fn finalize_stitched_voice_log_probs(
    acc_v_lb: &[f64],
    w_v_lb: &[f64],
    acc_v_spec: &[f64],
    w_node: &[f64],
    n_total: usize,
    v_lb_dim: usize,
    chunk_rows: usize,
) -> ScoreResult<(Vec<f32>, Vec<f32>)> {
    if acc_v_lb.len() != n_total * v_lb_dim || w_v_lb.len() != n_total * v_lb_dim {
        return Err(ScoreError::InvalidArgument(format!(
            "acc_v_lb / w_v_lb length mismatch for ({n_total}, {v_lb_dim})"
        )));
    }
    if acc_v_spec.len() != n_total * 2 || w_node.len() != n_total {
        return Err(ScoreError::InvalidArgument(format!(
            "acc_v_spec / w_node length mismatch for n_total={n_total}"
        )));
    }

    let mut stitched_v_lb = vec![-1e9_f32; n_total * v_lb_dim];
    let mut stitched_v_spec = vec![0.0_f32; n_total * 2];
    if n_total == 0 {
        return Ok((stitched_v_lb, stitched_v_spec));
    }

    let step = chunk_rows.max(1);
    let mut rel_comb = vec![0.0_f64; v_lb_dim + 2];
    let mut valid_comb = vec![false; v_lb_dim + 2];

    for r0 in (0..n_total).step_by(step) {
        let r1 = n_total.min(r0 + step);
        for r in r0..r1 {
            let w_safe = w_node[r].max(1e-6);
            let lb_base = r * v_lb_dim;
            let sp_base = r * 2;

            let mut row_max = -1e9_f64;
            for c in 0..v_lb_dim {
                let w_c = w_v_lb[lb_base + c];
                if w_c > 0.0 {
                    let val = acc_v_lb[lb_base + c] / w_c.max(1e-6);
                    rel_comb[c] = val;
                    valid_comb[c] = true;
                    if val > row_max || val.is_nan() {
                        row_max = val;
                    }
                } else {
                    rel_comb[c] = -1e9_f64;
                    valid_comb[c] = false;
                }
            }
            for c in 0..2 {
                let val = acc_v_spec[sp_base + c] / w_safe;
                rel_comb[v_lb_dim + c] = val;
                valid_comb[v_lb_dim + c] = true;
                if val > row_max || val.is_nan() {
                    row_max = val;
                }
            }

            let mut sum_e = 0.0_f64;
            for c in 0..(v_lb_dim + 2) {
                if valid_comb[c] {
                    let diff = (rel_comb[c] - row_max).clamp(-80.0, 0.0);
                    sum_e += diff.exp();
                }
            }
            let log_z = row_max + sum_e.max(1e-30).ln();

            for c in 0..v_lb_dim {
                if valid_comb[c] {
                    stitched_v_lb[lb_base + c] =
                        normalize_zero_f32((rel_comb[c] - log_z) as f32);
                } else {
                    stitched_v_lb[lb_base + c] = -1e9_f32;
                }
            }
            stitched_v_spec[sp_base] =
                normalize_zero_f32((rel_comb[v_lb_dim] - log_z) as f32);
            stitched_v_spec[sp_base + 1] =
                normalize_zero_f32((rel_comb[v_lb_dim + 1] - log_z) as f32);
        }
    }

    Ok((stitched_v_lb, stitched_v_spec))
}

/// Stitch overlapping Model 2 Pass-2 window predictions (`duration`, `spelling`, `ottava`, `voice`).
#[allow(clippy::too_many_arguments)]
pub fn stitch_model2_pass2_predictions(
    n_total: usize,
    starts: &[usize],
    staff_ids: &[i32],
    full_vptr: bool,
    v_lb_dim: usize,
    duration_logits_windows: &[f32],
    duration_log_q_windows: &[f32],
    spelling_logits_windows: &[f32],
    voice_logits_windows: &[f32],
    ottava_logits_windows: Option<&[f32]>,
) -> ScoreResult<Model2Pass2Stitched> {
    if staff_ids.len() != n_total {
        return Err(ScoreError::InvalidArgument(format!(
            "staff_ids length {} != n_total ({n_total})",
            staff_ids.len()
        )));
    }
    if n_total == 0 {
        return Ok(Model2Pass2Stitched {
            n_total: 0,
            duration_logits: Vec::new(),
            duration_log_q: Vec::new(),
            spelling_logits: Vec::new(),
            ottava_probs: ottava_logits_windows.map(|_| Vec::new()),
            voice_lookback_logp: vec![-1e9_f32; 0],
            voice_spec_logp: Vec::new(),
        });
    }
    let w_count = starts.len();
    let v_spec_off = if full_vptr { M2_WINDOW_NOTES } else { v_lb_dim };
    let expected_v_dim = if full_vptr {
        M2_WINDOW_NOTES + 2
    } else {
        v_lb_dim + 2
    };

    if duration_logits_windows.len() != w_count * M2_WINDOW_NOTES * NUM_DURATION_CLASSES {
        return Err(ScoreError::InvalidArgument(format!(
            "duration_logits_windows length {} != expected {}",
            duration_logits_windows.len(),
            w_count * M2_WINDOW_NOTES * NUM_DURATION_CLASSES
        )));
    }
    if duration_log_q_windows.len() != w_count * M2_WINDOW_NOTES {
        return Err(ScoreError::InvalidArgument(format!(
            "duration_log_q_windows length {} != expected {}",
            duration_log_q_windows.len(),
            w_count * M2_WINDOW_NOTES
        )));
    }
    if spelling_logits_windows.len() != w_count * M2_WINDOW_NOTES * NUM_SPELLING_STEPS {
        return Err(ScoreError::InvalidArgument(format!(
            "spelling_logits_windows length {} != expected {}",
            spelling_logits_windows.len(),
            w_count * M2_WINDOW_NOTES * NUM_SPELLING_STEPS
        )));
    }
    if voice_logits_windows.len() != w_count * M2_WINDOW_NOTES * expected_v_dim {
        return Err(ScoreError::InvalidArgument(format!(
            "voice_logits_windows length {} != expected {}",
            voice_logits_windows.len(),
            w_count * M2_WINDOW_NOTES * expected_v_dim
        )));
    }
    if let Some(ott) = ottava_logits_windows {
        if ott.len() != w_count * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES {
            return Err(ScoreError::InvalidArgument(format!(
                "ottava_logits_windows length {} != expected {}",
                ott.len(),
                w_count * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES
            )));
        }
    }

    let tri_w = triangular_weights_512();
    let mut acc_dur = vec![0.0_f64; n_total * NUM_DURATION_CLASSES];
    let mut acc_dur_log = vec![0.0_f64; n_total];
    let mut acc_spell = vec![0.0_f64; n_total * NUM_SPELLING_STEPS];
    let mut acc_ottava = ottava_logits_windows.map(|_| vec![0.0_f64; n_total * NUM_OTTAVA_CLASSES]);
    let mut acc_v_spec = vec![0.0_f64; n_total * 2];
    let mut acc_v_lb = vec![0.0_f64; n_total * v_lb_dim];
    let mut w_v_lb = vec![0.0_f64; n_total * v_lb_dim];
    let mut w_node2 = vec![0.0_f64; n_total];

    let mut w_arr = [0.0_f32; M2_WINDOW_NOTES];
    let mut vo_rel = vec![0.0_f64; M2_WINDOW_NOTES * expected_v_dim];

    for (w_idx, &s) in starts.iter().enumerate() {
        if s >= n_total {
            return Err(ScoreError::InvalidArgument(format!(
                "window start {s} >= n_total ({n_total})"
            )));
        }
        let cnt = M2_WINDOW_NOTES.min(n_total - s);
        let at_start = s == 0;
        let at_end = s + cnt >= n_total;
        for loc in 0..cnt {
            let mut ww = tri_w[loc];
            if at_start {
                ww = ww.max(0.5_f32);
            }
            if at_end {
                ww = ww.max(0.5_f32);
            }
            w_arr[loc] = ww;
        }

        let du_base = w_idx * M2_WINDOW_NOTES * NUM_DURATION_CLASSES;
        let dl_base = w_idx * M2_WINDOW_NOTES;
        let sp_base = w_idx * M2_WINDOW_NOTES * NUM_SPELLING_STEPS;
        let vo_base = w_idx * M2_WINDOW_NOTES * expected_v_dim;
        let ott_base = w_idx * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES;

        for loc in 0..cnt {
            let anchor = voice_logits_windows[vo_base + loc * expected_v_dim + v_spec_off] as f64;
            for c in 0..expected_v_dim {
                vo_rel[loc * expected_v_dim + c] =
                    (voice_logits_windows[vo_base + loc * expected_v_dim + c] as f64) - anchor;
            }
        }

        for loc in 0..cnt {
            let ww = w_arr[loc];
            let ww_f64 = ww as f64;
            let gn = s + loc;

            let du_src = &duration_logits_windows
                [du_base + loc * NUM_DURATION_CLASSES..du_base + (loc + 1) * NUM_DURATION_CLASSES];
            let du_dst =
                &mut acc_dur[gn * NUM_DURATION_CLASSES..(gn + 1) * NUM_DURATION_CLASSES];
            for c in 0..NUM_DURATION_CLASSES {
                du_dst[c] += (du_src[c] * ww) as f64;
            }

            acc_dur_log[gn] += (duration_log_q_windows[dl_base + loc] * ww) as f64;

            let sp_src = &spelling_logits_windows
                [sp_base + loc * NUM_SPELLING_STEPS..sp_base + (loc + 1) * NUM_SPELLING_STEPS];
            let sp_dst = &mut acc_spell[gn * NUM_SPELLING_STEPS..(gn + 1) * NUM_SPELLING_STEPS];
            for c in 0..NUM_SPELLING_STEPS {
                sp_dst[c] += (sp_src[c] * ww) as f64;
            }

            if let (Some(ott_all), Some(acc_o)) = (ottava_logits_windows, acc_ottava.as_mut()) {
                let ott_src = &ott_all
                    [ott_base + loc * NUM_OTTAVA_CLASSES..ott_base + (loc + 1) * NUM_OTTAVA_CLASSES];
                let o0 = ott_src[0] as f64;
                let o1 = ott_src[1] as f64;
                let o2 = ott_src[2] as f64;
                let om = o0.max(o1).max(o2);
                let e0 = (o0 - om).exp();
                let e1 = (o1 - om).exp();
                let e2 = (o2 - om).exp();
                let denom = (e0 + e1 + e2).max(1e-12);
                let o_dst = &mut acc_o[gn * NUM_OTTAVA_CLASSES..(gn + 1) * NUM_OTTAVA_CLASSES];
                o_dst[0] += (e0 / denom) * ww_f64;
                o_dst[1] += (e1 / denom) * ww_f64;
                o_dst[2] += (e2 / denom) * ww_f64;
            }

            acc_v_spec[gn * 2] += vo_rel[loc * expected_v_dim + v_spec_off] * ww_f64;
            acc_v_spec[gn * 2 + 1] += vo_rel[loc * expected_v_dim + v_spec_off + 1] * ww_f64;
            w_node2[gn] += ww_f64;

            if full_vptr {
                for lj in 0..loc {
                    if staff_ids[gn] == staff_ids[s + lj] {
                        let w_edge = (ww.min(w_arr[lj])) as f64;
                        let d_idx = loc - lj - 1;
                        if d_idx < v_lb_dim {
                            acc_v_lb[gn * v_lb_dim + d_idx] +=
                                vo_rel[loc * expected_v_dim + lj] * w_edge;
                            w_v_lb[gn * v_lb_dim + d_idx] += w_edge;
                        }
                    }
                }
            } else {
                for r in 1..=v_lb_dim.min(loc) {
                    if staff_ids[gn] == staff_ids[gn - r] {
                        acc_v_lb[gn * v_lb_dim + (r - 1)] +=
                            vo_rel[loc * expected_v_dim + (r - 1)] * ww_f64;
                        w_v_lb[gn * v_lb_dim + (r - 1)] += ww_f64;
                    }
                }
            }
        }
    }

    for gn in 0..n_total {
        let w_safe = w_node2[gn].max(1e-6);
        let inv_w = 1.0_f64 / w_safe;
        for c in 0..NUM_DURATION_CLASSES {
            acc_dur[gn * NUM_DURATION_CLASSES + c] *= inv_w;
        }
        acc_dur_log[gn] *= inv_w;
        for c in 0..NUM_SPELLING_STEPS {
            acc_spell[gn * NUM_SPELLING_STEPS + c] *= inv_w;
        }
        if let Some(acc_o) = acc_ottava.as_mut() {
            let base = gn * NUM_OTTAVA_CLASSES;
            let mut sum_o = 0.0_f64;
            for c in 0..NUM_OTTAVA_CLASSES {
                acc_o[base + c] *= inv_w;
                sum_o += acc_o[base + c];
            }
            let denom = sum_o.max(1e-12);
            for c in 0..NUM_OTTAVA_CLASSES {
                acc_o[base + c] /= denom;
            }
        }
    }

    let (voice_lookback_logp, voice_spec_logp) = finalize_stitched_voice_log_probs(
        &acc_v_lb,
        &w_v_lb,
        &acc_v_spec,
        &w_node2,
        n_total,
        v_lb_dim,
        1024,
    )?;

    Ok(Model2Pass2Stitched {
        n_total,
        duration_logits: acc_dur,
        duration_log_q: acc_dur_log,
        spelling_logits: acc_spell,
        ottava_probs: acc_ottava,
        voice_lookback_logp,
        voice_spec_logp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::vocabulary::M2_STRIDE_NOTES;

    #[test]
    fn model2_window_plan_and_voice_finalization_normalize_properly() {
        let starts = plan_model2_starts(900, M2_WINDOW_NOTES, M2_STRIDE_NOTES).unwrap();
        assert_eq!(starts, vec![0, 384, 388]);

        let n_total = 4usize;
        let v_lb_dim = 3usize;
        let mut acc_v_lb = vec![0.0_f64; n_total * v_lb_dim];
        let mut w_v_lb = vec![0.0_f64; n_total * v_lb_dim];
        // Note 2 has valid lag 1..=2
        acc_v_lb[2 * v_lb_dim] = 2.0;
        w_v_lb[2 * v_lb_dim] = 1.0;
        let acc_v_spec = vec![0.0_f64; n_total * 2];
        let w_node = vec![1.0_f64; n_total];

        let (v_lb, v_spec) = finalize_stitched_voice_log_probs(
            &acc_v_lb,
            &w_v_lb,
            &acc_v_spec,
            &w_node,
            n_total,
            v_lb_dim,
            2,
        )
        .unwrap();
        // Missing lags keep exact -1e9 sentinel
        assert_eq!(v_lb[0], -1e9_f32);
        // Note 0 has only 2 legal classes (new_voice, chord_mate) with equal logits -> log(0.5)
        assert!((v_spec[0] - (0.5_f64.ln() as f32)).abs() < 1e-5);
        // Note 2 probability sum across legal classes equals 1.0
        let sum_p2 = v_lb[2 * v_lb_dim].exp() + v_spec[4].exp() + v_spec[5].exp();
        assert!((sum_p2 - 1.0_f32).abs() < 1e-5);
    }
}

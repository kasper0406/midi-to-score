//! Pass-1 grid parsimony scoring and window planning for Top-K reranking.

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::{argmax_first_f64, cmp_f64_numpy};
use score_domain::vocabulary::{
    M2_PASS1_DIM, M2_STRIDE_NOTES, M2_WINDOW_NOTES, NUM_ONSET_CLASSES, ONSET_CLASS_FALLBACK,
};
use score_features::{encode_note_window_features, extract_note_grid_inputs, NoteGridInputs};

use crate::math::{log_softmax_slice, softmax_slice};
use crate::onset::onset_mode_tables;

/// Re-exported `BeatGridV2` note conditioning extraction from `score-features`.
pub fn extract_note_grid_inputs_for_decode(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
) -> NoteGridInputs {
    extract_note_grid_inputs(notes, grid)
}

/// Parsimony evaluation metrics produced by Pass 1 across a candidate grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsimonyScores {
    pub mean_onset_nll: f64,
    pub fallback_rate: f64,
    pub extreme_subdiv_rate: f64,
    pub scale_probs: [f32; 3],
}

/// Plan sliding `512`-note window start offsets (stride `384`, tail-covered, optionally subsampled).
pub fn plan_parsimony_windows(n_total: usize, max_windows: Option<usize>) -> Vec<usize> {
    if n_total == 0 {
        return Vec::new();
    }
    let end = if n_total >= M2_WINDOW_NOTES {
        n_total - M2_WINDOW_NOTES + 1
    } else {
        1
    };
    let mut starts: Vec<usize> = (0..end).step_by(M2_STRIDE_NOTES).collect();
    if starts.is_empty() || *starts.last().unwrap() + M2_WINDOW_NOTES < n_total {
        let last_s = n_total.saturating_sub(M2_WINDOW_NOTES);
        if starts.is_empty() || last_s != *starts.last().unwrap() {
            starts.push(last_s);
        }
    }
    if let Some(mw) = max_windows {
        if mw == 0 {
            starts.clear();
        } else if starts.len() > mw {
            if mw == 1 {
                starts = vec![starts[0]];
            } else {
                let last = starts.len() - 1;
                let mut picked = Vec::with_capacity(mw);
                for k in 0..mw {
                    let idx = if k == mw - 1 {
                        last
                    } else {
                        ((k as f64) * (last as f64) / ((mw - 1) as f64)) as usize
                    };
                    picked.push(starts[idx]);
                }
                starts = picked;
            }
        }
    }
    starts
}

/// Triangular window stitching weights over `M2_WINDOW_NOTES` (`max(0.1, tri / 256.0)`).
pub fn triangular_window_weights() -> [f32; M2_WINDOW_NOTES] {
    let mut tri_w = [0.0_f32; M2_WINDOW_NOTES];
    let half = (M2_WINDOW_NOTES as f32) * 0.5_f32;
    for (k, slot) in tri_w.iter_mut().enumerate() {
        let d = (k + 1).min(M2_WINDOW_NOTES - k) as f32;
        *slot = (d / half).max(0.1_f32);
    }
    tri_w
}

/// Stitch Pass-1 window logits (`[W, 512, 29]` onset + `[W, 3]` scale) and compute parsimony metrics.
pub fn score_pass1_parsimony_from_windows(
    n_total: usize,
    starts: &[usize],
    onset_logits_windows: &[f32],
    scale_logits_windows: &[f32],
) -> ScoreResult<ParsimonyScores> {
    if n_total == 0 || starts.is_empty() {
        return Ok(ParsimonyScores {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: [0.0, 1.0, 0.0],
        });
    }
    let w_count = starts.len();
    let exp_on_len = w_count
        .checked_mul(M2_WINDOW_NOTES)
        .and_then(|v| v.checked_mul(NUM_ONSET_CLASSES))
        .ok_or_else(|| ScoreError::InvalidArgument("onset window size overflow".to_string()))?;
    if onset_logits_windows.len() != exp_on_len {
        return Err(ScoreError::InvalidArgument(format!(
            "onset_logits_windows length ({}) != expected {w_count}x{M2_WINDOW_NOTES}x{NUM_ONSET_CLASSES} ({exp_on_len})",
            onset_logits_windows.len()
        )));
    }
    let exp_sc_len = w_count * 3;
    if scale_logits_windows.len() != exp_sc_len {
        return Err(ScoreError::InvalidArgument(format!(
            "scale_logits_windows length ({}) != expected {w_count}x3 ({exp_sc_len})",
            scale_logits_windows.len()
        )));
    }

    let tri_w = triangular_window_weights();
    let mut acc_onset = vec![0.0_f64; n_total * NUM_ONSET_CLASSES];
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
        let win_on_base = w_idx * M2_WINDOW_NOTES * NUM_ONSET_CLASSES;

        for loc in 0..cnt {
            let mut ww = tri_w[loc];
            if at_start {
                ww = ww.max(0.5_f32);
            }
            if at_end {
                ww = ww.max(0.5_f32);
            }
            let src_row = &onset_logits_windows
                [win_on_base + loc * NUM_ONSET_CLASSES..win_on_base + (loc + 1) * NUM_ONSET_CLASSES];
            let dst_row =
                &mut acc_onset[(s + loc) * NUM_ONSET_CLASSES..(s + loc + 1) * NUM_ONSET_CLASSES];
            for c in 0..NUM_ONSET_CLASSES {
                dst_row[c] += (src_row[c] * ww) as f64;
            }
            w_node[s + loc] += ww as f64;
        }

        let sc_base = w_idx * 3;
        let cnt_f = cnt as f64;
        for j in 0..3 {
            scale_logit_sum[j] += (scale_logits_windows[sc_base + j] as f64) * cnt_f;
        }
        scale_w_sum += cnt_f;
    }

    let tables = onset_mode_tables();
    let mut covered_cnt = 0usize;
    let mut nll_sum = 0.0_f64;
    let mut fb_cnt = 0usize;
    let mut ext_cnt = 0usize;
    let mut stitched_row = [0.0_f64; NUM_ONSET_CLASSES];
    let mut lp_row = [0.0_f64; NUM_ONSET_CLASSES];

    for i in 0..n_total {
        let w = w_node[i];
        if w <= 0.0 {
            continue;
        }
        covered_cnt += 1;
        let src = &acc_onset[i * NUM_ONSET_CLASSES..(i + 1) * NUM_ONSET_CLASSES];
        for c in 0..NUM_ONSET_CLASSES {
            stitched_row[c] = src[c] / w;
        }
        log_softmax_slice(&stitched_row, &mut lp_row);
        let mut max_lp = f64::NEG_INFINITY;
        for &v in &lp_row {
            if v > max_lp {
                max_lp = v;
            }
        }
        nll_sum += -max_lp;
        let pred_cls = argmax_first_f64(&stitched_row).unwrap_or(0);
        if pred_cls == ONSET_CLASS_FALLBACK {
            fb_cnt += 1;
        }
        if tables.extreme_mask[pred_cls] {
            ext_cnt += 1;
        }
    }

    if covered_cnt == 0 {
        return Ok(ParsimonyScores {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: [0.0, 1.0, 0.0],
        });
    }

    let denom_cov = covered_cnt as f64;
    let denom_sc = scale_w_sum.max(1.0);
    let mean_scale_logits = [
        scale_logit_sum[0] / denom_sc,
        scale_logit_sum[1] / denom_sc,
        scale_logit_sum[2] / denom_sc,
    ];
    let mut sc_probs_64 = [0.0_f64; 3];
    softmax_slice(&mean_scale_logits, &mut sc_probs_64);

    Ok(ParsimonyScores {
        mean_onset_nll: nll_sum / denom_cov,
        fallback_rate: (fb_cnt as f64) / denom_cov,
        extreme_subdiv_rate: (ext_cnt as f64) / denom_cov,
        scale_probs: [
            sc_probs_64[0] as f32,
            sc_probs_64[1] as f32,
            sc_probs_64[2] as f32,
        ],
    })
}

/// Sort notes, extract grid features, batch windows into `predict_batch`, and score Pass-1 parsimony.
pub fn score_grid_parsimony_with_pass1<F>(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    grid: &BeatGridV2,
    offset_semantics: f64,
    batch_size: usize,
    max_windows: Option<usize>,
    mut predict_batch: F,
) -> ScoreResult<ParsimonyScores>
where
    F: FnMut(&[f32], &[f32], usize, usize) -> ScoreResult<(Vec<f32>, Vec<f32>)>,
{
    let n_total = notes.len();
    if n_total == 0 {
        return Ok(ParsimonyScores {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: [0.0, 1.0, 0.0],
        });
    }

    let mut ordered = notes.to_vec();
    ordered.sort_by(|a, b| {
        cmp_f64_numpy(a.onset_sec, b.onset_sec)
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });

    let grid_inputs = extract_note_grid_inputs(&ordered, grid);
    let starts = plan_parsimony_windows(n_total, max_windows);
    if starts.is_empty() {
        return Ok(ParsimonyScores {
            mean_onset_nll: 0.0,
            fallback_rate: 0.0,
            extreme_subdiv_rate: 0.0,
            scale_probs: [0.0, 1.0, 0.0],
        });
    }

    let bs = batch_size.max(1);
    let win_feat_len = M2_WINDOW_NOTES * M2_PASS1_DIM;
    let mut all_onset_windows = Vec::with_capacity(starts.len() * M2_WINDOW_NOTES * NUM_ONSET_CLASSES);
    let mut all_scale_windows = Vec::with_capacity(starts.len() * 3);

    for chunk in starts.chunks(bs) {
        let real_n = chunk.len();
        let mut xs_flat = Vec::with_capacity(bs * win_feat_len);
        let mut ms_flat = Vec::with_capacity(bs * M2_WINDOW_NOTES);
        let mut last_x: Option<Vec<f32>> = None;
        let mut last_m: Option<Vec<f32>> = None;

        for &s in chunk {
            let e = (s + M2_WINDOW_NOTES).min(n_total);
            let encoded = encode_note_window_features(
                &ordered[s..e],
                pedals,
                &grid_inputs.beat_positions[s..e],
                &grid_inputs.beat_in_bar[s..e],
                &grid_inputs.local_ibis[s..e],
                &grid_inputs.pulse_grouping_ids[s..e],
                &grid_inputs.quarters_per_beat[s..e],
                &grid_inputs.grid_confidence[s..e],
                offset_semantics,
                M2_WINDOW_NOTES,
            )?;
            xs_flat.extend_from_slice(&encoded.features.data);
            ms_flat.extend_from_slice(&encoded.mask);
            last_x = Some(encoded.features.data);
            last_m = Some(encoded.mask);
        }

        if let (Some(lx), Some(lm)) = (last_x, last_m) {
            for _ in real_n..bs {
                xs_flat.extend_from_slice(&lx);
                ms_flat.extend_from_slice(&lm);
            }
        }

        let (on_batch, sc_batch) = predict_batch(&xs_flat, &ms_flat, real_n, bs)?;
        let need_on = real_n * M2_WINDOW_NOTES * NUM_ONSET_CLASSES;
        let need_sc = real_n * 3;
        if on_batch.len() < need_on {
            return Err(ScoreError::InvalidArgument(format!(
                "predict_batch onset_logits len ({}) < {need_on}",
                on_batch.len()
            )));
        }
        if sc_batch.len() < need_sc {
            return Err(ScoreError::InvalidArgument(format!(
                "predict_batch scale_logits len ({}) < {need_sc}",
                sc_batch.len()
            )));
        }
        all_onset_windows.extend_from_slice(&on_batch[..need_on]);
        all_scale_windows.extend_from_slice(&sc_batch[..need_sc]);
    }

    score_pass1_parsimony_from_windows(n_total, &starts, &all_onset_windows, &all_scale_windows)
}

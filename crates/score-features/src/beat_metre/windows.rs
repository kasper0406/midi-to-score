//! BeatMetre inference window chunking/padding and Hann-weighted overlap stitching.

use score_domain::numeric::hanning;
use score_domain::vocabulary::{NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS};
use score_domain::{ScoreError, ScoreResult};

/// Number of unified BeatMetre bar-phase classes (`0..=7`).
pub const BM_NUM_PHASE_CLASSES: usize = 8;

use crate::MatrixF32;

use super::m1_summary::softmax_rows_f32;

/// One padded batch of `[pad_b, max_beats, feat_dim]` BeatMetre feature windows and masks.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatMetreWindowBatch {
    pub x_batch: Vec<f32>,
    pub mask_batch: Vec<f32>,
    pub pad_b: usize,
    pub real_n: usize,
    pub max_beats: usize,
    pub feat_dim: usize,
    pub starts: Vec<usize>,
}

/// Complete windowing plan for `_predict_beat_metre_from_feats`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatMetreWindowPlan {
    pub n_beats: usize,
    pub max_beats: usize,
    pub feat_dim: usize,
    pub starts: Vec<usize>,
    pub batches: Vec<BeatMetreWindowBatch>,
}

/// Stitched full-piece BeatMetre logits & probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatMetrePredictions {
    pub downbeat_logits: Vec<f32>,
    pub downbeat_probs: Vec<f32>,
    pub grouping_logits: MatrixF32,
    pub grouping_probs: MatrixF32,
    pub written_ts_logits: MatrixF32,
    pub written_ts_probs: MatrixF32,
    pub octave_logits: MatrixF32,
    pub octave_probs: MatrixF32,
    pub phase_logits: Option<MatrixF32>,
    pub phase_probs: Option<MatrixF32>,
}

/// Plan overlap windows and static-shape padded batches for BeatMetre inference.
pub fn plan_beat_metre_windows(
    feats: &MatrixF32,
    max_beats: usize,
    feat_dim: usize,
    batch_size: usize,
) -> ScoreResult<BeatMetreWindowPlan> {
    if max_beats == 0 || feat_dim == 0 || batch_size == 0 {
        return Err(ScoreError::InvalidArgument(
            "max_beats, feat_dim, and batch_size must be >= 1".to_string(),
        ));
    }
    if feats.cols < feat_dim {
        return Err(ScoreError::InvalidArgument(format!(
            "BeatMetreTransformerNNX expects {feat_dim} features, got {}",
            feats.cols
        )));
    }
    let n_b = feats.rows;
    if n_b == 0 {
        return Ok(BeatMetreWindowPlan {
            n_beats: 0,
            max_beats,
            feat_dim,
            starts: Vec::new(),
            batches: Vec::new(),
        });
    }

    let hop = (max_beats / 2).max(1);
    let mut starts = Vec::new();
    if n_b <= max_beats {
        starts.push(0usize);
    } else {
        let mut s = 0usize;
        let limit = (n_b - max_beats + 1).max(1);
        while s < limit {
            starts.push(s);
            s += hop;
        }
        let last_s = *starts.last().unwrap();
        if last_s + max_beats < n_b {
            starts.push(n_b - max_beats);
        }
    }

    let mut batches = Vec::with_capacity(starts.len().div_ceil(batch_size));
    for chunk in starts.chunks(batch_size) {
        let real_n = chunk.len();
        let mut pad_b = batch_size;
        for b_cap in [1usize, 2, 4] {
            if real_n <= b_cap && b_cap <= batch_size {
                pad_b = b_cap;
                break;
            }
        }
        pad_b = pad_b.max(real_n);

        let mut x_batch = vec![0.0_f32; pad_b * max_beats * feat_dim];
        let mut mask_batch = vec![0.0_f32; pad_b * max_beats];
        for (bi, &s) in chunk.iter().enumerate() {
            let e = n_b.min(s + max_beats);
            let ln = e - s;
            let x_dst = &mut x_batch[bi * max_beats * feat_dim..(bi + 1) * max_beats * feat_dim];
            for row_i in 0..ln {
                let src_row = feats.row(s + row_i);
                x_dst[row_i * feat_dim..(row_i + 1) * feat_dim]
                    .copy_from_slice(&src_row[..feat_dim]);
            }
            let m_dst = &mut mask_batch[bi * max_beats..(bi + 1) * max_beats];
            m_dst[..ln].fill(1.0);
        }
        if real_n < pad_b {
            let last_x_off = (real_n - 1) * max_beats * feat_dim;
            let last_m_off = (real_n - 1) * max_beats;
            for bi in real_n..pad_b {
                let dst_x_off = bi * max_beats * feat_dim;
                x_batch.copy_within(last_x_off..last_x_off + max_beats * feat_dim, dst_x_off);
                let dst_m_off = bi * max_beats;
                mask_batch.copy_within(last_m_off..last_m_off + max_beats, dst_m_off);
            }
        }

        batches.push(BeatMetreWindowBatch {
            x_batch,
            mask_batch,
            pad_b,
            real_n,
            max_beats,
            feat_dim,
            starts: chunk.to_vec(),
        });
    }

    Ok(BeatMetreWindowPlan {
        n_beats: n_b,
        max_beats,
        feat_dim,
        starts,
        batches,
    })
}

/// Hann-stitch per-window BeatMetre logits `[len(starts), max_beats, ...]` back to `[n_beats, ...]`.
pub fn stitch_beat_metre_predictions(
    n_beats: usize,
    max_beats: usize,
    starts: &[usize],
    db_windows: &[&[f64]],
    grp_windows: &[&[f64]],
    wts_windows: &[&[f64]],
    oct_windows: &[&[f64]],
) -> ScoreResult<BeatMetrePredictions> {
    stitch_beat_metre_predictions_with_phase(
        n_beats,
        max_beats,
        starts,
        db_windows,
        grp_windows,
        wts_windows,
        oct_windows,
        None,
    )
}

/// Hann-stitch per-window BeatMetre logits including optional 8-way `phase_logits [n_beats, 8]`.
#[allow(clippy::too_many_arguments)]
pub fn stitch_beat_metre_predictions_with_phase(
    n_beats: usize,
    max_beats: usize,
    starts: &[usize],
    db_windows: &[&[f64]],
    grp_windows: &[&[f64]],
    wts_windows: &[&[f64]],
    oct_windows: &[&[f64]],
    phase_windows: Option<&[&[f64]]>,
) -> ScoreResult<BeatMetrePredictions> {
    if n_beats == 0 {
        let (phase_logits, phase_probs) = if phase_windows.is_some() {
            (
                Some(MatrixF32::zeros(0, BM_NUM_PHASE_CLASSES)),
                Some(MatrixF32::zeros(0, BM_NUM_PHASE_CLASSES)),
            )
        } else {
            (None, None)
        };
        return Ok(BeatMetrePredictions {
            downbeat_logits: Vec::new(),
            downbeat_probs: Vec::new(),
            grouping_logits: MatrixF32::zeros(0, NUM_PULSE_GROUPINGS),
            grouping_probs: MatrixF32::zeros(0, NUM_PULSE_GROUPINGS),
            written_ts_logits: MatrixF32::zeros(0, NUM_WRITTEN_TS),
            written_ts_probs: MatrixF32::zeros(0, NUM_WRITTEN_TS),
            octave_logits: MatrixF32::zeros(0, 3),
            octave_probs: MatrixF32::zeros(0, 3),
            phase_logits,
            phase_probs,
        });
    }
    let n_win = starts.len();
    if n_win == 0
        || db_windows.len() != n_win
        || grp_windows.len() != n_win
        || wts_windows.len() != n_win
        || oct_windows.len() != n_win
        || phase_windows.is_some_and(|pw| pw.len() != n_win)
    {
        return Err(ScoreError::InvalidArgument(
            "stitch_beat_metre_predictions window count mismatch".to_string(),
        ));
    }

    let hann: Vec<f64> = hanning(max_beats).into_iter().map(|v| v.max(0.05)).collect();
    let mut acc_db = vec![0.0_f64; n_beats];
    let mut acc_grp = vec![0.0_f64; n_beats * NUM_PULSE_GROUPINGS];
    let mut acc_wts = vec![0.0_f64; n_beats * NUM_WRITTEN_TS];
    let mut acc_oct = vec![0.0_f64; n_beats * 3];
    let mut acc_ph = phase_windows.map(|_| vec![0.0_f64; n_beats * BM_NUM_PHASE_CLASSES]);
    let mut acc_w = vec![0.0_f64; n_beats];

    let single = n_win == 1;
    for wi in 0..n_win {
        let s = starts[wi];
        if s >= n_beats {
            return Err(ScoreError::InvalidArgument(format!(
                "window start {s} >= n_beats {n_beats}"
            )));
        }
        let ln = max_beats.min(n_beats - s);
        let db_w = db_windows[wi];
        let grp_w = grp_windows[wi];
        let wts_w = wts_windows[wi];
        let oct_w = oct_windows[wi];
        let ph_w_opt = phase_windows.map(|pw| pw[wi]);
        if db_w.len() < ln
            || grp_w.len() < ln * NUM_PULSE_GROUPINGS
            || wts_w.len() < ln * NUM_WRITTEN_TS
            || oct_w.len() < ln * 3
            || ph_w_opt.is_some_and(|pw| pw.len() < ln * BM_NUM_PHASE_CLASSES)
        {
            return Err(ScoreError::InvalidArgument(format!(
                "window {wi} buffer too small for length {ln}"
            )));
        }
        let clamp_start = s == 0;
        let clamp_end = s + ln >= n_beats;
        for j in 0..ln {
            let mut w = if single { 1.0 } else { hann[j] };
            if clamp_start || clamp_end {
                w = w.max(0.5);
            }
            let out_i = s + j;
            acc_db[out_i] += db_w[j] * w;
            for c in 0..NUM_PULSE_GROUPINGS {
                acc_grp[out_i * NUM_PULSE_GROUPINGS + c] +=
                    grp_w[j * NUM_PULSE_GROUPINGS + c] * w;
            }
            for c in 0..NUM_WRITTEN_TS {
                acc_wts[out_i * NUM_WRITTEN_TS + c] += wts_w[j * NUM_WRITTEN_TS + c] * w;
            }
            for c in 0..3 {
                acc_oct[out_i * 3 + c] += oct_w[j * 3 + c] * w;
            }
            if let (Some(ref mut ph_dst), Some(ph_w)) = (&mut acc_ph, ph_w_opt) {
                for c in 0..BM_NUM_PHASE_CLASSES {
                    ph_dst[out_i * BM_NUM_PHASE_CLASSES + c] +=
                        ph_w[j * BM_NUM_PHASE_CLASSES + c] * w;
                }
            }
            acc_w[out_i] += w;
        }
    }

    let mut db_lg = Vec::with_capacity(n_beats);
    let mut db_p = Vec::with_capacity(n_beats);
    let mut grp_lg = vec![0.0_f32; n_beats * NUM_PULSE_GROUPINGS];
    let mut wts_lg = vec![0.0_f32; n_beats * NUM_WRITTEN_TS];
    let mut oct_lg = vec![0.0_f32; n_beats * 3];

    for i in 0..n_beats {
        let w_safe = acc_w[i].max(1e-6);
        let db_val = (acc_db[i] / w_safe) as f32;
        db_lg.push(db_val);
        let db_clamped = (db_val as f64).clamp(-30.0, 30.0);
        db_p.push((1.0 / (1.0 + (-db_clamped).exp())) as f32);

        for c in 0..NUM_PULSE_GROUPINGS {
            grp_lg[i * NUM_PULSE_GROUPINGS + c] =
                (acc_grp[i * NUM_PULSE_GROUPINGS + c] / w_safe) as f32;
        }
        for c in 0..NUM_WRITTEN_TS {
            wts_lg[i * NUM_WRITTEN_TS + c] = (acc_wts[i * NUM_WRITTEN_TS + c] / w_safe) as f32;
        }
        for c in 0..3 {
            oct_lg[i * 3 + c] = (acc_oct[i * 3 + c] / w_safe) as f32;
        }
    }

    let grp_p = softmax_rows_f32(&grp_lg, n_beats, NUM_PULSE_GROUPINGS)?;
    let wts_p = softmax_rows_f32(&wts_lg, n_beats, NUM_WRITTEN_TS)?;
    let oct_p = softmax_rows_f32(&oct_lg, n_beats, 3)?;

    let (phase_logits, phase_probs) = if let Some(ph_acc) = acc_ph {
        let mut ph_lg = vec![0.0_f32; n_beats * BM_NUM_PHASE_CLASSES];
        for i in 0..n_beats {
            let w_safe = acc_w[i].max(1e-6);
            for c in 0..BM_NUM_PHASE_CLASSES {
                ph_lg[i * BM_NUM_PHASE_CLASSES + c] =
                    (ph_acc[i * BM_NUM_PHASE_CLASSES + c] / w_safe) as f32;
            }
        }
        let ph_p = softmax_rows_f32(&ph_lg, n_beats, BM_NUM_PHASE_CLASSES)?;
        // Derive downbeat probability/logit consistently from unified phase class 0.
        for i in 0..n_beats {
            let p0 = (ph_p[i * BM_NUM_PHASE_CLASSES] as f64).clamp(1e-6, 1.0 - 1e-6);
            db_p[i] = p0 as f32;
            db_lg[i] = (p0 / (1.0 - p0)).ln() as f32;
        }
        (
            Some(MatrixF32::from_vec(ph_lg, n_beats, BM_NUM_PHASE_CLASSES)?),
            Some(MatrixF32::from_vec(ph_p, n_beats, BM_NUM_PHASE_CLASSES)?),
        )
    } else {
        (None, None)
    };

    Ok(BeatMetrePredictions {
        downbeat_logits: db_lg,
        downbeat_probs: db_p,
        grouping_logits: MatrixF32::from_vec(grp_lg, n_beats, NUM_PULSE_GROUPINGS)?,
        grouping_probs: MatrixF32::from_vec(grp_p, n_beats, NUM_PULSE_GROUPINGS)?,
        written_ts_logits: MatrixF32::from_vec(wts_lg, n_beats, NUM_WRITTEN_TS)?,
        written_ts_probs: MatrixF32::from_vec(wts_p, n_beats, NUM_WRITTEN_TS)?,
        octave_logits: MatrixF32::from_vec(oct_lg, n_beats, 3)?,
        octave_probs: MatrixF32::from_vec(oct_p, n_beats, 3)?,
        phase_logits,
        phase_probs,
    })
}

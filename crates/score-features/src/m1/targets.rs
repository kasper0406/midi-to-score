//! 50 Hz frame and 25 Hz token supervision targets & window slicer for Model 1.

use std::f64::consts::PI;

use score_domain::numeric::{cmp_f64_numpy, median_f64, round_ties_even, searchsorted_left};
use score_domain::vocabulary::{
    ts_to_pulse_grouping_id, ts_to_written_id, EVENT_DOWNBEAT, EVENT_NO_EVENT, EVENT_OTHER_BEAT,
    FRAME_HOP_SEC, FRAME_RATE_HZ, IBI_BASE_SEC, IBI_BINS_PER_OCTAVE, M1_STRIDE, NUM_IBI_BINS,
    NUM_IBI_BINS_55, PULSE_GROUPING_IS_COMPOUND,
};
use score_domain::{ScoreError, ScoreResult, TimeSignature};

use crate::MatrixF32;

/// Frame-level (50 Hz) and token-level (25 Hz) supervision targets for Model 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1Targets {
    pub num_frames: usize,
    pub num_tokens: usize,
    pub event: Vec<i32>,
    pub event_mask: Vec<f32>,
    pub subbeat: Vec<f32>,
    pub subbeat_mask: Vec<f32>,
    pub subframe: Vec<f32>,
    pub subframe_mask: Vec<f32>,
    pub ibi_soft: Option<MatrixF32>,
    pub ibi_pos: Vec<f32>,
    pub ibi_bin: Vec<i32>,
    pub ibi_mask: Vec<f32>,
    pub phase_sc: MatrixF32,
    pub phase_mask: Vec<f32>,
    pub grouping: Vec<i32>,
    pub written_ts: Vec<i32>,
    pub metre_mask: Vec<f32>,
    pub ts_change: Vec<f32>,
}

/// Fixed-shape Model 1 input window + validity mask + optional aligned targets.
#[derive(Debug, Clone, PartialEq)]
pub struct Model1Window {
    pub x_win: MatrixF32,
    pub valid_mask: Vec<f32>,
    pub targets: Option<Model1Targets>,
}

/// Precomputed source/destination frame and token bounds for `slice_model1_window`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSliceBounds {
    pub src_lo: usize,
    pub dst_lo: usize,
    pub copy_len: usize,
    pub tok_win: usize,
    pub tok_src_lo: usize,
    pub tok_dst_lo: usize,
    pub tok_len: usize,
}

/// Compute snapped frame & token slice bounds for a Model 1 window.
pub fn model1_window_slice_bounds(
    total_frames: usize,
    tok_total: usize,
    start_frame: isize,
    window_frames: usize,
) -> WindowSliceBounds {
    let start_snapped = start_frame - start_frame.rem_euclid(M1_STRIDE as isize);
    let end_frame = start_snapped + (window_frames as isize);
    let tok_win = window_frames / M1_STRIDE;

    let src_lo_i = start_snapped.max(0);
    let src_hi_i = (total_frames as isize).min(end_frame);
    let copy_len = (src_hi_i - src_lo_i).max(0) as usize;
    let src_lo = src_lo_i as usize;
    let dst_lo = (src_lo_i - start_snapped) as usize;
    let src_hi = src_lo + copy_len;

    let tok_src_lo = src_lo / M1_STRIDE;
    let tok_dst_lo = dst_lo / M1_STRIDE;
    let tok_src_hi = tok_total.min(src_hi.div_ceil(M1_STRIDE));
    let tok_len = if copy_len > 0 {
        tok_win
            .saturating_sub(tok_dst_lo)
            .min(tok_src_hi.saturating_sub(tok_src_lo))
    } else {
        0
    };

    WindowSliceBounds {
        src_lo,
        dst_lo,
        copy_len,
        tok_win,
        tok_src_lo,
        tok_dst_lo,
        tok_len,
    }
}

fn validate_num_ibi_bins(num_ibi_bins: usize) -> ScoreResult<()> {
    if matches!(num_ibi_bins, NUM_IBI_BINS | NUM_IBI_BINS_55) {
        Ok(())
    } else {
        Err(ScoreError::InvalidArgument(format!(
            "num_ibi_bins must be {NUM_IBI_BINS} or {NUM_IBI_BINS_55}, got {num_ibi_bins}"
        )))
    }
}

/// Return a lightly smoothed `num_ibi_bins`-bin probability target centered on `ibi_sec`.
///
/// Only `49` (`NUM_IBI_BINS`) and `55` (`NUM_IBI_BINS_55`) are supported.
pub fn ibi_sec_to_soft_target_with_bins(
    ibi_sec: f64,
    sigma_bins: f64,
    num_ibi_bins: usize,
) -> ScoreResult<Vec<f32>> {
    validate_num_ibi_bins(num_ibi_bins)?;
    let pos = (24.0 + IBI_BINS_PER_OCTAVE * (ibi_sec.max(1e-4) / IBI_BASE_SEC).log2())
        .clamp(0.0, (num_ibi_bins - 1) as f64) as f32;
    let sig = (sigma_bins as f32).max(1e-6);
    let mut logits = vec![0.0_f32; num_ibi_bins];
    let mut max_l = f32::NEG_INFINITY;
    for (k, slot) in logits.iter_mut().enumerate() {
        let d = (k as f32 - pos) / sig;
        let v = -0.5_f32 * d * d;
        *slot = v;
        if v > max_l {
            max_l = v;
        }
    }
    let mut probs = vec![0.0_f32; num_ibi_bins];
    let mut sum = 0.0_f32;
    for (k, &l) in logits.iter().enumerate() {
        let p = (l - max_l).exp();
        probs[k] = p;
        sum += p;
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    Ok(probs)
}

/// Return a lightly smoothed 49-bin probability target centered on `ibi_sec`.
pub fn ibi_sec_to_soft_target(ibi_sec: f64, sigma_bins: f64) -> [f32; NUM_IBI_BINS] {
    let vec = ibi_sec_to_soft_target_with_bins(ibi_sec, sigma_bins, NUM_IBI_BINS)
        .expect("NUM_IBI_BINS is a valid IBI bin count");
    let mut probs = [0.0_f32; NUM_IBI_BINS];
    probs.copy_from_slice(&vec);
    probs
}

/// Build frame-level (50 Hz) and token-level (25 Hz) supervision targets for Model 1
/// with a configurable IBI bin count (`49` legacy or `55` long-horizon).
pub fn build_model1_targets_with_bins<S: AsRef<str>>(
    num_frames: usize,
    beats_sec: &[f64],
    downbeats_sec: &[f64],
    beat_types: &[S],
    time_signatures: &[(f64, TimeSignature, Option<i32>)],
    compute_ibi_soft: bool,
    num_ibi_bins: usize,
) -> ScoreResult<Model1Targets> {
    validate_num_ibi_bins(num_ibi_bins)?;
    let t_tok = num_frames.div_ceil(M1_STRIDE);
    let mut event = vec![EVENT_NO_EVENT as i32; num_frames];
    let mut event_mask = vec![1.0_f32; num_frames];
    let mut subbeat = vec![0.0_f32; num_frames];
    let mut subbeat_mask = vec![0.0_f32; num_frames];
    let mut subframe = vec![0.0_f32; num_frames];
    let mut subframe_mask = vec![0.0_f32; num_frames];
    let mut ibi_soft = if compute_ibi_soft {
        Some(MatrixF32::zeros(num_frames, num_ibi_bins))
    } else {
        None
    };
    let mut ibi_pos = vec![0.0_f32; num_frames];
    let mut ibi_bin = vec![0_i32; num_frames];
    let mut ibi_mask = vec![0.0_f32; num_frames];
    let mut phase_sc = MatrixF32::zeros(num_frames, 2);
    let mut phase_mask = vec![0.0_f32; num_frames];

    let mut grouping = vec![0_i32; t_tok];
    let mut written_ts = vec![0_i32; t_tok];
    let mut metre_mask = vec![0.0_f32; t_tok];
    let mut ts_change = vec![0.0_f32; t_tok];

    let n_b = beats_sec.len();
    if n_b < 2 {
        return Ok(Model1Targets {
            num_frames,
            num_tokens: t_tok,
            event,
            event_mask,
            subbeat,
            subbeat_mask,
            subframe,
            subframe_mask,
            ibi_soft,
            ibi_pos,
            ibi_bin,
            ibi_mask,
            phase_sc,
            phase_mask,
            grouping,
            written_ts,
            metre_mask,
            ts_change,
        });
    }

    let mut db_times = downbeats_sec.to_vec();
    db_times.sort_by(|&a, &b| cmp_f64_numpy(a, b));

    let mut near_db = vec![false; n_b];
    if !db_times.is_empty() {
        for (i, &b) in beats_sec.iter().enumerate() {
            let ins = searchsorted_left(&db_times, b);
            let d_left = if ins > 0 {
                (b - db_times[ins - 1]).abs()
            } else {
                1e9
            };
            let d_right = if ins < db_times.len() {
                (b - db_times[ins]).abs()
            } else {
                1e9
            };
            near_db[i] = d_left.min(d_right) <= 0.015;
        }
    }

    let mut sorted_ts = time_signatures.to_vec();
    sorted_ts.sort_by(|a, b| cmp_f64_numpy(a.0, b.0));
    let ts_is_cmp: Vec<bool> = sorted_ts
        .iter()
        .map(|&(_, ts, ann_bpb)| {
            let gid = ts_to_pulse_grouping_id(ts.numerator, ts.denominator, ann_bpb);
            PULSE_GROUPING_IS_COMPOUND.get(gid).copied().unwrap_or(false)
        })
        .collect();

    let is_compound_at = |t_sec: f64| -> bool {
        if sorted_ts.is_empty() {
            return false;
        }
        let mut seg = 0usize;
        for (si, &(st, _, _)) in sorted_ts.iter().enumerate() {
            if st <= t_sec + 1e-3 {
                seg = si;
            } else {
                break;
            }
        }
        ts_is_cmp[seg]
    };

    let log2_base = IBI_BASE_SEC.log2();
    let diffs: Vec<f64> = beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
    let med_ibi_f = median_f64(&diffs).unwrap_or(0.5).clamp(0.15, 2.0);

    let tail_lo_f = (((beats_sec[0] - 0.75 * med_ibi_f) * FRAME_RATE_HZ).floor() as isize)
        .clamp(0, num_frames as isize) as usize;
    let tail_hi_f =
        ((((beats_sec[n_b - 1] + 0.75 * med_ibi_f) * FRAME_RATE_HZ).ceil() as isize) + 1)
            .clamp(0, num_frames as isize) as usize;
    if tail_lo_f > 0 {
        event_mask[..tail_lo_f].fill(0.0);
    }
    if tail_hi_f < num_frames {
        event_mask[tail_hi_f..].fill(0.0);
    }

    let mut br_intervals: Vec<(f64, f64)> = Vec::new();
    let beat_type_at = |idx: usize| -> &str {
        beat_types.get(idx).map(|s| s.as_ref()).unwrap_or("b")
    };

    for i in 0..n_b {
        let b_sec = beats_sec[i];
        let btype = beat_type_at(i);
        let reliable = btype != "bR";
        let f_exact = b_sec * FRAME_RATE_HZ;
        let f_idx = round_ties_even(f_exact) as isize;

        if !reliable {
            let t_lo = if i > 0 {
                beats_sec[i - 1]
            } else {
                (b_sec - med_ibi_f).max(0.0)
            };
            let t_hi = if i + 1 < n_b {
                beats_sec[i + 1]
            } else {
                b_sec + med_ibi_f
            };
            br_intervals.push((t_lo, t_hi));
            let prev_rel = i > 0 && beat_type_at(i - 1) != "bR";
            let next_rel = (i + 1) < n_b && beat_type_at(i + 1) != "bR";
            let f_lo = ((round_ties_even(t_lo * FRAME_RATE_HZ) as isize)
                + if prev_rel { 3 } else { 0 })
            .clamp(0, num_frames as isize) as usize;
            let f_hi = ((round_ties_even(t_hi * FRAME_RATE_HZ) as isize)
                - if next_rel { 2 } else { 0 })
            .clamp(f_lo as isize, num_frames as isize) as usize;
            event_mask[f_lo..f_hi].fill(0.0);
            if f_idx >= 0 && (f_idx as usize) < num_frames {
                let m_lo = (f_idx - 2).max(0) as usize;
                let m_hi = (f_idx + 3).min(num_frames as isize) as usize;
                event_mask[m_lo..m_hi].fill(0.0);
            }
            continue;
        }

        if f_idx < 0 || (f_idx as usize) >= num_frames {
            continue;
        }
        let fu = f_idx as usize;

        event[fu] = if btype == "db" || near_db[i] {
            EVENT_DOWNBEAT as i32
        } else {
            EVENT_OTHER_BEAT as i32
        };
        subframe[fu] = (f_exact - (f_idx as f64)).clamp(-0.5, 0.5) as f32;
        subframe_mask[fu] = 1.0;
        for nb in [f_idx - 1, f_idx + 1] {
            if nb >= 0 && (nb as usize) < num_frames {
                let nbu = nb as usize;
                if event[nbu] == EVENT_NO_EVENT as i32 {
                    event_mask[nbu] = 0.0;
                }
            }
        }

        if i > 0 {
            let prev_type = beat_type_at(i - 1);
            let b_prev = beats_sec[i - 1];
            let dt = b_sec - b_prev;
            let min_ibi = 0.12_f64;
            let max_bin_sec =
                IBI_BASE_SEC * 2.0_f64.powf(((num_ibi_bins - 1) as f64 - 24.0) / IBI_BINS_PER_OCTAVE);
            let max_ibi = if num_ibi_bins == NUM_IBI_BINS {
                3.5_f64
            } else {
                max_bin_sec
            };
            if prev_type != "bR" && (min_ibi..=max_ibi).contains(&dt) {
                let pos = (24.0 + IBI_BINS_PER_OCTAVE * (dt.log2() - log2_base))
                    .clamp(0.0, (num_ibi_bins - 1) as f64);
                let bin_t = round_ties_even(pos) as i32;
                let pos_f32 = pos as f32;
                ibi_pos[fu] = pos_f32;
                ibi_bin[fu] = bin_t;
                ibi_mask[fu] = 1.0;

                let soft_t = if ibi_soft.is_some() {
                    Some(ibi_sec_to_soft_target_with_bins(dt, 0.6, num_ibi_bins)?)
                } else {
                    None
                };
                if let (Some(ref mut mat), Some(ref st)) = (&mut ibi_soft, &soft_t) {
                    mat.row_mut(fu).copy_from_slice(st);
                }
                for nb in [f_idx - 1, f_idx + 1] {
                    if nb >= 0 && (nb as usize) < num_frames {
                        let nbu = nb as usize;
                        if ibi_mask[nbu] == 0.0 {
                            ibi_pos[nbu] = pos_f32;
                            ibi_bin[nbu] = bin_t;
                            ibi_mask[nbu] = 0.5;
                            if let (Some(ref mut mat), Some(ref st)) = (&mut ibi_soft, &soft_t) {
                                mat.row_mut(nbu).copy_from_slice(st);
                            }
                        }
                    }
                }

                let f_prev = ((b_prev * FRAME_RATE_HZ).floor() as isize).max(0);
                let f_cur = ((b_sec * FRAME_RATE_HZ).ceil() as isize).min((num_frames - 1) as isize);
                if f_cur > f_prev {
                    for fi in (f_prev as usize)..=(f_cur as usize) {
                        let t = (fi as f64) * FRAME_HOP_SEC;
                        let phi = (t - b_prev) / dt;
                        if (0.0..=1.0).contains(&phi) {
                            let ang = 2.0 * PI * phi;
                            phase_sc.set(fi, 0, ang.sin() as f32);
                            phase_sc.set(fi, 1, ang.cos() as f32);
                            phase_mask[fi] = 1.0;
                            subbeat_mask[fi] = 1.0;
                        }
                    }
                }

                let sub_fracs: &[f64] = if is_compound_at(b_prev) {
                    &[1.0 / 3.0, 2.0 / 3.0]
                } else {
                    &[0.5]
                };
                for &sf in sub_fracs {
                    let f_sub = round_ties_even((b_prev + sf * dt) * FRAME_RATE_HZ) as isize;
                    if f_sub >= 0 && (f_sub as usize) < num_frames {
                        subbeat[f_sub as usize] = 1.0;
                    }
                }
            }
        }
    }

    let first_tok = (((beats_sec[0] * FRAME_RATE_HZ / (M1_STRIDE as f64)).floor() as isize)
        .clamp(0, t_tok as isize)) as usize;
    let last_tok =
        ((((beats_sec[n_b - 1] * FRAME_RATE_HZ / (M1_STRIDE as f64)).ceil() as isize) + 1)
            .clamp(0, t_tok as isize)) as usize;

    if !sorted_ts.is_empty() && t_tok > 0 {
        let tok_step = FRAME_HOP_SEC * (M1_STRIDE as f64);
        let tok_times: Vec<f64> = (0..t_tok).map(|ti| ((ti as f64) + 0.5) * tok_step).collect();

        for (seg_idx, &(t_start, ts_obj, ann_bpb)) in sorted_ts.iter().enumerate() {
            let t_end = if seg_idx + 1 < sorted_ts.len() {
                sorted_ts[seg_idx + 1].0
            } else {
                1e9
            };
            let g_id = ts_to_pulse_grouping_id(ts_obj.numerator, ts_obj.denominator, ann_bpb) as i32;
            let w_id = ts_to_written_id(ts_obj.numerator, ts_obj.denominator) as i32;
            let lo_t = if seg_idx == 0 { -1e9 } else { t_start };

            for (ti, &tt) in tok_times.iter().enumerate() {
                if tt >= lo_t && tt < t_end {
                    grouping[ti] = g_id;
                    written_ts[ti] = w_id;
                    metre_mask[ti] = 1.0;
                }
                if seg_idx > 0 {
                    let dist_sec = tt - t_start;
                    let gauss = (-0.5 * (dist_sec / 0.16).powi(2)).exp() as f32;
                    if gauss > ts_change[ti] {
                        ts_change[ti] = gauss;
                    }
                }
            }
        }

        metre_mask[..first_tok].fill(0.0);
        metre_mask[last_tok..].fill(0.0);
        for &(t_lo, t_hi) in &br_intervals {
            for (ti, &tt) in tok_times.iter().enumerate() {
                if tt >= t_lo && tt <= t_hi {
                    metre_mask[ti] = 0.0;
                }
            }
        }
    }

    Ok(Model1Targets {
        num_frames,
        num_tokens: t_tok,
        event,
        event_mask,
        subbeat,
        subbeat_mask,
        subframe,
        subframe_mask,
        ibi_soft,
        ibi_pos,
        ibi_bin,
        ibi_mask,
        phase_sc,
        phase_mask,
        grouping,
        written_ts,
        metre_mask,
        ts_change,
    })
}

/// Build frame-level (50 Hz) and token-level (25 Hz) supervision targets for Model 1 (49 IBI bins).
pub fn build_model1_targets<S: AsRef<str>>(
    num_frames: usize,
    beats_sec: &[f64],
    downbeats_sec: &[f64],
    beat_types: &[S],
    time_signatures: &[(f64, TimeSignature, Option<i32>)],
    compute_ibi_soft: bool,
) -> Model1Targets {
    build_model1_targets_with_bins(
        num_frames,
        beats_sec,
        downbeats_sec,
        beat_types,
        time_signatures,
        compute_ibi_soft,
        NUM_IBI_BINS,
    )
    .expect("NUM_IBI_BINS is a valid IBI bin count")
}

/// Slice a fixed-shape `[window_frames, D]` window + `valid_mask[window_frames]` + aligned targets.
pub fn slice_model1_window(
    x_full: &MatrixF32,
    targets_full: Option<&Model1Targets>,
    start_frame: isize,
    window_frames: usize,
) -> ScoreResult<Model1Window> {
    let total_f = x_full.rows;
    let feat_dim = x_full.cols;
    let tok_total = targets_full.map(|tf| tf.grouping.len()).unwrap_or(0);
    let b = model1_window_slice_bounds(total_f, tok_total, start_frame, window_frames);

    let mut x_win = MatrixF32::zeros(window_frames, feat_dim);
    let mut valid_mask = vec![0.0_f32; window_frames];

    if b.copy_len > 0 {
        for i in 0..b.copy_len {
            x_win
                .row_mut(b.dst_lo + i)
                .copy_from_slice(x_full.row(b.src_lo + i));
        }
        valid_mask[b.dst_lo..b.dst_lo + b.copy_len].fill(1.0);
    }

    let Some(tf) = targets_full else {
        return Ok(Model1Window {
            x_win,
            valid_mask,
            targets: None,
        });
    };

    if tf.num_frames != total_f {
        return Err(ScoreError::InvalidArgument(format!(
            "targets_full num_frames ({}) != x_full rows ({total_f})",
            tf.num_frames
        )));
    }

    let mut event = vec![0_i32; window_frames];
    let mut event_mask = vec![0.0_f32; window_frames];
    let mut subbeat = vec![0.0_f32; window_frames];
    let mut subbeat_mask = vec![0.0_f32; window_frames];
    let mut subframe = vec![0.0_f32; window_frames];
    let mut subframe_mask = vec![0.0_f32; window_frames];
    let mut ibi_pos = vec![0.0_f32; window_frames];
    let mut ibi_bin = vec![0_i32; window_frames];
    let mut ibi_mask = vec![0.0_f32; window_frames];
    let mut phase_sc = MatrixF32::zeros(window_frames, 2);
    let mut phase_mask = vec![0.0_f32; window_frames];
    let mut ibi_soft = tf
        .ibi_soft
        .as_ref()
        .map(|src| MatrixF32::zeros(window_frames, src.cols));

    let mut grouping = vec![0_i32; b.tok_win];
    let mut written_ts = vec![0_i32; b.tok_win];
    let mut metre_mask = vec![0.0_f32; b.tok_win];
    let mut ts_change = vec![0.0_f32; b.tok_win];

    if b.copy_len > 0 {
        let src_hi_u = b.src_lo + b.copy_len;
        let dst_hi_u = b.dst_lo + b.copy_len;

        event[b.dst_lo..dst_hi_u].copy_from_slice(&tf.event[b.src_lo..src_hi_u]);
        event_mask[b.dst_lo..dst_hi_u].copy_from_slice(&tf.event_mask[b.src_lo..src_hi_u]);
        subbeat[b.dst_lo..dst_hi_u].copy_from_slice(&tf.subbeat[b.src_lo..src_hi_u]);
        subbeat_mask[b.dst_lo..dst_hi_u].copy_from_slice(&tf.subbeat_mask[b.src_lo..src_hi_u]);
        subframe[b.dst_lo..dst_hi_u].copy_from_slice(&tf.subframe[b.src_lo..src_hi_u]);
        subframe_mask[b.dst_lo..dst_hi_u].copy_from_slice(&tf.subframe_mask[b.src_lo..src_hi_u]);
        ibi_pos[b.dst_lo..dst_hi_u].copy_from_slice(&tf.ibi_pos[b.src_lo..src_hi_u]);
        ibi_bin[b.dst_lo..dst_hi_u].copy_from_slice(&tf.ibi_bin[b.src_lo..src_hi_u]);
        ibi_mask[b.dst_lo..dst_hi_u].copy_from_slice(&tf.ibi_mask[b.src_lo..src_hi_u]);
        phase_mask[b.dst_lo..dst_hi_u].copy_from_slice(&tf.phase_mask[b.src_lo..src_hi_u]);
        for i in 0..b.copy_len {
            phase_sc
                .row_mut(b.dst_lo + i)
                .copy_from_slice(tf.phase_sc.row(b.src_lo + i));
        }
        if let (Some(ref src_soft), Some(ref mut dst_soft)) = (&tf.ibi_soft, &mut ibi_soft) {
            for i in 0..b.copy_len {
                dst_soft
                    .row_mut(b.dst_lo + i)
                    .copy_from_slice(src_soft.row(b.src_lo + i));
            }
        }

        if b.tok_len > 0 {
            grouping[b.tok_dst_lo..b.tok_dst_lo + b.tok_len]
                .copy_from_slice(&tf.grouping[b.tok_src_lo..b.tok_src_lo + b.tok_len]);
            written_ts[b.tok_dst_lo..b.tok_dst_lo + b.tok_len]
                .copy_from_slice(&tf.written_ts[b.tok_src_lo..b.tok_src_lo + b.tok_len]);
            metre_mask[b.tok_dst_lo..b.tok_dst_lo + b.tok_len]
                .copy_from_slice(&tf.metre_mask[b.tok_src_lo..b.tok_src_lo + b.tok_len]);
            ts_change[b.tok_dst_lo..b.tok_dst_lo + b.tok_len]
                .copy_from_slice(&tf.ts_change[b.tok_src_lo..b.tok_src_lo + b.tok_len]);
        }
    }

    Ok(Model1Window {
        x_win,
        valid_mask,
        targets: Some(Model1Targets {
            num_frames: window_frames,
            num_tokens: b.tok_win,
            event,
            event_mask,
            subbeat,
            subbeat_mask,
            subframe,
            subframe_mask,
            ibi_soft,
            ibi_pos,
            ibi_bin,
            ibi_mask,
            phase_sc,
            phase_mask,
            grouping,
            written_ts,
            metre_mask,
            ts_change,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_55_bins_map_slow_ibis_and_mask_out_of_range() {
        // Beats with dt = 2.65s, 3.0s, 3.5s, 4.0s, 0.10s
        let beats = [0.5, 3.15, 6.15, 9.65, 13.65, 13.75];
        let dbs = [0.5];
        let btypes = ["db", "b", "b", "b", "b", "b"];
        let tss = [(0.0, TimeSignature { numerator: 4, denominator: 4 }, Some(4))];
        let num_frames = ((15.0_f64) * FRAME_RATE_HZ).ceil() as usize;

        let tgts55 = build_model1_targets_with_bins(
            num_frames,
            &beats,
            &dbs,
            &btypes,
            &tss,
            true,
            NUM_IBI_BINS_55,
        )
        .unwrap();
        let soft = tgts55.ibi_soft.as_ref().unwrap();
        assert_eq!(soft.cols, NUM_IBI_BINS_55);

        // dt = 2.65s -> bin ~49 (not clamped to 48)
        let f_265 = round_ties_even(beats[1] * FRAME_RATE_HZ) as usize;
        assert_eq!(tgts55.ibi_mask[f_265], 1.0);
        assert!(tgts55.ibi_bin[f_265] >= 49 && tgts55.ibi_bin[f_265] <= 54);

        // dt = 3.0s -> pos = 24 + 12*log2(3.0/0.625) = 51.156 -> bin 51 (near 51-52)
        let f_300 = round_ties_even(beats[2] * FRAME_RATE_HZ) as usize;
        assert_eq!(tgts55.ibi_mask[f_300], 1.0);
        assert!((tgts55.ibi_pos[f_300] - 51.1564).abs() < 0.01);
        assert!(tgts55.ibi_bin[f_300] == 51 || tgts55.ibi_bin[f_300] == 52);
        let s300: f32 = soft.row(f_300).iter().sum();
        assert!((s300 - 1.0).abs() < 1e-5);
        assert!(soft.row(f_300)[51] + soft.row(f_300)[52] > 0.70);

        // dt = 3.5s -> below bin 54 center (~3.5355s), maps into bin 54
        let f_350 = round_ties_even(beats[3] * FRAME_RATE_HZ) as usize;
        assert_eq!(tgts55.ibi_mask[f_350], 1.0);
        assert_eq!(tgts55.ibi_bin[f_350], 54);

        // dt = 4.0s -> exceeds max_bin_sec (~3.5355s): MUST be masked, not clamped!
        let f_400 = round_ties_even(beats[4] * FRAME_RATE_HZ) as usize;
        assert_eq!(tgts55.ibi_mask[f_400], 0.0);
        assert!(soft.row(f_400).iter().all(|&v| v == 0.0));

        // dt = 0.10s -> below min_ibi (0.12s): MUST be masked, not clamped!
        let f_010 = round_ties_even(beats[5] * FRAME_RATE_HZ) as usize;
        assert_eq!(tgts55.ibi_mask[f_010], 0.0);
        assert!(soft.row(f_010).iter().all(|&v| v == 0.0));

        // Window slicing preserves 55-bin soft target width
        let x_full = MatrixF32::zeros(num_frames, 4);
        let win = slice_model1_window(&x_full, Some(&tgts55), 0, 1024).unwrap();
        assert_eq!(win.targets.unwrap().ibi_soft.unwrap().cols, NUM_IBI_BINS_55);
    }

    #[test]
    fn soft_target_default_49_matches_with_bins() {
        let p49 = ibi_sec_to_soft_target(0.75, 0.6);
        let p49_w = ibi_sec_to_soft_target_with_bins(0.75, 0.6, NUM_IBI_BINS).unwrap();
        assert_eq!(p49.len(), NUM_IBI_BINS);
        assert_eq!(&p49[..], &p49_w[..]);
        let s55 = ibi_sec_to_soft_target_with_bins(3.0, 0.6, NUM_IBI_BINS_55).unwrap();
        assert_eq!(s55.len(), NUM_IBI_BINS_55);
        let argmax = s55
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!(argmax == 51 || argmax == 52);
    }

    #[test]
    fn rejects_unsupported_num_ibi_bins() {
        let beats = [0.5, 1.0];
        let dbs = [0.5];
        let btypes = ["db", "b"];
        let tss = [(0.0, TimeSignature { numerator: 4, denominator: 4 }, Some(4))];
        for bad_bins in [0, 10, 48, 50, 1_000_000] {
            assert!(
                ibi_sec_to_soft_target_with_bins(0.5, 0.6, bad_bins).is_err(),
                "expected soft target to reject num_ibi_bins={bad_bins}"
            );
            assert!(
                build_model1_targets_with_bins(100, &beats, &dbs, &btypes, &tss, true, bad_bins)
                    .is_err(),
                "expected target builder to reject num_ibi_bins={bad_bins}"
            );
        }
    }
}

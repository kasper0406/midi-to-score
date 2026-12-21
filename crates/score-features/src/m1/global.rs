//! Coarse 0.64 s (1.56 Hz) global phrase context pooling and window slicing for Model 1.

use score_domain::vocabulary::{
    M1_GLOBAL_DIM, M1_GLOBAL_DIM_V13, M1_INPUT_DIM_V13, M1_INPUT_DIM_V7, M1_SLOW_COMB_LAGS,
    M1_STRIDE, NUM_IBI_BINS,
};
use score_domain::{ScoreError, ScoreResult};

use crate::MatrixF32;

/// Fixed-shape `[global_tokens, d_g]` global context window + `[global_tokens]` validity mask.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalContextWindow {
    pub x_global: MatrixF32,
    pub global_mask: Vec<f32>,
}

/// Precomputed source/destination bounds for `slice_model1_global_window`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalSliceBounds {
    pub src_lo: usize,
    pub dst_lo: usize,
    pub copy_len: usize,
    pub d_g: usize,
}

/// Compute global token slice bounds for `slice_model1_global_window`.
pub fn model1_global_slice_bounds(
    total_g: usize,
    cols_g: usize,
    local_start_frame: isize,
    window_frames: usize,
    global_tokens: usize,
    global_stride: usize,
) -> ScoreResult<GlobalSliceBounds> {
    if global_stride == 0 {
        return Err(ScoreError::InvalidArgument(
            "slice_model1_global_window global_stride must be >= 1".to_string(),
        ));
    }
    let snapped_start = local_start_frame - local_start_frame.rem_euclid(M1_STRIDE as isize);
    let center_g = (snapped_start + (window_frames / 2) as isize).div_euclid(global_stride as isize);
    let g_start = center_g - (global_tokens / 2) as isize;
    let g_end = g_start + (global_tokens as isize);

    let (eff_total, d_g) = if total_g > 0 && cols_g > 0 {
        (total_g, cols_g)
    } else {
        (0, M1_GLOBAL_DIM)
    };
    let src_lo_i = g_start.max(0);
    let src_hi_i = (eff_total as isize).min(g_end);
    let copy_len = (src_hi_i - src_lo_i).max(0) as usize;
    Ok(GlobalSliceBounds {
        src_lo: src_lo_i as usize,
        dst_lo: (src_lo_i - g_start) as usize,
        copy_len,
        d_g,
    })
}

/// Pool full-piece 50 Hz Model 1 frames `[T, D]` into coarse `0.64 s` (`1.56 Hz`) tokens `[T_g, 64]`.
pub fn extract_global_context_frames(x_full: &MatrixF32, stride: usize) -> ScoreResult<MatrixF32> {
    if stride == 0 {
        return Err(ScoreError::InvalidArgument(
            "extract_global_context_frames stride must be >= 1".to_string(),
        ));
    }
    let n_f = x_full.rows;
    if n_f == 0 {
        return Ok(MatrixF32::zeros(0, M1_GLOBAL_DIM));
    }
    let d_in = x_full.cols;
    if d_in < 190 {
        return Err(ScoreError::InvalidArgument(format!(
            "extract_global_context_frames requires x_full.cols >= 190, got {d_in}"
        )));
    }

    let n_g = n_f.div_ceil(stride);
    let mut g = MatrixF32::zeros(n_g, M1_GLOBAL_DIM);

    // Precompute key pitch class lookup for the 88 piano keys (A0 = MIDI 21)
    let mut key_pc = [0usize; 88];
    for (k, slot) in key_pc.iter_mut().enumerate() {
        *slot = (k + 21) % 12;
    }

    for gi in 0..n_g {
        let f_lo = gi * stride;
        let f_hi = ((gi + 1) * stride).min(n_f);
        let v_cnt = (f_hi - f_lo) as f32;

        let mut on_pc_max = [f32::NEG_INFINITY; 12];
        let mut ac_pc_sum = [0.0_f32; 12];
        let mut reg_sum = [0.0_f32; 4];
        let mut reg_max = [f32::NEG_INFINITY; 4];

        let mut ped_val_sum = 0.0_f32;
        let mut ped_on_max = f32::NEG_INFINITY;
        let mut ped_rel_max = f32::NEG_INFINITY;
        let mut max_vel_max = f32::NEG_INFINITY;
        let mut pit_span_max = f32::NEG_INFINITY;

        let mut bass_root_max = f32::NEG_INFINITY;
        let mut ch_beat_max = f32::NEG_INFINITY;
        let mut ch_bar_max = f32::NEG_INFINITY;
        let mut reg_nov_max = f32::NEG_INFINITY;
        let mut agogic_max = f32::NEG_INFINITY;
        let mut max_dur_max = f32::NEG_INFINITY;
        let mut ioi_ratio_max = f32::NEG_INFINITY;
        let mut bass_prev_sum = 0.0_f32;
        let mut loc_rate_sum = 0.0_f32;
        let mut bt_sal_sum = 0.0_f32;

        let mut subh_sum = [0.0_f32; 6];
        let mut pk_val_sum = 0.0_f32;
        let mut pk_bin_sum = 0.0_f32;
        let mut reg_sep_sum = [0.0_f32; 6];
        let mut chroma_ss_sum = [0.0_f32; 3];

        for f in f_lo..f_hi {
            let row = x_full.row(f);

            let mut frame_on_pc = [f32::NEG_INFINITY; 12];
            let mut frame_ac_pc = [f32::NEG_INFINITY; 12];
            for k in 0..88 {
                let pc = key_pc[k];
                let ov = row[k];
                if ov > frame_on_pc[pc] {
                    frame_on_pc[pc] = ov;
                }
                let av = row[88 + k];
                if av > frame_ac_pc[pc] {
                    frame_ac_pc[pc] = av;
                }
            }
            for pc in 0..12 {
                if frame_on_pc[pc] > on_pc_max[pc] {
                    on_pc_max[pc] = frame_on_pc[pc];
                }
                ac_pc_sum[pc] += frame_ac_pc[pc];
            }

            for r in 0..4 {
                let rv = row[182 + r];
                reg_sum[r] += rv;
                if rv > reg_max[r] {
                    reg_max[r] = rv;
                }
            }

            ped_val_sum += row[177];
            ped_on_max = ped_on_max.max(row[180]);
            ped_rel_max = ped_rel_max.max(row[181]);
            max_vel_max = max_vel_max.max(row[189]);
            pit_span_max = pit_span_max.max(row[188]);

            if d_in >= 208 {
                bass_root_max = bass_root_max.max(row[198]);
                ch_beat_max = ch_beat_max.max(row[199]);
                ch_bar_max = ch_bar_max.max(row[200]);
                reg_nov_max = reg_nov_max.max(row[201]);
                agogic_max = agogic_max.max(row[205]);
                max_dur_max = max_dur_max.max(row[195]);
                ioi_ratio_max = ioi_ratio_max.max(row[194]);
                bass_prev_sum += row[196];
                loc_rate_sum += row[203];
                bt_sal_sum += row[204];
            }

            if d_in >= 263 {
                for j in 0..6 {
                    subh_sum[j] += row[257 + j];
                }
                let mut best_k = 0usize;
                let mut best_v = row[208].max(0.0_f32);
                for k in 1..NUM_IBI_BINS {
                    let v = row[208 + k].max(0.0_f32);
                    if v > best_v {
                        best_v = v;
                        best_k = k;
                    }
                }
                pk_val_sum += best_v;
                pk_bin_sum += (best_k as f32) / ((NUM_IBI_BINS - 1) as f32);
            }

            if d_in >= 269 {
                for j in 0..6 {
                    reg_sep_sum[j] += row[263 + j];
                }
            }

            if d_in >= 272 {
                for j in 0..3 {
                    chroma_ss_sum[j] += row[269 + j];
                }
            }
        }

        let out_row = g.row_mut(gi);
        for pc in 0..12 {
            out_row[pc] = on_pc_max[pc];
            out_row[12 + pc] = ac_pc_sum[pc] / v_cnt;
        }
        for r in 0..4 {
            out_row[24 + r] = reg_sum[r] / v_cnt;
            out_row[28 + r] = reg_max[r];
        }
        out_row[32] = ped_val_sum / v_cnt;
        out_row[33] = ped_on_max;
        out_row[34] = ped_rel_max;
        out_row[35] = max_vel_max;
        out_row[36] = pit_span_max;

        if d_in >= 208 {
            out_row[37] = bass_root_max;
            out_row[38] = ch_beat_max;
            out_row[39] = ch_bar_max;
            out_row[40] = reg_nov_max;
            out_row[41] = agogic_max;
            out_row[42] = max_dur_max;
            out_row[43] = ioi_ratio_max;
            out_row[44] = bass_prev_sum / v_cnt;
            out_row[45] = loc_rate_sum / v_cnt;
            out_row[63] = bt_sal_sum / v_cnt;
        }

        if d_in >= 263 {
            for j in 0..6 {
                out_row[46 + j] = subh_sum[j] / v_cnt;
            }
            out_row[61] = pk_val_sum / v_cnt;
            out_row[62] = pk_bin_sum / v_cnt;
        }

        if d_in >= 269 {
            for j in 0..6 {
                out_row[52 + j] = reg_sep_sum[j] / v_cnt;
            }
        }

        if d_in >= 272 {
            for j in 0..3 {
                out_row[58 + j] = chroma_ss_sum[j] / v_cnt;
            }
        }
    }

    g.normalize_neg_zero();
    Ok(g)
}

/// Pool `[T, 290]` frames into `[T_g, 70]` by appending stride-pooled `slow_comb_6` (cols `284..290`).
/// Matches `p7_s4_w6_2_m1_v13.pool_slow_comb_global_70`.
pub fn extract_global_context_frames_70(
    x_full_290: &MatrixF32,
    stride: usize,
) -> ScoreResult<MatrixF32> {
    if stride == 0 {
        return Err(ScoreError::InvalidArgument(
            "extract_global_context_frames_70 stride must be >= 1".to_string(),
        ));
    }
    let n_f = x_full_290.rows;
    if n_f == 0 {
        return Ok(MatrixF32::zeros(0, M1_GLOBAL_DIM_V13));
    }
    if x_full_290.cols != M1_INPUT_DIM_V13 {
        return Err(ScoreError::InvalidArgument(format!(
            "extract_global_context_frames_70 requires x_full.cols == {M1_INPUT_DIM_V13}, got {}",
            x_full_290.cols
        )));
    }
    let g64 = extract_global_context_frames(x_full_290, stride)?;
    let n_g = g64.rows;
    let mut g70 = MatrixF32::zeros(n_g, M1_GLOBAL_DIM_V13);
    for gi in 0..n_g {
        let f_lo = gi * stride;
        let f_hi = ((gi + 1) * stride).min(n_f);
        let dst = g70.row_mut(gi);
        dst[..M1_GLOBAL_DIM].copy_from_slice(g64.row(gi));
        if f_hi > f_lo {
            let cnt = (f_hi - f_lo) as f32;
            let mut sums = [0.0_f32; M1_SLOW_COMB_LAGS];
            for f in f_lo..f_hi {
                let row = x_full_290.row(f);
                for k in 0..M1_SLOW_COMB_LAGS {
                    sums[k] += row[M1_INPUT_DIM_V7 + k];
                }
            }
            for k in 0..M1_SLOW_COMB_LAGS {
                dst[M1_GLOBAL_DIM + k] = sums[k] / cnt;
            }
        }
    }
    g70.normalize_neg_zero();
    Ok(g70)
}

/// Slice a fixed-shape `[global_tokens, d_g]` global context window centered on `local_start_frame`.
pub fn slice_model1_global_window(
    g_full: Option<&MatrixF32>,
    local_start_frame: isize,
    window_frames: usize,
    global_tokens: usize,
    global_stride: usize,
) -> ScoreResult<GlobalContextWindow> {
    let (total_g, cols_g) = match g_full {
        Some(gf) => (gf.rows, gf.cols),
        None => (0, 0),
    };
    let b = model1_global_slice_bounds(
        total_g,
        cols_g,
        local_start_frame,
        window_frames,
        global_tokens,
        global_stride,
    )?;

    let mut xg = MatrixF32::zeros(global_tokens, b.d_g);
    let mut gm = vec![0.0_f32; global_tokens];

    if b.copy_len > 0 {
        let gf = g_full.unwrap();
        for i in 0..b.copy_len {
            xg.row_mut(b.dst_lo + i)
                .copy_from_slice(gf.row(b.src_lo + i));
        }
        gm[b.dst_lo..b.dst_lo + b.copy_len].fill(1.0);
    }

    Ok(GlobalContextWindow {
        x_global: xg,
        global_mask: gm,
    })
}

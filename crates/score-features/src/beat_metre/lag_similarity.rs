//! Bidirectional multi-lag cosine similarity over row vectors.

use score_domain::{ScoreError, ScoreResult};

use crate::m1::frames::normalize_zero_f32;
use crate::MatrixF32;

/// Compute bidirectional cosine similarity `[rows, lags.len()]` for row-major vectors `vecs[rows, cols]`.
pub fn bidirectional_lag_cosine(
    vecs: &[f64],
    rows: usize,
    cols: usize,
    lags: &[usize],
) -> ScoreResult<MatrixF32> {
    if vecs.len() != rows * cols {
        return Err(ScoreError::InvalidArgument(format!(
            "bidirectional_lag_cosine input length {} does not match shape ({rows}, {cols})",
            vecs.len()
        )));
    }
    let n_lags = lags.len();
    let mut out = MatrixF32::zeros(rows, n_lags);
    if rows < 2 || cols == 0 || n_lags == 0 {
        return Ok(out);
    }

    let mut unit = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let src = &vecs[r * cols..(r + 1) * cols];
        let norm_sq: f64 = src.iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-4 {
            let inv = 1.0 / norm.max(1e-4);
            let dst = &mut unit[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c] = src[c] * inv;
            }
        }
    }

    let mut sim_sum = vec![0.0_f64; rows];
    let mut sim_cnt = vec![0.0_f64; rows];
    for (col_idx, &lag) in lags.iter().enumerate() {
        if lag == 0 || lag >= rows {
            continue;
        }
        sim_sum.fill(0.0);
        sim_cnt.fill(0.0);
        for i in 0..(rows - lag) {
            let a = &unit[i * cols..(i + 1) * cols];
            let b = &unit[(i + lag) * cols..(i + lag + 1) * cols];
            let mut dot = 0.0_f64;
            for c in 0..cols {
                dot += a[c] * b[c];
            }
            sim_sum[i + lag] += dot;
            sim_cnt[i + lag] += 1.0;
            sim_sum[i] += dot;
            sim_cnt[i] += 1.0;
        }
        for r in 0..rows {
            if sim_cnt[r] > 0.0 {
                let v = (sim_sum[r] / sim_cnt[r].max(1.0)) as f32;
                out.set(r, col_idx, normalize_zero_f32(v));
            }
        }
    }

    Ok(out)
}

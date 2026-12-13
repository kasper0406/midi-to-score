//! Shared numerical and softmax helpers for Model 2 structured decoding.

use score_domain::error::{ScoreError, ScoreResult};

/// Compute exact float64 log-softmax over one slice (`max`-shifted, sum floored at `1e-30`).
pub(crate) fn log_softmax_slice(logits: &[f64], out: &mut [f64]) {
    debug_assert_eq!(logits.len(), out.len());
    if logits.is_empty() {
        return;
    }
    let mut m = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_nan() {
            m = f64::NAN;
            break;
        }
        if v > m {
            m = v;
        }
    }
    let mut sum_e = 0.0_f64;
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        let e = (v - m).exp();
        *dst = e;
        sum_e += e;
    }
    let log_z = sum_e.max(1e-30).ln();
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        *dst = (v - m) - log_z;
    }
}

/// Compute row-wise log-softmax over a flat `[rows, cols]` row-major buffer.
pub(crate) fn log_softmax_rows(logits: &[f64], rows: usize, cols: usize) -> ScoreResult<Vec<f64>> {
    if cols == 0 {
        return Err(ScoreError::InvalidArgument(
            "log_softmax_rows requires cols >= 1".to_string(),
        ));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        ScoreError::InvalidArgument("log_softmax_rows dimensions overflow".to_string())
    })?;
    if logits.len() != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "logits length ({}) != expected {rows}x{cols} ({expected})",
            logits.len()
        )));
    }
    let mut out = vec![0.0_f64; expected];
    for r in 0..rows {
        let lo = r * cols;
        log_softmax_slice(&logits[lo..lo + cols], &mut out[lo..lo + cols]);
    }
    Ok(out)
}

/// Compute softmax over one slice via `exp(log_softmax)`.
pub(crate) fn softmax_slice(logits: &[f64], out: &mut [f64]) {
    log_softmax_slice(logits, out);
    for v in out.iter_mut() {
        *v = v.exp();
    }
}

/// Bounded row-wise softmax over entries `> -1e8`, returning 0.0 on grace or empty rows.
pub fn softmax_masked_rows(
    scores: &[f64],
    rows: usize,
    cols: usize,
    grace_mask: &[bool],
) -> ScoreResult<Vec<f64>> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        ScoreError::InvalidArgument("softmax_masked_rows dimensions overflow".to_string())
    })?;
    if scores.len() != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "scores length ({}) != expected {rows}x{cols} ({expected})",
            scores.len()
        )));
    }
    if grace_mask.len() != rows {
        return Err(ScoreError::InvalidArgument(format!(
            "grace_mask length ({}) != rows ({rows})",
            grace_mask.len()
        )));
    }
    let mut out = vec![0.0_f64; expected];
    if rows == 0 || cols == 0 {
        return Ok(out);
    }
    for r in 0..rows {
        if grace_mask[r] {
            continue;
        }
        let lo = r * cols;
        let row = &scores[lo..lo + cols];
        let mut rmax = -1e9_f64;
        let mut any_valid = false;
        for &v in row {
            if v > -1e8 {
                if !any_valid || v > rmax {
                    rmax = v;
                }
                any_valid = true;
            }
        }
        if !any_valid {
            continue;
        }
        let mut rsum = 0.0_f64;
        let out_row = &mut out[lo..lo + cols];
        for (dst, &v) in out_row.iter_mut().zip(row.iter()) {
            if v > -1e8 {
                let e = (v - rmax).clamp(-60.0, 0.0).exp();
                *dst = e;
                rsum += e;
            }
        }
        let denom = rsum.max(1e-12);
        for dst in out_row.iter_mut() {
            if *dst > 0.0 {
                *dst /= denom;
            }
        }
    }
    Ok(out)
}

/// Arithmetic mean via explicit left-to-right float64 accumulation (bit-exact with Python `_seq_mean_f64`).
#[inline]
pub fn seq_mean_f64(values: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for &v in values {
        acc += v;
    }
    acc / (values.len() as f64)
}

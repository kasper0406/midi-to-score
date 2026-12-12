use std::cmp::Ordering;

use crate::error::{ScoreError, ScoreResult};

/// Normalize `-0.0` to `+0.0` before `total_cmp` so NumPy `kind="stable"` ties agree.
#[inline]
pub fn cmp_f64_numpy(a: f64, b: f64) -> Ordering {
    let an = if a == 0.0 { 0.0 } else { a };
    let bn = if b == 0.0 { 0.0 } else { b };
    an.total_cmp(&bn)
}

/// Normalize `-0.0` to `+0.0`.
#[inline]
pub fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// IEEE-754 round-half-to-even matching `np.rint`.
#[inline]
pub fn round_ties_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// Round to 12 decimal places using round-half-to-even, matching Python `round(x, 12)`.
#[inline]
pub fn round_decimal_12(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    const SCALE: f64 = 1_000_000_000_000.0;
    let out = (x * SCALE).round_ties_even() / SCALE;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

/// Stable ascending argsort over `f64` treating `-0.0 == 0.0` cleanly.
pub fn argsort_stable_f64(values: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| cmp_f64_numpy(values[a], values[b]).then_with(|| a.cmp(&b)));
    idx
}

/// Stable descending argsort over `f64` (earliest index breaks ties, `-0.0 == 0.0`).
pub fn argsort_desc_stable_f64(values: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| cmp_f64_numpy(values[b], values[a]).then_with(|| a.cmp(&b)));
    idx
}

/// Stable ascending argsort over `i64`.
pub fn argsort_stable_i64(values: &[i64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[a].cmp(&values[b]).then_with(|| a.cmp(&b)));
    idx
}

/// Earliest maximum index matching `np.argmax`.
pub fn argmax_first_f64(values: &[f64]) -> Option<usize> {
    if values.is_empty() {
        return None;
    }
    let mut best_i = 0usize;
    let mut best_v = values[0];
    if best_v.is_nan() {
        return Some(0);
    }
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v.is_nan() {
            return Some(i);
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    Some(best_i)
}

/// Earliest minimum index matching `np.argmin`.
pub fn argmin_first_f64(values: &[f64]) -> Option<usize> {
    if values.is_empty() {
        return None;
    }
    let mut best_i = 0usize;
    let mut best_v = values[0];
    if best_v.is_nan() {
        return Some(0);
    }
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v.is_nan() {
            return Some(i);
        }
        if v < best_v {
            best_v = v;
            best_i = i;
        }
    }
    Some(best_i)
}

/// Binary search matching `np.searchsorted(arr, v, side="left")` (NaNs sort last).
#[inline]
pub fn searchsorted_left(arr: &[f64], val: f64) -> usize {
    arr.partition_point(|&x| !x.is_nan() && (val.is_nan() || x < val))
}

/// Binary search matching `np.searchsorted(arr, v, side="right")` (NaNs sort last).
#[inline]
pub fn searchsorted_right(arr: &[f64], val: f64) -> usize {
    arr.partition_point(|&x| val.is_nan() || (!x.is_nan() && x <= val))
}

/// Binary search matching `np.searchsorted(arr, v, side="right")` on sorted `i64`.
#[inline]
pub fn searchsorted_right_i64(arr: &[i64], val: i64) -> usize {
    arr.partition_point(|&x| x <= val)
}

/// Piecewise linear 1D interpolation matching `np.interp(queries, xp, fp)` edge/duplicate semantics.
pub fn np_interp(queries: &[f64], xp: &[f64], fp: &[f64]) -> ScoreResult<Vec<f64>> {
    if xp.is_empty() || xp.len() != fp.len() {
        return Err(ScoreError::InvalidArgument(
            "np_interp requires non-empty equal-length xp and fp".to_string(),
        ));
    }
    let n = xp.len();
    let mut out = Vec::with_capacity(queries.len());
    for &q in queries {
        if q.is_nan() {
            out.push(f64::NAN);
            continue;
        }
        if q < xp[0] {
            out.push(fp[0]);
            continue;
        }
        if q >= xp[n - 1] {
            out.push(fp[n - 1]);
            continue;
        }
        let j = searchsorted_right(xp, q);
        if j == 0 {
            out.push(fp[0]);
        } else if j >= n {
            out.push(fp[n - 1]);
        } else if q == xp[j - 1] {
            out.push(fp[j - 1]);
        } else {
            let denom = xp[j] - xp[j - 1];
            if denom == 0.0 {
                out.push(fp[j]);
            } else {
                let slope = (fp[j] - fp[j - 1]) / denom;
                let res = slope * (q - xp[j - 1]) + fp[j - 1];
                out.push(if res.is_nan() { slope * (q - xp[j]) + fp[j] } else { res });
            }
        }
    }
    Ok(out)
}

/// Exact `np.median` over finite slices (averages two middle elements for even length).
pub fn median_f64(values: &[f64]) -> ScoreResult<f64> {
    if values.is_empty() {
        return Err(ScoreError::InvalidArgument("median_f64 on empty slice".to_string()));
    }
    let mut s = values.to_vec();
    s.sort_by(|&a, &b| cmp_f64_numpy(a, b));
    let n = s.len();
    if n % 2 == 1 {
        Ok(s[n / 2])
    } else {
        Ok(0.5 * (s[n / 2 - 1] + s[n / 2]))
    }
}

/// Exact `np.percentile(values, pct, method="linear")`.
pub fn percentile_linear_f64(values: &[f64], pct: f64) -> ScoreResult<f64> {
    if values.is_empty() || !(0.0..=100.0).contains(&pct) {
        return Err(ScoreError::InvalidArgument(
            "percentile_linear_f64 requires non-empty input and pct in [0, 100]".to_string(),
        ));
    }
    let mut s = values.to_vec();
    s.sort_by(|&a, &b| cmp_f64_numpy(a, b));
    if s.len() == 1 {
        return Ok(s[0]);
    }
    let pos = (pct / 100.0) * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        Ok(s[lo])
    } else {
        let frac = pos - lo as f64;
        Ok(s[lo] + frac * (s[hi] - s[lo]))
    }
}

/// Exact `np.hanning(m)`.
pub fn hanning(m: usize) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let denom = (m - 1) as f64;
    (0..m)
        .map(|k| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (k as f64) / denom).cos())
        .collect()
}

/// Exact `scipy.ndimage.median_filter(x, size=size, mode="nearest")` (origin=0, rank = size / 2).
pub fn median_filter_nearest_1d(values: &[f64], size: usize) -> ScoreResult<Vec<f64>> {
    if size == 0 {
        return Err(ScoreError::InvalidArgument("median_filter size must be >= 1".to_string()));
    }
    let n = values.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if size == 1 {
        return Ok(values.to_vec());
    }
    let left_offset = (size / 2) as isize;
    let rank = size / 2;
    let mut win = Vec::with_capacity(size);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        win.clear();
        for k in 0..size {
            let raw_idx = (i as isize) - left_offset + (k as isize);
            let clamped = raw_idx.clamp(0, (n - 1) as isize) as usize;
            win.push(values[clamped]);
        }
        win.sort_by(|&a, &b| cmp_f64_numpy(a, b));
        out.push(win[rank]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_parity_against_numpy_scipy_edge_cases() {
        let rint_in = [-2.5f64, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.4999999, 3.5, 100.5];
        let rint_exp = [-2.0f64, -2.0, -0.0, -0.0, 0.0, 0.0, 2.0, 2.0, 3.0, 4.0, 100.0];
        for (&x, &e) in rint_in.iter().zip(rint_exp.iter()) {
            let y = round_ties_even(x);
            assert_eq!(y.to_bits(), e.to_bits(), "rint mismatch on {x}");
        }

        let argsort_in = [1.0, 0.0, -0.0, 1.0, 2.0, -1.0, 2.0];
        assert_eq!(argsort_stable_f64(&argsort_in), vec![5, 1, 2, 0, 3, 4, 6]);

        let xp = [0.1, 0.5, 1.0, 1.0, 2.0];
        let fp = [10.0, 20.0, 30.0, 40.0, 50.0];
        let queries = [-1.0, 0.1, 0.75, 1.0, 1.5, 3.0];
        let interp = np_interp(&queries, &xp, &fp).unwrap();
        assert_eq!(interp, vec![10.0, 10.0, 25.0, 40.0, 45.0, 50.0]);
        assert_eq!(
            queries.iter().map(|&q| searchsorted_left(&xp, q)).collect::<Vec<_>>(),
            vec![0, 0, 2, 2, 4, 5]
        );
        assert_eq!(
            queries.iter().map(|&q| searchsorted_right(&xp, q)).collect::<Vec<_>>(),
            vec![0, 1, 2, 4, 4, 5]
        );
        let xp_nan = [1.0, 2.0, f64::NAN];
        assert_eq!(searchsorted_left(&[1.0, 2.0], f64::NAN), 2);
        assert_eq!(searchsorted_right(&[1.0, 2.0], f64::NAN), 2);
        assert_eq!(searchsorted_left(&xp_nan, f64::NAN), 2);
        assert_eq!(searchsorted_right(&xp_nan, f64::NAN), 3);
        assert_eq!(searchsorted_left(&xp_nan, -f64::NAN), 2);
        assert_eq!(searchsorted_right(&xp_nan, -f64::NAN), 3);
        assert_eq!(searchsorted_right(&xp_nan, 2.0), 2);

        let mf_in = [1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 5.0];
        assert_eq!(median_f64(&mf_in[..7]).unwrap(), 4.0);
        assert_eq!(median_f64(&mf_in).unwrap(), 4.5);
        assert_eq!(percentile_linear_f64(&mf_in, 25.0).unwrap(), 2.75);
        assert_eq!(percentile_linear_f64(&mf_in, 75.0).unwrap(), 7.25);
        assert_eq!(
            median_filter_nearest_1d(&mf_in, 3).unwrap(),
            vec![1.0, 2.0, 8.0, 3.0, 7.0, 4.0, 5.0, 5.0]
        );
        assert_eq!(
            median_filter_nearest_1d(&mf_in, 4).unwrap(),
            vec![1.0, 2.0, 8.0, 8.0, 7.0, 7.0, 5.0, 5.0]
        );
        let h5 = hanning(5);
        for (a, b) in h5.iter().zip([0.0, 0.5, 1.0, 0.5, 0.0].iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        let h8 = hanning(8);
        assert!((h8[3] - 0.9504844339512095).abs() < 1e-12);
    }
}

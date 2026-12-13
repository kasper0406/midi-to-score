//! Voice predecessor pointer logit unpacking and edge-probability table construction.

use std::collections::HashMap;

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::vocabulary::{M2_VOICE_LOOKBACK, M2_WINDOW_NOTES};

use crate::math::log_softmax_rows;

/// Convert raw `(N, 34)` or `(N, W+2)` voice logits into `(lag_logp, lb, spec_logp)`.
pub fn unpack_voice_logits_to_lag_probs(
    voice_logits: &[f64],
    n: usize,
    dim: usize,
    full_window_pointer: Option<bool>,
    staff_ids: Option<&[i32]>,
) -> ScoreResult<(Vec<f32>, usize, Vec<f32>)> {
    if dim < 3 {
        return Err(ScoreError::InvalidArgument(format!(
            "voice_logits last dim must be >= 3, got {dim}"
        )));
    }
    let expected = n.checked_mul(dim).ok_or_else(|| {
        ScoreError::InvalidArgument("voice_logits dimensions overflow".to_string())
    })?;
    if voice_logits.len() != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "voice_logits length ({}) != expected {n}x{dim} ({expected})",
            voice_logits.len()
        )));
    }
    if let Some(st) = staff_ids {
        if st.len() < n {
            return Err(ScoreError::InvalidArgument(format!(
                "staff_ids length ({}) < n ({n})",
                st.len()
            )));
        }
    }

    let n_pred = dim - 2;
    let is_full = full_window_pointer.unwrap_or_else(|| {
        n_pred == M2_WINDOW_NOTES || (n_pred == n && n_pred != M2_VOICE_LOOKBACK)
    });

    if n == 0 {
        let lb = if is_full { 1 } else { n_pred };
        return Ok((Vec::new(), lb, Vec::new()));
    }

    let mut raw_v = voice_logits.to_vec();
    if let Some(st) = staff_ids {
        if is_full {
            let m_valid = n.min(n_pred);
            for i in 0..n {
                let row = &mut raw_v[i * dim..(i + 1) * dim];
                let st_i = st[i];
                for j in 0..m_valid {
                    if !(i > j && st_i == st[j]) {
                        row[j] = -1e9;
                    }
                }
                if n_pred > m_valid {
                    row[m_valid..n_pred].fill(-1e9);
                }
            }
        } else {
            let max_r = n_pred.min(n);
            for r in 1..=max_r {
                for i in 0..r {
                    raw_v[i * dim + (r - 1)] = -1e9;
                }
                for i in r..n {
                    if st[i] != st[i - r] {
                        raw_v[i * dim + (r - 1)] = -1e9;
                    }
                }
            }
            if n_pred > n {
                for i in 0..n {
                    raw_v[i * dim + n..i * dim + n_pred].fill(-1e9);
                }
            }
        }
    }

    let v_lp = log_softmax_rows(&raw_v, n, dim)?;
    let mut spec_logp = Vec::with_capacity(n * 2);
    for i in 0..n {
        let lo = i * dim + (dim - 2);
        spec_logp.push(v_lp[lo] as f32);
        spec_logp.push(v_lp[lo + 1] as f32);
    }

    if !is_full {
        let mut lag_logp = vec![-1e9_f32; n * n_pred];
        for i in 0..n {
            let src = &v_lp[i * dim..i * dim + n_pred];
            let dst = &mut lag_logp[i * n_pred..(i + 1) * n_pred];
            for d_idx in 0..n_pred {
                let d = d_idx + 1;
                if i >= d {
                    let same_st = staff_ids.is_none_or(|st| st[i] == st[i - d]);
                    if same_st {
                        dst[d_idx] = src[d_idx] as f32;
                    }
                }
            }
        }
        return Ok((lag_logp, n_pred, spec_logp));
    }

    let max_lb = if n > 1 { 1.max((n - 1).min(n_pred - 1)) } else { 1 };
    let mut lag_logp = vec![-1e9_f32; n * max_lb];
    if n > 1 {
        let m_valid = n.min(n_pred);
        for i in 1..m_valid {
            for j in 0..i {
                let d_idx = i - j - 1;
                if d_idx < max_lb {
                    let same_st = staff_ids.is_none_or(|st| st[i] == st[j]);
                    if same_st {
                        lag_logp[i * max_lb + d_idx] = v_lp[i * dim + j] as f32;
                    }
                }
            }
        }
    }
    Ok((lag_logp, max_lb, spec_logp))
}

/// Precomputed voice predecessor probability & special-token tables for beam search.
#[derive(Debug, Clone)]
pub struct VoiceEdgeTables {
    pub n: usize,
    pub lb: usize,
    pub vp_flat: Option<Vec<f32>>, // [n, lb] row-major (`-1.0` when invalid)
    pub edge_probs: Option<HashMap<(usize, usize), f64>>,
    pub nv_lps: Vec<f64>,
    pub cm_lps: Vec<f64>,
    pub cm_probs: Vec<f64>,
}

impl VoiceEdgeTables {
    /// Populate sparse `edge_probs` from `(gi, gj, edge_sum, edge_w)` pairs when no dense pointer table is set.
    pub fn populate_edge_probs(&mut self, pairs: &[(usize, usize, f64, f64)]) {
        if self.vp_flat.is_some() {
            return;
        }
        let mut map = HashMap::with_capacity(pairs.len());
        for &(gi, gj, es, ew) in pairs {
            if gi > gj && gi - gj <= self.lb && ew > 0.0 {
                let lp = es / ew;
                let v = if lp < 0.0 { lp.exp() } else { 1.0 };
                map.insert((gi, gj), v);
            }
        }
        self.edge_probs = Some(map);
    }

    /// Return `P(pred = gj | gi)` (symmetric in `gi, gj`), or `-1.0` if out-of-range / unmasked.
    #[inline]
    pub fn edge_prob(&self, gi: usize, gj: usize) -> f64 {
        if gi == gj {
            return -1.0;
        }
        let (hi, lo) = if gi > gj { (gi, gj) } else { (gj, gi) };
        let d = hi - lo;
        if d > self.lb {
            return -1.0;
        }
        if let Some(vp) = &self.vp_flat {
            return vp[hi * self.lb + (d - 1)] as f64;
        }
        if let Some(ep) = &self.edge_probs {
            return ep.get(&(hi, lo)).copied().unwrap_or(-1.0);
        }
        -1.0
    }
}

/// Prepare voice edge tables from `voice_logits`, `voice_lookback_logp` + `acc_v_spec`, or `edge_sum`/`edge_w`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_voice_edge_tables(
    n: usize,
    staves: &[i32],
    acc_v_spec: Option<&[f64]>,
    voice_lookback_logp: Option<(&[f32], usize)>,
    voice_logits: Option<(&[f64], usize)>,
    full_window_pointer: Option<bool>,
    edge_pairs: Option<&[(usize, usize, f64, f64)]>, // (gi, gj, edge_sum, edge_w)
) -> ScoreResult<VoiceEdgeTables> {
    if staves.len() < n {
        return Err(ScoreError::InvalidArgument(format!(
            "staves length ({}) < n ({n})",
            staves.len()
        )));
    }
    let mut lb = M2_VOICE_LOOKBACK;
    let mut owned_vlb: Option<(Vec<f32>, usize)> = None;
    let mut owned_spec: Option<Vec<f64>> = None;

    if voice_lookback_logp.is_none() {
        if let Some((logits, dim)) = voice_logits {
            let (vlb, vlb_dim, spec_f32) = unpack_voice_logits_to_lag_probs(
                logits,
                n,
                dim,
                full_window_pointer,
                Some(&staves[..n]),
            )?;
            owned_vlb = Some((vlb, vlb_dim));
            if acc_v_spec.is_none() {
                owned_spec = Some(spec_f32.into_iter().map(|v| v as f64).collect());
            }
        }
    }

    let vp_flat = if let Some((v_arr, v_lb)) = voice_lookback_logp {
        if v_arr.len() != n * v_lb {
            return Err(ScoreError::InvalidArgument(format!(
                "voice_lookback_logp length ({}) != {n}x{v_lb}",
                v_arr.len()
            )));
        }
        lb = v_lb;
        Some(
            v_arr
                .iter()
                .map(|&v| {
                    if v > -1e5_f32 {
                        v.min(0.0_f32).exp()
                    } else {
                        -1.0_f32
                    }
                })
                .collect(),
        )
    } else if let Some((v_arr, v_lb)) = owned_vlb {
        lb = v_lb;
        Some(
            v_arr
                .into_iter()
                .map(|v| {
                    if v > -1e5_f32 {
                        v.min(0.0_f32).exp()
                    } else {
                        -1.0_f32
                    }
                })
                .collect(),
        )
    } else {
        None
    };

    let spec_slice = acc_v_spec.or(owned_spec.as_deref());
    let (nv_lps, cm_lps, cm_probs) = if let Some(sp) = spec_slice {
        if sp.len() != n * 2 {
            return Err(ScoreError::InvalidArgument(format!(
                "acc_v_spec length ({}) != {} ({n}x2)",
                sp.len(),
                n * 2
            )));
        }
        let mut nv = Vec::with_capacity(n);
        let mut cm = Vec::with_capacity(n);
        let mut cmp = Vec::with_capacity(n);
        for i in 0..n {
            let n_v = sp[i * 2];
            let c_m = sp[i * 2 + 1];
            nv.push(n_v);
            cm.push(c_m);
            cmp.push(c_m.min(0.0).exp());
        }
        (nv, cm, cmp)
    } else {
        (
            vec![-2.0_f64; n],
            vec![-1.0_f64; n],
            vec![(-1.0_f64).exp(); n],
        )
    };

    let mut tables = VoiceEdgeTables {
        n,
        lb,
        vp_flat,
        edge_probs: None,
        nv_lps,
        cm_lps,
        cm_probs,
    };
    if let Some(pairs) = edge_pairs {
        tables.populate_edge_probs(pairs);
    }

    Ok(tables)
}

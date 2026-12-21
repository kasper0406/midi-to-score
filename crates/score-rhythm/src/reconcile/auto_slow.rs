//! Piece-level `ReconciliationContext` implementing `dp_rs_auto_slow` in `0.5x` virtual time.
//!
//! Matches `p7_s4_w6_2_m1_v13.run_dp_rs_half_rate_slow_55` exactly while keeping `UserOverrideLock`
//! timestamps consistent across unlocked tempo-ref, top-k candidates, opening-beat repair, and
//! post-BeatMetre comparable DP rescoring.

use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::locks::UserOverrideLock;
use score_domain::numeric::round_ties_even;
use score_domain::vocabulary::{
    ibi_bin_centers_55_f64, IBI_BASE_SEC, IBI_BINS_PER_OCTAVE, NUM_IBI_BINS, NUM_IBI_BINS_55,
    NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS,
};

use super::config::{EmissionsView, ReconcilerConfig};

/// Owned 49-bin emissions buffer in virtual (`0.5x`) time when auto-slow is triggered.
#[derive(Debug, Clone)]
pub struct VirtualEmissions {
    pub event_probs: Vec<f32>,
    pub ibi_probs: Vec<f32>,
    pub subframe: Vec<f32>,
    pub grouping_logits: Vec<f32>,
    pub written_ts_logits: Vec<f32>,
    pub ts_change_probs: Vec<f32>,
    pub phase_sc: Vec<f32>,
    pub subbeat_probs: Vec<f32>,
    pub n_frames: usize,
    pub n_tok: usize,
    pub n_wts_tok: usize,
    pub n_wts_classes: usize,
}

impl VirtualEmissions {
    pub fn as_view(&self) -> EmissionsView<'_, f32> {
        EmissionsView {
            event_probs: &self.event_probs,
            ibi_probs: &self.ibi_probs,
            subframe: &self.subframe,
            grouping_logits: &self.grouping_logits,
            written_ts_logits: &self.written_ts_logits,
            ts_change_probs: &self.ts_change_probs,
            phase_sc: Some(&self.phase_sc),
            subbeat_probs: Some(&self.subbeat_probs),
            n_frames: self.n_frames,
            n_tok: self.n_tok,
            n_wts_tok: self.n_wts_tok,
            n_wts_classes: self.n_wts_classes,
        }
    }
}

/// Shared reconciliation time frame selected ONCE per piece from post-blend 55-bin IBI.
#[derive(Debug, Clone)]
pub struct ReconciliationContext {
    pub time_scale: f64,
    pub origin_sec: f64,
    pub tail_prob_47_55: f64,
    pub triggered: bool,
    pub config: ReconcilerConfig,
    pub virtual_emissions: Option<VirtualEmissions>,
    pub virtual_notes: Option<Vec<NoteEvent>>,
    pub virtual_locks: Option<Vec<UserOverrideLock>>,
}

fn decimate_2x_mat(src: &[f32], cols: usize, target_len: usize, mode_max: bool) -> Vec<f32> {
    let n_t = target_len.max(1);
    if cols == 0 || src.is_empty() {
        return vec![0.0_f32; n_t * cols];
    }
    let src_rows = src.len() / cols;
    let mut out = vec![0.0_f32; n_t * cols];
    if src_rows >= 2 * n_t {
        for t in 0..n_t {
            let r0 = 2 * t * cols;
            let r1 = (2 * t + 1) * cols;
            let dst = t * cols;
            for c in 0..cols {
                out[dst + c] = if mode_max {
                    src[r0 + c].max(src[r1 + c])
                } else {
                    0.5 * (src[r0 + c] + src[r1 + c])
                };
            }
        }
    } else {
        let max_r = src_rows.saturating_sub(1);
        for t in 0..n_t {
            let ri = (t * 2).min(max_r);
            let rs = ri * cols;
            let dst = t * cols;
            out[dst..dst + cols].copy_from_slice(&src[rs..rs + cols]);
        }
    }
    out
}

/// Compute mean tail probability `mean(sum(ibi_probs_55[:, 47:55]))`.
pub fn compute_ibi_55_tail_prob(ibi_probs_55: &[f32], n_frames: usize) -> f64 {
    if n_frames == 0 || ibi_probs_55.len() < n_frames * NUM_IBI_BINS_55 {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for f in 0..n_frames {
        let base = f * NUM_IBI_BINS_55;
        let mut row_sum = 0.0_f64;
        let mut tail_sum = 0.0_f64;
        for k in 0..NUM_IBI_BINS_55 {
            let raw = ibi_probs_55[base + k] as f64;
            let v = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else if raw.is_infinite() && raw.is_sign_positive() {
                1.0
            } else {
                0.0
            };
            row_sum += v;
            if k >= 47 {
                tail_sum += v;
            }
        }
        if row_sum > 1e-12 {
            total += tail_sum / row_sum;
        } else {
            total += (8.0_f64) / (NUM_IBI_BINS_55 as f64);
        }
    }
    total / (n_frames as f64)
}

impl ReconciliationContext {
    /// Construct a `ReconciliationContext` for `1x` mode (legacy 49-bin or disabled auto-slow).
    pub fn identity(origin_sec: f64, config: ReconcilerConfig, tail_prob: f64) -> Self {
        Self {
            time_scale: 1.0,
            origin_sec,
            tail_prob_47_55: tail_prob,
            triggered: false,
            config,
            virtual_emissions: None,
            virtual_notes: None,
            virtual_locks: None,
        }
    }

    /// Construct a `ReconciliationContext` from post-blend 55-bin emissions.
    ///
    /// Mirrors `p7_s4_w6_2_m1_v13.run_dp_rs_half_rate_slow_55` when `tail_prob > thresh`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_emissions_55(
        event_probs: &[f32],
        ibi_probs_55: &[f32],
        phase_sc: &[f32],
        subframe: &[f32],
        subbeat_probs: &[f32],
        grouping_logits: &[f32],
        written_ts_logits: &[f32],
        ts_change_probs: &[f32],
        n_frames: usize,
        n_tok: usize,
        origin_sec: f64,
        notes: &[NoteEvent],
        locks: &[UserOverrideLock],
        base_config: ReconcilerConfig,
        auto_slow_thresh: f64,
    ) -> Self {
        let tail_prob = compute_ibi_55_tail_prob(ibi_probs_55, n_frames);
        let t_v = n_frames / 2;
        if !(tail_prob > auto_slow_thresh) || t_v < 10 {
            return Self::identity(origin_sec, base_config, tail_prob);
        }

        // Decimate event_probs by max over pairs (matching run_dp_rs_half_rate_slow_55)
        let mut ev_v = vec![0.0_f32; t_v * 3];
        for i in 0..t_v {
            let b0 = (2 * i) * 3;
            let b1 = (2 * i + 1) * 3;
            let p_ob = (event_probs[b0 + 1] as f64).max(event_probs[b1 + 1] as f64);
            let p_db = (event_probs[b0 + 2] as f64).max(event_probs[b1 + 2] as f64);
            let sum_bd = p_db + p_ob;
            let p_tot = sum_bd.min(1.0);
            let sc = if sum_bd > 1.0 {
                1.0 / sum_bd.max(1e-12)
            } else {
                1.0
            };
            ev_v[i * 3] = (1.0 - p_tot) as f32;
            ev_v[i * 3 + 1] = (p_ob * sc) as f32;
            ev_v[i * 3 + 2] = (p_db * sc) as f32;
        }

        // Normalize 55-bin IBI rows (floor 1e-6), pair-average, and shift k -> k - 12 into 49 bins
        let mut ibi_norm = vec![0.0_f64; n_frames * NUM_IBI_BINS_55];
        let mut log_sum = [0.0_f64; NUM_IBI_BINS_55];
        for f in 0..n_frames {
            let base = f * NUM_IBI_BINS_55;
            let mut s = 0.0_f64;
            for k in 0..NUM_IBI_BINS_55 {
                let raw = ibi_probs_55[base + k] as f64;
                let v = if raw.is_finite() {
                    raw.clamp(1e-6, 1.0)
                } else if raw.is_infinite() && raw.is_sign_positive() {
                    1.0
                } else {
                    1e-6
                };
                ibi_norm[base + k] = v;
                s += v;
            }
            let inv_s = 1.0 / s.max(1e-30);
            for k in 0..NUM_IBI_BINS_55 {
                let p = ibi_norm[base + k] * inv_s;
                ibi_norm[base + k] = p;
                log_sum[k] += p.clamp(1e-6, 1.0).ln();
            }
        }

        let mut ibi_v = vec![0.0_f32; t_v * NUM_IBI_BINS];
        for i in 0..t_v {
            let r0 = (2 * i) * NUM_IBI_BINS_55;
            let r1 = (2 * i + 1) * NUM_IBI_BINS_55;
            let mut row = [1e-6_f64; NUM_IBI_BINS];
            let mut head_sum = 0.0_f64;
            for k in 0..13 {
                head_sum += 0.5 * (ibi_norm[r0 + k] + ibi_norm[r1 + k]);
            }
            row[0] += head_sum;
            for k in 13..NUM_IBI_BINS_55 {
                row[k - 12] = 0.5 * (ibi_norm[r0 + k] + ibi_norm[r1 + k]);
            }
            let s: f64 = row.iter().sum();
            let inv_s = 1.0 / s.max(1e-30);
            let dst = i * NUM_IBI_BINS;
            for k in 0..NUM_IBI_BINS {
                ibi_v[dst + k] = (row[k] * inv_s) as f32;
            }
        }

        let mut ph_v = vec![0.0_f32; t_v * 2];
        let mut sf_v = vec![0.0_f32; t_v];
        let mut sb_v = vec![0.0_f32; t_v];
        for i in 0..t_v {
            if phase_sc.len() >= n_frames * 2 {
                ph_v[i * 2] = 0.5 * (phase_sc[4 * i] + phase_sc[4 * i + 2]);
                ph_v[i * 2 + 1] = 0.5 * (phase_sc[4 * i + 1] + phase_sc[4 * i + 3]);
            }
            if subframe.len() >= n_frames {
                sf_v[i] = 0.25 * (subframe[2 * i] + subframe[2 * i + 1]);
            }
            if subbeat_probs.len() >= n_frames {
                sb_v[i] = subbeat_probs[2 * i].max(subbeat_probs[2 * i + 1]);
            }
        }

        let n_tok_v = (t_v / 2).max(1);
        let grp_v = if grouping_logits.len() == n_tok * NUM_PULSE_GROUPINGS {
            decimate_2x_mat(grouping_logits, NUM_PULSE_GROUPINGS, n_tok_v, false)
        } else {
            vec![0.0_f32; n_tok_v * NUM_PULSE_GROUPINGS]
        };
        let wts_v = if written_ts_logits.len() == n_tok * NUM_WRITTEN_TS {
            decimate_2x_mat(written_ts_logits, NUM_WRITTEN_TS, n_tok_v, false)
        } else {
            vec![0.0_f32; n_tok_v * NUM_WRITTEN_TS]
        };
        let chg_v = if ts_change_probs.len() == n_tok {
            decimate_2x_mat(ts_change_probs, 1, n_tok_v, true)
        } else {
            vec![0.0_f32; n_tok_v]
        };

        let mut k_peak = 0usize;
        for k in 1..NUM_IBI_BINS_55 {
            if log_sum[k] > log_sum[k_peak] {
                k_peak = k;
            }
        }
        let centers_55 = ibi_bin_centers_55_f64();
        let t_ibi = centers_55[k_peak].clamp(2.20, 4.80);
        let b_c = round_ties_even(24.0 + IBI_BINS_PER_OCTAVE * ((t_ibi * 0.5) / IBI_BASE_SEC).log2())
            .clamp(0.0, (NUM_IBI_BINS - 1) as f64) as usize;
        let mut b_lo = b_c.saturating_sub(10);
        let mut b_hi = (b_c + 10).min(NUM_IBI_BINS - 1);
        if b_lo == b_hi {
            b_hi = (b_hi + 1).min(NUM_IBI_BINS - 1);
            b_lo = b_hi.saturating_sub(1);
        }

        let mut cfg_v = base_config;
        cfg_v.tempo_band_min_bin = b_lo;
        cfg_v.tempo_band_max_bin = b_hi;
        cfg_v.anchor_tempo = true;
        cfg_v.anchor_max_drift_bins = 4;
        cfg_v.anchor_barline_drift_bins = 6;

        let notes_v: Vec<NoteEvent> = notes
            .iter()
            .map(|n| {
                let on_v = (n.onset_sec - origin_sec) * 0.5 + origin_sec;
                let off_v = ((n.offset_sec - origin_sec) * 0.5 + origin_sec).max(on_v + 1e-3);
                NoteEvent {
                    onset_sec: on_v,
                    offset_sec: off_v,
                    pitch: n.pitch,
                    velocity: n.velocity,
                    note_id: n.note_id.clone(),
                }
            })
            .collect();

        // Scale lock timestamps into virtual time while keeping dimensionless values unchanged.
        let locks_v: Vec<UserOverrideLock> = locks
            .iter()
            .map(|lk| UserOverrideLock {
                kind: lk.kind,
                time_sec: (lk.time_sec - origin_sec) * 0.5 + origin_sec,
                end_time_sec: lk
                    .end_time_sec
                    .map(|e| (e - origin_sec) * 0.5 + origin_sec),
                value: lk.value.clone(),
            })
            .collect();

        Self {
            time_scale: 0.5,
            origin_sec,
            tail_prob_47_55: tail_prob,
            triggered: true,
            config: cfg_v,
            virtual_emissions: Some(VirtualEmissions {
                event_probs: ev_v,
                ibi_probs: ibi_v,
                subframe: sf_v,
                grouping_logits: grp_v,
                written_ts_logits: wts_v,
                ts_change_probs: chg_v,
                phase_sc: ph_v,
                subbeat_probs: sb_v,
                n_frames: t_v,
                n_tok: n_tok_v,
                n_wts_tok: n_tok_v,
                n_wts_classes: NUM_WRITTEN_TS,
            }),
            virtual_notes: Some(notes_v),
            virtual_locks: Some(locks_v),
        }
    }

    /// Map a beat grid decoded inside this context back to physical recording time.
    pub fn to_physical_grid(&self, grid: &BeatGridV2, orig_locks: &[UserOverrideLock]) -> BeatGridV2 {
        if !self.triggered {
            return grid.clone();
        }
        let inv = 1.0 / self.time_scale; // 2.0
        let mut out = grid.clone();
        for b in &mut out.beats_sec {
            *b = (*b - self.origin_sec) * inv + self.origin_sec;
        }
        out.tempo_bpm_median *= self.time_scale;
        out.locks = orig_locks.to_vec();
        out
    }

    /// Map a physical-time beat grid into this context's virtual (`0.5x`) time for comparable DP rescoring.
    pub fn to_virtual_grid(&self, grid: &BeatGridV2) -> BeatGridV2 {
        if !self.triggered {
            return grid.clone();
        }
        let mut out = grid.clone();
        for b in &mut out.beats_sec {
            *b = (*b - self.origin_sec) * self.time_scale + self.origin_sec;
        }
        out.tempo_bpm_median /= self.time_scale;
        if let Some(ref vl) = self.virtual_locks {
            out.locks = vl.clone();
        }
        out
    }

    /// Effective notes inside this context.
    pub fn effective_notes<'a>(&'a self, orig_notes: &'a [NoteEvent]) -> &'a [NoteEvent] {
        self.virtual_notes.as_deref().unwrap_or(orig_notes)
    }

    /// Effective user locks inside this context.
    pub fn effective_locks<'a>(&'a self, orig_locks: &'a [UserOverrideLock]) -> &'a [UserOverrideLock] {
        self.virtual_locks.as_deref().unwrap_or(orig_locks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::locks::{LockKind, LockValue};
    use score_domain::metre::MetreSegment;

    #[test]
    fn auto_slow_shifts_bin54_scales_locks_and_roundtrips_grid() {
        let n_f = 100usize;
        let mut ev = vec![0.0_f32; n_f * 3];
        let mut ibi55 = vec![0.0_f32; n_f * NUM_IBI_BINS_55];
        for f in 0..n_f {
            ev[f * 3] = 0.8;
            ev[f * 3 + 1] = 0.15;
            ev[f * 3 + 2] = 0.05;
            ibi55[f * NUM_IBI_BINS_55 + 54] = 0.90;
            ibi55[f * NUM_IBI_BINS_55 + 53] = 0.10;
        }
        let ph = vec![0.5_f32; n_f * 2];
        let sf = vec![0.2_f32; n_f];
        let sb = vec![0.3_f32; n_f];
        let n_tok = n_f / 2;
        let grp = vec![0.0_f32; n_tok * NUM_PULSE_GROUPINGS];
        let wts = vec![0.0_f32; n_tok * NUM_WRITTEN_TS];
        let chg = vec![0.1_f32; n_tok];
        let notes = vec![NoteEvent {
            onset_sec: 10.0,
            offset_sec: 14.0,
            pitch: 60,
            velocity: 80,
            note_id: "n0".into(),
        }];
        let locks = vec![
            UserOverrideLock {
                kind: LockKind::Downbeat,
                time_sec: 6.0,
                end_time_sec: None,
                value: LockValue::None,
            },
            UserOverrideLock {
                kind: LockKind::TempoScale,
                time_sec: 4.0,
                end_time_sec: Some(12.0),
                value: LockValue::Float(2.0),
            },
        ];
        let ctx = ReconciliationContext::from_emissions_55(
            &ev,
            &ibi55,
            &ph,
            &sf,
            &sb,
            &grp,
            &wts,
            &chg,
            n_f,
            n_tok,
            2.0,
            &notes,
            &locks,
            ReconcilerConfig::default(),
            0.40,
        );
        assert!(ctx.triggered);
        assert!(ctx.tail_prob_47_55 > 0.99);
        let ve = ctx.virtual_emissions.as_ref().unwrap();
        assert_eq!(ve.n_frames, 50);
        // Real bin 54 maps to virtual bin 42 with zero truncation!
        assert!(ve.ibi_probs[42] > 0.85);
        assert!(ve.ibi_probs[48] < 1e-4);
        // Lock timestamps scaled around origin=2.0, dimensionless float value preserved.
        let vl = ctx.virtual_locks.as_ref().unwrap();
        assert!((vl[0].time_sec - 4.0).abs() < 1e-9);
        assert!((vl[1].time_sec - 3.0).abs() < 1e-9);
        assert!((vl[1].end_time_sec.unwrap() - 7.0).abs() < 1e-9);
        assert_eq!(vl[1].value, LockValue::Float(2.0));

        let g_v = BeatGridV2::new(
            vec![2.0, 3.5, 5.0, 6.5],
            vec![0],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 1,
                pulse_grouping_id: 2,
                written_ts_id: 0,
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 0.0,
            }],
            0,
            40.0,
            vec![0.9; 4],
            vl.clone(),
            std::collections::BTreeMap::new(),
        );
        let g_p = ctx.to_physical_grid(&g_v, &locks);
        assert_eq!(g_p.beats_sec, vec![2.0, 5.0, 8.0, 11.0]);
        assert!((g_p.tempo_bpm_median - 20.0).abs() < 1e-9);
        assert_eq!(g_p.locks, locks);
        let g_v2 = ctx.to_virtual_grid(&g_p);
        assert_eq!(g_v2.beats_sec, g_v.beats_sec);
        assert!((g_v2.tempo_bpm_median - 40.0).abs() < 1e-9);

        // Non-triggered case
        let mut ibi_fast = vec![0.0_f32; n_f * NUM_IBI_BINS_55];
        for f in 0..n_f {
            ibi_fast[f * NUM_IBI_BINS_55 + 24] = 1.0;
        }
        let ctx_1x = ReconciliationContext::from_emissions_55(
            &ev,
            &ibi_fast,
            &ph,
            &sf,
            &sb,
            &grp,
            &wts,
            &chg,
            n_f,
            n_tok,
            0.0,
            &notes,
            &locks,
            ReconcilerConfig::default(),
            0.40,
        );
        assert!(!ctx_1x.triggered);
        assert_eq!(ctx_1x.time_scale, 1.0);
    }
}

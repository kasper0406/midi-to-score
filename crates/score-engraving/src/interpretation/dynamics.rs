//! Deterministic phrase-level dynamic markings and hairpin wedges for grand-staff piano scores.

use std::cmp::Reverse;

use score_domain::events::QuantizedNote;
use score_domain::numeric::{cmp_f64_numpy, median_f64, normalize_zero, percentile_linear_f64, round_ties_even};
use serde::{Deserialize, Serialize};

use super::{crosses_any_boundary, MeasureLayout, DIVISIONS_PER_QUARTER};

/// Ordered six-level dynamic vocabulary emitted by [`estimate_dynamics_and_wedges`].
pub const DYNAMIC_MARKINGS: [&str; 6] = ["pp", "p", "mp", "mf", "f", "ff"];

/// Absolute MIDI velocity anchors separating `pp | p | mp | mf | f | ff`.
const ABS_VEL_BOUNDS: [f64; 5] = [36.0, 50.0, 64.0, 78.0, 92.0];

/// Configuration controlling phrase-level dynamic Viterbi decoding.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DynamicsConfig {
    pub min_dwell_bars: usize,
    pub switch_cost: f64,
    pub subito_cost: f64,
}

impl Default for DynamicsConfig {
    fn default() -> Self {
        Self {
            min_dwell_bars: 2,
            switch_cost: 2.4,
            subito_cost: 2.8,
        }
    }
}

/// A point dynamic marking placed on the grand staff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicEvent {
    pub measure: i32,
    pub onset_div: i32,
    pub staff: i32,
    pub marking: String,
}

/// A crescendo or diminuendo hairpin span with closed endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WedgeEvent {
    pub start_measure: i32,
    pub start_div: i32,
    pub end_measure: i32,
    pub end_div: i32,
    pub kind: String, // "crescendo" | "diminuendo"
}

#[derive(Debug, Clone)]
struct PreparedNote {
    on_d: i32,
    end_d: i32,
    pitch: i32,
    vel: f64,
    staff: i32,
    voice: i32,
    note_id: String,
}

#[derive(Debug, Clone, Copy)]
struct OnsetSummary {
    on_d: i32,
    blend_vel: f64,
    mel_vel: f64,
    has_rh: bool,
}

#[derive(Debug, Clone, Copy)]
struct BeatSlot {
    measure: i32,
    g_start: i32,
    g_end: i32,
    vel: f64,
    mel_vel: f64,
    has_attack: bool,
    first_attack_rel: i32,
}

#[inline]
fn round_6(x: f64) -> f64 {
    normalize_zero(round_ties_even(x * 1_000_000.0) / 1_000_000.0)
}

#[inline]
fn round_9(x: f64) -> f64 {
    normalize_zero(round_ties_even(x * 1_000_000_000.0) / 1_000_000_000.0)
}

#[inline]
fn mean_slice(vals: &[f64]) -> f64 {
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

fn linear_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let mx = xs[..n].iter().sum::<f64>() / (n as f64);
    let my = ys[..n].iter().sum::<f64>() / (n as f64);
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let denom = (sxx * syy).sqrt();
    if denom <= 1e-9 {
        0.0
    } else {
        sxy / denom
    }
}

fn build_onset_summaries(notes: &[PreparedNote]) -> (Vec<OnsetSummary>, Vec<PreparedNote>) {
    let mut onset_summaries = Vec::new();
    let mut rh_notes_all = Vec::new();

    let mut start = 0usize;
    while start < notes.len() {
        let on_d = notes[start].on_d;
        let mut end = start + 1;
        while end < notes.len() && notes[end].on_d == on_d {
            end += 1;
        }
        let grp = &notes[start..end];
        let mut max_p_all = i32::MIN;
        let mut min_p_all = i32::MAX;
        let mut max_p_rh: Option<i32> = None;
        let mut has_lh = false;

        for n in grp {
            if n.pitch > max_p_all {
                max_p_all = n.pitch;
            }
            if n.pitch < min_p_all {
                min_p_all = n.pitch;
            }
            if n.staff == 1 {
                rh_notes_all.push(n.clone());
                max_p_rh = Some(max_p_rh.map_or(n.pitch, |mp| mp.max(n.pitch)));
            } else {
                has_lh = true;
            }
        }
        let has_rh = max_p_rh.is_some();

        let mut w_sum = 0.0;
        let mut wv_sum = 0.0;
        for n in grp {
            let mut w = if n.staff == 1 && n.voice == 1 {
                2.0
            } else if n.staff == 1 {
                1.1
            } else if n.staff == 2 && n.voice == 1 {
                if has_rh { 1.0 } else { 1.8 }
            } else {
                0.65
            };

            if n.pitch == max_p_all {
                w *= 2.0;
            } else if max_p_rh.is_some_and(|mp| n.staff == 1 && n.pitch == mp) {
                w *= 1.5;
            } else if n.pitch == min_p_all {
                w *= 1.1;
            } else {
                w *= 0.55;
            }

            w_sum += w;
            wv_sum += w * n.vel;
        }

        let weighted_vel = wv_sum / w_sum.max(1e-9);
        let mel_vel = if let Some(mp_rh) = max_p_rh {
            let mut rh_sum = 0.0;
            let mut rh_cnt = 0usize;
            for n in grp {
                if n.staff == 1 && n.pitch == mp_rh {
                    rh_sum += n.vel;
                    rh_cnt += 1;
                }
            }
            let rh_top_vel = rh_sum / (rh_cnt as f64);
            if has_lh {
                let mut max_p_lh = i32::MIN;
                for n in grp {
                    if n.staff == 2 && n.pitch > max_p_lh {
                        max_p_lh = n.pitch;
                    }
                }
                let mut lh_sum = 0.0;
                let mut lh_cnt = 0usize;
                for n in grp {
                    if n.staff == 2 && n.pitch == max_p_lh {
                        lh_sum += n.vel;
                        lh_cnt += 1;
                    }
                }
                let lh_top_vel = lh_sum / (lh_cnt as f64);
                rh_top_vel.max(0.90 * lh_top_vel)
            } else {
                rh_top_vel
            }
        } else {
            let mut lh_sum = 0.0;
            let mut lh_cnt = 0usize;
            for n in grp {
                if n.staff == 2 && n.pitch == max_p_all {
                    lh_sum += n.vel;
                    lh_cnt += 1;
                }
            }
            lh_sum / (lh_cnt as f64)
        };

        let blend_vel = normalize_zero(0.68 * mel_vel + 0.32 * weighted_vel);
        onset_summaries.push(OnsetSummary {
            on_d,
            blend_vel,
            mel_vel,
            has_rh,
        });
        start = end;
    }

    (onset_summaries, rh_notes_all)
}

struct LoudnessExtraction {
    beats: Vec<BeatSlot>,
    bar_vel: Vec<f64>,
    bar_has_attack: Vec<bool>,
    bar_first_attack_rel: Vec<i32>,
    onset_summaries: Vec<OnsetSummary>,
}

fn extract_beat_and_bar_loudness(
    notes: &[PreparedNote],
    layout: &MeasureLayout,
) -> LoudnessExtraction {
    let (onset_summaries, rh_notes) = build_onset_summaries(notes);
    let mut rh_notes_sorted = rh_notes;
    rh_notes_sorted.sort_by(|a, b| {
        a.on_d
            .cmp(&b.on_d)
            .then_with(|| Reverse(a.pitch).cmp(&Reverse(b.pitch)))
            .then_with(|| a.voice.cmp(&b.voice))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });

    let n_measures = if layout.last_measure >= layout.first_measure {
        (layout.last_measure - layout.first_measure + 1) as usize
    } else {
        0
    };
    let mut beats = Vec::new();
    let mut bar_vel = vec![0.0; n_measures];
    let mut bar_has_attack = vec![false; n_measures];
    let mut bar_first_attack_rel = vec![0i32; n_measures];

    let mut rh_idx_start = 0usize;
    let mut active_rh: Vec<PreparedNote> = Vec::new();

    for m_idx in 0..n_measures {
        let m = layout.first_measure + (m_idx as i32);
        let m_start = layout.starts[m_idx];
        let m_end = layout.ends[m_idx];
        let m_len = m_end - m_start;
        let b_divs = layout.beat_divs[m_idx].max(1);
        if m_len <= 0 {
            continue;
        }

        let mut span_bounds = Vec::new();
        let mut pos = m_start;
        while pos < m_end {
            let mut nxt = m_end.min(pos + b_divs);
            if m_end - nxt < (b_divs / 2) && nxt < m_end {
                nxt = m_end;
            }
            span_bounds.push((pos, nxt));
            pos = nxt;
        }

        let mut m_beat_vels_rh = Vec::new();
        let mut m_beat_vels_all = Vec::new();
        let mut m_mel_onsets = Vec::new();
        let mut m_first_rel: Option<i32> = None;

        for (b_start, b_end) in span_bounds {
            while rh_idx_start < rh_notes_sorted.len() && rh_notes_sorted[rh_idx_start].on_d < b_start {
                if rh_notes_sorted[rh_idx_start].end_d > b_start {
                    active_rh.push(rh_notes_sorted[rh_idx_start].clone());
                }
                rh_idx_start += 1;
            }
            active_rh.retain(|n| n.end_d > b_start);

            let i0 = onset_summaries.partition_point(|rec| rec.on_d < b_start);
            let i1 = onset_summaries.partition_point(|rec| rec.on_d < b_end);
            let beat_onsets = &onset_summaries[i0..i1];

            if beat_onsets.is_empty() {
                beats.push(BeatSlot {
                    measure: m,
                    g_start: b_start,
                    g_end: b_end,
                    vel: 0.0,
                    mel_vel: 0.0,
                    has_attack: false,
                    first_attack_rel: b_start - m_start,
                });
                continue;
            }

            if m_first_rel.is_none() {
                m_first_rel = Some(beat_onsets[0].on_d - m_start);
            }

            let mut rh_cnt = 0usize;
            let mut rh_blend_sum = 0.0;
            let mut rh_mel_sum = 0.0;
            let mut all_blend_sum = 0.0;
            for rec in beat_onsets {
                all_blend_sum += rec.blend_vel;
                if rec.has_rh {
                    rh_cnt += 1;
                    rh_blend_sum += rec.blend_vel;
                    rh_mel_sum += rec.mel_vel;
                    m_mel_onsets.push(rec.mel_vel);
                }
            }
            let all_mean = all_blend_sum / (beat_onsets.len() as f64);

            let (b_vel, b_mel_vel) = if rh_cnt > 0 {
                let rh_mean = rh_blend_sum / (rh_cnt as f64);
                let rh_mel_mean = normalize_zero(rh_mel_sum / (rh_cnt as f64));
                let bv = normalize_zero(0.72 * rh_mean + 0.28 * all_mean);
                m_beat_vels_rh.push(bv);
                (bv, rh_mel_mean)
            } else {
                let b_mid = (b_start + b_end).div_euclid(2);
                let mut best_held: Option<&PreparedNote> = None;
                for n in &active_rh {
                    if n.end_d > b_mid {
                        let take = match best_held {
                            None => true,
                            Some(cur) => {
                                n.pitch > cur.pitch
                                    || (n.pitch == cur.pitch
                                        && cmp_f64_numpy(n.vel, cur.vel).is_gt())
                            }
                        };
                        if take {
                            best_held = Some(n);
                        }
                    }
                }
                if let Some(top_held) = best_held {
                    let bv = normalize_zero(0.55 * top_held.vel + 0.45 * all_mean);
                    (bv, normalize_zero(top_held.vel))
                } else {
                    let bv = normalize_zero(all_mean);
                    (bv, bv)
                }
            };

            m_beat_vels_all.push(b_vel);
            beats.push(BeatSlot {
                measure: m,
                g_start: b_start,
                g_end: b_end,
                vel: b_vel,
                mel_vel: b_mel_vel,
                has_attack: true,
                first_attack_rel: beat_onsets[0].on_d - m_start,
            });
        }

        if !m_beat_vels_all.is_empty() {
            bar_has_attack[m_idx] = true;
            bar_first_attack_rel[m_idx] = m_first_rel.unwrap_or(0);
            let mean_all_b = mean_slice(&m_beat_vels_all);
            if !m_mel_onsets.is_empty() && !m_beat_vels_rh.is_empty() {
                let mean_rh_mel = mean_slice(&m_mel_onsets);
                let mean_rh_b = mean_slice(&m_beat_vels_rh);
                bar_vel[m_idx] =
                    normalize_zero(0.55 * mean_rh_mel + 0.30 * mean_rh_b + 0.15 * mean_all_b);
            } else {
                bar_vel[m_idx] = normalize_zero(mean_all_b);
            }
        }
    }

    LoudnessExtraction {
        beats,
        bar_vel,
        bar_has_attack,
        bar_first_attack_rel,
        onset_summaries,
    }
}

fn calibrate_dynamic_thresholds(sounding_vels: &[f64]) -> ([f64; 5], [f64; 6], f64) {
    let mut bounds = ABS_VEL_BOUNDS;
    if sounding_vels.len() >= 4 {
        let pcts = [10.0, 28.0, 50.0, 72.0, 90.0];
        let mut qs = [0.0; 5];
        for (i, &p) in pcts.iter().enumerate() {
            qs[i] = percentile_linear_f64(sounding_vels, p).unwrap_or(ABS_VEL_BOUNDS[i]);
        }
        let spread = qs[4] - qs[0];
        let w_rel = 0.35 * ((spread - 6.0) / 16.0).clamp(0.0, 1.0);
        for i in 0..5 {
            let shift = (w_rel * (qs[i] - ABS_VEL_BOUNDS[i])).clamp(-5.0, 5.0);
            bounds[i] = ABS_VEL_BOUNDS[i] + shift;
        }
    }

    for idx in 1..5 {
        if bounds[idx] < bounds[idx - 1] + 5.0 {
            bounds[idx] = bounds[idx - 1] + 5.0;
        }
    }

    let centers = [
        bounds[0] - 0.5 * (bounds[1] - bounds[0]),
        0.5 * (bounds[0] + bounds[1]),
        0.5 * (bounds[1] + bounds[2]),
        0.5 * (bounds[2] + bounds[3]),
        0.5 * (bounds[3] + bounds[4]),
        bounds[4] + 0.5 * (bounds[4] - bounds[3]),
    ];
    let mean_diff = 0.25
        * ((bounds[1] - bounds[0])
            + (bounds[2] - bounds[1])
            + (bounds[3] - bounds[2])
            + (bounds[4] - bounds[3]));
    let sigma = mean_diff.max(10.0);
    (bounds, centers, sigma)
}

fn viterbi_dynamic_levels(
    sounding_measures: &[i32],
    bar_vel: &[f64],
    layout: &MeasureLayout,
    centers: &[f64; 6],
    sigma: f64,
    config: &DynamicsConfig,
) -> Vec<usize> {
    let n_s = sounding_measures.len();
    if n_s == 0 {
        return Vec::new();
    }
    let n_lvl = DYNAMIC_MARKINGS.len();
    let dwell_cap = config.min_dwell_bars.max(1);

    let nom_len_1 = if layout.measure_index(1).is_some() {
        layout.length(1)
    } else {
        layout.length(sounding_measures[0])
    }
    .max(1);

    let sat_cap = 2.1_f64.min(0.80 * config.switch_cost.min(config.subito_cost));

    let emit_cost = |vel: f64, lvl: usize, weight: f64| -> f64 {
        let center = centers[lvl];
        if lvl == 0 && vel <= center {
            return 0.0;
        }
        if lvl == n_lvl - 1 && vel >= center {
            return 0.0;
        }
        let abs_z = (vel - center).abs() / sigma;
        weight * ((abs_z * abs_z).min(sat_cap) + 0.015 * abs_z.min(12.0))
    };

    let stride_t = n_lvl * dwell_cap;
    let mut dp = vec![1e18_f64; n_s * stride_t];
    let mut back_d = vec![-1_i32; n_s * stride_t];
    let mut back_k = vec![-1_i32; n_s * stride_t];

    let idx_fn = |t: usize, d: usize, k: usize| -> usize { t * stride_t + d * dwell_cap + k };

    let m0 = sounding_measures[0];
    let w0 = if m0 == 0 {
        (layout.length(m0) as f64 / nom_len_1 as f64).min(1.0)
    } else {
        1.0
    };
    let v0 = bar_vel[(m0 - layout.first_measure) as usize];
    for d in 0..n_lvl {
        dp[idx_fn(0, d, 0)] = emit_cost(v0, d, w0);
    }

    let eps = 1e-11;
    for t in 1..n_s {
        let mt = sounding_measures[t];
        let wt = if mt == 0 {
            (layout.length(mt) as f64 / nom_len_1 as f64).min(1.0)
        } else {
            1.0
        };
        let vt = bar_vel[(mt - layout.first_measure) as usize];
        let mut em = [0.0; 6];
        for d in 0..n_lvl {
            em[d] = emit_cost(vt, d, wt);
        }

        for nd in 0..n_lvl {
            // 1) Stay in same level pd == nd
            for pk in 0..dwell_cap {
                let nk = (dwell_cap - 1).min(pk + 1);
                let cand = dp[idx_fn(t - 1, nd, pk)] + em[nd];
                let dst = idx_fn(t, nd, nk);
                if cand < dp[dst] - eps {
                    dp[dst] = cand;
                    back_d[dst] = nd as i32;
                    back_k[dst] = pk as i32;
                }
            }

            // 2) Transition from pd != nd
            for pd in 0..n_lvl {
                if pd == nd || em[nd] >= em[pd] - eps {
                    continue;
                }
                let diff = nd.abs_diff(pd);
                let mut trans_pen = if diff == 1 {
                    config.switch_cost
                } else {
                    config.subito_cost + 0.40 * ((diff - 2) as f64)
                };
                let min_pk = if t == 1 && diff >= 2 {
                    trans_pen *= 0.42;
                    0
                } else {
                    dwell_cap - 1
                };
                let dst = idx_fn(t, nd, 0);
                for pk in min_pk..dwell_cap {
                    let cand = dp[idx_fn(t - 1, pd, pk)] + trans_pen + em[nd];
                    if cand < dp[dst] - eps {
                        dp[dst] = cand;
                        back_d[dst] = pd as i32;
                        back_k[dst] = pk as i32;
                    }
                }
            }
        }
    }

    let mut best_val = 1e18_f64;
    let mut best_d = 0usize;
    let mut best_k = 0usize;
    let min_final_k = if n_s >= dwell_cap { dwell_cap - 1 } else { 0 };
    for d in 0..n_lvl {
        for k in min_final_k..dwell_cap {
            let v = dp[idx_fn(n_s - 1, d, k)];
            if v < best_val - eps {
                best_val = v;
                best_d = d;
                best_k = k;
            }
        }
    }

    let mut levels = vec![0usize; n_s];
    let mut cur_d = best_d;
    let mut cur_k = best_k;
    for t in (0..n_s).rev() {
        levels[t] = cur_d;
        if t > 0 {
            let i = idx_fn(t, cur_d, cur_k);
            cur_d = back_d[i].max(0) as usize;
            cur_k = back_k[i].max(0) as usize;
        }
    }
    levels
}

fn build_two_staff_silence_intervals(
    prep_notes: &[PreparedNote],
    total_start: i32,
    total_divs: i32,
) -> (Vec<(i32, i32)>, Vec<i32>) {
    let mut merged: Vec<(i32, i32)> = Vec::new();
    for nt in prep_notes {
        let a = total_start.max(nt.on_d);
        let b = total_divs.min(nt.end_d);
        if b <= a {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                if b > last.1 {
                    last.1 = b;
                }
                continue;
            }
        }
        merged.push((a, b));
    }

    let mut silences = Vec::new();
    let mut pos = total_start;
    for (a, b) in merged {
        if a > pos {
            silences.push((pos, a));
        }
        if b > pos {
            pos = b;
        }
    }
    if pos < total_divs {
        silences.push((pos, total_divs));
    }
    let starts = silences.iter().map(|s| s.0).collect();
    (silences, starts)
}

fn first_full_beat_silence_in(
    g_s: i32,
    g_e: i32,
    silence_intervals: &[(i32, i32)],
    silence_starts: &[i32],
    layout: &MeasureLayout,
) -> Option<(i32, i32)> {
    if silence_intervals.is_empty() || g_e <= g_s {
        return None;
    }
    let mut idx = silence_starts.partition_point(|&s| s <= g_s).saturating_sub(1);
    while idx < silence_intervals.len() {
        let (sa, sb) = silence_intervals[idx];
        if sa >= g_e {
            break;
        }
        if sb > g_s {
            let oa = g_s.max(sa);
            let ob = g_e.min(sb);
            if layout.span_beats(oa, ob) >= 1.0 - 1e-9 {
                return Some((oa, ob));
            }
        }
        idx += 1;
    }
    None
}

fn trim_flat_leading_beats(
    g_s: i32,
    g_e: i32,
    kind: &str,
    sounding_beats: &[&BeatSlot],
    layout: &MeasureLayout,
    blocked_boundaries: &[i32],
    min_keep_beats: usize,
) -> (i32, i32) {
    if (g_e - g_s) < 10 * DIVISIONS_PER_QUARTER {
        return (g_s, g_e);
    }
    let sub: Vec<&BeatSlot> = sounding_beats
        .iter()
        .copied()
        .filter(|b| b.g_end > g_s && b.g_start < g_e)
        .collect();
    if sub.len() <= min_keep_beats {
        return (g_s, g_e);
    }

    let direction = if kind == "crescendo" { 1.0 } else { -1.0 };
    let vels: Vec<f64> = sub.iter().map(|b| b.vel).collect();
    let mels: Vec<f64> = sub.iter().map(|b| b.mel_vel).collect();
    let xs: Vec<f64> = sub
        .iter()
        .map(|b| 0.5 * ((b.g_start + b.g_end) as f64))
        .collect();
    let total_mel = direction * (mels[mels.len() - 1] - mels[0]);
    let n_steps = (sub.len() - 1).max(1);
    let max_k = (sub.len() - min_keep_beats).min(sub.len() / 2);

    let mut best_g_s = g_s;
    for k in 1..=max_k {
        let d_mel_k = direction * (mels[k] - mels[0]);
        let mel_flat = d_mel_k <= 2.5
            || (total_mel >= 12.0
                && d_mel_k <= 0.30 * total_mel
                && (d_mel_k / total_mel) <= 0.70 * ((k as f64) / (n_steps as f64)));
        let vel_first_flat = (k == 1) && (direction * (vels[1] - vels[0]) < 1.0);
        if !(mel_flat || vel_first_flat) {
            continue;
        }
        let rem_g_s = layout.start(sub[k].measure) + sub[k].first_attack_rel;
        if g_e - rem_g_s < 48 {
            continue;
        }
        if crosses_any_boundary(rem_g_s, g_e, blocked_boundaries) {
            continue;
        }
        if direction * (vels[vels.len() - 1] - vels[k]) < 9.0 {
            continue;
        }
        if direction * linear_corr(&xs[k..], &vels[k..]) < 0.72 {
            continue;
        }
        let rem_pos_diffs = vels[k..]
            .windows(2)
            .filter(|w| direction * (w[1] - w[0]) >= 1.0)
            .count();
        if rem_pos_diffs < 2 {
            continue;
        }
        best_g_s = rem_g_s;
    }

    (best_g_s, g_e)
}

fn onsets_show_step_cliff(
    g_s: i32,
    g_e: i32,
    direction: f64,
    onset_summaries: &[OnsetSummary],
) -> bool {
    let i0 = onset_summaries.partition_point(|rec| rec.on_d < g_s);
    let i1 = onset_summaries.partition_point(|rec| rec.on_d < g_e);
    let win = &onset_summaries[i0..i1];
    if win.len() < 3 {
        return true;
    }

    let rh_pts: Vec<f64> = win
        .iter()
        .filter(|rec| rec.has_rh)
        .map(|rec| rec.blend_vel)
        .collect();
    let pts: Vec<f64> = if rh_pts.len() >= 3
        && direction * (rh_pts[rh_pts.len() - 1] - rh_pts[0]) >= 6.0
    {
        rh_pts
    } else {
        win.iter().map(|rec| rec.blend_vel).collect()
    };

    if pts.len() < 3 {
        return true;
    }
    let total_span = direction * (pts[pts.len() - 1] - pts[0]);
    if total_span <= 1e-6 {
        return true;
    }
    let mut max_jump = f64::NEG_INFINITY;
    let mut ge_15_cnt = 0usize;
    for w in pts.windows(2) {
        let d = direction * (w[1] - w[0]);
        if d > max_jump {
            max_jump = d;
        }
        if d >= 1.5 {
            ge_15_cnt += 1;
        }
    }
    if max_jump > 0.68 * total_span {
        return true;
    }
    if ge_15_cnt < 2 {
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn detect_transition_wedges(
    dyn_points: &[(i32, i32, i32, usize, usize)],
    beats: &[BeatSlot],
    layout: &MeasureLayout,
    blocked_boundaries: &[i32],
    onset_summaries: &[OnsetSummary],
    silence_intervals: &[(i32, i32)],
    silence_starts: &[i32],
    bar_has_attack: &[bool],
) -> Vec<(i32, i32, &'static str)> {
    const MIN_WEDGE_BEATS: usize = 3;
    const MIN_WITHIN_DELTA: f64 = 8.0;

    if dyn_points.len() < 2 || beats.is_empty() {
        return Vec::new();
    }
    let sounding_beats: Vec<&BeatSlot> = beats.iter().filter(|b| b.has_attack).collect();
    if sounding_beats.len() < MIN_WEDGE_BEATS {
        return Vec::new();
    }

    let mut out: Vec<(i32, i32, &'static str)> = Vec::new();
    let mut last_g_end = -1_i32;

    for idx in 1..dyn_points.len() {
        let (_prev_m, _prev_on, prev_g, prev_lvl, _) = dyn_points[idx - 1];
        let (cur_m, _cur_on, cur_g, cur_lvl, _) = dyn_points[idx];
        if cur_lvl == prev_lvl {
            continue;
        }
        let direction = if cur_lvl > prev_lvl { 1.0 } else { -1.0 };
        let kind = if direction > 0.0 {
            "crescendo"
        } else {
            "diminuendo"
        };

        let mut lower_bound_g = prev_g.max(last_g_end);
        for &b in blocked_boundaries {
            if b <= cur_g && b > lower_bound_g {
                lower_bound_g = b;
            }
        }

        let mut cand_beats: Vec<&BeatSlot> = sounding_beats
            .iter()
            .copied()
            .filter(|b| b.g_start >= lower_bound_g && b.g_end <= cur_g)
            .collect();
        if cand_beats.is_empty() {
            continue;
        }
        if cand_beats.len() > 16 {
            let drop_n = cand_beats.len() - 16;
            cand_beats.drain(0..drop_n);
        }
        if cand_beats.len() < MIN_WEDGE_BEATS {
            continue;
        }

        let after_beat = sounding_beats.iter().copied().find(|b| b.g_end > cur_g);
        let target_vel = after_beat.map_or(cand_beats[cand_beats.len() - 1].vel, |b| b.vel);
        let landing_g = after_beat.map_or(cur_g, |b| layout.start(b.measure) + b.first_attack_rel);

        let mut best_score = -1.0_f64;
        let mut best_span: Option<(i32, i32)> = None;
        let n_cb = cand_beats.len();

        for s in 0..=(n_cb - MIN_WEDGE_BEATS) {
            let sub = &cand_beats[s..];
            let vels: Vec<f64> = sub.iter().map(|b| b.vel).collect();
            let within_delta = direction * (vels[vels.len() - 1] - vels[0]);
            let total_delta = direction * (target_vel - vels[0]);
            if within_delta < MIN_WITHIN_DELTA || total_delta < MIN_WITHIN_DELTA + 2.0 {
                continue;
            }

            let mut min_diff = f64::INFINITY;
            let mut max_diff = f64::NEG_INFINITY;
            let mut mono_ok_cnt = 0usize;
            let mut ge_15_cnt = 0usize;
            let n_diffs = vels.len() - 1;
            for w in vels.windows(2) {
                let d = direction * (w[1] - w[0]);
                if d < min_diff {
                    min_diff = d;
                }
                if d > max_diff {
                    max_diff = d;
                }
                if d >= -1.0 {
                    mono_ok_cnt += 1;
                }
                if d >= 1.5 {
                    ge_15_cnt += 1;
                }
            }
            if min_diff < -4.5 {
                continue;
            }
            let mono_frac = (mono_ok_cnt as f64) / (n_diffs as f64);
            if mono_frac < 0.65 {
                continue;
            }
            if ge_15_cnt < 2 || max_diff > 0.65 * within_delta {
                continue;
            }
            if direction * (vels[1] - vels[0]) < 1.0 && direction * (vels[2] - vels[0]) < 2.0 {
                continue;
            }

            let xs: Vec<f64> = sub
                .iter()
                .map(|b| 0.5 * ((b.g_start + b.g_end) as f64))
                .collect();
            let corr = direction * linear_corr(&xs, &vels);
            if corr < 0.72 {
                continue;
            }

            let m_s = sub[0].measure;
            let g_s = layout.start(m_s) + sub[0].first_attack_rel;
            let mut g_e = cur_g;
            if g_e - g_s < 24 {
                continue;
            }
            if crosses_any_boundary(g_s, g_e, blocked_boundaries) {
                continue;
            }
            let max_gap = sub
                .windows(2)
                .map(|w| w[1].g_start - w[0].g_end)
                .max()
                .unwrap_or(0);
            let tail_gap = (g_e - sub[sub.len() - 1].g_end).max(0);
            let landing_gap = (landing_g - sub[sub.len() - 1].g_end).max(0);
            if max_gap > 96 || tail_gap > 48 || landing_gap > 72 {
                continue;
            }
            if (m_s..cur_m).any(|m_k| {
                layout
                    .measure_index(m_k)
                    .is_none_or(|mi| !bar_has_attack[mi])
            }) {
                continue;
            }
            if let Some((sil_start, _)) =
                first_full_beat_silence_in(g_s, g_e, silence_intervals, silence_starts, layout)
            {
                if sil_start < sub[sub.len() - 1].g_start {
                    continue;
                }
                g_e = sil_start;
                if g_e - g_s < 24 {
                    continue;
                }
            }
            if onsets_show_step_cliff(g_s, g_e, direction, onset_summaries) {
                continue;
            }

            let score = corr * within_delta * (sub.len() as f64).sqrt();
            if score > best_score + 1e-9 {
                best_score = score;
                best_span = Some((g_s, g_e));
            }
        }

        if let Some((bs, be)) = best_span {
            let (g_s, g_e) = trim_flat_leading_beats(
                bs,
                be,
                kind,
                &sounding_beats,
                layout,
                blocked_boundaries,
                MIN_WEDGE_BEATS,
            );
            out.push((g_s, g_e, kind));
            last_g_end = g_e;
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn detect_standalone_wedges(
    existing_wedges: &[(i32, i32, &'static str)],
    dyn_points: &[(i32, i32, i32, usize, usize)],
    beats: &[BeatSlot],
    layout: &MeasureLayout,
    blocked_boundaries: &[i32],
    onset_summaries: &[OnsetSummary],
    silence_intervals: &[(i32, i32)],
    silence_starts: &[i32],
    bar_has_attack: &[bool],
) -> Vec<(i32, i32, &'static str)> {
    const MIN_BEATS: usize = 5;
    const MIN_DELTA: f64 = 15.0;

    let sounding_beats: Vec<&BeatSlot> = beats.iter().filter(|b| b.has_attack).collect();
    if sounding_beats.len() < MIN_BEATS {
        return Vec::new();
    }

    let dyn_gs: Vec<i32> = dyn_points.iter().map(|dp| dp.2).collect();
    let mut cands: Vec<(f64, i32, i32, &'static str)> = Vec::new();
    let n_sb = sounding_beats.len();

    for i in 0..n_sb {
        let max_len = 13.min(n_sb - i);
        for length in MIN_BEATS..=max_len {
            let sub = &sounding_beats[i..(i + length)];
            let g_s = layout.start(sub[0].measure) + sub[0].first_attack_rel;
            let g_e = sub[sub.len() - 1].g_end;
            if g_e - g_s < 48 {
                continue;
            }
            if sub[sub.len() - 1].measure - sub[0].measure < 1 {
                continue;
            }
            if crosses_any_boundary(g_s, g_e, blocked_boundaries) {
                continue;
            }
            if dyn_gs.iter().any(|&dg| g_s < dg && dg < g_e) {
                continue;
            }
            if existing_wedges
                .iter()
                .any(|&(ew_s, ew_e, _)| !(g_e <= ew_s || g_s >= ew_e))
            {
                continue;
            }
            let max_gap = sub
                .windows(2)
                .map(|w| w[1].g_start - w[0].g_end)
                .max()
                .unwrap_or(0);
            if max_gap > 96 {
                continue;
            }
            if (sub[0].measure..=sub[sub.len() - 1].measure).any(|m_k| {
                layout
                    .measure_index(m_k)
                    .is_none_or(|mi| !bar_has_attack[mi])
            }) {
                continue;
            }
            if first_full_beat_silence_in(g_s, g_e, silence_intervals, silence_starts, layout)
                .is_some()
            {
                continue;
            }

            let vels: Vec<f64> = sub.iter().map(|b| b.vel).collect();
            let net = vels[vels.len() - 1] - vels[0];
            if net.abs() < MIN_DELTA {
                continue;
            }
            let direction = if net > 0.0 { 1.0 } else { -1.0 };
            let kind = if direction > 0.0 {
                "crescendo"
            } else {
                "diminuendo"
            };

            let mut min_diff = f64::INFINITY;
            let mut max_diff = f64::NEG_INFINITY;
            let mut mono_ok_cnt = 0usize;
            let mut ge_15_cnt = 0usize;
            let n_diffs = vels.len() - 1;
            for w in vels.windows(2) {
                let d = direction * (w[1] - w[0]);
                if d < min_diff {
                    min_diff = d;
                }
                if d > max_diff {
                    max_diff = d;
                }
                if d >= -0.5 {
                    mono_ok_cnt += 1;
                }
                if d >= 1.5 {
                    ge_15_cnt += 1;
                }
            }
            if min_diff < -3.0 {
                continue;
            }
            if ((mono_ok_cnt as f64) / (n_diffs as f64)) < 0.78 {
                continue;
            }
            if ge_15_cnt < 3 || max_diff > 0.60 * net.abs() {
                continue;
            }
            let ln = vels.len();
            if (direction * (vels[1] - vels[0]) < 1.0 && direction * (vels[2] - vels[0]) < 2.0)
                || (direction * (vels[ln - 1] - vels[ln - 2]) < 1.0
                    && direction * (vels[ln - 1] - vels[ln - 3]) < 2.0)
            {
                continue;
            }

            let xs: Vec<f64> = sub
                .iter()
                .map(|b| 0.5 * ((b.g_start + b.g_end) as f64))
                .collect();
            let corr = direction * linear_corr(&xs, &vels);
            if corr < 0.86 {
                continue;
            }
            if onsets_show_step_cliff(g_s, g_e, direction, onset_summaries) {
                continue;
            }

            let score = corr * net.abs() * (length as f64).sqrt();
            cands.push((score, g_s, g_e, kind));
        }
    }

    if cands.is_empty() {
        return Vec::new();
    }

    cands.sort_by(|a, b| {
        cmp_f64_numpy(-round_6(a.0), -round_6(b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(b.3))
    });

    let mut chosen: Vec<(i32, i32, &'static str)> = existing_wedges.to_vec();
    let mut added: Vec<(i32, i32, &'static str)> = Vec::new();
    for (_sc, raw_gs, raw_ge, kind) in cands {
        let mut conflict = false;
        for &(cs, ce, ck) in &chosen {
            let pad = if ck == kind { 24 } else { 0 };
            if !(raw_ge + pad <= cs || raw_gs >= ce + pad) {
                conflict = true;
                break;
            }
        }
        if conflict {
            continue;
        }
        let (g_s, g_e) = trim_flat_leading_beats(
            raw_gs,
            raw_ge,
            kind,
            &sounding_beats,
            layout,
            blocked_boundaries,
            MIN_BEATS,
        );
        chosen.push((g_s, g_e, kind));
        added.push((g_s, g_e, kind));
    }
    added
}

#[allow(clippy::too_many_arguments)]
fn snap_abrupt_step_onset_div(
    m: i32,
    default_g_on: i32,
    prev_g_on: i32,
    prev_m: i32,
    next_m: Option<i32>,
    prev_lvl: usize,
    lvl: usize,
    centers: &[f64; 6],
    onset_summaries: &[OnsetSummary],
    bar_has_attack: &[bool],
    blocked: &[i32],
    layout: &MeasureLayout,
) -> i32 {
    let first_m = layout.first_measure;
    let last_m = layout.last_measure;
    let m_start = layout.start(m);
    let m_end = layout.end(m);

    let b_before = blocked
        .iter()
        .copied()
        .filter(|&b| b <= m_start)
        .max()
        .unwrap_or_else(|| layout.start(first_m));
    let b_after = blocked
        .iter()
        .copied()
        .filter(|&b| b >= m_end)
        .min()
        .unwrap_or(layout.total_divs);
    let next_bound_g = next_m.map_or(layout.total_divs, |nm| layout.start(nm));

    let has_attack = |mk: i32| -> bool {
        layout
            .measure_index(mk)
            .is_some_and(|mi| bar_has_attack[mi])
    };

    let can_search_prev = (m - 1) >= first_m && has_attack(m - 1) && b_before < m_start;
    let mut target_start_g = if can_search_prev {
        layout.start(m - 1)
    } else {
        m_start
    };
    target_start_g = target_start_g.max(b_before).max(prev_g_on + 1);
    let target_end_g = m_end.min(b_after).min(next_bound_g);
    if target_end_g <= target_start_g {
        return default_g_on;
    }

    let mut ctx_start_m = if can_search_prev { m - 1 } else { m };
    let min_ctx_m = first_m.max(m - 3).max(prev_m);
    while ctx_start_m > min_ctx_m && has_attack(ctx_start_m - 1) {
        let prev_ms = layout.start(ctx_start_m);
        if prev_ms <= b_before || prev_ms <= prev_g_on {
            break;
        }
        ctx_start_m -= 1;
    }

    let mut ctx_end_m = m;
    let max_ctx_m = last_m
        .min(next_m.map_or(last_m, |nm| nm - 1))
        .min(m + 3);
    while ctx_end_m < max_ctx_m && has_attack(ctx_end_m + 1) {
        let next_ms = layout.start(ctx_end_m + 1);
        if next_ms >= b_after || next_ms >= next_bound_g {
            break;
        }
        ctx_end_m += 1;
    }

    let ctx_start_g = layout.start(ctx_start_m).max(b_before).max(prev_g_on);
    let ctx_end_g = layout.end(ctx_end_m).min(b_after).min(next_bound_g);
    if ctx_end_g <= ctx_start_g {
        return default_g_on;
    }

    let i0 = onset_summaries.partition_point(|rec| rec.on_d < ctx_start_g);
    let i1 = onset_summaries.partition_point(|rec| rec.on_d < ctx_end_g);
    let win = &onset_summaries[i0..i1];
    if win.len() < 3 {
        return default_g_on;
    }

    let rh_win: Vec<OnsetSummary> = win.iter().copied().filter(|rec| rec.has_rh).collect();
    let seq: &[OnsetSummary] =
        if rh_win.len() >= 3 && (rh_win.len() as f64) >= 0.35 * (win.len() as f64) {
            &rh_win
        } else {
            win
        };
    if seq.len() < 3 {
        return default_g_on;
    }

    let direction = if lvl > prev_lvl { 1.0 } else { -1.0 };
    let c_prev = centers[prev_lvl];
    let c_new = centers[lvl];
    let vs: Vec<f64> = seq.iter().map(|rec| rec.blend_vel).collect();

    let mse_default: f64 = seq
        .iter()
        .enumerate()
        .map(|(idx_k, rec)| {
            let c = if rec.on_d < default_g_on {
                c_prev
            } else {
                c_new
            };
            let d = vs[idx_k] - c;
            d * d
        })
        .sum();

    let mut best_split: Option<usize> = None;
    let mut best_key: Option<(f64, i32, i32)> = None;
    for sp_idx in 1..seq.len() {
        let cand_g = seq[sp_idx].on_d;
        if !(target_start_g <= cand_g && cand_g < target_end_g) {
            continue;
        }
        if sp_idx < 2 && (seq.len() - sp_idx) < 2 {
            continue;
        }
        if crosses_any_boundary(cand_g.min(default_g_on), cand_g.max(default_g_on), blocked) {
            continue;
        }
        let mse_sp: f64 = vs[..sp_idx].iter().map(|&v| (v - c_prev) * (v - c_prev)).sum::<f64>()
            + vs[sp_idx..].iter().map(|&v| (v - c_new) * (v - c_new)).sum::<f64>();
        let key = (round_9(mse_sp), (cand_g - default_g_on).abs(), cand_g);
        let better = match best_key {
            None => true,
            Some(bk) => {
                cmp_f64_numpy(key.0, bk.0)
                    .then_with(|| key.1.cmp(&bk.1))
                    .then_with(|| key.2.cmp(&bk.2))
                    .is_lt()
            }
        };
        if better {
            best_key = Some(key);
            best_split = Some(sp_idx);
        }
    }

    let (Some(sp_idx), Some(bk)) = (best_split, best_key) else {
        return default_g_on;
    };
    if sp_idx < 1 {
        return default_g_on;
    }
    let cand_g = bk.2;
    if cand_g == default_g_on {
        return default_g_on;
    }

    let pre = &vs[..sp_idx];
    let post = &vs[sp_idx..];
    let pre_med = median_f64(pre).unwrap_or(pre[0]);
    let post_med = median_f64(post).unwrap_or(post[0]);
    let total_step = direction * (post_med - pre_med);
    if total_step < 12.0_f64.max(0.45 * (c_new - c_prev).abs()) {
        return default_g_on;
    }
    if (pre_med - c_prev).abs() >= (pre_med - c_new).abs() {
        return default_g_on;
    }
    if (post_med - c_new).abs() >= (post_med - c_prev).abs() {
        return default_g_on;
    }

    let local_jump = direction * (vs[sp_idx] - vs[sp_idx - 1]);
    if local_jump < 12.0_f64.max(0.55 * total_step) {
        return default_g_on;
    }
    if bk.0 >= mse_default - 0.5 * (total_step * total_step) {
        return default_g_on;
    }

    cand_g
}

/// Estimate crisp phrase-level dynamics (`pp`..`ff`) and hairpin wedges deterministically.
pub fn estimate_dynamics_and_wedges(
    qnotes: &[QuantizedNote],
    measure_layout: &MeasureLayout,
    config: &DynamicsConfig,
    blocked_boundary_divs: Option<&[i32]>,
) -> (Vec<DynamicEvent>, Vec<WedgeEvent>) {
    let first_m = measure_layout.first_measure;
    let last_m = measure_layout.last_measure;
    if qnotes.is_empty() || last_m < first_m {
        return (Vec::new(), Vec::new());
    }

    let total_start = measure_layout.start(first_m);
    let total_divs = measure_layout.total_divs;
    if total_divs <= total_start {
        return (Vec::new(), Vec::new());
    }

    let mut prep_notes = Vec::with_capacity(qnotes.len());
    for nt in qnotes {
        if nt.is_grace {
            continue;
        }
        let on_d = (round_ties_even(nt.onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32)
            .clamp(total_start, total_divs - 1);
        let dur_d =
            (round_ties_even(nt.duration_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32).max(1);
        let end_d = total_divs.min(on_d + dur_d);
        let vel = nt.velocity.clamp(1, 127) as f64;
        let staff = if nt.staff == 1 || nt.staff == 2 {
            nt.staff
        } else {
            1
        };
        let voice = nt.voice.max(1);
        prep_notes.push(PreparedNote {
            on_d,
            end_d,
            pitch: nt.pitch,
            vel,
            staff,
            voice,
            note_id: nt.note_id.clone(),
        });
    }

    if prep_notes.is_empty() {
        return (Vec::new(), Vec::new());
    }

    prep_notes.sort_by(|a, b| {
        a.on_d
            .cmp(&b.on_d)
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.staff.cmp(&b.staff))
            .then_with(|| a.voice.cmp(&b.voice))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });

    let extracted = extract_beat_and_bar_loudness(&prep_notes, measure_layout);
    let sounding_measures: Vec<i32> = (first_m..=last_m)
        .filter(|&m| {
            measure_layout
                .measure_index(m)
                .is_some_and(|mi| extracted.bar_has_attack[mi])
        })
        .collect();
    if sounding_measures.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let sounding_vels: Vec<f64> = sounding_measures
        .iter()
        .map(|&m| extracted.bar_vel[(m - first_m) as usize])
        .collect();
    let (_bounds, centers, sigma) = calibrate_dynamic_thresholds(&sounding_vels);
    let levels = viterbi_dynamic_levels(
        &sounding_measures,
        &extracted.bar_vel,
        measure_layout,
        &centers,
        sigma,
        config,
    );

    let mut blocked: Vec<i32> = blocked_boundary_divs
        .unwrap_or(&[])
        .iter()
        .copied()
        .filter(|&b| total_start < b && b < total_divs)
        .collect();
    blocked.sort_unstable();
    blocked.dedup();

    let mut raw_transitions: Vec<(usize, i32, i32, usize)> = Vec::new();
    let mut prev_raw_lvl: Option<usize> = None;
    for (idx_s, &m) in sounding_measures.iter().enumerate() {
        let lvl = levels[idx_s];
        if prev_raw_lvl.is_none_or(|p| p != lvl) {
            let mi = (m - first_m) as usize;
            let m_len = measure_layout.length(m);
            let on_rel = extracted.bar_first_attack_rel[mi].clamp(0, (m_len - 1).max(0));
            let g_on = measure_layout.start(m) + on_rel;
            raw_transitions.push((idx_s, m, g_on, lvl));
            prev_raw_lvl = Some(lvl);
        }
    }

    let mut dyn_events = Vec::with_capacity(raw_transitions.len());
    let mut dyn_points = Vec::with_capacity(raw_transitions.len());
    let mut prev_g_on = total_start - 1;
    let mut prev_ev_m = first_m;
    for (t_i, &(idx_s, m, mut g_on, lvl)) in raw_transitions.iter().enumerate() {
        if t_i > 0 {
            let prev_lvl = raw_transitions[t_i - 1].3;
            let next_m = raw_transitions.get(t_i + 1).map(|r| r.1);
            g_on = snap_abrupt_step_onset_div(
                m,
                g_on,
                prev_g_on,
                prev_ev_m,
                next_m,
                prev_lvl,
                lvl,
                &centers,
                &extracted.onset_summaries,
                &extracted.bar_has_attack,
                &blocked,
                measure_layout,
            );
        }
        let (m_ev, on_rel) = measure_layout.div_to_measure_rel(g_on);
        dyn_events.push(DynamicEvent {
            measure: m_ev,
            onset_div: on_rel,
            staff: 1,
            marking: DYNAMIC_MARKINGS[lvl].to_string(),
        });
        dyn_points.push((m_ev, on_rel, g_on, lvl, idx_s));
        prev_g_on = g_on;
        prev_ev_m = m_ev;
    }

    let (silence_intervals, silence_starts) =
        build_two_staff_silence_intervals(&prep_notes, total_start, total_divs);

    let trans_wedges = detect_transition_wedges(
        &dyn_points,
        &extracted.beats,
        measure_layout,
        &blocked,
        &extracted.onset_summaries,
        &silence_intervals,
        &silence_starts,
        &extracted.bar_has_attack,
    );
    let extra_wedges = detect_standalone_wedges(
        &trans_wedges,
        &dyn_points,
        &extracted.beats,
        measure_layout,
        &blocked,
        &extracted.onset_summaries,
        &silence_intervals,
        &silence_starts,
        &extracted.bar_has_attack,
    );

    let mut all_raw_wedges = trans_wedges;
    all_raw_wedges.extend(extra_wedges);
    all_raw_wedges.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(b.2)));

    let mut wedge_events = Vec::new();
    let mut last_end_pos: Option<(i32, i32)> = None;
    for (g_s, g_e, kind) in all_raw_wedges {
        if g_e <= g_s || crosses_any_boundary(g_s, g_e, &blocked) {
            continue;
        }
        let (sm, s_rel) = measure_layout.div_to_measure_rel(g_s);
        let (em, e_rel) = measure_layout.end_div_to_measure_rel(g_e);
        if (em, e_rel) <= (sm, s_rel) {
            continue;
        }
        if last_end_pos.is_some_and(|prev_end| (sm, s_rel) < prev_end) {
            continue;
        }
        wedge_events.push(WedgeEvent {
            start_measure: sm,
            start_div: s_rel,
            end_measure: em,
            end_div: e_rel,
            kind: kind.to_string(),
        });
        last_end_pos = Some((em, e_rel));
    }

    (dyn_events, wedge_events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_layout(n_bars: i32, bar_divs: i32, beat_divs: i32) -> MeasureLayout {
        let mut starts = Vec::with_capacity(n_bars as usize);
        let mut ends = Vec::with_capacity(n_bars as usize);
        let mut bds = Vec::with_capacity(n_bars as usize);
        for m in 0..n_bars {
            starts.push(m * bar_divs);
            ends.push((m + 1) * bar_divs);
            bds.push(beat_divs);
        }
        MeasureLayout::new(1, n_bars, n_bars * bar_divs, starts, ends, bds).unwrap()
    }

    fn mk_note(
        id: &str,
        pitch: i32,
        on_q: f64,
        dur_q: f64,
        vel: i32,
        measure: i32,
        staff: i32,
    ) -> QuantizedNote {
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: on_q * 0.5,
            offset_sec: (on_q + dur_q) * 0.5,
            velocity: vel,
            onset_beat: on_q,
            duration_beat: dur_q,
            onset_quarter: on_q,
            duration_quarter: dur_q,
            measure,
            beat_in_measure: on_q - ((measure - 1) as f64) * 4.0,
            subdivision: 4,
            staff,
            voice: 1,
            step: "C".to_string(),
            alter: 0,
            octave: 4,
            is_grace: false,
            is_staccato: false,
            under_pedal: false,
        }
    }

    #[test]
    fn empty_and_single_spike_dwell_resistance() {
        let lay = mk_layout(9, 96, 24);
        let (d0, w0) = estimate_dynamics_and_wedges(&[], &lay, &DynamicsConfig::default(), None);
        assert!(d0.is_empty() && w0.is_empty());

        let vels = [44, 43, 45, 44, 127, 44, 45, 43, 44];
        let mut notes = Vec::new();
        for (b, &v) in vels.iter().enumerate() {
            for i in 0..4 {
                notes.push(mk_note(
                    &format!("n_{b}_{i}"),
                    72,
                    (b * 4 + i) as f64,
                    1.0,
                    v,
                    (b + 1) as i32,
                    1,
                ));
            }
        }
        let (dyns, wedges) =
            estimate_dynamics_and_wedges(&notes, &lay, &DynamicsConfig::default(), None);
        assert_eq!(dyns.len(), 1);
        assert_eq!(dyns[0].marking, "p");
        assert!(wedges.is_empty());
    }

    #[test]
    fn abrupt_step_snap_and_crescendo_wedge() {
        let lay = mk_layout(8, 96, 24);
        let mut step_notes = Vec::new();
        for b in 0..8 {
            for j in 0..4 {
                let idx = b * 4 + j;
                let v = if idx < 15 { 44 } else { 90 };
                step_notes.push(mk_note(
                    &format!("s_{idx}"),
                    72,
                    idx as f64,
                    1.0,
                    v,
                    (b + 1) as i32,
                    1,
                ));
            }
        }
        let (ds, ws) =
            estimate_dynamics_and_wedges(&step_notes, &lay, &DynamicsConfig::default(), None);
        assert_eq!(
            ds.iter()
                .map(|d| (d.measure, d.onset_div, d.marking.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, 0, "p"), (4, 72, "f")]
        );
        assert!(ws.is_empty());

        let lay_grad = mk_layout(18, 96, 24);
        let mut grad_notes = Vec::new();
        for b in 0..18 {
            let beat_vs = if !(4..14).contains(&b) {
                [42, 42, 42, 42]
            } else if (4..=6).contains(&b) {
                let s0 = (b - 4) * 4;
                [
                    46 + 3 * s0 as i32,
                    46 + 3 * (s0 + 1) as i32,
                    46 + 3 * (s0 + 2) as i32,
                    46 + 3 * (s0 + 3) as i32,
                ]
            } else if (7..=10).contains(&b) {
                [88, 88, 88, 88]
            } else {
                let s0 = (b - 11) * 4;
                [
                    84 - 3 * s0 as i32,
                    84 - 3 * (s0 + 1) as i32,
                    84 - 3 * (s0 + 2) as i32,
                    84 - 3 * (s0 + 3) as i32,
                ]
            };
            for i in 0..4 {
                grad_notes.push(mk_note(
                    &format!("rh_{b}_{i}"),
                    72 + i as i32,
                    (b * 4 + i) as f64,
                    1.0,
                    beat_vs[i],
                    (b + 1) as i32,
                    1,
                ));
                grad_notes.push(mk_note(
                    &format!("lh_{b}_{i}"),
                    48,
                    (b * 4 + i) as f64,
                    1.0,
                    beat_vs[i],
                    (b + 1) as i32,
                    2,
                ));
            }
        }
        let (dg, wg) =
            estimate_dynamics_and_wedges(&grad_notes, &lay_grad, &DynamicsConfig::default(), None);
        assert!(dg.len() >= 3);
        assert!(wg.iter().any(|w| w.kind == "crescendo"));
        assert!(wg.iter().any(|w| w.kind == "diminuendo"));
    }

    #[test]
    fn pickup_measure_and_blocked_boundary_wedges() {
        let lay_pu = MeasureLayout::new(
            0,
            4,
            408,
            vec![0, 24, 120, 216, 312],
            vec![24, 120, 216, 312, 408],
            vec![24, 24, 24, 24, 24],
        )
        .unwrap();
        let mut notes = vec![mk_note("pu", 72, 0.0, 1.0, 42, 0, 1)];
        let vels = [88, 88, 86, 84, 80, 74, 68, 62, 58, 58, 58, 58, 58, 58, 58, 58];
        for (i, &v) in vels.iter().enumerate() {
            let m = 1 + (i / 4) as i32;
            notes.push(mk_note(&format!("n_{i}"), 74, 1.0 + (i as f64), 1.0, v, m, 1));
        }
        let (dyns, wedges) =
            estimate_dynamics_and_wedges(&notes, &lay_pu, &DynamicsConfig::default(), Some(&[216]));
        assert_eq!(dyns[0].measure, 0);
        for w in &wedges {
            let gs = lay_pu.start(w.start_measure) + w.start_div;
            let ge = lay_pu.start(w.end_measure) + w.end_div;
            assert!(!(gs < 216 && 216 < ge));
        }
    }
}

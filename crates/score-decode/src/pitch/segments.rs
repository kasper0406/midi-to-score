//! Dwell-constrained Viterbi DP key-signature segmentation across measures and silence breaks.

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::QuantizedNote;

use super::key::{
    key_sig_pc_set, normalized_key_profiles, resolve_written_fifths, KEY_STATES,
    SIG_CLASS_TO_FIFTHS_STD,
};

const NEG_INF: f64 = -1e18;

/// Half-open 0-based bar interval `(start_bar, end_bar, fifths, mode)` where bar `0` is measure `1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeySegment {
    pub start_bar: usize,
    pub end_bar: usize,
    pub fifths: i32,
    pub mode: String,
}

/// Minimal per-note fields read by key-segment estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyNoteSummary {
    pub measure: i32,
    pub pitch: i32,
    pub velocity: i32,
    pub duration_quarter: f64,
    pub onset_sec: f64,
    pub offset_sec: f64,
    pub is_grace: bool,
}

impl From<&QuantizedNote> for KeyNoteSummary {
    fn from(nt: &QuantizedNote) -> Self {
        Self {
            measure: nt.measure,
            pitch: nt.pitch,
            velocity: nt.velocity,
            duration_quarter: nt.duration_quarter,
            onset_sec: nt.onset_sec,
            offset_sec: nt.offset_sec,
            is_grace: nt.is_grace,
        }
    }
}

/// Parameters controlling mid-piece key-signature segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct KeySegmentConfig {
    pub initial_key: Option<(i32, String)>,
    pub num_bars: Option<usize>,
    pub min_segment_bars: usize,
    pub switch_penalty: f64,
    pub rel_mode_penalty: f64,
    pub global_prior_weight: f64,
    pub silence_break_sec: f64,
}

impl Default for KeySegmentConfig {
    fn default() -> Self {
        Self {
            initial_key: None,
            num_bars: None,
            min_segment_bars: 8,
            switch_penalty: 3.2,
            rel_mode_penalty: 0.25,
            global_prior_weight: 0.03,
            silence_break_sec: 4.5,
        }
    }
}

fn is_clear_coda_key(
    notes: &[KeyNoteSummary],
    cand_kf: i32,
    cand_km: &str,
    prev_kf: i32,
    strict_short: bool,
) -> bool {
    if notes.is_empty() || cand_kf.rem_euclid(12) == prev_kf.rem_euclid(12) {
        return false;
    }

    let mut pc_w = [0.0f64; 12];
    for nt in notes {
        let dur = nt.duration_quarter.max(0.125).min(4.0);
        let vel = nt.velocity.clamp(1, 127) as f64;
        let vel_w = 0.5 + 0.5 * (vel / 127.0);
        let bass_w = if nt.pitch < 52 { 1.25 } else { 1.0 };
        let grace_w = if nt.is_grace { 0.25 } else { 1.0 };
        pc_w[nt.pitch.rem_euclid(12) as usize] += dur * vel_w * bass_w * grace_w;
    }

    let total_w: f64 = pc_w.iter().sum();
    if total_w <= 1e-6 {
        return false;
    }

    let mean_w = total_w / 12.0;
    let mut centered = [0.0f64; 12];
    let mut std_sq = 0.0f64;
    for i in 0..12 {
        let v = pc_w[i] - mean_w;
        centered[i] = v;
        std_sq += v * v;
    }
    let std = std_sq.sqrt();
    if std <= 1e-12 {
        return false;
    }

    let cand_sig = cand_kf.rem_euclid(12) as usize;
    let mut cand_indices: Vec<usize> = KEY_STATES
        .iter()
        .enumerate()
        .filter_map(|(k, st)| (st.sig_class == cand_sig && st.mode_str() == cand_km).then_some(k))
        .collect();
    if cand_indices.is_empty() {
        cand_indices = KEY_STATES
            .iter()
            .enumerate()
            .filter_map(|(k, st)| (st.sig_class == cand_sig).then_some(k))
            .collect();
    }
    if cand_indices.is_empty() {
        return false;
    }

    let profs = normalized_key_profiles();
    let mut unit_vec = [0.0f64; 12];
    for i in 0..12 {
        unit_vec[i] = centered[i] / std;
    }

    let mut best_k = cand_indices[0];
    let mut best_corr = f64::NEG_INFINITY;
    for &k in &cand_indices {
        let mut c = 0.0f64;
        for i in 0..12 {
            c += profs[k][i] * unit_vec[i];
        }
        if c > best_corr {
            best_corr = c;
            best_k = k;
        }
    }
    let tonic_pc = KEY_STATES[best_k].tonic;

    let dia_pcs = key_sig_pc_set(cand_kf);
    let mut scale_pcs = dia_pcs;
    if cand_km == "minor" {
        scale_pcs[(tonic_pc + 11) % 12] = true;
    }

    let mut scale_sum = 0.0f64;
    for pc in 0..12 {
        if scale_pcs[pc] {
            scale_sum += pc_w[pc];
        }
    }
    let dia_frac = scale_sum / total_w;
    let td_frac = (pc_w[tonic_pc] + pc_w[(tonic_pc + 7) % 12]) / total_w;

    let min_corr = if strict_short { 0.60 } else { 0.68 };
    let min_dia = if strict_short { 0.92 } else { 0.85 };
    let min_acc = if strict_short { 0.02 } else { 0.015 };

    let pure_diatonic_mod =
        !strict_short && best_corr >= 0.65 && dia_frac >= 0.94 && td_frac >= 0.22;
    if !pure_diatonic_mod && (best_corr < min_corr || dia_frac < min_dia || td_frac < 0.30) {
        return false;
    }

    if cand_kf != 0 {
        const NATURAL_PC_MASK: [bool; 12] = [
            true, false, true, false, true, true, false, true, false, true, false, true,
        ];
        let mut sig_accs = [false; 12];
        for pc in 0..12 {
            sig_accs[pc] = dia_pcs[pc] && !NATURAL_PC_MASK[pc];
        }
        if cand_km == "minor" && pc_w[(tonic_pc + 11) % 12] >= 0.02 * total_w {
            sig_accs[(tonic_pc + 8) % 12] = false;
            sig_accs[(tonic_pc + 10) % 12] = false;
        }
        let mut has_accs = false;
        let mut acc_sum = 0.0f64;
        for pc in 0..12 {
            if sig_accs[pc] {
                has_accs = true;
                acc_sum += pc_w[pc];
            }
        }
        if has_accs && acc_sum < min_acc * total_w {
            return false;
        }
    }

    true
}

/// Detect mid-piece key-signature segments over `QuantizedNote`s via dwell-constrained Viterbi DP.
pub fn estimate_key_segments(notes: &[QuantizedNote], cfg: &KeySegmentConfig) -> Vec<KeySegment> {
    let summaries: Vec<KeyNoteSummary> = notes.iter().map(KeyNoteSummary::from).collect();
    estimate_key_segments_summary(&summaries, cfg)
}

/// Detect mid-piece key-signature segments over lightweight `KeyNoteSummary` items.
pub fn estimate_key_segments_summary(
    notes: &[KeyNoteSummary],
    cfg: &KeySegmentConfig,
) -> Vec<KeySegment> {
    let (init_kf, init_km) = match &cfg.initial_key {
        Some((kf, km)) => ((*kf).clamp(-7, 7), km.clone()),
        None => (0, "major".to_string()),
    };

    if notes.is_empty() {
        let total_b = cfg.num_bars.unwrap_or(1).max(1);
        return vec![KeySegment {
            start_bar: 0,
            end_bar: total_b,
            fifths: init_kf,
            mode: init_km,
        }];
    }

    let max_bar = notes
        .iter()
        .map(|nt| (nt.measure - 1).max(0) as usize)
        .max()
        .unwrap_or(0);
    let n_bars = (max_bar + 1).max(cfg.num_bars.unwrap_or(1).max(1));

    // Detect multi-second piece boundaries (>=1 completely empty bar AND >= silence_break_sec gap)
    if cfg.silence_break_sec > 0.0 && n_bars >= 3 {
        let mut bar_min_on: BTreeMap<usize, f64> = BTreeMap::new();
        let mut bar_max_off: BTreeMap<usize, f64> = BTreeMap::new();
        for nt in notes {
            let b = (nt.measure - 1).max(0).min(n_bars as i32 - 1) as usize;
            let on_s = nt.onset_sec;
            let off_s = nt.offset_sec;
            bar_min_on
                .entry(b)
                .and_modify(|v| {
                    if on_s < *v {
                        *v = on_s;
                    }
                })
                .or_insert(on_s);
            bar_max_off
                .entry(b)
                .and_modify(|v| {
                    if off_s > *v {
                        *v = off_s;
                    }
                })
                .or_insert(off_s);
        }
        let active_bars: Vec<usize> = bar_min_on.keys().copied().collect();
        let mut split_bars: Vec<usize> = Vec::new();
        for idx_b in 1..active_bars.len() {
            let b_prev = active_bars[idx_b - 1];
            let b_cur = active_bars[idx_b];
            if b_cur > b_prev + 1
                && (bar_min_on[&b_cur] - bar_max_off[&b_prev]) >= cfg.silence_break_sec
            {
                split_bars.push(b_cur);
            }
        }
        if !split_bars.is_empty() {
            let mut bounds = Vec::with_capacity(split_bars.len() + 2);
            bounds.push(0);
            bounds.extend(split_bars);
            bounds.push(n_bars);

            let mut combined: Vec<KeySegment> = Vec::new();
            let l_min = cfg.min_segment_bars.max(1);
            for sec_idx in 0..(bounds.len() - 1) {
                let s_b = bounds[sec_idx];
                let e_b = bounds[sec_idx + 1];
                let mut sec_notes = Vec::new();
                for &nt in notes {
                    let b = (nt.measure - 1).max(0).min(n_bars as i32 - 1) as usize;
                    if s_b <= b && b < e_b {
                        let mut shifted = nt;
                        shifted.measure = ((b - s_b) + 1) as i32;
                        sec_notes.push(shifted);
                    }
                }
                let sec_cfg = KeySegmentConfig {
                    initial_key: if sec_idx == 0 {
                        cfg.initial_key.clone()
                    } else {
                        None
                    },
                    num_bars: Some(e_b - s_b),
                    min_segment_bars: cfg.min_segment_bars,
                    switch_penalty: cfg.switch_penalty,
                    rel_mode_penalty: cfg.rel_mode_penalty,
                    global_prior_weight: if sec_idx == 0 {
                        cfg.global_prior_weight
                    } else {
                        0.0
                    },
                    silence_break_sec: 0.0,
                };
                let sec_segs = estimate_key_segments_summary(&sec_notes, &sec_cfg);

                let sec_bars_limit = (e_b - s_b) as i32 - 1;
                let mut active_set: BTreeSet<i32> = BTreeSet::new();
                for nt in &sec_notes {
                    if !nt.is_grace {
                        active_set.insert((nt.measure - 1).max(0).min(sec_bars_limit));
                    }
                }
                if active_set.is_empty() && !sec_notes.is_empty() {
                    for nt in &sec_notes {
                        active_set.insert((nt.measure - 1).max(0).min(sec_bars_limit));
                    }
                }
                let eff_sec_bars = (e_b - s_b).min(active_set.len());

                if sec_idx > 0
                    && !combined.is_empty()
                    && eff_sec_bars < 2 * l_min
                    && sec_segs.len() == 1
                    && sec_segs[0].fifths.rem_euclid(12)
                        != combined.last().unwrap().fifths.rem_euclid(12)
                    && !is_clear_coda_key(
                        &sec_notes,
                        sec_segs[0].fifths,
                        &sec_segs[0].mode,
                        combined.last().unwrap().fifths,
                        eff_sec_bars < l_min,
                    )
                {
                    combined.last_mut().unwrap().end_bar = e_b;
                    continue;
                }

                for seg in sec_segs {
                    let abs_a = s_b + seg.start_bar;
                    let abs_z = s_b + seg.end_bar;
                    if let Some(last) = combined.last_mut() {
                        if last.fifths.rem_euclid(12) == seg.fifths.rem_euclid(12) {
                            last.end_bar = abs_z;
                            continue;
                        }
                    }
                    combined.push(KeySegment {
                        start_bar: abs_a,
                        end_bar: abs_z,
                        fifths: seg.fifths,
                        mode: seg.mode,
                    });
                }
            }
            return combined;
        }
    }

    // Accumulate per-bar duration_quarter / velocity / bass-weighted pitch-class histograms
    let mut bar_pc = vec![[0.0f64; 12]; n_bars];
    let mut bar_attacks = vec![0i32; n_bars];
    for nt in notes {
        let b = (nt.measure - 1).max(0).min(n_bars as i32 - 1) as usize;
        let dur = nt.duration_quarter.max(0.125).min(4.0);
        let vel = nt.velocity.clamp(1, 127) as f64;
        let vel_w = 0.5 + 0.5 * (vel / 127.0);
        let bass_w = if nt.pitch < 52 { 1.25 } else { 1.0 };
        let grace_w = if nt.is_grace { 0.25 } else { 1.0 };
        bar_pc[b][nt.pitch.rem_euclid(12) as usize] += dur * vel_w * bass_w * grace_w;
        if !nt.is_grace {
            bar_attacks[b] += 1;
        }
    }

    // Per-bar Temperley correlation emissions, downweighted on sparse / single-pitch bars
    let profs = normalized_key_profiles();
    let mut emissions = vec![[0.0f64; 24]; n_bars];
    let mut bar_informative = vec![false; n_bars];
    let mut informative_count = 0usize;

    for b in 0..n_bars {
        let row = &bar_pc[b];
        let total_w: f64 = row.iter().sum();
        if total_w <= 1e-6 {
            continue;
        }
        let mean_w = total_w / 12.0;
        let mut centered = [0.0f64; 12];
        let mut std_sq = 0.0f64;
        let mut distinct_pcs = 0usize;
        for pc in 0..12 {
            let v = row[pc] - mean_w;
            centered[pc] = v;
            std_sq += v * v;
            if row[pc] > 1e-9 {
                distinct_pcs += 1;
            }
        }
        let std = std_sq.sqrt();
        if std <= 1e-12 {
            continue;
        }

        let weight_conf = (total_w / 2.0).min(1.0);
        let pc_conf = ((distinct_pcs as f64) / 3.0).min(1.0);
        let attack_conf = if bar_attacks[b] > 0 {
            ((bar_attacks[b] as f64) / 2.0).min(1.0)
        } else {
            0.5
        };
        let conf = weight_conf * pc_conf * attack_conf;

        let mut unit_vec = [0.0f64; 12];
        for pc in 0..12 {
            unit_vec[pc] = centered[pc] / std;
        }
        for k in 0..24 {
            let mut dot = 0.0f64;
            for pc in 0..12 {
                dot += profs[k][pc] * unit_vec[pc];
            }
            emissions[b][k] = dot * conf;
        }

        if total_w >= 0.25 && distinct_pcs >= 2 {
            bar_informative[b] = true;
            informative_count += 1;
        }
    }

    let single_key_result = |ems: &[[f64; 24]]| -> Vec<KeySegment> {
        if cfg.initial_key.is_some() {
            return vec![KeySegment {
                start_bar: 0,
                end_bar: n_bars,
                fifths: init_kf,
                mode: init_km.clone(),
            }];
        }
        let mut tot = [0.0f64; 24];
        for row in ems {
            for k in 0..24 {
                tot[k] += row[k];
            }
        }
        let mut best_k = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (k, &v) in tot.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let st = KEY_STATES[best_k];
        vec![KeySegment {
            start_bar: 0,
            end_bar: n_bars,
            fifths: st.fifths,
            mode: st.mode_str().to_string(),
        }]
    };

    let l_min = cfg.min_segment_bars.max(1);
    if n_bars < 2 * l_min || informative_count < l_min {
        return single_key_result(&emissions);
    }

    if cfg.initial_key.is_some() && cfg.global_prior_weight > 0.0 {
        let init_sig = init_kf.rem_euclid(12) as usize;
        for b in 0..n_bars {
            if bar_informative[b] {
                for (k, st) in KEY_STATES.iter().enumerate() {
                    if st.sig_class == init_sig {
                        emissions[b][k] += cfg.global_prior_weight;
                    }
                }
            }
        }
    }

    // Precompute transition matrices (24 x 24)
    let mut same_pen = [[NEG_INF; 24]; 24];
    let mut diff_pen = [[NEG_INF; 24]; 24];
    for pk in 0..24 {
        for nk in 0..24 {
            if KEY_STATES[pk].sig_class == KEY_STATES[nk].sig_class {
                same_pen[pk][nk] = if pk == nk { 0.0 } else { -cfg.rel_mode_penalty };
            } else {
                diff_pen[pk][nk] = -cfg.switch_penalty;
            }
        }
    }

    // Dwell-counter Viterbi DP: state = (k in 0..24, d in 0..l_min)
    let stride_t = 24 * l_min;
    let mut dp = vec![NEG_INF; n_bars * stride_t];
    let mut bp_k = vec![-1_i32; n_bars * stride_t];
    let mut bp_d = vec![-1_i32; n_bars * stride_t];

    for k in 0..24 {
        dp[k * l_min] = emissions[0][k];
    }

    for t in 1..n_bars {
        let prev_off = (t - 1) * stride_t;
        let cur_off = t * stride_t;
        let em = &emissions[t];

        // 1. Switch to different signature class -> enters d = 0 (only from d = l_min - 1 on informative bars)
        if bar_informative[t] {
            for nk in 0..24 {
                let mut best_pk = 0usize;
                let mut best_v = NEG_INF;
                for pk in 0..24 {
                    let cand = dp[prev_off + pk * l_min + (l_min - 1)] + diff_pen[pk][nk];
                    if cand > best_v {
                        best_v = cand;
                        best_pk = pk;
                    }
                }
                if best_v > NEG_INF * 0.5 {
                    let idx = cur_off + nk * l_min;
                    dp[idx] = best_v + em[nk];
                    bp_k[idx] = best_pk as i32;
                    bp_d[idx] = (l_min - 1) as i32;
                }
            }
        }

        // 2. Stay in same signature class -> d_prev in 0..l_min - 1 advances to d_prev + 1
        for d_prev in 0..(l_min - 1) {
            let d_next = d_prev + 1;
            for nk in 0..24 {
                let mut best_pk = 0usize;
                let mut best_v = NEG_INF;
                for pk in 0..24 {
                    let cand = dp[prev_off + pk * l_min + d_prev] + same_pen[pk][nk];
                    if cand > best_v {
                        best_v = cand;
                        best_pk = pk;
                    }
                }
                if best_v > NEG_INF * 0.5 {
                    let idx = cur_off + nk * l_min + d_next;
                    dp[idx] = best_v + em[nk];
                    bp_k[idx] = best_pk as i32;
                    bp_d[idx] = d_prev as i32;
                }
            }
        }

        // 3. Stay in same signature class at saturated dwell d = l_min - 1 -> l_min - 1
        for nk in 0..24 {
            let mut best_sk = 0usize;
            let mut best_sv = NEG_INF;
            for pk in 0..24 {
                let cand = dp[prev_off + pk * l_min + (l_min - 1)] + same_pen[pk][nk];
                if cand > best_sv {
                    best_sv = cand;
                    best_sk = pk;
                }
            }
            let idx = cur_off + nk * l_min + (l_min - 1);
            if best_sv > NEG_INF * 0.5 && (best_sv + em[nk]) >= dp[idx] {
                dp[idx] = best_sv + em[nk];
                bp_k[idx] = best_sk as i32;
                bp_d[idx] = (l_min - 1) as i32;
            }
        }
    }

    // End-of-piece constraint: final segment must have reached full dwell (d = l_min - 1)
    let last_off = (n_bars - 1) * stride_t;
    let mut best_end_k = 0usize;
    let mut best_end_v = NEG_INF;
    for k in 0..24 {
        let v = dp[last_off + k * l_min + (l_min - 1)];
        if v > best_end_v {
            best_end_v = v;
            best_end_k = k;
        }
    }
    if best_end_v <= NEG_INF * 0.5 {
        return single_key_result(&emissions);
    }

    let mut path_k = vec![0usize; n_bars];
    let mut cur_k = best_end_k;
    let mut cur_d = l_min - 1;
    for t in (0..n_bars).rev() {
        path_k[t] = cur_k;
        if t > 0 {
            let idx = t * stride_t + cur_k * l_min + cur_d;
            let pk = bp_k[idx];
            let pd = bp_d[idx];
            if pk < 0 || pd < 0 {
                return single_key_result(&emissions);
            }
            cur_k = pk as usize;
            cur_d = pd as usize;
        }
    }

    // Merge contiguous bars sharing the same signature pitch-class collection
    #[derive(Clone)]
    struct SigRun {
        start: usize,
        end: usize,
        sig_class: usize,
        open_mode: &'static str,
        info_count: usize,
    }
    let mut runs: Vec<SigRun> = Vec::new();
    for (b, &k) in path_k.iter().enumerate() {
        let sc = KEY_STATES[k].sig_class;
        let mode_b = KEY_STATES[k].mode_str();
        let inf_b = usize::from(bar_informative[b]);
        if let Some(last) = runs.last_mut() {
            if last.sig_class == sc {
                last.end = b + 1;
                last.info_count += inf_b;
                continue;
            }
        }
        runs.push(SigRun {
            start: b,
            end: b + 1,
            sig_class: sc,
            open_mode: mode_b,
            info_count: inf_b,
        });
    }

    // Drop/merge any run with insufficient informative bars
    while runs.len() > 1 {
        let Some(weak_idx) = runs.iter().position(|r| r.info_count < 2) else {
            break;
        };
        if weak_idx > 0 {
            let weak = runs.remove(weak_idx);
            runs[weak_idx - 1].end = weak.end;
            runs[weak_idx - 1].info_count += weak.info_count;
        } else {
            let weak = runs.remove(0);
            runs[0].start = weak.start;
            runs[0].info_count += weak.info_count;
        }
    }

    if runs.len() <= 1 {
        return single_key_result(&emissions);
    }

    // Resolve written fifths per run
    let init_ref = cfg
        .initial_key
        .as_ref()
        .map(|(kf, km)| (*kf, km.as_str()));
    let mut resolved: Vec<KeySegment> = Vec::new();
    for (idx, r) in runs.iter().enumerate() {
        let mut nbr_f: Option<i32> = None;
        if let Some(prev) = resolved.last() {
            nbr_f = Some(prev.fifths);
        } else if idx + 1 < runs.len() {
            let nxt_sc = runs[idx + 1].sig_class;
            if nxt_sc != 6 {
                nbr_f = Some(SIG_CLASS_TO_FIFTHS_STD[nxt_sc]);
            }
        }
        let fifths_r = resolve_written_fifths(r.sig_class, r.open_mode, init_ref, nbr_f);
        if let Some(last) = resolved.last_mut() {
            if last.fifths == fifths_r {
                last.end_bar = r.end;
                continue;
            }
        }
        resolved.push(KeySegment {
            start_bar: r.start,
            end_bar: r.end,
            fifths: fifths_r,
            mode: r.open_mode.to_string(),
        });
    }

    if resolved.len() <= 1 {
        return single_key_result(&emissions);
    }

    // Reject chromatic / harmonically ambiguous late-piece codas (< 2 * L in final 25% of piece)
    if resolved.len() > 1 {
        let last = resolved.last().unwrap().clone();
        let mut active_last: BTreeSet<usize> = BTreeSet::new();
        let mut tail_notes: Vec<KeyNoteSummary> = Vec::new();
        for &nt in notes {
            let b = (nt.measure - 1).max(0).min(n_bars as i32 - 1) as usize;
            if last.start_bar <= b && b < last.end_bar {
                tail_notes.push(nt);
                if !nt.is_grace {
                    active_last.insert(b);
                }
            }
        }
        let active_last_bars = active_last.len();
        let tail_thresh = l_min.max((0.75 * (n_bars as f64)) as usize);
        if active_last_bars < 2 * l_min
            && last.start_bar >= tail_thresh
            && !tail_notes.is_empty()
            && !is_clear_coda_key(
                &tail_notes,
                last.fifths,
                &last.mode,
                resolved[resolved.len() - 2].fifths,
                active_last_bars < l_min,
            )
        {
            resolved.pop();
            resolved.last_mut().unwrap().end_bar = last.end_bar;
        }
    }

    resolved
}

/// Map each `QuantizedNote` to its active measure's key signature `fifths`.
pub fn key_fifths_for_notes(
    notes: &[QuantizedNote],
    key_segments: &[KeySegment],
    default_fifths: i32,
) -> Vec<i32> {
    let measures: Vec<i32> = notes.iter().map(|nt| nt.measure).collect();
    key_fifths_for_measures(&measures, key_segments, default_fifths)
}

/// Map each 1-based measure index to its active key signature `fifths`.
pub fn key_fifths_for_measures(
    measures: &[i32],
    key_segments: &[KeySegment],
    default_fifths: i32,
) -> Vec<i32> {
    if measures.is_empty() {
        return Vec::new();
    }
    if key_segments.is_empty() {
        return vec![default_fifths; measures.len()];
    }
    let fallback_f = key_segments.last().unwrap().fifths;
    let mut out = Vec::with_capacity(measures.len());
    for &m in measures {
        let b0 = (m - 1).max(0) as usize;
        let mut kf = fallback_f;
        for seg in key_segments {
            if seg.start_bar <= b0 && b0 < seg.end_bar {
                kf = seg.fifths;
                break;
            }
        }
        out.push(kf);
    }
    out
}

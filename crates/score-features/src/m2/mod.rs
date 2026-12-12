//! Beat-conditioned 512-note feature encoder and grid input extraction for Model 2.

use std::collections::HashMap;
use std::f64::consts::PI;

use score_domain::numeric::{argsort_stable_f64, round_ties_even, searchsorted_right};
use score_domain::vocabulary::{M2_PASS1_DIM, NUM_PULSE_GROUPINGS};
use score_domain::{BeatGridV2, NoteEvent, PedalInterval, ScoreError, ScoreResult};

use crate::MatrixF32;

/// BeatGridV2 conditioning arrays aligned with a sequence of notes.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteGridInputs {
    pub beat_positions: Vec<f64>,
    pub beat_in_bar: Vec<f64>,
    pub local_ibis: Vec<f64>,
    pub pulse_grouping_ids: Vec<i32>,
    pub quarters_per_beat: Vec<f64>,
    pub grid_confidence: Vec<f64>,
}

/// Static `[window_size, 64]` Model 2 Pass-1 features + `[window_size]` validity mask.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteWindowFeatures {
    pub features: MatrixF32,
    pub mask: Vec<f32>,
}

/// Extract per-note BeatGridV2 conditioning arrays aligned with `notes`.
pub fn extract_note_grid_inputs(notes: &[NoteEvent], grid: &BeatGridV2) -> NoteGridInputs {
    let n = notes.len();
    if n == 0 {
        return NoteGridInputs {
            beat_positions: Vec::new(),
            beat_in_bar: Vec::new(),
            local_ibis: Vec::new(),
            pulse_grouping_ids: Vec::new(),
            quarters_per_beat: Vec::new(),
            grid_confidence: Vec::new(),
        };
    }

    let beats = &grid.beats_sec;
    let nb = beats.len();
    let mut b_pos = Vec::with_capacity(n);
    let mut ibis = Vec::with_capacity(n);

    if nb == 0 {
        let ibi0 = 60.0 / grid.tempo_bpm_median.max(1e-3);
        for nt in notes {
            b_pos.push(nt.onset_sec / ibi0);
            ibis.push(ibi0);
        }
    } else if nb == 1 {
        let ibi0 = 60.0 / grid.tempo_bpm_median.max(1e-3);
        for nt in notes {
            b_pos.push((nt.onset_sec - beats[0]) / ibi0);
            ibis.push(ibi0);
        }
    } else {
        let dt0 = (beats[1] - beats[0]).max(1e-4);
        let dtn = (beats[nb - 1] - beats[nb - 2]).max(1e-4);
        for nt in notes {
            let on = nt.onset_sec;
            if on <= beats[0] {
                b_pos.push((on - beats[0]) / dt0);
                ibis.push(dt0);
            } else if on >= beats[nb - 1] {
                b_pos.push(((nb - 1) as f64) + (on - beats[nb - 1]) / dtn);
                ibis.push(dtn);
            } else {
                let idx = searchsorted_right(beats, on).saturating_sub(1).min(nb - 2);
                let d0 = (beats[idx + 1] - beats[idx]).max(1e-4);
                b_pos.push((idx as f64) + (on - beats[idx]) / d0);
                ibis.push(d0);
            }
        }
    }

    let db_arr: Vec<f64> = if grid.downbeat_indices.is_empty() {
        vec![0.0]
    } else {
        grid.downbeat_indices.iter().map(|&i| i as f64).collect()
    };
    let num_bars = db_arr.len();
    let seg0 = grid.segment_at_beat(0);
    let mut bar_g = vec![seg0.pulse_grouping_id as i32; num_bars.max(1)];
    let mut bar_qpb = vec![seg0.quarters_per_beat; num_bars.max(1)];
    for seg in &grid.metre_segments {
        let lo_b = seg.start_bar.max(0) as usize;
        let hi_b = (seg.end_bar.max(0) as usize).min(num_bars);
        if hi_b > lo_b {
            bar_g[lo_b..hi_b].fill(seg.pulse_grouping_id as i32);
            bar_qpb[lo_b..hi_b].fill(seg.quarters_per_beat);
        }
    }

    let mut bib = Vec::with_capacity(n);
    let mut g_ids = Vec::with_capacity(n);
    let mut qpbs = Vec::with_capacity(n);
    let bpb0 = seg0.beats_per_bar().max(1) as f64;
    for &bp in &b_pos {
        let bar_idx = (searchsorted_right(&db_arr, bp + 1e-6) as isize) - 1;
        if bar_idx < 0 {
            bib.push((bp - db_arr[0]).rem_euclid(bpb0));
            g_ids.push(seg0.pulse_grouping_id as i32);
            qpbs.push(seg0.quarters_per_beat);
        } else {
            let b_cl = (bar_idx as usize).min(num_bars - 1);
            bib.push((bp - db_arr[b_cl]).max(0.0));
            g_ids.push(bar_g[b_cl]);
            qpbs.push(bar_qpb[b_cl]);
        }
    }

    let confs = if !grid.beat_confidences.is_empty() {
        let max_ci = (grid.beat_confidences.len() - 1) as isize;
        b_pos
            .iter()
            .map(|&bp| {
                let bi = (round_ties_even(bp) as isize).clamp(0, max_ci) as usize;
                grid.beat_confidences[bi]
            })
            .collect()
    } else {
        vec![0.8; n]
    };

    NoteGridInputs {
        beat_positions: b_pos,
        beat_in_bar: bib,
        local_ibis: ibis,
        pulse_grouping_ids: g_ids,
        quarters_per_beat: qpbs,
        grid_confidence: confs,
    }
}

/// Encode up to `window_size` sorted notes into static `[window_size, 64]` features and mask.
#[allow(clippy::too_many_arguments)]
pub fn encode_note_window_features(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    beat_positions: &[f64],
    beat_in_bar: &[f64],
    local_ibis: &[f64],
    pulse_grouping_ids: &[i32],
    quarters_per_beat: &[f64],
    grid_confidence: &[f64],
    offset_semantics: f64,
    window_size: usize,
) -> ScoreResult<NoteWindowFeatures> {
    let n = notes.len().min(window_size);
    let mut feats = MatrixF32::zeros(window_size, M2_PASS1_DIM);
    let mut mask = vec![0.0_f32; window_size];
    if n == 0 {
        return Ok(NoteWindowFeatures {
            features: feats,
            mask,
        });
    }

    if beat_positions.len() < n
        || beat_in_bar.len() < n
        || local_ibis.len() < n
        || pulse_grouping_ids.len() < n
        || quarters_per_beat.len() < n
        || grid_confidence.len() < n
    {
        return Err(ScoreError::InvalidArgument(format!(
            "conditioning arrays must have length >= {n} (got {}, {}, {}, {}, {}, {})",
            beat_positions.len(),
            beat_in_bar.len(),
            local_ibis.len(),
            pulse_grouping_ids.len(),
            quarters_per_beat.len(),
            grid_confidence.len()
        )));
    }

    mask[..n].fill(1.0);

    let mut pitches = Vec::with_capacity(n);
    let mut pitches_i = Vec::with_capacity(n);
    let mut onsets = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    let mut durs = Vec::with_capacity(n);
    let mut vels = Vec::with_capacity(n);
    let mut max_offset = f32::NEG_INFINITY;

    let mut vel_sum = 0.0_f64;
    for nt in &notes[..n] {
        let p_i = nt.pitch;
        let p_f = p_i as f32;
        let on = nt.onset_sec as f32;
        let off = nt.offset_sec as f32;
        let dur = (off - on).max(0.01_f32);
        let vel = (nt.velocity as f32).clamp(1.0_f32, 127.0_f32) / 127.0_f32;

        pitches.push(p_f);
        pitches_i.push(p_i);
        onsets.push(on);
        offsets.push(off);
        durs.push(dur);
        vels.push(vel);
        vel_sum += vel as f64;

        if off.is_nan() || max_offset.is_nan() {
            max_offset = f32::NAN;
        } else if off > max_offset {
            max_offset = off;
        }
    }

    let vel_mean_f64 = vel_sum / (n as f64);
    let vel_mean = vel_mean_f64 as f32;
    let mut var_sum = 0.0_f64;
    for &v in &vels {
        let d = (v as f64) - vel_mean_f64;
        var_sum += d * d;
    }
    let vel_std = ((var_sum / (n as f64)).sqrt() as f32) + 0.05_f32;

    // Cluster simultaneous notes (<= 35 ms) for chord size & rank
    let mut chord_size = vec![1.0_f32; n];
    let mut chord_rank = vec![0.5_f32; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        let on_i = onsets[i] as f64;
        while j < n && ((onsets[j] as f64) - on_i) <= 0.035 {
            j += 1;
        }
        let cnt = j - i;
        if cnt > 1 {
            let sub_pitches: Vec<f64> = pitches[i..j].iter().map(|&p| p as f64).collect();
            let sub_order = argsort_stable_f64(&sub_pitches);
            let cnt_f = cnt as f32;
            let denom = (cnt - 1) as f32;
            chord_size[i..j].fill(cnt_f);
            for (rank_idx, &sub_off) in sub_order.iter().enumerate() {
                chord_rank[i + sub_off] = (rank_idx as f32) / denom;
            }
        }
        i = j;
    }

    // Next same-pitch gap
    let mut next_same_pitch = vec![4.0_f32; n];
    let mut last_seen: HashMap<i32, usize> = HashMap::new();
    for idx in (0..n).rev() {
        let p_int = pitches_i[idx];
        if let Some(&nxt) = last_seen.get(&p_int) {
            let gap = (onsets[nxt] as f64) - (onsets[idx] as f64);
            next_same_pitch[idx] = if gap > 0.0 { gap as f32 } else { 0.0 };
        }
        last_seen.insert(p_int, idx);
    }

    // Local pedal interaction
    let mut on_ped = vec![0.0_f32; n];
    let mut off_ped = vec![0.0_f32; n];
    let mut ped_ov = vec![0.0_f32; n];
    let mut dist_ped_rel = vec![2.0_f32; n];
    if !pedals.is_empty() {
        let t_min = (onsets[0] as f64) - 5.0;
        let t_max = (max_offset as f64) + 5.0;
        let loc_p: Vec<(f32, f32)> = pedals
            .iter()
            .filter(|p| p.offset_sec >= t_min && p.onset_sec <= t_max)
            .map(|p| (p.onset_sec as f32, p.offset_sec as f32))
            .collect();
        if !loc_p.is_empty() {
            for idx in 0..n {
                let on_c = onsets[idx];
                let off_c = offsets[idx];
                let mut ov_sum = 0.0_f32;
                let mut any_on = false;
                let mut any_off = false;
                let mut min_dist = f32::INFINITY;
                for &(pon, poff) in &loc_p {
                    let ov = (off_c.min(poff) - on_c.max(pon)).max(0.0_f32);
                    ov_sum += ov;
                    if pon - 0.04_f32 <= on_c && on_c <= poff + 0.04_f32 {
                        any_on = true;
                    }
                    if pon - 0.05_f32 <= off_c && off_c <= poff + 0.06_f32 {
                        any_off = true;
                    }
                    let d = (off_c - poff).abs();
                    if d < min_dist {
                        min_dist = d;
                    }
                }
                ped_ov[idx] = (ov_sum / durs[idx].max(0.02_f32)).min(1.0_f32);
                on_ped[idx] = if any_on { 1.0 } else { 0.0 };
                off_ped[idx] = if any_off { 1.0 } else { 0.0 };
                dist_ped_rel[idx] = min_dist;
            }
        } else {
            dist_ped_rel.fill(4.0);
        }
    }

    let sem_f32 = offset_semantics as f32;
    let win_f32 = window_size as f32;

    for idx in 0..n {
        let ioi_prev = if idx == 0 {
            0.5_f32
        } else {
            (onsets[idx] - onsets[idx - 1]).max(0.0_f32)
        };
        let ioi_next = if idx + 1 >= n {
            0.5_f32
        } else {
            (onsets[idx + 1] - onsets[idx]).max(0.0_f32)
        };
        let dp_prev = if idx == 0 {
            0.0_f32
        } else {
            ((pitches[idx] - pitches[idx - 1]) / 24.0_f32).clamp(-2.0_f32, 2.0_f32)
        };
        let dp_next = if idx + 1 >= n {
            0.0_f32
        } else {
            ((pitches[idx + 1] - pitches[idx]) / 24.0_f32).clamp(-2.0_f32, 2.0_f32)
        };

        let b_pos = beat_positions[idx];
        let b_frac = b_pos - b_pos.floor();
        let b_near = b_pos - round_ties_even(b_pos);
        let d_half = b_frac
            .abs()
            .min((b_frac - 0.5).abs())
            .min((b_frac - 1.0).abs());
        let d_third = b_frac
            .abs()
            .min((b_frac - 1.0 / 3.0).abs())
            .min((b_frac - 2.0 / 3.0).abs())
            .min((b_frac - 1.0).abs());

        let bib = beat_in_bar[idx] as f32;
        let ibi = (local_ibis[idx] as f32).max(0.12_f32);
        let qpb = (quarters_per_beat[idx] as f32).max(0.25_f32);
        let g_id = pulse_grouping_ids[idx];
        let conf = grid_confidence[idx] as f32;

        let pit_f = pitches[idx];
        let pit_i = pitches_i[idx];
        let row = feats.row_mut(idx);

        // 0..15: pitch & velocity
        row[0] = (pit_f - 21.0_f32) / 87.0_f32;
        row[1 + (pit_i.rem_euclid(12) as usize)] = 1.0;
        row[13] = ((pit_i.div_euclid(12) - 1) as f32) / 8.0_f32;
        row[14] = vels[idx];
        row[15] = ((vels[idx] - vel_mean) / vel_std).clamp(-3.0_f32, 3.0_f32) / 3.0_f32;

        // 16..26: local rhythmic & chord context
        row[16] = ioi_prev.ln_1p();
        row[17] = ioi_next.ln_1p();
        row[18] = durs[idx].ln_1p();
        row[19] = next_same_pitch[idx].ln_1p();
        row[20] = chord_size[idx].ln_1p() / 2.5_f32;
        row[21] = chord_rank[idx];
        row[22] = dp_prev;
        row[23] = dp_next;
        row[24] = sem_f32;
        row[25] = (durs[idx] / ibi).ln_1p();
        row[26] = (ioi_next / ibi).ln_1p();

        // 27..30: pedal context
        row[27] = on_ped[idx];
        row[28] = off_ped[idx];
        row[29] = ped_ov[idx];
        row[30] = dist_ped_rel[idx].min(4.0_f32).ln_1p();

        // 31..46: BeatGrid v2 conditioning
        let ang = (2.0 * PI) * b_frac;
        row[31] = ang.sin() as f32;
        row[32] = ang.cos() as f32;
        row[33] = b_near as f32;
        row[34] = d_half as f32;
        row[35] = d_third as f32;
        row[36] = (bib / 8.0_f32).min(1.0_f32);
        let bib_int = ((bib + 1e-4_f32).floor() as i32).clamp(0, 7) as usize;
        row[37 + bib_int] = 1.0;
        row[45] = (ibi / 0.625_f32).log2();
        row[46] = qpb.log2();

        // 47..56: pulse grouping one-hot (10)
        if g_id >= 0 && (g_id as usize) < NUM_PULSE_GROUPINGS {
            row[47 + (g_id as usize)] = 1.0;
        }

        // 57..63: grid confidence & bar-relative cues
        row[57] = conf;
        row[58] = if bib < 0.25_f32 { 1.0 } else { 0.0 };
        row[59] = (idx as f32) / win_f32;
        row[60] = (ioi_prev / ibi).ln_1p();
        row[61] = if pit_f < 55.0_f32 { 1.0 } else { 0.0 };
        row[62] = if pit_f >= 64.0_f32 { 1.0 } else { 0.0 };
        row[63] = if on_ped[idx] > 0.5_f32 && off_ped[idx] > 0.5_f32 {
            1.0
        } else {
            0.0
        };
    }

    feats.normalize_neg_zero();
    Ok(NoteWindowFeatures {
        features: feats,
        mask,
    })
}

/// Convenience encoder taking a `BeatGridV2` directly (for Rust callers without Python).
pub fn encode_note_window_features_for_grid(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    grid: &BeatGridV2,
    offset_semantics: f64,
    window_size: usize,
) -> ScoreResult<NoteWindowFeatures> {
    let n = notes.len().min(window_size);
    let sub_notes = &notes[..n];
    let inputs = extract_note_grid_inputs(sub_notes, grid);
    encode_note_window_features(
        sub_notes,
        pedals,
        &inputs.beat_positions,
        &inputs.beat_in_bar,
        &inputs.local_ibis,
        &inputs.pulse_grouping_ids,
        &inputs.quarters_per_beat,
        &inputs.grid_confidence,
        offset_semantics,
        window_size,
    )
}

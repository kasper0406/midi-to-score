//! Rhythm quantisation, Viterbi subdivision search, and sustain-pedal-aware note-value estimation.

use std::collections::{BTreeMap, HashMap};

use score_domain::events::{NoteEvent, PedalInterval, QuantizedNote, TimeSignature};
use score_domain::grid::legacy_sec_to_beat;
use score_domain::numeric::{argmin_first_f64, cmp_f64_numpy, round_ties_even};

/// Divisions per quarter note used throughout quantization and MusicXML export.
pub const DIVISIONS_PER_QUARTER: i32 = 24;

const SIMPLE_DURATIONS_Q: [f64; 10] = [
    0.125, // 32nd
    0.25,  // 16th
    0.375, // dotted 16th
    0.5,   // eighth
    0.75,  // dotted eighth
    1.0,   // quarter
    1.5,   // dotted quarter
    2.0,   // half
    3.0,   // dotted half
    4.0,   // whole
];

const TRIPLET_DURATIONS_Q: [f64; 3] = [
    1.0 / 6.0, // triplet 16th
    1.0 / 3.0, // triplet eighth
    2.0 / 3.0, // triplet quarter
];

const SIMPLE_GRIDS: [i32; 6] = [1, 2, 3, 4, 6, 8];
const SIMPLE_GRID_COMPLEXITY: [f64; 6] = [0.000, 0.003, 0.010, 0.007, 0.013, 0.014];

const COMPOUND_GRIDS: [i32; 3] = [1, 3, 6];
const COMPOUND_GRID_COMPLEXITY: [f64; 3] = [0.000, 0.004, 0.010];

fn offset_is_under_pedal(offset_sec: f64, pedals: &[PedalInterval], tol: f64) -> bool {
    pedals
        .iter()
        .any(|p| p.onset_sec - tol <= offset_sec && offset_sec <= p.offset_sec + tol)
}

#[inline]
fn is_ternary(g: i32) -> bool {
    g == 3 || g == 6
}

/// Select the simplest subdivision grid per beat using Viterbi DP.
pub fn choose_subdivisions_per_beat(
    beat_fractions: &BTreeMap<usize, Vec<f64>>,
    num_beats: usize,
    is_compound: bool,
    switch_penalty: f64,
) -> Vec<i32> {
    if num_beats == 0 {
        return Vec::new();
    }

    let (grids, comp): (&[i32], &[f64]) = if is_compound {
        (&COMPOUND_GRIDS, &COMPOUND_GRID_COMPLEXITY)
    } else {
        (&SIMPLE_GRIDS, &SIMPLE_GRID_COMPLEXITY)
    };
    let g_count = grids.len();

    let mut dp = vec![1e18_f64; num_beats * g_count];
    let mut back = vec![0usize; num_beats * g_count];

    for b in 0..num_beats {
        let fracs = beat_fractions.get(&b).map(Vec::as_slice).unwrap_or(&[]);
        for (gi, &g) in grids.iter().enumerate() {
            let err = if !fracs.is_empty() {
                let gf = g as f64;
                let s: f64 = fracs
                    .iter()
                    .map(|&u| {
                        let d = u - round_ties_even(u * gf) / gf;
                        d * d
                    })
                    .sum();
                s / (fracs.len() as f64)
            } else {
                0.0
            };
            let emit = err + comp[gi];
            if b == 0 {
                dp[gi] = emit;
            } else {
                let mut best_val = 1e18_f64;
                let mut best_p = 0usize;
                for (pgi, &pg) in grids.iter().enumerate() {
                    let sw = if pg == g {
                        0.0
                    } else if is_ternary(pg) != is_ternary(g) {
                        switch_penalty * 1.5
                    } else {
                        switch_penalty * 0.35
                    };
                    let val = dp[(b - 1) * g_count + pgi] + emit + sw;
                    if val < best_val {
                        best_val = val;
                        best_p = pgi;
                    }
                }
                dp[b * g_count + gi] = best_val;
                back[b * g_count + gi] = best_p;
            }
        }
    }

    let mut chosen_idx = vec![0usize; num_beats];
    let last_row = &dp[(num_beats - 1) * g_count..num_beats * g_count];
    chosen_idx[num_beats - 1] = argmin_first_f64(last_row).unwrap_or(0);
    for b in (1..num_beats).rev() {
        chosen_idx[b - 1] = back[b * g_count + chosen_idx[b]];
    }
    chosen_idx.into_iter().map(|i| grids[i]).collect()
}

/// Snap a positive quarter-note duration to the closest legal musical duration.
pub fn snap_duration_quarter(target_q: f64, allow_triplets: bool, max_q: f64) -> f64 {
    let cap = (max_q + 1e-4).max(0.125);
    let mut cands: Vec<(f64, f64)> = Vec::with_capacity(13);
    for &d in &SIMPLE_DURATIONS_Q {
        if d <= cap {
            let simp = if d == 0.375 || d == 0.75 || d == 1.5 || d == 3.0 {
                0.03
            } else {
                0.0
            };
            cands.push((d, simp));
        }
    }
    if allow_triplets {
        for &d in &TRIPLET_DURATIONS_Q {
            if d <= cap {
                cands.push((d, 0.06));
            }
        }
    }
    if cands.is_empty() {
        cands.push((0.125, 0.0));
    }

    let t = target_q.max(0.08);
    let mut best_d = cands[0].0;
    let mut best_cost = 1e18_f64;
    for (d, simplicity) in cands {
        let log_err = (t / d).ln().abs();
        let cost = log_err + simplicity;
        if cost < best_cost {
            best_cost = cost;
            best_d = d;
        }
    }
    best_d
}

/// Quantize note onsets and sustain-pedal-aware durations onto the estimated beat grid.
pub fn quantize_notes(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    beats_sec: &[f64],
    tempo_bpm_median: f64,
    time_signature: TimeSignature,
    pickup_beats: usize,
    staves: &[i32],
    chord_tol_sec: f64,
    chord_tol_beats: f64,
) -> Vec<QuantizedNote> {
    let n = notes.len();
    if n == 0 {
        return Vec::new();
    }

    let bpb = time_signature.beats_per_bar();
    let qpb = time_signature.quarters_per_beat();
    let pickup = pickup_beats as f64;
    let max_bar_q = time_signature.quarters_per_bar();
    let is_compound = time_signature.is_compound();

    let raw_on_b: Vec<f64> = notes
        .iter()
        .map(|nt| legacy_sec_to_beat(beats_sec, tempo_bpm_median, nt.onset_sec))
        .collect();
    let raw_off_b: Vec<f64> = notes
        .iter()
        .map(|nt| legacy_sec_to_beat(beats_sec, tempo_bpm_median, nt.offset_sec))
        .collect();

    let min_b = raw_on_b.iter().copied().fold(f64::INFINITY, f64::min);
    let beat_offset = if min_b < -0.25 { -min_b.floor() } else { 0.0 };

    let adj_on_b: Vec<f64> = raw_on_b.iter().map(|&b| (b + beat_offset).max(0.0)).collect();
    let adj_off_b: Vec<f64> = (0..n)
        .map(|i| (raw_off_b[i] + beat_offset).max(adj_on_b[i] + 0.05))
        .collect();

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        cmp_f64_numpy(notes[a].onset_sec, notes[b].onset_sec)
            .then_with(|| notes[a].pitch.cmp(&notes[b].pitch))
    });

    let mut clusters: Vec<Vec<usize>> = vec![vec![order[0]]];
    let mut anchor_sec = notes[order[0]].onset_sec;
    let mut anchor_b = adj_on_b[order[0]];
    for &idx in &order[1..] {
        if (notes[idx].onset_sec - anchor_sec <= chord_tol_sec)
            || (adj_on_b[idx] - anchor_b <= chord_tol_beats
                && notes[idx].onset_sec - anchor_sec <= 0.065)
        {
            clusters.last_mut().unwrap().push(idx);
        } else {
            clusters.push(vec![idx]);
            anchor_sec = notes[idx].onset_sec;
            anchor_b = adj_on_b[idx];
        }
    }

    let mut cluster_on_b: Vec<f64> = Vec::with_capacity(clusters.len());
    for cl in &clusters {
        let mut wsum = 0.0f64;
        let mut cb_sum = 0.0f64;
        for &i in cl {
            let wi = (notes[i].velocity as f64).max(1.0);
            wsum += wi;
            cb_sum += wi * adj_on_b[i];
        }
        cluster_on_b.push(cb_sum / wsum);
    }

    let max_cb = cluster_on_b.iter().copied().fold(0.0f64, f64::max);
    let max_beat_idx = (max_cb.floor() as isize + 2).max(1) as usize;
    let mut beat_fracs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for &cb in &cluster_on_b {
        let bi = cb.floor() as usize;
        let frac = cb - (bi as f64);
        if 0.04 < frac && frac < 0.96 {
            beat_fracs.entry(bi).or_default().push(frac);
        }
    }

    let subdiv_per_beat = choose_subdivisions_per_beat(&beat_fracs, max_beat_idx, is_compound, 0.009);

    let mut note_q_on_b = vec![0.0f64; n];
    let mut note_subdiv = vec![1i32; n];
    for (cl, &cb) in clusters.iter().zip(cluster_on_b.iter()) {
        let bi = (cb.floor() as isize)
            .clamp(0, (subdiv_per_beat.len() - 1) as isize) as usize;
        let g = subdiv_per_beat[bi];
        let gf = g as f64;
        let frac = cb - (bi as f64);
        let snapped = (bi as f64) + round_ties_even(frac * gf) / gf;
        for &idx in cl {
            note_q_on_b[idx] = snapped;
            note_subdiv[idx] = g;
        }
    }

    let mut by_pitch: HashMap<i32, Vec<usize>> = HashMap::new();
    let mut by_staff: HashMap<i32, Vec<usize>> = HashMap::new();
    for &idx in &order {
        by_pitch.entry(notes[idx].pitch).or_default().push(idx);
        by_staff.entry(staves[idx]).or_default().push(idx);
    }

    let mut next_same_pitch_b: HashMap<usize, f64> = HashMap::new();
    for p_idxs in by_pitch.values_mut() {
        p_idxs.sort_by(|&a, &b| {
            cmp_f64_numpy(note_q_on_b[a], note_q_on_b[b])
                .then_with(|| cmp_f64_numpy(notes[a].onset_sec, notes[b].onset_sec))
        });
        for k in 0..p_idxs.len().saturating_sub(1) {
            let cur_i = p_idxs[k];
            let nxt_i = p_idxs[k + 1];
            if note_q_on_b[nxt_i] > note_q_on_b[cur_i] + 1e-4 {
                next_same_pitch_b.insert(cur_i, note_q_on_b[nxt_i]);
            }
        }
    }

    let mut next_same_staff_b: HashMap<usize, f64> = HashMap::new();
    let mut next_bass_b: HashMap<usize, f64> = HashMap::new();
    for (&st, s_idxs) in &by_staff {
        let mut onset_groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for &i in s_idxs {
            let key = round_ties_even(note_q_on_b[i] * 48.0) as i64;
            onset_groups.entry(key).or_default().push(i);
        }
        let sorted_keys: Vec<i64> = onset_groups.keys().copied().collect();
        let sorted_beats: Vec<f64> = sorted_keys.iter().map(|&k| (k as f64) / 48.0).collect();
        for (pos, &k) in sorted_keys.iter().enumerate() {
            if let Some(&nxt_b) = sorted_beats.get(pos + 1) {
                for &i in &onset_groups[&k] {
                    next_same_staff_b.insert(i, nxt_b);
                }
            }
        }
        if st == 2 {
            let mut bass_events: Vec<(f64, usize)> = s_idxs
                .iter()
                .copied()
                .filter(|&i| notes[i].pitch <= 52)
                .map(|i| (note_q_on_b[i], i))
                .collect();
            bass_events.sort_by(|a, b| cmp_f64_numpy(a.0, b.0));
            for (pos, &(b_val, i)) in bass_events.iter().enumerate() {
                for &(nxt_b, _j) in &bass_events[(pos + 1)..] {
                    if nxt_b > b_val + 0.12 {
                        next_bass_b.insert(i, nxt_b);
                        break;
                    }
                }
            }
        }
    }

    let mut qnotes = Vec::with_capacity(n);
    for &i in &order {
        let nt = &notes[i];
        let q_on_b = note_q_on_b[i];
        let g = note_subdiv[i];
        let under_ped = offset_is_under_pedal(nt.offset_sec, pedals, 0.07);

        let raw_dur_q = ((adj_off_b[i] - adj_on_b[i]) * qpb).max(0.06);
        let same_pitch_cap_q = next_same_pitch_b
            .get(&i)
            .map_or(max_bar_q * 2.0, |&nb| ((nb - q_on_b) * qpb).max(0.125));
        let ioi_staff_q = next_same_staff_b
            .get(&i)
            .map(|&nb| ((nb - q_on_b) * qpb).max(0.125));

        let target_q = if !under_ped {
            let mut t = raw_dur_q.min(same_pitch_cap_q);
            if let Some(ioi_q) = ioi_staff_q {
                if 0.65 * ioi_q <= t && t <= 1.15 * ioi_q {
                    t = 0.5 * t + 0.5 * ioi_q;
                }
            }
            t
        } else if staves[i] == 2 && nt.pitch <= 52 && next_bass_b.contains_key(&i) {
            let bass_ioi_q = ((next_bass_b[&i] - q_on_b) * qpb).max(0.25);
            raw_dur_q
                .min(same_pitch_cap_q)
                .min(bass_ioi_q)
                .min(max_bar_q)
        } else if let Some(ioi_q) = ioi_staff_q {
            raw_dur_q.min(same_pitch_cap_q).min(ioi_q)
        } else {
            raw_dur_q.min(same_pitch_cap_q).min(max_bar_q)
        };

        let allow_trip = (g == 3 || g == 6) && !is_compound;
        let q_dur_q = snap_duration_quarter(
            target_q,
            allow_trip,
            same_pitch_cap_q.min(max_bar_q * 2.0),
        );
        let q_dur_b = q_dur_q / qpb;
        let q_on_q = q_on_b * qpb;

        let (measure, beat_in_m) = if pickup > 0.0 && q_on_b < pickup - 1e-5 {
            (0, q_on_b)
        } else {
            let rel_b = q_on_b - pickup;
            let m = 1 + ((rel_b + 1e-5) / (bpb as f64)).floor() as i32;
            let bim = (rel_b - ((m - 1) * bpb) as f64).max(0.0);
            (m, bim)
        };

        qnotes.push(QuantizedNote {
            note_id: nt.note_id.clone(),
            pitch: nt.pitch,
            onset_sec: nt.onset_sec,
            offset_sec: nt.offset_sec,
            velocity: nt.velocity,
            onset_beat: q_on_b,
            duration_beat: q_dur_b,
            onset_quarter: q_on_q,
            duration_quarter: q_dur_q,
            measure,
            beat_in_measure: beat_in_m,
            subdivision: g,
            staff: staves[i],
            voice: 1,
            step: "C".to_string(),
            alter: 0,
            octave: 4,
            is_grace: false,
            is_staccato: false,
            under_pedal: under_ped,
        });
    }

    qnotes
}

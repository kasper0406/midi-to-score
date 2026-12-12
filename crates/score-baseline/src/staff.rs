//! Cost-based two-staff (LH / RH) separation using global Viterbi dynamic programming.

use score_domain::events::NoteEvent;
use score_domain::numeric::{argmin_first_f64, cmp_f64_numpy};

fn cluster_by_onset(notes: &[NoteEvent], cluster_tol_sec: f64) -> Vec<Vec<usize>> {
    if notes.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..notes.len()).collect();
    order.sort_by(|&a, &b| {
        cmp_f64_numpy(notes[a].onset_sec, notes[b].onset_sec)
            .then_with(|| notes[a].pitch.cmp(&notes[b].pitch))
    });

    let mut clusters: Vec<Vec<usize>> = vec![vec![order[0]]];
    let mut anchor_t = notes[order[0]].onset_sec;
    for &idx in &order[1..] {
        let t = notes[idx].onset_sec;
        if t - anchor_t <= cluster_tol_sec {
            clusters.last_mut().unwrap().push(idx);
        } else {
            clusters.push(vec![idx]);
            anchor_t = t;
        }
    }
    for cl in &mut clusters {
        cl.sort_by(|&a, &b| notes[a].pitch.cmp(&notes[b].pitch));
    }
    clusters
}

fn emission_cost(lh_pitches: &[i32], rh_pitches: &[i32]) -> f64 {
    let mut cost = 0.0f64;
    for &p in lh_pitches {
        if p > 62 {
            cost += 0.35 * ((p - 62) as f64);
        }
        if p > 72 {
            cost += 0.90 * ((p - 72) as f64);
        }
    }
    for &p in rh_pitches {
        if p < 58 {
            cost += 0.35 * ((58 - p) as f64);
        }
        if p < 48 {
            cost += 0.90 * ((48 - p) as f64);
        }
    }

    if lh_pitches.len() >= 2 {
        let span = lh_pitches[lh_pitches.len() - 1] - lh_pitches[0];
        if span > 12 {
            cost += 1.8 * ((span - 12) as f64).powf(1.4);
        }
        if span > 16 {
            cost += 20.0 * ((span - 16) as f64);
        }
    }
    if rh_pitches.len() >= 2 {
        let span = rh_pitches[rh_pitches.len() - 1] - rh_pitches[0];
        if span > 12 {
            cost += 1.8 * ((span - 12) as f64).powf(1.4);
        }
        if span > 16 {
            cost += 20.0 * ((span - 16) as f64);
        }
    }

    if lh_pitches.len() > 5 {
        cost += 15.0 * ((lh_pitches.len() - 5) as f64);
    }
    if rh_pitches.len() > 5 {
        cost += 15.0 * ((rh_pitches.len() - 5) as f64);
    }

    if (lh_pitches.is_empty() || rh_pitches.is_empty())
        && (lh_pitches.len() + rh_pitches.len() >= 2)
    {
        let all_p = if !lh_pitches.is_empty() {
            lh_pitches
        } else {
            rh_pitches
        };
        if all_p[all_p.len() - 1] - all_p[0] > 15 {
            cost += 4.0;
        }
    }

    cost
}

#[inline]
fn hand_center(pitches: &[i32]) -> f64 {
    0.5 * ((pitches[0] + pitches[pitches.len() - 1]) as f64)
}

#[derive(Clone, Copy)]
struct HandMem {
    lh_c: Option<f64>,
    lh_t: f64,
    rh_c: Option<f64>,
    rh_t: f64,
}

/// Assign each note to staff 1 (treble / RH) or staff 2 (bass / LH).
pub fn assign_staves(
    notes: &[NoteEvent],
    cluster_tol_sec: f64,
    jump_weight: f64,
    jump_time_scale_sec: f64,
    crossing_penalty: f64,
) -> Vec<i32> {
    let n = notes.len();
    if n == 0 {
        return Vec::new();
    }

    let clusters = cluster_by_onset(notes, cluster_tol_sec);
    let num_cl = clusters.len();

    let mut dp_costs: Vec<Vec<f64>> = Vec::with_capacity(num_cl);
    let mut dp_back: Vec<Vec<usize>> = Vec::with_capacity(num_cl);
    let mut dp_mem: Vec<Vec<HandMem>> = Vec::with_capacity(num_cl);

    for (c_idx, cl) in clusters.iter().enumerate() {
        let k = cl.len();
        let pitches: Vec<i32> = cl.iter().map(|&i| notes[i].pitch).collect();
        let t_cur = cl.iter().map(|&i| notes[i].onset_sec).sum::<f64>() / (k as f64);

        let mut cur_costs = Vec::with_capacity(k + 1);
        let mut cur_back = Vec::with_capacity(k + 1);
        let mut cur_mem = Vec::with_capacity(k + 1);

        for s in 0..=k {
            let lh_p = &pitches[..s];
            let rh_p = &pitches[s..];
            let emit = emission_cost(lh_p, rh_p);
            let lh_c = (!lh_p.is_empty()).then(|| hand_center(lh_p));
            let rh_c = (!rh_p.is_empty()).then(|| hand_center(rh_p));

            if c_idx == 0 {
                cur_costs.push(emit);
                cur_back.push(0);
                cur_mem.push(HandMem {
                    lh_c,
                    lh_t: if lh_c.is_some() { t_cur } else { -1e9 },
                    rh_c,
                    rh_t: if rh_c.is_some() { t_cur } else { -1e9 },
                });
                continue;
            }

            let prev_costs = &dp_costs[c_idx - 1];
            let prev_mem = &dp_mem[c_idx - 1];
            let mut best_val = f64::INFINITY;
            let mut best_prev = 0usize;
            let mut best_mem_entry = HandMem {
                lh_c,
                lh_t: t_cur,
                rh_c,
                rh_t: t_cur,
            };

            for (ps, (&pcost, &pmem)) in prev_costs.iter().zip(prev_mem.iter()).enumerate() {
                let mut trans = 0.0f64;

                if let (Some(lc), Some(plc)) = (lh_c, pmem.lh_c) {
                    let dt = (t_cur - pmem.lh_t).max(0.04);
                    trans += jump_weight * (lc - plc).abs() / (1.0 + dt / jump_time_scale_sec);
                }
                if let (Some(rc), Some(prc)) = (rh_c, pmem.rh_c) {
                    let dt = (t_cur - pmem.rh_t).max(0.04);
                    trans += jump_weight * (rc - prc).abs() / (1.0 + dt / jump_time_scale_sec);
                }

                if let (Some(lc), Some(prc)) = (lh_c, pmem.rh_c) {
                    if (t_cur - pmem.rh_t) < 0.6 && lc > prc + 2.0 {
                        trans += crossing_penalty;
                    }
                }
                if let (Some(rc), Some(plc)) = (rh_c, pmem.lh_c) {
                    if (t_cur - pmem.lh_t) < 0.6 && rc < plc - 2.0 {
                        trans += crossing_penalty;
                    }
                }

                let tot = pcost + emit + trans;
                if tot < best_val {
                    best_val = tot;
                    best_prev = ps;
                    best_mem_entry = HandMem {
                        lh_c: lh_c.or(pmem.lh_c),
                        lh_t: if lh_c.is_some() { t_cur } else { pmem.lh_t },
                        rh_c: rh_c.or(pmem.rh_c),
                        rh_t: if rh_c.is_some() { t_cur } else { pmem.rh_t },
                    };
                }
            }

            cur_costs.push(best_val);
            cur_back.push(best_prev);
            cur_mem.push(best_mem_entry);
        }

        dp_costs.push(cur_costs);
        dp_back.push(cur_back);
        dp_mem.push(cur_mem);
    }

    let mut chosen_splits = vec![0usize; num_cl];
    chosen_splits[num_cl - 1] = argmin_first_f64(&dp_costs[num_cl - 1]).unwrap_or(0);
    for c_idx in (1..num_cl).rev() {
        chosen_splits[c_idx - 1] = dp_back[c_idx][chosen_splits[c_idx]];
    }

    let mut staves = vec![1i32; n];
    for (cl, &s) in clusters.iter().zip(chosen_splits.iter()) {
        for (pos, &note_idx) in cl.iter().enumerate() {
            staves[note_idx] = if pos < s { 2 } else { 1 };
        }
    }
    staves
}

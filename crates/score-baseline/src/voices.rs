//! Within-staff voice separation (one voice by default, second voice only for independent rhythms).

use std::collections::BTreeMap;

use score_domain::events::QuantizedNote;
use score_domain::numeric::{cmp_f64_numpy, round_ties_even};

const EPS: f64 = 1e-4;

#[inline]
fn round_decimal_3_key(x: f64) -> i64 {
    round_ties_even(x * 1000.0) as i64
}

/// Assign `voice` in `{1, 2}` in-place for each note, grouped by `(staff, measure)`.
pub fn assign_voices_in_staves(notes: &mut [QuantizedNote]) {
    let mut by_staff_measure: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (idx, n) in notes.iter_mut().enumerate() {
        n.voice = 1;
        by_staff_measure
            .entry((n.staff, n.measure))
            .or_default()
            .push(idx);
    }

    for (_key, group) in by_staff_measure {
        if group.len() <= 1 {
            continue;
        }

        let mut by_onset: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for &idx in &group {
            let key = round_ties_even(notes[idx].onset_quarter * 96.0) as i64;
            by_onset.entry(key).or_default().push(idx);
        }

        let mut has_independence = false;
        let mut max_end_so_far = -1e9_f64;
        for chord in by_onset.values() {
            let t_on = notes[chord[0]].onset_quarter;
            if t_on < max_end_so_far - 0.125 {
                has_independence = true;
                break;
            }
            let mut min_dur = f64::INFINITY;
            let mut max_dur = f64::NEG_INFINITY;
            let mut max_end_chord = f64::NEG_INFINITY;
            for &idx in chord {
                let d = notes[idx].duration_quarter;
                if d < min_dur {
                    min_dur = d;
                }
                if d > max_dur {
                    max_dur = d;
                }
                let e = notes[idx].onset_quarter + d;
                if e > max_end_chord {
                    max_end_chord = e;
                }
            }
            if max_dur - min_dur > 0.25 + EPS {
                has_independence = true;
                break;
            }
            if max_end_chord > max_end_so_far {
                max_end_so_far = max_end_chord;
            }
        }

        if !has_independence {
            continue;
        }

        let mut v1_end = -1e9_f64;
        let mut v2_end = -1e9_f64;
        let mut v1_pitch = 72.0f64;
        let mut v2_pitch = 55.0f64;

        for mut chord in by_onset.into_values() {
            chord.sort_by(|&a, &b| notes[b].pitch.cmp(&notes[a].pitch));
            let t_on = notes[chord[0]].onset_quarter;
            let v1_busy = t_on < v1_end - EPS;
            let v2_busy = t_on < v2_end - EPS;

            let mut dur_groups: Vec<(i64, Vec<usize>)> = Vec::new();
            for &idx in &chord {
                let dk = round_decimal_3_key(notes[idx].duration_quarter);
                if let Some((_, g)) = dur_groups.iter_mut().find(|(k, _)| *k == dk) {
                    g.push(idx);
                } else {
                    dur_groups.push((dk, vec![idx]));
                }
            }

            if dur_groups.len() >= 2 && !(v1_busy && v2_busy) {
                let mut with_avg: Vec<(f64, Vec<usize>)> = dur_groups
                    .into_iter()
                    .map(|(_, g)| {
                        let avg = (g.iter().map(|&i| notes[i].pitch as f64).sum::<f64>())
                            / (g.len() as f64);
                        (avg, g)
                    })
                    .collect();
                with_avg.sort_by(|a, b| cmp_f64_numpy(b.0, a.0));

                let (avg1, upper) = with_avg.remove(0);
                let mut lower: Vec<usize> = Vec::new();
                for (_, g) in with_avg {
                    lower.extend(g);
                }

                let mut u_end = f64::NEG_INFINITY;
                for &idx in &upper {
                    notes[idx].voice = 1;
                    let e = notes[idx].onset_quarter + notes[idx].duration_quarter;
                    if e > u_end {
                        u_end = e;
                    }
                }
                v1_end = u_end;
                v1_pitch = avg1;

                let mut l_end = f64::NEG_INFINITY;
                let mut l_psum = 0.0f64;
                for &idx in &lower {
                    notes[idx].voice = 2;
                    let e = notes[idx].onset_quarter + notes[idx].duration_quarter;
                    if e > l_end {
                        l_end = e;
                    }
                    l_psum += notes[idx].pitch as f64;
                }
                v2_end = l_end;
                v2_pitch = l_psum / (lower.len() as f64);
                continue;
            }

            let avg_pitch = (chord.iter().map(|&i| notes[i].pitch as f64).sum::<f64>())
                / (chord.len() as f64);
            let chosen = if v1_busy && !v2_busy {
                2
            } else if v2_busy && !v1_busy {
                1
            } else if !v1_busy && !v2_busy {
                if (avg_pitch - v2_pitch).abs() + 4.0 < (avg_pitch - v1_pitch).abs() {
                    2
                } else {
                    1
                }
            } else if (avg_pitch - v1_pitch).abs() <= (avg_pitch - v2_pitch).abs() {
                1
            } else {
                2
            };

            let mut end_q = f64::NEG_INFINITY;
            for &idx in &chord {
                notes[idx].voice = chosen;
                let e = notes[idx].onset_quarter + notes[idx].duration_quarter;
                if e > end_q {
                    end_q = e;
                }
            }
            if chosen == 1 {
                v1_end = end_q;
                v1_pitch = avg_pitch;
            } else {
                v2_end = end_q;
                v2_pitch = avg_pitch;
            }
        }
    }
}

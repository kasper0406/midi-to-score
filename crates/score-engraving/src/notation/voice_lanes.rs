//! Within-staff MusicXML voice lane assignment and same-onset unequal-duration splitting.

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::QuantizedNote;
use score_domain::numeric::round_ties_even;

use crate::interpretation::DIVISIONS_PER_QUARTER;

/// Map `(staff in {1, 2}, voice >= 1)` -> non-colliding MusicXML voice ID.
#[inline]
pub fn xml_voice_number(staff: i32, voice: i32) -> i32 {
    let v = voice.max(1);
    if v <= 4 {
        if staff == 1 {
            v
        } else {
            4 + v
        }
    } else {
        8 + 2 * (v - 5) + if staff == 1 { 1 } else { 2 }
    }
}

/// Assign non-colliding voice lanes when notes in the same `(staff, voice)` share an onset with unequal durations.
pub fn resolve_same_onset_voice_lanes(notes: &[QuantizedNote]) -> Vec<i32> {
    let n = notes.len();
    let mut eff_voices: Vec<i32> = notes.iter().map(|nt| nt.voice.max(1)).collect();
    if n < 2 {
        return eff_voices;
    }

    let div_q = DIVISIONS_PER_QUARTER as f64;
    let on_divs: Vec<i32> = notes
        .iter()
        .map(|nt| (round_ties_even(nt.onset_quarter * div_q) as i32).max(0))
        .collect();
    let dur_divs: Vec<i32> = notes
        .iter()
        .map(|nt| (round_ties_even(nt.duration_quarter * div_q) as i32).max(1))
        .collect();

    let mut buckets: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    let mut voice_onsets: BTreeMap<(i32, i32), BTreeSet<i32>> = BTreeMap::new();
    for (idx, nt) in notes.iter().enumerate() {
        if nt.is_grace {
            continue;
        }
        let sv = (nt.staff, eff_voices[idx]);
        buckets.entry((sv.0, sv.1, on_divs[idx])).or_default().push(idx);
        voice_onsets.entry(sv).or_default().insert(on_divs[idx]);
    }

    let conflict_keys: Vec<(i32, i32, i32)> = buckets
        .iter()
        .filter(|(_k, idxs)| {
            let first_d = dur_divs[idxs[0]];
            idxs.iter().any(|&i| dur_divs[i] != first_d)
        })
        .map(|(&k, _)| k)
        .collect();
    if conflict_keys.is_empty() {
        return eff_voices;
    }

    let mut occupied: BTreeMap<(i32, i32), BTreeMap<usize, (i32, i32)>> = BTreeMap::new();
    for (idx, nt) in notes.iter().enumerate() {
        if nt.is_grace {
            continue;
        }
        occupied
            .entry((nt.staff, eff_voices[idx]))
            .or_default()
            .insert(idx, (on_divs[idx], on_divs[idx] + dur_divs[idx]));
    }

    let lane_free = |occupied: &BTreeMap<(i32, i32), BTreeMap<usize, (i32, i32)>>,
                     staff: i32,
                     lane: i32,
                     s_d: i32,
                     e_d: i32|
     -> bool {
        if let Some(m) = occupied.get(&(staff, lane)) {
            for &(os_d, oe_d) in m.values() {
                if os_d < e_d && oe_d > s_d {
                    return false;
                }
            }
        }
        true
    };

    for (staff, orig_v, on_d) in conflict_keys {
        let idxs = &buckets[&(staff, orig_v, on_d)];
        let mut dur_groups: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &i in idxs {
            dur_groups.entry(dur_divs[i]).or_default().push(i);
        }
        if dur_groups.len() <= 1 {
            continue;
        }

        let next_on = voice_onsets
            .get(&(staff, orig_v))
            .and_then(|ons| ons.range((on_d + 1)..).next().copied())
            .unwrap_or(i32::MAX);

        let keep_dur = dur_groups
            .keys()
            .copied()
            .filter(|&d| on_d.saturating_add(d) <= next_on)
            .max()
            .unwrap_or_else(|| *dur_groups.keys().next().unwrap());

        let durs_desc: Vec<i32> = dur_groups.keys().copied().rev().collect();
        for d in durs_desc {
            if d == keep_dur {
                continue;
            }
            let grp_idxs = &dur_groups[&d];
            let grp_end = on_d + d;

            let mut chosen_lane: Option<i32> = None;
            for cand_v in [1, 2, 3, 4] {
                if cand_v != orig_v && lane_free(&occupied, staff, cand_v, on_d, grp_end) {
                    chosen_lane = Some(cand_v);
                    break;
                }
            }
            let chosen = match chosen_lane {
                Some(v) => v,
                None => {
                    let mut cand_v = 5;
                    while !lane_free(&occupied, staff, cand_v, on_d, grp_end) {
                        cand_v += 1;
                    }
                    cand_v
                }
            };

            for &i in grp_idxs {
                if let Some(m) = occupied.get_mut(&(staff, orig_v)) {
                    m.remove(&i);
                }
                eff_voices[i] = chosen;
                occupied
                    .entry((staff, chosen))
                    .or_default()
                    .insert(i, (on_d, grp_end));
            }
        }
    }

    eff_voices
}

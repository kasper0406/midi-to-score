//! Non-destructive score simplification and learner-mode presets (`"clean"` and `"easy"`).
//!
//! Pure transforms over `QuantizedNote` slices returning fresh simplified notes without
//! mutating inputs.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use score_domain::events::{QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::{cmp_f64_numpy, normalize_zero, round_ties_even};
use serde::{Deserialize, Serialize};

use super::{EngravingError, DIVISIONS_PER_QUARTER};

/// Configuration for deterministic learner/cleaning score simplification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimplifyConfig {
    pub mode: String,
    pub drop_ghost_notes: bool,
    pub ghost_min_abs_vel: i32,
    pub ghost_max_abs_vel: Option<i32>,
    pub ghost_percentile: f64,
    pub ghost_vel_contrast: i32,
    pub ghost_window_sec: f64,
    pub ghost_max_dur_quarter: f64,
    pub ghost_max_dur_sec: f64,
    pub cap_chords: bool,
    pub max_rh_chord_notes: usize,
    pub max_lh_chord_notes: usize,
    pub max_hand_span_semitones: Option<i32>,
    pub max_voices_per_staff: usize,
}

impl SimplifyConfig {
    /// Preset configuration for `"clean"` mode.
    pub fn clean() -> Self {
        Self {
            mode: "clean".to_string(),
            drop_ghost_notes: true,
            ghost_min_abs_vel: 22,
            ghost_max_abs_vel: Some(60),
            ghost_percentile: 15.0,
            ghost_vel_contrast: 18,
            ghost_window_sec: 0.25,
            ghost_max_dur_quarter: 0.25,
            ghost_max_dur_sec: 0.14,
            cap_chords: true,
            max_rh_chord_notes: 4,
            max_lh_chord_notes: 4,
            max_hand_span_semitones: None,
            max_voices_per_staff: 2,
        }
    }

    /// Preset configuration for `"easy"` learner mode.
    pub fn easy() -> Self {
        Self {
            mode: "easy".to_string(),
            drop_ghost_notes: true,
            ghost_min_abs_vel: 22,
            ghost_max_abs_vel: Some(60),
            ghost_percentile: 15.0,
            ghost_vel_contrast: 18,
            ghost_window_sec: 0.25,
            ghost_max_dur_quarter: 0.25,
            ghost_max_dur_sec: 0.14,
            cap_chords: true,
            max_rh_chord_notes: 3,
            max_lh_chord_notes: 2,
            max_hand_span_semitones: Some(12),
            max_voices_per_staff: 1,
        }
    }
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self::clean()
    }
}

/// Return the named [`SimplifyConfig`] preset (`"clean"` or `"easy"`).
pub fn get_simplify_config(mode: &str) -> Result<SimplifyConfig, EngravingError> {
    let key = mode.trim().to_lowercase();
    match key.as_str() {
        "clean" => Ok(SimplifyConfig::clean()),
        "easy" => Ok(SimplifyConfig::easy()),
        _ => Err(EngravingError::InvalidSimplifyMode(format!(
            "Unsupported simplify mode: {mode:?}; expected 'clean' or 'easy'."
        ))),
    }
}

/// Beat-grid timing reference used when adjusting durations or snapping grace notes.
#[derive(Debug, Clone, Copy)]
pub enum SimplifyGrid<'a> {
    None,
    TimeSignature(TimeSignature),
    BeatGridV2(&'a BeatGridV2),
}

/// Optional callback interface for custom duck-typed Python beat grids.
pub trait SimplifyGridCallbacks {
    fn quarter_to_beat(&mut self, quarter: f64) -> Result<Option<f64>, EngravingError>;
    fn beat_to_bar_and_beat(&mut self, beat: f64) -> Result<Option<(i32, f64)>, EngravingError>;
}

/// Output of [`simplify_notes_with_indices`], pairing simplified notes with original indices.
#[derive(Debug, Clone, PartialEq)]
pub struct SimplifyNotesOutput {
    pub notes: Vec<QuantizedNote>,
    pub source_indices: Vec<usize>,
}

#[inline]
fn clean_float(val: f64) -> f64 {
    normalize_zero(val)
}

#[inline]
fn onset_tick(qn: &QuantizedNote) -> i32 {
    (round_ties_even(qn.onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32).max(0)
}

#[inline]
fn dur_tick(qn: &QuantizedNote) -> i32 {
    (round_ties_even(qn.duration_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32).max(1)
}

#[inline]
fn beat_bucket_key(qn: &QuantizedNote) -> (i32, i32, i32) {
    (
        qn.staff,
        qn.measure,
        (qn.beat_in_measure.max(0.0) + 1e-6).floor() as i32,
    )
}

fn percentile_linear(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(|&a, &b| cmp_f64_numpy(a, b));
    if s.len() == 1 {
        return s[0];
    }
    let p = pct.clamp(0.0, 100.0) / 100.0;
    let pos = p * ((s.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return s[lo];
    }
    let frac = pos - (lo as f64);
    s[lo] * (1.0 - frac) + s[hi] * frac
}

fn recompute_duration_beat(
    qn: &QuantizedNote,
    new_dur_q: f64,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<f64, EngravingError> {
    match grid {
        SimplifyGrid::BeatGridV2(bg) => {
            let end_b = bg.quarter_to_beat(qn.onset_quarter + new_dur_q);
            let start_b = bg.quarter_to_beat(qn.onset_quarter);
            return Ok(clean_float((end_b - start_b).max(1e-4)));
        }
        SimplifyGrid::None | SimplifyGrid::TimeSignature(_) => {
            if let Some(cb) = callbacks.as_deref_mut() {
                if let Some(end_b) = cb.quarter_to_beat(qn.onset_quarter + new_dur_q)? {
                    if let Some(start_b) = cb.quarter_to_beat(qn.onset_quarter)? {
                        return Ok(clean_float((end_b - start_b).max(1e-4)));
                    }
                }
            }
        }
    }
    let old_dur_q = qn.duration_quarter;
    if old_dur_q > 1e-6 && qn.duration_beat > 1e-6 {
        let qpb = old_dur_q / qn.duration_beat;
        return Ok(clean_float((new_dur_q / qpb).max(1e-4)));
    }
    Ok(clean_float(new_dur_q))
}

fn set_note_dur_ticks(
    qn: &QuantizedNote,
    new_dur_ticks: i32,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<QuantizedNote, EngravingError> {
    let d_tk = new_dur_ticks.max(1);
    let old_tk = dur_tick(qn);
    if d_tk == old_tk {
        return Ok(qn.clone());
    }
    let new_dur_q = clean_float((d_tk as f64) / (DIVISIONS_PER_QUARTER as f64));
    let new_dur_b = recompute_duration_beat(qn, new_dur_q, grid, callbacks)?;
    let mut out = qn.clone();
    out.duration_quarter = new_dur_q;
    out.duration_beat = new_dur_b;
    Ok(out)
}

fn filter_ghost_notes(
    items: &[(usize, QuantizedNote)],
    cfg: &SimplifyConfig,
) -> Vec<(usize, QuantizedNote)> {
    if items.is_empty() || !cfg.drop_ghost_notes {
        return items.to_vec();
    }

    let vels: Vec<f64> = items.iter().map(|(_, qn)| qn.velocity as f64).collect();
    let p_vel = percentile_linear(&vels, cfg.ghost_percentile);
    let mut vel_thresh = (cfg.ghost_min_abs_vel as f64).max(p_vel);
    if let Some(max_abs) = cfg.ghost_max_abs_vel {
        vel_thresh = (max_abs as f64).min(vel_thresh);
    }

    let mut beat_counts: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut onset_max_pitch: HashMap<i32, i32> = HashMap::new();
    let mut onset_min_pitch: HashMap<i32, i32> = HashMap::new();
    let mut staff_onset_max: HashMap<(i32, i32), i32> = HashMap::new();
    let mut staff_onset_min: HashMap<(i32, i32), i32> = HashMap::new();

    for (_, qn) in items {
        *beat_counts.entry(beat_bucket_key(qn)).or_insert(0) += 1;
        let tk = onset_tick(qn);
        let p = qn.pitch;
        onset_max_pitch
            .entry(tk)
            .and_modify(|e| *e = (*e).max(p))
            .or_insert(p);
        onset_min_pitch
            .entry(tk)
            .and_modify(|e| *e = (*e).min(p))
            .or_insert(p);
        staff_onset_max
            .entry((qn.staff, tk))
            .and_modify(|e| *e = (*e).max(p))
            .or_insert(p);
        staff_onset_min
            .entry((qn.staff, tk))
            .and_modify(|e| *e = (*e).min(p))
            .or_insert(p);
    }

    let mut by_time: Vec<usize> = (0..items.len()).collect();
    by_time.sort_by(|&a, &b| {
        cmp_f64_numpy(items[a].1.onset_sec, items[b].1.onset_sec)
            .then_with(|| items[a].1.pitch.cmp(&items[b].1.pitch))
            .then_with(|| items[a].0.cmp(&items[b].0))
    });

    let mut nearby_max_vel = vec![0i32; items.len()];
    let mut has_neighbor = vec![false; items.len()];
    let win = cfg.ghost_window_sec;
    let n_len = by_time.len();

    for k in 0..n_len {
        let pos_i = by_time[k];
        let t_i = items[pos_i].1.onset_sec;
        let mut best_v = i32::MIN;
        let mut found = false;

        let mut l_ptr = k;
        while l_ptr > 0 {
            l_ptr -= 1;
            let pos_j = by_time[l_ptr];
            if t_i - items[pos_j].1.onset_sec > win {
                break;
            }
            found = true;
            best_v = best_v.max(items[pos_j].1.velocity);
        }

        let mut r_ptr = k + 1;
        while r_ptr < n_len {
            let pos_j = by_time[r_ptr];
            if items[pos_j].1.onset_sec - t_i > win {
                break;
            }
            found = true;
            best_v = best_v.max(items[pos_j].1.velocity);
            r_ptr += 1;
        }

        nearby_max_vel[pos_i] = if found { best_v } else { -1 };
        has_neighbor[pos_i] = found;
    }

    let mut eval_order: Vec<usize> = (0..items.len()).collect();
    eval_order.sort_by(|&a, &b| {
        items[a]
            .1
            .velocity
            .cmp(&items[b].1.velocity)
            .then_with(|| cmp_f64_numpy(items[a].1.onset_sec, items[b].1.onset_sec))
            .then_with(|| items[a].1.pitch.cmp(&items[b].1.pitch))
            .then_with(|| items[a].0.cmp(&items[b].0))
    });

    let mut drop_flags = vec![false; items.len()];
    for pos in eval_order {
        let qn = &items[pos].1;
        if !has_neighbor[pos] {
            continue;
        }
        let vel = qn.velocity;
        if (vel as f64) >= vel_thresh {
            continue;
        }
        if (nearby_max_vel[pos] - vel) < cfg.ghost_vel_contrast {
            continue;
        }
        let dur_sec = (qn.offset_sec - qn.onset_sec).max(0.0);
        if qn.duration_quarter > cfg.ghost_max_dur_quarter + 1e-6 {
            continue;
        }
        if dur_sec > cfg.ghost_max_dur_sec + 1e-6 {
            continue;
        }

        let bk = beat_bucket_key(qn);
        if beat_counts.get(&bk).copied().unwrap_or(0) <= 1 {
            continue;
        }

        let tk = onset_tick(qn);
        let p = qn.pitch;
        if p == onset_max_pitch[&tk] || p == onset_min_pitch[&tk] {
            continue;
        }
        if qn.staff == 1 && staff_onset_max.get(&(1, tk)).copied() == Some(p) {
            continue;
        }
        if qn.staff == 2 && staff_onset_min.get(&(2, tk)).copied() == Some(p) {
            continue;
        }

        drop_flags[pos] = true;
        if let Some(cnt) = beat_counts.get_mut(&bk) {
            *cnt = cnt.saturating_sub(1);
        }
    }

    items
        .iter()
        .enumerate()
        .filter_map(|(pos, item)| (!drop_flags[pos]).then(|| item.clone()))
        .collect()
}

fn harmonic_tone_score(
    cand: &QuantizedNote,
    orig_idx: usize,
    anchor: &QuantizedNote,
    selected_pcs: &HashSet<i32>,
    ref_bass_pitch: i32,
    rh_solo: bool,
    staff: i32,
) -> (f64, i32, isize) {
    let novel_pc = if selected_pcs.contains(&cand.pitch.rem_euclid(12)) {
        0.0
    } else {
        10.0
    };
    let rel = (cand.pitch - ref_bass_pitch).rem_euclid(12);
    let func_w = match rel {
        3 | 4 => 3.0,
        10 | 11 => 2.5,
        7 => 2.0,
        0 => {
            if rh_solo {
                2.2
            } else {
                1.4
            }
        }
        5 | 8 => 1.5,
        2 | 9 => 1.2,
        _ => 1.0,
    };
    let dur_w = 0.5 * cand.duration_quarter.min(4.0);
    let vel_w = 0.3 * ((cand.velocity as f64) / 127.0);
    let span_pen = -0.02 * ((anchor.pitch - cand.pitch).abs() as f64);
    let total = novel_pc + func_w + dur_w + vel_w + span_pen;
    let pitch_tie = if staff == 1 { cand.pitch } else { -cand.pitch };
    (total, pitch_tie, -(orig_idx as isize))
}

fn cmp_harmonic_score(a: (f64, i32, isize), b: (f64, i32, isize)) -> Ordering {
    cmp_f64_numpy(a.0, b.0)
        .then_with(|| a.1.cmp(&b.1))
        .then_with(|| a.2.cmp(&b.2))
}

fn cmp_rh_anchor(a: &(usize, QuantizedNote), b: &(usize, QuantizedNote)) -> Ordering {
    a.1.pitch
        .cmp(&b.1.pitch)
        .then_with(|| cmp_f64_numpy(a.1.duration_quarter, b.1.duration_quarter))
        .then_with(|| a.1.velocity.cmp(&b.1.velocity))
        .then_with(|| b.0.cmp(&a.0))
}

fn cmp_lh_anchor(a: &(usize, QuantizedNote), b: &(usize, QuantizedNote)) -> Ordering {
    a.1.pitch
        .cmp(&b.1.pitch)
        .then_with(|| cmp_f64_numpy(-a.1.duration_quarter, -b.1.duration_quarter))
        .then_with(|| (-a.1.velocity).cmp(&(-b.1.velocity)))
        .then_with(|| a.0.cmp(&b.0))
}

fn cap_chords(
    items: &[(usize, QuantizedNote)],
    cfg: &SimplifyConfig,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<Vec<(usize, QuantizedNote)>, EngravingError> {
    if items.is_empty() || !cfg.cap_chords {
        return Ok(items.to_vec());
    }

    let mut grace_items: Vec<(usize, QuantizedNote)> = Vec::new();
    let mut buckets: BTreeMap<(i32, i32), Vec<(usize, QuantizedNote)>> = BTreeMap::new();
    let mut global_bass_by_tick: HashMap<i32, i32> = HashMap::new();
    let mut has_lh_by_tick: HashMap<i32, bool> = HashMap::new();

    for (idx, qn) in items {
        if qn.is_grace {
            grace_items.push((*idx, qn.clone()));
            continue;
        }
        let tk = onset_tick(qn);
        let st = qn.staff;
        buckets
            .entry((st, tk))
            .or_default()
            .push((*idx, qn.clone()));
        let p = qn.pitch;
        global_bass_by_tick
            .entry(tk)
            .and_modify(|e| *e = (*e).min(p))
            .or_insert(p);
        if st == 2 {
            has_lh_by_tick.insert(tk, true);
        }
    }

    let mut kept_by_idx: BTreeMap<usize, QuantizedNote> = grace_items.into_iter().collect();
    let max_span = cfg.max_hand_span_semitones;
    let max_v = cfg.max_voices_per_staff.max(1);
    let enforce_held_cap = max_v >= 2;

    let mut by_staff_ticks: BTreeMap<i32, Vec<(i32, Vec<(usize, QuantizedNote)>)>> = BTreeMap::new();
    for ((staff, tk), group) in buckets {
        by_staff_ticks.entry(staff).or_default().push((tk, group));
    }

    for (staff, staff_buckets) in by_staff_ticks {
        let max_notes = if staff == 1 {
            cfg.max_rh_chord_notes.max(1)
        } else {
            cfg.max_lh_chord_notes.max(1)
        };
        let mut active_held: Vec<(usize, i32, i32)> = Vec::new();

        for (tk, group) in staff_buckets {
            let mut by_pitch: HashMap<i32, (usize, QuantizedNote)> = HashMap::new();
            for (orig_idx, qn) in group {
                let p = qn.pitch;
                match by_pitch.get(&p) {
                    None => {
                        by_pitch.insert(p, (orig_idx, qn));
                    }
                    Some((prev_idx, prev_qn)) => {
                        let cur_ord = cmp_f64_numpy(qn.duration_quarter, prev_qn.duration_quarter)
                            .then_with(|| qn.velocity.cmp(&prev_qn.velocity))
                            .then_with(|| (-qn.voice).cmp(&(-prev_qn.voice)))
                            .then_with(|| (*prev_idx).cmp(&orig_idx));
                        if cur_ord == Ordering::Greater {
                            by_pitch.insert(p, (orig_idx, qn));
                        }
                    }
                }
            }

            let mut uniq: Vec<(usize, QuantizedNote)> = by_pitch.into_values().collect();
            if uniq.is_empty() {
                continue;
            }
            uniq.sort_by(|a, b| a.1.pitch.cmp(&b.1.pitch).then_with(|| a.0.cmp(&b.0)));

            let anchor_item = if staff == 1 {
                uniq.iter()
                    .max_by(|a, b| cmp_rh_anchor(a, b))
                    .unwrap()
                    .clone()
            } else {
                uniq.iter()
                    .min_by(|a, b| cmp_lh_anchor(a, b))
                    .unwrap()
                    .clone()
            };
            let anchor_pitch = anchor_item.1.pitch;

            let eligible: Vec<(usize, QuantizedNote)> = if let Some(span) = max_span {
                let lim = span.max(0);
                uniq.into_iter()
                    .filter(|(_, qn)| {
                        if staff == 1 {
                            (anchor_pitch - qn.pitch) <= lim
                        } else {
                            (qn.pitch - anchor_pitch) <= lim
                        }
                    })
                    .collect()
            } else {
                uniq
            };

            let new_pitches_set: HashSet<i32> =
                eligible.iter().map(|(_, qn)| qn.pitch).collect();
            let mut next_active: Vec<(usize, i32, i32)> = Vec::new();
            for (h_idx, h_on, _h_end) in active_held {
                let Some(h_qn) = kept_by_idx.get(&h_idx).cloned() else {
                    continue;
                };
                let cur_end = h_on + dur_tick(&h_qn);
                if cur_end <= tk {
                    continue;
                }
                if enforce_held_cap && new_pitches_set.contains(&h_qn.pitch) {
                    let trimmed = set_note_dur_ticks(&h_qn, (tk - h_on).max(1), grid, callbacks)?;
                    kept_by_idx.insert(h_idx, trimmed);
                    continue;
                }
                next_active.push((h_idx, h_on, cur_end));
            }
            active_held = next_active;

            let mut note_budget = max_notes;
            let mut held_pcs: HashSet<i32> = HashSet::new();
            if enforce_held_cap && !active_held.is_empty() {
                let cap_new_target = eligible.len().min(max_notes);
                if active_held.len() + cap_new_target > max_notes {
                    let half_reserve = (max_notes / 2).max(1);
                    let target_held = active_held.len().min(
                        ((max_notes as isize) - (cap_new_target.min(half_reserve) as isize))
                            .max(1) as usize,
                    );

                    let held_rank_key = |entry: &(usize, i32, i32)| -> (i32, i32, i32, isize) {
                        let (h_idx, _h_on, h_end) = *entry;
                        let hq = &kept_by_idx[&h_idx];
                        let p_score = if staff == 1 { hq.pitch } else { -hq.pitch };
                        let pref_v =
                            if (staff == 1 && hq.voice == 1) || (staff == 2 && hq.voice >= 2) {
                                1
                            } else {
                                0
                            };
                        (pref_v, p_score, h_end - tk, -(h_idx as isize))
                    };

                    let mut ranked_held = active_held;
                    ranked_held.sort_by(|a, b| held_rank_key(b).cmp(&held_rank_key(a)));
                    let excess_held = ranked_held.split_off(target_held);
                    let keep_held = ranked_held;
                    let keep_set: HashSet<usize> = keep_held.iter().map(|e| e.0).collect();

                    for (h_idx, h_on, _h_end) in excess_held {
                        let h_qn = kept_by_idx[&h_idx].clone();
                        let mut occupied_voices_at_hon: HashSet<usize> = HashSet::new();
                        let mut has_kept_mate_same_voice = false;
                        let h_voice_clamped = (h_qn.voice.max(1) as usize).min(max_v);

                        for (&o_idx, o_qn) in &kept_by_idx {
                            if o_qn.staff != staff || o_qn.is_grace || o_idx == h_idx {
                                continue;
                            }
                            let os_tk = onset_tick(o_qn);
                            let oe_tk = os_tk + dur_tick(o_qn);
                            if os_tk < tk && oe_tk > h_on {
                                let ov = (o_qn.voice.max(1) as usize).min(max_v);
                                occupied_voices_at_hon.insert(ov);
                                if os_tk == h_on && ov == h_voice_clamped && keep_set.contains(&o_idx)
                                {
                                    has_kept_mate_same_voice = true;
                                }
                            }
                        }

                        if has_kept_mate_same_voice && occupied_voices_at_hon.len() >= max_v {
                            kept_by_idx.remove(&h_idx);
                        } else {
                            let trimmed =
                                set_note_dur_ticks(&h_qn, (tk - h_on).max(1), grid, callbacks)?;
                            kept_by_idx.insert(h_idx, trimmed);
                        }
                    }
                    active_held = keep_held;
                }

                note_budget = max_notes.saturating_sub(active_held.len()).max(1);
                for &(h_idx, _, _) in &active_held {
                    if let Some(hq) = kept_by_idx.get(&h_idx) {
                        held_pcs.insert(hq.pitch.rem_euclid(12));
                    }
                }
            }

            let selected: Vec<(usize, QuantizedNote)> = if eligible.len() <= note_budget {
                eligible
            } else {
                let mut sel = vec![anchor_item.clone()];
                let mut selected_pcs: HashSet<i32> = held_pcs;
                selected_pcs.insert(anchor_pitch.rem_euclid(12));
                let mut remaining: Vec<(usize, QuantizedNote)> = eligible
                    .iter()
                    .filter(|(idx, _)| *idx != anchor_item.0)
                    .cloned()
                    .collect();
                let min_elig_pitch = eligible.iter().map(|(_, q)| q.pitch).min().unwrap_or(0);
                let has_lh_tk = has_lh_by_tick.get(&tk).copied().unwrap_or(false);
                let ref_bass = if staff == 2 {
                    min_elig_pitch
                } else if has_lh_tk {
                    global_bass_by_tick[&tk]
                } else {
                    min_elig_pitch
                };
                let rh_solo = (staff == 1) && !has_lh_tk;

                while !remaining.is_empty() && sel.len() < note_budget {
                    let mut best_pos = 0usize;
                    let mut best_sc: Option<(f64, i32, isize)> = None;
                    for (pos, (c_idx, c_qn)) in remaining.iter().enumerate() {
                        let sc = harmonic_tone_score(
                            c_qn,
                            *c_idx,
                            &anchor_item.1,
                            &selected_pcs,
                            ref_bass,
                            rh_solo,
                            staff,
                        );
                        if best_sc.is_none_or(|b| cmp_harmonic_score(sc, b) == Ordering::Greater) {
                            best_sc = Some(sc);
                            best_pos = pos;
                        }
                    }
                    let chosen = remaining.remove(best_pos);
                    selected_pcs.insert(chosen.1.pitch.rem_euclid(12));
                    sel.push(chosen);
                }
                sel
            };

            for (s_idx, s_qn) in selected {
                let end_tk = tk + dur_tick(&s_qn);
                kept_by_idx.insert(s_idx, s_qn);
                active_held.push((s_idx, tk, end_tk));
            }
        }
    }

    Ok(kept_by_idx.into_iter().collect())
}

fn snap_grace_to_tick(
    g_qn: &QuantizedNote,
    target_tick: i32,
    ref_by_tick: &HashMap<i32, QuantizedNote>,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<QuantizedNote, EngravingError> {
    if let Some(ref_qn) = ref_by_tick.get(&target_tick) {
        let mut out = g_qn.clone();
        out.onset_quarter = ref_qn.onset_quarter;
        out.onset_beat = ref_qn.onset_beat;
        out.measure = ref_qn.measure;
        out.beat_in_measure = ref_qn.beat_in_measure;
        out.voice = 1;
        return Ok(out);
    }

    let q = clean_float((target_tick as f64) / (DIVISIONS_PER_QUARTER as f64));
    match grid {
        SimplifyGrid::BeatGridV2(bg) => {
            let b = clean_float(bg.quarter_to_beat(q));
            let (meas, bib, _) = bg.beat_to_bar_and_beat(b);
            let mut out = g_qn.clone();
            out.onset_quarter = q;
            out.onset_beat = b;
            out.measure = meas;
            out.beat_in_measure = clean_float(bib);
            out.voice = 1;
            return Ok(out);
        }
        SimplifyGrid::None | SimplifyGrid::TimeSignature(_) => {
            if let Some(cb) = callbacks.as_deref_mut() {
                if let Some(b_raw) = cb.quarter_to_beat(q)? {
                    let b = clean_float(b_raw);
                    if let Some((meas, bib)) = cb.beat_to_bar_and_beat(b)? {
                        let mut out = g_qn.clone();
                        out.onset_quarter = q;
                        out.onset_beat = b;
                        out.measure = meas;
                        out.beat_in_measure = clean_float(bib);
                        out.voice = 1;
                        return Ok(out);
                    }
                }
            }
        }
    }

    let dq = q - g_qn.onset_quarter;
    let mut db = dq;
    let mut new_meas = g_qn.measure;
    let mut new_bib = g_qn.beat_in_measure + dq;
    if let SimplifyGrid::TimeSignature(ts) = grid {
        let qpb = ts.quarters_per_beat().max(0.0625);
        let bpb = ts.beats_per_bar().max(1);
        db = dq / qpb;
        new_bib = g_qn.beat_in_measure + db;
        if new_bib >= (bpb as f64) - 1e-4 {
            let step_m = ((new_bib + 1e-4) / (bpb as f64)).floor() as i32;
            new_meas += step_m;
            new_bib -= (step_m * bpb) as f64;
        }
    }

    let mut out = g_qn.clone();
    out.onset_quarter = q;
    out.onset_beat = clean_float(g_qn.onset_beat + db);
    out.measure = new_meas;
    out.beat_in_measure = clean_float(new_bib.max(0.0));
    out.voice = 1;
    Ok(out)
}

fn place_grace_notes_within_voice_cap(
    grace_items: &[(usize, QuantizedNote)],
    kept_timed_by_voice: &BTreeMap<usize, Vec<(usize, QuantizedNote)>>,
    max_v: usize,
    ref_by_tick: &HashMap<i32, QuantizedNote>,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<Vec<(usize, QuantizedNote)>, EngravingError> {
    if grace_items.is_empty() {
        return Ok(Vec::new());
    }

    let mut spans_by_v: HashMap<usize, Vec<(i32, i32)>> = HashMap::with_capacity(max_v);
    for v in 1..=max_v {
        let spans = kept_timed_by_voice
            .get(&v)
            .map(|vec| {
                vec.iter()
                    .map(|(_, qn)| {
                        let s = onset_tick(qn);
                        (s, s + dur_tick(qn))
                    })
                    .collect()
            })
            .unwrap_or_default();
        spans_by_v.insert(v, spans);
    }

    let mut placed = Vec::new();
    for (idx, g_qn) in grace_items {
        let g_tk = onset_tick(g_qn);
        let pref_v = (g_qn.voice.max(1) as usize).min(max_v);
        let mut cand_vs = Vec::with_capacity(max_v);
        cand_vs.push(pref_v);
        for v in 1..=max_v {
            if v != pref_v {
                cand_vs.push(v);
            }
        }

        let mut chosen_v: Option<usize> = None;
        for v in cand_vs {
            if !spans_by_v[&v]
                .iter()
                .any(|&(ls, le)| ls < g_tk && g_tk < le)
            {
                chosen_v = Some(v);
                break;
            }
        }
        if let Some(cv) = chosen_v {
            let mut out = g_qn.clone();
            out.voice = cv as i32;
            placed.push((*idx, out));
            continue;
        }

        let mut nearest_end = i32::MAX;
        let mut nearest_start = i32::MIN;
        for v in 1..=max_v {
            for &(ls, le) in &spans_by_v[&v] {
                if ls < g_tk && g_tk < le {
                    nearest_end = nearest_end.min(le);
                    nearest_start = nearest_start.max(ls);
                }
            }
        }
        if nearest_end != i32::MAX && (nearest_end - g_tk) > 0 && (nearest_end - g_tk) <= 4 {
            let snapped = snap_grace_to_tick(g_qn, nearest_end, ref_by_tick, grid, callbacks)?;
            placed.push((*idx, snapped));
        } else if nearest_start != i32::MIN
            && (g_tk - nearest_start) > 0
            && (g_tk - nearest_start) <= 4
        {
            let snapped = snap_grace_to_tick(g_qn, nearest_start, ref_by_tick, grid, callbacks)?;
            placed.push((*idx, snapped));
        }
    }
    Ok(placed)
}

fn lane_free(lanes: &BTreeMap<usize, Vec<(usize, QuantizedNote)>>, v_num: usize, s_tk: i32, e_tk: i32) -> bool {
    lanes.get(&v_num).is_none_or(|vec| {
        !vec.iter().any(|(_, ln_qn)| {
            let ls = onset_tick(ln_qn);
            let le = ls + dur_tick(ln_qn);
            ls < e_tk && le > s_tk
        })
    })
}

fn has_exact_slot(
    lanes: &BTreeMap<usize, Vec<(usize, QuantizedNote)>>,
    v_num: usize,
    s_tk: i32,
    dur_tk: i32,
    pitch: i32,
) -> bool {
    let Some(vec) = lanes.get(&v_num) else {
        return false;
    };
    let mut matched_dur = false;
    for (_, ln_qn) in vec {
        if onset_tick(ln_qn) == s_tk {
            if ln_qn.pitch == pitch {
                return false;
            }
            if dur_tick(ln_qn) == dur_tk {
                matched_dur = true;
            }
        }
    }
    matched_dur
}

fn cmp_v1_anchor_max(a: &(usize, QuantizedNote), b: &(usize, QuantizedNote)) -> Ordering {
    a.1.pitch
        .cmp(&b.1.pitch)
        .then_with(|| dur_tick(&a.1).cmp(&dur_tick(&b.1)))
        .then_with(|| a.1.velocity.cmp(&b.1.velocity))
        .then_with(|| b.0.cmp(&a.0))
}

fn cmp_v2_anchor_min(a: &(usize, QuantizedNote), b: &(usize, QuantizedNote)) -> Ordering {
    a.1.pitch
        .cmp(&b.1.pitch)
        .then_with(|| (-dur_tick(&a.1)).cmp(&(-dur_tick(&b.1))))
        .then_with(|| (-a.1.velocity).cmp(&(-b.1.velocity)))
        .then_with(|| a.0.cmp(&b.0))
}

fn cap_voices(
    items: &[(usize, QuantizedNote)],
    cfg: &SimplifyConfig,
    grid: SimplifyGrid<'_>,
    callbacks: &mut Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<Vec<(usize, QuantizedNote)>, EngravingError> {
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let max_v = cfg.max_voices_per_staff.max(1);
    let mut by_staff: BTreeMap<i32, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
    let mut ref_by_tick: HashMap<i32, QuantizedNote> = HashMap::new();
    for (orig_idx, qn) in items {
        by_staff
            .entry(qn.staff)
            .or_default()
            .push((*orig_idx, qn.clone()));
        if !qn.is_grace {
            let tk = onset_tick(qn);
            ref_by_tick.entry(tk).or_insert_with(|| qn.clone());
        }
    }

    let mut out: Vec<(usize, QuantizedNote)> = Vec::new();

    for (staff, st_items) in by_staff {
        let mut grace: Vec<(usize, QuantizedNote)> = Vec::new();
        let mut timed: Vec<(usize, QuantizedNote)> = Vec::new();
        for item in st_items {
            if item.1.is_grace {
                grace.push(item);
            } else {
                timed.push(item);
            }
        }

        if timed.is_empty() {
            for (idx, mut qn) in grace {
                qn.voice = (qn.voice.max(1) as usize).min(max_v) as i32;
                out.push((idx, qn));
            }
            continue;
        }

        if max_v == 1 {
            let mut kept_timed_v1: Vec<(usize, QuantizedNote)> = Vec::new();
            let mut by_on: BTreeMap<i32, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
            for item in timed {
                by_on.entry(onset_tick(&item.1)).or_default().push(item);
            }
            let on_ticks: Vec<i32> = by_on.keys().copied().collect();
            for (k, tk) in on_ticks.iter().enumerate() {
                let grp = &by_on[tk];
                let anchor = if staff == 1 {
                    grp.iter().max_by(|a, b| cmp_v1_anchor_max(a, b)).unwrap()
                } else {
                    grp.iter().min_by(|a, b| cmp_v2_anchor_min(a, b)).unwrap()
                };
                let mut target_dur = dur_tick(&anchor.1);
                if k + 1 < on_ticks.len() {
                    let gap = on_ticks[k + 1] - tk;
                    target_dur = target_dur.min(gap.max(1));
                }
                for (idx, qn) in grp {
                    let mut qn_v1 = qn.clone();
                    qn_v1.voice = 1;
                    let adjusted = set_note_dur_ticks(&qn_v1, target_dur, grid, callbacks)?;
                    kept_timed_v1.push((*idx, adjusted));
                }
            }
            let mut kept_map: BTreeMap<usize, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
            kept_map.insert(1, kept_timed_v1.clone());
            out.extend(kept_timed_v1);
            out.extend(place_grace_notes_within_voice_cap(
                &grace,
                &kept_map,
                1,
                &ref_by_tick,
                grid,
                callbacks,
            )?);
            continue;
        }

        // max_v >= 2 ("clean" mode)
        let mut lanes: BTreeMap<usize, Vec<(usize, QuantizedNote)>> =
            (1..=max_v).map(|v| (v, Vec::new())).collect();
        let mut overflow: Vec<(usize, QuantizedNote)> = Vec::new();
        for (idx, mut qn) in timed {
            let v = qn.voice.max(1) as usize;
            if v <= max_v {
                qn.voice = v as i32;
                lanes.get_mut(&v).unwrap().push((idx, qn));
            } else {
                overflow.push((idx, qn));
            }
        }

        overflow.sort_by(|a, b| {
            onset_tick(&a.1)
                .cmp(&onset_tick(&b.1))
                .then_with(|| a.1.pitch.cmp(&b.1.pitch))
                .then_with(|| a.0.cmp(&b.0))
        });

        for (idx, mut qn) in overflow {
            let s_tk = onset_tick(&qn);
            let d_tk = dur_tick(&qn);
            let p = qn.pitch;
            let pref_order: Vec<usize> = if max_v == 2 && p < 65 {
                vec![2, 1]
            } else {
                (1..=max_v).collect()
            };

            let mut chosen_v: Option<usize> = None;
            for &cand_v in &pref_order {
                if has_exact_slot(&lanes, cand_v, s_tk, d_tk, p) {
                    chosen_v = Some(cand_v);
                    break;
                }
            }
            if chosen_v.is_none() {
                for &cand_v in &pref_order {
                    if lane_free(&lanes, cand_v, s_tk, s_tk + d_tk) {
                        chosen_v = Some(cand_v);
                        break;
                    }
                }
            }
            let cv = chosen_v.unwrap_or(pref_order[0]);
            qn.voice = cv as i32;
            lanes.get_mut(&cv).unwrap().push((idx, qn));
        }

        // First pass: move colliding unequal-duration groups at same onset to a free lane in 1..=max_v
        for v_num in 1..=max_v {
            let cur_lane = std::mem::take(lanes.get_mut(&v_num).unwrap());
            let mut by_on: BTreeMap<i32, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
            for item in cur_lane {
                by_on.entry(onset_tick(&item.1)).or_default().push(item);
            }
            let mut new_lane_items: Vec<(usize, QuantizedNote)> = Vec::new();
            for (tk, grp) in by_on {
                let first_dur = grp.first().map(|(_, q)| dur_tick(q)).unwrap_or(1);
                let all_same_dur = grp.iter().all(|(_, q)| dur_tick(q) == first_dur);
                if all_same_dur {
                    new_lane_items.extend(grp);
                    continue;
                }

                let anchor_d = if v_num == 1 {
                    let anc = grp
                        .iter()
                        .max_by(|a, b| {
                            a.1.pitch
                                .cmp(&b.1.pitch)
                                .then_with(|| dur_tick(&a.1).cmp(&dur_tick(&b.1)))
                                .then_with(|| b.0.cmp(&a.0))
                        })
                        .unwrap();
                    dur_tick(&anc.1)
                } else {
                    let anc = grp
                        .iter()
                        .min_by(|a, b| {
                            a.1.pitch
                                .cmp(&b.1.pitch)
                                .then_with(|| (-dur_tick(&a.1)).cmp(&(-dur_tick(&b.1))))
                                .then_with(|| a.0.cmp(&b.0))
                        })
                        .unwrap();
                    dur_tick(&anc.1)
                };

                for (idx, qn) in grp {
                    let d_tk = dur_tick(&qn);
                    if d_tk == anchor_d {
                        new_lane_items.push((idx, qn));
                        continue;
                    }
                    let mut moved = false;
                    for alt_v in 1..=max_v {
                        if alt_v == v_num {
                            continue;
                        }
                        if has_exact_slot(&lanes, alt_v, tk, d_tk, qn.pitch)
                            || lane_free(&lanes, alt_v, tk, tk + d_tk)
                        {
                            let mut moved_qn = qn.clone();
                            moved_qn.voice = alt_v as i32;
                            lanes.get_mut(&alt_v).unwrap().push((idx, moved_qn));
                            moved = true;
                            break;
                        }
                    }
                    if !moved {
                        new_lane_items.push((idx, qn));
                    }
                }
            }
            lanes.insert(v_num, new_lane_items);
        }

        // Second pass: harmonize remaining same-onset durations & trim overlaps in each lane 1..=max_v
        let mut kept_by_v: BTreeMap<usize, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
        for v_num in 1..=max_v {
            let mut by_on: BTreeMap<i32, Vec<(usize, QuantizedNote)>> = BTreeMap::new();
            for item in lanes.remove(&v_num).unwrap_or_default() {
                by_on.entry(onset_tick(&item.1)).or_default().push(item);
            }
            let on_ticks: Vec<i32> = by_on.keys().copied().collect();
            let mut lane_kept: Vec<(usize, QuantizedNote)> = Vec::new();
            for (k, tk) in on_ticks.iter().enumerate() {
                let grp = &by_on[tk];
                let anchor_qn = if v_num == 1 {
                    &grp.iter().max_by(|a, b| cmp_v1_anchor_max(a, b)).unwrap().1
                } else {
                    &grp.iter().min_by(|a, b| cmp_v2_anchor_min(a, b)).unwrap().1
                };
                let mut target_dur = dur_tick(anchor_qn);
                if k + 1 < on_ticks.len() {
                    let gap = on_ticks[k + 1] - tk;
                    target_dur = target_dur.min(gap.max(1));
                }
                for (idx, qn) in grp {
                    let adjusted = set_note_dur_ticks(qn, target_dur, grid, callbacks)?;
                    lane_kept.push((*idx, adjusted));
                }
            }
            out.extend(lane_kept.iter().cloned());
            kept_by_v.insert(v_num, lane_kept);
        }

        out.extend(place_grace_notes_within_voice_cap(
            &grace,
            &kept_by_v,
            max_v,
            &ref_by_tick,
            grid,
            callbacks,
        )?);
    }

    out.sort_by_key(|(idx, _)| *idx);
    Ok(out)
}

/// Pure, non-destructive simplification over `notes`, preserving surviving original indices.
pub fn simplify_notes_with_indices(
    notes: &[QuantizedNote],
    config: &SimplifyConfig,
    grid: SimplifyGrid<'_>,
    mut callbacks: Option<&mut dyn SimplifyGridCallbacks>,
) -> Result<SimplifyNotesOutput, EngravingError> {
    if config.mode != "clean" && config.mode != "easy" {
        return Err(EngravingError::InvalidSimplifyMode(format!(
            "Unsupported SimplifyConfig.mode: {:?}; expected 'clean' or 'easy'.",
            config.mode
        )));
    }
    if notes.is_empty() {
        return Ok(SimplifyNotesOutput {
            notes: Vec::new(),
            source_indices: Vec::new(),
        });
    }

    let mut work_items: Vec<(usize, QuantizedNote)> = notes.iter().cloned().enumerate().collect();
    work_items = filter_ghost_notes(&work_items, config);
    work_items = cap_voices(&work_items, config, grid, &mut callbacks)?;
    if config.cap_chords {
        let capped_items = cap_chords(&work_items, config, grid, &mut callbacks)?;
        if capped_items != work_items {
            work_items = cap_voices(&capped_items, config, grid, &mut callbacks)?;
        }
    }
    work_items.sort_by_key(|(idx, _)| *idx);

    let mut out_notes = Vec::with_capacity(work_items.len());
    let mut source_indices = Vec::with_capacity(work_items.len());
    for (idx, qn) in work_items {
        source_indices.push(idx);
        out_notes.push(qn);
    }
    Ok(SimplifyNotesOutput {
        notes: out_notes,
        source_indices,
    })
}

/// Pure, non-destructive simplification returning fresh simplified [`QuantizedNote`]s.
pub fn simplify_notes(
    notes: &[QuantizedNote],
    config: &SimplifyConfig,
    grid: SimplifyGrid<'_>,
) -> Result<Vec<QuantizedNote>, EngravingError> {
    Ok(simplify_notes_with_indices(notes, config, grid, None)?.notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn mk_qn(
        id: &str,
        pitch: i32,
        on_q: f64,
        dur_q: f64,
        velocity: i32,
        staff: i32,
        voice: i32,
        is_grace: bool,
    ) -> QuantizedNote {
        let meas = (on_q / 4.0).floor() as i32 + 1;
        let bib = on_q - ((meas - 1) as f64) * 4.0;
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: on_q * 0.5,
            offset_sec: (on_q + dur_q) * 0.5,
            velocity,
            onset_beat: on_q,
            duration_beat: dur_q,
            onset_quarter: on_q,
            duration_quarter: dur_q,
            measure: meas,
            beat_in_measure: bib,
            subdivision: 4,
            staff,
            voice,
            step: "C".to_string(),
            alter: 0,
            octave: 4,
            is_grace,
            is_staccato: false,
            under_pedal: false,
        }
    }

    #[test]
    fn get_simplify_config_validates_and_normalizes() {
        assert_eq!(get_simplify_config(" CLEAN ").unwrap(), SimplifyConfig::clean());
        assert_eq!(get_simplify_config("Easy").unwrap(), SimplifyConfig::easy());
        assert!(get_simplify_config("hard").is_err());

        let mut bad_cfg = SimplifyConfig::clean();
        bad_cfg.mode = "CLEAN".to_string();
        assert!(simplify_notes(&[], &bad_cfg, SimplifyGrid::None).is_err());
    }

    #[test]
    fn ghost_filtering_protects_melody_bass_long_and_sole_beat_notes() {
        let mut ghost = mk_qn("b1_ghost", 64, 0.0, 0.125, 16, 1, 1, false);
        ghost.offset_sec = 0.06;
        let mut qmel = mk_qn("b2_qmel", 79, 1.0, 0.25, 18, 1, 1, false);
        qmel.offset_sec = 0.60;
        let mut qbass = mk_qn("b3_qbass", 36, 2.0, 0.25, 17, 2, 1, false);
        qbass.offset_sec = 1.10;
        let mut sole_lh = mk_qn("b4_sole_lh", 52, 3.0, 0.25, 16, 2, 1, false);
        sole_lh.offset_sec = 1.58;
        let qlong = mk_qn("b5_qlong", 64, 4.0, 1.0, 18, 1, 1, false);

        let notes = vec![
            mk_qn("b1_mel", 76, 0.0, 1.0, 92, 1, 1, false),
            ghost,
            mk_qn("b1_mid", 67, 0.0, 1.0, 82, 1, 1, false),
            mk_qn("b1_bass", 48, 0.0, 1.0, 90, 2, 1, false),
            qmel,
            mk_qn("b2_loud_inner", 67, 1.0, 1.0, 88, 1, 1, false),
            mk_qn("b2_bass", 43, 1.0, 1.0, 85, 2, 1, false),
            mk_qn("b3_mel", 72, 2.0, 1.0, 90, 1, 1, false),
            qbass,
            mk_qn("b3_lh_top", 55, 2.0, 1.0, 86, 2, 1, false),
            sole_lh,
            mk_qn("b4_rh_loud", 74, 3.0, 1.0, 90, 1, 1, false),
            mk_qn("b5_mel", 76, 4.0, 1.0, 90, 1, 1, false),
            qlong,
            mk_qn("b5_bass", 48, 4.0, 1.0, 88, 2, 1, false),
        ];

        let ts = TimeSignature {
            numerator: 4,
            denominator: 4,
        };
        for cfg in [SimplifyConfig::clean(), SimplifyConfig::easy()] {
            let out = simplify_notes(&notes, &cfg, SimplifyGrid::TimeSignature(ts)).unwrap();
            let ids: HashSet<String> = out.into_iter().map(|n| n.note_id).collect();
            assert!(!ids.contains("b1_ghost"));
            for prot in ["b1_mel", "b1_bass", "b2_qmel", "b3_qbass", "b4_sole_lh", "b5_qlong"] {
                assert!(ids.contains(prot));
            }
        }
    }

    #[test]
    fn clean_vs_easy_chord_capping_and_voice_capping() {
        let notes = vec![
            mk_qn("rh_c4", 60, 0.0, 2.0, 80, 1, 2, false),
            mk_qn("rh_e4", 64, 0.0, 2.0, 80, 1, 2, false),
            mk_qn("rh_g4", 67, 0.0, 2.0, 80, 1, 2, false),
            mk_qn("rh_c5", 72, 0.0, 2.0, 80, 1, 1, false),
            mk_qn("lh_c2", 36, 0.0, 2.0, 80, 2, 2, false),
            mk_qn("lh_g2", 43, 0.0, 2.0, 80, 2, 2, false),
            mk_qn("lh_g3", 55, 0.0, 2.0, 80, 2, 1, false),
            mk_qn("rh_f4_v2", 65, 1.0, 1.0, 80, 1, 2, false),
            mk_qn("g7_g4", 67, 4.0, 4.0, 80, 1, 1, false),
            mk_qn("g7_b4", 71, 4.0, 4.0, 80, 1, 1, false),
            mk_qn("g7_d5", 74, 4.0, 4.0, 80, 1, 1, false),
            mk_qn("g7_f5", 77, 4.0, 4.0, 80, 1, 1, false),
            mk_qn("g7_lh", 43, 4.0, 4.0, 80, 2, 1, false),
        ];

        let ts = TimeSignature {
            numerator: 4,
            denominator: 4,
        };
        let clean = simplify_notes(
            &notes,
            &SimplifyConfig::clean(),
            SimplifyGrid::TimeSignature(ts),
        )
        .unwrap();
        assert!(clean.iter().all(|n| n.voice == 1 || n.voice == 2));

        let easy = simplify_notes(
            &notes,
            &SimplifyConfig::easy(),
            SimplifyGrid::TimeSignature(ts),
        )
        .unwrap();
        assert!(easy.iter().all(|n| n.voice == 1));
        let mut easy_b1_rh: Vec<i32> = easy
            .iter()
            .filter(|n| n.staff == 1 && n.onset_quarter == 0.0)
            .map(|n| n.pitch)
            .collect();
        easy_b1_rh.sort_unstable();
        assert_eq!(easy_b1_rh, vec![64, 67, 72]);
        let mut easy_b1_lh: Vec<i32> = easy
            .iter()
            .filter(|n| n.staff == 2 && n.onset_quarter == 0.0)
            .map(|n| n.pitch)
            .collect();
        easy_b1_lh.sort_unstable();
        assert_eq!(easy_b1_lh, vec![36, 43]);

        let mel_c5 = easy
            .iter()
            .find(|n| n.staff == 1 && n.onset_quarter == 0.0 && n.pitch == 72)
            .unwrap();
        assert!((mel_c5.duration_quarter - 1.0).abs() < 1e-6);

        let mut easy_g7: Vec<i32> = easy
            .iter()
            .filter(|n| n.staff == 1 && n.onset_quarter == 4.0)
            .map(|n| n.pitch)
            .collect();
        easy_g7.sort_unstable();
        assert_eq!(easy_g7, vec![71, 74, 77]);
    }

    #[test]
    fn grace_snapping_near_hold_boundary_and_orphan_drop() {
        let mut grace_near = mk_qn("gr_near", 84, 3.9166667, 0.05, 80, 1, 1, true);
        grace_near.onset_sec = 2.35;
        grace_near.offset_sec = 2.39;
        let mut grace_deep = mk_qn("gr_deep", 80, 2.0, 0.05, 80, 1, 1, true);
        grace_deep.onset_sec = 1.0;
        grace_deep.offset_sec = 1.04;

        let notes = vec![
            mk_qn("h1", 86, 1.5, 2.5, 80, 1, 1, false),
            mk_qn("h2", 69, 1.5, 2.5, 80, 1, 2, false),
            grace_near,
            grace_deep,
            mk_qn("m2_dn", 83, 4.0, 1.0, 80, 1, 1, false),
        ];
        let ts = TimeSignature {
            numerator: 4,
            denominator: 4,
        };
        let out = simplify_notes(
            &notes,
            &SimplifyConfig::clean(),
            SimplifyGrid::TimeSignature(ts),
        )
        .unwrap();
        let ids: HashSet<String> = out.iter().map(|n| n.note_id.clone()).collect();
        assert!(ids.contains("gr_near"));
        assert!(!ids.contains("gr_deep"));
        let snapped = out.iter().find(|n| n.note_id == "gr_near").unwrap();
        assert_eq!(snapped.onset_quarter, 4.0);
        assert_eq!(snapped.measure, 2);
        assert_eq!(snapped.voice, 1);
    }
}

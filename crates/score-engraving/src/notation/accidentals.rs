//! Pitch spelling fallback, augmented-unison respelling, and measure-level accidental tracking.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use score_domain::vocabulary::{DIATONIC_STEPS, STEP_NATURAL_PC};

use crate::interpretation::ottava::OttavaSpan;
use crate::layout::UnfoldedLayout;

use super::chord_records::ChordRecord;
use super::grace::{cluster_grace_note_indices, MeasureGraceNote};

const PC_TO_DEFAULT_SPELLING: [(&str, i32); 12] = [
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
];

#[inline]
pub fn step_to_diatonic(step: &str) -> Option<usize> {
    match step {
        "C" => Some(0),
        "D" => Some(1),
        "E" => Some(2),
        "F" => Some(3),
        "G" => Some(4),
        "A" => Some(5),
        "B" => Some(6),
        _ => None,
    }
}

#[inline]
pub fn step_to_pc(step: &str) -> Option<i32> {
    match step {
        "C" => Some(0),
        "D" => Some(2),
        "E" => Some(4),
        "F" => Some(5),
        "G" => Some(7),
        "A" => Some(9),
        "B" => Some(11),
        _ => None,
    }
}

#[inline]
pub fn alter_to_accidental(alter: i32) -> Option<&'static str> {
    match alter {
        -2 => Some("flat-flat"),
        -1 => Some("flat"),
        0 => Some("natural"),
        1 => Some("sharp"),
        2 => Some("double-sharp"),
        _ => None,
    }
}

/// Return `(step, alter, octave)` trusting spelled fields only when they reconstruct `pitch`.
pub fn resolve_note_spelling(pitch: i32, step: &str, alter: i32, octave: i32) -> (String, i32, i32) {
    if let Some(pc) = step_to_pc(step) {
        if (-2..=2).contains(&alter) && 12 * (octave + 1) + pc + alter == pitch {
            return (step.to_string(), alter, octave);
        }
    }
    let (def_step, def_alter) = PC_TO_DEFAULT_SPELLING[pitch.rem_euclid(12) as usize];
    let def_octave = pitch.div_euclid(12) - 1;
    (def_step.to_string(), def_alter, def_octave)
}

/// Return active key-signature chromatic alteration per diatonic step (`0=C..6=B`) for `fifths in -7..+7`.
pub fn key_sig_alters(fifths: i32) -> [i32; 7] {
    const SHARP_STEPS: [usize; 7] = [3, 0, 4, 1, 5, 2, 6]; // F, C, G, D, A, E, B
    const FLAT_STEPS: [usize; 7] = [6, 2, 5, 1, 4, 0, 3]; // B, E, A, D, G, C, F
    let mut alters = [0i32; 7];
    let f = fifths.clamp(-7, 7);
    if f > 0 {
        for &sid in SHARP_STEPS.iter().take(f as usize) {
            alters[sid] = 1;
        }
    } else if f < 0 {
        for &sid in FLAT_STEPS.iter().take((-f) as usize) {
            alters[sid] = -1;
        }
    }
    alters
}

#[inline]
fn morph_to_exact_spelling(midi_pitch: i32, morph: i32) -> Option<(&'static str, i32, i32)> {
    let m = morph.rem_euclid(7) as usize;
    let pc = midi_pitch.rem_euclid(12);
    let nat_pc = STEP_NATURAL_PC[m];
    let mut diff = (pc - nat_pc).rem_euclid(12);
    if diff > 6 {
        diff -= 12;
    }
    if diff.abs() > 2 {
        return None;
    }
    let step = DIATONIC_STEPS[m];
    let octave = (midi_pitch - diff).div_euclid(12) - 1;
    Some((step, diff, octave))
}

#[inline]
fn minor_leading_tone_spelling(key_fifths: i32) -> (i32, &'static str, i32) {
    let f = key_fifths.clamp(-7, 7);
    let tpc = f + 8;
    let pc = (7 * tpc).rem_euclid(12);
    let step = DIATONIC_STEPS[(4 * tpc).rem_euclid(7) as usize];
    let alter = (tpc + 1).div_euclid(7);
    (pc, step, alter)
}

/// Respell simultaneous augmented unisons (e.g. `E5 + E#5 -> E5 + F5`) in a chord into minor 2nds.
pub fn resolve_chord_augmented_unison_spellings(
    pitches: &[i32],
    spellings: &[(String, i32, i32)],
    key_fifths: i32,
    key_mode: &str,
    mutable_mask: Option<&[bool]>,
) -> Vec<(String, i32, i32)> {
    let n = pitches.len();
    if n < 2 || spellings.len() != n {
        return spellings.to_vec();
    }
    if let Some(mask) = mutable_mask {
        if mask.len() != n {
            return spellings.to_vec();
        }
    }

    let mut out = spellings.to_vec();
    let mut uniq_p: Vec<i32> = pitches.to_vec();
    uniq_p.sort_unstable();
    uniq_p.dedup();

    let mut cluster_pitches: HashSet<i32> = HashSet::new();
    let mut run_start = 0usize;
    while run_start < uniq_p.len() {
        let mut run_end = run_start + 1;
        while run_end < uniq_p.len() && uniq_p[run_end] == uniq_p[run_end - 1] + 1 {
            run_end += 1;
        }
        if run_end - run_start >= 3 {
            for &p in &uniq_p[run_start..run_end] {
                cluster_pitches.insert(p);
            }
        }
        run_start = run_end;
    }

    let ks_alters = key_sig_alters(key_fifths);
    let lead_sp = if key_mode == "minor" {
        Some(minor_leading_tone_spelling(key_fifths))
    } else {
        None
    };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&idx| pitches[idx]);

    let is_mut = |idx: usize| -> bool { mutable_mask.map_or(true, |m| m[idx]) };

    for pos_a in 0..n {
        let ia = order[pos_a];
        let pa = pitches[ia];
        if cluster_pitches.contains(&pa) {
            continue;
        }
        for pos_b in (pos_a + 1)..n {
            let ib = order[pos_b];
            let pb = pitches[ib];
            if pb - pa > 1 {
                break;
            }
            if pb == pa || cluster_pitches.contains(&pb) {
                continue;
            }
            if out[ia].0 != out[ib].0 || out[ia].2 != out[ib].2 {
                continue;
            }
            if !is_mut(ia) && !is_mut(ib) {
                continue;
            }
            let Some(cur_m) = step_to_diatonic(&out[ia].0) else {
                continue;
            };

            let sa = out[ia].0.clone();
            let aa = out[ia].1;
            let sb = out[ib].0.clone();
            let ab = out[ib].1;

            let tries = [
                (ib, pb, ((cur_m as i32) + 1).rem_euclid(7), pa, &sa, aa),
                (ia, pa, ((cur_m as i32) - 1).rem_euclid(7), pb, &sb, ab),
            ];

            let mut best_sc = f64::NEG_INFINITY;
            let mut best: Option<(usize, i32, (&'static str, i32, i32))> = None;

            for &(idx_chg, p_chg, target_m, kept_p, kept_step, kept_alt) in &tries {
                if !is_mut(idx_chg) {
                    continue;
                }
                let Some(cand_sp) = morph_to_exact_spelling(p_chg, target_m) else {
                    continue;
                };
                let (n_step, n_alt, n_oct) = cand_sp;
                let n_step_id = step_to_diatonic(n_step).unwrap_or(0);
                let kept_step_id = step_to_diatonic(kept_step);

                let collides_other = (0..n).any(|k| {
                    pitches[k] != p_chg && out[k].0 == n_step && out[k].2 == n_oct
                });

                let mut sc = 0.0f64;
                if collides_other {
                    sc -= 100.0;
                }
                if n_alt.abs() > 1 {
                    sc -= 50.0;
                }
                sc -= 2.0 * (n_alt.abs() as f64);
                if n_alt == ks_alters[n_step_id] {
                    sc += 3.0;
                }
                if let Some(ksid) = kept_step_id {
                    if kept_alt == ks_alters[ksid] {
                        sc += 0.5;
                    }
                }
                if (key_fifths > 0 && n_alt < 0) || (key_fifths < 0 && n_alt > 0) {
                    sc -= 1.5;
                }
                if let Some((lp_pc, lp_step, lp_alt)) = lead_sp {
                    let chg_match =
                        p_chg.rem_euclid(12) == lp_pc && n_step == lp_step && n_alt == lp_alt;
                    let kept_match =
                        kept_p.rem_euclid(12) == lp_pc && kept_step == lp_step && kept_alt == lp_alt;
                    if chg_match || kept_match {
                        sc += 58.0;
                    }
                }
                if sc > best_sc {
                    best_sc = sc;
                    best = Some((idx_chg, p_chg, cand_sp));
                }
            }

            if let Some((best_idx, best_p, (bs, ba, bo))) = best {
                if best_sc > -40.0 || out[best_idx].1.abs() > 1 {
                    for k in 0..n {
                        if pitches[k] == best_p && is_mut(k) {
                            out[k] = (bs.to_string(), ba, bo);
                        }
                    }
                }
            }
        }
    }

    out
}

/// Respell simultaneous same-voice augmented unisons across full tie chains and grace chords.
pub fn fix_chord_augmented_unisons_in_records(
    records_by_msv: &mut BTreeMap<(i32, i32, i32), Vec<ChordRecord>>,
    key_by_measure: &BTreeMap<i32, (i32, String)>,
    grace_by_msv: Option<&mut BTreeMap<(i32, i32, i32), BTreeMap<i32, Vec<MeasureGraceNote>>>>,
) {
    type SegCoord = ((i32, i32, i32), usize, usize);
    let mut chain_by_key: BTreeMap<(i32, i32, i32, i32), Vec<SegCoord>> = BTreeMap::new();
    for (&msv @ (_m, staff, voice), recs) in records_by_msv.iter() {
        for (rec_idx, rec) in recs.iter().enumerate() {
            for (seg_idx, seg) in rec.notes.iter().enumerate() {
                chain_by_key
                    .entry((seg.tie_group_id, seg.pitch, staff, voice))
                    .or_default()
                    .push((msv, rec_idx, seg_idx));
            }
        }
    }

    let keys: Vec<(i32, i32, i32)> = records_by_msv.keys().copied().collect();
    for msv @ (m, staff, voice) in keys {
        let (kf, km) = key_by_measure
            .get(&m)
            .map(|(f, md)| (*f, if md.is_empty() { "major" } else { md.as_str() }))
            .unwrap_or((0, "major"));
        let n_recs = records_by_msv[&msv].len();
        for rec_idx in 0..n_recs {
            let chord_len = records_by_msv[&msv][rec_idx].notes.len();
            if chord_len < 2 {
                continue;
            }
            let pitches: Vec<i32>;
            let spellings: Vec<(String, i32, i32)>;
            let mut_mask: Vec<bool>;
            let chain_keys: Vec<(i32, i32, i32, i32)>;
            {
                let chord = &records_by_msv[&msv][rec_idx].notes;
                pitches = chord.iter().map(|s| s.pitch).collect();
                spellings = chord
                    .iter()
                    .map(|s| (s.step.clone(), s.alter, s.octave))
                    .collect();
                mut_mask = chord.iter().map(|s| !s.tie_stop).collect();
                chain_keys = chord
                    .iter()
                    .map(|s| (s.tie_group_id, s.pitch, staff, voice))
                    .collect();
            }
            if !mut_mask.iter().any(|&b| b) {
                continue;
            }
            let resolved =
                resolve_chord_augmented_unison_spellings(&pitches, &spellings, kf, km, Some(&mut_mask));
            for seg_idx in 0..chord_len {
                if resolved[seg_idx] != spellings[seg_idx] {
                    let (ns, na, no) = &resolved[seg_idx];
                    if let Some(coords) = chain_by_key.get(&chain_keys[seg_idx]) {
                        for &(c_msv, c_rec, c_seg) in coords {
                            let target = &mut records_by_msv.get_mut(&c_msv).unwrap()[c_rec].notes[c_seg];
                            target.step = ns.clone();
                            target.alter = *na;
                            target.octave = *no;
                        }
                    } else {
                        let target = &mut records_by_msv.get_mut(&msv).unwrap()[rec_idx].notes[seg_idx];
                        target.step = ns.clone();
                        target.alter = *na;
                        target.octave = *no;
                    }
                }
            }
        }
    }

    if let Some(g_map_all) = grace_by_msv {
        for (&(m, _staff, _voice), g_by_on) in g_map_all.iter_mut() {
            let (kf, km) = key_by_measure
                .get(&m)
                .map(|(f, md)| (*f, if md.is_empty() { "major" } else { md.as_str() }))
                .unwrap_or((0, "major"));
            for g_list in g_by_on.values_mut() {
                if g_list.len() < 2 {
                    continue;
                }
                for cl in cluster_grace_note_indices(g_list) {
                    if cl.len() < 2 {
                        continue;
                    }
                    let pitches: Vec<i32> = cl.iter().map(|&idx| g_list[idx].pitch).collect();
                    let spellings: Vec<(String, i32, i32)> = cl
                        .iter()
                        .map(|&idx| {
                            let g = &g_list[idx];
                            (g.step.clone(), g.alter, g.octave)
                        })
                        .collect();
                    let resolved =
                        resolve_chord_augmented_unison_spellings(&pitches, &spellings, kf, km, None);
                    for (pos, &idx) in cl.iter().enumerate() {
                        if resolved[pos] != spellings[pos] {
                            let g = &mut g_list[idx];
                            g.step = resolved[pos].0.clone();
                            g.alter = resolved[pos].1;
                            g.octave = resolved[pos].2;
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum AccItem {
    Note {
        voice: i32,
        rec_idx: usize,
        seg_idx: usize,
        pitch: i32,
        tie_group_id: i32,
        tie_stop: bool,
        alter: i32,
        octave: i32,
    },
    Grace {
        voice: i32,
        onset: i32,
        grace_idx: usize,
        pitch: i32,
        order_idx: usize,
        alter: i32,
        octave: i32,
    },
}

/// Populate `accidental` in chronological onset-batched order per `(measure, staff)`.
pub fn assign_measure_accidentals(
    records_by_msv: &mut BTreeMap<(i32, i32, i32), Vec<ChordRecord>>,
    layout: &UnfoldedLayout,
    key_by_measure: &BTreeMap<i32, (i32, String)>,
    mut grace_by_msv: Option<&mut BTreeMap<(i32, i32, i32), BTreeMap<i32, Vec<MeasureGraceNote>>>>,
    ottava_spans: Option<&[OttavaSpan]>,
) {
    let mut voices_by_ms: BTreeMap<(i32, i32), BTreeSet<i32>> = BTreeMap::new();
    for &(m_k, st_k, v_k) in records_by_msv.keys() {
        voices_by_ms.entry((m_k, st_k)).or_default().insert(v_k);
    }
    if let Some(ref g_all) = grace_by_msv {
        for &(m_k, st_k, v_k) in g_all.keys() {
            voices_by_ms.entry((m_k, st_k)).or_default().insert(v_k);
        }
    }

    let mut ottava_by_staff: BTreeMap<i32, Vec<(i32, i32, i32)>> = BTreeMap::new();
    if let Some(spans) = ottava_spans {
        for sp in spans {
            let st_o = if sp.staff == 1 || sp.staff == 2 {
                sp.staff
            } else {
                1
            };
            if !(layout.first_measure <= sp.start_measure && sp.start_measure <= layout.last_measure)
            {
                continue;
            }
            if !(layout.first_measure <= sp.end_measure && sp.end_measure <= layout.last_measure) {
                continue;
            }
            let g_start = layout.starts[&sp.start_measure] + sp.start_div;
            let g_end = layout.starts[&sp.end_measure] + sp.end_div;
            if g_end <= g_start {
                continue;
            }
            let oct_steps = ((((sp.size - 1) as f64) / 7.0).round_ties_even() as i32).max(1);
            let delta_oct = if sp.shift_type == "down" {
                -oct_steps
            } else {
                oct_steps
            };
            ottava_by_staff
                .entry(st_o)
                .or_default()
                .push((g_start, g_end, delta_oct));
        }
    }

    let written_octave = |staff_num: i32, m_k: i32, on_rel: i32, sound_oct: i32| -> i32 {
        let g_pos = layout.starts[&m_k] + on_rel;
        if let Some(ivs) = ottava_by_staff.get(&staff_num) {
            for &(gs, ge, d_oct) in ivs {
                if gs <= g_pos && g_pos < ge {
                    return sound_oct + d_oct;
                }
            }
        }
        sound_oct
    };

    for m in layout.first_measure..=layout.last_measure {
        let kf_m = key_by_measure.get(&m).map_or(0, |k| k.0);
        let ks_alters = key_sig_alters(kf_m);

        for staff in [1i32, 2i32] {
            let mut by_batch: BTreeMap<(i32, i32, usize), Vec<AccItem>> = BTreeMap::new();
            if let Some(voices) = voices_by_ms.get(&(m, staff)) {
                for &voice in voices {
                    if let Some(recs) = records_by_msv.get(&(m, staff, voice)) {
                        for (rec_idx, rec) in recs.iter().enumerate() {
                            for (seg_idx, seg) in rec.notes.iter().enumerate() {
                                by_batch
                                    .entry((seg.onset_div, 1, 0))
                                    .or_default()
                                    .push(AccItem::Note {
                                        voice,
                                        rec_idx,
                                        seg_idx,
                                        pitch: seg.pitch,
                                        tie_group_id: seg.tie_group_id,
                                        tie_stop: seg.tie_stop,
                                        alter: seg.alter,
                                        octave: seg.octave,
                                    });
                            }
                        }
                    }
                    if let Some(ref g_all) = grace_by_msv {
                        if let Some(g_by_on) = g_all.get(&(m, staff, voice)) {
                            for (&g_on, g_list) in g_by_on {
                                for (cl_idx, cl) in
                                    cluster_grace_note_indices(g_list).into_iter().enumerate()
                                {
                                    for g_idx in cl {
                                        let g = &g_list[g_idx];
                                        by_batch
                                            .entry((g_on, 0, cl_idx))
                                            .or_default()
                                            .push(AccItem::Grace {
                                                voice,
                                                onset: g_on,
                                                grace_idx: g_idx,
                                                pitch: g.pitch,
                                                order_idx: g.order_idx,
                                                alter: g.alter,
                                                octave: g.octave,
                                            });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut active_alter: BTreeMap<(String, i32), Option<i32>> = BTreeMap::new();
            for (batch_key, items) in by_batch {
                let snapshot = active_alter.clone();
                let mut fresh_by_pos: BTreeMap<(String, i32), Vec<AccItem>> = BTreeMap::new();
                let batch_on = batch_key.0;

                for item in items {
                    match item {
                        AccItem::Note {
                            voice,
                            rec_idx,
                            seg_idx,
                            tie_stop,
                            octave,
                            ..
                        } => {
                            let seg = &mut records_by_msv
                                .get_mut(&(m, staff, voice))
                                .unwrap()[rec_idx]
                                .notes[seg_idx];
                            seg.accidental = None;
                            if !tie_stop {
                                let w_oct = written_octave(staff, m, batch_on, octave);
                                fresh_by_pos
                                    .entry((seg.step.clone(), w_oct))
                                    .or_default()
                                    .push(item);
                            }
                        }
                        AccItem::Grace {
                            voice,
                            onset,
                            grace_idx,
                            octave,
                            ..
                        } => {
                            if let Some(ref mut g_all) = grace_by_msv {
                                let g = &mut g_all
                                    .get_mut(&(m, staff, voice))
                                    .unwrap()
                                    .get_mut(&onset)
                                    .unwrap()[grace_idx];
                                g.accidental = None;
                                let w_oct = written_octave(staff, m, batch_on, octave);
                                fresh_by_pos
                                    .entry((g.step.clone(), w_oct))
                                    .or_default()
                                    .push(item);
                            }
                        }
                    }
                }

                for ((step, w_oct), mut group) in fresh_by_pos {
                    group.sort_by_key(|it| match *it {
                        AccItem::Note {
                            voice,
                            pitch,
                            tie_group_id,
                            ..
                        } => (voice, pitch, tie_group_id as usize),
                        AccItem::Grace {
                            voice,
                            pitch,
                            order_idx,
                            ..
                        } => (voice, pitch, order_idx),
                    });

                    let distinct_alters: BTreeSet<i32> = group
                        .iter()
                        .map(|it| match *it {
                            AccItem::Note { alter, .. } | AccItem::Grace { alter, .. } => alter,
                        })
                        .collect();

                    let mut set_acc = |it: AccItem, acc: Option<&'static str>| match it {
                        AccItem::Note {
                            voice,
                            rec_idx,
                            seg_idx,
                            ..
                        } => {
                            records_by_msv.get_mut(&(m, staff, voice)).unwrap()[rec_idx].notes
                                [seg_idx]
                                .accidental = acc;
                        }
                        AccItem::Grace {
                            voice,
                            onset,
                            grace_idx,
                            ..
                        } => {
                            if let Some(ref mut g_all) = grace_by_msv {
                                g_all
                                    .get_mut(&(m, staff, voice))
                                    .unwrap()
                                    .get_mut(&onset)
                                    .unwrap()[grace_idx]
                                    .accidental = acc;
                            }
                        }
                    };

                    if distinct_alters.len() == 1 {
                        let a = *distinct_alters.iter().next().unwrap();
                        let key = (step.clone(), w_oct);
                        let expected = match snapshot.get(&key) {
                            Some(opt) => *opt,
                            None => Some(step_to_diatonic(&step).map_or(0, |sid| ks_alters[sid])),
                        };
                        if expected.is_none_or(|exp| a != exp) {
                            set_acc(group[0], alter_to_accidental(a));
                        }
                        active_alter.insert(key, Some(a));
                    } else {
                        let mut seen_alt = HashSet::new();
                        for it in group {
                            let s_alt = match it {
                                AccItem::Note { alter, .. } | AccItem::Grace { alter, .. } => alter,
                            };
                            if seen_alt.insert(s_alt) {
                                set_acc(it, alter_to_accidental(s_alt));
                            }
                        }
                        active_alter.insert((step, w_oct), None);
                    }
                }
            }
        }
    }
}

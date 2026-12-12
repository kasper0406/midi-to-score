//! Simultaneous augmented-unison respelling for chords and MusicXML safeguards.

use std::collections::{BTreeMap, HashSet};

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::QuantizedNote;
use score_domain::numeric::{cmp_f64_numpy, round_ties_even};

use super::key::{
    key_sig_alters, minor_leading_tone_spelling, morph_to_exact_spelling, step_to_morph_id,
};
use super::segments::KeySegment;

/// Respell simultaneous augmented unisons (e.g. `E5 + E#5` -> `E5 + F5`) in a chord into minor 2nds.
pub fn resolve_chord_augmented_unison_spellings(
    pitches: &[i32],
    spellings: &[(String, i32, i32)],
    key_fifths: i32,
    key_mode: &str,
    mutable_mask: Option<&[bool]>,
) -> ScoreResult<Vec<(String, i32, i32)>> {
    let n = pitches.len();
    if spellings.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "spellings length ({}) != pitches length ({n})",
            spellings.len()
        )));
    }
    if n < 2 {
        return Ok(spellings.to_vec());
    }
    if let Some(mask) = mutable_mask {
        if mask.len() != n {
            return Err(ScoreError::InvalidArgument(format!(
                "mutable_mask length ({}) != pitches length ({n})",
                mask.len()
            )));
        }
    }

    let mut out = spellings.to_vec();

    // Identify pitches belonging to >=3-note consecutive chromatic clusters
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
            let Some(cur_m) = step_to_morph_id(&out[ia].0) else {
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
                let n_step_id = step_to_morph_id(n_step).unwrap_or(0);
                let kept_step_id = step_to_morph_id(kept_step);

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
                    let chg_match = p_chg.rem_euclid(12) == lp_pc && n_step == lp_step && n_alt == lp_alt;
                    let kept_match = kept_p.rem_euclid(12) == lp_pc && kept_step == lp_step && kept_alt == lp_alt;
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

    Ok(out)
}

/// Post-pass over simultaneous same-voice chords to eliminate augmented unisons.
/// Returns the number of notes whose spelling was modified.
pub fn fix_simultaneous_augmented_unisons(
    notes: &mut [QuantizedNote],
    default_fifths: i32,
    default_mode: &str,
    key_segments: Option<&[KeySegment]>,
    divisions_per_quarter: i32,
) -> usize {
    if notes.len() < 2 {
        return 0;
    }

    let mut buckets: BTreeMap<(i32, i32, i32, i64, bool), Vec<usize>> = BTreeMap::new();
    for (idx, nt) in notes.iter().enumerate() {
        let on_tick = round_ties_even(nt.onset_quarter * (divisions_per_quarter as f64)) as i64;
        let key = (nt.measure, nt.staff, nt.voice, on_tick, nt.is_grace);
        buckets.entry(key).or_default().push(idx);
    }

    let mut changed = 0usize;
    for ((meas, _st, _vo, _on_tick, is_gr), raw_idxs) in buckets {
        if raw_idxs.len() < 2 {
            continue;
        }
        let clusters: Vec<Vec<usize>> = if is_gr {
            let mut ordered = raw_idxs;
            ordered.sort_by(|&a, &b| {
                cmp_f64_numpy(notes[a].onset_sec, notes[b].onset_sec)
                    .then_with(|| notes[a].pitch.cmp(&notes[b].pitch))
                    .then_with(|| a.cmp(&b))
            });
            let mut cls: Vec<Vec<usize>> = Vec::new();
            for i in ordered {
                let t_i = notes[i].onset_sec;
                let p_i = notes[i].pitch;
                let can_merge = cls.last().is_some_and(|c| {
                    (t_i - notes[c[0]].onset_sec).abs() <= 0.030
                        && c.iter().all(|&k| notes[k].pitch != p_i)
                });
                if can_merge {
                    cls.last_mut().unwrap().push(i);
                } else {
                    cls.push(vec![i]);
                }
            }
            cls
        } else {
            vec![raw_idxs]
        };

        let mut kf = default_fifths;
        let mut km = if default_mode.is_empty() {
            "major"
        } else {
            default_mode
        };
        if let Some(segs) = key_segments {
            if !segs.is_empty() {
                let b0 = (meas - 1).max(0) as usize;
                let last_seg = segs.last().unwrap();
                kf = last_seg.fifths;
                km = if last_seg.mode.is_empty() {
                    "major"
                } else {
                    &last_seg.mode
                };
                for seg in segs {
                    if seg.start_bar <= b0 && b0 < seg.end_bar {
                        kf = seg.fifths;
                        km = if seg.mode.is_empty() {
                            "major"
                        } else {
                            &seg.mode
                        };
                        break;
                    }
                }
            }
        }

        for idxs in clusters {
            if idxs.len() < 2 {
                continue;
            }
            let pitches: Vec<i32> = idxs.iter().map(|&i| notes[i].pitch).collect();
            let spellings: Vec<(String, i32, i32)> = idxs
                .iter()
                .map(|&i| (notes[i].step.clone(), notes[i].alter, notes[i].octave))
                .collect();
            if let Ok(resolved) =
                resolve_chord_augmented_unison_spellings(&pitches, &spellings, kf, km, None)
            {
                for ((&i, old_sp), new_sp) in idxs.iter().zip(spellings.iter()).zip(resolved) {
                    if &new_sp != old_sp {
                        notes[i].step = new_sp.0;
                        notes[i].alter = new_sp.1;
                        notes[i].octave = new_sp.2;
                        changed += 1;
                    }
                }
            }
        }
    }

    changed
}

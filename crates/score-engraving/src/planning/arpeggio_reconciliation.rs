//! OSMD-safe rolled-chord (`<arpeggiate/>`) reconciliation and iterative rollback planning.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use score_domain::events::{PedalLine, QuantizedNote};

use crate::interpretation::ornaments::{
    detect_rolled_chords_with, BeatGridContext, RolledChordConfig,
};
use crate::layout::measures::{build_measure_layout, LayoutMetadata, UnfoldedLayout};
use crate::layout::bar_positions::GridInput;
use crate::notation::chord_records::{build_reconciled_chord_records, RecordsByMsv};
use crate::notation::split::split_notes_into_measures;

/// Return `arpeggiate_group_id`s that collide into a singleton or partial chord in any voice.
pub fn find_suppressed_arpeggio_groups(records_by_msv: &RecordsByMsv) -> BTreeSet<i32> {
    let mut grouped: BTreeMap<(i32, i32, i32, i32), Vec<(i32, &[_], &str)>> = BTreeMap::new();
    for (&(mk, st, vo), recs) in records_by_msv {
        for rec in recs {
            for seg in &rec.notes {
                if !seg.tie_stop {
                    if let (Some(dir), Some(gid)) =
                        (seg.arpeggiate_dir.as_deref(), seg.arpeggiate_group_id)
                    {
                        if dir == "up" || dir == "down" {
                            grouped
                                .entry((mk, st, rec.onset_div, gid))
                                .or_default()
                                .push((vo, &rec.notes, dir));
                        }
                    }
                }
            }
        }
    }

    let mut suppressed = BTreeSet::new();
    for ((_mk, _st, _on_d, gid), entries) in grouped {
        let mut voices_present = BTreeSet::new();
        let expected_dir = entries[0].2;
        let mut by_v_chord: BTreeMap<i32, &[crate::notation::split::MeasureNoteSeg]> =
            BTreeMap::new();
        for &(vo, uc, _) in &entries {
            voices_present.insert(vo);
            by_v_chord.insert(vo, uc);
        }
        let all_voice_chords_covered = by_v_chord.values().all(|uc| {
            uc.iter().all(|s| {
                !s.tie_stop
                    && s.arpeggiate_dir.as_deref() == Some(expected_dir)
                    && s.arpeggiate_group_id == Some(gid)
            })
        });
        if voices_present.len() == 1 {
            let uniq_chord = entries[0].1;
            let keep = uniq_chord.len() >= 2
                && entries.len() == uniq_chord.len()
                && all_voice_chords_covered;
            if !keep {
                suppressed.insert(gid);
            }
        } else if !(entries.len() >= 2 && all_voice_chords_covered) {
            suppressed.insert(gid);
        }
    }
    suppressed
}

/// Enforce OSMD 3.0.0 faithful rolled-chord engraving after final chord/voice reconciliation.
///
/// Clears invalid singleton / subset / cross-voice `<arpeggiate/>` marks in-place and returns
/// sorted `(measure, onset_div, staff)` italic `arp.` text events for clean cross-voice rolls.
pub fn reconcile_arpeggios_for_osmd(records_by_msv: &mut RecordsByMsv) -> Vec<(i32, i32, i32)> {
    // Pass 1: collect read-only metadata per (measure, staff, onset_div, gid) + clear tie_stop marks.
    #[derive(Clone)]
    struct GroupInfo {
        voices_present: BTreeSet<i32>,
        entry_count: usize,
        first_chord_len: usize,
        all_voice_chords_covered: bool,
    }

    let mut raw_entries: BTreeMap<(i32, i32, i32, Option<i32>), Vec<(i32, String)>> =
        BTreeMap::new();
    let mut chords_by_v_key: BTreeMap<(i32, i32, i32, Option<i32>), BTreeMap<i32, usize>> =
        BTreeMap::new();

    for (&(mk, st, vo), recs) in records_by_msv.iter_mut() {
        for rec in recs.iter_mut() {
            for seg in rec.notes.iter_mut() {
                if seg.tie_stop {
                    seg.arpeggiate_dir = None;
                    seg.arpeggiate_group_id = None;
                    continue;
                }
                if let Some(dir) = seg.arpeggiate_dir.as_deref() {
                    if dir == "up" || dir == "down" {
                        let k = (mk, st, rec.onset_div, seg.arpeggiate_group_id);
                        raw_entries
                            .entry(k)
                            .or_default()
                            .push((vo, dir.to_string()));
                        chords_by_v_key.entry(k).or_default().insert(vo, 0);
                    }
                }
            }
        }
    }

    if raw_entries.is_empty() {
        return Vec::new();
    }

    // Re-scan records immutably once to check `all_voice_chords_covered` accurately.
    let mut chord_lookup: BTreeMap<(i32, i32, i32, i32), &[crate::notation::split::MeasureNoteSeg]> =
        BTreeMap::new();
    for (&(mk, st, vo), recs) in records_by_msv.iter() {
        for rec in recs {
            if !rec.notes.is_empty() {
                chord_lookup.insert((mk, st, vo, rec.onset_div), &rec.notes);
            }
        }
    }

    let mut clear_keys: BTreeSet<(i32, i32, i32, Option<i32>)> = BTreeSet::new();
    let mut arp_text_events: BTreeSet<(i32, i32, i32)> = BTreeSet::new();

    let mut sorted_keys: Vec<(i32, i32, i32, Option<i32>)> = raw_entries.keys().copied().collect();
    sorted_keys.sort_by_key(|k| (k.0, k.1, k.2, k.3.unwrap_or(-1)));

    for key in sorted_keys {
        let (mk, st, on_d, gid) = key;
        let entries = &raw_entries[&key];
        let expected_dir = &entries[0].1;
        let mut voices_present = BTreeSet::new();
        for (vo, _) in entries {
            voices_present.insert(*vo);
        }
        let first_chord_len = chord_lookup
            .get(&(mk, st, entries[0].0, on_d))
            .map_or(0, |uc| uc.len());
        let all_voice_chords_covered = voices_present.iter().all(|&vo| {
            chord_lookup
                .get(&(mk, st, vo, on_d))
                .is_some_and(|uc| {
                    uc.iter().all(|s| {
                        !s.tie_stop
                            && s.arpeggiate_dir.as_deref() == Some(expected_dir.as_str())
                            && s.arpeggiate_group_id == gid
                    })
                })
        });
        let info = GroupInfo {
            voices_present,
            entry_count: entries.len(),
            first_chord_len,
            all_voice_chords_covered,
        };
        if info.voices_present.len() == 1 {
            let full_single_chord = info.first_chord_len >= 2
                && info.entry_count == info.first_chord_len
                && info.all_voice_chords_covered;
            if !full_single_chord {
                clear_keys.insert(key);
            }
        } else {
            clear_keys.insert(key);
            if info.entry_count >= 2 && info.all_voice_chords_covered {
                arp_text_events.insert((mk, on_d, st));
            }
        }
    }

    if !clear_keys.is_empty() {
        for (&(mk, st, _vo), recs) in records_by_msv.iter_mut() {
            for rec in recs.iter_mut() {
                for seg in rec.notes.iter_mut() {
                    if let Some(dir) = seg.arpeggiate_dir.as_deref() {
                        if (dir == "up" || dir == "down")
                            && clear_keys.contains(&(mk, st, rec.onset_div, seg.arpeggiate_group_id))
                        {
                            seg.arpeggiate_dir = None;
                            seg.arpeggiate_group_id = None;
                        }
                    }
                }
            }
        }
    }

    arp_text_events.into_iter().collect()
}

/// Assign distinct MusicXML `<arpeggiate number="1..6">` when >=2 independent groups share `(measure, onset_div)`.
pub fn assign_arpeggio_numbers(records_by_msv: &RecordsByMsv) -> BTreeMap<(i32, i32, i32), i32> {
    let mut arp_groups_at_onset: BTreeMap<(i32, i32), BTreeSet<(i32, i32)>> = BTreeMap::new();
    for (&(mk, _st, _vo), recs) in records_by_msv {
        for rec in recs {
            for seg in &rec.notes {
                if let (Some(dir), Some(gid)) =
                    (seg.arpeggiate_dir.as_deref(), seg.arpeggiate_group_id)
                {
                    if (dir == "up" || dir == "down") && !seg.tie_stop {
                        arp_groups_at_onset
                            .entry((mk, rec.onset_div))
                            .or_default()
                            .insert((seg.staff, gid));
                    }
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    for ((mk, on_d), gpairs) in arp_groups_at_onset {
        if gpairs.len() >= 2 {
            for (idx, (_st, gid)) in gpairs.into_iter().enumerate() {
                let num = (idx + 1) as i32;
                if num <= 6 {
                    out.insert((mk, on_d, gid), num);
                }
            }
        }
    }
    out
}

/// Build an [`UnfoldedLayout`] helper wrapper cleanly inside suppression rollback checks.
fn build_tmp_layout(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
) -> UnfoldedLayout {
    build_measure_layout(notes, pedal_lines, grid, layout_meta)
}

/// Run non-destructive OSMD-safe rolled-chord detection with iterative suppression rollback.
#[allow(clippy::too_many_arguments)]
pub fn apply_arpeggio_detection_with<F>(
    notes: &[QuantizedNote],
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    beat_grid_ctx: Option<&BeatGridContext>,
    pedal_lines: &[PedalLine],
    measure_map: &[(i32, f64)],
    config: Option<RolledChordConfig>,
    custom_beat_to_sec: Option<F>,
) -> (
    Vec<QuantizedNote>,
    Option<HashMap<usize, String>>,
    Option<HashMap<usize, i32>>,
)
where
    F: FnMut(f64) -> Option<f64>,
{
    if notes.is_empty() {
        return (notes.to_vec(), None, None);
    }
    let cfg = config.unwrap_or_default();
    let arp_res = detect_rolled_chords_with(
        notes,
        beat_grid_ctx,
        pedal_lines,
        measure_map,
        &cfg,
        custom_beat_to_sec,
    );
    if arp_res.groups.is_empty() {
        return (notes.to_vec(), None, None);
    }

    let mut cur_notes = arp_res.adjusted_notes;
    let mut arp_by_idx: HashMap<usize, String> =
        arp_res.arpeggiate_by_index.into_iter().collect();
    let mut gid_by_idx: HashMap<usize, i32> = arp_res
        .arpeggiate_group_by_index
        .into_iter()
        .map(|(k, v)| (k, v as i32))
        .collect();

    while !arp_by_idx.is_empty() && !gid_by_idx.is_empty() {
        let tmp_layout = build_tmp_layout(&cur_notes, pedal_lines, grid, layout_meta);
        let tmp_segs = split_notes_into_measures(
            &cur_notes,
            &tmp_layout,
            Some(&arp_by_idx),
            Some(&gid_by_idx),
        );
        let tmp_recs = build_reconciled_chord_records(&tmp_segs, &tmp_layout);
        let suppressed_gids = find_suppressed_arpeggio_groups(&tmp_recs);
        if suppressed_gids.is_empty() {
            break;
        }
        let mut changed = false;
        let snapshot: Vec<(usize, i32)> = gid_by_idx.iter().map(|(&k, &v)| (k, v)).collect();
        for (idx_n, gid_n) in snapshot {
            if suppressed_gids.contains(&gid_n) {
                if idx_n < notes.len() {
                    cur_notes[idx_n] = notes[idx_n].clone();
                }
                arp_by_idx.remove(&idx_n);
                gid_by_idx.remove(&idx_n);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        if arp_by_idx.is_empty() || gid_by_idx.is_empty() {
            return (notes.to_vec(), None, None);
        }
    }

    (
        cur_notes,
        if arp_by_idx.is_empty() {
            None
        } else {
            Some(arp_by_idx)
        },
        if gid_by_idx.is_empty() {
            None
        } else {
            Some(gid_by_idx)
        },
    )
}

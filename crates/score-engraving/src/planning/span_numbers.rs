//! Distinct MusicXML `number-level` (`1..max_num`) id allocation over XML document-order intervals.

use std::collections::{BTreeMap, BTreeSet};

/// Document-order position tuple: `(measure, sv_pos, tick, start_vs_stop_rank)`.
pub type DocOrderKey = (i32, usize, i32, i32);

/// Allocate distinct MusicXML `number-level` ids (`1..=max_num`) over XML doc-order intervals.
pub fn allocate_doc_span_numbers(
    intervals: &[(DocOrderKey, DocOrderKey, usize)],
    max_num: i32,
) -> BTreeMap<usize, i32> {
    let mut ordered: Vec<(DocOrderKey, DocOrderKey, usize)> = intervals.to_vec();
    ordered.sort();
    let mut active: Vec<(DocOrderKey, i32)> = Vec::new();
    let mut assigned = BTreeMap::new();

    for (s_key, e_key, orig_idx) in ordered {
        active.retain(|(ae, _)| *ae > s_key);
        let used: BTreeSet<i32> = active.iter().map(|&(_, anum)| anum).collect();
        let mut num = 1i32;
        while used.contains(&num) && num < max_num {
            num += 1;
        }
        assigned.insert(orig_idx, num);
        active.push((e_key, num));
    }

    assigned
}

//! Per-measure timeline mapping matching MusicXML layout and pickup-trim rules.

use std::collections::BTreeMap;

use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use serde::{Deserialize, Serialize};

use crate::interpretation::DIVISIONS_PER_QUARTER;

use super::bar_positions::{beat_to_sec_with, GridInput};
use super::measures::{build_measure_layout, LayoutMetadata, UnfoldedLayout};
use super::metre::time_sig_for_bar;

/// Single unfolded measure timeline row produced by [`build_measure_map`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasureMapEntry {
    pub measure: i32,
    pub is_pickup: bool,
    pub display_time_signature: String,
    pub nominal_time_signature: String,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start_quarter: f64,
    pub end_quarter: f64,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Build per-measure timeline mapping using exact MusicXML writer layout/pickup-trim rules.
pub fn build_measure_map_with<F>(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    grid: &GridInput<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    meta: &LayoutMetadata<'_>,
    mut custom_beat_to_sec: Option<F>,
) -> Vec<MeasureMapEntry>
where
    F: FnMut(f64) -> Option<f64>,
{
    if notes.is_empty() && grid.beats_sec.is_empty() {
        return Vec::new();
    }

    let grid_v2_obj = explicit_grid_v2.or(grid.grid_v2);
    let layout: UnfoldedLayout = build_measure_layout(notes, pedal_lines, grid, meta);
    let first_m = layout.first_measure;
    let last_m = layout.last_measure;

    let v2_metre_segs: Vec<(i32, i32, TimeSignature)> = if meta.metre_segments.is_none() {
        grid_v2_obj
            .map(|gv2| gv2.measure_time_signatures())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let metre_segments: Option<&[(i32, i32, TimeSignature)]> =
        if let Some(ms) = meta.metre_segments.filter(|s| !s.is_empty()) {
            Some(ms)
        } else if !v2_metre_segs.is_empty() {
            Some(&v2_metre_segs)
        } else {
            None
        };

    let div_q = DIVISIONS_PER_QUARTER as f64;
    let mut b_pos: BTreeMap<i32, f64> = BTreeMap::new();
    if let Some(gv2) = grid_v2_obj {
        for um in first_m..=last_m {
            let q = (layout.starts[&um] as f64) / div_q;
            b_pos.insert(um, gv2.quarter_to_beat(q));
        }
        let q_end = (layout.ends[&last_m] as f64) / div_q;
        b_pos.insert(last_m + 1, gv2.quarter_to_beat(q_end));
    } else {
        let q0 = layout
            .grid_qpb_for(if first_m == 1 { 0 } else { first_m })
            .max(0.0625);
        let mut cur_b = ((layout.starts[&first_m] as f64) / div_q) / q0;
        b_pos.insert(first_m, cur_b);
        for um in first_m..=last_m {
            cur_b += ((layout.length(um) as f64) / div_q) / layout.grid_qpb_for(um).max(0.0625);
            b_pos.insert(um + 1, cur_b);
        }
    }

    let sec_grid = if let Some(gv2) = grid_v2_obj {
        GridInput::from_v2(gv2)
    } else {
        grid.clone()
    };

    let mut out = Vec::with_capacity((last_m - first_m + 1).max(0) as usize);
    for um in first_m..=last_m {
        let bar_0 = (um - 1).max(0);
        let nom_ts = time_sig_for_bar(bar_0, grid.time_signature, metre_segments);
        let disp_ts = layout.time_sigs[&um];
        let s_q = (layout.starts[&um] as f64) / div_q;
        let e_q = (layout.ends[&um] as f64) / div_q;
        let s_b = b_pos[&um];
        let e_b = b_pos[&(um + 1)];
        let s_sec = beat_to_sec_with(&sec_grid, s_b, &mut custom_beat_to_sec);
        let e_sec = beat_to_sec_with(&sec_grid, e_b, &mut custom_beat_to_sec);
        out.push(MeasureMapEntry {
            measure: um,
            is_pickup: um == 0,
            display_time_signature: disp_ts.label(),
            nominal_time_signature: nom_ts.label(),
            start_beat: s_b,
            end_beat: e_b,
            start_quarter: s_q,
            end_quarter: e_q,
            start_sec: s_sec,
            end_sec: e_sec,
        });
    }
    out
}

/// Build per-measure timeline mapping without a custom Python `beat_to_sec` callback.
pub fn build_measure_map(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    grid: &GridInput<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    meta: &LayoutMetadata<'_>,
) -> Vec<MeasureMapEntry> {
    build_measure_map_with(
        notes,
        pedal_lines,
        grid,
        explicit_grid_v2,
        meta,
        None::<fn(f64) -> Option<f64>>,
    )
}

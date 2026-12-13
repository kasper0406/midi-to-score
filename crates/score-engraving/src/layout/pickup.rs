//! Pickup measure (anacrusis `m0`) boundary and leading-rest trim resolution.

use score_domain::events::{PedalLine, QuantizedNote};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::round_ties_even;

use crate::interpretation::DIVISIONS_PER_QUARTER;

/// Resolved pickup measure division bounds: `(eff_pickup_divs, silent_pickup_skip_divs, pu_trim_start)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickupBounds {
    pub eff_pickup_divs: i32,
    pub silent_pickup_skip_divs: i32,
    pub pu_trim_start: i32,
}

/// Compute exact pickup duration and leading-rest trim offset from notes, pedals, and grid metadata.
pub fn resolve_pickup_bounds(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    meta_pickup_quarters: Option<f64>,
    raw_bar_starts: Option<&[f64]>,
    grid_v2: Option<&BeatGridV2>,
    pickup_beats: usize,
    pickup_qpb: f64,
) -> PickupBounds {
    let div_q = DIVISIONS_PER_QUARTER as f64;
    let has_explicit_bar_starts = raw_bar_starts.is_some_and(|s| !s.is_empty());

    let pu_divs = if let Some(mq) = meta_pickup_quarters {
        round_ties_even(mq * div_q) as i32
    } else if has_explicit_bar_starts {
        let b0 = raw_bar_starts.unwrap()[0];
        (round_ties_even(b0 * div_q) as i32).max(0)
    } else if let Some(gv2) = grid_v2.filter(|g| g.pickup_beats > 0) {
        let q = gv2.beat_to_quarter(gv2.pickup_beats as f64);
        round_ties_even(q * div_q) as i32
    } else if pickup_beats > 0 {
        round_ties_even((pickup_beats as f64) * pickup_qpb * div_q) as i32
    } else {
        0
    };

    let mut pu_min_on: Option<i32> = None;
    if pu_divs > 0 {
        for nt in notes {
            let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
            if on_d < pu_divs {
                pu_min_on = Some(pu_min_on.map_or(on_d, |cur| cur.min(on_d)));
            }
        }
    }

    let has_pu_ped = pu_divs > 0
        && pedal_lines.iter().any(|pl| {
            let off_d = round_ties_even(pl.offset_quarter * div_q) as i32;
            let on_d = round_ties_even(pl.onset_quarter * div_q) as i32;
            off_d > 0 && on_d < pu_divs
        });

    let has_pu = pu_divs > 0 && (pu_min_on.is_some() || has_pu_ped);
    let eff_pu = if has_pu { pu_divs } else { 0 };
    let skip_pu = if pu_divs > 0 && !has_pu { pu_divs } else { 0 };
    let trim_s = if eff_pu > 0 {
        if let Some(min_on) = pu_min_on {
            if min_on > 0 && min_on < eff_pu {
                min_on
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    };

    PickupBounds {
        eff_pickup_divs: eff_pu,
        silent_pickup_skip_divs: skip_pu,
        pu_trim_start: trim_s,
    }
}

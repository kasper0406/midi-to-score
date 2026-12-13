//! Duration decomposition into MusicXML 3.1 note/rest division lengths (DIVISIONS_PER_QUARTER = 24).

use score_domain::events::TimeSignature;

use crate::interpretation::DIVISIONS_PER_QUARTER;

/// Legal note/rest symbol metadata for a division length in `DIVISIONS_PER_QUARTER = 24`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolSpec {
    pub sym_type: &'static str,
    pub dots: usize,
    pub time_mod: Option<(i32, i32)>,
}

/// All legal division lengths in descending canonical decomposition order.
pub const DECOMPOSE_ORDER: [i32; 15] = [144, 96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1];

/// Lookup `(musicxml_type, dots, time_modification)` for exact integer division count `dur_div`.
#[inline]
pub fn div_to_symbol(dur_div: i32) -> Option<SymbolSpec> {
    let spec = match dur_div {
        144 => SymbolSpec { sym_type: "whole", dots: 1, time_mod: None },
        96 => SymbolSpec { sym_type: "whole", dots: 0, time_mod: None },
        72 => SymbolSpec { sym_type: "half", dots: 1, time_mod: None },
        48 => SymbolSpec { sym_type: "half", dots: 0, time_mod: None },
        36 => SymbolSpec { sym_type: "quarter", dots: 1, time_mod: None },
        24 => SymbolSpec { sym_type: "quarter", dots: 0, time_mod: None },
        18 => SymbolSpec { sym_type: "eighth", dots: 1, time_mod: None },
        16 => SymbolSpec { sym_type: "quarter", dots: 0, time_mod: Some((3, 2)) },
        12 => SymbolSpec { sym_type: "eighth", dots: 0, time_mod: None },
        9 => SymbolSpec { sym_type: "16th", dots: 1, time_mod: None },
        8 => SymbolSpec { sym_type: "eighth", dots: 0, time_mod: Some((3, 2)) },
        6 => SymbolSpec { sym_type: "16th", dots: 0, time_mod: None },
        4 => SymbolSpec { sym_type: "16th", dots: 0, time_mod: Some((3, 2)) },
        3 => SymbolSpec { sym_type: "32nd", dots: 0, time_mod: None },
        2 => SymbolSpec { sym_type: "32nd", dots: 0, time_mod: Some((3, 2)) },
        1 => SymbolSpec { sym_type: "64th", dots: 0, time_mod: Some((3, 2)) },
        _ => return None,
    };
    Some(spec)
}

/// Lookup `(musicxml_type, dots, time_mod)` with fallback to quarter note for non-standard durations.
#[inline]
pub fn div_to_symbol_or_default(dur_div: i32) -> SymbolSpec {
    div_to_symbol(dur_div).unwrap_or(SymbolSpec {
        sym_type: "quarter",
        dots: 0,
        time_mod: None,
    })
}

/// Decompose any positive integer duration (in divisions=24) into legal note/rest values.
pub fn decompose_divs(total_divs: i32, allowed_order: Option<&[i32]>) -> Vec<i32> {
    let order = allowed_order.unwrap_or(&DECOMPOSE_ORDER[1..]);
    let mut rem = total_divs;
    let mut out = Vec::new();
    while rem > 0 {
        let mut matched = false;
        for &d in order {
            if d <= rem {
                out.push(d);
                rem -= d;
                matched = true;
                break;
            }
        }
        if !matched {
            out.push(1);
            rem -= 1;
        }
    }
    out
}

/// Return legal note/rest division values for `(ts_m, beat_divs)`.
pub fn allowed_decompose_order(
    ts_m: TimeSignature,
    beat_divs: i32,
    allow_dotted_whole: bool,
) -> Vec<i32> {
    let is_compound_8_16 = ts_m.is_compound() || matches!(ts_m.denominator, 8 | 16);
    let allow_whole = !is_compound_8_16;
    let allow_half = !matches!(beat_divs, 18 | 36);
    let allow_quarter = beat_divs != 18;
    DECOMPOSE_ORDER
        .iter()
        .copied()
        .filter(|&d| {
            (d != 144 || allow_dotted_whole)
                && (d != 96 || allow_whole)
                && (d != 48 || allow_half)
                && (d != 24 || allow_quarter)
        })
        .collect()
}

/// Decompose `[start_div, end_div)` into beat-boundary and metre-aware `(onset_div, dur_div)` segments.
#[allow(clippy::too_many_arguments)]
pub fn decompose_span_for_metre(
    start_div: i32,
    end_div: i32,
    ts_m: TimeSignature,
    beat_divs: i32,
    m_len: i32,
    is_rest: bool,
    is_pickup: bool,
    phase_offset: i32,
) -> Vec<(i32, i32)> {
    let a0 = start_div;
    let b0 = end_div;
    if b0 <= a0 {
        return Vec::new();
    }
    let b_divs = beat_divs.max(1);
    let ph = phase_offset;

    if !is_pickup {
        if a0 == 0
            && b0 == 144
            && m_len == 144
            && matches!((ts_m.numerator, ts_m.denominator), (12, 8) | (6, 4) | (3, 2))
        {
            return vec![(0, 144)];
        }
        if a0 == 0
            && b0 == 96
            && m_len == 96
            && !(ts_m.is_compound() || matches!(ts_m.denominator, 8 | 16))
        {
            return vec![(0, 96)];
        }
        if a0 == 0 && b0 == 72 && m_len == 96 && ts_m.numerator == 4 && ts_m.denominator == 4 {
            return vec![(0, 72)];
        }
    }

    let strong_splits: &[i32] = if !is_pickup {
        match (ts_m.numerator, ts_m.denominator, m_len) {
            (4, 4, 96) | (2, 2, 96) => &[48],
            (12, 8, 144) | (6, 4, 144) => &[72],
            (5, 4, 120) => &[72],
            (4, 2, 192) => &[96],
            _ => &[],
        }
    } else {
        &[]
    };

    let mut sub_spans: Vec<(i32, i32)> = Vec::new();
    let mut cur = a0;
    for &sp in strong_splits {
        if cur < sp && sp < b0 {
            sub_spans.push((cur, sp));
            cur = sp;
        }
    }
    sub_spans.push((cur, b0));

    let base_order = allowed_decompose_order(ts_m, b_divs, false);
    let mut out = Vec::new();
    for (sub_a, sub_b) in sub_spans {
        let mut pos = sub_a;
        let abs_sub_end_m1 = (sub_b - 1) + ph;
        while pos < sub_b {
            let rem = sub_b - pos;
            let abs_pos = pos + ph;
            if matches!(b_divs, 24 | 48)
                && rem == 16
                && abs_pos.rem_euclid(8) == 0
                && (b_divs == 24 || abs_pos.div_euclid(48) == abs_sub_end_m1.div_euclid(48))
            {
                out.push((pos, 16));
                pos += 16;
                continue;
            }
            let into_beat = abs_pos.rem_euclid(b_divs);
            if into_beat != 0 {
                if !is_rest
                    && matches!(b_divs, 24 | 48)
                    && abs_pos.div_euclid(48) == abs_sub_end_m1.div_euclid(48)
                    && abs_pos.rem_euclid(24) == 12
                    && rem == 24
                {
                    out.push((pos, rem));
                    pos += rem;
                    continue;
                }
                let to_beat = rem.min(b_divs - into_beat);
                for d in decompose_divs(to_beat, Some(&base_order)) {
                    out.push((pos, d));
                    pos += d;
                }
            } else {
                let allow_dw = !is_pickup && pos == 0 && sub_b == m_len && m_len == 144;
                let order_dw;
                let order: &[i32] = if allow_dw {
                    order_dw = allowed_decompose_order(ts_m, b_divs, true);
                    &order_dw
                } else {
                    &base_order
                };
                if base_order.contains(&rem) || (allow_dw && rem == 144) {
                    out.push((pos, rem));
                    pos += rem;
                } else if rem > b_divs {
                    let beat_prefix = (rem / b_divs) * b_divs;
                    for d in decompose_divs(beat_prefix, Some(order)) {
                        out.push((pos, d));
                        pos += d;
                    }
                } else {
                    for d in decompose_divs(rem, Some(order)) {
                        out.push((pos, d));
                        pos += d;
                    }
                }
            }
        }
    }
    out
}

/// Decompose `[start_div, end_div)` into beat- and metre-respecting `(onset_div, dur_div)` rest spans.
#[allow(clippy::too_many_arguments)]
pub fn decompose_rest_span(
    start_div: i32,
    end_div: i32,
    beat_divs: i32,
    ts_m: Option<TimeSignature>,
    m_len: Option<i32>,
    is_pickup: bool,
    phase_offset: i32,
) -> Vec<(i32, i32)> {
    let ts_eff = ts_m.unwrap_or(TimeSignature {
        numerator: 4,
        denominator: 4,
    });
    let eff_len = m_len.unwrap_or_else(|| {
        let nom = (ts_eff.quarters_per_bar() * (DIVISIONS_PER_QUARTER as f64)).round_ties_even()
            as i32;
        end_div.max(nom)
    });
    decompose_span_for_metre(
        start_div,
        end_div,
        ts_eff,
        beat_divs,
        eff_len,
        true,
        is_pickup,
        phase_offset,
    )
}

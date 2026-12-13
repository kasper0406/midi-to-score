//! Tuplet span detection and paired `<tuplet type="start|stop"/>` bracket calculation.

use super::rests::div_to_symbol_or_default;

/// Return `(span_start, span_end, time_mod)` for a tuplet entry at `idx`, else `None`.
pub fn tuplet_span_for_record(
    records: &[(i32, i32)],
    idx: usize,
    phase_offset: i32,
) -> Option<(i32, i32, (i32, i32))> {
    let (on_i, dur_i) = records[idx];
    let tm_i = div_to_symbol_or_default(dur_i).time_mod?;
    let n = records.len();
    let ph = phase_offset;
    let abs_on_i = on_i + ph;

    let span = if dur_i == 16 {
        if idx + 1 < n
            && div_to_symbol_or_default(records[idx + 1].1).time_mod == Some(tm_i)
            && records[idx + 1].1 == 8
            && records[idx + 1].0 == on_i + 16
            && (abs_on_i % 24) == 0
        {
            24
        } else {
            48
        }
    } else if dur_i == 8 {
        24
    } else if dur_i == 4 {
        let beat24 = abs_on_i / 24;
        let lo = idx.saturating_sub(3);
        let hi = (idx + 6).min(n);
        let has_8_in_beat = (lo..hi).any(|k| {
            div_to_symbol_or_default(records[k].1).time_mod == Some(tm_i)
                && records[k].1 == 8
                && ((records[k].0 + ph) / 24) == beat24
        });
        if has_8_in_beat {
            24
        } else {
            12
        }
    } else if dur_i == 2 {
        6
    } else {
        3
    };

    let abs_start = if dur_i == 16 && span == 48 && (abs_on_i % 24) == 0 {
        abs_on_i
    } else {
        (abs_on_i / span) * span
    };
    let mut abs_end = abs_start + span;
    if abs_on_i + dur_i > abs_end {
        abs_end = abs_on_i + span;
    }
    Some((abs_start - ph, abs_end - ph, tm_i))
}

/// Return sorted merged `(start_div, end_div)` triplet spans active in `records`.
pub fn collect_tuplet_spans(
    records: &[(i32, i32)],
    phase_offset: i32,
    m_len: i32,
) -> Vec<(i32, i32)> {
    let mut raw: Vec<(i32, i32)> = Vec::new();
    for i in 0..records.len() {
        if let Some((sa_raw, sb_raw, _)) = tuplet_span_for_record(records, i, phase_offset) {
            let sa = sa_raw.clamp(0, m_len);
            let sb = sb_raw.clamp(0, m_len);
            if sb > sa {
                raw.push((sa, sb));
            }
        }
    }
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable();
    let mut merged: Vec<(i32, i32)> = vec![raw[0]];
    for (sa, sb) in raw.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if sa < last.1 {
            last.1 = last.1.max(sb);
        } else {
            merged.push((sa, sb));
        }
    }
    merged
}

/// Compute paired `(tuplet_start, tuplet_stop)` flags for contiguous `<time-modification>` groups.
pub fn compute_tuplet_brackets(
    records: &[(i32, i32)],
    phase_offset: i32,
    is_rest_flags: Option<&[bool]>,
) -> (Vec<bool>, Vec<bool>) {
    let n = records.len();
    let mut t_start = vec![false; n];
    let mut t_stop = vec![false; n];
    if n < 2 {
        return (t_start, t_stop);
    }

    let tmods: Vec<Option<(i32, i32)>> = records
        .iter()
        .map(|&(_on, dur)| div_to_symbol_or_default(dur).time_mod)
        .collect();

    let mut i = 0usize;
    while i < n {
        let Some((span_start, span_end, tm_i)) = tuplet_span_for_record(records, i, phase_offset)
        else {
            i += 1;
            continue;
        };
        let on_i = records[i].0;
        let mut j = i;
        while j + 1 < n && tmods[j + 1] == Some(tm_i) {
            let (nxt_on, nxt_dur) = records[j + 1];
            if nxt_on + nxt_dur > span_end {
                break;
            }
            let gap = nxt_on - (records[j].0 + records[j].1);
            if gap > 0 && div_to_symbol_or_default(gap).time_mod != Some(tm_i) {
                break;
            }
            j += 1;
        }
        let covered_end = records[j].0 + records[j].1;
        let has_real_note = match is_rest_flags {
            None => true,
            Some(flags) => (i..=j).any(|k| !flags[k]),
        };
        if j > i && has_real_note && on_i == span_start && covered_end == span_end {
            t_start[i] = true;
            t_stop[j] = true;
        }
        i = j + 1;
    }

    (t_start, t_stop)
}

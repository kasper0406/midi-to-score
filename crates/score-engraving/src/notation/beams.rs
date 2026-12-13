//! Multi-level beat-group beaming (`<beam number="1..4">`, incl. forward/backward hooks).

use super::chord_records::ChordRecord;
use super::rests::div_to_symbol_or_default;

#[inline]
pub fn beam_depth_for_sym_type(sym_type: &str) -> i32 {
    match sym_type {
        "eighth" => 1,
        "16th" => 2,
        "32nd" => 3,
        "64th" => 4,
        _ => 0,
    }
}

#[inline]
pub fn beam_depth_for_div(dur_div: i32) -> i32 {
    let spec = div_to_symbol_or_default(dur_div);
    beam_depth_for_sym_type(spec.sym_type)
}

/// Compute MusicXML 3.1 multi-level `<beam number="k">` states per chord record.
pub fn compute_beam_levels(
    chord_records: &[ChordRecord],
    beat_divs: i32,
    phase_offset: i32,
) -> Vec<Vec<(i32, &'static str)>> {
    let n = chord_records.len();
    let mut beams: Vec<Vec<(i32, &'static str)>> = vec![Vec::new(); n];
    if n < 2 {
        return beams;
    }

    let depths: Vec<i32> = chord_records
        .iter()
        .map(|rec| beam_depth_for_div(rec.dur_div))
        .collect();
    let sub_unit = (beat_divs / 2).max(1);
    let ph = phase_offset;
    let mut i = 0usize;

    while i < n {
        if depths[i] == 0 {
            i += 1;
            continue;
        }
        let beat_i = (chord_records[i].onset_div + ph) / beat_divs;
        let mut j = i;
        while j + 1 < n
            && depths[j + 1] > 0
            && ((chord_records[j + 1].onset_div + ph) / beat_divs) == beat_i
            && chord_records[j + 1].onset_div
                == chord_records[j].onset_div + chord_records[j].dur_div
        {
            j += 1;
        }
        if j > i {
            for idx in i..=j {
                let d_cur = depths[idx];
                let d_prev = if idx > i { depths[idx - 1] } else { 0 };
                let d_next = if idx < j { depths[idx + 1] } else { 0 };
                let mut note_beams = Vec::with_capacity(d_cur as usize);
                for k in 1..=d_cur {
                    let state = if d_prev >= k && d_next >= k {
                        "continue"
                    } else if d_prev < k && d_next >= k {
                        "begin"
                    } else if d_prev >= k && d_next < k {
                        "end"
                    } else if idx == i {
                        "forward hook"
                    } else if idx == j {
                        "backward hook"
                    } else if ((chord_records[idx].onset_div + ph) % sub_unit) == 0 {
                        "forward hook"
                    } else {
                        "backward hook"
                    };
                    note_beams.push((k, state));
                }
                beams[idx] = note_beams;
            }
        }
        i = j + 1;
    }
    beams
}

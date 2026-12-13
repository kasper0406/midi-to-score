//! Representative and disputed-region note-window selection for Model 2 hypothesis reranking.

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::{cmp_f64_numpy, median_f64, searchsorted_left, searchsorted_right};

use crate::reconcile::rescore::dominant_segment;

/// One window of ordered performance notes and intersecting sustain pedals.
#[derive(Debug, Clone, PartialEq)]
pub struct NotePedalWindow {
    pub notes: Vec<NoteEvent>,
    pub pedals: Vec<PedalInterval>,
}

/// Candidate BeatGridV2 plus optional metadata extracted from Python `debug` (when not purely numeric).
#[derive(Debug, Clone, Copy)]
pub struct DisputedGridRef<'a> {
    pub grid: &'a BeatGridV2,
    pub hypothesis_kind: Option<&'a str>,
}

/// Slice pre-sorted pedals intersecting `[w_notes[0].onset_sec - 2.0, max(offset_sec) + 2.0]`.
pub fn slice_pedals_for_notes(
    ordered_pedals: &[PedalInterval],
    w_notes: &[NoteEvent],
) -> Vec<PedalInterval> {
    if ordered_pedals.is_empty() || w_notes.is_empty() {
        return Vec::new();
    }
    let t_lo = w_notes[0].onset_sec - 2.0;
    let t_hi = w_notes
        .iter()
        .map(|n| n.offset_sec)
        .fold(f64::NEG_INFINITY, f64::max)
        + 2.0;
    ordered_pedals
        .iter()
        .copied()
        .filter(|p| p.offset_sec >= t_lo && p.onset_sec <= t_hi)
        .collect()
}

fn sort_notes_and_pedals(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
) -> (Vec<NoteEvent>, Vec<PedalInterval>) {
    let mut ordered = notes.to_vec();
    ordered.sort_by(|a, b| {
        cmp_f64_numpy(a.onset_sec, b.onset_sec)
            .then_with(|| a.pitch.cmp(&b.pitch))
            .then_with(|| a.note_id.cmp(&b.note_id))
    });
    let mut ordered_p = pedals.to_vec();
    ordered_p.sort_by(|a, b| {
        cmp_f64_numpy(a.onset_sec, b.onset_sec).then_with(|| cmp_f64_numpy(a.offset_sec, b.offset_sec))
    });
    (ordered, ordered_p)
}

/// Select up to `max_windows` representative `window_notes`-note windows (beginning + middle [+ tail]).
pub fn select_representative_note_windows(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    window_notes: usize,
    max_windows: usize,
) -> Vec<NotePedalWindow> {
    if notes.is_empty() {
        return vec![NotePedalWindow {
            notes: Vec::new(),
            pedals: Vec::new(),
        }];
    }
    let (ordered, ordered_p) = sort_notes_and_pedals(notes, pedals);
    let n = ordered.len();
    let win = window_notes.max(1);

    if n <= win || max_windows <= 1 {
        let end = n.min(win);
        let w0 = ordered[..end].to_vec();
        let p0 = slice_pedals_for_notes(&ordered_p, &w0);
        return vec![NotePedalWindow { notes: w0, pedals: p0 }];
    }

    let mut starts = vec![0usize];
    if max_windows >= 2 {
        let mid_start = ((n - win) / 2).max(win / 2).min(n - win);
        if mid_start > 0 {
            starts.push(mid_start);
        }
    }
    if max_windows >= 3 && n > 2 * win {
        let tail_start = n - win;
        if tail_start > *starts.last().unwrap() {
            starts.push(tail_start);
        }
    }

    starts
        .into_iter()
        .take(max_windows)
        .map(|s| {
            let end = (s + win).min(n);
            let w_notes = ordered[s..end].to_vec();
            let w_pedals = slice_pedals_for_notes(&ordered_p, &w_notes);
            NotePedalWindow {
                notes: w_notes,
                pedals: w_pedals,
            }
        })
        .collect()
}

fn median_positive_ibi(beats: &[f64], tempo_bpm: f64) -> f64 {
    if beats.len() >= 2 {
        let cap = beats.len().min(16);
        let pos: Vec<f64> = beats[..cap]
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| d.is_finite() && d > 1e-3)
            .collect();
        if let Ok(m) = median_f64(&pos) {
            return m;
        }
    }
    60.0 / tempo_bpm.max(20.0)
}

fn nearest_distances(src: &[f64], dst_sorted: &[f64]) -> Vec<f64> {
    src.iter()
        .map(|&s| {
            let idx = searchsorted_left(dst_sorted, s);
            let mut d = 1e9_f64;
            if idx < dst_sorted.len() {
                d = d.min((dst_sorted[idx] - s).abs());
            }
            if idx > 0 {
                d = d.min((dst_sorted[idx - 1] - s).abs());
            }
            d
        })
        .collect()
}

/// Detect the earliest localized beat-disagreement span `(t_lo, t_hi, ref_ibi)` among same-tempo grids.
pub fn detect_disputed_time_span(candidates: &[DisputedGridRef<'_>]) -> Option<(f64, f64, f64)> {
    if candidates.len() < 2 {
        return None;
    }

    let mut eligible: Vec<DisputedGridRef<'_>> = candidates
        .iter()
        .copied()
        .filter(|c| {
            let k = c.hypothesis_kind.unwrap_or("");
            !(k.starts_with("octave_") || k.starts_with("grouping_") || k.starts_with("written_ts_"))
                && c.grid.beats_sec.len() >= 2
        })
        .collect();
    if eligible.len() < 2 {
        return None;
    }

    eligible.sort_by_key(|c| match c.hypothesis_kind {
        Some("primary") => 0u8,
        Some("opening_phase_half_shift") => 1u8,
        _ => 2u8,
    });

    let mut best_span: Option<(f64, f64, f64)> = None;
    for idx_r in 0..eligible.len() {
        let ref_c = eligible[idx_r];
        let mut ref_beats = ref_c.grid.beats_sec.clone();
        ref_beats.sort_by(|&a, &b| cmp_f64_numpy(a, b));
        let ref_bpm = ref_c.grid.tempo_bpm_median.max(1e-3);
        let ref_ibi = median_positive_ibi(&ref_beats, ref_bpm);
        let ref_has_segs = !ref_c.grid.metre_segments.is_empty();
        let ref_seg = if ref_has_segs {
            Some(dominant_segment(ref_c.grid))
        } else {
            None
        };
        let r_kind = ref_c.hypothesis_kind.unwrap_or("");

        for cand in eligible.iter().skip(idx_r + 1) {
            let h_kind = cand.hypothesis_kind.unwrap_or("");
            let mut c_beats = cand.grid.beats_sec.clone();
            c_beats.sort_by(|&a, &b| cmp_f64_numpy(a, b));
            let c_bpm = cand.grid.tempo_bpm_median.max(1e-3);
            if (c_bpm / ref_bpm).log2().abs() >= 0.11 {
                continue;
            }
            if r_kind != "opening_phase_half_shift"
                && h_kind != "opening_phase_half_shift"
                && !cand.grid.metre_segments.is_empty()
            {
                if let Some(rs) = ref_seg {
                    let cs = dominant_segment(cand.grid);
                    if cs.pulse_grouping_id != rs.pulse_grouping_id {
                        continue;
                    }
                }
            }
            let c_ibi = median_positive_ibi(&c_beats, c_bpm);
            let tol = 0.06_f64.min(0.22 * ref_ibi.min(c_ibi));

            let d_ref = nearest_distances(&ref_beats, &c_beats);
            let d_c = nearest_distances(&c_beats, &ref_beats);
            let mut disp_times: Vec<f64> = Vec::new();
            for (&bt, &d) in ref_beats.iter().zip(d_ref.iter()) {
                if d > tol {
                    disp_times.push(bt);
                }
            }
            for (&bt, &d) in c_beats.iter().zip(d_c.iter()) {
                if d > tol {
                    disp_times.push(bt);
                }
            }
            disp_times.sort_by(|&a, &b| cmp_f64_numpy(a, b));
            if disp_times.len() < 2 {
                continue;
            }

            let max_ibi = ref_ibi.max(c_ibi);
            let max_gap = 4.0 * max_ibi;
            let cl_lo = disp_times[0];
            let mut cl_hi = disp_times[0];
            for &tf in disp_times.iter().skip(1) {
                if tf - cl_hi > max_gap {
                    break;
                }
                cl_hi = tf;
            }
            let span = (cl_lo - 0.5 * max_ibi, cl_hi + 1.5 * max_ibi, ref_ibi);
            if best_span.is_none_or(|b| span.0 < b.0) {
                best_span = Some(span);
            }
        }
    }

    best_span
}

/// Select up to `max_windows` note windows focusing Window 0 on a localized disputed region when needed.
pub fn select_disputed_note_windows(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    candidates: &[DisputedGridRef<'_>],
    window_notes: usize,
    max_windows: usize,
    min_disputed_notes: usize,
    disputed_weight: f64,
) -> (Vec<NotePedalWindow>, Option<Vec<f64>>) {
    let rep_windows = select_representative_note_windows(notes, pedals, window_notes, max_windows);
    if notes.is_empty() || max_windows < 2 || candidates.len() < 2 {
        return (rep_windows, None);
    }
    let Some((t_lo, t_hi, ref_ibi)) = detect_disputed_time_span(candidates) else {
        return (rep_windows, None);
    };

    let (ordered, ordered_p) = sort_notes_and_pedals(notes, pedals);
    let n = ordered.len();
    let win = window_notes.max(1);
    if n < 24 {
        return (rep_windows, None);
    }

    let onsets: Vec<f64> = ordered.iter().map(|ev| ev.onset_sec).collect();
    let mut i_lo = searchsorted_left(&onsets, t_lo);
    let mut i_hi = searchsorted_right(&onsets, t_hi);
    if i_lo >= n || i_hi <= i_lo {
        return (rep_windows, None);
    }

    let open_anchor_t = onsets[(n - 1).min(16)] + 2.0 * ref_ibi;
    if t_lo <= open_anchor_t {
        i_lo = 0;
    }

    let span_dur = (t_hi - onsets[i_lo].max(t_lo)).max(0.0);
    let base_min_notes = if span_dur >= 5.5 {
        min_disputed_notes
    } else {
        min_disputed_notes.max(96)
    };
    let min_ctx = n.min(16usize.max(base_min_notes.min(n / 2)));
    if i_hi - i_lo < min_ctx {
        if i_lo == 0 {
            i_hi = n.min(min_ctx);
        } else {
            let pad = min_ctx - (i_hi - i_lo);
            let add_left = i_lo.min(pad / 2);
            i_lo -= add_left;
            i_hi = n.min(i_hi + (pad - add_left));
            if i_hi - i_lo < min_ctx && i_lo > 0 {
                i_lo = i_hi.saturating_sub(min_ctx);
            }
        }
    }
    if i_hi - i_lo > win {
        i_hi = i_lo + win;
    }

    let disp_len = i_hi - i_lo;
    let lead_len = n.min(win);
    if n <= win {
        if disp_len > (0.75 * (n as f64)) as usize {
            return (rep_windows, None);
        }
    } else if disp_len >= (0.75 * (lead_len as f64)) as usize && i_lo <= win / 4 {
        return (rep_windows, None);
    }

    let w0_notes = ordered[i_lo..i_hi].to_vec();
    let w1_notes = if n <= win {
        ordered[..n.min(win)].to_vec()
    } else {
        let mid_start = (n - win).min((win / 2).max((n - win) / 2));
        let w1_start = if i_lo < mid_start { mid_start } else { 0 };
        ordered[w1_start..w1_start + win].to_vec()
    };

    let w0 = disputed_weight.clamp(0.05, 0.95);
    let windows = vec![
        NotePedalWindow {
            pedals: slice_pedals_for_notes(&ordered_p, &w0_notes),
            notes: w0_notes,
        },
        NotePedalWindow {
            pedals: slice_pedals_for_notes(&ordered_p, &w1_notes),
            notes: w1_notes,
        },
    ];
    (windows, Some(vec![w0, 1.0 - w0]))
}

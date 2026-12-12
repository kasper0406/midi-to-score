use crate::error::{ScoreError, ScoreResult};
use crate::events::{NoteEvent, PedalInterval};
use crate::numeric::round_decimal_12;

pub const DEFAULT_LEAD_MARGIN_SEC: f64 = 0.35;
pub const DEFAULT_TAIL_MARGIN_SEC: f64 = 0.50;
pub const MIN_CLIPPED_PEDAL_DUR_SEC: f64 = 1e-4;
pub const DEFAULT_FALLBACK_NOTE_DUR_SEC: f64 = 0.10;

/// Drop notes with non-finite onsets and sanitize non-finite or inverted note offsets.
pub fn sanitize_note_events(notes: &[NoteEvent], fallback_dur_sec: f64) -> Vec<NoteEvent> {
    let mut out = Vec::with_capacity(notes.len());
    for n in notes {
        if !n.onset_sec.is_finite() {
            continue;
        }
        if !n.offset_sec.is_finite() {
            out.push(NoteEvent {
                onset_sec: n.onset_sec,
                offset_sec: n.onset_sec + fallback_dur_sec,
                pitch: n.pitch,
                velocity: n.velocity,
                note_id: n.note_id.clone(),
            });
        } else if n.offset_sec < n.onset_sec {
            out.push(NoteEvent {
                onset_sec: n.onset_sec,
                offset_sec: n.onset_sec,
                pitch: n.pitch,
                velocity: n.velocity,
                note_id: n.note_id.clone(),
            });
        } else {
            out.push(n.clone());
        }
    }
    out
}

/// Drop non-finite, inverted, or near-zero-length sustain pedal intervals.
pub fn sanitize_pedal_intervals(pedals: &[PedalInterval]) -> Vec<PedalInterval> {
    let mut out = Vec::with_capacity(pedals.len());
    for p in pedals {
        if !(p.onset_sec.is_finite() && p.offset_sec.is_finite()) {
            continue;
        }
        if p.offset_sec <= p.onset_sec + MIN_CLIPPED_PEDAL_DUR_SEC {
            continue;
        }
        out.push(*p);
    }
    out
}

/// Shift performance notes and clip/filter pedals to remove leading & trailing silence.
pub fn trim_performance_silence(
    notes: &[NoteEvent],
    pedals: &[PedalInterval],
    lead_margin_sec: f64,
    tail_margin_sec: f64,
) -> ScoreResult<(Vec<NoteEvent>, Vec<PedalInterval>, f64)> {
    if !(lead_margin_sec.is_finite() && lead_margin_sec >= 0.0) {
        return Err(ScoreError::InvalidArgument(format!(
            "lead_margin_sec must be finite and >= 0, got {lead_margin_sec}"
        )));
    }
    if !(tail_margin_sec.is_finite() && tail_margin_sec >= 0.0) {
        return Err(ScoreError::InvalidArgument(format!(
            "tail_margin_sec must be finite and >= 0, got {tail_margin_sec}"
        )));
    }
    if notes.is_empty() {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }

    let clean_notes = sanitize_note_events(notes, DEFAULT_FALLBACK_NOTE_DUR_SEC);
    if clean_notes.is_empty() {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }

    let mut first_onset = f64::INFINITY;
    let mut last_offset = f64::NEG_INFINITY;
    for n in &clean_notes {
        if n.onset_sec < first_onset {
            first_onset = n.onset_sec;
        }
        let end = n.onset_sec.max(n.offset_sec);
        if end > last_offset {
            last_offset = end;
        }
    }

    let raw_trim = first_onset - lead_margin_sec;
    let trim_offset_sec = if raw_trim > 1e-12 {
        round_decimal_12(raw_trim)
    } else {
        0.0
    };

    let trimmed_notes = if trim_offset_sec == 0.0 {
        clean_notes
    } else {
        clean_notes
            .into_iter()
            .map(|n| NoteEvent {
                onset_sec: round_decimal_12(n.onset_sec - trim_offset_sec),
                offset_sec: round_decimal_12(n.offset_sec - trim_offset_sec),
                pitch: n.pitch,
                velocity: n.velocity,
                note_id: n.note_id,
            })
            .collect()
    };

    let span_start = trim_offset_sec;
    let span_end = last_offset + tail_margin_sec;
    let active_dur = round_decimal_12(span_end - span_start).max(0.0);

    let mut trimmed_pedals = Vec::with_capacity(pedals.len());
    for &p in pedals {
        if !(p.onset_sec.is_finite() && p.offset_sec.is_finite()) {
            continue;
        }
        if p.offset_sec <= span_start || p.onset_sec >= span_end {
            continue;
        }
        let (c_on, c_off) = if trim_offset_sec == 0.0 {
            (p.onset_sec.max(0.0), p.offset_sec.min(active_dur))
        } else {
            (
                round_decimal_12(p.onset_sec - trim_offset_sec).max(0.0),
                round_decimal_12(p.offset_sec - trim_offset_sec).min(active_dur),
            )
        };
        if c_off <= c_on + MIN_CLIPPED_PEDAL_DUR_SEC {
            continue;
        }
        trimmed_pedals.push(PedalInterval {
            onset_sec: c_on,
            offset_sec: c_off,
            value: p.value,
        });
    }

    Ok((trimmed_notes, trimmed_pedals, trim_offset_sec))
}

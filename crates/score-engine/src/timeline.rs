//! Performance-timeline shifting, repeat-map restoration, and origin alignment helpers.

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::numeric::round_decimal_12;
use score_domain::score::Score;
use score_domain::{ScoreError, ScoreResult};
use score_engraving::RepeatMapPayload;

use crate::types::ScoreMetadata;

/// Shift and tail-clip sanitized notes/pedals relative to `origin_sec`, matching
/// `eval_m2._shift_events_by_origin`.
pub fn shift_events_by_origin(
    ordered_notes: &[NoteEvent],
    ordered_pedals: &[PedalInterval],
    origin_sec: f64,
    tail_margin_sec: f64,
) -> (Vec<NoteEvent>, Vec<PedalInterval>) {
    let d = if origin_sec.is_finite() && origin_sec >= 0.0 {
        origin_sec
    } else {
        0.0
    };
    let tail_m = tail_margin_sec.max(0.0);

    if ordered_notes.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let shifted_notes: Vec<NoteEvent> = if d == 0.0 {
        ordered_notes.to_vec()
    } else {
        ordered_notes
            .iter()
            .map(|n| NoteEvent {
                onset_sec: round_decimal_12(n.onset_sec - d).max(0.0),
                offset_sec: round_decimal_12(n.offset_sec - d).max(0.0),
                pitch: n.pitch,
                velocity: n.velocity,
                note_id: n.note_id.clone(),
            })
            .collect()
    };

    let last_offset = ordered_notes
        .iter()
        .map(|n| n.onset_sec.max(n.offset_sec))
        .fold(f64::NEG_INFINITY, f64::max);
    let span_start = d;
    let span_end = last_offset + tail_m;
    let active_dur = round_decimal_12(span_end - span_start).max(0.0);

    let mut shifted_pedals = Vec::new();
    for p in ordered_pedals {
        if !(p.onset_sec.is_finite() && p.offset_sec.is_finite()) {
            continue;
        }
        if p.offset_sec <= span_start || p.onset_sec >= span_end {
            continue;
        }
        let (c_on, c_off) = if d == 0.0 {
            (p.onset_sec.max(0.0), p.offset_sec.min(active_dur))
        } else {
            (
                round_decimal_12(p.onset_sec - d).max(0.0),
                round_decimal_12(p.offset_sec - d).min(active_dur),
            )
        };
        if c_off <= c_on + 1e-4 {
            continue;
        }
        shifted_pedals.push(PedalInterval {
            onset_sec: c_on,
            offset_sec: c_off,
            value: p.value,
        });
    }

    (shifted_notes, shifted_pedals)
}

/// Return a non-aliased copy of `repeat_map` with every wall-clock pass/segment timestamp
/// shifted by `delta_sec`.
pub fn shift_repeat_map_timestamps(
    repeat_map: &RepeatMapPayload,
    delta_sec: f64,
) -> RepeatMapPayload {
    let mut out = repeat_map.clone();
    if delta_sec == 0.0 {
        return out;
    }
    for seg in &mut out.playthrough_timeline {
        if seg.start_sec.is_finite() {
            seg.start_sec += delta_sec;
        }
        if seg.end_sec.is_finite() {
            seg.end_sec += delta_sec;
        }
    }
    for vmt in &mut out.visual_measure_times {
        for pass in &mut vmt.passes {
            if pass.start_sec.is_finite() {
                pass.start_sec += delta_sec;
            }
            if pass.end_sec.is_finite() {
                pass.end_sec += delta_sec;
            }
        }
    }
    out
}

/// Shift wall-clock timestamps in `score` and `metadata` by `+trim_offset_sec` without modifying
/// any metrical/engraving coordinates.
pub fn restore_score_timestamps_native(
    score: &Score,
    metadata: &ScoreMetadata,
    trim_offset_sec: f64,
) -> ScoreResult<(Score, ScoreMetadata)> {
    if !trim_offset_sec.is_finite() {
        return Err(ScoreError::InvalidArgument(format!(
            "trim_offset_sec must be finite, got {trim_offset_sec}"
        )));
    }

    let shifted_grid = score.beat_grid.shift_time(trim_offset_sec)?;
    let mut shifted_notes = score.notes.clone();
    if trim_offset_sec != 0.0 {
        for qn in &mut shifted_notes {
            if qn.onset_sec.is_finite() {
                qn.onset_sec += trim_offset_sec;
            }
            if qn.offset_sec.is_finite() {
                qn.offset_sec += trim_offset_sec;
            }
        }
    }

    let mut new_meta = metadata.clone();
    if let Some(ref rm) = metadata.repeat_map {
        new_meta.repeat_map = Some(shift_repeat_map_timestamps(rm, trim_offset_sec));
    }
    new_meta.trim_offset_sec = trim_offset_sec;

    let new_score = Score {
        beat_grid: shifted_grid,
        key_fifths: score.key_fifths,
        key_mode: score.key_mode.clone(),
        notes: shifted_notes,
        pedal_lines: score.pedal_lines.clone(),
        title: score.title.clone(),
        composer: score.composer.clone(),
        trim_offset_sec,
    };

    Ok((new_score, new_meta))
}

"""Audio-sync-preserving leading & trailing silence trimming for symbolic piano scoring.

Trims excess leading silence down to a clean `lead_margin_sec` pre-roll (default `0.35 s`)
and clips/drops stray pedals outside `[trim_offset_sec, last_offset + tail_margin_sec]`
without ever forcing beat 0 to be a downbeat or clipping pickup/anacrusis notes.

After scoring in the trimmed coordinate frame, `restore_score_timestamps` shifts every
wall-clock timestamp (`beat_grid.beats_sec`, `beat_grid.downbeats_sec`, and every
`QuantizedNote.{onset_sec, offset_sec}`) back by `+trim_offset_sec` and records
`metadata["trim_offset_sec"]`, preserving exact audio playback synchronization while keeping
engraved measures, pickups, durations, and MusicXML identical to an untrimmed clip.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Mapping, Sequence, Tuple

from .ottava import clone_note_ottava_probs
from .types import NoteEvent, PedalInterval, ScoreResult

DEFAULT_LEAD_MARGIN_SEC: float = 0.35
DEFAULT_TAIL_MARGIN_SEC: float = 0.50
_MIN_CLIPPED_PEDAL_DUR_SEC: float = 1e-4
_DEFAULT_FALLBACK_NOTE_DUR_SEC: float = 0.10


def sanitize_note_events(
    notes: Sequence[NoteEvent],
    *,
    default_fallback_dur_sec: float = _DEFAULT_FALLBACK_NOTE_DUR_SEC,
) -> List[NoteEvent]:
    """Drop notes with non-finite onsets and sanitize non-finite or inverted note offsets."""
    out: List[NoteEvent] = []
    for n in notes:
        if not math.isfinite(n.onset_sec):
            continue
        if not math.isfinite(n.offset_sec):
            out.append(
                NoteEvent(
                    onset_sec=float(n.onset_sec),
                    offset_sec=float(n.onset_sec + default_fallback_dur_sec),
                    pitch=n.pitch,
                    velocity=n.velocity,
                    note_id=n.note_id,
                )
            )
        elif n.offset_sec < n.onset_sec:
            out.append(
                NoteEvent(
                    onset_sec=float(n.onset_sec),
                    offset_sec=float(n.onset_sec),
                    pitch=n.pitch,
                    velocity=n.velocity,
                    note_id=n.note_id,
                )
            )
        else:
            out.append(n)
    return out


def sanitize_pedal_intervals(pedals: Sequence[PedalInterval]) -> List[PedalInterval]:
    """Drop non-finite, inverted, or near-zero-length sustain pedal intervals."""
    out: List[PedalInterval] = []
    for p in pedals:
        if not (math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec)):
            continue
        if p.offset_sec <= p.onset_sec + _MIN_CLIPPED_PEDAL_DUR_SEC:
            continue
        out.append(p)
    return out


def trim_performance_silence(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
) -> Tuple[List[NoteEvent], List[PedalInterval], float]:
    """Shift performance notes and clip/filter pedals to remove leading & trailing silence.

    Args:
        notes: Input performance or transcribed note events in continuous seconds.
        pedals: Input sustain pedal intervals in continuous seconds.
        lead_margin_sec: Clean pre-roll retained before the earliest note onset (default 0.35 s).
            If `first_onset <= lead_margin_sec`, `trim_offset_sec == 0.0` (notes untouched).
        tail_margin_sec: Clean tail retained after the latest finite note offset (default 0.50 s).

    Returns:
        `(trimmed_notes, trimmed_pedals, trim_offset_sec)` where `trim_offset_sec >= 0.0`.
        For an empty note list (or no finite note onsets), returns `([], [], 0.0)`.
    """
    lead_m = float(lead_margin_sec)
    tail_m = float(tail_margin_sec)
    if not (math.isfinite(lead_m) and lead_m >= 0.0):
        raise ValueError(f"lead_margin_sec must be finite and >= 0, got {lead_margin_sec!r}")
    if not (math.isfinite(tail_m) and tail_m >= 0.0):
        raise ValueError(f"tail_margin_sec must be finite and >= 0, got {tail_margin_sec!r}")

    if not notes:
        return [], [], 0.0

    clean_notes = sanitize_note_events(notes)
    if not clean_notes:
        return [], [], 0.0

    first_onset = min(n.onset_sec for n in clean_notes)
    last_offset = max(max(n.onset_sec, n.offset_sec) for n in clean_notes)

    raw_trim = first_onset - lead_m
    trim_offset_sec = float(round(raw_trim, 12)) if raw_trim > 1e-12 else 0.0

    if trim_offset_sec == 0.0:
        trimmed_notes = clean_notes
    else:
        trimmed_notes = [
            NoteEvent(
                onset_sec=float(round(n.onset_sec - trim_offset_sec, 12)),
                offset_sec=float(round(n.offset_sec - trim_offset_sec, 12)),
                pitch=n.pitch,
                velocity=n.velocity,
                note_id=n.note_id,
            )
            for n in clean_notes
        ]

    span_start = trim_offset_sec
    span_end = last_offset + tail_m
    active_dur = max(0.0, float(round(span_end - span_start, 12)))

    trimmed_pedals: List[PedalInterval] = []
    for p in pedals:
        if not (math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec)):
            continue
        if p.offset_sec <= span_start or p.onset_sec >= span_end:
            continue
        if trim_offset_sec == 0.0:
            c_on = max(0.0, float(p.onset_sec))
            c_off = min(active_dur, float(p.offset_sec))
        else:
            c_on = max(0.0, float(round(p.onset_sec - trim_offset_sec, 12)))
            c_off = min(active_dur, float(round(p.offset_sec - trim_offset_sec, 12)))
        if c_off <= c_on + _MIN_CLIPPED_PEDAL_DUR_SEC:
            continue
        trimmed_pedals.append(PedalInterval(onset_sec=c_on, offset_sec=c_off, value=p.value))

    return trimmed_notes, trimmed_pedals, trim_offset_sec


def restore_score_timestamps(result: ScoreResult, trim_offset_sec: float) -> ScoreResult:
    """Shift wall-clock timestamps in `result` by `+trim_offset_sec` and record metadata.

    Shifts `beat_grid.beats_sec`, `beat_grid.downbeats_sec`, and every
    `QuantizedNote.{onset_sec, offset_sec}` without altering any metrical/engraving
    coordinates (`onset_beat`, `duration_beat`, `onset_quarter`, `duration_quarter`,
    `measure`, `beat_in_measure`, `pickup_beats`, or `PedalLine` beat/quarter coordinates).
    """
    d = float(trim_offset_sec)
    if not math.isfinite(d):
        raise ValueError(f"trim_offset_sec must be finite, got {trim_offset_sec!r}")

    shifted_grid = result.beat_grid.shift_time(d)
    if d == 0.0:
        shifted_notes = [replace(qn) for qn in result.notes]
    else:
        shifted_notes = [
            replace(
                qn,
                onset_sec=float(qn.onset_sec + d) if math.isfinite(qn.onset_sec) else qn.onset_sec,
                offset_sec=float(qn.offset_sec + d) if math.isfinite(qn.offset_sec) else qn.offset_sec,
            )
            for qn in result.notes
        ]

    meta = dict(result.metadata) if isinstance(result.metadata, dict) else {}
    raw_repeat_map = meta.get("repeat_map")
    if isinstance(raw_repeat_map, dict):
        def _shift_seg_times(seg_dict: dict) -> dict:
            out = dict(seg_dict)
            for k_sec in ("start_sec", "end_sec"):
                v_sec = out.get(k_sec)
                if isinstance(v_sec, (int, float)) and not isinstance(v_sec, bool) and math.isfinite(v_sec):
                    out[k_sec] = float(v_sec + d)
            return out

        new_rm = dict(raw_repeat_map)
        if isinstance(raw_repeat_map.get("playthrough_timeline"), list):
            new_rm["playthrough_timeline"] = [
                _shift_seg_times(seg) if isinstance(seg, dict) else seg
                for seg in raw_repeat_map["playthrough_timeline"]
            ]
        if isinstance(raw_repeat_map.get("visual_measure_times"), list):
            new_vmt = []
            for entry in raw_repeat_map["visual_measure_times"]:
                if isinstance(entry, dict):
                    new_entry = dict(entry)
                    if isinstance(entry.get("passes"), list):
                        new_entry["passes"] = [
                            _shift_seg_times(p) if isinstance(p, dict) else p
                            for p in entry["passes"]
                        ]
                    new_vmt.append(new_entry)
                else:
                    new_vmt.append(entry)
            new_rm["visual_measure_times"] = new_vmt
        meta["repeat_map"] = new_rm
    meta["trim_offset_sec"] = d
    copied_ott = clone_note_ottava_probs(result.note_ottava_probs)
    if isinstance(meta.get("note_ottava_probs"), Mapping):
        meta["note_ottava_probs"] = clone_note_ottava_probs(meta["note_ottava_probs"])

    return ScoreResult(
        beat_grid=shifted_grid,
        key_fifths=result.key_fifths,
        key_mode=result.key_mode,
        notes=shifted_notes,
        pedal_lines=list(result.pedal_lines),
        title=result.title,
        composer=result.composer,
        metadata=meta,
        note_ottava_probs=copied_ott,
    )

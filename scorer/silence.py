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

import copy
from typing import List, Mapping, Sequence, Tuple

from . import _native
from .ottava import clone_note_ottava_probs
from .types import NoteEvent, PedalInterval, QuantizedNote, ScoreResult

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
    rows = _native.sanitize_note_events(
        notes, default_fallback_dur_sec=float(default_fallback_dur_sec)
    )
    return [
        NoteEvent(onset_sec=on, offset_sec=off, pitch=pitch, velocity=vel, note_id=nid)
        for on, off, pitch, vel, nid in rows
    ]


def sanitize_pedal_intervals(pedals: Sequence[PedalInterval]) -> List[PedalInterval]:
    """Drop non-finite, inverted, or near-zero-length sustain pedal intervals."""
    rows = _native.sanitize_pedal_intervals(pedals)
    return [PedalInterval(onset_sec=on, offset_sec=off, value=val) for on, off, val in rows]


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
    note_rows, pedal_rows, trim_off = _native.trim_performance_silence(
        notes,
        pedals,
        lead_margin_sec=float(lead_margin_sec),
        tail_margin_sec=float(tail_margin_sec),
    )
    trimmed_notes = [
        NoteEvent(onset_sec=on, offset_sec=off, pitch=pitch, velocity=vel, note_id=nid)
        for on, off, pitch, vel, nid in note_rows
    ]
    trimmed_pedals = [
        PedalInterval(onset_sec=on, offset_sec=off, value=val)
        for on, off, val in pedal_rows
    ]
    return trimmed_notes, trimmed_pedals, float(trim_off)


def restore_score_timestamps(result: ScoreResult, trim_offset_sec: float) -> ScoreResult:
    """Shift wall-clock timestamps in `result` by `+trim_offset_sec` and record metadata.

    Shifts `beat_grid.beats_sec`, `beat_grid.downbeats_sec`, and every
    `QuantizedNote.{onset_sec, offset_sec}` without altering any metrical/engraving
    coordinates (`onset_beat`, `duration_beat`, `onset_quarter`, `duration_quarter`,
    `measure`, `beat_in_measure`, `pickup_beats`, or `PedalLine` beat/quarter coordinates).
    """
    restored = _native.engine_restore_score_timestamps(result, float(trim_offset_sec))
    d = float(restored["trim_offset_sec"])
    shifted_grid = result.beat_grid.shift_time(d)
    shifted_notes: List[QuantizedNote] = []
    for qn, (on_sec, off_sec) in zip(result.notes, restored["note_times"]):
        n_qn = copy.copy(qn)
        n_qn.onset_sec = float(on_sec)
        n_qn.offset_sec = float(off_sec)
        shifted_notes.append(n_qn)

    meta = dict(result.metadata) if isinstance(result.metadata, dict) else {}
    if restored["repeat_map"] is not None:
        meta["repeat_map"] = restored["repeat_map"]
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

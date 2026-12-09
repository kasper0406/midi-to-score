"""End-to-end rule-based symbolic scoring pipeline (Milestone 1 baseline)."""

from __future__ import annotations

from typing import Sequence

from .beats import estimate_beats_and_metre
from .musicxml import estimate_tempo_segments
from .pitch import (
    estimate_key_segments,
    estimate_key_signature,
    fix_simultaneous_augmented_unisons,
    key_fifths_for_notes,
    spell_pitches_ps13,
)
from .quantize import quantize_notes, simplify_pedals
from .silence import (
    DEFAULT_LEAD_MARGIN_SEC,
    DEFAULT_TAIL_MARGIN_SEC,
    restore_score_timestamps,
    sanitize_note_events,
    sanitize_pedal_intervals,
    trim_performance_silence,
)
from .staff import assign_staves
from .types import BeatGrid, NoteEvent, PedalInterval, ScoreResult, TimeSignature
from .voices import assign_voices_in_staves


def score_piece(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    title: str = "",
    composer: str = "",
    trim_silence: bool = True,
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
) -> ScoreResult:
    """Run the complete rule-based symbolic scoring pipeline on note + pedal events.

    Stages:
      0. Audio-sync-preserving leading/trailing silence trimming (preserving pickups/anacrusis).
      1. Beat, downbeat, tempo map, and metre estimation (onset clusters + Ellis DP + joint metre/phase).
      2. Global two-staff (LH / RH) separation via Viterbi DP.
      3. Chord clustering, Viterbi per-beat subdivision search, and sustain-pedal-aware duration quantisation.
      4. Within-staff voice separation (1 voice default; 2nd voice only when rhythms are independent).
      5. Key signature estimation (Temperley profiles) + Meredith ps13 pitch spelling.
      6. Pedal line simplification & exact wall-clock timestamp restoration.
    """
    ordered_notes = sorted(
        sanitize_note_events(notes),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    ordered_pedals = sorted(
        sanitize_pedal_intervals(pedals),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )

    if trim_silence:
        work_notes, work_pedals, trim_offset_sec = trim_performance_silence(
            ordered_notes,
            ordered_pedals,
            lead_margin_sec=lead_margin_sec,
            tail_margin_sec=tail_margin_sec,
        )
    else:
        work_notes, work_pedals, trim_offset_sec = ordered_notes, ordered_pedals, 0.0

    if not work_notes:
        empty_grid = BeatGrid(
            beats_sec=[],
            downbeats_sec=[],
            downbeat_indices=[],
            time_signature=TimeSignature(4, 4),
            pickup_beats=0,
            tempo_bpm_median=120.0,
        )
        return ScoreResult(
            beat_grid=empty_grid,
            key_fifths=0,
            key_mode="major",
            notes=[],
            pedal_lines=[],
            title=title,
            composer=composer,
            metadata={
                "num_input_notes": 0,
                "num_input_pedals": len(ordered_pedals),
                "num_quantized_notes": 0,
                "num_pedal_lines": 0,
                "key_segments": [],
                "tempo_segments": [],
                "trim_offset_sec": 0.0,
            },
        )

    # Stage 1: Beats, downbeats, metre
    beat_grid = estimate_beats_and_metre(work_notes, work_pedals)

    # Stage 2: Two-staff assignment (done before duration quantization so pedal-aware IOI uses same hand)
    staves = assign_staves(work_notes)

    # Stage 3: Rhythm & duration quantisation (sustain-pedal aware)
    qnotes = quantize_notes(work_notes, work_pedals, beat_grid, staves)

    # Stage 4: Within-staff voice separation
    assign_voices_in_staves(qnotes)

    # Stage 5: Key signature (global + mid-piece segments) & Meredith ps13 pitch spelling
    key_fifths, key_mode = estimate_key_signature(work_notes)
    key_segments = estimate_key_segments(qnotes, initial_key=(key_fifths, key_mode))
    open_kf, open_km = (key_segments[0][2], key_segments[0][3]) if key_segments else (key_fifths, key_mode)
    note_kfs = key_fifths_for_notes(qnotes, key_segments, default_fifths=open_kf) if len(key_segments) > 1 else None
    spellings = spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=open_kf, note_key_fifths=note_kfs)
    for qn, (step, alter, octave) in zip(qnotes, spellings):
        qn.step = step
        qn.alter = alter
        qn.octave = octave
    fix_simultaneous_augmented_unisons(
        qnotes,
        default_fifths=open_kf,
        default_mode=open_km,
        key_segments=key_segments,
    )

    # Stage 6: Pedal lines & section tempo map
    pedal_lines = simplify_pedals(work_pedals, beat_grid)
    tempo_segments = estimate_tempo_segments(beat_grid)

    res = ScoreResult(
        beat_grid=beat_grid,
        key_fifths=open_kf,
        key_mode=open_km,
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata={
            "num_input_notes": len(ordered_notes),
            "num_input_pedals": len(ordered_pedals),
            "num_quantized_notes": len(qnotes),
            "num_pedal_lines": len(pedal_lines),
            "key_segments": key_segments,
            "tempo_segments": tempo_segments,
        },
    )
    return restore_score_timestamps(res, trim_offset_sec)

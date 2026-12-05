"""End-to-end rule-based symbolic scoring pipeline (Milestone 1 baseline)."""

from __future__ import annotations

from typing import Sequence

from .beats import estimate_beats_and_metre
from .pitch import estimate_key_signature, spell_pitches_ps13
from .quantize import quantize_notes, simplify_pedals
from .staff import assign_staves
from .types import NoteEvent, PedalInterval, ScoreResult
from .voices import assign_voices_in_staves


def score_piece(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    title: str = "",
    composer: str = "",
) -> ScoreResult:
    """Run the complete rule-based symbolic scoring pipeline on note + pedal events.

    Stages:
      1. Beat, downbeat, tempo map, and metre estimation (onset clusters + Ellis DP + joint metre/phase).
      2. Global two-staff (LH / RH) separation via Viterbi DP.
      3. Chord clustering, Viterbi per-beat subdivision search, and sustain-pedal-aware duration quantisation.
      4. Within-staff voice separation (1 voice default; 2nd voice only when rhythms are independent).
      5. Key signature estimation (Temperley profiles) + Meredith ps13 pitch spelling.
      6. Pedal line simplification.
    """
    ordered_notes = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    ordered_pedals = sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec))

    # Stage 1: Beats, downbeats, metre
    beat_grid = estimate_beats_and_metre(ordered_notes, ordered_pedals)

    # Stage 2: Two-staff assignment (done before duration quantization so pedal-aware IOI uses same hand)
    staves = assign_staves(ordered_notes)

    # Stage 3: Rhythm & duration quantisation (sustain-pedal aware)
    qnotes = quantize_notes(ordered_notes, ordered_pedals, beat_grid, staves)

    # Stage 4: Within-staff voice separation
    assign_voices_in_staves(qnotes)

    # Stage 5: Key signature & Meredith ps13 pitch spelling
    key_fifths, key_mode = estimate_key_signature(ordered_notes)
    spellings = spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=key_fifths)
    for qn, (step, alter, octave) in zip(qnotes, spellings):
        qn.step = step
        qn.alter = alter
        qn.octave = octave

    # Stage 6: Pedal lines
    pedal_lines = simplify_pedals(ordered_pedals, beat_grid)

    return ScoreResult(
        beat_grid=beat_grid,
        key_fifths=key_fifths,
        key_mode=key_mode,
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata={
            "num_input_notes": len(ordered_notes),
            "num_input_pedals": len(ordered_pedals),
            "num_quantized_notes": len(qnotes),
            "num_pedal_lines": len(pedal_lines),
        },
    )

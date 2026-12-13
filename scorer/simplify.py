"""Non-destructive score simplification and learner-mode presets ("clean" and "easy").

Pure transforms over `ScoreResult` returning a fresh `ScoreResult` without mutating
inputs or altering `beat_grid`, `key_fifths`, `key_mode`, `pedal_lines`, or `metadata`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

from . import _native
from .types import ScoreResult

__all__ = [
    "SIMPLIFY_CLEAN_CONFIG",
    "SIMPLIFY_EASY_CONFIG",
    "SIMPLIFY_PRESETS",
    "SimplifyConfig",
    "get_simplify_config",
    "simplify_score_result",
]


@dataclass(frozen=True)
class SimplifyConfig:
    """Configuration for deterministic learner/cleaning score simplification."""

    mode: str = "clean"
    # Ghost / bleed note filtering
    drop_ghost_notes: bool = True
    ghost_min_abs_vel: int = 22
    ghost_max_abs_vel: Optional[int] = 60
    ghost_percentile: float = 15.0
    ghost_vel_contrast: int = 18
    ghost_window_sec: float = 0.25
    ghost_max_dur_quarter: float = 0.25
    ghost_max_dur_sec: float = 0.14
    # Chord density & hand-span capping
    cap_chords: bool = True
    max_rh_chord_notes: int = 4
    max_lh_chord_notes: int = 4
    max_hand_span_semitones: Optional[int] = None
    # Per-staff voice capping
    max_voices_per_staff: int = 2


SIMPLIFY_CLEAN_CONFIG = SimplifyConfig(
    mode="clean",
    drop_ghost_notes=True,
    cap_chords=True,
    max_rh_chord_notes=4,
    max_lh_chord_notes=4,
    max_hand_span_semitones=None,
    max_voices_per_staff=2,
)

SIMPLIFY_EASY_CONFIG = SimplifyConfig(
    mode="easy",
    drop_ghost_notes=True,
    cap_chords=True,
    max_rh_chord_notes=3,
    max_lh_chord_notes=2,
    max_hand_span_semitones=12,
    max_voices_per_staff=1,
)

SIMPLIFY_PRESETS: Dict[str, SimplifyConfig] = {
    "clean": SIMPLIFY_CLEAN_CONFIG,
    "easy": SIMPLIFY_EASY_CONFIG,
}


def get_simplify_config(mode: str) -> SimplifyConfig:
    """Return the named `SimplifyConfig` preset (`'clean'` or `'easy'`)."""
    key = _native.simplify_validate_mode(mode)
    return SIMPLIFY_PRESETS[key]


def simplify_score_result(
    score_result: ScoreResult,
    mode: str = "clean",
    config: Optional[SimplifyConfig] = None,
) -> ScoreResult:
    """Return a pure, non-destructive simplified copy of `score_result`.

    Modes:
      - `'clean'`: drops quiet short ghost/bleed notes, trims extreme inner polyphony
        (>4 simultaneous notes/hand), and caps to <=2 voices per staff.
      - `'easy'`: learner arrangement dropping ghosts, capping chord density to <=3 RH / <=2 LH
        notes (preserving melody + bass + key harmonic tones) within <=12 semitones per hand,
        and merging voices cleanly into 1 voice per staff.
    """
    updates, copied_meta, filtered_ott = _native.simplify_score_result(
        score_result, mode, config
    )
    src_notes = score_result.notes
    simplified_notes = [
        replace(
            src_notes[orig_idx],
            onset_quarter=on_q,
            duration_quarter=dur_q,
            onset_beat=on_b,
            duration_beat=dur_b,
            measure=meas,
            beat_in_measure=bib,
            voice=voice,
        )
        for orig_idx, on_q, dur_q, on_b, dur_b, meas, bib, voice in updates
    ]
    return ScoreResult(
        beat_grid=score_result.beat_grid.shift_time(0.0),
        key_fifths=int(score_result.key_fifths),
        key_mode=str(score_result.key_mode),
        notes=simplified_notes,
        pedal_lines=list(score_result.pedal_lines),
        title=str(score_result.title),
        composer=str(score_result.composer),
        metadata=copied_meta,
        note_ottava_probs=filtered_ott,
    )

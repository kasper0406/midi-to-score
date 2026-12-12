"""Key signature estimation (Temperley profiles) and pitch spelling (Meredith ps13), backed by `scorer._native`."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from . import _native
from .types import NoteEvent, QuantizedNote


def estimate_key_signature(notes: Sequence[NoteEvent]) -> Tuple[int, str]:
    """Estimate global key signature `(fifths, mode)` using duration-capped Temperley profiles."""
    if not notes:
        return 0, "major"
    fifths, mode = _native.pitch_estimate_key_signature(notes)
    return int(fifths), str(mode)


def estimate_key_segments(
    notes: Sequence[QuantizedNote],
    *,
    initial_key: Optional[Tuple[int, str]] = None,
    num_bars: Optional[int] = None,
    min_segment_bars: int = 8,
    switch_penalty: float = 3.2,
    rel_mode_penalty: float = 0.25,
    global_prior_weight: float = 0.03,
    silence_break_sec: float = 4.5,
) -> List[Tuple[int, int, int, str]]:
    """Detect deterministic mid-piece key-signature segments via dwell-constrained Viterbi DP."""
    init_arg = None if initial_key is None else (int(initial_key[0]), str(initial_key[1]))
    num_bars_arg = None if num_bars is None else int(num_bars)
    rows = _native.pitch_estimate_key_segments(
        notes,
        initial_key=init_arg,
        num_bars=num_bars_arg,
        min_segment_bars=int(min_segment_bars),
        switch_penalty=float(switch_penalty),
        rel_mode_penalty=float(rel_mode_penalty),
        global_prior_weight=float(global_prior_weight),
        silence_break_sec=float(silence_break_sec),
    )
    return [(int(s), int(e), int(f), str(m)) for s, e, f, m in rows]


def key_fifths_for_notes(
    notes: Sequence[QuantizedNote],
    key_segments: Sequence[Tuple[int, int, int, str]],
    default_fifths: int = 0,
) -> List[int]:
    """Map each QuantizedNote to its active measure's key signature `fifths`."""
    if not notes:
        return []
    segs = [(int(s), int(e), int(f), str(m)) for s, e, f, m in key_segments]
    return list(
        _native.pitch_key_fifths_for_notes(
            notes,
            segs,
            default_fifths=int(default_fifths),
        )
    )


def key_signature_pc_to_step_id(key_fifths: int) -> Tuple[int, ...]:
    """Return line-of-fifths pitch-class -> diatonic step ID (0=C..6=B) table."""
    return tuple(int(v) for v in _native.pitch_key_signature_pc_to_step_id(int(key_fifths)))


def spell_pitches_ps13(
    pitches: Sequence[int],
    *,
    key_fifths: int = 0,
    note_key_fifths: Optional[Sequence[int]] = None,
    k_pre: int = 10,
    k_post: int = 40,
    key_prior_weight: float = 2.0,
) -> List[Tuple[str, int, int]]:
    """Spell MIDI pitches into `(step, alter, octave)` using Meredith's ps13 algorithm."""
    if len(pitches) == 0:
        return []
    rows = _native.pitch_spell_pitches_ps13(
        pitches,
        key_fifths=int(key_fifths),
        note_key_fifths=note_key_fifths,
        k_pre=int(k_pre),
        k_post=int(k_post),
        key_prior_weight=float(key_prior_weight),
    )
    return [(str(s), int(a), int(o)) for s, a, o in rows]


def resolve_chord_augmented_unison_spellings(
    pitches: Sequence[int],
    spellings: Sequence[Tuple[str, int, int]],
    *,
    key_fifths: int = 0,
    key_mode: str = "major",
    mutable_mask: Optional[Sequence[bool]] = None,
) -> List[Tuple[str, int, int]]:
    """Respell simultaneous augmented unisons (e.g. E5 + E#5) in a chord into minor 2nds."""
    sp_norm = [(str(s), int(a), int(o)) for s, a, o in spellings]
    rows = _native.pitch_resolve_chord_augmented_unison_spellings(
        pitches,
        sp_norm,
        key_fifths=int(key_fifths),
        key_mode=str(key_mode or "major"),
        mutable_mask=mutable_mask,
    )
    return [(str(s), int(a), int(o)) for s, a, o in rows]


def fix_simultaneous_augmented_unisons(
    notes: Sequence[QuantizedNote],
    *,
    default_fifths: int = 0,
    default_mode: str = "major",
    key_segments: Optional[Sequence[Tuple[int, int, int, str]]] = None,
    divisions_per_quarter: int = 24,
) -> int:
    """Post-pass over simultaneous same-voice chords to eliminate augmented unisons."""
    if len(notes) < 2:
        return 0
    segs_arg = (
        None
        if key_segments is None
        else [(int(s), int(e), int(f), str(m)) for s, e, f, m in key_segments]
    )
    updates = _native.pitch_fix_simultaneous_augmented_unisons(
        notes,
        default_fifths=int(default_fifths),
        default_mode=str(default_mode or "major"),
        key_segments=segs_arg,
        divisions_per_quarter=int(divisions_per_quarter),
    )
    for idx, step, alter, octave in updates:
        notes[idx].step = str(step)
        notes[idx].alter = int(alter)
        notes[idx].octave = int(octave)
    return len(updates)

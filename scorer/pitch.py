"""Key signature estimation (Krumhansl-Schmuckler / Temperley) and pitch spelling (Meredith ps13)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .types import NoteEvent

# Temperley (1999) CBMS key profiles (stronger than raw Krumhansl-Kessler on classical piano MIDI)
_MAJOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64
)
_MINOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64
)

# Tonic pitch class (0=C..11=B) -> standard key signature fifths in [-6, +6]
_MAJOR_PC_TO_FIFTHS = {
    0: 0,   # C
    7: 1,   # G
    2: 2,   # D
    9: 3,   # A
    4: 4,   # E
    11: 5,  # B
    6: 6,   # F#
    5: -1,  # F
    10: -2, # Bb
    3: -3,  # Eb
    8: -4,  # Ab
    1: -5,  # Db
}

_MINOR_PC_TO_FIFTHS = {
    9: 0,   # a
    4: 1,   # e
    11: 2,  # b
    6: 3,   # f#
    1: 4,   # c#
    8: 5,   # g#
    3: -6,  # eb (or d#=+6)
    2: -1,  # d
    7: -2,  # g
    0: -3,  # c
    5: -4,  # f
    10: -5, # bb
}

# Diatonic morph (0=C, 1=D, 2=E, 3=F, 4=G, 5=A, 6=B)
_MORPH_TO_STEP = ("C", "D", "E", "F", "G", "A", "B")
_MORPH_TO_NATURAL_PC = (0, 2, 4, 5, 7, 9, 11)

# Meredith (2006) ps13 chromatic-interval -> diatonic-morph-interval table
# Relative to tonic (0=1, 1=b2, 2=2, 3=b3, 4=3, 5=4, 6=#4, 7=5, 8=b6, 9=6, 10=b7, 11=7)
_PS13_MORPH_INT = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)

# Default diatonic morph for each chromatic pitch class when acting as a tonic in ps13
# (matches Meredith 2006 initMorph: C, Db/C#->C#, D, Eb, E, F, F#, G, Ab, A, Bb, B)
_DEFAULT_TONIC_MORPH = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)


def estimate_key_signature(notes: Sequence[NoteEvent]) -> Tuple[int, str]:
    """Estimate global key signature `(fifths, mode)` using duration-capped Temperley profiles.

    Caps note duration at 1.5 s so sustain-extended notes do not swamp key estimation,
    and adds a modest cadence weight to the opening and closing 2 seconds of the piece.
    """
    if not notes:
        return 0, "major"

    pc_weights = np.zeros(12, dtype=np.float64)
    t_min = min(n.onset_sec for n in notes)
    t_max = max(n.onset_sec for n in notes)

    for n in notes:
        dur = min(max(n.duration_sec, 0.05), 1.5)
        vel_w = 0.5 + 0.5 * (max(1, min(127, n.velocity)) / 127.0)
        bass_w = 1.25 if n.pitch < 52 else 1.0
        cadence_w = 1.0
        if n.onset_sec >= t_max - 2.0 or n.onset_sec <= t_min + 2.0:
            cadence_w = 1.5
        pc_weights[n.pitch % 12] += dur * vel_w * bass_w * cadence_w

    if pc_weights.sum() <= 0.0:
        return 0, "major"

    pc_norm = pc_weights - pc_weights.mean()
    pc_std = float(np.linalg.norm(pc_norm))
    if pc_std <= 1e-12:
        return 0, "major"

    maj_norm = _MAJOR_PROFILE - _MAJOR_PROFILE.mean()
    maj_norm = maj_norm / np.linalg.norm(maj_norm)
    min_norm = _MINOR_PROFILE - _MINOR_PROFILE.mean()
    min_norm = min_norm / np.linalg.norm(min_norm)

    best_score = -1e9
    best_fifths = 0
    best_mode = "major"

    for tonic in range(12):
        rot = np.roll(pc_norm, -tonic) / pc_std
        maj_corr = float(np.dot(rot, maj_norm))
        min_corr = float(np.dot(rot, min_norm))
        if maj_corr > best_score:
            best_score = maj_corr
            best_fifths = _MAJOR_PC_TO_FIFTHS[tonic]
            best_mode = "major"
        if min_corr > best_score:
            best_score = min_corr
            best_fifths = _MINOR_PC_TO_FIFTHS[tonic]
            best_mode = "minor"

    return best_fifths, best_mode


def _key_signature_pc_to_morph(key_fifths: int) -> Tuple[int, ...]:
    """Build a line-of-fifths centered pitch-class -> morph table for a given key signature."""
    # Center on the major tonic's line-of-fifths position (= key_fifths).
    # Choose the 12 contiguous TPCs in [key_fifths - 5, key_fifths + 6].
    # TPC -> pitch class: (7 * tpc) % 12; TPC -> morph: (4 * tpc) % 7.
    pc_to_morph = [0] * 12
    for tpc in range(key_fifths - 5, key_fifths + 7):
        pc = (7 * tpc) % 12
        morph = (4 * tpc) % 7
        pc_to_morph[pc] = morph
    return tuple(pc_to_morph)


def _morph_to_spelling(midi_pitch: int, morph: int) -> Tuple[str, int, int]:
    """Convert `(midi_pitch, morph in 0..6)` to `(step, alter, octave)`."""
    pc = midi_pitch % 12
    nat_pc = _MORPH_TO_NATURAL_PC[morph]
    diff = (pc - nat_pc) % 12
    if diff > 6:
        diff -= 12
    # Clamp rare triple-accidentals back to nearest valid morph
    if abs(diff) > 2:
        # Pick closest natural/single-accidental morph
        for alt_m in range(7):
            d2 = (pc - _MORPH_TO_NATURAL_PC[alt_m]) % 12
            if d2 > 6:
                d2 -= 12
            if abs(d2) <= 1:
                morph = alt_m
                diff = d2
                break
    step = _MORPH_TO_STEP[morph]
    alter = int(diff)
    octave = (midi_pitch - alter) // 12 - 1
    return step, alter, int(octave)


def spell_pitches_ps13(
    pitches: Sequence[int],
    *,
    key_fifths: int = 0,
    k_pre: int = 10,
    k_post: int = 40,
    key_prior_weight: float = 2.0,
) -> List[Tuple[str, int, int]]:
    """Spell MIDI pitches into `(step, alter, octave)` using Meredith's ps13 algorithm.

    Args:
        pitches: Time-ordered sequence of MIDI pitches.
        key_fifths: Global key signature in [-7, +7], used to initialize tonic morphs
            and provide a light tie-breaking prior.
        k_pre: Context notes before note i (Meredith default: 10).
        k_post: Context notes after note i (Meredith default: 40).
        key_prior_weight: Equivalent count weight for the global key signature prior.
    """
    n = len(pitches)
    if n == 0:
        return []

    pcs = np.fromiter((int(p) % 12 for p in pitches), dtype=np.int32, count=n)
    tonic_morph = _key_signature_pc_to_morph(key_fifths)

    # Precompute tonic_assign[t, c] = morph assigned to pitch class c if tonic is t
    tonic_assign = np.empty((12, 12), dtype=np.int32)
    for t in range(12):
        tm = tonic_morph[t]
        for c in range(12):
            tonic_assign[t, c] = (tm + _PS13_MORPH_INT[(c - t) % 12]) % 7

    # Prefix sums of pitch-class counts for O(1) sliding window histogram
    prefix = np.zeros((n + 1, 12), dtype=np.float64)
    for i, c in enumerate(pcs):
        prefix[i + 1] = prefix[i]
        prefix[i + 1, c] += 1.0

    chosen_morphs = np.empty(n, dtype=np.int32)
    for i in range(n):
        lo = max(0, i - k_pre)
        hi = min(n, i + k_post)
        cnt = prefix[hi] - prefix[lo]
        c = int(pcs[i])
        morph_scores = np.zeros(7, dtype=np.float64)
        for t in range(12):
            morph_scores[tonic_assign[t, c]] += cnt[t]
        # Soft global key signature prior (breaks ties and stabilizes sparse passages)
        morph_scores[tonic_morph[c]] += key_prior_weight
        chosen_morphs[i] = int(np.argmax(morph_scores))

    # Pass 2: Meredith-style neighbor / passing-note local consistency pass
    # Fix obvious chromatic neighbor glitches (p_prev == p_next and |p_i - p_prev| == 1):
    # neighbor should have a different letter name than the surrounding notes if it's a diatonic
    # half-step, and passing tones p_prev -> p_i -> p_next moving by 1+1 semitones should stay
    # within <= 1 accidental.
    for i in range(1, n - 1):
        p_prev, p_cur, p_next = int(pitches[i - 1]), int(pitches[i]), int(pitches[i + 1])
        if p_prev == p_next and abs(p_cur - p_prev) == 1:
            m_surr = int(chosen_morphs[i - 1])
            m_cur = int(chosen_morphs[i])
            if m_cur == m_surr:
                # Try adjacent letter name (step up for upper neighbor, down for lower)
                cand_m = (m_surr + (1 if p_cur > p_prev else -1)) % 7
                _, cand_alt, _ = _morph_to_spelling(p_cur, cand_m)
                if abs(cand_alt) <= 1:
                    chosen_morphs[i] = cand_m

    return [_morph_to_spelling(int(pitches[i]), int(chosen_morphs[i])) for i in range(n)]

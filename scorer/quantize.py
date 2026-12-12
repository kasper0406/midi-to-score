"""Rhythm quantisation, Viterbi subdivision search, and sustain-pedal-aware note-value estimation, backed by `scorer._native`."""

from __future__ import annotations

from typing import Dict, List, Sequence

from . import _native
from .types import BeatGrid, NoteEvent, PedalInterval, PedalLine, QuantizedNote

# Divisions per quarter note used throughout quantization and MusicXML export.
# 24 = LCM(1, 2, 3, 4, 6, 8): exact integer representation for binary, dotted, and triplet values down to 32nd.
DIVISIONS_PER_QUARTER: int = 24


def _choose_subdivisions_per_beat(
    beat_fractions: Dict[int, List[float]],
    num_beats: int,
    *,
    is_compound: bool,
    switch_penalty: float = 0.009,
) -> List[int]:
    """Select the simplest subdivision grid per beat using Viterbi DP."""
    return list(
        _native.baseline_choose_subdivisions_per_beat(
            beat_fractions,
            int(num_beats),
            bool(is_compound),
            switch_penalty=float(switch_penalty),
        )
    )


def _snap_duration_quarter(
    target_q: float,
    *,
    allow_triplets: bool,
    max_q: float,
) -> float:
    """Snap a positive quarter-note duration to the closest legal musical duration."""
    return float(
        _native.baseline_snap_duration_quarter(
            float(target_q),
            bool(allow_triplets),
            float(max_q),
        )
    )


def simplify_pedals(
    pedals: Sequence[PedalInterval],
    beat_grid: BeatGrid,
    *,
    min_duration_sec: float = 0.08,
    merge_gap_sec: float = 0.12,
) -> List[PedalLine]:
    """Merge short pedal gaps, drop blips, and quantize pedal lines onto the beat grid."""
    if not pedals:
        return []
    grid_v2 = beat_grid._ensure_native() if hasattr(beat_grid, "_ensure_native") else None
    rows = _native.simplify_pedals(
        pedals,
        beats_sec=beat_grid.beats_sec,
        tempo_bpm_median=float(beat_grid.tempo_bpm_median),
        fallback_qpb=float(beat_grid.time_signature.quarters_per_beat),
        grid_v2=grid_v2,
        min_duration_sec=float(min_duration_sec),
        merge_gap_sec=float(merge_gap_sec),
    )
    return [PedalLine(*t) for t in rows]


def quantize_notes(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beat_grid: BeatGrid,
    staves: Sequence[int],
    *,
    chord_tol_sec: float = 0.035,
    chord_tol_beats: float = 0.075,
) -> List[QuantizedNote]:
    """Quantize note onsets and sustain-pedal-aware durations onto the estimated beat grid."""
    if not notes:
        return []
    ts = beat_grid.time_signature
    rows = _native.baseline_quantize_notes(
        notes,
        pedals,
        beat_grid.beats_sec,
        float(beat_grid.tempo_bpm_median),
        int(ts.numerator),
        int(ts.denominator),
        int(beat_grid.pickup_beats),
        staves,
        chord_tol_sec=float(chord_tol_sec),
        chord_tol_beats=float(chord_tol_beats),
    )
    return [
        QuantizedNote(
            note_id=str(nid),
            pitch=int(pitch),
            onset_sec=float(on_s),
            offset_sec=float(off_s),
            velocity=int(vel),
            onset_beat=float(on_b),
            duration_beat=float(dur_b),
            onset_quarter=float(on_q),
            duration_quarter=float(dur_q),
            measure=int(meas),
            beat_in_measure=float(bim),
            subdivision=int(subdiv),
            staff=int(staff),
            voice=int(voice),
            under_pedal=bool(under_ped),
        )
        for (
            (nid, pitch, on_s, off_s, vel),
            (on_b, dur_b, on_q, dur_q, meas, bim, subdiv, staff, voice, under_ped),
        ) in rows
    ]

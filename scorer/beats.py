"""Rule-based beat, downbeat, tempo map, and metre estimation, backed by `scorer._native`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from . import _native
from .types import BeatGrid, NoteEvent, PedalInterval, TimeSignature

CANDIDATE_METRES: Tuple[TimeSignature, ...] = (
    TimeSignature(4, 4),
    TimeSignature(3, 4),
    TimeSignature(2, 4),
    TimeSignature(6, 8),
    TimeSignature(9, 8),
)


@dataclass
class _OnsetCluster:
    time: float
    pitches: List[int]
    max_vel: int
    mean_vel: float
    lowest_pitch: int
    salience: float
    downbeat_salience: float
    under_pedal: bool


def build_onset_clusters(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    cluster_tol_sec: float = 0.038,
) -> List[_OnsetCluster]:
    """Group near-simultaneous attacks into onset clusters with beat & downbeat salience."""
    if not notes:
        return []
    rows = _native.baseline_build_onset_clusters(
        notes,
        pedals,
        cluster_tol_sec=float(cluster_tol_sec),
    )
    return [
        _OnsetCluster(
            time=float(t),
            pitches=[int(p) for p in pitches],
            max_vel=int(max_v),
            mean_vel=float(mean_v),
            lowest_pitch=int(low_p),
            salience=float(sal),
            downbeat_salience=float(db_sal),
            under_pedal=bool(under_ped),
        )
        for t, pitches, max_v, mean_v, low_p, sal, db_sal, under_ped in rows
    ]


def estimate_candidate_periods(
    clusters: Sequence[_OnsetCluster],
    *,
    min_period: float = 0.26,
    max_period: float = 1.45,
    max_candidates: int = 8,
) -> List[float]:
    """Generate candidate base beat periods (seconds) via onset-salience autocorrelation + IOIs."""
    return list(
        _native.baseline_estimate_candidate_periods(
            clusters,
            min_period=float(min_period),
            max_period=float(max_period),
            max_candidates=int(max_candidates),
        )
    )


def _track_beats_dp(
    clusters: Sequence[_OnsetCluster],
    base_period: float,
    *,
    tempo_penalty: float = 55.0,
    smooth_penalty: float = 28.0,
) -> Tuple[List[float], List[float], List[float]]:
    """Track beat times using Ellis-style DP directly over onset clusters + silence filler nodes."""
    if not clusters:
        return [], [], []
    beats_sec, beat_sal, beat_db = _native.baseline_track_beats_dp(
        clusters,
        float(base_period),
        tempo_penalty=float(tempo_penalty),
        smooth_penalty=float(smooth_penalty),
    )
    return list(beats_sec), list(beat_sal), list(beat_db)


def estimate_beats_and_metre(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
) -> BeatGrid:
    """Estimate beat times, downbeats, metre, pickup length, and tempo from notes & pedals."""
    beats_sec, downbeats_sec, db_indices, (ts_num, ts_den), pickup_beats, bpm, debug = (
        _native.baseline_estimate_beats_and_metre(notes, pedals)
    )
    return BeatGrid(
        beats_sec=list(beats_sec),
        downbeats_sec=list(downbeats_sec),
        downbeat_indices=[int(i) for i in db_indices],
        time_signature=TimeSignature(int(ts_num), int(ts_den)),
        pickup_beats=int(pickup_beats),
        tempo_bpm_median=float(bpm),
        debug=dict(debug),
    )

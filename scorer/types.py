"""Core data types for the symbolic piano scorer and (n)ASAP evaluation harness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TimeSignature:
    """Musical time signature with ASAP-compatible beat count per measure."""

    numerator: int
    denominator: int

    @property
    def is_compound(self) -> bool:
        return self.numerator in (6, 9, 12, 24) and self.denominator in (8, 16)

    @property
    def beats_per_bar(self) -> int:
        """Number of metrical beats per bar, matching ASAP conventions (e.g. 6/8 -> 2)."""
        if self.is_compound:
            return self.numerator // 3
        return self.numerator

    @property
    def quarters_per_beat(self) -> float:
        """Quarter-note length of one metrical beat (1.0 for 4/4, 1.5 for 6/8, 2.0 for 2/2)."""
        if self.is_compound:
            return 3.0 * (4.0 / self.denominator)
        return 4.0 / self.denominator

    @property
    def quarters_per_bar(self) -> float:
        return self.numerator * (4.0 / self.denominator)

    @property
    def label(self) -> str:
        return f"{self.numerator}/{self.denominator}"

    @classmethod
    def parse(cls, text: str) -> "TimeSignature":
        num_s, den_s = text.strip().split("/")
        return cls(int(num_s), int(den_s))


@dataclass(frozen=True)
class NoteEvent:
    """A single performance or transcribed piano note in continuous seconds."""

    onset_sec: float
    offset_sec: float
    pitch: int  # MIDI pitch 21..108
    velocity: int = 64  # MIDI velocity 1..127
    note_id: str = ""

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)


@dataclass(frozen=True)
class PedalInterval:
    """A sustain pedal (CC64 >= 64) hold interval in continuous seconds."""

    onset_sec: float
    offset_sec: float
    value: float = 1.0  # Normalized [0, 1]

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)


@dataclass(frozen=True)
class ScoreNoteRef:
    """Ground-truth score note attributes extracted from unfolded (n)ASAP MusicXML."""

    score_id: str
    pitch: int
    onset_beat: float
    duration_beat: float
    onset_quarter: float
    duration_quarter: float
    staff: int  # 1 = treble (RH), 2 = bass (LH)
    voice: int
    step: str  # A..G
    alter: int  # -2..+2
    octave: int
    is_downbeat: bool = False
    ottava_shift: int = 0
    ottava_mask: bool = False


@dataclass
class AsapPiece:
    """Piece-level (n)ASAP performance with clean MIDI, pedal, audio slice info, and ground truth."""

    piece_id: str  # Relative path to midi_performance (unique key in asap_annotations.json)
    composer: str
    title: str
    folder: str
    maestro_split: Optional[str]  # 'train', 'validation', 'test', or None
    maestro_audio_path: Optional[Path]
    audio_start_sec: Optional[float]
    audio_end_sec: Optional[float]
    audio_padding_sec: float  # 0.5s when audio_start_sec > 0, matching ASAP initialize_dataset.py
    robust_note_alignment: bool
    score_and_performance_aligned: bool

    # Performance symbolic input (clean MIDI)
    notes: List[NoteEvent]
    pedals: List[PedalInterval]

    # Ground-truth annotations from asap_annotations.json
    beats_sec: List[float]
    downbeats_sec: List[float]
    beat_types: List[str]  # 'db', 'b', 'bR' aligned with beats_sec
    time_signatures: List[Tuple[float, TimeSignature, int]]  # (time_sec, ts, asap_beats_per_bar)
    key_signatures: List[Tuple[float, int]]  # (time_sec, fifths)

    # Tempo steadiness descriptors computed from ground-truth beats
    ibi_median_sec: float
    ibi_cv: float
    ibi_iqr_ratio: float
    local_tempo_jitter: float  # median(|diff(log(IBI))|)

    # Ground-truth score notes and alignment maps (populated when score/alignment loaded)
    score_notes: Dict[str, ScoreNoteRef] = field(default_factory=dict)
    perf_to_score_id: Dict[str, str] = field(default_factory=dict)  # perf note_id -> score_id
    score_to_perf_id: Dict[str, str] = field(default_factory=dict)  # score_id -> perf note_id

    # Provenance & licensing metadata ('cc_by' vs 'nc' for commercial-clean filtering)
    corpus_source: str = "asap"
    license_tag: str = "nc"

    @property
    def primary_time_signature(self) -> TimeSignature:
        if self.time_signatures:
            return self.time_signatures[0][1]
        return TimeSignature(4, 4)

    @property
    def primary_key_fifths(self) -> int:
        if self.key_signatures:
            return self.key_signatures[0][1]
        return 0

    @property
    def duration_sec(self) -> float:
        if self.notes:
            return max(n.offset_sec for n in self.notes)
        if self.beats_sec:
            return self.beats_sec[-1]
        return 0.0


@dataclass
class BeatGrid:
    """Estimated beat/downbeat timeline, metre, and local tempo map."""

    beats_sec: List[float]
    downbeats_sec: List[float]
    downbeat_indices: List[int]  # Indices into beats_sec that are downbeats
    time_signature: TimeSignature
    pickup_beats: int = 0
    tempo_bpm_median: float = 120.0
    debug: Dict[str, float] = field(default_factory=dict)

    def sec_to_beat(self, t_sec: float) -> float:
        """Convert continuous time in seconds to continuous beat index (0-based at beats_sec[0])."""
        beats = self.beats_sec
        if not beats:
            return t_sec * (self.tempo_bpm_median / 60.0)
        if len(beats) == 1:
            ibi = 60.0 / max(self.tempo_bpm_median, 1e-3)
            return (t_sec - beats[0]) / ibi
        if t_sec <= beats[0]:
            ibi0 = max(beats[1] - beats[0], 1e-3)
            return (t_sec - beats[0]) / ibi0
        if t_sec >= beats[-1]:
            ibil = max(beats[-1] - beats[-2], 1e-3)
            return float(len(beats) - 1) + (t_sec - beats[-1]) / ibil
        # Binary search
        lo, hi = 0, len(beats) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if beats[mid] <= t_sec:
                lo = mid
            else:
                hi = mid
        span = max(beats[hi] - beats[lo], 1e-6)
        return float(lo) + (t_sec - beats[lo]) / span

    def beat_to_sec(self, beat_pos: float) -> float:
        """Inverse of sec_to_beat."""
        beats = self.beats_sec
        if not beats:
            return beat_pos * (60.0 / max(self.tempo_bpm_median, 1e-3))
        if len(beats) == 1:
            return beats[0] + beat_pos * (60.0 / max(self.tempo_bpm_median, 1e-3))
        if beat_pos <= 0.0:
            return beats[0] + beat_pos * max(beats[1] - beats[0], 1e-3)
        if beat_pos >= len(beats) - 1:
            return beats[-1] + (beat_pos - (len(beats) - 1)) * max(beats[-1] - beats[-2], 1e-3)
        idx = int(beat_pos)
        frac = beat_pos - idx
        return beats[idx] + frac * (beats[idx + 1] - beats[idx])

    def shift_time(self, delta_sec: float) -> "BeatGrid":
        """Return a copy of this BeatGrid with wall-clock timestamps shifted by `delta_sec`."""
        d = float(delta_sec)
        if not math.isfinite(d):
            raise ValueError(f"delta_sec must be finite, got {delta_sec!r}")
        if d == 0.0:
            return BeatGrid(
                beats_sec=list(self.beats_sec),
                downbeats_sec=list(self.downbeats_sec),
                downbeat_indices=list(self.downbeat_indices),
                time_signature=self.time_signature,
                pickup_beats=self.pickup_beats,
                tempo_bpm_median=self.tempo_bpm_median,
                debug=dict(self.debug),
            )
        shifted_beats = [float(t + d) for t in self.beats_sec]
        if len(self.downbeat_indices) == len(self.downbeats_sec) and all(
            0 <= i < len(shifted_beats) for i in self.downbeat_indices
        ):
            shifted_dbs = [shifted_beats[i] for i in self.downbeat_indices]
        else:
            shifted_dbs = [float(t + d) for t in self.downbeats_sec]
        return BeatGrid(
            beats_sec=shifted_beats,
            downbeats_sec=shifted_dbs,
            downbeat_indices=list(self.downbeat_indices),
            time_signature=self.time_signature,
            pickup_beats=self.pickup_beats,
            tempo_bpm_median=self.tempo_bpm_median,
            debug=dict(self.debug),
        )


@dataclass
class QuantizedNote:
    """A note placed on the symbolic score grid with staff, voice, and pitch spelling."""

    note_id: str
    pitch: int
    onset_sec: float
    offset_sec: float
    velocity: int

    # Metrical coordinates in beats (where 1 beat = beat_grid unit) and quarter notes
    onset_beat: float
    duration_beat: float
    onset_quarter: float
    duration_quarter: float

    # Measure & beat placement (measure 0 may be pickup; measure 1 is first full bar)
    measure: int
    beat_in_measure: float  # in [0, beats_per_bar)
    subdivision: int  # Grid divisor used for this beat (e.g. 1, 2, 3, 4, 6, 8)

    # Engraving assignments
    staff: int = 1  # 1 = treble (RH), 2 = bass (LH)
    voice: int = 1  # 1 or 2 within staff
    step: str = "C"
    alter: int = 0
    octave: int = 4
    under_pedal: bool = False
    is_grace: bool = False


@dataclass(frozen=True)
class PedalLine:
    """Simplified, quantized sustain pedal line for MusicXML export."""

    onset_beat: float
    offset_beat: float
    onset_quarter: float
    offset_quarter: float


@dataclass
class ScoreResult:
    """Complete output of the symbolic scoring pipeline for one piece."""

    beat_grid: BeatGrid
    key_fifths: int  # -7..+7
    key_mode: str  # 'major' or 'minor'
    notes: List[QuantizedNote]
    pedal_lines: List[PedalLine]
    title: str = ""
    composer: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)
    note_ottava_probs: Optional[Dict[str, Tuple[float, float, float]]] = None

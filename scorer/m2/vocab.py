"""Shared vocabularies, IBI bin tables, and metrical mappings for Milestone 2 models."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..types import TimeSignature

# ---------------------------------------------------------------------------
# Model 1: 50 Hz Symbolic Frame Tracker Constants
# ---------------------------------------------------------------------------
FRAME_RATE_HZ: float = 50.0
FRAME_HOP_SEC: float = 1.0 / FRAME_RATE_HZ  # 0.02 s
M1_WINDOW_FRAMES: int = 1536  # 30.72 s
M1_HOP_FRAMES: int = 768  # 15.36 s (50% overlap)
M1_STRIDE: int = 4  # 50 Hz -> 12.5 Hz (384 tokens)
M1_TOKENS: int = M1_WINDOW_FRAMES // M1_STRIDE  # 384
M1_INPUT_DIM: int = 208  # 88 onset_vel + 88 active + 16 scalar + 16 pre-grid IOI/bass/chroma/density channels
M1_GLOBAL_STRIDE: int = 32  # 32 frames @ 50 Hz = 0.64 s per coarse global token (~1.56 Hz)
M1_GLOBAL_TOKENS: int = 192  # 192 * 0.64 s = 122.88 s centered global phrase context
M1_GLOBAL_DIM: int = 48  # 12 onset chroma + 12 active chroma + 4 reg + 4 ped/vel/span + 16 rhythm features

# 3-way frame event classes: guarantees downbeat subset of beat
EVENT_NO_EVENT: int = 0
EVENT_OTHER_BEAT: int = 1
EVENT_DOWNBEAT: int = 2
NUM_EVENT_CLASSES: int = 3

# 49 log-spaced incoming-IBI bins: 0.625 * 2^(k / 12) sec, k in -24..+24 (~24..384 BPM)
NUM_IBI_BINS: int = 49
IBI_BASE_SEC: float = 0.625
IBI_BINS_PER_OCTAVE: int = 12
IBI_BIN_CENTERS_SEC: np.ndarray = np.array(
    [IBI_BASE_SEC * (2.0 ** ((k - 24) / IBI_BINS_PER_OCTAVE)) for k in range(NUM_IBI_BINS)],
    dtype=np.float32,
)
IBI_BIN_LOG2: np.ndarray = np.log2(IBI_BIN_CENTERS_SEC).astype(np.float32)


def ibi_sec_to_bin(ibi_sec: float) -> int:
    """Map an inter-beat interval in seconds to its nearest bin in [0, 48]."""
    val = max(float(IBI_BIN_CENTERS_SEC[0]), min(float(IBI_BIN_CENTERS_SEC[-1]), float(ibi_sec)))
    idx = int(round(24.0 + IBI_BINS_PER_OCTAVE * math.log2(val / IBI_BASE_SEC)))
    return max(0, min(NUM_IBI_BINS - 1, idx))


def ibi_sec_to_soft_target(ibi_sec: float, sigma_bins: float = 0.6) -> np.ndarray:
    """Return a lightly smoothed 49-bin probability target centered on `ibi_sec`."""
    pos = 24.0 + IBI_BINS_PER_OCTAVE * math.log2(max(1e-4, float(ibi_sec)) / IBI_BASE_SEC)
    pos = max(0.0, min(float(NUM_IBI_BINS - 1), pos))
    ks = np.arange(NUM_IBI_BINS, dtype=np.float32)
    logits = -0.5 * ((ks - pos) / sigma_bins) ** 2
    logits -= logits.max()
    probs = np.exp(logits)
    return (probs / probs.sum()).astype(np.float32)


# 10 observable pulse groupings (beats per bar + simple vs compound subdivision)
PULSE_GROUPING_NAMES: Tuple[str, ...] = (
    "2-sim",   # 0: 2/4, 2/2, 2/8
    "3-sim",   # 1: 3/4, 3/2, 3/8 (when 3 beats/bar)
    "4-sim",   # 2: 4/4, 4/2, 4/8
    "2-cmp",   # 3: 6/8, 6/4, 6/16 (2 dotted beats/bar)
    "3-cmp",   # 4: 9/8, 9/4, 9/16 (3 dotted beats/bar)
    "4-cmp",   # 5: 12/8, 12/16, 12/4 (4 dotted beats/bar)
    "1-sim",   # 6: 1/2, 1/4, 3/8 (when 1 dotted beat/bar)
    "5-sim",   # 7: 5/4, 5/8
    "8-cmp",   # 8: 24/16, 24/8 (8 dotted beats/bar)
    "other",   # 9: fallback
)
NUM_PULSE_GROUPINGS: int = len(PULSE_GROUPING_NAMES)
PULSE_GROUPING_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(PULSE_GROUPING_NAMES)}
PULSE_GROUPING_BEATS_PER_BAR: Tuple[int, ...] = (2, 3, 4, 2, 3, 4, 1, 5, 8, 4)
PULSE_GROUPING_IS_COMPOUND: Tuple[bool, ...] = (False, False, False, True, True, True, False, False, True, False)


# 15 written time-signature classes
WRITTEN_TS_NAMES: Tuple[str, ...] = (
    "4/4",    # 0
    "3/4",    # 1
    "2/4",    # 2
    "6/8",    # 3
    "2/2",    # 4
    "12/8",   # 5
    "3/8",    # 6
    "9/8",    # 7
    "12/16",  # 8
    "3/2",    # 9
    "6/4",    # 10
    "5/4",    # 11
    "5/8",    # 12
    "24/16",  # 13
    "other",  # 14
)
NUM_WRITTEN_TS: int = len(WRITTEN_TS_NAMES)
WRITTEN_TS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(WRITTEN_TS_NAMES)}

# Mapping from written TS -> compatible pulse groupings (primary first)
WRITTEN_TS_DEFAULT_GROUPING: Dict[str, str] = {
    "4/4": "4-sim",
    "3/4": "3-sim",
    "2/4": "2-sim",
    "6/8": "2-cmp",
    "2/2": "2-sim",
    "12/8": "4-cmp",
    "3/8": "3-sim",
    "9/8": "3-cmp",
    "12/16": "4-cmp",
    "3/2": "3-sim",
    "6/4": "2-cmp",
    "5/4": "5-sim",
    "5/8": "5-sim",
    "24/16": "8-cmp",
    "other": "other",
}


def ts_to_pulse_grouping_id(ts: TimeSignature, annotated_bpb: Optional[int] = None) -> int:
    """Map a `(TimeSignature, optional annotated_beats_per_bar)` to one of the 10 pulse groupings."""
    bpb = int(annotated_bpb) if (annotated_bpb is not None and annotated_bpb > 0) else ts.beats_per_bar
    is_cmp = ts.is_compound or (ts.numerator in (6, 9, 12, 24) and ts.numerator == 3 * bpb)
    if is_cmp:
        key = {2: "2-cmp", 3: "3-cmp", 4: "4-cmp", 8: "8-cmp"}.get(bpb, "other")
    else:
        key = {1: "1-sim", 2: "2-sim", 3: "3-sim", 4: "4-sim", 5: "5-sim"}.get(bpb, "other")
    return PULSE_GROUPING_TO_ID[key]


def ts_to_written_id(ts: TimeSignature) -> int:
    return WRITTEN_TS_TO_ID.get(ts.label, WRITTEN_TS_TO_ID["other"])


def compatible_written_ts_ids(pulse_grouping_id: int) -> Tuple[int, ...]:
    """Return written TS IDs compatible with a decoded pulse grouping."""
    name = PULSE_GROUPING_NAMES[pulse_grouping_id]
    mapping = {
        "2-sim": ("2/4", "2/2"),
        "3-sim": ("3/4", "3/8", "3/2"),
        "4-sim": ("4/4",),
        "2-cmp": ("6/8", "6/4"),
        "3-cmp": ("9/8",),
        "4-cmp": ("12/8", "12/16"),
        "1-sim": ("3/8", "2/4"),
        "5-sim": ("5/4", "5/8"),
        "8-cmp": ("24/16",),
        "other": ("4/4", "other"),
    }
    return tuple(WRITTEN_TS_TO_ID[s] for s in mapping.get(name, ("4/4",)))


def written_ts_quarters_per_beat(ts_id: int, pulse_grouping_id: Optional[int] = None) -> float:
    """Return exact quarter notes per metrical beat for a written TS + pulse grouping."""
    label = WRITTEN_TS_NAMES[ts_id]
    if label == "other":
        return 1.5 if (pulse_grouping_id is not None and PULSE_GROUPING_IS_COMPOUND[pulse_grouping_id]) else 1.0
    ts = TimeSignature.parse(label)
    if pulse_grouping_id is not None and pulse_grouping_id < NUM_PULSE_GROUPINGS:
        bpb = PULSE_GROUPING_BEATS_PER_BAR[pulse_grouping_id]
        if bpb > 0:
            return ts.quarters_per_bar / float(bpb)
    return ts.quarters_per_beat


# ---------------------------------------------------------------------------
# Model 2: Beat-Conditioned Note Refiner Constants
# ---------------------------------------------------------------------------
M2_WINDOW_NOTES: int = 512
M2_STRIDE_NOTES: int = 384
M2_OVERLAP_NOTES: int = 128
M2_VOICE_LOOKBACK: int = 32
M2_VOICE_LOGITS: int = M2_VOICE_LOOKBACK + 2  # 32 lookback + {new_voice, chord_mate}

# Signed rational onset offsets (in beats around nearest grid beat)
# Covers binary eighths/16ths/32nds, ternary triplets/sextuplets, ±1 beat shift, and grace/fallback
ONSET_OFFSET_BEATS: Tuple[float, ...] = (
    -1.0,
    -0.875, -5.0 / 6.0, -0.75, -2.0 / 3.0, -0.625, -0.5,
    -0.375, -1.0 / 3.0, -0.25, -1.0 / 6.0, -0.125,
    0.0,
    0.125, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.375,
    0.5, 0.625, 2.0 / 3.0, 0.75, 5.0 / 6.0, 0.875,
    1.0,
)
ONSET_CLASS_GRACE: int = len(ONSET_OFFSET_BEATS)      # 25
ONSET_CLASS_FALLBACK: int = len(ONSET_OFFSET_BEATS) + 1  # 26
NUM_ONSET_CLASSES: int = len(ONSET_OFFSET_BEATS) + 2     # 27
ONSET_OFFSET_ARR: np.ndarray = np.asarray(ONSET_OFFSET_BEATS, dtype=np.float64)


def nearest_onset_class(delta_beat: float, is_grace: bool = False) -> int:
    if is_grace:
        return ONSET_CLASS_GRACE
    if abs(delta_beat) > 1.15:
        return ONSET_CLASS_FALLBACK
    return int(np.argmin(np.abs(ONSET_OFFSET_ARR - delta_beat)))


# Written duration vocabulary in quarter notes (24 classes covering 1/12..6.0 quarters)
DURATION_QUARTERS_VOCAB: Tuple[float, ...] = (
    1.0 / 12.0,  # 0: triplet 32nd
    0.125,       # 1: 32nd
    1.0 / 6.0,   # 2: triplet 16th
    0.25,        # 3: 16th
    1.0 / 3.0,   # 4: triplet 8th
    0.375,       # 5: dotted 16th
    0.5,         # 6: eighth
    2.0 / 3.0,   # 7: triplet quarter
    0.75,        # 8: dotted eighth
    1.0,         # 9: quarter
    1.25,        # 10: quarter + 16th
    4.0 / 3.0,   # 11: triplet half
    1.5,         # 12: dotted quarter
    1.75,        # 13: double-dotted quarter
    2.0,         # 14: half
    2.5,         # 15: half + eighth
    3.0,         # 16: dotted half
    3.5,         # 17: double-dotted half
    4.0,         # 18: whole
    4.5,         # 19: whole + eighth
    5.0,         # 20: whole + quarter
    6.0,         # 21: dotted whole
    8.0,         # 22: breve / 2 bars
    0.0,         # 23: grace / zero-dur
)
NUM_DURATION_CLASSES: int = len(DURATION_QUARTERS_VOCAB)
DURATION_LOG2_ARR: np.ndarray = np.log2(np.asarray(DURATION_QUARTERS_VOCAB[:-1], dtype=np.float64))


def nearest_duration_class(dur_quarter: float) -> int:
    if dur_quarter <= 0.02:
        return NUM_DURATION_CLASSES - 1
    log_q = math.log2(max(0.05, float(dur_quarter)))
    return int(np.argmin(np.abs(DURATION_LOG2_ARR - log_q)))

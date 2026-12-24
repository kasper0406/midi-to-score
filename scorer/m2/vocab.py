"""Shared vocabularies, IBI bin tables, and metrical mappings for Midi-to-Score v0.1.0."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..types import TimeSignature

# ---------------------------------------------------------------------------
# Model 1: 50 Hz / 25 Hz Two-Scale Symbolic Beat Tracker Constants
# ---------------------------------------------------------------------------
FRAME_RATE_HZ: float = 50.0
FRAME_HOP_SEC: float = 1.0 / FRAME_RATE_HZ  # 0.02 s
M1_WINDOW_FRAMES: int = 1536  # 30.72 s
M1_HOP_FRAMES: int = 768  # 15.36 s (50% overlap)
M1_STRIDE: int = 2  # 50 Hz -> 25 Hz (768 tokens, 40 ms resolution preserves 16th/32nd ratios)
M1_TOKENS: int = M1_WINDOW_FRAMES // M1_STRIDE  # 768
# 208 base (88 onset + 88 active + 16 scalar + 16 rhythm)
# + 49 multi-lag onset-strength comb periodicity bins (matching IBI_BIN_CENTERS_SEC)
# + 6 harmonic/sub-harmonic autocorrelation ratios (2x, 3x, 4x, 1/2x, 1/3x, 2/3x)
# + 6 register-separated (bass/mid/treble) IOI & binary-vs-ternary salience channels
# + 3 tempo-adaptive chroma self-similarity lags (1x, 2x, 4x local IOI)
M1_INPUT_DIM: int = 272
M1_CLUSTER_PERIODICITY_LAGS: int = 12  # lags 1..12 distinct onset clusters (rubato-invariant)
M1_INPUT_DIM_V7: int = M1_INPUT_DIM + M1_CLUSTER_PERIODICITY_LAGS  # 284
M1_SLOW_COMB_LAGS: int = 6  # slow comb lags for extended IBI bins 49..54
M1_INPUT_DIM_V13: int = M1_INPUT_DIM_V7 + M1_SLOW_COMB_LAGS  # 290
M1_GLOBAL_STRIDE: int = 32  # 32 frames @ 50 Hz = 0.64 s per coarse global token (~1.56 Hz)
M1_GLOBAL_TOKENS: int = 192  # 192 * 0.64 s = 122.88 s centered global phrase context
M1_GLOBAL_DIM: int = 64  # max+mean pooled global phrase summary (preserves impulse events)
M1_GLOBAL_DIM_V13: int = M1_GLOBAL_DIM + M1_SLOW_COMB_LAGS  # 70
M1_EVENT_DIM: int = 48
M1_EVENT_TOKENS_V13: int = 512
M1_EVENT_TOKENS_LONG_BASE: int = 1024
M1_CLUSTER_GAP_SEC: float = 0.030
M1_MAX_CLUSTER_SPAN_SEC: float = 0.075
SLOW_COMB_LAGS_50HZ: Tuple[int, ...] = (132, 140, 149, 157, 167, 177)
SLOW_COMB_WIN_HALF: int = 200
M1_LONG_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("XS", 3072, 1024),
    ("S", 6144, 1536),
    ("M", 12288, 3072),
    ("L", 20480, 4096),
)

# Beat-Synchronous Global Metre, Phase & Written-Scale Transformer constants
BM_MAX_BEATS: int = 1024  # Static Core ML length (~8-15 min piece in one pass)
BM_FEATURE_DIM: int = 48  # v3 default: per-beat IBI, chroma self-sim (lags 1..8), bass/density/pedal + M1 summaries
BM_FEATURE_DIM_V4: int = 96  # v4 expanded: + accompaniment/rhythm lags (1..16), V->I, pickups, IOI entropy x IBI, M1 subbeat/IBI
BM_FEATURE_DIM_V7: int = 128  # v7 transition-aware: + 18-class M1 WTS, M1 ts_change peak/prominence/flag, M1 & symbolic L/R contrasts, opening ramp
BM_FEATURE_DIM_RICH_138: int = 138  # v1.0.0 rich beat-relative (116 sym + 22 M1)

# 3-way frame event classes: guarantees downbeat subset of beat
EVENT_NO_EVENT: int = 0
EVENT_OTHER_BEAT: int = 1
EVENT_DOWNBEAT: int = 2
NUM_EVENT_CLASSES: int = 3

# 49 log-spaced incoming-IBI bins: 0.625 * 2^(k / 12) sec, k in -24..+24 (~24..384 BPM)
NUM_IBI_BINS: int = 49
NUM_IBI_BINS_55: int = 55
IBI_BASE_SEC: float = 0.625
IBI_BINS_PER_OCTAVE: int = 12
IBI_BIN_CENTERS_SEC: np.ndarray = np.array(
    [IBI_BASE_SEC * (2.0 ** ((k - 24) / IBI_BINS_PER_OCTAVE)) for k in range(NUM_IBI_BINS)],
    dtype=np.float32,
)
IBI_BIN_CENTERS_55_SEC: np.ndarray = np.array(
    [IBI_BASE_SEC * (2.0 ** ((k - 24) / IBI_BINS_PER_OCTAVE)) for k in range(NUM_IBI_BINS_55)],
    dtype=np.float64,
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


# 18 written time-signature classes (includes 4/8, 4/2, 6/16)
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
    "4/8",    # 14
    "4/2",    # 15
    "6/16",   # 16
    "other",  # 17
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
    "4/8": "4-sim",
    "4/2": "4-sim",
    "6/16": "2-cmp",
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
        "4-sim": ("4/4", "4/8", "4/2"),
        "2-cmp": ("6/8", "6/4", "6/16"),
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
# Model 2: Two-Pass Beat-Conditioned Note Refiner Constants
# ---------------------------------------------------------------------------
M2_WINDOW_NOTES: int = 512
M2_STRIDE_NOTES: int = 384
M2_OVERLAP_NOTES: int = 128
M2_VOICE_LOOKBACK: int = 32
M2_VOICE_LOGITS: int = M2_VOICE_LOOKBACK + 2  # 32 lookback + {new_voice, chord_mate}
M2_PASS1_DIM: int = 64
M2_PASS2_EXTRA_DIM: int = 20  # per-staff + Pass-1-conditioned note features
M2_PASS2_DIM: int = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM  # 84
M2_PASS2_EXTRA_DIM_V3: int = 33  # base 20 + 13 v3 rhythmic/pedal/kinematic features
M2_PASS2_DIM_V3: int = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V3  # 97
M2_PASS2_EXTRA_DIM_V4: int = 38  # v3 33 + 5 effective pedal-sounding & continuation ratio features
M2_PASS2_DIM_V4: int = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V4  # 102
M2_PASS2_EXTRA_DIM_V5: int = 43  # v4 38 + 5 Pass-1 uncertainty channels
M2_PASS2_DIM_V5: int = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V5  # 107
M2_PASS1_UNC_DIM: int = 5
M2_PASS2_EXTRA_DIM_PROD: int = M2_PASS2_EXTRA_DIM_V4
M2_PASS2_DIM_PROD: int = M2_PASS2_DIM_V4

# Ottava annotation classes (non-transposing grand staff):
#   0 = loco (ottava_shift = 0)
#   1 = 8va (ottava_shift = +1, written = sounding - 12, MusicXML type="down" size="8")
#   2 = 8vb (ottava_shift = -1, written = sounding + 12, MusicXML type="up" size="8")
OTTAVA_LOCO: int = 0
OTTAVA_8VA: int = 1
OTTAVA_8VB: int = 2
NUM_OTTAVA_CLASSES: int = 3
OTTAVA_CLASS_TO_SHIFT: Tuple[int, ...] = (0, 1, -1)


def ottava_shift_to_class(ottava_shift: int) -> int:
    """Map integer ottava shift `{0, +1, -1}` to `{OTTAVA_LOCO, OTTAVA_8VA, OTTAVA_8VB}`."""
    shift = int(ottava_shift)
    if shift > 0:
        return OTTAVA_8VA
    if shift < 0:
        return OTTAVA_8VB
    return OTTAVA_LOCO

# Neural pitch spelling: predict diatonic step (C=0..B=6); accidental is uniquely determined by MIDI pitch
DIATONIC_STEPS: Tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
STEP_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(DIATONIC_STEPS)}
STEP_NATURAL_PC: Tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
NUM_SPELLING_STEPS: int = 7


def spelling_step_to_alter_octave(midi_pitch: int, step_id: int) -> Tuple[str, int, int]:
    """Convert `(midi_pitch, diatonic step_id in 0..6)` to exact `(step, alter, octave)`."""
    step_id = int(step_id) % 7
    step = DIATONIC_STEPS[step_id]
    nat_pc = STEP_NATURAL_PC[step_id]
    pc = int(midi_pitch) % 12
    # Minimal signed semitone difference in [-5, +6]; valid piano spellings use alter in [-2, +2]
    diff = (pc - nat_pc + 6) % 12 - 6
    octave = (int(midi_pitch) - diff - nat_pc) // 12 - 1
    return step, int(diff), int(octave)


# Signed rational onset offsets (in beats around nearest grid beat)
# Covers binary eighths/16ths/32nds, ternary triplets/sextuplets/16th-triplets (±1/12), ±1 beat shift, grace/fallback
ONSET_OFFSET_BEATS: Tuple[float, ...] = (
    -1.0,
    -0.875, -5.0 / 6.0, -0.75, -2.0 / 3.0, -0.625, -0.5,
    -0.375, -1.0 / 3.0, -0.25, -1.0 / 6.0, -0.125, -1.0 / 12.0,
    0.0,
    1.0 / 12.0, 0.125, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.375,
    0.5, 0.625, 2.0 / 3.0, 0.75, 5.0 / 6.0, 0.875,
    1.0,
)
ONSET_CLASS_GRACE: int = len(ONSET_OFFSET_BEATS)      # 27
ONSET_CLASS_FALLBACK: int = len(ONSET_OFFSET_BEATS) + 1  # 28
NUM_ONSET_CLASSES: int = len(ONSET_OFFSET_BEATS) + 2     # 29
ONSET_OFFSET_ARR: np.ndarray = np.asarray(ONSET_OFFSET_BEATS, dtype=np.float64)


def nearest_onset_class(delta_beat: float, is_grace: bool = False) -> int:
    if is_grace:
        return ONSET_CLASS_GRACE
    if abs(delta_beat) > 1.15:
        return ONSET_CLASS_FALLBACK
    return int(np.argmin(np.abs(ONSET_OFFSET_ARR - delta_beat)))


# Written duration vocabulary in quarter notes (25 classes covering 64th..breve + grace)
DURATION_QUARTERS_VOCAB: Tuple[float, ...] = (
    0.0625,      # 0: 64th
    1.0 / 12.0,  # 1: triplet 32nd
    0.125,       # 2: 32nd
    1.0 / 6.0,   # 3: triplet 16th
    0.25,        # 4: 16th
    1.0 / 3.0,   # 5: triplet 8th
    0.375,       # 6: dotted 16th
    0.5,         # 7: eighth
    2.0 / 3.0,   # 8: triplet quarter
    0.75,        # 9: dotted eighth
    1.0,         # 10: quarter
    1.25,        # 11: quarter + 16th
    4.0 / 3.0,   # 12: triplet half
    1.5,         # 13: dotted quarter
    1.75,        # 14: double-dotted quarter
    2.0,         # 15: half
    2.5,         # 16: half + eighth
    3.0,         # 17: dotted half
    3.5,         # 18: double-dotted half
    4.0,         # 19: whole
    4.5,         # 20: whole + eighth
    5.0,         # 21: whole + quarter
    6.0,         # 22: dotted whole
    8.0,         # 23: breve / 2 bars
    0.0,         # 24: grace / zero-dur
)
NUM_DURATION_CLASSES: int = len(DURATION_QUARTERS_VOCAB)
DURATION_LOG2_ARR: np.ndarray = np.log2(np.asarray(DURATION_QUARTERS_VOCAB[:-1], dtype=np.float64))
DOTTED_BINARY_DURATION_CLASSES: Tuple[int, ...] = (6, 9, 13, 14, 17, 18, 22)


def nearest_duration_class(dur_quarter: float) -> int:
    if dur_quarter <= 0.02:
        return NUM_DURATION_CLASSES - 1
    log_q = math.log2(max(0.04, float(dur_quarter)))
    return int(np.argmin(np.abs(DURATION_LOG2_ARR - log_q)))

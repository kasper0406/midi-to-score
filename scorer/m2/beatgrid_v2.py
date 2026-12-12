"""BeatGrid v2: authoritative bar boundaries, multi-metre segments, and M3 override anchors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import _native
from ..types import BeatGrid, TimeSignature
from .vocab import (
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    PULSE_GROUPING_NAMES,
    WRITTEN_TS_NAMES,
)


_TRACKED_GRID_FIELDS = frozenset(
    ("beats_sec", "downbeat_indices", "metre_segments", "beat_confidences", "locks")
)


class _TrackedList(list):
    """`list` subclass that increments `_ver` on any in-place mutation for O(1) cache checks."""

    __slots__ = ("_ver",)

    def __init__(self, iterable=()) -> None:
        super().__init__(iterable)
        self._ver: int = 0

    def __setitem__(self, index, value) -> None:
        super().__setitem__(index, value)
        self._ver += 1

    def __delitem__(self, index) -> None:
        super().__delitem__(index)
        self._ver += 1

    def append(self, value) -> None:
        super().append(value)
        self._ver += 1

    def extend(self, values) -> None:
        super().extend(values)
        self._ver += 1

    def insert(self, index, value) -> None:
        super().insert(index, value)
        self._ver += 1

    def pop(self, index: int = -1):
        val = super().pop(index)
        self._ver += 1
        return val

    def remove(self, value) -> None:
        super().remove(value)
        self._ver += 1

    def clear(self) -> None:
        super().clear()
        self._ver += 1

    def sort(self, *, key=None, reverse: bool = False) -> None:
        super().sort(key=key, reverse=reverse)
        self._ver += 1

    def reverse(self) -> None:
        super().reverse()
        self._ver += 1

    def __iadd__(self, other):
        res = super().__iadd__(other)
        self._ver += 1
        return res

    def __imul__(self, value):
        res = super().__imul__(value)
        self._ver += 1
        return res

    def copy(self) -> list:
        return list(self)

    def __reduce__(self):
        return (list, (list(self),))


def _as_flat_f64(values: Sequence[float] | np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    arr = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(arr).reshape(-1), arr.shape


@dataclass(frozen=True)
class MetreSegment:
    """Contiguous range of bars `[start_bar, end_bar)` sharing one pulse grouping & written TS."""

    start_bar: int  # index into downbeat_indices (0 = first full bar, -1 if pickup precedes bar 0)
    end_bar: int  # exclusive bar index
    pulse_grouping_id: int
    written_ts_id: int
    quarters_per_beat: float
    runner_up_ts_id: Optional[int] = None
    ts_margin: float = 0.0

    @property
    def beats_per_bar(self) -> int:
        return PULSE_GROUPING_BEATS_PER_BAR[self.pulse_grouping_id]

    @property
    def is_compound(self) -> bool:
        return PULSE_GROUPING_IS_COMPOUND[self.pulse_grouping_id]

    @property
    def pulse_grouping_label(self) -> str:
        return PULSE_GROUPING_NAMES[self.pulse_grouping_id]

    @property
    def time_signature(self) -> TimeSignature:
        label = WRITTEN_TS_NAMES[self.written_ts_id]
        if label == "other":
            return TimeSignature(self.beats_per_bar, 4)
        return TimeSignature.parse(label)


@dataclass(frozen=True)
class UserOverrideLock:
    """Interactive Milestone 3 user edit lock passed into the reconciler."""

    kind: str  # 'downbeat', 'beat', 'grouping', 'tempo_scale', 'written_ts'
    time_sec: float
    end_time_sec: Optional[float] = None
    value: Optional[object] = None  # grouping_id, scale factor (0.5/2.0), written_ts_id, etc.


def shift_user_locks(
    locks: Sequence[UserOverrideLock],
    delta_sec: float,
    *,
    active_horizon_sec: Optional[float] = None,
) -> List[UserOverrideLock]:
    """Shift `UserOverrideLock` timestamps by `delta_sec`, optionally dropping out-of-span locks."""
    rows = _native.shift_user_locks(
        locks,
        float(delta_sec),
        active_horizon_sec=(None if active_horizon_sec is None else float(active_horizon_sec)),
    )
    return [
        UserOverrideLock(kind=kind, time_sec=t0, end_time_sec=t1, value=val)
        for kind, t0, t1, val in rows
    ]


@dataclass
class BeatGridV2:
    """Authoritative multi-metre beat grid supporting pickups, mid-piece metre changes, and M3 edits."""

    beats_sec: List[float]
    downbeat_indices: List[int]  # sorted indices into beats_sec that begin bars
    metre_segments: List[MetreSegment]
    pickup_beats: int = 0
    tempo_bpm_median: float = 120.0
    beat_confidences: List[float] = field(default_factory=list)
    locks: List[UserOverrideLock] = field(default_factory=list)
    debug: Dict[str, float] = field(default_factory=dict)

    def __setattr__(self, name: str, value: object) -> None:
        if name in _TRACKED_GRID_FIELDS and not isinstance(value, _TrackedList):
            value = _TrackedList(value)  # type: ignore[arg-type]
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        self._native_grid: Optional[_native.NativeBeatGrid] = None
        self._native_key: Optional[tuple] = None
        self._ensure_native()

    def _ensure_tracked(self) -> Tuple[_TrackedList, _TrackedList, _TrackedList, _TrackedList, _TrackedList]:
        beats = self.beats_sec
        dbs = self.downbeat_indices
        segs = self.metre_segments
        confs = self.beat_confidences
        locks = self.locks
        if not isinstance(beats, _TrackedList):
            beats = _TrackedList(beats)
            object.__setattr__(self, "beats_sec", beats)
        if not isinstance(dbs, _TrackedList):
            dbs = _TrackedList(dbs)
            object.__setattr__(self, "downbeat_indices", dbs)
        if not isinstance(segs, _TrackedList):
            segs = _TrackedList(segs)
            object.__setattr__(self, "metre_segments", segs)
        if not isinstance(confs, _TrackedList):
            confs = _TrackedList(confs)
            object.__setattr__(self, "beat_confidences", confs)
        if not isinstance(locks, _TrackedList):
            locks = _TrackedList(locks)
            object.__setattr__(self, "locks", locks)
        return beats, dbs, segs, confs, locks

    def _ensure_native(self) -> _native.NativeBeatGrid:
        beats, dbs, segs, confs, locks = self._ensure_tracked()
        sig = (
            id(beats),
            beats._ver,
            id(dbs),
            dbs._ver,
            id(segs),
            segs._ver,
            int(self.pickup_beats),
            float(self.tempo_bpm_median),
            id(confs),
            confs._ver,
            id(locks),
            locks._ver,
        )
        native = getattr(self, "_native_grid", None)
        if native is not None and getattr(self, "_native_key", None) == sig:
            return native
        seg_tups = [
            (
                int(s.start_bar),
                int(s.end_bar),
                int(s.pulse_grouping_id),
                int(s.written_ts_id),
                float(s.quarters_per_beat),
                None if s.runner_up_ts_id is None else int(s.runner_up_ts_id),
                float(s.ts_margin),
            )
            for s in segs
        ]
        native = _native.NativeBeatGrid(
            [float(x) for x in beats],
            [int(i) for i in dbs],
            seg_tups,
            max(0, int(self.pickup_beats)),
            float(self.tempo_bpm_median),
            [float(c) for c in confs],
            list(locks),
        )
        object.__setattr__(self, "pickup_beats", int(native.pickup_beats))
        self._beat_bar = native.beat_bar()
        self._beat_in_bar = native.beat_in_bar()
        self._beat_seg = native.beat_seg()
        self._beat_cum_q = native.beat_cum_q()
        self._native_grid = native
        self._native_key = (
            id(beats),
            beats._ver,
            id(dbs),
            dbs._ver,
            id(segs),
            segs._ver,
            int(self.pickup_beats),
            float(self.tempo_bpm_median),
            id(confs),
            confs._ver,
            id(locks),
            locks._ver,
        )
        return native

    def __getstate__(self) -> Dict[str, object]:
        state = dict(self.__dict__)
        state["_native_grid"] = None
        state["_native_key"] = None
        return state

    def __setstate__(self, state: Dict[str, object]) -> None:
        self.__dict__.update(state)
        self.__dict__.pop("_np_lookup_cache", None)
        self._native_grid = None
        self._native_key = None
        self._ensure_tracked()

    @property
    def downbeats_sec(self) -> List[float]:
        return self._ensure_native().downbeats_sec()

    @property
    def time_signature(self) -> TimeSignature:
        if self.metre_segments:
            return self.metre_segments[0].time_signature
        return TimeSignature(4, 4)

    def segment_at_beat(self, beat_idx: int) -> MetreSegment:
        if not self.metre_segments:
            return MetreSegment(0, 10**6, 2, 0, 1.0)
        if not self._beat_seg:
            return self.metre_segments[0]
        self._ensure_native()
        i = max(0, min(len(self._beat_seg) - 1, int(beat_idx)))
        return self.metre_segments[self._beat_seg[i]]

    def sec_to_beat(self, t_sec: float) -> float:
        return float(self._ensure_native().sec_to_beat(float(t_sec)))

    def secs_to_beats(self, times_sec: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized continuous beat coordinates matching `sec_to_beat`."""
        flat, orig_shape = _as_flat_f64(times_sec)
        return self._ensure_native().secs_to_beats(flat).reshape(orig_shape)

    def beat_to_quarter(self, beat_pos: float) -> float:
        """Continuous cumulative quarter-note coordinate accounting for local `quarters_per_beat`."""
        return float(self._ensure_native().beat_to_quarter(float(beat_pos)))

    def beats_to_quarters(self, beat_positions: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized cumulative quarter-note coordinates matching `beat_to_quarter`."""
        flat, orig_shape = _as_flat_f64(beat_positions)
        return self._ensure_native().beats_to_quarters(flat).reshape(orig_shape)

    def quarter_to_beat(self, quarter_pos: float) -> float:
        """Exact piecewise-linear inverse of `beat_to_quarter` across mixed-metre segments."""
        return float(self._ensure_native().quarter_to_beat(float(quarter_pos)))

    def beat_to_bar_and_beat(self, beat_pos: float) -> Tuple[int, float, MetreSegment]:
        """Return `(measure, beat_in_measure, segment)` for continuous beat coordinate `beat_pos`."""
        m, bib, seg_tup = self._ensure_native().beat_to_bar_and_beat(float(beat_pos))
        return int(m), float(bib), MetreSegment(*seg_tup)

    def beats_to_bars_and_beats(
        self, beat_positions: Sequence[float] | np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized `(measure, beat_in_measure, quarters_per_beat, beats_per_bar)` matching `beat_to_bar_and_beat`."""
        flat, orig_shape = _as_flat_f64(beat_positions)
        meas, bib, qpbs, bpbs = self._ensure_native().beats_to_bars_and_beats(flat)
        return (
            meas.reshape(orig_shape),
            bib.reshape(orig_shape),
            qpbs.reshape(orig_shape),
            bpbs.reshape(orig_shape),
        )

    def beats_to_bar_rem_q(self, beat_positions: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized remaining quarter-notes to current barline."""
        flat, orig_shape = _as_flat_f64(beat_positions)
        return self._ensure_native().beats_to_bar_rem_q(flat).reshape(orig_shape)

    def measure_time_signatures(self) -> List[Tuple[int, int, TimeSignature]]:
        """Return `(start_bar_0based, end_bar_0based_excl, TimeSignature)` per metre segment for MusicXML."""
        return [
            (int(sb), int(eb), TimeSignature(int(num), int(den)))
            for sb, eb, num, den in self._ensure_native().measure_time_signatures()
        ]

    def sec_to_bar_and_beat(self, t_sec: float) -> Tuple[int, float, MetreSegment, float]:
        """Return `(measure, beat_in_measure, segment, local_ibi_sec)` for timestamp `t_sec`."""
        m, bib, seg_tup, ibi = self._ensure_native().sec_to_bar_and_beat(float(t_sec))
        return int(m), float(bib), MetreSegment(*seg_tup), float(ibi)

    def to_legacy_beat_grid(self) -> BeatGrid:
        """Convert to Milestone 1 `BeatGrid` for backward compatibility with existing evaluation & MusicXML."""
        return BeatGrid(
            beats_sec=list(self.beats_sec),
            downbeats_sec=self.downbeats_sec,
            downbeat_indices=list(self.downbeat_indices),
            time_signature=self.time_signature,
            pickup_beats=self.pickup_beats,
            tempo_bpm_median=self.tempo_bpm_median,
            debug=dict(self.debug),
        )

    def rescale_segment_denominator(self, start_bar: int, end_bar: int, new_written_ts_id: int) -> "BeatGridV2":
        """Instant M3 denominator-only edit (e.g., 12/16 -> 12/8 or 2/4 -> 2/2) with zero timestamp change."""
        seg_tups = self._ensure_native().rescale_segment_denominator(
            int(start_bar), int(end_bar), int(new_written_ts_id)
        )
        new_segs = [MetreSegment(*t) for t in seg_tups]
        return BeatGridV2(
            beats_sec=list(self.beats_sec),
            downbeat_indices=list(self.downbeat_indices),
            metre_segments=new_segs,
            pickup_beats=self.pickup_beats,
            tempo_bpm_median=self.tempo_bpm_median,
            beat_confidences=list(self.beat_confidences),
            locks=list(self.locks),
            debug=dict(self.debug),
        )

    def shift_time(self, delta_sec: float) -> "BeatGridV2":
        """Return a copy of this BeatGridV2 with all wall-clock timestamps shifted by `delta_sec`."""
        d = float(delta_sec)
        if not math.isfinite(d):
            raise ValueError(f"delta_sec must be finite, got {delta_sec!r}")
        if d == 0.0:
            return BeatGridV2(
                beats_sec=list(self.beats_sec),
                downbeat_indices=list(self.downbeat_indices),
                metre_segments=list(self.metre_segments),
                pickup_beats=self.pickup_beats,
                tempo_bpm_median=self.tempo_bpm_median,
                beat_confidences=list(self.beat_confidences),
                locks=list(self.locks),
                debug=dict(self.debug),
            )
        return BeatGridV2(
            beats_sec=[float(t + d) for t in self.beats_sec],
            downbeat_indices=list(self.downbeat_indices),
            metre_segments=list(self.metre_segments),
            pickup_beats=self.pickup_beats,
            tempo_bpm_median=self.tempo_bpm_median,
            beat_confidences=list(self.beat_confidences),
            locks=shift_user_locks(self.locks, d),
            debug=dict(self.debug),
        )

"""BeatGrid v2: authoritative bar boundaries, multi-metre segments, and M3 override anchors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import BeatGrid, TimeSignature
from .vocab import (
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_IS_COMPOUND,
    PULSE_GROUPING_NAMES,
    WRITTEN_TS_NAMES,
    written_ts_quarters_per_beat,
)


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
    d = float(delta_sec)
    if not math.isfinite(d):
        raise ValueError(f"delta_sec must be finite, got {delta_sec!r}")
    out: List[UserOverrideLock] = []
    for lk in locks:
        if not math.isfinite(lk.time_sec):
            continue
        if lk.end_time_sec is not None and not math.isfinite(lk.end_time_sec):
            continue
        t0 = float(lk.time_sec + d) if d != 0.0 else float(lk.time_sec)
        t1 = (
            (float(lk.end_time_sec + d) if d != 0.0 else float(lk.end_time_sec))
            if lk.end_time_sec is not None
            else None
        )
        if active_horizon_sec is not None:
            horizon = float(active_horizon_sec)
            if lk.kind in ("downbeat", "beat"):
                if t0 < 0.0 or t0 >= horizon:
                    continue
            else:
                if t1 is not None and t1 <= 0.0:
                    continue
                if t0 >= horizon:
                    continue
                if t1 is not None and t1 <= t0:
                    continue
        out.append(UserOverrideLock(kind=lk.kind, time_sec=t0, end_time_sec=t1, value=lk.value))
    return out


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

    def __post_init__(self) -> None:
        # Precompute per-beat bar index, beat-in-bar, segment index, and continuous cumulative quarter position
        self._np_lookup_cache = None
        n_b = len(self.beats_sec)
        self._beat_bar = [0] * n_b
        self._beat_in_bar = [0] * n_b
        self._beat_seg = [0] * n_b
        self._beat_cum_q = [0.0] * n_b

        if n_b == 0:
            return

        db_set = set(self.downbeat_indices)
        first_db = self.downbeat_indices[0] if self.downbeat_indices else 0
        self.pickup_beats = int(first_db)

        # Assign bar index (measure 0 = pickup if first_db > 0, measure 1..M = full bars)
        bar_idx = 0 if first_db > 0 else 1
        bib = 0
        for i in range(n_b):
            if i in db_set:
                if i == first_db:
                    bar_idx = 1
                else:
                    bar_idx += 1
                bib = 0
            self._beat_bar[i] = bar_idx
            self._beat_in_bar[i] = bib
            bib += 1

        # Map each bar -> metre segment index
        for i in range(n_b):
            b_num = max(0, self._beat_bar[i] - 1)  # 0-based bar index into metre_segments
            seg_i = 0
            for si, seg in enumerate(self.metre_segments):
                if seg.start_bar <= b_num < seg.end_bar:
                    seg_i = si
                    break
            else:
                if self.metre_segments:
                    seg_i = len(self.metre_segments) - 1
            self._beat_seg[i] = seg_i

        # Cumulative quarter-note coordinates across metre changes (guaranteed strictly increasing)
        cum = 0.0
        for i in range(n_b):
            self._beat_cum_q[i] = cum
            seg = self.metre_segments[self._beat_seg[i]] if self.metre_segments else None
            qpb = seg.quarters_per_beat if seg is not None else 1.0
            cum += qpb

    @property
    def downbeats_sec(self) -> List[float]:
        return [self.beats_sec[i] for i in self.downbeat_indices if 0 <= i < len(self.beats_sec)]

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
        i = max(0, min(len(self._beat_seg) - 1, int(beat_idx)))
        return self.metre_segments[self._beat_seg[i]]

    def sec_to_beat(self, t_sec: float) -> float:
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
        lo, hi = 0, len(beats) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if beats[mid] <= t_sec:
                lo = mid
            else:
                hi = mid
        span = max(beats[hi] - beats[lo], 1e-6)
        return float(lo) + (t_sec - beats[lo]) / span

    def secs_to_beats(self, times_sec: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized continuous beat coordinates matching `sec_to_beat`."""
        ts = np.asarray(times_sec, dtype=np.float64)
        if ts.size == 0:
            return ts.copy()
        n = len(self.beats_sec)
        if n == 0:
            return ts * (self.tempo_bpm_median / 60.0)
        _, beats_arr, _, _, _, _ = self._ensure_np_cache()
        if n == 1:
            ibi = 60.0 / max(self.tempo_bpm_median, 1e-3)
            return (ts - beats_arr[0]) / ibi
        b0 = beats_arr[0]
        bl = beats_arr[-1]
        ibi0 = max(float(beats_arr[1] - b0), 1e-3)
        ibil = max(float(bl - beats_arr[-2]), 1e-3)

        out = np.empty_like(ts, dtype=np.float64)
        m_le = ts <= b0
        m_ge = (~m_le) & (ts >= bl)
        m_mid = ~(m_le | m_ge)
        if np.any(m_le):
            out[m_le] = (ts[m_le] - b0) / ibi0
        if np.any(m_ge):
            out[m_ge] = float(n - 1) + (ts[m_ge] - bl) / ibil
        if np.any(m_mid):
            ts_m = ts[m_mid]
            lo = np.clip(np.searchsorted(beats_arr, ts_m, side="right") - 1, 0, n - 2)
            span = np.maximum(beats_arr[lo + 1] - beats_arr[lo], 1e-6)
            out[m_mid] = lo.astype(np.float64) + (ts_m - beats_arr[lo]) / span
        return out

    def _ensure_np_cache(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache = getattr(self, "_np_lookup_cache", None)
        if (
            cache is not None
            and cache[0] == self.beats_sec
            and cache[1] == self.downbeat_indices
            and cache[2] == self.metre_segments
            and cache[3] == self._beat_cum_q
        ):
            return cache[4]
        cum_q_arr = np.asarray(self._beat_cum_q, dtype=np.float64)
        beats_arr = np.asarray(self.beats_sec, dtype=np.float64)
        dbs_arr = np.asarray(self.downbeat_indices, dtype=np.int64)
        beat_seg_arr = np.asarray(self._beat_seg, dtype=np.int64)
        if self.metre_segments:
            seg_qpb = np.array([float(s.quarters_per_beat) for s in self.metre_segments], dtype=np.float64)
            seg_bpb = np.array([max(1, int(s.beats_per_bar)) for s in self.metre_segments], dtype=np.int32)
        else:
            seg_qpb = np.array([1.0], dtype=np.float64)
            seg_bpb = np.array([4], dtype=np.int32)
        packed = (cum_q_arr, beats_arr, dbs_arr, beat_seg_arr, seg_qpb, seg_bpb)
        self._np_lookup_cache = (
            list(self.beats_sec),
            list(self.downbeat_indices),
            list(self.metre_segments),
            list(self._beat_cum_q),
            packed,
        )
        return packed

    def beat_to_quarter(self, beat_pos: float) -> float:
        """Continuous cumulative quarter-note coordinate accounting for local `quarters_per_beat`."""
        n = len(self._beat_cum_q)
        if n == 0:
            return float(beat_pos)
        if beat_pos <= 0.0:
            qpb0 = self.segment_at_beat(0).quarters_per_beat
            return self._beat_cum_q[0] + beat_pos * qpb0
        if beat_pos >= n - 1:
            qpbl = self.segment_at_beat(n - 1).quarters_per_beat
            return self._beat_cum_q[-1] + (beat_pos - (n - 1)) * qpbl
        lo = int(beat_pos)
        frac = beat_pos - lo
        return self._beat_cum_q[lo] + frac * (self._beat_cum_q[lo + 1] - self._beat_cum_q[lo])

    def beats_to_quarters(self, beat_positions: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized cumulative quarter-note coordinates matching `beat_to_quarter`."""
        bp = np.asarray(beat_positions, dtype=np.float64)
        n = len(self._beat_cum_q)
        if n == 0 or bp.size == 0:
            return bp.copy()
        cum_q_arr, _, _, beat_seg_arr, seg_qpb, _ = self._ensure_np_cache()
        qpb0 = float(seg_qpb[beat_seg_arr[0]]) if beat_seg_arr.size > 0 else float(seg_qpb[0])
        qpbl = float(seg_qpb[beat_seg_arr[-1]]) if beat_seg_arr.size > 0 else float(seg_qpb[0])
        out = np.empty_like(bp, dtype=np.float64)
        m_le0 = bp <= 0.0
        m_ge = (~m_le0) & (bp >= (n - 1))
        m_mid = ~(m_le0 | m_ge)
        if np.any(m_le0):
            out[m_le0] = cum_q_arr[0] + bp[m_le0] * qpb0
        if np.any(m_ge):
            out[m_ge] = cum_q_arr[-1] + (bp[m_ge] - (n - 1)) * qpbl
        if np.any(m_mid):
            bp_m = bp[m_mid]
            lo = np.minimum(n - 2, np.maximum(0, bp_m.astype(np.int64)))
            frac = bp_m - lo
            c_lo = cum_q_arr[lo]
            out[m_mid] = c_lo + frac * (cum_q_arr[lo + 1] - c_lo)
        return out

    def quarter_to_beat(self, quarter_pos: float) -> float:
        """Exact piecewise-linear inverse of `beat_to_quarter` across mixed-metre segments."""
        n = len(self._beat_cum_q)
        if n == 0:
            return float(quarter_pos)
        q0 = self._beat_cum_q[0]
        if quarter_pos <= q0:
            qpb0 = max(1e-6, self.segment_at_beat(0).quarters_per_beat)
            return (quarter_pos - q0) / qpb0
        ql = self._beat_cum_q[-1]
        if quarter_pos >= ql:
            qpbl = max(1e-6, self.segment_at_beat(n - 1).quarters_per_beat)
            return float(n - 1) + (quarter_pos - ql) / qpbl
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._beat_cum_q[mid] <= quarter_pos:
                lo = mid
            else:
                hi = mid
        span = max(1e-6, self._beat_cum_q[hi] - self._beat_cum_q[lo])
        return float(lo) + (quarter_pos - self._beat_cum_q[lo]) / span

    def beat_to_bar_and_beat(self, beat_pos: float) -> Tuple[int, float, MetreSegment]:
        """Return `(measure, beat_in_measure, segment)` for continuous beat coordinate `beat_pos`."""
        n = len(self.beats_sec)
        if n == 0 or not self.downbeat_indices:
            seg0 = self.segment_at_beat(0)
            bpb0 = max(1, seg0.beats_per_bar)
            m = 1 + int(math.floor(max(0.0, beat_pos + 1e-5) / bpb0))
            bib = max(0.0, beat_pos - (m - 1) * bpb0)
            return m, bib, seg0

        db0 = self.downbeat_indices[0]
        if db0 > 0 and beat_pos < db0 - 1e-5:
            return 0, max(0.0, float(beat_pos)), self.segment_at_beat(0)

        # Binary search greatest downbeat index <= beat_pos + 1e-5
        lo, hi = 0, len(self.downbeat_indices) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.downbeat_indices[mid] <= beat_pos + 1e-5:
                lo = mid
            else:
                hi = mid - 1

        db_b = self.downbeat_indices[lo]
        seg = self.segment_at_beat(db_b)
        rel = max(0.0, float(beat_pos) - float(db_b))
        measure = lo + 1
        if lo == len(self.downbeat_indices) - 1:
            bpb = max(1, seg.beats_per_bar)
            if rel >= bpb - 1e-5:
                extra_bars = int(math.floor((rel + 1e-5) / bpb))
                measure += extra_bars
                rel = max(0.0, rel - extra_bars * bpb)
                seg = self.segment_at_beat(n - 1)
        return measure, rel, seg

    def beats_to_bars_and_beats(
        self, beat_positions: Sequence[float] | np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized `(measure, beat_in_measure, quarters_per_beat, beats_per_bar)` matching `beat_to_bar_and_beat`."""
        bp = np.asarray(beat_positions, dtype=np.float64)
        if bp.size == 0:
            return (
                np.empty(bp.shape, dtype=np.int32),
                np.empty(bp.shape, dtype=np.float64),
                np.empty(bp.shape, dtype=np.float64),
                np.empty(bp.shape, dtype=np.int32),
            )
        n = len(self.beats_sec)
        _, _, dbs_arr, beat_seg_arr, seg_qpb, seg_bpb = self._ensure_np_cache()
        if n == 0 or dbs_arr.size == 0:
            seg0 = self.segment_at_beat(0)
            bpb0 = max(1, int(seg0.beats_per_bar))
            qpb0 = float(seg0.quarters_per_beat)
            m = (1 + np.floor(np.maximum(0.0, bp + 1e-5) / bpb0)).astype(np.int32)
            bib = np.maximum(0.0, bp - (m - 1) * bpb0)
            return (
                m,
                bib,
                np.full(bp.shape, qpb0, dtype=np.float64),
                np.full(bp.shape, bpb0, dtype=np.int32),
            )

        seg_len = beat_seg_arr.size
        first_seg_idx = int(beat_seg_arr[0]) if seg_len > 0 else 0
        last_seg_idx = int(beat_seg_arr[seg_len - 1]) if seg_len > 0 else 0
        db0 = int(dbs_arr[0])
        m_pu = (bp < (db0 - 1e-5)) if db0 > 0 else np.zeros(bp.shape, dtype=bool)
        meas = np.empty(bp.shape, dtype=np.int32)
        bib = np.empty(bp.shape, dtype=np.float64)
        seg_ids = np.empty(bp.shape, dtype=np.int64)

        if np.any(m_pu):
            meas[m_pu] = 0
            bib[m_pu] = np.maximum(0.0, bp[m_pu])
            seg_ids[m_pu] = first_seg_idx

        m_main = ~m_pu
        if np.any(m_main):
            bp_m = bp[m_main]
            n_dbs = dbs_arr.size
            lo = np.clip(np.searchsorted(dbs_arr, bp_m + 1e-5, side="right") - 1, 0, n_dbs - 1)
            db_b = dbs_arr[lo]
            if seg_len > 0:
                seg_m = beat_seg_arr[np.clip(db_b, 0, seg_len - 1)].copy()
            else:
                seg_m = np.zeros(bp_m.shape, dtype=np.int64)
            rel = np.maximum(0.0, bp_m - db_b.astype(np.float64))
            meas_m = (lo + 1).astype(np.int32)

            m_last = lo == (n_dbs - 1)
            if np.any(m_last):
                bpb_last = seg_bpb[seg_m[m_last]]
                rel_last = rel[m_last]
                m_over = rel_last >= (bpb_last - 1e-5)
                if np.any(m_over):
                    extra = np.floor((rel_last[m_over] + 1e-5) / bpb_last[m_over]).astype(np.int32)
                    idx_last = np.flatnonzero(m_last)[m_over]
                    meas_m[idx_last] += extra
                    rel[idx_last] = np.maximum(0.0, rel_last[m_over] - extra * bpb_last[m_over])
                    seg_m[idx_last] = last_seg_idx

            meas[m_main] = meas_m
            bib[m_main] = rel
            seg_ids[m_main] = seg_m

        return meas, bib, seg_qpb[seg_ids], seg_bpb[seg_ids]

    def beats_to_bar_rem_q(self, beat_positions: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized remaining quarter-notes to current barline."""
        bp = np.asarray(beat_positions, dtype=np.float64)
        meas, bib, qpbs, bpbs = self.beats_to_bars_and_beats(bp)
        db0 = float(self.downbeat_indices[0]) if self.downbeat_indices else 0.0
        if db0 > 0.0:
            rem_b = np.where(meas == 0, np.maximum(0.0, db0 - bp), np.maximum(0.0, bpbs.astype(np.float64) - bib))
        else:
            rem_b = np.maximum(0.0, bpbs.astype(np.float64) - bib)
        return rem_b * np.maximum(0.0625, qpbs)

    def measure_time_signatures(self) -> List[Tuple[int, int, TimeSignature]]:
        """Return `(start_bar_0based, end_bar_0based_excl, TimeSignature)` per metre segment for MusicXML."""
        if not self.metre_segments:
            return [(0, 10**6, self.time_signature)]
        return [(int(seg.start_bar), int(seg.end_bar), seg.time_signature) for seg in self.metre_segments]

    def sec_to_bar_and_beat(self, t_sec: float) -> Tuple[int, float, MetreSegment, float]:
        """Return `(measure, beat_in_measure, segment, local_ibi_sec)` for timestamp `t_sec`."""
        b_pos = self.sec_to_beat(t_sec)
        n = len(self.beats_sec)
        if n == 0:
            return 1, max(0.0, b_pos), self.segment_at_beat(0), 60.0 / max(self.tempo_bpm_median, 1.0)
        b_floor = max(0, min(n - 1, int(math.floor(b_pos))))
        measure, bib, seg = self.beat_to_bar_and_beat(b_pos)
        if b_floor + 1 < n:
            ibi = max(0.1, self.beats_sec[b_floor + 1] - self.beats_sec[b_floor])
        elif b_floor > 0:
            ibi = max(0.1, self.beats_sec[b_floor] - self.beats_sec[b_floor - 1])
        else:
            ibi = 60.0 / max(self.tempo_bpm_median, 1.0)
        return measure, bib, seg, ibi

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
        new_segs: List[MetreSegment] = []
        for seg in self.metre_segments:
            if seg.end_bar <= start_bar or seg.start_bar >= end_bar:
                new_segs.append(seg)
            else:
                if seg.start_bar < start_bar:
                    new_segs.append(
                        MetreSegment(seg.start_bar, start_bar, seg.pulse_grouping_id, seg.written_ts_id, seg.quarters_per_beat, seg.runner_up_ts_id, seg.ts_margin)
                    )
                ov_lo = max(seg.start_bar, start_bar)
                ov_hi = min(seg.end_bar, end_bar)
                new_qpb = written_ts_quarters_per_beat(new_written_ts_id, seg.pulse_grouping_id)
                new_segs.append(
                    MetreSegment(ov_lo, ov_hi, seg.pulse_grouping_id, new_written_ts_id, new_qpb, seg.written_ts_id, 0.0)
                )
                if seg.end_bar > end_bar:
                    new_segs.append(
                        MetreSegment(end_bar, seg.end_bar, seg.pulse_grouping_id, seg.written_ts_id, seg.quarters_per_beat, seg.runner_up_ts_id, seg.ts_margin)
                    )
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

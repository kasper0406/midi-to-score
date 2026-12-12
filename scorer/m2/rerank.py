"""Closed-loop Top-K BeatGridV2 hypothesis reranker using Model 2 score-consistency & parsimony.

Evaluates up to `K` diverse candidate `BeatGridV2` hypotheses (from `reconcile_beats_topk`) on up
to 2 representative 512-note windows (beginning + middle, batched into a single forward pass when
using `make_model2_scorer_fn` for <25 ms latency) and selects the grid maximizing:

    total_score =
        dp_weight * dp_score_norm
      + beat_metre_weight * beat_metre_score
      - onset_nll_weight * mean_onset_nll
      - fallback_weight * fallback_rate
      - extreme_subdiv_weight * extreme_subdiv_rate
      - scale_mismatch_weight * (-log p_scale(1x))

Also provides:
  - `beat_sequence_key(beats_sec)`: collision-free blake2b cache key over the quantized full beat sequence.
  - `compute_beat_metre_candidate_score(grid, bm_preds)`: actual-metre & 1x-octave BeatMetre scorer.
  - `select_best_written_scale_sibling(...)`: zero-DP-cost `K=1` same-beat written-scale selector
    (`2/2` vs `2/4`, `3/8` vs `3/4`, `12/16` vs `12/8`) using a single batched Model 2 Pass-1 call.
"""

from __future__ import annotations

import functools
import hashlib
import math
import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..types import NoteEvent, PedalInterval
from .beatgrid_v2 import BeatGridV2
from .features import encode_note_window_features
from .vocab import (
    DURATION_QUARTERS_VOCAB,
    FRAME_RATE_HZ,
    M1_STRIDE,
    M2_WINDOW_NOTES,
    ONSET_CLASS_FALLBACK,
    ONSET_OFFSET_BEATS,
    PULSE_GROUPING_NAMES,
    WRITTEN_TS_NAMES,
    compatible_written_ts_ids,
    nearest_onset_class,
)

ScaleProbsType = Optional[Union[Sequence[float], np.ndarray, Dict[str, float]]]
Model2ScoreTuple = Tuple[float, float, float, ScaleProbsType]
Model2ScorerFn = Callable[[Sequence[NoteEvent], Sequence[PedalInterval], BeatGridV2], Model2ScoreTuple]

# Onset offset classes corresponding to fine 32nd-note / 16th-triplet clutter (denom >= 8 in beat units)
_EXTREME_ONSET_INDICES: Tuple[int, ...] = tuple(
    idx
    for idx, off in enumerate(ONSET_OFFSET_BEATS)
    if abs(off) > 1e-6
    and abs(off * 4.0 - round(off * 4.0)) > 1e-4
    and abs(off * 3.0 - round(off * 3.0)) > 1e-4
)

# Written duration classes corresponding to 64th / triplet-32nd / 32nd / triplet-16th clutter
_EXTREME_DUR_INDICES: Tuple[int, ...] = tuple(
    idx for idx, q in enumerate(DURATION_QUARTERS_VOCAB) if 0.0 < q < 0.20
)


@dataclass(frozen=True)
class RerankConfig:
    """Calibrated weights and windowing settings for closed-loop Model 2 hypothesis reranking."""

    dp_weight: float = 1.00
    beat_metre_weight: float = 1.00
    onset_nll_weight: float = 0.35
    fallback_weight: float = 2.00
    extreme_subdiv_weight: float = 1.00
    scale_mismatch_weight: float = 1.50
    written_ts_prior_weight: float = 0.35
    max_windows: int = 2
    window_notes: int = M2_WINDOW_NOTES
    normalize_dp_scores: bool = True
    enable_disputed_windowing: bool = True
    disputed_window_min_notes: int = 48
    disputed_window_weight: float = 0.35


@dataclass(frozen=True)
class CandidateRerankDiagnostic:
    """Transparent per-candidate scoring breakdown for validation and debugging."""

    rank: int
    candidate_index: int
    hypothesis_kind: str
    time_signature: str
    pulse_grouping: str
    tempo_bpm_median: float
    num_beats: int
    num_bars: int
    dp_score_norm: float
    beat_metre_score: float
    mean_onset_nll: float
    fallback_rate: float
    extreme_subdiv_rate: float
    scale_probs: Optional[Tuple[float, float, float]]
    scale_mismatch_penalty: float
    parsimony_penalty: float
    total_score: float
    written_ts_prior: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def beat_sequence_key(beats_sec: Sequence[float]) -> bytes:
    """Collision-free cache key hashing the full 0.1 ms-quantized beat timestamp sequence.

    Replaces lossy `(len, first, last)` cache keys so two grids sharing endpoints and beat count
    but differing on any interior beat never collide.
    """
    arr = np.asarray(beats_sec, dtype=np.float64).reshape(-1)
    h = hashlib.blake2b(digest_size=16)
    h.update(int(arr.size).to_bytes(8, "little", signed=False))
    if arr.size > 0:
        q = np.round(arr, 4)
        q = np.where(q == 0.0, 0.0, q)
        h.update(np.ascontiguousarray(q, dtype="<f8").tobytes())
    return h.digest()


def compute_beat_metre_candidate_score(
    grid: BeatGridV2,
    bm_preds: Optional[Dict[str, np.ndarray]],
    *,
    written_ts_weight: float = 0.35,
) -> float:
    """Score a candidate `BeatGridV2`'s ACTUAL grouping, written TS, and 1x-octave fit under BeatMetre.

    Unlike taking `max(grouping_probs)` (which ignores which grouping the candidate actually holds),
    this evaluates the candidate's own per-beat `pulse_grouping_id` and `written_ts_id` alongside
    the BeatMetre 1x-octave posterior (`octave_probs[:, 1]`).
    """
    if bm_preds is None:
        return 0.0
    n_beats = len(grid.beats_sec)
    score = 0.0

    oct_p = bm_preds.get("octave_probs")
    if oct_p is not None and len(oct_p) > 0:
        oct_arr = np.asarray(oct_p, dtype=np.float64)
        if oct_arr.ndim == 2 and oct_arr.shape[1] >= 2:
            p1x = np.clip(oct_arr[:, 1], 1e-4, 1.0)
            score += float(np.mean(np.log(p1x)))

    if n_beats > 0 and grid._beat_seg and grid.metre_segments:
        b_segs = grid._beat_seg[:n_beats]
        segs = grid.metre_segments
        grp_lookup = np.array([int(s.pulse_grouping_id) for s in segs], dtype=np.int64)
        wts_lookup = np.array([int(s.written_ts_id) for s in segs], dtype=np.int64)
        seg_idx_arr = np.asarray(b_segs, dtype=np.int64)
        raw_g_ids = grp_lookup[seg_idx_arr]
        raw_w_ids = wts_lookup[seg_idx_arr]
    elif n_beats > 0:
        raw_g_ids = np.array([int(grid.segment_at_beat(b).pulse_grouping_id) for b in range(n_beats)], dtype=np.int64)
        raw_w_ids = np.array([int(grid.segment_at_beat(b).written_ts_id) for b in range(n_beats)], dtype=np.int64)
    else:
        raw_g_ids = np.empty((0,), dtype=np.int64)
        raw_w_ids = np.empty((0,), dtype=np.int64)

    grp_p = bm_preds.get("grouping_probs")
    if grp_p is not None and len(grp_p) > 0 and n_beats > 0:
        grp_arr = np.asarray(grp_p, dtype=np.float64)
        if grp_arr.ndim == 2 and grp_arr.shape[1] > 0:
            n_eval = min(n_beats, len(grp_arr))
            n_g = grp_arr.shape[1]
            g_ids = np.clip(raw_g_ids[:n_eval], 0, n_g - 1)
            p_actual_g = np.clip(grp_arr[np.arange(n_eval), g_ids], 1e-4, 1.0)
            score += 0.50 * float(np.mean(np.log(p_actual_g)))

    wts_p = bm_preds.get("written_ts_probs")
    if float(written_ts_weight) != 0.0 and wts_p is not None and len(wts_p) > 0 and n_beats > 0:
        wts_arr = np.asarray(wts_p, dtype=np.float64)
        if wts_arr.ndim == 2 and wts_arr.shape[1] > 0:
            n_eval = min(n_beats, len(wts_arr))
            n_w = wts_arr.shape[1]
            w_ids = np.clip(raw_w_ids[:n_eval], 0, n_w - 1)
            p_actual_w = np.clip(wts_arr[np.arange(n_eval), w_ids], 1e-4, 1.0)
            score += float(written_ts_weight) * float(np.mean(np.log(p_actual_w)))

    return float(score)


def _slice_pedals_for_notes(
    ordered_pedals: Sequence[PedalInterval],
    w_notes: Sequence[NoteEvent],
) -> List[PedalInterval]:
    if not ordered_pedals or not w_notes:
        return []
    t_lo = w_notes[0].onset_sec - 2.0
    t_hi = max(x.offset_sec for x in w_notes) + 2.0
    return [p for p in ordered_pedals if p.offset_sec >= t_lo and p.onset_sec <= t_hi]


def select_representative_note_windows(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    window_notes: int = M2_WINDOW_NOTES,
    max_windows: int = 2,
) -> List[Tuple[List[NoteEvent], List[PedalInterval]]]:
    """Select up to `max_windows` representative `window_notes`-note windows (beginning + middle)."""
    if not notes:
        return [([], [])]

    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    ordered_p = sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec)) if pedals else []
    n = len(ordered)
    win = max(1, int(window_notes))

    if n <= win or max_windows <= 1:
        w0 = ordered[:win]
        return [(w0, _slice_pedals_for_notes(ordered_p, w0))]

    starts = [0]
    if max_windows >= 2:
        mid_start = max(win // 2, (n - win) // 2)
        mid_start = min(mid_start, n - win)
        if mid_start > 0:
            starts.append(mid_start)
    if max_windows >= 3 and n > 2 * win:
        tail_start = n - win
        if tail_start > starts[-1]:
            starts.append(tail_start)

    windows: List[Tuple[List[NoteEvent], List[PedalInterval]]] = []
    for s in starts[:max_windows]:
        w_notes = ordered[s : s + win]
        windows.append((w_notes, _slice_pedals_for_notes(ordered_p, w_notes)))
    return windows


def _median_positive_ibi(beats: np.ndarray, tempo_bpm: float) -> float:
    if len(beats) >= 2:
        diffs = np.diff(beats[: min(16, len(beats))])
        pos = diffs[np.isfinite(diffs) & (diffs > 1e-3)]
        if pos.size > 0:
            return float(np.median(pos))
    return 60.0 / max(float(tempo_bpm), 20.0)


def _nearest_distances(src: np.ndarray, dst_sorted: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(dst_sorted, src)
    d = np.full(src.shape, 1e9, dtype=np.float64)
    has_hi = idx < dst_sorted.size
    if np.any(has_hi):
        d[has_hi] = np.minimum(d[has_hi], np.abs(dst_sorted[idx[has_hi]] - src[has_hi]))
    has_lo = idx > 0
    if np.any(has_lo):
        d[has_lo] = np.minimum(d[has_lo], np.abs(dst_sorted[idx[has_lo] - 1] - src[has_lo]))
    return d


def _detect_disputed_time_span(
    candidate_grids: Sequence[BeatGridV2],
) -> Optional[Tuple[float, float, float]]:
    """Detect the earliest localized beat-disagreement span among same-tempo candidate grids."""
    if len(candidate_grids) < 2:
        return None

    eligible: List[BeatGridV2] = [
        g
        for g in candidate_grids
        if not str(g.debug.get("hypothesis_kind", "")).startswith(("octave_", "grouping_", "written_ts_"))
        and len(g.beats_sec) >= 2
    ]
    if len(eligible) < 2:
        return None

    # Anchor on explicitly tagged `primary` when present, otherwise use earliest eligible grid
    # and compare all same-tempo / same-grouping pairs so candidate ordering never masks disputes.
    eligible_sorted = sorted(
        eligible,
        key=lambda g: (
            0 if g.debug.get("hypothesis_kind") == "primary" else (1 if g.debug.get("hypothesis_kind") == "opening_phase_half_shift" else 2)
        ),
    )

    best_span: Optional[Tuple[float, float, float]] = None
    for idx_r, ref_grid in enumerate(eligible_sorted):
        ref_beats = np.sort(np.asarray(ref_grid.beats_sec, dtype=np.float64))
        ref_bpm = max(float(ref_grid.tempo_bpm_median), 1e-3)
        ref_ibi = _median_positive_ibi(ref_beats, ref_bpm)
        ref_seg = (
            max(ref_grid.metre_segments, key=lambda s: max(1, s.end_bar - s.start_bar))
            if ref_grid.metre_segments
            else None
        )
        for cand in eligible_sorted[idx_r + 1 :]:
            h_kind = str(cand.debug.get("hypothesis_kind", ""))
            r_kind = str(ref_grid.debug.get("hypothesis_kind", ""))
            c_beats = np.sort(np.asarray(cand.beats_sec, dtype=np.float64))
            c_bpm = max(float(cand.tempo_bpm_median), 1e-3)
            if abs(math.log2(c_bpm / ref_bpm)) >= 0.11:
                continue
            if (
                "opening_phase_half_shift" not in (h_kind, r_kind)
                and ref_seg is not None
                and cand.metre_segments
            ):
                c_seg = max(cand.metre_segments, key=lambda s: max(1, s.end_bar - s.start_bar))
                if c_seg.pulse_grouping_id != ref_seg.pulse_grouping_id:
                    continue
            c_ibi = _median_positive_ibi(c_beats, c_bpm)
            tol = min(0.06, 0.22 * min(ref_ibi, c_ibi))

            d_ref = _nearest_distances(ref_beats, c_beats)
            d_c = _nearest_distances(c_beats, ref_beats)
            disp_times = np.sort(np.concatenate([ref_beats[d_ref > tol], c_beats[d_c > tol]]))
            if disp_times.size < 2:
                continue

            # Isolate first contiguous disputed cluster (breaks if gap > 4 beats)
            max_gap = 4.0 * max(ref_ibi, c_ibi)
            cl_lo = float(disp_times[0])
            cl_hi = float(disp_times[0])
            for t in disp_times[1:]:
                tf = float(t)
                if tf - cl_hi > max_gap:
                    break
                cl_hi = tf

            span = (
                cl_lo - 0.5 * max(ref_ibi, c_ibi),
                cl_hi + 1.5 * max(ref_ibi, c_ibi),
                ref_ibi,
            )
            if best_span is None or span[0] < best_span[0]:
                best_span = span
    return best_span


def select_disputed_note_windows(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    candidate_grids: Sequence[BeatGridV2],
    *,
    window_notes: int = M2_WINDOW_NOTES,
    max_windows: int = 2,
    min_disputed_notes: int = 48,
    disputed_weight: float = 0.35,
) -> Tuple[List[Tuple[List[NoteEvent], List[PedalInterval]]], Optional[List[float]]]:
    """Select up to `max_windows` windows focusing Window 0 on a localized disputed region when needed.

    Falls back cleanly to `select_representative_note_windows` (with `window_weights=None`) when
    candidates only differ globally (e.g., tempo octaves, written TS) or already fill the leading window.
    """
    rep_windows = select_representative_note_windows(
        notes,
        pedals,
        window_notes=window_notes,
        max_windows=max_windows,
    )
    if not notes or max_windows < 2 or len(candidate_grids) < 2:
        return rep_windows, None

    span = _detect_disputed_time_span(candidate_grids)
    if span is None:
        return rep_windows, None

    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    ordered_p = sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec)) if pedals else []
    n = len(ordered)
    win = max(1, int(window_notes))
    if n < 24:
        return rep_windows, None

    t_lo, t_hi, ref_ibi = span
    onsets = np.asarray([float(ev.onset_sec) for ev in ordered], dtype=np.float64)
    i_lo = int(np.searchsorted(onsets, t_lo, side="left"))
    i_hi = int(np.searchsorted(onsets, t_hi, side="right"))
    if i_lo >= n or i_hi <= i_lo:
        return rep_windows, None

    # Anchor at note 0 when the dispute begins near the piece opening.
    open_anchor_t = float(onsets[min(n - 1, 16)]) + 2.0 * ref_ibi
    if t_lo <= open_anchor_t:
        i_lo = 0

    # Ensure dense fast openings still include >= 5.5s / 96 notes of local context,
    # while genuine sparse openings (~6-18s across ~48 notes) stay tightly focused.
    span_dur = max(0.0, t_hi - max(float(onsets[i_lo]), t_lo))
    base_min_notes = int(min_disputed_notes) if span_dur >= 5.5 else max(int(min_disputed_notes), 96)
    min_ctx = min(n, max(16, min(base_min_notes, n // 2)))
    if i_hi - i_lo < min_ctx:
        if i_lo == 0:
            i_hi = min(n, min_ctx)
        else:
            pad = min_ctx - (i_hi - i_lo)
            add_left = min(i_lo, pad // 2)
            i_lo -= add_left
            i_hi = min(n, i_hi + (pad - add_left))
            if i_hi - i_lo < min_ctx and i_lo > 0:
                i_lo = max(0, i_hi - min_ctx)
    if i_hi - i_lo > win:
        i_hi = i_lo + win

    disp_len = i_hi - i_lo
    lead_len = min(n, win)
    # Only replace representative windowing if the disputed region is genuinely localized or past Window 0.
    if n <= win:
        if disp_len > int(0.75 * n):
            return rep_windows, None
    else:
        if disp_len >= int(0.75 * lead_len) and i_lo <= win // 4:
            return rep_windows, None

    w0_notes = ordered[i_lo:i_hi]
    if n <= win:
        w1_notes = ordered[:win]
    else:
        mid_start = min(n - win, max(win // 2, (n - win) // 2))
        w1_start = mid_start if i_lo < mid_start else 0
        w1_notes = ordered[w1_start : w1_start + win]

    w0 = min(0.95, max(0.05, float(disputed_weight)))
    windows = [
        (w0_notes, _slice_pedals_for_notes(ordered_p, w0_notes)),
        (w1_notes, _slice_pedals_for_notes(ordered_p, w1_notes)),
    ]
    return windows, [w0, 1.0 - w0]


def _parse_scale_probs(scale_probs: ScaleProbsType) -> Optional[Tuple[float, float, float]]:
    """Normalize `[p_0.5x, p_1x, p_2x]` or dict into a clean 3-tuple summing to 1.0."""
    if scale_probs is None:
        return None
    if isinstance(scale_probs, dict):
        p_half = float(scale_probs.get("0.5x", scale_probs.get(0.5, float("nan"))))
        p_one = float(scale_probs.get("1x", scale_probs.get(1.0, float("nan"))))
        p_two = float(scale_probs.get("2x", scale_probs.get(2.0, float("nan"))))
        arr = np.array([p_half, p_one, p_two], dtype=np.float64)
    else:
        arr = np.asarray(scale_probs, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            return None
        arr = arr[:3]
    if not np.all(np.isfinite(arr)):
        return None
    if float(np.sum(np.maximum(arr, 0.0))) <= 0.0:
        return None
    arr = np.clip(arr, 1e-6, 1.0)
    total = float(np.sum(arr))
    arr = arr / total
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _scale_mismatch_penalty(scale_probs: Optional[Tuple[float, float, float]]) -> float:
    """Return `-log(p_1x)` penalty (0.0 when Model 2 is confident grid is at 1x scale or absent)."""
    if scale_probs is None:
        return 0.0
    p_1x = max(1e-6, min(1.0, float(scale_probs[1])))
    return -math.log(p_1x)


def compute_model2_grid_metrics_from_logits(
    onset_logits: np.ndarray,
    valid_mask: np.ndarray,
    snap_onset_classes: np.ndarray,
    *,
    duration_logits: Optional[np.ndarray] = None,
    scale_logits: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, Optional[Tuple[float, float, float]]]:
    """Extract `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` from Model 2 logits.

    Args:
        onset_logits: `[N, C_onset]` logits for one window.
        valid_mask: `[N]` binary float mask (1.0 for real notes, 0.0 for padding).
        snap_onset_classes: `[N]` integer grid-snapped onset classes (`nearest_onset_class(delta_beat)`).
        duration_logits: Optional `[N, C_dur]` written-duration logits.
        scale_logits: Optional `[3]` or `[N, 3]` scale-factor logits (`[0.5x, 1x, 2x]`).
    """
    mask = np.asarray(valid_mask, dtype=np.float64) > 0.5
    n_valid = int(np.sum(mask))
    if n_valid == 0:
        return 0.0, 0.0, 0.0, None

    o_log = np.asarray(onset_logits, dtype=np.float64)[mask]
    o_shift = o_log - np.max(o_log, axis=-1, keepdims=True)
    o_log_probs = o_shift - np.log(np.sum(np.exp(o_shift), axis=-1, keepdims=True))
    o_probs = np.exp(o_log_probs)
    n_cls = o_probs.shape[-1]

    snap_cls = np.clip(np.asarray(snap_onset_classes, dtype=np.int64)[mask], 0, n_cls - 1)
    nll_per_note = -o_log_probs[np.arange(n_valid), snap_cls]
    mean_onset_nll = float(np.mean(nll_per_note))

    # Fallback probability mass (`ONSET_CLASS_FALLBACK` = 28 in v6, or last class if 27-class)
    fb_idx = ONSET_CLASS_FALLBACK if ONSET_CLASS_FALLBACK < n_cls else (n_cls - 1)
    fallback_rate = float(np.mean(o_probs[:, fb_idx]))

    # Extreme subdivision clutter: 32nd / 16th-triplet onset mass + optional 64th/32nd duration mass
    ext_onset_idx = [i for i in _EXTREME_ONSET_INDICES if i < n_cls]
    ext_onset_mass = float(np.mean(np.sum(o_probs[:, ext_onset_idx], axis=-1))) if ext_onset_idx else 0.0

    if duration_logits is not None:
        d_log = np.asarray(duration_logits, dtype=np.float64)[mask]
        d_shift = d_log - np.max(d_log, axis=-1, keepdims=True)
        d_probs = np.exp(d_shift - np.log(np.sum(np.exp(d_shift), axis=-1, keepdims=True)))
        ext_dur_idx = [i for i in _EXTREME_DUR_INDICES if i < d_probs.shape[-1]]
        ext_dur_mass = float(np.mean(np.sum(d_probs[:, ext_dur_idx], axis=-1))) if ext_dur_idx else 0.0
        extreme_subdiv_rate = 0.5 * (ext_onset_mass + ext_dur_mass)
    else:
        extreme_subdiv_rate = ext_onset_mass

    scale_probs: Optional[Tuple[float, float, float]] = None
    if scale_logits is not None:
        s_arr = np.asarray(scale_logits, dtype=np.float64)
        if s_arr.ndim == 2:
            s_arr = np.mean(s_arr[mask], axis=0)
        if s_arr.size >= 3:
            s_arr = s_arr[:3]
            if np.all(np.isfinite(s_arr)):
                s_shift = s_arr - np.max(s_arr)
                sp_raw = np.exp(s_shift)
                sp_sum = float(np.sum(sp_raw))
                if math.isfinite(sp_sum) and sp_sum > 0.0:
                    sp = sp_raw / sp_sum
                    scale_probs = (float(sp[0]), float(sp[1]), float(sp[2]))

    return mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs


def _encode_grid_window_for_model2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    window_notes: int = M2_WINDOW_NOTES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode one `(notes, pedals, grid)` window using the shared Model 2 grid-feature extractor."""
    from .m2_decode import extract_note_grid_inputs

    n = min(len(notes), window_notes)
    sub_notes = notes[:n]
    beat_pos, beat_in_bar, local_ibis, grouping_ids, qpbs, confs = extract_note_grid_inputs(
        sub_notes, pedals, grid
    )
    snap_cls = np.zeros((window_notes,), dtype=np.int64)
    for i in range(n):
        bp = float(beat_pos[i])
        snap_cls[i] = nearest_onset_class(bp - round(bp))

    feats, mask = encode_note_window_features(
        sub_notes,
        pedals,
        beat_pos,
        beat_in_bar,
        local_ibis,
        grouping_ids,
        qpbs,
        confs,
        offset_semantics=offset_semantics,
        window_size=window_notes,
    )
    return feats, mask, snap_cls


def _aggregate_candidate_window_metrics(
    win_tuples: Sequence[Model2ScoreTuple],
    note_counts: Sequence[float],
    window_weights: Optional[Sequence[float]],
) -> Model2ScoreTuple:
    """Aggregate per-window Model 2 metrics (`window_weights` for onset/subdiv, `note_counts` for scale)."""
    w_nll = 0.0
    w_fb = 0.0
    w_ext = 0.0
    w_scale = np.zeros((3,), dtype=np.float64)
    scale_weight_sum = 0.0
    all_scale_valid = len(win_tuples) > 0
    weight_sum = 0.0
    for wi, (nll, fb, ext, sp_raw) in enumerate(win_tuples):
        w_cnt = float(note_counts[wi])
        m_w = float(window_weights[wi]) if window_weights is not None else w_cnt
        sp = _parse_scale_probs(sp_raw)
        w_nll += m_w * float(nll)
        w_fb += m_w * float(fb)
        w_ext += m_w * float(ext)
        if sp is None:
            all_scale_valid = False
        else:
            w_scale += w_cnt * np.asarray(sp, dtype=np.float64)
            scale_weight_sum += w_cnt
        weight_sum += m_w
    inv_w = 1.0 / max(1e-9, weight_sum)
    sp_agg: Optional[Tuple[float, float, float]] = (
        (
            float(w_scale[0] / scale_weight_sum),
            float(w_scale[1] / scale_weight_sum),
            float(w_scale[2] / scale_weight_sum),
        )
        if (all_scale_valid and scale_weight_sum > 0.0)
        else None
    )
    return (w_nll * inv_w, w_fb * inv_w, w_ext * inv_w, sp_agg)


_HOISTED_PASS1_JIT_FN = None
_HOISTED_PASS1_JIT_LOCK = threading.Lock()


def _get_hoisted_pass1_jit():
    """Return a single module-level pure `@jax.jit` Pass-1 forward callable reused across pieces."""
    global _HOISTED_PASS1_JIT_FN
    if _HOISTED_PASS1_JIT_FN is None:
        with _HOISTED_PASS1_JIT_LOCK:
            if _HOISTED_PASS1_JIT_FN is None:
                import jax
                from flax import nnx

                @functools.partial(jax.jit, static_argnums=(0,))
                def _run_p1(gdef, state, x_in, m_in):
                    return nnx.merge(gdef, state)(x_in, m_in, deterministic=True)

                _HOISTED_PASS1_JIT_FN = _run_p1
    return _HOISTED_PASS1_JIT_FN


class BatchedModel2GridScorer:
    """Single-forward-call batched Model 2 scorer for `<25 ms` top-K grid reranking."""

    def __init__(
        self,
        model2: Any,
        *,
        offset_semantics: float = 0.0,
        window_notes: int = M2_WINDOW_NOTES,
    ) -> None:
        self.model2 = model2
        self.offset_semantics = float(offset_semantics)
        self.window_notes = int(window_notes)

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        pedals: Sequence[PedalInterval],
        grid: BeatGridV2,
    ) -> Model2ScoreTuple:
        return self.score_batch([(list(notes), list(pedals))], [grid])[0]

    def score_batch(
        self,
        windows: Sequence[Tuple[Sequence[NoteEvent], Sequence[PedalInterval]]],
        candidate_grids: Sequence[BeatGridV2],
        *,
        window_weights: Optional[Sequence[float]] = None,
    ) -> List[Model2ScoreTuple]:
        """Evaluate all `(candidate_grid, window)` pairs in ONE batched forward call `[B, 512, D]`."""
        import jax.numpy as jnp

        n_cands = len(candidate_grids)
        n_wins = len(windows)
        if n_cands == 0:
            return []
        if n_wins == 0:
            return [(0.0, 0.0, 0.0, None) for _ in range(n_cands)]
        if window_weights is not None and len(window_weights) != n_wins:
            raise ValueError(f"window_weights length ({len(window_weights)}) != windows length ({n_wins})")

        batch_feats: List[np.ndarray] = []
        batch_masks: List[np.ndarray] = []
        batch_snaps: List[np.ndarray] = []
        batch_weights: List[int] = []

        for grid in candidate_grids:
            for w_notes, w_pedals in windows:
                feats, mask, snap = _encode_grid_window_for_model2(
                    w_notes,
                    w_pedals,
                    grid,
                    offset_semantics=self.offset_semantics,
                    window_notes=self.window_notes,
                )
                batch_feats.append(feats)
                batch_masks.append(mask)
                batch_snaps.append(snap)
                batch_weights.append(max(1, min(len(w_notes), self.window_notes)))

        total_b = len(batch_feats)
        p1_mod = getattr(self.model2, "pass1", self.model2)
        try:
            from flax import nnx

            is_nnx = isinstance(p1_mod, nnx.Module)
        except Exception:
            is_nnx = False

        if is_nnx:
            from flax import nnx

            pad_b = 2 if total_b <= 2 else (4 if total_b <= 4 else (8 if total_b <= 8 else ((total_b + 7) // 8) * 8))
            xs_pad = list(batch_feats)
            ms_pad = list(batch_masks)
            while len(xs_pad) < pad_b:
                xs_pad.append(xs_pad[-1])
                ms_pad.append(ms_pad[-1])
            x_b = jnp.asarray(np.stack(xs_pad, axis=0), dtype=jnp.float32)
            m_b = jnp.asarray(np.stack(ms_pad, axis=0), dtype=jnp.float32)
            gdef, state = nnx.split(p1_mod)
            out = _get_hoisted_pass1_jit()(gdef, state, x_b, m_b)
        else:
            x_b = jnp.asarray(np.stack(batch_feats, axis=0), dtype=jnp.float32)
            m_b = jnp.asarray(np.stack(batch_masks, axis=0), dtype=jnp.float32)
            out = p1_mod(x_b, m_b, deterministic=True)

        onset_all = np.asarray(out["onset_logits"])[:total_b]
        dur_all = np.asarray(out["duration_logits"])[:total_b] if "duration_logits" in out else None
        scale_all = np.asarray(out["scale_logits"])[:total_b] if "scale_logits" in out else None

        results: List[Model2ScoreTuple] = []
        idx = 0
        for _ci in range(n_cands):
            win_tuples: List[Model2ScoreTuple] = []
            win_counts: List[float] = []
            for _wi in range(n_wins):
                win_counts.append(float(batch_weights[idx]))
                win_tuples.append(
                    compute_model2_grid_metrics_from_logits(
                        onset_all[idx],
                        batch_masks[idx],
                        batch_snaps[idx],
                        duration_logits=dur_all[idx] if dur_all is not None else None,
                        scale_logits=scale_all[idx] if scale_all is not None else None,
                    )
                )
                idx += 1
            results.append(_aggregate_candidate_window_metrics(win_tuples, win_counts, window_weights))

        return results


def make_model2_scorer_fn(
    model2: Any,
    *,
    offset_semantics: float = 0.0,
    window_notes: int = M2_WINDOW_NOTES,
) -> BatchedModel2GridScorer:
    """Create a batched Model 2 scorer callable compatible with `rerank_beatgrids_with_model2`."""
    return BatchedModel2GridScorer(
        model2,
        offset_semantics=offset_semantics,
        window_notes=window_notes,
    )


def _evaluate_model2_candidates(
    windows: Sequence[Tuple[Sequence[NoteEvent], Sequence[PedalInterval]]],
    candidate_grids: Sequence[BeatGridV2],
    model2_scorer_fn: Model2ScorerFn,
    *,
    window_weights: Optional[Sequence[float]] = None,
) -> List[Model2ScoreTuple]:
    """Run batched or per-window Model 2 scoring across all candidate grids."""
    if window_weights is not None and len(window_weights) != len(windows):
        raise ValueError(f"window_weights length ({len(window_weights)}) != windows length ({len(windows)})")

    has_score_batch = hasattr(model2_scorer_fn, "score_batch") and callable(getattr(model2_scorer_fn, "score_batch"))
    if has_score_batch:
        score_batch_fn = getattr(model2_scorer_fn, "score_batch")
        if window_weights is None:
            return list(score_batch_fn(windows, candidate_grids))
        supports_weights = False
        try:
            import inspect

            supports_weights = "window_weights" in inspect.signature(score_batch_fn).parameters
        except (TypeError, ValueError):
            supports_weights = False
        if supports_weights:
            return list(score_batch_fn(windows, candidate_grids, window_weights=window_weights))

    note_counts = [float(max(1, len(w_notes))) for w_notes, _w_pedals in windows]
    if has_score_batch and window_weights is not None:
        # Custom duck-typed batch scorer without `window_weights` kwarg: score each window in batch, then aggregate.
        per_win = [list(model2_scorer_fn.score_batch([win], candidate_grids)) for win in windows]  # type: ignore[attr-defined]
        return [
            _aggregate_candidate_window_metrics(
                [per_win[wi][ci] for wi in range(len(windows))],
                note_counts,
                window_weights,
            )
            for ci in range(len(candidate_grids))
        ]

    return [
        _aggregate_candidate_window_metrics(
            [model2_scorer_fn(w_notes, w_pedals, grid) for w_notes, w_pedals in windows],
            note_counts,
            window_weights,
        )
        for grid in candidate_grids
    ]


def _resolve_comparable_dp_norms(
    candidate_grids: Sequence[BeatGridV2],
    dp_scores: Optional[Sequence[float]],
    *,
    normalize_dp_scores: bool,
) -> List[float]:
    """Compute length-normalized, directly comparable DP scores across all candidates.

    When `comparable_dp_score` (the unconstrained total objective from
    `score_beatgrid_under_emissions`) is present on every candidate, divides by a shared
    piece-level reference beat count (`ref_beats = len(primary.beats_sec)`) so `2x`-slower
    candidates cannot artificially inflate their per-beat score by dividing by half as many beats.
    Falls back cleanly to `comparable_dp_score_per_beat` -> `dp_score_per_beat` -> `dp_score`.
    """
    n_cands = len(candidate_grids)
    ref_beats = float(len(candidate_grids[0].beats_sec)) if candidate_grids and candidate_grids[0].beats_sec else float(
        max(1, max((len(g.beats_sec) for g in candidate_grids), default=1))
    )

    if dp_scores is not None:
        if not normalize_dp_scores:
            return [float(s) for s in dp_scores]
        return [float(dp_scores[ci]) / ref_beats for ci in range(n_cands)]

    all_have_comp_tot = all("comparable_dp_score" in g.debug for g in candidate_grids)
    if all_have_comp_tot:
        if not normalize_dp_scores:
            return [float(g.debug["comparable_dp_score"]) for g in candidate_grids]
        return [float(g.debug["comparable_dp_score"]) / ref_beats for g in candidate_grids]

    out: List[float] = []
    for g in candidate_grids:
        n_b = max(1, len(g.beats_sec))
        if normalize_dp_scores:
            if "comparable_dp_score_per_beat" in g.debug:
                out.append(float(g.debug["comparable_dp_score_per_beat"]))
            elif "dp_score_per_beat" in g.debug:
                out.append(float(g.debug["dp_score_per_beat"]))
            else:
                out.append(float(g.debug.get("dp_score", 0.0)) / float(n_b))
        else:
            out.append(float(g.debug.get("comparable_dp_score", g.debug.get("dp_score", 0.0))))
    return out


def _has_finite_scale_evidence(scale_probs: ScaleProbsType) -> bool:
    """Return True iff raw Pass-1 scale probabilities contain finite positive mass."""
    if scale_probs is None:
        return False
    if isinstance(scale_probs, dict):
        vals = [
            scale_probs.get("0.5x", scale_probs.get(0.5, float("nan"))),
            scale_probs.get("1x", scale_probs.get(1.0, float("nan"))),
            scale_probs.get("2x", scale_probs.get(2.0, float("nan"))),
        ]
        arr = np.asarray(vals, dtype=np.float64)
    else:
        arr = np.asarray(scale_probs, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            return False
        arr = arr[:3]
    if not np.all(np.isfinite(arr)):
        return False
    return float(np.sum(np.maximum(arr, 0.0))) > 0.0


def _extract_mean_written_ts_log_probs(
    emissions: Optional[Dict[str, np.ndarray]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int, float]:
    """Return `(per_tok_log_probs, piece_mean_log_probs, n_wts_classes, tok_stride, origin_sec)` from Model 1."""
    n_wts_classes = len(WRITTEN_TS_NAMES)
    if emissions is None or emissions.get("written_ts_logits") is None:
        return None, None, n_wts_classes, M1_STRIDE, 0.0
    wts = np.asarray(emissions["written_ts_logits"], dtype=np.float64)
    if wts.ndim != 2 or wts.shape[-1] <= 0:
        return None, None, n_wts_classes, M1_STRIDE, 0.0
    n_wts_classes = int(wts.shape[-1])
    if len(wts) == 0 or not np.all(np.isfinite(wts)):
        return None, None, n_wts_classes, M1_STRIDE, 0.0
    wts_shift = wts - np.max(wts, axis=-1, keepdims=True)
    wts_lp = wts_shift - np.log(np.sum(np.exp(wts_shift), axis=-1, keepdims=True))
    ev_p = emissions.get("event_probs")
    n_f = len(ev_p) if ev_p is not None else 0
    n_t = len(wts_lp)
    tok_stride = max(1, int(round(n_f / n_t))) if (n_f > 0 and n_t > 0) else M1_STRIDE
    raw_orig = emissions.get("timeline_origin_sec", emissions.get("trim_offset_sec", 0.0))
    origin_sec = 0.0
    if raw_orig is not None:
        try:
            ov = float(np.asarray(raw_orig, dtype=np.float64).reshape(-1)[0])
            if math.isfinite(ov):
                origin_sec = ov
        except Exception:
            origin_sec = 0.0
    return wts_lp, np.mean(wts_lp, axis=0), n_wts_classes, tok_stride, origin_sec


def _grid_written_ts_log_prior(
    grid: BeatGridV2,
    *,
    m1_wts_lp: Optional[np.ndarray],
    m1_mean_wts_lp: Optional[np.ndarray],
    n_m1_wts: int,
    m1_tok_stride: int = M1_STRIDE,
    m1_origin_sec: float = 0.0,
    bm_preds: Optional[Dict[str, np.ndarray]] = None,
) -> float:
    """Compute per-candidate written-TS mean log-posterior from M1 emissions or BeatMetre preds."""
    segs = grid.metre_segments
    if m1_mean_wts_lp is not None:
        if not segs:
            return 0.0
        oov_lp = min(float(np.min(m1_mean_wts_lp)), -math.log(float(max(2, n_m1_wts))))
        uniq_w = {int(s.written_ts_id) for s in segs}
        if len(uniq_w) == 1:
            w_id = next(iter(uniq_w))
            if 0 <= w_id < n_m1_wts and math.isfinite(float(m1_mean_wts_lp[w_id])):
                return float(m1_mean_wts_lp[w_id])
            return oov_lp
        if len(grid.beats_sec) > 0 and m1_wts_lp is not None and len(m1_wts_lp) > 0:
            n_t = len(m1_wts_lp)
            n_b = len(grid.beats_sec)
            b_arr = np.asarray(grid.beats_sec, dtype=np.float64)
            t_m1 = np.maximum(0.0, b_arr - float(m1_origin_sec))
            tok_idx = np.clip(
                np.floor(np.round(t_m1 * FRAME_RATE_HZ / max(1, int(m1_tok_stride)), 9)).astype(np.int64),
                0,
                n_t - 1,
            )
            if grid._beat_seg:
                wts_lookup = np.array([int(s.written_ts_id) for s in segs], dtype=np.int64)
                w_ids = wts_lookup[np.asarray(grid._beat_seg[:n_b], dtype=np.int64)]
            else:
                w_ids = np.array([int(grid.segment_at_beat(b).written_ts_id) for b in range(n_b)], dtype=np.int64)
            valid_m = (w_ids >= 0) & (w_ids < n_m1_wts)
            safe_w = np.clip(w_ids, 0, max(0, n_m1_wts - 1))
            vals = np.where(valid_m, m1_wts_lp[tok_idx, safe_w], oov_lp)
            return float(np.mean(vals))
        total_w = 0.0
        total_bars = 0
        for s in segs:
            bars = max(1, int(s.end_bar) - int(s.start_bar))
            w_id = int(s.written_ts_id)
            if 0 <= w_id < n_m1_wts and math.isfinite(float(m1_mean_wts_lp[w_id])):
                total_w += bars * float(m1_mean_wts_lp[w_id])
            else:
                total_w += bars * oov_lp
            total_bars += bars
        return (total_w / float(total_bars)) if total_bars > 0 else oov_lp

    if bm_preds is not None and len(grid.beats_sec) > 0:
        wts_p = bm_preds.get("written_ts_probs")
        if wts_p is None and bm_preds.get("written_ts_logits") is not None:
            raw_lg = np.asarray(bm_preds["written_ts_logits"], dtype=np.float64)
            if raw_lg.ndim == 2 and len(raw_lg) > 0 and np.all(np.isfinite(raw_lg)):
                sh = raw_lg - np.max(raw_lg, axis=-1, keepdims=True)
                wts_p = np.exp(sh - np.log(np.sum(np.exp(sh), axis=-1, keepdims=True)))
        if wts_p is not None and len(wts_p) > 0:
            wts_arr = np.asarray(wts_p, dtype=np.float64)
            if wts_arr.ndim == 2 and wts_arr.shape[1] > 0:
                n_eval = min(len(grid.beats_sec), len(wts_arr))
                n_w = wts_arr.shape[1]
                oov_bm_lp = math.log(1e-4)
                if grid._beat_seg and segs:
                    wts_lookup = np.array([int(s.written_ts_id) for s in segs], dtype=np.int64)
                    w_ids = wts_lookup[np.asarray(grid._beat_seg[:n_eval], dtype=np.int64)]
                else:
                    w_ids = np.array(
                        [int(grid.segment_at_beat(b).written_ts_id) for b in range(n_eval)],
                        dtype=np.int64,
                    )
                valid_m = (w_ids >= 0) & (w_ids < n_w)
                safe_w = np.clip(w_ids, 0, max(0, n_w - 1))
                p_act = np.clip(wts_arr[np.arange(n_eval), safe_w], 1e-4, 1.0)
                return float(np.mean(np.where(valid_m, np.log(p_act), oov_bm_lp)))
    return 0.0


def select_best_written_scale_sibling(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    model2_scorer_fn: Model2ScorerFn,
    emissions: Optional[Dict[str, np.ndarray]] = None,
    *,
    config: RerankConfig = RerankConfig(),
    min_margin: float = 0.05,
) -> Tuple[BeatGridV2, List[CandidateRerankDiagnostic]]:
    """Select the best compatible same-beat written-scale sibling (`2/2` vs `2/4`, `3/8` vs `3/4`, `12/16` vs `12/8`).

    Runs zero extra DP calls (`K=1` friendly!) and evaluates all compatible written-TS denominators
    in ONE batched Model 2 Pass-1 forward call (`<5 ms`), keeping `beats_sec`, `downbeat_indices`,
    `locks`, and `debug["hypothesis_kind"]` intact while using Model 2's `scale_logits` (`0.5x/1x/2x`),
    duration parsimony, and optional Model 1 `written_ts_logits` prior. Skips heterogeneous multi-TS grids.
    """
    if (
        not grid.beats_sec
        or not grid.metre_segments
        or any(lk.kind == "written_ts" for lk in grid.locks)
    ):
        return grid, []

    # Skip heterogeneous multi-TS grids until segment-local scoring is supported so
    # genuine denominator or grouping transitions (e.g. 2/4 -> 2/2) are never overwritten.
    seg_keys = {(int(s.pulse_grouping_id), int(s.written_ts_id)) for s in grid.metre_segments}
    if len(seg_keys) != 1:
        return grid, []

    dom_seg = max(grid.metre_segments, key=lambda s: max(1, s.end_bar - s.start_bar))
    primary_grp = int(dom_seg.pulse_grouping_id)
    primary_wts = int(dom_seg.written_ts_id)
    orig_hyp_kind = str(grid.debug.get("hypothesis_kind", "primary"))

    _m1_wts_lp, mean_wts_lp, n_wts_classes, _ts, _orig = _extract_mean_written_ts_log_probs(emissions)

    compat = tuple(w for w in compatible_written_ts_ids(primary_grp) if w < n_wts_classes)
    alt_wts = [w for w in compat if w != primary_wts]
    if not alt_wts:
        return grid, []

    siblings: List[BeatGridV2] = [grid]
    sib_wts_ids: List[int] = [primary_wts]
    for alt_w in alt_wts:
        sib = grid
        for seg in grid.metre_segments:
            if seg.pulse_grouping_id == primary_grp and seg.written_ts_id != alt_w:
                sib = sib.rescale_segment_denominator(seg.start_bar, seg.end_bar, alt_w)
        # Keep the upstream hypothesis provenance intact (`rescale_segment_denominator` already copies `locks` & `debug`)
        sib.debug["hypothesis_kind"] = orig_hyp_kind  # type: ignore[assignment]
        sib.debug["written_scale_candidate"] = WRITTEN_TS_NAMES[alt_w]  # type: ignore[assignment]
        siblings.append(sib)
        sib_wts_ids.append(alt_w)

    windows = select_representative_note_windows(
        notes,
        pedals,
        window_notes=config.window_notes,
        max_windows=config.max_windows,
    )
    m2_scores = _evaluate_model2_candidates(windows, siblings, model2_scorer_fn)

    # Validate finite Pass-1 metrics & scale evidence before applying any written-scale switch
    primary_metrics = m2_scores[0]
    if (
        not all(math.isfinite(float(x)) for x in primary_metrics[:3])
        or not _has_finite_scale_evidence(primary_metrics[3])
    ):
        return grid, []

    grp_label = (
        PULSE_GROUPING_NAMES[primary_grp]
        if 0 <= primary_grp < len(PULSE_GROUPING_NAMES)
        else "unknown"
    )
    n_beats = len(grid.beats_sec)
    n_bars = len(grid.downbeat_indices)

    scored: List[Tuple[float, int, CandidateRerankDiagnostic]] = []
    primary_total = 0.0
    for ci, (sib, w_id) in enumerate(zip(siblings, sib_wts_ids)):
        mean_nll, fb_rate, ext_rate, sp_raw = m2_scores[ci]
        if (
            not (math.isfinite(float(mean_nll)) and math.isfinite(float(fb_rate)) and math.isfinite(float(ext_rate)))
            or not _has_finite_scale_evidence(sp_raw)
        ):
            continue
        sp = _parse_scale_probs(sp_raw)
        scale_pen = _scale_mismatch_penalty(sp)
        wts_prior = (
            float(mean_wts_lp[w_id])
            if (mean_wts_lp is not None and 0 <= w_id < len(mean_wts_lp) and math.isfinite(float(mean_wts_lp[w_id])))
            else 0.0
        )
        parsimony_pen = (
            config.fallback_weight * float(fb_rate)
            + config.extreme_subdiv_weight * float(ext_rate)
            + config.scale_mismatch_weight * scale_pen
        )
        total_sc = (
            config.written_ts_prior_weight * wts_prior
            - config.onset_nll_weight * float(mean_nll)
            - parsimony_pen
        )
        if ci == 0:
            primary_total = total_sc

        hyp_kind = (
            orig_hyp_kind
            if ci == 0
            else f"written_ts_{WRITTEN_TS_NAMES[w_id]}"
        )
        diag = CandidateRerankDiagnostic(
            rank=0,
            candidate_index=ci,
            hypothesis_kind=hyp_kind,
            time_signature=sib.time_signature.label,
            pulse_grouping=grp_label,
            tempo_bpm_median=float(sib.tempo_bpm_median),
            num_beats=n_beats,
            num_bars=n_bars,
            dp_score_norm=wts_prior,
            beat_metre_score=0.0,
            mean_onset_nll=float(mean_nll),
            fallback_rate=float(fb_rate),
            extreme_subdiv_rate=float(ext_rate),
            scale_probs=sp,
            scale_mismatch_penalty=scale_pen,
            parsimony_penalty=parsimony_pen,
            total_score=total_sc,
            written_ts_prior=wts_prior,
        )
        scored.append((total_sc, ci, diag))

    if not scored:
        return grid, []

    scored.sort(key=lambda item: (-item[0], item[1]))
    ranked_diags: List[CandidateRerankDiagnostic] = []
    for rank_idx, (_tot, _ci, diag) in enumerate(scored, start=1):
        ranked_diags.append(
            CandidateRerankDiagnostic(
                rank=rank_idx,
                candidate_index=diag.candidate_index,
                hypothesis_kind=diag.hypothesis_kind,
                time_signature=diag.time_signature,
                pulse_grouping=diag.pulse_grouping,
                tempo_bpm_median=diag.tempo_bpm_median,
                num_beats=diag.num_beats,
                num_bars=diag.num_bars,
                dp_score_norm=diag.dp_score_norm,
                beat_metre_score=diag.beat_metre_score,
                mean_onset_nll=diag.mean_onset_nll,
                fallback_rate=diag.fallback_rate,
                extreme_subdiv_rate=diag.extreme_subdiv_rate,
                scale_probs=diag.scale_probs,
                scale_mismatch_penalty=diag.scale_mismatch_penalty,
                parsimony_penalty=diag.parsimony_penalty,
                total_score=diag.total_score,
                written_ts_prior=diag.written_ts_prior,
            )
        )

    best_idx = ranked_diags[0].candidate_index
    margin = float(ranked_diags[0].total_score - primary_total)
    if best_idx != 0 and margin > float(min_margin):
        chosen = siblings[best_idx]
        chosen.debug["written_scale_decision"] = {  # type: ignore[assignment]
            "from": WRITTEN_TS_NAMES[primary_wts],
            "to": WRITTEN_TS_NAMES[sib_wts_ids[best_idx]],
            "margin": margin,
            "original_hypothesis_kind": orig_hyp_kind,
        }
        return chosen, ranked_diags
    return grid, ranked_diags


def rerank_beatgrids_with_model2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    candidate_grids: Sequence[BeatGridV2],
    model2_scorer_fn: Model2ScorerFn,
    *,
    dp_scores: Optional[Sequence[float]] = None,
    beat_metre_scores: Optional[Sequence[float]] = None,
    beat_metre_preds: Optional[Sequence[Optional[Dict[str, np.ndarray]]]] = None,
    emissions: Optional[Dict[str, np.ndarray]] = None,
    config: RerankConfig = RerankConfig(),
) -> Tuple[BeatGridV2, List[CandidateRerankDiagnostic]]:
    """Rerank top-K `BeatGridV2` hypotheses using comparable DP, BeatMetre, and Model 2 consistency.

    Args:
        notes: Piece performance notes.
        pedals: Piece sustain pedal intervals.
        candidate_grids: Non-empty sequence of distinct candidate `BeatGridV2` hypotheses.
        model2_scorer_fn: Callable `fn(notes, pedals, grid) -> (mean_onset_nll, fallback_rate,
            extreme_subdiv_rate, scale_probs)`. If it exposes `.score_batch(windows, candidate_grids)`
            (as created by `make_model2_scorer_fn`), all candidates and windows are evaluated in a
            single batched forward call for `<25 ms` latency.
        dp_scores: Optional DP log-scores aligned with `candidate_grids` (defaults to each grid's
            `debug["comparable_dp_score"]` / `debug["comparable_dp_score_per_beat"]` /
            `debug["dp_score_per_beat"]` / `debug["dp_score"]`).
        beat_metre_scores: Optional Beat-Synchronous Metre/Octave log-scores aligned with
            `candidate_grids`.
        beat_metre_preds: Optional BeatMetre prediction dicts aligned with `candidate_grids`; when
            supplied and `beat_metre_scores` is None, scores each candidate's ACTUAL grouping,
            written TS, and 1x-octave posterior via `compute_beat_metre_candidate_score`.
        config: Calibrated reranking weights & window configuration.

    Returns:
        `(best_grid, ranked_diagnostics)` with transparent per-candidate score components sorted
        best-first.
    """
    n_cands = len(candidate_grids)
    if n_cands == 0:
        raise ValueError("candidate_grids must be non-empty")
    if dp_scores is not None and len(dp_scores) != n_cands:
        raise ValueError(f"dp_scores length ({len(dp_scores)}) != candidate_grids length ({n_cands})")
    if beat_metre_scores is not None and len(beat_metre_scores) != n_cands:
        raise ValueError(
            f"beat_metre_scores length ({len(beat_metre_scores)}) != candidate_grids length ({n_cands})"
        )
    if beat_metre_preds is not None and len(beat_metre_preds) != n_cands:
        raise ValueError(
            f"beat_metre_preds length ({len(beat_metre_preds)}) != candidate_grids length ({n_cands})"
        )

    if config.enable_disputed_windowing and len(candidate_grids) >= 2:
        windows, window_weights = select_disputed_note_windows(
            notes,
            pedals,
            candidate_grids,
            window_notes=config.window_notes,
            max_windows=config.max_windows,
            min_disputed_notes=config.disputed_window_min_notes,
            disputed_weight=config.disputed_window_weight,
        )
    else:
        windows = select_representative_note_windows(
            notes,
            pedals,
            window_notes=config.window_notes,
            max_windows=config.max_windows,
        )
        window_weights = None

    m2_scores = _evaluate_model2_candidates(
        windows,
        candidate_grids,
        model2_scorer_fn,
        window_weights=window_weights,
    )
    dp_norms = _resolve_comparable_dp_norms(
        candidate_grids,
        dp_scores,
        normalize_dp_scores=config.normalize_dp_scores,
    )

    parsed_scales = [_parse_scale_probs(m[3]) for m in m2_scores]
    valid_scale_pens = [_scale_mismatch_penalty(sp) for sp in parsed_scales if sp is not None]
    missing_scale_pen = (
        max(-math.log(1.0 / 3.0), max(valid_scale_pens))
        if valid_scale_pens
        else 0.0
    )
    m1_wts_lp, m1_mean_wts_lp, n_m1_wts, m1_tok_stride, m1_origin_sec = _extract_mean_written_ts_log_probs(emissions)

    scored: List[Tuple[float, int, CandidateRerankDiagnostic]] = []
    for ci, grid in enumerate(candidate_grids):
        n_beats = len(grid.beats_sec)
        n_bars = len(grid.downbeat_indices)
        dp_norm = dp_norms[ci]

        bm_pred_i = beat_metre_preds[ci] if beat_metre_preds is not None else None
        if beat_metre_scores is not None:
            bm_sc = float(beat_metre_scores[ci])
        elif bm_pred_i is not None:
            bm_wts_w = 0.0 if (m1_mean_wts_lp is None and config.written_ts_prior_weight != 0.0) else 0.35
            bm_sc = compute_beat_metre_candidate_score(grid, bm_pred_i, written_ts_weight=bm_wts_w)
        else:
            bm_sc = 0.0

        wts_prior = 0.0
        if config.written_ts_prior_weight != 0.0:
            if m1_mean_wts_lp is not None:
                wts_prior = _grid_written_ts_log_prior(
                    grid,
                    m1_wts_lp=m1_wts_lp,
                    m1_mean_wts_lp=m1_mean_wts_lp,
                    n_m1_wts=n_m1_wts,
                    m1_tok_stride=m1_tok_stride,
                    m1_origin_sec=m1_origin_sec,
                    bm_preds=None,
                )
            elif beat_metre_scores is None and bm_pred_i is not None:
                wts_prior = _grid_written_ts_log_prior(
                    grid,
                    m1_wts_lp=None,
                    m1_mean_wts_lp=None,
                    n_m1_wts=n_m1_wts,
                    m1_tok_stride=m1_tok_stride,
                    m1_origin_sec=m1_origin_sec,
                    bm_preds=bm_pred_i,
                )

        mean_nll, fb_rate, ext_rate, _sp_raw = m2_scores[ci]
        sp = parsed_scales[ci]
        scale_pen = _scale_mismatch_penalty(sp) if sp is not None else missing_scale_pen
        parsimony_pen = (
            config.fallback_weight * float(fb_rate)
            + config.extreme_subdiv_weight * float(ext_rate)
            + config.scale_mismatch_weight * scale_pen
        )
        total_sc = (
            config.dp_weight * dp_norm
            + config.beat_metre_weight * bm_sc
            + config.written_ts_prior_weight * wts_prior
            - config.onset_nll_weight * float(mean_nll)
            - parsimony_pen
        )

        dom_seg = (
            max(grid.metre_segments, key=lambda s: max(1, s.end_bar - s.start_bar))
            if grid.metre_segments
            else None
        )
        grp_label = (
            PULSE_GROUPING_NAMES[dom_seg.pulse_grouping_id]
            if dom_seg is not None and 0 <= dom_seg.pulse_grouping_id < len(PULSE_GROUPING_NAMES)
            else "unknown"
        )
        hyp_kind = str(grid.debug.get("hypothesis_kind", f"cand_{ci}"))

        diag = CandidateRerankDiagnostic(
            rank=0,
            candidate_index=ci,
            hypothesis_kind=hyp_kind,
            time_signature=grid.time_signature.label,
            pulse_grouping=grp_label,
            tempo_bpm_median=float(grid.tempo_bpm_median),
            num_beats=n_beats,
            num_bars=n_bars,
            dp_score_norm=dp_norm,
            beat_metre_score=bm_sc,
            mean_onset_nll=float(mean_nll),
            fallback_rate=float(fb_rate),
            extreme_subdiv_rate=float(ext_rate),
            scale_probs=sp,
            scale_mismatch_penalty=scale_pen,
            parsimony_penalty=parsimony_pen,
            total_score=total_sc,
            written_ts_prior=wts_prior,
        )
        scored.append((total_sc, ci, diag))

    # Sort best-first (higher total_score wins; ties broken by original candidate_index)
    scored.sort(key=lambda item: (-item[0], item[1]))

    ranked_diags: List[CandidateRerankDiagnostic] = []
    for rank_idx, (_tot, _ci, diag) in enumerate(scored, start=1):
        ranked_diags.append(
            CandidateRerankDiagnostic(
                rank=rank_idx,
                candidate_index=diag.candidate_index,
                hypothesis_kind=diag.hypothesis_kind,
                time_signature=diag.time_signature,
                pulse_grouping=diag.pulse_grouping,
                tempo_bpm_median=diag.tempo_bpm_median,
                num_beats=diag.num_beats,
                num_bars=diag.num_bars,
                dp_score_norm=diag.dp_score_norm,
                beat_metre_score=diag.beat_metre_score,
                mean_onset_nll=diag.mean_onset_nll,
                fallback_rate=diag.fallback_rate,
                extreme_subdiv_rate=diag.extreme_subdiv_rate,
                scale_probs=diag.scale_probs,
                scale_mismatch_penalty=diag.scale_mismatch_penalty,
                parsimony_penalty=diag.parsimony_penalty,
                total_score=diag.total_score,
                written_ts_prior=diag.written_ts_prior,
            )
        )

    best_grid = candidate_grids[ranked_diags[0].candidate_index]
    return best_grid, ranked_diags

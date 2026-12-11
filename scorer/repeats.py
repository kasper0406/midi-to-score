"""Deterministic, fast (<5 ms) repeat section detector for unfolded ScoreResult objects.

Identifies verbatim repeated sections (with optional 1- or 2-bar 1st/2nd volta endings)
using a two-stage coarse-to-fine similarity pipeline and exact 1D weighted interval
scheduling DP, without ever mutating `ScoreResult.notes` or `ScoreResult.beat_grid`.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .quantize import DIVISIONS_PER_QUARTER
from .types import ScoreResult, TimeSignature

__all__ = [
    "REPEAT_MAP_SCHEMA_VERSION",
    "RepeatConfig",
    "RepeatSection",
    "detect_repeat_sections",
]

REPEAT_MAP_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RepeatConfig:
    """Configuration thresholds for repeat section detection."""

    min_bars: int = 4
    max_volta_bars: int = 2
    min_mean_notes_per_bar: float = 2.0
    min_total_notes_per_pass: int = 16
    coarse_cosine_thresh: float = 0.85
    pitch_onset_f1_thresh: float = 0.90
    pitch_f1_thresh: float = 0.92
    min_bar_pitch_f1_thresh: float = 0.75
    per_staff_f1_thresh: float = 0.88
    volta_distinct_f1_max: float = 0.70


@dataclass(frozen=True)
class RepeatSection:
    """Detected repeated section in 1-indexed unfolded measure coordinates."""

    unfolded_pass1: Tuple[int, int]
    unfolded_pass2: Tuple[int, int]
    volta1_unfolded: Optional[Tuple[int, int]]
    volta2_unfolded: Optional[Tuple[int, int]]
    kept_pass: int
    times: int
    similarity: Dict[str, float]


@dataclass(frozen=True)
class _BarFineData:
    n_all: int
    n_rh: int
    n_lh: int
    all_pitch: Dict[int, int]
    rh_pitch: Dict[int, int]
    lh_pitch: Dict[int, int]
    po_by_pitch: Dict[int, Tuple[int, ...]]


@dataclass(frozen=True)
class _Candidate:
    start: int  # 1-indexed first measure s
    end: int  # 1-indexed exclusive end s + 2*L + 2*v
    length: int  # L
    volta_bars: int  # v in {0, 1, 2}
    weight: float
    section: RepeatSection


def _multiset_f1(ca: Dict[int, int], na: int, cb: Dict[int, int], nb: int) -> float:
    """Exact multiset F1 between two pitch-count dicts."""
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    if len(ca) > len(cb):
        ca, cb = cb, ca
    inter = 0
    for p, cnt in ca.items():
        other = cb.get(p, 0)
        if other:
            inter += cnt if cnt < other else other
    return (2.0 * inter) / float(na + nb)


def _pitch_onset_f1(
    po_a: Dict[int, Tuple[int, ...]],
    na: int,
    po_b: Dict[int, Tuple[int, ...]],
    nb: int,
    tol_slots: int = 1,
) -> float:
    """Exact maximum-cardinality greedy ±tol_slots matching F1 per pitch."""
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    if len(po_a) > len(po_b):
        po_a, po_b = po_b, po_a
    matched = 0
    for p, sa in po_a.items():
        sb = po_b.get(p)
        if not sb:
            continue
        i = 0
        j = 0
        la = len(sa)
        lb = len(sb)
        while i < la and j < lb:
            diff = sa[i] - sb[j]
            if -tol_slots <= diff <= tol_slots:
                matched += 1
                i += 1
                j += 1
            elif diff < 0:
                i += 1
            else:
                j += 1
    return (2.0 * matched) / float(na + nb)


def _compute_measure_timestamps(
    result: ScoreResult,
    layout: Any,
    qpb_by_measure: Dict[int, float],
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Compute wall-clock `(start_sec, end_sec)` for every measure in `layout`."""
    from .musicxml import _beat_to_sec_for_grid

    meta = result.metadata if isinstance(result.metadata, dict) else {}
    grid = result.beat_grid
    grid_v2 = meta.get("beat_grid_v2")
    if grid_v2 is None and hasattr(grid, "quarter_to_beat"):
        grid_v2 = grid

    first_m = layout.first_measure
    last_m = layout.last_measure

    # Map each measure boundary m (first_m .. last_m + 1) to beat position, then wall-clock sec
    boundary_beats: Dict[int, float] = {}
    if grid_v2 is not None and hasattr(grid_v2, "quarter_to_beat"):
        for m in range(first_m, last_m + 1):
            q_s = layout.starts[m] / float(DIVISIONS_PER_QUARTER)
            boundary_beats[m] = float(grid_v2.quarter_to_beat(q_s))
        q_end = layout.total_divs / float(DIVISIONS_PER_QUARTER)
        boundary_beats[last_m + 1] = float(grid_v2.quarter_to_beat(q_end))
    else:
        first_qpb = max(
            0.0625,
            float(layout.grid_qpb_for(0) if first_m == 1 else layout.grid_qpb_for(first_m)),
        )
        cur_beat = (layout.starts[first_m] / float(DIVISIONS_PER_QUARTER)) / first_qpb
        boundary_beats[first_m] = cur_beat
        for m in range(first_m, last_m + 1):
            m_quarters = layout.length(m) / float(DIVISIONS_PER_QUARTER)
            qpb = max(0.0625, float(layout.grid_qpb_for(m)))
            cur_beat += m_quarters / qpb
            boundary_beats[m + 1] = cur_beat

    starts_sec: Dict[int, float] = {}
    ends_sec: Dict[int, float] = {}
    for m in range(first_m, last_m + 1):
        starts_sec[m] = _beat_to_sec_for_grid(grid, boundary_beats[m])
        ends_sec[m] = _beat_to_sec_for_grid(grid, boundary_beats[m + 1])
    return starts_sec, ends_sec


def _build_repeat_map_payload(
    selected: Sequence[RepeatSection],
    layout: Any,
    starts_sec: Dict[int, float],
    ends_sec: Dict[int, float],
) -> Dict[str, Any]:
    """Assemble the pure JSON-serializable `repeat_map` dictionary."""
    first_m = layout.first_measure
    last_m = layout.last_measure

    unfolded_to_visual: Dict[str, int] = {}
    visual_to_unfolded: Dict[str, List[int]] = {}
    visual_measure_times: List[Dict[str, Any]] = []
    repeats_out: List[Dict[str, Any]] = []
    timeline: List[Dict[str, Any]] = []

    rep_by_start: Dict[int, RepeatSection] = {r.unfolded_pass1[0]: r for r in selected}

    # Handle optional pickup measure 0
    next_visual = 1
    if first_m == 0:
        unfolded_to_visual["0"] = 0
        visual_to_unfolded["0"] = [0]
        visual_measure_times.append(
            {
                "visual_measure": 0,
                "unfolded_measures": [0],
                "passes": [
                    {
                        "pass_index": 1,
                        "unfolded_measure": 0,
                        "start_sec": float(starts_sec[0]),
                        "end_sec": float(ends_sec[0]),
                    }
                ],
            }
        )

    # Walk unfolded measures 1..last_m sequentially to compute exact visual mapping & timeline
    plain_run_u_start: Optional[int] = None
    plain_run_v_start: Optional[int] = None
    plain_run_u_end: Optional[int] = None
    plain_run_v_end: Optional[int] = None

    def _flush_plain_run() -> None:
        nonlocal plain_run_u_start, plain_run_v_start, plain_run_u_end, plain_run_v_end
        if plain_run_u_start is not None and plain_run_u_end is not None:
            timeline.append(
                {
                    "pass_index": 1,
                    "unfolded_measures": [plain_run_u_start, plain_run_u_end],
                    "visual_measures": [plain_run_v_start, plain_run_v_end],
                    "start_sec": starts_sec[plain_run_u_start],
                    "end_sec": ends_sec[plain_run_u_end],
                }
            )
            plain_run_u_start = None
            plain_run_v_start = None
            plain_run_u_end = None
            plain_run_v_end = None

    if first_m == 0:
        plain_run_u_start = 0
        plain_run_v_start = 0
        plain_run_u_end = 0
        plain_run_v_end = 0

    m = 1
    while m <= last_m:
        rep = rep_by_start.get(m)
        if rep is None:
            v_m = next_visual
            next_visual += 1
            unfolded_to_visual[str(m)] = v_m
            visual_to_unfolded[str(v_m)] = [m]
            visual_measure_times.append(
                {
                    "visual_measure": v_m,
                    "unfolded_measures": [m],
                    "passes": [
                        {
                            "pass_index": 1,
                            "unfolded_measure": m,
                            "start_sec": float(starts_sec[m]),
                            "end_sec": float(ends_sec[m]),
                        }
                    ],
                }
            )
            if plain_run_u_start is None:
                plain_run_u_start = m
                plain_run_v_start = v_m
            plain_run_u_end = m
            plain_run_v_end = v_m
            m += 1
            continue

        _flush_plain_run()

        p1_s, p1_e = rep.unfolded_pass1
        p2_s, p2_e = rep.unfolded_pass2
        v1 = rep.volta1_unfolded
        v2 = rep.volta2_unfolded
        body_len = p1_e - p1_s + 1

        vis_body_s = next_visual
        vis_body_e = next_visual + body_len - 1
        next_visual += body_len

        for k in range(body_len):
            v_k = vis_body_s + k
            u1 = p1_s + k
            u2 = p2_s + k
            unfolded_to_visual[str(u1)] = v_k
            unfolded_to_visual[str(u2)] = v_k
            visual_to_unfolded[str(v_k)] = [u1, u2]
            visual_measure_times.append(
                {
                    "visual_measure": v_k,
                    "unfolded_measures": [u1, u2],
                    "passes": [
                        {
                            "pass_index": 1,
                            "unfolded_measure": u1,
                            "start_sec": float(starts_sec[u1]),
                            "end_sec": float(ends_sec[u1]),
                        },
                        {
                            "pass_index": 2,
                            "unfolded_measure": u2,
                            "start_sec": float(starts_sec[u2]),
                            "end_sec": float(ends_sec[u2]),
                        },
                    ],
                }
            )

        vis_v1: Optional[List[int]] = None
        if v1 is not None:
            v1_len = v1[1] - v1[0] + 1
            vis_v1_s = next_visual
            vis_v1_e = next_visual + v1_len - 1
            next_visual += v1_len
            vis_v1 = [vis_v1_s, vis_v1_e]
            for k in range(v1_len):
                u_k = v1[0] + k
                v_k = vis_v1_s + k
                unfolded_to_visual[str(u_k)] = v_k
                visual_to_unfolded[str(v_k)] = [u_k]
                visual_measure_times.append(
                    {
                        "visual_measure": v_k,
                        "unfolded_measures": [u_k],
                        "passes": [
                            {
                                "pass_index": 1,
                                "unfolded_measure": u_k,
                                "start_sec": float(starts_sec[u_k]),
                                "end_sec": float(ends_sec[u_k]),
                            }
                        ],
                    }
                )

        vis_v2: Optional[List[int]] = None
        if v2 is not None:
            v2_len = v2[1] - v2[0] + 1
            vis_v2_s = next_visual
            vis_v2_e = next_visual + v2_len - 1
            next_visual += v2_len
            vis_v2 = [vis_v2_s, vis_v2_e]
            for k in range(v2_len):
                u_k = v2[0] + k
                v_k = vis_v2_s + k
                unfolded_to_visual[str(u_k)] = v_k
                visual_to_unfolded[str(v_k)] = [u_k]
                visual_measure_times.append(
                    {
                        "visual_measure": v_k,
                        "unfolded_measures": [u_k],
                        "passes": [
                            {
                                "pass_index": 2,
                                "unfolded_measure": u_k,
                                "start_sec": float(starts_sec[u_k]),
                                "end_sec": float(ends_sec[u_k]),
                            }
                        ],
                    }
                )

        repeats_out.append(
            {
                "unfolded_pass1": [p1_s, p1_e],
                "unfolded_pass2": [p2_s, p2_e],
                "volta1_unfolded": [v1[0], v1[1]] if v1 is not None else None,
                "volta2_unfolded": [v2[0], v2[1]] if v2 is not None else None,
                "visual_body": [vis_body_s, vis_body_e],
                "visual_volta1": vis_v1,
                "visual_volta2": vis_v2,
                "kept_pass": int(rep.kept_pass),
                "times": int(rep.times),
                "similarity": {k: round(float(val), 6) for k, val in rep.similarity.items()},
            }
        )

        # Chronological playthrough segments for audio-cursor synchronization
        timeline.append(
            {
                "pass_index": 1,
                "unfolded_measures": [p1_s, p1_e],
                "visual_measures": [vis_body_s, vis_body_e],
                "start_sec": starts_sec[p1_s],
                "end_sec": ends_sec[p1_e],
            }
        )
        if v1 is not None and vis_v1 is not None:
            timeline.append(
                {
                    "pass_index": 1,
                    "unfolded_measures": [v1[0], v1[1]],
                    "visual_measures": list(vis_v1),
                    "start_sec": starts_sec[v1[0]],
                    "end_sec": ends_sec[v1[1]],
                }
            )
        timeline.append(
            {
                "pass_index": 2,
                "unfolded_measures": [p2_s, p2_e],
                "visual_measures": [vis_body_s, vis_body_e],
                "start_sec": starts_sec[p2_s],
                "end_sec": ends_sec[p2_e],
            }
        )
        if v2 is not None and vis_v2 is not None:
            timeline.append(
                {
                    "pass_index": 2,
                    "unfolded_measures": [v2[0], v2[1]],
                    "visual_measures": list(vis_v2),
                    "start_sec": starts_sec[v2[0]],
                    "end_sec": ends_sec[v2[1]],
                }
            )

        span_last = v2[1] if v2 is not None else p2_e
        m = span_last + 1

    _flush_plain_run()

    return {
        "schema_version": REPEAT_MAP_SCHEMA_VERSION,
        "folded": bool(len(repeats_out) > 0),
        "repeats": repeats_out,
        "playthrough_timeline": timeline,
        "visual_measure_times": visual_measure_times,
        "unfolded_to_visual": unfolded_to_visual,
        "visual_to_unfolded": visual_to_unfolded,
    }


def _bar_velocity_features(
    vels_all: Sequence[float],
    vels_rh: Sequence[float],
    vels_lh: Sequence[float],
    mel_top_slots: Mapping[int, Tuple[int, float]],
    rh_top_slots: Mapping[int, Tuple[int, float]],
) -> Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]]:
    """Summarize a bar's velocity profile as `(all_mean, top25_mean, rh_mean, lh_mean, mel_top_mean, rh_top_mean)`."""
    n = len(vels_all)
    if n == 0:
        return None
    all_mean = sum(vels_all) / float(n)
    k_top = max(1, (n + 3) // 4)
    top_vals = sorted(vels_all, reverse=True)[:k_top]
    top25_mean = sum(top_vals) / float(k_top)
    rh_mean = (sum(vels_rh) / float(len(vels_rh))) if vels_rh else None
    lh_mean = (sum(vels_lh) / float(len(vels_lh))) if vels_lh else None
    mel_top_mean = (
        (sum(v for _p, v in mel_top_slots.values()) / float(len(mel_top_slots))) if mel_top_slots else None
    )
    rh_top_mean = (
        (sum(v for _p, v in rh_top_slots.values()) / float(len(rh_top_slots))) if rh_top_slots else None
    )
    return (all_mean, top25_mean, rh_mean, lh_mean, mel_top_mean, rh_top_mean)


def _bar_vel_pair_exceeds(
    f1: Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]],
    f2: Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]],
    thresh: float,
) -> bool:
    if f1 is None or f2 is None:
        return False
    if abs(f1[0] - f2[0]) >= thresh or abs(f1[1] - f2[1]) >= thresh:
        return True
    for idx in (2, 3, 4, 5):
        a, b = f1[idx], f2[idx]
        if a is not None and b is not None and abs(a - b) >= thresh:
            return True
    return False


def repeat_map_violates_velocity_contrast(
    result: ScoreResult,
    unfolded_layout: object,
    rmap: Mapping[str, object],
    max_bar_vel_diff: float = 28.0,
) -> bool:
    """Return True if any folded repeat body bar in `rmap` exceeds `max_bar_vel_diff`."""
    reps = rmap.get("repeats")
    if not rmap.get("folded") or not isinstance(reps, Sequence) or not reps:
        return False
    vels_all: Dict[int, List[float]] = defaultdict(list)
    vels_rh: Dict[int, List[float]] = defaultdict(list)
    vels_lh: Dict[int, List[float]] = defaultdict(list)
    mel_top: Dict[int, Dict[int, Tuple[int, float]]] = defaultdict(dict)
    rh_top: Dict[int, Dict[int, Tuple[int, float]]] = defaultdict(dict)
    div_per_q = float(DIVISIONS_PER_QUARTER)
    slot_scale = 4.0 / div_per_q
    for nt in result.notes:
        if nt.is_grace:
            continue
        on_d = int(nt.onset_quarter * div_per_q + 0.5)
        m_on, rel_on = unfolded_layout.div_to_measure_rel(on_d)  # type: ignore[attr-defined]
        if m_on < 1:
            continue
        slot = int(rel_on * slot_scale + 0.5)
        vf = float(nt.velocity)
        pi = int(nt.pitch)
        vels_all[m_on].append(vf)
        prev_m = mel_top[m_on].get(slot)
        if prev_m is None or pi > prev_m[0] or (pi == prev_m[0] and vf > prev_m[1]):
            mel_top[m_on][slot] = (pi, vf)
        if int(nt.staff) == 2:
            vels_lh[m_on].append(vf)
        else:
            vels_rh[m_on].append(vf)
            prev_r = rh_top[m_on].get(slot)
            if prev_r is None or pi > prev_r[0] or (pi == prev_r[0] and vf > prev_r[1]):
                rh_top[m_on][slot] = (pi, vf)
    feats_cache: Dict[
        int, Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]]
    ] = {}

    def _feat(
        bm: int,
    ) -> Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]]:
        if bm not in feats_cache:
            feats_cache[bm] = _bar_velocity_features(
                vels_all.get(bm, ()),
                vels_rh.get(bm, ()),
                vels_lh.get(bm, ()),
                mel_top.get(bm, {}),
                rh_top.get(bm, {}),
            )
        return feats_cache[bm]

    thresh = float(max_bar_vel_diff)
    for rep in reps:
        if not isinstance(rep, Mapping):
            continue
        p1 = rep.get("unfolded_pass1")
        p2 = rep.get("unfolded_pass2")
        if not (isinstance(p1, Sequence) and isinstance(p2, Sequence) and len(p1) >= 2 and len(p2) >= 2):
            continue
        s1, e1 = int(p1[0]), int(p1[1])
        s2, e2 = int(p2[0]), int(p2[1])
        span = min(e1 - s1 + 1, e2 - s2 + 1)
        for k in range(max(0, span)):
            if _bar_vel_pair_exceeds(_feat(s1 + k), _feat(s2 + k), thresh):
                return True
    return False


def detect_repeat_sections(
    result: ScoreResult,
    *,
    config: RepeatConfig = RepeatConfig(),
    arpeggiate_by_index: Optional[Mapping[int, str]] = None,
    max_bar_vel_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """Detect non-overlapping, non-nested verbatim repeat sections in an unfolded `ScoreResult`.

    Never mutates `result.notes`, `result.beat_grid`, or `result.metadata`.
    Returns a pure JSON-serializable `repeat_map` dict suitable for `ScoreResult.metadata["repeat_map"]`.
    """
    from .musicxml import (
        _build_measure_layout,
        _format_sound_tempo,
        _key_for_bar,
        _metronome_beat_unit,
        _resolve_tempo_by_measure,
        _time_sig_for_bar,
    )

    layout = _build_measure_layout(result)
    first_m = layout.first_measure
    last_m = layout.last_measure

    meta = result.metadata if isinstance(result.metadata, dict) else {}

    raw_segs = meta.get("metre_segments")
    grid_v2_obj = meta.get("beat_grid_v2")
    if (
        grid_v2_obj is None
        and hasattr(result.beat_grid, "beat_to_quarter")
        and hasattr(result.beat_grid, "metre_segments")
    ):
        grid_v2_obj = result.beat_grid
    if not raw_segs and grid_v2_obj is not None and hasattr(grid_v2_obj, "measure_time_signatures"):
        raw_segs = grid_v2_obj.measure_time_signatures()
    nominal_metre_segments: Optional[List[Tuple[int, int, TimeSignature]]] = None
    if raw_segs:
        nominal_metre_segments = []
        for item in raw_segs:
            s_b, e_b, seg_ts = item
            if isinstance(seg_ts, str):
                seg_ts = TimeSignature.parse(seg_ts)
            nominal_metre_segments.append((int(s_b), int(e_b), seg_ts))

    raw_key_segs = meta.get("key_segments")
    key_segments: Optional[List[Tuple[int, int, int, str]]] = None
    if raw_key_segs:
        key_segments = [(int(s_b), int(e_b), int(kf), str(km)) for s_b, e_b, kf, km in raw_key_segs]

    raw_tempo_segs = meta.get("tempo_segments")
    tempo_segments: Optional[List[Tuple[int, int, float]]] = None
    if raw_tempo_segs:
        tempo_segments = [(int(s_b), int(e_b), float(bpm)) for s_b, e_b, bpm in raw_tempo_segs]

    qpb_by_measure: Dict[int, float] = {
        m: layout.tempo_qpb_for(m) for m in range(first_m, last_m + 1)
    }
    tempo_by_measure = _resolve_tempo_by_measure(
        result,
        layout,
        [(m, m) for m in range(first_m, last_m + 1)],
        tempo_segments,
    )

    starts_sec, ends_sec = _compute_measure_timestamps(result, layout, qpb_by_measure)

    min_bars = max(1, int(config.min_bars))
    max_volta = max(0, int(config.max_volta_bars))

    if last_m < 2 * min_bars or not result.notes:
        return _build_repeat_map_payload([], layout, starts_sec, ends_sec)

    num_bars = last_m  # 1..num_bars

    # Step 1: Precompute structural attributes & tie crossings per measure
    is_full_bar = [False] * (num_bars + 1)
    struct_sig: List[Optional[Tuple[Any, ...]]] = [None] * (num_bars + 1)
    for m in range(1, num_bars + 1):
        ts_m: TimeSignature = layout.time_sigs[m]
        nom_ts_m: TimeSignature = _time_sig_for_bar(m - 1, result.beat_grid.time_signature, nominal_metre_segments)
        nom_divs = max(1, int(round(ts_m.quarters_per_bar * DIVISIONS_PER_QUARTER)))
        seg_nom_divs = max(1, int(round(nom_ts_m.quarters_per_bar * DIVISIONS_PER_QUARTER)))
        m_len = layout.length(m)
        is_full_bar[m] = (m_len == nom_divs) and (m_len == seg_nom_divs)

        bar_0 = m - 1
        kf_m, km_m = _key_for_bar(bar_0, result.key_fifths, result.key_mode, key_segments)
        qpb_m = qpb_by_measure[m]
        raw_tempo_m = float(max(5.0, min(1200.0, tempo_by_measure[m])))
        bpm_int = int(round(raw_tempo_m))
        beat_unit, dotted = _metronome_beat_unit(ts_m, qpb_m)
        sound_tempo = _format_sound_tempo(raw_tempo_m, qpb_m)
        struct_sig[m] = (
            ts_m.numerator,
            ts_m.denominator,
            round(qpb_m, 6),
            kf_m,
            km_m,
            beat_unit,
            dotted,
            bpm_int,
            sound_tempo,
        )

    # Prefix sums for O(1) structural validity & uniformity checks over [s, e)
    bad_bar_pref = [0] * (num_bars + 2)
    change_pref = [0] * (num_bars + 2)
    for m in range(1, num_bars + 1):
        bad_bar_pref[m + 1] = bad_bar_pref[m] + (0 if is_full_bar[m] else 1)
        changed = 1 if (m > 1 and struct_sig[m] != struct_sig[m - 1]) else 0
        change_pref[m + 1] = change_pref[m] + changed

    def _span_structurally_uniform(s: int, e: int) -> bool:
        # All bars in [s, e) are full-length and share identical TS/key/tempo signature
        if bad_bar_pref[e] - bad_bar_pref[s] > 0:
            return False
        if e - s > 1 and (change_pref[e] - change_pref[s + 1]) > 0:
            return False
        return True

    # Group non-grace attack notes per bar (1..num_bars) and detect active ties crossing barlines
    tie_crosses_before = [False] * (num_bars + 2)
    coarse_mat = np.zeros((num_bars, 48), dtype=np.float64)

    all_pitch_bars: List[Dict[int, int]] = [defaultdict(int) for _ in range(num_bars + 1)]
    rh_pitch_bars: List[Dict[int, int]] = [defaultdict(int) for _ in range(num_bars + 1)]
    lh_pitch_bars: List[Dict[int, int]] = [defaultdict(int) for _ in range(num_bars + 1)]
    po_bars: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(num_bars + 1)]
    n_all_bar = [0] * (num_bars + 1)
    n_rh_bar = [0] * (num_bars + 1)
    n_lh_bar = [0] * (num_bars + 1)
    track_vel = max_bar_vel_diff is not None
    vels_all_bar: List[List[float]] = [[] for _ in range(num_bars + 1)] if track_vel else []
    vels_rh_bar: List[List[float]] = [[] for _ in range(num_bars + 1)] if track_vel else []
    vels_lh_bar: List[List[float]] = [[] for _ in range(num_bars + 1)] if track_vel else []
    mel_top_bar: List[Dict[int, Tuple[int, float]]] = [{} for _ in range(num_bars + 1)] if track_vel else []
    rh_top_bar: List[Dict[int, Tuple[int, float]]] = [{} for _ in range(num_bars + 1)] if track_vel else []
    arp_sigs_bar: List[Dict[Tuple[int, int, str], int]] = (
        [defaultdict(int) for _ in range(num_bars + 1)] if arpeggiate_by_index is not None else []
    )

    layout_starts = layout.starts
    layout_ends = layout.ends
    total_divs = layout.total_divs
    bar_ends_list = [layout_ends[m] for m in range(first_m, num_bars + 1)]
    bar_starts_list = [layout_starts[m] for m in range(first_m, num_bars + 1)]
    bar_lens_list = [bar_ends_list[i] - bar_starts_list[i] for i in range(len(bar_ends_list))]
    div_per_q = float(DIVISIONS_PER_QUARTER)
    slot_scale = 4.0 / div_per_q

    for nt_idx, nt in enumerate(result.notes):
        if nt.is_grace:
            continue
        on_d = int(nt.onset_quarter * div_per_q + 0.5)
        if on_d < 0:
            on_d = 0
        if on_d >= total_divs:
            continue
        dur_d = int(nt.duration_quarter * div_per_q + 0.5)
        if dur_d < 1:
            dur_d = 1
        end_d = on_d + dur_d

        idx_on = bisect_right(bar_ends_list, on_d)
        m_on = first_m + idx_on
        if m_on > num_bars:
            continue

        # Check if note duration crosses into subsequent bar(s)
        if end_d > bar_ends_list[idx_on]:
            end_clamped = (end_d - 1) if end_d < total_divs else (total_divs - 1)
            m_end_clamped = first_m + bisect_right(bar_ends_list, end_clamped)
            b_lo = 1 if m_on < 0 else (m_on + 1)
            b_hi = num_bars if m_end_clamped > num_bars else m_end_clamped
            for b in range(b_lo, b_hi + 1):
                if on_d < layout_starts[b] < end_d:
                    tie_crosses_before[b] = True

        if m_on < 1:
            continue

        rel_on_d = on_d - bar_starts_list[idx_on]
        bar_len_d = bar_lens_list[idx_on] or 1
        pitch = int(nt.pitch)
        staff = int(nt.staff)
        slot = int(rel_on_d * slot_scale + 0.5)

        # Coarse 48-dim feature accumulation
        row = m_on - 1
        pc = pitch % 12
        if staff == 2:
            coarse_mat[row, 12 + pc] += 1.0
        else:
            coarse_mat[row, pc] += 1.0
        oct_bin = pitch // 12
        if oct_bin < 0:
            oct_bin = 0
        elif oct_bin > 11:
            oct_bin = 11
        coarse_mat[row, 24 + oct_bin] += 1.0
        phase_bin = (rel_on_d * 12) // bar_len_d
        if phase_bin > 11:
            phase_bin = 11
        elif phase_bin < 0:
            phase_bin = 0
        coarse_mat[row, 36 + phase_bin] += 1.0

        # Fine multisets
        n_all_bar[m_on] += 1
        if track_vel:
            vel_f = float(nt.velocity)
            vels_all_bar[m_on].append(vel_f)
            prev_m = mel_top_bar[m_on].get(slot)
            if prev_m is None or pitch > prev_m[0] or (pitch == prev_m[0] and vel_f > prev_m[1]):
                mel_top_bar[m_on][slot] = (pitch, vel_f)
            if staff == 2:
                vels_lh_bar[m_on].append(vel_f)
            else:
                vels_rh_bar[m_on].append(vel_f)
                prev_r = rh_top_bar[m_on].get(slot)
                if prev_r is None or pitch > prev_r[0] or (pitch == prev_r[0] and vel_f > prev_r[1]):
                    rh_top_bar[m_on][slot] = (pitch, vel_f)
        all_pitch_bars[m_on][pitch] += 1
        po_bars[m_on][pitch].append(slot)
        if staff == 2:
            n_lh_bar[m_on] += 1
            lh_pitch_bars[m_on][pitch] += 1
        else:
            n_rh_bar[m_on] += 1
            rh_pitch_bars[m_on][pitch] += 1
        if arpeggiate_by_index is not None:
            arp_dir = arpeggiate_by_index.get(nt_idx)
            if arp_dir in ("up", "down"):
                arp_sigs_bar[m_on][(staff, slot, arp_dir)] += 1

    # Prefix sums of note counts for O(1) pass content checks
    vel_feats_bar: List[
        Optional[Tuple[float, float, Optional[float], Optional[float], Optional[float], Optional[float]]]
    ] = (
        [
            _bar_velocity_features(
                vels_all_bar[b], vels_rh_bar[b], vels_lh_bar[b], mel_top_bar[b], rh_top_bar[b]
            )
            for b in range(num_bars + 1)
        ]
        if track_vel
        else []
    )
    pref_all = [0] * (num_bars + 2)
    pref_rh = [0] * (num_bars + 2)
    pref_lh = [0] * (num_bars + 2)
    for m in range(1, num_bars + 1):
        pref_all[m + 1] = pref_all[m] + n_all_bar[m]
        pref_rh[m + 1] = pref_rh[m] + n_rh_bar[m]
        pref_lh[m + 1] = pref_lh[m] + n_lh_bar[m]

    bar_fine: List[Optional[_BarFineData]] = [None] * (num_bars + 1)
    for m in range(1, num_bars + 1):
        bar_fine[m] = _BarFineData(
            n_all=n_all_bar[m],
            n_rh=n_rh_bar[m],
            n_lh=n_lh_bar[m],
            all_pitch=dict(all_pitch_bars[m]),
            rh_pitch=dict(rh_pitch_bars[m]),
            lh_pitch=dict(lh_pitch_bars[m]),
            po_by_pitch={p: tuple(sorted(slots)) for p, slots in po_bars[m].items()},
        )

    # L2-normalize coarse matrix & compute coarse cosine similarity matrix S = F @ F.T
    norms = np.linalg.norm(coarse_mat, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-12
    coarse_mat[nonzero] /= norms[nonzero]
    sim_mat = coarse_mat @ coarse_mat.T  # shape (num_bars, num_bars)

    # Cached pairwise fine bar metrics: (m1, m2) -> (po_f1, pitch_f1, rh_f1, lh_f1)
    pair_cache: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}

    def _pair_metrics(m1: int, m2: int) -> Tuple[float, float, float, float]:
        key = (m1, m2) if m1 <= m2 else (m2, m1)
        cached = pair_cache.get(key)
        if cached is not None:
            return cached
        f1 = bar_fine[m1]
        f2 = bar_fine[m2]
        assert f1 is not None and f2 is not None
        po_f1 = _pitch_onset_f1(f1.po_by_pitch, f1.n_all, f2.po_by_pitch, f2.n_all, tol_slots=1)
        p_f1 = _multiset_f1(f1.all_pitch, f1.n_all, f2.all_pitch, f2.n_all)
        rh_f1 = _multiset_f1(f1.rh_pitch, f1.n_rh, f2.rh_pitch, f2.n_rh)
        lh_f1 = _multiset_f1(f1.lh_pitch, f1.n_lh, f2.lh_pitch, f2.n_lh)
        val = (po_f1, p_f1, rh_f1, lh_f1)
        pair_cache[key] = val
        return val

    # Stage 1 (vectorized diagonal prefix sums) + Stage 2 (fine multi-gate verification)
    cands_by_end: Dict[int, List[_Candidate]] = defaultdict(list)

    # Since span_len = 2*L + 2*v = 2*d <= num_bars, max valid lag is num_bars // 2
    max_lag = num_bars // 2
    # Group (L, v) pairs by lag d = L + v so each diagonal prefix sum is built once
    for d in range(min_bars, max_lag + 1):
        diag_len = num_bars - d  # number of valid bar pairs (i, i + d) for 0 <= i < diag_len
        if diag_len < min_bars:
            break
        diag = np.diagonal(sim_mat, offset=d)
        diag_pref = np.empty(diag_len + 1, dtype=np.float64)
        diag_pref[0] = 0.0
        np.cumsum(diag, out=diag_pref[1:])

        for v in range(0, max_volta + 1):
            L = d - v
            if L < min_bars:
                continue
            span_len = 2 * L + 2 * v
            max_s = num_bars - span_len + 1
            if max_s < 1:
                continue

            # Vectorized Stage 1 filter across s in 1..max_s (0-based s0 in 0..max_s-1)
            s0_end = max_s
            mean_cos = (diag_pref[L : s0_end + L] - diag_pref[0:s0_end]) / float(L)
            passing_s0 = np.flatnonzero(mean_cos >= config.coarse_cosine_thresh - 1e-12)
            if passing_s0.size == 0:
                continue

            for s0 in passing_s0.tolist():
                s = s0 + 1
                span_end = s + span_len  # exclusive, <= num_bars + 1

                # Hard structural gate 1: uniform TS/key/tempo & full-length bars across [s, span_end)
                if not _span_structurally_uniform(s, span_end):
                    continue

                # Hard structural gate 2: no active tie crossing any repeat/volta boundary
                b_p1_end = s + L
                b_p2_start = s + d
                b_p2_end = s + d + L
                if (
                    tie_crosses_before[s]
                    or tie_crosses_before[b_p1_end]
                    or tie_crosses_before[b_p2_start]
                    or tie_crosses_before[b_p2_end]
                    or tie_crosses_before[span_end]
                ):
                    continue

                # Hard structural gate 3: minimum musical content in both passes
                n1 = pref_all[b_p1_end] - pref_all[s]
                n2 = pref_all[b_p2_end] - pref_all[b_p2_start]
                if (
                    n1 < config.min_total_notes_per_pass
                    or n2 < config.min_total_notes_per_pass
                    or (n1 / float(L)) < config.min_mean_notes_per_bar
                    or (n2 / float(L)) < config.min_mean_notes_per_bar
                ):
                    continue

                # Stage 2: Fine per-bar verification across k in 0..L-1
                sum_po = 0.0
                sum_p = 0.0
                sum_rh = 0.0
                sum_lh = 0.0
                min_bar_p = 1.0
                failed_bar = False
                for k in range(L):
                    if arpeggiate_by_index is not None and arp_sigs_bar[s + k] != arp_sigs_bar[b_p2_start + k]:
                        failed_bar = True
                        break
                    if max_bar_vel_diff is not None:
                        if _bar_vel_pair_exceeds(
                            vel_feats_bar[s + k], vel_feats_bar[b_p2_start + k], float(max_bar_vel_diff)
                        ):
                            failed_bar = True
                            break
                    po_f1, p_f1, rh_f1, lh_f1 = _pair_metrics(s + k, b_p2_start + k)
                    if p_f1 < config.min_bar_pitch_f1_thresh:
                        failed_bar = True
                        break
                    if p_f1 < min_bar_p:
                        min_bar_p = p_f1
                    sum_po += po_f1
                    sum_p += p_f1
                    sum_rh += rh_f1
                    sum_lh += lh_f1
                if failed_bar:
                    continue

                inv_L = 1.0 / float(L)
                mean_po = sum_po * inv_L
                mean_p = sum_p * inv_L
                mean_rh = sum_rh * inv_L
                mean_lh = sum_lh * inv_L

                if mean_po < config.pitch_onset_f1_thresh:
                    continue
                if mean_p < config.pitch_f1_thresh:
                    continue

                # Per-staff anti-accompaniment-dominance gate
                rh_mean_n = max(
                    (pref_rh[b_p1_end] - pref_rh[s]) * inv_L,
                    (pref_rh[b_p2_end] - pref_rh[b_p2_start]) * inv_L,
                )
                lh_mean_n = max(
                    (pref_lh[b_p1_end] - pref_lh[s]) * inv_L,
                    (pref_lh[b_p2_end] - pref_lh[b_p2_start]) * inv_L,
                )
                if rh_mean_n >= config.min_mean_notes_per_bar and mean_rh < config.per_staff_f1_thresh:
                    continue
                if lh_mean_n >= config.min_mean_notes_per_bar and mean_lh < config.per_staff_f1_thresh:
                    continue

                # Volta distinctness gate (when v > 0): bar j=0 itself must be distinct in both pitch
                # and pitch-onset F1 so a matching bar cannot be absorbed into a v=2 volta ending.
                if v > 0:
                    vpo_f1_0, vp_f1_0, _, _ = _pair_metrics(b_p1_end, b_p2_end)
                    if vp_f1_0 >= config.volta_distinct_f1_max or vpo_f1_0 >= config.volta_distinct_f1_max:
                        continue
                    volta_p_sum = vp_f1_0
                    for j in range(1, v):
                        _, vp_f1, _, _ = _pair_metrics(b_p1_end + j, b_p2_end + j)
                        volta_p_sum += vp_f1
                    volta_pitch_f1 = volta_p_sum / float(v)
                    if volta_pitch_f1 >= config.volta_distinct_f1_max:
                        continue

                weight = (
                    float(L) * mean_p
                    - 0.15 * float(v)
                    + (0.02 if ((s - 1) % 4 == 0) else 0.0)
                )
                sec = RepeatSection(
                    unfolded_pass1=(s, b_p1_end - 1),
                    unfolded_pass2=(b_p2_start, b_p2_end - 1),
                    volta1_unfolded=(b_p1_end, b_p1_end + v - 1) if v > 0 else None,
                    volta2_unfolded=(b_p2_end, b_p2_end + v - 1) if v > 0 else None,
                    kept_pass=1,
                    times=2,
                    similarity={
                        "pitch_onset_f1": mean_po,
                        "pitch_f1": mean_p,
                        "rh_f1": mean_rh,
                        "lh_f1": mean_lh,
                        "min_bar_f1": min_bar_p,
                    },
                )
                cands_by_end[span_end].append(
                    _Candidate(
                        start=s,
                        end=span_end,
                        length=L,
                        volta_bars=v,
                        weight=weight,
                        section=sec,
                    )
                )

    if not cands_by_end:
        return _build_repeat_map_payload([], layout, starts_sec, ends_sec)

    # Stage 3: Exact 1D weighted interval scheduling DP for non-overlapping, non-nested repeats
    dp = [0.0] * (num_bars + 2)
    choice: List[Optional[_Candidate]] = [None] * (num_bars + 2)

    def _cand_tie_key(c: _Candidate) -> Tuple[int, int, float, float, int]:
        return (
            c.length,
            -c.volta_bars,
            c.section.similarity["pitch_f1"],
            c.section.similarity["pitch_onset_f1"],
            -c.start,
        )

    for e in range(2, num_bars + 2):
        best_w = dp[e - 1]
        best_c: Optional[_Candidate] = None
        for cand in cands_by_end.get(e, ()):
            cand_w = dp[cand.start] + cand.weight
            if cand_w > best_w + 1e-12:
                best_w = cand_w
                best_c = cand
            elif abs(cand_w - best_w) <= 1e-12 and best_c is not None:
                if _cand_tie_key(cand) > _cand_tie_key(best_c):
                    best_w = cand_w
                    best_c = cand
        dp[e] = best_w
        choice[e] = best_c

    selected: List[RepeatSection] = []
    cur = num_bars + 1
    while cur > 1:
        c = choice[cur]
        if c is None:
            cur -= 1
        else:
            selected.append(c.section)
            cur = c.start
    selected.reverse()

    return _build_repeat_map_payload(selected, layout, starts_sec, ends_sec)

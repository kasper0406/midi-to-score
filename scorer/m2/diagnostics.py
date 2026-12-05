"""Milestone 2 upgraded evaluation diagnostics (octave flips, metre segments, bar-preserving placement, bootstrap CIs)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import QuantizedNote, ScoreNoteRef, TimeSignature
from .beatgrid_v2 import BeatGridV2
from .vocab import ts_to_pulse_grouping_id, ts_to_written_id


@dataclass(frozen=True)
class OctaveDiagnostics:
    """Beat-level tempo-octave occupancy and local octave flip count."""

    occ_1x: float
    occ_half: float
    occ_double: float
    occ_other: float
    local_octave_flips: int


def compute_beat_octave_diagnostics(
    ref_beats: Sequence[float],
    est_beats: Sequence[float],
) -> OctaveDiagnostics:
    """Measure beat-level rolling `est_IBI / ref_IBI` occupancy and local octave flips (persisting >=3 beats)."""
    if len(ref_beats) < 5 or len(est_beats) < 3:
        return OctaveDiagnostics(0.0, 0.0, 0.0, 1.0, 0)

    ref = np.asarray(ref_beats, dtype=np.float64)
    est = np.asarray(est_beats, dtype=np.float64)
    ref_ibis = np.diff(ref)
    est_ibis = np.diff(est)
    est_mids = 0.5 * (est[:-1] + est[1:])

    ratios = np.empty(len(ref_ibis), dtype=np.float64)
    for i in range(len(ref_ibis)):
        t_mid = 0.5 * (ref[i] + ref[i + 1])
        j = int(np.argmin(np.abs(est_mids - t_mid)))
        ratios[i] = est_ibis[j] / max(1e-4, ref_ibis[i])

    # 4-beat rolling median ratio
    buckets: List[int] = []  # 0=1x, 1=0.5x, 2=2x, 3=other
    for i in range(len(ratios)):
        lo = max(0, i - 1)
        hi = min(len(ratios), i + 3)
        r = float(np.median(ratios[lo:hi]))
        if 0.85 <= r <= 1.18:
            buckets.append(0)
        elif 0.42 <= r <= 0.59:
            buckets.append(1)
        elif 1.70 <= r <= 2.35:
            buckets.append(2)
        else:
            buckets.append(3)

    arr = np.asarray(buckets, dtype=np.int32)
    n = max(1, len(arr))

    # Count persistent bucket flips (new bucket persists >= 3 beats)
    flips = 0
    stable_bucket: Optional[int] = None
    run_val = -1
    run_len = 0
    for b in buckets:
        if b == run_val:
            run_len += 1
        else:
            run_val = b
            run_len = 1
        if run_len == 3:
            if stable_bucket is not None and stable_bucket != run_val:
                flips += 1
            stable_bucket = run_val

    return OctaveDiagnostics(
        occ_1x=float(np.mean(arr == 0)),
        occ_half=float(np.mean(arr == 1)),
        occ_double=float(np.mean(arr == 2)),
        occ_other=float(np.mean(arr == 3)),
        local_octave_flips=int(flips),
    )


@dataclass(frozen=True)
class MetreDiagnostics:
    pulse_grouping_acc: float
    written_ts_acc: float
    change_boundary_f1: Optional[float]  # None when neither ref nor pred has a mid-piece change


def compute_metre_diagnostics(
    ref_beats: Sequence[float],
    ref_time_sigs: Sequence[Tuple[float, TimeSignature, int]],
    est_grid: BeatGridV2,
) -> MetreDiagnostics:
    """Evaluate per-beat pulse-grouping accuracy, written-TS accuracy, and metre-change boundary F1."""
    if len(ref_beats) == 0 or len(ref_time_sigs) == 0:
        return MetreDiagnostics(0.0, 0.0, None)

    sorted_ref_ts = sorted(ref_time_sigs, key=lambda x: x[0])
    grp_hits = 0
    wts_hits = 0
    for t in ref_beats:
        # Reference TS active at time t
        cur_ts, cur_bpb = sorted_ref_ts[0][1], sorted_ref_ts[0][2]
        for ts_t, ts_o, bpb in sorted_ref_ts:
            if ts_t <= t + 1e-3:
                cur_ts, cur_bpb = ts_o, bpb
            else:
                break
        ref_g = ts_to_pulse_grouping_id(cur_ts, annotated_bpb=cur_bpb)
        ref_w = ts_to_written_id(cur_ts)

        _, _, est_seg, _ = est_grid.sec_to_bar_and_beat(t)
        if est_seg.pulse_grouping_id == ref_g:
            grp_hits += 1
        if est_seg.written_ts_id == ref_w:
            wts_hits += 1

    # Change boundaries (t > first segment)
    ref_chg = [x[0] for x in sorted_ref_ts[1:]]
    est_chg: List[float] = []
    dbs = est_grid.downbeats_sec
    for seg in est_grid.metre_segments[1:]:
        if 0 <= seg.start_bar < len(dbs):
            est_chg.append(dbs[seg.start_bar])

    if not ref_chg and not est_chg:
        chg_f1: Optional[float] = None
    elif not ref_chg or not est_chg:
        chg_f1 = 0.0
    else:
        med_ibi = float(np.median(np.diff(ref_beats))) if len(ref_beats) > 1 else 0.5
        tol = 0.5 * med_ibi
        used = set()
        hits = 0
        for rc in ref_chg:
            best_j = -1
            best_d = tol + 1.0
            for j, ec in enumerate(est_chg):
                if j in used:
                    continue
                d = abs(ec - rc)
                if d <= tol and d < best_d:
                    best_d = d
                    best_j = j
            if best_j >= 0:
                used.add(best_j)
                hits += 1
        prec = hits / len(est_chg)
        rec = hits / len(ref_chg)
        chg_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return MetreDiagnostics(
        pulse_grouping_acc=grp_hits / len(ref_beats),
        written_ts_acc=wts_hits / len(ref_beats),
        change_boundary_f1=chg_f1,
    )


def compute_bar_preserving_placement_acc(
    matched_pairs: Sequence[Tuple[QuantizedNote, ScoreNoteRef]],
    ref_quarters_per_bar: float,
    ref_quarters_per_beat: float,
    *,
    tol_beats: float = 0.065,
    oracle_grid: Optional[BeatGridV2] = None,
    ref_q_shift: float = 0.0,
) -> float:
    """Bar-preserving strict rhythmic placement aligned once at piece start (catches bar-drift!)."""
    if not matched_pairs:
        return 0.0
    qpb_bar = max(0.5, float(ref_quarters_per_bar))
    qpb = max(0.25, float(ref_quarters_per_beat))

    ordered = sorted(matched_pairs, key=lambda p: p[1].onset_quarter)
    ref_positions: List[Tuple[int, float]] = []
    if oracle_grid is not None and oracle_grid.beats_sec:
        for _est, ref in ordered:
            ref_b = oracle_grid.quarter_to_beat(ref.onset_quarter - ref_q_shift)
            rb, rbib, _seg = oracle_grid.beat_to_bar_and_beat(ref_b)
            ref_positions.append((rb, rbib))
    else:
        for _est, ref in ordered:
            rb = 1 + int(math.floor((ref.onset_quarter + 1e-4) / qpb_bar))
            rbib = (ref.onset_quarter - (rb - 1) * qpb_bar) / qpb
            ref_positions.append((rb, rbib))

    # Align piece once using median integer bar offset across first 16 matched notes
    n_samp = min(16, len(ordered))
    bar_diffs = [
        int(round(ordered[i][0].measure - ref_positions[i][0]))
        for i in range(n_samp)
    ]
    bar_shift = int(round(float(np.median(bar_diffs)))) if bar_diffs else 0

    hits = 0
    for (est, _ref), (ref_bar, ref_bib) in zip(ordered, ref_positions):
        if (est.measure - bar_shift) == ref_bar and abs(est.beat_in_measure - ref_bib) <= tol_beats:
            hits += 1
    return hits / len(ordered)


def work_level_bootstrap_ci(
    work_ids: Sequence[str],
    values: Sequence[float],
    *,
    num_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute `(mean, ci_low_95, ci_high_95)` resampling over canonical works (not correlated performances)."""
    by_work: Dict[str, List[float]] = {}
    for wid, val in zip(work_ids, values):
        if val is not None and not math.isnan(float(val)):
            by_work.setdefault(wid, []).append(float(val))
    if not by_work:
        return 0.0, 0.0, 0.0

    work_keys = sorted(by_work.keys())
    work_arrays = [np.asarray(by_work[k], dtype=np.float64) for k in work_keys]
    all_vals = np.concatenate(work_arrays)
    point_mean = float(np.mean(all_vals))

    rng = np.random.default_rng(seed)
    n_w = len(work_arrays)
    boot_means = np.empty(num_boot, dtype=np.float64)
    for b in range(num_boot):
        idxs = rng.integers(0, n_w, size=n_w)
        samp = np.concatenate([work_arrays[i] for i in idxs])
        boot_means[b] = float(np.mean(samp))

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return point_mean, float(lo), float(hi)

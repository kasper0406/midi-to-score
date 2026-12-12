"""Milestone 2 upgraded evaluation diagnostics (octave flips, metre segments, bar-preserving placement, bootstrap CIs)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..types import QuantizedNote, ScoreNoteRef, ScoreResult, TimeSignature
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


TEMPO_OCTAVE_LABELS: Tuple[str, ...] = ("correct", "half", "double", "third", "triple", "other")


def classify_tempo_octave(ref_bpm: float, est_bpm: float) -> str:
    """Classify `est_bpm / ref_bpm` into discrete tempo-octave buckets (`correct/half/double/third/triple/other`)."""
    r_ref = float(ref_bpm)
    r_est = float(est_bpm)
    if not (math.isfinite(r_ref) and math.isfinite(r_est) and r_ref > 1e-6 and r_est > 1e-6):
        return "other"
    ratio = r_est / r_ref
    if 0.85 <= ratio <= 1.18:
        return "correct"
    if 0.42 <= ratio <= 0.59:
        return "half"
    if 1.70 <= ratio <= 2.35:
        return "double"
    if 0.28 <= ratio <= 0.395:
        return "third"
    if 2.55 <= ratio <= 3.54:
        return "triple"
    return "other"


def classify_piece_tempo_octave(
    ref_beats: Sequence[float],
    est_beats: Sequence[float],
) -> Tuple[str, Optional[float]]:
    """Classify whole-piece beat-rate accuracy `(label, est_bpm_over_ref_bpm)` from beat timestamps."""
    if len(ref_beats) < 2 or len(est_beats) < 2:
        return "other", None
    ref_ibis = np.diff(np.asarray(ref_beats, dtype=np.float64))
    est_ibis = np.diff(np.asarray(est_beats, dtype=np.float64))
    ref_good = ref_ibis[np.isfinite(ref_ibis) & (ref_ibis > 1e-3)]
    est_good = est_ibis[np.isfinite(est_ibis) & (est_ibis > 1e-3)]
    if ref_good.size == 0 or est_good.size == 0:
        return "other", None
    med_ref_ibi = float(np.median(ref_good))
    med_est_ibi = float(np.median(est_good))
    ref_bpm = 60.0 / max(1e-6, med_ref_ibi)
    est_bpm = 60.0 / max(1e-6, med_est_ibi)
    ratio = est_bpm / ref_bpm
    return classify_tempo_octave(ref_bpm, est_bpm), float(ratio)


def summarize_tempo_octave_breakdown(labels: Sequence[str]) -> Dict[str, object]:
    """Aggregate piece-level tempo-octave classifications into exact counts and fractions."""
    counts: Dict[str, int] = {k: 0 for k in TEMPO_OCTAVE_LABELS}
    for lbl in labels:
        counts[lbl if lbl in counts else "other"] += 1
    total = len(labels)
    fractions = {k: (counts[k] / total if total > 0 else 0.0) for k in TEMPO_OCTAVE_LABELS}
    return {"total": total, "counts": counts, "fractions": fractions}


def build_beat_level_confidence(
    grid: BeatGridV2,
    octave_probs: np.ndarray,
    *,
    measure_map: Optional[Sequence[Mapping[str, object]]] = None,
) -> Dict[str, object]:
    """Summarize BeatMetre `[N_beats, 3]` `[p_half, p_1x, p_double]` probabilities overall, per section, and per bar."""
    probs = np.asarray(octave_probs, dtype=np.float64)
    n_b = len(grid.beats_sec)
    if probs.ndim != 2 or probs.shape[1] < 3 or len(probs) == 0 or n_b == 0:
        return {
            "overall": {
                "p_half": 0.0,
                "p_1x": 1.0,
                "p_double": 0.0,
                "predicted_class": "1x",
                "suggested_beat_scale": 1.0,
            },
            "sections": [],
            "bars": [],
        }

    n_use = min(n_b, len(probs))
    probs = probs[:n_use, :3]

    def _summarize_slice(arr: np.ndarray) -> Dict[str, object]:
        mean_p = np.mean(arr, axis=0)
        tot = float(np.sum(mean_p))
        if tot > 0.0 and math.isfinite(tot):
            mean_p = mean_p / tot
        else:
            mean_p = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        p_h = float(mean_p[0])
        p_1 = float(mean_p[1])
        p_d = float(mean_p[2])
        if p_1 >= p_h and p_1 >= p_d:
            cls_name, scale = "1x", 1.0
        elif p_h >= p_d:
            cls_name, scale = "0.5x", 2.0
        else:
            cls_name, scale = "2x", 0.5
        return {
            "p_half": round(p_h, 4),
            "p_1x": round(p_1, 4),
            "p_double": round(p_d, 4),
            "predicted_class": cls_name,
            "suggested_beat_scale": float(scale),
        }

    # Group beat indices over half-open exported measure intervals when available
    # so closing terminal downbeats at `end_beat` never create a phantom extra bar.
    by_measure: Dict[int, List[int]] = {}
    by_seg: Dict[int, List[int]] = {}
    seg_measures: Dict[int, List[int]] = {}
    used_beats: List[int] = []

    if measure_map:
        m_rows = sorted(
            measure_map,
            key=lambda r: (float(r["start_beat"]), int(r["measure"])),
        )
        m_ptr = 0
        for bi in range(n_use):
            bf = float(bi)
            while m_ptr < len(m_rows) and bf >= float(m_rows[m_ptr]["end_beat"]) - 1e-6:
                m_ptr += 1
            if m_ptr >= len(m_rows):
                continue
            row_m = m_rows[m_ptr]
            if bf < float(row_m["start_beat"]) - 1e-6:
                continue
            meas = int(row_m["measure"])
            si = int(grid._beat_seg[bi]) if hasattr(grid, "_beat_seg") and bi < len(grid._beat_seg) else 0
            by_measure.setdefault(meas, []).append(bi)
            by_seg.setdefault(si, []).append(bi)
            seg_measures.setdefault(si, []).append(meas)
            used_beats.append(bi)
    else:
        db_set = {int(i) for i in getattr(grid, "downbeat_indices", ()) if 0 <= int(i) < n_b}
        for bi in range(n_use):
            if n_b >= 2 and bi == n_b - 1 and bi in db_set:
                continue
            meas = int(grid._beat_bar[bi]) if hasattr(grid, "_beat_bar") and bi < len(grid._beat_bar) else 1
            si = int(grid._beat_seg[bi]) if hasattr(grid, "_beat_seg") and bi < len(grid._beat_seg) else 0
            by_measure.setdefault(meas, []).append(bi)
            by_seg.setdefault(si, []).append(bi)
            seg_measures.setdefault(si, []).append(meas)
            used_beats.append(bi)

    overall = _summarize_slice(probs[used_beats] if used_beats else probs)

    bars: List[Dict[str, object]] = []
    for meas in sorted(by_measure.keys()):
        b_info = _summarize_slice(probs[by_measure[meas]])
        bars.append({"measure": int(meas), **b_info})

    sections: List[Dict[str, object]] = []
    n_segs = len(grid.metre_segments)
    for si in sorted(by_seg.keys()):
        seg = grid.metre_segments[si] if si < n_segs else grid.segment_at_beat(by_seg[si][0])
        s_info = _summarize_slice(probs[by_seg[si]])
        ms_list = seg_measures[si]
        ambiguous = bool(
            float(s_info["p_1x"]) < 0.65 or max(float(s_info["p_half"]), float(s_info["p_double"])) > 0.30
        )
        sections.append(
            {
                "start_measure": int(min(ms_list)),
                "end_measure": int(max(ms_list)),
                "start_bar_0based": int(seg.start_bar),
                "end_bar_0based": int(seg.end_bar),
                "time_signature": seg.time_signature.label,
                "ambiguous": ambiguous,
                **s_info,
            }
        )

    return {
        "overall": overall,
        "sections": sections,
        "bars": bars,
    }


def compute_repeat_writing_inconsistency(
    res: ScoreResult,
    *,
    window_bars: int = 2,
    ioi_tol_quarters: float = 0.05,
    figure_len: int = 4,
) -> Dict[str, object]:
    """Measure how often repeated 4-attack figures within 2 bars are written inconsistently per staff.

    Compares displayed octave (notation octave + clef + post-decoding 8va/8vb shift), pre-export
    `qn.voice` assignment on `ScoreResult.notes`, and bar-relative onset offset across nearby
    occurrences sharing identical sounding pitches and IOIs. (Export-time unequal-duration chord
    voice splitting during XML serialization is not included.)
    """
    from collections import defaultdict

    from ..musicxml import _build_measure_layout, _parse_clef_segments_metadata, estimate_clef_segments
    from ..ottava import _clef_for_bar, estimate_ottava_spans, resolve_note_ottava_probs
    from ..quantize import DIVISIONS_PER_QUARTER

    layout = _build_measure_layout(res)
    first_m = int(layout.first_measure)
    last_m = int(layout.last_measure)
    total_start = int(layout.starts[first_m]) if last_m >= first_m else 0
    total_divs = int(layout.total_divs)

    if not res.notes or last_m < first_m or total_divs <= total_start:
        return {
            "total_figures": 0,
            "total_repeated_figures": 0,
            "octave_inconsistent": 0,
            "voice_inconsistent": 0,
            "bar_pos_inconsistent": 0,
            "any_inconsistent": 0,
            "octave_inconsistent_rate": 0.0,
            "voice_inconsistent_rate": 0.0,
            "bar_pos_inconsistent_rate": 0.0,
            "any_inconsistent_rate": 0.0,
        }

    meta = res.metadata if isinstance(res.metadata, dict) else {}
    explicit_clefs = _parse_clef_segments_metadata(meta.get("clef_segments"), last_m)
    auto_clefs = estimate_clef_segments(res.notes, layout=layout) if len(explicit_clefs) < 2 else {}
    clef_segs: Dict[int, List[Tuple[int, int, str]]] = {}
    for st in (1, 2):
        if st in explicit_clefs:
            clef_segs[st] = explicit_clefs[st]
        elif st in auto_clefs:
            clef_segs[st] = auto_clefs[st]
        else:
            clef_segs[st] = [(0, max(1, last_m), "treble" if st == 1 else "bass")]

    eff_ottava_probs = resolve_note_ottava_probs(res)
    ottava_spans = estimate_ottava_spans(
        res.notes,
        clef_segs,
        layout,
        note_ottava_probs=eff_ottava_probs,
    )
    ott_intervals_by_staff: Dict[int, List[Tuple[int, int, int]]] = {1: [], 2: []}
    for sp in ottava_spans:
        s_d = int(layout.starts[int(sp.start_measure)]) + int(sp.start_div)
        e_d = int(layout.starts[int(sp.end_measure)]) + int(sp.end_div)
        shift_oct = -1 if sp.shift_type == "down" else 1
        ott_intervals_by_staff.setdefault(int(sp.staff), []).append((s_d, e_d, shift_oct))

    attacks_raw: Dict[int, Dict[int, List[Tuple[int, int, int]]]] = {1: defaultdict(list), 2: defaultdict(list)}
    for qn in res.notes:
        if getattr(qn, "is_grace", False):
            continue
        st = int(qn.staff)
        if st not in (1, 2):
            continue
        on_d = max(total_start, min(total_divs - 1, int(round(float(qn.onset_quarter) * DIVISIONS_PER_QUARTER))))
        ott_shift = 0
        for s_d, e_d, sh in ott_intervals_by_staff.get(st, ()):
            if s_d <= on_d < e_d:
                ott_shift = sh
                break
        disp_oct = int(getattr(qn, "octave", 4)) + ott_shift
        attacks_raw[st][on_d].append((int(qn.pitch), disp_oct, int(qn.voice)))

    tol_divs = max(0, int(round(float(ioi_tol_quarters) * DIVISIONS_PER_QUARTER)))
    fig_k = max(2, int(figure_len))
    win_bars = max(0, int(window_bars))

    total_figures = 0
    total_repeated = 0
    oct_inc = 0
    voice_inc = 0
    pos_inc = 0
    any_inc = 0

    for st in (1, 2):
        on_ticks = sorted(attacks_raw[st].keys())
        if len(on_ticks) < fig_k:
            continue

        attacks = []
        for on_d in on_ticks:
            m_i, rel_i = layout.div_to_measure_rel(on_d)
            clef_i = _clef_for_bar(max(0, int(m_i) - 1), "treble" if st == 1 else "bass", clef_segs[st])
            grp = sorted(attacks_raw[st][on_d])
            p_tup = tuple(x[0] for x in grp)
            o_tup = tuple((x[1], clef_i) for x in grp)
            v_tup = tuple(x[2] for x in grp)
            attacks.append((on_d, int(m_i), int(rel_i), p_tup, o_tup, v_tup))

        seen_by_pitches: Dict[tuple, List[Tuple[int, int, Tuple[int, ...], tuple, tuple, tuple]]] = defaultdict(list)
        for idx in range(len(attacks) - fig_k + 1):
            window = attacks[idx : idx + fig_k]
            start_m = window[0][1]
            p_key = tuple(a[3] for a in window)
            iois = tuple(window[k + 1][0] - window[k][0] for k in range(fig_k - 1))
            oct_key = tuple(a[4] for a in window)
            voice_key = tuple(a[5] for a in window)
            pos_key = tuple(a[2] for a in window)
            total_figures += 1

            prev_list = seen_by_pitches.get(p_key)
            if prev_list:
                matches = []
                for p_idx, p_m, p_iois, p_o, p_v, p_pos in reversed(prev_list):
                    bar_dist = start_m - p_m
                    if bar_dist > win_bars:
                        break
                    if (
                        p_idx + fig_k <= idx
                        and bar_dist >= 0
                        and all(abs(d1 - d2) <= tol_divs for d1, d2 in zip(iois, p_iois))
                    ):
                        matches.append((p_o, p_v, p_pos))
                if matches:
                    total_repeated += 1
                    has_oct = any(p_o == oct_key for p_o, _p_v, _p_pos in matches)
                    has_voice = any(p_v == voice_key for _p_o, p_v, _p_pos in matches)
                    has_pos = any(p_pos == pos_key for _p_o, _p_v, p_pos in matches)
                    has_all = any(
                        p_o == oct_key and p_v == voice_key and p_pos == pos_key
                        for p_o, p_v, p_pos in matches
                    )
                    if not has_oct:
                        oct_inc += 1
                    if not has_voice:
                        voice_inc += 1
                    if not has_pos:
                        pos_inc += 1
                    if not has_all:
                        any_inc += 1

            seen_by_pitches[p_key].append((idx, start_m, iois, oct_key, voice_key, pos_key))

    denom = float(total_repeated) if total_repeated > 0 else 1.0
    return {
        "total_figures": int(total_figures),
        "total_repeated_figures": int(total_repeated),
        "octave_inconsistent": int(oct_inc),
        "voice_inconsistent": int(voice_inc),
        "bar_pos_inconsistent": int(pos_inc),
        "any_inconsistent": int(any_inc),
        "octave_inconsistent_rate": float(oct_inc / denom) if total_repeated > 0 else 0.0,
        "voice_inconsistent_rate": float(voice_inc / denom) if total_repeated > 0 else 0.0,
        "bar_pos_inconsistent_rate": float(pos_inc / denom) if total_repeated > 0 else 0.0,
        "any_inconsistent_rate": float(any_inc / denom) if total_repeated > 0 else 0.0,
    }

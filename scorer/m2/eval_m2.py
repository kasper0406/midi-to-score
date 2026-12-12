"""End-to-end Milestone 2 evaluation harness on the exact 120 held-out (n)ASAP pieces + phone-mic examples.

Evaluates:
  - Full M2 pipeline: Flax NNX Model 1 -> Semi-Markov Reconciler -> BeatGridV2 -> Flax NNX Model 2
    -> Deterministic Key/ps13/MusicXML.
  - Reports ALL Milestone 1 metrics (Beat F1, CMLt, AMLt, DB F1, TS Exact/BPB, Key, Onset Sub-beat,
    Onset IOI, Duration Strict/Scale-inv/Dry/Pedal, Staff, Spelling, Voice, MUSTER-proxy MeanER)
    PLUS the 3 Milestone 2 diagnostics (beat-level octave occupancy & flips, metre-segment grouping/
    written-TS/change-boundary F1, bar-preserving strict placement) and work-level 95% bootstrap CIs.
  - Also evaluates Model 2 on oracle BeatGridV2 (proving Model 2 beats M1 rules on duration/staff/voice)
    and Model 1 + Reconciler paired with M1 rule-based quantizer (isolating Model 1 vs Model 2 gains).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..asap_loader import (
    list_asap_entries,
    load_annotations_json,
    load_asap_piece,
)
from ..eval import (
    PieceEvalRecord,
    aggregate_records,
    build_summary_report,
    evaluate_score_result,
    format_markdown_summary,
    select_and_export_examples,
)
from ..musicxml import build_measure_map, estimate_tempo_segments
from ..pitch import (
    estimate_key_segments,
    estimate_key_signature,
    fix_simultaneous_augmented_unisons,
    key_fifths_for_notes,
    spell_pitches_ps13,
)
from ..quantize import quantize_notes, simplify_pedals
from ..silence import (
    DEFAULT_LEAD_MARGIN_SEC,
    DEFAULT_TAIL_MARGIN_SEC,
    restore_score_timestamps,
    sanitize_note_events,
    sanitize_pedal_intervals,
    trim_performance_silence,
)
from ..staff import assign_staves
from ..transcribe import AudioTranscriber, load_cached_transcription
from ..types import AsapPiece, NoteEvent, PedalInterval, ScoreResult
from ..voices import assign_voices_in_staves
from .beat_metre_nnx import (
    _m1_timeline_origin_sec,
    load_beat_metre_checkpoint,
    predict_beat_metre,
    refine_grid_with_beat_metre,
    score_candidate_grid_with_beat_metre,
)
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock, shift_user_locks
from .diagnostics import (
    build_beat_level_confidence,
    classify_piece_tempo_octave,
    compute_bar_preserving_placement_acc,
    compute_beat_octave_diagnostics,
    compute_metre_diagnostics,
    summarize_tempo_octave_breakdown,
    work_level_bootstrap_ci,
)
from .features import encode_piece_frames
from .reconciler import (
    ReconcilerConfig,
    _respects_user_locks,
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    reconcile_beats_topk,
    score_beatgrid_under_emissions,
)
from .rerank import (
    RerankConfig,
    beat_sequence_key,
    make_model2_scorer_fn,
    rerank_beatgrids_with_model2,
)
from .splits import canonical_work_id
from .train_model1 import load_model1_checkpoint, predict_piece_model1
from .train_model2 import (
    build_oracle_beatgrid_v2,
    decode_piece_with_model2,
    load_model2_checkpoint,
)
from .vocab import (
    FRAME_HOP_SEC,
    M1_INPUT_DIM_V7,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_DEFAULT_GROUPING,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    compatible_written_ts_ids,
    written_ts_quarters_per_beat,
)


def _resolve_reconciler_config(
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]],
    model1_extra: Optional[dict],
) -> ReconcilerConfig:
    """Resolve explicit or calibrated `ReconcilerConfig`, filtering unknown fields safely."""
    if isinstance(reconciler_cfg, ReconcilerConfig):
        return reconciler_cfg
    valid_fields = set(ReconcilerConfig.__dataclass_fields__.keys())
    if isinstance(reconciler_cfg, Mapping):
        return ReconcilerConfig(**{k: v for k, v in reconciler_cfg.items() if k in valid_fields})
    cal_raw = model1_extra.get("calibration") if isinstance(model1_extra, Mapping) else None
    cal = cal_raw if isinstance(cal_raw, Mapping) else {}
    rc_dict = cal.get("reconciler_config")
    if isinstance(rc_dict, Mapping):
        return ReconcilerConfig(**{k: v for k, v in rc_dict.items() if k in valid_fields})
    return ReconcilerConfig()


def _resolve_rerank_config(
    rerank_cfg: Optional[Union[RerankConfig, Mapping[str, Any]]],
) -> RerankConfig:
    """Resolve `RerankConfig` from dataclass, mapping, or default."""
    if isinstance(rerank_cfg, RerankConfig):
        return rerank_cfg
    if isinstance(rerank_cfg, Mapping):
        valid_fields = set(RerankConfig.__dataclass_fields__.keys())
        return RerankConfig(**{k: v for k, v in rerank_cfg.items() if k in valid_fields})
    return RerankConfig()


def _shift_events_by_origin(
    ordered_notes: List[NoteEvent],
    ordered_pedals: List[PedalInterval],
    origin_sec: float,
    *,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
) -> Tuple[List[NoteEvent], List[PedalInterval]]:
    """Shift and tail-clip sanitized notes/pedals relative to `origin_sec`, matching `trim_performance_silence`."""
    d = float(origin_sec)
    if not math.isfinite(d) or d < 0.0:
        d = 0.0
    tail_m = max(0.0, float(tail_margin_sec))

    if d == 0.0:
        shifted_notes = ordered_notes
    else:
        shifted_notes = [
            NoteEvent(
                onset_sec=max(0.0, float(round(n.onset_sec - d, 12))),
                offset_sec=max(0.0, float(round(n.offset_sec - d, 12))),
                pitch=n.pitch,
                velocity=n.velocity,
                note_id=n.note_id,
            )
            for n in ordered_notes
        ]

    if not ordered_notes:
        return shifted_notes, []

    last_offset = max(max(n.onset_sec, n.offset_sec) for n in ordered_notes)
    span_start = d
    span_end = last_offset + tail_m
    active_dur = max(0.0, float(round(span_end - span_start, 12)))

    shifted_pedals: List[PedalInterval] = []
    for p in ordered_pedals:
        if not (math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec)):
            continue
        if p.offset_sec <= span_start or p.onset_sec >= span_end:
            continue
        if d == 0.0:
            c_on = max(0.0, float(p.onset_sec))
            c_off = min(active_dur, float(p.offset_sec))
        else:
            c_on = max(0.0, float(round(p.onset_sec - d, 12)))
            c_off = min(active_dur, float(round(p.offset_sec - d, 12)))
        if c_off <= c_on + 1e-4:
            continue
        shifted_pedals.append(PedalInterval(onset_sec=c_on, offset_sec=c_off, value=p.value))
    return shifted_notes, shifted_pedals


def _build_short_piece_fallback_grid(
    work_notes: Sequence[NoteEvent],
    work_locks: Sequence[UserOverrideLock],
    *,
    debug: Optional[Dict[str, Any]] = None,
) -> BeatGridV2:
    """Build a lock-consistent fallback BeatGridV2 when an ultra-short piece yields <20 frames."""
    t_start = float(work_notes[0].onset_sec)
    t_end = max(t_start + 0.5, max(float(n.offset_sec) for n in work_notes))

    grp_locks: List[Tuple[float, float, int]] = []
    wts_locks: List[Tuple[float, float, int]] = []
    tempo_locks: List[Tuple[float, float, float]] = []
    raw_anchors: List[Tuple[float, bool]] = []

    for lk in work_locks:
        if lk.kind in ("downbeat", "beat"):
            raw_anchors.append((float(lk.time_sec), lk.kind == "downbeat"))
        elif lk.kind == "grouping" and lk.value is not None:
            g_id = int(lk.value)
            if not (0 <= g_id < len(PULSE_GROUPING_BEATS_PER_BAR)):
                raise ValueError(f"Invalid grouping lock value={lk.value!r} in short-piece fallback.")
            t0 = float(lk.time_sec)
            t1 = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            grp_locks.append((t0, t1, g_id))
        elif lk.kind == "written_ts" and lk.value is not None:
            w_id = int(lk.value)
            if not (0 <= w_id < len(WRITTEN_TS_NAMES)):
                raise ValueError(f"Invalid written_ts lock value={lk.value!r} in short-piece fallback.")
            t0 = float(lk.time_sec)
            t1 = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            wts_locks.append((t0, t1, w_id))
        elif lk.kind == "tempo_scale" and lk.value is not None:
            sc_val = float(lk.value)
            if not math.isfinite(sc_val) or sc_val <= 0.0:
                raise ValueError(f"Invalid tempo_scale lock value={lk.value!r} in short-piece fallback.")
            t0 = float(lk.time_sec)
            t1 = float(lk.end_time_sec) if lk.end_time_sec is not None else 1e9
            tempo_locks.append((t0, t1, sc_val))

    for i in range(len(grp_locks)):
        for j in range(i + 1, len(grp_locks)):
            a0, a1, ga = grp_locks[i]
            b0, b1, gb = grp_locks[j]
            if ga != gb and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping grouping locks ({ga} vs {gb}) in short-piece fallback.")
    for i in range(len(wts_locks)):
        for j in range(i + 1, len(wts_locks)):
            a0, a1, wa = wts_locks[i]
            b0, b1, wb = wts_locks[j]
            if wa != wb and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping written_ts locks ({wa} vs {wb}) in short-piece fallback.")
    for i in range(len(tempo_locks)):
        for j in range(i + 1, len(tempo_locks)):
            a0, a1, sa = tempo_locks[i]
            b0, b1, sb = tempo_locks[j]
            if abs(sa - sb) > 1e-6 and max(a0, b0) < min(a1, b1) - 1e-6:
                raise ValueError(f"Conflicting overlapping tempo_scale locks ({sa} vs {sb}) in short-piece fallback.")
    for g0, g1, g_id in grp_locks:
        compat = compatible_written_ts_ids(g_id)
        for w0, w1, w_id in wts_locks:
            if max(g0, w0) < min(g1, w1) - 1e-6 and w_id not in compat:
                raise ValueError(
                    f"Incompatible overlapping grouping={g_id} and written_ts={WRITTEN_TS_NAMES[w_id]} locks "
                    "in short-piece fallback."
                )

    def _step_at_time(t_q: float) -> float:
        for a0, a1, sc_val in tempo_locks:
            if a0 - 1e-6 <= t_q < a1 - 1e-6:
                sc = max(0.25, min(4.0, float(sc_val)))
                return max(0.08, min(2.0, 0.5 / sc))
        return 0.5

    def _best_interval_match(locks_list: Sequence[Tuple[float, float, int]], t_lo: float, t_hi: float) -> Optional[int]:
        hi_eff = max(t_hi, t_lo + 1e-3)
        best_val: Optional[int] = None
        best_ov = 0.0
        for a0, a1, val in locks_list:
            ov = min(a1, hi_eff) - max(a0, t_lo)
            if ov > 1e-6 and ov > best_ov + 1e-9:
                best_ov = ov
                best_val = val
        return best_val

    def _resolve_bar_metre(bar_start: float, bar_end: float, span_beats: Optional[int] = None) -> Tuple[int, int]:
        g_match = _best_interval_match(grp_locks, bar_start, bar_end)
        w_match = _best_interval_match(wts_locks, bar_start, bar_end)
        if g_match is not None:
            compat = compatible_written_ts_ids(g_match)
            if w_match is not None and w_match not in compat:
                raise ValueError(f"Incompatible grouping={g_match} and written_ts={w_match} on [{bar_start:.3f}s, {bar_end:.3f}s).")
            return g_match, (w_match if w_match is not None else compat[0])
        if w_match is not None:
            w_name = WRITTEN_TS_NAMES[w_match]
            if span_beats is not None:
                for g_cand in range(len(PULSE_GROUPING_BEATS_PER_BAR)):
                    if int(PULSE_GROUPING_BEATS_PER_BAR[g_cand]) == span_beats and w_match in compatible_written_ts_ids(g_cand):
                        return g_cand, w_match
            def_g = WRITTEN_TS_DEFAULT_GROUPING.get(w_name, "4-sim")
            return PULSE_GROUPING_TO_ID[def_g], w_match
        if span_beats is not None:
            bpb_to_g = {1: "1-sim", 2: "2-sim", 3: "3-sim", 4: "4-sim", 5: "5-sim"}
            if span_beats in bpb_to_g:
                g_sp = PULSE_GROUPING_TO_ID[bpb_to_g[span_beats]]
                return g_sp, compatible_written_ts_ids(g_sp)[0]
        return PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"]

    def _explicit_bpb_for_interval(t_lo: float, t_hi: float) -> Optional[int]:
        g_m = _best_interval_match(grp_locks, t_lo, t_hi)
        w_m = _best_interval_match(wts_locks, t_lo, t_hi)
        if g_m is None and w_m is None:
            return None
        g_res, _ = _resolve_bar_metre(t_lo, t_hi)
        return max(1, int(PULSE_GROUPING_BEATS_PER_BAR[g_res]))

    # Merge beat/downbeat anchors within 20ms; reject infeasible tighter spacing (<80ms)
    raw_anchors.sort(key=lambda x: x[0])
    anchors: List[Tuple[float, bool]] = []
    for t_a, is_db in raw_anchors:
        if not anchors:
            anchors.append((t_a, is_db))
            continue
        dt = t_a - anchors[-1][0]
        if dt <= 0.02 + 1e-9:
            prev_t, prev_db = anchors[-1]
            anchors[-1] = (t_a if (is_db and not prev_db) else prev_t, prev_db or is_db)
        elif dt < 0.08 - 1e-9:
            raise ValueError(
                f"Infeasible beat/downbeat locks at {anchors[-1][0]:.3f}s and {t_a:.3f}s (<80 ms spacing)."
            )
        else:
            anchors.append((t_a, is_db))

    if not anchors:
        fb_beats: List[float] = []
        cur_t = t_start
        while cur_t < t_end + 1e-9 or len(fb_beats) < 2:
            fb_beats.append(float(round(cur_t, 12)))
            cur_t += _step_at_time(cur_t)
        fb_dbs: List[int] = []
        cur_db = 0
        while cur_db < len(fb_beats):
            fb_dbs.append(cur_db)
            bar_s = fb_beats[cur_db]
            probe_step = _step_at_time(bar_s)
            bpb = _explicit_bpb_for_interval(bar_s, bar_s + 4.0 * probe_step) or 4
            cur_db += max(1, bpb)
    else:
        fb_beats = []
        locked_db_indices: List[int] = []

        t_first = anchors[0][0]
        step_pre0 = _step_at_time(max(0.0, t_first - 1e-3))
        if t_first > t_start + 0.5 * step_pre0:
            pre_ts: List[float] = []
            cur_t = t_first - step_pre0
            while cur_t >= max(0.0, t_start - 0.1 * step_pre0):
                pre_ts.append(float(round(cur_t, 12)))
                step_p = _step_at_time(max(0.0, cur_t - 1e-3))
                cur_t -= step_p
            pre_ts.reverse()
            fb_beats.extend(pre_ts)

        def _append_unconstrained_span(t_a: float, t_b: float) -> None:
            gap = t_b - t_a
            step_loc = _step_at_time(0.5 * (t_a + t_b))
            if gap > 1.5 * step_loc:
                n_sub = max(2, int(round(gap / step_loc)))
                step_g = gap / float(n_sub)
                if step_g < 0.08 - 1e-9:
                    n_sub = max(1, int(gap / 0.08))
                    step_g = gap / float(n_sub)
                for k in range(1, n_sub):
                    fb_beats.append(float(round(t_a + k * step_g, 12)))

        db_anchor_positions = [i for i, (_, is_db) in enumerate(anchors) if is_db]
        # Build piecewise anchor-to-anchor subdivisions, subdividing consecutive downbeat intervals when feasible
        seg_subdivs: Dict[int, int] = {}
        for k_db in range(len(db_anchor_positions) - 1):
            p0 = db_anchor_positions[k_db]
            p1 = db_anchor_positions[k_db + 1]
            t_db0, t_db1 = anchors[p0][0], anchors[p1][0]
            bpb_req = _explicit_bpb_for_interval(t_db0, t_db1)
            n_sub_spans = p1 - p0
            if bpb_req is None:
                continue
            need = bpb_req - n_sub_spans
            if need < 0:
                raise ValueError(
                    f"Infeasible downbeat/beat/metre locks in short-piece fallback: {n_sub_spans} intervals between "
                    f"{t_db0:.3f}s and {t_db1:.3f}s exceed expected {bpb_req}."
                )
            counts = [1] * n_sub_spans
            gaps = [anchors[r + 1][0] - anchors[r][0] for r in range(p0, p1)]
            for _ in range(need):
                best_r = -1
                best_step = 0.0
                for r_i in range(n_sub_spans):
                    cand_step = gaps[r_i] / float(counts[r_i] + 1)
                    if cand_step >= 0.08 - 1e-9 and cand_step > best_step:
                        best_step = cand_step
                        best_r = r_i
                if best_r < 0:
                    raise ValueError(
                        f"Infeasible downbeat/metre locks in short-piece fallback: interval [{t_db0:.3f}s, {t_db1:.3f}s) "
                        f"cannot accommodate {bpb_req} beats >= 80 ms."
                    )
                counts[best_r] += 1
            for r_i in range(n_sub_spans):
                seg_subdivs[p0 + r_i] = counts[r_i]

        for a_idx, (t_a, is_db) in enumerate(anchors):
            if a_idx > 0:
                prev_t_a = anchors[a_idx - 1][0]
                if (a_idx - 1) in seg_subdivs:
                    n_sub_ex = seg_subdivs[a_idx - 1]
                    step_ex = (t_a - prev_t_a) / float(n_sub_ex)
                    for k_sub in range(1, n_sub_ex):
                        fb_beats.append(float(round(prev_t_a + k_sub * step_ex, 12)))
                else:
                    _append_unconstrained_span(prev_t_a, t_a)
            cur_bi = len(fb_beats)
            fb_beats.append(t_a)
            if is_db:
                locked_db_indices.append(cur_bi)

        t_last = fb_beats[-1]
        while t_last < max(t_end, anchors[-1][0]) or len(fb_beats) < 2:
            t_last = float(round(t_last + _step_at_time(t_last), 12))
            fb_beats.append(t_last)

        if not locked_db_indices:
            fb_dbs = []
            cur_db = 0
            while cur_db < len(fb_beats):
                fb_dbs.append(cur_db)
                bar_s = fb_beats[cur_db]
                bpb = _explicit_bpb_for_interval(bar_s, bar_s + 4.0 * _step_at_time(bar_s)) or 4
                cur_db += max(1, bpb)
        else:
            for k in range(len(locked_db_indices) - 1):
                d0 = locked_db_indices[k]
                d1 = locked_db_indices[k + 1]
                span = d1 - d0
                bar_s, bar_e = fb_beats[d0], fb_beats[d1]
                g_bar, _ = _resolve_bar_metre(bar_s, bar_e, span_beats=span)
                bpb_req = max(1, int(PULSE_GROUPING_BEATS_PER_BAR[g_bar]))
                if span != bpb_req:
                    has_explicit = _explicit_bpb_for_interval(bar_s, bar_e) is not None
                    if has_explicit or span not in (1, 2, 3, 4, 5):
                        raise ValueError(
                            f"Infeasible downbeat/metre locks in short-piece fallback: downbeats at {bar_s:.3f}s "
                            f"and {bar_e:.3f}s span {span} beats, expected {bpb_req}."
                        )

            fb_dbs_set = set(locked_db_indices)
            cur_db = locked_db_indices[0]
            while cur_db > 0:
                t_hi_b = fb_beats[cur_db]
                t_lo_probe = fb_beats[max(0, cur_db - 4)]
                bpb_prev = _explicit_bpb_for_interval(t_lo_probe, t_hi_b) or 4
                cur_db -= max(1, bpb_prev)
                if cur_db >= 0:
                    fb_dbs_set.add(cur_db)
            cur_db = locked_db_indices[-1]
            while True:
                bar_s = fb_beats[cur_db]
                bpb_next = _explicit_bpb_for_interval(bar_s, max(t_end, fb_beats[-1] + _step_at_time(bar_s))) or 4
                cur_db += max(1, bpb_next)
                if cur_db < len(fb_beats):
                    fb_dbs_set.add(cur_db)
                else:
                    break
            fb_dbs = sorted(fb_dbs_set)

    if not fb_dbs:
        fb_dbs = [0]

    # Build contiguous MetreSegments resolving locks by interval intersection per bar [bar_start, bar_end)
    num_bars = len(fb_dbs)
    bar_gw: List[Tuple[int, int]] = []
    for bi in range(num_bars):
        d0 = fb_dbs[bi]
        d1 = fb_dbs[bi + 1] if (bi + 1 < num_bars) else None
        span_b = (d1 - d0) if d1 is not None else None
        bar_s = float(fb_beats[0]) if bi == 0 else float(fb_beats[d0])
        bar_e = (
            float(fb_beats[d1])
            if d1 is not None
            else max(bar_s + 0.08, t_end, float(fb_beats[-1]) + _step_at_time(fb_beats[-1]))
        )
        bar_gw.append(_resolve_bar_metre(bar_s, bar_e, span_beats=span_b))

    segments: List[MetreSegment] = []
    cur_s = 0
    cur_gw = bar_gw[0]
    for bi in range(1, num_bars):
        if bar_gw[bi] != cur_gw:
            g_s, w_s = cur_gw
            segments.append(
                MetreSegment(cur_s, bi, g_s, w_s, float(written_ts_quarters_per_beat(w_s, g_s)))
            )
            cur_s = bi
            cur_gw = bar_gw[bi]
    g_s, w_s = cur_gw
    segments.append(
        MetreSegment(cur_s, num_bars, g_s, w_s, float(written_ts_quarters_per_beat(w_s, g_s)))
    )

    ibis = np.diff(np.asarray(fb_beats, dtype=np.float64)) if len(fb_beats) > 1 else np.array([0.5])
    bpm = 60.0 / max(float(np.median(ibis)), 1e-3)
    return BeatGridV2(
        beats_sec=fb_beats,
        downbeat_indices=fb_dbs,
        metre_segments=segments,
        pickup_beats=int(fb_dbs[0]),
        tempo_bpm_median=float(bpm),
        beat_confidences=[1.0] * len(fb_beats),
        locks=list(work_locks),
        debug=dict(debug or {}),
    )


def infer_production_beatgrid(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1=None,
    model1_extra: Optional[dict] = None,
    model2=None,
    beat_metre_model=None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[Union[RerankConfig, Mapping[str, Any]]] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]] = None,
    locks: Sequence[UserOverrideLock] = (),
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    use_rust: bool = True,
    precomputed_emissions: Optional[Dict[str, np.ndarray]] = None,
    trim_silence: bool = True,
    return_aux: bool = False,
) -> Union[BeatGridV2, Tuple[BeatGridV2, Dict[str, Any]]]:
    """Authoritative production BeatGridV2 inference shared by scoring, evaluation, and OOF caches.

    Executes sanitization, silence trimming, Model 1 emission inference (unless
    `precomputed_emissions` is supplied), lock shifting, semi-Markov/top-K reconciliation,
    opening-beat extrapolation, BeatMetre refinement, optional Model 2 reranking & Pass-1
    effective-grid extension, short-piece fallback, and timestamp restoration to original
    timeline coordinates.
    """
    ordered = sorted(
        sanitize_note_events(notes),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    ordered_p = sorted(
        sanitize_pedal_intervals(pedals),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )

    resolved_reconciler_cfg = _resolve_reconciler_config(reconciler_cfg, model1_extra)
    resolved_rerank_cfg = _resolve_rerank_config(rerank_cfg)

    cal_raw = model1_extra.get("calibration") if isinstance(model1_extra, Mapping) else None
    cal = cal_raw if isinstance(cal_raw, Mapping) else {}
    ev_temp = float(cal.get("event_temp", 1.0))
    ev_bias_raw = cal.get("event_bias", None)
    ev_bias_arr = (
        np.asarray(ev_bias_raw, dtype=np.float32)
        if (ev_bias_raw is not None and len(ev_bias_raw) > 0)
        else None
    )

    if precomputed_emissions is None:
        if trim_silence:
            work_notes, work_pedals, trim_offset_sec = trim_performance_silence(
                ordered,
                ordered_p,
                lead_margin_sec=lead_margin_sec,
                tail_margin_sec=tail_margin_sec,
            )
        else:
            work_notes, work_pedals, trim_offset_sec = ordered, ordered_p, 0.0

        if not work_notes:
            empty_grid_v2 = BeatGridV2(
                beats_sec=[],
                downbeat_indices=[],
                metre_segments=[MetreSegment(0, 1, 2, 0, 1.0)],
                pickup_beats=0,
                tempo_bpm_median=120.0,
                locks=list(locks),
            )
            if return_aux:
                return empty_grid_v2, {
                    "work_notes": [],
                    "work_pedals": [],
                    "trim_offset_sec": 0.0,
                    "work_locks": list(locks),
                    "emissions": None,
                    "work_grid_v2": empty_grid_v2,
                    "bm_cache": {},
                    "final_bm": None,
                    "reconciler_cfg": resolved_reconciler_cfg,
                    "cand_grids": [],
                    "rerank_diagnostics": None,
                    "requested_topk_rerank": int(topk_rerank),
                    "effective_topk_rerank": 1,
                    "rerank_executed": False,
                    "rerank_method": "none",
                    "model2_result": None,
                }
            return empty_grid_v2

        use_cluster_per = bool(
            model1 is not None and int(getattr(getattr(model1, "config", None), "input_dim", 0)) >= M1_INPUT_DIM_V7
        )
        x_full = encode_piece_frames(
            work_notes,
            work_pedals,
            offset_semantics=offset_semantics,
            include_cluster_periodicity=use_cluster_per,
        )
        work_emissions = predict_piece_model1(
            model1,
            x_full,
            batch_size=8,
            event_temp=ev_temp,
            event_bias=ev_bias_arr,
        )
        frame_horizon_sec = float(len(x_full)) * FRAME_HOP_SEC
    else:
        em_origin = _m1_timeline_origin_sec(precomputed_emissions)
        trim_offset_sec = float(em_origin)
        work_notes, work_pedals = _shift_events_by_origin(
            ordered, ordered_p, trim_offset_sec, tail_margin_sec=tail_margin_sec
        )
        work_emissions = {}
        for k_em, v_em in precomputed_emissions.items():
            if k_em in ("timeline_origin_sec", "trim_offset_sec"):
                continue
            arr_em = np.asarray(v_em)
            if arr_em.dtype == np.float16:
                arr_em = arr_em.astype(np.float32)
            work_emissions[k_em] = arr_em
        ev_p = work_emissions.get("event_probs")
        frame_horizon_sec = float(len(ev_p)) * FRAME_HOP_SEC if (ev_p is not None and len(ev_p) > 0) else 0.0

    max_note_t = max((max(n.onset_sec, n.offset_sec) for n in work_notes), default=0.0)
    max_ped_t = max((p.offset_sec for p in work_pedals), default=0.0)
    content_horizon_sec = max(max_note_t, max_ped_t) + max(float(tail_margin_sec), 0.5)
    trimmed_horizon_sec = max(frame_horizon_sec, content_horizon_sec)

    if locks:
        work_locks: Sequence[UserOverrideLock] = shift_user_locks(
            locks, -trim_offset_sec, active_horizon_sec=trimmed_horizon_sec
        )
    else:
        work_locks = ()

    has_tempo_scale_lock = any(lk.kind == "tempo_scale" and lk.value is not None for lk in work_locks)
    ev_len = len(work_emissions.get("event_probs", ()))
    tempo_ref_grid: Optional[BeatGridV2] = None
    if has_tempo_scale_lock and ev_len >= 20:
        tempo_ref_grid = reconcile_beats_semi_markov(
            work_emissions,
            locks=(),
            config=resolved_reconciler_cfg,
            use_rust=bool(use_rust),
        )
    req_tempo_ev = bool(has_tempo_scale_lock and ev_len >= 20)

    use_topk = int(topk_rerank) > 1 and (model2 is not None or beat_metre_model is not None)
    if use_topk:
        cand_grids = reconcile_beats_topk(
            work_emissions,
            notes=work_notes,
            k=int(topk_rerank),
            locks=work_locks,
            config=resolved_reconciler_cfg,
            use_rust=bool(use_rust),
        )
    else:
        cand_grids = [
            reconcile_beats_semi_markov(
                work_emissions,
                locks=work_locks,
                config=resolved_reconciler_cfg,
                use_rust=bool(use_rust),
            )
        ]

    def _post_bm_grid_sig(gr: BeatGridV2) -> Tuple[Any, ...]:
        return (
            beat_sequence_key(gr.beats_sec),
            tuple(int(d) for d in gr.downbeat_indices),
            tuple((int(s.start_bar), int(s.end_bar), int(s.pulse_grouping_id), int(s.written_ts_id)) for s in gr.metre_segments),
        )

    pre_sigs = [_post_bm_grid_sig(g) for g in cand_grids]

    # Backward-extrapolate opening beat(s) when real opening attacks precede beats_sec[0]
    # BEFORE BeatMetre and Model 2 so pickups/sparse intros never collapse onto beat 0.0.
    cand_grids = [
        prepend_opening_beats_for_notes(
            g,
            work_notes,
            locks=work_locks,
            reference_grid=tempo_ref_grid,
            require_tempo_evidence=req_tempo_ev,
        )
        for g in cand_grids
    ]

    bm_scores: Optional[List[float]] = None
    bm_cache: Dict[bytes, Dict[str, np.ndarray]] = {}
    if beat_metre_model is not None:
        refined_cands: List[BeatGridV2] = []
        collect_bm_scores = len(cand_grids) > 1
        bm_scores = [] if collect_bm_scores else None
        for g in cand_grids:
            hyp = str(g.debug.get("hypothesis_kind", g.debug.get("hypothesis", "primary")))
            bkey = beat_sequence_key(g.beats_sec)
            bm_preds = bm_cache.get(bkey)
            if bm_preds is None:
                bm_preds = predict_beat_metre(
                    beat_metre_model, work_notes, work_pedals, g.beats_sec, m1_preds=work_emissions
                )
                bm_cache[bkey] = bm_preds
            # Preserve explicit grouping/written-scale alternatives while enforcing user locks locally inside BM
            if hyp.startswith("written_ts_") or hyp.startswith("grouping_"):
                g_ref = g
            else:
                g_ref = refine_grid_with_beat_metre(
                    g, bm_preds, m1_preds=work_emissions, notes=work_notes, locks=work_locks
                )
                g_ref.debug["dp_score"] = g.debug.get("dp_score", 0.0)
                if "dp_score_per_beat" in g.debug:
                    g_ref.debug["dp_score_per_beat"] = g.debug["dp_score_per_beat"]
                g_ref.debug["hypothesis_kind"] = hyp
            # Skip BeatMetre candidate scoring entirely on K=1 (single-candidate fast path)
            if bm_scores is not None:
                bm_scores.append(score_candidate_grid_with_beat_metre(g_ref, bm_preds))
            refined_cands.append(g_ref)
        cand_grids = refined_cands

    if len(cand_grids) > 1:
        # Refresh comparable_dp_score for every candidate modified by prepend or BeatMetre refinement
        for ci_g, g_cand in enumerate(cand_grids):
            if _post_bm_grid_sig(g_cand) != pre_sigs[ci_g] or "comparable_dp_score" not in g_cand.debug:
                comp_tot, comp_pb = score_beatgrid_under_emissions(
                    g_cand, work_emissions, resolved_reconciler_cfg
                )
                g_cand.debug["comparable_dp_score"] = comp_tot
                g_cand.debug["comparable_dp_score_per_beat"] = comp_pb

        # Deduplicate identical post-BM grids cleanly before invoking Model 2 reranking
        dedup_grids: List[BeatGridV2] = []
        dedup_bm: Optional[List[float]] = [] if bm_scores is not None else None
        seen_post: Dict[Tuple[Any, ...], int] = {}
        for ci_g, g_cand in enumerate(cand_grids):
            sig = _post_bm_grid_sig(g_cand)
            bm_v = float(bm_scores[ci_g]) if bm_scores is not None else 0.0
            if sig not in seen_post:
                seen_post[sig] = len(dedup_grids)
                dedup_grids.append(g_cand)
                if dedup_bm is not None:
                    dedup_bm.append(bm_v)
            else:
                prev_pos = seen_post[sig]
                prev_g = dedup_grids[prev_pos]
                prev_bm = dedup_bm[prev_pos] if dedup_bm is not None else 0.0
                cur_dp = float(
                    g_cand.debug.get(
                        "comparable_dp_score_per_beat",
                        g_cand.debug.get("dp_score_per_beat", -1e9),
                    )
                )
                prev_dp = float(
                    prev_g.debug.get(
                        "comparable_dp_score_per_beat",
                        prev_g.debug.get("dp_score_per_beat", -1e9),
                    )
                )
                if (cur_dp + bm_v) > (prev_dp + prev_bm) + 1e-6:
                    dedup_grids[prev_pos] = g_cand
                    if dedup_bm is not None:
                        dedup_bm[prev_pos] = bm_v
        cand_grids = dedup_grids
        bm_scores = dedup_bm

    scorer_fn = (
        make_model2_scorer_fn(model2, offset_semantics=offset_semantics)
        if (len(cand_grids) > 1 and model2 is not None and work_notes)
        else None
    )
    rerank_diag = None
    if len(cand_grids) > 1 and scorer_fn is not None:
        work_grid_v2, rerank_diag = rerank_beatgrids_with_model2(
            work_notes,
            work_pedals,
            cand_grids,
            scorer_fn,
            beat_metre_scores=bm_scores,
            emissions=work_emissions,
            config=resolved_rerank_cfg,
        )
        rerank_executed = True
        rerank_method = "model2_rerank"
        effective_topk_rerank = len(cand_grids)
    elif len(cand_grids) > 1 and bm_scores is not None:
        best_idx = int(np.argmax(np.asarray(bm_scores, dtype=np.float64)))
        work_grid_v2 = cand_grids[best_idx]
        rerank_executed = True
        rerank_method = "beat_metre_argmax"
        effective_topk_rerank = len(cand_grids)
    else:
        work_grid_v2 = cand_grids[0]
        rerank_executed = False
        rerank_method = "none"
        effective_topk_rerank = 1

    # Ensure nonempty ultra-short pieces have a valid, lock-honoring beat grid anchor
    if not work_grid_v2.beats_sec and work_notes:
        work_grid_v2 = _build_short_piece_fallback_grid(
            work_notes,
            work_locks,
            debug=work_grid_v2.debug,
        )

    if work_locks and (work_grid_v2.beats_sec or work_notes) and not _respects_user_locks(
        work_grid_v2,
        work_locks,
        emissions=work_emissions,
        reference_grid=tempo_ref_grid,
        require_tempo_evidence=req_tempo_ev,
    ):
        raise ValueError("Inferred beatgrid failed user lock verification.")

    model2_result: Optional[ScoreResult] = None
    if model2 is not None and work_notes:
        model2_result, work_grid_v2 = decode_piece_with_model2(
            model2,
            work_notes,
            work_pedals,
            work_grid_v2,
            offset_semantics=offset_semantics,
            return_effective_grid=True,
            tempo_reference_grid=tempo_ref_grid,
        )
        if work_locks and not _respects_user_locks(
            work_grid_v2,
            work_locks,
            emissions=work_emissions,
            reference_grid=tempo_ref_grid,
            require_tempo_evidence=req_tempo_ev,
        ):
            raise ValueError("Model 2 effective beatgrid failed user lock verification.")

    final_bm: Optional[Dict[str, np.ndarray]] = None
    if beat_metre_model is not None and len(work_grid_v2.beats_sec) > 0:
        final_bkey = beat_sequence_key(work_grid_v2.beats_sec)
        final_bm = bm_cache.get(final_bkey)
        if final_bm is None:
            final_bm = predict_beat_metre(
                beat_metre_model,
                work_notes,
                work_pedals,
                work_grid_v2.beats_sec,
                m1_preds=work_emissions,
            )
            bm_cache[final_bkey] = final_bm

    grid_v2 = work_grid_v2.shift_time(trim_offset_sec)
    restored_ref_grid = tempo_ref_grid.shift_time(trim_offset_sec) if tempo_ref_grid is not None else None
    if grid_v2.locks and (grid_v2.beats_sec or notes) and not _respects_user_locks(
        grid_v2,
        grid_v2.locks,
        reference_grid=restored_ref_grid,
        require_tempo_evidence=req_tempo_ev,
    ):
        raise ValueError("Restored beatgrid failed user lock verification.")
    if return_aux:
        aux_emissions = dict(work_emissions)
        aux_emissions["timeline_origin_sec"] = np.asarray(float(trim_offset_sec), dtype=np.float64)
        return grid_v2, {
            "work_notes": work_notes,
            "work_pedals": work_pedals,
            "trim_offset_sec": trim_offset_sec,
            "work_locks": list(work_locks),
            "emissions": aux_emissions,
            "work_grid_v2": work_grid_v2,
            "bm_cache": bm_cache,
            "final_bm": final_bm,
            "reconciler_cfg": resolved_reconciler_cfg,
            "cand_grids": cand_grids,
            "rerank_diagnostics": rerank_diag,
            "requested_topk_rerank": int(topk_rerank),
            "effective_topk_rerank": int(effective_topk_rerank),
            "rerank_executed": bool(rerank_executed),
            "rerank_method": rerank_method,
            "model2_result": model2_result,
        }
    return grid_v2


def score_piece_m2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1,
    model1_extra: dict,
    model2=None,
    beat_metre_model=None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[RerankConfig] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[ReconcilerConfig] = None,
    locks: Sequence[UserOverrideLock] = (),
    title: str = "",
    composer: str = "",
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    use_rust: bool = True,
    precomputed_emissions: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[ScoreResult, BeatGridV2]:
    """Run the full v0.1.0 neural + semi-Markov reconciler (+ beat-metre + Top-K rerank) pipeline."""
    grid_v2, aux = infer_production_beatgrid(
        notes,
        pedals,
        model1=model1,
        model1_extra=model1_extra,
        model2=model2,
        beat_metre_model=beat_metre_model,
        topk_rerank=topk_rerank,
        rerank_cfg=rerank_cfg,
        offset_semantics=offset_semantics,
        reconciler_cfg=reconciler_cfg,
        locks=locks,
        lead_margin_sec=lead_margin_sec,
        tail_margin_sec=tail_margin_sec,
        use_rust=use_rust,
        precomputed_emissions=precomputed_emissions,
        return_aux=True,
    )
    work_notes: List[NoteEvent] = aux["work_notes"]
    work_pedals: List[PedalInterval] = aux["work_pedals"]
    trim_offset_sec: float = float(aux["trim_offset_sec"])
    work_grid_v2: BeatGridV2 = aux["work_grid_v2"]
    final_bm: Optional[Dict[str, np.ndarray]] = aux["final_bm"]
    model2_result: Optional[ScoreResult] = aux["model2_result"]

    if not work_notes:
        empty_res = ScoreResult(
            beat_grid=grid_v2.to_legacy_beat_grid(),
            key_fifths=0,
            key_mode="major",
            notes=[],
            pedal_lines=[],
            title=title,
            composer=composer,
            metadata={
                "metre_segments": grid_v2.measure_time_signatures(),
                "metre_qpb_segments": [(0, 1, 1.0)],
                "pickup_quarters": 0.0,
                "key_segments": [],
                "tempo_segments": [],
                "measure_map": [],
                "trim_offset_sec": 0.0,
            },
        )
        return empty_res, grid_v2

    if model2 is not None:
        assert model2_result is not None
        res = replace(model2_result, title=title, composer=composer)
    else:
        # Model 1 + Reconciler paired with M1 rule-based downstream stages (clean ablation!)
        legacy_grid = work_grid_v2.to_legacy_beat_grid()
        staves = assign_staves(work_notes)
        qnotes = quantize_notes(work_notes, work_pedals, legacy_grid, staves)
        legacy_qpb = max(0.0625, float(legacy_grid.time_signature.quarters_per_beat))
        for qn in qnotes:
            meas, bib, seg = work_grid_v2.beat_to_bar_and_beat(qn.onset_beat)
            qn.onset_quarter = float(work_grid_v2.beat_to_quarter(qn.onset_beat))
            qn.duration_quarter = float(qn.duration_quarter * (max(0.0625, float(seg.quarters_per_beat)) / legacy_qpb))
            qn.duration_beat = float(qn.duration_quarter / max(0.0625, float(seg.quarters_per_beat)))
            qn.measure = int(meas)
            qn.beat_in_measure = float(bib)
        assign_voices_in_staves(qnotes)
        kf, km = estimate_key_signature(work_notes)
        key_segments = estimate_key_segments(qnotes, initial_key=(kf, km))
        open_kf, open_km = (key_segments[0][2], key_segments[0][3]) if key_segments else (kf, km)
        note_kfs = key_fifths_for_notes(qnotes, key_segments, default_fifths=open_kf) if len(key_segments) > 1 else None
        for qn, (st, al, oc) in zip(
            qnotes, spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=open_kf, note_key_fifths=note_kfs)
        ):
            qn.step, qn.alter, qn.octave = st, al, oc
        fix_simultaneous_augmented_unisons(
            qnotes,
            default_fifths=open_kf,
            default_mode=open_km,
            key_segments=key_segments,
        )
        plines = simplify_pedals(work_pedals, work_grid_v2)
        tempo_segments = estimate_tempo_segments(work_grid_v2)
        metre_qpb_segments = [
            (int(seg.start_bar), int(seg.end_bar), float(seg.quarters_per_beat))
            for seg in work_grid_v2.metre_segments
        ]
        bar_start_quarters = [
            float(work_grid_v2.beat_to_quarter(float(db)))
            for db in work_grid_v2.downbeat_indices
        ]
        m1_metadata = {
            "metre_segments": work_grid_v2.measure_time_signatures(),
            "metre_qpb_segments": metre_qpb_segments,
            "pickup_quarters": float(work_grid_v2.beat_to_quarter(float(work_grid_v2.pickup_beats))),
            "key_segments": key_segments,
            "tempo_segments": tempo_segments,
        }
        if bar_start_quarters:
            m1_metadata["bar_start_quarters"] = bar_start_quarters
        res = ScoreResult(
            legacy_grid,
            open_kf,
            open_km,
            qnotes,
            plines,
            title=title,
            composer=composer,
            metadata=m1_metadata,
        )

    res = restore_score_timestamps(res, trim_offset_sec)
    if isinstance(res.metadata, dict):
        mmap = build_measure_map(res, grid_v2=grid_v2)
        res.metadata["measure_map"] = mmap
        if final_bm is not None and "octave_probs" in final_bm:
            res.metadata["beat_level_confidence"] = build_beat_level_confidence(
                grid_v2, final_bm["octave_probs"], measure_map=mmap
            )
    return res, grid_v2


def run_m2_evaluation(
    *,
    model1_ckpt: Path,
    model2_ckpt: Optional[Path],
    beat_metre_ckpt: Optional[Path] = None,
    topk_rerank: int = 1,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Path,
    v040_ckpt_dir: Path,
    output_dir: Path,
    splits: Sequence[str] = ("validation", "test"),
    export_examples_count: int = 5,
    run_oracle_m2_ablation: bool = True,
    finger_release: bool = False,
) -> dict:
    """Evaluate Milestone 2 pipeline on all 120 held-out (n)ASAP pieces (`clean_midi` & audio transcription)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model1, m1_extra = load_model1_checkpoint(model1_ckpt)
    model2 = None
    if model2_ckpt is not None:
        if not Path(model2_ckpt).is_file():
            raise FileNotFoundError(f"Model 2 checkpoint not found: {model2_ckpt}")
        model2 = load_model2_checkpoint(model2_ckpt)[0]
    beat_metre_model = None
    if beat_metre_ckpt is not None:
        if not Path(beat_metre_ckpt).is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
        beat_metre_model = load_beat_metre_checkpoint(beat_metre_ckpt)[0]

    anns = load_annotations_json(asap_dir)
    entries = list_asap_entries(
        asap_dir,
        maestro_dir,
        annotations=anns,
        maestro_splits=splits,
        require_audio=True,
    )
    tx_probe = AudioTranscriber(
        v040_ckpt_dir,
        cache_dir=v040_cache_dir,
        pedal_extend_threshold=None,
        decoder="rust",
        finger_release=finger_release,
    )
    tx_offset_sem = tx_probe.offset_semantics

    records: List[PieceEvalRecord] = []
    extra_diag: Dict[str, List[dict]] = defaultdict(list)
    pieces_by_id: Dict[str, AsapPiece] = {}
    results_by_key: Dict[Tuple[str, str], ScoreResult] = {}

    oracle_m2_records: Dict[str, List[PieceEvalRecord]] = {"clean_midi": [], "v040_audio": []}

    print(f"Running Milestone 2 eval on {len(entries)} held-out pieces (model2={'ON' if model2 else 'OFF'}, finger_release={finger_release})...", flush=True)
    for idx, e in enumerate(entries, start=1):
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=True)
        pieces_by_id[piece.piece_id] = piece
        wid = canonical_work_id(piece.composer, piece.title)

        cpath = tx_probe.cache_path_for(piece.piece_id)
        if cpath is None or not cpath.is_file():
            tx_notes, tx_peds, _ = tx_probe.transcribe_piece(piece)
        else:
            tx_notes, tx_peds, _ = load_cached_transcription(cpath)

        for src, (nts, pds, sem) in (
            ("clean_midi", (piece.notes, piece.pedals, 0.0)),
            ("v040_audio", (tx_notes, tx_peds, tx_offset_sem)),
        ):
            t0 = time.perf_counter()
            res, grid_v2 = score_piece_m2(
                nts,
                pds,
                model1=model1,
                model1_extra=m1_extra,
                model2=model2,
                beat_metre_model=beat_metre_model,
                topk_rerank=topk_rerank,
                offset_semantics=sem,
                title=f"{piece.title} (M2 {src})",
                composer=piece.composer,
            )
            dt = time.perf_counter() - t0
            rec = evaluate_score_result(piece, res, input_source=src, runtime_sec=dt)
            records.append(rec)
            results_by_key[(piece.piece_id, src)] = res

            oct_d = compute_beat_octave_diagnostics(piece.beats_sec, grid_v2.beats_sec)
            oct_cls, oct_ratio = classify_piece_tempo_octave(piece.beats_sec, grid_v2.beats_sec)
            met_d = compute_metre_diagnostics(piece.beats_sec, piece.time_signatures, grid_v2)

            # Bar-preserving placement on matched pairs
            bar_place = None
            if piece.robust_note_alignment and piece.score_to_perf_id:
                from ..eval import _match_transcribed_to_clean

                mpairs = []
                if src == "clean_midi":
                    for qn in res.notes:
                        sid = piece.perf_to_score_id.get(qn.note_id)
                        if sid and sid in piece.score_notes:
                            mpairs.append((qn, piece.score_notes[sid]))
                else:
                    est_ev = [NoteEvent(n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id) for n in res.notes]
                    t2c, _, _, _ = _match_transcribed_to_clean(piece.notes, est_ev)
                    for ei, ci in t2c.items():
                        sid = piece.perf_to_score_id.get(piece.notes[ci].note_id)
                        if sid and sid in piece.score_notes:
                            mpairs.append((res.notes[ei], piece.score_notes[sid]))
                if mpairs:
                    from .train_model2 import compute_piece_ref_pulses

                    oracle_ref = build_oracle_beatgrid_v2(piece)
                    clean_ord = sorted(piece.notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                    clean_refs = [piece.score_notes.get(piece.perf_to_score_id.get(n.note_id, "")) for n in clean_ord]
                    _, ref_q_shift = compute_piece_ref_pulses(clean_ord, clean_refs, oracle_ref)
                    bar_place = compute_bar_preserving_placement_acc(
                        mpairs,
                        piece.primary_time_signature.quarters_per_bar,
                        piece.primary_time_signature.quarters_per_beat,
                        oracle_grid=oracle_ref,
                        ref_q_shift=ref_q_shift,
                    )

            extra_diag[src].append(
                {
                    "piece_id": piece.piece_id,
                    "work_id": wid,
                    "steadiness": rec.steadiness_bucket,
                    "robust": piece.robust_note_alignment,
                    "occ_1x": oct_d.occ_1x,
                    "occ_half": oct_d.occ_half,
                    "occ_double": oct_d.occ_double,
                    "local_octave_flips": oct_d.local_octave_flips,
                    "tempo_octave_class": oct_cls,
                    "tempo_octave_ratio": oct_ratio,
                    "pulse_grouping_acc": met_d.pulse_grouping_acc,
                    "written_ts_acc": met_d.written_ts_acc,
                    "change_boundary_f1": met_d.change_boundary_f1,
                    "bar_preserving_acc": bar_place,
                }
            )

            # Oracle BeatGridV2 ablation for Model 2 (robust-aligned subset)
            if run_oracle_m2_ablation and model2 is not None and piece.robust_note_alignment:
                oracle_g = build_oracle_beatgrid_v2(piece)
                oracle_notes = sanitize_note_events(nts)
                oracle_peds = sanitize_pedal_intervals(pds)
                res_o = decode_piece_with_model2(
                    model2,
                    oracle_notes,
                    oracle_peds,
                    oracle_g,
                    offset_semantics=sem,
                    title=piece.title,
                    composer=piece.composer,
                )
                oracle_m2_records[src].append(
                    evaluate_score_result(piece, res_o, input_source=src, runtime_sec=0.0)
                )

        if idx <= 3 or idx % 15 == 0 or idx == len(entries):
            rc = records[-2]
            rv = records[-1]
            print(
                f"[{idx:3d}/{len(entries)}] {piece.piece_id} ({rc.steadiness_bucket}): "
                f"clean beatF1={rc.beat_f1:.3f} dbF1={rc.downbeat_f1:.3f} ts={rc.pred_time_sig}/{rc.ref_time_sig} | "
                f"v040 beatF1={rv.beat_f1:.3f} dbF1={rv.downbeat_f1:.3f} dur={(rv.duration_acc_strict or 0):.3f} staff={(rv.staff_acc or 0):.3f}",
                flush=True,
            )

    summary = build_summary_report(records)
    md_summary = format_markdown_summary(summary)

    # Aggregate Milestone 2 diagnostics + work-level 95% bootstrap CIs
    m2_diag_summary: Dict[str, dict] = {}
    for src in ("clean_midi", "v040_audio"):
        dlist = extra_diag[src]
        rlist = [r for r in records if r.input_source == src]
        wids = [d["work_id"] for d in dlist]
        chg_vals = [d["change_boundary_f1"] for d in dlist if d["change_boundary_f1"] is not None]
        bar_vals = [d["bar_preserving_acc"] for d in dlist if d["bar_preserving_acc"] is not None]
        m2_diag_summary[src] = {
            "occ_1x": float(np.mean([d["occ_1x"] for d in dlist])),
            "occ_half": float(np.mean([d["occ_half"] for d in dlist])),
            "occ_double": float(np.mean([d["occ_double"] for d in dlist])),
            "mean_octave_flips": float(np.mean([d["local_octave_flips"] for d in dlist])),
            "tempo_octave_breakdown": summarize_tempo_octave_breakdown(
                [d["tempo_octave_class"] for d in dlist]
            ),
            "pulse_grouping_acc": float(np.mean([d["pulse_grouping_acc"] for d in dlist])),
            "written_ts_acc": float(np.mean([d["written_ts_acc"] for d in dlist])),
            "change_boundary_f1": float(np.mean(chg_vals)) if chg_vals else None,
            "bar_preserving_acc": float(np.mean(bar_vals)) if bar_vals else None,
            "bootstrap_95ci": {
                "beat_f1": list(work_level_bootstrap_ci(wids, [r.beat_f1 for r in rlist])),
                "downbeat_f1": list(work_level_bootstrap_ci(wids, [r.downbeat_f1 for r in rlist])),
                "staff_acc": list(
                    work_level_bootstrap_ci(
                        [d["work_id"] for d, r in zip(dlist, rlist) if r.robust_note_alignment and r.staff_acc is not None],
                        [r.staff_acc for r in rlist if r.robust_note_alignment and r.staff_acc is not None],
                    )
                ),
                "duration_acc_strict": list(
                    work_level_bootstrap_ci(
                        [d["work_id"] for d, r in zip(dlist, rlist) if r.robust_note_alignment and r.duration_acc_strict is not None],
                        [r.duration_acc_strict for r in rlist if r.robust_note_alignment and r.duration_acc_strict is not None],
                    )
                ),
            },
        }

    oracle_m2_summary = {
        src: aggregate_records(lst) for src, lst in oracle_m2_records.items() if lst
    }

    examples = (
        select_and_export_examples(pieces_by_id, results_by_key, records, output_dir, num_examples=export_examples_count)
        if export_examples_count > 0
        else []
    )

    payload = {
        "run_config": {
            "model1_ckpt": str(model1_ckpt),
            "model2_ckpt": str(model2_ckpt) if model2_ckpt is not None else None,
            "beat_metre_ckpt": str(beat_metre_ckpt) if beat_metre_ckpt is not None else None,
            "topk_rerank": int(topk_rerank),
            "splits": list(splits),
        },
        "summary": summary,
        "m2_diagnostics": m2_diag_summary,
        "oracle_model2_ablation": oracle_m2_summary,
        "oracle_model2_per_piece": {
            src: [asdict(r) for r in lst] for src, lst in oracle_m2_records.items() if lst
        },
        "examples": examples,
        "per_piece": [asdict(r) for r in records],
        "per_piece_m2_diag": dict(extra_diag),
    }
    (output_dir / "results_m2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "summary_m2.md").write_text(md_summary, encoding="utf-8")
    print("\n" + md_summary, flush=True)
    print("M2 Diagnostics:", json.dumps(m2_diag_summary, indent=2), flush=True)
    if oracle_m2_summary:
        print("Oracle Model 2 Ablation:", json.dumps(oracle_m2_summary, indent=2), flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Milestone 2 Flax NNX pipeline on 120 held-out (n)ASAP pieces.")
    p.add_argument("--model1-ckpt", type=Path, required=True)
    p.add_argument("--model2-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None)
    p.add_argument("--topk-rerank", type=int, default=1)
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--a2m-cache", "--v040-cache", dest="v040_cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v050_fr")
    p.add_argument("--a2m-ckpt", "--v040-ckpt", dest="v040_ckpt", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--finger-release", action="store_true", help="Use audio-to-midi v0.5.0 calibrated --finger-release key-up decoding (offset_semantics=0.0).")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/eval"))
    p.add_argument("--examples", type=int, default=5)
    args = p.parse_args()

    run_m2_evaluation(
        model1_ckpt=args.model1_ckpt,
        model2_ckpt=args.model2_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
        topk_rerank=args.topk_rerank,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        v040_ckpt_dir=args.v040_ckpt,
        output_dir=args.output_dir,
        export_examples_count=args.examples,
        finger_release=args.finger_release,
    )


if __name__ == "__main__":
    main()

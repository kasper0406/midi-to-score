"""Randomized & adversarial differential parity tests for fast-path `m2_decode.py`.

Verifies 100% bit-for-bit parity between optimized `assign_voices_structured` /
`decode_durations_and_voices_coupled` / `_get_static_chord_partitions` and an exact
un-optimized reference copy matching `0b5c7d8` semantics across:
  - exact score ties & `_VOICE_TIE_EPS` boundary cases
  - held notes & overlapping voices across beats/bars
  - 3-voice (`v3`) polyphonic activation (held+2, 3-distinct-dur chords)
  - grace notes (`is_grace=True`)
  - 34-class lookback & 514-class full-window pointer masking + legacy `edge_sum`/`edge_w`
  - identical-pass Stage-4 skip vs single-staff modified-duration vs both-staves modified
  - >500k cell memoryview edge tables (`n * lb > 500_000`)
  - bounded `_CHORD_PARTITIONS_CACHE` LRU eviction (`<= 4096`)
"""

from __future__ import annotations

import bisect as _bisect
import copy
import math
import typing
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from scorer.m2 import m2_decode as m2d
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.m2_decode import (
    _CHORD_META_CACHE,
    _CHORD_PARTITIONS_CACHE,
    _CHORD_PARTITIONS_CACHE_MAXSIZE,
    _VOICE_TIE_EPS,
    _get_static_chord_partitions,
    _seq_mean_f64,
    _softmax_masked_rows,
    _unpack_voice_logits_to_lag_probs,
    assign_voices_structured,
    compute_duration_candidates,
    decode_durations_and_voices_coupled,
    refine_durations_by_voice_lane,
)
from scorer.m2.vocab import (
    DURATION_QUARTERS_VOCAB,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
)
from scorer.types import NoteEvent, PedalInterval, QuantizedNote


# ---------------------------------------------------------------------------
# Exact Reference Implementation (0b5c7d8 Semantics, Zero Fast-Path Caches/Skips)
# ---------------------------------------------------------------------------
def _ref_chord_partitions(
    k_len: int,
    use_lane3: bool,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    all_locs = tuple(range(k_len))
    cands_l: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []
    seen_p = set()

    def _add_cand(c1: Tuple[int, ...], c2: Tuple[int, ...], c3: Tuple[int, ...]) -> None:
        p_key = (c1, c2, c3)
        if p_key not in seen_p:
            seen_p.add(p_key)
            cands_l.append(p_key)

    _add_cand(all_locs, (), ())
    _add_cand((), all_locs, ())
    if k_len == 2:
        _add_cand((0,), (1,), ())
        _add_cand((1,), (0,), ())
    elif k_len == 3:
        for p1, p2 in (
            ((0,), (1, 2)), ((1, 2), (0,)),
            ((0, 1), (2,)), ((2,), (0, 1)),
            ((0, 2), (1,)), ((1,), (0, 2)),
        ):
            _add_cand(p1, p2, ())
    else:
        for split_k in range(1, k_len):
            g_hi = all_locs[:split_k]
            g_lo = all_locs[split_k:]
            _add_cand(g_hi, g_lo, ())
            if k_len <= 6:
                _add_cand(g_lo, g_hi, ())

    if use_lane3:
        _add_cand((), (), all_locs)
        if k_len == 2:
            _add_cand((0,), (), (1,))
            _add_cand((), (0,), (1,))
            _add_cand((1,), (), (0,))
            _add_cand((), (1,), (0,))
        elif k_len == 3:
            _add_cand((0,), (), (1, 2))
            _add_cand((0, 1), (), (2,))
            _add_cand((), (0,), (1, 2))
            _add_cand((), (0, 1), (2,))
            _add_cand((0,), (1,), (2,))
            _add_cand((0,), (2,), (1,))
            _add_cand((1,), (0,), (2,))
        else:
            for split_k in range(1, k_len):
                g_hi = all_locs[:split_k]
                g_lo = all_locs[split_k:]
                _add_cand(g_hi, (), g_lo)
                _add_cand((), g_hi, g_lo)
            if k_len <= 6:
                for s1 in range(1, k_len - 1):
                    for s2 in range(s1 + 1, k_len):
                        _add_cand(all_locs[:s1], all_locs[s1:s2], all_locs[s2:])
            else:
                _add_cand(all_locs[:1], all_locs[1:-1], all_locs[-1:])
                t1 = k_len // 3
                t2 = (2 * k_len) // 3
                _add_cand(all_locs[:t1], all_locs[t1:t2], all_locs[t2:])
    return tuple(cands_l)


def _ref_prepare_voice_edge_tables(
    n: int,
    staves: Sequence[int],
    acc_v_spec: Optional[np.ndarray],
    voice_lookback_logp: Optional[np.ndarray],
    voice_logits: Optional[np.ndarray],
    full_window_pointer: Optional[bool],
) -> Tuple[Optional[List[List[float]]], Optional[memoryview], int, List[float], List[float], List[float]]:
    lb = M2_VOICE_LOOKBACK
    if voice_logits is not None and voice_lookback_logp is None:
        voice_lookback_logp, spec_from_logits = _unpack_voice_logits_to_lag_probs(
            voice_logits, n, full_window_pointer=full_window_pointer, staff_ids=staves
        )
        if acc_v_spec is None:
            acc_v_spec = spec_from_logits
    vp_rows: Optional[List[List[float]]] = None
    vp_mv: Optional[memoryview] = None
    if voice_lookback_logp is not None:
        v_arr = np.asarray(voice_lookback_logp, dtype=np.float32)
        lb = int(v_arr.shape[1])
        if n * lb <= 500_000:
            v_prob = np.where(v_arr > -1e5, np.exp(np.minimum(0.0, v_arr)), np.float32(-1.0))
            vp_rows = v_prob.astype(np.float64).tolist()
        else:
            vp_arr = np.full((n, lb), -1.0, dtype=np.float32)
            for r0 in range(0, n, 1024):
                r1 = min(n, r0 + 1024)
                vc = v_arr[r0:r1]
                valid_c = vc > -1e5
                vp_arr[r0:r1] = np.where(valid_c, np.exp(np.minimum(0.0, vc)), np.float32(-1.0))
            vp_mv = memoryview(vp_arr)
    if acc_v_spec is not None:
        vspec_np = np.asarray(acc_v_spec, dtype=np.float64)
        nv_lps = vspec_np[:, 0].tolist()
        cm_lps = vspec_np[:, 1].tolist()
        cm_probs = np.exp(np.minimum(0.0, vspec_np[:, 1])).tolist()
    else:
        nv_lps = [-2.0] * n
        cm_lps = [-1.0] * n
        cm_probs = [math.exp(-1.0)] * n
    return vp_rows, vp_mv, lb, nv_lps, cm_lps, cm_probs


def _ref_assign_voices_structured(
    qnotes: List[QuantizedNote],
    edge_sum: Optional[Dict[Tuple[int, int], float]] = None,
    edge_w: Optional[Dict[Tuple[int, int], float]] = None,
    acc_v_spec: Optional[np.ndarray] = None,
    *,
    voice_lookback_logp: Optional[np.ndarray] = None,
    voice_logits: Optional[np.ndarray] = None,
    full_window_pointer: Optional[bool] = None,
    beam_width: int = 8,
    max_voices_per_staff: int = 3,
    open_voice3_penalty: float = 1.35,
    l3_idle_pen: float = 0.25,
    l3_homophony_pen: float = 0.40,
    dur_probs: Optional[np.ndarray] = None,
    _active_staves: Tuple[int, ...] = (1, 2),
) -> None:
    n = len(qnotes)
    if n == 0 or not _active_staves:
        return
    max_v = int(max_voices_per_staff)
    if max_v < 1:
        raise ValueError(f"max_voices_per_staff must be >= 1, got {max_voices_per_staff}")
    if max_v == 1:
        active_set = set(_active_staves)
        for qn in qnotes:
            if int(qn.staff) in active_set:
                qn.voice = 1
        return

    _exp = math.exp
    _log = math.log
    min_prob = _exp(-6.0)
    bw = max(1, int(beam_width))
    beam_margin = 5.0
    use_lane3 = max_v >= 3
    dur24 = tuple(float(x) for x in DURATION_QUARTERS_VOCAB[: NUM_DURATION_CLASSES - 1])

    overlap_pen_w = 1.05
    open_l2_pen = 0.20
    l2_idle_pen = 0.15
    l2_homophony_pen = 0.04
    open_l3_pen = float(open_voice3_penalty)
    l3_idle_p = float(l3_idle_pen)
    l3_homo_p = float(l3_homophony_pen)
    pitch_jump_w = 0.030
    cross_pen_w = 0.35
    cm_margin_w = 0.08
    cm_margin_center = 4.2
    dur_sep_w = 0.45

    pitches = [int(qn.pitch) for qn in qnotes]
    on_qs = [float(qn.onset_quarter) for qn in qnotes]
    dur_qs = [max(0.0625, float(qn.duration_quarter)) for qn in qnotes]
    end_qs = [on_qs[i] if bool(qn.is_grace) else (on_qs[i] + dur_qs[i]) for i, qn in enumerate(qnotes)]
    staves = [int(qn.staff) for qn in qnotes]

    surv_rows: Optional[List[Optional[List[float]]]] = None
    max_end_qs = list(end_qs)
    rel_end_qs = list(end_qs)
    if dur_probs is not None:
        dp_arr = np.asarray(dur_probs, dtype=np.float64)
        n_vd = NUM_DURATION_CLASSES - 1
        if dp_arr.shape[0] == n and dp_arr.shape[1] >= n_vd:
            surv_rows = [None] * n
            for i in range(n):
                p_row = [max(0.0, float(x)) for x in dp_arr[i, :n_vd]]
                if bool(qnotes[i].is_grace) or sum(p_row) <= 1e-6:
                    max_end_qs[i] = on_qs[i]
                    rel_end_qs[i] = on_qs[i]
                    continue
                s_row = [sum(p_row[k:]) for k in range(n_vd)]
                surv_rows[i] = s_row
                gt05 = [k for k, sv in enumerate(s_row) if sv > 0.05]
                max_end_qs[i] = (on_qs[i] + dur24[gt05[-1]]) if gt05 else on_qs[i]
                ge50 = [k for k, sv in enumerate(s_row) if sv >= 0.50]
                rel_end_qs[i] = (on_qs[i] + dur24[ge50[-1]]) if ge50 else on_qs[i]

    def _surv_at(ni: int, t_cur: float) -> float:
        if surv_rows is None:
            return 1.0 if end_qs[ni] > (t_cur + 0.05) else 0.0
        sr = surv_rows[ni]
        if sr is None:
            return 0.0
        ki = _bisect.bisect_right(dur24, (t_cur - on_qs[ni]) + 0.05)
        return sr[ki] if ki < 24 else 0.0

    def _idle_info(a_k: bool, t_cur: float, rel_k: float) -> Tuple[float, bool, bool]:
        if not a_k:
            return 1.0, False, False
        gap_k = t_cur - rel_k
        if gap_k > 8.0:
            return 0.0, True, True
        if gap_k > 4.0:
            return 0.5, True, False
        return 1.0, False, False

    def _idle_bkt(na_k: bool, t_cur: float, nrel_k: float, nact_k: Tuple[Tuple[int, int, float], ...]) -> int:
        if not na_k or nact_k or (t_cur - nrel_k) <= 4.0:
            return 0
        if (t_cur - nrel_k) > 8.0:
            return 2
        return 1

    vp_rows, vp_mv, lb, nv_lps, cm_lps, cm_probs = _ref_prepare_voice_edge_tables(
        n, staves, acc_v_spec, voice_lookback_logp, voice_logits, full_window_pointer
    )
    ep_cache: Dict[Tuple[int, int], float] = {}
    ew_get = edge_w.get if edge_w is not None else (lambda _k: None)
    es_map = edge_sum if edge_sum is not None else {}

    def _edge_prob(gi: int, gj: int) -> float:
        d = gi - gj
        if vp_rows is not None:
            if 0 < d <= lb:
                return vp_rows[gi][d - 1]
            if 0 < -d <= lb:
                return vp_rows[gj][-d - 1]
            return -1.0
        if vp_mv is not None:
            if 0 < d <= lb:
                return vp_mv[gi, d - 1]
            if 0 < -d <= lb:
                return vp_mv[gj, -d - 1]
            return -1.0
        if d <= 0 or d > lb:
            if d < 0 and -d <= lb:
                gi, gj = gj, gi
            else:
                return -1.0
        key = (gi, gj)
        val = ep_cache.get(key)
        if val is not None:
            return val
        w = ew_get(key)
        if w is not None and w > 0.0:
            lp = es_map[key] / w
            v = _exp(lp) if lp < 0.0 else 1.0
            ep_cache[key] = v
            return v
        ep_cache[key] = -1.0
        return -1.0

    def _lane_hist_score(gi: int, lg: Tuple[int, ...], rec: Tuple[int, ...], far_bias: float) -> Tuple[float, float]:
        s_p = 0.0
        found = False
        for lj in lg:
            v = _edge_prob(gi, lj)
            if v >= 0.0:
                s_p += v
                found = True
        if not found:
            for lj in rec:
                v = _edge_prob(gi, lj)
                if v >= 0.0:
                    s_p += 0.7 * v
                    found = True
        if found:
            return s_p, _log(s_p if s_p > min_prob else min_prob)
        nv = nv_lps[gi]
        return 0.0, far_bias + 0.15 * (nv if nv > -4.0 else -4.0)

    for staff in _active_staves:
        idxs = [i for i in range(n) if staves[i] == staff]
        if not idxs:
            continue
        by_on: Dict[int, List[int]] = {}
        for i in idxs:
            ok = int(round(on_qs[i] * 48.0))
            by_on.setdefault(ok, []).append(i)
        onset_keys = sorted(by_on.keys())
        init_ema1 = 72.0 if staff == 1 else 52.0
        init_ema2 = 64.0 if staff == 1 else 44.0
        init_ema3 = 58.0 if staff == 1 else 38.0
        beam = [(
            0.0,
            False, (), (), (), -1e9, -1e9, init_ema1,
            False, (), (), (), -1e9, -1e9, init_ema2,
            False, (), (), (), -1e9, -1e9, init_ema3,
            None,
        )]
        for ok in onset_keys:
            raw_g = by_on[ok]
            k_len = len(raw_g)
            if k_len == 1:
                gi = raw_g[0]
                t_on = on_qs[gi]
                t_ov_thr = t_on + 0.05
                gp = pitches[gi]
                ge = max_end_qs[gi]
                nv_gi = nv_lps[gi]
                nv_cl6 = nv_gi if nv_gi > -6.0 else -6.0
                nv_open2 = 0.25 * nv_cl6 - open_l2_pen
                nv_open3 = 0.25 * nv_cl6 - open_l3_pen
                next_cands = []
                for st_idx, st in enumerate(beam):
                    (
                        sc0,
                        a1, lg1, rec1, act1, end1, rel1, ema1,
                        a2, lg2, rec2, act2, end2, rel2, ema2,
                        a3, lg3, rec3, act3, end3, rel3, ema3,
                        _hp,
                    ) = st
                    still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[2] > t_ov_thr)
                    still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[2] > t_ov_thr)
                    still3 = () if (not act3 or end3 <= t_ov_thr) else tuple(x for x in act3 if x[2] > t_ov_thr)
                    ov1_s = max((_surv_at(x[0], t_on) for x in still1 if x[1] != gp), default=0.0)
                    ov2_s = max((_surv_at(x[0], t_on) for x in still2 if x[1] != gp), default=0.0)
                    ov3_s = max((_surv_at(x[0], t_on) for x in still3 if x[1] != gp), default=0.0)
                    has_still1 = any(_surv_at(x[0], t_on) >= 0.45 for x in still1)
                    has_still2 = any(_surv_at(x[0], t_on) >= 0.45 for x in still2)
                    has_still3 = any(_surv_at(x[0], t_on) >= 0.45 for x in still3)
                    w1, _i4_1, dorm1 = _idle_info(a1, t_on, rel1)
                    w2, idle4_2, dorm2 = _idle_info(a2, t_on, rel2)
                    w3, idle4_3, dorm3 = _idle_info(a3, t_on, rel3)
                    sc1 = sc0 - overlap_pen_w * ov1_s
                    if a1:
                        _, l_h1 = _lane_hist_score(gi, lg1, rec1, -1.0)
                        sc1 += l_h1
                        if w1 > 0.0:
                            dp1 = abs(gp - ema1)
                            sc1 -= w1 * pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)
                            if a2 and w2 > 0.0 and gp < ema2 - 2.0:
                                sc1 -= 0.15 * min(w1, w2)
                            if a3 and w3 > 0.0 and gp < ema3 - 2.0:
                                sc1 -= 0.15 * min(w1, w3)
                    next_cands.append((sc1, st_idx, 1, still1, still2, still3, dorm1, dorm2, dorm3))
                    if a1 or a2:
                        sc2 = sc0 - overlap_pen_w * ov2_s
                        if not a2:
                            sc2 += nv_open2
                        else:
                            if idle4_2:
                                sc2 -= l2_idle_pen
                            elif not (has_still1 or has_still2 or has_still3):
                                sc2 -= l2_homophony_pen
                            _, l_h2 = _lane_hist_score(gi, lg2, rec2, -1.2)
                            sc2 += l_h2
                            if w2 > 0.0:
                                dp2 = abs(gp - ema2)
                                sc2 -= w2 * pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                                if a1 and w1 > 0.0 and gp > ema1 + 2.0:
                                    sc2 -= 0.15 * min(w2, w1)
                                if a3 and w3 > 0.0 and gp < ema3 - 2.0:
                                    sc2 -= 0.15 * min(w2, w3)
                        next_cands.append((sc2, st_idx, 2, still1, still2, still3, dorm1, dorm2, dorm3))
                    if use_lane3 and a1 and a2 and (a3 or (has_still1 and has_still2)):
                        sc3 = sc0 - overlap_pen_w * ov3_s
                        if not a3:
                            sc3 += nv_open3
                        else:
                            if idle4_3:
                                sc3 -= max(l3_idle_p, open_l3_pen)
                            elif not (has_still1 and has_still2):
                                sc3 -= l3_homo_p
                            _, l_h3 = _lane_hist_score(gi, lg3, rec3, -1.3)
                            sc3 += l_h3
                            if w3 > 0.0:
                                dp3 = abs(gp - ema3)
                                sc3 -= w3 * pitch_jump_w * (dp3 if dp3 < 30.0 else 30.0)
                                if w2 > 0.0 and gp > ema2 + 2.0:
                                    sc3 -= 0.15 * min(w3, w2)
                                if w1 > 0.0 and gp > ema1 + 2.0:
                                    sc3 -= 0.15 * min(w3, w1)
                        next_cands.append((sc3, st_idx, 3, still1, still2, still3, dorm1, dorm2, dorm3))
                if len(next_cands) > 1:
                    next_cands.sort(key=lambda x: x[0], reverse=True)
                thr_sc = next_cands[0][0] - beam_margin
                new_beam = []
                seen_sigs = set()
                gi_tup = (gi,)
                gi_lb = gi - lb
                for sc, st_idx, lane_pick, still1, still2, still3, dorm1, dorm2, dorm3 in next_cands:
                    if sc < thr_sc:
                        break
                    (
                        _sc0,
                        a1, lg1, rec1, _act1, end1, rel1, ema1,
                        a2, lg2, rec2, _act2, end2, rel2, ema2,
                        a3, lg3, rec3, _act3, end3, rel3, ema3,
                        hptr,
                    ) = beam[st_idx]
                    if lane_pick == 1:
                        nact1 = (tuple(x for x in still1 if x[1] != gp) + ((gi, gp, ge),)) if still1 else ((gi, gp, ge),)
                        nend1 = max(x[2] for x in nact1)
                        nrel1 = max(rel_end_qs[x[0]] for x in nact1)
                        nema1 = float(gp) if (not a1 or dorm1) else (0.65 * ema1 + 0.35 * gp)
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            True, a2, a3, gi_tup, lg2_s, lg3_s,
                            tuple(sorted(x[0] for x in nact1)),
                            tuple(sorted(x[0] for x in still2)) if still2 else (),
                            tuple(sorted(x[0] for x in still3)) if still3 else (),
                            0,
                            _idle_bkt(a2, t_on, rel2, still2),
                            _idle_bkt(a3, t_on, rel3, still3),
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((sc, True, gi_tup, (rec1 + gi_tup)[-8:], nact1, nend1, nrel1, nema1, a2, lg2, rec2, still2, end2, rel2, ema2, a3, lg3, rec3, still3, end3, rel3, ema3, (hptr, gi_tup, (), ())))
                    elif lane_pick == 2:
                        nact2 = (tuple(x for x in still2 if x[1] != gp) + ((gi, gp, ge),)) if still2 else ((gi, gp, ge),)
                        nend2 = max(x[2] for x in nact2)
                        nrel2 = max(rel_end_qs[x[0]] for x in nact2)
                        nema2 = float(gp) if (not a2 or dorm2) else (0.65 * ema2 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            a1, True, a3, lg1_s, gi_tup, lg3_s,
                            tuple(sorted(x[0] for x in still1)) if still1 else (),
                            tuple(sorted(x[0] for x in nact2)),
                            tuple(sorted(x[0] for x in still3)) if still3 else (),
                            _idle_bkt(a1, t_on, rel1, still1),
                            0,
                            _idle_bkt(a3, t_on, rel3, still3),
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((sc, a1, lg1, rec1, still1, end1, rel1, ema1, True, gi_tup, (rec2 + gi_tup)[-8:], nact2, nend2, nrel2, nema2, a3, lg3, rec3, still3, end3, rel3, ema3, (hptr, (), gi_tup, ())))
                    else:
                        nact3 = (tuple(x for x in still3 if x[1] != gp) + ((gi, gp, ge),)) if still3 else ((gi, gp, ge),)
                        nend3 = max(x[2] for x in nact3)
                        nrel3 = max(rel_end_qs[x[0]] for x in nact3)
                        nema3 = float(gp) if (not a3 or dorm3) else (0.65 * ema3 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        sig = (
                            a1, a2, True, lg1_s, lg2_s, gi_tup,
                            tuple(sorted(x[0] for x in still1)) if still1 else (),
                            tuple(sorted(x[0] for x in still2)) if still2 else (),
                            tuple(sorted(x[0] for x in nact3)),
                            _idle_bkt(a1, t_on, rel1, still1),
                            _idle_bkt(a2, t_on, rel2, still2),
                            0,
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((sc, a1, lg1, rec1, still1, end1, rel1, ema1, a2, lg2, rec2, still2, end2, rel2, ema2, True, gi_tup, (rec3 + gi_tup)[-8:], nact3, nend3, nrel3, nema3, (hptr, (), (), gi_tup)))
                    if len(new_beam) >= bw:
                        break
                beam = new_beam
                continue

            if k_len == 2:
                i0, i1 = raw_g[0], raw_g[1]
                group = (i1, i0) if (pitches[i0] < pitches[i1] or (pitches[i0] == pitches[i1] and i0 > i1)) else (i0, i1)
            else:
                group = tuple(sorted(raw_g, key=lambda idx: (-pitches[idx], idx)))
            t_on = on_qs[group[0]]
            t_ov_thr = t_on + 0.05
            g_pitches = [pitches[gi] for gi in group]
            g_durs = [dur_qs[gi] for gi in group]
            g_ends = [max_end_qs[gi] for gi in group]
            gi_lb = max(group) - lb
            order_by_gi = sorted(range(k_len), key=lambda r: group[r])
            intra_p = [[0.0] * k_len for _ in range(k_len)]
            for r in range(k_len):
                gir = group[r]
                for q in range(k_len):
                    giq = group[q]
                    if gir > giq:
                        v = _edge_prob(gir, giq)
                        if v >= 0.0:
                            intra_p[r][q] = v

            if k_len >= 4 and (max(g_durs) / min(g_durs) >= 1.8):
                all_locs = tuple(range(k_len))
                cands_l = []
                seen_p = set()

                def _add_cand(c1, c2, c3):
                    key = (c1, c2, c3)
                    if key not in seen_p:
                        seen_p.add(key)
                        cands_l.append(key)

                _add_cand(all_locs, (), ())
                _add_cand((), all_locs, ())
                for split_k in range(1, k_len):
                    g_hi = all_locs[:split_k]
                    g_lo = all_locs[split_k:]
                    _add_cand(g_hi, g_lo, ())
                    if k_len <= 6:
                        _add_cand(g_lo, g_hi, ())
                med_d = sorted(g_durs)[k_len // 2]
                g_long = tuple(r for r in range(k_len) if g_durs[r] > med_d * 1.3)
                g_short = tuple(r for r in range(k_len) if r not in g_long)
                if g_long and g_short:
                    _add_cand(g_long, g_short, ())
                    _add_cand(g_short, g_long, ())
                if use_lane3:
                    _add_cand((), (), all_locs)
                    for split_k in range(1, k_len):
                        g_hi = all_locs[:split_k]
                        g_lo = all_locs[split_k:]
                        _add_cand(g_hi, (), g_lo)
                        _add_cand((), g_hi, g_lo)
                    if k_len <= 6:
                        for s1 in range(1, k_len - 1):
                            for s2 in range(s1 + 1, k_len):
                                _add_cand(all_locs[:s1], all_locs[s1:s2], all_locs[s2:])
                    else:
                        _add_cand(all_locs[:1], all_locs[1:-1], all_locs[-1:])
                        t1 = k_len // 3
                        t2 = (2 * k_len) // 3
                        _add_cand(all_locs[:t1], all_locs[t1:t2], all_locs[t2:])
                cands_seq = cands_l
            else:
                cands_seq = _ref_chord_partitions(k_len, use_lane3)

            cand_info = []
            for g1, g2, g3 in cands_seq:
                intra_bonus = 0.0
                active_gs = [g for g in (g1, g2, g3) if g]
                if len(active_gs) > 1:
                    means = []
                    for gx in active_gs:
                        if len(gx) > 1:
                            rx = max(g_durs[r] for r in gx) / min(g_durs[r] for r in gx)
                            if rx >= 1.8:
                                intra_bonus -= 0.35 * _log(rx)
                            means.append(_seq_mean_f64([g_durs[r] for r in gx]))
                        else:
                            means.append(float(g_durs[gx[0]]))
                    dr = max(means) / max(1e-6, min(means))
                    if dr >= 1.8:
                        intra_bonus += dur_sep_w * _log(dr)
                else:
                    dr = max(g_durs) / min(g_durs)
                    if dr >= 1.8:
                        intra_bonus -= 0.35 * _log(dr)
                metas = []
                for gx in (g1, g2, g3):
                    gx_meta = []
                    if gx:
                        gx_ord = gx if len(gx) == 1 else tuple(r for r in order_by_gi if r in gx)
                        for pos_k, r in enumerate(gx_ord):
                            if pos_k == 0:
                                gx_meta.append((r, False, 0.0))
                            else:
                                gi = group[r]
                                p_intra = cm_probs[gi]
                                ip_r = intra_p[r]
                                for prev_r in gx_ord[:pos_k]:
                                    p_intra += ip_r[prev_r]
                                gx_meta.append((r, True, p_intra))
                                margin = cm_lps[gi] - nv_lps[gi]
                                margin = 6.0 if margin > 6.0 else (-2.0 if margin < -2.0 else margin)
                                intra_bonus += cm_margin_w * (margin - cm_margin_center)
                    metas.append(tuple(gx_meta))
                p1_pts = tuple(g_pitches[r] for r in g1) if g1 else ()
                p2_pts = tuple(g_pitches[r] for r in g2) if g2 else ()
                p3_pts = tuple(g_pitches[r] for r in g3) if g3 else ()
                p1_mean = _seq_mean_f64(p1_pts) if g1 else 0.0
                p2_mean = _seq_mean_f64(p2_pts) if g2 else 0.0
                p3_mean = _seq_mean_f64(p3_pts) if g3 else 0.0
                if g1 and g2 and p2_pts[0] > p1_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p2_pts[0] - p1_pts[-1])
                if g1 and g3 and p3_pts[0] > p1_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p1_pts[-1])
                if g2 and g3 and p3_pts[0] > p2_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p2_pts[-1])
                cand_info.append((g1, g2, g3, metas[0], metas[1], metas[2], intra_bonus, p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts))

            n_distinct_durs = len({round(d * 16.0) for d in g_durs})
            chord_has_2_durs = k_len >= 2 and n_distinct_durs >= 2
            chord_has_3_durs = k_len >= 3 and n_distinct_durs >= 3
            next_cands = []
            for st_idx, st in enumerate(beam):
                (
                    sc0,
                    a1, lg1, rec1, act1, end1, rel1, ema1,
                    a2, lg2, rec2, act2, end2, rel2, ema2,
                    a3, lg3, rec3, act3, end3, rel3, ema3,
                    _hp,
                ) = st
                still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[2] > t_ov_thr)
                still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[2] > t_ov_thr)
                still3 = () if (not act3 or end3 <= t_ov_thr) else tuple(x for x in act3 if x[2] > t_ov_thr)
                w1, _i4_1, dorm1 = _idle_info(a1, t_on, rel1)
                w2, l2_idle, dorm2 = _idle_info(a2, t_on, rel2)
                w3, l3_idle, dorm3 = _idle_info(a3, t_on, rel3)
                w12 = min(w1, w2)
                w13 = min(w1, w3)
                w23 = min(w2, w3)
                st1_s = tuple((x[1], _surv_at(x[0], t_on)) for x in still1)
                st2_s = tuple((x[1], _surv_at(x[0], t_on)) for x in still2)
                st3_s = tuple((x[1], _surv_at(x[0], t_on)) for x in still3)
                has_still1 = any(sv >= 0.45 for _sp, sv in st1_s)
                has_still2 = any(sv >= 0.45 for _sp, sv in st2_s)
                has_still3 = any(sv >= 0.45 for _sp, sv in st3_s)
                p_hist1, l_first1, pj1 = [0.0] * k_len, [0.0] * k_len, [0.0] * k_len
                if a1:
                    for r in range(k_len):
                        s_p, l_f = _lane_hist_score(group[r], lg1, rec1, -1.0)
                        p_hist1[r], l_first1[r] = s_p, l_f
                        dp1 = abs(g_pitches[r] - ema1)
                        pj1[r] = -w1 * pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)
                p_hist2, l_first2, pj2 = [0.0] * k_len, [0.0] * k_len, [0.0] * k_len
                if a2:
                    for r in range(k_len):
                        s_p, l_f = _lane_hist_score(group[r], lg2, rec2, -1.2)
                        p_hist2[r], l_first2[r] = s_p, l_f
                        dp2 = abs(g_pitches[r] - ema2)
                        pj2[r] = -w2 * pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                else:
                    for r in range(k_len):
                        nv = nv_lps[group[r]]
                        l_first2[r] = 0.25 * (nv if nv > -6.0 else -6.0)
                p_hist3, l_first3, pj3 = [0.0] * k_len, [0.0] * k_len, [0.0] * k_len
                if use_lane3:
                    if a3:
                        for r in range(k_len):
                            s_p, l_f = _lane_hist_score(group[r], lg3, rec3, -1.3)
                            p_hist3[r], l_first3[r] = s_p, l_f
                            dp3 = abs(g_pitches[r] - ema3)
                            pj3[r] = -w3 * pitch_jump_w * (dp3 if dp3 < 30.0 else 30.0)
                    else:
                        for r in range(k_len):
                            nv = nv_lps[group[r]]
                            l_first3[r] = 0.25 * (nv if nv > -6.0 else -6.0)
                any_still = has_still1 or has_still2 or has_still3
                both_12_held = has_still1 and has_still2
                for ci, (g1, g2, g3, g1_meta, g2_meta, g3_meta, intra_bonus, p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts) in enumerate(cand_info):
                    if not a1 and not a2 and not a3:
                        if not g1:
                            continue
                        if g2 and p2_mean > p1_mean + _VOICE_TIE_EPS:
                            continue
                        if g3:
                            if not g2 or p3_mean > p2_mean + _VOICE_TIE_EPS or not chord_has_3_durs:
                                continue
                    elif g3 and not a3:
                        if not ((a1 or g1) and (a2 or g2)):
                            continue
                        held_plus_two_enter = (has_still1 and bool(g2) and chord_has_2_durs) or (has_still2 and bool(g1) and chord_has_2_durs)
                        if not (both_12_held or held_plus_two_enter or (g1 and g2 and chord_has_3_durs)):
                            continue
                    sc = sc0 + intra_bonus
                    if g1:
                        ov1 = max((sv for sp, sv in st1_s if sp not in p1_pts), default=0.0)
                        if ov1 > 0.0:
                            sc -= overlap_pen_w * ov1
                        if not a1:
                            for r, is_mate, p_intra in g1_meta:
                                if is_mate:
                                    sc += _log(p_intra if p_intra > min_prob else min_prob)
                        else:
                            for r, is_mate, p_intra in g1_meta:
                                if is_mate:
                                    pt = p_intra + p_hist1[r]
                                    sc += _log(pt if pt > min_prob else min_prob) + pj1[r]
                                else:
                                    sc += l_first1[r] + pj1[r]
                    if g2:
                        ov2 = max((sv for sp, sv in st2_s if sp not in p2_pts), default=0.0)
                        if ov2 > 0.0:
                            sc -= overlap_pen_w * ov2
                        if not a2:
                            sc -= open_l2_pen
                            for r, is_mate, p_intra in g2_meta:
                                if is_mate:
                                    sc += _log(p_intra if p_intra > min_prob else min_prob)
                                else:
                                    sc += l_first2[r]
                        else:
                            if l2_idle:
                                sc -= l2_idle_pen
                            elif not g1 and not g3 and not any_still:
                                sc -= l2_homophony_pen
                            for r, is_mate, p_intra in g2_meta:
                                if is_mate:
                                    pt = p_intra + p_hist2[r]
                                    sc += _log(pt if pt > min_prob else min_prob) + pj2[r]
                                else:
                                    sc += l_first2[r] + pj2[r]
                    if g3:
                        ov3 = max((sv for sp, sv in st3_s if sp not in p3_pts), default=0.0)
                        if ov3 > 0.0:
                            sc -= overlap_pen_w * ov3
                        held_plus_two = (has_still1 and bool(g2) and chord_has_2_durs) or (has_still2 and bool(g1) and chord_has_2_durs)
                        three_way_need = bool(both_12_held or held_plus_two or (g1 and g2 and chord_has_3_durs))
                        if not a3:
                            sc -= open_l3_pen
                            for r, is_mate, p_intra in g3_meta:
                                if is_mate:
                                    sc += _log(p_intra if p_intra > min_prob else min_prob)
                                else:
                                    sc += l_first3[r]
                        else:
                            if l3_idle:
                                sc -= max(l3_idle_p, open_l3_pen)
                            elif not three_way_need:
                                sc -= l3_homo_p
                            for r, is_mate, p_intra in g3_meta:
                                if is_mate:
                                    pt = p_intra + p_hist3[r]
                                    sc += _log(pt if pt > min_prob else min_prob) + pj3[r]
                                else:
                                    sc += l_first3[r] + pj3[r]
                    if a1 and a2 and w12 > 0.0:
                        if g1 and not g2 and p1_mean < ema2 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15 * w12
                        elif g2 and not g1 and p2_mean > ema1 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15 * w12
                    if a3:
                        if g1 and not g3 and w13 > 0.0 and p1_mean < ema3 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15 * w13
                        if g2 and not g3 and w23 > 0.0 and p2_mean < ema3 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15 * w23
                        if g3 and not g2 and a2 and w23 > 0.0 and p3_mean > ema2 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15 * w23
                        if g3 and not g1 and a1 and w13 > 0.0 and p3_mean > ema1 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15 * w13
                    next_cands.append((sc, st_idx, ci, still1, still2, still3, dorm1, dorm2, dorm3))
            next_cands.sort(key=lambda x: x[0], reverse=True)
            thr_sc = next_cands[0][0] - beam_margin
            new_beam = []
            seen_sigs = set()
            for sc, st_idx, ci, still1, still2, still3, dorm1, dorm2, dorm3 in next_cands:
                if sc < thr_sc:
                    break
                (
                    _sc0,
                    a1, lg1, rec1, _act1, end1, rel1, ema1,
                    a2, lg2, rec2, _act2, end2, rel2, ema2,
                    a3, lg3, rec3, _act3, end3, rel3, ema3,
                    hptr,
                ) = beam[st_idx]
                g1, g2, g3, _m1, _m2, _m3, _ib, p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts = cand_info[ci]
                if g1:
                    g1_gi = tuple(group[r] for r in g1)
                    na1, nlg1, nrec1 = True, g1_gi, (rec1 + g1_gi)[-8:]
                    new_a1 = tuple((group[r], g_pitches[r], g_ends[r]) for r in g1)
                    nact1 = (tuple(x for x in still1 if x[1] not in p1_pts) + new_a1) if still1 else new_a1
                    nend1 = max(x[2] for x in nact1)
                    nrel1 = max(rel_end_qs[x[0]] for x in nact1)
                    nema1 = p1_mean if (not a1 or dorm1) else (0.65 * ema1 + 0.35 * p1_mean)
                else:
                    g1_gi = ()
                    na1, nlg1, nrec1, nact1, nend1, nrel1, nema1 = a1, lg1, rec1, still1, end1, rel1, ema1
                if g2:
                    g2_gi = tuple(group[r] for r in g2)
                    na2, nlg2, nrec2 = True, g2_gi, (rec2 + g2_gi)[-8:]
                    new_a2 = tuple((group[r], g_pitches[r], g_ends[r]) for r in g2)
                    nact2 = (tuple(x for x in still2 if x[1] not in p2_pts) + new_a2) if still2 else new_a2
                    nend2 = max(x[2] for x in nact2)
                    nrel2 = max(rel_end_qs[x[0]] for x in nact2)
                    nema2 = p2_mean if (not a2 or dorm2) else (0.65 * ema2 + 0.35 * p2_mean)
                else:
                    g2_gi = ()
                    na2, nlg2, nrec2, nact2, nend2, nrel2, nema2 = a2, lg2, rec2, still2, end2, rel2, ema2
                if g3:
                    g3_gi = tuple(group[r] for r in g3)
                    na3, nlg3, nrec3 = True, g3_gi, (rec3 + g3_gi)[-8:]
                    new_a3 = tuple((group[r], g_pitches[r], g_ends[r]) for r in g3)
                    nact3 = (tuple(x for x in still3 if x[1] not in p3_pts) + new_a3) if still3 else new_a3
                    nend3 = max(x[2] for x in nact3)
                    nrel3 = max(rel_end_qs[x[0]] for x in nact3)
                    nema3 = p3_mean if (not a3 or dorm3) else (0.65 * ema3 + 0.35 * p3_mean)
                else:
                    g3_gi = ()
                    na3, nlg3, nrec3, nact3, nend3, nrel3, nema3 = a3, lg3, rec3, still3, end3, rel3, ema3
                lg1_s = nlg1 if (nlg1 and nlg1[-1] >= gi_lb) else ()
                lg2_s = nlg2 if (nlg2 and nlg2[-1] >= gi_lb) else ()
                lg3_s = nlg3 if (nlg3 and nlg3[-1] >= gi_lb) else ()
                sig = (
                    na1, na2, na3, lg1_s, lg2_s, lg3_s,
                    tuple(sorted(x[0] for x in nact1)) if nact1 else (),
                    tuple(sorted(x[0] for x in nact2)) if nact2 else (),
                    tuple(sorted(x[0] for x in nact3)) if nact3 else (),
                    _idle_bkt(na1, t_on, nrel1, nact1),
                    _idle_bkt(na2, t_on, nrel2, nact2),
                    _idle_bkt(na3, t_on, nrel3, nact3),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                new_beam.append((sc, na1, nlg1, nrec1, nact1, nend1, nrel1, nema1, na2, nlg2, nrec2, nact2, nend2, nrel2, nema2, na3, nlg3, nrec3, nact3, nend3, nrel3, nema3, (hptr, g1_gi, g2_gi, g3_gi)))
                if len(new_beam) >= bw:
                    break
            beam = new_beam
        best_ptr = beam[0][-1]
        while best_ptr is not None:
            prev_ptr, g1_gi, g2_gi, g3_gi = best_ptr
            for gi in g1_gi:
                qnotes[gi].voice = 1
            for gi in g2_gi:
                qnotes[gi].voice = 2
            for gi in g3_gi:
                qnotes[gi].voice = 3
            best_ptr = prev_ptr


def _ref_decode_durations_and_voices_coupled(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    staff_ids: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    qnotes: List[QuantizedNote],
    *,
    acc_v_spec: Optional[np.ndarray] = None,
    voice_lookback_logp: Optional[np.ndarray] = None,
    voice_logits: Optional[np.ndarray] = None,
    full_window_pointer: Optional[bool] = None,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    top_k: int = 4,
    reg_weight: float = 0.0,
    reg_sigma: float = 0.35,
    lane_next_onset_bonus: float = 2.20,
    pedal_lane_next_onset_bonus: Optional[float] = 2.90,
    bar_fill_bonus: float = 0.50,
    lane_overlap_pen: float = 1.40,
    chord_dur_pool_w: float = 0.0,
    max_lane_match_q: float = 8.05,
    restrict_to_top_k: bool = True,
    pedal_only_lane: bool = False,
    max_voices_per_staff: int = 3,
    open_voice3_penalty: float = 1.35,
    l3_homophony_pen: float = 0.40,
    beam_width: int = 8,
    second_voice_pass: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(notes)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool), np.empty(0, dtype=np.int32)
    cand_info = compute_duration_candidates(
        notes, grid, onset_beats, duration_logits, duration_log_q, is_grace,
        pedals=pedals, offset_semantics=offset_semantics, reg_weight=reg_weight, reg_sigma=reg_sigma, top_k=top_k,
    )
    init_durs = cand_info["top_k_durs"][:, 0]
    is_grace_out = cand_info["is_grace_out"]
    dur_probs_1 = cand_info["dur_probs"]
    _, _, qpbs_raw, _ = grid.beats_to_bars_and_beats(onset_beats)
    qpbs_list = np.maximum(0.0625, qpbs_raw).tolist()
    for i in range(n):
        d_q = float(init_durs[i])
        qnotes[i].duration_quarter = d_q
        qnotes[i].duration_beat = d_q / qpbs_list[i]
        qnotes[i].is_grace = bool(is_grace_out[i])
    _ref_assign_voices_structured(
        qnotes, acc_v_spec=acc_v_spec, voice_lookback_logp=voice_lookback_logp,
        voice_logits=voice_logits, full_window_pointer=full_window_pointer,
        beam_width=beam_width, max_voices_per_staff=max_voices_per_staff,
        open_voice3_penalty=open_voice3_penalty, l3_homophony_pen=l3_homophony_pen,
        dur_probs=dur_probs_1,
    )
    voice_ids = np.array([int(qn.voice) for qn in qnotes], dtype=np.int64)
    dur_quarters, is_grace_final, dur_classes, adj_scores_1 = refine_durations_by_voice_lane(
        cand_info, staff_ids, voice_ids,
        lane_next_onset_bonus=lane_next_onset_bonus, pedal_lane_next_onset_bonus=pedal_lane_next_onset_bonus,
        bar_fill_bonus=bar_fill_bonus, lane_overlap_pen=lane_overlap_pen, chord_dur_pool_w=chord_dur_pool_w,
        max_lane_match_q=max_lane_match_q, restrict_to_top_k=restrict_to_top_k, pedal_only_lane=pedal_only_lane,
        return_scores=True,
    )
    for i in range(n):
        d_q = float(dur_quarters[i])
        qnotes[i].duration_quarter = d_q
        qnotes[i].duration_beat = d_q / qpbs_list[i]
        qnotes[i].is_grace = bool(is_grace_final[i])
    if second_voice_pass and int(max_voices_per_staff) > 1:
        dur_probs_2 = _softmax_masked_rows(adj_scores_1, is_grace_final)
        prob_diff_max = np.max(np.abs(dur_probs_2 - dur_probs_1), axis=1)
        changed_mask = (dur_quarters != init_durs) | (is_grace_final != is_grace_out) | (prob_diff_max > 0.05)
        if np.any(changed_mask):
            q_staves_arr = np.array([int(qn.staff) for qn in qnotes], dtype=np.int64)
            active_staves = tuple(st for st in (1, 2) if bool(np.any(changed_mask & (q_staves_arr == st))))
            if active_staves:
                _ref_assign_voices_structured(
                    qnotes, acc_v_spec=acc_v_spec, voice_lookback_logp=voice_lookback_logp,
                    voice_logits=voice_logits, full_window_pointer=full_window_pointer,
                    beam_width=beam_width, max_voices_per_staff=max_voices_per_staff,
                    open_voice3_penalty=open_voice3_penalty, l3_homophony_pen=l3_homophony_pen,
                    dur_probs=dur_probs_2,
                    _active_staves=active_staves,
                )
                new_voice_ids = np.array([int(qn.voice) for qn in qnotes], dtype=np.int64)
                if not np.array_equal(new_voice_ids, voice_ids):
                    dur_quarters, is_grace_final, dur_classes = refine_durations_by_voice_lane(
                        cand_info, staff_ids, new_voice_ids,
                        lane_next_onset_bonus=lane_next_onset_bonus, pedal_lane_next_onset_bonus=pedal_lane_next_onset_bonus,
                        bar_fill_bonus=bar_fill_bonus, lane_overlap_pen=lane_overlap_pen, chord_dur_pool_w=chord_dur_pool_w,
                        max_lane_match_q=max_lane_match_q, restrict_to_top_k=restrict_to_top_k, pedal_only_lane=pedal_only_lane,
                    )
                    for i in range(n):
                        d_q = float(dur_quarters[i])
                        qnotes[i].duration_quarter = d_q
                        qnotes[i].duration_beat = d_q / qpbs_list[i]
                        qnotes[i].is_grace = bool(is_grace_final[i])
    return dur_quarters, is_grace_final, dur_classes


# ---------------------------------------------------------------------------
# Fixture Builders
# ---------------------------------------------------------------------------
def _make_grid(num_bars: int = 16, ibi: float = 0.5) -> BeatGridV2:
    nb = num_bars * 4 + 1
    return BeatGridV2(
        beats_sec=[i * ibi for i in range(nb)],
        downbeat_indices=list(range(0, nb, 4)),
        metre_segments=[MetreSegment(0, num_bars + 2, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=60.0 / ibi,
        beat_confidences=[1.0] * nb,
    )


def _make_synthetic_case(
    rng: np.random.Generator,
    n_notes: int,
    *,
    full_window: bool = False,
    exact_ties: bool = False,
    grace_frac: float = 0.08,
    chord_max: int = 5,
    bars: int = 16,
) -> dict:
    grid = _make_grid(num_bars=max(bars, n_notes // 8 + 4), ibi=0.5)
    notes: List[NoteEvent] = []
    qnotes: List[QuantizedNote] = []
    onset_beats = np.zeros((n_notes,), dtype=np.float64)
    staff_ids = np.zeros((n_notes,), dtype=np.int64)
    is_grace = np.zeros((n_notes,), dtype=bool)
    pitch_pool = list(range(36, 92))

    cur_q = 0.0
    idx = 0
    while idx < n_notes:
        k = min(n_notes - idx, int(rng.integers(1, chord_max + 1)))
        pitches = rng.choice(pitch_pool, size=k, replace=False)
        for pk in pitches:
            st = 0 if int(pk) >= 60 else 1
            if rng.random() < 0.12:
                st = 1 - st
            gr = bool(rng.random() < grace_frac)
            dq = float(rng.choice([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]))
            on_s = cur_q * 0.5
            off_s = on_s + max(0.06, dq * 0.5)
            nid = f"n_{idx}"
            notes.append(NoteEvent(on_s, off_s, int(pk), 72, nid))
            qnotes.append(
                QuantizedNote(
                    note_id=nid, pitch=int(pk), onset_sec=on_s, offset_sec=off_s, velocity=72,
                    onset_beat=cur_q, duration_beat=dq, onset_quarter=cur_q, duration_quarter=dq,
                    measure=int(cur_q // 4), beat_in_measure=float(cur_q % 4),
                    subdivision=4, staff=st + 1, voice=1, is_grace=gr,
                )
            )
            onset_beats[idx] = cur_q
            staff_ids[idx] = st
            is_grace[idx] = gr
            idx += 1
        cur_q += float(rng.choice([0.25, 0.5, 0.75, 1.0, 1.5]))

    dur_logits = rng.normal(0.0, 1.5, size=(n_notes, NUM_DURATION_CLASSES)).astype(np.float32)
    dur_log_q = np.log2(np.array([q.duration_quarter for q in qnotes], dtype=np.float32) + 1e-4)
    if exact_ties:
        dur_logits[:] = 0.0
        dur_logits[:, 3] = 1.0
        dur_logits[:, 5] = 1.0  # exact tie between duration class 3 and 5
        dur_log_q[:] = math.log2(0.75)

    lb_dim = (M2_WINDOW_NOTES - 1) if full_window else M2_VOICE_LOOKBACK
    if exact_ties:
        v_lb = np.full((n_notes, lb_dim), -2.5, dtype=np.float32)
        v_spec = np.full((n_notes, 2), -1.5, dtype=np.float32)
    else:
        v_lb = rng.normal(-2.2, 1.4, size=(n_notes, lb_dim)).astype(np.float32)
        # Mask invalid lags & cross-staff lags cleanly as in training
        for i in range(n_notes):
            for d in range(1, lb_dim + 1):
                j = i - d
                if j < 0 or staff_ids[j] != staff_ids[i]:
                    v_lb[i, d - 1] = -1e9
        v_spec = rng.normal(-1.4, 0.8, size=(n_notes, 2)).astype(np.float32)

    pedals = [PedalInterval(0.25 * (4 * k), 0.25 * (4 * k + 3.2)) for k in range(int(cur_q // 4) + 1)]
    return {
        "notes": notes, "grid": grid, "onset_beats": onset_beats, "staff_ids": staff_ids,
        "dur_logits": dur_logits, "dur_log_q": dur_log_q, "is_grace": is_grace,
        "qnotes": qnotes, "v_lb": v_lb, "v_spec": v_spec, "pedals": pedals,
    }


def _assert_equal_results(
    ref_qn: Sequence[QuantizedNote],
    opt_qn: Sequence[QuantizedNote],
    ref_out: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    opt_out: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> None:
    assert [q.voice for q in opt_qn] == [q.voice for q in ref_qn]
    assert [q.duration_quarter for q in opt_qn] == [q.duration_quarter for q in ref_qn]
    assert [q.duration_beat for q in opt_qn] == [q.duration_beat for q in ref_qn]
    assert [q.is_grace for q in opt_qn] == [q.is_grace for q in ref_qn]
    if ref_out is not None and opt_out is not None:
        assert np.array_equal(opt_out[0], ref_out[0])
        assert np.array_equal(opt_out[1], ref_out[1])
        assert np.array_equal(opt_out[2], ref_out[2])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_assign_voices_randomized_and_adversarial_parity() -> None:
    rng = np.random.default_rng(20261212)
    configs = [
        dict(n_notes=60, full_window=False, exact_ties=False, grace_frac=0.10, chord_max=5),
        dict(n_notes=90, full_window=True, exact_ties=False, grace_frac=0.05, chord_max=6),
        dict(n_notes=48, full_window=False, exact_ties=True, grace_frac=0.15, chord_max=4),
        dict(n_notes=75, full_window=True, exact_ties=True, grace_frac=0.0, chord_max=5),
        dict(n_notes=180, full_window=True, exact_ties=False, grace_frac=0.08, chord_max=4),
    ]
    for cfg in configs:
        for max_v in (1, 2, 3):
            case = _make_synthetic_case(rng, **cfg)
            qn_ref = copy.deepcopy(case["qnotes"])
            qn_opt = copy.deepcopy(case["qnotes"])
            _ref_assign_voices_structured(
                qn_ref, acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"],
                max_voices_per_staff=max_v,
            )
            assign_voices_structured(
                qn_opt, acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"],
                max_voices_per_staff=max_v,
            )
            _assert_equal_results(qn_ref, qn_opt)

    # Codex [P1] exact ULP tie-break regression: equal-duration 4-note chord on staff 1
    for rep_pitches in ((72, 70, 68, 66), (76, 74, 72, 71, 69)):
        sn_ref = [
            SimpleNamespace(pitch=p, staff=1, onset_quarter=0.0, duration_quarter=1.0, is_grace=False)
            for p in rep_pitches
        ]
        sn_opt = copy.deepcopy(sn_ref)
        _ref_assign_voices_structured(sn_ref)
        assign_voices_structured(sn_opt)
        assert [q.voice for q in sn_opt] == [q.voice for q in sn_ref]

    # Codex [P3] type hints must resolve cleanly under typing.get_type_hints
    assert len(typing.get_type_hints(assign_voices_structured)) >= 12
    assert len(typing.get_type_hints(m2d._build_partition_meta)) >= 2


def test_assign_voices_legacy_edge_dict_and_3voice_activation_parity() -> None:
    rng = np.random.default_rng(9991)
    case = _make_synthetic_case(rng, n_notes=40, full_window=False, chord_max=4)
    # Build held + 3-distinct-duration polyphonic chords and legacy edge_sum/edge_w dict
    edge_sum: Dict[Tuple[int, int], float] = {}
    edge_w: Dict[Tuple[int, int], float] = {}
    qns = case["qnotes"]
    for i in range(len(qns)):
        for d in range(1, min(6, i + 1)):
            edge_sum[(i, i - d)] = float(rng.uniform(-4.0, -0.3))
            edge_w[(i, i - d)] = 1.0
    qn_ref = copy.deepcopy(qns)
    qn_opt = copy.deepcopy(qns)
    _ref_assign_voices_structured(qn_ref, edge_sum=edge_sum, edge_w=edge_w, acc_v_spec=case["v_spec"], max_voices_per_staff=3)
    assign_voices_structured(qn_opt, edge_sum=edge_sum, edge_w=edge_w, acc_v_spec=case["v_spec"], max_voices_per_staff=3)
    _assert_equal_results(qn_ref, qn_opt)

    # Explicit 3-voice activation fixture (held notes + 3 distinct durations)
    tri_qns = [
        QuantizedNote("t0", 76, 0.0, 2.0, 72, 0.0, 4.0, 0.0, 4.0, 0, 0.0, 4, 1, 1),
        QuantizedNote("t1", 69, 0.0, 1.0, 72, 0.0, 2.0, 0.0, 2.0, 0, 0.0, 4, 1, 1),
        QuantizedNote("t2", 60, 0.0, 0.25, 72, 0.0, 0.5, 0.0, 0.5, 0, 0.0, 4, 1, 1),
        QuantizedNote("t3", 64, 0.25, 0.5, 72, 0.5, 0.5, 0.5, 0.5, 0, 0.5, 4, 1, 1),
        QuantizedNote("t4", 62, 0.5, 0.75, 72, 1.0, 0.5, 1.0, 0.5, 0, 1.0, 4, 1, 1),
        QuantizedNote("t5", 71, 1.0, 2.0, 72, 2.0, 2.0, 2.0, 2.0, 0, 2.0, 4, 1, 1),
    ]
    v_lb_3 = np.full((len(tri_qns), M2_VOICE_LOOKBACK), -2.5, dtype=np.float32)
    v_lb_3[3, 0] = -0.05  # strong t2 -> t3 continuity
    v_lb_3[4, 0] = -0.05  # strong t3 -> t4 continuity
    v_lb_3[5, 3] = -0.05  # strong t1 -> t5 continuity
    v_spec_3 = np.full((len(tri_qns), 2), -2.0, dtype=np.float32)
    r_3, o_3 = copy.deepcopy(tri_qns), copy.deepcopy(tri_qns)
    _ref_assign_voices_structured(r_3, acc_v_spec=v_spec_3, voice_lookback_logp=v_lb_3, max_voices_per_staff=3)
    assign_voices_structured(o_3, acc_v_spec=v_spec_3, voice_lookback_logp=v_lb_3, max_voices_per_staff=3)
    _assert_equal_results(r_3, o_3)
    assert len({q.voice for q in o_3}) == 3


def test_assign_voices_large_500k_memoryview_parity() -> None:
    # Force memoryview path: n * lb > 500_000 (1050 * 511 = 536,550 > 500,000)
    rng = np.random.default_rng(7711)
    case = _make_synthetic_case(rng, n_notes=1050, full_window=True, grace_frac=0.05, chord_max=4, bars=260)
    assert case["v_lb"].shape[0] * case["v_lb"].shape[1] > 500_000
    qn_ref = copy.deepcopy(case["qnotes"])
    qn_opt = copy.deepcopy(case["qnotes"])
    _ref_assign_voices_structured(qn_ref, acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"])
    assign_voices_structured(qn_opt, acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"])
    _assert_equal_results(qn_ref, qn_opt)


def test_coupled_decode_full_parity_and_skip_behavior() -> None:
    rng = np.random.default_rng(4242)
    for seed_idx in range(12):
        case = _make_synthetic_case(
            rng, n_notes=65, full_window=(seed_idx % 2 == 0), exact_ties=(seed_idx % 4 == 0), chord_max=5
        )
        qn_ref = copy.deepcopy(case["qnotes"])
        qn_opt = copy.deepcopy(case["qnotes"])
        out_ref = _ref_decode_durations_and_voices_coupled(
            case["notes"], case["grid"], case["onset_beats"], case["staff_ids"],
            case["dur_logits"], case["dur_log_q"], case["is_grace"], qn_ref,
            acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"],
            pedals=case["pedals"], chord_dur_pool_w=0.25 if (seed_idx % 3 == 0) else 0.0,
        )
        out_opt = decode_durations_and_voices_coupled(
            case["notes"], case["grid"], case["onset_beats"], case["staff_ids"],
            case["dur_logits"], case["dur_log_q"], case["is_grace"], qn_opt,
            acc_v_spec=case["v_spec"], voice_lookback_logp=case["v_lb"],
            pedals=case["pedals"], chord_dur_pool_w=0.25 if (seed_idx % 3 == 0) else 0.0,
        )
        _assert_equal_results(qn_ref, qn_opt, out_ref, out_opt)

    # Identical-pass skip test: confident durations & zero lane-change skips 2nd assign_voices_structured
    case_skip = _make_synthetic_case(rng, n_notes=32, full_window=False)
    case_skip["dur_logits"][:] = -20.0
    case_skip["dur_logits"][:, 4] = 20.0  # dominant class everywhere; refine keeps identical init_durs
    qn_s_ref = copy.deepcopy(case_skip["qnotes"])
    qn_s_opt = copy.deepcopy(case_skip["qnotes"])
    out_sr = _ref_decode_durations_and_voices_coupled(
        case_skip["notes"], case_skip["grid"], case_skip["onset_beats"], case_skip["staff_ids"],
        case_skip["dur_logits"], case_skip["dur_log_q"], case_skip["is_grace"], qn_s_ref,
        acc_v_spec=case_skip["v_spec"], voice_lookback_logp=case_skip["v_lb"],
        lane_next_onset_bonus=0.0, bar_fill_bonus=0.0, lane_overlap_pen=0.0,
    )
    calls: List[Tuple[int, ...]] = []
    orig_fn = m2d.assign_voices_structured

    def _spy_assign(*args, **kwargs):
        calls.append(tuple(kwargs.get("_active_staves", (1, 2))))
        return orig_fn(*args, **kwargs)

    with patch.object(m2d, "assign_voices_structured", side_effect=_spy_assign):
        out_so = decode_durations_and_voices_coupled(
            case_skip["notes"], case_skip["grid"], case_skip["onset_beats"], case_skip["staff_ids"],
            case_skip["dur_logits"], case_skip["dur_log_q"], case_skip["is_grace"], qn_s_opt,
            acc_v_spec=case_skip["v_spec"], voice_lookback_logp=case_skip["v_lb"],
            lane_next_onset_bonus=0.0, bar_fill_bonus=0.0, lane_overlap_pen=0.0,
        )
    assert len(calls) == 1  # Pass 2 completely skipped!
    _assert_equal_results(qn_s_ref, qn_s_opt, out_sr, out_so)

    # Deterministic single-staff change test: modify only staff 1 durations -> Pass 2 runs _active_staves=(1,) ONLY!
    idx_1q = min(range(len(DURATION_QUARTERS_VOCAB)), key=lambda i: abs(DURATION_QUARTERS_VOCAB[i] - 1.0))
    idx_2q = min(range(len(DURATION_QUARTERS_VOCAB)), key=lambda i: abs(DURATION_QUARTERS_VOCAB[i] - 2.0))
    grid_st1 = _make_grid(num_bars=4, ibi=0.5)
    notes_st1 = [
        NoteEvent(0.0, 0.45, 74, 72, "s1_a"),
        NoteEvent(0.5, 0.95, 72, 72, "s1_b"),
        NoteEvent(0.0, 0.45, 48, 72, "s2_a"),
        NoteEvent(0.5, 0.95, 48, 72, "s2_b"),
    ]
    on_b_st1 = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    st_st1 = np.array([0, 0, 1, 1], dtype=np.int64)
    is_gr_st1 = np.zeros(4, dtype=bool)
    dur_lg_st1 = np.full((4, NUM_DURATION_CLASSES), -20.0, dtype=np.float32)
    dur_lg_st1[0, idx_2q] = 2.0   # Stage 1 init_durs[0] == 2.0q (backed by dur_log_q = log2(2.0))
    dur_lg_st1[0, idx_1q] = 1.9   # Stage 3 lane-refinement flips s1_a to 1.0q -> triggers staff-1 Pass 2
    dur_lg_st1[1, idx_1q] = 20.0
    dur_lg_st1[2, idx_1q] = 20.0
    dur_lg_st1[3, idx_1q] = 20.0
    dur_lq_st1 = np.array([math.log2(2.0), math.log2(1.0), math.log2(1.0), math.log2(1.0)], dtype=np.float32)
    qn_st1_tmpl = [
        QuantizedNote("s1_a", 74, 0.0, 0.45, 72, 0.0, 2.0, 0.0, 2.0, 1, 0.0, 4, 1, 1),
        QuantizedNote("s1_b", 72, 0.5, 0.95, 72, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 4, 1, 1),
        QuantizedNote("s2_a", 48, 0.0, 0.45, 72, 0.0, 1.0, 0.0, 1.0, 1, 0.0, 4, 2, 1),
        QuantizedNote("s2_b", 48, 0.5, 0.95, 72, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 4, 2, 1),
    ]
    v_spec_st1 = np.full((4, 2), -1.5, dtype=np.float32)
    v_spec_st1[1, 0] = -6.0  # keep s1_a & s1_b in same lane despite Pass-1 overlap so Stage 3 resolves overlap
    v_lb_st1 = np.full((4, M2_VOICE_LOOKBACK), -2.5, dtype=np.float32)
    v_lb_st1[1, 0] = -0.05  # s1_a -> s1_b same lane
    v_lb_st1[3, 0] = -0.05  # s2_a -> s2_b same lane

    qn_p_ref = copy.deepcopy(qn_st1_tmpl)
    qn_p_opt = copy.deepcopy(qn_st1_tmpl)
    out_pr = _ref_decode_durations_and_voices_coupled(
        notes_st1, grid_st1, on_b_st1, st_st1, dur_lg_st1, dur_lq_st1, is_gr_st1, qn_p_ref,
        acc_v_spec=v_spec_st1, voice_lookback_logp=v_lb_st1,
        lane_next_onset_bonus=5.0, bar_fill_bonus=0.0, lane_overlap_pen=5.0,
    )
    calls2: List[Tuple[int, ...]] = []

    def _spy_assign2(*args, **kwargs):
        calls2.append(tuple(kwargs.get("_active_staves", (1, 2))))
        return orig_fn(*args, **kwargs)

    with patch.object(m2d, "assign_voices_structured", side_effect=_spy_assign2):
        out_po = decode_durations_and_voices_coupled(
            notes_st1, grid_st1, on_b_st1, st_st1, dur_lg_st1, dur_lq_st1, is_gr_st1, qn_p_opt,
            acc_v_spec=v_spec_st1, voice_lookback_logp=v_lb_st1,
            lane_next_onset_bonus=5.0, bar_fill_bonus=0.0, lane_overlap_pen=5.0,
        )
    assert calls2 == [(1, 2), (1,)]
    _assert_equal_results(qn_p_ref, qn_p_opt, out_pr, out_po)


def test_compute_next_group_gaps_exact_parity() -> None:
    """Verify vectorized `_compute_next_group_gaps` matches exact scalar `0b5c7d8` oracle."""
    def _ref_next_group_gaps(
        group_keys: np.ndarray,
        ob_key: np.ndarray,
        onset_q: np.ndarray,
        on_sec: np.ndarray,
        ignore_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(ob_key)
        next_q = np.full(n, 16.0, dtype=np.float64)
        next_sec = np.full(n, 4.0, dtype=np.float64)
        by_gk: Dict[int, Dict[int, List[int]]] = {}
        for i in range(n):
            if ignore_mask is not None and bool(ignore_mask[i]):
                continue
            gk = int(group_keys[i])
            ok = int(ob_key[i])
            by_gk.setdefault(gk, {}).setdefault(ok, []).append(i)
        for ob_map in by_gk.values():
            keys_sorted = sorted(ob_map.keys())
            for ki in range(len(keys_sorted) - 1):
                g_cur = ob_map[keys_sorted[ki]]
                g_nxt = ob_map[keys_sorted[ki + 1]]
                nxt_q = sum(float(onset_q[j]) for j in g_nxt) / float(len(g_nxt))
                nxt_sec = min(float(on_sec[j]) for j in g_nxt)
                for i in g_cur:
                    next_q[i] = max(0.0625, nxt_q - float(onset_q[i]))
                    next_sec[i] = max(0.02, nxt_sec - float(on_sec[i]))
        return next_q, next_sec

    rng = np.random.default_rng(31415)
    for trial in range(10):
        n = 120 if trial > 0 else 18
        group_keys = rng.integers(0, 6, size=n, dtype=np.int64)
        # Ensure multi-note groups, unsorted order, duplicate keys, and isolated trailing keys
        ob_key = rng.integers(0, 14, size=n, dtype=np.int64) * 48
        onset_q = (ob_key.astype(np.float64) / 48.0) + rng.normal(0.0, 0.02, size=n)
        on_sec = onset_q * 0.5 + rng.uniform(-0.015, 0.02, size=n)
        ignore_mask = (rng.random(n) < 0.2) if (trial % 2 == 0) else None
        if trial == 0:
            # All notes in a single group or all ignored -> defaults (16.0, 4.0)
            ignore_mask = np.ones(n, dtype=bool)
            ignore_mask[0] = False

        rq, rs = _ref_next_group_gaps(group_keys, ob_key, onset_q, on_sec, ignore_mask=ignore_mask)
        oq, os_ = m2d._compute_next_group_gaps(group_keys, ob_key, onset_q, on_sec, ignore_mask=ignore_mask)
        np.testing.assert_allclose(oq, rq, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(os_, rs, atol=1e-12, rtol=0.0)


def test_chord_partitions_cache_bounded_lru() -> None:
    assert _CHORD_PARTITIONS_CACHE_MAXSIZE == 4096
    _CHORD_PARTITIONS_CACHE.clear()
    _CHORD_META_CACHE.clear()
    try:
        with patch.object(m2d, "_CHORD_PARTITIONS_CACHE_MAXSIZE", 8):
            for k in range(2, 16):
                got = _get_static_chord_partitions(k, use_lane3=True)
                assert got == _ref_chord_partitions(k, use_lane3=True)
                assert len(_CHORD_PARTITIONS_CACHE) <= 8
            assert len(_CHORD_PARTITIONS_CACHE) == 8
            # Verify LRU behavior: oldest keys evicted, newest 8 kept; touching oldest refreshes it
            oldest_key = next(iter(_CHORD_PARTITIONS_CACHE))
            _ = _get_static_chord_partitions(oldest_key[0], use_lane3=oldest_key[1])
            assert list(_CHORD_PARTITIONS_CACHE.keys())[-1] == oldest_key
            _ = _get_static_chord_partitions(16, use_lane3=False)
            assert oldest_key in _CHORD_PARTITIONS_CACHE
            assert len(_CHORD_PARTITIONS_CACHE) == 8
    finally:
        _CHORD_PARTITIONS_CACHE.clear()
        _CHORD_META_CACHE.clear()

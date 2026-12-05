"""Structured Pass-1 & Pass-2 decoders and Top-K grid parsimony scorer for Model 2 v0.1.0.

Decoders:
  1. `decode_onsets_structured`: Chord-clustered (<=35 ms) onset pooling + 2-state binary/ternary
     beat-subdivision consistency Viterbi DP.
  2. `decode_staves_viterbi`: Slice-level Viterbi hybrid staff decoder combining Pass-1 `staff_logits`
     with physical hand-span (<=12 semitones soft penalty), hand-crossing, and rapid-jump costs.
  3. `decode_durations_structured`: Fuses Pass-2 `duration_logits` and `duration_log_q` with
     same-pitch next-onset capping and gentle next-same-staff / bar-fill bonuses.
  4. `assign_voices_structured`: Whole-staff persistent-lane voice assignment using stitched
     lookback affinities + `acc_v_spec` (`new_voice`, `chord_mate`) + overlap & pitch continuity
     (no forced duration-bucket splits).
  5. `decode_pitch_spelling_neural`: Neural diatonic-step decoding with hard `|alter| <= 2` masking
     and `ps13` fallback.
  6. `score_grid_parsimony_with_pass1`: Fast Pass-1 scorer returning
     `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` for Top-K reranking.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..pitch import spell_pitches_ps13
from ..types import NoteEvent, PedalInterval, QuantizedNote
from .beatgrid_v2 import BeatGridV2
from .features import encode_note_window_features
from .model2_nnx import NoteRefinerPass1NNX, TwoPassNoteRefinerNNX
from .vocab import (
    DURATION_LOG2_ARR,
    DURATION_QUARTERS_VOCAB,
    M2_STRIDE_NOTES,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_ONSET_CLASSES,
    NUM_SPELLING_STEPS,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
    ONSET_OFFSET_ARR,
    ONSET_OFFSET_BEATS,
    spelling_step_to_alter_octave,
)

# ---------------------------------------------------------------------------
# Precomputed onset-class tables (binary vs ternary modes & extreme subdivisions)
# ---------------------------------------------------------------------------
_N_OFFSET_CLASSES: int = len(ONSET_OFFSET_BEATS)  # 27


def _build_onset_mode_penalties() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(binary_pen, ternary_pen, extreme_mask)` over all 29 onset classes."""
    bin_pen = np.zeros((NUM_ONSET_CLASSES,), dtype=np.float64)
    ter_pen = np.zeros((NUM_ONSET_CLASSES,), dtype=np.float64)
    extreme = np.zeros((NUM_ONSET_CLASSES,), dtype=bool)

    for idx, val in enumerate(ONSET_OFFSET_BEATS):
        av = abs(float(val))
        # On-beat integer offsets {-1, 0, +1}: free in both modes
        if av < 1e-4 or abs(av - 1.0) < 1e-4:
            continue
        # Half-beat (±0.5): native binary, also sextuplet-compatible (3/6) in ternary
        if abs(av - 0.5) < 1e-4:
            ter_pen[idx] = -0.10
            continue
        # Check pure binary (denominators 4 and 8)
        is_quarter_sub = abs(av * 4.0 - round(av * 4.0)) < 1e-3
        is_eighth_sub = abs(av * 8.0 - round(av * 8.0)) < 1e-3
        # Check ternary (denominators 3, 6, 12)
        is_third_sub = abs(av * 3.0 - round(av * 3.0)) < 1e-3
        is_sixth_sub = abs(av * 6.0 - round(av * 6.0)) < 1e-3
        is_twelfth_sub = abs(av * 12.0 - round(av * 12.0)) < 1e-3

        if is_quarter_sub or is_eighth_sub:
            ter_pen[idx] = -0.85
            if not is_quarter_sub:
                extreme[idx] = True  # ±1/8, ±3/8, ±5/8, ±7/8
        elif is_third_sub or is_sixth_sub or is_twelfth_sub:
            bin_pen[idx] = -0.85
            if not is_third_sub and not is_sixth_sub:
                extreme[idx] = True  # ±1/12

    # Mild penalty on fallback so rational classes win unless genuinely off-grid
    bin_pen[ONSET_CLASS_FALLBACK] = -0.45
    ter_pen[ONSET_CLASS_FALLBACK] = -0.45
    return bin_pen, ter_pen, extreme


_BINARY_MODE_PEN, _TERNARY_MODE_PEN, _EXTREME_SUBDIV_MASK = _build_onset_mode_penalties()


def _build_valid_spelling_mask() -> np.ndarray:
    """Precompute `(12, 7)` boolean mask of `(pitch_class, step_id)` pairs with `|alter| <= 2`."""
    mask = np.zeros((12, NUM_SPELLING_STEPS), dtype=bool)
    for pc in range(12):
        for sid in range(NUM_SPELLING_STEPS):
            _, alt, _ = spelling_step_to_alter_octave(60 + pc, sid)
            mask[pc, sid] = abs(alt) <= 2
    return mask


_VALID_SPELLING_MASK: np.ndarray = _build_valid_spelling_mask()


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    m = np.max(x64, axis=axis, keepdims=True)
    e = np.exp(x64 - m)
    return (x64 - m) - np.log(np.maximum(1e-30, np.sum(e, axis=axis, keepdims=True)))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_log_softmax_np(x, axis=axis))


# ---------------------------------------------------------------------------
# Vectorized Grid Coordinate Extraction (shared by decoder & trainer)
# ---------------------------------------------------------------------------
def extract_note_grid_inputs(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-note BeatGrid v2 conditioning arrays aligned with `notes` (vectorized O(N log B))."""
    del pedals, offset_semantics
    n = len(notes)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    onsets = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    beats = np.asarray(grid.beats_sec, dtype=np.float64)
    nb = len(beats)
    if nb == 0:
        ibi0 = 60.0 / max(float(grid.tempo_bpm_median), 1e-3)
        b_pos = onsets / ibi0
        ibis = np.full(n, ibi0, dtype=np.float64)
    elif nb == 1:
        ibi0 = 60.0 / max(float(grid.tempo_bpm_median), 1e-3)
        b_pos = (onsets - beats[0]) / ibi0
        ibis = np.full(n, ibi0, dtype=np.float64)
    else:
        idx = np.searchsorted(beats, onsets, side="right") - 1
        idx_c = np.clip(idx, 0, nb - 2)
        d0 = np.maximum(1e-4, beats[idx_c + 1] - beats[idx_c])
        b_pos = idx_c + (onsets - beats[idx_c]) / d0
        lo_m = onsets <= beats[0]
        if np.any(lo_m):
            dt0 = max(1e-4, float(beats[1] - beats[0]))
            b_pos[lo_m] = (onsets[lo_m] - beats[0]) / dt0
        hi_m = onsets >= beats[-1]
        if np.any(hi_m):
            dtn = max(1e-4, float(beats[-1] - beats[-2]))
            b_pos[hi_m] = (nb - 1) + (onsets[hi_m] - beats[-1]) / dtn
        ibis = d0.copy()
        ibis[lo_m] = max(1e-4, float(beats[1] - beats[0]))
        ibis[hi_m] = max(1e-4, float(beats[-1] - beats[-2]))

    db_arr = np.asarray(grid.downbeat_indices, dtype=np.float64) if grid.downbeat_indices else np.array([0.0])
    num_bars = len(db_arr)
    bar_idx = np.searchsorted(db_arr, b_pos + 1e-6, side="right") - 1
    bib = np.empty(n, dtype=np.float64)
    g_ids = np.empty(n, dtype=np.int32)
    qpbs = np.empty(n, dtype=np.float64)

    seg0 = grid.segment_at_beat(0)
    bar_g = np.full(max(1, num_bars), seg0.pulse_grouping_id, dtype=np.int32)
    bar_qpb = np.full(max(1, num_bars), seg0.quarters_per_beat, dtype=np.float64)
    for seg in grid.metre_segments:
        lo_b = max(0, seg.start_bar)
        hi_b = min(num_bars, seg.end_bar)
        if hi_b > lo_b:
            bar_g[lo_b:hi_b] = seg.pulse_grouping_id
            bar_qpb[lo_b:hi_b] = seg.quarters_per_beat

    neg_bar = bar_idx < 0
    if np.any(neg_bar):
        bpb0 = max(1, seg0.beats_per_bar)
        bib[neg_bar] = (b_pos[neg_bar] - db_arr[0]) % bpb0
        g_ids[neg_bar] = seg0.pulse_grouping_id
        qpbs[neg_bar] = seg0.quarters_per_beat

    pos_bar = ~neg_bar
    if np.any(pos_bar):
        b_cl = np.minimum(bar_idx[pos_bar], num_bars - 1)
        bib[pos_bar] = np.maximum(0.0, b_pos[pos_bar] - db_arr[b_cl])
        g_ids[pos_bar] = bar_g[b_cl]
        qpbs[pos_bar] = bar_qpb[b_cl]

    if grid.beat_confidences:
        c_arr = np.asarray(grid.beat_confidences, dtype=np.float64)
        b_idx_c = np.clip(np.rint(b_pos).astype(np.int32), 0, len(c_arr) - 1)
        confs = c_arr[b_idx_c]
    else:
        confs = np.full(n, 0.8, dtype=np.float64)

    return b_pos, bib, ibis, g_ids, qpbs, confs


# ---------------------------------------------------------------------------
# 1. Chord-Clustered Onset Decoding + Beat-Subdivision Consistency DP
# ---------------------------------------------------------------------------
def decode_onsets_structured(
    notes: Sequence[NoteEvent],
    b_pos: np.ndarray,
    onset_logits: np.ndarray,
    grid: BeatGridV2,
    *,
    chord_window_sec: float = 0.035,
    max_step_sec: float = 0.025,
    grace_detach_prob: float = 0.65,
    mode_switch_pen: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Decode quantized onsets with simultaneous-attack chord pooling and binary/ternary beat DP.

    Returns:
        `(onset_beats, is_grace, onset_classes, beat_modes)` where `onset_beats` is `(N,) float64`,
        `is_grace` is `(N,) bool`, `onset_classes` is `(N,) int32`, and `beat_modes` maps each
        beat index to `'binary'` or `'ternary'`.
    """
    n = len(notes)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.int32),
            {},
        )

    log_probs = _log_softmax_np(onset_logits, axis=-1)  # [N, 29]
    probs = np.exp(log_probs)
    on_sec = np.array([nt.onset_sec for nt in notes], dtype=np.float64)

    # Step 1: Cluster simultaneous attacks (<=35 ms from cluster anchor, <=25 ms step),
    # splitting at same-pitch restrikes so fast repeated notes never collapse onto one onset.
    clusters: List[List[int]] = []
    i = 0
    while i < n:
        j = i + 1
        t_anchor = on_sec[i]
        seen_pitches = {int(notes[i].pitch)}
        while (
            j < n
            and (on_sec[j] - t_anchor) <= chord_window_sec
            and (on_sec[j] - on_sec[j - 1]) <= max_step_sec
            and int(notes[j].pitch) not in seen_pitches
        ):
            seen_pitches.add(int(notes[j].pitch))
            j += 1
        raw_grp = list(range(i, j))
        if len(raw_grp) > 1:
            # Allow genuinely confident grace notes to detach without fracturing the chord
            main_grp = [idx for idx in raw_grp if probs[idx, ONSET_CLASS_GRACE] <= grace_detach_prob]
            grace_grp = [idx for idx in raw_grp if probs[idx, ONSET_CLASS_GRACE] > grace_detach_prob]
            for gi in grace_grp:
                clusters.append([gi])
            if main_grp:
                clusters.append(main_grp)
        else:
            clusters.append(raw_grp)
        i = j

    # Step 2: Pool cluster log-probabilities into a shared integer beat reference `near_b_C`
    n_c = len(clusters)
    cluster_near_b = np.empty(n_c, dtype=np.int64)
    cluster_med_bp = np.empty(n_c, dtype=np.float64)
    cluster_is_grace = np.zeros(n_c, dtype=bool)
    cluster_scores = np.full((n_c, NUM_ONSET_CLASSES), -1e9, dtype=np.float64)

    for ci, grp in enumerate(clusters):
        bp_grp = b_pos[grp]
        med_bp = float(np.median(bp_grp))
        near_b = int(round(med_bp))
        cluster_med_bp[ci] = med_bp
        cluster_near_b[ci] = near_b

        if len(grp) == 1 and int(np.argmax(log_probs[grp[0]])) == ONSET_CLASS_GRACE:
            cluster_is_grace[ci] = True
            cluster_scores[ci] = log_probs[grp[0]]
            continue

        # Shift each member's rational offset distribution into the shared `near_b` frame
        acc = np.zeros((NUM_ONSET_CLASSES,), dtype=np.float64)
        cnt = np.zeros((NUM_ONSET_CLASSES,), dtype=np.float64)
        for ni in grp:
            ni_near = int(round(float(b_pos[ni])))
            shift = ni_near - near_b
            lp = log_probs[ni]
            if shift == 0:
                acc[:_N_OFFSET_CLASSES] += lp[:_N_OFFSET_CLASSES]
                cnt[:_N_OFFSET_CLASSES] += 1.0
            else:
                for oc in range(_N_OFFSET_CLASSES):
                    shifted_off = ONSET_OFFSET_BEATS[oc] + float(shift)
                    # Find matching offset in ONSET_OFFSET_ARR if within [-1.0, +1.0]
                    k_match = int(np.argmin(np.abs(ONSET_OFFSET_ARR - shifted_off)))
                    if abs(ONSET_OFFSET_ARR[k_match] - shifted_off) < 1e-3:
                        acc[k_match] += lp[oc]
                        cnt[k_match] += 1.0
            acc[ONSET_CLASS_GRACE] += lp[ONSET_CLASS_GRACE]
            cnt[ONSET_CLASS_GRACE] += 1.0
            acc[ONSET_CLASS_FALLBACK] += lp[ONSET_CLASS_FALLBACK]
            cnt[ONSET_CLASS_FALLBACK] += 1.0

        # Normalize by cluster count (penalize offset slots not covered by all members)
        sz = float(len(grp))
        missing = np.maximum(0.0, sz - cnt)
        mean_lp = (acc - 4.0 * missing) / sz
        # Suppress grace class for multi-note chords
        if len(grp) > 1:
            mean_lp[ONSET_CLASS_GRACE] = -1e9
        cluster_scores[ci] = mean_lp

    # Step 3: 2-state Viterbi DP over beats (0=binary, 1=ternary)
    beat_to_clusters: Dict[int, List[int]] = defaultdict(list)
    for ci in range(n_c):
        if not cluster_is_grace[ci]:
            b_idx = int(math.floor(cluster_med_bp[ci]))
            beat_to_clusters[b_idx].append(ci)

    active_beats = sorted(beat_to_clusters.keys())
    beat_modes: Dict[int, str] = {}
    if active_beats:
        nb_act = len(active_beats)
        dp = np.zeros((nb_act, 2), dtype=np.float64)
        back = np.zeros((nb_act, 2), dtype=np.int32)

        for t_i, b_idx in enumerate(active_beats):
            seg = grid.segment_at_beat(max(0, b_idx))
            # Gentle metre prior: compound favours ternary, simple favours binary
            em_bin = 0.0 if seg.is_compound else 0.15
            em_ter = 0.25 if seg.is_compound else 0.0
            for ci in beat_to_clusters[b_idx]:
                sc = cluster_scores[ci]
                w_c = math.sqrt(float(len(clusters[ci])))
                em_bin += w_c * float(np.max(sc + _BINARY_MODE_PEN))
                em_ter += w_c * float(np.max(sc + _TERNARY_MODE_PEN))

            if t_i == 0:
                dp[0, 0] = em_bin
                dp[0, 1] = em_ter
            else:
                gap_beats = active_beats[t_i] - active_beats[t_i - 1]
                # Relax transition penalty across long rests (>2 beats)
                t_pen = mode_switch_pen if gap_beats <= 2 else 0.10
                for cur_m, em in ((0, em_bin), (1, em_ter)):
                    s0 = dp[t_i - 1, 0] - (0.0 if cur_m == 0 else t_pen)
                    s1 = dp[t_i - 1, 1] - (0.0 if cur_m == 1 else t_pen)
                    if s0 >= s1:
                        dp[t_i, cur_m] = s0 + em
                        back[t_i, cur_m] = 0
                    else:
                        dp[t_i, cur_m] = s1 + em
                        back[t_i, cur_m] = 1

        modes_arr = np.zeros((nb_act,), dtype=np.int32)
        modes_arr[-1] = int(np.argmax(dp[-1]))
        for t_i in range(nb_act - 2, -1, -1):
            modes_arr[t_i] = back[t_i + 1, modes_arr[t_i + 1]]
        for t_i, b_idx in enumerate(active_beats):
            beat_modes[b_idx] = "ternary" if modes_arr[t_i] == 1 else "binary"

    # Step 4: Emit quantized onset_beats & classes
    onset_beats = np.empty(n, dtype=np.float64)
    is_grace = np.zeros(n, dtype=bool)
    onset_classes = np.zeros(n, dtype=np.int32)

    for ci, grp in enumerate(clusters):
        if cluster_is_grace[ci]:
            for ni in grp:
                onset_beats[ni] = max(0.0, float(b_pos[ni]))
                is_grace[ni] = True
                onset_classes[ni] = ONSET_CLASS_GRACE
            continue

        b_idx = int(math.floor(cluster_med_bp[ci]))
        mode = beat_modes.get(b_idx, "binary")
        pen = _TERNARY_MODE_PEN if mode == "ternary" else _BINARY_MODE_PEN
        sc = cluster_scores[ci] + pen
        # Disallow grace in non-grace clusters
        sc[ONSET_CLASS_GRACE] = -1e9
        best_oc = int(np.argmax(sc))
        near_b = float(cluster_near_b[ci])

        if best_oc < _N_OFFSET_CLASSES:
            q_on_b = max(0.0, near_b + float(ONSET_OFFSET_BEATS[best_oc]))
        else:
            q_on_b = max(0.0, round(cluster_med_bp[ci] * 4.0) / 4.0)

        for ni in grp:
            onset_beats[ni] = q_on_b
            is_grace[ni] = False
            onset_classes[ni] = best_oc

    return onset_beats, is_grace, onset_classes, beat_modes


# ---------------------------------------------------------------------------
# 2. Viterbi Physical Hand-Span Hybrid Staff Decoding
# ---------------------------------------------------------------------------
def _hand_span_penalty(span: int) -> float:
    if span <= 12:
        return 0.0
    pen = -0.60 * float(span - 12)
    if span > 15:
        pen -= 1.50 * float(span - 15)
    return pen


def decode_staves_viterbi(
    notes: Sequence[NoteEvent],
    onset_beats: np.ndarray,
    staff_logits: np.ndarray,
) -> np.ndarray:
    """Slice-level Viterbi staff decoder combining neural `staff_logits` with physical hand-span & crossing costs.

    Returns:
        `staff_ids` of shape `(N,)` in `{0, 1}` where `0 = RH (treble)` and `1 = LH (bass)`.
    """
    n = len(notes)
    if n == 0:
        return np.empty(0, dtype=np.int32)

    log_p = _log_softmax_np(staff_logits, axis=-1)  # [N, 2]
    pitches = np.array([nt.pitch for nt in notes], dtype=np.int32)
    on_sec = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    ob_key = np.rint(onset_beats * 48.0).astype(np.int64)

    # Group into simultaneous quantized-onset slices, ordered by ascending quantized onset
    by_slice: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        by_slice[int(ob_key[i])].append(i)

    slice_keys = sorted(by_slice.keys())
    slices: List[List[int]] = [sorted(by_slice[k], key=lambda idx: (int(pitches[idx]), idx)) for k in slice_keys]
    m_slices = len(slices)

    # Build candidate states per slice: all monotonic LH/RH splits + neural argmax
    # Each state is a tuple: (assign_tuple, em_score, rh_min, rh_max, lh_min, lh_max)
    cand_states: List[List[Tuple[Tuple[int, ...], float, Optional[int], Optional[int], Optional[int], Optional[int]]]] = []
    slice_sec = np.empty(m_slices, dtype=np.float64)

    for si, idxs in enumerate(slices):
        slice_sec[si] = float(np.min(on_sec[idxs]))
        k_len = len(idxs)
        seen = set()
        raw_cands: List[Tuple[int, ...]] = []
        # All monotonic splits: first `split_i` notes -> LH (1), remaining -> RH (0)
        for split_i in range(k_len + 1):
            a = tuple(1 if r < split_i else 0 for r in range(k_len))
            if a not in seen:
                seen.add(a)
                raw_cands.append(a)
        # Also include raw neural argmax (preserves confident crossed-hand passages)
        argmax_a = tuple(int(1 if log_p[idx, 1] > log_p[idx, 0] else 0) for idx in idxs)
        if argmax_a not in seen:
            seen.add(argmax_a)
            raw_cands.append(argmax_a)

        scored = []
        for a in raw_cands:
            em = 0.0
            rh_p: List[int] = []
            lh_p: List[int] = []
            for r, idx in enumerate(idxs):
                st = a[r]
                em += float(log_p[idx, st])
                if st == 0:
                    rh_p.append(int(pitches[idx]))
                else:
                    lh_p.append(int(pitches[idx]))
            rh_min = min(rh_p) if rh_p else None
            rh_max = max(rh_p) if rh_p else None
            lh_min = min(lh_p) if lh_p else None
            lh_max = max(lh_p) if lh_p else None

            if rh_min is not None and rh_max is not None:
                em += _hand_span_penalty(rh_max - rh_min)
            if lh_min is not None and lh_max is not None:
                em += _hand_span_penalty(lh_max - lh_min)
            # Soft intra-slice hand-crossing penalty
            if lh_max is not None and rh_min is not None and lh_max > rh_min:
                em -= 1.20 + 0.15 * float(lh_max - rh_min)
            scored.append((a, em, rh_min, rh_max, lh_min, lh_max))
        cand_states.append(scored)

    # Forward Viterbi pass
    dp_scores: List[np.ndarray] = []
    back_ptrs: List[np.ndarray] = []
    dp_scores.append(np.array([st[1] for st in cand_states[0]], dtype=np.float64))
    back_ptrs.append(np.zeros((len(cand_states[0]),), dtype=np.int32))

    for si in range(1, m_slices):
        dt = max(0.0, float(slice_sec[si] - slice_sec[si - 1]))
        prev_cands = cand_states[si - 1]
        cur_cands = cand_states[si]
        prev_dp = dp_scores[si - 1]
        cur_dp = np.empty((len(cur_cands),), dtype=np.float64)
        cur_bp = np.empty((len(cur_cands),), dtype=np.int32)

        for ci, (_a_c, em_c, rh_min_c, rh_max_c, lh_min_c, lh_max_c) in enumerate(cur_cands):
            best_val = -1e18
            best_pi = 0
            for pi, (_a_p, _em_p, rh_min_p, rh_max_p, lh_min_p, lh_max_p) in enumerate(prev_cands):
                trans = 0.0
                if dt <= 0.30:
                    # Rapid-succession same-hand span check (rolled / broken chords <= 80 ms)
                    if dt <= 0.08:
                        if rh_min_c is not None and rh_min_p is not None:
                            comb = max(rh_max_c, rh_max_p) - min(rh_min_c, rh_min_p)
                            if comb > 13:
                                trans -= 0.40 * float(comb - 13)
                        if lh_min_c is not None and lh_min_p is not None:
                            comb = max(lh_max_c, lh_max_p) - min(lh_min_c, lh_min_p)
                            if comb > 13:
                                trans -= 0.40 * float(comb - 13)
                    # Large rapid hand-teleport penalty
                    if dt <= 0.25:
                        if rh_min_c is not None and rh_min_p is not None:
                            jump = abs(0.5 * (rh_min_c + rh_max_c) - 0.5 * (rh_min_p + rh_max_p))
                            if jump > 14.0:
                                trans -= 0.12 * (jump - 14.0)
                        if lh_min_c is not None and lh_min_p is not None:
                            jump = abs(0.5 * (lh_min_c + lh_max_c) - 0.5 * (lh_min_p + lh_max_p))
                            if jump > 14.0:
                                trans -= 0.12 * (jump - 14.0)
                    # Cross-slice hand inversion cost
                    if dt <= 0.20:
                        if rh_min_c is not None and lh_max_p is not None and rh_min_c < lh_max_p:
                            trans -= 0.25
                        if lh_max_c is not None and rh_min_p is not None and lh_max_c > rh_min_p:
                            trans -= 0.25

                val = float(prev_dp[pi]) + trans + em_c
                if val > best_val:
                    best_val = val
                    best_pi = pi
            cur_dp[ci] = best_val
            cur_bp[ci] = best_pi

        dp_scores.append(cur_dp)
        back_ptrs.append(cur_bp)

    # Backtrack optimal staff assignment
    chosen = [0] * m_slices
    chosen[-1] = int(np.argmax(dp_scores[-1]))
    for si in range(m_slices - 2, -1, -1):
        chosen[si] = int(back_ptrs[si + 1][chosen[si + 1]])

    staff_ids = np.zeros((n,), dtype=np.int32)
    for si, idxs in enumerate(slices):
        assign = cand_states[si][chosen[si]][0]
        for r, idx in enumerate(idxs):
            staff_ids[idx] = assign[r]
    return staff_ids


# ---------------------------------------------------------------------------
# 3. Structured Duration Decoding (duration_logits + duration_log_q fusion)
# ---------------------------------------------------------------------------
def decode_durations_structured(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    staff_ids: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    *,
    reg_weight: float = 0.60,
    reg_sigma: float = 0.35,
    next_onset_bonus: float = 0.32,
    bar_fill_bonus: float = 0.22,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse `duration_logits` + `duration_log_q` with same-pitch cap and next-same-staff / bar-fill bonuses.

    Returns:
        `(dur_quarters, is_grace_out, dur_classes)` aligned with `notes`.
    """
    n = len(notes)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.int32),
        )

    n_valid_dur = NUM_DURATION_CLASSES - 1  # 24 non-grace duration classes
    dur_vocab = np.asarray(DURATION_QUARTERS_VOCAB[:n_valid_dur], dtype=np.float64)
    log_p = _log_softmax_np(duration_logits, axis=-1)  # [N, 25]

    pitches = np.array([nt.pitch for nt in notes], dtype=np.int32)
    on_sec = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    sound_dur_sec = np.maximum(0.01, np.array([nt.offset_sec - nt.onset_sec for nt in notes], dtype=np.float64))
    onset_q = np.array([grid.beat_to_quarter(float(b)) for b in onset_beats], dtype=np.float64)
    ob_key = np.rint(onset_beats * 48.0).astype(np.int64)

    # Same-pitch next onset in quarters
    same_pitch_gap_q = np.full(n, 16.0, dtype=np.float64)
    time_order = np.argsort(ob_key, kind="mergesort")
    last_pitch_q: Dict[int, float] = {}
    pos = n - 1
    while pos >= 0:
        kv = ob_key[time_order[pos]]
        lo = pos
        while lo > 0 and ob_key[time_order[lo - 1]] == kv:
            lo -= 1
        for p_i in range(lo, pos + 1):
            ni = int(time_order[p_i])
            nxt_q = last_pitch_q.get(int(pitches[ni]))
            if nxt_q is not None and nxt_q > onset_q[ni] + 1e-4:
                same_pitch_gap_q[ni] = nxt_q - onset_q[ni]
        for p_i in range(lo, pos + 1):
            ni = int(time_order[p_i])
            last_pitch_q[int(pitches[ni])] = float(onset_q[ni])
        pos = lo - 1

    # Next distinct quantized onset on same staff (quarters + seconds)
    next_staff_q = np.full(n, 16.0, dtype=np.float64)
    next_staff_sec = np.full(n, 4.0, dtype=np.float64)
    for s_id in (0, 1):
        s_idx = np.flatnonzero(staff_ids == s_id)
        if s_idx.size == 0:
            continue
        s_ord = s_idx[np.argsort(ob_key[s_idx], kind="mergesort")]
        s_keys = ob_key[s_ord]
        splits = np.flatnonzero(np.diff(s_keys) != 0) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [s_ord.size]))
        for g in range(len(starts) - 1):
            cur_gi = s_ord[starts[g] : ends[g]]
            nxt_gi = s_ord[starts[g + 1] : ends[g + 1]]
            nxt_q_val = float(np.mean(onset_q[nxt_gi]))
            nxt_s_val = float(np.min(on_sec[nxt_gi]))
            next_staff_q[cur_gi] = np.maximum(0.0625, nxt_q_val - onset_q[cur_gi])
            next_staff_sec[cur_gi] = np.maximum(0.02, nxt_s_val - on_sec[cur_gi])

    # Remaining quarters to current barline
    bar_rem_q = np.empty(n, dtype=np.float64)
    for i in range(n):
        _m, bib, seg = grid.beat_to_bar_and_beat(float(onset_beats[i]))
        bpb = float(max(1, seg.beats_per_bar))
        rem_b = max(0.0, bpb - float(bib))
        bar_rem_q[i] = rem_b * max(0.0625, float(seg.quarters_per_beat))

    dur_quarters = np.empty(n, dtype=np.float64)
    is_grace_out = np.asarray(is_grace, dtype=bool).copy()
    dur_classes = np.empty(n, dtype=np.int32)
    inv_2sig2 = 0.5 / max(1e-4, reg_sigma * reg_sigma)

    for i in range(n):
        if is_grace_out[i] or (int(np.argmax(log_p[i])) == NUM_DURATION_CLASSES - 1 and math.exp(log_p[i, -1]) > 0.60):
            is_grace_out[i] = True
            dur_quarters[i] = 0.125
            dur_classes[i] = NUM_DURATION_CLASSES - 1
            continue

        # Base neural log-prob + Gaussian consistency with continuous duration_log_q
        reg_diff = DURATION_LOG2_ARR - float(duration_log_q[i])
        sc = log_p[i, :n_valid_dur] - reg_weight * inv_2sig2 * (reg_diff * reg_diff)

        # Same-pitch next-onset cap (never overlap own re-strike)
        sp_cap = float(same_pitch_gap_q[i])
        if sp_cap < 15.0:
            over = dur_vocab > (sp_cap * 1.05 + 1e-3)
            if np.any(over) and not np.all(over):
                sc[over] -= 4.0 + 2.0 * (dur_vocab[over] - sp_cap)

        # Gentle next-same-staff-onset bonus (cures ref=1.0 -> est=0.5 detachment)
        ns_q = float(next_staff_q[i])
        ns_s = float(next_staff_sec[i])
        not_staccato = float(sound_dur_sec[i]) >= 0.25 * ns_s
        if ns_q <= 4.05 and not_staccato:
            match_ns = np.abs(dur_vocab - ns_q) <= max(0.02, 0.03 * ns_q)
            if np.any(match_ns):
                sc[match_ns] += next_onset_bonus

        # Gentle bar-fill bonus when duration cleanly fills to barline without crossing next same-staff attack
        br_q = float(bar_rem_q[i])
        if 0.24 <= br_q <= 8.05 and ns_q >= br_q - 0.02 and not_staccato:
            match_bar = np.abs(dur_vocab - br_q) <= max(0.02, 0.03 * br_q)
            if np.any(match_bar):
                sc[match_bar] += bar_fill_bonus

        best_c = int(np.argmax(sc))
        dur_classes[i] = best_c
        dur_quarters[i] = float(dur_vocab[best_c])

    return dur_quarters, is_grace_out, dur_classes


# ---------------------------------------------------------------------------
# 4. Fixed Persistent-Lane Voice Assignment (uses acc_v_spec, no dur_groups bug)
# ---------------------------------------------------------------------------
def assign_voices_structured(
    qnotes: List[QuantizedNote],
    edge_sum: Dict[Tuple[int, int], float],
    edge_w: Dict[Tuple[int, int], float],
    acc_v_spec: Optional[np.ndarray] = None,
) -> None:
    """Assign 1-or-2 voice lanes per staff using stitched affinities, `acc_v_spec`, and persistent lane state.

    Fixes:
      - Actively uses `acc_v_spec[:, 0]` (`new_voice`) and `acc_v_spec[:, 1]` (`chord_mate`) log-probs.
      - Removes the broken `dur_groups` forced-split rule (1-step duration discrepancy never forces voice 2).
      - Maintains persistent per-lane state across the entire staff (all notes of previous chord +
        rolling recent history + EMA pitch + end quarter), not limited to `sg[0]` or 32-note lookback.
    """
    n = len(qnotes)
    if n == 0:
        return

    def _edge_score(gi: int, gj: int) -> Optional[float]:
        a, b = (gi, gj) if gi > gj else (gj, gi)
        w = edge_w.get((a, b), 0.0)
        if w > 0.0:
            return edge_sum[(a, b)] / w
        return None

    for staff in (1, 2):
        idxs = [i for i, qn in enumerate(qnotes) if qn.staff == staff]
        if not idxs:
            continue

        # Persistent per-lane state across the entire staff
        lane_last_group: Dict[int, List[int]] = {1: [], 2: []}
        lane_recent: Dict[int, deque] = {1: deque(maxlen=8), 2: deque(maxlen=8)}
        lane_end_q: Dict[int, float] = {1: -1e9, 2: -1e9}
        lane_last_on_q: Dict[int, float] = {1: -1e9, 2: -1e9}
        lane_pitch_ema: Dict[int, float] = {
            1: 72.0 if staff == 1 else 52.0,
            2: 64.0 if staff == 1 else 44.0,
        }
        lane_active: Dict[int, bool] = {1: False, 2: False}

        by_on: Dict[int, List[int]] = defaultdict(list)
        for i in idxs:
            by_on[int(round(qnotes[i].onset_quarter * 48.0))].append(i)

        def _note_to_lane_score(gi: int, lane: int, t_on: float) -> float:
            """Score assigning note `gi` to `lane`, combining learned edges, `new_voice`, overlap & pitch."""
            overlap_pen = -2.8 if (t_on < lane_end_q[lane] - 0.06) else 0.0
            nv_lp = float(acc_v_spec[gi, 0]) if acc_v_spec is not None else -2.0

            if not lane_active[lane]:
                # Lane 1 opens freely; lane 2 opening guided by `new_voice` probability + parsimony prior
                base = 0.0 if lane == 1 else (-1.4 + 0.55 * max(-4.0, nv_lp))
                return base + overlap_pen

            # Check stitched learned affinity against ALL notes of the lane's last group, then rolling history
            last_grp = lane_last_group[lane]
            best_edge: Optional[float] = None
            for lj in last_grp:
                es = _edge_score(gi, lj)
                if es is not None and (best_edge is None or es > best_edge):
                    best_edge = es
            if best_edge is None:
                for lj in lane_recent[lane]:
                    es = _edge_score(gi, lj)
                    if es is not None and (best_edge is None or es > best_edge):
                        best_edge = es

            if best_edge is not None:
                learned = best_edge
            else:
                # Beyond 32-note lookback (e.g. after a rest): fall back smoothly to `new_voice` + continuity
                learned = -1.2 + 0.25 * max(-4.0, nv_lp)

            p_diff = abs(float(qnotes[gi].pitch) - lane_pitch_ema[lane])
            pitch_pen = -0.055 * min(36.0, p_diff)
            # Gentle homophonic gravity toward lane 1 when lane 2 has been idle > 4 quarters
            idle_pen = -0.45 if (lane == 2 and (t_on - lane_last_on_q[2]) > 4.0) else 0.0
            return learned + overlap_pen + pitch_pen + idle_pen

        def _intra_chord_cohesion(grp: Sequence[int]) -> float:
            """Score keeping all notes in `grp` together in the same voice."""
            if len(grp) <= 1:
                return 0.0
            # Order by global index so later notes in chord carry `chord_mate` & intra-chord edges to earlier notes
            by_idx = sorted(grp)
            coh = 0.0
            for pos_k in range(1, len(by_idx)):
                gi = by_idx[pos_k]
                cm_lp = float(acc_v_spec[gi, 1]) if acc_v_spec is not None else -1.0
                # High chord_mate prob (log_p near 0) strongly favours keeping notes together
                coh += 0.65 * max(-4.0, cm_lp)
                best_intra: Optional[float] = None
                for gj in by_idx[:pos_k]:
                    es = _edge_score(gi, gj)
                    if es is not None and (best_intra is None or es > best_intra):
                        best_intra = es
                if best_intra is not None:
                    coh += 0.45 * max(-4.0, best_intra)
            # Only penalize genuine held-voice duration separation (>= 1.8x ratio), NEVER 1-step jitter!
            durs = [max(0.0625, float(qnotes[x].duration_quarter)) for x in grp]
            ratio = max(durs) / min(durs)
            if ratio >= 1.8:
                coh -= 0.70 * math.log2(ratio)
            return coh

        def _cross_cut_penalty(top_grp: Sequence[int], bot_grp: Sequence[int]) -> float:
            """Penalize splitting notes that strongly want to be chord mates."""
            pen = 0.0
            for gi in top_grp:
                for gj in bot_grp:
                    es = _edge_score(gi, gj)
                    if es is not None and es > -1.5:
                        # High mutual affinity at same onset => strong chord-mate signal against splitting
                        pen -= 0.50 * (es + 1.5)
            # If the lower/later note has high chord_mate probability, discourage splitting it off
            if acc_v_spec is not None:
                all_sorted = sorted(list(top_grp) + list(bot_grp))
                top_set = set(top_grp)
                for idx_pos in range(1, len(all_sorted)):
                    gi = all_sorted[idx_pos]
                    prev_g = all_sorted[idx_pos - 1]
                    if (gi in top_set) != (prev_g in top_set):
                        cm_prob = math.exp(min(0.0, float(acc_v_spec[gi, 1])))
                        pen -= 0.90 * cm_prob
            return pen

        def _commit_lane(lane: int, grp: Sequence[int], t_on: float) -> None:
            for gi in grp:
                qnotes[gi].voice = lane
                lane_recent[lane].append(gi)
            lane_last_group[lane] = list(grp)
            lane_end_q[lane] = max(qnotes[x].onset_quarter + qnotes[x].duration_quarter for x in grp)
            lane_last_on_q[lane] = t_on
            mean_p = sum(float(qnotes[x].pitch) for x in grp) / float(len(grp))
            if not lane_active[lane]:
                lane_pitch_ema[lane] = mean_p
                lane_active[lane] = True
            else:
                lane_pitch_ema[lane] = 0.65 * lane_pitch_ema[lane] + 0.35 * mean_p

        for ok in sorted(by_on.keys()):
            group = sorted(by_on[ok], key=lambda idx: (-qnotes[idx].pitch, idx))
            t_on = float(qnotes[group[0]].onset_quarter)

            # Evaluate Hypothesis A: single unified chord in lane 1 or lane 2
            best_action: Tuple[str, int] = ("single", 1)
            best_score = -1e18

            coh_all = _intra_chord_cohesion(group)
            for lane in (1, 2):
                sc = sum(_note_to_lane_score(gi, lane, t_on) for gi in group) + coh_all
                # Prefer upper register in lane 1, lower in lane 2 when both active
                if lane_active[1] and lane_active[2]:
                    avg_p = sum(float(qnotes[x].pitch) for x in group) / float(len(group))
                    if (lane == 1 and avg_p >= lane_pitch_ema[2]) or (lane == 2 and avg_p < lane_pitch_ema[1]):
                        sc += 0.20
                if sc > best_score:
                    best_score = sc
                    best_action = ("single", lane)

            # Evaluate Hypothesis B: 2-voice monotonic pitch split `group[:k] -> lane 1`, `group[k:] -> lane 2`
            if len(group) >= 2:
                for k in range(1, len(group)):
                    g_top = group[:k]
                    g_bot = group[k:]
                    sc_top = sum(_note_to_lane_score(gi, 1, t_on) for gi in g_top) + _intra_chord_cohesion(g_top)
                    sc_bot = sum(_note_to_lane_score(gi, 2, t_on) for gi in g_bot) + _intra_chord_cohesion(g_bot)
                    cross_pen = _cross_cut_penalty(g_top, g_bot)
                    # Register bonus: top in lane 1, bottom in lane 2
                    reg_b = 0.25
                    # Parsimony cost for simultaneous 2-voice split (prevents spurious splits)
                    split_cost = -0.95
                    # Bonus when top & bottom genuinely differ in duration (>= 1.8x, e.g. melody held over accompaniment)
                    d_top = float(np.median([qnotes[x].duration_quarter for x in g_top]))
                    d_bot = float(np.median([qnotes[x].duration_quarter for x in g_bot]))
                    d_ratio = max(d_top, d_bot) / max(0.0625, min(d_top, d_bot))
                    dur_sep_bonus = 0.55 * math.log2(d_ratio) if d_ratio >= 1.8 else 0.0

                    sc_split = sc_top + sc_bot + cross_pen + reg_b + split_cost + dur_sep_bonus
                    if sc_split > best_score:
                        best_score = sc_split
                        best_action = ("split", k)

            if best_action[0] == "single":
                _commit_lane(best_action[1], group, t_on)
            else:
                k = best_action[1]
                _commit_lane(1, group[:k], t_on)
                _commit_lane(2, group[k:], t_on)


# ---------------------------------------------------------------------------
# 5. Neural Pitch Spelling Decoder (with hard |alter| <= 2 mask & ps13 fallback)
# ---------------------------------------------------------------------------
def decode_pitch_spelling_neural(
    pitches: Sequence[int],
    spelling_logits: Optional[np.ndarray] = None,
    *,
    key_fifths: int = 0,
) -> List[Tuple[str, int, int]]:
    """Decode `(step, alter, octave)` from Pass-2 `spelling_logits (N, 7)` or fall back to `ps13`."""
    n = len(pitches)
    if n == 0:
        return []
    if spelling_logits is None:
        return spell_pitches_ps13(pitches, key_fifths=key_fifths)

    logits = np.asarray(spelling_logits, dtype=np.float64)
    out: List[Tuple[str, int, int]] = []
    for i, p in enumerate(pitches):
        pi = int(p)
        pc = pi % 12
        valid = _VALID_SPELLING_MASK[pc]
        masked = np.where(valid, logits[i], -1e9)
        best_step = int(np.argmax(masked))
        out.append(spelling_step_to_alter_octave(pi, best_step))
    return out


# ---------------------------------------------------------------------------
# 6. Fast Pass-1 Grid Parsimony Scorer (for Track 3 Top-K Reranker)
# ---------------------------------------------------------------------------
@nnx.jit
def _predict_pass1_batch(
    p1_mod: NoteRefinerPass1NNX,
    x: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return p1_mod(x.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


def score_grid_parsimony_with_pass1(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    pass1_model: NoteRefinerPass1NNX | TwoPassNoteRefinerNNX,
    *,
    offset_semantics: float = 0.0,
    batch_size: int = 16,
    max_windows: Optional[int] = None,
) -> Tuple[float, float, float, np.ndarray]:
    """Run Pass 1 on `notes` + `grid` and return `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)`.

    Accepts either `NoteRefinerPass1NNX` directly or `TwoPassNoteRefinerNNX` (automatically uses `.pass1`).
    """
    ordered = sorted(notes, key=lambda nt: (nt.onset_sec, nt.pitch, nt.note_id))
    n_total = len(ordered)
    if n_total == 0:
        return 0.0, 0.0, 0.0, np.array([0.0, 1.0, 0.0], dtype=np.float32)

    p1_mod = pass1_model.pass1 if isinstance(pass1_model, TwoPassNoteRefinerNNX) else pass1_model

    b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(
        ordered, pedals, grid, offset_semantics=offset_semantics
    )

    starts = list(range(0, max(1, n_total - M2_WINDOW_NOTES + 1), M2_STRIDE_NOTES))
    if not starts or starts[-1] + M2_WINDOW_NOTES < n_total:
        last_s = max(0, n_total - M2_WINDOW_NOTES)
        if not starts or last_s != starts[-1]:
            starts.append(last_s)

    if max_windows is not None and len(starts) > max_windows:
        pick = np.linspace(0, len(starts) - 1, num=max_windows, dtype=np.int64)
        starts = [starts[int(k)] for k in pick]

    tri_w = np.minimum(
        np.arange(1, M2_WINDOW_NOTES + 1, dtype=np.float32),
        np.arange(M2_WINDOW_NOTES, 0, -1, dtype=np.float32),
    )
    tri_w = np.maximum(0.1, tri_w / (M2_WINDOW_NOTES * 0.5))

    acc_onset = np.zeros((n_total, NUM_ONSET_CLASSES), dtype=np.float64)
    w_node = np.zeros((n_total,), dtype=np.float64)
    scale_logit_sum = np.zeros((3,), dtype=np.float64)
    scale_w_sum = 0.0

    for b0 in range(0, len(starts), batch_size):
        chunk = starts[b0 : b0 + batch_size]
        real_n = len(chunk)
        xs, ms = [], []
        for s in chunk:
            e = min(n_total, s + M2_WINDOW_NOTES)
            xw, mw = encode_note_window_features(
                ordered[s:e],
                pedals,
                b_pos[s:e],
                bib[s:e],
                ibis[s:e],
                g_ids[s:e],
                qpbs[s:e],
                confs[s:e],
                offset_semantics=offset_semantics,
            )
            xs.append(xw)
            ms.append(mw)
        while len(xs) < batch_size:
            xs.append(xs[-1])
            ms.append(ms[-1])

        out = _predict_pass1_batch(
            p1_mod,
            jnp.asarray(np.stack(xs), dtype=jnp.float32),
            jnp.asarray(np.stack(ms), dtype=jnp.float32),
        )
        on_np = np.asarray(out["onset_logits"][:real_n], dtype=np.float32)
        sc_np = np.asarray(out["scale_logits"][:real_n], dtype=np.float32)

        for idx_c, s in enumerate(chunk):
            cnt = min(M2_WINDOW_NOTES, n_total - s)
            ww = tri_w[:cnt]
            if s == 0:
                ww = np.maximum(ww, 0.5)
            if s + cnt >= n_total:
                ww = np.maximum(ww, 0.5)
            acc_onset[s : s + cnt] += on_np[idx_c, :cnt] * ww[:, None]
            w_node[s : s + cnt] += ww
            scale_logit_sum += sc_np[idx_c].astype(np.float64) * float(cnt)
            scale_w_sum += float(cnt)

    covered = w_node > 0.0
    if not np.any(covered):
        return 0.0, 0.0, 0.0, np.array([0.0, 1.0, 0.0], dtype=np.float32)

    stitched_onset = acc_onset[covered] / w_node[covered, None]
    lp = _log_softmax_np(stitched_onset, axis=-1)
    pred_cls = np.argmax(stitched_onset, axis=-1)

    mean_onset_nll = float(-np.mean(np.max(lp, axis=-1)))
    fallback_rate = float(np.mean(pred_cls == ONSET_CLASS_FALLBACK))
    extreme_subdiv_rate = float(np.mean(_EXTREME_SUBDIV_MASK[pred_cls]))

    mean_scale_logits = scale_logit_sum / max(1.0, scale_w_sum)
    scale_probs = _softmax_np(mean_scale_logits, axis=-1).astype(np.float32)
    return mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs

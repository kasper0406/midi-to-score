"""Structured Pass-1 & Pass-2 decoders and Top-K grid parsimony scorer for Model 2 v0.1.0.

Decoders:
  1. `decode_onsets_structured`: Chord-clustered (<=35 ms) onset pooling + 2-state binary/ternary
     beat-subdivision consistency Viterbi DP.
  2. `decode_staves_viterbi`: Slice-level Viterbi hybrid staff decoder combining Pass-1 `staff_logits`
     with physical hand-span (<=12 semitones soft penalty), hand-crossing, and rapid-jump costs.
  3. `decode_durations_structured`: Fuses Pass-2 `duration_logits` and `duration_log_q` with
     same-pitch next-onset capping and gentle next-same-staff / bar-fill bonuses.
  4. `assign_voices_structured`: Fast per-staff beam search (beam_width=6) over simultaneous-onset
     chords with exact active-note held-note tracking, generative predecessor + chord_mate affinity
     scoring, calibrated `logit(chord_mate) - logit(new_voice)` margin, and crossing/pitch continuity.
  5. `decode_pitch_spelling_neural`: Neural diatonic-step decoding with hard `|alter| <= 2` masking
     and `ps13` fallback.
  6. `score_grid_parsimony_with_pass1`: Fast Pass-1 scorer returning
     `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` for Top-K reranking.
"""

from __future__ import annotations

import math
from collections import defaultdict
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
    M2_VOICE_LOOKBACK,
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
    allow_negative_lead: bool = False,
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

    cluster_best_oc = np.zeros(n_c, dtype=np.int32)
    cluster_raw_q = np.empty(n_c, dtype=np.float64)
    cluster_is_fb = np.zeros(n_c, dtype=bool)

    for ci in range(n_c):
        if cluster_is_grace[ci]:
            cluster_best_oc[ci] = ONSET_CLASS_GRACE
            cluster_raw_q[ci] = float(cluster_med_bp[ci])
            continue

        b_idx = int(math.floor(cluster_med_bp[ci]))
        mode = beat_modes.get(b_idx, "binary")
        pen = _TERNARY_MODE_PEN if mode == "ternary" else _BINARY_MODE_PEN
        sc = cluster_scores[ci] + pen
        # Disallow grace in non-grace clusters
        sc[ONSET_CLASS_GRACE] = -1e9
        best_oc = int(np.argmax(sc))
        cluster_best_oc[ci] = best_oc

        if best_oc < _N_OFFSET_CLASSES:
            cluster_raw_q[ci] = float(cluster_near_b[ci]) + float(ONSET_OFFSET_BEATS[best_oc])
        else:
            cluster_is_fb[ci] = True
            cluster_raw_q[ci] = float(cluster_med_bp[ci])

    # Resolve fallback clusters using local non-fallback beat shift + beat's decoded ternary/binary grid
    # so a ±1 beat Model 2 phase correction never causes fallback notes to jump out of chronological order.
    if np.any(cluster_is_fb):
        for ci in range(n_c):
            if not cluster_is_fb[ci]:
                continue
            bp_i = float(cluster_med_bp[ci])
            deltas: List[float] = []
            lo_k = max(0, ci - 6)
            hi_k = min(n_c, ci + 7)
            for k in range(lo_k, hi_k):
                if k == ci or cluster_is_grace[k] or cluster_is_fb[k]:
                    continue
                if abs(float(cluster_med_bp[k]) - bp_i) <= 4.0:
                    deltas.append(float(cluster_raw_q[k]) - float(cluster_med_bp[k]))
            if deltas:
                med_delta = float(np.median(deltas))
                shift_int = float(round(med_delta)) if abs(med_delta) >= 0.45 else 0.0
            else:
                shift_int = 0.0
            b_idx = int(math.floor(bp_i))
            mode = beat_modes.get(b_idx, "binary")
            sub_div = 3.0 if mode == "ternary" else 4.0
            cand_q = round((bp_i + shift_int) * sub_div) / sub_div

            # Bound fallback onset by nearest reliable chronological neighbors so phase changes never reverse order
            prev_q: Optional[float] = None
            for k in range(ci - 1, -1, -1):
                if not cluster_is_grace[k] and not cluster_is_fb[k]:
                    prev_q = float(cluster_raw_q[k])
                    break
            next_q: Optional[float] = None
            for k in range(ci + 1, n_c):
                if not cluster_is_grace[k] and not cluster_is_fb[k]:
                    next_q = float(cluster_raw_q[k])
                    break
            if prev_q is not None and next_q is not None and prev_q <= next_q:
                cand_q = min(max(cand_q, prev_q), next_q)
            elif prev_q is not None and cand_q < prev_q:
                cand_q = prev_q
            elif next_q is not None and cand_q > next_q:
                cand_q = next_q
            cluster_raw_q[ci] = cand_q

    for ci, grp in enumerate(clusters):
        if cluster_is_grace[ci]:
            for ni in grp:
                onset_beats[ni] = float(b_pos[ni]) if allow_negative_lead else max(0.0, float(b_pos[ni]))
                is_grace[ni] = True
                onset_classes[ni] = ONSET_CLASS_GRACE
            continue

        q_on_b = float(cluster_raw_q[ci]) if allow_negative_lead else max(0.0, float(cluster_raw_q[ci]))
        best_oc = int(cluster_best_oc[ci])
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
        both_mono = (len(slices[si]) == 1) and (len(slices[si - 1]) == 1)
        mono_step_dist = (
            abs(int(pitches[slices[si][0]]) - int(pitches[slices[si - 1][0]]))
            if both_mono
            else 999
        )
        mono_switch_pen = (
            1.50
            if (both_mono and dt <= 1.20 and mono_step_dist <= 4)
            else (0.70 if (both_mono and dt <= 1.20 and mono_step_dist <= 7) else 0.0)
        )

        for ci, (_a_c, em_c, rh_min_c, rh_max_c, lh_min_c, lh_max_c) in enumerate(cur_cands):
            best_val = -1e18
            best_pi = 0
            for pi, (_a_p, _em_p, rh_min_p, rh_max_p, lh_min_p, lh_max_p) in enumerate(prev_cands):
                trans = 0.0
                if mono_switch_pen > 0.0 and ((rh_min_c is not None) != (rh_min_p is not None)):
                    # Preserve single-hand continuity on stepwise monophonic lines (e.g. scales / melodies)
                    trans -= mono_switch_pen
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
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    reg_weight: float = 0.60,
    reg_sigma: float = 0.35,
    next_onset_bonus: float = 0.32,
    bar_fill_bonus: float = 0.22,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse `duration_logits` + `duration_log_q` with same-pitch cap and pedal-aware next-onset / bar-fill bonuses.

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
    off_sec = np.array([nt.offset_sec for nt in notes], dtype=np.float64)
    sound_dur_sec = np.maximum(0.01, off_sec - on_sec)
    onset_q = np.array([grid.beat_to_quarter(float(b)) for b in onset_beats], dtype=np.float64)
    ob_key = np.rint(onset_beats * 48.0).astype(np.int64)

    # Same-pitch next onset in quarters and seconds (never extend past own re-strike)
    same_pitch_gap_q = np.full(n, 16.0, dtype=np.float64)
    next_same_pitch_sec = np.full(n, np.inf, dtype=np.float64)
    time_order = np.argsort(ob_key, kind="mergesort")
    last_pitch_q: Dict[int, float] = {}
    last_pitch_sec: Dict[int, float] = {}
    pos = n - 1
    while pos >= 0:
        kv = ob_key[time_order[pos]]
        lo = pos
        while lo > 0 and ob_key[time_order[lo - 1]] == kv:
            lo -= 1
        for p_i in range(lo, pos + 1):
            ni = int(time_order[p_i])
            p_val = int(pitches[ni])
            nxt_q = last_pitch_q.get(p_val)
            if nxt_q is not None and nxt_q > onset_q[ni] + 1e-4:
                same_pitch_gap_q[ni] = nxt_q - onset_q[ni]
            nxt_s = last_pitch_sec.get(p_val)
            if nxt_s is not None and nxt_s > on_sec[ni] + 1e-4:
                next_same_pitch_sec[ni] = nxt_s
        for p_i in range(lo, pos + 1):
            ni = int(time_order[p_i])
            p_val = int(pitches[ni])
            last_pitch_q[p_val] = float(onset_q[ni])
            last_pitch_sec[p_val] = float(on_sec[ni])
        pos = lo - 1

    # Pedal-aware effective sounding duration for key-held / finger-release inputs (`offset_semantics < 0.5`)
    # so early finger lifts under active sustain pedal (e.g., pedaled bass leaps) aren't misclassified as staccato.
    eff_sound_dur_sec = sound_dur_sec.copy()
    if pedals and float(offset_semantics) < 0.5:
        ped_iv = sorted(
            (float(p.onset_sec), float(p.offset_sec))
            for p in pedals
            if float(p.offset_sec) > float(p.onset_sec) + 1e-3
        )
        if ped_iv:
            p_starts = np.array([iv[0] for iv in ped_iv], dtype=np.float64)
            p_ends = np.array([iv[1] for iv in ped_iv], dtype=np.float64)
            # For each note release, check the latest pedal interval starting at or before offset_sec + 40 ms
            idx_p = np.searchsorted(p_starts, off_sec + 0.04, side="right") - 1
            for i in range(n):
                pi = int(idx_p[i])
                if pi >= 0 and p_ends[pi] > off_sec[i]:
                    # Pedal is down across the finger release -> cap sustained sound at pedal-up or same-pitch restrike
                    eff_off = min(float(p_ends[pi]), float(next_same_pitch_sec[i]))
                    if eff_off > off_sec[i]:
                        eff_sound_dur_sec[i] = max(float(sound_dur_sec[i]), eff_off - float(on_sec[i]))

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
        not_staccato = float(eff_sound_dur_sec[i]) >= 0.25 * ns_s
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
# 4. Fast Per-Staff Beam Voice Assignment (exact held-note state + generative scoring)
# ---------------------------------------------------------------------------
def assign_voices_structured(
    qnotes: List[QuantizedNote],
    edge_sum: Optional[Dict[Tuple[int, int], float]] = None,
    edge_w: Optional[Dict[Tuple[int, int], float]] = None,
    acc_v_spec: Optional[np.ndarray] = None,
    *,
    voice_lookback_logp: Optional[np.ndarray] = None,
    beam_width: int = 6,
) -> None:
    """Assign 1-or-2 voice lanes per staff via fast per-staff beam search with exact held-note tracking.

    Key properties:
      - Exact active-note tracking per lane (`active_notes = [(pitch, end_q), ...]`, pruned as
        `onset_q >= end_q - 0.05`) and monotonic `lane_end_q = max(lane_end_q, cur_end)` so a
        shorter overlapping note never forgets a still-sounding longer held note.
      - Per-staff beam search (`beam_width = 6`) evaluating unified chords, contiguous & crossed
        pitch splits, and duration/subset splits for simultaneous chords.
      - Generative log-likelihood scoring over frozen Model 2 voice logits: sums predecessor
        probabilities over lane history + intra-chord mates + `chord_mate`, adds a softmax-invariant
        `logit(chord_mate) - logit(new_voice)` margin, and regularizes held-note overlap, voice
        crossing, and melodic pitch jumps.
    """
    n = len(qnotes)
    if n == 0:
        return

    _exp = math.exp
    _log = math.log
    min_prob = _exp(-6.0)
    lb = M2_VOICE_LOOKBACK
    bw = max(1, int(beam_width))
    beam_margin = 5.0

    # Tuned scoring hyperparameters (verified on internal_dev v040_audio oracle-grid)
    overlap_pen_w = 1.05
    open_l2_pen = 0.20
    l2_idle_pen = 0.15
    l2_homophony_pen = 0.04
    pitch_jump_w = 0.030
    cross_pen_w = 0.35
    cm_margin_w = 0.08
    cm_margin_center = 4.2
    dur_sep_w = 0.45

    if voice_lookback_logp is not None:
        v_arr = np.asarray(voice_lookback_logp, dtype=np.float32)
        lb = int(v_arr.shape[1])
        valid_e = v_arr > -1e5
        vp_rows: Optional[List[List[float]]] = np.where(
            valid_e, np.exp(np.minimum(0.0, v_arr)), -1.0
        ).astype(np.float64).tolist()
    else:
        vp_rows = None
        ep_cache: Dict[Tuple[int, int], float] = {}
        ew_get = edge_w.get if edge_w is not None else (lambda _k: None)
        es_map = edge_sum if edge_sum is not None else {}

    pitches = [int(qn.pitch) for qn in qnotes]
    on_qs = [float(qn.onset_quarter) for qn in qnotes]
    dur_qs = [max(0.0625, float(qn.duration_quarter)) for qn in qnotes]
    end_qs = [on_qs[i] + dur_qs[i] for i in range(n)]
    staves = [int(qn.staff) for qn in qnotes]

    if acc_v_spec is not None:
        vspec_np = np.asarray(acc_v_spec, dtype=np.float64)
        nv_lps = vspec_np[:, 0].tolist()
        cm_lps = vspec_np[:, 1].tolist()
        cm_probs = np.exp(np.minimum(0.0, vspec_np[:, 1])).tolist()
    else:
        nv_lps = [-2.0] * n
        cm_lps = [-1.0] * n
        cm_probs = [_exp(-1.0)] * n

    def _dict_edge_prob(gi: int, gj: int) -> float:
        d = gi - gj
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

    for staff in (1, 2):
        idxs = [i for i in range(n) if staves[i] == staff]
        if not idxs:
            continue

        by_on: Dict[int, List[int]] = {}
        for i in idxs:
            ok = int(round(on_qs[i] * 48.0))
            if ok in by_on:
                by_on[ok].append(i)
            else:
                by_on[ok] = [i]
        onset_keys = sorted(by_on.keys())

        init_ema1 = 72.0 if staff == 1 else 52.0
        init_ema2 = 64.0 if staff == 1 else 44.0

        # Beam state tuple:
        # (score,
        #  a1, lg1, rec1, act1, end1, lon1, ema1,
        #  a2, lg2, rec2, act2, end2, lon2, ema2,
        #  back_ptr)
        beam = [(
            0.0,
            False, (), (), (), -1e9, -1e9, init_ema1,
            False, (), (), (), -1e9, -1e9, init_ema2,
            None,
        )]

        for ok in onset_keys:
            raw_g = by_on[ok]
            k_len = len(raw_g)

            # ---- FAST PATH: single note (k_len == 1) ----
            if k_len == 1:
                gi = raw_g[0]
                t_on = on_qs[gi]
                t_ov_thr = t_on + 0.05
                gp = pitches[gi]
                ge = end_qs[gi]
                nv_gi = nv_lps[gi]
                nv_c4 = nv_gi if nv_gi > -4.0 else -4.0
                nv_far1 = -1.0 + 0.15 * nv_c4
                nv_open2 = 0.25 * (nv_gi if nv_gi > -6.0 else -6.0) - open_l2_pen
                nv_far2 = -1.2 + 0.15 * nv_c4
                vp_gi = vp_rows[gi] if vp_rows is not None else None

                next_cands = []
                for st_idx, st in enumerate(beam):
                    (
                        sc0,
                        a1, lg1, rec1, act1, end1, lon1, ema1,
                        a2, lg2, rec2, act2, end2, lon2, ema2,
                        _hp,
                    ) = st

                    still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[1] > t_ov_thr)
                    still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[1] > t_ov_thr)

                    # Option 1: assign to lane 1
                    sc1 = sc0
                    if still1:
                        for sp, _eq in still1:
                            if sp != gp:
                                sc1 -= overlap_pen_w
                                break
                    if a1:
                        s_p = 0.0
                        found = False
                        if vp_gi is not None:
                            for lj in lg1:
                                d = gi - lj
                                if 0 < d <= lb:
                                    v = vp_gi[d - 1]
                                elif 0 < -d <= lb:
                                    v = vp_rows[lj][-d - 1]
                                else:
                                    v = -1.0
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec1:
                                    d = gi - lj
                                    if 0 < d <= lb:
                                        v = vp_gi[d - 1]
                                    elif 0 < -d <= lb:
                                        v = vp_rows[lj][-d - 1]
                                    else:
                                        v = -1.0
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        else:
                            for lj in lg1:
                                v = _dict_edge_prob(gi, lj)
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec1:
                                    v = _dict_edge_prob(gi, lj)
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        sc1 += _log(s_p if s_p > min_prob else min_prob) if found else nv_far1
                        dp1 = gp - ema1
                        if dp1 < 0.0:
                            dp1 = -dp1
                        sc1 -= pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)
                        if a2 and gp < ema2 - 2.0:
                            sc1 -= 0.15
                    next_cands.append((sc1, st_idx, 1, still1, still2))

                    # Option 2: assign to lane 2 (symmetry break when both lanes inactive)
                    if a1 or a2:
                        sc2 = sc0
                        if still2:
                            for sp, _eq in still2:
                                if sp != gp:
                                    sc2 -= overlap_pen_w
                                    break
                        if not a2:
                            sc2 += nv_open2
                        else:
                            if (t_on - lon2) > 4.0:
                                sc2 -= l2_idle_pen
                            elif not still1 and not still2:
                                sc2 -= l2_homophony_pen
                            s_p = 0.0
                            found = False
                            if vp_gi is not None:
                                for lj in lg2:
                                    d = gi - lj
                                    if 0 < d <= lb:
                                        v = vp_gi[d - 1]
                                    elif 0 < -d <= lb:
                                        v = vp_rows[lj][-d - 1]
                                    else:
                                        v = -1.0
                                    if v >= 0.0:
                                        s_p += v
                                        found = True
                                if not found:
                                    for lj in rec2:
                                        d = gi - lj
                                        if 0 < d <= lb:
                                            v = vp_gi[d - 1]
                                        elif 0 < -d <= lb:
                                            v = vp_rows[lj][-d - 1]
                                        else:
                                            v = -1.0
                                        if v >= 0.0:
                                            s_p += 0.7 * v
                                            found = True
                            else:
                                for lj in lg2:
                                    v = _dict_edge_prob(gi, lj)
                                    if v >= 0.0:
                                        s_p += v
                                        found = True
                                if not found:
                                    for lj in rec2:
                                        v = _dict_edge_prob(gi, lj)
                                        if v >= 0.0:
                                            s_p += 0.7 * v
                                            found = True
                            sc2 += _log(s_p if s_p > min_prob else min_prob) if found else nv_far2
                            dp2 = gp - ema2
                            if dp2 < 0.0:
                                dp2 = -dp2
                            sc2 -= pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                            if a1 and gp > ema1 + 2.0:
                                sc2 -= 0.15
                        next_cands.append((sc2, st_idx, 2, still1, still2))

                if len(next_cands) > 1:
                    next_cands.sort(key=lambda x: x[0], reverse=True)
                thr_sc = next_cands[0][0] - beam_margin
                new_beam = []
                seen_sigs = set()
                gi_tup = (gi,)
                gi_lb = gi - lb

                for sc, st_idx, lane_pick, still1, still2 in next_cands:
                    if sc < thr_sc:
                        break
                    (
                        _sc0,
                        a1, lg1, rec1, _act1, end1, lon1, ema1,
                        a2, lg2, rec2, _act2, end2, lon2, ema2,
                        hptr,
                    ) = beam[st_idx]
                    if lane_pick == 1:
                        nact1 = (tuple(x for x in still1 if x[0] != gp) + ((gp, ge),)) if still1 else ((gp, ge),)
                        nend1 = ge if len(nact1) == 1 else max(x[1] for x in nact1)
                        nema1 = float(gp) if not a1 else (0.65 * ema1 + 0.35 * gp)
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        sig = (True, a2, gi_tup, lg2_s, int(nend1 * 8.0), int(end2 * 8.0) if still2 else -1)
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            True, gi_tup, (rec1 + gi_tup)[-8:], nact1, nend1, t_on, nema1,
                            a2, lg2, rec2, still2, end2, lon2, ema2,
                            (hptr, gi_tup, ()),
                        ))
                    else:
                        nact2 = (tuple(x for x in still2 if x[0] != gp) + ((gp, ge),)) if still2 else ((gp, ge),)
                        nend2 = ge if len(nact2) == 1 else max(x[1] for x in nact2)
                        nema2 = float(gp) if not a2 else (0.65 * ema2 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        sig = (a1, True, lg1_s, gi_tup, int(end1 * 8.0) if still1 else -1, int(nend2 * 8.0))
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            a1, lg1, rec1, still1, end1, lon1, ema1,
                            True, gi_tup, (rec2 + gi_tup)[-8:], nact2, nend2, t_on, nema2,
                            (hptr, (), gi_tup),
                        ))
                    if len(new_beam) >= bw:
                        break
                beam = new_beam
                continue

            # ---- MULTI-NOTE CHORD PATH (k_len >= 2) ----
            if k_len == 2:
                i0, i1 = raw_g[0], raw_g[1]
                group = (i1, i0) if (pitches[i0] < pitches[i1] or (pitches[i0] == pitches[i1] and i0 > i1)) else (i0, i1)
            else:
                group = tuple(sorted(raw_g, key=lambda idx: (-pitches[idx], idx)))

            t_on = on_qs[group[0]]
            t_ov_thr = t_on + 0.05
            g_pitches = [pitches[gi] for gi in group]
            g_durs = [dur_qs[gi] for gi in group]
            g_ends = [end_qs[gi] for gi in group]
            g_vp = [vp_rows[gi] for gi in group] if vp_rows is not None else None
            gi_lb = max(group) - lb
            order_by_gi = sorted(range(k_len), key=lambda r: group[r])

            # Precompute intra-chord pairwise affinity probabilities once per chord
            intra_p = [[0.0] * k_len for _ in range(k_len)]
            for r in range(k_len):
                gir = group[r]
                vpr = g_vp[r] if g_vp is not None else None
                for q in range(k_len):
                    giq = group[q]
                    if gir > giq:
                        d = gir - giq
                        if d <= lb:
                            v = vpr[d - 1] if vpr is not None else _dict_edge_prob(gir, giq)
                            if v >= 0.0:
                                intra_p[r][q] = v

            # Build candidate 1-or-2-lane partitions
            if k_len == 2:
                cands: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = (
                    ((0, 1), ()),
                    ((), (0, 1)),
                    ((0,), (1,)),
                    ((1,), (0,)),
                )
            elif k_len == 3:
                cands = (
                    ((0, 1, 2), ()),
                    ((), (0, 1, 2)),
                    ((0,), (1, 2)),
                    ((1, 2), (0,)),
                    ((0, 1), (2,)),
                    ((2,), (0, 1)),
                    ((0, 2), (1,)),
                    ((1,), (0, 2)),
                )
            else:
                all_locs = tuple(range(k_len))
                cands_l: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = [(all_locs, ()), ((), all_locs)]
                seen_p = set(cands_l)
                # All contiguous pitch splits (normal and crossed when k_len <= 6)
                for split_k in range(1, k_len):
                    g_hi = all_locs[:split_k]
                    g_lo = all_locs[split_k:]
                    if (g_hi, g_lo) not in seen_p:
                        seen_p.add((g_hi, g_lo))
                        cands_l.append((g_hi, g_lo))
                    if k_len <= 6 and (g_lo, g_hi) not in seen_p:
                        seen_p.add((g_lo, g_hi))
                        cands_l.append((g_lo, g_hi))
                # Duration-consistent split when chord contains genuine held-note contrast (>= 1.8x)
                if max(g_durs) / min(g_durs) >= 1.8:
                    med_d = sorted(g_durs)[k_len // 2]
                    g_long = tuple(r for r in range(k_len) if g_durs[r] > med_d * 1.3)
                    g_short = tuple(r for r in range(k_len) if r not in g_long)
                    if g_long and g_short:
                        for pair in ((g_long, g_short), (g_short, g_long)):
                            if pair not in seen_p:
                                seen_p.add(pair)
                                cands_l.append(pair)
                cands = tuple(cands_l)

            # Precompute state-independent per-candidate intra-chord scores
            cand_info = []
            for g1, g2 in cands:
                intra_bonus = 0.0
                if g1 and g2:
                    if len(g1) > 1:
                        r1 = max(g_durs[r] for r in g1) / min(g_durs[r] for r in g1)
                        if r1 >= 1.8:
                            intra_bonus -= 0.35 * _log(r1)
                        m1 = sum(g_durs[r] for r in g1) / len(g1)
                    else:
                        m1 = g_durs[g1[0]]
                    if len(g2) > 1:
                        r2 = max(g_durs[r] for r in g2) / min(g_durs[r] for r in g2)
                        if r2 >= 1.8:
                            intra_bonus -= 0.35 * _log(r2)
                        m2 = sum(g_durs[r] for r in g2) / len(g2)
                    else:
                        m2 = g_durs[g2[0]]
                    dr = (m1 / m2) if m1 >= m2 else (m2 / m1)
                    if dr >= 1.8:
                        intra_bonus += dur_sep_w * _log(dr)
                else:
                    dr = max(g_durs) / min(g_durs)
                    if dr >= 1.8:
                        intra_bonus -= 0.35 * _log(dr)

                g1_meta = []
                if g1:
                    g1_ord = g1 if len(g1) == 1 else tuple(r for r in order_by_gi if r in g1)
                    for pos_k, r in enumerate(g1_ord):
                        if pos_k == 0:
                            g1_meta.append((r, False, 0.0))
                        else:
                            gi = group[r]
                            p_intra = cm_probs[gi]
                            ip_r = intra_p[r]
                            for prev_r in g1_ord[:pos_k]:
                                p_intra += ip_r[prev_r]
                            g1_meta.append((r, True, p_intra))
                            margin = cm_lps[gi] - nv_lps[gi]
                            margin = 6.0 if margin > 6.0 else (-2.0 if margin < -2.0 else margin)
                            intra_bonus += cm_margin_w * (margin - cm_margin_center)

                g2_meta = []
                if g2:
                    g2_ord = g2 if len(g2) == 1 else tuple(r for r in order_by_gi if r in g2)
                    for pos_k, r in enumerate(g2_ord):
                        if pos_k == 0:
                            g2_meta.append((r, False, 0.0))
                        else:
                            gi = group[r]
                            p_intra = cm_probs[gi]
                            ip_r = intra_p[r]
                            for prev_r in g2_ord[:pos_k]:
                                p_intra += ip_r[prev_r]
                            g2_meta.append((r, True, p_intra))
                            margin = cm_lps[gi] - nv_lps[gi]
                            margin = 6.0 if margin > 6.0 else (-2.0 if margin < -2.0 else margin)
                            intra_bonus += cm_margin_w * (margin - cm_margin_center)

                p1_pts = tuple(g_pitches[r] for r in g1) if g1 else ()
                p2_pts = tuple(g_pitches[r] for r in g2) if g2 else ()
                p1_mean = (sum(p1_pts) / len(p1_pts)) if g1 else 0.0
                p2_mean = (sum(p2_pts) / len(p2_pts)) if g2 else 0.0
                # Voice crossing penalty (group sorted high->low, so p2_pts[0] is max and p1_pts[-1] is min)
                if g1 and g2 and p2_pts[0] > p1_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p2_pts[0] - p1_pts[-1])

                cand_info.append((
                    g1, g2, tuple(g1_meta), tuple(g2_meta), intra_bonus,
                    p1_mean, p2_mean, p1_pts, p2_pts,
                ))

            next_cands = []
            for st_idx, st in enumerate(beam):
                (
                    sc0,
                    a1, lg1, rec1, act1, end1, lon1, ema1,
                    a2, lg2, rec2, act2, end2, lon2, ema2,
                    _hp,
                ) = st

                still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[1] > t_ov_thr)
                still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[1] > t_ov_thr)

                p_hist1 = [0.0] * k_len
                l_first1 = [0.0] * k_len
                pj1 = [0.0] * k_len
                if a1:
                    for r in range(k_len):
                        gi = group[r]
                        s_p = 0.0
                        found = False
                        if g_vp is not None:
                            vpr = g_vp[r]
                            for lj in lg1:
                                d = gi - lj
                                if 0 < d <= lb:
                                    v = vpr[d - 1]
                                elif 0 < -d <= lb:
                                    v = vp_rows[lj][-d - 1]
                                else:
                                    v = -1.0
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec1:
                                    d = gi - lj
                                    if 0 < d <= lb:
                                        v = vpr[d - 1]
                                    elif 0 < -d <= lb:
                                        v = vp_rows[lj][-d - 1]
                                    else:
                                        v = -1.0
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        else:
                            for lj in lg1:
                                v = _dict_edge_prob(gi, lj)
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec1:
                                    v = _dict_edge_prob(gi, lj)
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        p_hist1[r] = s_p
                        if found:
                            l_first1[r] = _log(s_p if s_p > min_prob else min_prob)
                        else:
                            nv = nv_lps[gi]
                            l_first1[r] = -1.0 + 0.15 * (nv if nv > -4.0 else -4.0)
                        dp1 = g_pitches[r] - ema1
                        if dp1 < 0.0:
                            dp1 = -dp1
                        pj1[r] = -pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)

                p_hist2 = [0.0] * k_len
                l_first2 = [0.0] * k_len
                pj2 = [0.0] * k_len
                if a2:
                    for r in range(k_len):
                        gi = group[r]
                        s_p = 0.0
                        found = False
                        if g_vp is not None:
                            vpr = g_vp[r]
                            for lj in lg2:
                                d = gi - lj
                                if 0 < d <= lb:
                                    v = vpr[d - 1]
                                elif 0 < -d <= lb:
                                    v = vp_rows[lj][-d - 1]
                                else:
                                    v = -1.0
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec2:
                                    d = gi - lj
                                    if 0 < d <= lb:
                                        v = vpr[d - 1]
                                    elif 0 < -d <= lb:
                                        v = vp_rows[lj][-d - 1]
                                    else:
                                        v = -1.0
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        else:
                            for lj in lg2:
                                v = _dict_edge_prob(gi, lj)
                                if v >= 0.0:
                                    s_p += v
                                    found = True
                            if not found:
                                for lj in rec2:
                                    v = _dict_edge_prob(gi, lj)
                                    if v >= 0.0:
                                        s_p += 0.7 * v
                                        found = True
                        p_hist2[r] = s_p
                        if found:
                            l_first2[r] = _log(s_p if s_p > min_prob else min_prob)
                        else:
                            nv = nv_lps[gi]
                            l_first2[r] = -1.2 + 0.15 * (nv if nv > -4.0 else -4.0)
                        dp2 = g_pitches[r] - ema2
                        if dp2 < 0.0:
                            dp2 = -dp2
                        pj2[r] = -pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                else:
                    for r in range(k_len):
                        nv = nv_lps[group[r]]
                        l_first2[r] = 0.25 * (nv if nv > -6.0 else -6.0)

                l2_idle = a2 and ((t_on - lon2) > 4.0)

                for ci, (g1, g2, g1_meta, g2_meta, intra_bonus, p1_mean, p2_mean, p1_pts, p2_pts) in enumerate(cand_info):
                    if not a1 and not a2:
                        if not g1:
                            continue
                        if g2 and p2_mean > p1_mean:
                            continue

                    sc = sc0 + intra_bonus
                    if g1:
                        if still1:
                            for sp, _eq in still1:
                                if sp not in p1_pts:
                                    sc -= overlap_pen_w
                                    break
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
                        if still2:
                            for sp, _eq in still2:
                                if sp not in p2_pts:
                                    sc -= overlap_pen_w
                                    break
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
                            elif not g1 and not still1 and not still2:
                                sc -= l2_homophony_pen
                            for r, is_mate, p_intra in g2_meta:
                                if is_mate:
                                    pt = p_intra + p_hist2[r]
                                    sc += _log(pt if pt > min_prob else min_prob) + pj2[r]
                                else:
                                    sc += l_first2[r] + pj2[r]

                    if a1 and a2:
                        if g1 and not g2 and p1_mean < ema2 - 2.0:
                            sc -= 0.15
                        elif g2 and not g1 and p2_mean > ema1 + 2.0:
                            sc -= 0.15

                    next_cands.append((sc, st_idx, ci, still1, still2))

            next_cands.sort(key=lambda x: x[0], reverse=True)
            thr_sc = next_cands[0][0] - beam_margin
            new_beam = []
            seen_sigs = set()

            for sc, st_idx, ci, still1, still2 in next_cands:
                if sc < thr_sc:
                    break
                (
                    _sc0,
                    a1, lg1, rec1, _act1, end1, lon1, ema1,
                    a2, lg2, rec2, _act2, end2, lon2, ema2,
                    hptr,
                ) = beam[st_idx]
                g1, g2, _g1m, _g2m, _ib, p1_mean, p2_mean, p1_pts, p2_pts = cand_info[ci]

                if g1:
                    g1_gi = tuple(group[r] for r in g1)
                    na1 = True
                    nlg1 = g1_gi
                    nrec1 = (rec1 + g1_gi)[-8:]
                    new_a1 = tuple((g_pitches[r], g_ends[r]) for r in g1)
                    nact1 = (tuple(x for x in still1 if x[0] not in p1_pts) + new_a1) if still1 else new_a1
                    nend1 = max(x[1] for x in nact1)
                    nlon1 = t_on
                    nema1 = p1_mean if not a1 else (0.65 * ema1 + 0.35 * p1_mean)
                else:
                    g1_gi = ()
                    na1, nlg1, nrec1, nact1, nend1, nlon1, nema1 = a1, lg1, rec1, still1, end1, lon1, ema1

                if g2:
                    g2_gi = tuple(group[r] for r in g2)
                    na2 = True
                    nlg2 = g2_gi
                    nrec2 = (rec2 + g2_gi)[-8:]
                    new_a2 = tuple((g_pitches[r], g_ends[r]) for r in g2)
                    nact2 = (tuple(x for x in still2 if x[0] not in p2_pts) + new_a2) if still2 else new_a2
                    nend2 = max(x[1] for x in nact2)
                    nlon2 = t_on
                    nema2 = p2_mean if not a2 else (0.65 * ema2 + 0.35 * p2_mean)
                else:
                    g2_gi = ()
                    na2, nlg2, nrec2, nact2, nend2, nlon2, nema2 = a2, lg2, rec2, still2, end2, lon2, ema2

                lg1_s = nlg1 if (nlg1 and nlg1[-1] >= gi_lb) else ()
                lg2_s = nlg2 if (nlg2 and nlg2[-1] >= gi_lb) else ()
                sig = (na1, na2, lg1_s, lg2_s, int(nend1 * 8.0) if nact1 else -1, int(nend2 * 8.0) if nact2 else -1)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                new_beam.append((
                    sc,
                    na1, nlg1, nrec1, nact1, nend1, nlon1, nema1,
                    na2, nlg2, nrec2, nact2, nend2, nlon2, nema2,
                    (hptr, g1_gi, g2_gi),
                ))
                if len(new_beam) >= bw:
                    break
            beam = new_beam

        # Backtrack optimal voice path
        best_ptr = beam[0][-1]
        while best_ptr is not None:
            prev_ptr, g1_gi, g2_gi = best_ptr
            for gi in g1_gi:
                qnotes[gi].voice = 1
            for gi in g2_gi:
                qnotes[gi].voice = 2
            best_ptr = prev_ptr


# ---------------------------------------------------------------------------
# 5. Neural Pitch Spelling Decoder (with hard |alter| <= 2 mask & ps13 fallback)
# ---------------------------------------------------------------------------
def decode_pitch_spelling_neural(
    pitches: Sequence[int],
    spelling_logits: Optional[np.ndarray] = None,
    *,
    key_fifths: int = 0,
    note_key_fifths: Optional[Sequence[int]] = None,
) -> List[Tuple[str, int, int]]:
    """Decode `(step, alter, octave)` from Pass-2 `spelling_logits (N, 7)` or fall back to `ps13`."""
    n = len(pitches)
    if n == 0:
        return []
    if spelling_logits is None:
        return spell_pitches_ps13(pitches, key_fifths=key_fifths, note_key_fifths=note_key_fifths)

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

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


# Explicit epsilon & sequential summation constants for bit-exact Python/Swift/Rust voice parity
_VOICE_TIE_EPS: float = 1e-12


def _seq_mean_f64(values: Sequence[float]) -> float:
    """Compute arithmetic mean via explicit left-to-right float64 accumulation.

    Avoids Python 3.12+ compensated `sum()` Neumaier summation so Swift/Rust/C ports
    produce bit-identical voice-lane duration and pitch means on 3+ note chords.
    """
    acc = 0.0
    for v in values:
        acc += float(v)
    return acc / float(len(values))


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
    # Each state is: (assign_tuple, em_score, rh_min, rh_max, rh_mid, lh_min, lh_max, lh_mid)
    cand_states: List[
        List[Tuple[Tuple[int, ...], float, Optional[int], Optional[int], float, Optional[int], Optional[int], float]]
    ] = []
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
            rh_mid = 0.5 * (rh_min + rh_max) if (rh_min is not None and rh_max is not None) else 0.0
            lh_mid = 0.5 * (lh_min + lh_max) if (lh_min is not None and lh_max is not None) else 0.0

            if rh_min is not None and rh_max is not None:
                em += _hand_span_penalty(rh_max - rh_min)
            if lh_min is not None and lh_max is not None:
                em += _hand_span_penalty(lh_max - lh_min)
            # Soft intra-slice hand-crossing penalty
            if lh_max is not None and rh_min is not None and lh_max > rh_min:
                em -= 1.20 + 0.15 * float(lh_max - rh_min)
            scored.append((a, em, rh_min, rh_max, rh_mid, lh_min, lh_max, lh_mid))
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

        # Fast path: when dt > 0.30 and no monophonic switch penalty applies, trans == 0 everywhere.
        if dt > 0.30 and mono_switch_pen == 0.0:
            best_pi = int(np.argmax(prev_dp))
            best_p = float(prev_dp[best_pi])
            cur_dp = np.array([best_p + st[1] for st in cur_cands], dtype=np.float64)
            cur_bp = np.full((len(cur_cands),), best_pi, dtype=np.int32)
            dp_scores.append(cur_dp)
            back_ptrs.append(cur_bp)
            continue

        cur_dp = np.empty((len(cur_cands),), dtype=np.float64)
        cur_bp = np.empty((len(cur_cands),), dtype=np.int32)
        prev_dp_l = prev_dp.tolist()
        # Branch-and-bound order: all transition penalties are <= 0.0, so once p_dp + em_c < best_val
        # remaining predecessors cannot improve best_val.
        order_p = sorted(range(len(prev_cands)), key=lambda idx_p: (-prev_dp_l[idx_p], idx_p))
        chk_08 = dt <= 0.08
        chk_25 = dt <= 0.25
        chk_20 = dt <= 0.20

        for ci, (_a_c, em_c, rh_min_c, rh_max_c, rh_mid_c, lh_min_c, lh_max_c, lh_mid_c) in enumerate(cur_cands):
            best_val = -1e18
            best_pi = 0
            has_rh_c = rh_min_c is not None
            has_lh_c = lh_min_c is not None
            for pi in order_p:
                p_dp = prev_dp_l[pi]
                if p_dp + em_c < best_val - 1e-12:
                    break
                _a_p, _em_p, rh_min_p, rh_max_p, rh_mid_p, lh_min_p, lh_max_p, lh_mid_p = prev_cands[pi]
                trans = 0.0
                if mono_switch_pen > 0.0 and (has_rh_c != (rh_min_p is not None)):
                    # Preserve single-hand continuity on stepwise monophonic lines (e.g. scales / melodies)
                    trans -= mono_switch_pen
                if chk_25:
                    # Rapid-succession same-hand span check (rolled / broken chords <= 80 ms)
                    if chk_08:
                        if has_rh_c and rh_min_p is not None:
                            comb = (rh_max_c if rh_max_c > rh_max_p else rh_max_p) - (
                                rh_min_c if rh_min_c < rh_min_p else rh_min_p
                            )
                            if comb > 13:
                                trans -= 0.40 * float(comb - 13)
                        if has_lh_c and lh_min_p is not None:
                            comb = (lh_max_c if lh_max_c > lh_max_p else lh_max_p) - (
                                lh_min_c if lh_min_c < lh_min_p else lh_min_p
                            )
                            if comb > 13:
                                trans -= 0.40 * float(comb - 13)
                    # Large rapid hand-teleport penalty
                    if has_rh_c and rh_min_p is not None:
                        jump = abs(rh_mid_c - rh_mid_p)
                        if jump > 14.0:
                            trans -= 0.12 * (jump - 14.0)
                    if has_lh_c and lh_min_p is not None:
                        jump = abs(lh_mid_c - lh_mid_p)
                        if jump > 14.0:
                            trans -= 0.12 * (jump - 14.0)
                    # Cross-slice hand inversion cost
                    if chk_20:
                        if has_rh_c and lh_max_p is not None and rh_min_c < lh_max_p:
                            trans -= 0.25
                        if lh_max_c is not None and rh_min_p is not None and lh_max_c > rh_min_p:
                            trans -= 0.25

                val = p_dp + trans + em_c
                if val > best_val or (val == best_val and pi < best_pi):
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
# 3. Structured & Coupled Duration Decoding (duration_logits + duration_log_q)
# ---------------------------------------------------------------------------
def compute_duration_candidates(
    notes: Sequence[NoteEvent],
    grid: BeatGridV2,
    onset_beats: np.ndarray,
    duration_logits: np.ndarray,
    duration_log_q: np.ndarray,
    is_grace: np.ndarray,
    *,
    pedals: Optional[Sequence[PedalInterval]] = None,
    offset_semantics: float = 0.0,
    reg_weight: float = 0.60,
    reg_sigma: float = 0.35,
    top_k: int = 3,
) -> Dict[str, np.ndarray]:
    """Compute base neural + same-pitch-capped duration scores & top-K candidates per note.

    Returns a dict with:
      - `base_scores`: `(N, 24)` float64 scores over non-grace duration classes
      - `top_k_classes`: `(N, K)` int32 top-K class indices (best first)
      - `top_k_durs`: `(N, K)` float64 top-K durations in quarters
      - `top_k_scores`: `(N, K)` float64 top-K scores
      - `is_grace_out`: `(N,)` bool
      - `eff_sound_dur_sec`: `(N,)` float64 pedal-aware effective sounding duration
      - `onset_q`: `(N,)` float64 quantized onset in quarters
      - `ob_key`: `(N,)` int64 quantized onset key (`round(onset_beats * 48)`)
      - `bar_rem_q`: `(N,)` float64 remaining quarters to current barline
      - `under_pedal`: `(N,)` bool whether release falls inside a sustain pedal interval
      - `on_sec`: `(N,)` float64 note onset seconds
    """
    n = len(notes)
    n_valid_dur = NUM_DURATION_CLASSES - 1  # 24 non-grace duration classes
    k_use = max(1, min(int(top_k), n_valid_dur))
    dur_vocab = np.asarray(DURATION_QUARTERS_VOCAB[:n_valid_dur], dtype=np.float64)

    if n == 0:
        return {
            "base_scores": np.empty((0, n_valid_dur), dtype=np.float64),
            "top_k_classes": np.empty((0, k_use), dtype=np.int32),
            "top_k_durs": np.empty((0, k_use), dtype=np.float64),
            "top_k_scores": np.empty((0, k_use), dtype=np.float64),
            "is_grace_out": np.empty((0,), dtype=bool),
            "eff_sound_dur_sec": np.empty((0,), dtype=np.float64),
            "onset_q": np.empty((0,), dtype=np.float64),
            "ob_key": np.empty((0,), dtype=np.int64),
            "bar_rem_q": np.empty((0,), dtype=np.float64),
            "under_pedal": np.empty((0,), dtype=bool),
            "on_sec": np.empty((0,), dtype=np.float64),
        }

    log_p = _log_softmax_np(duration_logits, axis=-1)  # [N, 25]
    pitches = np.array([nt.pitch for nt in notes], dtype=np.int32)
    on_sec = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
    off_sec = np.array([nt.offset_sec for nt in notes], dtype=np.float64)
    sound_dur_sec = np.maximum(0.01, off_sec - on_sec)
    onset_q = grid.beats_to_quarters(onset_beats)
    ob_key = np.rint(onset_beats * 48.0).astype(np.int64)

    # Same-pitch next onset in quarters and seconds (never extend past own re-strike)
    same_pitch_gap_q = np.full(n, 16.0, dtype=np.float64)
    next_same_pitch_sec = np.full(n, np.inf, dtype=np.float64)
    time_order = np.argsort(ob_key, kind="stable")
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
    eff_sound_dur_sec = sound_dur_sec.copy()
    under_pedal = np.zeros(n, dtype=bool)
    if pedals:
        raw_iv = sorted(
            (float(p.onset_sec), float(p.offset_sec))
            for p in pedals
            if float(p.offset_sec) > float(p.onset_sec) + 1e-3
        )
        if raw_iv:
            # Merge overlapping/adjacent pedal intervals so binary search is exact even on raw MIDI
            ped_iv: List[Tuple[float, float]] = [raw_iv[0]]
            for ps, pe in raw_iv[1:]:
                if ps <= ped_iv[-1][1]:
                    if pe > ped_iv[-1][1]:
                        ped_iv[-1] = (ped_iv[-1][0], pe)
                else:
                    ped_iv.append((ps, pe))
            p_starts = np.array([iv[0] for iv in ped_iv], dtype=np.float64)
            p_ends = np.array([iv[1] for iv in ped_iv], dtype=np.float64)
            # Mark notes whose release falls inside a sustain pedal interval (±70 ms matches eval_m2)
            idx_up = np.searchsorted(p_starts, off_sec + 0.07, side="right") - 1
            for i in range(n):
                pi = int(idx_up[i])
                if pi >= 0 and off_sec[i] <= p_ends[pi] + 0.07:
                    under_pedal[i] = True
            if float(offset_semantics) < 0.5:
                idx_p = np.searchsorted(p_starts, off_sec + 0.04, side="right") - 1
                for i in range(n):
                    pi = int(idx_p[i])
                    if pi >= 0 and p_ends[pi] > off_sec[i]:
                        eff_off = min(float(p_ends[pi]), float(next_same_pitch_sec[i]))
                        if eff_off > off_sec[i]:
                            eff_sound_dur_sec[i] = max(float(sound_dur_sec[i]), eff_off - float(on_sec[i]))

    # Remaining quarters to current barline (using actual first downbeat for pickup measure 0)
    bar_rem_q = grid.beats_to_bar_rem_q(onset_beats)

    is_grace_out = np.asarray(is_grace, dtype=bool).copy()
    inv_2sig2 = 0.5 / max(1e-4, reg_sigma * reg_sigma)
    dlog_arr = np.asarray(duration_log_q, dtype=np.float64)
    grace_mask = is_grace_out | (
        (np.argmax(log_p, axis=1) == (NUM_DURATION_CLASSES - 1)) & (np.exp(log_p[:, -1]) > 0.60)
    )
    is_grace_out[grace_mask] = True

    reg_diff = DURATION_LOG2_ARR[None, :] - dlog_arr[:, None]
    base_scores = log_p[:, :n_valid_dur].astype(np.float64, copy=True) - (float(reg_weight) * inv_2sig2) * (
        reg_diff * reg_diff
    )

    sp_mask = (same_pitch_gap_q < 15.0)[:, None]
    sp_cap = same_pitch_gap_q[:, None]
    over = sp_mask & (dur_vocab[None, :] > (sp_cap * 1.05 + 1e-3))
    apply_over = over & (~np.all(over, axis=1, keepdims=True))
    if np.any(apply_over):
        base_scores = np.where(apply_over, base_scores - (4.0 + 2.0 * (dur_vocab[None, :] - sp_cap)), base_scores)

    # Sort negated scores with stable sort so descending top-K breaks exact ties by smaller class ID.
    order = np.argsort(-base_scores, axis=1, kind="stable")[:, :k_use]
    top_k_classes = order.astype(np.int32)
    top_k_durs = dur_vocab[top_k_classes]
    top_k_scores = np.take_along_axis(base_scores, top_k_classes, axis=1)

    if np.any(grace_mask):
        base_scores[grace_mask] = -1e9
        top_k_classes[grace_mask] = NUM_DURATION_CLASSES - 1
        top_k_durs[grace_mask] = 0.125
        top_k_scores[grace_mask] = -1e9

    return {
        "base_scores": base_scores,
        "top_k_classes": top_k_classes,
        "top_k_durs": top_k_durs,
        "top_k_scores": top_k_scores,
        "is_grace_out": is_grace_out,
        "eff_sound_dur_sec": eff_sound_dur_sec,
        "onset_q": onset_q,
        "ob_key": ob_key,
        "bar_rem_q": bar_rem_q,
        "under_pedal": under_pedal,
        "on_sec": on_sec,
    }


def _compute_next_group_gaps(
    group_keys: np.ndarray,
    ob_key: np.ndarray,
    onset_q: np.ndarray,
    on_sec: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each unique value in `group_keys`, compute `(next_q, next_sec)` to next distinct principal `ob_key`."""
    n = len(ob_key)
    next_q = np.full(n, 16.0, dtype=np.float64)
    next_sec = np.full(n, 4.0, dtype=np.float64)
    active = (~np.asarray(ignore_mask, dtype=bool)) if ignore_mask is not None else np.ones(n, dtype=bool)
    for g_val in np.unique(group_keys):
        s_idx = np.flatnonzero((group_keys == g_val) & active)
        if s_idx.size == 0:
            continue
        s_ord = s_idx[np.argsort(ob_key[s_idx], kind="stable")]
        s_keys = ob_key[s_ord]
        splits = np.flatnonzero(np.diff(s_keys) != 0) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [s_ord.size]))
        for g in range(len(starts) - 1):
            cur_gi = s_ord[starts[g] : ends[g]]
            nxt_gi = s_ord[starts[g + 1] : ends[g + 1]]
            nxt_q_val = float(np.mean(onset_q[nxt_gi]))
            nxt_s_val = float(np.min(on_sec[nxt_gi]))
            next_q[cur_gi] = np.maximum(0.0625, nxt_q_val - onset_q[cur_gi])
            next_sec[cur_gi] = np.maximum(0.02, nxt_s_val - on_sec[cur_gi])
    return next_q, next_sec


def refine_durations_by_voice_lane(
    cand_info: Dict[str, np.ndarray],
    staff_ids: np.ndarray,
    voice_ids: np.ndarray,
    *,
    lane_next_onset_bonus: float = 2.20,
    pedal_lane_next_onset_bonus: Optional[float] = 2.90,
    bar_fill_bonus: float = 0.50,
    lane_overlap_pen: float = 1.40,
    chord_dur_pool_w: float = 0.0,
    staccato_frac: float = 0.25,
    max_lane_match_q: float = 8.05,
    restrict_to_top_k: bool = True,
    pedal_only_lane: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-score duration candidates against the assigned `(staff, voice)` lane's next onset & barline.

    Preserves barline fill and same-voice chord consistency without truncating held multi-voice notes
    against attacks in a different voice lane on the same staff.
    """
    base_scores = cand_info["base_scores"]
    is_grace_out = cand_info["is_grace_out"]
    eff_sound_dur_sec = cand_info["eff_sound_dur_sec"]
    onset_q = cand_info["onset_q"]
    ob_key = cand_info["ob_key"]
    bar_rem_q = cand_info["bar_rem_q"]
    under_pedal = cand_info["under_pedal"]
    on_sec = cand_info["on_sec"]
    top_k_classes = cand_info["top_k_classes"]

    n = base_scores.shape[0]
    n_valid_dur = NUM_DURATION_CLASSES - 1
    dur_vocab = np.asarray(DURATION_QUARTERS_VOCAB[:n_valid_dur], dtype=np.float64)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.int32),
        )

    st_arr = np.asarray(staff_ids, dtype=np.int64)
    v_arr = np.asarray(voice_ids, dtype=np.int64)
    lane_keys = st_arr * 16 + v_arr
    next_lane_q, next_lane_sec = _compute_next_group_gaps(
        lane_keys, ob_key, onset_q, on_sec, ignore_mask=is_grace_out
    )

    if pedal_only_lane:
        next_staff_q, next_staff_sec = _compute_next_group_gaps(
            st_arr, ob_key, onset_q, on_sec, ignore_mask=is_grace_out
        )
        use_q = np.where(under_pedal, next_lane_q, next_staff_q)
        use_sec = np.where(under_pedal, next_lane_sec, next_staff_sec)
    else:
        use_q = next_lane_q
        use_sec = next_lane_sec

    # Compute per-note lane-adjusted candidate scores (vectorized across N x 24)
    active_rows = ~is_grace_out
    if restrict_to_top_k:
        cand_mask = np.zeros((n, n_valid_dur), dtype=bool)
        if np.any(active_rows):
            act_idx = np.flatnonzero(active_rows)
            tk_act = top_k_classes[act_idx]
            cand_mask[act_idx[:, None], tk_act] = True
    else:
        cand_mask = np.broadcast_to(active_rows[:, None], (n, n_valid_dur)).copy()
    adj_scores = np.where(cand_mask, base_scores, -1e9)

    not_staccato = eff_sound_dur_sec >= (float(staccato_frac) * use_sec)
    use_q_col = use_q[:, None]
    eff_lnb = (
        np.where(under_pedal, float(pedal_lane_next_onset_bonus), float(lane_next_onset_bonus))
        if pedal_lane_next_onset_bonus is not None
        else np.full(n, float(lane_next_onset_bonus), dtype=np.float64)
    )
    cond_nl = active_rows & (eff_lnb != 0.0) & (use_q <= float(max_lane_match_q)) & not_staccato
    if np.any(cond_nl):
        tol_nl = np.maximum(0.02, 0.03 * use_q_col)
        match_nl = cand_mask & cond_nl[:, None] & (np.abs(dur_vocab[None, :] - use_q_col) <= tol_nl)
        adj_scores = np.where(match_nl, adj_scores + eff_lnb[:, None], adj_scores)

    if float(bar_fill_bonus) != 0.0:
        cond_bar = active_rows & (bar_rem_q >= 0.24) & (bar_rem_q <= 8.05) & (use_q >= (bar_rem_q - 0.02)) & not_staccato
        if np.any(cond_bar):
            bar_col = bar_rem_q[:, None]
            tol_bar = np.maximum(0.02, 0.03 * bar_col)
            match_bar = cand_mask & cond_bar[:, None] & (np.abs(dur_vocab[None, :] - bar_col) <= tol_bar)
            adj_scores = np.where(match_bar, adj_scores + float(bar_fill_bonus), adj_scores)

    if float(lane_overlap_pen) > 0.0:
        cond_ov_row = active_rows & (use_q < 15.0)
        if np.any(cond_ov_row):
            over = cand_mask & cond_ov_row[:, None] & (dur_vocab[None, :] > (use_q_col * 1.05 + 1e-3))
            apply_ov = over & np.any(cand_mask & (~over), axis=1, keepdims=True)
            adj_scores = np.where(apply_ov, adj_scores - float(lane_overlap_pen), adj_scores)

    # Optional gentle chord-mate duration pooling within identical (staff, voice, onset_key) chords
    if chord_dur_pool_w > 0.0:
        by_chord: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i in range(n):
            if not is_grace_out[i]:
                by_chord[(int(lane_keys[i]), int(ob_key[i]))].append(i)
        for idxs in by_chord.values():
            if len(idxs) > 1:
                # Pool full base_scores + bonuses so chord mates reinforce shared plausible durations
                chord_mean = np.mean(base_scores[idxs], axis=0)
                for ni in idxs:
                    valid_c = adj_scores[ni] > -1e8
                    adj_scores[ni, valid_c] += chord_dur_pool_w * chord_mean[valid_c]

    best_c = np.argmax(adj_scores, axis=1).astype(np.int32)
    dur_classes = np.where(is_grace_out, np.int32(NUM_DURATION_CLASSES - 1), best_c)
    dur_quarters = np.where(is_grace_out, 0.125, dur_vocab[best_c])
    return dur_quarters, is_grace_out.copy(), dur_classes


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
    voice_ids: Optional[np.ndarray] = None,
    lane_overlap_pen: float = 0.0,
    chord_dur_pool_w: float = 0.0,
    restrict_to_top_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse `duration_logits` + `duration_log_q` with same-pitch cap and pedal-aware next-onset / bar-fill bonuses.

    When `voice_ids` is provided, next-onset and bar-fill bonuses are evaluated against the note's
    assigned `(staff, voice)` lane rather than the whole staff.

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

    cand_info = compute_duration_candidates(
        notes,
        grid,
        onset_beats,
        duration_logits,
        duration_log_q,
        is_grace,
        pedals=pedals,
        offset_semantics=offset_semantics,
        reg_weight=reg_weight,
        reg_sigma=reg_sigma,
        top_k=3,
    )
    v_use = np.asarray(voice_ids, dtype=np.int64) if voice_ids is not None else np.ones(n, dtype=np.int64)
    return refine_durations_by_voice_lane(
        cand_info,
        staff_ids,
        v_use,
        lane_next_onset_bonus=next_onset_bonus,
        pedal_lane_next_onset_bonus=None,
        bar_fill_bonus=bar_fill_bonus,
        lane_overlap_pen=lane_overlap_pen,
        chord_dur_pool_w=chord_dur_pool_w,
        max_lane_match_q=4.05,
        restrict_to_top_k=restrict_to_top_k,
    )


# ---------------------------------------------------------------------------
# 4. Fast 3-Lane Per-Staff Beam Voice Assignment (34-class & 514-class logits)
# ---------------------------------------------------------------------------
def _unpack_voice_logits_to_lag_probs(
    voice_logits: np.ndarray,
    n: int,
    *,
    full_window_pointer: Optional[bool] = None,
    staff_ids: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw `(N, 34)` or `(N, 514)` / `(N, W+2)` voice logits to `(lag_logp, spec_logp)`.

    Returns:
        `(lag_logp, spec_logp)` where `spec_logp` has shape `(N, 2)` (`[new_voice, chord_mate]`) and
        `lag_logp` has shape `(N, L)` with entry `(i, d - 1)` equal to `log P(pred = i - d | i)` for
        lags `d = 1..L` (and `-1e9` where undefined or cross-staff when `staff_ids` is provided).
    """
    raw_v = np.array(voice_logits[:n], dtype=np.float64, copy=True)
    dim = int(raw_v.shape[1])
    if dim < 3:
        raise ValueError(f"voice_logits last dim must be >= 3, got {dim}")
    n_pred = dim - 2

    if full_window_pointer is None:
        # 34-class models have n_pred == 32; full-window pointer models have n_pred == 512 (or == n)
        is_full = (n_pred == M2_WINDOW_NOTES) or (n_pred == n and n_pred != M2_VOICE_LOOKBACK)
    else:
        is_full = bool(full_window_pointer)

    if staff_ids is not None and n > 0:
        st_arr = np.asarray(staff_ids[:n], dtype=np.int64)
        if is_full:
            m_valid = min(n, n_pred)
            ii = np.arange(n, dtype=np.int32)[:, None]
            jj = np.arange(m_valid, dtype=np.int32)[None, :]
            same_st = st_arr[:n, None] == st_arr[None, :m_valid]
            valid_p = (ii > jj) & same_st
            raw_v[:, :m_valid] = np.where(valid_p, raw_v[:, :m_valid], -1e9)
            if n_pred > m_valid:
                raw_v[:, m_valid:n_pred] = -1e9
        else:
            for r in range(1, min(n_pred, n) + 1):
                same_r = st_arr[r:] == st_arr[:-r]
                raw_v[r:, r - 1] = np.where(same_r, raw_v[r:, r - 1], -1e9)
                raw_v[:r, r - 1] = -1e9
            if n_pred > n:
                raw_v[:, n:n_pred] = -1e9

    v_lp = _log_softmax_np(raw_v, axis=-1)
    spec_logp = v_lp[:, -2:].astype(np.float32)

    if not is_full:
        lag_logp = v_lp[:, :n_pred].astype(np.float32)
        # Mask invalid lags d > i
        invalid = np.arange(n, dtype=np.int32)[:, None] < np.arange(1, n_pred + 1, dtype=np.int32)[None, :]
        lag_logp = np.where(invalid, np.float32(-1e9), lag_logp)
        if staff_ids is not None and n > 1:
            st_arr = np.asarray(staff_ids[:n], dtype=np.int64)
            for r in range(1, min(n_pred, n) + 1):
                same_r = st_arr[r:] == st_arr[:-r]
                lag_logp[r:, r - 1] = np.where(same_r, lag_logp[r:, r - 1], np.float32(-1e9))
        return lag_logp, spec_logp

    # Full-window absolute predecessor indexing: col j < i maps to lag d = i - j (index d - 1)
    max_lb = max(1, min(n - 1, n_pred - 1)) if n > 1 else 1
    lag_logp = np.full((n, max_lb), -1e9, dtype=np.float32)
    if n > 1:
        m_valid = min(n, n_pred)
        li, lj = np.tril_indices(m_valid, k=-1)
        d_idx = li - lj - 1
        keep = d_idx < max_lb
        li_k, lj_k, di_k = li[keep], lj[keep], d_idx[keep]
        if staff_ids is not None:
            st_arr = np.asarray(staff_ids[:n], dtype=np.int64)
            same_k = st_arr[li_k] == st_arr[lj_k]
            li_k, lj_k, di_k = li_k[same_k], lj_k[same_k], di_k[same_k]
        lag_logp[li_k, di_k] = v_lp[li_k, lj_k].astype(np.float32)
    return lag_logp, spec_logp


_CHORD_PARTITIONS_CACHE: Dict[
    Tuple[int, bool], Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]
] = {}


def _get_static_chord_partitions(
    k_len: int,
    use_lane3: bool,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    key = (int(k_len), bool(use_lane3))
    cached = _CHORD_PARTITIONS_CACHE.get(key)
    if cached is not None:
        return cached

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

    res = tuple(cands_l)
    _CHORD_PARTITIONS_CACHE[key] = res
    return res


def _prepare_voice_edge_tables(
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
        # Boxed list[list[float]] stays <= ~16 MB below 500k cells; larger full-window
        # tables use a packed float32 array wrapped in a C-level memoryview (~15 MB @ 7500x511).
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


def assign_voices_structured(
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
    _precomputed_voice_tables: Optional[
        Tuple[Optional[List[List[float]]], Optional[memoryview], int, List[float], List[float], List[float]]
    ] = None,
) -> None:
    """Assign up to 3 voice lanes per staff (`{1, 2, 3}`) via fast per-staff beam search.

    Key properties:
      - Exact active-note tracking per lane (`active_notes = [(pitch, end_q), ...]`, pruned as
        `onset_q >= end_q - 0.05`) and monotonic `lane_end_q = max(lane_end_q, cur_end)` so a
        shorter overlapping note never forgets a still-sounding longer held note.
      - Supports both legacy 34-class (`voice_lookback=32`) and full-window 514-class
        (`full_window_voice_pointer=True`) voice affinity logits (either pre-stitched via
        `voice_lookback_logp` + `acc_v_spec`, or passed directly via `voice_logits`).
      - Per-staff beam search (`beam_width = 6`) supporting up to `max_voices_per_staff` (`{1, 2, 3}`)
        lanes with tunable `open_voice3_penalty` so 3-voice fugues separate cleanly without
        fragmenting homophonic arpeggios.
    """
    n = len(qnotes)
    if n == 0:
        return

    max_v = int(max_voices_per_staff)
    if max_v < 1:
        raise ValueError(f"max_voices_per_staff must be >= 1, got {max_voices_per_staff}")
    if max_v == 1:
        for qn in qnotes:
            qn.voice = 1
        return

    _exp = math.exp
    _log = math.log
    min_prob = _exp(-6.0)
    lb = M2_VOICE_LOOKBACK
    bw = max(1, int(beam_width))
    beam_margin = 5.0
    use_lane3 = max_v >= 3

    # Tuned scoring hyperparameters (verified on internal_dev)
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
    # Grace notes carry zero metrical occupancy so they never trigger spurious held-note lane splits
    end_qs = [on_qs[i] if bool(qn.is_grace) else (on_qs[i] + dur_qs[i]) for i, qn in enumerate(qnotes)]
    staves = [int(qn.staff) for qn in qnotes]

    if _precomputed_voice_tables is not None:
        vp_rows, vp_mv, lb, nv_lps, cm_lps, cm_probs = _precomputed_voice_tables
    else:
        vp_rows, vp_mv, lb, nv_lps, cm_lps, cm_probs = _prepare_voice_edge_tables(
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
        if vp_rows is not None:
            vp_gi = vp_rows[gi]
            for lj in lg:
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
                for lj in rec:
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
        elif vp_mv is not None:
            for lj in lg:
                d = gi - lj
                if 0 < d <= lb:
                    v = vp_mv[gi, d - 1]
                elif 0 < -d <= lb:
                    v = vp_mv[lj, -d - 1]
                else:
                    v = -1.0
                if v >= 0.0:
                    s_p += v
                    found = True
            if not found:
                for lj in rec:
                    d = gi - lj
                    if 0 < d <= lb:
                        v = vp_mv[gi, d - 1]
                    elif 0 < -d <= lb:
                        v = vp_mv[lj, -d - 1]
                    else:
                        v = -1.0
                    if v >= 0.0:
                        s_p += 0.7 * v
                        found = True
        else:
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
        init_ema3 = 58.0 if staff == 1 else 38.0

        # Beam state tuple:
        # (score,
        #  a1, lg1, rec1, act1, end1, lon1, ema1,
        #  a2, lg2, rec2, act2, end2, lon2, ema2,
        #  a3, lg3, rec3, act3, end3, lon3, ema3,
        #  back_ptr)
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

            # ---- FAST PATH: single note (k_len == 1) ----
            if k_len == 1:
                gi = raw_g[0]
                t_on = on_qs[gi]
                t_ov_thr = t_on + 0.05
                gp = pitches[gi]
                ge = end_qs[gi]
                nv_gi = nv_lps[gi]
                nv_cl6 = nv_gi if nv_gi > -6.0 else -6.0
                nv_open2 = 0.25 * nv_cl6 - open_l2_pen
                nv_open3 = 0.25 * nv_cl6 - open_l3_pen

                next_cands = []
                for st_idx, st in enumerate(beam):
                    (
                        sc0,
                        a1, lg1, rec1, act1, end1, lon1, ema1,
                        a2, lg2, rec2, act2, end2, lon2, ema2,
                        a3, lg3, rec3, act3, end3, lon3, ema3,
                        _hp,
                    ) = st

                    still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[1] > t_ov_thr)
                    still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[1] > t_ov_thr)
                    still3 = () if (not act3 or end3 <= t_ov_thr) else tuple(x for x in act3 if x[1] > t_ov_thr)

                    # Option 1: assign to lane 1
                    sc1 = sc0
                    if still1:
                        for sp, _eq in still1:
                            if sp != gp:
                                sc1 -= overlap_pen_w
                                break
                    if a1:
                        _, l_h1 = _lane_hist_score(gi, lg1, rec1, -1.0)
                        sc1 += l_h1
                        dp1 = abs(gp - ema1)
                        sc1 -= pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)
                        if a2 and gp < ema2 - 2.0:
                            sc1 -= 0.15
                        if a3 and gp < ema3 - 2.0:
                            sc1 -= 0.15
                    next_cands.append((sc1, st_idx, 1, still1, still2, still3))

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
                            elif not still1 and not still2 and not still3:
                                sc2 -= l2_homophony_pen
                            _, l_h2 = _lane_hist_score(gi, lg2, rec2, -1.2)
                            sc2 += l_h2
                            dp2 = abs(gp - ema2)
                            sc2 -= pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                            if a1 and gp > ema1 + 2.0:
                                sc2 -= 0.15
                            if a3 and gp < ema3 - 2.0:
                                sc2 -= 0.15
                        next_cands.append((sc2, st_idx, 2, still1, still2, still3))

                    # Option 3: assign to lane 3 (only if lane 1 & 2 are already active;
                    # only open a brand-new lane 3 on a single note when BOTH lanes 1 & 2 are held!)
                    if use_lane3 and a1 and a2 and (a3 or (still1 and still2)):
                        sc3 = sc0
                        if still3:
                            for sp, _eq in still3:
                                if sp != gp:
                                    sc3 -= overlap_pen_w
                                    break
                        if not a3:
                            sc3 += nv_open3
                        else:
                            if (t_on - lon3) > 4.0:
                                sc3 -= max(l3_idle_p, open_l3_pen)
                            elif not (still1 and still2):
                                sc3 -= l3_homo_p
                            _, l_h3 = _lane_hist_score(gi, lg3, rec3, -1.3)
                            sc3 += l_h3
                            dp3 = abs(gp - ema3)
                            sc3 -= pitch_jump_w * (dp3 if dp3 < 30.0 else 30.0)
                            if gp > ema2 + 2.0:
                                sc3 -= 0.15
                            if gp > ema1 + 2.0:
                                sc3 -= 0.15
                        next_cands.append((sc3, st_idx, 3, still1, still2, still3))

                if len(next_cands) > 1:
                    next_cands.sort(key=lambda x: x[0], reverse=True)
                thr_sc = next_cands[0][0] - beam_margin
                new_beam = []
                seen_sigs = set()
                gi_tup = (gi,)
                gi_lb = gi - lb

                for sc, st_idx, lane_pick, still1, still2, still3 in next_cands:
                    if sc < thr_sc:
                        break
                    (
                        _sc0,
                        a1, lg1, rec1, _act1, end1, lon1, ema1,
                        a2, lg2, rec2, _act2, end2, lon2, ema2,
                        a3, lg3, rec3, _act3, end3, lon3, ema3,
                        hptr,
                    ) = beam[st_idx]
                    if lane_pick == 1:
                        nact1 = (tuple(x for x in still1 if x[0] != gp) + ((gp, ge),)) if still1 else ((gp, ge),)
                        nend1 = ge if len(nact1) == 1 else max(x[1] for x in nact1)
                        nema1 = float(gp) if not a1 else (0.65 * ema1 + 0.35 * gp)
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            True, a2, a3, gi_tup, lg2_s, lg3_s,
                            int(nend1 * 8.0),
                            int(end2 * 8.0) if still2 else -1,
                            int(end3 * 8.0) if still3 else -1,
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            True, gi_tup, (rec1 + gi_tup)[-8:], nact1, nend1, t_on, nema1,
                            a2, lg2, rec2, still2, end2, lon2, ema2,
                            a3, lg3, rec3, still3, end3, lon3, ema3,
                            (hptr, gi_tup, (), ()),
                        ))
                    elif lane_pick == 2:
                        nact2 = (tuple(x for x in still2 if x[0] != gp) + ((gp, ge),)) if still2 else ((gp, ge),)
                        nend2 = ge if len(nact2) == 1 else max(x[1] for x in nact2)
                        nema2 = float(gp) if not a2 else (0.65 * ema2 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            a1, True, a3, lg1_s, gi_tup, lg3_s,
                            int(end1 * 8.0) if still1 else -1,
                            int(nend2 * 8.0),
                            int(end3 * 8.0) if still3 else -1,
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            a1, lg1, rec1, still1, end1, lon1, ema1,
                            True, gi_tup, (rec2 + gi_tup)[-8:], nact2, nend2, t_on, nema2,
                            a3, lg3, rec3, still3, end3, lon3, ema3,
                            (hptr, (), gi_tup, ()),
                        ))
                    else:
                        nact3 = (tuple(x for x in still3 if x[0] != gp) + ((gp, ge),)) if still3 else ((gp, ge),)
                        nend3 = ge if len(nact3) == 1 else max(x[1] for x in nact3)
                        nema3 = float(gp) if not a3 else (0.65 * ema3 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        sig = (
                            a1, a2, True, lg1_s, lg2_s, gi_tup,
                            int(end1 * 8.0) if still1 else -1,
                            int(end2 * 8.0) if still2 else -1,
                            int(nend3 * 8.0),
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            a1, lg1, rec1, still1, end1, lon1, ema1,
                            a2, lg2, rec2, still2, end2, lon2, ema2,
                            True, gi_tup, (rec3 + gi_tup)[-8:], nact3, nend3, t_on, nema3,
                            (hptr, (), (), gi_tup),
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
            gi_lb = max(group) - lb
            order_by_gi = sorted(range(k_len), key=lambda r: group[r])

            # Precompute intra-chord pairwise affinity probabilities once per chord
            intra_p = [[0.0] * k_len for _ in range(k_len)]
            for r in range(k_len):
                gir = group[r]
                for q in range(k_len):
                    giq = group[q]
                    if gir > giq:
                        v = _edge_prob(gir, giq)
                        if v >= 0.0:
                            intra_p[r][q] = v

            # Build candidate 1-, 2-, or 3-lane partitions `(g1, g2, g3)`
            if k_len >= 4 and (max(g_durs) / min(g_durs) >= 1.8):
                all_locs = tuple(range(k_len))
                cands_l: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []
                seen_p = set()

                def _add_cand(c1: Tuple[int, ...], c2: Tuple[int, ...], c3: Tuple[int, ...]) -> None:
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
                cands_seq: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = cands_l
            else:
                cands_seq = _get_static_chord_partitions(k_len, use_lane3)

            # Precompute state-independent per-candidate intra-chord scores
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
                    # Duration separation bonus between distinct voice lanes
                    max_m = max(means)
                    min_m = min(means)
                    dr = max_m / max(1e-6, min_m)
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

                # Pairwise voice crossing penalties (group sorted high->low)
                if g1 and g2 and p2_pts[0] > p1_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p2_pts[0] - p1_pts[-1])
                if g1 and g3 and p3_pts[0] > p1_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p1_pts[-1])
                if g2 and g3 and p3_pts[0] > p2_pts[-1]:
                    intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p2_pts[-1])

                cand_info.append((
                    g1, g2, g3, metas[0], metas[1], metas[2], intra_bonus,
                    p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts,
                ))

            n_distinct_durs = len({round(d * 16.0) for d in g_durs})
            chord_has_2_durs = k_len >= 2 and n_distinct_durs >= 2
            chord_has_3_durs = k_len >= 3 and n_distinct_durs >= 3

            next_cands = []
            for st_idx, st in enumerate(beam):
                (
                    sc0,
                    a1, lg1, rec1, act1, end1, lon1, ema1,
                    a2, lg2, rec2, act2, end2, lon2, ema2,
                    a3, lg3, rec3, act3, end3, lon3, ema3,
                    _hp,
                ) = st

                still1 = () if (not act1 or end1 <= t_ov_thr) else tuple(x for x in act1 if x[1] > t_ov_thr)
                still2 = () if (not act2 or end2 <= t_ov_thr) else tuple(x for x in act2 if x[1] > t_ov_thr)
                still3 = () if (not act3 or end3 <= t_ov_thr) else tuple(x for x in act3 if x[1] > t_ov_thr)

                p_hist1 = [0.0] * k_len
                l_first1 = [0.0] * k_len
                pj1 = [0.0] * k_len
                if a1:
                    for r in range(k_len):
                        s_p, l_f = _lane_hist_score(group[r], lg1, rec1, -1.0)
                        p_hist1[r] = s_p
                        l_first1[r] = l_f
                        dp1 = abs(g_pitches[r] - ema1)
                        pj1[r] = -pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)

                p_hist2 = [0.0] * k_len
                l_first2 = [0.0] * k_len
                pj2 = [0.0] * k_len
                if a2:
                    for r in range(k_len):
                        s_p, l_f = _lane_hist_score(group[r], lg2, rec2, -1.2)
                        p_hist2[r] = s_p
                        l_first2[r] = l_f
                        dp2 = abs(g_pitches[r] - ema2)
                        pj2[r] = -pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                else:
                    for r in range(k_len):
                        nv = nv_lps[group[r]]
                        l_first2[r] = 0.25 * (nv if nv > -6.0 else -6.0)

                p_hist3 = [0.0] * k_len
                l_first3 = [0.0] * k_len
                pj3 = [0.0] * k_len
                if use_lane3:
                    if a3:
                        for r in range(k_len):
                            s_p, l_f = _lane_hist_score(group[r], lg3, rec3, -1.3)
                            p_hist3[r] = s_p
                            l_first3[r] = l_f
                            dp3 = abs(g_pitches[r] - ema3)
                            pj3[r] = -pitch_jump_w * (dp3 if dp3 < 30.0 else 30.0)
                    else:
                        for r in range(k_len):
                            nv = nv_lps[group[r]]
                            l_first3[r] = 0.25 * (nv if nv > -6.0 else -6.0)

                l2_idle = a2 and ((t_on - lon2) > 4.0)
                l3_idle = a3 and ((t_on - lon3) > 4.0)
                any_still = bool(still1 or still2 or still3)
                both_12_held = bool(still1 and still2)

                for ci, (
                    g1, g2, g3, g1_meta, g2_meta, g3_meta, intra_bonus,
                    p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts,
                ) in enumerate(cand_info):
                    # Symmetry breaking on unopened lanes (tie-break epsilon keeps Python/Swift/Rust identical)
                    if not a1 and not a2 and not a3:
                        if not g1:
                            continue
                        if g2 and p2_mean > p1_mean + _VOICE_TIE_EPS:
                            continue
                        if g3:
                            if not g2 or p3_mean > p2_mean + _VOICE_TIE_EPS or not chord_has_3_durs:
                                continue
                    elif g3 and not a3:
                        # Open lane 3 when lanes 1 & 2 are both held, OR 1 lane is held + 2 distinct-duration
                        # voices enter together, OR incoming chord has 3 distinct durations across all 3 lanes
                        if not ((a1 or g1) and (a2 or g2)):
                            continue
                        held_plus_two_enter = (
                            (bool(still1) and bool(g2) and chord_has_2_durs)
                            or (bool(still2) and bool(g1) and chord_has_2_durs)
                        )
                        if not (both_12_held or held_plus_two_enter or (g1 and g2 and chord_has_3_durs)):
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
                            elif not g1 and not g3 and not any_still:
                                sc -= l2_homophony_pen
                            for r, is_mate, p_intra in g2_meta:
                                if is_mate:
                                    pt = p_intra + p_hist2[r]
                                    sc += _log(pt if pt > min_prob else min_prob) + pj2[r]
                                else:
                                    sc += l_first2[r] + pj2[r]

                    if g3:
                        if still3:
                            for sp, _eq in still3:
                                if sp not in p3_pts:
                                    sc -= overlap_pen_w
                                    break
                        held_plus_two = (
                            (bool(still1) and bool(g2) and chord_has_2_durs)
                            or (bool(still2) and bool(g1) and chord_has_2_durs)
                        )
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

                    if a1 and a2:
                        if g1 and not g2 and p1_mean < ema2 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15
                        elif g2 and not g1 and p2_mean > ema1 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15
                    if a3:
                        if g1 and not g3 and p1_mean < ema3 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15
                        if g2 and not g3 and p2_mean < ema3 - 2.0 - _VOICE_TIE_EPS:
                            sc -= 0.15
                        if g3 and not g2 and a2 and p3_mean > ema2 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15
                        if g3 and not g1 and a1 and p3_mean > ema1 + 2.0 + _VOICE_TIE_EPS:
                            sc -= 0.15

                    next_cands.append((sc, st_idx, ci, still1, still2, still3))

            next_cands.sort(key=lambda x: x[0], reverse=True)
            thr_sc = next_cands[0][0] - beam_margin
            new_beam = []
            seen_sigs = set()

            for sc, st_idx, ci, still1, still2, still3 in next_cands:
                if sc < thr_sc:
                    break
                (
                    _sc0,
                    a1, lg1, rec1, _act1, end1, lon1, ema1,
                    a2, lg2, rec2, _act2, end2, lon2, ema2,
                    a3, lg3, rec3, _act3, end3, lon3, ema3,
                    hptr,
                ) = beam[st_idx]
                g1, g2, g3, _m1, _m2, _m3, _ib, p1_mean, p2_mean, p3_mean, p1_pts, p2_pts, p3_pts = cand_info[ci]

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

                if g3:
                    g3_gi = tuple(group[r] for r in g3)
                    na3 = True
                    nlg3 = g3_gi
                    nrec3 = (rec3 + g3_gi)[-8:]
                    new_a3 = tuple((g_pitches[r], g_ends[r]) for r in g3)
                    nact3 = (tuple(x for x in still3 if x[0] not in p3_pts) + new_a3) if still3 else new_a3
                    nend3 = max(x[1] for x in nact3)
                    nlon3 = t_on
                    nema3 = p3_mean if not a3 else (0.65 * ema3 + 0.35 * p3_mean)
                else:
                    g3_gi = ()
                    na3, nlg3, nrec3, nact3, nend3, nlon3, nema3 = a3, lg3, rec3, still3, end3, lon3, ema3

                lg1_s = nlg1 if (nlg1 and nlg1[-1] >= gi_lb) else ()
                lg2_s = nlg2 if (nlg2 and nlg2[-1] >= gi_lb) else ()
                lg3_s = nlg3 if (nlg3 and nlg3[-1] >= gi_lb) else ()
                sig = (
                    na1, na2, na3, lg1_s, lg2_s, lg3_s,
                    int(nend1 * 8.0) if nact1 else -1,
                    int(nend2 * 8.0) if nact2 else -1,
                    int(nend3 * 8.0) if nact3 else -1,
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                new_beam.append((
                    sc,
                    na1, nlg1, nrec1, nact1, nend1, nlon1, nema1,
                    na2, nlg2, nrec2, nact2, nend2, nlon2, nema2,
                    na3, nlg3, nrec3, nact3, nend3, nlon3, nema3,
                    (hptr, g1_gi, g2_gi, g3_gi),
                ))
                if len(new_beam) >= bw:
                    break
            beam = new_beam

        # Backtrack optimal voice path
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


def decode_durations_and_voices_coupled(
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
    top_k: int = 3,
    reg_weight: float = 0.60,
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
    """Coupled Voice-Duration Pedal Decoding: top-K durations -> 3-lane voice beam -> lane-aware duration refinement.

    Mutates `qnotes` in-place with assigned `voice` (`{1, 2, 3}`), refined `duration_quarter`,
    `duration_beat`, and `is_grace`, and returns `(dur_quarters, is_grace_out, dur_classes)`.
    """
    n = len(notes)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.int32),
        )

    # Stage 1: Compute base neural + same-pitch-capped top-K duration candidates (no premature staff truncation!)
    cand_info = compute_duration_candidates(
        notes,
        grid,
        onset_beats,
        duration_logits,
        duration_log_q,
        is_grace,
        pedals=pedals,
        offset_semantics=offset_semantics,
        reg_weight=reg_weight,
        reg_sigma=reg_sigma,
        top_k=top_k,
    )
    init_durs = cand_info["top_k_durs"][:, 0]
    is_grace_out = cand_info["is_grace_out"]

    _, _, qpbs_raw, _ = grid.beats_to_bars_and_beats(onset_beats)
    qpbs = np.maximum(0.0625, qpbs_raw)
    qpbs_list = qpbs.tolist()
    init_durs_list = init_durs.tolist()
    is_grace_out_list = is_grace_out.tolist()
    for i in range(n):
        d_q = init_durs_list[i]
        qnotes[i].duration_quarter = d_q
        qnotes[i].duration_beat = d_q / qpbs_list[i]
        qnotes[i].is_grace = bool(is_grace_out_list[i])

    voice_tables = (
        _prepare_voice_edge_tables(
            n,
            [int(qn.staff) for qn in qnotes],
            acc_v_spec,
            voice_lookback_logp,
            voice_logits,
            full_window_pointer,
        )
        if int(max_voices_per_staff) > 1
        else None
    )

    # Stage 2: 3-lane per-staff voice beam (scoring voice continuity + lane non-overlap)
    assign_voices_structured(
        qnotes,
        acc_v_spec=acc_v_spec,
        voice_lookback_logp=voice_lookback_logp,
        voice_logits=voice_logits,
        full_window_pointer=full_window_pointer,
        beam_width=beam_width,
        max_voices_per_staff=max_voices_per_staff,
        open_voice3_penalty=open_voice3_penalty,
        l3_homophony_pen=l3_homophony_pen,
        _precomputed_voice_tables=voice_tables,
    )
    voice_ids = np.array([int(qn.voice) for qn in qnotes], dtype=np.int64)

    # Stage 3: Re-score durations against each note's assigned `(staff, voice)` lane next onset & barline
    dur_quarters, is_grace_final, dur_classes = refine_durations_by_voice_lane(
        cand_info,
        staff_ids,
        voice_ids,
        lane_next_onset_bonus=lane_next_onset_bonus,
        pedal_lane_next_onset_bonus=pedal_lane_next_onset_bonus,
        bar_fill_bonus=bar_fill_bonus,
        lane_overlap_pen=lane_overlap_pen,
        chord_dur_pool_w=chord_dur_pool_w,
        max_lane_match_q=max_lane_match_q,
        restrict_to_top_k=restrict_to_top_k,
        pedal_only_lane=pedal_only_lane,
    )

    dur_q_list = dur_quarters.tolist()
    is_grace_fin_list = is_grace_final.tolist()
    for i in range(n):
        d_q = dur_q_list[i]
        qnotes[i].duration_quarter = d_q
        qnotes[i].duration_beat = d_q / qpbs_list[i]
        qnotes[i].is_grace = bool(is_grace_fin_list[i])

    if second_voice_pass:
        assign_voices_structured(
            qnotes,
            acc_v_spec=acc_v_spec,
            voice_lookback_logp=voice_lookback_logp,
            voice_logits=voice_logits,
            full_window_pointer=full_window_pointer,
            beam_width=beam_width,
            max_voices_per_staff=max_voices_per_staff,
            open_voice3_penalty=open_voice3_penalty,
            l3_homophony_pen=l3_homophony_pen,
            _precomputed_voice_tables=voice_tables,
        )
        new_voice_ids = np.array([int(qn.voice) for qn in qnotes], dtype=np.int64)
        if not np.array_equal(new_voice_ids, voice_ids):
            dur_quarters, is_grace_final, dur_classes = refine_durations_by_voice_lane(
                cand_info,
                staff_ids,
                new_voice_ids,
                lane_next_onset_bonus=lane_next_onset_bonus,
                pedal_lane_next_onset_bonus=pedal_lane_next_onset_bonus,
                bar_fill_bonus=bar_fill_bonus,
                lane_overlap_pen=lane_overlap_pen,
                chord_dur_pool_w=chord_dur_pool_w,
                max_lane_match_q=max_lane_match_q,
                restrict_to_top_k=restrict_to_top_k,
                pedal_only_lane=pedal_only_lane,
            )
            dur_q_list = dur_quarters.tolist()
            is_grace_fin_list = is_grace_final.tolist()
            for i in range(n):
                d_q = dur_q_list[i]
                qnotes[i].duration_quarter = d_q
                qnotes[i].duration_beat = d_q / qpbs_list[i]
                qnotes[i].is_grace = bool(is_grace_fin_list[i])

    return dur_quarters, is_grace_final, dur_classes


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

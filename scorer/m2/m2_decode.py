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

import bisect as _bisect
import math
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..pitch import spell_pitches_ps13
from ..types import NoteEvent, PedalInterval, QuantizedNote
from .beatgrid_v2 import BeatGridV2
from .features import encode_note_window_features
from .model2_nnx import NoteRefinerPass1NNX, TwoPassNoteRefinerNNX
from .pedal_utils import compute_effective_sounding_offsets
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
_DUR_24_TUPLE: Tuple[float, ...] = tuple(float(x) for x in DURATION_QUARTERS_VOCAB[: NUM_DURATION_CLASSES - 1])


def _softmax_masked_rows(scores: np.ndarray, grace_mask: np.ndarray) -> np.ndarray:
    """Compute bounded row-wise softmax over finite (`> -1e8`) entries; zero on grace/empty rows."""
    n_rows, n_cols = scores.shape
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0:
        return out
    valid = (~np.asarray(grace_mask, dtype=bool))[:, None] & (scores > -1e8)
    any_valid = np.any(valid, axis=1)
    if not np.any(any_valid):
        return out
    sub = scores[any_valid]
    sub_val = valid[any_valid]
    masked = np.where(sub_val, sub, -1e9)
    rmax = np.max(masked, axis=1, keepdims=True)
    ex = np.where(sub_val, np.exp(np.clip(sub - rmax, -60.0, 0.0)), 0.0)
    rsum = np.sum(ex, axis=1, keepdims=True)
    out[any_valid] = ex / np.maximum(1e-12, rsum)
    return out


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
    reg_weight: float = 0.0,
    reg_sigma: float = 0.35,
    top_k: int = 4,
) -> Dict[str, np.ndarray]:
    """Compute base neural + same-pitch-capped duration scores, posteriors & top-K candidates per note.

    Returns a dict with:
      - `base_scores`: `(N, 24)` float64 scores over non-grace duration classes
      - `raw_dur_probs`: `(N, 24)` float64 unconstrained neural 24-class softmax
      - `dur_probs`: `(N, 24)` float64 base-score 24-class softmax (zero for grace notes)
      - `top_k_classes`: `(N, K)` int32 top-K class indices (best first)
      - `top_k_durs`: `(N, K)` float64 top-K durations in quarters
      - `top_k_scores`: `(N, K)` float64 top-K scores
      - `is_grace_out`: `(N,)` bool
      - `eff_sound_dur_sec`: `(N,)` float64 pedal-aware effective sounding duration in seconds
      - `eff_sound_dur_q`: `(N,)` float64 pedal-aware effective sounding duration in quarters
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
            "raw_dur_probs": np.empty((0, n_valid_dur), dtype=np.float64),
            "dur_probs": np.empty((0, n_valid_dur), dtype=np.float64),
            "top_k_classes": np.empty((0, k_use), dtype=np.int32),
            "top_k_durs": np.empty((0, k_use), dtype=np.float64),
            "top_k_scores": np.empty((0, k_use), dtype=np.float64),
            "is_grace_out": np.empty((0,), dtype=bool),
            "eff_sound_dur_sec": np.empty((0,), dtype=np.float64),
            "eff_sound_dur_q": np.empty((0,), dtype=np.float64),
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

    # Same-pitch next onset in quarters (never extend past own re-strike in notation)
    same_pitch_gap_q = np.full(n, 16.0, dtype=np.float64)
    time_order = np.argsort(ob_key, kind="stable")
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

    eff_off_sec, under_pedal, _ = compute_effective_sounding_offsets(
        notes,
        pedals,
        offset_semantics=offset_semantics,
        onset_order_keys=ob_key,
        return_details=True,
    )
    eff_sound_dur_sec = np.maximum(sound_dur_sec, eff_off_sec - on_sec)
    eff_sound_dur_q = np.maximum(
        1.0 / 64.0,
        grid.beats_to_quarters(grid.secs_to_beats(eff_off_sec))
        - grid.beats_to_quarters(grid.secs_to_beats(on_sec)),
    )

    # Remaining quarters to current barline (using actual first downbeat for pickup measure 0)
    bar_rem_q = grid.beats_to_bar_rem_q(onset_beats)

    is_grace_out = np.asarray(is_grace, dtype=bool).copy()
    inv_2sig2 = 0.5 / max(1e-4, reg_sigma * reg_sigma)
    dlog_arr = np.asarray(duration_log_q, dtype=np.float64)
    grace_mask = is_grace_out | (
        (np.argmax(log_p, axis=1) == (NUM_DURATION_CLASSES - 1)) & (np.exp(log_p[:, -1]) > 0.60)
    )
    is_grace_out[grace_mask] = True

    raw_dur_probs = _softmax_masked_rows(log_p[:, :n_valid_dur].astype(np.float64, copy=False), np.zeros(n, dtype=bool))
    base_scores = log_p[:, :n_valid_dur].astype(np.float64, copy=True)
    if float(reg_weight) != 0.0:
        reg_diff = DURATION_LOG2_ARR[None, :] - dlog_arr[:, None]
        base_scores -= (float(reg_weight) * inv_2sig2) * (reg_diff * reg_diff)

    sp_mask = (same_pitch_gap_q < 15.0)[:, None]
    sp_cap = same_pitch_gap_q[:, None]
    over = sp_mask & (dur_vocab[None, :] > (sp_cap * 1.05 + 1e-3))
    apply_over = over & (~np.all(over, axis=1, keepdims=True))
    if np.any(apply_over):
        base_scores = np.where(apply_over, base_scores - (4.0 + 2.0 * (dur_vocab[None, :] - sp_cap)), base_scores)

    dur_probs = _softmax_masked_rows(base_scores, grace_mask)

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
        "raw_dur_probs": raw_dur_probs,
        "dur_probs": dur_probs,
        "top_k_classes": top_k_classes,
        "top_k_durs": top_k_durs,
        "top_k_scores": top_k_scores,
        "is_grace_out": is_grace_out,
        "eff_sound_dur_sec": eff_sound_dur_sec,
        "eff_sound_dur_q": eff_sound_dur_q,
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
        if splits.size == 0:
            continue
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [s_ord.size]))
        g_counts = (ends - starts).astype(np.float64)
        q_means = np.add.reduceat(onset_q[s_ord], starts) / g_counts
        s_mins = np.minimum.reduceat(on_sec[s_ord], starts)
        n_cur = int(starts[-1])
        cur_gi = s_ord[:n_cur]
        cur_g_ids = np.repeat(np.arange(starts.size - 1, dtype=np.int64), ends[:-1] - starts[:-1])
        nxt_g_ids = cur_g_ids + 1
        next_q[cur_gi] = np.maximum(0.0625, q_means[nxt_g_ids] - onset_q[cur_gi])
        next_sec[cur_gi] = np.maximum(0.02, s_mins[nxt_g_ids] - on_sec[cur_gi])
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
    return_scores: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Re-score duration candidates against the assigned `(staff, voice)` lane's next onset & barline.

    Preserves barline fill and same-voice chord consistency without truncating held multi-voice notes
    against attacks in a different voice lane on the same staff, using neural survival continuation
    probabilities to attenuate bonuses/penalties on genuine held & cross-barline notes.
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
        empty_out = (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.int32),
        )
        if return_scores:
            return (*empty_out, np.empty((0, n_valid_dur), dtype=np.float64))
        return empty_out

    dur_probs = cand_info.get("dur_probs")
    if dur_probs is None:
        dur_probs = _softmax_masked_rows(base_scores, is_grace_out)
    else:
        dur_probs = np.asarray(dur_probs, dtype=np.float64)

    eff_sound_dur_q = cand_info.get("eff_sound_dur_q")
    if eff_sound_dur_q is not None:
        eff_sound_dur_q = np.asarray(eff_sound_dur_q, dtype=np.float64)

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
    p_hold_lane = np.sum(dur_probs * (dur_vocab[None, :] > (use_q_col + 0.05)), axis=1)

    eff_lnb_raw = (
        np.where(under_pedal, float(pedal_lane_next_onset_bonus), float(lane_next_onset_bonus))
        if pedal_lane_next_onset_bonus is not None
        else np.full(n, float(lane_next_onset_bonus), dtype=np.float64)
    )
    eff_lnb = eff_lnb_raw * np.clip(1.0 - 0.85 * p_hold_lane, 0.0, 1.0)
    cond_nl = active_rows & (eff_lnb != 0.0) & (use_q <= float(max_lane_match_q)) & not_staccato
    if np.any(cond_nl):
        tol_nl = np.maximum(0.02, 0.03 * use_q_col)
        match_nl = cand_mask & cond_nl[:, None] & (np.abs(dur_vocab[None, :] - use_q_col) <= tol_nl)
        adj_scores = np.where(match_nl, adj_scores + eff_lnb[:, None], adj_scores)

    if float(bar_fill_bonus) != 0.0:
        bar_col = bar_rem_q[:, None]
        p_cross_bar = np.sum(dur_probs * (dur_vocab[None, :] > (bar_col + 0.05)), axis=1)
        p_reach_bar = np.sum(dur_probs * (dur_vocab[None, :] >= (bar_col - 0.05)), axis=1)
        reach_gate = p_reach_bar >= 0.15
        if eff_sound_dur_q is not None:
            reach_gate = reach_gate | (eff_sound_dur_q >= (0.75 * bar_rem_q))
        eff_bar_bonus = float(bar_fill_bonus) * np.clip(1.0 - p_cross_bar, 0.0, 1.0)
        cond_bar = (
            active_rows
            & (bar_rem_q >= 0.24)
            & (bar_rem_q <= 8.05)
            & (use_q >= (bar_rem_q - 0.02))
            & not_staccato
            & reach_gate
        )
        if np.any(cond_bar):
            tol_bar = np.maximum(0.02, 0.03 * bar_col)
            match_bar = cand_mask & cond_bar[:, None] & (np.abs(dur_vocab[None, :] - bar_col) <= tol_bar)
            adj_scores = np.where(match_bar, adj_scores + eff_bar_bonus[:, None], adj_scores)

    if float(lane_overlap_pen) > 0.0:
        cond_ov_row = active_rows & (use_q < 15.0)
        if np.any(cond_ov_row):
            over = cand_mask & cond_ov_row[:, None] & (dur_vocab[None, :] > (use_q_col + 0.05))
            apply_ov = over & np.any(cand_mask & (~over), axis=1, keepdims=True)
            eff_ov_pen = float(lane_overlap_pen) * np.clip(1.0 - 0.75 * p_hold_lane, 0.0, 1.0)
            adj_scores = np.where(apply_ov, adj_scores - eff_ov_pen[:, None], adj_scores)

    # Optional gentle chord-mate duration pooling within identical (staff, voice, onset_key) chords
    if chord_dur_pool_w > 0.0:
        by_chord: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i in range(n):
            if not is_grace_out[i]:
                by_chord[(int(lane_keys[i]), int(ob_key[i]))].append(i)
        for idxs in by_chord.values():
            if len(idxs) > 1:
                chord_mean = np.mean(base_scores[idxs], axis=0)
                for ni in idxs:
                    valid_c = adj_scores[ni] > -1e8
                    adj_scores[ni, valid_c] += chord_dur_pool_w * chord_mean[valid_c]

    best_c = np.argmax(adj_scores, axis=1).astype(np.int32)
    dur_classes = np.where(is_grace_out, np.int32(NUM_DURATION_CLASSES - 1), best_c)
    dur_quarters = np.where(is_grace_out, 0.125, dur_vocab[best_c])
    if return_scores:
        return dur_quarters, is_grace_out.copy(), dur_classes, adj_scores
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
    reg_weight: float = 0.0,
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
        top_k=4,
    )
    v_use = np.asarray(voice_ids, dtype=np.int64) if voice_ids is not None else np.ones(n, dtype=np.int64)
    res = refine_durations_by_voice_lane(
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
        return_scores=False,
    )
    return res  # type: ignore[return-value]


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


_CHORD_PARTITIONS_CACHE_MAXSIZE: int = 4096
_CHORD_PARTITIONS_CACHE: "OrderedDict[Tuple[int, bool], Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]]" = OrderedDict()


def _get_static_chord_partitions(
    k_len: int,
    use_lane3: bool,
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    key = (int(k_len), bool(use_lane3))
    cached = _CHORD_PARTITIONS_CACHE.get(key)
    if cached is not None:
        _CHORD_PARTITIONS_CACHE.move_to_end(key)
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
    if len(_CHORD_PARTITIONS_CACHE) > _CHORD_PARTITIONS_CACHE_MAXSIZE:
        _CHORD_PARTITIONS_CACHE.popitem(last=False)
    return res


_CHORD_META_CACHE: "OrderedDict[Tuple[int, bool], Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, int, int], ...]]]" = OrderedDict()


def _build_partition_meta(
    cands_seq: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, int, int], ...]]:
    """Index unique non-empty subsets `(g1, g2, g3)` across candidate partitions for O(U) lane scoring."""
    uniq_list: List[Tuple[int, ...]] = [()]
    uniq_map: Dict[Tuple[int, ...], int] = {(): 0}
    parts_idx: List[Tuple[int, int, int]] = []
    used1_s: Set[int] = set()
    used2_s: Set[int] = set()
    used3_s: Set[int] = set()
    for g1, g2, g3 in cands_seq:
        u1 = uniq_map.get(g1)
        if u1 is None:
            u1 = len(uniq_list)
            uniq_map[g1] = u1
            uniq_list.append(g1)
        u2 = uniq_map.get(g2)
        if u2 is None:
            u2 = len(uniq_list)
            uniq_map[g2] = u2
            uniq_list.append(g2)
        u3 = uniq_map.get(g3)
        if u3 is None:
            u3 = len(uniq_list)
            uniq_map[g3] = u3
            uniq_list.append(g3)
        if u1:
            used1_s.add(u1)
        if u2:
            used2_s.add(u2)
        if u3:
            used3_s.add(u3)
        parts_idx.append((u1, u2, u3))
    return (
        tuple(uniq_list),
        (tuple(sorted(used1_s)), tuple(sorted(used2_s)), tuple(sorted(used3_s))),
        tuple(parts_idx),
    )


def _get_static_chord_partition_meta(
    k_len: int,
    use_lane3: bool,
) -> Tuple[
    Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[int, int, int], ...],
]:
    cands_seq = _get_static_chord_partitions(k_len, use_lane3)
    key = (int(k_len), bool(use_lane3))
    meta = _CHORD_META_CACHE.get(key)
    if meta is not None:
        _CHORD_META_CACHE.move_to_end(key)
    else:
        meta = _build_partition_meta(cands_seq)
        _CHORD_META_CACHE[key] = meta
        if len(_CHORD_META_CACHE) > _CHORD_PARTITIONS_CACHE_MAXSIZE:
            _CHORD_META_CACHE.popitem(last=False)
    return cands_seq, meta[0], meta[1], meta[2]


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
        # tables use a C-contiguous float32 2D memoryview (~15 MB @ 7500x511).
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


def _prune_active_notes(act: Tuple[Tuple[int, int, float], ...], thr: float) -> Tuple[Tuple[int, int, float], ...]:
    n_act = len(act)
    if n_act == 1:
        return act if act[0][2] > thr else ()
    if n_act == 2:
        a0, a1 = act[0], act[1]
        k0 = a0[2] > thr
        k1 = a1[2] > thr
        if k0 and k1:
            return act
        if k0:
            return (a0,)
        if k1:
            return (a1,)
        return ()
    res = [x for x in act if x[2] > thr]
    return tuple(res) if res else ()


def _update_active_single(
    still: Tuple[Tuple[int, int, float], ...],
    gi: int,
    gp: int,
    ge: float,
) -> Tuple[Tuple[Tuple[int, int, float], ...], float]:
    if not still:
        return ((gi, gp, ge),), ge
    if len(still) == 1:
        s0 = still[0]
        if s0[1] == gp:
            return ((gi, gp, ge),), ge
        e0 = s0[2]
        return (s0, (gi, gp, ge)), (ge if ge > e0 else e0)
    res = [x for x in still if x[1] != gp]
    res.append((gi, gp, ge))
    max_e = res[0][2]
    for _gi, _p, eq in res[1:]:
        if eq > max_e:
            max_e = eq
    return tuple(res), max_e


def _update_active_multi(
    still: Tuple[Tuple[int, int, float], ...],
    p_pts: Tuple[int, ...],
    new_a: Tuple[Tuple[int, int, float], ...],
    new_max_end: float,
) -> Tuple[Tuple[Tuple[int, int, float], ...], float]:
    if not still:
        return new_a, new_max_end
    if len(still) == 1:
        s0 = still[0]
        if s0[1] in p_pts:
            return new_a, new_max_end
        e0 = s0[2]
        return (s0,) + new_a, (new_max_end if new_max_end > e0 else e0)
    kept = [x for x in still if x[1] not in p_pts]
    if not kept:
        return new_a, new_max_end
    max_e = new_max_end
    for _gi, _p, eq in kept:
        if eq > max_e:
            max_e = eq
    return tuple(kept) + new_a, max_e


def _act_sig(act: Tuple[Tuple[int, int, float], ...]) -> Tuple[int, ...]:
    n_act = len(act)
    if n_act == 0:
        return ()
    if n_act == 1:
        return (act[0][0],)
    if n_act == 2:
        a0, a1 = act[0][0], act[1][0]
        return (a0, a1) if a0 <= a1 else (a1, a0)
    return tuple(sorted(x[0] for x in act))


def _idle_info(a_k: bool, t_cur: float, rel_k: float) -> Tuple[float, bool, bool]:
    if not a_k:
        return 1.0, False, False
    gap_k = t_cur - rel_k
    if gap_k > 8.0:
        return 0.0, True, True
    if gap_k > 4.0:
        return 0.5, True, False
    return 1.0, False, False


def _idle_bkt(na_k: bool, t_cur: float, nrel_k: float, nact_k: Tuple[Any, ...]) -> int:
    if not na_k or nact_k or (t_cur - nrel_k) <= 4.0:
        return 0
    if (t_cur - nrel_k) > 8.0:
        return 2
    return 1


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
    dur_probs: Optional[np.ndarray] = None,
    _precomputed_voice_tables: Optional[
        Tuple[Optional[List[List[float]]], Optional[Any], int, List[float], List[float], List[float]]
    ] = None,
    _active_staves: Tuple[int, ...] = (1, 2),
) -> None:
    """Assign up to 3 voice lanes per staff (`{1, 2, 3}`) via fast per-staff beam search.

    Key properties:
      - Posterior-survival active-note tracking per lane (`active_notes = [(idx, pitch, max_end_q), ...]`,
        pruned as `max_end_q <= onset_q + 0.05`) using exact 24-class survival `S_i(Delta)` when
        `dur_probs` is supplied, plus pure musical-time soft (`4q`) and dormant (`8q`) inactivity
        decay without resetting lane opening history.
      - Supports both legacy 34-class (`voice_lookback=32`) and full-window 514-class
        (`full_window_voice_pointer=True`) voice affinity logits (either pre-stitched via
        `voice_lookback_logp` + `acc_v_spec`, or passed directly via `voice_logits`).
      - Per-staff beam search supporting up to `max_voices_per_staff` (`{1, 2, 3}`)
        lanes with tunable `open_voice3_penalty` so 3-voice fugues separate cleanly without
        fragmenting homophonic arpeggios.
    """
    n = len(qnotes)
    if n == 0 or not _active_staves:
        return

    max_v = int(max_voices_per_staff)
    if max_v < 1:
        raise ValueError(f"max_voices_per_staff must be >= 1, got {max_voices_per_staff}")
    if max_v == 1:
        if len(_active_staves) == 2 and 1 in _active_staves and 2 in _active_staves:
            for qn in qnotes:
                qn.voice = 1
        else:
            active_set = set(_active_staves)
            for qn in qnotes:
                if int(qn.staff) in active_set:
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

    surv_list: Optional[List[Optional[List[float]]]] = None
    max_end_qs = list(end_qs)
    rel_end_qs = list(end_qs)
    if dur_probs is not None:
        dp_arr = np.asarray(dur_probs, dtype=np.float64)
        n_vdur = NUM_DURATION_CLASSES - 1
        if dp_arr.shape[0] == n and dp_arr.shape[1] >= n_vdur:
            dp24 = np.maximum(0.0, dp_arr[:, :n_vdur])
            row_sums_l = np.sum(dp24, axis=1).tolist()
            surv_2d = np.cumsum(dp24[:, ::-1], axis=1)[:, ::-1]
            gt05_mask = surv_2d > 0.05
            gt05_has_l = np.any(gt05_mask, axis=1).tolist()
            gt05_last_l = ((n_vdur - 1) - np.argmax(gt05_mask[:, ::-1], axis=1)).tolist()
            ge50_mask = surv_2d >= 0.50
            ge50_has_l = np.any(ge50_mask, axis=1).tolist()
            ge50_last_l = ((n_vdur - 1) - np.argmax(ge50_mask[:, ::-1], axis=1)).tolist()
            surv_rows_all = surv_2d.tolist()
            surv_list = [None] * n
            dur24_t = _DUR_24_TUPLE
            for i in range(n):
                if bool(qnotes[i].is_grace) or row_sums_l[i] <= 1e-6:
                    max_end_qs[i] = on_qs[i]
                    rel_end_qs[i] = on_qs[i]
                    continue
                surv_list[i] = surv_rows_all[i]
                on_i = on_qs[i]
                max_end_qs[i] = (on_i + dur24_t[gt05_last_l[i]]) if gt05_has_l[i] else on_i
                rel_end_qs[i] = (on_i + dur24_t[ge50_last_l[i]]) if ge50_has_l[i] else on_i

    def _surv_at(ni: int, t_on_cur: float) -> float:
        if surv_list is None:
            return 1.0 if end_qs[ni] > (t_on_cur + 0.05) else 0.0
        s_row = surv_list[ni]
        if s_row is None:
            return 0.0
        k_idx = _bisect.bisect_right(_DUR_24_TUPLE, (t_on_cur - on_qs[ni]) + 0.05)
        return s_row[k_idx] if k_idx < 24 else 0.0

    if _precomputed_voice_tables is not None:
        vp_rows, vp_mv_raw, lb, nv_lps, cm_lps, cm_probs = _precomputed_voice_tables
    else:
        vp_rows, vp_mv_raw, lb, nv_lps, cm_lps, cm_probs = _prepare_voice_edge_tables(
            n, staves, acc_v_spec, voice_lookback_logp, voice_logits, full_window_pointer
        )

    nv_qtr = [0.25 * (v if v > -6.0 else -6.0) for v in nv_lps]
    nv_miss_terms = [0.15 * (v if v > -4.0 else -4.0) for v in nv_lps]
    cm_margin_contribs = [
        cm_margin_w * ((6.0 if m > 6.0 else (-2.0 if m < -2.0 else m)) - cm_margin_center)
        for m in (cm_lps[i] - nv_lps[i] for i in range(n))
    ]

    from operator import itemgetter as _itemgetter
    _item0 = _itemgetter(0)

    ep_cache: Dict[Tuple[int, int], float] = {}
    ew_get = edge_w.get if edge_w is not None else (lambda _k: None)
    es_map = edge_sum if edge_sum is not None else {}
    if vp_rows is not None:
        vp_fast: Optional[Any] = vp_rows
    elif vp_mv_raw is not None:
        if isinstance(vp_mv_raw, list):
            vp_fast = vp_mv_raw
        else:
            _vp_arr = np.asarray(vp_mv_raw)
            vp_fast = [memoryview(_vp_arr[i]) for i in range(n)]
    else:
        vp_fast = None

    def _edge_prob(gi: int, gj: int) -> float:
        d = gi - gj
        if vp_fast is not None:
            if 0 < d <= lb:
                return vp_fast[gi][d - 1]
            if 0 < -d <= lb:
                return vp_fast[gj][-d - 1]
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

    def _eval_lg_hit(gi: int, lg: Tuple[int, ...]) -> Optional[Tuple[float, float]]:
        if not lg:
            return None
        s_p = 0.0
        found = False
        if vp_fast is not None:
            vp_gi = vp_fast[gi]
            if len(lg) == 1:
                lj = lg[0]
                d = gi - lj
                v = vp_gi[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                if v >= 0.0:
                    return v, _log(v if v > min_prob else min_prob)
                return None
            for lj in lg:
                d = gi - lj
                v = vp_gi[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                if v >= 0.0:
                    s_p += v
                    found = True
        else:
            for lj in lg:
                v = _edge_prob(gi, lj)
                if v >= 0.0:
                    s_p += v
                    found = True
        if found:
            return s_p, _log(s_p if s_p > min_prob else min_prob)
        return None

    def _eval_rec_or_miss(gi: int, rec: Tuple[int, ...], far_bias: float, miss_base: float) -> Tuple[float, float]:
        s_p = 0.0
        found = False
        if vp_fast is not None:
            vp_gi = vp_fast[gi]
            for lj in rec:
                d = gi - lj
                v = vp_gi[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                if v >= 0.0:
                    s_p += 0.7 * v
                    found = True
        else:
            for lj in rec:
                v = _edge_prob(gi, lj)
                if v >= 0.0:
                    s_p += 0.7 * v
                    found = True
        if found:
            return s_p, _log(s_p if s_p > min_prob else min_prob)
        return 0.0, far_bias + miss_base

    lane_hist_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...], float], Tuple[List[float], List[float]]] = {}
    lg_vec_cache: Dict[Tuple[int, ...], Tuple[List[float], List[float], Tuple[int, ...]]] = {}
    rec_hit_cache: Dict[Tuple[Tuple[int, ...], int], Optional[Tuple[float, float]]] = {}
    cur_group: Tuple[int, ...] = ()
    cur_miss_bases: List[float] = []
    cur_k_len: int = 0

    def _get_chord_lane_hist(
        lg: Tuple[int, ...],
        rec: Tuple[int, ...],
        fallback_sc: float,
    ) -> Tuple[List[float], List[float]]:
        lh_key = (lg, rec, fallback_sc)
        cached_lh = lane_hist_cache.get(lh_key)
        if cached_lh is not None:
            return cached_lh

        lg_cached = lg_vec_cache.get(lg)
        if lg_cached is None:
            p_lg = [0.0] * cur_k_len
            lf_lg = [0.0] * cur_k_len
            miss_l: List[int] = []
            for r in range(cur_k_len):
                hit = _eval_lg_hit(cur_group[r], lg)
                if hit is not None:
                    p_lg[r], lf_lg[r] = hit
                else:
                    miss_l.append(r)
            miss_rs = tuple(miss_l)
            lg_cached = (p_lg, lf_lg, miss_rs)
            lg_vec_cache[lg] = lg_cached
        else:
            p_lg, lf_lg, miss_rs = lg_cached

        if not miss_rs:
            res = (p_lg, lf_lg)
            lane_hist_cache[lh_key] = res
            return res

        p_out = p_lg.copy()
        lf_out = lf_lg.copy()
        for r in miss_rs:
            rkey = (rec, r)
            rec_res = rec_hit_cache.get(rkey, False)  # type: ignore[arg-type]
            if rec_res is False:
                gi = cur_group[r]
                s_p = 0.0
                found = False
                if vp_fast is not None:
                    vp_gi = vp_fast[gi]
                    for lj in rec:
                        d = gi - lj
                        v = vp_gi[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                        if v >= 0.0:
                            s_p += 0.7 * v
                            found = True
                else:
                    for lj in rec:
                        v = _edge_prob(gi, lj)
                        if v >= 0.0:
                            s_p += 0.7 * v
                            found = True
                rec_res = (s_p, _log(s_p if s_p > min_prob else min_prob)) if found else None
                rec_hit_cache[rkey] = rec_res
            if rec_res is not None:
                p_out[r], lf_out[r] = rec_res  # type: ignore[misc]
            else:
                p_out[r] = 0.0
                lf_out[r] = fallback_sc + cur_miss_bases[r]
        res = (p_out, lf_out)
        lane_hist_cache[lh_key] = res
        return res

    for staff in _active_staves:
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
            t_grp = on_qs[raw_g[0]]
            cur_surv_cache: Dict[int, float] = {}

            def _surv_now(ni: int, _t: float = t_grp) -> float:
                sv = cur_surv_cache.get(ni)
                if sv is None:
                    sv = _surv_at(ni, _t)
                    cur_surv_cache[ni] = sv
                return sv

            # ---- FAST PATH: single note (k_len == 1) ----
            if k_len == 1:
                gi = raw_g[0]
                t_on = on_qs[gi]
                t_ov_thr = t_on + 0.05
                gp = pitches[gi]
                ge = max_end_qs[gi]
                nv_qtr_gi = nv_qtr[gi]
                nv_open2 = nv_qtr_gi - open_l2_pen
                nv_open3 = nv_qtr_gi - open_l3_pen
                miss_base_gi = nv_miss_terms[gi]
                vp_gi_row = vp_fast[gi] if vp_fast is not None else None

                next_cands_1: List[Tuple[float, int, int]] = []
                stills_by_st_1: List[Tuple[Any, Any, Any, Tuple[bool, bool, bool]]] = []
                best_sc_1 = -1e100
                thr_sc_1 = -1e100
                prev_lg1: Any = None
                prev_rec1: Any = None
                prev_lh1 = 0.0
                prev_lg2: Any = None
                prev_rec2: Any = None
                prev_lh2 = 0.0
                prev_lg3: Any = None
                prev_rec3: Any = None
                prev_lh3 = 0.0

                for st_idx, st in enumerate(beam):
                    (
                        sc0,
                        a1, lg1, rec1, act1, end1, rel1, ema1,
                        a2, lg2, rec2, act2, end2, rel2, ema2,
                        a3, lg3, rec3, act3, end3, rel3, ema3,
                        _hp,
                    ) = st

                    still1 = () if (not act1 or end1 <= t_ov_thr) else _prune_active_notes(act1, t_ov_thr)
                    still2 = () if (not act2 or end2 <= t_ov_thr) else _prune_active_notes(act2, t_ov_thr)
                    still3 = () if (not act3 or end3 <= t_ov_thr) else _prune_active_notes(act3, t_ov_thr)

                    ov1_s = 0.0
                    has_still1 = False
                    if still1:
                        for ni_a, sp_a, _eq_a in still1:
                            sv_a = _surv_now(ni_a)
                            if sv_a >= 0.45:
                                has_still1 = True
                            if sp_a != gp and sv_a > ov1_s:
                                ov1_s = sv_a
                    ov2_s = 0.0
                    has_still2 = False
                    if still2:
                        for ni_a, sp_a, _eq_a in still2:
                            sv_a = _surv_now(ni_a)
                            if sv_a >= 0.45:
                                has_still2 = True
                            if sp_a != gp and sv_a > ov2_s:
                                ov2_s = sv_a
                    ov3_s = 0.0
                    has_still3 = False
                    if still3:
                        for ni_a, sp_a, _eq_a in still3:
                            sv_a = _surv_now(ni_a)
                            if sv_a >= 0.45:
                                has_still3 = True
                            if sp_a != gp and sv_a > ov3_s:
                                ov3_s = sv_a

                    w1, _idle4_1, dorm1 = _idle_info(a1, t_on, rel1)
                    w2, idle4_2, dorm2 = _idle_info(a2, t_on, rel2)
                    w3, idle4_3, dorm3 = _idle_info(a3, t_on, rel3)
                    stills_by_st_1.append((still1, still2, still3, (dorm1, dorm2, dorm3)))

                    # Option 1: assign to lane 1
                    sc1 = sc0
                    if ov1_s > 0.0:
                        sc1 -= overlap_pen_w * ov1_s
                    if a1:
                        if vp_gi_row is not None and len(lg1) == 1:
                            lj = lg1[0]
                            d = gi - lj
                            v = vp_gi_row[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                            if v >= 0.0:
                                l_h1 = _log(v if v > min_prob else min_prob)
                            elif lg1 == prev_lg1 and rec1 == prev_rec1:
                                l_h1 = prev_lh1
                            else:
                                _, l_h1 = _eval_rec_or_miss(gi, rec1, -1.0, miss_base_gi)
                                prev_lg1, prev_rec1, prev_lh1 = lg1, rec1, l_h1
                        elif lg1 == prev_lg1 and rec1 == prev_rec1:
                            l_h1 = prev_lh1
                        else:
                            hit = _eval_lg_hit(gi, lg1)
                            l_h1 = hit[1] if hit is not None else _eval_rec_or_miss(gi, rec1, -1.0, miss_base_gi)[1]
                            prev_lg1, prev_rec1, prev_lh1 = lg1, rec1, l_h1
                        sc1 += l_h1
                        if w1 > 0.0:
                            dp1 = gp - ema1
                            if dp1 < 0.0:
                                dp1 = -dp1
                            sc1 -= w1 * pitch_jump_w * (dp1 if dp1 < 30.0 else 30.0)
                            if a2 and w2 > 0.0 and gp < ema2 - 2.0:
                                sc1 -= 0.15 * (w1 if w1 < w2 else w2)
                            if a3 and w3 > 0.0 and gp < ema3 - 2.0:
                                sc1 -= 0.15 * (w1 if w1 < w3 else w3)
                    if sc1 >= thr_sc_1:
                        if sc1 > best_sc_1:
                            best_sc_1 = sc1
                            thr_sc_1 = sc1 - beam_margin
                        next_cands_1.append((sc1, st_idx, 1))

                    # Option 2: assign to lane 2
                    if a1 or a2:
                        sc2 = sc0
                        if ov2_s > 0.0:
                            sc2 -= overlap_pen_w * ov2_s
                        if not a2:
                            sc2 += nv_open2
                        else:
                            if idle4_2:
                                sc2 -= l2_idle_pen
                            elif not (has_still1 or has_still2 or has_still3):
                                sc2 -= l2_homophony_pen
                            if vp_gi_row is not None and len(lg2) == 1:
                                lj = lg2[0]
                                d = gi - lj
                                v = vp_gi_row[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                                if v >= 0.0:
                                    l_h2 = _log(v if v > min_prob else min_prob)
                                elif lg2 == prev_lg2 and rec2 == prev_rec2:
                                    l_h2 = prev_lh2
                                else:
                                    _, l_h2 = _eval_rec_or_miss(gi, rec2, -1.2, miss_base_gi)
                                    prev_lg2, prev_rec2, prev_lh2 = lg2, rec2, l_h2
                            elif lg2 == prev_lg2 and rec2 == prev_rec2:
                                l_h2 = prev_lh2
                            else:
                                hit = _eval_lg_hit(gi, lg2)
                                l_h2 = hit[1] if hit is not None else _eval_rec_or_miss(gi, rec2, -1.2, miss_base_gi)[1]
                                prev_lg2, prev_rec2, prev_lh2 = lg2, rec2, l_h2
                            sc2 += l_h2
                            if w2 > 0.0:
                                dp2 = gp - ema2
                                if dp2 < 0.0:
                                    dp2 = -dp2
                                sc2 -= w2 * pitch_jump_w * (dp2 if dp2 < 30.0 else 30.0)
                                if a1 and w1 > 0.0 and gp > ema1 + 2.0:
                                    sc2 -= 0.15 * (w2 if w2 < w1 else w1)
                                if a3 and w3 > 0.0 and gp < ema3 - 2.0:
                                    sc2 -= 0.15 * (w2 if w2 < w3 else w3)
                        if sc2 >= thr_sc_1:
                            if sc2 > best_sc_1:
                                best_sc_1 = sc2
                                thr_sc_1 = sc2 - beam_margin
                            next_cands_1.append((sc2, st_idx, 2))

                    # Option 3: assign to lane 3
                    if use_lane3 and a1 and a2 and (a3 or (has_still1 and has_still2)):
                        sc3 = sc0
                        if ov3_s > 0.0:
                            sc3 -= overlap_pen_w * ov3_s
                        if not a3:
                            sc3 += nv_open3
                        else:
                            if idle4_3:
                                sc3 -= l3_idle_p if l3_idle_p > open_l3_pen else open_l3_pen
                            elif not (has_still1 and has_still2):
                                sc3 -= l3_homo_p
                            if vp_gi_row is not None and len(lg3) == 1:
                                lj = lg3[0]
                                d = gi - lj
                                v = vp_gi_row[d - 1] if 0 < d <= lb else (vp_fast[lj][-d - 1] if 0 < -d <= lb else -1.0)
                                if v >= 0.0:
                                    l_h3 = _log(v if v > min_prob else min_prob)
                                elif lg3 == prev_lg3 and rec3 == prev_rec3:
                                    l_h3 = prev_lh3
                                else:
                                    _, l_h3 = _eval_rec_or_miss(gi, rec3, -1.3, miss_base_gi)
                                    prev_lg3, prev_rec3, prev_lh3 = lg3, rec3, l_h3
                            elif lg3 == prev_lg3 and rec3 == prev_rec3:
                                l_h3 = prev_lh3
                            else:
                                hit = _eval_lg_hit(gi, lg3)
                                l_h3 = hit[1] if hit is not None else _eval_rec_or_miss(gi, rec3, -1.3, miss_base_gi)[1]
                                prev_lg3, prev_rec3, prev_lh3 = lg3, rec3, l_h3
                            sc3 += l_h3
                            if w3 > 0.0:
                                dp3 = gp - ema3
                                if dp3 < 0.0:
                                    dp3 = -dp3
                                sc3 -= w3 * pitch_jump_w * (dp3 if dp3 < 30.0 else 30.0)
                                if w2 > 0.0 and gp > ema2 + 2.0:
                                    sc3 -= 0.15 * (w3 if w3 < w2 else w2)
                                if w1 > 0.0 and gp > ema1 + 2.0:
                                    sc3 -= 0.15 * (w3 if w3 < w1 else w1)
                        if sc3 >= thr_sc_1:
                            if sc3 > best_sc_1:
                                best_sc_1 = sc3
                                thr_sc_1 = sc3 - beam_margin
                            next_cands_1.append((sc3, st_idx, 3))

                if len(next_cands_1) > 1:
                    next_cands_1.sort(key=_item0, reverse=True)
                thr_sc = next_cands_1[0][0] - beam_margin
                new_beam = []
                seen_sigs = set()
                gi_tup = (gi,)
                gi_lb = gi - lb

                for sc, st_idx, lane_pick in next_cands_1:
                    if sc < thr_sc:
                        break
                    (
                        _sc0,
                        a1, lg1, rec1, _act1, end1, rel1, ema1,
                        a2, lg2, rec2, _act2, end2, rel2, ema2,
                        a3, lg3, rec3, _act3, end3, rel3, ema3,
                        hptr,
                    ) = beam[st_idx]
                    still1, still2, still3, (dorm1, dorm2, dorm3) = stills_by_st_1[st_idx]
                    if lane_pick == 1:
                        nact1, nend1 = _update_active_single(still1, gi, gp, ge)
                        nrel1 = rel_end_qs[gi] if len(nact1) == 1 else max(rel_end_qs[x[0]] for x in nact1)
                        nema1 = float(gp) if (not a1 or dorm1) else (0.65 * ema1 + 0.35 * gp)
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            True, a2, a3, gi_tup, lg2_s, lg3_s,
                            _act_sig(nact1), _act_sig(still2), _act_sig(still3),
                            0,
                            _idle_bkt(a2, t_on, rel2, still2),
                            _idle_bkt(a3, t_on, rel3, still3),
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            True, gi_tup, (rec1 + gi_tup)[-8:], nact1, nend1, nrel1, nema1,
                            a2, lg2, rec2, still2, end2, rel2, ema2,
                            a3, lg3, rec3, still3, end3, rel3, ema3,
                            (hptr, gi_tup, (), ()),
                        ))
                    elif lane_pick == 2:
                        nact2, nend2 = _update_active_single(still2, gi, gp, ge)
                        nrel2 = rel_end_qs[gi] if len(nact2) == 1 else max(rel_end_qs[x[0]] for x in nact2)
                        nema2 = float(gp) if (not a2 or dorm2) else (0.65 * ema2 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg3_s = lg3 if (lg3 and lg3[-1] >= gi_lb) else ()
                        sig = (
                            a1, True, a3, lg1_s, gi_tup, lg3_s,
                            _act_sig(still1), _act_sig(nact2), _act_sig(still3),
                            _idle_bkt(a1, t_on, rel1, still1),
                            0,
                            _idle_bkt(a3, t_on, rel3, still3),
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            a1, lg1, rec1, still1, end1, rel1, ema1,
                            True, gi_tup, (rec2 + gi_tup)[-8:], nact2, nend2, nrel2, nema2,
                            a3, lg3, rec3, still3, end3, rel3, ema3,
                            (hptr, (), gi_tup, ()),
                        ))
                    else:
                        nact3, nend3 = _update_active_single(still3, gi, gp, ge)
                        nrel3 = rel_end_qs[gi] if len(nact3) == 1 else max(rel_end_qs[x[0]] for x in nact3)
                        nema3 = float(gp) if (not a3 or dorm3) else (0.65 * ema3 + 0.35 * gp)
                        lg1_s = lg1 if (lg1 and lg1[-1] >= gi_lb) else ()
                        lg2_s = lg2 if (lg2 and lg2[-1] >= gi_lb) else ()
                        sig = (
                            a1, a2, True, lg1_s, lg2_s, gi_tup,
                            _act_sig(still1), _act_sig(still2), _act_sig(nact3),
                            _idle_bkt(a1, t_on, rel1, still1),
                            _idle_bkt(a2, t_on, rel2, still2),
                            0,
                        )
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        new_beam.append((
                            sc,
                            a1, lg1, rec1, still1, end1, rel1, ema1,
                            a2, lg2, rec2, still2, end2, rel2, ema2,
                            True, gi_tup, (rec3 + gi_tup)[-8:], nact3, nend3, nrel3, nema3,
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
                order_by_gi = (0, 1) if group[0] < group[1] else (1, 0)
            else:
                group = tuple(sorted(raw_g, key=lambda idx: (-pitches[idx], idx)))
                order_by_gi = tuple(sorted(range(k_len), key=lambda r: group[r]))

            t_on = on_qs[group[0]]
            t_ov_thr = t_on + 0.05
            g_pitches = tuple(pitches[gi] for gi in group)
            gi_lb = max(group) - lb
            g_cm_contribs = [cm_margin_contribs[gi] for gi in group]
            g_cm_probs = [cm_probs[gi] for gi in group]
            l_first_unopened = [nv_qtr[gi] for gi in group]
            g_miss_bases = [nv_miss_terms[gi] for gi in group]

            intra_p = [[0.0] * k_len for _ in range(k_len)]
            for r in range(k_len):
                gir = group[r]
                for q in range(k_len):
                    giq = group[q]
                    if gir > giq:
                        v = _edge_prob(gir, giq)
                        if v >= 0.0:
                            intra_p[r][q] = v

            g_durs = [dur_qs[gi] for gi in group]
            g_ends = [max_end_qs[gi] for gi in group]
            max_gd = g_durs[0]
            min_gd = max_gd
            for dv in g_durs[1:]:
                if dv > max_gd:
                    max_gd = dv
                elif dv < min_gd:
                    min_gd = dv
            gd_ratio = max_gd / min_gd
            all_dur_pen = (-0.35 * _log(gd_ratio)) if gd_ratio >= 1.8 else 0.0

            if k_len >= 4 and gd_ratio >= 1.8:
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
                cands_seq = cands_l
                uniq_gxs, used_u, parts_idx = _build_partition_meta(cands_seq)
            else:
                cands_seq, uniq_gxs, used_u, parts_idx = _get_static_chord_partition_meta(k_len, use_lane3)

            used_u1, used_u2, used_u3 = used_u
            n_uniq = len(uniq_gxs)
            n_distinct_durs = len({round(d * 16.0) for d in g_durs})
            chord_has_2_durs = k_len >= 2 and n_distinct_durs >= 2
            chord_has_3_durs = k_len >= 3 and n_distinct_durs >= 3

            # Precompute per-unique-subset properties ONCE per chord
            u_data: List[Any] = [None] * n_uniq
            if k_len > 2:
                rank_in_gi = [0] * k_len
                for pos_rk, rr in enumerate(order_by_gi):
                    rank_in_gi[rr] = pos_rk
            else:
                rank_in_gi = []
            for ui in range(1, n_uniq):
                gx = uniq_gxs[ui]
                lx = len(gx)
                if lx == 1:
                    r0 = gx[0]
                    gx_ord = gx
                    mates = ()
                    unopen_terms: Tuple[float, ...] = ()
                    cm_contribs: Tuple[float, ...] = ()
                    unopen_open_terms = (l_first_unopened[r0],)
                    pts = (g_pitches[r0],)
                    p_mean = float(pts[0])
                    d_mean = g_durs[r0]
                    dur_intra_pen = 0.0
                    gx_gi = (group[r0],)
                    new_a = ((group[r0], pts[0], g_ends[r0]),)
                    new_a_max_end = g_ends[r0]
                    new_a_rel_end = rel_end_qs[group[r0]]
                else:
                    if lx == 2:
                        r_a, r_b = gx[0], gx[1]
                        gx_ord = (r_a, r_b) if group[r_a] < group[r_b] else (r_b, r_a)
                    else:
                        gx_ord = tuple(sorted(gx, key=rank_in_gi.__getitem__))
                    r0 = gx_ord[0]
                    mates_l: List[Tuple[int, float]] = []
                    unopen_terms_l: List[float] = []
                    cm_contribs_l: List[float] = []
                    for pos_k in range(1, lx):
                        r = gx_ord[pos_k]
                        p_intra = g_cm_probs[r]
                        ip_r = intra_p[r]
                        for p_idx in range(pos_k):
                            p_intra += ip_r[gx_ord[p_idx]]
                        mates_l.append((r, p_intra))
                        unopen_terms_l.append(_log(p_intra if p_intra > min_prob else min_prob))
                        cm_contribs_l.append(g_cm_contribs[r])
                    mates = tuple(mates_l)
                    unopen_terms = tuple(unopen_terms_l)
                    cm_contribs = tuple(cm_contribs_l)
                    unopen_open_terms = (l_first_unopened[r0],) + unopen_terms

                    acc_p = 0.0
                    pts_l: List[int] = []
                    na_l: List[Tuple[int, int, float]] = []
                    gx_gi_l: List[int] = []
                    acc_d = 0.0
                    gx_d_max = g_durs[gx[0]]
                    gx_d_min = gx_d_max
                    na_max_end = g_ends[gx[0]]
                    new_a_rel_end = rel_end_qs[group[gx[0]]]
                    for r in gx:
                        gi_r = group[r]
                        pv = g_pitches[r]
                        pts_l.append(pv)
                        acc_p += float(pv)
                        ev = g_ends[r]
                        if ev > na_max_end:
                            na_max_end = ev
                        rv_r = rel_end_qs[gi_r]
                        if rv_r > new_a_rel_end:
                            new_a_rel_end = rv_r
                        na_l.append((gi_r, pv, ev))
                        gx_gi_l.append(gi_r)
                        dv = g_durs[r]
                        acc_d += dv
                        if dv > gx_d_max:
                            gx_d_max = dv
                        elif dv < gx_d_min:
                            gx_d_min = dv
                    pts = tuple(pts_l)
                    p_mean = acc_p / float(lx)
                    d_mean = acc_d / float(lx)
                    rx = gx_d_max / gx_d_min
                    dur_intra_pen = (-0.35 * _log(rx)) if rx >= 1.8 else 0.0
                    gx_gi = tuple(gx_gi_l)
                    new_a = tuple(na_l)
                    new_a_max_end = na_max_end
                u_data[ui] = (
                    r0, mates, unopen_terms, cm_contribs, pts, p_mean, d_mean,
                    dur_intra_pen, gx_gi, new_a, new_a_max_end, unopen_open_terms, new_a_rel_end,
                )

            cand_info = []
            for ci_p, (u1, u2, u3) in enumerate(parts_idx):
                intra_bonus = 0.0
                n_act_g = (1 if u1 else 0) + (1 if u2 else 0) + (1 if u3 else 0)
                if n_act_g > 1:
                    m_min = 1e9
                    m_max = -1e9
                    if u1:
                        ud1 = u_data[u1]
                        dm = ud1[6]
                        if dm < m_min:
                            m_min = dm
                        if dm > m_max:
                            m_max = dm
                        if ud1[7]:
                            intra_bonus += ud1[7]
                    if u2:
                        ud2 = u_data[u2]
                        dm = ud2[6]
                        if dm < m_min:
                            m_min = dm
                        if dm > m_max:
                            m_max = dm
                        if ud2[7]:
                            intra_bonus += ud2[7]
                    if u3:
                        ud3 = u_data[u3]
                        dm = ud3[6]
                        if dm < m_min:
                            m_min = dm
                        if dm > m_max:
                            m_max = dm
                        if ud3[7]:
                            intra_bonus += ud3[7]
                    dr = m_max / (m_min if m_min > 1e-6 else 1e-6)
                    if dr >= 1.8:
                        intra_bonus += dur_sep_w * _log(dr)
                else:
                    if all_dur_pen:
                        intra_bonus += all_dur_pen

                if u1 and u_data[u1][3]:
                    for cm_v in u_data[u1][3]:
                        intra_bonus += cm_v
                if u2 and u_data[u2][3]:
                    for cm_v in u_data[u2][3]:
                        intra_bonus += cm_v
                if u3 and u_data[u3][3]:
                    for cm_v in u_data[u3][3]:
                        intra_bonus += cm_v

                if u1 and u2:
                    p1_pts = u_data[u1][4]
                    p2_pts = u_data[u2][4]
                    if p2_pts[0] > p1_pts[-1]:
                        intra_bonus -= cross_pen_w + 0.04 * float(p2_pts[0] - p1_pts[-1])
                if u1 and u3:
                    p1_pts = u_data[u1][4]
                    p3_pts = u_data[u3][4]
                    if p3_pts[0] > p1_pts[-1]:
                        intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p1_pts[-1])
                if u2 and u3:
                    p2_pts = u_data[u2][4]
                    p3_pts = u_data[u3][4]
                    if p3_pts[0] > p2_pts[-1]:
                        intra_bonus -= cross_pen_w + 0.04 * float(p3_pts[0] - p2_pts[-1])

                h2_s1 = bool(u2) and chord_has_2_durs
                h2_s2 = bool(u1) and chord_has_2_durs
                all3_durs = bool(u1 and u2 and chord_has_3_durs)
                cand_info.append((u1, u2, u3, intra_bonus, h2_s1, h2_s2, all3_durs))

            cur_group = group
            cur_miss_bases = g_miss_bases
            cur_k_len = k_len
            if lane_hist_cache:
                lane_hist_cache.clear()
            if lg_vec_cache:
                lg_vec_cache.clear()
            if rec_hit_cache:
                rec_hit_cache.clear()

            next_cands: List[Tuple[float, int, int]] = []
            stills_by_st: List[Any] = []
            best_cand_sc = -1e100
            thr_cand_sc = -1e100
            pj1_buf = [0.0] * k_len
            pj2_buf = [0.0] * k_len
            pj3_buf = [0.0] * k_len
            l1_ov_s = [0.0] * n_uniq
            l1_terms: List[Tuple[float, ...]] = [()] * n_uniq
            l1_no_g2_e2 = [False] * n_uniq
            l1_no_g3_e3 = [False] * n_uniq
            l2_ov_s = [0.0] * n_uniq
            l2_terms: List[Tuple[float, ...]] = [()] * n_uniq
            l2_no_g1_e1 = [False] * n_uniq
            l2_no_g3_e3 = [False] * n_uniq
            if use_lane3:
                l3_ov_s = [0.0] * n_uniq
                l3_terms: List[Tuple[float, ...]] = [()] * n_uniq
                l3_no_g2_e2 = [False] * n_uniq
                l3_no_g1_e1 = [False] * n_uniq
                l3_idle_max = l3_idle_p if l3_idle_p > open_l3_pen else open_l3_pen

            for st_idx, st in enumerate(beam):
                (
                    sc0,
                    a1, lg1, rec1, act1, end1, rel1, ema1,
                    a2, lg2, rec2, act2, end2, rel2, ema2,
                    a3, lg3, rec3, act3, end3, rel3, ema3,
                    _hp,
                ) = st

                still1 = () if (not act1 or end1 <= t_ov_thr) else _prune_active_notes(act1, t_ov_thr)
                still2 = () if (not act2 or end2 <= t_ov_thr) else _prune_active_notes(act2, t_ov_thr)
                still3 = () if (not act3 or end3 <= t_ov_thr) else _prune_active_notes(act3, t_ov_thr)
                w1, _idle4_1, dorm1 = _idle_info(a1, t_on, rel1)
                w2, l2_idle, dorm2 = _idle_info(a2, t_on, rel2)
                w3, l3_idle, dorm3 = _idle_info(a3, t_on, rel3)
                stills_by_st.append((still1, still2, still3, dorm1, dorm2, dorm3))

                st1_s = tuple((sp_a, _surv_now(ni_a)) for ni_a, sp_a, _eq_a in still1) if still1 else ()
                st2_s = tuple((sp_a, _surv_now(ni_a)) for ni_a, sp_a, _eq_a in still2) if still2 else ()
                st3_s = tuple((sp_a, _surv_now(ni_a)) for ni_a, sp_a, _eq_a in still3) if still3 else ()
                has_still1 = any(sv >= 0.45 for _sp, sv in st1_s)
                has_still2 = any(sv >= 0.45 for _sp, sv in st2_s)
                has_still3 = any(sv >= 0.45 for _sp, sv in st3_s)
                any_still = has_still1 or has_still2 or has_still3
                both_12_held = has_still1 and has_still2
                unopened_all = (not a1 and not a2 and not a3)

                if a1:
                    p_hist1, l_first1 = _get_chord_lane_hist(lg1, rec1, -1.0)
                    pj1 = pj1_buf
                    if w1 > 0.0:
                        pj_coef1 = w1 * pitch_jump_w
                        for r in range(k_len):
                            dp1 = g_pitches[r] - ema1
                            if dp1 < 0.0:
                                dp1 = -dp1
                            pj1[r] = -pj_coef1 * (dp1 if dp1 < 30.0 else 30.0)
                    else:
                        for r in range(k_len):
                            pj1[r] = 0.0
                else:
                    p_hist1 = ()  # type: ignore[assignment]
                    l_first1 = ()  # type: ignore[assignment]
                    pj1 = ()  # type: ignore[assignment]

                if a2:
                    p_hist2, l_first2 = _get_chord_lane_hist(lg2, rec2, -1.2)
                    pj2 = pj2_buf
                    if w2 > 0.0:
                        pj_coef2 = w2 * pitch_jump_w
                        for r in range(k_len):
                            dp2 = g_pitches[r] - ema2
                            if dp2 < 0.0:
                                dp2 = -dp2
                            pj2[r] = -pj_coef2 * (dp2 if dp2 < 30.0 else 30.0)
                    else:
                        for r in range(k_len):
                            pj2[r] = 0.0
                else:
                    p_hist2 = ()  # type: ignore[assignment]
                    l_first2 = ()  # type: ignore[assignment]
                    pj2 = ()  # type: ignore[assignment]

                if use_lane3:
                    if a3:
                        p_hist3, l_first3 = _get_chord_lane_hist(lg3, rec3, -1.3)
                        pj3 = pj3_buf
                        if w3 > 0.0:
                            pj_coef3 = w3 * pitch_jump_w
                            for r in range(k_len):
                                dp3 = g_pitches[r] - ema3
                                if dp3 < 0.0:
                                    dp3 = -dp3
                                pj3[r] = -pj_coef3 * (dp3 if dp3 < 30.0 else 30.0)
                        else:
                            for r in range(k_len):
                                pj3[r] = 0.0
                    else:
                        p_hist3 = ()  # type: ignore[assignment]
                        l_first3 = ()  # type: ignore[assignment]
                        pj3 = ()  # type: ignore[assignment]

                w12 = w1 if w1 < w2 else w2
                w13 = w1 if w1 < w3 else w3
                w23 = w2 if w2 < w3 else w3

                for u in used_u1:
                    r0, mates, unopen_terms, _cm_c, pts, p_mean, _dm, _dip, _gi, _na, _nme, _uopen2, _nre = u_data[u]
                    ov_u = 0.0
                    if st1_s:
                        for sp_a, sv_a in st1_s:
                            if sp_a not in pts and sv_a > ov_u:
                                ov_u = sv_a
                    l1_ov_s[u] = ov_u
                    if not a1:
                        l1_terms[u] = unopen_terms
                        l1_no_g2_e2[u] = False
                        l1_no_g3_e3[u] = False
                    else:
                        if not mates:
                            l1_terms[u] = (l_first1[r0] + pj1[r0],)
                        else:
                            tl1 = [l_first1[r0] + pj1[r0]]
                            for r, p_intra in mates:
                                pt = p_intra + p_hist1[r]
                                tl1.append(_log(pt if pt > min_prob else min_prob) + pj1[r])
                            l1_terms[u] = tuple(tl1)
                        l1_no_g2_e2[u] = a2 and (w12 > 0.0) and (p_mean < ema2 - 2.0 - _VOICE_TIE_EPS)
                        l1_no_g3_e3[u] = a3 and (w13 > 0.0) and (p_mean < ema3 - 2.0 - _VOICE_TIE_EPS)

                for u in used_u2:
                    r0, mates, _uopen_t, _cm_c, pts, p_mean, _dm, _dip, _gi, _na, _nme, uopen2, _nre = u_data[u]
                    ov_u = 0.0
                    if st2_s:
                        for sp_a, sv_a in st2_s:
                            if sp_a not in pts and sv_a > ov_u:
                                ov_u = sv_a
                    l2_ov_s[u] = ov_u
                    if not a2:
                        l2_terms[u] = uopen2
                        l2_no_g1_e1[u] = False
                        l2_no_g3_e3[u] = False
                    else:
                        if not mates:
                            l2_terms[u] = (l_first2[r0] + pj2[r0],)
                        else:
                            tl2 = [l_first2[r0] + pj2[r0]]
                            for r, p_intra in mates:
                                pt = p_intra + p_hist2[r]
                                tl2.append(_log(pt if pt > min_prob else min_prob) + pj2[r])
                            l2_terms[u] = tuple(tl2)
                        l2_no_g1_e1[u] = a1 and (w12 > 0.0) and (p_mean > ema1 + 2.0 + _VOICE_TIE_EPS)
                        l2_no_g3_e3[u] = a3 and (w23 > 0.0) and (p_mean < ema3 - 2.0 - _VOICE_TIE_EPS)

                if use_lane3:
                    for u in used_u3:
                        r0, mates, _uopen_t, _cm_c, pts, p_mean, _dm, _dip, _gi, _na, _nme, uopen2, _nre = u_data[u]
                        ov_u = 0.0
                        if st3_s:
                            for sp_a, sv_a in st3_s:
                                if sp_a not in pts and sv_a > ov_u:
                                    ov_u = sv_a
                        l3_ov_s[u] = ov_u
                        if not a3:
                            l3_terms[u] = uopen2
                            l3_no_g2_e2[u] = False
                            l3_no_g1_e1[u] = False
                        else:
                            if not mates:
                                l3_terms[u] = (l_first3[r0] + pj3[r0],)
                            else:
                                tl3 = [l_first3[r0] + pj3[r0]]
                                for r, p_intra in mates:
                                    pt = p_intra + p_hist3[r]
                                    tl3.append(_log(pt if pt > min_prob else min_prob) + pj3[r])
                                l3_terms[u] = tuple(tl3)
                            l3_no_g2_e2[u] = a2 and (w23 > 0.0) and (p_mean > ema2 + 2.0 + _VOICE_TIE_EPS)
                            l3_no_g1_e1[u] = a1 and (w13 > 0.0) and (p_mean > ema1 + 2.0 + _VOICE_TIE_EPS)

                if unopened_all:
                    for ci, (u1, u2, u3, intra_bonus, h2_s1, h2_s2, all3_durs) in enumerate(cand_info):
                        if not u1:
                            continue
                        if u2 and u_data[u2][5] > u_data[u1][5] + _VOICE_TIE_EPS:
                            continue
                        if u3 and (not u2 or u_data[u3][5] > u_data[u2][5] + _VOICE_TIE_EPS or not chord_has_3_durs):
                            continue
                        sc = sc0 + intra_bonus
                        t1 = l1_terms[u1]
                        if t1:
                            for tv in t1:
                                sc += tv
                        if u2:
                            sc -= open_l2_pen
                            t2 = l2_terms[u2]
                            if len(t2) == 1:
                                sc += t2[0]
                            else:
                                for tv in t2:
                                    sc += tv
                        if u3:
                            sc -= open_l3_pen
                            t3 = l3_terms[u3]
                            if len(t3) == 1:
                                sc += t3[0]
                            else:
                                for tv in t3:
                                    sc += tv
                        if sc >= thr_cand_sc:
                            if sc > best_cand_sc:
                                best_cand_sc = sc
                                thr_cand_sc = sc - beam_margin
                            next_cands.append((sc, st_idx, ci))
                elif not use_lane3:
                    for ci, (u1, u2, u3, intra_bonus, h2_s1, h2_s2, all3_durs) in enumerate(cand_info):
                        sc = sc0 + intra_bonus
                        if u1:
                            ov1 = l1_ov_s[u1]
                            if ov1 > 0.0:
                                sc -= overlap_pen_w * ov1
                            t1 = l1_terms[u1]
                            if len(t1) == 1:
                                sc += t1[0]
                            elif t1:
                                for tv in t1:
                                    sc += tv
                        if u2:
                            ov2 = l2_ov_s[u2]
                            if ov2 > 0.0:
                                sc -= overlap_pen_w * ov2
                            if not a2:
                                sc -= open_l2_pen
                            elif l2_idle:
                                sc -= l2_idle_pen
                            elif not u1 and not any_still:
                                sc -= l2_homophony_pen
                            t2 = l2_terms[u2]
                            if len(t2) == 1:
                                sc += t2[0]
                            else:
                                for tv in t2:
                                    sc += tv
                        if a1 and a2:
                            if u1 and not u2 and l1_no_g2_e2[u1]:
                                sc -= 0.15 * w12
                            elif u2 and not u1 and l2_no_g1_e1[u2]:
                                sc -= 0.15 * w12
                        if sc >= thr_cand_sc:
                            if sc > best_cand_sc:
                                best_cand_sc = sc
                                thr_cand_sc = sc - beam_margin
                            next_cands.append((sc, st_idx, ci))
                else:
                    for ci, (u1, u2, u3, intra_bonus, h2_s1, h2_s2, all3_durs) in enumerate(cand_info):
                        if u3 and not a3:
                            if not ((a1 or u1) and (a2 or u2)):
                                continue
                            if not (both_12_held or (has_still1 and h2_s1) or (has_still2 and h2_s2) or all3_durs):
                                continue
                        sc = sc0 + intra_bonus
                        if u1:
                            ov1 = l1_ov_s[u1]
                            if ov1 > 0.0:
                                sc -= overlap_pen_w * ov1
                            t1 = l1_terms[u1]
                            if len(t1) == 1:
                                sc += t1[0]
                            elif t1:
                                for tv in t1:
                                    sc += tv
                        if u2:
                            ov2 = l2_ov_s[u2]
                            if ov2 > 0.0:
                                sc -= overlap_pen_w * ov2
                            if not a2:
                                sc -= open_l2_pen
                            elif l2_idle:
                                sc -= l2_idle_pen
                            elif not u1 and not u3 and not any_still:
                                sc -= l2_homophony_pen
                            t2 = l2_terms[u2]
                            if len(t2) == 1:
                                sc += t2[0]
                            else:
                                for tv in t2:
                                    sc += tv
                        if u3:
                            ov3 = l3_ov_s[u3]
                            if ov3 > 0.0:
                                sc -= overlap_pen_w * ov3
                            three_way_need = both_12_held or (has_still1 and h2_s1) or (has_still2 and h2_s2) or all3_durs
                            if not a3:
                                sc -= open_l3_pen
                            elif l3_idle:
                                sc -= l3_idle_max
                            elif not three_way_need:
                                sc -= l3_homo_p
                            t3 = l3_terms[u3]
                            if len(t3) == 1:
                                sc += t3[0]
                            else:
                                for tv in t3:
                                    sc += tv
                        if a1 and a2:
                            if u1 and not u2 and l1_no_g2_e2[u1]:
                                sc -= 0.15 * w12
                            elif u2 and not u1 and l2_no_g1_e1[u2]:
                                sc -= 0.15 * w12
                        if a3:
                            if u1 and not u3 and l1_no_g3_e3[u1]:
                                sc -= 0.15 * w13
                            if u2 and not u3 and l2_no_g3_e3[u2]:
                                sc -= 0.15 * w23
                            if u3 and not u2 and a2 and l3_no_g2_e2[u3]:
                                sc -= 0.15 * w23
                            if u3 and not u1 and a1 and l3_no_g1_e1[u3]:
                                sc -= 0.15 * w13
                        if sc >= thr_cand_sc:
                            if sc > best_cand_sc:
                                best_cand_sc = sc
                                thr_cand_sc = sc - beam_margin
                            next_cands.append((sc, st_idx, ci))

            next_cands.sort(key=_item0, reverse=True)
            thr_sc = next_cands[0][0] - beam_margin
            new_beam = []
            seen_sigs = set()

            for sc, st_idx, ci in next_cands:
                if sc < thr_sc:
                    break
                (
                    _sc0,
                    a1, lg1, rec1, _act1, end1, rel1, ema1,
                    a2, lg2, rec2, _act2, end2, rel2, ema2,
                    a3, lg3, rec3, _act3, end3, rel3, ema3,
                    hptr,
                ) = beam[st_idx]
                still1, still2, still3, dorm1, dorm2, dorm3 = stills_by_st[st_idx]
                u1, u2, u3, _ib, _h1, _h2, _a3d = cand_info[ci]

                if u1:
                    ud1 = u_data[u1]
                    g1_gi = ud1[8]
                    na1 = True
                    nlg1 = g1_gi
                    nrec1 = (rec1 + g1_gi)[-8:]
                    nact1, nend1 = _update_active_multi(still1, ud1[4], ud1[9], ud1[10])
                    nrel1 = ud1[12] if len(nact1) == len(ud1[9]) else max(rel_end_qs[x[0]] for x in nact1)
                    p1_mean = ud1[5]
                    nema1 = p1_mean if (not a1 or dorm1) else (0.65 * ema1 + 0.35 * p1_mean)
                else:
                    g1_gi = ()
                    na1, nlg1, nrec1, nact1, nend1, nrel1, nema1 = a1, lg1, rec1, still1, end1, rel1, ema1

                if u2:
                    ud2 = u_data[u2]
                    g2_gi = ud2[8]
                    na2 = True
                    nlg2 = g2_gi
                    nrec2 = (rec2 + g2_gi)[-8:]
                    nact2, nend2 = _update_active_multi(still2, ud2[4], ud2[9], ud2[10])
                    nrel2 = ud2[12] if len(nact2) == len(ud2[9]) else max(rel_end_qs[x[0]] for x in nact2)
                    p2_mean = ud2[5]
                    nema2 = p2_mean if (not a2 or dorm2) else (0.65 * ema2 + 0.35 * p2_mean)
                else:
                    g2_gi = ()
                    na2, nlg2, nrec2, nact2, nend2, nrel2, nema2 = a2, lg2, rec2, still2, end2, rel2, ema2

                if u3:
                    ud3 = u_data[u3]
                    g3_gi = ud3[8]
                    na3 = True
                    nlg3 = g3_gi
                    nrec3 = (rec3 + g3_gi)[-8:]
                    nact3, nend3 = _update_active_multi(still3, ud3[4], ud3[9], ud3[10])
                    nrel3 = ud3[12] if len(nact3) == len(ud3[9]) else max(rel_end_qs[x[0]] for x in nact3)
                    p3_mean = ud3[5]
                    nema3 = p3_mean if (not a3 or dorm3) else (0.65 * ema3 + 0.35 * p3_mean)
                else:
                    g3_gi = ()
                    na3, nlg3, nrec3, nact3, nend3, nrel3, nema3 = a3, lg3, rec3, still3, end3, rel3, ema3

                lg1_s = nlg1 if (nlg1 and nlg1[-1] >= gi_lb) else ()
                lg2_s = nlg2 if (nlg2 and nlg2[-1] >= gi_lb) else ()
                lg3_s = nlg3 if (nlg3 and nlg3[-1] >= gi_lb) else ()
                sig = (
                    na1, na2, na3, lg1_s, lg2_s, lg3_s,
                    _act_sig(nact1), _act_sig(nact2), _act_sig(nact3),
                    _idle_bkt(na1, t_on, nrel1, nact1),
                    _idle_bkt(na2, t_on, nrel2, nact2),
                    _idle_bkt(na3, t_on, nrel3, nact3),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                new_beam.append((
                    sc,
                    na1, nlg1, nrec1, nact1, nend1, nrel1, nema1,
                    na2, nlg2, nrec2, nact2, nend2, nrel2, nema2,
                    na3, nlg3, nrec3, nact3, nend3, nrel3, nema3,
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

    q_staves = [int(qn.staff) for qn in qnotes]
    max_v_int = int(max_voices_per_staff)
    voice_tables_raw = (
        _prepare_voice_edge_tables(
            n,
            q_staves,
            acc_v_spec,
            voice_lookback_logp,
            voice_logits,
            full_window_pointer,
        )
        if max_v_int > 1
        else None
    )
    if voice_tables_raw is not None and voice_tables_raw[1] is not None:
        _vt_arr = np.asarray(voice_tables_raw[1])
        voice_tables: Optional[Tuple[Optional[List[List[float]]], Optional[Any], int, List[float], List[float], List[float]]] = (
            voice_tables_raw[0],
            [memoryview(_vt_arr[i]) for i in range(n)],
            voice_tables_raw[2],
            voice_tables_raw[3],
            voice_tables_raw[4],
            voice_tables_raw[5],
        )
    else:
        voice_tables = voice_tables_raw

    # Stage 2: 3-lane per-staff voice beam (scoring voice continuity + posterior-survival overlap)
    dur_probs_1 = cand_info["dur_probs"]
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
        dur_probs=dur_probs_1,
        _precomputed_voice_tables=voice_tables,
    )
    voice_ids = np.array([int(qn.voice) for qn in qnotes], dtype=np.int64)

    # Stage 3: Re-score durations against each note's assigned `(staff, voice)` lane next onset & barline
    dur_quarters, is_grace_final, dur_classes, adj_scores_1 = refine_durations_by_voice_lane(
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
        return_scores=True,
    )

    dur_q_list = dur_quarters.tolist()
    is_grace_fin_list = is_grace_final.tolist()
    for i in range(n):
        d_q = dur_q_list[i]
        qnotes[i].duration_quarter = d_q
        qnotes[i].duration_beat = d_q / qpbs_list[i]
        qnotes[i].is_grace = bool(is_grace_fin_list[i])

    if second_voice_pass and max_v_int > 1:
        dur_probs_2 = _softmax_masked_rows(adj_scores_1, is_grace_final)
        prob_diff_max = np.max(np.abs(dur_probs_2 - dur_probs_1), axis=1)
        changed_mask = (dur_quarters != init_durs) | (is_grace_final != is_grace_out) | (prob_diff_max > 0.05)
        if np.any(changed_mask):
            q_staves_arr = np.asarray(q_staves, dtype=np.int64)
            active_staves = tuple(st for st in (1, 2) if bool(np.any(changed_mask & (q_staves_arr == st))))
            if active_staves:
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
                    dur_probs=dur_probs_2,
                    _precomputed_voice_tables=voice_tables,
                    _active_staves=active_staves,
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

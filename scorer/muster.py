"""MUSTER-style score transcription error rates (Python implementation).

Computes note-level and score-level error rates following Nakamura et al. (2018) /
Hiramatsu et al. (2021):
  - e_missing (E_m): missing score note rate
  - e_extra   (E_e): extra / spurious note rate
  - e_onset   (E_on): rhythmic IOI error rate (scale-normalized over {0.5, 1.0, 2.0})
  - e_offset  (E_off): written note-value / duration error rate (scale-normalized)
  - e_hand    (E_h): staff (LH/RH) assignment error rate
  - e_voice   (E_v): within-staff voice-grouping consistency error rate
  - scale_err: |log2(best_scale)| capturing tempo-octave errors
  - mean_er: unweighted mean of (e_missing, e_extra, e_onset, e_offset, e_hand, e_voice)
  - mean_er_strict: unweighted mean using fixed scale=1.0 for e_onset and e_offset
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .types import QuantizedNote, ScoreNoteRef


@dataclass(frozen=True)
class MusterMetrics:
    """Per-piece MUSTER-style error rates (all in [0, 1] except scale_err in {0, 1})."""

    num_ref_notes: int
    num_est_notes: int
    num_matched: int
    best_scale: float
    scale_err: float
    e_missing: float
    e_extra: float
    e_onset: float
    e_offset: float
    e_hand: float
    e_voice: float
    e_spell: float
    mean_er: float
    mean_er_strict: float = 0.0


def compute_muster_metrics(
    matched_pairs: Sequence[Tuple[QuantizedNote, ScoreNoteRef]],
    *,
    num_ref_aligned_notes: int,
    num_est_notes: int,
    onset_tol_quarter: float = 0.125,
    dur_rel_tol: float = 0.15,
) -> MusterMetrics:
    """Compute MUSTER-style error rates from matched `(estimated QuantizedNote, ref ScoreNoteRef)` pairs."""
    n_ref = max(1, int(num_ref_aligned_notes))
    n_est = max(1, int(num_est_notes))
    n_match = len(matched_pairs)

    e_missing = max(0.0, 1.0 - (n_match / n_ref))
    e_extra = max(0.0, 1.0 - (n_match / n_est))

    if n_match == 0:
        return MusterMetrics(
            num_ref_notes=num_ref_aligned_notes,
            num_est_notes=num_est_notes,
            num_matched=0,
            best_scale=1.0,
            scale_err=0.0,
            e_missing=1.0,
            e_extra=1.0,
            e_onset=1.0,
            e_offset=1.0,
            e_hand=1.0,
            e_voice=1.0,
            e_spell=1.0,
            mean_er=1.0,
            mean_er_strict=1.0,
        )

    # Sort matched pairs in reference score chronological order
    ordered = sorted(matched_pairs, key=lambda pair: (pair[1].onset_quarter, pair[1].pitch, pair[0].onset_sec))

    # Build consecutive IOI pairs across ALL adjacent matched notes (including simultaneous
    # chord members where ref_ioi == 0, so erroneously breaking a chord is penalized!).
    ioi_pairs: List[Tuple[float, float]] = []
    for k in range(1, len(ordered)):
        prev_est, prev_ref = ordered[k - 1]
        cur_est, cur_ref = ordered[k]
        ref_ioi = cur_ref.onset_quarter - prev_ref.onset_quarter
        est_ioi = cur_est.onset_quarter - prev_est.onset_quarter
        ioi_pairs.append((est_ioi, ref_ioi))

    # Choose optimal global rhythmic scale in {0.5, 1.0, 2.0} minimizing onset + duration error
    best_scale = 1.0
    best_combined = 1e9
    best_e_on = 1.0
    best_e_off = 1.0
    strict_e_on = 1.0
    strict_e_off = 1.0

    for scale in (1.0, 0.5, 2.0):
        if ioi_pairs:
            on_errs = 0
            for est_ioi, ref_ioi in ioi_pairs:
                tol = onset_tol_quarter if ref_ioi <= 1e-4 else max(onset_tol_quarter, 0.125 * ref_ioi)
                if abs(est_ioi * scale - ref_ioi) > tol:
                    on_errs += 1
            e_on = on_errs / len(ioi_pairs)
        else:
            e_on = 0.0

        off_errs = 0
        for est, ref in ordered:
            ref_d = max(0.0625, ref.duration_quarter)
            tol = max(onset_tol_quarter, dur_rel_tol * ref_d)
            if abs(est.duration_quarter * scale - ref_d) > tol:
                off_errs += 1
        e_off = off_errs / n_match

        if scale == 1.0:
            strict_e_on = e_on
            strict_e_off = e_off

        # Tiny tie-breaker toward scale=1.0
        combined = e_on + e_off + (0.01 if scale != 1.0 else 0.0)
        if combined < best_combined:
            best_combined = combined
            best_scale = scale
            best_e_on = e_on
            best_e_off = e_off

    scale_err = abs(math.log2(best_scale))

    # Staff (hand) error rate
    hand_errs = sum(1 for est, ref in ordered if est.staff != ref.staff)
    e_hand = hand_errs / n_match

    # Pitch spelling error rate
    spell_errs = sum(1 for est, ref in ordered if (est.step != ref.step or est.alter != ref.alter))
    e_spell = spell_errs / n_match

    # Voice consistency error rate among adjacent matched notes in the same reference staff
    voice_total = 0
    voice_errs = 0
    last_in_staff: dict[int, Tuple[QuantizedNote, ScoreNoteRef]] = {}
    for est, ref in ordered:
        prev = last_in_staff.get(ref.staff)
        if prev is not None:
            p_est, p_ref = prev
            ref_same_voice = p_ref.voice == ref.voice
            est_same_voice = (p_est.staff == est.staff) and (p_est.voice == est.voice)
            voice_total += 1
            if ref_same_voice != est_same_voice:
                voice_errs += 1
        last_in_staff[ref.staff] = (est, ref)
    e_voice = (voice_errs / voice_total) if voice_total > 0 else 0.0

    mean_er = float(np.mean([e_missing, e_extra, best_e_on, best_e_off, e_hand, e_voice]))
    mean_er_strict = float(np.mean([e_missing, e_extra, strict_e_on, strict_e_off, e_hand, e_voice]))

    return MusterMetrics(
        num_ref_notes=num_ref_aligned_notes,
        num_est_notes=num_est_notes,
        num_matched=n_match,
        best_scale=float(best_scale),
        scale_err=float(scale_err),
        e_missing=float(e_missing),
        e_extra=float(e_extra),
        e_onset=float(best_e_on),
        e_offset=float(best_e_off),
        e_hand=float(e_hand),
        e_voice=float(e_voice),
        e_spell=float(e_spell),
        mean_er=float(mean_er),
        mean_er_strict=float(mean_er_strict),
    )

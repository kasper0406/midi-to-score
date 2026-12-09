"""Key signature estimation (Krumhansl-Schmuckler / Temperley) and pitch spelling (Meredith ps13)."""

from __future__ import annotations

from dataclasses import replace as _dc_replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import NoteEvent, QuantizedNote

# Temperley (1999) CBMS key profiles (stronger than raw Krumhansl-Kessler on classical piano MIDI)
_MAJOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64
)
_MINOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64
)

# Tonic pitch class (0=C..11=B) -> standard key signature fifths in [-6, +6]
_MAJOR_PC_TO_FIFTHS = {
    0: 0,   # C
    7: 1,   # G
    2: 2,   # D
    9: 3,   # A
    4: 4,   # E
    11: 5,  # B
    6: 6,   # F#
    5: -1,  # F
    10: -2, # Bb
    3: -3,  # Eb
    8: -4,  # Ab
    1: -5,  # Db
}

_MINOR_PC_TO_FIFTHS = {
    9: 0,   # a
    4: 1,   # e
    11: 2,  # b
    6: 3,   # f#
    1: 4,   # c#
    8: 5,   # g#
    3: -6,  # eb (or d#=+6)
    2: -1,  # d
    7: -2,  # g
    0: -3,  # c
    5: -4,  # f
    10: -5, # bb
}

# Diatonic morph (0=C, 1=D, 2=E, 3=F, 4=G, 5=A, 6=B)
_MORPH_TO_STEP = ("C", "D", "E", "F", "G", "A", "B")
_MORPH_TO_NATURAL_PC = (0, 2, 4, 5, 7, 9, 11)

# Meredith (2006) ps13 chromatic-interval -> diatonic-morph-interval table
# Relative to tonic (0=1, 1=b2, 2=2, 3=b3, 4=3, 5=4, 6=#4, 7=5, 8=b6, 9=6, 10=b7, 11=7)
_PS13_MORPH_INT = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)

# Default diatonic morph for each chromatic pitch class when acting as a tonic in ps13
# (matches Meredith 2006 initMorph: C, Db/C#->C#, D, Eb, E, F, F#, G, Ab, A, Bb, B)
_DEFAULT_TONIC_MORPH = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)


def estimate_key_signature(notes: Sequence[NoteEvent]) -> Tuple[int, str]:
    """Estimate global key signature `(fifths, mode)` using duration-capped Temperley profiles.

    Caps note duration at 1.5 s so sustain-extended notes do not swamp key estimation,
    and adds a modest cadence weight to the opening and closing 2 seconds of the piece.
    """
    if not notes:
        return 0, "major"

    pc_weights = np.zeros(12, dtype=np.float64)
    t_min = min(n.onset_sec for n in notes)
    t_max = max(n.onset_sec for n in notes)

    for n in notes:
        dur = min(max(n.duration_sec, 0.05), 1.5)
        vel_w = 0.5 + 0.5 * (max(1, min(127, n.velocity)) / 127.0)
        bass_w = 1.25 if n.pitch < 52 else 1.0
        cadence_w = 1.0
        if n.onset_sec >= t_max - 2.0 or n.onset_sec <= t_min + 2.0:
            cadence_w = 1.5
        pc_weights[n.pitch % 12] += dur * vel_w * bass_w * cadence_w

    if pc_weights.sum() <= 0.0:
        return 0, "major"

    pc_norm = pc_weights - pc_weights.mean()
    pc_std = float(np.linalg.norm(pc_norm))
    if pc_std <= 1e-12:
        return 0, "major"

    maj_norm = _MAJOR_PROFILE - _MAJOR_PROFILE.mean()
    maj_norm = maj_norm / np.linalg.norm(maj_norm)
    min_norm = _MINOR_PROFILE - _MINOR_PROFILE.mean()
    min_norm = min_norm / np.linalg.norm(min_norm)

    best_score = -1e9
    best_fifths = 0
    best_mode = "major"

    for tonic in range(12):
        rot = np.roll(pc_norm, -tonic) / pc_std
        maj_corr = float(np.dot(rot, maj_norm))
        min_corr = float(np.dot(rot, min_norm))
        if maj_corr > best_score:
            best_score = maj_corr
            best_fifths = _MAJOR_PC_TO_FIFTHS[tonic]
            best_mode = "major"
        if min_corr > best_score:
            best_score = min_corr
            best_fifths = _MINOR_PC_TO_FIFTHS[tonic]
            best_mode = "minor"

    return best_fifths, best_mode


# Canonical 24 tonal states: 0..11 = major (tonic 0..11), 12..23 = minor (tonic 0..11)
_KEY_STATES: Tuple[Tuple[int, str, int], ...] = tuple(
    [(tonic, "major", _MAJOR_PC_TO_FIFTHS[tonic]) for tonic in range(12)]
    + [(tonic, "minor", _MINOR_PC_TO_FIFTHS[tonic]) for tonic in range(12)]
)
# Signature pitch-class collection class in 0..11 (unifies relative major/minor AND enharmonic +6/-6)
_STATE_SIG_CLASS: Tuple[int, ...] = tuple(f % 12 for _, _, f in _KEY_STATES)
# Standard written fifths for each signature class (0..11); class 6 resolved contextually (+6 / -6)
_SIG_CLASS_TO_FIFTHS_STD: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: -5,
    8: -4,
    9: -3,
    10: -2,
    11: -1,
}


def _normalized_key_profiles() -> np.ndarray:
    """Return `(24, 12)` unit-norm zero-mean Temperley profiles for all 24 major/minor keys."""
    maj = _MAJOR_PROFILE - _MAJOR_PROFILE.mean()
    maj = maj / np.linalg.norm(maj)
    mn = _MINOR_PROFILE - _MINOR_PROFILE.mean()
    mn = mn / np.linalg.norm(mn)
    profs = np.empty((24, 12), dtype=np.float64)
    for tonic in range(12):
        profs[tonic] = np.roll(maj, tonic)
        profs[12 + tonic] = np.roll(mn, tonic)
    return profs


_NORM_KEY_PROFILES = _normalized_key_profiles()


def _resolve_written_fifths(
    sig_class: int,
    mode: str,
    *,
    initial_key: Optional[Tuple[int, str]] = None,
    neighbor_fifths: Optional[int] = None,
) -> int:
    """Map signature pitch-class collection `sig_class in 0..11` to written fifths in `[-7, +7]`."""
    if initial_key is not None and (int(initial_key[0]) % 12) == sig_class:
        return max(-7, min(7, int(initial_key[0])))
    if sig_class == 6:
        if neighbor_fifths is not None:
            return 6 if neighbor_fifths >= 0 else -6
        return 6 if mode == "major" else -6
    return _SIG_CLASS_TO_FIFTHS_STD[sig_class]


def _key_sig_pc_set(fifths: int) -> set[int]:
    """Return the 7 diatonic pitch classes for key signature `fifths in [-7, +7]`."""
    f = max(-7, min(7, int(fifths)))
    return {((7 * t) % 12) for t in range(f - 1, f + 6)}


def _key_sig_alters_dict(fifths: int) -> Dict[str, int]:
    """Return active key-signature alteration per diatonic step for `fifths in [-7, +7]`."""
    alters = {s: 0 for s in _MORPH_TO_STEP}
    f = max(-7, min(7, int(fifths)))
    sharp_order = ("F", "C", "G", "D", "A", "E", "B")
    flat_order = ("B", "E", "A", "D", "G", "C", "F")
    if f > 0:
        for s in sharp_order[:f]:
            alters[s] = 1
    elif f < 0:
        for s in flat_order[:-f]:
            alters[s] = -1
    return alters


def _is_clear_coda_key(
    notes: Sequence[QuantizedNote],
    cand_kf: int,
    cand_km: str,
    prev_kf: int,
    *,
    strict_short: bool = True,
) -> bool:
    """Verify a post-silence or late-piece coda segment truly establishes a distinct tonal key."""
    if not notes or (cand_kf % 12) == (prev_kf % 12):
        return False

    pc_w = np.zeros(12, dtype=np.float64)
    for nt in notes:
        dur = min(max(float(nt.duration_quarter), 0.125), 4.0)
        vel = max(1, min(127, int(getattr(nt, "velocity", 64))))
        vel_w = 0.5 + 0.5 * (vel / 127.0)
        bass_w = 1.25 if int(nt.pitch) < 52 else 1.0
        grace_w = 0.25 if bool(getattr(nt, "is_grace", False)) else 1.0
        pc_w[int(nt.pitch) % 12] += dur * vel_w * bass_w * grace_w

    total_w = float(pc_w.sum())
    if total_w <= 1e-6:
        return False

    centered = pc_w - pc_w.mean()
    std = float(np.linalg.norm(centered))
    if std <= 1e-12:
        return False

    # Match (cand_kf, cand_km) against the 24 normalized Temperley profiles
    cand_sig = cand_kf % 12
    cand_indices = [
        k for k, (_t, m, f) in enumerate(_KEY_STATES)
        if (f % 12) == cand_sig and m == cand_km
    ]
    if not cand_indices:
        cand_indices = [k for k, (_t, _m, f) in enumerate(_KEY_STATES) if (f % 12) == cand_sig]
    if not cand_indices:
        return False

    corrs = _NORM_KEY_PROFILES @ (centered / std)
    best_k = max(cand_indices, key=lambda k: float(corrs[k]))
    corr = float(corrs[best_k])
    tonic_pc = _KEY_STATES[best_k][0]

    dia_pcs = _key_sig_pc_set(cand_kf)
    scale_pcs = set(dia_pcs)
    if cand_km == "minor":
        # Allow harmonic-minor raised 7th (leading tone, e.g. G# in A minor V7 -> i)
        scale_pcs.add((tonic_pc + 11) % 12)
    dia_frac = float(pc_w[sorted(scale_pcs)].sum()) / total_w
    td_frac = float(pc_w[tonic_pc] + pc_w[(tonic_pc + 7) % 12]) / total_w

    min_corr = 0.60 if strict_short else 0.68
    min_dia = 0.92 if strict_short else 0.85
    min_acc = 0.02 if strict_short else 0.015
    # Purely diatonic modulations (e.g. uniform scale motion with td = 2/7 = 0.286) are genuine keys,
    # unlike chromatic/12-tone codas which show heavy non-diatonic pitch content.
    pure_diatonic_mod = (
        (not strict_short) and (corr >= 0.65) and (dia_frac >= 0.94) and (td_frac >= 0.22)
    )
    if not pure_diatonic_mod:
        if corr < min_corr or dia_frac < min_dia or td_frac < 0.30:
            return False

    if cand_kf != 0:
        natural_pcs = {0, 2, 4, 5, 7, 9, 11}
        sig_accs = dia_pcs - natural_pcs
        if cand_km == "minor" and float(pc_w[(tonic_pc + 11) % 12]) >= 0.02 * total_w:
            # In harmonic minor V7 -> i cadences (e.g. A7 -> Dm), scale degrees b6/b7 may be omitted
            sig_accs = sig_accs - {(tonic_pc + 8) % 12, (tonic_pc + 10) % 12}
        if sig_accs and float(pc_w[list(sig_accs)].sum()) < min_acc * total_w:
            return False

    return True


def _is_clear_short_post_silence_key(
    notes: Sequence[QuantizedNote],
    cand_kf: int,
    cand_km: str,
    prev_kf: int,
) -> bool:
    """Verify a short (< min_segment_bars) post-silence coda truly establishes a distinct non-chromatic key."""
    return _is_clear_coda_key(notes, cand_kf, cand_km, prev_kf, strict_short=True)


def estimate_key_segments(
    notes: Sequence[QuantizedNote],
    *,
    initial_key: Optional[Tuple[int, str]] = None,
    num_bars: Optional[int] = None,
    min_segment_bars: int = 8,
    switch_penalty: float = 3.2,
    rel_mode_penalty: float = 0.25,
    global_prior_weight: float = 0.03,
    silence_break_sec: float = 4.5,
) -> List[Tuple[int, int, int, str]]:
    """Detect deterministic mid-piece key-signature segments via dwell-constrained Viterbi DP.

    Returns half-open 0-based bar intervals `[(start_bar_0idx, end_bar_0idx, fifths, mode), ...]`
    where bar `0` corresponds to measure `1` (pickup measure `0` folds into bar `0`).

    Relative major/minor keys and enharmonic ±6 signatures share the same signature class
    `fifths % 12`, so switching between e.g. C major and A minor (or F# major and Eb minor)
    never resets dwell or emits a redundant `<key>` change.

    When consecutive active bars are separated by at least one completely empty bar AND a
    real-time silence gap `>= silence_break_sec`, key segmentation resets cleanly across
    the silence boundary so appended outros or separate movements never leak backward into
    the preceding cadence — while guarding short post-silence chromatic codas (`< min_segment_bars`)
    against spurious distant key changes unless strongly diatonically confirmed.
    """
    init_kf = max(-7, min(7, int(initial_key[0]))) if initial_key is not None else 0
    init_km = str(initial_key[1]) if initial_key is not None else "major"

    if not notes:
        total_b = max(1, int(num_bars)) if num_bars is not None else 1
        return [(0, total_b, init_kf, init_km)]

    max_bar = max(max(0, int(nt.measure) - 1) for nt in notes)
    n_bars = max(max_bar + 1, int(num_bars) if num_bars is not None else 1)

    # Detect multi-second piece boundaries (at least 1 completely silent bar AND >= silence_break_sec gap)
    if float(silence_break_sec) > 0.0 and n_bars >= 3:
        bar_min_on: Dict[int, float] = {}
        bar_max_off: Dict[int, float] = {}
        for nt in notes:
            b = max(0, min(n_bars - 1, int(nt.measure) - 1))
            on_s = float(getattr(nt, "onset_sec", 0.0))
            off_s = float(getattr(nt, "offset_sec", on_s))
            if b not in bar_min_on or on_s < bar_min_on[b]:
                bar_min_on[b] = on_s
            if b not in bar_max_off or off_s > bar_max_off[b]:
                bar_max_off[b] = off_s
        active_bars = sorted(bar_min_on.keys())
        split_bars: List[int] = []
        for idx_b in range(1, len(active_bars)):
            b_prev = active_bars[idx_b - 1]
            b_cur = active_bars[idx_b]
            if b_cur > b_prev + 1 and (bar_min_on[b_cur] - bar_max_off[b_prev]) >= float(silence_break_sec):
                split_bars.append(b_cur)
        if split_bars:
            bounds = [0] + split_bars + [n_bars]
            combined: List[Tuple[int, int, int, str]] = []
            for sec_idx in range(len(bounds) - 1):
                s_b, e_b = bounds[sec_idx], bounds[sec_idx + 1]
                sec_notes: List[QuantizedNote] = []
                for nt in notes:
                    b = max(0, min(n_bars - 1, int(nt.measure) - 1))
                    if s_b <= b < e_b:
                        sec_notes.append(_dc_replace(nt, measure=(b - s_b) + 1))
                sec_init = initial_key if sec_idx == 0 else None
                sec_segs = estimate_key_segments(
                    sec_notes,
                    initial_key=sec_init,
                    num_bars=(e_b - s_b),
                    min_segment_bars=min_segment_bars,
                    switch_penalty=switch_penalty,
                    rel_mode_penalty=rel_mode_penalty,
                    global_prior_weight=global_prior_weight if sec_idx == 0 else 0.0,
                    silence_break_sec=0.0,
                )
                active_sec_bars = len(
                    {
                        max(0, min((e_b - s_b) - 1, int(nt.measure) - 1))
                        for nt in sec_notes
                        if not bool(getattr(nt, "is_grace", False))
                    }
                )
                if active_sec_bars == 0 and sec_notes:
                    active_sec_bars = len(
                        {max(0, min((e_b - s_b) - 1, int(nt.measure) - 1)) for nt in sec_notes}
                    )
                eff_sec_bars = min(e_b - s_b, active_sec_bars)
                l_min = max(1, int(min_segment_bars))
                if (
                    sec_idx > 0
                    and combined
                    and eff_sec_bars < 2 * l_min
                    and len(sec_segs) == 1
                    and (sec_segs[0][2] % 12) != (combined[-1][2] % 12)
                    and not _is_clear_coda_key(
                        sec_notes,
                        sec_segs[0][2],
                        sec_segs[0][3],
                        combined[-1][2],
                        strict_short=(eff_sec_bars < l_min),
                    )
                ):
                    prev_a, _prev_z, prev_kf, prev_km = combined[-1]
                    combined[-1] = (prev_a, e_b, prev_kf, prev_km)
                    continue
                for a_b, z_b, kf_s, km_s in sec_segs:
                    abs_a, abs_z = s_b + a_b, s_b + z_b
                    if combined and (combined[-1][2] % 12) == (kf_s % 12):
                        prev_a, _prev_z, prev_kf, prev_km = combined[-1]
                        combined[-1] = (prev_a, abs_z, prev_kf, prev_km)
                    else:
                        combined.append((abs_a, abs_z, kf_s, km_s))
            return combined

    # Accumulate per-bar duration_quarter / velocity / bass-weighted pitch-class histograms
    bar_pc = np.zeros((n_bars, 12), dtype=np.float64)
    bar_attacks = np.zeros(n_bars, dtype=np.int32)
    for nt in notes:
        b = max(0, min(n_bars - 1, int(nt.measure) - 1))
        dur = min(max(float(nt.duration_quarter), 0.125), 4.0)
        vel = max(1, min(127, int(getattr(nt, "velocity", 64))))
        vel_w = 0.5 + 0.5 * (vel / 127.0)
        bass_w = 1.25 if int(nt.pitch) < 52 else 1.0
        grace_w = 0.25 if bool(getattr(nt, "is_grace", False)) else 1.0
        bar_pc[b, int(nt.pitch) % 12] += dur * vel_w * bass_w * grace_w
        if not bool(getattr(nt, "is_grace", False)):
            bar_attacks[b] += 1

    # Per-bar Temperley correlation emissions, downweighted on sparse / single-pitch bars
    emissions = np.zeros((n_bars, 24), dtype=np.float64)
    bar_informative = np.zeros(n_bars, dtype=bool)
    for b in range(n_bars):
        row = bar_pc[b]
        total_w = float(row.sum())
        if total_w <= 1e-6:
            continue
        centered = row - row.mean()
        std = float(np.linalg.norm(centered))
        if std <= 1e-12:
            continue
        distinct_pcs = int(np.count_nonzero(row > 1e-9))
        weight_conf = min(1.0, total_w / 2.0)
        pc_conf = min(1.0, distinct_pcs / 3.0)
        attack_conf = min(1.0, float(bar_attacks[b]) / 2.0) if bar_attacks[b] > 0 else 0.5
        conf = weight_conf * pc_conf * attack_conf
        emissions[b] = (_NORM_KEY_PROFILES @ (centered / std)) * conf
        if total_w >= 0.25 and distinct_pcs >= 2:
            bar_informative[b] = True

    def _single_key_result() -> List[Tuple[int, int, int, str]]:
        if initial_key is not None:
            return [(0, n_bars, init_kf, init_km)]
        tot_scores = emissions.sum(axis=0)
        best_k = int(np.argmax(tot_scores))
        _, mode_k, fifths_k = _KEY_STATES[best_k]
        return [(0, n_bars, int(fifths_k), mode_k)]

    L = max(1, int(min_segment_bars))
    if n_bars < 2 * L or int(np.sum(bar_informative)) < L:
        return _single_key_result()

    # Gentle tie-breaking prior toward initial_key's signature class on informative bars
    if initial_key is not None and global_prior_weight > 0.0:
        init_sig = init_kf % 12
        prior_mask = np.array([1.0 if _STATE_SIG_CLASS[k] == init_sig else 0.0 for k in range(24)], dtype=np.float64)
        emissions = emissions + (global_prior_weight * bar_informative[:, None].astype(np.float64)) * prior_mask[None, :]

    # Precompute same-signature-class vs different-signature-class transition matrices (24 x 24)
    sig_arr = np.asarray(_STATE_SIG_CLASS, dtype=np.int32)
    same_sig = sig_arr[:, None] == sig_arr[None, :]  # (prev_k, next_k)
    same_pen = np.where(np.eye(24, dtype=bool), 0.0, -float(rel_mode_penalty))
    same_pen = np.where(same_sig, same_pen, -1e18)

    diff_pen = np.where(~same_sig, -float(switch_penalty), -1e18)

    # Dwell-counter Viterbi DP: state = (key in 0..23, dwell_idx in 0..L-1)
    # dwell_idx = d represents min(L, consecutive_bars_in_sig_class) - 1
    neg_inf = -1e18
    dp = np.full((n_bars, 24, L), neg_inf, dtype=np.float64)
    bp_k = np.full((n_bars, 24, L), -1, dtype=np.int32)
    bp_d = np.full((n_bars, 24, L), -1, dtype=np.int32)

    dp[0, :, 0] = emissions[0]

    for t in range(1, n_bars):
        prev = dp[t - 1]  # (24, L)
        em = emissions[t]  # (24,)

        # 1. Switch to a different signature class -> enters d = 0 (only from d = L - 1, on informative bars)
        if bar_informative[t]:
            cand_sw = prev[:, L - 1][:, None] + diff_pen  # (24_prev, 24_next)
            best_sw_k = np.argmax(cand_sw, axis=0)
            best_sw_v = cand_sw[best_sw_k, np.arange(24)]
            valid_sw = best_sw_v > (neg_inf * 0.5)
            dp[t, valid_sw, 0] = best_sw_v[valid_sw] + em[valid_sw]
            bp_k[t, valid_sw, 0] = best_sw_k[valid_sw]
            bp_d[t, valid_sw, 0] = L - 1

        # 2. Stay in same signature class -> d_prev in 0..L-2 advances to d_prev + 1
        for d_prev in range(L - 1):
            d_next = d_prev + 1
            cand = prev[:, d_prev][:, None] + same_pen  # (24_prev, 24_next)
            best_pk = np.argmax(cand, axis=0)
            best_v = cand[best_pk, np.arange(24)]
            valid = best_v > (neg_inf * 0.5)
            if d_next < L - 1:
                dp[t, valid, d_next] = best_v[valid] + em[valid]
                bp_k[t, valid, d_next] = best_pk[valid]
                bp_d[t, valid, d_next] = d_prev
            else:
                # Reached full dwell d = L - 1 (from d_prev = L - 2); compare against staying at L - 1 below
                dp[t, valid, L - 1] = best_v[valid] + em[valid]
                bp_k[t, valid, L - 1] = best_pk[valid]
                bp_d[t, valid, L - 1] = d_prev

        # 3. Stay in same signature class at saturated dwell d = L - 1 -> d = L - 1
        # Use >= so staying wins exact ties cleanly (preferring fewer switches / later boundaries)
        cand_stay = prev[:, L - 1][:, None] + same_pen
        best_sk = np.argmax(cand_stay, axis=0)
        best_sv = cand_stay[best_sk, np.arange(24)]
        valid_stay = (best_sv > (neg_inf * 0.5)) & ((best_sv + em) >= dp[t, :, L - 1])
        dp[t, valid_stay, L - 1] = best_sv[valid_stay] + em[valid_stay]
        bp_k[t, valid_stay, L - 1] = best_sk[valid_stay]
        bp_d[t, valid_stay, L - 1] = L - 1

    # End-of-piece constraint: final segment must have reached full dwell (d = L - 1)
    end_scores = dp[n_bars - 1, :, L - 1]
    if float(np.max(end_scores)) <= neg_inf * 0.5:
        return _single_key_result()

    # Backtrack optimal state sequence
    path_k = [0] * n_bars
    cur_k = int(np.argmax(end_scores))
    cur_d = L - 1
    for t in range(n_bars - 1, -1, -1):
        path_k[t] = cur_k
        if t > 0:
            pk = int(bp_k[t, cur_k, cur_d])
            pd = int(bp_d[t, cur_k, cur_d])
            if pk < 0 or pd < 0:
                return _single_key_result()
            cur_k, cur_d = pk, pd

    # Merge contiguous bars sharing the same signature pitch-class collection
    runs: List[List[object]] = []  # [start, end, sig_class, open_mode, info_count]
    for b, k in enumerate(path_k):
        sc = _STATE_SIG_CLASS[k]
        mode_b = _KEY_STATES[k][1]
        inf_b = 1 if bool(bar_informative[b]) else 0
        if runs and runs[-1][2] == sc:
            runs[-1][1] = b + 1
            runs[-1][4] = int(runs[-1][4]) + inf_b
        else:
            runs.append([b, b + 1, sc, mode_b, inf_b])

    # Drop/merge any run with insufficient informative bars (e.g., long silent intro/outro)
    while len(runs) > 1:
        weak_idx = next((idx for idx, r in enumerate(runs) if int(r[4]) < 2), None)
        if weak_idx is None:
            break
        if weak_idx > 0:
            runs[weak_idx - 1][1] = runs[weak_idx][1]
            runs[weak_idx - 1][4] = int(runs[weak_idx - 1][4]) + int(runs[weak_idx][4])
            runs.pop(weak_idx)
        else:
            runs[1][0] = runs[0][0]
            runs[1][4] = int(runs[1][4]) + int(runs[0][4])
            runs.pop(0)

    if len(runs) <= 1:
        return _single_key_result()

    # Resolve written fifths per run (preserving initial_key +/-6/+/-7 when compatible)
    resolved: List[Tuple[int, int, int, str]] = []
    for idx, r in enumerate(runs):
        s_b, e_b, sc, mode_r, _ = int(r[0]), int(r[1]), int(r[2]), str(r[3]), int(r[4])
        nbr_f: Optional[int] = None
        if resolved:
            nbr_f = resolved[-1][2]
        elif idx + 1 < len(runs):
            nxt_sc = int(runs[idx + 1][2])
            if nxt_sc != 6:
                nbr_f = _SIG_CLASS_TO_FIFTHS_STD[nxt_sc]
        fifths_r = _resolve_written_fifths(sc, mode_r, initial_key=initial_key, neighbor_fifths=nbr_f)
        if resolved and resolved[-1][2] == fifths_r:
            prev_s, _, prev_f, prev_m = resolved[-1]
            resolved[-1] = (prev_s, e_b, prev_f, prev_m)
        else:
            resolved.append((s_b, e_b, fifths_r, mode_r))

    if len(resolved) <= 1:
        return _single_key_result()

    # Reject chromatic / harmonically ambiguous late-piece codas (< 2 * min_segment_bars in final 25% of piece)
    if len(resolved) > 1:
        s_last, e_last, kf_last, km_last = resolved[-1]
        active_last_bars = len(
            {
                max(0, min(n_bars - 1, int(nt.measure) - 1))
                for nt in notes
                if s_last <= max(0, min(n_bars - 1, int(nt.measure) - 1)) < e_last
                and not bool(getattr(nt, "is_grace", False))
            }
        )
        if active_last_bars < 2 * L and s_last >= max(L, int(0.75 * n_bars)):
            tail_notes = [
                nt
                for nt in notes
                if s_last <= max(0, min(n_bars - 1, int(nt.measure) - 1)) < e_last
            ]
            if tail_notes and not _is_clear_coda_key(
                tail_notes,
                kf_last,
                km_last,
                resolved[-2][2],
                strict_short=(active_last_bars < L),
            ):
                prev_s, _, prev_f, prev_m = resolved[-2]
                resolved[-2] = (prev_s, e_last, prev_f, prev_m)
                resolved.pop()

    return resolved


def key_fifths_for_notes(
    notes: Sequence[QuantizedNote],
    key_segments: Sequence[Tuple[int, int, int, str]],
    default_fifths: int = 0,
) -> List[int]:
    """Map each QuantizedNote to its active measure's key signature `fifths`."""
    if not notes:
        return []
    if not key_segments:
        return [int(default_fifths)] * len(notes)
    out: List[int] = []
    for nt in notes:
        b0 = max(0, int(nt.measure) - 1)
        kf = int(key_segments[-1][2])
        for s_b, e_b, seg_f, _ in key_segments:
            if s_b <= b0 < e_b:
                kf = int(seg_f)
                break
        out.append(kf)
    return out


def _key_signature_pc_to_morph(key_fifths: int) -> Tuple[int, ...]:
    """Build a line-of-fifths centered pitch-class -> morph table for a given key signature."""
    # Center on the major tonic's line-of-fifths position (= key_fifths).
    # Choose the 12 contiguous TPCs in [key_fifths - 5, key_fifths + 6].
    # TPC -> pitch class: (7 * tpc) % 12; TPC -> morph: (4 * tpc) % 7.
    pc_to_morph = [0] * 12
    for tpc in range(key_fifths - 5, key_fifths + 7):
        pc = (7 * tpc) % 12
        morph = (4 * tpc) % 7
        pc_to_morph[pc] = morph
    return tuple(pc_to_morph)


def key_signature_pc_to_step_id(key_fifths: int) -> Tuple[int, ...]:
    """Public alias returning line-of-fifths pitch-class -> diatonic step ID (0=C..6=B) table."""
    return _key_signature_pc_to_morph(key_fifths)


def _morph_to_spelling(midi_pitch: int, morph: int) -> Tuple[str, int, int]:
    """Convert `(midi_pitch, morph in 0..6)` to `(step, alter, octave)`."""
    pc = midi_pitch % 12
    nat_pc = _MORPH_TO_NATURAL_PC[morph]
    diff = (pc - nat_pc) % 12
    if diff > 6:
        diff -= 12
    # Clamp rare triple-accidentals back to nearest valid morph
    if abs(diff) > 2:
        # Pick closest natural/single-accidental morph
        for alt_m in range(7):
            d2 = (pc - _MORPH_TO_NATURAL_PC[alt_m]) % 12
            if d2 > 6:
                d2 -= 12
            if abs(d2) <= 1:
                morph = alt_m
                diff = d2
                break
    step = _MORPH_TO_STEP[morph]
    alter = int(diff)
    octave = (midi_pitch - alter) // 12 - 1
    return step, alter, int(octave)


def spell_pitches_ps13(
    pitches: Sequence[int],
    *,
    key_fifths: int = 0,
    note_key_fifths: Optional[Sequence[int]] = None,
    k_pre: int = 10,
    k_post: int = 40,
    key_prior_weight: float = 2.0,
) -> List[Tuple[str, int, int]]:
    """Spell MIDI pitches into `(step, alter, octave)` using Meredith's ps13 algorithm.

    Args:
        pitches: Time-ordered sequence of MIDI pitches.
        key_fifths: Global key signature in [-7, +7], used to initialize tonic morphs
            and provide a light tie-breaking prior when `note_key_fifths` is omitted.
        note_key_fifths: Optional per-note local key signature in [-7, +7]. When provided,
            each contiguous same-key run is spelled independently so context windows and
            neighbor smoothing never bleed across mid-piece key-signature changes.
        k_pre: Context notes before note i (Meredith default: 10).
        k_post: Context notes after note i (Meredith default: 40).
        key_prior_weight: Equivalent count weight for the key signature prior.
    """
    n = len(pitches)
    if n == 0:
        return []

    if note_key_fifths is not None:
        if len(note_key_fifths) != n:
            raise ValueError(f"note_key_fifths length ({len(note_key_fifths)}) != pitches length ({n})")
        first_kf = int(note_key_fifths[0])
        if all(int(kf) == first_kf for kf in note_key_fifths):
            key_fifths = first_kf
        else:
            out: List[Tuple[str, int, int]] = []
            run_start = 0
            while run_start < n:
                run_kf = int(note_key_fifths[run_start])
                run_end = run_start + 1
                while run_end < n and int(note_key_fifths[run_end]) == run_kf:
                    run_end += 1
                out.extend(
                    spell_pitches_ps13(
                        pitches[run_start:run_end],
                        key_fifths=run_kf,
                        k_pre=k_pre,
                        k_post=k_post,
                        key_prior_weight=key_prior_weight,
                    )
                )
                run_start = run_end
            return out

    pcs = np.fromiter((int(p) % 12 for p in pitches), dtype=np.int32, count=n)
    tonic_morph = _key_signature_pc_to_morph(key_fifths)

    # Precompute tonic_assign[t, c] = morph assigned to pitch class c if tonic is t
    tonic_assign = np.empty((12, 12), dtype=np.int32)
    for t in range(12):
        tm = tonic_morph[t]
        for c in range(12):
            tonic_assign[t, c] = (tm + _PS13_MORPH_INT[(c - t) % 12]) % 7

    # Prefix sums of pitch-class counts for O(1) sliding window histogram
    prefix = np.zeros((n + 1, 12), dtype=np.float64)
    for i, c in enumerate(pcs):
        prefix[i + 1] = prefix[i]
        prefix[i + 1, c] += 1.0

    chosen_morphs = np.empty(n, dtype=np.int32)
    for i in range(n):
        lo = max(0, i - k_pre)
        hi = min(n, i + k_post)
        cnt = prefix[hi] - prefix[lo]
        c = int(pcs[i])
        morph_scores = np.zeros(7, dtype=np.float64)
        for t in range(12):
            morph_scores[tonic_assign[t, c]] += cnt[t]
        # Soft global key signature prior (breaks ties and stabilizes sparse passages)
        morph_scores[tonic_morph[c]] += key_prior_weight
        chosen_morphs[i] = int(np.argmax(morph_scores))

    # Pass 2: Meredith-style neighbor / passing-note local consistency pass
    # Fix obvious chromatic neighbor glitches (p_prev == p_next and |p_i - p_prev| == 1):
    # neighbor should have a different letter name than the surrounding notes if it's a diatonic
    # half-step, and passing tones p_prev -> p_i -> p_next moving by 1+1 semitones should stay
    # within <= 1 accidental.
    for i in range(1, n - 1):
        p_prev, p_cur, p_next = int(pitches[i - 1]), int(pitches[i]), int(pitches[i + 1])
        if p_prev == p_next and abs(p_cur - p_prev) == 1:
            m_surr = int(chosen_morphs[i - 1])
            m_cur = int(chosen_morphs[i])
            if m_cur == m_surr:
                # Try adjacent letter name (step up for upper neighbor, down for lower)
                cand_m = (m_surr + (1 if p_cur > p_prev else -1)) % 7
                _, cand_alt, _ = _morph_to_spelling(p_cur, cand_m)
                if abs(cand_alt) <= 1:
                    chosen_morphs[i] = cand_m

    return [_morph_to_spelling(int(pitches[i]), int(chosen_morphs[i])) for i in range(n)]


_STEP_TO_MORPH_ID: Dict[str, int] = {s: idx for idx, s in enumerate(_MORPH_TO_STEP)}


def _morph_to_exact_spelling(midi_pitch: int, morph: int) -> Optional[Tuple[str, int, int]]:
    """Convert `(midi_pitch, morph in 0..6)` to `(step, alter, octave)` if `|alter| <= 2`, else None."""
    pc = int(midi_pitch) % 12
    nat_pc = _MORPH_TO_NATURAL_PC[morph]
    diff = (pc - nat_pc) % 12
    if diff > 6:
        diff -= 12
    if abs(diff) > 2:
        return None
    step = _MORPH_TO_STEP[morph]
    alter = int(diff)
    octave = (int(midi_pitch) - alter) // 12 - 1
    return step, alter, int(octave)


def _minor_leading_tone_spelling(key_fifths: int) -> Tuple[int, str, int]:
    """Return `(pitch_class, step, alter)` for the raised harmonic-minor leading tone `#7`."""
    f = max(-7, min(7, int(key_fifths)))
    tpc = f + 8
    pc = (7 * tpc) % 12
    step = _MORPH_TO_STEP[(4 * tpc) % 7]
    alter = (tpc + 1) // 7
    return pc, step, int(alter)


def resolve_chord_augmented_unison_spellings(
    pitches: Sequence[int],
    spellings: Sequence[Tuple[str, int, int]],
    *,
    key_fifths: int = 0,
    key_mode: str = "major",
    mutable_mask: Optional[Sequence[bool]] = None,
) -> List[Tuple[str, int, int]]:
    """Respell simultaneous augmented unisons (e.g. E5 + E#5) in a chord into minor 2nds.

    Two pitches 1 semitone apart in the same chord sharing `(step, octave)` are respelled to
    adjacent diatonic letter names (e.g. `E5 + F5` or `B4 + C5`), preserving raised
    harmonic-minor leading tones (`#7`, e.g. `F##` in G# minor, `C#` in D minor) in minor
    keys and skipping pitches inside a 3+ note consecutive chromatic cluster.
    """
    n = len(pitches)
    if n < 2:
        return list(spellings)
    if len(spellings) != n:
        raise ValueError(f"spellings length ({len(spellings)}) != pitches length ({n})")
    mut = list(mutable_mask) if mutable_mask is not None else [True] * n
    out = [tuple(sp) for sp in spellings]

    # Identify pitches belonging to >=3-note consecutive chromatic clusters
    uniq_p = sorted({int(p) for p in pitches})
    cluster_pitches: set[int] = set()
    run_start = 0
    while run_start < len(uniq_p):
        run_end = run_start + 1
        while run_end < len(uniq_p) and uniq_p[run_end] == uniq_p[run_end - 1] + 1:
            run_end += 1
        if run_end - run_start >= 3:
            cluster_pitches.update(uniq_p[run_start:run_end])
        run_start = run_end

    ks_alters = _key_sig_alters_dict(key_fifths)
    kf = int(key_fifths)
    lead_sp = _minor_leading_tone_spelling(kf) if str(key_mode or "major") == "minor" else None

    # Check all pairs (i, j) 1 semitone apart sharing identical (step, octave)
    order = sorted(range(n), key=lambda idx: int(pitches[idx]))
    for pos_a in range(n):
        ia = order[pos_a]
        pa = int(pitches[ia])
        if pa in cluster_pitches:
            continue
        for pos_b in range(pos_a + 1, n):
            ib = order[pos_b]
            pb = int(pitches[ib])
            if pb - pa > 1:
                break
            if pb == pa or pb in cluster_pitches:
                continue
            # pb == pa + 1
            sa, aa, oa = out[ia]
            sb, ab, ob = out[ib]
            if sa != sb or oa != ob:
                continue
            if not mut[ia] and not mut[ib]:
                continue

            cur_m = _STEP_TO_MORPH_ID.get(sa)
            if cur_m is None:
                continue

            candidates: List[Tuple[float, int, int, Tuple[str, int, int]]] = []
            for idx_chg, p_chg, target_m, kept_p, kept_step, kept_alt in (
                (ib, pb, (cur_m + 1) % 7, pa, sa, aa),
                (ia, pa, (cur_m - 1) % 7, pb, sb, ab),
            ):
                if not mut[idx_chg]:
                    continue
                cand_sp = _morph_to_exact_spelling(p_chg, target_m)
                if cand_sp is None:
                    continue
                n_step, n_alt, n_oct = cand_sp
                other_pos = {(out[k][0], out[k][2]) for k in range(n) if int(pitches[k]) != p_chg}
                sc = 0.0
                if (n_step, n_oct) in other_pos:
                    sc -= 100.0
                if abs(n_alt) > 1:
                    sc -= 50.0
                sc -= 2.0 * float(abs(n_alt))
                if n_alt == ks_alters[n_step]:
                    sc += 3.0
                if kept_alt == ks_alters[kept_step]:
                    sc += 0.5
                if (kf > 0 and n_alt < 0) or (kf < 0 and n_alt > 0):
                    sc -= 1.5
                if lead_sp is not None and (
                    (p_chg % 12, n_step, n_alt) == lead_sp
                    or (kept_p % 12, kept_step, kept_alt) == lead_sp
                ):
                    sc += 58.0
                candidates.append((sc, idx_chg, p_chg, cand_sp))

            if candidates:
                best_sc, best_idx, best_p, best_sp = max(candidates, key=lambda c: c[0])
                if best_sc > -40.0 or abs(out[best_idx][1]) > 1:
                    for k in range(n):
                        if int(pitches[k]) == best_p and mut[k]:
                            out[k] = best_sp

    return out


def fix_simultaneous_augmented_unisons(
    notes: Sequence[QuantizedNote],
    *,
    default_fifths: int = 0,
    default_mode: str = "major",
    key_segments: Optional[Sequence[Tuple[int, int, int, str]]] = None,
    divisions_per_quarter: int = 24,
) -> int:
    """Post-pass over simultaneous same-voice chords to eliminate augmented unisons (`E5 + E#5 -> E5 + F5`)."""
    if len(notes) < 2:
        return 0

    buckets: Dict[Tuple[int, int, int, int, bool], List[int]] = {}
    for idx, nt in enumerate(notes):
        is_gr = bool(getattr(nt, "is_grace", False))
        on_tick = int(round(float(nt.onset_quarter) * float(divisions_per_quarter)))
        key = (int(nt.measure), int(nt.staff), int(nt.voice), on_tick, is_gr)
        buckets.setdefault(key, []).append(idx)

    changed = 0
    for (meas, _st, _vo, _on_tick, is_gr), raw_idxs in buckets.items():
        if len(raw_idxs) < 2:
            continue
        if is_gr:
            ordered = sorted(raw_idxs, key=lambda i: (float(getattr(notes[i], "onset_sec", 0.0)), int(notes[i].pitch), i))
            clusters: List[List[int]] = []
            for i in ordered:
                t_i = float(getattr(notes[i], "onset_sec", 0.0))
                p_i = int(notes[i].pitch)
                if clusters and abs(t_i - float(getattr(notes[clusters[-1][0]], "onset_sec", 0.0))) <= 0.030 and all(
                    int(notes[k].pitch) != p_i for k in clusters[-1]
                ):
                    clusters[-1].append(i)
                else:
                    clusters.append([i])
        else:
            clusters = [raw_idxs]

        kf = int(default_fifths)
        km = str(default_mode or "major")
        if key_segments:
            b0 = max(0, meas - 1)
            kf = int(key_segments[-1][2])
            km = str(key_segments[-1][3] or "major")
            for s_b, e_b, seg_f, seg_m in key_segments:
                if s_b <= b0 < e_b:
                    kf = int(seg_f)
                    km = str(seg_m or "major")
                    break

        for idxs in clusters:
            if len(idxs) < 2:
                continue
            pitches = [int(notes[i].pitch) for i in idxs]
            spellings = [(str(notes[i].step), int(notes[i].alter), int(notes[i].octave)) for i in idxs]
            resolved = resolve_chord_augmented_unison_spellings(
                pitches,
                spellings,
                key_fifths=kf,
                key_mode=km,
            )
            for i, old_sp, new_sp in zip(idxs, spellings, resolved):
                if new_sp != old_sp:
                    notes[i].step, notes[i].alter, notes[i].octave = new_sp
                    changed += 1
    return changed

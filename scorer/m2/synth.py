"""Layered online expressive performance synthesizer for Milestone 2 training.

Converts clean rational MusicXML score representations (e.g., filtered PDMX scores)
into expressive performance views `(notes, pedals, beats_sec, downbeats_sec, beat_types, time_signatures)`
while preserving exact score-note targets `(onset_q, dur_q, staff, voice)`!

Three independent layers:
  1. Tempo & Rubato Layer: smooth log-IBI trajectory with phrase ritardandi, occasional fermatas,
     and a deliberate heavy tail of 2-3x within-phrase rubato + note-level microtiming & rolled chords.
  2. Articulation & Sustain-Pedal Layer: separates key-held release from acoustic sustain-extended
     release (matching `v0.4.0` `--apply-sustain` targets) without modifying written durations.
  3. Symbolic `v0.4.0` / Phone-Mic Corruption Layer: correlated missed notes, octave/harmonic false
     positives, split notes, onset/velocity jitter, and pedal-edge noise.
"""

from __future__ import annotations

import bisect as _bisect
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import NoteEvent, PedalInterval, TimeSignature


@dataclass(frozen=True)
class ScoreBar:
    start_q: float
    len_q: float
    ts_num: int
    ts_den: int

    @property
    def time_signature(self) -> TimeSignature:
        return TimeSignature(self.ts_num, self.ts_den)

    @property
    def beats_per_bar(self) -> int:
        return self.time_signature.beats_per_bar

    @property
    def quarters_per_beat(self) -> float:
        return self.time_signature.quarters_per_beat


@dataclass(frozen=True)
class ScoreNote:
    onset_q: float
    dur_q: float
    pitch: int
    staff: int  # 1 or 2
    voice: int  # 1+
    ottava_shift: int = 0
    ottava_mask: bool = False


@dataclass
class SynthPerformance:
    notes: List[NoteEvent]
    pedals: List[PedalInterval]
    beats_sec: List[float]
    downbeats_sec: List[float]
    beat_types: List[str]
    time_signatures: List[Tuple[float, TimeSignature, int]]
    offset_semantics: float  # 0.0 = key-held MIDI, 1.0 = sustain-extended acoustic
    # Alignment from each surviving performance note index -> index into source score notes (None for false positives)
    perf_to_score_idx: List[Optional[int]]


_SPURIOUS_SHORT_TS = {(1, 4), (1, 8)}

# TS-conditioned base IBI (seconds/beat) log-normal priors: (median_ibi_sec, log_sigma)
_TS_IBI_PRIOR: Dict[Tuple[int, int], Tuple[float, float]] = {
    (2, 2): (0.82, 0.30),    # Alla breve: slower half-note beat, higher notes/beat than 2/4
    (3, 2): (0.90, 0.30),
    (4, 2): (0.92, 0.28),
    (2, 4): (0.50, 0.34),
    (3, 4): (0.58, 0.40),    # Wide: covers Presto Scherzos (~0.18s) through slow Adagios (~1.6s)
    (4, 4): (0.62, 0.36),
    (3, 8): (0.36, 0.34),    # Faster eighth-note beat than 3/4
    (4, 8): (0.44, 0.32),
    (6, 8): (0.68, 0.34),    # Dotted-quarter beat
    (6, 4): (0.92, 0.30),
    (6, 16): (0.44, 0.30),
    (9, 8): (0.72, 0.34),
    (12, 8): (0.74, 0.34),
    (12, 16): (0.46, 0.30),  # Faster dotted-eighth beat than 12/8
    (24, 16): (0.44, 0.30),
    (5, 4): (0.58, 0.32),
    (5, 8): (0.40, 0.32),
}


def clean_spurious_short_ts_bars(bars: Sequence[ScoreBar]) -> List[ScoreBar]:
    """Filter/merge spurious isolated 1-bar `1/4` and `1/8` MuseScore pickup/coda TS switches."""
    n = len(bars)
    if n <= 1:
        return list(bars)

    cleaned: List[ScoreBar] = []
    for i, bar in enumerate(bars):
        cur_ts = (bar.ts_num, bar.ts_den)
        if cur_ts not in _SPURIOUS_SHORT_TS:
            cleaned.append(bar)
            continue

        prev_ts = (cleaned[-1].ts_num, cleaned[-1].ts_den) if cleaned else None
        next_ts = (bars[i + 1].ts_num, bars[i + 1].ts_den) if (i + 1) < n else None
        is_isolated = (prev_ts != cur_ts) and (next_ts != cur_ts)
        if not is_isolated:
            cleaned.append(bar)
            continue

        if not cleaned and next_ts is not None:
            # Leading 1-bar 1/4 or 1/8 pickup -> relabel to following bar's TS (keep pickup len_q)
            cleaned.append(ScoreBar(bar.start_q, bar.len_q, next_ts[0], next_ts[1]))
        elif cleaned:
            pbar = cleaned[-1]
            p_full_q = pbar.time_signature.quarters_per_bar
            # If previous bar was incomplete and combining completes 1 full bar, merge them back!
            if (pbar.len_q < p_full_q - 1e-3) and abs((pbar.len_q + bar.len_q) - p_full_q) <= 1e-3:
                cleaned[-1] = ScoreBar(pbar.start_q, pbar.len_q + bar.len_q, pbar.ts_num, pbar.ts_den)
            elif i == n - 1:
                # Trailing boundary 1-bar 1/4 or 1/8 coda/partial bar -> relabel to surrounding TS
                cleaned.append(ScoreBar(bar.start_q, bar.len_q, pbar.ts_num, pbar.ts_den))
            else:
                # Preserve genuine interior short-bar time signature changes (e.g., 4/4 -> 1/4 -> 4/4)
                cleaned.append(bar)
        else:
            cleaned.append(bar)
    return cleaned


def _build_score_beat_grid(bars: Sequence[ScoreBar]) -> Tuple[np.ndarray, List[bool], List[Tuple[int, TimeSignature, int]]]:
    """Enumerate all score beats in quarter-note coordinates along with downbeat flags & TS changes."""
    bars = clean_spurious_short_ts_bars(bars)
    beat_qs: List[float] = []
    is_db: List[bool] = []
    ts_changes: List[Tuple[int, TimeSignature, int]] = []  # (beat_idx, ts, bpb)

    prev_ts: Optional[Tuple[int, int]] = None
    for bar in bars:
        ts = bar.time_signature
        qpb = bar.quarters_per_beat
        bpb = bar.beats_per_bar
        # Handle pickup / partial bars cleanly
        n_beats = max(1, int(round(bar.len_q / max(1e-4, qpb))))
        start_idx = len(beat_qs)
        if prev_ts != (bar.ts_num, bar.ts_den):
            ts_changes.append((start_idx, ts, bpb))
            prev_ts = (bar.ts_num, bar.ts_den)
        for k in range(n_beats):
            q = bar.start_q + k * qpb
            if q < bar.start_q + bar.len_q - 1e-4:
                beat_qs.append(float(q))
                # Full bars start with downbeat; pickup bar (bar 0 shorter than full bar) has no downbeat at 0
                is_pickup = (start_idx == 0) and (bar.len_q < ts.quarters_per_bar - 1e-3)
                is_db.append((k == 0) and (not is_pickup))

    if not beat_qs:
        return np.array([0.0, 1.0], dtype=np.float64), [True, False], [(0, TimeSignature(4, 4), 4)]
    return np.asarray(beat_qs, dtype=np.float64), is_db, ts_changes


def extract_rubato_bank(
    beats_list: Sequence[Sequence[float]],
    min_beats: int = 24,
    beat_types_list: Optional[Sequence[Optional[Sequence[str]]]] = None,
) -> List[np.ndarray]:
    """Extract centered real-human `log(IBI / median_IBI)` trajectories from training performances.

    When `beat_types_list` is supplied (parallel to `beats_list`), intervals touching any `"bR"`
    (unreliable/repeat-seam) beat are filtered out so corrupted IBI spikes never enter the bank.
    """
    bank: List[np.ndarray] = []
    if beat_types_list is not None and len(beat_types_list) != len(beats_list):
        raise ValueError(
            f"beat_types_list length ({len(beat_types_list)}) must match beats_list length ({len(beats_list)})"
        )
    for idx, beats in enumerate(beats_list):
        if len(beats) < min_beats:
            continue
        beats_arr = np.asarray(beats, dtype=np.float64)
        ibis = np.diff(beats_arr)
        btypes = beat_types_list[idx] if beat_types_list is not None else None
        if btypes is not None:
            if len(btypes) != len(beats_arr):
                raise ValueError(
                    f"beat_types_list[{idx}] length ({len(btypes)}) must match beats_list[{idx}] length ({len(beats_arr)})"
                )
            rel_beat = np.asarray([str(bt) != "bR" for bt in btypes], dtype=bool)
            valid_ibi = rel_beat[:-1] & rel_beat[1:]
            ibis = ibis[valid_ibi]
            if len(ibis) < max(1, min_beats - 1):
                continue
        ibis = np.clip(ibis, 0.14, 3.0)
        med = float(np.median(ibis))
        if med <= 0.05:
            continue
        rel = np.clip(np.log(ibis / med), -1.4, 1.4).astype(np.float16)
        bank.append(rel)
    return bank


def sample_ts_conditioned_base_ibi(
    primary_ts: Optional[TimeSignature],
    onsets_per_beat: Optional[float],
    rng: np.random.Generator,
) -> float:
    """Sample a plausible base IBI in `[0.16, 2.2]s` conditioned on written TS and score note density."""
    if primary_ts is not None:
        mu_ibi, sigma_ibi = _TS_IBI_PRIOR.get((primary_ts.numerator, primary_ts.denominator), (0.60, 0.36))
    else:
        mu_ibi, sigma_ibi = (0.60, 0.36)

    # Adjust median IBI smoothly by score onset density (dense 2/2 or 32nd-note Adagios -> slower beat;
    # sparse Presto Scherzos -> faster beat!)
    if onsets_per_beat is not None and math.isfinite(onsets_per_beat) and onsets_per_beat > 0.0:
        dens_shift = 0.18 * max(-1.2, min(1.6, math.log2(max(0.5, float(onsets_per_beat)) / 2.5)))
        mu_ibi = mu_ibi * (2.0 ** dens_shift)

    base_ibi = float(np.exp(rng.normal(math.log(max(0.16, mu_ibi)), sigma_ibi)))
    return max(0.16, min(2.2, base_ibi))


def _detect_phrase_cadence_strength(
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    score_notes: Sequence[ScoreNote],
) -> np.ndarray:
    """Estimate per-beat musical phrase/cadence strength in `[0, 1]` from rests, long notes & bass arrivals."""
    n = len(beat_qs)
    cad = np.zeros(n, dtype=np.float64)
    if n < 2:
        return cad

    dqs = np.maximum(1e-4, np.diff(beat_qs))
    dq_full = np.concatenate((dqs, [dqs[-1]]))

    # Subtle 4/8-bar hypermetrical phrase-end baseline
    bar_idx = np.cumsum(np.asarray(is_db, dtype=np.int32))
    for i in range(n - 1):
        if is_db[i + 1] and bar_idx[i] > 0:
            if (bar_idx[i] % 8) == 0:
                cad[i] += 0.35
            elif (bar_idx[i] % 4) == 0:
                cad[i] += 0.22

    if not score_notes:
        return np.clip(cad, 0.0, 1.0)

    q_ons = np.fromiter((sn.onset_q for sn in score_notes), dtype=np.float64, count=len(score_notes))
    q_durs = np.fromiter((max(0.0625, sn.dur_q) for sn in score_notes), dtype=np.float64, count=len(score_notes))
    pits = np.fromiter((sn.pitch for sn in score_notes), dtype=np.int32, count=len(score_notes))
    order = np.argsort(q_ons, kind="mergesort")
    q_ons = q_ons[order]
    q_durs = q_durs[order]
    pits = pits[order]

    bounds_lo = beat_qs - 0.05 * dq_full
    bounds_hi = beat_qs + 0.95 * dq_full
    idx_lo = np.searchsorted(q_ons, bounds_lo, side="left")
    idx_hi = np.searchsorted(q_ons, bounds_hi, side="left")

    bass_pc = np.full(n, -1, dtype=np.int32)
    bass_min = np.full(n, -1, dtype=np.int32)
    has_on = np.zeros(n, dtype=bool)
    max_dur_ratio = np.zeros(n, dtype=np.float64)

    for i in range(n):
        lo = int(idx_lo[i])
        hi = int(idx_hi[i])
        if hi > lo:
            has_on[i] = True
            seg_d = q_durs[lo:hi]
            seg_p = pits[lo:hi]
            max_dur_ratio[i] = float(np.max(seg_d)) / dq_full[i]
            bm = seg_p < 55
            if np.any(bm):
                mp = int(np.min(seg_p[bm]))
                bass_min[i] = mp
                bass_pc[i] = mp % 12

    last_bass_pc = -1
    last_bass_min = -1
    for i in range(n):
        # 1. Pre-rest / breath boundary (beat i has notes, beat i+1 is empty/rest)
        if i + 1 < n and has_on[i] and (not has_on[i + 1]):
            cad[i] += 0.55
        # 2. Long agogic / cadential sustained note
        if max_dur_ratio[i] >= 2.0:
            cad[i] += 0.45 if (i + 1 < n and is_db[i + 1]) else 0.30
        elif max_dur_ratio[i] >= 1.5 and i + 1 < n and is_db[i + 1]:
            cad[i] += 0.25
        # 3. Functional bass V->I or strong downward bass arrival on beat i -> pre-cadence rit on beat i-1
        if bass_pc[i] >= 0:
            if last_bass_pc >= 0 and i > 0:
                desc_fifth = ((last_bass_pc - bass_pc[i]) % 12) == 7
                down_leap = (last_bass_min - bass_min[i]) >= 5
                if is_db[i] and (desc_fifth or down_leap):
                    cad[i - 1] += 0.45 if desc_fifth else 0.25
            last_bass_pc = int(bass_pc[i])
            last_bass_min = int(bass_min[i])

    return np.clip(cad, 0.0, 1.0)


def _tile_rubato_forward_only(
    rubato_bank: Sequence[np.ndarray],
    n: int,
    rng: np.random.Generator,
    crossfade_beats: int = 4,
) -> np.ndarray:
    """Assemble a length-`n` forward-only human log-IBI curve (NEVER time-reversed!)."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    valid_bank = [np.asarray(c, dtype=np.float64).reshape(-1) for c in rubato_bank if len(c) > 0]
    if not valid_bank:
        return np.zeros(n, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    pos = 0
    cf = max(1, int(crossfade_beats))
    n_bank = len(valid_bank)
    while pos < n:
        curve = valid_bank[int(rng.integers(0, n_bank))]
        c_len = len(curve)
        rem = n - pos
        if pos == 0:
            if c_len >= n:
                s_off = int(rng.integers(0, c_len - n + 1))
                out[:] = curve[s_off : s_off + n]
                return out
            take = min(c_len, n)
            out[:take] = curve[:take]
            pos = take
        else:
            # Blend forward segment with a short linear crossfade over the seam (zero mirror-reversal!)
            s_off = int(rng.integers(0, max(1, c_len - min(c_len, rem + cf) + 1))) if c_len > rem + cf else 0
            seg = curve[s_off:]
            # Cap overlap at len(seg) - 1 so `rest` always has >= 1 beat and `pos` strictly advances!
            blend_n = min(cf, pos, max(0, len(seg) - 1))
            if blend_n > 0:
                w = np.linspace(0.0, 1.0, blend_n + 2, dtype=np.float64)[1:-1]
                out[pos - blend_n : pos] = (1.0 - w) * out[pos - blend_n : pos] + w * seg[:blend_n]
            rest = seg[blend_n:]
            take = min(len(rest), n - pos)
            if take > 0:
                out[pos : pos + take] = rest[:take]
                pos += take
            else:
                out[pos] = float(seg[-1])
                pos += 1
    return out


def _sample_rubato_beat_times(
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    rng: np.random.Generator,
    *,
    rubato_regime: Optional[str] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    primary_ts: Optional[TimeSignature] = None,
    onsets_per_beat: Optional[float] = None,
    score_notes: Optional[Sequence[ScoreNote]] = None,
) -> np.ndarray:
    """Sample expressive beat timestamps in seconds (TS+density & cadence-coupled, IBI in `[0.16, 2.2]s`)."""
    n = len(beat_qs)
    base_ibi = sample_ts_conditioned_base_ibi(primary_ts, onsets_per_beat, rng)
    cad = (
        _detect_phrase_cadence_strength(beat_qs, is_db, score_notes)
        if score_notes is not None
        else _detect_phrase_cadence_strength(beat_qs, is_db, ())
    )

    # Progressive 3-beat ritardando envelope ramping smoothly into musical phrase/cadence boundaries
    rit_env = np.zeros(n, dtype=np.float64)
    if n >= 3:
        rit_env += cad
        rit_env[:-1] = np.maximum(rit_env[:-1], 0.62 * cad[1:])
        rit_env[:-2] = np.maximum(rit_env[:-2], 0.28 * cad[2:])
        rit_env[1:] = np.maximum(rit_env[1:], 0.18 * cad[:-1])  # gentle post-cadence recovery
    else:
        rit_env = cad.copy()

    if rubato_bank and len(rubato_bank) > 0 and rubato_regime is None and rng.random() < 0.60:
        # Transplant genuine forward-only human performance log-IBI trajectories (never mirror-reversed!)
        log_mod = _tile_rubato_forward_only(rubato_bank, n, rng, crossfade_beats=4)
        amp_scale = float(rng.uniform(0.75, 1.25))
        cad_rit = float(rng.uniform(0.05, 0.20))
        log_mod = log_mod * amp_scale + cad_rit * rit_env + rng.normal(0.0, 0.014, size=n)
    else:
        if rubato_regime is None:
            r = float(rng.random())
            rubato_regime = "metronomic" if r < 0.35 else ("moderate" if r < 0.70 else "rubato")

        if rubato_regime == "metronomic":
            drift_std = float(rng.uniform(0.015, 0.055))
            phrase_rit = float(rng.uniform(0.03, 0.10))
            jitter_std = float(rng.uniform(0.008, 0.025))
            fermata_prob = 0.002
        elif rubato_regime == "moderate":
            drift_std = float(rng.uniform(0.06, 0.16))
            phrase_rit = float(rng.uniform(0.10, 0.26))
            jitter_std = float(rng.uniform(0.02, 0.05))
            fermata_prob = 0.006
        else:
            drift_std = float(rng.uniform(0.16, 0.38))
            phrase_rit = float(rng.uniform(0.20, 0.48))
            jitter_std = float(rng.uniform(0.04, 0.09))
            fermata_prob = 0.014

        t_idx = np.arange(n, dtype=np.float64)
        log_mod = np.zeros(n, dtype=np.float64)
        for period in (rng.uniform(24.0, 64.0), rng.uniform(10.0, 24.0)):
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = drift_std * rng.uniform(0.4, 1.0)
            log_mod += amp * np.sin(2.0 * math.pi * t_idx / period + phase)

        # Couple ritardandi to actual score phrase/cadence boundaries with per-cadence amplitude variation
        cad_jitter = rng.uniform(0.65, 1.25, size=n)
        log_mod += phrase_rit * rit_env * cad_jitter

        noise = rng.normal(0.0, jitter_std, size=n)
        if n >= 3:
            noise = 0.25 * np.roll(noise, 1) + 0.5 * noise + 0.25 * np.roll(noise, -1)
        log_mod += noise

        fermata = np.zeros(n, dtype=np.float64)
        last_f = -10
        for i in range(4, n - 2):
            p_f = fermata_prob * (3.0 if cad[i] >= 0.45 else 0.5)
            if i - last_f >= 8 and rng.random() < p_f:
                fermata[i] = float(rng.uniform(0.45, 1.05))
                last_f = i
        log_mod += fermata

    # Clamp instantaneous IBI to widened physical bounds [0.16s, 2.2s] (covers Presto 0.18s & Adagio 2.0s)
    ibis = np.clip(base_ibi * np.exp(log_mod), 0.16, 2.2)

    # Integrate beat_qs -> seconds with random leading silence in [0.2, 1.2] s (O(N) vectorized!)
    t0 = float(rng.uniform(0.2, 1.2))
    beats_sec = np.empty(n, dtype=np.float64)
    beats_sec[0] = t0
    if n > 1:
        dqs = np.maximum(1e-4, np.diff(beat_qs))
        ref_dq = max(1e-4, float(np.median(dqs))) if n > 2 else 1.0
        steps = ibis[:-1] * (dqs / ref_dq)
        beats_sec[1:] = t0 + np.cumsum(steps)
    return beats_sec


def _warp_q_array_to_sec(
    qs: np.ndarray,
    beat_qs: np.ndarray,
    beats_sec: np.ndarray,
    *,
    smooth: bool = False,
) -> np.ndarray:
    """Vectorized monotonic warp from quarter-note coordinates to seconds (linear or smooth PCHIP rubato)."""
    if len(beat_qs) < 2:
        return beats_sec[0] + (qs - beat_qs[0]) * 0.5
    if smooth and len(beat_qs) >= 3 and np.all(np.diff(beat_qs) > 1e-6) and np.all(np.diff(beats_sec) > 1e-6):
        from scipy.interpolate import PchipInterpolator

        pchip = PchipInterpolator(beat_qs, beats_sec, extrapolate=False)
        out = pchip(qs)
        nan_m = ~np.isfinite(out)
        if np.any(nan_m):
            out = np.where(nan_m, np.interp(qs, beat_qs, beats_sec), out)
    else:
        out = np.interp(qs, beat_qs, beats_sec)
    lo_mask = qs < beat_qs[0]
    if np.any(lo_mask):
        slope_lo = (beats_sec[1] - beats_sec[0]) / max(1e-4, beat_qs[1] - beat_qs[0])
        out[lo_mask] = beats_sec[0] + (qs[lo_mask] - beat_qs[0]) * slope_lo
    hi_mask = qs > beat_qs[-1]
    if np.any(hi_mask):
        slope_hi = (beats_sec[-1] - beats_sec[-2]) / max(1e-4, beat_qs[-1] - beat_qs[-2])
        out[hi_mask] = beats_sec[-1] + (qs[hi_mask] - beat_qs[-1]) * slope_hi
    return out


def _synthesize_syncopated_pedals(
    q_ons: np.ndarray,
    pitches: np.ndarray,
    t_ons_nom: np.ndarray,
    beat_qs: np.ndarray,
    beats_sec: np.ndarray,
    is_db: Sequence[bool],
    rng: np.random.Generator,
) -> List[PedalInterval]:
    """Synthesize harmony/bass-change-driven syncopated sustain pedaling (`30-70 ms` post-chord reset)."""
    n_b = len(beats_sec)
    if n_b < 2 or len(q_ons) == 0:
        return []

    order = np.argsort(t_ons_nom, kind="mergesort")
    t_s = t_ons_nom[order]
    p_s = pitches[order]

    # Build harmonic slices at beat or half-beat resolution
    use_half_beat = bool(rng.random() < 0.30)
    if use_half_beat and n_b >= 2:
        mids = 0.5 * (beats_sec[:-1] + beats_sec[1:])
        grid_t = np.empty(2 * n_b - 1, dtype=np.float64)
        grid_t[0::2] = beats_sec
        grid_t[1::2] = mids
        grid_db = np.zeros(len(grid_t), dtype=bool)
        grid_db[0::2] = np.asarray(is_db, dtype=bool)
    else:
        grid_t = beats_sec
        grid_db = np.asarray(is_db, dtype=bool)

    n_g = len(grid_t)
    if n_g < 2:
        return []
    g_ibis = np.maximum(0.08, np.diff(grid_t))
    g_ibis = np.concatenate((g_ibis, [g_ibis[-1]]))

    idx_lo = np.searchsorted(t_s, grid_t - 0.05, side="left")
    idx_hi = np.searchsorted(t_s, grid_t + 0.85 * g_ibis, side="left")

    chroma_thresh = float(rng.uniform(0.55, 0.80))
    max_hold_slices = int(rng.choice([2, 3, 4, 6])) * (2 if use_half_beat else 1)

    change_times: List[float] = []
    acc_chroma = np.zeros(12, dtype=np.float64)
    active_bass_pc = -1
    slices_held = 0

    for i in range(n_g):
        lo = int(idx_lo[i])
        hi = int(idx_hi[i])
        if hi <= lo:
            slices_held += 1
            continue

        seg_t = t_s[lo:hi]
        seg_p = p_s[lo:hi]
        cur_chroma = np.zeros(12, dtype=np.float64)
        for p in seg_p:
            cur_chroma[int(p) % 12] += 1.0
        bass_m = seg_p < 55
        cur_bass_pc = int(np.min(seg_p[bass_m])) % 12 if np.any(bass_m) else (int(np.min(seg_p)) % 12)

        # Anchor change time to the actual chord/bass attack timestamp in this slice
        t_anchor = float(seg_t[0])
        if not change_times:
            change_times.append(t_anchor)
            acc_chroma = cur_chroma
            active_bass_pc = cur_bass_pc
            slices_held = 1
            continue

        an = float(np.linalg.norm(acc_chroma))
        cn = float(np.linalg.norm(cur_chroma))
        cos_sim = float(np.dot(acc_chroma, cur_chroma) / (an * cn)) if (an > 1e-4 and cn > 1e-4) else 1.0

        bass_changed = (cur_bass_pc != active_bass_pc) and (np.any(bass_m) or cos_sim < 0.85)
        harmony_changed = cos_sim < chroma_thresh
        max_exceeded = (slices_held >= max_hold_slices) and (bool(grid_db[i]) or slices_held >= max_hold_slices + 2)

        if bass_changed or harmony_changed or max_exceeded:
            if t_anchor > change_times[-1] + 0.14:
                change_times.append(t_anchor)
                acc_chroma = cur_chroma
                active_bass_pc = cur_bass_pc
                slices_held = 1
            else:
                acc_chroma += cur_chroma
                slices_held += 1
        else:
            acc_chroma += 0.5 * cur_chroma
            slices_held += 1

    if len(change_times) < 2:
        return []
    # Add final release anchor bounded by the retained notes' horizon (safe for note-count crops!)
    end_t = float(t_s[-1] + 0.25)
    if end_t > change_times[-1] + 0.12:
        change_times.append(end_t)

    # Convert harmonic change times into syncopated pedal intervals (30-70 ms post-chord reset!)
    pedals: List[PedalInterval] = []
    dry_prob = float(rng.uniform(0.05, 0.22))
    for k in range(len(change_times) - 1):
        if rng.random() < dry_prob:
            continue
        t_c0 = change_times[k]
        t_c1 = change_times[k + 1]
        # Depress pedal 30-70 ms AFTER chord onset (classic syncopated/legato pedaling)
        t_down = t_c0 + float(rng.uniform(0.030, 0.070))
        # Release pedal 5-28 ms AFTER the next chord strikes (clearing the old harmony cleanly)
        t_up = t_c1 + float(rng.uniform(0.005, 0.028))
        if t_up <= 0.0:
            continue
        t_down = max(0.0, t_down)
        if pedals:
            t_down = max(pedals[-1].offset_sec + 0.010, t_down)
        if t_up > t_down + 0.08:
            pedals.append(PedalInterval(t_down, t_up, float(rng.uniform(0.75, 1.0))))
    return pedals


def synthesize_expressive_performance(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    rubato_regime: Optional[str] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    simulate_v040_acoustics: Optional[bool] = None,
    corrupt_transcription: Optional[bool] = None,
    target_window_sec: Optional[float] = None,
    target_window_notes: Optional[int] = None,
    anchor_score_note_idx: Optional[int] = None,
    rubato_aug_config: Optional[Any] = None,
    corruption_config: Optional[Any] = None,
) -> SynthPerformance:
    """Generate one expressive performance view from a clean rational score.

    When `target_window_sec` or `target_window_notes` is set, slices a random contiguous
    window in score space BEFORE note/pedal synthesis (10-16x faster for long PDMX scores!).
    Optional Wave 1C `rubato_aug_config` / `corruption_config` hooks are strictly opt-in
    so default calls remain 100% backward-compatible.
    """
    if rubato_aug_config is not None:
        from .rubato_aug import synthesize_expressive_with_rubato_aug

        return synthesize_expressive_with_rubato_aug(
            bars,
            score_notes,
            rng,
            rubato_aug_config=rubato_aug_config,
            corruption_config=corruption_config,
            rubato_regime=rubato_regime,
            rubato_bank=rubato_bank,
            simulate_v040_acoustics=simulate_v040_acoustics,
            corrupt_transcription=corrupt_transcription,
            target_window_sec=target_window_sec,
            target_window_notes=target_window_notes,
        )

    beat_qs, is_db, ts_changes = _build_score_beat_grid(bars)
    primary_ts = ts_changes[0][1] if ts_changes else TimeSignature(4, 4)
    # Compute distinct score onset density (onsets per beat) for TS+density-conditioned tempo sampling
    if score_notes and len(beat_qs) >= 1:
        uniq_q = len({round(sn.onset_q * 24.0) for sn in score_notes})
        onsets_per_beat: Optional[float] = float(uniq_q) / float(len(beat_qs))
    else:
        onsets_per_beat = None
    beats_sec = _sample_rubato_beat_times(
        beat_qs,
        is_db,
        rng,
        rubato_regime=rubato_regime,
        rubato_bank=rubato_bank,
        primary_ts=primary_ts,
        onsets_per_beat=onsets_per_beat,
        score_notes=score_notes,
    )

    # Optional window-first slicing to avoid synthesizing 80%+ discarded notes on long scores
    q_win_lo = -1e18
    q_win_hi = 1e18
    t_shift = 0.0
    if target_window_sec is not None and len(beats_sec) >= 2:
        total_sec = float(beats_sec[-1])
        win_span = float(target_window_sec) + 2.0
        if total_sec > win_span:
            t_lo_min = 0.0
            t_lo_max = total_sec - win_span
            if anchor_score_note_idx is not None and 0 <= int(anchor_score_note_idx) < len(score_notes):
                anc_q = float(score_notes[int(anchor_score_note_idx)].onset_q)
                anc_t = float(np.interp(anc_q, beat_qs, beats_sec))
                t_lo_min = max(0.0, min(t_lo_max, anc_t - win_span + 0.5))
                t_lo_max = max(t_lo_min, min(total_sec - win_span, anc_t - 0.5))
            t_lo = t_lo_min if t_lo_max <= t_lo_min else float(rng.uniform(t_lo_min, t_lo_max))
            t_hi = t_lo + win_span
            b_lo = max(0, int(np.searchsorted(beats_sec, t_lo)) - 2)
            b_hi = min(len(beats_sec), int(np.searchsorted(beats_sec, t_hi)) + 2)
            if b_hi - b_lo >= 4:
                q_win_lo = float(beat_qs[b_lo]) - 2.0
                q_win_hi = float(beat_qs[b_hi - 1]) + 2.0
                t_shift = max(0.0, t_lo)
                # Preserve active TS at window start
                active_ts = ts_changes[0] if ts_changes else (0, TimeSignature(4, 4), 4)
                for ts_e in ts_changes:
                    if ts_e[0] <= b_lo:
                        active_ts = ts_e
                    else:
                        break
                new_ts = [(0, active_ts[1], active_ts[2])]
                for bi, ts_o, bpb in ts_changes:
                    if b_lo < bi < b_hi:
                        new_ts.append((bi - b_lo, ts_o, bpb))
                ts_changes = new_ts
                beat_qs = beat_qs[b_lo:b_hi]
                beats_sec = beats_sec[b_lo:b_hi] - t_shift
                is_db = is_db[b_lo:b_hi]

    # Occasional amateur hesitation / phrase-end fermata stretch (1.3x-2.2x on 1-2 beats per 30 s, 30% of pieces)
    if len(beats_sec) >= 4 and rng.random() < 0.30:
        ibis = np.diff(beats_sec)
        span_sec = max(1.0, float(beats_sec[-1] - beats_sec[0]))
        n_chunks = max(1, int(round(span_sec / 30.0)))
        n_hes = min(
            sum(int(rng.integers(1, 3)) for _ in range(n_chunks)),
            max(1, (len(ibis) - 1) // 3),
        )
        # Candidate interior beats (preferring beats right before a downbeat ~50% of the time)
        lo_i = 1 if len(ibis) >= 3 else 0
        all_cands = list(range(lo_i, len(ibis)))
        pre_db = [i for i in all_cands if i + 1 < len(is_db) and is_db[i + 1]]
        picked: List[int] = []
        for _ in range(n_hes):
            pool = pre_db if (pre_db and rng.random() < 0.5) else all_cands
            avail = [i for i in pool if all(abs(i - p) >= 3 for p in picked)]
            if not avail:
                avail = [i for i in all_cands if all(abs(i - p) >= 3 for p in picked)]
            if not avail:
                break
            bi = avail[int(rng.integers(0, len(avail)))]
            picked.append(bi)
            factor = float(rng.uniform(1.3, 2.2))
            ibis[bi] = max(ibis[bi], min(3.5, ibis[bi] * factor))
        if picked:
            beats_sec = np.concatenate(([beats_sec[0]], beats_sec[0] + np.cumsum(ibis)))

    # Decide pedal usage & acoustic offset semantics
    use_pedal = bool(rng.random() < 0.58)
    if simulate_v040_acoustics is None:
        simulate_v040_acoustics = bool(rng.random() < 0.35)
    use_custom_corruption = False
    if corruption_config is not None:
        use_custom_corruption = corrupt_transcription is not False
        corrupt_transcription = False
    elif corrupt_transcription is None:
        corrupt_transcription = (
            bool(rng.random() < 0.80) if simulate_v040_acoustics else bool(rng.random() < 0.55)
        )

    # 1. Sample expressive dynamics, articulation, smooth intra-beat rubato, & rolled chords (vectorized!)
    base_vel = float(rng.uniform(52.0, 86.0))
    if (not simulate_v040_acoustics) and rng.random() < 0.20:
        # Crisp / virtuoso staccato regime matching audio-to-midi v0.5.0 --finger-release (~35-90 ms)
        artic_factor = float(rng.uniform(0.18, 0.52))
        min_note_dur = 0.032
    else:
        artic_factor = float(rng.uniform(0.60, 1.03))
        min_note_dur = 0.04
    roll_chords = bool(rng.random() < 0.25)
    swing_ratio = float(rng.uniform(0.54, 0.64)) if (rng.random() < 0.10) else 0.50
    use_smooth_rubato = bool(rng.random() < 0.75)

    valid_idxs = [
        i for i, sn in enumerate(score_notes)
        if 21 <= sn.pitch <= 108 and q_win_lo <= sn.onset_q <= q_win_hi
    ]
    if target_window_notes is not None and len(valid_idxs) > target_window_notes + 64:
        span_n = target_window_notes + 48
        max_s = len(valid_idxs) - span_n
        lo_s, hi_s = 0, max_s
        if anchor_score_note_idx is not None and valid_idxs:
            anc_i = int(anchor_score_note_idx)
            apos = min(len(valid_idxs) - 1, _bisect.bisect_left(valid_idxs, anc_i))
            lo_s = max(0, apos - span_n + 1)
            hi_s = min(max_s, apos)
        s_off = lo_s if lo_s >= hi_s else int(rng.integers(lo_s, hi_s + 1))
        valid_idxs = valid_idxs[s_off : s_off + span_n]

    m_notes = len(valid_idxs)
    if m_notes == 0:
        downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
        beat_types = ["db" if d else "b" for d in is_db]
        time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]
        return SynthPerformance([], [], [float(x) for x in beats_sec], downbeats_sec, beat_types, time_sigs, 1.0 if simulate_v040_acoustics else 0.0, [])

    q_ons = np.array([score_notes[i].onset_q for i in valid_idxs], dtype=np.float64)
    q_durs = np.array([max(0.0625, score_notes[i].dur_q) for i in valid_idxs], dtype=np.float64)
    pitches = np.array([score_notes[i].pitch for i in valid_idxs], dtype=np.int32)
    staffs = np.array([score_notes[i].staff for i in valid_idxs], dtype=np.int32)

    q_ons_eff = q_ons.copy()
    if swing_ratio > 0.505:
        frac = q_ons_eff - np.floor(q_ons_eff)
        sw_mask = np.abs(frac - 0.5) < 0.02
        q_ons_eff[sw_mask] = np.floor(q_ons_eff[sw_mask]) + swing_ratio

    t_ons_nom = _warp_q_array_to_sec(q_ons_eff, beat_qs, beats_sec, smooth=use_smooth_rubato)
    t_offs_written = _warp_q_array_to_sec(q_ons + q_durs, beat_qs, beats_sec, smooth=use_smooth_rubato)

    # 2. Expressive microtiming: RH/LH melody lead, hand asynchrony, and chord rolls
    micro = rng.normal(0.0, 0.007, size=m_notes)
    has_both_staffs = bool(np.any(staffs == 1) and np.any(staffs != 1))
    is_rh = (staffs == 1) if has_both_staffs else (pitches >= 60)
    async_r = float(rng.random())
    if async_r < 0.45:
        # Realistic pianistic melody lead: top RH melody note anticipates accompaniment by 8-28 ms
        mel_lead_base = float(rng.uniform(0.008, 0.028))
        # Smoothly vary melody lead across phrases
        phrase_mod = 0.75 + 0.50 * np.sin(2.0 * math.pi * (t_ons_nom / max(4.0, float(rng.uniform(6.0, 16.0)))))
        # Identify highest pitch at each score onset cluster (within 0.02 q)
        q_key = np.rint(q_ons * 48.0).astype(np.int64)
        max_p_by_q: Dict[int, int] = {}
        for qk, pt in zip(q_key.tolist(), pitches.tolist()):
            prev_p = max_p_by_q.get(qk, -1)
            if pt > prev_p:
                max_p_by_q[qk] = pt
        is_top_mel = np.array(
            [bool(is_rh[k]) and (int(pitches[k]) >= max_p_by_q[int(q_key[k])] - 1) for k in range(m_notes)],
            dtype=bool,
        )
        lead_sign = -1.0 if rng.random() < 0.80 else 1.0  # 80% RH melody anticipation, 20% LH bass lead
        micro += np.where(is_top_mel, lead_sign * mel_lead_base * phrase_mod, 0.0)
        micro += np.where(is_rh & (~is_top_mel), 0.35 * lead_sign * mel_lead_base * phrase_mod, 0.0)
    elif async_r < 0.70:
        # Wider LH/RH hand asynchrony (symmetric around beat center)
        hand_bias = float(rng.uniform(0.014, 0.030)) * (1.0 if rng.random() < 0.5 else -1.0)
        hand_jitter = rng.normal(0.0, 0.005, size=m_notes)
        micro += np.where(is_rh, 0.5 * hand_bias + hand_jitter, -0.5 * hand_bias - hand_jitter)
    else:
        micro -= np.where(is_rh, rng.uniform(0.0, 0.010, size=m_notes), 0.0)
    if roll_chords:
        micro += 0.0012 * (pitches - 60)
    t_ons = t_ons_nom + micro

    raw_durs = np.maximum(
        min_note_dur, (t_offs_written - t_ons_nom) * artic_factor * rng.uniform(0.85, 1.10, size=m_notes)
    )
    t_offs = t_ons + raw_durs

    vels = base_vel + np.where(staffs == 1, 10.0, -4.0) + np.where(pitches < 48, 6.0, 0.0) + rng.normal(0.0, 7.5, size=m_notes)
    # Per-piece metrical velocity accents (ported from sim_v25) with vel_flat_mode so models
    # cannot rely on velocity as a deterministic beat/downbeat shortcut.
    vel_flat_mode = bool(rng.random() < 0.35)
    if not vel_flat_mode and len(beat_qs) >= 1:
        is_db_arr = np.asarray(is_db, dtype=bool)
        if len(beat_qs) == 1:
            note_beat_pos = q_ons - beat_qs[0]
            nearest_b = np.zeros(m_notes, dtype=np.int64)
        else:
            b_idx_arr = np.arange(len(beat_qs), dtype=np.float64)
            note_beat_pos = np.interp(q_ons, beat_qs, b_idx_arr)
            nearest_b = np.clip(np.rint(note_beat_pos).astype(np.int64), 0, len(beat_qs) - 1)
        on_beat_mask = np.abs(note_beat_pos - nearest_b.astype(np.float64)) < 0.12
        on_db_mask = on_beat_mask & is_db_arr[nearest_b]
        db_accent = float(rng.uniform(-2.0, 6.0))
        beat_accent = float(rng.uniform(-1.5, 3.0))
        offbeat_accent = float(rng.uniform(-2.5, 1.0))
        metrical_acc = np.where(on_db_mask, db_accent, np.where(on_beat_mask, beat_accent, offbeat_accent))
        if rng.random() < 0.25:
            off_mask = ~on_beat_mask
            if np.any(off_mask):
                sync_prob = float(rng.uniform(0.15, 0.30))
                sync_mask = off_mask & (rng.random(m_notes) < sync_prob)
                if np.any(sync_mask):
                    metrical_acc = metrical_acc + np.where(sync_mask, rng.uniform(3.0, 9.0, size=m_notes), 0.0)
        vels = vels + metrical_acc
    vel_ints = np.clip(np.rint(vels).astype(np.int32), 1, 127)

    # Discard notes that already ended at or before t=0 (preserve negative onsets for notes still held across t=0!)
    keep_mask = t_offs > 0.0
    if not np.all(keep_mask):
        t_ons = t_ons[keep_mask]
        t_offs = t_offs[keep_mask]
        q_ons = q_ons[keep_mask]
        pitches = pitches[keep_mask]
        vel_ints = vel_ints[keep_mask]
        valid_idxs = [valid_idxs[k] for k in range(m_notes) if keep_mask[k]]
        m_notes = len(valid_idxs)
        if m_notes == 0:
            downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
            beat_types = ["db" if d else "b" for d in is_db]
            time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]
            return SynthPerformance([], [], [float(x) for x in beats_sec], downbeats_sec, beat_types, time_sigs, 1.0 if simulate_v040_acoustics else 0.0, [])

    # 3. Harmony/bass-change-driven syncopated sustain pedaling anchored to actual performed attacks
    pedals: List[PedalInterval] = (
        _synthesize_syncopated_pedals(q_ons, pitches, t_ons, beat_qs, beats_sec, is_db, rng)
        if use_pedal
        else []
    )

    # 3. Vectorized acoustic sustain-pedal extension OR early finger-lift under sustain pedal (O(N log P))
    if simulate_v040_acoustics and pedals:
        ped_on = np.array([p.onset_sec for p in pedals], dtype=np.float64)
        ped_off = np.array([p.offset_sec for p in pedals], dtype=np.float64)
        # For each note offset, find last pedal with onset <= offset + 0.02
        p_idx = np.searchsorted(ped_on, t_offs + 0.02, side="right") - 1
        in_p = (p_idx >= 0) & (t_offs <= ped_off[np.maximum(0, p_idx)])
        t_offs = np.where(in_p, np.maximum(t_offs, ped_off[np.maximum(0, p_idx)]), t_offs)

        # Cap at next onset of same pitch
        order_p = np.lexsort((t_ons, pitches))
        sp_pitches = pitches[order_p]
        sp_ons = t_ons[order_p]
        same_next = sp_pitches[:-1] == sp_pitches[1:]
        if np.any(same_next):
            cur_i = order_p[:-1][same_next]
            cap_v = np.maximum(t_ons[cur_i] + 0.03, sp_ons[1:][same_next] - 0.01)
            t_offs[cur_i] = np.minimum(t_offs[cur_i], cap_v)
    elif (not simulate_v040_acoustics) and pedals and rng.random() < 0.35:
        # Early pianist finger-lift while CC64 sustain pedal holds the string (audio-to-midi v0.5.0 --finger-release)
        ped_on = np.array([p.onset_sec for p in pedals], dtype=np.float64)
        ped_off = np.array([p.offset_sec for p in pedals], dtype=np.float64)
        p_idx = np.searchsorted(ped_on, t_ons + 0.04, side="right") - 1
        in_p = (p_idx >= 0) & (t_ons <= ped_off[np.maximum(0, p_idx)])
        lift_mask = in_p & (rng.random(m_notes) < 0.65)
        if np.any(lift_mask):
            early_d = rng.uniform(0.05, 0.32, size=m_notes)
            t_offs = np.where(lift_mask, np.minimum(t_offs, t_ons + early_d), t_offs)

    # Sort by (onset_sec, pitch)
    ord_idx = np.lexsort((pitches, t_ons))
    perf_notes: List[NoteEvent] = [
        NoteEvent(float(t_ons[k]), float(t_offs[k]), int(pitches[k]), int(vel_ints[k]), f"s{valid_idxs[k]}")
        for k in ord_idx
    ]
    perf_to_score: List[Optional[int]] = [valid_idxs[k] for k in ord_idx]

    # 4. Symbolic transcription-error corruption (simulating v0.4.0 + reverberant phone-mic errors)
    if corrupt_transcription and perf_notes:
        miss_rate = float(rng.uniform(0.005, 0.045))
        ghost_rate = float(rng.uniform(0.003, 0.025))
        split_rate = float(rng.uniform(0.002, 0.015))
        onset_jitter = float(rng.uniform(0.005, 0.018))

        noisy_notes: List[NoteEvent] = []
        noisy_map: List[Optional[int]] = []
        for nt, sidx in zip(perf_notes, perf_to_score):
            # Soft/quiet notes are slightly more likely to be missed
            p_miss = miss_rate * (1.8 if nt.velocity < 45 else 0.8)
            if rng.random() < p_miss:
                continue
            jittered_on = nt.onset_sec + float(rng.normal(0.0, onset_jitter))
            on = max(0.0, jittered_on) if nt.onset_sec >= 0.0 else jittered_on
            off = max(on + 0.03, nt.offset_sec + float(rng.normal(0.0, 0.025)))
            if off <= 0.0:
                continue
            vel = max(1, min(127, int(round(nt.velocity + rng.normal(0.0, 8.0)))))
            noisy_notes.append(NoteEvent(on, off, nt.pitch, vel, nt.note_id))
            noisy_map.append(sidx)

            # Occasional split note
            if on >= 0.0 and (off - on) > 0.35 and rng.random() < split_rate:
                mid = on + (off - on) * float(rng.uniform(0.35, 0.65))
                noisy_notes[-1] = NoteEvent(on, mid - 0.02, nt.pitch, vel, nt.note_id)
                noisy_notes.append(NoteEvent(mid, off, nt.pitch, max(10, vel - 15), f"{nt.note_id}_sp"))
                noisy_map.append(None)

            # Occasional harmonic octave ghost note
            if on >= 0.0 and rng.random() < ghost_rate:
                gp = nt.pitch + int(rng.choice([-12, 12, 19]))
                if 21 <= gp <= 108:
                    g_on = max(0.0, on + float(rng.uniform(-0.02, 0.03)))
                    noisy_notes.append(
                        NoteEvent(g_on, max(g_on + 0.03, g_on + float(rng.uniform(0.08, 0.30))), gp, max(10, vel - 25), f"g_{nt.note_id}")
                    )
                    noisy_map.append(None)

        # Sort by onset_sec keeping alignment map synced
        comb = sorted(zip(noisy_notes, noisy_map), key=lambda pair: (pair[0].onset_sec, pair[0].pitch))
        perf_notes = [c[0] for c in comb]
        perf_to_score = [c[1] for c in comb]

        # Perturb pedal edges slightly or drop occasional pedal intervals (keeping them non-overlapping)
        if pedals:
            clean_peds: List[PedalInterval] = []
            for p in pedals:
                if rng.random() <= 0.06:
                    continue
                min_s = (clean_peds[-1].offset_sec + 0.01) if clean_peds else 0.0
                s_new = max(min_s, p.onset_sec + float(rng.normal(0.0, 0.03)))
                e_new = max(0.05, p.offset_sec + float(rng.normal(0.0, 0.04)))
                if e_new > s_new + 0.05:
                    clean_peds.append(PedalInterval(s_new, e_new, p.value))
            pedals = clean_peds

    downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
    beat_types = ["db" if d else "b" for d in is_db]
    time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]

    perf_out = SynthPerformance(
        notes=perf_notes,
        pedals=pedals,
        beats_sec=[float(x) for x in beats_sec],
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        offset_semantics=1.0 if simulate_v040_acoustics else 0.0,
        perf_to_score_idx=perf_to_score,
    )
    if use_custom_corruption and corruption_config is not None:
        from .rubato_aug import corrupt_performance

        return corrupt_performance(perf_out, rng, config=corruption_config, score_notes=score_notes)
    return perf_out

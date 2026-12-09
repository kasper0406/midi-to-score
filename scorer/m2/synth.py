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

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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


def extract_rubato_bank(beats_list: Sequence[Sequence[float]], min_beats: int = 24) -> List[np.ndarray]:
    """Extract centered real-human `log(IBI / median_IBI)` trajectories from training performances."""
    bank: List[np.ndarray] = []
    for beats in beats_list:
        if len(beats) < min_beats:
            continue
        ibis = np.clip(np.diff(np.asarray(beats, dtype=np.float64)), 0.14, 3.0)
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


def _sample_rubato_beat_times(
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    rng: np.random.Generator,
    *,
    rubato_regime: Optional[str] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    primary_ts: Optional[TimeSignature] = None,
    onsets_per_beat: Optional[float] = None,
) -> np.ndarray:
    """Sample expressive beat timestamps in seconds (TS+density conditioned, IBI in `[0.16, 2.2]s`)."""
    n = len(beat_qs)
    base_ibi = sample_ts_conditioned_base_ibi(primary_ts, onsets_per_beat, rng)

    if rubato_bank and len(rubato_bank) > 0 and rubato_regime is None and rng.random() < 0.60:
        # Transplant a genuine human performance log-IBI trajectory onto this PDMX score!
        curve = rubato_bank[int(rng.integers(0, len(rubato_bank)))].astype(np.float64)
        c_len = len(curve)
        if c_len >= n:
            s_off = int(rng.integers(0, c_len - n + 1))
            log_mod = curve[s_off : s_off + n].copy()
        else:
            # Smoothly tile with alternating mirror reflection so seams stay continuous
            mirrored = np.concatenate([curve, curve[::-1]])
            reps = (n // len(mirrored)) + 2
            tiled = np.tile(mirrored, reps)
            s_off = int(rng.integers(0, len(mirrored)))
            log_mod = tiled[s_off : s_off + n].copy()
        amp_scale = float(rng.uniform(0.75, 1.25))
        log_mod = log_mod * amp_scale + rng.normal(0.0, 0.015, size=n)
    else:
        if rubato_regime is None:
            r = float(rng.random())
            rubato_regime = "metronomic" if r < 0.35 else ("moderate" if r < 0.70 else "rubato")

        if rubato_regime == "metronomic":
            drift_std = float(rng.uniform(0.015, 0.055))
            phrase_rit = float(rng.uniform(0.02, 0.08))
            jitter_std = float(rng.uniform(0.008, 0.025))
            fermata_prob = 0.002
        elif rubato_regime == "moderate":
            drift_std = float(rng.uniform(0.06, 0.16))
            phrase_rit = float(rng.uniform(0.08, 0.22))
            jitter_std = float(rng.uniform(0.02, 0.05))
            fermata_prob = 0.006
        else:
            drift_std = float(rng.uniform(0.16, 0.38))
            phrase_rit = float(rng.uniform(0.18, 0.45))
            jitter_std = float(rng.uniform(0.04, 0.09))
            fermata_prob = 0.014

        t_idx = np.arange(n, dtype=np.float64)
        log_mod = np.zeros(n, dtype=np.float64)
        for period in (rng.uniform(24.0, 64.0), rng.uniform(10.0, 24.0)):
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = drift_std * rng.uniform(0.4, 1.0)
            log_mod += amp * np.sin(2.0 * math.pi * t_idx / period + phase)

        phrase_bars = int(rng.choice([4, 8]))
        bar_idx = np.cumsum(np.asarray(is_db, dtype=np.int32))
        in_phrase_bar = bar_idx % phrase_bars
        near_cadence = (in_phrase_bar == phrase_bars - 1)
        log_mod += np.where(near_cadence, phrase_rit * rng.uniform(0.5, 1.2), 0.0)

        noise = rng.normal(0.0, jitter_std, size=n)
        if n >= 3:
            noise = 0.25 * np.roll(noise, 1) + 0.5 * noise + 0.25 * np.roll(noise, -1)
        log_mod += noise

        fermata = np.zeros(n, dtype=np.float64)
        last_f = -10
        for i in range(4, n - 2):
            if i - last_f >= 8 and rng.random() < fermata_prob:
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


def _warp_q_array_to_sec(qs: np.ndarray, beat_qs: np.ndarray, beats_sec: np.ndarray) -> np.ndarray:
    """Vectorized linear warp from quarter-note coordinates to seconds (with linear edge extrapolation)."""
    if len(beat_qs) < 2:
        return beats_sec[0] + (qs - beat_qs[0]) * 0.5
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
) -> SynthPerformance:
    """Generate one expressive performance view from a clean rational score.

    When `target_window_sec` or `target_window_notes` is set, slices a random contiguous
    window in score space BEFORE note/pedal synthesis (10-16x faster for long PDMX scores!).
    """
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
    )

    # Optional window-first slicing to avoid synthesizing 80%+ discarded notes on long scores
    q_win_lo = -1e18
    q_win_hi = 1e18
    t_shift = 0.0
    if target_window_sec is not None and len(beats_sec) >= 2:
        total_sec = float(beats_sec[-1])
        win_span = float(target_window_sec) + 2.0
        if total_sec > win_span:
            t_lo = float(rng.uniform(0.0, total_sec - win_span))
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
    if corrupt_transcription is None:
        corrupt_transcription = (
            bool(rng.random() < 0.80) if simulate_v040_acoustics else bool(rng.random() < 0.55)
        )

    # 1. Sample diverse sustain pedal intervals NOT locked to barlines (avoids synthetic barline shortcut!)
    pedals: List[PedalInterval] = []
    if use_pedal and len(beats_sec) >= 4:
        step_beats = int(rng.choice([1, 2, 2, 3, 4]))
        start_off = int(rng.integers(0, step_beats))
        for b_start in range(start_off, len(beats_sec) - 1, step_beats):
            b_end = min(len(beats_sec) - 1, b_start + step_beats)
            if b_end <= b_start or rng.random() < 0.25:
                continue
            t_s = float(beats_sec[b_start]) + float(rng.uniform(-0.08, 0.14))
            t_e = float(beats_sec[b_end]) + float(rng.uniform(-0.10, 0.08))
            min_s = (pedals[-1].offset_sec + 0.01) if pedals else 0.0
            seg_s = max(min_s, t_s)
            if t_e > seg_s + 0.08:
                pedals.append(PedalInterval(seg_s, t_e, float(rng.uniform(0.75, 1.0))))

    # 2. Sample expressive dynamics, microtiming, articulation, and rolled chords (vectorized!)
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

    valid_idxs = [
        i for i, sn in enumerate(score_notes)
        if 21 <= sn.pitch <= 108 and q_win_lo <= sn.onset_q <= q_win_hi
    ]
    if target_window_notes is not None and len(valid_idxs) > target_window_notes + 64:
        span_n = target_window_notes + 48
        s_off = int(rng.integers(0, len(valid_idxs) - span_n + 1))
        valid_idxs = valid_idxs[s_off : s_off + span_n]
        # Restrict pedals to the note slice's time span for fast downstream processing
        if valid_idxs:
            q_lo_n = score_notes[valid_idxs[0]].onset_q
            q_hi_n = score_notes[valid_idxs[-1]].onset_q
            t_lo_n = float(_warp_q_array_to_sec(np.array([q_lo_n]), beat_qs, beats_sec)[0]) - 2.0
            t_hi_n = float(_warp_q_array_to_sec(np.array([q_hi_n]), beat_qs, beats_sec)[0]) + 4.0
            pedals = [p for p in pedals if p.offset_sec >= t_lo_n and p.onset_sec <= t_hi_n]

    m_notes = len(valid_idxs)
    if m_notes == 0:
        downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
        beat_types = ["db" if d else "b" for d in is_db]
        time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]
        return SynthPerformance([], pedals, [float(x) for x in beats_sec], downbeats_sec, beat_types, time_sigs, 1.0 if simulate_v040_acoustics else 0.0, [])

    q_ons = np.array([score_notes[i].onset_q for i in valid_idxs], dtype=np.float64)
    q_durs = np.array([max(0.0625, score_notes[i].dur_q) for i in valid_idxs], dtype=np.float64)
    pitches = np.array([score_notes[i].pitch for i in valid_idxs], dtype=np.int32)
    staffs = np.array([score_notes[i].staff for i in valid_idxs], dtype=np.int32)

    q_ons_eff = q_ons.copy()
    if swing_ratio > 0.505:
        frac = q_ons_eff - np.floor(q_ons_eff)
        sw_mask = np.abs(frac - 0.5) < 0.02
        q_ons_eff[sw_mask] = np.floor(q_ons_eff[sw_mask]) + swing_ratio

    t_ons_nom = _warp_q_array_to_sec(q_ons_eff, beat_qs, beats_sec)
    t_offs_written = _warp_q_array_to_sec(q_ons + q_durs, beat_qs, beats_sec)

    micro = rng.normal(0.0, 0.008, size=m_notes)
    if rng.random() < 0.25:
        # Wider LH/RH hand asynchrony on 25% of synthetic pieces (symmetric around beat center)
        has_both_staffs = bool(np.any(staffs == 1) and np.any(staffs != 1))
        is_rh = (staffs == 1) if has_both_staffs else (pitches >= 60)
        hand_bias = float(rng.uniform(0.015, 0.032)) * (1.0 if rng.random() < 0.5 else -1.0)
        hand_jitter = rng.normal(0.0, 0.005, size=m_notes)
        micro += np.where(is_rh, 0.5 * hand_bias + hand_jitter, -0.5 * hand_bias - hand_jitter)
    else:
        micro -= np.where(staffs == 1, rng.uniform(0.0, 0.012, size=m_notes), 0.0)
    if roll_chords:
        micro += 0.0012 * (pitches - 60)
    t_ons = t_ons_nom + micro

    raw_durs = np.maximum(
        min_note_dur, (t_offs_written - t_ons_nom) * artic_factor * rng.uniform(0.85, 1.10, size=m_notes)
    )
    t_offs = t_ons + raw_durs

    vels = base_vel + np.where(staffs == 1, 10.0, -4.0) + np.where(pitches < 48, 6.0, 0.0) + rng.normal(0.0, 7.5, size=m_notes)
    vel_ints = np.clip(np.rint(vels).astype(np.int32), 12, 124)

    # Discard notes that already ended at or before t=0 (preserve negative onsets for notes still held across t=0!)
    keep_mask = t_offs > 0.0
    if not np.all(keep_mask):
        t_ons = t_ons[keep_mask]
        t_offs = t_offs[keep_mask]
        pitches = pitches[keep_mask]
        vel_ints = vel_ints[keep_mask]
        valid_idxs = [valid_idxs[k] for k in range(m_notes) if keep_mask[k]]
        m_notes = len(valid_idxs)
        if m_notes == 0:
            downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
            beat_types = ["db" if d else "b" for d in is_db]
            time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]
            return SynthPerformance([], pedals, [float(x) for x in beats_sec], downbeats_sec, beat_types, time_sigs, 1.0 if simulate_v040_acoustics else 0.0, [])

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

    return SynthPerformance(
        notes=perf_notes,
        pedals=pedals,
        beats_sec=[float(x) for x in beats_sec],
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        offset_semantics=1.0 if simulate_v040_acoustics else 0.0,
        perf_to_score_idx=perf_to_score,
    )

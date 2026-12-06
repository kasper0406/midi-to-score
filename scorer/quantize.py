"""Rhythm quantisation, Viterbi subdivision search, and sustain-pedal-aware note-value estimation."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .types import BeatGrid, NoteEvent, PedalInterval, PedalLine, QuantizedNote

# Divisions per quarter note used throughout quantization and MusicXML export.
# 24 = LCM(1, 2, 3, 4, 6, 8): exact integer representation for binary, dotted, and triplet values down to 32nd.
DIVISIONS_PER_QUARTER: int = 24

# Legal written note durations in quarter-note units
_SIMPLE_DURATIONS_Q: Tuple[float, ...] = (
    0.125,  # 32nd
    0.25,   # 16th
    0.375,  # dotted 16th
    0.5,    # eighth
    0.75,   # dotted eighth
    1.0,    # quarter
    1.5,    # dotted quarter
    2.0,    # half
    3.0,    # dotted half
    4.0,    # whole
)

_TRIPLET_DURATIONS_Q: Tuple[float, ...] = (
    1.0 / 6.0,  # triplet 16th
    1.0 / 3.0,  # triplet eighth
    2.0 / 3.0,  # triplet quarter
)

_SIMPLE_GRIDS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
# Calibrated to MSE scale: exact 32nd-note gain (grid 4 -> 8) is (1/8)^2 = 0.015625,
# exact triplet gain (grid 2 -> 3) is (1/6)^2 = 0.0278, exact 16th gain (2 -> 4) is 0.0625.
_SIMPLE_GRID_COMPLEXITY: Dict[int, float] = {
    1: 0.000,
    2: 0.003,
    4: 0.007,
    3: 0.010,
    6: 0.013,
    8: 0.014,
}

_COMPOUND_GRIDS: Tuple[int, ...] = (1, 3, 6)
_COMPOUND_GRID_COMPLEXITY: Dict[int, float] = {
    1: 0.000,
    3: 0.004,
    6: 0.010,
}


def _offset_is_under_pedal(offset_sec: float, pedals: Sequence[PedalInterval], tol: float = 0.07) -> bool:
    for p in pedals:
        if p.onset_sec - tol <= offset_sec <= p.offset_sec + tol:
            return True
    return False


def _choose_subdivisions_per_beat(
    beat_fractions: Dict[int, List[float]],
    num_beats: int,
    *,
    is_compound: bool,
    switch_penalty: float = 0.009,
) -> List[int]:
    """Select the simplest subdivision grid per beat using Viterbi DP."""
    grids = _COMPOUND_GRIDS if is_compound else _SIMPLE_GRIDS
    comp = _COMPOUND_GRID_COMPLEXITY if is_compound else _SIMPLE_GRID_COMPLEXITY
    g_count = len(grids)

    if num_beats <= 0:
        return []

    def is_ternary(g: int) -> bool:
        return g in (3, 6)

    dp = np.full((num_beats, g_count), 1e18, dtype=np.float64)
    back = np.zeros((num_beats, g_count), dtype=np.int32)

    for b in range(num_beats):
        fracs = beat_fractions.get(b, [])
        for gi, g in enumerate(grids):
            if fracs:
                err = sum((u - round(u * g) / g) ** 2 for u in fracs) / len(fracs)
            else:
                err = 0.0
            emit = err + comp[g]
            if b == 0:
                dp[0, gi] = emit
            else:
                best_val = 1e18
                best_p = 0
                for pgi, pg in enumerate(grids):
                    # Penalize switching between binary and ternary subdivision classes
                    sw = 0.0 if pg == g else (switch_penalty * 1.5 if is_ternary(pg) != is_ternary(g) else switch_penalty * 0.35)
                    val = dp[b - 1, pgi] + emit + sw
                    if val < best_val:
                        best_val = val
                        best_p = pgi
                dp[b, gi] = best_val
                back[b, gi] = best_p

    chosen_idx = [0] * num_beats
    chosen_idx[-1] = int(np.argmin(dp[-1]))
    for b in range(num_beats - 1, 0, -1):
        chosen_idx[b - 1] = int(back[b, chosen_idx[b]])
    return [grids[i] for i in chosen_idx]


def _snap_duration_quarter(
    target_q: float,
    *,
    allow_triplets: bool,
    max_q: float,
) -> float:
    """Snap a positive quarter-note duration to the closest legal musical duration."""
    cands = list(_SIMPLE_DURATIONS_Q)
    if allow_triplets:
        cands.extend(_TRIPLET_DURATIONS_Q)
    cands = [d for d in cands if d <= max(max_q + 1e-4, 0.125)]
    if not cands:
        cands = [0.125]
    t = max(0.08, target_q)
    # Prefer simpler (non-dotted, non-triplet) durations slightly on close ties
    best_d = cands[0]
    best_cost = 1e18
    for d in cands:
        log_err = abs(math.log(t / d))
        simplicity = 0.0
        if d in _TRIPLET_DURATIONS_Q:
            simplicity = 0.06
        elif d in (0.375, 0.75, 1.5, 3.0):
            simplicity = 0.03
        cost = log_err + simplicity
        if cost < best_cost:
            best_cost = cost
            best_d = d
    return float(best_d)


def simplify_pedals(
    pedals: Sequence[PedalInterval],
    beat_grid: BeatGrid,
    *,
    min_duration_sec: float = 0.08,
    merge_gap_sec: float = 0.12,
) -> List[PedalLine]:
    """Merge short pedal gaps, drop blips, and quantize pedal lines onto the beat grid."""
    if not pedals:
        return []
    ordered = sorted(
        (p for p in pedals if p.offset_sec > p.onset_sec),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )
    if not ordered:
        return []

    merged: List[Tuple[float, float]] = [(ordered[0].onset_sec, ordered[0].offset_sec)]
    for p in ordered[1:]:
        prev_on, prev_off = merged[-1]
        if p.onset_sec - prev_off <= merge_gap_sec:
            merged[-1] = (prev_on, max(prev_off, p.offset_sec))
        else:
            merged.append((p.onset_sec, p.offset_sec))

    qpb = beat_grid.time_signature.quarters_per_beat
    has_b2q = callable(getattr(beat_grid, "beat_to_quarter", None))
    snapped: List[Tuple[float, float]] = []
    for on_s, off_s in merged:
        if off_s - on_s < min_duration_sec:
            continue
        raw_on_b = beat_grid.sec_to_beat(on_s)
        raw_off_b = beat_grid.sec_to_beat(off_s)
        if raw_off_b - raw_on_b < 0.25:
            continue
        on_b = max(0.0, round(raw_on_b * 2.0) / 2.0)
        off_b = round(raw_off_b * 2.0) / 2.0
        if off_b - on_b < 0.25:
            continue
        snapped.append((float(on_b), float(off_b)))

    snapped.sort(key=lambda x: (x[0], x[1]))
    norm_beats: List[Tuple[float, float]] = []
    for on_b, off_b in snapped:
        if norm_beats and on_b <= norm_beats[-1][1] + 1e-6:
            norm_beats[-1] = (norm_beats[-1][0], max(norm_beats[-1][1], off_b))
        else:
            norm_beats.append((on_b, off_b))

    lines: List[PedalLine] = []
    for on_b, off_b in norm_beats:
        on_q = float(beat_grid.beat_to_quarter(on_b)) if has_b2q else float(on_b * qpb)
        off_q = float(beat_grid.beat_to_quarter(off_b)) if has_b2q else float(off_b * qpb)
        if off_q <= on_q + 1e-6:
            continue
        lines.append(
            PedalLine(
                onset_beat=float(on_b),
                offset_beat=float(off_b),
                onset_quarter=on_q,
                offset_quarter=off_q,
            )
        )
    return lines


def quantize_notes(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beat_grid: BeatGrid,
    staves: Sequence[int],
    *,
    chord_tol_sec: float = 0.035,
    chord_tol_beats: float = 0.075,
) -> List[QuantizedNote]:
    """Quantize note onsets and sustain-pedal-aware durations onto the estimated beat grid."""
    n = len(notes)
    if n == 0:
        return []

    ts = beat_grid.time_signature
    bpb = ts.beats_per_bar
    qpb = ts.quarters_per_beat
    pickup = beat_grid.pickup_beats
    max_bar_q = ts.quarters_per_bar

    # 1. Convert all note onsets/offsets to continuous beat coordinates
    raw_on_b = [beat_grid.sec_to_beat(nt.onset_sec) for nt in notes]
    raw_off_b = [beat_grid.sec_to_beat(nt.offset_sec) for nt in notes]

    # Shift negative pre-beat0 notes softly to beat 0 (preserve ordering)
    min_b = min(raw_on_b)
    beat_offset = 0.0
    if min_b < -0.25:
        # Rare case where notes precede first tracked beat substantially
        beat_offset = -math.floor(min_b)

    adj_on_b = [max(0.0, b + beat_offset) for b in raw_on_b]
    adj_off_b = [max(adj_on_b[i] + 0.05, raw_off_b[i] + beat_offset) for i in range(n)]

    # 2. Cluster near-simultaneous attacks so chords quantize together cleanly
    order = sorted(range(n), key=lambda i: (notes[i].onset_sec, notes[i].pitch))
    clusters: List[List[int]] = [[order[0]]]
    anchor_sec = notes[order[0]].onset_sec
    anchor_b = adj_on_b[order[0]]
    for idx in order[1:]:
        if (notes[idx].onset_sec - anchor_sec <= chord_tol_sec) or (
            adj_on_b[idx] - anchor_b <= chord_tol_beats and notes[idx].onset_sec - anchor_sec <= 0.065
        ):
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
            anchor_sec = notes[idx].onset_sec
            anchor_b = adj_on_b[idx]

    # Cluster onset beat = velocity-weighted mean beat
    cluster_on_b: List[float] = []
    for cl in clusters:
        w = [max(1.0, float(notes[i].velocity)) for i in cl]
        wsum = sum(w)
        cb = sum(wi * adj_on_b[i] for wi, i in zip(w, cl)) / wsum
        cluster_on_b.append(cb)

    # 3. Viterbi per-beat subdivision search
    max_beat_idx = int(math.floor(max(cluster_on_b))) + 2
    beat_fracs: Dict[int, List[float]] = defaultdict(list)
    for cb in cluster_on_b:
        bi = int(math.floor(cb))
        frac = cb - bi
        # Include non-zero interior fractions (down to 32nd-note = 0.125, keeping tiny jitter near 0/1 out)
        if 0.04 < frac < 0.96:
            beat_fracs[bi].append(frac)

    subdiv_per_beat = _choose_subdivisions_per_beat(
        beat_fracs,
        max_beat_idx,
        is_compound=ts.is_compound,
    )

    # Snap each cluster onset onto its beat's chosen subdivision grid
    note_q_on_b = [0.0] * n
    note_subdiv = [1] * n
    for cl, cb in zip(clusters, cluster_on_b):
        bi = max(0, min(len(subdiv_per_beat) - 1, int(math.floor(cb))))
        g = subdiv_per_beat[bi]
        frac = cb - bi
        snapped = bi + round(frac * g) / g
        for idx in cl:
            note_q_on_b[idx] = float(snapped)
            note_subdiv[idx] = int(g)

    # 4. Precompute next onset of same pitch and next distinct cluster onset in same staff
    by_pitch: Dict[int, List[int]] = defaultdict(list)
    by_staff: Dict[int, List[int]] = defaultdict(list)
    for idx in order:
        by_pitch[notes[idx].pitch].append(idx)
        by_staff[staves[idx]].append(idx)

    next_same_pitch_b: Dict[int, float] = {}
    for p_idxs in by_pitch.values():
        p_idxs.sort(key=lambda i: (note_q_on_b[i], notes[i].onset_sec))
        for k in range(len(p_idxs) - 1):
            cur_i = p_idxs[k]
            nxt_i = p_idxs[k + 1]
            if note_q_on_b[nxt_i] > note_q_on_b[cur_i] + 1e-4:
                next_same_pitch_b[cur_i] = note_q_on_b[nxt_i]

    # Distinct onset timeline per staff (and bass-only timeline for staff 2 anchor detection)
    next_same_staff_b: Dict[int, float] = {}
    next_bass_b: Dict[int, float] = {}
    for st, s_idxs in by_staff.items():
        # Group by quantized onset
        onset_groups: Dict[int, List[int]] = defaultdict(list)
        for i in s_idxs:
            onset_groups[int(round(note_q_on_b[i] * 48))].append(i)
        sorted_keys = sorted(onset_groups.keys())
        sorted_beats = [k / 48.0 for k in sorted_keys]
        for pos, k in enumerate(sorted_keys):
            nxt_b = sorted_beats[pos + 1] if pos + 1 < len(sorted_keys) else None
            for i in onset_groups[k]:
                if nxt_b is not None:
                    next_same_staff_b[i] = nxt_b
        if st == 2:
            # Also track next low bass attack (pitch <= 52)
            bass_events = sorted(
                ((note_q_on_b[i], i) for i in s_idxs if notes[i].pitch <= 52),
                key=lambda x: x[0],
            )
            for pos, (b_val, i) in enumerate(bass_events):
                for nxt_b, _j in bass_events[pos + 1 :]:
                    if nxt_b > b_val + 0.12:
                        next_bass_b[i] = nxt_b
                        break

    # 5. Quantize durations (with sustain-pedal awareness!) and assign measure coordinates
    qnotes: List[QuantizedNote] = []
    for i in order:
        nt = notes[i]
        q_on_b = note_q_on_b[i]
        g = note_subdiv[i]
        under_ped = _offset_is_under_pedal(nt.offset_sec, pedals)

        raw_dur_q = max(0.06, (adj_off_b[i] - adj_on_b[i]) * qpb)
        # Upper bound from next attack of exact same pitch
        same_pitch_cap_q = (
            max(0.125, (next_same_pitch_b[i] - q_on_b) * qpb)
            if i in next_same_pitch_b
            else max_bar_q * 2.0
        )

        ioi_staff_q = (
            max(0.125, (next_same_staff_b[i] - q_on_b) * qpb)
            if i in next_same_staff_b
            else None
        )

        if not under_ped:
            target_q = min(raw_dur_q, same_pitch_cap_q)
            # If note is played slightly detached/legato near the next same-staff attack, snap softly toward IOI
            if ioi_staff_q is not None and 0.65 * ioi_staff_q <= target_q <= 1.15 * ioi_staff_q:
                target_q = 0.5 * target_q + 0.5 * ioi_staff_q
        else:
            # Under sustain pedal, raw offset is the pedal release, not the written value!
            # Keep raw_dur_q only as a soft upper bound and rely primarily on same-staff IOI
            # (or bass-to-bass IOI for low bass anchor notes).
            if staves[i] == 2 and nt.pitch <= 52 and i in next_bass_b:
                bass_ioi_q = max(0.25, (next_bass_b[i] - q_on_b) * qpb)
                target_q = min(raw_dur_q, same_pitch_cap_q, bass_ioi_q, max_bar_q)
            elif ioi_staff_q is not None:
                target_q = min(raw_dur_q, same_pitch_cap_q, ioi_staff_q)
            else:
                target_q = min(raw_dur_q, same_pitch_cap_q, max_bar_q)

        allow_trip = (g in (3, 6)) and (not ts.is_compound)
        q_dur_q = _snap_duration_quarter(
            target_q,
            allow_triplets=allow_trip,
            max_q=min(same_pitch_cap_q, max_bar_q * 2.0),
        )
        q_dur_b = q_dur_q / qpb
        q_on_q = q_on_b * qpb

        # Measure and beat-in-measure placement
        # Shift by beat_offset = 0 normally; pickup beats sit in measure 0.
        if pickup > 0 and q_on_b < pickup - 1e-5:
            measure = 0
            beat_in_m = q_on_b
        else:
            rel_b = q_on_b - pickup
            measure = 1 + int(math.floor((rel_b + 1e-5) / bpb))
            beat_in_m = max(0.0, rel_b - (measure - 1) * bpb)

        qnotes.append(
            QuantizedNote(
                note_id=nt.note_id,
                pitch=nt.pitch,
                onset_sec=nt.onset_sec,
                offset_sec=nt.offset_sec,
                velocity=nt.velocity,
                onset_beat=float(q_on_b),
                duration_beat=float(q_dur_b),
                onset_quarter=float(q_on_q),
                duration_quarter=float(q_dur_q),
                measure=int(measure),
                beat_in_measure=float(beat_in_m),
                subdivision=int(g),
                staff=int(staves[i]),
                voice=1,
                under_pedal=under_ped,
            )
        )

    return qnotes

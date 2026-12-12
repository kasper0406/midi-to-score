"""Non-destructive score simplification and learner-mode presets ("clean" and "easy").

Pure transforms over `ScoreResult` returning a fresh `ScoreResult` without mutating
inputs or altering `beat_grid`, `key_fifths`, `key_mode`, `pedal_lines`, or `metadata`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .ottava import clone_note_ottava_probs, resolve_note_ottava_probs
from .quantize import DIVISIONS_PER_QUARTER
from .types import QuantizedNote, ScoreResult

__all__ = [
    "SIMPLIFY_CLEAN_CONFIG",
    "SIMPLIFY_EASY_CONFIG",
    "SIMPLIFY_PRESETS",
    "SimplifyConfig",
    "get_simplify_config",
    "simplify_score_result",
]


@dataclass(frozen=True)
class SimplifyConfig:
    """Configuration for deterministic learner/cleaning score simplification."""

    mode: str = "clean"
    # Ghost / bleed note filtering
    drop_ghost_notes: bool = True
    ghost_min_abs_vel: int = 22
    ghost_max_abs_vel: Optional[int] = 60
    ghost_percentile: float = 15.0
    ghost_vel_contrast: int = 18
    ghost_window_sec: float = 0.25
    ghost_max_dur_quarter: float = 0.25
    ghost_max_dur_sec: float = 0.14
    # Chord density & hand-span capping
    cap_chords: bool = True
    max_rh_chord_notes: int = 4
    max_lh_chord_notes: int = 4
    max_hand_span_semitones: Optional[int] = None
    # Per-staff voice capping
    max_voices_per_staff: int = 2


SIMPLIFY_CLEAN_CONFIG = SimplifyConfig(
    mode="clean",
    drop_ghost_notes=True,
    cap_chords=True,
    max_rh_chord_notes=4,
    max_lh_chord_notes=4,
    max_hand_span_semitones=None,
    max_voices_per_staff=2,
)

SIMPLIFY_EASY_CONFIG = SimplifyConfig(
    mode="easy",
    drop_ghost_notes=True,
    cap_chords=True,
    max_rh_chord_notes=3,
    max_lh_chord_notes=2,
    max_hand_span_semitones=12,
    max_voices_per_staff=1,
)

SIMPLIFY_PRESETS: Dict[str, SimplifyConfig] = {
    "clean": SIMPLIFY_CLEAN_CONFIG,
    "easy": SIMPLIFY_EASY_CONFIG,
}


def get_simplify_config(mode: str) -> SimplifyConfig:
    """Return the named `SimplifyConfig` preset (`'clean'` or `'easy'`)."""
    if not isinstance(mode, str):
        raise ValueError(f"Unsupported simplify mode: {mode!r}; expected 'clean' or 'easy'.")
    key = mode.strip().lower()
    if key not in SIMPLIFY_PRESETS:
        raise ValueError(f"Unsupported simplify mode: {mode!r}; expected 'clean' or 'easy'.")
    return SIMPLIFY_PRESETS[key]


def _clean_float(val: float) -> float:
    v = float(val)
    return 0.0 if v == 0.0 else v


def _percentile_linear(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    p = max(0.0, min(100.0, float(pct))) / 100.0
    pos = p * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _onset_tick(qn: QuantizedNote) -> int:
    return max(0, int(round(float(qn.onset_quarter) * DIVISIONS_PER_QUARTER)))


def _dur_tick(qn: QuantizedNote) -> int:
    return max(1, int(round(float(qn.duration_quarter) * DIVISIONS_PER_QUARTER)))


def _beat_bucket_key(qn: QuantizedNote) -> Tuple[int, int, int]:
    return (
        int(qn.staff),
        int(qn.measure),
        int(math.floor(max(0.0, float(qn.beat_in_measure)) + 1e-6)),
    )


def _recompute_duration_beat(
    qn: QuantizedNote,
    new_dur_q: float,
    beat_grid: Optional[object],
) -> float:
    q2b = getattr(beat_grid, "quarter_to_beat", None) if beat_grid is not None else None
    if callable(q2b):
        end_b = float(q2b(float(qn.onset_quarter) + new_dur_q))
        start_b = float(q2b(float(qn.onset_quarter)))
        return _clean_float(max(1e-4, end_b - start_b))
    old_dur_q = float(qn.duration_quarter)
    if old_dur_q > 1e-6 and float(qn.duration_beat) > 1e-6:
        qpb = old_dur_q / float(qn.duration_beat)
        return _clean_float(max(1e-4, new_dur_q / qpb))
    return _clean_float(new_dur_q)


def _filter_ghost_notes(
    items: Sequence[Tuple[int, QuantizedNote]],
    cfg: SimplifyConfig,
) -> List[Tuple[int, QuantizedNote]]:
    if not items or not cfg.drop_ghost_notes:
        return list(items)

    p_vel = _percentile_linear([float(qn.velocity) for _, qn in items], cfg.ghost_percentile)
    vel_thresh = max(float(cfg.ghost_min_abs_vel), p_vel)
    if cfg.ghost_max_abs_vel is not None:
        vel_thresh = min(float(cfg.ghost_max_abs_vel), vel_thresh)

    beat_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
    onset_max_pitch: Dict[int, int] = {}
    onset_min_pitch: Dict[int, int] = {}
    staff_onset_max: Dict[Tuple[int, int], int] = {}
    staff_onset_min: Dict[Tuple[int, int], int] = {}

    for _idx, qn in items:
        beat_counts[_beat_bucket_key(qn)] += 1
        tk = _onset_tick(qn)
        p = int(qn.pitch)
        if tk not in onset_max_pitch or p > onset_max_pitch[tk]:
            onset_max_pitch[tk] = p
        if tk not in onset_min_pitch or p < onset_min_pitch[tk]:
            onset_min_pitch[tk] = p
        st_k = (int(qn.staff), tk)
        if st_k not in staff_onset_max or p > staff_onset_max[st_k]:
            staff_onset_max[st_k] = p
        if st_k not in staff_onset_min or p < staff_onset_min[st_k]:
            staff_onset_min[st_k] = p

    # Sort by onset_sec for linear-time +/- ghost_window_sec neighborhood velocity scan
    by_time = sorted(
        range(len(items)),
        key=lambda pos: (float(items[pos][1].onset_sec), int(items[pos][1].pitch), items[pos][0]),
    )
    nearby_max_vel: List[int] = [0] * len(items)
    has_neighbor: List[bool] = [False] * len(items)
    win = float(cfg.ghost_window_sec)
    n_len = len(by_time)
    for k in range(n_len):
        pos_i = by_time[k]
        t_i = float(items[pos_i][1].onset_sec)
        best_v = -1
        found = False
        # Scan left
        l_ptr = k - 1
        while l_ptr >= 0:
            pos_j = by_time[l_ptr]
            if t_i - float(items[pos_j][1].onset_sec) > win:
                break
            found = True
            vj = int(items[pos_j][1].velocity)
            if vj > best_v:
                best_v = vj
            l_ptr -= 1
        # Scan right
        r_ptr = k + 1
        while r_ptr < n_len:
            pos_j = by_time[r_ptr]
            if float(items[pos_j][1].onset_sec) - t_i > win:
                break
            found = True
            vj = int(items[pos_j][1].velocity)
            if vj > best_v:
                best_v = vj
            r_ptr += 1
        nearby_max_vel[pos_i] = best_v
        has_neighbor[pos_i] = found

    # Evaluate quietest candidates first deterministically
    eval_order = sorted(
        range(len(items)),
        key=lambda pos: (
            int(items[pos][1].velocity),
            float(items[pos][1].onset_sec),
            int(items[pos][1].pitch),
            items[pos][0],
        ),
    )
    drop_flags = [False] * len(items)
    for pos in eval_order:
        _orig_idx, qn = items[pos]
        if not has_neighbor[pos]:
            continue
        vel = int(qn.velocity)
        if float(vel) >= vel_thresh:
            continue
        if (nearby_max_vel[pos] - vel) < int(cfg.ghost_vel_contrast):
            continue
        dur_sec = max(0.0, float(qn.offset_sec) - float(qn.onset_sec))
        if float(qn.duration_quarter) > float(cfg.ghost_max_dur_quarter) + 1e-6:
            continue
        if dur_sec > float(cfg.ghost_max_dur_sec) + 1e-6:
            continue

        # Protection 1: sole note on this staff in this beat
        bk = _beat_bucket_key(qn)
        if beat_counts[bk] <= 1:
            continue

        # Protection 2: top melody pitch or lowest bass pitch at this onset
        tk = _onset_tick(qn)
        p = int(qn.pitch)
        if p == onset_max_pitch[tk] or p == onset_min_pitch[tk]:
            continue
        if int(qn.staff) == 1 and p == staff_onset_max[(1, tk)]:
            continue
        if int(qn.staff) == 2 and p == staff_onset_min[(2, tk)]:
            continue

        drop_flags[pos] = True
        beat_counts[bk] -= 1

    return [items[pos] for pos in range(len(items)) if not drop_flags[pos]]


def _harmonic_tone_score(
    cand: QuantizedNote,
    orig_idx: int,
    *,
    anchor: QuantizedNote,
    selected_pcs: set[int],
    ref_bass_pitch: int,
    rh_solo: bool,
    staff: int,
) -> Tuple[float, int, int]:
    novel_pc = 10.0 if (int(cand.pitch) % 12) not in selected_pcs else 0.0
    rel = (int(cand.pitch) - int(ref_bass_pitch)) % 12
    if rel in (3, 4):
        func_w = 3.0
    elif rel in (10, 11):
        func_w = 2.5
    elif rel == 7:
        func_w = 2.0
    elif rel == 0:
        func_w = 2.2 if rh_solo else 1.4
    elif rel in (5, 8):
        func_w = 1.5
    elif rel in (2, 9):
        func_w = 1.2
    else:
        func_w = 1.0

    dur_w = 0.5 * min(float(cand.duration_quarter), 4.0)
    vel_w = 0.3 * (float(cand.velocity) / 127.0)
    span_pen = -0.02 * float(abs(int(anchor.pitch) - int(cand.pitch)))
    total = novel_pc + func_w + dur_w + vel_w + span_pen
    pitch_tie = int(cand.pitch) if staff == 1 else -int(cand.pitch)
    return (total, pitch_tie, -orig_idx)


def _clone_meta_val(val: object) -> object:
    """Recursively copy nested mutable metadata containers while preserving custom objects."""
    if isinstance(val, dict):
        return {k: _clone_meta_val(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_meta_val(x) for x in val]
    if isinstance(val, set):
        return {_clone_meta_val(x) for x in val}
    if isinstance(val, tuple):
        return tuple(_clone_meta_val(x) for x in val)
    return val


def _cap_chords(
    items: Sequence[Tuple[int, QuantizedNote]],
    cfg: SimplifyConfig,
    beat_grid: Optional[object] = None,
) -> List[Tuple[int, QuantizedNote]]:
    if not items or not cfg.cap_chords:
        return list(items)

    grace_items: List[Tuple[int, QuantizedNote]] = []
    buckets: Dict[Tuple[int, int], List[Tuple[int, QuantizedNote]]] = defaultdict(list)
    global_bass_by_tick: Dict[int, int] = {}
    has_lh_by_tick: Dict[int, bool] = defaultdict(bool)

    for item in items:
        _idx, qn = item
        if getattr(qn, "is_grace", False):
            grace_items.append(item)
            continue
        tk = _onset_tick(qn)
        st = int(qn.staff)
        buckets[(st, tk)].append(item)
        p = int(qn.pitch)
        if tk not in global_bass_by_tick or p < global_bass_by_tick[tk]:
            global_bass_by_tick[tk] = p
        if st == 2:
            has_lh_by_tick[tk] = True

    kept_by_idx: Dict[int, QuantizedNote] = {idx: qn for idx, qn in grace_items}
    max_span = cfg.max_hand_span_semitones
    max_v = max(1, int(cfg.max_voices_per_staff))
    enforce_held_cap = max_v >= 2

    # Group buckets by staff and iterate in strictly ascending onset tick
    by_staff_ticks: Dict[int, List[Tuple[int, List[Tuple[int, QuantizedNote]]]]] = defaultdict(list)
    for (staff, tk), group in sorted(buckets.items()):
        by_staff_ticks[staff].append((tk, group))

    for staff, staff_buckets in sorted(by_staff_ticks.items()):
        max_notes = max(1, int(cfg.max_rh_chord_notes if staff == 1 else cfg.max_lh_chord_notes))
        # Track active timed notes on this staff: list of (orig_idx, onset_tk, end_tk)
        active_held: List[Tuple[int, int, int]] = []

        for tk, group in staff_buckets:
            # Deduplicate identical pitches at the same (staff, onset_tick)
            by_pitch: Dict[int, Tuple[int, QuantizedNote]] = {}
            for orig_idx, qn in group:
                p = int(qn.pitch)
                prev = by_pitch.get(p)
                if prev is None:
                    by_pitch[p] = (orig_idx, qn)
                else:
                    prev_idx, prev_qn = prev
                    cur_key = (float(qn.duration_quarter), int(qn.velocity), -int(qn.voice), -orig_idx)
                    prev_key = (float(prev_qn.duration_quarter), int(prev_qn.velocity), -int(prev_qn.voice), -prev_idx)
                    if cur_key > prev_key:
                        by_pitch[p] = (orig_idx, qn)

            uniq = sorted(by_pitch.values(), key=lambda it: (int(it[1].pitch), it[0]))
            if not uniq:
                continue

            if staff == 1:
                anchor_item = max(
                    uniq,
                    key=lambda it: (int(it[1].pitch), float(it[1].duration_quarter), int(it[1].velocity), -it[0]),
                )
            else:
                anchor_item = min(
                    uniq,
                    key=lambda it: (int(it[1].pitch), -float(it[1].duration_quarter), -int(it[1].velocity), it[0]),
                )
            anchor_pitch = int(anchor_item[1].pitch)

            if max_span is not None:
                lim = max(0, int(max_span))
                if staff == 1:
                    eligible = [it for it in uniq if (anchor_pitch - int(it[1].pitch)) <= lim]
                else:
                    eligible = [it for it in uniq if (int(it[1].pitch) - anchor_pitch) <= lim]
            else:
                eligible = list(uniq)

            # Prune expired active notes and account for simultaneous held notes across voices
            new_pitches_set = {int(it[1].pitch) for it in eligible}
            next_active: List[Tuple[int, int, int]] = []
            for h_idx, h_on, h_end in active_held:
                h_qn = kept_by_idx.get(h_idx)
                if h_qn is None:
                    continue
                cur_end = h_on + _dur_tick(h_qn)
                if cur_end <= tk:
                    continue
                # If this exact pitch re-attacks at tk in a multi-voice pass, trim old hold at tk
                if enforce_held_cap and int(h_qn.pitch) in new_pitches_set:
                    kept_by_idx[h_idx] = _set_note_dur_ticks(h_qn, max(1, tk - h_on), beat_grid)
                    continue
                next_active.append((h_idx, h_on, cur_end))
            active_held = next_active

            note_budget = max_notes
            held_pcs: set[int] = set()
            if enforce_held_cap and active_held:
                cap_new_target = min(len(eligible), max_notes)
                if len(active_held) + cap_new_target > max_notes:
                    target_held = min(len(active_held), max(1, max_notes - min(cap_new_target, max(1, max_notes // 2))))
                    # Rank held notes to keep ringing past tk (anchor pitch & primary voice first)
                    def _held_rank(entry: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
                        h_idx, _h_on, h_end = entry
                        hq = kept_by_idx[h_idx]
                        p_score = int(hq.pitch) if staff == 1 else -int(hq.pitch)
                        pref_v = 1 if ((staff == 1 and int(hq.voice) == 1) or (staff == 2 and int(hq.voice) >= 2)) else 0
                        return (pref_v, p_score, h_end - tk, -h_idx)

                    ranked_held = sorted(active_held, key=_held_rank, reverse=True)
                    keep_held = ranked_held[:target_held]
                    excess_held = ranked_held[target_held:]

                    keep_set = {e[0] for e in keep_held}
                    surviving_held: List[Tuple[int, int, int]] = list(keep_held)
                    for h_idx, h_on, _h_end in excess_held:
                        h_qn = kept_by_idx[h_idx]
                        # Check whether trimming h_idx to tk leaves both lanes busy at h_on (which would re-extend in _cap_voices)
                        occupied_voices_at_hon: set[int] = set()
                        has_kept_mate_same_voice = False
                        for o_idx, o_qn in kept_by_idx.items():
                            if int(o_qn.staff) != staff or getattr(o_qn, "is_grace", False) or o_idx == h_idx:
                                continue
                            os_tk = _onset_tick(o_qn)
                            oe_tk = os_tk + _dur_tick(o_qn)
                            if os_tk < tk and oe_tk > h_on:
                                ov = min(max_v, max(1, int(o_qn.voice)))
                                occupied_voices_at_hon.add(ov)
                                if os_tk == h_on and ov == min(max_v, max(1, int(h_qn.voice))) and o_idx in keep_set:
                                    has_kept_mate_same_voice = True
                        if has_kept_mate_same_voice and len(occupied_voices_at_hon) >= max_v:
                            # Cannot safely shorten without colliding across both lanes; drop excess held inner note
                            kept_by_idx.pop(h_idx, None)
                        else:
                            kept_by_idx[h_idx] = _set_note_dur_ticks(h_qn, max(1, tk - h_on), beat_grid)
                    active_held = surviving_held

                note_budget = max(1, max_notes - len(active_held))
                held_pcs = {int(kept_by_idx[h_idx].pitch) % 12 for h_idx, _, _ in active_held if h_idx in kept_by_idx}

            if len(eligible) <= note_budget:
                selected = list(eligible)
            else:
                selected = [anchor_item]
                selected_pcs: set[int] = set(held_pcs) | {anchor_pitch % 12}
                remaining = [it for it in eligible if it[0] != anchor_item[0]]
                ref_bass = (
                    min(int(it[1].pitch) for it in eligible)
                    if staff == 2
                    else (global_bass_by_tick[tk] if has_lh_by_tick[tk] else min(int(it[1].pitch) for it in eligible))
                )
                rh_solo = (staff == 1) and (not has_lh_by_tick[tk])

                while remaining and len(selected) < note_budget:
                    best_pos = 0
                    best_sc: Optional[Tuple[float, int, int]] = None
                    for pos, (c_idx, c_qn) in enumerate(remaining):
                        sc = _harmonic_tone_score(
                            c_qn,
                            c_idx,
                            anchor=anchor_item[1],
                            selected_pcs=selected_pcs,
                            ref_bass_pitch=ref_bass,
                            rh_solo=rh_solo,
                            staff=staff,
                        )
                        if best_sc is None or sc > best_sc:
                            best_sc = sc
                            best_pos = pos
                    chosen = remaining.pop(best_pos)
                    selected.append(chosen)
                    selected_pcs.add(int(chosen[1].pitch) % 12)

            for s_idx, s_qn in selected:
                kept_by_idx[s_idx] = s_qn
                active_held.append((s_idx, tk, tk + _dur_tick(s_qn)))

    return sorted(kept_by_idx.items(), key=lambda it: it[0])


def _set_note_dur_ticks(
    qn: QuantizedNote,
    new_dur_ticks: int,
    beat_grid: Optional[object],
) -> QuantizedNote:
    d_tk = max(1, int(new_dur_ticks))
    old_tk = _dur_tick(qn)
    if d_tk == old_tk:
        return qn
    new_dur_q = _clean_float(float(d_tk) / float(DIVISIONS_PER_QUARTER))
    new_dur_b = _recompute_duration_beat(qn, new_dur_q, beat_grid)
    return replace(qn, duration_quarter=new_dur_q, duration_beat=new_dur_b)


def _snap_grace_to_tick(
    g_qn: QuantizedNote,
    target_tick: int,
    ref_by_tick: Dict[int, QuantizedNote],
    beat_grid: Optional[object],
) -> QuantizedNote:
    ref = ref_by_tick.get(target_tick)
    if ref is not None:
        return replace(
            g_qn,
            onset_quarter=float(ref.onset_quarter),
            onset_beat=float(ref.onset_beat),
            measure=int(ref.measure),
            beat_in_measure=float(ref.beat_in_measure),
            voice=1,
        )
    q = _clean_float(float(target_tick) / float(DIVISIONS_PER_QUARTER))
    q2b = getattr(beat_grid, "quarter_to_beat", None) if beat_grid is not None else None
    b2bb = getattr(beat_grid, "beat_to_bar_and_beat", None) if beat_grid is not None else None
    if callable(q2b) and callable(b2bb):
        b = _clean_float(float(q2b(q)))
        meas, bib, _ = b2bb(b)
        return replace(g_qn, onset_quarter=q, onset_beat=b, measure=int(meas), beat_in_measure=_clean_float(bib), voice=1)
    dq = q - float(g_qn.onset_quarter)
    db = dq
    new_meas = int(g_qn.measure)
    new_bib = float(g_qn.beat_in_measure) + dq
    ts = getattr(beat_grid, "time_signature", None) if beat_grid is not None else None
    if ts is not None:
        qpb = max(0.0625, float(getattr(ts, "quarters_per_beat", 1.0)))
        bpb = max(1, int(getattr(ts, "beats_per_bar", 4)))
        db = dq / qpb
        new_bib = float(g_qn.beat_in_measure) + db
        if new_bib >= float(bpb) - 1e-4:
            step_m = int(math.floor((new_bib + 1e-4) / float(bpb)))
            new_meas += step_m
            new_bib -= float(step_m * bpb)
    return replace(
        g_qn,
        onset_quarter=q,
        onset_beat=_clean_float(float(g_qn.onset_beat) + db),
        measure=new_meas,
        beat_in_measure=_clean_float(max(0.0, new_bib)),
        voice=1,
    )


def _place_grace_notes_within_voice_cap(
    grace_items: Sequence[Tuple[int, QuantizedNote]],
    kept_timed_by_voice: Dict[int, List[Tuple[int, QuantizedNote]]],
    max_v: int,
    ref_by_tick: Dict[int, QuantizedNote],
    beat_grid: Optional[object],
) -> List[Tuple[int, QuantizedNote]]:
    if not grace_items:
        return []

    spans_by_v: Dict[int, List[Tuple[int, int]]] = {
        v: [(_onset_tick(qn), _onset_tick(qn) + _dur_tick(qn)) for _i, qn in kept_timed_by_voice.get(v, ())]
        for v in range(1, max_v + 1)
    }

    placed: List[Tuple[int, QuantizedNote]] = []
    for idx, g_qn in grace_items:
        g_tk = _onset_tick(g_qn)
        pref_v = min(max_v, max(1, int(g_qn.voice)))
        cand_vs = [pref_v] + [v for v in range(1, max_v + 1) if v != pref_v]
        chosen_v: Optional[int] = None
        for v in cand_vs:
            if not any(ls < g_tk < le for ls, le in spans_by_v[v]):
                chosen_v = v
                break
        if chosen_v is not None:
            placed.append((idx, replace(g_qn, voice=chosen_v)))
            continue

        covering = [
            (ls, le)
            for v in range(1, max_v + 1)
            for ls, le in spans_by_v[v]
            if ls < g_tk < le
        ]
        nearest_end = min(le for _ls, le in covering)
        nearest_start = max(ls for ls, _le in covering)
        if 0 < nearest_end - g_tk <= 4:
            snapped = _snap_grace_to_tick(g_qn, nearest_end, ref_by_tick, beat_grid)
            placed.append((idx, snapped))
        elif 0 < g_tk - nearest_start <= 4:
            snapped = _snap_grace_to_tick(g_qn, nearest_start, ref_by_tick, beat_grid)
            placed.append((idx, snapped))
        # Else drop orphan deeply mid-hold grace note that would force > max_v overflow voice
    return placed


def _cap_voices(
    items: Sequence[Tuple[int, QuantizedNote]],
    cfg: SimplifyConfig,
    beat_grid: Optional[object],
) -> List[Tuple[int, QuantizedNote]]:
    if not items:
        return []

    max_v = max(1, int(cfg.max_voices_per_staff))
    by_staff: Dict[int, List[Tuple[int, QuantizedNote]]] = defaultdict(list)
    ref_by_tick: Dict[int, QuantizedNote] = {}
    for orig_idx, qn in items:
        by_staff[int(qn.staff)].append((orig_idx, qn))
        if not getattr(qn, "is_grace", False):
            tk = _onset_tick(qn)
            if tk not in ref_by_tick:
                ref_by_tick[tk] = qn

    out: List[Tuple[int, QuantizedNote]] = []

    for staff in sorted(by_staff.keys()):
        st_items = by_staff[staff]
        grace = [(idx, qn) for idx, qn in st_items if getattr(qn, "is_grace", False)]
        timed = [(idx, qn) for idx, qn in st_items if not getattr(qn, "is_grace", False)]

        if not timed:
            out.extend((idx, replace(qn, voice=min(max_v, max(1, int(qn.voice))))) for idx, qn in grace)
            continue

        if max_v == 1:
            kept_timed_v1: List[Tuple[int, QuantizedNote]] = []
            by_on: Dict[int, List[Tuple[int, QuantizedNote]]] = defaultdict(list)
            for idx, qn in timed:
                by_on[_onset_tick(qn)].append((idx, qn))
            on_ticks = sorted(by_on.keys())
            for k, tk in enumerate(on_ticks):
                grp = by_on[tk]
                if staff == 1:
                    anchor_idx, anchor_qn = max(
                        grp,
                        key=lambda it: (int(it[1].pitch), _dur_tick(it[1]), int(it[1].velocity), -it[0]),
                    )
                else:
                    anchor_idx, anchor_qn = min(
                        grp,
                        key=lambda it: (int(it[1].pitch), -_dur_tick(it[1]), -int(it[1].velocity), it[0]),
                    )
                target_dur = _dur_tick(anchor_qn)
                if k + 1 < len(on_ticks):
                    gap = on_ticks[k + 1] - tk
                    target_dur = min(target_dur, max(1, gap))
                for idx, qn in grp:
                    qn_v1 = replace(qn, voice=1)
                    kept_timed_v1.append((idx, _set_note_dur_ticks(qn_v1, target_dur, beat_grid)))
            out.extend(kept_timed_v1)
            out.extend(
                _place_grace_notes_within_voice_cap(
                    grace, {1: kept_timed_v1}, 1, ref_by_tick, beat_grid
                )
            )
            continue

        # max_v >= 2 ("clean" mode: cap at <= max_v voices per staff)
        lanes: Dict[int, List[Tuple[int, QuantizedNote]]] = {v: [] for v in range(1, max_v + 1)}
        overflow: List[Tuple[int, QuantizedNote]] = []
        for idx, qn in timed:
            v = max(1, int(qn.voice))
            if v <= max_v:
                lanes[v].append((idx, replace(qn, voice=v)))
            else:
                overflow.append((idx, qn))

        def _lane_free(v_num: int, s_tk: int, e_tk: int) -> bool:
            for _i, ln_qn in lanes[v_num]:
                ls = _onset_tick(ln_qn)
                le = ls + _dur_tick(ln_qn)
                if ls < e_tk and le > s_tk:
                    return False
            return True

        def _has_exact_slot(v_num: int, s_tk: int, dur_tk: int, pitch: int) -> bool:
            matched_dur = False
            for _i, ln_qn in lanes[v_num]:
                if _onset_tick(ln_qn) == s_tk:
                    if int(ln_qn.pitch) == pitch:
                        return False
                    if _dur_tick(ln_qn) == dur_tk:
                        matched_dur = True
            return matched_dur

        # Place voice > max_v notes into best fitting lane in 1..max_v
        overflow.sort(key=lambda it: (_onset_tick(it[1]), int(it[1].pitch), it[0]))
        for idx, qn in overflow:
            s_tk = _onset_tick(qn)
            d_tk = _dur_tick(qn)
            p = int(qn.pitch)
            pref_order = (2, 1) if (max_v == 2 and p < 65) else tuple(range(1, max_v + 1))

            chosen_v: Optional[int] = None
            for cand_v in pref_order:
                if _has_exact_slot(cand_v, s_tk, d_tk, p):
                    chosen_v = cand_v
                    break
            if chosen_v is None:
                for cand_v in pref_order:
                    if _lane_free(cand_v, s_tk, s_tk + d_tk):
                        chosen_v = cand_v
                        break
            if chosen_v is None:
                chosen_v = pref_order[0]
            lanes[chosen_v].append((idx, replace(qn, voice=chosen_v)))

        # Resolve same-onset unequal durations & sequential overlaps within each kept lane 1..max_v
        # First pass: attempt moving colliding unequal-duration groups at same onset to a free lane in 1..max_v
        for v_num in range(1, max_v + 1):
            by_on: Dict[int, List[Tuple[int, QuantizedNote]]] = defaultdict(list)
            for item in lanes[v_num]:
                by_on[_onset_tick(item[1])].append(item)
            new_lane_items: List[Tuple[int, QuantizedNote]] = []
            for tk in sorted(by_on.keys()):
                grp = by_on[tk]
                durs = {_dur_tick(qn) for _, qn in grp}
                if len(durs) <= 1:
                    new_lane_items.extend(grp)
                    continue
                # Keep the duration group matching the melody/bass anchor in this lane
                if v_num == 1:
                    anchor_d = _dur_tick(
                        max(grp, key=lambda it: (int(it[1].pitch), _dur_tick(it[1]), -it[0]))[1]
                    )
                else:
                    anchor_d = _dur_tick(
                        min(grp, key=lambda it: (int(it[1].pitch), -_dur_tick(it[1]), it[0]))[1]
                    )
                for idx, qn in grp:
                    d_tk = _dur_tick(qn)
                    if d_tk == anchor_d:
                        new_lane_items.append((idx, qn))
                        continue
                    moved = False
                    for alt_v in range(1, max_v + 1):
                        if alt_v == v_num:
                            continue
                        if _has_exact_slot(alt_v, tk, d_tk, int(qn.pitch)) or _lane_free(alt_v, tk, tk + d_tk):
                            lanes[alt_v].append((idx, replace(qn, voice=alt_v)))
                            moved = True
                            break
                    if not moved:
                        new_lane_items.append((idx, qn))
            lanes[v_num] = new_lane_items

        # Second pass: harmonize remaining same-onset durations & trim overlaps in each lane 1..max_v
        kept_by_v: Dict[int, List[Tuple[int, QuantizedNote]]] = defaultdict(list)
        for v_num in range(1, max_v + 1):
            by_on = defaultdict(list)
            for item in lanes[v_num]:
                by_on[_onset_tick(item[1])].append(item)
            on_ticks = sorted(by_on.keys())
            for k, tk in enumerate(on_ticks):
                grp = by_on[tk]
                if v_num == 1:
                    anchor_qn = max(
                        grp,
                        key=lambda it: (int(it[1].pitch), _dur_tick(it[1]), int(it[1].velocity), -it[0]),
                    )[1]
                else:
                    anchor_qn = min(
                        grp,
                        key=lambda it: (int(it[1].pitch), -_dur_tick(it[1]), -int(it[1].velocity), it[0]),
                    )[1]
                target_dur = _dur_tick(anchor_qn)
                if k + 1 < len(on_ticks):
                    gap = on_ticks[k + 1] - tk
                    target_dur = min(target_dur, max(1, gap))
                for idx, qn in grp:
                    kept_by_v[v_num].append((idx, _set_note_dur_ticks(qn, target_dur, beat_grid)))
            out.extend(kept_by_v[v_num])

        out.extend(
            _place_grace_notes_within_voice_cap(
                grace, kept_by_v, max_v, ref_by_tick, beat_grid
            )
        )

    out.sort(key=lambda it: it[0])
    return out


def simplify_score_result(
    score_result: ScoreResult,
    mode: str = "clean",
    config: Optional[SimplifyConfig] = None,
) -> ScoreResult:
    """Return a pure, non-destructive simplified copy of `score_result`.

    Modes:
      - `'clean'`: drops quiet short ghost/bleed notes, trims extreme inner polyphony
        (>4 simultaneous notes/hand), and caps to <=2 voices per staff.
      - `'easy'`: learner arrangement dropping ghosts, capping chord density to <=3 RH / <=2 LH
        notes (preserving melody + bass + key harmonic tones) within <=12 semitones per hand,
        and merging voices cleanly into 1 voice per staff.
    """
    preset = get_simplify_config(mode)
    cfg = config if config is not None else preset
    if cfg.mode not in SIMPLIFY_PRESETS:
        raise ValueError(f"Unsupported SimplifyConfig.mode: {cfg.mode!r}; expected 'clean' or 'easy'.")

    raw_meta = score_result.metadata if isinstance(score_result.metadata, dict) else {}
    copied_meta: Dict[str, object] = _clone_meta_val(raw_meta)  # type: ignore[assignment]
    # A prior repeat_map was computed on the unsimplified note stream and is stale once simplified.
    copied_meta.pop("repeat_map", None)

    src_ott = resolve_note_ottava_probs(score_result)
    if src_ott is None:
        if isinstance(score_result.note_ottava_probs, Mapping) or isinstance(
            raw_meta.get("note_ottava_probs"), Mapping
        ):
            src_ott = {}

    if not score_result.notes:
        empty_ott = {} if src_ott is not None else None
        if empty_ott is not None:
            copied_meta["note_ottava_probs"] = {}
        return ScoreResult(
            beat_grid=score_result.beat_grid.shift_time(0.0),
            key_fifths=int(score_result.key_fifths),
            key_mode=str(score_result.key_mode),
            notes=[],
            pedal_lines=list(score_result.pedal_lines),
            title=str(score_result.title),
            composer=str(score_result.composer),
            metadata=copied_meta,
            note_ottava_probs=empty_ott,
        )

    grid_ref = copied_meta.get("beat_grid_v2", score_result.beat_grid)
    work_items: List[Tuple[int, QuantizedNote]] = [
        (idx, replace(qn)) for idx, qn in enumerate(score_result.notes)
    ]

    work_items = _filter_ghost_notes(work_items, cfg)
    work_items = _cap_voices(work_items, cfg, grid_ref)
    if cfg.cap_chords:
        capped_items = _cap_chords(work_items, cfg, grid_ref)
        if capped_items != work_items:
            work_items = _cap_voices(capped_items, cfg, grid_ref)

    simplified_notes = [qn for _idx, qn in sorted(work_items, key=lambda it: it[0])]
    surviving_ids = {str(qn.note_id) for qn in simplified_notes}
    filtered_ott = clone_note_ottava_probs(src_ott, surviving_ids=surviving_ids)
    if filtered_ott is not None:
        copied_meta["note_ottava_probs"] = dict(filtered_ott)
    return ScoreResult(
        beat_grid=score_result.beat_grid.shift_time(0.0),
        key_fifths=int(score_result.key_fifths),
        key_mode=str(score_result.key_mode),
        notes=simplified_notes,
        pedal_lines=list(score_result.pedal_lines),
        title=str(score_result.title),
        composer=str(score_result.composer),
        metadata=copied_meta,
        note_ottava_probs=filtered_ott,
    )

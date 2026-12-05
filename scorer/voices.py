"""Within-staff voice separation (one voice by default, second voice only for independent rhythms)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

from .types import QuantizedNote

_EPS = 1e-4


def assign_voices_in_staves(notes: List[QuantizedNote]) -> None:
    """Assign `voice` in {1, 2} in-place for each note, grouped by `(staff, measure)`.

    Rule from Milestone 1 brief:
      - Default to 1 voice per staff.
      - Introduce voice 2 in a measure only when notes in the same staff have
        genuinely independent rhythms (a note attacks while an earlier note is still
        sounding, or simultaneous notes have significantly different quantized durations).
      - Voice 1 holds the upper register; voice 2 holds the lower register.
    """
    by_staff_measure: Dict[tuple[int, int], List[QuantizedNote]] = defaultdict(list)
    for n in notes:
        n.voice = 1
        by_staff_measure[(n.staff, n.measure)].append(n)

    for (_staff, _measure), group in by_staff_measure.items():
        if len(group) <= 1:
            continue

        # Group by quantized onset (quarter-note coordinates)
        by_onset: Dict[int, List[QuantizedNote]] = defaultdict(list)
        for n in group:
            key = int(round(n.onset_quarter * 96))
            by_onset[key].append(n)
        onset_keys = sorted(by_onset.keys())

        # Check whether this (staff, measure) actually has independent rhythms
        has_independence = False
        max_end_so_far = -1e9
        for ok in onset_keys:
            chord = by_onset[ok]
            t_on = chord[0].onset_quarter
            if t_on < max_end_so_far - 0.125:
                has_independence = True
                break
            durs = [c.duration_quarter for c in chord]
            if max(durs) - min(durs) > 0.25 + _EPS:
                has_independence = True
                break
            max_end_so_far = max(max_end_so_far, max(c.onset_quarter + c.duration_quarter for c in chord))

        if not has_independence:
            continue

        # Track active voices: end quarter and reference pitch
        v1_end = -1e9
        v2_end = -1e9
        v1_pitch = 72.0
        v2_pitch = 55.0

        for ok in onset_keys:
            chord = sorted(by_onset[ok], key=lambda c: -c.pitch)  # High to low
            t_on = chord[0].onset_quarter

            v1_busy = t_on < v1_end - _EPS
            v2_busy = t_on < v2_end - _EPS

            # Check if chord itself splits into two duration groups
            durs = [round(c.duration_quarter, 3) for c in chord]
            distinct_durs = sorted(set(durs))

            if len(distinct_durs) >= 2 and not (v1_busy and v2_busy):
                # Split by pitch median/duration: upper notes -> v1, lower -> v2
                # Group by duration; assign higher-average-pitch duration group to voice 1
                dur_groups: Dict[float, List[QuantizedNote]] = defaultdict(list)
                for c in chord:
                    dur_groups[round(c.duration_quarter, 3)].append(c)
                ordered_groups = sorted(
                    dur_groups.values(),
                    key=lambda g: sum(x.pitch for x in g) / len(g),
                    reverse=True,
                )
                upper = ordered_groups[0]
                lower = [x for g in ordered_groups[1:] for x in g]
                for x in upper:
                    x.voice = 1
                for x in lower:
                    x.voice = 2
                v1_end = max(x.onset_quarter + x.duration_quarter for x in upper)
                v1_pitch = sum(x.pitch for x in upper) / len(upper)
                v2_end = max(x.onset_quarter + x.duration_quarter for x in lower)
                v2_pitch = sum(x.pitch for x in lower) / len(lower)
                continue

            avg_pitch = sum(c.pitch for c in chord) / len(chord)
            if v1_busy and not v2_busy:
                chosen = 2
            elif v2_busy and not v1_busy:
                chosen = 1
            elif not v1_busy and not v2_busy:
                # Both free: pick closer voice in pitch, defaulting to voice 1
                if abs(avg_pitch - v2_pitch) + 4.0 < abs(avg_pitch - v1_pitch):
                    chosen = 2
                else:
                    chosen = 1
            else:
                # Both busy (3-voice polyphony compressed into 2): pick voice ending sooner or closer in pitch
                chosen = 1 if abs(avg_pitch - v1_pitch) <= abs(avg_pitch - v2_pitch) else 2

            for c in chord:
                c.voice = chosen
            end_q = max(c.onset_quarter + c.duration_quarter for c in chord)
            if chosen == 1:
                v1_end = end_q
                v1_pitch = avg_pitch
            else:
                v2_end = end_q
                v2_pitch = avg_pitch

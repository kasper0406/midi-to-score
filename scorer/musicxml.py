"""Clean grand-staff MusicXML 3.1 exporter with exact bar-duration, tie, and pedal invariants."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .quantize import DIVISIONS_PER_QUARTER
from .types import ScoreResult, TimeSignature

# Legal note/rest division lengths in DIVISIONS_PER_QUARTER = 24
# Mapping: divs -> (musicxml_type, dots, time_mod_actual_normal_or_None)
_DIV_TO_SYMBOL: Dict[int, Tuple[str, int, Optional[Tuple[int, int]]]] = {
    96: ("whole", 0, None),
    72: ("half", 1, None),
    48: ("half", 0, None),
    36: ("quarter", 1, None),
    24: ("quarter", 0, None),
    18: ("eighth", 1, None),
    16: ("quarter", 0, (3, 2)),
    12: ("eighth", 0, None),
    9: ("16th", 1, None),
    8: ("eighth", 0, (3, 2)),
    6: ("16th", 0, None),
    4: ("16th", 0, (3, 2)),
    3: ("32nd", 0, None),
    2: ("32nd", 0, (3, 2)),
    1: ("64th", 0, (3, 2)),
}

_DECOMPOSE_ORDER: Tuple[int, ...] = (96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1)


def _decompose_divs(total_divs: int) -> List[int]:
    """Decompose any positive integer duration (in divisions=24) into legal note/rest values."""
    rem = int(total_divs)
    out: List[int] = []
    while rem > 0:
        for d in _DECOMPOSE_ORDER:
            if d <= rem:
                out.append(d)
                rem -= d
                break
    return out


@dataclass
class _MeasureNoteSeg:
    measure: int
    onset_div: int  # relative to start of measure
    global_onset_div: int  # piece-global division start
    dur_div: int
    pitch: int
    step: str
    alter: int
    octave: int
    staff: int
    voice: int
    tie_group_id: int
    tie_start: bool = False
    tie_stop: bool = False


def _xml_voice_number(staff: int, voice: int) -> int:
    """Map (staff in {1, 2}, voice in {1, 2}) -> MusicXML voice ID {1, 2, 5, 6}."""
    return (1 if voice == 1 else 2) if staff == 1 else (5 if voice == 1 else 6)


def _append_note_element(
    parent: ET.Element,
    *,
    is_rest: bool,
    dur_div: int,
    staff: int,
    xml_voice: int,
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    is_chord: bool = False,
    tie_start: bool = False,
    tie_stop: bool = False,
    beam_state: Optional[str] = None,
) -> None:
    note_el = ET.SubElement(parent, "note")
    if is_chord:
        ET.SubElement(note_el, "chord")
    if is_rest:
        ET.SubElement(note_el, "rest")
    else:
        pitch_el = ET.SubElement(note_el, "pitch")
        ET.SubElement(pitch_el, "step").text = step
        if alter != 0:
            ET.SubElement(pitch_el, "alter").text = str(int(alter))
        ET.SubElement(pitch_el, "octave").text = str(int(octave))

    ET.SubElement(note_el, "duration").text = str(int(dur_div))
    if tie_stop:
        ET.SubElement(note_el, "tie", type="stop")
    if tie_start:
        ET.SubElement(note_el, "tie", type="start")
    ET.SubElement(note_el, "voice").text = str(int(xml_voice))

    sym_type, dots, time_mod = _DIV_TO_SYMBOL.get(int(dur_div), ("quarter", 0, None))
    ET.SubElement(note_el, "type").text = sym_type
    for _ in range(dots):
        ET.SubElement(note_el, "dot")
    if time_mod is not None:
        tm = ET.SubElement(note_el, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(time_mod[0])
        ET.SubElement(tm, "normal-notes").text = str(time_mod[1])

    ET.SubElement(note_el, "staff").text = str(int(staff))
    if beam_state is not None and sym_type in ("eighth", "16th", "32nd", "64th"):
        b_el = ET.SubElement(note_el, "beam", number="1")
        b_el.text = beam_state

    if tie_start or tie_stop:
        notations = ET.SubElement(note_el, "notations")
        if tie_stop:
            ET.SubElement(notations, "tied", type="stop")
        if tie_start:
            ET.SubElement(notations, "tied", type="start")


def _emit_pedal_direction(parent: ET.Element, ptype: str, offset_div: int = 0) -> None:
    d_el = ET.SubElement(parent, "direction", placement="below")
    dt_el = ET.SubElement(d_el, "direction-type")
    ET.SubElement(dt_el, "pedal", type=ptype, line="yes")
    if offset_div != 0:
        ET.SubElement(d_el, "offset").text = str(int(offset_div))
    ET.SubElement(d_el, "staff").text = "2"


def _emit_rests(
    parent: ET.Element,
    gap_divs: int,
    staff: int,
    xml_voice: int,
    cursor_div: int,
    beat_divs: int,
) -> None:
    """Fill a silent gap with clean, beat-respecting rests."""
    rem = int(gap_divs)
    pos = int(cursor_div)
    while rem > 0:
        into_beat = pos % beat_divs
        if into_beat != 0:
            to_beat = min(rem, beat_divs - into_beat)
            for d in _decompose_divs(to_beat):
                _append_note_element(parent, is_rest=True, dur_div=d, staff=staff, xml_voice=xml_voice)
                pos += d
                rem -= d
        else:
            for d in _decompose_divs(rem):
                _append_note_element(parent, is_rest=True, dur_div=d, staff=staff, xml_voice=xml_voice)
                pos += d
                rem -= d


def _emit_rests_with_pedals(
    parent: ET.Element,
    start_div: int,
    end_div: int,
    staff: int,
    xml_voice: int,
    beat_divs: int,
    p_events: Sequence[Tuple[int, str]],
    p_ptr: int,
) -> int:
    """Emit rests covering [start_div, end_div), splitting cleanly at any pedal events inside."""
    cur = int(start_div)
    target = int(end_div)
    while p_ptr < len(p_events) and p_events[p_ptr][0] <= cur:
        _emit_pedal_direction(parent, p_events[p_ptr][1])
        p_ptr += 1

    while cur < target:
        if p_ptr < len(p_events) and p_events[p_ptr][0] < target:
            next_p = max(cur, p_events[p_ptr][0])
            if next_p > cur:
                _emit_rests(parent, next_p - cur, staff, xml_voice, cur, beat_divs)
                cur = next_p
            while p_ptr < len(p_events) and p_events[p_ptr][0] <= cur:
                _emit_pedal_direction(parent, p_events[p_ptr][1])
                p_ptr += 1
        else:
            _emit_rests(parent, target - cur, staff, xml_voice, cur, beat_divs)
            cur = target
    return p_ptr


@dataclass(frozen=True)
class _MeasureLayout:
    """Per-measure global division bounds and time signature (supports single- and mixed-metre pieces)."""

    first_measure: int
    last_measure: int
    starts: Dict[int, int]
    ends: Dict[int, int]
    time_sigs: Dict[int, TimeSignature]
    total_divs: int

    def bounds(self, m: int) -> Tuple[int, int]:
        return self.starts[m], self.ends[m]

    def length(self, m: int) -> int:
        return self.ends[m] - self.starts[m]

    def div_to_measure_rel(self, d: int) -> Tuple[int, int]:
        d_clamped = max(0, min(self.total_divs, int(d)))
        if d_clamped == self.total_divs:
            return self.last_measure, self.length(self.last_measure)
        lo, hi = self.first_measure, self.last_measure
        while lo < hi:
            mid = (lo + hi) // 2
            if d_clamped < self.ends[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo, max(0, min(self.length(lo), d_clamped - self.starts[lo]))


def _time_sig_for_bar(
    bar_0based: int,
    default_ts: TimeSignature,
    metre_segments: Optional[Sequence[Tuple[int, int, TimeSignature]]],
) -> TimeSignature:
    if not metre_segments:
        return default_ts
    for s_bar, e_bar, seg_ts in metre_segments:
        if s_bar <= bar_0based < e_bar:
            return seg_ts
    return metre_segments[-1][2]


def _build_measure_layout(result: ScoreResult) -> _MeasureLayout:
    """Build exact contiguous per-measure `[start_div, end_div)` boundaries and per-measure time signatures."""
    raw_segs = result.metadata.get("metre_segments") if isinstance(result.metadata, dict) else None
    metre_segments: Optional[List[Tuple[int, int, TimeSignature]]] = None
    if raw_segs:
        metre_segments = []
        for item in raw_segs:
            s_b, e_b, seg_ts = item
            if isinstance(seg_ts, str):
                seg_ts = TimeSignature.parse(seg_ts)
            metre_segments.append((int(s_b), int(e_b), seg_ts))

    ts0 = _time_sig_for_bar(0, result.beat_grid.time_signature, metre_segments)
    pickup_beats = result.beat_grid.pickup_beats
    meta_pickup_q = result.metadata.get("pickup_quarters") if isinstance(result.metadata, dict) else None
    if meta_pickup_q is not None:
        pickup_divs = int(round(float(meta_pickup_q) * DIVISIONS_PER_QUARTER))
    else:
        pickup_divs = int(round(pickup_beats * ts0.quarters_per_beat * DIVISIONS_PER_QUARTER))

    has_pickup = bool(pickup_divs > 0 and (result.notes or result.pedal_lines))
    eff_pickup_divs = pickup_divs if has_pickup else 0

    max_end_div = 0
    for nt in result.notes:
        on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
        dur_d = max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER)))
        max_end_div = max(max_end_div, on_d + dur_d)

    starts: Dict[int, int] = {}
    ends: Dict[int, int] = {}
    time_sigs: Dict[int, TimeSignature] = {}

    cur = 0
    if eff_pickup_divs > 0:
        starts[0] = 0
        ends[0] = eff_pickup_divs
        time_sigs[0] = ts0
        cur = eff_pickup_divs
        first_m = 0
    else:
        first_m = 1

    m = 1
    while True:
        ts_m = _time_sig_for_bar(m - 1, result.beat_grid.time_signature, metre_segments)
        m_len = max(1, int(round(ts_m.quarters_per_bar * DIVISIONS_PER_QUARTER)))
        starts[m] = cur
        ends[m] = cur + m_len
        time_sigs[m] = ts_m
        cur += m_len
        if cur >= max_end_div:
            break
        m += 1

    return _MeasureLayout(
        first_measure=first_m,
        last_measure=m,
        starts=starts,
        ends=ends,
        time_sigs=time_sigs,
        total_divs=cur,
    )


def _split_notes_into_measures(
    result: ScoreResult,
) -> Tuple[Dict[int, List[_MeasureNoteSeg]], _MeasureLayout]:
    """Split all quantized notes into measure-aligned segments, tagging each note with a tie_group_id."""
    layout = _build_measure_layout(result)
    segs_by_measure: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)

    if not result.notes:
        return segs_by_measure, layout

    for group_id, nt in enumerate(result.notes):
        on_d = max(0, int(round(nt.onset_quarter * DIVISIONS_PER_QUARTER)))
        dur_d = max(1, int(round(nt.duration_quarter * DIVISIONS_PER_QUARTER)))
        end_d = on_d + dur_d

        cur_d = on_d
        while cur_d < end_d:
            m, _ = layout.div_to_measure_rel(cur_d)
            m_start, m_end = layout.bounds(m)
            seg_end = min(end_d, m_end)
            seg_dur = seg_end - cur_d
            if seg_dur <= 0:
                break
            parts = _decompose_divs(seg_dur)
            p_cur = cur_d - m_start
            g_cur = cur_d
            for pdur in parts:
                segs_by_measure[m].append(
                    _MeasureNoteSeg(
                        measure=m,
                        onset_div=p_cur,
                        global_onset_div=g_cur,
                        dur_div=pdur,
                        pitch=nt.pitch,
                        step=nt.step,
                        alter=nt.alter,
                        octave=nt.octave,
                        staff=nt.staff,
                        voice=nt.voice,
                        tie_group_id=group_id,
                    )
                )
                p_cur += pdur
                g_cur += pdur
            cur_d = seg_end

    return segs_by_measure, layout


def _build_reconciled_chord_records(
    segs_by_measure: Dict[int, List[_MeasureNoteSeg]],
    layout: _MeasureLayout,
) -> Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]]:
    """Build non-overlapping chord records per `(measure, staff, voice)` and reconcile exact contiguous ties.

    Guarantees that `tie_start` / `tie_stop` are emitted ONLY between truly contiguous segments
    from the same original note (`tie_group_id`) with zero intervening rests or orphan ties.
    """
    records_by_msv: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]] = {}
    all_emitted_by_group: Dict[Tuple[int, int, int, int], List[_MeasureNoteSeg]] = defaultdict(list)

    for m in range(layout.first_measure, layout.last_measure + 1):
        m_start, m_end = layout.bounds(m)
        m_len = m_end - m_start

        by_sv: Dict[Tuple[int, int], List[_MeasureNoteSeg]] = defaultdict(list)
        for seg in segs_by_measure.get(m, []):
            by_sv[(seg.staff, seg.voice)].append(seg)

        for (staff, voice), segs in by_sv.items():
            by_on: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)
            for s in segs:
                by_on[s.onset_div].append(s)
            onsets = sorted(by_on.keys())

            chord_records: List[Tuple[int, int, List[_MeasureNoteSeg]]] = []
            cursor = 0
            for idx_o, on_d in enumerate(onsets):
                if on_d < cursor:
                    on_d = cursor
                if on_d >= m_len:
                    break
                chord = sorted(by_on[on_d], key=lambda x: x.pitch)
                uniq_chord: List[_MeasureNoteSeg] = []
                seen_p = set()
                for c in chord:
                    if c.pitch not in seen_p:
                        seen_p.add(c.pitch)
                        uniq_chord.append(c)

                nxt_on = onsets[idx_o + 1] if (idx_o + 1 < len(onsets)) else m_len
                max_avail = min(m_len - on_d, max(1, nxt_on - on_d))
                raw_dur = min(c.dur_div for c in uniq_chord)
                eff_dur = min(raw_dur, max_avail)
                legal_dur = next((d for d in _DECOMPOSE_ORDER if d <= eff_dur), 1)

                # Update each chord segment's final realized onset/duration before tie reconciliation
                g_on = m_start + on_d
                for c in uniq_chord:
                    c.onset_div = on_d
                    c.global_onset_div = g_on
                    c.dur_div = legal_dur
                    c.tie_start = False
                    c.tie_stop = False
                    all_emitted_by_group[(c.tie_group_id, c.pitch, c.staff, c.voice)].append(c)

                chord_records.append((on_d, legal_dur, uniq_chord))
                cursor = on_d + legal_dur

            records_by_msv[(m, staff, voice)] = chord_records

    # Reconcile ties strictly on realized contiguous segments; if clamping severed a continuation
    # tail (gap between segment i and i+1 of the same original note), drop the disconnected tail
    # so clamping never creates a phantom re-attack in the next measure.
    dropped_seg_ids: set[int] = set()
    for seg_list in all_emitted_by_group.values():
        if len(seg_list) < 2:
            continue
        seg_list.sort(key=lambda s: s.global_onset_div)
        broken = False
        for i in range(len(seg_list) - 1):
            a = seg_list[i]
            b = seg_list[i + 1]
            if not broken and a.global_onset_div + a.dur_div == b.global_onset_div:
                a.tie_start = True
                b.tie_stop = True
            else:
                broken = True
                dropped_seg_ids.add(id(b))

    if dropped_seg_ids:
        for key, chord_records in list(records_by_msv.items()):
            cleaned: List[Tuple[int, int, List[_MeasureNoteSeg]]] = []
            for on_d, dur_d, uniq_chord in chord_records:
                kept = [c for c in uniq_chord if id(c) not in dropped_seg_ids]
                if kept:
                    cleaned.append((on_d, dur_d, kept))
            records_by_msv[key] = cleaned

    return records_by_msv


def build_musicxml_tree(result: ScoreResult) -> ET.ElementTree:
    """Build a valid MusicXML 3.1 ElementTree for a two-staff piano ScoreResult."""
    segs_by_measure, layout = _split_notes_into_measures(result)
    records_by_msv = _build_reconciled_chord_records(segs_by_measure, layout)
    first_m, last_m = layout.first_measure, layout.last_measure
    total_piece_divs = layout.total_divs

    # Index pedal start/stop pairs clamped strictly within [0, total_piece_divs] so every start has a stop
    pedal_events_by_measure: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for pl in result.pedal_lines:
        on_d = max(0, min(total_piece_divs, int(round(pl.onset_quarter * DIVISIONS_PER_QUARTER))))
        off_d = max(0, min(total_piece_divs, int(round(pl.offset_quarter * DIVISIONS_PER_QUARTER))))
        if off_d <= on_d:
            continue
        m_on, rel_on = layout.div_to_measure_rel(on_d)
        m_off, rel_off = layout.div_to_measure_rel(off_d)
        pedal_events_by_measure[m_on].append((rel_on, "start"))
        pedal_events_by_measure[m_off].append((rel_off, "stop"))

    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = result.title or "Untitled Transcription"

    ident = ET.SubElement(root, "identification")
    if result.composer:
        cr = ET.SubElement(ident, "creator", type="composer")
        cr.text = result.composer
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "audio-to-midi symbolic scorer"

    part_list = ET.SubElement(root, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Piano"

    part = ET.SubElement(root, "part", id="P1")

    prev_ts: Optional[TimeSignature] = None
    for m in range(first_m, last_m + 1):
        m_len = layout.length(m)
        ts_m = layout.time_sigs[m]
        beat_divs = max(1, int(round(ts_m.quarters_per_beat * DIVISIONS_PER_QUARTER)))
        m_attrs = {"number": str(m)}
        if m == 0:
            m_attrs["implicit"] = "yes"
        m_el = ET.SubElement(part, "measure", m_attrs)

        if m == first_m:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(DIVISIONS_PER_QUARTER)
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = str(int(result.key_fifths))
            ET.SubElement(key_el, "mode").text = result.key_mode
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(ts_m.numerator)
            ET.SubElement(time_el, "beat-type").text = str(ts_m.denominator)
            ET.SubElement(attrs, "staves").text = "2"
            c1 = ET.SubElement(attrs, "clef", number="1")
            ET.SubElement(c1, "sign").text = "G"
            ET.SubElement(c1, "line").text = "2"
            c2 = ET.SubElement(attrs, "clef", number="2")
            ET.SubElement(c2, "sign").text = "F"
            ET.SubElement(c2, "line").text = "4"

            bpm = int(round(max(20.0, min(300.0, result.beat_grid.tempo_bpm_median))))
            direction = ET.SubElement(m_el, "direction", placement="above")
            dt = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dt, "metronome")
            ET.SubElement(met, "beat-unit").text = "quarter"
            if ts_m.is_compound:
                ET.SubElement(met, "beat-unit-dot")
            ET.SubElement(met, "per-minute").text = str(bpm)
            ET.SubElement(direction, "staff").text = "1"
            ET.SubElement(direction, "sound", tempo=str(int(round(bpm * ts_m.quarters_per_beat))))
        elif prev_ts is not None and (ts_m.numerator, ts_m.denominator) != (prev_ts.numerator, prev_ts.denominator):
            attrs = ET.SubElement(m_el, "attributes")
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(ts_m.numerator)
            ET.SubElement(time_el, "beat-type").text = str(ts_m.denominator)
        prev_ts = ts_m

        sv_order: List[Tuple[int, int]] = [(1, 1)]
        if records_by_msv.get((m, 1, 2)):
            sv_order.append((1, 2))
        sv_order.append((2, 1))
        if records_by_msv.get((m, 2, 2)):
            sv_order.append((2, 2))

        for sv_idx, (staff, voice) in enumerate(sv_order):
            if sv_idx > 0:
                bk = ET.SubElement(m_el, "backup")
                ET.SubElement(bk, "duration").text = str(m_len)

            xml_voice = _xml_voice_number(staff, voice)
            chord_records = records_by_msv.get((m, staff, voice), [])

            # Sort stop before start at identical offsets so re-pedals close cleanly before reopening
            if staff == 2 and voice == 1 and pedal_events_by_measure.get(m):
                p_events = sorted(
                    pedal_events_by_measure[m],
                    key=lambda ev: (ev[0], 0 if ev[1] == "stop" else 1),
                )
            else:
                p_events = []
            p_ptr = 0

            # Compute beat-level beaming for consecutive beamable notes (dur <= 12 = eighth)
            beams: List[Optional[str]] = [None] * len(chord_records)
            i = 0
            while i < len(chord_records):
                on_i, dur_i, _ = chord_records[i]
                if dur_i > 12:
                    i += 1
                    continue
                beat_i = on_i // beat_divs
                j = i
                while (
                    j + 1 < len(chord_records)
                    and chord_records[j + 1][1] <= 12
                    and (chord_records[j + 1][0] // beat_divs) == beat_i
                    and chord_records[j + 1][0] == chord_records[j][0] + chord_records[j][1]
                ):
                    j += 1
                if j > i:
                    beams[i] = "begin"
                    for k in range(i + 1, j):
                        beams[k] = "continue"
                    beams[j] = "end"
                i = j + 1

            cur = 0
            for idx_r, (on_d, dur_d, uniq_chord) in enumerate(chord_records):
                if on_d > cur:
                    p_ptr = _emit_rests_with_pedals(
                        m_el, cur, on_d, staff, xml_voice, beat_divs, p_events, p_ptr
                    )
                    cur = on_d
                while p_ptr < len(p_events) and p_events[p_ptr][0] <= cur:
                    _emit_pedal_direction(m_el, p_events[p_ptr][1])
                    p_ptr += 1

                # Emit pedal events falling strictly inside this sounding chord using positive MusicXML <offset>
                while p_ptr < len(p_events) and cur < p_events[p_ptr][0] < cur + dur_d:
                    ev_div, ptype = p_events[p_ptr]
                    _emit_pedal_direction(m_el, ptype, offset_div=ev_div - cur)
                    p_ptr += 1

                for c_idx, seg in enumerate(uniq_chord):
                    _append_note_element(
                        m_el,
                        is_rest=False,
                        dur_div=dur_d,
                        staff=staff,
                        xml_voice=xml_voice,
                        step=seg.step,
                        alter=seg.alter,
                        octave=seg.octave,
                        is_chord=(c_idx > 0),
                        tie_start=seg.tie_start,
                        tie_stop=seg.tie_stop,
                        beam_state=beams[idx_r] if c_idx == 0 else None,
                    )
                cur += dur_d

            if cur < m_len:
                p_ptr = _emit_rests_with_pedals(
                    m_el, cur, m_len, staff, xml_voice, beat_divs, p_events, p_ptr
                )
                cur = m_len

            while p_ptr < len(p_events):
                _emit_pedal_direction(m_el, p_events[p_ptr][1])
                p_ptr += 1

    ET.indent(root, space="  ")
    return ET.ElementTree(root)


def export_musicxml(result: ScoreResult, output_path: Path) -> Path:
    """Write a ScoreResult to a MusicXML file with proper XML declaration and DOCTYPE."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = build_musicxml_tree(result)
    xml_body = ET.tostring(tree.getroot(), encoding="unicode")
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    output_path.write_text(header + xml_body + "\n", encoding="utf-8")
    return output_path


def validate_musicxml(path: Path) -> Dict[str, object]:
    """Validate an exported MusicXML file via XML structural invariants, partitura, and music21."""
    import music21
    import partitura as pt

    path = Path(path)
    tree = ET.parse(str(path))
    root = tree.getroot()

    tie_starts = len(root.findall(".//tie[@type='start']"))
    tie_stops = len(root.findall(".//tie[@type='stop']"))
    pedal_starts = len(root.findall(".//pedal[@type='start']"))
    pedal_stops = len(root.findall(".//pedal[@type='stop']"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_score = pt.load_score(str(path))
        pt_notes = pt.score.merge_parts(pt_score).note_array()
        m21_score = music21.converter.parse(str(path))
        m21_notes = list(m21_score.recurse().notes)

    valid = (tie_starts == tie_stops) and (pedal_starts == pedal_stops)
    return {
        "path": str(path),
        "partitura_notes": int(len(pt_notes)),
        "music21_note_or_chord_objs": int(len(m21_notes)),
        "tie_starts": tie_starts,
        "tie_stops": tie_stops,
        "pedal_starts": pedal_starts,
        "pedal_stops": pedal_stops,
        "valid": bool(valid),
    }

"""Clean grand-staff MusicXML 3.1 exporter backed by Rust `score-engraving` (`scorer._native`)."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

from . import _native
from .ornaments import RolledChordConfig
from .quantize import DIVISIONS_PER_QUARTER
from .simplify import SimplifyConfig
from .types import QuantizedNote, ScoreResult, TimeSignature

if TYPE_CHECKING:
    from .repeats import RepeatConfig


@dataclass
class _MeasureNoteSeg:
    measure: int
    onset_div: int
    global_onset_div: int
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
    accidental: Optional[str] = None
    staccato: bool = False
    arpeggiate_dir: Optional[str] = None
    arpeggiate_group_id: Optional[int] = None


@dataclass
class _MeasureGraceNote:
    measure: int
    onset_div: int
    global_onset_div: int
    onset_sec: float
    pitch: int
    step: str
    alter: int
    octave: int
    staff: int
    voice: int
    order_idx: int
    accidental: Optional[str] = None


@dataclass(frozen=True)
class _MeasureLayout:
    """Per-measure global division bounds and time signature (supports single- and mixed-metre pieces)."""

    first_measure: int
    last_measure: int
    starts: Dict[int, int]
    ends: Dict[int, int]
    time_sigs: Dict[int, TimeSignature]
    total_divs: int
    beat_divs: Optional[Dict[int, int]] = None
    tempo_qpb: Optional[Dict[int, float]] = None
    grid_qpb: Optional[Dict[int, float]] = None
    pickup_phase_div: int = 0
    _native_layout: Optional[object] = field(default=None, repr=False, compare=False)

    def bounds(self, m: int) -> Tuple[int, int]:
        return self.starts[m], self.ends[m]

    def length(self, m: int) -> int:
        return self.ends[m] - self.starts[m]

    def beat_divs_for(self, m: int) -> int:
        if self.beat_divs is not None and m in self.beat_divs:
            return max(1, int(self.beat_divs[m]))
        ts_m = self.time_sigs[m]
        return max(1, int(round(ts_m.quarters_per_beat * DIVISIONS_PER_QUARTER)))

    def tempo_qpb_for(self, m: int) -> float:
        if self.tempo_qpb is not None and m in self.tempo_qpb:
            return max(0.0625, float(self.tempo_qpb[m]))
        return max(0.0625, float(self.time_sigs[m].quarters_per_beat))

    def grid_qpb_for(self, m: int) -> float:
        if self.grid_qpb is not None and m in self.grid_qpb:
            return max(0.0625, float(self.grid_qpb[m]))
        return self.tempo_qpb_for(m)

    def phase_offset_for(self, m: int) -> int:
        return int(self.pickup_phase_div) if m == 0 else 0

    def div_to_measure_rel(self, d: int) -> Tuple[int, int]:
        nl = self._native_layout
        if nl is None:
            nl = _native.NativeMeasureLayout(
                self.first_measure,
                self.last_measure,
                self.starts,
                self.ends,
                self.total_divs,
            )
            object.__setattr__(self, "_native_layout", nl)
        return nl.div_to_measure_rel(int(d))


def _seg_from_tuple(item: Tuple[Tuple[object, ...], Tuple[object, ...]]) -> _MeasureNoteSeg:
    a, b = item
    return _MeasureNoteSeg(
        measure=int(a[0]),  # type: ignore[arg-type]
        onset_div=int(a[1]),  # type: ignore[arg-type]
        global_onset_div=int(a[2]),  # type: ignore[arg-type]
        dur_div=int(a[3]),  # type: ignore[arg-type]
        pitch=int(a[4]),  # type: ignore[arg-type]
        step=str(a[5]),
        alter=int(a[6]),  # type: ignore[arg-type]
        octave=int(a[7]),  # type: ignore[arg-type]
        staff=int(a[8]),  # type: ignore[arg-type]
        voice=int(b[0]),  # type: ignore[arg-type]
        tie_group_id=int(b[1]),  # type: ignore[arg-type]
        tie_start=bool(b[2]),
        tie_stop=bool(b[3]),
        accidental=str(b[4]) if b[4] is not None else None,
        staccato=bool(b[5]),
        arpeggiate_dir=str(b[6]) if b[6] is not None else None,
        arpeggiate_group_id=int(b[7]) if b[7] is not None else None,  # type: ignore[arg-type]
    )


def _layout_from_tuple(raw: Tuple[object, ...]) -> _MeasureLayout:
    (
        first_m,
        last_m,
        starts,
        ends,
        ts_pairs,
        total_divs,
        beat_divs,
        tempo_qpb,
        grid_qpb,
        pickup_phase_div,
        native_handle,
    ) = raw
    time_sigs = {
        int(m): TimeSignature(int(pair[0]), int(pair[1]))
        for m, pair in ts_pairs.items()  # type: ignore[union-attr]
    }
    return _MeasureLayout(
        first_measure=int(first_m),  # type: ignore[arg-type]
        last_measure=int(last_m),  # type: ignore[arg-type]
        starts=dict(starts),  # type: ignore[arg-type]
        ends=dict(ends),  # type: ignore[arg-type]
        time_sigs=time_sigs,
        total_divs=int(total_divs),  # type: ignore[arg-type]
        beat_divs=dict(beat_divs),  # type: ignore[arg-type]
        tempo_qpb=dict(tempo_qpb),  # type: ignore[arg-type]
        grid_qpb=dict(grid_qpb),  # type: ignore[arg-type]
        pickup_phase_div=int(pickup_phase_div),  # type: ignore[arg-type]
        _native_layout=native_handle,
    )


def _diatonic_step(step: str, octave: int) -> int:
    return int(_native.musicxml_diatonic_step(str(step), int(octave)))


def _ledger_lines(diatonic: int, clef: str) -> int:
    return int(_native.musicxml_ledger_lines(int(diatonic), str(clef)))


def _sweepline_interval_costs(
    intervals: Sequence[Tuple[int, int, int, int]],
    denom: float,
) -> Tuple[float, float]:
    ct, cb = _native.musicxml_sweepline_interval_costs(
        [(int(s), int(e), int(p), int(d)) for s, e, p, d in intervals],
        float(denom),
    )
    return float(ct), float(cb)


def _time_sig_for_bar(
    bar_0based: int,
    default_ts: TimeSignature,
    metre_segments: Optional[Sequence[Tuple[int, int, TimeSignature]]],
) -> TimeSignature:
    num, den = _native.musicxml_time_sig_for_bar(
        int(bar_0based), default_ts, list(metre_segments) if metre_segments else None
    )
    return TimeSignature(int(num), int(den))


def _sync_time_sig_for_measure_length(m_len: int, nominal_ts: TimeSignature) -> TimeSignature:
    num, den = _native.musicxml_sync_time_sig_for_measure_length(int(m_len), nominal_ts)
    return TimeSignature(int(num), int(den))


def _key_for_bar(
    bar_0based: int,
    default_fifths: int,
    default_mode: str = "major",
    key_segments: Optional[Sequence[Tuple[int, int, int, str]]] = None,
) -> Tuple[int, str]:
    kf, km = _native.musicxml_key_for_bar(
        int(bar_0based),
        int(default_fifths),
        str(default_mode or "major"),
        [(int(s), int(e), int(f), str(m)) for s, e, f, m in key_segments] if key_segments else None,
    )
    return int(kf), str(km)


def _metronome_beat_unit(ts: TimeSignature, qpb: Optional[float] = None) -> Tuple[str, bool]:
    unit, dotted = _native.musicxml_metronome_beat_unit(ts, float(qpb) if qpb is not None else None)
    return str(unit), bool(dotted)


def _format_sound_tempo(beat_bpm: float, qpb: float) -> str:
    return str(_native.musicxml_format_sound_tempo(float(beat_bpm), float(qpb)))


def _beat_to_sec_for_grid(grid: object, beat_pos: float) -> float:
    return float(_native.musicxml_beat_to_sec_for_grid(grid, float(beat_pos)))


def estimate_tempo_segments(
    grid: object,
    *,
    min_segment_bars: int = 4,
    min_rel_jump: float = 0.15,
    l2_penalty: float = 0.060,
    metre_qpb_segments: Optional[Sequence[Tuple[int, int, float]]] = None,
) -> List[Tuple[int, int, float]]:
    """Detect sustained mid-piece section tempo changes from a `BeatGrid` or `BeatGridV2`."""
    qpb_arg = (
        [(int(s), int(e), max(0.0625, float(q))) for s, e, q in metre_qpb_segments]
        if metre_qpb_segments is not None
        else None
    )
    return list(
        _native.musicxml_estimate_tempo_segments(
            grid,
            int(min_segment_bars),
            float(min_rel_jump),
            float(l2_penalty),
            qpb_arg,
        )
    )


def _resolve_tempo_by_measure(
    result: ScoreResult,
    unfolded_layout: _MeasureLayout,
    measure_pairs: Sequence[Tuple[int, int]],
    tempo_segments: Optional[Sequence[Tuple[int, int, float]]] = None,
) -> Dict[int, float]:
    t_arg = (
        [(int(s), int(e), float(b)) for s, e, b in tempo_segments]
        if tempo_segments is not None
        else None
    )
    return dict(
        _native.musicxml_resolve_tempo_by_measure(
            result,
            unfolded_layout,
            [(int(a), int(b)) for a, b in measure_pairs],
            t_arg,
        )
    )


def _build_measure_layout(
    result: ScoreResult,
    *,
    grid_v2: Optional[object] = None,
) -> _MeasureLayout:
    return _layout_from_tuple(_native.musicxml_build_measure_layout(result, grid_v2))


def build_measure_map(
    score_result: ScoreResult,
    grid_v2: Optional[object] = None,
) -> List[Dict[str, object]]:
    """Build per-measure timeline mapping using exact MusicXML writer layout/pickup-trim rules."""
    return list(_native.musicxml_build_measure_map(score_result, grid_v2))


def _decompose_span_for_metre(
    start_div: int,
    end_div: int,
    ts_m: TimeSignature,
    beat_divs: int,
    m_len: int,
    *,
    is_rest: bool = False,
    is_pickup: bool = False,
    phase_offset: int = 0,
) -> List[Tuple[int, int]]:
    return list(
        _native.musicxml_decompose_span_for_metre(
            int(start_div),
            int(end_div),
            ts_m,
            int(beat_divs),
            int(m_len),
            bool(is_rest),
            bool(is_pickup),
            int(phase_offset),
        )
    )


def _split_notes_into_measures(
    result: ScoreResult,
    layout: Optional[_MeasureLayout] = None,
    arpeggiate_by_index: Optional[Mapping[int, str]] = None,
    arpeggiate_group_by_index: Optional[Mapping[int, int]] = None,
) -> Tuple[Dict[int, List[_MeasureNoteSeg]], _MeasureLayout]:
    arp_arg = {int(k): str(v) for k, v in arpeggiate_by_index.items()} if arpeggiate_by_index else None
    gid_arg = {int(k): int(v) for k, v in arpeggiate_group_by_index.items()} if arpeggiate_group_by_index else None
    raw_segs, opt_layout = _native.musicxml_split_notes_into_measures(
        result, layout, arp_arg, gid_arg
    )
    segs_by_m: Dict[int, List[_MeasureNoteSeg]] = defaultdict(list)
    for m, seg_tups in raw_segs.items():
        segs_by_m[int(m)] = [_seg_from_tuple(t) for t in seg_tups]
    out_layout = layout if layout is not None else _layout_from_tuple(opt_layout)
    return segs_by_m, out_layout


def _build_reconciled_chord_records(
    segs_by_measure: Mapping[int, Sequence[_MeasureNoteSeg]],
    layout: _MeasureLayout,
) -> Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]]:
    raw_recs = _native.musicxml_build_reconciled_chord_records(dict(segs_by_measure), layout)
    out: Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]] = {}
    for k, recs in raw_recs.items():
        out[k] = [(int(on_d), int(dur_d), [_seg_from_tuple(t) for t in chord]) for on_d, dur_d, chord in recs]
    return out


def _reconcile_arpeggios_for_osmd(
    records_by_msv: Mapping[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]],
) -> List[Tuple[int, int, int]]:
    updated_recs, arp_text = _native.musicxml_reconcile_arpeggios_for_osmd(records_by_msv)
    for k, recs in records_by_msv.items():
        new_recs = updated_recs.get(k)
        if new_recs is None:
            continue
        for (_on, _dur, chord), (_n_on, _n_dur, new_chord) in zip(recs, new_recs):
            for seg, new_tup in zip(chord, new_chord):
                b = new_tup[1]
                seg.arpeggiate_dir = str(b[6]) if b[6] is not None else None
                seg.arpeggiate_group_id = int(b[7]) if b[7] is not None else None
    return list(arp_text)


def _parse_clef_segments_metadata(
    raw_clef_segs: object,
    num_bars: int,
) -> Dict[int, List[Tuple[int, int, str]]]:
    return dict(_native.musicxml_parse_clef_segments_metadata(raw_clef_segs, int(num_bars)))


def estimate_clef_segments(
    notes: Sequence[QuantizedNote],
    *,
    num_bars: Optional[int] = None,
    quarters_per_bar: float = 4.0,
    pickup_quarters: Optional[float] = None,
    switch_cost: float = 1.5,
    init_penalty: Optional[float] = None,
    terminal_penalty: Optional[float] = None,
    layout: Optional[_MeasureLayout] = None,
    records_by_msv: Optional[
        Dict[Tuple[int, int, int], List[Tuple[int, int, List[_MeasureNoteSeg]]]]
    ] = None,
) -> Dict[int, List[Tuple[int, int, str]]]:
    """Estimate deterministic per-staff clef segments (`'treble'` G2 vs `'bass'` F4) via 2-state Viterbi DP."""
    return dict(
        _native.musicxml_estimate_clef_segments(
            notes,
            int(num_bars) if num_bars is not None else None,
            float(quarters_per_bar),
            float(pickup_quarters) if pickup_quarters is not None else None,
            float(switch_cost),
            float(init_penalty) if init_penalty is not None else None,
            float(terminal_penalty) if terminal_penalty is not None else None,
            layout,
            records_by_msv,
        )
    )


def _build_reconciled_qnotes_for_layout(
    records_by_msv: Mapping[Tuple[int, int, int], Sequence[Tuple[int, int, List[_MeasureNoteSeg]]]],
    grace_by_msv: Mapping[Tuple[int, int, int], Mapping[int, Sequence[_MeasureGraceNote]]],
    layout: _MeasureLayout,
    *,
    blocked_boundary_divs: Sequence[int] = (),
    source_notes: Optional[Sequence[QuantizedNote]] = None,
) -> List[QuantizedNote]:
    tups = _native.musicxml_build_reconciled_qnotes_for_layout(
        dict(records_by_msv),
        dict(grace_by_msv) if grace_by_msv else None,
        layout,
        [int(b) for b in blocked_boundary_divs],
        list(source_notes) if source_notes is not None else None,
    )
    out: List[QuantizedNote] = []
    for a, b in tups:
        out.append(
            QuantizedNote(
                note_id=str(a[0]),
                pitch=int(a[1]),
                onset_sec=float(a[2]),
                offset_sec=float(a[3]),
                velocity=int(a[4]),
                onset_beat=float(a[5]),
                duration_beat=float(a[6]),
                onset_quarter=float(a[7]),
                duration_quarter=float(a[8]),
                measure=int(a[9]),
                beat_in_measure=float(b[0]),
                subdivision=int(b[1]),
                staff=int(b[2]),
                voice=int(b[3]),
                step=str(b[4]),
                alter=int(b[5]),
                octave=int(b[6]),
                is_grace=bool(b[7]),
                is_staccato=bool(b[8]),
                under_pedal=bool(b[9]),
            )
        )
    return out


# MusicXML 3.1 DTD sequence for <!ELEMENT attributes ...>: (rank, allow_multiple)
_ATTRIBUTES_DTD_ORDER: Dict[str, Tuple[int, bool]] = {
    "footnote": (0, False),
    "level": (1, False),
    "divisions": (2, False),
    "key": (3, True),
    "time": (4, True),
    "staves": (5, False),
    "part-symbol": (6, False),
    "instruments": (7, False),
    "clef": (8, True),
    "staff-details": (9, True),
    "transpose": (10, True),
    "directive": (11, True),
    "measure-style": (12, True),
}

_CLEF_CHILD_DTD_RANK: Dict[str, int] = {
    "sign": 0,
    "line": 1,
    "clef-octave-change": 2,
}


def _validate_attributes_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD child order and cardinalities for `<attributes>` and `<clef>`."""
    for attrs in root.findall(".//measure/attributes"):
        last_rank = -1
        seen_singletons: set[str] = set()
        for child in attrs:
            spec = _ATTRIBUTES_DTD_ORDER.get(child.tag)
            if spec is None:
                return False
            rank, allow_multiple = spec
            if rank < last_rank:
                return False
            if not allow_multiple:
                if child.tag in seen_singletons:
                    return False
                seen_singletons.add(child.tag)
            if child.tag == "clef":
                clef_children = list(child)
                if not clef_children or clef_children[0].tag != "sign" or not (clef_children[0].text or "").strip():
                    return False
                prev_clef_rank = -1
                for sub in clef_children:
                    sub_rank = _CLEF_CHILD_DTD_RANK.get(sub.tag)
                    if sub_rank is None or sub_rank <= prev_clef_rank:
                        return False
                    prev_clef_rank = sub_rank
            last_rank = rank
    return True


_NOTE_CHILD_DTD_RANK: Dict[str, int] = {
    "grace": 0,
    "cue": 0,
    "chord": 1,
    "pitch": 2,
    "unpitched": 2,
    "rest": 2,
    "duration": 3,
    "tie": 4,
    "instrument": 5,
    "footnote": 6,
    "level": 7,
    "voice": 8,
    "type": 9,
    "dot": 10,
    "accidental": 11,
    "time-modification": 12,
    "stem": 13,
    "notehead": 14,
    "notehead-text": 15,
    "staff": 16,
    "beam": 17,
    "notations": 18,
    "lyric": 19,
    "play": 20,
}


_NOTATIONS_CHOICE_TAGS: frozenset[str] = frozenset(
    {
        "tied",
        "slur",
        "tuplet",
        "glissando",
        "slide",
        "ornaments",
        "technical",
        "articulations",
        "dynamics",
        "fermata",
        "arpeggiate",
        "non-arpeggiate",
        "accidental-mark",
        "other-notation",
    }
)


def _validate_notes_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD invariants & child element ordering for `<note>` and `<notations>` elements."""
    for note_el in root.findall(".//measure/note"):
        children = list(note_el)
        if not children:
            return False
        tags = [c.tag for c in children]
        has_grace = "grace" in tags
        has_duration = "duration" in tags
        has_rest = "rest" in tags
        if has_grace:
            # Per MusicXML 3.1 DTD: <grace> MUST come first and MUST NOT have <duration> or <rest>
            if tags[0] != "grace" or has_duration or has_rest:
                return False
            if "chord" in tags and tags[1] != "chord":
                return False
        else:
            if not has_duration:
                return False
        prev_rank = -1
        for tag in tags:
            rank = _NOTE_CHILD_DTD_RANK.get(tag)
            if rank is None or rank < prev_rank:
                return False
            prev_rank = rank
        for not_el in note_el.findall("notations"):
            seen_footnote = False
            seen_level = False
            in_choice = False
            for sub in not_el:
                stag = sub.tag
                if stag == "footnote":
                    if seen_footnote or seen_level or in_choice:
                        return False
                    seen_footnote = True
                elif stag == "level":
                    if seen_level or in_choice:
                        return False
                    seen_level = True
                elif stag in _NOTATIONS_CHOICE_TAGS:
                    in_choice = True
                    if stag == "arpeggiate":
                        if has_rest:
                            return False
                        arp_dir = sub.get("direction")
                        if arp_dir is not None and arp_dir not in ("up", "down"):
                            return False
                        arp_num = sub.get("number")
                        if arp_num is not None and arp_num not in ("1", "2", "3", "4", "5", "6"):
                            return False
                else:
                    return False
    return True


_LEGAL_BAR_STYLES: frozenset[str] = frozenset(
    {
        "regular",
        "dotted",
        "dashed",
        "heavy",
        "light-light",
        "light-heavy",
        "heavy-light",
        "heavy-heavy",
        "tick",
        "short",
        "none",
    }
)

# MusicXML 3.1 DTD sequence for <!ELEMENT barline ...>: (rank, max_count)
_BARLINE_CHILD_DTD_ORDER: Dict[str, Tuple[int, int]] = {
    "bar-style": (0, 1),
    "footnote": (1, 1),
    "level": (2, 1),
    "wavy-line": (3, 1),
    "segno": (4, 1),
    "coda": (5, 1),
    "fermata": (6, 2),
    "ending": (7, 1),
    "repeat": (8, 1),
}


def _validate_barlines_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD invariants for `<barline>` position, child order, styles, and endings."""
    for part in root.findall(".//part"):
        open_ending: Optional[str] = None
        for m_el in part.findall("measure"):
            children = list(m_el)
            n_ch = len(children)
            for idx, child in enumerate(children):
                if child.tag != "barline":
                    continue
                loc = (child.get("location") or "right").strip()
                if loc not in ("left", "right", "middle"):
                    return False
                if loc == "left" and idx != 0:
                    return False
                if loc == "right" and idx != n_ch - 1:
                    return False

                last_rank = -1
                counts: Dict[str, int] = defaultdict(int)
                for sub in child:
                    spec = _BARLINE_CHILD_DTD_ORDER.get(sub.tag)
                    if spec is None:
                        return False
                    rank, max_cnt = spec
                    if rank < last_rank:
                        return False
                    counts[sub.tag] += 1
                    if counts[sub.tag] > max_cnt:
                        return False
                    if sub.tag == "bar-style":
                        if (sub.text or "").strip() not in _LEGAL_BAR_STYLES:
                            return False
                    elif sub.tag == "ending":
                        num = (sub.get("number") or "").strip()
                        etype = (sub.get("type") or "").strip()
                        if not num or etype not in ("start", "stop", "discontinue"):
                            return False
                        if etype == "start":
                            if open_ending is not None:
                                return False
                            open_ending = num
                        else:
                            if open_ending != num:
                                return False
                            open_ending = None
                    elif sub.tag == "repeat":
                        rdir = (sub.get("direction") or "").strip()
                        if rdir not in ("forward", "backward"):
                            return False
                    last_rank = rank
        if open_ending is not None:
            return False
    return True


_DIRECTION_CHILD_DTD_RANK: Dict[str, Tuple[int, bool]] = {
    "direction-type": (0, True),
    "offset": (1, False),
    "footnote": (2, False),
    "level": (3, False),
    "voice": (4, False),
    "staff": (5, False),
    "sound": (6, False),
}


_DIRECTION_TYPE_REPEATABLE: frozenset[str] = frozenset({"rehearsal", "segno", "coda", "dynamics", "percussion"})
_DIRECTION_TYPE_TEXT_SYM: frozenset[str] = frozenset({"words", "symbol"})
_DIRECTION_TYPE_SINGLETONS: frozenset[str] = frozenset(
    {
        "wedge",
        "dashes",
        "bracket",
        "pedal",
        "metronome",
        "octave-shift",
        "harp-pedals",
        "damp",
        "damp-all",
        "eyeglasses",
        "string-mute",
        "scordatura",
        "image",
        "principal-voice",
        "accordion-registration",
        "staff-divide",
        "other-direction",
    }
)


_VALID_DYNAMICS_CHILD_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "pp",
        "ppp",
        "pppp",
        "ppppp",
        "pppppp",
        "f",
        "ff",
        "fff",
        "ffff",
        "fffff",
        "ffffff",
        "mp",
        "mf",
        "sf",
        "sfp",
        "sfpp",
        "fp",
        "rf",
        "rfz",
        "sfz",
        "sffz",
        "fz",
        "n",
        "pf",
        "sfzp",
        "other-dynamics",
    }
)


def _validate_directions_dtd_order(root: ET.Element) -> bool:
    """Check MusicXML 3.1 DTD child order for `<direction>` and balanced wedges/octave-shifts."""
    _valid_num_levels = {"1", "2", "3", "4", "5", "6"}
    for part in root.findall(".//part"):
        open_wedges: set[str] = set()
        open_ottavas: Dict[str, str] = {}
        for m_el in part.findall("measure"):
            for child in m_el:
                if child.tag == "attributes":
                    for clef_el in child.findall("clef"):
                        st_num = (clef_el.get("number") or "1").strip()
                        if any(st == st_num for st in open_ottavas.values()):
                            return False
                    continue
                if child.tag != "direction":
                    continue
                sub_children = list(child)
                if not sub_children or sub_children[0].tag != "direction-type":
                    return False
                last_rank = -1
                seen_singletons: set[str] = set()
                dir_staff = (child.findtext("staff") or "1").strip()
                for sub in sub_children:
                    spec = _DIRECTION_CHILD_DTD_RANK.get(sub.tag)
                    if spec is None:
                        return False
                    rank, allow_multiple = spec
                    if rank < last_rank:
                        return False
                    if not allow_multiple:
                        if sub.tag in seen_singletons:
                            return False
                        seen_singletons.add(sub.tag)
                    last_rank = rank
                    if sub.tag == "direction-type":
                        if sub.text and sub.text.strip():
                            return False
                        dt_kids = list(sub)
                        if not dt_kids:
                            return False
                        dt_tags = [k.tag for k in dt_kids]
                        if not (
                            all(t in _DIRECTION_TYPE_TEXT_SYM for t in dt_tags)
                            or (dt_tags[0] in _DIRECTION_TYPE_REPEATABLE and all(t == dt_tags[0] for t in dt_tags))
                            or (len(dt_tags) == 1 and dt_tags[0] in _DIRECTION_TYPE_SINGLETONS)
                        ):
                            return False
                        for dt_k in dt_kids:
                            if dt_k.tail and dt_k.tail.strip():
                                return False
                            if dt_k.tag == "wedge":
                                w_t = (dt_k.get("type") or "").strip()
                                w_num = (dt_k.get("number") or "1").strip()
                                if w_num not in _valid_num_levels:
                                    return False
                                if w_t in ("crescendo", "diminuendo"):
                                    if w_num in open_wedges:
                                        return False
                                    open_wedges.add(w_num)
                                elif w_t == "stop":
                                    if w_num not in open_wedges:
                                        return False
                                    open_wedges.remove(w_num)
                                elif w_t == "continue":
                                    if w_num not in open_wedges:
                                        return False
                                else:
                                    return False
                            elif dt_k.tag == "octave-shift":
                                o_t = (dt_k.get("type") or "").strip()
                                o_num = (dt_k.get("number") or "1").strip()
                                if o_num not in _valid_num_levels:
                                    return False
                                if o_t in ("up", "down"):
                                    if o_num in open_ottavas:
                                        return False
                                    open_ottavas[o_num] = dir_staff
                                elif o_t == "stop":
                                    if open_ottavas.get(o_num) != dir_staff:
                                        return False
                                    del open_ottavas[o_num]
                                elif o_t == "continue":
                                    if open_ottavas.get(o_num) != dir_staff:
                                        return False
                                else:
                                    return False
                            elif dt_k.tag == "dynamics":
                                if dt_k.text and dt_k.text.strip():
                                    return False
                                for d_child in dt_k:
                                    if d_child.tag not in _VALID_DYNAMICS_CHILD_TAGS:
                                        return False
                                    if len(list(d_child)) > 0:
                                        return False
                                    if d_child.tag != "other-dynamics" and d_child.text:
                                        return False
                                    if d_child.tail and d_child.tail.strip():
                                        return False
        if open_wedges or open_ottavas:
            return False
    return True


def _prepare_musicxml_render_bytes(
    result: ScoreResult,
    repeat_config: Optional[RepeatConfig] = None,
    *,
    arpeggio_config: Optional[RolledChordConfig] = None,
    simplify: Optional[str] = None,
    simplify_config: Optional[SimplifyConfig] = None,
) -> bytes:
    """Delegate simplify, arpeggio rollback, repeat detection, engraving, and XML serialization to Rust."""
    has_simplify = simplify is not None or simplify_config is not None
    xml_bytes, updated_repeat_map = _native.engrave_score_to_musicxml_bytes(
        result,
        repeat_config,
        arpeggio_config=arpeggio_config,
        simplify=simplify,
        simplify_config=simplify_config,
        max_bar_vel_diff=28.0,
    )
    if (
        updated_repeat_map is not None
        and not has_simplify
        and repeat_config is None
        and isinstance(result.metadata, dict)
    ):
        result.metadata["repeat_map"] = updated_repeat_map
    return bytes(xml_bytes)


def build_musicxml_tree(
    result: ScoreResult,
    repeat_config: Optional[RepeatConfig] = None,
    *,
    arpeggio_config: Optional[RolledChordConfig] = None,
    simplify: Optional[str] = None,
    simplify_config: Optional[SimplifyConfig] = None,
) -> ET.ElementTree:
    """Build a valid MusicXML 3.1 ElementTree for a two-staff piano ScoreResult."""
    xml_bytes = _prepare_musicxml_render_bytes(
        result,
        repeat_config=repeat_config,
        arpeggio_config=arpeggio_config,
        simplify=simplify,
        simplify_config=simplify_config,
    )
    return ET.ElementTree(ET.fromstring(xml_bytes))


def export_musicxml(
    result: ScoreResult,
    output_path: Path,
    repeat_config: Optional[RepeatConfig] = None,
    *,
    arpeggio_config: Optional[RolledChordConfig] = None,
    simplify: Optional[str] = None,
    simplify_config: Optional[SimplifyConfig] = None,
) -> Path:
    """Write a ScoreResult to a MusicXML file with proper XML declaration and DOCTYPE."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = _prepare_musicxml_render_bytes(
        result,
        repeat_config=repeat_config,
        arpeggio_config=arpeggio_config,
        simplify=simplify,
        simplify_config=simplify_config,
    )
    output_path.write_bytes(xml_bytes)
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
    wedge_starts = len(root.findall(".//wedge[@type='crescendo']")) + len(root.findall(".//wedge[@type='diminuendo']"))
    wedge_stops = len(root.findall(".//wedge[@type='stop']"))
    octave_shift_starts = len(root.findall(".//octave-shift[@type='up']")) + len(root.findall(".//octave-shift[@type='down']"))
    octave_shift_stops = len(root.findall(".//octave-shift[@type='stop']"))
    measures = root.findall(".//measure")
    max_attrs_per_measure = max((len(m.findall("attributes")) for m in measures), default=0)
    attributes_dtd_valid = _validate_attributes_dtd_order(root)
    notes_dtd_valid = _validate_notes_dtd_order(root)
    barlines_dtd_valid = _validate_barlines_dtd_order(root)
    directions_dtd_valid = _validate_directions_dtd_order(root)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_score = pt.load_score(str(path))
        pt_notes = pt.score.merge_parts(pt_score).note_array()
        m21_score = music21.converter.parse(str(path))
        m21_notes = list(m21_score.recurse().notes)

    valid = (
        (tie_starts == tie_stops)
        and (pedal_starts == pedal_stops)
        and (wedge_starts == wedge_stops)
        and (octave_shift_starts == octave_shift_stops)
        and (max_attrs_per_measure <= 1)
        and attributes_dtd_valid
        and notes_dtd_valid
        and barlines_dtd_valid
        and directions_dtd_valid
    )
    return {
        "path": str(path),
        "partitura_notes": int(len(pt_notes)),
        "music21_note_or_chord_objs": int(len(m21_notes)),
        "tie_starts": tie_starts,
        "tie_stops": tie_stops,
        "pedal_starts": pedal_starts,
        "pedal_stops": pedal_stops,
        "wedge_starts": wedge_starts,
        "wedge_stops": wedge_stops,
        "octave_shift_starts": octave_shift_starts,
        "octave_shift_stops": octave_shift_stops,
        "max_attributes_per_measure": int(max_attrs_per_measure),
        "attributes_dtd_valid": bool(attributes_dtd_valid),
        "notes_dtd_valid": bool(notes_dtd_valid),
        "barlines_dtd_valid": bool(barlines_dtd_valid),
        "directions_dtd_valid": bool(directions_dtd_valid),
        "valid": bool(valid),
    }

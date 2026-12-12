"""Phase 2 Rust engraving interpretation unit and Phase 0 fixture differential parity tests."""

from __future__ import annotations

import copy
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from scorer import _native
from scorer.dynamics import (
    DYNAMIC_MARKINGS,
    DynamicEvent,
    WedgeEvent,
    estimate_dynamics_and_wedges,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.musicxml import _build_measure_layout, build_musicxml_tree, estimate_clef_segments
from scorer.ornaments import (
    RolledChordConfig,
    RolledChordGroup,
    RolledChordNoteAdjustment,
    RolledChordResult,
    detect_rolled_chords,
)
from scorer.ottava import (
    DEFAULT_OTTAVA_BIAS_8VA,
    DEFAULT_OTTAVA_BIAS_8VB,
    DEFAULT_OTTAVA_COST_8VA,
    DEFAULT_OTTAVA_COST_8VB,
    DEFAULT_OTTAVA_NEURAL_WEIGHT,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB,
    OttavaSpan,
    _clef_for_bar,
    _span_beats,
    clone_note_ottava_probs,
    estimate_ottava_spans,
    resolve_note_ottava_probs,
)
from scorer.quantize import DIVISIONS_PER_QUARTER
from scorer.types import BeatGrid, PedalLine, QuantizedNote, ScoreResult, TimeSignature

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures"
)
GOLDEN_DIR = FIXTURE_DIR / "pipeline_golden"

_EXPECTED_GOLDEN_INTERP: Dict[str, Dict[str, Any]] = {
    "synth_adversarial": {
        "dynamics": [DynamicEvent(measure=0, onset_div=0, staff=1, marking="f")],
        "wedges": [],
        "ottavas": [
            OttavaSpan(
                staff=1,
                start_measure=3,
                start_div=0,
                end_measure=6,
                end_div=96,
                shift_type="down",
                size=8,
            )
        ],
        "rolled_group_count": 0,
    },
    "asap_shi05m_clean": {
        "dynamics": [
            DynamicEvent(measure=1, onset_div=24, staff=1, marking="p"),
            DynamicEvent(measure=4, onset_div=0, staff=1, marking="mp"),
            DynamicEvent(measure=14, onset_div=0, staff=1, marking="mf"),
            DynamicEvent(measure=47, onset_div=24, staff=1, marking="mp"),
        ],
        "wedges": [
            WedgeEvent(
                start_measure=30,
                start_div=0,
                end_measure=32,
                end_div=96,
                kind="crescendo",
            )
        ],
        "ottavas": [],
        "rolled_group_count": 0,
    },
    "asap_shi05m_v050": {
        "dynamics": [
            DynamicEvent(measure=1, onset_div=12, staff=1, marking="p"),
            DynamicEvent(measure=4, onset_div=0, staff=1, marking="mp"),
            DynamicEvent(measure=7, onset_div=0, staff=1, marking="mf"),
            DynamicEvent(measure=23, onset_div=60, staff=1, marking="mp"),
        ],
        "wedges": [
            WedgeEvent(
                start_measure=15,
                start_div=0,
                end_measure=16,
                end_div=48,
                kind="crescendo",
            )
        ],
        "ottavas": [],
        "rolled_group_count": 0,
    },
}


def _simple_grid(
    num_bars: int,
    *,
    bpm: float = 120.0,
    ts: TimeSignature = TimeSignature(4, 4),
    pickup_beats: int = 0,
) -> BeatGrid:
    ibi = 60.0 / bpm
    bpb = ts.beats_per_bar
    beats_sec: List[float] = []
    downbeats: List[int] = []
    t = 0.0
    for _ in range(pickup_beats):
        beats_sec.append(t)
        t += ibi
    for _ in range(num_bars):
        downbeats.append(len(beats_sec))
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    beats_sec.append(t)
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in downbeats],
        downbeat_indices=downbeats,
        time_signature=ts,
        pickup_beats=pickup_beats,
        tempo_bpm_median=bpm,
    )


def _qn(
    nid: str,
    pitch: int,
    on_q: float,
    dur_q: float,
    *,
    onset_sec: Optional[float] = None,
    offset_sec: Optional[float] = None,
    velocity: int = 76,
    measure: int = 1,
    bib: float = 0.0,
    staff: int = 1,
    voice: int = 1,
    step: str = "C",
    alter: int = 99,  # force default spelling unless explicitly valid
    octave: int = 4,
    under_pedal: bool = False,
    is_grace: bool = False,
    bpm: float = 120.0,
) -> QuantizedNote:
    sec_per_q = 60.0 / bpm
    t_on = float(on_q * sec_per_q) if onset_sec is None else float(onset_sec)
    t_off = t_on + float(dur_q * sec_per_q) if offset_sec is None else float(offset_sec)
    return QuantizedNote(
        note_id=nid,
        pitch=int(pitch),
        onset_sec=t_on,
        offset_sec=t_off,
        velocity=int(velocity),
        onset_beat=float(on_q),
        duration_beat=float(dur_q),
        onset_quarter=float(on_q),
        duration_quarter=float(dur_q),
        measure=int(measure),
        beat_in_measure=float(bib),
        subdivision=4,
        staff=int(staff),
        voice=int(voice),
        step=step,
        alter=alter,
        octave=octave,
        under_pedal=bool(under_pedal),
        is_grace=bool(is_grace),
    )


def _duck_layout(bar_quarters: List[int]) -> object:
    """Minimal duck-typed layout without `.length()` matching `_SimpleLayout` callers."""
    divs_per_bar = [int(q) * DIVISIONS_PER_QUARTER for q in bar_quarters]
    starts: Dict[int, int] = {}
    ends: Dict[int, int] = {}
    cur = 0
    for idx, dlen in enumerate(divs_per_bar, start=1):
        starts[idx] = cur
        cur += dlen
        ends[idx] = cur

    class _DuckLayout:
        first_measure = 1
        last_measure = len(divs_per_bar)
        total_divs = cur

        def __init__(self) -> None:
            self.starts = starts
            self.ends = ends

        def div_to_measure_rel(self, div: int) -> Tuple[int, int]:
            for m_i in range(1, self.last_measure + 1):
                if div < self.ends[m_i] or m_i == self.last_measure:
                    return m_i, div - self.starts[m_i]
            return self.last_measure, 0

        def beat_divs_for(self, _m: int) -> int:
            return DIVISIONS_PER_QUARTER

    return _DuckLayout()


def _load_golden_score(name: str) -> ScoreResult:
    raw = json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))
    gv2_d = raw["grid_v2"]
    gv2 = BeatGridV2(
        beats_sec=gv2_d["beats_sec"],
        downbeat_indices=gv2_d["downbeat_indices"],
        metre_segments=[MetreSegment(**s) for s in gv2_d["metre_segments"]],
        pickup_beats=gv2_d.get("pickup_beats", 0),
        tempo_bpm_median=gv2_d.get("tempo_bpm_median", 120.0),
    )
    sc = raw["score"]
    meta = dict(sc["metadata"])
    if "metre_segments" in meta:
        meta["metre_segments"] = [
            (s, e, TimeSignature(**ts) if isinstance(ts, dict) else TimeSignature.parse(ts))
            for s, e, ts in meta["metre_segments"]
        ]
    notes = [QuantizedNote(**n) for n in sc["notes"]]
    peds = [PedalLine(**p) for p in sc["pedal_lines"]]
    return ScoreResult(
        beat_grid=gv2,  # type: ignore[arg-type]
        key_fifths=sc["key_fifths"],
        key_mode=sc["key_mode"],
        notes=notes,
        pedal_lines=peds,
        title=name,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# 1. Native Rust wrapper unit & edge-case tests
# ---------------------------------------------------------------------------


def test_dynamics_edge_cases_and_permutation_invariance() -> None:
    assert DYNAMIC_MARKINGS == ("pp", "p", "mp", "mf", "f", "ff")
    empty_lay = _duck_layout([4, 4])
    assert estimate_dynamics_and_wedges([], empty_lay) == ([], [])

    # Grace-only notes produce no dynamics/wedges
    gr_only = [_qn("g0", 72, 0.0, 0.0, is_grace=True)]
    assert estimate_dynamics_and_wedges(gr_only, empty_lay) == ([], [])

    # Empty layout (last_measure < first_measure) returns empty cleanly
    class _EmptyRangeLayout:
        first_measure = 1
        last_measure = 0
        total_divs = 0
        starts: Dict[int, int] = {}
        ends: Dict[int, int] = {}

    assert estimate_dynamics_and_wedges([_qn("n0", 72, 0.0, 1.0)], _EmptyRangeLayout()) == ([], [])

    # Standalone terminal fade-out wedge across 6 beats with LH carryover and no dynamic jump at end
    fade_notes: List[QuantizedNote] = []
    fade_vels = [90, 90, 88, 86, 82, 76, 70, 64, 60, 60, 60, 60]
    for k, v in enumerate(fade_vels):
        m = (k // 4) + 1
        bib = float(k % 4)
        fade_notes.append(_qn(f"rh_{k}", 76 + (k % 2), float(k), 1.0, velocity=v, measure=m, bib=bib, staff=1))
        fade_notes.append(_qn(f"lh_{k}", 48, float(k), 1.0, velocity=max(30, v - 8), measure=m, bib=bib, staff=2))
    lay_fade = _build_measure_layout(ScoreResult(_simple_grid(3), 0, "major", fade_notes, []))
    dyns_f, wedges_f = estimate_dynamics_and_wedges(fade_notes, lay_fade)
    assert len(dyns_f) >= 1 and isinstance(dyns_f[0], DynamicEvent)
    assert any(isinstance(w, WedgeEvent) and w.kind == "diminuendo" for w in wedges_f)

    # Permutation invariance: shuffling input notes gives identical dynamics and wedges
    shuffled = list(fade_notes)
    random.Random(99).shuffle(shuffled)
    assert estimate_dynamics_and_wedges(shuffled, lay_fade) == (dyns_f, wedges_f)

    # Blocked boundary prevents wedge from crossing barline 2 -> 3
    dyns_blk, wedges_blk = estimate_dynamics_and_wedges(
        fade_notes,
        lay_fade,
        blocked_boundary_divs=[lay_fade.starts[2]],
    )
    for w in wedges_blk:
        gs = lay_fade.starts[w.start_measure] + w.start_div
        ge = lay_fade.starts[w.end_measure] + w.end_div
        assert not (gs < lay_fade.starts[2] < ge)
    assert dyns_blk  # opening dynamic still emitted


def test_ottava_helpers_prob_cloning_and_edge_cases() -> None:
    assert DEFAULT_OTTAVA_NEURAL_WEIGHT == pytest.approx(0.75)
    assert DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA == pytest.approx(0.75)
    assert DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB == pytest.approx(1.25)
    assert DEFAULT_OTTAVA_COST_8VA == pytest.approx(1.15)
    assert DEFAULT_OTTAVA_COST_8VB == pytest.approx(1.65)
    assert DEFAULT_OTTAVA_BIAS_8VA == pytest.approx(0.0)
    assert DEFAULT_OTTAVA_BIAS_8VB == pytest.approx(0.0)

    # _clef_for_bar parity
    segs = [(0, 2, "treble"), (2, 5, "bass")]
    assert _clef_for_bar(0, "treble", segs) == "treble"
    assert _clef_for_bar(2, "treble", segs) == "bass"
    assert _clef_for_bar(99, "treble", segs) == "bass"
    assert _clef_for_bar(0, "bass", None) == "bass"
    assert _clef_for_bar(0, "bass", []) == "bass"

    # clone_note_ottava_probs filtering, non-aliasing, and malformed entry skipping
    assert clone_note_ottava_probs(None) is None
    assert clone_note_ottava_probs(["not", "a", "mapping"]) is None  # type: ignore[arg-type]
    raw_probs: Dict[str, object] = {
        "n0": [0.9, 0.05, 0.05],
        "n1": (0.1, 0.85, 0.05, 999.0),
        "n_str": ["0.1", "0.8", "0.1"],
        "bad_str": "123",
        "bad_bytes": b"123",
        "bad_map": {"0": 1.0, "1": 0.0, "2": 0.0},
        "bad_short": (0.5, 0.5),
        "bad_nan": (float("nan"), 0.5, 0.5),
        "bad_str_nan": ("nan", "0.5", "0.5"),
        "bad_inf": (0.1, float("inf"), 0.2),
        "bad_val": ("x", "y", "z"),
    }
    cloned = clone_note_ottava_probs(raw_probs)
    assert cloned == {
        "n0": (0.9, 0.05, 0.05),
        "n1": (0.1, 0.85, 0.05),
        "n_str": (0.1, 0.8, 0.1),
    }
    assert cloned is not raw_probs
    filtered = clone_note_ottava_probs(raw_probs, surviving_ids=["n1", "bad_nan"])
    assert filtered == {"n1": (0.1, 0.85, 0.05)}

    # resolve_note_ottava_probs primary vs metadata fallback
    sr_empty = ScoreResult(_simple_grid(1), 0, "major", [], [], note_ottava_probs=None, metadata={})
    assert resolve_note_ottava_probs(sr_empty) is None
    sr_meta = ScoreResult(
        _simple_grid(1),
        0,
        "major",
        [],
        [],
        note_ottava_probs={},
        metadata={"note_ottava_probs": {"n0": (0.8, 0.1, 0.1)}},
    )
    assert resolve_note_ottava_probs(sr_meta) == {"n0": (0.8, 0.1, 0.1)}
    sr_prim = ScoreResult(
        _simple_grid(1),
        0,
        "major",
        [],
        [],
        note_ottava_probs={"n1": (0.2, 0.7, 0.1)},
        metadata={"note_ottava_probs": {"n0": (0.8, 0.1, 0.1)}},
    )
    assert resolve_note_ottava_probs(sr_prim) == {"n1": (0.2, 0.7, 0.1)}

    # Duck layout without `.length()` + invalid bool alter fallback in `_resolve_diatonic`
    duck_lay = _duck_layout([4, 4])
    assert _span_beats(0, 48, duck_lay) == pytest.approx(2.0)
    hi_notes = [
        _qn("h0", 96, float(i), 1.0, measure=(i // 4) + 1, bib=float(i % 4), staff=1, alter=True)  # type: ignore[arg-type]
        for i in range(8)
    ]
    spans = estimate_ottava_spans(hi_notes, {1: [(0, 2, "treble")]}, duck_lay)
    assert spans == [
        OttavaSpan(staff=1, start_measure=1, start_div=0, end_measure=2, end_div=96, shift_type="down", size=8)
    ]

    # Interior >1.5-beat silent gap splits ottava into 2 spans
    gap_notes = [
        _qn(f"ga_{i}", 96 + (i % 2), 0.5 * i, 0.5, measure=1, bib=0.5 * i, staff=1)
        for i in range(4)
    ] + [
        _qn(f"gb_{i}", 96 + (i % 2), 4.0 + 0.5 * i, 0.5, measure=2, bib=0.5 * i, staff=1)
        for i in range(4)
    ]
    lay_gap = _duck_layout([4, 4])
    spans_gap = estimate_ottava_spans(gap_notes, {1: [(0, 2, "treble")]}, lay_gap, switch_cost=1.0)
    assert len(spans_gap) == 2
    assert (spans_gap[0].start_measure, spans_gap[0].end_div) == (1, 48)
    assert (spans_gap[1].start_measure, spans_gap[1].start_div) == (2, 0)


def test_ornaments_rolled_chords_edge_cases_and_non_aliasing() -> None:
    assert detect_rolled_chords([]) == RolledChordResult(
        groups=(),
        adjustments={},
        arpeggiate_by_index={},
        arpeggiate_by_note_id={},
        adjusted_notes=(),
    )

    # Grace-only score returns non-aliased copies with no groups
    gr = [_qn("g0", 60, 0.0, 0.0, is_grace=True)]
    res_gr = detect_rolled_chords(gr)
    assert res_gr.groups == ()
    assert len(res_gr.adjusted_notes) == 1
    assert res_gr.adjusted_notes[0] == gr[0]
    assert res_gr.adjusted_notes[0] is not gr[0]

    # RolledChordResult __post_init__ populates arpeggiate_group_by_index if omitted
    adj = RolledChordNoteAdjustment(
        note_index=0,
        note_id="n0",
        staff=1,
        direction="up",
        group_id=1,
        anchor_onset_quarter=0.0,
        anchor_duration_quarter=1.0,
        anchor_onset_beat=0.0,
        anchor_duration_beat=1.0,
        anchor_measure=1,
        anchor_beat_in_measure=0.0,
        anchor_subdivision=4,
    )
    manual_res = RolledChordResult(
        groups=(),
        adjustments={0: adj},
        arpeggiate_by_index={0: "up"},
        arpeggiate_by_note_id={"n0": "up"},
        adjusted_notes=(),
    )
    assert manual_res.arpeggiate_group_by_index == {0: 1}

    # Verify measure_map start_sec overrides beat_grid downbeats on cross-bar anticipation
    grid = _simple_grid(3, bpm=100.0)  # bar 2 downbeat = 2.40s
    cross_notes = [
        _qn("c0", 48, 3.875, 2.125, onset_sec=2.360, offset_sec=3.500, measure=1, bib=3.875, staff=2, bpm=100.0),
        _qn("c1", 55, 4.000, 2.000, onset_sec=2.390, offset_sec=3.500, measure=2, bib=0.000, staff=2, bpm=100.0),
        _qn("c2", 64, 4.000, 2.000, onset_sec=2.420, offset_sec=3.500, measure=2, bib=0.000, staff=2, bpm=100.0),
    ]
    # Real barline at 2.40 -> anticipation 0.04s <= 0.08s -> detected
    ok_cross = detect_rolled_chords(cross_notes, beat_grid=grid, measure_map=[{"measure": 2, "start_sec": 2.40}])
    assert len(ok_cross.groups) == 1
    assert isinstance(ok_cross.groups[0], RolledChordGroup)
    assert ok_cross.groups[0].anchor_measure == 2
    assert ok_cross.arpeggiate_group_by_index == {0: 1, 1: 1, 2: 1}
    # Shifted measure_map barline at 2.46 -> anticipation 0.10s > 0.08s -> rejected
    late_cross = detect_rolled_chords(cross_notes, beat_grid=grid, measure_map=[{"measure": 2, "start_sec": 2.46}])
    assert late_cross.groups == ()

    # Single-beat BeatGrid preserves beats_sec[0] origin (0.06 + 4 * 0.6 = 2.46s -> 0.10s > 0.08s -> rejected)
    one_beat_grid = BeatGrid(
        beats_sec=[0.06],
        downbeats_sec=[],
        downbeat_indices=[],
        time_signature=TimeSignature(4, 4),
        pickup_beats=0,
        tempo_bpm_median=100.0,
    )
    assert detect_rolled_chords(cross_notes, beat_grid=one_beat_grid).groups == ()

    # Custom duck-typed beat_grid callback `beat_to_sec` is honored when downbeats_sec is absent
    class _CustomBeatGrid:
        beats_sec = None
        downbeats_sec = None
        tempo_bpm_median = 100.0

        def beat_to_sec(self, beat_pos: float) -> float:
            return 0.06 + beat_pos * 0.60

    assert detect_rolled_chords(cross_notes, beat_grid=_CustomBeatGrid()).groups == ()

    # Colliding unrelated note at anchor tick blocks roll snap
    colliding = [
        _qn("x0", 60, 0.0, 2.0, onset_sec=0.000, offset_sec=1.0, measure=1, bib=0.0, staff=1, bpm=100.0),
        _qn("x1", 64, 0.125, 1.875, onset_sec=0.030, offset_sec=1.0, measure=1, bib=0.125, staff=1, bpm=100.0),
        _qn("x2", 72, 0.125, 1.875, onset_sec=0.060, offset_sec=1.0, measure=1, bib=0.125, staff=1, bpm=100.0),
        # Unrelated already-at-anchor note with pitch 64 in same staff/tick (Wait: x0..x2 already at 0.0/0.125;
        # put unrelated E4=64 at 0.0 separately by detaching it before roll or using simultaneous pitch 64!)
    ]
    # Same-staff unrelated pitch=72 at tick 0.0 when roll anchors to tick 0.0 from [0.0, 0.125, 0.25]
    colliding2 = [
        _qn("u_exist", 72, 0.0, 0.5, onset_sec=0.000, offset_sec=0.010, measure=1, bib=0.0, staff=1, bpm=100.0),
        _qn("r0", 60, 0.0, 2.0, onset_sec=0.100, offset_sec=1.200, measure=1, bib=0.0, staff=1, bpm=100.0),
        _qn("r1", 64, 0.25, 1.75, onset_sec=0.130, offset_sec=1.200, measure=1, bib=0.25, staff=1, bpm=100.0),
        _qn("r2", 72, 0.25, 1.75, onset_sec=0.160, offset_sec=1.200, measure=1, bib=0.25, staff=1, bpm=100.0),
    ]
    assert detect_rolled_chords(colliding2, beat_grid=grid).groups == ()
    assert len(detect_rolled_chords(colliding, beat_grid=grid).groups) == 1

    # Verify _native exposes our Phase 2 symbols directly
    assert callable(_native.estimate_dynamics_and_wedges)
    assert callable(_native.estimate_ottava_spans)
    assert callable(_native.detect_rolled_chords)
    assert callable(_native.ottava_clone_note_probs)
    assert callable(_native.ottava_resolve_note_probs)


# ---------------------------------------------------------------------------
# 2. Phase 0 pipeline_golden fixture differential parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not GOLDEN_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
@pytest.mark.parametrize("fixture_name", ["synth_adversarial", "asap_shi05m_clean", "asap_shi05m_v050"])
def test_phase0_pipeline_golden_engraving_interp_parity(fixture_name: str) -> None:
    res = _load_golden_score(fixture_name)
    res_snap = copy.deepcopy(res)
    expected = _EXPECTED_GOLDEN_INTERP[fixture_name]

    layout = _build_measure_layout(res)
    dyns, wedges = estimate_dynamics_and_wedges(res.notes, layout)
    assert dyns == expected["dynamics"]
    assert wedges == expected["wedges"]

    clefs = estimate_clef_segments(res.notes, layout=layout)
    ott_probs = resolve_note_ottava_probs(res)
    assert ott_probs is not None and len(ott_probs) == len(res.notes)
    otts = estimate_ottava_spans(res.notes, clefs, layout, note_ottava_probs=ott_probs)
    assert otts == expected["ottavas"]

    # Also verify heuristic-only (note_ottava_probs=None) determinism
    otts_heur = estimate_ottava_spans(res.notes, clefs, layout, note_ottava_probs=None)
    assert all(isinstance(sp, OttavaSpan) for sp in otts_heur)

    meta = res.metadata if isinstance(res.metadata, dict) else {}
    arp_res = detect_rolled_chords(
        res.notes,
        beat_grid=res.beat_grid,
        pedal_lines=res.pedal_lines,
        measure_map=meta.get("measure_map"),  # type: ignore[arg-type]
        config=RolledChordConfig(),
    )
    assert len(arp_res.groups) == expected["rolled_group_count"]
    assert res == res_snap

    # Byte-for-byte parity against golden MusicXML (verifying dynamics, wedges, ottavas, arpeggios end-to-end)
    tree = build_musicxml_tree(res)
    xml_body = ET.tostring(tree.getroot(), encoding="unicode")
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    actual_xml = header + xml_body + "\n"
    golden_xml = (GOLDEN_DIR / f"{fixture_name}.musicxml").read_text(encoding="utf-8")
    assert actual_xml == golden_xml

    gold_root = ET.fromstring(golden_xml)
    assert [next(iter(d)).tag for d in gold_root.findall(".//direction/direction-type/dynamics")] == [
        ev.marking for ev in dyns
    ]
    gold_wedge_starts = [
        w.get("type")
        for w in gold_root.findall(".//direction/direction-type/wedge")
        if w.get("type") in ("crescendo", "diminuendo")
    ]
    assert gold_wedge_starts == [w.kind for w in wedges]
    gold_ott_starts = [
        (o.get("type"), int(o.get("size", "8")))
        for o in gold_root.findall(".//direction/direction-type/octave-shift")
        if o.get("type") in ("up", "down")
    ]
    assert gold_ott_starts == [(sp.shift_type, sp.size) for sp in otts]


@pytest.mark.skipif(not GOLDEN_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_golden_augmented_rolled_chord_and_blocked_boundary_parity() -> None:
    """Exercise rolled-chord detection and blocked-boundary dynamics/ottava on golden asap_shi05m_clean timing."""
    res = _load_golden_score("asap_shi05m_clean")
    meta = res.metadata if isinstance(res.metadata, dict) else {}
    layout = _build_measure_layout(res)

    # Insert an authentic staggered 3-note LH rolled chord at bar 1 beat 1 (t ~ 0.50s) into golden grid
    # (note: remove existing notes in bar 1 beat 1 on staff 2 so no collision occurs).
    kept_notes = [n for n in res.notes if not (n.staff == 2 and n.measure == 1 and n.onset_quarter < 1.0)]
    t0 = 0.500
    rolled_lh = [
        QuantizedNote(
            note_id="aug_roll_0", pitch=36, onset_sec=t0 + 0.000, offset_sec=t0 + 0.600, velocity=76,
            onset_beat=0.0, duration_beat=1.0, onset_quarter=0.0, duration_quarter=2.0,
            measure=1, beat_in_measure=0.0, subdivision=4, staff=2, voice=1, step="C", alter=0, octave=2,
        ),
        QuantizedNote(
            note_id="aug_roll_1", pitch=43, onset_sec=t0 + 0.025, offset_sec=t0 + 0.600, velocity=76,
            onset_beat=0.0, duration_beat=1.0, onset_quarter=0.125, duration_quarter=1.875,
            measure=1, beat_in_measure=0.0, subdivision=4, staff=2, voice=1, step="G", alter=0, octave=2,
        ),
        QuantizedNote(
            note_id="aug_roll_2", pitch=52, onset_sec=t0 + 0.050, offset_sec=t0 + 0.600, velocity=76,
            onset_beat=0.0, duration_beat=1.0, onset_quarter=0.125, duration_quarter=1.875,
            measure=1, beat_in_measure=0.0, subdivision=4, staff=2, voice=1, step="E", alter=0, octave=3,
        ),
    ]
    aug_notes = rolled_lh + kept_notes
    arp_res = detect_rolled_chords(
        aug_notes,
        beat_grid=res.beat_grid,
        pedal_lines=res.pedal_lines,
        measure_map=meta.get("measure_map"),  # type: ignore[arg-type]
    )
    assert len(arp_res.groups) == 1
    assert arp_res.groups[0].direction == "up"
    assert arp_res.groups[0].note_ids == ("aug_roll_0", "aug_roll_1", "aug_roll_2")
    assert all(arp_res.adjusted_notes[i].onset_quarter == pytest.approx(0.0) for i in range(3))

    # Blocked boundary at bar 31 in asap_shi05m_clean cuts the m30..32 crescendo cleanly
    blk_div = layout.starts[31]
    _, wedges_blk = estimate_dynamics_and_wedges(res.notes, layout, blocked_boundary_divs=[blk_div])
    for w in wedges_blk:
        gs = layout.starts[w.start_measure] + w.start_div
        ge = layout.starts[w.end_measure] + w.end_div
        assert not (gs < blk_div < ge)

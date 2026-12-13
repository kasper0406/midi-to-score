"""Phase 2B MusicXML Rust (`score-engraving`) unit, wrapper, and Phase 0 golden-fixture tests."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.musicxml import (
    _build_measure_layout,
    _build_reconciled_chord_records,
    _decompose_span_for_metre,
    _diatonic_step,
    _format_sound_tempo,
    _key_for_bar,
    _ledger_lines,
    _metronome_beat_unit,
    _parse_clef_segments_metadata,
    _reconcile_arpeggios_for_osmd,
    _resolve_tempo_by_measure,
    _split_notes_into_measures,
    _sync_time_sig_for_measure_length,
    _time_sig_for_bar,
    build_measure_map,
    build_musicxml_tree,
    estimate_clef_segments,
    estimate_tempo_segments,
    export_musicxml,
    validate_musicxml,
)
from scorer.pipeline import score_piece
from scorer.types import (
    BeatGrid,
    NoteEvent,
    PedalInterval,
    PedalLine,
    QuantizedNote,
    ScoreResult,
    TimeSignature,
)

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46"
    "/scratch/rust_migration/fixtures/pipeline_golden"
)

_STEP_MAP = ("C", "C", "D", "E", "E", "F", "F", "G", "A", "A", "B", "B")
_ALTER_MAP = (0, 1, 0, -1, 0, 0, 1, 0, -1, 0, -1, 0)


def _qnote(
    note_id: str,
    pitch: int,
    onset_q: float,
    dur_q: float,
    *,
    measure: int = 1,
    bib: float = 0.0,
    staff: int = 1,
    voice: int = 1,
    vel: int = 72,
    bpm: float = 120.0,
    is_grace: bool = False,
) -> QuantizedNote:
    sec_per_q = 60.0 / bpm
    pc = pitch % 12
    return QuantizedNote(
        note_id=note_id,
        pitch=pitch,
        onset_sec=onset_q * sec_per_q,
        offset_sec=(onset_q + dur_q) * sec_per_q,
        velocity=vel,
        onset_beat=onset_q,
        duration_beat=dur_q,
        onset_quarter=onset_q,
        duration_quarter=dur_q,
        measure=measure,
        beat_in_measure=bib,
        subdivision=4,
        staff=staff,
        voice=voice,
        step=_STEP_MAP[pc],
        alter=_ALTER_MAP[pc],
        octave=(pitch // 12) - 1,
        is_grace=is_grace,
    )


def _basic_grid(n_bars: int, *, bpm: float = 120.0, ts: TimeSignature = TimeSignature(4, 4), pickup: int = 0) -> BeatGrid:
    bpb = ts.beats_per_bar
    n_beats = pickup + n_bars * bpb + 1
    spb = (60.0 / bpm) * ts.quarters_per_beat
    beats = [i * spb for i in range(n_beats)]
    dbs = list(range(pickup, n_beats, bpb))[:n_bars]
    return BeatGrid(
        beats_sec=beats,
        downbeats_sec=[beats[i] for i in dbs],
        downbeat_indices=dbs,
        time_signature=ts,
        pickup_beats=pickup,
        tempo_bpm_median=bpm,
    )


def _load_grid_v2(raw: Dict[str, object]) -> BeatGridV2:
    segs = [MetreSegment(**s) for s in raw["metre_segments"]]  # type: ignore[arg-type]
    return BeatGridV2(
        beats_sec=list(raw["beats_sec"]),  # type: ignore[arg-type]
        downbeat_indices=list(raw["downbeat_indices"]),  # type: ignore[arg-type]
        metre_segments=segs,
        pickup_beats=int(raw["pickup_beats"]),  # type: ignore[arg-type]
        tempo_bpm_median=float(raw["tempo_bpm_median"]),  # type: ignore[arg-type]
    )


def _load_golden_score(raw_json: Dict[str, object], title: str) -> ScoreResult:
    sc = raw_json["score"]  # type: ignore[index]
    gv2 = _load_grid_v2(raw_json["grid_v2"])  # type: ignore[arg-type]
    notes = [QuantizedNote(**n) for n in sc["notes"]]  # type: ignore[index]
    pedals = [PedalLine(**pl) for pl in sc["pedal_lines"]]  # type: ignore[index]
    meta = dict(sc["metadata"])  # type: ignore[index]
    meta["beat_grid_v2"] = gv2
    if "metre_segments" in meta:
        meta["metre_segments"] = [
            (
                int(s),
                int(e),
                TimeSignature.parse(ts) if isinstance(ts, str) else TimeSignature(**ts),
            )
            for s, e, ts in meta["metre_segments"]
        ]
    return ScoreResult(
        beat_grid=gv2,
        key_fifths=int(sc["key_fifths"]),  # type: ignore[index]
        key_mode=str(sc["key_mode"]),  # type: ignore[index]
        notes=notes,
        pedal_lines=pedals,
        title=title,
        composer=None,
        metadata=meta,
        note_ottava_probs=meta.get("note_ottava_probs"),  # type: ignore[union-attr]
    )


def test_native_musicxml_layout_notation_clefs_and_tempo_parity() -> None:
    assert _native.musicxml_render_bytes is not None

    notes = [
        _qnote("p0", 60, 0.0, 1.0, measure=0, bib=0.0, staff=1),
        _qnote("m1a", 64, 1.0, 4.0, measure=1, bib=0.0, staff=1),
        _qnote("m1b", 48, 1.0, 4.0, measure=1, bib=0.0, staff=2),
        _qnote("m2b", 76, 5.0, 4.0, measure=2, bib=0.0, staff=2),
        _qnote("m3b", 79, 9.0, 4.0, measure=3, bib=0.0, staff=2),
    ]
    sr = ScoreResult(
        beat_grid=_basic_grid(3, bpm=120.0, pickup=1),
        key_fifths=1,
        key_mode="major",
        notes=notes,
        pedal_lines=[],
        metadata={"key_segments": [[0, 2, 1, "major"], [2, 4, -2, "minor"]]},
    )

    layout = _build_measure_layout(sr)
    assert (layout.first_measure, layout.last_measure) == (0, 3)
    assert layout.grid_qpb == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    assert layout.div_to_measure_rel(24) == (1, 0)

    segs, out_lay = _split_notes_into_measures(sr)
    assert out_lay == layout
    recs = _build_reconciled_chord_records(segs, layout)
    assert (2, 2, 1) in recs

    clef_segs = estimate_clef_segments(notes, layout=layout, records_by_msv=recs)
    assert clef_segs[2][-1][2] == "treble"
    # Verify calls without `records_by_msv` hit notes branch cleanly
    clef_notes_only = estimate_clef_segments(notes, num_bars=3, pickup_quarters=1.0)
    assert clef_notes_only[1] == [(0, 3, "treble")]

    with pytest.raises(ValueError):
        _parse_clef_segments_metadata({1: [(1, 3, "treble")]}, 3)
    with pytest.raises(ValueError):
        _parse_clef_segments_metadata({3: [(0, 3, "treble")]}, 3)

    assert _diatonic_step("C", 4) == 28
    assert _ledger_lines(42, "treble") == 2
    assert _time_sig_for_bar(0, TimeSignature(4, 4), [(0, 2, TimeSignature(3, 4))]) == TimeSignature(3, 4)
    assert _sync_time_sig_for_measure_length(72, TimeSignature(4, 4)) == TimeSignature(3, 4)
    assert _key_for_bar(2, 0, "major", sr.metadata["key_segments"]) == (-2, "minor")
    assert _metronome_beat_unit(TimeSignature(6, 8), 1.5) == ("quarter", True)
    assert _format_sound_tempo(80.0, 1.5) == "120"

    assert _decompose_span_for_metre(12, 60, TimeSignature(4, 4), 24, 96) == [(12, 12), (24, 24), (48, 12)]

    mmap = build_measure_map(sr)
    assert [r["measure"] for r in mmap] == [0, 1, 2, 3]
    assert mmap[0]["is_pickup"] is True

    tempos = _resolve_tempo_by_measure(sr, layout, [(0, 0), (1, 1)], [[0, 2, 96.0]])
    assert tempos == {0: 96.0, 1: 96.0}
    est_t = estimate_tempo_segments(sr.beat_grid, min_segment_bars=2)
    assert est_t == [(0, 3, 120.0)]


def test_custom_beat_grid_callback_and_end_to_end_xml_invariants(tmp_path: Path) -> None:
    class _CustomBeatGrid:
        beats_sec = [0.0, 0.5, 1.0, 1.5, 2.0]
        downbeat_indices = [0]
        time_signature = TimeSignature(4, 4)
        pickup_beats = 0
        tempo_bpm_median = 120.0

        def beat_to_sec(self, beat_pos: float) -> float:
            return float(beat_pos) * 0.5 + 0.05

    notes = [
        _qnote("g0", 72, 0.0, 0.0, measure=1, bib=0.0, staff=1, is_grace=True),
        _qnote("n0", 60, 0.0, 2.0, measure=1, bib=0.0, staff=1, vel=60),
        _qnote("n1", 52, 1.0, 1.0, measure=1, bib=1.0, staff=1, voice=2, vel=60),
        _qnote("n2", 88, 2.0, 4.0, measure=1, bib=2.0, staff=1, vel=95),
        _qnote("n3", 48, 4.0, 4.0, measure=2, bib=0.0, staff=2, vel=65),
    ]
    sr = ScoreResult(
        beat_grid=_CustomBeatGrid(),  # type: ignore[arg-type]
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=[PedalLine(onset_beat=0.0, offset_beat=6.0, onset_quarter=0.0, offset_quarter=6.0)],
        title="Tom & Jerry's <Piece>",
        composer="A & B",
    )
    mmap = build_measure_map(sr)
    assert mmap[0]["start_sec"] == pytest.approx(0.05)

    out_xml = tmp_path / "custom.musicxml"
    export_musicxml(sr, out_xml)
    text = out_xml.read_text(encoding="utf-8")
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise')
    assert "<work-title>Tom &amp; Jerry's &lt;Piece&gt;</work-title>" in text
    assert "<creator type=\"composer\">A &amp; B</creator>" in text
    assert '<grace slash="yes" />' in text
    assert "<rest />" in text

    tree = build_musicxml_tree(sr)
    assert tree.getroot().tag == "score-partwise"
    assert isinstance(tree, ET.ElementTree)

    val = validate_musicxml(out_xml)
    assert val["valid"] is True

    # Verify in-place mutation parity for `_reconcile_arpeggios_for_osmd`
    segs, layout = _split_notes_into_measures(sr)
    recs = _build_reconciled_chord_records(segs, layout)
    # Attach singleton roll mark and verify cleared in-place
    recs[(1, 1, 1)][0][2][0].arpeggiate_dir = "up"
    recs[(1, 1, 1)][0][2][0].arpeggiate_group_id = 77
    arp_txt = _reconcile_arpeggios_for_osmd(recs)
    assert arp_txt == []
    assert recs[(1, 1, 1)][0][2][0].arpeggiate_dir is None
    assert recs[(1, 1, 1)][0][2][0].arpeggiate_group_id is None


def test_build_measure_map_explicit_v2_preserves_export_layout_and_v2_timing() -> None:
    class _ShiftedCustomGrid:
        beats_sec = [0.0, 0.5, 1.0, 1.5, 2.0]
        downbeat_indices = [0]
        time_signature = TimeSignature(4, 4)
        pickup_beats = 0
        tempo_bpm_median = 120.0

        def beat_to_sec(self, beat_pos: float) -> float:
            return float(beat_pos) * 0.5 + 10.0

    # 4-quarter note on 4/4 grid; explicit 2/4 V2 grid starts at t=0.0s.
    sr = ScoreResult(
        beat_grid=_ShiftedCustomGrid(),  # type: ignore[arg-type]
        key_fifths=0,
        key_mode="major",
        notes=[_qnote("n0", 60, 0.0, 4.0, measure=1, bib=0.0, staff=1)],
        pedal_lines=[],
    )
    v2_24 = BeatGridV2(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeat_indices=[0, 2],
        metre_segments=[
            MetreSegment(
                start_bar=0,
                end_bar=2,
                pulse_grouping_id=0,  # 2 beats/bar
                written_ts_id=2,  # 2/4
                quarters_per_beat=1.0,
            )
        ],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    tree = build_musicxml_tree(sr)
    xml_measures = tree.getroot().findall(".//measure")
    mmap = build_measure_map(sr, grid_v2=v2_24)
    assert len(xml_measures) == 1
    assert len(mmap) == 1
    assert mmap[0]["display_time_signature"] == "4/4"
    assert mmap[0]["nominal_time_signature"] == "2/4"
    assert mmap[0]["start_sec"] == pytest.approx(0.0)
    assert mmap[0]["end_sec"] == pytest.approx(2.0)


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 golden fixture directory absent in sandbox")
@pytest.mark.parametrize("name", ["synth_adversarial", "asap_shi05m_clean", "asap_shi05m_v050"])
def test_phase0_golden_musicxml_exact_bytes_and_validation(tmp_path: Path, name: str) -> None:
    raw_json = json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    sr = _load_golden_score(raw_json, name)
    out_xml = tmp_path / f"{name}.musicxml"
    export_musicxml(sr, out_xml)

    got = out_xml.read_text(encoding="utf-8")
    expected = (FIXTURE_DIR / f"{name}.musicxml").read_text(encoding="utf-8")
    assert got == expected

    val = validate_musicxml(out_xml)
    assert val["valid"] is True
    assert val["attributes_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["barlines_dtd_valid"] is True
    assert val["directions_dtd_valid"] is True


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 golden fixture directory absent in sandbox")
def test_phase0_golden_musicxml_synth_adversarial_baseline(tmp_path: Path) -> None:
    raw_json = json.loads((FIXTURE_DIR / "synth_adversarial.json").read_text(encoding="utf-8"))
    notes_in = [NoteEvent(**n) for n in raw_json["notes_in"]]
    pedals_in = [PedalInterval(**pl) for pl in raw_json["pedals_in"]]
    sr = score_piece(notes_in, pedals_in, title="synth_adversarial")

    out_xml = tmp_path / "synth_adversarial_baseline.musicxml"
    export_musicxml(sr, out_xml)

    got = out_xml.read_text(encoding="utf-8")
    expected = (FIXTURE_DIR / "synth_adversarial_baseline.musicxml").read_text(encoding="utf-8")
    assert got == expected

    val = validate_musicxml(out_xml)
    assert val["valid"] is True

"""Comprehensive tests for rolled-chord (<arpeggiate/>) detection and learner simplify modes."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pytest

from scorer.musicxml import (
    _validate_notes_dtd_order,
    build_musicxml_tree,
    export_musicxml,
    validate_musicxml,
)
from scorer.ornaments import RolledChordConfig, detect_rolled_chords
from scorer.simplify import (
    SIMPLIFY_CLEAN_CONFIG,
    SIMPLIFY_EASY_CONFIG,
    SimplifyConfig,
    simplify_score_result,
)
from scorer.types import BeatGrid, PedalLine, QuantizedNote, ScoreResult, TimeSignature

_PC_TO_SPELLING: Tuple[Tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)


def _spell(pitch: int) -> Tuple[str, int, int]:
    st, al = _PC_TO_SPELLING[pitch % 12]
    return st, al, (pitch // 12) - 1


def _make_grid(num_bars: int = 4, ts: TimeSignature = TimeSignature(4, 4), bpm: float = 120.0) -> BeatGrid:
    bpb = ts.beats_per_bar
    ibi = 60.0 / bpm
    beats_sec = [i * ibi for i in range(num_bars * bpb + 1)]
    dbs = [b * bpb for b in range(num_bars)]
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in dbs],
        downbeat_indices=dbs,
        time_signature=ts,
        pickup_beats=0,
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
    velocity: int = 80,
    measure: Optional[int] = None,
    bib: Optional[float] = None,
    staff: int = 1,
    voice: int = 1,
    under_pedal: bool = False,
    is_grace: bool = False,
    bpm: float = 120.0,
) -> QuantizedNote:
    sec_per_q = 60.0 / bpm
    t_on = float(on_q * sec_per_q) if onset_sec is None else float(onset_sec)
    t_off = t_on + float(dur_q * sec_per_q) if offset_sec is None else float(offset_sec)
    meas = int(on_q // 4.0) + 1 if measure is None else int(measure)
    b_in_m = float(on_q - (meas - 1) * 4.0) if bib is None else float(bib)
    st, al, oc = _spell(pitch)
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
        measure=meas,
        beat_in_measure=b_in_m,
        subdivision=4,
        staff=int(staff),
        voice=int(voice),
        step=st,
        alter=al,
        octave=oc,
        under_pedal=bool(under_pedal),
        is_grace=bool(is_grace),
    )


# ---------------------------------------------------------------------------
# 1. Rolled Chord (<arpeggiate/>) Detection & MusicXML Engraving
# ---------------------------------------------------------------------------


def test_rolled_chord_wide_lh_3_and_4_note_up_and_down_and_non_mutation(tmp_path: Path) -> None:
    """Detect wide 3/4-note ascending & descending rolled chords, snap cleanly, preserve ScoreResult, valid DTD."""
    grid = _make_grid(num_bars=2, bpm=100.0)  # ibi = 0.60s -> 0.35*ibi = 0.21s (clamped by 0.160s)
    # Bar 1 beat 1: wide 4-note ascending LH roll (C2-G2-D3-B3, 23 semitones) with staggered quantized ticks
    # Lowest note C2 releases after G2 onset under sustain pedal; upper notes hold past t_last.
    notes = [
        _qn("lh0", 36, 0.0, 2.0, onset_sec=0.000, offset_sec=0.055, staff=2, under_pedal=True, bpm=100.0),
        _qn("lh1", 43, 0.0, 2.0, onset_sec=0.030, offset_sec=1.100, staff=2, under_pedal=True, bpm=100.0),
        _qn("lh2", 50, 0.125, 1.875, onset_sec=0.062, offset_sec=1.100, staff=2, under_pedal=True, bpm=100.0),
        _qn("lh3", 59, 0.125, 1.875, onset_sec=0.095, offset_sec=1.100, staff=2, under_pedal=True, bpm=100.0),
        # Bar 1 beat 3: descending 3-note RH roll (C6-G5-C5, 12 semitones) held dry together
        _qn("rh0", 84, 2.0, 2.0, onset_sec=1.200, offset_sec=2.300, staff=1, bpm=100.0),
        _qn("rh1", 79, 2.0, 2.0, onset_sec=1.235, offset_sec=2.300, staff=1, bpm=100.0),
        _qn("rh2", 72, 2.25, 1.75, onset_sec=1.270, offset_sec=2.300, staff=1, bpm=100.0),
    ]
    pedals = [PedalLine(onset_beat=0.0, offset_beat=2.0, onset_quarter=0.0, offset_quarter=2.0)]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=pedals, title="Rolls")
    res_snap = copy.deepcopy(res)

    arp = detect_rolled_chords(res.notes, beat_grid=res.beat_grid, pedal_lines=res.pedal_lines)
    # Non-destructive to input ScoreResult
    assert res == res_snap
    assert len(arp.groups) == 2

    rh_grp = next(g for g in arp.groups if g.staff == 1)
    lh_grp = next(g for g in arp.groups if g.staff == 2)
    assert lh_grp.direction == "up"
    assert lh_grp.pitch_span == 23
    assert lh_grp.anchor_onset_quarter == pytest.approx(0.0)
    assert rh_grp.direction == "down"
    assert rh_grp.pitch_span == 12
    assert rh_grp.anchor_onset_quarter == pytest.approx(2.0)

    for idx in lh_grp.note_indices:
        assert arp.adjusted_notes[idx].onset_quarter == pytest.approx(0.0)
        assert arp.arpeggiate_by_index[idx] == "up"
    for idx in rh_grp.note_indices:
        assert arp.adjusted_notes[idx].onset_quarter == pytest.approx(2.0)
        assert arp.arpeggiate_by_index[idx] == "down"

    # Export with detect_arpeggios=True (default)
    xml_on = tmp_path / "rolls_on.musicxml"
    export_musicxml(res, xml_on, detect_arpeggios=True)
    assert res == res_snap
    val_on = validate_musicxml(xml_on)
    assert val_on["valid"] is True
    assert val_on["notes_dtd_valid"] is True
    assert val_on["partitura_notes"] == 7

    root_on = ET.parse(str(xml_on)).getroot()
    assert _validate_notes_dtd_order(root_on)
    up_arps = root_on.findall(".//note/notations/arpeggiate[@direction='up']")
    down_arps = root_on.findall(".//note/notations/arpeggiate[@direction='down']")
    assert len(up_arps) == 4
    assert len(down_arps) == 3

    # Verify opt-out detect_arpeggios=False emits zero <arpeggiate> and keeps staggered ticks
    xml_off = tmp_path / "rolls_off.musicxml"
    export_musicxml(res, xml_off, detect_arpeggios=False)
    val_off = validate_musicxml(xml_off)
    assert val_off["valid"] is True
    root_off = ET.parse(str(xml_off)).getroot()
    assert len(root_off.findall(".//arpeggiate")) == 0
    assert res == res_snap


def test_rolled_chord_tied_and_cross_bar_and_multi_voice_dtd_order(tmp_path: Path) -> None:
    """Tied rolled chords keep <tied> before <arpeggiate> only on attack; small pre-bar anticipation snaps cleanly."""
    grid = _make_grid(num_bars=3, bpm=100.0)
    # Bar 1 beat 4 (on_q=3.0) rolled chord lasting 5.0q (crosses barline at 4.0 -> tied!),
    # plus melody top note in voice 1 (dur 2.0q) and inner chord in voice 2 (dur 5.0q).
    # Plus bar 2->3 pre-bar anticipation (0.04s before bar 3 at t=4.80s).
    notes = [
        _qn("r_v2a", 60, 3.0, 5.0, onset_sec=1.800, offset_sec=4.600, staff=1, voice=2, bpm=100.0),
        _qn("r_v2b", 64, 3.0, 5.0, onset_sec=1.830, offset_sec=4.600, staff=1, voice=2, bpm=100.0),
        _qn("r_v1c", 72, 3.0, 2.0, onset_sec=1.860, offset_sec=2.900, staff=1, voice=1, bpm=100.0),
        # Pre-bar anticipation crossing barline 2->3 (bar 3 starts at beat 8 = 4.80s) by 0.04s (<= 0.08s)
        _qn("ant0", 40, 7.875, 2.125, onset_sec=4.760, offset_sec=5.900, measure=2, bib=3.875, staff=2, bpm=100.0),
        _qn("ant1", 47, 8.0, 2.0, onset_sec=4.795, offset_sec=5.900, measure=3, bib=0.0, staff=2, bpm=100.0),
        _qn("ant2", 52, 8.0, 2.0, onset_sec=4.825, offset_sec=5.900, measure=3, bib=0.0, staff=2, bpm=100.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_path = tmp_path / "tied_crossbar_roll.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] is True
    assert val["notes_dtd_valid"] is True
    assert val["tie_starts"] == val["tie_stops"]
    assert val["partitura_notes"] == 6

    root = ET.parse(str(xml_path)).getroot()
    # Single-voice LH pre-bar roll emits 3 <arpeggiate/> marks; cross-voice RH roll (v1+v2)
    # emits an OSMD-safe italic 'arp.' direction cue instead of fragmented strokes.
    all_arps = root.findall(".//note/notations/arpeggiate")
    assert len(all_arps) == 3
    arp_words = [w for w in root.findall(".//direction/direction-type/words") if (w.text or "").strip() == "arp."]
    assert len(arp_words) == 1
    assert arp_words[0].get("font-style") == "italic"
    for note_el in root.findall(".//measure/note"):
        if note_el.find("notations/arpeggiate") is not None:
            assert note_el.find("tie[@type='stop']") is None
            n_tags = [sub.tag for sub in note_el.find("notations")]
            if "tied" in n_tags:
                assert n_tags.index("tied") < n_tags.index("arpeggiate")

    # Excessive pre-bar crossing (> 0.08s before barline) must NOT collapse across barline
    too_early = [
        _qn("e0", 40, 3.75, 0.5, onset_sec=2.250, offset_sec=2.600, measure=1, bib=3.75, staff=2, bpm=100.0),
        _qn("e1", 47, 4.0, 1.0, onset_sec=2.390, offset_sec=2.900, measure=2, bib=0.0, staff=2, bpm=100.0),
        _qn("e2", 52, 4.0, 1.0, onset_sec=2.420, offset_sec=2.900, measure=2, bib=0.0, staff=2, bpm=100.0),
    ]
    # Note gap 2.39 - 2.25 = 0.14s > 0.065s, also test 0.12s anticipation via 3 notes in [2.30, 2.35, 2.40] with barline at 2.40s -> 0.10s > 0.08s
    too_early_close = [
        _qn("f0", 40, 3.75, 2.25, onset_sec=2.300, offset_sec=3.100, measure=1, bib=3.75, staff=2, bpm=100.0),
        _qn("f1", 47, 3.875, 2.125, onset_sec=2.350, offset_sec=3.100, measure=1, bib=3.875, staff=2, bpm=100.0),
        _qn("f2", 52, 4.0, 2.0, onset_sec=2.405, offset_sec=3.100, measure=2, bib=0.0, staff=2, bpm=100.0),
    ]
    res_early = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=too_early_close, pedal_lines=[])
    assert detect_rolled_chords(res_early.notes, beat_grid=grid).groups == ()


def test_rolled_chord_rejects_scales_alberti_16ths_detached_and_cross_staff() -> None:
    """High-precision negative tests: never collapse scales, Alberti, 16th arpeggio runs, staccato, or cross-staff."""
    grid = _make_grid(num_bars=2, bpm=120.0)  # ibi = 0.50s

    # 1. Ordinary C-major scale (even rapid 50ms/note with sustain pedal) -> stepwise & long run
    scale_notes = [
        _qn(
            f"sc{k}",
            p,
            k * 0.25,
            0.25,
            onset_sec=k * 0.050,
            offset_sec=k * 0.050 + 0.055,
            staff=1,
            under_pedal=True,
        )
        for k, p in enumerate([60, 62, 64, 65, 67, 69, 71, 72])
    ]
    assert detect_rolled_chords(scale_notes, beat_grid=grid).groups == ()

    # 2. Alberti bass (C3-G3-E3-G3): non-monotonic direction reversals -> rejected
    alberti = [
        _qn("al0", 48, 0.0, 0.25, onset_sec=0.000, offset_sec=0.12, staff=2),
        _qn("al1", 55, 0.25, 0.25, onset_sec=0.050, offset_sec=0.17, staff=2),
        _qn("al2", 52, 0.50, 0.25, onset_sec=0.100, offset_sec=0.22, staff=2),
        _qn("al3", 55, 0.75, 0.25, onset_sec=0.150, offset_sec=0.27, staff=2),
    ]
    assert detect_rolled_chords(alberti, beat_grid=grid).groups == ()

    # 3. Regular Chopin 16th-note arpeggio run (even if overlapping under pedal & fast!)
    # 6-note overlapping run at 40ms/note -> total span 0.200s > 0.160s -> entire run rejected (no prefix chop!)
    chopin_run = [
        _qn(
            f"ch{k}",
            p,
            k * 0.25,
            0.25,
            onset_sec=k * 0.040,
            offset_sec=1.500,
            staff=2,
            under_pedal=True,
        )
        for k, p in enumerate([36, 43, 48, 52, 55, 60])
    ]
    assert detect_rolled_chords(chopin_run, beat_grid=grid).groups == ()

    # 4. Detached staccato triad / Rush E jumps (offset_sec < next_onset, even under pedal!)
    detached = [
        _qn("st0", 48, 0.0, 0.25, onset_sec=0.000, offset_sec=0.028, staff=2, under_pedal=True),
        _qn("st1", 55, 0.0, 0.25, onset_sec=0.032, offset_sec=0.060, staff=2, under_pedal=True),
        _qn("st2", 60, 0.0, 0.25, onset_sec=0.065, offset_sec=0.095, staff=2, under_pedal=True),
    ]
    assert detect_rolled_chords(detached, beat_grid=grid).groups == ()

    # 5. Short staccato overlapping 30ms taps (fails min_hold_past_last_sec)
    short_taps = [
        _qn("tp0", 72, 0.0, 0.25, onset_sec=0.000, offset_sec=0.045, staff=1, under_pedal=True),
        _qn("tp1", 79, 0.0, 0.25, onset_sec=0.015, offset_sec=0.055, staff=1, under_pedal=True),
        _qn("tp2", 84, 0.0, 0.25, onset_sec=0.030, offset_sec=0.065, staff=1, under_pedal=True),
    ]
    assert detect_rolled_chords(short_taps, beat_grid=grid).groups == ()

    # 6. Sub-12ms block chord jitter -> NOT a rolled chord
    block_jitter = [
        _qn("bj0", 60, 0.0, 1.0, onset_sec=0.000, offset_sec=0.50, staff=1),
        _qn("bj1", 64, 0.0, 1.0, onset_sec=0.005, offset_sec=0.50, staff=1),
        _qn("bj2", 67, 0.0, 1.0, onset_sec=0.009, offset_sec=0.50, staff=1),
    ]
    assert detect_rolled_chords(block_jitter, beat_grid=grid).groups == ()

    # 7. Cross-staff notes (LH + RH) -> never merged across staves
    cross_staff = [
        _qn("cs0", 48, 0.0, 1.0, onset_sec=0.000, offset_sec=0.50, staff=2),
        _qn("cs1", 64, 0.0, 1.0, onset_sec=0.030, offset_sec=0.50, staff=1),
        _qn("cs2", 67, 0.0, 1.0, onset_sec=0.060, offset_sec=0.50, staff=1),
    ]
    assert detect_rolled_chords(cross_staff, beat_grid=grid).groups == ()


# ---------------------------------------------------------------------------
# 2. Learner Simplify Mode ("clean" & "easy")
# ---------------------------------------------------------------------------


def test_simplify_ghost_filtering_preserves_melody_bass_and_sole_beat_notes() -> None:
    """Ghost filter drops quiet short bleed notes while protecting melody, bass, long, and sole beat notes."""
    grid = _make_grid(num_bars=2, bpm=120.0)
    notes = [
        # Bar 1 beat 1 (on_q=0.0): loud RH chord + quiet short inner ghost note (E4, vel=16, dur=0.125q, 0.06s) -> DROPPED
        _qn("b1_mel", 76, 0.0, 1.0, velocity=92, staff=1, voice=1),
        _qn("b1_ghost", 64, 0.0, 0.125, onset_sec=0.0, offset_sec=0.06, velocity=16, staff=1, voice=1),
        _qn("b1_mid", 67, 0.0, 1.0, velocity=82, staff=1, voice=1),
        _qn("b1_bass", 48, 0.0, 1.0, velocity=90, staff=2, voice=1),
        # Bar 1 beat 2 (on_q=1.0): quiet short note that IS the top melody pitch -> KEPT!
        _qn("b2_qmel", 79, 1.0, 0.25, onset_sec=0.5, offset_sec=0.60, velocity=18, staff=1, voice=1),
        _qn("b2_loud_inner", 67, 1.0, 1.0, velocity=88, staff=1, voice=1),
        _qn("b2_bass", 43, 1.0, 1.0, velocity=85, staff=2, voice=1),
        # Bar 1 beat 3 (on_q=2.0): quiet short note that IS the lowest bass pitch -> KEPT!
        _qn("b3_mel", 72, 2.0, 1.0, velocity=90, staff=1, voice=1),
        _qn("b3_qbass", 36, 2.0, 0.25, onset_sec=1.0, offset_sec=1.10, velocity=17, staff=2, voice=1),
        _qn("b3_lh_top", 55, 2.0, 1.0, velocity=86, staff=2, voice=1),
        # Bar 1 beat 4 (on_q=3.0): quiet short note that is the SOLE note on LH in its beat -> KEPT!
        _qn("b4_sole_lh", 52, 3.0, 0.25, onset_sec=1.5, offset_sec=1.58, velocity=16, staff=2, voice=1),
        _qn("b4_rh_loud", 74, 3.0, 1.0, velocity=90, staff=1, voice=1),
        # Bar 2 beat 1 (on_q=4.0): quiet note that is LONG (dur=1.0q, 0.50s) -> KEPT!
        _qn("b5_mel", 76, 4.0, 1.0, velocity=90, staff=1, voice=1),
        _qn("b5_qlong", 64, 4.0, 1.0, onset_sec=2.0, offset_sec=2.50, velocity=18, staff=1, voice=1),
        _qn("b5_bass", 48, 4.0, 1.0, velocity=88, staff=2, voice=1),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    res_snap = copy.deepcopy(res)

    clean = simplify_score_result(res, mode="clean")
    easy = simplify_score_result(res, mode="easy")
    assert res == res_snap  # pure / non-destructive

    clean_ids = {n.note_id for n in clean.notes}
    easy_ids = {n.note_id for n in easy.notes}
    assert "b1_ghost" not in clean_ids
    assert "b1_ghost" not in easy_ids
    for protected_id in ("b1_mel", "b1_bass", "b2_qmel", "b3_qbass", "b4_sole_lh", "b5_qlong"):
        assert protected_id in clean_ids
        assert protected_id in easy_ids


def test_simplify_clean_vs_easy_chord_density_hand_span_voices_and_metadata(tmp_path: Path) -> None:
    """Verify chord density, 12-semitone hand-span cap, voice capping, metadata preservation, and XML validation."""
    grid = _make_grid(num_bars=3, bpm=120.0)
    notes = [
        # Bar 1 beat 1: RH 4-note C major chord with octave doubling (C4, E4, G4, C5) + LH 3-note wide stretch (C2, G2, G3 = 19 st)
        _qn("rh_c4", 60, 0.0, 2.0, staff=1, voice=2),
        _qn("rh_e4", 64, 0.0, 2.0, staff=1, voice=2),
        _qn("rh_g4", 67, 0.0, 2.0, staff=1, voice=2),
        _qn("rh_c5", 72, 0.0, 2.0, staff=1, voice=1),
        _qn("lh_c2", 36, 0.0, 2.0, staff=2, voice=2),
        _qn("lh_g2", 43, 0.0, 2.0, staff=2, voice=2),
        _qn("lh_g3", 55, 0.0, 2.0, staff=2, voice=1),  # 55 - 36 = 19 > 12 semitones!
        # Bar 1 beat 2: overlapping melody/inner voice on RH (voice 1 has half C5 from 0.0..2.0, voice 2 attacks F4 at 1.0..2.0)
        _qn("rh_f4_v2", 65, 1.0, 1.0, staff=1, voice=2),
        # Bar 1 beat 3: 3 voices on RH (v1, v2, v3) and 5-note RH wide stretch (E4, C5, E5, G5, C6 = 20 st)
        _qn("rh_w0", 64, 2.0, 2.0, staff=1, voice=3),
        _qn("rh_w1", 72, 2.0, 2.0, staff=1, voice=2),
        _qn("rh_w2", 76, 2.0, 2.0, staff=1, voice=2),
        _qn("rh_w3", 79, 2.0, 2.0, staff=1, voice=2),
        _qn("rh_w4", 84, 2.0, 2.0, staff=1, voice=1),
        # Bar 2 beat 1: RH G7 chord (G4, B4, D5, F5) + LH bass G2
        _qn("g7_g4", 67, 4.0, 4.0, staff=1, voice=1),
        _qn("g7_b4", 71, 4.0, 4.0, staff=1, voice=1),
        _qn("g7_d5", 74, 4.0, 4.0, staff=1, voice=1),
        _qn("g7_f5", 77, 4.0, 4.0, staff=1, voice=1),
        _qn("g7_lh", 43, 4.0, 4.0, staff=2, voice=1),
    ]
    pedals = [PedalLine(onset_beat=0.0, offset_beat=4.0, onset_quarter=0.0, offset_quarter=4.0)]
    mmap = [{"measure": 1, "start_sec": 0.0, "end_sec": 2.0}, {"measure": 2, "start_sec": 2.0, "end_sec": 4.0}]
    res = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=notes,
        pedal_lines=pedals,
        title="Simplify Test",
        composer="UnitTest",
        metadata={"measure_map": mmap, "custom_tag": "preserved_v1"},
    )
    res_snap = copy.deepcopy(res)

    # Invalid mode must fail explicitly
    with pytest.raises(ValueError):
        simplify_score_result(res, mode="hard")

    clean = simplify_score_result(res, mode="clean")
    easy = simplify_score_result(res, mode="easy")
    assert res == res_snap

    # Metadata, beat_grid, key, pedal_lines preserved
    for out_r in (clean, easy):
        assert out_r.beat_grid.beats_sec == res.beat_grid.beats_sec
        assert out_r.key_fifths == res.key_fifths
        assert out_r.key_mode == res.key_mode
        assert out_r.pedal_lines == res.pedal_lines
        assert out_r.metadata["measure_map"] == mmap
        assert out_r.metadata["custom_tag"] == "preserved_v1"

    # Clean mode: <= 2 voices per staff, <= 4 notes per chord, keeps 4-note C major & G7 chords
    assert all(n.voice in (1, 2) for n in clean.notes)
    clean_b1_rh = sorted(n.pitch for n in clean.notes if n.staff == 1 and n.onset_quarter == 0.0)
    assert clean_b1_rh == [60, 64, 67, 72]
    clean_b1_w = [n.pitch for n in clean.notes if n.staff == 1 and n.onset_quarter == 2.0]
    assert len(clean_b1_w) <= 4 and 84 in clean_b1_w

    # Easy mode: 1 voice per staff, <= 3 RH / <= 2 LH notes, <= 12-semitone hand span, keeps melody + bass
    assert {n.voice for n in easy.notes} == {1}
    easy_b1_rh = sorted(n.pitch for n in easy.notes if n.staff == 1 and n.onset_quarter == 0.0)
    assert easy_b1_rh == [64, 67, 72]  # dropped octave doubling C4 (60), kept E4 + G4 + melody C5!
    easy_b1_lh = sorted(n.pitch for n in easy.notes if n.staff == 2 and n.onset_quarter == 0.0)
    assert easy_b1_lh == [36, 43]  # kept bass C2 + G2 (span 7 <= 12), dropped G3 (19 st)!
    # Check overlapping RH melody C5 trimmed at beat 2 (dur 2.0 -> 1.0) instead of dropped
    mel_c5 = next(n for n in easy.notes if n.staff == 1 and n.onset_quarter == 0.0 and n.pitch == 72)
    assert mel_c5.duration_quarter == pytest.approx(1.0)
    # Check bar 1 beat 3 wide stretch: keeps C6 (84), span <= 12, <= 3 notes
    easy_w = sorted(n.pitch for n in easy.notes if n.staff == 1 and n.onset_quarter == 2.0)
    assert 84 in easy_w and len(easy_w) <= 3 and (max(easy_w) - min(easy_w)) <= 12
    # Check bar 2 G7 chord: keeps F5 (77) + 3rd B4 (71) + 5th D5 (74) (no redundant G4 when LH plays G2!)
    easy_g7 = sorted(n.pitch for n in easy.notes if n.staff == 1 and n.onset_quarter == 4.0)
    assert easy_g7 == [71, 74, 77]

    # Export under None, "clean", "easy" -> all pass validate_musicxml (DTD + partitura + music21)
    for mode_arg in (None, "clean", "easy"):
        xml_p = tmp_path / f"mode_{mode_arg or 'literal'}.musicxml"
        export_musicxml(res, xml_p, simplify=mode_arg)
        val = validate_musicxml(xml_p)
        assert val["valid"] is True
        assert val["attributes_dtd_valid"] is True
        assert val["notes_dtd_valid"] is True
        assert val["barlines_dtd_valid"] is True
        root = ET.parse(str(xml_p)).getroot()
        xml_voices_s1 = {int(n.findtext("voice")) for n in root.findall(".//note") if n.findtext("staff") == "1" and n.find("rest") is None}
        xml_voices_s2 = {int(n.findtext("voice")) for n in root.findall(".//note") if n.findtext("staff") == "2" and n.find("rest") is None}
        if mode_arg == "easy":
            assert xml_voices_s1 <= {1}
            assert xml_voices_s2 <= {5}
        elif mode_arg == "clean":
            assert xml_voices_s1 <= {1, 2}
            assert xml_voices_s2 <= {5, 6}


def test_simplify_and_arpeggios_with_detect_repeats(tmp_path: Path) -> None:
    """Verify rolled chords + simplify ('clean' and 'easy') compose cleanly with detect_repeats=True."""
    # Build an 8-bar repeated piece (bars 1..4 repeated verbatim at bars 5..8 -> 4 visual bars)
    grid = _make_grid(num_bars=8, bpm=100.0)
    notes: List[QuantizedNote] = []
    nid = 0
    for bar in range(1, 9):
        b_q = (bar - 1) * 4.0
        b_s = b_q * 0.6
        # Rolled LH chord on beat 1 (C3-G3-E4) + ghost note in RH + 4-note RH chord on beat 3
        notes.extend(
            [
                _qn(f"n{nid}", 48, b_q, 2.0, onset_sec=b_s + 0.000, offset_sec=b_s + 1.0, staff=2, voice=1, bpm=100.0),
                _qn(f"n{nid+1}", 55, b_q, 2.0, onset_sec=b_s + 0.030, offset_sec=b_s + 1.0, staff=2, voice=1, bpm=100.0),
                _qn(f"n{nid+2}", 64, b_q, 2.0, onset_sec=b_s + 0.060, offset_sec=b_s + 1.0, staff=2, voice=1, bpm=100.0),
                _qn(f"n{nid+3}", 72, b_q, 2.0, velocity=88, staff=1, voice=1, bpm=100.0),
                _qn(f"n{nid+4}", 64, b_q, 0.125, onset_sec=b_s, offset_sec=b_s + 0.05, velocity=15, staff=1, voice=1, bpm=100.0),
                _qn(f"n{nid+5}", 60, b_q + 2.0, 2.0, velocity=80, staff=1, voice=2, bpm=100.0),
                _qn(f"n{nid+6}", 64, b_q + 2.0, 2.0, velocity=80, staff=1, voice=2, bpm=100.0),
                _qn(f"n{nid+7}", 67, b_q + 2.0, 2.0, velocity=80, staff=1, voice=2, bpm=100.0),
                _qn(f"n{nid+8}", 76, b_q + 2.0, 2.0, velocity=90, staff=1, voice=1, bpm=100.0),
            ]
        )
        nid += 9

    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    res_snap = copy.deepcopy(res)

    for simp in (None, "clean", "easy"):
        xml_p = tmp_path / f"rep_{simp or 'none'}.musicxml"
        export_musicxml(res, xml_p, detect_repeats=True, simplify=simp)
        val = validate_musicxml(xml_p)
        assert val["valid"] is True
        root = ET.parse(str(xml_p)).getroot()
        assert len(root.findall(".//measure")) == 4
        assert len(root.findall(".//barline/repeat")) == 2
        if simp in (None, "clean"):
            assert len(root.findall(".//note/notations/arpeggiate[@direction='up']")) == 12  # 4 bars * 3 LH notes
        else:
            # In easy mode LH chord capped to <= 2 notes (so 0 arpeggios >= 3 notes), ghosts dropped, 1 voice/staff
            assert len(root.findall(".//note/notations/arpeggiate")) == 0

    # Input ScoreResult remained unmutated when repeat_map wasn't mutated on simplify runs;
    # run export with simplify="easy" on a clean copy and confirm zero mutation of caller's object
    res2 = copy.deepcopy(res_snap)
    export_musicxml(res2, tmp_path / "rep_easy_pure.musicxml", detect_repeats=True, simplify="easy")
    assert res2 == res_snap


def test_simplify_staggered_roll_and_trapped_grace_keep_voice_caps(tmp_path: Path) -> None:
    """Staggered rolled chords & mid-hold grace notes stay strictly within <=2 ('clean') / <=1 ('easy') XML voices."""
    grid = _make_grid(num_bars=2, bpm=100.0)
    notes = [
        # Bar 1 beat 2: staggered 3-note LH roll with unequal durations (C#4 at 0.75q dur 1.0q; A3 & F#3 at 1.0q dur 0.5q)
        _qn("r0", 61, 0.75, 1.0, onset_sec=0.450, offset_sec=1.100, staff=2, voice=1, under_pedal=True, bpm=100.0),
        _qn("r1", 58, 1.0, 0.5, onset_sec=0.480, offset_sec=1.100, staff=2, voice=1, under_pedal=True, bpm=100.0),
        _qn("r2", 54, 1.0, 0.5, onset_sec=0.500, offset_sec=1.100, staff=2, voice=1, under_pedal=True, bpm=100.0),
        # Bar 1 beat 4 (on_q=3.0..4.0): held v1 & v2 on RH + grace note C6 at 3.875q (2 ticks before bar 2 downbeat)
        _qn("h1", 86, 3.0, 1.0, staff=1, voice=1, bpm=100.0),
        _qn("h2", 69, 3.0, 1.0, staff=1, voice=2, bpm=100.0),
        _qn("gr_end", 84, 3.9166667, 0.05, onset_sec=2.350, offset_sec=2.390, staff=1, voice=1, is_grace=True, bpm=100.0),
        _qn("m2_dn", 83, 4.0, 1.0, measure=2, bib=0.0, staff=1, voice=1, bpm=100.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    for mode_arg, max_s1, max_s2 in (("clean", {1, 2}, {5, 6}), ("easy", {1}, {5})):
        xml_p = tmp_path / f"trapped_{mode_arg}.musicxml"
        export_musicxml(res, xml_p, simplify=mode_arg)
        val = validate_musicxml(xml_p)
        assert val["valid"] is True
        root = ET.parse(str(xml_p)).getroot()
        s1_v = {int(n.findtext("voice")) for n in root.findall(".//note") if n.findtext("staff") == "1" and n.find("rest") is None}
        s2_v = {int(n.findtext("voice")) for n in root.findall(".//note") if n.findtext("staff") == "2" and n.find("rest") is None}
        assert s1_v <= max_s1
        assert s2_v <= max_s2


def test_ghost_unblocked_roll_preserves_easy_one_voice_invariant(tmp_path: Path) -> None:
    """Astra P1: Ghost blocking initial roll must not break easy mode's 1-voice-per-staff guarantee on 2nd pass."""
    grid = _make_grid(num_bars=1, bpm=100.0)
    notes = [
        _qn("c4", 60, 0.0, 2.0, onset_sec=0.000, offset_sec=1.100, velocity=85, staff=1, voice=1, bpm=100.0),
        _qn("ghost", 62, 0.0, 0.125, onset_sec=0.020, offset_sec=0.060, velocity=14, staff=1, voice=1, bpm=100.0),
        _qn("e4", 64, 0.25, 1.75, onset_sec=0.040, offset_sec=1.100, velocity=85, staff=1, voice=1, bpm=100.0),
        _qn("g4", 67, 0.25, 1.75, onset_sec=0.065, offset_sec=1.100, velocity=85, staff=1, voice=1, bpm=100.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_p = tmp_path / "ghost_unblocked_easy.musicxml"
    export_musicxml(res, xml_p, simplify="easy", detect_arpeggios=True)
    val = validate_musicxml(xml_p)
    assert val["valid"] is True
    root = ET.parse(str(xml_p)).getroot()
    s1_voices = {int(n.findtext("voice")) for n in root.findall(".//note") if n.findtext("staff") == "1" and n.find("rest") is None}
    assert s1_voices == {1}
    assert len(root.findall(".//note/notations/arpeggiate[@direction='up']")) == 3


def test_repeat_folding_respects_arpeggio_direction(tmp_path: Path) -> None:
    """Astra P2: Pass 1 ascending roll vs Pass 2 descending roll on identical pitches must NOT fold."""
    grid = _make_grid(num_bars=8, bpm=100.0)
    notes: List[QuantizedNote] = []
    nid = 0
    for bar in range(1, 9):
        b_q = (bar - 1) * 4.0
        b_s = b_q * 0.6
        # Ascending rolls in bars 1..4, descending rolls on identical pitches in bars 5..8
        if bar <= 4:
            lh_seq = [(48, 0.000), (55, 0.030), (64, 0.060)]
        else:
            lh_seq = [(64, 0.000), (55, 0.030), (48, 0.060)]
        for p, dt in lh_seq:
            notes.append(_qn(f"n{nid}", p, b_q, 2.0, onset_sec=b_s + dt, offset_sec=b_s + 1.0, staff=2, voice=1, bpm=100.0))
            nid += 1
        notes.append(_qn(f"n{nid}", 72, b_q, 2.0, staff=1, voice=1, bpm=100.0))
        notes.append(_qn(f"n{nid+1}", 76, b_q + 2.0, 2.0, staff=1, voice=1, bpm=100.0))
        nid += 2

    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_p = tmp_path / "rep_mixed_arp_dir.musicxml"
    export_musicxml(res, xml_p, detect_repeats=True, detect_arpeggios=True)
    val = validate_musicxml(xml_p)
    assert val["valid"] is True
    root = ET.parse(str(xml_p)).getroot()
    assert len(root.findall(".//measure")) == 8
    assert len(root.findall(".//note/notations/arpeggiate[@direction='up']")) == 12
    assert len(root.findall(".//note/notations/arpeggiate[@direction='down']")) == 12


def test_simultaneous_cross_staff_arpeggios_numbered_and_same_staff_protected(tmp_path: Path) -> None:
    """Astra P2: Independent RH+LH simultaneous rolls get distinct number='1'/'2'; same-staff conflicts avoided."""
    grid = _make_grid(num_bars=1, bpm=100.0)
    notes = [
        # RH ascending roll at beat 1
        _qn("rh0", 60, 0.0, 2.0, onset_sec=0.000, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        _qn("rh1", 64, 0.0, 2.0, onset_sec=0.030, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        _qn("rh2", 72, 0.0, 2.0, onset_sec=0.060, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        # LH descending roll at beat 1
        _qn("lh0", 55, 0.0, 2.0, onset_sec=0.005, offset_sec=1.0, staff=2, voice=1, bpm=100.0),
        _qn("lh1", 48, 0.0, 2.0, onset_sec=0.035, offset_sec=1.0, staff=2, voice=1, bpm=100.0),
        _qn("lh2", 43, 0.0, 2.0, onset_sec=0.065, offset_sec=1.0, staff=2, voice=1, bpm=100.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_p = tmp_path / "sim_rh_lh_arp.musicxml"
    export_musicxml(res, xml_p)
    val = validate_musicxml(xml_p)
    assert val["valid"] is True
    root = ET.parse(str(xml_p)).getroot()
    rh_nums = {a.get("number") for n in root.findall(".//note") if n.findtext("staff") == "1" for a in n.findall("notations/arpeggiate")}
    lh_nums = {a.get("number") for n in root.findall(".//note") if n.findtext("staff") == "2" for a in n.findall("notations/arpeggiate")}
    assert rh_nums == {"1"}
    assert lh_nums == {"2"}

    # Ambiguous overlapping opposing-direction tangle on the same staff is atomically rejected (0 groups)
    same_staff_two = [
        _qn("u0", 72, 0.0, 2.0, onset_sec=0.000, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        _qn("u1", 76, 0.0, 2.0, onset_sec=0.025, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        _qn("u2", 84, 0.0, 2.0, onset_sec=0.050, offset_sec=1.0, staff=1, voice=1, bpm=100.0),
        _qn("d0", 67, 0.0, 2.0, onset_sec=0.080, offset_sec=1.0, staff=1, voice=2, bpm=100.0),
        _qn("d1", 64, 0.0, 2.0, onset_sec=0.105, offset_sec=1.0, staff=1, voice=2, bpm=100.0),
        _qn("d2", 60, 0.0, 2.0, onset_sec=0.130, offset_sec=1.0, staff=1, voice=2, bpm=100.0),
    ]
    arp_same = detect_rolled_chords(same_staff_two, beat_grid=grid)
    assert len(arp_same.groups) == 0


def test_notations_dtd_validator_accepts_any_choice_order_and_enforces_editorial_prefix() -> None:
    """Astra P2: MusicXML 3.1 <notations> allows choice tags in any order after optional footnote/level."""
    def _wrap_note(notations_inner: str) -> ET.Element:
        return ET.fromstring(
            f"<score-partwise><part id='P1'><measure number='1'>"
            f"<note><pitch><step>C</step><octave>4</octave></pitch><duration>24</duration>"
            f"<voice>1</voice><type>quarter</type><staff>1</staff>"
            f"<notations>{notations_inner}</notations></note>"
            f"</measure></part></score-partwise>"
        )

    assert _validate_notes_dtd_order(_wrap_note("<footnote>ed</footnote><level>1</level><arpeggiate direction='up'/><tied type='start'/>"))
    assert not _validate_notes_dtd_order(_wrap_note("<tied type='start'/><footnote>late</footnote>"))
    assert not _validate_notes_dtd_order(_wrap_note("<level>1</level><footnote>swapped</footnote>"))


def test_clean_mode_caps_simultaneous_held_and_new_notes_across_voices(tmp_path: Path) -> None:
    """Astra P2: Clean mode caps active held + newly attacked pitches on one hand to <= 4."""
    grid = _make_grid(num_bars=1, bpm=120.0)
    notes = [
        # Beat 1 (0..2q): 4 held RH notes in voice 1
        _qn("h0", 72, 0.0, 2.0, staff=1, voice=1),
        _qn("h1", 76, 0.0, 2.0, staff=1, voice=1),
        _qn("h2", 79, 0.0, 2.0, staff=1, voice=1),
        _qn("h3", 84, 0.0, 2.0, staff=1, voice=1),
        # Beat 2 (1..2q): 4 different RH notes in voice 2
        _qn("n0", 62, 1.0, 1.0, staff=1, voice=2),
        _qn("n1", 65, 1.0, 1.0, staff=1, voice=2),
        _qn("n2", 69, 1.0, 1.0, staff=1, voice=2),
        _qn("n3", 71, 1.0, 1.0, staff=1, voice=2),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    clean = simplify_score_result(res, mode="clean")
    # Count simultaneously sounding RH notes at q=1.25 (midway through beat 2)
    sounding_at_125 = [
        n for n in clean.notes if n.staff == 1 and n.onset_quarter <= 1.25 < (n.onset_quarter + n.duration_quarter)
    ]
    assert len({n.pitch for n in sounding_at_125}) <= 4
    assert all(n.voice in (1, 2) for n in clean.notes)
    xml_p = tmp_path / "clean_held_cap.musicxml"
    export_musicxml(res, xml_p, simplify="clean")
    assert validate_musicxml(xml_p)["valid"] is True


def test_rolled_chord_rejects_6_8_16th_figure_pickup_exhaustion_and_time_translation_drift() -> None:
    """Astra P2: Reject 3-note 6/8 16th figures, prevent dual-hand pickup wipeout, and stay invariant across offsets."""
    # 1. 6/8 at dotted-quarter = 160 BPM -> 16th = 0.0625s at quarter positions 0, 0.25, 0.50
    grid_68 = _make_grid(num_bars=2, ts=TimeSignature(6, 8), bpm=160.0)
    sixteenths_68 = [
        _qn("s0", 60, 0.00, 0.50, onset_sec=0.0000, offset_sec=0.400, measure=1, bib=0.0, staff=1, under_pedal=True, bpm=160.0),
        _qn("s1", 64, 0.25, 0.50, onset_sec=0.0625, offset_sec=0.400, measure=1, bib=1.0 / 6.0, staff=1, under_pedal=True, bpm=160.0),
        _qn("s2", 67, 0.50, 0.50, onset_sec=0.1250, offset_sec=0.400, measure=1, bib=2.0 / 6.0, staff=1, under_pedal=True, bpm=160.0),
    ]
    assert detect_rolled_chords(sixteenths_68, beat_grid=grid_68).groups == ()

    # 2. Two simultaneous rolls (RH + LH) each having 1 pickup note in m=0 must NOT jointly empty m=0
    ibi = 0.60
    pu_grid = BeatGrid(
        beats_sec=[i * ibi for i in range(9)],
        downbeats_sec=[ibi, 5 * ibi],
        downbeat_indices=[1, 5],
        time_signature=TimeSignature(4, 4),
        pickup_beats=1,
        tempo_bpm_median=100.0,
    )
    dual_pu = [
        _qn("pu_rh0", 60, 0.75, 2.25, onset_sec=0.560, offset_sec=1.500, measure=0, bib=0.75, staff=1, bpm=100.0),
        _qn("pu_rh1", 64, 1.00, 2.00, onset_sec=0.590, offset_sec=1.500, measure=1, bib=0.00, staff=1, bpm=100.0),
        _qn("pu_rh2", 67, 1.00, 2.00, onset_sec=0.620, offset_sec=1.500, measure=1, bib=0.00, staff=1, bpm=100.0),
        _qn("pu_lh0", 40, 0.75, 2.25, onset_sec=0.560, offset_sec=1.500, measure=0, bib=0.75, staff=2, bpm=100.0),
        _qn("pu_lh1", 47, 1.00, 2.00, onset_sec=0.590, offset_sec=1.500, measure=1, bib=0.00, staff=2, bpm=100.0),
        _qn("pu_lh2", 52, 1.00, 2.00, onset_sec=0.620, offset_sec=1.500, measure=1, bib=0.00, staff=2, bpm=100.0),
    ]
    arp_pu = detect_rolled_chords(dual_pu, beat_grid=pu_grid)
    assert any(n.measure == 0 for n in arp_pu.adjusted_notes)

    # 3. Exact 12ms step boundary must behave identically at t0 = 0, 4, 8, 16, 1000 seconds
    for t0 in (0.0, 4.0, 8.0, 16.0, 1000.0):
        g_t = _make_grid(num_bars=2, bpm=100.0)
        triad_12ms = [
            _qn("t0", 60, 0.0, 2.0, onset_sec=t0, offset_sec=t0 + 0.5, staff=1, bpm=100.0),
            _qn("t1", 64, 0.0, 2.0, onset_sec=t0 + 0.012, offset_sec=t0 + 0.5, staff=1, bpm=100.0),
            _qn("t2", 67, 0.0, 2.0, onset_sec=t0 + 0.024, offset_sec=t0 + 0.5, staff=1, bpm=100.0),
        ]
        res_t = detect_rolled_chords(triad_12ms, beat_grid=g_t)
        assert len(res_t.groups) == 1, f"Failed translation invariance at t0={t0}"


def test_simplify_deep_copies_nested_metadata_and_drops_stale_repeat_map() -> None:
    """Astra P2: Simplified metadata deep-copies nested values and strips stale unsimplified repeat_map."""
    grid = _make_grid(num_bars=2, bpm=120.0)
    res = ScoreResult(
        beat_grid=grid,
        key_fifths=0,
        key_mode="major",
        notes=[_qn("n0", 60, 0.0, 1.0, staff=1)],
        pedal_lines=[],
        metadata={
            "repeat_map": {"folded": True, "repeats": [{"visual_body": [1, 4]}]},
            "measure_map": [{"measure": 1, "start_sec": 0.0}],
            "custom_nested": {"tags": ["a"]},
        },
    )
    simp = simplify_score_result(res, mode="clean")
    assert "repeat_map" not in simp.metadata
    assert res.metadata["repeat_map"]["repeats"] == [{"visual_body": [1, 4]}]  # type: ignore[index]
    simp.metadata["measure_map"][0]["measure"] = 999  # type: ignore[index]
    simp.metadata["custom_nested"]["tags"].append("b")  # type: ignore[index]
    assert res.metadata["measure_map"][0]["measure"] == 1  # type: ignore[index]
    assert res.metadata["custom_nested"]["tags"] == ["a"]  # type: ignore[index]


def test_score_midi_cli_accepts_simplify_flag() -> None:
    """Verify score_midi.py CLI exposes --simplify {clean,easy} cleanly."""
    from score_midi import build_parser as build_score_midi_parser

    parser = build_score_midi_parser()
    args_none = parser.parse_args(["piece.mid"])
    assert args_none.simplify is None
    args_clean = parser.parse_args(["piece.mid", "--simplify", "clean"])
    assert args_clean.simplify == "clean"
    args_easy = parser.parse_args(["piece.mid", "--simplify", "easy"])
    assert args_easy.simplify == "easy"
    with pytest.raises(SystemExit):
        parser.parse_args(["piece.mid", "--simplify", "invalid"])


def test_all_musician_features_combined_valid_and_osmd_safe(tmp_path: Path) -> None:
    """Cross-feature integration: dynamics + wedges + 8va/8vb + arpeggios + repeats + simplify."""
    grid = _make_grid(num_bars=12, bpm=100.0)
    notes: List[QuantizedNote] = []
    nid = 0
    # Bars 1..4 repeated verbatim in bars 5..8 (soft p, LH rolled chords + high treble 8va melody + ghost notes),
    # followed by bars 9..12 crescendo into ff with low bass 8vb & dense RH chords.
    for bar in range(1, 13):
        b_q = (bar - 1) * 4.0
        b_s = b_q * 0.6
        if bar <= 8:
            vel = 48
            # LH ascending 3-note rolled chord on beat 1
            for p, dt in ((48, 0.000), (55, 0.030), (64, 0.060)):
                notes.append(
                    _qn(f"n{nid}", p, b_q, 2.0, onset_sec=b_s + dt, offset_sec=b_s + 1.0, velocity=vel, staff=2, voice=1, bpm=100.0)
                )
                nid += 1
            # High treble 8va melody (C6..G6) + quiet ghost note + secondary voice
            for bi, p in enumerate((88, 91, 93, 96)):
                notes.append(
                    _qn(f"n{nid}", p, b_q + bi, 1.0, velocity=vel + 4, staff=1, voice=1, bpm=100.0)
                )
                nid += 1
            notes.append(
                _qn(f"n{nid}", 72, b_q + 1.0, 0.125, onset_sec=b_s + 0.6, offset_sec=b_s + 0.64, velocity=14, staff=1, voice=2, bpm=100.0)
            )
            nid += 1
        else:
            # Crescendo across bars 9..12 from vel 52 -> 108, low bass 8vb + dense RH chords
            bar_vel = 52 + (bar - 9) * 18
            for bi, p in enumerate((28, 29, 31, 33)):
                notes.append(
                    _qn(f"n{nid}", p, b_q + bi, 1.0, velocity=bar_vel, staff=2, voice=1, bpm=100.0)
                )
                nid += 1
            # Dense 5-note RH chord (span 19st) rolled on beat 1 of bar 11..12
            rh_pitches = (60, 64, 67, 72, 79)
            for idx_p, p in enumerate(rh_pitches):
                dt = idx_p * 0.025 if bar >= 11 else 0.0
                notes.append(
                    _qn(
                        f"n{nid}",
                        p,
                        b_q,
                        2.0,
                        onset_sec=b_s + dt,
                        offset_sec=b_s + 1.0,
                        velocity=bar_vel + 4,
                        staff=1,
                        voice=1,
                        bpm=100.0,
                    )
                )
                nid += 1
            notes.append(_qn(f"n{nid}", 76, b_q + 2.0, 2.0, velocity=bar_vel + 4, staff=1, voice=1, bpm=100.0))
            nid += 1

    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    for simp in (None, "clean", "easy"):
        xml_p = tmp_path / f"all_features_{simp or 'none'}.musicxml"
        export_musicxml(
            res,
            xml_p,
            detect_repeats=True,
            emit_dynamics=True,
            emit_ottava=True,
            detect_arpeggios=True,
            simplify=simp,
        )
        val = validate_musicxml(xml_p)
        assert val["valid"] is True, f"Invalid MusicXML in simplify={simp}: {val}"
        assert val["directions_dtd_valid"] is True
        assert val["notes_dtd_valid"] is True
        assert val["wedge_starts"] == val["wedge_stops"]
        assert val["octave_shift_starts"] == val["octave_shift_stops"]

        root = ET.parse(str(xml_p)).getroot()
        assert len(root.findall(".//direction/direction-type/dynamics")) >= 2
        assert len(root.findall(".//direction/direction-type/octave-shift[@type='down']")) >= 1
        assert len(root.findall(".//direction/direction-type/octave-shift[@type='up']")) >= 1
        assert len(root.findall(".//barline/repeat")) == 2
        assert len(root.findall(".//measure")) == 8  # 12 bars folded to 8
        if simp in (None, "clean"):
            assert len(root.findall(".//note/notations/arpeggiate")) >= 12


def test_ottava_and_arpeggio_preserve_sounding_pitches(tmp_path: Path) -> None:
    """Rolled chord inside an 8va span keeps exact sounding pitches in MusicXML / partitura."""
    import partitura as pt

    grid = _make_grid(num_bars=2, bpm=100.0)
    notes: List[QuantizedNote] = []
    nid = 0
    for bar in range(1, 3):
        b_q = (bar - 1) * 4.0
        b_s = b_q * 0.6
        # Rolled high chord on beat 1 (E6, G#6, B6, E7) + high melody notes to trigger 8va
        for idx_p, p in enumerate((88, 92, 95, 100)):
            notes.append(
                _qn(
                    f"n{nid}",
                    p,
                    b_q,
                    1.0,
                    onset_sec=b_s + idx_p * 0.025,
                    offset_sec=b_s + 0.55,
                    velocity=84,
                    staff=1,
                    voice=1,
                    bpm=100.0,
                )
            )
            nid += 1
        for bi, p in enumerate((92, 95, 96), start=1):
            notes.append(_qn(f"n{nid}", p, b_q + bi, 1.0, velocity=84, staff=1, voice=1, bpm=100.0))
            nid += 1
        notes.append(_qn(f"n{nid}", 48, b_q, 4.0, velocity=72, staff=2, voice=1, bpm=100.0))
        nid += 1

    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_p = tmp_path / "ottava_arp_pitch.musicxml"
    export_musicxml(res, xml_p, emit_dynamics=True, emit_ottava=True, detect_arpeggios=True)
    val = validate_musicxml(xml_p)
    assert val["valid"] is True
    root = ET.parse(str(xml_p)).getroot()
    assert len(root.findall(".//direction/direction-type/octave-shift[@type='down']")) >= 1
    assert len(root.findall(".//note/notations/arpeggiate[@direction='up']")) == 8

    pt_score = pt.load_score(str(xml_p))
    pt_pitches = sorted(int(x) for x in pt.score.merge_parts(pt_score).note_array()["pitch"])
    expected_pitches = sorted(int(n.pitch) for n in notes)
    assert pt_pitches == expected_pitches


def test_astra_integration_p2_regressions(tmp_path: Path) -> None:
    """Regressions for all 3 Astra cross-feature integration P2 findings."""
    from scorer.musicxml import build_musicxml_tree

    # 1. Cached repeat_map from unsimplified export MUST NOT erase notes in a subsequent simplify='clean' export
    grid8 = _make_grid(num_bars=8, bpm=100.0)
    notes_p1: List[QuantizedNote] = []
    nid = 0
    for bar in range(1, 9):
        b_q = (bar - 1) * 4.0
        for bi in range(4):
            q = b_q + float(bi)
            # Identical 4-note RH chord in bars 1..8, EXCEPT bars 1..4 have quiet G4 ghosts (dropped by clean)
            # while bars 5..8 have loud G4 inner notes (kept by clean), plus 8va melody in bars 1..4 vs non-8va!
            notes_p1.append(_qn(f"p{nid}", 91 if bar <= 4 else 91, q, 1.0, velocity=82, staff=1, voice=1, bpm=100.0))
            notes_p1.append(_qn(f"p{nid+1}", 72, q, 1.0, velocity=80, staff=1, voice=1, bpm=100.0))
            notes_p1.append(_qn(f"p{nid+2}", 60, q, 1.0, velocity=80, staff=2, voice=1, bpm=100.0))
            if bar <= 4:
                notes_p1.append(_qn(f"p{nid+3}", 67, q, 0.125, onset_sec=q * 0.6, offset_sec=q * 0.6 + 0.04, velocity=14, staff=1, voice=2, bpm=100.0))
            else:
                notes_p1.append(_qn(f"p{nid+3}", 67, q, 1.0, velocity=84, staff=1, voice=1, bpm=100.0))
            nid += 4
    res_shared = ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=notes_p1, pedal_lines=[])
    res_fresh = copy.deepcopy(res_shared)

    # First run unsimplified export with detect_repeats=True (populates repeat_map on res_shared.metadata)
    export_musicxml(res_shared, tmp_path / "p2_1_unsimp.musicxml", detect_repeats=True)
    # Then run clean export on BOTH res_shared and fresh copy: they must be byte-for-byte identical!
    p_shared_clean = tmp_path / "p2_1_shared_clean.musicxml"
    p_fresh_clean = tmp_path / "p2_1_fresh_clean.musicxml"
    export_musicxml(res_shared, p_shared_clean, detect_repeats=True, simplify="clean")
    export_musicxml(res_fresh, p_fresh_clean, detect_repeats=True, simplify="clean")
    assert p_shared_clean.read_bytes() == p_fresh_clean.read_bytes()
    assert validate_musicxml(p_shared_clean)["valid"] is True

    # 2. Easy simplification creating identical melody with p (vel=42) vs ff (vel=99) must NOT fold away ff
    notes_p2: List[QuantizedNote] = []
    nid = 0
    for bar in range(1, 9):
        b_q = (bar - 1) * 4.0
        vel = 42 if bar <= 4 else 99
        for bi, mel in enumerate((72, 74, 76, 79)):
            q = b_q + float(bi)
            # Same top melody, different deep chord tones that easy mode drops (span > 12st / > 3 notes)
            chord_tones = (52, 55, 60, mel) if bar <= 4 else (53, 57, 62, mel)
            for p in chord_tones:
                notes_p2.append(_qn(f"e{nid}", p, q, 1.0, velocity=vel, staff=1, voice=1, bpm=100.0))
                nid += 1
            notes_p2.append(_qn(f"e{nid}", 48, q, 1.0, velocity=vel, staff=2, voice=1, bpm=100.0))
            nid += 1
    res_p2 = ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=notes_p2, pedal_lines=[])
    p_easy_rep = tmp_path / "p2_2_easy_rep.musicxml"
    export_musicxml(res_p2, p_easy_rep, detect_repeats=True, simplify="easy")
    assert validate_musicxml(p_easy_rep)["valid"] is True
    root_p2 = ET.parse(str(p_easy_rep)).getroot()
    assert len(root_p2.findall(".//measure")) == 8  # Not folded!
    dyn_tags = [next(iter(d)).tag for d in root_p2.findall(".//direction/direction-type/dynamics")]
    assert "p" in dyn_tags and "ff" in dyn_tags

    # 2b. Melody-only velocity jump (42 -> 99) over constant soft LH accompaniment (45) must NOT fold,
    # and cached repeat_map from emit_dynamics=False or standalone detect_repeat_sections must not poison dynamics!
    from scorer.repeats import detect_repeat_sections

    mel_acc_notes: List[QuantizedNote] = []
    for i in range(32):
        for j in range(4):
            mel_acc_notes.append(
                _qn(
                    f"ma_{i}_{j}",
                    72 + (i % 4) if j == 0 else 40 + 4 * j,
                    float(i),
                    1.0,
                    velocity=(42 if i < 16 else 99) if j == 0 else 45,
                    staff=1 if j == 0 else 2,
                    voice=1,
                    bpm=100.0,
                )
            )
    res_ma = ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=mel_acc_notes, pedal_lines=[])
    r_ma_fresh = build_musicxml_tree(copy.deepcopy(res_ma), detect_repeats=True)
    assert len(r_ma_fresh.findall(".//measure")) == 8
    assert [x.tag for x in r_ma_fresh.findall(".//dynamics/*")] == ["p", "ff"]

    # Standalone detect_repeat_sections cached in metadata must still unfold when emit_dynamics=True
    res_ma_cached = copy.deepcopy(res_ma)
    res_ma_cached.metadata["repeat_map"] = detect_repeat_sections(res_ma_cached)
    r_ma_c = build_musicxml_tree(res_ma_cached, detect_repeats=True, emit_dynamics=True)
    assert len(r_ma_c.findall(".//measure")) == 8
    assert [x.tag for x in r_ma_c.findall(".//dynamics/*")] == ["p", "ff"]

    # emit_dynamics=False followed by emit_dynamics=True followed by default export must not fold back
    res_ma_seq = copy.deepcopy(res_ma)
    r_nod = build_musicxml_tree(res_ma_seq, detect_repeats=True, emit_dynamics=False)
    assert len(r_nod.findall(".//measure")) == 4
    r_dyn = build_musicxml_tree(res_ma_seq, detect_repeats=True, emit_dynamics=True)
    assert len(r_dyn.findall(".//measure")) == 8
    r_def = build_musicxml_tree(res_ma_seq)
    assert len(r_def.findall(".//measure")) == 8
    assert [x.tag for x in r_def.findall(".//dynamics/*")] == ["p", "ff"]

    # 2c. Moving LH sixteenth accompaniment (3 intervening notes/beat at vel 45) must NOT dilute RH melody jump (42 -> 99);
    # and a steady-velocity fold cached under emit_dynamics=False remains folded on subsequent default export!
    mov_notes: List[QuantizedNote] = []
    steady_notes: List[QuantizedNote] = []
    for i in range(32):
        mov_notes.append(_qn(f"mv_{i}", 72 + (i % 4), float(i), 1.0, velocity=(42 if i < 16 else 99), staff=1, voice=1, bpm=100.0))
        steady_notes.append(_qn(f"st_{i}", 72 + (i % 4), float(i), 1.0, velocity=60, staff=1, voice=1, bpm=100.0))
        for j in range(3):
            off = (j + 1) * 0.25
            mov_notes.append(_qn(f"mv_{i}_{j}", 40 + 4 * j, float(i) + off, 0.25, velocity=45, staff=2, voice=1, bpm=100.0))
            steady_notes.append(_qn(f"st_{i}_{j}", 40 + 4 * j, float(i) + off, 0.25, velocity=45, staff=2, voice=1, bpm=100.0))
    r_mov = build_musicxml_tree(ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=mov_notes, pedal_lines=[]), detect_repeats=True)
    assert len(r_mov.findall(".//measure")) == 8
    assert [x.tag for x in r_mov.findall(".//dynamics/*")] == ["p", "ff"]

    res_steady = ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=steady_notes, pedal_lines=[])
    r_st_nod = build_musicxml_tree(res_steady, detect_repeats=True, emit_dynamics=False)
    assert len(r_st_nod.findall(".//measure")) == 4
    r_st_def = build_musicxml_tree(res_steady)
    assert len(r_st_def.findall(".//measure")) == 4  # Valid steady fold preserved on default export!
    assert res_steady.metadata["repeat_map"]["folded"] is True  # type: ignore[index]

    # 2d. Top RH melody jump (42 -> 99) over loud constant lower RH chord tones (84) + LH (45) must NOT fold!
    inner_loud_notes = [
        _qn(f"il_{i}_{j}", p, float(i), 1.0, velocity=v, staff=s, voice=1, bpm=100.0)
        for i in range(32)
        for j, (p, v, s) in enumerate([(76 + (i % 4), 42 if i < 16 else 99, 1), (64 + (i % 2), 84, 1), (60, 84, 1), (48, 45, 2)])
    ]
    res_il = ScoreResult(beat_grid=grid8, key_fifths=0, key_mode="major", notes=inner_loud_notes, pedal_lines=[])
    r_il_fresh = build_musicxml_tree(copy.deepcopy(res_il), detect_repeats=True)
    assert len(r_il_fresh.findall(".//measure")) == 8
    assert [x.tag for x in r_il_fresh.findall(".//dynamics/*")] == ["p", "ff"]
    build_musicxml_tree(res_il, detect_repeats=True, emit_dynamics=False)
    r_il_def = build_musicxml_tree(res_il)
    assert len(r_il_def.findall(".//measure")) == 8
    assert [x.tag for x in r_il_def.findall(".//dynamics/*")] == ["p", "ff"]

    # 3. Keyword-only guard: passing 7th positional arg to build_musicxml_tree / 8th to export_musicxml raises TypeError
    with pytest.raises(TypeError):
        build_musicxml_tree(res_p2, True, False, None, True, True, False)  # type: ignore[misc]
    with pytest.raises(TypeError):
        export_musicxml(res_p2, tmp_path / "bad_pos.musicxml", True, False, None, True, True, False)  # type: ignore[misc]


def test_osmd_faithful_rolls_cross_voice_arp_and_simultaneous_companions(tmp_path: Path) -> None:
    """OSMD 3.0.0 fidelity: complete single-voice strokes (incl. simultaneous companions) & cross-voice italic 'arp.'."""
    grid = _make_grid(num_bars=4, bpm=100.0)
    notes = [
        # Bar 1 beat 1 (Debussy m.72 RH shape, under sustain pedal): 3 voices with distinct durations -> italic 'arp.' above staff 1
        _qn("deb0", 77, 0.0, 1.5, onset_sec=0.000, offset_sec=0.544, staff=1, voice=2, under_pedal=True, bpm=100.0),
        _qn("deb1", 80, 0.0, 0.5, onset_sec=0.0585, offset_sec=0.1185, staff=1, voice=3, under_pedal=True, bpm=100.0),
        _qn("deb2", 85, 0.125, 1.5, onset_sec=0.121, offset_sec=0.543, staff=1, voice=1, under_pedal=True, bpm=100.0),
        # Bar 2 beat 1 (Hedwig m.23 RH shape): D4/G4/Bb4/D5 with D5 +8.1ms after Bb4 -> 4-note single-voice stroke
        _qn("hed0", 62, 4.0, 1.0, onset_sec=2.400, offset_sec=2.986, staff=1, voice=1, bpm=100.0),
        _qn("hed1", 67, 4.0, 1.0, onset_sec=2.4309, offset_sec=3.046, staff=1, voice=1, bpm=100.0),
        _qn("hed2", 70, 4.0, 1.0, onset_sec=2.4802, offset_sec=3.066, staff=1, voice=1, bpm=100.0),
        _qn("hed3", 74, 4.0, 1.0, onset_sec=2.4883, offset_sec=3.089, staff=1, voice=1, bpm=100.0),
        # Bar 3 beat 1 (Wannabe m.28 LH shape): Eb4/Gb4 at +0.8ms then Bb3 (+13ms) then Gb3 (+29.1ms) -> 4-note down stroke
        _qn("wan0", 63, 8.0, 0.75, onset_sec=4.800, offset_sec=4.955, staff=2, voice=1, bpm=100.0),
        _qn("wan1", 66, 8.0, 0.75, onset_sec=4.8008, offset_sec=4.972, staff=2, voice=1, bpm=100.0),
        _qn("wan2", 58, 8.0, 0.75, onset_sec=4.8130, offset_sec=4.978, staff=2, voice=1, bpm=100.0),
        _qn("wan3", 54, 8.0, 0.75, onset_sec=4.8291, offset_sec=4.975, staff=2, voice=1, bpm=100.0),
        # Bar 4 beat 1 (Wannabe m.26 LH cross-voice shape): Gb4/Db4 (+2.1ms, dur 1.0) + Bb3/Gb3 (dur 0.5) -> italic 'arp.' below staff 2
        _qn("w26_0", 66, 12.0, 1.0, onset_sec=7.200, offset_sec=7.508, staff=2, voice=1, bpm=100.0),
        _qn("w26_1", 61, 12.0, 1.0, onset_sec=7.2021, offset_sec=7.895, staff=2, voice=1, bpm=100.0),
        _qn("w26_2", 58, 12.25, 0.5, onset_sec=7.2330, offset_sec=7.897, staff=2, voice=2, bpm=100.0),
        _qn("w26_3", 54, 12.25, 0.5, onset_sec=7.2517, offset_sec=7.937, staff=2, voice=2, bpm=100.0),
    ]
    res = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=notes, pedal_lines=[])
    xml_p = tmp_path / "osmd_faithful_rolls.musicxml"
    export_musicxml(res, xml_p)
    val = validate_musicxml(xml_p)
    assert val["valid"] is True
    assert val["directions_dtd_valid"] is True
    assert val["notes_dtd_valid"] is True

    root = ET.parse(str(xml_p)).getroot()
    # Bar 1 (Debussy m.72): 0 <arpeggiate/>, 1 italic 'arp.' above staff 1
    m1 = root.find("./part/measure[@number='1']")
    assert m1 is not None and len(m1.findall(".//arpeggiate")) == 0
    m1_arps = [d for d in m1.findall("direction") if (d.findtext("direction-type/words") or "").strip() == "arp."]
    assert len(m1_arps) == 1 and m1_arps[0].get("placement") == "above" and m1_arps[0].findtext("staff") == "1"

    # Bar 2 (Hedwig m.23): 4-note complete ascending stroke
    m2 = root.find("./part/measure[@number='2']")
    assert m2 is not None and len(m2.findall(".//arpeggiate[@direction='up']")) == 4

    # Bar 3 (Wannabe m.28): 4-note complete descending stroke
    m3 = root.find("./part/measure[@number='3']")
    assert m3 is not None and len(m3.findall(".//arpeggiate[@direction='down']")) == 4

    # Bar 4 (Wannabe m.26): cross-voice LH -> 0 <arpeggiate/>, 1 italic 'arp.' below staff 2
    m4 = root.find("./part/measure[@number='4']")
    assert m4 is not None and len(m4.findall(".//arpeggiate")) == 0
    m4_arps = [d for d in m4.findall("direction") if (d.findtext("direction-type/words") or "").strip() == "arp."]
    assert len(m4_arps) == 1 and m4_arps[0].get("placement") == "below" and m4_arps[0].findtext("staff") == "2"


def test_cluster_first_atomic_invariants_and_order_invariance() -> None:
    """Declarative cluster-first invariants: detached separation, chained-bucket monotonicity, overlong rejection, order invariance."""
    import random
    from scorer.musicxml import build_musicxml_tree

    grid = _make_grid(num_bars=2, bpm=100.0)

    # 1. Detached lead-in note released BEFORE roll starts does NOT spoil a clean 3-note roll
    detached_plus_roll = [
        _qn("det", 74, 0.0, 0.125, onset_sec=0.000, offset_sec=0.020, staff=1, voice=1, bpm=100.0),
        _qn("r0", 60, 0.25, 1.0, onset_sec=0.050, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("r1", 64, 0.25, 1.0, onset_sec=0.080, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("r2", 72, 0.25, 1.0, onset_sec=0.110, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
    ]
    res_det = detect_rolled_chords(detached_plus_roll, beat_grid=grid)
    assert len(res_det.groups) == 1
    assert res_det.groups[0].note_ids == ("r0", "r1", "r2")

    # 2. Chained-bucket [0, 7, 14]ms pairwise monotonicity: non-monotonic pair (0ms p=64 vs 14ms p=60) MUST reject!
    chained_bad = [
        _qn("c0", 64, 0.0, 1.0, onset_sec=0.000, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("c1", 62, 0.0, 1.0, onset_sec=0.007, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("c2", 60, 0.0, 1.0, onset_sec=0.014, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("c3", 67, 0.0, 1.0, onset_sec=0.040, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
        _qn("c4", 72, 0.0, 1.0, onset_sec=0.070, offset_sec=0.600, staff=1, voice=1, bpm=100.0),
    ]
    assert detect_rolled_chords(chained_bad, beat_grid=grid).groups == ()

    # 3. Overlapping overlong component (>160ms total span) rejected atomically (0 marks, byte-identical to detect_arpeggios=False)
    overlong = [
        _qn(f"ov{k}", p, 0.0, 1.0, onset_sec=ms / 1000.0, offset_sec=0.600, staff=1, voice=1, bpm=100.0)
        for k, (p, ms) in enumerate([(48, 0), (55, 45), (60, 90), (67, 130), (72, 168)])
    ]
    res_ov = ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=overlong, pedal_lines=[])
    t_on = build_musicxml_tree(res_ov, auto_clefs=False, detect_arpeggios=True)
    t_off = build_musicxml_tree(res_ov, auto_clefs=False, detect_arpeggios=False)
    assert len(t_on.findall(".//arpeggiate")) == 0
    assert ET.tostring(t_on.getroot()) == ET.tostring(t_off.getroot())

    # 4. Input permutation invariance (simultaneous + rolled notes produce identical XML under any shuffle)
    perm_notes = [
        _qn("p0", 63, 0.0, 1.0, onset_sec=0.000, offset_sec=0.600, staff=2, voice=1, bpm=100.0),
        _qn("p1", 66, 0.0, 1.0, onset_sec=0.000, offset_sec=0.600, staff=2, voice=1, bpm=100.0),
        _qn("p2", 58, 0.0, 1.0, onset_sec=0.020, offset_sec=0.600, staff=2, voice=1, bpm=100.0),
        _qn("p3", 54, 0.0, 1.0, onset_sec=0.045, offset_sec=0.600, staff=2, voice=1, bpm=100.0),
    ]
    base_xml = ET.tostring(
        build_musicxml_tree(ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=perm_notes, pedal_lines=[]), auto_clefs=False).getroot()
    )
    rng = random.Random(42)
    for _ in range(5):
        shuf = list(perm_notes)
        rng.shuffle(shuf)
        shuf_xml = ET.tostring(
            build_musicxml_tree(ScoreResult(beat_grid=grid, key_fifths=0, key_mode="major", notes=shuf, pedal_lines=[]), auto_clefs=False).getroot()
        )
        assert shuf_xml == base_xml

    # 5. Simultaneous companion at tick 0 must NOT bypass the uniform rhythmic-run guard ([0, 0, 6, 12])
    grid_fast = _make_grid(num_bars=2, ts=TimeSignature(6, 8), bpm=160.0)
    run_with_comp = [
        _qn("rc0", 55, 0.0, 1.0, onset_sec=0.000, offset_sec=0.400, staff=1, voice=1, bpm=160.0),
        _qn("rc1", 60, 0.0, 1.0, onset_sec=0.000, offset_sec=0.400, staff=1, voice=1, bpm=160.0),
        _qn("rc2", 64, 0.25, 1.0, onset_sec=0.0625, offset_sec=0.400, staff=1, voice=1, bpm=160.0),
        _qn("rc3", 67, 0.50, 1.0, onset_sec=0.125, offset_sec=0.400, staff=1, voice=1, bpm=160.0),
    ]
    assert detect_rolled_chords(run_with_comp, beat_grid=grid_fast).groups == ()

    # 6. Simultaneous opening companions under pedal must evaluate symmetrically against next distinct onset (40ms)
    for short_pitch in (60, 64):
        ped_sym = [
            _qn("ps0", 60, 0.0, 1.0, onset_sec=0.000, offset_sec=(0.010 if short_pitch == 60 else 0.600), staff=1, voice=1, under_pedal=True, bpm=100.0),
            _qn("ps1", 64, 0.0, 1.0, onset_sec=0.000, offset_sec=(0.010 if short_pitch == 64 else 0.600), staff=1, voice=1, under_pedal=True, bpm=100.0),
            _qn("ps2", 67, 0.0, 1.0, onset_sec=0.040, offset_sec=0.600, staff=1, voice=1, under_pedal=True, bpm=100.0),
            _qn("ps3", 72, 0.0, 1.0, onset_sec=0.080, offset_sec=0.600, staff=1, voice=1, under_pedal=True, bpm=100.0),
        ]
        assert detect_rolled_chords(ped_sym, beat_grid=grid).groups == ()

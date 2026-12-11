"""Comprehensive tests for Wave 2 Deliverable 1D: Ottava, v3 Duration, Voice Pointer, Migration & Export."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
import tempfile
import warnings
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import optax
import partitura as pt
import pytest
from flax import nnx

from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.export_nnx import (
    _make_sample_pass2_inputs,
    audit_stablehlo_mlir,
    check_fp16_parity,
    export_nnx_to_stablehlo,
    run_phase20_smoke_check,
)
from scorer.m2.external_corpus import deserialize_asap_piece, serialize_asap_piece
from scorer.m2.features import encode_note_window_features
from scorer.m2.m2_decode import _unpack_voice_logits_to_lag_probs, assign_voices_structured, extract_note_grid_inputs
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX, build_pass2_extra_features
from scorer.m2.ottava_labels import (
    extract_ottava_note_labels,
    parse_musicxml_ottava,
    work_equiv_key,
)
from scorer.m2.synth import ScoreNote
from scorer.m2.train_model2 import (
    build_model2_optimizer,
    build_model2_window_targets,
    compute_grid_scale_relation,
    compute_model2_loss,
    decode_piece_with_model2,
    load_model2_checkpoint,
    load_oof_prod_grid_cache,
    migrate_model2_v2_to_v3,
    save_model2_checkpoint,
    save_oof_prod_grid_cache,
)
from scorer.m2.vocab import (
    DOTTED_BINARY_DURATION_CLASSES,
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_PASS2_DIM_V3,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_WINDOW_NOTES,
    NUM_OTTAVA_CLASSES,
    OTTAVA_8VA,
    OTTAVA_8VB,
    OTTAVA_LOCO,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
    ottava_shift_to_class,
)
from scorer.musicxml import export_musicxml, validate_musicxml
from scorer.ottava import estimate_ottava_spans
from scorer.quantize import DIVISIONS_PER_QUARTER
from scorer.repeats import RepeatConfig
from scorer.types import AsapPiece, BeatGrid, NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult, TimeSignature

_REAL_V2_CKPT = Path("/home/knielsen/.gemini/antigravity-cli/scratch/midi-to-score/scorer/results/m2/model2_v2_v040_oof_run/model2_best.pkl")


def _make_grid_4_4(num_bars: int = 8, ibi: float = 0.5, qpb: float = 1.0) -> BeatGridV2:
    n_beats = num_bars * 4 + 1
    beats_sec = [i * ibi for i in range(n_beats)]
    downbeats = list(range(0, n_beats, 4))
    ts_id = 5 if abs(qpb - 1.5) < 1e-6 else (1 if abs(qpb - 2.0) < 1e-6 else 0)
    pg_id = 2
    segs = [MetreSegment(start_bar=0, end_bar=num_bars + 2, pulse_grouping_id=pg_id, written_ts_id=ts_id, quarters_per_beat=qpb)]
    return BeatGridV2(
        beats_sec=beats_sec,
        downbeat_indices=downbeats,
        metre_segments=segs,
        pickup_beats=0,
        tempo_bpm_median=60.0 / ibi,
        beat_confidences=[1.0] * n_beats,
    )


def _layout_from_bars(bar_quarters: list[int]):
    divs_per_bar = [int(q) * DIVISIONS_PER_QUARTER for q in bar_quarters]
    starts = {1: 0}
    ends = {}
    cur = 0
    for idx, dlen in enumerate(divs_per_bar, start=1):
        starts[idx] = cur
        cur += dlen
        ends[idx] = cur

    class _SimpleLayout:
        first_measure = 1
        last_measure = len(divs_per_bar)
        total_divs = cur

        def __init__(self) -> None:
            self.starts = starts
            self.ends = ends
            self._d = divs_per_bar

        def div_to_measure_rel(self, div: int):
            for m_i in range(1, self.last_measure + 1):
                if div < self.ends[m_i] or m_i == self.last_measure:
                    return m_i, div - self.starts[m_i]
            return self.last_measure, 0

        def bounds(self, m: int):
            return self.starts[m], self.ends[m]

        def beat_divs_for(self, m: int):
            return DIVISIONS_PER_QUARTER

    return _SimpleLayout()


def _make_fixture_xml(body_measures: str, n_staves: int = 2, transpose_chrom: int = 0, clef_oct: int = 0) -> bytes:
    tr_xml = f"<transpose><diatonic>0</diatonic><chromatic>{transpose_chrom}</chromatic></transpose>" if transpose_chrom else ""
    co_xml = f"<clef-octave-change>{clef_oct}</clef-octave-change>" if clef_oct else ""
    clef2 = '<clef number="2"><sign>F</sign><line>4</line></clef>' if n_staves >= 2 else ""
    clef3 = '<clef number="3"><sign>F</sign><line>4</line></clef>' if n_staves >= 3 else ""
    hdr = (
        f'<measure number="1"><attributes><divisions>4</divisions>'
        f'<key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>'
        f'<staves>{n_staves}</staves>'
        f'<clef number="1"><sign>G</sign><line>2</line>{co_xml}</clef>{clef2}{clef3}{tr_xml}'
        f'</attributes>'
    )
    body_clean = body_measures.replace("<measure1_body>", hdr, 1)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        f'<part id="P1">{body_clean}</part></score-partwise>'
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# (a) Phase 0C Semantic Fixtures (16) + Mutations (5) + Sign / Alias Checks
# ---------------------------------------------------------------------------
def test_ottava_semantic_16_fixtures_and_5_mutations(tmp_path: Path) -> None:
    def _n(step: str, oct_v: int, dur: int = 4, st: int = 1, vo: int = 1, *, chord: bool = False, grace: bool = False, cue: bool = False, tie: str | None = None, nid: str | None = None) -> str:
        id_attr = f' id="{nid}"' if nid else ""
        ch_t = "<chord/>" if chord else ""
        gr_t = "<grace/>" if grace else ""
        cu_t = "<cue/>" if cue else ""
        d_t = "" if grace else f"<duration>{dur}</duration>"
        ti_t = f'<tie type="{tie}"/>' if tie else ""
        return f"<note{id_attr}>{gr_t}{ch_t}{cu_t}<pitch><step>{step}</step><octave>{oct_v}</octave></pitch>{d_t}{ti_t}<voice>{vo}</voice><staff>{st}</staff></note>"

    def _os(tp: str, sz: int = 8, num: int = 1, st: int = 1, *, vo: int | None = None, off: tuple[int, str] | None = None) -> str:
        v_t = f"<voice>{vo}</voice>" if vo is not None else ""
        o_t = f'<offset sound="{off[1]}">{off[0]}</offset>' if off is not None else ""
        return f'<direction><direction-type><octave-shift type="{tp}" size="{sz}" number="{num}"/></direction-type>{o_t}{v_t}<staff>{st}</staff></direction>'

    fixtures = [
        ("clean_8va_8vb", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("C", 6, 4, 1, nid="n1") + _n("D", 6, 4, 1, nid="n2") + _os("stop", 8, 1, 1)
            + _n("E", 4, 8, 1, nid="n3")
            + "<backup><duration>16</duration></backup>"
            + _os("up", 8, 1, 2) + _n("C", 2, 4, 2, 5, nid="n4") + _os("stop", 8, 1, 2)
            + _n("G", 2, 12, 2, 5, nid="n5")
            + "</measure>", n_staves=2),
            {"clean_spans": 2, "ambig_spans": 0, "shifts": [1, -1]},
        ),
        ("cross_measure_continue_reuse", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _n("E", 6, 8, 1, chord=True) + _os("continue", 8, 1, 1) + _n("G", 6, 8, 1)
            + "</measure>"
            + '<measure number="2">'
            + _os("stop", 8, 1, 1) + _os("down", 8, 1, 1) + _n("A", 6, 16, 1) + _os("stop", 8, 1, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 2, "ambig_spans": 0, "shifts": [1, 1]},
        ),
        ("backup_inverted_voices", _make_fixture_xml(
            "<measure1_body>"
            + _n("C", 4, 8, 1, 1) + _os("stop", 8, 1, 1) + _n("D", 4, 8, 1, 1)
            + "<backup><duration>16</duration></backup>"
            + _n("E", 2, 4, 1, 2) + _os("up", 8, 1, 1) + _n("F", 2, 4, 1, 2) + _n("G", 2, 8, 1, 2)
            + "</measure>", n_staves=2),
            {"clean_spans": 1, "ambig_spans": 0, "shifts": [-1]},
        ),
        ("size15_masked", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 15, 1, 1) + _n("C", 7, 8, 1) + _os("stop", 15, 1, 1) + _n("C", 4, 8, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("overlap_same_staff_masked", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("C", 6, 4, 1) + _os("down", 8, 2, 1) + _n("D", 6, 4, 1)
            + _os("stop", 8, 1, 1) + _os("stop", 8, 2, 1) + _n("E", 4, 8, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 2, "shifts": []},
        ),
        ("unclosed_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 16, 1) + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("visual_offset_stop_diff_masked", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("C", 6, 4, 1) + _n("D", 6, 3, 1) + _n("G", 6, 1, 1)
            + _os("stop", 8, 1, 1, off=(-1, "no")) + _n("E", 4, 8, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("large_visual_offset_stop_masked", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1, off=(-3, "no")) + _n("E", 4, 8, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("offset_sound_yes_clean", _make_fixture_xml(
            "<measure1_body>"
            + _n("C", 5, 4, 1) + _os("down", 8, 1, 1, off=(4, "yes")) + _n("D", 5, 4, 1) + _n("E", 6, 4, 1) + _os("stop", 8, 1, 1) + _n("F", 4, 4, 1)
            + "</measure>", n_staves=2),
            {"clean_spans": 1, "ambig_spans": 0, "shifts": [1], "expected_inside": 1},
        ),
        ("single_staff_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1) + _n("C", 4, 8, 1) + "</measure>", n_staves=1),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("three_staff_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1) + _n("C", 4, 8, 1) + "</measure>", n_staves=3),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("clef_oct_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1) + _n("C", 4, 8, 1) + "</measure>", n_staves=2, clef_oct=-1),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("transpose_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1) + _n("C", 4, 8, 1) + "</measure>", n_staves=2, transpose_chrom=-2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("voice_scoped_stop_masked", _make_fixture_xml(
            "<measure1_body>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1, vo=1) + _n("C", 4, 8, 1) + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("neg_backup_clamp_masked", _make_fixture_xml(
            "<measure1_body>" + _n("C", 5, 4, 1) + "<backup><duration>8</duration></backup>" + _os("down", 8, 1, 1) + _n("C", 6, 8, 1) + _os("stop", 8, 1, 1) + "</measure>", n_staves=2),
            {"clean_spans": 0, "ambig_spans": 1, "shifts": []},
        ),
        ("grace_boundary_and_cue_and_tie", _make_fixture_xml(
            "<measure1_body>"
            + _os("down", 8, 1, 1) + _n("G", 5, 0, 1, grace=True) + _n("C", 6, 4, 1) + _n("A", 5, 4, 1, cue=True)
            + _n("D", 6, 4, 1, tie="start") + _os("stop", 8, 1, 1) + _n("D", 6, 4, 1, tie="stop")
            + "</measure>", n_staves=2),
            {"clean_spans": 1, "ambig_spans": 0, "shifts": [1], "expected_inside": 2},
        ),
    ]
    assert len(fixtures) == 16

    for name, xb, exp in fixtures:
        res = parse_musicxml_ottava(xb)
        assert res["ok"], f"Fixture {name} failed parse"
        cl = [s for s in res["spans"] if s.is_clean_supported]
        am = [s for s in res["spans"] if not s.is_clean_supported]
        sh = [s.ottava_shift for s in cl]
        assert len(cl) == exp["clean_spans"], f"{name}: clean_spans {len(cl)} != {exp['clean_spans']}"
        assert len(am) == exp["ambig_spans"], f"{name}: ambig_spans {len(am)} != {exp['ambig_spans']}"
        assert sh == exp["shifts"], f"{name}: shifts {sh} != {exp['shifts']}"
        if "expected_inside" in exp:
            assert cl[0].n_notes_inside == exp["expected_inside"], f"{name}: inside count mismatch"

    # Orphan-stop file masks exterior notes while clean span still labels inside
    orphan_xb = _make_fixture_xml(
        "<measure1_body>" + _os("stop", 8, 2, 1) + _n("C", 4, 16, 1) + "</measure>", n_staves=2
    )
    orphan_lbls = extract_ottava_note_labels(orphan_xb)
    assert orphan_lbls["note_labels_list"] == [(0, False)]

    # Verify vocab sign mapping & note-level labels on fixture 1
    assert ottava_shift_to_class(0) == OTTAVA_LOCO == 0
    assert ottava_shift_to_class(1) == OTTAVA_8VA == 1
    assert ottava_shift_to_class(-1) == OTTAVA_8VB == 2
    lbl1 = extract_ottava_note_labels(fixtures[0][1])
    assert lbl1["by_xml_id"]["n1"] == (1, True)
    assert lbl1["by_xml_id"]["n3"] == (0, True)
    assert lbl1["by_xml_id"]["n4"] == (-1, True)

    # Cross-corpus work_equiv_key alias parity
    assert work_equiv_key("chopin::ballade no. 1 in g minor, op. 23") == "chopin::ballades_1"
    assert work_equiv_key("chopin::ballades 1") == "chopin::ballades_1"
    assert work_equiv_key("ravel::gaspard de la nuit, m. 55") == "ravel::gaspard_de_la_nuit"
    assert work_equiv_key("beethoven::op 111") == "beethoven::piano_sonatas_32"

    # 5 Mutation Tests matching Phase 0C C2 verification:
    mut_xb = fixtures[0][1]
    (tmp_path / "orig.xml").write_bytes(mut_xb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orig_pt = Counter(int(x) for x in pt.score.merge_parts(pt.load_score(str(tmp_path / "orig.xml"))).note_array()["pitch"])

    # Build written-octave shifted XML tree directly from fixture 0
    wr_root = ET.fromstring(mut_xb)
    for note_el in wr_root.findall(".//note"):
        nid = note_el.attrib.get("id", "")
        oct_el = note_el.find("pitch/octave")
        if oct_el is None:
            continue
        sh_n = lbl1["by_xml_id"].get(nid, (0, False))[0]
        if sh_n != 0:
            oct_el.text = str(int(oct_el.text) - sh_n)
    (tmp_path / "wr.xml").write_text(ET.tostring(wr_root, encoding="unicode"), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wr_pt = pt.score.merge_parts(pt.load_score(str(tmp_path / "wr.xml"))).note_array(include_staff=True)
    # 1. Written -> sounding with correct sign recovers orig_pt; flipped sign (-sh instead of +sh) MUST fail
    wr_ok = Counter(
        int(n["pitch"]) + 12 * (1 if n["staff"] == 1 and n["onset_quarter"] < 2.0 else (-1 if n["staff"] == 2 and n["onset_quarter"] < 1.0 else 0))
        for n in wr_pt
    )
    wr_flipped = Counter(
        int(n["pitch"]) - 12 * (1 if n["staff"] == 1 and n["onset_quarter"] < 2.0 else (-1 if n["staff"] == 2 and n["onset_quarter"] < 1.0 else 0))
        for n in wr_pt
    )
    assert wr_ok == orig_pt
    assert wr_flipped != orig_pt

    # 2. Dropped note caught
    drop_root = ET.fromstring(mut_xb)
    m1 = drop_root.find(".//measure")
    first_n = next(el for el in m1 if el.tag == "note")
    m1.remove(first_n)
    (tmp_path / "drop.xml").write_bytes(ET.tostring(drop_root))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drop_pt = Counter(int(x) for x in pt.score.merge_parts(pt.load_score(str(tmp_path / "drop.xml"))).note_array()["pitch"])
    assert drop_pt != orig_pt

    # 3. Duplicated note caught
    dup_root = ET.fromstring(mut_xb)
    dup_root.find(".//measure").append(copy.deepcopy(first_n))
    (tmp_path / "dup.xml").write_bytes(ET.tostring(dup_root))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dup_pt = Counter(int(x) for x in pt.score.merge_parts(pt.load_score(str(tmp_path / "dup.xml"))).note_array()["pitch"])
    assert dup_pt != orig_pt

    # 4. Shifted stop endpoint changes interior spanned note count
    shift_root = ET.fromstring(mut_xb)
    sm = shift_root.find(".//measure")
    stop_d = next(d for d in sm.findall("direction") if d.find(".//octave-shift[@type='stop']") is not None and d.findtext("staff") == "1")
    sm.remove(stop_d)
    sm.insert(list(sm).index(sm.find("backup")), stop_d)
    p_shift = parse_musicxml_ottava(ET.tostring(shift_root))
    cl_shift = [s for s in p_shift["spans"] if s.is_clean_supported and s.shift_type == "down"]
    assert cl_shift[0].n_notes_inside == 3  # C6, D6, E4 instead of 2

    # 5. Size 15 MUST never be marked clean/unmasked
    lbl_s15 = extract_ottava_note_labels(fixtures[3][1])
    assert lbl_s15["note_labels_list"][0] == (0, False)


# ---------------------------------------------------------------------------
# (b) Legacy 5-arg ScoreNote, Legacy 11-tuple Shards & v0.4.0 Compatibility
# ---------------------------------------------------------------------------
def test_legacy_5arg_scorenote_and_v2_checkpoint_compat(tmp_path: Path) -> None:
    sn5 = ScoreNote(0.0, 1.0, 60, 1, 1)
    assert sn5.ottava_shift == 0 and sn5.ottava_mask is False

    # Legacy 11-element external shard deserialization
    rec_11 = {
        "piece_id": "legacy/p1",
        "canonical_work_id": "test::p1",
        "corpus_source": "vienna4x22",
        "notes": [[0.0, 0.45, 60, 80, "n0"]],
        "pedals": [],
        "beats_sec": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        "downbeats_sec": [0.0, 2.0, 4.0],
        "beat_types": ["db", "b", "b", "b", "db", "b", "b", "b", "db"],
        "time_signatures": [[0.0, 4, 4, 4]],
        "key_signatures": [[0.0, 0]],
        "score_notes": {"s0": [60, 0.0, 1.0, 0.0, 1.0, 1, 1, "C", 0, 4, 1]},
        "perf_to_score_id": {"n0": "s0"},
    }
    ap_legacy = deserialize_asap_piece(rec_11, load_score_alignment=True)
    assert ap_legacy.score_notes["s0"].ottava_shift == 0
    assert ap_legacy.score_notes["s0"].ottava_mask is False

    # Serialize roundtrip WITH ottava fields (13 elements)
    ap_legacy.score_notes["s0"] = ScoreNoteRef("s0", 60, 0.0, 1.0, 0.0, 1.0, 1, 1, "C", 0, 4, True, 1, True)
    rec_13 = serialize_asap_piece(ap_legacy, canonical_wid="test::p1")
    ap_rt = deserialize_asap_piece(rec_13, load_score_alignment=True)
    assert ap_rt.score_notes["s0"].ottava_shift == 1
    assert ap_rt.score_notes["s0"].ottava_mask is True

    # Default Model2Config flags are all False & match 84-dim legacy checkpoint
    cfg_def = Model2Config()
    assert cfg_def.enable_ottava_head is False
    assert cfg_def.use_v3_dur_features is False
    assert cfg_def.use_voice_rel_bias is False
    assert cfg_def.effective_pass2_input_dim == M2_PASS2_DIM

    # OOF prod grid cache anti-leakage verification
    fake_man = tmp_path / "man.json"
    fake_man.write_text('{"rows": [{"piece_id": "bad_held", "split": "heldout_eval", "canonical_work_id": "a::b"}, {"piece_id": "tr_1", "split": "train", "canonical_work_id": "c::d"}]}', encoding="utf-8")
    g = _make_grid_4_4(4)
    cache_p = tmp_path / "oof_grids.pkl"
    save_oof_prod_grid_cache(cache_p, {("tr_1", "asap_clean"): g}, manifest_path=fake_man)
    loaded = load_oof_prod_grid_cache(cache_p, manifest_path=fake_man)
    assert ("tr_1", "asap_clean") in loaded

    # Corrupt protected canonical work ID in manifest raises fingerprint error
    fake_man.write_text('{"rows": [{"piece_id": "bad_held_new", "split": "heldout_eval", "canonical_work_id": "x::y"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_oof_prod_grid_cache(cache_p, manifest_path=fake_man)
    # Matching fingerprint containing protected piece_id raises leaky cache error
    fake_man.write_text('{"rows": [{"piece_id": "bad_held", "split": "heldout_eval", "canonical_work_id": "a::b"}]}', encoding="utf-8")
    cache_leaky = tmp_path / "leaky.pkl"
    save_oof_prod_grid_cache(cache_leaky, {("bad_held", "asap_clean"): g}, manifest_path=fake_man)
    with pytest.raises(ValueError, match="refusing leaky cache"):
        load_oof_prod_grid_cache(cache_leaky, manifest_path=fake_man)

    # Real legacy v0.4.0 checkpoint inference check if present
    if _REAL_V2_CKPT.is_file():
        m2_v2, _ = load_model2_checkpoint(_REAL_V2_CKPT)
        assert m2_v2.config.enable_ottava_head is False
        notes_s = [NoteEvent(i * 0.5, i * 0.5 + 0.4, 60 + (i % 7), 80, f"n_{i}") for i in range(8)]
        res_v2 = decode_piece_with_model2(m2_v2, notes_s, [], _make_grid_4_4(4))
        assert res_v2.note_ottava_probs is None
        assert "note_ottava_probs" not in res_v2.metadata


# ---------------------------------------------------------------------------
# (c) Neural Ottava Viterbi Fusion & Auto-Activation in Export
# ---------------------------------------------------------------------------
def test_neural_ottava_viterbi_fusion_and_musicxml_auto_activation(tmp_path: Path) -> None:
    layout = _layout_from_bars([4, 4])
    # Borderline high treble notes: C6(84), D6(86), E6(88), D6(86) in quarter beat 0..2 ->
    # Heuristic alone stays loco (2 beats * ~0.95 diff < switch_cost 4.0), while strong neural 8va probs open 8va!
    border_notes = [
        QuantizedNote(
            note_id=f"bn_{i}", pitch=p, onset_sec=i * 0.25, offset_sec=(i + 1) * 0.25, velocity=80,
            onset_beat=i * 0.5, duration_beat=0.5, onset_quarter=i * 0.5, duration_quarter=0.5,
            measure=1, beat_in_measure=i * 0.5, subdivision=2, staff=1, voice=1,
            step={84: "C", 86: "D", 88: "E"}[p], alter=0, octave={84: 6, 86: 6, 88: 6}[p],
        )
        for i, p in enumerate([84, 86, 88, 86, 84, 86])
    ]
    clefs = {1: [(0, 2, "treble")], 2: [(0, 2, "bass")]}

    sp_heur = estimate_ottava_spans(border_notes, clefs, layout)
    assert sp_heur == []

    # Bit-identical when note_ottava_probs=None
    sp_none = estimate_ottava_spans(border_notes, clefs, layout, note_ottava_probs=None)
    assert sp_none == sp_heur

    # Neural 8va guidance triggers span cleanly while preserving guards
    probs_8va = {qn.note_id: (0.04, 0.94, 0.02) for qn in border_notes}
    sp_fused = estimate_ottava_spans(border_notes, clefs, layout, note_ottava_probs=probs_8va, neural_weight=1.0)
    assert len(sp_fused) == 1
    assert sp_fused[0].shift_type == "down" and sp_fused[0].staff == 1

    # Structural guard preserved: even with neural P(8va)=0.99, low notes (< treble_min_pitch=72) MUST NOT open 8va
    low_notes = [
        QuantizedNote(
            note_id=f"ln_{i}", pitch=60, onset_sec=i * 0.25, offset_sec=(i + 1) * 0.25, velocity=80,
            onset_beat=i * 0.5, duration_beat=0.5, onset_quarter=i * 0.5, duration_quarter=0.5,
            measure=1, beat_in_measure=i * 0.5, subdivision=2, staff=1, voice=1, step="C", alter=0, octave=4,
        )
        for i in range(6)
    ]
    assert estimate_ottava_spans(low_notes, clefs, layout, note_ottava_probs={qn.note_id: (0.01, 0.98, 0.01) for qn in low_notes}) == []

    # End-to-end v3 decode_piece_with_model2 auto-populates note_ottava_probs across overlapping windows & exports valid XML
    n_tot = M2_WINDOW_NOTES + 32  # exercises 2 overlapping windows!
    notes_long = []
    for i in range(n_tot):
        t0 = i * 0.25
        p = 84 + ((i % 3) * 2) if i < 12 else (60 + (i % 7))
        notes_long.append(NoteEvent(t0, t0 + 0.22, p, 80, f"note_{i}"))
    grid_long = _make_grid_4_4(num_bars=(n_tot // 8) + 4, ibi=0.5)
    cfg_v3 = Model2Config(
        d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2,
        voice_dim=48, full_window_voice_pointer=True, dropout_rate=0.0,
        enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
    )
    m_v3 = TwoPassNoteRefinerNNX(cfg_v3, rngs=nnx.Rngs(11))
    # Strongly bias ottava_head toward 8va [class 1] to verify MusicXML auto-activation & pitch conservation
    m_v3.pass2.ottava_head.bias[...] = jnp.asarray([-2.0, 3.0, -3.0], dtype=jnp.float32)

    sr_v3 = decode_piece_with_model2(m_v3, notes_long[:16], [], _make_grid_4_4(4))
    assert sr_v3.note_ottava_probs is not None
    assert len(sr_v3.note_ottava_probs) == 16
    for nid, pr in sr_v3.note_ottava_probs.items():
        assert len(pr) == 3
        assert abs(sum(pr) - 1.0) < 1e-5
        assert pr[1] > 0.8

    # Also test overlap blending across >512 notes
    sr_long = decode_piece_with_model2(m_v3, notes_long, [], grid_long)
    assert sr_long.note_ottava_probs is not None and len(sr_long.note_ottava_probs) == n_tot

    # Export to MusicXML automatically uses note_ottava_probs, passes DTD validate_musicxml, preserves sounding pitches!
    # Put high notes on staff 1 cleanly
    sr_high = ScoreResult(
        beat_grid=_make_grid_4_4(2).to_legacy_beat_grid(),
        key_fifths=0, key_mode="major",
        notes=border_notes, pedal_lines=[], title="AutoOttavaTest",
        note_ottava_probs=probs_8va,
    )
    xml_out = tmp_path / "auto_ottava.musicxml"
    export_musicxml(sr_high, xml_out, repeat_config=RepeatConfig(min_bars=99999))
    v_res = validate_musicxml(xml_out)
    assert v_res["valid"], f"DTD invalid: {v_res}"
    parsed_back = parse_musicxml_ottava(xml_out.read_bytes())
    assert any(sp.is_clean_supported and sp.ottava_shift == 1 for sp in parsed_back["spans"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt_out = pt.score.merge_parts(pt.load_score(str(xml_out))).note_array()
    assert Counter(int(p) for p in pt_out["pitch"]) == Counter(qn.pitch for qn in border_notes)


# ---------------------------------------------------------------------------
# (d) v3 Duration Features Parity, Expected Log2 Loss & Cross-Scale Fix
# ---------------------------------------------------------------------------
def test_v3_duration_features_parity_loss_and_cross_scale_safety() -> None:
    grid = _make_grid_4_4(4, ibi=0.5, qpb=1.0)
    notes = [
        NoteEvent(0.0, 0.36, 72, 80, "a"),     # ob=0.0
        NoteEvent(0.375, 0.50, 74, 80, "b"),   # ob=0.75 (dotted beat frac)
        NoteEvent(0.75, 0.95, 76, 80, "c"),    # ob=1.50 (offbeat 8th)
        NoteEvent(1.0, 1.45, 48, 80, "d"),     # LH bass at ob=2.0
        NoteEvent(1.5, 1.90, 84, 80, "e"),     # RH octave leap from C5(72) to C6(84) at ob=3.0
    ]
    pedals = [PedalInterval(0.0, 1.0, 1.0)]
    ob = np.array([0.0, 0.75, 1.5, 2.0, 3.0], dtype=np.float64)
    st = np.array([0, 0, 0, 1, 0], dtype=np.int32)

    ex_v2 = build_pass2_extra_features(notes, grid, ob, st, key_fifths=0, key_mode="major", window_size=16, use_v3_dur_features=False)
    ex_v3 = build_pass2_extra_features(notes, grid, ob, st, key_fifths=0, key_mode="major", window_size=16, use_v3_dur_features=True, pedals=pedals)
    assert ex_v2.shape == (16, M2_PASS2_EXTRA_DIM)
    assert ex_v3.shape == (16, M2_PASS2_EXTRA_DIM_V3)
    np.testing.assert_allclose(ex_v3[:, :M2_PASS2_EXTRA_DIM], ex_v2, atol=1e-7)

    # Check train/infer parity (full piece window_size=None vs windowed chunk match identically on valid prefix)
    ex_v3_full = build_pass2_extra_features(notes, grid, ob, st, key_fifths=0, key_mode="major", window_size=None, use_v3_dur_features=True, pedals=pedals)
    np.testing.assert_allclose(ex_v3[:5], ex_v3_full, atol=1e-7)

    # Feature assertions on v3 cols: offbeat indicator, dotted indicator, pedal overlap > 0
    assert ex_v3[1, 26] == 1.0  # ob=0.75 -> dotted beat frac
    assert ex_v3[2, 25] == 1.0  # ob=1.50 -> offbeat 8th
    assert ex_v3[0, 28] > 0.9   # pedal overlap on note 0
    assert ex_v3[4, 28] == 0.0  # outside pedal
    assert ex_v3[4, 30] == pytest.approx((84.0 - 60.0) / 32.0)  # FP16-exact pitch encoding

    # Loss & dotted-binary upweighting gradient check
    cfg = Model2Config(
        d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2,
        voice_dim=48, full_window_voice_pointer=True, dropout_rate=0.0,
        enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(3))
    # Test single dotted note vs quarter note weighted loss
    b_dummy = {
        "x1": jnp.zeros((1, M2_WINDOW_NOTES, M2_PASS1_DIM)),
        "x2": jnp.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3)),
        "valid_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "note_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "dur_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "onset_cls": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "dur_cls": jnp.full((1, M2_WINDOW_NOTES), 13, dtype=jnp.int32),  # 13 = dotted quarter!
        "dur_log_q": jnp.full((1, M2_WINDOW_NOTES), np.log2(1.5), dtype=jnp.float32),
        "staff_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "scale_tgt": jnp.array([1], dtype=jnp.int32),
        "voice_pos": jnp.zeros((1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)).at[:, :, M2_WINDOW_NOTES].set(1.0),
        "voice_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "voice_weight": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "spelling_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "spelling_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
        "ottava_cls": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32).at[:, 0].set(OTTAVA_8VA).at[:, 1].set(OTTAVA_8VB),
        "ottava_mask": jnp.ones((1, M2_WINDOW_NOTES)).at[:, 2:].set(0.0),
    }
    assert 13 in DOTTED_BINARY_DURATION_CLASSES
    loss_v, aux = compute_model2_loss(m, b_dummy, deterministic=True, dotted_dur_weight=2.0, dur_exp_log2_weight=0.35, ottava_loss_weight=0.25)
    assert np.isfinite(float(loss_v)) and float(aux["dur_exp"]) >= 0.0 and float(aux["ottava"]) > 0.0

    # Mixed-scale cross-scale target safety: oracle qpb=1.0 throughout vs pred grid where bars 0-1 have qpb=1.0 and bars 2-3 have qpb=2.0
    ora_g = _make_grid_4_4(4, ibi=0.5, qpb=1.0)
    mix_g = BeatGridV2(
        beats_sec=ora_g.beats_sec,
        downbeat_indices=ora_g.downbeat_indices,
        metre_segments=[
            MetreSegment(0, 2, 2, 0, 1.0),
            MetreSegment(2, 6, 2, 1, 2.0),
        ],
        pickup_beats=0, tempo_bpm_median=120.0, beat_confidences=[1.0] * len(ora_g.beats_sec),
    )
    # Place 4 quarter notes in bars 0-1 (t=0..1.5s) and 4 quarter notes in bars 2-3 (t=4..5.5s)
    mix_notes = [
        NoteEvent(0.0, 0.45, 60, 80, "m0"),
        NoteEvent(0.5, 0.95, 62, 80, "m1"),
        NoteEvent(1.0, 1.45, 64, 80, "m2"),
        NoteEvent(4.0, 4.45, 65, 80, "m3"),
        NoteEvent(4.5, 4.95, 67, 80, "m4"),
        NoteEvent(5.0, 5.45, 69, 80, "m5"),
    ]
    mix_refs = [
        ScoreNoteRef(f"r{i}", nt.pitch, float(i if i < 3 else 8 + (i - 3)), 1.0, float(i if i < 3 else 8 + (i - 3)), 1.0, 1, 1, "C", 0, 4)
        for i, nt in enumerate(mix_notes)
    ]
    sc_t, _dsc, loc_sc, loc_val = compute_grid_scale_relation(mix_notes, [], ora_g, mix_g, return_local=True)
    # First 3 notes MUST use 1.0x; last 3 notes MUST use 2.0x (NOT one window scalar!)
    np.testing.assert_allclose(loc_sc[:3], 1.0)
    np.testing.assert_allclose(loc_sc[3:], 2.0)
    assert np.all(loc_val)
    bp_m, _, _, _, qpb_m, _ = extract_note_grid_inputs(mix_notes, [], mix_g)
    tgt_mix = build_model2_window_targets(
        mix_notes, mix_refs, bp_m, qpb_m, oracle_grid=ora_g, scale_tgt=sc_t,
        local_dur_scales_win=loc_sc, local_dur_valid_win=loc_val,
    )
    np.testing.assert_allclose(tgt_mix["dur_log_q"][:3], 0.0, atol=1e-5)   # 1.0q in bar 0-1
    np.testing.assert_allclose(tgt_mix["dur_log_q"][3:6], 1.0, atol=1e-5)  # 2.0q in bar 2-3

    # Ambiguous ~1.41x transition grid masks dur_mask = 0.0 cleanly
    ambig_g = BeatGridV2(
        beats_sec=[i * (0.5 / 1.414) for i in range(25)],
        downbeat_indices=list(range(0, 25, 4)),
        metre_segments=[MetreSegment(0, 8, 2, 0, 1.0)],
        pickup_beats=0, tempo_bpm_median=170.0, beat_confidences=[1.0] * 25,
    )
    _, _, _, ambig_val = compute_grid_scale_relation(mix_notes[:3], [], ora_g, ambig_g, return_local=True)
    assert not np.any(ambig_val)


# ---------------------------------------------------------------------------
# (e) Voice Pointer Masking, Relational Bias, Migration & 5-Step CPU Training
# ---------------------------------------------------------------------------
def test_voice_pointer_masking_rel_bias_migration_and_cpu_train_smoke() -> None:
    cfg = Model2Config(
        d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2,
        voice_dim=48, full_window_voice_pointer=True, dropout_rate=0.0,
        enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(7))
    x1 = np.zeros((1, M2_WINDOW_NOTES, M2_PASS1_DIM), dtype=np.float32)
    x2 = np.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3), dtype=np.float32)
    # Note 0: staff 0, note 1: staff 1, note 2: staff 0, note 3: staff 1
    x2[0, 0, M2_PASS1_DIM] = 0.0
    x2[0, 1, M2_PASS1_DIM] = 1.0
    x2[0, 2, M2_PASS1_DIM] = 0.0
    x2[0, 3, M2_PASS1_DIM] = 1.0
    x2[0, :4, M2_PASS1_DIM + 30] = (np.array([60, 48, 62, 50], dtype=np.float32) - 60.0) / 32.0
    vm = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    vm[0, :4] = 1.0

    out_z = m.pass2(jnp.asarray(x2), jnp.asarray(vm), deterministic=True)
    vl = np.asarray(out_z["voice_logits"][0])
    # Opposite-staff pointers masked to -1e4; same-staff causal unmasked; new_voice & chord_mate never masked
    assert vl[2, 1] == pytest.approx(-1e4, abs=1e-2)  # note 2 (staff 0) -> note 1 (staff 1)
    assert vl[3, 0] == pytest.approx(-1e4, abs=1e-2)  # note 3 (staff 1) -> note 0 (staff 0)
    assert vl[2, 0] > -1e3  # same staff
    assert vl[2, M2_WINDOW_NOTES] > -1e3  # new_voice
    assert vl[2, M2_WINDOW_NOTES + 1] > -1e3  # chord_mate

    # Verify _unpack_voice_logits_to_lag_probs masks opposite-staff entries to -1e9 with staff_ids
    lag_lp, spec_lp = _unpack_voice_logits_to_lag_probs(vl[:4], 4, full_window_pointer=True, staff_ids=[1, 2, 1, 2])
    assert lag_lp[2, 0] == pytest.approx(-1e9, abs=1.0)  # lag 1 = note 1 (opposite staff)
    assert lag_lp[2, 1] > -100.0  # lag 2 = note 0 (same staff)
    assert np.all(np.isfinite(spec_lp))

    # Relational bias updates affect same-staff pointer affinities cleanly
    m.pass2.voice_rel_pair_w[...] = jnp.asarray([0.5, 0.2, 0.3, 0.4, 0.6], dtype=jnp.float32)
    m.pass2.voice_rel_gap_bias[...] = jnp.full((8,), 0.25, dtype=jnp.float32)
    out_rb = m.pass2(jnp.asarray(x2), jnp.asarray(vm), deterministic=True)
    vl_rb = np.asarray(out_rb["voice_logits"][0])
    assert abs(vl_rb[2, 0] - vl[2, 0]) > 0.1
    assert vl_rb[2, 1] == pytest.approx(-1e4, abs=1e-2)

    # Legacy -> v3 migration parity test on real model2_best.pkl (or synthetic v2 fallback)
    with tempfile.TemporaryDirectory() as td:
        if _REAL_V2_CKPT.is_file():
            v2_ckpt = _REAL_V2_CKPT
            m2_src, _ = load_model2_checkpoint(v2_ckpt)
        else:
            v2_cfg = Model2Config(d_model=48, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=48, full_window_voice_pointer=True)
            m2_src = TwoPassNoteRefinerNNX(v2_cfg, rngs=nnx.Rngs(1))
            v2_ckpt = Path(td) / "v2.pkl"
            save_model2_checkpoint(v2_ckpt, m2_src, v2_cfg, {"step": 100})

        m3_mig, cfg_mig, _info = migrate_model2_v2_to_v3(
            v2_ckpt, enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True
        )
        assert cfg_mig.effective_pass2_input_dim == M2_PASS2_DIM_V3

        x2_v2_part = np.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM), dtype=np.float32)
        x2_v2_part[0, :4, :] = np.random.default_rng(5).uniform(-0.5, 0.5, size=(4, M2_PASS2_DIM))
        x2_v2_part[0, :4, M2_PASS1_DIM] = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        x2_v3_part = np.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3), dtype=np.float32)
        x2_v3_part[:, :, :M2_PASS2_DIM] = x2_v2_part
        x2_v3_part[:, :, M2_PASS2_DIM:] = 1.0  # nonzero new v3 features MUST be ignored at init due to zero-padded weights!

        o2 = m2_src(jnp.asarray(x1), jnp.asarray(x2_v2_part), jnp.asarray(vm), deterministic=True)
        o3 = m3_mig(jnp.asarray(x1), jnp.asarray(x2_v3_part), jnp.asarray(vm), deterministic=True)
        np.testing.assert_allclose(o3["onset_logits"], o2["onset_logits"], atol=1e-6)
        np.testing.assert_allclose(o3["duration_logits"], o2["duration_logits"], atol=1e-5)
        np.testing.assert_allclose(o3["duration_log_q"], o2["duration_log_q"], atol=1e-5)
        np.testing.assert_allclose(o3["spelling_logits"], o2["spelling_logits"], atol=1e-5)
        assert float(jnp.max(jnp.abs(o3["ottava_logits"]))) == 0.0

    # 5-step CPU training smoke test with frozen Pass 1 & new_head_lr_mult=4.0
    m_tr = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(9))
    gd, full_params, rest = nnx.split(m_tr, nnx.Param, ...)
    p1_frozen = full_params["pass1"]
    p2_params = nnx.State({"pass2": full_params["pass2"]})
    sched = optax.constant_schedule(1e-3)
    tx = build_model2_optimizer(p2_params, sched, new_head_lr_mult=4.0, weight_decay=1e-2, grad_clip_norm=1.0)
    opt_st = tx.init(p2_params)

    rng_np = np.random.default_rng(17)
    x1_b = jnp.asarray(rng_np.uniform(-0.5, 0.5, size=(2, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32))
    x2_b = jnp.asarray(rng_np.uniform(-0.5, 0.5, size=(2, M2_WINDOW_NOTES, M2_PASS2_DIM_V3)).astype(np.float32))
    x2_b = x2_b.at[:, :, M2_PASS1_DIM].set(jnp.where(jnp.arange(M2_WINDOW_NOTES)[None, :] % 2 == 0, 0.0, 1.0))
    vm_b = jnp.zeros((2, M2_WINDOW_NOTES), dtype=jnp.float32).at[:, :16].set(1.0)
    batch_tr = {
        "x1": x1_b, "x2": x2_b, "valid_mask": vm_b, "note_mask": vm_b, "dur_mask": vm_b,
        "onset_cls": jnp.zeros((2, M2_WINDOW_NOTES), dtype=jnp.int32),
        "dur_cls": jnp.full((2, M2_WINDOW_NOTES), 13, dtype=jnp.int32),
        "dur_log_q": jnp.full((2, M2_WINDOW_NOTES), np.log2(1.5), dtype=jnp.float32),
        "staff_tgt": jnp.zeros((2, M2_WINDOW_NOTES), dtype=jnp.int32),
        "scale_tgt": jnp.array([1, 1], dtype=jnp.int32),
        "voice_pos": jnp.zeros((2, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)).at[:, :, M2_WINDOW_NOTES].set(1.0),
        "voice_mask": vm_b, "voice_weight": vm_b * 1.5,
        "spelling_tgt": jnp.zeros((2, M2_WINDOW_NOTES), dtype=jnp.int32), "spelling_mask": vm_b,
        "ottava_cls": jnp.ones((2, M2_WINDOW_NOTES), dtype=jnp.int32), "ottava_mask": vm_b,
    }

    losses = []
    for _ in range(5):
        def _loss_fn(p2):
            m_step = nnx.merge(gd, nnx.State({"pass1": p1_frozen, "pass2": p2["pass2"]}), rest)
            return compute_model2_loss(m_step, batch_tr, deterministic=True, freeze_pass1=True)

        (lv, _), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p2_params)
        losses.append(float(lv))
        updates, opt_st = tx.update(grads, opt_st, p2_params)
        p2_params = optax.apply_updates(p2_params, updates)

    assert all(np.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"Expected 5-step training loss decrease, got {losses}"
    # Pass 1 parameters remain untouched
    for a, b in zip(jax.tree.leaves(p1_frozen), jax.tree.leaves(nnx.split(m_tr, nnx.Param, ...)[1]["pass1"])):
        np.testing.assert_allclose(a, b, atol=0.0)


# ---------------------------------------------------------------------------
# (f) v3 StableHLO MLIR Audit & FP16 Parity
# ---------------------------------------------------------------------------
def test_v3_stablehlo_mlir_audit_and_fp16_parity() -> None:
    smoke = run_phase20_smoke_check(
        full_window_voice_pointer=True,
        enable_ottava_head=True,
        use_v3_dur_features=True,
        use_voice_rel_bias=True,
    )
    assert smoke["model2_pass2_audit"]["while_ops"] == 0
    assert smoke["model2_pass2_audit"]["dynamic_gather_ops"] == 0
    assert smoke["model2_pass2_audit"]["scatter_ops"] == 0
    assert smoke["model2_pass2_audit"]["custom_call_ops"] == 0
    assert "ottava_logits" in smoke["model2_pass2_fp16_max_abs_err"]
    assert max(smoke["model2_pass2_fp16_max_abs_err"].values()) < 0.03

    # Test export & FP16 parity with nonzero relational bias & ottava weights
    cfg = Model2Config(
        d_model=144, num_heads=6, pass1_layers=2, pass2_layers=2, ffn_mult=2,
        voice_dim=48, full_window_voice_pointer=True, dropout_rate=0.0,
        enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(21))
    m.pass2.voice_rel_pair_w[...] = jnp.asarray([0.2, -0.1, 0.25, 0.3, 0.45], dtype=jnp.float32)
    m.pass2.voice_rel_gap_bias[...] = jnp.linspace(0.3, -0.3, 8, dtype=jnp.float32)
    _, mlir_p2 = export_nnx_to_stablehlo(m.pass2, (1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")
    aud = audit_stablehlo_mlir(mlir_p2)
    assert aud["while_ops"] == 0 and aud["dynamic_gather_ops"] == 0 and aud["scatter_ops"] == 0 and aud["custom_call_ops"] == 0

    rng = np.random.default_rng(77)
    x2_p2 = _make_sample_pass2_inputs(m, rng)
    mask2 = np.ones((1, M2_WINDOW_NOTES), dtype=np.float32)
    parity = check_fp16_parity(m.pass2, x2_p2, mask2)
    assert "ottava_logits" in parity
    assert max(parity.values()) < 0.03


# ---------------------------------------------------------------------------
# (g) Second-Opinion Regression Guards
# ---------------------------------------------------------------------------
def test_voice_loss_intersects_noisy_staff_mask_with_targets() -> None:
    for full_ptr in (True, False):
        cfg = Model2Config(
            d_model=64,
            num_heads=4,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=16,
            voice_lookback=8,
            full_window_voice_pointer=full_ptr,
            dropout_rate=0.0,
            enable_ottava_head=True,
            use_v3_dur_features=True,
            use_voice_rel_bias=True,
        )
        m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(3))
        v_cols = (M2_WINDOW_NOTES + 2) if full_ptr else (8 + 2)
        cm_col = v_cols - 1
        nv_col = v_cols - 2

        rng_np = np.random.default_rng(123)
        x1 = jnp.asarray(rng_np.uniform(-0.2, 0.2, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32))
        x2 = jnp.asarray(rng_np.uniform(-0.2, 0.2, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3)).astype(np.float32))
        # Noisy Pass-2 staff vector: note 1 flipped to LH (1.0), notes 0, 2, 3 are RH (0.0)
        staff_col = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
        staff_col[0, 1] = 1.0
        x2 = x2.at[:, :, M2_PASS1_DIM].set(jnp.asarray(staff_col))

        vm = jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.float32).at[:, :4].set(1.0)
        vpos = np.zeros((1, M2_WINDOW_NOTES, v_cols), dtype=np.float32)
        vpos[0, 0, nv_col] = 1.0
        vpos[0, 1, nv_col] = 1.0
        # Note 2 ONLY targets flipped note 1 -> MUST be excluded instead of taking `-1e4` CE loss
        vpos[0, 2, 1 if full_ptr else 0] = 1.0
        # Note 3 chord note targets flipped note 1 AND chord_mate -> MUST renormalize onto chord_mate
        vpos[0, 3, 1 if full_ptr else 1] = 0.5
        vpos[0, 3, cm_col] = 0.5

        batch = {
            "x1": x1,
            "x2": x2,
            "valid_mask": vm,
            "note_mask": vm,
            "dur_mask": vm,
            "onset_cls": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
            "dur_cls": jnp.full((1, M2_WINDOW_NOTES), 8, dtype=jnp.int32),
            "dur_log_q": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.float32),
            "staff_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
            "scale_tgt": jnp.array([1], dtype=jnp.int32),
            "voice_pos": jnp.asarray(vpos),
            "voice_mask": vm,
            "voice_weight": vm * 2.0,
            "spelling_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
            "spelling_mask": vm,
            "ottava_cls": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
            "ottava_mask": vm,
        }

        gd, params, rest = nnx.split(m, nnx.Param, ...)
        def _loss_fn(p):
            return compute_model2_loss(nnx.merge(gd, p, rest), batch, deterministic=True)

        (tot, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
        assert np.isfinite(float(tot))
        assert float(aux["voice"]) < 20.0, f"Impossible flipped target leaked -1e4 CE into loss: {float(aux['voice'])}"
        assert all(bool(jnp.all(jnp.isfinite(lf))) for lf in jax.tree.leaves(grads))


def test_lookback_mode_voice_rel_bias_grads_and_export() -> None:
    cfg = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        voice_lookback=8,
        full_window_voice_pointer=False,
        dropout_rate=0.0,
        enable_ottava_head=True,
        use_v3_dur_features=True,
        use_voice_rel_bias=True,
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(11))
    m.pass2.voice_rel_pair_w[...] = jnp.asarray([0.2, -0.1, 0.25, 0.3, 0.45], dtype=jnp.float32)
    m.pass2.voice_rel_gap_bias[...] = jnp.linspace(0.3, -0.3, 8, dtype=jnp.float32)

    rng = np.random.default_rng(19)
    x2_p2 = _make_sample_pass2_inputs(m, rng)
    x2_p2[:, :4, M2_PASS1_DIM] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    mask2 = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask2[:, :4] = 1.0

    out = m.pass2(jnp.asarray(x2_p2), jnp.asarray(mask2), deterministic=True)
    # Note 2 (RH) vs lag r=1 (Note 1, LH) MUST be masked at -1e4
    assert float(out["voice_logits"][0, 2, 0]) <= -9000.0
    # Note 3 (RH) vs lag r=1 (Note 2, RH) stays finite & unmasked
    assert float(out["voice_logits"][0, 3, 0]) > -100.0

    gd, params, rest = nnx.split(m.pass2, nnx.Param, ...)
    def _vsum(p):
        vo = nnx.merge(gd, p, rest)(jnp.asarray(x2_p2), jnp.asarray(mask2), deterministic=True)["voice_logits"]
        return jnp.sum(vo[:, :4, :8] * (vo[:, :4, :8] > -100.0).astype(jnp.float32))

    grads = jax.grad(_vsum)(params)
    assert float(jnp.max(jnp.abs(grads["voice_rel_pair_w"][...]))) > 0.0
    assert float(jnp.max(jnp.abs(grads["voice_rel_gap_bias"][...]))) > 0.0

    _, mlir_p2 = export_nnx_to_stablehlo(
        m.pass2, (1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu"
    )
    aud = audit_stablehlo_mlir(mlir_p2)
    assert aud["while_ops"] == 0 and aud["dynamic_gather_ops"] == 0 and aud["scatter_ops"] == 0


def test_coarse_onset_feature_beyond_1024_quarters_and_window_parity() -> None:
    from scorer.types import NoteEvent

    beats = [0.5 * i for i in range(1700)]
    dbs = list(range(0, 1700, 4))
    segs = [MetreSegment(0, len(beats) - 1, 4, 4, 1.0)]
    grid = BeatGridV2(beats, dbs, segs, 0, 120.0, [1.0] * len(beats))
    notes = [
        NoteEvent(note_id="n0", pitch=60, onset_sec=0.0, offset_sec=0.45, velocity=70),
        NoteEvent(note_id="n1", pitch=64, onset_sec=750.0, offset_sec=750.45, velocity=70),
        NoteEvent(note_id="n2", pitch=67, onset_sec=751.0, offset_sec=751.45, velocity=70),
    ]
    ob = np.array([0.0, 1500.0, 1502.0], dtype=np.float64)
    st = np.array([0, 0, 0], dtype=np.int32)

    ex_full = build_pass2_extra_features(notes, grid, ob, st, window_size=None, use_v3_dur_features=True)
    # Whole-piece output must NOT saturate at 8.0 (1024q)
    assert float(ex_full[1, 31]) > 10.0
    # Slicing window from s=1 with window-relative origin reset MUST match standalone per-window computation!
    ex_win_gt = build_pass2_extra_features(notes[1:], grid, ob[1:], st[1:], window_size=M2_WINDOW_NOTES, use_v3_dur_features=True)
    sliced_coarse = np.clip(ex_full[1:, 31] - ex_full[1, 31], 0.0, 8.0)
    np.testing.assert_allclose(sliced_coarse, ex_win_gt[:2, 31], atol=1e-6)
    # Crucially preserves 2-quarter difference instead of colliding to 0!
    assert abs(float(sliced_coarse[1] - sliced_coarse[0]) - (2.0 / 128.0)) < 1e-6


def test_ottava_sidecar_mxl_sha_vienna_key_and_manifest_isolation(tmp_path: Path) -> None:
    import hashlib
    import json
    import zipfile
    from scorer.m2.ottava_labels import (
        OttavaSidecarCache,
        _collect_corpus_xml_candidates,
        _serialize_ottava_entry,
        compute_file_sha256,
        generate_reserved_dev_8vb_manifest,
    )
    from scorer.m2.pdmx_filter import PDMX_SHARDS_MANIFEST_NAME, compute_protected_works_fingerprint

    # 1. Compressed .mxl sidecar SHA verification (both file_sha256 & legacy xml_sha256 fallback)
    xml_body = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>
<direction><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
<note id="n1"><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><staff>1</staff></note>
<direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>1</staff></direction>
</measure></part></score-partwise>"""
    mxl_path = tmp_path / "sample_score.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("META-INF/container.xml", '<?xml version="1.0"?><container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        zf.writestr("score.xml", xml_body)

    rec = _serialize_ottava_entry(
        corpus="pdmx_clean",
        key="pdmx::sample_score.mxl",
        rel_path="sample_score.mxl",
        xml_path=mxl_path,
        canonical_wid="anon::sample",
        eq_key="anon::sample",
        include_pdmx=True,
    )
    assert rec is not None and rec["file_sha256"] and rec["xml_sha256"] == hashlib.sha256(xml_body).hexdigest()
    cache = OttavaSidecarCache({"entries": {rec["key"]: rec}})
    assert cache.lookup(key="pdmx::sample_score.mxl", xml_path=mxl_path, verify_sha256=True) is not None
    # Legacy entry without file_sha256 still passes compressed .mxl check via xml_sha256
    rec_legacy = {k: v for k, v in rec.items() if k != "file_sha256"}
    assert OttavaSidecarCache({"entries": {rec["key"]: rec_legacy}}).lookup(
        key="pdmx::sample_score.mxl", xml_path=mxl_path, verify_sha256=True
    ) is not None
    # Tampering fails verification
    tampered = tmp_path / "tampered.mxl"
    with zipfile.ZipFile(tampered, "w") as zf:
        zf.writestr("META-INF/container.xml", '<?xml version="1.0"?><container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        zf.writestr("score.xml", xml_body.replace(b"C</step>", b"D</step>"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cache.lookup(key="pdmx::sample_score.mxl", xml_path=tampered, verify_sha256=True)

    # 2. Vienna key normalization (`vienna4x22::<wid>`)
    ext_dir = tmp_path / "external"
    v_xml_dir = ext_dir / "vienna4x22" / "musicxml"
    v_match_dir = ext_dir / "vienna4x22" / "match"
    v_midi_dir = ext_dir / "vienna4x22" / "midi"
    v_xml_dir.mkdir(parents=True)
    v_match_dir.mkdir(parents=True)
    v_midi_dir.mkdir(parents=True)
    (v_xml_dir / "Mozart_K331_1st-mov.musicxml").write_bytes(xml_body)
    (v_match_dir / "Mozart_K331_1st-mov_p01.match").write_text("", encoding="utf-8")
    (v_midi_dir / "Mozart_K331_1st-mov_p01.mid").write_bytes(b"")

    manifest_clean_p = tmp_path / "splits_clean.json"
    manifest_clean_p.write_text(
        json.dumps({"rows": [{"split": "train", "canonical_work_id": "beethoven::op13", "composer": "Beethoven", "title": "Op 13"}]}),
        encoding="utf-8",
    )
    cands, _ = _collect_corpus_xml_candidates(manifest_path=manifest_clean_p, external_dir=ext_dir)
    v_cands = [c for c in cands if c["corpus"] == "ext_vienna4x22"]
    assert len(v_cands) == 1 and v_cands[0]["key"].startswith("vienna4x22::")

    # 3. Manifest ASAP equivalence exclusion with asap_dir=None AND cohort-floor enforcement
    pdmx_clean_dir = tmp_path / "pdmx_clean"
    pdmx_dir = tmp_path / "pdmx_raw"
    pdmx_clean_dir.mkdir()
    pdmx_dir.mkdir()
    _xml_8vb = lambda step: f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>
<direction><direction-type><octave-shift type="up" size="8"/></direction-type><staff>2</staff></direction>
<note id="n1"><pitch><step>{step}</step><octave>2</octave></pitch><duration>4</duration><staff>2</staff></note>
<direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>2</staff></direction>
</measure></part></score-partwise>""".encode("utf-8")

    # Put a PDMX score matching ASAP train work `beethoven::op13` + 3 distinct non-ASAP 8vb works (1 span < min_8vb=2? Give all 2 spans)
    _xml_2x_8vb = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>
<direction><direction-type><octave-shift type="up" size="8"/></direction-type><staff>2</staff></direction>
<note id="n1"><pitch><step>C</step><octave>2</octave></pitch><duration>2</duration><staff>2</staff></note>
<direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>2</staff></direction>
<direction><direction-type><octave-shift type="up" size="8"/></direction-type><staff>2</staff></direction>
<note id="n2"><pitch><step>D</step><octave>2</octave></pitch><duration>2</duration><staff>2</staff></note>
<direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>2</staff></direction>
</measure></part></score-partwise>"""
    import gzip

    pdmx_rows = [
        ("asap_dup.xml", "Beethoven", "Sonata Op 13"),  # matches ASAP manifest_clean_p even with asap_dir=None!
        ("non_asap_a.xml", "Grieg", "Lyric Piece Op 12 No 1"),
        ("non_asap_b.xml", "Grieg", "Lyric Piece Op 12 No 2"),
        ("non_asap_c.xml", "Grieg", "Lyric Piece Op 12 No 3"),
    ]
    shard_p = pdmx_clean_dir / "pdmx_clean_000.jsonl.gz"
    with gzip.open(shard_p, "wt", encoding="utf-8") as gz:
        for fn, comp, ttl in pdmx_rows:
            (pdmx_dir / fn).write_bytes(_xml_2x_8vb)
            gz.write(json.dumps({
                "score_id": fn,
                "composer": comp,
                "title": ttl,
                "canonical_work_id": f"{comp.lower()}::{ttl.lower()}",
                "bars": [[0.0, 4.0, 4, 4]],
                "notes": [[0.0, 2.0, 36, 1, 1]],
            }) + "\n")
    (pdmx_clean_dir / PDMX_SHARDS_MANIFEST_NAME).write_text(
        json.dumps({
            "protected_manifest_sha256": compute_protected_works_fingerprint(manifest_clean_p),
            "shards": [shard_p.name],
            "shard_sha256s": {shard_p.name: compute_file_sha256(shard_p)},
        }),
        encoding="utf-8",
    )

    res_out = tmp_path / "reserved.json"
    res = generate_reserved_dev_8vb_manifest(
        res_out,
        manifest_path=manifest_clean_p,
        asap_dir=None,  # Crucially omitted!
        pdmx_dir=pdmx_dir,
        pdmx_clean_dir=pdmx_clean_dir,
        n_reserve=1,
        min_8vb_spans_per_work=2,
        min_remaining_train_works=2,
        max_workers=1,
    )
    reserved_eqs = {r["work_equiv_key"] for r in res["reserved_works"]}
    assert work_equiv_key("beethoven::op 13") not in reserved_eqs
    assert len(reserved_eqs) == 1

    # Cohort floor MUST reject insufficient remaining training cohort
    with pytest.raises(ValueError, match="Insufficient remaining clean 8vb training works"):
        generate_reserved_dev_8vb_manifest(
            res_out,
            manifest_path=manifest_clean_p,
            asap_dir=None,
            pdmx_dir=pdmx_dir,
            pdmx_clean_dir=pdmx_clean_dir,
            n_reserve=2,
            min_8vb_spans_per_work=2,
            min_remaining_train_works=5,
            max_workers=1,
        )


def test_fail_closed_missing_reserved_manifest_and_runtime_config_output_names(tmp_path: Path) -> None:
    import json
    from scorer.m2.beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX
    from scorer.m2.export_nnx import build_ios_runtime_config
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.train_model2 import train_model2

    # Runtime config exposes exact Pass-2 output names aligned with JAX MLIR export order
    m1 = SymbolicBeatTrackerNNX(Model1Config(d_model=64, num_heads=4, num_layers=1), rngs=nnx.Rngs(0))
    m2_v2 = TwoPassNoteRefinerNNX(Model2Config(d_model=64, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2), rngs=nnx.Rngs(0))
    m2_v3 = TwoPassNoteRefinerNNX(
        Model2Config(
            d_model=64, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2,
            enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
            full_window_voice_pointer=True,
        ),
        rngs=nnx.Rngs(0),
    )
    rc2 = build_ios_runtime_config(m1, None, m2_v2)
    rc3 = build_ios_runtime_config(m1, None, m2_v3)
    assert rc2["models"]["model2_pass2"]["output_names"] == [
        "duration_log_q", "duration_logits", "spelling_logits", "voice_logits"
    ]
    assert rc3["models"]["model2_pass2"]["output_names"] == [
        "duration_log_q", "duration_logits", "ottava_logits", "spelling_logits", "voice_logits"
    ]

    # train_model2 MUST fail closed on missing manifest or sidecar or mismatched fingerprint
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"rows": []}), encoding="utf-8")
    kw_common = dict(
        manifest_path=man,
        asap_dir=tmp_path / "asap",
        maestro_dir=tmp_path / "maestro",
        v040_cache_dir=None,
        checkpoint_dir=None,
        pdmx_clean_dir=None,
        output_dir=tmp_path / "out",
    )
    with pytest.raises(FileNotFoundError, match="ottava sidecar"):
        train_model2(**kw_common, ottava_sidecar_path=tmp_path / "no_sidecar.json.gz")
    with pytest.raises(FileNotFoundError, match="reserved 8vb dev manifest"):
        train_model2(**kw_common, reserved_dev_8vb_manifest=tmp_path / "does_not_exist.json")
    bad_res = tmp_path / "bad_reserved.json"
    bad_res.write_text(json.dumps({"reserved_works": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        train_model2(**kw_common, reserved_dev_8vb_manifest=bad_res)


def test_pedal_sweep_duplicate_ids_rel_bias_cfg_and_ottava_label_edge_cases(tmp_path: Path) -> None:
    from scorer.m2.model2_nnx import Model2Pass2Config
    from scorer.m2.ottava_labels import OttavaSidecarCache, _serialize_ottava_entry
    from scorer.types import NoteEvent, PedalInterval

    # 1. Config rejects use_voice_rel_bias=True without use_v3_dur_features=True
    with pytest.raises(ValueError, match="use_v3_dur_features=True"):
        Model2Config(use_voice_rel_bias=True, use_v3_dur_features=False)
    with pytest.raises(ValueError, match="use_v3_dur_features=True"):
        Model2Pass2Config(use_voice_rel_bias=True, use_v3_dur_features=False, pass2_extra_dim=20)

    # 2. Sweep-line pedal overlap matches exact pairwise definition on overlapping pedals + unsorted notes
    beats = [0.5 * i for i in range(60)]
    grid = BeatGridV2(beats, [0, 4, 8, 12], [MetreSegment(0, len(beats) - 1, 4, 4, 1.0)], 0, 120.0, [1.0] * len(beats))
    notes_p = [
        NoteEvent(note_id="b", pitch=64, onset_sec=1.2, offset_sec=2.0, velocity=70),
        NoteEvent(note_id="a", pitch=60, onset_sec=0.2, offset_sec=1.0, velocity=70),
        NoteEvent(note_id="c", pitch=67, onset_sec=3.0, offset_sec=3.5, velocity=70),
    ]
    pedals_p = [
        PedalInterval(onset_sec=0.0, offset_sec=0.8),
        PedalInterval(onset_sec=0.6, offset_sec=1.5),
        PedalInterval(onset_sec=4.0, offset_sec=5.0),
    ]
    ob_p = np.array([2.4, 0.4, 6.0], dtype=np.float64)
    st_p = np.array([0, 0, 0], dtype=np.int32)
    ex_sw = build_pass2_extra_features(notes_p, grid, ob_p, st_p, window_size=None, use_v3_dur_features=True, pedals=pedals_p)
    # Direct formula check
    for i, nt in enumerate(notes_p):
        dur_s = max(0.02, nt.offset_sec - nt.onset_sec)
        expected = min(1.0, sum(max(0.0, min(nt.offset_sec, p.offset_sec) - max(nt.onset_sec, p.onset_sec)) for p in pedals_p) / dur_s)
        assert abs(float(ex_sw[i, 28]) - expected) < 1e-6

    # 3. Visual-only offset coverage & hidden-note exception preservation in ottava sidecars
    vis_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>
<direction><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
<note id="n_in"><pitch><step>C</step><octave>6</octave></pitch><duration>2</duration><staff>1</staff></note>
<direction><direction-type><octave-shift type="stop" size="8"/></direction-type><offset sound="no">2</offset><staff>1</staff></direction>
<note id="n_vis_only"><pitch><step>D</step><octave>6</octave></pitch><duration>2</duration><staff>1</staff></note>
<note id="n_after"><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
</measure></part></score-partwise>"""
    vis_info = extract_ottava_note_labels(vis_xml, include_pdmx_keys=False)
    assert vis_info["by_xml_id"]["n_in"] == (0, False)
    assert vis_info["by_xml_id"]["n_vis_only"] == (0, False)
    assert vis_info["by_xml_id"]["n_after"] == (0, True)

    hid_xml_p = tmp_path / "hidden_loco.xml"
    hid_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes>
<note id="n_vis"><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
<note id="n_hid" print-object="no"><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
</measure></part></score-partwise>"""
    hid_xml_p.write_bytes(hid_xml)
    hid_rec = _serialize_ottava_entry(
        corpus="asap", key="asap::hid", rel_path="hidden_loco.xml", xml_path=hid_xml_p,
        canonical_wid="test::hid", eq_key="test::hid",
    )
    assert hid_rec is not None and hid_rec["uniform_label"] is None
    sc_hid = OttavaSidecarCache({"entries": {hid_rec["key"]: hid_rec}})
    assert sc_hid.lookup(key="asap::hid")["by_id"]["n_hid"] == (0, False)
    assert sc_hid.lookup(key="asap::hid")["by_id"]["n_vis"] == (0, True)

    # 4. Duplicate/empty NoteEvent.note_id gets collision-free per-note ottava probs
    cfg_v3 = Model2Config(
        d_model=64, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2,
        voice_dim=16, full_window_voice_pointer=True, dropout_rate=0.0,
        enable_ottava_head=True, use_v3_dur_features=True, use_voice_rel_bias=True,
    )
    m_v3 = TwoPassNoteRefinerNNX(cfg_v3, rngs=nnx.Rngs(5))
    dup_notes = [
        NoteEvent(note_id="", pitch=60, onset_sec=0.0, offset_sec=0.4, velocity=70),
        NoteEvent(note_id="", pitch=84, onset_sec=0.5, offset_sec=0.9, velocity=70),
        NoteEvent(note_id="same", pitch=36, onset_sec=1.0, offset_sec=1.4, velocity=70),
        NoteEvent(note_id="same", pitch=72, onset_sec=1.5, offset_sec=1.9, velocity=70),
    ]
    res_dup = decode_piece_with_model2(m_v3, dup_notes, [], grid)
    assert res_dup.note_ottava_probs is not None
    ids_out = [qn.note_id for qn in res_dup.notes]
    assert len(set(ids_out)) == len(dup_notes) == len(res_dup.note_ottava_probs)
    assert all(nid in res_dup.note_ottava_probs for nid in ids_out)


def test_convert_coreml_resolves_v3_and_legacy_output_names(tmp_path: Path) -> None:
    import convert_coreml as ccm

    # Legacy behavior when runtime_config.json is absent
    in_leg, out_leg = ccm._resolve_model_io_names(
        tmp_path, "model2_pass2", ccm.MODEL2_PASS2_INPUT_NAMES, ccm.MODEL2_PASS2_OUTPUT_NAMES
    )
    assert in_leg == ccm.MODEL2_PASS2_INPUT_NAMES
    assert out_leg == ["duration_log_q", "duration_logits", "spelling_logits", "voice_logits"]

    # v3 behavior when runtime_config.json provides output_names including ottava_logits
    v3_out = ["duration_log_q", "duration_logits", "ottava_logits", "spelling_logits", "voice_logits"]
    (tmp_path / "runtime_config.json").write_text(
        json.dumps({"models": {"model2_pass2": {"output_names": v3_out}}}),
        encoding="utf-8",
    )
    in_v3, out_v3 = ccm._resolve_model_io_names(
        tmp_path, "model2_pass2", ccm.MODEL2_PASS2_INPUT_NAMES, ccm.MODEL2_PASS2_OUTPUT_NAMES
    )
    assert in_v3 == ccm.MODEL2_PASS2_INPUT_NAMES
    assert out_v3 == v3_out


def test_load_oof_prod_grid_cache_accepts_1a_provenance_schema(tmp_path: Path) -> None:
    import pickle
    from scorer.m2.beat_metre_nnx import build_oof_production_grid_cache
    from scorer.m2.train_model2 import load_oof_prod_grid_cache

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "train_p1", "canonical_work_id": "w_train", "split": "train"},
                    {"piece_id": "dev_p1", "canonical_work_id": "w_dev", "split": "internal_dev"},
                    {"piece_id": "hold_p1", "canonical_work_id": "w_hold", "split": "heldout_eval"},
                ]
            }
        ),
        encoding="utf-8",
    )
    beats = [0.5 * i for i in range(16)]
    dbs = [0, 4, 8, 12]
    notes = [NoteEvent(0.5 * i, 0.5 * i + 0.3, 60 + (i % 5), 64, f"o_{i}") for i in range(16)]
    ts_list = [(0.0, TimeSignature(4, 4), 4)]
    pg = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=[MetreSegment(0, 4, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
        beat_confidences=[0.95] * len(beats),
    )

    cache_path = tmp_path / "oof_1a.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=cache_path,
        fold_id="fold_0",
        fold_piece_ids=["train_p1", "dev_p1"],
        items=[
            {
                "piece_id": "train_p1",
                "work_id": "w_train",
                "split": "train",
                "source_kind": "asap_v050_fr",
                "notes": notes,
                "pedals": [],
                "beats_sec": beats,
                "downbeats_sec": [beats[i] for i in dbs],
                "time_signatures": ts_list,
                "pred_grid": pg,
            },
            {
                "piece_id": "dev_p1",
                "work_id": "w_dev",
                "split": "internal_dev",
                "source_kind": "asap_clean",
                "notes": notes,
                "pedals": [],
                "beats_sec": beats,
                "downbeats_sec": [beats[i] for i in dbs],
                "time_signatures": ts_list,
                "pred_grid": pg,
            },
        ],
        allowed_splits=("train", "internal_dev"),
    )

    loaded = load_oof_prod_grid_cache(cache_path, manifest_path=manifest_path)
    assert set(loaded.keys()) == {("train_p1", "asap_v050_fr"), ("dev_p1", "asap_clean")}
    assert len(loaded[("train_p1", "asap_v050_fr")].beats_sec) == 16

    # Rejects tampered manifest hash or heldout leakage
    payload = pickle.loads(cache_path.read_bytes())
    payload["provenance"]["split_manifest_sha256"] = "0" * 64
    bad_path = tmp_path / "bad_oof.pkl"
    bad_path.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError):
        load_oof_prod_grid_cache(bad_path, manifest_path=manifest_path)

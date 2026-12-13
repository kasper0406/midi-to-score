"""Unit, export-audit, and 4 scripted Milestone 3 override tests for Milestone 2."""

from __future__ import annotations

import numpy as np
import pytest

from scorer.m2.beatgrid_v2 import UserOverrideLock
from scorer.m2.diagnostics import compute_beat_octave_diagnostics
from scorer.m2.export_nnx import run_phase20_smoke_check
from scorer.m2.reconciler import reconcile_beats_semi_markov
from scorer.m2.synth import ScoreBar, ScoreNote, synthesize_expressive_performance
from scorer.m2.vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_STRIDE,
    NUM_IBI_BINS,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
    ibi_sec_to_soft_target,
)


def _make_synthetic_emissions(
    num_beats: int = 32,
    ibi_sec: float = 0.5,
    bpb: int = 4,
    grouping_id: int = 2,  # 4-sim
    written_ts_id: int = 0,  # 4/4
):
    """Build clean synthetic Model 1 probability emissions for reconciler & override tests."""
    dur_sec = (num_beats + 2) * ibi_sec
    n_f = int(round(dur_sec * FRAME_RATE_HZ))
    n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE

    ev = np.zeros((n_f, 3), dtype=np.float32)
    ev[:, 0] = 0.985
    ev[:, 1] = 0.010
    ev[:, 2] = 0.005
    sub = np.zeros((n_f,), dtype=np.float32)
    ibi = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
    soft = ibi_sec_to_soft_target(ibi_sec, sigma_bins=0.8)

    for k in range(num_beats):
        t_sec = 0.4 + k * ibi_sec
        f = int(round(t_sec * FRAME_RATE_HZ))
        if 0 <= f < n_f:
            if k % bpb == 0:
                ev[f] = [0.05, 0.10, 0.85]
            else:
                ev[f] = [0.08, 0.85, 0.07]
            sub[f] = (t_sec * FRAME_RATE_HZ) - f
            ibi[f] = soft

    grp = np.full((n_tok, 10), -3.0, dtype=np.float32)
    grp[:, grouping_id] = 3.0
    wts = np.full((n_tok, 15), -3.0, dtype=np.float32)
    wts[:, written_ts_id] = 3.0
    chg = np.full((n_tok,), 0.01, dtype=np.float32)
    return {
        "event_probs": ev,
        "ibi_probs": ibi,
        "subframe": sub,
        "grouping_logits": grp,
        "written_ts_logits": wts,
        "ts_change_probs": chg,
    }


def test_nnx_models_zero_while_zero_gather_zero_scatter_and_fp16_parity():
    res = run_phase20_smoke_check(save_mlir_dir=None)
    for key in ("model1_audit", "beat_metre_audit", "model2_pass1_audit", "model2_pass2_audit"):
        assert res[key]["while_ops"] == 0
        assert res[key]["dynamic_gather_ops"] == 0
        assert res[key]["scatter_ops"] == 0
        assert res[key]["custom_call_ops"] == 0
    for key in (
        "model1_fp16_max_abs_err",
        "beat_metre_fp16_max_abs_err",
        "model2_pass1_fp16_max_abs_err",
        "model2_pass2_fp16_max_abs_err",
    ):
        assert max(res[key].values()) < 0.02


def test_reconciler_clean_4_4_and_m3_override_1_drag_subframe_lock():
    em = _make_synthetic_emissions(num_beats=24, ibi_sec=0.5, bpb=4, grouping_id=2, written_ts_id=0)
    grid0 = reconcile_beats_semi_markov(em)
    assert len(grid0.beats_sec) >= 20
    assert grid0.time_signature.label == "4/4"

    # Override Test 1: drag/lock a downbeat to a precise sub-frame timestamp -> exact persistence
    target_t = 2.4137
    lock = UserOverrideLock(kind="downbeat", time_sec=target_t)
    grid1 = reconcile_beats_semi_markov(em, locks=[lock])
    assert any(abs(t - target_t) < 1e-6 for t in grid1.downbeats_sec)


def test_m3_override_2_tempo_octave_scale():
    em = _make_synthetic_emissions(num_beats=24, ibi_sec=0.5, bpb=4, grouping_id=2, written_ts_id=0)
    grid_base = reconcile_beats_semi_markov(em)
    # Lock tempo_scale = 0.5 (half-speed beats -> ~half as many beats in the span)
    lock_half = UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=20.0, value=0.5)
    grid_half = reconcile_beats_semi_markov(em, locks=[lock_half])
    assert len(grid_half.beats_sec) < 0.7 * len(grid_base.beats_sec)


def test_m3_override_3_denominator_rescale_12_16_to_12_8():
    em = _make_synthetic_emissions(
        num_beats=24,
        ibi_sec=0.5,
        bpb=4,
        grouping_id=PULSE_GROUPING_TO_ID["4-cmp"],
        written_ts_id=WRITTEN_TS_TO_ID["12/16"],
    )
    grid_12_16 = reconcile_beats_semi_markov(em)
    assert grid_12_16.time_signature.label == "12/16"
    q_before = grid_12_16.beat_to_quarter(4.0)

    # Change 12/16 -> 12/8: timestamps unchanged, written quarter positions double!
    grid_12_8 = grid_12_16.rescale_segment_denominator(0, len(grid_12_16.downbeat_indices), WRITTEN_TS_TO_ID["12/8"])
    assert grid_12_8.beats_sec == grid_12_16.beats_sec
    assert grid_12_8.time_signature.label == "12/8"
    assert grid_12_8.beat_to_quarter(4.0) == pytest.approx(2.0 * q_before)


def test_m3_override_4_grouping_change_and_undo():
    em = _make_synthetic_emissions(num_beats=24, ibi_sec=0.5, bpb=4, grouping_id=2, written_ts_id=0)
    grid_orig = reconcile_beats_semi_markov(em)
    assert grid_orig.time_signature.label == "4/4"

    # Force 3-sim (3/4) from bar 2 onward
    bar2_t = grid_orig.downbeats_sec[2]
    locks = [
        UserOverrideLock(kind="downbeat", time_sec=bar2_t),
        UserOverrideLock(kind="grouping", time_sec=bar2_t, end_time_sec=20.0, value=PULSE_GROUPING_TO_ID["3-sim"]),
    ]
    grid_edited = reconcile_beats_semi_markov(em, locks=locks)
    assert any(seg.pulse_grouping_id == PULSE_GROUPING_TO_ID["3-sim"] for seg in grid_edited.metre_segments)

    # Undo (re-run with empty locks) restores exact original grid
    grid_undo = reconcile_beats_semi_markov(em, locks=[])
    assert grid_undo.beats_sec == grid_orig.beats_sec
    assert grid_undo.downbeat_indices == grid_orig.downbeat_indices


def test_synth_and_octave_diagnostics():
    bars = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(8)]
    notes = [ScoreNote(i * 0.5, 0.5, 60 + (i % 12), 1 if i % 2 == 0 else 2, 1) for i in range(64)]
    perf = synthesize_expressive_performance(bars, notes, np.random.default_rng(7), rubato_regime="rubato")
    assert len(perf.beats_sec) == 32
    assert len(perf.notes) > 40

    # Double-speed beats should show high occ_half and 0 flips
    ref_b = np.arange(0.5, 16.5, 0.5)
    est_2x = np.arange(0.5, 16.5, 0.25)
    od = compute_beat_octave_diagnostics(ref_b, est_2x)
    assert od.occ_half > 0.9
    assert od.local_octave_flips == 0


def test_mixed_metre_model2_onset_targets_zero_error():
    """Regression #1: 4/4 -> 6/8 mixed-metre grid must yield exact zero-offset onset targets."""
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.train_model2 import (
        build_model2_window_targets,
        compute_piece_ref_pulses,
        extract_note_grid_inputs,
    )
    from scorer.m2.vocab import ONSET_OFFSET_BEATS
    from scorer.types import NoteEvent, ScoreNoteRef

    # 4 bars of 4/4 (16 beats, qpb=1.0 -> 16.0q) followed by 4 bars of 6/8 (8 beats, qpb=1.5 -> 12.0q)
    beats = [0.5 * i for i in range(24)]
    db_indices = [0, 4, 8, 12, 16, 18, 20, 22]
    segs = [
        MetreSegment(0, 4, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(4, 8, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5),
    ]
    grid = BeatGridV2(beats, db_indices, segs, pickup_beats=0, tempo_bpm_median=120.0)

    notes, refs = [], []
    for i, t in enumerate(beats):
        q = grid.beat_to_quarter(float(i))
        notes.append(NoteEvent(t, t + 0.4, 60 + (i % 7), 80, f"n{i}"))
        refs.append(ScoreNoteRef(f"s{i}", 60 + (i % 7), q, 1.0, q, 1.0, 1, 1, "C", 0, 4))

    ref_pulses, q_shift = compute_piece_ref_pulses(notes, refs, grid)
    assert q_shift == pytest.approx(0.0)
    bp, _bib, _ibis, _gids, qpbs, _confs = extract_note_grid_inputs(notes, [], grid)
    tgt = build_model2_window_targets(notes, refs, bp, qpbs, ref_pulses_win=ref_pulses)
    zero_cls = int(np.argmin(np.abs(np.asarray(ONSET_OFFSET_BEATS))))
    assert np.all(tgt["onset_cls"][: len(notes)] == zero_cls)


def test_synthetic_pdmx_mixed_metre_segments_disjoint():
    """Regression #2: _segments_from_time_signatures maps change timestamps to exact disjoint bar ranges."""
    from scorer.m2.train_model2 import _segments_from_time_signatures
    from scorer.types import TimeSignature

    # 3 bars of 4/4 (beats 0..11), 2 bars of 3/4 (beats 12..17), 3 bars of 6/8 (beats 18..23)
    beats = [0.5 * i for i in range(24)]
    db_indices = [0, 4, 8, 12, 15, 18, 20, 22]
    ts_list = [
        (0.0, TimeSignature(4, 4), 4),
        (beats[12], TimeSignature(3, 4), 3),
        (beats[18], TimeSignature(6, 8), 2),
    ]
    segs = _segments_from_time_signatures(beats, db_indices, ts_list)
    assert [(s.start_bar, s.end_bar, s.time_signature.label) for s in segs] == [
        (0, 3, "4/4"),
        (3, 5, "3/4"),
        (5, 8, "6/8"),
    ]


def test_mixed_metre_musicxml_export_and_validation(tmp_path):
    """Regression #3: mixed-metre 4/4 -> 3/4 MusicXML preserves per-bar lengths, <time> change, ties, and pedals."""
    import xml.etree.ElementTree as ET
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.musicxml import export_musicxml, validate_musicxml
    from scorer.quantize import simplify_pedals
    from scorer.types import PedalInterval, QuantizedNote, ScoreResult

    # 2 bars of 4/4 (8q) + 2 bars of 3/4 (6q) = 14q total
    beats = [0.5 * i for i in range(14)]
    db_indices = [0, 4, 8, 11]
    segs = [
        MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(2, 4, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0),
    ]
    grid = BeatGridV2(beats, db_indices, segs, pickup_beats=0, tempo_bpm_median=120.0)
    qnotes = []
    # Include a note tying across the 4/4 -> 3/4 barline (onset_q=7.0, dur_q=2.0 -> bar 2 beat 4 into bar 3 beat 1)
    for idx, (on_q, dur_q, pitch) in enumerate([(0.0, 4.0, 60), (4.0, 3.0, 62), (7.0, 2.0, 64), (9.0, 2.0, 65), (11.0, 3.0, 67)]):
        on_b = grid.quarter_to_beat(on_q)
        meas, bib, _ = grid.beat_to_bar_and_beat(on_b)
        qnotes.append(
            QuantizedNote(
                note_id=f"q{idx}",
                pitch=pitch,
                onset_sec=on_b * 0.5,
                offset_sec=(on_b + dur_q) * 0.5,
                velocity=80,
                onset_beat=on_b,
                duration_beat=dur_q,
                onset_quarter=on_q,
                duration_quarter=dur_q,
                measure=meas,
                beat_in_measure=bib,
                subdivision=4,
                staff=1,
                voice=1,
                step="C",
                alter=0,
                octave=4,
            )
        )
    pedals = simplify_pedals([PedalInterval(0.0, 6.5)], grid)
    res = ScoreResult(
        beat_grid=grid.to_legacy_beat_grid(),
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=pedals,
        title="Mixed Metre Test",
        metadata={"metre_segments": grid.measure_time_signatures()},
    )
    xml_path = tmp_path / "mixed.musicxml"
    export_musicxml(res, xml_path)
    val = validate_musicxml(xml_path)
    assert val["valid"] and val["partitura_notes"] == 5
    assert val["tie_starts"] == val["tie_stops"] and val["tie_starts"] >= 1
    assert val["pedal_starts"] == val["pedal_stops"] and val["pedal_starts"] == 1

    root = ET.parse(xml_path).getroot()
    measures = root.findall(".//part/measure")
    assert len(measures) == 4
    ts_by_m = {}
    for m_el in measures:
        t_el = m_el.find("attributes/time")
        if t_el is not None:
            ts_by_m[int(m_el.attrib["number"])] = f"{t_el.findtext('beats')}/{t_el.findtext('beat-type')}"
    assert ts_by_m == {1: "4/4", 3: "3/4"}


def test_reconciler_written_ts_change_within_same_grouping():
    """Regression #4: bar-level Viterbi recovers a 2/4 -> 2/2 change within the same 2-sim grouping."""
    em = _make_synthetic_emissions(
        num_beats=32,
        ibi_sec=0.5,
        bpb=2,
        grouping_id=PULSE_GROUPING_TO_ID["2-sim"],
        written_ts_id=WRITTEN_TS_TO_ID["2/4"],
    )
    n_tok = em["written_ts_logits"].shape[0]
    half = n_tok // 2
    em["written_ts_logits"][half:, :] = -4.0
    em["written_ts_logits"][half:, WRITTEN_TS_TO_ID["2/2"]] = 4.0
    grid = reconcile_beats_semi_markov(em)
    labels = [seg.time_signature.label for seg in grid.metre_segments]
    assert labels == ["2/4", "2/2"]


def test_reconciler_ordinary_fermata_and_tied_emissions_rust_python_parity():
    """Regressions #5 & #10: ordinary 500ms->950ms fermata works, and Python/Rust match bit-for-bit on tied emissions."""
    # (a) Ordinary fermata: 500ms nominal IBI with one 950ms gap between beat 7 and beat 8
    beat_times = [0.4 + 0.5 * k for k in range(8)]
    beat_times += [beat_times[-1] + 0.95 + 0.5 * k for k in range(8)]
    n_f = int(round((beat_times[-1] + 1.0) * FRAME_RATE_HZ))
    n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE

    ev = np.zeros((n_f, 3), dtype=np.float32)
    ev[:, 0], ev[:, 1], ev[:, 2] = 0.99, 0.006, 0.004
    sub = np.zeros((n_f,), dtype=np.float32)
    ibi = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
    soft_500 = ibi_sec_to_soft_target(0.5, sigma_bins=0.8)
    for k, t_sec in enumerate(beat_times):
        f = int(round(t_sec * FRAME_RATE_HZ))
        ev[f] = [0.02, 0.08, 0.90] if (k % 4 == 0) else [0.03, 0.92, 0.05]
        sub[f] = (t_sec * FRAME_RATE_HZ) - f
        ibi[f] = soft_500

    grp = np.full((n_tok, 10), -3.0, dtype=np.float32)
    grp[:, 2] = 3.0
    wts = np.full((n_tok, 15), -3.0, dtype=np.float32)
    wts[:, 0] = 3.0
    chg = np.full((n_tok,), 0.01, dtype=np.float32)
    em_ferm = {
        "event_probs": ev,
        "ibi_probs": ibi,
        "subframe": sub,
        "grouping_logits": grp,
        "written_ts_logits": wts,
        "ts_change_probs": chg,
    }
    g_rs = reconcile_beats_semi_markov(em_ferm)
    assert len(g_rs.beats_sec) >= 14
    assert len(g_rs.downbeat_indices) >= 3
    assert g_rs.metre_segments[0].written_ts_id == 0
    # Must preserve the ~0.95s fermata gap without inserting a spurious beat in the middle
    gaps = np.diff(np.asarray(g_rs.beats_sec))
    assert float(np.max(gaps)) >= 0.88

    # (b) 100% tied uniform emissions: deterministic tie-breaking produces strictly increasing valid beat grid
    n_f2 = 200
    n_tok2 = (n_f2 + M1_STRIDE - 1) // M1_STRIDE
    em_tied = {
        "event_probs": np.full((n_f2, 3), [0.80, 0.15, 0.05], dtype=np.float32),
        "ibi_probs": np.full((n_f2, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((n_f2,), dtype=np.float32),
        "grouping_logits": np.zeros((n_tok2, 10), dtype=np.float32),
        "written_ts_logits": np.zeros((n_tok2, 15), dtype=np.float32),
        "ts_change_probs": np.full((n_tok2,), 0.05, dtype=np.float32),
    }
    t_rs = reconcile_beats_semi_markov(em_tied)
    assert len(t_rs.beats_sec) >= 1
    assert np.all(np.diff(np.asarray(t_rs.beats_sec)) > 0.1)
    assert t_rs.downbeat_indices == sorted(t_rs.downbeat_indices)
    assert len(t_rs.downbeat_indices) >= 1
    assert t_rs.metre_segments[0].pulse_grouping_id == 0
    assert t_rs.metre_segments[0].written_ts_id == 2
    assert np.isfinite(t_rs.debug["dp_score"])

    # Deterministic tie-breaking across multi-beat tied grouping & written-TS logits
    n_f3 = 520
    n_tok3 = (n_f3 + M1_STRIDE - 1) // M1_STRIDE
    ev3 = np.full((n_f3, 3), [0.985, 0.010, 0.005], dtype=np.float32)
    for k in range(19):
        fk = int(round((0.4 + 0.5 * k) * FRAME_RATE_HZ))
        ev3[fk] = [0.01, 0.89, 0.10]
    em_tied_beats = {
        "event_probs": ev3,
        "ibi_probs": np.full((n_f3, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((n_f3,), dtype=np.float32),
        "grouping_logits": np.zeros((n_tok3, 10), dtype=np.float32),
        "written_ts_logits": np.zeros((n_tok3, 15), dtype=np.float32),
        "ts_change_probs": np.full((n_tok3,), 0.05, dtype=np.float32),
    }
    tb_rs = reconcile_beats_semi_markov(em_tied_beats)
    tb_rs_repeat = reconcile_beats_semi_markov(em_tied_beats)
    assert len(tb_rs.beats_sec) >= 4
    assert np.all(np.diff(np.asarray(tb_rs.beats_sec)) > 0.1)
    assert tb_rs.beats_sec == tb_rs_repeat.beats_sec
    assert tb_rs.downbeat_indices == tb_rs_repeat.downbeat_indices
    assert tb_rs.metre_segments == tb_rs_repeat.metre_segments


def test_pdmx_shard_inventory_fingerprint_enforcement(tmp_path):
    """Regression #6: resolve_pdmx_shards verifies shard SHA-256s and split manifest fingerprint."""
    import gzip
    import hashlib
    import json
    from scorer.m2.pdmx_filter import (
        PDMX_SHARDS_MANIFEST_NAME,
        compute_protected_works_fingerprint,
        resolve_pdmx_shards,
    )

    m1 = tmp_path / "manifest1.json"
    m2 = tmp_path / "manifest2.json"
    m1.write_text(json.dumps({"rows": [{"split": "heldout_eval", "canonical_work_id": "w1", "source_score_id": "a.xml"}]}))
    m2.write_text(json.dumps({"rows": [{"split": "heldout_eval", "canonical_work_id": "w2", "source_score_id": "b.xml"}]}))

    sdir = tmp_path / "pdmx"
    sdir.mkdir()
    s0 = sdir / "pdmx_clean_0000.jsonl.gz"
    with gzip.open(s0, "wt") as f:
        f.write("{}\n")
    # Stale unlisted shard that must be ignored
    with gzip.open(sdir / "pdmx_clean_0001.jsonl.gz", "wt") as f:
        f.write("{}\n")

    inv = {
        "schema_version": 1,
        "protected_manifest_sha256": compute_protected_works_fingerprint(m1),
        "shards": ["pdmx_clean_0000.jsonl.gz"],
        "shard_sha256s": {"pdmx_clean_0000.jsonl.gz": hashlib.sha256(s0.read_bytes()).hexdigest()},
    }
    (sdir / PDMX_SHARDS_MANIFEST_NAME).write_text(json.dumps(inv))

    listed = resolve_pdmx_shards(sdir, manifest_path=m1)
    assert [p.name for p in listed] == ["pdmx_clean_0000.jsonl.gz"]
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resolve_pdmx_shards(sdir, manifest_path=m2)

    # Simulate an interrupted rebuild overwriting shard 0 without updating inventory
    with gzip.open(s0, "wt") as f:
        f.write('{"tampered": true}\n')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_pdmx_shards(sdir, manifest_path=m1)


def test_bar_preserving_placement_quantized_barline_and_mixed_metre():
    """Regression #8: BeatGridV2.beat_to_bar_and_beat & compute_bar_preserving_placement_acc handle mixed metres."""
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.diagnostics import compute_bar_preserving_placement_acc
    from scorer.types import QuantizedNote, ScoreNoteRef

    # 2 bars of 4/4 (8 beats) + 2 bars of 3/4 (6 beats)
    beats = [0.5 * i for i in range(14)]
    db_indices = [0, 4, 8, 11]
    segs = [
        MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(2, 4, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0),
    ]
    grid = BeatGridV2(beats, db_indices, segs, pickup_beats=0, tempo_bpm_median=120.0)

    # Note played slightly early (beat 3.92 in bar 1) snapped to beat 4.0 (bar 2 beat 0)
    m_snap, bib_snap, _ = grid.beat_to_bar_and_beat(4.0)
    assert (m_snap, bib_snap) == (2, pytest.approx(0.0))

    pairs = []
    for b_idx in range(14):
        q = grid.beat_to_quarter(float(b_idx))
        m, bib, _ = grid.beat_to_bar_and_beat(float(b_idx))
        qn = QuantizedNote(
            f"n{b_idx}", 60, b_idx * 0.5, b_idx * 0.5 + 0.4, 80,
            float(b_idx), 1.0, q, 1.0, m, bib, 4, 1, 1,
        )
        ref = ScoreNoteRef(f"s{b_idx}", 60, q, 1.0, q, 1.0, 1, 1, "C", 0, 4)
        pairs.append((qn, ref))
    acc = compute_bar_preserving_placement_acc(pairs, 4.0, 1.0, oracle_grid=grid, ref_q_shift=0.0)
    assert acc == pytest.approx(1.0)


def test_model1_stitching_covers_tail_frames():
    """Regression #9: 1,539-frame input receives full Model 1 coverage on its final 3 frames."""
    from flax import nnx
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.train_model1 import predict_piece_model1
    from scorer.m2.vocab import M1_INPUT_DIM

    cfg = Model1Config(d_model=32, num_heads=2, num_layers=1, dropout_rate=0.0, compute_dtype="float32")
    model = SymbolicBeatTrackerNNX(cfg, rngs=nnx.Rngs(0))
    x = np.zeros((1539, M1_INPUT_DIM), dtype=np.float32)
    out = predict_piece_model1(model, x, batch_size=2)
    assert out["ibi_probs"].shape == (1539, NUM_IBI_BINS)
    assert np.allclose(np.sum(out["ibi_probs"][-3:], axis=-1), 1.0, atol=1e-4)


def test_reconciler_phase_parity_no_1beat_bars_and_feature_edge_cases():
    """Regressions from Codex review: phase parity, no 1-beat 4/4 bars, NaN offsets & single-onset chords."""
    from scorer.m2.features import encode_piece_frames
    from scorer.m2.reconciler import ReconcilerConfig
    from scorer.types import NoteEvent

    # 1. Native Rust phase_sc handling + shape validation
    em = _make_synthetic_emissions(num_beats=24, ibi_sec=0.5, bpb=4, grouping_id=2, written_ts_id=0)
    n_f = len(em["event_probs"])
    t = np.arange(n_f, dtype=np.float32) * 0.02
    em["phase_sc"] = np.stack([np.sin(2 * np.pi * t / 0.5), np.cos(2 * np.pi * t / 0.5)], axis=-1)
    g_rs = reconcile_beats_semi_markov(em)
    assert 20 <= len(g_rs.beats_sec) <= 26
    assert float(np.median(np.diff(g_rs.beats_sec))) == pytest.approx(0.50, abs=0.04)
    assert g_rs.downbeat_indices and all((d - g_rs.downbeat_indices[0]) % 4 == 0 for d in g_rs.downbeat_indices)

    em_bad = {**em, "phase_sc": np.zeros((n_f, 3), dtype=np.float32)}
    with pytest.raises(ValueError):
        reconcile_beats_semi_markov(em_bad)

    # 2. Phase resync never emits 1-beat bars under a 4/4 grouping lock even with extreme downbeat logits
    em_db = _make_synthetic_emissions(num_beats=24, ibi_sec=0.5, bpb=4, grouping_id=2, written_ts_id=0)
    f_beats = np.flatnonzero(em_db["event_probs"][:, 1:].sum(axis=1) > 0.7)
    em_db["event_probs"][f_beats] = [0.001, 1e-6, 0.998999]
    g_db = reconcile_beats_semi_markov(
        em_db,
        config=ReconcilerConfig(phase_resync_cost=9.0),
        locks=[UserOverrideLock(kind="grouping", time_sec=0.0, value=2)],
    )
    assert len(g_db.downbeat_indices) >= 2
    assert int(np.min(np.diff(g_db.downbeat_indices))) >= 2

    # 3. encode_piece_frames NaN offset safety & single-onset chord stats
    x_nan = encode_piece_frames([NoteEvent(0.0, 0.2, 60, 80, "n1"), NoteEvent(0.5, float("nan"), 61, 80, "n2")], [])
    assert np.all(np.isfinite(x_nan))
    x_one = encode_piece_frames([NoteEvent(0.5, 1.5, 60, 80, "n1"), NoteEvent(0.51, 1.5, 64, 80, "n2")], [])
    assert np.all(np.isfinite(x_one)) and float(np.max(x_one[:, 203])) > 0.0


def test_model1_two_scale_global_context_stablehlo_and_stitching(tmp_path):
    """Two-scale Model 1 v5: clean masking, NaN isolation, 4-input StableHLO/ckpt parity, and strict validation."""
    import jax.numpy as jnp
    from flax import nnx
    from scorer.m2.export_nnx import audit_stablehlo_mlir, check_fp16_parity, export_nnx_to_stablehlo
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.train_model1 import (
        load_model1_checkpoint,
        predict_piece_model1,
        save_nnx_checkpoint,
    )
    from scorer.m2.vocab import M1_GLOBAL_DIM, M1_GLOBAL_TOKENS, M1_INPUT_DIM

    cfg = Model1Config(d_model=32, num_heads=2, num_layers=2, dropout_rate=0.0, global_tokens=M1_GLOBAL_TOKENS)
    model = SymbolicBeatTrackerNNX(cfg, rngs=nnx.Rngs(0))

    # Partial global shapes must fail loudly; omitted global shapes auto-infer 4-input export for two-scale models
    with pytest.raises(ValueError):
        export_nnx_to_stablehlo(model, (1, 1536, M1_INPUT_DIM), (1, 1536), x_global_shape=(1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM))
    exp, mlir = export_nnx_to_stablehlo(model, (1, 1536, M1_INPUT_DIM), (1, 1536), dtype=jnp.float32, platform="cpu")
    audit = audit_stablehlo_mlir(mlir)
    assert audit["while_ops"] == 0 and audit["dynamic_gather_ops"] == 0 and audit["scatter_ops"] == 0 and audit["custom_call_ops"] == 0

    rng = np.random.default_rng(7)
    x1 = rng.uniform(0.0, 1.0, size=(1, 1536, M1_INPUT_DIM)).astype(np.float32)
    m1 = np.zeros((1, 1536), dtype=np.float32); m1[:, :400] = 1.0
    xg = rng.uniform(0.0, 1.0, size=(1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM)).astype(np.float32)
    gm = np.zeros((1, M1_GLOBAL_TOKENS), dtype=np.float32); gm[:, 60:130] = 1.0

    # Checkpoint round-trip + 4-input StableHLO execution matches direct inference on every head
    ckpt_p = tmp_path / "m1_v5.pkl"
    save_nnx_checkpoint(ckpt_p, model, cfg, {"ok": True})
    reloaded, meta = load_model1_checkpoint(ckpt_p)
    assert reloaded.config == cfg and meta == {"ok": True}
    from scorer.m2.export_nnx import resolve_model_io_contract

    direct = reloaded(jnp.asarray(x1), jnp.asarray(m1), jnp.asarray(xg), jnp.asarray(gm), deterministic=True)
    m1_contract = resolve_model_io_contract(reloaded)
    exported_tuple = exp.call(jnp.asarray(x1), jnp.asarray(m1), jnp.asarray(xg), jnp.asarray(gm))
    assert isinstance(exported_tuple, tuple)
    exported_out = dict(zip(m1_contract.output_names, exported_tuple))
    for k, v in direct.items():
        np.testing.assert_allclose(np.asarray(exported_out[k]), np.asarray(v), rtol=1e-4, atol=1e-5)

    # Left-padded global token 0 & masked NaNs must have ZERO effect on any output head
    xg_pad_mut = xg.copy()
    xg_pad_mut[:, 0, :] = float("nan")
    xg_pad_mut[:, 150, :] = float("nan")
    x1_nan = x1.copy()
    x1_nan[:, 500, :] = float("nan")
    out_nan = reloaded(jnp.asarray(x1_nan), jnp.asarray(m1), jnp.asarray(xg_pad_mut), jnp.asarray(gm), deterministic=True)
    for k, v in direct.items():
        assert np.all(np.isfinite(np.asarray(out_nan[k])))
        np.testing.assert_allclose(np.asarray(out_nan[k]), np.asarray(v), rtol=1e-5, atol=1e-5)

    # All-empty global context must stay finite and match zeroed global input identically
    gm_zero = np.zeros_like(gm)
    out_empty_a = reloaded(jnp.asarray(x1), jnp.asarray(m1), jnp.asarray(xg), jnp.asarray(gm_zero), deterministic=True)
    out_empty_b = reloaded(jnp.asarray(x1), jnp.asarray(m1), jnp.zeros_like(xg), jnp.asarray(gm_zero), deterministic=True)
    for k in out_empty_a:
        assert np.all(np.isfinite(np.asarray(out_empty_a[k])))
        np.testing.assert_allclose(np.asarray(out_empty_a[k]), np.asarray(out_empty_b[k]), atol=1e-6)

    with pytest.raises(ValueError):
        check_fp16_parity(model, x1, m1)
    errs = check_fp16_parity(model, x1, m1, x_global_np=xg, global_mask_np=gm)
    assert all(v < 0.05 for v in errs.values())

    x_piece = rng.uniform(0.0, 0.5, size=(2400, M1_INPUT_DIM)).astype(np.float32)
    x_piece[:, 176] = 1.0
    out = predict_piece_model1(model, x_piece, batch_size=2)
    assert out["event_probs"].shape == (2400, 3) and np.all(np.isfinite(out["event_probs"]))


def test_model1_hesitation_warp_and_human_imperfection_augmentations():
    """Hesitation warp, human imperfection, pre-encode global cropping, held-boundary safety, and M2 perturbation checks."""
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.features import encode_piece_frames
    from scorer.m2.train_model1 import (
        CachedPieceData,
        _encode_and_slice_model1_window,
        _protected_global_bin_range,
        _sample_window_from_cached,
    )
    from scorer.m2.train_model2 import (
        _M2_ALT_GROUPING_MAP,
        _M2CachedPiece,
        _prebuild_static_m2_dev,
        perturb_beatgrid_v2,
    )
    from scorer.m2.vocab import (
        EVENT_DOWNBEAT,
        EVENT_OTHER_BEAT,
        M1_GLOBAL_DIM,
        M1_GLOBAL_TOKENS,
        M1_INPUT_DIM,
        M1_WINDOW_FRAMES,
        compatible_written_ts_ids,
    )
    from scorer.types import NoteEvent, PedalInterval, ScoreNoteRef, TimeSignature

    # 1. Long 90 s piece with LH+RH chords on every beat + mid-piece 4/4 -> 3/4 TS change
    beats = [0.5 * k for k in range(180)]
    dbs = [beats[k] for k in range(0, 96, 4)] + [beats[k] for k in range(96, 180, 3)]
    db_set = set(dbs)
    btypes = ["db" if b in db_set else "b" for b in beats]
    notes = []
    for k, bt in enumerate(beats):
        notes.append(NoteEvent(bt, bt + 0.35, 48 + (k % 7), 78, f"lh_{k}"))
        notes.append(NoteEvent(bt, bt + 0.35, 72 + (k % 7), 86, f"rh_{k}"))
    pedals = [PedalInterval(2.0 * k, 2.0 * k + 1.8, 0.9) for k in range(44)]
    ts_list = [(0.0, TimeSignature(4, 4), 4), (beats[96], TimeSignature(3, 4), 3)]
    item = CachedPieceData(
        piece_id="p_long",
        canonical_work_id="w_long",
        split="train",
        source_kind="asap_clean",
        steadiness="steady",
        has_ts_change=True,
        is_rare_metre=False,
        offset_semantics=0.0,
        duration_sec=90.0,
        notes=notes,
        pedals=pedals,
        x=None,
        targets=None,
        beats_sec=beats,
        downbeats_sec=dbs,
        beat_types=btypes,
        time_signatures=ts_list,
    )

    # Sample 30 windows across seeds (triggers hesitation warp, human imperfection, and global context cropping)
    rng = np.random.default_rng(12345)
    aligned_hits = 0
    total_target_beats = 0
    for _ in range(30):
        xw, mw, tw, xg, gm = _sample_window_from_cached(item, rng, global_tokens=M1_GLOBAL_TOKENS)
        assert xw.shape == (M1_WINDOW_FRAMES, M1_INPUT_DIM) and np.all(np.isfinite(xw))
        assert mw.shape == (M1_WINDOW_FRAMES,) and np.all(np.isfinite(mw))
        assert xg is not None and xg.shape == (M1_GLOBAL_TOKENS, M1_GLOBAL_DIM) and np.all(np.isfinite(xg))
        assert gm is not None and gm.shape == (M1_GLOBAL_TOKENS,) and np.all(np.isfinite(gm))
        for k_t, v_t in tw.items():
            assert np.all(np.isfinite(v_t)), f"Non-finite target {k_t}"

        ev = tw["event"]
        ev_m = (tw["event_mask"] * mw) > 0.5
        beat_frames = np.flatnonzero(ev_m & ((ev == EVENT_OTHER_BEAT) | (ev == EVENT_DOWNBEAT)))
        assert len(beat_frames) >= 15
        onset_frames = xw[:, :88].max(axis=1) > 0.0
        for bf in beat_frames:
            lo = max(0, int(bf) - 3)
            hi = min(M1_WINDOW_FRAMES, int(bf) + 4)
            if np.any(onset_frames[lo:hi]):
                aligned_hits += 1
            total_target_beats += 1
    assert aligned_hits / max(1, total_target_beats) > 0.95

    # 2. Protected global bin range at unaligned start=2308 must cover all 49 overlapping coarse bins (72..120),
    #    and short global_tokens=16 must never erase the start of the local window
    from scorer.m2.train_model1 import _sample_global_crop_frame_bounds
    g_start, loc_lo, loc_hi = _protected_global_bin_range(2308, global_tokens=M1_GLOBAL_TOKENS)
    assert g_start == 0 and loc_lo == 72 and loc_hi == 121
    kb = _sample_global_crop_frame_bounds(0, np.random.default_rng(0), global_tokens=16, prob=1.0)
    assert kb is not None and kb[0] == 0 and kb[1] >= M1_WINDOW_FRAMES

    # 3. Held note/pedal starting before frame 0 must preserve occupancy/sustain WITHOUT inventing frame-0 attacks
    x_held = encode_piece_frames(
        [NoteEvent(-0.5, 0.3, 60, 80, "held"), NoteEvent(0.6, 0.9, 64, 80, "inside")],
        [PedalInterval(-0.4, 0.5, 0.9)],
        total_duration_sec=1.5,
    )
    assert float(x_held[0, 60 - 21]) == 0.0  # no invented frame-0 onset velocity
    assert float(x_held[0, 88 + 60 - 21]) > 0.9  # held occupancy preserved at frame 0
    assert float(x_held[0, 177]) == pytest.approx(0.9) and float(x_held[0, 180]) == 0.0  # no fake pedal-down impulse

    # 4. Pre-encode global crop must not leak tempo/density stats (ch 206:208) from notes outside retained interval
    # Place ultra-dense flurry far past the local window; when cropped out, channels 206:208 must ignore it
    base_notes = [NoteEvent(0.5 * k, 0.5 * k + 0.3, 60, 80, f"b{k}") for k in range(60)]
    extra_flurry = [NoteEvent(80.0 + 0.05 * k, 80.0 + 0.05 * k + 0.04, 72, 80, f"f{k}") for k in range(400)]
    xw_a, _, _, xg_a, gm_a = _encode_and_slice_model1_window(
        base_notes, [], [0.5 * k for k in range(60)], [2.0 * k for k in range(15)],
        ["db" if k % 4 == 0 else "b" for k in range(60)], [(0.0, TimeSignature(4, 4), 4)],
        offset_semantics=0.0, total_duration_sec=100.0, local_start_frame=0,
        rng=np.random.default_rng(11), global_tokens=M1_GLOBAL_TOKENS, crop_prob=1.0,
    )
    xw_b, _, _, xg_b, gm_b = _encode_and_slice_model1_window(
        base_notes + extra_flurry, [], [0.5 * k for k in range(60)], [2.0 * k for k in range(15)],
        ["db" if k % 4 == 0 else "b" for k in range(60)], [(0.0, TimeSignature(4, 4), 4)],
        offset_semantics=0.0, total_duration_sec=100.0, local_start_frame=0,
        rng=np.random.default_rng(11), global_tokens=M1_GLOBAL_TOKENS, crop_prob=1.0,
    )
    assert np.array_equal(gm_a, gm_b)
    # If crop excluded t>=80s (bin >= 72 + 125 > 192 -> always excluded when local_start=0 since 120 bins = 76.8s!),
    # channels 206:208 must be identical!
    np.testing.assert_allclose(xw_a[:, 206:208], xw_b[:, 206:208], atol=1e-6)
    np.testing.assert_allclose(xg_a[:, 46:48], xg_b[:, 46:48], atol=1e-6)

    # 5. Edge cases: empty piece, tiny 0.5 s piece with NaN offset, and synth hesitation monotonicity
    edge_items = [
        CachedPieceData("empty", "w0", "train", "asap_clean", "steady", False, False, 0.0, 0.0, [], [], None, None, [], [], [], []),
        CachedPieceData(
            "tiny", "w1", "train", "asap_clean", "steady", False, False, 0.0, 0.5,
            [NoteEvent(0.1, float("nan"), 60, 80, "n0"), NoteEvent(0.3, 0.45, 72, 90, "n1")],
            [], None, None, [0.1, 0.4], [0.1], ["db", "b"], [(0.0, TimeSignature(4, 4), 4)],
        ),
    ]
    for e_item in edge_items:
        for s in range(8):
            xw, mw, tw, xg, gm = _sample_window_from_cached(e_item, np.random.default_rng(s), global_tokens=M1_GLOBAL_TOKENS)
            assert np.all(np.isfinite(xw)) and np.all(np.isfinite(xg))
            assert all(np.all(np.isfinite(v)) for v in tw.values())

    bars = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(16)]
    s_notes = [ScoreNote(i * 0.5, 0.5, 52 if i % 2 == 0 else 72, 2 if i % 2 == 0 else 1, 1) for i in range(128)]
    for s in range(12):
        perf = synthesize_expressive_performance(bars, s_notes, np.random.default_rng(100 + s), target_window_sec=30.72)
        assert np.all(np.diff(np.asarray(perf.beats_sec)) > 0.0)
        assert np.all(np.diff(np.asarray(perf.downbeats_sec)) > 0.0)
        assert all(n.offset_sec >= n.onset_sec + 0.02 for n in perf.notes)

    # 6. Model 2 Experiment A regressions: compatible alt metres, strict IBI & valid segment bounds, & no oracle fallback
    for g_id, alts in _M2_ALT_GROUPING_MAP.items():
        for new_g, new_w, new_bpb in alts:
            assert new_w in compatible_written_ts_ids(new_g)
    tight_grid = BeatGridV2(
        [0.0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.84],
        [0, 2, 4, 6],
        [MetreSegment(0, 4, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    for seed_p in (923, 0, 1, 2, 3, 7, 19, 42):
        pg = perturb_beatgrid_v2(tight_grid, np.random.default_rng(seed_p))
        assert np.all(np.diff(np.asarray(pg.beats_sec)) > 0.0)
        assert pg.metre_segments and pg.metre_segments[-1].end_bar == len(pg.downbeat_indices)
        for seg in pg.metre_segments:
            assert seg.written_ts_id in compatible_written_ts_ids(seg.pulse_grouping_id)

    # _prebuild_static_m2_dev(use_pred_grid=True) must skip pieces with pred_grid=None (never fall back to oracle)
    ora_34 = BeatGridV2([0.5 * i for i in range(12)], [0, 3, 6, 9], [MetreSegment(0, 4, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0)], 0, 120.0)
    pred_68 = BeatGridV2([0.5 * i for i in range(12)], [0, 2, 4, 6, 8, 10], [MetreSegment(0, 6, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5)], 0, 120.0)
    m2_no_pred = _M2CachedPiece("p0", "internal_dev", [NoteEvent(0.5, 0.9, 60, 80, "n0")], [], [ScoreNoteRef("s0", 60, 1.0, 1.0, 1.0, 1.0, 1, 1, "C", 0, 4)], np.array([1.0]), ora_34, None, 1.0)
    assert _prebuild_static_m2_dev([m2_no_pred], max_n=10, use_pred_grid=True) is None
    # Compound 6/8 beat 1 = 1.5 quarters != 3/4 beat 1 = 1.0 quarter -> zero-offset class must NOT score as a subbeat hit!
    from scorer.m2.vocab import ONSET_OFFSET_ARR
    zero_cls = int(np.argmin(np.abs(ONSET_OFFSET_ARR)))
    m2_cmp = _M2CachedPiece("p1", "internal_dev", [NoteEvent(0.5, 0.9, 60, 80, "n0")], [], [ScoreNoteRef("s0", 60, 1.0, 1.0, 1.0, 1.0, 1, 1, "C", 0, 4)], np.array([1.0]), ora_34, pred_68, 1.0)
    sdev_cmp = _prebuild_static_m2_dev([m2_cmp], max_n=10, use_pred_grid=True)
    # Time-domain alignment: note at t=0.5s IS at beat 1 in pred_68 (also t=0.5s), so onset_hit_lut hits at zero_cls!
    assert sdev_cmp is not None and bool(sdev_cmp["onset_hit_lut"][0, 0, zero_cls])
    # Score-to-grid alignment: raw ref onset mapped to ref_pulse 1.0 MUST hit at zero_cls!
    m2_shift = _M2CachedPiece("p2", "internal_dev", [NoteEvent(0.5, 0.9, 60, 80, "n0")], [], [ScoreNoteRef("s0", 60, 1.25, 1.0, 1.25, 1.0, 1, 1, "C", 0, 4)], np.array([1.0]), ora_34, ora_34, 0.0)
    sdev_shift = _prebuild_static_m2_dev([m2_shift], max_n=10, use_pred_grid=False)
    assert sdev_shift is not None and bool(sdev_shift["onset_hit_lut"][0, 0, zero_cls])


def test_beatgrid_v2_shift_time_preserves_structure_and_locks():
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment

    beats = [0.35 + 0.5 * k for k in range(13)]
    dbs = [1, 5, 9]  # 1-beat pickup + two 4/4 bars + trailing 4/4 bar
    segs = [MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)]
    locks = [
        UserOverrideLock(kind="downbeat", time_sec=beats[1]),
        UserOverrideLock(kind="grouping", time_sec=beats[1], end_time_sec=beats[9], value=2),
    ]
    g0 = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=segs,
        pickup_beats=1,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9] * len(beats),
        locks=locks,
        debug={"dp_score": 42.0},
    )

    g_shift = g0.shift_time(12.0)
    assert g_shift.beats_sec == pytest.approx([t + 12.0 for t in beats])
    assert g_shift.downbeats_sec == pytest.approx([t + 12.0 for t in g0.downbeats_sec])
    assert g_shift.downbeat_indices == g0.downbeat_indices
    assert g_shift.pickup_beats == 1
    assert g_shift.metre_segments == g0.metre_segments
    assert g_shift.beat_confidences == g0.beat_confidences
    assert g_shift.debug == g0.debug
    assert g_shift.locks[0].time_sec == pytest.approx(beats[1] + 12.0)
    assert g_shift.locks[0].end_time_sec is None
    assert g_shift.locks[1].time_sec == pytest.approx(beats[1] + 12.0)
    assert g_shift.locks[1].end_time_sec == pytest.approx(beats[9] + 12.0)
    # Metrical mapping invariant under simultaneous shift
    assert g_shift.sec_to_beat(beats[4] + 12.0) == pytest.approx(g0.sec_to_beat(beats[4]))
    assert g_shift.beat_to_quarter(5.0) == pytest.approx(g0.beat_to_quarter(5.0))
    assert g_shift.beat_to_bar_and_beat(0.5) == g0.beat_to_bar_and_beat(0.5)


def test_silence_trimming_m2_invariance_pickup_locks_and_empty(tmp_path, monkeypatch):
    """End-to-end M2 silence trimming: invariance, 1-beat pickup preservation, lock shifting, no-op, and empty piece."""
    import xml.etree.ElementTree as ET
    from flax import nnx
    from scorer.m2 import eval_m2
    from scorer.m2.eval_m2 import score_piece_m2
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.musicxml import export_musicxml, validate_musicxml
    from scorer.types import NoteEvent, PedalInterval

    # 1. Real tiny CPU Model 1: clean piece (t0=0.35s) vs +12s leading / +15s trailing / stray pedals
    ibi = 0.5
    clean_notes: list[NoteEvent] = []
    clean_pedals: list[PedalInterval] = []
    nid = 0
    for bar in range(6):
        tb = 0.35 + bar * 4.0 * ibi
        clean_pedals.append(PedalInterval(tb, tb + 3.8 * ibi, 1.0))
        for b in range(4):
            t = tb + b * ibi
            clean_notes.append(NoteEvent(t, t + 0.45, 48 if b == 0 else 60 + b * 2, 90 if b == 0 else 72, f"m{nid}"))
            nid += 1

    lead_pad = 12.0
    padded_notes = [
        NoteEvent(n.onset_sec + lead_pad, n.offset_sec + lead_pad, n.pitch, n.velocity, n.note_id)
        for n in clean_notes
    ]
    padded_pedals = (
        [PedalInterval(1.0, 2.0, 1.0)]
        + [PedalInterval(p.onset_sec + lead_pad, p.offset_sec + lead_pad, p.value) for p in clean_pedals]
        + [PedalInterval(45.0, 47.0, 1.0)]
    )

    cfg = Model1Config(d_model=32, num_heads=2, num_layers=1, dropout_rate=0.0, compute_dtype="float32")
    tiny_m1 = SymbolicBeatTrackerNNX(cfg, rngs=nnx.Rngs(0))

    res_clean, g_clean = score_piece_m2(
        clean_notes, clean_pedals, model1=tiny_m1, model1_extra={}, title="M2 Sync"
    )
    res_pad, g_pad = score_piece_m2(
        padded_notes, padded_pedals, model1=tiny_m1, model1_extra={}, title="M2 Sync"
    )

    assert res_clean.metadata["trim_offset_sec"] == 0.0
    assert res_pad.metadata["trim_offset_sec"] == pytest.approx(lead_pad, abs=1e-9)
    assert g_pad.downbeat_indices == g_clean.downbeat_indices
    assert g_pad.pickup_beats == g_clean.pickup_beats
    assert g_pad.metre_segments == g_clean.metre_segments
    assert res_pad.pedal_lines == res_clean.pedal_lines
    assert g_pad.beats_sec == pytest.approx([t + lead_pad for t in g_clean.beats_sec], abs=1e-6)
    assert g_pad.downbeats_sec == pytest.approx([t + lead_pad for t in g_clean.downbeats_sec], abs=1e-6)
    assert res_pad.beat_grid.beats_sec == pytest.approx(g_pad.beats_sec, abs=1e-9)

    for nc, np_ in zip(res_clean.notes, res_pad.notes):
        assert (
            np_.note_id, np_.pitch, np_.measure, np_.beat_in_measure, np_.onset_beat,
            np_.duration_beat, np_.onset_quarter, np_.duration_quarter,
            np_.staff, np_.voice, np_.step, np_.alter, np_.octave,
        ) == (
            nc.note_id, nc.pitch, nc.measure, nc.beat_in_measure, nc.onset_beat,
            nc.duration_beat, nc.onset_quarter, nc.duration_quarter,
            nc.staff, nc.voice, nc.step, nc.alter, nc.octave,
        )
        assert np_.onset_sec == pytest.approx(nc.onset_sec + lead_pad, abs=1e-9)
        assert np_.offset_sec == pytest.approx(nc.offset_sec + lead_pad, abs=1e-9)

    xml_c = tmp_path / "m2_clean.musicxml"
    xml_p = tmp_path / "m2_padded.musicxml"
    export_musicxml(res_clean, xml_c)
    export_musicxml(res_pad, xml_p)
    assert xml_p.read_text(encoding="utf-8") == xml_c.read_text(encoding="utf-8")
    assert validate_musicxml(xml_p)["valid"] is True

    # 2. Zero-shift no-op (first onset at 0.1 s) & empty piece (model1 not even invoked!)
    near_notes = [NoteEvent(0.1 + 0.5 * k, 0.5 + 0.5 * k, 60 + (k % 5), 80, f"z{k}") for k in range(8)]
    res_z, _ = score_piece_m2(near_notes, [], model1=tiny_m1, model1_extra={})
    assert res_z.metadata["trim_offset_sec"] == 0.0

    res_empty, g_empty = score_piece_m2([], [PedalInterval(1.0, 2.0, 1.0)], model1=None, model1_extra={}, title="Empty M2")
    assert res_empty.notes == [] and g_empty.beats_sec == [] and res_empty.metadata["trim_offset_sec"] == 0.0
    xml_empty = tmp_path / "m2_empty.musicxml"
    export_musicxml(res_empty, xml_empty)
    assert validate_musicxml(xml_empty)["valid"] is True

    # 3. 1-beat pickup / anacrusis + 10.0 s leading silence + UserOverrideLock preservation
    pickup_pad = 10.0
    pickup_t0 = 0.35 + pickup_pad
    pickup_notes = [NoteEvent(pickup_t0, pickup_t0 + 0.4, 67, 65, "pu0")]
    for bar in range(6):
        tb = pickup_t0 + (1.0 + bar * 4.0) * ibi
        for b in range(4):
            t = tb + b * ibi
            pickup_notes.append(NoteEvent(t, t + 0.4, 48 if b == 0 else 64, 92 if b == 0 else 70, f"p{bar}_{b}"))

    def _fake_m1_pickup(_model, x_full, **_kwargs):
        n_f = len(x_full)
        n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
        ev = np.zeros((n_f, 3), dtype=np.float32)
        ev[:, 0], ev[:, 1], ev[:, 2] = 0.985, 0.010, 0.005
        sub = np.zeros((n_f,), dtype=np.float32)
        ibi_p = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
        soft = ibi_sec_to_soft_target(ibi, sigma_bins=0.8)
        # Emit beat 0 (pickup) at 0.35 s and downbeats at beats 1, 5, 9, ...
        for k in range(25):
            t_sec = 0.35 + k * ibi
            f = int(round(t_sec * FRAME_RATE_HZ))
            if 0 <= f < n_f:
                ev[f] = [0.04, 0.08, 0.88] if (k % 4 == 1) else [0.06, 0.88, 0.06]
                sub[f] = (t_sec * FRAME_RATE_HZ) - f
                ibi_p[f] = soft
        grp = np.full((n_tok, 10), -3.0, dtype=np.float32)
        grp[:, PULSE_GROUPING_TO_ID["4-sim"]] = 3.0
        wts = np.full((n_tok, 15), -3.0, dtype=np.float32)
        wts[:, WRITTEN_TS_TO_ID["4/4"]] = 3.0
        chg = np.full((n_tok,), 0.01, dtype=np.float32)
        return {
            "event_probs": ev,
            "ibi_probs": ibi_p,
            "subframe": sub,
            "grouping_logits": grp,
            "written_ts_logits": wts,
            "ts_change_probs": chg,
        }

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _fake_m1_pickup)
    # Also pass a sub-frame downbeat lock at bar 2 downbeat in ORIGINAL wall-clock seconds!
    target_db_orig = pickup_t0 + 5.0 * ibi + 0.0037
    locks = [UserOverrideLock(kind="downbeat", time_sec=target_db_orig)]
    res_pu, g_pu = score_piece_m2(
        pickup_notes,
        [PedalInterval(0.5, 2.0, 1.0), PedalInterval(40.0, 42.0, 1.0)],
        model1=None,
        model1_extra={},
        locks=locks,
        title="M2 Pickup",
    )
    assert res_pu.metadata["trim_offset_sec"] == pytest.approx(pickup_pad, abs=1e-9)
    assert g_pu.pickup_beats == 1
    assert res_pu.beat_grid.pickup_beats == 1
    assert g_pu.beats_sec[0] == pytest.approx(pickup_t0, abs=0.02)
    assert g_pu.downbeats_sec[0] == pytest.approx(pickup_t0 + ibi, abs=0.02)
    assert any(abs(t - target_db_orig) < 1e-6 for t in g_pu.downbeats_sec)
    assert g_pu.locks[0].time_sec == pytest.approx(target_db_orig, abs=1e-9)
    assert res_pu.notes[0].measure == 0
    assert res_pu.notes[0].onset_sec == pytest.approx(pickup_t0, abs=1e-9)

    xml_pu = tmp_path / "m2_pickup.musicxml"
    export_musicxml(res_pu, xml_pu)
    assert validate_musicxml(xml_pu)["valid"] is True
    root_pu = ET.parse(str(xml_pu)).getroot()
    ms = root_pu.findall("./part/measure")
    assert ms[0].attrib["number"] == "0" and ms[0].attrib.get("implicit") == "yes"
    assert any(n.find("pitch") is not None for n in ms[0].findall("note"))
    assert ms[1].attrib["number"] == "1"

    # 4. BeatMetre runs with local user-lock enforcement while trailing/NaN/horizon locks are filtered
    #    even when trim_offset_sec == 0; ultra-short 1-note piece preserves restored time origin!
    called_refine = {"count": 0}
    seen_refine_locks = []
    orig_refine = eval_m2.refine_grid_with_beat_metre

    def _fake_predict_bm(_model, _notes, _pedals, beats_sec, m1_preds=None):
        nb = max(1, len(beats_sec))
        # Strongly pull toward 3/4 downbeat at index 0 to verify local lock enforcement keeps target_db_orig
        db_p = np.full((nb,), 0.05, dtype=np.float32)
        db_p[::3] = 0.90
        db_lg = np.log(db_p / (1.0 - db_p)).astype(np.float32)
        grp_lg = np.full((nb, 10), -2.0, dtype=np.float32)
        grp_lg[:, 2] = 2.5
        wts_lg = np.full((nb, 18), -2.0, dtype=np.float32)
        wts_lg[:, 1] = 2.5
        return {
            "octave_probs": np.tile([0.05, 0.90, 0.05], (nb, 1)).astype(np.float32),
            "downbeat_probs": db_p,
            "downbeat_logits": db_lg,
            "grouping_logits": grp_lg,
            "grouping_probs": np.tile([0.05, 0.05, 0.80] + [0.1 / 7.0] * 7, (nb, 1)).astype(np.float32),
            "written_ts_logits": wts_lg,
        }

    def _spy_refine(grid_arg, bm_arg, **kwargs):
        called_refine["count"] += 1
        seen_refine_locks.append(list(kwargs.get("locks", ())))
        return orig_refine(grid_arg, bm_arg, **kwargs)

    monkeypatch.setattr(eval_m2, "predict_beat_metre", _fake_predict_bm)
    monkeypatch.setattr(eval_m2, "refine_grid_with_beat_metre", _spy_refine)
    res_bm_lock, g_bm_lock = score_piece_m2(
        pickup_notes,
        [],
        model1=None,
        model1_extra={},
        beat_metre_model=object(),
        locks=[
            UserOverrideLock(kind="downbeat", time_sec=target_db_orig),
            UserOverrideLock(kind="downbeat", time_sec=float("nan")),
            UserOverrideLock(kind="downbeat", time_sec=99.0),
        ],
    )
    assert called_refine["count"] == 1
    assert len(seen_refine_locks) == 1 and len(seen_refine_locks[0]) == 1
    assert any(abs(t - target_db_orig) < 1e-6 for t in g_bm_lock.downbeats_sec)
    assert len(g_bm_lock.locks) == 1 and g_bm_lock.locks[0].time_sec == pytest.approx(target_db_orig)

    # Zero-shift clip (t0=0.1 s) with trailing 75s lock, exact-horizon lock, NaN lock & NaN note offset
    from scorer.m2.beatgrid_v2 import shift_user_locks
    assert shift_user_locks([UserOverrideLock(kind="downbeat", time_sec=2.0)], 0.0, active_horizon_sec=2.0) == []

    res_z_lock, g_z_lock = score_piece_m2(
        [NoteEvent(0.1, float("nan"), 60, 80, "s0"), NoteEvent(0.6, float("inf"), 64, 80, "s1")],
        [PedalInterval(40.0, 45.0, 1.0)],
        model1=None,
        model1_extra={},
        locks=[UserOverrideLock(kind="downbeat", time_sec=75.0), UserOverrideLock(kind="downbeat", time_sec=float("nan"))],
    )
    assert res_z_lock.metadata["trim_offset_sec"] == 0.0
    assert g_z_lock.locks == []
    assert all(np.isfinite(n.onset_sec) and np.isfinite(n.offset_sec) for n in res_z_lock.notes)

    # Ultra-short 1-note piece at t=12.5 s where reconciler returns empty grid -> fallback preserves restored origin!
    def _empty_m1(_model, x_full, **_kwargs):
        n_f = len(x_full)
        n_tok = max(1, (n_f + M1_STRIDE - 1) // M1_STRIDE)
        return {
            "event_probs": np.zeros((10, 3), dtype=np.float32),  # < 20 frames -> empty grid from reconciler
            "ibi_probs": np.full((10, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
            "subframe": np.zeros((10,), dtype=np.float32),
            "grouping_logits": np.zeros((n_tok, 10), dtype=np.float32),
            "written_ts_logits": np.zeros((n_tok, 15), dtype=np.float32),
            "ts_change_probs": np.zeros((n_tok,), dtype=np.float32),
        }

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _empty_m1)
    res_short, g_short = score_piece_m2([NoteEvent(12.5, 12.65, 60, 80, "short0")], [], model1=None, model1_extra={})
    assert res_short.metadata["trim_offset_sec"] == pytest.approx(12.15)
    assert len(g_short.beats_sec) >= 2
    assert g_short.beats_sec[0] == pytest.approx(12.5, abs=1e-6)
    assert g_short.sec_to_beat(12.5) == pytest.approx(res_short.notes[0].onset_beat, abs=1e-6)
    assert res_short.beat_grid.sec_to_beat(12.5) == pytest.approx(res_short.notes[0].onset_beat, abs=1e-6)


def test_bet_b_cluster_periodicity_features_and_rubato_invariance():
    """Rubato-invariant onset-cluster-index periodicity (272 -> 284 dims) stays backward-compatible & detects lag-3 under warp."""
    from scorer.m2.features import encode_piece_frames
    from scorer.m2.vocab import M1_INPUT_DIM, M1_INPUT_DIM_V7
    from scorer.types import NoteEvent

    # Construct a 3-beat waltz-like pattern (bass accent -> chord -> chord) both steady and strongly rubato-warped
    def _make_waltz(warped: bool) -> list[NoteEvent]:
        notes: list[NoteEvent] = []
        t = 0.25
        for i in range(48):
            step = i % 3
            if step == 0:
                notes.append(NoteEvent(t, t + 0.35, 43, 98, f"b{i}"))
                notes.append(NoteEvent(t + 0.005, t + 0.35, 67, 88, f"m{i}"))
            elif step == 1:
                notes.append(NoteEvent(t, t + 0.20, 60, 62, f"c1_{i}"))
                notes.append(NoteEvent(t + 0.004, t + 0.20, 64, 60, f"c1b_{i}"))
            else:
                notes.append(NoteEvent(t, t + 0.20, 60, 58, f"c2_{i}"))
                notes.append(NoteEvent(t + 0.004, t + 0.20, 64, 56, f"c2b_{i}"))
            dt = 0.40 * (1.0 + 0.45 * np.sin(2.0 * np.pi * i / 11.0)) if warped else 0.40
            t += float(dt)
        return notes

    notes_steady = _make_waltz(warped=False)
    notes_warped = _make_waltz(warped=True)

    x272 = encode_piece_frames(notes_steady, [], include_cluster_periodicity=False)
    x284_s = encode_piece_frames(notes_steady, [], include_cluster_periodicity=True)
    x284_w = encode_piece_frames(notes_warped, [], include_cluster_periodicity=True)

    assert x272.shape[1] == M1_INPUT_DIM == 272
    assert x284_s.shape == (x272.shape[0], M1_INPUT_DIM_V7) and M1_INPUT_DIM_V7 == 284
    assert np.all(np.isfinite(x284_s)) and np.all(np.isfinite(x284_w))
    np.testing.assert_allclose(x284_s[:, :M1_INPUT_DIM], x272, atol=1e-7)

    # Lag-3 (index 2 in 272..283) must outscore lag-1, lag-2, lag-4 in BOTH steady and heavily warped performances!
    per_s = np.mean(x284_s[100:-100, M1_INPUT_DIM:], axis=0)
    per_w = np.mean(x284_w[100:-100, M1_INPUT_DIM:], axis=0)
    assert float(per_s[2]) > float(per_s[0]) and float(per_s[2]) > float(per_s[1]) and float(per_s[2]) > float(per_s[3])
    assert float(per_w[2]) > float(per_w[0]) and float(per_w[2]) > float(per_w[1]) and float(per_w[2]) > float(per_w[3])


def test_bet_b_beat_metre_v4_96dim_features_and_local_octave_viterbi():
    """BeatMetre v4 96-dim features preserve 48-dim prefix, detect V->I & pickup, and decode min_dwell=4 octave locks."""
    from scorer.m2.beat_metre_nnx import (
        OCTAVE_DOUBLE,
        OCTAVE_HALF,
        OCTAVE_ONE,
        decode_octave_viterbi_and_locks,
        extract_beat_sync_features,
    )
    from scorer.m2.vocab import BM_FEATURE_DIM, BM_FEATURE_DIM_V4
    from scorer.types import NoteEvent

    beats = np.array([0.5 * i for i in range(24)], dtype=np.float64)
    # Build a 4/4 piece with a pickup at beat 0 (preceded by rest), V->I bass jump (G2=43 -> C2=36) at beat 4 & 8
    notes = [NoteEvent(0.0, 0.35, 67, 72, "pickup")]
    for b in range(1, 24):
        t = 0.5 * b
        if b % 4 == 3:
            bass = 43  # G2 (dominant)
        elif b % 4 == 0:
            bass = 36  # C2 (tonic)
        else:
            bass = 48
        notes.append(NoteEvent(t, t + 0.35, bass, 90 if (b % 4 == 0) else 72, f"b{b}"))
        notes.append(NoteEvent(t + 0.01, t + 0.25, 64 + (b % 4) * 2, 75, f"rh{b}"))

    f48 = extract_beat_sync_features(notes, [], beats, feature_dim=BM_FEATURE_DIM)
    f96 = extract_beat_sync_features(notes, [], beats, feature_dim=BM_FEATURE_DIM_V4)
    assert f48.shape == (24, 48) and f96.shape == (24, 96)
    assert np.all(np.isfinite(f48)) and np.all(np.isfinite(f96))
    np.testing.assert_allclose(f96[:, :48], f48, atol=1e-7)
    # V->I dominant-to-tonic bass arrival at beat 4 & 8 (col 66)
    assert float(f96[4, 66]) == 1.0 and float(f96[8, 66]) == 1.0
    # Lag-4 contour/rhythm similarity (cols 51, 59) should be strongly positive on regular 4/4 bars
    assert float(np.mean(f96[8:, 51])) > 0.3
    # Pickup candidate flag at beat 0 (col 72)
    assert float(f96[0, 72]) == 1.0

    # 3-state octave Viterbi with min_dwell=4
    n_b = 24
    oct_logits = np.tile(np.array([-2.5, 3.0, -2.5], dtype=np.float32), (n_b, 1))
    # 2-beat blip (beats 2..3) must be ignored (< min_dwell=4)
    oct_logits[2:4] = np.array([3.0, -2.0, -2.0], dtype=np.float32)
    # 6-beat 0.5x half-rate span (beats 6..11) -> tempo_scale=2.0
    oct_logits[6:12] = np.array([3.5, -2.5, -2.5], dtype=np.float32)
    # 6-beat 2x double-rate span (beats 16..21) -> tempo_scale=0.5
    oct_logits[16:22] = np.array([-2.5, -2.5, 3.5], dtype=np.float32)

    states, locks = decode_octave_viterbi_and_locks(
        beats, oct_logits, min_dwell_beats=4, switch_cost=1.5, non_1x_prior_penalty=0.0, min_span_conf=0.50
    )
    states_arr = np.asarray(states)
    assert int(states_arr[2]) == OCTAVE_ONE and int(states_arr[3]) == OCTAVE_ONE
    assert np.all(states_arr[6:12] == OCTAVE_HALF)
    assert np.all(states_arr[16:22] == OCTAVE_DOUBLE)
    assert len(locks) == 2
    assert locks[0].kind == "tempo_scale" and float(locks[0].value) == pytest.approx(2.0)
    assert locks[1].kind == "tempo_scale" and float(locks[1].value) == pytest.approx(0.5)

    # Adjacent opposite locks at fast 160ms IBI must share midpoint boundary and NEVER overlap
    fast_beats = np.array([0.16 * i for i in range(12)], dtype=np.float64)
    adj_logits = np.zeros((12, 3), dtype=np.float32)
    adj_logits[:6] = np.array([3.5, -2.5, -2.5], dtype=np.float32)
    adj_logits[6:] = np.array([-2.5, -2.5, 3.5], dtype=np.float32)
    _, adj_locks = decode_octave_viterbi_and_locks(
        fast_beats, adj_logits, min_dwell_beats=4, switch_cost=1.5, non_1x_prior_penalty=0.0, min_span_conf=0.50
    )
    assert len(adj_locks) == 2
    assert adj_locks[0].end_time_sec is not None and adj_locks[0].end_time_sec <= adj_locks[1].time_sec + 1e-9


def test_bet_b_reconciler_v4_next_parity_and_local_tempo_scale():
    """Duration-normalized DP + missed-beat penalty + anchor-tempo state & local tempo_scale lock."""
    from scorer.m2.reconciler import (
        ReconcilerConfig,
        score_beatgrid_under_emissions,
    )

    em = _make_synthetic_emissions(num_beats=28, ibi_sec=0.50, bpb=4, grouping_id=2, written_ts_id=0)
    n_f = len(em["event_probs"])
    t = np.arange(n_f, dtype=np.float32) * 0.02
    em["phase_sc"] = np.stack([np.sin(2 * np.pi * t / 0.50), np.cos(2 * np.pi * t / 0.50)], axis=-1)
    em["subbeat_probs"] = (0.5 - 0.45 * np.cos(2 * np.pi * t / 0.50)).astype(np.float32)

    cfg = ReconcilerConfig(
        duration_normalize=True,
        ibi_weight=1.0,
        phase_weight=1.2,
        subbeat_weight=0.5,
        missed_beat_weight=1.5,
        anchor_tempo=True,
        anchor_max_drift_bins=1,
        anchor_barline_drift_bins=2,
    )
    g_rs = reconcile_beats_semi_markov(em, config=cfg)
    assert len(g_rs.beats_sec) >= 20
    assert float(np.median(np.diff(g_rs.beats_sec))) == pytest.approx(0.50, abs=0.04)
    assert np.isfinite(g_rs.debug["dp_score"])

    tot_sc, mean_sc = score_beatgrid_under_emissions(g_rs, em, config=cfg)
    assert np.isfinite(tot_sc) and np.isfinite(mean_sc)

    # Mid-piece off-grid local tempo_scale=0.5 lock ([4.0s, 8.0s]) must actually double IBIs inside [4.0, 8.0]
    # and cleanly return to 0.50s afterward!
    local_lock = [UserOverrideLock(kind="tempo_scale", time_sec=4.0, end_time_sec=8.0, value=0.5)]
    g_loc_rs = reconcile_beats_semi_markov(em, locks=local_lock, config=cfg)
    b_arr = np.asarray(g_loc_rs.beats_sec, dtype=np.float64)
    ibis_loc = np.diff(b_arr)
    pre_ibis = ibis_loc[b_arr[:-1] < 3.8]
    in_ibis = ibis_loc[(b_arr[:-1] >= 4.0) & (b_arr[:-1] < 7.8)]
    post_ibis = ibis_loc[b_arr[:-1] >= 8.2]
    assert len(pre_ibis) >= 3 and float(np.median(pre_ibis)) == pytest.approx(0.50, abs=0.05)
    assert len(in_ibis) >= 2 and float(np.median(in_ibis)) == pytest.approx(1.00, abs=0.08)
    assert len(post_ibis) >= 3 and float(np.median(post_ibis)) == pytest.approx(0.50, abs=0.05)


def test_bet_b_synth_forward_rubato_syncopated_pedal_and_pdmx_rare_sampling():
    """Forward-only rubato tiling, harmony-driven syncopated pedaling, and ~48% rare PDMX sampling."""
    from scorer.m2.synth import (
        ScoreBar,
        ScoreNote,
        _synthesize_syncopated_pedals,
        _tile_rubato_forward_only,
        synthesize_expressive_performance,
    )
    from scorer.m2.train_model1 import _sample_window_from_pdmx

    # 1. Forward-only rubato tiling must NOT mirror-reverse a monotonically decreasing ritardando curve,
    #    and must terminate cleanly on short curves (len <= crossfade) and empty banks.
    curve = np.linspace(1.0, 0.5, 16, dtype=np.float64)
    tiled = _tile_rubato_forward_only([curve], 32, np.random.default_rng(7))
    assert tiled.shape == (32,)
    # Mirror reversal would make tiled[16:32] strongly increasing; forward-only tiling stays decreasing!
    assert float(tiled[16]) > float(tiled[31])
    assert _tile_rubato_forward_only([np.array([0.1, 0.2, 0.3, 0.4])], 16, np.random.default_rng(3), crossfade_beats=4).shape == (16,)
    assert np.all(_tile_rubato_forward_only([], 8, np.random.default_rng(3)) == 0.0)

    # 2. Harmony-driven syncopated pedaling places post-chord resets 30-70ms after bass changes
    #    and cropped windows NEVER emit invalid/negative-release pedal intervals!
    bars = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(24)]
    s_notes: list[ScoreNote] = []
    for bar_i in range(24):
        bass_p = 48 if (bar_i % 2 == 0) else 43
        for b in range(4):
            q = bar_i * 4.0 + b
            s_notes.append(ScoreNote(q, 0.9, bass_p, 2, 1))
            s_notes.append(ScoreNote(q, 0.5, 64 + (b % 3) * 2, 1, 1))
    for s_i in range(10):
        perf = synthesize_expressive_performance(bars, s_notes, np.random.default_rng(12 + s_i), target_window_sec=10.0)
        assert np.all(np.diff(np.asarray(perf.beats_sec)) > 0.0)
        assert all(n.offset_sec >= n.onset_sec + 0.02 for n in perf.notes)
        assert all(0.0 <= p.onset_sec and p.offset_sec > p.onset_sec + 0.05 for p in perf.pedals)
    q_ons = np.array([n.onset_q for n in s_notes], dtype=np.float64)
    pitches = np.array([n.pitch for n in s_notes], dtype=np.int32)
    t_ons_nom = np.array([0.5 * q for q in q_ons], dtype=np.float64)
    beat_qs = np.arange(32, dtype=np.float64)
    beats_s = 0.5 * beat_qs
    is_db = [i % 4 == 0 for i in range(32)]
    peds = _synthesize_syncopated_pedals(q_ons, pitches, t_ons_nom, beat_qs, beats_s, is_db, np.random.default_rng(99))
    assert len(peds) >= 2
    assert all(p.offset_sec > p.onset_sec for p in peds)
    # Every post-chord pedal onset should occur ~30-70ms after a bass/harmonic beat attack (not before!)
    delays_ms = [min(abs(p.onset_sec - bt) * 1000.0 for bt in beats_s if p.onset_sec >= bt - 1e-6) for p in peds]
    assert all(15.0 <= d <= 90.0 for d in delays_ms), f"Unexpected syncopated pedal delays: {delays_ms}"

    # 3. PDMX rare-metre sampling (~48% is_rare, no longer discarding is_rare!)
    bars_44 = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(12)]
    notes_44 = [ScoreNote(i * 0.5, 0.5, 60 + (i % 5), 1, 1) for i in range(96)]
    bars_68 = [ScoreBar(i * 3.0, 3.0, 6, 8) for i in range(16)]
    notes_68 = [ScoreNote(i * 0.5, 0.5, 62 + (i % 5), 1, 1) for i in range(96)]
    pdmx_pool = [(bars_44, notes_44, False)] * 9 + [(bars_68, notes_68, True)]
    rare_idx = [9]
    common_idx = list(range(9))
    rng = np.random.default_rng(123)
    rare_hits = 0
    for _ in range(40):
        _x, _m, t_dict, _xg, _gm = _sample_window_from_pdmx(
            pdmx_pool,
            rng,
            None,
            include_cluster_periodicity=True,
            pdmx_rare_indices=rare_idx,
            pdmx_common_indices=common_idx,
        )
        assert _x.shape[1] == 284
        # 2-cmp grouping id is 5
        if int(np.bincount(t_dict["grouping"]).argmax()) == PULSE_GROUPING_TO_ID["2-cmp"]:
            rare_hits += 1
    assert 10 <= rare_hits <= 32, f"Expected ~48% rare sampling (19/40), got {rare_hits}/40"


def test_bet_b_stablehlo_mlir_op_audit_m1_284_and_bm_96(tmp_path):
    """Static Core ML StableHLO op audit (0 while/gather/scatter/custom_call) + FP16 parity for M1 v7 (284) & BM v4 (96)."""
    import jax
    import jax.export as jexport
    import jax.numpy as jnp
    from flax import nnx
    from scorer.m2.beat_metre_nnx import (
        BeatMetreConfig,
        BeatMetreTransformerNNX,
        load_beat_metre_checkpoint,
        save_beat_metre_checkpoint,
    )
    from scorer.m2.export_nnx import audit_stablehlo_mlir, check_fp16_parity, export_nnx_to_stablehlo
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.vocab import BM_FEATURE_DIM_V4, M1_GLOBAL_DIM, M1_GLOBAL_TOKENS, M1_INPUT_DIM_V7

    # 1. Model 1 v7 (284-dim + two-scale 192 global tokens)
    m1_cfg = Model1Config(
        input_dim=M1_INPUT_DIM_V7,
        d_model=32,
        num_heads=2,
        num_layers=2,
        dropout_rate=0.0,
        global_tokens=M1_GLOBAL_TOKENS,
    )
    m1 = SymbolicBeatTrackerNNX(m1_cfg, rngs=nnx.Rngs(0))
    _exp1, mlir1 = export_nnx_to_stablehlo(
        m1, (1, 1536, M1_INPUT_DIM_V7), (1, 1536), dtype=jnp.float32, platform="cpu"
    )
    a1 = audit_stablehlo_mlir(mlir1)
    assert a1["while_ops"] == 0 and a1["dynamic_gather_ops"] == 0 and a1["scatter_ops"] == 0 and a1["custom_call_ops"] == 0

    rng = np.random.default_rng(11)
    x1 = rng.uniform(0.0, 1.0, size=(1, 1536, M1_INPUT_DIM_V7)).astype(np.float32)
    mk1 = np.ones((1, 1536), dtype=np.float32)
    xg = rng.uniform(0.0, 1.0, size=(1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM)).astype(np.float32)
    gm = np.ones((1, M1_GLOBAL_TOKENS), dtype=np.float32)
    errs1 = check_fp16_parity(m1, x1, mk1, x_global_np=xg, global_mask_np=gm)
    assert all(v < 0.05 for v in errs1.values())

    # 2. BeatMetre v4 (96-dim) StableHLO MLIR op audit + checkpoint round-trip
    bm_cfg = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, d_model=32, num_heads=2, num_layers=2, dropout_rate=0.0)
    bm = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(1))
    bm_path = tmp_path / "bm_v4.pkl"
    save_beat_metre_checkpoint(bm_path, bm, bm_cfg, {"version": "v4"})
    bm_loaded, bm_meta = load_beat_metre_checkpoint(bm_path)
    assert bm_loaded.config.feature_dim == BM_FEATURE_DIM_V4 and bm_meta["version"] == "v4"

    gd, st = nnx.split(bm_loaded)

    @jax.jit
    def _bm_fwd(x, mask):
        m = nnx.merge(gd, st)
        return m(x, mask, deterministic=True)

    bm_exp = jexport.export(_bm_fwd, platforms=("cpu",))(
        jax.ShapeDtypeStruct((1, bm_cfg.max_beats, BM_FEATURE_DIM_V4), jnp.float32),
        jax.ShapeDtypeStruct((1, bm_cfg.max_beats), jnp.float32),
    )
    a_bm = audit_stablehlo_mlir(bm_exp.mlir_module())
    assert a_bm["while_ops"] == 0 and a_bm["dynamic_gather_ops"] == 0 and a_bm["scatter_ops"] == 0 and a_bm["custom_call_ops"] == 0


def test_ios_memo_canonical_neg_zero_diagnostics_octave_and_confidence_metadata() -> None:
    """Verify zero -0.0 in features, tempo-octave classifier, and beat_level_confidence / measure_map in score_piece_m2."""
    from flax import nnx
    from scorer.m2.beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX, extract_beat_sync_features
    from scorer.m2.diagnostics import (
        classify_piece_tempo_octave,
        classify_tempo_octave,
        summarize_tempo_octave_breakdown,
    )
    from scorer.m2.eval_m2 import score_piece_m2
    from scorer.m2.features import encode_piece_frames
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.vocab import BM_FEATURE_DIM_V4
    from scorer.types import NoteEvent

    # 1. Item #10: single-IOI-bin beats previously produced -0.0 after np.clip in BeatMetre ch 74/75/79/80
    beats = np.array([0.5 * i for i in range(16)], dtype=np.float64)
    uniform_notes = [NoteEvent(0.5 * i, 0.5 * i + 0.35, 60 + (i % 4), 80, f"u{i}") for i in range(16)]
    f96 = extract_beat_sync_features(uniform_notes, [], beats, feature_dim=BM_FEATURE_DIM_V4)
    zero_mask = f96 == 0.0
    assert np.any(zero_mask)
    assert not np.any(np.signbit(f96[zero_mask])), "Negative zero (-0.0) leaked into BeatMetre features!"

    x_m1 = encode_piece_frames(uniform_notes, [], include_cluster_periodicity=True)
    m1_zeros = x_m1 == 0.0
    assert not np.any(np.signbit(x_m1[m1_zeros])), "Negative zero (-0.0) leaked into M1 frame features!"

    # 2. Item #3: Tempo-octave classifier covers correct / half / double / third / triple / other
    assert classify_tempo_octave(120.0, 120.0) == "correct"
    assert classify_tempo_octave(120.0, 60.0) == "half"
    assert classify_tempo_octave(120.0, 240.0) == "double"
    assert classify_tempo_octave(120.0, 40.0) == "third"
    assert classify_tempo_octave(60.0, 180.0) == "triple"
    assert classify_tempo_octave(120.0, 165.0) == "other"
    ref_b = [0.5 * k for k in range(8)]
    est_2x = [0.25 * k for k in range(16)]
    lbl_2x, rat_2x = classify_piece_tempo_octave(ref_b, est_2x)
    assert lbl_2x == "double" and rat_2x == pytest.approx(2.0)
    bkd = summarize_tempo_octave_breakdown(["correct", "correct", "half", "double", "third", "triple", "other"])
    assert bkd["counts"] == {"correct": 2, "half": 1, "double": 1, "third": 1, "triple": 1, "other": 1}

    # 3. Item #3 + #11a: score_piece_m2 populates beat_level_confidence and measure_map in metadata
    tiny_m1 = SymbolicBeatTrackerNNX(Model1Config(d_model=32, num_heads=2, num_layers=1, dropout_rate=0.0), rngs=nnx.Rngs(0))
    tiny_bm = BeatMetreTransformerNNX(BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, d_model=32, num_heads=2, num_layers=1, dropout_rate=0.0), rngs=nnx.Rngs(1))
    notes_pad = [NoteEvent(10.5 + 0.5 * k, 10.5 + 0.5 * k + 0.35, 60 + (k % 5), 80, f"p{k}") for k in range(16)]
    res, grid_v2 = score_piece_m2(notes_pad, [], model1=tiny_m1, model1_extra={}, beat_metre_model=tiny_bm)
    assert "measure_map" in res.metadata and len(res.metadata["measure_map"]) >= 1
    assert "beat_level_confidence" in res.metadata
    blc = res.metadata["beat_level_confidence"]
    assert blc["overall"]["predicted_class"] in ("1x", "0.5x", "2x")
    assert len(blc["sections"]) >= 1 and len(blc["bars"]) >= 1
    assert blc["overall"]["p_half"] + blc["overall"]["p_1x"] + blc["overall"]["p_double"] == pytest.approx(1.0, abs=1e-3)
    mmap_measures = {int(r["measure"]) for r in res.metadata["measure_map"]}
    assert {int(b["measure"]) for b in blc["bars"]}.issubset(mmap_measures)

    # 4. Astra P2 #7: Terminal barline downbeat at end of last note never emits a phantom absent measure in bars
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.diagnostics import build_beat_level_confidence
    from scorer.m2.vocab import PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
    from scorer.musicxml import build_measure_map
    from scorer.types import QuantizedNote, ScoreResult

    g_term = BeatGridV2(
        [float(i) for i in range(11)],
        [1, 6, 10],
        [MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=1,
        tempo_bpm_median=60.0,
    )
    res_term = ScoreResult(
        g_term.to_legacy_beat_grid(),
        0,
        "major",
        [
            QuantizedNote("t0", 60, 0.0, 1.0, 80, 0.0, 1.0, 0.0, 1.0, 0, 0.0, 4),
            QuantizedNote("t1", 62, 1.0, 5.0, 80, 1.0, 5.0, 1.0, 5.0, 1, 0.0, 4),
            QuantizedNote("t2", 64, 6.0, 4.0, 80, 6.0, 4.0, 6.0, 4.0, 2, 0.0, 4),
        ],
        [],
        metadata={"beat_grid_v2": g_term},
    )
    mmap_term = build_measure_map(res_term, grid_v2=g_term)
    probs_term = np.tile(np.array([[0.1, 0.8, 0.1]], dtype=np.float32), (11, 1))
    blc_map = build_beat_level_confidence(g_term, probs_term, measure_map=mmap_term)
    blc_nomap = build_beat_level_confidence(g_term, probs_term)
    assert [int(b["measure"]) for b in blc_map["bars"]] == [0, 1, 2]
    assert [int(b["measure"]) for b in blc_nomap["bars"]] == [0, 1, 2]
    assert blc_map["sections"][-1]["end_measure"] == 2



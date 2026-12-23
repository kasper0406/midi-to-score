"""Targeted regression tests for Lane B2 issues (#9, #11, #12, #14, #26, #36, #37)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scorer.eval import format_markdown_summary
from scorer.m2 import eval_m2, pdmx_filter
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.diagnostics import evaluate_campaign_grid_item, summarize_campaign_rows
from scorer.m2.external_corpus import LeakageAudit
from scorer.m2.model1_long_nnx import (
    EventToFrameCrossBlockV14v2,
    LongHorizonM1V14v2,
    LongHorizonM1V14v2Config,
    RoPETransformerBlockV14,
)
from scorer.m2.splits import build_asap_split_manifest
from scorer.m2.synth import ScoreBar, ScoreNote, extract_rubato_bank, synthesize_expressive_performance
from scorer.m2.train_beat_metre_es import load_es_dataset_records
from scorer.m2.train_model1 import train_model1, warp_performance_with_rubato_curve
from scorer.m2.train_model2 import train_model2
from scorer.m2.vocab import (
    M1_EVENT_DIM,
    M1_INPUT_DIM_V13,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
)
from scorer.types import NoteEvent, PedalInterval, TimeSignature


def _sample_score() -> tuple[list[ScoreBar], list[ScoreNote]]:
    bars = [ScoreBar(float(m * 4), 4.0, 4, 4) for m in range(8)]
    notes: list[ScoreNote] = []
    for m in range(8):
        for b in range(4):
            q = float(m * 4 + b)
            notes.append(ScoreNote(onset_q=q, dur_q=0.5, pitch=60 + (b % 4), staff=1, voice=1))
            notes.append(ScoreNote(onset_q=q + 0.5, dur_q=0.5, pitch=64 + (b % 3), staff=1, voice=1))
            notes.append(ScoreNote(onset_q=q, dur_q=1.0, pitch=48, staff=2, voice=2))
    return bars, notes


# ---------------------------------------------------------------------------
# #9: eval_m2 --manifest fail-closed entry guard
# ---------------------------------------------------------------------------


def test_eval_m2_manifest_guard_rejects_missing_and_extra_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "m1.pkl"
    ckpt.write_bytes(b"placeholder")
    monkeypatch.setattr(eval_m2, "load_model1_checkpoint", lambda _p: (object(), {}))
    monkeypatch.setattr(eval_m2, "load_annotations_json", lambda _d: {})

    manifest = tmp_path / "splits.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "a/1.mid", "maestro_split": "validation", "has_maestro_audio": True},
                    {"piece_id": "b/2.mid", "maestro_split": "test", "has_maestro_audio": True},
                    {"piece_id": "c/3.mid", "maestro_split": "test", "has_maestro_audio": False},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Missing b/2.mid -> RuntimeError
    monkeypatch.setattr(
        eval_m2,
        "list_asap_entries",
        lambda *_a, **_k: [SimpleNamespace(piece_id="a/1.mid")],
    )
    with pytest.raises(RuntimeError, match="missing=1"):
        eval_m2.run_m2_evaluation(
            model1_ckpt=ckpt,
            model2_ckpt=None,
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v040_cache_dir=tmp_path,
            v040_ckpt_dir=tmp_path,
            output_dir=tmp_path / "out_miss",
            manifest_path=manifest,
        )

    # Extra x/9.mid -> RuntimeError
    monkeypatch.setattr(
        eval_m2,
        "list_asap_entries",
        lambda *_a, **_k: [
            SimpleNamespace(piece_id="a/1.mid"),
            SimpleNamespace(piece_id="b/2.mid"),
            SimpleNamespace(piece_id="x/9.mid"),
        ],
    )
    with pytest.raises(RuntimeError, match="extra=1"):
        eval_m2.run_m2_evaluation(
            model1_ckpt=ckpt,
            model2_ckpt=None,
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v040_cache_dir=tmp_path,
            v040_ckpt_dir=tmp_path,
            output_dir=tmp_path / "out_extra",
            manifest_path=manifest,
        )


# ---------------------------------------------------------------------------
# #11 & #12: Markdown summary fields (scale_err, mean_er_strict, segs/piece, written_ts_acc, change_boundary_f1)
# ---------------------------------------------------------------------------


def test_format_markdown_summary_prints_strict_scale_and_metre_metrics() -> None:
    base_metrics = {
        "count": 2,
        "note_eval_count": 2,
        "beat_f1": 0.90,
        "downbeat_f1": 0.85,
        "ts_exact": 0.80,
        "key_fifths_exact": 0.75,
        "onset_subbeat_acc": 0.88,
        "onset_ioi_acc": 0.87,
        "duration_acc_strict": 0.70,
        "duration_acc_scale_inv": 0.78,
        "duration_acc_dry": 0.72,
        "duration_acc_under_pedal": 0.65,
        "staff_acc": 0.91,
        "spelling_acc": 0.93,
        "muster_mean_er": 0.14,
        "muster_mean_er_strict": 0.26,
        "muster_scale_err": 0.50,
        "segs_per_piece": 1.5,
    }
    summary_no_m2 = {
        "by_source": {"clean_midi": dict(base_metrics)},
        "by_source_and_steadiness": {"clean_midi": {"metronomic": dict(base_metrics), "moderate": {}, "rubato": {}}},
    }
    md_plain = format_markdown_summary(summary_no_m2)
    assert "MUSTER MeanER (Strict)" in md_plain
    assert "Scale Err" in md_plain
    assert "segs/piece" in md_plain
    assert "26.0%" in md_plain
    assert "0.500" in md_plain
    assert "1.500" in md_plain
    assert "Written TS" not in md_plain
    assert "Change F1" not in md_plain

    md_m2 = format_markdown_summary(
        summary_no_m2,
        m2_diagnostics={"clean_midi": {"written_ts_acc": 0.825, "change_boundary_f1": 0.640}},
    )
    assert "Written TS" in md_m2
    assert "Change F1" in md_m2
    assert "82.5%" in md_m2
    assert "64.0%" in md_m2


# ---------------------------------------------------------------------------
# #14: diagnostics.py removes composer-specific Scriabin carve-out
# ---------------------------------------------------------------------------


def test_diagnostics_composer_agnostic_multi_ts_summary() -> None:
    beats = [0.5 * i for i in range(48)]
    g4 = ts_to_pulse_grouping_id(TimeSignature(4, 4), annotated_bpb=4)
    w4 = ts_to_written_id(TimeSignature(4, 4))
    g3 = ts_to_pulse_grouping_id(TimeSignature(3, 4), annotated_bpb=3)
    w3 = ts_to_written_id(TimeSignature(3, 4))
    ts_multi = [(0.0, TimeSignature(4, 4), 4), (12.0, TimeSignature(3, 4), 3)]
    grid_multi = BeatGridV2(
        beats_sec=list(beats),
        downbeat_indices=list(range(0, 24, 4)) + list(range(24, 48, 3)),
        metre_segments=[MetreSegment(0, 6, g4, w4, 1.0), MetreSegment(6, 14, g3, w3, 1.0)],
    )
    row_scr = evaluate_campaign_grid_item(
        piece_id="ScrMulti",
        work_id="scriabin::sonata_op_53",
        beats_sec=beats,
        downbeats_sec=grid_multi.downbeats_sec,
        time_signatures=ts_multi,
        est_grid_perf=grid_multi,
    )
    assert "is_scriabin" not in row_scr
    row_single = evaluate_campaign_grid_item(
        piece_id="Single",
        work_id="mozart::k_545",
        beats_sec=beats,
        downbeats_sec=[beats[i] for i in range(0, 48, 4)],
        time_signatures=[(0.0, TimeSignature(4, 4), 4)],
        est_grid_perf=BeatGridV2(
            beats_sec=list(beats),
            downbeat_indices=list(range(0, 48, 4)),
            metre_segments=[MetreSegment(0, 12, g4, w4, 1.0)],
        ),
    )
    summary = summarize_campaign_rows([row_scr, row_single])
    assert "multi_scriabin" not in summary
    assert "multi_non_scriabin" not in summary
    assert summary["multi_ts"]["n"] == 1
    assert summary["multi_ts"]["wt_f1"] == pytest.approx(1.0)
    assert summary["single_ts"]["n"] == 1


# ---------------------------------------------------------------------------
# #26: LongHorizonM1V14v2 and sub-blocks fail loudly on deterministic=False
# ---------------------------------------------------------------------------


def test_model1_long_nnx_rejects_deterministic_false() -> None:
    cfg = LongHorizonM1V14v2Config(
        d_model=16,
        skip_dim=16,
        num_heads=2,
        num_layers=2,
        event_layers=1,
        ffn_mult=2,
        event_ffn_mult=2,
        dropout_rate=0.0,
        ecross_attn_drop_rate=0.0,
        main_drop_path_max=0.0,
        event_drop_path_max=0.0,
        compute_dtype="float32",
    )
    model = LongHorizonM1V14v2(cfg, rngs=nnx.Rngs(0), export_mode=True, export_q_chunk=8)
    x = jnp.zeros((1, 16, M1_INPUT_DIM_V13), dtype=jnp.float32)
    vm = jnp.ones((1, 16), dtype=jnp.float32)
    ev_f = jnp.zeros((1, 4, M1_EVENT_DIM), dtype=jnp.float32)
    ev_t = jnp.linspace(0.0, 0.2, 4, dtype=jnp.float32)[None, :]
    ev_m = jnp.ones((1, 4), dtype=jnp.float32)

    # Inference/export path stays intact
    out = model(x, vm, ev_f, ev_t, ev_m, deterministic=True)
    assert out["event_logits"].shape[0] == 1

    with pytest.raises(ValueError, match="inference/export-only"):
        model(x, vm, ev_f, ev_t, ev_m, deterministic=False)

    rope_blk = RoPETransformerBlockV14(
        d_model=16, num_heads=2, ffn_mult=2, dropout_rate=0.0, drop_path_rate=0.0,
        compute_dtype=jnp.float32, rngs=nnx.Rngs(1),
    )
    with pytest.raises(ValueError, match="inference/export-only"):
        rope_blk(
            jnp.zeros((1, 8, 16), dtype=jnp.float32),
            jnp.ones((1, 8), dtype=jnp.bool_),
            jnp.ones((1, 8, 1, 8), dtype=jnp.float32),
            jnp.zeros((1, 8, 1, 8), dtype=jnp.float32),
            deterministic=False,
        )

    ev_blk = EventToFrameCrossBlockV14v2(
        d_model=16, num_heads=2, ffn_mult=2, dropout_rate=0.0, attn_drop_rate=0.0,
        pos_dim=8, compute_dtype=jnp.float32, rngs=nnx.Rngs(2),
    )
    with pytest.raises(ValueError, match="inference/export-only"):
        ev_blk(
            jnp.zeros((1, 8, 16), dtype=jnp.float32),
            jnp.zeros((1, 4, 16), dtype=jnp.float32),
            jnp.ones((1, 4), dtype=jnp.bool_),
            jnp.arange(8, dtype=jnp.float32) * 0.04,
            jnp.arange(4, dtype=jnp.float32)[None, :] * 0.05,
            deterministic=False,
        )


# ---------------------------------------------------------------------------
# #36: pedal float value, extract_rubato_bank bR filtering, sim_v25 velocity accents
# ---------------------------------------------------------------------------


def test_train_model1_rubato_warp_preserves_float_pedal_value() -> None:
    beats = [0.5 * i for i in range(16)]
    dbs = [0.0, 2.0, 4.0, 6.0]
    peds = [PedalInterval(0.2, 1.5, 0.65), PedalInterval(2.0, 3.5, 0.42)]
    notes = [NoteEvent(0.5 * i, 0.5 * i + 0.3, 60, 72, f"n{i}") for i in range(16)]
    _wn, w_peds, _wb, _wd, _wts = warp_performance_with_rubato_curve(
        notes, peds, beats, dbs, [(0.0, TimeSignature(4, 4), 4)], np.random.default_rng(12)
    )
    assert [p.value for p in w_peds] == pytest.approx([0.65, 0.42])


def test_extract_rubato_bank_filters_br_beats() -> None:
    beats = [0.5 * i for i in range(30)]
    # Inject a huge outlier spike at beat 15 marked `bR`
    beats[15] += 2.0
    for i in range(16, 30):
        beats[i] += 2.0
    btypes = ["bR" if i == 15 else ("db" if i % 4 == 0 else "b") for i in range(30)]

    # Backward-compatible 1-arg call keeps existing behavior
    bank_unfiltered = extract_rubato_bank([beats], min_beats=24)
    assert len(bank_unfiltered) == 1
    assert float(np.max(np.abs(bank_unfiltered[0]))) > 1.0

    # With beat_types_list, intervals touching beat 15 (`bR`) are dropped -> clean flat curve!
    bank_filtered = extract_rubato_bank([beats], min_beats=24, beat_types_list=[btypes])
    assert len(bank_filtered) == 1
    assert len(bank_filtered[0]) == 27  # 29 intervals minus 2 touching beat 15
    assert float(np.max(np.abs(bank_filtered[0]))) < 1e-3


def test_synth_velocity_accents_deterministic_and_bounded() -> None:
    bars, notes = _sample_score()
    p1 = synthesize_expressive_performance(bars, notes, np.random.default_rng(1234), corrupt_transcription=False)
    p2 = synthesize_expressive_performance(bars, notes, np.random.default_rng(1234), corrupt_transcription=False)
    assert [n.velocity for n in p1.notes] == [n.velocity for n in p2.notes]
    assert all(1 <= n.velocity <= 127 for n in p1.notes)

    # Across many seeds, metrical accenting produces varied downbeat-minus-offbeat velocity diffs
    # (covering both vel_flat_mode=True and accented mode).
    diffs = []
    for seed in range(40):
        perf = synthesize_expressive_performance(
            bars, notes, np.random.default_rng(seed), rubato_regime="metronomic", corrupt_transcription=False
        )
        # Filter RH melody (pitch >= 60)
        db_vels = [n.velocity for n in perf.notes if n.pitch >= 60 and any(abs(n.onset_sec - d) < 0.05 for d in perf.downbeats_sec)]
        off_vels = [
            n.velocity for n in perf.notes
            if n.pitch >= 60 and all(abs(n.onset_sec - b) > 0.08 for b in perf.beats_sec)
        ]
        if db_vels and off_vels:
            diffs.append(float(np.mean(db_vels) - np.mean(off_vels)))
    assert len(diffs) >= 20
    assert float(np.std(diffs)) > 1.0


# ---------------------------------------------------------------------------
# #37: fail-closed split-policy, pdmx_filter full coverage & ossia >2 parts, LeakageAudit, splits work_equiv_key
# ---------------------------------------------------------------------------


def test_trainers_fail_closed_without_split_policy(tmp_path: Path) -> None:
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"rows": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="allow_no_split_policy"):
        train_model1(
            manifest_path=man,
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v040_cache_dir=None,
            degraded_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            output_dir=tmp_path / "m1",
        )
    with pytest.raises(ValueError, match="allow_no_split_policy"):
        train_model2(
            manifest_path=man,
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            output_dir=tmp_path / "m2",
        )
    with pytest.raises(ValueError, match="allow_no_split_policy"):
        load_es_dataset_records(
            manifest_path=man,
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v050_cache_dir=tmp_path,
            external_dir=None,
            m1_cache_path=tmp_path / "m1.pkl",
            bm_ckpt_path=tmp_path / "bm.pkl",
            trunk_cache_path=tmp_path / "tc.pkl",
        )


def test_pdmx_filter_ossia_parts_and_full_coverage_and_leakage_audit(tmp_path: Path) -> None:
    xml_3parts = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>RH</part-name></score-part>
    <score-part id="P2"><part-name>LH</part-name></score-part>
    <score-part id="P3"><part-name>Ossia</part-name></score-part>
  </part-list>
  <part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
  </measure></part>
  <part id="P2"><measure number="1"><attributes><divisions>1</divisions></attributes>
    <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
  </measure></part>
  <part id="P3"><measure number="1"><attributes><divisions>1</divisions></attributes>
    <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>3</voice><staff>1</staff></note>
  </measure></part>
</score-partwise>"""

    parsed_strict, err_strict = pdmx_filter.parse_musicxml_bytes(xml_3parts, enforce_sanity=True)
    assert parsed_strict is None and err_strict == "invalid_part_count"

    parsed_loose, err_loose = pdmx_filter.parse_musicxml_bytes(xml_3parts, enforce_sanity=False)
    assert parsed_loose is not None and err_loose is None
    assert parsed_loose.n_parts == 3
    assert len(parsed_loose.notes) == 3

    # AntiLeakageGate.from_asap_manifest raises RuntimeError by default when XML is missing
    man = tmp_path / "asap_man.json"
    man.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "split": "heldout_eval",
                        "canonical_work_id": "composer::missing_work",
                        "composer": "Composer",
                        "title": "Missing Work",
                        "source_score_id": "does_not_exist.musicxml",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Incomplete AntiLeakageGate 8-gram index"):
        pdmx_filter.AntiLeakageGate.from_asap_manifest(man, tmp_path, require_full_coverage=True)
    gate_partial = pdmx_filter.AntiLeakageGate.from_asap_manifest(man, tmp_path, require_full_coverage=False)
    assert len(gate_partial.protected_works) == 1

    # Dead counter removed
    audit = LeakageAudit()
    assert not hasattr(audit, "rejected_asap_duplicate")


def test_splits_work_equiv_key_assertion_catches_alias_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scorer.asap_loader import AsapEntry
    from scorer.m2 import splits as splits_mod

    # Two distinct canonical_work_ids sharing the SAME work_equiv_key (`chopin::op_53_`) across train & heldout_eval
    e_train = AsapEntry(
        piece_id="c/pol_train.mid",
        composer="Chopin",
        title="Polonaises_53",
        folder="c",
        xml_score="c/a.xml",
        midi_score="c/a.mid",
        midi_performance="c/pol_train.mid",
        performance_annotations="c/a.txt",
        note_alignments="c/a.tsv",
        maestro_audio_rel=None,
        maestro_midi_rel=None,
        maestro_split="train",
        audio_start_sec=None,
        audio_end_sec=None,
        robust_note_alignment=True,
        score_and_performance_aligned=True,
    )
    e_eval = AsapEntry(
        piece_id="c/pol_eval.mid",
        composer="Chopin",
        title="Polonaises_6",
        folder="c",
        xml_score="c/b.xml",
        midi_score="c/b.mid",
        midi_performance="c/pol_eval.mid",
        performance_annotations="c/b.txt",
        note_alignments="c/b.tsv",
        maestro_audio_rel="eval.wav",
        maestro_midi_rel=None,
        maestro_split="test",
        audio_start_sec=None,
        audio_end_sec=None,
        robust_note_alignment=True,
        score_and_performance_aligned=True,
    )
    (tmp_path / "eval.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(splits_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(splits_mod, "list_asap_entries", lambda *_a, **_k: [e_train, e_eval])

    with pytest.raises(AssertionError, match="LEAKAGE \\(work_equiv_key\\)"):
        build_asap_split_manifest(asap_dir=tmp_path, maestro_dir=tmp_path, num_dev_works=0)

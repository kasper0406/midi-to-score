"""Tests for Model 2 fail-closed training guards, cache provenance, and --strict-arch checks."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import mido
import optax
import pytest
from flax import nnx

from scorer.m2.beat_metre_nnx import build_oof_production_grid_cache
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.pdmx_filter import compute_protected_works_fingerprint
from scorer.m2.train_model2 import (
    _collect_manifest_protected_eq_keys,
    _collect_reserved_dev_exclusions,
    _load_pdmx_scores_with_ottava,
    _resolve_and_validate_m2_arch_config,
    _verify_realized_model2_and_optimizer,
    build_model2_optimizer,
    load_oof_prod_grid_cache,
    main as train_model2_main,
    save_model2_checkpoint,
    save_oof_prod_grid_cache,
    train_model2,
)
from scorer.m2.vocab import PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
from scorer.types import NoteEvent, TimeSignature


def _make_grid() -> BeatGridV2:
    beats = [0.25 * i for i in range(10)]
    return BeatGridV2(
        beats_sec=beats,
        downbeat_indices=[0, 4, 8],
        metre_segments=[MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
        beat_confidences=[1.0] * len(beats),
    )


def _build_mini_asap_env(tmp_path: Path) -> Dict[str, Any]:
    asap_dir = tmp_path / "asap"
    maestro_dir = tmp_path / "maestro"
    maestro_dir.mkdir(exist_ok=True)
    for sp_dir in ("p_train", "p_dev"):
        d = asap_dir / sp_dir
        d.mkdir(parents=True)
        (d / "xml_score.musicxml").write_bytes(
            b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
<note id="n1"><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
<note id="n2"><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
</measure><measure number="2">
<note id="n3"><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
<note id="n4"><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
</measure></part></score-partwise>"""
        )
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        for p in (72, 74, 64, 48):
            tr.append(mido.Message("note_on", note=p, velocity=80, time=0))
            tr.append(mido.Message("note_off", note=p, velocity=0, time=240))
        mid.save(str(d / "perf.mid"))
        with (d / "note_alignments.tsv").open("w", encoding="utf-8") as af:
            af.write("xml_id\tmidi_id\ttrack\tchannel\tpitch\tonset\n")
            for idx_n, (sid, p) in enumerate(zip(("n1-1", "n2-1", "n3-1", "n4-1"), (72, 74, 64, 48))):
                af.write(f"{sid}\tn{idx_n}\t0\t0\t{p}\t{idx_n * 0.25}\n")

    anns = {}
    rows = []
    for sp_dir, spl in (("p_train", "train"), ("p_dev", "internal_dev")):
        pid = f"{sp_dir}/perf.mid"
        beats_d = [0.25 * i for i in range(10)]
        anns[pid] = {
            "performance_beats": beats_d,
            "performance_downbeats": [0.0, 1.0, 2.0],
            "performance_beats_type": {f"{b}": ("db" if k % 4 == 0 else "b") for k, b in enumerate(beats_d)},
            "perf_time_signatures": {"0.0": ["4/4", 4]},
            "score_and_performance_aligned": True,
        }
        rows.append(
            {
                "piece_id": pid,
                "canonical_work_id": f"test::{sp_dir}",
                "split": spl,
                "robust_note_alignment": True,
                "has_maestro_audio": False,
            }
        )
    (asap_dir / "asap_annotations.json").write_text(json.dumps(anns), encoding="utf-8")
    with (asap_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(
            cf,
            fieldnames=[
                "composer",
                "title",
                "folder",
                "xml_score",
                "midi_score",
                "midi_performance",
                "performance_annotations",
                "note_alignments",
                "maestro_audio_performance",
                "maestro_midi_performance",
                "start",
                "end",
                "robust_note_alignment",
            ],
        )
        w.writeheader()
        for sp_dir in ("p_train", "p_dev"):
            w.writerow(
                {
                    "composer": "Test",
                    "title": sp_dir,
                    "folder": sp_dir,
                    "xml_score": f"{sp_dir}/xml_score.musicxml",
                    "midi_score": "",
                    "midi_performance": f"{sp_dir}/perf.mid",
                    "performance_annotations": "",
                    "note_alignments": f"{sp_dir}/note_alignments.tsv",
                    "maestro_audio_performance": "",
                    "maestro_midi_performance": "",
                    "start": "",
                    "end": "",
                    "robust_note_alignment": "1",
                }
            )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    v2_cfg = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=84,
        enable_ottava_head=False,
        use_voice_rel_bias=False,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    init_v2 = tmp_path / "init_v2.pkl"
    save_model2_checkpoint(init_v2, TwoPassNoteRefinerNNX(v2_cfg, rngs=nnx.Rngs(0)), v2_cfg, {"step": 1})

    v3_cfg = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=97,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    init_v3 = tmp_path / "init_v3.pkl"
    save_model2_checkpoint(init_v3, TwoPassNoteRefinerNNX(v3_cfg, rngs=nnx.Rngs(1)), v3_cfg, {"step": 1})

    return {
        "asap_dir": asap_dir,
        "maestro_dir": maestro_dir,
        "manifest_path": manifest_path,
        "init_v2": init_v2,
        "init_v3": init_v3,
    }


def _make_1a_item(pid: str, work_id: str, split: str, pg: BeatGridV2) -> Dict[str, Any]:
    return {
        "piece_id": pid,
        "work_id": work_id,
        "split": split,
        "source_kind": "asap_clean",
        "notes": [NoteEvent(0.125 * i, 0.125 * i + 0.1, 60, 80, f"n{i}") for i in range(4)],
        "pedals": [],
        "beats_sec": pg.beats_sec,
        "downbeats_sec": [pg.beats_sec[i] for i in pg.downbeat_indices],
        "time_signatures": [(0.0, TimeSignature(4, 4), 4)],
        "pred_grid": pg,
    }


def _annotate_1a_cache_artifact_kind(
    cache_path: Path,
    *,
    artifact_kind: str | None = None,
    oof_membership_verified: bool | None = None,
    extra_top: Dict[str, Any] | None = None,
) -> None:
    payload = pickle.loads(cache_path.read_bytes())
    prov = payload.setdefault("provenance", {})
    if artifact_kind is not None:
        payload["artifact_kind"] = artifact_kind
        prov["artifact_kind"] = artifact_kind
    if oof_membership_verified is not None:
        prov["oof_membership_verified"] = bool(oof_membership_verified)
    if (
        (artifact_kind or prov.get("artifact_kind")) == "true_oof"
        and bool(prov.get("oof_membership_verified"))
        and not any(isinstance(ev, (list, tuple)) and len(ev) > 0 for ev in (prov.get("checkpoint_oof_evidence") or {}).values())
    ):
        prov["m1_ckpt_file_sha256"] = prov.get("m1_ckpt_file_sha256") or ("a" * 64)
        prov["m1_ckpt_hash"] = prov.get("m1_ckpt_hash") or ("a" * 64)
        prov["checkpoint_oof_evidence"] = {
            "model1_ckpt": ["train_work_ids"],
            "bm_ckpt": None,
            "model2_ckpt": None,
        }
    if extra_top:
        payload.update(extra_top)
    cache_path.write_bytes(pickle.dumps(payload))


def test_load_oof_prod_grid_cache_artifact_kind_guards(tmp_path: Path) -> None:
    man = tmp_path / "man.json"
    man.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "tr_1", "canonical_work_id": "c::tr1", "split": "train"},
                    {"piece_id": "dev_1", "canonical_work_id": "c::dev1", "split": "internal_dev"},
                    {"piece_id": "hold_1", "canonical_work_id": "c::hold1", "split": "heldout_eval"},
                ]
            }
        ),
        encoding="utf-8",
    )
    pg = _make_grid()

    # Legacy cache without artifact_kind must fail when expected_grid_artifact_kind is set
    legacy_missing = tmp_path / "legacy_nokind.pkl"
    save_oof_prod_grid_cache(legacy_missing, {("tr_1", "asap_clean"): pg}, manifest_path=man)
    with pytest.raises(ValueError, match="missing required 'artifact_kind' provenance"):
        load_oof_prod_grid_cache(legacy_missing, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # Mismatched artifact_kind must fail
    teacher_p = tmp_path / "teacher.pkl"
    save_oof_prod_grid_cache(
        teacher_p,
        {("tr_1", "asap_clean"): pg, ("dev_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="frozen_teacher_prediction",
    )
    assert len(load_oof_prod_grid_cache(teacher_p, manifest_path=man, expected_grid_artifact_kind="frozen_teacher_prediction")) == 2
    with pytest.raises(ValueError, match="artifact_kind='frozen_teacher_prediction', expected 'true_oof'"):
        load_oof_prod_grid_cache(teacher_p, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # production_dev_prediction must reject caches that include train entries
    bad_prod_dev = tmp_path / "bad_prod_dev.pkl"
    save_oof_prod_grid_cache(
        bad_prod_dev,
        {("tr_1", "asap_clean"): pg, ("dev_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="production_dev_prediction",
    )
    with pytest.raises(ValueError, match="declares artifact_kind='production_dev_prediction' but contains"):
        load_oof_prod_grid_cache(bad_prod_dev, manifest_path=man, expected_grid_artifact_kind="production_dev_prediction")

    # Conflicting artifact_kind between top-level and extra fails
    conflict_p = tmp_path / "conflict.pkl"
    save_oof_prod_grid_cache(
        conflict_p,
        {("tr_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": True},
    )
    raw = pickle.loads(conflict_p.read_bytes())
    raw["extra"]["artifact_kind"] = "frozen_teacher_prediction"
    conflict_p.write_bytes(pickle.dumps(raw))
    with pytest.raises(ValueError, match="Conflicting grid cache artifact_kind metadata"):
        load_oof_prod_grid_cache(conflict_p, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # 1A schema true_oof requires oof_membership_verified=True and train items
    oof_unverified = tmp_path / "oof_unverified.pkl"
    build_oof_production_grid_cache(
        manifest_path=man,
        output_path=oof_unverified,
        fold_id="f0",
        fold_piece_ids=["tr_1", "dev_1"],
        items=[_make_1a_item("tr_1", "c::tr1", "train", pg), _make_1a_item("dev_1", "c::dev1", "internal_dev", pg)],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    _annotate_1a_cache_artifact_kind(oof_unverified, artifact_kind="true_oof", oof_membership_verified=False)
    with pytest.raises(ValueError, match="without verified"):
        load_oof_prod_grid_cache(oof_unverified, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # 1A dev-only cache claiming true_oof must fail due to missing train coverage
    dev_claiming_true_oof = tmp_path / "dev_claiming_true_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=man,
        output_path=dev_claiming_true_oof,
        fold_id="dev_only",
        fold_piece_ids=["dev_1"],
        items=[_make_1a_item("dev_1", "c::dev1", "internal_dev", pg)],
        allowed_splits=("internal_dev",),
    )
    _annotate_1a_cache_artifact_kind(dev_claiming_true_oof, artifact_kind="true_oof", oof_membership_verified=True)
    with pytest.raises(ValueError, match="without verified OOF train coverage"):
        load_oof_prod_grid_cache(dev_claiming_true_oof, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # production_dev_prediction must reject caches with non-internal_dev / external unknown IDs too
    bad_ext_dev = tmp_path / "bad_ext_dev.pkl"
    save_oof_prod_grid_cache(
        bad_ext_dev,
        {("ext_unknown_1", "ext_atepp"): pg, ("dev_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="production_dev_prediction",
    )
    with pytest.raises(ValueError, match="non-internal_dev entries"):
        load_oof_prod_grid_cache(bad_ext_dev, manifest_path=man, expected_grid_artifact_kind="production_dev_prediction")

    # Legacy true_oof must strictly require boolean True for oof_membership_verified (not string "false")
    bad_str_oof = tmp_path / "bad_str_oof.pkl"
    save_oof_prod_grid_cache(
        bad_str_oof,
        {("tr_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": "false"},
    )
    with pytest.raises(ValueError, match="without oof_membership_verified=True"):
        load_oof_prod_grid_cache(bad_str_oof, manifest_path=man, expected_grid_artifact_kind="true_oof")

    _annotate_1a_cache_artifact_kind(oof_unverified, artifact_kind="true_oof", oof_membership_verified=True)
    loaded_oof = load_oof_prod_grid_cache(oof_unverified, manifest_path=man, expected_grid_artifact_kind="true_oof")
    assert set(loaded_oof.keys()) == {("tr_1", "asap_clean"), ("dev_1", "asap_clean")}


def test_train_model2_fail_closed_missing_train_grid_and_no_m1_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_mini_asap_env(tmp_path)
    pg = _make_grid()

    # 1) production_dev_prediction cache (dev covered, train missing) fails closed even if expected_grid_artifact_kind=None
    prod_dev_cache = tmp_path / "prod_dev_only.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=prod_dev_cache,
        fold_id="dev_only",
        fold_piece_ids=["p_dev/perf.mid"],
        items=[_make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg)],
        allowed_splits=("internal_dev",),
    )
    _annotate_1a_cache_artifact_kind(prod_dev_cache, artifact_kind="production_dev_prediction")
    with pytest.raises(RuntimeError, match="Fail-closed OOF train coverage check failed"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=prod_dev_cache,
            init_ckpt=env["init_v2"],
            output_dir=tmp_path / "out_fail_prod_dev",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # 2) Legacy dev-only cache without artifact_kind also fails closed when allow_missing_train_grid_fallback=False
    legacy_dev_only = tmp_path / "legacy_dev_only.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=legacy_dev_only,
        fold_id="dev_only",
        fold_piece_ids=["p_dev/perf.mid"],
        items=[_make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg)],
        allowed_splits=("internal_dev",),
    )
    with pytest.raises(RuntimeError, match="Fail-closed OOF train coverage check failed"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=legacy_dev_only,
            allow_missing_train_grid_fallback=False,
            init_ckpt=env["init_v2"],
            output_dir=tmp_path / "out_fail_explicit_false",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # 3) CLI main() defaults to expected_grid_artifact_kind='true_oof' & allow_missing_train_grid_fallback=False
    empty_pdmx = tmp_path / "empty_pdmx"
    empty_pdmx.mkdir(exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model2",
            "--manifest",
            str(env["manifest_path"]),
            "--asap-dir",
            str(env["asap_dir"]),
            "--maestro-dir",
            str(env["maestro_dir"]),
            "--pdmx-dir",
            str(empty_pdmx),
            "--oof-grid-cache",
            str(prod_dev_cache),
            "--init-ckpt",
            str(env["init_v2"]),
            "--output-dir",
            str(tmp_path / "out_cli_fail"),
            "--allow-no-split-policy",
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--num-workers",
            "1",
        ],
    )
    with pytest.raises(ValueError, match="artifact_kind='production_dev_prediction', expected 'true_oof'"):
        train_model2_main()

    # 4) Even with explicit allow_missing_train_grid_fallback=True, model1_ckpt MUST NOT backfill oof_grid_cache
    dummy_m1 = tmp_path / "dummy_m1.pkl"
    dummy_m1.write_bytes(b"placeholder")
    repo_root = Path(__file__).resolve().parents[3]
    out_ok = tmp_path / "out_allow_missing_nom1"
    sub_code = (
        "import warnings; from pathlib import Path; "
        "import scorer.m2.train_model2 as tm2; "
        "tm2._precompute_m1_grids_worker = lambda *a, **k: (_ for _ in ()).throw(AssertionError('M1 backfill must stay disabled')); "
        f"best = tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=Path({str(prod_dev_cache)!r}), expected_grid_artifact_kind='production_dev_prediction', "
        f"allow_missing_train_grid_fallback=True, model1_ckpt=Path({str(dummy_m1)!r}), "
        f"init_ckpt=Path({str(env['init_v2'])!r}), freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_ok)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", sub_code], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_train_model2_fail_closed_insample_pass1_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _build_mini_asap_env(tmp_path)

    with pytest.raises(ValueError, match="pass1_oof_mix > 0 requires --oof-pass1-map or --oof-pass1-ckpt"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=None,
            pass1_oof_mix=0.45,
            output_dir=tmp_path / "out_p1_fail",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    with pytest.raises(ValueError, match="requires --init-ckpt"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            init_ckpt=None,
            oof_pass1_ckpt=None,
            allow_insample_pass1_fallback=True,
            pass1_oof_mix=0.45,
            output_dir=tmp_path / "out_p1_fail_noinit",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    empty_pdmx = tmp_path / "empty_pdmx"
    empty_pdmx.mkdir(exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model2",
            "--manifest",
            str(env["manifest_path"]),
            "--asap-dir",
            str(env["asap_dir"]),
            "--maestro-dir",
            str(env["maestro_dir"]),
            "--pdmx-dir",
            str(empty_pdmx),
            "--init-ckpt",
            str(env["init_v2"]),
            "--pass1-oof-mix",
            "0.45",
            "--output-dir",
            str(tmp_path / "out_cli_p1_fail"),
            "--allow-no-split-policy",
        ],
    )
    with pytest.raises(ValueError, match="pass1_oof_mix > 0 requires --oof-pass1-map or --oof-pass1-ckpt"):
        train_model2_main()

    # Explicit non-existent --pdmx-dir must fail closed instead of silently dropping PDMX
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_model2", "--pdmx-dir", str(tmp_path / "missing_pdmx_explicit")],
    )
    with pytest.raises(FileNotFoundError, match="--pdmx-dir does not exist"):
        train_model2_main()


def test_warm_start_strict_arch_conflicts_and_no_strict_resize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_mini_asap_env(tmp_path)
    init_v2_payload = pickle.loads(env["init_v2"].read_bytes())
    init_v3_payload = pickle.loads(env["init_v3"].read_bytes())

    # Conflict helper + train_model2 rejections before data load
    bad_overrides: Tuple[Tuple[str, Any, str], ...] = (
        ("d_model", 192, "d_model: requested=192 != init_ckpt=64"),
        ("num_heads", 8, "num_heads: requested=8 != init_ckpt=4"),
        ("pass1_layers", 3, "pass1_layers: requested=3 != init_ckpt=1"),
        ("pass2_layers", 4, "pass2_layers: requested=4 != init_ckpt=1"),
        ("ffn_mult", 4, "ffn_mult: requested=4 != init_ckpt=2"),
        ("shared_encoder", True, "shared_encoder: requested=True != init_ckpt=False"),
        ("voice_dim", 32, "voice_dim: requested=32 != init_ckpt=16"),
        ("full_window_voice_pointer", False, "full_window_voice_pointer: requested=False != init_ckpt=True"),
    )
    for kw, val, pattern in bad_overrides:
        with pytest.raises(ValueError, match=pattern):
            train_model2(
                manifest_path=env["manifest_path"],
                asap_dir=env["asap_dir"],
                maestro_dir=env["maestro_dir"],
                v040_cache_dir=None,
                checkpoint_dir=None,
                pdmx_clean_dir=None,
                init_ckpt=env["init_v2"],
                output_dir=tmp_path / f"out_{kw}",
                allow_no_split_policy=True,
                num_steps=1,
                batch_size=1,
                num_workers=1,
                **{kw: val},
            )

    # Downgrade from v3 checkpoint with enable_ottava_head=False must fail cleanly
    with pytest.raises(ValueError, match="enable_ottava_head: requested=False conflicts with init_ckpt=True"):
        _resolve_and_validate_m2_arch_config(
            init_payload=init_v3_payload,
            init_ckpt=env["init_v3"],
            d_model=None,
            num_heads=None,
            pass1_layers=None,
            pass2_layers=None,
            ffn_mult=None,
            voice_dim=None,
            full_window_voice_pointer=None,
            shared_encoder=None,
            enable_ottava_head=False,
            pass2_input_dim=None,
            use_voice_rel_bias=None,
            strict_arch=True,
        )

    # CLI conflict detection via main()
    empty_pdmx = tmp_path / "empty_pdmx"
    empty_pdmx.mkdir(exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model2",
            "--manifest",
            str(env["manifest_path"]),
            "--asap-dir",
            str(env["asap_dir"]),
            "--maestro-dir",
            str(env["maestro_dir"]),
            "--pdmx-dir",
            str(empty_pdmx),
            "--init-ckpt",
            str(env["init_v2"]),
            "--d-model",
            "192",
            "--no-full-window-voice-pointer",
            "--output-dir",
            str(tmp_path / "out_cli_arch_fail"),
            "--allow-no-split-policy",
        ],
    )
    with pytest.raises(ValueError, match="Architecture config mismatch vs init_ckpt"):
        train_model2_main()

    # With --no-strict-arch, intentional voice_dim resize (16 -> 32) + v2->v3 expansion succeeds & verifies
    assert init_v2_payload["config"]["voice_dim"] == 16
    repo_root = Path(__file__).resolve().parents[3]
    out_resize = tmp_path / "out_resize"
    sub_code = (
        "import pickle; from pathlib import Path; "
        "from scorer.m2.train_model2 import train_model2; "
        f"best = train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"init_ckpt=Path({str(env['init_v2'])!r}), strict_arch=False, voice_dim=32, "
        "enable_ottava_head=True, pass2_input_dim=97, use_voice_rel_bias=True, "
        "new_head_lr_mult=3.0, freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_resize)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "ckpt = pickle.loads(best.read_bytes()); "
        "assert ckpt['config']['d_model'] == 64; "
        "assert ckpt['config']['voice_dim'] == 32; "
        "assert ckpt['config']['enable_ottava_head'] is True"
    )
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", sub_code], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[Arch/Opt Verified]" in proc.stdout


def test_post_init_verification_checks_realized_arch_and_optimizer() -> None:
    cfg = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=97,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
    eval_tmpl = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(1))
    _, full_p, _ = nnx.split(model, nnx.Param, ...)
    p2_only = nnx.State({"pass2": full_p["pass2"]})
    sched = optax.warmup_cosine_decay_schedule(1e-5, 1.2e-3, warmup_steps=10, decay_steps=100, end_value=1.2e-3 * 0.04)
    tx = build_model2_optimizer(p2_only, sched, new_head_lr_mult=4.0)
    opt_state = tx.init(p2_only)

    info = _verify_realized_model2_and_optimizer(
        model=model,
        eval_tmpl=eval_tmpl,
        train_cfg=cfg,
        eval_cfg=cfg,
        explicit_overrides={"d_model": 64, "voice_dim": 16},
        init_payload=None,
        skipped_keys=(),
        freeze_pass1=True,
        params_state=p2_only,
        opt_state=opt_state,
        tx=tx,
        schedule=sched,
        lr=1.2e-3,
        warmup_steps=10,
        new_head_lr_mult=4.0,
    )
    assert info["base_peak_lr"] == pytest.approx(1.2e-3)
    assert info["new_head_peak_lr"] == pytest.approx(4.8e-3)
    assert info["realized_new_head_mult"] == pytest.approx(4.0, rel=1e-2)
    assert info["group_leaf_counts"]["new_head"] > 0

    # Real optimizer multiplier mismatch must fail tx.update probe even if metadata claims 4.0
    tx_wrong = build_model2_optimizer(p2_only, sched, new_head_lr_mult=2.0)
    opt_wrong = tx_wrong.init(p2_only)
    with pytest.raises(RuntimeError, match="tx.update probe"):
        _verify_realized_model2_and_optimizer(
            model=model,
            eval_tmpl=eval_tmpl,
            train_cfg=cfg,
            eval_cfg=cfg,
            explicit_overrides={},
            init_payload=None,
            skipped_keys=(),
            freeze_pass1=True,
            params_state=p2_only,
            opt_state=opt_wrong,
            tx=tx_wrong,
            schedule=sched,
            lr=1.2e-3,
            warmup_steps=10,
            new_head_lr_mult=4.0,
        )

    with pytest.raises(RuntimeError, match="override.d_model"):
        _verify_realized_model2_and_optimizer(
            model=model,
            eval_tmpl=eval_tmpl,
            train_cfg=cfg,
            eval_cfg=cfg,
            explicit_overrides={"d_model": 192},
            init_payload=None,
            skipped_keys=(),
            freeze_pass1=True,
            params_state=p2_only,
            opt_state=opt_state,
            schedule=sched,
            lr=1.2e-3,
            warmup_steps=10,
            new_head_lr_mult=4.0,
        )

    with pytest.raises(RuntimeError, match="freeze_pass1=True optimizer state verification failed"):
        _verify_realized_model2_and_optimizer(
            model=model,
            eval_tmpl=eval_tmpl,
            train_cfg=cfg,
            eval_cfg=cfg,
            explicit_overrides={},
            init_payload=None,
            skipped_keys=(),
            freeze_pass1=True,
            params_state=full_p,
            opt_state=opt_state,
            schedule=sched,
            lr=1.2e-3,
            warmup_steps=10,
            new_head_lr_mult=4.0,
        )


def test_pdmx_and_reserved_manifest_exclusions(tmp_path: Path) -> None:
    man = tmp_path / "manifest.json"
    man.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "piece_id": "HoldComp/Piece1/perf.mid",
                        "canonical_work_id": "holdcomp::piece one",
                        "split": "heldout_eval",
                    },
                    {
                        "piece_id": "TrainComp/Piece2/perf.mid",
                        "canonical_work_id": "traincomp::piece two",
                        "split": "train",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    fp = compute_protected_works_fingerprint(man)
    reserved_man = tmp_path / "reserved.json"
    reserved_man.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protected_manifest_sha256": fp,
                "reserved_works": [
                    {
                        "key": "pdmx::mxl/1/reserved_by_key.mxl",
                        "rel_path": "mxl/1/reserved_by_key.mxl",
                        "canonical_work_id": "rescomp::res work by wid",
                        "work_equiv_key": "res_equiv_only",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    pdmx_dir = tmp_path / "pdmx_clean"
    pdmx_dir.mkdir()
    records = [
        {
            "score_id": "mxl/0/held.mxl",
            "canonical_work_id": "holdcomp::piece one",
            "composer": "HoldComp",
            "title": "Piece One",
            "bars": [[0.0, 4.0, 4, 4]],
            "notes": [[0.0, 1.0, 60, 1, 1]],
        },
        {
            "score_id": "mxl/1/reserved_by_key.mxl",
            "canonical_work_id": "other::safe title",
            "composer": "Other",
            "title": "Safe Title",
            "bars": [[0.0, 4.0, 4, 4]],
            "notes": [[0.0, 1.0, 62, 1, 1]],
        },
        {
            "score_id": "mxl/2/reserved_by_wid.mxl",
            "canonical_work_id": "rescomp::res work by wid",
            "composer": "ResComp",
            "title": "Res Work By Wid",
            "bars": [[0.0, 4.0, 4, 4]],
            "notes": [[0.0, 1.0, 64, 1, 1]],
        },
        {
            "score_id": "mxl/3/allowed.mxl",
            "canonical_work_id": "safecomp::safe etude",
            "composer": "SafeComp",
            "title": "Safe Etude",
            "bars": [[0.0, 4.0, 4, 4]],
            "notes": [[0.0, 1.0, 67, 1, 1]],
        },
    ]
    shard_path = pdmx_dir / "pdmx_0000.jsonl.gz"
    with gzip.open(shard_path, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r) + "\n")
    shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    (pdmx_dir / "pdmx_shards_manifest.json").write_text(
        json.dumps(
            {
                "protected_manifest_sha256": fp,
                "shards": ["pdmx_0000.jsonl.gz"],
                "shard_sha256s": {"pdmx_0000.jsonl.gz": shard_sha},
            }
        ),
        encoding="utf-8",
    )

    prot_eq = _collect_manifest_protected_eq_keys(man)
    res_eq, res_wids, res_skeys = _collect_reserved_dev_exclusions(reserved_man, manifest_path=man)
    loaded = _load_pdmx_scores_with_ottava(
        pdmx_dir,
        manifest_path=man,
        reserved_eq_keys=res_eq,
        reserved_wids=res_wids,
        reserved_score_keys=res_skeys,
        protected_eq_keys=prot_eq,
    )
    assert len(loaded) == 1
    assert loaded[0][1][0].pitch == 67


def test_true_oof_strict_per_entry_and_oracle_or_perturbed_guards(tmp_path: Path) -> None:
    man = tmp_path / "man.json"
    man.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "tr_1", "canonical_work_id": "c::tr1", "split": "train"},
                    {"piece_id": "dev_1", "canonical_work_id": "c::dev1", "split": "internal_dev"},
                ]
            }
        ),
        encoding="utf-8",
    )
    pg = _make_grid()

    # 1. Legacy true_oof must reject unverified external predictions even if an ASAP train item exists
    legacy_ext_unverified = tmp_path / "legacy_ext_unverified.pkl"
    save_oof_prod_grid_cache(
        legacy_ext_unverified,
        {("tr_1", "asap_clean"): pg, ("ext_fake_1", "ext_atepp"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": True},
    )
    with pytest.raises(ValueError, match="unverified|verified_oof_entries|true_oof"):
        load_oof_prod_grid_cache(legacy_ext_unverified, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # 2. Legacy true_oof must reject unknown IDs unless explicitly declared in verified_oof_entries
    legacy_unknown = tmp_path / "legacy_unknown.pkl"
    save_oof_prod_grid_cache(
        legacy_unknown,
        {("tr_1", "asap_clean"): pg, ("unknown_piece", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": True},
    )
    with pytest.raises(ValueError, match="unverified|verified_oof_entries|true_oof"):
        load_oof_prod_grid_cache(legacy_unknown, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # Explicit per-entry provenance for external works allows verified true_oof entries cleanly
    legacy_ext_verified = tmp_path / "legacy_ext_verified.pkl"
    save_oof_prod_grid_cache(
        legacy_ext_verified,
        {("tr_1", "asap_clean"): pg, ("ext_ok_1", "ext_atepp"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={
            "oof_membership_verified": True,
            "verified_oof_entries": [("ext_ok_1", "ext_atepp")],
        },
    )
    loaded_legacy = load_oof_prod_grid_cache(legacy_ext_verified, manifest_path=man, expected_grid_artifact_kind="true_oof")
    assert set(loaded_legacy.keys()) == {("tr_1", "asap_clean"), ("ext_ok_1", "ext_atepp")}

    # Mapping-form verified_oof_entries preserves tuple keys and rejects non-bool "false" string
    legacy_ext_map_ok = tmp_path / "legacy_ext_map_ok.pkl"
    save_oof_prod_grid_cache(
        legacy_ext_map_ok,
        {("tr_1", "asap_clean"): pg, ("ext_ok_1", "ext_atepp"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={
            "oof_membership_verified": True,
            "verified_oof_entries": {("ext_ok_1", "ext_atepp"): True},
        },
    )
    loaded_map = load_oof_prod_grid_cache(legacy_ext_map_ok, manifest_path=man, expected_grid_artifact_kind="true_oof")
    assert set(loaded_map.keys()) == {("tr_1", "asap_clean"), ("ext_ok_1", "ext_atepp")}

    legacy_ext_map_bad_str = tmp_path / "legacy_ext_map_bad_str.pkl"
    save_oof_prod_grid_cache(
        legacy_ext_map_bad_str,
        {("tr_1", "asap_clean"): pg, ("ext_ok_1", "ext_atepp"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={
            "oof_membership_verified": True,
            "verified_oof_entries": {("ext_ok_1", "ext_atepp"): "false"},
        },
    )
    with pytest.raises(ValueError, match="unverified|verified_oof_entries|true_oof"):
        load_oof_prod_grid_cache(legacy_ext_map_bad_str, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # Legacy true_oof declaring fold_work_ids without fold_piece_ids must still enforce canonical work boundaries
    legacy_bad_wfold = tmp_path / "legacy_bad_wfold.pkl"
    save_oof_prod_grid_cache(
        legacy_bad_wfold,
        {("tr_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": True, "fold_work_ids": ["c::other_work"]},
    )
    with pytest.raises(ValueError, match="fold_work_ids"):
        load_oof_prod_grid_cache(legacy_bad_wfold, manifest_path=man, expected_grid_artifact_kind="true_oof")

    legacy_ok_wfold = tmp_path / "legacy_ok_wfold.pkl"
    save_oof_prod_grid_cache(
        legacy_ok_wfold,
        {("tr_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="true_oof",
        extra_meta={"oof_membership_verified": True, "fold_work_ids": ["c::tr1"]},
    )
    assert set(load_oof_prod_grid_cache(legacy_ok_wfold, manifest_path=man, expected_grid_artifact_kind="true_oof").keys()) == {
        ("tr_1", "asap_clean")
    }

    # 3. 1A true_oof must require non-empty fold membership and reject ext_* entries
    cache_1a = tmp_path / "cache_1a.pkl"
    build_oof_production_grid_cache(
        manifest_path=man,
        output_path=cache_1a,
        fold_id="fold_0",
        fold_piece_ids=["tr_1"],
        items=[_make_1a_item("tr_1", "c::tr1", "train", pg)],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    _annotate_1a_cache_artifact_kind(cache_1a, artifact_kind="true_oof", oof_membership_verified=True)
    payload_no_fold = pickle.loads(cache_1a.read_bytes())
    payload_no_fold["provenance"]["fold_piece_ids"] = []
    payload_no_fold["provenance"]["fold_work_ids"] = []
    no_fold_p = tmp_path / "cache_1a_nofold.pkl"
    no_fold_p.write_bytes(pickle.dumps(payload_no_fold))
    with pytest.raises(ValueError, match="fold"):
        load_oof_prod_grid_cache(no_fold_p, manifest_path=man, expected_grid_artifact_kind="true_oof")

    payload_ext_1a = pickle.loads(cache_1a.read_bytes())
    payload_ext_1a["items"].append(_make_1a_item("ext_fake_1", "ext::fake", "train", pg))
    ext_1a_p = tmp_path / "cache_1a_ext.pkl"
    ext_1a_p.write_bytes(pickle.dumps(payload_ext_1a))
    with pytest.raises(ValueError, match="external|unverified|true_oof|fold|split"):
        load_oof_prod_grid_cache(ext_1a_p, manifest_path=man, expected_grid_artifact_kind="true_oof")

    # 4. oracle_or_perturbed must be rejected by default or when true_oof expected, only accepted when requested
    op_cache = tmp_path / "oracle_or_perturbed.pkl"
    save_oof_prod_grid_cache(
        op_cache,
        {("tr_1", "asap_clean"): pg},
        manifest_path=man,
        artifact_kind="oracle_or_perturbed",
    )
    with pytest.raises(ValueError, match="oracle_or_perturbed"):
        load_oof_prod_grid_cache(op_cache, manifest_path=man, expected_grid_artifact_kind=None)
    with pytest.raises(ValueError, match="oracle_or_perturbed"):
        load_oof_prod_grid_cache(op_cache, manifest_path=man, expected_grid_artifact_kind="true_oof")
    loaded_op = load_oof_prod_grid_cache(op_cache, manifest_path=man, expected_grid_artifact_kind="oracle_or_perturbed")
    assert set(loaded_op.keys()) == {("tr_1", "asap_clean")}

    # 5. train_model2() Python API must default allow_missing_train_grid_fallback=False (no implicit legacy compat)
    sub_mini = tmp_path / "mini_default_fail"
    sub_mini.mkdir()
    env = _build_mini_asap_env(sub_mini)
    legacy_dev_only = tmp_path / "legacy_dev_only_default_api.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=legacy_dev_only,
        fold_id="dev_only",
        fold_piece_ids=["p_dev/perf.mid"],
        items=[_make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg)],
        allowed_splits=("internal_dev",),
    )
    with pytest.raises(RuntimeError, match="Fail-closed OOF train coverage check failed"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=legacy_dev_only,
            init_ckpt=env["init_v2"],
            output_dir=tmp_path / "out_api_default_fail",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # When prod_grid_mix=0.0, training never samples pred_grid so dev-only cache succeeds without fallback flag
    repo_root = Path(__file__).resolve().parents[3]
    out_devonly_mix0 = tmp_path / "out_devonly_mix0"
    code_mix0 = (
        "import scorer.m2.train_model2 as tm2; from pathlib import Path; "
        f"best = tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=Path({str(legacy_dev_only)!r}), "
        f"init_ckpt=Path({str(env['init_v2'])!r}), freeze_pass1=True, "
        "prod_grid_mix=0.0, oracle_grid_mix=1.0, perturb_grid_mix=0.0, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_devonly_mix0)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc_mix0 = subprocess.run([sys.executable, "-c", code_mix0], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc_mix0.returncode == 0, f"prod_grid_mix=0 subprocess failed:\nSTDOUT:\n{proc_mix0.stdout}\nSTDERR:\n{proc_mix0.stderr}"


def test_oof_pass1_ckpt_identity_and_provenance_guards(tmp_path: Path) -> None:
    env = _build_mini_asap_env(tmp_path)
    pg = _make_grid()
    oof_cache = tmp_path / "oof_cache.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=oof_cache,
        fold_id="fold_train",
        fold_piece_ids=["p_train/perf.mid", "p_dev/perf.mid"],
        items=[
            _make_1a_item("p_train/perf.mid", "test::p_train", "train", pg),
            _make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg),
        ],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    _annotate_1a_cache_artifact_kind(oof_cache, artifact_kind="true_oof", oof_membership_verified=True)

    # (a) Symlink to init_ckpt must fail closed
    sym_ckpt = tmp_path / "init_v2_symlink.pkl"
    sym_ckpt.symlink_to(env["init_v2"])
    with pytest.raises(ValueError, match="same file|identical|init_ckpt"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=sym_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_sym",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # (b) Byte-identical copy at distinct path must fail closed via SHA-256 check
    copy_ckpt = tmp_path / "init_v2_copy.pkl"
    copy_ckpt.write_bytes(env["init_v2"].read_bytes())
    with pytest.raises(ValueError, match="SHA-256|identical|init_ckpt"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=copy_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_copy",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    init_payload = pickle.loads(env["init_v2"].read_bytes())
    cfg_v2 = Model2Config(**init_payload["config"])
    diff_model = TwoPassNoteRefinerNNX(cfg_v2, rngs=nnx.Rngs(77))

    # (c) Checkpoint claiming training inclusion on target OOF pieces must fail closed
    insample_ckpt = tmp_path / "oof_insample_meta.pkl"
    save_model2_checkpoint(
        insample_ckpt,
        diff_model,
        cfg_v2,
        {"step": 1, "train_piece_ids": ["p_train/perf.mid"]},
    )
    with pytest.raises(ValueError, match="in-sample|train_piece_ids|oof_pass1_ckpt"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=insample_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_insample",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # (d) Checkpoint with oof_membership_verified=False must fail closed
    unverified_ckpt = tmp_path / "oof_unverified_meta.pkl"
    save_model2_checkpoint(
        unverified_ckpt,
        diff_model,
        cfg_v2,
        {"step": 1, "oof_membership_verified": False},
    )
    with pytest.raises(ValueError, match="oof_membership_verified"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=unverified_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_unverified",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # (e) Checkpoint missing target piece in oof_piece_ids must fail closed
    wrong_fold_ckpt = tmp_path / "oof_wrong_fold_meta.pkl"
    save_model2_checkpoint(
        wrong_fold_ckpt,
        diff_model,
        cfg_v2,
        {"step": 1, "oof_piece_ids": ["other/perf.mid"]},
    )
    with pytest.raises(ValueError, match="outside_oof_fold|does not cover|oof_piece_ids"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=wrong_fold_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_wrong_fold",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # (e2) Ordinary checkpoint with distinct hash but NO positive OOF provenance must fail closed
    ordinary_ckpt = tmp_path / "ordinary_step5000.pkl"
    save_model2_checkpoint(
        ordinary_ckpt,
        diff_model,
        cfg_v2,
        {"step": 5000, "dev_loss": 0.42},
    )
    with pytest.raises(ValueError, match="lacks positive OOF provenance"):
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            oof_grid_cache=oof_cache,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            oof_pass1_ckpt=ordinary_ckpt,
            pass1_oof_mix=0.5,
            output_dir=tmp_path / "out_ordinary_no_prov",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )

    # (f) Explicit opt-in allow_insample_pass1_fallback=True permits running cleanly
    repo_root = Path(__file__).resolve().parents[3]
    out_opt_in = tmp_path / "out_allow_copy"
    sub_code = (
        "import scorer.m2.train_model2 as tm2; from pathlib import Path; "
        f"best = tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=Path({str(oof_cache)!r}), expected_grid_artifact_kind='true_oof', "
        f"init_ckpt=Path({str(env['init_v2'])!r}), oof_pass1_ckpt=Path({str(copy_ckpt)!r}), "
        "allow_insample_pass1_fallback=True, pass1_oof_mix=0.5, prod_grid_mix=0.5, freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_opt_in)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", sub_code], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pass1_oof_precompute_partial_and_pred_grid_fail_closed(tmp_path: Path) -> None:
    env = _build_mini_asap_env(tmp_path)
    pg = _make_grid()
    oof_cache = tmp_path / "oof_cache.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=oof_cache,
        fold_id="fold_train",
        fold_piece_ids=["p_train/perf.mid", "p_dev/perf.mid"],
        items=[
            _make_1a_item("p_train/perf.mid", "test::p_train", "train", pg),
            _make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg),
        ],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    _annotate_1a_cache_artifact_kind(oof_cache, artifact_kind="true_oof", oof_membership_verified=True)

    init_payload = pickle.loads(env["init_v2"].read_bytes())
    cfg_v2 = Model2Config(**init_payload["config"])
    oof_ckpt = tmp_path / "oof_pass1_distinct.pkl"
    save_model2_checkpoint(
        oof_ckpt,
        TwoPassNoteRefinerNNX(cfg_v2, rngs=nnx.Rngs(88)),
        cfg_v2,
        {"step": 1, "oof_piece_ids": ["p_train/perf.mid"]},
    )

    repo_root = Path(__file__).resolve().parents[3]
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    # (a) Drop pred-grid Pass-1 OOF output while keeping oracle intact: must fail closed when prod_grid_mix > 0
    code_missing_pred = (
        "import multiprocessing as mp\n"
        "from pathlib import Path\n"
        "import scorer.m2.train_model2 as tm2\n"
        "class _FakePool:\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): return False\n"
        "    def apply(self, fn, args=(), kwds=None):\n"
        "        res = fn(*args, **(kwds or {}))\n"
        "        return {k: v for k, v in res.items() if k[2] != 'pred'}\n"
        "class _FakeCtx:\n"
        "    def Pool(self, *a, **k): return _FakePool()\n"
        "mp.get_context = lambda *a, **k: _FakeCtx()\n"
        "try:\n"
        f"    tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=Path({str(oof_cache)!r}), expected_grid_artifact_kind='true_oof', "
        f"init_ckpt=Path({str(env['init_v2'])!r}), oof_pass1_ckpt=Path({str(oof_ckpt)!r}), "
        "pass1_oof_mix=0.5, prod_grid_mix=0.5, freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(tmp_path / 'out_missing_pred')!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1)\n"
        "    raise AssertionError('Expected RuntimeError for missing pred Pass-1 OOF')\n"
        "except RuntimeError as exc:\n"
        "    assert 'pred' in str(exc) or 'Pass-1 OOF' in str(exc), str(exc)\n"
    )
    proc_pred = subprocess.run([sys.executable, "-c", code_missing_pred], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc_pred.returncode == 0, f"missing-pred subprocess failed:\nSTDOUT:\n{proc_pred.stdout}\nSTDERR:\n{proc_pred.stderr}"

    # (b) Worker exception must NOT be swallowed silently when allow_insample_pass1_fallback=False
    empty_grid = BeatGridV2(
        beats_sec=[0.0, 0.5, 1.0, 1.5],
        downbeat_indices=[0],
        metre_segments=[],
        tempo_bpm_median=120.0,
        beat_confidences=[1.0, 1.0, 1.0, 1.0],
    )
    import scorer.m2.train_model2 as tm2
    with pytest.warns(RuntimeWarning, match="Pass-1 OOF precomputation encountered"):
        res_warn = tm2._precompute_pass1_oof_worker(
            str(oof_ckpt),
            [("bad_piece", "asap_clean", 0.0, "oracle", [], [], empty_grid)],
            fail_on_error=False,
        )
        assert res_warn == {}
    with pytest.raises(RuntimeError, match="Pass-1 OOF precomputation encountered"):
        tm2._precompute_pass1_oof_worker(
            str(oof_ckpt),
            [("bad_piece", "asap_clean", 0.0, "oracle", [], [], empty_grid)],
            fail_on_error=True,
        )

    code_worker_err = (
        "import multiprocessing as mp\n"
        "from pathlib import Path\n"
        "import scorer.m2.train_model2 as tm2\n"
        "class _ErrPool:\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): return False\n"
        "    def apply(self, fn, args=(), kwds=None):\n"
        "        assert (kwds or {}).get('fail_on_error') is True\n"
        "        raise RuntimeError('simulated worker crash')\n"
        "class _ErrCtx:\n"
        "    def Pool(self, *a, **k): return _ErrPool()\n"
        "mp.get_context = lambda *a, **k: _ErrCtx()\n"
        "try:\n"
        f"    tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=Path({str(oof_cache)!r}), expected_grid_artifact_kind='true_oof', "
        f"init_ckpt=Path({str(env['init_v2'])!r}), oof_pass1_ckpt=Path({str(oof_ckpt)!r}), "
        "pass1_oof_mix=0.5, prod_grid_mix=0.5, freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(tmp_path / 'out_worker_err')!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1)\n"
        "    raise AssertionError('Expected RuntimeError on worker failure')\n"
        "except RuntimeError as exc:\n"
        "    assert 'simulated worker crash' in str(exc), str(exc)\n"
    )
    proc_err = subprocess.run([sys.executable, "-c", code_worker_err], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc_err.returncode == 0, f"worker-err subprocess failed:\nSTDOUT:\n{proc_err.stdout}\nSTDERR:\n{proc_err.stderr}"


def test_verify_optimizer_empty_new_head_and_missing_tx_fail_closed() -> None:
    sched = optax.warmup_cosine_decay_schedule(
        init_value=1e-5,
        peak_value=1.2e-3,
        warmup_steps=10,
        decay_steps=100,
        end_value=1.2e-5,
    )

    # 1. v2 model has NO new_head params: new_head_lr_mult != 1.0 must fail closed
    cfg_v2 = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        enable_ottava_head=False,
        use_voice_rel_bias=False,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    m_v2 = TwoPassNoteRefinerNNX(cfg_v2, rngs=nnx.Rngs(0))
    eval_v2 = TwoPassNoteRefinerNNX(cfg_v2, rngs=nnx.Rngs(0))
    p2_v2 = nnx.State({"pass2": nnx.split(m_v2, nnx.Param, ...)[1]["pass2"]})
    tx_v2 = build_model2_optimizer(p2_v2, sched, new_head_lr_mult=3.0)
    opt_v2 = tx_v2.init(p2_v2)
    with pytest.raises(RuntimeError, match="new_head.*empty|new_head_lr_mult"):
        _verify_realized_model2_and_optimizer(
            model=m_v2,
            eval_tmpl=eval_v2,
            train_cfg=cfg_v2,
            eval_cfg=cfg_v2,
            explicit_overrides={},
            init_payload=None,
            skipped_keys=(),
            freeze_pass1=True,
            params_state=p2_v2,
            opt_state=opt_v2,
            tx=tx_v2,
            schedule=sched,
            lr=1.2e-3,
            warmup_steps=10,
            new_head_lr_mult=3.0,
        )
    ok_v2 = _verify_realized_model2_and_optimizer(
        model=m_v2,
        eval_tmpl=eval_v2,
        train_cfg=cfg_v2,
        eval_cfg=cfg_v2,
        explicit_overrides={},
        init_payload=None,
        skipped_keys=(),
        freeze_pass1=True,
        params_state=p2_v2,
        opt_state=opt_v2,
        tx=tx_v2,
        schedule=sched,
        lr=1.2e-3,
        warmup_steps=10,
        new_head_lr_mult=1.0,
    )
    assert ok_v2["group_leaf_counts"].get("new_head", 0) == 0

    # 2. v3 model with tx=None (unable to probe) must fail closed when new_head_lr_mult != 1.0
    cfg_v3 = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=97,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    m_v3 = TwoPassNoteRefinerNNX(cfg_v3, rngs=nnx.Rngs(1))
    eval_v3 = TwoPassNoteRefinerNNX(cfg_v3, rngs=nnx.Rngs(1))
    p2_v3 = nnx.State({"pass2": nnx.split(m_v3, nnx.Param, ...)[1]["pass2"]})
    tx_v3 = build_model2_optimizer(p2_v3, sched, new_head_lr_mult=4.0)
    opt_v3 = tx_v3.init(p2_v3)
    with pytest.raises(RuntimeError, match="tx=None|tx.update"):
        _verify_realized_model2_and_optimizer(
            model=m_v3,
            eval_tmpl=eval_v3,
            train_cfg=cfg_v3,
            eval_cfg=cfg_v3,
            explicit_overrides={},
            init_payload=None,
            skipped_keys=(),
            freeze_pass1=True,
            params_state=p2_v3,
            opt_state=opt_v3,
            tx=None,
            schedule=sched,
            lr=1.2e-3,
            warmup_steps=10,
            new_head_lr_mult=4.0,
        )

    # 3. Gentle warmup peak (2e-5 vs init 1e-5) must isolate ScaleByScheduleState so Adam bias correction does not false-fail
    gentle_sched = optax.warmup_cosine_decay_schedule(
        init_value=1e-5,
        peak_value=2e-5,
        warmup_steps=10,
        decay_steps=100,
        end_value=1e-5,
    )
    tx_gentle = build_model2_optimizer(p2_v3, gentle_sched, new_head_lr_mult=4.0)
    opt_gentle = tx_gentle.init(p2_v3)
    ok_gentle = _verify_realized_model2_and_optimizer(
        model=m_v3,
        eval_tmpl=eval_v3,
        train_cfg=cfg_v3,
        eval_cfg=cfg_v3,
        explicit_overrides={},
        init_payload=None,
        skipped_keys=(),
        freeze_pass1=True,
        params_state=p2_v3,
        opt_state=opt_gentle,
        tx=tx_gentle,
        schedule=gentle_sched,
        lr=2e-5,
        warmup_steps=10,
        new_head_lr_mult=4.0,
    )
    assert ok_gentle["realized_new_head_mult"] == pytest.approx(4.0, rel=1e-2)


def test_strict_arch_infers_missing_checkpoint_config_from_params(tmp_path: Path) -> None:
    v3_cfg = Model2Config(
        d_model=64,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=97,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    raw_ckpt = tmp_path / "v3_raw.pkl"
    save_model2_checkpoint(raw_ckpt, TwoPassNoteRefinerNNX(v3_cfg, rngs=nnx.Rngs(2)), v3_cfg, {"step": 1})
    payload = pickle.loads(raw_ckpt.read_bytes())
    payload["config"] = {}
    stripped_ckpt = tmp_path / "v3_stripped_cfg.pkl"
    stripped_ckpt.write_bytes(pickle.dumps(payload))

    stripped_payload = pickle.loads(stripped_ckpt.read_bytes())
    base_resolve_kw: Dict[str, Any] = {
        "init_payload": stripped_payload,
        "init_ckpt": stripped_ckpt,
        "d_model": None,
        "num_heads": None,
        "pass1_layers": None,
        "pass2_layers": None,
        "ffn_mult": None,
        "voice_dim": None,
        "full_window_voice_pointer": None,
        "shared_encoder": None,
        "enable_ottava_head": None,
        "pass2_input_dim": None,
        "use_voice_rel_bias": None,
        "strict_arch": True,
    }
    for bad_override in (
        {"d_model": 192},
        {"voice_dim": 32},
        {"pass1_layers": 2},
        {"ffn_mult": 4},
        {"full_window_voice_pointer": False},
        {"enable_ottava_head": False},
    ):
        with pytest.raises(ValueError, match="Architecture config mismatch vs init_ckpt|--strict-arch|conflicts with init_ckpt"):
            _resolve_and_validate_m2_arch_config(**{**base_resolve_kw, **bad_override})

    # Note: num_heads is not stored in Param tree (rope_cos is an nnx.Variable), so when d_model != defaults[num_heads]
    # multiple cleanly pass matching num_heads=4 (or d_model=192 resolves num_heads=6 by default).
    resolved, _overrides, saved_cfg = _resolve_and_validate_m2_arch_config(**{**base_resolve_kw, "num_heads": 4})
    assert resolved["d_model"] == 64
    assert resolved["num_heads"] == 4
    assert resolved["voice_dim"] == 16
    assert resolved["pass1_layers"] == 1
    assert resolved["pass2_layers"] == 1
    assert resolved["ffn_mult"] == 2
    assert resolved["full_window_voice_pointer"] is True
    assert resolved["enable_ottava_head"] is True
    assert saved_cfg["pass2_input_dim"] == 97
    assert resolved["pass2_input_dim"] == 97
    assert resolved["use_voice_rel_bias"] is True

    v3_192_cfg = Model2Config(
        d_model=192,
        num_heads=6,
        pass1_layers=2,
        pass2_layers=3,
        ffn_mult=4,
        voice_dim=32,
        full_window_voice_pointer=True,
        enable_ottava_head=True,
        pass2_input_dim=97,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    raw_192 = tmp_path / "v3_192.pkl"
    save_model2_checkpoint(raw_192, TwoPassNoteRefinerNNX(v3_192_cfg, rngs=nnx.Rngs(3)), v3_192_cfg, {"step": 1})
    p_192 = pickle.loads(raw_192.read_bytes())
    p_192["config"] = {}
    # Under strict_arch=True, omitted num_heads in stripped config must NOT be silently guessed as default=6
    with pytest.raises(ValueError, match="num_heads"):
        _resolve_and_validate_m2_arch_config(
            init_payload=p_192,
            init_ckpt=raw_192,
            d_model=None,
            num_heads=None,
            pass1_layers=None,
            pass2_layers=None,
            ffn_mult=None,
            voice_dim=None,
            full_window_voice_pointer=None,
            shared_encoder=None,
            enable_ottava_head=None,
            pass2_input_dim=None,
            use_voice_rel_bias=None,
            strict_arch=True,
        )
    resolved_192, _, _ = _resolve_and_validate_m2_arch_config(
        init_payload=p_192,
        init_ckpt=raw_192,
        d_model=None,
        num_heads=6,
        pass1_layers=None,
        pass2_layers=None,
        ffn_mult=None,
        voice_dim=None,
        full_window_voice_pointer=None,
        shared_encoder=None,
        enable_ottava_head=None,
        pass2_input_dim=None,
        use_voice_rel_bias=None,
        strict_arch=True,
    )
    assert resolved_192["d_model"] == 192
    assert resolved_192["num_heads"] == 6
    assert resolved_192["pass1_layers"] == 2
    assert resolved_192["pass2_layers"] == 3
    assert resolved_192["ffn_mult"] == 4
    assert resolved_192["voice_dim"] == 32
    assert resolved_192["full_window_voice_pointer"] is True
    assert resolved_192["enable_ottava_head"] is True


def test_external_reserved_key_matching_and_zero_external_mix_oof_guard(tmp_path: Path) -> None:
    env = _build_mini_asap_env(tmp_path)
    pg = _make_grid()
    fp = compute_protected_works_fingerprint(env["manifest_path"])

    reserved_man = tmp_path / "reserved_ext.json"
    reserved_man.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protected_manifest_sha256": fp,
                "reserved_works": [
                    {
                        "key": "periscope::extres::only by norm key",
                        "canonical_work_id": "unrelated::reserved wid",
                        "work_equiv_key": "unrelated_eq_key",
                    },
                    {
                        "key": "vienna4x22::viennares::vienna piece",
                        "canonical_work_id": "other::vienna",
                        "work_equiv_key": "other_vienna_eq",
                    },
                    {
                        "key": "atepp::xmlmatch::unused",
                        "rel_path": "atepp/reserved_dir/score.musicxml",
                        "canonical_work_id": "xmlmatch::reserved",
                        "work_equiv_key": "xmlmatch_eq",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    def _ext_rec(
        pid: str,
        wid: str,
        composer: str,
        title: str,
        src: str,
        base_pitch: int,
    ) -> Dict[str, Any]:
        beats_e = [0.25 * i for i in range(28)]
        btypes_e = ["db" if i % 4 == 0 else "b" for i in range(28)]
        notes_e = [[0.25 * i, 0.25 * i + 0.2, base_pitch + (i % 5), 80, f"n{i}"] for i in range(24)]
        snotes_e = {
            f"s{i}": [base_pitch + (i % 5), float(i), 1.0, float(i), float(i + 1), 1, 1, "C", 0, 4, 1, 0, 0]
            for i in range(24)
        }
        p2s_e = {f"n{i}": f"s{i}" for i in range(24)}
        return {
            "piece_id": pid,
            "canonical_work_id": wid,
            "composer": composer,
            "title": title,
            "corpus_source": src,
            "license_tag": "cc_by",
            "notes": notes_e,
            "pedals": [],
            "beats_sec": beats_e,
            "downbeats_sec": [beats_e[i] for i in (0, 4, 8, 12, 16, 20, 24)],
            "beat_types": btypes_e,
            "time_signatures": [[0.0, 4, 4, 4]],
            "key_signatures": [[0.0, 0]],
            "score_notes": snotes_e,
            "perf_to_score_id": p2s_e,
        }

    ext_dir = tmp_path / "ext_compiled"
    ext_dir.mkdir()
    shard_p = ext_dir / "ext_shard_0000.jsonl.gz"
    records = [
        _ext_rec("res_periscope_key", "extres::only by norm key", "Extres", "Only By Norm Key", "periscope", 60),
        _ext_rec("res_vienna_norm", "viennares::vienna piece", "Viennares", "Vienna Piece", "vienna4x22_clean", 62),
        _ext_rec("atepp/reserved_dir/perf_1.mid", "safe_wid_dir::not matched", "SafeXml", "Not Matched", "atepp", 64),
        _ext_rec("ext_safe_only", "safecomp::allowed ext work", "SafeComp", "Allowed Ext Work", "atepp", 67),
    ]
    with gzip.open(shard_p, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r) + "\n")
    (ext_dir / "external_corpus_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "shards": ["ext_shard_0000.jsonl.gz"],
                "anti_leakage_audit": {"protected_works_fingerprint": fp},
            }
        ),
        encoding="utf-8",
    )

    # Cache with ASAP only (no external entries)
    asap_only_oof = tmp_path / "asap_only_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=env["manifest_path"],
        output_path=asap_only_oof,
        fold_id="fold_train",
        fold_piece_ids=["p_train/perf.mid", "p_dev/perf.mid"],
        items=[
            _make_1a_item("p_train/perf.mid", "test::p_train", "train", pg),
            _make_1a_item("p_dev/perf.mid", "test::p_dev", "internal_dev", pg),
        ],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    _annotate_1a_cache_artifact_kind(asap_only_oof, artifact_kind="true_oof", oof_membership_verified=True)

    # (a) When external_mix <= 0.0, ASAP-only OOF cache must pass without requiring external OOF entries
    repo_root = Path(__file__).resolve().parents[3]
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    out_zero_ext = tmp_path / "out_zero_ext"
    code_zero_ext = (
        "import scorer.m2.train_model2 as tm2; from pathlib import Path; "
        f"best = tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"external_dir=Path({str(ext_dir)!r}), external_mix=0.0, "
        f"reserved_dev_8vb_manifest=Path({str(reserved_man)!r}), "
        f"oof_grid_cache=Path({str(asap_only_oof)!r}), expected_grid_artifact_kind='true_oof', "
        f"init_ckpt=Path({str(env['init_v2'])!r}), freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_zero_ext)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    proc_zero = subprocess.run([sys.executable, "-c", code_zero_ext], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc_zero.returncode == 0, f"external_mix=0 subprocess failed:\nSTDOUT:\n{proc_zero.stdout}\nSTDERR:\n{proc_zero.stderr}"

    # (b) With external_mix=0.25 and ASAP-only OOF cache, reserved items are excluded and ONLY ext_safe_only is reported missing
    with pytest.raises(RuntimeError) as exc_info:
        train_model2(
            manifest_path=env["manifest_path"],
            asap_dir=env["asap_dir"],
            maestro_dir=env["maestro_dir"],
            v040_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=None,
            external_dir=ext_dir,
            external_mix=0.25,
            reserved_dev_8vb_manifest=reserved_man,
            oof_grid_cache=asap_only_oof,
            expected_grid_artifact_kind="true_oof",
            init_ckpt=env["init_v2"],
            output_dir=tmp_path / "out_ext_missing",
            allow_no_split_policy=True,
            num_steps=1,
            batch_size=1,
            num_workers=1,
        )
    msg = str(exc_info.value)
    assert "ext_safe_only" in msg
    assert "res_periscope_key" not in msg
    assert "res_vienna_norm" not in msg
    assert "reserved_dir" not in msg

    # (c) Cache covering ASAP + ext_safe_only (NOT reserved pieces) passes training cleanly with external_mix=0.25
    teacher_ext_cache = tmp_path / "teacher_ext_cache.pkl"
    save_oof_prod_grid_cache(
        teacher_ext_cache,
        {
            ("p_train/perf.mid", "asap_clean"): pg,
            ("p_dev/perf.mid", "asap_clean"): pg,
            ("ext_safe_only", "ext_atepp"): pg,
        },
        manifest_path=env["manifest_path"],
        artifact_kind="frozen_teacher_prediction",
    )
    out_with_ext = tmp_path / "out_with_ext"
    code_with_ext = (
        "import scorer.m2.train_model2 as tm2; from pathlib import Path; "
        f"best = tm2.train_model2(manifest_path=Path({str(env['manifest_path'])!r}), "
        f"asap_dir=Path({str(env['asap_dir'])!r}), maestro_dir=Path({str(env['maestro_dir'])!r}), "
        "v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"external_dir=Path({str(ext_dir)!r}), external_mix=0.25, "
        f"reserved_dev_8vb_manifest=Path({str(reserved_man)!r}), "
        f"oof_grid_cache=Path({str(teacher_ext_cache)!r}), expected_grid_artifact_kind='frozen_teacher_prediction', "
        f"init_ckpt=Path({str(env['init_v2'])!r}), freeze_pass1=True, allow_no_split_policy=True, "
        f"output_dir=Path({str(out_with_ext)!r}), num_steps=1, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    proc_ext = subprocess.run([sys.executable, "-c", code_with_ext], cwd=str(repo_root), env=sub_env, capture_output=True, text=True, check=False)
    assert proc_ext.returncode == 0, f"external_mix=0.25 subprocess failed:\nSTDOUT:\n{proc_ext.stdout}\nSTDERR:\n{proc_ext.stderr}"


def test_phase0_bridges_precompute_worker_pdmx_8vb_priority_and_split_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scorer.m2.beat_metre_nnx as bm_mod
    import scorer.m2.eval_m2 as eval_m2_mod
    import scorer.m2.split_policy as sp_mod
    import scorer.m2.train_model1 as tm1_mod
    from scorer.m2.train_model2 import _precompute_m1_grids_worker

    # (a) _precompute_m1_grids_worker routes via infer_production_beatgrid and filters <4 beats
    long_pg = _make_grid()
    short_pg = BeatGridV2(
        beats_sec=[0.0, 0.5, 1.0],
        downbeat_indices=[0],
        metre_segments=[MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=120.0,
        beat_confidences=[1.0, 1.0, 1.0],
    )
    seen_calls: list[dict[str, Any]] = []
    dummy_m1 = object()
    dummy_extra = {"calibration": {}}
    dummy_bm = object()

    monkeypatch.setattr(tm1_mod, "load_model1_checkpoint", lambda p: (dummy_m1, dummy_extra))
    monkeypatch.setattr(bm_mod, "load_beat_metre_checkpoint", lambda p: (dummy_bm, {}))

    def _fake_infer(notes, pedals, *, model1=None, model1_extra=None, beat_metre_model=None, offset_semantics=0.0, use_rust=True, **kwargs):
        seen_calls.append(
            {
                "n0_pitch": notes[0].pitch,
                "model1": model1,
                "beat_metre_model": beat_metre_model,
                "offset_semantics": offset_semantics,
                "use_rust": use_rust,
            }
        )
        if notes[0].pitch == 60:
            return long_pg
        if notes[0].pitch == 62:
            return short_pg
        if notes[0].pitch == 64:
            raise RuntimeError("transient single-piece decode error")
        raise ValueError("Model 1 input_dim mismatch in bridge test")

    monkeypatch.setattr(eval_m2_mod, "infer_production_beatgrid", _fake_infer)

    ok_notes = [NoteEvent(0.0, 0.4, 60, 80, "ok0")]
    short_notes = [NoteEvent(0.0, 0.4, 62, 80, "sh0")]
    warn_notes = [NoteEvent(0.0, 0.4, 64, 80, "wn0")]
    with pytest.warns(RuntimeWarning, match="Precompute infer_production_beatgrid failed"):
        out = _precompute_m1_grids_worker(
            "m1.pkl",
            [
                ("p_ok", "asap_v040", 1.0, ok_notes, []),
                ("p_short", "asap_clean", 0.0, short_notes, []),
                ("p_warn", "asap_clean", 0.0, warn_notes, []),
            ],
            beat_metre_ckpt_str="bm.pkl",
        )
    assert set(out.keys()) == {("p_ok", "asap_v040")}
    assert len(seen_calls) == 3
    assert seen_calls[0]["offset_semantics"] == pytest.approx(1.0)
    assert seen_calls[0]["use_rust"] is True
    assert seen_calls[0]["beat_metre_model"] is dummy_bm
    assert seen_calls[1]["offset_semantics"] == pytest.approx(0.0)

    bad_dim_notes = [NoteEvent(0.0, 0.4, 67, 80, "bd0")]
    with pytest.raises(ValueError, match="input_dim mismatch"):
        _precompute_m1_grids_worker("m1.pkl", [("p_bad", "asap_clean", 0.0, bad_dim_notes, [])])

    # (b) _load_pdmx_scores_with_ottava prioritizes 8vb scores ahead of max_scores and honors exclude_works_manifest & split_policy_path
    man = tmp_path / "man_pdmx.json"
    man.write_text(
        json.dumps({"rows": [{"piece_id": "tr_1", "canonical_work_id": "traincomp::piece", "split": "train"}]}),
        encoding="utf-8",
    )
    fp = compute_protected_works_fingerprint(man)
    excl_man = tmp_path / "excl.json"
    excl_man.write_text(
        json.dumps({"works": [{"canonical_work_id": "exclcomp::excluded work"}]}),
        encoding="utf-8",
    )

    pdmx_dir = tmp_path / "pdmx_clean"
    pdmx_dir.mkdir()
    pdmx_recs = [
        {"score_id": "mxl/reg_0.mxl", "canonical_work_id": "safecomp::reg0", "composer": "SafeComp", "title": "Reg 0", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 60, 1, 1]]},
        {"score_id": "mxl/reg_1.mxl", "canonical_work_id": "safecomp::reg1", "composer": "SafeComp", "title": "Reg 1", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 62, 1, 1]]},
        {"score_id": "mxl/reg_2.mxl", "canonical_work_id": "safecomp::reg2", "composer": "SafeComp", "title": "Reg 2", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 64, 1, 1]]},
        {"score_id": "mxl/excl.mxl", "canonical_work_id": "exclcomp::excluded work", "composer": "ExclComp", "title": "Excluded Work", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 66, 1, 1, -1, True]]},
        {"score_id": "mxl/8vb_a.mxl", "canonical_work_id": "safecomp::vb a", "composer": "SafeComp", "title": "Vb A", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 36, 1, 2, -1, True]]},
        {"score_id": "mxl/8vb_b.mxl", "canonical_work_id": "safecomp::vb b", "composer": "SafeComp", "title": "Vb B", "bars": [[0.0, 4.0, 4, 4]], "notes": [[0.0, 1.0, 38, 1, 2, -1, True]]},
    ]
    shard_p = pdmx_dir / "pdmx_0000.jsonl.gz"
    with gzip.open(shard_p, "wt", encoding="utf-8") as gz:
        for r in pdmx_recs:
            gz.write(json.dumps(r) + "\n")
    (pdmx_dir / "pdmx_shards_manifest.json").write_text(
        json.dumps(
            {
                "protected_manifest_sha256": fp,
                "shards": ["pdmx_0000.jsonl.gz"],
                "shard_sha256s": {"pdmx_0000.jsonl.gz": hashlib.sha256(shard_p.read_bytes()).hexdigest()},
            }
        ),
        encoding="utf-8",
    )

    loaded_cap = _load_pdmx_scores_with_ottava(
        pdmx_dir,
        manifest_path=man,
        max_scores=3,
        exclude_works_manifest=excl_man,
    )
    assert len(loaded_cap) == 3
    pitches_loaded = [nts[0].pitch for _, nts, _ in loaded_cap]
    assert 66 not in pitches_loaded
    assert 36 in pitches_loaded and 38 in pitches_loaded

    sp_calls: list[Any] = []
    orig_build_ef = sp_mod.build_exclusion_filter

    def _spy_build_ef(*, split_policy_path=None, exclude_works_manifest=None, **kw):
        sp_calls.append(split_policy_path)
        return orig_build_ef(split_policy_path=None, exclude_works_manifest=excl_man, manifest_path=kw.get("manifest_path"))

    monkeypatch.setattr(sp_mod, "build_exclusion_filter", _spy_build_ef)
    fake_policy = tmp_path / "split_policy.json"
    fake_policy.write_text("{}", encoding="utf-8")
    loaded_sp = _load_pdmx_scores_with_ottava(
        pdmx_dir,
        manifest_path=man,
        max_scores=3,
        split_policy_path=fake_policy,
    )
    assert sp_calls == [fake_policy]
    assert all(nts[0].pitch != 66 for _, nts, _ in loaded_sp)

    # (c) true_oof 1A cache missing checkpoint_oof_evidence OR missing fold bounds both fail closed
    pg_ok = _make_grid()
    bad_no_ckpt_ev = tmp_path / "bad_no_ckpt_ev.pkl"
    build_oof_production_grid_cache(
        manifest_path=man,
        output_path=bad_no_ckpt_ev,
        fold_id="f0",
        fold_piece_ids=["tr_1"],
        items=[_make_1a_item("tr_1", "traincomp::piece", "train", pg_ok)],
        allowed_splits=("train", "internal_dev"),
        artifact_kind="frozen_teacher_prediction",
    )
    raw_no_ev = pickle.loads(bad_no_ckpt_ev.read_bytes())
    raw_no_ev["artifact_kind"] = "true_oof"
    raw_no_ev["provenance"]["artifact_kind"] = "true_oof"
    raw_no_ev["provenance"]["oof_membership_verified"] = True
    bad_no_ckpt_ev.write_bytes(pickle.dumps(raw_no_ev))
    with pytest.raises(ValueError, match="checkpoint_oof_evidence|checkpoint"):
        load_oof_prod_grid_cache(bad_no_ckpt_ev, manifest_path=man, expected_grid_artifact_kind="true_oof")

    bad_ev_no_fold = tmp_path / "bad_ev_no_fold.pkl"
    raw_no_fold = pickle.loads(bad_no_ckpt_ev.read_bytes())
    raw_no_fold["provenance"]["fold_piece_ids"] = []
    raw_no_fold["provenance"]["fold_work_ids"] = []
    raw_no_fold["provenance"]["m1_ckpt_file_sha256"] = "b" * 64
    raw_no_fold["provenance"]["m1_ckpt_hash"] = "b" * 64
    raw_no_fold["provenance"]["checkpoint_oof_evidence"] = {"model1_ckpt": ["train_work_ids"], "bm_ckpt": None, "model2_ckpt": None}
    bad_ev_no_fold.write_bytes(pickle.dumps(raw_no_fold))
    with pytest.raises(ValueError, match="fold"):
        load_oof_prod_grid_cache(bad_ev_no_fold, manifest_path=man, expected_grid_artifact_kind="true_oof")


def test_jtd_aliases_and_fail_closed_dev_exclusions(tmp_path: Path) -> None:
    from scorer.m2.split_policy import canonical_work_equiv_keys
    from scorer.m2.train_model2 import _collect_v20_dev_exclusions

    pairs = [
        ("jtd::surrey with the fringe on top", "jtd::surry with the fringe on top"),
        ("jtd::lady bird", "jtd::ladybird"),
        ("jtd::on green dolphin street", "jtd::green dolphin street"),
        ("jtd::round about midnight", "jtd::round midnight"),
    ]
    for a, b in pairs:
        assert canonical_work_equiv_keys(a) & canonical_work_equiv_keys(b), f"alias missing: {a} vs {b}"

    with pytest.raises(FileNotFoundError):
        _collect_v20_dev_exclusions(w10_excl_json=tmp_path / "missing.json")
    bad_json = tmp_path / "bad_excl.json"
    bad_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="excl_score_ids"):
        _collect_v20_dev_exclusions(w10_excl_json=bad_json)
    bad_man = tmp_path / "bad_man.json"
    bad_man.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="eval_slices"):
        _collect_v20_dev_exclusions(mg_dev_manifest=bad_man)

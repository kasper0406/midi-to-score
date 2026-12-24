"""Phase 3 export & Core ML contract tests: ordered-tuple StableHLO, v2 runtime_config.json, and strict validator."""

from __future__ import annotations

import copy
import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import convert_coreml
from scorer import _native
from scorer.m2.beat_metre_nnx import (
    BeatMetreConfig,
    BeatMetreTransformerNNX,
    refine_grid_with_beat_metre,
    save_beat_metre_checkpoint,
)
from scorer.m2.export_nnx import (
    MODEL_IO_CONTRACTS,
    RUNTIME_CONFIG_ENGINE_ABI,
    RUNTIME_CONFIG_MODEL_VERSION,
    RUNTIME_CONFIG_SCHEMA_VERSION,
    BeatMetreRefinerConfig,
    _extract_beat_metre_refiner_defaults,
    audit_stablehlo_mlir,
    build_ios_runtime_config,
    export_nnx_to_stablehlo,
    export_trained_checkpoints,
    resolve_model_io_contract,
    validate_runtime_config,
)
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.train_model1 import save_nnx_checkpoint
from scorer.m2.train_model2 import save_model2_checkpoint
from scorer.m2.vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_V4,
    M1_GLOBAL_DIM,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M2_PASS1_DIM,
    M2_PASS2_DIM_V3,
    M2_PASS2_DIM_V4,
)


def _export_all_four_models(
    out_dir: Path,
    *,
    m1_input_dim: int = M1_INPUT_DIM_V7,
    m1_global_tokens: int = 8,
    bm_feature_dim: int = BM_FEATURE_DIM_V4,
    shared_encoder: bool = True,
    enable_ottava_head: bool = True,
    pass2_input_dim: int = M2_PASS2_DIM_V4,
) -> Tuple[Dict[str, Any], SymbolicBeatTrackerNNX, BeatMetreTransformerNNX, TwoPassNoteRefinerNNX]:
    rngs = nnx.Rngs(0)
    m1 = SymbolicBeatTrackerNNX(
        Model1Config(
            window_frames=16,
            input_dim=m1_input_dim,
            skip_dim=16,
            d_model=32,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
            global_tokens=m1_global_tokens,
            global_dim=M1_GLOBAL_DIM,
            cross_pos_dim=16,
        ),
        rngs=rngs,
    )
    bm = BeatMetreTransformerNNX(
        BeatMetreConfig(
            max_beats=8,
            feature_dim=bm_feature_dim,
            d_model=32,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=8,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            full_window_voice_pointer=True,
            shared_encoder=shared_encoder,
            enable_ottava_head=enable_ottava_head,
            use_voice_rel_bias=True,
            pass2_input_dim=pass2_input_dim,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )

    if m1_global_tokens > 0:
        _, mlir1 = export_nnx_to_stablehlo(
            m1,
            (1, 16, m1_input_dim),
            (1, 16),
            x_global_shape=(1, m1_global_tokens, M1_GLOBAL_DIM),
            global_mask_shape=(1, m1_global_tokens),
            dtype=jnp.float32,
            platform="cpu",
        )
    else:
        _, mlir1 = export_nnx_to_stablehlo(m1, (1, 16, m1_input_dim), (1, 16), dtype=jnp.float32, platform="cpu")
    _, mlir_bm = export_nnx_to_stablehlo(bm, (1, 8, bm_feature_dim), (1, 8), dtype=jnp.float32, platform="cpu")
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
    p2_in_dim = int(m2.pass2.config.input_dim)
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, 8, p2_in_dim), (1, 8), dtype=jnp.float32, platform="cpu")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
    (out_dir / "beat_metre_transformer.mlir").write_text(mlir_bm, encoding="utf-8")
    (out_dir / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
    (out_dir / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")
    rcfg = build_ios_runtime_config(m1, None, m2, bm=bm)
    (out_dir / "runtime_config.json").write_text(
        json.dumps(rcfg, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return rcfg, m1, bm, m2


@pytest.mark.parametrize(
    "variant",
    [
        "model1_local_272",
        "model1_global_284",
        "beat_metre_48",
        "beat_metre_96",
        "model2_pass1_standard",
        "model2_pass1_shared_encoder",
        "model2_pass2_v3_ottava",
        "model2_pass2_v4_ottava",
        "model2_pass2_v4_shared_encoder",
    ],
)
def test_stablehlo_ordered_tuple_contract_and_numerical_parity(tmp_path: Path, variant: str) -> None:
    """Every model variant exports explicit ordered tuples matching MODEL_IO_CONTRACTS and dict forward passes."""
    rng = np.random.default_rng(101)
    rngs = nnx.Rngs(11)

    if variant == "model1_local_272":
        model = SymbolicBeatTrackerNNX(
            Model1Config(
                window_frames=16, input_dim=M1_INPUT_DIM, skip_dim=16, d_model=32, num_heads=2, num_layers=1,
                ffn_mult=2, dropout_rate=0.0, global_tokens=0,
            ),
            rngs=rngs,
        )
        args = (
            rng.uniform(0.0, 1.0, size=(1, 16, M1_INPUT_DIM)).astype(np.float32),
            np.ones((1, 16), dtype=np.float32),
        )
        exp, mlir = export_nnx_to_stablehlo(model, (1, 16, M1_INPUT_DIM), (1, 16), dtype=jnp.float32, platform="cpu")
        expected_out_names = MODEL_IO_CONTRACTS["model1_beat_tracker"]["output_names"]
    elif variant == "model1_global_284":
        model = SymbolicBeatTrackerNNX(
            Model1Config(
                window_frames=16, input_dim=M1_INPUT_DIM_V7, skip_dim=16, d_model=32, num_heads=2, num_layers=1,
                ffn_mult=2, dropout_rate=0.0, global_tokens=8, global_dim=M1_GLOBAL_DIM, cross_pos_dim=16,
            ),
            rngs=rngs,
        )
        args = (
            rng.uniform(0.0, 1.0, size=(1, 16, M1_INPUT_DIM_V7)).astype(np.float32),
            np.ones((1, 16), dtype=np.float32),
            rng.uniform(0.0, 1.0, size=(1, 8, M1_GLOBAL_DIM)).astype(np.float32),
            np.ones((1, 8), dtype=np.float32),
        )
        exp, mlir = export_nnx_to_stablehlo(
            model,
            (1, 16, M1_INPUT_DIM_V7),
            (1, 16),
            x_global_shape=(1, 8, M1_GLOBAL_DIM),
            global_mask_shape=(1, 8),
            dtype=jnp.float32,
            platform="cpu",
        )
        expected_out_names = MODEL_IO_CONTRACTS["model1_beat_tracker"]["output_names"]
    elif variant in ("beat_metre_48", "beat_metre_96"):
        feat_dim = BM_FEATURE_DIM if variant == "beat_metre_48" else BM_FEATURE_DIM_V4
        model = BeatMetreTransformerNNX(
            BeatMetreConfig(max_beats=8, feature_dim=feat_dim, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0),
            rngs=rngs,
        )
        args = (
            rng.uniform(-1.0, 1.0, size=(1, 8, feat_dim)).astype(np.float32),
            np.ones((1, 8), dtype=np.float32),
        )
        exp, mlir = export_nnx_to_stablehlo(model, (1, 8, feat_dim), (1, 8), dtype=jnp.float32, platform="cpu")
        expected_out_names = MODEL_IO_CONTRACTS["beat_metre_transformer"]["variants"]["base"]["output_names"]
    elif variant in ("model2_pass1_standard", "model2_pass1_shared_encoder"):
        shared = variant == "model2_pass1_shared_encoder"
        m2 = TwoPassNoteRefinerNNX(
            Model2Config(
                window_notes=8, d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2,
                voice_dim=8, shared_encoder=shared, dropout_rate=0.0,
            ),
            rngs=rngs,
        )
        model = m2.pass1
        args = (
            rng.uniform(-1.0, 1.0, size=(1, 8, M2_PASS1_DIM)).astype(np.float32),
            np.ones((1, 8), dtype=np.float32),
        )
        exp, mlir = export_nnx_to_stablehlo(model, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
        expected_out_names = (
            MODEL_IO_CONTRACTS["model2_pass1"]["variants"]["shared_encoder" if shared else "standard"]["output_names"]
        )
        if shared:
            # Verify `hidden` sits explicitly at index 3 (proving non-sorted tuple order vs alphabetical!)
            assert expected_out_names == ("onset_logits", "scale_logits", "staff_logits", "hidden")
    else:
        shared = variant == "model2_pass2_v4_shared_encoder"
        p2_dim = M2_PASS2_DIM_V3 if variant == "model2_pass2_v3_ottava" else M2_PASS2_DIM_V4
        m2 = TwoPassNoteRefinerNNX(
            Model2Config(
                window_notes=8, d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2,
                voice_dim=8, full_window_voice_pointer=True, shared_encoder=shared,
                enable_ottava_head=True, use_voice_rel_bias=True, pass2_input_dim=p2_dim, dropout_rate=0.0,
            ),
            rngs=rngs,
        )
        model = m2.pass2
        in_dim = int(model.config.input_dim)
        if shared:
            assert in_dim == 32 + 38
        args = (
            rng.uniform(-1.0, 1.0, size=(1, 8, in_dim)).astype(np.float32),
            np.ones((1, 8), dtype=np.float32),
        )
        exp, mlir = export_nnx_to_stablehlo(model, (1, 8, in_dim), (1, 8), dtype=jnp.float32, platform="cpu")
        expected_out_names = MODEL_IO_CONTRACTS["model2_pass2"]["variants"]["ottava"]["output_names"]

    contract = resolve_model_io_contract(model, batch_size=1, dtype=jnp.float32)
    assert contract.output_names == expected_out_names
    assert exp.out_tree == jax.tree_util.tree_structure(tuple(range(len(expected_out_names))))

    audit = audit_stablehlo_mlir(mlir)
    assert audit["while_ops"] == 0
    assert audit["dynamic_gather_ops"] == 0
    assert audit["scatter_ops"] == 0
    assert audit["custom_call_ops"] == 0

    mlir_path = tmp_path / f"{variant}.mlir"
    mlir_path.write_text(mlir, encoding="utf-8")
    act_in, act_out = convert_coreml._extract_mlir_main_signature(mlir_path)
    assert [s for s, _ in act_in] == [list(contract.input_shapes[n]) for n in contract.input_names]
    assert [s for s, _ in act_out] == [list(contract.output_shapes[n]) for n in contract.output_names]

    j_args = tuple(jnp.asarray(a) for a in args)
    direct = model(*j_args, deterministic=True)
    exported_tuple = exp.call(*j_args)
    assert isinstance(exported_tuple, tuple)
    assert len(exported_tuple) == len(expected_out_names)
    for idx, name in enumerate(expected_out_names):
        arr = np.asarray(exported_tuple[idx])
        ref = np.asarray(direct[name])
        assert tuple(arr.shape) == tuple(contract.output_shapes[name])
        np.testing.assert_allclose(arr, ref, rtol=1e-4, atol=1e-5)

    # For shared-encoder Model 2, verify exported Pass-1 `hidden` + extra feeds exported Pass-2 cleanly
    if variant == "model2_pass2_v4_shared_encoder":
        x1_np = rng.uniform(-1.0, 1.0, size=(1, 8, M2_PASS1_DIM)).astype(np.float32)
        extra_np = rng.uniform(-1.0, 1.0, size=(1, 8, 38)).astype(np.float32)
        x2_joint = np.concatenate([x1_np, extra_np], axis=-1)
        m_np = np.ones((1, 8), dtype=np.float32)
        p1_exp, _ = export_nnx_to_stablehlo(m2.pass1, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
        p1_out = p1_exp.call(jnp.asarray(x1_np), jnp.asarray(m_np))
        p2_in_from_p1 = jnp.concatenate([p1_out[3], jnp.asarray(extra_np)], axis=-1)
        p2_out = exp.call(p2_in_from_p1, jnp.asarray(m_np))
        joint_ref = m2(jnp.asarray(x1_np), jnp.asarray(x2_joint), jnp.asarray(m_np), deterministic=True)
        for idx, name in enumerate(expected_out_names):
            np.testing.assert_allclose(np.asarray(p2_out[idx]), np.asarray(joint_ref[name]), rtol=1e-4, atol=1e-5)


def test_export_nnx_to_stablehlo_fails_loudly_on_invalid_contracts() -> None:
    rngs = nnx.Rngs(0)
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(window_notes=8, d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=8),
        rngs=rngs,
    )
    # Passing unified wrapper instead of .pass1 / .pass2 must fail loudly
    with pytest.raises(TypeError, match="Unsupported NNX model type"):
        export_nnx_to_stablehlo(m2, (1, 8, M2_PASS1_DIM), (1, 8))

    # Shape mismatch vs model config must fail loudly
    with pytest.raises(ValueError, match="mismatches contract"):
        export_nnx_to_stablehlo(m2.pass1, (1, 8, M2_PASS1_DIM + 2), (1, 8))
    with pytest.raises(ValueError, match="mismatches contract"):
        export_nnx_to_stablehlo(m2.pass1, (1, 8, M2_PASS1_DIM), (1, 16))

    # Local-only Model 1 rejects global shapes
    m1_loc = SymbolicBeatTrackerNNX(
        Model1Config(window_frames=16, input_dim=M1_INPUT_DIM, d_model=16, num_heads=2, num_layers=1, global_tokens=0),
        rngs=rngs,
    )
    with pytest.raises(ValueError, match="without global inputs"):
        export_nnx_to_stablehlo(
            m1_loc, (1, 16, M1_INPUT_DIM), (1, 16), x_global_shape=(1, 8, M1_GLOBAL_DIM), global_mask_shape=(1, 8)
        )


def test_build_ios_runtime_config_v2_schema_no_inspect_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_ios_runtime_config produces schema v2 without inspect.signature and preserves all calibrated fields."""
    import scorer.m2.export_nnx as export_mod

    assert not hasattr(export_mod, "inspect")

    rngs = nnx.Rngs(4)
    m1 = SymbolicBeatTrackerNNX(
        Model1Config(
            window_frames=16, input_dim=M1_INPUT_DIM_V7, skip_dim=16, d_model=32, num_heads=2, num_layers=1,
            ffn_mult=2, dropout_rate=0.0, global_tokens=8, global_dim=M1_GLOBAL_DIM, cross_pos_dim=16,
        ),
        rngs=rngs,
    )
    bm = BeatMetreTransformerNNX(
        BeatMetreConfig(max_beats=8, feature_dim=BM_FEATURE_DIM_V4, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0),
        rngs=rngs,
    )
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=8, d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2,
            voice_dim=8, full_window_voice_pointer=True, shared_encoder=True,
            enable_ottava_head=True, use_voice_rel_bias=True, pass2_input_dim=M2_PASS2_DIM_V4, dropout_rate=0.0,
        ),
        rngs=rngs,
    )

    monkeypatch.setattr(
        inspect,
        "signature",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("inspect.signature must not be called")),
    )

    # Verify structured BeatMetreRefinerConfig matches refine_grid_with_beat_metre defaults verbatim
    # (check via function __kwdefaults__ directly since inspect.signature is monkeypatched)
    ref_kwdefs = refine_grid_with_beat_metre.__kwdefaults__ or {}
    bm_def = _extract_beat_metre_refiner_defaults()
    assert set(bm_def.keys()) == set(BeatMetreRefinerConfig.__dataclass_fields__.keys())
    for k, v in bm_def.items():
        assert k in ref_kwdefs
        assert v == ref_kwdefs[k]
    m1_extra = {
        "step": np.int64(777),
        "calibration": {
            "event_temp": np.float32(1.12),
            "event_bias": np.array([0.0, 0.9, 0.4], dtype=np.float32),
            "reconciler_config": {"beam_width": np.int32(24), "anchor_tempo": np.bool_(True)},
        },
        "prior_logit_offsets": {"grouping": np.array([0.1, -0.1], dtype=np.float32)},
    }
    m2_extra = {
        "step": np.int64(888),
        "offset_semantics": 0.0,
        "rerank_config": {"dp_weight": 1.25},
        "ottava": {"cost_8va": 1.3},
    }
    bm_extra = {
        "step": np.int64(999),
        "refiner_config": {"metre_change_cost": 140.0, "min_dwell_bars": 8},
    }

    cfg = build_ios_runtime_config(m1, m1_extra, m2, m2_extra=m2_extra, bm=bm, bm_extra=bm_extra)
    assert cfg["schema_version"] == RUNTIME_CONFIG_SCHEMA_VERSION == 2
    assert cfg["schema_version"] == _native.build_info()[2]
    assert cfg["engine_abi"] == RUNTIME_CONFIG_ENGINE_ABI == 1
    assert cfg["model_version"] == RUNTIME_CONFIG_MODEL_VERSION == "v0.5.0"
    assert cfg["offset_semantics"] == 0.0
    assert cfg["feature_schema"] == {
        "model1_input_dim": M1_INPUT_DIM_V7,
        "beat_metre_feature_dim": BM_FEATURE_DIM_V4,
        "model2_pass1_dim": M2_PASS1_DIM,
        "model2_pass2_extra_dim": 38,
    }
    assert cfg["reconciler"]["beam_width"] == 24
    assert cfg["reconciler"]["anchor_tempo"] is True
    assert cfg["model1"]["reconciler_config"] == cfg["reconciler"]
    assert cfg["beat_metre_refiner"]["metre_change_cost"] == pytest.approx(140.0)
    assert cfg["beat_metre_refiner"]["min_dwell_bars"] == 8
    assert cfg["rerank"]["dp_weight"] == pytest.approx(1.25)
    assert cfg["ottava"]["cost_8va"] == pytest.approx(1.3)

    for m_key in ("model1_beat_tracker", "beat_metre_transformer", "model2_pass1", "model2_pass2"):
        entry = cfg["models"][m_key]
        for req_k in ("file", "compute_precision", "input_names", "output_names", "input_shapes", "output_shapes", "dtypes"):
            assert req_k in entry, f"models.{m_key} missing {req_k}"
        assert set(entry["input_shapes"].keys()) == set(entry["input_names"])
        assert set(entry["output_shapes"].keys()) == set(entry["output_names"])
        assert set(entry["dtypes"].keys()) == (set(entry["input_names"]) | set(entry["output_names"]))
        assert all(v == "float32" for v in entry["dtypes"].values())

    assert cfg["models"]["model2_pass1"]["output_names"] == ["onset_logits", "scale_logits", "staff_logits", "hidden"]
    assert cfg["models"]["model2_pass1"]["output_shapes"]["hidden"] == [1, 8, 32]
    assert cfg["models"]["model2_pass2"]["input_shapes"]["x"] == [1, 8, 32 + 38]

    # Strict JSON serialization without NaN/Inf
    json.dumps(cfg, allow_nan=False)

    # When bm=None, beat_metre_transformer is omitted from models while feature_schema remains complete
    cfg_nobm = build_ios_runtime_config(m1, m1_extra, m2, m2_extra=m2_extra, bm=None)
    assert "beat_metre_transformer" not in cfg_nobm["models"]
    assert cfg_nobm["feature_schema"]["beat_metre_feature_dim"] == BM_FEATURE_DIM_V4

    # validate_runtime_config rejects corrupted v1 or incomplete contracts loudly
    bad_v1 = copy.deepcopy(cfg)
    bad_v1["schema_version"] = "1.0"
    with pytest.raises(ValueError, match="schema_version"):
        validate_runtime_config(bad_v1)

    bad_fs = copy.deepcopy(cfg)
    bad_fs["feature_schema"]["model1_input_dim"] = M1_INPUT_DIM
    with pytest.raises(ValueError, match="model1_input_dim"):
        validate_runtime_config(bad_fs)

    missing_off = copy.deepcopy(cfg)
    del missing_off["offset_semantics"]
    with pytest.raises(ValueError, match="offset_semantics"):
        validate_runtime_config(missing_off)

    missing_temp = copy.deepcopy(cfg)
    del missing_temp["model1"]["event_calib"]["event_temp"]
    with pytest.raises(ValueError, match="event_temp"):
        validate_runtime_config(missing_temp)


def test_convert_coreml_contract_validator_rejects_missing_and_mismatched_specs(tmp_path: Path) -> None:
    """convert_coreml.py removes hardcoded fallbacks and rejects missing/mismatched specs loudly at startup."""
    for legacy_attr in (
        "MODEL1_INPUT_NAMES",
        "MODEL1_OUTPUT_NAMES",
        "BEAT_METRE_INPUT_NAMES",
        "BEAT_METRE_OUTPUT_NAMES",
        "MODEL2_PASS1_INPUT_NAMES",
        "MODEL2_PASS1_OUTPUT_NAMES",
        "MODEL2_PASS2_INPUT_NAMES",
        "MODEL2_PASS2_OUTPUT_NAMES",
        "_resolve_model_io_names",
    ):
        assert not hasattr(convert_coreml, legacy_attr), f"Legacy fallback {legacy_attr} should be removed"

    good_dir = tmp_path / "valid"
    rcfg, m1, _bm, m2 = _export_all_four_models(good_dir)
    plan = {e["model_key"]: e for e in convert_coreml.resolve_conversion_plan(good_dir)}
    assert set(plan.keys()) == {"model1_beat_tracker", "beat_metre_transformer", "model2_pass1", "model2_pass2"}
    assert plan["model2_pass1"]["output_names"] == ["onset_logits", "scale_logits", "staff_logits", "hidden"]
    assert plan["model2_pass2"]["output_names"] == [
        "duration_logits",
        "ottava_logits",
        "voice_logits",
    ]
    assert plan["beat_metre_transformer"]["fp16"] is False

    # 1. Missing runtime_config.json
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="runtime_config.json"):
        convert_coreml.resolve_conversion_plan(empty_dir)

    def _clone_dir(name: str, mut_cfg_fn=None, mut_files_fn=None) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        for p in good_dir.glob("*.mlir"):
            (d / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        c = copy.deepcopy(rcfg)
        if mut_cfg_fn is not None:
            mut_cfg_fn(c)
        (d / "runtime_config.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
        if mut_files_fn is not None:
            mut_files_fn(d)
        return d

    # 2. Schema v1 rejected
    with pytest.raises(ValueError, match="schema_version"):
        convert_coreml.resolve_conversion_plan(_clone_dir("bad_v1", lambda c: c.__setitem__("schema_version", 1)))

    # 3. Missing required model entry
    with pytest.raises(ValueError, match="missing required entries"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("missing_p1", lambda c: c["models"].pop("model2_pass1"))
        )

    # 4. Missing .mlir file
    with pytest.raises(FileNotFoundError, match="StableHLO graph missing"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("missing_mlir", mut_files_fn=lambda d: (d / "model2_pass2.mlir").unlink())
        )

    # 5. Uncontracted optional beat_metre_transformer.mlir on disk
    with pytest.raises(ValueError, match="missing from runtime_config.json models"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("stray_bm", lambda c: c["models"].pop("beat_metre_transformer"))
        )

    # 6. Missing output_shapes field
    with pytest.raises(ValueError, match="missing required contract fields"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("no_out_sh", lambda c: c["models"]["model2_pass1"].pop("output_shapes"))
        )

    # 7. Path traversal in file field
    with pytest.raises(ValueError, match="safe relative"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_path", lambda c: c["models"]["model2_pass1"].__setitem__("file", "../evil.mlir"))
        )

    # 8. MLIR @main input arity mismatch (local-only Model 1 .mlir with global runtime_config.json)
    m1_local = SymbolicBeatTrackerNNX(
        Model1Config(window_frames=16, input_dim=M1_INPUT_DIM_V7, d_model=32, num_heads=2, num_layers=1, global_tokens=0),
        rngs=nnx.Rngs(0),
    )
    _, mlir1_local = export_nnx_to_stablehlo(m1_local, (1, 16, M1_INPUT_DIM_V7), (1, 16), dtype=jnp.float32, platform="cpu")
    with pytest.raises(ValueError, match="inputs"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_m1_in", mut_files_fn=lambda d: (d / "model1_beat_tracker.mlir").write_text(mlir1_local, encoding="utf-8"))
        )

    # 9. MLIR @main output arity mismatch (standard Pass 1 .mlir with shared-encoder runtime_config.json)
    m2_std = TwoPassNoteRefinerNNX(
        Model2Config(window_notes=8, d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2, shared_encoder=False),
        rngs=nnx.Rngs(0),
    )
    _, mlir_p1_std = export_nnx_to_stablehlo(m2_std.pass1, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
    with pytest.raises(ValueError, match="outputs"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_p1_out", mut_files_fn=lambda d: (d / "model2_pass1.mlir").write_text(mlir_p1_std, encoding="utf-8"))
        )

    # 10. MLIR @main shape mismatch (BeatMetre 48 .mlir with BeatMetre 96 runtime_config.json)
    bm48 = BeatMetreTransformerNNX(
        BeatMetreConfig(max_beats=8, feature_dim=BM_FEATURE_DIM, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0),
        rngs=nnx.Rngs(0),
    )
    _, mlir_bm48 = export_nnx_to_stablehlo(bm48, (1, 8, BM_FEATURE_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
    with pytest.raises(ValueError, match="shape mismatch"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_bm_sh", mut_files_fn=lambda d: (d / "beat_metre_transformer.mlir").write_text(mlir_bm48, encoding="utf-8"))
        )

    # 11. MLIR @main dtype mismatch
    with pytest.raises(ValueError, match="dtype mismatch"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_dtype", lambda c: c["models"]["model2_pass1"]["dtypes"].__setitem__("x", "float16"))
        )

    # 12. Invalid MLIR file
    with pytest.raises(ValueError, match="failed to parse StableHLO MLIR"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir("bad_mlir", mut_files_fn=lambda d: (d / "model2_pass2.mlir").write_text("not valid mlir", encoding="utf-8"))
        )

    # 13. Swapped same-shape outputs rejected loudly by both schema validator and Core ML plan
    def _swap_m1_subbeat_subframe(c: Dict[str, Any]) -> None:
        outs = list(c["models"]["model1_beat_tracker"]["output_names"])
        i_sb = outs.index("subbeat_logits")
        i_sf = outs.index("subframe")
        outs[i_sb], outs[i_sf] = outs[i_sf], outs[i_sb]
        c["models"]["model1_beat_tracker"]["output_names"] = outs

    swapped_cfg = copy.deepcopy(rcfg)
    _swap_m1_subbeat_subframe(swapped_cfg)
    with pytest.raises(ValueError, match="does not match any canonical variant"):
        validate_runtime_config(swapped_cfg)
    with pytest.raises(ValueError, match="does not match any canonical ordered output contract"):
        convert_coreml.resolve_conversion_plan(_clone_dir("swapped_m1_out", _swap_m1_subbeat_subframe))

    # 14. Duplicate coreml_package or duplicate .mlir source file rejected loudly
    with pytest.raises(ValueError, match="duplicate Core ML package destination"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir(
                "dup_pkg",
                lambda c: c["models"]["model2_pass2"].__setitem__(
                    "coreml_package", "MidiToScore_NoteRefinerPass1.mlpackage"
                ),
            )
        )
    with pytest.raises(ValueError, match="duplicate StableHLO source file"):
        convert_coreml.resolve_conversion_plan(
            _clone_dir(
                "dup_mlir",
                lambda c: c["models"]["model2_pass2"].__setitem__("file", "model2_pass1.mlir"),
            )
        )

    # 15. Canonical variant table in convert_coreml.py matches export_nnx.MODEL_IO_CONTRACTS
    for m_key, spec in MODEL_IO_CONTRACTS.items():
        if "variants" in spec:
            expected_in = {tuple(v.get("input_names", spec.get("input_names", ()))) for v in spec["variants"].values()}
            expected_out = {
                tuple(v.get("output_names", spec.get("output_names", ()))) for v in spec["variants"].values()
            }
        else:
            expected_in = {tuple(spec["input_names"])}
            expected_out = {tuple(spec["output_names"])}
        assert set(convert_coreml._CANONICAL_MODEL_IO_VARIANTS[m_key]["input_names"]) == expected_in
        assert set(convert_coreml._CANONICAL_MODEL_IO_VARIANTS[m_key]["output_names"]) == expected_out


def test_bfloat16_compute_dtype_rejected_and_stale_beat_metre_mlir_cleaned(tmp_path: Path) -> None:
    """Reject compute_dtype='bfloat16' under float32 export and unlink stale beat_metre_transformer.mlir."""
    m2_bf16 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=8,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            dropout_rate=0.0,
            compute_dtype="bfloat16",
        ),
        rngs=nnx.Rngs(0),
    )
    with pytest.raises(ValueError, match="compute_dtype='bfloat16'"):
        export_nnx_to_stablehlo(m2_bf16.pass1, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")

    rngs = nnx.Rngs(0)
    m1_cfg = Model1Config(
        window_frames=16,
        input_dim=M1_INPUT_DIM_V7,
        skip_dim=16,
        d_model=32,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
        global_tokens=0,
        global_dim=M1_GLOBAL_DIM,
        cross_pos_dim=16,
    )
    m2_cfg = Model2Config(
        window_notes=8,
        d_model=32,
        num_heads=2,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=8,
        dropout_rate=0.0,
    )
    bm_cfg = BeatMetreConfig(
        max_beats=8,
        feature_dim=BM_FEATURE_DIM_V4,
        d_model=32,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
    )
    m1 = SymbolicBeatTrackerNNX(m1_cfg, rngs=rngs)
    m2 = TwoPassNoteRefinerNNX(m2_cfg, rngs=rngs)
    bm = BeatMetreTransformerNNX(bm_cfg, rngs=rngs)

    m1_ckpt = tmp_path / "m1.pkl"
    m2_ckpt = tmp_path / "m2.pkl"
    bm_ckpt = tmp_path / "bm.pkl"
    out_dir = tmp_path / "exported_mlir"
    save_nnx_checkpoint(m1_ckpt, m1, m1_cfg, {"step": 1})
    save_model2_checkpoint(m2_ckpt, m2, m2_cfg, {"step": 1})
    save_beat_metre_checkpoint(bm_ckpt, bm, bm_cfg, {"step": 1})

    export_trained_checkpoints(m1_ckpt, m2_ckpt, out_dir, beat_metre_ckpt=bm_ckpt)
    assert (out_dir / "beat_metre_transformer.mlir").is_file()
    assert len(convert_coreml.resolve_conversion_plan(out_dir)) == 4

    export_trained_checkpoints(m1_ckpt, m2_ckpt, out_dir, beat_metre_ckpt=None)
    assert not (out_dir / "beat_metre_transformer.mlir").exists()
    jobs = convert_coreml.resolve_conversion_plan(out_dir)
    assert [j["model_key"] for j in jobs] == ["model1_beat_tracker", "model2_pass1", "model2_pass2"]


def test_convert_coreml_main_converts_all_four_models_ios18_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise convert_coreml.main() converting all 4 graphs cleanly targeting iOS 18 with collision-safe renaming."""
    mlir_dir = tmp_path / "mlir"
    out_dir = tmp_path / "coreml"
    rcfg, _, _, _ = _export_all_four_models(mlir_dir)

    recorded: List[Dict[str, Any]] = []

    class _FakePassPipeline:
        def __init__(self) -> None:
            self.passes = ["common::add_fp16_cast", "common::dead_code_elimination"]
            self.options: Dict[str, Dict[str, Any]] = {}

        def remove_passes(self, names: List[str]) -> None:
            self.passes = [p for p in self.passes if p not in names]

        def set_options(self, name: str, opts: Dict[str, Any]) -> None:
            self.options[name] = dict(opts)

    class _FakeSpec:
        def __init__(self, inputs: List[str], outputs: List[str]) -> None:
            self.inputs = list(inputs)
            self.outputs = list(outputs)

    class _FakeMLModel:
        def __init__(self, spec: _FakeSpec, weights_dir: str | None = None) -> None:
            self._spec = spec
            self.weights_dir = weights_dir or "fake_weights"
            self.__proxy__ = None

        @property
        def input_description(self) -> List[str]:
            return list(self._spec.inputs)

        @property
        def output_description(self) -> List[str]:
            return list(self._spec.outputs)

        def get_spec(self) -> _FakeSpec:
            return self._spec

        def save(self, path_str: str) -> None:
            p = Path(path_str)
            p.mkdir(parents=True, exist_ok=True)
            (p / "Manifest.json").write_text(
                json.dumps({"inputs": self._spec.inputs, "outputs": self._spec.outputs}),
                encoding="utf-8",
            )

    def _fake_rename_feature(spec: _FakeSpec, old: str, new: str) -> None:
        if new in spec.inputs or new in spec.outputs:
            raise ValueError(f"Feature name collision: {new} already exists")
        if old in spec.inputs:
            spec.inputs[spec.inputs.index(old)] = new
        elif old in spec.outputs:
            spec.outputs[spec.outputs.index(old)] = new
        else:
            raise KeyError(f"Unknown feature {old}")

    def _fake_shlo_convert(hlo_module: Any, *, minimum_deployment_target: str) -> Dict[str, Any]:
        main_op = next(op for op in hlo_module.body.operations if op.operation.name == "func.func")
        from jax._src.lib.mlir import ir

        ft = ir.FunctionType(main_op.function_type.value)
        return {
            "target": minimum_deployment_target,
            "n_in": len(ft.inputs),
            "n_out": len(ft.results),
        }

    def _fake_ct_convert(
        mil_program: Dict[str, Any],
        *,
        source: str,
        minimum_deployment_target: str,
        pass_pipeline: _FakePassPipeline,
    ) -> _FakeMLModel:
        assert source == "milinternal"
        # Include an overlapping name like "x" / "hidden" intentionally to stress collision-safe renaming!
        raw_in = ["x" if i == 0 else f"arg_{i}" for i in range(mil_program["n_in"])]
        raw_out = [f"var_{i}" for i in range(mil_program["n_out"])]
        recorded.append(
            {
                "shlo_target": mil_program["target"],
                "ct_target": minimum_deployment_target,
                "passes": list(pass_pipeline.passes),
            }
        )
        return _FakeMLModel(_FakeSpec(raw_in, raw_out))

    quantized_calls: List[str] = []

    class _FakeOptConfig:
        def __init__(self, global_config: Any = None, op_type_configs: Any = None) -> None:
            self.global_config = global_config
            self.op_type_configs = op_type_configs

    class _FakeLinQuantCfg:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    def _fake_linear_quantize_weights(model: _FakeMLModel, *, config: _FakeOptConfig) -> _FakeMLModel:
        assert config.global_config is None
        assert set(config.op_type_configs.keys()) == {"linear", "conv", "conv_transpose", "matmul"}
        assert config.op_type_configs["linear"].kw["dtype"] == "int8"
        quantized_calls.append(",".join(model.input_description))
        return model

    fake_cto = types.ModuleType("coremltools.optimize.coreml")
    fake_cto.OptimizationConfig = _FakeOptConfig
    fake_cto.OpLinearQuantizerConfig = _FakeLinQuantCfg
    fake_cto.linear_quantize_weights = _fake_linear_quantize_weights
    fake_opt_pkg = types.ModuleType("coremltools.optimize")
    fake_opt_pkg.coreml = fake_cto

    fake_ct = types.ModuleType("coremltools")
    fake_ct.target = types.SimpleNamespace(iOS18="iOS18")
    fake_ct.convert = _fake_ct_convert
    fake_ct.utils = types.SimpleNamespace(rename_feature=_fake_rename_feature)
    fake_ct.models = types.SimpleNamespace(model=types.SimpleNamespace(MLModel=_FakeMLModel))
    fake_ct.optimize = fake_opt_pkg

    fake_shlo = types.ModuleType("stablehlo_coreml")
    fake_shlo.build_pass_pipeline = _FakePassPipeline
    fake_shlo.convert = _fake_shlo_convert

    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)
    monkeypatch.setitem(sys.modules, "coremltools.optimize", fake_opt_pkg)
    monkeypatch.setitem(sys.modules, "coremltools.optimize.coreml", fake_cto)
    monkeypatch.setitem(sys.modules, "stablehlo_coreml", fake_shlo)
    monkeypatch.setattr(sys, "argv", ["convert_coreml.py", "--mlir-dir", str(mlir_dir), "--output-dir", str(out_dir)])

    convert_coreml.main()

    assert len(recorded) == 4
    assert len(quantized_calls) == 3  # model1 + pass1 + pass2; beat_metre stays strict FP32
    assert all(r["shlo_target"] == "iOS18" and r["ct_target"] == "iOS18" for r in recorded)
    # Order: model1 (fp16), beat_metre (fp32), pass1 (fp16), pass2 (fp16)
    assert "common::add_fp16_cast" in recorded[0]["passes"]
    assert "common::add_fp16_cast" not in recorded[1]["passes"]
    assert "common::add_fp16_cast" in recorded[2]["passes"]
    assert "common::add_fp16_cast" in recorded[3]["passes"]

    for m_key, pkg_name in (
        ("model1_beat_tracker", "MidiToScore_BeatTracker.mlpackage"),
        ("beat_metre_transformer", "MidiToScore_BeatMetre.mlpackage"),
        ("model2_pass1", "MidiToScore_NoteRefinerPass1.mlpackage"),
        ("model2_pass2", "MidiToScore_NoteRefinerPass2.mlpackage"),
    ):
        manifest = json.loads((out_dir / pkg_name / "Manifest.json").read_text(encoding="utf-8"))
        assert manifest["inputs"] == rcfg["models"][m_key]["input_names"]
        assert manifest["outputs"] == rcfg["models"][m_key]["output_names"]


def test_export_runtime_config_v2_interoperates_with_rust_native_engine() -> None:
    """Exported schema-v2 runtime_config.json validates in Rust and configures NativeEngine sessions cleanly."""
    from scorer.m2.vocab import (
        M2_PASS2_DIM_V3,
        M2_WINDOW_NOTES,
        NUM_DURATION_CLASSES,
        NUM_EVENT_CLASSES,
        NUM_IBI_BINS,
        NUM_ONSET_CLASSES,
        NUM_OTTAVA_CLASSES,
        NUM_PULSE_GROUPINGS,
        NUM_WRITTEN_TS,
    )
    from scorer.types import NoteEvent, PedalInterval

    rngs = nnx.Rngs(7)
    m1 = SymbolicBeatTrackerNNX(
        Model1Config(
            input_dim=M1_INPUT_DIM_V7,
            skip_dim=16,
            d_model=16,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
            global_tokens=96,
            global_dim=M1_GLOBAL_DIM,
            cross_pos_dim=16,
        ),
        rngs=rngs,
    )
    bm = BeatMetreTransformerNNX(
        BeatMetreConfig(
            max_beats=256,
            feature_dim=BM_FEATURE_DIM_V4,
            d_model=16,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )
    m2_shared = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=M2_WINDOW_NOTES,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            full_window_voice_pointer=True,
            shared_encoder=True,
            enable_ottava_head=True,
            use_voice_rel_bias=True,
            pass2_input_dim=32 + 38,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )

    rcfg = build_ios_runtime_config(m1, None, m2_shared, bm=bm)
    canon = json.loads(_native.validate_runtime_config_json(json.dumps(rcfg)))
    assert canon["models"]["model1_beat_tracker"]["compute_precision"] == "fp16"
    assert canon["models"]["beat_metre_transformer"]["compute_precision"] == "fp32"

    notes = [
        NoteEvent(0.5 + 0.5 * i, 0.9 + 0.5 * i, 60 + (i % 5), 80, f"n_{i}")
        for i in range(24)
    ]
    pedals = [PedalInterval(0.5, 4.0, 1.0)]

    eng = _native.NativeEngine(json.dumps(rcfg))
    sess = eng.session_from_events(notes, pedals)
    req_m1 = sess.next()
    assert req_m1["model_kind"] == "model1"
    assert req_m1["x_global"].shape[1] == 96
    bs1, sl1 = req_m1["batch_size"], req_m1["seq_len"]
    ev = np.zeros((bs1, sl1, NUM_EVENT_CLASSES), dtype=np.float32)
    ev[:, ::25, 1] = 5.0
    ev[:, ::100, 2] = 6.0
    ibi = np.full((bs1, sl1, NUM_IBI_BINS), -5.0, dtype=np.float32)
    ibi[:, :, 20] = 5.0
    sess.submit(
        req_m1["request_id"],
        {
            "event_logits": ev,
            "ibi_logits": ibi,
            "phase_sc": np.zeros((bs1, sl1, 2), dtype=np.float32),
            "subframe": np.zeros((bs1, sl1), dtype=np.float32),
            "grouping_logits": np.zeros((bs1, sl1 // 2, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((bs1, sl1 // 2, NUM_WRITTEN_TS), dtype=np.float32),
            "ts_change_logits": np.full((bs1, sl1 // 2), -5.0, dtype=np.float32),
        },
    )

    req_bm = sess.next()
    assert req_bm["model_kind"] == "beat_metre"
    assert req_bm["seq_len"] == 256
    bsb, slb = req_bm["batch_size"], req_bm["seq_len"]
    sess.submit(
        req_bm["request_id"],
        {
            "downbeat_logits": np.zeros((bsb, slb), dtype=np.float32),
            "grouping_logits": np.zeros((bsb, slb, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((bsb, slb, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_logits": np.zeros((bsb, slb, 3), dtype=np.float32),
        },
    )

    req_p1 = sess.next()
    assert req_p1["model_kind"] == "model2_pass1"
    bp1, sp1 = req_p1["batch_size"], req_p1["seq_len"]
    sess.submit(
        req_p1["request_id"],
        {
            "onset_logits": np.zeros((bp1, sp1, NUM_ONSET_CLASSES), dtype=np.float32),
            "staff_logits": np.zeros((bp1, sp1, 2), dtype=np.float32),
            "scale_logits": np.zeros((bp1, 3), dtype=np.float32),
            "hidden": np.zeros((bp1, sp1, 32), dtype=np.float32),
        },
    )

    req_p2 = sess.next()
    assert req_p2["model_kind"] == "model2_pass2"
    assert req_p2["feature_dim"] == 32 + 38
    bp2, sp2 = req_p2["batch_size"], req_p2["seq_len"]
    sess.submit(
        req_p2["request_id"],
        {
            "duration_logits": np.zeros((bp2, sp2, NUM_DURATION_CLASSES), dtype=np.float32),
            "voice_logits": np.zeros((bp2, sp2, M2_WINDOW_NOTES + 2), dtype=np.float32),
            "ottava_logits": np.zeros((bp2, sp2, NUM_OTTAVA_CLASSES), dtype=np.float32),
        },
    )
    assert sess.next() is None
    res_dict = sess.take_result()
    assert res_dict["score"] is not None

    # Also verify local-only Model 1 + bm=None + lookback-32 Model 2 interoperates cleanly
    m1_loc = SymbolicBeatTrackerNNX(
        Model1Config(input_dim=M1_INPUT_DIM, skip_dim=16, d_model=16, num_heads=2, num_layers=1, global_tokens=0),
        rngs=rngs,
    )
    m2_lb = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=M2_WINDOW_NOTES,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            full_window_voice_pointer=False,
            voice_lookback=32,
            shared_encoder=False,
            enable_ottava_head=False,
            pass2_input_dim=M2_PASS2_DIM_V3,
        ),
        rngs=rngs,
    )
    rcfg_loc = build_ios_runtime_config(m1_loc, None, m2_lb, bm=None)
    eng_loc = _native.NativeEngine(json.dumps(rcfg_loc))
    sess_loc = eng_loc.session_from_events(notes, pedals)
    req_loc = sess_loc.next()
    assert req_loc["model_kind"] == "model1"
    assert req_loc["x_global"] is None
    assert req_loc["global_mask"] is None
    bsl, sll = req_loc["batch_size"], req_loc["seq_len"]
    ev_loc = np.zeros((bsl, sll, NUM_EVENT_CLASSES), dtype=np.float32)
    ev_loc[:, ::25, 1] = 5.0
    ev_loc[:, ::100, 2] = 6.0
    ibi_loc = np.full((bsl, sll, NUM_IBI_BINS), -5.0, dtype=np.float32)
    ibi_loc[:, :, 20] = 5.0
    sess_loc.submit(
        req_loc["request_id"],
        {
            "event_logits": ev_loc,
            "ibi_logits": ibi_loc,
            "phase_sc": np.zeros((bsl, sll, 2), dtype=np.float32),
            "subframe": np.zeros((bsl, sll), dtype=np.float32),
            "grouping_logits": np.zeros((bsl, sll // 2, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((bsl, sll // 2, NUM_WRITTEN_TS), dtype=np.float32),
            "ts_change_logits": np.full((bsl, sll // 2), -5.0, dtype=np.float32),
        },
    )
    # bm=None skips beat_metre and moves straight to model2_pass1
    req_loc_p1 = sess_loc.next()
    assert req_loc_p1["model_kind"] == "model2_pass1"
    b1, s1 = req_loc_p1["batch_size"], req_loc_p1["seq_len"]
    sess_loc.submit(
        req_loc_p1["request_id"],
        {
            "onset_logits": np.zeros((b1, s1, NUM_ONSET_CLASSES), dtype=np.float32),
            "staff_logits": np.zeros((b1, s1, 2), dtype=np.float32),
            "scale_logits": np.zeros((b1, 3), dtype=np.float32),
        },
    )
    req_loc_p2 = sess_loc.next()
    assert req_loc_p2["model_kind"] == "model2_pass2"
    assert req_loc_p2["feature_dim"] == M2_PASS2_DIM_V3
    b2, s2 = req_loc_p2["batch_size"], req_loc_p2["seq_len"]
    sess_loc.submit(
        req_loc_p2["request_id"],
        {
            "duration_logits": np.zeros((b2, s2, NUM_DURATION_CLASSES), dtype=np.float32),
            "voice_logits": np.zeros((b2, s2, 34), dtype=np.float32),
        },
    )
    assert sess_loc.next() is None


def test_v1_2_0_legacy_config_compat_precedence_replay_and_validation() -> None:
    """Verify legacy v1.0/v1.1 JSON compat, kwarg precedence, 55-bin replay, and invalid v1.2 rejection."""
    from types import SimpleNamespace
    from scorer.m2.eval_m2 import _build_runtime_config_v2
    from scorer.m2.reconciler import ReconcilerConfig
    from scorer.m2.rerank import RerankConfig
    from scorer.m2.export_nnx import build_v1_runtime_config
    from scorer.m2.vocab import NUM_IBI_BINS_55

    # 1. Astra H1: Legacy v1.0.0 & v1.1.0 runtime configs missing both v1.2.0 selector keys must validate!
    ott_exported_keys = (
        "neural_weight",
        "neural_weight_8va",
        "neural_weight_8vb",
        "cost_8va",
        "cost_8vb",
        "bias_8va",
        "bias_8vb",
    )
    for raw_fn in (_native.default_runtime_config_v1_json, _native.default_runtime_config_v1_1_json):
        legacy = json.loads(raw_fn())
        legacy["ottava"] = {
            k: (0.0 if legacy["ottava"][k] is None else legacy["ottava"][k])
            for k in ott_exported_keys
        }
        legacy["reconciler"].pop("enable_dn_level_selector", None)
        legacy["reconciler"].pop("dn_selector_ambig_thresh", None)
        validated = validate_runtime_config(legacy)
        assert validated["reconciler"]["enable_dn_level_selector"] is False
        assert validated["reconciler"]["dn_selector_ambig_thresh"] == 0.0

    fake_bm = SimpleNamespace(config=SimpleNamespace(feature_dim=138, max_beats=1024))
    fake_m1l = SimpleNamespace(config=SimpleNamespace(input_dim=290, num_ibi_bins=NUM_IBI_BINS_55, event_dim=48))
    fake_m1_short = SimpleNamespace(config=SimpleNamespace(input_dim=290, global_dim=128, global_tokens=192))

    # 2. Astra H3: 55-bin precomputed_emissions replay with runtime_version="v1.2.0" preserves M1L contracts!
    em_55 = {"ibi_probs_55": np.zeros((32, NUM_IBI_BINS_55), dtype=np.float32)}
    cfg_replay = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=None,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            precomputed_emissions=em_55,
            explicit_reconciler_override=False,
            runtime_version="v1.2.0",
        )
    )
    assert cfg_replay["model_bundle_id"] == "v1.2.0"
    assert cfg_replay["model1"]["model1_long_enabled"] is True
    assert any(k.startswith("model1_long_beat_tracker:") for k in cfg_replay["models"])
    assert cfg_replay["reconciler"]["enable_dn_level_selector"] is True

    # 3. Astra M2: Explicit caller kwargs override checkpoint / reconciler_override map!
    cfg_ov = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1l,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            explicit_reconciler_override=True,
            reconciler_override={"enable_dn_level_selector": True, "dn_selector_ambig_thresh": 0.9},
            runtime_version="v1.2.0",
            enable_dn_level_selector=False,
            dn_selector_ambig_thresh=0.25,
        )
    )
    assert cfg_ov["reconciler"]["enable_dn_level_selector"] is False
    assert cfg_ov["reconciler"]["dn_selector_ambig_thresh"] == pytest.approx(0.25)

    # 4. Opus L7: Opt-in enable_dn_level_selector=True on v1.1.0 does NOT silently mutate model_bundle_id!
    cfg_opt = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1l,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            explicit_reconciler_override=False,
            runtime_version=None,
            enable_dn_level_selector=True,
        )
    )
    assert cfg_opt["model_bundle_id"] == "v1.1.0"
    assert cfg_opt["reconciler"]["enable_dn_level_selector"] is True

    # 5. Astra M6 / Opus M4: Invalid runtime_version or incompatible v1.2.0 stacks raise ValueError!
    with pytest.raises(ValueError, match="Unsupported runtime_version"):
        _build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1l,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            runtime_version="v9.9.9",
        )
    with pytest.raises(ValueError, match="standalone Model1Long"):
        _build_runtime_config_v2(
            model1=fake_m1_short,
            model1_long=fake_m1l,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            runtime_version="v1.2.0",
        )
    with pytest.raises(ValueError, match="beat_metre_model"):
        _build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1l,
            beat_metre_model=None,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            runtime_version="v1.2.0",
        )
    with pytest.raises(ValueError, match="ibi_probs_55"):
        _build_runtime_config_v2(
            model1=None,
            model1_long=None,
            beat_metre_model=fake_bm,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            precomputed_emissions={"event_probs": np.zeros((32, 3), dtype=np.float32)},
            runtime_version="v1.2.0",
        )
    with pytest.raises(ValueError, match="bundle_id='v1.2.0'"):
        build_v1_runtime_config(fake_m1l, {}, fake_m1_short, {}, fake_bm, {}, None, {}, bundle_id="v1.2.0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bundle_id='v1.2.0'"):
        build_v1_runtime_config(fake_m1l, {}, None, None, None, None, None, {}, bundle_id="v1.2.0")  # type: ignore[arg-type]


def test_v2_0_0_runtime_config_and_phase_logits_contract() -> None:
    from scorer.m2.eval_m2 import RerankConfig, _build_runtime_config_v2
    from scorer.m2.export_nnx import build_v1_runtime_config
    from scorer.m2.model1_long_nnx import LongHorizonM1V14v2, LongHorizonM1V14v2Config
    from scorer.m2.reconciler import ReconcilerConfig

    rngs = nnx.Rngs(7)
    m1l = LongHorizonM1V14v2(
        LongHorizonM1V14v2Config(d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0, num_ibi_bins=55),
        rngs=rngs,
    )
    bm_ph = BeatMetreTransformerNNX(
        BeatMetreConfig(
            max_beats=1024,
            feature_dim=138,
            d_model=32,
            num_heads=2,
            num_layers=1,
            ffn_mult=2,
            dropout_rate=0.0,
            num_phase_classes=8,
        ),
        rngs=rngs,
    )
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=512,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            full_window_voice_pointer=True,
            shared_encoder=False,
            enable_ottava_head=True,
            use_voice_rel_bias=True,
            pass2_input_dim=M2_PASS2_DIM_V4,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )
    rcfg = build_v1_runtime_config(m1l, {}, None, None, bm_ph, {}, m2, {}, bundle_id="v2.0.0")
    assert rcfg["model_bundle_id"] == "v2.0.0"
    assert rcfg["feature_schema"]["model2_pass2_extra_dim"] == 38
    assert rcfg["beat_metre"]["downbeat_logit_bias"] == pytest.approx(0.0)
    assert rcfg["beat_metre"]["nom1_blend_weight"] == pytest.approx(0.35)
    assert rcfg["beat_metre_refiner"]["metre_change_cost"] == pytest.approx(160.0)
    assert rcfg["beat_metre_refiner"]["phase_bpb_log_bonus"] == pytest.approx(1.0)
    bm_meta = rcfg["models"]["beat_metre_transformer"]
    assert bm_meta["compute_precision"] == "fp32"
    assert bm_meta["output_names"] == [
        "downbeat_logits",
        "grouping_logits",
        "octave_logits",
        "phase_logits",
        "written_ts_logits",
    ]
    assert bm_meta["output_shapes"]["phase_logits"] == [1, 1024, 8]
    assert bm_meta["dtypes"]["phase_logits"] == "float32"
    assert rcfg["models"]["model2_pass2"]["input_shapes"]["x"] == [1, 512, 102]
    assert rcfg["models"]["model2_pass2"]["output_names"] == [
        "duration_logits",
        "ottava_logits",
        "voice_logits",
    ]

    # eval_m2 auto-selects v2.0.0 for standalone Model1Long + phase-head BM
    ev_cfg = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=m1l,
            beat_metre_model=bm_ph,
            model2=m2,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            explicit_reconciler_override=False,
        )
    )
    assert ev_cfg["model_bundle_id"] == "v2.0.0"
    assert "phase_logits" in ev_cfg["models"]["beat_metre_transformer"]["output_names"]
    assert ev_cfg["models"]["beat_metre_transformer"]["output_shapes"]["phase_logits"] == [1, 1024, 8]

    # Rejects v2.0.0 without 8-class phase head
    bm_noph = BeatMetreTransformerNNX(
        BeatMetreConfig(max_beats=1024, feature_dim=138, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0),
        rngs=rngs,
    )
    with pytest.raises(ValueError, match="num_phase_classes"):
        build_v1_runtime_config(m1l, {}, None, None, bm_noph, {}, m2, {}, bundle_id="v2.0.0")

    # Auto-select v2.0.0 when bundle_id is omitted for standalone Model1Long + 8-class BM
    rcfg_auto = build_v1_runtime_config(m1l, {}, None, None, bm_ph, {}, m2, {})
    assert rcfg_auto["model_bundle_id"] == "v2.0.0"

    # Reject V5 (43-dim extra) in v2.0.0 export gate
    from scorer.m2.vocab import M2_PASS2_DIM_V5
    m2_v5 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=512,
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            full_window_voice_pointer=True,
            shared_encoder=False,
            enable_ottava_head=True,
            use_voice_rel_bias=True,
            pass2_input_dim=M2_PASS2_DIM_V5,
            dropout_rate=0.0,
        ),
        rngs=rngs,
    )
    with pytest.raises(ValueError, match="pass2_extra_dim"):
        build_v1_runtime_config(m1l, {}, None, None, bm_ph, {}, m2_v5, {}, bundle_id="v2.0.0")

    # Locked v2.0.0 refiner defaults must NOT be clobbered by legacy BM checkpoint extras
    rcfg_locked = build_v1_runtime_config(
        m1l, {}, None, None, bm_ph, {"refiner_config": {"metre_change_cost": 99.0}}, m2, {}, bundle_id="v2.0.0"
    )
    assert rcfg_locked["beat_metre_refiner"]["metre_change_cost"] == pytest.approx(160.0)
    ev_cfg_locked = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=m1l,
            beat_metre_model=bm_ph,
            beat_metre_extra={"refiner_config": {"metre_change_cost": 99.0}},
            model2=m2,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            explicit_reconciler_override=False,
        )
    )
    assert ev_cfg_locked["beat_metre_refiner"]["metre_change_cost"] == pytest.approx(160.0)

    # refine_grid_with_beat_metre forwards all 4 phase kwargs and rejects malformed phase tensors
    from scorer.m2.beat_metre_nnx import refine_grid_with_beat_metre
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    g_ph = BeatGridV2(
        beats_sec=[0.5 * i for i in range(8)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    bm_preds_ok = {
        "downbeat_logits": np.zeros((8,), dtype=np.float32),
        "grouping_logits": np.zeros((8, 10), dtype=np.float32),
        "written_ts_logits": np.zeros((8, 18), dtype=np.float32),
        "octave_logits": np.zeros((8, 3), dtype=np.float32),
        "phase_logits": np.zeros((8, 8), dtype=np.float32),
    }
    _ = refine_grid_with_beat_metre(
        g_ph,
        bm_preds_ok,
        phase_prior_alpha=0.5,
        phase_log_prior=[0.0] * 8,
        phase_bpb_log_bonus=1.0,
        renorm_active_groupings=True,
    )
    with pytest.raises(ValueError, match="length 8"):
        refine_grid_with_beat_metre(g_ph, bm_preds_ok, phase_log_prior=[0.0] * 7)
    for bad_cols in (0, 7):
        bad_preds = dict(bm_preds_ok)
        bad_preds["phase_logits"] = np.zeros((8, bad_cols), dtype=np.float32)
        with pytest.raises(ValueError, match="8 columns"):
            refine_grid_with_beat_metre(g_ph, bad_preds)

    # NativeSession rejects missing phase_logits and missing ottava_logits on v2.0.0
    from scorer.types import NoteEvent
    eng_v2 = _native.NativeEngine(json.dumps(rcfg))
    ev_notes = [NoteEvent(0.5 * i, 0.5 * i + 0.4, 60 + (i % 7), 80, f"n{i}") for i in range(16)]
    sess_v2 = eng_v2.session_from_events(ev_notes, [])
    saw_bm_check = False
    saw_p2_check = False
    while True:
        req = sess_v2.next()
        if req is None:
            break
        mk = req["model_kind"]
        bs, sl = int(req["batch_size"]), int(req["seq_len"])
        rid = req["request_id"]
        if mk == "model1_long":
            tw = sl // 2
            ev_lg = np.zeros((bs, sl, 3), dtype=np.float32)
            ibi_lg = np.full((bs, sl, 55), -6.0, dtype=np.float32)
            for f in range(0, sl, 25):
                ev_lg[:, f, 2 if (f // 25) % 4 == 0 else 1] = 6.0
            ibi_lg[:, :, 20] = 6.0
            sess_v2.submit(rid, {
                "event_logits": ev_lg, "ibi_logits": ibi_lg,
                "phase_sc": np.zeros((bs, sl, 2), dtype=np.float32),
                "subframe": np.zeros((bs, sl), dtype=np.float32),
                "subbeat_logits": np.zeros((bs, sl), dtype=np.float32),
                "grouping_logits": np.zeros((bs, tw, 10), dtype=np.float32),
                "written_ts_logits": np.zeros((bs, tw, 18), dtype=np.float32),
                "ts_change_logits": np.full((bs, tw), -5.0, dtype=np.float32),
            })
        elif mk == "beat_metre":
            out_bm = {
                "downbeat_logits": np.zeros((bs, sl), dtype=np.float32),
                "grouping_logits": np.zeros((bs, sl, 10), dtype=np.float32),
                "octave_logits": np.zeros((bs, sl, 3), dtype=np.float32),
                "written_ts_logits": np.zeros((bs, sl, 18), dtype=np.float32),
            }
            if not saw_bm_check:
                saw_bm_check = True
                with pytest.raises(ValueError, match="phase_logits"):
                    sess_v2.submit(rid, out_bm)
            out_bm["phase_logits"] = np.zeros((bs, sl, 8), dtype=np.float32)
            sess_v2.submit(rid, out_bm)
        elif mk == "model2_pass1":
            sess_v2.submit(rid, {
                "onset_logits": np.zeros((bs, sl, 29), dtype=np.float32),
                "staff_logits": np.zeros((bs, sl, 2), dtype=np.float32),
                "scale_logits": np.zeros((bs, 3), dtype=np.float32),
            })
        elif mk == "model2_pass2":
            out_p2 = {
                "duration_logits": np.zeros((bs, 512, 25), dtype=np.float32),
                "voice_logits": np.zeros((bs, 512, 514), dtype=np.float32),
            }
            if not saw_p2_check:
                saw_p2_check = True
                with pytest.raises(ValueError, match="ottava_logits"):
                    sess_v2.submit(rid, out_p2)
            out_p2["ottava_logits"] = np.zeros((bs, 512, 3), dtype=np.float32)
            sess_v2.submit(rid, out_p2)
    assert saw_bm_check and saw_p2_check


"""Unit tests for v1.0.0 `convert_coreml.py` validation, FP32 BeatMetre, op_selector, and multifunction merge."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

import convert_coreml
from scorer import _native


def _make_stub_mlir(in_specs, out_specs) -> str:
    args = ", ".join(f"%arg{i}: tensor<{'x'.join(str(d) for d in sh)}x{dt}>" for i, (sh, dt) in enumerate(in_specs))
    rets = ", ".join(f"tensor<{'x'.join(str(d) for d in sh)}x{dt}>" for (sh, dt) in out_specs)
    vals = ", ".join(f"%c{i}" for i in range(len(out_specs)))
    consts = "\n".join(
        f'    %c{i} = "stablehlo.constant"() <{{value = dense<0.0> : tensor<{"x".join(str(d) for d in sh)}x{dt}>}}> : () -> tensor<{"x".join(str(d) for d in sh)}x{dt}>'
        for i, (sh, dt) in enumerate(out_specs)
    )
    return (
        "module @stub {\n"
        f"  func.func public @main({args}) -> ({rets}) {{\n"
        f"{consts}\n"
        f"    return {vals} : {rets}\n"
        "  }\n"
        "}\n"
    )


_DT_TO_MLIR = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}


def _write_stub_v1_dir(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(_native.default_runtime_config_v1_json())
    for key, meta in cfg["models"].items():
        in_specs = [(meta["input_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["input_names"]]
        out_specs = [(meta["output_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["output_names"]]
        (tmp_path / meta["file"]).write_text(_make_stub_mlir(in_specs, out_specs), encoding="utf-8")
    (tmp_path / "runtime_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return tmp_path


def test_validate_only_accepts_v1_contract(tmp_path: Path, capsys):
    mlir_dir = _write_stub_v1_dir(tmp_path)
    convert_coreml.main(["--mlir-dir", str(mlir_dir), "--validate-only"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    keys = [m["model_key"] for m in out["models"]]
    assert "model1_long_beat_tracker:XS" in keys
    assert "model1_long_beat_tracker:L" in keys
    assert "model1_beat_tracker" in keys
    assert "beat_metre_transformer" in keys
    bm_row = next(m for m in out["models"] if m["model_key"] == "beat_metre_transformer")
    assert bm_row["fp16"] is False


def test_beat_metre_fp16_rejected(tmp_path: Path):
    mlir_dir = _write_stub_v1_dir(tmp_path)
    cfg_p = mlir_dir / "runtime_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["models"]["beat_metre_transformer"]["compute_precision"] = "fp16"
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="fp32"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)


def test_selective_fp32_op_selector():
    sel_long = convert_coreml.make_selective_fp32_op_selector("model1_long_beat_tracker:L")
    sel_bm = convert_coreml.make_selective_fp32_op_selector("beat_metre_transformer")
    for op_name in ("sin", "cos", "log1p", "softmax", "sub", "exp"):
        assert sel_long(types.SimpleNamespace(op_type=op_name)) is False
    assert sel_long(types.SimpleNamespace(op_type="linear")) is True
    assert sel_bm(types.SimpleNamespace(op_type="linear")) is False


class _Op:
    """A MIL op as far as the position search looks at one."""

    def __init__(self, name, op_type, *args):
        self.op_type = op_type
        self.inputs = {f"arg{i}": a for i, a in enumerate(args)}
        self.outputs = [types.SimpleNamespace(name=name)]


def _position_function():
    names = ["x", "valid_mask", "ev_feats", "ev_times", "ev_mask"]
    inputs = {f"arg{i}": types.SimpleNamespace(name=f"arg{i}") for i in range(len(names))}
    x, valid_mask, ev_feats, ev_times, ev_mask = inputs.values()
    ops = []

    def op(name, op_type, *args):
        ops.append(_Op(name, op_type, *args))
        return ops[-1].outputs[0]

    # Rotary angles of the frames: no inputs, only constants.
    freqs = op("freqs", "const")
    angles = op("frame_angles", "mul", op("frame_index", "range_1d", op("n", "const")), freqs)
    cos = op("frame_cos", "cos", op("frame_angles_4d", "reshape", angles))
    # Event times: a sinusoid and a time-distance bias.
    anchor = op("anchor", "mul", op("frame_count", "reduce_sum", valid_mask), freqs)
    times = op("masked_times", "select", ev_mask, op("anchored_times", "add", ev_times, anchor))
    sin = op("event_sin", "sin", op("event_angles", "mul", times, freqs))
    bias = op("log_distance", "log", op("distance", "abs", times))
    # The network.
    hidden = op("hidden", "linear", op("masked_x", "mul", x, valid_mask))
    hidden = op("rotated", "mul", hidden, cos)
    hidden = op("attention", "add", hidden, op("bias_4d", "reshape", bias))
    op("events", "concat", op("event_hidden", "linear", ev_feats), (sin, hidden))
    return types.SimpleNamespace(inputs=inputs, operations=ops, outer_op=None), names


def test_position_ops_are_those_before_the_activations():
    function, names = _position_function()
    found = convert_coreml.position_op_names(function, names)
    assert {"frame_index", "frame_angles", "frame_angles_4d", "masked_times", "event_angles", "distance", "bias_4d"} <= found
    assert {"anchor", "frame_count"} <= found, "the other arguments of event times count too"
    assert not found & {"masked_x", "hidden", "rotated", "attention", "event_hidden", "events", "freqs", "n"}
    with pytest.raises(ValueError, match="function inputs"):
        convert_coreml.position_op_names(function, names[:-1])


def test_ops_without_outputs_are_passed_over():
    function, names = _position_function()
    expected = convert_coreml.position_op_names(function, names)
    void = _Op("void", "print", function.inputs["arg3"])  # reads ev_times
    void.outputs = []
    void.enclosing_block = function
    function.operations.insert(0, void)
    assert convert_coreml.position_op_names(function, names) == expected
    assert convert_coreml.make_selective_fp32_op_selector("model1_beat_tracker", names)(void) is True


def test_selector_keeps_positions_fp32():
    function, names = _position_function()
    ops = {op.outputs[0].name: op for op in function.operations}
    for op in ops.values():
        op.enclosing_block = function
    for key in ("model1_long_beat_tracker:L", "model1_beat_tracker"):
        select = convert_coreml.make_selective_fp32_op_selector(key, names)
        assert not any(select(ops[n]) for n in ("frame_angles", "frame_cos", "masked_times", "event_angles", "bias_4d"))
        assert all(select(ops[n]) for n in ("hidden", "rotated", "attention", "events"))
    assert convert_coreml.make_selective_fp32_op_selector("model2_pass1", names)(ops["frame_angles"]) is True


def test_multifunction_and_no_multifunction_mocked(tmp_path: Path, monkeypatch):
    mlir_dir = _write_stub_v1_dir(tmp_path / "mlir")
    out_multi = tmp_path / "out_multi"
    out_single = tmp_path / "out_single"

    saved_calls = []
    merged_calls = []

    class FakeDesc:
        def __init__(self):
            self.functions = []
            self.default_function_name = None

        def add_function(self, path, src_function_name="main", target_function_name=None):
            self.functions.append((path, src_function_name, target_function_name))

    fake_ct = types.SimpleNamespace(
        utils=types.SimpleNamespace(
            MultiFunctionDescriptor=FakeDesc,
            save_multifunction=lambda desc, path: merged_calls.append((desc.functions, desc.default_function_name, path)),
        )
    )
    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)
    monkeypatch.setattr(
        convert_coreml,
        "convert_mlir_to_mlpackage",
        lambda mlir_path, output_path, **kw: saved_calls.append((mlir_path.name, output_path.name, kw["fp16"], kw["model_key"])),
    )

    convert_coreml.main(["--mlir-dir", str(mlir_dir), "--output-dir", str(out_multi)])
    assert len(merged_calls) == 1
    fns, default_fn, merged_path = merged_calls[0]
    assert [f[2] for f in fns] == ["L", "M", "S", "XS"]
    assert default_fn == "L"
    assert merged_path.endswith("MidiToScore_BeatTrackerLong.mlpackage")

    saved_calls.clear()
    merged_calls.clear()
    convert_coreml.main(["--mlir-dir", str(mlir_dir), "--output-dir", str(out_single), "--no-multifunction"])
    assert len(merged_calls) == 0
    names = [s[1] for s in saved_calls]
    assert "MidiToScore_BeatTrackerLong_XS.mlpackage" in names
    assert "MidiToScore_BeatTrackerLong_L.mlpackage" in names


def test_build_runtime_config_v2_preserves_v1_reconciler_defaults():
    import numpy as np
    from scorer.m2.eval_m2 import RerankConfig, _build_runtime_config_v2
    from scorer.m2.reconciler import ReconcilerConfig

    em_v1 = {"ibi_probs_55": np.zeros((4, 55), dtype=np.float32)}
    cfg = json.loads(
        _build_runtime_config_v2(
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            precomputed_emissions=em_v1,
            explicit_reconciler_override=False,
        )
    )
    assert cfg["reconciler"]["anchor_tempo"] is True
    assert cfg["reconciler"]["missed_beat_weight"] == pytest.approx(0.5)
    assert cfg["reconciler"]["phase_weight"] == pytest.approx(0.8)


def test_bucket_name_path_traversal_rejected(tmp_path: Path):
    mlir_dir = _write_stub_v1_dir(tmp_path)
    cfg_p = mlir_dir / "runtime_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    bad_key = "model1_long_beat_tracker:../escape"
    cfg["models"][bad_key] = cfg["models"].pop("model1_long_beat_tracker:XS")
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported model key"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)


def test_predict_beat_metre_138_dispatches_rich(monkeypatch):
    import numpy as np
    from scorer import _native
    from scorer.m2 import beat_metre_nnx as bm_mod
    from scorer.types import NoteEvent

    called = {"rich": 0}

    def _fake_rich(notes, pedals, beats_sec, m1_preds=None, start_beat_index=0, total_piece_beats=0):
        called["rich"] += 1
        return np.zeros((len(beats_sec), 138), dtype=np.float32)

    monkeypatch.setattr(_native, "features_extract_bm_rich_138", _fake_rich)
    monkeypatch.setattr(
        bm_mod,
        "_predict_beat_metre_from_feats",
        lambda model, feats, batch_size=4: {"shape": feats.shape},
    )
    fake_model = types.SimpleNamespace(config=types.SimpleNamespace(feature_dim=138))
    notes = [NoteEvent(onset_sec=0.0, offset_sec=0.5, pitch=60, velocity=80, note_id="n0")]
    out = bm_mod.predict_beat_metre(fake_model, notes, [], [0.0, 0.5, 1.0])
    assert called["rich"] == 1
    assert out["shape"] == (3, 138)


def test_v1_stack_rejects_python_fallback():
    import numpy as np
    from scorer.m2.eval_m2 import infer_production_beatgrid

    em_v1 = {"ibi_probs_55": np.zeros((4, 55), dtype=np.float32)}
    with pytest.raises(RuntimeError, match="requires NativeSession"):
        infer_production_beatgrid([], [], precomputed_emissions=em_v1, use_rust=False)


def test_malformed_ibi_probs_55_shape_rejected():
    import numpy as np
    from scorer import _native

    eng = _native.NativeEngine(_native.default_runtime_config_v1_json())
    t = 12
    bad_em = {
        "event_probs": np.full((t, 3), 1.0 / 3.0, dtype=np.float32),
        "ibi_probs": np.full((t, 49), 1.0 / 49.0, dtype=np.float32),
        "ibi_probs_55": np.full((55, t), 1.0 / 55.0, dtype=np.float32),
        "subframe": np.zeros((t,), dtype=np.float32),
        "grouping_logits": np.zeros((t // 2, 10), dtype=np.float32),
        "written_ts_logits": np.zeros((t // 2, 18), dtype=np.float32),
        "ts_change_probs": np.zeros((t // 2,), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="ibi_probs_55"):
        eng.session_from_emissions([], [], bad_em, mode="grid_only", has_beat_metre=False, has_model2=False)


def _write_stub_v1_1_dir(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(_native.default_runtime_config_v1_1_json())
    for _key, meta in cfg["models"].items():
        in_specs = [(meta["input_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["input_names"]]
        out_specs = [(meta["output_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["output_names"]]
        (tmp_path / meta["file"]).write_text(_make_stub_mlir(in_specs, out_specs), encoding="utf-8")
    (tmp_path / "runtime_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return tmp_path


def test_validate_only_accepts_v1_1_standalone_contract(tmp_path: Path, capsys):
    mlir_dir = _write_stub_v1_1_dir(tmp_path)
    convert_coreml.main(["--mlir-dir", str(mlir_dir), "--validate-only"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    models = {m["model_key"]: m for m in out["models"]}
    assert len(models) == 7
    assert "model1_beat_tracker" not in models
    assert models["beat_metre_transformer"]["fp16"] is False
    assert models["beat_metre_transformer"]["weight_quantize"] == "none"
    assert models["model1_long_beat_tracker:XS"]["weight_quantize"] == "int8"
    assert models["model2_pass1"]["weight_quantize"] == "int8"


def test_validate_only_accepts_v2_0_0_contract(tmp_path: Path, capsys):
    mlir_dir = tmp_path / "v200"
    mlir_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(_native.default_runtime_config_v2_json())
    assert cfg["model_bundle_id"] == "v2.0.0"
    assert cfg["feature_schema"]["model2_pass2_extra_dim"] == 38
    assert cfg["beat_metre"]["downbeat_logit_bias"] == pytest.approx(0.0)
    assert cfg["beat_metre"]["nom1_blend_weight"] == pytest.approx(0.35)
    assert cfg["beat_metre_refiner"]["metre_change_cost"] == pytest.approx(160.0)
    assert cfg["beat_metre_refiner"]["phase_bpb_log_bonus"] == pytest.approx(1.0)
    for _key, meta in cfg["models"].items():
        in_specs = [(meta["input_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["input_names"]]
        out_specs = [(meta["output_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["output_names"]]
        (mlir_dir / meta["file"]).write_text(_make_stub_mlir(in_specs, out_specs), encoding="utf-8")
    (mlir_dir / "runtime_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    convert_coreml.main(["--mlir-dir", str(mlir_dir), "--validate-only"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    models = {m["model_key"]: m for m in out["models"]}
    assert len(models) == 7
    assert "model1_beat_tracker" not in models
    assert models["beat_metre_transformer"]["fp16"] is False
    assert cfg["models"]["beat_metre_transformer"]["output_names"] == [
        "downbeat_logits",
        "grouping_logits",
        "octave_logits",
        "phase_logits",
        "written_ts_logits",
    ]
    assert cfg["models"]["model2_pass2"]["input_shapes"]["x"] == [1, 512, 102]
    assert cfg["models"]["model2_pass2"]["output_names"] == [
        "duration_logits",
        "ottava_logits",
        "voice_logits",
    ]
    assert models["model2_pass2"]["weight_quantize"] == "int8"


def test_v1_1_nonzero_blend_without_model1_rejected(tmp_path: Path):
    mlir_dir = _write_stub_v1_1_dir(tmp_path)
    cfg_p = mlir_dir / "runtime_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["model1"]["long_blend_weight"] = 0.4
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="model1_beat_tracker"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)


def test_weight_quantize_int8_skips_beat_metre_mocked(tmp_path: Path, monkeypatch):
    mlir_dir = _write_stub_v1_1_dir(tmp_path / "mlir")
    out_dir = tmp_path / "out_int8"
    quantized_keys = []
    current_key = {"k": None}

    class FakeMLModel:
        def __init__(self, spec=None, weights_dir=None):
            self.input_description = []
            self.output_description = []
            self.weights_dir = weights_dir
            self.__proxy__ = None

        def get_spec(self):
            return types.SimpleNamespace()

        def save(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    class FakeOptConfig:
        def __init__(self, global_config=None, op_type_configs=None):
            self.global_config = global_config
            self.op_type_configs = op_type_configs

    class FakeLinQuantCfg:
        def __init__(self, **kw):
            self.kw = kw

    class FakePassPipeline:
        def remove_passes(self, names):
            pass

        def set_options(self, name, opts):
            pass

    def _fake_quant(model, config=None):
        assert config.global_config is None
        assert set(config.op_type_configs.keys()) == {"linear", "conv", "conv_transpose", "matmul"}
        lin_kw = config.op_type_configs["linear"].kw
        assert lin_kw["dtype"] == "int8"
        assert lin_kw["mode"] == "linear_symmetric"
        assert lin_kw["granularity"] == "per_channel"
        assert lin_kw["weight_threshold"] == 512
        quantized_keys.append(current_key["k"])
        return model

    def _fake_ct_convert(mil_program, **kw):
        m = FakeMLModel()
        m.input_description = list(current_key["in_names"])
        m.output_description = list(current_key["out_names"])
        return m

    fake_cto = types.SimpleNamespace(
        OptimizationConfig=FakeOptConfig,
        OpLinearQuantizerConfig=FakeLinQuantCfg,
        linear_quantize_weights=_fake_quant,
    )
    fake_opt_pkg = types.ModuleType("coremltools.optimize")
    fake_opt_pkg.coreml = fake_cto
    fake_ct = types.ModuleType("coremltools")
    fake_ct.target = types.SimpleNamespace(iOS18="iOS18")
    fake_ct.convert = _fake_ct_convert
    fake_ct.models = types.SimpleNamespace(model=types.SimpleNamespace(MLModel=FakeMLModel))
    fake_ct.utils = types.SimpleNamespace(rename_feature=lambda *a, **kw: None)
    fake_ct.optimize = fake_opt_pkg

    fake_shlo = types.SimpleNamespace(
        build_pass_pipeline=lambda: FakePassPipeline(),
        convert=lambda hlo, **kw: hlo,
    )
    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)
    monkeypatch.setitem(sys.modules, "coremltools.optimize", fake_opt_pkg)
    monkeypatch.setitem(sys.modules, "coremltools.optimize.coreml", fake_cto)
    monkeypatch.setitem(sys.modules, "stablehlo_coreml", fake_shlo)

    plan = convert_coreml.resolve_conversion_plan(mlir_dir, weight_quantize="int8")
    for item in plan:
        current_key["k"] = item["model_key"]
        current_key["in_names"] = item["input_names"]
        current_key["out_names"] = item["output_names"]
        convert_coreml.convert_mlir_to_mlpackage(
            item["mlir_path"],
            out_dir / item["standalone_pkg_name"],
            input_names=item["input_names"],
            output_names=item["output_names"],
            input_shapes=item["input_shapes"],
            output_shapes=item["output_shapes"],
            dtypes=item["dtypes"],
            fp16=bool(item["fp16"]),
            model_key=item["model_key"],
            weight_quantize=item["weight_quantize"],
        )
    assert "model1_long_beat_tracker:XS" in quantized_keys
    assert "model2_pass1" in quantized_keys
    assert "model2_pass2" in quantized_keys
    assert "beat_metre_transformer" not in quantized_keys

    quantized_keys.clear()
    plan_none = convert_coreml.resolve_conversion_plan(mlir_dir, weight_quantize="none")
    for item in plan_none:
        current_key["k"] = item["model_key"]
        current_key["in_names"] = item["input_names"]
        current_key["out_names"] = item["output_names"]
        convert_coreml.convert_mlir_to_mlpackage(
            item["mlir_path"],
            out_dir / item["standalone_pkg_name"],
            input_names=item["input_names"],
            output_names=item["output_names"],
            input_shapes=item["input_shapes"],
            output_shapes=item["output_shapes"],
            dtypes=item["dtypes"],
            fp16=bool(item["fp16"]),
            model_key=item["model_key"],
            weight_quantize=item["weight_quantize"],
        )
    assert quantized_keys == []


def test_build_runtime_config_v2_standalone_v1_1_preserves_bs2_cap8000():
    from scorer.m2.eval_m2 import RerankConfig, _build_runtime_config_v2
    from scorer.m2.reconciler import ReconcilerConfig

    fake_m1_long = types.SimpleNamespace(
        config=types.SimpleNamespace(input_dim=290, num_ibi_bins=55, event_dim=48)
    )
    cfg = json.loads(
        _build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1_long,
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=RerankConfig(),
            explicit_reconciler_override=False,
        )
    )
    assert cfg["model_bundle_id"] == "v1.1.0"
    assert "model1_beat_tracker" not in cfg["models"]
    assert cfg["model1"]["model1_long_enabled"] is True
    assert cfg["model1"]["long_blend_weight"] == pytest.approx(0.0)
    assert cfg["reconciler"]["candidate_block_size"] == 2
    assert cfg["reconciler"]["max_candidates_per_5min"] == 8000


def test_score_midi_checkpoint_resolution(tmp_path: Path):
    import score_midi

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    m2 = ckpt_dir / "model2_note_refiner.pkl"
    m1 = ckpt_dir / "model1_beat_tracker.pkl"
    m1l = ckpt_dir / "model1_long_beat_tracker.pkl"
    bm = ckpt_dir / "beat_metre_transformer.pkl"
    m2.write_bytes(b"m2")
    m1l.write_bytes(b"m1l")
    bm.write_bytes(b"bm")

    # Standalone v1.1.0 auto-detection (only model1_long present)
    r_m1, r_m1l, r_m2, r_bm = score_midi._resolve_checkpoint_paths(
        root=tmp_path,
        model1_ckpt=None,
        model1_long_ckpt=None,
        model2_ckpt=m2,
        beat_metre_ckpt=None,
    )
    assert r_m1 is None
    assert r_m1l == m1l
    assert r_m2 == m2
    assert r_bm == bm

    # Explicit --model1-long-ckpt must stay standalone even if model1_beat_tracker exists
    m1.write_bytes(b"m1")
    r_m1, r_m1l, _, _ = score_midi._resolve_checkpoint_paths(
        root=tmp_path,
        model1_ckpt=None,
        model1_long_ckpt=m1l,
        model2_ckpt=m2,
        beat_metre_ckpt=None,
    )
    assert r_m1 is None
    assert r_m1l == m1l

    # Default with both present resolves to v1.0.0 blend pair
    r_m1, r_m1l, _, _ = score_midi._resolve_checkpoint_paths(
        root=tmp_path,
        model1_ckpt=None,
        model1_long_ckpt=None,
        model2_ckpt=m2,
        beat_metre_ckpt=None,
    )
    assert r_m1 == m1
    assert r_m1l == m1l

    # Upgrading v1.1.0 in place over v1.0.0 leaves stale model1_beat_tracker.pkl on disk;
    # runtime_config.json declaring standalone Model1Long must ignore the stale v1.0.0 model.
    (tmp_path / "runtime_config.json").write_text(_native.default_runtime_config_v1_1_json(), encoding="utf-8")
    r_m1, r_m1l, _, _ = score_midi._resolve_checkpoint_paths(
        root=tmp_path,
        model1_ckpt=None,
        model1_long_ckpt=None,
        model2_ckpt=m2,
        beat_metre_ckpt=None,
    )
    assert r_m1 is None
    assert r_m1l == m1l


def test_review_fixes_replay_partial_override_calibration_and_guards(tmp_path: Path):
    import numpy as np
    from scorer.m2 import eval_m2, export_nnx
    from scorer.m2.reconciler import ReconcilerConfig

    fake_m1_long = types.SimpleNamespace(
        config=types.SimpleNamespace(input_dim=290, num_ibi_bins=55, event_dim=48)
    )
    # 1. Precomputed replay with standalone model1_long keeps v1.1.0 bs2_cap8000!
    em_v1 = {"ibi_probs_55": np.zeros((4, 55), dtype=np.float32)}
    cfg_replay = json.loads(
        eval_m2._build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1_long,
            model1_extra={"event_bias": [0.1, 0.2, 0.3]},  # ignored when model1 is None
            model1_long_extra={"event_bias": [0.0, 0.5, 0.1]},
            reconciler_cfg=ReconcilerConfig(),
            rerank_cfg=eval_m2.RerankConfig(),
            precomputed_emissions=em_v1,
            explicit_reconciler_override=False,
        )
    )
    assert cfg_replay["model_bundle_id"] == "v1.1.0"
    assert cfg_replay["reconciler"]["candidate_block_size"] == 2
    assert cfg_replay["reconciler"]["max_candidates_per_5min"] == 8000
    assert cfg_replay["model1"]["event_calib"]["event_bias"] == pytest.approx([0.0, 0.5, 0.1])

    # 2. Partial top-level reconciler_config override preserves unspecified v1.1.0 defaults!
    ov = eval_m2._extract_reconciler_override_map(None, {"reconciler_config": {"fermata_cost": 9.0}})
    assert ov == {"fermata_cost": 9.0}
    cfg_ov = json.loads(
        eval_m2._build_runtime_config_v2(
            model1=None,
            model1_long=fake_m1_long,
            reconciler_cfg=eval_m2._resolve_reconciler_config(None, {"reconciler_config": {"fermata_cost": 9.0}}),
            rerank_cfg=eval_m2.RerankConfig(),
            explicit_reconciler_override=True,
            reconciler_override=ov,
        )
    )
    assert cfg_ov["reconciler"]["fermata_cost"] == pytest.approx(9.0)
    assert cfg_ov["reconciler"]["candidate_block_size"] == 2
    assert cfg_ov["reconciler"]["max_candidates_per_5min"] == 8000

    # 3. score_piece_m2 fails early on non-empty input when no Model 1 source is given
    # (empty input intentionally returns an empty score per test_silence_trimming_m2_invariance_pickup_locks_and_empty).
    from scorer.types import NoteEvent
    with pytest.raises(ValueError, match="at least one Model 1 source"):
        eval_m2.score_piece_m2([NoteEvent(0.0, 0.5, 60, 80, "n0")], [])

    # 4. convert_coreml rejects empty model1_long_buckets, string bools, and --fp32 disables int8
    mlir_dir = _write_stub_v1_1_dir(tmp_path / "mlir")
    plan_fp32 = convert_coreml.resolve_conversion_plan(mlir_dir, force_fp32=True, weight_quantize="int8")
    assert all(item["weight_quantize"] == "none" for item in plan_fp32)

    cfg_p = mlir_dir / "runtime_config.json"
    bad_buckets = json.loads(cfg_p.read_text(encoding="utf-8"))
    bad_buckets["model1"]["model1_long_buckets"] = []
    cfg_p.write_text(json.dumps(bad_buckets), encoding="utf-8")
    with pytest.raises(ValueError, match="model1_long_buckets"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)

    bad_bool = json.loads(cfg_p.read_text(encoding="utf-8"))
    bad_bool["model1"]["model1_long_enabled"] = "false"
    cfg_p.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)

    # 5. export_nnx rejects Model1Long with num_ibi_bins != 55
    bad_long = types.SimpleNamespace(config=types.SimpleNamespace(num_ibi_bins=49))
    with pytest.raises(ValueError, match="num_ibi_bins=55"):
        export_nnx.build_v1_runtime_config(bad_long, None, None, None, None, None, None, None)

    # 6. verify_ios_coreml_parity rejects missing head / wrong shape
    from scripts.verify_ios_coreml_parity import _check_finite_and_stats
    with pytest.raises(AssertionError, match="output head mismatch"):
        _check_finite_and_stats(
            {"onset_logits": np.zeros((1, 512, 29), dtype=np.float32)},
            expected_shapes={"onset_logits": [1, 512, 29], "scale_logits": [1, 3]},
            model_label="m2_p1",
        )
    with pytest.raises(AssertionError, match="shape"):
        _check_finite_and_stats(
            {"voice_logits": np.zeros((1, 512, 34), dtype=np.float32)},
            expected_shapes={"voice_logits": [1, 512, 514]},
            model_label="m2_p2",
        )


def test_validate_only_rejects_bad_phase_logits_dim(tmp_path: Path) -> None:
    mlir_dir = tmp_path / "bad_v2"
    mlir_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(_native.default_runtime_config_v2_json())
    cfg["models"]["beat_metre_transformer"]["output_shapes"]["phase_logits"] = [1, 1024, 7]
    for _key, meta in cfg["models"].items():
        in_specs = [(meta["input_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["input_names"]]
        out_specs = [(meta["output_shapes"][n], _DT_TO_MLIR[meta["dtypes"][n]]) for n in meta["output_names"]]
        (mlir_dir / meta["file"]).write_text(_make_stub_mlir(in_specs, out_specs), encoding="utf-8")
    (mlir_dir / "runtime_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="phase_logits"):
        convert_coreml.load_and_validate_runtime_config(mlir_dir)

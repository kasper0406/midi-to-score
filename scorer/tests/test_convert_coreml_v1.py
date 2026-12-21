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

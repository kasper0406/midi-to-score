#!/usr/bin/env python3
"""Convert exported StableHLO .mlir graphs to Core ML .mlpackage bundles via stablehlo-coreml.

Strictly consumes and validates the schema-v2 `runtime_config.json` `models` contract at startup
against every StableHLO `.mlir` `@main` signature before invoking Core ML conversion.

Requires macOS / Core ML tooling environment with `coremltools` and `stablehlo-coreml` installed:
    pip install coremltools stablehlo-coreml

Example:
    python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Set, Tuple

_SAFE_BUCKET_RE = re.compile(r"^[A-Za-z0-9_-]+$")

SCHEMA_VERSION_REQUIRED: int = 2
ENGINE_ABI_REQUIRED: int = 1

_MODEL_ORDER: Tuple[str, ...] = (
    "model1_beat_tracker",
    "beat_metre_transformer",
    "model2_pass1",
    "model2_pass2",
)
_REQUIRED_MODELS: Tuple[str, ...] = (
    "model1_beat_tracker",
    "model2_pass1",
    "model2_pass2",
)
_LONG_PREFIX: str = "model1_long_beat_tracker:"
_COREML_PACKAGE_NAMES: Dict[str, str] = {
    "model1_beat_tracker": "MidiToScore_BeatTracker.mlpackage",
    "model1_long_beat_tracker": "MidiToScore_BeatTrackerLong.mlpackage",
    "beat_metre_transformer": "MidiToScore_BeatMetre.mlpackage",
    "model2_pass1": "MidiToScore_NoteRefinerPass1.mlpackage",
    "model2_pass2": "MidiToScore_NoteRefinerPass2.mlpackage",
}
_CANONICAL_MODEL_IO_VARIANTS: Dict[str, Dict[str, Tuple[Tuple[str, ...], ...]]] = {
    "model1_long_beat_tracker": {
        "input_names": (("x", "valid_mask", "ev_feats", "ev_times", "ev_mask"),),
        "output_names": (
            (
                "event_logits",
                "grouping_logits",
                "ibi_logits",
                "phase_sc",
                "subbeat_logits",
                "subframe",
                "ts_change_logits",
                "written_ts_logits",
            ),
        ),
    },
    "model1_beat_tracker": {
        "input_names": (
            ("x", "valid_mask"),
            ("x", "valid_mask", "x_global", "global_mask"),
            ("x", "valid_mask", "x_global", "global_mask", "ev_feats", "ev_times", "ev_mask"),
        ),
        "output_names": (
            (
                "event_logits",
                "grouping_logits",
                "ibi_logits",
                "phase_sc",
                "subbeat_logits",
                "subframe",
                "ts_change_logits",
                "written_ts_logits",
            ),
        ),
    },
    "beat_metre_transformer": {
        "input_names": (("x_beats", "valid_mask"),),
        "output_names": (
            ("downbeat_logits", "grouping_logits", "octave_logits", "written_ts_logits"),
            ("downbeat_logits", "grouping_logits", "octave_logits", "phase_logits", "written_ts_logits"),
        ),
    },
    "model2_pass1": {
        "input_names": (("x", "valid_mask"),),
        "output_names": (
            ("onset_logits", "scale_logits", "staff_logits"),
            ("onset_logits", "scale_logits", "staff_logits", "hidden"),
        ),
    },
    "model2_pass2": {
        "input_names": (("x", "valid_mask"),),
        "output_names": (
            ("duration_logits", "voice_logits"),
            ("duration_logits", "ottava_logits", "voice_logits"),
        ),
    },
}
_FP16_PRECISIONS = frozenset({"fp16", "float16", "fp16_default"})
_FP32_PRECISIONS = frozenset({"fp32", "float32", "fp32_explicit_required"})
_SUPPORTED_DTYPES = frozenset({"float32", "float16", "bfloat16", "int32", "int64", "bool"})
_MLIR_ELEM_TYPE_TO_DTYPE: Dict[str, str] = {
    "f32": "float32",
    "f16": "float16",
    "bf16": "bfloat16",
    "i32": "int32",
    "i64": "int64",
    "i1": "bool",
}


def _require_pos_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{label} must be a positive integer, got {val!r}")
    return int(val)


def _require_safe_rel_filename(val: Any, label: str, *, suffix: str) -> str:
    if (
        not isinstance(val, str)
        or not val
        or "/" in val
        or "\\" in val
        or Path(val).name != val
        or val in (".", "..")
        or not val.endswith(suffix)
    ):
        raise ValueError(f"{label} must be a safe relative *{suffix} filename, got {val!r}")
    return val


def _parse_compute_precision(raw_prec: Any, model_key: str) -> bool:
    if not isinstance(raw_prec, str):
        raise ValueError(f"models.{model_key}.compute_precision must be a string, got {raw_prec!r}")
    prec = raw_prec.strip().lower()
    if prec in _FP16_PRECISIONS:
        return True
    if prec in _FP32_PRECISIONS:
        return False
    raise ValueError(
        f"Unsupported models.{model_key}.compute_precision={raw_prec!r}; "
        f"expected one of {sorted(_FP16_PRECISIONS | _FP32_PRECISIONS)}"
    )


def _validate_name_list(val: Any, label: str) -> List[str]:
    if (
        not isinstance(val, list)
        or not val
        or not all(isinstance(x, str) and bool(x) for x in val)
        or len(set(val)) != len(val)
    ):
        raise ValueError(f"{label} must be a non-empty list of unique non-empty strings, got {val!r}")
    return [str(x) for x in val]


def _validate_shape_map(
    shapes_obj: Any,
    expected_names: Sequence[str],
    label: str,
) -> Dict[str, List[int]]:
    if not isinstance(shapes_obj, Mapping):
        raise ValueError(f"{label} must be a mapping keyed by tensor name")
    if set(shapes_obj.keys()) != set(expected_names):
        raise ValueError(
            f"{label} keys mismatch: got {sorted(shapes_obj.keys())}, expected {sorted(expected_names)}"
        )
    out: Dict[str, List[int]] = {}
    for name in expected_names:
        raw_sh = shapes_obj[name]
        if not isinstance(raw_sh, list) or not raw_sh:
            raise ValueError(f"{label}[{name!r}] must be a non-empty list of positive ints, got {raw_sh!r}")
        out[name] = [_require_pos_int(d, f"{label}[{name!r}] dim") for d in raw_sh]
    return out


def _validate_dtypes_map(
    dtypes_obj: Any,
    input_names: Sequence[str],
    output_names: Sequence[str],
    label: str,
) -> Dict[str, str]:
    expected_names = set(input_names) | set(output_names)
    if not isinstance(dtypes_obj, Mapping) or set(dtypes_obj.keys()) != expected_names:
        raise ValueError(
            f"{label} must map exact inputs+outputs {sorted(expected_names)}, got "
            f"{sorted(dtypes_obj.keys()) if isinstance(dtypes_obj, Mapping) else type(dtypes_obj).__name__}"
        )
    out: Dict[str, str] = {}
    for name in (*input_names, *output_names):
        dt = dtypes_obj[name]
        if not isinstance(dt, str) or dt not in _SUPPORTED_DTYPES:
            raise ValueError(f"{label}[{name!r}] unsupported dtype {dt!r}; expected one of {sorted(_SUPPORTED_DTYPES)}")
        out[name] = dt
    return out


def load_and_validate_runtime_config(mlir_dir: Path) -> Dict[str, Any]:
    """Load `runtime_config.json` from `mlir_dir` and enforce the complete schema-v2 contract."""
    cfg_path = mlir_dir / "runtime_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing required runtime_config.json in {mlir_dir}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path} must contain a JSON object, got {type(cfg).__name__}")

    sv = cfg.get("schema_version")
    if isinstance(sv, bool) or sv != SCHEMA_VERSION_REQUIRED:
        raise ValueError(
            f"{cfg_path}: unsupported schema_version={sv!r}; expected {SCHEMA_VERSION_REQUIRED}"
        )
    abi = cfg.get("engine_abi")
    if isinstance(abi, bool) or abi != ENGINE_ABI_REQUIRED:
        raise ValueError(f"{cfg_path}: unsupported engine_abi={abi!r}; expected {ENGINE_ABI_REQUIRED}")

    off_sem = cfg.get("offset_semantics")
    if isinstance(off_sem, bool) or not isinstance(off_sem, (int, float)) or not math.isfinite(float(off_sem)):
        raise ValueError(f"{cfg_path}: offset_semantics must be a finite number, got {off_sem!r}")

    fs = cfg.get("feature_schema")
    base_fs_keys = {
        "model1_input_dim",
        "beat_metre_feature_dim",
        "model2_pass1_dim",
        "model2_pass2_extra_dim",
    }
    v1_opt_fs_keys = {
        "model1_global_dim",
        "model1_ibi_bins",
        "model1_event_dim",
        "model1_event_tokens",
    }
    if not isinstance(fs, Mapping) or not base_fs_keys.issubset(fs.keys()) or not set(fs.keys()).issubset(base_fs_keys | v1_opt_fs_keys):
        raise ValueError(
            f"{cfg_path}: feature_schema must contain {sorted(base_fs_keys)} (+ optional {sorted(v1_opt_fs_keys)}), got "
            f"{sorted(fs.keys()) if isinstance(fs, Mapping) else type(fs).__name__}"
        )
    fs_vals = {k: _require_pos_int(fs[k], f"feature_schema.{k}") for k in fs.keys()}

    for sec in ("model1", "reconciler", "beat_metre_refiner", "rerank", "ottava"):
        if not isinstance(cfg.get(sec), Mapping):
            raise ValueError(f"{cfg_path}: missing required section {sec!r}")

    models = cfg.get("models")
    if not isinstance(models, Mapping):
        raise ValueError(f"{cfg_path}: missing or invalid 'models' mapping")

    unknown = [
        k for k in models
        if k not in _COREML_PACKAGE_NAMES
        and not (
            isinstance(k, str)
            and k.startswith(_LONG_PREFIX)
            and _SAFE_BUCKET_RE.fullmatch(k[len(_LONG_PREFIX):]) is not None
        )
    ]
    if unknown:
        raise ValueError(f"{cfg_path}: models contains unsupported model key(s): {unknown}")

    m1_cfg = cfg["model1"]
    long_keys = sorted(k for k in models if isinstance(k, str) and k.startswith(_LONG_PREFIX))
    raw_long_enabled = m1_cfg.get("model1_long_enabled", False)
    if not isinstance(raw_long_enabled, bool):
        raise ValueError(f"{cfg_path}: model1.model1_long_enabled must be a boolean, got {raw_long_enabled!r}")
    long_enabled = raw_long_enabled
    raw_blend_w = m1_cfg.get("long_blend_weight", 0.0)
    if isinstance(raw_blend_w, bool) or not isinstance(raw_blend_w, (int, float)) or not math.isfinite(float(raw_blend_w)):
        raise ValueError(f"{cfg_path}: model1.long_blend_weight must be a finite float in [0.0, 1.0], got {raw_blend_w!r}")
    blend_w = float(raw_blend_w)
    if not (0.0 <= blend_w <= 1.0):
        raise ValueError(f"{cfg_path}: model1.long_blend_weight must be in [0.0, 1.0], got {blend_w!r}")
    if long_enabled:
        if not long_keys:
            raise ValueError(f"{cfg_path}: model1.model1_long_enabled=true requires model1_long_beat_tracker:* entries in models")
        buckets = m1_cfg.get("model1_long_buckets")
        if not isinstance(buckets, list) or not buckets:
            raise ValueError(
                f"{cfg_path}: model1.model1_long_enabled=true requires non-empty model1.model1_long_buckets"
            )
        for b in buckets:
            if not isinstance(b, Mapping):
                raise ValueError(f"{cfg_path}: invalid model1.model1_long_buckets entry: {b!r}")
            ck = b.get("contract_key")
            wf = b.get("window_frames")
            hf = b.get("hop_frames")
            me = b.get("max_events")
            if (
                not isinstance(ck, str)
                or not ck.startswith(_LONG_PREFIX)
                or ck not in models
                or isinstance(wf, bool)
                or not isinstance(wf, int)
                or wf <= 0
                or wf % 2 != 0
                or isinstance(hf, bool)
                or not isinstance(hf, int)
                or hf <= 0
                or hf > wf
                or hf % 2 != 0
                or isinstance(me, bool)
                or not isinstance(me, int)
                or me <= 0
            ):
                raise ValueError(f"{cfg_path}: invalid model1.model1_long_buckets entry: {b!r}")
    elif long_keys:
        raise ValueError(f"{cfg_path}: models contains model1_long_beat_tracker:* entries while model1.model1_long_enabled is false")
    standalone_long = long_enabled and blend_w == 0.0 and bool(long_keys)
    req_models = ("model2_pass1", "model2_pass2") if standalone_long else _REQUIRED_MODELS
    missing_required = [k for k in req_models if k not in models]
    if missing_required:
        raise ValueError(f"{cfg_path}: models missing required entries: {missing_required}")

    if "beat_metre_transformer" not in models and (mlir_dir / "beat_metre_transformer.mlir").is_file():
        raise ValueError(
            f"{mlir_dir / 'beat_metre_transformer.mlir'} exists on disk but 'beat_metre_transformer' "
            "is missing from runtime_config.json models"
        )

    parsed_shapes: Dict[str, Tuple[Dict[str, List[int]], Dict[str, List[int]]]] = {}
    seen_files: Dict[str, str] = {}
    seen_packages: Dict[str, str] = {}
    for model_key, meta in models.items():
        if not isinstance(meta, Mapping):
            raise ValueError(f"{cfg_path}: models.{model_key} must be an object")
        is_long_bucket = model_key.startswith(_LONG_PREFIX)
        base_key = "model1_long_beat_tracker" if is_long_bucket else model_key
        req_fields = (
            "file",
            "compute_precision",
            "input_names",
            "output_names",
            "input_shapes",
            "output_shapes",
            "dtypes",
        )
        missing_fields = [f for f in req_fields if f not in meta]
        if missing_fields:
            raise ValueError(f"{cfg_path}: models.{model_key} missing required contract fields: {missing_fields}")

        mlir_file = _require_safe_rel_filename(meta["file"], f"models.{model_key}.file", suffix=".mlir")
        if mlir_file in seen_files:
            raise ValueError(
                f"{cfg_path}: duplicate StableHLO source file {mlir_file!r} for models.{model_key} "
                f"and models.{seen_files[mlir_file]}"
            )
        seen_files[mlir_file] = model_key
        if not (mlir_dir / mlir_file).is_file():
            raise FileNotFoundError(f"StableHLO graph missing for models.{model_key}: {mlir_dir / mlir_file}")

        pkg_name = _COREML_PACKAGE_NAMES[base_key]
        if "coreml_package" in meta and meta["coreml_package"] is not None:
            pkg_name = _require_safe_rel_filename(
                meta["coreml_package"], f"models.{model_key}.coreml_package", suffix=".mlpackage"
            )
        if not is_long_bucket and pkg_name in seen_packages:
            raise ValueError(
                f"{cfg_path}: duplicate Core ML package destination {pkg_name!r} for models.{model_key} "
                f"and models.{seen_packages[pkg_name]}"
            )
        seen_packages[pkg_name] = model_key
        want_fp16 = _parse_compute_precision(meta["compute_precision"], model_key)
        if model_key == "beat_metre_transformer" and want_fp16:
            raise ValueError(
                f"{cfg_path}: models.beat_metre_transformer must use compute_precision='fp32' (Astra H4)"
            )

        in_names = _validate_name_list(meta["input_names"], f"models.{model_key}.input_names")
        out_names = _validate_name_list(meta["output_names"], f"models.{model_key}.output_names")
        canonical = _CANONICAL_MODEL_IO_VARIANTS[base_key]
        if tuple(in_names) not in canonical["input_names"]:
            raise ValueError(
                f"{cfg_path}: models.{model_key}.input_names={in_names} does not match any canonical "
                f"ordered input contract {[list(v) for v in canonical['input_names']]}"
            )
        if tuple(out_names) not in canonical["output_names"]:
            raise ValueError(
                f"{cfg_path}: models.{model_key}.output_names={out_names} does not match any canonical "
                f"ordered output contract {[list(v) for v in canonical['output_names']]}"
            )
        in_shapes = _validate_shape_map(meta["input_shapes"], in_names, f"models.{model_key}.input_shapes")
        out_shapes = _validate_shape_map(meta["output_shapes"], out_names, f"models.{model_key}.output_shapes")
        _validate_dtypes_map(meta["dtypes"], in_names, out_names, f"models.{model_key}.dtypes")
        parsed_shapes[model_key] = (in_shapes, out_shapes)

    if "model1_beat_tracker" in parsed_shapes:
        m1_in_sh = parsed_shapes["model1_beat_tracker"][0]
        if "x" not in m1_in_sh or m1_in_sh["x"][-1] != fs_vals["model1_input_dim"]:
            raise ValueError(
                f"{cfg_path}: models.model1_beat_tracker input 'x' dim mismatches feature_schema.model1_input_dim="
                f"{fs_vals['model1_input_dim']}"
            )
    for lk in long_keys:
        l_in_sh, l_out_sh = parsed_shapes[lk]
        if "x" not in l_in_sh or l_in_sh["x"][-1] != fs_vals["model1_input_dim"]:
            raise ValueError(
                f"{cfg_path}: models.{lk} input 'x' dim mismatches feature_schema.model1_input_dim="
                f"{fs_vals['model1_input_dim']}"
            )
        if "model1_event_dim" in fs_vals and (
            "ev_feats" not in l_in_sh or l_in_sh["ev_feats"][-1] != fs_vals["model1_event_dim"]
        ):
            raise ValueError(
                f"{cfg_path}: models.{lk} input 'ev_feats' dim mismatches feature_schema.model1_event_dim="
                f"{fs_vals['model1_event_dim']}"
            )
        if "model1_ibi_bins" in fs_vals and (
            "ibi_logits" not in l_out_sh or l_out_sh["ibi_logits"][-1] != fs_vals["model1_ibi_bins"]
        ):
            raise ValueError(
                f"{cfg_path}: models.{lk} output 'ibi_logits' dim mismatches feature_schema.model1_ibi_bins="
                f"{fs_vals['model1_ibi_bins']}"
            )
    p1_in_sh, p1_out_sh = parsed_shapes["model2_pass1"]
    if "x" not in p1_in_sh or p1_in_sh["x"][-1] != fs_vals["model2_pass1_dim"]:
        raise ValueError(
            f"{cfg_path}: models.model2_pass1 input 'x' dim mismatches feature_schema.model2_pass1_dim="
            f"{fs_vals['model2_pass1_dim']}"
        )
    if "beat_metre_transformer" in parsed_shapes:
        bm_in_sh, bm_out_sh = parsed_shapes["beat_metre_transformer"]
        if "x_beats" not in bm_in_sh or bm_in_sh["x_beats"][-1] != fs_vals["beat_metre_feature_dim"]:
            raise ValueError(
                f"{cfg_path}: models.beat_metre_transformer input 'x_beats' dim mismatches "
                f"feature_schema.beat_metre_feature_dim={fs_vals['beat_metre_feature_dim']}"
            )
        if "phase_logits" in bm_out_sh:
            ph_sh = bm_out_sh["phase_logits"]
            max_b = bm_in_sh["x_beats"][1]
            if len(ph_sh) != 3 or ph_sh[1] != max_b or ph_sh[2] != 8:
                raise ValueError(
                    f"{cfg_path}: models.beat_metre_transformer output 'phase_logits' shape={ph_sh} "
                    f"expected [B, {max_b}, 8]"
                )
    p2_in_sh = parsed_shapes["model2_pass2"][0]
    p2_base_dim = p1_out_sh["hidden"][-1] if "hidden" in p1_out_sh else fs_vals["model2_pass1_dim"]
    if "x" not in p2_in_sh or p2_in_sh["x"][-1] != p2_base_dim + fs_vals["model2_pass2_extra_dim"]:
        raise ValueError(
            f"{cfg_path}: models.model2_pass2 input 'x' dim={p2_in_sh.get('x')} != "
            f"base_dim({p2_base_dim}) + feature_schema.model2_pass2_extra_dim({fs_vals['model2_pass2_extra_dim']})"
        )

    return cfg


def _extract_mlir_main_signature(mlir_path: Path) -> Tuple[List[Tuple[List[int], str]], List[Tuple[List[int], str]]]:
    """Parse a StableHLO `.mlir` file and return `([(shape, dtype), ...], [(shape, dtype), ...])` for `@main`."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir

    mlir_text = mlir_path.read_text(encoding="utf-8")
    if not mlir_text.strip():
        raise ValueError(f"{mlir_path.name}: StableHLO MLIR file is empty")
    context = jax_mlir.make_ir_context()
    try:
        hlo_module = ir.Module.parse(mlir_text, context=context)
    except Exception as exc:
        raise ValueError(f"{mlir_path.name}: failed to parse StableHLO MLIR: {exc}") from exc

    main_op = None
    for op in hlo_module.body.operations:
        if op.operation.name == "func.func" and getattr(op, "sym_name", None) is not None:
            if op.sym_name.value == "main":
                main_op = op
                break
    if main_op is None:
        raise ValueError(f"{mlir_path.name}: missing `func.func @main` in StableHLO MLIR")

    func_type = ir.FunctionType(main_op.function_type.value)

    def _unpack_types(mlir_types: Sequence[Any], kind: str) -> List[Tuple[List[int], str]]:
        out: List[Tuple[List[int], str]] = []
        for idx, t in enumerate(mlir_types):
            try:
                rt = ir.RankedTensorType(t)
            except Exception as exc:
                raise ValueError(f"{mlir_path.name}: {kind}[{idx}] is not a ranked tensor: {t}") from exc
            elem_str = str(rt.element_type)
            if elem_str not in _MLIR_ELEM_TYPE_TO_DTYPE:
                raise ValueError(f"{mlir_path.name}: {kind}[{idx}] unsupported MLIR dtype {elem_str!r}")
            shape = [int(d) for d in rt.shape]
            if any(d <= 0 for d in shape):
                raise ValueError(f"{mlir_path.name}: {kind}[{idx}] must have static positive shape, got {shape}")
            out.append((shape, _MLIR_ELEM_TYPE_TO_DTYPE[elem_str]))
        return out

    return _unpack_types(func_type.inputs, "input"), _unpack_types(func_type.results, "output")


def validate_mlir_against_contract(
    mlir_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    input_shapes: Mapping[str, Sequence[int]],
    output_shapes: Mapping[str, Sequence[int]],
    dtypes: Mapping[str, str],
) -> None:
    """Validate that StableHLO `@main` tensor arity, shapes, and dtypes match the JSON contract strictly."""
    actual_inputs, actual_outputs = _extract_mlir_main_signature(mlir_path)
    if len(actual_inputs) != len(input_names):
        raise ValueError(
            f"{mlir_path.name}: contract declares {len(input_names)} inputs {list(input_names)}, "
            f"but MLIR @main has {len(actual_inputs)} inputs"
        )
    if len(actual_outputs) != len(output_names):
        raise ValueError(
            f"{mlir_path.name}: contract declares {len(output_names)} outputs {list(output_names)}, "
            f"but MLIR @main has {len(actual_outputs)} outputs"
        )

    for idx, (name, (act_shape, act_dtype)) in enumerate(zip(input_names, actual_inputs)):
        exp_shape = [int(d) for d in input_shapes[name]]
        exp_dtype = str(dtypes[name])
        if act_shape != exp_shape:
            raise ValueError(
                f"{mlir_path.name}: input[{idx}] ({name}) shape mismatch: MLIR={act_shape} != contract={exp_shape}"
            )
        if act_dtype != exp_dtype:
            raise ValueError(
                f"{mlir_path.name}: input[{idx}] ({name}) dtype mismatch: MLIR={act_dtype!r} != contract={exp_dtype!r}"
            )

    for idx, (name, (act_shape, act_dtype)) in enumerate(zip(output_names, actual_outputs)):
        exp_shape = [int(d) for d in output_shapes[name]]
        exp_dtype = str(dtypes[name])
        if act_shape != exp_shape:
            raise ValueError(
                f"{mlir_path.name}: output[{idx}] ({name}) shape mismatch: MLIR={act_shape} != contract={exp_shape}"
            )
        if act_dtype != exp_dtype:
            raise ValueError(
                f"{mlir_path.name}: output[{idx}] ({name}) dtype mismatch: MLIR={act_dtype!r} != contract={exp_dtype!r}"
            )


def _rename_features_collision_safe(
    ct_module: Any,
    spec: Any,
    cur_names: Sequence[str],
    target_names: Sequence[str],
    prefix: str,
) -> None:
    if list(cur_names) == list(target_names):
        return
    if len(set(cur_names) & set(target_names)) == 0:
        for old, new in zip(cur_names, target_names):
            ct_module.utils.rename_feature(spec, old, new)
        return
    tmp_names = [f"{prefix}_{i}" for i in range(len(cur_names))]
    for old, tmp in zip(cur_names, tmp_names):
        ct_module.utils.rename_feature(spec, old, tmp)
    for tmp, new in zip(tmp_names, target_names):
        ct_module.utils.rename_feature(spec, tmp, new)


_FP32_SENSITIVE_OPS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "log",
        "log1p",
        "exp",
        "exp2",
        "softmax",
        "reduce_sum",
        "reduce_max",
        "reduce_mean",
        "sub",
        "real_div",
        "sqrt",
        "rsqrt",
        "pow",
        "sigmoid",
        "tanh",
        "layer_norm",
    }
)


_POSITION_INPUT = "ev_times"
_MASK_INPUTS = frozenset({"valid_mask", "global_mask", "ev_mask"})


def _op_arguments(op: Any) -> Iterator[Any]:
    for value in op.inputs.values():
        for var in value if isinstance(value, (list, tuple)) else (value,):
            if var is not None:
                yield var


def position_op_names(function: Any, input_names: Sequence[str]) -> Set[str]:
    """Names (first output) of the ops of a MIL function that compute positions.

    These are all ops `sin` and `cos` depend on, and all ops made of `ev_times` until it meets the
    network's activations. FP16 resolves only 1/16 s at 64-128 s and whole frames up to 2048, so
    keeping `sin`/`cos` themselves in FP32 does not help once their arguments are rounded.
    """
    if len(function.inputs) != len(input_names):
        raise ValueError(f"expected {len(input_names)} function inputs, got {len(function.inputs)}")
    # The converted function's inputs are in contract order (they are renamed after conversion).
    inputs = dict(zip(input_names, function.inputs.values()))
    ops = list(function.operations)
    producer = {id(out): op for op in ops for out in op.outputs}

    activations = {id(v) for n, v in inputs.items() if n != _POSITION_INPUT and n not in _MASK_INPUTS}
    times = {id(v) for n, v in inputs.items() if n == _POSITION_INPUT}
    names: Set[str] = set()
    for op in ops:  # in topological order
        if not op.outputs:  # a void op computes nothing (and has no name to go by)
            continue
        args = {id(v) for v in _op_arguments(op)}
        if args & activations:
            activations.update(id(out) for out in op.outputs)
        elif args & times:
            names.add(op.outputs[0].name)
            times.update(id(out) for out in op.outputs)

    # Visited apart from `names`: ops made of `ev_times` are in it, their other arguments are not yet.
    visited: Set[int] = set()
    stack = [op for op in ops if op.op_type in ("sin", "cos")]
    while stack:
        for var in _op_arguments(stack.pop()):
            op = producer.get(id(var))
            if op is None or op.op_type == "const" or id(var) in activations:
                continue
            if id(op) not in visited:
                visited.add(id(op))
                names.add(op.outputs[0].name)
                stack.append(op)
    return names


def make_selective_fp32_op_selector(model_key: str, input_names: Sequence[str] = ()):
    """Return a `coremltools` `op_selector` keeping precision-sensitive ops in FP32 (Astra H4).

    With `input_names` (contract order), the ops computing positions stay FP32 as well.
    """
    is_long_or_v13 = model_key.startswith(_LONG_PREFIX) or model_key == "model1_beat_tracker"
    positions: Dict[int, Set[str]] = {}

    def _is_position(op: Any) -> bool:
        if not op.outputs:
            return False
        block = op.enclosing_block
        while block.outer_op is not None:
            block = block.outer_op.enclosing_block
        # Computed at the function's first op, before the pass changes the function.
        if id(block) not in positions:
            positions[id(block)] = position_op_names(block, input_names)
        return op.outputs[0].name in positions[id(block)]

    def _op_selector(op: Any) -> bool:
        if model_key == "beat_metre_transformer":
            return False
        if not is_long_or_v13:
            return True
        if input_names and _is_position(op):
            return False
        return str(getattr(op, "op_type", "")).lower() not in _FP32_SENSITIVE_OPS

    return _op_selector


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(f.stat().st_size) for f in path.rglob("*") if f.is_file())


def _weight_bin_size_bytes(pkg_path: Path) -> int:
    return int((pkg_path / "Data" / "com.apple.CoreML" / "weights" / "weight.bin").stat().st_size) if (
        pkg_path / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    ).is_file() else 0


def _apply_weight_quantization(mlmodel: Any, *, model_key: str, weight_quantize: str) -> Any:
    """Apply per-channel symmetric INT8 quantization scoped ONLY to linear/conv/matmul weights (BeatMetre ALWAYS strict FP32)."""
    if weight_quantize == "none" or model_key == "beat_metre_transformer":
        return mlmodel
    if weight_quantize != "int8":
        raise ValueError(f"Unsupported weight_quantize={weight_quantize!r}; expected 'int8' or 'none'")
    import coremltools.optimize.coreml as cto

    q_cfg = cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=512,
    )
    opt_cfg = cto.OptimizationConfig(
        global_config=None,
        op_type_configs={
            "linear": q_cfg,
            "conv": q_cfg,
            "conv_transpose": q_cfg,
            "matmul": q_cfg,
        },
    )
    return cto.linear_quantize_weights(mlmodel, config=opt_cfg)


def convert_mlir_to_mlpackage(
    mlir_path: Path,
    output_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    input_shapes: Mapping[str, Sequence[int]],
    output_shapes: Mapping[str, Sequence[int]],
    dtypes: Mapping[str, str],
    fp16: bool = True,
    model_key: str = "",
    weight_quantize: str = "int8",
) -> None:
    validate_mlir_against_contract(
        mlir_path,
        input_names=input_names,
        output_names=output_names,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        dtypes=dtypes,
    )

    import coremltools as ct
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir
    from stablehlo_coreml import build_pass_pipeline, convert

    mlir_text = mlir_path.read_text(encoding="utf-8")
    context = jax_mlir.make_ir_context()
    hlo_module = ir.Module.parse(mlir_text, context=context)

    pass_pipeline = build_pass_pipeline()
    if model_key == "beat_metre_transformer" or not fp16:
        pass_pipeline.remove_passes(["common::add_fp16_cast"])
    elif model_key.startswith(_LONG_PREFIX) or model_key == "model1_beat_tracker":
        pass_pipeline.set_options(
            "common::add_fp16_cast",
            {"op_selector": make_selective_fp32_op_selector(model_key, input_names)},
        )

    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    mlmodel = ct.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=pass_pipeline,
    )

    spec = mlmodel.get_spec()
    cur_inputs = list(mlmodel.input_description)
    cur_outputs = list(mlmodel.output_description)
    if len(cur_inputs) != len(input_names):
        raise ValueError(f"{mlir_path.name}: expected {len(input_names)} inputs, got {len(cur_inputs)}")
    if len(cur_outputs) != len(output_names):
        raise ValueError(f"{mlir_path.name}: expected {len(output_names)} outputs, got {len(cur_outputs)}")

    _rename_features_collision_safe(ct, spec, cur_inputs, input_names, "__mts_tmp_in")
    _rename_features_collision_safe(ct, spec, cur_outputs, output_names, "__mts_tmp_out")

    weights_dir = mlmodel.weights_dir
    if getattr(mlmodel, "__proxy__", None) is not None:
        mlmodel.__proxy__ = None
    renamed = ct.models.model.MLModel(spec, weights_dir=weights_dir)
    renamed = _apply_weight_quantization(renamed, model_key=model_key, weight_quantize=weight_quantize)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    renamed.save(str(output_path))
    eff_wq = "none" if model_key == "beat_metre_transformer" else weight_quantize
    print(f"Saved Core ML bundle: {output_path} (weight_quantize={eff_wq})")


def merge_multifunction_mlpackage(
    bucket_packages: Sequence[Tuple[str, Path]],
    output_path: Path,
) -> Path:
    """Merge per-bucket `Model1Long` `.mlpackage` files into one iOS 18 multifunction `.mlpackage`."""
    import coremltools as ct

    if not bucket_packages:
        raise ValueError("merge_multifunction_mlpackage requires at least one bucket package")
    desc = ct.utils.MultiFunctionDescriptor()
    first_name = bucket_packages[0][0]
    for b_name, pkg_path in bucket_packages:
        desc.add_function(str(pkg_path), src_function_name="main", target_function_name=str(b_name))
    desc.default_function_name = str(first_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ct.utils.save_multifunction(desc, str(output_path))
    total_mib = _dir_size_bytes(output_path) / (1024.0 * 1024.0)
    merged_wb = _weight_bin_size_bytes(output_path)
    single_wb = max((_weight_bin_size_bytes(p) for _, p in bucket_packages), default=0)
    print(
        f"Saved multifunction Core ML bundle: {output_path} "
        f"(functions={[b for b, _ in bucket_packages]}, size={total_mib:.2f} MiB, "
        f"weight_bin={merged_wb / (1024.0 * 1024.0):.2f} MiB)"
    )
    if single_wb > 0 and merged_wb > 1.5 * single_wb:
        print(
            f"[WARNING] Merged weight.bin ({merged_wb / (1024.0 * 1024.0):.2f} MiB) exceeds "
            f"1.5x single bucket ({single_wb / (1024.0 * 1024.0):.2f} MiB); "
            "coremltools may not have deduplicated shared weights across buckets!"
        )
    return output_path


def resolve_conversion_plan(
    mlir_dir: Path,
    *,
    force_fp32: bool = False,
    weight_quantize: str = "int8",
) -> List[Dict[str, Any]]:
    """Validate `runtime_config.json` + all StableHLO `.mlir` graphs and return concrete conversion entries."""
    if weight_quantize not in ("int8", "none"):
        raise ValueError(f"Unsupported weight_quantize={weight_quantize!r}; expected 'int8' or 'none'")
    cfg = load_and_validate_runtime_config(mlir_dir)
    models = cfg["models"]

    ordered_keys = list(_MODEL_ORDER)
    long_keys = sorted(k for k in models if k.startswith(_LONG_PREFIX))
    ordered_keys = long_keys + ordered_keys

    plan: List[Dict[str, Any]] = []
    for model_key in ordered_keys:
        if model_key not in models:
            continue
        meta = models[model_key]
        is_long_bucket = model_key.startswith(_LONG_PREFIX)
        bucket_name = model_key[len(_LONG_PREFIX):] if is_long_bucket else None
        base_key = "model1_long_beat_tracker" if is_long_bucket else model_key
        mp = mlir_dir / str(meta["file"])
        in_names = [str(x) for x in meta["input_names"]]
        out_names = [str(x) for x in meta["output_names"]]
        in_shapes = {k: [int(d) for d in v] for k, v in meta["input_shapes"].items()}
        out_shapes = {k: [int(d) for d in v] for k, v in meta["output_shapes"].items()}
        dtypes = {str(k): str(v) for k, v in meta["dtypes"].items()}

        validate_mlir_against_contract(
            mp,
            input_names=in_names,
            output_names=out_names,
            input_shapes=in_shapes,
            output_shapes=out_shapes,
            dtypes=dtypes,
        )

        pkg_name = str(meta.get("coreml_package") or _COREML_PACKAGE_NAMES[base_key])
        if is_long_bucket and bucket_name:
            standalone_pkg_name = _require_safe_rel_filename(
                f"MidiToScore_BeatTrackerLong_{bucket_name}.mlpackage",
                f"models.{model_key}.standalone_pkg_name",
                suffix=".mlpackage",
            )
        else:
            standalone_pkg_name = pkg_name
        eff_fp16 = False if (force_fp32 or model_key == "beat_metre_transformer") else _parse_compute_precision(meta["compute_precision"], model_key)
        eff_wq = "none" if (force_fp32 or weight_quantize == "none" or model_key == "beat_metre_transformer") else weight_quantize
        plan.append(
            {
                "mlir_path": mp,
                "pkg_name": pkg_name,
                "standalone_pkg_name": standalone_pkg_name,
                "bucket_name": bucket_name,
                "is_long_bucket": is_long_bucket,
                "model_key": model_key,
                "input_names": in_names,
                "output_names": out_names,
                "input_shapes": in_shapes,
                "output_shapes": out_shapes,
                "dtypes": dtypes,
                "fp16": eff_fp16,
                "weight_quantize": eff_wq,
            }
        )
    return plan


def main(argv: Sequence[str] | None = None) -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Convert StableHLO .mlir models to Core ML .mlpackage.")
    p.add_argument("--mlir-dir", type=Path, default=root / "stablehlo")
    p.add_argument("--output-dir", type=Path, default=root / "coreml_models")
    p.add_argument("--fp32", action="store_true", help="Keep FP32 compute instead of FP16.")
    p.add_argument(
        "--weight-quantize",
        choices=("int8", "none"),
        default="int8",
        help="Post-training weight-only compression for M1/M2 (BeatMetre always stays strict FP32).",
    )
    p.add_argument("--no-multifunction", action="store_true", help="Emit standalone per-bucket Model1Long packages.")
    p.add_argument("--validate-only", action="store_true", help="Validate runtime_config.json and MLIR signatures only (Linux safe).")
    args = p.parse_args(argv)

    plan = resolve_conversion_plan(
        args.mlir_dir,
        force_fp32=bool(args.fp32),
        weight_quantize=str(args.weight_quantize),
    )
    if args.validate_only:
        summary = [
            {
                "model_key": item["model_key"],
                "file": item["mlir_path"].name,
                "pkg_name": item["standalone_pkg_name"] if args.no_multifunction else item["pkg_name"],
                "fp16": bool(item["fp16"]),
                "weight_quantize": str(item["weight_quantize"]),
                "inputs": item["input_shapes"],
                "outputs": item["output_shapes"],
            }
            for item in plan
        ]
        print(json.dumps({"status": "ok", "models": summary}, indent=2))
        return

    long_pkgs: List[Tuple[str, Path]] = []
    tmp_long_dir = args.output_dir / ".long_buckets_tmp"
    for item in plan:
        if item["is_long_bucket"] and not args.no_multifunction:
            dst = tmp_long_dir / item["standalone_pkg_name"]
        else:
            dst = args.output_dir / item["standalone_pkg_name"]
        convert_mlir_to_mlpackage(
            item["mlir_path"],
            dst,
            input_names=item["input_names"],
            output_names=item["output_names"],
            input_shapes=item["input_shapes"],
            output_shapes=item["output_shapes"],
            dtypes=item["dtypes"],
            fp16=bool(item["fp16"]),
            model_key=str(item["model_key"]),
            weight_quantize=str(item["weight_quantize"]),
        )
        if item["is_long_bucket"] and not args.no_multifunction:
            long_pkgs.append((str(item["bucket_name"]), dst))

    if long_pkgs:
        merge_multifunction_mlpackage(long_pkgs, args.output_dir / _COREML_PACKAGE_NAMES["model1_long_beat_tracker"])
        shutil.rmtree(tmp_long_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

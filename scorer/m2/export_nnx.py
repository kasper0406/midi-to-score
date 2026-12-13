"""Portable StableHLO export, op audit, and FP32/FP16 parity verifier for v0.1.0 Flax NNX models."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..ottava import (
    DEFAULT_OTTAVA_BIAS_8VA,
    DEFAULT_OTTAVA_BIAS_8VB,
    DEFAULT_OTTAVA_COST_8VA,
    DEFAULT_OTTAVA_COST_8VB,
    DEFAULT_OTTAVA_NEURAL_WEIGHT,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB,
)
from .beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX
from .model1_nnx import Model1Config, SymbolicBeatTrackerNNX, count_parameters
from .model2_nnx import (
    NUM_SCALE_CLASSES,
    Model2Config,
    NoteRefinerPass1NNX,
    NoteRefinerPass2NNX,
    TwoPassNoteRefinerNNX,
)
from .reconciler import ReconcilerConfig
from .rerank import RerankConfig
from .vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_V4,
    BM_MAX_BEATS,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_STRIDE,
    M1_WINDOW_FRAMES,
    M2_PASS1_DIM,
    M2_PASS2_DIM_V4,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_EVENT_CLASSES,
    NUM_IBI_BINS,
    NUM_ONSET_CLASSES,
    NUM_OTTAVA_CLASSES,
    NUM_PULSE_GROUPINGS,
    NUM_SPELLING_STEPS,
    NUM_WRITTEN_TS,
)

RUNTIME_CONFIG_SCHEMA_VERSION: int = 2
RUNTIME_CONFIG_ENGINE_ABI: int = 1
RUNTIME_CONFIG_MODEL_VERSION: str = "v0.5.0"

_SUPPORTED_COMPUTE_PRECISIONS = frozenset(
    {"fp16", "float16", "fp16_default", "fp32", "float32", "fp32_explicit_required"}
)
_SUPPORTED_CONTRACT_DTYPES = frozenset({"float32", "float16", "bfloat16", "int32", "int64", "bool"})

MODEL_IO_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "model1_beat_tracker": {
        "file": "model1_beat_tracker.mlir",
        "coreml_package": "MidiToScore_BeatTracker.mlpackage",
        "compute_precision": "fp16",
        "required": True,
        "supported_input_dims": (M1_INPUT_DIM, M1_INPUT_DIM_V7),
        "variants": {
            "local_only": {
                "input_names": ("x", "valid_mask"),
            },
            "global_context": {
                "input_names": ("x", "valid_mask", "x_global", "global_mask"),
            },
        },
        "output_names": (
            "event_logits",
            "grouping_logits",
            "ibi_logits",
            "phase_sc",
            "subbeat_logits",
            "subframe",
            "ts_change_logits",
            "written_ts_logits",
        ),
    },
    "beat_metre_transformer": {
        "file": "beat_metre_transformer.mlir",
        "coreml_package": "MidiToScore_BeatMetre.mlpackage",
        "compute_precision": "fp32",
        "required": False,
        "supported_feature_dims": (BM_FEATURE_DIM, BM_FEATURE_DIM_V4),
        "input_names": ("x_beats", "valid_mask"),
        "output_names": (
            "downbeat_logits",
            "grouping_logits",
            "octave_logits",
            "written_ts_logits",
        ),
    },
    "model2_pass1": {
        "file": "model2_pass1.mlir",
        "coreml_package": "MidiToScore_NoteRefinerPass1.mlpackage",
        "compute_precision": "fp16",
        "required": True,
        "supported_input_dims": (M2_PASS1_DIM,),
        "input_names": ("x", "valid_mask"),
        "variants": {
            "standard": {
                "output_names": ("onset_logits", "scale_logits", "staff_logits"),
            },
            "shared_encoder": {
                "output_names": ("onset_logits", "scale_logits", "staff_logits", "hidden"),
            },
        },
    },
    "model2_pass2": {
        "file": "model2_pass2.mlir",
        "coreml_package": "MidiToScore_NoteRefinerPass2.mlpackage",
        "compute_precision": "fp16",
        "required": True,
        "supported_extra_dims": (M2_PASS2_EXTRA_DIM, M2_PASS2_EXTRA_DIM_V3, M2_PASS2_EXTRA_DIM_V4),
        "input_names": ("x", "valid_mask"),
        "variants": {
            "base": {
                "output_names": ("duration_log_q", "duration_logits", "spelling_logits", "voice_logits"),
            },
            "ottava": {
                "output_names": (
                    "duration_log_q",
                    "duration_logits",
                    "ottava_logits",
                    "spelling_logits",
                    "voice_logits",
                ),
            },
        },
    },
}


@dataclass(frozen=True)
class BeatMetreRefinerConfig:
    """Authoritative BeatMetre post-DP refiner defaults matching Rust `BeatMetreRefinerConfig`."""

    metre_change_cost: float = 120.0
    written_ts_change_cost: float = 65.0
    min_dwell_bars: int = 6
    boundary_bonus: float = 10.0
    strong_boundary_thresh: float = 0.25
    written_ts_min_dwell_bars: int = 6
    grouping_weight: float = 1.0
    downbeat_weight: float = 1.2
    bm_wts_weight: float = 0.75
    wts_rel_weight: float = 0.5
    joint_wts_change_frac: float = 0.25
    incomplete_bar_switch_cost: float = 9.0
    local_boundary_max_shift_bars: int = 2


@dataclass(frozen=True)
class ModelIOContract:
    """Resolved concrete I/O contract for one exported neural graph."""

    model_key: str
    file: str
    coreml_package: str
    compute_precision: str
    input_names: Tuple[str, ...]
    output_names: Tuple[str, ...]
    input_shapes: Dict[str, Tuple[int, ...]]
    output_shapes: Dict[str, Tuple[int, ...]]
    dtypes: Dict[str, str]

    def to_runtime_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "mlir_file": self.file,
            "coreml_package": self.coreml_package,
            "compute_precision": self.compute_precision,
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "input_shapes": {k: [int(d) for d in v] for k, v in self.input_shapes.items()},
            "output_shapes": {k: [int(d) for d in v] for k, v in self.output_shapes.items()},
            "dtypes": dict(self.dtypes),
        }


def _dtype_to_contract_str(dtype: Any) -> str:
    dt = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float32): "float32",
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
    }
    if dt not in mapping:
        raise ValueError(f"Unsupported StableHLO export dtype {dt!r}; expected float32, float16, or bfloat16.")
    return mapping[dt]


def _require_pos_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{label} must be a positive integer, got {val!r}")
    return int(val)


def _coerce_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be a finite float, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return out


def _coerce_typed_dataclass_overlay(
    cls: type,
    defaults: Mapping[str, Any],
    override: Optional[Mapping[str, Any]],
    *,
    section_name: str,
) -> Dict[str, Any]:
    """Overlay validated fields onto dataclass defaults without silent type corruption."""
    cfg = _to_jsonable(defaults)
    if override is None:
        return cfg
    if not isinstance(override, Mapping):
        raise ValueError(f"{section_name} override must be a mapping, got {type(override).__name__}")
    for key, raw_val in override.items():
        if key not in cfg:
            continue
        ref = cfg[key]
        if isinstance(ref, bool):
            if not isinstance(raw_val, (bool, np.bool_)):
                raise ValueError(f"{section_name}.{key} must be a bool, got {raw_val!r}")
            cfg[key] = bool(raw_val)
        elif isinstance(ref, int):
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, np.integer)):
                raise ValueError(f"{section_name}.{key} must be an int, got {raw_val!r}")
            cfg[key] = int(raw_val)
        elif isinstance(ref, float):
            cfg[key] = _coerce_finite_float(raw_val, f"{section_name}.{key}")
        else:
            cfg[key] = _to_jsonable(raw_val)
    cls(**cfg)
    return cfg


def resolve_model_io_contract(
    model: nnx.Module,
    *,
    batch_size: int = 1,
    dtype: Any = jnp.float32,
) -> ModelIOContract:
    """Resolve the canonical `MODEL_IO_CONTRACTS` entry and exact tensor shapes/dtypes for an NNX graph."""
    b = _require_pos_int(batch_size, "batch_size")
    dt_str = _dtype_to_contract_str(dtype)
    cfg_obj = getattr(model, "config", None)
    model_cdtype = str(getattr(cfg_obj, "compute_dtype", "float32"))
    if model_cdtype == "bfloat16" and dt_str != "bfloat16":
        raise ValueError(
            f"{type(model).__name__} has compute_dtype={model_cdtype!r} which emits bfloat16 tensors "
            f"incompatible with requested export dtype={dt_str!r}; instantiate with compute_dtype='float32'."
        )

    if isinstance(model, SymbolicBeatTrackerNNX):
        spec = MODEL_IO_CONTRACTS["model1_beat_tracker"]
        cfg = model.config
        win = _require_pos_int(cfg.window_frames, "model1.window_frames")
        if win % M1_STRIDE != 0:
            raise ValueError(f"model1.window_frames={win} must be divisible by M1_STRIDE={M1_STRIDE}")
        n_tok = win // M1_STRIDE
        d_in = _require_pos_int(cfg.input_dim, "model1.input_dim")
        if d_in not in spec["supported_input_dims"]:
            raise ValueError(
                f"Unsupported Model 1 input_dim={d_in}; expected one of {spec['supported_input_dims']}"
            )
        g_tok = int(getattr(cfg, "global_tokens", 0))
        if g_tok < 0:
            raise ValueError(f"model1.global_tokens must be >= 0, got {g_tok}")
        if g_tok > 0:
            g_dim = _require_pos_int(cfg.global_dim, "model1.global_dim")
            in_names = tuple(spec["variants"]["global_context"]["input_names"])
            in_shapes: Dict[str, Tuple[int, ...]] = {
                "x": (b, win, d_in),
                "valid_mask": (b, win),
                "x_global": (b, g_tok, g_dim),
                "global_mask": (b, g_tok),
            }
        else:
            in_names = tuple(spec["variants"]["local_only"]["input_names"])
            in_shapes = {
                "x": (b, win, d_in),
                "valid_mask": (b, win),
            }
        out_names = tuple(spec["output_names"])
        out_shapes: Dict[str, Tuple[int, ...]] = {
            "event_logits": (b, win, NUM_EVENT_CLASSES),
            "grouping_logits": (b, n_tok, NUM_PULSE_GROUPINGS),
            "ibi_logits": (b, win, NUM_IBI_BINS),
            "phase_sc": (b, win, 2),
            "subbeat_logits": (b, win),
            "subframe": (b, win),
            "ts_change_logits": (b, n_tok),
            "written_ts_logits": (b, n_tok, NUM_WRITTEN_TS),
        }
        model_key = "model1_beat_tracker"

    elif isinstance(model, BeatMetreTransformerNNX):
        spec = MODEL_IO_CONTRACTS["beat_metre_transformer"]
        cfg = model.config
        max_b = _require_pos_int(cfg.max_beats, "beat_metre.max_beats")
        feat_dim = _require_pos_int(cfg.feature_dim, "beat_metre.feature_dim")
        if feat_dim not in spec["supported_feature_dims"]:
            raise ValueError(
                f"Unsupported BeatMetre feature_dim={feat_dim}; expected one of {spec['supported_feature_dims']}"
            )
        in_names = tuple(spec["input_names"])
        in_shapes = {
            "x_beats": (b, max_b, feat_dim),
            "valid_mask": (b, max_b),
        }
        out_names = tuple(spec["output_names"])
        out_shapes = {
            "downbeat_logits": (b, max_b),
            "grouping_logits": (b, max_b, NUM_PULSE_GROUPINGS),
            "octave_logits": (b, max_b, 3),
            "written_ts_logits": (b, max_b, NUM_WRITTEN_TS),
        }
        model_key = "beat_metre_transformer"

    elif isinstance(model, NoteRefinerPass1NNX):
        spec = MODEL_IO_CONTRACTS["model2_pass1"]
        cfg = model.config
        win = _require_pos_int(cfg.window_notes, "model2_pass1.window_notes")
        d_in = _require_pos_int(cfg.input_dim, "model2_pass1.input_dim")
        d_model = _require_pos_int(cfg.d_model, "model2_pass1.d_model")
        if d_in not in spec["supported_input_dims"]:
            raise ValueError(
                f"Unsupported Model 2 Pass 1 input_dim={d_in}; expected one of {spec['supported_input_dims']}"
            )
        variant = "shared_encoder" if bool(cfg.return_hidden) else "standard"
        in_names = tuple(spec["input_names"])
        in_shapes = {
            "x": (b, win, d_in),
            "valid_mask": (b, win),
        }
        out_names = tuple(spec["variants"][variant]["output_names"])
        out_shapes = {
            "onset_logits": (b, win, NUM_ONSET_CLASSES),
            "scale_logits": (b, NUM_SCALE_CLASSES),
            "staff_logits": (b, win, 2),
        }
        if bool(cfg.return_hidden):
            out_shapes["hidden"] = (b, win, d_model)
        model_key = "model2_pass1"

    elif isinstance(model, NoteRefinerPass2NNX):
        spec = MODEL_IO_CONTRACTS["model2_pass2"]
        cfg = model.config
        win = _require_pos_int(cfg.window_notes, "model2_pass2.window_notes")
        d_in = _require_pos_int(cfg.input_dim, "model2_pass2.input_dim")
        d_model = _require_pos_int(cfg.d_model, "model2_pass2.d_model")
        extra_dim = _require_pos_int(cfg.pass2_extra_dim, "model2_pass2.pass2_extra_dim")
        if extra_dim not in spec["supported_extra_dims"]:
            raise ValueError(
                f"Unsupported Model 2 Pass 2 pass2_extra_dim={extra_dim}; "
                f"expected one of {spec['supported_extra_dims']}"
            )
        if d_in not in (M2_PASS1_DIM + extra_dim, d_model + extra_dim):
            raise ValueError(
                f"Incompatible Model 2 Pass 2 input_dim={d_in} for pass2_extra_dim={extra_dim} "
                f"and d_model={d_model} (expected {M2_PASS1_DIM + extra_dim} or {d_model + extra_dim})."
            )
        voice_out_dim = (
            win + 2 if bool(cfg.full_window_voice_pointer) else _require_pos_int(cfg.voice_lookback, "voice_lookback") + 2
        )
        variant = "ottava" if bool(cfg.enable_ottava_head) else "base"
        in_names = tuple(spec["input_names"])
        in_shapes = {
            "x": (b, win, d_in),
            "valid_mask": (b, win),
        }
        out_names = tuple(spec["variants"][variant]["output_names"])
        out_shapes = {
            "duration_log_q": (b, win),
            "duration_logits": (b, win, NUM_DURATION_CLASSES),
            "spelling_logits": (b, win, NUM_SPELLING_STEPS),
            "voice_logits": (b, win, voice_out_dim),
        }
        if bool(cfg.enable_ottava_head):
            out_shapes["ottava_logits"] = (b, win, NUM_OTTAVA_CLASSES)
        model_key = "model2_pass2"

    else:
        raise TypeError(
            f"Unsupported NNX model type {type(model).__name__}; expected one of "
            "SymbolicBeatTrackerNNX, BeatMetreTransformerNNX, NoteRefinerPass1NNX, NoteRefinerPass2NNX."
        )

    dtypes = {name: dt_str for name in (*in_names, *out_names)}
    return ModelIOContract(
        model_key=model_key,
        file=str(spec["file"]),
        coreml_package=str(spec["coreml_package"]),
        compute_precision=str(spec["compute_precision"]),
        input_names=in_names,
        output_names=out_names,
        input_shapes=in_shapes,
        output_shapes=out_shapes,
        dtypes=dtypes,
    )


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/JAX arrays, scalars, Paths, and dataclasses to strict JSON types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in runtime_config.json: {obj!r}")
        return float(obj)
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item())
    if isinstance(obj, (np.ndarray, jax.Array)):
        return _to_jsonable(np.asarray(obj).tolist())
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    raise TypeError(f"Unsupported type for runtime_config.json serialization: {type(obj).__name__}")


def _extract_beat_metre_refiner_defaults(bm_extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return authoritative BeatMetre refiner defaults from `BeatMetreRefinerConfig` + optional overrides."""
    override = bm_extra.get("refiner_config") if isinstance(bm_extra, Mapping) else None
    return _coerce_typed_dataclass_overlay(
        BeatMetreRefinerConfig,
        asdict(BeatMetreRefinerConfig()),
        override,
        section_name="beat_metre_refiner",
    )


def _validate_shape_dict(
    shapes_obj: Any,
    expected_names: Sequence[str],
    label: str,
) -> Dict[str, Tuple[int, ...]]:
    if not isinstance(shapes_obj, Mapping):
        raise ValueError(f"{label} must be a mapping keyed by tensor name")
    if set(shapes_obj.keys()) != set(expected_names):
        raise ValueError(
            f"{label} keys mismatch: got {sorted(shapes_obj.keys())}, expected {sorted(expected_names)}"
        )
    out: Dict[str, Tuple[int, ...]] = {}
    for name in expected_names:
        raw_sh = shapes_obj[name]
        if not isinstance(raw_sh, (list, tuple)) or len(raw_sh) == 0:
            raise ValueError(f"{label}[{name!r}] must be a non-empty list of positive ints, got {raw_sh!r}")
        out[name] = tuple(_require_pos_int(d, f"{label}[{name!r}] dim") for d in raw_sh)
    return out


def validate_runtime_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Strictly validate schema v2 `runtime_config.json` payload and return normalized dict."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"runtime_config must be a mapping, got {type(cfg).__name__}")
    sv = cfg.get("schema_version")
    if isinstance(sv, bool) or sv != RUNTIME_CONFIG_SCHEMA_VERSION:
        raise ValueError(f"Unsupported runtime_config schema_version={sv!r}; expected {RUNTIME_CONFIG_SCHEMA_VERSION}")
    abi = cfg.get("engine_abi")
    if isinstance(abi, bool) or abi != RUNTIME_CONFIG_ENGINE_ABI:
        raise ValueError(f"Unsupported runtime_config engine_abi={abi!r}; expected {RUNTIME_CONFIG_ENGINE_ABI}")
    off_val = _coerce_finite_float(cfg.get("offset_semantics"), "offset_semantics")
    if off_val < 0.0:
        raise ValueError(f"offset_semantics must be >= 0.0, got {off_val}")

    fs = cfg.get("feature_schema")
    expected_fs_keys = {
        "model1_input_dim",
        "beat_metre_feature_dim",
        "model2_pass1_dim",
        "model2_pass2_extra_dim",
    }
    if not isinstance(fs, Mapping) or set(fs.keys()) != expected_fs_keys:
        raise ValueError(
            f"feature_schema must contain exact keys {sorted(expected_fs_keys)}, got "
            f"{sorted(fs.keys()) if isinstance(fs, Mapping) else type(fs).__name__}"
        )
    fs_vals = {k: _require_pos_int(fs[k], f"feature_schema.{k}") for k in expected_fs_keys}

    for sec in ("model1", "reconciler", "beat_metre_refiner", "rerank", "ottava"):
        if not isinstance(cfg.get(sec), Mapping):
            raise ValueError(f"runtime_config missing required mapping section {sec!r}")

    m1_sec = cfg["model1"]
    ev_cal = m1_sec.get("event_calib")
    if not isinstance(ev_cal, Mapping):
        raise ValueError("model1.event_calib must be a mapping")
    ev_temp = _coerce_finite_float(ev_cal.get("event_temp"), "model1.event_calib.event_temp")
    if ev_temp <= 0.0:
        raise ValueError(f"model1.event_calib.event_temp must be > 0, got {ev_temp}")
    ev_bias = ev_cal.get("event_bias")
    if not isinstance(ev_bias, (list, tuple)) or len(ev_bias) != NUM_EVENT_CLASSES:
        raise ValueError(f"model1.event_calib.event_bias must be length {NUM_EVENT_CLASSES}, got {ev_bias!r}")
    for i, b_val in enumerate(ev_bias):
        _coerce_finite_float(b_val, f"model1.event_calib.event_bias[{i}]")
    if not isinstance(m1_sec.get("prior_logit_offsets"), Mapping):
        raise ValueError("model1.prior_logit_offsets must be a mapping")
    _to_jsonable(m1_sec["prior_logit_offsets"])

    for sec_name, dc_cls in (
        ("reconciler", ReconcilerConfig),
        ("beat_metre_refiner", BeatMetreRefinerConfig),
        ("rerank", RerankConfig),
    ):
        sec_map = cfg[sec_name]
        req_dc_keys = set(dc_cls.__dataclass_fields__.keys())
        if not req_dc_keys.issubset(sec_map.keys()):
            raise ValueError(f"{sec_name} missing required fields: {sorted(req_dc_keys - set(sec_map.keys()))}")
        _coerce_typed_dataclass_overlay(dc_cls, asdict(dc_cls()), sec_map, section_name=sec_name)

    ottava_keys = {
        "neural_weight",
        "neural_weight_8va",
        "neural_weight_8vb",
        "cost_8va",
        "cost_8vb",
        "bias_8va",
        "bias_8vb",
    }
    ott_map = cfg["ottava"]
    if set(ott_map.keys()) != ottava_keys:
        raise ValueError(f"ottava keys mismatch: got {sorted(ott_map.keys())}, expected {sorted(ottava_keys)}")
    for ok in ottava_keys:
        _coerce_finite_float(ott_map[ok], f"ottava.{ok}")

    models = cfg.get("models")
    if not isinstance(models, Mapping):
        raise ValueError("runtime_config.models must be a mapping")
    required_models = [k for k, v in MODEL_IO_CONTRACTS.items() if v.get("required")]
    missing_models = [k for k in required_models if k not in models]
    if missing_models:
        raise ValueError(f"runtime_config.models missing required models: {missing_models}")
    unknown_models = [k for k in models if k not in MODEL_IO_CONTRACTS]
    if unknown_models:
        raise ValueError(f"runtime_config.models contains unknown model keys: {unknown_models}")

    parsed_shapes: Dict[str, Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]] = {}
    for m_key, meta in models.items():
        if not isinstance(meta, Mapping):
            raise ValueError(f"models.{m_key} must be a mapping")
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
            raise ValueError(f"models.{m_key} missing required contract fields: {missing_fields}")

        f_name = meta["file"]
        if (
            not isinstance(f_name, str)
            or not f_name
            or Path(f_name).name != f_name
            or f_name in (".", "..")
            or not f_name.endswith(".mlir")
        ):
            raise ValueError(f"models.{m_key}.file must be a safe relative *.mlir filename, got {f_name!r}")
        prec = meta["compute_precision"]
        if not isinstance(prec, str) or prec.strip().lower() not in _SUPPORTED_COMPUTE_PRECISIONS:
            raise ValueError(f"models.{m_key}.compute_precision invalid: {prec!r}")

        in_names = meta["input_names"]
        out_names = meta["output_names"]
        for lbl, seq in (("input_names", in_names), ("output_names", out_names)):
            if (
                not isinstance(seq, (list, tuple))
                or not seq
                or not all(isinstance(s, str) and bool(s) for s in seq)
                or len(set(seq)) != len(seq)
            ):
                raise ValueError(f"models.{m_key}.{lbl} must be a non-empty list of unique strings, got {seq!r}")

        contract_spec = MODEL_IO_CONTRACTS[m_key]
        if "variants" in contract_spec:
            allowed_in = {
                tuple(v.get("input_names", contract_spec.get("input_names", ())))
                for v in contract_spec["variants"].values()
            }
            allowed_out = {
                tuple(v.get("output_names", contract_spec.get("output_names", ())))
                for v in contract_spec["variants"].values()
            }
        else:
            allowed_in = {tuple(contract_spec["input_names"])}
            allowed_out = {tuple(contract_spec["output_names"])}
        if tuple(in_names) not in allowed_in:
            raise ValueError(
                f"models.{m_key}.input_names={list(in_names)} does not match any canonical variant {sorted(allowed_in)}"
            )
        if tuple(out_names) not in allowed_out:
            raise ValueError(
                f"models.{m_key}.output_names={list(out_names)} does not match any canonical variant {sorted(allowed_out)}"
            )

        in_sh = _validate_shape_dict(meta["input_shapes"], in_names, f"models.{m_key}.input_shapes")
        out_sh = _validate_shape_dict(meta["output_shapes"], out_names, f"models.{m_key}.output_shapes")
        parsed_shapes[m_key] = (in_sh, out_sh)

        dtypes_map = meta["dtypes"]
        expected_tensors = set(in_names) | set(out_names)
        if not isinstance(dtypes_map, Mapping) or set(dtypes_map.keys()) != expected_tensors:
            raise ValueError(
                f"models.{m_key}.dtypes must cover exact inputs+outputs {sorted(expected_tensors)}, got "
                f"{sorted(dtypes_map.keys()) if isinstance(dtypes_map, Mapping) else type(dtypes_map).__name__}"
            )
        for t_name, t_dt in dtypes_map.items():
            if not isinstance(t_dt, str) or t_dt not in _SUPPORTED_CONTRACT_DTYPES:
                raise ValueError(f"models.{m_key}.dtypes[{t_name!r}] unsupported dtype: {t_dt!r}")

    # Cross-check feature_schema against model tensor shapes
    m1_in_sh = parsed_shapes["model1_beat_tracker"][0]
    if m1_in_sh["x"][-1] != fs_vals["model1_input_dim"]:
        raise ValueError(
            f"feature_schema.model1_input_dim={fs_vals['model1_input_dim']} != "
            f"models.model1_beat_tracker.input_shapes['x'][-1]={m1_in_sh['x'][-1]}"
        )
    p1_in_sh, p1_out_sh = parsed_shapes["model2_pass1"]
    if p1_in_sh["x"][-1] != fs_vals["model2_pass1_dim"]:
        raise ValueError(
            f"feature_schema.model2_pass1_dim={fs_vals['model2_pass1_dim']} != "
            f"models.model2_pass1.input_shapes['x'][-1]={p1_in_sh['x'][-1]}"
        )
    if "beat_metre_transformer" in parsed_shapes:
        bm_in_sh = parsed_shapes["beat_metre_transformer"][0]
        if bm_in_sh["x_beats"][-1] != fs_vals["beat_metre_feature_dim"]:
            raise ValueError(
                f"feature_schema.beat_metre_feature_dim={fs_vals['beat_metre_feature_dim']} != "
                f"models.beat_metre_transformer.input_shapes['x_beats'][-1]={bm_in_sh['x_beats'][-1]}"
            )
    p2_in_sh = parsed_shapes["model2_pass2"][0]
    p2_base_dim = p1_out_sh["hidden"][-1] if "hidden" in p1_out_sh else fs_vals["model2_pass1_dim"]
    if p2_in_sh["x"][-1] != p2_base_dim + fs_vals["model2_pass2_extra_dim"]:
        raise ValueError(
            f"models.model2_pass2.input_shapes['x'][-1]={p2_in_sh['x'][-1]} != "
            f"base_dim({p2_base_dim}) + feature_schema.model2_pass2_extra_dim({fs_vals['model2_pass2_extra_dim']})"
        )
    return dict(cfg)


def build_ios_runtime_config(
    m1: SymbolicBeatTrackerNNX,
    m1_extra: Optional[Mapping[str, Any]],
    m2: TwoPassNoteRefinerNNX,
    *,
    m2_extra: Optional[Mapping[str, Any]] = None,
    bm: Optional[BeatMetreTransformerNNX] = None,
    bm_extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build validated schema-v2 iOS/Core ML runtime configuration (models, calibration, reconciler, refiner, rerank, ottava)."""
    extra = m1_extra if isinstance(m1_extra, Mapping) else {}
    m2_ext = m2_extra if isinstance(m2_extra, Mapping) else {}
    bm_ext = bm_extra if isinstance(bm_extra, Mapping) else {}
    cal = extra.get("calibration") if isinstance(extra.get("calibration"), Mapping) else {}

    # 1. Event calibration (temperature + 3-class logit bias)
    raw_event_calib = extra.get("event_calib")
    if not isinstance(raw_event_calib, Mapping):
        raw_event_calib = cal.get("event_calib") if isinstance(cal.get("event_calib"), Mapping) else None
    event_calib: Dict[str, Any] = _to_jsonable(raw_event_calib) if isinstance(raw_event_calib, Mapping) else {}
    if "event_temp" not in event_calib:
        raw_temp = cal.get("event_temp", extra.get("event_temp", 1.0))
        event_calib["event_temp"] = _coerce_finite_float(raw_temp if raw_temp is not None else 1.0, "event_temp")
    else:
        event_calib["event_temp"] = _coerce_finite_float(event_calib["event_temp"], "event_temp")
    if "event_bias" not in event_calib:
        raw_bias = cal.get("event_bias", extra.get("event_bias", [0.0, 0.0, 0.0]))
        event_calib["event_bias"] = _to_jsonable(raw_bias) if raw_bias is not None else [0.0, 0.0, 0.0]

    # 2. Prior logit offsets (if present in checkpoint extra or calibration, else empty dict)
    raw_prior = extra.get("prior_logit_offsets")
    if raw_prior is None:
        raw_prior = cal.get("prior_logit_offsets")
    prior_logit_offsets = _to_jsonable(raw_prior) if raw_prior is not None else {}

    # 3. ReconcilerConfig defaults overlaid with calibrated checkpoint config
    raw_rec = cal.get("reconciler_config")
    if not isinstance(raw_rec, Mapping):
        raw_rec = extra.get("reconciler_config") if isinstance(extra.get("reconciler_config"), Mapping) else None
    rec_cfg = _coerce_typed_dataclass_overlay(
        ReconcilerConfig,
        asdict(ReconcilerConfig()),
        raw_rec,
        section_name="reconciler",
    )

    # 4. BeatMetre refiner defaults (structured dataclass + optional checkpoint override)
    bm_refiner_cfg = _extract_beat_metre_refiner_defaults(bm_ext)

    # 5. Rerank config defaults overlaid with optional checkpoint override
    raw_rerank = m2_ext.get("rerank_config")
    if not isinstance(raw_rerank, Mapping):
        raw_rerank = extra.get("rerank_config") if isinstance(extra.get("rerank_config"), Mapping) else None
    rerank_cfg = _coerce_typed_dataclass_overlay(
        RerankConfig,
        asdict(RerankConfig()),
        raw_rerank,
        section_name="rerank",
    )

    # 6. Ottava defaults overlaid with optional Model 2 checkpoint override
    ottava_defaults: Dict[str, float] = {
        "neural_weight": float(DEFAULT_OTTAVA_NEURAL_WEIGHT),
        "neural_weight_8va": float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA),
        "neural_weight_8vb": float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB),
        "cost_8va": float(DEFAULT_OTTAVA_COST_8VA),
        "cost_8vb": float(DEFAULT_OTTAVA_COST_8VB),
        "bias_8va": float(DEFAULT_OTTAVA_BIAS_8VA),
        "bias_8vb": float(DEFAULT_OTTAVA_BIAS_8VB),
    }
    raw_ottava = m2_ext.get("ottava") if isinstance(m2_ext.get("ottava"), Mapping) else m2_ext.get("ottava_config")
    if isinstance(raw_ottava, Mapping):
        for k, v in raw_ottava.items():
            if k in ottava_defaults:
                ottava_defaults[k] = _coerce_finite_float(v, f"ottava.{k}")

    # 7. Offset semantics
    raw_off_sem = m2_ext.get("offset_semantics", extra.get("offset_semantics", 0.0))
    offset_semantics = _coerce_finite_float(0.0 if raw_off_sem is None else raw_off_sem, "offset_semantics")

    # 8. Cross-check TwoPassNoteRefinerNNX internal consistency and resolve canonical I/O contracts
    shared_enc = bool(getattr(m2.config, "shared_encoder", False))
    if bool(m2.pass1.config.return_hidden) != shared_enc:
        raise ValueError(
            f"Model 2 contract mismatch: shared_encoder={shared_enc} != pass1.config.return_hidden={m2.pass1.config.return_hidden}"
        )
    expected_p2_in = (
        int(m2.config.d_model) if shared_enc else int(m2.pass1.config.input_dim)
    ) + int(m2.pass2.config.pass2_extra_dim)
    if int(m2.pass2.config.input_dim) != expected_p2_in:
        raise ValueError(
            f"Model 2 Pass-2 contract mismatch: pass2.config.input_dim={m2.pass2.config.input_dim} != expected {expected_p2_in}"
        )

    m1_contract = resolve_model_io_contract(m1, batch_size=1, dtype=jnp.float32)
    p1_contract = resolve_model_io_contract(m2.pass1, batch_size=1, dtype=jnp.float32)
    p2_contract = resolve_model_io_contract(m2.pass2, batch_size=1, dtype=jnp.float32)

    g_tok = int(getattr(m1.config, "global_tokens", 0))
    m1_entry = m1_contract.to_runtime_dict()
    m1_entry.update(
        {
            "x_shape": list(m1_contract.input_shapes["x"]),
            "mask_shape": list(m1_contract.input_shapes["valid_mask"]),
            "x_global_shape": list(m1_contract.input_shapes["x_global"]) if g_tok > 0 else None,
            "global_mask_shape": list(m1_contract.input_shapes["global_mask"]) if g_tok > 0 else None,
            "frame_rate_hz": float(FRAME_RATE_HZ),
            "frame_hop_sec": float(FRAME_HOP_SEC),
            "stride": int(M1_STRIDE),
            "checkpoint_step": _to_jsonable(extra.get("step")),
        }
    )

    p1_entry = p1_contract.to_runtime_dict()
    p1_entry.update(
        {
            "x_shape": list(p1_contract.input_shapes["x"]),
            "mask_shape": list(p1_contract.input_shapes["valid_mask"]),
            "returns_hidden": bool(m2.pass1.config.return_hidden),
            "hidden_shape": list(p1_contract.output_shapes["hidden"]) if bool(m2.pass1.config.return_hidden) else None,
        }
    )

    p2_entry = p2_contract.to_runtime_dict()
    p2_entry.update(
        {
            "x_shape": list(p2_contract.input_shapes["x"]),
            "mask_shape": list(p2_contract.input_shapes["valid_mask"]),
            "shared_encoder": shared_enc,
            "full_window_voice_pointer": bool(m2.pass2.config.full_window_voice_pointer),
            "enable_ottava_head": bool(m2.pass2.config.enable_ottava_head),
            "pass2_extra_dim": int(m2.pass2.config.pass2_extra_dim),
            "use_voice_rel_bias": bool(m2.pass2.config.use_voice_rel_bias),
            "ottava_logits_dim": int(NUM_OTTAVA_CLASSES) if bool(m2.pass2.config.enable_ottava_head) else 0,
            "voice_logits_dim": int(p2_contract.output_shapes["voice_logits"][-1]),
            "checkpoint_step": _to_jsonable(m2_ext.get("step")),
        }
    )

    models_meta: Dict[str, Any] = {
        "model1_beat_tracker": m1_entry,
        "model2_pass1": p1_entry,
        "model2_pass2": p2_entry,
    }
    if bm is not None:
        bm_contract = resolve_model_io_contract(bm, batch_size=1, dtype=jnp.float32)
        bm_entry = bm_contract.to_runtime_dict()
        bm_entry.update(
            {
                "x_shape": list(bm_contract.input_shapes["x_beats"]),
                "mask_shape": list(bm_contract.input_shapes["valid_mask"]),
                "checkpoint_step": _to_jsonable(bm_ext.get("step")),
            }
        )
        models_meta["beat_metre_transformer"] = bm_entry

    feature_schema = {
        "model1_input_dim": int(m1.config.input_dim),
        "beat_metre_feature_dim": int(bm.config.feature_dim) if bm is not None else int(BM_FEATURE_DIM_V4),
        "model2_pass1_dim": int(m2.pass1.config.input_dim),
        "model2_pass2_extra_dim": int(m2.pass2.config.pass2_extra_dim),
    }

    runtime_cfg = {
        "schema_version": RUNTIME_CONFIG_SCHEMA_VERSION,
        "engine_abi": RUNTIME_CONFIG_ENGINE_ABI,
        "model_version": RUNTIME_CONFIG_MODEL_VERSION,
        "offset_semantics": offset_semantics,
        "feature_schema": feature_schema,
        "model1": {
            "event_calib": event_calib,
            "prior_logit_offsets": prior_logit_offsets,
            "reconciler_config": rec_cfg,
        },
        "reconciler": rec_cfg,
        "beat_metre_refiner": bm_refiner_cfg,
        "rerank": rerank_cfg,
        "ottava": ottava_defaults,
        "models": models_meta,
    }
    return validate_runtime_config(runtime_cfg)


def _cast_floating_state(state, dtype):
    def _cast(leaf):
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(dtype)
        return leaf

    return jax.tree.map(_cast, state)


def export_nnx_to_stablehlo(
    model: nnx.Module,
    x_shape: Tuple[int, ...],
    mask_shape: Tuple[int, ...],
    *,
    x_global_shape: Tuple[int, ...] | None = None,
    global_mask_shape: Tuple[int, ...] | None = None,
    dtype=jnp.float32,
    platform: str = "cpu",
) -> Tuple[jax.export.Exported, str]:
    """Trace an eval-mode Flax NNX model to portable StableHLO MLIR with explicit ordered-tuple outputs."""
    if (x_global_shape is None) != (global_mask_shape is None):
        raise ValueError("x_global_shape and global_mask_shape must both be provided or both be None")
    if not isinstance(x_shape, (tuple, list)) or len(x_shape) != 3:
        raise ValueError(f"x_shape must be rank-3 (B, T, D), got {x_shape!r}")
    if not isinstance(mask_shape, (tuple, list)) or len(mask_shape) != 2:
        raise ValueError(f"mask_shape must be rank-2 (B, T), got {mask_shape!r}")

    batch_size = _require_pos_int(x_shape[0], "x_shape[0]")
    contract = resolve_model_io_contract(model, batch_size=batch_size, dtype=dtype)

    x_name, mask_name = contract.input_names[0], contract.input_names[1]
    x_shape_t = tuple(_require_pos_int(d, f"x_shape[{i}]") for i, d in enumerate(x_shape))
    mask_shape_t = tuple(_require_pos_int(d, f"mask_shape[{i}]") for i, d in enumerate(mask_shape))
    if x_shape_t != contract.input_shapes[x_name]:
        raise ValueError(
            f"{contract.model_key}: x_shape={x_shape_t} mismatches contract {contract.input_shapes[x_name]}"
        )
    if mask_shape_t != contract.input_shapes[mask_name]:
        raise ValueError(
            f"{contract.model_key}: mask_shape={mask_shape_t} mismatches contract {contract.input_shapes[mask_name]}"
        )

    has_global = len(contract.input_names) == 4
    if has_global:
        expected_xg = contract.input_shapes["x_global"]
        expected_gm = contract.input_shapes["global_mask"]
        if x_global_shape is None and global_mask_shape is None:
            x_global_shape_t = expected_xg
            global_mask_shape_t = expected_gm
        else:
            x_global_shape_t = tuple(_require_pos_int(d, f"x_global_shape[{i}]") for i, d in enumerate(x_global_shape))
            global_mask_shape_t = tuple(
                _require_pos_int(d, f"global_mask_shape[{i}]") for i, d in enumerate(global_mask_shape)
            )
            if x_global_shape_t != expected_xg or global_mask_shape_t != expected_gm:
                raise ValueError(
                    f"Incompatible global context shapes for two-scale model: got "
                    f"x_global_shape={x_global_shape_t}, global_mask_shape={global_mask_shape_t}, "
                    f"expected {expected_xg} and {expected_gm}"
                )
    elif x_global_shape is not None:
        raise ValueError("Global context shapes were provided for a local-only model (global_tokens == 0)")

    graphdef, state = nnx.split(model)
    cast_state = _cast_floating_state(state, dtype)
    out_order = contract.output_names

    def _pack_ordered_outputs(out_dict: Mapping[str, jax.Array]) -> Tuple[jax.Array, ...]:
        if not isinstance(out_dict, Mapping):
            raise TypeError(
                f"{contract.model_key} forward pass must return a Mapping, got {type(out_dict).__name__}"
            )
        missing = [name for name in out_order if name not in out_dict]
        unexpected = [name for name in out_dict if name not in out_order]
        if missing or unexpected:
            raise ValueError(
                f"{contract.model_key} output dict mismatch vs contract: "
                f"missing={missing}, unexpected={unexpected}, expected={list(out_order)}"
            )
        return tuple(out_dict[name] for name in out_order)

    x_spec = jax.ShapeDtypeStruct(x_shape_t, dtype)
    m_spec = jax.ShapeDtypeStruct(mask_shape_t, dtype)
    if has_global:
        @jax.jit
        def forward_fn_g(x: jax.Array, valid_mask: jax.Array, x_global: jax.Array, global_mask: jax.Array):
            m = nnx.merge(graphdef, cast_state)
            return _pack_ordered_outputs(m(x, valid_mask, x_global, global_mask, deterministic=True))

        xg_spec = jax.ShapeDtypeStruct(x_global_shape_t, dtype)
        gm_spec = jax.ShapeDtypeStruct(global_mask_shape_t, dtype)
        exported = jax.export.export(forward_fn_g, platforms=(platform,))(x_spec, m_spec, xg_spec, gm_spec)
    else:
        @jax.jit
        def forward_fn(x: jax.Array, valid_mask: jax.Array):
            m = nnx.merge(graphdef, cast_state)
            return _pack_ordered_outputs(m(x, valid_mask, deterministic=True))

        exported = jax.export.export(forward_fn, platforms=(platform,))(x_spec, m_spec)

    # Validate lowered StableHLO signature matches the canonical contract strictly
    expected_out_tree = jax.tree_util.tree_structure(tuple(range(len(out_order))))
    if exported.out_tree != expected_out_tree:
        raise RuntimeError(
            f"{contract.model_key} StableHLO export out_tree={exported.out_tree} != expected flat tuple of {len(out_order)}"
        )
    if len(exported.in_avals) != len(contract.input_names):
        raise RuntimeError(
            f"{contract.model_key} StableHLO input arity {len(exported.in_avals)} != {len(contract.input_names)}"
        )
    for name, aval in zip(contract.input_names, exported.in_avals):
        actual_sh = tuple(int(d) for d in aval.shape)
        actual_dt = _dtype_to_contract_str(aval.dtype)
        if actual_sh != contract.input_shapes[name]:
            raise RuntimeError(
                f"{contract.model_key} input {name!r} shape {actual_sh} != contract {contract.input_shapes[name]}"
            )
        if actual_dt != contract.dtypes[name]:
            raise ValueError(
                f"{contract.model_key} input {name!r} dtype {actual_dt!r} != contract {contract.dtypes[name]!r}"
            )
    if len(exported.out_avals) != len(out_order):
        raise RuntimeError(
            f"{contract.model_key} StableHLO output arity {len(exported.out_avals)} != {len(out_order)}"
        )
    for name, aval in zip(out_order, exported.out_avals):
        actual_sh = tuple(int(d) for d in aval.shape)
        actual_dt = _dtype_to_contract_str(aval.dtype)
        if actual_sh != contract.output_shapes[name]:
            raise RuntimeError(
                f"{contract.model_key} output {name!r} shape {actual_sh} != contract {contract.output_shapes[name]}"
            )
        if actual_dt != contract.dtypes[name]:
            raise ValueError(
                f"{contract.model_key} output {name!r} dtype {actual_dt!r} != contract {contract.dtypes[name]!r}"
            )

    mlir_text = exported.mlir_module()
    # Strip build-machine absolute directory prefixes from MLIR `#loc` debug entries
    mlir_text = re.sub(r'loc\("(/[^"]+/)([^"/]+)"', r'loc("\2"', mlir_text)
    return exported, mlir_text


def audit_stablehlo_mlir(mlir_text: str) -> Dict[str, int]:
    """Audit StableHLO MLIR for ops that break or slow down Core ML / ANE conversion."""
    return {
        "while_ops": mlir_text.count("stablehlo.while"),
        "dynamic_gather_ops": mlir_text.count("stablehlo.gather"),
        "scatter_ops": mlir_text.count("stablehlo.scatter"),
        "custom_call_ops": mlir_text.count("stablehlo.custom_call"),
        "convolution_ops": mlir_text.count("stablehlo.convolution"),
        "dot_general_ops": mlir_text.count("stablehlo.dot_general"),
        "mlir_bytes": len(mlir_text.encode("utf-8")),
    }


def check_fp16_parity(
    model: nnx.Module,
    x_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    x_global_np: np.ndarray | None = None,
    global_mask_np: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compare FP32 vs FP16 outputs on identical inputs (returns max abs error per head)."""
    if (x_global_np is None) != (global_mask_np is None):
        raise ValueError("x_global_np and global_mask_np must both be provided or both be None")

    cfg = getattr(model, "config", None)
    model_g_tokens = int(getattr(cfg, "global_tokens", 0))
    model_g_dim = int(getattr(cfg, "global_dim", 0))
    if model_g_tokens > 0:
        if x_global_np is None or global_mask_np is None:
            raise ValueError(
                f"Two-scale model (global_tokens={model_g_tokens}) requires both x_global_np and global_mask_np"
            )
        expected_xg = (int(x_np.shape[0]), model_g_tokens, model_g_dim)
        expected_gm = (int(x_np.shape[0]), model_g_tokens)
        if tuple(x_global_np.shape) != expected_xg or tuple(global_mask_np.shape) != expected_gm:
            raise ValueError(
                f"Incompatible global arrays for two-scale parity check: got "
                f"{tuple(x_global_np.shape)} and {tuple(global_mask_np.shape)}, expected {expected_xg} and {expected_gm}"
            )
    elif x_global_np is not None:
        raise ValueError("Global context arrays were provided for a local-only model (global_tokens == 0)")

    graphdef, state = nnx.split(model)
    state_fp32 = _cast_floating_state(state, jnp.float32)
    state_fp16 = _cast_floating_state(state, jnp.float16)

    if x_global_np is not None and global_mask_np is not None:
        out_fp32 = nnx.merge(graphdef, state_fp32)(
            jnp.asarray(x_np, dtype=jnp.float32),
            jnp.asarray(mask_np, dtype=jnp.float32),
            jnp.asarray(x_global_np, dtype=jnp.float32),
            jnp.asarray(global_mask_np, dtype=jnp.float32),
            deterministic=True,
        )
        out_fp16 = nnx.merge(graphdef, state_fp16)(
            jnp.asarray(x_np, dtype=jnp.float16),
            jnp.asarray(mask_np, dtype=jnp.float16),
            jnp.asarray(x_global_np, dtype=jnp.float16),
            jnp.asarray(global_mask_np, dtype=jnp.float16),
            deterministic=True,
        )
    else:
        out_fp32 = nnx.merge(graphdef, state_fp32)(
            jnp.asarray(x_np, dtype=jnp.float32), jnp.asarray(mask_np, dtype=jnp.float32), deterministic=True
        )
        out_fp16 = nnx.merge(graphdef, state_fp16)(
            jnp.asarray(x_np, dtype=jnp.float16), jnp.asarray(mask_np, dtype=jnp.float16), deterministic=True
        )
    errs: Dict[str, float] = {}
    for k in out_fp32:
        a = np.asarray(out_fp32[k], dtype=np.float32)
        b = np.asarray(out_fp16[k], dtype=np.float32)
        assert np.all(np.isfinite(b)), f"Non-finite FP16 output in head {k}!"
        errs[k] = float(np.max(np.abs(a - b)))
    return errs


def _make_sample_pass2_inputs(
    m2: TwoPassNoteRefinerNNX,
    rng: np.random.Generator,
    *,
    batch_size: int = 1,
) -> np.ndarray:
    """Build valid representative inputs matching v2, v3, or v4 Pass-2 kinematics for FP16 parity checks."""
    p2_win = int(m2.pass2.config.window_notes)
    p2_in_dim = int(m2.pass2.config.input_dim)
    x2_p2 = rng.uniform(-1.0, 1.0, size=(batch_size, p2_win, p2_in_dim)).astype(np.float32)
    extra_dim = int(getattr(m2.pass2.config, "pass2_extra_dim", 20))
    if p2_in_dim >= extra_dim:
        ex_off = p2_in_dim - extra_dim
        x2_p2[:, :, ex_off] = rng.integers(0, 2, size=(batch_size, p2_win)).astype(np.float32)
        if extra_dim >= 33:
            pitches = rng.integers(24, 105, size=(batch_size, p2_win)).astype(np.float32)
            on_steps = np.cumsum(
                rng.choice([0.0, 0.25, 0.5, 1.0], size=(batch_size, p2_win), p=[0.25, 0.35, 0.25, 0.15]),
                axis=1,
            ).astype(np.float32)
            x2_p2[:, :, ex_off + 30] = (pitches - 60.0) / 32.0
            x2_p2[:, :, ex_off + 31] = np.clip(on_steps / 128.0, 0.0, 8.0)
            x2_p2[:, :, ex_off + 32] = np.mod(on_steps, 2.0) - 1.0
        if extra_dim >= 38:
            x2_p2[:, :, ex_off + 33] = rng.uniform(-0.8, 0.8, size=(batch_size, p2_win)).astype(np.float32)
            x2_p2[:, :, ex_off + 34] = rng.uniform(0.0, 0.5, size=(batch_size, p2_win)).astype(np.float32)
            x2_p2[:, :, ex_off + 35] = rng.uniform(0.0, 1.0, size=(batch_size, p2_win)).astype(np.float32)
            x2_p2[:, :, ex_off + 36] = rng.uniform(0.0, 1.0, size=(batch_size, p2_win)).astype(np.float32)
            x2_p2[:, :, ex_off + 37] = rng.integers(0, 2, size=(batch_size, p2_win)).astype(np.float32)
    return x2_p2


def run_phase20_smoke_check(
    save_mlir_dir: Path | None = None,
    *,
    full_window_voice_pointer: bool = True,
    enable_ottava_head: bool = True,
    use_voice_rel_bias: bool = True,
    pass2_input_dim: int = M2_PASS2_DIM_V4,
) -> dict:
    """Smoke-test all 4 NNX graphs: param counts, StableHLO export, op audit, FP16 parity, & 2-phase skip impulse."""
    rngs = nnx.Rngs(0)
    m1 = SymbolicBeatTrackerNNX(Model1Config(global_tokens=M1_GLOBAL_TOKENS, global_dim=M1_GLOBAL_DIM), rngs=rngs)
    bm = BeatMetreTransformerNNX(BeatMetreConfig(), rngs=rngs)
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            pass2_input_dim=pass2_input_dim,
            full_window_voice_pointer=full_window_voice_pointer,
            enable_ottava_head=enable_ottava_head,
            use_voice_rel_bias=use_voice_rel_bias,
        ),
        rngs=rngs,
    )
    p2_in_dim = int(m2.pass2.config.input_dim)

    _, mlir1 = export_nnx_to_stablehlo(
        m1,
        (1, M1_WINDOW_FRAMES, M1_INPUT_DIM),
        (1, M1_WINDOW_FRAMES),
        x_global_shape=(1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM),
        global_mask_shape=(1, M1_GLOBAL_TOKENS),
        dtype=jnp.float32,
        platform="cpu",
    )
    _, mlir_bm = export_nnx_to_stablehlo(bm, (1, BM_MAX_BEATS, BM_FEATURE_DIM), (1, BM_MAX_BEATS), dtype=jnp.float32, platform="cpu")
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, M2_WINDOW_NOTES, M2_PASS1_DIM), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, M2_WINDOW_NOTES, p2_in_dim), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")

    audit1 = audit_stablehlo_mlir(mlir1)
    audit_bm = audit_stablehlo_mlir(mlir_bm)
    audit2_p1 = audit_stablehlo_mlir(mlir2_p1)
    audit2_p2 = audit_stablehlo_mlir(mlir2_p2)

    rng = np.random.default_rng(42)
    x1 = rng.uniform(0.0, 1.0, size=(1, M1_WINDOW_FRAMES, M1_INPUT_DIM)).astype(np.float32)
    mask1 = np.zeros((1, M1_WINDOW_FRAMES), dtype=np.float32)
    mask1[:, :320] = 1.0
    xg1 = rng.uniform(0.0, 1.0, size=(1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM)).astype(np.float32)
    gm1 = np.zeros((1, M1_GLOBAL_TOKENS), dtype=np.float32)
    gm1[:, 48:144] = 1.0
    parity1 = check_fp16_parity(m1, x1, mask1, x_global_np=xg1, global_mask_np=gm1)

    xbm = rng.uniform(-1.0, 1.0, size=(1, BM_MAX_BEATS, BM_FEATURE_DIM)).astype(np.float32)
    mbm = np.zeros((1, BM_MAX_BEATS), dtype=np.float32)
    mbm[:, :180] = 1.0
    parity_bm = check_fp16_parity(bm, xbm, mbm)

    x2_p1 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32)
    x2_p2 = _make_sample_pass2_inputs(m2, rng)
    mask2 = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask2[:, :97] = 1.0
    parity2_p1 = check_fp16_parity(m2.pass1, x2_p1, mask2)
    parity2_p2 = check_fp16_parity(m2.pass2, x2_p2, mask2)

    # Verify both sub-token phases in Model 1's 2-phase 25->50 Hz upsample respond distinctly to 1-frame impulses
    phase_peaks = []
    for ph in range(2):
        imp = np.zeros((1, M1_WINDOW_FRAMES, M1_INPUT_DIM), dtype=np.float32)
        imp[0, 100 + ph, 40] = 1.0
        imp[0, :, 176] = 1.0
        m_all = np.ones((1, M1_WINDOW_FRAMES), dtype=np.float32)
        out = m1(jnp.asarray(imp), jnp.asarray(m_all), jnp.asarray(xg1), jnp.asarray(gm1), deterministic=True)
        ev = np.asarray(out["event_logits"][0, 96:108, 1])
        phase_peaks.append(int(96 + np.argmax(np.abs(ev - np.median(ev)))))

    if save_mlir_dir is not None:
        save_mlir_dir = Path(save_mlir_dir)
        save_mlir_dir.mkdir(parents=True, exist_ok=True)
        (save_mlir_dir / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
        (save_mlir_dir / "beat_metre_transformer.mlir").write_text(mlir_bm, encoding="utf-8")
        (save_mlir_dir / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
        (save_mlir_dir / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")
        runtime_cfg = build_ios_runtime_config(m1, None, m2, bm=bm)
        (save_mlir_dir / "runtime_config.json").write_text(
            json.dumps(runtime_cfg, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return {
        "model1_params": count_parameters(m1),
        "model1_audit": audit1,
        "model1_fp16_max_abs_err": parity1,
        "model1_2phase_impulse_peaks": phase_peaks,
        "beat_metre_params": count_parameters(bm),
        "beat_metre_audit": audit_bm,
        "beat_metre_fp16_max_abs_err": parity_bm,
        "model2_pass1_params": count_parameters(m2.pass1),
        "model2_pass1_audit": audit2_p1,
        "model2_pass1_fp16_max_abs_err": parity2_p1,
        "model2_pass2_params": count_parameters(m2.pass2),
        "model2_pass2_audit": audit2_p2,
        "model2_pass2_fp16_max_abs_err": parity2_p2,
    }


def export_trained_checkpoints(
    model1_ckpt: Path,
    model2_ckpt: Path,
    save_mlir_dir: Path,
    *,
    beat_metre_ckpt: Optional[Path] = None,
) -> dict:
    """Export trained checkpoints to StableHLO CPU MLIR, write `runtime_config.json`, & verify FP16 parity."""
    from .beat_metre_nnx import load_beat_metre_checkpoint
    from .train_model1 import load_model1_checkpoint
    from .train_model2 import load_model2_checkpoint

    m1, m1_extra = load_model1_checkpoint(model1_ckpt)
    m2, m2_extra = load_model2_checkpoint(model2_ckpt)
    if beat_metre_ckpt is not None:
        bm, bm_extra = load_beat_metre_checkpoint(beat_metre_ckpt)
    else:
        bm, bm_extra = None, None

    win1 = int(m1.config.window_frames)
    d_in = int(m1.config.input_dim)
    g_tok = int(getattr(m1.config, "global_tokens", 0))
    g_dim = int(getattr(m1.config, "global_dim", M1_GLOBAL_DIM))
    if g_tok > 0:
        _, mlir1 = export_nnx_to_stablehlo(
            m1,
            (1, win1, d_in),
            (1, win1),
            x_global_shape=(1, g_tok, g_dim),
            global_mask_shape=(1, g_tok),
            dtype=jnp.float32,
            platform="cpu",
        )
    else:
        _, mlir1 = export_nnx_to_stablehlo(m1, (1, win1, d_in), (1, win1), dtype=jnp.float32, platform="cpu")
    p1_win = int(m2.pass1.config.window_notes)
    p2_win = int(m2.pass2.config.window_notes)
    p1_in_dim = int(m2.pass1.config.input_dim)
    p2_in_dim = int(m2.pass2.config.input_dim)
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, p1_win, p1_in_dim), (1, p1_win), dtype=jnp.float32, platform="cpu")
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, p2_win, p2_in_dim), (1, p2_win), dtype=jnp.float32, platform="cpu")

    rng = np.random.default_rng(42)
    x1 = rng.uniform(0.0, 1.0, size=(1, win1, d_in)).astype(np.float32)
    mask1 = np.zeros((1, win1), dtype=np.float32)
    mask1[:, : min(320, win1)] = 1.0
    if g_tok > 0:
        xg1 = rng.uniform(0.0, 1.0, size=(1, g_tok, g_dim)).astype(np.float32)
        gm1 = np.zeros((1, g_tok), dtype=np.float32)
        lo_g = g_tok // 4
        hi_g = max(lo_g + 1, min(g_tok, (3 * g_tok) // 4))
        gm1[:, lo_g:hi_g] = 1.0
        parity1 = check_fp16_parity(m1, x1, mask1, x_global_np=xg1, global_mask_np=gm1)
    else:
        parity1 = check_fp16_parity(m1, x1, mask1)

    x2_p1 = rng.uniform(-1.0, 1.0, size=(1, p1_win, p1_in_dim)).astype(np.float32)
    x2_p2 = _make_sample_pass2_inputs(m2, rng)
    mask2_p1 = np.zeros((1, p1_win), dtype=np.float32)
    mask2_p1[:, : min(97, p1_win)] = 1.0
    mask2_p2 = np.zeros((1, p2_win), dtype=np.float32)
    mask2_p2[:, : min(97, p2_win)] = 1.0
    parity2_p1 = check_fp16_parity(m2.pass1, x2_p1, mask2_p1)
    parity2_p2 = check_fp16_parity(m2.pass2, x2_p2, mask2_p2)

    mlir_bm: Optional[str] = None
    parity_bm: Optional[Dict[str, float]] = None
    if bm is not None:
        bm_max_b = int(bm.config.max_beats)
        bm_dim = int(bm.config.feature_dim)
        _, mlir_bm = export_nnx_to_stablehlo(
            bm, (1, bm_max_b, bm_dim), (1, bm_max_b), dtype=jnp.float32, platform="cpu"
        )
        xbm = rng.uniform(-1.0, 1.0, size=(1, bm_max_b, bm_dim)).astype(np.float32)
        mbm = np.zeros((1, bm_max_b), dtype=np.float32)
        mbm[:, : min(180, bm_max_b)] = 1.0
        parity_bm = check_fp16_parity(bm, xbm, mbm)

    runtime_cfg = build_ios_runtime_config(
        m1,
        m1_extra,
        m2,
        m2_extra=m2_extra,
        bm=bm,
        bm_extra=bm_extra,
    )

    save_mlir_dir = Path(save_mlir_dir)
    save_mlir_dir.mkdir(parents=True, exist_ok=True)
    (save_mlir_dir / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
    (save_mlir_dir / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
    (save_mlir_dir / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")
    stale_bm_mlir = save_mlir_dir / "beat_metre_transformer.mlir"
    if mlir_bm is not None:
        stale_bm_mlir.write_text(mlir_bm, encoding="utf-8")
    else:
        stale_bm_mlir.unlink(missing_ok=True)
    runtime_cfg_path = save_mlir_dir / "runtime_config.json"
    runtime_cfg_path.write_text(json.dumps(runtime_cfg, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    result = {
        "model1_ckpt": str(model1_ckpt),
        "model1_params": count_parameters(m1),
        "model1_audit": audit_stablehlo_mlir(mlir1),
        "model1_fp16_max_abs_err": parity1,
        "model2_ckpt": str(model2_ckpt),
        "model2_pass1_params": count_parameters(m2.pass1),
        "model2_pass1_audit": audit_stablehlo_mlir(mlir2_p1),
        "model2_pass1_fp16_max_abs_err": parity2_p1,
        "model2_pass2_params": count_parameters(m2.pass2),
        "model2_pass2_audit": audit_stablehlo_mlir(mlir2_p2),
        "model2_pass2_fp16_max_abs_err": parity2_p2,
        "runtime_config_path": str(runtime_cfg_path),
    }
    if bm is not None and mlir_bm is not None and parity_bm is not None:
        result["beat_metre_ckpt"] = str(beat_metre_ckpt)
        result["beat_metre_params"] = count_parameters(bm)
        result["beat_metre_audit"] = audit_stablehlo_mlir(mlir_bm)
        result["beat_metre_fp16_max_abs_err"] = parity_bm
    return result


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description="Export v0.1.0 Flax NNX models to StableHLO MLIR and verify FP16 parity.")
    p.add_argument("--model1-ckpt", type=Path, default=None)
    p.add_argument("--model2-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/mlir_export"))
    args = p.parse_args()

    if args.model1_ckpt and args.model2_ckpt:
        res = export_trained_checkpoints(
            args.model1_ckpt, args.model2_ckpt, args.output_dir, beat_metre_ckpt=args.beat_metre_ckpt
        )
    elif args.model1_ckpt or args.model2_ckpt:
        raise ValueError("Pass both --model1-ckpt and --model2-ckpt, or neither for the smoke check.")
    else:
        res = run_phase20_smoke_check(args.output_dir)
    print(json.dumps(res, indent=2))

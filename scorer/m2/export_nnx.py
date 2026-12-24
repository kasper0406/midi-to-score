"""Portable StableHLO export, op audit, and FP32/FP16 parity verifier for v0.1.0 Flax NNX models."""

from __future__ import annotations

import hashlib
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

from .. import _native
from ..ottava import (
    DEFAULT_OTTAVA_BIAS_8VA,
    DEFAULT_OTTAVA_BIAS_8VB,
    DEFAULT_OTTAVA_COST_8VA,
    DEFAULT_OTTAVA_COST_8VB,
    DEFAULT_OTTAVA_NEURAL_WEIGHT,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB,
)
from .beat_metre_nnx import (
    BeatMetreConfig,
    BeatMetreEnsembleNNX,
    BeatMetreTransformerNNX,
    BeatMetreTransformerV8NNX,
)
from .model1_long_nnx import LongHorizonM1V14v2
from .model1_nnx import Model1Config, SymbolicBeatTrackerNNX, count_parameters
from .model1_v13_nnx import DualDomainBeatTrackerNNXV13
from .model2_nnx import (
    NUM_SCALE_CLASSES,
    Model2Config,
    NoteRefinerPass1NNX,
    NoteRefinerPass2NNX,
    TwoPassNoteRefinerNNX,
)
from .vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_RICH_138,
    BM_FEATURE_DIM_V4,
    BM_FEATURE_DIM_V7,
    BM_MAX_BEATS,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_EVENT_DIM,
    M1_EVENT_TOKENS_V13,
    M1_GLOBAL_DIM,
    M1_GLOBAL_DIM_V13,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_INPUT_DIM_V13,
    M1_LONG_BUCKETS,
    M1_STRIDE,
    M1_WINDOW_FRAMES,
    M2_PASS1_DIM,
    M2_PASS2_DIM_V4,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_PASS2_EXTRA_DIM_V5,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_EVENT_CLASSES,
    NUM_IBI_BINS,
    NUM_IBI_BINS_55,
    NUM_ONSET_CLASSES,
    NUM_OTTAVA_CLASSES,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)


def _rust_default_runtime_config() -> Dict[str, Any]:
    """Load the authoritative schema-v2 RuntimeConfig defaults directly from Rust."""
    return json.loads(_native.default_runtime_config_json())


def _rust_default_runtime_config_v1() -> Dict[str, Any]:
    """Load the authoritative `v1.0.0` (`FINAL_W7`) RuntimeConfig defaults from Rust."""
    return json.loads(_native.default_runtime_config_v1_json())


def _rust_default_runtime_config_v1_1() -> Dict[str, Any]:
    """Load the authoritative `v1.1.0` (standalone `Model1Long` + `bs2_cap8000`) RuntimeConfig defaults from Rust."""
    return json.loads(_native.default_runtime_config_v1_1_json())


def _rust_default_runtime_config_v1_2() -> Dict[str, Any]:
    """Load the authoritative `v1.2.0` (standalone `Model1Long` + `bs2_cap8000` + `dn_true` selector) RuntimeConfig defaults from Rust."""
    return json.loads(_native.default_runtime_config_v1_2_json())


def _rust_default_runtime_config_v2() -> Dict[str, Any]:
    """Load the authoritative `v2.0.0` (standalone `Model1Long` YaRN, 8-class bar-phase `BeatMetre`, `A_prim_dn|ph48`, 38-dim 3-output `Model2`) RuntimeConfig defaults from Rust."""
    return json.loads(_native.default_runtime_config_v2_json())


_M1_LONG_BUCKET_MAP: Dict[str, Tuple[int, int]] = {
    name: (wf, emax) for name, wf, emax in M1_LONG_BUCKETS
}


_RUST_RUNTIME_DEFAULTS: Dict[str, Any] = _rust_default_runtime_config()
RUNTIME_CONFIG_SCHEMA_VERSION: int = int(_RUST_RUNTIME_DEFAULTS["schema_version"])
RUNTIME_CONFIG_ENGINE_ABI: int = int(_RUST_RUNTIME_DEFAULTS["engine_abi"])
RUNTIME_CONFIG_MODEL_VERSION: str = str(_RUST_RUNTIME_DEFAULTS["model_bundle_id"])

_SUPPORTED_COMPUTE_PRECISIONS = frozenset(
    {"fp16", "float16", "fp16_default", "fp32", "float32", "fp32_explicit_required"}
)
_SUPPORTED_CONTRACT_DTYPES = frozenset({"float32", "float16", "bfloat16", "int32", "int64", "bool"})

MODEL_IO_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "model1_long_beat_tracker": {
        "file_template": "model1_long_{bucket}.mlir",
        "coreml_package": "MidiToScore_BeatTrackerLong.mlpackage",
        "compute_precision": "fp16",
        "required": False,
        "supported_input_dims": (M1_INPUT_DIM_V13,),
        "input_names": ("x", "valid_mask", "ev_feats", "ev_times", "ev_mask"),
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
    "model1_beat_tracker": {
        "file": "model1_beat_tracker.mlir",
        "coreml_package": "MidiToScore_BeatTracker.mlpackage",
        "compute_precision": "fp16",
        "required": True,
        "supported_input_dims": (M1_INPUT_DIM, M1_INPUT_DIM_V7, M1_INPUT_DIM_V13),
        "variants": {
            "local_only": {
                "input_names": ("x", "valid_mask"),
            },
            "global_context": {
                "input_names": ("x", "valid_mask", "x_global", "global_mask"),
            },
            "v13_dual_domain": {
                "input_names": ("x", "valid_mask", "x_global", "global_mask", "ev_feats", "ev_times", "ev_mask"),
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
        "supported_feature_dims": (BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, BM_FEATURE_DIM_RICH_138),
        "input_names": ("x_beats", "valid_mask"),
        "variants": {
            "base": {
                "output_names": (
                    "downbeat_logits",
                    "grouping_logits",
                    "octave_logits",
                    "written_ts_logits",
                ),
            },
            "phase": {
                "output_names": (
                    "downbeat_logits",
                    "grouping_logits",
                    "octave_logits",
                    "phase_logits",
                    "written_ts_logits",
                ),
            },
        },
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
        "supported_extra_dims": (M2_PASS2_EXTRA_DIM, M2_PASS2_EXTRA_DIM_V3, M2_PASS2_EXTRA_DIM_V4, M2_PASS2_EXTRA_DIM_V5),
        "input_names": ("x", "valid_mask"),
        "variants": {
            "base": {
                "output_names": ("duration_logits", "voice_logits"),
            },
            "ottava": {
                "output_names": (
                    "duration_logits",
                    "ottava_logits",
                    "voice_logits",
                ),
            },
        },
    },
}


_BM_REFINER_RUST_DEFAULTS: Dict[str, Any] = dict(_RUST_RUNTIME_DEFAULTS["beat_metre_refiner"])


@dataclass(frozen=True)
class BeatMetreRefinerConfig:
    """Authoritative BeatMetre post-DP refiner defaults sourced from Rust `RuntimeConfig`."""

    metre_change_cost: float = float(_BM_REFINER_RUST_DEFAULTS["metre_change_cost"])
    written_ts_change_cost: float = float(_BM_REFINER_RUST_DEFAULTS["written_ts_change_cost"])
    min_dwell_bars: int = int(_BM_REFINER_RUST_DEFAULTS["min_dwell_bars"])
    boundary_bonus: float = float(_BM_REFINER_RUST_DEFAULTS["boundary_bonus"])
    strong_boundary_thresh: float = float(_BM_REFINER_RUST_DEFAULTS["strong_boundary_thresh"])
    written_ts_min_dwell_bars: int = int(_BM_REFINER_RUST_DEFAULTS["written_ts_min_dwell_bars"])
    grouping_weight: float = float(_BM_REFINER_RUST_DEFAULTS["grouping_weight"])
    downbeat_weight: float = float(_BM_REFINER_RUST_DEFAULTS["downbeat_weight"])
    bm_wts_weight: float = float(_BM_REFINER_RUST_DEFAULTS["bm_wts_weight"])
    wts_rel_weight: float = float(_BM_REFINER_RUST_DEFAULTS["wts_rel_weight"])
    joint_wts_change_frac: float = float(_BM_REFINER_RUST_DEFAULTS["joint_wts_change_frac"])
    incomplete_bar_switch_cost: float = float(_BM_REFINER_RUST_DEFAULTS["incomplete_bar_switch_cost"])
    local_boundary_max_shift_bars: int = int(_BM_REFINER_RUST_DEFAULTS["local_boundary_max_shift_bars"])
    bar_phase_resync_cost: float = float(_BM_REFINER_RUST_DEFAULTS["bar_phase_resync_cost"])
    bar_phase_resync_min_dwell_bars: int = int(_BM_REFINER_RUST_DEFAULTS["bar_phase_resync_min_dwell_bars"])
    phase_prior_alpha: float = float(_BM_REFINER_RUST_DEFAULTS["phase_prior_alpha"])
    phase_log_prior: Optional[Tuple[float, ...]] = (
        tuple(float(v) for v in _BM_REFINER_RUST_DEFAULTS["phase_log_prior"])
        if _BM_REFINER_RUST_DEFAULTS["phase_log_prior"] is not None
        else None
    )
    phase_bpb_log_bonus: float = float(_BM_REFINER_RUST_DEFAULTS["phase_bpb_log_bonus"])
    renorm_active_groupings: bool = bool(_BM_REFINER_RUST_DEFAULTS["renorm_active_groupings"])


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


def _coerce_typed_section_overlay(
    defaults: Mapping[str, Any],
    override: Optional[Mapping[str, Any]],
    *,
    section_name: str,
) -> Dict[str, Any]:
    """Overlay validated fields onto authoritative Rust section defaults without type corruption."""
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
    return cfg


def resolve_model_io_contract(
    model: nnx.Module,
    *,
    batch_size: int = 1,
    dtype: Any = jnp.float32,
    bucket_name: Optional[str] = None,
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

    if isinstance(model, LongHorizonM1V14v2):
        spec = MODEL_IO_CONTRACTS["model1_long_beat_tracker"]
        cfg = model.config
        if bucket_name is None or bucket_name not in _M1_LONG_BUCKET_MAP:
            raise ValueError(
                f"LongHorizonM1V14v2 requires bucket_name in {sorted(_M1_LONG_BUCKET_MAP)}, got {bucket_name!r}"
            )
        win, e_tok = _M1_LONG_BUCKET_MAP[bucket_name]
        n_tok = win // M1_STRIDE
        d_in = _require_pos_int(cfg.input_dim, "model1_long.input_dim")
        e_dim = _require_pos_int(cfg.event_dim, "model1_long.event_dim")
        n_ibi = _require_pos_int(cfg.num_ibi_bins, "model1_long.num_ibi_bins")
        in_names = tuple(spec["input_names"])
        in_shapes: Dict[str, Tuple[int, ...]] = {
            "x": (b, win, d_in),
            "valid_mask": (b, win),
            "ev_feats": (b, e_tok, e_dim),
            "ev_times": (b, e_tok),
            "ev_mask": (b, e_tok),
        }
        out_names = tuple(spec["output_names"])
        out_shapes: Dict[str, Tuple[int, ...]] = {
            "event_logits": (b, win, NUM_EVENT_CLASSES),
            "grouping_logits": (b, n_tok, NUM_PULSE_GROUPINGS),
            "ibi_logits": (b, win, n_ibi),
            "phase_sc": (b, win, 2),
            "subbeat_logits": (b, win),
            "subframe": (b, win),
            "ts_change_logits": (b, n_tok),
            "written_ts_logits": (b, n_tok, NUM_WRITTEN_TS),
        }
        dtypes = {name: dt_str for name in (*in_names, *out_names)}
        return ModelIOContract(
            model_key=f"model1_long_beat_tracker:{bucket_name}",
            file=f"model1_long_{bucket_name}.mlir",
            coreml_package=str(spec["coreml_package"]),
            compute_precision=str(spec["compute_precision"]),
            input_names=in_names,
            output_names=out_names,
            input_shapes=in_shapes,
            output_shapes=out_shapes,
            dtypes=dtypes,
        )

    elif isinstance(model, DualDomainBeatTrackerNNXV13):
        spec = MODEL_IO_CONTRACTS["model1_beat_tracker"]
        cfg = model.config
        win = _require_pos_int(cfg.window_frames, "model1_v13.window_frames")
        n_tok = win // M1_STRIDE
        d_in = _require_pos_int(cfg.input_dim, "model1_v13.input_dim")
        g_tok = _require_pos_int(cfg.global_tokens, "model1_v13.global_tokens")
        g_dim = _require_pos_int(cfg.global_dim, "model1_v13.global_dim")
        e_tok = _require_pos_int(cfg.event_tokens, "model1_v13.event_tokens")
        e_dim = _require_pos_int(cfg.event_dim, "model1_v13.event_dim")
        n_ibi = _require_pos_int(cfg.num_ibi_bins, "model1_v13.num_ibi_bins")
        in_names = tuple(spec["variants"]["v13_dual_domain"]["input_names"])
        in_shapes = {
            "x": (b, win, d_in),
            "valid_mask": (b, win),
            "x_global": (b, g_tok, g_dim),
            "global_mask": (b, g_tok),
            "ev_feats": (b, e_tok, e_dim),
            "ev_times": (b, e_tok),
            "ev_mask": (b, e_tok),
        }
        out_names = tuple(spec["output_names"])
        out_shapes = {
            "event_logits": (b, win, NUM_EVENT_CLASSES),
            "grouping_logits": (b, n_tok, NUM_PULSE_GROUPINGS),
            "ibi_logits": (b, win, n_ibi),
            "phase_sc": (b, win, 2),
            "subbeat_logits": (b, win),
            "subframe": (b, win),
            "ts_change_logits": (b, n_tok),
            "written_ts_logits": (b, n_tok, NUM_WRITTEN_TS),
        }
        model_key = "model1_beat_tracker"

    elif isinstance(model, SymbolicBeatTrackerNNX):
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

    elif isinstance(model, (BeatMetreTransformerNNX, BeatMetreTransformerV8NNX, BeatMetreEnsembleNNX)):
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
        n_ph = int(getattr(cfg, "num_phase_classes", 0) or 0)
        variant = "phase" if n_ph > 0 else "base"
        out_names = tuple(spec["variants"][variant]["output_names"])
        out_shapes = {
            "downbeat_logits": (b, max_b),
            "grouping_logits": (b, max_b, NUM_PULSE_GROUPINGS),
            "octave_logits": (b, max_b, 3),
            "written_ts_logits": (b, max_b, NUM_WRITTEN_TS),
        }
        if n_ph > 0:
            out_shapes["phase_logits"] = (b, max_b, n_ph)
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
            "duration_logits": (b, win, NUM_DURATION_CLASSES),
            "voice_logits": (b, win, voice_out_dim),
        }
        if bool(cfg.enable_ottava_head):
            out_shapes["ottava_logits"] = (b, win, NUM_OTTAVA_CLASSES)
        model_key = "model2_pass2"

    else:
        raise TypeError(
            f"Unsupported NNX model type {type(model).__name__}; expected one of "
            "LongHorizonM1V14v2, DualDomainBeatTrackerNNXV13, SymbolicBeatTrackerNNX, "
            "BeatMetreTransformerNNX, BeatMetreTransformerV8NNX, BeatMetreEnsembleNNX, "
            "NoteRefinerPass1NNX, NoteRefinerPass2NNX."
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
    """Return authoritative BeatMetre refiner defaults from Rust `RuntimeConfig` + optional overrides."""
    rust_defaults = _rust_default_runtime_config()["beat_metre_refiner"]
    override = bm_extra.get("refiner_config") if isinstance(bm_extra, Mapping) else None
    return _coerce_typed_section_overlay(
        rust_defaults,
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
    """Validate schema v2 `runtime_config.json` via authoritative Rust `RuntimeConfig` + Core ML export checks."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"runtime_config must be a mapping, got {type(cfg).__name__}")
    rust_defaults = _rust_default_runtime_config()
    sv = cfg.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, (int, np.integer)) or int(sv) != int(rust_defaults["schema_version"]):
        raise ValueError(
            f"Unsupported runtime_config schema_version={sv!r}; expected {rust_defaults['schema_version']}"
        )
    abi = cfg.get("engine_abi")
    if isinstance(abi, bool) or not isinstance(abi, (int, np.integer)) or int(abi) != int(rust_defaults["engine_abi"]):
        raise ValueError(
            f"Unsupported runtime_config engine_abi={abi!r}; expected {rust_defaults['engine_abi']}"
        )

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
            f"feature_schema must contain {sorted(base_fs_keys)} (+ optional {sorted(v1_opt_fs_keys)}), got "
            f"{sorted(fs.keys()) if isinstance(fs, Mapping) else type(fs).__name__}"
        )
    fs_vals = {k: _require_pos_int(fs[k], f"feature_schema.{k}") for k in fs.keys()}

    if "offset_semantics" not in cfg:
        raise ValueError("runtime_config missing required 'offset_semantics'")
    _coerce_finite_float(cfg["offset_semantics"], "offset_semantics")

    for sec in ("model1", "reconciler", "beat_metre_refiner", "rerank", "ottava"):
        if not isinstance(cfg.get(sec), Mapping):
            raise ValueError(f"runtime_config missing required mapping section {sec!r}")

    m1_sec = cfg["model1"]
    ev_cal = m1_sec.get("event_calib")
    if not isinstance(ev_cal, Mapping):
        raise ValueError("model1.event_calib must be a mapping")
    if "event_temp" not in ev_cal:
        raise ValueError("model1.event_calib missing required 'event_temp'")
    _coerce_finite_float(ev_cal["event_temp"], "model1.event_calib.event_temp")
    ev_bias = ev_cal.get("event_bias")
    if not isinstance(ev_bias, (list, tuple)) or len(ev_bias) != NUM_EVENT_CLASSES:
        raise ValueError(f"model1.event_calib.event_bias must be length {NUM_EVENT_CLASSES}, got {ev_bias!r}")
    if not isinstance(m1_sec.get("prior_logit_offsets"), Mapping):
        raise ValueError("model1.prior_logit_offsets must be a mapping")

    optional_reconciler_keys = frozenset({"enable_dn_level_selector", "dn_selector_ambig_thresh"})
    for sec_name in ("reconciler", "beat_metre_refiner", "rerank"):
        sec_map = cfg[sec_name]
        req_keys = set(rust_defaults[sec_name].keys())
        if sec_name == "reconciler":
            req_keys -= optional_reconciler_keys
        if not req_keys.issubset(sec_map.keys()):
            raise ValueError(f"{sec_name} missing required fields: {sorted(req_keys - set(sec_map.keys()))}")
        eff_sec_map = dict(sec_map)
        if sec_name == "reconciler":
            for opt_k in optional_reconciler_keys:
                if opt_k not in eff_sec_map:
                    eff_sec_map[opt_k] = rust_defaults["reconciler"][opt_k]
                    sec_map[opt_k] = rust_defaults["reconciler"][opt_k]
        _coerce_typed_section_overlay(rust_defaults[sec_name], eff_sec_map, section_name=sec_name)

    # Optional `beat_metre` section (`downbeat_logit_bias`/`downbeat_logit_temp` default to 0.0/1.0 for legacy configs).
    if "beat_metre" in cfg:
        bm_sec = cfg["beat_metre"]
        if not isinstance(bm_sec, Mapping):
            raise ValueError(f"runtime_config.beat_metre must be a mapping, got {type(bm_sec).__name__}")
        eff_bm_sec = dict(bm_sec)
        for opt_k in ("downbeat_logit_bias", "downbeat_logit_temp"):
            if opt_k not in eff_bm_sec:
                eff_bm_sec[opt_k] = rust_defaults["beat_metre"][opt_k]
        coerced_bm = _coerce_typed_section_overlay(
            rust_defaults["beat_metre"], eff_bm_sec, section_name="beat_metre"
        )
        if coerced_bm["downbeat_logit_temp"] <= 0.0:
            raise ValueError(
                f"beat_metre.downbeat_logit_temp must be > 0, got {coerced_bm['downbeat_logit_temp']!r}"
            )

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

        in_names = meta["input_names"]
        out_names = meta["output_names"]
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

    # Single authoritative schema-v2 validation in Rust
    json_payload = _to_jsonable(cfg)
    _native.validate_runtime_config_json(json.dumps(json_payload, allow_nan=False))

    # Export-bundle specific Core ML shape consistency for Pass 2 + BeatMetre `x_beats`
    if "beat_metre_transformer" in parsed_shapes:
        bm_in_sh = parsed_shapes["beat_metre_transformer"][0]
        if "x_beats" not in bm_in_sh or bm_in_sh["x_beats"][-1] != fs_vals["beat_metre_feature_dim"]:
            raise ValueError(
                f"feature_schema.beat_metre_feature_dim={fs_vals['beat_metre_feature_dim']} != "
                f"models.beat_metre_transformer.input_shapes['x_beats'][-1]={bm_in_sh.get('x_beats')}"
            )
    p1_out_sh = parsed_shapes["model2_pass1"][1]
    p2_in_sh = parsed_shapes["model2_pass2"][0]
    p2_base_dim = p1_out_sh["hidden"][-1] if "hidden" in p1_out_sh else fs_vals["model2_pass1_dim"]
    if p2_in_sh["x"][-1] != p2_base_dim + fs_vals["model2_pass2_extra_dim"]:
        raise ValueError(
            f"models.model2_pass2.input_shapes['x'][-1]={p2_in_sh['x'][-1]} != "
            f"base_dim({p2_base_dim}) + feature_schema.model2_pass2_extra_dim({fs_vals['model2_pass2_extra_dim']})"
        )
    return dict(json_payload)


def build_ios_runtime_config(
    m1: SymbolicBeatTrackerNNX,
    m1_extra: Optional[Mapping[str, Any]],
    m2: TwoPassNoteRefinerNNX,
    *,
    m2_extra: Optional[Mapping[str, Any]] = None,
    bm: Optional[BeatMetreTransformerNNX] = None,
    bm_extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build validated schema-v2 iOS/Core ML runtime configuration backed by Rust `RuntimeConfig` defaults."""
    rust_defaults = _rust_default_runtime_config()
    extra = m1_extra if isinstance(m1_extra, Mapping) else {}
    m2_ext = m2_extra if isinstance(m2_extra, Mapping) else {}
    bm_ext = bm_extra if isinstance(bm_extra, Mapping) else {}
    cal = extra.get("calibration") if isinstance(extra.get("calibration"), Mapping) else {}

    # 1. Event calibration (temperature + 3-class logit bias seeded from Rust defaults)
    rust_ev_cal = rust_defaults["model1"]["event_calib"]
    raw_event_calib = extra.get("event_calib")
    if not isinstance(raw_event_calib, Mapping):
        raw_event_calib = cal.get("event_calib") if isinstance(cal.get("event_calib"), Mapping) else None
    event_calib: Dict[str, Any] = _to_jsonable(raw_event_calib) if isinstance(raw_event_calib, Mapping) else {}
    if "event_temp" not in event_calib:
        raw_temp = cal.get("event_temp", extra.get("event_temp", rust_ev_cal["event_temp"]))
        event_calib["event_temp"] = _coerce_finite_float(
            rust_ev_cal["event_temp"] if raw_temp is None else raw_temp, "event_temp"
        )
    else:
        event_calib["event_temp"] = _coerce_finite_float(event_calib["event_temp"], "event_temp")
    if "event_bias" not in event_calib:
        raw_bias = cal.get("event_bias", extra.get("event_bias", rust_ev_cal["event_bias"]))
        event_calib["event_bias"] = (
            _to_jsonable(raw_bias) if raw_bias is not None else list(rust_ev_cal["event_bias"])
        )

    # 2. Prior logit offsets (if present in checkpoint extra or calibration, else Rust default)
    raw_prior = extra.get("prior_logit_offsets")
    if raw_prior is None:
        raw_prior = cal.get("prior_logit_offsets")
    prior_logit_offsets = (
        _to_jsonable(raw_prior) if raw_prior is not None else dict(rust_defaults["model1"]["prior_logit_offsets"])
    )

    # 3. ReconcilerConfig defaults from Rust overlaid with calibrated checkpoint config
    raw_rec = cal.get("reconciler_config")
    if not isinstance(raw_rec, Mapping):
        raw_rec = extra.get("reconciler_config") if isinstance(extra.get("reconciler_config"), Mapping) else None
    rec_cfg = _coerce_typed_section_overlay(
        rust_defaults["reconciler"],
        raw_rec,
        section_name="reconciler",
    )

    # 4. BeatMetre refiner defaults from Rust + optional checkpoint override
    bm_refiner_cfg = _extract_beat_metre_refiner_defaults(bm_ext)

    # 5. Rerank config defaults from Rust overlaid with optional checkpoint override
    raw_rerank = m2_ext.get("rerank_config")
    if not isinstance(raw_rerank, Mapping):
        raw_rerank = extra.get("rerank_config") if isinstance(extra.get("rerank_config"), Mapping) else None
    rerank_cfg = _coerce_typed_section_overlay(
        rust_defaults["rerank"],
        raw_rerank,
        section_name="rerank",
    )

    # 6. Ottava defaults from Rust overlaid with resolved neural weights & optional Model 2 checkpoint override
    rust_ottava = rust_defaults["ottava"]
    ottava_defaults: Dict[str, float] = {
        "neural_weight": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT if rust_ottava.get("neural_weight") is None else rust_ottava["neural_weight"]
        ),
        "neural_weight_8va": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA
            if rust_ottava.get("neural_weight_8va") is None
            else rust_ottava["neural_weight_8va"]
        ),
        "neural_weight_8vb": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB
            if rust_ottava.get("neural_weight_8vb") is None
            else rust_ottava["neural_weight_8vb"]
        ),
        "cost_8va": float(rust_ottava["cost_8va"]),
        "cost_8vb": float(rust_ottava["cost_8vb"]),
        "bias_8va": float(rust_ottava["bias_8va"]),
        "bias_8vb": float(rust_ottava["bias_8vb"]),
    }
    raw_ottava = m2_ext.get("ottava") if isinstance(m2_ext.get("ottava"), Mapping) else m2_ext.get("ottava_config")
    if isinstance(raw_ottava, Mapping):
        for k, v in raw_ottava.items():
            if k in ottava_defaults:
                ottava_defaults[k] = _coerce_finite_float(v, f"ottava.{k}")

    # 7. Offset semantics
    raw_off_sem = m2_ext.get("offset_semantics", extra.get("offset_semantics", rust_defaults["offset_semantics"]))
    offset_semantics = _coerce_finite_float(
        rust_defaults["offset_semantics"] if raw_off_sem is None else raw_off_sem, "offset_semantics"
    )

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
        "beat_metre_feature_dim": (
            int(bm.config.feature_dim)
            if bm is not None
            else int(rust_defaults["feature_schema"]["beat_metre_feature_dim"])
        ),
        "model2_pass1_dim": int(m2.pass1.config.input_dim),
        "model2_pass2_extra_dim": int(m2.pass2.config.pass2_extra_dim),
    }

    runtime_cfg = {
        "schema_version": int(rust_defaults["schema_version"]),
        "engine_abi": int(rust_defaults["engine_abi"]),
        "model_bundle_id": str(rust_defaults["model_bundle_id"]),
        "model_version": str(rust_defaults["model_bundle_id"]),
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
    ev_feats_shape: Tuple[int, ...] | None = None,
    ev_times_shape: Tuple[int, ...] | None = None,
    ev_mask_shape: Tuple[int, ...] | None = None,
    bucket_name: Optional[str] = None,
    dtype=jnp.float32,
    platform: str = "cpu",
) -> Tuple[jax.export.Exported, str]:
    """Trace an eval-mode Flax NNX model to portable StableHLO MLIR with explicit ordered-tuple outputs."""
    if (x_global_shape is None) != (global_mask_shape is None):
        raise ValueError("x_global_shape and global_mask_shape must both be provided or both be None")
    ev_flags = (ev_feats_shape is None, ev_times_shape is None, ev_mask_shape is None)
    if len(set(ev_flags)) != 1:
        raise ValueError("ev_feats_shape, ev_times_shape, and ev_mask_shape must all be provided or all be None")
    if not isinstance(x_shape, (tuple, list)) or len(x_shape) != 3:
        raise ValueError(f"x_shape must be rank-3 (B, T, D), got {x_shape!r}")
    if not isinstance(mask_shape, (tuple, list)) or len(mask_shape) != 2:
        raise ValueError(f"mask_shape must be rank-2 (B, T), got {mask_shape!r}")

    batch_size = _require_pos_int(x_shape[0], "x_shape[0]")
    contract = resolve_model_io_contract(model, batch_size=batch_size, dtype=dtype, bucket_name=bucket_name)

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

    has_global = "x_global" in contract.input_names
    has_events = "ev_feats" in contract.input_names
    x_global_shape_t = global_mask_shape_t = None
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
                    f"Incompatible global context shapes: got {x_global_shape_t}, {global_mask_shape_t}, "
                    f"expected {expected_xg}, {expected_gm}"
                )
    elif x_global_shape is not None:
        raise ValueError("Global context shapes were provided for a model without global inputs")

    ev_f_t = ev_t_t = ev_m_t = None
    if has_events:
        ev_f_t = contract.input_shapes["ev_feats"] if ev_feats_shape is None else tuple(_require_pos_int(d, "ev_feats_shape") for d in ev_feats_shape)
        ev_t_t = contract.input_shapes["ev_times"] if ev_times_shape is None else tuple(_require_pos_int(d, "ev_times_shape") for d in ev_times_shape)
        ev_m_t = contract.input_shapes["ev_mask"] if ev_mask_shape is None else tuple(_require_pos_int(d, "ev_mask_shape") for d in ev_mask_shape)
        if ev_f_t != contract.input_shapes["ev_feats"] or ev_t_t != contract.input_shapes["ev_times"] or ev_m_t != contract.input_shapes["ev_mask"]:
            raise ValueError(
                f"Incompatible event shapes: got {ev_f_t}, {ev_t_t}, {ev_m_t}, expected "
                f"{contract.input_shapes['ev_feats']}, {contract.input_shapes['ev_times']}, {contract.input_shapes['ev_mask']}"
            )
    elif ev_feats_shape is not None:
        raise ValueError("Event shapes were provided for a model without event inputs")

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
    if has_global and has_events:
        @jax.jit
        def forward_fn_ge(
            x: jax.Array,
            valid_mask: jax.Array,
            x_global: jax.Array,
            global_mask: jax.Array,
            ev_feats: jax.Array,
            ev_times: jax.Array,
            ev_mask: jax.Array,
        ):
            m = nnx.merge(graphdef, cast_state)
            return _pack_ordered_outputs(
                m(x, valid_mask, x_global, global_mask, ev_feats, ev_times, ev_mask, deterministic=True, export_mode=True)
            )

        exported = jax.export.export(forward_fn_ge, platforms=(platform,))(
            x_spec,
            m_spec,
            jax.ShapeDtypeStruct(x_global_shape_t, dtype),
            jax.ShapeDtypeStruct(global_mask_shape_t, dtype),
            jax.ShapeDtypeStruct(ev_f_t, dtype),
            jax.ShapeDtypeStruct(ev_t_t, jnp.float32),
            jax.ShapeDtypeStruct(ev_m_t, dtype),
        )
    elif has_events:
        @jax.jit
        def forward_fn_e(
            x: jax.Array,
            valid_mask: jax.Array,
            ev_feats: jax.Array,
            ev_times: jax.Array,
            ev_mask: jax.Array,
        ):
            m = nnx.merge(graphdef, cast_state)
            return _pack_ordered_outputs(
                m(x, valid_mask, ev_feats, ev_times, ev_mask, deterministic=True, export_mode=True)
            )

        exported = jax.export.export(forward_fn_e, platforms=(platform,))(
            x_spec,
            m_spec,
            jax.ShapeDtypeStruct(ev_f_t, dtype),
            jax.ShapeDtypeStruct(ev_t_t, jnp.float32),
            jax.ShapeDtypeStruct(ev_m_t, dtype),
        )
    elif has_global:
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


def _assert_clean_op_audit(label: str, audit: Mapping[str, int]) -> None:
    bad = {
        k: int(audit.get(k, 0))
        for k in ("while_ops", "dynamic_gather_ops", "scatter_ops", "custom_call_ops")
        if int(audit.get(k, 0)) != 0
    }
    if bad:
        raise RuntimeError(f"StableHLO op audit failed for {label}: forbidden ops present: {bad}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_fp16_parity_v1_model1(
    model: nnx.Module,
    x_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    ev_feats_np: np.ndarray,
    ev_times_np: np.ndarray,
    ev_mask_np: np.ndarray,
    x_global_np: np.ndarray | None = None,
    global_mask_np: np.ndarray | None = None,
    rope_extrap: str | None = None,
) -> Dict[str, float]:
    """Compare FP32 vs FP16 outputs for `LongHorizonM1V14v2` or `DualDomainBeatTrackerNNXV13`."""
    graphdef, state = nnx.split(model)
    state_fp32 = _cast_floating_state(state, jnp.float32)
    state_fp16 = _cast_floating_state(state, jnp.float16)

    def _run(st, dt):
        m = nnx.merge(graphdef, st)
        if x_global_np is not None and global_mask_np is not None:
            return m(
                jnp.asarray(x_np, dtype=dt),
                jnp.asarray(mask_np, dtype=dt),
                jnp.asarray(x_global_np, dtype=dt),
                jnp.asarray(global_mask_np, dtype=dt),
                jnp.asarray(ev_feats_np, dtype=dt),
                jnp.asarray(ev_times_np, dtype=dt),
                jnp.asarray(ev_mask_np, dtype=dt),
                deterministic=True,
                export_mode=True,
            )
        return m(
            jnp.asarray(x_np, dtype=dt),
            jnp.asarray(mask_np, dtype=dt),
            jnp.asarray(ev_feats_np, dtype=dt),
            jnp.asarray(ev_times_np, dtype=dt),
            jnp.asarray(ev_mask_np, dtype=dt),
            deterministic=True,
            rope_extrap=rope_extrap or "yarn",
            export_mode=True,
        )

    out_fp32 = _run(state_fp32, jnp.float32)
    out_fp16 = _run(state_fp16, jnp.float16)
    errs: Dict[str, float] = {}
    for k in out_fp32:
        a = np.asarray(out_fp32[k], dtype=np.float32)
        b = np.asarray(out_fp16[k], dtype=np.float32)
        assert np.all(np.isfinite(b)), f"Non-finite FP16 output in head {k}!"
        errs[k] = float(np.max(np.abs(a - b)))
    return errs


def build_v1_runtime_config(
    m1_long: Optional[LongHorizonM1V14v2],
    m1_long_extra: Optional[Mapping[str, Any]],
    m1_v13: Optional[DualDomainBeatTrackerNNXV13],
    m1_v13_extra: Optional[Mapping[str, Any]],
    bm: Optional[nnx.Module],
    bm_extra: Optional[Mapping[str, Any]],
    m2: TwoPassNoteRefinerNNX,
    m2_extra: Optional[Mapping[str, Any]],
    *,
    bundle_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build validated `v1.1.0` standalone `Model1Long`, `v1.0.0` (`FINAL_W7`), or standalone v13 `runtime_config.json`."""
    if m1_long is None and m1_v13 is None:
        raise ValueError("build_v1_runtime_config requires at least one of m1_long or m1_v13.")
    standalone_long = m1_long is not None and m1_v13 is None
    bm_n_ph_auto = int(getattr(getattr(bm, "config", None), "num_phase_classes", 0) or 0) if bm is not None else 0
    if bundle_id is None:
        if standalone_long and bm_n_ph_auto == 8:
            eff_bundle_id = "v2.0.0"
        elif standalone_long:
            eff_bundle_id = "v1.1.0"
        else:
            eff_bundle_id = "v1.0.0"
    else:
        eff_bundle_id = str(bundle_id)
    if eff_bundle_id == "v2.0.0":
        if not standalone_long or bm is None:
            raise ValueError(
                "bundle_id='v2.0.0' requires standalone Model1Long (m1_long != None, m1_v13 == None) "
                "and BeatMetre (bm != None)."
            )
        bm_n_ph = int(getattr(getattr(bm, "config", None), "num_phase_classes", 0) or 0)
        if bm_n_ph != 8:
            raise ValueError(
                f"bundle_id='v2.0.0' requires BeatMetre num_phase_classes == 8, got {bm_n_ph}"
            )
        p2_ext = int(m2.pass2.config.pass2_extra_dim)
        if p2_ext != M2_PASS2_EXTRA_DIM_V4:
            raise ValueError(
                f"bundle_id='v2.0.0' requires Model2 pass2_extra_dim == {M2_PASS2_EXTRA_DIM_V4}, got {p2_ext}"
            )
        if not bool(m2.pass2.config.enable_ottava_head):
            raise ValueError(
                "bundle_id='v2.0.0' requires Model2 enable_ottava_head=True (3-output Pass 2)."
            )
        cfg = _rust_default_runtime_config_v2()
    elif eff_bundle_id == "v1.2.0":
        if not standalone_long or bm is None:
            raise ValueError(
                "bundle_id='v1.2.0' requires standalone Model1Long (m1_long != None, m1_v13 == None) "
                "and BeatMetre (bm != None)."
            )
        cfg = _rust_default_runtime_config_v1_2()
    elif standalone_long:
        cfg = _rust_default_runtime_config_v1_1()
    else:
        cfg = _rust_default_runtime_config_v1()
    cfg["model_bundle_id"] = eff_bundle_id
    cfg["model_version"] = eff_bundle_id
    m2_ext = m2_extra if isinstance(m2_extra, Mapping) else {}
    m1l_ext = m1_long_extra if isinstance(m1_long_extra, Mapping) else {}
    m13_ext = m1_v13_extra if isinstance(m1_v13_extra, Mapping) else {}
    bm_ext = bm_extra if isinstance(bm_extra, Mapping) else {}

    # Update contracts cleanly from live NNX modules
    models = dict(cfg["models"])
    if m1_long is not None:
        if int(m1_long.config.num_ibi_bins) != NUM_IBI_BINS_55:
            raise ValueError(
                f"Enabled Model1Long requires num_ibi_bins={NUM_IBI_BINS_55}, got {m1_long.config.num_ibi_bins}"
            )
        for b_name, _wf, _emax in M1_LONG_BUCKETS:
            c = resolve_model_io_contract(m1_long, batch_size=1, dtype=jnp.float32, bucket_name=b_name)
            entry = c.to_runtime_dict()
            entry["rope_extrap"] = str(getattr(m1_long, "rope_extrap", "yarn"))
            entry["checkpoint_step"] = _to_jsonable(m1l_ext.get("step"))
            models[c.model_key] = entry
    else:
        cfg["model1"]["model1_long_enabled"] = False
        cfg["model1"]["model1_long_buckets"] = []
        models = {k: v for k, v in models.items() if not k.startswith("model1_long_beat_tracker:")}

    if m1_v13 is not None:
        c_v13 = resolve_model_io_contract(m1_v13, batch_size=1, dtype=jnp.float32)
        v13_entry = c_v13.to_runtime_dict()
        v13_entry.update(
            {
                "frame_rate_hz": float(FRAME_RATE_HZ),
                "frame_hop_sec": float(FRAME_HOP_SEC),
                "stride": int(M1_STRIDE),
                "checkpoint_step": _to_jsonable(m13_ext.get("step")),
            }
        )
        models["model1_beat_tracker"] = v13_entry
    else:
        models.pop("model1_beat_tracker", None)
        cfg["model1"]["long_blend_weight"] = 0.0

    if bm is not None:
        c_bm = resolve_model_io_contract(bm, batch_size=1, dtype=jnp.float32)
        bm_entry = c_bm.to_runtime_dict()
        bm_entry["compute_precision"] = "fp32"
        bm_entry["member_names"] = list(getattr(getattr(bm, "config", None), "member_names", ()))
        bm_entry["checkpoint_step"] = _to_jsonable(bm_ext.get("step"))
        models["beat_metre_transformer"] = bm_entry
    else:
        models.pop("beat_metre_transformer", None)

    c_p1 = resolve_model_io_contract(m2.pass1, batch_size=1, dtype=jnp.float32)
    p1_entry = c_p1.to_runtime_dict()
    p1_entry["returns_hidden"] = bool(m2.pass1.config.return_hidden)
    models["model2_pass1"] = p1_entry

    c_p2 = resolve_model_io_contract(m2.pass2, batch_size=1, dtype=jnp.float32)
    p2_entry = c_p2.to_runtime_dict()
    p2_entry.update(
        {
            "shared_encoder": bool(getattr(m2.config, "shared_encoder", False)),
            "full_window_voice_pointer": bool(m2.pass2.config.full_window_voice_pointer),
            "enable_ottava_head": bool(m2.pass2.config.enable_ottava_head),
            "pass2_extra_dim": int(m2.pass2.config.pass2_extra_dim),
            "use_voice_rel_bias": bool(m2.pass2.config.use_voice_rel_bias),
            "ottava_logits_dim": int(NUM_OTTAVA_CLASSES) if bool(m2.pass2.config.enable_ottava_head) else 0,
            "voice_logits_dim": int(c_p2.output_shapes["voice_logits"][-1]),
            "checkpoint_step": _to_jsonable(m2_ext.get("step")),
        }
    )
    models["model2_pass2"] = p2_entry
    cfg["models"] = models

    # Update feature_schema from live models (keep all schema keys positive for Core ML contract checks).
    if m1_v13 is not None:
        m1_in_dim = int(m1_v13.config.input_dim)
        m1_g_dim = int(m1_v13.config.global_dim)
        m1_ibi_bins = int(m1_v13.config.num_ibi_bins)
        m1_ev_dim = int(m1_v13.config.event_dim)
        m1_ev_tok = int(m1_v13.config.event_tokens)
    else:
        assert m1_long is not None
        m1_in_dim = int(m1_long.config.input_dim)
        m1_g_dim = int(M1_GLOBAL_DIM_V13)
        m1_ibi_bins = int(m1_long.config.num_ibi_bins)
        m1_ev_dim = int(m1_long.config.event_dim)
        m1_ev_tok = int(M1_EVENT_TOKENS_V13)
    cfg["feature_schema"] = {
        "model1_input_dim": m1_in_dim,
        "model1_global_dim": m1_g_dim,
        "model1_ibi_bins": m1_ibi_bins,
        "model1_event_dim": m1_ev_dim,
        "model1_event_tokens": m1_ev_tok,
        "beat_metre_feature_dim": int(bm.config.feature_dim) if bm is not None else int(cfg["feature_schema"]["beat_metre_feature_dim"]),
        "model2_pass1_dim": int(m2.pass1.config.input_dim),
        "model2_pass2_extra_dim": int(m2.pass2.config.pass2_extra_dim),
    }
    # Overlay checkpoint calibration / refiner / rerank overrides consistently with eval_m2._build_runtime_config_v2
    m1_cal_ext = m13_ext if m1_v13 is not None else m1l_ext
    cal = m1_cal_ext.get("calibration") if isinstance(m1_cal_ext.get("calibration"), Mapping) else {}
    raw_ev_cal = m1_cal_ext.get("event_calib")
    if not isinstance(raw_ev_cal, Mapping):
        raw_ev_cal = cal.get("event_calib") if isinstance(cal.get("event_calib"), Mapping) else {}
    ev_temp = raw_ev_cal.get("event_temp", cal.get("event_temp", m1_cal_ext.get("event_temp")))
    if ev_temp is not None:
        cfg["model1"]["event_calib"]["event_temp"] = _coerce_finite_float(ev_temp, "model1.event_calib.event_temp")
    ev_bias = raw_ev_cal.get("event_bias", cal.get("event_bias", m1_cal_ext.get("event_bias")))
    if ev_bias is not None and len(ev_bias) == NUM_EVENT_CLASSES:
        cfg["model1"]["event_calib"]["event_bias"] = [_coerce_finite_float(x, "event_bias") for x in ev_bias]
    raw_priors = m1_cal_ext.get("prior_logit_offsets")
    if not isinstance(raw_priors, Mapping):
        raw_priors = cal.get("prior_logit_offsets")
    if isinstance(raw_priors, Mapping):
        cfg["model1"]["prior_logit_offsets"] = {
            str(k): [_coerce_finite_float(x, f"prior_logit_offsets.{k}") for x in v]
            for k, v in raw_priors.items()
        }
    raw_rec = m1_cal_ext.get("reconciler_config")
    if not isinstance(raw_rec, Mapping):
        raw_rec = cal.get("reconciler_config")
    if isinstance(raw_rec, Mapping):
        cfg["reconciler"] = _coerce_typed_section_overlay(cfg["reconciler"], raw_rec, section_name="reconciler")
    raw_rerank = m2_ext.get("rerank_config") if isinstance(m2_ext.get("rerank_config"), Mapping) else m2_ext.get("rerank")
    if isinstance(raw_rerank, Mapping):
        cfg["rerank"] = _coerce_typed_section_overlay(cfg["rerank"], raw_rerank, section_name="rerank")
    if eff_bundle_id != "v2.0.0":
        raw_bm_ref = bm_ext.get("refiner_config") if isinstance(bm_ext.get("refiner_config"), Mapping) else bm_ext.get("beat_metre_refiner")
        if isinstance(raw_bm_ref, Mapping):
            cfg["beat_metre_refiner"] = _coerce_typed_section_overlay(
                cfg["beat_metre_refiner"], raw_bm_ref, section_name="beat_metre_refiner"
            )

    rust_ottava = cfg["ottava"]
    ottava_cfg: Dict[str, float] = {
        "neural_weight": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT if rust_ottava.get("neural_weight") is None else rust_ottava["neural_weight"]
        ),
        "neural_weight_8va": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA
            if rust_ottava.get("neural_weight_8va") is None
            else rust_ottava["neural_weight_8va"]
        ),
        "neural_weight_8vb": float(
            DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB
            if rust_ottava.get("neural_weight_8vb") is None
            else rust_ottava["neural_weight_8vb"]
        ),
        "cost_8va": float(rust_ottava["cost_8va"]),
        "cost_8vb": float(rust_ottava["cost_8vb"]),
        "bias_8va": float(rust_ottava["bias_8va"]),
        "bias_8vb": float(rust_ottava["bias_8vb"]),
    }
    raw_ottava = m2_ext.get("ottava") if isinstance(m2_ext.get("ottava"), Mapping) else m2_ext.get("ottava_config")
    if isinstance(raw_ottava, Mapping):
        for k, v in raw_ottava.items():
            if k in ottava_cfg:
                ottava_cfg[k] = _coerce_finite_float(v, f"ottava.{k}")
    cfg["ottava"] = ottava_cfg

    return validate_runtime_config(cfg)


def export_v1_bundle_checkpoints(
    model1_long_ckpt: Optional[Path],
    model1_ckpt: Optional[Path],
    model2_ckpt: Path,
    save_mlir_dir: Path,
    *,
    beat_metre_ckpt: Optional[Path] = None,
    bundle_id: Optional[str] = None,
) -> dict:
    """Export `v1.1.0` standalone `Model1Long`, `v1.0.0` (`FINAL_W7`), or standalone v13 StableHLO graphs."""
    if model1_long_ckpt is None and model1_ckpt is None:
        raise ValueError("export_v1_bundle_checkpoints requires at least one of model1_long_ckpt or model1_ckpt.")
    standalone_long = model1_long_ckpt is not None and model1_ckpt is None
    eff_bundle_id = ("v1.1.0" if standalone_long else "v1.0.0") if bundle_id is None else str(bundle_id)
    if eff_bundle_id in ("v1.2.0", "v2.0.0") and (not standalone_long or beat_metre_ckpt is None):
        raise ValueError(
            f"bundle_id={eff_bundle_id!r} requires standalone --model1-long-ckpt (no --model1-ckpt) and --beat-metre-ckpt."
        )

    from .beat_metre_nnx import load_beat_metre_checkpoint
    from .model1_long_nnx import load_model1_long_checkpoint
    from .model1_v13_nnx import load_model1_v13_checkpoint
    from .train_model2 import load_model2_checkpoint

    save_mlir_dir = Path(save_mlir_dir)
    save_mlir_dir.mkdir(parents=True, exist_ok=True)

    m1_long, m1l_extra = (
        load_model1_long_checkpoint(model1_long_ckpt, export_mode=True, export_q_chunk=512)
        if model1_long_ckpt is not None
        else (None, None)
    )
    m1_v13, m13_extra = (
        load_model1_v13_checkpoint(model1_ckpt, export_mode=True)
        if model1_ckpt is not None
        else (None, None)
    )
    m2, m2_extra = load_model2_checkpoint(model2_ckpt)
    bm, bm_extra = load_beat_metre_checkpoint(beat_metre_ckpt) if beat_metre_ckpt is not None else (None, None)
    if bundle_id is None and standalone_long and bm is not None and int(getattr(getattr(bm, "config", None), "num_phase_classes", 0) or 0) == 8:
        eff_bundle_id = "v2.0.0"

    audits: Dict[str, Dict[str, int]] = {}
    mlirs: Dict[str, str] = {}
    params_map: Dict[str, int] = {}

    if m1_long is not None:
        for b_name, wf, emax in M1_LONG_BUCKETS:
            fname = f"model1_long_{b_name}.mlir"
            _, mlir_txt = export_nnx_to_stablehlo(
                m1_long,
                (1, wf, int(m1_long.config.input_dim)),
                (1, wf),
                ev_feats_shape=(1, emax, int(m1_long.config.event_dim)),
                ev_times_shape=(1, emax),
                ev_mask_shape=(1, emax),
                bucket_name=b_name,
                dtype=jnp.float32,
                platform="cpu",
            )
            aud = audit_stablehlo_mlir(mlir_txt)
            _assert_clean_op_audit(fname, aud)
            (save_mlir_dir / fname).write_text(mlir_txt, encoding="utf-8")
            mlirs[fname] = mlir_txt
            audits[fname] = aud
            params_map[fname] = int(count_parameters(m1_long))
    else:
        for stale_long in save_mlir_dir.glob("model1_long_*.mlir"):
            stale_long.unlink(missing_ok=True)

    if m1_v13 is not None:
        _, mlir_v13 = export_nnx_to_stablehlo(
            m1_v13,
            (1, int(m1_v13.config.window_frames), int(m1_v13.config.input_dim)),
            (1, int(m1_v13.config.window_frames)),
            x_global_shape=(1, int(m1_v13.config.global_tokens), int(m1_v13.config.global_dim)),
            global_mask_shape=(1, int(m1_v13.config.global_tokens)),
            ev_feats_shape=(1, int(m1_v13.config.event_tokens), int(m1_v13.config.event_dim)),
            ev_times_shape=(1, int(m1_v13.config.event_tokens)),
            ev_mask_shape=(1, int(m1_v13.config.event_tokens)),
            dtype=jnp.float32,
            platform="cpu",
        )
        aud_v13 = audit_stablehlo_mlir(mlir_v13)
        _assert_clean_op_audit("model1_beat_tracker.mlir", aud_v13)
        (save_mlir_dir / "model1_beat_tracker.mlir").write_text(mlir_v13, encoding="utf-8")
        audits["model1_beat_tracker.mlir"] = aud_v13
        params_map["model1_beat_tracker.mlir"] = int(count_parameters(m1_v13))
    else:
        (save_mlir_dir / "model1_beat_tracker.mlir").unlink(missing_ok=True)

    if bm is not None:
        bm_max_b = int(bm.config.max_beats)
        bm_dim = int(bm.config.feature_dim)
        _, mlir_bm = export_nnx_to_stablehlo(
            bm, (1, bm_max_b, bm_dim), (1, bm_max_b), dtype=jnp.float32, platform="cpu"
        )
        aud_bm = audit_stablehlo_mlir(mlir_bm)
        _assert_clean_op_audit("beat_metre_transformer.mlir", aud_bm)
        (save_mlir_dir / "beat_metre_transformer.mlir").write_text(mlir_bm, encoding="utf-8")
        audits["beat_metre_transformer.mlir"] = aud_bm
        params_map["beat_metre_transformer.mlir"] = int(count_parameters(bm))
    else:
        (save_mlir_dir / "beat_metre_transformer.mlir").unlink(missing_ok=True)

    p1_win, p1_dim = int(m2.pass1.config.window_notes), int(m2.pass1.config.input_dim)
    p2_win, p2_dim = int(m2.pass2.config.window_notes), int(m2.pass2.config.input_dim)
    _, mlir_p1 = export_nnx_to_stablehlo(m2.pass1, (1, p1_win, p1_dim), (1, p1_win), dtype=jnp.float32, platform="cpu")
    aud_p1 = audit_stablehlo_mlir(mlir_p1)
    _assert_clean_op_audit("model2_pass1.mlir", aud_p1)
    (save_mlir_dir / "model2_pass1.mlir").write_text(mlir_p1, encoding="utf-8")
    audits["model2_pass1.mlir"] = aud_p1
    params_map["model2_pass1.mlir"] = int(count_parameters(m2.pass1))

    _, mlir_p2 = export_nnx_to_stablehlo(m2.pass2, (1, p2_win, p2_dim), (1, p2_win), dtype=jnp.float32, platform="cpu")
    aud_p2 = audit_stablehlo_mlir(mlir_p2)
    _assert_clean_op_audit("model2_pass2.mlir", aud_p2)
    (save_mlir_dir / "model2_pass2.mlir").write_text(mlir_p2, encoding="utf-8")
    audits["model2_pass2.mlir"] = aud_p2
    params_map["model2_pass2.mlir"] = int(count_parameters(m2.pass2))

    # FP16 parity spot check on XS bucket (if present), M1_v13, and M2 Pass 1/2 (BM stays strictly FP32).
    rng = np.random.default_rng(42)
    parity: Dict[str, Dict[str, float]] = {}
    if m1_long is not None:
        xs_name, xs_wf, xs_emax = M1_LONG_BUCKETS[0]
        x_xs = rng.uniform(0.0, 1.0, size=(1, xs_wf, int(m1_long.config.input_dim))).astype(np.float32)
        m_xs = np.zeros((1, xs_wf), dtype=np.float32)
        m_xs[:, : min(640, xs_wf)] = 1.0
        ef_xs = rng.uniform(-0.5, 0.5, size=(1, xs_emax, int(m1_long.config.event_dim))).astype(np.float32)
        et_xs = np.sort(rng.uniform(0.0, 12.0, size=(1, xs_emax)).astype(np.float32), axis=1)
        em_xs = np.zeros((1, xs_emax), dtype=np.float32)
        em_xs[:, : min(96, xs_emax)] = 1.0
        parity[f"model1_long_{xs_name}_fp16_max_abs_err"] = _check_fp16_parity_v1_model1(
            m1_long,
            x_xs,
            m_xs,
            ev_feats_np=ef_xs,
            ev_times_np=et_xs,
            ev_mask_np=em_xs,
            rope_extrap=str(getattr(m1_long, "rope_extrap", "yarn")),
        )

    if m1_v13 is not None:
        v13_wf = int(m1_v13.config.window_frames)
        v13_gt = int(m1_v13.config.global_tokens)
        v13_et = int(m1_v13.config.event_tokens)
        x_v13 = rng.uniform(0.0, 1.0, size=(1, v13_wf, int(m1_v13.config.input_dim))).astype(np.float32)
        m_v13 = np.zeros((1, v13_wf), dtype=np.float32)
        m_v13[:, : min(320, v13_wf)] = 1.0
        xg_v13 = rng.uniform(0.0, 1.0, size=(1, v13_gt, int(m1_v13.config.global_dim))).astype(np.float32)
        gm_v13 = np.zeros((1, v13_gt), dtype=np.float32)
        gm_v13[:, v13_gt // 4 : (3 * v13_gt) // 4] = 1.0
        ef_v13 = rng.uniform(-0.5, 0.5, size=(1, v13_et, int(m1_v13.config.event_dim))).astype(np.float32)
        et_v13 = np.sort(rng.uniform(0.0, 6.0, size=(1, v13_et)).astype(np.float32), axis=1)
        em_v13 = np.zeros((1, v13_et), dtype=np.float32)
        em_v13[:, : min(64, v13_et)] = 1.0
        parity["model1_v13_fp16_max_abs_err"] = _check_fp16_parity_v1_model1(
            m1_v13,
            x_v13,
            m_v13,
            x_global_np=xg_v13,
            global_mask_np=gm_v13,
            ev_feats_np=ef_v13,
            ev_times_np=et_v13,
            ev_mask_np=em_v13,
        )

    x2_p1 = rng.uniform(-1.0, 1.0, size=(1, p1_win, p1_dim)).astype(np.float32)
    x2_p2 = _make_sample_pass2_inputs(m2, rng)
    mask2 = np.zeros((1, p1_win), dtype=np.float32)
    mask2[:, : min(97, p1_win)] = 1.0
    parity["model2_pass1_fp16_max_abs_err"] = check_fp16_parity(m2.pass1, x2_p1, mask2)
    parity["model2_pass2_fp16_max_abs_err"] = check_fp16_parity(m2.pass2, x2_p2, mask2)

    runtime_cfg = build_v1_runtime_config(
        m1_long, m1l_extra, m1_v13, m13_extra, bm, bm_extra, m2, m2_extra, bundle_id=eff_bundle_id
    )
    runtime_cfg_path = save_mlir_dir / "runtime_config.json"
    runtime_cfg_path.write_text(json.dumps(runtime_cfg, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    files_meta = {}
    for fname in sorted(list(audits.keys()) + ["runtime_config.json"]):
        fp = save_mlir_dir / fname
        files_meta[fname] = {
            "sha256": _sha256_file(fp),
            "bytes": int(fp.stat().st_size),
            "params": params_map.get(fname),
            "audit": audits.get(fname),
        }

    manifest = {
        "schema_version": 2,
        "bundle_id": eff_bundle_id,
        "architecture": "V1_1_SMALL_M1_LONG" if standalone_long else "FINAL_W7",
        "files": files_meta,
        "parity": parity,
    }
    manifest_path = save_mlir_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "bundle_id": eff_bundle_id,
        "mlir_dir": str(save_mlir_dir),
        "runtime_config_path": str(runtime_cfg_path),
        "manifest_path": str(manifest_path),
        "n_mlir_files": len(audits),
        "audits": audits,
        "params": params_map,
        "parity": parity,
    }


def export_trained_checkpoints(
    model1_ckpt: Optional[Path],
    model2_ckpt: Path,
    save_mlir_dir: Path,
    *,
    beat_metre_ckpt: Optional[Path] = None,
    model1_long_ckpt: Optional[Path] = None,
) -> dict:
    """Export trained checkpoints to StableHLO CPU MLIR, write `runtime_config.json`, & verify FP16 parity."""
    if model1_long_ckpt is not None:
        return export_v1_bundle_checkpoints(
            model1_long_ckpt,
            model1_ckpt,
            model2_ckpt,
            save_mlir_dir,
            beat_metre_ckpt=beat_metre_ckpt,
        )
    if model1_ckpt is None:
        raise ValueError("Pass --model1-ckpt, --model1-long-ckpt, or both.")
    import pickle

    with Path(model1_ckpt).open("rb") as f:
        _peek = pickle.load(f)
    if isinstance(_peek, Mapping) and _peek.get("arch") == "DualDomainM1V13":
        return export_v1_bundle_checkpoints(
            None,
            model1_ckpt,
            model2_ckpt,
            save_mlir_dir,
            beat_metre_ckpt=beat_metre_ckpt,
        )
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
    p.add_argument("--model1-long-ckpt", type=Path, default=None)
    p.add_argument("--model1-ckpt", type=Path, default=None)
    p.add_argument("--model2-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None)
    p.add_argument("--bundle-id", type=str, default=None, help="Optional bundle id (e.g. v1.2.0, v2.0.0) using export_v1_bundle_checkpoints.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/mlir_export"))
    args = p.parse_args()

    if (args.model1_ckpt or args.model1_long_ckpt) and args.model2_ckpt:
        if args.bundle_id is not None:
            res = export_v1_bundle_checkpoints(
                args.model1_long_ckpt,
                args.model1_ckpt,
                args.model2_ckpt,
                args.output_dir,
                beat_metre_ckpt=args.beat_metre_ckpt,
                bundle_id=args.bundle_id,
            )
        else:
            res = export_trained_checkpoints(
                args.model1_ckpt,
                args.model2_ckpt,
                args.output_dir,
                beat_metre_ckpt=args.beat_metre_ckpt,
                model1_long_ckpt=args.model1_long_ckpt,
            )
    elif args.model1_ckpt or args.model1_long_ckpt or args.model2_ckpt:
        raise ValueError(
            "Pass --model2-ckpt together with --model1-long-ckpt and/or --model1-ckpt, or neither for the smoke check."
        )
    else:
        res = run_phase20_smoke_check(args.output_dir)
    print(json.dumps(res, indent=2))

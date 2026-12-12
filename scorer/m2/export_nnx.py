"""Portable StableHLO export, op audit, and FP32/FP16 parity verifier for v0.1.0 Flax NNX models."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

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
from .beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX, refine_grid_with_beat_metre
from .model1_nnx import Model1Config, SymbolicBeatTrackerNNX, count_parameters
from .model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from .reconciler import ReconcilerConfig
from .vocab import (
    BM_FEATURE_DIM,
    BM_MAX_BEATS,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_STRIDE,
    M1_WINDOW_FRAMES,
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_PASS2_DIM_V4,
    M2_PASS2_EXTRA_DIM_V4,
    M2_WINDOW_NOTES,
    NUM_OTTAVA_CLASSES,
)

RUNTIME_CONFIG_SCHEMA_VERSION = "1.0"
RUNTIME_CONFIG_MODEL_VERSION = "v0.5.0"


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
    """Read authoritative BeatMetre refiner defaults from `refine_grid_with_beat_metre` + optional overrides."""
    sig = inspect.signature(refine_grid_with_beat_metre)
    keys = (
        "metre_change_cost",
        "written_ts_change_cost",
        "min_dwell_bars",
        "boundary_bonus",
        "strong_boundary_thresh",
        "written_ts_min_dwell_bars",
        "grouping_weight",
        "downbeat_weight",
        "bm_wts_weight",
        "wts_rel_weight",
        "joint_wts_change_frac",
        "incomplete_bar_switch_cost",
        "local_boundary_max_shift_bars",
    )
    cfg: Dict[str, Any] = {}
    for k in keys:
        param = sig.parameters.get(k)
        if param is not None and param.default is not inspect.Parameter.empty:
            cfg[k] = _to_jsonable(param.default)
    if isinstance(bm_extra, Mapping):
        override = bm_extra.get("refiner_config")
        if isinstance(override, Mapping):
            for k, v in override.items():
                if k in cfg:
                    cfg[k] = _to_jsonable(v)
    return cfg


def build_ios_runtime_config(
    m1: SymbolicBeatTrackerNNX,
    m1_extra: Optional[Mapping[str, Any]],
    m2: TwoPassNoteRefinerNNX,
    *,
    m2_extra: Optional[Mapping[str, Any]] = None,
    bm: Optional[BeatMetreTransformerNNX] = None,
    bm_extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build JSON-serializable iOS/Core ML runtime configuration (calibration, reconciler, refiner, shapes)."""
    extra = m1_extra if isinstance(m1_extra, Mapping) else {}
    cal = extra.get("calibration") if isinstance(extra.get("calibration"), Mapping) else {}

    # 1. Event calibration (temperature + 3-class logit bias)
    raw_event_calib = extra.get("event_calib")
    if not isinstance(raw_event_calib, Mapping):
        raw_event_calib = cal.get("event_calib") if isinstance(cal.get("event_calib"), Mapping) else None
    event_calib: Dict[str, Any] = _to_jsonable(raw_event_calib) if isinstance(raw_event_calib, Mapping) else {}
    if "event_temp" not in event_calib:
        raw_temp = cal.get("event_temp", extra.get("event_temp", 1.0))
        event_calib["event_temp"] = _to_jsonable(float(raw_temp) if raw_temp is not None else 1.0)
    if "event_bias" not in event_calib:
        raw_bias = cal.get("event_bias", extra.get("event_bias", [0.0, 0.0, 0.0]))
        event_calib["event_bias"] = (
            _to_jsonable(raw_bias) if raw_bias is not None else [0.0, 0.0, 0.0]
        )

    # 2. Prior logit offsets (if present in checkpoint extra or calibration, else empty dict)
    raw_prior = extra.get("prior_logit_offsets")
    if raw_prior is None:
        raw_prior = cal.get("prior_logit_offsets")
    prior_logit_offsets = _to_jsonable(raw_prior) if raw_prior is not None else {}

    # 3. ReconcilerConfig defaults overlaid with calibrated checkpoint config
    rec_cfg: Dict[str, Any] = _to_jsonable(asdict(ReconcilerConfig()))
    raw_rec = cal.get("reconciler_config")
    if not isinstance(raw_rec, Mapping):
        raw_rec = extra.get("reconciler_config") if isinstance(extra.get("reconciler_config"), Mapping) else None
    if isinstance(raw_rec, Mapping):
        for k, v in raw_rec.items():
            rec_cfg[str(k)] = _to_jsonable(v)

    # 4. BeatMetre refiner defaults
    bm_refiner_cfg = _extract_beat_metre_refiner_defaults(bm_extra)

    d_in = int(m1.config.input_dim)
    g_tok = int(getattr(m1.config, "global_tokens", 0))
    g_dim = int(getattr(m1.config, "global_dim", M1_GLOBAL_DIM))
    models_meta: Dict[str, Any] = {
        "model1_beat_tracker": {
            "mlir_file": "model1_beat_tracker.mlir",
            "x_shape": [1, int(M1_WINDOW_FRAMES), d_in],
            "mask_shape": [1, int(M1_WINDOW_FRAMES)],
            "x_global_shape": [1, g_tok, g_dim] if g_tok > 0 else None,
            "global_mask_shape": [1, g_tok] if g_tok > 0 else None,
            "frame_rate_hz": float(FRAME_RATE_HZ),
            "frame_hop_sec": float(FRAME_HOP_SEC),
            "stride": int(M1_STRIDE),
            "checkpoint_step": _to_jsonable(extra.get("step")),
        },
        "model2_pass1": {
            "mlir_file": "model2_pass1.mlir",
            "x_shape": [1, int(M2_WINDOW_NOTES), int(m2.pass1.config.input_dim)],
            "mask_shape": [1, int(M2_WINDOW_NOTES)],
            "returns_hidden": bool(getattr(m2.pass1.config, "return_hidden", False)),
            "hidden_shape": [1, int(M2_WINDOW_NOTES), int(m2.pass1.config.d_model)]
            if bool(getattr(m2.pass1.config, "return_hidden", False))
            else None,
        },
        "model2_pass2": {
            "mlir_file": "model2_pass2.mlir",
            "x_shape": [1, int(M2_WINDOW_NOTES), int(m2.pass2.config.input_dim)],
            "mask_shape": [1, int(M2_WINDOW_NOTES)],
            "shared_encoder": bool(getattr(m2.config, "shared_encoder", False)),
            "full_window_voice_pointer": bool(getattr(m2.pass2.config, "full_window_voice_pointer", False)),
            "enable_ottava_head": bool(getattr(m2.pass2.config, "enable_ottava_head", False)),
            "pass2_extra_dim": int(getattr(m2.pass2.config, "pass2_extra_dim", M2_PASS2_EXTRA_DIM_V4)),
            "use_voice_rel_bias": bool(getattr(m2.pass2.config, "use_voice_rel_bias", False)),
            "ottava_logits_dim": (
                int(NUM_OTTAVA_CLASSES) if bool(getattr(m2.pass2.config, "enable_ottava_head", False)) else 0
            ),
            "output_names": (
                ["duration_log_q", "duration_logits", "ottava_logits", "spelling_logits", "voice_logits"]
                if bool(getattr(m2.pass2.config, "enable_ottava_head", False))
                else ["duration_log_q", "duration_logits", "spelling_logits", "voice_logits"]
            ),
            "voice_logits_dim": (
                int(m2.pass2.config.window_notes) + 2
                if bool(getattr(m2.pass2.config, "full_window_voice_pointer", False))
                else int(m2.pass2.config.voice_lookback) + 2
            ),
            "checkpoint_step": _to_jsonable(m2_extra.get("step")) if isinstance(m2_extra, Mapping) else None,
        },
    }
    if bm is not None:
        models_meta["beat_metre_transformer"] = {
            "mlir_file": "beat_metre_transformer.mlir",
            "x_shape": [1, int(bm.config.max_beats), int(bm.config.feature_dim)],
            "mask_shape": [1, int(bm.config.max_beats)],
            "checkpoint_step": _to_jsonable(bm_extra.get("step")) if isinstance(bm_extra, Mapping) else None,
        }

    return {
        "schema_version": RUNTIME_CONFIG_SCHEMA_VERSION,
        "model_version": RUNTIME_CONFIG_MODEL_VERSION,
        "model1": {
            "event_calib": event_calib,
            "prior_logit_offsets": prior_logit_offsets,
            "reconciler_config": rec_cfg,
        },
        "beat_metre_refiner": bm_refiner_cfg,
        "ottava": {
            "neural_weight": float(DEFAULT_OTTAVA_NEURAL_WEIGHT),
            "neural_weight_8va": float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA),
            "neural_weight_8vb": float(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB),
            "cost_8va": float(DEFAULT_OTTAVA_COST_8VA),
            "cost_8vb": float(DEFAULT_OTTAVA_COST_8VB),
            "bias_8va": float(DEFAULT_OTTAVA_BIAS_8VA),
            "bias_8vb": float(DEFAULT_OTTAVA_BIAS_8VB),
        },
        "models": models_meta,
    }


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
    """Trace an eval-mode Flax NNX model to portable StableHLO MLIR with static shapes."""
    if (x_global_shape is None) != (global_mask_shape is None):
        raise ValueError("x_global_shape and global_mask_shape must both be provided or both be None")

    cfg = getattr(model, "config", None)
    model_g_tokens = int(getattr(cfg, "global_tokens", 0))
    model_g_dim = int(getattr(cfg, "global_dim", 0))
    if model_g_tokens > 0:
        expected_xg = (int(x_shape[0]), model_g_tokens, model_g_dim)
        expected_gm = (int(x_shape[0]), model_g_tokens)
        if x_global_shape is None and global_mask_shape is None:
            x_global_shape = expected_xg
            global_mask_shape = expected_gm
        elif tuple(x_global_shape) != expected_xg or tuple(global_mask_shape) != expected_gm:
            raise ValueError(
                f"Incompatible global context shapes for two-scale model: got "
                f"x_global_shape={x_global_shape}, global_mask_shape={global_mask_shape}, "
                f"expected {expected_xg} and {expected_gm}"
            )
    elif x_global_shape is not None:
        raise ValueError("Global context shapes were provided for a local-only model (global_tokens == 0)")

    graphdef, state = nnx.split(model)
    cast_state = _cast_floating_state(state, dtype)

    x_spec = jax.ShapeDtypeStruct(x_shape, dtype)
    m_spec = jax.ShapeDtypeStruct(mask_shape, dtype)
    if x_global_shape is not None and global_mask_shape is not None:
        @jax.jit
        def forward_fn_g(x: jax.Array, valid_mask: jax.Array, x_global: jax.Array, global_mask: jax.Array):
            m = nnx.merge(graphdef, cast_state)
            return m(x, valid_mask, x_global, global_mask, deterministic=True)

        xg_spec = jax.ShapeDtypeStruct(x_global_shape, dtype)
        gm_spec = jax.ShapeDtypeStruct(global_mask_shape, dtype)
        exported = jax.export.export(forward_fn_g, platforms=(platform,))(x_spec, m_spec, xg_spec, gm_spec)
    else:
        @jax.jit
        def forward_fn(x: jax.Array, valid_mask: jax.Array):
            m = nnx.merge(graphdef, cast_state)
            return m(x, valid_mask, deterministic=True)

        exported = jax.export.export(forward_fn, platforms=(platform,))(x_spec, m_spec)
    mlir_text = exported.mlir_module()
    # Strip build-machine absolute directory prefixes from MLIR `#loc` debug entries
    import re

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
    p2_in_dim = int(m2.pass2.config.input_dim)
    x2_p2 = rng.uniform(-1.0, 1.0, size=(batch_size, M2_WINDOW_NOTES, p2_in_dim)).astype(np.float32)
    extra_dim = int(getattr(m2.pass2.config, "pass2_extra_dim", 20))
    if p2_in_dim >= extra_dim:
        ex_off = p2_in_dim - extra_dim
        x2_p2[:, :, ex_off] = rng.integers(0, 2, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
        if extra_dim >= 33:
            pitches = rng.integers(24, 105, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
            on_steps = np.cumsum(
                rng.choice([0.0, 0.25, 0.5, 1.0], size=(batch_size, M2_WINDOW_NOTES), p=[0.25, 0.35, 0.25, 0.15]),
                axis=1,
            ).astype(np.float32)
            x2_p2[:, :, ex_off + 30] = (pitches - 60.0) / 32.0
            x2_p2[:, :, ex_off + 31] = np.clip(on_steps / 128.0, 0.0, 8.0)
            x2_p2[:, :, ex_off + 32] = np.mod(on_steps, 2.0) - 1.0
        if extra_dim >= 38:
            x2_p2[:, :, ex_off + 33] = rng.uniform(-0.8, 0.8, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
            x2_p2[:, :, ex_off + 34] = rng.uniform(0.0, 0.5, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
            x2_p2[:, :, ex_off + 35] = rng.uniform(0.0, 1.0, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
            x2_p2[:, :, ex_off + 36] = rng.uniform(0.0, 1.0, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
            x2_p2[:, :, ex_off + 37] = rng.integers(0, 2, size=(batch_size, M2_WINDOW_NOTES)).astype(np.float32)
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

    d_in = int(m1.config.input_dim)
    g_tok = int(getattr(m1.config, "global_tokens", 0))
    g_dim = int(getattr(m1.config, "global_dim", M1_GLOBAL_DIM))
    if g_tok > 0:
        _, mlir1 = export_nnx_to_stablehlo(
            m1,
            (1, M1_WINDOW_FRAMES, d_in),
            (1, M1_WINDOW_FRAMES),
            x_global_shape=(1, g_tok, g_dim),
            global_mask_shape=(1, g_tok),
            dtype=jnp.float32,
            platform="cpu",
        )
    else:
        _, mlir1 = export_nnx_to_stablehlo(m1, (1, M1_WINDOW_FRAMES, d_in), (1, M1_WINDOW_FRAMES), dtype=jnp.float32, platform="cpu")
    p1_in_dim = int(m2.pass1.config.input_dim)
    p2_in_dim = int(m2.pass2.config.input_dim)
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, M2_WINDOW_NOTES, p1_in_dim), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, M2_WINDOW_NOTES, p2_in_dim), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")

    rng = np.random.default_rng(42)
    x1 = rng.uniform(0.0, 1.0, size=(1, M1_WINDOW_FRAMES, d_in)).astype(np.float32)
    mask1 = np.zeros((1, M1_WINDOW_FRAMES), dtype=np.float32)
    mask1[:, :320] = 1.0
    if g_tok > 0:
        xg1 = rng.uniform(0.0, 1.0, size=(1, g_tok, g_dim)).astype(np.float32)
        gm1 = np.zeros((1, g_tok), dtype=np.float32)
        lo_g = g_tok // 4
        hi_g = max(lo_g + 1, min(g_tok, (3 * g_tok) // 4))
        gm1[:, lo_g:hi_g] = 1.0
        parity1 = check_fp16_parity(m1, x1, mask1, x_global_np=xg1, global_mask_np=gm1)
    else:
        parity1 = check_fp16_parity(m1, x1, mask1)

    x2_p1 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, p1_in_dim)).astype(np.float32)
    x2_p2 = _make_sample_pass2_inputs(m2, rng)
    mask2 = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask2[:, :97] = 1.0
    parity2_p1 = check_fp16_parity(m2.pass1, x2_p1, mask2)
    parity2_p2 = check_fp16_parity(m2.pass2, x2_p2, mask2)

    save_mlir_dir = Path(save_mlir_dir)
    save_mlir_dir.mkdir(parents=True, exist_ok=True)
    (save_mlir_dir / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
    (save_mlir_dir / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
    (save_mlir_dir / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")

    runtime_cfg = build_ios_runtime_config(
        m1,
        m1_extra,
        m2,
        m2_extra=m2_extra,
        bm=bm,
        bm_extra=bm_extra,
    )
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
    if bm is not None:
        bm_dim = int(bm.config.feature_dim)
        _, mlir_bm = export_nnx_to_stablehlo(
            bm, (1, int(bm.config.max_beats), bm_dim), (1, int(bm.config.max_beats)), dtype=jnp.float32, platform="cpu"
        )
        xbm = rng.uniform(-1.0, 1.0, size=(1, int(bm.config.max_beats), bm_dim)).astype(np.float32)
        mbm = np.zeros((1, int(bm.config.max_beats)), dtype=np.float32)
        mbm[:, :180] = 1.0
        (save_mlir_dir / "beat_metre_transformer.mlir").write_text(mlir_bm, encoding="utf-8")
        result["beat_metre_ckpt"] = str(beat_metre_ckpt)
        result["beat_metre_params"] = count_parameters(bm)
        result["beat_metre_audit"] = audit_stablehlo_mlir(mlir_bm)
        result["beat_metre_fp16_max_abs_err"] = check_fp16_parity(bm, xbm, mbm)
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

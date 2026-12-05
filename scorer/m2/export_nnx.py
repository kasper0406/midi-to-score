"""Portable StableHLO export, op audit, and FP32/FP16 parity verifier for v0.1.0 Flax NNX models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
from flax import nnx

from .beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX
from .model1_nnx import Model1Config, SymbolicBeatTrackerNNX, count_parameters
from .model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from .vocab import (
    BM_FEATURE_DIM,
    BM_MAX_BEATS,
    M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_WINDOW_FRAMES,
    M2_PASS1_DIM,
    M2_PASS2_DIM,
    M2_WINDOW_NOTES,
)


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


def run_phase20_smoke_check(save_mlir_dir: Path | None = None) -> dict:
    """Smoke-test all 4 v0.1.0 NNX graphs: param counts, StableHLO export, op audit, FP16 parity, & 2-phase skip impulse."""
    rngs = nnx.Rngs(0)
    m1 = SymbolicBeatTrackerNNX(Model1Config(global_tokens=M1_GLOBAL_TOKENS, global_dim=M1_GLOBAL_DIM), rngs=rngs)
    bm = BeatMetreTransformerNNX(BeatMetreConfig(), rngs=rngs)
    m2 = TwoPassNoteRefinerNNX(Model2Config(), rngs=rngs)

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
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, M2_WINDOW_NOTES, M2_PASS2_DIM), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")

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
    x2_p2 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM)).astype(np.float32)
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
    """Export trained v0.1.0 checkpoints to StableHLO CPU MLIR & verify FP16 parity."""
    from .beat_metre_nnx import load_beat_metre_checkpoint
    from .train_model1 import load_model1_checkpoint
    from .train_model2 import load_model2_checkpoint

    m1, _ = load_model1_checkpoint(model1_ckpt)
    m2, _ = load_model2_checkpoint(model2_ckpt)
    bm = load_beat_metre_checkpoint(beat_metre_ckpt)[0] if beat_metre_ckpt is not None else None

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
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, M2_WINDOW_NOTES, M2_PASS1_DIM), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, M2_WINDOW_NOTES, M2_PASS2_DIM), (1, M2_WINDOW_NOTES), dtype=jnp.float32, platform="cpu")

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

    x2_p1 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32)
    x2_p2 = rng.uniform(-1.0, 1.0, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM)).astype(np.float32)
    mask2 = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask2[:, :97] = 1.0
    parity2_p1 = check_fp16_parity(m2.pass1, x2_p1, mask2)
    parity2_p2 = check_fp16_parity(m2.pass2, x2_p2, mask2)

    save_mlir_dir = Path(save_mlir_dir)
    save_mlir_dir.mkdir(parents=True, exist_ok=True)
    (save_mlir_dir / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
    (save_mlir_dir / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
    (save_mlir_dir / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")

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

#!/usr/bin/env python3
"""Convert exported StableHLO .mlir graphs to Core ML .mlpackage bundles via stablehlo-coreml.

Requires macOS / Core ML tooling environment with `coremltools` and `stablehlo-coreml` installed:
    pip install coremltools stablehlo-coreml

Example:
    python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence, Tuple

MODEL1_INPUT_NAMES = ["x", "valid_mask", "x_global", "global_mask"]
MODEL1_OUTPUT_NAMES = [
    "event_logits",
    "grouping_logits",
    "ibi_logits",
    "phase_sc",
    "subbeat_logits",
    "subframe",
    "ts_change_logits",
    "written_ts_logits",
]

BEAT_METRE_INPUT_NAMES = ["x_beats", "valid_mask"]
BEAT_METRE_OUTPUT_NAMES = [
    "downbeat_logits",
    "grouping_logits",
    "octave_logits",
    "written_ts_logits",
]

MODEL2_PASS1_INPUT_NAMES = ["x", "valid_mask"]
MODEL2_PASS1_OUTPUT_NAMES = [
    "onset_logits",
    "scale_logits",
    "staff_logits",
]

MODEL2_PASS2_INPUT_NAMES = ["x", "valid_mask"]
MODEL2_PASS2_OUTPUT_NAMES = [
    "duration_log_q",
    "duration_logits",
    "spelling_logits",
    "voice_logits",
]


def _resolve_model_io_names(
    mlir_dir: Path,
    model_key: str,
    default_inputs: Sequence[str],
    default_outputs: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Resolve model tensor names from `runtime_config.json` when available, else use defaults."""
    in_names = list(default_inputs)
    out_names = list(default_outputs)
    cfg_path = mlir_dir / "runtime_config.json"
    if not cfg_path.is_file():
        return in_names, out_names
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    models = cfg.get("models", {})
    if not isinstance(models, dict):
        return in_names, out_names
    meta = models.get(model_key, {})
    if not isinstance(meta, dict):
        return in_names, out_names
    raw_in = meta.get("input_names")
    if isinstance(raw_in, list) and raw_in and all(isinstance(x, str) and bool(x) for x in raw_in):
        in_names = [str(x) for x in raw_in]
    raw_out = meta.get("output_names")
    if isinstance(raw_out, list) and raw_out and all(isinstance(x, str) and bool(x) for x in raw_out):
        out_names = [str(x) for x in raw_out]
    return in_names, out_names


def convert_mlir_to_mlpackage(
    mlir_path: Path,
    output_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    fp16: bool = True,
) -> None:
    import coremltools as ct
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir
    from stablehlo_coreml import build_pass_pipeline, convert

    mlir_text = mlir_path.read_text(encoding="utf-8")
    context = jax_mlir.make_ir_context()
    hlo_module = ir.Module.parse(mlir_text, context=context)

    pass_pipeline = build_pass_pipeline()
    if not fp16:
        pass_pipeline.remove_passes(["common::add_fp16_cast"])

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

    for old, new in zip(cur_inputs, input_names):
        ct.utils.rename_feature(spec, old, new)
    for old, new in zip(cur_outputs, output_names):
        ct.utils.rename_feature(spec, old, new)

    weights_dir = mlmodel.weights_dir
    if getattr(mlmodel, "__proxy__", None) is not None:
        mlmodel.__proxy__ = None
    renamed = ct.models.model.MLModel(spec, weights_dir=weights_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    renamed.save(str(output_path))
    print(f"Saved Core ML bundle: {output_path}")


_MODEL_SPECS = (
    ("model1_beat_tracker.mlir", "MidiToScore_BeatTracker.mlpackage", MODEL1_INPUT_NAMES, MODEL1_OUTPUT_NAMES, True, True),
    ("beat_metre_transformer.mlir", "MidiToScore_BeatMetre.mlpackage", BEAT_METRE_INPUT_NAMES, BEAT_METRE_OUTPUT_NAMES, False, False),
    ("model2_pass1.mlir", "MidiToScore_NoteRefinerPass1.mlpackage", MODEL2_PASS1_INPUT_NAMES, MODEL2_PASS1_OUTPUT_NAMES, True, True),
    ("model2_pass2.mlir", "MidiToScore_NoteRefinerPass2.mlpackage", MODEL2_PASS2_INPUT_NAMES, MODEL2_PASS2_OUTPUT_NAMES, True, True),
)


def _resolve_model_fp16(
    mlir_dir: Path,
    model_key: str,
    *,
    default_fp16: bool,
    force_fp32: bool,
) -> bool:
    """Resolve model precision from `--fp32`, `runtime_config.json` compute_precision, or per-model default."""
    if force_fp32:
        return False
    cfg_path = mlir_dir / "runtime_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        meta = cfg.get("models", {}).get(model_key, {}) if isinstance(cfg.get("models"), dict) else {}
        if isinstance(meta, dict):
            raw_prec = meta.get("compute_precision")
            if isinstance(raw_prec, str):
                prec = raw_prec.strip().lower()
                if prec in ("fp32", "float32", "fp32_explicit_required"):
                    return False
                if prec in ("fp16", "float16", "fp16_default"):
                    return True
    return bool(default_fp16)


def resolve_conversion_plan(mlir_dir: Path, *, force_fp32: bool = False) -> List[dict]:
    """Return concrete Core ML conversion entries (inputs, outputs, fp16 flag) for existing `.mlir` graphs."""
    plan: List[dict] = []
    for mlir_name, pkg_name, in_names, out_names, _req, default_fp16 in _MODEL_SPECS:
        mp = mlir_dir / mlir_name
        if not mp.is_file():
            continue
        eff_in, eff_out = _resolve_model_io_names(mlir_dir, mp.stem, in_names, out_names)
        eff_fp16 = _resolve_model_fp16(
            mlir_dir,
            mp.stem,
            default_fp16=default_fp16,
            force_fp32=force_fp32,
        )
        plan.append(
            {
                "mlir_path": mp,
                "pkg_name": pkg_name,
                "model_key": mp.stem,
                "input_names": eff_in,
                "output_names": eff_out,
                "fp16": eff_fp16,
            }
        )
    return plan


def main() -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Convert StableHLO .mlir models to Core ML .mlpackage.")
    p.add_argument("--mlir-dir", type=Path, default=root / "stablehlo")
    p.add_argument("--output-dir", type=Path, default=root / "coreml_models")
    p.add_argument("--fp32", action="store_true", help="Keep FP32 compute instead of FP16.")
    args = p.parse_args()

    missing = [mlir_name for mlir_name, _, _, _, req, _ in _MODEL_SPECS if req and not (args.mlir_dir / mlir_name).is_file()]
    if missing:
        raise FileNotFoundError(f"Required StableHLO graph(s) missing in {args.mlir_dir}: {', '.join(missing)}")
    for item in resolve_conversion_plan(args.mlir_dir, force_fp32=bool(args.fp32)):
        convert_mlir_to_mlpackage(
            item["mlir_path"],
            args.output_dir / item["pkg_name"],
            input_names=item["input_names"],
            output_names=item["output_names"],
            fp16=bool(item["fp16"]),
        )


if __name__ == "__main__":
    main()

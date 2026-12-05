#!/usr/bin/env python3
"""Convert exported StableHLO .mlir graphs to Core ML .mlpackage bundles via stablehlo-coreml.

Requires macOS / Core ML tooling environment with `coremltools` and `stablehlo-coreml` installed:
    pip install coremltools stablehlo-coreml

Example:
    python convert_coreml.py --mlir-dir ./stablehlo --output-dir ./coreml_models --fp16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

MODEL1_INPUT_NAMES = ["x", "valid_mask", "x_global", "global_mask"]
MODEL1_OUTPUT_NAMES = [
    "event_logits",
    "grouping_logits",
    "ibi_logits",
    "phase_sc",
    "subframe",
    "ts_change_logits",
    "written_ts_logits",
]

MODEL2_INPUT_NAMES = ["x", "valid_mask"]
MODEL2_OUTPUT_NAMES = [
    "duration_log_q",
    "duration_logits",
    "onset_logits",
    "staff_logits",
    "voice_logits",
]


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


def main() -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Convert StableHLO .mlir models to Core ML .mlpackage.")
    p.add_argument("--mlir-dir", type=Path, default=root / "stablehlo")
    p.add_argument("--output-dir", type=Path, default=root / "coreml_models")
    p.add_argument("--fp32", action="store_true", help="Keep FP32 compute instead of FP16.")
    args = p.parse_args()

    fp16 = not args.fp32
    convert_mlir_to_mlpackage(
        args.mlir_dir / "model1_beat_tracker.mlir",
        args.output_dir / "MidiToScore_BeatTracker.mlpackage",
        input_names=MODEL1_INPUT_NAMES,
        output_names=MODEL1_OUTPUT_NAMES,
        fp16=fp16,
    )
    convert_mlir_to_mlpackage(
        args.mlir_dir / "model2_note_refiner.mlir",
        args.output_dir / "MidiToScore_NoteRefiner.mlpackage",
        input_names=MODEL2_INPUT_NAMES,
        output_names=MODEL2_OUTPUT_NAMES,
        fp16=fp16,
    )


if __name__ == "__main__":
    main()

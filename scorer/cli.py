"""Single-command CLI for running the Milestone 1 symbolic scorer and evaluation harness."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .eval import run_evaluation


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scorer.cli",
        description="Run Milestone 1 symbolic piano scorer evaluation on (n)ASAP clean MIDI and audio transcriptions.",
    )
    p.add_argument(
        "--asap-dir",
        type=Path,
        default=Path("./datasets/asap-dataset"),
        help="Path to cloned (n)ASAP dataset repository.",
    )
    p.add_argument(
        "--maestro-dir",
        type=Path,
        default=Path("./datasets/maestro-v3.0.0"),
        help="Path to local MAESTRO v3.0.0 audio directory (16 kHz or 48 kHz).",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("./audio_to_midi_checkpoints"),
        help="Path to frozen audio-to-midi checkpoint directory.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v040",
        help="Directory to cache decoded audio transcriptions.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("scorer/results/milestone1"),
        help="Output directory for results.json, summary.md, and example MusicXML files.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "test"],
        help="MAESTRO splits to evaluate (default: held-out validation + test).",
    )
    p.add_argument(
        "--robust-only",
        action="store_true",
        help="Evaluate only pieces with robust_note_alignment == 1.0.",
    )
    p.add_argument(
        "--clean-only",
        action="store_true",
        help="Skip running the audio transcriber and evaluate clean performance MIDI only.",
    )
    p.add_argument(
        "--pedal-extend-threshold",
        type=float,
        default=None,
        help="Optional Rust decoder pedal_extend_threshold (default: None, matching the iOS app).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Audio window batch size for JAX inference (default: 4).",
    )
    p.add_argument(
        "--transcribe-workers",
        type=int,
        default=1,
        help="Parallel worker processes for pre-caching audio transcriptions (default: 1).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of pieces to evaluate (for quick smoke runs).",
    )
    p.add_argument(
        "--examples",
        type=int,
        default=5,
        help="Number of representative pieces to export as validated MusicXML files.",
    )
    p.add_argument(
        "--detect-repeats",
        action="store_true",
        default=False,
        help="Detect verbatim repeated sections and emit MusicXML repeat/volta notation.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run_evaluation(
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        output_dir=args.output_dir,
        checkpoint_dir=None if args.clean_only else args.checkpoint,
        cache_dir=args.cache_dir,
        maestro_splits=args.splits,
        require_audio=True,
        require_robust_alignment=args.robust_only,
        limit=args.limit,
        run_transcriber=not args.clean_only,
        pedal_extend_threshold=args.pedal_extend_threshold,
        batch_size=args.batch_size,
        transcribe_workers=args.transcribe_workers,
        export_examples_count=args.examples,
        detect_repeats=args.detect_repeats,
        verbose=True,
    )


if __name__ == "__main__":
    main()

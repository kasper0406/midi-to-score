#!/usr/bin/env python3
"""Score a solo-piano MIDI file to MusicXML 3.1 using the factored Flax NNX + Rust pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

from scorer.asap_loader import parse_performance_midi
from scorer.m2.beat_metre_nnx import load_beat_metre_checkpoint
from scorer.m2.eval_m2 import score_piece_m2
from scorer.m2.model1_long_nnx import load_model1_long_checkpoint
from scorer.m2.train_model1 import load_model1_checkpoint
from scorer.m2.train_model2 import load_model2_checkpoint
from scorer.musicxml import export_musicxml, validate_musicxml


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Convert a solo-piano performance MIDI file into engraved MusicXML 3.1."
    )
    p.add_argument("midi", type=Path, help="Input solo-piano MIDI file (.mid/.midi).")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output MusicXML path (default: <input_stem>.musicxml next to input).",
    )
    p.add_argument(
        "--model1-long-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional path to Model 1 Long (LongHorizonM1V14v2) checkpoint .pkl "
            f"(auto-uses {root / 'checkpoints' / 'model1_long_beat_tracker.pkl'} if omitted and present)."
        ),
    )
    p.add_argument(
        "--model1-ckpt",
        type=Path,
        default=root / "checkpoints" / "model1_beat_tracker.pkl",
        help="Path to Model 1 (DualDomainBeatTrackerNNXV13 or SymbolicBeatTrackerNNX) checkpoint .pkl.",
    )
    p.add_argument(
        "--model2-ckpt",
        type=Path,
        default=root / "checkpoints" / "model2_note_refiner.pkl",
        help="Path to Model 2 (TwoPassNoteRefinerNNX) checkpoint .pkl.",
    )
    p.add_argument(
        "--beat-metre-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional path to BeatMetreTransformerNNX checkpoint .pkl "
            f"(auto-uses {root / 'checkpoints' / 'beat_metre_transformer.pkl'} if omitted and present)."
        ),
    )
    p.add_argument(
        "--topk-rerank",
        type=int,
        default=1,
        help="Number of diverse beat/metre hypotheses to rerank with Model 2 (1 = primary + BeatMetre, default).",
    )
    p.add_argument(
        "--sustain-extended",
        action="store_true",
        help=(
            "Set when input MIDI note offsets already reflect sustain-pedal sounding duration "
            "(e.g. default output from audio-to-midi v0.4.0)."
        ),
    )
    p.add_argument("--title", type=str, default=None, help="Optional score title metadata.")
    p.add_argument("--composer", type=str, default="Unknown", help="Optional composer metadata.")
    p.add_argument(
        "--simplify",
        type=str,
        choices=("clean", "easy"),
        default=None,
        help="Optional non-destructive learner simplification mode ('clean' or 'easy').",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        help="Validate the exported MusicXML with partitura + music21 after writing.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    midi_path: Path = args.midi
    if not midi_path.is_file():
        raise FileNotFoundError(f"Input MIDI not found: {midi_path}")
    if not args.model1_ckpt.is_file():
        raise FileNotFoundError(
            f"Model 1 checkpoint not found: {args.model1_ckpt}\n"
            "Download and unpack MidiToScore_v1.0.0_checkpoints.tgz from GitHub Releases first."
        )
    if not args.model2_ckpt.is_file():
        raise FileNotFoundError(
            f"Model 2 checkpoint not found: {args.model2_ckpt}\n"
            "Download and unpack MidiToScore_v1.0.0_checkpoints.tgz from GitHub Releases first."
        )

    default_m1l_ckpt = Path(__file__).resolve().parent / "checkpoints" / "model1_long_beat_tracker.pkl"
    default_bm_ckpt = Path(__file__).resolve().parent / "checkpoints" / "beat_metre_transformer.pkl"
    if args.beat_metre_ckpt is not None:
        if not args.beat_metre_ckpt.is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {args.beat_metre_ckpt}")
        bm_ckpt_path: Optional[Path] = args.beat_metre_ckpt
    else:
        bm_ckpt_path = default_bm_ckpt if default_bm_ckpt.is_file() else None

    out_path = args.output if args.output is not None else midi_path.with_suffix(".musicxml")
    title = args.title if args.title is not None else midi_path.stem

    notes, pedals = parse_performance_midi(midi_path, use_sustain_extended=args.sustain_extended)
    model1, m1_extra = load_model1_checkpoint(args.model1_ckpt)
    is_v13 = int(getattr(getattr(model1, "config", None), "input_dim", 0) or 0) == 290
    if args.model1_long_ckpt is not None:
        if not args.model1_long_ckpt.is_file():
            raise FileNotFoundError(f"Model 1 Long checkpoint not found: {args.model1_long_ckpt}")
        if not is_v13:
            raise ValueError(
                f"--model1-long-ckpt requires a 290-channel DualDomainBeatTrackerNNXV13 checkpoint for "
                f"--model1-ckpt, got input_dim={getattr(getattr(model1, 'config', None), 'input_dim', None)}"
            )
        m1l_ckpt_path: Optional[Path] = args.model1_long_ckpt
    else:
        m1l_ckpt_path = default_m1l_ckpt if (is_v13 and default_m1l_ckpt.is_file()) else None
    model1_long, m1l_extra = (
        load_model1_long_checkpoint(m1l_ckpt_path) if m1l_ckpt_path is not None else (None, None)
    )
    model2, m2_extra = load_model2_checkpoint(args.model2_ckpt)
    beat_metre_model, bm_extra = (
        load_beat_metre_checkpoint(bm_ckpt_path) if bm_ckpt_path is not None else (None, None)
    )

    t0 = time.perf_counter()
    score_result, grid_v2 = score_piece_m2(
        notes,
        pedals,
        model1=model1,
        model1_extra=m1_extra,
        model1_long=model1_long,
        model1_long_extra=m1l_extra,
        model2=model2,
        model2_extra=m2_extra,
        beat_metre_model=beat_metre_model,
        beat_metre_extra=bm_extra,
        topk_rerank=args.topk_rerank,
        offset_semantics=1.0 if args.sustain_extended else 0.0,
        title=title,
        composer=args.composer,
        use_rust=True,
    )
    elapsed = time.perf_counter() - t0

    export_musicxml(
        score_result,
        out_path,
        simplify=args.simplify,
    )
    segs = ", ".join(
        f"{s.time_signature.label} (bars {s.start_bar}-{s.end_bar})" for s in grid_v2.metre_segments
    )
    print(
        f"Scored {len(notes)} notes ({len(pedals)} pedals) -> {out_path} in {elapsed:.2f}s\n"
        f"  Key: fifths={score_result.key_fifths:+d} ({score_result.key_mode}) | "
        f"Beats: {len(grid_v2.beats_sec)} | Bars: {len(grid_v2.downbeats_sec)} | "
        f"Metre: {segs}"
    )

    if args.validate:
        val = validate_musicxml(out_path)
        print(f"  Validation: valid={val['valid']} (partitura_notes={val['partitura_notes']})")
        if not val["valid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

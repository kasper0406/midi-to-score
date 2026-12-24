#!/usr/bin/env python3
"""Score a solo-piano MIDI file to MusicXML 3.1 using the factored Flax NNX + Rust pipeline."""

from __future__ import annotations

import argparse
import json
import sys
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
        default=None,
        help=(
            "Optional path to Model 1 (DualDomainBeatTrackerNNXV13 or SymbolicBeatTrackerNNX) checkpoint .pkl "
            f"(auto-uses standalone {root / 'checkpoints' / 'model1_long_beat_tracker.pkl'} for v1.2.0/v1.1.0, or "
            f"blends with {root / 'checkpoints' / 'model1_beat_tracker.pkl'} when both exist)."
        ),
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


def _detect_bundle_version(
    root: Path,
    *,
    m1l_path: Optional[Path] = None,
    bm_ckpt_path: Optional[Path] = None,
    m2_path: Optional[Path] = None,
) -> Optional[str]:
    """Read bundle version metadata (`v1.0.0`, `v1.1.0`, `v1.2.0`, or `v2.0.0`) if present."""
    candidates: list[Path] = []
    for ckpt in (m1l_path, bm_ckpt_path, m2_path):
        if ckpt is not None:
            resolved = ckpt.resolve()
            candidates.append(resolved.parent / "runtime_config.json")
            candidates.append(resolved.parent.parent / "runtime_config.json")
    candidates.extend([root / "runtime_config.json", root / "checkpoints" / "runtime_config.json"])
    seen: set[Path] = set()
    for cfg_cand in candidates:
        if cfg_cand in seen:
            continue
        seen.add(cfg_cand)
        if not cfg_cand.is_file():
            continue
        try:
            rc_meta = json.loads(cfg_cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rc_meta, dict):
            raw_bid = rc_meta.get("model_bundle_id") or rc_meta.get("model_version")
            if isinstance(raw_bid, str) and raw_bid in ("v1.0.0", "v1.1.0", "v1.2.0", "v2.0.0"):
                return raw_bid
    return None


def _resolve_checkpoint_paths(
    *,
    root: Path,
    model1_ckpt: Optional[Path],
    model1_long_ckpt: Optional[Path],
    model2_ckpt: Path,
    beat_metre_ckpt: Optional[Path],
) -> tuple[Optional[Path], Optional[Path], Path, Optional[Path]]:
    """Resolve Model 1 / Model 1 Long / Model 2 / BeatMetre paths (auto-detecting v1.2.0/v1.1.0 standalone vs v1.0.0 blend)."""
    if not model2_ckpt.is_file():
        raise FileNotFoundError(
            f"Model 2 checkpoint not found: {model2_ckpt}\n"
            "Download and unpack MidiToScore_v1.2.0_checkpoints.tgz from GitHub Releases first."
        )

    default_m1_ckpt = root / "checkpoints" / "model1_beat_tracker.pkl"
    default_m1l_ckpt = root / "checkpoints" / "model1_long_beat_tracker.pkl"
    default_bm_ckpt = root / "checkpoints" / "beat_metre_transformer.pkl"

    # Prefer bundle metadata (runtime_config.json) when auto-detecting so upgrading v1.2.0/v1.1.0 in place
    # over a v1.0.0 checkpoints/ dir never silently blends with a leftover model1_beat_tracker.pkl.
    bundle_standalone_long = False
    for cfg_cand in (root / "runtime_config.json", root / "checkpoints" / "runtime_config.json"):
        if not cfg_cand.is_file():
            continue
        try:
            rc_meta = json.loads(cfg_cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rc_meta, dict):
            m1_sec = rc_meta.get("model1") if isinstance(rc_meta.get("model1"), dict) else {}
            models_sec = rc_meta.get("models") if isinstance(rc_meta.get("models"), dict) else {}
            if (
                bool(m1_sec.get("model1_long_enabled"))
                and float(m1_sec.get("long_blend_weight", 0.0)) == 0.0
                and "model1_beat_tracker" not in models_sec
            ):
                bundle_standalone_long = True
                break

    if model1_ckpt is not None:
        if not model1_ckpt.is_file():
            raise FileNotFoundError(f"Model 1 checkpoint not found: {model1_ckpt}")
        if model1_long_ckpt is not None and not model1_long_ckpt.is_file():
            raise FileNotFoundError(f"Model 1 Long checkpoint not found: {model1_long_ckpt}")
        m1_path: Optional[Path] = model1_ckpt
        m1l_path: Optional[Path] = model1_long_ckpt
    elif model1_long_ckpt is not None:
        if not model1_long_ckpt.is_file():
            raise FileNotFoundError(f"Model 1 Long checkpoint not found: {model1_long_ckpt}")
        m1_path = None
        m1l_path = model1_long_ckpt
    elif default_m1l_ckpt.is_file() and bundle_standalone_long:
        if default_m1_ckpt.is_file():
            print(
                f"[score_midi] Ignoring leftover {default_m1_ckpt} because runtime_config.json "
                "selects standalone Model 1 Long (v1.2.0/v1.1.0). Pass --model1-ckpt explicitly to blend.",
                file=sys.stderr,
            )
        m1_path = None
        m1l_path = default_m1l_ckpt
    elif default_m1l_ckpt.is_file() and default_m1_ckpt.is_file():
        m1_path = default_m1_ckpt
        m1l_path = default_m1l_ckpt
    elif default_m1l_ckpt.is_file():
        m1_path = None
        m1l_path = default_m1l_ckpt
    elif default_m1_ckpt.is_file():
        m1_path = default_m1_ckpt
        m1l_path = None
    else:
        raise FileNotFoundError(
            f"No Model 1 checkpoint found in {root / 'checkpoints'} "
            "(expected model1_long_beat_tracker.pkl and/or model1_beat_tracker.pkl).\n"
            "Download and unpack MidiToScore_v1.2.0_checkpoints.tgz from GitHub Releases first."
        )

    if beat_metre_ckpt is not None:
        if not beat_metre_ckpt.is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
        bm_path: Optional[Path] = beat_metre_ckpt
    else:
        bm_path = default_bm_ckpt if default_bm_ckpt.is_file() else None

    return m1_path, m1l_path, model2_ckpt, bm_path


def main() -> None:
    root = Path(__file__).resolve().parent
    args = build_parser().parse_args()
    midi_path: Path = args.midi
    if not midi_path.is_file():
        raise FileNotFoundError(f"Input MIDI not found: {midi_path}")

    m1_path, m1l_path, m2_path, bm_ckpt_path = _resolve_checkpoint_paths(
        root=root,
        model1_ckpt=args.model1_ckpt,
        model1_long_ckpt=args.model1_long_ckpt,
        model2_ckpt=args.model2_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
    )
    bundle_version = _detect_bundle_version(
        root,
        m1l_path=m1l_path,
        bm_ckpt_path=bm_ckpt_path,
        m2_path=m2_path,
    )
    if bundle_version == "v2.0.0" and bm_ckpt_path is None:
        raise FileNotFoundError("v2.0.0 bundle requires beat_metre_transformer.pkl")

    out_path = args.output if args.output is not None else midi_path.with_suffix(".musicxml")
    title = args.title if args.title is not None else midi_path.stem

    notes, pedals = parse_performance_midi(midi_path, use_sustain_extended=args.sustain_extended)
    if m1_path is not None:
        model1, m1_extra = load_model1_checkpoint(m1_path)
        is_v13 = int(getattr(getattr(model1, "config", None), "input_dim", 0) or 0) == 290
        if args.model1_long_ckpt is not None and not is_v13:
            raise ValueError(
                f"--model1-long-ckpt requires a 290-channel DualDomainBeatTrackerNNXV13 checkpoint for "
                f"--model1-ckpt, got input_dim={getattr(getattr(model1, 'config', None), 'input_dim', None)}"
            )
        default_m1l_ckpt = root / "checkpoints" / "model1_long_beat_tracker.pkl"
        if m1l_path is None and is_v13 and default_m1l_ckpt.is_file():
            m1l_path = default_m1l_ckpt
        elif args.model1_long_ckpt is None and not is_v13:
            m1l_path = None
    else:
        model1, m1_extra = None, None
    model1_long, m1l_extra = (
        load_model1_long_checkpoint(m1l_path) if m1l_path is not None else (None, None)
    )
    model2, m2_extra = load_model2_checkpoint(m2_path)
    beat_metre_model, bm_extra = (
        load_beat_metre_checkpoint(bm_ckpt_path) if bm_ckpt_path is not None else (None, None)
    )

    eff_runtime_version: Optional[str] = None
    bm_num_phase = int(getattr(getattr(beat_metre_model, "config", None), "num_phase_classes", 0) or 0)
    if m1_path is None and m1l_path is not None and beat_metre_model is not None:
        if bundle_version == "v2.0.0" or bm_num_phase > 0:
            eff_runtime_version = "v2.0.0"
        elif bundle_version == "v1.2.0":
            eff_runtime_version = "v1.2.0"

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
        require_native_session=(eff_runtime_version == "v2.0.0"),
        runtime_version=eff_runtime_version,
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

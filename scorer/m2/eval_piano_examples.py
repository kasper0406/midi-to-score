"""Run audio-to-midi (v0.5.0 --finger-release or acoustic) + Milestone 2 scorer on real piano audio recordings."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Sequence

from ..musicxml import export_musicxml, validate_musicxml
from ..transcribe import AudioTranscriber, load_cached_transcription, save_cached_transcription
from .beat_metre_nnx import load_beat_metre_checkpoint
from .eval_m2 import score_piece_m2
from .train_model1 import load_model1_checkpoint
from .train_model2 import load_model2_checkpoint

DEFAULT_AUDIO_EXTS = (".aac", ".m4a", ".mp3", ".wav", ".aif", ".aiff", ".flac")


def transcribe_or_load_audio(
    transcriber: AudioTranscriber,
    audio_path: Path,
    cache_dir: Path,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in audio_path.stem)
    cpath = cache_dir / f"{slug}.json"
    if cpath.is_file():
        notes, pedals, meta = load_cached_transcription(cpath)
        return notes, pedals, meta

    import subprocess
    import tempfile
    import numpy as np
    import soundfile as sf

    # Decode any audio format (aac/m4a/mp3/aif) to 16 kHz stereo WAV via ffmpeg so audio-to-midi matches iOS
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "2", "-f", "wav", tmp.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, sr = sf.read(tmp.name, dtype="float32", always_2d=True)
        audio = np.ascontiguousarray(data.T[:2], dtype=np.float32)

    notes, pedals, elapsed, _valid = transcriber.transcribe_audio_array(audio, int(sr))
    meta = {
        "piece_id": slug,
        "checkpoint": str(transcriber.checkpoint_dir),
        "checkpoint_step": int(transcriber.checkpoint_step),
        "finger_release": bool(transcriber.finger_release),
        "offset_semantics": float(transcriber.offset_semantics),
        "audio_sec": round(audio.shape[1] / float(sr), 2),
        "inference_sec": round(elapsed, 2),
    }
    save_cached_transcription(cpath, notes, pedals, meta)
    return notes, pedals, meta


def run_piano_examples(
    *,
    examples_dir: Path,
    model1_ckpt: Path,
    model2_ckpt: Optional[Path],
    beat_metre_ckpt: Optional[Path] = None,
    topk_rerank: int = 1,
    a2m_ckpt_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    finger_release: bool = True,
    detect_repeats: bool = False,
    filenames: Optional[Sequence[str]] = None,
) -> List[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model1, m1_extra = load_model1_checkpoint(model1_ckpt)
    model2 = None
    if model2_ckpt is not None:
        if not Path(model2_ckpt).is_file():
            raise FileNotFoundError(f"Model 2 checkpoint not found: {model2_ckpt}")
        model2 = load_model2_checkpoint(model2_ckpt)[0]
    beat_metre_model = None
    if beat_metre_ckpt is not None:
        if not Path(beat_metre_ckpt).is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
        beat_metre_model = load_beat_metre_checkpoint(beat_metre_ckpt)[0]
    transcriber = AudioTranscriber(
        a2m_ckpt_dir,
        cache_dir=cache_dir,
        pedal_extend_threshold=None,
        decoder="rust",
        batch_size=1,
        finger_release=finger_release,
    )
    offset_sem = transcriber.offset_semantics
    composer_tag = "Real Recording (v0.5.0 finger-release -> M2)" if finger_release else "Real Recording (a2m acoustic -> M2)"

    if filenames:
        audio_files = [examples_dir / fn for fn in filenames if (examples_dir / fn).is_file()]
    else:
        audio_files = sorted(
            p for p in examples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in DEFAULT_AUDIO_EXTS
        )

    reports: List[dict] = []
    for ap in audio_files:
        t0 = time.perf_counter()
        notes, pedals, _ = transcribe_or_load_audio(transcriber, ap, cache_dir)
        t_tx = time.perf_counter() - t0

        t1 = time.perf_counter()
        res, grid_v2 = score_piece_m2(
            notes,
            pedals,
            model1=model1,
            model1_extra=m1_extra,
            model2=model2,
            beat_metre_model=beat_metre_model,
            topk_rerank=topk_rerank,
            offset_semantics=offset_sem,
            title=ap.stem,
            composer=composer_tag,
        )
        t_sc = time.perf_counter() - t1

        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in ap.stem)
        xml_path = output_dir / f"{slug}_m2.musicxml"
        export_musicxml(res, xml_path, detect_repeats=detect_repeats)
        val = validate_musicxml(xml_path)

        segs = [
            {
                "bars": [s.start_bar, s.end_bar],
                "grouping": s.pulse_grouping_label,
                "ts": s.time_signature.label,
                "margin": round(s.ts_margin, 3),
            }
            for s in grid_v2.metre_segments
        ]
        rec = {
            "file": ap.name,
            "finger_release": bool(finger_release),
            "offset_semantics": float(offset_sem),
            "num_notes": len(notes),
            "num_pedals": len(pedals),
            "num_beats": len(grid_v2.beats_sec),
            "num_bars": len(grid_v2.downbeat_indices),
            "tempo_bpm_median": round(grid_v2.tempo_bpm_median, 1),
            "primary_ts": grid_v2.time_signature.label,
            "key_fifths": res.key_fifths,
            "key_mode": res.key_mode,
            "metre_segments": segs,
            "transcribe_sec": round(t_tx, 2),
            "score_sec": round(t_sc, 2),
            "musicxml": str(xml_path),
            "validation": val,
        }
        reports.append(rec)
        print(
            f"  {ap.name:48s} | notes={len(notes):4d} beats={len(grid_v2.beats_sec):4d} bars={len(grid_v2.downbeat_indices):3d} "
            f"bpm={grid_v2.tempo_bpm_median:5.1f} ts={grid_v2.time_signature.label:5s} key={res.key_fifths:+d}({res.key_mode}) "
            f"valid={val.get('valid')} (tx={t_tx:.2f}s sc={t_sc:.2f}s)",
            flush=True,
        )

    (output_dir / "piano_examples_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Score real piano audio recordings with audio-to-midi v0.5.0 + Milestone 2.")
    p.add_argument("--examples-dir", type=Path, default=Path("./piano-examples"))
    p.add_argument("--model1-ckpt", type=Path, required=True)
    p.add_argument("--model2-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None)
    p.add_argument("--topk-rerank", type=int, default=1)
    p.add_argument("--a2m-ckpt", "--v040-ckpt", dest="a2m_ckpt", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--no-finger-release", action="store_true", help="Use acoustic sustain-extended decoding instead of v0.5.0 --finger-release.")
    p.add_argument("--detect-repeats", action="store_true", help="Enable opt-in repeat/volta folding during MusicXML export.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/piano_examples_v050"))
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "piano_examples_v050_fr")
    args = p.parse_args()

    run_piano_examples(
        examples_dir=args.examples_dir,
        model1_ckpt=args.model1_ckpt,
        model2_ckpt=args.model2_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
        topk_rerank=args.topk_rerank,
        a2m_ckpt_dir=args.a2m_ckpt,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        finger_release=not args.no_finger_release,
        detect_repeats=args.detect_repeats,
    )


if __name__ == "__main__":
    main()

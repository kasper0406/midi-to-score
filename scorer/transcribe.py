"""Real audio-to-midi transcriber runner and disk cache for Milestone 1 & 2 evaluation.

Runs frozen audio-to-midi JAX checkpoints (v0.4.0 acoustic or v0.5.0 with calibrated
playable `--finger-release` key-up durations) via the compiled Rust decoder
(`modelutil.decode_factored_events_rust`) and caches decoded notes + pedals on disk.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .asap_loader import AsapPiece, load_asap_audio_slice
from .types import NoteEvent, PedalInterval

# Ensure repo root is importable when running `python -m scorer...`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _resolve_checkpoint_step(checkpoint_dir: Path) -> int:
    """Resolve the numeric Orbax checkpoint step directory so cache keys pin the exact weights."""
    ckpt = Path(checkpoint_dir).resolve()
    if ckpt.is_dir():
        steps = [int(p.name) for p in ckpt.iterdir() if p.is_dir() and p.name.isdigit()]
        if steps:
            return max(steps)
    return -1


def _cache_key(
    piece_id: str,
    checkpoint_dir: Path,
    checkpoint_step: int,
    pedal_extend_threshold: Optional[float],
    decoder: str,
    finger_release: bool = False,
) -> str:
    raw = (
        f"{piece_id}|{Path(checkpoint_dir).resolve()}|step={checkpoint_step}|"
        f"pe={pedal_extend_threshold}|dec={decoder}"
    )
    if finger_release:
        raw += "|fr=1"
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    safe = piece_id.replace("/", "__").replace(".mid", "")
    return f"{safe}__{h}.json"


def load_cached_transcription(cache_path: Path) -> Tuple[List[NoteEvent], List[PedalInterval], dict]:
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    notes = [
        NoteEvent(
            onset_sec=float(n["onset_sec"]),
            offset_sec=float(n["offset_sec"]),
            pitch=int(n["pitch"]),
            velocity=int(n["velocity"]),
            note_id=str(n["note_id"]),
        )
        for n in data["notes"]
    ]
    pedals = [
        PedalInterval(
            onset_sec=float(p["onset_sec"]),
            offset_sec=float(p["offset_sec"]),
            value=float(p.get("value", 1.0)),
        )
        for p in data["pedals"]
    ]
    return notes, pedals, data.get("meta", {})


def save_cached_transcription(
    cache_path: Path,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    meta: dict,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "notes": [
            {
                "onset_sec": round(n.onset_sec, 6),
                "offset_sec": round(n.offset_sec, 6),
                "pitch": int(n.pitch),
                "velocity": int(n.velocity),
                "note_id": n.note_id,
            }
            for n in notes
        ],
        "pedals": [
            {
                "onset_sec": round(p.onset_sec, 6),
                "offset_sec": round(p.offset_sec, 6),
                "value": round(p.value, 4),
            }
            for p in pedals
        ],
    }
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(cache_path)


class AudioTranscriber:
    """Lazy-loading wrapper around the frozen audio-to-midi JAX model + Rust decoder."""

    def __init__(
        self,
        checkpoint_dir: Path,
        *,
        cache_dir: Optional[Path] = None,
        pedal_extend_threshold: Optional[float] = None,
        decoder: str = "rust",
        batch_size: int = 4,
        overlap: float = 0.5,
        finger_release: bool = False,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.checkpoint_step = _resolve_checkpoint_step(self.checkpoint_dir)
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self.pedal_extend_threshold = pedal_extend_threshold
        self.decoder = decoder
        self.batch_size = int(batch_size)
        self.overlap = float(overlap)
        self.finger_release = bool(finger_release)
        self._model = None
        self._state = None
        self._sample_rate = 16000
        self._decode_config = None

    @property
    def offset_semantics(self) -> float:
        """0.0 for key-held finger-release durations (v0.5.0); 1.0 for acoustic sustain-extended."""
        return 0.0 if self.finger_release else 1.0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from infer import get_model_sample_rate, load_newest_checkpoint
        from labels import DecodeConfig

        resolved_step = _resolve_checkpoint_step(self.checkpoint_dir)
        if self.checkpoint_step >= 0 and resolved_step != self.checkpoint_step:
            raise RuntimeError(
                f"Checkpoint directory {self.checkpoint_dir} changed step from "
                f"{self.checkpoint_step} to {resolved_step} before model load."
            )
        self.checkpoint_step = resolved_step

        self._model, self._state = load_newest_checkpoint(
            self.checkpoint_dir,
            model_replication=False,
        )
        self._sample_rate = get_model_sample_rate(self._model)
        if self.finger_release:
            from infer import require_finger_release_head
            from labels import FINGER_RELEASE_DECODE_CONFIG

            require_finger_release_head(self._model)
            self._decode_config = FINGER_RELEASE_DECODE_CONFIG
        else:
            self._decode_config = DecodeConfig(
                pedal_extend_threshold=self.pedal_extend_threshold,
            )

    def cache_path_for(self, piece_id: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / _cache_key(
            piece_id,
            self.checkpoint_dir,
            self.checkpoint_step,
            self.pedal_extend_threshold,
            self.decoder,
            finger_release=self.finger_release,
        )

    def transcribe_audio_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> Tuple[List[NoteEvent], List[PedalInterval], float, int]:
        """Transcribe an in-memory mono/stereo audio array into `(notes, pedals, elapsed_sec, valid_samples)`."""
        self._ensure_loaded()
        from evaluate import decode_audio_array, decode_packed_with_backend, predict_stitched_audio_array
        from infer import predict_and_stitch as infer_predict_and_stitch

        t0 = time.perf_counter()
        if self.finger_release:
            from labels import build_finger_release_packed_probs

            def _predict_fr(
                model,
                state,
                samples,
                window_duration,
                *,
                overlap: float = 0.5,
                valid_samples: Optional[int] = None,
                sample_rate: Optional[int] = None,
                batch_size: int = 1,
            ):
                return infer_predict_and_stitch(
                    model,
                    state,
                    samples,
                    window_duration,
                    overlap=overlap,
                    valid_samples=valid_samples,
                    sample_rate=sample_rate,
                    batch_size=batch_size,
                    include_finger_release=True,
                )

            stitched_probs_np, dpf, valid_samples = predict_stitched_audio_array(
                self._model,
                self._state,
                audio,
                sample_rate=int(sample_rate),
                overlap=self.overlap,
                batch_size=self.batch_size,
                predict_fn=_predict_fr,
            )
            remapped = build_finger_release_packed_probs(stitched_probs_np)
            decoded = decode_packed_with_backend(
                remapped,
                duration_per_frame=dpf,
                config=self._decode_config,
                decoder=self.decoder,
            )
        else:
            decoded, _dpf, valid_samples = decode_audio_array(
                self._model,
                self._state,
                audio,
                sample_rate=int(sample_rate),
                overlap=self.overlap,
                batch_size=self.batch_size,
                decode_config=self._decode_config,
                decoder=self.decoder,
                predict_fn=infer_predict_and_stitch,
            )
        elapsed = time.perf_counter() - t0

        notes = [
            NoteEvent(
                onset_sec=float(n.onset_sec),
                offset_sec=float(n.offset_sec),
                pitch=int(n.midi_key),
                velocity=int(n.midi_velocity),
                note_id=f"t{i}",
            )
            for i, n in enumerate(decoded.notes)
        ]
        notes.sort(key=lambda x: (x.onset_sec, x.pitch, x.note_id))

        pedals = [
            PedalInterval(
                onset_sec=float(p.onset_sec),
                offset_sec=float(p.offset_sec),
                value=float(p.value),
            )
            for p in decoded.pedals
        ]
        return notes, pedals, elapsed, int(valid_samples)

    def transcribe_piece(
        self,
        piece: AsapPiece,
        *,
        force: bool = False,
    ) -> Tuple[List[NoteEvent], List[PedalInterval], dict]:
        """Transcribe one (n)ASAP piece from its MAESTRO audio slice (or load from disk cache)."""
        cpath = self.cache_path_for(piece.piece_id)
        if cpath is not None and cpath.is_file() and not force:
            return load_cached_transcription(cpath)

        self._ensure_loaded()
        audio, sr = load_asap_audio_slice(piece, target_sr=self._sample_rate)
        notes, pedals, elapsed, valid_samples = self.transcribe_audio_array(audio, sr)

        meta = {
            "piece_id": piece.piece_id,
            "checkpoint": str(self.checkpoint_dir),
            "checkpoint_step": int(self.checkpoint_step),
            "decoder": self.decoder,
            "finger_release": bool(self.finger_release),
            "offset_semantics": float(self.offset_semantics),
            "decode_config": asdict(self._decode_config),
            "sample_rate": int(sr),
            "audio_sec": round(float(valid_samples) / float(sr), 3),
            "inference_sec": round(elapsed, 3),
            "num_notes": len(notes),
            "num_pedals": len(pedals),
        }

        if cpath is not None:
            save_cached_transcription(cpath, notes, pedals, meta)
        return notes, pedals, meta


def _precache_worker(worker_args: tuple) -> List[Tuple[str, float, int]]:
    """Subprocess worker that loads the model once and transcribes an assigned shard of entries."""
    (
        worker_id,
        entries_shard,
        asap_dir,
        maestro_dir,
        checkpoint_dir,
        cache_dir,
        pedal_extend_threshold,
        batch_size,
        finger_release,
    ) = worker_args
    from .asap_loader import load_annotations_json, load_asap_piece

    anns = load_annotations_json(asap_dir)
    tr = AudioTranscriber(
        checkpoint_dir,
        cache_dir=cache_dir,
        pedal_extend_threshold=pedal_extend_threshold,
        decoder="rust",
        batch_size=batch_size,
        finger_release=finger_release,
    )
    done: List[Tuple[str, float, int]] = []
    for idx, entry in enumerate(entries_shard, start=1):
        cpath = tr.cache_path_for(entry.piece_id)
        if cpath is not None and cpath.is_file():
            done.append((entry.piece_id, 0.0, -1))
            continue
        piece = load_asap_piece(
            entry, asap_dir, maestro_dir, annotations=anns, load_score_alignment=False
        )
        notes, _pedals, meta = tr.transcribe_piece(piece)
        done.append((entry.piece_id, float(meta["inference_sec"]), len(notes)))
        if idx % 5 == 0 or idx == len(entries_shard):
            print(
                f"[worker {worker_id}] {idx}/{len(entries_shard)} cached {entry.piece_id} "
                f"({meta['audio_sec']}s audio in {meta['inference_sec']}s, {len(notes)} notes)",
                flush=True,
            )
    return done


def precache_entries(
    entries: Sequence,
    *,
    asap_dir: Path,
    maestro_dir: Path,
    checkpoint_dir: Path,
    cache_dir: Path,
    pedal_extend_threshold: Optional[float] = None,
    batch_size: int = 4,
    num_workers: int = 1,
    finger_release: bool = False,
) -> int:
    """Transcribe and cache a list of AsapEntry objects using 1 or more worker processes."""
    import multiprocessing

    # Filter out already-cached entries first so we don't spawn idle workers
    probe = AudioTranscriber(
        checkpoint_dir,
        cache_dir=cache_dir,
        pedal_extend_threshold=pedal_extend_threshold,
        decoder="rust",
        batch_size=batch_size,
        finger_release=finger_release,
    )
    pending = [
        e for e in entries
        if not (probe.cache_path_for(e.piece_id) and probe.cache_path_for(e.piece_id).is_file())
    ]
    if not pending:
        return 0

    w = max(1, min(int(num_workers), len(pending)))
    if w == 1:
        _precache_worker(
            (0, list(pending), asap_dir, maestro_dir, checkpoint_dir, cache_dir, pedal_extend_threshold, batch_size, finger_release)
        )
        return len(pending)

    # Round-robin shard by index to balance piece durations across workers
    shards: List[list] = [[] for _ in range(w)]
    for i, e in enumerate(pending):
        shards[i % w].append(e)

    ctx = multiprocessing.get_context("spawn")
    tasks = [
        (wid, shard, asap_dir, maestro_dir, checkpoint_dir, cache_dir, pedal_extend_threshold, batch_size, finger_release)
        for wid, shard in enumerate(shards)
    ]
    with ctx.Pool(processes=w) as pool:
        pool.map(_precache_worker, tasks)
    return len(pending)


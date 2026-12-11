"""Piece-level loader for (n)ASAP scores, performances, alignments, and MAESTRO audio slices."""

from __future__ import annotations

import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mido
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .types import AsapPiece, NoteEvent, PedalInterval, ScoreNoteRef, TimeSignature

# ASAP initialize_dataset.py pads 0.5 s of leading silence whenever a MAESTRO cut has start > 0.
ASAP_CUT_LEADING_PADDING_SEC: float = 0.5
SUSTAIN_PEDAL_CC: int = 64
SUSTAIN_PEDAL_ON_VALUE: int = 64

# Fixed, musically interpretable tempo-steadiness thresholds on IQR(IBI) / median(IBI).
METRONOMIC_MAX_IQR_RATIO: float = 0.10
RUBATO_MIN_IQR_RATIO: float = 0.20


@dataclass(frozen=True)
class AsapEntry:
    """Lightweight metadata row from (n)ASAP metadata.csv."""

    piece_id: str  # midi_performance relative path
    composer: str
    title: str
    folder: str
    xml_score: str
    midi_score: str
    midi_performance: str
    performance_annotations: str
    note_alignments: str
    maestro_audio_rel: Optional[str]
    maestro_midi_rel: Optional[str]
    maestro_split: Optional[str]
    audio_start_sec: Optional[float]
    audio_end_sec: Optional[float]
    robust_note_alignment: bool
    score_and_performance_aligned: bool


def _parse_optional_float(val: str) -> Optional[float]:
    val = (val or "").strip()
    if not val:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _load_maestro_splits(maestro_dir: Optional[Path]) -> Dict[str, str]:
    """Load MAESTRO v3.0.0 filename -> split mapping if available."""
    if maestro_dir is None:
        return {}
    maestro_dir = Path(maestro_dir)
    candidates = [
        maestro_dir / "maestro-v3.0.0.csv",
        maestro_dir.parent / "maestro-v3.0.0" / "maestro-v3.0.0.csv",
    ]
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        return {}
    splits: Dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"].strip()
            splits[row["audio_filename"].strip()] = sp
            splits[row["midi_filename"].strip()] = sp
    return splits


def load_annotations_json(asap_dir: Path) -> Dict[str, dict]:
    with (Path(asap_dir) / "asap_annotations.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def list_asap_entries(
    asap_dir: Path,
    maestro_dir: Optional[Path] = None,
    *,
    annotations: Optional[Dict[str, dict]] = None,
    maestro_splits: Optional[Sequence[str]] = None,
    require_audio: bool = False,
    require_robust_alignment: bool = False,
    require_beat_aligned: bool = False,
    limit: Optional[int] = None,
) -> List[AsapEntry]:
    """List (n)ASAP performance entries with optional filtering."""
    asap_dir = Path(asap_dir)
    anns = annotations if annotations is not None else load_annotations_json(asap_dir)
    split_map = _load_maestro_splits(maestro_dir)
    allowed_splits = set(maestro_splits) if maestro_splits is not None else None

    entries: List[AsapEntry] = []
    with (asap_dir / "metadata.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            piece_id = row["midi_performance"].strip()
            ann = anns.get(piece_id, {})
            raw_maestro_audio = row.get("maestro_audio_performance", "").strip()
            maestro_audio_rel = (
                raw_maestro_audio.replace("{maestro}/", "") if raw_maestro_audio else None
            )
            raw_maestro_midi = row.get("maestro_midi_performance", "").strip()
            maestro_midi_rel = (
                raw_maestro_midi.replace("{maestro}/", "") if raw_maestro_midi else None
            )
            split = split_map.get(maestro_audio_rel) if maestro_audio_rel else None
            robust = row.get("robust_note_alignment", "").strip() in ("1", "1.0", "True", "true")
            aligned = bool(ann.get("score_and_performance_aligned", False))

            if require_audio:
                if not maestro_audio_rel:
                    continue
                if maestro_dir is not None and not (Path(maestro_dir) / maestro_audio_rel).is_file():
                    continue
            if allowed_splits is not None and split not in allowed_splits:
                continue
            if require_robust_alignment and not robust:
                continue
            if require_beat_aligned and not aligned:
                continue

            entries.append(
                AsapEntry(
                    piece_id=piece_id,
                    composer=row["composer"].strip(),
                    title=row["title"].strip(),
                    folder=row["folder"].strip(),
                    xml_score=row["xml_score"].strip(),
                    midi_score=row["midi_score"].strip(),
                    midi_performance=piece_id,
                    performance_annotations=row["performance_annotations"].strip(),
                    note_alignments=row.get("note_alignments", "").strip(),
                    maestro_audio_rel=maestro_audio_rel,
                    maestro_midi_rel=maestro_midi_rel,
                    maestro_split=split,
                    audio_start_sec=_parse_optional_float(row.get("start", "")),
                    audio_end_sec=_parse_optional_float(row.get("end", "")),
                    robust_note_alignment=robust,
                    score_and_performance_aligned=aligned,
                )
            )
            if limit is not None and len(entries) >= limit:
                break
    return entries


def parse_midi_pedals(midi_path: Path) -> List[PedalInterval]:
    """Extract sustain pedal (CC64 >= 64) hold intervals in continuous seconds from a MIDI file."""
    mf = mido.MidiFile(str(midi_path))
    t = 0.0
    pedal_on_time: Optional[float] = None
    pedal_max_val: int = 0
    intervals: List[PedalInterval] = []
    for msg in mf:
        t += msg.time
        if msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
            if msg.value >= SUSTAIN_PEDAL_ON_VALUE:
                if pedal_on_time is None:
                    pedal_on_time = t
                    pedal_max_val = int(msg.value)
                else:
                    pedal_max_val = max(pedal_max_val, int(msg.value))
            else:
                if pedal_on_time is not None:
                    if t > pedal_on_time:
                        intervals.append(
                            PedalInterval(
                                onset_sec=float(pedal_on_time),
                                offset_sec=float(t),
                                value=float(pedal_max_val) / 127.0,
                            )
                        )
                    pedal_on_time = None
                    pedal_max_val = 0
    if pedal_on_time is not None and t > pedal_on_time:
        intervals.append(
            PedalInterval(
                onset_sec=float(pedal_on_time),
                offset_sec=float(t),
                value=float(pedal_max_val) / 127.0,
            )
        )
    return intervals


def parse_performance_midi(
    midi_path: Path,
    *,
    use_sustain_extended: bool = False,
) -> Tuple[List[NoteEvent], List[PedalInterval]]:
    """Parse performance MIDI preserving Partitura's exact midi_id ('n0', 'n1', ...) and raw key-held offsets."""
    import partitura as pt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perf = pt.load_performance_midi(str(midi_path))

    notes: List[NoteEvent] = []
    for pp in perf.performedparts:
        for n in pp.notes:
            onset = float(n["note_on"])
            offset = float(n["sound_off"] if use_sustain_extended else n["note_off"])
            if offset <= onset:
                offset = onset + 0.02
            pitch = int(n["midi_pitch"])
            if not (21 <= pitch <= 108):
                continue
            vel = max(1, min(127, int(n.get("velocity", 64))))
            notes.append(
                NoteEvent(
                    onset_sec=onset,
                    offset_sec=offset,
                    pitch=pitch,
                    velocity=vel,
                    note_id=str(n["id"]),
                )
            )
    notes.sort(key=lambda x: (x.onset_sec, x.pitch, x.note_id))
    pedals = parse_midi_pedals(midi_path)
    return notes, pedals


def compute_tempo_steadiness(beats_sec: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return (ibi_median_sec, ibi_cv, ibi_iqr_ratio, local_tempo_jitter) from ground-truth beats."""
    if len(beats_sec) < 3:
        return 0.5, 0.0, 0.0, 0.0
    beats = np.asarray(beats_sec, dtype=np.float64)
    ibis = np.diff(beats)
    ibis = ibis[ibis > 1e-4]
    if len(ibis) < 2:
        return 0.5, 0.0, 0.0, 0.0
    med = float(np.median(ibis))
    mean = float(np.mean(ibis))
    cv = float(np.std(ibis) / mean) if mean > 0 else 0.0
    q25, q75 = np.percentile(ibis, [25.0, 75.0])
    iqr_ratio = float((q75 - q25) / med) if med > 0 else 0.0
    log_diffs = np.abs(np.diff(np.log(ibis)))
    local_jitter = float(np.median(log_diffs)) if len(log_diffs) else 0.0
    return med, cv, iqr_ratio, local_jitter


def tempo_steadiness_bucket(ibi_iqr_ratio: float) -> str:
    """Categorize a piece into metronomic / moderate / rubato by IBI IQR ratio."""
    if ibi_iqr_ratio < METRONOMIC_MAX_IQR_RATIO:
        return "metronomic"
    if ibi_iqr_ratio >= RUBATO_MIN_IQR_RATIO:
        return "rubato"
    return "moderate"


def _load_score_notes_and_alignment(
    xml_path: Path,
    alignment_path: Path,
) -> Tuple[Dict[str, ScoreNoteRef], Dict[str, str], Dict[str, str]]:
    """Load unfolded MusicXML score notes and (n)ASAP note_alignment.tsv mappings."""
    import partitura as pt

    score_notes: Dict[str, ScoreNoteRef] = {}
    perf_to_score: Dict[str, str] = {}
    score_to_perf: Dict[str, str] = {}

    if not xml_path.is_file() or not alignment_path.is_file():
        return score_notes, perf_to_score, score_to_perf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = pt.load_score(str(xml_path))
        part = pt.score.merge_parts(score)
        unfolded = pt.score.unfold_part_maximal(part)
        sa = unfolded.note_array(
            include_pitch_spelling=True,
            include_metrical_position=True,
            include_staff=True,
        )
        alignment = pt.io.importparangonada.load_alignment_from_ASAP(str(alignment_path))

    for row in sa:
        sid = str(row["id"])
        staff_val = int(row["staff"]) if int(row["staff"]) in (1, 2) else (1 if int(row["pitch"]) >= 60 else 2)
        score_notes[sid] = ScoreNoteRef(
            score_id=sid,
            pitch=int(row["pitch"]),
            onset_beat=float(row["onset_beat"]),
            duration_beat=float(row["duration_beat"]),
            onset_quarter=float(row["onset_quarter"]),
            duration_quarter=float(row["duration_quarter"]),
            staff=staff_val,
            voice=int(row["voice"]),
            step=str(row["step"]),
            alter=int(row["alter"]),
            octave=int(row["octave"]),
            is_downbeat=bool(int(row["is_downbeat"])),
        )

    for item in alignment:
        if item.get("label") != "match":
            continue
        sid = str(item.get("score_id", ""))
        pid = str(item.get("performance_id", ""))
        if sid in score_notes and pid:
            perf_to_score[pid] = sid
            score_to_perf[sid] = pid

    score_notes = _attach_xml_ottava_labels(score_notes, xml_path)
    return score_notes, perf_to_score, score_to_perf


def _attach_xml_ottava_labels(
    score_notes: Dict[str, ScoreNoteRef],
    xml_path: Path,
) -> Dict[str, ScoreNoteRef]:
    """Attach verified XML ottava labels (`ottava_shift`, `ottava_mask`), falling back to masked 0."""
    if not score_notes or not xml_path.is_file():
        return score_notes
    try:
        from scorer.m2.ottava_labels import attach_ottava_to_asap_score_notes

        return attach_ottava_to_asap_score_notes(score_notes, xml_path)
    except Exception:
        return score_notes


# Simple process-local cache of unfolded MusicXML score_notes keyed by xml_path
_SCORE_CACHE: Dict[Path, Dict[str, ScoreNoteRef]] = {}


def _load_score_notes_cached(xml_path: Path) -> Dict[str, ScoreNoteRef]:
    if xml_path in _SCORE_CACHE:
        return _SCORE_CACHE[xml_path]
    import partitura as pt

    score_notes: Dict[str, ScoreNoteRef] = {}
    if not xml_path.is_file():
        return score_notes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = pt.load_score(str(xml_path))
        part = pt.score.merge_parts(score)
        unfolded = pt.score.unfold_part_maximal(part)
        sa = unfolded.note_array(
            include_pitch_spelling=True,
            include_metrical_position=True,
            include_staff=True,
        )
    for row in sa:
        sid = str(row["id"])
        staff_raw = int(row["staff"])
        staff_val = staff_raw if staff_raw in (1, 2) else (1 if int(row["pitch"]) >= 60 else 2)
        score_notes[sid] = ScoreNoteRef(
            score_id=sid,
            pitch=int(row["pitch"]),
            onset_beat=float(row["onset_beat"]),
            duration_beat=float(row["duration_beat"]),
            onset_quarter=float(row["onset_quarter"]),
            duration_quarter=float(row["duration_quarter"]),
            staff=staff_val,
            voice=int(row["voice"]),
            step=str(row["step"]),
            alter=int(row["alter"]),
            octave=int(row["octave"]),
            is_downbeat=bool(int(row["is_downbeat"])),
        )
    score_notes = _attach_xml_ottava_labels(score_notes, xml_path)
    _SCORE_CACHE[xml_path] = score_notes
    return score_notes


def _infer_cut_padding_sec(
    asap_notes: Sequence[NoteEvent],
    maestro_midi_path: Optional[Path],
    audio_start_sec: Optional[float],
) -> float:
    """Determine exact leading silence padding for a cut MAESTRO slice.

    Standard ASAP cuts (`initialize_dataset.py`) prepend 0.5 s of silence when `start > 0`,
    but a small subset of legacy ASAP pieces (e.g. Bach/Fugue/bwv_883/*) have different
    leading offsets (1.1–1.8 s). When the source MAESTRO MIDI is available, match the first
    ASAP note onset to the first matching pitch near `audio_start_sec` in MAESTRO MIDI.
    """
    if audio_start_sec is None or audio_start_sec <= 0.0:
        return 0.0
    default_pad = min(ASAP_CUT_LEADING_PADDING_SEC, audio_start_sec)
    if not asap_notes or maestro_midi_path is None or not maestro_midi_path.is_file():
        return default_pad

    first_asap = asap_notes[0]
    # Fast path: standard ASAP cut puts first note right around 0.5 s (or already matches default_pad)
    if abs(first_asap.onset_sec - default_pad) <= 0.08:
        return default_pad

    try:
        mf = mido.MidiFile(str(maestro_midi_path))
        t = 0.0
        for msg in mf:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and t >= audio_start_sec - 0.5:
                if msg.note == first_asap.pitch:
                    pad = first_asap.onset_sec - (t - audio_start_sec)
                    if 0.0 <= pad <= 5.0:
                        return float(pad)
                if t > audio_start_sec + 5.0:
                    break
    except Exception:
        pass
    return default_pad


def load_asap_piece(
    entry: AsapEntry,
    asap_dir: Path,
    maestro_dir: Optional[Path] = None,
    *,
    annotations: Optional[Dict[str, dict]] = None,
    load_score_alignment: bool = True,
    use_sustain_extended_midi: bool = False,
) -> AsapPiece:
    """Load one complete (n)ASAP piece with performance notes, pedal, annotations, and score alignment."""
    asap_dir = Path(asap_dir)
    anns = annotations if annotations is not None else load_annotations_json(asap_dir)
    ann = anns[entry.piece_id]

    perf_midi_path = asap_dir / entry.midi_performance
    notes, pedals = parse_performance_midi(
        perf_midi_path, use_sustain_extended=use_sustain_extended_midi
    )

    beats_sec = [float(b) for b in ann.get("performance_beats", [])]
    downbeats_sec = [float(d) for d in ann.get("performance_downbeats", [])]
    beat_types_dict = ann.get("performance_beats_type", {})
    # Match beat_types by stringified timestamp key (exact or nearest key in dict)
    beat_types: List[str] = []
    if beat_types_dict:
        bt_items = sorted((float(k), str(v)) for k, v in beat_types_dict.items())
        bt_times = np.array([k for k, _ in bt_items], dtype=np.float64)
        for b in beats_sec:
            idx = int(np.argmin(np.abs(bt_times - b)))
            beat_types.append(bt_items[idx][1] if abs(bt_times[idx] - b) < 1e-3 else "b")
    else:
        db_set = set(round(d, 4) for d in downbeats_sec)
        beat_types = ["db" if round(b, 4) in db_set else "b" for b in beats_sec]

    time_sigs: List[Tuple[float, TimeSignature, int]] = []
    for t_str, pair in sorted(
        ann.get("perf_time_signatures", {}).items(), key=lambda kv: float(kv[0])
    ):
        ts_str, nb = pair[0], int(pair[1])
        time_sigs.append((float(t_str), TimeSignature.parse(ts_str), nb))

    key_sigs: List[Tuple[float, int]] = []
    for t_str, pair in sorted(
        ann.get("perf_key_signatures", {}).items(), key=lambda kv: float(kv[0])
    ):
        # pair = [tonic_pc_if_major, fifths]
        key_sigs.append((float(t_str), int(pair[1])))

    ibi_med, ibi_cv, ibi_iqr, local_jitter = compute_tempo_steadiness(beats_sec)

    maestro_audio_path: Optional[Path] = None
    maestro_midi_path: Optional[Path] = None
    if maestro_dir is not None and entry.maestro_audio_rel:
        cand = Path(maestro_dir) / entry.maestro_audio_rel
        if cand.is_file():
            maestro_audio_path = cand
    if maestro_dir is not None and entry.maestro_midi_rel:
        for base in (Path(maestro_dir), Path(maestro_dir).parent / "maestro-v3.0.0"):
            mcand = base / entry.maestro_midi_rel
            if mcand.is_file():
                maestro_midi_path = mcand
                break

    padding_sec = _infer_cut_padding_sec(notes, maestro_midi_path, entry.audio_start_sec)

    score_notes: Dict[str, ScoreNoteRef] = {}
    perf_to_score: Dict[str, str] = {}
    score_to_perf: Dict[str, str] = {}
    if load_score_alignment and entry.note_alignments:
        xml_path = asap_dir / entry.xml_score
        aln_path = asap_dir / entry.note_alignments
        if xml_path.is_file() and aln_path.is_file():
            import partitura as pt

            score_notes = _load_score_notes_cached(xml_path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                alignment = pt.io.importparangonada.load_alignment_from_ASAP(str(aln_path))
            for item in alignment:
                if item.get("label") != "match":
                    continue
                sid = str(item.get("score_id", ""))
                pid = str(item.get("performance_id", ""))
                if sid in score_notes and pid:
                    perf_to_score[pid] = sid
                    score_to_perf[sid] = pid

    return AsapPiece(
        piece_id=entry.piece_id,
        composer=entry.composer,
        title=entry.title,
        folder=entry.folder,
        maestro_split=entry.maestro_split,
        maestro_audio_path=maestro_audio_path,
        audio_start_sec=entry.audio_start_sec,
        audio_end_sec=entry.audio_end_sec,
        audio_padding_sec=padding_sec,
        robust_note_alignment=entry.robust_note_alignment,
        score_and_performance_aligned=entry.score_and_performance_aligned,
        notes=notes,
        pedals=pedals,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        key_signatures=key_sigs,
        ibi_median_sec=ibi_med,
        ibi_cv=ibi_cv,
        ibi_iqr_ratio=ibi_iqr,
        local_tempo_jitter=local_jitter,
        score_notes=score_notes,
        perf_to_score_id=perf_to_score,
        score_to_perf_id=score_to_perf,
    )


def load_asap_audio_slice(
    piece: AsapPiece,
    *,
    target_sr: int = 16000,
) -> Tuple[np.ndarray, int]:
    """Load the stereo float32 (2, N) audio slice for an (n)ASAP piece aligned to ASAP timestamps.

    Reproduces ASAP's exact MAESTRO slicing convention (`initialize_dataset.py`):
      - Slices `[start, end]` from the MAESTRO wav file.
      - Prepends `audio_padding_sec` (0.5 s when `start > 0`) of leading zeros so audio time 0
        matches ASAP performance MIDI and beat annotations to sub-millisecond precision.
    """
    if piece.maestro_audio_path is None or not piece.maestro_audio_path.is_file():
        raise FileNotFoundError(f"No MAESTRO audio file available for {piece.piece_id}")

    info = sf.info(str(piece.maestro_audio_path))
    sr = int(info.samplerate)
    start_frame = int(round((piece.audio_start_sec or 0.0) * sr))
    stop_frame = int(round(piece.audio_end_sec * sr)) if piece.audio_end_sec is not None else None

    data, file_sr = sf.read(
        str(piece.maestro_audio_path),
        start=start_frame,
        stop=stop_frame,
        dtype="float32",
        always_2d=True,
    )
    # data is (samples, channels) -> transpose to (channels, samples)
    audio = data.T
    if audio.shape[0] == 1:
        audio = np.concatenate([audio, audio], axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    if int(file_sr) != int(target_sr):
        g = math.gcd(int(file_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(file_sr) // g
        audio = np.stack(
            [resample_poly(audio[ch], up, down).astype(np.float32) for ch in range(2)],
            axis=0,
        )

    if piece.audio_padding_sec > 0.0:
        pad_samples = int(round(piece.audio_padding_sec * target_sr))
        if pad_samples > 0:
            zeros = np.zeros((2, pad_samples), dtype=np.float32)
            audio = np.concatenate([zeros, audio], axis=1)

    return np.ascontiguousarray(audio, dtype=np.float32), int(target_sr)

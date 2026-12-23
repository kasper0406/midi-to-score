"""Evaluation harness comparing clean performance MIDI vs real audio-to-midi transcriber output."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mir_eval
import numpy as np

from .asap_loader import (
    AsapEntry,
    list_asap_entries,
    load_annotations_json,
    load_asap_piece,
    tempo_steadiness_bucket,
)
from .musicxml import export_musicxml, validate_musicxml
from .muster import MusterMetrics, compute_muster_metrics
from .pipeline import score_piece
from .transcribe import AudioTranscriber
from .types import AsapPiece, NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult


@dataclass
class PieceEvalRecord:
    """All Milestone 1 evaluation metrics for one piece on one input source."""

    piece_id: str
    composer: str
    title: str
    maestro_split: Optional[str]
    input_source: str  # 'clean_midi' or 'v040_audio'
    steadiness_bucket: str  # 'metronomic', 'moderate', 'rubato'
    ibi_iqr_ratio: float
    ibi_cv: float
    local_tempo_jitter: float
    robust_note_alignment: bool
    score_and_performance_aligned: bool
    duration_sec: float
    runtime_sec: float

    # Beat / downbeat / metre / key
    beat_f1: float
    beat_cmlt: float
    beat_amlt: float
    downbeat_f1: float
    ref_time_sig: str
    pred_time_sig: str
    ts_exact: bool
    ts_bpb_match: bool
    ref_key_fifths: int
    pred_key_fifths: int
    key_fifths_exact: bool
    key_fifths_within1: bool

    # Audio transcription note accuracy vs clean MIDI (1.0 on clean_midi)
    tx_onset_f1: float
    tx_onset_precision: float
    tx_onset_recall: float

    # Note-level quantization, staff, pitch spelling, voice (None if no score alignment)
    num_aligned_matched: int
    onset_subbeat_acc: Optional[float]
    onset_ioi_acc: Optional[float]
    duration_acc_strict: Optional[float]
    duration_acc_scale_inv: Optional[float]
    duration_acc_dry: Optional[float]
    duration_acc_under_pedal: Optional[float]
    frac_notes_under_pedal: Optional[float]
    staff_acc: Optional[float]
    spelling_acc: Optional[float]
    voice_acc: Optional[float]

    # MUSTER-style error rates
    muster_mean_er: Optional[float]
    muster_mean_er_strict: Optional[float]
    muster_e_missing: Optional[float]
    muster_e_extra: Optional[float]
    muster_e_onset: Optional[float]
    muster_e_offset: Optional[float]
    muster_e_hand: Optional[float]
    muster_e_voice: Optional[float]
    muster_scale_err: Optional[float]

    # Metre segmentation diagnostics (#12)
    num_metre_segments: Optional[int] = None
    written_ts_acc: Optional[float] = None
    change_boundary_f1: Optional[float] = None


def _beat_metrics(ref_beats: Sequence[float], est_beats: Sequence[float]) -> Tuple[float, float, float]:
    """Return (beat_f1, cmlt, amlt) via mir_eval.beat."""
    if len(ref_beats) < 2 or len(est_beats) < 2:
        return 0.0, 0.0, 0.0
    ref = np.asarray(ref_beats, dtype=np.float64)
    est = np.asarray(est_beats, dtype=np.float64)
    # Trim leading 0s if needed; mir_eval ignores beats < 5s by default ONLY if trim=True,
    # wait: mir_eval.beat.evaluate trims beats < 5s, whereas f_measure does NOT trim!
    f1 = float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=0.07))
    try:
        cmlc, cmlt, amlc, amlt = mir_eval.beat.continuity(ref, est)
    except Exception:
        cmlt, amlt = 0.0, 0.0
    return f1, float(cmlt), float(amlt)


def _downbeat_f1(ref_dbs: Sequence[float], est_dbs: Sequence[float]) -> float:
    if len(ref_dbs) < 1 or len(est_dbs) < 1:
        return 0.0
    ref = np.asarray(ref_dbs, dtype=np.float64)
    est = np.asarray(est_dbs, dtype=np.float64)
    return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=0.07))


def _match_transcribed_to_clean(
    clean_notes: Sequence[NoteEvent],
    tx_notes: Sequence[NoteEvent],
    onset_tol_sec: float = 0.05,
) -> Tuple[Dict[int, int], float, float, float]:
    """Bipartite match transcribed notes to clean performance MIDI notes (exact pitch, <=50 ms onset).

    Returns `(tx_idx_to_clean_idx, precision, recall, f1)`.
    """
    if not clean_notes or not tx_notes:
        return {}, 0.0, 0.0, 0.0

    ref_int = np.array([[n.onset_sec, max(n.onset_sec + 0.02, n.offset_sec)] for n in clean_notes], dtype=np.float64)
    ref_pit = np.array([mir_eval.util.midi_to_hz(n.pitch) for n in clean_notes], dtype=np.float64)
    est_int = np.array([[n.onset_sec, max(n.onset_sec + 0.02, n.offset_sec)] for n in tx_notes], dtype=np.float64)
    est_pit = np.array([mir_eval.util.midi_to_hz(n.pitch) for n in tx_notes], dtype=np.float64)

    matching = mir_eval.transcription.match_notes(
        ref_int,
        ref_pit,
        est_int,
        est_pit,
        onset_tolerance=onset_tol_sec,
        pitch_tolerance=25.0,  # cents (< 1 semitone -> exact MIDI pitch)
        offset_ratio=None,
    )
    tx_to_clean: Dict[int, int] = {}
    for ref_i, est_i in matching:
        tx_to_clean[int(est_i)] = int(ref_i)

    n_match = len(tx_to_clean)
    prec = n_match / len(tx_notes)
    rec = n_match / len(clean_notes)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return tx_to_clean, float(prec), float(rec), float(f1)


def _subbeat_circular_dist(a: float, b: float) -> float:
    d = abs((a % 1.0) - (b % 1.0))
    return min(d, 1.0 - d)


def evaluate_score_result(
    piece: AsapPiece,
    result: ScoreResult,
    *,
    input_source: str,
    runtime_sec: float,
    raw_input_notes: Optional[Sequence[NoteEvent]] = None,
    written_ts_acc: Optional[float] = None,
    change_boundary_f1: Optional[float] = None,
) -> PieceEvalRecord:
    """Evaluate a ScoreResult against an (n)ASAP piece's ground truth."""
    beat_f1, beat_cmlt, beat_amlt = _beat_metrics(piece.beats_sec, result.beat_grid.beats_sec)
    db_f1 = _downbeat_f1(piece.downbeats_sec, result.beat_grid.downbeats_sec)

    ref_ts = piece.primary_time_signature
    pred_ts = result.beat_grid.time_signature
    ts_exact = (pred_ts.numerator == ref_ts.numerator) and (pred_ts.denominator == ref_ts.denominator)
    ts_bpb_match = pred_ts.beats_per_bar == ref_ts.beats_per_bar

    ref_kf = piece.primary_key_fifths
    pred_kf = result.key_fifths
    kf_exact = pred_kf == ref_kf
    kf_within1 = abs(pred_kf - ref_kf) <= 1

    # Match estimated quantized notes back to ground-truth (n)ASAP ScoreNoteRef
    matched_pairs: List[Tuple[QuantizedNote, ScoreNoteRef]] = []
    tx_prec, tx_rec, tx_f1 = 1.0, 1.0, 1.0

    if input_source == "clean_midi":
        for qn in result.notes:
            sid = piece.perf_to_score_id.get(qn.note_id)
            if sid and sid in piece.score_notes:
                matched_pairs.append((qn, piece.score_notes[sid]))
    else:
        # Match quantized notes (by their onset_sec/offset_sec/pitch) against clean performance MIDI
        est_events = [
            NoteEvent(n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id)
            for n in result.notes
        ]
        tx_to_clean, tx_prec, tx_rec, tx_f1 = _match_transcribed_to_clean(piece.notes, est_events)
        for est_idx, clean_idx in tx_to_clean.items():
            clean_id = piece.notes[clean_idx].note_id
            sid = piece.perf_to_score_id.get(clean_id)
            if sid and sid in piece.score_notes:
                matched_pairs.append((result.notes[est_idx], piece.score_notes[sid]))

    n_ref_aligned = len(piece.score_to_perf_id)
    has_alignment = n_ref_aligned > 0

    if has_alignment:
        muster = compute_muster_metrics(
            matched_pairs,
            num_ref_aligned_notes=n_ref_aligned,
            num_est_notes=len(result.notes),
        )
        if matched_pairs:
            # Compare sub-beat phase in a unified beat unit (reference ASAP quarters_per_beat)
            # so compound metres like 6/8 compare dotted-quarter beats consistently (Partitura's
            # default onset_beat counts eighth notes in 6/8 while ASAP beats count dotted quarters).
            ref_qpb = max(1e-6, ref_ts.quarters_per_beat)
            subbeat_hits = sum(
                1
                for est, ref in matched_pairs
                if _subbeat_circular_dist(est.onset_quarter / ref_qpb, ref.onset_quarter / ref_qpb) <= 0.065
            )
            onset_subbeat_acc = subbeat_hits / len(matched_pairs)
            onset_ioi_acc = 1.0 - muster.e_onset

            # Strict duration accuracy (scale = 1.0) + dry vs under-pedal breakdown
            strict_hits = 0
            dry_hits, dry_tot = 0, 0
            ped_hits, ped_tot = 0, 0
            for est, ref in matched_pairs:
                ref_d = max(0.0625, ref.duration_quarter)
                tol = max(0.125, 0.15 * ref_d)
                ok = abs(est.duration_quarter - ref_d) <= tol
                if ok:
                    strict_hits += 1
                if est.under_pedal:
                    ped_tot += 1
                    if ok:
                        ped_hits += 1
                else:
                    dry_tot += 1
                    if ok:
                        dry_hits += 1

            duration_acc_strict = strict_hits / len(matched_pairs)
            duration_acc_scale_inv = 1.0 - muster.e_offset
            duration_acc_dry = (dry_hits / dry_tot) if dry_tot > 0 else None
            duration_acc_under_pedal = (ped_hits / ped_tot) if ped_tot > 0 else None
            frac_under_pedal = ped_tot / len(matched_pairs)
            staff_acc = 1.0 - muster.e_hand
            spelling_acc = 1.0 - muster.e_spell
            voice_acc = 1.0 - muster.e_voice
        else:
            # Aligned piece with zero matched notes (e.g. empty audio transcription): score 0.0, do not drop!
            onset_subbeat_acc = 0.0
            onset_ioi_acc = 0.0
            duration_acc_strict = 0.0
            duration_acc_scale_inv = 0.0
            duration_acc_dry = None
            duration_acc_under_pedal = None
            frac_under_pedal = 0.0
            staff_acc = 0.0
            spelling_acc = 0.0
            voice_acc = 0.0
    else:
        muster = None
        onset_subbeat_acc = None
        onset_ioi_acc = None
        duration_acc_strict = None
        duration_acc_scale_inv = None
        duration_acc_dry = None
        duration_acc_under_pedal = None
        frac_under_pedal = None
        staff_acc = None
        spelling_acc = None
        voice_acc = None

    meta = result.metadata if isinstance(result.metadata, dict) else {}
    ms = meta.get("metre_segments")
    num_metre_segments = len(ms) if isinstance(ms, (list, tuple)) and len(ms) > 0 else 1

    return PieceEvalRecord(
        piece_id=piece.piece_id,
        composer=piece.composer,
        title=piece.title,
        maestro_split=piece.maestro_split,
        input_source=input_source,
        steadiness_bucket=tempo_steadiness_bucket(piece.ibi_iqr_ratio),
        ibi_iqr_ratio=float(piece.ibi_iqr_ratio),
        ibi_cv=float(piece.ibi_cv),
        local_tempo_jitter=float(piece.local_tempo_jitter),
        robust_note_alignment=piece.robust_note_alignment,
        score_and_performance_aligned=piece.score_and_performance_aligned,
        duration_sec=float(piece.duration_sec),
        runtime_sec=float(runtime_sec),
        beat_f1=float(beat_f1),
        beat_cmlt=float(beat_cmlt),
        beat_amlt=float(beat_amlt),
        downbeat_f1=float(db_f1),
        ref_time_sig=ref_ts.label,
        pred_time_sig=pred_ts.label,
        ts_exact=bool(ts_exact),
        ts_bpb_match=bool(ts_bpb_match),
        ref_key_fifths=int(ref_kf),
        pred_key_fifths=int(pred_kf),
        key_fifths_exact=bool(kf_exact),
        key_fifths_within1=bool(kf_within1),
        tx_onset_f1=float(tx_f1),
        tx_onset_precision=float(tx_prec),
        tx_onset_recall=float(tx_rec),
        num_aligned_matched=len(matched_pairs),
        onset_subbeat_acc=onset_subbeat_acc,
        onset_ioi_acc=onset_ioi_acc,
        duration_acc_strict=duration_acc_strict,
        duration_acc_scale_inv=duration_acc_scale_inv,
        duration_acc_dry=duration_acc_dry,
        duration_acc_under_pedal=duration_acc_under_pedal,
        frac_notes_under_pedal=frac_under_pedal,
        staff_acc=staff_acc,
        spelling_acc=spelling_acc,
        voice_acc=voice_acc,
        muster_mean_er=muster.mean_er if muster else None,
        muster_mean_er_strict=muster.mean_er_strict if muster else None,
        muster_e_missing=muster.e_missing if muster else None,
        muster_e_extra=muster.e_extra if muster else None,
        muster_e_onset=muster.e_onset if muster else None,
        muster_e_offset=muster.e_offset if muster else None,
        muster_e_hand=muster.e_hand if muster else None,
        muster_e_voice=muster.e_voice if muster else None,
        muster_scale_err=muster.scale_err if muster else None,
        num_metre_segments=int(num_metre_segments),
        written_ts_acc=float(written_ts_acc) if written_ts_acc is not None else None,
        change_boundary_f1=float(change_boundary_f1) if change_boundary_f1 is not None else None,
    )


def _mean_opt(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(np.mean(clean)) if clean else None


def aggregate_records(
    records: Sequence[PieceEvalRecord],
    *,
    robust_only_for_note_metrics: bool = True,
) -> Dict[str, Optional[float]]:
    """Aggregate piece-level evaluation records into summary metrics."""
    if not records:
        return {"count": 0}
    note_recs = [r for r in records if (r.robust_note_alignment or not robust_only_for_note_metrics)]
    return {
        "count": len(records),
        "note_eval_count": len(note_recs),
        "beat_f1": _mean_opt(r.beat_f1 for r in records),
        "beat_cmlt": _mean_opt(r.beat_cmlt for r in records),
        "beat_amlt": _mean_opt(r.beat_amlt for r in records),
        "downbeat_f1": _mean_opt(r.downbeat_f1 for r in records),
        "ts_exact": _mean_opt(float(r.ts_exact) for r in records),
        "ts_bpb_match": _mean_opt(float(r.ts_bpb_match) for r in records),
        "key_fifths_exact": _mean_opt(float(r.key_fifths_exact) for r in records),
        "key_fifths_within1": _mean_opt(float(r.key_fifths_within1) for r in records),
        "tx_onset_f1": _mean_opt(r.tx_onset_f1 for r in records),
        "onset_subbeat_acc": _mean_opt(r.onset_subbeat_acc for r in note_recs),
        "onset_ioi_acc": _mean_opt(r.onset_ioi_acc for r in note_recs),
        "duration_acc_strict": _mean_opt(r.duration_acc_strict for r in note_recs),
        "duration_acc_scale_inv": _mean_opt(r.duration_acc_scale_inv for r in note_recs),
        "duration_acc_dry": _mean_opt(r.duration_acc_dry for r in note_recs),
        "duration_acc_under_pedal": _mean_opt(r.duration_acc_under_pedal for r in note_recs),
        "staff_acc": _mean_opt(r.staff_acc for r in note_recs),
        "spelling_acc": _mean_opt(r.spelling_acc for r in note_recs),
        "voice_acc": _mean_opt(r.voice_acc for r in note_recs),
        "muster_mean_er": _mean_opt(r.muster_mean_er for r in note_recs),
        "muster_mean_er_strict": _mean_opt(r.muster_mean_er_strict for r in note_recs),
        "muster_e_missing": _mean_opt(r.muster_e_missing for r in note_recs),
        "muster_e_extra": _mean_opt(r.muster_e_extra for r in note_recs),
        "muster_e_onset": _mean_opt(r.muster_e_onset for r in note_recs),
        "muster_e_offset": _mean_opt(r.muster_e_offset for r in note_recs),
        "muster_e_hand": _mean_opt(r.muster_e_hand for r in note_recs),
        "muster_e_voice": _mean_opt(r.muster_e_voice for r in note_recs),
        "muster_scale_err": _mean_opt(r.muster_scale_err for r in note_recs),
        "segs_per_piece": _mean_opt(float(r.num_metre_segments) for r in records if r.num_metre_segments is not None),
        "written_ts_acc": _mean_opt(r.written_ts_acc for r in records),
        "change_boundary_f1": _mean_opt(r.change_boundary_f1 for r in records),
        "mean_runtime_sec": _mean_opt(r.runtime_sec for r in records),
    }


def build_summary_report(records: Sequence[PieceEvalRecord]) -> dict:
    """Build nested summary dictionary grouped by input_source and tempo steadiness bucket."""
    by_source: Dict[str, List[PieceEvalRecord]] = defaultdict(list)
    for r in records:
        by_source[r.input_source].append(r)

    summary: Dict[str, object] = {"by_source": {}, "by_source_and_steadiness": {}}
    for src, recs in sorted(by_source.items()):
        summary["by_source"][src] = aggregate_records(recs)
        bucket_map = {}
        for bucket in ("metronomic", "moderate", "rubato"):
            sub = [r for r in recs if r.steadiness_bucket == bucket]
            bucket_map[bucket] = aggregate_records(sub)
        summary["by_source_and_steadiness"][src] = bucket_map
    return summary


def format_markdown_summary(summary: dict, m2_diagnostics: Optional[dict] = None) -> str:
    """Render clean GitHub-flavored Markdown tables from a summary dict."""
    def fmt(val: Optional[float], pct: bool = True) -> str:
        if val is None:
            return "—"
        return f"{100.0 * val:.1f}%" if pct else f"{val:.3f}"

    def _get_diag(src: str, m: dict, key: str) -> Optional[float]:
        val = m.get(key)
        if val is None and isinstance(m2_diagnostics, dict):
            sub = m2_diagnostics.get(src)
            if isinstance(sub, dict):
                val = sub.get(key)
        return val

    by_source = summary["by_source"]
    show_written_ts = any(_get_diag(src, m, "written_ts_acc") is not None for src, m in by_source.items())
    show_change_f1 = any(_get_diag(src, m, "change_boundary_f1") is not None for src, m in by_source.items())

    extra_hdr = ""
    extra_sep = ""
    if show_written_ts:
        extra_hdr += " Written TS |"
        extra_sep += "---:|"
    if show_change_f1:
        extra_hdr += " Change F1 |"
        extra_sep += "---:|"

    lines = [
        "### Aggregated Results (Clean MIDI vs v0.4.0 Audio Transcriber)",
        "",
        f"| Input | N (note N) | Beat F1 | Downbeat F1 | TS Exact | Key Exact | Onset Sub-beat | Onset IOI | Dur (Strict) | Dur (Scale-inv) | Staff | Spelling | MUSTER-proxy MeanER | MUSTER MeanER (Strict) | Scale Err | segs/piece |{extra_hdr}",
        f"|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|{extra_sep}",
    ]
    for src, m in by_source.items():
        extra_cells = ""
        if show_written_ts:
            extra_cells += f" {fmt(_get_diag(src, m, 'written_ts_acc'))} |"
        if show_change_f1:
            extra_cells += f" {fmt(_get_diag(src, m, 'change_boundary_f1'))} |"
        lines.append(
            f"| `{src}` | {m['count']} ({m['note_eval_count']}) | "
            f"{fmt(m['beat_f1'])} | {fmt(m['downbeat_f1'])} | {fmt(m['ts_exact'])} | {fmt(m['key_fifths_exact'])} | "
            f"{fmt(m['onset_subbeat_acc'])} | {fmt(m['onset_ioi_acc'])} | {fmt(m['duration_acc_strict'])} | "
            f"{fmt(m['duration_acc_scale_inv'])} | {fmt(m['staff_acc'])} | {fmt(m['spelling_acc'])} | "
            f"{fmt(m['muster_mean_er'])} | {fmt(m.get('muster_mean_er_strict'))} | "
            f"{fmt(m.get('muster_scale_err'), pct=False)} | {fmt(m.get('segs_per_piece'), pct=False)} |{extra_cells}"
        )

    lines.extend([
        "",
        "### Breakdown by Tempo Steadiness (`IQR(IBI)/median(IBI)`: metronomic < 0.10, moderate 0.10–0.20, rubato ≥ 0.20)",
        "",
        "| Input | Steadiness | N (note N) | Beat F1 | Downbeat F1 | Onset Sub-beat | Dur (Strict) | Dur Dry | Dur Pedal | Staff | MUSTER MeanER | MUSTER MeanER (Strict) | Scale Err | segs/piece |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for src, bmap in summary["by_source_and_steadiness"].items():
        for bucket in ("metronomic", "moderate", "rubato"):
            m = bmap[bucket]
            if not m.get("count"):
                continue
            lines.append(
                f"| `{src}` | {bucket} | {m['count']} ({m['note_eval_count']}) | "
                f"{fmt(m['beat_f1'])} | {fmt(m['downbeat_f1'])} | {fmt(m['onset_subbeat_acc'])} | "
                f"{fmt(m['duration_acc_strict'])} | {fmt(m['duration_acc_dry'])} | {fmt(m['duration_acc_under_pedal'])} | "
                f"{fmt(m['staff_acc'])} | {fmt(m['muster_mean_er'])} | {fmt(m.get('muster_mean_er_strict'))} | "
                f"{fmt(m.get('muster_scale_err'), pct=False)} | {fmt(m.get('segs_per_piece'), pct=False)} |"
            )

    return "\n".join(lines) + "\n"


def select_and_export_examples(
    pieces_by_id: Dict[str, AsapPiece],
    results_by_key: Dict[Tuple[str, str], ScoreResult],
    records: Sequence[PieceEvalRecord],
    output_dir: Path,
    *,
    num_examples: int = 5,
) -> List[dict]:
    """Select representative good/typical/bad pieces and export validated MusicXML files."""
    examples_dir = Path(output_dir) / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)

    # Prefer records from v040_audio if available, else clean_midi, with robust alignments
    primary_src = "v040_audio" if any(r.input_source == "v040_audio" for r in records) else "clean_midi"
    cands = [r for r in records if r.input_source == primary_src and r.robust_note_alignment]
    if not cands:
        cands = [r for r in records if r.input_source == primary_src]
    if not cands:
        return []

    def composite_quality(r: PieceEvalRecord) -> float:
        return (
            0.35 * r.beat_f1
            + 0.35 * r.downbeat_f1
            + 0.15 * (r.staff_acc or 0.0)
            + 0.15 * (r.onset_ioi_acc or 0.0)
        )

    cands_sorted = sorted(cands, key=composite_quality, reverse=True)
    chosen: List[Tuple[str, PieceEvalRecord]] = []
    used_ids = set()

    def pick(label: str, subset: Sequence[PieceEvalRecord], idx: int) -> None:
        filtered = [r for r in subset if r.piece_id not in used_ids]
        if not filtered:
            return
        r = filtered[max(0, min(len(filtered) - 1, idx))]
        chosen.append((label, r))
        used_ids.add(r.piece_id)

    # 1. Good metronomic
    pick("good_metronomic", [r for r in cands_sorted if r.steadiness_bucket == "metronomic"], 0)
    # 2. Good non-Bach / moderate or classical
    pick("good_classical", [r for r in cands_sorted if r.composer != "Bach"], 0)
    # 3. Typical median piece
    pick("typical_median", cands_sorted, len(cands_sorted) // 2)
    # 4. Typical rubato piece
    rub_sorted = [r for r in cands_sorted if r.steadiness_bucket == "rubato"]
    pick("typical_rubato", rub_sorted, len(rub_sorted) // 2)
    # 5. Bad / failure mode piece
    pick("bad_failure", cands_sorted, len(cands_sorted) - 1)

    exported_info: List[dict] = []
    for label, rec in chosen[:num_examples]:
        safe_name = f"{label}__{rec.composer}_{rec.title}".replace(" ", "_").replace("/", "_")
        entry_info = {
            "category": label,
            "piece_id": rec.piece_id,
            "composer": rec.composer,
            "title": rec.title,
            "steadiness_bucket": rec.steadiness_bucket,
            "ibi_iqr_ratio": round(rec.ibi_iqr_ratio, 3),
            "files": {},
        }
        for src in ("clean_midi", "v040_audio"):
            res = results_by_key.get((rec.piece_id, src))
            if res is None:
                continue
            out_path = examples_dir / f"{safe_name}__{src}.musicxml"
            export_musicxml(res, out_path)
            val = validate_musicxml(out_path)
            src_rec = next((r for r in records if r.piece_id == rec.piece_id and r.input_source == src), None)
            entry_info["files"][src] = {
                "path": str(out_path),
                "validation": val,
                "beat_f1": round(src_rec.beat_f1, 4) if src_rec else None,
                "downbeat_f1": round(src_rec.downbeat_f1, 4) if src_rec else None,
                "ts": f"{src_rec.pred_time_sig} (ref {src_rec.ref_time_sig})" if src_rec else None,
                "staff_acc": round(src_rec.staff_acc, 4) if (src_rec and src_rec.staff_acc is not None) else None,
                "muster_mean_er": round(src_rec.muster_mean_er, 4) if (src_rec and src_rec.muster_mean_er is not None) else None,
                "muster_mean_er_strict": round(src_rec.muster_mean_er_strict, 4) if (src_rec and src_rec.muster_mean_er_strict is not None) else None,
                "muster_scale_err": round(src_rec.muster_scale_err, 4) if (src_rec and src_rec.muster_scale_err is not None) else None,
            }
        exported_info.append(entry_info)
    return exported_info


def run_evaluation(
    *,
    asap_dir: Path,
    maestro_dir: Path,
    output_dir: Path,
    checkpoint_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    maestro_splits: Sequence[str] = ("validation", "test"),
    require_audio: bool = True,
    require_robust_alignment: bool = False,
    limit: Optional[int] = None,
    run_transcriber: bool = True,
    pedal_extend_threshold: Optional[float] = None,
    batch_size: int = 4,
    transcribe_workers: int = 1,
    export_examples_count: int = 5,
    verbose: bool = True,
) -> dict:
    """Run the full Milestone 1 evaluation harness on clean MIDI and (optionally) v0.4.0 audio."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    annotations = load_annotations_json(asap_dir)
    entries = list_asap_entries(
        asap_dir,
        maestro_dir,
        annotations=annotations,
        maestro_splits=maestro_splits,
        require_audio=require_audio,
        require_robust_alignment=require_robust_alignment,
        limit=limit,
    )
    if verbose:
        print(f"Loaded {len(entries)} (n)ASAP entries (splits={list(maestro_splits)})", flush=True)

    transcriber: Optional[AudioTranscriber] = None
    if run_transcriber:
        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required when run_transcriber=True")
        if cache_dir is not None and int(transcribe_workers) > 1:
            from .transcribe import precache_entries

            n_new = precache_entries(
                entries,
                asap_dir=asap_dir,
                maestro_dir=maestro_dir,
                checkpoint_dir=checkpoint_dir,
                cache_dir=cache_dir,
                pedal_extend_threshold=pedal_extend_threshold,
                batch_size=batch_size,
                num_workers=int(transcribe_workers),
            )
            if verbose:
                print(f"Pre-cached {n_new} new transcriptions across {transcribe_workers} workers.", flush=True)
        transcriber = AudioTranscriber(
            checkpoint_dir,
            cache_dir=cache_dir,
            pedal_extend_threshold=pedal_extend_threshold,
            decoder="rust",
            batch_size=batch_size,
        )

    records: List[PieceEvalRecord] = []
    pieces_by_id: Dict[str, AsapPiece] = {}
    results_by_key: Dict[Tuple[str, str], ScoreResult] = {}

    for idx, entry in enumerate(entries, start=1):
        piece = load_asap_piece(
            entry,
            asap_dir,
            maestro_dir,
            annotations=annotations,
            load_score_alignment=True,
        )
        pieces_by_id[piece.piece_id] = piece

        # 1. Clean performance MIDI input
        t0 = time.perf_counter()
        res_clean = score_piece(
            piece.notes,
            piece.pedals,
            title=f"{piece.title} (clean MIDI)",
            composer=piece.composer,
        )
        dt_clean = time.perf_counter() - t0
        rec_clean = evaluate_score_result(
            piece,
            res_clean,
            input_source="clean_midi",
            runtime_sec=dt_clean,
        )
        records.append(rec_clean)
        results_by_key[(piece.piece_id, "clean_midi")] = res_clean

        # 2. Real v0.4.0 audio transcriber + Rust decoder input
        rec_tx = None
        if transcriber is not None and piece.maestro_audio_path is not None:
            tx_notes, tx_pedals, _tx_meta = transcriber.transcribe_piece(piece)
            t1 = time.perf_counter()
            res_tx = score_piece(
                tx_notes,
                tx_pedals,
                title=f"{piece.title} (v0.4.0 audio)",
                composer=piece.composer,
            )
            dt_tx = time.perf_counter() - t1
            rec_tx = evaluate_score_result(
                piece,
                res_tx,
                input_source="v040_audio",
                runtime_sec=dt_tx,
                raw_input_notes=tx_notes,
            )
            records.append(rec_tx)
            results_by_key[(piece.piece_id, "v040_audio")] = res_tx

        if verbose and (idx <= 3 or idx % 10 == 0 or idx == len(entries)):
            tx_str = (
                f" | v040 beatF1={rec_tx.beat_f1:.3f} dbF1={rec_tx.downbeat_f1:.3f} txOnF1={rec_tx.tx_onset_f1:.3f}"
                if rec_tx is not None
                else ""
            )
            print(
                f"[{idx:3d}/{len(entries)}] {piece.piece_id} ({rec_clean.steadiness_bucket}): "
                f"clean beatF1={rec_clean.beat_f1:.3f} dbF1={rec_clean.downbeat_f1:.3f} "
                f"ts={rec_clean.pred_time_sig}/{rec_clean.ref_time_sig} "
                f"staff={(rec_clean.staff_acc or 0):.3f}{tx_str}",
                flush=True,
            )

    summary = build_summary_report(records)
    examples = (
        select_and_export_examples(
            pieces_by_id,
            results_by_key,
            records,
            output_dir,
            num_examples=export_examples_count,
        )
        if export_examples_count > 0
        else []
    )
    md_summary = format_markdown_summary(summary)

    payload = {
        "config": {
            "asap_dir": str(asap_dir),
            "maestro_dir": str(maestro_dir),
            "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
            "maestro_splits": list(maestro_splits),
            "pedal_extend_threshold": pedal_extend_threshold,
            "num_entries": len(entries),
        },
        "summary": summary,
        "examples": examples,
        "per_piece": [asdict(r) for r in records],
    }

    (output_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(md_summary, encoding="utf-8")
    if verbose:
        print("\n" + md_summary, flush=True)
    return payload

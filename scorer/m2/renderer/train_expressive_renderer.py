"""Train the Neural Expressive Performance Renderer (`ExpressiveRendererNNX`) on `(n)ASAP` `train`
(plus optional external aligned corpora from Bet A) with BF16 + Muon + EMA.

Strictly enforces work-disjoint anti-leakage via `asap_splits_manifest.json`:
  - Trains ONLY on `train` (plus optional external aligned shards excluding protected works)
  - Validates ONLY on `internal_dev`
  - NEVER touches `heldout_eval` or `excluded_overlap`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from ...asap_loader import (
    compute_tempo_steadiness,
    list_asap_entries,
    load_annotations_json,
    load_asap_piece,
    tempo_steadiness_bucket,
)
from ...types import AsapPiece, NoteEvent, PedalInterval, TimeSignature
from ..model1_nnx import build_muon_optimizer, count_parameters
from ..synth import ScoreBar, ScoreNote, SynthPerformance, _warp_q_array_to_sec
from ..train_model2 import build_oracle_beatgrid_v2, compute_piece_ref_pulses
from ..vocab import ts_to_written_id
from .expressive_renderer_nnx import (
    ExpressiveRendererConfig,
    ExpressiveRendererNNX,
    PerformanceStyle,
    RENDERER_MAX_BEATS,
    RENDERER_MAX_NOTES,
    STEADINESS_NAME_TO_ID,
    _extract_beat_pedal_targets,
    _extract_renderer_structure_arrays,
    compute_renderer_loss,
    pack_renderer_window,
    save_renderer_checkpoint,
)


@dataclass
class AlignedPerformanceRecord:
    """Pre-extracted score features + exact expressive performance targets for one piece."""

    piece_id: str
    canonical_work_id: str
    split: str
    feats: Dict[str, np.ndarray]         # output of _extract_renderer_structure_arrays
    style: PerformanceStyle
    base_log_ibi: float
    target_ibi_rel: np.ndarray           # [B] float32
    ibi_valid_mask: np.ndarray           # [B] float32
    target_dibi: np.ndarray              # [B] float32
    dibi_valid_mask: np.ndarray          # [B] float32
    target_pedal: np.ndarray             # [B, 2] float32
    has_pedal: float                     # 1.0 if piece has CC64 pedal data
    target_dt_beat: np.ndarray           # [N] float32
    target_vel_norm: np.ndarray          # [N] float32
    target_art_log_ratio: np.ndarray     # [N] float32
    note_aligned_mask: np.ndarray        # [N] float32


def _compute_empirical_style(
    ibis: np.ndarray,
    dt_beat: np.ndarray,
    vels: np.ndarray,
    art_logs: np.ndarray,
    staffs: np.ndarray,
    aligned_mask: np.ndarray,
    pedal_hold: np.ndarray,
    has_pedal: bool,
) -> PerformanceStyle:
    """Compute piece-level `(steadiness_bucket, style_z)` summary from observed performance."""
    beats_synth = np.concatenate(([0.0], np.cumsum(ibis)))
    med_ibi, _, iqr_ratio, _ = compute_tempo_steadiness(beats_synth)
    bucket_name = tempo_steadiness_bucket(iqr_ratio)
    bucket_id = STEADINESS_NAME_TO_ID.get(bucket_name, 1)

    tempo_off = float(np.clip(math.log(max(0.16, med_ibi) / 0.58), -1.2, 1.2))
    rubato_scale = float(np.clip((iqr_ratio - 0.15) / 0.12, -1.5, 2.0))

    m = aligned_mask > 0.5
    if np.any(m):
        v_sel = vels[m]
        vel_mean_norm = float(np.clip((np.mean(v_sel) - 68.0) / 20.0, -2.0, 2.0))
        vel_std_norm = float(np.clip((np.std(v_sel) - 14.0) / 10.0, -2.0, 2.0))
        art_mean = float(np.clip(np.mean(art_logs[m]), -1.5, 0.8))
        roll_tend = float(np.clip((np.std(dt_beat[m]) - 0.04) / 0.05, -1.5, 2.0))
        rh_m = m & (staffs == 1)
        lh_m = m & (staffs == 2)
        if np.any(rh_m) and np.any(lh_m):
            # Negative dt_beat for RH relative to LH means RH melody leads
            hand_async = float(np.clip((np.mean(dt_beat[lh_m]) - np.mean(dt_beat[rh_m])) / 0.04, -2.0, 2.0))
        else:
            hand_async = 0.0
    else:
        vel_mean_norm = vel_std_norm = roll_tend = hand_async = 0.0
        art_mean = -0.15

    ped_dens = float(np.mean(pedal_hold) - 0.5) if (has_pedal and len(pedal_hold) > 0) else 0.0
    return PerformanceStyle(
        steadiness_bucket=bucket_id,
        tempo_offset_log=tempo_off,
        rubato_scale=rubato_scale,
        vel_mean_norm=vel_mean_norm,
        vel_std_norm=vel_std_norm,
        artic_log_mean=art_mean,
        roll_tendency=roll_tend,
        hand_async=hand_async,
        pedal_density=ped_dens,
    )


def build_aligned_record_from_asap(
    piece: AsapPiece,
    *,
    canonical_work_id: str,
    split: str,
) -> Optional[AlignedPerformanceRecord]:
    """Convert one aligned `(n)ASAP` piece into an `AlignedPerformanceRecord`."""
    if len(piece.beats_sec) < 8 or not piece.notes or not piece.score_notes or not piece.score_to_perf_id:
        return None

    grid = build_oracle_beatgrid_v2(piece)
    n_b = len(grid.beats_sec)
    if n_b < 8:
        return None

    beats_sec = np.asarray(grid.beats_sec, dtype=np.float64)
    beat_qs = np.asarray(grid._beat_cum_q, dtype=np.float64)
    db_set = set(grid.downbeat_indices)
    beat_is_db = np.array([b in db_set for b in range(n_b)], dtype=bool)
    beat_ts_ids = np.array([grid.segment_at_beat(b).written_ts_id for b in range(n_b)], dtype=np.int32)
    beat_bpbs = np.array([float(grid.segment_at_beat(b).beats_per_bar) for b in range(n_b)], dtype=np.float64)
    beat_qpbs = np.array([float(grid.segment_at_beat(b).quarters_per_beat) for b in range(n_b)], dtype=np.float64)
    beat_is_cmp = np.array([1.0 if grid.segment_at_beat(b).is_compound else 0.0 for b in range(n_b)], dtype=np.float32)

    perf_by_id: Dict[str, NoteEvent] = {nt.note_id: nt for nt in piece.notes if nt.note_id}

    # Exact downbeat-anchored, integer-beat-snapped alignment between unfolded MusicXML and oracle BeatGridV2
    # (prevents systematic pianist microtiming anticipation from leaking into symbolic note features!)
    perf_score_refs = [
        piece.score_notes.get(piece.perf_to_score_id[nt.note_id]) if nt.note_id in piece.perf_to_score_id else None
        for nt in piece.notes
    ]
    n_matched_refs = sum(1 for r in perf_score_refs if r is not None)
    if n_matched_refs < 16:
        return None
    _, ref_minus_oracle_q = compute_piece_ref_pulses(piece.notes, perf_score_refs, grid)

    # Build score arrays + matched performance arrays
    sn_list = [sn for sn in piece.score_notes.values() if 21 <= sn.pitch <= 108]
    if len(sn_list) < 16:
        return None

    onset_q = np.array([float(sn.onset_quarter) - float(ref_minus_oracle_q) for sn in sn_list], dtype=np.float64)
    dur_q = np.array([max(0.0, float(sn.duration_quarter)) for sn in sn_list], dtype=np.float64)
    pitch = np.array([int(sn.pitch) for sn in sn_list], dtype=np.int32)
    staff = np.array([1 if int(sn.staff) == 1 else 2 for sn in sn_list], dtype=np.int32)
    voice = np.array([max(1, int(sn.voice)) for sn in sn_list], dtype=np.int32)
    is_grace = dur_q <= 0.02

    feats = _extract_renderer_structure_arrays(
        beat_qs=beat_qs,
        beat_is_db=beat_is_db,
        beat_ts_ids=beat_ts_ids,
        beat_bpbs=beat_bpbs,
        beat_qpbs=beat_qpbs,
        beat_is_cmp=beat_is_cmp,
        note_onset_q=onset_q,
        note_dur_q=dur_q,
        note_pitch=pitch,
        note_staff=staff,
        note_voice=voice,
        note_is_grace=is_grace,
    )

    # Beat-level IBI & pedal targets (mask out `"bR"` interpolated/unreliable beats from timing losses!)
    if piece.beat_types and len(piece.beat_types) == n_b:
        rel_b = np.asarray([0.0 if bt == "bR" else 1.0 for bt in piece.beat_types], dtype=np.float32)
    else:
        rel_b = np.ones((n_b,), dtype=np.float32)

    ibis = np.clip(np.diff(beats_sec), 0.10, 4.0)
    rel_ibis = ibis[(rel_b[:-1] > 0.5) & (rel_b[1:] > 0.5)]
    base_log_ibi = float(math.log(max(0.10, float(np.median(rel_ibis if len(rel_ibis) >= 2 else ibis)))))
    target_ibi_rel = np.zeros((n_b,), dtype=np.float32)
    ibi_valid_mask = np.zeros((n_b,), dtype=np.float32)
    target_ibi_rel[: n_b - 1] = np.clip(np.log(ibis) - base_log_ibi, -1.8, 1.8).astype(np.float32)
    ibi_valid_mask[: n_b - 1] = (rel_b[:-1] * rel_b[1:]).astype(np.float32)

    target_dibi = np.zeros((n_b,), dtype=np.float32)
    dibi_valid_mask = np.zeros((n_b,), dtype=np.float32)
    if len(ibis) >= 2:
        target_dibi[1 : n_b - 1] = np.clip(np.diff(np.log(ibis)), -1.5, 1.5).astype(np.float32)
        dibi_valid_mask[1 : n_b - 1] = (ibi_valid_mask[: n_b - 2] * ibi_valid_mask[1 : n_b - 1]).astype(np.float32)

    has_pedal = len(piece.pedals) > 0
    target_pedal = _extract_beat_pedal_targets(beats_sec, piece.pedals).astype(np.float32)

    # Note-level targets in canonical sorted order
    n_notes = len(sn_list)
    order = feats["note_order"]
    t_nom = _warp_q_array_to_sec(feats["note_onset_q"], beat_qs, beats_sec)
    t_off_w = _warp_q_array_to_sec(feats["note_onset_q"] + np.maximum(0.03125, feats["note_dur_q"]), beat_qs, beats_sec)
    written_durs = np.maximum(0.032, t_off_w - t_nom)
    local_ibis = ibis[np.clip(feats["note_beat_idx"], 0, len(ibis) - 1)]

    target_dt = np.zeros((n_notes,), dtype=np.float32)
    target_vel_norm = np.zeros((n_notes,), dtype=np.float32)
    target_art = np.zeros((n_notes,), dtype=np.float32)
    raw_vels = np.full((n_notes,), 64.0, dtype=np.float64)
    aligned_mask = np.zeros((n_notes,), dtype=np.float32)

    for sorted_i, orig_i in enumerate(order):
        sn = sn_list[int(orig_i)]
        pid = piece.score_to_perf_id.get(sn.score_id)
        if pid is None:
            continue
        pn = perf_by_id.get(pid)
        if pn is None:
            continue
        dt_b = (pn.onset_sec - float(t_nom[sorted_i])) / max(0.06, float(local_ibis[sorted_i]))
        if abs(dt_b) > 0.75:
            # Guard against repeat/ornament misalignment outliers
            continue
        aligned_mask[sorted_i] = 1.0
        target_dt[sorted_i] = float(np.clip(dt_b, -0.5, 0.5))
        raw_vels[sorted_i] = float(pn.velocity)
        target_vel_norm[sorted_i] = (float(pn.velocity) - 64.0) / 32.0
        dur_ratio = max(0.08, min(3.5, max(0.02, pn.duration_sec) / float(written_durs[sorted_i])))
        target_art[sorted_i] = float(math.log(dur_ratio))

    if float(np.sum(aligned_mask)) < 16.0:
        return None

    style = _compute_empirical_style(
        ibis=ibis,
        dt_beat=target_dt,
        vels=raw_vels,
        art_logs=target_art,
        staffs=feats["note_staff"],
        aligned_mask=aligned_mask,
        pedal_hold=target_pedal[: n_b - 1, 1],
        has_pedal=has_pedal,
    )

    return AlignedPerformanceRecord(
        piece_id=piece.piece_id,
        canonical_work_id=canonical_work_id,
        split=split,
        feats=feats,
        style=style,
        base_log_ibi=base_log_ibi,
        target_ibi_rel=target_ibi_rel,
        ibi_valid_mask=ibi_valid_mask,
        target_dibi=target_dibi,
        dibi_valid_mask=dibi_valid_mask,
        target_pedal=target_pedal,
        has_pedal=1.0 if has_pedal else 0.0,
        target_dt_beat=target_dt,
        target_vel_norm=target_vel_norm,
        target_art_log_ratio=target_art,
        note_aligned_mask=aligned_mask,
    )


def build_aligned_record_from_synth(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    perf: SynthPerformance,
    *,
    piece_id: str = "synth",
    split: str = "train",
) -> Optional[AlignedPerformanceRecord]:
    """Convert a `(bars, score_notes, SynthPerformance)` triple into an `AlignedPerformanceRecord`."""
    from .expressive_renderer_nnx import extract_renderer_inputs_from_bars_notes

    if len(perf.beats_sec) < 4 or not score_notes or not perf.notes:
        return None

    feats, _ = extract_renderer_inputs_from_bars_notes(bars, score_notes)
    beat_qs = feats["beat_qs"]
    n_b = min(len(beat_qs), len(perf.beats_sec))
    if n_b < 4:
        return None
    beats_sec = np.asarray(perf.beats_sec[:n_b], dtype=np.float64)
    beat_qs = beat_qs[:n_b]

    ibis = np.clip(np.diff(beats_sec), 0.10, 4.0)
    base_log_ibi = float(math.log(max(0.10, float(np.median(ibis)))))
    n_b_full = len(feats["beat_qs"])
    target_ibi_rel = np.zeros((n_b_full,), dtype=np.float32)
    ibi_valid_mask = np.zeros((n_b_full,), dtype=np.float32)
    target_ibi_rel[: n_b - 1] = np.clip(np.log(ibis) - base_log_ibi, -1.8, 1.8).astype(np.float32)
    ibi_valid_mask[: n_b - 1] = 1.0

    target_dibi = np.zeros((n_b_full,), dtype=np.float32)
    dibi_valid_mask = np.zeros((n_b_full,), dtype=np.float32)
    if len(ibis) >= 2:
        target_dibi[1 : n_b - 1] = np.clip(np.diff(np.log(ibis)), -1.5, 1.5).astype(np.float32)
        dibi_valid_mask[1 : n_b - 1] = 1.0

    has_pedal = len(perf.pedals) > 0
    target_pedal = np.zeros((n_b_full, 2), dtype=np.float32)
    target_pedal[:n_b] = _extract_beat_pedal_targets(beats_sec, perf.pedals).astype(np.float32)

    # Map source score note index -> NoteEvent
    score_to_perf: Dict[int, NoteEvent] = {}
    for pn, sidx in zip(perf.notes, perf.perf_to_score_idx):
        if sidx is not None and sidx not in score_to_perf:
            score_to_perf[int(sidx)] = pn

    n_notes = len(feats["note_onset_q"])
    src_idxs = feats["source_note_idx"]
    t_nom = _warp_q_array_to_sec(feats["note_onset_q"], beat_qs, beats_sec)
    t_off_w = _warp_q_array_to_sec(feats["note_onset_q"] + np.maximum(0.03125, feats["note_dur_q"]), beat_qs, beats_sec)
    written_durs = np.maximum(0.032, t_off_w - t_nom)
    local_ibis = ibis[np.clip(feats["note_beat_idx"], 0, len(ibis) - 1)]

    target_dt = np.zeros((n_notes,), dtype=np.float32)
    target_vel_norm = np.zeros((n_notes,), dtype=np.float32)
    target_art = np.zeros((n_notes,), dtype=np.float32)
    raw_vels = np.full((n_notes,), 64.0, dtype=np.float64)
    aligned_mask = np.zeros((n_notes,), dtype=np.float32)

    for i in range(n_notes):
        pn = score_to_perf.get(int(src_idxs[i]))
        if pn is None:
            continue
        dt_b = (pn.onset_sec - float(t_nom[i])) / max(0.06, float(local_ibis[i]))
        if abs(dt_b) > 0.75:
            continue
        aligned_mask[i] = 1.0
        target_dt[i] = float(np.clip(dt_b, -0.5, 0.5))
        raw_vels[i] = float(pn.velocity)
        target_vel_norm[i] = (float(pn.velocity) - 64.0) / 32.0
        dur_ratio = max(0.08, min(3.5, max(0.02, pn.duration_sec) / float(written_durs[i])))
        target_art[i] = float(math.log(dur_ratio))

    style = _compute_empirical_style(
        ibis=ibis,
        dt_beat=target_dt,
        vels=raw_vels,
        art_logs=target_art,
        staffs=feats["note_staff"],
        aligned_mask=aligned_mask,
        pedal_hold=target_pedal[: n_b - 1, 1],
        has_pedal=has_pedal,
    )

    return AlignedPerformanceRecord(
        piece_id=piece_id,
        canonical_work_id=piece_id,
        split=split,
        feats=feats,
        style=style,
        base_log_ibi=base_log_ibi,
        target_ibi_rel=target_ibi_rel,
        ibi_valid_mask=ibi_valid_mask,
        target_dibi=target_dibi,
        dibi_valid_mask=dibi_valid_mask,
        target_pedal=target_pedal,
        has_pedal=1.0 if has_pedal else 0.0,
        target_dt_beat=target_dt,
        target_vel_norm=target_vel_norm,
        target_art_log_ratio=target_art,
        note_aligned_mask=aligned_mask,
    )


def load_extra_aligned_shards(
    extra_dir: Path,
    *,
    protected_works: set,
    manifest_path: Optional[Path] = None,
    external_license: str = "all",
    max_perfs_per_work: int = 4,
    max_records: Optional[int] = None,
) -> List[AlignedPerformanceRecord]:
    """Optional loader for external aligned score+performance shards (supports Bet A compiled_v1 + custom `.jsonl.gz`)."""
    extra_dir = Path(extra_dir)
    if not extra_dir.is_dir():
        return []
    records: List[AlignedPerformanceRecord] = []
    if (extra_dir / "external_corpus_manifest.json").is_file():
        from ..external_corpus import iter_external_asap_pieces
        from ..splits import canonical_work_id as _canon_wid

        for ep in iter_external_asap_pieces(
            extra_dir,
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=max_perfs_per_work,
            load_score_alignment=True,
        ):
            wid = _canon_wid(ep.composer, ep.title).strip().lower()
            if protected_works and ((not wid) or (wid in protected_works)):
                continue
            al = build_aligned_record_from_asap(ep, canonical_work_id=wid, split="train")
            if al is not None:
                records.append(al)
                if max_records is not None and len(records) >= max_records:
                    return records
        return records

    for sp in sorted(extra_dir.glob("*.jsonl.gz")):
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                wid = str(rec.get("canonical_work_id", "")).strip().lower()
                # Fail closed: when a protected-work denylist is active, reject missing/protected IDs!
                if protected_works and ((not wid) or (wid in protected_works)):
                    continue
                bars = [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                snotes = [ScoreNote(float(n[0]), float(n[1]), int(n[2]), int(n[3]), int(n[4])) for n in rec["score_notes"]]
                pnotes = [
                    NoteEvent(float(p[0]), float(p[1]), int(p[2]), int(p[3]), str(p[4]) if len(p) > 4 else "")
                    for p in rec["perf_notes"]
                ]
                peds = [PedalInterval(float(pd[0]), float(pd[1]), float(pd[2]) if len(pd) > 2 else 1.0) for pd in rec.get("pedals", [])]
                beats = [float(b) for b in rec["beats_sec"]]
                p2s = [None if x is None else int(x) for x in rec["perf_to_score_idx"]]
                synth = SynthPerformance(
                    notes=pnotes,
                    pedals=peds,
                    beats_sec=beats,
                    downbeats_sec=[],
                    beat_types=["b"] * len(beats),
                    time_signatures=[],
                    offset_semantics=0.0,
                    perf_to_score_idx=p2s,
                )
                al = build_aligned_record_from_synth(bars, snotes, synth, piece_id=str(rec.get("piece_id", "ext")), split="train")
                if al is not None:
                    records.append(al)
                    if max_records is not None and len(records) >= max_records:
                        return records
    return records


def load_asap_renderer_pools(
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Optional[Path] = None,
    *,
    extra_aligned_dir: Optional[Path] = None,
    external_license: str = "all",
    require_robust: bool = True,
    max_pieces: Optional[int] = None,
) -> Tuple[List[AlignedPerformanceRecord], List[AlignedPerformanceRecord]]:
    """Load strictly work-disjoint `(train_records, dev_records)` from `(n)ASAP` (never `heldout_eval`)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    allowed_rows = {
        r["piece_id"]: r
        for r in manifest["rows"]
        if r["split"] in ("train", "internal_dev")
    }
    protected_works = {
        str(r["canonical_work_id"]).strip().lower()
        for r in manifest["rows"]
        if r["split"] in ("heldout_eval", "excluded_overlap", "internal_dev")
    }

    anns = load_annotations_json(asap_dir)
    entries = [
        e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns)
        if e.piece_id in allowed_rows and (not require_robust or e.robust_note_alignment)
    ]

    train_recs: List[AlignedPerformanceRecord] = []
    dev_recs: List[AlignedPerformanceRecord] = []

    for idx, e in enumerate(entries, start=1):
        row = allowed_rows[e.piece_id]
        sp = row["split"]
        piece = load_asap_piece(
            e,
            asap_dir,
            maestro_dir,
            annotations=anns,
            load_score_alignment=True,
            use_sustain_extended_midi=False,  # Raw key-up articulation matching v0.5.0 --finger-release!
        )
        rec = build_aligned_record_from_asap(piece, canonical_work_id=row["canonical_work_id"], split=sp)
        if rec is None:
            continue
        if sp == "train":
            train_recs.append(rec)
        elif sp == "internal_dev":
            dev_recs.append(rec)
        if max_pieces is not None and (len(train_recs) + len(dev_recs)) >= max_pieces:
            break

    if extra_aligned_dir is not None and Path(extra_aligned_dir).is_dir():
        ext_recs = load_extra_aligned_shards(
            extra_aligned_dir,
            protected_works=protected_works,
            manifest_path=manifest_path,
            external_license=external_license,
        )
        train_recs.extend(ext_recs)
        print(f"Added {len(ext_recs)} external aligned training records from {extra_aligned_dir}", flush=True)

    return train_recs, dev_recs


def sample_renderer_batch(
    pool: Sequence[AlignedPerformanceRecord],
    batch_size: int,
    max_notes: int,
    max_beats: int,
    rng: np.random.Generator,
    *,
    style_dropout_prob: float = 0.20,
    bucket_dropout_prob: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Sample a `[B, ...]` training batch of aligned score + performance windows."""
    items: List[Dict[str, np.ndarray]] = []
    n_pool = len(pool)

    for _ in range(batch_size):
        rec = pool[int(rng.integers(0, n_pool))]
        n_b_total = len(rec.feats["beat_qs"])
        if n_b_total > max_beats:
            b_start = int(rng.integers(0, n_b_total - max_beats + 1))
            b_end = b_start + max_beats
        else:
            b_start = 0
            b_end = n_b_total

        nb_idx = rec.feats["note_beat_idx"]
        in_range = np.where((nb_idx >= b_start) & (nb_idx < b_end))[0]
        if len(in_range) > max_notes:
            # Keep contiguous sub-window of beats so all notes inside fit
            last_b = int(nb_idx[in_range[max_notes - 1]]) + 1
            b_end = max(b_start + 1, min(b_end, last_b))
            in_range = np.where((nb_idx >= b_start) & (nb_idx < b_end))[0][:max_notes]

        # Style conditioning with dropout so Bayes Critic works cleanly with neutral/marginalized styles
        st = rec.style
        if rng.random() < bucket_dropout_prob:
            b_id = 3
        else:
            b_id = st.steadiness_bucket
        if rng.random() < style_dropout_prob:
            eff_style = PerformanceStyle(steadiness_bucket=b_id)
        else:
            z = st.to_style_z() + rng.normal(0.0, 0.06, size=(8,)).astype(np.float32)
            eff_style = PerformanceStyle(
                steadiness_bucket=b_id,
                tempo_offset_log=float(z[0]),
                rubato_scale=float(z[1]),
                vel_mean_norm=float(z[2]),
                vel_std_norm=float(z[3]),
                artic_log_mean=float(z[4]),
                roll_tendency=float(z[5]),
                hand_async=float(z[6]),
                pedal_density=float(z[7]),
            )

        win = pack_renderer_window(
            rec.feats,
            b_start,
            b_end,
            in_range,
            max_notes=max_notes,
            max_beats=max_beats,
            style=eff_style,
        )

        # Pack aligned targets into the same static shapes
        nb = b_end - b_start
        nn = len(in_range)
        t_ibi = np.zeros((max_beats,), dtype=np.float32)
        m_ibi = np.zeros((max_beats,), dtype=np.float32)
        t_dibi = np.zeros((max_beats,), dtype=np.float32)
        m_dibi = np.zeros((max_beats,), dtype=np.float32)
        t_ped = np.zeros((max_beats, 2), dtype=np.float32)

        t_ibi[:nb] = rec.target_ibi_rel[b_start:b_end]
        m_ibi[:nb] = rec.ibi_valid_mask[b_start:b_end]
        t_dibi[:nb] = rec.target_dibi[b_start:b_end]
        m_dibi[:nb] = rec.dibi_valid_mask[b_start:b_end]
        t_ped[:nb] = rec.target_pedal[b_start:b_end]

        t_dt = np.zeros((max_notes,), dtype=np.float32)
        t_vel = np.zeros((max_notes,), dtype=np.float32)
        t_art = np.zeros((max_notes,), dtype=np.float32)
        m_al = np.zeros((max_notes,), dtype=np.float32)
        if nn > 0:
            t_dt[:nn] = rec.target_dt_beat[in_range]
            t_vel[:nn] = rec.target_vel_norm[in_range]
            t_art[:nn] = rec.target_art_log_ratio[in_range]
            m_al[:nn] = rec.note_aligned_mask[in_range]

        win["target_base_log_ibi"] = np.float32(rec.base_log_ibi)
        win["target_ibi_rel"] = t_ibi
        win["ibi_valid_mask"] = m_ibi
        win["target_dibi"] = t_dibi
        win["dibi_valid_mask"] = m_dibi
        win["target_pedal"] = t_ped
        win["has_pedal_mask"] = np.float32(rec.has_pedal)
        win["target_dt_beat"] = t_dt
        win["target_vel_norm"] = t_vel
        win["target_art_log_ratio"] = t_art
        win["note_aligned_mask"] = m_al
        items.append(win)

    return {k: np.stack([it[k] for it in items], axis=0) for k in items[0].keys()}


def make_renderer_train_step(
    graphdef,
    rest_state,
    tx: optax.GradientTransformation,
    *,
    ema_decay: float = 0.999,
):
    """Build a JIT-compiled pure functional train step with Muon + EMA."""

    @jax.jit
    def train_step(params_state, opt_state, ema_state, batch, rng_key):
        def loss_fn(p_state):
            model = nnx.merge(graphdef, p_state, rest_state)
            outs = model(batch, deterministic=False, rngs=nnx.Rngs(dropout=rng_key))
            return compute_renderer_loss(outs, batch)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params_state)
        updates, new_opt_state = tx.update(grads, opt_state, params_state)
        new_params = optax.apply_updates(params_state, updates)
        new_ema = jax.tree.map(
            lambda e, p: ema_decay * e + (1.0 - ema_decay) * p,
            ema_state,
            new_params,
        )
        return new_params, new_opt_state, new_ema, metrics

    return train_step


def evaluate_renderer_pool(
    model: ExpressiveRendererNNX,
    dev_pool: Sequence[AlignedPerformanceRecord],
    *,
    batch_size: int = 16,
    max_items: int = 128,
) -> Dict[str, float]:
    """Evaluate exact validation NLL on `internal_dev` aligned performances."""
    if not dev_pool:
        return {"val_total": 0.0}
    cfg = model.config
    rng = np.random.default_rng(0)
    sub = list(dev_pool[:max_items])
    # Evaluate deterministically on the opening window of each dev piece with neutral style
    # (zero target-derived steadiness conditioning, matching inference-time critic evaluation!).
    items: List[Dict[str, np.ndarray]] = []
    for rec in sub:
        n_b = min(cfg.max_beats, len(rec.feats["beat_qs"]))
        in_range = np.where(rec.feats["note_beat_idx"] < n_b)[0][: cfg.max_notes]
        st = PerformanceStyle(steadiness_bucket=3)
        win = pack_renderer_window(rec.feats, 0, n_b, in_range, max_notes=cfg.max_notes, max_beats=cfg.max_beats, style=st)
        nn = len(in_range)
        t_ibi = np.zeros((cfg.max_beats,), dtype=np.float32)
        m_ibi = np.zeros((cfg.max_beats,), dtype=np.float32)
        t_dibi = np.zeros((cfg.max_beats,), dtype=np.float32)
        m_dibi = np.zeros((cfg.max_beats,), dtype=np.float32)
        t_ped = np.zeros((cfg.max_beats, 2), dtype=np.float32)
        t_ibi[:n_b] = rec.target_ibi_rel[:n_b]
        m_ibi[:n_b] = rec.ibi_valid_mask[:n_b]
        t_dibi[:n_b] = rec.target_dibi[:n_b]
        m_dibi[:n_b] = rec.dibi_valid_mask[:n_b]
        t_ped[:n_b] = rec.target_pedal[:n_b]

        t_dt = np.zeros((cfg.max_notes,), dtype=np.float32)
        t_vel = np.zeros((cfg.max_notes,), dtype=np.float32)
        t_art = np.zeros((cfg.max_notes,), dtype=np.float32)
        m_al = np.zeros((cfg.max_notes,), dtype=np.float32)
        if nn > 0:
            t_dt[:nn] = rec.target_dt_beat[in_range]
            t_vel[:nn] = rec.target_vel_norm[in_range]
            t_art[:nn] = rec.target_art_log_ratio[in_range]
            m_al[:nn] = rec.note_aligned_mask[in_range]

        win["target_base_log_ibi"] = np.float32(rec.base_log_ibi)
        win["target_ibi_rel"] = t_ibi
        win["ibi_valid_mask"] = m_ibi
        win["target_dibi"] = t_dibi
        win["dibi_valid_mask"] = m_dibi
        win["target_pedal"] = t_ped
        win["has_pedal_mask"] = np.float32(rec.has_pedal)
        win["target_dt_beat"] = t_dt
        win["target_vel_norm"] = t_vel
        win["target_art_log_ratio"] = t_art
        win["note_aligned_mask"] = m_al
        items.append(win)

    del rng
    sums: Dict[str, float] = {}
    n_tot = 0
    for b0 in range(0, len(items), batch_size):
        chunk = items[b0 : b0 + batch_size]
        batch_jax = {k: jnp.asarray(np.stack([it[k] for it in chunk], axis=0)) for k in chunk[0].keys()}
        outs = model(batch_jax, deterministic=True)
        _, metrics = compute_renderer_loss(outs, batch_jax)
        bs = len(chunk)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v) * bs
        n_tot += bs

    return {f"val_{k}": v / max(1, n_tot) for k, v in sums.items()}


def train_expressive_renderer(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Optional[Path],
    output_dir: Path,
    extra_aligned_dir: Optional[Path] = None,
    external_license: str = "all",
    num_steps: int = 10000,
    warmup_steps: int = 500,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-2,
    eval_every: int = 500,
    d_model: int = 256,
    num_heads: int = 8,
    num_note_layers: int = 6,
    num_beat_layers: int = 2,
    ffn_mult: int = 4,
    num_ibi_mix: int = 2,
    max_notes: int = RENDERER_MAX_NOTES,
    max_beats: int = RENDERER_MAX_BEATS,
    dropout_rate: float = 0.12,
    compute_dtype: str = "bfloat16",
    ema_decay: float = 0.999,
    seed: int = 42,
) -> Path:
    """Train `ExpressiveRendererNNX` on `(n)ASAP` `train` (+ optional external aligned corpora)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if compute_dtype == "bfloat16":
        jax.config.update("jax_default_matmul_precision", "bfloat16")

    train_pool, dev_pool = load_asap_renderer_pools(
        manifest_path=manifest_path,
        asap_dir=asap_dir,
        maestro_dir=maestro_dir,
        extra_aligned_dir=extra_aligned_dir,
        external_license=external_license,
    )
    if not train_pool:
        raise RuntimeError("No aligned training pieces loaded for ExpressiveRendererNNX")
    if not dev_pool:
        raise RuntimeError(
            "Validation pool (`internal_dev`) is empty; refusing to select checkpoints on training data."
        )
    print(
        f"Loaded aligned renderer pools: train={len(train_pool)} performances, internal_dev={len(dev_pool)} performances",
        flush=True,
    )

    train_cfg = ExpressiveRendererConfig(
        max_notes=max_notes,
        max_beats=max_beats,
        d_model=d_model,
        num_heads=num_heads,
        num_note_layers=num_note_layers,
        num_beat_layers=num_beat_layers,
        ffn_mult=ffn_mult,
        num_ibi_mix=num_ibi_mix,
        dropout_rate=dropout_rate,
        compute_dtype=compute_dtype,
    )
    eval_cfg = ExpressiveRendererConfig(
        max_notes=max_notes,
        max_beats=max_beats,
        d_model=d_model,
        num_heads=num_heads,
        num_note_layers=num_note_layers,
        num_beat_layers=num_beat_layers,
        ffn_mult=ffn_mult,
        num_ibi_mix=num_ibi_mix,
        dropout_rate=0.0,
        compute_dtype="float32",
    )

    model = ExpressiveRendererNNX(train_cfg, rngs=nnx.Rngs(seed))
    n_params = count_parameters(model)
    print(f"ExpressiveRendererNNX initialized: {n_params:,} params ({n_params / 1e6:.2f}M), dtype={compute_dtype}", flush=True)

    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)

    eval_tmpl = ExpressiveRendererNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.05,
        peak_value=lr,
        warmup_steps=min(warmup_steps, max(1, num_steps // 10)),
        decay_steps=max(2, num_steps),
        end_value=lr * 0.02,
    )
    tx = build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=1.0)
    opt_state = tx.init(params_state)
    train_step = make_renderer_train_step(graphdef, rest_state, tx, ema_decay=ema_decay)

    rng = np.random.default_rng(seed)
    base_key = jax.random.PRNGKey(seed)
    best_val = float("inf")
    best_path = output_dir / "expressive_renderer_best.pkl"
    history: List[dict] = []
    t0 = time.perf_counter()

    for step in range(1, num_steps + 1):
        batch_np = sample_renderer_batch(train_pool, batch_size, max_notes, max_beats, rng)
        batch_jax = jax.device_put(batch_np)
        step_key = jax.random.fold_in(base_key, step)
        params_state, opt_state, ema_state, metrics = train_step(
            params_state, opt_state, ema_state, batch_jax, step_key
        )

        if step == 1 or step % 200 == 0 or step == num_steps:
            dt = time.perf_counter() - t0
            m_py = {k: float(v) for k, v in metrics.items()}
            print(
                f"step {step:5d}/{num_steps} ({dt:6.1f}s, {dt / step * 1000.0:5.1f}ms/st) | "
                f"tot={m_py['total']:.4f} base={m_py['base_ibi']:.3f} ibi={m_py['ibi_mdn']:.3f} "
                f"dibi={m_py['dibi']:.3f} dt={m_py['dt_beat']:.3f} vel={m_py['velocity']:.3f} "
                f"art={m_py['articulation']:.3f} ped={m_py['pedal']:.3f}",
                flush=True,
            )

        if step % eval_every == 0 or step == num_steps:
            ema_model = nnx.merge(eval_gd, ema_state, eval_rest)
            val_m = evaluate_renderer_pool(ema_model, dev_pool, batch_size=min(16, batch_size))
            val_tot = float(val_m.get("val_total", float("inf")))
            rec = {"step": step, **val_m}
            history.append(rec)
            print(
                f"  [DEV step {step}] val_tot={val_tot:.4f} ibi={val_m.get('val_ibi_mdn', 0.0):.3f} "
                f"dt={val_m.get('val_dt_beat', 0.0):.3f} vel={val_m.get('val_velocity', 0.0):.3f} "
                f"art={val_m.get('val_articulation', 0.0):.3f} ped={val_m.get('val_pedal', 0.0):.3f}",
                flush=True,
            )
            if val_tot < best_val:
                best_val = val_tot
                save_renderer_checkpoint(
                    best_path,
                    ema_model,
                    eval_cfg,
                    {"step": step, "n_params": n_params, "val_metrics": val_m, "train_cfg": asdict(train_cfg)},
                )
            (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train Neural Expressive Performance Renderer (`ExpressiveRendererNNX`).")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--extra-aligned-dir", type=Path, default=None, help="Optional Bet A external aligned `.jsonl.gz` shard dir.")
    p.add_argument("--external-license", type=str, default="all", choices=("all", "cc_by", "nc"), help="License filter for Bet A compiled corpus.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/expressive_renderer_v1_run"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-note-layers", type=int, default=6)
    p.add_argument("--num-beat-layers", type=int, default=2)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--num-ibi-mix", type=int, default=2)
    p.add_argument("--max-notes", type=int, default=RENDERER_MAX_NOTES)
    p.add_argument("--max-beats", type=int, default=RENDERER_MAX_BEATS)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--compute-dtype", type=str, default="bfloat16", choices=("float32", "bfloat16"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train_expressive_renderer(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir if args.maestro_dir.is_dir() else None,
        extra_aligned_dir=args.extra_aligned_dir,
        external_license=args.external_license,
        output_dir=args.output_dir,
        num_steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_note_layers=args.num_note_layers,
        num_beat_layers=args.num_beat_layers,
        ffn_mult=args.ffn_mult,
        num_ibi_mix=args.num_ibi_mix,
        max_notes=args.max_notes,
        max_beats=args.max_beats,
        dropout_rate=args.dropout,
        compute_dtype=args.compute_dtype,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

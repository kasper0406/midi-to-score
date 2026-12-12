"""Flax NNX training, evaluation, Hann-window stitching, and calibration for Model 1 (Beat/Downbeat/IBI/Metre)."""

from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from ..asap_loader import (
    list_asap_entries,
    load_annotations_json,
    load_asap_piece,
)
from ..transcribe import AudioTranscriber, load_cached_transcription
from ..types import AsapPiece, NoteEvent, PedalInterval, TimeSignature
from .features import (
    build_model1_targets,
    encode_piece_frames,
    extract_global_context_frames,
    slice_model1_global_window,
    slice_model1_window,
)
from .model1_nnx import Model1Config, SymbolicBeatTrackerNNX, build_muon_optimizer, count_parameters
from .synth import ScoreBar, ScoreNote, extract_rubato_bank, synthesize_expressive_performance
from .vocab import (
    EVENT_DOWNBEAT,
    EVENT_NO_EVENT,
    EVENT_OTHER_BEAT,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_HOP_FRAMES,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_STRIDE,
    M1_TOKENS,
    M1_WINDOW_FRAMES,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)


@dataclass
class CachedPieceData:
    piece_id: str
    canonical_work_id: str
    split: str
    source_kind: str  # 'asap_clean', 'asap_v040', 'asap_degraded'
    steadiness: str
    has_ts_change: bool
    is_rare_metre: bool
    offset_semantics: float
    duration_sec: float
    notes: List[NoteEvent]
    pedals: List[PedalInterval]
    x: Optional[np.ndarray]  # [T, 192] float16 (populated for dev; train encodes augmented windows on the fly)
    targets: Optional[Dict[str, np.ndarray]]
    beats_sec: List[float]
    downbeats_sec: List[float]
    beat_types: List[str]
    time_signatures: List[Tuple[float, TimeSignature, int]]
    license_tag: str = "nc"
    corpus_source: str = "asap"


def _pack_piece_for_ram(
    piece: AsapPiece,
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    split: str,
    source_kind: str,
    canonical_work_id: str,
    steadiness: str,
    offset_semantics: float,
    precompute_frames: bool = False,
    include_cluster_periodicity: bool = False,
) -> CachedPieceData:
    dur_sec = max(
        float(piece.duration_sec),
        float(piece.beats_sec[-1]) if piece.beats_sec else 0.0,
        max((n.offset_sec for n in notes), default=0.0),
    )
    x_arr: Optional[np.ndarray] = None
    targets: Optional[Dict[str, np.ndarray]] = None
    if precompute_frames:
        x_f32 = encode_piece_frames(
            notes,
            pedals,
            offset_semantics=offset_semantics,
            has_pedal_channel=True,
            total_duration_sec=dur_sec,
            include_cluster_periodicity=include_cluster_periodicity,
        )
        targets = build_model1_targets(
            x_f32.shape[0],
            piece.beats_sec,
            piece.downbeats_sec,
            piece.beat_types,
            piece.time_signatures,
        )
        x_arr = x_f32.astype(np.float16)

    primary_ts = piece.primary_time_signature.label
    rare = primary_ts not in ("4/4", "3/4", "2/4")
    return CachedPieceData(
        piece_id=piece.piece_id,
        canonical_work_id=canonical_work_id,
        split=split,
        source_kind=source_kind,
        steadiness=steadiness,
        has_ts_change=len(piece.time_signatures) > 1,
        is_rare_metre=rare,
        offset_semantics=float(offset_semantics),
        duration_sec=dur_sec,
        notes=list(notes),
        pedals=list(pedals),
        x=x_arr,
        targets=targets,
        beats_sec=list(piece.beats_sec),
        downbeats_sec=list(piece.downbeats_sec),
        beat_types=list(piece.beat_types),
        time_signatures=list(piece.time_signatures),
    )


def load_asap_training_pool(
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Optional[Path] = None,
    degraded_cache_dir: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
    v050_cache_dir: Optional[Path] = None,
    v050_checkpoint_dir: Optional[Path] = None,
    *,
    splits: Sequence[str] = ("train", "internal_dev"),
    include_cluster_periodicity: bool = False,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
) -> Dict[str, List[CachedPieceData]]:
    """Load pre-encoded 50 Hz tensors for `(n)ASAP` train & internal_dev (clean + cached v0.5.0/v0.4.0 + degraded)."""
    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            asap_train_mode=True,
        )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows_by_id = {r["piece_id"]: r for r in manifest["rows"] if r["split"] in splits}

    anns = load_annotations_json(asap_dir)
    entries = [
        e for e in list_asap_entries(asap_dir, maestro_dir, annotations=anns)
        if e.piece_id in rows_by_id
    ]

    v040_probe = (
        AudioTranscriber(checkpoint_dir, cache_dir=v040_cache_dir, pedal_extend_threshold=None, decoder="rust")
        if (v040_cache_dir is not None and checkpoint_dir is not None)
        else None
    )
    v050_probe = (
        AudioTranscriber(
            v050_checkpoint_dir,
            cache_dir=v050_cache_dir,
            pedal_extend_threshold=None,
            decoder="rust",
            finger_release=True,
        )
        if (v050_cache_dir is not None and v050_checkpoint_dir is not None)
        else None
    )
    deg_probe = (
        AudioTranscriber(checkpoint_dir, cache_dir=degraded_cache_dir, pedal_extend_threshold=None, decoder="rust")
        if (degraded_cache_dir is not None and checkpoint_dir is not None)
        else None
    )

    pools: Dict[str, List[CachedPieceData]] = {
        "train_clean": [],
        "train_v050": [],
        "train_v040": [],
        "train_degraded": [],
        "dev_clean": [],
        "dev_v050": [],
        "dev_v040": [],
    }

    for idx, e in enumerate(entries, start=1):
        row = rows_by_id[e.piece_id]
        sp = row["split"]
        if sp == "train" and exclusion_filter is not None and exclusion_filter.is_excluded(
            row["canonical_work_id"], asap_train_mode=True
        ):
            continue
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=False)

        clean_item = _pack_piece_for_ram(
            piece,
            piece.notes,
            piece.pedals,
            split=sp,
            source_kind="asap_clean",
            canonical_work_id=row["canonical_work_id"],
            steadiness=row["steadiness_bucket"],
            offset_semantics=0.0,
            precompute_frames=(sp != "train"),
            include_cluster_periodicity=include_cluster_periodicity,
        )
        pools["train_clean" if sp == "train" else "dev_clean"].append(clean_item)

        if v050_probe is not None:
            cpath5 = v050_probe.cache_path_for(e.piece_id)
            if cpath5 is not None and cpath5.is_file():
                tx5_notes, tx5_peds, _ = load_cached_transcription(cpath5)
                v050_item = _pack_piece_for_ram(
                    piece,
                    tx5_notes,
                    tx5_peds,
                    split=sp,
                    source_kind="asap_v050_fr",
                    canonical_work_id=row["canonical_work_id"],
                    steadiness=row["steadiness_bucket"],
                    offset_semantics=0.0,
                    precompute_frames=(sp != "train"),
                    include_cluster_periodicity=include_cluster_periodicity,
                )
                pools["train_v050" if sp == "train" else "dev_v050"].append(v050_item)

        if v040_probe is not None:
            cpath = v040_probe.cache_path_for(e.piece_id)
            if cpath is not None and cpath.is_file():
                tx_notes, tx_peds, _ = load_cached_transcription(cpath)
                v040_item = _pack_piece_for_ram(
                    piece,
                    tx_notes,
                    tx_peds,
                    split=sp,
                    source_kind="asap_v040",
                    canonical_work_id=row["canonical_work_id"],
                    steadiness=row["steadiness_bucket"],
                    offset_semantics=1.0,
                    precompute_frames=(sp != "train"),
                    include_cluster_periodicity=include_cluster_periodicity,
                )
                pools["train_v040" if sp == "train" else "dev_v040"].append(v040_item)

        if sp == "train" and deg_probe is not None:
            dpath = deg_probe.cache_path_for(e.piece_id)
            if dpath is not None and dpath.is_file():
                dg_notes, dg_peds, _ = load_cached_transcription(dpath)
                deg_item = _pack_piece_for_ram(
                    piece,
                    dg_notes,
                    dg_peds,
                    split=sp,
                    source_kind="asap_degraded",
                    canonical_work_id=row["canonical_work_id"],
                    steadiness=row["steadiness_bucket"],
                    offset_semantics=1.0,
                    precompute_frames=False,
                )
                pools["train_degraded"].append(deg_item)

        if idx % 200 == 0 or idx == len(entries):
            print(
                f"Encoded {idx}/{len(entries)} ASAP pieces "
                f"(train clean={len(pools['train_clean'])}, v050={len(pools['train_v050'])}, "
                f"v040={len(pools['train_v040'])}, deg={len(pools['train_degraded'])}; "
                f"dev clean={len(pools['dev_clean'])}, v050={len(pools['dev_v050'])}, v040={len(pools['dev_v040'])})",
                flush=True,
            )

    return pools


def load_pdmx_scores(
    pdmx_clean_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    max_scores: Optional[int] = None,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
) -> List[Tuple[List[ScoreBar], List[ScoreNote], bool]]:
    """Load manifest-verified filtered PDMX scores from `.jsonl.gz` shards into lightweight tuples."""
    from .pdmx_filter import resolve_pdmx_shards

    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
        )

    pdmx_clean_dir = Path(pdmx_clean_dir)
    if not pdmx_clean_dir.is_dir():
        return []
    shard_paths = resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path)
    scores: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if exclusion_filter is not None and exclusion_filter.is_record_excluded(rec):
                    continue
                bars = [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                notes = [ScoreNote(float(n[0]), float(n[1]), int(n[2]), int(n[3]), int(n[4])) for n in rec["notes"]]
                ts_set = {(b.ts_num, b.ts_den) for b in bars}
                is_rare = (len(ts_set) > 1) or any(t not in ((4, 4), (3, 4), (2, 4)) for t in ts_set)
                scores.append((bars, notes, is_rare))
                if max_scores is not None and len(scores) >= max_scores:
                    return scores
    return scores


def extract_pdmx_ts_segments(
    bars: Sequence[ScoreBar],
) -> List[Tuple[Tuple[int, int], int, int]]:
    """Return contiguous time-signature segments `((ts_num, ts_den), start_bar, end_bar_excl)`."""
    if not bars:
        return []
    segs: List[Tuple[Tuple[int, int], int, int]] = []
    cur_ts = (int(bars[0].ts_num), int(bars[0].ts_den))
    cur_start = 0
    for idx in range(1, len(bars)):
        ts_k = (int(bars[idx].ts_num), int(bars[idx].ts_den))
        if ts_k != cur_ts:
            segs.append((cur_ts, cur_start, idx))
            cur_ts = ts_k
            cur_start = idx
    segs.append((cur_ts, cur_start, len(bars)))
    return segs


def is_eligible_multi_ts_score(
    bars: Sequence[ScoreBar],
    *,
    min_segment_bars: int = 2,
    clean_spurious: bool = True,
    require_all_segments: bool = True,
) -> bool:
    """Return True if a score has >=2 TS segments meeting contiguous `min_segment_bars`."""
    from .synth import clean_spurious_short_ts_bars

    use_bars = clean_spurious_short_ts_bars(bars) if clean_spurious else list(bars)
    segs = extract_pdmx_ts_segments(use_bars)
    if len(segs) < 2:
        return False
    min_b = max(1, int(min_segment_bars))
    if require_all_segments:
        return all((end_i - start_i) >= min_b for _ts, start_i, end_i in segs)
    return any(
        ((segs[k][2] - segs[k][1]) >= min_b and (segs[k + 1][2] - segs[k + 1][1]) >= min_b)
        for k in range(len(segs) - 1)
    )


def get_pdmx_eligible_transition_quarters(
    bars: Sequence[ScoreBar],
    *,
    min_segment_bars: int = 2,
    clean_spurious: bool = True,
) -> List[float]:
    """Return quarter-note onset positions of TS boundaries with `>=min_segment_bars` on both sides."""
    from .synth import clean_spurious_short_ts_bars

    use_bars = clean_spurious_short_ts_bars(bars) if clean_spurious else list(bars)
    segs = extract_pdmx_ts_segments(use_bars)
    if len(segs) < 2:
        return []
    min_b = max(1, int(min_segment_bars))
    out_q: List[float] = []
    for k in range(len(segs) - 1):
        len_prev = segs[k][2] - segs[k][1]
        len_next = segs[k + 1][2] - segs[k + 1][1]
        if len_prev >= min_b and len_next >= min_b:
            out_q.append(float(use_bars[segs[k + 1][1]].start_q))
    return out_q


def canonical_pdmx_dedup_key(
    bars: Sequence[ScoreBar],
    notes: Sequence[ScoreNote],
    metadata: Optional[dict] = None,
) -> str:
    """Compute canonical metadata or transposition-normalized structural dedup key for a PDMX score."""
    from .pdmx_filter import _canonical_surname, _norm_text

    if metadata is not None:
        title_norm = _norm_text(str(metadata.get("title", "")))
        composer_raw = str(metadata.get("composer", ""))
        surname = _canonical_surname(composer_raw) if composer_raw.strip() else ""
        wid = str(metadata.get("canonical_work_id", "")).strip()
        if title_norm:
            return f"ct:{surname}::{title_norm}" if surname else f"t:{title_norm}"
        if wid:
            # Ignore empty/untitled canonical_work_id placeholders like "::" or "chopin::"
            wid_title_part = wid.split("::", 1)[1].strip() if "::" in wid else wid
            if wid_title_part and _norm_text(wid_title_part):
                return f"wid:{wid}"

    segs = extract_pdmx_ts_segments(bars)
    seg_sig = [(ts[0], ts[1], end_i - start_i) for ts, start_i, end_i in segs[:24]]
    bar_sig = [(int(b.ts_num), int(b.ts_den), round(float(b.len_q), 2)) for b in bars[:24]]
    sorted_notes = sorted(notes, key=lambda n: (float(n.onset_q), int(n.pitch), float(n.dur_q)))
    p0 = int(sorted_notes[0].pitch) if sorted_notes else 0
    note_sig = [
        (round(float(n.onset_q), 3), round(float(n.dur_q), 3), int(n.pitch) - p0)
        for n in sorted_notes[:64]
    ]
    raw_sig = json.dumps(
        {
            "n_bars": len(bars),
            "n_notes": len(notes),
            "segs": seg_sig,
            "bars": bar_sig,
            "notes": note_sig,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]
    return f"sig:{digest}"


def filter_and_dedup_pdmx_scores(
    scores: Sequence[Tuple[List[ScoreBar], List[ScoreNote], bool]],
    *,
    records_meta: Optional[Sequence[Optional[dict]]] = None,
    multi_ts_only: bool = False,
    min_segment_bars: int = 2,
    dedup: bool = True,
    clean_spurious: bool = True,
) -> Tuple[List[Tuple[List[ScoreBar], List[ScoreNote], bool]], Dict[str, int]]:
    """Filter PDMX multi-TS scores to `>=min_segment_bars` segments and deduplicate deterministically."""
    from .synth import clean_spurious_short_ts_bars

    kept_by_key: Dict[str, Tuple[int, Tuple[List[ScoreBar], List[ScoreNote], bool]]] = {}
    passthrough: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    n_eligible_multi = 0
    n_dropped_micro = 0
    n_dedup_removed = 0

    for idx, (bars, notes, is_rare) in enumerate(scores):
        use_bars = clean_spurious_short_ts_bars(bars) if clean_spurious else list(bars)
        segs = extract_pdmx_ts_segments(use_bars)
        is_multi = len(segs) >= 2
        if multi_ts_only and not is_multi:
            continue
        if is_multi:
            if not is_eligible_multi_ts_score(
                use_bars,
                min_segment_bars=min_segment_bars,
                clean_spurious=False,
                require_all_segments=True,
            ):
                n_dropped_micro += 1
                continue
            n_eligible_multi += 1
            meta = records_meta[idx] if (records_meta is not None and idx < len(records_meta)) else None
            ts_set = {(b.ts_num, b.ts_den) for b in use_bars}
            recomputed_rare = (len(ts_set) > 1) or any(t not in ((4, 4), (3, 4), (2, 4)) for t in ts_set)
            entry = (use_bars, list(notes), bool(is_rare or recomputed_rare))
            if dedup:
                dkey = canonical_pdmx_dedup_key(use_bars, notes, meta)
                prev = kept_by_key.get(dkey)
                if prev is not None:
                    n_dedup_removed += 1
                    # Deterministically keep the fuller arrangement (more notes; earliest on tie)
                    if len(notes) > len(prev[1][1]):
                        kept_by_key[dkey] = (idx, entry)
                else:
                    kept_by_key[dkey] = (idx, entry)
            else:
                kept_by_key[f"idx:{idx}"] = (idx, entry)
        else:
            meta = records_meta[idx] if (records_meta is not None and idx < len(records_meta)) else None
            entry = (use_bars, list(notes), bool(is_rare))
            if dedup:
                dkey = canonical_pdmx_dedup_key(use_bars, notes, meta)
                prev = kept_by_key.get(dkey)
                if prev is not None:
                    n_dedup_removed += 1
                    if len(notes) > len(prev[1][1]):
                        kept_by_key[dkey] = (idx, entry)
                else:
                    kept_by_key[dkey] = (idx, entry)
            else:
                passthrough.append(entry)

    out_entries = list(passthrough) + [item for _idx, item in sorted(kept_by_key.values(), key=lambda v: v[0])]
    stats = {
        "input": len(scores),
        "eligible_multi_ts": n_eligible_multi,
        "dropped_micro_split": n_dropped_micro,
        "dedup_removed": n_dedup_removed,
        "kept": len(out_entries),
    }
    return out_entries, stats


def load_pdmx_multi_ts_scores(
    pdmx_clean_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    max_scores: Optional[int] = None,
    min_segment_bars: int = 2,
    dedup: bool = True,
    multi_ts_only: bool = True,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
) -> List[Tuple[List[ScoreBar], List[ScoreNote], bool]]:
    """Incrementally load filtered & canonical-deduplicated PDMX scores with bounded memory."""
    from .pdmx_filter import resolve_pdmx_shards
    from .synth import clean_spurious_short_ts_bars

    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
        )

    pdmx_clean_dir = Path(pdmx_clean_dir)
    if not pdmx_clean_dir.is_dir():
        return []
    cap = int(max_scores) if max_scores is not None else None
    if cap is not None and cap <= 0:
        return []

    shard_paths = resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path)
    kept_by_key: Dict[str, Tuple[int, Tuple[List[ScoreBar], List[ScoreNote], bool]]] = {}
    passthrough: List[Tuple[List[ScoreBar], List[ScoreNote], bool]] = []
    idx = 0

    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if exclusion_filter is not None and exclusion_filter.is_record_excluded(rec):
                    continue
                bars = [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                use_bars = clean_spurious_short_ts_bars(bars)
                segs = extract_pdmx_ts_segments(use_bars)
                is_multi = len(segs) >= 2
                if multi_ts_only and not is_multi:
                    continue
                if is_multi and not is_eligible_multi_ts_score(
                    use_bars,
                    min_segment_bars=min_segment_bars,
                    clean_spurious=False,
                    require_all_segments=True,
                ):
                    continue

                notes = [ScoreNote(float(n[0]), float(n[1]), int(n[2]), int(n[3]), int(n[4])) for n in rec["notes"]]
                ts_set = {(b.ts_num, b.ts_den) for b in use_bars}
                is_rare = (len(ts_set) > 1) or any(t not in ((4, 4), (3, 4), (2, 4)) for t in ts_set)
                entry = (use_bars, notes, bool(is_rare))

                if dedup:
                    meta = {
                        "title": rec.get("title", ""),
                        "composer": rec.get("composer", ""),
                        "canonical_work_id": rec.get("canonical_work_id", ""),
                    }
                    dkey = canonical_pdmx_dedup_key(use_bars, notes, meta)
                    prev = kept_by_key.get(dkey)
                    if prev is not None:
                        if len(notes) > len(prev[1][1]):
                            kept_by_key[dkey] = (prev[0], entry)
                    else:
                        kept_by_key[dkey] = (idx, entry)
                        idx += 1
                        if cap is not None and len(kept_by_key) >= cap:
                            return [item for _i, item in sorted(kept_by_key.values(), key=lambda v: v[0])]
                else:
                    passthrough.append(entry)
                    if cap is not None and len(passthrough) >= cap:
                        return passthrough

    if dedup:
        return [item for _i, item in sorted(kept_by_key.values(), key=lambda v: v[0])]
    return passthrough


def slice_score_window_centered(
    bars: Sequence[ScoreBar],
    notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    target_window_sec: float = 40.0,
    min_segment_bars: int = 2,
) -> Tuple[List[ScoreBar], List[ScoreNote]]:
    """Slice a contiguous `(bars, notes)` window centered around an eligible TS boundary with offset jitter."""
    if not bars:
        return [], []
    trans_q = get_pdmx_eligible_transition_quarters(bars, min_segment_bars=min_segment_bars, clean_spurious=False)
    if not trans_q:
        return list(bars), list(notes)

    pick_q = float(trans_q[int(rng.integers(0, len(trans_q)))])
    med_bar_q = float(np.median([max(1.0, float(b.len_q)) for b in bars]))
    est_q_span = max(8.0 * med_bar_q, float(target_window_sec) * 1.75)
    total_q_span = float(bars[-1].start_q + bars[-1].len_q) - float(bars[0].start_q)
    if total_q_span <= est_q_span:
        return list(bars), list(notes)

    left_frac = float(rng.uniform(0.25, 0.75))
    q_lo = max(float(bars[0].start_q), pick_q - left_frac * est_q_span)
    q_hi = min(float(bars[-1].start_q + bars[-1].len_q), q_lo + est_q_span)
    q_lo = max(float(bars[0].start_q), q_hi - est_q_span)

    sel_bars = [
        b for b in bars if (float(b.start_q + b.len_q) > q_lo + 1e-4 and float(b.start_q) < q_hi - 1e-4)
    ]
    if len(sel_bars) < max(2, 2 * min_segment_bars):
        return list(bars), list(notes)

    q_base = float(sel_bars[0].start_q)
    q_end = float(sel_bars[-1].start_q + sel_bars[-1].len_q)
    rebased_bars = [
        ScoreBar(float(b.start_q) - q_base, float(b.len_q), int(b.ts_num), int(b.ts_den))
        for b in sel_bars
    ]
    rebased_notes: List[ScoreNote] = []
    for n in notes:
        n_on = float(n.onset_q)
        if q_base - 1e-4 <= n_on < q_end - 1e-4:
            on_r = max(0.0, n_on - q_base)
            dur_r = max(0.05, min(float(n.dur_q), (q_end - q_base) - on_r))
            rebased_notes.append(ScoreNote(on_r, dur_r, int(n.pitch), int(n.staff), int(n.voice)))
    return rebased_bars, rebased_notes


def _protected_global_bin_range(
    local_start_frame: int,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
    global_tokens: int = 192,
    global_stride: int = M1_GLOBAL_STRIDE,
) -> Tuple[int, int, int]:
    """Return `(g_start, loc_lo, loc_hi)` protecting every coarse bin overlapping `[start, start + window_frames)`."""
    start_f = int(local_start_frame) - (int(local_start_frame) % M1_STRIDE)
    center_g = (start_f + window_frames // 2) // global_stride
    g_start = center_g - (global_tokens // 2)
    prot_g_lo = start_f // global_stride
    prot_g_hi = ((start_f + window_frames - 1) // global_stride) + 1
    loc_lo = max(0, prot_g_lo - g_start)
    loc_hi = min(global_tokens, prot_g_hi - g_start)
    return g_start, loc_lo, loc_hi


def _sample_global_crop_frame_bounds(
    local_start_frame: int,
    rng: np.random.Generator,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
    global_tokens: int = 192,
    global_stride: int = M1_GLOBAL_STRIDE,
    prob: float = 0.20,
) -> Optional[Tuple[int, int]]:
    """Sample pre-encoding `(keep_start_frame, keep_end_frame)` simulating a standalone shorter clip."""
    if global_tokens <= 0 or rng.random() >= prob:
        return None
    start_f = int(local_start_frame) - (int(local_start_frame) % M1_STRIDE)
    g_start, loc_lo, loc_hi = _protected_global_bin_range(
        start_f,
        window_frames=window_frames,
        global_tokens=global_tokens,
        global_stride=global_stride,
    )
    crop_lo = int(rng.integers(0, loc_lo + 1)) if loc_lo > 0 else 0
    crop_hi = int(rng.integers(loc_hi, global_tokens + 1)) if loc_hi < global_tokens else global_tokens
    max_keep_start_f = (start_f // global_stride) * global_stride
    keep_start_f = max(0, min(max_keep_start_f, (g_start + crop_lo) * global_stride))
    keep_end_f = max(start_f + window_frames, (g_start + crop_hi) * global_stride)
    return keep_start_f, keep_end_f


def _maybe_crop_global_context(
    xg: np.ndarray,
    gm: np.ndarray,
    rng: np.random.Generator,
    *,
    local_start_frame: int = 0,
    window_frames: int = M1_WINDOW_FRAMES,
    global_stride: int = M1_GLOBAL_STRIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly crop distant global context while preserving every coarse bin overlapping the local window."""
    if rng.random() >= 0.20:
        return xg, gm
    g_len = len(gm)
    _, loc_lo, loc_hi = _protected_global_bin_range(
        local_start_frame,
        window_frames=window_frames,
        global_tokens=g_len,
        global_stride=global_stride,
    )
    crop_lo = int(rng.integers(0, loc_lo + 1)) if loc_lo > 0 else 0
    crop_hi = int(rng.integers(loc_hi, g_len + 1)) if loc_hi < g_len else g_len
    xg = xg.copy()
    gm = gm.copy()
    if crop_lo > 0:
        xg[:crop_lo] = 0.0
        gm[:crop_lo] = 0.0
    if crop_hi < g_len:
        xg[crop_hi:] = 0.0
        gm[crop_hi:] = 0.0
    return xg, gm


def _encode_and_slice_model1_window(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    beat_types: Sequence[str],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    *,
    offset_semantics: float,
    total_duration_sec: float,
    local_start_frame: int,
    rng: np.random.Generator,
    global_tokens: int = 0,
    crop_prob: float = 0.20,
    include_cluster_periodicity: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Encode local + optional global Model 1 window, applying standalone-consistent clip cropping BEFORE encoding."""
    start_f = int(local_start_frame) - (int(local_start_frame) % M1_STRIDE)
    crop_bounds = (
        _sample_global_crop_frame_bounds(start_f, rng, global_tokens=global_tokens, prob=crop_prob)
        if global_tokens > 0
        else None
    )

    if crop_bounds is not None:
        keep_start_f, keep_end_f = crop_bounds
        keep_t_lo = keep_start_f * FRAME_HOP_SEC
        keep_t_hi = keep_end_f * FRAME_HOP_SEC
        keep_len_f = max(16, keep_end_f - keep_start_f)
        enc_notes = [
            NoteEvent(
                n.onset_sec - keep_t_lo,
                min(n.offset_sec, keep_t_hi) - keep_t_lo,
                n.pitch,
                n.velocity,
                n.note_id,
            )
            for n in notes
            if n.onset_sec < keep_t_hi and n.offset_sec > keep_t_lo
        ]
        enc_pedals = [
            PedalInterval(
                p.onset_sec - keep_t_lo,
                min(p.offset_sec, keep_t_hi) - keep_t_lo,
                p.value,
            )
            for p in pedals
            if p.onset_sec < keep_t_hi and p.offset_sec > keep_t_lo
        ]
        enc_beats = [b - keep_t_lo for b in beats_sec]
        enc_dbs = [d - keep_t_lo for d in downbeats_sec]
        enc_ts: List[Tuple[float, TimeSignature, int]] = []
        if time_signatures:
            sorted_ts = sorted(time_signatures, key=lambda z: z[0])
            active_ts = sorted_ts[0]
            for ts_e in sorted_ts:
                if ts_e[0] <= keep_t_lo + 1e-3:
                    active_ts = ts_e
                else:
                    break
            enc_ts.append((0.0, active_ts[1], active_ts[2]))
            for ts_t, ts_o, bpb in sorted_ts:
                if keep_t_lo + 1e-3 < ts_t <= keep_t_hi + 1.0:
                    enc_ts.append((ts_t - keep_t_lo, ts_o, bpb))
        enc_dur = min(keep_t_hi - keep_t_lo, max(0.5, total_duration_sec - keep_t_lo))
        local_in_clip = start_f - keep_start_f
    else:
        keep_len_f = None
        enc_notes = list(notes)
        enc_pedals = list(pedals)
        enc_beats = list(beats_sec)
        enc_dbs = list(downbeats_sec)
        enc_ts = list(time_signatures)
        enc_dur = max(0.5, total_duration_sec)
        local_in_clip = start_f

    x_full = encode_piece_frames(
        enc_notes,
        enc_pedals,
        offset_semantics=offset_semantics,
        has_pedal_channel=True,
        total_duration_sec=enc_dur,
        include_cluster_periodicity=include_cluster_periodicity,
    )
    if keep_len_f is not None and x_full.shape[0] > keep_len_f:
        x_full = x_full[:keep_len_f]

    targets = build_model1_targets(
        x_full.shape[0],
        enc_beats,
        enc_dbs,
        beat_types,
        enc_ts,
        compute_ibi_soft=False,
    )
    xw, mw, tw = slice_model1_window(x_full, targets, local_in_clip)
    if global_tokens > 0:
        g_full = extract_global_context_frames(x_full)
        xg, gm = slice_model1_global_window(g_full, local_in_clip, global_tokens=global_tokens)
        return xw, mw, tw, xg, gm
    return xw, mw, tw, None, None


def _build_piece_rubato_warp_map(
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    rng: np.random.Generator,
    *,
    config: Optional[object] = None,
):
    """Build strictly monotonic 1C piece-level tempo-curve warp `(b_new, fwd_fn, inv_fn)`."""
    from .rubato_aug import (
        RubatoTrajectoryConfig,
        integrate_beats_sec,
        sample_accelerando_rubato_ibis,
        sample_fermata_recovery_ibis,
    )

    b_orig = np.asarray(beats_sec, dtype=np.float64).copy()
    n_b = len(b_orig)
    if n_b < 6:
        ident = lambda t: float(t)  # noqa: E731
        return b_orig, ident, ident

    # Guarantee strict monotonicity for exact inverse interpolation
    for idx in range(1, n_b):
        if b_orig[idx] <= b_orig[idx - 1] + 1e-4:
            b_orig[idx] = b_orig[idx - 1] + 1e-4

    cfg = config if isinstance(config, RubatoTrajectoryConfig) else RubatoTrajectoryConfig(mode="mixed")
    beat_qs = np.arange(n_b, dtype=np.float64)
    if downbeats_sec:
        db_arr = np.sort(np.asarray(downbeats_sec, dtype=np.float64))
        ins = np.searchsorted(db_arr, b_orig)
        dl = np.where(ins > 0, np.abs(b_orig - db_arr[np.maximum(0, ins - 1)]), 1e9)
        dr = np.where(ins < db_arr.size, np.abs(b_orig - db_arr[np.minimum(db_arr.size - 1, ins)]), 1e9)
        is_db = (np.minimum(dl, dr) <= 0.025).tolist()
    else:
        is_db = [False] * n_b

    base_ibi = float(np.median(np.maximum(0.10, np.diff(b_orig))))
    mode = cfg.mode
    if mode == "mixed" or mode not in ("accelerando", "rubato_arch", "fermata_recovery", "composite"):
        mode = ("accelerando", "rubato_arch", "fermata_recovery", "composite")[int(rng.integers(0, 4))]

    if mode in ("accelerando", "rubato_arch"):
        ibis, _ = sample_accelerando_rubato_ibis(beat_qs, is_db, base_ibi, rng, mode=mode, config=cfg)
    elif mode == "fermata_recovery":
        ibis, _ = sample_fermata_recovery_ibis(beat_qs, is_db, base_ibi, rng, config=cfg)
    else:
        ibis_a, _ = sample_accelerando_rubato_ibis(beat_qs, is_db, base_ibi, rng, mode="rubato_arch", config=cfg)
        ibis_f, _ = sample_fermata_recovery_ibis(beat_qs, is_db, base_ibi, rng, config=cfg)
        ibis = np.clip(
            ibis_a * (ibis_f / max(0.10, base_ibi)),
            float(cfg.min_ibi_sec),
            float(cfg.fermata_max_ibi_sec),
        )

    b_new = integrate_beats_sec(beat_qs, ibis, t0=float(b_orig[0]), min_step_sec=0.10)
    slope_lo = max(0.25, min(4.0, (b_new[1] - b_new[0]) / max(1e-4, b_orig[1] - b_orig[0])))
    slope_hi = max(0.25, min(4.0, (b_new[-1] - b_new[-2]) / max(1e-4, b_orig[-1] - b_orig[-2])))
    t0_o, t1_o = float(b_orig[0]), float(b_orig[-1])
    t0_n, t1_n = float(b_new[0]), float(b_new[-1])

    def fwd(t: float) -> float:
        tf = float(t)
        if tf < t0_o:
            return t0_n + (tf - t0_o) * slope_lo
        if tf > t1_o:
            return t1_n + (tf - t1_o) * slope_hi
        return float(np.interp(tf, b_orig, b_new))

    def inv(u: float) -> float:
        uf = float(u)
        if uf < t0_n:
            return t0_o + (uf - t0_n) / slope_lo
        if uf > t1_n:
            return t1_o + (uf - t1_n) / slope_hi
        return float(np.interp(uf, b_new, b_orig))

    return b_new, fwd, inv


def warp_performance_with_rubato_curve(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    rng: np.random.Generator,
    *,
    config: Optional[object] = None,
) -> Tuple[
    List[NoteEvent],
    List[PedalInterval],
    List[float],
    List[float],
    List[Tuple[float, TimeSignature, int]],
]:
    """Apply piece-level 1C tempo-curve warping with exact `(notes, pedals, beats, downbeats, TS)` alignment."""
    if len(beats_sec) < 6:
        return (
            list(notes),
            list(pedals),
            [float(b) for b in beats_sec],
            [float(d) for d in downbeats_sec],
            list(time_signatures),
        )
    _b_new, fwd, _inv = _build_piece_rubato_warp_map(beats_sec, downbeats_sec, rng, config=config)
    w_beats = [fwd(float(b)) for b in beats_sec]
    w_dbs = [fwd(float(d)) for d in downbeats_sec]
    w_ts = [(max(0.0, fwd(float(t_s))), ts_o, int(bpb)) for (t_s, ts_o, bpb) in time_signatures]
    w_notes: List[NoteEvent] = []
    for n in notes:
        on_w = max(0.0, fwd(float(n.onset_sec)))
        off_src = n.offset_sec if math.isfinite(n.offset_sec) else (n.onset_sec + 0.1)
        off_w = max(on_w + 0.02, fwd(float(off_src)))
        w_notes.append(NoteEvent(on_w, off_w, int(n.pitch), int(n.velocity), n.note_id))
    w_peds: List[PedalInterval] = []
    for p in pedals:
        ps = max(0.0, fwd(float(p.onset_sec)))
        pe = max(ps + 0.02, fwd(float(p.offset_sec)))
        w_peds.append(PedalInterval(ps, pe, int(p.value)))
    return w_notes, w_peds, w_beats, w_dbs, w_ts


def apply_sparse_opening_thinning(
    notes: Sequence[NoteEvent],
    beats_sec: Sequence[float],
    rng: np.random.Generator,
    *,
    window_start_sec: float = 0.0,
    max_sparse_beats: int = 3,
) -> List[NoteEvent]:
    """Hold earliest anchor attack(s) smoothly across opening `1..max_sparse_beats` beats without mid-piece corruption."""
    win_beats = sorted(float(b) for b in beats_sec if float(b) >= float(window_start_sec) - 0.05)
    if len(win_beats) < 8 or len(notes) < 10:
        return list(notes)
    max_k = min(max(1, int(max_sparse_beats)), len(win_beats) - 5)
    if max_k < 1:
        return list(notes)
    k = int(rng.integers(1, max_k + 1))
    open_lo = win_beats[0] - 0.05
    open_hi = win_beats[k] - 0.02
    in_open = [n for n in notes if open_lo <= n.onset_sec < open_hi]
    outside = [n for n in notes if not (open_lo <= n.onset_sec < open_hi)]
    if len(in_open) < 2 or sum(1 for n in outside if n.onset_sec >= open_hi) < 8:
        return list(notes)
    in_open_sorted = sorted(in_open, key=lambda n: (float(n.onset_sec), int(n.pitch)))
    earliest_t = float(in_open_sorted[0].onset_sec)
    first_chord = [n for n in in_open_sorted if abs(float(n.onset_sec) - earliest_t) <= 0.03]
    keep = [first_chord[0]] if len(first_chord) == 1 else [first_chord[0], first_chord[-1]]
    sustained_keep = [
        NoteEvent(
            float(n.onset_sec),
            max(float(n.offset_sec), open_hi),
            int(n.pitch),
            int(n.velocity),
            n.note_id,
        )
        for n in keep
    ]
    out_notes = outside + sustained_keep
    out_notes.sort(key=lambda n: (float(n.onset_sec), int(n.pitch)))
    return out_notes


def _sample_window_from_cached(
    item: CachedPieceData,
    rng: np.random.Generator,
    *,
    global_tokens: int = 0,
    include_cluster_periodicity: bool = False,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    sparse_opening_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Sample a 30.72 s training window (plus optional ~123 s centered global context) with online augmentations."""
    win_sec = M1_WINDOW_FRAMES * FRAME_HOP_SEC  # 30.72 s

    # Piece-level synthetic trajectory replacement is reserved for synthetic PDMX scores;
    # cached human ASAP/external performances preserve their real expressive timing.
    warp_fn = None
    inv_warp_fn = None
    eff_duration_sec = float(item.duration_sec)

    # 80% time-stretch in [0.78x, 1.30x], 20% exact 1.0x
    if rng.random() < 0.80:
        stretch = float(math.exp(rng.uniform(math.log(0.78), math.log(1.30))))
    else:
        stretch = 1.0

    # Gentle smooth local rubato warp (+/- 6% sinusoidal) on 45% of samples
    use_warp = bool(rng.random() < 0.45)
    warp_amp = float(rng.uniform(0.02, 0.06)) if use_warp else 0.0
    warp_freq = float(rng.uniform(0.5, 1.5)) * (2.0 * math.pi / win_sec)
    warp_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    src_span = win_sec / stretch
    if eff_duration_sec <= src_span:
        t_lo = 0.0
    elif boundary_crop_prob > 0.0 and len(item.time_signatures) > 1 and rng.random() < float(boundary_crop_prob):
        sorted_ts_raw = sorted(item.time_signatures, key=lambda z: z[0])
        pick_chg = sorted_ts_raw[int(rng.integers(1, len(sorted_ts_raw)))]
        t_chg = float(warp_fn(pick_chg[0])) if warp_fn is not None else float(pick_chg[0])
        frac = float(rng.uniform(0.20, 0.80))
        t_lo = max(0.0, min(eff_duration_sec - src_span, t_chg - frac * src_span))
    else:
        t_lo = float(rng.uniform(0.0, eff_duration_sec - src_span))
    t_hi = t_lo + src_span

    # Piecewise-smooth local hesitation / fermata / phrase-end ritard warp (25% of samples, gentler amplitude)
    hesitations: List[Tuple[float, float, float]] = []  # (center_u, width_u, delay_sec)
    if rng.random() < 0.25:
        eff_win_sec = min(win_sec, max(2.0, (eff_duration_sec - t_lo) * stretch))
        n_hes = int(rng.integers(1, 3))
        for k in range(n_hes):
            if n_hes == 1:
                c_lo, c_hi = 0.12 * eff_win_sec, 0.88 * eff_win_sec
            elif k == 0:
                c_lo, c_hi = 0.10 * eff_win_sec, 0.46 * eff_win_sec
            else:
                c_lo, c_hi = 0.54 * eff_win_sec, 0.90 * eff_win_sec
            center_u = float(rng.uniform(c_lo, max(c_lo + 0.05, c_hi)))
            width_u = float(rng.uniform(0.5, 1.8))
            delay_sec = float(rng.uniform(0.10, 0.50))
            hesitations.append((center_u, width_u, delay_sec))
    total_hes_delay = sum(d for _, _, d in hesitations)

    if global_tokens > 0:
        ctx_pad_frames = max(0, (global_tokens * M1_GLOBAL_STRIDE - M1_WINDOW_FRAMES) // 2)
        ctx_pad_sec = ctx_pad_frames * FRAME_HOP_SEC
        lead_out_sec = min(ctx_pad_sec, t_lo * stretch)
        lead_frames = (int(math.floor(lead_out_sec * FRAME_RATE_HZ)) // M1_STRIDE) * M1_STRIDE
        lead_sec = lead_frames * FRAME_HOP_SEC
        tail_sec = ctx_pad_sec
    else:
        lead_frames = 0
        lead_sec = 0.0
        tail_sec = 0.0

    def map_t(t: float) -> float:
        tw = warp_fn(t) if warp_fn is not None else t
        u0 = (tw - t_lo) * stretch
        u = u0
        if use_warp:
            # Smooth strictly monotonic warp (derivative 1 + warp_amp * cos(...) >= 0.94 > 0)
            u = u + (warp_amp / warp_freq) * (math.sin(warp_freq * u0 + warp_phase) - math.sin(warp_phase))
        if hesitations:
            # Smooth strictly monotonic tanh-ramp local stretches (derivative > 0 everywhere)
            for c_u, w_u, d_sec in hesitations:
                u = u + 0.5 * d_sec * (1.0 + math.tanh(2.0 * (u0 - c_u) / w_u))
        return u + lead_sec

    # Online pitch transposition [-6, +6] semitones, velocity scaling, & tiny onset micro-jitter
    pitch_shift = int(rng.integers(-6, 7))
    vel_scale = float(rng.uniform(0.84, 1.16))
    jitter_std = float(rng.uniform(0.0, 0.005))

    # Realistic human execution imperfection (28% of samples): gentler note dropout (2-5.5%),
    # LH/RH hand asynchrony (+/-12-26 ms) or slight chord roll, and 0.5-1.5% stray/stumble ghost notes
    if rng.random() < 0.28:
        drop_rate = float(rng.uniform(0.02, 0.055))
        stumble_rate = float(rng.uniform(0.005, 0.015))
        async_mode = float(rng.random())
        if async_mode < 0.55:
            hand_async = float(rng.uniform(0.012, 0.026)) * (1.0 if rng.random() < 0.5 else -1.0)
            roll_slope = 0.0
        elif async_mode < 0.85:
            hand_async = 0.0
            roll_slope = float(rng.uniform(0.0005, 0.0015)) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            hand_async = float(rng.uniform(0.010, 0.022)) * (1.0 if rng.random() < 0.5 else -1.0)
            roll_slope = float(rng.uniform(0.0004, 0.0010)) * (1.0 if rng.random() < 0.5 else -1.0)
    else:
        drop_rate = 0.0
        stumble_rate = 0.0
        hand_async = 0.0
        roll_slope = 0.0

    w_src_lo = t_lo - (lead_sec + 2.0 + total_hes_delay) / stretch
    w_src_hi = t_hi + (tail_sec + 2.0) / stretch
    src_lo = float(inv_warp_fn(w_src_lo)) if inv_warp_fn is not None else w_src_lo
    src_hi = float(inv_warp_fn(w_src_hi)) if inv_warp_fn is not None else w_src_hi
    max_out_sec = lead_sec + win_sec + tail_sec

    stumble_offsets = (-2, -1, -1, 1, 1, 2, -12, 12)
    w_notes: List[NoteEvent] = []
    for n in item.notes:
        if not math.isfinite(n.onset_sec):
            continue
        off_src = n.offset_sec if math.isfinite(n.offset_sec) else (n.onset_sec + 0.1)
        if off_src < src_lo or n.onset_sec > src_hi:
            continue
        p = n.pitch + pitch_shift
        if not (21 <= p <= 108):
            continue
        if drop_rate > 0.0 and rng.random() < drop_rate:
            continue
        async_dt = 0.0
        if hand_async != 0.0:
            async_dt += 0.5 * hand_async if p >= 60 else -0.5 * hand_async
        if roll_slope != 0.0:
            async_dt += max(-0.045, min(0.045, roll_slope * (p - 60)))
        on = map_t(n.onset_sec) + async_dt + (float(rng.normal(0.0, jitter_std)) if jitter_std > 0.0 else 0.0)
        off = map_t(off_src) + async_dt
        if off <= 0.0 or on >= max_out_sec + 0.5:
            continue
        off = max(on + 0.02, off)
        vel = max(1, min(127, int(round(n.velocity * vel_scale))))
        w_notes.append(NoteEvent(on, off, p, vel, n.note_id))

        if on >= 0.0 and stumble_rate > 0.0 and rng.random() < stumble_rate:
            gp = p + stumble_offsets[int(rng.integers(0, len(stumble_offsets)))]
            if 21 <= gp <= 108:
                g_on = on + float(rng.uniform(-0.025, 0.035))
                if 0.0 <= g_on < max_out_sec + 0.5:
                    g_off = max(g_on + 0.02, g_on + float(rng.uniform(0.03, 0.14)))
                    g_vel = max(8, min(vel, int(round(vel * float(rng.uniform(0.35, 0.65))))))
                    w_notes.append(NoteEvent(g_on, g_off, gp, g_vel, f"st_{n.note_id}"))

    w_pedals: List[PedalInterval] = []
    for ped in item.pedals:
        if ped.offset_sec < src_lo or ped.onset_sec > src_hi:
            continue
        ps = map_t(ped.onset_sec)
        pe = map_t(ped.offset_sec)
        if pe > max(0.0, ps) + 0.02 and pe > ps + 0.02 and ps < max_out_sec + 0.5:
            w_pedals.append(PedalInterval(ps, pe, ped.value))

    # Map beats, downbeats, beat_types keeping 1-beat context before/after local window for clean IBI & phase!
    beat_src_pad = (5.0 + total_hes_delay) / stretch
    w_beat_lo = float(inv_warp_fn(t_lo - beat_src_pad)) if inv_warp_fn is not None else (t_lo - beat_src_pad)
    w_beat_hi = float(inv_warp_fn(t_hi + beat_src_pad)) if inv_warp_fn is not None else (t_hi + beat_src_pad)
    w_beats: List[float] = []
    w_btypes: List[str] = []
    for i, b in enumerate(item.beats_sec):
        if w_beat_lo <= b <= w_beat_hi:
            bt = map_t(b)
            if lead_sec - 3.0 <= bt <= lead_sec + win_sec + 3.0:
                w_beats.append(bt)
                w_btypes.append(item.beat_types[i] if i < len(item.beat_types) else "b")

    w_dbs: List[float] = []
    for db in item.downbeats_sec:
        if w_beat_lo <= db <= w_beat_hi:
            dbt = map_t(db)
            if lead_sec - 3.0 <= dbt <= lead_sec + win_sec + 3.0:
                w_dbs.append(dbt)

    if sparse_opening_prob > 0.0 and t_lo <= 1e-6 and rng.random() < float(sparse_opening_prob):
        w_notes = apply_sparse_opening_thinning(
            w_notes,
            w_beats,
            rng,
            window_start_sec=lead_sec,
            max_sparse_beats=1,
        )

    # Preserve active time signature at local window start (lead_sec) plus any mid-window TS changes
    w_ts: List[Tuple[float, TimeSignature, int]] = []
    if item.time_signatures:
        sorted_ts = sorted(item.time_signatures, key=lambda z: z[0])
        active_ts = sorted_ts[0]
        for ts_entry in sorted_ts:
            if map_t(ts_entry[0]) <= lead_sec + 1e-3:
                active_ts = ts_entry
            else:
                break
        w_ts.append((0.0, active_ts[1], active_ts[2]))
        for ts_t, ts_o, bpb in sorted_ts:
            mt = map_t(ts_t)
            if lead_sec + 1e-3 < mt <= lead_sec + win_sec + 1.0:
                w_ts.append((max(0.0, mt), ts_o, bpb))

    return _encode_and_slice_model1_window(
        w_notes,
        w_pedals,
        w_beats,
        w_dbs,
        w_btypes,
        w_ts,
        offset_semantics=item.offset_semantics,
        total_duration_sec=min(max_out_sec, max(0.5, map_t(item.duration_sec))),
        local_start_frame=lead_frames,
        rng=rng,
        global_tokens=global_tokens,
        include_cluster_periodicity=include_cluster_periodicity,
    )


def _sample_window_from_pdmx(
    pdmx_scores: Sequence[Tuple[List[ScoreBar], List[ScoreNote], bool]],
    rng: np.random.Generator,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    *,
    global_tokens: int = 0,
    pdmx_rare_indices: Optional[Sequence[int]] = None,
    pdmx_common_indices: Optional[Sequence[int]] = None,
    rare_metre_prob: float = 0.48,
    include_cluster_periodicity: bool = False,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    sparse_opening_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    # Sample 45-50% rare/compound/non-4/4 metres from PDMX instead of discarding `is_rare`!
    if pdmx_rare_indices is None or pdmx_common_indices is None:
        rare_idx = [i for i, sc in enumerate(pdmx_scores) if sc[2]]
        common_idx = [i for i, sc in enumerate(pdmx_scores) if not sc[2]]
    else:
        rare_idx = pdmx_rare_indices
        common_idx = pdmx_common_indices

    if rare_idx and common_idx:
        if rng.random() < float(rare_metre_prob):
            idx = int(rare_idx[int(rng.integers(0, len(rare_idx)))])
        else:
            idx = int(common_idx[int(rng.integers(0, len(common_idx)))])
    elif rare_idx:
        idx = int(rare_idx[int(rng.integers(0, len(rare_idx)))])
    else:
        idx = int(rng.integers(0, len(pdmx_scores)))
    bars, notes, _is_rare = pdmx_scores[idx]
    orig_n_bars = len(bars)
    orig_n_beats = 0
    if sparse_opening_prob > 0.0:
        from .synth import _build_score_beat_grid

        orig_n_beats = len(_build_score_beat_grid(bars)[0])
    tgt_sec = (global_tokens * M1_GLOBAL_STRIDE * FRAME_HOP_SEC + 2.0) if global_tokens > 0 else (M1_WINDOW_FRAMES * FRAME_HOP_SEC)
    use_b_crop = bool(boundary_crop_prob > 0.0 and rng.random() < float(boundary_crop_prob))
    eff_tgt_sec: Optional[float] = tgt_sec
    if use_b_crop and get_pdmx_eligible_transition_quarters(bars):
        bars, notes = slice_score_window_centered(bars, notes, rng, target_window_sec=max(40.0, tgt_sec))
        eff_tgt_sec = None

    if rubato_aug_prob > 0.0 and rng.random() < float(rubato_aug_prob):
        from .rubato_aug import RubatoTrajectoryConfig

        perf = synthesize_expressive_performance(
            bars,
            notes,
            rng,
            rubato_bank=rubato_bank,
            target_window_sec=eff_tgt_sec,
            rubato_aug_config=RubatoTrajectoryConfig(mode="mixed"),
            corrupt_transcription=False,
            corruption_config=None,
        )
    else:
        perf = synthesize_expressive_performance(
            bars, notes, rng, rubato_bank=rubato_bank, target_window_sec=eff_tgt_sec
        )
    max_t = max(
        float(perf.beats_sec[-1]) if perf.beats_sec else 0.0,
        max((n.offset_sec for n in perf.notes), default=0.0),
        max((p.offset_sec for p in perf.pedals), default=0.0),
    )
    total_f = max(16, int(math.ceil((max_t + 0.5) * FRAME_RATE_HZ)))
    if total_f <= M1_WINDOW_FRAMES:
        start = 0
    elif use_b_crop and len(perf.time_signatures) > 1:
        ts_pick = perf.time_signatures[int(rng.integers(1, len(perf.time_signatures)))][0]
        chg_f = int(round(float(ts_pick) * FRAME_RATE_HZ))
        win_frac = float(rng.uniform(0.20, 0.80))
        start = max(0, min(total_f - M1_WINDOW_FRAMES, chg_f - int(round(win_frac * M1_WINDOW_FRAMES))))
    else:
        start = int(rng.integers(0, total_f - M1_WINDOW_FRAMES + 1))
    start = start - (start % M1_STRIDE)
    p_notes = list(perf.notes)
    is_uncropped_opening = (
        start == 0 and len(bars) == orig_n_bars and len(perf.beats_sec) == orig_n_beats
    )
    if sparse_opening_prob > 0.0 and is_uncropped_opening and rng.random() < float(sparse_opening_prob):
        p_notes = apply_sparse_opening_thinning(
            p_notes,
            perf.beats_sec,
            rng,
            window_start_sec=float(start) * FRAME_HOP_SEC,
            max_sparse_beats=1,
        )
    return _encode_and_slice_model1_window(
        p_notes,
        perf.pedals,
        perf.beats_sec,
        perf.downbeats_sec,
        perf.beat_types,
        perf.time_signatures,
        offset_semantics=perf.offset_semantics,
        total_duration_sec=max_t,
        local_start_frame=start,
        rng=rng,
        global_tokens=global_tokens,
        include_cluster_periodicity=include_cluster_periodicity,
    )


def _group_pool_by_work(items: Sequence[CachedPieceData]) -> List[List[CachedPieceData]]:
    by_w: Dict[str, List[CachedPieceData]] = {}
    for it in items:
        by_w.setdefault(it.canonical_work_id, []).append(it)
    return list(by_w.values())


def _resolve_source_mix_probs(
    pools: Dict[str, List[CachedPieceData]],
    pdmx_scores: Sequence[Tuple[List[ScoreBar], List[ScoreNote], bool]],
    mix_weights: Sequence[float],
) -> Tuple[List[str], List[float]]:
    """Compute normalized per-source sampling probabilities matching `sample_training_batch`."""
    if len(mix_weights) >= 5:
        w_pdmx, w_clean, w_audio, w_deg, w_ext = (
            float(mix_weights[0]),
            float(mix_weights[1]),
            float(mix_weights[2]),
            float(mix_weights[3]),
            float(mix_weights[4]),
        )
    else:
        w_pdmx, w_clean, w_audio, w_deg = (
            float(mix_weights[0]),
            float(mix_weights[1]),
            float(mix_weights[2]),
            float(mix_weights[3]),
        )
        w_ext = 0.0
    has_v050 = len(pools.get("train_v050", ())) > 0
    has_v040 = len(pools.get("train_v040", ())) > 0
    if has_v050 and has_v040:
        w_v050, w_v040 = w_audio * 0.70, w_audio * 0.30
    elif has_v050:
        w_v050, w_v040 = w_audio, 0.0
    else:
        w_v050, w_v040 = 0.0, (w_audio if has_v040 else 0.0)
    base_avail = [
        ("pdmx", w_pdmx if len(pdmx_scores) > 0 else 0.0),
        ("train_clean", w_clean if len(pools["train_clean"]) > 0 else 0.0),
        ("train_v050", w_v050),
        ("train_v040", w_v040),
        ("train_degraded", w_deg if len(pools["train_degraded"]) > 0 else 0.0),
    ]
    ext_w = w_ext if len(pools.get("train_external", ())) > 0 else 0.0
    base_tot = sum(w for _, w in base_avail)
    if ext_w > 0.0 and base_tot > 0.0:
        ext_frac = max(0.0, min(0.95, ext_w))
        base_scale = (1.0 - ext_frac) / base_tot
        avail = [(n, w * base_scale) for n, w in base_avail] + [("train_external", ext_frac)]
    else:
        avail = base_avail + [("train_external", ext_w)]
    tot_w = sum(w for _, w in avail)
    if tot_w <= 0.0:
        raise ValueError(
            f"No eligible training source pool has positive weight for mix_weights={list(mix_weights)}: avail={avail}"
        )
    probs = [w / tot_w for _, w in avail]
    names = [n for n, _ in avail]
    return names, probs


def sample_training_batch(
    pools: Dict[str, List[CachedPieceData]],
    pdmx_scores: Sequence[Tuple[List[ScoreBar], List[ScoreNote], bool]],
    batch_size: int,
    rng: np.random.Generator,
    *,
    mix_weights: Sequence[float] = (0.45, 0.25, 0.23, 0.07),
    work_buckets: Optional[Dict[str, List[List[CachedPieceData]]]] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    global_tokens: int = 0,
    global_dropout_prob: float = 0.40,
    pdmx_rare_indices: Optional[Sequence[int]] = None,
    pdmx_common_indices: Optional[Sequence[int]] = None,
    rare_metre_prob: float = 0.48,
    include_cluster_periodicity: bool = False,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    sparse_opening_prob: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Sample a work-balanced batch of `[B, 1536, 272/284]` windows (plus optional global context with 40% dropout)."""
    if pdmx_scores and (pdmx_rare_indices is None or pdmx_common_indices is None):
        pdmx_rare_indices = [i for i, sc in enumerate(pdmx_scores) if sc[2]]
        pdmx_common_indices = [i for i, sc in enumerate(pdmx_scores) if not sc[2]]
    names, probs = _resolve_source_mix_probs(pools, pdmx_scores, mix_weights)

    xs, masks, xgs, gms = [], [], [], []
    t_lists: Dict[str, List[np.ndarray]] = {}
    for _ in range(batch_size):
        src = str(rng.choice(names, p=probs))
        if src == "pdmx":
            xw, mw, tw, xg, gm = _sample_window_from_pdmx(
                pdmx_scores,
                rng,
                rubato_bank=rubato_bank,
                global_tokens=global_tokens,
                pdmx_rare_indices=pdmx_rare_indices,
                pdmx_common_indices=pdmx_common_indices,
                rare_metre_prob=rare_metre_prob,
                include_cluster_periodicity=include_cluster_periodicity,
                boundary_crop_prob=boundary_crop_prob,
                rubato_aug_prob=rubato_aug_prob,
                sparse_opening_prob=sparse_opening_prob,
            )
        else:
            if work_buckets is not None and src in work_buckets and work_buckets[src]:
                wb = work_buckets[src]
                bucket = wb[int(rng.integers(0, len(wb)))]
                item = bucket[int(rng.integers(0, len(bucket)))]
            else:
                pool = pools[src]
                item = pool[int(rng.integers(0, len(pool)))]
            xw, mw, tw, xg, gm = _sample_window_from_cached(
                item,
                rng,
                global_tokens=global_tokens,
                include_cluster_periodicity=include_cluster_periodicity,
                boundary_crop_prob=boundary_crop_prob,
                rubato_aug_prob=rubato_aug_prob,
                sparse_opening_prob=sparse_opening_prob,
            )
        xs.append(xw)
        masks.append(mw)
        if xg is not None and gm is not None:
            # 40% global-context dropout so Model 1 cannot memorize the 138 ASAP works' global signatures!
            if global_dropout_prob > 0.0 and rng.random() < global_dropout_prob:
                xg = np.zeros_like(xg)
                gm = np.zeros_like(gm)
            xgs.append(xg)
            gms.append(gm)
        for k, v in tw.items():
            t_lists.setdefault(k, []).append(v)

    batch = {
        "x": np.stack(xs, axis=0).astype(np.float16),
        "valid_mask": np.stack(masks, axis=0).astype(np.float16),
    }
    if xgs:
        batch["x_global"] = np.stack(xgs, axis=0).astype(np.float16)
        batch["global_mask"] = np.stack(gms, axis=0).astype(np.float16)
    for k, lst in t_lists.items():
        batch[k] = np.stack(lst, axis=0)
    return batch


# Module-level fork context shared copy-on-write with worker processes (populated BEFORE JAX init!)
_M1_FORK_CTX: Dict[str, object] = {}


def _m1_fork_worker(
    args_tuple: Tuple[int, int, int, Tuple[float, ...], int, bool]
) -> Dict[str, np.ndarray]:
    step_idx, seed, batch_size, mix, global_tokens, include_cluster_periodicity = args_tuple
    local_rng = np.random.default_rng(seed * 1000003 + step_idx)
    return sample_training_batch(
        _M1_FORK_CTX["pools"],  # type: ignore[arg-type]
        _M1_FORK_CTX["pdmx_scores"],  # type: ignore[arg-type]
        batch_size,
        local_rng,
        mix_weights=mix,
        work_buckets=_M1_FORK_CTX["work_buckets"],  # type: ignore[arg-type]
        rubato_bank=_M1_FORK_CTX.get("rubato_bank"),  # type: ignore[arg-type]
        global_tokens=global_tokens,
        pdmx_rare_indices=_M1_FORK_CTX.get("pdmx_rare_indices"),  # type: ignore[arg-type]
        pdmx_common_indices=_M1_FORK_CTX.get("pdmx_common_indices"),  # type: ignore[arg-type]
        include_cluster_periodicity=include_cluster_periodicity,
        boundary_crop_prob=float(_M1_FORK_CTX.get("boundary_crop_prob", 0.0)),  # type: ignore[arg-type]
        rubato_aug_prob=float(_M1_FORK_CTX.get("rubato_aug_prob", 0.0)),  # type: ignore[arg-type]
        sparse_opening_prob=float(_M1_FORK_CTX.get("sparse_opening_prob", 0.0)),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Multi-Task Loss Function (Prior-Calibrated Soft Focal BCE + Octave Contrast)
# ---------------------------------------------------------------------------
def _gaussian_peak_smooth(imp: jax.Array, sigma: float = 1.25, radius: int = 4) -> jax.Array:
    """Apply exact peak-preserving Gaussian smoothing (`sigma=1.25` frames) to `[B, T]` binary impulses."""
    out = imp
    for d in range(1, radius + 1):
        w = float(math.exp(-0.5 * (d / sigma) ** 2))
        left = jnp.pad(imp[:, :-d], ((0, 0), (d, 0))) * w
        right = jnp.pad(imp[:, d:], ((0, 0), (0, d))) * w
        out = jnp.maximum(out, jnp.maximum(left, right))
    return out


def _soft_focal_bce(logits: jax.Array, targets: jax.Array, mask: jax.Array, gamma: float = 1.5) -> jax.Array:
    """Prior-calibrated soft-target Focal BCE (`|y - p|^gamma * BCE(z, y)`), preserving true log-odds."""
    probs = jax.nn.sigmoid(logits)
    bce = optax.sigmoid_binary_cross_entropy(logits, targets)
    focal = (jnp.abs(targets - probs) ** gamma) * bce
    return jnp.sum(focal * mask) / jnp.maximum(1.0, jnp.sum(mask))


def compute_model1_loss(
    model: SymbolicBeatTrackerNNX,
    batch: Dict[str, jax.Array],
    *,
    deterministic: bool = False,
    rngs: Optional[nnx.Rngs] = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    x = batch["x"].astype(jnp.bfloat16)
    valid_mask = batch["valid_mask"].astype(jnp.float32)
    x_global = batch["x_global"].astype(jnp.bfloat16) if "x_global" in batch else None
    global_mask = batch["global_mask"].astype(jnp.float32) if "global_mask" in batch else None
    out = model(x, valid_mask, x_global, global_mask, deterministic=deterministic, rngs=rngs)

    # 1. Prior-calibrated Gaussian-smoothed (sigma=1.25) Focal BCE (gamma=1.5) for beat, downbeat & subbeat
    #    paired with a mild non-inflated 3-way CE so event_logits carry calibrated [no_event, other_beat, downbeat] log-odds.
    ev_logits = out["event_logits"].astype(jnp.float32)
    ev_tgt = batch["event"]
    ev_mask = batch["event_mask"] * valid_mask

    beat_imp = (ev_tgt != EVENT_NO_EVENT).astype(jnp.float32)
    db_imp = (ev_tgt == EVENT_DOWNBEAT).astype(jnp.float32)
    beat_soft = _gaussian_peak_smooth(beat_imp, sigma=1.25, radius=4)
    db_soft = _gaussian_peak_smooth(db_imp, sigma=1.25, radius=4)
    # Include +/-1,2 Gaussian shoulder frames around reliable beats while still masking unreliable bR zones
    soft_ev_mask = jnp.where((ev_mask > 0.5) | (beat_soft > 0.05), valid_mask, 0.0)

    # Exact marginal log-odds from 3-way event logits
    beat_logit = jnp.logaddexp(ev_logits[..., 1], ev_logits[..., 2]) - ev_logits[..., 0]
    db_logit = ev_logits[..., 2] - jnp.logaddexp(ev_logits[..., 0], ev_logits[..., 1])

    loss_beat_focal = 10.0 * _soft_focal_bce(beat_logit, beat_soft, soft_ev_mask, gamma=1.5)
    loss_db_focal = 16.0 * _soft_focal_bce(db_logit, db_soft, soft_ev_mask, gamma=1.5)

    # Mild non-inflated 3-way CE (gentle capped weights avoid +3.61 log-odds inflation!)
    ce_all = optax.softmax_cross_entropy_with_integer_labels(ev_logits, ev_tgt)
    mild_w = jnp.where(
        ev_tgt == EVENT_DOWNBEAT,
        2.5,
        jnp.where(ev_tgt == EVENT_OTHER_BEAT, 1.8, 1.0),
    )
    loss_ce_mild = jnp.sum(ce_all * mild_w * ev_mask) / jnp.maximum(1.0, jnp.sum(mild_w * ev_mask))
    loss_event = loss_beat_focal + loss_db_focal + 0.40 * loss_ce_mild

    # Auxiliary sub-beat pulse head (Gaussian soft Focal BCE, teaches beat vs subdivision separation!)
    sb_logits = out["subbeat_logits"].astype(jnp.float32)
    if "subbeat" in batch:
        sb_soft = _gaussian_peak_smooth(batch["subbeat"].astype(jnp.float32), sigma=1.25, radius=4)
        sb_mask = batch["subbeat_mask"].astype(jnp.float32) * valid_mask
        loss_subbeat = 8.0 * _soft_focal_bce(sb_logits, sb_soft, sb_mask, gamma=1.5)
    else:
        loss_subbeat = jnp.asarray(0.0, dtype=jnp.float32)

    # 2. 49-bin incoming log-IBI soft CE + explicit ±12-bin (octave) hard-negative penalty
    ibi_logits = out["ibi_logits"].astype(jnp.float32)
    ibi_mask = batch["ibi_mask"] * valid_mask
    if "ibi_soft" in batch:
        ibi_soft = batch["ibi_soft"]
    else:
        ks = jnp.arange(NUM_IBI_BINS, dtype=jnp.float32)[None, None, :]
        ibi_pos = batch["ibi_pos"][:, :, None]
        g_logits = -0.5 * ((ks - ibi_pos) / 0.6) ** 2
        ibi_soft = jax.nn.softmax(g_logits, axis=-1)
    ibi_log_probs = jax.nn.log_softmax(ibi_logits, axis=-1)
    ibi_probs = jnp.exp(ibi_log_probs)
    ibi_ce = -jnp.sum(ibi_soft * ibi_log_probs, axis=-1)

    # Hard-negative octave contrast: penalize probability mass at bin +/- 12 (half/double tempo!)
    true_bin = batch["ibi_bin"]
    bin_idx = jnp.arange(NUM_IBI_BINS, dtype=jnp.int32)[None, None, :]
    oct_neg_mask = (jnp.abs(jnp.abs(bin_idx - true_bin[:, :, None]) - 12) <= 1).astype(jnp.float32)
    oct_mass = jnp.sum(ibi_probs * oct_neg_mask, axis=-1)
    oct_pen = -jnp.log(jnp.maximum(1e-4, 1.0 - oct_mass))
    loss_ibi = jnp.sum((ibi_ce + 0.35 * oct_pen) * ibi_mask) / jnp.maximum(1.0, jnp.sum(ibi_mask))

    # 3. Continuous beat phase (sin, cos) smooth L1
    ph_pred = out["phase_sc"].astype(jnp.float32)
    ph_mask = batch["phase_mask"] * valid_mask
    ph_err = jnp.mean(optax.huber_loss(ph_pred, batch["phase_sc"], delta=0.2), axis=-1)
    loss_phase = jnp.sum(ph_err * ph_mask) / jnp.maximum(1.0, jnp.sum(ph_mask))

    # 4. Sub-frame offset Huber loss on exact beat center frames
    sf_pred = out["subframe"].astype(jnp.float32)
    sf_mask = batch["subframe_mask"] * valid_mask
    sf_err = optax.huber_loss(sf_pred, batch["subframe"], delta=0.1)
    loss_subframe = jnp.sum(sf_err * sf_mask) / jnp.maximum(1.0, jnp.sum(sf_mask))

    # 5. Bar-scale pulse grouping (10-way) & written TS (18-way) at 25 Hz with label smoothing (0.06)
    m_mask = batch["metre_mask"]
    grp_oh = jax.nn.one_hot(batch["grouping"], NUM_PULSE_GROUPINGS)
    grp_smooth = grp_oh * 0.94 + (0.06 / float(NUM_PULSE_GROUPINGS))
    grp_ce = optax.softmax_cross_entropy(out["grouping_logits"].astype(jnp.float32), grp_smooth)
    loss_grouping = jnp.sum(grp_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    wts_oh = jax.nn.one_hot(batch["written_ts"], NUM_WRITTEN_TS)
    wts_smooth = wts_oh * 0.94 + (0.06 / float(NUM_WRITTEN_TS))
    wts_ce = optax.softmax_cross_entropy(out["written_ts_logits"].astype(jnp.float32), wts_smooth)
    loss_written_ts = jnp.sum(wts_ce * m_mask) / jnp.maximum(1.0, jnp.sum(m_mask))

    # 6. Metre-change boundary BCE (upweight positive change boundaries)
    chg_logits = out["ts_change_logits"].astype(jnp.float32)
    chg_tgt = batch["ts_change"]
    chg_bce = optax.sigmoid_binary_cross_entropy(chg_logits, chg_tgt)
    chg_w = jnp.where(chg_tgt > 0.1, 3.0, 1.0) * m_mask
    loss_change = jnp.sum(chg_bce * chg_w) / jnp.maximum(1.0, jnp.sum(chg_w))

    total = (
        1.00 * loss_event
        + 0.25 * loss_subbeat
        + 0.38 * loss_ibi
        + 0.28 * loss_grouping
        + 0.16 * loss_written_ts
        + 0.18 * loss_phase
        + 0.08 * loss_change
        + 0.05 * loss_subframe
    )
    metrics = {
        "total": total,
        "event": loss_event,
        "beat_focal": loss_beat_focal,
        "db_focal": loss_db_focal,
        "subbeat": loss_subbeat,
        "ibi": loss_ibi,
        "grouping": loss_grouping,
        "written_ts": loss_written_ts,
        "phase": loss_phase,
        "subframe": loss_subframe,
        "ts_change": loss_change,
    }
    return total, metrics


@nnx.jit
def train_step(
    model: SymbolicBeatTrackerNNX,
    optimizer: nnx.Optimizer,
    batch: Dict[str, jax.Array],
) -> Dict[str, jax.Array]:
    def loss_fn(m):
        return compute_model1_loss(m, batch, deterministic=False)

    (_loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return metrics


@functools.partial(jax.jit, static_argnums=(0,))
def _pure_predict_batch_model1(
    gdef: nnx.GraphDef,
    state: nnx.State,
    x: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return nnx.merge(gdef, state)(x.astype(jnp.float32), valid_mask.astype(jnp.float32), deterministic=True)


@functools.partial(jax.jit, static_argnums=(0,))
def _pure_predict_batch_model1_global(
    gdef: nnx.GraphDef,
    state: nnx.State,
    x: jax.Array,
    valid_mask: jax.Array,
    x_global: jax.Array,
    global_mask: jax.Array,
) -> Dict[str, jax.Array]:
    return nnx.merge(gdef, state)(
        x.astype(jnp.float32),
        valid_mask.astype(jnp.float32),
        x_global.astype(jnp.float32),
        global_mask.astype(jnp.float32),
        deterministic=True,
    )


def predict_batch_model1(
    model: SymbolicBeatTrackerNNX,
    x: jax.Array,
    valid_mask: jax.Array,
) -> Dict[str, jax.Array]:
    gdef, state = nnx.split(model)
    return _pure_predict_batch_model1(gdef, state, x, valid_mask)


def predict_batch_model1_global(
    model: SymbolicBeatTrackerNNX,
    x: jax.Array,
    valid_mask: jax.Array,
    x_global: jax.Array,
    global_mask: jax.Array,
) -> Dict[str, jax.Array]:
    gdef, state = nnx.split(model)
    return _pure_predict_batch_model1_global(gdef, state, x, valid_mask, x_global, global_mask)


_ORIG_PREDICT_BATCH_MODEL1 = predict_batch_model1
_ORIG_PREDICT_BATCH_MODEL1_GLOBAL = predict_batch_model1_global


# ---------------------------------------------------------------------------
# Full-Piece Overlapping Hann-Window Stitching & Calibration
# ---------------------------------------------------------------------------
def predict_piece_model1(
    model: SymbolicBeatTrackerNNX,
    x_full: np.ndarray,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
    hop_frames: int = M1_HOP_FRAMES,
    batch_size: int = 8,
    event_temp: float = 1.0,
    event_bias: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run Model 1 over overlapping 30.72 s windows and stitch onto the piece's 50 Hz / 12.5 Hz timeline."""
    expected_dim = int(model.config.input_dim)
    if x_full.shape[1] < expected_dim:
        raise ValueError(f"Model 1 expects {expected_dim} input channels, got {x_full.shape[1]}")
    if x_full.shape[1] > expected_dim:
        x_full = x_full[:, :expected_dim]
    total_f = x_full.shape[0]
    total_tok = (total_f + M1_STRIDE - 1) // M1_STRIDE

    # Generate stride-aligned window starts covering [0, total_f) completely (including tail frames)
    starts = list(range(0, max(1, total_f - window_frames + 1), hop_frames))
    if not starts or starts[-1] + window_frames < total_f:
        raw_last = max(0, total_f - window_frames)
        last_s = ((raw_last + M1_STRIDE - 1) // M1_STRIDE) * M1_STRIDE
        if not starts or last_s != starts[-1]:
            starts.append(last_s)

    # Hann weights (clamped >= 0.05 so start/end physical frames always receive weight)
    hann_f = np.maximum(0.05, np.hanning(window_frames).astype(np.float32))
    hann_t = np.maximum(0.05, np.hanning(window_frames // M1_STRIDE).astype(np.float32))

    acc_ev = np.zeros((total_f, 3), dtype=np.float64)
    acc_ibi = np.zeros((total_f, NUM_IBI_BINS), dtype=np.float64)
    acc_ph = np.zeros((total_f, 2), dtype=np.float64)
    acc_sf = np.zeros((total_f,), dtype=np.float64)
    acc_sb = np.zeros((total_f,), dtype=np.float64)
    w_f = np.zeros((total_f,), dtype=np.float64)

    acc_grp = np.zeros((total_tok, NUM_PULSE_GROUPINGS), dtype=np.float64)
    acc_wts = np.zeros((total_tok, NUM_WRITTEN_TS), dtype=np.float64)
    acc_chg = np.zeros((total_tok,), dtype=np.float64)
    w_t = np.zeros((total_tok,), dtype=np.float64)

    x_f32 = np.asarray(x_full, dtype=np.float32)
    g_tokens = int(getattr(model.config, "global_tokens", 0))
    g_full = extract_global_context_frames(x_f32) if g_tokens > 0 else None
    use_pure_m1 = isinstance(model, nnx.Module) and (
        (predict_batch_model1_global is _ORIG_PREDICT_BATCH_MODEL1_GLOBAL)
        if g_full is not None
        else (predict_batch_model1 is _ORIG_PREDICT_BATCH_MODEL1)
    )
    m1_gdef, m1_state = nnx.split(model) if use_pure_m1 else (None, None)
    for b_start in range(0, len(starts), batch_size):
        chunk_starts = starts[b_start : b_start + batch_size]
        real_n = len(chunk_starts)
        xs, ms, xgs, gms = [], [], [], []
        for s in chunk_starts:
            xw, mw, _ = slice_model1_window(x_f32, None, s, window_frames=window_frames)
            xs.append(xw)
            ms.append(mw)
            if g_full is not None:
                xg, gm = slice_model1_global_window(
                    g_full, s, window_frames=window_frames, global_tokens=g_tokens
                )
                xgs.append(xg)
                gms.append(gm)
        # Pad chunk to compact fixed bucket `(1, 2, 4, 6, 8, ...)` so XLA compiles once per bucket without dummy FLOPs.
        pad_b = batch_size
        for b_cap in (1, 2, 4, 6, 8):
            if real_n <= b_cap <= batch_size:
                pad_b = b_cap
                break
        while len(xs) < pad_b:
            xs.append(xs[-1])
            ms.append(ms[-1])
            if g_full is not None:
                xgs.append(xgs[-1])
                gms.append(gms[-1])
        x_j = jnp.asarray(np.stack(xs))
        m_j = jnp.asarray(np.stack(ms))
        if g_full is not None:
            xg_j = jnp.asarray(np.stack(xgs))
            gm_j = jnp.asarray(np.stack(gms))
            out = (
                _pure_predict_batch_model1_global(m1_gdef, m1_state, x_j, m_j, xg_j, gm_j)
                if use_pure_m1
                else predict_batch_model1_global(model, x_j, m_j, xg_j, gm_j)
            )
        else:
            out = (
                _pure_predict_batch_model1(m1_gdef, m1_state, x_j, m_j)
                if use_pure_m1
                else predict_batch_model1(model, x_j, m_j)
            )
        ev_np = np.asarray(out["event_logits"], dtype=np.float32)[:real_n]
        ibi_lg = np.asarray(out["ibi_logits"], dtype=np.float32)[:real_n]
        ibi_lg = ibi_lg - np.max(ibi_lg, axis=-1, keepdims=True)
        ibi_exp = np.exp(ibi_lg)
        ibi_np = (ibi_exp / np.maximum(1e-12, np.sum(ibi_exp, axis=-1, keepdims=True))).astype(np.float32)
        ph_np = np.asarray(out["phase_sc"], dtype=np.float32)[:real_n]
        sf_np = np.asarray(out["subframe"], dtype=np.float32)[:real_n]
        if "subbeat_logits" in out:
            sb_lg = np.asarray(out["subbeat_logits"], dtype=np.float32)[:real_n]
            sb_np = (1.0 / (1.0 + np.exp(-np.clip(sb_lg, -30.0, 30.0)))).astype(np.float32)
        else:
            sb_np = np.zeros_like(sf_np)
        grp_np = np.asarray(out["grouping_logits"], dtype=np.float32)[:real_n]
        wts_np = np.asarray(out["written_ts_logits"], dtype=np.float32)[:real_n]
        chg_lg = np.asarray(out["ts_change_logits"], dtype=np.float32)[:real_n]
        chg_np = (1.0 / (1.0 + np.exp(-np.clip(chg_lg, -30.0, 30.0)))).astype(np.float32)

        for i, s in enumerate(chunk_starts):
            flen = min(window_frames, total_f - s)
            if flen <= 0:
                continue
            wf = hann_f[:flen]
            # At piece boundaries, give full weight to the unique covering window
            if s == 0:
                wf = np.maximum(wf, 0.5)
            if s + flen >= total_f:
                wf = np.maximum(wf, 0.5)

            acc_ev[s : s + flen] += ev_np[i, :flen] * wf[:, None]
            acc_ibi[s : s + flen] += ibi_np[i, :flen] * wf[:, None]
            acc_ph[s : s + flen] += ph_np[i, :flen] * wf[:, None]
            acc_sf[s : s + flen] += sf_np[i, :flen] * wf
            acc_sb[s : s + flen] += sb_np[i, :flen] * wf
            w_f[s : s + flen] += wf

            ts_idx = s // M1_STRIDE
            tlen = min(window_frames // M1_STRIDE, total_tok - ts_idx)
            if tlen > 0:
                wt = hann_t[:tlen]
                acc_grp[ts_idx : ts_idx + tlen] += grp_np[i, :tlen] * wt[:, None]
                acc_wts[ts_idx : ts_idx + tlen] += wts_np[i, :tlen] * wt[:, None]
                acc_chg[ts_idx : ts_idx + tlen] += chg_np[i, :tlen] * wt
                w_t[ts_idx : ts_idx + tlen] += wt

    w_f = np.maximum(w_f, 1e-6)
    w_t = np.maximum(w_t, 1e-6)

    ev_logits = (acc_ev / w_f[:, None]).astype(np.float32)
    if event_temp != 1.0:
        ev_logits = ev_logits / float(event_temp)
    if event_bias is not None:
        ev_logits = ev_logits + np.asarray(event_bias, dtype=np.float32)[None, :]
    ev_shift = ev_logits - np.max(ev_logits, axis=-1, keepdims=True)
    ev_exp = np.exp(ev_shift)
    event_probs = (ev_exp / np.sum(ev_exp, axis=-1, keepdims=True)).astype(np.float32)

    ibi_probs = (acc_ibi / w_f[:, None]).astype(np.float32)
    ibi_probs = ibi_probs / np.maximum(1e-8, np.sum(ibi_probs, axis=-1, keepdims=True))

    return {
        "event_logits": ev_logits,
        "event_probs": event_probs,
        "ibi_probs": ibi_probs,
        "phase_sc": (acc_ph / w_f[:, None]).astype(np.float32),
        "subframe": (acc_sf / w_f).astype(np.float32),
        "subbeat_probs": (acc_sb / w_f).astype(np.float32),
        "grouping_logits": (acc_grp / w_t[:, None]).astype(np.float32),
        "written_ts_logits": (acc_wts / w_t[:, None]).astype(np.float32),
        "ts_change_probs": (acc_chg / w_t).astype(np.float32),
    }


def simple_peak_pick_beats(
    event_probs: np.ndarray,
    subframe: np.ndarray,
    *,
    beat_thresh: float = 0.35,
    db_thresh: float = 0.25,
    min_gap_frames: int = 10,
) -> Tuple[List[float], List[float]]:
    """Lightweight peak-picker for fast dev monitoring during Model 1 training (before Rust reconciler)."""
    p_beat = event_probs[:, 1] + event_probs[:, 2]
    p_db = event_probs[:, 2]
    n = len(p_beat)
    beats: List[float] = []
    dbs: List[float] = []

    # Local maxima over +/-2 frames
    cands: List[Tuple[float, int]] = []
    for t in range(1, n - 1):
        if p_beat[t] >= beat_thresh and p_beat[t] >= p_beat[t - 1] and p_beat[t] >= p_beat[t + 1]:
            cands.append((float(p_beat[t]), t))
    cands.sort(reverse=True)

    selected: List[int] = []
    for _score, t in cands:
        if all(abs(t - s) >= min_gap_frames for s in selected):
            selected.append(t)
    selected.sort()

    for t in selected:
        t_sec = (t + float(subframe[t])) * FRAME_HOP_SEC
        beats.append(t_sec)
        if p_db[t] >= db_thresh and p_db[t] >= 0.45 * p_beat[t]:
            dbs.append(t_sec)
    return beats, dbs


def fit_event_calibration(
    model: SymbolicBeatTrackerNNX,
    dev_items: Sequence[CachedPieceData],
    *,
    max_items: int = 40,
) -> Tuple[float, List[float]]:
    """Fit scalar temperature + 3-class bias on `internal_dev` minimizing exact frame NLL."""
    from scipy.optimize import minimize

    logits_list, targets_list = [], []
    for item in dev_items[:max_items]:
        pred = predict_piece_model1(model, item.x)
        mask = item.targets["event_mask"] > 0.5
        logits_list.append(pred["event_logits"][mask])
        targets_list.append(item.targets["event"][mask])

    all_logits = np.concatenate(logits_list, axis=0).astype(np.float64)
    all_tgt = np.concatenate(targets_list, axis=0).astype(np.int64)

    def nll(params):
        log_t, b1, b2 = params
        temp = math.exp(max(-2.0, min(2.0, float(log_t))))
        adj = all_logits / temp
        adj[:, 1] += b1
        adj[:, 2] += b2
        m = np.max(adj, axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(adj - m), axis=-1))
        return float(np.mean(lse - adj[np.arange(len(all_tgt)), all_tgt]))

    res = minimize(nll, x0=np.array([0.0, 0.0, 0.0]), method="Nelder-Mead", options={"maxiter": 200})
    temp = float(math.exp(max(-2.0, min(2.0, float(res.x[0])))))
    bias = [0.0, float(res.x[1]), float(res.x[2])]
    return temp, bias


def _model1_work_obj(m: Dict[str, float]) -> float:
    """Compute balanced work-macro selection objective from `evaluate_model1_dev` metrics."""
    return (
        0.35 * float(m["dev_work_beat_f1"])
        + 0.30 * float(m["dev_work_db_f1"])
        + 0.15 * float(m.get("dev_work_cmlt", m["dev_cmlt"]))
        + 0.20 * float(m["dev_work_grp"])
    )


def _select_work_stratified_items(
    items: Sequence[CachedPieceData],
    max_items: int,
) -> List[CachedPieceData]:
    """Deterministically select up to `max_items` pieces round-robin across canonical works."""
    if max_items <= 0 or not items:
        return []
    if len(items) <= max_items:
        return list(items)
    by_work: Dict[str, List[CachedPieceData]] = {}
    for it in sorted(items, key=lambda x: (str(x.canonical_work_id), str(x.piece_id))):
        by_work.setdefault(str(it.canonical_work_id), []).append(it)
    work_keys = sorted(by_work.keys())
    out: List[CachedPieceData] = []
    layer = 0
    while len(out) < max_items:
        added = False
        for wk in work_keys:
            bucket = by_work[wk]
            if layer < len(bucket):
                out.append(bucket[layer])
                added = True
                if len(out) >= max_items:
                    break
        if not added:
            break
        layer += 1
    return out


def _parse_calibration_spec(
    cal: Optional[dict],
) -> Tuple[float, Optional[List[float]], "ReconcilerConfig"]:
    """Extract `(event_temp, event_bias, ReconcilerConfig)` from serialized calibration metadata."""
    from .reconciler import ReconcilerConfig

    if not isinstance(cal, dict):
        return 1.0, None, ReconcilerConfig()
    raw_t = cal.get("event_temp", 1.0)
    temp = float(raw_t if raw_t is not None else 1.0)
    raw_b = cal.get("event_bias")
    bias = [float(x) for x in raw_b] if raw_b is not None else None
    raw_rc = cal.get("reconciler_config")
    if isinstance(raw_rc, dict):
        valid_fields = set(ReconcilerConfig.__dataclass_fields__.keys())
        rc = ReconcilerConfig(**{k: v for k, v in raw_rc.items() if k in valid_fields})
    else:
        rc = ReconcilerConfig()
    return temp, bias, rc


def evaluate_model1_dev(
    model: SymbolicBeatTrackerNNX,
    dev_items: Sequence[CachedPieceData],
    *,
    max_items: int = 84,
    event_temp: float = 1.0,
    event_bias: Optional[Sequence[float]] = None,
    reconciler_cfg: Optional["ReconcilerConfig"] = None,
) -> Dict[str, float]:
    """Evaluate Model 1 + Rust semi-Markov reconciler on `internal_dev` (work-macro & perf-mean)."""
    from concurrent.futures import ThreadPoolExecutor
    import mir_eval
    from .diagnostics import compute_metre_diagnostics
    from .reconciler import ReconcilerConfig, reconcile_beats_semi_markov

    cfg = reconciler_cfg if reconciler_cfg is not None else ReconcilerConfig()
    bias_arr = np.asarray(event_bias, dtype=np.float32) if event_bias is not None else None
    items_slice = list(dev_items[:max_items])

    preds = []
    use_cp = int(model.config.input_dim) >= M1_INPUT_DIM_V7
    for item in items_slice:
        x_in = item.x if (item.x is not None and item.x.shape[1] >= int(model.config.input_dim)) else encode_piece_frames(
            item.notes,
            item.pedals,
            offset_semantics=item.offset_semantics,
            total_duration_sec=item.duration_sec,
            include_cluster_periodicity=use_cp,
        )
        preds.append(predict_piece_model1(model, x_in, batch_size=2, event_temp=event_temp, event_bias=bias_arr))

    # PyO3 Rust reconciler releases the GIL -> parallelize across threads for ~10x faster dev eval!
    def _eval_one(pair):
        item, pred = pair
        grid = reconcile_beats_semi_markov(pred, config=cfg, use_rust=True)
        est_b = np.asarray(grid.beats_sec, dtype=np.float64)
        est_db = np.asarray(grid.downbeats_sec, dtype=np.float64)
        ref_b = np.asarray(item.beats_sec, dtype=np.float64)
        ref_db = np.asarray(item.downbeats_sec, dtype=np.float64)
        bf1 = float(mir_eval.beat.f_measure(ref_b, est_b)) if len(est_b) >= 2 else 0.0
        dbf1 = float(mir_eval.beat.f_measure(ref_db, est_db)) if len(est_db) >= 1 and len(ref_db) >= 1 else 0.0
        cmlt = float(mir_eval.beat.continuity(ref_b, est_b)[1]) if len(est_b) >= 2 else 0.0
        md = compute_metre_diagnostics(item.beats_sec, item.time_signatures, grid)
        return item.canonical_work_id, bf1, dbf1, cmlt, md.pulse_grouping_acc, md.written_ts_acc

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_eval_one, zip(items_slice, preds)))

    bf1s, dbf1s, cmlts, grp_accs, wts_accs = [], [], [], [], []
    by_work: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
    for wid, bf1, dbf1, cmlt, gacc, wacc in results:
        bf1s.append(bf1)
        dbf1s.append(dbf1)
        cmlts.append(cmlt)
        grp_accs.append(gacc)
        wts_accs.append(wacc)
        by_work.setdefault(wid, []).append((bf1, dbf1, cmlt, gacc, wacc))

    w_bf1 = float(np.mean([np.mean([v[0] for v in vs]) for vs in by_work.values()])) if by_work else 0.0
    w_dbf1 = float(np.mean([np.mean([v[1] for v in vs]) for vs in by_work.values()])) if by_work else 0.0
    w_cmlt = float(np.mean([np.mean([v[2] for v in vs]) for vs in by_work.values()])) if by_work else 0.0
    w_grp = float(np.mean([np.mean([v[3] for v in vs]) for vs in by_work.values()])) if by_work else 0.0
    w_wts = float(np.mean([np.mean([v[4] for v in vs]) for vs in by_work.values()])) if by_work else 0.0
    return {
        "dev_beat_f1": float(np.mean(bf1s)) if bf1s else 0.0,
        "dev_db_f1": float(np.mean(dbf1s)) if dbf1s else 0.0,
        "dev_cmlt": float(np.mean(cmlts)) if cmlts else 0.0,
        "dev_grouping_acc": float(np.mean(grp_accs)) if grp_accs else 0.0,
        "dev_written_ts_acc": float(np.mean(wts_accs)) if wts_accs else 0.0,
        "dev_work_beat_f1": w_bf1,
        "dev_work_db_f1": w_dbf1,
        "dev_work_cmlt": w_cmlt,
        "dev_work_grp": w_grp,
        "dev_work_wts": w_wts,
    }


def fit_reconciler_calibration(
    model: SymbolicBeatTrackerNNX,
    dev_items: Sequence[CachedPieceData],
    *,
    max_items: int = 84,
    clean_dev_items: Optional[Sequence[CachedPieceData]] = None,
    clean_max_items: Optional[int] = None,
    inherited_calibration: Optional[dict] = None,
) -> Tuple[float, List[float], Dict[str, float]]:
    """Tune split `(beat_bias, db_bias)` + `ReconcilerConfig` on `internal_dev` with dual-domain joint search."""
    from concurrent.futures import ThreadPoolExecutor
    import mir_eval
    from .diagnostics import compute_metre_diagnostics
    from .reconciler import ReconcilerConfig, reconcile_beats_semi_markov

    use_cp = int(model.config.input_dim) >= M1_INPUT_DIM_V7

    def _cache_raw(items_seq: Sequence[CachedPieceData]) -> List[Tuple[CachedPieceData, Dict[str, np.ndarray]]]:
        out_c: List[Tuple[CachedPieceData, Dict[str, np.ndarray]]] = []
        for item in items_seq:
            x_in = (
                item.x
                if (item.x is not None and item.x.shape[1] >= int(model.config.input_dim))
                else encode_piece_frames(
                    item.notes,
                    item.pedals,
                    offset_semantics=item.offset_semantics,
                    total_duration_sec=item.duration_sec,
                    include_cluster_periodicity=use_cp,
                )
            )
            out_c.append((item, predict_piece_model1(model, x_in, batch_size=2)))
        return out_c

    cached_primary = _cache_raw(dev_items[:max_items])
    if clean_dev_items:
        clean_slice = clean_dev_items if clean_max_items is None else clean_dev_items[:clean_max_items]
        cached_clean = _cache_raw(clean_slice)
    else:
        cached_clean = []

    if not cached_primary:
        return 1.0, [0.0, 0.0, 0.0], asdict(ReconcilerConfig())

    def _shift_emissions(
        cached_pairs: Sequence[Tuple[CachedPieceData, Dict[str, np.ndarray]]],
        temp: float,
        bias_3: Sequence[float],
    ) -> List[Tuple[CachedPieceData, Dict[str, np.ndarray]]]:
        t_val = float(temp)
        b0, b1, b2 = float(bias_3[0]), float(bias_3[1]), float(bias_3[2])
        shifted: List[Tuple[CachedPieceData, Dict[str, np.ndarray]]] = []
        for item, em in cached_pairs:
            lg = em["event_logits"].astype(np.float64).copy()
            if t_val != 1.0:
                lg = lg / t_val
            lg[:, 0] += b0
            lg[:, 1] += b1
            lg[:, 2] += b2
            lg_shift = lg - np.max(lg, axis=-1, keepdims=True)
            ex_l = np.exp(lg_shift)
            em_u = dict(em)
            em_u["event_logits"] = lg.astype(np.float32)
            em_u["event_probs"] = (ex_l / np.sum(ex_l, axis=-1, keepdims=True)).astype(np.float32)
            shifted.append((item, em_u))
        return shifted

    def _eval_domain(ex: ThreadPoolExecutor, shifted_pairs, cfg_obj: ReconcilerConfig) -> Tuple[float, float, float, float, float, float]:
        def _score_one(pair, _cfg=cfg_obj):
            it, em_u = pair
            grid = reconcile_beats_semi_markov(em_u, config=_cfg, use_rust=True)
            eb = np.asarray(grid.beats_sec, dtype=np.float64)
            edb = np.asarray(grid.downbeats_sec, dtype=np.float64)
            rb = np.asarray(it.beats_sec, dtype=np.float64)
            rdb = np.asarray(it.downbeats_sec, dtype=np.float64)
            bf1 = float(mir_eval.beat.f_measure(rb, eb)) if len(eb) >= 2 else 0.0
            dbf1 = float(mir_eval.beat.f_measure(rdb, edb)) if len(edb) >= 1 and len(rdb) >= 1 else 0.0
            cmlt = float(mir_eval.beat.continuity(rb, eb)[1]) if len(eb) >= 2 else 0.0
            md = compute_metre_diagnostics(rb, it.time_signatures, grid)
            return it.canonical_work_id, bf1, dbf1, cmlt, md.pulse_grouping_acc, md.written_ts_acc

        by_w: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
        for wid, bf1, dbf1, cmlt, gacc, wacc in ex.map(_score_one, shifted_pairs):
            by_w.setdefault(wid, []).append((bf1, dbf1, cmlt, gacc, wacc))
        if not by_w:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        w_bf1 = float(np.mean([np.mean([v[0] for v in vs]) for vs in by_w.values()]))
        w_db = float(np.mean([np.mean([v[1] for v in vs]) for vs in by_w.values()]))
        w_cm = float(np.mean([np.mean([v[2] for v in vs]) for vs in by_w.values()]))
        w_grp = float(np.mean([np.mean([v[3] for v in vs]) for vs in by_w.values()]))
        w_wts = float(np.mean([np.mean([v[4] for v in vs]) for vs in by_w.values()]))
        obj = 0.35 * w_bf1 + 0.30 * w_db + 0.15 * w_cm + 0.20 * w_grp
        return w_bf1, w_db, w_cm, w_grp, w_wts, obj

    bias_pairs = ((-0.2, 0.0), (0.0, 0.0), (0.2, 0.1), (0.4, 0.2), (0.6, 0.3), (0.8, 0.4))

    with ThreadPoolExecutor(max_workers=12) as ex:
        if isinstance(inherited_calibration, dict):
            inh_temp, inh_bias_opt, inh_rc = _parse_calibration_spec(inherited_calibration)
            inh_bias = inh_bias_opt if inh_bias_opt is not None else [0.0, 0.0, 0.0]
            inh_p_m = _eval_domain(ex, _shift_emissions(cached_primary, inh_temp, inh_bias), inh_rc)
            inh_p_db = inh_p_m[1]
            if cached_clean:
                inh_c_m = _eval_domain(ex, _shift_emissions(cached_clean, inh_temp, inh_bias), inh_rc)
                inh_c_obj = inh_c_m[5]
                inh_blended = 0.65 * inh_p_m[5] + 0.35 * inh_c_obj
            else:
                inh_c_obj = 0.0
                inh_blended = inh_p_m[5]

            base_kw = asdict(inh_rc)
            search_groups: List[Tuple[float, List[float], List[ReconcilerConfig]]] = []
            for b_bt, b_db in bias_pairs:
                rc_list: List[ReconcilerConfig] = []
                for anch in (False, True):
                    for miss_w in (0.0, 0.25, 0.50):
                        kw = dict(base_kw)
                        kw["anchor_tempo"] = anch
                        kw["missed_beat_weight"] = miss_w
                        rc_list.append(ReconcilerConfig(**kw))
                search_groups.append((inh_temp, [0.0, float(b_bt), float(b_db)], rc_list))
            search_groups.append((1.0, [0.0, 0.0, 0.0], [ReconcilerConfig()]))

            best_adm_blended = -1.0
            best_adm: Optional[Tuple[float, List[float], Dict[str, float]]] = None
            for cand_temp, cand_bias, rc_list in search_groups:
                sh_p = _shift_emissions(cached_primary, cand_temp, cand_bias)
                sh_c = _shift_emissions(cached_clean, cand_temp, cand_bias) if cached_clean else None
                for cand_rc in rc_list:
                    p_m = _eval_domain(ex, sh_p, cand_rc)
                    if p_m[1] < inh_p_db - 0.0025:
                        continue
                    if sh_c is not None:
                        c_m = _eval_domain(ex, sh_c, cand_rc)
                        if c_m[5] < inh_c_obj - 0.0025:
                            continue
                        cand_blended = 0.65 * p_m[5] + 0.35 * c_m[5]
                    else:
                        cand_blended = p_m[5]
                    if cand_blended > best_adm_blended:
                        best_adm_blended = cand_blended
                        best_adm = (cand_temp, list(cand_bias), asdict(cand_rc))

            if best_adm is not None and best_adm_blended >= inh_blended + 0.0010:
                return best_adm
            return float(inh_temp), list(inh_bias), asdict(inh_rc)

        best_obj = -1.0
        best_bias = [0.0, 0.0, 0.0]
        best_cfg_dict = asdict(ReconcilerConfig())
        best_shifted_p = None
        best_shifted_c = None
        for b_bt, b_db in ((-0.2, 0.0), (0.0, 0.0), (0.4, 0.2), (0.8, 0.4), (1.2, 0.6), (1.6, 0.8)):
            bias_3 = [0.0, float(b_bt), float(b_db)]
            sh_p = _shift_emissions(cached_primary, 1.0, bias_3)
            sh_c = _shift_emissions(cached_clean, 1.0, bias_3) if cached_clean else None
            for hw in (0.5, 0.75):
                for gw in (0.8, 1.2):
                    for pw in (0.8, 1.2):
                        cfg = ReconcilerConfig(huber_weight=hw, grouping_weight=gw, phase_weight=pw)
                        p_m = _eval_domain(ex, sh_p, cfg)
                        if sh_c is not None:
                            c_m = _eval_domain(ex, sh_c, cfg)
                            obj = 0.65 * p_m[5] + 0.35 * c_m[5]
                        else:
                            obj = p_m[5]
                        if obj > best_obj:
                            best_obj = obj
                            best_bias = bias_3
                            best_cfg_dict = asdict(cfg)
                            best_shifted_p = sh_p
                            best_shifted_c = sh_c

        # Stage-2 refinement: test Wave-3 duration-normalized / missed-beat / anchor-tempo DP modes
        if best_shifted_p is not None:
            base_hw = float(best_cfg_dict["huber_weight"])
            base_gw = float(best_cfg_dict["grouping_weight"])
            base_pw = float(best_cfg_dict["phase_weight"])
            for dur_norm in (False, True):
                for miss_w in (0.0, 0.25, 0.50):
                    for anch in (False, True):
                        if not dur_norm and miss_w == 0.0 and not anch:
                            continue
                        cfg2 = ReconcilerConfig(
                            huber_weight=base_hw,
                            grouping_weight=base_gw,
                            phase_weight=base_pw,
                            duration_normalize=dur_norm,
                            missed_beat_weight=miss_w,
                            anchor_tempo=anch,
                        )
                        p_m2 = _eval_domain(ex, best_shifted_p, cfg2)
                        if best_shifted_c is not None:
                            c_m2 = _eval_domain(ex, best_shifted_c, cfg2)
                            obj2 = 0.65 * p_m2[5] + 0.35 * c_m2[5]
                        else:
                            obj2 = p_m2[5]
                        if obj2 > best_obj:
                            best_obj = obj2
                            best_cfg_dict = asdict(cfg2)

    return 1.0, best_bias, best_cfg_dict


def save_nnx_checkpoint(path: Path, model: nnx.Module, config: Model1Config, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), nnx.to_pure_dict(params))
    # Always serialize Core ML / export-safe FP32 static-einsum config alongside FP32 master params
    export_cfg = Model1Config(
        window_frames=config.window_frames,
        input_dim=config.input_dim,
        skip_dim=config.skip_dim,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        ffn_mult=config.ffn_mult,
        dropout_rate=config.dropout_rate,
        base_rope_theta=config.base_rope_theta,
        compute_dtype="float32",
        global_tokens=config.global_tokens,
        global_dim=config.global_dim,
        cross_pos_dim=config.cross_pos_dim,
    )
    payload = {"config": asdict(export_cfg), "params": params_np, "extra": extra}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_model1_checkpoint(path: Path) -> Tuple[SymbolicBeatTrackerNNX, dict]:
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = {k: v for k, v in payload["config"].items() if k in Model1Config.__dataclass_fields__}
    raw_cfg["compute_dtype"] = "float32"
    cfg = Model1Config(**raw_cfg)
    model = SymbolicBeatTrackerNNX(cfg, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    nnx.replace_by_pure_dict(params, loaded)
    model = nnx.merge(graphdef, params, rest)
    return model, payload.get("extra", {})


def train_model1(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Optional[Path],
    degraded_cache_dir: Optional[Path],
    checkpoint_dir: Optional[Path],
    pdmx_clean_dir: Optional[Path],
    output_dir: Path,
    v050_cache_dir: Optional[Path] = None,
    v050_checkpoint_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    external_mix: float = 0.30,
    external_license: str = "all",
    external_max_perfs_per_work: int = 6,
    init_ckpt: Optional[Path] = None,
    num_steps: int = 16000,
    warmup_steps: int = 800,
    batch_size: int = 64,
    lr: float = 1.4e-3,
    eval_every: int = 1000,
    d_model: int = 192,
    num_heads: int = 6,
    num_layers: int = 6,
    ffn_mult: int = 4,
    dropout_rate: float = 0.15,
    pdmx_mix: float = 0.50,
    global_tokens: int = M1_GLOBAL_TOKENS,
    include_cluster_periodicity: bool = False,
    boundary_crop_prob: float = 0.0,
    rubato_aug_prob: float = 0.0,
    sparse_opening_prob: float = 0.0,
    filter_pdmx_multi_ts: bool = False,
    min_segment_bars: int = 2,
    grad_accum: int = 1,
    num_workers: int = 12,
    seed: int = 42,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
) -> Path:
    import multiprocessing as mp
    import queue
    import threading

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if init_ckpt is not None and not Path(init_ckpt).is_file():
        raise FileNotFoundError(f"Initial Model 1 checkpoint not found: {init_ckpt}")

    if split_policy_path is not None or exclude_works_manifest is not None:
        from .split_policy import build_exclusion_filter

        build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            external_manifest_path=(
                Path(external_dir) / "external_corpus_manifest.json"
                if (external_dir is not None and Path(external_dir).is_dir())
                else None
            ),
            asap_train_mode=True,
        )

    # Resolve and validate input_dim BEFORE building CPU feature pools so conflicts fail loudly!
    init_payload = None
    in_dim = M1_INPUT_DIM_V7 if include_cluster_periodicity else M1_INPUT_DIM
    if init_ckpt is not None:
        with Path(init_ckpt).open("rb") as f:
            init_payload = pickle.load(f)
        saved_cfg = init_payload.get("config", {})
        if isinstance(saved_cfg, dict):
            saved_in_dim = int(saved_cfg.get("input_dim", M1_INPUT_DIM))
            if saved_in_dim != in_dim:
                raise ValueError(
                    f"--init-ckpt has input_dim={saved_in_dim}, which conflicts with "
                    f"include_cluster_periodicity={include_cluster_periodicity} (expected input_dim={in_dim}). "
                    f"Match --include-cluster-periodicity to the checkpoint or train without --init-ckpt."
                )
            d_model = int(saved_cfg.get("d_model", d_model))
            num_heads = int(saved_cfg.get("num_heads", num_heads))
            num_layers = int(saved_cfg.get("num_layers", num_layers))
            ffn_mult = int(saved_cfg.get("ffn_mult", ffn_mult))
            global_tokens = int(saved_cfg.get("global_tokens", global_tokens))

    # 1. Load CPU datasets & fork worker pool BEFORE initializing any JAX GPU context!
    pools = load_asap_training_pool(
        manifest_path,
        asap_dir,
        maestro_dir,
        v040_cache_dir=v040_cache_dir,
        degraded_cache_dir=degraded_cache_dir,
        checkpoint_dir=checkpoint_dir,
        v050_cache_dir=v050_cache_dir,
        v050_checkpoint_dir=v050_checkpoint_dir,
        include_cluster_periodicity=include_cluster_periodicity,
        split_policy_path=split_policy_path,
        exclude_works_manifest=exclude_works_manifest,
    )
    pools["train_external"] = []
    if external_dir is not None and Path(external_dir).is_dir():
        from .external_corpus import load_external_cached_pieces

        pools["train_external"] = load_external_cached_pieces(
            Path(external_dir),
            manifest_path=manifest_path,
            license_filter=external_license,
            max_perfs_per_work=external_max_perfs_per_work,
            exclude_works_manifest=exclude_works_manifest,
            split_policy_path=split_policy_path,
        )
    work_buckets = {
        k: _group_pool_by_work(pools[k])
        for k in ("train_clean", "train_v050", "train_v040", "train_degraded", "train_external")
    }
    print(
        f"Work-balanced train buckets: clean={len(work_buckets['train_clean'])} works, "
        f"v050={len(work_buckets['train_v050'])} works, "
        f"v040={len(work_buckets['train_v040'])} works, deg={len(work_buckets['train_degraded'])} works, "
        f"external={len(work_buckets['train_external'])} works ({len(pools['train_external'])} perfs, license={external_license})",
        flush=True,
    )
    if pdmx_clean_dir:
        if filter_pdmx_multi_ts:
            pdmx_scores = load_pdmx_multi_ts_scores(
                pdmx_clean_dir,
                manifest_path=manifest_path,
                min_segment_bars=int(min_segment_bars),
                dedup=True,
                multi_ts_only=False,
                split_policy_path=split_policy_path,
                exclude_works_manifest=exclude_works_manifest,
            )
        else:
            pdmx_scores = load_pdmx_scores(
                pdmx_clean_dir,
                manifest_path=manifest_path,
                split_policy_path=split_policy_path,
                exclude_works_manifest=exclude_works_manifest,
            )
    else:
        pdmx_scores = []
    pdmx_rare_indices = [i for i, sc in enumerate(pdmx_scores) if sc[2]]
    pdmx_common_indices = [i for i, sc in enumerate(pdmx_scores) if not sc[2]]
    rubato_bank = extract_rubato_bank([it.beats_sec for it in pools["train_clean"]])
    print(
        f"Loaded {len(pdmx_scores)} clean PDMX scores ({len(pdmx_rare_indices)} rare/compound/multi-metre, "
        f"{len(pdmx_common_indices)} common) + {len(rubato_bank)} real human rubato trajectories from train split.",
        flush=True,
    )

    _M1_FORK_CTX["pools"] = pools
    _M1_FORK_CTX["work_buckets"] = work_buckets
    _M1_FORK_CTX["pdmx_scores"] = pdmx_scores
    _M1_FORK_CTX["pdmx_rare_indices"] = pdmx_rare_indices
    _M1_FORK_CTX["pdmx_common_indices"] = pdmx_common_indices
    _M1_FORK_CTX["rubato_bank"] = rubato_bank
    _M1_FORK_CTX["boundary_crop_prob"] = float(boundary_crop_prob)
    _M1_FORK_CTX["rubato_aug_prob"] = float(rubato_aug_prob)
    _M1_FORK_CTX["sparse_opening_prob"] = float(sparse_opening_prob)

    mp_ctx = mp.get_context("fork")
    proc_pool = mp_ctx.Pool(processes=max(1, num_workers))

    # 2. Now initialize JAX GPU (true BF16 Tensor Cores + pure @jax.jit + on-GPU EMA + Muon!)
    jax.config.update("jax_default_matmul_precision", "bfloat16")

    train_cfg = Model1Config(
        input_dim=in_dim,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_mult=ffn_mult,
        dropout_rate=dropout_rate,
        compute_dtype="bfloat16",
        global_tokens=global_tokens,
    )
    eval_cfg = Model1Config(
        input_dim=in_dim,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_mult=ffn_mult,
        dropout_rate=dropout_rate,
        compute_dtype="float32",
        global_tokens=global_tokens,
    )
    model = SymbolicBeatTrackerNNX(train_cfg, rngs=nnx.Rngs(seed))
    if init_payload is not None:
        gd_init, p_init, rest_init = nnx.split(model, nnx.Param, ...)
        loaded_p = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), init_payload["params"])
        nnx.replace_by_pure_dict(p_init, loaded_p)
        model = nnx.merge(gd_init, p_init, rest_init)
        print(f"Warm-started Model 1 weights from {init_ckpt}.", flush=True)
    print(
        f"Initialized SymbolicBeatTrackerNNX (d={d_model}, h={num_heads}, L={num_layers}, ffn={ffn_mult}x, g={global_tokens}, drop={dropout_rate}, BF16+Muon): "
        f"{count_parameters(model):,} trainable params",
        flush=True,
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5,
        peak_value=lr,
        warmup_steps=warmup_steps,
        decay_steps=max(warmup_steps + 100, num_steps),
        end_value=lr * 0.03,
    )
    tx = build_muon_optimizer(schedule, weight_decay=2e-2, grad_clip_norm=1.0)

    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    opt_state = tx.init(params_state)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)
    ema_decay = jnp.asarray(0.997, dtype=jnp.float32)

    grad_accum = max(1, int(grad_accum))
    if batch_size % grad_accum != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({grad_accum})")
    micro_bs = batch_size // grad_accum

    @jax.jit(donate_argnums=(0, 1, 2))
    def pure_train_step(p_state, o_state, e_state, batch, step_key):
        def _micro_grad(ps, mb, mkey):
            def loss_fn(p):
                m = nnx.merge(graphdef, p, rest_state)
                return compute_model1_loss(m, mb, deterministic=False, rngs=nnx.Rngs(mkey))

            (_loss, met), g = jax.value_and_grad(loss_fn, has_aux=True)(ps)
            return g, met

        if grad_accum == 1:
            grads, metrics = _micro_grad(p_state, batch, step_key)
        else:
            mb_seq = jax.tree.map(lambda a: a.reshape((grad_accum, micro_bs) + a.shape[1:]), batch)
            mkeys = jax.random.split(step_key, grad_accum)
            g_zero = jax.tree.map(jnp.zeros_like, p_state)

            def _accum_body(g_acc, xs):
                mb, mk = xs
                g, met = _micro_grad(p_state, mb, mk)
                return jax.tree.map(lambda a, b: a + b, g_acc, g), met

            g_sum, met_seq = jax.lax.scan(_accum_body, g_zero, (mb_seq, mkeys))
            grads = jax.tree.map(lambda g: g / float(grad_accum), g_sum)
            metrics = jax.tree.map(lambda v: jnp.mean(v, axis=0), met_seq)

        updates, new_o = tx.update(grads, o_state, p_state)
        new_p = optax.apply_updates(p_state, updates)
        new_e = jax.tree.map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, e_state, new_p)
        return new_p, new_o, new_e, metrics

    # Stage schedule: first 25% warm-up heavy on PDMX (65%) when training from scratch;
    # when warm-starting from `--init-ckpt`, use the balanced target mix immediately.
    warmup_stage_end = int(0.25 * num_steps) if (len(pdmx_scores) > 0 and init_ckpt is None) else 0
    has_ext = len(pools.get("train_external", ())) > 0 and external_mix > 0.0
    eff_ext = float(max(0.0, min(0.80, external_mix))) if has_ext else 0.0
    eff_pdmx = float(max(0.0, min(0.95 - eff_ext, pdmx_mix)))
    rem = max(0.05, 1.0 - eff_pdmx - eff_ext)
    main_mix = (eff_pdmx, rem * 0.30, rem * 0.55, rem * 0.15, eff_ext)
    warm_ext = eff_ext * 0.50 if has_ext else 0.0
    warm_pdmx = max(0.0, 0.65 - warm_ext * 0.5)
    warm_rem = max(0.05, 1.0 - warm_pdmx - warm_ext)
    warmup_mix = (warm_pdmx, warm_rem * 0.51, warm_rem * 0.37, warm_rem * 0.12, warm_ext)

    mix_names, mix_probs = _resolve_source_mix_probs(pools, pdmx_scores, main_mix)
    mix_desc = ", ".join(f"{n}={p * 100.0:.2f}%" for n, p in zip(mix_names, mix_probs))
    print(f"Realized main source mix: {mix_desc}", flush=True)

    task_args = [
        (
            s,
            seed,
            batch_size,
            warmup_mix if s <= warmup_stage_end else main_mix,
            global_tokens,
            bool(in_dim >= M1_INPUT_DIM_V7),
        )
        for s in range(1, num_steps + 1)
    ]

    # Bounded in-flight worker submission (strict backpressure: <= num_workers+4 batches in RAM, even during eval!)
    from collections import deque

    cpu_q: "queue.Queue[Tuple[Optional[Dict[str, np.ndarray]], Optional[BaseException]]]" = queue.Queue(maxsize=4)
    max_in_flight = max(4, num_workers + 4)

    def _prefetch_worker() -> None:
        err: Optional[BaseException] = None
        try:
            pending = deque()
            idx_sub = 0
            n_tot = len(task_args)
            while idx_sub < n_tot and len(pending) < max_in_flight:
                pending.append(proc_pool.apply_async(_m1_fork_worker, (task_args[idx_sub],)))
                idx_sub += 1
            while pending:
                batch_np = pending.popleft().get(timeout=180.0)
                cpu_q.put((batch_np, None))
                if idx_sub < n_tot:
                    pending.append(proc_pool.apply_async(_m1_fork_worker, (task_args[idx_sub],)))
                    idx_sub += 1
        except BaseException as exc:
            err = exc
        finally:
            cpu_q.put((None, err))

    pf_thread = threading.Thread(target=_prefetch_worker, daemon=True)
    pf_thread.start()

    best_score = -1.0
    best_path = output_dir / "model1_best.pkl"
    saved_this_run = False
    history = []
    t0 = time.perf_counter()
    base_key = jax.random.PRNGKey(seed)

    # Pre-instantiate one reusable FP32 eval model so eval hits JIT cache cleanly
    eval_model_tmpl = SymbolicBeatTrackerNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_model_tmpl, nnx.Param, ...)

    primary_dev_pool = (
        pools["dev_v050"]
        if pools["dev_v050"]
        else (pools["dev_v040"] if pools["dev_v040"] else pools["dev_clean"])
    )
    primary_tag = "v050" if pools["dev_v050"] else ("v040" if pools["dev_v040"] else "clean")
    dev_clean_strat = (
        _select_work_stratified_items(pools["dev_clean"], 84)
        if (pools["dev_clean"] and primary_tag != "clean")
        else []
    )
    inh_cal = (
        init_payload.get("extra", {}).get("calibration")
        if (init_payload is not None and isinstance(init_payload.get("extra"), dict))
        else None
    )
    if not isinstance(inh_cal, dict):
        inh_cal = None
    eval_temp, eval_bias, eval_rec_cfg = _parse_calibration_spec(inh_cal)

    def _eval_dev_dual(m: SymbolicBeatTrackerNNX) -> Tuple[Dict[str, float], Optional[Dict[str, float]], float]:
        m_prim = evaluate_model1_dev(
            m,
            primary_dev_pool,
            max_items=84,
            event_temp=eval_temp,
            event_bias=eval_bias,
            reconciler_cfg=eval_rec_cfg,
        )
        s_prim = _model1_work_obj(m_prim)
        if dev_clean_strat:
            m_cln = evaluate_model1_dev(
                m,
                dev_clean_strat,
                max_items=len(dev_clean_strat),
                event_temp=eval_temp,
                event_bias=eval_bias,
                reconciler_cfg=eval_rec_cfg,
            )
            blended = 0.65 * s_prim + 0.35 * _model1_work_obj(m_cln)
            return m_prim, m_cln, blended
        return m_prim, None, s_prim

    def _format_dev_log(
        step_label: str,
        m_prim: Dict[str, float],
        m_cln: Optional[Dict[str, float]],
        blended: float,
    ) -> str:
        msg = (
            f"  [DEV {step_label}] {primary_tag} BF1={m_prim['dev_beat_f1']:.3f}(w={m_prim['dev_work_beat_f1']:.3f}) "
            f"DBF1={m_prim['dev_db_f1']:.3f}(w={m_prim['dev_work_db_f1']:.3f}) "
            f"CMLt={m_prim['dev_work_cmlt']:.3f} grp={m_prim['dev_grouping_acc']:.3f}(w={m_prim['dev_work_grp']:.3f}) "
            f"wts={m_prim['dev_written_ts_acc']:.3f}(w={m_prim['dev_work_wts']:.3f})"
        )
        if m_cln is not None:
            msg += (
                f" | clean wBF1={m_cln['dev_work_beat_f1']:.3f} wDB={m_cln['dev_work_db_f1']:.3f} "
                f"wCMLt={m_cln['dev_work_cmlt']:.3f} wGrp={m_cln['dev_work_grp']:.3f}"
            )
        return msg + f" | blend={blended:.4f}"

    try:
        if init_payload is not None:
            init_ema_model = nnx.merge(eval_gd, ema_state, eval_rest)
            m_prim0, m_cln0, sc0 = _eval_dev_dual(init_ema_model)
            rec0: Dict[str, object] = {"step": 0, "dev_tag": primary_tag, "dev_v040": m_prim0, "score": sc0}
            if m_cln0 is not None:
                rec0["dev_clean"] = m_cln0
            history.append(rec0)
            print(_format_dev_log("step 0 (init)", m_prim0, m_cln0, sc0), flush=True)

        for step in range(1, num_steps + 1):
            batch_np, worker_err = cpu_q.get()
            if worker_err is not None:
                raise RuntimeError(f"Model 1 prefetch worker failed at step {step}") from worker_err
            if batch_np is None:
                raise RuntimeError(f"Model 1 prefetch stream ended prematurely at step {step}/{num_steps}")
            batch_jax = jax.device_put(batch_np)
            step_key = jax.random.fold_in(base_key, step)
            params_state, opt_state, ema_state, metrics = pure_train_step(
                params_state, opt_state, ema_state, batch_jax, step_key
            )

            if step == 1 or step % 200 == 0:
                m_py = {k: float(v) for k, v in metrics.items()}
                dt = time.perf_counter() - t0
                ms_step = (dt / step) * 1000.0
                print(
                    f"step {step:5d}/{num_steps} ({dt:6.1f}s, {ms_step:5.1f}ms/st) | "
                    f"tot={m_py['total']:.4f} ev={m_py['event']:.4f} sb={m_py['subbeat']:.4f} ibi={m_py['ibi']:.4f} "
                    f"grp={m_py['grouping']:.4f} wts={m_py['written_ts']:.4f} ph={m_py['phase']:.4f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == num_steps:
                ema_model = nnx.merge(eval_gd, ema_state, eval_rest)
                dev_v040_m, dev_cln_m, score = _eval_dev_dual(ema_model)
                rec: Dict[str, object] = {"step": step, "dev_tag": primary_tag, "dev_v040": dev_v040_m, "score": score}
                if dev_cln_m is not None:
                    rec["dev_clean"] = dev_cln_m
                history.append(rec)
                print(_format_dev_log(f"step {step}", dev_v040_m, dev_cln_m, score), flush=True)
                if score > best_score:
                    best_score = score
                    ckpt_extra: Dict[str, object] = {
                        "step": step,
                        "dev_tag": primary_tag,
                        "dev_v040": dev_v040_m,
                        "score": score,
                    }
                    if dev_cln_m is not None:
                        ckpt_extra["dev_clean"] = dev_cln_m
                    save_nnx_checkpoint(best_path, ema_model, eval_cfg, ckpt_extra)
                    saved_this_run = True
                (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    finally:
        proc_pool.terminate()
        proc_pool.join()

    if not saved_this_run or not best_path.is_file():
        raise RuntimeError(f"Model 1 training did not produce a checkpoint in this run at {best_path}")

    # Tune post-hoc event_bias + ReconcilerConfig directly on internal_dev using best EMA checkpoint
    from .reconciler import ReconcilerConfig

    best_model, extra = load_model1_checkpoint(best_path)
    cal_pool = pools["dev_v050"] if pools["dev_v050"] else (pools["dev_v040"] if pools["dev_v040"] else pools["dev_clean"])
    clean_cal_pool = pools["dev_clean"] if (pools["dev_clean"] and primary_tag != "clean") else None
    if inh_cal is not None:
        dev_selection = extra.get("dev_v040")
        dev_uncalibrated_full = evaluate_model1_dev(best_model, cal_pool, max_items=len(cal_pool))
    else:
        dev_selection = None
        dev_uncalibrated_full = extra.get("dev_v040")
    temp, bias, rec_cfg_dict = fit_reconciler_calibration(
        best_model,
        cal_pool,
        max_items=84,
        clean_dev_items=clean_cal_pool,
        inherited_calibration=inh_cal,
    )
    valid_rc = set(ReconcilerConfig.__dataclass_fields__.keys())
    tuned_rc = ReconcilerConfig(**{k: v for k, v in rec_cfg_dict.items() if k in valid_rc})
    cal_dev = evaluate_model1_dev(
        best_model,
        cal_pool,
        max_items=len(cal_pool),
        event_temp=temp,
        event_bias=bias,
        reconciler_cfg=tuned_rc,
    )
    cal_info: Dict[str, object] = {
        "event_temp": temp,
        "event_bias": bias,
        "reconciler_config": rec_cfg_dict,
        "dev_calibrated": cal_dev,
    }
    if clean_cal_pool:
        cal_dev_clean = evaluate_model1_dev(
            best_model,
            clean_cal_pool,
            max_items=len(clean_cal_pool),
            event_temp=temp,
            event_bias=bias,
            reconciler_cfg=tuned_rc,
        )
        cal_info["dev_calibrated_clean"] = cal_dev_clean
        cal_info["blended_score"] = 0.65 * _model1_work_obj(cal_dev) + 0.35 * _model1_work_obj(cal_dev_clean)
    else:
        cal_info["blended_score"] = _model1_work_obj(cal_dev)

    extra["dev_uncalibrated"] = dev_uncalibrated_full
    if dev_selection is not None:
        extra["dev_selection"] = dev_selection
    extra["calibration"] = cal_info
    save_nnx_checkpoint(best_path, best_model, eval_cfg, extra)
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    val_summary = {
        "best_step": extra.get("step"),
        "best_score": extra.get("score"),
        "selection_calibration": {
            "event_temp": eval_temp,
            "event_bias": eval_bias,
            "anchor_tempo": eval_rec_cfg.anchor_tempo,
            "missed_beat_weight": eval_rec_cfg.missed_beat_weight,
        },
        "dev_uncalibrated": dev_uncalibrated_full,
        "calibration": extra.get("calibration"),
    }
    if dev_selection is not None:
        val_summary["dev_selection"] = dev_selection
    if "dev_clean" in extra:
        val_summary["dev_selection_clean"] = extra.get("dev_clean")
    (output_dir / "val_metrics.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    print(f"Tuned reconciler on internal_dev: bias={bias}, cfg={rec_cfg_dict}, cal={cal_info}", flush=True)
    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train Milestone 2 Flax NNX Model 1 (Beat/Downbeat/IBI/Metre).")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--v040-cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v040")
    p.add_argument("--degraded-cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v040_degraded")
    p.add_argument("--checkpoint", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--v050-cache", type=Path, default=None, help="Optional v0.5.0 --finger-release cached transcription directory.")
    p.add_argument("--v050-checkpoint", type=Path, default=None, help="Optional v0.5.0 audio-to-MIDI checkpoint directory.")
    p.add_argument("--init-ckpt", type=Path, default=None, help="Optional Model 1 checkpoint to warm-start weights from.")
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--external-dir", type=Path, default=None, help="Optional compiled external aligned corpus directory.")
    p.add_argument("--external-mix", type=float, default=0.30, help="Sampling fraction for external real aligned corpus.")
    p.add_argument("--external-license", type=str, default="all", choices=["all", "cc_by", "nc"], help="License filter for external corpus.")
    p.add_argument("--external-max-perfs-per-work", type=int, default=6, help="Max performances loaded per external canonical work.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/model1_v6_run"))
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--warmup-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--pdmx-mix", type=float, default=0.45)
    p.add_argument("--global-tokens", type=int, default=M1_GLOBAL_TOKENS)
    p.add_argument("--include-cluster-periodicity", action="store_true", help="Enable 12-lag rubato-invariant onset-cluster periodicity (284-dim Model 1 v7).")
    p.add_argument("--boundary-crop-prob", type=float, default=0.0, help="Probability of centering training crops around TS boundaries.")
    p.add_argument("--rubato-aug-prob", type=float, default=0.0, help="Probability of applying 1C expressive tempo-curve warping.")
    p.add_argument("--sparse-opening-prob", type=float, default=0.0, help="Probability of sparse sustained-opening window diversity.")
    p.add_argument("--filter-pdmx-multi-ts", action="store_true", help="Filter PDMX multi-TS scores to >=min-segment-bars contiguous segments and deduplicate.")
    p.add_argument("--min-segment-bars", type=int, default=2, help="Minimum contiguous bars per TS segment for multi-TS eligibility.")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--split-policy", type=Path, default=None, help="Optional fail-closed split_policy.json path enforcing cross-corpus work exclusions.")
    p.add_argument("--exclude-works-manifest", type=Path, default=None, help="Optional excluded-works manifest (reserved_dev_8vb_manifest.json or ext_stress_v2_manifest.json).")
    args = p.parse_args()

    train_model1(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        degraded_cache_dir=args.degraded_cache if args.degraded_cache.is_dir() else None,
        checkpoint_dir=args.checkpoint,
        v050_cache_dir=args.v050_cache,
        v050_checkpoint_dir=args.v050_checkpoint,
        external_dir=args.external_dir,
        external_mix=args.external_mix,
        external_license=args.external_license,
        external_max_perfs_per_work=args.external_max_perfs_per_work,
        init_ckpt=args.init_ckpt,
        pdmx_clean_dir=args.pdmx_dir if args.pdmx_dir.is_dir() else None,
        output_dir=args.output_dir,
        num_steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_mult=args.ffn_mult,
        dropout_rate=args.dropout,
        pdmx_mix=args.pdmx_mix,
        global_tokens=args.global_tokens,
        include_cluster_periodicity=bool(args.include_cluster_periodicity),
        boundary_crop_prob=float(args.boundary_crop_prob),
        rubato_aug_prob=float(args.rubato_aug_prob),
        sparse_opening_prob=float(args.sparse_opening_prob),
        filter_pdmx_multi_ts=bool(args.filter_pdmx_multi_ts),
        min_segment_bars=int(args.min_segment_bars),
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        split_policy_path=args.split_policy,
        exclude_works_manifest=args.exclude_works_manifest,
    )


if __name__ == "__main__":
    main()

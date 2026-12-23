"""Path-parameterized Gangqinpu v1.0.0 train cache builder and val loader.

`pyarrow` is imported lazily inside parquet-reading functions so importing
`scorer.m2.corpora` works cleanly in environments without `pyarrow`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import pickle
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .pop909_jtd import assert_safe_corpus_path, sha256_file

PathLike = Union[str, pathlib.Path]

READ_COLS: Tuple[str, ...] = (
    "sample_id",
    "split",
    "group_id",
    "score_group_id",
    "genre",
    "performance_notes",
    "alignment",
    "beats",
    "performance_pedal",
)

TRAIN_SHARDS: Tuple[str, ...] = (
    "data/train-00000-of-00002.parquet",
    "data/train-00001-of-00002.parquet",
)


def parse_time_signature(ts_str: str, bpb_raw: Any) -> Tuple[int, int, int]:
    """Parse a Gangqinpu time-signature string into `(numerator, denominator, beats_per_bar)`."""
    s = str(ts_str or "").strip()
    if "/" in s:
        parts = s.split("/", 1)
        try:
            num = int(parts[0])
            den = int(parts[1])
            bpb = int(bpb_raw) if bpb_raw is not None and int(bpb_raw) > 0 else num
            if 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32):
                return num, den, bpb
        except ValueError:
            pass
    return 4, 4, 4


def pedals_to_array(events: Any, end_sec: float) -> np.ndarray:
    """Convert Gangqinpu CC64 pedal events (`value >= 64` = down) to `(N, 2)` `[onset, offset]` seconds."""
    if not events:
        return np.zeros((0, 2), dtype=np.float64)
    evs = sorted(events, key=lambda e: float(e["time"]))
    ivs: List[Tuple[float, float]] = []
    on_t: Optional[float] = None
    for e in evs:
        t = float(e["time"])
        if not math.isfinite(t):
            continue
        if int(e["value"]) >= 64:
            if on_t is None:
                on_t = t
        else:
            if on_t is not None:
                if t > on_t:
                    ivs.append((on_t, t))
                on_t = None
    if on_t is not None and end_sec > on_t:
        ivs.append((on_t, float(end_sec)))
    return np.asarray(ivs, dtype=np.float64) if ivs else np.zeros((0, 2), dtype=np.float64)


def row_to_gangqinpu_record(
    row: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Convert one Gangqinpu `train` parquet row + manifest metadata into the training cache schema."""
    if str(row.get("split") or "") != "train":
        raise RuntimeError(
            f"Non-train split leaked into train builder: {row.get('sample_id')} split={row.get('split')!r}"
        )
    sid = str(row["sample_id"])
    aln = row.get("alignment") or {}
    perf_idxs = aln.get("performance_note_indices") or []
    interp_mask = aln.get("interpolated_mask") or []
    interp_set: Set[int] = {
        int(pi)
        for pi, is_int in zip(perf_idxs, interp_mask)
        if is_int and pi is not None and int(pi) >= 0
    }

    obs_t: List[float] = []
    obs_d: List[float] = []
    obs_p: List[int] = []
    obs_v: List[int] = []
    for idx_i, nt in enumerate(row.get("performance_notes") or ()):
        if idx_i in interp_set:
            continue
        p = int(nt["pitch"])
        if not (21 <= p <= 108):
            continue
        t = float(nt["time"])
        d = float(nt["duration"])
        if not (math.isfinite(t) and math.isfinite(d)):
            continue
        obs_t.append(t)
        obs_d.append(max(0.02, d))
        obs_p.append(p)
        obs_v.append(max(1, min(127, int(nt["velocity"]))))

    ons_raw = np.asarray(obs_t, dtype=np.float64)
    durs_raw = np.asarray(obs_d, dtype=np.float64)
    pit_raw = np.asarray(obs_p, dtype=np.int16)
    vel_raw = np.asarray(obs_v, dtype=np.uint8)
    ord_i = np.lexsort((pit_raw, ons_raw)) if ons_raw.size else np.zeros((0,), dtype=np.int64)
    ons = np.ascontiguousarray(ons_raw[ord_i], dtype=np.float64)
    offs = np.ascontiguousarray(ons + durs_raw[ord_i], dtype=np.float64)
    pits = np.ascontiguousarray(pit_raw[ord_i], dtype=np.int16)
    vels = np.ascontiguousarray(vel_raw[ord_i], dtype=np.uint8)
    end_sec = float(np.max(offs)) if offs.size else 0.0
    peds = pedals_to_array(row.get("performance_pedal"), end_sec)

    bt_times: List[float] = []
    bt_types: List[str] = []
    db_times: List[float] = []
    ts_list: List[Tuple[float, int, int, int]] = []
    ts_counter: collections.Counter[str] = collections.Counter()
    prev_ts_sig: Optional[Tuple[int, int, int]] = None
    for b in row.get("beats") or ():
        bt = b.get("performance_time_sec")
        if bt is None:
            bt = b.get("time_sec")
        if bt is None:
            continue
        btf = float(bt)
        if not math.isfinite(btf):
            continue
        is_db = bool(b.get("is_downbeat", False))
        lbl = str(b.get("label") or ("db" if is_db else "b"))
        if lbl not in ("db", "b", "bR"):
            lbl = "db" if is_db else "b"
        bt_times.append(btf)
        bt_types.append(lbl)
        if is_db:
            db_times.append(btf)
        ts_s = str(b.get("time_signature") or "").strip()
        if ts_s:
            num, den, bpb = parse_time_signature(ts_s, b.get("beats_per_bar"))
            ts_counter[f"{num}/{den}"] += 1
            sig = (num, den, bpb)
            if sig != prev_ts_sig:
                ts_list.append((btf, num, den, bpb))
                prev_ts_sig = sig

    if not ts_list and bt_times:
        ts_list.append((bt_times[0], 4, 4, 4))
    primary_ts = ts_counter.most_common(1)[0][0] if ts_counter else "unknown"
    ts_inf_frac = float(meta.get("ts_inferred_frac", 0.0))
    has_metre = bool(ts_counter) and (ts_inf_frac <= 0.5)
    sw = meta.get("swing_ratio_est")
    has_subbeat = bool(sw is None or float(sw) < 0.56)
    bpm = meta.get("bpm")
    oct_ambig = bool(bpm is not None and (float(bpm) < 55.0 or float(bpm) > 220.0))

    genre = str(meta["genre"])
    gid = str(row.get("group_id") or meta.get("group_id") or "").strip()
    sgid = str(row.get("score_group_id") or meta.get("score_group_id") or "").strip()
    if not sgid:
        raise ValueError(f"Gangqinpu train row {sid!r} missing required non-empty score_group_id")
    return {
        "entry_id": f"gqp::{sid}",
        "piece_id": sid,
        "work_id": f"gqp::{sgid}",
        "component_id": sgid,
        "group_id": gid,
        "score_group_id": sgid,
        "source": f"gqp_{genre}",
        "corpus_source": "gangqinpu",
        "genre": genre,
        "timing_tier": str(meta["timing_tier"]),
        "onsets": ons,
        "offsets": offs,
        "pitches": pits,
        "velocities": vels,
        "pedals": peds,
        "beats_sec": np.asarray(bt_times, dtype=np.float64),
        "downbeats_sec": np.asarray(db_times, dtype=np.float64),
        "beat_types": tuple(bt_types),
        "time_signatures": tuple(ts_list),
        "primary_ts_label": primary_ts,
        "has_label_downbeats": True,
        "has_label_metre": has_metre,
        "has_label_subbeat": has_subbeat,
        "octave_ambig_flag": oct_ambig,
        "swing_ratio_est": sw,
        "inactive_intervals": np.zeros((0, 2), dtype=np.float64),
        "bpm": bpm,
        "ts_inferred_frac": ts_inf_frac,
    }


def _assert_train_shard_name(rel_shard: str) -> None:
    low = str(rel_shard).lower().replace("\\", "/")
    if "test" in low or "validation" in low or "/val" in low:
        raise RuntimeError(
            f"Zero-leakage invariant violated: refusing non-train Gangqinpu shard {rel_shard!r}"
        )


def build_gangqinpu_train_caches(
    gqp_dir: PathLike,
    train_manifest_json: PathLike,
    output_dir: PathLike,
    *,
    train_shards: Sequence[str] = TRAIN_SHARDS,
    batch_size: int = 256,
) -> Dict[str, Dict[str, Any]]:
    """Build clean, non-quarantined Gangqinpu `train` bucket caches using lazy `pyarrow`."""
    g_dir = assert_safe_corpus_path(gqp_dir)
    man_p = assert_safe_corpus_path(train_manifest_json)
    out_dir = assert_safe_corpus_path(output_dir)
    for rel in train_shards:
        _assert_train_shard_name(rel)
        assert_safe_corpus_path(g_dir / rel)

    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    trn_man = json.loads(man_p.read_text(encoding="utf-8"))
    keep_meta: Dict[str, Dict[str, Any]] = {}
    for r in trn_man["records"]:
        if r.get("hygiene_pass_strict") and not r.get("leaked_carve80_or_nbm"):
            keep_meta[str(r["sample_id"])] = r

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "gqp_classical": [],
        "gqp_nonclassical": [],
        "gqp_jazz_blues": [],
    }
    seen_ids: Set[str] = set()

    for rel in train_shards:
        shard_p = assert_safe_corpus_path(g_dir / rel)
        pf = pq.ParquetFile(shard_p)
        for batch in pf.iter_batches(batch_size=batch_size, columns=list(READ_COLS)):
            for row in batch.to_pylist():
                sid = str(row["sample_id"])
                meta = keep_meta.get(sid)
                if meta is None:
                    continue
                rec = row_to_gangqinpu_record(row, meta)
                seen_ids.add(sid)
                genre = rec["genre"]
                if genre == "classical":
                    buckets["gqp_classical"].append(rec)
                elif genre in ("jazz", "blues"):
                    buckets["gqp_jazz_blues"].append(rec)
                else:
                    buckets["gqp_nonclassical"].append(rec)

    if len(seen_ids) != len(keep_meta):
        raise RuntimeError(f"Matched {len(seen_ids)} != expected {len(keep_meta)} Gangqinpu train rows")

    summary: Dict[str, Dict[str, Any]] = {}
    for name, items in buckets.items():
        out_p = assert_safe_corpus_path(out_dir / f"{name}_train.pkl")
        with out_p.open("wb") as fh:
            pickle.dump(
                {"schema_version": 1, "source_bucket": name, "items": items},
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        summary[name] = {
            "output_pkl": str(out_p),
            "n_items": len(items),
            "timing_tiers": dict(collections.Counter(x["timing_tier"] for x in items)),
            "sha256": sha256_file(out_p),
        }
    return summary


def load_gangqinpu_val_items(val_pkl: PathLike) -> List[Dict[str, Any]]:
    """Load and verify the clean Gangqinpu official `val` eval pickle."""
    p = assert_safe_corpus_path(val_pkl)
    doc = pickle.loads(p.read_bytes())
    if doc.get("split") != "val":
        raise RuntimeError(f"Expected Gangqinpu val split, got {doc.get('split')!r}")
    return list(doc["items"])


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build Gangqinpu train caches (train shards only)")
    ap.add_argument("--gqp-dir", type=pathlib.Path, required=True)
    ap.add_argument("--train-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--output-dir", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    summary = build_gangqinpu_train_caches(
        args.gqp_dir,
        args.train_manifest,
        args.output_dir,
        batch_size=args.batch_size,
    )
    for name, info in summary.items():
        print(
            f"[GQP-CACHE] {name}: n={info['n_items']} tiers={info['timing_tiers']} "
            f"sha={info['sha256'][:12]}..."
        )
    print(f"[GQP-CACHE DONE in {time.monotonic()-t0:.1f}s]")


if __name__ == "__main__":
    main()

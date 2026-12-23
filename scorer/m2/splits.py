"""Canonical piece-disjoint (n)ASAP splits and provenance manifest builder.

Strictly prevents work-level leakage between training/dev and the 120 held-out
MAESTRO validation+test (n)ASAP evaluation performances (60 canonical works):
  - `heldout_eval`: 120 performances (60 works, MAESTRO validation + test)
  - `excluded_overlap`: 83 performances sharing any of the 60 held-out works
  - `internal_dev`: ~24 canonical works stratified by composer, steadiness, and metre
  - `train`: remaining ~138 canonical works (strictly disjoint from eval & dev)
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..asap_loader import (
    AsapEntry,
    compute_tempo_steadiness,
    list_asap_entries,
    load_annotations_json,
    tempo_steadiness_bucket,
)

DEFAULT_ASAP_DIR = Path("./datasets/asap-dataset")
DEFAULT_MAESTRO_DIR = Path("./datasets/maestro-v3.0.0")


@dataclass(frozen=True)
class ManifestRow:
    """Canonical provenance-tagged entry in the Milestone 2 split manifest."""

    piece_id: str
    split: str  # 'train', 'internal_dev', 'heldout_eval', 'excluded_overlap'
    corpus_source: str  # 'asap', 'pdmx', etc.
    license_tag: str  # 'CC-BY-NC-SA-4.0', 'CC-BY-4.0', 'CC0', 'PDM'
    license_conflict: bool
    canonical_work_id: str  # normalized 'composer::title'
    source_score_id: str  # xml_score relative path
    parent_recording_id: str  # maestro_audio_rel or piece_id
    composer: str
    title: str
    maestro_split: Optional[str]
    has_maestro_audio: bool
    robust_note_alignment: bool
    score_and_performance_aligned: bool
    primary_ts: str
    num_ts_changes: int
    steadiness_bucket: str
    ibi_iqr_ratio: float
    duration_sec: float


def canonical_work_id(composer: str, title: str) -> str:
    return f"{composer.strip().lower()}::{title.strip().lower()}"


def build_asap_split_manifest(
    asap_dir: Path = DEFAULT_ASAP_DIR,
    maestro_dir: Path = DEFAULT_MAESTRO_DIR,
    *,
    num_dev_works: int = 24,
    seed: int = 20261205,
) -> dict:
    """Build deterministic, strictly work-disjoint `(n)ASAP` splits."""
    asap_dir = Path(asap_dir)
    maestro_dir = Path(maestro_dir)
    anns = load_annotations_json(asap_dir)
    all_entries = list_asap_entries(asap_dir, maestro_dir, annotations=anns)

    # 1. Identify exact 120 held-out eval entries (MAESTRO validation + test with audio)
    heldout_ids = set()
    heldout_works = set()
    for e in all_entries:
        has_audio = bool(e.maestro_audio_rel and (maestro_dir / e.maestro_audio_rel).is_file())
        if has_audio and e.maestro_split in ("validation", "test"):
            heldout_ids.add(e.piece_id)
            heldout_works.add(canonical_work_id(e.composer, e.title))

    # 2. Group remaining strictly disjoint works to carve a stratified `internal_dev`
    work_to_entries: Dict[str, List[AsapEntry]] = defaultdict(list)
    for e in all_entries:
        wid = canonical_work_id(e.composer, e.title)
        if wid in heldout_works:
            continue
        work_to_entries[wid].append(e)

    # Compute per-work descriptors for balanced stratified selection of `internal_dev`
    work_meta: List[Tuple[str, str, str, bool, bool, int]] = []
    for wid, elist in sorted(work_to_entries.items()):
        comp = elist[0].composer
        has_audio = any(e.maestro_audio_rel and (maestro_dir / e.maestro_audio_rel).is_file() for e in elist)
        has_robust = any(e.robust_note_alignment for e in elist)
        iqrs = []
        has_ts_chg = False
        for e in elist:
            a = anns.get(e.piece_id, {})
            beats = a.get("performance_beats", [])
            _, _, iqr, _ = compute_tempo_steadiness(beats)
            iqrs.append(iqr)
            ts_vals = [v[0] for v in a.get("perf_time_signatures", {}).values()]
            if len(set(ts_vals)) > 1:
                has_ts_chg = True
        med_iqr = sorted(iqrs)[len(iqrs) // 2] if iqrs else 0.15
        bucket = tempo_steadiness_bucket(med_iqr)
        # Deterministic hash order within strata
        h = int(hashlib.sha1(f"{seed}|{wid}".encode("utf-8")).hexdigest()[:8], 16)
        work_meta.append((wid, comp, bucket, has_audio, has_robust, h if not has_ts_chg else (h // 2)))

    # Stratified round-robin pick across (steadiness_bucket, has_audio) ensuring audio+robust works in dev
    # Prioritize works that have BOTH MAESTRO-train audio and robust alignment so internal_dev tests both inputs!
    dev_works = set()
    strata: Dict[Tuple[str, bool], List[Tuple[str, str, str, bool, bool, int]]] = defaultdict(list)
    for item in work_meta:
        wid, comp, bucket, has_audio, has_robust, h = item
        strata[(bucket, has_audio and has_robust)].append(item)
    for k in strata:
        strata[k].sort(key=lambda x: x[5])

    # Target ~8 metronomic, ~8 moderate, ~8 rubato works, preferring audio+robust works first
    per_bucket_target = max(1, num_dev_works // 3)
    for bucket in ("metronomic", "moderate", "rubato"):
        picked = 0
        for pref_audio in (True, False):
            for item in strata[(bucket, pref_audio)]:
                if picked >= per_bucket_target:
                    break
                dev_works.add(item[0])
                picked += 1
                if len(dev_works) >= num_dev_works:
                    break

    # 3. Materialize ManifestRows
    rows: List[ManifestRow] = []
    for e in all_entries:
        wid = canonical_work_id(e.composer, e.title)
        has_audio = bool(e.maestro_audio_rel and (maestro_dir / e.maestro_audio_rel).is_file())
        if e.piece_id in heldout_ids:
            split = "heldout_eval"
        elif wid in heldout_works:
            split = "excluded_overlap"
        elif wid in dev_works:
            split = "internal_dev"
        else:
            split = "train"

        a = anns.get(e.piece_id, {})
        beats = a.get("performance_beats", [])
        _, _, iqr, _ = compute_tempo_steadiness(beats)
        dur = float(beats[-1] - beats[0]) if len(beats) > 1 else 0.0
        ts_items = sorted(a.get("perf_time_signatures", {}).items(), key=lambda kv: float(kv[0]))
        primary_ts = ts_items[0][1][0] if ts_items else "4/4"
        num_ts_chg = max(0, len(ts_items) - 1)

        rows.append(
            ManifestRow(
                piece_id=e.piece_id,
                split=split,
                corpus_source="asap",
                license_tag="CC-BY-NC-SA-4.0",
                license_conflict=False,
                canonical_work_id=wid,
                source_score_id=e.xml_score,
                parent_recording_id=e.maestro_audio_rel or e.piece_id,
                composer=e.composer,
                title=e.title,
                maestro_split=e.maestro_split,
                has_maestro_audio=has_audio,
                robust_note_alignment=e.robust_note_alignment,
                score_and_performance_aligned=e.score_and_performance_aligned,
                primary_ts=primary_ts,
                num_ts_changes=num_ts_chg,
                steadiness_bucket=tempo_steadiness_bucket(iqr),
                ibi_iqr_ratio=round(float(iqr), 4),
                duration_sec=round(dur, 2),
            )
        )

    # Hard leakage assertions
    split_works: Dict[str, set] = defaultdict(set)
    for r in rows:
        split_works[r.split].add(r.canonical_work_id)
    assert split_works["train"].isdisjoint(split_works["heldout_eval"]), "LEAKAGE: train vs heldout_eval!"
    assert split_works["internal_dev"].isdisjoint(split_works["heldout_eval"]), "LEAKAGE: dev vs heldout_eval!"
    assert split_works["train"].isdisjoint(split_works["internal_dev"]), "LEAKAGE: train vs dev!"

    # Equivalent-work-key disjointness assertion (honoring the documented 5-pair Bach WTC allowlist)
    from .split_policy import (
        DOCUMENTED_BACH_WTC_TRAIN_DEV_EQUIV_KEYS,
        DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS,
        canonical_work_equiv_keys,
    )

    allowed_td_eq_keys: set = set()
    for _ak in DOCUMENTED_BACH_WTC_TRAIN_DEV_EQUIV_KEYS:
        allowed_td_eq_keys.update(canonical_work_equiv_keys(_ak))

    split_eq_keys: Dict[str, set] = defaultdict(set)
    for r in rows:
        split_eq_keys[r.split].update(canonical_work_equiv_keys(r.canonical_work_id))
    assert split_eq_keys["train"].isdisjoint(split_eq_keys["heldout_eval"]), (
        f"LEAKAGE (work_equiv_key): train vs heldout_eval overlap: "
        f"{sorted(split_eq_keys['train'] & split_eq_keys['heldout_eval'])}"
    )
    assert split_eq_keys["internal_dev"].isdisjoint(split_eq_keys["heldout_eval"]), (
        f"LEAKAGE (work_equiv_key): dev vs heldout_eval overlap: "
        f"{sorted(split_eq_keys['internal_dev'] & split_eq_keys['heldout_eval'])}"
    )
    train_dev_eq_overlap = split_eq_keys["train"] & split_eq_keys["internal_dev"]
    unexpected_td = train_dev_eq_overlap - allowed_td_eq_keys
    assert not unexpected_td, (
        f"LEAKAGE (work_equiv_key): unexpected train vs internal_dev overlap: {sorted(unexpected_td)}"
    )
    for r in rows:
        if r.split == "train" and (canonical_work_equiv_keys(r.canonical_work_id) & train_dev_eq_overlap):
            assert r.canonical_work_id in DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS, (
                f"LEAKAGE (work_equiv_key): unpermitted train work_id {r.canonical_work_id!r} in train/dev overlap"
            )

    summary = {}
    for sp in ("train", "internal_dev", "heldout_eval", "excluded_overlap"):
        sub = [r for r in rows if r.split == sp]
        summary[sp] = {
            "performances": len(sub),
            "unique_works": len({r.canonical_work_id for r in sub}),
            "with_maestro_audio": sum(1 for r in sub if r.has_maestro_audio),
            "robust_aligned": sum(1 for r in sub if r.robust_note_alignment),
            "hours": round(sum(r.duration_sec for r in sub) / 3600.0, 2),
            "steadiness": dict(Counter(r.steadiness_bucket for r in sub)),
        }

    return {
        "schema_version": 1,
        "seed": seed,
        "summary": summary,
        "rows": [asdict(r) for r in rows],
    }


def save_asap_split_manifest(
    output_path: Path,
    asap_dir: Path = DEFAULT_ASAP_DIR,
    maestro_dir: Path = DEFAULT_MAESTRO_DIR,
    *,
    num_dev_works: int = 24,
) -> dict:
    manifest = build_asap_split_manifest(asap_dir, maestro_dir, num_dev_works=num_dev_works)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = Path("scorer/results/m2/asap_splits_manifest.json")
    m = save_asap_split_manifest(out)
    print(json.dumps(m["summary"], indent=2))

"""Comprehensive unit tests for fail-closed split_policy enforcement, alias rules, external/PDMX/M1 filtering, and ES trunk caches."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from flax import nnx

import convert_coreml
from scorer.m2.beat_metre_nnx import BeatMetreConfig, BeatMetreTransformerNNX, save_beat_metre_checkpoint
from scorer.m2.external_corpus import (
    iter_external_asap_pieces,
    load_external_asap_pieces,
    load_external_cached_pieces,
    resolve_verified_external_shards,
)
from scorer.m2.ottava_labels import compute_file_sha256, work_equiv_key
from scorer.m2.pdmx_filter import compute_protected_works_fingerprint
from scorer.m2.split_policy import (
    DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS,
    build_exclude_filter_digest,
    build_exclusion_filter,
    canonical_work_equiv_keys,
    is_work_excluded,
    load_and_verify_split_policy,
    load_excluded_works_manifest,
    safe_work_equiv_key,
)
from scorer.m2.train_beat_metre_es import (
    TrunkCacheVerificationError,
    _dir_inventory_digest,
    _file_sha256_or_empty,
    load_es_dataset_records,
    verify_es_trunk_cache_payload,
)
from scorer.m2.train_model1 import (
    load_asap_training_pool,
    load_pdmx_multi_ts_scores,
    load_pdmx_scores,
    train_model1,
)


def _canonical_json_sha256(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _make_asap_splits_manifest(tmp_path: Path) -> Path:
    manifest = {
        "schema_version": 1,
        "rows": [
            {
                "piece_id": "Bach/Prelude/bwv_846/perf1",
                "canonical_work_id": "bach::prelude_bwv_846",
                "split": "train",
                "steadiness_bucket": "metronomic",
            },
            {
                "piece_id": "Bach/Fugue/bwv_846/perf1",
                "canonical_work_id": "bach::fugue_bwv_846",
                "split": "internal_dev",
                "steadiness_bucket": "metronomic",
            },
            {
                "piece_id": "Chopin/DevOnly/op_25_5/perf1",
                "canonical_work_id": "chopin::etudes_op_25_5",
                "split": "internal_dev",
                "steadiness_bucket": "moderate",
            },
            {
                "piece_id": "Synthetic/TrainClean/perf1",
                "canonical_work_id": "ludwig van beethoven::sonata op. 13",
                "split": "train",
                "steadiness_bucket": "moderate",
            },
            {
                "piece_id": "Synthetic/HeldoutWork/perf1",
                "canonical_work_id": "frédéric chopin::ballade no. 1, op. 23",
                "split": "heldout_eval",
                "steadiness_bucket": "rubato",
            },
            {
                "piece_id": "Synthetic/HeldoutChopinScherzo/perf1",
                "canonical_work_id": "chopin::scherzos_20",
                "split": "heldout_eval",
                "steadiness_bucket": "rubato",
            },
            {
                "piece_id": "Synthetic/HeldoutChopinPolonaise/perf1",
                "canonical_work_id": "chopin::polonaises_53",
                "split": "heldout_eval",
                "steadiness_bucket": "rubato",
            },
            {
                "piece_id": "Synthetic/ExcludedOverlap/perf1",
                "canonical_work_id": "frédéric chopin::ballade no. 1, op. 23",
                "split": "excluded_overlap",
                "steadiness_bucket": "rubato",
            },
        ],
    }
    p = tmp_path / "asap_splits_manifest.json"
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return p


def _make_reserved_8vb_manifest(tmp_path: Path, asap_manifest_path: Path) -> Path:
    doc = {
        "schema_version": 1,
        "protected_manifest_sha256": compute_protected_works_fingerprint(asap_manifest_path),
        "reserved_works": [
            {
                "canonical_work_id": "béla bartók::for children, sz.42 ii. 39. mourning song. lento",
                "work_equiv_key": work_equiv_key("béla bartók::for children, sz.42 ii. 39. mourning song. lento"),
                "corpus": "ext_periscope",
            },
            {
                "canonical_work_id": "gabriel fauré op.63.::nocturne no.6.(g.fauré op.63)",
                "work_equiv_key": work_equiv_key("gabriel fauré op.63.::nocturne no.6.(g.fauré op.63)"),
                "corpus": "pdmx_clean",
            },
            {
                "canonical_work_id": "tom brier (2008)::peril in pantomime",
                "work_equiv_key": work_equiv_key("tom brier (2008)::peril in pantomime"),
                "corpus": "pdmx_clean",
            },
            {
                "canonical_work_id": "::catharsis",
                "work_equiv_key": "::catharsis",
                "corpus": "pdmx_clean",
            },
        ],
    }
    p = tmp_path / "reserved_dev_8vb_manifest.json"
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return p


def _make_ext_stress_manifest(tmp_path: Path, asap_manifest_path: Path, res_manifest_path: Path) -> Path:
    doc = {
        "schema_version": 2,
        "manifest_name": "ext_stress_v2_manifest",
        "source_corpus": {
            "asap_splits_manifest_sha256": compute_file_sha256(asap_manifest_path),
            "reserved_dev_8vb_manifest_sha256": compute_file_sha256(res_manifest_path),
        },
        "works": [
            {
                "piece_id": "periscope/Stress_Piece_1",
                "canonical_work_id": "claude debussy::prélude op. 999 test stress",
                "work_equiv_key": work_equiv_key("claude debussy::prélude op. 999 test stress"),
                "primary_stratum": "8vb",
            }
        ],
    }
    p = tmp_path / "ext_stress_v2_manifest.json"
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return p


def _make_external_record(
    *,
    piece_id: str,
    composer: str,
    title: str,
    canonical_wid: str,
    corpus_source: str = "periscope",
    license_tag: str = "nc",
) -> Dict[str, Any]:
    beats = [0.5 + 0.5 * i for i in range(12)]
    downbeats = [beats[0], beats[4], beats[8]]
    notes = [[0.5 + 0.25 * i, 0.7 + 0.25 * i, 60 + (i % 12), 80, f"n{i}"] for i in range(24)]
    return {
        "piece_id": piece_id,
        "canonical_work_id": canonical_wid,
        "composer": composer,
        "title": title,
        "corpus_source": corpus_source,
        "license_tag": license_tag,
        "robust_note_alignment": True,
        "steadiness_bucket": "moderate",
        "ibi_median_sec": 0.5,
        "ibi_cv": 0.05,
        "ibi_iqr_ratio": 0.05,
        "local_tempo_jitter": 0.02,
        "notes": notes,
        "pedals": [[0.5, 2.0, 0.9]],
        "beats_sec": beats,
        "downbeats_sec": downbeats,
        "beat_types": ["db" if i % 4 == 0 else "b" for i in range(12)],
        "time_signatures": [[0.5, 4, 4, 4]],
        "key_signatures": [[0.5, 0]],
        "alignment_quality": {
            "anchor_coverage": 0.98,
            "reliable_beat_frac": 1.0,
            "supported_note_frac": 1.0,
        },
    }


def _make_external_corpus_dir(
    tmp_path: Path,
    asap_manifest_path: Path,
    records: List[Dict[str, Any]],
    *,
    dir_name: str = "ext_compiled",
) -> Path:
    ext_dir = tmp_path / dir_name
    ext_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "ext_shard_0000.jsonl.gz"
    shard_path = ext_dir / shard_name
    with gzip.open(shard_path, "wt", encoding="utf-8") as gz:
        for rec in records:
            gz.write(json.dumps(rec) + "\n")

    manifest = {
        "schema_version": 1,
        "shards": [shard_name],
        "shard_sha256s": {shard_name: compute_file_sha256(shard_path)},
        "shard_record_counts": {shard_name: len(records)},
        "anti_leakage_audit": {
            "protected_works_fingerprint": compute_protected_works_fingerprint(asap_manifest_path),
            "quarantined_total": 0,
        },
    }
    (ext_dir / "external_corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ext_dir


def _build_full_policy_fixture(
    tmp_path: Path,
    *,
    ext_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Path]:
    asap_p = _make_asap_splits_manifest(tmp_path)
    res_p = _make_reserved_8vb_manifest(tmp_path, asap_p)
    stress_p = _make_ext_stress_manifest(tmp_path, asap_p, res_p)
    if ext_records is None:
        ext_records = [
            _make_external_record(
                piece_id="periscope/Clean_Mozart",
                composer="Wolfgang Amadeus Mozart",
                title="Piano Sonata K. 545",
                canonical_wid="wolfgang amadeus mozart::piano sonata k. 545",
            )
        ]
    ext_dir = _make_external_corpus_dir(tmp_path, asap_p, ext_records)
    ext_man_p = ext_dir / "external_corpus_manifest.json"

    heldout_wids = [
        "frédéric chopin::ballade no. 1, op. 23",
        "chopin::scherzos_20",
        "chopin::polonaises_53",
    ]
    dev_wids = [
        "bach::fugue_bwv_846",
        "chopin::etudes_op_25_5",
    ]
    res_wids = [
        "béla bartók::for children, sz.42 ii. 39. mourning song. lento",
        "gabriel fauré op.63.::nocturne no.6.(g.fauré op.63)",
        "tom brier (2008)::peril in pantomime",
        "::catharsis",
    ]
    stress_wids = ["claude debussy::prélude op. 999 test stress"]

    heldout_eq = sorted({work_equiv_key(w) for w in heldout_wids})
    dev_eq = sorted({work_equiv_key(w) for w in dev_wids})
    res_eq = sorted({work_equiv_key(w) for w in res_wids})
    stress_eq = sorted({work_equiv_key(w) for w in stress_wids})

    excl_wids = sorted(set(heldout_wids + dev_wids + res_wids + stress_wids))
    excl_eqs = sorted(set(heldout_eq + dev_eq + res_eq + stress_eq))
    # All internal_dev equiv keys stay in asap_train_excluded_equiv_keys; only the exact documented Bach WTC train works are permitted.
    asap_train_permitted_wids = ["bach::prelude_bwv_846"]

    body: Dict[str, Any] = {
        "schema_version": 2,
        "policy_name": "test_policy",
        "protected_works_fingerprint": compute_protected_works_fingerprint(asap_p),
        "manifests": {
            "asap_splits_manifest": {
                "path": str(asap_p),
                "sha256": compute_file_sha256(asap_p),
            },
            "external_corpus_manifest": {
                "path": str(ext_man_p),
                "sha256": compute_file_sha256(ext_man_p),
            },
            "reserved_dev_8vb_manifest": {
                "path": str(res_p),
                "sha256": compute_file_sha256(res_p),
            },
            "ext_stress_v2_manifest": {
                "path": str(stress_p),
                "sha256": compute_file_sha256(stress_p),
            },
        },
        "cohorts": {
            "asap_heldout_eval": {
                "exposure_class": "unseen_by_all_ancestors",
                "canonical_work_ids": heldout_wids,
                "work_equiv_keys": heldout_eq,
            },
            "asap_excluded_overlap": {
                "exposure_class": "unseen_by_all_ancestors",
                "canonical_work_ids": ["frédéric chopin::ballade no. 1, op. 23"],
                "work_equiv_keys": [work_equiv_key("frédéric chopin::ballade no. 1, op. 23")],
            },
            "asap_internal_dev": {
                "exposure_class": "unseen_by_all_ancestors",
                "canonical_work_ids": dev_wids,
                "work_equiv_keys": dev_eq,
            },
            "reserved_dev_8vb": {
                "exposure_class": "downstream_only",
                "canonical_work_ids": res_wids,
                "work_equiv_keys": res_eq,
            },
            "ext_stress_v2": {
                "exposure_class": "stress_regression_benchmark",
                "canonical_work_ids": stress_wids,
                "work_equiv_keys": stress_eq,
            },
        },
        "excluded_work_ids": excl_wids,
        "excluded_equiv_keys": excl_eqs,
        "asap_train_excluded_work_ids": excl_wids,
        "asap_train_excluded_equiv_keys": excl_eqs,
        "asap_train_permitted_work_ids": asap_train_permitted_wids,
    }
    body["policy_sha256"] = _canonical_json_sha256(body)
    policy_p = tmp_path / "split_policy.json"
    policy_p.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    return {
        "asap": asap_p,
        "reserved": res_p,
        "stress": stress_p,
        "ext_dir": ext_dir,
        "ext_manifest": ext_man_p,
        "policy": policy_p,
    }


def _make_pdmx_record(
    *,
    score_id: str,
    composer: str,
    title: str,
    canonical_wid: str,
    multi_ts: bool = False,
) -> Dict[str, Any]:
    if multi_ts:
        bars = [
            [0.0, 4.0, 4, 4],
            [4.0, 4.0, 4, 4],
            [8.0, 3.0, 3, 4],
            [11.0, 3.0, 3, 4],
        ]
        notes = [
            [0.0, 1.0, 60, 1, 1],
            [2.0, 1.0, 64, 1, 1],
            [4.0, 1.0, 67, 1, 1],
            [8.0, 1.0, 65, 1, 1],
            [11.0, 1.0, 62, 1, 1],
        ]
    else:
        bars = [
            [0.0, 4.0, 4, 4],
            [4.0, 4.0, 4, 4],
            [8.0, 4.0, 4, 4],
            [12.0, 4.0, 4, 4],
        ]
        notes = [
            [0.0, 1.0, 60, 1, 1],
            [4.0, 1.0, 62, 1, 1],
            [8.0, 1.0, 64, 1, 1],
            [12.0, 1.0, 65, 1, 1],
        ]
    return {
        "score_id": score_id,
        "corpus_source": "pdmx",
        "license_tag": "cc-zero",
        "license_conflict": False,
        "canonical_work_id": canonical_wid,
        "composer": composer,
        "title": title,
        "bars": bars,
        "notes": notes,
    }


def _make_pdmx_dir(tmp_path: Path, asap_manifest_path: Path, records: List[Dict[str, Any]]) -> Path:
    pdmx_dir = tmp_path / "pdmx_clean"
    pdmx_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "pdmx_clean_0000.jsonl.gz"
    shard_path = pdmx_dir / shard_name
    with gzip.open(shard_path, "wt", encoding="utf-8") as gz:
        for rec in records:
            gz.write(json.dumps(rec) + "\n")

    manifest = {
        "schema_version": 1,
        "accepted": len(records),
        "protected_manifest_sha256": compute_protected_works_fingerprint(asap_manifest_path),
        "protected_works_count": 2,
        "shards": [shard_name],
        "shard_sha256s": {shard_name: compute_file_sha256(shard_path)},
    }
    (pdmx_dir / "pdmx_shards_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return pdmx_dir


def test_split_policy_fail_closed_verification_and_cohort_integrity(tmp_path: Path) -> None:
    fx = _build_full_policy_fixture(tmp_path)
    pol = load_and_verify_split_policy(fx["policy"], manifest_path=fx["asap"])
    assert len(pol.policy_sha256) == 64
    assert "frédéric chopin::ballade no. 1, op. 23" in pol.excluded_work_ids

    # 1. Tamper with policy content without recomputing policy_sha256 -> fail closed
    tampered_policy = tmp_path / "tampered_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["excluded_work_ids"] = []
    tampered_policy.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_and_verify_split_policy(tampered_policy, manifest_path=fx["asap"])

    # 2. Tamper with bound reserved manifest file on disk -> fail closed
    res_orig = fx["reserved"].read_text(encoding="utf-8")
    res_doc = json.loads(res_orig)
    res_doc["reserved_works"].pop()
    fx["reserved"].write_text(json.dumps(res_doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_split_policy(fx["policy"], manifest_path=fx["asap"])
    fx["reserved"].write_text(res_orig, encoding="utf-8")

    # 3. Missing bound manifest fails by default (require_all_bound_manifests=True)
    missing_stress_p = tmp_path / "stress_missing_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["manifests"]["ext_stress_v2_manifest"]["path"] = str(tmp_path / "does_not_exist.json")
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    missing_stress_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Bound manifest"):
        load_and_verify_split_policy(missing_stress_p, manifest_path=fx["asap"])

    # 4. Omitting one of the 4 required bound manifests fails closed
    incomplete_p = tmp_path / "incomplete_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    del doc["manifests"]["external_corpus_manifest"]
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    incomplete_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required bound manifest"):
        load_and_verify_split_policy(incomplete_p, manifest_path=fx["asap"])

    # 5. Cohort missing from asap_train_excluded_equiv_keys fails closed
    inconsistent_p = tmp_path / "inconsistent_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["asap_train_excluded_equiv_keys"] = [k for k in doc["asap_train_excluded_equiv_keys"] if k != "chopin::etudes_op_25_5"]
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    inconsistent_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing from asap_train_excluded_equiv_keys"):
        load_and_verify_split_policy(inconsistent_p, manifest_path=fx["asap"])

    # 6. Empty ASAP exclusion lists rejected even if policy_sha256 matches
    empty_asap_tr = tmp_path / "empty_asap_train_excl.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["asap_train_excluded_work_ids"] = []
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    empty_asap_tr.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="empty asap_train_excluded_work_ids"):
        load_and_verify_split_policy(empty_asap_tr, manifest_path=fx["asap"])

    # 7. Standalone empty `{}` exclude_works_manifest rejected fail-closed
    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty exclusion set"):
        load_excluded_works_manifest(empty_manifest)

    # 8. Tamper with ASAP splits manifest -> fail closed
    tampered_asap = tmp_path / "tampered_asap.json"
    asap_doc = json.loads(fx["asap"].read_text(encoding="utf-8"))
    asap_doc["rows"][0]["split"] = "internal_dev"
    tampered_asap.write_text(json.dumps(asap_doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_split_policy(fx["policy"], manifest_path=tampered_asap)
    with pytest.raises(ValueError, match="protected_manifest_sha256 mismatch"):
        load_excluded_works_manifest(fx["reserved"], manifest_path=tampered_asap)

    # 9. Bound manifest work IDs omitted from exclusions fail closed even if policy_sha256 matches (P0 #1)
    extra_stress_p = tmp_path / "extra_stress_manifest.json"
    stress_doc = json.loads(fx["stress"].read_text(encoding="utf-8"))
    stress_doc["works"].append(
        {
            "piece_id": "periscope/Extra_Unlisted_Stress",
            "canonical_work_id": "claude debussy::extra unlisted stress",
            "work_equiv_key": work_equiv_key("claude debussy::extra unlisted stress"),
            "primary_stratum": "8va",
        }
    )
    extra_stress_p.write_text(json.dumps(stress_doc, indent=2), encoding="utf-8")
    unlisted_stress_policy = tmp_path / "unlisted_stress_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["manifests"]["ext_stress_v2_manifest"] = {
        "path": str(extra_stress_p),
        "sha256": compute_file_sha256(extra_stress_p),
    }
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    unlisted_stress_policy.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_split_policy(unlisted_stress_policy, manifest_path=fx["asap"])

    # Same P0 #1 check for reserved_dev_8vb_manifest work omitted from exclusions
    extra_res_p = tmp_path / "extra_reserved_manifest.json"
    res_doc = json.loads(fx["reserved"].read_text(encoding="utf-8"))
    res_doc["reserved_works"].append(
        {
            "canonical_work_id": "maurice ravel::unlisted reserved work",
            "work_equiv_key": work_equiv_key("maurice ravel::unlisted reserved work"),
            "corpus": "ext_periscope",
        }
    )
    extra_res_p.write_text(json.dumps(res_doc, indent=2), encoding="utf-8")
    unlisted_res_policy = tmp_path / "unlisted_res_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["manifests"]["reserved_dev_8vb_manifest"] = {
        "path": str(extra_res_p),
        "sha256": compute_file_sha256(extra_res_p),
    }
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    unlisted_res_policy.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_split_policy(unlisted_res_policy, manifest_path=fx["asap"])

    # 10. Undocumented ID in asap_train_permitted_work_ids fails closed even if signed (P0 #3)
    bad_perm_policy = tmp_path / "bad_perm_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["asap_train_permitted_work_ids"] = ["bach::prelude_bwv_846", "chopin::etudes_op_25_5"]
    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    doc["policy_sha256"] = _canonical_json_sha256(body)
    bad_perm_policy.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_split_policy(bad_perm_policy, manifest_path=fx["asap"])


def test_cross_corpus_alias_rules_and_asap_bach_exception(tmp_path: Path) -> None:
    fx = _build_full_policy_fixture(tmp_path)
    pol = load_and_verify_split_policy(fx["policy"], manifest_path=fx["asap"])

    # Chopin aliases across ASAP naming vs external/PDMX Op. naming
    assert is_work_excluded("Frederic Chopin", "Op. 23 in G minor", policy=pol)
    assert is_work_excluded("Frederic Chopin", "Scherzo No. 1, Op. 20", policy=pol)
    assert is_work_excluded("Frederic Chopin", "Scherzo No. 1 in B minor", policy=pol)
    assert is_work_excluded("Frederic Chopin", "Polonaise No. 6 in Ab major, Op. 53", policy=pol)
    assert is_work_excluded("Frederic Chopin", "Heroic Polonaise", policy=pol)
    assert is_work_excluded("chopin::scherzos_20", policy=pol)
    assert is_work_excluded("chopin::scherzos_1", extra_excluded_eq_keys=["chopin::scherzos_20"])
    assert is_work_excluded("chopin::scherzos_2", extra_excluded_eq_keys=["chopin::scherzos_31"])
    assert is_work_excluded("chopin::polonaises_6", extra_excluded_eq_keys=["chopin::polonaises_53"])

    # Dirty composer/opus strings (Fauré Op. 63, Tom Brier (2008), Bartók Sz.42)
    assert is_work_excluded("Gabriel Fauré", "Nocturne No.6 in D flat major, Op.63", policy=pol)
    assert is_work_excluded("Tom Brier", "Peril in Pantomime", policy=pol)
    assert is_work_excluded("Bela Bartok", "For Children Sz.42 II 39 Mourning Song Lento", policy=pol)

    # Roman vs Arabic movement + core title keys (Debussy Pagodes)
    eq_rom = canonical_work_equiv_keys("Claude Debussy", "Estampes, L. 100: I. Pagodes")
    eq_arb = canonical_work_equiv_keys("Claude Debussy", "Estampes, L. 100 1. Pagodes")
    assert eq_rom & eq_arb

    # Composerless title match (non-degenerate), while empty titles stay safe
    assert is_work_excluded("", "Catharsis", policy=pol)
    assert safe_work_equiv_key("chopin::") == ""
    assert safe_work_equiv_key("::") == ""
    assert not is_work_excluded("", "", policy=pol)
    assert not is_work_excluded("Beethoven", "", policy=pol)
    assert not is_work_excluded("Ludwig van Beethoven", "Piano Sonata Op. 13", policy=pol)

    # ASAP train mode permits ONLY explicit documented Bach WTC train works, NEVER dropping other internal_dev equiv keys!
    assert not is_work_excluded("bach::prelude_bwv_846", policy=pol, asap_train_mode=True)
    assert is_work_excluded("bach::fugue_bwv_846", policy=pol, asap_train_mode=True)
    # A non-permitted Bach alias or a Chopin internal_dev alias MUST still be rejected in asap_train_mode=True!
    assert is_work_excluded("Johann Sebastian Bach", "WTC Prelude BWV 846 (alias)", policy=pol, asap_train_mode=True)
    assert is_work_excluded("Frédéric Chopin", "Etude Op. 25 No. 5 (alias)", policy=pol, asap_train_mode=True)


def test_asap_train_mode_preserves_multi_movement_sonatas_and_cycles(tmp_path: Path) -> None:
    """P1 #4 regression: coarse sonata/opus meta rules must NOT drop sibling ASAP train movements."""
    fx = _build_full_policy_fixture(tmp_path)
    pol = load_and_verify_split_policy(fx["policy"], manifest_path=fx["asap"])
    # Simulate stress/heldout sibling movements in same multi-movement opuses/sonatas
    extra_excluded = [
        "beethoven::piano_sonatas_21-2_3",
        "ludwig van beethoven::piano sonata no. 21 in c major, op. 53 (waldstein), mvt. 3",
        "johannes brahms::6 clavierstücke, op. 118: no. 6 intermezzo in e-flat minor",
        "frédéric chopin::piano sonata no. 2 in b-flat minor, op. 35, mvt. 3",
        "franz schubert::four impromptus, op. 90, d. 899: no. 4",
    ]
    extra_eqs = {work_equiv_key(w) for w in extra_excluded if work_equiv_key(w)}
    # Build policy with extra excluded sibling movements in stress manifest & exclusions
    stress_p = tmp_path / "ext_stress_v2_manifest.json"
    stress_doc = json.loads(fx["stress"].read_text(encoding="utf-8"))
    for idx, wid in enumerate(extra_excluded, start=2):
        stress_doc["works"].append(
            {
                "piece_id": f"periscope/Sibling_{idx}",
                "canonical_work_id": wid,
                "work_equiv_key": work_equiv_key(wid),
                "primary_stratum": "multi_ts",
            }
        )
    stress_p.write_text(json.dumps(stress_doc, indent=2), encoding="utf-8")

    pol_doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    pol_doc["manifests"]["ext_stress_v2_manifest"] = {
        "path": str(stress_p),
        "sha256": compute_file_sha256(stress_p),
    }
    pol_doc["cohorts"]["ext_stress_v2"]["canonical_work_ids"] = sorted(
        set(pol_doc["cohorts"]["ext_stress_v2"]["canonical_work_ids"]) | set(extra_excluded)
    )
    pol_doc["cohorts"]["ext_stress_v2"]["work_equiv_keys"] = sorted(
        set(pol_doc["cohorts"]["ext_stress_v2"]["work_equiv_keys"]) | extra_eqs
    )
    pol_doc["excluded_work_ids"] = sorted(set(pol_doc["excluded_work_ids"]) | set(extra_excluded))
    pol_doc["excluded_equiv_keys"] = sorted(set(pol_doc["excluded_equiv_keys"]) | extra_eqs)
    pol_doc["asap_train_excluded_work_ids"] = list(pol_doc["excluded_work_ids"])
    pol_doc["asap_train_excluded_equiv_keys"] = list(pol_doc["excluded_equiv_keys"])
    body = {k: v for k, v in pol_doc.items() if k != "policy_sha256"}
    pol_doc["policy_sha256"] = _canonical_json_sha256(body)
    pol_p = tmp_path / "sibling_policy.json"
    pol_p.write_text(json.dumps(pol_doc, indent=2), encoding="utf-8")

    sibling_pol = load_and_verify_split_policy(pol_p, manifest_path=fx["asap"])
    sibling_filter = build_exclusion_filter(split_policy_path=pol_p, manifest_path=fx["asap"])

    # ASAP train sibling movements MUST NOT be dropped by coarse opus/sonata patterns!
    asap_train_siblings = [
        "beethoven::piano_sonatas_21-1",
        "beethoven::piano_sonata_op_53_1",
        "brahms::six_pieces_op_118_2",
        "chopin::sonata_2_1st",
        "schubert::impromptu_op_90_d_899_2",
    ]
    for train_wid in asap_train_siblings:
        assert not sibling_filter.is_excluded(train_wid, asap_train_mode=True), f"ASAP train dropped: {train_wid}"
        assert not is_work_excluded(train_wid, policy=sibling_pol, asap_train_mode=True)

    # Non-ASAP external/PDMX score-level check (strict_pattern_filter=True) keeps coarse opus defense!
    assert sibling_filter.is_excluded("Ludwig van Beethoven", "Piano Sonata No. 21, Op. 53", asap_train_mode=False)
    assert sibling_filter.is_excluded("Frédéric Chopin", "Piano Sonata No. 2, Op. 35", asap_train_mode=False)
    assert sibling_filter.is_excluded("Johannes Brahms", "Intermezzo Op. 118 No. 6", asap_train_mode=False)
    # Explicit strict_pattern_filter=False disables coarse rules; strict_pattern_filter=True re-enables them
    assert not is_work_excluded(
        "Ludwig van Beethoven",
        "Sonata Op. 53 No. 1",
        policy=sibling_pol,
        asap_train_mode=True,
        strict_pattern_filter=False,
    )
    assert is_work_excluded(
        "Ludwig van Beethoven",
        "Sonata Op. 53 No. 1",
        policy=sibling_pol,
        asap_train_mode=True,
        strict_pattern_filter=True,
    )


def test_external_corpus_fail_closed_sha256_and_manifest_binding(tmp_path: Path) -> None:
    clean_rec = _make_external_record(
        piece_id="periscope/Clean_Beethoven",
        composer="Ludwig van Beethoven",
        title="Sonata Op. 13",
        canonical_wid="ludwig van beethoven::sonata op. 13",
    )
    alias_reserved_rec = _make_external_record(
        piece_id="periscope/Faure_Op63_CleanComposer",
        composer="Gabriel Fauré",
        title="Nocturne No.6 in D flat major, Op.63",
        canonical_wid="gabriel fauré::nocturne no.6 in d flat major, op.63",
    )
    alias_heldout_rec = _make_external_record(
        piece_id="atepp/Chopin_Scherzo1",
        composer="Frederic Chopin",
        title="Scherzo No. 1, Op. 20",
        canonical_wid="frederic chopin::scherzo no. 1, op. 20",
        corpus_source="atepp",
        license_tag="cc_by",
    )
    stress_rec = _make_external_record(
        piece_id="periscope/Stress_Debussy",
        composer="Claude Debussy",
        title="Prélude Op. 999 Test Stress",
        canonical_wid="claude debussy::prélude op. 999 test stress",
    )
    fx = _build_full_policy_fixture(
        tmp_path,
        ext_records=[clean_rec, alias_reserved_rec, alias_heldout_rec, stress_rec],
    )
    ext_dir = fx["ext_dir"]

    # Streamed, full, and cached loaders keep only the clean piece
    streamed = list(iter_external_asap_pieces(ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"]))
    loaded = load_external_asap_pieces(ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"])
    cached = load_external_cached_pieces(ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"])
    assert [p.piece_id for p in streamed] == ["periscope/Clean_Beethoven"]
    assert [p.piece_id for p in loaded] == ["periscope/Clean_Beethoven"]
    assert [c.piece_id for c in cached] == ["periscope/Clean_Beethoven"]

    # Explicit verify_sha256=False MUST fail closed under split_policy_path or exclude_works_manifest
    with pytest.raises(ValueError, match="Cannot disable verify_sha256=False"):
        load_external_asap_pieces(ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"], verify_sha256=False)
    with pytest.raises(ValueError, match="Cannot disable verify_sha256=False"):
        load_external_asap_pieces(ext_dir, manifest_path=fx["asap"], exclude_works_manifest=fx["reserved"], verify_sha256=False)

    # Alternate compiled_dir with modified external_corpus_manifest.json (same ASAP fp) fails closed against split_policy
    alt_ext_dir = _make_external_corpus_dir(tmp_path, fx["asap"], [clean_rec], dir_name="alt_ext_compiled")
    with pytest.raises(ValueError, match="external_corpus_manifest SHA-256 mismatch"):
        load_external_asap_pieces(alt_ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"])

    # Missing shard_sha256s or missing shard hash fails closed when verify_sha256=True / policy active
    ext_man_orig = fx["ext_manifest"].read_text(encoding="utf-8")
    no_hash_man = json.loads(ext_man_orig)
    del no_hash_man["shard_sha256s"]
    fx["ext_manifest"].write_text(json.dumps(no_hash_man, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or empty shard_sha256s"):
        resolve_verified_external_shards(ext_dir, manifest_path=fx["asap"], verify_sha256=True)
    with pytest.raises(ValueError, match="Missing or empty shard_sha256s"):
        load_external_asap_pieces(ext_dir, manifest_path=fx["asap"], exclude_works_manifest=fx["reserved"])

    fx["ext_manifest"].write_text(ext_man_orig, encoding="utf-8")

    # Tampered shard bytes caught automatically by default verify_sha256=True
    shard_p = ext_dir / "ext_shard_0000.jsonl.gz"
    with gzip.open(shard_p, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(clean_rec) + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_external_asap_pieces(ext_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"])


def test_train_model1_pdmx_and_asap_filter_rejection(tmp_path: Path) -> None:
    fx = _build_full_policy_fixture(tmp_path)
    clean_pdmx = _make_pdmx_record(
        score_id="mxl/clean.mxl",
        composer="Wolfgang Amadeus Mozart",
        title="Sonata K. 545",
        canonical_wid="wolfgang amadeus mozart::sonata k. 545",
        multi_ts=True,
    )
    faure_reserved_pdmx = _make_pdmx_record(
        score_id="mxl/faure_op63.mxl",
        composer="Gabriel Fauré",
        title="Nocturne No.6 in D flat major, Op.63",
        canonical_wid="gabriel fauré::nocturne no.6 in d flat major, op.63",
        multi_ts=True,
    )
    brier_reserved_pdmx = _make_pdmx_record(
        score_id="mxl/brier.mxl",
        composer="Tom Brier",
        title="Peril in Pantomime",
        canonical_wid="tom brier::peril in pantomime",
        multi_ts=True,
    )
    chopin_polonaise_pdmx = _make_pdmx_record(
        score_id="mxl/chopin_op53.mxl",
        composer="Frédéric Chopin",
        title="Polonaise No. 6 in Ab major, Op. 53",
        canonical_wid="frédéric chopin::polonaise no. 6 in ab major, op. 53",
        multi_ts=True,
    )
    composerless_reserved_pdmx = _make_pdmx_record(
        score_id="mxl/catharsis.mxl",
        composer="",
        title="Catharsis",
        canonical_wid="::catharsis",
        multi_ts=True,
    )
    pdmx_dir = _make_pdmx_dir(
        tmp_path,
        fx["asap"],
        [clean_pdmx, faure_reserved_pdmx, brier_reserved_pdmx, chopin_polonaise_pdmx, composerless_reserved_pdmx],
    )

    scores_single = load_pdmx_scores(pdmx_dir, manifest_path=fx["asap"], split_policy_path=fx["policy"])
    assert len(scores_single) == 1

    scores_multi = load_pdmx_multi_ts_scores(
        pdmx_dir,
        manifest_path=fx["asap"],
        split_policy_path=fx["policy"],
        multi_ts_only=True,
    )
    assert len(scores_multi) == 1

    bad_policy = tmp_path / "bad_policy.json"
    doc = json.loads(fx["policy"].read_text(encoding="utf-8"))
    doc["policy_sha256"] = "0" * 64
    bad_policy.write_text(json.dumps(doc), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_pdmx_scores(pdmx_dir, manifest_path=fx["asap"], split_policy_path=bad_policy)
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_asap_training_pool(fx["asap"], tmp_path, tmp_path, split_policy_path=bad_policy)
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        train_model1(
            manifest_path=fx["asap"],
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            v040_cache_dir=None,
            degraded_cache_dir=None,
            checkpoint_dir=None,
            pdmx_clean_dir=pdmx_dir,
            output_dir=tmp_path / "m1_out",
            split_policy_path=bad_policy,
        )


def test_train_beat_metre_es_cache_verification_combined_flags_and_corruption_recovery(tmp_path: Path) -> None:
    fx = _build_full_policy_fixture(tmp_path)
    pol = load_and_verify_split_policy(fx["policy"], manifest_path=fx["asap"])

    bm_cfg = BeatMetreConfig(max_beats=32, feature_dim=96, d_model=32, num_heads=2, num_layers=1, ffn_mult=2)
    bm_model = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(0))
    bm_ckpt = tmp_path / "beat_metre_best.pkl"
    save_beat_metre_checkpoint(bm_ckpt, bm_model, bm_cfg, extra={"step": 1})

    m1_cache = tmp_path / "m1_precompute_cache.pkl"
    m1_cache.write_bytes(pickle.dumps({"items": {}}))
    v050_dir = tmp_path / "v050_cache"
    v050_dir.mkdir(parents=True, exist_ok=True)
    ext_dir = fx["ext_dir"]

    # Combined --split-policy + --exclude-works-manifest (P0 #1!)
    filt_combined = build_exclusion_filter(
        split_policy_path=fx["policy"],
        exclude_works_manifest=fx["reserved"],
        manifest_path=fx["asap"],
        external_manifest_path=fx["ext_manifest"],
    )
    expected_fp = {
        "schema_version": 4,
        "manifest_sha256": compute_file_sha256(fx["asap"]),
        "bm_ckpt": str(bm_ckpt.resolve()),
        "bm_ckpt_sha256": compute_file_sha256(bm_ckpt),
        "m1_cache": str(m1_cache.resolve()),
        "m1_cache_sha256": _file_sha256_or_empty(m1_cache),
        "v050_cache_dir": str(v050_dir.resolve()),
        "v050_cache_digest": _dir_inventory_digest(v050_dir),
        "external_dir": str(ext_dir.resolve()),
        "external_dir_exists": True,
        "external_manifest_sha256": compute_file_sha256(fx["ext_manifest"]),
        "include_external": True,
        "max_single_ts_train_works": 240,
        "seed": 42,
        "split_policy_sha256": pol.policy_sha256,
        "exclude_manifest_sha256": filt_combined.exclude_manifest_sha256,
        "exclude_filter_digest": filt_combined.filter_digest,
    }
    clean_train_rec = {
        "piece_id": "Synthetic/TrainClean/perf1",
        "work_id": "ludwig van beethoven::sonata op. 13",
        "source_kind": "asap_v050_fr",
    }
    clean_dev_recs = [
        {
            "piece_id": "Bach/Fugue/bwv_846/perf1",
            "work_id": "bach::fugue_bwv_846",
            "source_kind": "asap_v050_fr",
        },
        {
            "piece_id": "Chopin/DevOnly/op_25_5/perf1",
            "work_id": "chopin::etudes_op_25_5",
            "source_kind": "asap_v050_fr",
        },
    ]
    clean_ext_rec = {
        "piece_id": "periscope/Clean_Mozart",
        "work_id": "wolfgang amadeus mozart::piano sonata k. 545",
        "source_kind": "ext_periscope",
    }

    # 1. Combining --split-policy + --exclude-works-manifest MUST NOT crash on legitimate internal_dev records!
    trunk_cache = tmp_path / "es_trunk_cache.pkl"
    valid_payload = {
        "fingerprint": dict(expected_fp),
        "train_records": [clean_train_rec, clean_ext_rec],
        "dev_records": clean_dev_recs,
    }
    trunk_cache.write_bytes(pickle.dumps(valid_payload))
    tr_r, dv_r, _, _ = load_es_dataset_records(
        manifest_path=fx["asap"],
        asap_dir=tmp_path / "missing_asap",
        maestro_dir=tmp_path / "missing_maestro",
        v050_cache_dir=v050_dir,
        external_dir=ext_dir,
        m1_cache_path=m1_cache,
        bm_ckpt_path=bm_ckpt,
        trunk_cache_path=trunk_cache,
        include_external=True,
        split_policy_path=fx["policy"],
        exclude_works_manifest=fx["reserved"],
    )
    assert len(tr_r) == 2 and len(dv_r) == 2

    # 1b. External ES cache identity substitution / missing ext_piece_to_wid fails closed (P0 #2!)
    for bad_ext_rec in (
        {
            "piece_id": "periscope/Forged_Mozart",
            "work_id": "wolfgang amadeus mozart::piano sonata k. 545",
            "source_kind": "ext_periscope",
        },
        {
            "piece_id": "periscope/Clean_Mozart",
            "work_id": "wolfgang amadeus mozart::wrong sonata",
            "source_kind": "ext_periscope",
        },
    ):
        trunk_cache.write_bytes(
            pickle.dumps(
                {
                    "fingerprint": dict(expected_fp),
                    "train_records": [clean_train_rec, bad_ext_rec],
                    "dev_records": clean_dev_recs,
                }
            )
        )
        with pytest.raises(TrunkCacheVerificationError):
            load_es_dataset_records(
                manifest_path=fx["asap"],
                asap_dir=tmp_path / "missing_asap",
                maestro_dir=tmp_path / "missing_maestro",
                v050_cache_dir=v050_dir,
                external_dir=ext_dir,
                m1_cache_path=m1_cache,
                bm_ckpt_path=bm_ckpt,
                trunk_cache_path=trunk_cache,
                include_external=True,
                split_policy_path=fx["policy"],
                exclude_works_manifest=fx["reserved"],
            )

    with pytest.raises(TrunkCacheVerificationError):
        verify_es_trunk_cache_payload(
            valid_payload,
            expected_fp=expected_fp,
            protected_wids=set(pol.excluded_work_ids),
            dev_rows={
                "Bach/Fugue/bwv_846/perf1": {"canonical_work_id": "bach::fugue_bwv_846"},
                "Chopin/DevOnly/op_25_5/perf1": {"canonical_work_id": "chopin::etudes_op_25_5"},
            },
            heldout_wids=set(pol.cohorts["asap_heldout_eval"]["canonical_work_ids"]),
            train_rows={"Synthetic/TrainClean/perf1": {"canonical_work_id": "ludwig van beethoven::sonata op. 13"}},
            include_external=True,
            ext_piece_to_wid=None,
            exclusion_filter=filt_combined,
        )

    # 2. Tampering external shard MUST fail closed even on an ES trunk cache hit!
    ext_man_orig = fx["ext_manifest"].read_text(encoding="utf-8")
    bad_man = json.loads(ext_man_orig)
    bad_man["shard_sha256s"]["ext_shard_0000.jsonl.gz"] = "a" * 64
    # Re-sign policy external hash temporarily or trigger verify_sha256 failure before cache hit
    fx["ext_manifest"].write_text(json.dumps(bad_man, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_es_dataset_records(
            manifest_path=fx["asap"],
            asap_dir=tmp_path / "missing_asap",
            maestro_dir=tmp_path / "missing_maestro",
            v050_cache_dir=v050_dir,
            external_dir=ext_dir,
            m1_cache_path=m1_cache,
            bm_ckpt_path=bm_ckpt,
            trunk_cache_path=trunk_cache,
            include_external=True,
            split_policy_path=fx["policy"],
            exclude_works_manifest=fx["reserved"],
        )
    fx["ext_manifest"].write_text(ext_man_orig, encoding="utf-8")

    # 3. Cached train/dev spoofing checks against authoritative asap_splits_manifest.json (P0 #3!)
    for bad_tr, match_re in (
        (
            [{"piece_id": "Synthetic/HeldoutWork/perf1", "work_id": "ludwig van beethoven::sonata op. 13", "source_kind": "asap_v050_fr"}],
            "Blind/excluded ASAP piece_id",
        ),
        (
            [{"piece_id": "Synthetic/TrainClean/perf1", "work_id": "wrong::work_id", "source_kind": "asap_v050_fr"}],
            "work_id mismatch",
        ),
        (
            [{"piece_id": "Synthetic/ForgedTrain/perf1", "work_id": "ludwig van beethoven::sonata op. 13", "source_kind": "asap_v050_fr"}],
            "not in authoritative asap train split",
        ),
        (
            [{"piece_id": "periscope/Reserved_Alias", "work_id": "gabriel fauré::nocturne no.6 in d flat major, op.63", "source_kind": "ext_periscope"}],
            "not found in verified external shards",
        ),
    ):
        trunk_cache.write_bytes(pickle.dumps({"fingerprint": dict(expected_fp), "train_records": bad_tr, "dev_records": clean_dev_recs}))
        with pytest.raises(TrunkCacheVerificationError, match=match_re):
            load_es_dataset_records(
                manifest_path=fx["asap"],
                asap_dir=tmp_path / "missing_asap",
                maestro_dir=tmp_path / "missing_maestro",
                v050_cache_dir=v050_dir,
                external_dir=ext_dir,
                m1_cache_path=m1_cache,
                bm_ckpt_path=bm_ckpt,
                trunk_cache_path=trunk_cache,
                include_external=True,
                split_policy_path=fx["policy"],
                exclude_works_manifest=fx["reserved"],
            )

    # Even if external shard itself contained the piece_id, exclusion_filter alias check still catches it!
    with pytest.raises(TrunkCacheVerificationError, match="Excluded work present"):
        verify_es_trunk_cache_payload(
            {
                "fingerprint": dict(expected_fp),
                "train_records": [
                    {
                        "piece_id": "periscope/Reserved_Alias",
                        "work_id": "gabriel fauré::nocturne no.6 in d flat major, op.63",
                        "source_kind": "ext_periscope",
                    }
                ],
                "dev_records": clean_dev_recs,
            },
            expected_fp=expected_fp,
            protected_wids=set(pol.excluded_work_ids),
            dev_rows={
                "Bach/Fugue/bwv_846/perf1": {"canonical_work_id": "bach::fugue_bwv_846"},
                "Chopin/DevOnly/op_25_5/perf1": {"canonical_work_id": "chopin::etudes_op_25_5"},
            },
            heldout_wids=set(pol.cohorts["asap_heldout_eval"]["canonical_work_ids"]),
            train_rows={"Synthetic/TrainClean/perf1": {"canonical_work_id": "ludwig van beethoven::sonata op. 13"}},
            include_external=True,
            ext_piece_to_wid={"periscope/Reserved_Alias": "gabriel fauré::nocturne no.6 in d flat major, op.63"},
            exclusion_filter=filt_combined,
        )

    with pytest.raises(TrunkCacheVerificationError, match="work_id mismatch"):
        trunk_cache.write_bytes(
            pickle.dumps(
                {
                    "fingerprint": dict(expected_fp),
                    "train_records": [clean_train_rec],
                    "dev_records": [
                        {"piece_id": "Bach/Fugue/bwv_846/perf1", "work_id": "wrong::dev_wid", "source_kind": "asap_v050_fr"}
                    ],
                }
            )
        )
        load_es_dataset_records(
            manifest_path=fx["asap"],
            asap_dir=tmp_path / "missing_asap",
            maestro_dir=tmp_path / "missing_maestro",
            v050_cache_dir=v050_dir,
            external_dir=ext_dir,
            m1_cache_path=m1_cache,
            bm_ckpt_path=bm_ckpt,
            trunk_cache_path=trunk_cache,
            include_external=True,
            split_policy_path=fx["policy"],
            exclude_works_manifest=fx["reserved"],
        )

    # Disallow external records when include_external=False
    filt_no_ext = build_exclusion_filter(split_policy_path=fx["policy"], manifest_path=fx["asap"])
    fp_no_ext = dict(expected_fp)
    fp_no_ext.update(
        {
            "external_dir": "",
            "external_dir_exists": False,
            "external_manifest_sha256": "",
            "include_external": False,
            "exclude_manifest_sha256": "",
            "exclude_filter_digest": filt_no_ext.filter_digest,
        }
    )
    trunk_cache.write_bytes(
        pickle.dumps(
            {
                "fingerprint": fp_no_ext,
                "train_records": [{"piece_id": "periscope/Clean_Mozart", "work_id": "wolfgang amadeus mozart::piano sonata k. 545", "source_kind": "ext_periscope"}],
                "dev_records": clean_dev_recs,
            }
        )
    )
    with pytest.raises(TrunkCacheVerificationError, match="include_external=False"):
        load_es_dataset_records(
            manifest_path=fx["asap"],
            asap_dir=tmp_path / "missing_asap",
            maestro_dir=tmp_path / "missing_maestro",
            v050_cache_dir=v050_dir,
            external_dir=None,
            m1_cache_path=m1_cache,
            bm_ckpt_path=bm_ckpt,
            trunk_cache_path=trunk_cache,
            include_external=False,
            split_policy_path=fx["policy"],
        )

    # Mismatched split_policy_sha256 fails closed
    stale_fp = dict(fp_no_ext)
    stale_fp["split_policy_sha256"] = "f" * 64
    trunk_cache.write_bytes(pickle.dumps({"fingerprint": stale_fp, "train_records": [clean_train_rec], "dev_records": clean_dev_recs}))
    with pytest.raises(TrunkCacheVerificationError, match="split_policy_sha256 mismatch"):
        load_es_dataset_records(
            manifest_path=fx["asap"],
            asap_dir=tmp_path / "missing_asap",
            maestro_dir=tmp_path / "missing_maestro",
            v050_cache_dir=v050_dir,
            external_dir=None,
            m1_cache_path=m1_cache,
            bm_ckpt_path=bm_ckpt,
            trunk_cache_path=trunk_cache,
            include_external=False,
            split_policy_path=fx["policy"],
            allow_stale_cache_rebuild=False,
        )

    # 4. Corrupt/truncated pickle triggers rebuild recovery when allow_stale_cache_rebuild=True (P1 #9!)
    trunk_cache.write_bytes(b"\x80\x05corrupt-truncated-pickle")
    with pytest.raises(FileNotFoundError):  # Reaches ASAP rebuild cleanly instead of crashing on pickle.loads!
        load_es_dataset_records(
            manifest_path=fx["asap"],
            asap_dir=tmp_path / "missing_asap",
            maestro_dir=tmp_path / "missing_maestro",
            v050_cache_dir=v050_dir,
            external_dir=None,
            m1_cache_path=m1_cache,
            bm_ckpt_path=bm_ckpt,
            trunk_cache_path=trunk_cache,
            include_external=False,
            split_policy_path=fx["policy"],
            allow_stale_cache_rebuild=True,
        )

    # 5. Digest helper stays deterministic
    assert build_exclude_filter_digest(pol) != build_exclude_filter_digest()


_LIVE_PHASE0_CANDIDATES = (
    Path("/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/v100_campaign/phase0"),
    Path("/home/knielsen/.gemini/antigravity-cli/brain/87cacc16-226f-4fce-96c7-dfe742584698/scratch/phase0_out"),
)
_LIVE_RESERVED_CANDIDATES = (
    Path("/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/ml_roadmap/wave2/1d_m2_ottava_dur_voice/reserved_dev_8vb_manifest.json"),
    Path("/home/knielsen/.gemini/antigravity-cli/brain/87cacc16-226f-4fce-96c7-dfe742584698/scratch/inputs/reserved_dev_8vb_manifest.json"),
)
_LIVE_ASAP_CANDIDATES = (
    Path("scorer/results/m2/asap_splits_manifest.json"),
    Path("/home/knielsen/.gemini/antigravity-cli/scratch/midi-to-score/scorer/results/m2/asap_splits_manifest.json"),
)


def _find_readable_path(candidates: tuple[Path, ...]) -> Optional[Path]:
    for cand in candidates:
        try:
            if cand.exists() and os.access(cand, os.R_OK):
                return cand
        except OSError:
            continue
    return None


def _live_phase0_artifacts_readable() -> bool:
    phase0_dir = _find_readable_path(_LIVE_PHASE0_CANDIDATES)
    res_path = _find_readable_path(_LIVE_RESERVED_CANDIDATES)
    asap_path = _find_readable_path(_LIVE_ASAP_CANDIDATES)
    if phase0_dir is None or res_path is None or asap_path is None:
        return False
    for fname in ("ext_stress_v2_manifest.json", "split_policy.json"):
        f = phase0_dir / fname
        try:
            if not (f.is_file() and os.access(f, os.R_OK)):
                return False
        except OSError:
            return False
    # Check ALL bound manifest paths in split_policy.json are readable
    try:
        pol_doc = json.loads((phase0_dir / "split_policy.json").read_text(encoding="utf-8"))
        manifests = pol_doc.get("manifests", {})
        if not isinstance(manifests, dict) or not manifests:
            return False
        for m_key, entry in manifests.items():
            p = Path(str(entry["path"]))
            if not p.is_absolute() and m_key == "asap_splits_manifest":
                p = asap_path
            if not (p.is_file() and os.access(p, os.R_OK)):
                return False
        return True
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False


def test_convert_coreml_precision_contract(tmp_path: Path) -> None:
    """P1 #5: beat_metre_transformer defaults to fp16=False while M1/M2 default to fp16=True (validated v2 contract)."""
    import jax.numpy as jnp
    from scorer.m2.export_nnx import build_ios_runtime_config, export_nnx_to_stablehlo
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
    from scorer.m2.vocab import BM_FEATURE_DIM, M1_INPUT_DIM, M2_PASS1_DIM, M2_PASS2_DIM_V4

    m1 = SymbolicBeatTrackerNNX(
        Model1Config(window_frames=16, input_dim=M1_INPUT_DIM, d_model=16, num_heads=2, num_layers=1, dropout_rate=0.0),
        rngs=nnx.Rngs(0),
    )
    bm = BeatMetreTransformerNNX(
        BeatMetreConfig(max_beats=8, feature_dim=BM_FEATURE_DIM, d_model=16, num_heads=2, num_layers=1, dropout_rate=0.0),
        rngs=nnx.Rngs(1),
    )
    m2 = TwoPassNoteRefinerNNX(
        Model2Config(
            window_notes=8,
            d_model=16,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=8,
            pass2_input_dim=M2_PASS2_DIM_V4,
            dropout_rate=0.0,
        ),
        rngs=nnx.Rngs(2),
    )
    _, mlir1 = export_nnx_to_stablehlo(m1, (1, 16, M1_INPUT_DIM), (1, 16), dtype=jnp.float32, platform="cpu")
    _, mlir_bm = export_nnx_to_stablehlo(bm, (1, 8, BM_FEATURE_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
    _, mlir2_p1 = export_nnx_to_stablehlo(m2.pass1, (1, 8, M2_PASS1_DIM), (1, 8), dtype=jnp.float32, platform="cpu")
    _, mlir2_p2 = export_nnx_to_stablehlo(m2.pass2, (1, 8, M2_PASS2_DIM_V4), (1, 8), dtype=jnp.float32, platform="cpu")
    (tmp_path / "model1_beat_tracker.mlir").write_text(mlir1, encoding="utf-8")
    (tmp_path / "beat_metre_transformer.mlir").write_text(mlir_bm, encoding="utf-8")
    (tmp_path / "model2_pass1.mlir").write_text(mlir2_p1, encoding="utf-8")
    (tmp_path / "model2_pass2.mlir").write_text(mlir2_p2, encoding="utf-8")

    # Missing runtime_config.json MUST fail loudly
    with pytest.raises(FileNotFoundError, match="runtime_config.json"):
        convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=False)

    rcfg = build_ios_runtime_config(m1, None, m2, bm=bm)
    (tmp_path / "runtime_config.json").write_text(json.dumps(rcfg, indent=2), encoding="utf-8")

    default_plan = {entry["model_key"]: entry for entry in convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=False)}
    assert default_plan["beat_metre_transformer"]["fp16"] is False
    assert default_plan["model1_beat_tracker"]["fp16"] is True
    assert default_plan["model2_pass1"]["fp16"] is True
    assert default_plan["model2_pass2"]["fp16"] is True

    forced_plan = {entry["model_key"]: entry for entry in convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=True)}
    assert all(entry["fp16"] is False for entry in forced_plan.values())

    # Rejects fp16 on beat_metre_transformer while honoring fp32 override on model2_pass2
    rcfg_bad_bm = json.loads(json.dumps(rcfg))
    rcfg_bad_bm["models"]["beat_metre_transformer"]["compute_precision"] = "fp16"
    (tmp_path / "runtime_config.json").write_text(json.dumps(rcfg_bad_bm, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="must use compute_precision='fp32'"):
        convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=False)

    rcfg["models"]["model2_pass2"]["compute_precision"] = "fp32"
    (tmp_path / "runtime_config.json").write_text(json.dumps(rcfg, indent=2), encoding="utf-8")

    cfg_plan = {entry["model_key"]: entry for entry in convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=False)}
    assert cfg_plan["beat_metre_transformer"]["fp16"] is False
    assert cfg_plan["model2_pass2"]["fp16"] is False

    cfg_forced = {entry["model_key"]: entry for entry in convert_coreml.resolve_conversion_plan(tmp_path, force_fp32=True)}
    assert all(entry["fp16"] is False for entry in cfg_forced.values())


def test_debussy_and_faure_dedup_key_equivalence() -> None:
    """Self-contained regression checks for Debussy duplicates and Fauré Op.63 reserved overlap."""
    assert canonical_work_equiv_keys("Claude Debussy", "Estampes, L. 100: I. Pagodes") & canonical_work_equiv_keys(
        "Claude Debussy", "Estampes, L. 100 1. Pagodes"
    )
    assert canonical_work_equiv_keys(
        "Claude Debussy", "Preludes, Book 1: No. 5. Les collines d'Anacapri"
    ) & canonical_work_equiv_keys("Claude Debussy", "Préludes, Book 1, L. 117 No. 5, Les collines d'Anacapri")
    assert canonical_work_equiv_keys("gabriel fauré op.63.::nocturne no.6.(g.fauré op.63)") & canonical_work_equiv_keys(
        "Gabriel Fauré", "Nocturne No.6 in D flat major, Op.63"
    )


@pytest.mark.skipif(
    not _live_phase0_artifacts_readable(),
    reason="Live Phase 0 artifacts / datasets are not mounted or readable in this environment",
)
def test_ext_stress_v2_manifest_dedup_and_zero_reserved_overlap() -> None:
    """Verify live ext_stress_v2_manifest.json (72 unique works, 0 overlap) and 0 drops across 138 ASAP train works."""
    phase0_dir = _find_readable_path(_LIVE_PHASE0_CANDIDATES)
    res_path = _find_readable_path(_LIVE_RESERVED_CANDIDATES)
    asap_path = _find_readable_path(_LIVE_ASAP_CANDIDATES)
    assert phase0_dir is not None and res_path is not None and asap_path is not None

    pol = load_and_verify_split_policy(
        phase0_dir / "split_policy.json",
        manifest_path=asap_path,
        require_all_bound_manifests=True,
    )
    assert set(pol.asap_train_permitted_work_ids) <= DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS

    stress_doc = json.loads((phase0_dir / "ext_stress_v2_manifest.json").read_text(encoding="utf-8"))
    works = stress_doc["works"]
    assert len(works) == 72
    assert len({w["canonical_work_id"] for w in works}) == 72
    assert len({w["work_equiv_key"] for w in works}) == 72

    # Ensure zero internal equivalence-key overlaps across all 72 entries
    seen_keys: Dict[str, str] = {}
    for w in works:
        eqs = canonical_work_equiv_keys(w["composer"], w["title"])
        for k in eqs:
            assert k not in seen_keys, f"Duplicate musical work in ext_stress_v2: {w['canonical_work_id']} overlaps {seen_keys[k]} on {k}"
            seen_keys[k] = w["canonical_work_id"]

    # Check reserved_dev_8vb_manifest zero overlap (canonical ID, equivalence keys, and pdmx_filter metadata rules)
    res_wids, res_eqs, _ = load_excluded_works_manifest(res_path)
    for w in works:
        assert w["canonical_work_id"] not in res_wids
        assert not is_work_excluded(
            w["composer"],
            w["title"],
            extra_excluded_work_ids=res_wids,
            extra_excluded_eq_keys=res_eqs,
        ), f"Stress work overlaps reserved_dev_8vb: {w['canonical_work_id']}"

    # Check zero overlap/alias collision against ASAP splits AND 0 drops on ALL 138 ASAP train works (700 perfs)!
    asap_rows = json.loads(asap_path.read_text(encoding="utf-8"))["rows"]
    train_rows = [r for r in asap_rows if str(r.get("split", "")) == "train"]
    train_wids = {str(r["canonical_work_id"]) for r in train_rows}
    assert len(train_rows) == 700
    assert len(train_wids) == 138

    filt = build_exclusion_filter(
        split_policy_path=phase0_dir / "split_policy.json",
        manifest_path=asap_path,
        asap_train_mode=True,
    )
    dropped_train = sorted({wid for wid in train_wids if filt.is_excluded(wid, asap_train_mode=True)})
    assert dropped_train == [], f"Unexpected ASAP train drops: {dropped_train}"

    asap_wids = {str(r["canonical_work_id"]) for r in asap_rows}
    asap_eqs = {work_equiv_key(wid) for wid in asap_wids if work_equiv_key(wid)}
    for w in works:
        assert w["canonical_work_id"] not in asap_wids
        assert not is_work_excluded(
            w["composer"],
            w["title"],
            extra_excluded_work_ids=asap_wids,
            extra_excluded_eq_keys=asap_eqs,
        ), f"Stress work overlaps ASAP split: {w['canonical_work_id']}"

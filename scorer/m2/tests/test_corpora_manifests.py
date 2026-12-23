"""Unit tests for multigenre corpus loaders, dev manifests, and anti-leakage guards."""

from __future__ import annotations

import collections
import json
import pathlib
import pickle
import subprocess
import sys
from types import SimpleNamespace

import mido
import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CORPORA_DIR = REPO_ROOT / "scorer" / "m2" / "corpora"
MANIFESTS_DIR = REPO_ROOT / "scorer" / "m2" / "manifests"
DEV_IDS_JSON = MANIFESTS_DIR / "dev_splits_v1_ids.json"

FORBIDDEN_TEST_PATHS = [
    "/tmp/data/CAL143/piece.mid",
    "/tmp/data/nbm-dev/manifest.json",
    "/tmp/data/nbm_dev/cache.pkl",
    "/tmp/data/internal_dev_m2_oracle_cache.pkl",
    "/tmp/data/fit_real_val.pkl",
    "/tmp/data/asap_splits_manifest.json",
    "/tmp/data/gangqinpu_test/rows.parquet",
    "/tmp/data/gqp_test_cache.pkl",
    "/tmp/data/test-00000-of-00001.parquet",
]


def test_import_without_pyarrow_or_jax():
    code = (
        "import sys\n"
        "sys.modules['pyarrow'] = None\n"
        "sys.modules['pyarrow.parquet'] = None\n"
        "import scorer.m2.corpora as c\n"
        "import scorer.m2.corpora.pop909_jtd as pj\n"
        "import scorer.m2.corpora.gangqinpu as gq\n"
        "import scorer.m2.corpora.eval_multigenre as em\n"
        "assert 'jax' not in sys.modules, 'jax should not be imported'\n"
        "assert 'flax' not in sys.modules, 'flax should not be imported'\n"
        "assert 'mido' not in sys.modules, 'mido should be lazy-imported'\n"
        "assert c.EXPECTED_COUNTS == {'carve80': 909, 'pop909_dev': 90, 'jtd_dev_strict': 84, 'gqp_val': 390}\n"
        "print('OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    assert res.stdout.strip() == "OK"


def test_dev_splits_manifest_exact_counts_and_hygiene():
    assert DEV_IDS_JSON.is_file()
    raw = DEV_IDS_JSON.read_text(encoding="utf-8")
    low = raw.lower()
    assert "/home/" not in low
    assert "knielsen" not in low

    for bad in (
        "cal143",
        "nbm-dev",
        "nbm_dev",
        "internal_dev",
        "fit_real_val",
        "asap_splits_manifest",
        "gangqinpu_test",
        "gqp_test",
        "test-00000-of-00001",
    ):
        assert bad not in low, f"Sealed holdout marker leaked into dev_splits_v1_ids.json: {bad}"

    doc = json.loads(raw)
    splits = doc["splits"]
    assert set(splits.keys()) == {"carve80", "pop909_dev", "jtd_dev_strict", "gqp_val"}

    carve = splits["carve80"]
    pop = splits["pop909_dev"]
    jtd = splits["jtd_dev_strict"]
    gqp = splits["gqp_val"]

    assert len(carve) == 909
    assert len(pop) == 90
    assert len(jtd) == 84
    assert len(gqp) == 390
    assert len(carve) + len(pop) + len(jtd) + len(gqp) == 1473
    assert doc["total_items"] == 1473

    assert len({(r["source"], r["id"]) for r in carve}) == 909
    assert len({r["g80"] for r in carve}) == 80
    assert len({r["work_clean"] for r in carve}) == 104
    assert len({r["artist_family"] for r in pop}) == 33
    assert sum(1 for r in pop if r["octave_ambig_flag"]) == 24
    assert len({r["pianist_family"] for r in jtd}) == 3
    assert sum(1 for r in jtd if r["has_manual_first_downbeat"]) == 27
    assert sum(1 for r in jtd if r["octave_ambig_flag"]) == 16
    assert len({r["score_group_id"] for r in gqp}) == 336
    assert len({r["group_id"] for r in gqp}) == 307
    tiers = collections.Counter(r["timing_tier"] for r in gqp)
    assert dict(tiers) == {"rendered_like": 263, "human_like": 83, "borderline": 44}

    forbidden_payload_keys = {"onsets", "offsets", "pitches", "velocities", "pedals", "notes", "beats_sec"}
    for name, rows in splits.items():
        for r in rows:
            overlap = forbidden_payload_keys & set(r.keys())
            assert not overlap, f"Unexpected raw payload keys in {name}: {overlap}"


def test_zero_local_home_paths_in_corpora_and_manifests():
    checked = 0
    for base in (CORPORA_DIR, MANIFESTS_DIR):
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            text = p.read_text(encoding="utf-8")
            checked += 1
            assert "/home/" not in text, f"Hardcoded /home/ path found in {p}"
            assert "knielsen" not in text.lower(), f"Hardcoded user path found in {p}"
    assert checked >= 6


@pytest.mark.parametrize("bad_path", FORBIDDEN_TEST_PATHS)
def test_prohibited_path_substrings_fail_closed(bad_path: str, tmp_path: pathlib.Path):
    from scorer.m2.corpora import (
        assert_safe_corpus_path,
        build_gangqinpu_train_caches,
        load_gangqinpu_val_items,
        load_jtd_beats_and_downbeats,
        load_pop909_beats_and_downbeats,
        parse_midi_arrays,
        parse_midi_note_events,
    )

    with pytest.raises(RuntimeError, match="Zero-leakage"):
        assert_safe_corpus_path(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        parse_midi_arrays(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        parse_midi_note_events(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        load_pop909_beats_and_downbeats(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        load_jtd_beats_and_downbeats(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        load_gangqinpu_val_items(bad_path)
    with pytest.raises(RuntimeError, match="Zero-leakage"):
        build_gangqinpu_train_caches(bad_path, tmp_path / "man.json", tmp_path / "out")


def test_gangqinpu_rejects_non_train_shards_and_converts_row_without_pyarrow(tmp_path: pathlib.Path):
    from scorer.m2.corpora.gangqinpu import (
        build_gangqinpu_train_caches,
        load_gangqinpu_val_items,
        row_to_gangqinpu_record,
    )

    for shard in ("data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"):
        with pytest.raises(RuntimeError, match="Zero-leakage"):
            build_gangqinpu_train_caches(
                tmp_path / "gqp",
                tmp_path / "train_man.json",
                tmp_path / "out",
                train_shards=(shard,),
            )

    row = {
        "sample_id": "s1",
        "split": "train",
        "group_id": "g1",
        "score_group_id": "sg1",
        "performance_notes": [
            {"pitch": 64, "time": 0.5, "duration": 0.25, "velocity": 80},
            {"pitch": 60, "time": 0.1, "duration": 0.30, "velocity": 70},
            {"pitch": 67, "time": 0.2, "duration": 0.20, "velocity": 75},  # interpolated
            {"pitch": 10, "time": 0.1, "duration": 0.20, "velocity": 75},  # out of piano range
        ],
        "alignment": {"performance_note_indices": [2], "interpolated_mask": [True]},
        "beats": [
            {"performance_time_sec": 0.1, "is_downbeat": True, "time_signature": "3/4", "beats_per_bar": 3},
            {"performance_time_sec": 0.6, "is_downbeat": False, "time_signature": "3/4", "beats_per_bar": 3},
        ],
        "performance_pedal": [
            {"time": 0.1, "value": 127},
            {"time": 0.4, "value": 0},
            {"time": 0.6, "value": 90},
        ],
    }
    meta = {
        "genre": "classical",
        "timing_tier": "human_like",
        "ts_inferred_frac": 0.0,
        "swing_ratio_est": 0.50,
        "bpm": 120.0,
    }
    rec = row_to_gangqinpu_record(row, meta)
    assert rec["piece_id"] == "s1"
    assert rec["pitches"].tolist() == [60, 64]
    assert rec["pedals"].shape == (2, 2)
    assert rec["time_signatures"] == ((0.1, 3, 4, 3),)
    assert rec["has_label_metre"] is True
    assert rec["has_label_subbeat"] is True
    assert rec["octave_ambig_flag"] is False

    bad_row = dict(row, split="validation")
    with pytest.raises(RuntimeError, match="Non-train split"):
        row_to_gangqinpu_record(bad_row, meta)

    bad_val = tmp_path / "gqp_val_wrong.pkl"
    bad_val.write_bytes(pickle.dumps({"split": "train", "items": []}))
    with pytest.raises(RuntimeError, match="Expected Gangqinpu val split"):
        load_gangqinpu_val_items(bad_val)


def test_eval_multigenre_expected_counts_fail_closed():
    from scorer.m2.corpora import EXPECTED_COUNTS, assert_expected_counts, summarize_all_cohorts

    assert_expected_counts(dict(EXPECTED_COUNTS))

    shrunk = dict(EXPECTED_COUNTS)
    shrunk["carve80"] = 908
    with pytest.raises(ValueError, match="carve80"):
        assert_expected_counts(shrunk)

    missing = dict(EXPECTED_COUNTS)
    del missing["gqp_val"]
    with pytest.raises(ValueError, match="Missing expected dataset"):
        assert_expected_counts(missing)

    extra = dict(EXPECTED_COUNTS)
    extra["other_ds"] = 1
    with pytest.raises(ValueError, match="Unexpected dataset"):
        assert_expected_counts(extra)

    rows = [{"dataset": "pop909_dev", "group_id": "a", "CMLt_pct": 80.0}] * 89
    with pytest.raises(ValueError, match="Missing expected dataset|pop909_dev"):
        summarize_all_cohorts(rows, validate_counts=True)


def test_eval_multigenre_aliases_ci_and_segs_per_piece():
    from scorer.m2.corpora import (
        canonicalize_work_clean,
        classify_mixed_metre,
        classify_nearest_ratio_error,
        group_macro_bootstrap_ci,
        score_grid_item,
        summarize_dataset_rows,
    )

    assert (
        canonicalize_work_clean("Frédéric Chopin::Ballade No. 2 Op. 38")
        == canonicalize_work_clean("Frederic Chopin::Ballade No. 2 Op. 38")
        == "chopin::ballades_2"
    )
    assert (
        canonicalize_work_clean("Ludwig van Beethoven::Piano Sonata No.13 in E flat, Op.27 No.1 2. Allegro molto e vivace")
        != canonicalize_work_clean("Ludwig van Beethoven::Piano Sonata No.13 in E flat, Op.27 No.1 3. Adagio con espressione")
    )

    # Group-macro bootstrap must weight groups equally (not by item count)
    gids = ["g1"] * 9 + ["g2"]
    vals = [100.0] * 9 + [0.0]
    mean, lo, hi = group_macro_bootstrap_ci(gids, vals, num_boot=500, seed=7)
    assert mean == pytest.approx(50.0)
    assert 0.0 <= lo <= mean <= hi <= 100.0

    # score_grid_item + segs_per_piece reporting
    ts_34 = SimpleNamespace(label="3/4")
    ts_44 = SimpleNamespace(label="4/4")
    grid_1seg = SimpleNamespace(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        downbeats_sec=[0.0, 2.0],
        downbeat_indices=[0, 4],
        measure_time_signatures=lambda: [(0, 2, ts_44)],
    )
    grid_3seg = SimpleNamespace(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        downbeats_sec=[0.0, 2.0],
        downbeat_indices=[0, 4],
        measure_time_signatures=lambda: [(0, 1, ts_44), (1, 2, ts_34), (2, 3, ts_44)],
    )
    base_item = {
        "dataset": "pop909_dev",
        "id": "001",
        "work_id": "w1",
        "group_id": "a1",
        "work_clean": "w1",
        "source": "pop909",
        "primary_ts_clean": "4/4",
        "dominant_ts_raw": "4/4",
        "gt_bpb": 4,
        "gt_bpm": 120.0,
        "gt_beats_trim": np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        "gt_downbeats_trim": np.asarray([0.0, 2.0]),
    }
    r1 = score_grid_item(base_item, grid_1seg, beat_metrics_fn=lambda a, b: (1.0, 0.9, 0.95), downbeat_f1_fn=lambda a, b: 0.8)
    r2 = score_grid_item(
        dict(base_item, id="002", group_id="a2"),
        grid_3seg,
        beat_metrics_fn=lambda a, b: (1.0, 0.7, 0.85),
        downbeat_f1_fn=lambda a, b: 0.6,
    )
    assert r1["num_metre_segments"] == 1
    assert r2["num_metre_segments"] == 3
    summ = summarize_dataset_rows("pop909_dev", [r1, r2], num_boot=200, seed=11)
    assert summ["all"]["item_mean"]["segs_per_piece"] == pytest.approx(2.0)
    assert summ["all"]["group_macro"]["segs_per_piece"] == pytest.approx(2.0)
    assert "CMLt" in summ["all"]["group_macro"]["ci95"]

    cls, ratio, _ = classify_nearest_ratio_error(
        [0.0, 0.5, 1.0, 1.5],
        [0.0, 1.0, 2.0, 3.0],
        0.0,
    )
    assert cls == "2" and ratio == pytest.approx(2.0)

    mm = classify_mixed_metre([(0.0, "4/4", 4), (4.0, "3/4", 3)], [0.0, 2.0, 4.0, 5.5], 8.0)
    assert mm["is_mixed_metre"] is True and mm["primary_ts_clean"] == "mixed_metre"


def test_pop909_jtd_midi_and_beat_parsers(tmp_path: pathlib.Path):
    from scorer.m2.corpora import (
        compute_inactive_intervals,
        load_jtd_beats_and_downbeats,
        load_pop909_beats_and_downbeats,
        parse_midi_arrays,
    )

    mid = mido.MidiFile(ticks_per_beat=1000)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=1000000, time=0))  # 1 tick = 1 ms
    # Normal piano note
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=100))
    # Bleed transient (vel < 20, dur < 30 ms)
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=10, time=100))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=10))
    # Drum channel 9 note (ignored always)
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=50))
    tr.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=50))
    mid_path = tmp_path / "sample.mid"
    mid.save(str(mid_path))

    ons_all, _, pits_all, _, bleed0 = parse_midi_arrays(mid_path, drop_bleed=False)
    assert pits_all.tolist() == [60, 64]
    assert bleed0 == 0
    assert ons_all.size == 2

    ons_f, _, pits_f, _, bleed1 = parse_midi_arrays(mid_path, drop_bleed=True)
    assert pits_f.tolist() == [60]
    assert bleed1 == 1

    pop_bt = tmp_path / "beat_midi.txt"
    pop_bt.write_text("0.0 1.0 1.0\n0.5 2.0 0.0\n1.0 1.0 0.0\n", encoding="utf-8")
    b, db, bt = load_pop909_beats_and_downbeats(pop_bt)
    assert b.tolist() == [0.0, 0.5, 1.0]
    assert db.tolist() == [0.0]
    assert bt == ("db", "b", "b")

    jtd_csv = tmp_path / "beats.csv"
    jtd_csv.write_text("beats,metre_auto\n0.0,1\n0.5,2\n1.0,1\n1.5,2\n2.0,1\n", encoding="utf-8")
    jb, jdb, jbt, jidx = load_jtd_beats_and_downbeats(jtd_csv)
    assert jb.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert jdb.tolist() == [0.0, 1.0, 2.0]
    assert jidx == [0, 2, 4]
    assert jbt == ("db", "b", "db", "b", "db")

    inact = compute_inactive_intervals(np.asarray([0.1, 0.2]), jb, jidx)
    assert inact.tolist() == [[1.0, 2.0]]


def test_review_hardening_jtd_carve80_gqp_and_eval_multigenre(tmp_path: pathlib.Path):
    from scorer.m2.corpora.eval_multigenre import build_accl_candidates, score_grid_item
    from scorer.m2.corpora.gangqinpu import row_to_gangqinpu_record
    from scorer.m2.corpora.pop909_jtd import _matches_carve80, build_jtd_record
    from scorer.m2.split_policy import canonical_work_equiv_keys

    # 1. Gangqinpu rejects empty score_group_id (no fallback to group_id or sample_id)
    bad_gqp_row = {
        "sample_id": "s1",
        "split": "train",
        "group_id": "g1",
        "score_group_id": "",
        "performance_notes": [],
        "alignment": {},
        "beats": [],
        "performance_pedal": [],
    }
    meta = {
        "genre": "classical",
        "timing_tier": "human_like",
        "ts_inferred_frac": 0.0,
        "swing_ratio_est": 0.50,
        "bpm": 120.0,
    }
    with pytest.raises(ValueError, match="score_group_id"):
        row_to_gangqinpu_record(bad_gqp_row, meta)

    # 2. JTD build_jtd_record emits boolean is_jtd_shared_tune (conservative default=True)
    mid = mido.MidiFile(ticks_per_beat=1000)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=1000000, time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=200))
    mid_path = tmp_path / "jtd.mid"
    mid.save(str(mid_path))
    jtd_csv = tmp_path / "jtd_beats.csv"
    jtd_csv.write_text("beats,metre_auto\n0.0,1\n0.5,2\n1.0,1\n1.5,2\n", encoding="utf-8")
    jtd_meta = {
        "id": "j1",
        "work_family": "Autumn Leaves",
        "pianist_family": "p1",
        "hygiene_pass_strict": True,
        "midi_path": str(mid_path),
        "beats_csv_path": str(jtd_csv),
    }
    rec_default, _, _ = build_jtd_record(jtd_meta, parse_pedals_fn=lambda _p: ())
    assert rec_default["is_jtd_shared_tune"] is True
    rec_shared, _, _ = build_jtd_record(jtd_meta, parse_pedals_fn=lambda _p: (), dev_shared_titles={"autumn leaves!"})
    assert rec_shared["is_jtd_shared_tune"] is True
    rec_disjoint, _, _ = build_jtd_record(jtd_meta, parse_pedals_fn=lambda _p: (), dev_shared_titles={"all the things you are"})
    assert rec_disjoint["is_jtd_shared_tune"] is False

    # 3. Tightened carve80 match catches alias & token containment without digit collision
    val_wids = {"chopin ballades 1"}
    val_eq = set(canonical_work_equiv_keys("chopin::ballades_1")) | set(canonical_work_equiv_keys("beethoven::piano_sonatas_21"))
    val_toks = {("chopin", "ballades", "1"), ("beethoven", "piano", "sonatas", "21")}
    assert _matches_carve80({"work_id": "chopin::op_23_"}, val_wids, val_eq, val_toks, canonical_work_equiv_keys)
    assert _matches_carve80({"work_id": "chopin::ballades_1_live"}, val_wids, val_eq, val_toks, canonical_work_equiv_keys)
    assert not _matches_carve80({"work_id": "beethoven::piano_sonatas_2"}, val_wids, val_eq, val_toks, canonical_work_equiv_keys)

    # 4. DB_F1_pct is 0.0 (not None) when ref has downbeats and prediction has none
    empty_db_grid = SimpleNamespace(
        beats_sec=[0.0, 0.5, 1.0, 1.5],
        downbeats_sec=[],
        downbeat_indices=[],
        metre_segments=[],
        measure_time_signatures=lambda: [],
    )
    item = {
        "dataset": "pop909_dev",
        "id": "d1",
        "work_id": "w1",
        "group_id": "g1",
        "work_clean": "w1",
        "source": "pop909",
        "primary_ts_clean": "4/4",
        "dominant_ts_raw": "4/4",
        "gt_bpb": 4,
        "gt_bpm": 120.0,
        "gt_beats_trim": np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        "gt_downbeats_trim": np.asarray([0.0, 2.0]),
    }
    scored = score_grid_item(
        item,
        empty_db_grid,
        beat_metrics_fn=lambda _a, _b: (0.0, 0.0, 0.0),
        downbeat_f1_fn=lambda _a, _b: 1.0,
    )
    assert scored["DB_F1_pct"] == 0.0

    # 5. AccL-CMLt: 0.5x candidates use downbeat-anchored phases only, and 3/4 disallows 0.5x
    gt_b = np.arange(8, dtype=np.float64) * 0.5
    cands_44 = build_accl_candidates(
        gt_b,
        np.asarray([0.0, 2.0]),
        dataset="pop909_dev",
        primary_ts_clean="4/4",
        gt_bpm=120.0,
    )
    labels_44 = [lbl for lbl, _ in cands_44]
    assert "ts_2_2_4_4_05x_ph0" in labels_44
    assert "ts_2_2_4_4_05x_ph1" not in labels_44

    cands_34 = build_accl_candidates(
        gt_b,
        np.asarray([0.0, 1.5]),
        dataset="pop909_dev",
        primary_ts_clean="3/4",
        gt_bpm=120.0,
        octave_ambig_flag=True,
    )
    assert not any("05x" in lbl for lbl, _ in cands_34)

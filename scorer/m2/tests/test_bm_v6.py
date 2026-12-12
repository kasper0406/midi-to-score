"""Unit and integration tests for BM v6 (transition/pooling heads, cache CLI wiring, & joint decoder)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scorer.m2 import beat_metre_nnx
from scorer.m2.beat_metre_nnx import (
    MAX_BM_SEGS,
    BeatMetreConfig,
    BeatMetreDecodeConfig,
    BeatMetreTransformerNNX,
    _build_augmented_bm_example,
    _build_bm_transition_and_segment_targets,
    _build_real_grid_bm_example,
    _compute_written_to_counts,
    _empty_bm_example,
    _load_cached_tx_any,
    _load_m1_seed_cache_readonly,
    _precompute_or_load_m1_cache,
    _resolve_cached_transcription_path,
    compute_beat_metre_loss,
    load_beat_metre_checkpoint,
    predict_beat_metre,
    refine_grid_with_beat_metre,
    save_beat_metre_checkpoint,
    train_beat_metre,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.reconciler import _respects_user_locks
from scorer.m2.vocab import (
    BM_FEATURE_DIM,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    written_ts_quarters_per_beat,
)
from scorer.types import NoteEvent, PedalInterval, TimeSignature


def _make_grid(
    beats_sec: list[float],
    downbeat_indices: list[int],
    grouping_id: int,
    written_ts_id: int,
    *,
    locks: list[UserOverrideLock] | None = None,
) -> BeatGridV2:
    seg = MetreSegment(
        start_bar=0,
        end_bar=max(1, len(downbeat_indices)),
        pulse_grouping_id=grouping_id,
        written_ts_id=written_ts_id,
        quarters_per_beat=float(written_ts_quarters_per_beat(written_ts_id, grouping_id)),
    )
    med_ibi = float(np.median(np.diff(beats_sec))) if len(beats_sec) >= 2 else 0.5
    return BeatGridV2(
        beats_sec=list(beats_sec),
        downbeat_indices=list(downbeat_indices),
        metre_segments=[seg],
        pickup_beats=downbeat_indices[0] if downbeat_indices else 0,
        tempo_bpm_median=60.0 / max(med_ibi, 1e-3),
        beat_confidences=[0.9] * len(beats_sec),
        locks=list(locks or ()),
    )


def _make_bm_preds_arr(
    grp_per_beat: np.ndarray,
    wts_per_beat: np.ndarray,
    db_indices: set[int],
    *,
    grp_logits_override: np.ndarray | None = None,
    wts_logits_override: np.ndarray | None = None,
    gchg_probs: np.ndarray | None = None,
    wchg_probs: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n_b = len(grp_per_beat)
    db_p = np.full((n_b,), 0.03, dtype=np.float32)
    for di in db_indices:
        if 0 <= di < n_b:
            db_p[di] = 0.94
    db_lg = np.log(db_p / (1.0 - db_p)).astype(np.float32)

    if grp_logits_override is not None:
        grp_lg = grp_logits_override.astype(np.float32)
    else:
        grp_lg = np.full((n_b, 10), -3.5, dtype=np.float32)
        grp_lg[np.arange(n_b), grp_per_beat] = 3.5
    ge = np.exp(grp_lg - np.max(grp_lg, axis=-1, keepdims=True))
    grp_p = (ge / np.sum(ge, axis=-1, keepdims=True)).astype(np.float32)

    if wts_logits_override is not None:
        wts_lg = wts_logits_override.astype(np.float32)
    else:
        wts_lg = np.full((n_b, len(WRITTEN_TS_NAMES)), -4.5, dtype=np.float32)
        wts_lg[np.arange(n_b), wts_per_beat] = 3.5

    oct_p = np.tile([0.05, 0.90, 0.05], (n_b, 1)).astype(np.float32)
    oct_lg = np.log(oct_p).astype(np.float32)

    out: dict[str, np.ndarray] = {
        "downbeat_probs": db_p,
        "downbeat_logits": db_lg,
        "grouping_logits": grp_lg,
        "grouping_probs": grp_p,
        "written_ts_logits": wts_lg,
        "octave_probs": oct_p,
        "octave_logits": oct_lg,
    }
    if gchg_probs is not None:
        p_clip = np.clip(gchg_probs.astype(np.float32), 1e-5, 1.0 - 1e-5)
        out["grouping_change_probs"] = p_clip
        out["grouping_change_logits"] = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    if wchg_probs is not None:
        p_clip = np.clip(wchg_probs.astype(np.float32), 1e-5, 1.0 - 1e-5)
        out["written_change_probs"] = p_clip
        out["written_change_logits"] = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    return out


def test_bm_v5_legacy_checkpoint_and_forward_parity(tmp_path):
    """Legacy v5 checkpoint (without `use_transition_heads` key) loads identically and omits v6 keys."""
    cfg_v5 = BeatMetreConfig(
        max_beats=32,
        feature_dim=BM_FEATURE_DIM,
        d_model=32,
        num_heads=4,
        num_layers=2,
        use_transition_heads=False,
    )
    m_v5 = BeatMetreTransformerNNX(cfg_v5, rngs=nnx.Rngs(7))
    ckpt_path = tmp_path / "v5_legacy.pkl"
    save_beat_metre_checkpoint(ckpt_path, m_v5, cfg_v5, {"step": 100})

    # Strip `use_transition_heads` from payload["config"] to simulate pre-Wave-2 v5 pickles on disk
    payload = pickle.loads(ckpt_path.read_bytes())
    payload["config"].pop("use_transition_heads", None)
    ckpt_path.write_bytes(pickle.dumps(payload))

    loaded_v5, extra = load_beat_metre_checkpoint(ckpt_path)
    assert loaded_v5.config.use_transition_heads is False
    assert extra == {"step": 100}

    beats = [0.5 * i for i in range(12)]
    notes = [NoteEvent(t, t + 0.3, 60, 80, f"n{i}") for i, t in enumerate(beats)]
    p_orig = predict_beat_metre(m_v5, notes, [], beats)
    p_load = predict_beat_metre(loaded_v5, notes, [], beats)
    assert set(p_orig.keys()) == {
        "downbeat_logits",
        "downbeat_probs",
        "grouping_logits",
        "grouping_probs",
        "written_ts_logits",
        "written_ts_probs",
        "octave_logits",
        "octave_probs",
    }
    np.testing.assert_allclose(p_orig["grouping_logits"], p_load["grouping_logits"], atol=1e-5)

    # Also check legacy batch without transition keys runs cleanly in compute_beat_metre_loss
    ex = _empty_bm_example(max_beats=32, feature_dim=BM_FEATURE_DIM)
    ex["valid_mask"][:8] = 1.0
    ex["metre_mask"][:8] = 1.0
    ex["octave_mask"][:8] = 1.0
    legacy_batch = {
        k: jnp.asarray(ex[k][None, ...])
        for k in ("x_beats", "valid_mask", "metre_mask", "octave_mask", "downbeat", "grouping", "written_ts", "octave")
    }
    loss_v5, aux_v5 = compute_beat_metre_loss(loaded_v5, legacy_batch, deterministic=True)
    assert np.isfinite(float(loss_v5))
    assert float(aux_v5["seg_pool"]) == 0.0
    assert float(aux_v5["grp_chg"]) == 0.0


def test_bm_v6_targets_forward_ckpt_calib_and_gradients(tmp_path):
    """BM v6 forward shapes, checkpoint calibration extra, segment/piece/transition targets, and JIT grads work."""
    cfg_v6 = BeatMetreConfig(
        max_beats=64,
        feature_dim=BM_FEATURE_DIM,
        d_model=32,
        num_heads=4,
        num_layers=2,
        use_transition_heads=True,
    )
    model_v6 = BeatMetreTransformerNNX(cfg_v6, rngs=nnx.Rngs(11))
    assert model_v6.config.use_transition_heads is True

    # Verify v6 checkpoint round-trip preserves heads & transition_calibration in `extra`
    calib = {"grp_chg": (1.15, -0.20), "wts_chg": (0.95, 0.15)}
    ckpt_v6 = tmp_path / "bm_v6.pkl"
    save_beat_metre_checkpoint(ckpt_v6, model_v6, cfg_v6, {"transition_calibration": calib})
    loaded_v6, loaded_extra = load_beat_metre_checkpoint(ckpt_v6)
    assert loaded_v6.config.use_transition_heads is True
    assert loaded_extra["transition_calibration"] == calib

    beats = [0.5 * i for i in range(20)]
    notes = [NoteEvent(t, t + 0.3, 60 + (i % 4), 80, f"n{i}") for i, t in enumerate(beats)]
    preds_v6 = predict_beat_metre(loaded_v6, notes, [], beats, extra=loaded_extra)
    assert preds_v6["grouping_change_logits"].shape == (20,)
    assert preds_v6["grouping_change_probs"].shape == (20,)
    assert preds_v6["written_change_logits"].shape == (20,)
    assert preds_v6["written_change_probs"].shape == (20,)
    assert preds_v6["transition_calibration"] == calib
    # Also verify calibration propagates automatically when caller discards `extra` (`load_beat_metre_checkpoint(ckpt)[0]`)
    preds_no_extra = predict_beat_metre(loaded_v6, notes, [], beats)
    assert preds_no_extra["transition_calibration"] == calib
    assert np.all((preds_v6["grouping_change_probs"] >= 0.0) & (preds_v6["grouping_change_probs"] <= 1.0))

    # Build both a multi-TS example AND a constant hard-negative example cleanly
    rng = np.random.default_rng(123)
    ts_multi = [(0.0, TimeSignature(4, 4), 4), (8.0, TimeSignature(3, 4), 3)]
    beats_m = [0.5 * i for i in range(32)]  # 0..7.5s = 4/4 (16 beats), 8.0..15.5s = 3/4 (16 beats)
    dbs_m = [0.0, 2.0, 4.0, 6.0, 8.0, 9.5, 11.0, 12.5, 14.0]
    notes_m = [NoteEvent(t, t + 0.35, 60, 80, f"m{i}") for i, t in enumerate(beats_m)]
    ex_multi = _build_augmented_bm_example(
        notes_m, [], beats_m, dbs_m, ts_multi, rng, max_beats=64, feature_dim=BM_FEATURE_DIM, augment=False
    )
    assert ex_multi["change_mask"][0] == 0.0
    assert ex_multi["change_mask"][16] == 1.0
    assert ex_multi["grouping_change"][16] == 1.0 and float(np.sum(ex_multi["grouping_change"])) == 1.0
    assert ex_multi["written_change"][16] == 1.0 and float(np.sum(ex_multi["written_change"])) == 1.0
    assert float(ex_multi["piece_is_const"]) == 0.0
    assert ex_multi["seg_ids"][0] == 0 and ex_multi["seg_ids"][16] == 1 and ex_multi["seg_ids"][32] == -1
    assert ex_multi["seg_valid"].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    # Constant crop hard-negative example + empty example
    ts_const = [(0.0, TimeSignature(4, 4), 4)]
    ex_const = _build_augmented_bm_example(
        notes_m, [], beats_m, dbs_m, ts_const, rng, max_beats=64, feature_dim=BM_FEATURE_DIM, augment=False
    )
    assert float(ex_const["piece_is_const"]) == 1.0
    assert int(ex_const["piece_grp"]) == PULSE_GROUPING_TO_ID["4-sim"]
    assert int(ex_const["piece_wts"]) == WRITTEN_TS_TO_ID["4/4"]
    assert float(np.sum(ex_const["grouping_change"])) == 0.0
    assert float(np.sum(ex_const["change_mask"])) == 31.0

    # Real-grid example emits all transition & segment keys identically
    pg = _make_grid(beats_m, [0, 4, 8, 12, 16, 19, 22, 25, 28], PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"])
    ex_real = _build_real_grid_bm_example(
        {"notes": notes_m, "pedals": [], "beats_sec": beats_m, "downbeats_sec": dbs_m, "time_signatures": ts_multi, "pred_grid": pg},
        rng,
        max_beats=64,
        feature_dim=BM_FEATURE_DIM,
        emit_jitter_pair=True,
    )
    ex_multi["x_beats_jitter"] = ex_multi["x_beats"].copy()
    ex_const["x_beats_jitter"] = ex_const["x_beats"].copy()
    assert set(ex_real.keys()) == set(ex_multi.keys())

    # Also test segment overflow capping cleanly at MAX_BM_SEGS = 6
    m_ov = np.ones((16,), dtype=np.float32)
    g_ov = np.array([i % 5 for i in range(16)], dtype=np.int32)
    w_ov = np.zeros((16,), dtype=np.int32)
    ov_tgt = _build_bm_transition_and_segment_targets(m_ov, g_ov, w_ov, max_segs=MAX_BM_SEGS)
    assert ov_tgt["seg_ids"][0] == 0 and ov_tgt["seg_ids"][5] == 5 and ov_tgt["seg_ids"][6] == -1

    batch = {k: jnp.asarray(np.stack([ex_multi[k], ex_const[k]], axis=0)) for k in ex_multi}
    graphdef, params, rest = nnx.split(model_v6, nnx.Param, ...)

    @jax.jit
    def _jit_grad(p_st, b_st):
        def _loss_fn(p):
            m = nnx.merge(graphdef, p, rest)
            return compute_beat_metre_loss(m, b_st, deterministic=True, jitter_consistency_weight=0.1)

        (tot, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p_st)
        return tot, aux, grads

    tot, aux, grads = _jit_grad(params, batch)
    assert np.isfinite(float(tot))
    for k in ("total", "downbeat", "grouping", "written_ts", "octave", "seg_pool", "piece_pool", "grp_chg", "wts_chg"):
        assert np.isfinite(float(aux[k])) and float(aux[k]) > 0.0, f"Expected finite >0 loss for {k}, got {aux[k]}"

    g_dict = nnx.to_pure_dict(grads)
    assert float(np.linalg.norm(np.asarray(g_dict["grouping_change_head"]["kernel"]))) > 0.0
    assert float(np.linalg.norm(np.asarray(g_dict["written_change_head"]["kernel"]))) > 0.0
    assert float(np.linalg.norm(np.asarray(g_dict["grouping_head"]["kernel"]))) > 0.0
    assert float(np.linalg.norm(np.asarray(g_dict["written_ts_head"]["kernel"]))) > 0.0


def test_v050_cache_without_checkpoint_and_m1_precompute_seed(tmp_path):
    """`--v050-cache` resolves without checkpoint dir and `--m1-precompute-cache` reuses read-only & filters cleanly."""
    # 1. Resolve JSON & hashed JSON caches without checkpoint dir
    cache_dir = tmp_path / "v050_cache"
    cache_dir.mkdir(parents=True)
    payload_a = {
        "meta": {"source": "test"},
        "notes": [{"onset_sec": 0.5, "offset_sec": 0.9, "pitch": 60, "velocity": 80, "note_id": "n0"}],
        "pedals": [{"onset_sec": 0.4, "offset_sec": 1.2, "value": 1.0}],
    }
    p_a = cache_dir / "Composer__PieceA__deadbeef1234.json"
    p_a.write_text(json.dumps(payload_a), encoding="utf-8")
    p_b = cache_dir / "Composer__PieceB.json"
    p_b.write_text(json.dumps(payload_a), encoding="utf-8")

    found_a = _resolve_cached_transcription_path(cache_dir, "Composer/PieceA.mid", probe=None)
    found_b = _resolve_cached_transcription_path(cache_dir, "Composer/PieceB.mid", probe=None)
    assert found_a == p_a and found_b == p_b
    na, pa, _ = _load_cached_tx_any(found_a)
    assert len(na) == 1 and na[0].pitch == 60 and len(pa) == 1

    # Strict probe miss must NOT fall through to another checkpoint's hash; mixed meta filters & ambiguous hashes reject
    class _MissProbe:
        def cache_path_for(self, pid):
            return cache_dir / f"{pid.replace('/', '__')}__missing9999.json"

    assert _resolve_cached_transcription_path(cache_dir, "Composer/PieceA.mid", probe=_MissProbe()) is None

    v040_other = cache_dir / "Composer__PieceC__aaa111.json"
    v050_right = cache_dir / "Composer__PieceC__bbb222.json"
    v040_other.write_text(
        json.dumps({"meta": {"piece_id": "Composer/PieceC", "finger_release": False, "offset_semantics": 1.0}, "notes": [], "pedals": []}),
        encoding="utf-8",
    )
    v050_right.write_text(
        json.dumps({"meta": {"piece_id": "Composer/PieceC", "finger_release": True, "offset_semantics": 0.0}, "notes": [], "pedals": []}),
        encoding="utf-8",
    )
    assert (
        _resolve_cached_transcription_path(
            cache_dir, "Composer/PieceC", probe=None, expected_finger_release=True, expected_offset_semantics=0.0
        )
        == v050_right
    )
    (cache_dir / "Composer__PieceC__ccc333.json").write_text(
        json.dumps({"meta": {"piece_id": "Composer/PieceC", "finger_release": True, "offset_semantics": 0.0}, "notes": [], "pedals": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        _resolve_cached_transcription_path(
            cache_dir, "Composer/PieceC", probe=None, expected_finger_release=True, expected_offset_semantics=0.0
        )

    # 2. Read-only seed cache reuse + strict filtered item / signature checks
    ckpt_file = tmp_path / "model1_best.pkl"
    ckpt_file.write_bytes(b"fake_m1_ckpt_bytes")
    st = ckpt_file.stat()
    fp = {"schema_version": 4, "ckpt": str(ckpt_file.resolve()), "mtime": float(st.st_mtime), "size": int(st.st_size)}

    notes_ok = [NoteEvent(0.5, 0.9, 60, 80, "n0"), NoteEvent(1.0, 1.4, 62, 80, "n1")]
    item_ok = {"piece_id": "Composer/PieceA", "source_kind": "asap_v050_fr", "notes": notes_ok, "pedals": [], "offset_semantics": 0.0}
    item_bad_sig = {"piece_id": "Composer/PieceB", "source_kind": "asap_v050_fr", "notes": notes_ok, "pedals": [], "offset_semantics": 0.0}
    sig_ok = (2, 0.5, 1.0, 0, 0.0)
    seed_path = tmp_path / "seed" / "m1_precompute_cache.pkl"
    seed_path.parent.mkdir(parents=True)
    seed_payload = {
        "fingerprint": fp,
        "items": {
            ("Composer/PieceA", "asap_v050_fr"): {
                "input_sig": sig_ok,
                "m1_preds": {"timeline_origin_sec": np.asarray(0.0, dtype=np.float64)},
                "pred_grid": _make_grid([0.5, 1.0, 1.5, 2.0], [0], 2, 0),
            },
            ("Composer/PieceB", "asap_v050_fr"): {
                "input_sig": (99, 0.0, 1.0, 0, 0.0),  # stale mismatched signature
                "m1_preds": {"timeline_origin_sec": np.asarray(0.0, dtype=np.float64)},
                "pred_grid": _make_grid([0.5, 1.0, 1.5, 2.0], [0], 2, 0),
            },
            ("Excluded/Work", "asap_clean"): {
                "input_sig": sig_ok,
                "m1_preds": {"timeline_origin_sec": np.asarray(0.0, dtype=np.float64)},
                "pred_grid": _make_grid([0.5, 1.0, 1.5, 2.0], [0], 2, 0),
            },
        },
    }
    with seed_path.open("wb") as f:
        pickle.dump(seed_payload, f)
    seed_bytes_before = seed_path.read_bytes()
    seed_mtime_before = seed_path.stat().st_mtime_ns

    # _load_m1_seed_cache_readonly must drop mismatched signature AND excluded pieces not in items
    loaded_seed = _load_m1_seed_cache_readonly(seed_path, [item_ok, item_bad_sig], expected_ckpt=ckpt_file)
    assert list(loaded_seed.keys()) == [("Composer/PieceA", "asap_v050_fr")]

    # _precompute_or_load_m1_cache reuses seed for item_ok without spawning subprocess and never touches seed file
    out_cache = tmp_path / "out" / "m1_precompute_cache.pkl"
    m1_res = _precompute_or_load_m1_cache(ckpt_file, [item_ok], out_cache, seed_cache_path=seed_path)
    assert ("Composer/PieceA", "asap_v050_fr") in m1_res
    assert seed_path.read_bytes() == seed_bytes_before
    assert seed_path.stat().st_mtime_ns == seed_mtime_before
    assert not out_cache.exists()

    # Aliasing read-only seed_cache_path as writable cache_path fails closed
    with pytest.raises(ValueError, match="alias"):
        _precompute_or_load_m1_cache(ckpt_file, [item_ok], seed_path, seed_cache_path=seed_path)


def test_train_beat_metre_v6_metrics_recorded(tmp_path, monkeypatch):
    """End-to-end 2-step CPU smoke of `train_beat_metre(..., use_transition_heads=True)` records dev transition metrics."""
    # Minimal ASAP+manifest mock directory cleanly isolated inside tmp_path
    asap_dir = tmp_path / "asap"
    maestro_dir = tmp_path / "maestro"
    v050_dir = tmp_path / "v050_cache"
    out_dir = tmp_path / "bm_v6_run"
    asap_dir.mkdir()
    maestro_dir.mkdir()
    v050_dir.mkdir()

    beats = [0.5 * i for i in range(24)]
    dbs = [0.0, 2.0, 4.0, 6.0, 8.0, 9.5, 11.0]
    ts = [(0.0, TimeSignature(4, 4), 4), (8.0, TimeSignature(3, 4), 3)]
    notes = [NoteEvent(t, t + 0.35, 60 + (i % 5), 80, f"n{i}") for i, t in enumerate(beats)]

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "Tr1", "canonical_work_id": "w_tr1", "split": "train"},
                    {"piece_id": "Dv1", "canonical_work_id": "w_dv1", "split": "internal_dev"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Create cached v050 transcription for Dv1 without passing v050_checkpoint_dir
    (v050_dir / "Dv1__abcd1234.json").write_text(
        json.dumps(
            {
                "meta": {},
                "notes": [{"onset_sec": n.onset_sec, "offset_sec": n.offset_sec, "pitch": n.pitch, "velocity": n.velocity, "note_id": n.note_id} for n in notes],
                "pedals": [],
            }
        ),
        encoding="utf-8",
    )

    class _MockEntry:
        def __init__(self, pid):
            self.piece_id = pid

    class _MockPiece:
        def __init__(self, pid):
            self.piece_id = pid
            self.notes = list(notes)
            self.pedals = []
            self.beats_sec = list(beats)
            self.downbeats_sec = list(dbs)
            self.beat_types = ["b"] * len(beats)
            self.time_signatures = list(ts)

    from scorer import asap_loader

    monkeypatch.setattr(asap_loader, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(asap_loader, "list_asap_entries", lambda _a, _m, annotations=None: [_MockEntry("Tr1"), _MockEntry("Dv1")])
    monkeypatch.setattr(asap_loader, "load_asap_piece", lambda e, _a, _m, annotations=None, load_score_alignment=False: _MockPiece(e.piece_id))

    # Provide read-only M1 seed cache matching Dv1 exact signature without checkpoint dir!
    seed_cache = tmp_path / "seed_m1.pkl"
    seed_grid = _make_grid(beats, [0, 4, 8, 12, 16, 19, 22], 2, 0)
    seed_sig = (len(notes), round(notes[0].onset_sec, 4), round(notes[-1].onset_sec, 4), 0, 0.0)
    with seed_cache.open("wb") as f:
        pickle.dump(
            {
                "fingerprint": {"schema_version": 4},
                "items": {
                    ("Dv1", "asap_v050_fr"): {
                        "input_sig": seed_sig,
                        "m1_preds": {"timeline_origin_sec": np.asarray(0.0, dtype=np.float64)},
                        "pred_grid": seed_grid,
                    }
                },
            },
            f,
        )

    best_ckpt = train_beat_metre(
        manifest_path=manifest_path,
        asap_dir=asap_dir,
        maestro_dir=maestro_dir,
        v050_cache_dir=v050_dir,
        m1_precompute_cache=seed_cache,
        output_dir=out_dir,
        num_steps=2,
        batch_size=2,
        num_workers=0,
        use_bf16=False,
        eval_every=2,
        use_transition_heads=True,
        seed=5,
    )
    assert best_ckpt.is_file()
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    val_m = json.loads((out_dir / "val_metrics.json").read_text(encoding="utf-8"))
    for rec in (hist[-1], val_m):
        assert "dev_grp_chg_f1" in rec and "dev_wts_chg_f1" in rec and "dev_e2e_written_to_f1" in rec
        assert "dev_e2e_work_db_f1" in rec  # proves v050_cache + seed_cache populated dev_e2e_cache cleanly!


def test_joint_decoder_written_only_rescue_and_no_double_charge():
    """Joint decoder catches short written-only switches (`4/4 -> 4/2`), rescues `4/4 -> 2/2`, and avoids double toll."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    g_2sim = PULSE_GROUPING_TO_ID["2-sim"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_4_2 = WRITTEN_TS_TO_ID["4/2"]
    w_2_2 = WRITTEN_TS_TO_ID["2/2"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]

    # Case A: Short 2-bar written-only switch `4/4 -> 4/2` inside `4-sim` (< written_ts_min_dwell_bars=6)
    beats_a = [0.5 * i for i in range(48)]  # 12 bars of 4/4
    dbs_a = list(range(0, 48, 4))
    grid_a = _make_grid(beats_a, dbs_a, g_4sim, w_4_4)
    grp_a = np.full((48,), g_4sim, dtype=np.int32)
    wts_a = np.full((48,), w_4_4, dtype=np.int32)
    wts_a[24:32] = w_4_2  # 2 bars (bars 6..7) of 4/2!
    wchg_a = np.zeros((48,), dtype=np.float32)
    wchg_a[24] = 0.96
    wchg_a[32] = 0.96
    bm_a_v5 = _make_bm_preds_arr(grp_a, wts_a, set(dbs_a))
    bm_a_v6 = _make_bm_preds_arr(grp_a, wts_a, set(dbs_a), wchg_probs=wchg_a)

    out_a_v5 = refine_grid_with_beat_metre(grid_a, bm_a_v5)
    out_a_v6 = refine_grid_with_beat_metre(grid_a, bm_a_v6)
    assert out_a_v5.segment_at_beat(24).written_ts_id == w_4_4  # blocked by min_dwell=6 & Cw=65
    assert out_a_v6.segment_at_beat(0).written_ts_id == w_4_4
    assert out_a_v6.segment_at_beat(24).written_ts_id == w_4_2
    assert out_a_v6.segment_at_beat(36).written_ts_id == w_4_4

    # Case B: Rescue `4/4 -> 2/2` where grouping head slightly prefers 4-sim over 2-sim (`+0.3` margin),
    # so greedy grouping commits to 4-sim, while joint (grouping + written_ts) rescues 2/2!
    beats_b = [0.5 * i for i in range(48)]
    dbs_b = list(range(0, 48, 4))
    grid_b = _make_grid(beats_b, dbs_b, g_4sim, w_4_4)
    grp_lg_b = np.full((48, 10), -4.0, dtype=np.float32)
    grp_lg_b[:, g_4sim] = 3.5
    grp_lg_b[32:48, g_4sim] = 3.0
    grp_lg_b[32:48, g_2sim] = 2.6  # greedy grouping STILL prefers 4-sim by +0.4/beat on bars 8..11!
    wts_b = np.full((48,), w_4_4, dtype=np.int32)
    wts_b[32:48] = w_2_2  # written_ts strongly says 2/2!
    gchg_b = np.full((48,), 0.01, dtype=np.float32)
    wchg_b = np.full((48,), 0.01, dtype=np.float32)
    gchg_b[32] = 0.97
    wchg_b[32] = 0.97

    bm_b_v5 = _make_bm_preds_arr(np.full((48,), g_4sim, dtype=np.int32), wts_b, set(dbs_b), grp_logits_override=grp_lg_b)
    bm_b_v6 = _make_bm_preds_arr(
        np.full((48,), g_4sim, dtype=np.int32),
        wts_b,
        set(dbs_b),
        grp_logits_override=grp_lg_b,
        gchg_probs=gchg_b,
        wchg_probs=wchg_b,
    )
    out_b_v5 = refine_grid_with_beat_metre(grid_b, bm_b_v5)
    out_b_v6 = refine_grid_with_beat_metre(grid_b, bm_b_v6)
    assert out_b_v5.segment_at_beat(36).pulse_grouping_id == g_4sim
    assert out_b_v5.segment_at_beat(36).written_ts_id != w_2_2
    assert out_b_v6.segment_at_beat(0).written_ts_id == w_4_4
    assert out_b_v6.segment_at_beat(36).pulse_grouping_id == g_2sim
    assert out_b_v6.segment_at_beat(36).written_ts_id == w_2_2

    # Case C: Joint switch `4/4 -> 3/4 -> 4/4` avoids double-charging `g_cost + w_cost` at the same barline
    # Total emission advantage of 3/4 switch on [16..28) (4 bars = 12 beats of 3-sim):
    # grp (+15.6) + DB (+15.9) + modest written_ts (+12.0) = ~+43.5 > single toll (36.0) yet < double toll (76.0).
    beats_c = [0.5 * i for i in range(44)]
    grid_c = _make_grid(beats_c, list(range(0, 44, 4)), g_4sim, w_4_4)
    grp_lg_c = np.full((44, 10), -4.0, dtype=np.float32)
    grp_lg_c[:, g_4sim] = 3.0
    grp_lg_c[16:28, g_4sim] = 1.5
    grp_lg_c[16:28, g_3sim] = 2.8  # +1.3 * 12 = +15.6 in grouping
    wts_lg_c = np.full((44, len(WRITTEN_TS_NAMES)), -10.0, dtype=np.float32)
    wts_lg_c[:, w_4_4] = 3.5
    wts_lg_c[16:28, w_4_4] = 0.0
    wts_lg_c[16:28, w_3_4] = 1.0  # +1.0/beat * 12 = +12.0 written advantage (43.5 total: > 36, < 76)
    dbs_c = {0, 4, 8, 12, 16, 19, 22, 25, 28, 32, 36, 40}
    gchg_c = np.full((44,), 0.01, dtype=np.float32)
    wchg_c = np.full((44,), 0.01, dtype=np.float32)
    gchg_c[16] = gchg_c[28] = 0.99
    wchg_c[16] = wchg_c[28] = 0.99
    bm_c = _make_bm_preds_arr(
        np.full((44,), g_4sim, dtype=np.int32),
        np.full((44,), w_4_4, dtype=np.int32),
        dbs_c,
        grp_logits_override=grp_lg_c,
        wts_logits_override=wts_lg_c,
        gchg_probs=gchg_c,
        wchg_probs=wchg_c,
    )
    dcfg_c = BeatMetreDecodeConfig(
        use_joint_decoder=True,
        g_cost_base=120.0,
        g_cost_min=18.0,
        w_cost_base=65.0,
        w_cost_min=20.0,
        alpha_g=25.0,
        alpha_w=16.0,
    )
    out_c = refine_grid_with_beat_metre(grid_c, bm_c, decode_cfg=dcfg_c)
    assert out_c.segment_at_beat(0).written_ts_id == w_4_4
    assert out_c.segment_at_beat(18).written_ts_id == w_3_4
    assert out_c.segment_at_beat(32).written_ts_id == w_4_4

    # Case D: Constant hard negative & calibration invariance + UserOverrideLock enforcement in joint mode
    locks = [
        UserOverrideLock(kind="downbeat", time_sec=2.0),
        UserOverrideLock(kind="written_ts", time_sec=4.0, end_time_sec=8.0, value=w_4_4),
        UserOverrideLock(kind="beat", time_sec=10.0),
    ]
    bm_c["transition_calibration"] = {"grp_chg": (-0.5, -5.0), "wts_chg": (-0.5, -5.0)}
    out_locked = refine_grid_with_beat_metre(grid_c, bm_c, locks=locks)
    assert _respects_user_locks(out_locked, locks)
    assert out_locked.segment_at_beat(10).written_ts_id == w_4_4  # suppressed by lock + negative calib -> stays 4/4!

    # Case E: Explicit `BeatMetreDecodeConfig(use_joint_decoder=False)` forces legacy decoder even on v6 preds
    out_a_forced_legacy = refine_grid_with_beat_metre(
        grid_a,
        bm_a_v6,
        decode_cfg=BeatMetreDecodeConfig(use_joint_decoder=False),
    )
    assert out_a_forced_legacy.segment_at_beat(24).written_ts_id == w_4_4
    assert "bm_joint_decoder" not in out_a_forced_legacy.debug


def test_joint_decoder_pickup_fairness_top_m_ranking_and_written_to_f1():
    """Verify pickup beat length fairness, top-M ranking before truncation, and destination-checked written_to_f1."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    g_2sim = PULSE_GROUPING_TO_ID["2-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]
    w_2_4 = WRITTEN_TS_TO_ID["2/4"]
    w_2_2 = WRITTEN_TS_TO_ID["2/2"]

    # 1. Pickup length omission must NOT give `dbs=[2,6,...]` a spurious nonpositive log-prob advantage
    # Construct diffuse written_ts logits (`max=-2.0` everywhere -> skipping 2 pickup beats would falsely save +4.0!)
    # while downbeat evidence cleanly prefers beat 0 (`db[0,4,...]=0.55` vs `db[2,6,...]=0.50`, margin ~+1.0).
    beats_p = [0.5 * i for i in range(16)]
    grid_p = _make_grid(beats_p, [2, 6, 10, 14], g_4sim, w_4_4)
    db_p = np.full((16,), 0.05, dtype=np.float32)
    for bi in (0, 4, 8, 12):
        db_p[bi] = 0.65
    for bi in (2, 6, 10, 14):
        db_p[bi] = 0.58  # slightly weaker downbeat evidence than phase 0
    grp_lg_p = np.full((16, 10), -5.0, dtype=np.float32)
    grp_lg_p[:, g_4sim] = 4.0
    wts_lg_p = np.full((16, len(WRITTEN_TS_NAMES)), -4.0, dtype=np.float32)
    wts_lg_p[:, w_4_4] = 0.0  # diffuse log_softmax ~= -0.95/beat (would gain +1.9 if 2 pickup beats skipped!)
    gchg_p = np.full((16,), 0.01, dtype=np.float32)
    wchg_p = np.full((16,), 0.01, dtype=np.float32)
    bm_p = {
        "downbeat_probs": db_p,
        "downbeat_logits": np.log(db_p / (1.0 - db_p)).astype(np.float32),
        "grouping_logits": grp_lg_p,
        "grouping_probs": np.exp(grp_lg_p - np.max(grp_lg_p, axis=-1, keepdims=True)),
        "written_ts_logits": wts_lg_p,
        "octave_probs": np.tile([0.05, 0.90, 0.05], (16, 1)).astype(np.float32),
        "octave_logits": np.log(np.tile([0.05, 0.90, 0.05], (16, 1))).astype(np.float32),
        "grouping_change_probs": gchg_p,
        "written_change_probs": wchg_p,
    }
    bm_p["grouping_probs"] /= np.sum(bm_p["grouping_probs"], axis=-1, keepdims=True)
    out_p = refine_grid_with_beat_metre(grid_p, bm_p, decode_cfg=BeatMetreDecodeConfig(use_joint_decoder=True))
    assert out_p.downbeat_indices == [0, 4, 8, 12]

    # 2. Ranking before truncation: even with `top_m_paths=1`, when incoming/dp/const differ and `c2` wins
    # on combined `(grouping + written_ts)`, `c2` is ranked #1 and survives `[:1]` truncation!
    beats_r = [0.5 * i for i in range(16)]
    grid_r = _make_grid(beats_r, [0, 4, 8, 12], g_4sim, w_4_4)
    grp_lg_r = np.full((16, 10), -5.0, dtype=np.float32)
    grp_lg_r[:, g_4sim] = 3.2
    grp_lg_r[:, g_2sim] = 3.0  # dp picks 4-sim (+0.2/beat * 16 = +3.2)
    wts_lg_r = np.full((16, len(WRITTEN_TS_NAMES)), -6.0, dtype=np.float32)
    wts_lg_r[:, w_2_2] = 4.0  # compatible ONLY with 2-sim (+8.0/beat >> +0.2)!
    wts_lg_r[:, w_4_4] = -4.0
    db_r = np.full((16,), 0.10, dtype=np.float32)
    for bi in range(0, 16, 2):
        db_r[bi] = 0.85
    bm_r = _make_bm_preds_arr(
        np.full((16,), g_4sim, dtype=np.int32),
        np.full((16,), w_2_2, dtype=np.int32),
        set(range(0, 16, 2)),
        grp_logits_override=grp_lg_r,
        wts_logits_override=wts_lg_r,
        gchg_probs=np.full((16,), 0.01, dtype=np.float32),
        wchg_probs=np.full((16,), 0.01, dtype=np.float32),
    )
    bm_r["downbeat_probs"] = db_r
    bm_r["downbeat_logits"] = np.log(db_r / (1.0 - db_r)).astype(np.float32)
    out_r = refine_grid_with_beat_metre(
        grid_r,
        bm_r,
        decode_cfg=BeatMetreDecodeConfig(use_joint_decoder=True, top_m_paths=1),
    )
    assert out_r.segment_at_beat(0).pulse_grouping_id == g_2sim
    assert out_r.segment_at_beat(0).written_ts_id == w_2_2

    # 3. Destination-aware written_to_f1 rejects wrong destination (`4/4 -> 2/4` at ref `4/4 -> 3/4` time)
    ref_ts = [(0.0, TimeSignature(4, 4), 4), (8.0, TimeSignature(3, 4), 3)]
    beats_f1 = [0.5 * i for i in range(28)]
    est_db_f1 = [0.0, 2.0, 4.0, 6.0, 8.0, 9.5, 11.0, 12.5]
    wrong_dst_grid = BeatGridV2(
        beats_sec=beats_f1,
        downbeat_indices=[0, 4, 8, 12, 16, 18, 20, 22],
        metre_segments=[
            MetreSegment(start_bar=0, end_bar=4, pulse_grouping_id=g_4sim, written_ts_id=w_4_4, quarters_per_beat=1.0),
            MetreSegment(start_bar=4, end_bar=8, pulse_grouping_id=g_2sim, written_ts_id=w_2_4, quarters_per_beat=1.0),
        ],
    )
    right_dst_grid = BeatGridV2(
        beats_sec=beats_f1,
        downbeat_indices=[0, 4, 8, 12, 16, 19, 22, 25],
        metre_segments=[
            MetreSegment(start_bar=0, end_bar=4, pulse_grouping_id=g_4sim, written_ts_id=w_4_4, quarters_per_beat=1.0),
            MetreSegment(start_bar=4, end_bar=8, pulse_grouping_id=g_4sim, written_ts_id=w_3_4, quarters_per_beat=1.0),
        ],
    )
    assert _compute_written_to_counts(ref_ts, wrong_dst_grid, est_db_f1, 0.5) == (0, 1, 1)
    assert _compute_written_to_counts(ref_ts, right_dst_grid, est_db_f1, 0.5) == (1, 1, 1)

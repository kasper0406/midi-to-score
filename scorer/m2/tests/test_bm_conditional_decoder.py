"""Unit and integration tests for the single conservative conditional BeatMetre decoder & cache wiring."""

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
    BeatMetreConfig,
    BeatMetreTransformerNNX,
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
    FRAME_RATE_HZ,
    M1_STRIDE,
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

    return {
        "downbeat_probs": db_p,
        "downbeat_logits": db_lg,
        "grouping_logits": grp_lg,
        "grouping_probs": grp_p,
        "written_ts_logits": wts_lg,
        "octave_probs": oct_p,
        "octave_logits": oct_lg,
    }


def _make_m1_ts_change(beats_sec: list[float], peak_beats: dict[int, float] | None = None, baseline: float = 0.02) -> dict[str, np.ndarray]:
    dur = (beats_sec[-1] + 1.0) if beats_sec else 4.0
    tok_hop = float(M1_STRIDE) / float(FRAME_RATE_HZ)
    n_tok = max(8, int(round(dur / tok_hop)) + 4)
    arr = np.full((n_tok,), baseline, dtype=np.float32)
    if peak_beats:
        for bi, val in peak_beats.items():
            c = max(0, min(n_tok - 1, int(round(beats_sec[bi] / tok_hop))))
            arr[c] = float(val)
    return {"ts_change_probs": arr}


def test_bm_checkpoint_and_forward_parity(tmp_path):
    """4-head BeatMetre checkpoint save/load (ignoring legacy config keys) preserves exact forward parity."""
    cfg_v5 = BeatMetreConfig(
        max_beats=32,
        feature_dim=BM_FEATURE_DIM,
        d_model=32,
        num_heads=4,
        num_layers=2,
    )
    m_v5 = BeatMetreTransformerNNX(cfg_v5, rngs=nnx.Rngs(7))
    ckpt_path = tmp_path / "bm_4head.pkl"
    save_beat_metre_checkpoint(ckpt_path, m_v5, cfg_v5, {"step": 100})

    # Verify unknown legacy config keys AND retired 6-head transition param trees load cleanly with 4-head parity
    for retired_pair in (
        {"transition_mlp_in": {"kernel": np.zeros((1, 1), dtype=np.float32)}, "transition_mlp_out": {"kernel": np.zeros((1, 1), dtype=np.float32)}},
        {"grouping_change_head": {"bias": np.zeros((1,), dtype=np.float32)}, "written_change_head": {"bias": np.zeros((1,), dtype=np.float32)}},
    ):
        payload = pickle.loads(ckpt_path.read_bytes())
        payload["config"]["use_transition_heads"] = True
        payload["config"]["grp_chg_prior_logit"] = -6.0
        payload["params"].update(retired_pair)
        retired_ckpt = tmp_path / "retired_6head.pkl"
        retired_ckpt.write_bytes(pickle.dumps(payload))
        loaded_v5, extra = load_beat_metre_checkpoint(retired_ckpt)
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

    # Unknown / corrupt parameter keys still fail closed
    bad_payload = pickle.loads(ckpt_path.read_bytes())
    bad_payload["params"]["bogus_head"] = {"kernel": np.zeros((1, 1), dtype=np.float32)}
    bad_ckpt = tmp_path / "bogus.pkl"
    bad_ckpt.write_bytes(pickle.dumps(bad_payload))
    with pytest.raises(ValueError, match="bogus_head"):
        load_beat_metre_checkpoint(bad_ckpt)

    ex = _empty_bm_example(max_beats=32, feature_dim=BM_FEATURE_DIM)
    ex["valid_mask"][:8] = 1.0
    ex["metre_mask"][:8] = 1.0
    ex["octave_mask"][:8] = 1.0
    batch = {k: jnp.asarray(v[None, ...]) for k, v in ex.items()}
    loss_v5, aux_v5 = compute_beat_metre_loss(loaded_v5, batch, deterministic=True)
    assert np.isfinite(float(loss_v5))
    assert set(aux_v5.keys()) == {"total", "downbeat", "grouping", "written_ts", "octave", "jitter_consistency"}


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


def test_train_beat_metre_e2e_written_to_metrics_recorded(tmp_path, monkeypatch):
    """End-to-end 2-step CPU smoke of 4-head `train_beat_metre` records dev E2E written-to metrics."""
    # Minimal ASAP+manifest mock directory cleanly isolated inside tmp_path
    asap_dir = tmp_path / "asap"
    maestro_dir = tmp_path / "maestro"
    v050_dir = tmp_path / "v050_cache"
    out_dir = tmp_path / "bm_run"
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
        seed=5,
        allow_no_split_policy=True,
    )
    assert best_ckpt.is_file()
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    val_m = json.loads((out_dir / "val_metrics.json").read_text(encoding="utf-8"))
    for rec in (hist[-1], val_m):
        assert "dev_e2e_written_to_f1" in rec and "dev_e2e_work_db_f1" in rec
        assert "dev_grp_chg_f1" not in rec and "dev_wts_chg_f1" not in rec


def test_conditional_decoder_written_only_rescue_and_locks():
    """Conservative conditional decoder enforces min_dwell, bounds M1 peak discounts, prevents double-charge, & honors locks."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_4_2 = WRITTEN_TS_TO_ID["4/2"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]

    # Case S: Constant-metre noise with no sustained switch signal stays strictly constant
    beats_s = [0.5 * i for i in range(48)]
    dbs_s = list(range(0, 48, 4))
    grid_s = _make_grid(beats_s, dbs_s, g_4sim, w_4_4)
    wts_noise = np.full((48, len(WRITTEN_TS_NAMES)), -4.0, dtype=np.float32)
    wts_noise[:, w_4_4] = 1.5
    wts_noise[12:16, w_4_2] = 2.0  # brief 1-bar fluctuation
    bm_noise = _make_bm_preds_arr(
        np.full((48,), g_4sim, dtype=np.int32),
        np.full((48,), w_4_4, dtype=np.int32),
        set(dbs_s),
        wts_logits_override=wts_noise,
    )
    out_noise = refine_grid_with_beat_metre(grid_s, bm_noise)
    assert len(out_noise.metre_segments) == 1
    assert out_noise.segment_at_beat(12).written_ts_id == w_4_4

    # Case A1: Short 2-bar `4/4 -> 4/2` inside `4-sim` (< written_ts_min_dwell_bars=6) stays 4/4 without strong M1 peak
    wts_short = np.full((48,), w_4_4, dtype=np.int32)
    wts_short[24:32] = w_4_2
    bm_short = _make_bm_preds_arr(np.full((48,), g_4sim, dtype=np.int32), wts_short, set(dbs_s))
    out_short = refine_grid_with_beat_metre(grid_s, bm_short)
    assert out_short.segment_at_beat(24).written_ts_id == w_4_4

    # Case A2: 6-bar written-only switch `4/4 -> 4/2` (bars 6..11, dwell >= 6).
    # Bar-mean regret of keeping 4/4 over bars 6..11 is 6 bars * 10.0 = 60.0.
    # Without M1 peak (ts_chg=0.02 -> b_m1=-0.916): eff_w = 65 - 5*(-0.916) = 69.58 > 60.0 -> stays 4/4.
    # With M1 peak ts_chg=0.95 (b_m1=2.944): eff_w = 65 - 5*(2.944) = 50.28 < 60.0 -> switches to 4/2.
    wts_lg_a = np.full((48, len(WRITTEN_TS_NAMES)), -12.0, dtype=np.float32)
    wts_lg_a[:, w_4_4] = 4.0
    wts_lg_a[:24, w_4_2] = -6.0
    wts_lg_a[24:, w_4_4] = -6.0
    wts_lg_a[24:, w_4_2] = 4.0
    bm_a = _make_bm_preds_arr(
        np.full((48,), g_4sim, dtype=np.int32), np.zeros((48,), dtype=np.int32), set(dbs_s), wts_logits_override=wts_lg_a
    )
    out_a_nopeak = refine_grid_with_beat_metre(grid_s, bm_a, m1_preds=_make_m1_ts_change(beats_s))
    out_a_peak = refine_grid_with_beat_metre(grid_s, bm_a, m1_preds=_make_m1_ts_change(beats_s, {24: 0.95}))
    assert out_a_nopeak.segment_at_beat(24).written_ts_id == w_4_4
    assert out_a_peak.segment_at_beat(0).written_ts_id == w_4_4
    assert out_a_peak.segment_at_beat(24).written_ts_id == w_4_2

    # Case B: Grouped switch `4/4 -> 3/4` at beat 24 (6 bars 4/4 -> 8 bars 3/4 = 48 beats total).
    # Without M1 peak: unclipped low-M1 penalty is 129.16 (> +127.7 switch gain -> stays 4/4).
    # With M1 peak at beat 24 (ts_chg=0.85): eff_switch_cost ~= 91.67, plus no full double charge on WTS -> switches cleanly to 3/4!
    beats_b = [0.5 * i for i in range(48)]
    grid_b = _make_grid(beats_b, list(range(0, 48, 4)), g_4sim, w_4_4)
    grp_lg_b = np.full((48, 10), -5.0, dtype=np.float32)
    grp_lg_b[:, g_4sim] = 3.2
    grp_lg_b[24:, g_4sim] = 0.0
    grp_lg_b[24:, g_3sim] = 3.8  # +3.8 * 24 = +91.2 + ~36.5 DB margin = +127.7 (< 129.16, > 91.67 + cross pen)
    wts_b = np.full((48,), w_4_4, dtype=np.int32)
    wts_b[24:] = w_3_4
    dbs_b = {0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39, 42, 45}
    bm_b = _make_bm_preds_arr(np.full((48,), g_4sim, dtype=np.int32), wts_b, dbs_b, grp_logits_override=grp_lg_b)
    m1_b_peak = _make_m1_ts_change(beats_b, {24: 0.85})
    out_b_nopeak = refine_grid_with_beat_metre(grid_b, bm_b)
    out_b_peak = refine_grid_with_beat_metre(grid_b, bm_b, m1_preds=m1_b_peak)
    assert out_b_nopeak.segment_at_beat(24).written_ts_id == w_4_4
    assert out_b_peak.segment_at_beat(0).written_ts_id == w_4_4
    assert out_b_peak.segment_at_beat(24).pulse_grouping_id == g_3sim
    assert out_b_peak.segment_at_beat(24).written_ts_id == w_3_4

    # UserOverrideLock enforcement overrides M1 peak
    locks = [
        UserOverrideLock(kind="downbeat", time_sec=2.0),
        UserOverrideLock(kind="written_ts", time_sec=12.0, end_time_sec=23.5, value=w_4_4),
        UserOverrideLock(kind="beat", time_sec=10.0),
    ]
    out_locked = refine_grid_with_beat_metre(grid_b, bm_b, m1_preds=m1_b_peak, locks=locks)
    assert _respects_user_locks(out_locked, locks)
    assert out_locked.segment_at_beat(24).written_ts_id == w_4_4


def test_conditional_decoder_pickup_fairness_and_written_to_f1():
    """Verify pickup fairness, per-grouping constant candidates, conditional r_t(w|g) isolation, & written_to_f1."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    g_2sim = PULSE_GROUPING_TO_ID["2-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_4_2 = WRITTEN_TS_TO_ID["4/2"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]
    w_2_4 = WRITTEN_TS_TO_ID["2/4"]
    w_2_2 = WRITTEN_TS_TO_ID["2/2"]

    # 1. Pickup length omission must NOT give `dbs=[2,6,...]` a spurious nonpositive log-prob advantage.
    beats_p = [0.5 * i for i in range(16)]
    grid_p = _make_grid(beats_p, [2, 6, 10, 14], g_4sim, w_4_4)
    db_p = np.full((16,), 0.05, dtype=np.float32)
    for bi in (0, 4, 8, 12):
        db_p[bi] = 0.65
    for bi in (2, 6, 10, 14):
        db_p[bi] = 0.58
    grp_lg_p = np.full((16, 10), -5.0, dtype=np.float32)
    grp_lg_p[:, g_4sim] = 4.0
    wts_lg_p = np.full((16, len(WRITTEN_TS_NAMES)), -4.0, dtype=np.float32)
    wts_lg_p[:, w_4_4] = 0.0
    bm_p = {
        "downbeat_probs": db_p,
        "downbeat_logits": np.log(db_p / (1.0 - db_p)).astype(np.float32),
        "grouping_logits": grp_lg_p,
        "grouping_probs": np.exp(grp_lg_p - np.max(grp_lg_p, axis=-1, keepdims=True)),
        "written_ts_logits": wts_lg_p,
        "octave_probs": np.tile([0.05, 0.90, 0.05], (16, 1)).astype(np.float32),
        "octave_logits": np.log(np.tile([0.05, 0.90, 0.05], (16, 1))).astype(np.float32),
    }
    bm_p["grouping_probs"] /= np.sum(bm_p["grouping_probs"], axis=-1, keepdims=True)
    out_p = refine_grid_with_beat_metre(grid_p, bm_p)
    assert out_p.downbeat_indices == [0, 4, 8, 12]

    # 2. Conditional relative regret r_t(w|g): unnormalized preference for 2/2 MUST NOT override strong 4-sim grouping!
    # Inside C(4-sim), 4/4 is best -> r_t(4/4 | 4-sim) = 0.0 everywhere regardless of raw q_wts[2/2].
    beats_iso = [0.5 * i for i in range(16)]
    grid_iso = _make_grid(beats_iso, [0, 4, 8, 12], g_4sim, w_4_4)
    grp_lg_iso = np.full((16, 10), -5.0, dtype=np.float32)
    grp_lg_iso[:, g_4sim] = 4.0
    grp_lg_iso[:, g_2sim] = 1.0
    wts_lg_iso = np.full((16, len(WRITTEN_TS_NAMES)), -6.0, dtype=np.float32)
    wts_lg_iso[:, w_2_2] = 6.0  # huge raw score on incompatible 2/2!
    wts_lg_iso[:, w_4_4] = -1.0  # still best inside C(4-sim)
    bm_iso = _make_bm_preds_arr(
        np.full((16,), g_4sim, dtype=np.int32),
        np.full((16,), w_4_4, dtype=np.int32),
        {0, 4, 8, 12},
        grp_logits_override=grp_lg_iso,
        wts_logits_override=wts_lg_iso,
    )
    out_iso = refine_grid_with_beat_metre(grid_iso, bm_iso)
    assert out_iso.segment_at_beat(0).pulse_grouping_id == g_4sim
    assert out_iso.segment_at_beat(0).written_ts_id == w_4_4

    # 3. Per-grouping constant-metre candidate rescues internally consistent 2-sim (`2/2`) over conflicted 4-sim:
    # With downbeats neutral between 4-sim and 2-sim (p=0.50 at beats 2,6,10,14), 4-sim wins at wts_rel_weight=0.0 (+1.6),
    # whereas enabling conditional regret (wts_rel_weight=0.5) rescues 2-sim (`2/2`) because 4-sim conflicts (-8.0 net).
    beats_r = [0.5 * i for i in range(16)]
    grid_r = _make_grid(beats_r, [0, 4, 8, 12], g_4sim, w_4_4)
    grp_lg_r = np.full((16, 10), -5.0, dtype=np.float32)
    grp_lg_r[:, g_4sim] = 3.1
    grp_lg_r[:, g_2sim] = 3.0  # 4-sim grouping margin is only +0.1 * 16 = +1.6
    wts_lg_r = np.full((16, len(WRITTEN_TS_NAMES)), -8.0, dtype=np.float32)
    wts_lg_r[:, w_2_2] = 4.0  # consistent across all 8 bars of 2-sim -> regret = 0.0
    wts_lg_r[:8, w_4_4] = 0.0
    wts_lg_r[8:, w_4_2] = 0.0  # 4-sim internally conflicts between 4/4 and 4/2 -> regret = -8.0 * 2 = -16.0 -> -8.0 w/ 0.5 weight
    wts_lg_r[:8, w_4_2] = -8.0
    wts_lg_r[8:, w_4_4] = -8.0
    db_r = np.full((16,), 0.10, dtype=np.float32)
    for bi in (0, 4, 8, 12):
        db_r[bi] = 0.85
    for bi in (2, 6, 10, 14):
        db_r[bi] = 0.50  # log(0.50) == log(1-0.50): zero downbeat advantage for 2-sim over 4-sim
    bm_r = _make_bm_preds_arr(
        np.full((16,), g_4sim, dtype=np.int32),
        np.full((16,), w_2_2, dtype=np.int32),
        set(range(0, 16, 2)),
        grp_logits_override=grp_lg_r,
        wts_logits_override=wts_lg_r,
    )
    bm_r["downbeat_probs"] = db_r
    bm_r["downbeat_logits"] = np.log(db_r / (1.0 - db_r)).astype(np.float32)
    out_r_no_wts = refine_grid_with_beat_metre(grid_r, bm_r, wts_rel_weight=0.0)
    assert out_r_no_wts.segment_at_beat(0).pulse_grouping_id == g_4sim
    out_r = refine_grid_with_beat_metre(grid_r, bm_r)
    assert out_r.segment_at_beat(0).pulse_grouping_id == g_2sim
    assert out_r.segment_at_beat(0).written_ts_id == w_2_2

    # 4. Destination-aware written_to_f1 rejects wrong destination (`4/4 -> 2/4` at ref `4/4 -> 3/4` time)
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

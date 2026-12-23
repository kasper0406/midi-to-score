"""Comprehensive tests for BeatMetre v7 (`BM_FEATURE_DIM_V7=128`, residual L/R branch, frozen-trunk/EMA, losses, StableHLO export, campaign metrics)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from scorer import _native
from scorer.m2 import eval_m2
from scorer.m2.beat_metre_nnx import (
    BM_MAX_NEG_BNDS,
    BM_MAX_POS_BNDS,
    BM_MAX_SEGS,
    OCTAVE_ONE,
    BeatMetreConfig,
    BeatMetreTransformerNNX,
    _build_augmented_bm_example,
    _empty_bm_example,
    _extract_segment_and_boundary_metadata,
    _regularize_m1_preds_for_training,
    build_beat_metre_stage_optimizer,
    compute_beat_metre_loss,
    extract_beat_sync_features,
    load_beat_metre_checkpoint,
    load_or_init_beat_metre_v7,
    save_beat_metre_checkpoint,
    train_beat_metre,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.diagnostics import (
    evaluate_campaign_grid_item,
    extract_campaign_est_transitions,
    extract_campaign_ref_transitions,
    match_campaign_transitions_beat_coords,
    summarize_campaign_rows,
    time_to_beat_coord,
)
from scorer.m2.export_nnx import (
    audit_stablehlo_mlir,
    export_nnx_to_stablehlo,
    validate_runtime_config,
)
from scorer.m2.vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_V4,
    BM_FEATURE_DIM_V7,
    BM_MAX_BEATS,
    FRAME_RATE_HZ,
    M1_STRIDE,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
)
from scorer.types import NoteEvent, TimeSignature


def _make_synthetic_piece(n_beats: int = 32, *, multi_ts: bool = True):
    beats = [0.5 * i for i in range(n_beats)]
    notes = []
    for i, b in enumerate(beats):
        n_sub = 1 if (not multi_ts or i < n_beats // 2) else 3
        pc = 60 if (not multi_ts or i < n_beats // 2) else 61
        for s in range(n_sub):
            on = b + s * (0.5 / n_sub)
            notes.append(NoteEvent(on, on + 0.12, pc + (s % 2), 80, f"n_{i}_{s}"))
    if multi_ts:
        mid_b = (n_beats // 2) // 4 * 4
        dbs = list(range(0, mid_b, 4)) + list(range(mid_b, n_beats, 3))
        downbeats_sec = [beats[d] for d in dbs]
        time_signatures = [
            (0.0, TimeSignature(4, 4), 4),
            (beats[mid_b], TimeSignature(3, 4), 3),
        ]
    else:
        dbs = list(range(0, n_beats, 4))
        downbeats_sec = [beats[d] for d in dbs]
        time_signatures = [(0.0, TimeSignature(4, 4), 4)]
    return notes, [], beats, downbeats_sec, time_signatures


def test_python_rust_bm_v7_128_features_and_config_schema():
    notes, peds, beats, _dbs, _ts = _make_synthetic_piece(24, multi_ts=True)
    n_tok = int(round((beats[-1] + 1.0) * FRAME_RATE_HZ / M1_STRIDE))
    n_f = n_tok * M1_STRIDE
    rng = np.random.default_rng(123)
    m1 = {
        "event_probs": np.full((n_f, 3), 0.2, dtype=np.float32),
        "grouping_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_WRITTEN_TS)).astype(np.float32),
        "ts_change_probs": rng.uniform(0.0, 0.3, size=(n_tok,)).astype(np.float16),
        "timeline_origin_sec": np.asarray(0.0, dtype=np.float64),
    }
    f_v4 = extract_beat_sync_features(notes, peds, beats, m1_preds=m1, feature_dim=BM_FEATURE_DIM_V4, start_beat_index=3)
    f_v7 = extract_beat_sync_features(notes, peds, beats, m1_preds=m1, feature_dim=BM_FEATURE_DIM_V7, start_beat_index=3)
    assert f_v4.shape == (24, 96)
    assert f_v7.shape == (24, 128)
    np.testing.assert_array_equal(f_v7[:, :96], f_v4)
    assert np.all(f_v7[:, 116] == 1.0)
    assert float(f_v7[0, 127]) == pytest.approx(3.0 / 32.0, abs=1e-6)
    assert float(f_v7[-1, 127]) == pytest.approx(min(1.0, (23 + 3) / 32.0), abs=1e-6)

    # Validate RuntimeConfig v2 accepts BM_FEATURE_DIM_V7 = 128
    cfg = json.loads(_native.default_runtime_config_json())
    cfg["feature_schema"]["beat_metre_feature_dim"] = BM_FEATURE_DIM_V7
    cfg["models"]["beat_metre_transformer"]["input_shapes"]["x"] = [1, BM_MAX_BEATS, BM_FEATURE_DIM_V7]
    validated = json.loads(_native.validate_runtime_config_json(json.dumps(cfg)))
    assert validated["feature_schema"]["beat_metre_feature_dim"] == BM_FEATURE_DIM_V7

    # eval_m2 schema + runtime config builder support 128-dim v7 cleanly
    bm_cfg = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V7, global_feature_dim=BM_FEATURE_DIM_V4, local_residual_dim=64)
    bm_model = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(0))
    assert eval_m2._is_standard_model_dims(beat_metre_model=bm_model, precomputed_emissions=False)
    rt_json = eval_m2._build_runtime_config_v2(
        beat_metre_model=bm_model,
        reconciler_cfg=eval_m2.ReconcilerConfig(),
        rerank_cfg=eval_m2.RerankConfig(),
    )
    rt = json.loads(rt_json)
    assert rt["feature_schema"]["beat_metre_feature_dim"] == BM_FEATURE_DIM_V7
    assert rt["models"]["beat_metre_transformer"]["input_shapes"]["x"] == [1, BM_MAX_BEATS, BM_FEATURE_DIM_V7]


def test_v7_architecture_masking_garbage_invariance_and_step0_parity(tmp_path: Path):
    # 1. Create and save a legacy 96-dim v5 checkpoint
    v5_cfg = BeatMetreConfig(
        max_beats=BM_MAX_BEATS,
        feature_dim=BM_FEATURE_DIM_V4,
        d_model=128,
        num_heads=4,
        num_layers=4,
        ffn_mult=3,
        dropout_rate=0.15,
        compute_dtype="float32",
    )
    v5_model = BeatMetreTransformerNNX(v5_cfg, rngs=nnx.Rngs(11))
    v5_ckpt = tmp_path / "bm_v5.pkl"
    save_beat_metre_checkpoint(v5_ckpt, v5_model, v5_cfg, {"tag": "v5"})
    loaded_v5, _ = load_beat_metre_checkpoint(v5_ckpt)

    # 2. Warm-start v7 (128-dim, global=96, local_res=64) from v5
    v7_cfg = BeatMetreConfig(
        max_beats=BM_MAX_BEATS,
        feature_dim=BM_FEATURE_DIM_V7,
        d_model=128,
        num_heads=4,
        num_layers=4,
        ffn_mult=3,
        dropout_rate=0.15,
        compute_dtype="float32",
        global_feature_dim=BM_FEATURE_DIM_V4,
        local_residual_dim=64,
    )
    v7_model, extra = load_or_init_beat_metre_v7(v5_ckpt, v7_cfg, rngs=nnx.Rngs(29))
    assert extra["tag"] == "v5"

    # Check checkpoint roundtrip preserves global_feature_dim & local_residual_dim
    v7_ckpt = tmp_path / "bm_v7.pkl"
    save_beat_metre_checkpoint(v7_ckpt, v7_model, v7_cfg, {"stage": "v7a"})
    reloaded_v7, _ = load_beat_metre_checkpoint(v7_ckpt)
    assert reloaded_v7.config.feature_dim == BM_FEATURE_DIM_V7
    assert reloaded_v7.config.global_feature_dim == BM_FEATURE_DIM_V4
    assert reloaded_v7.config.local_residual_dim == 64

    # 3. Exact Step-0 logit parity (< 1e-6) between v5 (96-dim) and warm-started v7 (128-dim)
    rng = np.random.default_rng(7)
    x_128 = rng.normal(0.0, 1.0, size=(2, BM_MAX_BEATS, BM_FEATURE_DIM_V7)).astype(np.float32)
    mask = np.zeros((2, BM_MAX_BEATS), dtype=np.float32)
    mask[0, :37] = 1.0
    mask[1, :15] = 1.0

    with jax.default_matmul_precision("highest"):
        out_v5 = loaded_v5(jnp.asarray(x_128[:, :, :96]), jnp.asarray(mask), deterministic=True)
        out_v7 = reloaded_v7(jnp.asarray(x_128), jnp.asarray(mask), deterministic=True)

    for k in ("downbeat_logits", "grouping_logits", "written_ts_logits", "octave_logits"):
        diff = float(np.max(np.abs(np.asarray(out_v5[k]) - np.asarray(out_v7[k]))))
        assert diff < 1e-6, f"Step-0 parity diff {diff} on {k}"

    # 4. Mask garbage invariance & all-pad finite check & edge sequence lengths
    x_garbage = x_128.copy()
    x_garbage[0, 37:, :] = 99.0
    x_garbage[1, 15:, :] = -77.0
    with jax.default_matmul_precision("highest"):
        out_g = reloaded_v7(jnp.asarray(x_garbage), jnp.asarray(mask), deterministic=True)
    for k in ("downbeat_logits", "grouping_logits", "written_ts_logits", "octave_logits"):
        np.testing.assert_allclose(np.asarray(out_g[k])[0, :37], np.asarray(out_v7[k])[0, :37], atol=1e-6)
        np.testing.assert_allclose(np.asarray(out_g[k])[1, :15], np.asarray(out_v7[k])[1, :15], atol=1e-6)

    # All-pad input -> strictly finite, zero NaNs
    mask_empty = np.zeros((1, BM_MAX_BEATS), dtype=np.float32)
    out_empty = reloaded_v7(jnp.asarray(x_garbage[:1]), jnp.asarray(mask_empty), deterministic=True)
    for k, arr in out_empty.items():
        assert np.all(np.isfinite(np.asarray(arr))), f"Non-finite in empty pass on {k}"

    # Short/edge valid lengths (1, 2, 7, 8, 15, 16, 1024)
    for n_v in (1, 2, 7, 8, 15, 16, 1024):
        m_edge = np.zeros((1, BM_MAX_BEATS), dtype=np.float32)
        m_edge[0, :n_v] = 1.0
        o_edge = reloaded_v7(jnp.asarray(x_128[:1]), jnp.asarray(m_edge), deterministic=True)
        for k, arr in o_edge.items():
            assert np.all(np.isfinite(np.asarray(arr))), f"Non-finite at n_v={n_v} for {k}"


def test_v7a_frozen_trunk_and_v7b_unfreeze_optimizer_and_ema():
    small_v7 = BeatMetreConfig(
        max_beats=64,
        feature_dim=128,
        d_model=32,
        num_heads=2,
        num_layers=2,
        ffn_mult=2,
        dropout_rate=0.0,
        compute_dtype="float32",
        global_feature_dim=96,
        local_residual_dim=16,
    )
    model_a = BeatMetreTransformerNNX(small_v7, rngs=nnx.Rngs(3))
    gd, p0, rest = nnx.split(model_a, nnx.Param, ...)
    schedule = optax.constant_schedule(1e-3)
    tx_a, labels_a = build_beat_metre_stage_optimizer(
        p0, train_stage="v7a", schedule=schedule, num_layers=small_v7.num_layers
    )
    opt_state = tx_a.init(p0)
    ema_a = jax.tree.map(lambda x: x.copy(), p0)
    ema_decay = jnp.asarray(0.9, dtype=jnp.float32)

    rng = np.random.default_rng(19)
    ex = _empty_bm_example(max_beats=64, feature_dim=128)
    ex["x_beats"][:24] = rng.normal(0.0, 1.0, size=(24, 128)).astype(np.float32)
    ex["valid_mask"][:24] = 1.0
    ex["metre_mask"][:24] = 1.0
    ex["octave_mask"][:24] = 1.0
    ex["grouping"][:12] = 2
    ex["grouping"][12:24] = 3
    ex["written_ts"][:12] = 1
    ex["written_ts"][12:24] = 6
    ex["seg_ids"][:12] = 0
    ex["seg_ids"][12:24] = 1
    ex["seg_valid"][:2] = 1.0
    ex["seg_weights"][0] = 1.5
    ex["pos_bnds"][0] = [4, 12, 12, 20, 2, 3, 1, 6, 1]
    ex["neg_bnds"][0] = [0, 6, 6, 10, 1]
    ex["x_beats_jitter"] = ex["x_beats"] + rng.normal(0.0, 0.05, size=(64, 128)).astype(np.float32)
    batch = {k: jnp.asarray(v[None, ...]) for k, v in ex.items()}

    p_cur = p0
    local_grad_norms = []
    for step in range(3):
        def _loss_a(ps):
            m = nnx.merge(gd, ps, rest)
            return compute_beat_metre_loss(
                m,
                batch,
                deterministic=False,
                rngs=nnx.Rngs(step),
                jitter_consistency_weight=0.03,
                w_downbeat=0.0,
                w_grouping=0.70,
                w_written_ts=0.60,
                w_octave=0.0,
                w_seg=0.35,
                w_bnd=0.25,
                w_neg_bnd=0.15,
                global_deterministic=True,
                stop_global_grad=True,
                return_v7_metrics=True,
            )

        (_, _), grads = jax.value_and_grad(_loss_a, has_aux=True)(p_cur)
        local_g = [float(jnp.sum(jnp.abs(g))) for g, lbl in zip(jax.tree.leaves(grads), jax.tree.leaves(labels_a)) if lbl == "trainable"]
        local_grad_norms.append(sum(local_g))
        updates, opt_state = tx_a.update(grads, opt_state, p_cur)
        applied = optax.apply_updates(p_cur, updates)
        p_cur = jax.tree.map(lambda old, nxt, lbl: old if lbl == "frozen" else nxt, p_cur, applied, labels_a)
        ema_a = jax.tree.map(
            lambda e, p, lbl: e if lbl == "frozen" else (ema_decay * e + (1.0 - ema_decay) * p),
            ema_a,
            p_cur,
            labels_a,
        )

    assert local_grad_norms[1] > 0.0, "Expected non-zero local_* gradients in v7a by step 2"
    for init_v, end_v, ema_v, lbl in zip(
        jax.tree.leaves(p0), jax.tree.leaves(p_cur), jax.tree.leaves(ema_a), jax.tree.leaves(labels_a)
    ):
        if lbl == "frozen":
            np.testing.assert_array_equal(np.asarray(end_v), np.asarray(init_v))
            np.testing.assert_array_equal(np.asarray(ema_v), np.asarray(init_v))
        else:
            assert not np.array_equal(np.asarray(end_v), np.asarray(init_v))

    # v7b: blocks[0], in_*, downbeat_head, octave_head remain frozen while blocks[-1], heads, local_* train
    tx_b, labels_b = build_beat_metre_stage_optimizer(
        p0, train_stage="v7b", schedule=schedule, num_layers=small_v7.num_layers
    )
    opt_b = tx_b.init(p0)
    ref_out = jax.lax.stop_gradient(nnx.merge(gd, p0, rest)(batch["x_beats"], batch["valid_mask"], deterministic=True))
    p_b = p0
    for step in range(2):
        def _loss_b(ps):
            m = nnx.merge(gd, ps, rest)
            return compute_beat_metre_loss(
                m,
                batch,
                deterministic=False,
                rngs=nnx.Rngs(10 + step),
                w_downbeat=1.0,
                w_grouping=0.70,
                w_written_ts=0.60,
                w_octave=0.65,
                w_seg=0.35,
                w_bnd=0.25,
                w_neg_bnd=0.15,
                w_kl_anchor=0.05,
                ref_out=ref_out,
                return_v7_metrics=True,
            )

        (_, _), gb = jax.value_and_grad(_loss_b, has_aux=True)(p_b)
        upd_b, opt_b = tx_b.update(gb, opt_b, p_b)
        p_b = jax.tree.map(lambda old, nxt, lbl: old if lbl == "frozen" else nxt, p_b, optax.apply_updates(p_b, upd_b), labels_b)

    for init_v, end_v, lbl in zip(jax.tree.leaves(p0), jax.tree.leaves(p_b), jax.tree.leaves(labels_b)):
        if lbl == "frozen":
            np.testing.assert_array_equal(np.asarray(end_v), np.asarray(init_v))


def test_v7_losses_hygiene_written_only_switch_metadata_and_synthetic_m1_disabled():
    small_v7 = BeatMetreConfig(
        max_beats=32,
        feature_dim=128,
        d_model=32,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.25,
        compute_dtype="float32",
        global_feature_dim=96,
        local_residual_dim=16,
    )
    model = BeatMetreTransformerNNX(small_v7, rngs=nnx.Rngs(5))
    gd, params, rest = nnx.split(model, nnx.Param, ...)

    # 1. Batch with ZERO pos_bnds, ZERO neg_bnds, ZERO aligned metre beats -> strictly finite, zero NaNs
    ex0 = _empty_bm_example(max_beats=32, feature_dim=128)
    ex0["valid_mask"][:8] = 1.0
    ex0["octave_mask"][:8] = 1.0
    b0 = {k: jnp.asarray(v[None, ...]) for k, v in ex0.items()}
    loss0, aux0 = compute_beat_metre_loss(
        model, b0, deterministic=False, rngs=nnx.Rngs(1), w_seg=0.35, w_bnd=0.25, w_neg_bnd=0.15, return_v7_metrics=True
    )
    assert np.isfinite(float(loss0))
    for k, v in aux0.items():
        assert np.isfinite(float(v)), f"NaN/Inf in aux[{k}]"

    # 2. Deterministic jitter: identical clean & jittered gives 0.0 even when deterministic=False (dropout active!)
    ex_jit = dict(ex0)
    ex_jit["metre_mask"][:8] = 1.0
    ex_jit["x_beats"][:8] = 0.5
    ex_jit["x_beats_jitter"] = ex_jit["x_beats"].copy()
    bj = {k: jnp.asarray(v[None, ...]) for k, v in ex_jit.items()}
    _, aux_j = compute_beat_metre_loss(
        model, bj, deterministic=False, rngs=nnx.Rngs(9), jitter_consistency_weight=0.03, return_v7_metrics=True
    )
    assert float(aux_j["jitter_consistency"]) == pytest.approx(0.0, abs=1e-6)

    # 3. Written-only switch (g_old == g_new, w_old != w_new) yields ZERO gradient from L_bnd onto local_grp_head
    ex_wonly = dict(ex0)
    ex_wonly["valid_mask"][:16] = 1.0
    ex_wonly["metre_mask"][:16] = 1.0
    ex_wonly["grouping"][:16] = 3
    ex_wonly["written_ts"][:8] = 0
    ex_wonly["written_ts"][8:16] = 4
    ex_wonly["pos_bnds"][0] = [0, 8, 8, 16, 3, 3, 0, 4, 1]
    bw = {k: jnp.asarray(v[None, ...]) for k, v in ex_wonly.items()}

    def _bnd_only_loss(ps):
        m = nnx.merge(gd, ps, rest)
        return compute_beat_metre_loss(
            m,
            bw,
            deterministic=True,
            w_downbeat=0.0,
            w_grouping=0.0,
            w_written_ts=0.0,
            w_octave=0.0,
            w_seg=0.0,
            w_bnd=0.25,
            w_neg_bnd=0.0,
            return_v7_metrics=True,
        )

    (_, aux_w), g_w = jax.value_and_grad(_bnd_only_loss, has_aux=True)(params)
    assert float(aux_w["bnd_hinge"]) > 0.0
    g_pure = nnx.to_pure_dict(g_w)
    np.testing.assert_array_equal(np.asarray(g_pure["local_grp_head"]["kernel"]), 0.0)
    np.testing.assert_array_equal(np.asarray(g_pure["local_grp_head"]["bias"]), 0.0)
    assert float(np.sum(np.abs(np.asarray(g_pure["local_wts_head"]["kernel"])))) > 0.0

    # 4. Metadata extraction & M1 synthetic disable for >=128-dim
    m_use = np.ones((24,), dtype=np.float32)
    m_use[10] = 0.0  # gap in alignment
    db_use = np.zeros((24,), dtype=np.float32)
    db_use[0::4] = 1.0
    grp_use = np.array([2] * 10 + [3] * 14, dtype=np.int32)
    wts_use = np.array([1] * 10 + [6] * 14, dtype=np.int32)
    meta = _extract_segment_and_boundary_metadata(
        24, 32, 0, m_use, db_use, grp_use, wts_use, [10], is_true_piece_start=True
    )
    assert meta["seg_valid"][0] == 1.0 and meta["seg_valid"][1] == 1.0
    assert meta["seg_weights"][0] == 1.5 and meta["seg_weights"][1] == 1.0
    assert meta["seg_ids"][10] == -1  # masked beat not assigned to segment!
    assert meta["pos_bnds"][0, 8] == 1
    assert list(meta["pos_bnds"][0, :4]) == [2, 10, 10, 18]  # clipped to 8 beats per side
    # Negative boundaries must stay >= 8 beats away from cut=10 (so e.g. d=20)
    for row in meta["neg_bnds"]:
        if row[4] == 1:
            d = row[1]
            assert abs(d - 10) >= 8

    # Synthetic label-derived M1 disabled when feature_dim=128
    notes, peds, beats, dbs, ts = _make_synthetic_piece(16, multi_ts=False)
    ex_syn = _build_augmented_bm_example(
        notes, peds, beats, dbs, ts, np.random.default_rng(7), m1_preds=None, max_beats=32, feature_dim=128, augment=True
    )
    assert np.all(ex_syn["x_beats"][:, 32:48] == 0.0)
    assert np.all(ex_syn["x_beats"][:, 96:121] == 0.0)

    # Regularize M1 without mutating cached dict
    orig_grp = np.ones((20, NUM_PULSE_GROUPINGS), dtype=np.float32)
    cached = {"grouping_logits": orig_grp, "written_ts_logits": orig_grp.copy(), "ts_change_probs": np.ones((20,), dtype=np.float32)}
    reg = _regularize_m1_preds_for_training(cached, np.random.default_rng(1), ts_change_dropout=1.0)
    assert reg["ts_change_probs"] is None
    assert cached["ts_change_probs"] is not None and float(orig_grp[0, 0]) == 1.0


def test_v7_stablehlo_export_and_op_audit():
    cfg = BeatMetreConfig(
        max_beats=BM_MAX_BEATS,
        feature_dim=BM_FEATURE_DIM_V7,
        d_model=128,
        num_heads=4,
        num_layers=4,
        ffn_mult=3,
        dropout_rate=0.15,
        compute_dtype="float32",
        global_feature_dim=BM_FEATURE_DIM_V4,
        local_residual_dim=64,
    )
    model = BeatMetreTransformerNNX(cfg, rngs=nnx.Rngs(42))
    exported, mlir_text = export_nnx_to_stablehlo(
        model,
        (1, BM_MAX_BEATS, BM_FEATURE_DIM_V7),
        (1, BM_MAX_BEATS),
        dtype=jnp.float32,
        platform="cpu",
    )
    audit = audit_stablehlo_mlir(mlir_text)
    assert audit["while_ops"] == 0
    assert audit["dynamic_gather_ops"] == 0
    assert audit["scatter_ops"] == 0
    assert audit["custom_call_ops"] == 0
    assert audit["mlir_bytes"] > 0

    rng = np.random.default_rng(17)
    x_np = rng.normal(0.0, 0.5, size=(1, BM_MAX_BEATS, BM_FEATURE_DIM_V7)).astype(np.float32)
    m_np = np.zeros((1, BM_MAX_BEATS), dtype=np.float32)
    m_np[0, :64] = 1.0
    exp_out = exported.call(jnp.asarray(x_np), jnp.asarray(m_np))
    dir_out = model(jnp.asarray(x_np), jnp.asarray(m_np), deterministic=True)
    for idx, key in enumerate(("downbeat_logits", "grouping_logits", "octave_logits", "written_ts_logits")):
        val_exp = np.asarray(exp_out[idx])
        assert np.all(np.isfinite(val_exp))
        np.testing.assert_allclose(val_exp, np.asarray(dir_out[key]), atol=1e-5)

    # Verify build_ios_runtime_config + validate_runtime_config accept 128-dim v7 cleanly
    from scorer.m2.export_nnx import build_ios_runtime_config
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX

    m1_tmp = SymbolicBeatTrackerNNX(Model1Config(d_model=32, num_heads=2, num_layers=1, ffn_mult=2), rngs=nnx.Rngs(0))
    m2_tmp = TwoPassNoteRefinerNNX(Model2Config(d_model=32, num_heads=2, ffn_mult=2), rngs=nnx.Rngs(0))
    rt_ok = validate_runtime_config(build_ios_runtime_config(m1_tmp, {}, m2_tmp, bm=model))
    assert rt_ok["feature_schema"]["beat_metre_feature_dim"] == BM_FEATURE_DIM_V7
    assert rt_ok["models"]["beat_metre_transformer"]["x_shape"] == [1, BM_MAX_BEATS, BM_FEATURE_DIM_V7]


def test_campaign_transition_metrics_parity():
    beats = [0.5 * i for i in range(48)]
    # Reference: 4/4 for bars 0..5 (beats 0..23), then 3/4 at beat 24 (t=12.0s)
    dbs_ref = [beats[i] for i in (0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39, 42, 45)]
    ts_list = [(0.0, TimeSignature(4, 4), 4), (beats[24], TimeSignature(3, 4), 3)]

    assert time_to_beat_coord(beats[24], beats) == pytest.approx(24.0, abs=1e-6)
    ref_trs = extract_campaign_ref_transitions(ts_list, beats)
    assert len(ref_trs) == 1
    assert ref_trs[0]["beat_coord"] == pytest.approx(24.0, abs=1e-6)
    assert ref_trs[0]["to_w"] == ts_to_written_id(TimeSignature(3, 4))

    g4 = ts_to_pulse_grouping_id(TimeSignature(4, 4), annotated_bpb=4)
    w4 = ts_to_written_id(TimeSignature(4, 4))
    g3 = ts_to_pulse_grouping_id(TimeSignature(3, 4), annotated_bpb=3)
    w3 = ts_to_written_id(TimeSignature(3, 4))

    # Predicted grid switches 1 beat late (beat 25 -> d = 1.0 <= 1.05 tolerance!)
    est_dbs = [0, 4, 8, 12, 16, 20, 25, 28, 31, 34, 37, 40, 43, 46]
    est_segs = [
        MetreSegment(0, 6, g4, w4, 1.0),
        MetreSegment(6, 14, g3, w3, 1.0),
    ]
    grid_multi = BeatGridV2(
        beats_sec=list(beats),
        downbeat_indices=est_dbs,
        metre_segments=est_segs,
    )
    row_multi = evaluate_campaign_grid_item(
        piece_id="MultiPiece",
        work_id="beethoven/sonata",
        beats_sec=beats,
        downbeats_sec=dbs_ref,
        time_signatures=ts_list,
        est_grid_perf=grid_multi,
    )
    assert row_multi["wt_tp"] == 1 and row_multi["wt_fp"] == 0 and row_multi["wt_fn"] == 0
    assert row_multi["pre_tot"] == 12 and row_multi["post_tot"] == 12

    # Constant-metre piece with 1 false switch
    grid_const_fp = BeatGridV2(
        beats_sec=list(beats),
        downbeat_indices=list(range(0, 48, 4)),
        metre_segments=[
            MetreSegment(0, 6, g4, w4, 1.0),
            MetreSegment(6, 12, g4, ts_to_written_id(TimeSignature(4, 2)), 2.0),
        ],
    )
    row_const = evaluate_campaign_grid_item(
        piece_id="ConstPiece",
        work_id="chopin/ballade",
        beats_sec=beats,
        downbeats_sec=[beats[i] for i in range(0, 48, 4)],
        time_signatures=[(0.0, TimeSignature(4, 4), 4)],
        est_grid_perf=grid_const_fp,
    )
    assert row_const["n_est_trans"] == 1
    summary = summarize_campaign_rows([row_multi, row_const])
    assert summary["const_false_trans"] == 1
    assert summary["const_false_pieces"] == 1
    assert summary["multi_ts"]["wt_f1"] == pytest.approx(1.0, abs=1e-6)


def test_train_beat_metre_v7a_e2e_step0_dual_dev_and_frozen_last_ckpt(tmp_path: Path, monkeypatch):
    asap_dir = tmp_path / "asap"
    maestro_dir = tmp_path / "maestro"
    v050_dir = tmp_path / "v050_cache"
    out_dir = tmp_path / "bm_v7a_run"
    asap_dir.mkdir()
    maestro_dir.mkdir()
    v050_dir.mkdir()

    notes, _peds, beats, dbs_sec, ts = _make_synthetic_piece(24, multi_ts=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "Tr1", "canonical_work_id": "composer/train_piece", "split": "train"},
                    {"piece_id": "Dv1", "canonical_work_id": "composer/dev_piece", "split": "internal_dev"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (v050_dir / "Dv1__abcd1234.json").write_text(
        json.dumps(
            {
                "meta": {},
                "notes": [
                    {
                        "onset_sec": n.onset_sec,
                        "offset_sec": n.offset_sec,
                        "pitch": n.pitch,
                        "velocity": n.velocity,
                        "note_id": n.note_id,
                    }
                    for n in notes
                ],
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
            self.downbeats_sec = list(dbs_sec)
            self.beat_types = ["b"] * len(beats)
            self.time_signatures = list(ts)

    from scorer import asap_loader

    monkeypatch.setattr(asap_loader, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(asap_loader, "list_asap_entries", lambda _a, _m, annotations=None: [_MockEntry("Tr1"), _MockEntry("Dv1")])
    monkeypatch.setattr(asap_loader, "load_asap_piece", lambda e, _a, _m, annotations=None, load_score_alignment=False: _MockPiece(e.piece_id))

    # Build a 96-dim v5 checkpoint to warm-start v7a
    v5_cfg = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, compute_dtype="float32")
    v5_model = BeatMetreTransformerNNX(v5_cfg, rngs=nnx.Rngs(11))
    v5_ckpt = tmp_path / "v5_init.pkl"
    save_beat_metre_checkpoint(v5_ckpt, v5_model, v5_cfg, {"tag": "v5_src"})

    g4 = ts_to_pulse_grouping_id(TimeSignature(4, 4), annotated_bpb=4)
    w4 = ts_to_written_id(TimeSignature(4, 4))
    seed_grid = BeatGridV2(
        beats_sec=list(beats),
        downbeat_indices=list(range(0, 24, 4)),
        metre_segments=[MetreSegment(0, 6, g4, w4, 1.0)],
    )
    seed_sig = (len(notes), round(notes[0].onset_sec, 4), round(notes[-1].onset_sec, 4), 0, 0.0)
    seed_cache = tmp_path / "seed_m1.pkl"
    n_tok = int(round((beats[-1] + 1.0) * FRAME_RATE_HZ / M1_STRIDE))
    m1_mock = {
        "event_probs": np.full((n_tok * M1_STRIDE, 3), 0.2, dtype=np.float16),
        "grouping_logits": np.zeros((n_tok, NUM_PULSE_GROUPINGS), dtype=np.float16),
        "written_ts_logits": np.zeros((n_tok, NUM_WRITTEN_TS), dtype=np.float16),
        "ts_change_probs": np.zeros((n_tok,), dtype=np.float16),
        "timeline_origin_sec": np.asarray(0.0, dtype=np.float64),
    }
    seed_items = {
        ("Dv1", "asap_v050_fr"): {"input_sig": seed_sig, "m1_preds": m1_mock, "pred_grid": seed_grid},
        ("Dv1", "asap_clean"): {"input_sig": seed_sig, "m1_preds": m1_mock, "pred_grid": seed_grid},
    }
    with seed_cache.open("wb") as f:
        pickle.dump({"fingerprint": {"schema_version": 4}, "items": seed_items}, f)

    best_ckpt = train_beat_metre(
        manifest_path=manifest_path,
        asap_dir=asap_dir,
        maestro_dir=maestro_dir,
        v050_cache_dir=v050_dir,
        m1_precompute_cache=seed_cache,
        output_dir=out_dir,
        num_steps=2,
        batch_size=2,
        grad_accum=2,
        num_workers=0,
        lr=1e-3,
        eval_every=2,
        feature_dim=BM_FEATURE_DIM_V7,
        train_stage="v7a",
        init_from_ckpt=v5_ckpt,
        allow_no_split_policy=True,
        seed=7,
    )
    assert best_ckpt.is_file()
    last_ckpt = out_dir / "beat_metre_last.pkl"
    assert last_ckpt.is_file()

    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert [r["step"] for r in hist] == [0, 2]
    for rec in hist:
        assert "audio_wm_db_f1" in rec and "clean_wm_db_f1" in rec
        assert "audio_multi_ts_wt_f1" in rec and "clean_const_false" in rec

    # Global trunk parameters in last_ckpt must remain bit-identical to v5_ckpt!
    v5_raw = pickle.loads(v5_ckpt.read_bytes())["params"]
    last_raw = pickle.loads(last_ckpt.read_bytes())["params"]
    for gkey in ("in_proj", "in_norm", "in_mlp", "blocks", "out_norm", "downbeat_head", "grouping_head", "written_ts_head", "octave_head"):
        for a, b in zip(jax.tree.leaves(v5_raw[gkey]), jax.tree.leaves(last_raw[gkey])):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_v7_astra_review_guards_and_warmstart_validation(tmp_path: Path, monkeypatch):
    """Verify v7a zero-trainable guard, complete global warm-start check, non-opening PDMX ch127 saturation, PDMX cap, & scratch val_metrics parity."""
    import json as _json
    import pickle as _pickle
    import flax.nnx as _nnx
    import jax as _jax
    import numpy as _np
    import optax as _optax
    import pytest as _pytest
    from scorer.m2 import beat_metre_nnx as _bm
    from scorer.m2.vocab import WRITTEN_TS_TO_ID

    # 1. Reject v7a when feature_dim < 128 or local_residual_dim == 0 (both train_beat_metre and stage optimizer)
    with _pytest.raises(ValueError, match="requires feature_dim >= 128"):
        _bm.train_beat_metre(
            manifest_path=tmp_path / "missing_manifest.json",
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            output_dir=tmp_path / "bad_v7a_dim",
            train_stage="v7a",
            feature_dim=48,
        )
    # 1b. Fail-closed split policy: omitting split_policy_path raises ValueError unless opted out
    with _pytest.raises(ValueError, match="split_policy_path"):
        _bm.train_beat_metre(
            manifest_path=tmp_path / "missing_manifest.json",
            asap_dir=tmp_path,
            maestro_dir=tmp_path,
            output_dir=tmp_path / "no_policy",
            train_stage="scratch",
            feature_dim=48,
        )
    m_global = _bm.BeatMetreTransformerNNX(
        _bm.BeatMetreConfig(feature_dim=48, global_feature_dim=48, local_residual_dim=0, d_model=32, num_layers=2, num_heads=4, ffn_mult=2),
        rngs=_nnx.Rngs(0),
    )
    _, p_global, _ = _nnx.split(m_global, _nnx.Param, ...)
    with _pytest.raises(ValueError, match="zero trainable"):
        _bm.build_beat_metre_stage_optimizer(
            p_global,
            train_stage="v7a",
            schedule=_optax.constant_schedule(1e-3),
            num_layers=2,
        )

    # 2. Require complete global weights in load_or_init_beat_metre_v7 (only local_* may be missing)
    v5_cfg = _bm.BeatMetreConfig(feature_dim=96, global_feature_dim=96, local_residual_dim=0, d_model=32, num_layers=2, num_heads=4, ffn_mult=2)
    v5_m = _bm.BeatMetreTransformerNNX(v5_cfg, rngs=_nnx.Rngs(1))
    _, v5_params, _ = _nnx.split(v5_m, _nnx.Param, ...)
    v5_pure = _nnx.to_pure_dict(v5_params)

    v7_cfg = _bm.BeatMetreConfig(feature_dim=128, global_feature_dim=96, local_residual_dim=16, d_model=32, num_layers=2, num_heads=4, ffn_mult=2)
    good_ckpt = tmp_path / "good_v5.pkl"
    good_ckpt.write_bytes(_pickle.dumps({"config": vars(v5_cfg), "params": v5_pure, "extra": {}}))
    loaded_ok, _ = _bm.load_or_init_beat_metre_v7(good_ckpt, v7_cfg, rngs=_nnx.Rngs(2))
    assert int(loaded_ok.config.local_residual_dim) == 16

    bad_partial = _pickle.loads(good_ckpt.read_bytes())
    del bad_partial["params"]["blocks"][1]
    bad_partial["config"]["num_layers"] = 2  # lie about config; dict inspection must still catch missing block
    bad_ckpt1 = tmp_path / "missing_block.pkl"
    bad_ckpt1.write_bytes(_pickle.dumps(bad_partial))
    with _pytest.raises(ValueError, match="missing required global parameter"):
        _bm.load_or_init_beat_metre_v7(bad_ckpt1, v7_cfg, rngs=_nnx.Rngs(3))

    bad_leaf = _pickle.loads(good_ckpt.read_bytes())
    del bad_leaf["params"]["blocks"][0]["proj"]["kernel"]
    bad_ckpt2 = tmp_path / "missing_leaf.pkl"
    bad_ckpt2.write_bytes(_pickle.dumps(bad_leaf))
    with _pytest.raises(ValueError, match="missing required global parameter"):
        _bm.load_or_init_beat_metre_v7(bad_ckpt2, v7_cfg, rngs=_nnx.Rngs(4))

    # 3. Non-opening windows (is_piece_start=False) saturate channel 127 to 1.0 even when crop starts at local beat 0
    notes, pedals, beats, dbs_sec, ts = _make_synthetic_piece(n_beats=24, multi_ts=True)
    rng = _np.random.default_rng(7)
    ex_non_open = _bm._build_augmented_bm_example(
        notes,
        pedals,
        beats,
        dbs_sec,
        ts,
        rng,
        feature_dim=128,
        augment=False,
        emit_jitter_pair=True,
        is_piece_start=False,
    )
    assert float(_np.min(ex_non_open["x_beats"][:24, 127])) == _pytest.approx(1.0, abs=1e-6)
    assert float(_np.min(ex_non_open["x_beats_jitter"][:24, 127])) == _pytest.approx(1.0, abs=1e-6)
    ex_open = _bm._build_augmented_bm_example(
        notes,
        pedals,
        beats,
        dbs_sec,
        ts,
        _np.random.default_rng(7),
        feature_dim=128,
        augment=False,
        emit_jitter_pair=True,
        is_piece_start=True,
    )
    assert float(ex_open["x_beats"][0, 127]) == _pytest.approx(0.0, abs=1e-6)
    assert float(ex_open["x_beats_jitter"][0, 127]) == _pytest.approx(0.0, abs=1e-6)

    # 4. Scratch run excludes untrained step 0 from val_metrics.json, and filter_pdmx_multi_ts respects max_pdmx_scores cap
    from types import SimpleNamespace
    from scorer import asap_loader as _asap
    from scorer.m2 import synth as _synth, train_model1 as _tm1

    p1 = SimpleNamespace(piece_id="p1", notes=list(notes), pedals=list(pedals), beats_sec=list(beats), downbeats_sec=list(dbs_sec), beat_types=["b"] * len(beats), time_signatures=list(ts))
    p2 = SimpleNamespace(piece_id="p2", notes=list(notes), pedals=list(pedals), beats_sec=list(beats), downbeats_sec=list(dbs_sec), beat_types=["b"] * len(beats), time_signatures=list(ts))
    fake_rows = [{"piece_id": "p1", "split": "train", "canonical_work_id": "w1"}, {"piece_id": "p2", "split": "internal_dev", "canonical_work_id": "w2"}]
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(_json.dumps({"rows": fake_rows}), encoding="utf-8")
    pdmx_dir = tmp_path / "pdmx"
    pdmx_dir.mkdir()
    monkeypatch.setattr(_asap, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(_asap, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id=r["piece_id"]) for r in fake_rows])
    monkeypatch.setattr(_asap, "load_asap_piece", lambda e, _a, _m, annotations=None, load_score_alignment=False: p1 if e.piece_id == "p1" else p2)
    monkeypatch.setattr(_synth, "extract_rubato_bank", lambda _rb: [])
    single_bars = [SimpleNamespace(ts_num=4, ts_den=4) for _ in range(4)]
    multi_bars = [SimpleNamespace(ts_num=4, ts_den=4), SimpleNamespace(ts_num=4, ts_den=4), SimpleNamespace(ts_num=3, ts_den=4), SimpleNamespace(ts_num=3, ts_den=4)]
    monkeypatch.setattr(
        _tm1,
        "load_pdmx_multi_ts_scores",
        lambda *a, multi_ts_only=False, max_scores=10, **kw: (
            [(multi_bars, [1] * (i + 10), False) for i in range(4)]
            if multi_ts_only
            else [(single_bars, [1] * (i + 1), False) for i in range(int(max_scores))]
        ),
    )
    monkeypatch.setattr(_tm1, "extract_pdmx_ts_segments", lambda bars: [(0, len(bars))] if len({b.ts_num for b in bars}) == 1 else [(0, 2), (2, 4)])
    monkeypatch.setattr(_synth, "synthesize_expressive_performance", lambda *a, **kw: SimpleNamespace(notes=p1.notes, pedals=p1.pedals, beats_sec=p1.beats_sec, downbeats_sec=p1.downbeats_sec, time_signatures=p1.time_signatures))
    seen_pdmx_counts = []
    orig_sample = _bm._sample_bm_batch

    def _spy_sample(ora, real, pdmx_scores, *args, **kwargs):
        seen_pdmx_counts.append((len(pdmx_scores), sum(1 for b, _, _ in pdmx_scores if b is multi_bars)))
        return orig_sample(ora, real, pdmx_scores, *args, **kwargs)

    monkeypatch.setattr(_bm, "_sample_bm_batch", _spy_sample)
    out_scratch = tmp_path / "scratch_out"
    _bm.train_beat_metre(
        manifest_path=manifest_p,
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        pdmx_clean_dir=pdmx_dir,
        output_dir=out_scratch,
        num_steps=1,
        batch_size=2,
        num_workers=0,
        use_bf16=False,
        eval_every=1,
        max_pdmx_scores=8,
        filter_pdmx_multi_ts=True,
        train_stage="scratch",
        feature_dim=48,
        allow_no_split_policy=True,
        seed=9,
    )
    vm = _json.loads((out_scratch / "val_metrics.json").read_text(encoding="utf-8"))
    assert int(vm["step"]) == 1
    assert seen_pdmx_counts and all(tot <= 8 and mts >= 2 for tot, mts in seen_pdmx_counts)

    # 5. CLI auto-defaults --feature-dim to 128 for v7a/v7b while keeping 48 for scratch
    seen_cli_dims = []
    monkeypatch.setattr(_bm, "train_beat_metre", lambda **kw: (seen_cli_dims.append((kw["train_stage"], kw["feature_dim"])) or (tmp_path / "ok.pkl")))
    _bm.main(["--train", "--train-stage", "v7a"])
    _bm.main(["--train", "--train-stage", "v7b"])
    _bm.main(["--train", "--train-stage", "scratch"])
    assert seen_cli_dims == [("v7a", 128), ("v7b", 128), ("scratch", 48)]

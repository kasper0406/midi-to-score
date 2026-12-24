"""CPU-only reproducibility and regression tests for `scorer/m2/v12/` and BeatMetre 138-dim parity."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scorer import _native
from scorer.m2 import beat_metre_nnx as bm
from scorer.m2.v12 import selector_features as sf
from scorer.m2.v12 import train_beat_metre_v12 as tbm12
from scorer.m2.v12 import train_level_selector as tls
from scorer.m2.v12 import train_model1_long as tm1l
from scorer.m2.vocab import (
    BM_FEATURE_DIM_RICH_138,
    FRAME_RATE_HZ,
    M1_EVENT_DIM,
    M1_INPUT_DIM_V13,
    M1_STRIDE,
    NUM_IBI_BINS_55,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
)
from scorer.types import NoteEvent, PedalInterval, TimeSignature


def _make_synth_piece(n_beats: int = 32):
    beats = [0.5 * i for i in range(n_beats)]
    notes = [
        NoteEvent(b + 0.01, b + 0.25, 60 + (i % 7), 80, f"n{i}")
        for i, b in enumerate(beats)
    ]
    pedals = [PedalInterval(0.0, 2.0, 1.0)]
    dbs = [beats[i] for i in range(0, n_beats, 4)]
    btypes = ["db" if i % 4 == 0 else "b" for i in range(n_beats)]
    tss = [(0.0, TimeSignature(4, 4), 4)]
    return notes, pedals, beats, dbs, btypes, tss


def test_v12_has_zero_hardcoded_user_paths():
    v12_dir = Path(__file__).resolve().parent.parent / "v12"
    py_files = sorted(v12_dir.glob("*.py"))
    assert len(py_files) >= 5
    forbidden = (
        "/home/",
        "knielsen",
        "CAL143",
        "NBM-DEV",
        "fit_real_val.pkl",
        "internal_dev_m2_oracle_cache.pkl",
        "Gangqinpu test",
    )
    for pf in py_files:
        text = pf.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"Forbidden token {tok!r} found in {pf.name}"
        assert not re.search(r"internal_dev", text), f"Sealed-split reference found in {pf.name}"


def test_bm_rich_138_training_matches_inference_bit_for_bit():
    notes, pedals, beats, dbs, _btypes, tss = _make_synth_piece(24)
    n_tok = int(round((beats[-1] + 1.0) * FRAME_RATE_HZ / M1_STRIDE))
    n_f = n_tok * M1_STRIDE
    rng = np.random.default_rng(17)
    m1 = {
        "event_probs": np.full((n_f, 3), 0.2, dtype=np.float32),
        "grouping_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_WRITTEN_TS)).astype(np.float32),
        "subbeat_probs": rng.uniform(0.0, 1.0, size=(n_f,)).astype(np.float32),
        "ibi_probs": np.full((n_f, 49), 1.0 / 49.0, dtype=np.float32),
        "ts_change_probs": rng.uniform(0.0, 0.2, size=(n_tok,)).astype(np.float32),
        "timeline_origin_sec": np.asarray(0.0, dtype=np.float64),
    }

    inf_feats = np.asarray(
        _native.features_extract_bm_rich_138(
            notes,
            pedals,
            list(beats),
            m1_preds=m1,
            start_beat_index=0,
            total_piece_beats=len(beats),
        ),
        dtype=np.float32,
    )
    ex = bm._build_augmented_bm_example(
        notes,
        pedals,
        beats,
        dbs,
        tss,
        np.random.default_rng(0),
        m1_preds=m1,
        max_beats=64,
        feature_dim=BM_FEATURE_DIM_RICH_138,
        augment=False,
        is_piece_start=True,
    )
    tr_feats = ex["x_beats"][: len(beats)]
    assert tr_feats.shape == (len(beats), 138)
    np.testing.assert_array_equal(tr_feats, inf_feats)

    # Also verify non-opening crop passes true total_piece_beats into ch 112..115
    sub_feats = bm._extract_bm_features_dispatch(
        notes,
        pedals,
        beats[4:16],
        m1_preds=m1,
        feature_dim=BM_FEATURE_DIM_RICH_138,
        start_beat_index=4,
        total_piece_beats=len(beats),
    )
    ref_sub = np.asarray(
        _native.features_extract_bm_rich_138(
            notes,
            pedals,
            list(beats[4:16]),
            m1_preds=m1,
            start_beat_index=4,
            total_piece_beats=len(beats),
        ),
        dtype=np.float32,
    )
    np.testing.assert_array_equal(sub_feats, ref_sub)
    assert float(sub_feats[0, 112]) == 0.0  # not piece start
    assert float(sub_feats[-1, 113]) == 0.0  # not piece end
    assert float(sub_feats[0, 115]) == pytest.approx(4.0 / (len(beats) - 1), abs=1e-6)


def test_selector_features_and_trainer_synthetic_smoke(tmp_path: Path):
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment

    notes, pedals, beats, _dbs, _btypes, _tss = _make_synth_piece(16)
    n_f = int(round((beats[-1] + 1.0) * FRAME_RATE_HZ))
    n_tok = max(1, n_f // M1_STRIDE)
    emissions = {
        "event_probs": np.full((n_f, 3), 0.25, dtype=np.float32),
        "ibi_probs": np.full((n_f, 49), 1.0 / 49.0, dtype=np.float32),
        "ibi_probs_55": np.full((n_f, NUM_IBI_BINS_55), 1.0 / NUM_IBI_BINS_55, dtype=np.float32),
        "grouping_logits": np.zeros((n_tok, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "ts_change_probs": np.zeros((n_tok,), dtype=np.float32),
        "phase_sc": np.zeros((n_f, 2), dtype=np.float32),
    }
    g0 = BeatGridV2(beats_sec=list(beats), downbeat_indices=[0, 4, 8, 12], metre_segments=[MetreSegment(0, 4, 2, 0, 1.0)])
    g1 = BeatGridV2(beats_sec=list(beats[::2]), downbeat_indices=[0, 4], metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)])
    base, has_bm, has_m2 = sf.extract_piece_base_features(
        notes,
        pedals,
        emissions,
        [{"grid": g0, "is_primary": True}, {"grid": g1, "family": "dn_true"}],
        primary_idx=0,
    )
    assert base.shape == (2, 54)
    assert not has_bm and not has_m2
    assert np.all(np.isfinite(base))

    rng = np.random.default_rng(5)
    fnames = sf.get_schema_feature_names("dp_sym", "delta_plus_ctx")
    train_items = []
    for i in range(10):
        bf = base + rng.normal(0.0, 0.05, size=base.shape).astype(np.float32)
        train_items.append({
            "dataset": "syn_a" if i % 2 == 0 else "syn_b",
            "clusters": {"cv_group": f"g{i // 2}"},
            "primary_idx": 0,
            "base_feats": bf,
            "candidates": [
                {"CMLt_pct": 70.0 + float(i), "AccL_CMLt_pct": 70.0 + float(i)},
                {"CMLt_pct": 85.0 + float(i), "AccL_CMLt_pct": 85.0 + float(i)},
            ],
        })
    res = tls.tune_via_group_cv(
        train_items,
        ablation="dp_sym",
        feature_mode="delta_plus_ctx",
        hidden_dim=8,
        activation="silu",
        n_folds=2,
        l2_grid=(1e-2,),
        temp_grid=(5.0,),
        tau_grid=(0.0, 0.5),
        epochs=15,
        seed=3,
    )
    model = res["model"]
    assert model.feature_names == fnames
    jp = tmp_path / "sel.json"
    rp = tmp_path / "sel.rs"
    assert tls.export_mlp_json(model, jp, tau=res["best_tau"], ablation="dp_sym", feature_mode="delta_plus_ctx") > 0
    assert tls.export_mlp_rust(model, rp, tau=res["best_tau"], prefix="TEST_SEL") > 0
    loaded, tau_loaded = tls.CompactSelectorMLP.from_json_dict(json.loads(jp.read_text(encoding="utf-8")))
    assert tau_loaded == pytest.approx(res["best_tau"])
    assert "pub const TEST_SEL_W1" in rp.read_text(encoding="utf-8")
    x0, _ = sf.build_candidate_feature_matrix(base, 0, ablation="dp_sym", feature_mode="delta_plus_ctx")
    np.testing.assert_allclose(loaded.score(x0), model.score(x0), atol=1e-5)


def test_train_beat_metre_v12_loss_and_finite_grads_cpu():
    cfg = bm.BeatMetreV8Config(
        max_beats=64,
        feature_dim=BM_FEATURE_DIM_RICH_138,
        d_model=32,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        conv_layers=1,
        dropout_rate=0.1,
        feat_dropout_rate=0.1,
        compute_dtype="float32",
    )
    model = bm.BeatMetreTransformerV8NNX(cfg, rngs=nnx.Rngs(0))
    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    anchor = jax.tree.map(lambda a: a.copy(), params)

    rng = np.random.default_rng(11)
    bs, seq = 2, 64
    db = np.zeros((bs, seq), dtype=np.float32)
    db[:, ::4] = 1.0
    batch = {
        "x_beats": jnp.asarray(rng.normal(0.0, 1.0, size=(bs, seq, BM_FEATURE_DIM_RICH_138)).astype(np.float32)),
        "valid_mask": jnp.ones((bs, seq), dtype=jnp.float32),
        "downbeat": jnp.asarray(db),
        "downbeat_mask": jnp.ones((bs, seq), dtype=jnp.float32),
        "grouping": jnp.full((bs, seq), 2, dtype=jnp.int32),  # 4-sim
        "grouping_mask": jnp.ones((bs, seq), dtype=jnp.float32),
        "written_ts": jnp.zeros((bs, seq), dtype=jnp.int32),
        "written_ts_mask": jnp.ones((bs, seq), dtype=jnp.float32),
        "octave": jnp.ones((bs, seq), dtype=jnp.int32),
        "octave_mask": jnp.ones((bs, seq), dtype=jnp.float32),
    }

    def _loss_fn(p):
        m = nnx.merge(gdef, p, rest)
        return tbm12.compute_bm_v12_loss(
            m,
            p,
            anchor,
            batch,
            deterministic=False,
            rngs=nnx.Rngs(42),
            pos_weight=1.0,
            phase_struct_weight=0.8,
            phase_chunk_len=32,
        )

    (loss, met), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
    assert np.isfinite(float(loss))
    assert float(met["phase_struct"]) > 0.0
    leaves = jax.tree.leaves(grads)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in leaves)
    assert any(float(np.max(np.abs(np.asarray(g)))) > 0.0 for g in leaves)


def test_train_model1_long_5input_55bin_dropout_and_grads_cpu():
    notes, pedals, beats, dbs, btypes, tss = _make_synth_piece(16)
    ex = tm1l.build_model1_long_window_example(
        notes,
        pedals,
        beats,
        dbs,
        btypes,
        tss,
        start_frame=0,
        window_frames=256,
        max_events=64,
    )
    assert ex["x"].shape == (256, M1_INPUT_DIM_V13)
    assert ex["ev_feats"].shape == (64, M1_EVENT_DIM)
    assert ex["ibi_soft"].shape == (256, NUM_IBI_BINS_55)

    cls_d = tm1l.build_trainable_m1_long_classes()
    cfg = cls_d["Config"](
        model_size="tiny",
        window_frames=256,
        input_dim=M1_INPUT_DIM_V13,
        skip_dim=16,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ffn_mult=2,
        dropout_rate=0.35,
        main_drop_path_max=0.25,
        event_drop_path_max=0.15,
        ecross_attn_drop_rate=0.25,
        event_tokens=64,
        event_dim=M1_EVENT_DIM,
        event_layers=1,
        event_ffn_mult=2,
        num_ibi_bins=NUM_IBI_BINS_55,
        compute_dtype="float32",
    )
    model = cls_d["Model"](cfg, rngs=nnx.Rngs(7))
    batch = {k: jnp.asarray(v[None, ...]) for k, v in ex.items()}

    # Verify deterministic=False dropout/drop-path is genuinely active!
    out_a = model(
        batch["x"], batch["valid_mask"], batch["ev_feats"], batch["ev_times"], batch["ev_mask"],
        deterministic=False, rngs=nnx.Rngs(1),
    )
    out_b = model(
        batch["x"], batch["valid_mask"], batch["ev_feats"], batch["ev_times"], batch["ev_mask"],
        deterministic=False, rngs=nnx.Rngs(2),
    )
    assert out_a["ibi_logits"].shape == (1, 256, NUM_IBI_BINS_55)
    assert not np.allclose(np.asarray(out_a["event_logits"]), np.asarray(out_b["event_logits"]))

    gdef, params, rest = nnx.split(model, nnx.Param, ...)

    def _loss_fn(p):
        m = nnx.merge(gdef, p, rest)
        return tm1l.compute_model1_long_loss(m, batch, core_loss_only=True, deterministic=False, rngs=nnx.Rngs(9))

    (loss, met), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
    assert np.isfinite(float(loss))
    assert np.isfinite(float(met["ibi"]))
    g_leaves = jax.tree.leaves(grads)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in g_leaves)
    assert any(float(np.max(np.abs(np.asarray(g)))) > 0.0 for g in g_leaves)


def test_beat_metre_v8_removed_dead_wrappers_and_alias():
    assert not hasattr(bm, "decode_octave_viterbi_and_locks")
    assert not hasattr(bm, "repair_grid_local_octaves_two_pass")
    from scorer.m2.diagnostics import summarize_campaign_rows

    res = summarize_campaign_rows([
        {
            "piece_id": "p1", "work_id": "w1", "input_source": "s", "is_multi_ts": True,
            "n_ref_beats": 16, "n_ref_bars": 4, "ts_exact": 1.0, "db_f1": 1.0, "grp_acc": 1.0, "wts_acc": 1.0,
            "off_wt_hits": 0, "off_wt_ref": 0, "off_wt_pred": 0,
            "wt_tp": 0, "wt_fp": 0, "wt_fn": 0, "bo_tp": 0, "bo_fp": 0, "bo_fn": 0,
            "wrong_dst": 0, "pre_ok": 0, "pre_tot": 0, "post_ok": 0, "post_tot": 0,
            "n_est_trans": 0, "n_ref_trans": 0,
        }
    ])
    assert "multi_ts" in res and "single_ts" in res
    assert "multi_non_scriabin" not in res


def test_copy_m1_channels_tmp96_remap_matches_native_rich_138():
    from scorer.m2.vocab import BM_FEATURE_DIM_V4

    notes, pedals, beats, _dbs, _btypes, _tss = _make_synth_piece(24)
    n_tok = int(round((beats[-1] + 1.5) * FRAME_RATE_HZ / M1_STRIDE))
    n_f = n_tok * M1_STRIDE
    rng = np.random.default_rng(29)
    ev = rng.uniform(0.05, 0.9, size=(n_f, 3)).astype(np.float32)
    ev /= np.sum(ev, axis=-1, keepdims=True)
    m1 = {
        "event_probs": ev,
        "grouping_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": rng.normal(0.0, 1.0, size=(n_tok, NUM_WRITTEN_TS)).astype(np.float32),
        "subbeat_probs": rng.uniform(0.0, 1.0, size=(n_f,)).astype(np.float32),
        "ibi_probs": np.full((n_f, 49), 1.0 / 49.0, dtype=np.float32),
        "ts_change_probs": rng.uniform(0.0, 0.3, size=(n_tok,)).astype(np.float32),
        "timeline_origin_sec": np.asarray(0.25, dtype=np.float64),
    }

    inf_feats = np.asarray(
        _native.features_extract_bm_rich_138(
            notes,
            pedals,
            list(beats),
            m1_preds=m1,
            start_beat_index=0,
            total_piece_beats=len(beats),
        ),
        dtype=np.float32,
    )
    remapped = np.zeros((len(beats), BM_FEATURE_DIM_RICH_138), dtype=np.float32)
    tmp96 = np.zeros((len(beats), BM_FEATURE_DIM_V4), dtype=np.float32)
    bm._fill_m1_summary_features(tmp96, np.asarray(beats, dtype=np.float64), m1)
    remapped[:, 116:132] = tmp96[:, 32:48]
    remapped[:, 132:138] = tmp96[:, 90:96]

    jit_buf = np.full((len(beats), BM_FEATURE_DIM_RICH_138), -99.0, dtype=np.float32)
    bm._copy_m1_channels_to_jitter(jit_buf, remapped)
    np.testing.assert_array_equal(remapped[:, 116:138], inf_feats[:, 116:138])
    np.testing.assert_array_equal(jit_buf[:, 116:138], inf_feats[:, 116:138])


def test_selector_decompose_rust_parity_and_bm_probs_resolution():
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment

    notes, pedals, beats, _dbs, _btypes, _tss = _make_synth_piece(16)
    n_f = int(round((beats[-1] + 2.5) * FRAME_RATE_HZ))
    n_tok = max(1, n_f // M1_STRIDE)
    rng = np.random.default_rng(13)
    ev = np.full((n_f, 3), 0.02, dtype=np.float32)
    ev[:, 0] = 0.96
    for t in beats:
        f = min(n_f - 1, int(round(t * FRAME_RATE_HZ)))
        ev[f] = [0.05, 0.70, 0.25]
    wts_logits = rng.normal(0.0, 1.0, size=(n_tok, NUM_WRITTEN_TS)).astype(np.float32)
    emissions_base = {
        "event_probs": ev,
        "ibi_probs": np.full((n_f, 49), 1.0 / 49.0, dtype=np.float32),
        "grouping_logits": rng.normal(0.0, 0.5, size=(n_tok, NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": wts_logits,
        "ts_change_probs": np.full((n_tok,), 0.05, dtype=np.float32),
        "phase_sc": np.zeros((n_f, 2), dtype=np.float32),
    }
    # Two same-grouping segments with different written_ts_id to exercise written_ts_change_cost!
    grid = BeatGridV2(
        beats_sec=list(beats),
        downbeat_indices=[0, 4, 8, 12],
        metre_segments=[
            MetreSegment(0, 2, 2, 0, 1.0),  # 4/4
            MetreSegment(2, 4, 2, 1, 1.0),  # 2/2 (same grouping or triggers written_ts_change if same g_id)
        ],
    )
    res_silent = sf.decompose_beatgrid_score(grid, emissions_base, sf.DEFAULT_DN_CFG, assert_rust_parity=True)
    assert res_silent["parity_abs_err"] < 1e-6
    assert res_silent["terms"]["written_ts"] < 0.0
    assert res_silent["terms"]["written_ts_change"] < 0.0
    assert res_silent["terms"]["tail_stop"] > 0.0

    # Inject active events in the tail so the excess-mass penalty branch is tested against Rust!
    em_tail = dict(emissions_base)
    ev_tail = ev.copy()
    ev_tail[-40:, :] = [0.05, 0.85, 0.10]
    em_tail["event_probs"] = ev_tail
    res_tail = sf.decompose_beatgrid_score(grid, em_tail, sf.DEFAULT_DN_CFG, assert_rust_parity=True)
    assert res_tail["parity_abs_err"] < 1e-6
    assert res_tail["terms"]["tail_stop"] < 0.0

    # BeatMetre logits-only vs probs-only produce identical features & non-zero bm_cand_score
    bm_logits = {
        "octave_logits": rng.normal(0.0, 1.0, size=(len(beats), 3)).astype(np.float32),
        "grouping_logits": rng.normal(0.0, 1.0, size=(len(beats), NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": rng.normal(0.0, 1.0, size=(len(beats), NUM_WRITTEN_TS)).astype(np.float32),
        "downbeat_logits": rng.normal(0.0, 1.0, size=(len(beats),)).astype(np.float32),
        "phase_logits": rng.normal(0.0, 1.0, size=(len(beats), 8)).astype(np.float32),
    }
    bm_probs = sf._resolve_bm_probs(bm_logits)
    f_lg = sf.extract_bm_features(grid, bm_logits)
    f_pr = sf.extract_bm_features(grid, bm_probs)
    assert f_lg["bm_cand_score"] != 0.0
    assert f_lg["bm_ph_adv_coh"] > 0.0
    for k in sf.BM_FEATURE_NAMES:
        assert f_lg[k] == pytest.approx(f_pr[k], abs=1e-6)


def test_train_level_selector_work_key_hygiene_and_oof_guards():
    # Missing canonical work key must fail closed (no fallback to item index)
    with pytest.raises(ValueError, match="canonical work key"):
        tls.build_stratified_group_folds(
            [{"dataset": "a", "clusters": {"item": "x1"}}, {"dataset": "a", "clusters": {"item": "x2"}}],
            n_folds=2,
        )

    # Alias-equivalent works across different datasets must collide and fail disjointness!
    tr_items = [{"dataset": "ds_a", "clusters": {"work_clean": "chopin::ballades_1"}}]
    ev_items = [{"dataset": "ds_b", "clusters": {"work_clean": "chopin::op_23_"}}]
    with pytest.raises(ValueError, match="overlap"):
        tls.assert_disjoint_work_keys(tr_items, ev_items)

    # Same work across two datasets must stay in the exact same fold
    mixed = [
        {"dataset": "ds_a", "clusters": {"work_clean": "chopin::ballades_1"}},
        {"dataset": "ds_b", "clusters": {"work_clean": "chopin::op_23_"}},
        {"dataset": "ds_a", "clusters": {"work_clean": "beethoven::op_53_"}},
        {"dataset": "ds_b", "clusters": {"work_clean": "mozart::k_475"}},
    ]
    folds = tls.build_stratified_group_folds(mixed, n_folds=2, seed=1)
    assert folds[0] == folds[1]

    # Reject n_folds < 2 and single-group datasets
    with pytest.raises(ValueError, match="n_folds"):
        tls.build_stratified_group_folds(mixed, n_folds=1)
    with pytest.raises(ValueError, match=">= 2 distinct"):
        tls.build_stratified_group_folds(mixed[:2], n_folds=2)


def test_train_v12_split_policy_jtd_guard_and_model1_defaults(tmp_path: Path):
    import inspect
    import pickle

    # 1. train_model1_long defaults core_loss_only=False and excludes metadata keys
    assert inspect.signature(tm1l.compute_model1_long_loss).parameters["core_loss_only"].default is False
    assert inspect.signature(tm1l.train_model1_long).parameters["core_loss_only"].default is False
    assert "work_id" not in tm1l._REQUIRED_BATCH_KEYS
    assert "entry_id" not in tm1l._REQUIRED_BATCH_KEYS

    # 2. Missing --split-policy file fails closed in both trainers
    missing_sp = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        tbm12._enforce_split_policy([{"work_id": "a::b"}], missing_sp, allow_no_split_policy=False)
    with pytest.raises(FileNotFoundError):
        tm1l._enforce_split_policy([{"work_id": "a::b"}], missing_sp, allow_no_split_policy=False)

    # 3. Missing work_id/entry_id fails closed against real split_policy.json
    real_sp = Path(__file__).resolve().parents[2] / "results" / "m2" / "split_policy.json"
    if real_sp.is_file():
        with pytest.raises(ValueError, match="work_id"):
            tbm12._enforce_split_policy([{"x_beats": np.zeros((1,))}], real_sp, allow_no_split_policy=False)
        with pytest.raises(ValueError, match="work_id"):
            tm1l._enforce_split_policy([{"x": np.zeros((1,))}], real_sp, allow_no_split_policy=False)

        # Excluded work must fail closed
        sp_doc = json.loads(real_sp.read_text(encoding="utf-8"))
        excl_wid = sorted(sp_doc["excluded_work_ids"])[0]
        with pytest.raises(ValueError, match="Excluded work"):
            tbm12._enforce_split_policy([{"work_id": excl_wid}], real_sp, allow_no_split_policy=False)
        with pytest.raises(ValueError, match="Excluded work"):
            tm1l._enforce_split_policy([{"work_id": excl_wid}], real_sp, allow_no_split_policy=False)

    # 4. train_beat_metre_v12 fails closed when JTD example lacks is_jtd_shared_tune
    ds_p = tmp_path / "jtd_missing_flag.pkl"
    ds_p.write_bytes(pickle.dumps([{"source": "jtd_v02", "entry_id": "jtd::t1", "work_id": "jtd::tune1"}]))
    with pytest.raises(ValueError, match="is_jtd_shared_tune"):
        tbm12.main([
            "train",
            "--init-ckpt", str(tmp_path / "unused.pkl"),
            "--dataset-pkl", str(ds_p),
            "--output-dir", str(tmp_path / "out"),
            "--allow-no-split-policy",
            "--allow-cpu",
        ])

    # 5. train_model1_long rejects unsupported ecross_mode='partial_rope' on init_ckpt
    bad_ckpt = tmp_path / "partial_rope.pkl"
    bad_ckpt.write_bytes(pickle.dumps({
        "arch": "LongHorizonM1V14v2",
        "config": {"ecross_mode": "partial_rope", "d_model": 32, "num_heads": 4, "window_frames": 256},
        "params": {},
    }))
    with pytest.raises(ValueError, match="partial_rope"):
        tm1l.train_model1_long(
            lambda _s, _r: {},
            tmp_path / "m1_out",
            num_steps=1,
            init_ckpt=bad_ckpt,
            allow_cpu=True,
        )

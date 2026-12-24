"""Python <-> Rust parity tests for Model 2 v2.0 43-dim Pass-2 extra features & Pass-1 uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.model2_nnx import (
    Model2Config,
    TwoPassNoteRefinerNNX,
    build_pass2_extra_features,
    compute_pass1_uncertainty_5,
)
from scorer.m2.vocab import (
    M2_PASS1_UNC_DIM,
    M2_PASS2_DIM_V5,
    M2_PASS2_EXTRA_DIM_V5,
    M2_WINDOW_NOTES,
    NUM_ONSET_CLASSES,
    ONSET_CLASS_FALLBACK,
    ONSET_CLASS_GRACE,
)
from scorer.types import NoteEvent, PedalInterval
from flax import nnx


def _make_grid_and_notes():
    beats = [0.5 * i for i in range(40)]
    dbs = list(range(0, 40, 4))
    grid = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=[MetreSegment(0, len(dbs) + 1, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.95] * len(beats),
    )
    notes = [
        NoteEvent(0.0, 0.45, 60, 82, "n0"),
        NoteEvent(0.02, 0.45, 64, 78, "n1"),
        NoteEvent(0.5, 1.2, 48, 86, "n2"),
        NoteEvent(1.0, 1.45, 67, 74, "n3"),
        NoteEvent(1.5, 2.5, 72, 80, "n4"),
        NoteEvent(2.0, 2.4, 55, 76, "n5"),
        NoteEvent(2.25, 2.45, 71, 60, "n6"),
        NoteEvent(2.5, 3.5, 60, 84, "n7"),
    ]
    pedals = [PedalInterval(0.0, 2.2, 1.0), PedalInterval(2.4, 3.8, 1.0)]
    ob = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0], dtype=np.float64)
    st = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int32)
    return grid, notes, pedals, ob, st


def test_pass1_uncertainty_5_and_43_dim_python_rust_parity():
    rng = np.random.default_rng(12345)
    grid, notes, pedals, ob, st = _make_grid_and_notes()
    n = len(notes)

    on_lg = rng.normal(0.0, 2.0, size=(n, NUM_ONSET_CLASSES))
    on_lg[2, ONSET_CLASS_FALLBACK] = 4.5
    on_lg[6, ONSET_CLASS_GRACE] = 5.0
    on_lg[0, 13] = 8.0
    st_lg = rng.normal(0.0, 2.5, size=(n, 2))
    st_lg[2] = np.array([-4.0, 4.0])
    st_lg[3] = np.array([10.0, -10.0])

    unc_py = compute_pass1_uncertainty_5(on_lg, st_lg)
    unc_rs = _native.m2_compute_pass1_uncertainty_5(on_lg, st_lg)
    assert unc_py.shape == (n, M2_PASS1_UNC_DIM)
    assert unc_rs.shape == (n, M2_PASS1_UNC_DIM)
    assert np.all(np.isfinite(unc_py)) and np.all(np.isfinite(unc_rs))
    np.testing.assert_allclose(unc_py, unc_rs, atol=1e-6, rtol=0.0)

    ex_py = build_pass2_extra_features(
        notes,
        grid,
        ob,
        st,
        key_fifths=0,
        key_mode="major",
        window_size=None,
        extra_dim=M2_PASS2_EXTRA_DIM_V5,
        pedals=pedals,
        offset_semantics=0.0,
        pass1_unc=unc_py,
    )
    ex_rs = _native.m2_build_pass2_extra_features(
        notes,
        grid._ensure_native(),
        ob,
        st,
        key_fifths=0,
        key_mode="major",
        window_size=None,
        extra_dim=M2_PASS2_EXTRA_DIM_V5,
        pedals=pedals,
        offset_semantics=0.0,
        return_aux=False,
        pass1_unc=unc_rs,
    )
    assert ex_py.shape == (n, M2_PASS2_EXTRA_DIM_V5)
    assert ex_rs.shape == (n, M2_PASS2_EXTRA_DIM_V5)
    np.testing.assert_allclose(ex_py, ex_rs, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(ex_py[:, 38:43], unc_py, atol=1e-6, rtol=0.0)

    # Fail-closed when pass1_unc is omitted at extra_dim=43
    with pytest.raises(ValueError):
        build_pass2_extra_features(
            notes, grid, ob, st, window_size=None, extra_dim=M2_PASS2_EXTRA_DIM_V5, pass1_unc=None
        )
    with pytest.raises(ValueError):
        _native.m2_build_pass2_extra_features(
            notes, grid._ensure_native(), ob, st, window_size=None, extra_dim=M2_PASS2_EXTRA_DIM_V5, pass1_unc=None
        )

    # Model 2 v2.0 Pass-2 emits strictly 3 heads (no duration_log_q, no spelling_logits)
    cfg = Model2Config(
        pass2_input_dim=M2_PASS2_DIM_V5,
        d_model=48,
        num_heads=2,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))
    import jax.numpy as jnp

    out2 = m.run_pass2(
        jnp.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V5), dtype=jnp.float32),
        jnp.ones((1, M2_WINDOW_NOTES), dtype=jnp.float32),
        deterministic=True,
    )
    assert sorted(out2.keys()) == ["duration_logits", "ottava_logits", "voice_logits"]


def test_v4_102_remains_default_across_config_trainer_and_native_builder():
    """Shipping v2.0.0 defaults stay V4 (102-dim / 38-extra); V5 (107/43) is strictly opt-in/experimental."""
    from scorer.m2.train_model2 import _resolve_and_validate_m2_arch_config
    from scorer.m2.vocab import M2_PASS2_DIM_PROD, M2_PASS2_DIM_V4, M2_PASS2_EXTRA_DIM_PROD, M2_PASS2_EXTRA_DIM_V4
    import jax.numpy as jnp

    assert M2_PASS2_DIM_PROD == M2_PASS2_DIM_V4 == 102
    assert M2_PASS2_EXTRA_DIM_PROD == M2_PASS2_EXTRA_DIM_V4 == 38
    cfg_def = Model2Config()
    assert cfg_def.pass2_input_dim == M2_PASS2_DIM_V4
    assert cfg_def.effective_extra_dim == M2_PASS2_EXTRA_DIM_V4

    resolved_cfg, _, _ = _resolve_and_validate_m2_arch_config(
        init_payload=None,
        init_ckpt=None,
        d_model=None,
        num_heads=None,
        pass1_layers=None,
        pass2_layers=None,
        ffn_mult=None,
        voice_dim=None,
        full_window_voice_pointer=None,
        shared_encoder=None,
        enable_ottava_head=None,
        use_voice_rel_bias=None,
        pass2_input_dim=None,
        strict_arch=False,
    )
    assert resolved_cfg["pass2_input_dim"] == M2_PASS2_DIM_V4

    # Default native feature builder uses extra_dim=38 (does not demand pass1_unc)
    grid, notes, pedals, ob, st = _make_grid_and_notes()
    ex_rs = _native.m2_build_pass2_extra_features(
        notes,
        grid._ensure_native(),
        ob,
        st,
        key_fifths=0,
        key_mode="major",
        window_size=None,
        pedals=pedals,
        offset_semantics=0.0,
    )
    assert ex_rs.shape == (len(notes), M2_PASS2_EXTRA_DIM_V4)

    # Shipping V4 Pass-2 emits strictly 3 heads
    cfg_v4 = Model2Config(
        pass2_input_dim=M2_PASS2_DIM_V4,
        d_model=48,
        num_heads=2,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
    )
    m_v4 = TwoPassNoteRefinerNNX(cfg_v4, rngs=nnx.Rngs(1))
    out_v4 = m_v4.run_pass2(
        jnp.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V4), dtype=jnp.float32),
        jnp.ones((1, M2_WINDOW_NOTES), dtype=jnp.float32),
        deterministic=True,
    )
    assert sorted(out_v4.keys()) == ["duration_logits", "ottava_logits", "voice_logits"]

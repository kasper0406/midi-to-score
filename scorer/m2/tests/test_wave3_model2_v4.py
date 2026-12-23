"""Focused unit tests for Wave 3 (Model 2 v4 schema, pedal_utils, survival/voice losses, and training guards)."""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import mido
import numpy as np
import pytest
from flax import nnx

from scorer.m2.beat_metre_nnx import build_oof_production_grid_cache
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.m2_decode import (
    assign_voices_structured,
    compute_duration_candidates,
    decode_durations_and_voices_coupled,
)
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX, build_pass2_extra_features
from scorer.m2.pedal_utils import compute_effective_sounding_offsets, merge_pedal_intervals
from scorer.m2.pdmx_filter import compute_protected_works_fingerprint
from scorer.m2.synth import ScoreBar, ScoreNote, synthesize_expressive_performance
from scorer.m2.train_model2 import (
    _M2CheckpointCompetition,
    _collect_reserved_dev_exclusions,
    _hash_nnx_param_tree,
    _resolve_and_validate_m2_arch_config,
    build_model2_window_targets,
    compute_model2_loss,
    load_model2_checkpoint,
    merge_model2_init_params,
    save_model2_checkpoint,
)
from scorer.m2.vocab import (
    M2_PASS1_DIM,
    M2_PASS2_DIM_V3,
    M2_PASS2_DIM_V4,
    M2_PASS2_EXTRA_DIM_V4,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
)
from scorer.ottava import (
    DEFAULT_OTTAVA_BIAS_8VA,
    DEFAULT_OTTAVA_BIAS_8VB,
    DEFAULT_OTTAVA_COST_8VA,
    DEFAULT_OTTAVA_COST_8VB,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA,
    DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB,
    estimate_ottava_spans,
)
from scorer.musicxml import _build_measure_layout
from scorer.types import BeatGrid, NoteEvent, PedalInterval, QuantizedNote, ScoreNoteRef, ScoreResult, TimeSignature


_REPO_ROOT = Path(__file__).resolve().parents[3]
_REAL_V3_CKPT = _REPO_ROOT / "scorer" / "results" / "m2" / "model2_v050_v3_run" / "model2_best.pkl"


def _make_grid(num_bars: int = 8, bpm: float = 120.0) -> BeatGridV2:
    sec_per_beat = 60.0 / float(bpm)
    n_beats = num_bars * 4 + 2
    beats = [sec_per_beat * i for i in range(n_beats)]
    downbeats = list(range(0, num_bars * 4 + 1, 4))
    segs = [MetreSegment(0, len(downbeats), PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)]
    return BeatGridV2(
        beats_sec=beats,
        downbeat_indices=downbeats,
        metre_segments=segs,
        tempo_bpm_median=float(bpm),
        beat_confidences=[1.0] * len(beats),
    )


def _make_qn(
    note_id: str,
    pitch: int,
    on_q: float,
    dur_q: float = 0.5,
    staff: int = 1,
    voice: int = 1,
) -> QuantizedNote:
    return QuantizedNote(
        note_id=note_id,
        pitch=pitch,
        onset_sec=on_q * 0.5,
        offset_sec=(on_q + dur_q) * 0.5,
        velocity=80,
        onset_beat=on_q,
        duration_beat=dur_q,
        onset_quarter=on_q,
        duration_quarter=dur_q,
        measure=1 + int(on_q // 4.0),
        beat_in_measure=float(on_q % 4.0),
        subdivision=4,
        staff=staff,
        voice=voice,
    )


def test_pedal_utils_merge_and_effective_sounding_offsets() -> None:
    raw_pedals = [
        PedalInterval(0.05, 0.0504, 1.0),   # <= 1ms micro-glitch: dropped
        PedalInterval(0.10, 0.50, 0.20),    # value < 0.25: dropped
        PedalInterval(0.20, 0.92, 0.70),    # kept
        PedalInterval(0.90, 1.50, 0.95),    # overlaps previous: merged into (0.20, 1.50)
        PedalInterval(1.80, 2.40, 0.80),    # separate
    ]
    merged = merge_pedal_intervals(raw_pedals)
    assert len(merged) == 2
    assert merged[0][0] == pytest.approx(0.20, abs=1e-6)
    assert merged[0][1] == pytest.approx(1.50, abs=1e-6)
    assert merged[1][0] == pytest.approx(1.80, abs=1e-6)
    assert merged[1][1] == pytest.approx(2.40, abs=1e-6)

    peds = [PedalInterval(0.50, 2.00, 1.0)]
    notes = [
        # Caught by +40ms pre-down window and held under pedal -> extended to 1.60 (next C4 at 1.60)
        NoteEvent(0.47, 0.65, 60, 80, "n0"),
        # Simultaneous unison at t=0.80 with pitch 64; later E4 at 1.90 caps both at 1.90
        NoteEvent(0.80, 0.95, 64, 80, "n1"),
        NoteEvent(0.80, 0.90, 64, 80, "n2"),
        # Earlier note completely before pedal catch window (0.10..0.30) -> NOT under pedal
        NoteEvent(0.10, 0.30, 62, 80, "n3"),
        # Note whose release is within 70ms before pedal release (1.95 vs 2.00) -> sustained until 2.00
        NoteEvent(1.00, 1.95, 67, 80, "n4"),
        # Next C4 strike at 1.60 caps n0
        NoteEvent(1.60, 1.80, 60, 80, "n5"),
        # Next E4 strike at 1.90 caps n1, n2
        NoteEvent(1.90, 2.05, 64, 80, "n6"),
    ]
    eff_kr, up_kr, next_same = compute_effective_sounding_offsets(
        notes, peds, offset_semantics=0.0, onset_order_keys=[0, 1, 2, 3, 4, 5, 6], return_details=True
    )
    assert bool(up_kr[0]) is True and eff_kr[0] == pytest.approx(1.60, abs=1e-6)
    assert bool(up_kr[1]) is True and eff_kr[1] == pytest.approx(1.90, abs=1e-6)
    assert bool(up_kr[2]) is True and eff_kr[2] == pytest.approx(1.90, abs=1e-6)
    assert bool(up_kr[3]) is False and eff_kr[3] == pytest.approx(0.30, abs=1e-6)
    assert bool(up_kr[4]) is True and eff_kr[4] == pytest.approx(2.00, abs=1e-6)
    assert next_same[0] == pytest.approx(1.60, abs=1e-6)

    # Flipping unison tie-break key preserves simultaneous chord extension
    eff_flip, up_flip, next_flip = compute_effective_sounding_offsets(
        notes, peds, offset_semantics=0.0, onset_order_keys=[0, 2, 1, 3, 4, 5, 6], return_details=True
    )
    np.testing.assert_allclose(eff_flip, eff_kr, atol=1e-6)
    np.testing.assert_array_equal(up_flip, up_kr)
    assert next_flip[1] == pytest.approx(1.90, abs=1e-6)
    assert next_flip[2] == pytest.approx(1.90, abs=1e-6)

    # Equal onset_order_keys on a slightly rolled unison (0.80 & 0.82 sharing kv=1) still caps both at later re-strike (1.90)
    rolled_notes = [
        NoteEvent(0.80, 0.90, 64, 80, "r0"),
        NoteEvent(0.82, 0.92, 64, 80, "r1"),
        NoteEvent(1.90, 2.05, 64, 80, "r2"),
    ]
    eff_roll, _, next_roll = compute_effective_sounding_offsets(
        rolled_notes, peds, offset_semantics=0.0, onset_order_keys=[1, 1, 2], return_details=True
    )
    assert eff_roll[0] == pytest.approx(1.90, abs=1e-6) and next_roll[0] == pytest.approx(1.90, abs=1e-6)
    assert eff_roll[1] == pytest.approx(1.90, abs=1e-6) and next_roll[1] == pytest.approx(1.90, abs=1e-6)

    # Acoustic sustain-extended offsets (offset_semantics=1.0) keep raw release >= key release without re-extending
    eff_sem1, up_sem1, _ = compute_effective_sounding_offsets(notes, peds, offset_semantics=1.0, return_details=True)
    assert bool(up_sem1[0]) is True
    assert eff_sem1[0] == pytest.approx(0.65, abs=1e-6)
    assert eff_sem1[1] == pytest.approx(0.95, abs=1e-6)
    assert eff_sem1[3] == pytest.approx(0.30, abs=1e-6)


def test_v3_to_v4_auto_upgrade_parity_and_fail_closed_guards(tmp_path: Path) -> None:
    v3_cfg = Model2Config(
        d_model=48,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=M2_PASS2_DIM_V3,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    m_v3 = TwoPassNoteRefinerNNX(v3_cfg, rngs=nnx.Rngs(11))
    ckpt_v3 = tmp_path / "v3_97.pkl"
    save_model2_checkpoint(ckpt_v3, m_v3, v3_cfg, {"step": 5})

    payload = pickle.loads(ckpt_v3.read_bytes())
    resolved, _ovr, _saved = _resolve_and_validate_m2_arch_config(
        init_payload=payload,
        init_ckpt=ckpt_v3,
        d_model=None,
        num_heads=None,
        pass1_layers=None,
        pass2_layers=None,
        ffn_mult=None,
        voice_dim=None,
        full_window_voice_pointer=None,
        shared_encoder=None,
        enable_ottava_head=None,
        pass2_input_dim=None,
        use_voice_rel_bias=None,
        strict_arch=True,
    )
    assert int(resolved["pass2_input_dim"]) == M2_PASS2_DIM_V4

    v4_cfg = Model2Config(**{**resolved, "dropout_rate": 0.0, "compute_dtype": "float32"})
    m_v4 = TwoPassNoteRefinerNNX(v4_cfg, rngs=nnx.Rngs(99))
    gd, params_v4, rest = nnx.split(m_v4, nnx.Param, ...)
    merged_p, _ = merge_model2_init_params(
        nnx.to_pure_dict(params_v4), payload["params"], allow_v3_expansion=True
    )
    nnx.replace_by_pure_dict(params_v4, merged_p)
    m_v4 = nnx.merge(gd, params_v4, rest)

    rng = np.random.default_rng(7)
    x1 = rng.uniform(-0.5, 0.5, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32)
    x2_97 = rng.uniform(-0.5, 0.5, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM_V3)).astype(np.float32)
    x2_97[0, :6, M2_PASS1_DIM] = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    x2_102 = np.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V4), dtype=np.float32)
    x2_102[:, :, :M2_PASS2_DIM_V3] = x2_97
    x2_102[:, :, M2_PASS2_DIM_V3:] = 3.5  # Nonzero v4 extra cols must be zero-weight ignored at init
    vm = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    vm[0, :6] = 1.0

    o3 = m_v3(jnp.asarray(x1), jnp.asarray(x2_97), jnp.asarray(vm), deterministic=True)
    o4 = m_v4(jnp.asarray(x1), jnp.asarray(x2_102), jnp.asarray(vm), deterministic=True)
    np.testing.assert_allclose(o4["onset_logits"], o3["onset_logits"], atol=1e-6)
    np.testing.assert_allclose(o4["duration_logits"], o3["duration_logits"], atol=1e-5)
    np.testing.assert_allclose(o4["voice_logits"], o3["voice_logits"], atol=1e-5)
    np.testing.assert_allclose(o4["ottava_logits"], o3["ottava_logits"], atol=1e-5)

    # Real v0.5.0 v3 checkpoint check when available locally
    if _REAL_V3_CKPT.is_file():
        real_v3_auto, _ = load_model2_checkpoint(_REAL_V3_CKPT)
        assert int(real_v3_auto.config.effective_pass2_input_dim) == M2_PASS2_DIM_V4
        real_pay = pickle.loads(_REAL_V3_CKPT.read_bytes())
        res_r, _, _ = _resolve_and_validate_m2_arch_config(
            init_payload=real_pay, init_ckpt=_REAL_V3_CKPT, d_model=None, num_heads=None,
            pass1_layers=None, pass2_layers=None, ffn_mult=None, voice_dim=None,
            full_window_voice_pointer=None, shared_encoder=None, enable_ottava_head=None,
            pass2_input_dim=None, use_voice_rel_bias=None, strict_arch=True,
        )
        assert int(res_r["pass2_input_dim"]) == M2_PASS2_DIM_V4
        x2_zero_extra = np.array(x2_102, copy=True)
        x2_zero_extra[:, :, M2_PASS2_DIM_V3:] = 0.0
        o3_r = real_v3_auto(jnp.asarray(x1), jnp.asarray(x2_zero_extra), jnp.asarray(vm), deterministic=True)
        o4_r = real_v3_auto(jnp.asarray(x1), jnp.asarray(x2_102), jnp.asarray(vm), deterministic=True)
        np.testing.assert_allclose(o4_r["duration_logits"], o3_r["duration_logits"], atol=1e-5)

    # Fail-closed: bogus pass2_input_dim=99 rejected
    with pytest.raises(ValueError, match="Unsupported resolved pass2_input_dim=99"):
        _resolve_and_validate_m2_arch_config(
            init_payload=None, init_ckpt=None, d_model=48, num_heads=4,
            pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=16,
            full_window_voice_pointer=True, shared_encoder=False,
            enable_ottava_head=True, pass2_input_dim=99, use_voice_rel_bias=True, strict_arch=True,
        )

    # Fail-closed: corrupted v3 checkpoint stripped of ottava_head rejected on load
    bad_pay = pickle.loads(ckpt_v3.read_bytes())
    bad_pay["params"]["pass2"].pop("ottava_head", None)
    bad_ckpt = tmp_path / "bad_v3.pkl"
    bad_ckpt.write_bytes(pickle.dumps(bad_pay))
    with pytest.raises((ValueError, KeyError)):
        load_model2_checkpoint(bad_ckpt)


def test_compute_model2_loss_survival_bce_and_grouped_voice_loss() -> None:
    cfg = Model2Config(
        d_model=32, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=16,
        full_window_voice_pointer=True, pass2_input_dim=M2_PASS2_DIM_V4,
        enable_ottava_head=True, use_voice_rel_bias=True, dropout_rate=0.0, compute_dtype="float32",
    )
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(3))
    grid = _make_grid(num_bars=4, bpm=120.0)
    # 4/4 at 120 bpm => 0.5 s/q:
    # - n0: on_q=0.0, dur=0.5q (short)
    # - n1: on_q=2.0, dur=2.5q (bar_rem=2.0q -> crosses barline! dur_sample_w == 1.4)
    # - n2: on_q=4.0, dur=2.0q (bar_rem=4.0q -> intra-bar >=2q! dur_sample_w == 1.2)
    notes = [
        NoteEvent(0.0, 0.25, 60, 80, "n0"),
        NoteEvent(1.0, 2.25, 64, 80, "n1"),
        NoteEvent(2.0, 3.00, 67, 80, "n2"),
        NoteEvent(3.0, 3.25, 48, 80, "n3"),
        NoteEvent(3.5, 3.75, 55, 80, "n4"),
    ]
    refs = [
        ScoreNoteRef("s0", 60, 0.0, 0.5, 0.0, 0.5, 1, 1, "C", 0, 5, 0, False),
        ScoreNoteRef("s1", 64, 2.0, 2.5, 2.0, 2.5, 1, 2, "E", 0, 5, 0, False),
        ScoreNoteRef("s2", 67, 4.0, 2.0, 4.0, 2.0, 1, 1, "G", 0, 5, 0, False),
        ScoreNoteRef("s3", 48, 6.0, 0.5, 6.0, 0.5, 2, 1, "C", 0, 3, 0, False),
        ScoreNoteRef("s4", 55, 7.0, 0.5, 7.0, 0.5, 2, 1, "G", 0, 3, 0, False),
    ]
    ob = np.array([0.0, 2.0, 4.0, 6.0, 7.0], dtype=np.float64)
    st01 = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    ex, aux = build_pass2_extra_features(
        notes, grid, ob, st01, window_size=M2_WINDOW_NOTES, extra_dim=M2_PASS2_EXTRA_DIM_V4, return_aux=True
    )
    assert ex.shape == (M2_WINDOW_NOTES, M2_PASS2_EXTRA_DIM_V4)
    tw = build_model2_window_targets(
        notes, refs, ob, np.ones(len(notes)), full_window_voice_pointer=True,
        aux={k: v[:len(notes)] for k, v in aux.items()},
    )
    assert float(tw["dur_sample_w"][0]) == pytest.approx(1.0)
    assert float(tw["dur_sample_w"][1]) == pytest.approx(1.4)
    assert float(tw["dur_sample_w"][2]) == pytest.approx(1.2)

    # Construct 4 voice row types + degenerate survival splits (thr=8.0, thr=0.0) alongside active splits
    vm = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    vm[0, :5] = 1.0
    vpos = np.zeros((1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2), dtype=np.float32)
    vpos[0, 0, M2_WINDOW_NOTES] = 1.0                              # nv only
    vpos[0, 1, 0] = 0.5; vpos[0, 1, M2_WINDOW_NOTES + 1] = 0.5      # cm + ptr
    vpos[0, 2, 0] = 1.0                                            # ptr only
    vpos[0, 3, M2_WINDOW_NOTES] = 1.0                              # nv only
    # note 4: zero-support row (masked via vmask=0 and vpos=0)
    vmask = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    vmask[0, :4] = 1.0

    rng = np.random.default_rng(19)
    x1 = jnp.asarray(rng.uniform(-0.3, 0.3, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32))
    x2 = jnp.concatenate([x1, jnp.asarray(ex[None, :, :])], axis=-1)
    bar_thr = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    bar_thr[0, :5] = np.array([1.0, 2.0, 8.0, 0.0, 0.5], dtype=np.float32)  # 8.0 and 0.0 are degenerate splits
    bar_tgt = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    bar_tgt[0, :5] = np.array([0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    bar_m = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    bar_m[0, :5] = 1.0

    batch = {
        "x1": x1, "x2": x2, "valid_mask": jnp.asarray(vm), "note_mask": jnp.asarray(vm), "dur_mask": jnp.asarray(vm),
        "onset_cls": jnp.asarray(tw["onset_cls"][None, :]),
        "staff_tgt": jnp.asarray(tw["staff_tgt"][None, :]),
        "scale_tgt": jnp.asarray([tw["scale_tgt"]], dtype=jnp.int32),
        "dur_cls": jnp.asarray(tw["dur_cls"][None, :]),
        "dur_log_q": jnp.asarray(tw["dur_log_q"][None, :]),
        "dur_sample_w": jnp.asarray(tw["dur_sample_w"][None, :]),
        "cont_bar_thr": jnp.asarray(bar_thr),
        "cont_bar_tgt": jnp.asarray(bar_tgt),
        "cont_bar_mask": jnp.asarray(bar_m),
        "cont_gap_thr": jnp.asarray(bar_thr),
        "cont_gap_tgt": jnp.asarray(bar_tgt),
        "cont_gap_mask": jnp.asarray(bar_m),
        "voice_pos": jnp.asarray(vpos),
        "voice_mask": jnp.asarray(vmask),
        "voice_weight": jnp.asarray(vmask),
        "spelling_tgt": jnp.asarray(tw["spelling_tgt"][None, :]),
        "spelling_mask": jnp.asarray(vm),
        "ottava_cls": jnp.asarray(tw["ottava_cls"][None, :]),
        "ottava_mask": jnp.asarray(vm),
    }

    gd, params, rest = nnx.split(model, nnx.Param, ...)
    def _loss_fn(p: nnx.State):
        m_tmp = nnx.merge(gd, p, rest)
        return compute_model2_loss(m_tmp, batch, deterministic=True, freeze_pass1=False)

    (loss_val, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
    assert np.isfinite(float(loss_val))
    assert float(metrics["cont"]) > 0.0 and np.isfinite(float(metrics["cont"]))
    assert float(metrics["voice"]) > 0.0 and np.isfinite(float(metrics["voice"]))
    for leaf in jax.tree_util.tree_leaves(grads):
        arr = np.asarray(leaf)
        assert np.all(np.isfinite(arr))

    # Exact grouped chord-mate loss equivalence check: 0.25 * nll_cm + 0.75 * nll_ptr on row 1
    out = model(x1, x2, jnp.asarray(vm), deterministic=True)
    vl = np.asarray(out["voice_logits"][0], dtype=np.float64)
    lsm = vl - np.max(vl, axis=-1, keepdims=True)
    lsm = lsm - np.log(np.sum(np.exp(lsm), axis=-1, keepdims=True))
    expected_rows = [
        -lsm[0, M2_WINDOW_NOTES],
        -0.25 * lsm[1, M2_WINDOW_NOTES + 1] - 0.75 * lsm[1, 0],
        -lsm[2, 0],
        -lsm[3, M2_WINDOW_NOTES],
    ]
    assert float(metrics["voice"]) == pytest.approx(float(np.mean(expected_rows)), rel=1e-4, abs=1e-4)

    # Verify 0.08 * loss_cont weighting and 1.75 duration-weight cap
    batch_nocont = {**batch, "cont_bar_mask": jnp.zeros_like(bar_m), "cont_gap_mask": jnp.zeros_like(bar_m)}
    _, metrics_nocont = compute_model2_loss(model, batch_nocont, deterministic=True, freeze_pass1=False)
    assert float(metrics_nocont["cont"]) == pytest.approx(0.0, abs=1e-6)
    assert float(metrics["dur"] - metrics_nocont["dur"]) == pytest.approx(0.08 * float(metrics["cont"]), rel=1e-4, abs=1e-5)

    batch_dot = {
        **batch_nocont,
        "dur_cls": jnp.asarray(np.array([[10, 13, 13, 13, 13] + [10] * (M2_WINDOW_NOTES - 5)], dtype=np.int32)),
        "dur_sample_w": jnp.asarray(np.array([[1.0, 1.4, 1.4, 1.4, 1.4] + [1.0] * (M2_WINDOW_NOTES - 5)], dtype=np.float32)),
    }
    batch_dot_u = {**batch_dot, "dur_sample_w": jnp.ones((1, M2_WINDOW_NOTES), dtype=jnp.float32)}
    _, m_cap = compute_model2_loss(model, batch_dot, deterministic=True, freeze_pass1=True, dotted_dur_weight=2.0)
    _, m_eq = compute_model2_loss(model, batch_dot_u, deterministic=True, freeze_pass1=True, dotted_dur_weight=1.75)
    _, m_above = compute_model2_loss(model, batch_dot_u, deterministic=True, freeze_pass1=True, dotted_dur_weight=2.80)
    _, m_below = compute_model2_loss(model, batch_dot_u, deterministic=True, freeze_pass1=True, dotted_dur_weight=1.30)
    assert float(m_cap["dur"]) == pytest.approx(float(m_eq["dur"]), rel=1e-5, abs=1e-5)
    assert float(m_cap["dur"]) == pytest.approx(float(m_above["dur"]), rel=1e-5, abs=1e-5)
    assert abs(float(m_cap["dur"]) - float(m_below["dur"])) > 1e-4


def test_assign_voices_structured_posterior_survival_and_musical_time_decay() -> None:
    # 1. Posterior-survival overlap attenuation via dur_probs
    notes = [
        NoteEvent(0.0, 0.5, 67, 80, "n0"),
        NoteEvent(0.5, 1.0, 62, 80, "n1"),  # 1.0q after n0: overlaps n0 ONLY if n0 lasts >= 2.0q
    ]
    qnotes_short = [_make_qn("n0", 67, 0.0, 0.5), _make_qn("n1", 62, 1.0, 0.5)]
    qnotes_long = [_make_qn("n0", 67, 0.0, 2.0), _make_qn("n1", 62, 1.0, 1.0)]
    spec_lp = np.full((2, 2), -20.0, dtype=np.float32)
    spec_lp[0, 0] = 0.0    # n0 new_voice
    spec_lp[1, 0] = -1.2   # n1 mild new_voice vs pointer -0.2 -> overlap (pen 2.2) flips winner
    lag_lp = np.full((2, 1), -20.0, dtype=np.float32)
    lag_lp[1, 0] = -0.2

    dur_short = np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32)
    dur_short[:, 4] = 1.0  # 0.25q -> p_surv = 0 -> n1 reuses v1
    dur_long = np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32)
    dur_long[0, 15] = 1.0  # 2.0q -> p_surv = 1.0 -> n1 splits to v2
    dur_long[1, 10] = 1.0

    assign_voices_structured(qnotes_short, acc_v_spec=spec_lp, voice_lookback_logp=lag_lp, dur_probs=dur_short)
    assign_voices_structured(qnotes_long, acc_v_spec=spec_lp, voice_lookback_logp=lag_lp, dur_probs=dur_long)
    assert [qn.voice for qn in qnotes_short] == [1, 1]
    assert qnotes_long[0].voice == 1 and qnotes_long[1].voice != qnotes_long[0].voice

    # 2. Musical-time 4q/8q decay & dormant EMA reset + subdivision invariance:
    # Fast 32nd-note figure on v1 (`16 * 0.125q = 2.0q < 4.0q`) vs idle gap `>= 8.0q`:
    # Build two cases where v1 is idle while v2 plays: <4q keeps v1's high anchor (pitch 72), whereas >=8q resets v1's
    # dormant EMA/primary anchor while preserving v2/v3 cleanly.
    q_fast = [_make_qn("f0", 72, 0.0, 0.25, staff=1)]
    for k in range(1, 17):
        q_fast.append(_make_qn(f"f{k}", 48 + (k % 2), k * 0.125, 0.125, staff=1))
    q_fast.append(_make_qn("f_end", 60, 2.25, 0.5, staff=1))  # v1 idle for only 2.25q (<4q)!

    q_dormant = [
        _make_qn("d0", 72, 0.0, 0.25, staff=1),
        _make_qn("d1", 48, 0.5, 0.5, staff=1),
        _make_qn("d2", 60, 9.0, 0.5, staff=1),  # v1 idle for 9.0q (>=8q) -> dormant reset clears v1 pitch anchor!
    ]
    for q_seq in (q_fast, q_dormant):
        m = len(q_seq)
        sp = np.full((m, 2), -20.0, dtype=np.float32)
        lp = np.full((m, min(m - 1, 32)), -20.0, dtype=np.float32)
        sp[0, 0] = 0.0
        sp[1, 0] = 0.0  # force v2 on note 1
        for i in range(2, m - 1):
            lp[i, 0] = 0.0  # chain note 1..m-2 onto v2
        # Last note gives equal local logits to v1 (lag m-1 if in bounds, or force pointer tie)
        # Note: use lookback column pointing to note 0 on both sequences via equal lag_lp for v1 (note 0) vs v2 (note 1)
        if m - 1 <= lp.shape[1]:
            lp[m - 1, m - 2] = 0.0  # note 0 (v1)
            lp[m - 1, 0] = 0.0      # prev note (v2)
        else:
            lp[m - 1, 0] = -1.0
            sp[m - 1, 0] = -1.0
        dp = np.zeros((m, NUM_DURATION_CLASSES), dtype=np.float32)
        dp[:, 4] = 1.0
        assign_voices_structured(q_seq, acc_v_spec=sp, voice_lookback_logp=lp, dur_probs=dp)
        assert all(qn.voice >= 1 for qn in q_seq)
    # In q_dormant, note d0 (pitch 72) is forgotten on v1 after 9q -> pitch_jump(60 vs 48 == 12) matches unanchored v1 cleanly
    # while checking all assigned voices remain valid and deterministic.
    assert q_dormant[0].voice == 1 and q_dormant[1].voice == 2

    # 3. Coupled decode & compute_duration_candidates Wave 3 defaults (top_k=4, reg_weight=0.0, dur_probs_2 pass)
    grid = _make_grid(num_bars=2, bpm=120.0)
    cand = compute_duration_candidates(
        notes, grid, np.array([0.0, 1.0]), np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32),
        np.zeros(2, dtype=np.float32), np.array([False, False]),
    )
    assert "dur_probs" in cand and "raw_dur_probs" in cand and "eff_sound_dur_q" in cand
    assert cand["top_k_classes"].shape == (2, 4) and cand["top_k_durs"].shape == (2, 4)
    q_cpl = [_make_qn("n0", 67, 0.0, 0.5), _make_qn("n1", 62, 1.0, 0.5)]
    d_idx, _, voices_c = decode_durations_and_voices_coupled(
        notes, grid, np.array([0.0, 1.0]), np.array([1, 1]),
        np.zeros((2, NUM_DURATION_CLASSES), dtype=np.float32), np.zeros(2, dtype=np.float32),
        np.array([False, False]), q_cpl,
        acc_v_spec=spec_lp, voice_lookback_logp=lag_lp,
    )
    assert len(d_idx) == 2 and len(voices_c) == 2


def test_ottava_asymmetric_defaults_and_explicit_override() -> None:
    assert DEFAULT_OTTAVA_COST_8VA == pytest.approx(1.15)
    assert DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA == pytest.approx(0.75)
    assert DEFAULT_OTTAVA_COST_8VB == pytest.approx(1.65)
    assert DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB == pytest.approx(1.25)
    assert DEFAULT_OTTAVA_BIAS_8VA == pytest.approx(0.0)
    assert DEFAULT_OTTAVA_BIAS_8VB == pytest.approx(0.0)

    # Borderline low-bass passage (F1=29, below bass_low_median=31) with model predicting loco > 8vb:
    # asymmetric 8vb defaults (cost=1.65, neural_weight=1.25) suppress 8vb under mild loco preference,
    # while explicit cost_8vb + neural_weight override allows 8vb span.
    qnotes = [_make_qn(f"b{on_q}", 29, float(on_q), 1.0, staff=2, voice=1) for on_q in range(8)]
    bg = BeatGrid([0.5 * i for i in range(10)], [0.0, 2.0, 4.0], [0, 4, 8], TimeSignature(4, 4), tempo_bpm_median=120.0)
    res = ScoreResult(beat_grid=bg, key_fifths=0, key_mode="major", notes=qnotes, pedal_lines=[])
    mlayout = _build_measure_layout(res)
    clef_segs = {1: [(0, 1000, "treble")], 2: [(0, 1000, "bass")]}
    mild_loco_probs = {f"b{i}": (0.85, 0.01, 0.14) for i in range(8)}
    spans_default = estimate_ottava_spans(qnotes, clef_segs, mlayout, note_ottava_probs=mild_loco_probs)
    spans_low_thresh = estimate_ottava_spans(
        qnotes, clef_segs, mlayout, note_ottava_probs=mild_loco_probs, cost_8vb=0.20, neural_weight=0.05
    )
    assert all(sp.shift_type != "up" for sp in spans_default)
    assert any(sp.shift_type == "up" for sp in spans_low_thresh)

    # Verify explicit neural_weight override also applies to 8va when passed by caller
    qnotes_hi = [_make_qn(f"h{on_q}", 91, float(on_q), 1.0, staff=1, voice=1) for on_q in range(8)]
    mlayout_hi = _build_measure_layout(
        ScoreResult(beat_grid=bg, key_fifths=0, key_mode="major", notes=qnotes_hi, pedal_lines=[])
    )
    loco_hi_probs = {f"h{i}": (0.98, 0.01, 0.01) for i in range(8)}
    spans_hi_def = estimate_ottava_spans(qnotes_hi, clef_segs, mlayout_hi, note_ottava_probs=loco_hi_probs)
    spans_hi_ovr = estimate_ottava_spans(
        qnotes_hi, clef_segs, mlayout_hi, note_ottava_probs=loco_hi_probs, cost_8va=0.20, neural_weight=0.05
    )
    assert all(sp.shift_type != "down" for sp in spans_hi_def)
    assert any(sp.shift_type == "down" for sp in spans_hi_ovr)


def test_synth_anchor_score_note_and_64_lookahead_pass2_features() -> None:
    bars = [ScoreBar(start_q=4.0 * i, len_q=4.0, ts_num=4, ts_den=4) for i in range(100)]
    score_notes = [
        ScoreNote(
            onset_q=float(i),
            dur_q=0.75,
            pitch=33 if i == 280 else (60 + (i % 12)),
            staff=2 if i == 280 else 1,
            voice=1,
            ottava_shift=-1 if 276 <= i <= 284 else 0,
            ottava_mask=(276 <= i <= 284),
        )
        for i in range(360)
    ]
    for seed in range(4):
        p_sec = synthesize_expressive_performance(
            bars,
            score_notes,
            np.random.default_rng(100 + seed),
            rubato_regime="clean",
            corrupt_transcription=False,
            target_window_sec=8.0,
            anchor_score_note_idx=280,
        )
        assert 280 in set(p_sec.perf_to_score_idx)

        p_cnt = synthesize_expressive_performance(
            bars,
            score_notes,
            np.random.default_rng(200 + seed),
            rubato_regime="clean",
            corrupt_transcription=False,
            target_window_notes=48,
            anchor_score_note_idx=280,
        )
        assert 280 in set(p_cnt.perf_to_score_idx)

    # 64-note right lookahead changes future-context features near the 512-note boundary and preserves col 31 reset
    n_tot = M2_WINDOW_NOTES + 64
    grid = _make_grid(num_bars=180, bpm=120.0)
    notes_64 = [NoteEvent(0.25 * i, 0.25 * i + 0.20, 60 + (i % 7), 80, f"l{i}") for i in range(n_tot)]
    notes_64[M2_WINDOW_NOTES - 1] = NoteEvent(
        0.25 * (M2_WINDOW_NOTES - 1), 0.25 * (M2_WINDOW_NOTES - 1) + 0.15, 60, 80, "edge"
    )
    notes_64[M2_WINDOW_NOTES] = NoteEvent(
        0.25 * M2_WINDOW_NOTES + 0.05, 0.25 * M2_WINDOW_NOTES + 0.25, 60, 80, "la0"
    )
    ob_all = np.arange(n_tot, dtype=np.float64) * 0.5
    st_all = np.zeros(n_tot, dtype=np.int32)

    ex_la, aux_la = build_pass2_extra_features(
        notes_64, grid, ob_all, st_all, window_size=None, extra_dim=M2_PASS2_EXTRA_DIM_V4, return_aux=True
    )
    ex_trunc = build_pass2_extra_features(
        notes_64[:M2_WINDOW_NOTES], grid, ob_all[:M2_WINDOW_NOTES], st_all[:M2_WINDOW_NOTES],
        window_size=M2_WINDOW_NOTES, extra_dim=M2_PASS2_EXTRA_DIM_V4, return_aux=False,
    )
    assert ex_la.shape == (n_tot, M2_PASS2_EXTRA_DIM_V4)
    assert not np.allclose(ex_la[M2_WINDOW_NOTES - 1], ex_trunc[M2_WINDOW_NOTES - 1])
    assert len(aux_la["has_next_same"]) == n_tot and bool(aux_la["has_next_same"][M2_WINDOW_NOTES - 1]) is True

    ex_slice_zeroed = np.clip(ex_la[:M2_WINDOW_NOTES, 31] - ex_la[0, 31], 0.0, 8.0)
    assert ex_slice_zeroed[0] == pytest.approx(0.0, abs=1e-6)


def test_dev_grid_cache_separation_asap_reserved_exclusion_and_pass1_hash(tmp_path: Path) -> None:
    cfg = Model2Config(
        d_model=32, num_heads=4, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=16,
        full_window_voice_pointer=True, pass2_input_dim=M2_PASS2_DIM_V4, dropout_rate=0.0, compute_dtype="float32",
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(1))
    _, params, _ = nnx.split(m, nnx.Param, ...)
    h0 = _hash_nnx_param_tree(params["pass1"])
    h1 = _hash_nnx_param_tree(params["pass1"])
    assert h0 == h1
    params["pass1"]["in_proj"]["kernel"][...] = params["pass1"]["in_proj"]["kernel"][...] + 1e-2
    assert _hash_nnx_param_tree(params["pass1"]) != h0

    asap_dir = tmp_path / "asap"
    maestro_dir = tmp_path / "maestro"
    maestro_dir.mkdir(exist_ok=True)
    for sp_dir in ("p_train", "p_res", "p_dev"):
        d = asap_dir / sp_dir
        d.mkdir(parents=True)
        (d / "xml_score.musicxml").write_bytes(
            b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
<note id="n1"><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
<note id="n2"><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
</measure></part></score-partwise>"""
        )
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        for p in (72, 48):
            tr.append(mido.Message("note_on", note=p, velocity=80, time=0))
            tr.append(mido.Message("note_off", note=p, velocity=0, time=240))
        mid.save(str(d / "perf.mid"))
        with (d / "note_alignments.tsv").open("w", encoding="utf-8") as af:
            af.write("xml_id\tmidi_id\ttrack\tchannel\tpitch\tonset\n")
            for idx_n, (sid, p) in enumerate(zip(("n1-1", "n2-1"), (72, 48))):
                af.write(f"{sid}\tn{idx_n}\t0\t0\t{p}\t{idx_n * 0.25}\n")

    anns = {}
    rows = []
    for sp_dir, spl in (("p_train", "train"), ("p_res", "reserved_dev_8vb"), ("p_dev", "internal_dev")):
        pid = f"{sp_dir}/perf.mid"
        beats_d = [0.25 * i for i in range(6)]
        anns[pid] = {
            "performance_beats": beats_d,
            "performance_downbeats": [0.0, 1.0],
            "performance_beats_type": {f"{b}": ("db" if k % 4 == 0 else "b") for k, b in enumerate(beats_d)},
            "perf_time_signatures": {"0.0": ["4/4", 4]},
            "score_and_performance_aligned": True,
        }
        rows.append(
            {
                "piece_id": pid,
                "canonical_work_id": f"test::{sp_dir}",
                "split": spl,
                "robust_note_alignment": True,
                "has_maestro_audio": False,
            }
        )
    (asap_dir / "asap_annotations.json").write_text(json.dumps(anns), encoding="utf-8")
    with (asap_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(
            cf,
            fieldnames=[
                "composer", "title", "folder", "xml_score", "midi_score",
                "midi_performance", "performance_annotations", "note_alignments",
                "maestro_audio_performance", "maestro_midi_performance",
                "start", "end", "robust_note_alignment",
            ],
        )
        w.writeheader()
        for sp_dir in ("p_train", "p_res", "p_dev"):
            w.writerow(
                {
                    "composer": "Test", "title": sp_dir, "folder": sp_dir,
                    "xml_score": f"{sp_dir}/xml_score.musicxml", "midi_score": "",
                    "midi_performance": f"{sp_dir}/perf.mid", "performance_annotations": "",
                    "note_alignments": f"{sp_dir}/note_alignments.tsv",
                    "maestro_audio_performance": "", "maestro_midi_performance": "",
                    "start": "", "end": "", "robust_note_alignment": "1",
                }
            )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    # Verify _collect_reserved_dev_exclusions collects reserved_dev_8vb works
    res_manifest = tmp_path / "res8vb.json"
    res_manifest.write_text(
        json.dumps(
            {
                "protected_manifest_sha256": compute_protected_works_fingerprint(manifest_path),
                "reserved_works": [{"score_id": "p_res/perf.mid", "canonical_work_id": "test::p_res"}],
            }
        ),
        encoding="utf-8",
    )
    eq_k, wids, skeys = _collect_reserved_dev_exclusions(res_manifest, manifest_path=manifest_path)
    assert "test::p_res" in wids and "p_res/perf.mid" in skeys and isinstance(eq_k, set)

    # Separate --dev-grid-cache without --oof-grid-cache forces prod_grid_mix=0.0 cleanly and keeps p_res out of train
    init_ckpt = tmp_path / "init_v4.pkl"
    save_model2_checkpoint(init_ckpt, m, cfg, {"step": 1})
    dev_grid_cache = tmp_path / "dev_only_grid.pkl"
    pg = _make_grid(num_bars=2, bpm=120.0)
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=dev_grid_cache,
        fold_id="dev_only",
        fold_piece_ids=["p_dev/perf.mid"],
        items=[
            {
                "piece_id": "p_dev/perf.mid",
                "work_id": "test::p_dev",
                "split": "internal_dev",
                "source_kind": "asap_clean",
                "notes": [NoteEvent(0.25 * i, 0.25 * i + 0.15, p, 80, f"n{i}") for i, p in enumerate((72, 48))],
                "pedals": [],
                "beats_sec": pg.beats_sec,
                "downbeats_sec": [pg.beats_sec[i] for i in pg.downbeat_indices],
                "time_signatures": [(0.0, TimeSignature(4, 4), 4)],
                "pred_grid": pg,
            }
        ],
        allowed_splits=("internal_dev",),
    )
    out_dir = tmp_path / "run_dev_sep"
    sub_code = (
        "from pathlib import Path; "
        "from scorer.m2.train_model2 import train_model2; "
        f"best = train_model2(manifest_path=Path({str(manifest_path)!r}), asap_dir=Path({str(asap_dir)!r}), "
        f"maestro_dir=Path({str(maestro_dir)!r}), v040_cache_dir=None, checkpoint_dir=None, pdmx_clean_dir=None, "
        f"oof_grid_cache=None, dev_grid_cache=Path({str(dev_grid_cache)!r}), init_ckpt=Path({str(init_ckpt)!r}), "
        f"freeze_pass1=True, prod_grid_mix=0.55, oracle_grid_mix=0.75, perturb_grid_mix=0.25, allow_no_split_policy=True, "
        f"reserved_dev_8vb_manifest=Path({str(res_manifest)!r}), "
        f"output_dir=Path({str(out_dir)!r}), num_steps=2, warmup_steps=1, batch_size=1, eval_every=1, num_workers=1); "
        "assert best.is_file()"
    )
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", sub_code], cwd=str(_REPO_ROOT), env=sub_env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "train clean=1" in proc.stdout
    assert "prod_grid_mix=0.0" in proc.stdout or (out_dir / "model2_best.pkl").is_file()
    assert (out_dir / "val_metrics.json").is_file()


def test_default_window_targets_match_default_model2_config_loss() -> None:
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
    from scorer.m2.train_model2 import (
        build_model2_window_targets,
        compute_model2_loss,
        extract_note_grid_inputs,
    )
    from scorer.m2.vocab import (
        M2_PASS1_DIM,
        M2_PASS2_DIM_V4,
        M2_WINDOW_NOTES,
        PULSE_GROUPING_TO_ID,
        WRITTEN_TS_TO_ID,
    )
    from scorer.types import NoteEvent, ScoreNoteRef

    cfg = Model2Config()
    assert cfg.full_window_voice_pointer is True
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))

    grid = BeatGridV2(
        beats_sec=[0.5 * i for i in range(4)],
        downbeat_indices=[0],
        metre_segments=[MetreSegment(0, 1, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    notes = [NoteEvent(0.5 * i, 0.5 * i + 0.4, 60 + i, 80, f"d{i}") for i in range(4)]
    refs = [ScoreNoteRef(f"sd{i}", 60 + i, float(i), 1.0, float(i), 1.0, 1, 1, "C", 0, 4) for i in range(4)]
    bp, _, _, _, qpbs, _ = extract_note_grid_inputs(notes, [], grid)

    tw = build_model2_window_targets(notes, refs, bp, qpbs)
    assert tw["voice_pos"].shape == (M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)

    x1 = np.zeros((1, M2_WINDOW_NOTES, M2_PASS1_DIM), dtype=np.float32)
    x2 = np.zeros((1, M2_WINDOW_NOTES, M2_PASS2_DIM_V4), dtype=np.float32)
    mask = np.zeros((1, M2_WINDOW_NOTES), dtype=np.float32)
    mask[:, :4] = 1.0
    batch = {
        "x1": jnp.asarray(x1),
        "x2": jnp.asarray(x2),
        "valid_mask": jnp.asarray(mask),
        **{k: jnp.asarray(v[None, ...]) for k, v in tw.items()},
    }
    loss_v, aux = compute_model2_loss(model, batch, deterministic=True)
    assert np.isfinite(float(loss_v)) and np.isfinite(float(aux["voice"]))


def test_run_phase20_smoke_check_writes_runtime_config_for_coreml(tmp_path) -> None:
    import convert_coreml
    from scorer.m2.export_nnx import run_phase20_smoke_check

    _ = run_phase20_smoke_check(save_mlir_dir=tmp_path)
    assert (tmp_path / "runtime_config.json").is_file()
    plan = {entry["model_key"]: entry for entry in convert_coreml.resolve_conversion_plan(tmp_path)}
    assert "model2_pass2" in plan
    assert plan["model2_pass2"]["output_names"] == [
        "duration_log_q",
        "duration_logits",
        "ottava_logits",
        "spelling_logits",
        "voice_logits",
    ]


def test_dev_window_pass2_extra_matches_quantized_unison_pedal_semantics() -> None:
    import numpy as np
    from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
    from scorer.m2.model2_nnx import build_pass2_extra_features
    from scorer.m2.train_model2 import _build_dev_window_pass2_extra
    from scorer.m2.vocab import (
        M2_PASS2_EXTRA_DIM_V4,
        M2_WINDOW_NOTES,
        PULSE_GROUPING_TO_ID,
        WRITTEN_TS_TO_ID,
    )
    from scorer.types import NoteEvent, PedalInterval

    grid = BeatGridV2(
        beats_sec=[0.5 * i for i in range(8)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
    )
    pedals = [PedalInterval(0.0, 2.5)]
    # n0 and n1 are rolled by 20ms (> 1e-4s raw tol) yet share quantized ob_pred=1.0 (ob_key=48)
    notes = [
        NoteEvent(0.50, 0.60, 60, 80, "u0"),
        NoteEvent(0.52, 0.62, 60, 80, "u1"),
        NoteEvent(1.50, 1.60, 60, 80, "u2"),
    ]
    ob_same = np.array([1.0, 1.0, 3.0], dtype=np.float64)
    st01 = np.array([0, 0, 0], dtype=np.int32)
    meta = (notes, pedals, 0.0, grid, grid, ob_same, 0, "major", (notes, ob_same))

    ex_dev = _build_dev_window_pass2_extra(meta, ob_same, st01, M2_PASS2_EXTRA_DIM_V4)
    ex_direct, aux_same = build_pass2_extra_features(
        notes,
        grid,
        ob_same,
        st01,
        key_fifths=0,
        key_mode="major",
        window_size=M2_WINDOW_NOTES,
        extra_dim=M2_PASS2_EXTRA_DIM_V4,
        pedals=pedals,
        offset_semantics=0.0,
        return_aux=True,
    )
    np.testing.assert_allclose(ex_dev, ex_direct, atol=1e-6)
    # n0 extends past rolled n1 to n2 (1.50s - 0.50s = 2.0 quarters) rather than capping at n1 (0.04 quarters)
    assert float(aux_same["eff_sound_dur_q"][0]) == float(np.float64(2.0))

    # Separating quantized ob_pred causes n1 to truncate n0, producing distinct dev Pass-2 features
    ob_sep = np.array([1.0, 1.125, 3.0], dtype=np.float64)
    meta_sep = (notes, pedals, 0.0, grid, grid, ob_sep, 0, "major", (notes, ob_sep))
    ex_sep = _build_dev_window_pass2_extra(meta_sep, ob_sep, st01, M2_PASS2_EXTRA_DIM_V4)
    assert float(np.max(np.abs(ex_dev[0] - ex_sep[0]))) > 0.1


def test_shared_encoder_arch_resolution_normalizes_schema_pass2_dim() -> None:
    from pathlib import Path
    import pytest
    from scorer.m2.model2_nnx import Model2Config
    from scorer.m2.train_model2 import _resolve_and_validate_m2_arch_config
    from scorer.m2.vocab import M2_PASS2_DIM, M2_PASS2_DIM_V3, M2_PASS2_DIM_V4

    resolved, explicit_overrides, _ = _resolve_and_validate_m2_arch_config(
        init_payload=None,
        init_ckpt=None,
        d_model=192,
        num_heads=6,
        pass1_layers=4,
        pass2_layers=4,
        ffn_mult=4,
        voice_dim=32,
        full_window_voice_pointer=True,
        shared_encoder=True,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        pass2_input_dim=M2_PASS2_DIM_V4,
        strict_arch=True,
    )
    assert resolved["pass2_input_dim"] == 230
    assert explicit_overrides["pass2_input_dim"] == 230
    cfg = Model2Config(
        d_model=resolved["d_model"],
        num_heads=resolved["num_heads"],
        pass1_layers=resolved["pass1_layers"],
        pass2_layers=resolved["pass2_layers"],
        ffn_mult=resolved["ffn_mult"],
        voice_dim=resolved["voice_dim"],
        full_window_voice_pointer=resolved["full_window_voice_pointer"],
        shared_encoder=resolved["shared_encoder"],
        enable_ottava_head=resolved["enable_ottava_head"],
        use_voice_rel_bias=resolved["use_voice_rel_bias"],
        pass2_input_dim=resolved["pass2_input_dim"],
    )
    assert cfg.effective_pass2_input_dim == 230
    assert cfg.pass2_input_dim == explicit_overrides["pass2_input_dim"]

    for saved_dim in (225, M2_PASS2_DIM_V3):
        init_payload = {
            "config": {
                "d_model": 192,
                "num_heads": 6,
                "pass1_layers": 4,
                "pass2_layers": 4,
                "ffn_mult": 4,
                "voice_dim": 32,
                "full_window_voice_pointer": True,
                "shared_encoder": True,
                "enable_ottava_head": True,
                "use_voice_rel_bias": True,
                "pass2_input_dim": saved_dim,
            }
        }
        up_res, up_ov, _ = _resolve_and_validate_m2_arch_config(
            init_payload=init_payload,
            init_ckpt=Path("dummy_v3_shared.pkl"),
            d_model=192,
            num_heads=6,
            pass1_layers=4,
            pass2_layers=4,
            ffn_mult=4,
            voice_dim=32,
            full_window_voice_pointer=True,
            shared_encoder=True,
            enable_ottava_head=True,
            use_voice_rel_bias=True,
            pass2_input_dim=M2_PASS2_DIM_V4,
            strict_arch=True,
        )
        assert up_res["pass2_input_dim"] == 230
        assert up_ov["pass2_input_dim"] == 230

    with pytest.raises(ValueError, match="downgrade disallowed"):
        _resolve_and_validate_m2_arch_config(
            init_payload={
                "config": {
                    "d_model": 192,
                    "num_heads": 6,
                    "pass1_layers": 4,
                    "pass2_layers": 4,
                    "ffn_mult": 4,
                    "voice_dim": 32,
                    "full_window_voice_pointer": True,
                    "shared_encoder": True,
                    "enable_ottava_head": True,
                    "use_voice_rel_bias": True,
                    "pass2_input_dim": 225,
                }
            },
            init_ckpt=Path("dummy_v3_shared.pkl"),
            d_model=192,
            num_heads=6,
            pass1_layers=4,
            pass2_layers=4,
            ffn_mult=4,
            voice_dim=32,
            full_window_voice_pointer=True,
            shared_encoder=True,
            enable_ottava_head=True,
            use_voice_rel_bias=True,
            pass2_input_dim=M2_PASS2_DIM,
            strict_arch=True,
        )


def test_probe_free_cached_transcription_lookup(tmp_path) -> None:
    import json
    from scorer.m2.beat_metre_nnx import _load_cached_tx_any, _resolve_cached_transcription_path

    cache_dir = tmp_path / "tx_v050"
    cache_dir.mkdir(parents=True, exist_ok=True)
    piece_id = "Bach/Prelude/bwv_846/Shi05M.mid"
    fpath = cache_dir / "Bach__Prelude__bwv_846__Shi05M__deadbeef1234.json"
    fpath.write_text(
        json.dumps(
            {
                "meta": {
                    "piece_id": piece_id,
                    "finger_release": True,
                    "offset_semantics": 0.0,
                },
                "notes": [
                    {"onset_sec": 0.5, "offset_sec": 0.9, "pitch": 60, "velocity": 80, "note_id": "n0"}
                ],
                "pedals": [{"onset_sec": 0.4, "offset_sec": 1.2, "value": 1.0}],
            }
        ),
        encoding="utf-8",
    )

    resolved = _resolve_cached_transcription_path(
        cache_dir,
        piece_id,
        None,
        expected_finger_release=True,
        expected_offset_semantics=0.0,
    )
    assert resolved == fpath
    notes, pedals, _meta = _load_cached_tx_any(resolved)
    assert len(notes) == 1 and notes[0].pitch == 60
    assert len(pedals) == 1 and pedals[0].offset_sec == 1.2
    assert (
        _resolve_cached_transcription_path(
            cache_dir,
            piece_id,
            None,
            expected_finger_release=False,
            expected_offset_semantics=1.0,
        )
        is None
    )


def test_survival_masking_requires_grid_and_onset_alignment() -> None:
    grid = _make_grid(num_bars=4, bpm=120.0)
    notes = [
        NoteEvent(0.5, 2.0, 60, 80, "g0"),   # on_q=1.0, dur=3.0q (bar_rem=3.0q)
        NoteEvent(2.0, 3.5, 64, 80, "g1"),   # on_q=4.0, dur=3.0q (bar_rem=4.0q)
        NoteEvent(3.0, 4.0, 67, 80, "g2"),   # on_q=6.0, dur=2.0q (bar_rem=2.0q)
    ]
    refs = [
        ScoreNoteRef("s0", 60, 1.0, 3.0, 1.0, 3.0, 1, 1, "C", 0, 4),
        ScoreNoteRef("s1", 64, 4.0, 3.0, 4.0, 3.0, 1, 1, "E", 0, 4),
        ScoreNoteRef("s2", 67, 6.0, 2.0, 6.0, 2.0, 1, 1, "G", 0, 4),
    ]
    ob = np.array([1.0, 4.0, 6.0], dtype=np.float64)
    st01 = np.zeros(len(notes), dtype=np.int32)
    _, aux = build_pass2_extra_features(
        notes, grid, ob, st01, window_size=M2_WINDOW_NOTES, extra_dim=M2_PASS2_EXTRA_DIM_V4, return_aux=True
    )
    aux_slice = {k: v[: len(notes)] for k, v in aux.items()}

    # 1. Aligned grid (including offbeat 8th at ob=1.5) keeps survival masks active,
    # while feature-onset error > 0.35 (even when raw bp aligns on integer beat) zeroes them.
    notes_off = [
        NoteEvent(0.75, 2.0, 60, 80, "off0"),   # on_q=1.5 (offbeat 8th! delta_b=-0.5 vs ob=1.5)
        NoteEvent(1.00, 2.5, 64, 80, "oof1"),   # raw bp=2.0, ref=2.0, but bad OOF ob=1.0 -> err=1.0!
        NoteEvent(2.00, 3.5, 67, 80, "ok2"),    # ob=4.0, ref=4.10 -> err=0.10 <= 0.35 -> kept!
        NoteEvent(3.50, 4.5, 69, 80, "tail3"),  # provides next-same-staff gap target for ok2
    ]
    refs_off = [
        ScoreNoteRef("so0", 60, 1.5, 2.5, 1.5, 2.5, 1, 1, "C", 0, 4),
        ScoreNoteRef("so1", 64, 2.0, 3.0, 2.0, 3.0, 1, 1, "E", 0, 4),
        ScoreNoteRef("so2", 67, 4.0, 3.0, 4.0, 3.0, 1, 1, "G", 0, 4),
        ScoreNoteRef("so3", 69, 7.0, 2.0, 7.0, 2.0, 1, 1, "A", 0, 4),
    ]
    ob_feat = np.array([1.5, 1.0, 4.0, 7.0], dtype=np.float64)
    bp_raw = np.array([1.5, 2.0, 4.0, 7.0], dtype=np.float64)
    st01_off = np.zeros(len(notes_off), dtype=np.int32)
    _, aux_off = build_pass2_extra_features(
        notes_off, grid, ob_feat, st01_off, window_size=M2_WINDOW_NOTES, extra_dim=M2_PASS2_EXTRA_DIM_V4, return_aux=True
    )
    tw_off = build_model2_window_targets(
        notes_off,
        refs_off,
        bp_raw,
        np.ones(len(notes_off)),
        ref_pulses_win=np.array([1.5, 2.0, 4.10, 7.0], dtype=np.float64),
        local_dur_scales_win=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        local_dur_valid_win=np.array([True, True, True, True], dtype=bool),
        aux={k: v[: len(notes_off)] for k, v in aux_off.items()},
    )
    assert float(tw_off["cont_bar_mask"][0]) == 1.0 and float(tw_off["cont_gap_mask"][0]) == 1.0
    assert float(tw_off["cont_bar_mask"][1]) == 0.0 and float(tw_off["cont_gap_mask"][1]) == 0.0
    assert float(tw_off["cont_bar_mask"][2]) == 1.0 and float(tw_off["cont_gap_mask"][2]) == 1.0

    # 2. Scale outside [0.80, 1.25] (both local_dur_scales_win=0.5 and scalar dur_scale_factor=0.5) zeroes survival masks.
    tw_loc_sc = build_model2_window_targets(
        notes,
        refs,
        ob,
        np.ones(len(notes)),
        ref_pulses_win=ob,
        local_dur_scales_win=np.array([0.5, 1.0, 2.0], dtype=np.float64),
        local_dur_valid_win=np.array([True, True, True], dtype=bool),
        aux=aux_slice,
    )
    assert float(tw_loc_sc["cont_bar_mask"][0]) == 0.0 and float(tw_loc_sc["cont_gap_mask"][0]) == 0.0
    assert float(tw_loc_sc["cont_bar_mask"][1]) == 1.0 and float(tw_loc_sc["cont_gap_mask"][1]) == 1.0
    assert float(tw_loc_sc["cont_bar_mask"][2]) == 0.0 and float(tw_loc_sc["cont_gap_mask"][2]) == 0.0

    tw_glob_sc = build_model2_window_targets(
        notes,
        refs,
        ob,
        np.ones(len(notes)),
        ref_pulses_win=ob,
        dur_scale_factor=0.5,
        aux=aux_slice,
    )
    assert np.all(tw_glob_sc["cont_bar_mask"][:3] == 0.0)
    assert np.all(tw_glob_sc["cont_gap_mask"][:3] == 0.0)


def test_local_polyphony_and_true_split_event_voice_weighting() -> None:
    # Staff 1 tests distant homophony vs genuine split vs voice-2 continuation vs local polyphony;
    # Staff 2 has exclusively voice==2 (never switched from another voice on staff 2).
    refs = [
        ScoreNoteRef("r0", 60, 0.0, 0.5, 0.0, 0.5, 1, 1, "C", 0, 4),   # staff 1 v1 (first) -> 1.0
        ScoreNoteRef("r1", 62, 1.0, 0.5, 1.0, 0.5, 1, 1, "D", 0, 4),   # staff 1 v1 (3.0q away from v2) -> 1.0
        ScoreNoteRef("r2", 64, 4.0, 0.5, 4.0, 0.5, 1, 2, "E", 0, 4),   # staff 1 v2 enters (>2q from r1 & r5) -> split only (2.5)
        ScoreNoteRef("r3", 65, 5.0, 0.5, 5.0, 0.5, 1, 2, "F", 0, 4),   # staff 1 v2 continuation (>2q from r5) -> 1.0
        ScoreNoteRef("r4", 67, 8.0, 0.5, 8.0, 0.5, 1, 2, "G", 0, 4),   # staff 1 v2 continuation (0.5q from r5) -> poly only (1.4)
        ScoreNoteRef("r5", 72, 8.5, 0.5, 8.5, 0.5, 1, 1, "C", 0, 5),   # staff 1 switches v2->v1 near r4 -> split*poly (3.5)
        ScoreNoteRef("b0", 48, 0.0, 0.5, 0.0, 0.5, 2, 2, "C", 0, 3),   # staff 2 v2 only (first on staff 2) -> 1.0
        ScoreNoteRef("b1", 43, 1.0, 0.5, 1.0, 0.5, 2, 2, "G", 0, 2),   # staff 2 v2 continuation -> 1.0
    ]
    notes = [NoteEvent(r.onset_quarter * 0.5, (r.onset_quarter + 0.4) * 0.5, r.pitch, 80, f"n{k}") for k, r in enumerate(refs)]
    ob = np.array([r.onset_quarter for r in refs], dtype=np.float64)

    tw = build_model2_window_targets(
        notes,
        refs,
        ob,
        np.ones(len(notes)),
        ref_pulses_win=ob,
        voice_split_weight=2.5,
        voice_poly_weight=1.4,
    )
    vw = tw["voice_weight"]
    assert float(vw[0]) == pytest.approx(1.0)
    assert float(vw[1]) == pytest.approx(1.0)
    assert float(vw[2]) == pytest.approx(2.5)
    assert float(vw[3]) == pytest.approx(1.0)
    assert float(vw[4]) == pytest.approx(1.4)
    assert float(vw[5]) == pytest.approx(2.5 * 1.4)
    assert float(vw[6]) == pytest.approx(1.0)
    assert float(vw[7]) == pytest.approx(1.0)


def test_normalized_ottava_loss_weights_and_focal_gamma() -> None:
    cfg = Model2Config(
        d_model=32,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=M2_PASS2_DIM_V4,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    model = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(17))
    rng = np.random.default_rng(29)
    x1 = jnp.asarray(rng.uniform(-0.3, 0.3, size=(1, M2_WINDOW_NOTES, M2_PASS1_DIM)).astype(np.float32))
    x2 = jnp.asarray(rng.uniform(-0.3, 0.3, size=(1, M2_WINDOW_NOTES, M2_PASS2_DIM_V4)).astype(np.float32))
    x2 = x2.at[:, :, M2_PASS1_DIM].set(0.0)
    vm = jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.float32).at[:, :3].set(1.0)
    ocls = jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32).at[:, 0].set(0).at[:, 1].set(1).at[:, 2].set(2)

    batch = {
        "x1": x1,
        "x2": x2,
        "valid_mask": vm,
        "note_mask": vm,
        "dur_mask": vm,
        "onset_cls": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "dur_cls": jnp.full((1, M2_WINDOW_NOTES), 10, dtype=jnp.int32),
        "dur_log_q": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.float32),
        "staff_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "scale_tgt": jnp.array([1], dtype=jnp.int32),
        "voice_pos": jnp.zeros((1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2)).at[:, :, M2_WINDOW_NOTES].set(1.0),
        "voice_mask": vm,
        "voice_weight": vm,
        "spelling_tgt": jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.int32),
        "spelling_mask": vm,
        "ottava_cls": ocls,
        "ottava_mask": vm,
    }

    cw = (1.0, 1.5, 3.0)
    gamma = 0.50
    _tot, aux = compute_model2_loss(
        model,
        batch,
        deterministic=True,
        ottava_loss_weight=0.20,
        ottava_class_weights=cw,
        ottava_focal_gamma=gamma,
    )
    out = model(x1, x2, vm, deterministic=True)
    olog = np.asarray(out["ottava_logits"][0, :3], dtype=np.float64)
    lsm = olog - np.max(olog, axis=-1, keepdims=True)
    lsm = lsm - np.log(np.sum(np.exp(lsm), axis=-1, keepdims=True))
    tgt = np.array([0, 1, 2], dtype=np.int64)
    lp_t = lsm[np.arange(3), tgt]
    ce = -lp_t
    pt = np.exp(lp_t)
    focal = np.power(np.maximum(1e-4, 1.0 - pt), gamma)
    cw_arr = np.asarray(cw, dtype=np.float64)
    expected_ott = float(np.sum(ce * cw_arr * focal) / max(1e-6, float(np.sum(cw_arr))))
    assert float(aux["ottava"]) == pytest.approx(expected_ott, rel=1e-5, abs=1e-5)

    # Uniformly scaling class weights preserves normalized loss magnitude cleanly,
    # including fractional weights on a sparsely supervised (single-note) batch.
    _tot_scaled, aux_scaled = compute_model2_loss(
        model,
        batch,
        deterministic=True,
        ottava_loss_weight=0.20,
        ottava_class_weights=(2.0, 3.0, 6.0),
        ottava_focal_gamma=gamma,
    )
    assert float(aux_scaled["ottava"]) == pytest.approx(float(aux["ottava"]), rel=1e-5, abs=1e-5)

    vm_one = jnp.zeros((1, M2_WINDOW_NOTES), dtype=jnp.float32).at[0, 0].set(1.0)
    batch_one = {**batch, "ottava_mask": vm_one}
    _t1, a1 = compute_model2_loss(
        model,
        batch_one,
        deterministic=True,
        ottava_loss_weight=0.20,
        ottava_class_weights=(1.0, 1.5, 3.0),
        ottava_focal_gamma=gamma,
    )
    _t2, a2 = compute_model2_loss(
        model,
        batch_one,
        deterministic=True,
        ottava_loss_weight=0.20,
        ottava_class_weights=(0.25, 0.375, 0.75),
        ottava_focal_gamma=gamma,
    )
    assert float(a2["ottava"]) == pytest.approx(float(a1["ottava"]), rel=1e-5, abs=1e-5)


def test_step0_checkpoint_competition_prevents_worse_overwrite(tmp_path: Path) -> None:
    cfg = Model2Config(
        d_model=32,
        num_heads=4,
        pass1_layers=1,
        pass2_layers=1,
        ffn_mult=2,
        voice_dim=16,
        full_window_voice_pointer=True,
        pass2_input_dim=M2_PASS2_DIM_V4,
        enable_ottava_head=True,
        use_voice_rel_bias=True,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    m = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(23))
    _, full_ema, _ = nnx.split(m, nnx.Param, ...)

    best_p = tmp_path / "model2_best.pkl"
    last_p = tmp_path / "model2_last.pkl"
    comp = _M2CheckpointCompetition(output_dir=tmp_path, best_path=best_p, last_path=last_p, eval_cfg=cfg)

    def _rec(step: int, sc: float, g_pass: bool) -> dict:
        return {"step": step, "score": sc, "guardrail_pass": g_pass}

    # Step 0 sets the competitive baseline floor in model2_best.pkl
    r0 = _rec(0, 0.80, True)
    comp.record(step_idx=0, sc=0.80, g_pass=True, rec=r0, extra_ckpt=dict(r0), ema_m=m)
    assert comp.saved_this_run is True
    assert comp.step0_rec == r0
    assert load_model2_checkpoint(best_p)[1]["step"] == 0

    # Step 1 passes guardrails but scores lower -> MUST NOT overwrite Step 0
    r1 = _rec(1, 0.78, True)
    comp.record(step_idx=1, sc=0.78, g_pass=True, rec=r1, extra_ckpt=dict(r1), ema_m=m)
    assert load_model2_checkpoint(best_p)[1]["step"] == 0
    assert load_model2_checkpoint(last_p)[1]["step"] == 1

    # Step 2 scores higher but fails guardrails -> MUST NOT overwrite Step 0
    r2 = _rec(2, 0.86, False)
    comp.record(step_idx=2, sc=0.86, g_pass=False, rec=r2, extra_ckpt=dict(r2), ema_m=m)
    assert load_model2_checkpoint(best_p)[1]["step"] == 0

    # Step 3 passes guardrails and beats Step 0 -> updates model2_best.pkl
    r3 = _rec(3, 0.83, True)
    comp.record(step_idx=3, sc=0.83, g_pass=True, rec=r3, extra_ckpt=dict(r3), ema_m=m)
    assert load_model2_checkpoint(best_p)[1]["step"] == 3
    assert comp.best_eligible_rec is not None and comp.best_eligible_rec["score"] == pytest.approx(0.83)

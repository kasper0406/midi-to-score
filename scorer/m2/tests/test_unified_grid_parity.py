"""Golden parity & provenance tests for unified production BeatGrid inference (`infer_production_beatgrid`)."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import mido
import numpy as np
import pytest
from flax import nnx

import scorer.asap_loader as asap_mod
import scorer.m2.eval_m2 as eval_m2
from scorer.asap_loader import parse_performance_midi
from scorer.m2.beat_metre_nnx import (
    ALIGNMENT_VERSION,
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_V4,
    VALID_OOF_ARTIFACT_KINDS,
    BeatMetreConfig,
    BeatMetreTransformerNNX,
    build_oof_production_grid_cache,
    load_oof_production_grid_cache,
    save_beat_metre_checkpoint,
    validate_oof_production_grid_cache,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, UserOverrideLock
from scorer.m2.eval_m2 import infer_production_beatgrid, score_piece_m2
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.train_model1 import save_nnx_checkpoint
from scorer.m2.train_model2 import save_model2_checkpoint
from scorer.m2.vocab import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_INPUT_DIM_V7,
    M1_STRIDE,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
    ibi_sec_to_soft_target,
)
from scorer.musicxml import validate_musicxml
from scorer.types import NoteEvent, PedalInterval, TimeSignature


def _make_piece_notes_and_truth(
    beat_times: np.ndarray,
    ts_changes: List[Tuple[int, TimeSignature, int]],
    *,
    subdivs: Tuple[float, ...] = (0.0, 0.5),
    prefix: str = "n",
) -> Tuple[List[NoteEvent], List[PedalInterval], List[float], List[float], List[Tuple[float, TimeSignature, int]]]:
    """Synthesize deterministic piano performance notes, pedals, and reference grids."""
    b_list = [float(t) for t in beat_times]
    n_b = len(b_list)
    ts_spans: List[Tuple[int, int, TimeSignature, int]] = []
    for si, (sb, ts_obj, ann_bpb) in enumerate(ts_changes):
        eb = ts_changes[si + 1][0] if si + 1 < len(ts_changes) else n_b
        ts_spans.append((sb, eb, ts_obj, ann_bpb))

    dbs: List[float] = []
    for sb, eb, ts_obj, ann_bpb in ts_spans:
        step = max(1, int(ann_bpb) if ann_bpb > 0 else int(ts_obj.numerator))
        for bi in range(sb, eb, step):
            dbs.append(b_list[bi])

    db_set = {round(d, 6) for d in dbs}
    notes: List[NoteEvent] = []
    pedals: List[PedalInterval] = []
    nid = 0
    for i in range(n_b):
        ibi = (b_list[i + 1] - b_list[i]) if i + 1 < n_b else (b_list[i] - b_list[i - 1])
        t_b = b_list[i]
        is_db = round(t_b, 6) in db_set
        if is_db:
            pedals.append(PedalInterval(t_b, t_b + max(0.15, 0.85 * ibi), 1.0))
        for j, phi in enumerate(subdivs):
            on = t_b + phi * ibi
            off = on + max(0.05, 0.38 * ibi)
            pitch = (43 + (i % 5)) if (j == 0 and is_db) else (60 + ((i + j) % 12))
            vel = 94 if (j == 0 and is_db) else (80 if j == 0 else 68)
            notes.append(NoteEvent(on, off, pitch, vel, f"{prefix}_{nid}"))
            nid += 1

    ts_list = [(b_list[sb], ts_obj, ann_bpb) for sb, _eb, ts_obj, ann_bpb in ts_spans]
    return notes, pedals, b_list, dbs, ts_list


def _assert_grids_bit_identical(a: BeatGridV2, b: BeatGridV2) -> None:
    assert list(a.beats_sec) == list(b.beats_sec)
    assert list(a.downbeat_indices) == list(b.downbeat_indices)
    assert list(a.metre_segments) == list(b.metre_segments)
    assert int(a.pickup_beats) == int(b.pickup_beats)


def _save_tiny_checkpoints(
    tmp_path: Path,
    *,
    with_m2: bool = True,
) -> Tuple[SymbolicBeatTrackerNNX, dict, BeatMetreTransformerNNX, TwoPassNoteRefinerNNX | None, Path, Path, Path | None]:
    m1_cfg = Model1Config(
        input_dim=M1_INPUT_DIM_V7,
        d_model=16,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
        global_tokens=0,
        compute_dtype="float32",
    )
    m1_model = SymbolicBeatTrackerNNX(m1_cfg, rngs=nnx.Rngs(11))
    m1_extra = {
        "train_work_ids": ["work_excluded"],
        "calibration": {
            "event_temp": 1.15,
            "event_bias": [-0.05, 0.15, 0.05],
            "reconciler_config": {
                "huber_weight": 0.45,
                "grouping_weight": 0.75,
                "anchor_tempo": True,
            },
        },
    }
    m1_ckpt = tmp_path / "m1_v7_tiny.pkl"
    save_nnx_checkpoint(m1_ckpt, m1_model, m1_cfg, extra=m1_extra)

    bm_cfg = BeatMetreConfig(
        max_beats=1024,
        feature_dim=BM_FEATURE_DIM_V4,
        d_model=16,
        num_heads=2,
        num_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    bm_model = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(22))
    bm_ckpt = tmp_path / "bm_v4_tiny.pkl"
    save_beat_metre_checkpoint(bm_ckpt, bm_model, bm_cfg, extra={"train_work_ids": ["work_excluded"]})

    m2_model = None
    m2_ckpt = None
    if with_m2:
        m2_cfg = Model2Config(
            d_model=32,
            num_heads=2,
            pass1_layers=1,
            pass2_layers=1,
            ffn_mult=2,
            voice_dim=16,
            full_window_voice_pointer=True,
            dropout_rate=0.0,
            compute_dtype="float32",
        )
        m2_model = TwoPassNoteRefinerNNX(m2_cfg, rngs=nnx.Rngs(33))
        m2_ckpt = tmp_path / "m2_tiny.pkl"
        save_model2_checkpoint(m2_ckpt, m2_model, m2_cfg, extra={"train_work_ids": ["work_excluded"]})

    return m1_model, m1_extra, bm_model, m2_model, m1_ckpt, bm_ckpt, m2_ckpt


def test_unified_grid_parity_across_eval_score_and_oof_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove bit-identical BeatGridV2s across infer_production_beatgrid, score_piece_m2, and OOF cache."""
    m1_model, m1_extra, bm_model, _m2_model, m1_ckpt, bm_ckpt, _ = _save_tiny_checkpoints(
        tmp_path, with_m2=False
    )

    # 1. Leading silence > 3s (4.15s padding onto clean 0.35s start -> first note at 4.5s) + trailing stray pedals
    trim_delta = 4.15
    b_lead_clean = 0.35 + np.arange(32, dtype=np.float64) * 0.5
    n_lead_clean, p_lead_clean, bl_lead_clean, db_lead_clean, ts_lead = _make_piece_notes_and_truth(
        b_lead_clean, [(0, TimeSignature(4, 4), 4)], prefix="lead"
    )
    n_lead = [
        NoteEvent(n.onset_sec + trim_delta, n.offset_sec + trim_delta, n.pitch, n.velocity, n.note_id)
        for n in n_lead_clean
    ]
    p_lead = (
        [PedalInterval(0.4, 1.2, 1.0)]
        + [PedalInterval(p.onset_sec + trim_delta, p.offset_sec + trim_delta, p.value) for p in p_lead_clean]
        + [PedalInterval(35.0, 38.0, 1.0)]
    )
    bl_lead = [t + trim_delta for t in bl_lead_clean]
    db_lead = [t + trim_delta for t in db_lead_clean]
    ts_lead = [(t + trim_delta, ts_obj, bpb) for t, ts_obj, bpb in ts_lead]
    n_lead_unsorted = list(reversed(n_lead))

    # 2. Pickup opening notes preceding the first strong beat + 3.2s leading silence
    b_pu_main = 3.2 + 0.55 + np.arange(28, dtype=np.float64) * 0.5
    n_pu_body, p_pu, bl_pu_body, db_pu, ts_pu = _make_piece_notes_and_truth(
        b_pu_main, [(0, TimeSignature(4, 4), 4)], prefix="pu"
    )
    pu_note = NoteEvent(3.2, 3.48, 67, 62, "pu_opening")
    n_pu = [pu_note] + n_pu_body
    bl_pu = [3.2] + bl_pu_body

    # 3. Multi-TS switch (4/4 -> 3/4 -> 6/8)
    b_multi_list: List[float] = []
    t_cur = 0.25
    for _ in range(16):  # 4 bars of 4/4 (0.5s)
        b_multi_list.append(t_cur)
        t_cur += 0.5
    for _ in range(12):  # 4 bars of 3/4 (0.45s)
        b_multi_list.append(t_cur)
        t_cur += 0.45
    for _ in range(10):  # 5 bars of 6/8 (0.75s)
        b_multi_list.append(t_cur)
        t_cur += 0.75
    b_multi = np.asarray(b_multi_list, dtype=np.float64)
    n_multi, p_multi, bl_multi, db_multi, ts_multi = _make_piece_notes_and_truth(
        b_multi,
        [(0, TimeSignature(4, 4), 4), (16, TimeSignature(3, 4), 3), (28, TimeSignature(6, 8), 2)],
        prefix="multi",
    )

    # 4. Long piece > 1024 beats AND > 30s (1060 beats * 0.22s = 233.2s)
    b_long = 0.25 + np.arange(1060, dtype=np.float64) * 0.22
    n_long, p_long, bl_long, db_long, ts_long = _make_piece_notes_and_truth(
        b_long, [(0, TimeSignature(4, 4), 4)], subdivs=(0.0,), prefix="long"
    )

    pieces = {
        "p_lead": SimpleNamespace(
            piece_id="p_lead",
            duration_sec=float(bl_lead[-1]) + 10.0,  # trailing silence padding in piece metadata
            notes=n_lead_unsorted,
            pedals=p_lead,
            beats_sec=bl_lead,
            downbeats_sec=db_lead,
            beat_types=["b"] * len(bl_lead),
            time_signatures=ts_lead,
        ),
        "p_pickup": SimpleNamespace(
            piece_id="p_pickup",
            duration_sec=float(bl_pu[-1]) + 2.0,
            notes=n_pu,
            pedals=p_pu,
            beats_sec=bl_pu,
            downbeats_sec=db_pu,
            beat_types=["b"] * len(bl_pu),
            time_signatures=ts_pu,
        ),
        "p_multi": SimpleNamespace(
            piece_id="p_multi",
            duration_sec=float(bl_multi[-1]) + 1.0,
            notes=n_multi,
            pedals=p_multi,
            beats_sec=bl_multi,
            downbeats_sec=db_multi,
            beat_types=["b"] * len(bl_multi),
            time_signatures=ts_multi,
        ),
        "p_long": SimpleNamespace(
            piece_id="p_long",
            duration_sec=float(bl_long[-1]) + 1.5,
            notes=n_long,
            pedals=p_long,
            beats_sec=bl_long,
            downbeats_sec=db_long,
            beat_types=["b"] * len(bl_long),
            time_signatures=ts_long,
        ),
    }

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": pid, "canonical_work_id": f"work_{pid}", "split": "internal_dev"}
                    for pid in pieces
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(
        asap_mod,
        "list_asap_entries",
        lambda _a, _m, annotations=None: [SimpleNamespace(piece_id=pid) for pid in pieces],
    )
    monkeypatch.setattr(
        asap_mod,
        "load_asap_piece",
        lambda e, _a, _m, annotations=None, load_score_alignment=False: pieces[e.piece_id],
    )

    oof_path = tmp_path / "oof_dev_prod.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=oof_path,
        fold_id="dev_parity",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        allowed_splits=("internal_dev",),
        items=None,
    )
    loaded_payload = load_oof_production_grid_cache(
        oof_path,
        manifest_path=manifest_path,
        expected_artifact_kind="production_dev_prediction",
        allowed_splits=("internal_dev",),
    )
    oof_by_id = {it["piece_id"]: it for it in loaded_payload["items"]}
    assert set(oof_by_id.keys()) == set(pieces.keys())

    # Verify trimming invariance on p_lead vs its untrimmed clean source (delta = 4.15s)
    g_lead_untrimmed = infer_production_beatgrid(
        n_lead_clean,
        p_lead_clean,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
    )

    for pid, pc in pieces.items():
        g_inf, aux = infer_production_beatgrid(
            pc.notes,
            pc.pedals,
            model1=m1_model,
            model1_extra=m1_extra,
            beat_metre_model=bm_model,
            return_aux=True,
        )
        res_score, g_score = score_piece_m2(
            pc.notes,
            pc.pedals,
            model1=m1_model,
            model1_extra=m1_extra,
            beat_metre_model=bm_model,
            title=pid,
        )
        g_oof = oof_by_id[pid]["pred_grid"]

        _assert_grids_bit_identical(g_inf, g_score)
        _assert_grids_bit_identical(g_inf, g_oof)
        assert list(res_score.beat_grid.beats_sec) == list(g_inf.beats_sec)
        assert list(res_score.beat_grid.downbeat_indices) == list(g_inf.downbeat_indices)
        assert int(res_score.beat_grid.pickup_beats) == int(g_inf.pickup_beats)
        assert res_score.metadata["metre_segments"] == g_inf.measure_time_signatures()

        if pid == "p_lead":
            assert aux["trim_offset_sec"] == pytest.approx(trim_delta, abs=1e-9)
            assert g_inf.beats_sec == pytest.approx([t + trim_delta for t in g_lead_untrimmed.beats_sec], abs=1e-9)
            assert g_inf.downbeat_indices == g_lead_untrimmed.downbeat_indices
            assert g_inf.metre_segments == g_lead_untrimmed.metre_segments
            # Cached OOF m1_preds preserves native trimmed arrays + exact timeline_origin_sec
            m1_cached = oof_by_id[pid]["m1_preds"]
            assert m1_cached is not None
            assert float(m1_cached["timeline_origin_sec"]) == pytest.approx(trim_delta, abs=1e-9)
            assert len(m1_cached["event_probs"]) == len(aux["emissions"]["event_probs"])
            # Reusing cached OOF m1_preds directly in scoring/inference must never double-shift!
            g_reuse_inf = infer_production_beatgrid(
                pc.notes,
                pc.pedals,
                model1=None,
                model1_extra=m1_extra,
                beat_metre_model=bm_model,
                precomputed_emissions=m1_cached,
            )
            res_reuse_sc, g_reuse_sc = score_piece_m2(
                pc.notes,
                pc.pedals,
                model1=None,
                model1_extra=m1_extra,
                beat_metre_model=bm_model,
                precomputed_emissions=m1_cached,
                title="reuse",
            )
            _assert_grids_bit_identical(g_reuse_inf, g_reuse_sc)
            assert res_reuse_sc.metadata["trim_offset_sec"] == pytest.approx(trim_delta, abs=1e-9)
            assert len(g_reuse_inf.beats_sec) >= 2 and min(g_reuse_inf.beats_sec) < 5.5
        if pid == "p_long":
            assert pc.notes[-1].offset_sec > 30.0
            assert len(g_inf.beats_sec) >= 2


def test_long_piece_over_1024_beats_multiwindow_bm_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicitly exercise >1024-beat BeatMetre Hann-window stitching across all 3 paths."""
    m1_model, m1_extra, bm_model, _m2_model, m1_ckpt, bm_ckpt, _ = _save_tiny_checkpoints(
        tmp_path, with_m2=False
    )

    n_beats = 1060
    ibi = 0.22
    b_long = 3.8 + np.arange(n_beats, dtype=np.float64) * ibi  # 3.8s leading silence + 1060 beats
    notes_long, peds_long, bl_long, db_long, ts_long = _make_piece_notes_and_truth(
        b_long,
        [(0, TimeSignature(4, 4), 4), (540, TimeSignature(3, 4), 3)],
        subdivs=(0.0,),
        prefix="l1060",
    )

    def _det_long_m1(_model, x_full, **_kwargs):
        n_f = len(x_full)
        n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
        ev = np.zeros((n_f, 3), dtype=np.float32)
        ev[:, 0], ev[:, 1], ev[:, 2] = 0.985, 0.010, 0.005
        sub = np.zeros((n_f,), dtype=np.float32)
        ibi_p = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
        soft = ibi_sec_to_soft_target(ibi, sigma_bins=0.6)
        for k in range(n_beats):
            t_sec = 0.35 + ibi * k
            f = int(round(t_sec * FRAME_RATE_HZ))
            if 0 <= f < n_f:
                is_db = (k < 540 and k % 4 == 0) or (k >= 540 and (k - 540) % 3 == 0)
                ev[f] = [0.02, 0.08, 0.90] if is_db else [0.04, 0.90, 0.06]
                sub[f] = (t_sec * FRAME_RATE_HZ) - f
                ibi_p[f] = soft
        grp = np.full((n_tok, NUM_PULSE_GROUPINGS), -5.0, dtype=np.float32)
        wts = np.full((n_tok, NUM_WRITTEN_TS), -5.0, dtype=np.float32)
        chg = np.full((n_tok,), 0.01, dtype=np.float32)
        tok_sw = max(0, min(n_tok - 1, int(round((0.35 + 540 * ibi) * FRAME_RATE_HZ / M1_STRIDE))))
        grp[:tok_sw, PULSE_GROUPING_TO_ID["4-sim"]] = 5.0
        grp[tok_sw:, PULSE_GROUPING_TO_ID["3-sim"]] = 5.0
        wts[:tok_sw, WRITTEN_TS_TO_ID["4/4"]] = 5.0
        wts[tok_sw:, WRITTEN_TS_TO_ID["3/4"]] = 5.0
        chg[max(0, tok_sw - 2) : min(n_tok, tok_sw + 3)] = 0.90
        return {
            "event_probs": ev,
            "ibi_probs": ibi_p,
            "subframe": sub,
            "grouping_logits": grp,
            "written_ts_logits": wts,
            "ts_change_probs": chg,
        }

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _det_long_m1)

    piece_obj = SimpleNamespace(
        piece_id="p_long_1060",
        duration_sec=float(bl_long[-1]) + 5.0,
        notes=notes_long,
        pedals=peds_long,
        beats_sec=bl_long,
        downbeats_sec=db_long,
        beat_types=["b"] * len(bl_long),
        time_signatures=ts_long,
    )
    manifest_path = tmp_path / "long_manifest.json"
    manifest_path.write_text(
        json.dumps({"rows": [{"piece_id": "p_long_1060", "canonical_work_id": "w_long", "split": "internal_dev"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(
        asap_mod, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id="p_long_1060")]
    )
    monkeypatch.setattr(
        asap_mod,
        "load_asap_piece",
        lambda _e, _a, _m, annotations=None, load_score_alignment=False: piece_obj,
    )

    oof_path = tmp_path / "long_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=oof_path,
        fold_id="dev_long",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        allowed_splits=("internal_dev",),
        items=None,
    )
    g_oof = load_oof_production_grid_cache(
        oof_path, manifest_path=manifest_path, allowed_splits=("internal_dev",)
    )["items"][0]["pred_grid"]

    g_inf = infer_production_beatgrid(
        notes_long,
        peds_long,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
    )
    _res_sc, g_sc = score_piece_m2(
        notes_long,
        peds_long,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
    )

    assert len(g_inf.beats_sec) > 1024
    _assert_grids_bit_identical(g_inf, g_sc)
    _assert_grids_bit_identical(g_inf, g_oof)


def test_deterministic_pickup_and_multi_ts_trigger_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicitly trigger prepend_opening_beats_for_notes and multi-TS switch across all 3 paths."""
    m1_model, m1_extra, bm_model, _m2_model, m1_ckpt, bm_ckpt, _ = _save_tiny_checkpoints(
        tmp_path, with_m2=False
    )

    # Pickup note at t=4.20s (trimmed -> 0.35s); dense beats start at t=4.70s (trimmed -> 0.85s)
    lead_pad = 3.85
    b_body = 4.70 + np.arange(32, dtype=np.float64) * 0.5
    notes_body, peds_body, bl_body, db_body, ts_body = _make_piece_notes_and_truth(
        b_body,
        [(0, TimeSignature(4, 4), 4), (16, TimeSignature(3, 4), 3)],
        prefix="det",
    )
    notes_all = [NoteEvent(4.20, 4.45, 67, 65, "pickup_0")] + notes_body

    # Deterministic emissions in trimmed coordinates: M1 starts beats at 0.85s (skipping 0.35s pickup!)
    # and switches grouping from 4-sim -> 3-sim with strong ts_change_probs at beat 16.
    def _det_m1(_model, x_full, **_kwargs):
        n_f = len(x_full)
        n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
        ev = np.zeros((n_f, 3), dtype=np.float32)
        ev[:, 0], ev[:, 1], ev[:, 2] = 0.985, 0.010, 0.005
        sub = np.zeros((n_f,), dtype=np.float32)
        ibi_p = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
        soft = ibi_sec_to_soft_target(0.5, sigma_bins=0.6)
        for k in range(32):
            t_sec = 0.85 + 0.5 * k
            f = int(round(t_sec * FRAME_RATE_HZ))
            if 0 <= f < n_f:
                is_db = (k in (0, 4, 8, 12, 16, 19, 22, 25, 28, 31))
                ev[f] = [0.02, 0.08, 0.90] if is_db else [0.04, 0.90, 0.06]
                sub[f] = (t_sec * FRAME_RATE_HZ) - f
                ibi_p[f] = soft
        grp = np.full((n_tok, NUM_PULSE_GROUPINGS), -5.0, dtype=np.float32)
        wts = np.full((n_tok, NUM_WRITTEN_TS), -5.0, dtype=np.float32)
        chg = np.full((n_tok,), 0.01, dtype=np.float32)
        t_sw = 0.85 + 16 * 0.5
        tok_sw = max(0, min(n_tok - 1, int(round(t_sw * FRAME_RATE_HZ / M1_STRIDE))))
        grp[:tok_sw, PULSE_GROUPING_TO_ID["4-sim"]] = 5.0
        grp[tok_sw:, PULSE_GROUPING_TO_ID["3-sim"]] = 5.0
        wts[:tok_sw, WRITTEN_TS_TO_ID["4/4"]] = 5.0
        wts[tok_sw:, WRITTEN_TS_TO_ID["3/4"]] = 5.0
        chg[max(0, tok_sw - 2) : min(n_tok, tok_sw + 3)] = 0.90
        return {
            "event_probs": ev,
            "ibi_probs": ibi_p,
            "subframe": sub,
            "grouping_logits": grp,
            "written_ts_logits": wts,
            "ts_change_probs": chg,
        }

    # Deterministic BeatMetre predictions matching multi-TS 4/4 -> 3/4 + pickup beat at index 0
    def _det_bm(_model, _notes, _pedals, beats_sec, m1_preds=None):
        nb = len(beats_sec)
        db_p = np.full((nb,), 0.02, dtype=np.float32)
        grp_lg = np.full((nb, NUM_PULSE_GROUPINGS), -6.0, dtype=np.float32)
        wts_lg = np.full((nb, NUM_WRITTEN_TS), -6.0, dtype=np.float32)
        # Beat 0 is prepended pickup (trimmed ~0.35s); beat 1 (trimmed ~0.85s) is bar 1 downbeat!
        sw_t = 0.85 + 16 * 0.5
        for bi, bt in enumerate(beats_sec):
            if bt < sw_t - 0.1:
                grp_lg[bi, PULSE_GROUPING_TO_ID["4-sim"]] = 5.0
                wts_lg[bi, WRITTEN_TS_TO_ID["4/4"]] = 5.0
                if bi >= 1 and (bi - 1) % 4 == 0:
                    db_p[bi] = 0.96
            else:
                grp_lg[bi, PULSE_GROUPING_TO_ID["3-sim"]] = 5.0
                wts_lg[bi, WRITTEN_TS_TO_ID["3/4"]] = 5.0
                if (bi - 17) % 3 == 0:
                    db_p[bi] = 0.96
        db_lg = np.log(db_p / (1.0 - db_p)).astype(np.float32)
        grp_e = np.exp(grp_lg - np.max(grp_lg, axis=-1, keepdims=True))
        wts_e = np.exp(wts_lg - np.max(wts_lg, axis=-1, keepdims=True))
        oct_lg = np.tile(np.array([-5.0, 5.0, -5.0], dtype=np.float32), (nb, 1))
        return {
            "downbeat_logits": db_lg,
            "downbeat_probs": db_p,
            "grouping_logits": grp_lg,
            "grouping_probs": (grp_e / np.sum(grp_e, axis=-1, keepdims=True)).astype(np.float32),
            "written_ts_logits": wts_lg,
            "written_ts_probs": (wts_e / np.sum(wts_e, axis=-1, keepdims=True)).astype(np.float32),
            "octave_logits": oct_lg,
            "octave_probs": np.tile(np.array([0.01, 0.98, 0.01], dtype=np.float32), (nb, 1)),
        }

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _det_m1)
    monkeypatch.setattr(eval_m2, "predict_beat_metre", _det_bm)

    piece_obj = SimpleNamespace(
        piece_id="det_multi_pu",
        duration_sec=float(bl_body[-1]) + 2.0,
        notes=notes_all,
        pedals=peds_body,
        beats_sec=[4.20] + bl_body,
        downbeats_sec=db_body,
        beat_types=["b"] * (len(bl_body) + 1),
        time_signatures=ts_body,
    )
    manifest_path = tmp_path / "det_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"rows": [{"piece_id": "det_multi_pu", "canonical_work_id": "w_det", "split": "internal_dev"}]}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(
        asap_mod, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id="det_multi_pu")]
    )
    monkeypatch.setattr(
        asap_mod,
        "load_asap_piece",
        lambda _e, _a, _m, annotations=None, load_score_alignment=False: piece_obj,
    )

    oof_path = tmp_path / "det_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=oof_path,
        fold_id="dev_det",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        allowed_splits=("internal_dev",),
        items=None,
    )
    g_oof = load_oof_production_grid_cache(
        oof_path,
        manifest_path=manifest_path,
        allowed_splits=("internal_dev",),
    )["items"][0]["pred_grid"]

    g_inf, aux = infer_production_beatgrid(
        notes_all,
        peds_body,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
        return_aux=True,
    )
    res_sc, g_sc = score_piece_m2(
        notes_all,
        peds_body,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
    )

    _assert_grids_bit_identical(g_inf, g_sc)
    _assert_grids_bit_identical(g_inf, g_oof)
    assert aux["trim_offset_sec"] == pytest.approx(lead_pad, abs=1e-9)
    assert g_inf.pickup_beats == 1
    assert g_inf.beats_sec[0] == pytest.approx(4.20, abs=0.02)
    assert [s.time_signature.label for s in g_inf.metre_segments] == ["4/4", "3/4"]
    assert res_sc.notes[0].measure == 0


def test_infer_production_beatgrid_aux_reuse_no_duplicate_calls_and_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify aux reuse for interactive rescoring, single-pass M1/BM in score_piece_m2, and top-K M2 parity."""
    m1_model, m1_extra, bm_model, m2_model, m1_ckpt, bm_ckpt, m2_ckpt = _save_tiny_checkpoints(
        tmp_path, with_m2=True
    )
    assert m2_model is not None and m2_ckpt is not None

    beats = 4.0 + np.arange(24, dtype=np.float64) * 0.5
    notes, pedals, bl, dbs, ts_list = _make_piece_notes_and_truth(
        beats, [(0, TimeSignature(4, 4), 4)], prefix="aux"
    )

    m1_calls = {"count": 0}
    bm_calls = {"count": 0}
    real_m1 = eval_m2.predict_piece_model1
    real_bm = eval_m2.predict_beat_metre

    def _spy_m1(*args, **kwargs):
        m1_calls["count"] += 1
        return real_m1(*args, **kwargs)

    def _spy_bm(*args, **kwargs):
        bm_calls["count"] += 1
        return real_bm(*args, **kwargs)

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _spy_m1)
    monkeypatch.setattr(eval_m2, "predict_beat_metre", _spy_bm)

    # 1. score_piece_m2 runs M1 once and BM without duplicate calls
    _res_k1, g_k1 = score_piece_m2(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        model2=None,
        beat_metre_model=bm_model,
        topk_rerank=1,
    )
    assert m1_calls["count"] == 1
    assert bm_calls["count"] in (1, 2)  # 1 when refine keeps beats unchanged (cache hit for final_bm), <=2 otherwise

    # 2. infer_production_beatgrid(return_aux=True) + precomputed_emissions reuse (0 M1 calls!)
    m1_calls["count"] = 0
    bm_calls["count"] = 0
    g_inf, aux = infer_production_beatgrid(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
        return_aux=True,
    )
    assert m1_calls["count"] == 1
    _assert_grids_bit_identical(g_inf, g_k1)
    for req_key in (
        "work_notes",
        "work_pedals",
        "trim_offset_sec",
        "work_locks",
        "emissions",
        "work_grid_v2",
        "bm_cache",
        "final_bm",
        "reconciler_cfg",
    ):
        assert req_key in aux

    m1_calls["count"] = 0
    g_reused = infer_production_beatgrid(
        notes,
        pedals,
        model1=None,
        model1_extra=m1_extra,
        model2=m2_model,
        beat_metre_model=bm_model,
        precomputed_emissions=aux["emissions"],
    )
    # Without Model 2 match against g_inf unless we pass same model2; verify Model 2 path too
    m1_calls["count"] = 0
    g_reused_nom2 = infer_production_beatgrid(
        notes,
        pedals,
        model1=None,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
        precomputed_emissions=aux["emissions"],
    )
    assert m1_calls["count"] == 0
    _assert_grids_bit_identical(g_inf, g_reused_nom2)
    assert len(g_reused.beats_sec) >= 2

    # 3. Interactive rescoring with UserOverrideLock reusing precomputed_emissions
    lock_db = [UserOverrideLock(kind="downbeat", time_sec=beats[5])]
    g_locked = infer_production_beatgrid(
        notes,
        pedals,
        model1=None,
        model1_extra=m1_extra,
        beat_metre_model=bm_model,
        locks=lock_db,
        precomputed_emissions=aux["emissions"],
    )
    assert m1_calls["count"] == 0
    assert any(abs(db - beats[5]) <= 0.05 for db in g_locked.downbeats_sec)
    assert len(g_locked.locks) == 1 and g_locked.locks[0].time_sec == pytest.approx(beats[5])

    # 4. Top-K Model 2 rerank parity across infer_production_beatgrid & build_oof_production_grid_cache
    g_topk_inf = infer_production_beatgrid(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        model2=m2_model,
        beat_metre_model=bm_model,
        topk_rerank=3,
    )
    piece_obj = SimpleNamespace(
        piece_id="p_topk",
        duration_sec=float(bl[-1]) + 1.0,
        notes=notes,
        pedals=pedals,
        beats_sec=bl,
        downbeats_sec=dbs,
        beat_types=["b"] * len(bl),
        time_signatures=ts_list,
    )
    manifest_path = tmp_path / "man_topk.json"
    manifest_path.write_text(
        json.dumps({"rows": [{"piece_id": "p_topk", "canonical_work_id": "w_topk", "split": "internal_dev"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(
        asap_mod, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id="p_topk")]
    )
    monkeypatch.setattr(
        asap_mod,
        "load_asap_piece",
        lambda _e, _a, _m, annotations=None, load_score_alignment=False: piece_obj,
    )
    oof_topk = tmp_path / "oof_topk.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=oof_topk,
        fold_id="dev_topk",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        model2_ckpt=m2_ckpt,
        topk_rerank=3,
        allowed_splits=("internal_dev",),
        items=None,
    )
    g_topk_oof = load_oof_production_grid_cache(
        oof_topk, manifest_path=manifest_path, allowed_splits=("internal_dev",)
    )["items"][0]["pred_grid"]
    _assert_grids_bit_identical(g_topk_inf, g_topk_oof)


def test_oof_artifact_kind_and_split_policy_provenance(tmp_path: Path) -> None:
    """Enforce valid artifact_kind, allowed_artifact_kinds, split-consistency, and split_policy_sha256."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "tr_1", "canonical_work_id": "w_tr", "split": "train"},
                    {"piece_id": "dev_1", "canonical_work_id": "w_dev", "split": "internal_dev"},
                ]
            }
        ),
        encoding="utf-8",
    )
    policy_path = tmp_path / "split_policy.json"
    policy_path.write_text('{"version": 1, "by_work": true}', encoding="utf-8")
    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()

    beats = 0.5 + np.arange(16, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_piece_notes_and_truth(
        beats, [(0, TimeSignature(4, 4), 4)], prefix="ak"
    )
    pg = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=[i for i in range(len(b_list)) if i % 4 == 0],
        metre_segments=[],
        beat_confidences=[0.9] * len(b_list),
    )

    train_item = {
        "piece_id": "tr_1",
        "work_id": "w_tr",
        "split": "train",
        "source_kind": "asap_clean",
        "notes": notes,
        "pedals": pedals,
        "beats_sec": b_list,
        "downbeats_sec": dbs,
        "time_signatures": ts_list,
        "pred_grid": pg,
    }
    dev_item = {
        "piece_id": "dev_1",
        "work_id": "w_dev",
        "split": "internal_dev",
        "source_kind": "asap_clean",
        "notes": notes,
        "pedals": pedals,
        "beats_sec": b_list,
        "downbeats_sec": dbs,
        "time_signatures": ts_list,
        "pred_grid": pg,
    }

    # Default artifact_kind for internal_dev-only is production_dev_prediction
    dev_cache = tmp_path / "dev_default.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=dev_cache,
        fold_id="dev_0",
        fold_piece_ids=["dev_1"],
        items=[dev_item],
        allowed_splits=("internal_dev",),
        split_policy_path=policy_path,
    )
    dev_payload = load_oof_production_grid_cache(
        dev_cache,
        manifest_path=manifest_path,
        expected_artifact_kind="production_dev_prediction",
        allowed_artifact_kinds=("production_dev_prediction",),
        expected_split_policy_sha256=policy_sha,
    )
    assert dev_payload["provenance"]["artifact_kind"] == "production_dev_prediction"
    assert dev_payload["provenance"]["split_policy_sha256"] == policy_sha

    # All 4 explicit artifact_kind tags round-trip cleanly; true_oof over train requires checkpoint OOF evidence
    from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
    from scorer.m2.train_model1 import save_nnx_checkpoint
    from scorer.m2.vocab import M1_INPUT_DIM_V7

    m1_ok = tmp_path / "m1_ev_ok.pkl"
    m1_c = Model1Config(input_dim=M1_INPUT_DIM_V7, d_model=16, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0, global_tokens=0)
    save_nnx_checkpoint(m1_ok, SymbolicBeatTrackerNNX(m1_c, rngs=nnx.Rngs(1)), m1_c, extra={"train_work_ids": ["other_w"]})

    for idx_k, ak in enumerate(VALID_OOF_ARTIFACT_KINDS):
        use_items = [dev_item] if ak == "production_dev_prediction" else [train_item]
        use_splits = ("internal_dev",) if ak == "production_dev_prediction" else ("train",)
        use_pids = ["dev_1"] if ak == "production_dev_prediction" else ["tr_1"]
        cpath = tmp_path / f"cache_{idx_k}.pkl"
        build_oof_production_grid_cache(
            manifest_path=manifest_path,
            output_path=cpath,
            fold_id="fold_ak",
            fold_piece_ids=use_pids,
            model1_ckpt=m1_ok if ak == "true_oof" else None,
            items=use_items,
            allowed_splits=use_splits,
            artifact_kind=ak,
            split_policy_sha256=policy_sha,
        )
        prov = validate_oof_production_grid_cache(
            cpath,
            manifest_path=manifest_path,
            expected_artifact_kind=ak,
            allowed_artifact_kinds=(ak,),
            expected_split_policy_sha256=policy_sha,
        )
        assert prov["artifact_kind"] == ak

    # Vacuous true_oof build/validate over train without checkpoint evidence MUST fail closed
    with pytest.raises(ValueError, match="contributing checkpoint|checkpoint"):
        build_oof_production_grid_cache(
            manifest_path=manifest_path,
            output_path=tmp_path / "vacuous_true_oof.pkl",
            fold_id="fold_ak",
            fold_piece_ids=["tr_1"],
            items=[train_item],
            allowed_splits=("train",),
            artifact_kind="true_oof",
        )
    tampered_no_ev = pickle.loads((tmp_path / "cache_0.pkl").read_bytes())
    tampered_no_ev["provenance"]["checkpoint_oof_evidence"] = {"model1_ckpt": None, "bm_ckpt": None, "model2_ckpt": None}
    with pytest.raises(ValueError, match="missing checkpoint OOF evidence"):
        validate_oof_production_grid_cache(tampered_no_ev, manifest_path=manifest_path)
    tampered_no_ev_no_sha = pickle.loads((tmp_path / "cache_0.pkl").read_bytes())
    tampered_no_ev_no_sha["provenance"]["checkpoint_oof_evidence"] = {"model1_ckpt": None, "bm_ckpt": None, "model2_ckpt": None}
    tampered_no_ev_no_sha["provenance"]["m1_ckpt_file_sha256"] = None
    with pytest.raises(ValueError, match="recognized checkpoint"):
        validate_oof_production_grid_cache(tampered_no_ev_no_sha, manifest_path=manifest_path)

    # Reject valid-looking evidence string when *_ckpt_file_sha256 is missing or invalid hex
    tampered_missing_sha = pickle.loads((tmp_path / "cache_0.pkl").read_bytes())
    tampered_missing_sha["provenance"]["m1_ckpt_file_sha256"] = None
    with pytest.raises(ValueError, match="64-hex|m1_ckpt_file_sha256"):
        validate_oof_production_grid_cache(tampered_missing_sha, manifest_path=manifest_path)

    tampered_bad_sha = pickle.loads((tmp_path / "cache_0.pkl").read_bytes())
    tampered_bad_sha["provenance"]["m1_ckpt_file_sha256"] = "not-a-sha256"
    with pytest.raises(ValueError, match="64-hex|m1_ckpt_file_sha256"):
        validate_oof_production_grid_cache(tampered_bad_sha, manifest_path=manifest_path)

    # Reject unrecognized evidence key names or empty list or unknown checkpoint key
    for bad_ev_map in (
        {"model1_ckpt": ["arbitrary_fake_evidence"], "bm_ckpt": None, "model2_ckpt": None},
        {"model1_ckpt": [], "bm_ckpt": None, "model2_ckpt": None},
        {"model1_ckpt": ["train_work_ids"], "unknown_ckpt": ["train_work_ids"]},
    ):
        tampered_ev = pickle.loads((tmp_path / "cache_0.pkl").read_bytes())
        tampered_ev["provenance"]["checkpoint_oof_evidence"] = bad_ev_map
        with pytest.raises(ValueError, match="unrecognized|empty"):
            validate_oof_production_grid_cache(tampered_ev, manifest_path=manifest_path)

    # Reject spoofed caller _rerank_* / _grid_finalized on prebuilt items AND provenance/item mismatches
    spoof_prebuilt = dict(train_item)
    spoof_prebuilt.update({
        "_grid_finalized": True,
        "_grid_inference_executed": True,
        "_rerank_executed": True,
        "_effective_topk_rerank": 3,
        "_rerank_method": "model2_rerank",
    })
    spoof_cache = tmp_path / "spoof_prebuilt.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=spoof_cache,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ok,
        topk_rerank=3,
        items=[spoof_prebuilt],
        allowed_splits=("train",),
        artifact_kind="true_oof",
    )
    loaded_spoof = load_oof_production_grid_cache(spoof_cache, manifest_path=manifest_path)
    assert loaded_spoof["provenance"]["grid_inference_executed"] is False
    assert loaded_spoof["provenance"]["rerank_executed"] is False
    assert loaded_spoof["provenance"]["effective_topk_rerank"] == 1
    assert loaded_spoof["items"][0]["effective_topk_rerank"] == 1
    assert loaded_spoof["items"][0]["rerank_executed"] is False

    tampered_agg = pickle.loads(spoof_cache.read_bytes())
    tampered_agg["provenance"]["effective_topk_rerank"] = 3
    tampered_agg["provenance"]["rerank_executed"] = True
    with pytest.raises(ValueError, match="mismatches|effective_topk_rerank"):
        validate_oof_production_grid_cache(tampered_agg, manifest_path=manifest_path)

    tampered_item_rr = pickle.loads(spoof_cache.read_bytes())
    tampered_item_rr["items"][0]["rerank_executed"] = True
    tampered_item_rr["items"][0]["effective_topk_rerank"] = 3
    tampered_item_rr["items"][0]["grid_inference_executed"] = True
    with pytest.raises(ValueError, match="mismatches|per-item"):
        validate_oof_production_grid_cache(tampered_item_rr, manifest_path=manifest_path)

    # Reject unknown artifact_kind on build and on load
    with pytest.raises(ValueError, match="Invalid artifact_kind"):
        build_oof_production_grid_cache(
            manifest_path=manifest_path,
            output_path=tmp_path / "bad_ak.pkl",
            fold_piece_ids=["dev_1"],
            items=[dev_item],
            allowed_splits=("internal_dev",),
            artifact_kind="unknown_kind",
        )

    tampered_missing = pickle.loads(dev_cache.read_bytes())
    tampered_missing["provenance"].pop("artifact_kind", None)
    with pytest.raises(ValueError, match="artifact_kind"):
        validate_oof_production_grid_cache(tampered_missing, manifest_path=manifest_path)

    tampered_bad = pickle.loads(dev_cache.read_bytes())
    tampered_bad["provenance"]["artifact_kind"] = "bogus_kind"
    with pytest.raises(ValueError, match="Invalid OOF artifact_kind"):
        validate_oof_production_grid_cache(tampered_bad, manifest_path=manifest_path)

    # Reject allowed_artifact_kinds / expected_artifact_kind / split_policy_sha256 mismatches
    with pytest.raises(ValueError, match="allowed_artifact_kinds"):
        load_oof_production_grid_cache(
            dev_cache, manifest_path=manifest_path, allowed_artifact_kinds=("true_oof",)
        )
    with pytest.raises(ValueError, match="split_policy_sha256"):
        load_oof_production_grid_cache(
            dev_cache, manifest_path=manifest_path, expected_split_policy_sha256="deadbeef"
        )

    # Reject production_dev_prediction containing train split items
    with pytest.raises(ValueError, match="production_dev_prediction"):
        build_oof_production_grid_cache(
            manifest_path=manifest_path,
            output_path=tmp_path / "bad_dev_train.pkl",
            fold_piece_ids=["tr_1"],
            items=[train_item],
            allowed_splits=("train",),
            artifact_kind="production_dev_prediction",
        )

    # Strict boolean oof_membership_verified check (reject truthy string "false")
    true_oof_path = tmp_path / "cache_0.pkl"
    tampered_bool = pickle.loads(true_oof_path.read_bytes())
    tampered_bool["provenance"]["oof_membership_verified"] = "false"
    with pytest.raises(ValueError, match="verified out-of-fold"):
        validate_oof_production_grid_cache(tampered_bool, manifest_path=manifest_path)

    # Default consumers (_apply_oof_cache_to_items and default validate_oof) reject oracle_or_perturbed & frozen_teacher train caches
    from scorer.m2.beat_metre_nnx import _apply_oof_cache_to_items

    for non_oof_cache in (tmp_path / "cache_1.pkl", tmp_path / "cache_3.pkl"):
        with pytest.raises(ValueError, match="true_oof|allowed_artifact_kinds"):
            validate_oof_production_grid_cache(non_oof_cache, manifest_path=manifest_path)
        with pytest.raises(ValueError, match="allowed_artifact_kinds|true_oof"):
            _apply_oof_cache_to_items(
                non_oof_cache,
                manifest_path,
                [{"piece_id": "tr_1", "source_kind": "asap_clean"}],
                [],
            )

    # Explicit opt-in allowed_artifact_kinds permits frozen_teacher_prediction cleanly
    opt_in_res = _apply_oof_cache_to_items(
        tmp_path / "cache_1.pkl",
        manifest_path,
        [{"piece_id": "tr_1", "source_kind": "asap_clean"}],
        [],
        allowed_artifact_kinds=("frozen_teacher_prediction",),
    )
    assert opt_in_res["matched_train"] == 1

    # Partial checkpoint exclusion metadata (M1 verified, M2 missing metadata) must fail for true_oof
    from scorer.m2.beat_metre_nnx import save_beat_metre_checkpoint
    from scorer.m2.train_model2 import Model2Config, TwoPassNoteRefinerNNX, save_model2_checkpoint

    m2_nometa = tmp_path / "m2_no_meta.pkl"
    m2_c = Model2Config(d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, ffn_mult=2, voice_dim=16, full_window_voice_pointer=True, dropout_rate=0.0)
    save_model2_checkpoint(m2_nometa, TwoPassNoteRefinerNNX(m2_c, rngs=nnx.Rngs(2)), m2_c, extra={})

    with pytest.raises(ValueError, match="contributing checkpoint 'model2_ckpt'"):
        build_oof_production_grid_cache(
            manifest_path=manifest_path,
            output_path=tmp_path / "partial_ckpt.pkl",
            fold_piece_ids=["tr_1"],
            model1_ckpt=m1_ok,
            model2_ckpt=m2_nometa,
            items=[train_item],
            allowed_splits=("train",),
            artifact_kind="true_oof",
        )

    # Sibling performance work leakage via train_piece_ids must be rejected across canonical_work_id
    man_sib = tmp_path / "manifest_sib.json"
    man_sib.write_text(
        json.dumps(
            {
                "rows": [
                    {"piece_id": "tr_1", "canonical_work_id": "w_tr", "split": "train"},
                    {"piece_id": "tr_2", "canonical_work_id": "w_tr", "split": "train"},
                ]
            }
        ),
        encoding="utf-8",
    )
    m1_sib = tmp_path / "m1_sib.pkl"
    save_nnx_checkpoint(m1_sib, SymbolicBeatTrackerNNX(m1_c, rngs=nnx.Rngs(3)), m1_c, extra={"train_piece_ids": ["tr_2"]})
    with pytest.raises(ValueError, match="In-sample checkpoint leakage"):
        build_oof_production_grid_cache(
            manifest_path=man_sib,
            output_path=tmp_path / "sib_leak.pkl",
            fold_piece_ids=["tr_1"],
            model1_ckpt=m1_sib,
            items=[train_item],
            allowed_splits=("train",),
            artifact_kind="true_oof",
        )

    # Distinct reranking / backend configs record distinct verifiable provenance + checkpoint SHA validation
    m2_ok = tmp_path / "m2_ev_ok.pkl"
    save_model2_checkpoint(m2_ok, TwoPassNoteRefinerNNX(m2_c, rngs=nnx.Rngs(4)), m2_c, extra={"train_work_ids": ["other_w"]})
    bm_ok = tmp_path / "bm_ev_ok.pkl"
    bm_c = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, d_model=16, num_heads=2, num_layers=1, ffn_mult=2)
    save_beat_metre_checkpoint(bm_ok, BeatMetreTransformerNNX(bm_c, rngs=nnx.Rngs(5)), bm_c, extra={"train_work_ids": ["other_w"]})

    c_prebuilt_skip = tmp_path / "prov_prebuilt_skip.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_prebuilt_skip,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        topk_rerank=3,
        use_rust=True,
        items=[train_item],
        allowed_splits=("train",),
    )
    p_prebuilt = load_oof_production_grid_cache(
        c_prebuilt_skip,
        manifest_path=manifest_path,
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        expected_topk_rerank=1,
    )["provenance"]
    assert p_prebuilt["grid_inference_executed"] is False and p_prebuilt["effective_topk_rerank"] == 1

    n_f_tr = int(round((b_list[-1] + 1.0) * FRAME_RATE_HZ))
    n_t_tr = (n_f_tr + M1_STRIDE - 1) // M1_STRIDE
    em_tr = {
        "event_probs": np.full((n_f_tr, 3), [0.85, 0.10, 0.05], dtype=np.float32),
        "ibi_probs": np.full((n_f_tr, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((n_f_tr,), dtype=np.float32),
        "grouping_logits": np.zeros((n_t_tr, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((n_t_tr, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((n_t_tr,), 0.02, dtype=np.float32),
    }
    for k_b, tb in enumerate(b_list):
        f_b = min(n_f_tr - 1, int(round(tb * FRAME_RATE_HZ)))
        em_tr["event_probs"][f_b] = [0.02, 0.08, 0.90] if (k_b % 4 == 0) else [0.05, 0.90, 0.05]
    train_inf_item = {k: v for k, v in train_item.items() if k != "pred_grid"}
    train_inf_item["m1_preds"] = em_tr

    c_k1 = tmp_path / "prov_k1.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_k1,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        topk_rerank=1,
        use_rust=True,
        items=[train_inf_item],
        allowed_splits=("train",),
    )
    c_k3 = tmp_path / "prov_k3.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_k3,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        topk_rerank=3,
        use_rust=False,
        items=[train_inf_item],
        allowed_splits=("train",),
    )
    p_k1 = load_oof_production_grid_cache(
        c_k1,
        manifest_path=manifest_path,
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        expected_topk_rerank=1,
        expected_use_rust=True,
        reject_ckpt_hash_overrides=True,
    )["provenance"]
    p_k3 = load_oof_production_grid_cache(
        c_k3,
        manifest_path=manifest_path,
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        expected_topk_rerank=3,
        expected_use_rust=False,
        reject_ckpt_hash_overrides=True,
    )["provenance"]
    assert p_k1["grid_inference_executed"] is True and p_k3["grid_inference_executed"] is True
    assert p_k1["effective_topk_rerank"] == 1 and p_k3["effective_topk_rerank"] == 3
    assert p_k1["use_rust"] is True and p_k3["use_rust"] is False
    assert p_k1["m2_ckpt_hash"] == p_k3["m2_ckpt_hash"] != "none"
    with pytest.raises(ValueError, match="expected_topk_rerank|effective_topk_rerank"):
        load_oof_production_grid_cache(c_k1, manifest_path=manifest_path, expected_topk_rerank=3)
    with pytest.raises(ValueError, match="use_rust"):
        load_oof_production_grid_cache(c_k1, manifest_path=manifest_path, expected_use_rust=False)
    with pytest.raises(ValueError, match="m1_ckpt_hash|mismatch"):
        load_oof_production_grid_cache(
            c_k1, manifest_path=manifest_path, model1_ckpt=m1_sib
        )

    # Emissions-only item (notes omitted) still reconciles cleanly via build_oof_production_grid_cache
    n_f = int(round((b_list[-1] + 1.0) * FRAME_RATE_HZ))
    n_t = (n_f + M1_STRIDE - 1) // M1_STRIDE
    ibi_p = np.full((n_f, NUM_IBI_BINS), 0.005, dtype=np.float32)
    ibi_p[:, 20] = 0.76  # 0.625 * 2^((20-24)/12) ~= 0.496 s matching b_list spacing (0.5 s)
    ibi_p /= ibi_p.sum(axis=-1, keepdims=True)
    em_only = {
        "event_probs": np.full((n_f, 3), [0.85, 0.10, 0.05], dtype=np.float32),
        "ibi_probs": ibi_p,
        "subframe": np.zeros((n_f,), dtype=np.float32),
        "grouping_logits": np.zeros((n_t, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((n_t, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((n_t,), 0.02, dtype=np.float32),
    }
    for k_b, tb in enumerate(b_list):
        f_b = min(n_f - 1, int(round(tb * FRAME_RATE_HZ)))
        em_only["event_probs"][f_b] = [0.02, 0.08, 0.90] if (k_b % 4 == 0) else [0.05, 0.90, 0.05]
    em_only_item = {
        "piece_id": "dev_1",
        "work_id": "w_dev",
        "split": "internal_dev",
        "source_kind": "asap_clean",
        "beats_sec": b_list,
        "downbeats_sec": dbs,
        "time_signatures": ts_list,
        "m1_preds": em_only,
    }
    c_em_only = tmp_path / "em_only.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_em_only,
        fold_piece_ids=["dev_1"],
        items=[em_only_item],
        allowed_splits=("internal_dev",),
    )
    loaded_em_only = load_oof_production_grid_cache(
        c_em_only, manifest_path=manifest_path, allowed_splits=("internal_dev",)
    )
    assert len(loaded_em_only["items"][0]["pred_grid"].beats_sec) >= 4

    # Emissions-only item with notes=() & topk_rerank=3 + model2_ckpt must NOT claim rerank executed!
    c_em_only_k3 = tmp_path / "em_only_k3.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_em_only_k3,
        fold_piece_ids=["dev_1"],
        model2_ckpt=m2_ok,
        topk_rerank=3,
        items=[em_only_item],
        allowed_splits=("internal_dev",),
    )
    p_em_k3 = load_oof_production_grid_cache(
        c_em_only_k3, manifest_path=manifest_path, allowed_splits=("internal_dev",)
    )["provenance"]
    assert p_em_k3["grid_inference_executed"] is True
    assert p_em_k3["rerank_executed"] is False
    assert p_em_k3["effective_topk_rerank"] == 1
    assert p_em_k3["effective_topk_rerank_values"] == [1]
    assert p_em_k3["rerank_methods"] == ["none"]
    with pytest.raises(ValueError, match="effective_topk_rerank"):
        load_oof_production_grid_cache(
            c_em_only_k3, manifest_path=manifest_path, allowed_splits=("internal_dev",), expected_topk_rerank=3
        )

    # Mixed cache (1 prebuilt un-reranked item + 1 inferred K=3 item) records truthful per-item & mixed cache provenance
    dev_inf_item = {k: v for k, v in dev_item.items() if k != "pred_grid"}
    dev_inf_item["m1_preds"] = em_tr
    c_mixed = tmp_path / "mixed_k.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_mixed,
        fold_piece_ids=["tr_1", "dev_1"],
        model1_ckpt=m1_ok,
        bm_ckpt=bm_ok,
        model2_ckpt=m2_ok,
        topk_rerank=3,
        use_rust=False,
        items=[train_item, dev_inf_item],
        allowed_splits=("train", "internal_dev"),
    )
    loaded_mixed = load_oof_production_grid_cache(c_mixed, manifest_path=manifest_path)
    pmix = loaded_mixed["provenance"]
    assert pmix["grid_inference_executed"] is True
    assert pmix["all_grids_inferred"] is False
    assert pmix["rerank_executed"] is True
    assert pmix["all_reranked"] is False
    assert pmix["effective_topk_rerank_values"] == [1, 3]
    assert pmix["effective_topk_rerank"] == 1
    assert loaded_mixed["items"][0]["effective_topk_rerank"] == 1
    assert loaded_mixed["items"][0]["rerank_executed"] is False
    assert loaded_mixed["items"][1]["effective_topk_rerank"] == 3
    assert loaded_mixed["items"][1]["rerank_executed"] is True
    with pytest.raises(ValueError, match="effective_topk_rerank"):
        load_oof_production_grid_cache(c_mixed, manifest_path=manifest_path, expected_topk_rerank=3)


def test_score_midi_cli_parity_with_infer_production_beatgrid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify score_midi.py CLI routes cleanly through score_piece_m2 / infer_production_beatgrid."""
    import score_midi

    m1_model, m1_extra, bm_model, m2_model, m1_ckpt, bm_ckpt, m2_ckpt = _save_tiny_checkpoints(
        tmp_path, with_m2=True
    )
    assert m2_model is not None and m2_ckpt is not None

    midi_path = tmp_path / "cli_test.mid"
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM (0.5s/beat)
    # 4.0s leading silence before first note
    first_ticks = 3840
    for i in range(16):
        pitch = 48 if (i % 4 == 0) else (60 + (i % 5))
        tr.append(mido.Message("note_on", note=pitch, velocity=85, time=first_ticks if i == 0 else 240))
        tr.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    mf.save(str(midi_path))

    captured_cli_runs = []
    real_score_piece_m2 = score_midi.score_piece_m2

    def _spy_cli_score(*args, **kwargs):
        res_cli, grid_cli = real_score_piece_m2(*args, **kwargs)
        captured_cli_runs.append((res_cli, grid_cli))
        return res_cli, grid_cli

    monkeypatch.setattr(score_midi, "score_piece_m2", _spy_cli_score)

    out_xml = tmp_path / "cli_test.musicxml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_midi.py",
            str(midi_path),
            "-o",
            str(out_xml),
            "--model1-ckpt",
            str(m1_ckpt),
            "--model2-ckpt",
            str(m2_ckpt),
            "--beat-metre-ckpt",
            str(bm_ckpt),
            "--topk-rerank",
            "1",
        ],
    )
    score_midi.main()
    assert out_xml.is_file()
    assert validate_musicxml(out_xml)["valid"] is True
    assert len(captured_cli_runs) == 1
    res_cli, grid_cli = captured_cli_runs[0]

    notes, pedals = parse_performance_midi(midi_path, use_sustain_extended=False)
    g_ref = infer_production_beatgrid(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        model2=m2_model,
        beat_metre_model=bm_model,
        topk_rerank=1,
    )
    res_ref, g_sc = real_score_piece_m2(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        model2=m2_model,
        beat_metre_model=bm_model,
        topk_rerank=1,
    )
    _assert_grids_bit_identical(g_ref, grid_cli)
    _assert_grids_bit_identical(grid_cli, g_sc)
    assert res_cli.metadata["trim_offset_sec"] == pytest.approx(res_ref.metadata["trim_offset_sec"])
    assert res_ref.metadata["trim_offset_sec"] > 3.0

    # Explicit missing --beat-metre-ckpt (including explicit default pathname when absent) must fail loudly
    default_bm_path = Path(score_midi.__file__).resolve().parent / "checkpoints" / "beat_metre_transformer.pkl"
    for bad_bm_arg in (str(tmp_path / "missing_bm.pkl"), str(default_bm_path)):
        if Path(bad_bm_arg).is_file():
            continue
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "score_midi.py",
                str(midi_path),
                "-o",
                str(out_xml),
                "--model1-ckpt",
                str(m1_ckpt),
                "--model2-ckpt",
                str(m2_ckpt),
                "--beat-metre-ckpt",
                bad_bm_arg,
            ],
        )
        with pytest.raises(FileNotFoundError, match="BeatMetre checkpoint not found"):
            score_midi.main()


def test_model2_negative_lead_effective_grid_parity_and_single_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force Model 2 Pass-1 negative-lead extension and prove parity + single Model 2 call."""
    import scorer.asap_loader as asap_mod
    import scorer.m2.eval_m2 as eval_m2
    import scorer.m2.train_model2 as tm2

    m1_model, m1_extra, bm_model, m2_model, m1_ckpt, bm_ckpt, m2_ckpt = _save_tiny_checkpoints(
        tmp_path, with_m2=True
    )
    assert m2_model is not None and m2_ckpt is not None

    lead_pad = 3.2
    beats = lead_pad + 0.35 + np.arange(16, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_piece_notes_and_truth(
        beats, [(0, TimeSignature(4, 4), 4)], subdivs=(0.0, 0.5), prefix="neglead"
    )

    real_decode_m2 = tm2.decode_piece_with_model2
    decode_calls = {"count": 0}

    def _forced_neg_lead_decode(m2, in_notes, in_peds, in_grid, **kwargs):
        decode_calls["count"] += 1
        # Deterministic Pass-1 negative opening onset -> prepends 1 opening beat cleanly
        orig_decode = tm2.decode_onsets_structured

        def _force_first_neg(ord_notes, b_pos, stitched_on, grid_obj, allow_negative_lead=True):
            ob, ig, oc, bm = orig_decode(
                ord_notes, b_pos, stitched_on, grid_obj, allow_negative_lead=allow_negative_lead
            )
            if allow_negative_lead and len(ob) > 0:
                ob = ob.copy()
                ig = ig.copy()
                ig[0] = False
                ob[0] = -0.5
            return ob, ig, oc, bm

        monkeypatch.setattr(tm2, "decode_onsets_structured", _force_first_neg)
        try:
            return real_decode_m2(m2, in_notes, in_peds, in_grid, **kwargs)
        finally:
            monkeypatch.setattr(tm2, "decode_onsets_structured", orig_decode)

    monkeypatch.setattr(eval_m2, "decode_piece_with_model2", _forced_neg_lead_decode)

    def _det_m1(_model, x_full, **_kwargs):
        n_f = len(x_full)
        n_tok = (n_f + M1_STRIDE - 1) // M1_STRIDE
        ev = np.full((n_f, 3), [0.97, 0.02, 0.01], dtype=np.float32)
        sub = np.zeros((n_f,), dtype=np.float32)
        ibi_p = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)
        soft = ibi_sec_to_soft_target(0.5, sigma_bins=0.5)
        for k in range(len(beats)):
            t_s = 0.35 + 0.5 * k
            f = min(n_f - 1, int(round(t_s * FRAME_RATE_HZ)))
            ev[f] = [0.01, 0.09, 0.90] if (k % 4 == 0) else [0.04, 0.90, 0.06]
            ibi_p[f] = soft
        grp = np.full((n_tok, NUM_PULSE_GROUPINGS), -5.0, dtype=np.float32)
        grp[:, PULSE_GROUPING_TO_ID["4-sim"]] = 5.0
        wts = np.full((n_tok, NUM_WRITTEN_TS), -5.0, dtype=np.float32)
        wts[:, WRITTEN_TS_TO_ID["4/4"]] = 5.0
        return {
            "event_probs": ev,
            "ibi_probs": ibi_p,
            "subframe": sub,
            "grouping_logits": grp,
            "written_ts_logits": wts,
            "ts_change_probs": np.full((n_tok,), 0.01, dtype=np.float32),
            "phase_sc": np.zeros((n_f, 2), dtype=np.float32),
            "subbeat_probs": np.full((n_f,), 0.1, dtype=np.float32),
        }

    monkeypatch.setattr(eval_m2, "predict_piece_model1", _det_m1)
    monkeypatch.setattr(tm2_m1 := __import__("scorer.m2.train_model1", fromlist=["predict_piece_model1"]), "predict_piece_model1", _det_m1)
    assert tm2_m1 is not None

    g_nom2 = infer_production_beatgrid(
        notes, pedals, model1=m1_model, model1_extra=m1_extra, model2=None, beat_metre_model=bm_model
    )
    decode_calls["count"] = 0
    g_inf = infer_production_beatgrid(
        notes, pedals, model1=m1_model, model1_extra=m1_extra, model2=m2_model, beat_metre_model=bm_model
    )
    assert decode_calls["count"] == 1
    assert len(g_inf.beats_sec) == len(g_nom2.beats_sec) + 1  # negative-lead beat was prepended!

    decode_calls["count"] = 0
    res_sc, g_sc = score_piece_m2(
        notes,
        pedals,
        model1=m1_model,
        model1_extra=m1_extra,
        model2=m2_model,
        beat_metre_model=bm_model,
        title="NegLead",
    )
    assert decode_calls["count"] == 1  # score_piece_m2 reuses aux["model2_result"] without re-running M2!
    _assert_grids_bit_identical(g_inf, g_sc)
    assert res_sc.title == "NegLead"

    piece_obj = SimpleNamespace(
        piece_id="p_neg",
        duration_sec=float(b_list[-1]) + 1.0,
        notes=notes,
        pedals=pedals,
        beats_sec=b_list,
        downbeats_sec=dbs,
        beat_types=["b"] * len(b_list),
        time_signatures=ts_list,
    )
    man = tmp_path / "man_neg.json"
    man.write_text(
        json.dumps({"rows": [{"piece_id": "p_neg", "canonical_work_id": "w_neg", "split": "internal_dev"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(asap_mod, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id="p_neg")])
    monkeypatch.setattr(asap_mod, "load_asap_piece", lambda _e, _a, _m, annotations=None, load_score_alignment=False: piece_obj)

    oof_neg = tmp_path / "oof_neg.pkl"
    build_oof_production_grid_cache(
        manifest_path=man,
        output_path=oof_neg,
        fold_id="dev_neg",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        model2_ckpt=m2_ckpt,
        topk_rerank=1,
        allowed_splits=("internal_dev",),
        items=None,
    )
    g_oof = load_oof_production_grid_cache(
        oof_neg, manifest_path=man, allowed_splits=("internal_dev",)
    )["items"][0]["pred_grid"]
    _assert_grids_bit_identical(g_inf, g_oof)


def test_odd_frame_trim_emission_lookup_exactness(tmp_path: Path) -> None:
    """Verify 20ms & 30ms trims preserve exact frame/token features, BM refinement, and _precompute_or_load_m1_cache."""
    from scorer.m2.beat_metre_nnx import (
        BM_FEATURE_DIM_V4,
        _compact_m1_predictions,
        _extract_beat_ts_change_peaks,
        _precompute_or_load_m1_cache,
        extract_beat_sync_features,
        refine_grid_with_beat_metre,
    )

    for trim_off in (0.02, 0.03):
        beats_trim = np.array([trim_off + 0.5 * i for i in range(12)], dtype=np.float64)
        notes_trim, peds_trim, b_trim, db_trim, _ = _make_piece_notes_and_truth(
            beats_trim, [(0, TimeSignature(4, 4), 4)], subdivs=(0.0,), prefix=f"odd_{int(round(trim_off * 1000))}"
        )
        notes_orig = [
            NoteEvent(round(n.onset_sec + trim_off, 12), round(n.offset_sec + trim_off, 12), n.pitch, n.velocity, n.note_id)
            for n in notes_trim
        ]
        peds_orig = [
            PedalInterval(round(p.onset_sec + trim_off, 12), round(p.offset_sec + trim_off, 12), p.value)
            for p in peds_trim
        ]
        b_orig = [round(t + trim_off, 12) for t in b_trim]

        n_f = int(round((beats_trim[-1] + 1.0) * FRAME_RATE_HZ))
        n_t = (n_f + M1_STRIDE - 1) // M1_STRIDE
        rng = np.random.default_rng(7 if trim_off < 0.025 else 19)
        # Strong per-token grouping & written_ts preference (`2/2` strongly favored) so refine_grid_with_beat_metre uses them!
        grp_tok = rng.normal(0.0, 3.0, size=(n_t, NUM_PULSE_GROUPINGS)).astype(np.float32)
        wts_tok = np.full((n_t, NUM_WRITTEN_TS), -3.0, dtype=np.float32)
        wts_tok[:, WRITTEN_TS_TO_ID["4/8"]] = 4.0
        wts_tok += rng.normal(0.0, 0.2, size=(n_t, NUM_WRITTEN_TS)).astype(np.float32)
        chg_tok = np.linspace(0.01, 0.99, n_t, dtype=np.float32)
        em_trim = {
            "event_probs": rng.dirichlet([1.0, 1.0, 1.0], size=n_f).astype(np.float32),
            "grouping_logits": grp_tok,
            "written_ts_logits": wts_tok,
            "ts_change_probs": chg_tok,
            "subbeat_probs": rng.uniform(0.0, 1.0, size=n_f).astype(np.float32),
            "ibi_probs": rng.dirichlet(np.ones(NUM_IBI_BINS), size=n_f).astype(np.float32),
        }

        em_trim_q = _compact_m1_predictions(em_trim, timeline_origin_sec=0.0)
        em_orig_native = _compact_m1_predictions(em_trim, timeline_origin_sec=trim_off)

        feats_trim = extract_beat_sync_features(
            notes_trim, peds_trim, b_trim, m1_preds=em_trim_q, feature_dim=BM_FEATURE_DIM_V4
        )
        feats_orig = extract_beat_sync_features(
            notes_orig, peds_orig, b_orig, m1_preds=em_orig_native, feature_dim=BM_FEATURE_DIM_V4
        )
        np.testing.assert_allclose(feats_orig[:, 32:48], feats_trim[:, 32:48], atol=1e-6, rtol=0.0)
        # Explicit check on grouping (35..44) and written_ts denom buckets (45..47)
        np.testing.assert_allclose(feats_orig[:, 35:45], feats_trim[:, 35:45], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(feats_orig[:, 45:48], feats_trim[:, 45:48], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(feats_orig[:, 90:96], feats_trim[:, 90:96], atol=1e-6, rtol=0.0)

        peaks_trim = _extract_beat_ts_change_peaks(b_trim, em_trim_q)
        peaks_orig = _extract_beat_ts_change_peaks(b_orig, em_orig_native)
        np.testing.assert_allclose(peaks_orig, peaks_trim, atol=1e-6, rtol=0.0)

        n_b = len(b_trim)
        bm_grp = np.full((n_b, NUM_PULSE_GROUPINGS), -3.0, dtype=np.float32)
        bm_grp[:, PULSE_GROUPING_TO_ID["4-sim"]] = 4.0
        bm_dummy = {
            "downbeat_logits": np.array([3.0 if i % 4 == 0 else -3.0 for i in range(n_b)], dtype=np.float32),
            "downbeat_probs": np.array([0.95 if i % 4 == 0 else 0.05 for i in range(n_b)], dtype=np.float32),
            "grouping_logits": bm_grp,
            "written_ts_logits": np.zeros((n_b, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_probs": np.tile(np.array([0.05, 0.90, 0.05], dtype=np.float32), (n_b, 1)),
            "octave_logits": np.tile(np.array([-4.0, 4.0, -4.0], dtype=np.float32), (n_b, 1)),
        }
        g_trim_in = BeatGridV2(beats_sec=b_trim, downbeat_indices=list(range(0, n_b, 4)), metre_segments=[], beat_confidences=[0.9] * n_b)
        g_orig_in = BeatGridV2(beats_sec=b_orig, downbeat_indices=list(range(0, n_b, 4)), metre_segments=[], beat_confidences=[0.9] * n_b)
        g_trim_ref = refine_grid_with_beat_metre(g_trim_in, bm_dummy, m1_preds=em_trim_q, notes=notes_trim)
        g_orig_ref = refine_grid_with_beat_metre(g_orig_in, bm_dummy, m1_preds=em_orig_native, notes=notes_orig)
        assert g_orig_ref.debug.get("beat_metre_refined") == 1.0
        assert g_orig_ref.debug["bm_num_segments"] >= 1
        assert list(g_orig_ref.downbeat_indices) == list(g_trim_ref.downbeat_indices)
        assert list(g_orig_ref.metre_segments) == list(g_trim_ref.metre_segments)
        assert g_orig_ref.metre_segments[0].written_ts_id == WRITTEN_TS_TO_ID["4/8"]
        assert g_orig_ref.debug["bm_dp_score"] == pytest.approx(g_trim_ref.debug["bm_dp_score"], abs=1e-6)

    # Also test _precompute_or_load_m1_cache end-to-end on 20ms & 30ms trims (+ schema_version=3 invalidation)
    _m1_m, _m1_e, _bm_m, _m2_m, m1_ckpt_p, _bm_p, _m2_p = _save_tiny_checkpoints(tmp_path / "m1_sub", with_m2=False)
    sub_items = []
    expected_origins = {}
    for off_ms in (20, 30):
        # lead_margin=0.35 -> first_onset = 0.35 + off_ms/1000 gives exact trim_offset_sec!
        t0 = 0.35 + off_ms / 1000.0
        bts = np.array([t0 + 0.5 * i for i in range(12)], dtype=np.float64)
        nts, pds, _, _, _ = _make_piece_notes_and_truth(bts, [(0, TimeSignature(4, 4), 4)], prefix=f"sub_{off_ms}")
        pid = f"sub_{off_ms}"
        sub_items.append({"piece_id": pid, "source_kind": "asap_clean", "notes": nts, "pedals": pds, "offset_semantics": 0.0})
        expected_origins[pid] = off_ms / 1000.0

    m1_cache_p = tmp_path / "m1_sub_cache.pkl"
    # Seed stale schema_version=3 cache first and confirm invalidation rebuilds schema_version=4 with native timeline_origin_sec
    st = m1_ckpt_p.resolve().stat()
    stale_fp = {"schema_version": 3, "ckpt": str(m1_ckpt_p.resolve()), "mtime": float(st.st_mtime), "size": int(st.st_size)}
    stale_rec = {
        (it["piece_id"], "asap_clean"): {
            "m1_preds": {"event_probs": np.zeros((10, 3), dtype=np.float16), "timeline_origin_sec": np.asarray(0.0)},
            "pred_grid": BeatGridV2([], [], []),
            "input_sig": (len(it["notes"]), round(it["notes"][0].onset_sec, 4), round(it["notes"][-1].onset_sec, 4), len(it["pedals"]), 0.0),
        }
        for it in sub_items
    }
    m1_cache_p.write_bytes(pickle.dumps({"fingerprint": stale_fp, "items": stale_rec}))

    rebuilt = _precompute_or_load_m1_cache(m1_ckpt_p, sub_items, m1_cache_p)
    saved_payload = pickle.loads(m1_cache_p.read_bytes())
    assert saved_payload["fingerprint"]["schema_version"] == 4
    for pid, exp_org in expected_origins.items():
        m1_c = rebuilt[(pid, "asap_clean")]["m1_preds"]
        assert float(np.asarray(m1_c["timeline_origin_sec"])) == pytest.approx(exp_org, abs=1e-9)
        assert "grouping_logits_frame_rate" not in m1_c
        assert "written_ts_logits_frame_rate" not in m1_c


def test_prebuilt_grid_lock_and_double_refine_guards(tmp_path: Path) -> None:
    """Prebuilt pred_grid inside build_oof_production_grid_cache must honor locks and never double-refine."""
    from scorer.m2.beatgrid_v2 import MetreSegment

    _m1_m, _m1_e, bm_model, _m2_m, m1_ckpt, bm_ckpt, _m2_ckpt = _save_tiny_checkpoints(tmp_path, with_m2=False)
    manifest_path = tmp_path / "man_pb.json"
    manifest_path.write_text(
        json.dumps({"rows": [{"piece_id": "tr_1", "canonical_work_id": "w_tr", "split": "train"}]}),
        encoding="utf-8",
    )
    beats = [0.5 * i for i in range(16)]
    dbs = [0, 3, 6, 9, 12]
    notes, pedals, b_list, db_secs, ts_list = _make_piece_notes_and_truth(
        np.asarray(beats, dtype=np.float64), [(0, TimeSignature(3, 4), 3)], prefix="pb"
    )
    seg_3_4 = [MetreSegment(0, len(db_secs), PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0)]

    # 1. Locked prebuilt grid (via item locks AND pg.locks) must NOT be rewritten by bm_ckpt
    pg_locked = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=[i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in db_secs)],
        metre_segments=list(seg_3_4),
        beat_confidences=[0.95] * len(b_list),
        locks=[UserOverrideLock("grouping", 0.0, end_time_sec=b_list[-1], value=PULSE_GROUPING_TO_ID["3-sim"])],
    )
    c_lock = tmp_path / "pb_lock.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_lock,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        items=[{
            "piece_id": "tr_1",
            "work_id": "w_tr",
            "split": "train",
            "source_kind": "asap_clean",
            "notes": notes,
            "pedals": pedals,
            "beats_sec": b_list,
            "downbeats_sec": db_secs,
            "time_signatures": ts_list,
            "pred_grid": pg_locked,
            "locks": [UserOverrideLock("written_ts", 0.0, end_time_sec=b_list[-1], value=WRITTEN_TS_TO_ID["3/4"])],
        }],
        allowed_splits=("train",),
    )
    pg_out_lock = load_oof_production_grid_cache(c_lock, manifest_path=manifest_path)["items"][0]["pred_grid"]
    _assert_grids_bit_identical(pg_locked, pg_out_lock)
    assert "beat_metre_refined" not in pg_out_lock.debug

    # 2. Already beat_metre_refined prebuilt grid (no locks) must NOT be double-refined
    pg_done = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=[i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in db_secs)],
        metre_segments=list(seg_3_4),
        beat_confidences=[0.95] * len(b_list),
        debug={"beat_metre_refined": 1.0, "bm_dp_score": 12.345, "bm_num_segments": 1.0},
    )
    c_done = tmp_path / "pb_done.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_done,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        items=[{
            "piece_id": "tr_1",
            "work_id": "w_tr",
            "split": "train",
            "source_kind": "asap_clean",
            "notes": notes,
            "pedals": pedals,
            "beats_sec": b_list,
            "downbeats_sec": db_secs,
            "time_signatures": ts_list,
            "pred_grid": pg_done,
        }],
        allowed_splits=("train",),
    )
    pg_out_done = load_oof_production_grid_cache(c_done, manifest_path=manifest_path)["items"][0]["pred_grid"]
    _assert_grids_bit_identical(pg_done, pg_out_done)
    assert pg_out_done.debug["bm_dp_score"] == 12.345

    # 3. Legacy refined markers (`bm_dp_score` + `bm_num_segments` only) & `written_ts_*` hypotheses are also preserved
    pg_hyp = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=[i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in db_secs)],
        metre_segments=list(seg_3_4),
        beat_confidences=[0.95] * len(b_list),
        debug={"hypothesis_kind": "written_ts_double"},
    )
    c_hyp = tmp_path / "pb_hyp.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_hyp,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        items=[{
            "piece_id": "tr_1",
            "work_id": "w_tr",
            "split": "train",
            "source_kind": "asap_clean",
            "notes": notes,
            "pedals": pedals,
            "beats_sec": b_list,
            "downbeats_sec": db_secs,
            "time_signatures": ts_list,
            "pred_grid": pg_hyp,
        }],
        allowed_splits=("train",),
    )
    pg_out_hyp = load_oof_production_grid_cache(c_hyp, manifest_path=manifest_path)["items"][0]["pred_grid"]
    _assert_grids_bit_identical(pg_hyp, pg_out_hyp)

    # 4. Emissions-only branch (`pg=None`) forwards item locks into infer_production_beatgrid
    n_f = int(round((b_list[-1] + 1.0) * FRAME_RATE_HZ))
    n_t = (n_f + M1_STRIDE - 1) // M1_STRIDE
    em_pb = {
        "event_probs": np.full((n_f, 3), [0.85, 0.10, 0.05], dtype=np.float32),
        "ibi_probs": np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((n_f,), dtype=np.float32),
        "grouping_logits": np.zeros((n_t, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((n_t, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((n_t,), 0.02, dtype=np.float32),
    }
    for k_b, tb in enumerate(b_list):
        f_b = min(n_f - 1, int(round(tb * FRAME_RATE_HZ)))
        em_pb["event_probs"][f_b] = [0.02, 0.08, 0.90] if (k_b % 3 == 0) else [0.05, 0.90, 0.05]
    c_em_lk = tmp_path / "pb_em_lk.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_path,
        output_path=c_em_lk,
        fold_piece_ids=["tr_1"],
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        items=[{
            "piece_id": "tr_1",
            "work_id": "w_tr",
            "split": "train",
            "source_kind": "asap_clean",
            "notes": notes,
            "pedals": pedals,
            "beats_sec": b_list,
            "downbeats_sec": db_secs,
            "time_signatures": ts_list,
            "m1_preds": em_pb,
            "locks": [UserOverrideLock("written_ts", 0.0, end_time_sec=b_list[-1], value=WRITTEN_TS_TO_ID["3/8"])],
        }],
        allowed_splits=("train",),
    )
    pg_em_lk = load_oof_production_grid_cache(c_em_lk, manifest_path=manifest_path)["items"][0]["pred_grid"]
    assert pg_em_lk.metre_segments[0].written_ts_id == WRITTEN_TS_TO_ID["3/8"]


def test_short_piece_fallback_respects_and_validates_locks(tmp_path: Path) -> None:
    """Short-piece fallback (<20 emission frames) must respect feasible locks and reject infeasible locks."""
    _m1_model, m1_extra, _, _, _, _, _ = _save_tiny_checkpoints(tmp_path, with_m2=False)
    origin_sec = 0.05
    short_notes = [
        NoteEvent(origin_sec + 0.0, origin_sec + 0.15, 60, 80, "s0"),
        NoteEvent(origin_sec + 0.25, origin_sec + 0.35, 64, 80, "s1"),
    ]
    n_f = 12  # Strictly < 20 frames -> triggers reconciler empty return -> short-piece fallback!
    n_t = (n_f + M1_STRIDE - 1) // M1_STRIDE
    em_short = {
        "event_probs": np.full((n_f, 3), [0.85, 0.10, 0.05], dtype=np.float32),
        "ibi_probs": np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((n_f,), dtype=np.float32),
        "grouping_logits": np.zeros((n_t, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((n_t, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((n_t,), 0.02, dtype=np.float32),
        "timeline_origin_sec": np.asarray(origin_sec, dtype=np.float64),
    }
    locks_ok = [
        UserOverrideLock("downbeat", origin_sec + 0.62),
        UserOverrideLock("beat", origin_sec + 0.27),
        UserOverrideLock("grouping", origin_sec + 0.0, end_time_sec=origin_sec + 5.0, value=PULSE_GROUPING_TO_ID["3-sim"]),
        UserOverrideLock("written_ts", origin_sec + 0.0, end_time_sec=origin_sec + 5.0, value=WRITTEN_TS_TO_ID["3/4"]),
        UserOverrideLock("tempo_scale", origin_sec + 0.0, end_time_sec=origin_sec + 5.0, value=2.0),
    ]
    g_fb, aux_fb = infer_production_beatgrid(
        short_notes,
        [],
        model1=None,
        model1_extra=m1_extra,
        precomputed_emissions=em_short,
        locks=locks_ok,
        use_rust=False,
        trim_silence=False,
        return_aux=True,
    )
    assert len(aux_fb["emissions"]["event_probs"]) == 12 < 20
    assert any(abs(b - (origin_sec + 0.27)) < 1e-6 for b in g_fb.beats_sec)
    db_times = [g_fb.beats_sec[i] for i in g_fb.downbeat_indices]
    assert any(abs(t - (origin_sec + 0.62)) < 1e-6 for t in db_times)
    assert g_fb.metre_segments[0].pulse_grouping_id == PULSE_GROUPING_TO_ID["3-sim"]
    assert g_fb.metre_segments[0].written_ts_id == WRITTEN_TS_TO_ID["3/4"]

    # Empty-notes + topk_rerank=3 + model2 present must also report effective_topk_rerank=1 (rerank_executed=False)
    m1_m, m1_e, _, m2_m, _, _, _ = _save_tiny_checkpoints(tmp_path / "m2_empty_notes", with_m2=True)
    em_only_40 = {
        "event_probs": np.full((40, 3), [0.85, 0.10, 0.05], dtype=np.float32),
        "ibi_probs": np.full((40, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
        "subframe": np.zeros((40,), dtype=np.float32),
        "grouping_logits": np.zeros((20, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((20, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.full((20,), 0.02, dtype=np.float32),
    }
    _g_en, aux_en = infer_production_beatgrid(
        [],
        [],
        model1=None,
        model1_extra=m1_e,
        model2=m2_m,
        topk_rerank=3,
        precomputed_emissions=em_only_40,
        use_rust=False,
        return_aux=True,
    )
    assert aux_en["requested_topk_rerank"] == 3
    assert aux_en["effective_topk_rerank"] == 1
    assert aux_en["rerank_executed"] is False
    assert aux_en["rerank_method"] == "none"

    # Infeasible conflicting locks (incompatible grouping + written_ts, and tight <80ms beat/downbeat locks)
    with pytest.raises(ValueError, match="Incompatible overlapping"):
        infer_production_beatgrid(
            short_notes,
            [],
            model1=None,
            model1_extra=m1_extra,
            precomputed_emissions=em_short,
            locks=[
                UserOverrideLock("grouping", origin_sec, end_time_sec=origin_sec + 5.0, value=PULSE_GROUPING_TO_ID["3-sim"]),
                UserOverrideLock("written_ts", origin_sec, end_time_sec=origin_sec + 5.0, value=WRITTEN_TS_TO_ID["4/4"]),
            ],
            use_rust=False,
            trim_silence=False,
        )
    with pytest.raises(ValueError, match="Infeasible beat/downbeat locks"):
        infer_production_beatgrid(
            short_notes,
            [],
            model1=None,
            model1_extra=m1_extra,
            precomputed_emissions=em_short,
            locks=[
                UserOverrideLock("downbeat", origin_sec + 0.10),
                UserOverrideLock("beat", origin_sec + 0.14),
            ],
            use_rust=False,
            trim_silence=False,
        )

    # 1. Feasible subdivision between two locked downbeats (0.0s & 0.6s under 3-sim -> [0.0, 0.2, 0.4, 0.6])
    g_sub, _ = infer_production_beatgrid(
        short_notes,
        [],
        model1=None,
        model1_extra=m1_extra,
        precomputed_emissions=em_short,
        locks=[
            UserOverrideLock("downbeat", origin_sec + 0.0),
            UserOverrideLock("downbeat", origin_sec + 0.6),
            UserOverrideLock("grouping", origin_sec, end_time_sec=origin_sec + 5.0, value=PULSE_GROUPING_TO_ID["3-sim"]),
        ],
        use_rust=False,
        trim_silence=False,
        return_aux=True,
    )
    first4 = [round(b - origin_sec, 6) for b in g_sub.beats_sec[:4]]
    assert first4 == [0.0, 0.2, 0.4, 0.6]
    assert g_sub.downbeat_indices[:2] == [0, 3]

    # Too-tight locked downbeats (0.0s & 0.15s under 3-sim -> 50ms < 80ms step) still reject
    with pytest.raises(ValueError, match="Infeasible downbeat/metre locks"):
        infer_production_beatgrid(
            short_notes,
            [],
            model1=None,
            model1_extra=m1_extra,
            precomputed_emissions=em_short,
            locks=[
                UserOverrideLock("downbeat", origin_sec + 0.0),
                UserOverrideLock("downbeat", origin_sec + 0.15),
                UserOverrideLock("grouping", origin_sec, end_time_sec=origin_sec + 5.0, value=PULSE_GROUPING_TO_ID["3-sim"]),
            ],
            use_rust=False,
            trim_silence=False,
        )

    # 2. Mid-bar written_ts interval intersection ([0.25, 0.90) affects bar 0 [0.0, 1.5), NOT bar 1)
    long_span_short_notes = [
        NoteEvent(origin_sec + 0.0, origin_sec + 0.2, 60, 80, "ls0"),
        NoteEvent(origin_sec + 2.5, origin_sec + 3.0, 64, 80, "ls1"),
    ]
    g_iv = infer_production_beatgrid(
        long_span_short_notes,
        [],
        model1=None,
        model1_extra=m1_extra,
        precomputed_emissions=em_short,
        locks=[
            UserOverrideLock("written_ts", origin_sec + 0.25, end_time_sec=origin_sec + 0.90, value=WRITTEN_TS_TO_ID["3/8"]),
        ],
        use_rust=False,
        trim_silence=False,
    )
    assert g_iv.metre_segments[0].written_ts_id == WRITTEN_TS_TO_ID["3/8"]
    assert len(g_iv.metre_segments) >= 2
    assert g_iv.metre_segments[-1].written_ts_id == WRITTEN_TS_TO_ID["4/4"]

    # 3. Scoped tempo_scale lock applies strictly to overlapping beats in [1.0, 2.5), keeping 0.5s outside
    g_ts = infer_production_beatgrid(
        long_span_short_notes,
        [],
        model1=None,
        model1_extra=m1_extra,
        precomputed_emissions=em_short,
        locks=[
            UserOverrideLock("tempo_scale", origin_sec + 1.0, end_time_sec=origin_sec + 2.5, value=2.0),
        ],
        use_rust=False,
        trim_silence=False,
    )
    rel_beats = [round(b - origin_sec, 6) for b in g_ts.beats_sec]
    assert rel_beats[:4] == [0.0, 0.5, 1.0, 1.25]
    assert 2.5 in rel_beats and 3.0 in rel_beats
    # Beat steps inside [1.0, 2.5) are 0.25s while beats outside are 0.5s
    ibis_map = {(rel_beats[i], rel_beats[i + 1]): round(rel_beats[i + 1] - rel_beats[i], 6) for i in range(len(rel_beats) - 1)}
    assert ibis_map[(0.0, 0.5)] == 0.5
    assert ibis_map[(1.0, 1.25)] == 0.25
    assert ibis_map[(2.5, 3.0)] == 0.5


def test_precomputed_emissions_pedal_tail_clip_parity() -> None:
    """Verify live inference and precomputed_emissions replay apply identical pedal tail clipping at origin=0 and >0."""
    from scorer.m2.eval_m2 import _shift_events_by_origin
    from scorer.silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence

    for lead_pad, tail_m in ((0.0, 0.3), (4.15, 0.25)):
        notes = [NoteEvent(lead_pad + 0.1, lead_pad + 0.2, 60, 80, "n0")]
        pedals = [
            PedalInterval(0.05, 0.15, 1.0),
            PedalInterval(lead_pad + 0.1, 8.0, 1.0),
        ]
        ord_n = sorted(sanitize_note_events(notes), key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        ord_p = sorted(sanitize_pedal_intervals(pedals), key=lambda p: (p.onset_sec, p.offset_sec))
        t_n, t_p, d_off = trim_performance_silence(ord_n, ord_p, tail_margin_sec=tail_m)
        r_n, r_p = _shift_events_by_origin(ord_n, ord_p, d_off, tail_margin_sec=tail_m)
        assert r_n == t_n
        assert r_p == t_p

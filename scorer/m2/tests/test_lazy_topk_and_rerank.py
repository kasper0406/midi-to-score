"""Tests for Wave 1 lazy gated top-K generation, reranker fixes, JIT hoisting, and CPU fast paths."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import scorer.m2.eval_m2 as eval_m2_mod
import scorer.m2.reconciler as reconciler_mod
from scorer.m2.beat_metre_nnx import (
    extract_beat_sync_features,
    score_candidate_grid_with_beat_metre,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.eval_m2 import infer_production_beatgrid
from scorer.m2.m2_decode import (
    assign_voices_structured,
    compute_duration_candidates,
    decode_durations_and_voices_coupled,
    refine_durations_by_voice_lane,
)
from scorer.m2.model2_nnx import Model2Config, TwoPassNoteRefinerNNX
from scorer.m2.reconciler import (
    FRAME_RATE_HZ,
    ReconcilerConfig,
    reconcile_beats_topk,
    score_beatgrid_under_emissions,
)
from scorer.m2.rerank import (
    BatchedModel2GridScorer,
    RerankConfig,
    make_model2_scorer_fn,
    rerank_beatgrids_with_model2,
)
from scorer.m2.vocab import (
    IBI_BIN_CENTERS_SEC,
    M1_STRIDE,
    NUM_DURATION_CLASSES,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
    ibi_sec_to_bin,
)
from scorer.silence import restore_score_timestamps
from scorer.types import NoteEvent, PedalInterval, QuantizedNote, ScoreResult


def _build_emissions(
    *,
    duration_sec: float = 24.0,
    ibi_sec: float = 0.5,
    grouping_id: int = PULSE_GROUPING_TO_ID["4-sim"],
    written_ts_id: int = WRITTEN_TS_TO_ID["4/4"],
    runner_up_written_ts_id: Optional[int] = None,
    written_ts_margin: float = 10.0,
    runner_up_grouping_id: Optional[int] = None,
    grouping_margin: float = 10.0,
    octave_mass: float = 0.0,
    clear_phase: bool = True,
) -> Dict[str, np.ndarray]:
    n_f = int(round(duration_sec * FRAME_RATE_HZ)) + 1
    n_t = max(1, (n_f + M1_STRIDE - 1) // M1_STRIDE)

    ev = np.full((n_f, 3), [0.94, 0.05, 0.01], dtype=np.float32)
    f_b = 0
    step_f = max(1, int(round(ibi_sec * FRAME_RATE_HZ)))
    bpb = 3 if grouping_id == PULSE_GROUPING_TO_ID["3-sim"] else 4
    k = 0
    while f_b < n_f:
        if clear_phase:
            is_db = (k % bpb) == 0
            ev[f_b] = [0.02, 0.13, 0.85] if is_db else [0.05, 0.90, 0.05]
            if f_b + 1 < n_f:
                ev[f_b + 1] = ev[f_b]
        else:
            # Ambiguous half-beat / beat parity across all beat frames
            ev[f_b] = [0.05, 0.50, 0.45]
            half_f = f_b + step_f // 2
            if half_f < n_f:
                ev[half_f] = [0.05, 0.50, 0.45]
        f_b += step_f
        k += 1

    # Sharp or bimodal IBI distribution
    dist = np.abs(np.log2(np.maximum(1e-4, IBI_BIN_CENTERS_SEC) / ibi_sec))
    raw_ibi = np.exp(-0.5 * (dist / 0.06) ** 2)
    raw_ibi /= np.sum(raw_ibi)
    if octave_mass > 0.0:
        dist_2x = np.abs(np.log2(np.maximum(1e-4, IBI_BIN_CENTERS_SEC) / (2.0 * ibi_sec)))
        oct_ibi = np.exp(-0.5 * (dist_2x / 0.06) ** 2)
        oct_ibi /= np.sum(oct_ibi)
        raw_ibi = (1.0 - octave_mass) * raw_ibi + octave_mass * oct_ibi
    ibi_probs = np.repeat(raw_ibi[None, :].astype(np.float32), n_f, axis=0)

    subbeat = np.full((n_f,), 0.05, dtype=np.float32)
    subframe = np.zeros((n_f,), dtype=np.float32)
    if not clear_phase:
        # Mirror sparse/ambiguous opening: alternating strong/moderate pulses across beat & half-beat for first 5s
        for f_a in range(0, min(n_f, int(5.0 * FRAME_RATE_HZ)), step_f):
            ev[f_a] = [0.54, 0.36, 0.10]
            half_f = f_a + step_f // 2
            if half_f < n_f:
                ev[half_f] = [0.55, 0.35, 0.10]
                subbeat[half_f] = 0.55

    grp_logits = np.full((n_t, NUM_PULSE_GROUPINGS), -6.0, dtype=np.float32)
    grp_logits[:, grouping_id] = 4.0
    if runner_up_grouping_id is not None:
        grp_logits[:, runner_up_grouping_id] = 4.0 - float(grouping_margin)

    wts_logits = np.full((n_t, NUM_WRITTEN_TS), -6.0, dtype=np.float32)
    wts_logits[:, written_ts_id] = 4.0
    if runner_up_written_ts_id is not None:
        wts_logits[:, runner_up_written_ts_id] = 4.0 - float(written_ts_margin)
    ts_chg = np.full((n_f,), 0.01, dtype=np.float32)

    return {
        "event_probs": ev,
        "ibi_probs": ibi_probs,
        "subframe": subframe,
        "subbeat_probs": subbeat,
        "grouping_logits": grp_logits,
        "written_ts_logits": wts_logits,
        "ts_change_probs": ts_chg,
    }


def _make_grid(
    n_beats: int = 16,
    *,
    ibi: float = 0.5,
    ts_label: str = "4/4",
    grouping_label: str = "4-sim",
    qpb: float = 1.0,
    dp_score: float = 10.0,
    hyp_kind: str = "primary",
) -> BeatGridV2:
    beats = [ibi * i for i in range(n_beats)]
    bpb = 3 if grouping_label == "3-sim" else (2 if grouping_label == "2-sim" else 4)
    dbs = list(range(0, n_beats, bpb))
    return BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=[
            MetreSegment(
                0,
                max(1, len(dbs)),
                PULSE_GROUPING_TO_ID[grouping_label],
                WRITTEN_TS_TO_ID[ts_label],
                qpb,
            )
        ],
        tempo_bpm_median=60.0 / ibi,
        debug={"hypothesis_kind": hyp_kind, "comparable_dp_score": float(dp_score)},
    )


def test_reconcile_beats_topk_lazy_gating_and_zero_dp_written_ts_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: List[str] = []
    primary_calls: List[int] = []
    orig_primary = reconciler_mod.reconcile_beats_semi_markov
    orig_run = reconciler_mod._run_reconcile_candidate

    def _spy_primary(*args, **kwargs):
        primary_calls.append(len(args))
        return orig_primary(*args, **kwargs)

    def _spy_run(
        emissions,
        base_locks,
        cand_locks,
        cand_cfg,
        hypothesis_kind,
        ibi_prior,
        use_rust,
        *,
        score_config=None,
    ):
        calls.append(str(hypothesis_kind))
        return orig_run(
            emissions,
            base_locks,
            cand_locks,
            cand_cfg,
            hypothesis_kind,
            ibi_prior,
            use_rust,
            score_config=score_config,
        )

    monkeypatch.setattr(reconciler_mod, "reconcile_beats_semi_markov", _spy_primary)
    monkeypatch.setattr(reconciler_mod, "_run_reconcile_candidate", _spy_run)

    # 1. Unambiguous 4/4 emissions: k=1 runs 1 primary DP + 0 extra DPs and returns [primary];
    #    k=4 runs 0 extra octave/grouping DPs while emitting zero-DP written_ts_* siblings first!
    em_clear = _build_emissions(
        duration_sec=24.0,
        ibi_sec=0.5,
        grouping_id=PULSE_GROUPING_TO_ID["4-sim"],
        written_ts_id=WRITTEN_TS_TO_ID["4/4"],
        runner_up_written_ts_id=WRITTEN_TS_TO_ID["4/2"],
        written_ts_margin=1.8,
        octave_mass=0.0,
        clear_phase=True,
    )
    notes_clear = [NoteEvent(0.5 * i, 0.5 * i + 0.3, 60 + (i % 7), 70, f"n_{i}") for i in range(44)]
    cfg = ReconcilerConfig()

    calls.clear()
    primary_calls.clear()
    out_k1 = reconcile_beats_topk(em_clear, notes=notes_clear, k=1, config=cfg, use_rust=False)
    assert len(out_k1) == 1
    assert len(primary_calls) == 1
    assert calls == []

    calls.clear()
    primary_calls.clear()
    out_clear_k4 = reconcile_beats_topk(em_clear, notes=notes_clear, k=4, config=cfg, use_rust=False)
    assert len(primary_calls) == 1
    assert calls == [], f"Unambiguous emissions should NOT run extra octave/grouping DPs, got {calls}"
    kinds_clear = [str(g.debug.get("hypothesis_kind", "")) for g in out_clear_k4]
    assert kinds_clear[0] == "primary"
    assert any(k.startswith("written_ts_") for k in kinds_clear[1:])

    # 2. Ambiguous opening + octave + grouping:
    #    - At k=2 with ambiguous opening, slot 1 is zero-DP opening_phase_half_shift and runs 0 extra DPs!
    #    - At k=3, stops lazily as soon as 3 distinct candidates are built without exhausting all octave/grouping DPs.
    #    - With gate_by_ambiguity=False at k=3, still respects lazy early stop once k=3 is filled.
    em_ambig = _build_emissions(
        duration_sec=24.0,
        ibi_sec=0.5,
        grouping_id=PULSE_GROUPING_TO_ID["4-sim"],
        written_ts_id=WRITTEN_TS_TO_ID["4/4"],
        runner_up_grouping_id=PULSE_GROUPING_TO_ID["2-sim"],
        grouping_margin=0.8,
        octave_mass=0.15,
        clear_phase=False,
    )
    notes_ambig = [NoteEvent(1.0 + 0.5 * i, 1.0 + 0.5 * i + 0.25, 60 + (i % 4), 72, f"a_{i}") for i in range(40)]

    calls.clear()
    out_amb_k2 = reconcile_beats_topk(em_ambig, notes=notes_ambig, k=2, config=cfg, use_rust=False)
    assert len(out_amb_k2) == 2
    assert out_amb_k2[1].debug.get("hypothesis_kind") == "opening_phase_half_shift"
    assert calls == ["opening_phase_half_shift"], f"Expected lazy stop before octave/grouping DPs at k=2, got {calls}"

    calls.clear()
    out_amb_k3 = reconcile_beats_topk(em_ambig, notes=notes_ambig, k=3, config=cfg, use_rust=False)
    assert len(out_amb_k3) == 3
    assert len(calls) <= 2

    calls.clear()
    out_unbuf = reconcile_beats_topk(
        em_ambig,
        notes=notes_ambig,
        k=3,
        config=cfg,
        use_rust=False,
        gate_by_ambiguity=False,
    )
    assert len(out_unbuf) == 3
    assert len(calls) <= 2


def test_eval_m2_k1_skip_comparable_dp_refresh_and_post_bm_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    em = _build_emissions(duration_sec=16.0, ibi_sec=0.5, clear_phase=True)
    notes = [NoteEvent(0.5 * i, 0.5 * i + 0.25, 60 + (i % 6), 68, f"n_{i}") for i in range(32)]
    pedals: List[PedalInterval] = []

    g_a = _make_grid(n_beats=24, ibi=0.5, ts_label="4/4", grouping_label="4-sim", qpb=1.0, dp_score=10.0, hyp_kind="primary")
    g_b = BeatGridV2(
        beats_sec=[0.5 * i for i in range(1, 25)],
        downbeat_indices=[3, 7, 11, 15, 19, 23],
        metre_segments=[
            MetreSegment(0, 6, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["2/2"], 2.0)
        ],
        tempo_bpm_median=120.0,
        debug={"hypothesis_kind": "written_ts_2/2", "comparable_dp_score": -888.0},
    )
    g_c = _make_grid(n_beats=24, ibi=0.5, ts_label="2/4", grouping_label="2-sim", qpb=1.0, dp_score=8.0, hyp_kind="opening_phase_half_shift")

    # Refined grid produced by mock BM: g_a and g_c collide post-BM (keeping g_a due to higher DP score!),
    # while g_b remains distinct and has beats modified so comparable_dp_score MUST be refreshed!
    g_refined_shared = _make_grid(
        n_beats=25,
        ibi=0.49,
        ts_label="4/4",
        grouping_label="4-sim",
        qpb=1.0,
        dp_score=-999.0,
        hyp_kind="refined_shared",
    )
    g_refined_other = _make_grid(
        n_beats=25,
        ibi=0.51,
        ts_label="2/2",
        grouping_label="4-sim",
        qpb=2.0,
        dp_score=-999.0,
        hyp_kind="refined_other",
    )

    bm_score_calls = 0
    m2_scorer_builds = 0
    seen_rerank_cands: List[int] = []

    def _fake_topk(*_args, k=4, **_kwargs):
        return [copy.deepcopy(g_a)] if k <= 1 else [copy.deepcopy(g_a), copy.deepcopy(g_b), copy.deepcopy(g_c)]

    def _fake_refine(cand_grid, *_args, **_kwargs):
        kind = str(cand_grid.debug.get("hypothesis_kind", ""))
        dp_v = float(cand_grid.debug.get("comparable_dp_score", 0.0))
        if kind == "written_ts_2/2":
            out = copy.deepcopy(g_refined_other)
        else:
            out = copy.deepcopy(g_refined_shared)
        out.debug["hypothesis_kind"] = kind
        out.debug["comparable_dp_score"] = dp_v
        return out

    def _fake_bm_score(*_args, **_kwargs):
        nonlocal bm_score_calls
        bm_score_calls += 1
        return 1.25

    class _FakeM2Scorer:
        def score_batch(self, _windows, cands, window_weights=None):
            del window_weights
            return [(0.20 + 0.05 * i, 0.0, 0.0, (0.05, 0.90, 0.05)) for i in range(len(cands))]

        def __call__(self, _notes, _pedals, _grid):
            return (0.20, 0.0, 0.0, (0.05, 0.90, 0.05))

    def _fake_make_scorer(*_args, **_kwargs):
        nonlocal m2_scorer_builds
        m2_scorer_builds += 1
        return _FakeM2Scorer()

    orig_rerank = eval_m2_mod.rerank_beatgrids_with_model2

    def _spy_rerank(n_in, p_in, cands_in, scorer_in, **kw):
        seen_rerank_cands.append(len(cands_in))
        return orig_rerank(n_in, p_in, cands_in, scorer_in, **kw)

    def _fake_predict_bm(_bm_model, _notes, _pedals, beats_sec, *_args, **_kwargs):
        n_b = len(beats_sec)
        return {
            "downbeat_probs": np.full((n_b,), 0.5, dtype=np.float32),
            "octave_probs": np.full((n_b, 3), [0.05, 0.90, 0.05], dtype=np.float32),
            "grouping_logits": np.zeros((n_b, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((n_b, NUM_WRITTEN_TS), dtype=np.float32),
        }

    def _fake_decode_m2(_m2, _notes, _peds, grid_in, *_args, **_kwargs):
        return (
            ScoreResult(
                beat_grid=grid_in.to_legacy_beat_grid(),
                key_fifths=0,
                key_mode="major",
                notes=[],
                pedal_lines=[],
            ),
            grid_in,
        )

    monkeypatch.setattr(eval_m2_mod, "reconcile_beats_topk", _fake_topk)
    monkeypatch.setattr(eval_m2_mod, "predict_beat_metre", _fake_predict_bm)
    monkeypatch.setattr(eval_m2_mod, "refine_grid_with_beat_metre", _fake_refine)
    monkeypatch.setattr(eval_m2_mod, "score_candidate_grid_with_beat_metre", _fake_bm_score)
    monkeypatch.setattr(eval_m2_mod, "make_model2_scorer_fn", _fake_make_scorer)
    monkeypatch.setattr(eval_m2_mod, "rerank_beatgrids_with_model2", _spy_rerank)
    monkeypatch.setattr(eval_m2_mod, "decode_piece_with_model2", _fake_decode_m2)

    # 1. K=1 fast skip: neither BM candidate scoring nor M2 scorer builder runs!
    _grid1, aux1 = infer_production_beatgrid(
        notes,
        pedals,
        precomputed_emissions=em,
        model2=object(),
        beat_metre_model=object(),
        topk_rerank=1,
        use_rust=False,
        trim_silence=False,
        return_aux=True,
    )
    assert bm_score_calls == 0
    assert m2_scorer_builds == 0
    assert seen_rerank_cands == []
    assert aux1["rerank_executed"] is False

    # 2. K=3: g_a and g_c collapse post-BM (leaving 2 unique grids with g_a beating g_c),
    #    and comparable_dp_score is recomputed on post-BM modified grids under base config!
    _grid3, aux3 = infer_production_beatgrid(
        notes,
        pedals,
        precomputed_emissions=em,
        model2=object(),
        beat_metre_model=object(),
        topk_rerank=4,
        use_rust=False,
        trim_silence=False,
        return_aux=True,
    )
    assert m2_scorer_builds == 1
    assert seen_rerank_cands == [2], f"Expected post-BM dedup 3 -> 2, got {seen_rerank_cands}"
    dedup_kinds = [g.debug["hypothesis_kind"] for g in aux3["cand_grids"]]
    assert dedup_kinds == ["primary", "written_ts_2/2"]

    rec_cfg = eval_m2_mod._resolve_reconciler_config(None, None)
    for g in aux3["cand_grids"]:
        expected_dp, expected_pb = score_beatgrid_under_emissions(g, em, rec_cfg)
        assert g.debug["comparable_dp_score"] == pytest.approx(expected_dp, rel=1e-6, abs=1e-6)
        assert g.debug["comparable_dp_score_per_beat"] == pytest.approx(expected_pb, rel=1e-6, abs=1e-6)
        assert g.debug["comparable_dp_score"] > -100.0  # stale -888/-999 sentinel overwritten for BOTH BM-refined & prepended grids!


def test_rerank_partial_none_scale_penalty_and_written_ts_prior() -> None:
    notes = [NoteEvent(0.5 * i, 0.5 * i + 0.25, 60 + (i % 5), 70, f"n_{i}") for i in range(48)]
    g_44 = _make_grid(n_beats=24, ts_label="4/4", grouping_label="4-sim", qpb=1.0, dp_score=10.0, hyp_kind="primary")
    g_22 = _make_grid(n_beats=24, ts_label="2/2", grouping_label="4-sim", qpb=2.0, dp_score=10.0, hyp_kind="written_ts_2/2")
    g_missing_scale = _make_grid(
        n_beats=24, ts_label="4/2", grouping_label="4-sim", qpb=2.0, dp_score=10.0, hyp_kind="written_ts_4/2"
    )

    # 1. Partial None in scale_probs must NOT zero valid scale penalties across remaining candidates!
    def _partial_scale_scorer(_n, _p, g):
        if g is g_44:
            return (0.20, 0.0, 0.0, (0.05, 0.90, 0.05))
        if g is g_22:
            return (0.20, 0.0, 0.0, (0.15, 0.70, 0.15))
        return (0.19, 0.0, 0.0, None)  # slightly better NLL, but missing scale evidence!

    best_s, diags_s = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_44, g_22, g_missing_scale],
        _partial_scale_scorer,
        config=RerankConfig(scale_mismatch_weight=1.0, onset_nll_weight=1.0),
    )
    by_idx = {d.candidate_index: d for d in diags_s}
    assert by_idx[0].scale_mismatch_penalty == pytest.approx(-math.log(0.90), rel=1e-6)
    assert by_idx[1].scale_mismatch_penalty == pytest.approx(-math.log(0.70), rel=1e-6)
    assert by_idx[2].scale_mismatch_penalty == pytest.approx(max(-math.log(1.0 / 3.0), -math.log(0.70)), rel=1e-6)
    assert best_s is g_44

    # 2. written_ts_prior_weight uses M1 emissions written_ts_logits when provided (and BM probs when emissions=None)
    em_22 = _build_emissions(
        duration_sec=12.0,
        ibi_sec=0.5,
        grouping_id=PULSE_GROUPING_TO_ID["4-sim"],
        written_ts_id=WRITTEN_TS_TO_ID["2/2"],
    )

    def _equal_scorer(_n, _p, _g):
        return (0.20, 0.0, 0.0, (0.02, 0.96, 0.02))

    best_with_wts, diags_wts = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_44, g_22],
        _equal_scorer,
        emissions=em_22,
        config=RerankConfig(written_ts_prior_weight=0.5),
    )
    by_w = {d.candidate_index: d for d in diags_wts}
    assert best_with_wts is g_22
    assert by_w[1].written_ts_prior > by_w[0].written_ts_prior

    best_no_wts, _ = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_44, g_22],
        _equal_scorer,
        emissions=em_22,
        config=RerankConfig(written_ts_prior_weight=0.0),
    )
    assert best_no_wts is g_44

    # When emissions=None and beat_metre_scores=None, written_ts_prior_weight still consumes BM written_ts probs cleanly
    bm_pred = {
        "written_ts_probs": np.full((24, NUM_WRITTEN_TS), 0.01, dtype=np.float32),
    }
    bm_pred["written_ts_probs"][:, WRITTEN_TS_TO_ID["2/2"]] = 0.80
    best_bm_wts, diags_bm = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_44, g_22],
        _equal_scorer,
        beat_metre_preds=[bm_pred, bm_pred],
        emissions=None,
        config=RerankConfig(written_ts_prior_weight=0.5),
    )
    by_bm = {d.candidate_index: d for d in diags_bm}
    assert best_bm_wts is g_22
    assert by_bm[1].written_ts_prior > by_bm[0].written_ts_prior
    expected_diff = 0.5 * (by_bm[1].written_ts_prior - by_bm[0].written_ts_prior)
    assert (by_bm[1].total_score - by_bm[0].total_score) == pytest.approx(expected_diff, rel=1e-6)

    # 3. Legacy 14-class emissions must NEVER reward out-of-vocabulary TS (e.g., 4/2 = class 15 >= 14) with 0.0!
    em_legacy_14 = {
        "written_ts_logits": np.full((30, 14), -4.0, dtype=np.float32),
        "event_probs": np.full((120, 3), [0.9, 0.05, 0.05], dtype=np.float32),
    }
    em_legacy_14["written_ts_logits"][:, WRITTEN_TS_TO_ID["4/4"]] = 4.0
    best_leg, diags_leg = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_44, g_missing_scale],
        _equal_scorer,
        emissions=em_legacy_14,
        config=RerankConfig(written_ts_prior_weight=0.5),
    )
    by_leg = {d.candidate_index: d for d in diags_leg}
    assert best_leg is g_44
    assert by_leg[1].written_ts_prior <= -math.log(14.0) + 1e-6
    assert by_leg[1].written_ts_prior < by_leg[0].written_ts_prior

    # 4. Mixed-metre token alignment uses emission frame clock (not candidate last-beat normalization)
    #    Emissions cover 0..24s: tokens 0..12s favor 4/4, tokens 12..24s favor 3/4.
    #    Candidate 4/4 ends early at t=11.5s; must still read 0..11.5s tokens (4/4), NOT rescale into 12..24s!
    em_clock = _build_emissions(duration_sec=24.0, ibi_sec=0.5, written_ts_id=WRITTEN_TS_TO_ID["4/4"])
    n_tok_c = em_clock["written_ts_logits"].shape[0]
    em_clock["written_ts_logits"][: n_tok_c // 2, :] = -6.0
    em_clock["written_ts_logits"][: n_tok_c // 2, WRITTEN_TS_TO_ID["4/4"]] = 5.0
    em_clock["written_ts_logits"][n_tok_c // 2 :, :] = -6.0
    em_clock["written_ts_logits"][n_tok_c // 2 :, WRITTEN_TS_TO_ID["3/4"]] = 5.0

    # Force mixed-segment lookup path by giving 2 segments (both 4/4 on candidate 0 vs both 3/4 on candidate 1)
    g_mix_44 = BeatGridV2(
        beats_sec=[0.5 * i for i in range(24)],
        downbeat_indices=[0, 4, 8, 12, 16, 20],
        metre_segments=[
            MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
            MetreSegment(3, 6, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/4"], 1.0),
        ],
        tempo_bpm_median=120.0,
    )
    g_mix_34 = BeatGridV2(
        beats_sec=[0.5 * i for i in range(24)],
        downbeat_indices=[0, 3, 6, 9, 12, 15, 18, 21],
        metre_segments=[
            MetreSegment(0, 4, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["3/4"], 1.0),
            MetreSegment(4, 8, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/2"], 2.0),
        ],
        tempo_bpm_median=120.0,
    )
    best_clk, diags_clk = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_mix_44, g_mix_34],
        _equal_scorer,
        emissions=em_clock,
        config=RerankConfig(written_ts_prior_weight=1.0),
    )
    by_clk = {d.candidate_index: d for d in diags_clk}
    assert best_clk is g_mix_44
    assert by_clk[0].written_ts_prior > by_clk[1].written_ts_prior


def test_hoisted_pass1_jit_compiles_once_across_scorers() -> None:
    cfg = Model2Config(d_model=32, num_heads=2, pass1_layers=1, pass2_layers=1, dropout_rate=0.0)
    m2 = TwoPassNoteRefinerNNX(cfg, rngs=nnx.Rngs(0))

    trace_calls = 0
    orig_call = type(m2.pass1).__call__

    def _counting_call(self_mod, x, mask, *, deterministic=False):
        nonlocal trace_calls
        trace_calls += 1
        return orig_call(self_mod, x, mask, deterministic=deterministic)

    type_pass1 = type(m2.pass1)
    orig_attr = type_pass1.__call__
    try:
        type_pass1.__call__ = _counting_call  # type: ignore[method-assign]

        notes = [NoteEvent(0.25 * i, 0.25 * i + 0.2, 60 + (i % 8), 70, f"n_{i}") for i in range(64)]
        g0 = _make_grid(n_beats=16, ts_label="4/4", hyp_kind="g0")
        g1 = _make_grid(n_beats=16, ts_label="2/2", qpb=2.0, hyp_kind="g1")
        g2 = _make_grid(n_beats=16, ts_label="4/2", qpb=2.0, hyp_kind="g2")
        g3 = _make_grid(n_beats=16, ts_label="2/4", grouping_label="2-sim", hyp_kind="g3")

        # Separate scorer instances share ONE compilation per padded batch bucket:
        # bucket 2 (`B=1 -> 2`), bucket 4 (`B=3 -> 4 -> 4`).
        s0 = make_model2_scorer_fn(m2)
        out1 = s0.score_batch([(notes, [])], [g0])
        assert trace_calls == 1

        s1 = make_model2_scorer_fn(m2)
        out2 = s1.score_batch([(notes, [])], [g0, g1])
        assert trace_calls == 1

        s2 = make_model2_scorer_fn(m2)
        out3 = s2.score_batch([(notes, [])], [g0, g1, g2])
        assert trace_calls == 2

        s3 = BatchedModel2GridScorer(m2)
        out4 = s3.score_batch([(notes, [])], [g0, g1, g2, g3])
        assert trace_calls == 2
    finally:
        type_pass1.__call__ = orig_attr  # type: ignore[method-assign]

    # Exact parity across padded batch sizes
    for a, b in ((out1[0], out2[0]), (out2[0], out3[0]), (out2[1], out4[1]), (out3[2], out4[2])):
        assert a[:3] == pytest.approx(b[:3], rel=1e-6, abs=1e-6)
        assert a[3] is not None and b[3] is not None
        assert a[3] == pytest.approx(b[3], rel=1e-6, abs=1e-6)


def test_cpu_fast_paths_numerical_parity() -> None:
    # 1. Mixed-metre BeatGridV2 batch lookups (pickup + metric change + beyond-end tail) vs scalar methods
    beats = [0.5 * i for i in range(16)]
    dbs = [2, 6, 10, 13]
    segs = [
        MetreSegment(0, 2, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(2, 10, PULSE_GROUPING_TO_ID["3-sim"], WRITTEN_TS_TO_ID["6/8"], 1.5),
    ]
    grid = BeatGridV2(beats_sec=beats, downbeat_indices=dbs, metre_segments=segs, tempo_bpm_median=120.0)
    bp = np.linspace(-1.25, 22.75, 193)

    q_vec = grid.beats_to_quarters(bp)
    q_ref = np.array([grid.beat_to_quarter(float(b)) for b in bp], dtype=np.float64)
    np.testing.assert_allclose(q_vec, q_ref, atol=1e-12, rtol=0.0)

    ts_probe = np.linspace(-0.75, 9.5, 161)
    assert np.allclose(
        grid.secs_to_beats(ts_probe),
        np.array([grid.sec_to_beat(float(t)) for t in ts_probe], dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )
    # Same-length in-place mutation invalidation check for vector lookup cache
    grid_mut = copy.deepcopy(grid)
    _ = grid_mut.secs_to_beats(ts_probe)
    grid_mut.beats_sec[4] = 2.17
    np.testing.assert_allclose(
        grid_mut.secs_to_beats(ts_probe),
        np.array([grid_mut.sec_to_beat(float(t)) for t in ts_probe], dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )

    meas_v, bib_v, qpb_v, bpb_v = grid.beats_to_bars_and_beats(bp)
    rem_v = grid.beats_to_bar_rem_q(bp)
    db0 = float(grid.downbeat_indices[0])
    for idx_b, b_val in enumerate(bp):
        m_s, bib_s, seg_s = grid.beat_to_bar_and_beat(float(b_val))
        assert int(meas_v[idx_b]) == m_s
        assert float(bib_v[idx_b]) == pytest.approx(bib_s, abs=1e-12)
        assert float(qpb_v[idx_b]) == pytest.approx(seg_s.quarters_per_beat, abs=1e-12)
        assert int(bpb_v[idx_b]) == max(1, seg_s.beats_per_bar)
        rem_b_exp = max(0.0, db0 - float(b_val)) if m_s == 0 else max(0.0, float(max(1, seg_s.beats_per_bar)) - bib_s)
        assert float(rem_v[idx_b]) == pytest.approx(rem_b_exp * max(0.0625, seg_s.quarters_per_beat), abs=1e-12)

    # 2. restore_score_timestamps parity (copy vs mutation-free shift)
    qnotes = [
        QuantizedNote(
            note_id=f"q_{i}",
            pitch=60 + (i % 12),
            onset_sec=0.5 * i,
            offset_sec=0.5 * i + 0.3,
            velocity=72,
            onset_beat=float(i),
            duration_beat=0.5,
            onset_quarter=float(i),
            duration_quarter=0.5,
            measure=1 + i // 4,
            beat_in_measure=float(i % 4),
            subdivision=4,
        )
        for i in range(12)
    ]
    src_res = ScoreResult(
        beat_grid=grid.to_legacy_beat_grid(),
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=[],
        note_ottava_probs={"q_0": (0.9, 0.05, 0.05)},
    )
    restored = restore_score_timestamps(src_res, 1.375)
    assert src_res.notes[0].onset_sec == 0.0
    for q_orig, q_new in zip(src_res.notes, restored.notes):
        d_orig = asdict(q_orig)
        d_new = asdict(q_new)
        assert d_new.pop("onset_sec") == pytest.approx(d_orig.pop("onset_sec") + 1.375, abs=1e-12)
        assert d_new.pop("offset_sec") == pytest.approx(d_orig.pop("offset_sec") + 1.375, abs=1e-12)
        assert d_new == d_orig

    # 3. extract_beat_sync_features (dim=96 + m1_preds) + score_candidate_grid_with_beat_metre parity
    notes_f = [
        NoteEvent(0.25 * i + 0.01 * (i % 3), 0.25 * i + 0.35, 36 + ((i * 5) % 48), 55 + (i % 40), f"f_{i}")
        for i in range(48)
    ]
    peds_f = [PedalInterval(0.4, 2.1), PedalInterval(3.9, 5.8)]
    beats_f = [0.5 * i for i in range(16)]
    n_f = int(round(8.5 * FRAME_RATE_HZ))
    n_t = max(1, (n_f + M1_STRIDE - 1) // M1_STRIDE)
    rng = np.random.default_rng(7)
    ev_p = rng.dirichlet([2.0, 3.0, 1.5], size=n_f).astype(np.float32)
    grp_lg = rng.normal(0.0, 1.5, size=(n_t, NUM_PULSE_GROUPINGS)).astype(np.float32)
    wts_lg = rng.normal(0.0, 1.5, size=(n_t, NUM_WRITTEN_TS)).astype(np.float32)
    sb_p = rng.uniform(0.0, 1.0, size=(n_f,)).astype(np.float32)
    ibi_p = rng.dirichlet(np.ones(NUM_IBI_BINS), size=n_f).astype(np.float32)
    m1_preds = {
        "event_probs": ev_p,
        "grouping_logits": grp_lg,
        "written_ts_logits": wts_lg,
        "subbeat_probs": sb_p,
        "ibi_probs": ibi_p,
    }

    feats = extract_beat_sync_features(notes_f, peds_f, beats_f, m1_preds, feature_dim=96)
    assert feats.shape == (16, 96)
    assert np.all(np.isfinite(feats))

    # Spot-check vectorized IBI incoming-bin summary (channels 93..95) against ibi_sec_to_bin reference
    b_arr = np.asarray(beats_f, dtype=np.float64)
    raw_ibis = np.maximum(0.08, np.diff(b_arr))
    for i in range(1, len(beats_f)):
        f_c = max(0, min(n_f - 1, int(round(round(float(b_arr[i]) * FRAME_RATE_HZ, 9)))))
        k_1x = ibi_sec_to_bin(float(raw_ibis[i - 1]))
        exp_1x = float(np.clip(np.sum(ibi_p[f_c, max(0, k_1x - 1) : min(NUM_IBI_BINS, k_1x + 2)]), 0.0, 1.0))
        assert float(feats[i, 93]) == pytest.approx(exp_1x, abs=1e-6)

    # Verify BeatMetre scoring LUT matches scalar segment_at_beat lookup
    bm_preds = {
        "downbeat_probs": rng.uniform(0.1, 0.9, size=(16,)).astype(np.float32),
        "octave_probs": rng.dirichlet([1.0, 4.0, 1.0], size=16).astype(np.float32),
        "grouping_logits": rng.normal(0.0, 1.0, size=(16, NUM_PULSE_GROUPINGS)).astype(np.float32),
        "written_ts_logits": rng.normal(0.0, 1.0, size=(16, NUM_WRITTEN_TS)).astype(np.float32),
    }
    bm_score_lut = score_candidate_grid_with_beat_metre(grid, bm_preds)
    # Compare against grid clone whose _beat_seg is cleared to trigger fallback path
    grid_no_lut = copy.deepcopy(grid)
    grid_no_lut._beat_seg = []  # forces fallback segment_at_beat(0) if segments differ; compare matching single-seg
    grid_single = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=[MetreSegment(0, 16, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0)],
    )
    bm_s1 = score_candidate_grid_with_beat_metre(grid_single, bm_preds)
    grid_s_nolut = copy.deepcopy(grid_single)
    grid_s_nolut._beat_seg = []
    assert bm_s1 == pytest.approx(score_candidate_grid_with_beat_metre(grid_s_nolut, bm_preds), abs=1e-12)
    assert math.isfinite(bm_score_lut)

    # 4. Duration + Voice coupled decoding parity (tie breaks, grace notes, full_window_pointer)
    n_dec = 16
    notes_dec = [NoteEvent(0.25 * i, 0.25 * i + 0.22, 60 + (i % 7), 70, f"d_{i}") for i in range(n_dec)]
    on_b = np.array([0.5 * i for i in range(n_dec)], dtype=np.float64)
    dur_logits = np.zeros((n_dec, NUM_DURATION_CLASSES), dtype=np.float64)
    # Deliberate exact tie between class 3 and class 6 on note 0 (stable sort picks smaller class 3!)
    dur_logits[0, 3] = 3.0
    dur_logits[0, 6] = 3.0
    dur_logits[1:, 4] = 3.0
    dur_logits[2, -1] = 10.0  # grace via logit
    dlog_q = np.zeros(n_dec, dtype=np.float64)
    is_gr = np.zeros(n_dec, dtype=bool)
    is_gr[5] = True

    cand_info = compute_duration_candidates(
        notes_dec,
        grid,
        on_b,
        dur_logits,
        dlog_q,
        is_gr,
        pedals=peds_f,
        reg_weight=0.0,
        top_k=3,
    )
    assert cand_info["is_grace_out"][2] and cand_info["is_grace_out"][5]
    assert cand_info["top_k_classes"][0, 0] == 3
    assert cand_info["top_k_classes"][2, 0] == NUM_DURATION_CLASSES - 1

    staves = np.array([i % 2 for i in range(n_dec)], dtype=np.int64)
    voices = np.ones(n_dec, dtype=np.int64)
    dur_q, gr_f, dur_c = refine_durations_by_voice_lane(
        cand_info,
        staves,
        voices,
        restrict_to_top_k=True,
        chord_dur_pool_w=0.1,
    )
    assert gr_f[2] and gr_f[5] and dur_q[2] == 0.125 and dur_c[2] == NUM_DURATION_CLASSES - 1

    q_dec = [copy.copy(qnotes[0]) for _ in range(n_dec)]
    for i, qn in enumerate(q_dec):
        qn.note_id = f"vd_{i}"
        qn.onset_beat = float(on_b[i])
        qn.onset_quarter = float(on_b[i])
        qn.pitch = 60 + ((i * 5) % 12)
        qn.staff = int(staves[i]) + 1
    v_logits = rng.normal(0.0, 1.0, size=(n_dec, 514)).astype(np.float32)
    dq1, _, _ = decode_durations_and_voices_coupled(
        notes_dec,
        grid,
        on_b,
        staves,
        dur_logits,
        dlog_q,
        is_gr,
        q_dec,
        voice_logits=v_logits,
        full_window_pointer=True,
        second_voice_pass=True,
    )
    v1 = [qn.voice for qn in q_dec]
    q_dec2 = [copy.copy(qnotes[0]) for _ in range(n_dec)]
    for i, qn in enumerate(q_dec2):
        qn.note_id = f"vd_{i}"
        qn.onset_beat = float(on_b[i])
        qn.onset_quarter = float(on_b[i])
        qn.pitch = 60 + ((i * 5) % 12)
        qn.staff = int(staves[i]) + 1
    dq2, _, _ = decode_durations_and_voices_coupled(
        notes_dec,
        grid,
        on_b,
        staves,
        dur_logits,
        dlog_q,
        is_gr,
        q_dec2,
        voice_logits=v_logits,
        full_window_pointer=True,
        second_voice_pass=True,
    )
    assert np.array_equal(dq1, dq2)
    assert [qn.voice for qn in q_dec2] == v1
    assign_voices_structured(q_dec2, voice_logits=v_logits, full_window_pointer=True, max_voices_per_staff=3)
    assert all(qn.voice in (1, 2, 3) for qn in q_dec2)

    # 5. Stave Viterbi decoder (both dt > 0.30 zero-trans fast-path and dt <= 0.08 rolled-chord branch-and-bound)
    from scorer.m2.m2_decode import decode_staves_viterbi

    notes_sv = [
        NoteEvent(0.00, 0.40, 48, 70, "sv_0"),
        NoteEvent(0.00, 0.40, 64, 70, "sv_1"),
        NoteEvent(0.05, 0.40, 52, 70, "sv_2"),
        NoteEvent(0.05, 0.40, 76, 70, "sv_3"),
        NoteEvent(0.60, 0.90, 67, 70, "sv_4"),
        NoteEvent(0.60, 0.90, 45, 70, "sv_5"),
    ]
    on_b_sv = np.array([0.0, 0.0, 0.1, 0.1, 1.2, 1.2], dtype=np.float64)
    st_logits_sv = np.array(
        [
            [-2.0, 2.0],
            [2.0, -2.0],
            [-2.0, 2.0],
            [2.0, -2.0],
            [2.0, -2.0],
            [-2.0, 2.0],
        ],
        dtype=np.float64,
    )
    sv_out = decode_staves_viterbi(notes_sv, on_b_sv, st_logits_sv)
    assert sv_out.tolist() == [1, 0, 1, 0, 0, 1]

    # 6. Independent reference oracle on 2-voice coupled duration + voice assignment & packed memoryview path
    from scorer.m2.m2_decode import _prepare_voice_edge_tables
    from scorer.m2.vocab import DURATION_QUARTERS_VOCAB

    idx_half = min(range(len(DURATION_QUARTERS_VOCAB)), key=lambda i: abs(DURATION_QUARTERS_VOCAB[i] - 2.0))
    idx_eighth = min(range(len(DURATION_QUARTERS_VOCAB)), key=lambda i: abs(DURATION_QUARTERS_VOCAB[i] - 0.5))
    # Polyphonic RH: soprano half-note (onset 0.0) overlapping moving alto eighth-notes (onsets 0.0, 0.5, 1.0, 1.5)
    notes_poly = [
        NoteEvent(0.0, 1.0, 76, 75, "sop_0"),
        NoteEvent(0.0, 0.24, 64, 70, "alt_0"),
        NoteEvent(0.25, 0.49, 65, 70, "alt_1"),
        NoteEvent(0.50, 0.74, 67, 70, "alt_2"),
        NoteEvent(0.75, 0.99, 69, 70, "alt_3"),
    ]
    on_b_poly = np.array([0.0, 0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    st_poly = np.zeros(5, dtype=np.int64)
    dur_lg_poly = np.full((5, NUM_DURATION_CLASSES), -6.0, dtype=np.float64)
    dur_lg_poly[0, idx_half] = 5.0
    dur_lg_poly[1:, idx_eighth] = 5.0
    dlog_poly = np.array([1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    is_gr_poly = np.zeros(5, dtype=bool)
    q_poly = [
        QuantizedNote(
            note_id=nt.note_id,
            pitch=nt.pitch,
            onset_sec=nt.onset_sec,
            offset_sec=nt.offset_sec,
            velocity=nt.velocity,
            onset_beat=float(on_b_poly[i]),
            duration_beat=1.0,
            onset_quarter=float(on_b_poly[i]),
            duration_quarter=1.0,
            measure=1,
            beat_in_measure=float(on_b_poly[i]),
            subdivision=4,
            staff=1,
            voice=1,
        )
        for i, nt in enumerate(notes_poly)
    ]
    vlb_poly = np.full((5, 8), -8.0, dtype=np.float32)
    vlb_poly[2, 0] = -0.1  # alt_1 -> alt_0
    vlb_poly[3, 0] = -0.1  # alt_2 -> alt_1
    vlb_poly[4, 0] = -0.1  # alt_3 -> alt_2
    dq_oracle, _, dc_oracle = decode_durations_and_voices_coupled(
        notes_poly,
        grid_single,
        on_b_poly,
        st_poly,
        dur_lg_poly,
        dlog_poly,
        is_gr_poly,
        q_poly,
        voice_lookback_logp=vlb_poly,
        second_voice_pass=True,
    )
    assert dc_oracle.tolist() == [idx_half, idx_eighth, idx_eighth, idx_eighth, idx_eighth]
    assert float(dq_oracle[0]) == pytest.approx(2.0, abs=1e-6)
    assert np.allclose(dq_oracle[1:], 0.5, atol=1e-6)
    assert q_poly[0].voice != q_poly[1].voice
    assert len({q_poly[1].voice, q_poly[2].voice, q_poly[3].voice, q_poly[4].voice}) == 1

    # Verify wide full-window voice table (>500k entries) takes memory-bounded memoryview path cleanly
    wide_n, wide_lb = 1050, 511
    wide_vlb = np.full((wide_n, wide_lb), -9.0, dtype=np.float32)
    wide_vlb[1:, 0] = -0.2
    vp_rows_w, vp_mv_w, lb_w, _, _, _ = _prepare_voice_edge_tables(
        wide_n, [1] * wide_n, None, wide_vlb, None, True
    )
    assert vp_rows_w is None
    assert isinstance(vp_mv_w, memoryview)
    assert lb_w == 511
    assert vp_mv_w[1, 0] == pytest.approx(math.exp(-0.2), rel=1e-6)


def test_hoisted_pass1_jit_thread_safe_cold_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent cold calls to `_get_hoisted_pass1_jit` return one initialized JIT callable."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from scorer.m2 import rerank as rerank_mod

    monkeypatch.setattr(rerank_mod, "_HOISTED_PASS1_JIT_FN", None)
    barrier = threading.Barrier(8)

    def _fetch() -> object:
        barrier.wait(timeout=10.0)
        return rerank_mod._get_hoisted_pass1_jit()

    with ThreadPoolExecutor(max_workers=8) as pool:
        fns = list(pool.map(lambda _i: _fetch(), range(8)))

    assert all(fn is not None for fn in fns)
    assert len({id(fn) for fn in fns}) == 1

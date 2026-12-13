"""Phase 2b differential and unit tests for BeatMetre features/refiner and Model 2 reranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from scorer import _native
from scorer.m2.beat_metre_nnx import (
    BM_DP_GROUPINGS,
    BeatMetreConfig,
    _bidirectional_lag_cosine,
    _compact_m1_predictions,
    _contiguous_bar_runs,
    _extract_beat_ts_change_peaks,
    _extract_local_beat_onset_stats,
    _fill_m1_summary_features,
    _m1_timeline_origin_sec,
    _predict_beat_metre_from_feats,
    _refine_metre_boundaries_locally,
    _softmax_np,
    decode_octave_viterbi_and_locks,
    extract_beat_sync_features,
    refine_grid_with_beat_metre,
    repair_grid_local_octaves_two_pass,
    score_candidate_grid_with_beat_metre,
)
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.reconciler import ReconcilerConfig
from scorer.m2.rerank import (
    CandidateRerankDiagnostic,
    RerankConfig,
    _aggregate_candidate_window_metrics,
    _detect_disputed_time_span,
    _extract_mean_written_ts_log_probs,
    _grid_written_ts_log_prior,
    _resolve_comparable_dp_norms,
    beat_sequence_key,
    compute_beat_metre_candidate_score,
    compute_model2_grid_metrics_from_logits,
    rerank_beatgrids_with_model2,
    select_best_written_scale_sibling,
    select_disputed_note_windows,
    select_representative_note_windows,
)
from scorer.m2.vocab import NUM_IBI_BINS, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_TO_ID, WRITTEN_TS_TO_ID
from scorer.silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence
from scorer.types import NoteEvent, PedalInterval

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures/pipeline_golden"
)

GOLDEN_PIECES: Dict[str, str] = {
    "asap_shi05m_clean": "a6214c2558ae6679a2ebf3e00ed91674",
    "asap_shi05m_v050": "75e25c56529bd6605c4ba08357a0b797",
    "synth_adversarial": "6c95908d7fe746616fad9ead09261517",
}


def _has_neg_zero(arr: np.ndarray) -> bool:
    u = arr.astype(np.float32).view(np.uint32)
    return bool(np.any(u == 0x80000000))


def _load_golden_piece(stem: str) -> Tuple[dict, np.lib.npyio.NpzFile, List[NoteEvent], List[PedalInterval], BeatGridV2]:
    meta = json.loads((FIXTURE_DIR / f"{stem}.json").read_text(encoding="utf-8"))
    npz = np.load(FIXTURE_DIR / f"{stem}_tensors.npz")
    raw_notes = sorted(
        sanitize_note_events([NoteEvent(**n) for n in meta["notes_in"]]),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    raw_pedals = sorted(
        sanitize_pedal_intervals([PedalInterval(**p) for p in meta["pedals_in"]]),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )
    notes, pedals, trim_off = trim_performance_silence(raw_notes, raw_pedals)
    assert trim_off == pytest.approx(float(meta["trim_offset_sec"]), abs=1e-9)

    wg = meta["work_grid_v2"]
    g2_meta = meta.get("grid_v2", {})
    beats = [float(b) for b in wg["beats_sec"]]
    grid = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=[int(d) for d in wg["downbeat_indices"]],
        metre_segments=[
            MetreSegment(
                start_bar=int(s["start_bar"]),
                end_bar=int(s["end_bar"]),
                pulse_grouping_id=int(s["pulse_grouping_id"]),
                written_ts_id=int(s["written_ts_id"]),
                quarters_per_beat=float(s["quarters_per_beat"]),
                runner_up_ts_id=s.get("runner_up_ts_id"),
                ts_margin=float(s.get("ts_margin", 0.0)),
            )
            for s in wg["metre_segments"]
        ],
        pickup_beats=int(wg.get("pickup_beats", g2_meta.get("pickup_beats", 0))),
        tempo_bpm_median=float(wg.get("tempo_bpm_median", g2_meta.get("tempo_bpm_median", 120.0))),
        beat_confidences=[float(c) for c in wg.get("beat_confidences", [0.8] * len(beats))],
        locks=[
            UserOverrideLock(
                kind=str(lk["kind"]),
                time_sec=float(lk["time_sec"]),
                end_time_sec=lk.get("end_time_sec"),
                value=lk.get("value"),
            )
            for lk in wg.get("locks", [])
        ],
        debug=dict(wg.get("debug", {})),
    )
    return meta, npz, notes, pedals, grid


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Phase 0 fixture dir unavailable in sandbox")
@pytest.mark.parametrize("stem", list(GOLDEN_PIECES.keys()))
def test_phase0_golden_bm_features_and_rerank_parity(stem: str) -> None:
    """Verify Rust BeatMetre features, cache keys, refiner & reranker against Phase 0 golden tensors."""
    meta, npz, notes, pedals, work_grid = _load_golden_piece(stem)

    m1_preds = {
        k[len("m1_") :]: np.array(npz[k])
        for k in npz.files
        if k.startswith("m1_") and k not in ("m1_x", "m1_xg")
    }
    m1_preds["timeline_origin_sec"] = np.asarray(float(meta["trim_offset_sec"]), dtype=np.float64)

    bm_x_rust = extract_beat_sync_features(
        notes,
        pedals,
        work_grid.beats_sec,
        m1_preds=m1_preds,
        feature_dim=96,
    )
    bm_x_golden = np.asarray(npz["bm_x"], dtype=np.float32)

    assert bm_x_rust.shape == bm_x_golden.shape
    assert bm_x_rust.dtype == np.float32
    assert np.all(np.isfinite(bm_x_rust))
    assert not _has_neg_zero(bm_x_rust)
    np.testing.assert_allclose(bm_x_rust, bm_x_golden, atol=1e-6, rtol=1e-5)

    # Exact discrete/mask channel bit equality (pickup, bass arrivals, pedal resets, M1 flag)
    for ch in (30, 32, 66, 67, 68, 70, 72):
        np.testing.assert_array_equal(bm_x_rust[:, ch], bm_x_golden[:, ch])

    # Collision-free BLAKE2b-128 beat-sequence key parity
    assert beat_sequence_key(work_grid.beats_sec).hex() == GOLDEN_PIECES[stem]

    # Exercise Model 1 change peaks, local onset stats, refiner & reranker cleanly on real fixture
    peaks = _extract_beat_ts_change_peaks(work_grid.beats_sec, m1_preds)
    assert peaks.shape == (len(work_grid.beats_sec),)
    assert np.all((peaks >= 0.0) & (peaks <= 1.0))

    subdiv, log_ibi, atk_cnt, bass_cnt = _extract_local_beat_onset_stats(work_grid.beats_sec, notes)
    assert len(subdiv) == len(work_grid.beats_sec)
    assert np.all(np.isfinite(log_ibi))
    assert np.all(atk_cnt >= 0.0) and np.all(bass_cnt >= 0.0)

    n_b = len(work_grid.beats_sec)
    db_p = np.clip(bm_x_rust[:, 33].astype(np.float64), 1e-3, 1.0 - 1e-3)
    grp_lg = np.log(np.clip(bm_x_rust[:, 35:45].astype(np.float64), 1e-4, 1.0))
    m1_wts = m1_preds["written_ts_logits"].astype(np.float64)
    idx_w = np.clip(
        np.rint(
            np.maximum(0.0, np.asarray(work_grid.beats_sec) - float(meta["trim_offset_sec"]))
            * 50.0
            / 2.0
        ).astype(np.int64),
        0,
        len(m1_wts) - 1,
    )
    wts_lg = m1_wts[idx_w]
    oct_p = np.tile(np.array([0.05, 0.90, 0.05], dtype=np.float64), (n_b, 1))
    bm_preds = {
        "downbeat_logits": np.log(db_p / (1.0 - db_p)),
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg,
        "grouping_probs": _softmax_np(grp_lg),
        "written_ts_logits": wts_lg,
        "written_ts_probs": _softmax_np(wts_lg),
        "octave_logits": np.log(oct_p),
        "octave_probs": oct_p,
    }
    work_grid.debug["hypothesis_kind"] = "primary"
    ref_grid = refine_grid_with_beat_metre(
        work_grid,
        bm_preds,
        m1_preds=m1_preds,
        notes=notes,
    )
    assert ref_grid.debug["beat_metre_refined"] == 1.0
    assert ref_grid.debug["hypothesis_kind"] == "primary"
    assert len(ref_grid.beats_sec) == n_b
    assert ref_grid.downbeat_indices

    sc_bm = score_candidate_grid_with_beat_metre(ref_grid, bm_preds)
    sc_rerank = compute_beat_metre_candidate_score(ref_grid, bm_preds)
    assert math.isfinite(sc_bm) and math.isfinite(sc_rerank)


def test_beat_metre_features_m1_summary_and_hann_window_stitching() -> None:
    beats = [0.25 + 0.5 * i for i in range(16)]
    notes = [
        NoteEvent(b + s, b + s + 0.12, 48 + ((i + j) % 24), 70 + (j * 10), f"n_{i}_{j}")
        for i, b in enumerate(beats)
        for j, s in enumerate((0.0, 0.25))
    ]
    pedals = [PedalInterval(0.2, 1.8, 0.8), PedalInterval(3.0, 4.5, 0.9)]

    feats_v3 = extract_beat_sync_features(notes, pedals, beats, feature_dim=48, start_beat_index=2)
    feats_v4 = extract_beat_sync_features(notes, pedals, beats, feature_dim=96, start_beat_index=2)
    assert feats_v3.shape == (16, 48)
    assert feats_v4.shape == (16, 96)
    np.testing.assert_allclose(feats_v4[:, :32], feats_v3[:, :32], atol=1e-6)
    # Channel 73 uses global beat index (start_beat_index + i)
    np.testing.assert_allclose(feats_v4[:, 73], np.exp(-(np.arange(16) + 2) / 4.0), atol=1e-6)
    assert not _has_neg_zero(feats_v4)

    # Compact M1 predictions in float16 with trim_offset_sec normalization
    em = {
        "event_probs": np.full((600, 3), 0.1, dtype=np.float32),
        "grouping_logits": np.zeros((300, NUM_PULSE_GROUPINGS), dtype=np.float32),
        "written_ts_logits": np.zeros((300, NUM_WRITTEN_TS), dtype=np.float32),
        "ts_change_probs": np.zeros((300,), dtype=np.float32),
        "subbeat_probs": np.linspace(0.0, 1.0, 600, dtype=np.float32),
        "ibi_probs": np.full((600, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32),
    }
    em["event_probs"][:, 2] = 0.8
    em["grouping_logits"][:, 2] = 3.0
    compact = _compact_m1_predictions(em, timeline_origin_sec=0.25)
    assert compact["event_probs"].dtype == np.float16
    assert _m1_timeline_origin_sec(compact) == 0.25
    assert _m1_timeline_origin_sec({"timeline_origin_sec": float("nan"), "trim_offset_sec": 0.5}) == 0.0

    # Manual fill_m1_summary_features parity
    feats_manual = np.zeros((16, 96), dtype=np.float32)
    _fill_m1_summary_features(feats_manual, np.asarray(beats), compact)
    assert np.all(feats_manual[:, 32] == 1.0)
    assert np.all(feats_manual[:, 33] > 0.7)
    assert feats_manual[0, 93] == 0.0  # Beat 0 IBI channels intentionally stay 0.0

    # Multi-window overlap stitching parity via _predict_beat_metre_from_feats
    class _StubModel:
        def __init__(self) -> None:
            self.config = BeatMetreConfig(max_beats=8, feature_dim=48)

    import scorer.m2.beat_metre_nnx as bm_mod

    orig_fn = bm_mod._predict_batch_beat_metre
    seen_shapes: List[Tuple[int, int, int]] = []

    def _mock_batch(_model, x_b, m_b):
        seen_shapes.append(tuple(int(d) for d in x_b.shape))
        b, n, _d = x_b.shape
        return {
            "downbeat_logits": np.ones((b, n), dtype=np.float32) * 1.25,
            "grouping_logits": np.tile(np.arange(NUM_PULSE_GROUPINGS, dtype=np.float32), (b, n, 1)),
            "written_ts_logits": np.zeros((b, n, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_logits": np.tile(np.array([-2.0, 3.0, -2.0], dtype=np.float32), (b, n, 1)),
        }

    bm_mod._predict_batch_beat_metre = _mock_batch
    try:
        out = _predict_beat_metre_from_feats(
            _StubModel(),  # type: ignore[arg-type]
            np.zeros((14, 48), dtype=np.float32),
            batch_size=4,
        )
    finally:
        bm_mod._predict_batch_beat_metre = orig_fn

    # Starts for n_b=14, max_beats=8, hop=4 are [0, 4, 6] -> padded batch size 4
    assert seen_shapes == [(4, 8, 48)]
    np.testing.assert_allclose(out["downbeat_logits"], np.full((14,), 1.25, dtype=np.float32), atol=1e-5)
    assert out["octave_probs"].shape == (14, 3)
    assert np.all(out["octave_probs"][:, 1] > 0.95)


def test_softmax_bidirectional_cosine_and_octave_viterbi_edge_cases() -> None:
    lg3d = np.array([[[1.0, 2.0, 3.0]], [[-1.0, 0.0, 1.0]]], dtype=np.float16)
    sm = _softmax_np(lg3d)
    assert sm.dtype == np.float32
    assert sm.shape == (2, 1, 3)
    np.testing.assert_allclose(np.sum(sm, axis=-1), np.ones((2, 1), dtype=np.float32), atol=1e-6)

    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    sim = _bidirectional_lag_cosine(vecs, [1, 2, 10])
    assert sim.shape == (4, 3) and sim.dtype == np.float32
    assert sim[0, 0] == pytest.approx(1.0)
    assert sim[3, 2] == 0.0

    # Octave Viterbi clamping & short-sequence fallback
    assert decode_octave_viterbi_and_locks([0.0, 0.5], np.zeros((2, 3)), min_dwell_beats=4) == ([1, 1], [])
    beats = [i * 0.5 for i in range(10)]
    lg = np.array([[4.0, -3.0, -3.0]] * 5 + [[-3.0, -3.0, 4.0]] * 5, dtype=np.float64)
    path, locks = decode_octave_viterbi_and_locks(beats, lg, min_dwell_beats=4, span_pad_sec=0.15)
    assert path == [0] * 5 + [2] * 5
    assert len(locks) == 2
    assert locks[0].end_time_sec <= locks[1].time_sec + 1e-9

    assert _contiguous_bar_runs([]) == []
    assert _contiguous_bar_runs([2, 2, 1, 1, 1, 2]) == [(0, 2, 2), (2, 5, 1), (5, 6, 2)]


def test_repair_local_octaves_mocked_and_refiner_lock_validation() -> None:
    import scorer.m2.beat_metre_nnx as bm_mod
    import scorer.m2.reconciler as rec_mod

    beats = [i * 0.5 for i in range(12)]
    g1 = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=[0, 4, 8],
        metre_segments=[MetreSegment(0, 3, 2, WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9] * 12,
        locks=[],
        debug={"hypothesis_kind": "primary"},
    )
    bm1 = {
        "octave_logits": np.tile(np.array([[4.0, -4.0, -4.0]]), (12, 1)),
        "octave_probs": np.tile(np.array([[0.99, 0.005, 0.005]]), (12, 1)),
        "downbeat_logits": np.zeros(12),
        "downbeat_probs": np.full(12, 0.5),
        "grouping_logits": np.zeros((12, NUM_PULSE_GROUPINGS)),
        "written_ts_logits": np.zeros((12, NUM_WRITTEN_TS)),
    }
    beats2 = [i * 0.25 for i in range(24)]
    g2 = BeatGridV2(
        beats_sec=beats2,
        downbeat_indices=[0, 4, 8, 12, 16, 20],
        metre_segments=[MetreSegment(0, 6, 2, WRITTEN_TS_TO_ID["4/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=240.0,
        beat_confidences=[0.9] * 24,
        locks=[],
        debug={},
    )
    bm2 = {"octave_probs": np.tile(np.array([[0.01, 0.98, 0.01]]), (24, 1))}

    seen_cfgs: List[Tuple[int, int, List[UserOverrideLock]]] = []
    orig_rec = rec_mod.reconcile_beats_semi_markov
    orig_pred = bm_mod.predict_beat_metre

    def _mock_rec(em, *, locks=(), config=None):
        seen_cfgs.append((config.tempo_band_min_bin, config.tempo_band_max_bin, list(locks)))
        return g2

    def _mock_pred(_m, _n, _p, b_seq, m1_preds=None):
        return bm2

    rec_mod.reconcile_beats_semi_markov = _mock_rec
    bm_mod.predict_beat_metre = _mock_pred
    try:
        out_g, out_bm, ok = repair_grid_local_octaves_two_pass(
            g1,
            bm1,
            {"ibi_probs": np.zeros((120, NUM_IBI_BINS), dtype=np.float32)},
            [],
            [],
            object(),  # type: ignore[arg-type]
            ReconcilerConfig(),
        )
    finally:
        rec_mod.reconcile_beats_semi_markov = orig_rec
        bm_mod.predict_beat_metre = orig_pred

    assert ok is True
    assert out_g.debug["local_octave_repaired"] == 1.0
    assert out_bm is bm2
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0][1] < NUM_IBI_BINS - 1  # Narrowed upper IBI bound when doubling density

    # Short grid must still validate incompatible locks (fail closed)
    short_grid = BeatGridV2(
        beats_sec=[0.5],
        downbeat_indices=[0],
        metre_segments=[MetreSegment(0, 1, 2, 0, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9],
        locks=[],
        debug={},
    )
    with pytest.raises(ValueError):
        refine_grid_with_beat_metre(
            short_grid,
            {"downbeat_logits": np.zeros(1), "grouping_logits": np.zeros((1, NUM_PULSE_GROUPINGS))},
            locks=[
                UserOverrideLock("grouping", 0.0, 2.0, 2),
                UserOverrideLock("written_ts", 0.0, 2.0, WRITTEN_TS_TO_ID["3/4"]),
            ],
        )


def test_rerank_metrics_disputed_windows_written_scale_and_callbacks() -> None:
    # Model 2 logits metrics with 27-class and 29-class heads
    o_lg = np.full((6, 29), -10.0, dtype=np.float32)
    o_lg[:4, 0] = 5.0
    mask = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    snaps = np.zeros(6, dtype=np.int64)
    nll, fb, ext, sp = compute_model2_grid_metrics_from_logits(
        o_lg, mask, snaps, scale_logits=np.array([-3.0, 4.0, -3.0], dtype=np.float32)
    )
    assert nll < 1e-3 and fb < 1e-5 and ext < 1e-5
    assert sp is not None and sp[1] > 0.99
    assert compute_model2_grid_metrics_from_logits(o_lg, np.zeros(6), snaps) == (0.0, 0.0, 0.0, None)

    # M1 written-TS prior & BeatMetre fallback prior
    wts_em = {"written_ts_logits": np.tile(np.array([4.0] + [-4.0] * 17, dtype=np.float32), (20, 1))}
    w_lp, mean_lp, n_c, stride, orig = _extract_mean_written_ts_log_probs(wts_em)
    assert n_c == 18 and stride == 2 and orig == 0.0

    # Homogeneous 2/4 grid switches to 2/2 when scale/M2 favor 2/2, preserving provenance
    notes = [
        NoteEvent(0.1 + 0.12 * i, 0.20 + 0.12 * i, 60 + (i % 8), 80, f"n_{i}")
        for i in range(60)
    ]
    g24 = BeatGridV2(
        beats_sec=[0.5 * i for i in range(16)],
        downbeat_indices=list(range(0, 16, 2)),
        metre_segments=[MetreSegment(0, 8, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9] * 16,
        locks=[],
        debug={"hypothesis_kind": "primary", "dp_score": -10.0},
    )

    class _WeightlessBatchScorer:
        def __init__(self) -> None:
            self.calls = 0

        def score_batch(self, windows, candidate_grids):
            self.calls += 1
            out = []
            for g in candidate_grids:
                if g.time_signature.label == "2/2":
                    out.append((0.25, 0.01, 0.01, (0.02, 0.96, 0.02)))
                else:
                    out.append((1.80, 0.10, 0.05, (0.10, 0.30, 0.60)))
            return out

    scorer = _WeightlessBatchScorer()
    chosen, sib_diags = select_best_written_scale_sibling(notes, [], g24, scorer)
    assert chosen.time_signature.label == "2/2"
    assert chosen.debug["written_scale_decision"]["to"] == "2/2"
    assert chosen.debug["hypothesis_kind"] == "primary"
    assert scorer.calls == 1 and sib_diags[0].rank == 1

    # Rerank preserves exact winner object identity & propagates callback ValueError
    g_bad = g24.shift_time(0.25)
    g_bad.debug = {"hypothesis_kind": "opening_phase_half_shift", "dp_score": -10.0}
    span = _detect_disputed_time_span([g24, g_bad])
    assert span is not None

    win_rep = select_representative_note_windows(notes, [], window_notes=20, max_windows=2)
    assert len(win_rep) == 2 and all(isinstance(ev, NoteEvent) for ev in win_rep[0][0])

    # Custom scorer raising ValueError propagates cleanly
    def _bad_scorer(_wn, _wp, _g):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        rerank_beatgrids_with_model2(notes, [], [g24, g_bad], _bad_scorer)

    winner, r_diags = rerank_beatgrids_with_model2(notes, [], [g24, chosen], scorer)
    assert winner is chosen
    assert isinstance(r_diags[0], CandidateRerankDiagnostic)
    assert _resolve_comparable_dp_norms([g24, chosen], None, normalize_dp_scores=True) == pytest.approx(
        [-10.0 / 16.0, -10.0 / 16.0]
    )
    assert _grid_written_ts_log_prior(g24, m1_wts_lp=w_lp, m1_mean_wts_lp=mean_lp, n_m1_wts=n_c) < 0.0
    assert _aggregate_candidate_window_metrics(
        [(0.4, 0.02, 0.0, (0.2, 0.6, 0.2)), (0.8, 0.01, 0.0, (0.02, 0.96, 0.02))],
        [40.0, 512.0],
        [0.35, 0.65],
    )[0] == pytest.approx(0.35 * 0.4 + 0.65 * 0.8)


def test_astra_review_regressions() -> None:
    notes = [
        NoteEvent(0.1 + 0.12 * i, 0.20 + 0.12 * i, 60 + (i % 8), 80, f"n_{i}")
        for i in range(48)
    ]
    g24 = BeatGridV2(
        beats_sec=[0.5 * i for i in range(16)],
        downbeat_indices=list(range(0, 16, 2)),
        metre_segments=[MetreSegment(0, 8, PULSE_GROUPING_TO_ID["2-sim"], WRITTEN_TS_TO_ID["2/4"], 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9] * 16,
        locks=[],
        debug={"hypothesis_kind": "primary", "dp_score": -10.0},
    )
    g_alt = g24.shift_time(0.25)
    g_alt.debug = {"hypothesis_kind": "opening_phase_half_shift", "dp_score": -10.0}

    # 1. Explicit None entries in Python dicts must behave identically to omitted keys
    f_empty = extract_beat_sync_features(notes, [], g24.beats_sec, m1_preds={})
    f_none = extract_beat_sync_features(
        notes, [], g24.beats_sec, m1_preds={"written_ts_logits": None, "n_event_frames": None}
    )
    assert np.array_equal(f_none, f_empty)
    bm_sc_none = score_candidate_grid_with_beat_metre(
        g24,
        {"downbeat_logits": np.zeros(16, dtype=np.float32), "bar_change_logits": None, "grouping_logits": None},
    )
    bm_sc_omit = score_candidate_grid_with_beat_metre(
        g24,
        {"downbeat_logits": np.zeros(16, dtype=np.float32)},
    )
    assert math.isfinite(bm_sc_none) and bm_sc_none == pytest.approx(bm_sc_omit)
    with pytest.raises(ValueError, match="written_ts_logits"):
        refine_grid_with_beat_metre(
            g24,
            {
                "downbeat_logits": np.zeros(16, dtype=np.float32),
                "grouping_logits": np.zeros((16, NUM_PULSE_GROUPINGS), dtype=np.float32),
                "written_ts_logits": None,
            },
        )
    ref_none = refine_grid_with_beat_metre(
        g24,
        {
            "downbeat_logits": np.zeros(16, dtype=np.float32),
            "grouping_logits": np.zeros((16, NUM_PULSE_GROUPINGS), dtype=np.float32),
            "written_ts_logits": np.zeros((16, NUM_WRITTEN_TS), dtype=np.float32),
            "octave_logits": None,
            "octave_probs": np.tile(np.array([0.05, 0.90, 0.05], dtype=np.float32), (16, 1)),
        },
        m1_preds={"written_ts_logits": None, "n_event_frames": None},
    )
    assert len(ref_none.beats_sec) == 16
    w_lp, mean_lp, n_c, _stride, _orig = _extract_mean_written_ts_log_probs({"written_ts_logits": None})
    assert w_lp is None and mean_lp is None and n_c == NUM_WRITTEN_TS

    # 2. (1, 3) 2D scale_probs arrays & nested lists must be parsed, not dropped as None
    def _twodim_scale_scorer(_wn, _wp, g):
        if g is g_alt:
            return (0.25, 0.01, 0.01, np.array([[0.02, 0.96, 0.02]], dtype=np.float32))
        return (1.80, 0.10, 0.05, [[0.10, 0.30, 0.60]])

    w_2d, d_2d = rerank_beatgrids_with_model2(notes, [], [g24, g_alt], _twodim_scale_scorer)
    assert w_2d is g_alt
    assert d_2d[0].scale_probs == pytest.approx((0.02, 0.96, 0.02))
    assert d_2d[1].scale_probs == pytest.approx((0.10, 0.30, 0.60))

    # 3. NaN candidate score must never outrank a finite candidate
    def _nan_scorer(_wn, _wp, g):
        if g is g_alt:
            return (float("nan"), 0.01, 0.01, (0.02, 0.96, 0.02))
        return (1.4, 0.01, 0.01, (0.05, 0.30, 0.65))

    w_nan, d_nan = rerank_beatgrids_with_model2(notes, [], [g24, g_alt], _nan_scorer)
    assert w_nan is g24
    assert math.isfinite(d_nan[0].total_score) and math.isnan(d_nan[1].total_score)

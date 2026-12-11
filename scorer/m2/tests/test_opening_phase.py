"""Unit tests for Wave 1 Feature 1B: sparse-opening beat-phase parity & disputed-window Model 2 reranking."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from scorer.m2.beat_metre_nnx import refine_grid_with_beat_metre
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.reconciler import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    ReconcilerConfig,
    _build_opening_phase_half_shift_candidate,
    _is_distinct_grid,
    prepend_opening_beats_for_notes,
    reconcile_beats_topk,
)
from scorer.m2.rerank import (
    RerankConfig,
    rerank_beatgrids_with_model2,
    select_disputed_note_windows,
    select_representative_note_windows,
)
from scorer.m2.vocab import (
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    WRITTEN_TS_TO_ID,
    ibi_sec_to_bin,
)
from scorer.types import NoteEvent, PedalInterval


def _build_synthetic_emissions(
    *,
    duration_sec: float = 22.0,
    ibi_sec: float = 1.0,
    n_ambiguous_beats: int = 5,
    skipped_opening: bool = False,
    clear_phase: bool = False,
) -> Dict[str, np.ndarray]:
    """Create controllable 50 Hz Model 1 emissions with ambiguous vs clear opening pulses."""
    n_frames = int(round(duration_sec * FRAME_RATE_HZ))
    n_tok = (n_frames + 1) // 2

    ev = np.zeros((n_frames, 3), dtype=np.float32)
    ev[:, 0] = 0.96
    ev[:, 1] = 0.03
    ev[:, 2] = 0.01
    sf = np.zeros((n_frames,), dtype=np.float32)
    ph = np.zeros((n_frames, 2), dtype=np.float32)

    beat_times = np.arange(0.36, duration_sec - 0.5, ibi_sec)
    for bi, tb in enumerate(beat_times):
        f_on = max(0, min(n_frames - 1, int(round(tb * FRAME_RATE_HZ))))
        is_db = bi % 4 == 0
        if bi < n_ambiguous_beats and not clear_phase:
            if skipped_opening and bi < 2:
                # Very weak early pulses cause primary DP to skip opening beats.
                p_on = 0.24
                p_off = 0.23
            else:
                p_on = 0.46
                p_off = 0.44
            t_off = tb + 0.5 * ibi_sec
            f_off = max(0, min(n_frames - 1, int(round(t_off * FRAME_RATE_HZ))))
            ev[f_on, 0] = 1.0 - p_on
            ev[f_on, 2 if is_db else 1] = p_on * 0.7
            ev[f_on, 1 if is_db else 2] = p_on * 0.3
            ev[f_off, 0] = 1.0 - p_off
            ev[f_off, 1] = p_off * 0.85
            ev[f_off, 2] = p_off * 0.15
        else:
            p_on = 0.90
            ev[f_on, 0] = 1.0 - p_on
            ev[f_on, 2 if is_db else 1] = p_on * 0.8 if is_db else p_on * 0.1
            ev[f_on, 1 if is_db else 2] = p_on * 0.2 if is_db else p_on * 0.9

    # Phase signal: cos(u) strong at true beats only when clear_phase=True, else weak/ambiguous in opening.
    t_frames = np.arange(n_frames, dtype=np.float64) * FRAME_HOP_SEC
    phase_rad = 2.0 * np.pi * ((t_frames - 0.36) / ibi_sec)
    if clear_phase:
        ph[:, 1] = np.cos(phase_rad).astype(np.float32)
        ph[:, 0] = np.sin(phase_rad).astype(np.float32)
    else:
        amb_frames = min(n_frames, int(round((0.36 + n_ambiguous_beats * ibi_sec) * FRAME_RATE_HZ)))
        ph[:amb_frames, 1] = (0.20 * np.cos(phase_rad[:amb_frames])).astype(np.float32)
        ph[:amb_frames, 0] = (0.20 * np.sin(phase_rad[:amb_frames])).astype(np.float32)
        ph[amb_frames:, 1] = np.cos(phase_rad[amb_frames:]).astype(np.float32)
        ph[amb_frames:, 0] = np.sin(phase_rad[amb_frames:]).astype(np.float32)

    ibi_bin = ibi_sec_to_bin(ibi_sec)
    ks = np.arange(NUM_IBI_BINS, dtype=np.float64)
    ibi_dist = np.exp(-0.5 * ((ks - ibi_bin) / 0.8) ** 2)
    ibi_dist /= ibi_dist.sum()
    ibi_probs = np.repeat(ibi_dist[None, :].astype(np.float32), n_frames, axis=0)

    grp_logits = np.full((n_tok, NUM_PULSE_GROUPINGS), -4.0, dtype=np.float32)
    grp_logits[:, 2] = 3.5  # 4-sim (4/4)
    grp_logits[:, 0] = 2.0  # 2-sim competing runner-up
    wts_logits = np.full((n_tok, NUM_WRITTEN_TS), -4.0, dtype=np.float32)
    wts_logits[:, WRITTEN_TS_TO_ID["4/4"]] = 3.5
    wts_logits[:, WRITTEN_TS_TO_ID["2/4"]] = 2.0

    return {
        "event_probs": ev,
        "ibi_probs": ibi_probs,
        "subframe": sf,
        "grouping_logits": grp_logits,
        "written_ts_logits": wts_logits,
        "ts_change_probs": np.full((n_tok,), 0.01, dtype=np.float32),
        "phase_sc": ph,
    }


def _make_notes_on_grid(
    beat_times: Sequence[float],
    *,
    notes_per_beat: int = 2,
    ibi_sec: float = 1.0,
) -> List[NoteEvent]:
    notes: List[NoteEvent] = []
    nid = 0
    for tb in beat_times:
        for si in range(notes_per_beat):
            onset = float(tb) + si * (ibi_sec / max(1, notes_per_beat))
            notes.append(NoteEvent(onset, onset + 0.25, 60 + (nid % 12), 70, f"n_{nid}"))
            nid += 1
    return notes


def test_unambiguous_opening_does_not_emit_phase_candidate() -> None:
    em = _build_synthetic_emissions(duration_sec=20.0, ibi_sec=1.0, clear_phase=True)
    notes = _make_notes_on_grid(np.arange(0.36, 19.0, 1.0), notes_per_beat=2, ibi_sec=1.0)
    cands = reconcile_beats_topk(em, notes=notes, k=4)
    kinds = [c.debug.get("hypothesis_kind") for c in cands]
    assert "opening_phase_half_shift" not in kinds


def test_ambiguous_sparse_opening_emits_and_reserves_slot_at_k2_to_k4() -> None:
    em = _build_synthetic_emissions(duration_sec=22.0, ibi_sec=1.0, n_ambiguous_beats=5, clear_phase=False)
    notes = _make_notes_on_grid(np.arange(0.36, 20.5, 1.0), notes_per_beat=2, ibi_sec=1.0)

    for k in (2, 3, 4):
        cands = reconcile_beats_topk(em, notes=notes, k=k)
        kinds = [c.debug.get("hypothesis_kind") for c in cands]
        assert len(cands) == k
        assert "opening_phase_half_shift" in kinds
        assert kinds[1] == "opening_phase_half_shift"

        prim = cands[0]
        opp = cands[1]
        assert opp.locks == []
        open_shifts = [
            min(abs(float(b) - float(pb)) for pb in prim.beats_sec[:8])
            for b in opp.beats_sec[:4]
        ]
        assert sum(d > 0.20 for d in open_shifts) >= 2


def test_skipped_pickup_sparse_opening_uses_prepended_opening_anchors() -> None:
    em = _build_synthetic_emissions(
        duration_sec=22.0,
        ibi_sec=1.0,
        n_ambiguous_beats=5,
        skipped_opening=True,
        clear_phase=False,
    )
    # Sounded notes begin at 0.36s even if primary skips beats 0..1.
    notes = _make_notes_on_grid(np.arange(0.36, 20.5, 1.0), notes_per_beat=2, ibi_sec=1.0)
    cands = reconcile_beats_topk(em, notes=notes, k=3)
    kinds = [c.debug.get("hypothesis_kind") for c in cands]
    assert "opening_phase_half_shift" in kinds
    opp = cands[1]
    assert float(opp.beats_sec[0]) <= 1.25


def test_is_distinct_grid_preserves_opening_shift_with_downstream_resync() -> None:
    # 40-bar piece (160 beats) where cand shifts only the first 4 beats (bar 0..1) and resyncs downstream.
    base_beats = [float(i) for i in range(160)]
    dbs = list(range(0, 160, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    primary = BeatGridV2(beats_sec=base_beats, downbeat_indices=dbs, metre_segments=seg, tempo_bpm_median=60.0)

    shifted_beats = [0.5, 1.5, 2.5, 3.5] + base_beats[4:]
    opp_cand = BeatGridV2(beats_sec=shifted_beats, downbeat_indices=dbs, metre_segments=seg, tempo_bpm_median=60.0)
    assert _is_distinct_grid(opp_cand, [primary]) is True

    # Removing a single leading beat without changing the opening phase is NOT distinct.
    trimmed_same_phase = BeatGridV2(
        beats_sec=base_beats[1:],
        downbeat_indices=list(range(3, 159, 4)),
        metre_segments=[MetreSegment(0, 39, 2, WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=60.0,
    )
    assert _is_distinct_grid(trimmed_same_phase, [primary]) is False


def test_user_override_locks_respected_by_opening_phase_candidates() -> None:
    em = _build_synthetic_emissions(duration_sec=22.0, ibi_sec=1.0, n_ambiguous_beats=5, clear_phase=False)
    notes = _make_notes_on_grid(np.arange(0.36, 20.5, 1.0), notes_per_beat=2, ibi_sec=1.0)

    # Opening lock must suppress opposite-phase generation over locked beats.
    open_locks = [UserOverrideLock(kind="downbeat", time_sec=0.36)]
    cands_locked = reconcile_beats_topk(em, notes=notes, k=4, locks=open_locks)
    assert all(c.debug.get("hypothesis_kind") != "opening_phase_half_shift" for c in cands_locked)
    for c in cands_locked:
        assert min(abs(db - 0.36) for db in c.downbeats_sec) <= 0.04

    # Downstream beat lock + grouping + written_ts locks still allow opening shift and must be honored.
    late_locks = [
        UserOverrideLock(kind="beat", time_sec=14.36),
        UserOverrideLock(kind="grouping", time_sec=0.0, value=0),
        UserOverrideLock(kind="written_ts", time_sec=0.0, value=WRITTEN_TS_TO_ID["2/4"]),
    ]
    cands_late = reconcile_beats_topk(em, notes=notes, k=3, locks=late_locks)
    assert any(c.debug.get("hypothesis_kind") == "opening_phase_half_shift" for c in cands_late)
    for c in cands_late:
        assert min(abs(b - 14.36) for b in c.beats_sec) <= 0.04
        assert all(seg.pulse_grouping_id == 0 for seg in c.metre_segments)
        assert all(seg.written_ts_id == WRITTEN_TS_TO_ID["2/4"] for seg in c.metre_segments)


def test_disputed_window_selection_isolates_opening_and_ignores_octave_only() -> None:
    # Build 800-note piece over 120s: sparse opening 40 notes in [0..8s], dense agreed tail in [8..120s].
    open_notes = [NoteEvent(0.35 + i * 0.19, 0.50 + i * 0.19, 60 + (i % 7), 64, f"o_{i}") for i in range(40)]
    tail_notes = [NoteEvent(8.50 + i * 0.14, 8.60 + i * 0.14, 62 + (i % 10), 72, f"t_{i}") for i in range(760)]
    notes = open_notes + tail_notes
    pedals = [PedalInterval(0.2, 8.0)]

    beats_p = [float(i) for i in range(120)]
    dbs_p = list(range(0, 120, 4))
    seg_p = [MetreSegment(0, len(dbs_p), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(beats_sec=beats_p, downbeat_indices=dbs_p, metre_segments=seg_p, tempo_bpm_median=60.0)
    g_prim.debug["hypothesis_kind"] = "primary"  # type: ignore[assignment]

    # Global tempo-octave candidate should NOT shrink windows away from representative [beginning, middle].
    beats_oct = [float(i) * 2.0 for i in range(60)]
    dbs_oct = list(range(0, 60, 4))
    g_oct = BeatGridV2(
        beats_sec=beats_oct,
        downbeat_indices=dbs_oct,
        metre_segments=[MetreSegment(0, len(dbs_oct), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)],
        tempo_bpm_median=30.0,
    )
    g_oct.debug["hypothesis_kind"] = "octave_2x_slower"  # type: ignore[assignment]

    rep_w = select_representative_note_windows(notes, pedals)
    oct_w, oct_wt = select_disputed_note_windows(notes, pedals, [g_prim, g_oct])
    assert oct_wt is None
    assert len(oct_w) == len(rep_w) == 2
    assert len(oct_w[0][0]) == len(rep_w[0][0]) == 512

    # Localized opening half-beat shift for bars 0..1 (beats 0..6 shifted), resynced at t=7.0 onward.
    beats_opp = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] + beats_p[7:]
    g_opp = BeatGridV2(beats_sec=beats_opp, downbeat_indices=dbs_p, metre_segments=seg_p, tempo_bpm_median=60.0)
    g_opp.debug["hypothesis_kind"] = "opening_phase_half_shift"  # type: ignore[assignment]

    disp_w, disp_wt = select_disputed_note_windows(notes, pedals, [g_prim, g_opp])
    assert disp_wt == [0.35, 0.65]
    assert len(disp_w) == 2
    # Window 0 focuses on the opening disputed span instead of diluting with 512 notes.
    assert 48 <= len(disp_w[0][0]) < 120
    assert disp_w[0][0][0].onset_sec == open_notes[0].onset_sec
    # Window 1 provides full 512-note middle context.
    assert len(disp_w[1][0]) == 512


class _MockBatchScorer:
    """Single-batch mock Model 2 scorer recording calls and window shapes."""

    def __init__(self) -> None:
        self.calls: List[Tuple[int, int, List[int]]] = []

    def __call__(self, notes: Sequence[NoteEvent], pedals: Sequence[PedalInterval], grid: BeatGridV2):
        raise AssertionError("rerank should use score_batch once instead of per-window fallback")

    def score_batch(
        self,
        windows: Sequence[Tuple[Sequence[NoteEvent], Sequence[PedalInterval]]],
        candidate_grids: Sequence[BeatGridV2],
        *,
        window_weights: Sequence[float] | None = None,
    ):
        self.calls.append((len(candidate_grids), len(windows), [len(w[0]) for w in windows]))
        from scorer.m2.rerank import _aggregate_candidate_window_metrics

        out = []
        note_counts = [float(max(1, len(w[0]))) for w in windows]
        for grid in candidate_grids:
            is_opp = grid.debug.get("hypothesis_kind") == "opening_phase_half_shift"
            win_metrics: List[Tuple[float, float, float, Tuple[float, float, float]]] = []
            for wi, (w_notes, _wp) in enumerate(windows):
                if wi == 0 and len(w_notes) < 200:
                    # Disputed opening window favors opp phase, with noisy small-window scale probs.
                    nll = 0.40 if is_opp else 3.10
                    fb = 0.02 if is_opp else 0.30
                    sp = (0.20, 0.60, 0.20)
                else:
                    # Full/middle agreed window has strong 1x scale probs and tied NLL.
                    nll = 0.85
                    fb = 0.01
                    sp = (0.02, 0.96, 0.02)
                win_metrics.append((nll, fb, 0.0, sp))
            out.append(_aggregate_candidate_window_metrics(win_metrics, note_counts, window_weights))
        return out


def test_rerank_with_disputed_window_recovers_true_phase_in_single_batch() -> None:
    open_notes = [NoteEvent(0.35 + i * 0.19, 0.50 + i * 0.19, 60 + (i % 7), 64, f"o_{i}") for i in range(40)]
    tail_notes = [NoteEvent(8.50 + i * 0.14, 8.60 + i * 0.14, 62 + (i % 10), 72, f"t_{i}") for i in range(760)]
    notes = open_notes + tail_notes

    beats_p = [float(i) for i in range(120)]
    dbs = list(range(0, 120, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(
        beats_sec=beats_p,
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "primary", "comparable_dp_score": 240.0},
    )
    g_opp = BeatGridV2(
        beats_sec=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] + beats_p[7:],
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "opening_phase_half_shift", "comparable_dp_score": 236.0},
    )

    mock = _MockBatchScorer()
    best, diags = rerank_beatgrids_with_model2(
        notes,
        [],
        [g_prim, g_opp],
        mock,
        config=RerankConfig(),
    )
    assert len(mock.calls) == 1
    assert mock.calls[0][1] == 2
    assert mock.calls[0][2][0] < 120 and mock.calls[0][2][1] == 512
    assert best is g_opp
    assert diags[0].hypothesis_kind == "opening_phase_half_shift"
    # Note-count scale aggregation keeps 1x scale dominant even though Window 0 was noisy.
    assert diags[0].scale_probs is not None and diags[0].scale_probs[1] > 0.85


def test_beat_metre_refinement_preserves_opening_phase_beats() -> None:
    em = _build_synthetic_emissions(duration_sec=18.0, ibi_sec=1.0, n_ambiguous_beats=5, clear_phase=False)
    notes = _make_notes_on_grid(np.arange(0.36, 17.0, 1.0), notes_per_beat=2, ibi_sec=1.0)
    cands = reconcile_beats_topk(em, notes=notes, k=3)
    opp_cands = [c for c in cands if c.debug.get("hypothesis_kind") == "opening_phase_half_shift"]
    assert len(opp_cands) == 1

    opp_prep = prepend_opening_beats_for_notes(opp_cands[0], notes)
    n_b = len(opp_prep.beats_sec)
    db_lg = np.full((n_b,), -3.0, dtype=np.float32)
    for i in range(0, n_b, 4):
        db_lg[i] = 3.0
    db_pr = 1.0 / (1.0 + np.exp(-db_lg))
    grp_lg = np.full((n_b, NUM_PULSE_GROUPINGS), -4.0, dtype=np.float32)
    grp_lg[:, 2] = 4.0
    wts_lg = np.full((n_b, NUM_WRITTEN_TS), -4.0, dtype=np.float32)
    wts_lg[:, WRITTEN_TS_TO_ID["4/4"]] = 4.0
    oct_lg = np.full((n_b, 3), -3.0, dtype=np.float32)
    oct_lg[:, 1] = 4.0

    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)

    bm_preds = {
        "downbeat_logits": db_lg,
        "downbeat_probs": db_pr.astype(np.float32),
        "grouping_logits": grp_lg,
        "grouping_probs": _softmax(grp_lg),
        "written_ts_logits": wts_lg,
        "written_ts_probs": _softmax(wts_lg),
        "octave_probs": _softmax(oct_lg),
    }
    refined = refine_grid_with_beat_metre(opp_prep, bm_preds, m1_preds=em, notes=notes)
    assert np.allclose(refined.beats_sec, opp_prep.beats_sec, atol=1e-9)


def test_strong_running_eighth_opening_with_low_margin_does_not_trigger() -> None:
    em = _build_synthetic_emissions(duration_sec=20.0, ibi_sec=1.0, clear_phase=True)
    # Simulate running eighth-note counterpoint where beats have high p_ev=0.76, cos=0.65,
    # while offbeat eighths also carry p_ev=0.52 (small log-odds margin ~1.0, but clear beats).
    n_frames = len(em["event_probs"])
    for bi in range(4):
        tb = 0.36 + bi * 1.0
        f_on = int(round(tb * FRAME_RATE_HZ))
        f_off = int(round((tb + 0.5) * FRAME_RATE_HZ))
        if f_on < n_frames:
            em["event_probs"][f_on] = [0.24, 0.70, 0.06]
        if f_off < n_frames:
            em["event_probs"][f_off] = [0.48, 0.48, 0.04]
        em["phase_sc"][max(0, f_on - 1) : min(n_frames, f_on + 2), 1] = 0.65
    notes = _make_notes_on_grid(np.arange(0.36, 19.0, 1.0), notes_per_beat=2, ibi_sec=1.0)
    cands = reconcile_beats_topk(em, notes=notes, k=4)
    assert all(c.debug.get("hypothesis_kind") != "opening_phase_half_shift" for c in cands)


def test_disputed_window_ignores_grouping_candidates_and_protects_dense_context() -> None:
    # Dense fast opening: 140 notes in first 3.5s, 700 notes later (total 840 notes).
    dense_notes = [NoteEvent(0.20 + i * 0.025, 0.28 + i * 0.025, 60 + (i % 12), 70, f"d_{i}") for i in range(140)]
    tail_notes = [NoteEvent(4.00 + i * 0.08, 4.10 + i * 0.08, 62 + (i % 10), 70, f"t_{i}") for i in range(700)]
    notes = dense_notes + tail_notes

    beats_p = [0.20 + i * 0.40 for i in range(140)]
    dbs_p = list(range(0, 140, 4))
    seg4 = [MetreSegment(0, len(dbs_p), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(
        beats_sec=beats_p,
        downbeat_indices=dbs_p,
        metre_segments=seg4,
        tempo_bpm_median=150.0,
        debug={"hypothesis_kind": "primary"},
    )

    # Same-tempo grouping_3-sim with different pickup beats must NOT shrink windows.
    dbs_3 = list(range(1, 139, 3))
    g_grp = BeatGridV2(
        beats_sec=[0.60 + i * 0.40 for i in range(139)],
        downbeat_indices=dbs_3,
        metre_segments=[MetreSegment(0, len(dbs_3), 1, WRITTEN_TS_TO_ID["3/4"], 1.0)],
        tempo_bpm_median=150.0,
        debug={"hypothesis_kind": "grouping_3-sim"},
    )
    w_grp, wt_grp = select_disputed_note_windows(notes, [], [g_prim, g_grp])
    assert wt_grp is None
    assert len(w_grp[0][0]) == 512

    # Short fast dispute (<5.5s) enforces >= 96-note context instead of tiny 48-note slice.
    g_opp = BeatGridV2(
        beats_sec=[0.40, 0.80, 1.20] + beats_p[3:],
        downbeat_indices=dbs_p,
        metre_segments=seg4,
        tempo_bpm_median=150.0,
        debug={"hypothesis_kind": "opening_phase_half_shift"},
    )
    w_disp, wt_disp = select_disputed_note_windows(notes, [], [g_prim, g_opp])
    assert wt_disp == [0.35, 0.65]
    assert 96 <= len(w_disp[0][0]) < 512


def test_legacy_duck_typed_score_batch_without_window_weights() -> None:
    open_notes = [NoteEvent(0.35 + i * 0.19, 0.50 + i * 0.19, 60 + (i % 7), 64, f"o_{i}") for i in range(40)]
    tail_notes = [NoteEvent(8.50 + i * 0.14, 8.60 + i * 0.14, 62 + (i % 10), 72, f"t_{i}") for i in range(760)]
    notes = open_notes + tail_notes
    beats_p = [float(i) for i in range(120)]
    dbs = list(range(0, 120, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(
        beats_sec=beats_p,
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "primary", "comparable_dp_score": 240.0},
    )
    g_opp = BeatGridV2(
        beats_sec=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] + beats_p[7:],
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "opening_phase_half_shift", "comparable_dp_score": 236.0},
    )

    class _LegacyBatchScorer:
        def __call__(self, w_notes, w_pedals, grid):
            raise AssertionError("should call score_batch")

        def score_batch(self, windows, candidate_grids):
            out = []
            for g in candidate_grids:
                is_opp = g.debug.get("hypothesis_kind") == "opening_phase_half_shift"
                w_notes = windows[0][0]
                if len(w_notes) < 200:
                    out.append((0.35 if is_opp else 3.20, 0.01 if is_opp else 0.35, 0.0, (0.1, 0.8, 0.1)))
                else:
                    out.append((0.80, 0.01, 0.0, (0.02, 0.96, 0.02)))
            return out

    best, _diags = rerank_beatgrids_with_model2(notes, [], [g_prim, g_opp], _LegacyBatchScorer())
    assert best is g_opp


def test_disputed_window_falls_back_cleanly_on_trailing_rest_disagreement() -> None:
    # Notes end at t=40s, while trailing rest beats at t=95..100s disagree.
    notes = [NoteEvent(0.30 + i * 0.50, 0.45 + i * 0.50, 60 + (i % 12), 68, f"n_{i}") for i in range(80)]
    beats_p = [float(i) for i in range(105)]
    beats_t = beats_p[:95] + [95.5, 96.5, 97.5, 98.5, 99.5] + beats_p[100:]
    dbs = list(range(0, 104, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(beats_sec=beats_p, downbeat_indices=dbs, metre_segments=seg, tempo_bpm_median=60.0)
    g_trail = BeatGridV2(
        beats_sec=beats_t,
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "opening_phase_half_shift"},
    )
    w_disp, wt_disp = select_disputed_note_windows(notes, [], [g_prim, g_trail])
    rep_w = select_representative_note_windows(notes, [])
    assert wt_disp is None
    assert len(w_disp) == len(rep_w)


def test_opening_phase_candidate_rejects_tempo_octave_drift() -> None:
    em = _build_synthetic_emissions(duration_sec=20.0, ibi_sec=1.0, n_ambiguous_beats=5, clear_phase=False)
    beats = [0.36 + i * 1.0 for i in range(18)]
    dbs = list(range(0, 18, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    primary = BeatGridV2(beats_sec=beats, downbeat_indices=dbs, metre_segments=seg, tempo_bpm_median=60.0)

    def _drifted_run(_locks, _cfg, _kind):
        return BeatGridV2(
            beats_sec=[0.86 + i * 0.5 for i in range(32)],
            downbeat_indices=list(range(0, 32, 4)),
            metre_segments=[MetreSegment(0, 8, 2, WRITTEN_TS_TO_ID["4/4"], 1.0)],
            tempo_bpm_median=120.0,
        )

    assert (
        _build_opening_phase_half_shift_candidate(
            primary,
            primary,
            1.0,
            em,
            [],
            ReconcilerConfig(),
            _drifted_run,
        )
        is None
    )


def test_weight_aware_score_batch_propagates_value_error() -> None:
    open_notes = [NoteEvent(0.35 + i * 0.19, 0.50 + i * 0.19, 60 + (i % 7), 64, f"o_{i}") for i in range(40)]
    tail_notes = [NoteEvent(8.50 + i * 0.14, 8.60 + i * 0.14, 62 + (i % 10), 72, f"t_{i}") for i in range(760)]
    notes = open_notes + tail_notes
    beats_p = [float(i) for i in range(120)]
    dbs = list(range(0, 120, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(beats_sec=beats_p, downbeat_indices=dbs, metre_segments=seg, tempo_bpm_median=60.0)
    g_opp = BeatGridV2(
        beats_sec=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] + beats_p[7:],
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "opening_phase_half_shift"},
    )

    class _FailingBatchScorer:
        def __call__(self, w_notes, w_pedals, grid):
            raise AssertionError("should not silently fall back")

        def score_batch(self, windows, candidate_grids, *, window_weights=None):
            raise ValueError("boom in weight-aware score_batch")

    with pytest.raises(ValueError, match="boom in weight-aware score_batch"):
        rerank_beatgrids_with_model2(notes, [], [g_prim, g_opp], _FailingBatchScorer())


def test_disputed_window_handles_empty_leading_rest_and_candidate_order() -> None:
    # Leading rest until t=5.0s: beats 0..2 disagree within [0.0..2.5s] where NO notes exist -> fallback.
    notes = [NoteEvent(5.0 + i * 0.15, 5.1 + i * 0.15, 60 + (i % 10), 68, f"n_{i}") for i in range(600)]
    beats_p = [0.5 + i * 1.0 for i in range(100)]
    beats_lead_rest = [0.2, 1.2, 2.2] + beats_p[3:]
    dbs = list(range(0, 100, 4))
    seg = [MetreSegment(0, len(dbs), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_prim = BeatGridV2(
        beats_sec=beats_p,
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "primary"},
    )
    g_rest_opp = BeatGridV2(
        beats_sec=beats_lead_rest,
        downbeat_indices=dbs,
        metre_segments=seg,
        tempo_bpm_median=60.0,
        debug={"hypothesis_kind": "opening_phase_half_shift"},
    )
    w_rest, wt_rest = select_disputed_note_windows(notes, [], [g_prim, g_rest_opp])
    assert wt_rest is None
    assert len(w_rest) == 2

    # Candidate ordering invariance: placing octave_2x_slower first must NOT mask opening dispute.
    open_notes = [NoteEvent(0.35 + i * 0.19, 0.50 + i * 0.19, 60 + (i % 7), 64, f"o_{i}") for i in range(40)]
    tail_notes = [NoteEvent(8.50 + i * 0.14, 8.60 + i * 0.14, 62 + (i % 10), 72, f"t_{i}") for i in range(760)]
    full_notes = open_notes + tail_notes
    beats_0 = [float(i) for i in range(120)]
    dbs_0 = list(range(0, 120, 4))
    seg_0 = [MetreSegment(0, len(dbs_0), 2, WRITTEN_TS_TO_ID["4/4"], 1.0)]
    g_p0 = BeatGridV2(beats_sec=beats_0, downbeat_indices=dbs_0, metre_segments=seg_0, tempo_bpm_median=60.0, debug={"hypothesis_kind": "primary"})
    g_o0 = BeatGridV2(beats_sec=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5] + beats_0[7:], downbeat_indices=dbs_0, metre_segments=seg_0, tempo_bpm_median=60.0, debug={"hypothesis_kind": "opening_phase_half_shift"})
    g_oct = BeatGridV2(beats_sec=[float(i) * 2.0 for i in range(60)], downbeat_indices=list(range(0, 60, 4)), metre_segments=[MetreSegment(0, 15, 2, WRITTEN_TS_TO_ID["4/4"], 1.0)], tempo_bpm_median=30.0, debug={"hypothesis_kind": "octave_2x_slower"})

    w_a, wt_a = select_disputed_note_windows(full_notes, [], [g_p0, g_o0, g_oct])
    w_b, wt_b = select_disputed_note_windows(full_notes, [], [g_oct, g_o0, g_p0])
    assert wt_a == wt_b == [0.35, 0.65]
    assert [len(x[0]) for x in w_a] == [len(x[0]) for x in w_b]

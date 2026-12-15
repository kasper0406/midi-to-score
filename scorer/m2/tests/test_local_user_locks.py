"""Focused unit tests for local UserOverrideLock enforcement across all 5 inference paths."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scorer.m2 import beat_metre_nnx, eval_m2, reconciler, train_model2
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock
from scorer.m2.reconciler import (
    ReconcilerConfig,
    _parse_user_locks,
    _respects_user_locks,
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    reconcile_beats_topk,
)
from scorer.m2.vocab import (
    FRAME_RATE_HZ,
    M1_STRIDE,
    M2_VOICE_LOGITS,
    M2_WINDOW_NOTES,
    NUM_DURATION_CLASSES,
    NUM_IBI_BINS,
    NUM_ONSET_CLASSES,
    NUM_SPELLING_STEPS,
    PULSE_GROUPING_BEATS_PER_BAR,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_DEFAULT_GROUPING,
    WRITTEN_TS_NAMES,
    WRITTEN_TS_TO_ID,
    ibi_sec_to_soft_target,
    written_ts_quarters_per_beat,
)
from scorer.types import NoteEvent, TimeSignature


def _make_emissions(
    beat_times: list[float],
    db_indices: set[int],
    *,
    grouping_id: int = 2,
    written_ts_id: int = 0,
    total_dur_sec: float | None = None,
) -> dict[str, np.ndarray]:
    dur = total_dur_sec if total_dur_sec is not None else (max(beat_times) + 1.0)
    n_f = int(round(dur * FRAME_RATE_HZ))
    n_tok = max(1, (n_f + M1_STRIDE - 1) // M1_STRIDE)

    ev = np.zeros((n_f, 3), dtype=np.float32)
    ev[:, 0] = 0.985
    ev[:, 1] = 0.010
    ev[:, 2] = 0.005
    sub = np.zeros((n_f,), dtype=np.float32)
    ibi = np.full((n_f, NUM_IBI_BINS), 1.0 / NUM_IBI_BINS, dtype=np.float32)

    for k, t_sec in enumerate(beat_times):
        dt = (
            beat_times[k + 1] - t_sec
            if k + 1 < len(beat_times)
            else (t_sec - beat_times[k - 1] if k > 0 else 0.5)
        )
        soft = ibi_sec_to_soft_target(max(0.15, float(dt)), sigma_bins=0.8)
        f = int(round(t_sec * FRAME_RATE_HZ))
        if 0 <= f < n_f:
            if k in db_indices:
                ev[f] = [0.04, 0.10, 0.86]
            else:
                ev[f] = [0.08, 0.86, 0.06]
            sub[f] = (t_sec * FRAME_RATE_HZ) - f
            ibi[f] = soft

    grp = np.full((n_tok, 10), -3.0, dtype=np.float32)
    grp[:, grouping_id] = 3.0
    wts = np.full((n_tok, len(WRITTEN_TS_NAMES)), -3.0, dtype=np.float32)
    wts[:, written_ts_id] = 3.0
    chg = np.full((n_tok,), 0.01, dtype=np.float32)
    return {
        "event_probs": ev,
        "subframe": sub,
        "ibi_probs": ibi,
        "grouping_logits": grp,
        "written_ts_logits": wts,
        "ts_change_probs": chg,
    }


def _make_bm_preds(
    n_b: int,
    *,
    db_indices: set[int] | None = None,
    grouping_id: int = 2,
    written_ts_id: int = 0,
    octave_probs_mat: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if db_indices is None:
        bpb = max(1, int(PULSE_GROUPING_BEATS_PER_BAR[grouping_id]))
        db_indices = {i for i in range(n_b) if i % bpb == 0}
    db_p = np.full((n_b,), 0.03, dtype=np.float32)
    for bi in db_indices:
        if 0 <= bi < n_b:
            db_p[bi] = 0.94
    db_lg = np.log(db_p / (1.0 - db_p)).astype(np.float32)

    grp_lg = np.full((n_b, 10), -3.5, dtype=np.float32)
    grp_lg[:, grouping_id] = 3.5
    grp_e = np.exp(grp_lg - np.max(grp_lg, axis=-1, keepdims=True))
    grp_p = (grp_e / np.sum(grp_e, axis=-1, keepdims=True)).astype(np.float32)

    wts_lg = np.full((n_b, len(WRITTEN_TS_NAMES)), -3.5, dtype=np.float32)
    wts_lg[:, written_ts_id] = 3.5

    if octave_probs_mat is None:
        oct_p = np.tile([0.05, 0.90, 0.05], (n_b, 1)).astype(np.float32)
    else:
        oct_p = octave_probs_mat.astype(np.float32)
    oct_lg = np.log(np.clip(oct_p, 1e-4, 1.0)).astype(np.float32)

    return {
        "downbeat_probs": db_p,
        "downbeat_logits": db_lg,
        "grouping_logits": grp_lg,
        "grouping_probs": grp_p,
        "written_ts_logits": wts_lg,
        "octave_probs": oct_p,
        "octave_logits": oct_lg,
    }


def _make_grid(
    beats_sec: list[float],
    downbeat_indices: list[int],
    grouping_id: int,
    written_ts_id: int,
    *,
    locks: list[UserOverrideLock] | None = None,
) -> BeatGridV2:
    n_bars = max(1, len(downbeat_indices))
    seg = MetreSegment(
        start_bar=0,
        end_bar=n_bars,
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


def test_1_beat_lock_does_not_suppress_bm_refinement(monkeypatch):
    """A single `beat` lock pins that beat without disabling BeatMetre metre refinement on unlocked bars."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]

    beats = [0.5 + 0.5 * i for i in range(24)]
    em = _make_emissions(beats, {0, 4, 8, 12, 16, 20}, grouping_id=g_4sim, written_ts_id=w_4_4)
    notes = [NoteEvent(t, t + 0.3, 60, 80, "s0") for t in beats]

    monkeypatch.setattr(eval_m2, "trim_performance_silence", lambda n, p, **_kw: (n, p, 0.0))
    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((len(em["event_probs"]), 10), np.float32))
    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: em)
    monkeypatch.setattr(
        eval_m2,
        "predict_beat_metre",
        lambda _m, _n, _p, b_sec, **_kw: _make_bm_preds(
            len(b_sec),
            db_indices={i for i in range(len(b_sec)) if i % 3 == 0},
            grouping_id=g_3sim,
            written_ts_id=w_3_4,
        ),
    )

    locked_beat_t = 3.0
    locks = [UserOverrideLock(kind="beat", time_sec=locked_beat_t)]
    grid = eval_m2.infer_production_beatgrid(
        notes,
        [],
        model1=None,
        model1_extra={},
        beat_metre_model=object(),
        locks=locks,
    )
    assert any(abs(b - locked_beat_t) <= 0.05 for b in grid.beats_sec)
    assert grid.debug.get("beat_metre_refined", 0.0) == 1.0
    assert all(seg.pulse_grouping_id == g_3sim and seg.written_ts_id == w_3_4 for seg in grid.metre_segments)
    assert _respects_user_locks(grid, locks)


def test_2_mid_piece_downbeat_lock_enforced_locally():
    """Mid-piece `downbeat` lock shifts phase at the locked bar while keeping unlocked bars in natural metre."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    beats = [0.5 * i for i in range(24)]
    inc_dbs = [0, 4, 8, 12, 16, 20]
    grid = _make_grid(beats, inc_dbs, g_4sim, w_4_4)
    bm_preds = _make_bm_preds(len(beats), db_indices=set(inc_dbs), grouping_id=g_4sim, written_ts_id=w_4_4)
    em = _make_emissions(beats, set(inc_dbs), grouping_id=g_4sim, written_ts_id=w_4_4)

    locks = [UserOverrideLock(kind="downbeat", time_sec=5.0)]  # beat index 10 (normally ph=2 in 4-sim!)
    refined = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm_preds, m1_preds=em, locks=locks)

    assert 10 in refined.downbeat_indices
    assert 0 in refined.downbeat_indices
    assert 4 in refined.downbeat_indices
    assert all(seg.pulse_grouping_id == g_4sim for seg in refined.metre_segments)
    assert _respects_user_locks(refined, locks)


def test_3_scoped_grouping_lock_does_not_leak():
    """A short scoped `grouping` lock is honored locally without forcing unlocked bars away from BM's preference."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    beats = [0.5 * i for i in range(40)]  # 20.0 s
    inc_dbs = list(range(0, 40, 4))
    grid = _make_grid(beats, inc_dbs, g_4sim, w_4_4)
    bm_preds = _make_bm_preds(len(beats), db_indices=set(inc_dbs), grouping_id=g_4sim, written_ts_id=w_4_4)
    em = _make_emissions(beats, set(inc_dbs), grouping_id=g_4sim, written_ts_id=w_4_4)

    # Lock only [4.0, 7.0) (~6 beats = 2 bars of 3-sim, shorter than min_dwell_bars=6)
    locks = [UserOverrideLock(kind="grouping", time_sec=4.0, end_time_sec=7.0, value=g_3sim)]
    refined = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm_preds, m1_preds=em, locks=locks)

    assert _respects_user_locks(refined, locks)
    # Unlocked opening and closing bars must stay 4-sim (no global leak!)
    assert refined.segment_at_beat(0).pulse_grouping_id == g_4sim
    assert refined.segment_at_beat(len(beats) - 1).pulse_grouping_id == g_4sim


def test_4_written_ts_compatible_nondefault_grouping_both_orders():
    """`written_ts=3/8` paired with `grouping=1-sim` succeeds in either lock order and in BM DP."""
    g_1sim = PULSE_GROUPING_TO_ID["1-sim"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_3_8 = WRITTEN_TS_TO_ID["3/8"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]
    assert WRITTEN_TS_DEFAULT_GROUPING["3/8"] == "3-sim"

    n_frames = 800
    lk_g = UserOverrideLock(kind="grouping", time_sec=2.0, end_time_sec=5.0, value=g_1sim)
    lk_w = UserOverrideLock(kind="written_ts", time_sec=2.0, end_time_sec=5.0, value=w_3_8)

    _, _, gl_ab, _ = _parse_user_locks([lk_g, lk_w], n_frames)
    _, _, gl_ba, _ = _parse_user_locks([lk_w, lk_g], n_frames)
    assert gl_ab == gl_ba
    assert any(g == g_1sim for _, _, g in gl_ab)
    assert all(g == g_1sim for _, _, g in gl_ab)

    # Scoped 3/8 written_ts lock + explicit 1-sim grouping in refine_grid_with_beat_metre (against strong 3-sim / 3/4 BM logits)
    beats = [0.5 * i for i in range(24)]
    inc_dbs = list(range(0, 24, 3))
    grid = _make_grid(beats, inc_dbs, g_3sim, w_3_4)
    bm_preds = _make_bm_preds(len(beats), db_indices=set(inc_dbs), grouping_id=g_3sim, written_ts_id=w_3_4)
    em = _make_emissions(beats, set(inc_dbs), grouping_id=g_3sim, written_ts_id=w_3_4)

    refined = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm_preds, m1_preds=em, locks=[lk_w, lk_g])
    assert _respects_user_locks(refined, [lk_w, lk_g])
    for bi, bt in enumerate(refined.beats_sec):
        if 2.0 <= bt < 5.0 - 0.03:
            seg = refined.segment_at_beat(bi)
            assert seg.pulse_grouping_id == g_1sim
            assert seg.written_ts_id == w_3_8
    assert refined.segment_at_beat(0).written_ts_id == w_3_4
    assert refined.segment_at_beat(len(beats) - 1).written_ts_id == w_3_4

    # Also test written_ts=3/8 alone when BM logits prefer 1-sim inside [2.0, 5.0)
    bm_1sim = _make_bm_preds(len(beats), db_indices=set(inc_dbs), grouping_id=g_3sim, written_ts_id=w_3_4)
    for bi, bt in enumerate(beats):
        if 2.0 <= bt < 5.0:
            bm_1sim["grouping_logits"][bi, :] = -3.5
            bm_1sim["grouping_logits"][bi, g_1sim] = 4.0
    ge = np.exp(bm_1sim["grouping_logits"] - np.max(bm_1sim["grouping_logits"], axis=-1, keepdims=True))
    bm_1sim["grouping_probs"] = (ge / np.sum(ge, axis=-1, keepdims=True)).astype(np.float32)

    refined_wts_only = beat_metre_nnx.refine_grid_with_beat_metre(
        grid, bm_1sim, m1_preds=em, locks=[lk_w], min_dwell_bars=2
    )
    assert _respects_user_locks(refined_wts_only, [lk_w])


def test_5_conflicting_overlapping_locks_fail_closed():
    """Conflicting overlapping locks raise ValueError in reconciler, BM refinement, and short-piece fallback."""
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_6_8 = WRITTEN_TS_TO_ID["6/8"]

    bad_lock_pairs = [
        [
            UserOverrideLock("grouping", 1.0, 4.0, value=g_3sim),
            UserOverrideLock("grouping", 3.0, 6.0, value=g_4sim),
        ],
        [
            UserOverrideLock("written_ts", 1.0, 4.0, value=w_3_4),
            UserOverrideLock("written_ts", 3.5, 5.5, value=w_4_4),
        ],
        [
            UserOverrideLock("tempo_scale", 0.0, 4.0, value=0.5),
            UserOverrideLock("tempo_scale", 2.0, 6.0, value=2.0),
        ],
        [
            UserOverrideLock("grouping", 0.0, 5.0, value=g_4sim),
            UserOverrideLock("written_ts", 2.0, 4.0, value=w_3_4),
        ],
        [
            UserOverrideLock("grouping", 0.0, 5.0, value=PULSE_GROUPING_TO_ID["1-sim"]),
            UserOverrideLock("written_ts", 2.0, 4.0, value=w_6_8),
        ],
        [UserOverrideLock("downbeat", float("nan"))],
        [UserOverrideLock("tempo_scale", 0.0, 2.0, value=0.0)],
    ]

    beats = [0.5 * i for i in range(16)]
    grid = _make_grid(beats, [0, 4, 8, 12], g_4sim, w_4_4)
    bm_preds = _make_bm_preds(len(beats), db_indices={0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    short_notes = [NoteEvent(0.1, 0.2, 60, 80, "s0"), NoteEvent(6.4, 6.5, 64, 80, "s0")]
    short_em = _make_emissions([0.0, 0.5], {0}, total_dur_sec=0.10)

    for pair in bad_lock_pairs:
        with pytest.raises(ValueError):
            _parse_user_locks(pair, 1000)
        with pytest.raises(ValueError):
            beat_metre_nnx.refine_grid_with_beat_metre(grid, bm_preds, locks=pair)
        # Note: shift_user_locks intentionally drops NaN locks in infer_production_beatgrid (test_m2.py contract),
        # while all finite conflicting / invalid-value locks within horizon fail closed in short-piece fallback.
        if all(np.isfinite(lk.time_sec) for lk in pair):
            with pytest.raises(ValueError):
                eval_m2.infer_production_beatgrid(
                    short_notes, [], precomputed_emissions=short_em, locks=pair
                )


def test_6_tempo_scale_respects_and_local_octave_clipping(monkeypatch):
    """`tempo_scale` is checked by `_respects_user_locks`, honored in reconciler, and clipped in 2-pass octave repair."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]

    # (a) _respects_user_locks distinguishes satisfied vs violated tempo_scale against reference_grid or emissions
    beats_mixed = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
    grid_mixed = _make_grid(beats_mixed, [0, 4, 8, 12], g_4sim, w_4_4)
    ref_grid = _make_grid([0.5 * i for i in range(12)], [0, 4, 8], g_4sim, w_4_4)
    good_ts_lock = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=2.0, value=2.0)]
    bad_ts_lock = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=2.0, value=0.5)]
    assert _respects_user_locks(grid_mixed, good_ts_lock, reference_grid=ref_grid) is True
    assert _respects_user_locks(grid_mixed, bad_ts_lock, reference_grid=ref_grid) is False

    # (b) Reconciler enforces scoped tempo_scale lock cleanly (with half-beat sub-events & 0.5s IBI target)
    beats_sub = [0.4 + 0.25 * i for i in range(16)] + [4.4 + 0.5 * i for i in range(20)]
    em = _make_emissions(beats_sub, {0, 8, 16, 20, 24, 28, 32}, grouping_id=g_4sim, written_ts_id=w_4_4)
    soft_half_sec = ibi_sec_to_soft_target(0.5, sigma_bins=0.8)
    for k, t_sec in enumerate(beats_sub):
        f = int(round(t_sec * FRAME_RATE_HZ))
        if 0 <= f < len(em["ibi_probs"]):
            em["ibi_probs"][f] = soft_half_sec
            if t_sec < 4.4 and (k % 2 == 1):
                em["event_probs"][f] = [0.15, 0.78, 0.07]
    ts_locks = [UserOverrideLock(kind="tempo_scale", time_sec=0.4, end_time_sec=4.4, value=2.0)]
    rec_grid = reconcile_beats_semi_markov(em, locks=ts_locks)
    assert _respects_user_locks(rec_grid, ts_locks, emissions=em)
    in_ibis = [
        rec_grid.beats_sec[i + 1] - rec_grid.beats_sec[i]
        for i in range(len(rec_grid.beats_sec) - 1)
        if 0.4 <= 0.5 * (rec_grid.beats_sec[i] + rec_grid.beats_sec[i + 1]) < 4.4
    ]
    out_ibis = [
        rec_grid.beats_sec[i + 1] - rec_grid.beats_sec[i]
        for i in range(len(rec_grid.beats_sec) - 1)
        if 0.5 * (rec_grid.beats_sec[i] + rec_grid.beats_sec[i + 1]) >= 4.4
    ]
    assert len(in_ibis) >= 4 and len(out_ibis) >= 4
    assert np.median(in_ibis) < 0.7 * np.median(out_ibis)

    # (c) repair_grid_local_octaves_two_pass clips auto locks around user tempo_scale/downbeat locks instead of aborting
    beats_rep = [0.5 * i for i in range(24)]  # 0.0 .. 11.5s
    grid_rep = _make_grid(beats_rep, [0, 4, 8, 12, 16, 20], g_4sim, w_4_4)
    oct_p_bad = np.tile([0.92, 0.05, 0.03], (len(beats_rep), 1)).astype(np.float32)  # proposes 2.0x everywhere
    bm_rep = _make_bm_preds(len(beats_rep), grouping_id=g_4sim, written_ts_id=w_4_4, octave_probs_mat=oct_p_bad)
    em_rep = _make_emissions(beats_rep, {0, 4, 8, 12, 16, 20}, grouping_id=g_4sim, written_ts_id=w_4_4)

    captured_locks: list[list[UserOverrideLock]] = []
    double_beats = [0.5 * i for i in range(8)] + [4.0 + 0.25 * i for i in range(31)]
    grid_pass2 = _make_grid(double_beats, [0, 4, 8, 12, 16, 20, 24, 28, 32, 36], g_4sim, w_4_4)

    def _fake_reconcile(_em, *, locks=(), **_kw):
        captured_locks.append(list(locks))
        return grid_pass2

    monkeypatch.setattr(reconciler, "reconcile_beats_semi_markov", _fake_reconcile)
    monkeypatch.setattr(
        beat_metre_nnx,
        "predict_beat_metre",
        lambda _m, _n, _p, b_sec, **_kw: _make_bm_preds(len(b_sec), grouping_id=g_4sim, written_ts_id=w_4_4),
    )

    user_locks = [
        UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=4.0, value=1.0),
        UserOverrideLock(kind="downbeat", time_sec=2.0),
    ]
    out_g, _, repaired = beat_metre_nnx.repair_grid_local_octaves_two_pass(
        grid_rep,
        bm_rep,
        em_rep,
        [NoteEvent(t, t + 0.2, 60, 80, "s0") for t in beats_rep],
        [],
        object(),
        ReconcilerConfig(),
        locks=user_locks,
    )
    assert repaired is True
    assert len(captured_locks) == 1
    auto_locks = [lk for lk in captured_locks[0] if lk not in user_locks]
    assert len(auto_locks) == 1
    assert auto_locks[0].time_sec >= 4.0 - 1e-6
    assert out_g.locks == user_locks
    assert _respects_user_locks(out_g, user_locks)


def test_7_prepend_opening_and_m2_negative_lead_with_locks(monkeypatch):
    """Opening prepends respect nearby locks without blocking negative-lead preservation for mid-piece locks."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]

    # (a) prepend_opening_beats_for_notes preserves prepend under mid-piece lock, blocks under opening lock
    beats = [1.5 + 0.5 * i for i in range(12)]
    grid = _make_grid(beats, [0, 4, 8], g_4sim, w_4_4)
    notes_lead = [NoteEvent(0.2, 0.4, 60, 80, "s0")] + [NoteEvent(t, t + 0.3, 62, 80, "s0") for t in beats]

    mid_db_lock = [UserOverrideLock(kind="downbeat", time_sec=3.5)]
    prep_mid = prepend_opening_beats_for_notes(grid, notes_lead, locks=mid_db_lock)
    assert len(prep_mid.beats_sec) > len(grid.beats_sec)
    assert _respects_user_locks(prep_mid, mid_db_lock)

    open_beat_lock = [UserOverrideLock(kind="beat", time_sec=1.5)]
    prep_open = prepend_opening_beats_for_notes(grid, notes_lead, locks=open_beat_lock)
    assert len(prep_open.beats_sec) == len(grid.beats_sec)
    assert _respects_user_locks(prep_open, open_beat_lock)

    open_span_lock = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=3.0, value=2.0)]
    prep_span = prepend_opening_beats_for_notes(grid, notes_lead, locks=open_span_lock)
    assert len(prep_span.beats_sec) == len(grid.beats_sec)

    # (b) decode_piece_with_model2 negative-lead preservation with mid-piece vs opening locks
    notes_m2 = [
        NoteEvent(0.6, 0.9, 60, 80, "s0"),
        NoteEvent(1.0, 1.4, 62, 80, "s0"),
        NoteEvent(1.5, 1.9, 64, 80, "s0"),
        NoteEvent(3.0, 3.4, 65, 80, "s0"),
        NoteEvent(3.5, 3.9, 67, 80, "s0"),
    ]
    beats_m2 = [1.0 + 0.5 * i for i in range(12)]

    def _fake_pass1(_p1, x, _m):
        bsz = int(x.shape[0])
        on = np.full((bsz, M2_WINDOW_NOTES, NUM_ONSET_CLASSES), -5.0, dtype=np.float32)
        on[:, :, 0] = 5.0
        st = np.zeros((bsz, M2_WINDOW_NOTES, 2), dtype=np.float32)
        st[:, :, 0] = 3.0
        sc = np.zeros((bsz, 3), dtype=np.float32)
        sc[:, 1] = 3.0
        return {"onset_logits": on, "staff_logits": st, "scale_logits": sc}

    def _fake_pass2(_p2, x, _m):
        bsz = int(x.shape[0])
        du = np.full((bsz, M2_WINDOW_NOTES, NUM_DURATION_CLASSES), -3.0, dtype=np.float32)
        du[:, :, 4] = 3.0
        dl = np.zeros((bsz, M2_WINDOW_NOTES), dtype=np.float32)
        sp = np.zeros((bsz, M2_WINDOW_NOTES, NUM_SPELLING_STEPS), dtype=np.float32)
        vo = np.full((bsz, M2_WINDOW_NOTES, M2_VOICE_LOGITS), -3.0, dtype=np.float32)
        vo[:, :, -2] = 3.0
        return {"duration_logits": du, "duration_log_q": dl, "spelling_logits": sp, "voice_logits": vo}

    monkeypatch.setattr(train_model2, "predict_batch_pass1", _fake_pass1)
    monkeypatch.setattr(train_model2, "predict_batch_pass2", _fake_pass2)
    dummy_m2 = SimpleNamespace(
        config=SimpleNamespace(shared_encoder=False),
        pass1=SimpleNamespace(config=SimpleNamespace()),
        pass2=SimpleNamespace(config=SimpleNamespace(pass2_extra_dim=20, pass2_input_dim=84, full_window_voice_pointer=False, voice_lookback=16)),
    )

    mid_locks = [UserOverrideLock(kind="downbeat", time_sec=3.0)]
    g_mid = _make_grid(beats_m2, [0, 4, 8], g_4sim, w_4_4, locks=mid_locks)
    res_mid, eff_mid = train_model2.decode_piece_with_model2(
        dummy_m2, notes_m2, [], g_mid, return_effective_grid=True
    )
    assert len(eff_mid.beats_sec) > len(g_mid.beats_sec)
    assert _respects_user_locks(eff_mid, mid_locks)
    assert all(qn.onset_sec >= 0.0 for qn in res_mid.notes)

    for open_lk in (
        UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=2.0, value=1.0),
        UserOverrideLock(kind="written_ts", time_sec=0.5, end_time_sec=2.0, value=w_4_4),
        UserOverrideLock(kind="downbeat", time_sec=1.0),
    ):
        g_blk = _make_grid(beats_m2, [0, 4, 8], g_4sim, w_4_4, locks=[open_lk])
        res_blk, eff_blk = train_model2.decode_piece_with_model2(
            dummy_m2, notes_m2, [], g_blk, return_effective_grid=True
        )
        assert len(eff_blk.beats_sec) == len(g_blk.beats_sec)
        assert _respects_user_locks(eff_blk, [open_lk])
        assert res_blk.notes[0].onset_beat >= 0.0


def test_8_infer_production_beatgrid_trim_restore_fallback_and_topk(monkeypatch):
    """Trimmed/restored coordinates, BeatMetre local locks, Top-K selection, and short-piece fallback all respect locks."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]

    lead_trim = 3.2
    lead_margin = 0.35
    trim_offset_expected = lead_trim - lead_margin
    work_beats = [lead_margin + 0.5 * i for i in range(32)]  # aligned to trimmed note0 at 0.35s
    work_em = _make_emissions(work_beats, set(range(0, 32, 4)), grouping_id=g_4sim, written_ts_id=w_4_4)
    orig_notes = [NoteEvent(lead_trim + 0.5 * i, lead_trim + 0.5 * i + 0.3, 60 + (i % 5), 80, "s0") for i in range(32)]

    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((len(work_em["event_probs"]), 10), np.float32))
    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: work_em)
    monkeypatch.setattr(
        eval_m2,
        "predict_beat_metre",
        lambda _m, _n, _p, b_sec, **_kw: _make_bm_preds(
            len(b_sec),
            db_indices={i for i in range(len(b_sec)) if i % 4 == 0},
            grouping_id=g_4sim,
            written_ts_id=w_4_4,
        ),
    )

    locks_orig = [
        UserOverrideLock(kind="downbeat", time_sec=lead_trim + 2.0),
        UserOverrideLock(kind="grouping", time_sec=lead_trim + 4.0, end_time_sec=lead_trim + 7.0, value=g_3sim),
        UserOverrideLock(kind="written_ts", time_sec=lead_trim + 4.0, end_time_sec=lead_trim + 7.0, value=w_3_4),
        UserOverrideLock(kind="beat", time_sec=lead_trim + 10.0),
    ]

    for topk in (1, 3):
        grid_out = eval_m2.infer_production_beatgrid(
            orig_notes,
            [],
            model1=None,
            model1_extra={},
            beat_metre_model=object(),
            locks=locks_orig,
            topk_rerank=topk,
        )
        assert grid_out.beats_sec[0] >= trim_offset_expected - 0.1
        assert _respects_user_locks(grid_out, locks_orig)
        assert any(abs(t - (lead_trim + 2.0)) <= 0.05 for t in grid_out.downbeats_sec)
        assert any(abs(b - (lead_trim + 10.0)) <= 0.05 for b in grid_out.beats_sec)
        assert grid_out.segment_at_beat(len(grid_out.beats_sec) - 1).pulse_grouping_id == g_4sim

    # Short-piece fallback (<20 frames) honors restored coordinates + locks cleanly
    short_notes = [NoteEvent(lead_trim + 0.0, lead_trim + 0.1, 60, 80, "s0"), NoteEvent(lead_trim + 0.4, lead_trim + 0.5, 64, 80, "s0")]
    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((10, 10), np.float32))
    monkeypatch.setattr(
        eval_m2,
        "predict_piece_model1",
        lambda *a, **kw: _make_emissions([0.0, 0.5], {0}, total_dur_sec=0.10),
    )
    fb_locks = [
        UserOverrideLock(kind="downbeat", time_sec=lead_trim + 0.0),
        UserOverrideLock(kind="beat", time_sec=lead_trim + 0.4),
        UserOverrideLock(kind="written_ts", time_sec=lead_trim + 0.0, end_time_sec=lead_trim + 1.2, value=w_3_4),
    ]
    fb_grid = eval_m2.infer_production_beatgrid(
        short_notes, [], model1=None, model1_extra={}, locks=fb_locks
    )
    assert len(fb_grid.beats_sec) >= 2
    assert _respects_user_locks(fb_grid, fb_locks)
    assert fb_grid.segment_at_beat(0).written_ts_id == w_3_4


def test_9_heterogeneous_tempo_gap_wts_24_16_unmatched_anchors_and_earlier_lock(monkeypatch):
    """Covers heterogeneous-tempo scale, gapped written_ts bars, 24/16, unmatched anchors, and earlier locks."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_4_8 = WRITTEN_TS_TO_ID["4/8"]
    w_24_16 = WRITTEN_TS_TO_ID["24/16"]
    g_8cmp = PULSE_GROUPING_TO_ID["8-cmp"]

    # 1. Heterogeneous tempo piece: [0, 8s) originally 1.0s IBI scaled 2x -> 0.5s, [8, 16s) unscaled 0.5s
    beats_hetero = [0.5 * i for i in range(32)]
    em_hetero = _make_emissions(beats_hetero, set(range(0, 32, 4)), grouping_id=g_4sim, written_ts_id=w_4_4)
    soft_slow = ibi_sec_to_soft_target(1.0, sigma_bins=0.8)
    soft_fast = ibi_sec_to_soft_target(0.5, sigma_bins=0.8)
    for k, bt in enumerate(beats_hetero):
        f = int(round(bt * FRAME_RATE_HZ))
        if 0 <= f < len(em_hetero["ibi_probs"]):
            em_hetero["ibi_probs"][f] = soft_slow if bt < 8.0 else soft_fast
    hetero_grid = _make_grid(beats_hetero, list(range(0, 32, 4)), g_4sim, w_4_4)
    hetero_lock = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=8.0, value=2.0)]
    assert _respects_user_locks(hetero_grid, hetero_lock) is True
    assert _respects_user_locks(hetero_grid, hetero_lock, emissions=em_hetero) is True

    # 2. Gapped non-overlapping written_ts locks in same grouping (4/4 on beat 0, unlocked beat 1, 4/8 on beats 2..3)
    beats_gap = [0.5 * i for i in range(16)]
    grid_gap = _make_grid(beats_gap, [0, 4, 8, 12], g_4sim, w_4_4)
    bm_gap = _make_bm_preds(len(beats_gap), db_indices={0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    em_gap = _make_emissions(beats_gap, {0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    gap_locks = [
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=0.4, value=w_4_4),
        UserOverrideLock(kind="written_ts", time_sec=1.0, end_time_sec=2.0, value=w_4_8),
    ]
    refined_gap = beat_metre_nnx.refine_grid_with_beat_metre(grid_gap, bm_gap, m1_preds=em_gap, locks=gap_locks)
    assert _respects_user_locks(refined_gap, gap_locks)
    assert refined_gap.segment_at_beat(0).written_ts_id == w_4_4
    assert refined_gap.segment_at_beat(2).written_ts_id == w_4_8

    # 3. Standalone 24/16 written_ts lock activates 8-cmp in both reconciler and BeatMetre DP
    lk_24_16 = [UserOverrideLock(kind="written_ts", time_sec=0.4, end_time_sec=10.0, value=w_24_16)]
    _, _, gl_24, _ = _parse_user_locks(lk_24_16, 800)
    assert any(g == g_8cmp for _, _, g in gl_24)
    beats_24 = [0.4 + 0.5 * i for i in range(16)]
    em_24 = _make_emissions(beats_24, [0, 8], grouping_id=g_4sim, written_ts_id=w_4_4)
    rec_24 = reconcile_beats_semi_markov(em_24, locks=lk_24_16)
    assert _respects_user_locks(rec_24, lk_24_16)
    bm_24 = _make_bm_preds(len(rec_24.beats_sec), db_indices={0, 8}, grouping_id=g_4sim, written_ts_id=w_4_4)
    ref_24 = beat_metre_nnx.refine_grid_with_beat_metre(rec_24, bm_24, m1_preds=em_24, locks=lk_24_16)
    assert _respects_user_locks(ref_24, lk_24_16)
    assert ref_24.segment_at_beat(1).pulse_grouping_id == g_8cmp
    assert ref_24.segment_at_beat(1).written_ts_id == w_24_16

    # 4. Unmatched midway beat lock and out-of-range downbeat lock fail closed in refine_grid_with_beat_metre
    with pytest.raises(ValueError):
        beat_metre_nnx.refine_grid_with_beat_metre(
            grid_gap, bm_gap, locks=[UserOverrideLock(kind="beat", time_sec=1.25)]
        )
    with pytest.raises(ValueError):
        beat_metre_nnx.refine_grid_with_beat_metre(
            grid_gap, bm_gap, locks=[UserOverrideLock(kind="downbeat", time_sec=25.0)]
        )

    # 5. Earlier non-overlapping lock [0.0, 1.0) must NOT block Model 2 Pass-1 pickup at 2.5s before b0=3.0s
    def _fake_pass1(_p1, x, _m):
        bsz = int(x.shape[0])
        on = np.full((bsz, M2_WINDOW_NOTES, NUM_ONSET_CLASSES), -5.0, dtype=np.float32)
        on[:, :, 0] = 5.0
        st = np.zeros((bsz, M2_WINDOW_NOTES, 2), dtype=np.float32)
        st[:, :, 0] = 3.0
        sc = np.zeros((bsz, 3), dtype=np.float32)
        sc[:, 1] = 3.0
        return {"onset_logits": on, "staff_logits": st, "scale_logits": sc}

    def _fake_pass2(_p2, x, _m):
        bsz = int(x.shape[0])
        du = np.full((bsz, M2_WINDOW_NOTES, NUM_DURATION_CLASSES), -3.0, dtype=np.float32)
        du[:, :, 4] = 3.0
        dl = np.zeros((bsz, M2_WINDOW_NOTES), dtype=np.float32)
        sp = np.zeros((bsz, M2_WINDOW_NOTES, NUM_SPELLING_STEPS), dtype=np.float32)
        vo = np.full((bsz, M2_WINDOW_NOTES, M2_VOICE_LOGITS), -3.0, dtype=np.float32)
        vo[:, :, -2] = 3.0
        return {"duration_logits": du, "duration_log_q": dl, "spelling_logits": sp, "voice_logits": vo}

    monkeypatch.setattr(train_model2, "predict_batch_pass1", _fake_pass1)
    monkeypatch.setattr(train_model2, "predict_batch_pass2", _fake_pass2)
    dummy_m2 = SimpleNamespace(
        config=SimpleNamespace(shared_encoder=False),
        pass1=SimpleNamespace(config=SimpleNamespace()),
        pass2=SimpleNamespace(config=SimpleNamespace(pass2_extra_dim=20, pass2_input_dim=84, full_window_voice_pointer=False, voice_lookback=16)),
    )
    beats_late = [3.0 + 0.5 * i for i in range(8)]
    notes_late = [NoteEvent(2.5, 2.8, 60, 80, "s0")] + [NoteEvent(t, t + 0.4, 62, 80, "s0") for t in beats_late]
    early_wts = [UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=1.0, value=w_4_4)]
    g_late = _make_grid(beats_late, [0, 4], g_4sim, w_4_4, locks=early_wts)
    res_late, eff_late = train_model2.decode_piece_with_model2(
        dummy_m2, notes_late, [], g_late, return_effective_grid=True
    )
    assert len(eff_late.beats_sec) > len(g_late.beats_sec)
    assert eff_late.beats_sec[0] <= 2.5 + 0.01 and eff_late.beats_sec[0] >= 1.0
    assert res_late.notes[0].onset_beat >= 0.0


def test_10_pickup_metre_locks_and_verification(monkeypatch):
    """Pickup beats share segment 0 with bar 1 and are enforced/verified across BM, reconciler, and production."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]
    w_4_8 = WRITTEN_TS_TO_ID["4/8"]

    # 1. Pickup-only written_ts lock [0.0, 0.4) with first downbeat at beat index 2 (1.0s)
    beats = [0.5 * i for i in range(16)]
    dbs = [2, 6, 10, 14]
    grid = _make_grid(beats, dbs, g_4sim, w_4_4)
    bm = _make_bm_preds(len(beats), db_indices=set(dbs), grouping_id=g_4sim, written_ts_id=w_4_4)
    em = _make_emissions(beats, set(dbs), grouping_id=g_4sim, written_ts_id=w_4_4)
    notes = [NoteEvent(t, t + 0.3, 60, 80, f"n_{i}") for i, t in enumerate(beats)]

    pickup_wts_locks = [UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=0.4, value=w_4_8)]
    assert _respects_user_locks(grid, pickup_wts_locks) is False

    bm_refined = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm, m1_preds=em, locks=pickup_wts_locks)
    assert bm_refined.segment_at_beat(0).written_ts_id == w_4_8
    assert _respects_user_locks(bm_refined, pickup_wts_locks) is True

    rec_pick = reconcile_beats_semi_markov(em, locks=pickup_wts_locks)
    assert rec_pick.segment_at_beat(0).written_ts_id == w_4_8
    assert _respects_user_locks(rec_pick, pickup_wts_locks, emissions=em) is True

    # 2. Pickup-only grouping lock [0.0, 0.9) on dbs=[2, 6, 10, 14] must NOT be discarded by bar-1 switch
    pickup_grp_locks = [UserOverrideLock(kind="grouping", time_sec=0.0, end_time_sec=0.9, value=g_3sim)]
    bm_grp = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm, m1_preds=em, locks=pickup_grp_locks)
    assert bm_grp.segment_at_beat(0).pulse_grouping_id == g_3sim
    assert bm_grp.segment_at_beat(1).pulse_grouping_id == g_3sim
    assert _respects_user_locks(bm_grp, pickup_grp_locks) is True

    # 3. Adjacent pickup/bar-1 written_ts locks: resolved cleanly by starting bar 0 at beat 0, or fails closed if forced into one bar
    adj_locks = [
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=0.4, value=w_4_8),
        UserOverrideLock(kind="written_ts", time_sec=1.0, end_time_sec=3.0, value=w_4_4),
    ]
    assert _respects_user_locks(_make_grid(beats, dbs, g_4sim, w_4_4), adj_locks) is False
    assert _respects_user_locks(_make_grid(beats, dbs, g_4sim, w_4_8), adj_locks) is False
    adj_resolved = beat_metre_nnx.refine_grid_with_beat_metre(grid, bm, m1_preds=em, locks=adj_locks)
    assert adj_resolved.segment_at_beat(0).written_ts_id == w_4_8
    assert adj_resolved.segment_at_beat(2).written_ts_id == w_4_4
    assert _respects_user_locks(adj_resolved, adj_locks) is True

    # Conflicting locks sharing beat 0 [0.0, 0.5) must fail closed even in single-bar-compatible paths
    incomp_cell_locks = [
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=0.25, value=w_4_8),
        UserOverrideLock(kind="written_ts", time_sec=0.26, end_time_sec=0.45, value=w_4_4),
    ]
    with pytest.raises(ValueError):
        beat_metre_nnx.refine_grid_with_beat_metre(grid, bm, m1_preds=em, locks=incomp_cell_locks)

    # 4. Restored-coordinate pickup written_ts lock through infer_production_beatgrid
    lead_trim = 2.4
    lead_margin = 0.35
    work_beats = [lead_margin + 0.5 * i for i in range(16)]
    work_dbs = {2, 6, 10, 14}
    work_em = _make_emissions(work_beats, work_dbs, grouping_id=g_4sim, written_ts_id=w_4_4)
    orig_notes = [NoteEvent(lead_trim + 0.5 * i, lead_trim + 0.5 * i + 0.3, 60, 80, f"r_{i}") for i in range(16)]
    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((len(work_em["event_probs"]), 10), np.float32))
    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: work_em)
    monkeypatch.setattr(
        eval_m2,
        "predict_beat_metre",
        lambda _m, _n, _p, b_sec, **_kw: _make_bm_preds(
            len(b_sec), db_indices={2, 6, 10, 14}, grouping_id=g_4sim, written_ts_id=w_4_4
        ),
    )
    pickup_orig_lock = [
        UserOverrideLock(
            kind="written_ts",
            time_sec=lead_trim - lead_margin,
            end_time_sec=lead_trim - lead_margin + 0.4,
            value=w_4_8,
        )
    ]
    prod_pick = eval_m2.infer_production_beatgrid(
        orig_notes,
        [],
        model1=None,
        model1_extra={},
        beat_metre_model=object(),
        locks=pickup_orig_lock,
    )
    assert prod_pick.segment_at_beat(0).written_ts_id == w_4_8
    assert _respects_user_locks(prod_pick, pickup_orig_lock) is True


def test_11_tempo_scale_fail_closed_and_bm_jitter_channels(monkeypatch):
    """Fail closed on degenerate/unmoved tempo_scale locks and preserve channels 90..95 under BM jitter."""
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]

    # 1. Direct verifier fails closed on singleton grid, missing lock-interval coverage, and unit-scale drift
    singleton_grid = _make_grid([5.0], [0], g_4sim, w_4_4)
    assert _respects_user_locks(
        singleton_grid,
        [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=8.0, value=2.0)],
    ) is False

    ref_grid = _make_grid([0.5 * i for i in range(16)], [0, 4, 8, 12], g_4sim, w_4_4)
    halved_grid = _make_grid([1.0 * i for i in range(8)], [0, 4], g_4sim, w_4_4)
    assert _respects_user_locks(
        halved_grid,
        [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=8.0, value=1.0)],
        reference_grid=ref_grid,
    ) is False
    sparse_gap_grid = _make_grid([0.0, 0.5, 6.0, 6.5, 7.0], [0, 4], g_4sim, w_4_4)
    assert _respects_user_locks(
        sparse_gap_grid,
        [UserOverrideLock(kind="tempo_scale", time_sec=1.0, end_time_sec=5.5, value=1.0)],
        reference_grid=ref_grid,
    ) is False

    # 2. End-to-end infer_production_beatgrid fails closed on uniform IBI (both 2.0 and 0.5) & singleton collapse
    beats_16 = [0.5 * i for i in range(16)]
    notes_16 = [NoteEvent(t, t + 0.3, 60, 80, f"t_{i}") for i, t in enumerate(beats_16)]
    em_05 = _make_emissions(beats_16, {0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    em_flat = _make_emissions(beats_16, {0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    em_flat["ibi_probs"][:, :] = 1.0 / float(NUM_IBI_BINS)

    monkeypatch.setattr(eval_m2, "trim_performance_silence", lambda n, p, **_kw: (n, p, 0.0))
    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((len(em_05["event_probs"]), 10), np.float32))

    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: em_flat)
    for bad_sc in (2.0, 0.5):
        with pytest.raises(ValueError, match="user lock verification"):
            eval_m2.infer_production_beatgrid(
                notes_16,
                [],
                model1=None,
                model1_extra={},
                locks=[UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=7.5, value=bad_sc)],
            )

    # Singleton/non-doubled 2.0x against 0.5s IBI without half-beat support fails closed
    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: em_05)
    with pytest.raises(ValueError, match="user lock verification"):
        eval_m2.infer_production_beatgrid(
            notes_16,
            [],
            model1=None,
            model1_extra={},
            locks=[UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=7.5, value=2.0)],
        )

    # Realizable tempo_scale=2.0 (with 0.25s beat events + 0.5s M1 IBI) succeeds with reference_grid verification
    beats_sub = [0.25 * i for i in range(16)] + [4.0 + 0.5 * i for i in range(12)]
    notes_sub = [NoteEvent(t, t + 0.2, 60, 80, f"s_{i}") for i, t in enumerate(beats_sub)]
    em_sub = _make_emissions(beats_sub, {0, 8, 16, 20, 24}, grouping_id=g_4sim, written_ts_id=w_4_4)
    soft_half = ibi_sec_to_soft_target(0.5, sigma_bins=0.8)
    for k, t_sec in enumerate(beats_sub):
        f = int(round(t_sec * FRAME_RATE_HZ))
        if 0 <= f < len(em_sub["ibi_probs"]):
            em_sub["ibi_probs"][f] = soft_half
            if t_sec < 4.0 and (k % 2 == 1):
                em_sub["event_probs"][f] = [0.15, 0.78, 0.07]
    monkeypatch.setattr(eval_m2, "encode_piece_frames", lambda *a, **kw: np.zeros((len(em_sub["event_probs"]), 10), np.float32))
    monkeypatch.setattr(eval_m2, "predict_piece_model1", lambda *a, **kw: em_sub)
    valid_ts_lock = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=4.0, value=2.0)]
    ok_grid = eval_m2.infer_production_beatgrid(
        notes_sub,
        [],
        model1=None,
        model1_extra={},
        locks=valid_ts_lock,
    )
    assert len(ok_grid.beats_sec) >= 12
    assert ok_grid.locks == valid_ts_lock

    # 3. BM jitter consistency copies M1 subbeat/IBI channels 90..95 alongside 32..47 when m1_dropout=0.0
    m1_full = dict(em_05)
    m1_full["subbeat_probs"] = np.full((len(em_05["event_probs"]),), 0.37, dtype=np.float32)
    ts_list = [(0.0, TimeSignature(4, 4), 4)]
    aug_ex = beat_metre_nnx._build_augmented_bm_example(
        notes_16,
        [],
        beats_16,
        [0.0, 2.0, 4.0, 6.0],
        ts_list,
        np.random.default_rng(7),
        m1_preds=m1_full,
        m1_dropout=0.0,
        max_beats=32,
        feature_dim=96,
        augment=False,
        emit_jitter_pair=True,
    )
    n_valid = int(np.sum(aug_ex["valid_mask"] > 0.5))
    assert n_valid == len(beats_16)
    assert np.any(np.abs(aug_ex["x_beats"][:n_valid, 90:96]) > 1e-4)
    assert np.allclose(
        aug_ex["x_beats_jitter"][:n_valid, 90:96],
        aug_ex["x_beats"][:n_valid, 90:96],
        atol=1e-6,
    )

    real_item = {
        "notes": notes_16,
        "pedals": [],
        "beats_sec": beats_16,
        "downbeats_sec": [0.0, 2.0, 4.0, 6.0],
        "time_signatures": ts_list,
        "pred_grid": ref_grid,
        "m1_preds": m1_full,
    }
    real_ex = beat_metre_nnx._build_real_grid_bm_example(
        real_item,
        np.random.default_rng(11),
        max_beats=32,
        feature_dim=96,
        m1_dropout=0.0,
        emit_jitter_pair=True,
    )
    n_r = int(np.sum(real_ex["valid_mask"] > 0.5))
    assert np.any(np.abs(real_ex["x_beats"][:n_r, 90:96]) > 1e-4)
    assert np.allclose(
        real_ex["x_beats_jitter"][:n_r, 90:96],
        real_ex["x_beats"][:n_r, 90:96],
        atol=1e-6,
    )


def test_12_contiguous_written_ts_tempo_scale_and_bar1_tap():
    """Verify contiguous WrittenTs spans, extreme TempoScale (3.0x/0.333x), and fast bar-1 tap."""
    g_2sim = PULSE_GROUPING_TO_ID["2-sim"]
    g_3sim = PULSE_GROUPING_TO_ID["3-sim"]
    g_4sim = PULSE_GROUPING_TO_ID["4-sim"]
    w_2_4 = WRITTEN_TS_TO_ID["2/4"]
    w_2_2 = WRITTEN_TS_TO_ID["2/2"]
    w_3_4 = WRITTEN_TS_TO_ID["3/4"]
    w_4_4 = WRITTEN_TS_TO_ID["4/4"]

    beats = [0.5 * i for i in range(20)]
    em = _make_emissions(beats, {0, 2, 4, 6, 8, 10, 12, 14, 16, 18}, grouping_id=g_2sim, written_ts_id=w_2_4)

    # 1. Contiguous WrittenTs boundary T=3.85s inside a bar (same grouping 2/4 -> 2/2)
    same_grp_locks = [
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=3.85, value=w_2_4),
        UserOverrideLock(kind="written_ts", time_sec=3.85, end_time_sec=None, value=w_2_2),
    ]
    g_same = reconcile_beats_semi_markov(em, locks=same_grp_locks)
    assert _respects_user_locks(g_same, same_grp_locks, emissions=em) is True

    # 2. Contiguous cross-grouping transition (3/4 -> 4/4 at T=3.85s) through BeatMetre
    cross_locks = [
        UserOverrideLock(kind="grouping", time_sec=0.0, end_time_sec=3.85, value=g_3sim),
        UserOverrideLock(kind="grouping", time_sec=3.85, end_time_sec=None, value=g_4sim),
        UserOverrideLock(kind="written_ts", time_sec=0.0, end_time_sec=3.85, value=w_3_4),
        UserOverrideLock(kind="written_ts", time_sec=3.85, end_time_sec=None, value=w_4_4),
    ]
    g_cross = reconcile_beats_semi_markov(em, locks=cross_locks)
    bm = _make_bm_preds(len(g_cross.beats_sec), grouping_id=g_4sim, written_ts_id=w_4_4)
    bm_cross = beat_metre_nnx.refine_grid_with_beat_metre(g_cross, bm, m1_preds=em, locks=cross_locks)
    assert _respects_user_locks(bm_cross, cross_locks) is True

    # 3. Extreme TempoScale 3.0x and 0.333x on synthetic peaked IBI emissions
    beats_fast = [0.2 * i for i in range(45)]
    em_3x = _make_emissions(beats_fast, {0}, grouping_id=g_3sim, written_ts_id=w_3_4)
    # Place 0.6s IBI peak across frames (e.g. dotted half vs quarter beats), with beat candidates every 0.2s
    soft_06 = ibi_sec_to_soft_target(0.6, sigma_bins=0.8)
    for f in range(len(em_3x["ibi_probs"])):
        em_3x["ibi_probs"][f] = soft_06
    ref_3x = reconcile_beats_semi_markov(em_3x, locks=[])
    lks_3x = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=None, value=3.0)]
    g_3x = reconcile_beats_semi_markov(em_3x, locks=lks_3x)
    assert _respects_user_locks(g_3x, lks_3x, emissions=em_3x, reference_grid=ref_3x, require_tempo_evidence=True) is True

    # 3b. Extreme TempoScale 0.333x on fast 0.2s beats against 0.2s IBI peak
    em_02 = _make_emissions(beats_fast, {0, 4, 8, 12}, grouping_id=g_4sim, written_ts_id=w_4_4)
    soft_02 = ibi_sec_to_soft_target(0.2, sigma_bins=0.8)
    for f in range(len(em_02["ibi_probs"])):
        em_02["ibi_probs"][f] = soft_02
    ref_02 = reconcile_beats_semi_markov(em_02, locks=[])
    lks_033 = [UserOverrideLock(kind="tempo_scale", time_sec=0.0, end_time_sec=None, value=1.0 / 3.0)]
    g_033 = reconcile_beats_semi_markov(em_02, locks=lks_033)
    assert _respects_user_locks(g_033, lks_033, emissions=em_02, reference_grid=ref_02, require_tempo_evidence=True) is True

    # 4. Bar-1 tap (Downbeat(0.5) + Beat(0.72) -> 15 bins faster than 0.65s IBI peak)
    n_f = len(em_3x["event_probs"])
    em_tap = {k: np.array(v, copy=True) for k, v in em_3x.items()}
    em_tap["event_probs"][:, :] = [0.90, 0.08, 0.02]
    for k in range(35):
        f = int(round((0.5 + k * 0.22) * FRAME_RATE_HZ))
        if 0 <= f < n_f:
            em_tap["event_probs"][f] = [0.15, 0.70, 0.15]
    tap_locks = [
        UserOverrideLock(kind="downbeat", time_sec=0.50, end_time_sec=None, value=None),
        UserOverrideLock(kind="beat", time_sec=0.72, end_time_sec=None, value=None),
    ]
    g_tap = reconcile_beats_semi_markov(em_tap, locks=tap_locks)
    assert _respects_user_locks(g_tap, tap_locks, emissions=em_tap) is True

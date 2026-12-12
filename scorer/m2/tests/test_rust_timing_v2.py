from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from scorer.m2.reconciler import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    BeatGridV2,
    MetreSegment,
    NoteEvent,
    ReconcilerConfig,
    UserOverrideLock,
    _compute_local_flex_flags,
    _rust_supports_v6,
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    score_beatgrid_under_emissions,
)
from scorer.m2.vocab import IBI_BASE_SEC, IBI_BINS_PER_OCTAVE


def _soft_ibi(ibi_sec: float, sigma: float = 0.8) -> np.ndarray:
    pos = 24.0 + IBI_BINS_PER_OCTAVE * math.log2(max(1e-6, ibi_sec) / IBI_BASE_SEC)
    ks = np.arange(NUM_IBI_BINS, dtype=np.float64)
    w = np.exp(-0.5 * ((ks - pos) / sigma) ** 2)
    w /= np.sum(w)
    return w.astype(np.float32)


def _make_emissions(
    n_frames: int,
    beat_frames: Sequence[int],
    db_frames: Sequence[int],
    ibi_sec: float = 0.50,
    grouping_idx: int = 2,
    bg_ev: tuple[float, float, float] = (0.95, 0.03, 0.02),
    beat_ev: tuple[float, float, float] = (0.06, 0.84, 0.10),
    db_ev: tuple[float, float, float] = (0.04, 0.10, 0.86),
    stride: int = 2,
) -> Dict[str, np.ndarray]:
    ev = np.zeros((n_frames, 3), dtype=np.float32)
    ev[:, 0], ev[:, 1], ev[:, 2] = bg_ev
    db_set = set(int(f) for f in db_frames)
    for f in beat_frames:
        fi = int(f)
        if 0 <= fi < n_frames:
            ev[fi] = db_ev if fi in db_set else beat_ev

    ibi_row = _soft_ibi(ibi_sec, sigma=0.8)
    ibi = np.broadcast_to(ibi_row[None, :], (n_frames, NUM_IBI_BINS)).copy()

    n_tok = (n_frames + stride - 1) // stride
    grp = np.full((n_tok, NUM_PULSE_GROUPINGS), -3.0, dtype=np.float32)
    grp[:, grouping_idx] = 3.0
    chg = np.full((n_tok,), 0.01, dtype=np.float32)
    wts = np.zeros((n_tok, 13), dtype=np.float32)
    wts[:, 2] = 3.0

    return {
        "event_probs": ev,
        "ibi_probs": ibi,
        "subframe": np.zeros((n_frames,), dtype=np.float32),
        "grouping_logits": grp,
        "ts_change_probs": chg,
        "written_ts_logits": wts,
        "phase_sc": np.zeros((n_frames, 2), dtype=np.float32),
    }


def _assert_grid_equal(a: BeatGridV2, b: BeatGridV2, score_tol: float = 1e-8) -> None:
    assert len(a.beats_sec) == len(b.beats_sec)
    assert np.allclose(a.beats_sec, b.beats_sec, atol=1e-9, rtol=0.0)
    assert list(a.downbeat_indices) == list(b.downbeat_indices)
    assert len(a.metre_segments) == len(b.metre_segments)
    for sa, sb in zip(a.metre_segments, b.metre_segments):
        assert (sa.start_bar, sa.end_bar, sa.pulse_grouping_id, sa.written_ts_id) == (
            sb.start_bar,
            sb.end_bar,
            sb.pulse_grouping_id,
            sb.written_ts_id,
        )
    assert abs(a.debug["dp_score"] - b.debug["dp_score"]) <= score_tol


def test_v070_default_config_off():
    cfg = ReconcilerConfig()
    assert cfg.enable_local_rubato_gate is False
    assert cfg.enable_fermata_gate is False
    assert cfg.enable_tail_stop is False
    assert cfg.prepend_require_attack_support is False


@pytest.mark.skipif(not _rust_supports_v6, reason="v0.7.0 Rust extension not loaded")
def test_flag_off_exact_rust_python_parity():
    beats = [25 + 25 * i for i in range(28)]
    dbs = beats[::4]
    em = _make_emissions(800, beats, dbs, ibi_sec=0.50, grouping_idx=2)

    for anchor in (False, True):
        cfg = ReconcilerConfig(anchor_tempo=anchor)
        g_rust = reconcile_beats_semi_markov(em, config=cfg, use_rust=True)
        g_py = reconcile_beats_semi_markov(em, config=cfg, use_rust=False)
        _assert_grid_equal(g_rust, g_py)
        assert "prepend_require_attack_support" not in g_rust.debug


@pytest.mark.skipif(not _rust_supports_v6, reason="v0.7.0 Rust extension not loaded")
@pytest.mark.parametrize(
    "flag_kwargs",
    [
        {"enable_local_rubato_gate": True},
        {"enable_fermata_gate": True},
        {"enable_tail_stop": True},
        {
            "enable_local_rubato_gate": True,
            "enable_fermata_gate": True,
            "enable_tail_stop": True,
        },
        {
            "enable_local_rubato_gate": True,
            "enable_fermata_gate": True,
            "enable_tail_stop": True,
            "anchor_tempo": True,
        },
    ],
)
def test_rust_vs_python_parity_all_v070_flags(flag_kwargs: Dict[str, object]):
    # Build piece containing steady opening, expressive middle rubato, silent fermata, and weak noisy tail
    n_f = 1250
    beat_dt = (
        [0.50] * 6
        + [0.74, 0.50, 0.34, 0.54, 0.76, 0.48]
        + [0.50] * 4
        + [1.10]  # silent fermata gap
        + [0.50] * 6
    )
    beat_f: List[int] = []
    cur = 25
    beat_f.append(cur)
    for dt in beat_dt:
        cur += int(round(dt * FRAME_RATE_HZ))
        if cur < n_f - 150:
            beat_f.append(cur)
    dbs = beat_f[::4]
    em = _make_emissions(
        n_f,
        beat_f,
        dbs,
        ibi_sec=0.50,
        bg_ev=(0.997, 0.002, 0.001),
    )
    # Paint local IBI bins around transitions & make fermata gap flat IBI
    for idx in range(1, len(beat_f)):
        dt = (beat_f[idx] - beat_f[idx - 1]) * FRAME_HOP_SEC
        f_cur = beat_f[idx]
        if dt > 0.90:
            # silent fermata hold interior
            unif = np.full((NUM_IBI_BINS,), 1.0 / NUM_IBI_BINS, dtype=np.float32)
            em["ibi_probs"][beat_f[idx - 1] + 5 : f_cur - 4] = unif
        else:
            em["ibi_probs"][max(0, f_cur - 2) : min(n_f, f_cur + 3)] = _soft_ibi(dt, sigma=0.9)

    # Inject mild trailing noise blip after last genuine beat
    blip_f = beat_f[-1] + 50
    if blip_f < n_f:
        em["event_probs"][blip_f] = [0.46, 0.46, 0.08]

    cfg = ReconcilerConfig(**flag_kwargs)
    g_rust = reconcile_beats_semi_markov(em, config=cfg, use_rust=True)
    g_py = reconcile_beats_semi_markov(em, config=cfg, use_rust=False)
    _assert_grid_equal(g_rust, g_py, score_tol=1e-7)


def test_local_rubato_gate_adapts_rubato_without_loosening_steady():
    cfg_def = ReconcilerConfig()
    # Steady passage + ONE noisy beat outlier must NOT trigger local rubato flag
    n_s = 700
    beats_s = [25 + 25 * i for i in range(24)]
    em_s = _make_emissions(n_s, beats_s, beats_s[::4], ibi_sec=0.50)
    # Inject single outlier IBI spike at beat 10
    em_s["ibi_probs"][beats_s[10]] = _soft_ibi(0.88, sigma=0.8)
    p_ev_s = em_s["event_probs"][:, 1] + em_s["event_probs"][:, 2]
    flags_s = _compute_local_flex_flags(p_ev_s.astype(np.float64), em_s["ibi_probs"], n_s, cfg_def)
    assert not any(flags_s), "single noisy outlier beat must not trigger flexible passage"

    # Genuine expressive rubato in middle: opening & ending stay non-flexible, middle turns flexible
    dts = [0.50] * 6 + [0.76, 0.44, 0.31, 0.48, 0.78, 0.50] + [0.50] * 6
    bf: List[int] = [25]
    for dt in dts:
        bf.append(bf[-1] + int(round(dt * FRAME_RATE_HZ)))
    n_r = bf[-1] + 50
    em_r = _make_emissions(n_r, bf, bf[::4], ibi_sec=0.50)
    for i in range(1, len(bf)):
        dt = (bf[i] - bf[i - 1]) * FRAME_HOP_SEC
        em_r["ibi_probs"][max(0, bf[i] - 2) : min(n_r, bf[i] + 3)] = _soft_ibi(dt, sigma=0.9)
    p_ev_r = (em_r["event_probs"][:, 1] + em_r["event_probs"][:, 2]).astype(np.float64)
    flags_r = _compute_local_flex_flags(p_ev_r, em_r["ibi_probs"], n_r, cfg_def)
    assert not any(flags_r[:90]), "steady opening must stay non-flexible"
    assert not any(flags_r[-90:]), "steady coda must stay non-flexible"
    assert any(flags_r[bf[6] : bf[11]]), "rubato passage must activate flex gate"

    # Strictly tight non-flex max_ibi_delta_bins=2 with large rubato step only trackable when flex_max_ibi_delta_bins=7!
    cfg_tight = ReconcilerConfig(max_ibi_delta_bins=2, enable_local_rubato_gate=False)
    cfg_flex = ReconcilerConfig(
        max_ibi_delta_bins=2,
        enable_local_rubato_gate=True,
        flex_max_ibi_delta_bins=8,
        flex_rubato_extra_cost=0.0,
        flex_huber_weight=0.10,
    )
    g_tight = reconcile_beats_semi_markov(em_r, config=cfg_tight, use_rust=True)
    g_flex = reconcile_beats_semi_markov(em_r, config=cfg_flex, use_rust=True)
    assert any(abs(t - bf[8] * FRAME_HOP_SEC) <= 0.08 for t in g_flex.beats_sec), (
        f"local rubato gate must reach fast rubato beat bf[8], got {g_flex.beats_sec}"
    )
    assert g_flex.debug["dp_score"] > g_tight.debug["dp_score"]


def test_fermata_gate_blocks_midphrase_false_fermata_preserves_silent_fermata_and_locks():
    n_f = 600
    db_fs = [25, 125, 255, 355]
    bt_fs = [25, 50, 75, 100, 125, 150, 175, 200, 255, 280, 305, 330, 355, 380, 405, 430]
    em = _make_emissions(n_f, bt_fs, db_fs, ibi_sec=0.50, bg_ev=(0.998, 0.001, 0.001))
    em["ibi_probs"][206:250] = 1.0 / NUM_IBI_BINS

    # 1. Silent interior rest allows fermata cleanly with gate enabled
    cfg_fg = ReconcilerConfig(enable_fermata_gate=True)
    g_silent = reconcile_beats_semi_markov(em, config=cfg_fg, use_rust=True)
    assert all(t <= 4.15 or t >= 4.95 for t in g_silent.beats_sec)
    assert any(abs(t - 4.00) <= 0.08 for t in g_silent.beats_sec)
    assert any(abs(t - 5.10) <= 0.08 for t in g_silent.beats_sec)

    # 2. Busy interior beat at f=228 (4.56s) with p_ev=0.55 is skipped when ungated, preserved when gated
    em_busy = {k: v.copy() for k, v in em.items()}
    em_busy["event_probs"][228] = [0.45, 0.45, 0.10]
    g_ungated = reconcile_beats_semi_markov(em_busy, config=ReconcilerConfig(), use_rust=True)
    g_gated = reconcile_beats_semi_markov(em_busy, config=cfg_fg, use_rust=True)
    assert all(abs(t - 4.56) > 0.12 for t in g_ungated.beats_sec)
    assert any(abs(t - 4.56) <= 0.10 for t in g_gated.beats_sec)

    # Fixed-grid rescoring must apply identical fermata gating so skipped grid cannot outrank gated grid
    sc_ungated_under_fg, _ = score_beatgrid_under_emissions(g_ungated, em_busy, config=cfg_fg)
    sc_gated_under_fg, _ = score_beatgrid_under_emissions(g_gated, em_busy, config=cfg_fg)
    assert sc_gated_under_fg > sc_ungated_under_fg

    # 3. Weak destination IBI support blocks fermata unless locked by user override
    em_weak_ibi = {k: v.copy() for k, v in em.items()}
    # Set landing frame f=255 IBI to completely mismatched fast tempo 0.20s (far from 0.50s)
    em_weak_ibi["ibi_probs"][255] = _soft_ibi(0.20, sigma=0.5)
    g_weak = reconcile_beats_semi_markov(em_weak_ibi, config=cfg_fg, use_rust=True)
    # Without lock, fermata landing 255 has low local IBI mass around 0.50s -> should reject direct fermata
    assert not (
        all(abs(t - 4.56) > 0.15 for t in g_weak.beats_sec)
        and any(abs(t - 5.10) <= 0.08 for t in g_weak.beats_sec)
    )
    locks = [UserOverrideLock(kind="downbeat", time_sec=5.10)]
    g_locked = reconcile_beats_semi_markov(em_weak_ibi, locks=locks, config=cfg_fg, use_rust=True)
    assert any(abs(g_locked.beats_sec[idx] - 5.10) <= 0.04 for idx in g_locked.downbeat_indices)


def test_tail_stop_suppresses_noisy_tail_without_truncating_codas_or_locks():
    beats_24 = [25 + 25 * i for i in range(25)]  # 0.50s .. 12.50s (f=625)
    em_noisy = _make_emissions(900, beats_24, beats_24[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02))
    # Inject phantom weak peak at 13.50s (f=675) and quiet 13.00s gap
    em_noisy["event_probs"][675] = [0.42, 0.50, 0.08]

    g_no_stop = reconcile_beats_semi_markov(em_noisy, config=ReconcilerConfig(), use_rust=True)
    g_stop = reconcile_beats_semi_markov(
        em_noisy, config=ReconcilerConfig(enable_tail_stop=True), use_rust=True
    )
    assert g_no_stop.beats_sec[-1] >= 13.4
    assert g_stop.beats_sec[-1] <= 12.6

    # Verify comparable scoring agrees under enable_tail_stop=True
    sc_trimmed, _ = score_beatgrid_under_emissions(
        g_stop, em_noisy, config=ReconcilerConfig(enable_tail_stop=True)
    )
    sc_extended, _ = score_beatgrid_under_emissions(
        g_no_stop, em_noisy, config=ReconcilerConfig(enable_tail_stop=True)
    )
    assert sc_trimmed > sc_extended

    # Active coda with genuine beats must NOT be truncated by enable_tail_stop=True
    beats_28 = [25 + 25 * i for i in range(29)]  # up to 14.50s
    em_coda = _make_emissions(900, beats_28, beats_28[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02))
    g_coda = reconcile_beats_semi_markov(
        em_coda, config=ReconcilerConfig(enable_tail_stop=True), use_rust=True
    )
    assert g_coda.beats_sec[-1] >= 14.4

    # Mandatory trailing user lock must never be truncated by tail_stop
    tail_lock = [UserOverrideLock(kind="beat", time_sec=14.50)]
    g_locked = reconcile_beats_semi_markov(
        em_noisy,
        locks=tail_lock,
        config=ReconcilerConfig(enable_tail_stop=True),
        use_rust=True,
    )
    assert g_locked.beats_sec[-1] >= 14.4

    # Long (> 10s) silent tail with reachable noise click inside the silent tail still trims back to real final beat
    n_long_f = 1500  # 30s
    beats_long = [25 + 25 * i for i in range(25)]  # 0.50s .. 12.50s (17.5s silent tail)
    em_long_tail = _make_emissions(
        n_long_f, beats_long, beats_long[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02)
    )
    # Place a reachable weak blip at f=1100 (22.00s = 8s from end, inside 10s end_min_frame)
    em_long_tail["event_probs"][1100] = [0.46, 0.46, 0.08]
    for backend in (True, False):
        g_long_stop = reconcile_beats_semi_markov(
            em_long_tail, config=ReconcilerConfig(enable_tail_stop=True), use_rust=backend
        )
        assert g_long_stop.beats_sec[-1] <= 12.6, (
            f"expected 17.5s silent tail trim back to <=12.6s (use_rust={backend}), got {g_long_stop.beats_sec[-1]}"
        )


def test_attack_plausible_opening_prepend_filters_grace_noise_and_respects_locks():
    base_grid = BeatGridV2(
        beats_sec=[2.0 + 0.5 * i for i in range(8)],
        downbeat_indices=[0, 4],
        metre_segments=[MetreSegment(0, 2, 2, 2, 1.0)],
        pickup_beats=0,
        tempo_bpm_median=120.0,
        beat_confidences=[0.9] * 8,
    )

    # 1. Lone short pre-downbeat grace note (~0.18s before b0): legacy prepends, gated suppresses
    grace_notes = [
        NoteEvent(onset_sec=1.82, offset_sec=1.85, pitch=72),
        NoteEvent(onset_sec=2.00, offset_sec=2.45, pitch=60),
    ]
    g_legacy = prepend_opening_beats_for_notes(base_grid, grace_notes)
    assert len(g_legacy.beats_sec) > len(base_grid.beats_sec)

    g_gated = prepend_opening_beats_for_notes(
        base_grid,
        grace_notes,
        config=ReconcilerConfig(prepend_require_attack_support=True),
    )
    assert g_gated.beats_sec == base_grid.beats_sec

    # Verify debug-flag propagation from _build_beat_grid_v2 avoids modifying eval_m2 callers
    em_simple = _make_emissions(500, [100 + 25 * i for i in range(12)], [100, 200, 300])
    built_grid = reconcile_beats_semi_markov(
        em_simple, config=ReconcilerConfig(prepend_require_attack_support=True), use_rust=True
    )
    assert built_grid.debug.get("prepend_require_attack_support") == 1.0
    g_via_debug = prepend_opening_beats_for_notes(built_grid, [
        NoteEvent(onset_sec=built_grid.beats_sec[0] - 0.18, offset_sec=built_grid.beats_sec[0] - 0.15, pitch=72),
        NoteEvent(onset_sec=built_grid.beats_sec[0], offset_sec=built_grid.beats_sec[0] + 0.4, pitch=60),
    ])
    assert g_via_debug.beats_sec == built_grid.beats_sec

    # 2. Off-phase non-metrical stray arpeggio glitch at -0.42 beats: gated suppresses
    stray_notes = [
        NoteEvent(onset_sec=2.0 - 0.42 * 0.5, offset_sec=2.0 - 0.30 * 0.5, pitch=64),
        NoteEvent(onset_sec=2.0, offset_sec=2.5, pitch=60),
    ]
    g_stray = prepend_opening_beats_for_notes(base_grid, stray_notes, require_attack_support=True)
    assert g_stray.beats_sec == base_grid.beats_sec

    # 3. Genuine 1-beat pickup at 1.50s (= b0 - ibi0) is preserved
    pickup_notes = [
        NoteEvent(onset_sec=1.50, offset_sec=1.95, pitch=67),
        NoteEvent(onset_sec=2.00, offset_sec=2.45, pitch=60),
    ]
    g_pickup = prepend_opening_beats_for_notes(base_grid, pickup_notes, require_attack_support=True)
    assert len(g_pickup.beats_sec) == len(base_grid.beats_sec) + 1
    assert abs(g_pickup.beats_sec[0] - 1.50) <= 1e-6

    # 4. Early short noise click at 0.61s + off-phase glitch at 0.79s + genuine pickup at 1.50s only prepends to 1.50s, not 0.50s
    mixed_notes = [
        NoteEvent(onset_sec=0.61, offset_sec=0.64, pitch=84),  # 30ms transient glitch
        NoteEvent(onset_sec=0.79, offset_sec=0.89, pitch=83),  # off-phase 2.42 beats back (frac=0.42)
        NoteEvent(onset_sec=1.50, offset_sec=1.95, pitch=67),
        NoteEvent(onset_sec=2.00, offset_sec=2.45, pitch=60),
    ]
    g_mixed = prepend_opening_beats_for_notes(base_grid, mixed_notes, require_attack_support=True)
    assert len(g_mixed.beats_sec) == len(base_grid.beats_sec) + 1
    assert abs(g_mixed.beats_sec[0] - 1.50) <= 1e-6

    # 5. UserOverrideLock at opening beat is respected (no prepend when downbeat lock at b0)
    lk = [UserOverrideLock(kind="downbeat", time_sec=2.0)]
    g_lock = prepend_opening_beats_for_notes(base_grid, pickup_notes, locks=lk, require_attack_support=True)
    assert g_lock.beats_sec == base_grid.beats_sec

    # 6. Note-like objects missing `offset_sec` work safely without AttributeError
    onset_only_notes = [
        SimpleNamespace(onset_sec=1.50),
        SimpleNamespace(onset_sec=2.00),
    ]
    g_onset_only = prepend_opening_beats_for_notes(
        base_grid, onset_only_notes, require_attack_support=True  # type: ignore[arg-type]
    )
    assert len(g_onset_only.beats_sec) == len(base_grid.beats_sec) + 1
    assert abs(g_onset_only.beats_sec[0] - 1.50) <= 1e-6


def test_long_piece_all_flags_functional_and_beam_safety():
    # 3-minute piece (~9000 frames): verify clean output & zero beam exhaustion with all gates active
    n_f = 9000
    beats = [25 + 25 * i for i in range(350)]
    em = _make_emissions(n_f, beats, beats[::4], ibi_sec=0.50)
    cfg = ReconcilerConfig(
        enable_local_rubato_gate=True,
        enable_fermata_gate=True,
        enable_tail_stop=True,
        prepend_require_attack_support=True,
    )
    g = reconcile_beats_semi_markov(em, config=cfg, use_rust=True)
    assert len(g.beats_sec) >= 340
    assert math.isfinite(g.debug["dp_score"])

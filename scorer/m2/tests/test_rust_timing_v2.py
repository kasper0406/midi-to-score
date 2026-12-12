from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import pytest

from scorer import _native
from scorer.m2.reconciler import (
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    BeatGridV2,
    ReconcilerConfig,
    UserOverrideLock,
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


@pytest.mark.parametrize("anchor", [False, True])
def test_rust_native_tail_stop_and_rubato_fermata(anchor: bool):
    # Steady opening, expressive rubato, silent fermata, and weak noisy trailing blip
    n_f = 1250
    beat_dt = (
        [0.50] * 6
        + [0.74, 0.50, 0.34, 0.54, 0.76, 0.48]
        + [0.50] * 4
        + [1.10]
        + [0.50] * 6
    )
    beat_f: List[int] = [25]
    for dt in beat_dt:
        nxt = beat_f[-1] + int(round(dt * FRAME_RATE_HZ))
        if nxt < n_f - 150:
            beat_f.append(nxt)
    dbs = beat_f[::4]
    em = _make_emissions(
        n_f,
        beat_f,
        dbs,
        ibi_sec=0.50,
        bg_ev=(0.997, 0.002, 0.001),
    )
    for idx in range(1, len(beat_f)):
        dt = (beat_f[idx] - beat_f[idx - 1]) * FRAME_HOP_SEC
        f_cur = beat_f[idx]
        if dt > 0.90:
            em["ibi_probs"][beat_f[idx - 1] + 5 : f_cur - 4] = 1.0 / NUM_IBI_BINS
        else:
            em["ibi_probs"][max(0, f_cur - 2) : min(n_f, f_cur + 3)] = _soft_ibi(dt, sigma=0.9)

    blip_f = beat_f[-1] + 50
    if blip_f < n_f:
        em["event_probs"][blip_f] = [0.46, 0.46, 0.08]

    cfg = ReconcilerConfig(anchor_tempo=anchor)
    g_rust = reconcile_beats_semi_markov(em, config=cfg)
    raw_core = _native.rhythm_reconcile_dp_core(
        em["event_probs"],
        em["ibi_probs"],
        em["subframe"],
        em["grouping_logits"],
        em["ts_change_probs"],
        [],
        [],
        [],
        [],
        [],
        [],
        None,
        em["phase_sc"],
        None,
        cfg,
    )
    assert np.allclose(g_rust.beats_sec, raw_core[0], atol=1e-9, rtol=0.0)
    assert list(g_rust.downbeat_indices) == list(raw_core[1])
    assert g_rust.debug["dp_score"] == pytest.approx(raw_core[4], abs=1e-9)
    assert g_rust.beats_sec[-1] <= beat_f[-1] * FRAME_HOP_SEC + 0.05
    assert float(np.max(np.diff(g_rust.beats_sec))) >= 0.90


def test_tail_stop_suppresses_noisy_tail_without_truncating_codas_or_locks():
    beats_24 = [25 + 25 * i for i in range(25)]  # 0.50s .. 12.50s (f=625)
    em_noisy = _make_emissions(900, beats_24, beats_24[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02))
    # Inject phantom weak peak at 13.50s (f=675) and quiet gap after 12.50s
    em_noisy["event_probs"][675] = [0.42, 0.50, 0.08]

    g_rust = reconcile_beats_semi_markov(em_noisy, config=ReconcilerConfig())
    assert g_rust.beats_sec[-1] <= 12.6

    # Comparable rescoring must reward stopping at the genuine coda rather than extending over silent tail
    extended_grid = BeatGridV2(
        beats_sec=list(g_rust.beats_sec) + [13.00, 13.50],
        downbeat_indices=list(g_rust.downbeat_indices),
        metre_segments=list(g_rust.metre_segments),
        pickup_beats=g_rust.pickup_beats,
        tempo_bpm_median=g_rust.tempo_bpm_median,
        beat_confidences=list(g_rust.beat_confidences) + [0.06, 0.58],
    )
    sc_trimmed, _ = score_beatgrid_under_emissions(g_rust, em_noisy, config=ReconcilerConfig())
    sc_extended, _ = score_beatgrid_under_emissions(extended_grid, em_noisy, config=ReconcilerConfig())
    assert sc_trimmed > sc_extended

    # Active coda with genuine beats must NOT be truncated
    beats_28 = [25 + 25 * i for i in range(29)]  # up to 14.50s
    em_coda = _make_emissions(900, beats_28, beats_28[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02))
    g_coda = reconcile_beats_semi_markov(em_coda, config=ReconcilerConfig())
    assert g_coda.beats_sec[-1] >= 14.4

    # Mandatory trailing user lock must never be truncated
    tail_lock = [UserOverrideLock(kind="beat", time_sec=14.50)]
    g_locked = reconcile_beats_semi_markov(
        em_noisy, locks=tail_lock, config=ReconcilerConfig()
    )
    assert g_locked.beats_sec[-1] >= 14.4

    # Long (> 10s) silent tail with reachable noise click inside silent tail still trims to genuine final beat
    n_long_f = 1500  # 30s
    beats_long = [25 + 25 * i for i in range(25)]  # 0.50s .. 12.50s (17.5s silent tail)
    em_long_tail = _make_emissions(
        n_long_f, beats_long, beats_long[::4], ibi_sec=0.50, bg_ev=(0.94, 0.04, 0.02)
    )
    em_long_tail["event_probs"][1100] = [0.46, 0.46, 0.08]
    g_long_stop = reconcile_beats_semi_markov(em_long_tail, config=ReconcilerConfig())
    assert g_long_stop.beats_sec[-1] <= 12.6, (
        f"expected 17.5s silent tail trim back to <=12.6s, got {g_long_stop.beats_sec[-1]}"
    )


def test_long_piece_functional_and_beam_safety():
    n_f = 9000
    beats = [25 + 25 * i for i in range(350)]
    em = _make_emissions(n_f, beats, beats[::4], ibi_sec=0.50)
    g = reconcile_beats_semi_markov(em, config=ReconcilerConfig())
    assert len(g.beats_sec) >= 340
    assert math.isfinite(g.debug["dp_score"])

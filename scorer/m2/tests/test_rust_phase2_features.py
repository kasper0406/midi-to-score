"""Phase 2 Rust unit tests and Phase 0 fixture parity tests for `scorer.m2.features`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.features import (
    M2_NOTE_FEATURE_DIM,
    _compute_cluster_index_periodicity,
    _compute_stream_ioi_and_bt,
    build_model1_targets,
    encode_note_window_features,
    encode_piece_frames,
    extract_global_context_frames,
    slice_model1_global_window,
    slice_model1_window,
)
from scorer.m2.m2_decode import extract_note_grid_inputs
from scorer.m2.vocab import (
    EVENT_DOWNBEAT,
    EVENT_NO_EVENT,
    EVENT_OTHER_BEAT,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_GLOBAL_DIM,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_STRIDE,
    M1_WINDOW_FRAMES,
    M2_WINDOW_NOTES,
    NUM_IBI_BINS,
    PULSE_GROUPING_TO_ID,
    WRITTEN_TS_TO_ID,
)
from scorer.silence import sanitize_note_events, sanitize_pedal_intervals, trim_performance_silence
from scorer.types import NoteEvent, PedalInterval, TimeSignature

FIXTURE_DIR = Path(
    "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures"
)
GOLDEN_DIR = FIXTURE_DIR / "pipeline_golden"


def _assert_no_neg_zero(arr: np.ndarray) -> None:
    zeros = arr == 0.0
    if np.any(zeros):
        assert not np.any(np.signbit(arr[zeros]))


def test_encode_piece_frames_and_helpers_edge_cases() -> None:
    # Empty piece + flags + offset_semantics
    x_empty = encode_piece_frames([], [], offset_semantics=1.0, has_pedal_channel=False)
    assert x_empty.shape == (25, M1_INPUT_DIM)
    assert x_empty.dtype == np.float32
    assert np.all(x_empty[:, 176] == 1.0)
    assert np.all(x_empty[:, 178] == 0.0)
    assert np.all(x_empty[:, 179] == 1.0)
    _assert_no_neg_zero(x_empty)

    # Empty piece with total_duration_sec & cluster periodicity
    x_empty_v7 = encode_piece_frames(
        [], [], offset_semantics=-0.0, has_pedal_channel=True, total_duration_sec=2.0, include_cluster_periodicity=True
    )
    assert x_empty_v7.shape == (125, M1_INPUT_DIM_V7)
    _assert_no_neg_zero(x_empty_v7)

    # NaN onset/offset, out-of-piano-range pitches, held note/pedal before t=0
    notes = [
        NoteEvent(float("nan"), 0.5, 60, 80, "bad"),
        NoteEvent(-0.4, 0.3, 60, 80, "held"),
        NoteEvent(0.5, float("nan"), 64, 90, "nan_off"),
        NoteEvent(0.8, 1.1, 120, 75, "out_hi"),
        NoteEvent(1.2, 1.5, 10, 75, "out_lo"),
    ]
    pedals = [PedalInterval(-0.3, 0.4, 0.85), PedalInterval(0.6, float("nan"), 1.0)]
    x_edge = encode_piece_frames(notes, pedals, total_duration_sec=2.0, include_cluster_periodicity=True)
    assert x_edge.shape[1] == M1_INPUT_DIM_V7
    assert np.all(np.isfinite(x_edge))
    assert float(x_edge[0, 60 - 21]) == 0.0
    assert float(x_edge[0, 88 + 60 - 21]) > 0.9
    assert float(x_edge[0, 177]) == pytest.approx(0.85, abs=1e-6)
    assert float(x_edge[0, 180]) == 0.0
    _assert_no_neg_zero(x_edge)

    # Direct helper checks (_compute_stream_ioi_and_bt & _compute_cluster_index_periodicity)
    on_s = np.array([0.2 * i for i in range(12)], dtype=np.float64)
    vel_s = np.array([0.8 if i % 2 == 0 else 0.5 for i in range(12)], dtype=np.float32)
    nf = 150
    idx = np.arange(nf, dtype=np.int64)
    lo_w = np.maximum(0, idx - 75)
    hi_w = np.minimum(nf, idx + 76)
    loc_ioi, loc_bt = _compute_stream_ioi_and_bt(on_s, vel_s, nf, lo_w, hi_w)
    assert loc_ioi.shape == (nf,) and loc_ioi.dtype == np.float32
    assert loc_bt.shape == (nf,) and loc_bt.dtype == np.float32
    assert np.all(np.isfinite(loc_ioi)) and np.all(np.isfinite(loc_bt))
    assert float(np.mean(loc_bt[10:110])) > 0.0

    # Short stream returns zeros
    z_ioi, z_bt = _compute_stream_ioi_and_bt(on_s[:1], vel_s[:1], nf, lo_w, hi_w)
    assert np.all(z_ioi == 0.0) and np.all(z_bt == 0.0)

    # Cluster periodicity with a > 2s silent break masks out gap frames
    g_t = np.array([0.5, 1.0, 1.5, 2.0, 6.0, 6.5, 7.0, 7.5], dtype=np.float64)
    g_vel = np.array([0.9, 0.5, 0.9, 0.5, 0.9, 0.5, 0.9, 0.5], dtype=np.float32)
    g_pit = np.array([48.0, 60.0, 48.0, 60.0, 48.0, 60.0, 48.0, 60.0], dtype=np.float64)
    next_ioi = np.array([0.5, 0.5, 0.5, 4.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    med_ioi = np.full(8, 0.5, dtype=np.float64)
    f_times = np.arange(420, dtype=np.float64) * FRAME_HOP_SEC
    cp = _compute_cluster_index_periodicity(g_t, g_vel, g_pit, next_ioi, med_ioi, f_times)
    assert cp.shape == (420, 12) and cp.dtype == np.float32
    # Frame at 4.0 s (index 200) is > 1.0s away from both 2.0 and 6.0 -> masked to 0.0
    assert np.all(cp[200] == 0.0)


def test_build_targets_and_window_slicers_boundary_conditions() -> None:
    # < 2 beats -> baseline zero targets with event_mask == 1.0
    t0 = build_model1_targets(10, [0.5], [0.5], ["db"], [(0.0, TimeSignature(4, 4), 4)], compute_ibi_soft=False)
    assert "ibi_soft" not in t0
    assert t0["event"].shape == (10,) and t0["event"].dtype == np.int32
    assert t0["grouping"].shape == (5,) and t0["grouping"].dtype == np.int32
    assert np.all(t0["event"] == EVENT_NO_EVENT)
    assert np.all(t0["event_mask"] == 1.0)

    # num_frames == 0 with >= 2 beats
    t_zero = build_model1_targets(0, [0.5, 1.0], [0.5], ["db", "b"], [(0.0, TimeSignature(4, 4), 4)], compute_ibi_soft=True)
    assert t_zero["event"].shape == (0,)
    assert t_zero["ibi_soft"].shape == (0, NUM_IBI_BINS)
    assert t_zero["grouping"].shape == (0,)

    # Mixed 6/8 -> 4/4 with bR unreliable interval
    beats = [1.0 + 0.6 * k for k in range(12)]
    dbs = [beats[0], beats[2], beats[4], beats[8]]
    btypes = ["db", "b", "db", "b", "bR", "bR", "b", "b", "db", "b", "b", "b"]
    tss = [(0.0, TimeSignature(6, 8), 2), (beats[6], TimeSignature(4, 4), 4)]
    nf = int(np.ceil((beats[-1] + 2.0) * FRAME_RATE_HZ))
    tgts = build_model1_targets(nf, beats, dbs, btypes, tss, compute_ibi_soft=True)

    assert tgts["ibi_soft"].shape == (nf, NUM_IBI_BINS) and tgts["ibi_soft"].dtype == np.float32
    assert tgts["phase_sc"].shape == (nf, 2) and tgts["phase_sc"].dtype == np.float32
    assert tgts["event"][int(round(beats[0] * FRAME_RATE_HZ))] == EVENT_DOWNBEAT
    assert tgts["event"][int(round(beats[1] * FRAME_RATE_HZ))] == EVENT_OTHER_BEAT
    br_mid_f = int(round(0.5 * (beats[4] + beats[5]) * FRAME_RATE_HZ))
    assert tgts["event_mask"][br_mid_f] == 0.0
    assert tgts["metre_mask"][br_mid_f // M1_STRIDE] == 0.0
    assert tgts["event_mask"][0] == 0.0 and tgts["event_mask"][-1] == 0.0
    # Compound 6/8 subbeat pulses at 1/3 and 2/3
    assert tgts["subbeat"][int(round((beats[0] + 0.2) * FRAME_RATE_HZ))] == 1.0
    assert tgts["subbeat"][int(round((beats[0] + 0.4) * FRAME_RATE_HZ))] == 1.0

    # Window slicing: [1, 1536, 272] / [1, 1536, 284] shapes, negative start snap, float16 x_full
    x_full = np.ones((nf, M1_INPUT_DIM), dtype=np.float16)
    xw, mw, tw = slice_model1_window(x_full, tgts, -3, window_frames=M1_WINDOW_FRAMES)
    assert xw.shape == (M1_WINDOW_FRAMES, M1_INPUT_DIM) and xw.dtype == np.float32
    assert mw.shape == (M1_WINDOW_FRAMES,) and mw.dtype == np.float32
    assert tw is not None
    assert tw["grouping"].shape == (M1_WINDOW_FRAMES // M1_STRIDE,)
    assert np.all(mw[:4] == 0.0) and np.all(mw[4 : 4 + nf] == 1.0)
    assert tw["event"][4 + int(round(beats[0] * FRAME_RATE_HZ))] == EVENT_DOWNBEAT

    xw_none, mw_none, tw_none = slice_model1_window(x_full, None, 100)
    assert tw_none is None and xw_none.shape == (M1_WINDOW_FRAMES, M1_INPUT_DIM)
    assert mw_none.shape == (M1_WINDOW_FRAMES,)

    # Global context extraction & [1, 192, 64] slicing
    x_35 = np.zeros((35, M1_INPUT_DIM_V7), dtype=np.float32)
    x_35[34, 0] = 0.9  # A0 (pc=9)
    x_35[34, 88] = 0.6
    x_35[34, 177] = 0.75
    g_35 = extract_global_context_frames(x_35, stride=M1_GLOBAL_STRIDE)
    assert g_35.shape == (2, M1_GLOBAL_DIM) and g_35.dtype == np.float32
    assert float(g_35[1, 9]) == pytest.approx(0.9, abs=1e-6)
    assert float(g_35[1, 12 + 9]) == pytest.approx(0.2, abs=1e-6)
    assert float(g_35[1, 32]) == pytest.approx(0.25, abs=1e-6)

    xg, gm = slice_model1_global_window(g_35, 0)
    assert xg.shape == (M1_GLOBAL_TOKENS, M1_GLOBAL_DIM) and xg.dtype == np.float32
    assert gm.shape == (M1_GLOBAL_TOKENS,) and gm.dtype == np.float32
    assert np.all(gm[:72] == 0.0) and np.all(gm[72:74] == 1.0) and np.all(gm[74:] == 0.0)

    # Empty 1D & 2D global inputs
    for empty_g in (np.empty((0,), dtype=np.float32), np.empty((0, M1_GLOBAL_DIM), dtype=np.float32)):
        xg_e, gm_e = slice_model1_global_window(empty_g, 0)
        assert xg_e.shape == (M1_GLOBAL_TOKENS, M1_GLOBAL_DIM)
        assert np.all(gm_e == 0.0)


def test_encode_note_window_features_and_native_grid_parity() -> None:
    # Empty window
    fe, me = encode_note_window_features([], [], [], [], [], [], [], [])
    assert fe.shape == (M2_WINDOW_NOTES, M2_NOTE_FEATURE_DIM) and fe.dtype == np.float32
    assert me.shape == (M2_WINDOW_NOTES,) and me.dtype == np.float32
    assert np.all(fe == 0.0) and np.all(me == 0.0)

    # Mixed-metre BeatGridV2 with pickup + >512 notes truncation + offset_semantics
    beats = [0.5 * i for i in range(60)]
    dbs = [1, 5, 9, 13, 15, 17, 19, 21, 23, 25, 29, 33, 37, 41, 45, 49, 53, 57]
    segs = [
        MetreSegment(0, 3, PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
        MetreSegment(3, 9, PULSE_GROUPING_TO_ID["2-cmp"], WRITTEN_TS_TO_ID["6/8"], 1.5),
        MetreSegment(9, len(dbs), PULSE_GROUPING_TO_ID["4-sim"], WRITTEN_TS_TO_ID["4/4"], 1.0),
    ]
    grid = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=dbs,
        metre_segments=segs,
        pickup_beats=1,
        tempo_bpm_median=120.0,
        beat_confidences=[0.85 + 0.002 * i for i in range(len(beats))],
    )
    notes = [
        NoteEvent(0.04 * k, 0.04 * k + 0.12, 36 + (k % 48), 50 + (k % 70), f"n{k}")
        for k in range(540)
    ]
    pedals = [PedalInterval(0.0, 3.0, 1.0), PedalInterval(5.0, 8.0, 0.8)]

    for sem in (0.0, 1.0):
        b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(notes[:M2_WINDOW_NOTES], pedals, grid, offset_semantics=sem)
        n_b_pos, n_bib, n_ibis, n_g_ids, n_qpbs, n_confs = _native.features_extract_note_grid_inputs(
            notes[:M2_WINDOW_NOTES], grid._ensure_native()
        )
        np.testing.assert_allclose(n_b_pos, b_pos, atol=1e-12)
        np.testing.assert_allclose(n_bib, bib, atol=1e-12)
        np.testing.assert_allclose(n_ibis, ibis, atol=1e-12)
        np.testing.assert_array_equal(n_g_ids, g_ids)
        np.testing.assert_allclose(n_qpbs, qpbs, atol=1e-12)
        np.testing.assert_allclose(n_confs, confs, atol=1e-12)

        fw, mw = encode_note_window_features(
            notes, pedals, b_pos, bib, ibis, g_ids, qpbs, confs, offset_semantics=sem
        )
        fg, mg = _native.features_encode_note_window_features_for_grid(
            notes, pedals, grid._ensure_native(), offset_semantics=sem, window_size=M2_WINDOW_NOTES
        )
        assert fw.shape == (M2_WINDOW_NOTES, M2_NOTE_FEATURE_DIM) and fw.dtype == np.float32
        assert np.all(mw == 1.0)
        np.testing.assert_allclose(fg, fw, atol=1e-7)
        np.testing.assert_array_equal(mg, mw)
        assert np.all(fw[:, 24] == sem)
        _assert_no_neg_zero(fw)

    # 512 constant-velocity notes -> normalized velocity ch 15 must be exact 0.0 (no f32 drift)
    const_notes = [
        NoteEvent(0.25 * k, 0.25 * k + 0.15, 60 + (k % 12), 100, f"v{k}")
        for k in range(M2_WINDOW_NOTES)
    ]
    zeros = np.zeros(M2_WINDOW_NOTES, dtype=np.float64)
    ones = np.ones(M2_WINDOW_NOTES, dtype=np.float64)
    gids = np.full(M2_WINDOW_NOTES, 2, dtype=np.int32)
    f_const, _ = encode_note_window_features(const_notes, [], zeros, zeros, ones, gids, ones, ones)
    assert float(np.max(np.abs(f_const[:, 15]))) < 1e-7

    # Half-frame chroma lag rounding regression: regular 0.33s IOI => 0.33_f32 * 50.0_f32 == 16.5 -> lag 16 (not 17)
    ioi_033 = [
        NoteEvent(0.33 * k, 0.33 * k + 0.01, 60 if (k // 2) % 2 == 0 else 61, 80, f"r{k}")
        for k in range(24)
    ]
    x_033 = encode_piece_frames(ioi_033, [])
    chroma_raw = np.zeros((x_033.shape[0], 12), dtype=np.float32)
    for oct_s in range(0, 84, 12):
        chroma_raw += x_033[:, 88 + oct_s : 88 + oct_s + 12] + 2.0 * x_033[:, oct_s : oct_s + 12]
    chroma_raw[:, :4] += x_033[:, 172:176] + 2.0 * x_033[:, 84:88]
    chroma = np.roll(chroma_raw, 9, axis=1)
    cs_c = np.zeros((x_033.shape[0] + 1, 12), dtype=np.float32)
    np.cumsum(chroma, axis=0, out=cs_c[1:])
    idx_f = np.arange(x_033.shape[0])
    c_sm = cs_c[np.minimum(len(idx_f), idx_f + 6)] - cs_c[np.maximum(0, idx_f - 5)]
    c_norm = np.linalg.norm(c_sm, axis=1, keepdims=True)
    c_unit = np.where(c_norm > 1e-4, c_sm / np.maximum(1e-4, c_norm), 0.0)
    f_chk = 176
    exp_lag16 = 0.5 * (float(np.dot(c_unit[f_chk], c_unit[f_chk - 16])) + float(np.dot(c_unit[f_chk], c_unit[f_chk + 16])))
    exp_lag17 = 0.5 * (float(np.dot(c_unit[f_chk], c_unit[f_chk - 17])) + float(np.dot(c_unit[f_chk], c_unit[f_chk + 17])))
    assert abs(exp_lag16 - exp_lag17) > 0.4
    assert float(x_033[f_chk, 269]) == pytest.approx(exp_lag16, abs=1e-6)


@pytest.mark.skipif(not GOLDEN_DIR.is_dir(), reason="Phase 0 Rust migration golden fixtures not present locally")
@pytest.mark.parametrize("name", ["asap_shi05m_clean", "asap_shi05m_v050", "synth_adversarial"])
def test_phase0_pipeline_golden_features_parity(name: str) -> None:
    meta = json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))
    npz = np.load(GOLDEN_DIR / f"{name}_tensors.npz")

    notes = sorted(
        sanitize_note_events([NoteEvent(**d) for d in meta["notes_in"]]),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    pedals = sorted(
        sanitize_pedal_intervals([PedalInterval(**d) for d in meta["pedals_in"]]),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )
    w_notes, w_pedals, trim_off = trim_performance_silence(notes, pedals)
    assert trim_off == pytest.approx(float(meta["trim_offset_sec"]), abs=1e-9)

    sem = float(meta["offset_semantics"])
    m1_x = encode_piece_frames(w_notes, w_pedals, offset_semantics=sem, include_cluster_periodicity=True)
    exp_m1_x = npz["m1_x"]
    assert m1_x.shape == exp_m1_x.shape and m1_x.dtype == np.float32
    _assert_no_neg_zero(m1_x)

    # Exact parity on discrete/mask channels
    for ch in (176, 178, 179, 180, 181, 198, 205):
        np.testing.assert_array_equal(m1_x[:, ch], exp_m1_x[:, ch])

    # Continuous parity (atol=1e-6, rtol=1e-5 across base/register/cluster channels; comb channels within 1e-5 due to glibc log1pf vs AVX2 SIMD log1pf)
    np.testing.assert_allclose(m1_x[:, :208], exp_m1_x[:, :208], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(m1_x[:, 263:], exp_m1_x[:, 263:], atol=1e-6, rtol=1e-5)
    comb_diff = np.abs(m1_x[:, 208:263] - exp_m1_x[:, 208:263])
    comb_tol = 1e-6 + 1e-5 * np.abs(exp_m1_x[:, 208:263])
    assert float(np.mean(comb_diff <= comb_tol)) > 0.999
    np.testing.assert_allclose(m1_x[:, 208:263], exp_m1_x[:, 208:263], atol=1e-5, rtol=1e-5)

    # Global context [T_g, 64]
    m1_xg = extract_global_context_frames(m1_x)
    exp_m1_xg = npz["m1_xg"]
    assert m1_xg.shape == exp_m1_xg.shape and m1_xg.dtype == np.float32
    _assert_no_neg_zero(m1_xg)
    np.testing.assert_allclose(m1_xg, exp_m1_xg, atol=1e-6, rtol=1e-5)

    # Model 1 window & global window static shapes ([1, 1536, 284], [1, 192, 64])
    wg = meta["work_grid_v2"]
    ev = npz["m1_event_probs"]
    beats = wg["beats_sec"]
    beat_confs = [
        float(ev[int(round(t * FRAME_RATE_HZ)), 1] + ev[int(round(t * FRAME_RATE_HZ)), 2])
        if 0 <= int(round(t * FRAME_RATE_HZ)) < len(ev)
        else 0.5
        for t in beats
    ]
    work_grid = BeatGridV2(
        beats_sec=beats,
        downbeat_indices=wg["downbeat_indices"],
        metre_segments=[MetreSegment(**s) for s in wg["metre_segments"]],
        pickup_beats=int(wg.get("pickup_beats", meta["grid_v2"].get("pickup_beats", 0))),
        tempo_bpm_median=float(wg.get("tempo_bpm_median", meta["grid_v2"].get("tempo_bpm_median", 120.0))),
        beat_confidences=beat_confs,
    )
    dbs = [beats[i] for i in wg["downbeat_indices"]]
    btypes = ["db" if i in set(wg["downbeat_indices"]) else "b" for i in range(len(beats))]
    tss = [
        (0.0, work_grid.metre_segments[0].time_signature, work_grid.metre_segments[0].beats_per_bar)
    ]
    tgts = build_model1_targets(m1_x.shape[0], beats, dbs, btypes, tss, compute_ibi_soft=True)
    xw, mw, tw = slice_model1_window(m1_x, tgts, 0)
    xg_w, gm_w = slice_model1_global_window(m1_xg, 0)
    assert xw[None, ...].shape == (1, M1_WINDOW_FRAMES, M1_INPUT_DIM_V7)
    assert mw[None, ...].shape == (1, M1_WINDOW_FRAMES)
    assert tw is not None and tw["grouping"].shape == (M1_WINDOW_FRAMES // M1_STRIDE,)
    assert xg_w[None, ...].shape == (1, M1_GLOBAL_TOKENS, M1_GLOBAL_DIM)
    assert gm_w[None, ...].shape == (1, M1_GLOBAL_TOKENS)

    # Model 2 window 0: [512, 64] + mask [512] via both Python wrapper & NativeBeatGrid direct binding
    b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(
        w_notes, w_pedals, work_grid, offset_semantics=sem
    )
    m2_x1, m2_mask = encode_note_window_features(
        w_notes[:M2_WINDOW_NOTES],
        w_pedals,
        b_pos[:M2_WINDOW_NOTES],
        bib[:M2_WINDOW_NOTES],
        ibis[:M2_WINDOW_NOTES],
        g_ids[:M2_WINDOW_NOTES],
        qpbs[:M2_WINDOW_NOTES],
        confs[:M2_WINDOW_NOTES],
        offset_semantics=sem,
    )
    m2_x1_g, m2_mask_g = _native.features_encode_note_window_features_for_grid(
        w_notes, w_pedals, work_grid._ensure_native(), offset_semantics=sem, window_size=M2_WINDOW_NOTES
    )
    exp_m2_x1 = npz["m2_x1_w0"]
    exp_m2_mask = npz["m2_mask_w0"]
    assert m2_x1.shape == exp_m2_x1.shape and m2_x1.dtype == np.float32
    assert m2_mask.shape == exp_m2_mask.shape and m2_mask.dtype == np.float32
    _assert_no_neg_zero(m2_x1)
    np.testing.assert_array_equal(m2_mask, exp_m2_mask)
    np.testing.assert_array_equal(m2_mask_g, exp_m2_mask)
    for ch in (*range(1, 13), 24, 27, 28, *range(37, 45), *range(47, 57), 58, 61, 62, 63):
        np.testing.assert_array_equal(m2_x1[:, ch], exp_m2_x1[:, ch])
    np.testing.assert_allclose(m2_x1, exp_m2_x1, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(m2_x1_g, exp_m2_x1, atol=1e-6, rtol=1e-5)

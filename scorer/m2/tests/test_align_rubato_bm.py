"""CPU tests for Wave 2 1A: Alignment fix, Multi-TS PDMX filter/dedup, boundary crops, 1C rubato, BM jitter consistency & OOF provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scorer.m2.beat_metre_nnx import (
    ALIGNMENT_VERSION,
    BeatMetreConfig,
    BeatMetreTransformerNNX,
    OCTAVE_DOUBLE,
    OCTAVE_HALF,
    OCTAVE_ONE,
    _align_beat_targets,
    _align_predicted_grid_targets,
    _build_augmented_bm_example,
    _build_real_grid_bm_example,
    _sample_bm_batch,
    build_muon_optimizer,
    build_oof_production_grid_cache,
    compute_beat_metre_loss,
    jitter_performance_for_consistency,
    project_ts_transitions,
    validate_oof_production_grid_cache,
)
from scorer.m2.beatgrid_v2 import BeatGridV2
from scorer.m2.synth import ScoreBar, ScoreNote
from scorer.m2.train_model1 import (
    CachedPieceData,
    _sample_window_from_cached,
    _sample_window_from_pdmx,
    compute_model1_loss,
    filter_and_dedup_pdmx_scores,
    get_pdmx_eligible_transition_quarters,
    is_eligible_multi_ts_score,
    slice_score_window_centered,
    warp_performance_with_rubato_curve,
)
from scorer.m2.vocab import (
    BM_FEATURE_DIM_V4,
    M1_INPUT_DIM,
    M1_WINDOW_FRAMES,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
)
from scorer.m2.features import build_model1_targets, encode_piece_frames
from scorer.m2.model1_nnx import Model1Config, SymbolicBeatTrackerNNX
from scorer.m2.vocab import FRAME_RATE_HZ
from scorer.types import NoteEvent, PedalInterval, TimeSignature


def _make_score_bars_and_notes(bar_specs: list[tuple[int, int, int]]) -> tuple[list[ScoreBar], list[ScoreNote]]:
    """Build sequential ScoreBar + ScoreNote objects from `(n_bars, ts_num, ts_den)` segments."""
    bars: list[ScoreBar] = []
    notes: list[ScoreNote] = []
    cur_q = 0.0
    for count, num, den in bar_specs:
        len_q = float(num) * (4.0 / float(den))
        for _ in range(count):
            bars.append(ScoreBar(cur_q, len_q, num, den))
            for k in range(num):
                notes.append(ScoreNote(cur_q + k * (len_q / num), 0.45, 60 + (k % 5), 1, 1))
                notes.append(ScoreNote(cur_q + k * (len_q / num), 0.90, 48, 2, 1))
            cur_q += len_q
    return bars, notes


def _make_perf_from_beats(
    beats: np.ndarray,
    ts_changes: list[tuple[int, TimeSignature, int]],
    *,
    first_downbeat_idx: int = 0,
) -> tuple[list[NoteEvent], list[PedalInterval], list[float], list[float], list[tuple[float, TimeSignature, int]]]:
    """Generate clean notes, pedals, downbeats, and time_signatures aligned to an exact beat array."""
    beats_list = [float(b) for b in beats]
    ts_sorted = sorted(ts_changes, key=lambda x: x[0])
    ts_list = [(float(beats[idx]), ts_obj, bpb) for idx, ts_obj, bpb in ts_sorted if idx < len(beats)]

    downbeats: list[float] = []
    b = first_downbeat_idx
    ts_ptr = 0
    while b < len(beats):
        while ts_ptr + 1 < len(ts_sorted) and ts_sorted[ts_ptr + 1][0] <= b:
            ts_ptr += 1
        cur_bpb = ts_sorted[ts_ptr][2]
        downbeats.append(float(beats[b]))
        next_chg = ts_sorted[ts_ptr + 1][0] if ts_ptr + 1 < len(ts_sorted) else len(beats)
        b_next = b + cur_bpb
        if b < next_chg < b_next:
            b = next_chg
        else:
            b = b_next

    notes: list[NoteEvent] = []
    pedals: list[PedalInterval] = []
    db_set = set(round(d, 4) for d in downbeats)
    for idx, t in enumerate(beats_list[:-1]):
        ibi = max(0.15, beats_list[idx + 1] - t)
        is_db = round(t, 4) in db_set
        vel = 96 if is_db else 74
        notes.append(NoteEvent(t, t + 0.45 * ibi, 64 if is_db else 67, vel, f"n_{idx}_a"))
        notes.append(NoteEvent(t + 0.5 * ibi, t + 0.85 * ibi, 60, 66, f"n_{idx}_b"))
        if is_db:
            notes.append(NoteEvent(t, t + 0.8 * ibi, 48, 92, f"n_{idx}_bass"))
            pedals.append(PedalInterval(t, t + 0.9 * ibi, 80))
    return notes, pedals, beats_list, downbeats, ts_list


# ---------------------------------------------------------------------------
# (a) Alignment Fix & Transition Event Projection
# ---------------------------------------------------------------------------
def test_oracle_transition_retention_100pct_edge_cases():
    """Oracle est==ref retains 100% of +-4-beat transition labels across final-bar, tempo-jump & pickup cases."""
    # Case 1: Pickup anacrusis (beat 2 is first downbeat), sharp 2.2x tempo jump right at TS change, AND last-bar TS change!
    ibis = [0.5] * 14 + [1.1] * 8 + [0.45] * 11
    # Ensure exact last beat flips to 3/4!
    beats = np.concatenate([[0.5], 0.5 + np.cumsum(ibis)])
    n_b = len(beats)
    assert n_b == 34
    ts_changes = [
        (0, TimeSignature(4, 4), 4),
        (14, TimeSignature(3, 4), 3),
        (22, TimeSignature(6, 8), 2),
        (n_b - 1, TimeSignature(5, 4), 5),  # final beat transition!
    ]
    _, _, b_list, dbs, ts_list = _make_perf_from_beats(beats, ts_changes, first_downbeat_idx=2)

    db_t, grp_t, wts_t, m_mask, oct_t, oct_m, details = _align_predicted_grid_targets(
        b_list,
        b_list,
        dbs,
        ts_list,
        return_details=True,
    )
    assert details["alignment_version"] == ALIGNMENT_VERSION
    assert np.all(oct_t == OCTAVE_ONE)
    assert np.all(oct_m == 1.0)
    assert np.all(m_mask == 1.0), f"Oracle alignment must retain 100% of beats; dropped={np.where(m_mask < 0.5)[0]}"

    eligible = details["eligible_transitions"]
    projected = details["projected_transitions"]
    assert eligible == [14, 22, n_b - 1]
    assert projected == [(14, 14), (22, 22), (n_b - 1, n_b - 1)]
    ts_win = details["ts_change"]
    for idx_chg in eligible:
        lo, hi = max(0, idx_chg - 4), min(n_b, idx_chg + 5)
        assert np.all(ts_win[lo:hi] == 1.0)
        assert np.all(m_mask[lo:hi] == 1.0)
    assert grp_t[n_b - 1] == ts_to_pulse_grouping_id(TimeSignature(5, 4), annotated_bpb=5)
    assert wts_t[n_b - 1] == ts_to_written_id(TimeSignature(5, 4))
    assert float(details["beat_phase"][2]) == pytest.approx(0.0)


def test_project_ts_transitions_monotonic_tie_breaking_and_octave_masking():
    """Close transitions stay strictly monotonic without collapsing unless compressed <1 est beat."""
    ref_beats = np.arange(0.0, 20.0, 0.5)
    ref_grp = np.zeros(len(ref_beats), dtype=np.int32)
    ref_wts = np.zeros(len(ref_beats), dtype=np.int32)
    # Two nearby transitions separated by 1 beat: r=10 (5.0s) and r=11 (5.5s)
    ref_grp[10:11] = 1
    ref_grp[11:] = 2
    ref_wts[10:11] = 1
    ref_wts[11:] = 2

    # Slightly shifted 1x estimated grid where r=10 is equidistant/ambiguous with r=11 near est[10]/est[11]
    est_beats = ref_beats.copy()
    est_beats[10] = 5.20  # within 0.65*0.5=0.325 of BOTH 5.0 (d=0.20) and 5.5 (d=0.30)
    est_beats[11] = 5.75  # within 0.325 of 5.5 (d=0.25)

    projected, ts_win, eligible = project_ts_transitions(est_beats, ref_beats, ref_grp, ref_wts)
    assert eligible == [10, 11]
    assert projected == [(10, 10), (11, 11)]  # strictly monotonic, zero collapse!
    assert len({e for _, e in projected}) == 2
    assert np.all(ts_win[6:16] == 1.0)

    # Now test 0.5x octave compression where est_beats only has a single beat at 5.25s between 4.0 and 6.5
    est_compressed = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.25, 6.5, 7.5, 8.5], dtype=np.float64)
    proj_c, _, elig_c = project_ts_transitions(est_compressed, ref_beats, ref_grp, ref_wts)
    assert elig_c == [10, 11]
    assert proj_c == [(10, 5), (11, 5)]  # forced collapse only when single candidate exists!

    # Regression test: 3 consecutive changes competing for 2 candidates must NEVER reverse chronological order
    ref_b3 = np.arange(0.0, 20.0, 0.5)
    ref_g3 = np.zeros(len(ref_b3), dtype=np.int32)
    ref_w3 = np.zeros(len(ref_b3), dtype=np.int32)
    ref_g3[10] = 1
    ref_g3[11] = 2
    ref_g3[12:] = 3
    est_b3 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.20, 5.75, 6.5, 7.5], dtype=np.float64)
    proj3, _, elig3 = project_ts_transitions(est_b3, ref_b3, ref_g3, ref_w3)
    assert elig3 == [10, 11, 12]
    est_indices3 = [e for _r, e in proj3]
    assert est_indices3 == sorted(est_indices3)  # strictly non-decreasing, zero [0, 1, 0] reversal!

    # Regression test: projected boundary beat e_chg gets POST-transition grouping & written_ts labels
    ref_reg = 0.5 + np.arange(20, dtype=np.float64) * 0.5  # r=10 is t=5.5s
    dbs_reg = [ref_reg[0], ref_reg[4], ref_reg[8], ref_reg[10], ref_reg[13], ref_reg[16]]
    ts_reg = [(ref_reg[0], TimeSignature(4, 4), 4), (ref_reg[10], TimeSignature(3, 4), 3)]
    est_reg = ref_reg.copy()
    est_reg[9] = 5.24  # 0.26s before r=10 (5.5s), closer to r=9 (5.0s, dist=0.24s)
    est_reg[10] = 5.77  # 0.27s after r=10 (5.5s) -> project_ts_transitions picks e_chg=9!
    _db_reg, grp_reg, wts_reg, m_reg, _o_reg, _om_reg, det_reg = _align_predicted_grid_targets(
        est_reg, ref_reg, dbs_reg, ts_reg, return_details=True
    )
    assert det_reg["projected_transitions"] == [(10, 9)]
    assert m_reg[8] == 1.0 and m_reg[9] == 1.0 and m_reg[10] == 1.0
    assert grp_reg[8] == ts_to_pulse_grouping_id(TimeSignature(4, 4), annotated_bpb=4)
    assert grp_reg[9] == ts_to_pulse_grouping_id(TimeSignature(3, 4), annotated_bpb=3)
    assert wts_reg[9] == ts_to_written_id(TimeSignature(3, 4))

    # Octave masking: half/double regions must keep metre_mask == 0.0 and valid oct_tgt even with tempo-jump rescue
    ts_sig = [(0.0, TimeSignature(4, 4), 4)]
    full_ref = np.arange(0.5, 20.5, 0.5)
    dbs = list(full_ref[::4])
    est_half = full_ref[::2]
    _db, _grp, _wts, m_h, oct_h, om_h = _align_predicted_grid_targets(est_half, full_ref, dbs, ts_sig)
    assert np.all(m_h == 0.0)
    assert np.all(oct_h[om_h > 0.5] == OCTAVE_HALF)

    est_dbl = np.sort(np.concatenate([full_ref, 0.5 * (full_ref[:-1] + full_ref[1:])]))
    _db, _grp, _wts, m_d, oct_d, om_d = _align_predicted_grid_targets(est_dbl, full_ref, dbs, ts_sig)
    assert np.all(m_d == 0.0)
    assert np.all(oct_d[om_d > 0.5] == OCTAVE_DOUBLE)


# ---------------------------------------------------------------------------
# (b) PDMX >=2-bar Multi-TS Filtering & Canonical Deduplication
# ---------------------------------------------------------------------------
def test_pdmx_multi_ts_filtering_and_canonical_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Filters 1-bar micro-splits while keeping >=2-bar multi-TS scores and canonical dedup keeps fullest copy."""
    b_micro, n_micro = _make_score_bars_and_notes([(4, 4, 4), (1, 3, 4), (4, 4, 4)])  # 1-bar micro-split glitch
    b_valid1, n_valid1 = _make_score_bars_and_notes([(3, 4, 4), (3, 3, 4)])
    b_valid_dup_sparse, n_valid_dup_sparse = _make_score_bars_and_notes([(3, 4, 4), (3, 3, 4)])
    n_valid_dup_sparse = n_valid_dup_sparse[:-4]  # fewer notes -> dedup should prefer n_valid1
    b_valid2, n_valid2 = _make_score_bars_and_notes([(2, 6, 8), (4, 4, 4), (2, 3, 4)])

    assert not is_eligible_multi_ts_score(b_micro, min_segment_bars=2, clean_spurious=False)
    assert is_eligible_multi_ts_score(b_valid1, min_segment_bars=2)
    assert is_eligible_multi_ts_score(b_valid2, min_segment_bars=2)
    assert len(get_pdmx_eligible_transition_quarters(b_valid2, min_segment_bars=2)) == 2

    scores = [
        (b_micro, n_micro, True),
        (b_valid_dup_sparse, n_valid_dup_sparse, True),
        (b_valid1, n_valid1, True),
        (b_valid2, n_valid2, True),
    ]
    metas = [
        {"composer": "Frederic Chopin", "title": "Glitch Etude"},
        {"composer": "Chopin, F.", "title": "Mazurka Op. 7 No. 1"},
        {"composer": "Frédéric Chopin", "title": "Mazurka, Op. 7 No. 1!"},
        {"composer": "Claude Debussy", "title": "Suite Bergamasque"},
    ]
    kept, stats = filter_and_dedup_pdmx_scores(
        scores,
        records_meta=metas,
        multi_ts_only=True,
        min_segment_bars=2,
        dedup=True,
        clean_spurious=False,
    )
    assert len(kept) == 2
    assert stats["dropped_micro_split"] == 1
    assert stats["dedup_removed"] == 1
    # Fuller Chopin copy preserved
    assert len(kept[0][1]) == len(n_valid1)

    # Untitled scores with placeholder canonical_work_id ("::" or "chopin::") fall back to structural sig
    b_un1, n_un1 = _make_score_bars_and_notes([(3, 4, 4), (3, 3, 4)])
    b_un2, n_un2 = _make_score_bars_and_notes([(4, 6, 8), (3, 5, 4)])
    kept_un, _ = filter_and_dedup_pdmx_scores(
        [(b_un1, n_un1, True), (b_un2, n_un2, True)],
        records_meta=[
            {"composer": "Unknown", "title": "", "canonical_work_id": "::"},
            {"composer": "Chopin", "title": "", "canonical_work_id": "chopin::"},
        ],
        multi_ts_only=True,
        dedup=True,
    )
    assert len(kept_un) == 2

    # Placeholder canonical_work_id without title ("chopin::") on two identical structural scores STILL collapses
    kept_un_dup, _ = filter_and_dedup_pdmx_scores(
        [(b_un2, n_un2, True), (b_un2, n_un2, True)],
        records_meta=[
            {"composer": "", "title": "", "canonical_work_id": "chopin::"},
            {"composer": "", "title": "", "canonical_work_id": "other::"},
        ],
        multi_ts_only=True,
        dedup=True,
    )
    assert len(kept_un_dup) == 1

    # Bounded streaming loader respects max_scores cap cleanly
    import gzip
    from scorer.m2.train_model1 import load_pdmx_multi_ts_scores

    shard_dir = tmp_path / "pdmx_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for k_i, (bars_x, notes_x, title_x) in enumerate(
        [(b_un1, n_un1, "Piece One"), (b_un2, n_un2, "Piece Two"), (b_valid1, n_valid1, "Piece Three")]
    ):
        recs.append(
            json.dumps(
                {
                    "title": title_x,
                    "composer": f"Comp {k_i}",
                    "canonical_work_id": f"comp_{k_i}::{title_x.lower()}",
                    "bars": [[b.start_q, b.len_q, b.ts_num, b.ts_den] for b in bars_x],
                    "notes": [[n.onset_q, n.dur_q, n.pitch, n.staff, n.voice] for n in notes_x],
                }
            )
        )
    shard_file = shard_dir / "pdmx_000.jsonl.gz"
    with gzip.open(shard_file, "wt", encoding="utf-8") as gf:
        gf.write("\n".join(recs) + "\n")
    monkeypatch.setattr("scorer.m2.pdmx_filter.resolve_pdmx_shards", lambda _d, manifest_path=None: [shard_file])
    capped = load_pdmx_multi_ts_scores(shard_dir, max_scores=2, multi_ts_only=True, dedup=True)
    assert len(capped) == 2


# ---------------------------------------------------------------------------
# (c) Boundary-Centered Cropping (>1024-beat BM & Long M1 Windows)
# ---------------------------------------------------------------------------
def test_boundary_centered_cropping_captures_late_transitions():
    """Boundary-centered crops capture TS boundaries past beat 1024 / past 30.72s cleanly."""
    rng = np.random.default_rng(123)
    # 1600 beats with a late TS change only at beat 1250
    beats = 0.5 + np.arange(1600, dtype=np.float64) * 0.5
    ts_specs = [(0, TimeSignature(4, 4), 4), (1250, TimeSignature(3, 4), 3)]
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(beats, ts_specs)

    seen_late_changes = 0
    seen_crop_signatures = set()
    for s in range(6):
        ex = _build_augmented_bm_example(
            notes,
            pedals,
            b_list,
            dbs,
            ts_list,
            np.random.default_rng(1000 + s),
            max_beats=1024,
            augment=False,
            boundary_crop_prob=1.0,
        )
        m_valid = ex["metre_mask"] > 0.5
        ts_ids = ex["written_ts"][m_valid]
        if len(set(ts_ids.tolist())) >= 2:
            seen_late_changes += 1
        seen_crop_signatures.add(tuple(ex["written_ts"][:1024].tolist()))
    assert seen_late_changes == 6
    assert len(seen_crop_signatures) >= 2  # jittered crop offsets vary across seeds

    # Real-grid BM boundary cropping on predicted grid > max_beats=128
    ts_real = [(0, TimeSignature(4, 4), 4), (240, TimeSignature(3, 4), 3)]
    _, _, _, dbs_r, ts_list_r = _make_perf_from_beats(beats[:300], ts_real)
    db_idx_r = [i for i in range(300) if any(abs(b_list[i] - d) < 1e-4 for d in dbs_r)]
    ex_r = _build_real_grid_bm_example(
        {
            "notes": notes[:500],
            "pedals": pedals[:100],
            "beats_sec": b_list[:300],
            "downbeats_sec": dbs_r,
            "time_signatures": ts_list_r,
            "pred_grid": BeatGridV2(
                beats_sec=b_list[:300],
                downbeat_indices=db_idx_r,
                metre_segments=[],
                beat_confidences=[0.9] * 300,
            ),
            "m1_preds": None,
        },
        rng,
        max_beats=128,
        boundary_crop_prob=1.0,
    )
    assert len(set(ex_r["written_ts"][ex_r["metre_mask"] > 0.5].tolist())) >= 2

    # Model 1 cached window boundary cropping on a 160s piece with change at ~120s
    m1_beats = 0.5 + np.arange(320, dtype=np.float64) * 0.5
    m1_ts = [(0, TimeSignature(4, 4), 4), (240, TimeSignature(3, 4), 3)]
    m1_notes, m1_pedals, m1_blist, m1_dbs, m1_tslist = _make_perf_from_beats(m1_beats, m1_ts)
    cached_item = CachedPieceData(
        piece_id="p_late",
        canonical_work_id="w_late",
        split="train",
        source_kind="asap_clean",
        steadiness="rubato",
        has_ts_change=True,
        is_rare_metre=True,
        offset_semantics=0.0,
        duration_sec=float(m1_blist[-1]) + 1.0,
        notes=m1_notes,
        pedals=m1_pedals,
        x=None,
        targets=None,
        beats_sec=m1_blist,
        downbeats_sec=m1_dbs,
        beat_types=["b"] * len(m1_blist),
        time_signatures=m1_tslist,
    )
    m1_hits = 0
    for s in range(6):
        _xw, mw, tw, _xg, _gm = _sample_window_from_cached(
            cached_item,
            np.random.default_rng(200 + s),
            global_tokens=0,
            boundary_crop_prob=1.0,
        )
        valid = tw["metre_mask"] > 0.5
        if np.any(valid) and float(np.max(tw["ts_change"][valid])) > 0.5:
            m1_hits += 1
    assert m1_hits >= 5

    # Score-level PDMX boundary slicing + synthesis preservation (no second crop discarding boundary)
    long_bars, long_notes = _make_score_bars_and_notes([(80, 4, 4), (40, 3, 4)])
    s_bars, s_notes = slice_score_window_centered(long_bars, long_notes, rng, target_window_sec=40.0)
    assert len({(b.ts_num, b.ts_den) for b in s_bars}) >= 2
    assert len(s_notes) > 20
    pdmx_win_hits = 0
    for s in range(4):
        _xp, _mp, tp, _xgp, _gmp = _sample_window_from_pdmx(
            [(long_bars, long_notes, True)],
            np.random.default_rng(700 + s),
            global_tokens=0,
            boundary_crop_prob=1.0,
        )
        v_tok = tp["metre_mask"] > 0.5
        if np.any(v_tok) and float(np.max(tp["ts_change"][v_tok])) > 0.5:
            pdmx_win_hits += 1
    assert pdmx_win_hits == 4


# ---------------------------------------------------------------------------
# (d) 1C Rubato Warping Coordinate Alignment & Sparse-Opening Diversity
# ---------------------------------------------------------------------------
def test_1c_rubato_warp_coordinate_alignment_and_sparse_opening():
    """1C tempo-curve warping preserves exact beat/downbeat/TS/note synchronization and ZERO note drops."""
    rng = np.random.default_rng(77)
    beats = 0.5 + np.arange(48, dtype=np.float64) * 0.5
    ts_specs = [(0, TimeSignature(4, 4), 4), (24, TimeSignature(3, 4), 3)]
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(beats, ts_specs)

    w_notes, w_pedals, w_beats, w_dbs, w_ts = warp_performance_with_rubato_curve(
        notes, pedals, b_list, dbs, ts_list, rng
    )
    assert len(w_notes) == len(notes)
    assert len(w_pedals) == len(pedals)
    assert len(w_beats) == len(b_list)
    assert np.all(np.diff(w_beats) > 0.08)

    # Every warped downbeat aligns exactly with a warped beat
    wb_arr = np.asarray(w_beats)
    for db in w_dbs:
        assert float(np.min(np.abs(wb_arr - db))) < 1e-6

    # Warped TS transition matches warped beat 24 identically
    assert abs(w_ts[1][0] - w_beats[24]) < 1e-6

    # Model 1 sampling with rubato_aug_prob=1.0 & sparse_opening_prob=1.0
    pdmx_bars, pdmx_notes = _make_score_bars_and_notes([(12, 4, 4), (8, 3, 4)])
    xw, mw, tw, xg, gm = _sample_window_from_pdmx(
        [(pdmx_bars, pdmx_notes, True)],
        rng,
        global_tokens=0,
        boundary_crop_prob=1.0,
        rubato_aug_prob=1.0,
        sparse_opening_prob=1.0,
    )
    assert xw.shape == (M1_WINDOW_FRAMES, M1_INPUT_DIM)
    assert np.all(np.isfinite(xw))
    assert xg is None and gm is None
    assert float(np.sum(mw)) > 100.0
    assert float(np.sum(tw["event"] > 0)) >= 8.0


# ---------------------------------------------------------------------------
# (e) BeatMetre Audio-Jitter Consistency Loss & Finite Gradients
# ---------------------------------------------------------------------------
def test_beat_metre_jitter_consistency_parity_gradients_and_step():
    """Jitter consistency is 0 on clean==jitter, positive & differentiable when perturbed, ZERO drops."""
    rng = np.random.default_rng(99)
    beats = 0.5 + np.arange(40, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(
        beats, [(0, TimeSignature(4, 4), 4), (20, TimeSignature(3, 4), 3)]
    )

    j_notes, j_pedals = jitter_performance_for_consistency(notes, pedals, rng, onset_jitter_ms=11.0)
    assert len(j_notes) == len(notes)
    assert len(j_pedals) == len(pedals)

    batch = _sample_bm_batch(
        [[{"notes": notes, "pedals": pedals, "beats_sec": b_list, "downbeats_sec": dbs, "time_signatures": ts_list}]],
        [],
        [],
        None,
        batch_size=2,
        rng=rng,
        mix_weights=(0.0, 1.0, 0.0),
        feature_dim=BM_FEATURE_DIM_V4,
        jitter_consistency_weight=0.4,
        jitter_onset_ms=11.0,
    )
    assert "x_beats_jitter" in batch
    assert batch["x_beats_jitter"].shape == batch["x_beats"].shape == (2, 1024, BM_FEATURE_DIM_V4)
    sub = {k: jnp.asarray(v) for k, v in batch.items()}
    # Ensure at least some valid/metre beats exist
    assert float(jnp.sum(sub["metre_mask"])) > 10.0

    cfg = BeatMetreConfig(
        feature_dim=BM_FEATURE_DIM_V4,
        d_model=32,
        num_heads=2,
        num_layers=2,
        ffn_mult=2,
        dropout_rate=0.0,
        compute_dtype="float32",
    )
    model = BeatMetreTransformerNNX(cfg, rngs=nnx.Rngs(0))

    # Parity: clean == clean must yield 0.0 consistency loss and exact base total match
    sub_same = dict(sub)
    sub_same["x_beats_jitter"] = sub["x_beats"]
    tot_base, m_base = compute_beat_metre_loss(model, sub, deterministic=True, jitter_consistency_weight=0.0)
    tot_same, m_same = compute_beat_metre_loss(model, sub_same, deterministic=True, jitter_consistency_weight=0.5)
    assert float(m_same["jitter_consistency"]) == pytest.approx(0.0, abs=1e-6)
    assert float(tot_same) == pytest.approx(float(tot_base), abs=1e-6)

    # Perturbed pair: positive finite consistency loss + non-zero finite gradients
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(p):
        m = nnx.merge(graphdef, p, rest)
        return compute_beat_metre_loss(m, sub, deterministic=False, rngs=nnx.Rngs(7), jitter_consistency_weight=0.5)

    (tot_j, m_j), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    assert np.isfinite(float(tot_j))
    assert float(m_j["jitter_consistency"]) > 0.0
    grad_norms = [float(jnp.sum(jnp.abs(g))) for g in jax.tree.leaves(grads)]
    assert all(np.isfinite(gn) for gn in grad_norms)
    assert sum(grad_norms) > 0.0

    # Verify optimizer step executes cleanly on CPU
    tx = build_muon_optimizer(1e-3, grad_clip_norm=1.0)
    opt_state = tx.init(params)
    updates, opt_state = tx.update(grads, opt_state, params)
    new_params = optax_apply(params, updates)
    assert len(jax.tree.leaves(new_params)) == len(jax.tree.leaves(params))


def optax_apply(params, updates):
    import optax

    return optax.apply_updates(params, updates)


# ---------------------------------------------------------------------------
# (f) OOF Production Grid Cache Provenance & Anti-Leakage Validation
# ---------------------------------------------------------------------------
def test_oof_provenance_validation_and_heldout_rejection(tmp_path: Path):
    """OOF validator checks all 7 provenance fields and strictly rejects hash mismatches & heldout leakage."""
    manifest_file = tmp_path / "manifest.json"
    manifest_data = {
        "rows": [
            {"piece_id": "train_1", "canonical_work_id": "work_a", "split": "train"},
            {"piece_id": "dev_1", "canonical_work_id": "work_b", "split": "internal_dev"},
            {"piece_id": "held_1", "canonical_work_id": "work_h", "split": "heldout_eval"},
            {"piece_id": "excl_1", "canonical_work_id": "work_x", "split": "excluded_overlap"},
        ]
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    beats = 0.5 + np.arange(24, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(
        beats, [(0, TimeSignature(4, 4), 4), (12, TimeSignature(3, 4), 3)]
    )
    db_idx_oof = [i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in dbs)]
    pg = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=db_idx_oof,
        metre_segments=[],
        beat_confidences=[0.9] * len(b_list),
    )
    from scorer.m2.beat_metre_nnx import save_beat_metre_checkpoint

    valid_items = [
        {
            "piece_id": "train_1",
            "work_id": "work_a",
            "split": "train",
            "source_kind": "asap_v050_fr",
            "notes": notes,
            "pedals": pedals,
            "beats_sec": b_list,
            "downbeats_sec": dbs,
            "time_signatures": ts_list,
            "pred_grid": pg,
        }
    ]
    bm_cfg = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, d_model=32, num_heads=2, num_layers=1, ffn_mult=2)
    bm_m = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(0))
    bm_ckpt_path = tmp_path / "bm_pass1.pkl"
    save_beat_metre_checkpoint(bm_ckpt_path, bm_m, bm_cfg, extra={"fold_id": "fold_0", "train_work_ids": ["work_other"]})

    # Must reject unverified train-split build with no fold specification
    with pytest.raises(ValueError, match="explicit fold membership"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "unverified.pkl",
            fold_id="fold_0",
            items=valid_items,
            allowed_splits=("train",),
        )

    # Must reject checkpoint training membership overlap (in-sample leakage)
    leak_bm_path = tmp_path / "bm_leak.pkl"
    save_beat_metre_checkpoint(leak_bm_path, bm_m, bm_cfg, extra={"train_work_ids": ["work_a"]})
    with pytest.raises(ValueError, match="In-sample checkpoint leakage"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "leak.pkl",
            fold_id="fold_0",
            bm_ckpt=leak_bm_path,
            fold_piece_ids=["train_1"],
            items=valid_items,
            allowed_splits=("train",),
        )

    out_cache = tmp_path / "oof_cache.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_file,
        output_path=out_cache,
        fold_id="fold_0",
        bm_ckpt=bm_ckpt_path,
        fold_piece_ids=["train_1"],
        items=valid_items,
        m1_ckpt_hash="abc123",
        bm_ckpt_hash="def456",
        allowed_splits=("train", "internal_dev"),
    )
    prov = validate_oof_production_grid_cache(
        out_cache,
        manifest_path=manifest_file,
        expected_m1_ckpt_hash="abc123",
        expected_bm_ckpt_hash="def456",
        expected_fold_id="fold_0",
    )
    assert prov["alignment_version"] == ALIGNMENT_VERSION
    assert prov["oof_membership_verified"] is True
    assert prov["source_kinds"] == ["asap_v050_fr"]
    assert prov["split_manifest_sha256"] == hashlib.sha256(manifest_file.read_bytes()).hexdigest()

    # Verify reconciler path when pred_grid is omitted and m1_preds is supplied
    x_dummy = encode_piece_frames(notes, pedals, include_cluster_periodicity=False)
    n_tok = (x_dummy.shape[0] + 1) // 2
    m1_dummy = {
        "event_probs": np.full((x_dummy.shape[0], 3), [0.8, 0.1, 0.1], dtype=np.float32),
        "ibi_probs": np.full((x_dummy.shape[0], 49), 1.0 / 49.0, dtype=np.float32),
        "subframe": np.zeros((x_dummy.shape[0],), dtype=np.float32),
        "grouping_logits": np.zeros((n_tok, 10), dtype=np.float32),
        "written_ts_logits": np.zeros((n_tok, 18), dtype=np.float32),
        "ts_change_probs": np.full((n_tok,), 0.05, dtype=np.float32),
        "phase_sc": np.zeros((x_dummy.shape[0], 2), dtype=np.float32),
        "subbeat_probs": np.full((x_dummy.shape[0],), 0.1, dtype=np.float32),
    }
    rec_item = dict(valid_items[0])
    rec_item.pop("pred_grid")
    rec_item["m1_preds"] = m1_dummy
    rec_cache = tmp_path / "oof_rec.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_file,
        output_path=rec_cache,
        fold_id="fold_0",
        bm_ckpt=bm_ckpt_path,
        fold_piece_ids=["train_1"],
        items=[rec_item],
        allowed_splits=("train",),
    )
    assert validate_oof_production_grid_cache(rec_cache, manifest_path=manifest_file)["num_items"] == 1

    # Reject hash / fold / alignment / offset / manifest mismatches
    with pytest.raises(ValueError, match="m1_ckpt_hash"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_m1_ckpt_hash="wrong")
    with pytest.raises(ValueError, match="bm_ckpt_hash"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_bm_ckpt_hash="wrong")
    with pytest.raises(ValueError, match="reconciler_config_hash"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_reconciler_config_hash="wrong")
    with pytest.raises(ValueError, match="fold_id"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_fold_id="fold_99")
    with pytest.raises(ValueError, match="alignment_version"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_alignment_version="stale_v1")
    with pytest.raises(ValueError, match="offset_semantics"):
        validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_offset_semantics="wrong_sem")

    # Tampered manifest SHA mismatch
    tampered_manifest = tmp_path / "manifest_tampered.json"
    tampered_manifest.write_text(json.dumps({"rows": manifest_data["rows"] + [{"piece_id": "extra", "canonical_work_id": "w_e", "split": "train"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="split_manifest_sha256"):
        validate_oof_production_grid_cache(out_cache, manifest_path=tampered_manifest)

    # Reject heldout_eval leakage at build time & validation time
    heldout_item = dict(valid_items[0], piece_id="held_1", work_id="work_h", split="heldout_eval")
    with pytest.raises(ValueError, match="forbidden"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "bad_held.pkl",
            fold_piece_ids=["held_1"],
            items=[heldout_item],
        )

    import pickle

    tampered_payload = pickle.loads(out_cache.read_bytes())
    tampered_payload["items"][0]["piece_id"] = "held_1"
    tampered_payload["items"][0]["split"] = "heldout_eval"
    with pytest.raises(ValueError, match="anti-leakage"):
        validate_oof_production_grid_cache(tampered_payload, manifest_path=manifest_file)

    # Reject work_id spoofing against manifest AND rejected heldout work overlap under a train piece_id
    spoof_item = dict(valid_items[0], piece_id="train_1", work_id="work_h", split="train")
    with pytest.raises(ValueError, match="mismatches manifest canonical_work_id"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "bad_spoof.pkl",
            fold_piece_ids=["train_1"],
            items=[spoof_item],
        )

    leak_work_manifest = tmp_path / "manifest_leak_work.json"
    leak_work_manifest.write_text(
        json.dumps(
            {
                "rows": manifest_data["rows"]
                + [{"piece_id": "train_leak_work", "canonical_work_id": "work_h", "split": "train"}]
            }
        ),
        encoding="utf-8",
    )
    leak_work_item = dict(valid_items[0], piece_id="train_leak_work", work_id="work_h", split="train")
    with pytest.raises(ValueError, match="heldout"):
        build_oof_production_grid_cache(
            manifest_path=leak_work_manifest,
            output_path=tmp_path / "bad_work_leak.pkl",
            fold_piece_ids=["train_leak_work"],
            items=[leak_work_item],
        )


def test_oof_checkpoint_backed_inference_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise real M1 + Rust reconciler + BM checkpoint-backed OOF cache generation path (`items=None`)."""
    from types import SimpleNamespace
    import scorer.asap_loader as asap_mod
    from scorer.m2.beat_metre_nnx import save_beat_metre_checkpoint
    from scorer.m2.train_model1 import save_nnx_checkpoint

    manifest_file = tmp_path / "manifest.json"
    manifest_data = {
        "rows": [
            {"piece_id": "train_1", "canonical_work_id": "work_a", "split": "train"},
            {"piece_id": "dev_1", "canonical_work_id": "work_b", "split": "internal_dev"},
            {"piece_id": "held_1", "canonical_work_id": "work_h", "split": "heldout_eval"},
        ]
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    beats = 0.5 + np.arange(24, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(
        beats, [(0, TimeSignature(4, 4), 4), (12, TimeSignature(3, 4), 3)]
    )
    fake_piece = SimpleNamespace(
        piece_id="train_1",
        duration_sec=float(b_list[-1]) + 1.0,
        notes=notes,
        pedals=pedals,
        beats_sec=b_list,
        downbeats_sec=dbs,
        beat_types=["b"] * len(b_list),
        time_signatures=ts_list,
    )
    monkeypatch.setattr(asap_mod, "load_annotations_json", lambda _d: {})
    monkeypatch.setattr(asap_mod, "list_asap_entries", lambda _a, _m, annotations=None: [SimpleNamespace(piece_id="train_1")])
    monkeypatch.setattr(asap_mod, "load_asap_piece", lambda _e, _a, _m, annotations=None, load_score_alignment=False: fake_piece)

    m1_cfg = Model1Config(input_dim=M1_INPUT_DIM, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0, global_tokens=0)
    m1_m = SymbolicBeatTrackerNNX(m1_cfg, rngs=nnx.Rngs(0))
    m1_ckpt = tmp_path / "m1.pkl"
    save_nnx_checkpoint(m1_ckpt, m1_m, m1_cfg, extra={"train_work_ids": ["work_other"]})

    bm_cfg = BeatMetreConfig(feature_dim=BM_FEATURE_DIM_V4, d_model=32, num_heads=2, num_layers=1, ffn_mult=2, dropout_rate=0.0)
    bm_m = BeatMetreTransformerNNX(bm_cfg, rngs=nnx.Rngs(0))
    bm_ckpt = tmp_path / "bm.pkl"
    save_beat_metre_checkpoint(bm_ckpt, bm_m, bm_cfg, extra={"train_work_ids": ["work_other"]})

    out_cache = tmp_path / "ckpt_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_file,
        output_path=out_cache,
        fold_id="fold_0",
        asap_dir=tmp_path,
        maestro_dir=tmp_path,
        model1_ckpt=m1_ckpt,
        bm_ckpt=bm_ckpt,
        fold_piece_ids=["train_1"],
        allowed_splits=("train",),
        items=None,
    )
    prov = validate_oof_production_grid_cache(out_cache, manifest_path=manifest_file, expected_fold_id="fold_0")
    assert prov["num_items"] == 1
    assert prov["source_kinds"] == ["asap_clean"]

    # Reject work_id spoofing against manifest canonical_work_id
    with pytest.raises(ValueError, match="mismatches manifest canonical_work_id"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "bad_wid.pkl",
            fold_id="fold_0",
            fold_piece_ids=["train_1"],
            items=[
                {
                    "piece_id": "train_1",
                    "work_id": "work_b",  # manifest has work_a!
                    "split": "train",
                    "source_kind": "asap_clean",
                    "notes": notes,
                    "pedals": pedals,
                    "beats_sec": b_list,
                    "downbeats_sec": dbs,
                    "time_signatures": ts_list,
                    "pred_grid": BeatGridV2(
                        beats_sec=b_list,
                        downbeat_indices=[i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in dbs)],
                        metre_segments=[],
                        beat_confidences=[0.9] * len(b_list),
                    ),
                }
            ],
            allowed_splits=("train",),
        )

    # Reject explicit fold selection conflicting with checkpoint oof_piece_ids
    bm_oof_conflict = tmp_path / "bm_oof_only_dev.pkl"
    save_beat_metre_checkpoint(bm_oof_conflict, bm_m, bm_cfg, extra={"oof_piece_ids": ["dev_1"]})
    with pytest.raises(ValueError, match="outside checkpoint oof_piece_ids"):
        build_oof_production_grid_cache(
            manifest_path=manifest_file,
            output_path=tmp_path / "conflict_oof.pkl",
            fold_id="fold_0",
            bm_ckpt=bm_oof_conflict,
            fold_piece_ids=["train_1"],
            items=[
                {
                    "piece_id": "train_1",
                    "work_id": "work_a",
                    "split": "train",
                    "notes": notes,
                    "pedals": pedals,
                    "beats_sec": b_list,
                    "downbeats_sec": dbs,
                    "time_signatures": ts_list,
                    "pred_grid": BeatGridV2(
                        beats_sec=b_list,
                        downbeat_indices=[0],
                        metre_segments=[],
                        beat_confidences=[0.9] * len(b_list),
                    ),
                }
            ],
            allowed_splits=("train",),
        )

    # Verify _apply_oof_cache_to_items scrubs non-OOF train preds, isolates source_kind, and populates dev items
    from scorer.m2.beat_metre_nnx import _apply_oof_cache_to_items

    dev_pg = BeatGridV2(
        beats_sec=b_list,
        downbeat_indices=[i for i in range(len(b_list)) if any(abs(b_list[i] - d) < 1e-4 for d in dbs)],
        metre_segments=[],
        beat_confidences=[0.95] * len(b_list),
    )
    mixed_cache = tmp_path / "mixed_oof.pkl"
    build_oof_production_grid_cache(
        manifest_path=manifest_file,
        output_path=mixed_cache,
        fold_id="fold_0",
        bm_ckpt=bm_ckpt,
        fold_piece_ids=["train_1", "dev_1"],
        items=[
            {
                "piece_id": "train_1",
                "work_id": "work_a",
                "split": "train",
                "source_kind": "asap_v050_fr",
                "notes": notes,
                "pedals": pedals,
                "beats_sec": b_list,
                "downbeats_sec": dbs,
                "time_signatures": ts_list,
                "pred_grid": dev_pg,
            },
            {
                "piece_id": "dev_1",
                "work_id": "work_b",
                "split": "internal_dev",
                "source_kind": "asap_v050_fr",
                "notes": notes,
                "pedals": pedals,
                "beats_sec": b_list,
                "downbeats_sec": dbs,
                "time_signatures": ts_list,
                "pred_grid": dev_pg,
            },
        ],
        allowed_splits=("train", "internal_dev"),
    )
    train_it_clean = {"piece_id": "train_1", "source_kind": "asap_clean", "pred_grid": "STALE", "m1_preds": "STALE"}
    train_it_v5 = {"piece_id": "train_1", "source_kind": "asap_v050_fr", "pred_grid": "STALE", "m1_preds": "STALE"}
    dev_it_v5 = {"piece_id": "dev_1", "source_kind": "asap_v050_fr"}
    res_app = _apply_oof_cache_to_items(mixed_cache, manifest_file, [train_it_clean, train_it_v5], [dev_it_v5])
    assert res_app["matched_train"] == 1
    assert res_app["matched_dev"] == 1
    # Clean train view was scrubbed instead of inheriting v050 or stale in-sample predictions!
    assert "pred_grid" not in train_it_clean and "m1_preds" not in train_it_clean
    assert isinstance(train_it_v5["pred_grid"], BeatGridV2)
    assert train_it_v5["m1_preds"] is None
    assert isinstance(dev_it_v5["pred_grid"], BeatGridV2)


def test_cached_sampler_ignores_piece_rubato_and_guards_sparse_opening(monkeypatch: pytest.MonkeyPatch):
    """Cached real-performance sampling skips synthetic piece rubato replacement and mid-piece thinning."""
    import scorer.m2.train_model1 as tm1

    beats = 0.5 + np.arange(80, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(
        beats, [(0, TimeSignature(4, 4), 4)]
    )
    item = CachedPieceData(
        piece_id="cached_real_1",
        canonical_work_id="chopin::etude_test",
        split="train",
        source_kind="asap_v050_fr",
        steadiness="high_rubato",
        has_ts_change=False,
        is_rare_metre=False,
        offset_semantics=0.0,
        duration_sec=float(b_list[-1]) + 1.0,
        notes=notes,
        pedals=pedals,
        x=None,
        targets=None,
        beats_sec=b_list,
        downbeats_sec=dbs,
        beat_types=["b"] * len(b_list),
        time_signatures=ts_list,
    )

    warp_calls = []
    thin_calls = []

    def _forbid_warp(*_args, **_kwargs):
        warp_calls.append(1)
        raise AssertionError("Synthetic piece rubato warp must not run on cached real pieces")

    def _record_thin(in_notes, *_args, **kwargs):
        thin_calls.append(kwargs.get("max_sparse_beats"))
        return list(in_notes)

    monkeypatch.setattr(tm1, "_build_piece_rubato_warp_map", _forbid_warp)
    monkeypatch.setattr(tm1, "apply_sparse_opening_thinning", _record_thin)

    # Long piece with random window crop -> t_lo > 0 -> sparse thinning must NOT fire even with prob=1.0
    for s in range(5):
        xw, mw, _tw, _xg, _gm = _sample_window_from_cached(
            item,
            np.random.default_rng(100 + s),
            global_tokens=0,
            rubato_aug_prob=1.0,
            sparse_opening_prob=1.0,
        )
        assert xw.shape == (M1_WINDOW_FRAMES, M1_INPUT_DIM)
        assert float(np.sum(mw)) > 100.0
    assert warp_calls == []
    assert thin_calls == []

    # Short piece whose window starts at t_lo == 0.0 -> sparse thinning fires with max_sparse_beats=1
    short_beats = 0.5 + np.arange(20, dtype=np.float64) * 0.5
    s_notes, s_pedals, s_blist, s_dbs, s_tslist = _make_perf_from_beats(
        short_beats, [(0, TimeSignature(4, 4), 4)]
    )
    short_item = CachedPieceData(
        piece_id="cached_short_1",
        canonical_work_id="chopin::prelude_short",
        split="train",
        source_kind="asap_v050_fr",
        steadiness="normal",
        has_ts_change=False,
        is_rare_metre=False,
        offset_semantics=0.0,
        duration_sec=float(s_blist[-1]) + 0.5,
        notes=s_notes,
        pedals=s_pedals,
        x=None,
        targets=None,
        beats_sec=s_blist,
        downbeats_sec=s_dbs,
        beat_types=["b"] * len(s_blist),
        time_signatures=s_tslist,
    )
    _sample_window_from_cached(
        short_item,
        np.random.default_rng(42),
        global_tokens=0,
        rubato_aug_prob=1.0,
        sparse_opening_prob=1.0,
    )
    assert thin_calls == [1]


def test_fit_reconciler_calibration_conservative_inherited_guardrail(monkeypatch: pytest.MonkeyPatch):
    """Joint inherited-calibration search retains inherited config on marginal gains and switches when guardrails pass."""
    from types import SimpleNamespace
    import mir_eval
    import scorer.m2.reconciler as rec_mod
    import scorer.m2.diagnostics as diag_mod
    import scorer.m2.train_model1 as tm1

    def _mk_item(pid: str, wid: str) -> CachedPieceData:
        beats = 0.5 + np.arange(16, dtype=np.float64) * 0.5
        notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(beats, [(0, TimeSignature(4, 4), 4)])
        x_stub = np.zeros((100, M1_INPUT_DIM), dtype=np.float16)
        return CachedPieceData(
            piece_id=pid,
            canonical_work_id=wid,
            split="internal_dev",
            source_kind="asap_v050_fr",
            steadiness="normal",
            has_ts_change=False,
            is_rare_metre=False,
            offset_semantics=0.0,
            duration_sec=8.5,
            notes=notes,
            pedals=pedals,
            x=x_stub,
            targets=None,
            beats_sec=b_list,
            downbeats_sec=dbs,
            beat_types=["b"] * len(b_list),
            time_signatures=ts_list,
        )

    dev_audio = [_mk_item("p_a", "work_a")]
    dev_clean = [_mk_item("p_c", "work_c")]
    dummy_model = SimpleNamespace(config=SimpleNamespace(input_dim=M1_INPUT_DIM))

    monkeypatch.setattr(
        tm1,
        "predict_piece_model1",
        lambda _m, _x, batch_size=2: {"event_logits": np.zeros((100, 3), dtype=np.float32)},
    )

    def _fake_reconcile(em_u, config=None, use_rust=True):
        # Encode b_bt, anch, and domain marker via beats_sec / downbeats_sec
        b_bt = round(float(em_u["event_logits"][0, 1]), 2)
        is_clean = float(em_u["event_logits"][0, 0]) > 5.0
        anch = 1.0 if bool(getattr(config, "anchor_tempo", False)) else 0.0
        return SimpleNamespace(beats_sec=[b_bt, 1.0 if is_clean else 0.0], downbeats_sec=[b_bt, anch])

    # Mark clean item logits so fake_reconcile can distinguish primary audio vs clean domain
    dev_clean[0].x = None
    monkeypatch.setattr(
        tm1,
        "encode_piece_frames",
        lambda notes, *_a, **_kw: np.zeros((99, M1_INPUT_DIM), dtype=np.float32),
    )

    def _fake_predict(_m, x_in, batch_size=2):
        logits = np.zeros((100, 3), dtype=np.float32)
        if x_in.shape[0] == 99:
            logits[:, 0] = 10.0  # clean sentinel
        return {"event_logits": logits}

    monkeypatch.setattr(tm1, "predict_piece_model1", _fake_predict)
    monkeypatch.setattr(rec_mod, "reconcile_beats_semi_markov", _fake_reconcile)
    monkeypatch.setattr(mir_eval.beat, "continuity", lambda _r, _e: (0.0, 0.80, 0.0, 0.0))
    monkeypatch.setattr(
        diag_mod,
        "compute_metre_diagnostics",
        lambda _rb, _ts, _g: SimpleNamespace(pulse_grouping_acc=0.80, written_ts_acc=0.80),
    )

    inherited = {
        "event_temp": 1.0,
        "event_bias": [0.0, 0.4, 0.2],
        "reconciler_config": {
            "huber_weight": 0.5,
            "grouping_weight": 0.8,
            "phase_weight": 0.8,
            "missed_beat_weight": 0.5,
            "anchor_tempo": True,
        },
    }

    # Case 1: candidate b_bt=0.2 gives +0.05 pp blended gain -> below +0.10 pp threshold -> keep inherited
    def _f1_marginal(ref, est):
        if len(ref) == 16:  # beat check
            return 0.8014 if abs(est[0] - 0.2) < 1e-3 else 0.80  # 0.35 * 0.0014 = +0.00049 (< +0.0010)
        return 0.60 if est[1] > 0.5 else 0.50

    monkeypatch.setattr(mir_eval.beat, "f_measure", _f1_marginal)
    t1, b1, rc1 = tm1.fit_reconciler_calibration(
        dummy_model, dev_audio, clean_dev_items=dev_clean, inherited_calibration=inherited
    )
    assert t1 == 1.0
    assert b1 == [0.0, 0.4, 0.2]
    assert rc1["anchor_tempo"] is True
    assert rc1["missed_beat_weight"] == 0.5

    # Case 2: candidate b_bt=0.6 gains hugely on clean (+10 pp) EXCEPT drops audio DB_F1 by -0.5 pp -> rejected;
    # candidate b_bt=0.2 gains +2.0 pp BeatF1 with 0 DB drop -> accepted!
    def _f1_guarded(ref, est):
        b_bt = est[0]
        if len(ref) == 16:  # beat check (est[1] == 1.0 iff clean domain)
            if est[1] > 0.5 and abs(b_bt - 0.6) < 1e-3:
                return 0.90
            return 0.82 if abs(b_bt - 0.2) < 1e-3 else 0.80
        # downbeat check
        if abs(b_bt - 0.6) < 1e-3:
            return 0.595 if est[1] > 0.5 else 0.50  # -0.005 > 0.0025 audio DB guardrail!
        return 0.60 if est[1] > 0.5 else 0.50

    monkeypatch.setattr(mir_eval.beat, "f_measure", _f1_guarded)
    t2, b2, rc2 = tm1.fit_reconciler_calibration(
        dummy_model, dev_audio, clean_dev_items=dev_clean, inherited_calibration=inherited
    )
    assert t2 == 1.0
    assert b2 == [0.0, 0.2, 0.1]
    assert rc2["anchor_tempo"] is True


def test_beat_metre_oracle_branch_skips_synthetic_rubato_warp(monkeypatch: pytest.MonkeyPatch):
    """BeatMetre `_sample_bm_batch` disables synthetic rubato replacement on real oracle items while preserving PDMX."""
    import scorer.m2.synth as synth_mod
    import scorer.m2.train_model1 as tm1

    rng = np.random.default_rng(123)
    beats = 0.5 + np.arange(40, dtype=np.float64) * 0.5
    notes, pedals, b_list, dbs, ts_list = _make_perf_from_beats(
        beats, [(0, TimeSignature(4, 4), 4)]
    )

    warp_calls = []

    def _forbid_warp(*_args, **_kwargs):
        warp_calls.append(1)
        raise AssertionError("Real oracle branch must not replace trajectory with warp_performance_with_rubato_curve")

    monkeypatch.setattr(tm1, "warp_performance_with_rubato_curve", _forbid_warp)

    batch = _sample_bm_batch(
        [[{"notes": notes, "pedals": pedals, "beats_sec": b_list, "downbeats_sec": dbs, "time_signatures": ts_list}]],
        [],
        [],
        None,
        batch_size=4,
        rng=rng,
        mix_weights=(0.0, 1.0, 0.0),
        feature_dim=BM_FEATURE_DIM_V4,
        rubato_aug_prob=1.0,
    )
    assert batch["x_beats"].shape == (4, 1024, BM_FEATURE_DIM_V4)
    assert warp_calls == []

    # PDMX branch still uses RubatoTrajectoryConfig(mode="mixed") when rubato_aug_prob=1.0
    pdmx_bars, pdmx_notes = _make_score_bars_and_notes([(12, 4, 4)])
    synth_cfgs = []
    real_synth = synth_mod.synthesize_expressive_performance

    def _spy_synth(*args, **kwargs):
        synth_cfgs.append(kwargs.get("rubato_aug_config"))
        return real_synth(*args, **kwargs)

    monkeypatch.setattr(synth_mod, "synthesize_expressive_performance", _spy_synth)
    _sample_bm_batch(
        [],
        [],
        [(pdmx_bars, pdmx_notes, True)],
        None,
        batch_size=2,
        rng=np.random.default_rng(456),
        mix_weights=(0.0, 0.0, 1.0),
        feature_dim=BM_FEATURE_DIM_V4,
        rubato_aug_prob=1.0,
    )
    assert len(synth_cfgs) == 2 and all(cfg is not None and cfg.mode == "mixed" for cfg in synth_cfgs)


def test_source_mix_and_pdmx_cropped_opening_guards(monkeypatch: pytest.MonkeyPatch):
    """Source mix rejects empty/zero-weight configs and PDMX skips sparse thinning on mid-score crops."""
    import scorer.m2.train_model1 as tm1

    empty_pools = {k: [] for k in ("train_clean", "train_v050", "train_v040", "train_degraded", "train_external")}
    with pytest.raises(ValueError, match="No eligible training source pool"):
        tm1._resolve_source_mix_probs(empty_pools, [], (0.5, 0.3, 0.2, 0.0, 0.0))

    long_bars, long_notes = _make_score_bars_and_notes([(80, 4, 4), (40, 3, 4)])
    thin_calls = []
    monkeypatch.setattr(tm1, "apply_sparse_opening_thinning", lambda ns, *_a, **_kw: (thin_calls.append(1), list(ns))[1])
    _sample_window_from_pdmx(
        [(long_bars, long_notes, True)],
        np.random.default_rng(77),
        global_tokens=0,
        boundary_crop_prob=1.0,
        sparse_opening_prob=1.0,
    )
    assert thin_calls == []


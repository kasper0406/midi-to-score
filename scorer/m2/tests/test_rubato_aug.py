"""Unit and invariant tests for Wave 1C counterfactual rubato synthesis, corruption & provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
from flax import nnx

from scorer.m2.features import build_model1_targets, encode_piece_frames
from scorer.m2.renderer.expressive_renderer_nnx import (
    ExpressiveRendererConfig,
    ExpressiveRendererNNX,
    save_renderer_checkpoint,
)
from scorer.m2.rubato_aug import (
    PROVENANCE_CLEAN,
    PROVENANCE_LEAKED,
    PROVENANCE_UNVERIFIED,
    CounterfactualPair,
    RendererProvenanceError,
    RubatoTrajectoryConfig,
    ScorePedal,
    TranscriptionCorruptionConfig,
    audit_renderer_checkpoint_provenance,
    corrupt_performance,
    sample_accelerando_rubato_ibis,
    select_sparse_attack_beat_span,
    synthesize_counterfactual_pair,
    synthesize_renderer_counterfactual_pair,
)
from scorer.m2.synth import (
    ScoreBar,
    ScoreNote,
    SynthPerformance,
    synthesize_expressive_performance,
)
from scorer.types import PedalInterval


def _make_dense_piano_score(num_bars: int = 16, mixed_metre: bool = False) -> Tuple[List[ScoreBar], List[ScoreNote]]:
    bars: List[ScoreBar] = []
    notes: List[ScoreNote] = []
    q_cur = 0.0
    for b in range(num_bars):
        if mixed_metre and (b % 6) in (4, 5):
            bars.append(ScoreBar(q_cur, 3.0, 6, 8))
            step = 0.5
            n_slots = 6
        else:
            bars.append(ScoreBar(q_cur, 4.0, 4, 4))
            step = 0.5
            n_slots = 8

        for s in range(n_slots):
            q = q_cur + s * step
            # Bass anchor (LH, voice 2)
            if s % 2 == 0:
                notes.append(ScoreNote(q, step * 1.8, 43 + ((b + s) % 7), 2, 2))
            # Inner accompaniment voice (RH/LH inner pitch)
            notes.append(ScoreNote(q, step * 0.9, 58 + ((b + s) % 5), 2, 1))
            # Top melody (RH, voice 1)
            notes.append(ScoreNote(q, step * 0.95, 72 + ((b + s) % 10), 1, 1))
        q_cur += bars[-1].len_q
    return bars, notes


def _assert_perf_invariants(perf: SynthPerformance, score_notes: List[ScoreNote]) -> None:
    beats = np.asarray(perf.beats_sec, dtype=np.float64)
    assert len(beats) >= 2
    assert np.all(np.isfinite(beats))
    assert np.all(np.diff(beats) >= 0.09), f"Beat collision or tiny step: min_diff={np.min(np.diff(beats))}"

    # Downbeats must be strictly increasing and aligned to beats_sec elements
    dbs = np.asarray(perf.downbeats_sec, dtype=np.float64)
    if len(dbs) >= 2:
        assert np.all(np.diff(dbs) > 0.0)
    db_from_types = [perf.beats_sec[i] for i, bt in enumerate(perf.beat_types) if bt == "db"]
    assert perf.downbeats_sec == pytest.approx(db_from_types)

    # Time signatures monotonic and aligned to beats_sec
    ts_times = [t for t, _ts, _bpb in perf.time_signatures]
    assert all(ts_times[i] < ts_times[i + 1] for i in range(len(ts_times) - 1))
    for t_ts in ts_times:
        assert any(abs(t_ts - bt) < 1e-9 for bt in perf.beats_sec)

    # Notes monotonic and aligned 1-to-1 with score_notes (None reserved strictly for FPs / splits)
    assert len(perf.perf_to_score_idx) == len(perf.notes)
    seen_sidx = set()
    for i, (nt, sidx) in enumerate(zip(perf.notes, perf.perf_to_score_idx)):
        assert nt.offset_sec > nt.onset_sec
        assert 21 <= nt.pitch <= 108
        assert 1 <= nt.velocity <= 127
        if i > 0:
            assert nt.onset_sec >= perf.notes[i - 1].onset_sec - 1e-12
        if sidx is not None:
            assert 0 <= sidx < len(score_notes)
            assert sidx not in seen_sidx, f"Duplicate perf_to_score_idx={sidx}"
            seen_sidx.add(sidx)
            assert nt.pitch == score_notes[sidx].pitch

    # Pedals strictly sorted and non-overlapping
    for k, p in enumerate(perf.pedals):
        assert 0.0 <= p.onset_sec < p.offset_sec
        if k > 0:
            assert p.onset_sec >= perf.pedals[k - 1].offset_sec - 1e-9


def test_determinism_under_fixed_seeds() -> None:
    bars, notes = _make_dense_piano_score(num_bars=12, mixed_metre=True)
    cfg = RubatoTrajectoryConfig(mode="mixed")
    corr = TranscriptionCorruptionConfig()

    p1 = synthesize_counterfactual_pair(
        bars, notes, np.random.default_rng(1234), rubato_aug_config=cfg, corruption_config=corr, corrupt_expressive=True
    )
    p2 = synthesize_counterfactual_pair(
        bars, notes, np.random.default_rng(1234), rubato_aug_config=cfg, corruption_config=corr, corrupt_expressive=True
    )
    p3 = synthesize_counterfactual_pair(
        bars, notes, np.random.default_rng(5678), rubato_aug_config=cfg, corruption_config=corr, corrupt_expressive=True
    )

    assert p1.regime == p2.regime
    assert p1.steady == p2.steady
    assert p1.expressive == p2.expressive
    assert p1.expressive.beats_sec != p3.expressive.beats_sec

    s1 = synthesize_expressive_performance(
        bars, notes, np.random.default_rng(77), rubato_aug_config=RubatoTrajectoryConfig(mode="composite"), corruption_config=corr
    )
    s2 = synthesize_expressive_performance(
        bars, notes, np.random.default_rng(77), rubato_aug_config=RubatoTrajectoryConfig(mode="composite"), corruption_config=corr
    )
    assert s1 == s2


@pytest.mark.parametrize("mode", ["accelerando", "rubato_arch"])
def test_sustained_accelerando_and_rubato_excursions(mode: str) -> None:
    bars, notes = _make_dense_piano_score(num_bars=12, mixed_metre=True)
    cfg = RubatoTrajectoryConfig(mode=mode, excursion_range=(1.6, 2.75))

    for seed in range(5):
        pair = synthesize_counterfactual_pair(bars, notes, np.random.default_rng(10 + seed), rubato_aug_config=cfg)
        _assert_perf_invariants(pair.steady, notes)
        _assert_perf_invariants(pair.expressive, notes)

        # Exact counterfactual alignment: same score notes (set/multiset), distinct timing curves
        assert sorted(pair.steady.perf_to_score_idx) == sorted(pair.expressive.perf_to_score_idx)
        assert len(pair.steady.beats_sec) == len(pair.expressive.beats_sec)
        assert float(np.std(pair.steady_ibis_sec[:16])) < 1e-9 or pair.steady.time_signatures[0][1].label == "4/4"

        # Without microtiming, even note sequence ordering matches verbatim
        pair_nomicro = synthesize_counterfactual_pair(
            bars,
            notes,
            np.random.default_rng(10 + seed),
            rubato_aug_config=RubatoTrajectoryConfig(mode=mode, excursion_range=(1.6, 2.75), expressive_microtiming=False),
        )
        assert pair_nomicro.steady.perf_to_score_idx == pair_nomicro.expressive.perf_to_score_idx

        # Excursion ratio in [1.5, 3.0] without abrupt beat collisions
        assert 1.5 <= pair.ibi_excursion_ratio <= 3.0, f"Unexpected excursion {pair.ibi_excursion_ratio}"
        assert pair.steady.beats_sec != pair.expressive.beats_sec
        max_dt = max(abs(a - b) for a, b in zip(pair.steady.beats_sec, pair.expressive.beats_sec))
        assert max_dt > 0.10


def test_fermata_hold_and_smooth_tempo_recovery() -> None:
    bars, notes = _make_dense_piano_score(num_bars=12, mixed_metre=False)
    cfg = RubatoTrajectoryConfig(
        mode="fermata_recovery",
        base_ibi_override_sec=0.55,
        fermata_hold_range=(1.85, 2.65),
        fermata_recovery_beats=(3, 4),
    )
    pair = synthesize_counterfactual_pair(bars, notes, np.random.default_rng(42), rubato_aug_config=cfg)
    _assert_perf_invariants(pair.steady, notes)
    _assert_perf_invariants(pair.expressive, notes)

    assert len(pair.fermata_beat_indices) >= 1
    ibis = pair.expressive_ibis_sec
    med_ibi = float(np.median(ibis))
    f_idx = pair.fermata_beat_indices[0]
    assert ibis[f_idx] >= 1.5 * med_ibi

    # Recovery beats strictly descend back toward baseline tempo
    if f_idx + 2 < len(ibis):
        assert ibis[f_idx] > ibis[f_idx + 1] > ibis[f_idx + 2]


def test_sparse_attack_and_silent_beat_passages() -> None:
    bars, notes = _make_dense_piano_score(num_bars=10, mixed_metre=False)
    cfg = RubatoTrajectoryConfig(
        mode="sparse_beats",
        sparse_span_beats=(3, 5),
        sparse_max_attacks_per_beat=0,
        sparse_hold_sustain=True,
    )
    pair = synthesize_counterfactual_pair(bars, notes, np.random.default_rng(99), rubato_aug_config=cfg)
    _assert_perf_invariants(pair.steady, notes)
    _assert_perf_invariants(pair.expressive, notes)

    assert len(pair.sparse_beat_indices) >= 3
    assert len(pair.expressive.notes) < len(pair.steady.notes)
    assert len(pair.expressive.notes) >= 4
    assert len(pair.expressive.beats_sec) == len(pair.steady.beats_sec)

    # Verify the silent-beat window in expressive actually has zero note onsets near those beats
    b_s = np.asarray(pair.expressive.beats_sec, dtype=np.float64)
    for b_idx in pair.sparse_beat_indices:
        t0 = b_s[b_idx]
        t1 = b_s[b_idx + 1] if (b_idx + 1) < len(b_s) else (t0 + 0.5)
        hits = [nt for nt in pair.expressive.notes if (t0 + 0.03) <= nt.onset_sec < (t1 - 0.03)]
        assert len(hits) == 0, f"Expected silent beat {b_idx}, found {len(hits)} onsets"

    # Also check sparse_max_attacks_per_beat=1 mode keeps beat grid intact and thins chords
    cfg_sparse1 = RubatoTrajectoryConfig(mode="sparse_beats", sparse_span_beats=(3, 4), sparse_max_attacks_per_beat=1)
    pair1 = synthesize_counterfactual_pair(bars, notes, np.random.default_rng(101), rubato_aug_config=cfg_sparse1)
    _assert_perf_invariants(pair1.expressive, notes)
    assert len(pair1.expressive.notes) < len(pair1.steady.notes)


def test_shared_window_and_pedal_warping_invariants() -> None:
    bars, notes = _make_dense_piano_score(num_bars=32, mixed_metre=True)
    score_peds = [ScorePedal(b * 4.0, b * 4.0 + 3.6, 1.0) for b in range(30)]
    cfg = RubatoTrajectoryConfig(mode="rubato_arch", base_ibi_override_sec=0.50)

    pair = synthesize_counterfactual_pair(
        bars,
        notes,
        np.random.default_rng(21),
        pedals=score_peds,
        rubato_aug_config=cfg,
        target_window_sec=12.0,
    )
    _assert_perf_invariants(pair.steady, notes)
    _assert_perf_invariants(pair.expressive, notes)
    assert sorted(pair.steady.perf_to_score_idx) == sorted(pair.expressive.perf_to_score_idx)
    assert len(pair.steady.pedals) > 0 and len(pair.expressive.pedals) > 0
    assert len(pair.steady.pedals) == len(pair.expressive.pedals)

    # Explicit empty pedals=[] stays empty on both counterfactual arms
    pair_dry = synthesize_counterfactual_pair(
        bars, notes, np.random.default_rng(21), pedals=[], rubato_aug_config=cfg, target_window_sec=12.0
    )
    assert pair_dry.steady.pedals == [] and pair_dry.expressive.pedals == []

    # PedalInterval + pedals_ref_beats_sec roundtrip
    ref_beats = pair.steady.beats_sec
    pair_ref = synthesize_counterfactual_pair(
        bars[: len(ref_beats) // 4 + 2],
        notes,
        np.random.default_rng(22),
        pedals=pair.steady.pedals,
        pedals_ref_beats_sec=ref_beats,
        rubato_aug_config=RubatoTrajectoryConfig(mode="accelerando"),
        max_beats=len(ref_beats),
    )
    _assert_perf_invariants(pair_ref.steady, notes)
    _assert_perf_invariants(pair_ref.expressive, notes)

    # Verify M1 encoding & target extraction works cleanly on counterfactuals
    dur_s = max(pair.expressive.beats_sec[-1], max(n.offset_sec for n in pair.expressive.notes))
    x_m1 = encode_piece_frames(
        pair.expressive.notes,
        pair.expressive.pedals,
        offset_semantics=pair.expressive.offset_semantics,
        has_pedal_channel=True,
        total_duration_sec=dur_s,
    )
    t_m1 = build_model1_targets(
        x_m1.shape[0],
        pair.expressive.beats_sec,
        pair.expressive.downbeats_sec,
        pair.expressive.beat_types,
        pair.expressive.time_signatures,
    )
    assert np.all(np.isfinite(x_m1))
    assert t_m1["event"].shape[0] == x_m1.shape[0]


def test_symbolic_corruption_correlated_drops_ghosts_microsplits_and_alignment() -> None:
    # Build score with loud outer melody/bass (vel~88) and soft inner chords (vel~32) + repeated/arpeggiated notes
    bars = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(16)]
    score_notes: List[ScoreNote] = []
    for bar in range(16):
        for beat in range(4):
            q = bar * 4.0 + beat
            score_notes.append(ScoreNote(q, 0.9, 40, 2, 2))           # bass
            score_notes.append(ScoreNote(q + 0.01, 0.45, 58, 2, 1))   # soft inner
            score_notes.append(ScoreNote(q + 0.02, 0.45, 62, 1, 2))   # soft inner
            score_notes.append(ScoreNote(q, 0.9, 76 + (beat % 4), 1, 1))  # loud melody
            # Repeated short/arpeggiated note
            score_notes.append(ScoreNote(q + 0.5, 0.14, 72, 1, 1))

    pair = synthesize_counterfactual_pair(
        bars,
        score_notes,
        np.random.default_rng(7),
        rubato_aug_config=RubatoTrajectoryConfig(mode="rubato_arch", base_ibi_override_sec=0.55),
    )
    clean = pair.expressive
    # Construct deterministic low-velocity inner notes vs loud outer notes
    tweaked_notes = []
    for nt, sidx in zip(clean.notes, clean.perf_to_score_idx):
        assert sidx is not None
        sn = score_notes[sidx]
        v = 30 if sn.pitch in (58, 62) else 92
        tweaked_notes.append(type(nt)(nt.onset_sec, nt.offset_sec, nt.pitch, v, nt.note_id))
    clean_tweaked = SynthPerformance(
        notes=tweaked_notes,
        pedals=[PedalInterval(0.5 + 2.0 * k, 1.95 + 2.0 * k, 1.0) for k in range(12)],
        beats_sec=clean.beats_sec,
        downbeats_sec=clean.downbeats_sec,
        beat_types=clean.beat_types,
        time_signatures=clean.time_signatures,
        offset_semantics=clean.offset_semantics,
        perf_to_score_idx=clean.perf_to_score_idx,
    )

    corr_cfg = TranscriptionCorruptionConfig(
        miss_rate_range=(0.06, 0.06),
        ghost_rate_range=(0.12, 0.12),
        split_rate_range=(0.12, 0.12),
        micro_split_rate_range=(0.18, 0.18),
        onset_jitter_std_range=(0.012, 0.012),
        offset_jitter_std_range=(0.020, 0.020),
        correlated_miss_prob=0.65,
    )
    corrupted = corrupt_performance(clean_tweaked, np.random.default_rng(314), config=corr_cfg, score_notes=score_notes)
    _assert_perf_invariants(corrupted, score_notes)

    # False positives (ghosts + splits/micro-splits) must strictly carry perf_to_score_idx = None
    fp_indices = [i for i, s in enumerate(corrupted.perf_to_score_idx) if s is None]
    assert len(fp_indices) >= 5
    fp_ids = [corrupted.notes[i].note_id for i in fp_indices]
    assert any(nid.startswith("fp_") for nid in fp_ids), "Expected harmonic/octave false positives"
    assert any(nid.endswith("_sp") or nid.endswith("_ms") for nid in fp_ids), "Expected split / micro-split fragments"

    # Low-velocity inner notes (pitch 58/62) must suffer higher miss rate than loud outer notes
    kept_sidx = {s for s in corrupted.perf_to_score_idx if s is not None}
    inner_orig = [s for s in clean_tweaked.perf_to_score_idx if s is not None and score_notes[s].pitch in (58, 62)]
    outer_orig = [s for s in clean_tweaked.perf_to_score_idx if s is not None and score_notes[s].pitch not in (58, 62)]
    inner_miss_rate = 1.0 - (sum(1 for s in inner_orig if s in kept_sidx) / max(1, len(inner_orig)))
    outer_miss_rate = 1.0 - (sum(1 for s in outer_orig if s in kept_sidx) / max(1, len(outer_orig)))
    assert inner_miss_rate > outer_miss_rate + 0.10, (
        f"Expected higher correlated miss rate on soft/inner notes ({inner_miss_rate:.3f} vs {outer_miss_rate:.3f})"
    )


def test_synth_py_backward_compat_and_opt_in_hooks() -> None:
    bars, notes = _make_dense_piano_score(num_bars=8)
    # Default call without new args remains deterministic and passes existing invariants
    p_def_a = synthesize_expressive_performance(bars, notes, np.random.default_rng(55))
    p_def_b = synthesize_expressive_performance(bars, notes, np.random.default_rng(55))
    assert p_def_a == p_def_b
    _assert_perf_invariants(p_def_a, notes)

    # Opt-in hooks via synth.synthesize_expressive_performance
    p_opt = synthesize_expressive_performance(
        bars,
        notes,
        np.random.default_rng(55),
        rubato_aug_config=RubatoTrajectoryConfig(mode="accelerando"),
        corruption_config=TranscriptionCorruptionConfig(),
    )
    _assert_perf_invariants(p_opt, notes)
    assert p_opt.beats_sec != p_def_a.beats_sec

    # Opt-in corruption_config alone on legacy trajectory
    p_corr_only = synthesize_expressive_performance(
        bars,
        notes,
        np.random.default_rng(55),
        corruption_config=TranscriptionCorruptionConfig(ghost_rate_range=(0.1, 0.1)),
    )
    _assert_perf_invariants(p_corr_only, notes)
    assert any(s is None for s in p_corr_only.perf_to_score_idx)


def test_provenance_audit_and_renderer_guard(tmp_path: Path) -> None:
    # 1. Verify synthetic manifest & tiny dummy renderer checkpoint enforcement (all 3 verdicts)
    manifest_p = tmp_path / "manifest.json"
    manifest = {
        "schema_version": 1,
        "rows": [
            {"piece_id": "t1", "split": "train", "canonical_work_id": "bach::wtc_1", "source_score_id": "t1.xml"},
            {"piece_id": "t2", "split": "train", "canonical_work_id": "mozart::k545", "source_score_id": "t2.xml"},
            {"piece_id": "d1", "split": "internal_dev", "canonical_work_id": "chopin::op28_4", "source_score_id": "d1.xml"},
            {"piece_id": "e1", "split": "heldout_eval", "canonical_work_id": "beethoven::op13", "source_score_id": "e1.xml"},
        ],
    }
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    man_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

    cfg = ExpressiveRendererConfig(
        max_notes=64, max_beats=32, d_model=32, num_heads=2, num_note_layers=1, num_beat_layers=1, ffn_mult=2
    )
    model = ExpressiveRendererNNX(cfg, rngs=nnx.Rngs(0))
    bars, notes = _make_dense_piano_score(num_bars=4)

    # Case A: Unverified checkpoint (matches expressive_renderer_v1_run extra schema without provenance)
    ckpt_unver = tmp_path / "renderer_unverified.pkl"
    save_renderer_checkpoint(ckpt_unver, model, cfg, {"step": 1500, "n_params": 123})
    aud_unver = audit_renderer_checkpoint_provenance(ckpt_unver, manifest_p)
    assert aud_unver.verdict == PROVENANCE_UNVERIFIED
    with pytest.raises(RendererProvenanceError):
        synthesize_renderer_counterfactual_pair(ckpt_unver, manifest_p, bars, notes, np.random.default_rng(1))

    # Case B: Leaked checkpoint (overlap with internal_dev or heldout_eval) -> ALWAYS refused even with override!
    ckpt_leak = tmp_path / "renderer_leaked.pkl"
    save_renderer_checkpoint(
        ckpt_leak,
        model,
        cfg,
        {
            "step": 1500,
            "manifest_sha256": man_sha,
            "train_canonical_work_ids": ["bach::wtc_1", "beethoven::op13"],
        },
    )
    aud_leak = audit_renderer_checkpoint_provenance(ckpt_leak, manifest_p)
    assert aud_leak.verdict == PROVENANCE_LEAKED
    assert aud_leak.overlap_heldout_count == 1
    with pytest.raises(RendererProvenanceError):
        synthesize_renderer_counterfactual_pair(
            ckpt_leak, manifest_p, bars, notes, np.random.default_rng(1), allow_unverified_provenance=True
        )

    # Case B2: Leaked checkpoint with internal_dev overlap -> also PROVENANCE_LEAKED!
    ckpt_leak_dev = tmp_path / "renderer_leaked_dev.pkl"
    save_renderer_checkpoint(
        ckpt_leak_dev,
        model,
        cfg,
        {
            "step": 1500,
            "manifest_sha256": man_sha,
            "train_canonical_work_ids": ["bach::wtc_1", "chopin::op28_4"],
        },
    )
    aud_leak_dev = audit_renderer_checkpoint_provenance(ckpt_leak_dev, manifest_p)
    assert aud_leak_dev.verdict == PROVENANCE_LEAKED
    assert aud_leak_dev.overlap_internal_dev_count == 1

    # Case B3: External shards without protected_works_fingerprint OR without external_canonical_work_ids -> PROVENANCE_UNVERIFIED
    from scorer.m2.pdmx_filter import compute_protected_works_fingerprint

    ckpt_ext_unver = tmp_path / "renderer_ext_unver.pkl"
    save_renderer_checkpoint(
        ckpt_ext_unver,
        model,
        cfg,
        {
            "step": 1500,
            "manifest_sha256": man_sha,
            "train_canonical_work_ids": ["bach::wtc_1"],
            "extra_aligned_dir": "/some/external/dir",
            "protected_works_fingerprint": compute_protected_works_fingerprint(manifest_p, splits=("heldout_eval", "internal_dev")),
        },
    )
    assert audit_renderer_checkpoint_provenance(ckpt_ext_unver, manifest_p).verdict == PROVENANCE_UNVERIFIED

    # Case B4: Unrecognized work IDs absent from manifest['train'] -> PROVENANCE_UNVERIFIED (never PROVENANCE_CLEAN!)
    ckpt_unknown = tmp_path / "renderer_unknown_wid.pkl"
    save_renderer_checkpoint(
        ckpt_unknown,
        model,
        cfg,
        {
            "step": 1500,
            "manifest_sha256": man_sha,
            "train_canonical_work_ids": ["bach::wtc_1", "unknown_composer::misspelled_piece"],
        },
    )
    assert audit_renderer_checkpoint_provenance(ckpt_unknown, manifest_p).verdict == PROVENANCE_UNVERIFIED

    # Case B5: Unrelated history_path WITHOUT matching checkpoint_sha256 CANNOT upgrade an unverified checkpoint
    fake_hist = tmp_path / "other_train_history.json"
    fake_hist.write_text(
        json.dumps(
            {
                "checkpoint_sha256": "0" * 64,
                "manifest_sha256": man_sha,
                "train_canonical_work_ids": ["bach::wtc_1", "mozart::k545"],
            }
        ),
        encoding="utf-8",
    )
    assert audit_renderer_checkpoint_provenance(ckpt_unver, manifest_p, history_path=fake_hist).verdict == PROVENANCE_UNVERIFIED

    # Case C: Clean checkpoint (train-only + matching manifest_sha256) -> PROVENANCE_CLEAN & renders validly!
    ckpt_clean = tmp_path / "renderer_clean.pkl"
    save_renderer_checkpoint(
        ckpt_clean,
        model,
        cfg,
        {
            "step": 1500,
            "manifest_sha256": man_sha,
            "train_canonical_work_ids": ["bach::wtc_1", "mozart::k545"],
        },
    )
    aud_clean = audit_renderer_checkpoint_provenance(ckpt_clean, manifest_p)
    assert aud_clean.verdict == PROVENANCE_CLEAN

    # Bound history matching ckpt_clean SHA that leaks or conflicts must be caught!
    clean_sha = hashlib.sha256(ckpt_clean.read_bytes()).hexdigest()
    bound_leak_hist = tmp_path / "bound_leak_hist.json"
    bound_leak_hist.write_text(
        json.dumps(
            {
                "checkpoint_sha256": clean_sha,
                "manifest_sha256": man_sha,
                "train_canonical_work_ids": ["bach::wtc_1", "beethoven::op13"],
            }
        ),
        encoding="utf-8",
    )
    assert audit_renderer_checkpoint_provenance(ckpt_clean, manifest_p, history_path=bound_leak_hist).verdict == PROVENANCE_LEAKED

    bound_conflict_hist = tmp_path / "bound_conflict_hist.json"
    bound_conflict_hist.write_text(
        json.dumps(
            {
                "checkpoint_sha256": clean_sha,
                "manifest_sha256": man_sha,
                "train_canonical_work_ids": ["bach::wtc_1"],
            }
        ),
        encoding="utf-8",
    )
    assert audit_renderer_checkpoint_provenance(ckpt_clean, manifest_p, history_path=bound_conflict_hist).verdict == PROVENANCE_UNVERIFIED
    pair = synthesize_renderer_counterfactual_pair(ckpt_clean, manifest_p, bars, notes, np.random.default_rng(2))
    assert isinstance(pair, CounterfactualPair)
    _assert_perf_invariants(pair.steady, notes)
    _assert_perf_invariants(pair.expressive, notes)

    # 2. If real repository checkpoint & manifest exist, verify real provenance verdict is PROVENANCE_UNVERIFIED and refused
    real_ckpt = Path(
        "/home/knielsen/.gemini/antigravity-cli/scratch/midi-to-score/scorer/results/m2/expressive_renderer_v1_run/expressive_renderer_best.pkl"
    )
    real_man = Path(
        "/home/knielsen/.gemini/antigravity-cli/scratch/midi-to-score/scorer/results/m2/asap_splits_manifest.json"
    )
    if real_ckpt.is_file() and real_man.is_file():
        real_aud = audit_renderer_checkpoint_provenance(real_ckpt, real_man)
        assert real_aud.verdict == PROVENANCE_UNVERIFIED
        with pytest.raises(RendererProvenanceError):
            synthesize_renderer_counterfactual_pair(real_ckpt, real_man, bars, notes, np.random.default_rng(1))


def test_edge_cases_empty_and_tiny_scores() -> None:
    bars_tiny = [ScoreBar(0.0, 3.0, 3, 4)]
    # Empty notes across all trajectory modes + corruption
    for mode in ("accelerando", "rubato_arch", "fermata_recovery", "sparse_beats", "composite"):
        pair_empty = synthesize_counterfactual_pair(
            bars_tiny,
            [],
            np.random.default_rng(5),
            rubato_aug_config=RubatoTrajectoryConfig(mode=mode),
            corrupt_expressive=True,
        )
        _assert_perf_invariants(pair_empty.steady, [])
        _assert_perf_invariants(pair_empty.expressive, [])
        assert pair_empty.steady.notes == [] and pair_empty.expressive.notes == []

    # 3-beat tiny score with notes (regression check for fermata_recovery boundary indexing & step-limit enforcement)
    notes_tiny = [ScoreNote(0.0, 1.0, 60, 1, 1), ScoreNote(1.0, 1.0, 64, 1, 1), ScoreNote(2.0, 1.0, 67, 1, 1)]
    for mode in ("accelerando", "rubato_arch", "fermata_recovery", "sparse_beats", "composite"):
        pair_t = synthesize_counterfactual_pair(
            bars_tiny,
            notes_tiny,
            np.random.default_rng(6),
            rubato_aug_config=RubatoTrajectoryConfig(mode=mode),
            corrupt_expressive=True,
        )
        _assert_perf_invariants(pair_t.steady, notes_tiny)
        _assert_perf_invariants(pair_t.expressive, notes_tiny)

    # Step limit strictly enforced even on short 3-beat and 4-beat scores with large excursion_range
    for n_b in (3, 4, 8):
        b_qs = np.arange(n_b, dtype=np.float64)
        is_db = [i % 4 == 0 for i in range(n_b)]
        cfg_step = RubatoTrajectoryConfig(mode="accelerando", excursion_range=(2.2, 2.8), max_step_log_ratio=0.45)
        ibis_s, _ = sample_accelerando_rubato_ibis(b_qs, is_db, 0.6, np.random.default_rng(11), mode="accelerando", config=cfg_step)
        assert float(np.max(np.abs(np.diff(np.log(ibis_s[: n_b - 1]))))) <= 0.45 + 1e-6

    # Empty short window with sparse_span_beats larger than beat count must not crash
    span = select_sparse_attack_beat_span(np.array([0.0, 1.0, 2.0]), np.zeros(0), np.random.default_rng(3), span_range=(4, 6))
    assert 1 <= len(span) <= 3

    # max_beats=2 and max_beats=3 honored (including exact tempo in 6/8 compound 2-beat window), and target_window_notes slices beat grid tightly
    bars_long, notes_long = _make_dense_piano_score(num_bars=24)
    for mb in (2, 3):
        p_mb = synthesize_counterfactual_pair(bars_long, notes_long, np.random.default_rng(8), max_beats=mb)
        assert len(p_mb.steady.beats_sec) == mb
        assert len(p_mb.expressive.beats_sec) == mb

    bars_68 = [ScoreBar(i * 3.0, 3.0, 6, 8) for i in range(4)]
    notes_68 = [ScoreNote(i * 1.5, 1.0, 64, 1, 1) for i in range(8)]
    p_68_2 = synthesize_counterfactual_pair(
        bars_68,
        notes_68,
        np.random.default_rng(12),
        rubato_aug_config=RubatoTrajectoryConfig(mode="rubato_arch", base_ibi_override_sec=0.50),
        max_beats=2,
    )
    assert float(p_68_2.steady_ibis_sec[0]) == pytest.approx(0.50, abs=1e-6)

    p_wn = synthesize_counterfactual_pair(bars_long, notes_long, np.random.default_rng(9), target_window_notes=16)
    assert len(p_wn.steady.beats_sec) < 96

    # Shared finger-lift consistency when pedals present & simulate_v040_acoustics=False
    # Using dur_q=10.0 (5.0s at 0.5s IBI) ensures un-lifted notes stay >= 0.56s even under staccato + 1.8x accel,
    # so any duration <= 0.33s is strictly caused by early finger-lift.
    bars_fl = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(6)]
    notes_fl = [ScoreNote(i * 4.0, 10.0, 60 + (i % 4), 1, 1) for i in range(6)]
    score_peds = [ScorePedal(b * 4.0, b * 4.0 + 3.6, 1.0) for b in range(6)]
    for sd in range(15):
        p_fl = synthesize_counterfactual_pair(
            bars_fl,
            notes_fl,
            np.random.default_rng(200 + sd),
            pedals=score_peds,
            rubato_aug_config=RubatoTrajectoryConfig(
                mode="rubato_arch",
                excursion_range=(1.55, 1.8),
                base_ibi_override_sec=0.5,
                steady_jitter_std=0.0,
                smooth_warp=False,
                expressive_microtiming=False,
            ),
            simulate_v040_acoustics=False,
        )
        assert len(p_fl.steady.notes) == len(p_fl.expressive.notes)
        for nt_s, nt_e in zip(p_fl.steady.notes, p_fl.expressive.notes):
            lift_s = nt_s.duration_sec <= 0.33
            lift_e = nt_e.duration_sec <= 0.33
            assert lift_s == lift_e, f"Mismatched finger-lift: steady={nt_s.duration_sec:.3f}, expr={nt_e.duration_sec:.3f}"
            if lift_s:
                assert nt_s.duration_sec == pytest.approx(nt_e.duration_sec, abs=1e-9)

    # Sparse passage preserves shared finger-lifts on notes OUTSIDE the sparse anchor
    bars_sp_fl = [ScoreBar(i * 4.0, 4.0, 4, 4) for i in range(10)]
    notes_sp_fl = [ScoreNote(i * 4.0, 10.0, 60 + (i % 4), 1, 1) for i in range(10)]
    peds_sp_fl = [ScorePedal(b * 4.0, b * 4.0 + 3.6, 1.0) for b in range(10)]
    found_shared_outside_lift = False
    for sd in range(15):
        p_sp_fl = synthesize_counterfactual_pair(
            bars_sp_fl,
            notes_sp_fl,
            np.random.default_rng(300 + sd),
            pedals=peds_sp_fl,
            rubato_aug_config=RubatoTrajectoryConfig(
                mode="sparse_beats",
                excursion_range=(1.55, 1.8),
                sparse_span_beats=(2, 3),
                base_ibi_override_sec=0.5,
                steady_jitter_std=0.0,
                smooth_warp=False,
                expressive_microtiming=False,
            ),
            simulate_v040_acoustics=False,
        )
        ex_map = {s: nt for nt, s in zip(p_sp_fl.expressive.notes, p_sp_fl.expressive.perf_to_score_idx) if s is not None}
        st_map = {s: nt for nt, s in zip(p_sp_fl.steady.notes, p_sp_fl.steady.perf_to_score_idx) if s is not None}
        anchor_b = max(0, min(p_sp_fl.sparse_beat_indices) - 1) if p_sp_fl.sparse_beat_indices else -1
        for sidx, nt_e in ex_map.items():
            beat_i = int(round(notes_sp_fl[sidx].onset_q))
            if beat_i not in p_sp_fl.sparse_beat_indices and beat_i != anchor_b and beat_i != (min(p_sp_fl.sparse_beat_indices) if p_sp_fl.sparse_beat_indices else -1):
                nt_s = st_map[sidx]
                assert (nt_s.duration_sec <= 0.33) == (nt_e.duration_sec <= 0.33)
                if nt_e.duration_sec <= 0.33:
                    found_shared_outside_lift = True
    assert found_shared_outside_lift, "Expected shared finger lifts to remain active outside sparse passage"

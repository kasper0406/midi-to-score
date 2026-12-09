"""CPU unit tests for Bet C: Neural Expressive Renderer, Symbolic Score Prior LM, and Bayes Cycle Critic."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.m2.features import build_model1_targets, encode_note_window_features, encode_piece_frames
from scorer.m2.m2_decode import extract_note_grid_inputs
from scorer.m2.model1_nnx import build_muon_optimizer, count_parameters
from scorer.m2.renderer.cycle_critic import (
    BayesCycleCritic,
    CycleCriticConfig,
    PseudoLabelConfig,
    generate_critic_pseudo_labels,
    load_critic_pseudo_label_shards,
    quantize_notes_for_critic,
    rerank_candidates_with_cycle_critic,
)
from scorer.m2.renderer.expressive_renderer_nnx import (
    ExpressiveRendererConfig,
    ExpressiveRendererNNX,
    PerformanceStyle,
    _plan_renderer_windows,
    bernoulli_log_prob,
    extract_renderer_inputs_from_score_result,
    load_renderer_checkpoint,
    render_score_to_performance,
    save_renderer_checkpoint,
    score_performance_likelihood,
)
from scorer.m2.renderer.score_prior_nnx import (
    ScorePriorConfig,
    ScorePriorNNX,
    _bce_sum_per_token,
    extract_score_tokens_from_bars_notes,
    load_score_prior_checkpoint,
    save_score_prior_checkpoint,
    score_bars_notes_log_prob,
    score_log_prob,
    slice_score_prior_window,
)
from scorer.m2.renderer.train_expressive_renderer import (
    build_aligned_record_from_synth,
    make_renderer_train_step,
    sample_renderer_batch,
)
from scorer.m2.renderer.train_score_prior import (
    make_score_prior_train_step,
    sample_score_prior_batch,
)
from scorer.m2.synth import ScoreBar, ScoreNote, SynthPerformance, synthesize_expressive_performance
from scorer.types import BeatGrid, NoteEvent, PedalInterval, QuantizedNote, ScoreResult, TimeSignature


# ---------------------------------------------------------------------------
# Synthetic Idiomatic Piano Score & Performance Fixtures
# ---------------------------------------------------------------------------
def _make_clean_44_score(num_bars: int = 8) -> Tuple[List[ScoreBar], List[ScoreNote]]:
    """Build a clean, idiomatic 4/4 piano progression (LH bass + RH melody & chords)."""
    bars = [ScoreBar(start_q=float(b * 4), len_q=4.0, ts_num=4, ts_den=4) for b in range(num_bars)]
    prog = [
        (48, [60, 64, 67, 72]),  # C
        (45, [57, 60, 64, 69]),  # Am
        (41, [53, 57, 60, 65]),  # F
        (43, [55, 59, 62, 67]),  # G
    ]
    notes: List[ScoreNote] = []
    for b in range(num_bars):
        bass, chord = prog[b % len(prog)]
        q0 = float(b * 4)
        # LH: half-note bass anchor on beat 0, quarter chords on beats 2 & 3
        notes.append(ScoreNote(onset_q=q0, dur_q=2.0, pitch=bass, staff=2, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 2.0, dur_q=1.0, pitch=bass + 7, staff=2, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 3.0, dur_q=1.0, pitch=bass + 12, staff=2, voice=1))
        # RH: clean chord on beat 0, eighths/quarters melody on beats 1..3
        notes.append(ScoreNote(onset_q=q0, dur_q=1.0, pitch=chord[1], staff=1, voice=1))
        notes.append(ScoreNote(onset_q=q0, dur_q=1.0, pitch=chord[3], staff=1, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 1.0, dur_q=0.5, pitch=chord[2], staff=1, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 1.5, dur_q=0.5, pitch=chord[3], staff=1, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 2.0, dur_q=1.0, pitch=chord[2], staff=1, voice=1))
        notes.append(ScoreNote(onset_q=q0 + 3.0, dur_q=1.0, pitch=chord[1], staff=1, voice=1))
    return bars, notes


def _build_clean_performance_and_candidates(
    num_bars: int = 8,
    ibi_sec: float = 0.55,
) -> Tuple[List[NoteEvent], List[PedalInterval], ScoreResult, ScoreResult, ScoreResult, BeatGridV2, BeatGridV2, BeatGridV2]:
    """Build one clean expressive performance + `(clean, phase_shifted, octave_2x)` ScoreResult & BeatGridV2."""
    bars, snotes = _make_clean_44_score(num_bars=num_bars)
    n_beats = num_bars * 4
    t0 = 0.5
    beats_clean = [t0 + b * ibi_sec for b in range(n_beats + 1)]
    db_clean = list(range(0, n_beats, 4))

    orig_notes: List[NoteEvent] = []
    for idx, sn in enumerate(snotes):
        t_on = t0 + sn.onset_q * ibi_sec
        t_off = t_on + max(0.05, sn.dur_q * ibi_sec * 0.85)
        is_db = (sn.onset_q % 4.0) < 1e-4
        vel = 88 if is_db else (74 if sn.staff == 1 else 62)
        orig_notes.append(NoteEvent(t_on, t_off, sn.pitch, vel, f"n{idx}"))
    orig_notes.sort(key=lambda n: (n.onset_sec, n.pitch))

    # Clean bar-aligned sustain pedals
    orig_pedals = [
        PedalInterval(t0 + b * 4 * ibi_sec + 0.02, t0 + (b + 1) * 4 * ibi_sec - 0.04, 1.0)
        for b in range(num_bars)
    ]

    def _make_grid(beats: List[float], dbs: List[int], ts_num: int, ts_den: int, kind: str) -> BeatGridV2:
        ts = TimeSignature(ts_num, ts_den)
        g_id = 2 if ts_num == 4 else 0
        w_id = 0 if (ts_num, ts_den) == (4, 4) else 2
        seg = MetreSegment(0, max(1, len(dbs) + 1), g_id, w_id, ts.quarters_per_beat)
        bpm = 60.0 / max(0.05, float(np.median(np.diff(beats))))
        return BeatGridV2(
            beats_sec=beats,
            downbeat_indices=dbs,
            metre_segments=[seg],
            tempo_bpm_median=bpm,
            debug={"hypothesis_kind": kind},
        )

    # 1. Clean ground-truth grid & ScoreResult
    grid_clean = _make_grid(beats_clean, db_clean, 4, 4, "clean")
    sr_clean = quantize_notes_for_critic(orig_notes, orig_pedals, grid_clean)
    # Preserve exact clean written durations & staff on sr_clean
    sn_by_id = {f"n{i}": sn for i, sn in enumerate(snotes)}
    for qn in sr_clean.notes:
        sn = sn_by_id[qn.note_id]
        qn.onset_quarter = sn.onset_q
        qn.duration_quarter = sn.dur_q
        qn.onset_beat = sn.onset_q
        qn.duration_beat = sn.dur_q
        qn.measure = int(sn.onset_q // 4) + 1
        qn.beat_in_measure = float(sn.onset_q % 4.0)
        qn.staff = sn.staff
        qn.voice = sn.voice

    # 2. Phase-shifted candidate (downbeats shifted by +1 beat -> breaks barlines & misaligns accents)
    db_shifted = list(range(1, n_beats, 4))
    grid_phase = _make_grid(beats_clean, db_shifted, 4, 4, "phase_shifted")
    sr_phase = quantize_notes_for_critic(orig_notes, orig_pedals, grid_phase)
    # Keep actual physical durations so beat-3 half notes cross barlines!
    for qn in sr_phase.notes:
        sn = sn_by_id[qn.note_id]
        qn.duration_quarter = sn.dur_q
        qn.duration_beat = sn.dur_q
        qn.staff = sn.staff

    # 3. 2x-octave corrupted candidate (twice as fast beats -> half IBI, doubled written speed!)
    beats_2x = [t0 + b * (ibi_sec * 0.5) for b in range(n_beats * 2 + 1)]
    db_2x = list(range(0, n_beats * 2, 4))
    grid_2x = _make_grid(beats_2x, db_2x, 4, 4, "octave_2x_fast")
    sr_2x = quantize_notes_for_critic(orig_notes, orig_pedals, grid_2x)

    return orig_notes, orig_pedals, sr_clean, sr_phase, sr_2x, grid_clean, grid_phase, grid_2x


# ---------------------------------------------------------------------------
# 1. Production Architecture Parameter Count Verification
# ---------------------------------------------------------------------------
def test_default_parameter_counts() -> None:
    prior = ScorePriorNNX(ScorePriorConfig(), rngs=nnx.Rngs(0))
    n_prior = count_parameters(prior)
    assert 3_000_000 <= n_prior <= 5_000_000, f"ScorePriorNNX expected 3-5M params, got {n_prior:,}"

    renderer = ExpressiveRendererNNX(ExpressiveRendererConfig(), rngs=nnx.Rngs(0))
    n_rend = count_parameters(renderer)
    assert 6_000_000 <= n_rend <= 10_000_000, f"ExpressiveRendererNNX expected 6-10M params, got {n_rend:,}"


# ---------------------------------------------------------------------------
# 2. Symbolic Score Prior LM: Forward, Causality, Exact Log-Prob & 10-Step Overfit
# ---------------------------------------------------------------------------
def test_score_prior_forward_causality_and_windowing() -> None:
    cfg = ScorePriorConfig(window_notes=32, d_model=64, num_heads=4, num_layers=2, ffn_mult=2, dropout_rate=0.0)
    model = ScorePriorNNX(cfg, rngs=nnx.Rngs(1))

    bars, notes = _make_clean_44_score(num_bars=8)  # 72 notes > window_notes=32 (tests sliding window!)
    res = score_bars_notes_log_prob(model, bars, notes, batch_size=4)
    assert res["num_notes"] == len(notes)
    assert math.isfinite(float(res["total_log_p"]))
    assert math.isfinite(float(res["mean_log_p_per_note"]))
    assert float(res["mean_log_p_per_note"]) < 0.0
    assert len(res["per_note_log_p"]) == len(notes)
    assert np.all(np.isfinite(res["per_note_log_p"]))
    assert len(res["per_bar_log_p"]) == 8

    # End-to-end raw-note causality check: mutating the second chord note's pitch BEFORE tokenization
    # (from normal span 71->59 to impossible span 71->45) must NOT leak into note 0's features or logits!
    raw_bars = [ScoreBar(0.0, 4.0, 4, 4)]
    raw_notes_a = [
        ScoreNote(0.0, 1.0, 71, 1, 1),
        ScoreNote(0.0, 1.0, 59, 1, 1),
        ScoreNote(1.0, 1.0, 64, 1, 1),
    ]
    raw_notes_b = [
        ScoreNote(0.0, 1.0, 71, 1, 1),
        ScoreNote(0.0, 1.0, 45, 1, 1),  # Wide span only becomes visible at token index 1!
        ScoreNote(1.0, 1.0, 64, 1, 1),
    ]
    tok_a = extract_score_tokens_from_bars_notes(raw_bars, raw_notes_a)
    tok_b = extract_score_tokens_from_bars_notes(raw_bars, raw_notes_b)
    assert float(tok_a["flags"][0, 2]) == 0.0 and float(tok_b["flags"][0, 2]) == 0.0
    assert float(tok_a["flags"][1, 2]) == 0.0 and float(tok_b["flags"][1, 2]) == 1.0
    assert np.allclose(tok_a["cont_feats"][0], tok_b["cont_feats"][0])

    wa = slice_score_prior_window(tok_a, 0, window_notes=32)
    wb = slice_score_prior_window(tok_b, 0, window_notes=32)
    oa = model({k: jnp.asarray(v[None, ...]) for k, v in wa.items()}, deterministic=True)
    ob = model({k: jnp.asarray(v[None, ...]) for k, v in wb.items()}, deterministic=True)
    for head_k in ("delta_onset_logits", "duration_logits", "onset_subdiv_logits", "pitch_logits", "flags_logits"):
        # Positions 0 and 1 predict note_0 and note_1 using [BOS] and [BOS, note_0] -> must match identically!
        diff = float(jnp.max(jnp.abs(oa[head_k][:, :2, :] - ob[head_k][:, :2, :])))
        assert diff < 1e-5, f"Raw-note causality leak in {head_k}: max diff at <=1 was {diff}"

    # Verify single-note scores at different pitches yield distinct prior log-probs (pitch_head active)
    lp_p1 = score_bars_notes_log_prob(model, raw_bars, [ScoreNote(0.0, 1.0, 60, 1, 1)])
    lp_p2 = score_bars_notes_log_prob(model, raw_bars, [ScoreNote(0.0, 1.0, 24, 1, 1)])
    assert abs(float(lp_p1["mean_log_p_per_note"]) - float(lp_p2["mean_log_p_per_note"])) > 1e-6

    # Verify empty score gets strong negative log-prob (never 0.0!)
    lp_empty = score_bars_notes_log_prob(model, raw_bars, [])
    assert float(lp_empty["mean_log_p_per_note"]) <= -100.0


def test_score_prior_10step_cpu_overfit_and_ugly_penalty(tmp_path: Path) -> None:
    cfg = ScorePriorConfig(window_notes=64, d_model=64, num_heads=4, num_layers=2, ffn_mult=2, dropout_rate=0.0)
    model = ScorePriorNNX(cfg, rngs=nnx.Rngs(7))
    bars, notes = _make_clean_44_score(num_bars=8)
    toks = extract_score_tokens_from_bars_notes(bars, notes)
    pool = [toks]

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    ema = jax.tree.map(lambda x: x.copy(), params)
    tx = build_muon_optimizer(optax.constant_schedule(3e-3), weight_decay=1e-4)
    opt_state = tx.init(params)
    step_fn = make_score_prior_train_step(graphdef, rest, tx, ema_decay=0.9)

    rng = np.random.default_rng(123)
    losses: List[float] = []
    for s in range(1, 16):
        batch = sample_score_prior_batch(pool, batch_size=4, window_notes=64, rng=rng, augment_transpose=False)
        batch_j = {k: jnp.asarray(v) for k, v in batch.items()}
        params, opt_state, ema, m = step_fn(params, opt_state, ema, batch_j, jax.random.PRNGKey(s))
        losses.append(float(m["total"]))

    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0] * 0.75, f"ScorePrior loss did not decrease cleanly: {losses[0]:.3f} -> {losses[-1]:.3f}"

    trained = nnx.merge(graphdef, params, rest)

    # Checkpoint save & load roundtrip
    ckpt_p = tmp_path / "score_prior_test.pkl"
    save_score_prior_checkpoint(ckpt_p, trained, cfg, {"step": 15})
    reloaded, extra = load_score_prior_checkpoint(ckpt_p)
    assert extra["step"] == 15

    # Compare clean ScoreResult vs ugly ScoreResult (64th-note ties, broken barlines, impossible hand spans, fragmented voices)
    _, _, sr_clean, _, _, _, _, _ = _build_clean_performance_and_candidates()
    ugly_notes = []
    for i, qn in enumerate(sr_clean.notes):
        # Introduce ugly 64th-note irregular offsets, barline-crossing durations, wide RH chords, and voice 4 fragmentation
        ugly_notes.append(
            QuantizedNote(
                note_id=qn.note_id,
                pitch=qn.pitch + (22 if (i % 4 == 0 and qn.staff == 1) else 0),
                onset_sec=qn.onset_sec,
                offset_sec=qn.offset_sec,
                velocity=qn.velocity,
                onset_beat=qn.onset_beat + 0.0625,
                duration_beat=0.0625 if (i % 2 == 0) else 2.25,
                onset_quarter=qn.onset_quarter + 0.0625,
                duration_quarter=0.0625 if (i % 2 == 0) else 2.25,
                measure=qn.measure,
                beat_in_measure=(qn.beat_in_measure + 0.0625) % 4.0,
                subdivision=16,
                staff=1,
                voice=(i % 4) + 1,
            )
        )
    sr_ugly = ScoreResult(sr_clean.beat_grid, 0, "major", ugly_notes, [], metadata=dict(sr_clean.metadata))

    lp_clean = score_log_prob(trained, sr_clean, engraving_penalty_weight=0.0)
    lp_clean_reloaded = score_log_prob(reloaded, sr_clean, engraving_penalty_weight=0.0)
    lp_ugly = score_log_prob(trained, sr_ugly, engraving_penalty_weight=0.0)

    assert abs(float(lp_clean["mean_log_p_per_note"]) - float(lp_clean_reloaded["mean_log_p_per_note"])) < 1e-5
    assert float(lp_clean["mean_log_p_per_note"]) > float(lp_ugly["mean_log_p_per_note"]) + 2.0, (
        f"Pure neural ScorePrior should strongly prefer clean ({lp_clean['mean_log_p_per_note']:.3f}) "
        f"over ugly ({lp_ugly['mean_log_p_per_note']:.3f})"
    )
    assert lp_ugly["engraving_stats"]["short_tie_rate"] > lp_clean["engraving_stats"]["short_tie_rate"]


# ---------------------------------------------------------------------------
# 3. Neural Expressive Renderer: Forward, 10-Step Overfit, Synthesis & Likelihood
# ---------------------------------------------------------------------------
def test_expressive_renderer_10step_overfit_and_likelihood(tmp_path: Path) -> None:
    cfg = ExpressiveRendererConfig(
        max_notes=96,
        max_beats=48,
        d_model=64,
        num_heads=4,
        num_note_layers=2,
        num_beat_layers=1,
        ffn_mult=2,
        num_ibi_mix=2,
        dropout_rate=0.0,
    )
    model = ExpressiveRendererNNX(cfg, rngs=nnx.Rngs(11))

    bars, snotes = _make_clean_44_score(num_bars=8)
    rng_s = np.random.default_rng(77)
    records = []
    for k in range(4):
        synth_p = synthesize_expressive_performance(
            bars,
            snotes,
            rng_s,
            rubato_regime=("metronomic" if k % 2 == 0 else "moderate"),
            simulate_v040_acoustics=False,
            corrupt_transcription=False,
        )
        rec = build_aligned_record_from_synth(bars, snotes, synth_p, piece_id=f"synth_{k}")
        assert rec is not None
        records.append(rec)

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    ema = jax.tree.map(lambda x: x.copy(), params)
    tx = build_muon_optimizer(optax.constant_schedule(3e-3), weight_decay=1e-4)
    opt_state = tx.init(params)
    step_fn = make_renderer_train_step(graphdef, rest, tx, ema_decay=0.9)

    losses: List[float] = []
    for s in range(1, 16):
        batch = sample_renderer_batch(records, batch_size=4, max_notes=96, max_beats=48, rng=rng_s)
        batch_j = {k: jnp.asarray(v) for k, v in batch.items()}
        params, opt_state, ema, m = step_fn(params, opt_state, ema, batch_j, jax.random.PRNGKey(s))
        losses.append(float(m["total"]))

    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0] - 0.5, f"Renderer loss did not decrease cleanly: {losses[0]:.3f} -> {losses[-1]:.3f}"

    trained = nnx.merge(graphdef, params, rest)

    # Checkpoint save & load roundtrip
    ckpt_p = tmp_path / "renderer_test.pkl"
    save_renderer_checkpoint(ckpt_p, trained, cfg, {"step": 15})
    reloaded, extra = load_renderer_checkpoint(ckpt_p)
    assert extra["step"] == 15

    # Exact likelihood evaluation on clean performance
    orig_notes, orig_pedals, sr_clean, _, _, _, _, _ = _build_clean_performance_and_candidates()
    lp1 = score_performance_likelihood(trained, sr_clean, orig_notes, orig_pedals, marginalize_steadiness=True)
    lp2 = score_performance_likelihood(reloaded, sr_clean, orig_notes, orig_pedals, marginalize_steadiness=True)
    assert math.isfinite(float(lp1["log_p_total"]))
    assert abs(float(lp1["log_p_total"]) - float(lp2["log_p_total"])) < 1e-4
    assert lp1["n_beats_scored"] == 32
    assert lp1["n_notes_scored"] == len(orig_notes)
    assert lp1["match_rate"] == 1.0
    assert lp1["best_steadiness_bucket"] in ("metronomic", "moderate", "rubato")


def test_render_score_to_performance_m1_m2_compatibility() -> None:
    """Verify `render_score_to_performance` produces valid `SynthPerformance` objects for M1 & M2 trainers."""
    cfg = ExpressiveRendererConfig(
        max_notes=64,
        max_beats=24,  # Forces multi-chunk rendering over 32 beats / 72 notes!
        d_model=64,
        num_heads=4,
        num_note_layers=2,
        num_beat_layers=1,
        ffn_mult=2,
        dropout_rate=0.0,
    )
    renderer = ExpressiveRendererNNX(cfg, rngs=nnx.Rngs(3))
    bars, snotes = _make_clean_44_score(num_bars=8)
    rng = np.random.default_rng(42)

    for style_name, acoust, corrupt in (
        ("metronomic", False, False),
        ("rubato", True, True),
        (PerformanceStyle.from_preset("staccato"), False, False),
    ):
        perf = render_score_to_performance(
            renderer,
            bars,
            snotes,
            rng,
            style=style_name,
            temperature=0.8,
            simulate_v040_acoustics=acoust,
            corrupt_transcription=corrupt,
        )
        assert isinstance(perf, SynthPerformance)
        assert len(perf.notes) > 0
        assert len(perf.beats_sec) == 32
        assert np.all(np.diff(np.asarray(perf.beats_sec)) > 0.05)
        assert len(perf.downbeats_sec) == 8
        assert len(perf.beat_types) == len(perf.beats_sec)
        assert len(perf.perf_to_score_idx) == len(perf.notes)
        assert perf.offset_semantics == (1.0 if acoust else 0.0)

        # Verify direct compatibility with Model 1 feature/target builders
        dur_sec = max(perf.beats_sec[-1], max(n.offset_sec for n in perf.notes))
        x_m1 = encode_piece_frames(
            perf.notes,
            perf.pedals,
            offset_semantics=perf.offset_semantics,
            has_pedal_channel=True,
            total_duration_sec=dur_sec,
        )
        t_m1 = build_model1_targets(
            x_m1.shape[0],
            perf.beats_sec,
            perf.downbeats_sec,
            perf.beat_types,
            perf.time_signatures,
        )
        assert x_m1.ndim == 2 and x_m1.shape[0] > 0
        assert np.all(np.isfinite(x_m1))
        assert t_m1["event"].shape[0] == x_m1.shape[0]

        # Verify direct compatibility with Model 2 feature builder
        db_indices = [i for i, bt in enumerate(perf.beat_types) if bt == "db"]
        grid = BeatGridV2(
            beats_sec=perf.beats_sec,
            downbeat_indices=db_indices or [0],
            metre_segments=[MetreSegment(0, max(1, len(db_indices)), 2, 0, 1.0)],
            tempo_bpm_median=60.0 / float(np.median(np.diff(perf.beats_sec))),
        )
        m2_notes = perf.notes[:64]
        b_pos, bib, ibis_n, g_ids, qpbs, confs = extract_note_grid_inputs(
            m2_notes, perf.pedals, grid, offset_semantics=perf.offset_semantics
        )
        x_m2, m_m2 = encode_note_window_features(
            m2_notes,
            perf.pedals,
            b_pos,
            bib,
            ibis_n,
            g_ids,
            qpbs,
            confs,
            offset_semantics=perf.offset_semantics,
        )
        assert x_m2.shape[0] == 512 and np.all(np.isfinite(x_m2))
        assert float(np.sum(m_m2)) == min(64, len(perf.notes))

    # Verify exact train_model1.py drop-in call signature via functools.partial (with rubato_bank= & target_window_sec=)
    drop_in_fn = functools.partial(render_score_to_performance, renderer)
    perf_dropin = drop_in_fn(bars, snotes, rng, rubato_bank=[np.zeros(16)], rubato_regime="moderate", target_window_sec=10.0)
    assert isinstance(perf_dropin, SynthPerformance) and len(perf_dropin.beats_sec) >= 2


# ---------------------------------------------------------------------------
# 4. Bayes Cycle Critic: Clean vs Phase-Shifted vs 2x-Octave Reranking
# ---------------------------------------------------------------------------
def test_bayes_cycle_critic_prefers_clean_over_corrupted_smoke_and_trained() -> None:
    orig_notes, orig_pedals, sr_clean, sr_phase, sr_2x, grid_clean, grid_phase, grid_2x = (
        _build_clean_performance_and_candidates(num_bars=8, ibi_sec=0.55)
    )

    # A. Smoke test with freshly initialized tiny models + default CycleCriticConfig
    prior_smoke = ScorePriorNNX(
        ScorePriorConfig(window_notes=96, d_model=64, num_heads=4, num_layers=2, ffn_mult=2, dropout_rate=0.0),
        rngs=nnx.Rngs(21),
    )
    rend_smoke = ExpressiveRendererNNX(
        ExpressiveRendererConfig(
            max_notes=96, max_beats=72, d_model=64, num_heads=4, num_note_layers=2, num_beat_layers=1, ffn_mult=2, dropout_rate=0.0
        ),
        rngs=nnx.Rngs(22),
    )

    res_smoke = rerank_candidates_with_cycle_critic(
        orig_notes,
        orig_pedals,
        [sr_phase, sr_2x, sr_clean],  # Put clean LAST to ensure no index-0 bias!
        renderer=rend_smoke,
        score_prior=prior_smoke,
        hypothesis_kinds=["phase_shifted", "octave_2x_fast", "clean"],
    )
    assert res_smoke.best_index == 2, f"Expected clean (idx 2) to win on smoke inputs, got {res_smoke.diagnostics}"
    assert res_smoke.margin_top1_top2 > 0.0
    assert res_smoke.diagnostics[0].hypothesis_kind == "clean"

    # Also test passing raw BeatGridV2 candidates directly
    res_grids = rerank_candidates_with_cycle_critic(
        orig_notes,
        orig_pedals,
        [grid_phase, grid_2x, grid_clean],
        renderer=rend_smoke,
        score_prior=prior_smoke,
    )
    assert res_grids.best_index == 2
    assert res_grids.best_grid is grid_clean

    # B. Pure-neural generalization test (engraving_penalty_weight=0.0, metrical_consistency_weight=0.0):
    #    Train on a DIFFERENT transposed progression & slightly different tempo, then evaluate on the unseen test piece!
    train_bars, train_notes_base = _make_clean_44_score(num_bars=8)
    train_notes = [
        ScoreNote(sn.onset_q, sn.dur_q, sn.pitch + 3, sn.staff, sn.voice)  # Transposed up a minor 3rd (Eb major!)
        for sn in train_notes_base
    ]
    toks = extract_score_tokens_from_bars_notes(train_bars, train_notes)
    p_gd, p_par, p_rest = nnx.split(prior_smoke, nnx.Param, ...)
    p_ema = jax.tree.map(lambda x: x.copy(), p_par)
    p_tx = build_muon_optimizer(optax.constant_schedule(4e-3), weight_decay=1e-4)
    p_opt = p_tx.init(p_par)
    p_step = make_score_prior_train_step(p_gd, p_rest, p_tx, ema_decay=0.9)

    rng = np.random.default_rng(99)
    for s in range(1, 16):
        b_np = sample_score_prior_batch([toks], batch_size=4, window_notes=96, rng=rng, augment_transpose=True)
        p_par, p_opt, p_ema, _ = p_step(p_par, p_opt, p_ema, {k: jnp.asarray(v) for k, v in b_np.items()}, jax.random.PRNGKey(s))
    prior_trained = nnx.merge(p_gd, p_par, p_rest)

    # Train renderer for 15 steps on a distinct synthetic performance of the transposed score (different tempo/rubato)
    synth_train = synthesize_expressive_performance(
        train_bars,
        train_notes,
        np.random.default_rng(505),
        rubato_regime="metronomic",
        simulate_v040_acoustics=False,
        corrupt_transcription=False,
    )
    al_rec = build_aligned_record_from_synth(train_bars, train_notes, synth_train, piece_id="train_eb_ref")
    assert al_rec is not None
    r_gd, r_par, r_rest = nnx.split(rend_smoke, nnx.Param, ...)
    r_ema = jax.tree.map(lambda x: x.copy(), r_par)
    r_tx = build_muon_optimizer(optax.constant_schedule(4e-3), weight_decay=1e-4)
    r_opt = r_tx.init(r_par)
    r_step = make_renderer_train_step(r_gd, r_rest, r_tx, ema_decay=0.9)
    for s in range(1, 16):
        b_np = sample_renderer_batch([al_rec], batch_size=4, max_notes=96, max_beats=72, rng=rng)
        r_par, r_opt, r_ema, _ = r_step(r_par, r_opt, r_ema, {k: jnp.asarray(v) for k, v in b_np.items()}, jax.random.PRNGKey(s))
    rend_trained = nnx.merge(r_gd, r_par, r_rest)

    pure_cfg = CycleCriticConfig(
        perf_weight=1.0,
        alpha_score_prior=0.65,
        engraving_penalty_weight=0.0,
        metrical_consistency_weight=0.0,
    )
    res_pure = rerank_candidates_with_cycle_critic(
        orig_notes,
        orig_pedals,
        [sr_phase, sr_2x, sr_clean],
        renderer=rend_trained,
        score_prior=prior_trained,
        config=pure_cfg,
        hypothesis_kinds=["phase_shifted", "octave_2x_fast", "clean"],
    )
    assert res_pure.best_index == 2, f"Pure-neural Bayes Critic should pick clean on unseen key/perf: {res_pure.diagnostics}"
    assert res_pure.margin_top1_top2 > 0.25


# ---------------------------------------------------------------------------
# 5. Offline Best-of-N Rejection-Sampling Self-Training Pseudo-Label Generator
# ---------------------------------------------------------------------------
def test_generate_critic_pseudo_labels_rejection_sampling(tmp_path: Path) -> None:
    orig_notes, orig_pedals, sr_clean, sr_phase, sr_2x, _, _, _ = _build_clean_performance_and_candidates()

    prior = ScorePriorNNX(
        ScorePriorConfig(window_notes=96, d_model=64, num_heads=4, num_layers=2, ffn_mult=2, dropout_rate=0.0),
        rngs=nnx.Rngs(31),
    )
    rend = ExpressiveRendererNNX(
        ExpressiveRendererConfig(
            max_notes=96, max_beats=72, d_model=64, num_heads=4, num_note_layers=2, num_beat_layers=1, ffn_mult=2, dropout_rate=0.0
        ),
        rngs=nnx.Rngs(32),
    )
    critic = BayesCycleCritic(renderer=rend, score_prior=prior, config=CycleCriticConfig())

    items = [
        {"piece_id": "concert_good", "notes": orig_notes, "pedals": orig_pedals, "canonical_work_id": "chopin::etude_unseen"},
        {"piece_id": "concert_ambiguous", "notes": orig_notes, "pedals": orig_pedals, "canonical_work_id": "liszt::ambig"},
        {"piece_id": "concert_heldout", "notes": orig_notes, "pedals": orig_pedals, "canonical_work_id": "bach::protected_work"},
        # Tuple input has missing canonical_work_id -> must fail CLOSED when protected_works is non-empty!
        ("concert_missing_wid", orig_notes, orig_pedals),
    ]

    call_idx = {"n": 0}

    def _actor_propose(_notes, _pedals):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # Clear winner (clean vs corrupted) -> high margin -> ACCEPT
            return [sr_phase, sr_2x, sr_clean]
        # Tied identical candidates -> margin 0.0 -> REJECT low margin
        return [sr_clean, sr_clean]

    out_dir = tmp_path / "pseudo_shards"
    summary = generate_critic_pseudo_labels(
        items,
        _actor_propose,
        critic,
        out_dir,
        config=PseudoLabelConfig(
            min_margin=0.05,
            min_total_score=-50.0,
            min_score_prior_logp=-50.0,
            shard_size=10,
        ),
        protected_works=["bach::protected_work"],
    )

    assert summary["total_pieces"] == 4
    assert summary["accepted"] == 1
    assert summary["rejected_low_margin"] == 1
    assert summary["rejected_protected"] == 2
    assert len(summary["shards"]) == 1
    assert (out_dir / "pseudo_labels_manifest.json").is_file()

    loaded = load_critic_pseudo_label_shards(out_dir)
    assert len(loaded) == 1
    assert loaded[0]["piece_id"] == "concert_good"
    assert loaded[0]["critic_margin"] >= 0.05
    assert "metre_qpb_segments" in loaded[0] and len(loaded[0]["metre_qpb_segments"]) >= 1
    assert "pickup_beats" in loaded[0]
    assert len(loaded[0]["beats_sec"]) == len(sr_clean.beat_grid.beats_sec)
    assert len(loaded[0]["score_notes"]) == len(sr_clean.notes)


# ---------------------------------------------------------------------------
# 6. Mathematical & Edge-Case Regression Tests (Astra Audit Findings)
# ---------------------------------------------------------------------------
def test_math_and_edge_case_regressions() -> None:
    # 1. Exact smooth Bernoulli NLL gradient at logit == 0.0 (+0.5 for t=0, -0.5 for t=1)
    g_sp_0 = float(jax.grad(lambda z: jnp.sum(_bce_sum_per_token(z[None, None, None], jnp.zeros((1, 1, 1)))))(jnp.array(0.0)))
    g_sp_1 = float(jax.grad(lambda z: jnp.sum(_bce_sum_per_token(z[None, None, None], jnp.ones((1, 1, 1)))))(jnp.array(0.0)))
    assert abs(g_sp_0 - 0.5) < 1e-6 and abs(g_sp_1 - (-0.5)) < 1e-6

    g_r_0 = float(jax.grad(lambda z: -jnp.sum(bernoulli_log_prob(jnp.zeros((1,)), z[None])))(jnp.array(0.0)))
    g_r_1 = float(jax.grad(lambda z: -jnp.sum(bernoulli_log_prob(jnp.ones((1,)), z[None])))(jnp.array(0.0)))
    assert abs(g_r_0 - 0.5) < 1e-6 and abs(g_r_1 - (-0.5)) < 1e-6

    # 2. Renderer windowing covers EVERY note without skipping across beat boundaries
    nb_idx = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    wins = _plan_renderer_windows(nb_idx, n_beats=3, max_notes=3, max_beats=3)
    covered = sorted(int(i) for _, _, arr in wins for i in arr)
    assert covered == [0, 1, 2, 3, 4], f"Windowing skipped notes: {wins}"

    # Single dense beat exceeding max_notes also covers every note
    nb_dense = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
    wins_d = _plan_renderer_windows(nb_dense, n_beats=2, max_notes=2, max_beats=2)
    covered_d = sorted(int(i) for _, _, arr in wins_d for i in arr)
    assert covered_d == [0, 1, 2, 3, 4, 5], f"Dense-beat windowing skipped notes: {wins_d}"

    # 3. Mixed-metre 4/4 (bar 0) -> 6/8 (bar 1) exact cumulative quarter positions + pickup non-downbeat
    beats_mm = [0.0, 0.5, 1.0, 1.5, 2.0, 2.75, 3.5]  # 4 beats of 4/4 (qpb=1.0), then 2 beats of 6/8 (qpb=1.5)
    grid_mm = BeatGridV2(
        beats_sec=beats_mm,
        downbeat_indices=[0, 4],
        metre_segments=[
            MetreSegment(0, 1, 2, 0, 1.0),  # bar 0: 4/4 (4 beats -> q=0,1,2,3)
            MetreSegment(1, 2, 3, 3, 1.5),  # bar 1: 6/8 (2 dotted beats -> q=4.0, 5.5)
        ],
    )
    sr_mm = quantize_notes_for_critic(
        [NoteEvent(0.0, 0.4, 60, 80, "a"), NoteEvent(2.0, 2.6, 67, 80, "b")],
        [],
        grid_mm,
    )
    feats_mm = extract_renderer_inputs_from_score_result(sr_mm)
    assert abs(float(feats_mm["beat_qs"][4]) - 4.0) < 1e-6, f"Bar 1 should start at q=4.0, got {feats_mm['beat_qs']}"
    assert abs(float(feats_mm["beat_qs"][5]) - 5.5) < 1e-6, f"Beat 5 (6/8) should be at q=5.5, got {feats_mm['beat_qs']}"

    # Pickup bar note (beat 0 when first downbeat is beat 1) must NOT receive is_downbeat=1.0
    grid_pk = BeatGridV2(
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        downbeat_indices=[1, 5],
        metre_segments=[MetreSegment(0, 2, 2, 0, 1.0)],
    )
    sr_pk = quantize_notes_for_critic([NoteEvent(0.0, 0.4, 64, 70, "pk0"), NoteEvent(0.5, 0.9, 60, 85, "db1")], [], grid_pk)
    feats_pk = extract_renderer_inputs_from_score_result(sr_pk)
    assert feats_pk["note_feats"][0, 26] == 0.0, "Pickup note must NOT be flagged as downbeat!"
    assert feats_pk["note_feats"][1, 26] == 1.0, "First downbeat note MUST be flagged as downbeat!"

    # 4. Deleting notes cannot improve performance likelihood (recall penalty beats 1-note cherry-pick)
    orig_notes, orig_pedals, sr_clean, _, _, _, _, _ = _build_clean_performance_and_candidates(num_bars=4)
    rend = ExpressiveRendererNNX(
        ExpressiveRendererConfig(
            max_notes=64, max_beats=32, d_model=32, num_heads=4, num_note_layers=1, num_beat_layers=1, ffn_mult=2, dropout_rate=0.0
        ),
        rngs=nnx.Rngs(99),
    )
    sr_deleted = ScoreResult(
        sr_clean.beat_grid, 0, "major", sr_clean.notes[:1], sr_clean.pedal_lines, metadata=dict(sr_clean.metadata)
    )
    lp_full = score_performance_likelihood(rend, sr_clean, orig_notes, orig_pedals, marginalize_steadiness=False)
    lp_del = score_performance_likelihood(rend, sr_deleted, orig_notes, orig_pedals, marginalize_steadiness=False)
    assert float(lp_del["match_rate"]) < 0.1
    assert float(lp_full["log_p_total"]) > float(lp_del["log_p_total"]) + 5.0, (
        f"Deleting notes must strictly lower log_p_total: full={lp_full['log_p_total']:.2f}, del={lp_del['log_p_total']:.2f}"
    )

    # 5. NaN candidate sinks below finite candidates during reranking
    sr_nan = ScoreResult(
        BeatGrid([float("nan"), 1.0], [float("nan")], [0], TimeSignature(4, 4)),
        0, "major", sr_clean.notes, [], metadata=dict(sr_clean.metadata),
    )
    prior = ScorePriorNNX(
        ScorePriorConfig(window_notes=64, d_model=32, num_heads=4, num_layers=1, ffn_mult=2, dropout_rate=0.0),
        rngs=nnx.Rngs(98),
    )
    rr_nan = rerank_candidates_with_cycle_critic(orig_notes, orig_pedals, [sr_nan, sr_clean], renderer=rend, score_prior=prior)
    assert rr_nan.best_index == 1 and math.isfinite(rr_nan.diagnostics[0].total_score)


"""Bayes Cycle Critic (`log p(MIDI_orig | S) + alpha * log p_score(S)`) for Analysis-by-Synthesis.

Implements BOTH:
  1. Inference-time Top-K Candidate Reranker (`BayesCycleCritic.rerank_candidates` /
     `rerank_candidates_with_cycle_critic`):
     Scores `K` competing `BeatGridV2` / `ScoreResult` hypotheses (tempo octaves, bar phases,
     `3/4` vs `6/8`, `2/2` vs `4/4`) under the exact generative Bayes posterior:

         score(S | MIDI_orig) =
             perf_weight  * log p_perf(MIDI_orig | S)
           + alpha_prior  * log p_score(S)
           + actor_weight * actor_score(S)
           + metrical_consistency_weight * log_p_metrical_consistency(S, MIDI_orig)

  2. Offline Best-of-N / Rejection-Sampling Self-Training Generator
     (`generate_critic_pseudo_labels`):
     Runs an Actor to propose `K` candidate scores on unlabeled concert MIDI/audio, evaluates all
     `K` with the Bayes Cycle Critic, filters strictly by `top1 - top2 > margin` + absolute quality
     gates, and writes high-confidence gzipped JSONL pseudo-label shards for Actor self-training.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...quantize import simplify_pedals
from ...types import BeatGrid, NoteEvent, PedalInterval, QuantizedNote, ScoreResult, TimeSignature
from ..beatgrid_v2 import BeatGridV2
from ..synth import _TS_IBI_PRIOR
from .expressive_renderer_nnx import (
    ExpressiveRendererNNX,
    PerformanceStyle,
    score_performance_likelihood,
)
from .score_prior_nnx import ScorePriorNNX, score_log_prob


# ---------------------------------------------------------------------------
# Fast Deterministic Quantizer Fallback (for reranking raw BeatGridV2 candidates)
# ---------------------------------------------------------------------------
def quantize_notes_for_critic(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    title: str = "",
    composer: str = "",
) -> ScoreResult:
    """Snap `(notes, pedals)` onto a candidate `BeatGridV2` when full Model 2 decoding is not supplied."""
    qnotes: List[QuantizedNote] = []
    if notes and grid.beats_sec:
        sorted_notes = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        for idx, nt in enumerate(sorted_notes):
            b_on = grid.sec_to_beat(nt.onset_sec)
            b_off = grid.sec_to_beat(max(nt.onset_sec + 0.03, nt.offset_sec))
            # Snap beat onset to nearest 1/4 beat (16th-note grid) for clean structural comparison
            b_on_q = round(b_on * 4.0) / 4.0
            b_dur_q = max(0.25, round(max(0.125, b_off - b_on) * 4.0) / 4.0)

            measure, bib, seg = grid.beat_to_bar_and_beat(b_on_q)
            on_quarter = grid.beat_to_quarter(b_on_q)
            # Use exact piecewise-linear cumulative quarter span so notes crossing beat-unit changes stay exact
            dur_quarter = max(0.0625, grid.beat_to_quarter(b_on_q + b_dur_q) - on_quarter)
            staff = 1 if nt.pitch >= 60 else 2

            qnotes.append(
                QuantizedNote(
                    note_id=nt.note_id or f"n{idx}",
                    pitch=int(nt.pitch),
                    onset_sec=float(nt.onset_sec),
                    offset_sec=float(nt.offset_sec),
                    velocity=int(nt.velocity),
                    onset_beat=float(b_on_q),
                    duration_beat=float(b_dur_q),
                    onset_quarter=float(on_quarter),
                    duration_quarter=float(dur_quarter),
                    measure=int(measure),
                    beat_in_measure=float(bib),
                    subdivision=4,
                    staff=staff,
                    voice=1,
                )
            )

    legacy_grid = grid.to_legacy_beat_grid()
    pedal_lines = simplify_pedals(pedals, grid) if pedals and grid.beats_sec else []
    metre_qpb_segments = [
        (int(seg.start_bar), int(seg.end_bar), float(seg.quarters_per_beat))
        for seg in grid.metre_segments
    ]
    return ScoreResult(
        beat_grid=legacy_grid,
        key_fifths=0,
        key_mode="major",
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=title,
        composer=composer,
        metadata={
            "critic_fast_quant": True,
            "num_segments": len(grid.metre_segments),
            "metre_segments": grid.measure_time_signatures(),
            "metre_qpb_segments": metre_qpb_segments,
            "pickup_quarters": float(grid.beat_to_quarter(float(grid.pickup_beats))) if grid.beats_sec else 0.0,
        },
    )


# ---------------------------------------------------------------------------
# Calibrated Metrical & Tempo-Density Consistency Helper
# ---------------------------------------------------------------------------
def compute_metrical_consistency_logp(
    score_result: ScoreResult,
    orig_notes: Sequence[NoteEvent],
) -> float:
    """Lightweight physically-grounded metrical & tempo-density consistency score.

    Checks three invariant musical regularities that hold across piano repertoire:
      1. TS + note-density conditioned base-IBI log-normal plausibility (flags 2x / 0.5x octave errors).
      2. Downbeat vs non-downbeat velocity / bass-anchor alignment (flags bar-phase shifts).
      3. Beat-subdivision quantization residual `|onset_beat_perf - onset_beat_quant|`.
    """
    grid = score_result.beat_grid
    if grid is None or len(grid.beats_sec) < 2 or not score_result.notes:
        return -5.0

    ibis = np.clip(np.diff(np.asarray(grid.beats_sec, dtype=np.float64)), 0.08, 4.0)
    med_ibi = float(np.median(ibis))
    ts = grid.time_signature
    mu_ibi, sigma_ibi = _TS_IBI_PRIOR.get((ts.numerator, ts.denominator), (0.60, 0.36))

    # Adjust expected median IBI by score onset density (matches synth.sample_ts_conditioned_base_ibi)
    uniq_q = len({round(qn.onset_quarter * 24.0) for qn in score_result.notes})
    onsets_per_beat = float(uniq_q) / float(max(1, len(grid.beats_sec)))
    if onsets_per_beat > 0.0:
        dens_shift = 0.18 * max(-1.2, min(1.6, math.log2(max(0.5, onsets_per_beat) / 2.5)))
        mu_ibi = mu_ibi * (2.0 ** dens_shift)

    z_tempo = (math.log(max(0.08, med_ibi)) - math.log(max(0.16, mu_ibi))) / max(0.15, sigma_ibi)
    lp_tempo = -0.5 * (z_tempo ** 2)

    # Downbeat metrical accent & bass anchor check (comparing downbeat notes vs weak-beat notes)
    db_vels: List[float] = []
    non_db_vels: List[float] = []
    db_low_count = 0
    non_db_low_count = 0
    db_n = 0
    non_db_n = 0
    for qn in score_result.notes:
        is_db = abs(float(qn.beat_in_measure)) < 0.05
        if is_db:
            db_vels.append(float(qn.velocity))
            db_n += 1
            if qn.pitch < 55:
                db_low_count += 1
        else:
            non_db_vels.append(float(qn.velocity))
            non_db_n += 1
            if qn.pitch < 55:
                non_db_low_count += 1

    lp_accent = 0.0
    if db_vels and non_db_vels:
        vel_diff = (float(np.mean(db_vels)) - float(np.mean(non_db_vels))) / 15.0
        lp_accent += float(np.clip(vel_diff, -1.5, 1.5)) * 0.5
        bass_diff = (db_low_count / max(1, db_n)) - (non_db_low_count / max(1, non_db_n))
        lp_accent += float(np.clip(bass_diff, -0.5, 0.5)) * 1.0

    # Quantization timing residual between quantized beat coordinate & actual performance onset
    residuals: List[float] = []
    if orig_notes:
        for qn in score_result.notes:
            b_perf = grid.sec_to_beat(qn.onset_sec)
            residuals.append(min(1.0, abs(b_perf - qn.onset_beat)))
    lp_resid = -2.0 * float(np.mean(residuals)) if residuals else 0.0

    return float(lp_tempo + lp_accent + lp_resid)


# ---------------------------------------------------------------------------
# Cycle Critic Config & Diagnostics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CycleCriticConfig:
    """Weights and evaluation settings for the Bayes Cycle Critic."""

    perf_weight: float = 1.00
    alpha_score_prior: float = 0.65
    actor_weight: float = 0.00
    engraving_penalty_weight: float = 0.50
    metrical_consistency_weight: float = 0.35
    marginalize_steadiness: bool = True
    batch_size: int = 8


@dataclass(frozen=True)
class CandidateCriticDiagnostic:
    """Full transparent scoring breakdown for one candidate hypothesis."""

    rank: int
    candidate_index: int
    hypothesis_kind: str
    time_signature: str
    tempo_bpm_median: float
    num_beats: int
    num_notes: int
    log_p_perf: float
    log_p_score: float
    actor_score: float
    metrical_consistency: float
    total_score: float
    perf_breakdown: Dict[str, float]
    score_engraving_stats: Dict[str, float]
    best_steadiness_bucket: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RerankCriticResult:
    """Output of `BayesCycleCritic.rerank_candidates`."""

    best_index: int
    best_score_result: ScoreResult
    best_grid: Optional[BeatGridV2]
    margin_top1_top2: float
    diagnostics: List[CandidateCriticDiagnostic]


class BayesCycleCritic:
    """Analysis-by-Synthesis Bayes Critic scoring `log p(MIDI_orig | S) + alpha * log p_score(S)`."""

    def __init__(
        self,
        renderer: Optional[ExpressiveRendererNNX] = None,
        score_prior: Optional[ScorePriorNNX] = None,
        config: CycleCriticConfig = CycleCriticConfig(),
    ) -> None:
        if renderer is None and score_prior is None:
            raise ValueError("BayesCycleCritic requires at least one of `renderer` or `score_prior`.")
        self.renderer = renderer
        self.score_prior = score_prior
        self.config = config

    def score_candidate(
        self,
        score_result: ScoreResult,
        orig_notes: Sequence[NoteEvent],
        orig_pedals: Sequence[PedalInterval],
        *,
        actor_score: float = 0.0,
        style: Optional[Union[str, PerformanceStyle]] = None,
    ) -> Dict[str, Any]:
        """Compute full Bayes Cycle Critic score breakdown for a single `ScoreResult`."""
        cfg = self.config

        if self.renderer is not None:
            perf_out = score_performance_likelihood(
                self.renderer,
                score_result,
                orig_notes,
                orig_pedals,
                style=style,
                marginalize_steadiness=cfg.marginalize_steadiness,
                batch_size=cfg.batch_size,
            )
            log_p_perf = float(perf_out["log_p_total"])
            best_bucket = str(perf_out.get("best_steadiness_bucket", "neutral"))
            perf_breakdown = {
                k: float(v)
                for k, v in perf_out.items()
                if isinstance(v, (int, float))
            }
        else:
            log_p_perf = 0.0
            best_bucket = "neutral"
            perf_breakdown = {}

        if self.score_prior is not None:
            prior_out = score_log_prob(
                self.score_prior,
                score_result,
                batch_size=cfg.batch_size,
                engraving_penalty_weight=cfg.engraving_penalty_weight,
            )
            log_p_score = float(prior_out["mean_log_p_per_note"])
            engraving_stats = dict(prior_out["engraving_stats"])  # type: ignore[arg-type]
        else:
            log_p_score = 0.0
            engraving_stats = {}

        met_cons = (
            compute_metrical_consistency_logp(score_result, orig_notes)
            if cfg.metrical_consistency_weight > 0.0
            else 0.0
        )

        total_score = (
            cfg.perf_weight * log_p_perf
            + cfg.alpha_score_prior * log_p_score
            + cfg.actor_weight * float(actor_score)
            + cfg.metrical_consistency_weight * met_cons
        )
        return {
            "total_score": float(total_score),
            "log_p_perf": float(log_p_perf),
            "log_p_score": float(log_p_score),
            "actor_score": float(actor_score),
            "metrical_consistency": float(met_cons),
            "perf_breakdown": perf_breakdown,
            "score_engraving_stats": engraving_stats,
            "best_steadiness_bucket": best_bucket,
        }

    def rerank_candidates(
        self,
        orig_notes: Sequence[NoteEvent],
        orig_pedals: Sequence[PedalInterval],
        candidates: Sequence[Union[ScoreResult, BeatGridV2, Tuple[BeatGridV2, ScoreResult]]],
        *,
        actor_scores: Optional[Sequence[float]] = None,
        hypothesis_kinds: Optional[Sequence[str]] = None,
        decode_fn: Optional[Callable[[Sequence[NoteEvent], Sequence[PedalInterval], BeatGridV2], ScoreResult]] = None,
    ) -> RerankCriticResult:
        """Rerank `K` candidate `ScoreResult` or `BeatGridV2` hypotheses with the Bayes Cycle Critic."""
        n_cands = len(candidates)
        if n_cands == 0:
            raise ValueError("candidates must be non-empty")
        if actor_scores is not None and len(actor_scores) != n_cands:
            raise ValueError(f"actor_scores length ({len(actor_scores)}) != candidates length ({n_cands})")

        resolved_scores: List[ScoreResult] = []
        resolved_grids: List[Optional[BeatGridV2]] = []
        resolved_kinds: List[str] = []

        for ci, cand in enumerate(candidates):
            if isinstance(cand, ScoreResult):
                sr = cand
                g = None
                default_kind = str(cand.metadata.get("hypothesis_kind", f"cand_{ci}")) if isinstance(cand.metadata, dict) else f"cand_{ci}"
            elif isinstance(cand, BeatGridV2):
                g = cand
                sr = decode_fn(orig_notes, orig_pedals, g) if decode_fn is not None else quantize_notes_for_critic(orig_notes, orig_pedals, g)
                default_kind = str(g.debug.get("hypothesis_kind", f"cand_{ci}"))
            elif isinstance(cand, tuple) and len(cand) == 2 and isinstance(cand[0], BeatGridV2) and isinstance(cand[1], ScoreResult):
                g, sr = cand
                default_kind = str(g.debug.get("hypothesis_kind", f"cand_{ci}"))
            else:
                raise TypeError(f"Unsupported candidate type at index {ci}: {type(cand)!r}")

            resolved_scores.append(sr)
            resolved_grids.append(g)
            resolved_kinds.append(hypothesis_kinds[ci] if hypothesis_kinds is not None else default_kind)

        scored_entries: List[Tuple[float, int, CandidateCriticDiagnostic]] = []
        for ci, sr in enumerate(resolved_scores):
            a_sc = float(actor_scores[ci]) if actor_scores is not None else 0.0
            res = self.score_candidate(sr, orig_notes, orig_pedals, actor_score=a_sc)
            bg = sr.beat_grid
            ts_lbl = bg.time_signature.label if bg is not None else "4/4"
            bpm = float(bg.tempo_bpm_median) if bg is not None else 120.0
            n_b = len(bg.beats_sec) if bg is not None else 0
            diag = CandidateCriticDiagnostic(
                rank=0,
                candidate_index=ci,
                hypothesis_kind=resolved_kinds[ci],
                time_signature=ts_lbl,
                tempo_bpm_median=bpm,
                num_beats=n_b,
                num_notes=len(sr.notes),
                log_p_perf=res["log_p_perf"],
                log_p_score=res["log_p_score"],
                actor_score=res["actor_score"],
                metrical_consistency=res["metrical_consistency"],
                total_score=res["total_score"],
                perf_breakdown=res["perf_breakdown"],
                score_engraving_stats=res["score_engraving_stats"],
                best_steadiness_bucket=res["best_steadiness_bucket"],
            )
            scored_entries.append((diag.total_score, ci, diag))

        # Sort strictly finite scores best-first; non-finite (NaN/inf) candidates sink to the bottom!
        scored_entries.sort(
            key=lambda item: (
                0 if math.isfinite(item[0]) else 1,
                -item[0] if math.isfinite(item[0]) else 0.0,
                item[1],
            )
        )
        ranked: List[CandidateCriticDiagnostic] = []
        for rank_i, (_tot, _ci, d) in enumerate(scored_entries, start=1):
            ranked.append(
                CandidateCriticDiagnostic(
                    rank=rank_i,
                    candidate_index=d.candidate_index,
                    hypothesis_kind=d.hypothesis_kind,
                    time_signature=d.time_signature,
                    tempo_bpm_median=d.tempo_bpm_median,
                    num_beats=d.num_beats,
                    num_notes=d.num_notes,
                    log_p_perf=d.log_p_perf,
                    log_p_score=d.log_p_score,
                    actor_score=d.actor_score,
                    metrical_consistency=d.metrical_consistency,
                    total_score=d.total_score,
                    perf_breakdown=d.perf_breakdown,
                    score_engraving_stats=d.score_engraving_stats,
                    best_steadiness_bucket=d.best_steadiness_bucket,
                )
            )

        best_idx = ranked[0].candidate_index
        if len(ranked) >= 2:
            s0, s1 = ranked[0].total_score, ranked[1].total_score
            if math.isfinite(s0) and math.isfinite(s1):
                margin = float(s0 - s1)
            elif math.isfinite(s0) and not math.isfinite(s1):
                margin = float("inf")
            else:
                margin = float("nan")
        else:
            margin = 0.0 if math.isfinite(ranked[0].total_score) else float("nan")
        return RerankCriticResult(
            best_index=best_idx,
            best_score_result=resolved_scores[best_idx],
            best_grid=resolved_grids[best_idx],
            margin_top1_top2=margin,
            diagnostics=ranked,
        )


def rerank_candidates_with_cycle_critic(
    orig_notes: Sequence[NoteEvent],
    orig_pedals: Sequence[PedalInterval],
    candidates: Sequence[Union[ScoreResult, BeatGridV2, Tuple[BeatGridV2, ScoreResult]]],
    *,
    renderer: Optional[ExpressiveRendererNNX] = None,
    score_prior: Optional[ScorePriorNNX] = None,
    config: CycleCriticConfig = CycleCriticConfig(),
    actor_scores: Optional[Sequence[float]] = None,
    hypothesis_kinds: Optional[Sequence[str]] = None,
    decode_fn: Optional[Callable[[Sequence[NoteEvent], Sequence[PedalInterval], BeatGridV2], ScoreResult]] = None,
) -> RerankCriticResult:
    """Functional convenience wrapper around `BayesCycleCritic.rerank_candidates`."""
    critic = BayesCycleCritic(renderer=renderer, score_prior=score_prior, config=config)
    return critic.rerank_candidates(
        orig_notes,
        orig_pedals,
        candidates,
        actor_scores=actor_scores,
        hypothesis_kinds=hypothesis_kinds,
        decode_fn=decode_fn,
    )


# ---------------------------------------------------------------------------
# Offline Best-of-N / Rejection-Sampling Self-Training Pseudo-Label Generator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PseudoLabelConfig:
    """Filtering and sharding parameters for Best-of-N rejection-sampling self-training."""

    min_margin: float = 0.25             # Required critic margin (top1 - top2) when K >= 2
    min_total_score: float = -18.0       # Absolute floor on top-1 total Bayes critic score
    min_score_prior_logp: float = -15.0  # Absolute floor on symbolic prior mean_log_p_per_note
    min_match_rate: float = 0.80         # Minimum recall of orig_notes when renderer is active
    max_barline_cross_rate: float = 0.30
    max_irregular_subdiv_rate: float = 0.20
    shard_size: int = 250


def _serialize_pseudo_label_record(
    piece_id: str,
    orig_notes: Sequence[NoteEvent],
    orig_pedals: Sequence[PedalInterval],
    res: RerankCriticResult,
    *,
    canonical_work_id: str = "",
    source_tag: str = "unlabeled_concert",
) -> Dict[str, Any]:
    """Serialize one accepted high-confidence pseudo-label into a compact JSON-friendly record."""
    top1 = res.diagnostics[0]
    sr = res.best_score_result
    bg: Optional[BeatGrid] = sr.beat_grid
    meta = sr.metadata if isinstance(sr.metadata, dict) else {}
    meta_segs = meta.get("metre_segments")
    meta_qpbs = meta.get("metre_qpb_segments")
    ser_segs: List[List[Any]] = []
    if isinstance(meta_segs, list):
        for sb, eb, ts in meta_segs:
            ts_lbl = ts.label if isinstance(ts, TimeSignature) else str(ts)
            ser_segs.append([int(sb), int(eb), ts_lbl])
    ser_qpbs: List[List[Any]] = []
    if isinstance(meta_qpbs, list):
        for sb, eb, qv in meta_qpbs:
            ser_qpbs.append([int(sb), int(eb), round(float(qv), 5)])

    return {
        "schema_version": 2,
        "piece_id": piece_id,
        "canonical_work_id": canonical_work_id,
        "source_tag": source_tag,
        "critic_total_score": round(float(top1.total_score), 5),
        "critic_margin": round(float(res.margin_top1_top2), 5) if math.isfinite(res.margin_top1_top2) else None,
        "log_p_perf": round(float(top1.log_p_perf), 5),
        "log_p_score": round(float(top1.log_p_score), 5),
        "best_steadiness_bucket": top1.best_steadiness_bucket,
        "num_candidates": len(res.diagnostics),
        "selected_hypothesis": top1.hypothesis_kind,
        "time_signature": top1.time_signature,
        "tempo_bpm_median": round(float(top1.tempo_bpm_median), 3),
        "pickup_beats": int(bg.pickup_beats) if bg is not None else 0,
        "beats_sec": [round(float(t), 5) for t in (bg.beats_sec if bg is not None else [])],
        "downbeat_indices": [int(i) for i in (bg.downbeat_indices if bg is not None else [])],
        "metre_segments": ser_segs,
        "metre_qpb_segments": ser_qpbs,
        "perf_notes": [
            [round(float(n.onset_sec), 5), round(float(n.offset_sec), 5), int(n.pitch), int(n.velocity), n.note_id]
            for n in orig_notes
        ],
        "pedals": [
            [round(float(p.onset_sec), 5), round(float(p.offset_sec), 5), round(float(p.value), 3)]
            for p in orig_pedals
        ],
        "score_notes": [
            [
                round(float(qn.onset_quarter), 5),
                round(float(qn.duration_quarter), 5),
                int(qn.pitch),
                int(qn.staff),
                int(qn.voice),
                int(qn.measure),
                round(float(qn.beat_in_measure), 5),
                qn.note_id,
            ]
            for qn in sr.notes
        ],
    }


def generate_critic_pseudo_labels(
    items: Sequence[Union[Tuple[str, Sequence[NoteEvent], Sequence[PedalInterval]], Dict[str, Any]]],
    actor_propose_fn: Callable[
        [Sequence[NoteEvent], Sequence[PedalInterval]],
        Sequence[Union[ScoreResult, BeatGridV2, Tuple[BeatGridV2, ScoreResult]]],
    ],
    critic: BayesCycleCritic,
    output_dir: Path,
    *,
    config: PseudoLabelConfig = PseudoLabelConfig(),
    decode_fn: Optional[Callable[[Sequence[NoteEvent], Sequence[PedalInterval], BeatGridV2], ScoreResult]] = None,
    protected_works: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run offline Best-of-N / Rejection-Sampling self-training pseudo-label generation.

    For every unlabeled concert performance in `items`:
      1. Proposes `K` candidate score hypotheses via `actor_propose_fn(notes, pedals)`.
      2. Scores all `K` with `critic.rerank_candidates(...)`.
      3. Accepts ONLY if `top1 - top2 >= config.min_margin` (for `K >= 2`) AND absolute critic /
         engraving quality gates pass!
      4. Streams accepted pseudo-labels into gzipped JSONL shards + `pseudo_labels_manifest.json`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protected_set = {str(w).strip().lower() for w in (protected_works or ())}

    accepted_buffer: List[Dict[str, Any]] = []
    shard_paths: List[str] = []
    shard_idx = 0

    def _flush_shard() -> None:
        nonlocal shard_idx
        if not accepted_buffer:
            return
        sp = output_dir / f"pseudo_labels_{shard_idx:04d}.jsonl.gz"
        with gzip.open(sp, "wt", encoding="utf-8") as f:
            for rec in accepted_buffer:
                f.write(json.dumps(rec) + "\n")
        shard_paths.append(sp.name)
        shard_idx += 1
        accepted_buffer.clear()

    total_pieces = 0
    accepted = 0
    rejected_protected = 0
    rejected_no_cands = 0
    rejected_low_margin = 0
    rejected_low_quality = 0
    accepted_margins: List[float] = []
    accepted_scores: List[float] = []

    for item in items:
        if isinstance(item, dict):
            piece_id = str(item["piece_id"])
            orig_notes = item["notes"]
            orig_pedals = item.get("pedals", [])
            wid = str(item.get("canonical_work_id", "")).strip().lower()
            source_tag = str(item.get("source_tag", "unlabeled_concert"))
        else:
            piece_id, orig_notes, orig_pedals = item
            wid = ""
            source_tag = "unlabeled_concert"

        total_pieces += 1
        # Fail closed: when a protected-work denylist is active, missing or protected work IDs are rejected!
        if protected_set and ((not wid) or (wid in protected_set)):
            rejected_protected += 1
            continue

        cands = list(actor_propose_fn(orig_notes, orig_pedals))
        if not cands:
            rejected_no_cands += 1
            continue

        rr = critic.rerank_candidates(orig_notes, orig_pedals, cands, decode_fn=decode_fn)
        top1 = rr.diagnostics[0]

        # 0. Strict finite-score & non-empty candidate check (prevents NaN bypass!)
        scores_finite = (
            math.isfinite(top1.total_score)
            and math.isfinite(top1.log_p_perf)
            and math.isfinite(top1.log_p_score)
            and (top1.num_notes > 0)
        )
        if not scores_finite:
            rejected_low_quality += 1
            continue

        # 1. Margin gate (when K >= 2): use positive `>=` so NaN always fails!
        if len(rr.diagnostics) >= 2 and not (rr.margin_top1_top2 >= config.min_margin):
            rejected_low_margin += 1
            continue

        # 2. Absolute critic + note coverage + engraving quality gates (all fail-closed on NaN)
        eng = top1.score_engraving_stats
        bar_cross = float(eng.get("barline_cross_rate", 0.0))
        irreg_sub = float(eng.get("irregular_subdiv_rate", 0.0))
        match_rate = float(top1.perf_breakdown.get("match_rate", 1.0)) if critic.renderer is not None else 1.0
        passes_quality = (
            (top1.total_score >= config.min_total_score)
            and (critic.score_prior is None or (top1.log_p_score >= config.min_score_prior_logp))
            and (match_rate >= config.min_match_rate)
            and (bar_cross <= config.max_barline_cross_rate)
            and (irreg_sub <= config.max_irregular_subdiv_rate)
        )
        if not passes_quality:
            rejected_low_quality += 1
            continue

        rec = _serialize_pseudo_label_record(
            piece_id=piece_id,
            orig_notes=orig_notes,
            orig_pedals=orig_pedals,
            res=rr,
            canonical_work_id=wid,
            source_tag=source_tag,
        )
        accepted_buffer.append(rec)
        accepted += 1
        if math.isfinite(rr.margin_top1_top2):
            accepted_margins.append(float(rr.margin_top1_top2))
        accepted_scores.append(float(top1.total_score))

        if len(accepted_buffer) >= max(1, int(config.shard_size)):
            _flush_shard()

    _flush_shard()

    summary: Dict[str, Any] = {
        "schema_version": 1,
        "total_pieces": total_pieces,
        "accepted": accepted,
        "accept_rate": float(accepted) / float(max(1, total_pieces)),
        "rejected_protected": rejected_protected,
        "rejected_no_cands": rejected_no_cands,
        "rejected_low_margin": rejected_low_margin,
        "rejected_low_quality": rejected_low_quality,
        "mean_margin": float(np.mean(accepted_margins)) if accepted_margins else 0.0,
        "mean_total_score": float(np.mean(accepted_scores)) if accepted_scores else 0.0,
        "config": asdict(config),
        "shards": shard_paths,
    }
    (output_dir / "pseudo_labels_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_critic_pseudo_label_shards(shard_dir: Path) -> List[Dict[str, Any]]:
    """Read all serialized pseudo-label records back from `shard_dir`."""
    shard_dir = Path(shard_dir)
    manifest_p = shard_dir / "pseudo_labels_manifest.json"
    if manifest_p.is_file():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        paths = [shard_dir / name for name in m.get("shards", [])]
    else:
        paths = sorted(shard_dir.glob("pseudo_labels_*.jsonl.gz"))
    out: List[Dict[str, Any]] = []
    for sp in paths:
        if not sp.is_file():
            continue
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                out.append(json.loads(line))
    return out

"""Closed-loop Top-K BeatGridV2 hypothesis reranker using Model 2 score-consistency & parsimony.

Evaluates up to `K` diverse candidate `BeatGridV2` hypotheses (from `reconcile_beats_topk`) on up
to 2 representative 512-note windows (beginning + middle, batched into a single forward pass when
using `make_model2_scorer_fn` for <25 ms latency) and selects the grid maximizing:

    total_score =
        dp_weight * dp_score_norm
      + beat_metre_weight * beat_metre_score
      - onset_nll_weight * mean_onset_nll
      - fallback_weight * fallback_rate
      - extreme_subdiv_weight * extreme_subdiv_rate
      - scale_mismatch_weight * (-log p_scale(1x))

Also provides:
  - `beat_sequence_key(beats_sec)`: collision-free blake2b cache key over the quantized full beat sequence.
  - `compute_beat_metre_candidate_score(grid, bm_preds)`: actual-metre & 1x-octave BeatMetre scorer.
  - `select_best_written_scale_sibling(...)`: zero-DP-cost `K=1` same-beat written-scale selector
    (`2/2` vs `2/4`, `3/8` vs `3/4`, `12/16` vs `12/8`) using a single batched Model 2 Pass-1 call.
"""

from __future__ import annotations

import functools
import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from scorer import _native

from ..types import NoteEvent, PedalInterval
from .beatgrid_v2 import BeatGridV2
from .features import encode_note_window_features
from .reconciler import _grid_from_native
from .vocab import (
    M1_STRIDE,
    M2_WINDOW_NOTES,
    WRITTEN_TS_NAMES,
    nearest_onset_class,
)

ScaleProbsType = Optional[Union[Sequence[float], np.ndarray, Dict[str, float]]]
Model2ScoreTuple = Tuple[float, float, float, ScaleProbsType]
Model2ScorerFn = Callable[[Sequence[NoteEvent], Sequence[PedalInterval], BeatGridV2], Model2ScoreTuple]


@dataclass(frozen=True)
class RerankConfig:
    """Calibrated weights and windowing settings for closed-loop Model 2 hypothesis reranking."""

    dp_weight: float = 1.00
    beat_metre_weight: float = 1.00
    onset_nll_weight: float = 0.35
    fallback_weight: float = 2.00
    extreme_subdiv_weight: float = 1.00
    scale_mismatch_weight: float = 1.50
    written_ts_prior_weight: float = 0.35
    max_windows: int = 2
    window_notes: int = M2_WINDOW_NOTES
    normalize_dp_scores: bool = True
    enable_disputed_windowing: bool = True
    disputed_window_min_notes: int = 48
    disputed_window_weight: float = 0.35


@dataclass(frozen=True)
class CandidateRerankDiagnostic:
    """Transparent per-candidate scoring breakdown for validation and debugging."""

    rank: int
    candidate_index: int
    hypothesis_kind: str
    time_signature: str
    pulse_grouping: str
    tempo_bpm_median: float
    num_beats: int
    num_bars: int
    dp_score_norm: float
    beat_metre_score: float
    mean_onset_nll: float
    fallback_rate: float
    extreme_subdiv_rate: float
    scale_probs: Optional[Tuple[float, float, float]]
    scale_mismatch_penalty: float
    parsimony_penalty: float
    total_score: float
    written_ts_prior: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def beat_sequence_key(beats_sec: Sequence[float]) -> bytes:
    """Collision-free cache key hashing the full 0.1 ms-quantized beat timestamp sequence."""
    return bytes(_native.rhythm_beat_sequence_key(beats_sec))


def compute_beat_metre_candidate_score(
    grid: BeatGridV2,
    bm_preds: Optional[Dict[str, np.ndarray]],
    *,
    written_ts_weight: float = 0.35,
) -> float:
    """Score a candidate `BeatGridV2`'s ACTUAL grouping, written TS, and 1x-octave fit under BeatMetre."""
    return float(
        _native.rhythm_compute_beat_metre_candidate_score(
            grid,
            bm_preds,
            float(written_ts_weight),
        )
    )


def select_representative_note_windows(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    window_notes: int = M2_WINDOW_NOTES,
    max_windows: int = 2,
) -> List[Tuple[List[NoteEvent], List[PedalInterval]]]:
    """Select up to `max_windows` representative `window_notes`-note windows (beginning + middle)."""
    if not notes:
        return [([], [])]
    n_list = list(notes)
    p_list = list(pedals)
    plan = _native.rhythm_select_representative_note_windows_plan(
        n_list,
        p_list,
        int(window_notes),
        int(max_windows),
    )
    return [([n_list[i] for i in ni], [p_list[j] for j in pi]) for ni, pi in plan]


def _detect_disputed_time_span(
    candidate_grids: Sequence[BeatGridV2],
) -> Optional[Tuple[float, float, float]]:
    """Detect the earliest localized beat-disagreement span among same-tempo candidate grids."""
    return _native.rhythm_detect_disputed_time_span(list(candidate_grids))


def select_disputed_note_windows(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    candidate_grids: Sequence[BeatGridV2],
    *,
    window_notes: int = M2_WINDOW_NOTES,
    max_windows: int = 2,
    min_disputed_notes: int = 48,
    disputed_weight: float = 0.35,
) -> Tuple[List[Tuple[List[NoteEvent], List[PedalInterval]]], Optional[List[float]]]:
    """Select up to `max_windows` windows focusing Window 0 on a localized disputed region when needed."""
    if not notes:
        return [([], [])], None
    n_list = list(notes)
    p_list = list(pedals)
    plan, weights = _native.rhythm_select_disputed_note_windows_plan(
        n_list,
        p_list,
        list(candidate_grids),
        int(window_notes),
        int(max_windows),
        int(min_disputed_notes),
        float(disputed_weight),
    )
    windows = [([n_list[i] for i in ni], [p_list[j] for j in pi]) for ni, pi in plan]
    return windows, weights


def _parse_scale_probs(scale_probs: ScaleProbsType) -> Optional[Tuple[float, float, float]]:
    """Normalize `[p_0.5x, p_1x, p_2x]` or dict into a clean 3-tuple summing to 1.0."""
    return _native.rhythm_parse_scale_probs(scale_probs)


def compute_model2_grid_metrics_from_logits(
    onset_logits: np.ndarray,
    valid_mask: np.ndarray,
    snap_onset_classes: np.ndarray,
    *,
    duration_logits: Optional[np.ndarray] = None,
    scale_logits: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, Optional[Tuple[float, float, float]]]:
    """Extract `(mean_onset_nll, fallback_rate, extreme_subdiv_rate, scale_probs)` from Model 2 logits."""
    return _native.rhythm_compute_model2_grid_metrics_from_logits(
        np.asarray(onset_logits),
        np.asarray(valid_mask),
        np.asarray(snap_onset_classes),
        duration_logits=None if duration_logits is None else np.asarray(duration_logits),
        scale_logits=None if scale_logits is None else np.asarray(scale_logits),
    )


def _encode_grid_window_for_model2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    *,
    offset_semantics: float = 0.0,
    window_notes: int = M2_WINDOW_NOTES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode one `(notes, pedals, grid)` window using the shared Model 2 grid-feature extractor."""
    from .m2_decode import extract_note_grid_inputs

    n = min(len(notes), window_notes)
    sub_notes = notes[:n]
    beat_pos, beat_in_bar, local_ibis, grouping_ids, qpbs, confs = extract_note_grid_inputs(
        sub_notes, pedals, grid
    )
    snap_cls = np.zeros((window_notes,), dtype=np.int64)
    for i in range(n):
        bp = float(beat_pos[i])
        snap_cls[i] = nearest_onset_class(bp - round(bp))

    feats, mask = encode_note_window_features(
        sub_notes,
        pedals,
        beat_pos,
        beat_in_bar,
        local_ibis,
        grouping_ids,
        qpbs,
        confs,
        offset_semantics=offset_semantics,
        window_size=window_notes,
    )
    return feats, mask, snap_cls


def _aggregate_candidate_window_metrics(
    win_tuples: Sequence[Model2ScoreTuple],
    note_counts: Sequence[float],
    window_weights: Optional[Sequence[float]],
) -> Model2ScoreTuple:
    """Aggregate per-window Model 2 metrics (`window_weights` for onset/subdiv, `note_counts` for scale)."""
    return _native.rhythm_aggregate_candidate_window_metrics(
        list(win_tuples),
        [float(x) for x in note_counts],
        None if window_weights is None else [float(x) for x in window_weights],
    )


_HOISTED_PASS1_JIT_FN = None
_HOISTED_PASS1_JIT_LOCK = threading.Lock()


def _get_hoisted_pass1_jit():
    """Return a single module-level pure `@jax.jit` Pass-1 forward callable reused across pieces."""
    global _HOISTED_PASS1_JIT_FN
    if _HOISTED_PASS1_JIT_FN is None:
        with _HOISTED_PASS1_JIT_LOCK:
            if _HOISTED_PASS1_JIT_FN is None:
                import jax
                from flax import nnx

                @functools.partial(jax.jit, static_argnums=(0,))
                def _run_p1(gdef, state, x_in, m_in):
                    return nnx.merge(gdef, state)(x_in, m_in, deterministic=True)

                _HOISTED_PASS1_JIT_FN = _run_p1
    return _HOISTED_PASS1_JIT_FN


class BatchedModel2GridScorer:
    """Single-forward-call batched Model 2 scorer for `<25 ms` top-K grid reranking."""

    def __init__(
        self,
        model2: Any,
        *,
        offset_semantics: float = 0.0,
        window_notes: int = M2_WINDOW_NOTES,
    ) -> None:
        self.model2 = model2
        self.offset_semantics = float(offset_semantics)
        self.window_notes = int(window_notes)

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        pedals: Sequence[PedalInterval],
        grid: BeatGridV2,
    ) -> Model2ScoreTuple:
        return self.score_batch([(list(notes), list(pedals))], [grid])[0]

    def score_batch(
        self,
        windows: Sequence[Tuple[Sequence[NoteEvent], Sequence[PedalInterval]]],
        candidate_grids: Sequence[BeatGridV2],
        *,
        window_weights: Optional[Sequence[float]] = None,
    ) -> List[Model2ScoreTuple]:
        """Evaluate all `(candidate_grid, window)` pairs in ONE batched forward call `[B, 512, D]`."""
        import jax.numpy as jnp

        n_cands = len(candidate_grids)
        n_wins = len(windows)
        if n_cands == 0:
            return []
        if n_wins == 0:
            return [(0.0, 0.0, 0.0, None) for _ in range(n_cands)]
        if window_weights is not None and len(window_weights) != n_wins:
            raise ValueError(f"window_weights length ({len(window_weights)}) != windows length ({n_wins})")

        batch_feats: List[np.ndarray] = []
        batch_masks: List[np.ndarray] = []
        batch_snaps: List[np.ndarray] = []
        batch_weights: List[int] = []

        for grid in candidate_grids:
            for w_notes, w_pedals in windows:
                feats, mask, snap = _encode_grid_window_for_model2(
                    w_notes,
                    w_pedals,
                    grid,
                    offset_semantics=self.offset_semantics,
                    window_notes=self.window_notes,
                )
                batch_feats.append(feats)
                batch_masks.append(mask)
                batch_snaps.append(snap)
                batch_weights.append(max(1, min(len(w_notes), self.window_notes)))

        total_b = len(batch_feats)
        p1_mod = getattr(self.model2, "pass1", self.model2)
        try:
            from flax import nnx

            is_nnx = isinstance(p1_mod, nnx.Module)
        except Exception:
            is_nnx = False

        if is_nnx:
            from flax import nnx

            pad_b = 2 if total_b <= 2 else (4 if total_b <= 4 else (8 if total_b <= 8 else ((total_b + 7) // 8) * 8))
            xs_pad = list(batch_feats)
            ms_pad = list(batch_masks)
            while len(xs_pad) < pad_b:
                xs_pad.append(xs_pad[-1])
                ms_pad.append(ms_pad[-1])
            x_b = jnp.asarray(np.stack(xs_pad, axis=0), dtype=jnp.float32)
            m_b = jnp.asarray(np.stack(ms_pad, axis=0), dtype=jnp.float32)
            gdef, state = nnx.split(p1_mod)
            out = _get_hoisted_pass1_jit()(gdef, state, x_b, m_b)
        else:
            x_b = jnp.asarray(np.stack(batch_feats, axis=0), dtype=jnp.float32)
            m_b = jnp.asarray(np.stack(batch_masks, axis=0), dtype=jnp.float32)
            out = p1_mod(x_b, m_b, deterministic=True)

        onset_all = np.asarray(out["onset_logits"])[:total_b]
        dur_all = np.asarray(out["duration_logits"])[:total_b] if "duration_logits" in out else None
        scale_all = np.asarray(out["scale_logits"])[:total_b] if "scale_logits" in out else None

        results: List[Model2ScoreTuple] = []
        idx = 0
        for _ci in range(n_cands):
            win_tuples: List[Model2ScoreTuple] = []
            win_counts: List[float] = []
            for _wi in range(n_wins):
                win_counts.append(float(batch_weights[idx]))
                win_tuples.append(
                    compute_model2_grid_metrics_from_logits(
                        onset_all[idx],
                        batch_masks[idx],
                        batch_snaps[idx],
                        duration_logits=dur_all[idx] if dur_all is not None else None,
                        scale_logits=scale_all[idx] if scale_all is not None else None,
                    )
                )
                idx += 1
            results.append(_aggregate_candidate_window_metrics(win_tuples, win_counts, window_weights))

        return results


def make_model2_scorer_fn(
    model2: Any,
    *,
    offset_semantics: float = 0.0,
    window_notes: int = M2_WINDOW_NOTES,
) -> BatchedModel2GridScorer:
    """Create a batched Model 2 scorer callable compatible with `rerank_beatgrids_with_model2`."""
    return BatchedModel2GridScorer(
        model2,
        offset_semantics=offset_semantics,
        window_notes=window_notes,
    )


def _evaluate_model2_candidates(
    windows: Sequence[Tuple[Sequence[NoteEvent], Sequence[PedalInterval]]],
    candidate_grids: Sequence[BeatGridV2],
    model2_scorer_fn: Model2ScorerFn,
    *,
    window_weights: Optional[Sequence[float]] = None,
) -> List[Model2ScoreTuple]:
    """Run batched or per-window Model 2 scoring across all candidate grids."""
    if window_weights is not None and len(window_weights) != len(windows):
        raise ValueError(f"window_weights length ({len(window_weights)}) != windows length ({len(windows)})")

    has_score_batch = hasattr(model2_scorer_fn, "score_batch") and callable(getattr(model2_scorer_fn, "score_batch"))
    if has_score_batch:
        score_batch_fn = getattr(model2_scorer_fn, "score_batch")
        if window_weights is None:
            return list(score_batch_fn(windows, candidate_grids))
        supports_weights = False
        try:
            import inspect

            supports_weights = "window_weights" in inspect.signature(score_batch_fn).parameters
        except (TypeError, ValueError):
            supports_weights = False
        if supports_weights:
            return list(score_batch_fn(windows, candidate_grids, window_weights=window_weights))

    note_counts = [float(max(1, len(w_notes))) for w_notes, _w_pedals in windows]
    if has_score_batch and window_weights is not None:
        # Custom duck-typed batch scorer without `window_weights` kwarg: score each window in batch, then aggregate.
        per_win = [list(model2_scorer_fn.score_batch([win], candidate_grids)) for win in windows]  # type: ignore[attr-defined]
        return [
            _aggregate_candidate_window_metrics(
                [per_win[wi][ci] for wi in range(len(windows))],
                note_counts,
                window_weights,
            )
            for ci in range(len(candidate_grids))
        ]

    return [
        _aggregate_candidate_window_metrics(
            [model2_scorer_fn(w_notes, w_pedals, grid) for w_notes, w_pedals in windows],
            note_counts,
            window_weights,
        )
        for grid in candidate_grids
    ]


def _resolve_comparable_dp_norms(
    candidate_grids: Sequence[BeatGridV2],
    dp_scores: Optional[Sequence[float]],
    *,
    normalize_dp_scores: bool,
) -> List[float]:
    """Compute length-normalized, directly comparable DP scores across all candidates."""
    return list(
        _native.rhythm_resolve_comparable_dp_norms(
            list(candidate_grids),
            None if dp_scores is None else [float(s) for s in dp_scores],
            bool(normalize_dp_scores),
        )
    )


def _has_finite_scale_evidence(scale_probs: ScaleProbsType) -> bool:
    """Return True iff raw Pass-1 scale probabilities contain finite positive mass."""
    return bool(_native.rhythm_has_finite_scale_evidence(scale_probs))


def _extract_mean_written_ts_log_probs(
    emissions: Optional[Dict[str, np.ndarray]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int, float]:
    """Return `(per_tok_log_probs, piece_mean_log_probs, n_wts_classes, tok_stride, origin_sec)` from Model 1."""
    return _native.rhythm_extract_mean_written_ts_log_probs(emissions)


def _grid_written_ts_log_prior(
    grid: BeatGridV2,
    *,
    m1_wts_lp: Optional[np.ndarray],
    m1_mean_wts_lp: Optional[np.ndarray],
    n_m1_wts: int,
    m1_tok_stride: int = M1_STRIDE,
    m1_origin_sec: float = 0.0,
    bm_preds: Optional[Dict[str, np.ndarray]] = None,
) -> float:
    """Compute per-candidate written-TS mean log-posterior from M1 emissions or BeatMetre preds."""
    return float(
        _native.rhythm_grid_written_ts_log_prior(
            grid,
            m1_wts_lp,
            m1_mean_wts_lp,
            int(n_m1_wts),
            int(m1_tok_stride),
            float(m1_origin_sec),
            bm_preds,
        )
    )


def select_best_written_scale_sibling(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    grid: BeatGridV2,
    model2_scorer_fn: Model2ScorerFn,
    emissions: Optional[Dict[str, np.ndarray]] = None,
    *,
    config: RerankConfig = RerankConfig(),
    min_margin: float = 0.05,
) -> Tuple[BeatGridV2, List[CandidateRerankDiagnostic]]:
    """Select the best compatible same-beat written-scale sibling (`2/2` vs `2/4`, `3/8` vs `3/4`, `12/16` vs `12/8`)."""
    n_list = list(notes)
    p_list = list(pedals)
    orig_hyp_kind = str(grid.debug.get("hypothesis_kind", "primary"))
    sib_cache: List[BeatGridV2] = []

    def _build_sib(raw: tuple) -> BeatGridV2:
        sib = _grid_from_native(raw)
        sib.debug = dict(grid.debug)
        sib.debug["hypothesis_kind"] = orig_hyp_kind  # type: ignore[assignment]
        w_idx = int(sib.metre_segments[0].written_ts_id)
        sib.debug["written_scale_candidate"] = WRITTEN_TS_NAMES[w_idx]  # type: ignore[assignment]
        return sib

    def _eval_cb(win_plan, sib_raw_list):
        windows = [([n_list[i] for i in ni], [p_list[j] for j in pi]) for ni, pi in win_plan]
        sib_grids = [grid if idx == 0 else _build_sib(raw) for idx, raw in enumerate(sib_raw_list)]
        sib_cache.clear()
        sib_cache.extend(sib_grids)
        return _evaluate_model2_candidates(windows, sib_grids, model2_scorer_fn)

    changed, chosen_raw, diag_dicts, dec_tup = _native.rhythm_select_best_written_scale_sibling(
        n_list,
        p_list,
        grid,
        _eval_cb,
        emissions=emissions,
        config=config,
        min_margin=float(min_margin),
    )
    ranked_diags = [CandidateRerankDiagnostic(**d) for d in diag_dicts]
    if changed and chosen_raw is not None and dec_tup is not None:
        best_ci = ranked_diags[0].candidate_index
        chosen = sib_cache[best_ci] if (0 < best_ci < len(sib_cache)) else _build_sib(chosen_raw)
        chosen.debug["written_scale_decision"] = {  # type: ignore[assignment]
            "from": dec_tup[0],
            "to": dec_tup[1],
            "margin": float(dec_tup[2]),
            "original_hypothesis_kind": dec_tup[3],
        }
        return chosen, ranked_diags
    return grid, ranked_diags


def rerank_beatgrids_with_model2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    candidate_grids: Sequence[BeatGridV2],
    model2_scorer_fn: Model2ScorerFn,
    *,
    dp_scores: Optional[Sequence[float]] = None,
    beat_metre_scores: Optional[Sequence[float]] = None,
    beat_metre_preds: Optional[Sequence[Optional[Dict[str, np.ndarray]]]] = None,
    emissions: Optional[Dict[str, np.ndarray]] = None,
    config: RerankConfig = RerankConfig(),
) -> Tuple[BeatGridV2, List[CandidateRerankDiagnostic]]:
    """Rerank top-K `BeatGridV2` hypotheses using comparable DP, BeatMetre, and Model 2 consistency."""
    n_list = list(notes)
    p_list = list(pedals)
    c_list = list(candidate_grids)

    def _eval_cb(win_plan, win_weights):
        windows = [([n_list[i] for i in ni], [p_list[j] for j in pi]) for ni, pi in win_plan]
        return _evaluate_model2_candidates(
            windows,
            c_list,
            model2_scorer_fn,
            window_weights=win_weights,
        )

    best_idx, diag_dicts = _native.rhythm_rerank_beatgrids_with_model2(
        n_list,
        p_list,
        c_list,
        _eval_cb,
        dp_scores=None if dp_scores is None else [float(x) for x in dp_scores],
        beat_metre_scores=(
            None if beat_metre_scores is None else [float(x) for x in beat_metre_scores]
        ),
        beat_metre_preds=beat_metre_preds,
        emissions=emissions,
        config=config,
    )
    ranked_diags = [CandidateRerankDiagnostic(**d) for d in diag_dicts]
    return c_list[best_idx], ranked_diags

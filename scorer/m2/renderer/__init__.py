"""Analysis-by-Synthesis (`Score <-> Expressive MIDI`) package for Midi-to-Score Bet C.

Components:
  - `score_prior_nnx`: Symbolic sheet-music prior LM (`log p_score(S)`, ~4.1M Flax NNX Transformer).
  - `expressive_renderer_nnx`: Structure-conditioned neural expressive performance renderer
    (`Score -> Human MIDI + Pedal`, ~7.1M Flax NNX RoPE Transformer) supporting both realistic
    synthesis (`render_score_to_performance`) and exact likelihood (`score_performance_likelihood`).
  - `cycle_critic`: Bayes Cycle Critic (`log p(MIDI_orig | S) + alpha * log p_score(S)`) for
    inference-time Top-K candidate reranking and offline Best-of-N self-training pseudo-labeling.
"""

from .cycle_critic import (
    BayesCycleCritic,
    CandidateCriticDiagnostic,
    CycleCriticConfig,
    PseudoLabelConfig,
    RerankCriticResult,
    compute_metrical_consistency_logp,
    generate_critic_pseudo_labels,
    load_critic_pseudo_label_shards,
    quantize_notes_for_critic,
    rerank_candidates_with_cycle_critic,
)
from .expressive_renderer_nnx import (
    ExpressiveRendererConfig,
    ExpressiveRendererNNX,
    PerformanceStyle,
    compute_renderer_loss,
    extract_renderer_inputs_from_bars_notes,
    extract_renderer_inputs_from_score_result,
    load_renderer_checkpoint,
    render_score_to_performance,
    save_renderer_checkpoint,
    score_performance_likelihood,
)
from .score_prior_nnx import (
    ScorePriorConfig,
    ScorePriorNNX,
    compute_engraving_diagnostics,
    compute_score_prior_loss,
    extract_score_tokens_from_bars_notes,
    extract_score_tokens_from_score_result,
    load_score_prior_checkpoint,
    save_score_prior_checkpoint,
    score_bars_notes_log_prob,
    score_log_prob,
    score_tokens_log_prob,
)

__all__ = [
    "BayesCycleCritic",
    "CandidateCriticDiagnostic",
    "CycleCriticConfig",
    "ExpressiveRendererConfig",
    "ExpressiveRendererNNX",
    "PerformanceStyle",
    "PseudoLabelConfig",
    "RerankCriticResult",
    "ScorePriorConfig",
    "ScorePriorNNX",
    "compute_engraving_diagnostics",
    "compute_metrical_consistency_logp",
    "compute_renderer_loss",
    "compute_score_prior_loss",
    "extract_renderer_inputs_from_bars_notes",
    "extract_renderer_inputs_from_score_result",
    "extract_score_tokens_from_bars_notes",
    "extract_score_tokens_from_score_result",
    "generate_critic_pseudo_labels",
    "load_critic_pseudo_label_shards",
    "load_renderer_checkpoint",
    "load_score_prior_checkpoint",
    "quantize_notes_for_critic",
    "render_score_to_performance",
    "rerank_candidates_with_cycle_critic",
    "save_renderer_checkpoint",
    "save_score_prior_checkpoint",
    "score_bars_notes_log_prob",
    "score_log_prob",
    "score_performance_likelihood",
    "score_tokens_log_prob",
]

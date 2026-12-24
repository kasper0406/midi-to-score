//! Strongly-typed session contracts, requests, outputs, metadata, and configuration helpers
//! for the resumable production scoring engine.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use score_domain::config::OttavaRuntimeConfig;
use score_domain::events::{NoteEvent, PedalInterval, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::locks::{NotationLock, UserOverrideLock};
use score_domain::score::Score;
use score_domain::vocabulary::{M1_GLOBAL_TOKENS, M2_VOICE_LOOKBACK};
use score_domain::RuntimeConfig;
use score_engraving::{
    ClefSegment, EngravingOptions, EngravingPipelineMetadata, MeasureMapEntry, OttavaConfig,
    RepeatMapPayload,
};
use score_rhythm::{BeatLevelConfidence, CandidateRerankDiagnostic};
use serde::{Deserialize, Serialize};

/// Monotonically increasing identifier binding a yielded [`ModelRequest`] to [`Session::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// Neural artifact invoked during resumable pipeline execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelKind {
    Model1,
    BeatMetre,
    Model2Pass1,
    Model2Pass2,
    Model1Long,
}

impl ModelKind {
    #[inline]
    pub fn contract_key(self) -> &'static str {
        match self {
            Self::Model1 => "model1_beat_tracker",
            Self::BeatMetre => "beat_metre_transformer",
            Self::Model2Pass1 => "model2_pass1",
            Self::Model2Pass2 => "model2_pass2",
            Self::Model1Long => "model1_long_beat_tracker",
        }
    }
}

/// Static-shape batched model inputs requested by [`Session::next`].
/// Large tensor payloads are shared via `Arc<Vec<f32>>` so L-bucket windows are never cloned.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    pub request_id: RequestId,
    pub model_kind: ModelKind,
    pub contract_key: String,
    pub batch_size: usize,
    pub seq_len: usize,
    pub feature_dim: usize,
    pub global_tokens: Option<usize>,
    pub global_dim: Option<usize>,
    pub event_tokens: Option<usize>,
    pub event_dim: Option<usize>,
    pub x: Arc<Vec<f32>>,
    pub valid_mask: Arc<Vec<f32>>,
    pub x_global: Option<Arc<Vec<f32>>>,
    pub global_mask: Option<Arc<Vec<f32>>>,
    pub ev_feats: Option<Arc<Vec<f32>>>,
    pub ev_times: Option<Arc<Vec<f32>>>,
    pub ev_mask: Option<Arc<Vec<f32>>>,
}

/// Flattened float32 model outputs returned by the caller via [`Session::submit`].
#[derive(Debug, Clone, PartialEq)]
pub enum ModelOutputs {
    Model1 {
        event_logits: Vec<f32>,
        ibi_logits: Vec<f32>,
        phase_sc: Vec<f32>,
        subframe: Vec<f32>,
        subbeat_logits: Option<Vec<f32>>,
        grouping_logits: Vec<f32>,
        written_ts_logits: Vec<f32>,
        ts_change_logits: Vec<f32>,
    },
    BeatMetre {
        downbeat_logits: Vec<f32>,
        grouping_logits: Vec<f32>,
        written_ts_logits: Vec<f32>,
        octave_logits: Vec<f32>,
        phase_logits: Option<Vec<f32>>,
    },
    Model2Pass1 {
        onset_logits: Vec<f32>,
        staff_logits: Vec<f32>,
        scale_logits: Vec<f32>,
        hidden: Option<Vec<f32>>,
    },
    Model2Pass2 {
        duration_logits: Vec<f32>,
        voice_logits: Vec<f32>,
        ottava_logits: Option<Vec<f32>>,
    },
}

/// Action yielded by [`Session::next`] to drive the external neural runner loop.
#[derive(Debug, Clone, PartialEq)]
pub enum NextAction {
    RunModel(ModelRequest),
    Done,
    Cancelled,
}

/// Stitched piece-level 50 Hz / 25 Hz Model 1 emissions cached across candidate grids.
#[derive(Debug, Clone, PartialEq)]
pub struct M1EmissionsOwned {
    pub total_frames: usize,
    pub total_tokens: usize,
    pub num_written_ts_classes: usize,
    pub event_logits: Vec<f32>,
    pub event_probs: Vec<f32>,
    pub ibi_probs: Vec<f32>,
    pub ibi_probs_55: Option<Vec<f32>>,
    pub phase_sc: Vec<f32>,
    pub subframe: Vec<f32>,
    pub subbeat_probs: Vec<f32>,
    pub grouping_logits: Vec<f32>,
    pub written_ts_logits: Vec<f32>,
    pub ts_change_probs: Vec<f32>,
    pub timeline_origin_sec: f64,
}

/// Stitched piece-level BeatMetre predictions (`[N_beats, ...]`).
#[derive(Debug, Clone, PartialEq)]
pub struct BeatMetreOutputsOwned {
    pub n_beats: usize,
    pub downbeat_logits: Vec<f32>,
    pub downbeat_probs: Vec<f32>,
    pub grouping_logits: Vec<f32>,
    pub grouping_probs: Vec<f32>,
    pub written_ts_logits: Vec<f32>,
    pub written_ts_probs: Vec<f32>,
    pub octave_logits: Vec<f32>,
    pub octave_probs: Vec<f32>,
    pub phase_logits: Option<Vec<f32>>,
    pub phase_probs: Option<Vec<f32>>,
}

/// Auxiliary score metadata matching Python `ScoreResult.metadata` keys.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScoreMetadata {
    pub model2_decoded: bool,
    pub model2_two_pass: bool,
    pub scale_probs: Option<[f32; 3]>,
    pub num_segments: usize,
    pub metre_segments: Vec<(i32, i32, TimeSignature)>,
    pub metre_qpb_segments: Vec<(i32, i32, f64)>,
    pub pickup_quarters: f64,
    pub bar_start_quarters: Vec<f64>,
    pub key_segments: Vec<(i32, i32, i32, String)>,
    pub tempo_segments: Vec<(i32, i32, f64)>,
    pub note_ottava_probs: Option<HashMap<String, [f64; 3]>>,
    pub explicit_clef_segments: Option<BTreeMap<i32, Vec<ClefSegment>>>,
    pub ottava_config: Option<OttavaRuntimeConfig>,
    pub measure_map: Vec<MeasureMapEntry>,
    pub beat_level_confidence: Option<BeatLevelConfidence>,
    pub repeat_map: Option<RepeatMapPayload>,
    pub trim_offset_sec: f64,
    /// Notation locks with the bar ranges they resolved to (empty when none were given).
    pub notation_locks: Vec<crate::notation_locks::ResolvedNotationLock>,
    /// Per-staff clef-lock bar ranges (0-based half-open, bar 0 = measure 1); `None` without clef locks.
    pub clef_locks: Option<BTreeMap<i32, Vec<ClefSegment>>>,
}

/// Convert authoritative [`OttavaRuntimeConfig`] settings to engraving [`OttavaConfig`].
pub fn ottava_config_from_runtime(r: &OttavaRuntimeConfig) -> OttavaConfig {
    OttavaConfig {
        min_notes: r.min_notes,
        min_quarters: r.min_quarters,
        treble_min_pitch: r.treble_min_pitch,
        treble_high_median: r.treble_high_median,
        treble_high_peak: r.treble_high_peak,
        bass_max_pitch: r.bass_max_pitch,
        bass_low_median: r.bass_low_median,
        bass_low_trough: r.bass_low_trough,
        switch_cost: r.switch_cost,
        neural_weight: r.neural_weight,
        neural_weight_8va: r.neural_weight_8va,
        neural_weight_8vb: r.neural_weight_8vb,
        cost_8va: r.cost_8va,
        cost_8vb: r.cost_8vb,
        bias_8va: r.bias_8va,
        bias_8vb: r.bias_8vb,
    }
}

impl ScoreMetadata {
    /// Borrow metadata fields into an [`EngravingPipelineMetadata`] view for re-engraving.
    pub fn to_engraving_metadata(&self) -> EngravingPipelineMetadata {
        EngravingPipelineMetadata {
            metre_segments: if self.metre_segments.is_empty() {
                None
            } else {
                Some(self.metre_segments.clone())
            },
            metre_qpb_segments: if self.metre_qpb_segments.is_empty() {
                None
            } else {
                Some(self.metre_qpb_segments.clone())
            },
            pickup_quarters: Some(self.pickup_quarters),
            bar_start_quarters: if self.bar_start_quarters.is_empty() {
                None
            } else {
                Some(self.bar_start_quarters.clone())
            },
            key_segments: if self.key_segments.is_empty() {
                None
            } else {
                Some(self.key_segments.clone())
            },
            tempo_segments: if self.tempo_segments.is_empty() {
                None
            } else {
                Some(self.tempo_segments.clone())
            },
            explicit_clef_segments: self.explicit_clef_segments.clone(),
            note_ottava_probs: self.note_ottava_probs.clone(),
            ottava_config: self.ottava_config.as_ref().map(ottava_config_from_runtime),
            repeat_map: self.repeat_map.clone(),
            measure_map: if self.measure_map.is_empty() {
                None
            } else {
                Some(self.measure_map.clone())
            },
            clef_locks: self.clef_locks.clone(),
            mode_aware_key_changes: self.notation_locks.iter().any(|r| {
                r.bars.is_some()
                    && matches!(r.lock.kind, score_domain::locks::NotationLockKind::Key { .. })
            }),
        }
    }
}

/// Complete output bundle consumed by callers after [`Session::take_result`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineResult {
    pub work_grid_v2: BeatGridV2,
    pub grid_v2: BeatGridV2,
    pub score: Option<Score>,
    pub metadata: ScoreMetadata,
    pub work_notes: Vec<NoteEvent>,
    pub work_pedals: Vec<PedalInterval>,
    pub work_locks: Vec<UserOverrideLock>,
    pub trim_offset_sec: f64,
    pub m1_emissions: Option<M1EmissionsOwned>,
    pub final_bm: Option<BeatMetreOutputsOwned>,
    pub cand_grids: Vec<BeatGridV2>,
    pub cand_kinds: Vec<String>,
    pub rerank_diagnostics: Option<Vec<CandidateRerankDiagnostic>>,
    pub requested_topk_rerank: usize,
    pub effective_topk_rerank: usize,
    pub rerank_executed: bool,
    pub rerank_method: String,
    pub musicxml_bytes: Option<Vec<u8>>,
}

/// Entry execution target for [`Session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    FullScore,
    GridOnly,
    DecodeWithGrid,
}

/// Per-session execution flags and model hyperparameters derived from [`RuntimeConfig`].
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub mode: SessionMode,
    pub topk_rerank: usize,
    pub has_beat_metre: bool,
    pub has_model2: bool,
    pub model1_long_enabled: bool,
    pub model1_batch_size: usize,
    pub model1_global_tokens: usize,
    pub model1_event_tokens: usize,
    pub beat_metre_batch_size: usize,
    pub model2_batch_size: usize,
    pub model2_shared_encoder: bool,
    pub model2_d_model: usize,
    pub model2_full_window_voice_pointer: bool,
    pub model2_voice_lookback: usize,
    pub model2_extra_dim: usize,
    pub lead_margin_sec: f64,
    pub tail_margin_sec: f64,
    pub trim_silence: bool,
    pub engrave_musicxml: bool,
    pub engraving_options: EngravingOptions,
    pub title: String,
    pub composer: String,
    /// User notation locks (key signature / per-staff clef), recording seconds. Validated at session creation.
    pub notation_locks: Vec<NotationLock>,
}

impl SessionConfig {
    /// Construct session parameters populated from an authoritative [`RuntimeConfig`].
    pub fn from_runtime_config(cfg: &RuntimeConfig) -> Self {
        let g_tok = cfg
            .models
            .get("model1_beat_tracker")
            .map(|c| {
                c.input_shapes
                    .get("x_global")
                    .and_then(|s| s.get(1))
                    .copied()
                    .unwrap_or(0)
            })
            .unwrap_or(M1_GLOBAL_TOKENS);
        let p1_hidden_dim = cfg
            .models
            .get("model2_pass1")
            .and_then(|c| c.output_shapes.get("hidden"))
            .and_then(|s| s.last())
            .copied();
        let model2_shared_encoder = p1_hidden_dim.is_some();
        let model2_d_model = p1_hidden_dim.unwrap_or(192);
        let p2_contract = cfg.models.get("model2_pass2");
        let p2_voice_shape = p2_contract.and_then(|c| c.output_shapes.get("voice_logits"));
        let p2_v_dim =
            p2_voice_shape.and_then(|sh| (sh.len() >= 3 && sh[2] >= 2).then_some(sh[2]));
        let model2_full_window_voice_pointer = p2_contract
            .and_then(|c| c.full_window_voice_pointer)
            .unwrap_or_else(|| {
                !matches!(
                    (p2_voice_shape, p2_v_dim),
                    (Some(sh), Some(v)) if v != sh[1] + 2
                )
            });
        let model2_voice_lookback = if model2_full_window_voice_pointer {
            M2_VOICE_LOOKBACK
        } else {
            p2_v_dim.map(|v| v - 2).unwrap_or(M2_VOICE_LOOKBACK)
        };
        Self {
            mode: SessionMode::FullScore,
            topk_rerank: 1,
            has_beat_metre: cfg.models.contains_key("beat_metre_transformer"),
            has_model2: true,
            model1_long_enabled: cfg.model1.model1_long_enabled,
            model1_batch_size: 8,
            model1_global_tokens: g_tok,
            model1_event_tokens: cfg.feature_schema.model1_event_tokens,
            beat_metre_batch_size: 4,
            model2_batch_size: 16,
            model2_shared_encoder,
            model2_d_model,
            model2_full_window_voice_pointer,
            model2_voice_lookback,
            model2_extra_dim: cfg.feature_schema.model2_pass2_extra_dim,
            lead_margin_sec: score_domain::silence::DEFAULT_LEAD_MARGIN_SEC,
            tail_margin_sec: score_domain::silence::DEFAULT_TAIL_MARGIN_SEC,
            trim_silence: true,
            engrave_musicxml: false,
            engraving_options: EngravingOptions {
                ottava_config: Some(ottava_config_from_runtime(&cfg.ottava)),
                ..EngravingOptions::default()
            },
            title: String::new(),
            composer: String::new(),
            notation_locks: Vec::new(),
        }
    }
}

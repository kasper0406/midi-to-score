use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{ScoreError, ScoreResult};
use crate::vocabulary::{
    BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, BM_MAX_BEATS, M1_GLOBAL_DIM,
    M1_GLOBAL_TOKENS, M1_INPUT_DIM,
    M1_INPUT_DIM_V7, M1_TOKENS, M1_WINDOW_FRAMES, M2_PASS1_DIM, M2_PASS2_DIM, M2_PASS2_DIM_V3,
    M2_PASS2_DIM_V4, M2_PASS2_EXTRA_DIM, M2_PASS2_EXTRA_DIM_V3, M2_PASS2_EXTRA_DIM_V4,
    M2_WINDOW_NOTES, NUM_EVENT_CLASSES, NUM_IBI_BINS, NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES,
    NUM_PULSE_GROUPINGS, NUM_SPELLING_STEPS, NUM_WRITTEN_TS, NUM_DURATION_CLASSES,
};

/// Feature tensor dimensions expected across Model 1, BeatMetre, and Model 2 stages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FeatureSchemaConfig {
    pub model1_input_dim: usize,
    pub model1_global_dim: usize,
    pub beat_metre_feature_dim: usize,
    pub model2_pass1_dim: usize,
    pub model2_pass2_extra_dim: usize,
}

impl Default for FeatureSchemaConfig {
    fn default() -> Self {
        Self {
            model1_input_dim: M1_INPUT_DIM_V7,
            model1_global_dim: M1_GLOBAL_DIM,
            beat_metre_feature_dim: BM_FEATURE_DIM_V4,
            model2_pass1_dim: M2_PASS1_DIM,
            model2_pass2_extra_dim: M2_PASS2_EXTRA_DIM_V4,
        }
    }
}

/// Tensor I/O contract for one neural runtime artifact (`model1`, `beat_metre`, `model2_pass1`, `model2_pass2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelContract {
    pub file: String,
    pub compute_precision: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub input_shapes: BTreeMap<String, Vec<usize>>,
    pub output_shapes: BTreeMap<String, Vec<usize>>,
    pub dtypes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_window_voice_pointer: Option<bool>,
}

impl Default for ModelContract {
    fn default() -> Self {
        Self {
            file: String::new(),
            compute_precision: "float32".to_string(),
            input_names: Vec::new(),
            output_names: Vec::new(),
            input_shapes: BTreeMap::new(),
            output_shapes: BTreeMap::new(),
            dtypes: BTreeMap::new(),
            full_window_voice_pointer: None,
        }
    }
}

/// Temperature and additive logit calibration applied to stitched Model 1 event logits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Model1EventCalibration {
    pub event_temp: f64,
    pub event_bias: [f64; 3],
}

impl Default for Model1EventCalibration {
    fn default() -> Self {
        Self {
            event_temp: 1.0,
            event_bias: [0.0, 0.0, 0.0],
        }
    }
}

/// Runtime parameters for Model 1 windowing, stitching, and logit calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Model1RuntimeConfig {
    pub event_calib: Model1EventCalibration,
    pub prior_logit_offsets: BTreeMap<String, Vec<f64>>,
}

/// Semi-Markov reconciler configuration carried in [`RuntimeConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReconcilerRuntimeConfig {
    pub max_candidates_per_5min: usize,
    pub candidate_block_size: usize,
    pub beam_width: usize,
    pub ibi_weight: f64,
    pub grouping_weight: f64,
    pub huber_weight: f64,
    pub huber_delta_bins: f64,
    pub fermata_cost: f64,
    pub metre_change_cost: f64,
    pub written_ts_change_cost: f64,
    pub event_logodds_scale: f64,
    pub downbeat_bonus: f64,
    pub phase_weight: f64,
    pub phase_resync_cost: f64,
    pub tempo_band_min_bin: usize,
    pub tempo_band_max_bin: usize,
    pub global_phase_align: bool,
    pub max_ibi_delta_bins: usize,
    pub rubato_extra_cost: f64,
    pub subbeat_weight: f64,
    pub duration_normalize: bool,
    pub missed_beat_weight: f64,
    pub anchor_tempo: bool,
    pub anchor_max_drift_bins: usize,
    pub anchor_barline_drift_bins: usize,
}

impl Default for ReconcilerRuntimeConfig {
    fn default() -> Self {
        Self {
            max_candidates_per_5min: 2500,
            candidate_block_size: 4,
            beam_width: 32,
            ibi_weight: 0.65,
            grouping_weight: 0.80,
            huber_weight: 0.50,
            huber_delta_bins: 1.5,
            fermata_cost: 4.5,
            metre_change_cost: 60.0,
            written_ts_change_cost: 18.0,
            event_logodds_scale: 1.0,
            downbeat_bonus: 0.0,
            phase_weight: 0.80,
            phase_resync_cost: 9.0,
            tempo_band_min_bin: 0,
            tempo_band_max_bin: NUM_IBI_BINS - 1,
            global_phase_align: true,
            max_ibi_delta_bins: 5,
            rubato_extra_cost: 1.0,
            subbeat_weight: 0.35,
            duration_normalize: false,
            missed_beat_weight: 0.50,
            anchor_tempo: true,
            anchor_max_drift_bins: 1,
            anchor_barline_drift_bins: 2,
        }
    }
}

/// Conditional BeatMetre bar-phase, pulse-grouping, and written-scale refiner configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BeatMetreRefinerRuntimeConfig {
    pub metre_change_cost: f64,
    pub boundary_bonus: f64,
    pub min_dwell_bars: usize,
    pub strong_boundary_thresh: f64,
    pub written_ts_change_cost: f64,
    pub written_ts_min_dwell_bars: usize,
    pub grouping_weight: f64,
    pub downbeat_weight: f64,
    pub bm_wts_weight: f64,
    pub wts_rel_weight: f64,
    pub joint_wts_change_frac: f64,
    pub incomplete_bar_switch_cost: f64,
    pub local_boundary_max_shift_bars: usize,
    /// Penalty for paid same-grouping bar-phase resync; values `>= 1e5` (e.g. `1e9` in JSON) disable it.
    pub bar_phase_resync_cost: f64,
    pub bar_phase_resync_min_dwell_bars: usize,
}

impl Default for BeatMetreRefinerRuntimeConfig {
    fn default() -> Self {
        Self {
            metre_change_cost: 120.0,
            boundary_bonus: 10.0,
            min_dwell_bars: 6,
            strong_boundary_thresh: 0.25,
            written_ts_change_cost: 65.0,
            written_ts_min_dwell_bars: 6,
            grouping_weight: 1.0,
            downbeat_weight: 1.2,
            bm_wts_weight: 0.75,
            wts_rel_weight: 0.5,
            joint_wts_change_frac: 0.25,
            incomplete_bar_switch_cost: 9.0,
            local_boundary_max_shift_bars: 2,
            bar_phase_resync_cost: 28.0,
            bar_phase_resync_min_dwell_bars: 6,
        }
    }
}

/// Top-K Model 2 hypothesis reranking configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RerankRuntimeConfig {
    pub dp_weight: f64,
    pub beat_metre_weight: f64,
    pub onset_nll_weight: f64,
    pub fallback_weight: f64,
    pub extreme_subdiv_weight: f64,
    pub scale_mismatch_weight: f64,
    pub written_ts_prior_weight: f64,
    pub max_windows: usize,
    pub window_notes: usize,
    pub normalize_dp_scores: bool,
    pub enable_disputed_windowing: bool,
    pub disputed_window_min_notes: usize,
    pub disputed_window_weight: f64,
}

impl Default for RerankRuntimeConfig {
    fn default() -> Self {
        Self {
            dp_weight: 1.00,
            beat_metre_weight: 1.00,
            onset_nll_weight: 0.35,
            fallback_weight: 2.00,
            extreme_subdiv_weight: 1.00,
            scale_mismatch_weight: 1.50,
            written_ts_prior_weight: 0.35,
            max_windows: 2,
            window_notes: M2_WINDOW_NOTES,
            normalize_dp_scores: true,
            enable_disputed_windowing: true,
            disputed_window_min_notes: 48,
            disputed_window_weight: 0.35,
        }
    }
}

/// Engraving `8va` / `8vb` bracket Viterbi configuration carried in [`RuntimeConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OttavaRuntimeConfig {
    pub min_notes: usize,
    pub min_quarters: f64,
    pub treble_min_pitch: i32,
    pub treble_high_median: i32,
    pub treble_high_peak: i32,
    pub bass_max_pitch: i32,
    pub bass_low_median: i32,
    pub bass_low_trough: i32,
    pub switch_cost: f64,
    pub neural_weight: Option<f64>,
    pub neural_weight_8va: Option<f64>,
    pub neural_weight_8vb: Option<f64>,
    pub cost_8va: f64,
    pub cost_8vb: f64,
    pub bias_8va: f64,
    pub bias_8vb: f64,
}

impl Default for OttavaRuntimeConfig {
    fn default() -> Self {
        Self {
            min_notes: 4,
            min_quarters: 1.5,
            treble_min_pitch: 72,
            treble_high_median: 86,
            treble_high_peak: 88,
            bass_max_pitch: 48,
            bass_low_median: 31,
            bass_low_trough: 31,
            switch_cost: 4.0,
            neural_weight: None,
            neural_weight_8va: None,
            neural_weight_8vb: None,
            cost_8va: 1.15,
            cost_8vb: 1.65,
            bias_8va: 0.0,
            bias_8vb: 0.0,
        }
    }
}

fn default_models_map(schema: &FeatureSchemaConfig) -> BTreeMap<String, ModelContract> {
    let mut models = BTreeMap::new();

    let mut m1_in = BTreeMap::new();
    m1_in.insert("x".to_string(), vec![1, M1_WINDOW_FRAMES, schema.model1_input_dim]);
    m1_in.insert("valid_mask".to_string(), vec![1, M1_WINDOW_FRAMES]);
    m1_in.insert(
        "x_global".to_string(),
        vec![1, M1_GLOBAL_TOKENS, schema.model1_global_dim],
    );
    m1_in.insert("global_mask".to_string(), vec![1, M1_GLOBAL_TOKENS]);
    let mut m1_out = BTreeMap::new();
    m1_out.insert(
        "event_logits".to_string(),
        vec![1, M1_WINDOW_FRAMES, NUM_EVENT_CLASSES],
    );
    m1_out.insert(
        "grouping_logits".to_string(),
        vec![1, M1_TOKENS, NUM_PULSE_GROUPINGS],
    );
    m1_out.insert("ibi_logits".to_string(), vec![1, M1_WINDOW_FRAMES, NUM_IBI_BINS]);
    m1_out.insert("phase_sc".to_string(), vec![1, M1_WINDOW_FRAMES, 2]);
    m1_out.insert("subbeat_logits".to_string(), vec![1, M1_WINDOW_FRAMES]);
    m1_out.insert("subframe".to_string(), vec![1, M1_WINDOW_FRAMES]);
    m1_out.insert("ts_change_logits".to_string(), vec![1, M1_TOKENS]);
    m1_out.insert(
        "written_ts_logits".to_string(),
        vec![1, M1_TOKENS, NUM_WRITTEN_TS],
    );
    let mut m1_dt = BTreeMap::new();
    for k in m1_in.keys().chain(m1_out.keys()) {
        m1_dt.insert(k.clone(), "float32".to_string());
    }
    models.insert(
        "model1_beat_tracker".to_string(),
        ModelContract {
            file: "model1_beat_tracker.mlir".to_string(),
            compute_precision: "float32".to_string(),
            input_names: vec![
                "x".to_string(),
                "valid_mask".to_string(),
                "x_global".to_string(),
                "global_mask".to_string(),
            ],
            output_names: vec![
                "event_logits".to_string(),
                "grouping_logits".to_string(),
                "ibi_logits".to_string(),
                "phase_sc".to_string(),
                "subbeat_logits".to_string(),
                "subframe".to_string(),
                "ts_change_logits".to_string(),
                "written_ts_logits".to_string(),
            ],
            input_shapes: m1_in,
            output_shapes: m1_out,
            dtypes: m1_dt,
            full_window_voice_pointer: None,
        },
    );

    let mut bm_in = BTreeMap::new();
    bm_in.insert("x".to_string(), vec![1, BM_MAX_BEATS, schema.beat_metre_feature_dim]);
    bm_in.insert("valid_mask".to_string(), vec![1, BM_MAX_BEATS]);
    let mut bm_out = BTreeMap::new();
    bm_out.insert("downbeat_logits".to_string(), vec![1, BM_MAX_BEATS]);
    bm_out.insert(
        "grouping_logits".to_string(),
        vec![1, BM_MAX_BEATS, NUM_PULSE_GROUPINGS],
    );
    bm_out.insert("octave_logits".to_string(), vec![1, BM_MAX_BEATS, 3]);
    bm_out.insert(
        "written_ts_logits".to_string(),
        vec![1, BM_MAX_BEATS, NUM_WRITTEN_TS],
    );
    let mut bm_dt = BTreeMap::new();
    for k in bm_in.keys().chain(bm_out.keys()) {
        bm_dt.insert(k.clone(), "float32".to_string());
    }
    models.insert(
        "beat_metre_transformer".to_string(),
        ModelContract {
            file: "beat_metre_transformer.mlir".to_string(),
            compute_precision: "float32".to_string(),
            input_names: vec!["x".to_string(), "valid_mask".to_string()],
            output_names: vec![
                "downbeat_logits".to_string(),
                "grouping_logits".to_string(),
                "octave_logits".to_string(),
                "written_ts_logits".to_string(),
            ],
            input_shapes: bm_in,
            output_shapes: bm_out,
            dtypes: bm_dt,
            full_window_voice_pointer: None,
        },
    );

    let mut p1_in = BTreeMap::new();
    p1_in.insert("x".to_string(), vec![1, M2_WINDOW_NOTES, schema.model2_pass1_dim]);
    p1_in.insert("valid_mask".to_string(), vec![1, M2_WINDOW_NOTES]);
    let mut p1_out = BTreeMap::new();
    p1_out.insert(
        "onset_logits".to_string(),
        vec![1, M2_WINDOW_NOTES, NUM_ONSET_CLASSES],
    );
    p1_out.insert("scale_logits".to_string(), vec![1, 3]);
    p1_out.insert("staff_logits".to_string(), vec![1, M2_WINDOW_NOTES, 2]);
    let mut p1_dt = BTreeMap::new();
    for k in p1_in.keys().chain(p1_out.keys()) {
        p1_dt.insert(k.clone(), "float32".to_string());
    }
    models.insert(
        "model2_pass1".to_string(),
        ModelContract {
            file: "model2_pass1.mlir".to_string(),
            compute_precision: "float32".to_string(),
            input_names: vec!["x".to_string(), "valid_mask".to_string()],
            output_names: vec![
                "onset_logits".to_string(),
                "scale_logits".to_string(),
                "staff_logits".to_string(),
            ],
            input_shapes: p1_in,
            output_shapes: p1_out,
            dtypes: p1_dt,
            full_window_voice_pointer: None,
        },
    );

    let mut p2_in = BTreeMap::new();
    let p2_dim = schema.model2_pass1_dim + schema.model2_pass2_extra_dim;
    p2_in.insert("x".to_string(), vec![1, M2_WINDOW_NOTES, p2_dim]);
    p2_in.insert("valid_mask".to_string(), vec![1, M2_WINDOW_NOTES]);
    let mut p2_out = BTreeMap::new();
    p2_out.insert("duration_log_q".to_string(), vec![1, M2_WINDOW_NOTES]);
    p2_out.insert(
        "duration_logits".to_string(),
        vec![1, M2_WINDOW_NOTES, NUM_DURATION_CLASSES],
    );
    p2_out.insert(
        "ottava_logits".to_string(),
        vec![1, M2_WINDOW_NOTES, NUM_OTTAVA_CLASSES],
    );
    p2_out.insert(
        "spelling_logits".to_string(),
        vec![1, M2_WINDOW_NOTES, NUM_SPELLING_STEPS],
    );
    p2_out.insert(
        "voice_logits".to_string(),
        vec![1, M2_WINDOW_NOTES, M2_WINDOW_NOTES + 2],
    );
    let mut p2_dt = BTreeMap::new();
    for k in p2_in.keys().chain(p2_out.keys()) {
        p2_dt.insert(k.clone(), "float32".to_string());
    }
    models.insert(
        "model2_pass2".to_string(),
        ModelContract {
            file: "model2_pass2.mlir".to_string(),
            compute_precision: "float32".to_string(),
            input_names: vec!["x".to_string(), "valid_mask".to_string()],
            output_names: vec![
                "duration_log_q".to_string(),
                "duration_logits".to_string(),
                "ottava_logits".to_string(),
                "spelling_logits".to_string(),
                "voice_logits".to_string(),
            ],
            input_shapes: p2_in,
            output_shapes: p2_out,
            dtypes: p2_dt,
            full_window_voice_pointer: None,
        },
    );

    models
}

/// Authoritative v2 runtime configuration shared across native engines, FFI, and bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub schema_version: u32,
    pub engine_abi: u32,
    pub model_bundle_id: String,
    pub feature_schema: FeatureSchemaConfig,
    pub models: BTreeMap<String, ModelContract>,
    pub model1: Model1RuntimeConfig,
    pub reconciler: ReconcilerRuntimeConfig,
    pub beat_metre_refiner: BeatMetreRefinerRuntimeConfig,
    pub rerank: RerankRuntimeConfig,
    pub ottava: OttavaRuntimeConfig,
    pub offset_semantics: f64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        let feature_schema = FeatureSchemaConfig::default();
        let models = default_models_map(&feature_schema);
        Self {
            schema_version: 2,
            engine_abi: 1,
            model_bundle_id: "v0.5.0".to_string(),
            feature_schema,
            models,
            model1: Model1RuntimeConfig::default(),
            reconciler: ReconcilerRuntimeConfig::default(),
            beat_metre_refiner: BeatMetreRefinerRuntimeConfig::default(),
            rerank: RerankRuntimeConfig::default(),
            ottava: OttavaRuntimeConfig::default(),
            offset_semantics: 0.0,
        }
    }
}

fn check_finite_nonneg(name: &str, v: f64) -> ScoreResult<()> {
    if !v.is_finite() || v < 0.0 {
        return Err(ScoreError::ConfigError(format!(
            "{name} must be finite and >= 0 (got {v})"
        )));
    }
    Ok(())
}

fn check_finite(name: &str, v: f64) -> ScoreResult<()> {
    if !v.is_finite() {
        return Err(ScoreError::ConfigError(format!(
            "{name} must be finite (got {v})"
        )));
    }
    Ok(())
}

impl RuntimeConfig {
    /// Validate configuration invariants before constructing or executing an engine session.
    pub fn validate(&self) -> ScoreResult<()> {
        if self.schema_version != 2 {
            return Err(ScoreError::ConfigError(format!(
                "unsupported schema_version {} (expected 2)",
                self.schema_version
            )));
        }
        if self.engine_abi != 1 {
            return Err(ScoreError::ConfigError(format!(
                "unsupported engine_abi {} (expected 1)",
                self.engine_abi
            )));
        }
        if self.model_bundle_id.trim().is_empty() {
            return Err(ScoreError::ConfigError(
                "model_bundle_id must not be empty".to_string(),
            ));
        }

        if !matches!(
            self.feature_schema.model1_input_dim,
            M1_INPUT_DIM | M1_INPUT_DIM_V7
        ) {
            return Err(ScoreError::ConfigError(format!(
                "unsupported feature_schema.model1_input_dim {}",
                self.feature_schema.model1_input_dim
            )));
        }
        if self.feature_schema.model1_global_dim != M1_GLOBAL_DIM {
            return Err(ScoreError::ConfigError(format!(
                "unsupported feature_schema.model1_global_dim {}",
                self.feature_schema.model1_global_dim
            )));
        }
        if !matches!(
            self.feature_schema.beat_metre_feature_dim,
            BM_FEATURE_DIM | BM_FEATURE_DIM_V4 | BM_FEATURE_DIM_V7
        ) {
            return Err(ScoreError::ConfigError(format!(
                "unsupported feature_schema.beat_metre_feature_dim {}",
                self.feature_schema.beat_metre_feature_dim
            )));
        }
        if self.feature_schema.model2_pass1_dim != M2_PASS1_DIM {
            return Err(ScoreError::ConfigError(format!(
                "unsupported feature_schema.model2_pass1_dim {}",
                self.feature_schema.model2_pass1_dim
            )));
        }
        if !matches!(
            self.feature_schema.model2_pass2_extra_dim,
            M2_PASS2_EXTRA_DIM | M2_PASS2_EXTRA_DIM_V3 | M2_PASS2_EXTRA_DIM_V4
        ) {
            return Err(ScoreError::ConfigError(format!(
                "unsupported feature_schema.model2_pass2_extra_dim {}",
                self.feature_schema.model2_pass2_extra_dim
            )));
        }

        if !self.offset_semantics.is_finite() || !(0.0..=1.0).contains(&self.offset_semantics) {
            return Err(ScoreError::ConfigError(format!(
                "offset_semantics must be in [0.0, 1.0] (got {})",
                self.offset_semantics
            )));
        }

        if !self.model1.event_calib.event_temp.is_finite()
            || self.model1.event_calib.event_temp <= 0.0
        {
            return Err(ScoreError::ConfigError(format!(
                "model1.event_calib.event_temp must be finite and > 0 (got {})",
                self.model1.event_calib.event_temp
            )));
        }
        for (idx, &b) in self.model1.event_calib.event_bias.iter().enumerate() {
            check_finite(&format!("model1.event_calib.event_bias[{idx}]"), b)?;
        }
        for (head, vals) in &self.model1.prior_logit_offsets {
            for (idx, &v) in vals.iter().enumerate() {
                check_finite(&format!("model1.prior_logit_offsets.{head}[{idx}]"), v)?;
            }
        }

        if self.reconciler.beam_width == 0 {
            return Err(ScoreError::ConfigError(
                "reconciler.beam_width must be >= 1".to_string(),
            ));
        }
        if self.reconciler.candidate_block_size == 0 || self.reconciler.max_candidates_per_5min == 0
        {
            return Err(ScoreError::ConfigError(
                "reconciler candidate sizes must be >= 1".to_string(),
            ));
        }
        if self.reconciler.tempo_band_min_bin > self.reconciler.tempo_band_max_bin
            || self.reconciler.tempo_band_max_bin >= NUM_IBI_BINS
        {
            return Err(ScoreError::ConfigError(format!(
                "invalid reconciler tempo band [{}, {}]",
                self.reconciler.tempo_band_min_bin, self.reconciler.tempo_band_max_bin
            )));
        }
        if !self.reconciler.huber_delta_bins.is_finite() || self.reconciler.huber_delta_bins <= 0.0
        {
            return Err(ScoreError::ConfigError(
                "reconciler.huber_delta_bins must be finite and > 0".to_string(),
            ));
        }
        check_finite_nonneg("reconciler.ibi_weight", self.reconciler.ibi_weight)?;
        check_finite_nonneg("reconciler.grouping_weight", self.reconciler.grouping_weight)?;
        check_finite_nonneg("reconciler.huber_weight", self.reconciler.huber_weight)?;
        check_finite_nonneg("reconciler.fermata_cost", self.reconciler.fermata_cost)?;
        check_finite_nonneg(
            "reconciler.metre_change_cost",
            self.reconciler.metre_change_cost,
        )?;
        check_finite_nonneg(
            "reconciler.written_ts_change_cost",
            self.reconciler.written_ts_change_cost,
        )?;
        check_finite_nonneg(
            "reconciler.event_logodds_scale",
            self.reconciler.event_logodds_scale,
        )?;
        check_finite("reconciler.downbeat_bonus", self.reconciler.downbeat_bonus)?;
        check_finite_nonneg("reconciler.phase_weight", self.reconciler.phase_weight)?;
        check_finite_nonneg(
            "reconciler.phase_resync_cost",
            self.reconciler.phase_resync_cost,
        )?;
        check_finite_nonneg(
            "reconciler.rubato_extra_cost",
            self.reconciler.rubato_extra_cost,
        )?;
        check_finite_nonneg("reconciler.subbeat_weight", self.reconciler.subbeat_weight)?;
        check_finite_nonneg(
            "reconciler.missed_beat_weight",
            self.reconciler.missed_beat_weight,
        )?;

        if self.beat_metre_refiner.min_dwell_bars == 0
            || self.beat_metre_refiner.written_ts_min_dwell_bars == 0
            || self.beat_metre_refiner.bar_phase_resync_min_dwell_bars == 0
        {
            return Err(ScoreError::ConfigError(
                "beat_metre_refiner dwell bar minimums must be >= 1".to_string(),
            ));
        }
        if !self.beat_metre_refiner.strong_boundary_thresh.is_finite()
            || !(0.0..=1.0).contains(&self.beat_metre_refiner.strong_boundary_thresh)
        {
            return Err(ScoreError::ConfigError(
                "beat_metre_refiner.strong_boundary_thresh must be in [0.0, 1.0]".to_string(),
            ));
        }
        check_finite_nonneg(
            "beat_metre_refiner.metre_change_cost",
            self.beat_metre_refiner.metre_change_cost,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.boundary_bonus",
            self.beat_metre_refiner.boundary_bonus,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.written_ts_change_cost",
            self.beat_metre_refiner.written_ts_change_cost,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.grouping_weight",
            self.beat_metre_refiner.grouping_weight,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.downbeat_weight",
            self.beat_metre_refiner.downbeat_weight,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.bm_wts_weight",
            self.beat_metre_refiner.bm_wts_weight,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.wts_rel_weight",
            self.beat_metre_refiner.wts_rel_weight,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.joint_wts_change_frac",
            self.beat_metre_refiner.joint_wts_change_frac,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.incomplete_bar_switch_cost",
            self.beat_metre_refiner.incomplete_bar_switch_cost,
        )?;
        check_finite_nonneg(
            "beat_metre_refiner.bar_phase_resync_cost",
            self.beat_metre_refiner.bar_phase_resync_cost,
        )?;

        if self.rerank.window_notes == 0 || self.rerank.disputed_window_min_notes == 0 {
            return Err(ScoreError::ConfigError(
                "rerank window_notes and disputed_window_min_notes must be >= 1".to_string(),
            ));
        }
        check_finite_nonneg("rerank.dp_weight", self.rerank.dp_weight)?;
        check_finite_nonneg("rerank.beat_metre_weight", self.rerank.beat_metre_weight)?;
        check_finite_nonneg("rerank.onset_nll_weight", self.rerank.onset_nll_weight)?;
        check_finite_nonneg("rerank.fallback_weight", self.rerank.fallback_weight)?;
        check_finite_nonneg(
            "rerank.extreme_subdiv_weight",
            self.rerank.extreme_subdiv_weight,
        )?;
        check_finite_nonneg(
            "rerank.scale_mismatch_weight",
            self.rerank.scale_mismatch_weight,
        )?;
        check_finite_nonneg(
            "rerank.written_ts_prior_weight",
            self.rerank.written_ts_prior_weight,
        )?;
        check_finite_nonneg(
            "rerank.disputed_window_weight",
            self.rerank.disputed_window_weight,
        )?;

        check_finite_nonneg("ottava.min_quarters", self.ottava.min_quarters)?;
        check_finite_nonneg("ottava.switch_cost", self.ottava.switch_cost)?;
        check_finite_nonneg("ottava.cost_8va", self.ottava.cost_8va)?;
        check_finite_nonneg("ottava.cost_8vb", self.ottava.cost_8vb)?;
        check_finite("ottava.bias_8va", self.ottava.bias_8va)?;
        check_finite("ottava.bias_8vb", self.ottava.bias_8vb)?;
        if let Some(v) = self.ottava.neural_weight {
            check_finite_nonneg("ottava.neural_weight", v)?;
        }
        if let Some(v) = self.ottava.neural_weight_8va {
            check_finite_nonneg("ottava.neural_weight_8va", v)?;
        }
        if let Some(v) = self.ottava.neural_weight_8vb {
            check_finite_nonneg("ottava.neural_weight_8vb", v)?;
        }

        for required in ["model1_beat_tracker", "model2_pass1", "model2_pass2"] {
            if !self.models.contains_key(required) {
                return Err(ScoreError::ConfigError(format!(
                    "models missing required model '{required}'"
                )));
            }
        }

        for (name, contract) in &self.models {
            if name.trim().is_empty() {
                return Err(ScoreError::ConfigError(
                    "models map key must not be empty".to_string(),
                ));
            }
            if !matches!(
                name.as_str(),
                "model1_beat_tracker" | "beat_metre_transformer" | "model2_pass1" | "model2_pass2"
            ) {
                return Err(ScoreError::ConfigError(format!(
                    "models contains unknown model key '{name}'"
                )));
            }
            if contract.file.trim().is_empty() {
                return Err(ScoreError::ConfigError(format!(
                    "models.{name}.file must not be empty"
                )));
            }
            if !matches!(
                contract.compute_precision.trim().to_ascii_lowercase().as_str(),
                "float32"
                    | "float16"
                    | "bfloat16"
                    | "fp32"
                    | "fp16"
                    | "fp16_default"
                    | "fp32_explicit_required"
            ) {
                return Err(ScoreError::ConfigError(format!(
                    "models.{name}.compute_precision unsupported: {}",
                    contract.compute_precision
                )));
            }
            if contract.input_names.is_empty() || contract.output_names.is_empty() {
                return Err(ScoreError::ConfigError(format!(
                    "models.{name} must declare non-empty input_names and output_names"
                )));
            }

            let in_refs: Vec<&str> = contract.input_names.iter().map(String::as_str).collect();
            let out_refs: Vec<&str> = contract.output_names.iter().map(String::as_str).collect();
            let (valid_in, valid_out) = match name.as_str() {
                "model1_beat_tracker" => (
                    matches!(
                        in_refs.as_slice(),
                        ["x", "valid_mask"] | ["x", "valid_mask", "x_global", "global_mask"]
                    ),
                    matches!(
                        out_refs.as_slice(),
                        [
                            "event_logits",
                            "grouping_logits",
                            "ibi_logits",
                            "phase_sc",
                            "subbeat_logits",
                            "subframe",
                            "ts_change_logits",
                            "written_ts_logits"
                        ]
                    ),
                ),
                "beat_metre_transformer" => (
                    matches!(
                        in_refs.as_slice(),
                        ["x", "valid_mask"] | ["x_beats", "valid_mask"]
                    ),
                    matches!(
                        out_refs.as_slice(),
                        [
                            "downbeat_logits",
                            "grouping_logits",
                            "octave_logits",
                            "written_ts_logits"
                        ]
                    ),
                ),
                "model2_pass1" => (
                    matches!(in_refs.as_slice(), ["x", "valid_mask"]),
                    matches!(
                        out_refs.as_slice(),
                        ["onset_logits", "scale_logits", "staff_logits"]
                            | ["onset_logits", "scale_logits", "staff_logits", "hidden"]
                    ),
                ),
                "model2_pass2" => (
                    matches!(in_refs.as_slice(), ["x", "valid_mask"]),
                    matches!(
                        out_refs.as_slice(),
                        [
                            "duration_log_q",
                            "duration_logits",
                            "spelling_logits",
                            "voice_logits"
                        ] | [
                            "duration_log_q",
                            "duration_logits",
                            "ottava_logits",
                            "spelling_logits",
                            "voice_logits"
                        ]
                    ),
                ),
                _ => (false, false),
            };
            if !valid_in {
                return Err(ScoreError::ConfigError(format!(
                    "models.{name}.input_names={:?} does not match any canonical variant",
                    contract.input_names
                )));
            }
            if !valid_out {
                return Err(ScoreError::ConfigError(format!(
                    "models.{name}.output_names={:?} does not match any canonical variant",
                    contract.output_names
                )));
            }

            for inp in &contract.input_names {
                let shape = contract.input_shapes.get(inp).ok_or_else(|| {
                    ScoreError::ConfigError(format!(
                        "models.{name}.input_shapes missing entry for input '{inp}'"
                    ))
                })?;
                if shape.is_empty() || shape.contains(&0) {
                    return Err(ScoreError::ConfigError(format!(
                        "models.{name}.input_shapes['{inp}'] must have positive dimensions"
                    )));
                }
                if !contract.dtypes.is_empty() && !contract.dtypes.contains_key(inp) {
                    return Err(ScoreError::ConfigError(format!(
                        "models.{name}.dtypes missing entry for input '{inp}'"
                    )));
                }
            }
            for out in &contract.output_names {
                if !contract.output_shapes.is_empty() {
                    let shape = contract.output_shapes.get(out).ok_or_else(|| {
                        ScoreError::ConfigError(format!(
                            "models.{name}.output_shapes missing entry for output '{out}'"
                        ))
                    })?;
                    if shape.is_empty() || shape.contains(&0) {
                        return Err(ScoreError::ConfigError(format!(
                            "models.{name}.output_shapes['{out}'] must have positive dimensions"
                        )));
                    }
                }
                if !contract.dtypes.is_empty() && !contract.dtypes.contains_key(out) {
                    return Err(ScoreError::ConfigError(format!(
                        "models.{name}.dtypes missing entry for output '{out}'"
                    )));
                }
            }
            for (t_name, dt) in &contract.dtypes {
                if !matches!(
                    dt.as_str(),
                    "float32" | "float16" | "bfloat16" | "int32" | "int64" | "bool"
                ) {
                    return Err(ScoreError::ConfigError(format!(
                        "models.{name}.dtypes['{t_name}'] unsupported dtype '{dt}'"
                    )));
                }
            }
        }

        if let Some(m1) = self.models.get("model1_beat_tracker") {
            if let Some(&last_d) = m1.input_shapes.get("x").and_then(|s| s.last()) {
                if last_d != self.feature_schema.model1_input_dim {
                    return Err(ScoreError::ConfigError(format!(
                        "feature_schema.model1_input_dim={} != models.model1_beat_tracker.input_shapes['x'][-1]={last_d}",
                        self.feature_schema.model1_input_dim
                    )));
                }
            }
        }
        if let Some(p1) = self.models.get("model2_pass1") {
            if let Some(&last_d) = p1.input_shapes.get("x").and_then(|s| s.last()) {
                if last_d != self.feature_schema.model2_pass1_dim {
                    return Err(ScoreError::ConfigError(format!(
                        "feature_schema.model2_pass1_dim={} != models.model2_pass1.input_shapes['x'][-1]={last_d}",
                        self.feature_schema.model2_pass1_dim
                    )));
                }
            }
        }
        if let Some(bm) = self.models.get("beat_metre_transformer") {
            if let Some(&last_d) = bm
                .input_shapes
                .get("x_beats")
                .or_else(|| bm.input_shapes.get("x"))
                .and_then(|s| s.last())
            {
                if last_d != self.feature_schema.beat_metre_feature_dim {
                    return Err(ScoreError::ConfigError(format!(
                        "feature_schema.beat_metre_feature_dim={} != models.beat_metre_transformer input dim={last_d}",
                        self.feature_schema.beat_metre_feature_dim
                    )));
                }
            }
        }

        // Keep legacy-related dimension aliases tied to validated constants.
        let _ = (M2_PASS2_DIM, M2_PASS2_DIM_V3, M2_PASS2_DIM_V4);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_runtime_config_v2_validates() {
        let cfg = RuntimeConfig::default();
        assert_eq!(cfg.schema_version, 2);
        assert_eq!(cfg.engine_abi, 1);
        assert_eq!(cfg.model_bundle_id, "v0.5.0");
        assert!(cfg.models.contains_key("model1_beat_tracker"));
        assert!(cfg.models.contains_key("beat_metre_transformer"));
        assert!(cfg.models.contains_key("model2_pass1"));
        assert!(cfg.models.contains_key("model2_pass2"));
        let m1c = &cfg.models["model1_beat_tracker"];
        assert_eq!(m1c.output_shapes["ibi_logits"], vec![1, M1_WINDOW_FRAMES, NUM_IBI_BINS]);
        assert_eq!(m1c.output_shapes["phase_sc"], vec![1, M1_WINDOW_FRAMES, 2]);
        cfg.validate().expect("default v2 config should validate");
    }

    #[test]
    fn invalid_schema_or_contract_rejected() {
        let mut bad_ver = RuntimeConfig {
            schema_version: 1,
            ..Default::default()
        };
        assert!(bad_ver.validate().is_err());
        bad_ver.schema_version = 2;
        assert!(bad_ver.validate().is_ok());

        let bad_temp = RuntimeConfig {
            model1: Model1RuntimeConfig {
                event_calib: Model1EventCalibration {
                    event_temp: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(bad_temp.validate().is_err());

        let mut swapped_m1 = RuntimeConfig::default();
        let outs = &mut swapped_m1
            .models
            .get_mut("model1_beat_tracker")
            .unwrap()
            .output_names;
        outs.swap(4, 5);
        assert!(swapped_m1.validate().is_err());

        let mut fp16_cfg = RuntimeConfig::default();
        fp16_cfg
            .models
            .get_mut("model1_beat_tracker")
            .unwrap()
            .compute_precision = "fp16".to_string();
        fp16_cfg
            .models
            .get_mut("beat_metre_transformer")
            .unwrap()
            .compute_precision = "fp32".to_string();
        fp16_cfg
            .validate()
            .expect("Core ML fp16/fp32 precision aliases should validate");

        let mut bad_contract = RuntimeConfig::default();
        bad_contract
            .models
            .get_mut("model1_beat_tracker")
            .unwrap()
            .input_shapes
            .clear();
        assert!(bad_contract.validate().is_err());
    }
}

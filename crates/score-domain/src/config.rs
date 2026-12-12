use serde::{Deserialize, Serialize};

use crate::vocabulary::{BM_FEATURE_DIM_V4, M1_INPUT_DIM_V7, M2_PASS1_DIM, M2_PASS2_EXTRA_DIM_V4};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureSchemaConfig {
    pub model1_input_dim: usize,
    pub beat_metre_feature_dim: usize,
    pub model2_pass1_dim: usize,
    pub model2_pass2_extra_dim: usize,
}

impl Default for FeatureSchemaConfig {
    fn default() -> Self {
        Self {
            model1_input_dim: M1_INPUT_DIM_V7,
            beat_metre_feature_dim: BM_FEATURE_DIM_V4,
            model2_pass1_dim: M2_PASS1_DIM,
            model2_pass2_extra_dim: M2_PASS2_EXTRA_DIM_V4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub schema_version: u32,
    pub engine_abi: u32,
    pub feature_schema: FeatureSchemaConfig,
    pub offset_semantics: f64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            schema_version: 2,
            engine_abi: 1,
            feature_schema: FeatureSchemaConfig::default(),
            offset_semantics: 0.0,
        }
    }
}

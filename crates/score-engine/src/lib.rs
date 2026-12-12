//! Unified resumable production scoring engine shared by Python and iOS/Swift.

use score_domain::RuntimeConfig;

/// Top-level scoring engine holding validated configuration across sessions.
#[derive(Debug, Clone)]
pub struct Engine {
    pub config: RuntimeConfig,
}

impl Engine {
    pub fn new(config: RuntimeConfig) -> Self {
        Self { config }
    }

    pub fn schema_version(&self) -> u32 {
        self.config.schema_version
    }
}

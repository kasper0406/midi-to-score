use thiserror::Error;

/// Unified error type for `midi-to-score` Rust crates.
#[derive(Debug, Error)]
pub enum ScoreError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("numeric error: {0}")]
    NumericError(String),
    #[error("configuration error: {0}")]
    ConfigError(String),
}

pub type ScoreResult<T> = Result<T, ScoreError>;

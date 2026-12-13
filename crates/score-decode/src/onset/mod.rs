//! Structured Pass-1 onset decoder: chord pooling, binary/ternary Viterbi DP, and negative lead.

pub mod clusters;
pub mod negative_lead;
pub mod viterbi;

use std::collections::BTreeMap;

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::NoteEvent;
use score_domain::grid::BeatGridV2;
use score_domain::vocabulary::{NUM_ONSET_CLASSES, ONSET_CLASS_GRACE};

use crate::math::log_softmax_rows;

pub use clusters::{onset_mode_tables, OnsetModeTables};
pub use negative_lead::{resolve_negative_lead_effective_grid, NegativeLeadResolution};

/// Decoded beat-level subdivision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeatMode {
    Binary,
    Ternary,
}

impl BeatMode {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Ternary => "ternary",
        }
    }
}

/// Configuration for `decode_onsets_structured`.
#[derive(Debug, Clone, PartialEq)]
pub struct OnsetDecodeConfig {
    pub chord_window_sec: f64,
    pub max_step_sec: f64,
    pub grace_detach_prob: f64,
    pub mode_switch_pen: f64,
    pub allow_negative_lead: bool,
}

impl Default for OnsetDecodeConfig {
    fn default() -> Self {
        Self {
            chord_window_sec: 0.035,
            max_step_sec: 0.025,
            grace_detach_prob: 0.65,
            mode_switch_pen: 0.35,
            allow_negative_lead: false,
        }
    }
}

/// Output of `decode_onsets_structured`.
#[derive(Debug, Clone, PartialEq)]
pub struct OnsetDecodeResult {
    pub onset_beats: Vec<f64>,
    pub is_grace: Vec<bool>,
    pub onset_classes: Vec<i32>,
    pub beat_modes: BTreeMap<i64, BeatMode>,
}

/// Decode quantized onsets with simultaneous-attack chord pooling and binary/ternary beat DP.
pub fn decode_onsets_structured(
    notes: &[NoteEvent],
    b_pos: &[f64],
    onset_logits: &[f64],
    grid: &BeatGridV2,
    cfg: &OnsetDecodeConfig,
) -> ScoreResult<OnsetDecodeResult> {
    let n = notes.len();
    if b_pos.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "b_pos length ({}) != notes length ({n})",
            b_pos.len()
        )));
    }
    if n == 0 {
        if !onset_logits.is_empty() && onset_logits.len() != NUM_ONSET_CLASSES {
            return Err(ScoreError::InvalidArgument(format!(
                "onset_logits length ({}) != expected 0 for empty notes",
                onset_logits.len()
            )));
        }
        return Ok(OnsetDecodeResult {
            onset_beats: Vec::new(),
            is_grace: Vec::new(),
            onset_classes: Vec::new(),
            beat_modes: BTreeMap::new(),
        });
    }

    let log_probs = log_softmax_rows(onset_logits, n, NUM_ONSET_CLASSES)?;
    let pooled = clusters::build_and_pool_onset_clusters(notes, b_pos, &log_probs, cfg);
    let beat_modes = viterbi::decode_beat_subdivision_modes(&pooled, grid, cfg.mode_switch_pen);
    let (cluster_best_oc, cluster_raw_q) = viterbi::decode_cluster_onsets(&pooled, &beat_modes);

    let mut onset_beats = vec![0.0_f64; n];
    let mut is_grace = vec![false; n];
    let mut onset_classes = vec![0_i32; n];

    for (ci, grp) in pooled.clusters.iter().enumerate() {
        if pooled.is_grace[ci] {
            for &ni in grp {
                onset_beats[ni] = if cfg.allow_negative_lead {
                    b_pos[ni]
                } else {
                    b_pos[ni].max(0.0)
                };
                is_grace[ni] = true;
                onset_classes[ni] = ONSET_CLASS_GRACE as i32;
            }
            continue;
        }

        let q_on_b = if cfg.allow_negative_lead {
            cluster_raw_q[ci]
        } else {
            cluster_raw_q[ci].max(0.0)
        };
        let best_oc = cluster_best_oc[ci];
        for &ni in grp {
            onset_beats[ni] = q_on_b;
            is_grace[ni] = false;
            onset_classes[ni] = best_oc;
        }
    }

    Ok(OnsetDecodeResult {
        onset_beats,
        is_grace,
        onset_classes,
        beat_modes,
    })
}

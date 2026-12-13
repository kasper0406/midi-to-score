//! Coupled voice-duration pedal decoding: top-K durations -> 3-lane voice beam -> lane refinement.

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::{NoteEvent, PedalInterval, QuantizedNote};
use score_domain::grid::BeatGridV2;

use crate::duration::{
    compute_duration_candidates, refine_durations_by_voice_lane, DurationCandidatesConfig,
    DurationDecodeResult, LaneRefinementConfig, NUM_VALID_DURATIONS,
};
use crate::math::softmax_masked_rows;

use super::beam::{assign_voices_structured, VoiceAssignConfig, VoiceNoteInput};
use super::pointers::VoiceEdgeTables;

/// Configuration for `decode_durations_and_voices_coupled`.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledDecodeConfig {
    pub candidates: DurationCandidatesConfig,
    pub refinement: LaneRefinementConfig,
    pub voice: VoiceAssignConfig,
    pub second_voice_pass: bool,
}

impl Default for CoupledDecodeConfig {
    fn default() -> Self {
        Self {
            candidates: DurationCandidatesConfig::default(),
            refinement: LaneRefinementConfig::default(),
            voice: VoiceAssignConfig::default(),
            second_voice_pass: true,
        }
    }
}

/// Coupled decoder driven by an external voice-assignment hook (used by pure-Rust and PyO3 spy hooks).
#[allow(clippy::too_many_arguments)]
pub fn decode_durations_and_voices_coupled_with<F>(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
    onset_beats: &[f64],
    staff_ids: &[i64],
    duration_logits: &[f64],
    duration_log_q: &[f64],
    is_grace: &[bool],
    qnotes: &mut [QuantizedNote],
    pedals: &[PedalInterval],
    cfg: &CoupledDecodeConfig,
    mut assign_fn: F,
) -> ScoreResult<DurationDecodeResult>
where
    F: FnMut(&[QuantizedNote], &[f64], &[i32]) -> ScoreResult<Vec<i32>>,
{
    let n = notes.len();
    if qnotes.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "qnotes length ({}) != notes length ({n})",
            qnotes.len()
        )));
    }
    if staff_ids.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "staff_ids length ({}) != notes length ({n})",
            staff_ids.len()
        )));
    }
    if n == 0 {
        return Ok(DurationDecodeResult {
            dur_quarters: Vec::new(),
            is_grace_out: Vec::new(),
            dur_classes: Vec::new(),
            adj_scores: None,
        });
    }

    // Stage 1: Base neural + same-pitch-capped top-K duration candidates
    let cand_info = compute_duration_candidates(
        notes,
        grid,
        onset_beats,
        duration_logits,
        duration_log_q,
        is_grace,
        pedals,
        &cfg.candidates,
    )?;

    let k_use = cand_info.top_k;
    let init_durs: Vec<f64> = (0..n)
        .map(|i| cand_info.top_k_durs[i * k_use])
        .collect();
    let (_, _, qpbs_raw, _) = grid.beats_to_bars_and_beats(onset_beats);
    let qpbs: Vec<f64> = qpbs_raw.into_iter().map(|q| q.max(0.0625)).collect();

    for i in 0..n {
        let d_q = init_durs[i];
        qnotes[i].duration_quarter = d_q;
        qnotes[i].duration_beat = d_q / qpbs[i];
        qnotes[i].is_grace = cand_info.is_grace_out[i];
    }

    // Stage 2: 3-lane per-staff voice beam
    let mut voice_ids_i32 = assign_fn(qnotes, &cand_info.dur_probs, &[1, 2])?;
    if voice_ids_i32.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "voice hook returned {} voices, expected {n}",
            voice_ids_i32.len()
        )));
    }
    for (qn, &v) in qnotes.iter_mut().zip(voice_ids_i32.iter()) {
        qn.voice = v;
    }
    let voice_ids: Vec<i64> = voice_ids_i32.iter().map(|&v| v as i64).collect();

    // Stage 3: Lane-aware duration refinement
    let mut refined = refine_durations_by_voice_lane(
        &cand_info,
        staff_ids,
        &voice_ids,
        &cfg.refinement,
        true,
    )?;
    for i in 0..n {
        let d_q = refined.dur_quarters[i];
        qnotes[i].duration_quarter = d_q;
        qnotes[i].duration_beat = d_q / qpbs[i];
        qnotes[i].is_grace = refined.is_grace_out[i];
    }

    // Stage 4: Optional 2nd voice pass when lane-refined duration posteriors shift meaningfully
    if cfg.second_voice_pass && cfg.voice.max_voices_per_staff > 1 {
        let adj_1 = refined.adj_scores.as_deref().unwrap_or(&[]);
        let dur_probs_2 =
            softmax_masked_rows(adj_1, n, NUM_VALID_DURATIONS, &refined.is_grace_out)?;

        let mut changed_mask = vec![false; n];
        let mut any_changed = false;
        for i in 0..n {
            let row_lo = i * NUM_VALID_DURATIONS;
            let mut max_diff = 0.0_f64;
            for c in 0..NUM_VALID_DURATIONS {
                let diff = (dur_probs_2[row_lo + c] - cand_info.dur_probs[row_lo + c]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            if refined.dur_quarters[i] != init_durs[i]
                || refined.is_grace_out[i] != cand_info.is_grace_out[i]
                || max_diff > 0.05
            {
                changed_mask[i] = true;
                any_changed = true;
            }
        }

        if any_changed {
            let mut active_staves = Vec::with_capacity(2);
            for st in [1_i32, 2_i32] {
                if (0..n).any(|i| changed_mask[i] && qnotes[i].staff == st) {
                    active_staves.push(st);
                }
            }
            if !active_staves.is_empty() {
                voice_ids_i32 = assign_fn(qnotes, &dur_probs_2, &active_staves)?;
                if voice_ids_i32.len() != n {
                    return Err(ScoreError::InvalidArgument(format!(
                        "voice hook (pass 2) returned {} voices, expected {n}",
                        voice_ids_i32.len()
                    )));
                }
                for (qn, &v) in qnotes.iter_mut().zip(voice_ids_i32.iter()) {
                    qn.voice = v;
                }
                let new_voice_ids: Vec<i64> = voice_ids_i32.iter().map(|&v| v as i64).collect();
                if new_voice_ids != voice_ids {
                    refined = refine_durations_by_voice_lane(
                        &cand_info,
                        staff_ids,
                        &new_voice_ids,
                        &cfg.refinement,
                        false,
                    )?;
                    for i in 0..n {
                        let d_q = refined.dur_quarters[i];
                        qnotes[i].duration_quarter = d_q;
                        qnotes[i].duration_beat = d_q / qpbs[i];
                        qnotes[i].is_grace = refined.is_grace_out[i];
                    }
                }
            }
        }
    }

    Ok(DurationDecodeResult {
        dur_quarters: refined.dur_quarters,
        is_grace_out: refined.is_grace_out,
        dur_classes: refined.dur_classes,
        adj_scores: None,
    })
}

/// Pure-Rust coupled voice-duration decoder.
#[allow(clippy::too_many_arguments)]
pub fn decode_durations_and_voices_coupled(
    notes: &[NoteEvent],
    grid: &BeatGridV2,
    onset_beats: &[f64],
    staff_ids: &[i64],
    duration_logits: &[f64],
    duration_log_q: &[f64],
    is_grace: &[bool],
    qnotes: &mut [QuantizedNote],
    tables: Option<&VoiceEdgeTables>,
    pedals: &[PedalInterval],
    cfg: &CoupledDecodeConfig,
) -> ScoreResult<DurationDecodeResult> {
    let default_tables;
    let tbl = match tables {
        Some(t) => t,
        None => {
            let staves_i32: Vec<i32> = qnotes.iter().map(|q| q.staff).collect();
            default_tables = super::pointers::prepare_voice_edge_tables(
                notes.len(),
                &staves_i32,
                None,
                None,
                None,
                None,
                None,
            )?;
            &default_tables
        }
    };

    decode_durations_and_voices_coupled_with(
        notes,
        grid,
        onset_beats,
        staff_ids,
        duration_logits,
        duration_log_q,
        is_grace,
        qnotes,
        pedals,
        cfg,
        |cur_qnotes, cur_dur_probs, active_staves| {
            let v_inputs: Vec<VoiceNoteInput> =
                cur_qnotes.iter().map(VoiceNoteInput::from).collect();
            let mut voices: Vec<i32> = cur_qnotes.iter().map(|q| q.voice).collect();
            let mut pass_cfg = cfg.voice.clone();
            pass_cfg.active_staves = active_staves.to_vec();
            assign_voices_structured(
                &v_inputs,
                &mut voices,
                tbl,
                Some((cur_dur_probs, NUM_VALID_DURATIONS)),
                &pass_cfg,
            )?;
            Ok(voices)
        },
    )
}

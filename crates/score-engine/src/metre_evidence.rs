//! Per-time-range evidence for the metre: written time signatures and pulse groupings ranked by
//! mean posterior over the samples (beats or Model 1 tokens) whose time lies in a range.
//!
//! All times are recording seconds, i.e. the clock of the input note events. Result grids and
//! Model 1 emissions live in trimmed ("work") time, so they are shifted by
//! [`PipelineResult::trim_offset_sec`] (`recording = work + trim_offset_sec`).

use score_domain::numeric::round_decimal_12;
use score_domain::vocabulary::{
    FRAME_RATE_HZ, NUM_PULSE_GROUPINGS, NUM_WRITTEN_TS, PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES,
};
use score_domain::{ScoreError, ScoreResult};
use score_rhythm::compute_tok_stride;
use serde::Serialize;

use crate::types::PipelineResult;

/// Current `schema_version` of the serialized [`MetreEvidence`].
pub const METRE_EVIDENCE_SCHEMA_VERSION: u32 = 1;

/// One class with its mean posterior.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetreClassProbability {
    pub id: usize,
    pub label: String,
    pub probability: f64,
}

/// Ranked metre evidence for the recording-time range `[start_sec, end_sec)`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetreEvidence {
    pub schema_version: u32,
    /// `"beat_metre"` (final BeatMetre run, per beat) or `"model1"` (25 Hz token fallback).
    pub source: &'static str,
    pub start_sec: f64,
    pub end_sec: f64,
    pub sample_count: usize,
    /// `"beat"` or `"token_25hz"`.
    pub sample_unit: &'static str,
    pub written_ts: Vec<MetreClassProbability>,
    pub pulse_grouping: Vec<MetreClassProbability>,
}

/// Numerically stable softmax of one row, in f64.
fn softmax_row(row: &[f32], out: &mut [f64]) {
    let max = row
        .iter()
        .map(|&v| v as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (o, &v) in out.iter_mut().zip(row) {
        *o = ((v as f64) - max).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

/// Mean over `rows` of the per-row class distribution of a row-major `[n_rows, cols]` matrix.
/// If `logits`, each row is softmaxed before averaging; otherwise rows are used as probabilities.
/// `data` must hold every selected row, and every selected value must be finite.
fn mean_distribution(
    what: &str,
    data: &[f32],
    cols: usize,
    rows: &[usize],
    logits: bool,
) -> ScoreResult<Vec<f64>> {
    let mut acc = vec![0.0_f64; cols];
    let mut tmp = vec![0.0_f64; cols];
    for &r in rows {
        let row = data.get(r * cols..(r + 1) * cols).ok_or_else(|| {
            ScoreError::InvalidArgument(format!(
                "metre evidence: {what} has no row {r} ({} values, {cols} classes)",
                data.len()
            ))
        })?;
        if row.iter().any(|v| !v.is_finite()) {
            return Err(ScoreError::InvalidArgument(format!(
                "metre evidence: {what} has a non-finite value in sample {r}"
            )));
        }
        if logits {
            softmax_row(row, &mut tmp);
        } else {
            for (t, &v) in tmp.iter_mut().zip(row) {
                *t = v as f64;
            }
        }
        for (a, t) in acc.iter_mut().zip(&tmp) {
            *a += *t;
        }
    }
    if !rows.is_empty() {
        for a in acc.iter_mut() {
            *a /= rows.len() as f64;
        }
    }
    if acc.iter().any(|v| !v.is_finite()) {
        return Err(ScoreError::InvalidArgument(format!(
            "metre evidence: {what} produced a non-finite probability"
        )));
    }
    Ok(acc)
}

/// Rank classes by probability descending, ties by id ascending.
fn rank(probs: &[f64], names: &[&str]) -> Vec<MetreClassProbability> {
    let mut out: Vec<MetreClassProbability> = probs
        .iter()
        .enumerate()
        .map(|(id, &p)| MetreClassProbability {
            id,
            label: names.get(id).copied().unwrap_or("other").to_string(),
            probability: p,
        })
        .collect();
    out.sort_by(|a, b| {
        b.probability
            .partial_cmp(&a.probability)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.id.cmp(&b.id))
    });
    out
}

/// Sample times and range bounds closer than this are treated as equal (1 µs; samples are at
/// least 40 ms apart). Absorbs the float noise of `origin + i * hop` on long recordings, where
/// 12-decimal rounding cannot (e.g. 4096.589999999999 for 4096.59).
const BOUND_TOLERANCE_SEC: f64 = 1e-6;

/// Indices `i` with `start <= times[i] < end`, bounds compared with [`BOUND_TOLERANCE_SEC`].
fn select_in_range(times: impl Iterator<Item = f64>, start: f64, end: f64) -> Vec<usize> {
    let (lo, hi) = (start - BOUND_TOLERANCE_SEC, end - BOUND_TOLERANCE_SEC);
    times
        .enumerate()
        .filter(|&(_, t)| t >= lo && t < hi)
        .map(|(i, _)| i)
        .collect()
}

/// Compute metre evidence for recording time `[start_sec, end_sec)`.
///
/// Uses the final BeatMetre outputs (`final_bm`, per beat of `grid_v2`, softmaxed posteriors from
/// the stitched logits) when present, otherwise Model 1's stitched 25 Hz written-TS / grouping
/// logits (softmaxed per token before averaging). A range containing no samples yields
/// `sample_count == 0` with empty lists. `Ok(None)` means the result holds neither source.
///
/// # Errors
/// [`ScoreError::InvalidArgument`] if `start_sec`/`end_sec` are not finite or `end_sec <= start_sec`.
pub fn metre_evidence(
    result: &PipelineResult,
    start_sec: f64,
    end_sec: f64,
) -> ScoreResult<Option<MetreEvidence>> {
    if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec {
        return Err(ScoreError::InvalidArgument(format!(
            "metre evidence range must be finite with end > start, got [{start_sec}, {end_sec})"
        )));
    }

    // A bound within BOUND_TOLERANCE_SEC of a sample time (e.g. a `grid_v2.beats_sec` entry, or
    // the decimal it prints as) counts as that sample's time.
    let (lo, hi) = (start_sec, end_sec);

    let mut ev = MetreEvidence {
        schema_version: METRE_EVIDENCE_SCHEMA_VERSION,
        source: "beat_metre",
        start_sec,
        end_sec,
        sample_count: 0,
        sample_unit: "beat",
        written_ts: Vec::new(),
        pulse_grouping: Vec::new(),
    };

    // BeatMetre outputs belong to `work_grid_v2` (same beats as `grid_v2`, shifted into recording
    // time); a final run with no beats carries no information.
    if let Some(bm) = result.final_bm.as_ref().filter(|bm| bm.n_beats > 0) {
        let n = bm.n_beats;
        let beats = &result.grid_v2.beats_sec;
        if beats.len() != n
            || bm.written_ts_probs.len() != n * NUM_WRITTEN_TS
            || bm.grouping_probs.len() != n * NUM_PULSE_GROUPINGS
        {
            return Err(ScoreError::InvalidArgument(format!(
                "metre evidence: BeatMetre outputs are malformed ({n} beats, grid has {}, \
                 written_ts_probs {}, grouping_probs {})",
                beats.len(),
                bm.written_ts_probs.len(),
                bm.grouping_probs.len()
            )));
        }
        let rows = select_in_range(
            beats.iter().map(|&t| round_decimal_12(t)),
            lo,
            hi,
        );
        if !rows.is_empty() {
            // Already softmaxed per beat by the BeatMetre stitcher: average, do not re-softmax.
            let wts = mean_distribution(
                "BeatMetre written_ts_probs",
                &bm.written_ts_probs,
                NUM_WRITTEN_TS,
                &rows,
                false,
            )?;
            let grp = mean_distribution(
                "BeatMetre grouping_probs",
                &bm.grouping_probs,
                NUM_PULSE_GROUPINGS,
                &rows,
                false,
            )?;
            ev.sample_count = rows.len();
            ev.written_ts = rank(&wts, &WRITTEN_TS_NAMES);
            ev.pulse_grouping = rank(&grp, &PULSE_GROUPING_NAMES);
        }
        return Ok(Some(ev));
    }

    let Some(em) = result.m1_emissions.as_ref() else {
        return Ok(None);
    };
    ev.source = "model1";
    ev.sample_unit = "token_25hz";
    if em.total_tokens == 0 || em.total_frames == 0 {
        return Ok(Some(ev));
    }
    let wts_cols = em.num_written_ts_classes;
    let n_tok = em.total_tokens;
    if wts_cols == 0
        || em.written_ts_logits.len() != n_tok * wts_cols
        || em.grouping_logits.len() != n_tok * NUM_PULSE_GROUPINGS
    {
        return Err(ScoreError::InvalidArgument(format!(
            "metre evidence: Model 1 outputs are malformed ({n_tok} tokens, written_ts_logits {} \
             with {wts_cols} classes, grouping_logits {})",
            em.written_ts_logits.len(),
            em.grouping_logits.len()
        )));
    }
    let grp_cols = NUM_PULSE_GROUPINGS;
    // Token `i` starts at `origin + i * stride / 50` seconds of recording time (origin = trim
    // offset), computed like the rest of the crate (`compute_tok_stride`, 12-decimal rounding).
    let stride = compute_tok_stride(em.total_frames, n_tok);
    let origin = result.trim_offset_sec;
    let rows = select_in_range(
        (0..n_tok).map(|i| round_decimal_12(origin + ((i * stride) as f64) / FRAME_RATE_HZ)),
        lo,
        hi,
    );
    if !rows.is_empty() {
        let wts = mean_distribution(
            "Model 1 written_ts_logits",
            &em.written_ts_logits,
            wts_cols,
            &rows,
            true,
        )?;
        let grp = mean_distribution(
            "Model 1 grouping_logits",
            &em.grouping_logits,
            grp_cols,
            &rows,
            true,
        )?;
        ev.sample_count = rows.len();
        ev.written_ts = rank(&wts, &WRITTEN_TS_NAMES);
        ev.pulse_grouping = rank(&grp, &PULSE_GROUPING_NAMES);
    }
    Ok(Some(ev))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BeatMetreOutputsOwned, M1EmissionsOwned, ScoreMetadata};
    use score_domain::grid::BeatGridV2;

    fn grid(beats: Vec<f64>) -> BeatGridV2 {
        BeatGridV2::new(
            beats,
            vec![0],
            Vec::new(),
            0,
            120.0,
            Vec::new(),
            Vec::new(),
            Default::default(),
        )
    }

    fn one_hot_probs(cols: usize, hot: &[usize]) -> Vec<f32> {
        let mut v = vec![0.0_f32; hot.len() * cols];
        for (r, &h) in hot.iter().enumerate() {
            v[r * cols + h] = 1.0;
        }
        v
    }

    fn base_result(
        grid_beats: Vec<f64>,
        trim: f64,
        final_bm: Option<BeatMetreOutputsOwned>,
        m1: Option<M1EmissionsOwned>,
    ) -> PipelineResult {
        let g = grid(grid_beats);
        PipelineResult {
            work_grid_v2: g.clone(),
            grid_v2: g,
            score: None,
            metadata: ScoreMetadata::default(),
            work_notes: Vec::new(),
            work_pedals: Vec::new(),
            work_locks: Vec::new(),
            trim_offset_sec: trim,
            m1_emissions: m1,
            final_bm,
            cand_grids: Vec::new(),
            cand_kinds: Vec::new(),
            rerank_diagnostics: None,
            requested_topk_rerank: 1,
            effective_topk_rerank: 1,
            rerank_executed: false,
            rerank_method: "none".to_string(),
            musicxml_bytes: None,
        }
    }

    fn bm(wts_hot: &[usize], grp_hot: &[usize]) -> BeatMetreOutputsOwned {
        let n = wts_hot.len();
        BeatMetreOutputsOwned {
            n_beats: n,
            downbeat_logits: vec![0.0; n],
            downbeat_probs: vec![0.5; n],
            // Deliberately garbage logits: they must not be used for beat_metre.
            grouping_logits: vec![9.0; n * NUM_PULSE_GROUPINGS],
            grouping_probs: one_hot_probs(NUM_PULSE_GROUPINGS, grp_hot),
            written_ts_logits: vec![9.0; n * NUM_WRITTEN_TS],
            written_ts_probs: one_hot_probs(NUM_WRITTEN_TS, wts_hot),
            octave_logits: vec![0.0; n * 3],
            octave_probs: vec![1.0 / 3.0; n * 3],
            phase_logits: None,
            phase_probs: None,
        }
    }

    fn m1(wts_logits: Vec<f32>, grp_logits: Vec<f32>, tokens: usize) -> M1EmissionsOwned {
        M1EmissionsOwned {
            total_frames: tokens * 2,
            total_tokens: tokens,
            num_written_ts_classes: NUM_WRITTEN_TS,
            event_logits: Vec::new(),
            event_probs: Vec::new(),
            ibi_probs: Vec::new(),
            ibi_probs_55: None,
            phase_sc: Vec::new(),
            subframe: Vec::new(),
            subbeat_probs: Vec::new(),
            grouping_logits: grp_logits,
            written_ts_logits: wts_logits,
            ts_change_probs: Vec::new(),
            timeline_origin_sec: 0.0,
        }
    }

    fn prob(list: &[MetreClassProbability], id: usize) -> f64 {
        list.iter().find(|c| c.id == id).unwrap().probability
    }

    #[test]
    fn invalid_ranges_are_rejected() {
        let r = base_result(vec![0.0, 1.0], 0.0, Some(bm(&[0, 0], &[0, 0])), None);
        for (s, e) in [
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (2.0, 2.0),
            (3.0, 2.0),
        ] {
            assert!(matches!(
                metre_evidence(&r, s, e),
                Err(ScoreError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn beat_metre_range_is_half_open_and_uses_recording_time() {
        // work beats 0,1,2,3 shifted by trim 10 -> recording 10,11,12,13.
        let work = vec![0.0, 1.0, 2.0, 3.0];
        let mut r = base_result(work.clone(), 0.0, Some(bm(&[1, 1, 3, 3], &[1, 1, 4, 4])), None);
        r.grid_v2 = r.work_grid_v2.shift_time(10.0).unwrap();
        r.trim_offset_sec = 10.0;

        // [10, 12) -> beats 10, 11 -> all 3/4.
        let ev = metre_evidence(&r, 10.0, 12.0).unwrap().unwrap();
        assert_eq!(ev.source, "beat_metre");
        assert_eq!(ev.sample_unit, "beat");
        assert_eq!(ev.sample_count, 2);
        assert_eq!(ev.written_ts[0].id, 1);
        assert_eq!(ev.written_ts[0].label, "3/4");
        assert!((ev.written_ts[0].probability - 1.0).abs() < 1e-9);
        assert_eq!(ev.pulse_grouping[0].id, 1);
        assert_eq!(ev.pulse_grouping[0].label, "3-sim");

        // Work-time range must not match (beats are in recording time).
        let ev = metre_evidence(&r, 0.0, 4.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 0);

        // [11, 13) includes 11 and 12, excludes 13: half 3/4 half 6/8.
        let ev = metre_evidence(&r, 11.0, 13.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 2);
        assert!((prob(&ev.written_ts, 1) - 0.5).abs() < 1e-9);
        assert!((prob(&ev.written_ts, 3) - 0.5).abs() < 1e-9);
        // Tie sorts by id ascending.
        assert_eq!(ev.written_ts[0].id, 1);
        assert_eq!(ev.written_ts[1].id, 3);
        assert_eq!(ev.written_ts.len(), NUM_WRITTEN_TS);
        assert_eq!(ev.pulse_grouping.len(), NUM_PULSE_GROUPINGS);
        let sum: f64 = ev.written_ts.iter().map(|c| c.probability).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn empty_range_gives_zero_samples_and_empty_lists() {
        let r = base_result(vec![0.0, 1.0], 0.0, Some(bm(&[0, 0], &[0, 0])), None);
        let ev = metre_evidence(&r, 50.0, 60.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 0);
        assert!(ev.written_ts.is_empty());
        assert!(ev.pulse_grouping.is_empty());
        assert_eq!(ev.source, "beat_metre");
        assert_eq!(ev.start_sec, 50.0);
        assert_eq!(ev.end_sec, 60.0);
    }

    #[test]
    fn model1_fallback_softmaxes_per_token_before_averaging() {
        // Token 0: strongly class 0 (logit gap 20); token 1: slightly class 1 (gap 0.0 vs 1.0).
        let mut wts = vec![0.0_f32; 2 * NUM_WRITTEN_TS];
        wts[0] = 20.0;
        wts[NUM_WRITTEN_TS + 1] = 1.0;
        let grp = vec![0.0_f32; 2 * NUM_PULSE_GROUPINGS];
        let r = base_result(Vec::new(), 0.0, None, Some(m1(wts, grp, 2)));
        let ev = metre_evidence(&r, 0.0, 1.0).unwrap().unwrap();
        assert_eq!(ev.source, "model1");
        assert_eq!(ev.sample_unit, "token_25hz");
        assert_eq!(ev.sample_count, 2);

        // Expected: mean of two per-token softmaxes.
        let e = |x: f64| x.exp();
        let t0_c0 = e(20.0) / (e(20.0) + 17.0);
        let t1_c0 = 1.0 / (1.0 + e(1.0) + 16.0);
        let t1_c1 = e(1.0) / (1.0 + e(1.0) + 16.0);
        let t0_c1 = 1.0 / (e(20.0) + 17.0);
        assert!((prob(&ev.written_ts, 0) - (t0_c0 + t1_c0) / 2.0).abs() < 1e-9);
        assert!((prob(&ev.written_ts, 1) - (t0_c1 + t1_c1) / 2.0).abs() < 1e-9);
        // Averaging logits first would give class 0 a far larger share; make sure it did not.
        assert!(prob(&ev.written_ts, 0) < 0.6);
        let sum: f64 = ev.written_ts.iter().map(|c| c.probability).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        // Uniform grouping logits: ties ordered by id ascending.
        let ids: Vec<usize> = ev.pulse_grouping.iter().map(|c| c.id).collect();
        assert_eq!(ids, (0..NUM_PULSE_GROUPINGS).collect::<Vec<_>>());
        assert!((ev.pulse_grouping[0].probability - 0.1).abs() < 1e-9);
    }

    #[test]
    fn model1_tokens_are_shifted_by_trim_offset_and_range_selected() {
        // 25 Hz tokens, hop 0.04 s; trim 5 s. Tokens 0..50 span recording [5.0, 7.0).
        let tokens = 50;
        let mut wts = vec![-10.0_f32; tokens * NUM_WRITTEN_TS];
        for t in 0..tokens {
            // First 25 tokens (5.00..6.00) class 2, the rest class 4.
            let c = if t < 25 { 2 } else { 4 };
            wts[t * NUM_WRITTEN_TS + c] = 10.0;
        }
        let grp = vec![0.0_f32; tokens * NUM_PULSE_GROUPINGS];
        let mut r = base_result(Vec::new(), 5.0, None, Some(m1(wts, grp, tokens)));
        r.m1_emissions.as_mut().unwrap().timeline_origin_sec = 5.0;

        let ev = metre_evidence(&r, 5.0, 6.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 25);
        assert_eq!(ev.written_ts[0].id, 2);
        assert!(ev.written_ts[0].probability > 0.99);

        let ev = metre_evidence(&r, 6.0, 100.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 25);
        assert_eq!(ev.written_ts[0].id, 4);

        // Before the trim origin there are no tokens.
        let ev = metre_evidence(&r, 0.0, 5.0).unwrap().unwrap();
        assert_eq!(ev.sample_count, 0);
        assert!(ev.written_ts.is_empty());
    }

    #[test]
    fn falls_back_to_model1_when_final_bm_has_no_beats_and_none_without_data() {
        let empty_bm = bm(&[], &[]);
        let r = base_result(Vec::new(), 0.0, Some(empty_bm.clone()), None);
        assert!(metre_evidence(&r, 0.0, 1.0).unwrap().is_none());

        let tokens = 4;
        let r = base_result(
            Vec::new(),
            0.0,
            Some(empty_bm),
            Some(m1(
                vec![0.0; tokens * NUM_WRITTEN_TS],
                vec![0.0; tokens * NUM_PULSE_GROUPINGS],
                tokens,
            )),
        );
        let ev = metre_evidence(&r, 0.0, 1.0).unwrap().unwrap();
        assert_eq!(ev.source, "model1");
        assert_eq!(ev.sample_count, 4);
    }

    #[test]
    fn model1_fractional_boundaries_assign_each_token_exactly_once() {
        // trim 0.30, hop 0.04: token i at 0.30 + 0.04 i (token 1 is 0.33999999999999997 in f64).
        let tokens = 6;
        let mut wts = vec![-10.0_f32; tokens * NUM_WRITTEN_TS];
        for t in 0..tokens {
            wts[t * NUM_WRITTEN_TS + t] = 10.0; // token t -> class t
        }
        let grp = vec![0.0_f32; tokens * NUM_PULSE_GROUPINGS];
        let r = base_result(Vec::new(), 0.30, None, Some(m1(wts, grp, tokens)));
        for t in 0..tokens {
            let lo = (30 + 4 * t) as f64 / 100.0;
            let hi = (30 + 4 * (t + 1)) as f64 / 100.0;
            let ev = metre_evidence(&r, lo, hi).unwrap().unwrap();
            assert_eq!(ev.sample_count, 1, "range [{lo}, {hi})");
            assert_eq!(ev.written_ts[0].id, t, "range [{lo}, {hi})");
        }
    }

    #[test]
    fn non_finite_values_are_rejected() {
        let mut b = bm(&[1, 1], &[1, 1]);
        b.written_ts_probs[NUM_WRITTEN_TS] = f32::NAN;
        let r = base_result(vec![0.0, 1.0], 0.0, Some(b), None);
        // NaN only in beat 1: a range covering beat 0 only is fine, beat 1 is an error.
        assert!(metre_evidence(&r, 0.0, 0.5).unwrap().is_some());
        assert!(matches!(
            metre_evidence(&r, 0.0, 2.0),
            Err(ScoreError::InvalidArgument(_))
        ));

        let tokens = 2;
        let mut wts = vec![0.0_f32; tokens * NUM_WRITTEN_TS];
        wts[3] = f32::INFINITY;
        let r = base_result(
            Vec::new(),
            0.0,
            None,
            Some(m1(wts, vec![0.0; tokens * NUM_PULSE_GROUPINGS], tokens)),
        );
        assert!(matches!(
            metre_evidence(&r, 0.0, 1.0),
            Err(ScoreError::InvalidArgument(_))
        ));
        let mut grp = vec![0.0_f32; tokens * NUM_PULSE_GROUPINGS];
        grp[0] = f32::NAN;
        let r = base_result(
            Vec::new(),
            0.0,
            None,
            Some(m1(vec![0.0; tokens * NUM_WRITTEN_TS], grp, tokens)),
        );
        assert!(matches!(
            metre_evidence(&r, 0.0, 1.0),
            Err(ScoreError::InvalidArgument(_))
        ));
    }

    #[test]
    fn malformed_matrices_are_errors_not_zero_distributions() {
        // BeatMetre: truncated grouping head.
        let mut b = bm(&[1, 1], &[1, 1]);
        b.grouping_probs.truncate(NUM_PULSE_GROUPINGS);
        let r = base_result(vec![0.0, 1.0], 0.0, Some(b), None);
        assert!(matches!(
            metre_evidence(&r, 0.0, 2.0),
            Err(ScoreError::InvalidArgument(_))
        ));
        // BeatMetre: absent written-TS head.
        let mut b = bm(&[1, 1], &[1, 1]);
        b.written_ts_probs.clear();
        let r = base_result(vec![0.0, 1.0], 0.0, Some(b), None);
        assert!(metre_evidence(&r, 0.0, 2.0).is_err());
        // BeatMetre: grid and outputs disagree on the number of beats.
        let r = base_result(vec![0.0], 0.0, Some(bm(&[1, 1], &[1, 1])), None);
        assert!(metre_evidence(&r, 0.0, 2.0).is_err());
        // Model 1: truncated and empty heads.
        let tokens = 3;
        let r = base_result(
            Vec::new(),
            0.0,
            None,
            Some(m1(
                vec![0.0; (tokens - 1) * NUM_WRITTEN_TS],
                vec![0.0; tokens * NUM_PULSE_GROUPINGS],
                tokens,
            )),
        );
        assert!(metre_evidence(&r, 0.0, 1.0).is_err());
        let r = base_result(
            Vec::new(),
            0.0,
            None,
            Some(m1(vec![0.0; tokens * NUM_WRITTEN_TS], Vec::new(), tokens)),
        );
        assert!(metre_evidence(&r, 0.0, 1.0).is_err());
    }

    #[test]
    fn range_bounds_taken_from_sample_times_select_that_sample() {
        // Beat times with float noise: 0.1 + 0.2 = 0.30000000000000004.
        let beats = vec![0.1, 0.1 + 0.2, 0.1 + 0.2 + 0.1];
        assert_ne!(beats[1], 0.3);
        let r = base_result(beats.clone(), 0.0, Some(bm(&[0, 1, 2], &[0, 1, 2])), None);
        for i in 0..3 {
            let hi = if i + 1 < 3 { beats[i + 1] } else { 10.0 };
            let ev = metre_evidence(&r, beats[i], hi).unwrap().unwrap();
            assert_eq!(ev.sample_count, 1, "beat {i}");
            assert_eq!(ev.written_ts[0].id, i, "beat {i}");
        }
        // Same with the exact decimal as bound.
        let ev = metre_evidence(&r, 0.3, 0.4).unwrap().unwrap();
        assert_eq!(ev.written_ts[0].id, 1);

        // Model 1: trim 0.1 + 0.2, tokens at origin + 0.04 i, bounds taken from the same sums.
        let tokens = 4;
        let mut wts = vec![-10.0_f32; tokens * NUM_WRITTEN_TS];
        for t in 0..tokens {
            wts[t * NUM_WRITTEN_TS + t] = 10.0;
        }
        let trim = 0.1 + 0.2;
        let r = base_result(
            Vec::new(),
            trim,
            None,
            Some(m1(wts, vec![0.0; tokens * NUM_PULSE_GROUPINGS], tokens)),
        );
        for t in 0..tokens {
            let lo = trim + (t as f64) * 0.04;
            let hi = trim + ((t + 1) as f64) * 0.04;
            let ev = metre_evidence(&r, lo, hi).unwrap().unwrap();
            assert_eq!(ev.sample_count, 1, "token {t}");
            assert_eq!(ev.written_ts[0].id, t, "token {t}");
        }
    }

    #[test]
    fn model1_adjacent_ranges_on_a_long_recording_split_tokens_exactly() {
        // trim 0.11: token 102412 lies at 4096.59 but computes as 4096.589999999999.
        let tokens = 102_414;
        let target = 102_412;
        let t_of = |i: usize| 0.11 + (i * 2) as f64 / 50.0;
        assert_ne!(super::round_decimal_12(t_of(target)), 4096.59);
        let mut wts = vec![0.0_f32; tokens * NUM_WRITTEN_TS];
        for t in [target - 1, target, target + 1] {
            wts[t * NUM_WRITTEN_TS + (t - target + 1)] = 20.0;
        }
        let r = base_result(
            Vec::new(),
            0.11,
            None,
            Some(m1(wts, vec![0.0; tokens * NUM_PULSE_GROUPINGS], tokens)),
        );
        for (k, (lo, hi)) in [(4096.55, 4096.59), (4096.59, 4096.63), (4096.63, 4096.67)]
            .into_iter()
            .enumerate()
        {
            let ev = metre_evidence(&r, lo, hi).unwrap().unwrap();
            assert_eq!(ev.sample_count, 1, "range {k}");
            assert_eq!(ev.written_ts[0].id, k, "range {k}");
        }
    }

    #[test]
    fn model1_truncated_matrix_divisible_by_token_count_is_rejected() {
        let tokens = 4;
        // 2 grouping columns per token instead of 10: len is divisible by tokens.
        let r = base_result(
            Vec::new(),
            0.0,
            None,
            Some(m1(
                vec![0.0; tokens * NUM_WRITTEN_TS],
                vec![0.0; tokens * 2],
                tokens,
            )),
        );
        assert!(matches!(
            metre_evidence(&r, 0.0, 1.0),
            Err(ScoreError::InvalidArgument(_))
        ));
    }

    #[test]
    fn serializes_expected_json_shape() {
        let r = base_result(vec![0.0], 0.0, Some(bm(&[1], &[1])), None);
        let ev = metre_evidence(&r, 0.0, 1.0).unwrap().unwrap();
        let v: serde_json::Value = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["source"], "beat_metre");
        assert_eq!(v["sample_unit"], "beat");
        assert_eq!(v["sample_count"], 1);
        assert_eq!(v["written_ts"][0]["id"], 1);
        assert_eq!(v["written_ts"][0]["label"], "3/4");
        assert!(v["pulse_grouping"][0]["probability"].is_number());
    }
}

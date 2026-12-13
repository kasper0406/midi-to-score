//! Neural diatonic-step decoding with hard `|alter| <= 2` masking and `ps13` fallback.

use std::sync::OnceLock;

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::numeric::argmax_first_f64;
use score_domain::vocabulary::{spelling_step_to_alter_octave, NUM_SPELLING_STEPS};

use crate::pitch::spell_pitches_ps13;

static VALID_SPELLING_MASK: OnceLock<[[bool; NUM_SPELLING_STEPS]; 12]> = OnceLock::new();

/// Return the `(12, 7)` mask of `(pitch_class, step_id)` pairs with `|alter| <= 2`.
pub fn valid_spelling_mask() -> &'static [[bool; NUM_SPELLING_STEPS]; 12] {
    VALID_SPELLING_MASK.get_or_init(|| {
        let mut mask = [[false; NUM_SPELLING_STEPS]; 12];
        for (pc, row) in mask.iter_mut().enumerate() {
            for (sid, slot) in row.iter_mut().enumerate() {
                let (_, alt, _) = spelling_step_to_alter_octave(60 + (pc as i32), sid as i32);
                *slot = alt.abs() <= 2;
            }
        }
        mask
    })
}

/// Decode `(step, alter, octave)` from Pass-2 `spelling_logits (N, 7)` or fall back to `ps13`.
pub fn decode_pitch_spelling_neural(
    pitches: &[i32],
    spelling_logits: Option<(&[f64], usize)>,
    key_fifths: i32,
    note_key_fifths: Option<&[i32]>,
) -> ScoreResult<Vec<(&'static str, i32, i32)>> {
    let n = pitches.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let Some((logits, cols)) = spelling_logits else {
        return spell_pitches_ps13(pitches, key_fifths, note_key_fifths, 10, 40, 2.0);
    };
    if cols != NUM_SPELLING_STEPS {
        return Err(ScoreError::InvalidArgument(format!(
            "spelling_logits expected {NUM_SPELLING_STEPS} columns, got {cols}"
        )));
    }
    let expected = n.checked_mul(cols).ok_or_else(|| {
        ScoreError::InvalidArgument("spelling_logits dimensions overflow".to_string())
    })?;
    if logits.len() != expected {
        return Err(ScoreError::InvalidArgument(format!(
            "spelling_logits length ({}) != expected {n}x{cols} ({expected})",
            logits.len()
        )));
    }

    let mask_tbl = valid_spelling_mask();
    let mut masked = [0.0_f64; NUM_SPELLING_STEPS];
    let mut out = Vec::with_capacity(n);
    for (i, &p) in pitches.iter().enumerate() {
        let pc = p.rem_euclid(12) as usize;
        let row_mask = &mask_tbl[pc];
        let row = &logits[i * NUM_SPELLING_STEPS..(i + 1) * NUM_SPELLING_STEPS];
        for s in 0..NUM_SPELLING_STEPS {
            masked[s] = if row_mask[s] { row[s] } else { -1e9 };
        }
        let best_step = argmax_first_f64(&masked).unwrap_or(0) as i32;
        out.push(spelling_step_to_alter_octave(p, best_step));
    }
    Ok(out)
}

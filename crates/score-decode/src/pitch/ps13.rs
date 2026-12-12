//! Meredith (2006) ps13 pitch spelling algorithm with per-key-segment run isolation.

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::numeric::argmax_first_f64;

use super::key::{key_signature_pc_to_step_id, morph_to_spelling};

/// Meredith (2006) ps13 chromatic-interval -> diatonic-morph-interval table.
const PS13_MORPH_INT: [i32; 12] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6];

/// Spell MIDI pitches into `(step, alter, octave)` using Meredith's ps13 algorithm.
pub fn spell_pitches_ps13(
    pitches: &[i32],
    key_fifths: i32,
    note_key_fifths: Option<&[i32]>,
    k_pre: isize,
    k_post: isize,
    key_prior_weight: f64,
) -> ScoreResult<Vec<(&'static str, i32, i32)>> {
    let n = pitches.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    if let Some(nkf) = note_key_fifths {
        if nkf.len() != n {
            return Err(ScoreError::InvalidArgument(format!(
                "note_key_fifths length ({}) != pitches length ({n})",
                nkf.len()
            )));
        }
        let first_kf = nkf[0];
        if nkf.iter().all(|&kf| kf == first_kf) {
            return spell_pitches_ps13_single(pitches, first_kf, k_pre, k_post, key_prior_weight);
        }
        let mut out = Vec::with_capacity(n);
        let mut run_start = 0usize;
        while run_start < n {
            let run_kf = nkf[run_start];
            let mut run_end = run_start + 1;
            while run_end < n && nkf[run_end] == run_kf {
                run_end += 1;
            }
            let seg_sp = spell_pitches_ps13_single(
                &pitches[run_start..run_end],
                run_kf,
                k_pre,
                k_post,
                key_prior_weight,
            )?;
            out.extend(seg_sp);
            run_start = run_end;
        }
        return Ok(out);
    }

    spell_pitches_ps13_single(pitches, key_fifths, k_pre, k_post, key_prior_weight)
}

fn spell_pitches_ps13_single(
    pitches: &[i32],
    key_fifths: i32,
    k_pre: isize,
    k_post: isize,
    key_prior_weight: f64,
) -> ScoreResult<Vec<(&'static str, i32, i32)>> {
    let n = pitches.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let pcs: Vec<usize> = pitches.iter().map(|&p| p.rem_euclid(12) as usize).collect();
    let tonic_morph = key_signature_pc_to_step_id(key_fifths);

    let mut tonic_assign = [[0usize; 12]; 12];
    for t in 0..12 {
        let tm = tonic_morph[t];
        for c in 0..12 {
            let delta = (c as i32 - t as i32).rem_euclid(12) as usize;
            tonic_assign[t][c] = ((tm + PS13_MORPH_INT[delta]).rem_euclid(7)) as usize;
        }
    }

    let mut prefix = vec![[0.0f64; 12]; n + 1];
    for (i, &c) in pcs.iter().enumerate() {
        prefix[i + 1] = prefix[i];
        prefix[i + 1][c] += 1.0;
    }

    let mut chosen_morphs = vec![0i32; n];
    for i in 0..n {
        let lo = ((i as isize) - k_pre).max(0).min(n as isize) as usize;
        let hi = ((i as isize) + k_post).max(0).min(n as isize) as usize;
        let c = pcs[i];
        let mut morph_scores = [0.0f64; 7];
        for t in 0..12 {
            let cnt_t = prefix[hi][t] - prefix[lo][t];
            morph_scores[tonic_assign[t][c]] += cnt_t;
        }
        morph_scores[tonic_morph[c] as usize] += key_prior_weight;
        chosen_morphs[i] = argmax_first_f64(&morph_scores).unwrap_or(0) as i32;
    }

    // Pass 2: Meredith-style neighbor / passing-note local consistency pass
    if n >= 3 {
        for i in 1..(n - 1) {
            let p_prev = pitches[i - 1];
            let p_cur = pitches[i];
            let p_next = pitches[i + 1];
            if p_prev == p_next && (p_cur - p_prev).abs() == 1 {
                let m_surr = chosen_morphs[i - 1];
                let m_cur = chosen_morphs[i];
                if m_cur == m_surr {
                    let delta = if p_cur > p_prev { 1 } else { -1 };
                    let cand_m = (m_surr + delta).rem_euclid(7);
                    let (_, cand_alt, _) = morph_to_spelling(p_cur, cand_m);
                    if cand_alt.abs() <= 1 {
                        chosen_morphs[i] = cand_m;
                    }
                }
            }
        }
    }

    let out = pitches
        .iter()
        .zip(chosen_morphs.iter())
        .map(|(&p, &m)| morph_to_spelling(p, m))
        .collect();
    Ok(out)
}

//! Temperley key signature estimation, pitch-class tables, and spelling helpers.

use score_domain::events::NoteEvent;
use score_domain::vocabulary::{DIATONIC_STEPS, STEP_NATURAL_PC};

/// Temperley (1999) CBMS major profile.
pub const MAJOR_PROFILE: [f64; 12] = [
    5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0,
];

/// Temperley (1999) CBMS minor profile.
pub const MINOR_PROFILE: [f64; 12] = [
    5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0,
];

/// Tonic pitch class (0=C..11=B) -> standard major key signature fifths in `[-6, +6]`.
pub const MAJOR_PC_TO_FIFTHS: [i32; 12] = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5];

/// Tonic pitch class (0=C..11=B) -> standard minor key signature fifths in `[-6, +5]`.
pub const MINOR_PC_TO_FIFTHS: [i32; 12] = [-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2];

/// Standard written fifths for each signature class `(fifths % 12)` in `0..12`.
pub const SIG_CLASS_TO_FIFTHS_STD: [i32; 12] = [0, 1, 2, 3, 4, 5, 6, -5, -4, -3, -2, -1];

/// Canonical 24 tonal states: `0..12` = major (tonic `0..11`), `12..24` = minor (tonic `0..11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyState {
    pub tonic: usize,
    pub is_minor: bool,
    pub fifths: i32,
    pub sig_class: usize,
}

impl KeyState {
    #[inline]
    pub fn mode_str(&self) -> &'static str {
        if self.is_minor {
            "minor"
        } else {
            "major"
        }
    }
}

/// All 24 major/minor key states ordered `[major(0..12), minor(0..12)]`.
pub const KEY_STATES: [KeyState; 24] = build_key_states();

const fn build_key_states() -> [KeyState; 24] {
    let mut out = [KeyState {
        tonic: 0,
        is_minor: false,
        fifths: 0,
        sig_class: 0,
    }; 24];
    let mut t = 0usize;
    while t < 12 {
        let f_maj = MAJOR_PC_TO_FIFTHS[t];
        out[t] = KeyState {
            tonic: t,
            is_minor: false,
            fifths: f_maj,
            sig_class: f_maj.rem_euclid(12) as usize,
        };
        let f_min = MINOR_PC_TO_FIFTHS[t];
        out[12 + t] = KeyState {
            tonic: t,
            is_minor: true,
            fifths: f_min,
            sig_class: f_min.rem_euclid(12) as usize,
        };
        t += 1;
    }
    out
}

fn zero_mean_unit_profile(profile: &[f64; 12]) -> [f64; 12] {
    let mean = profile.iter().sum::<f64>() / 12.0;
    let mut centered = [0.0f64; 12];
    let mut norm_sq = 0.0f64;
    for i in 0..12 {
        let v = profile[i] - mean;
        centered[i] = v;
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        for v in &mut centered {
            *v /= norm;
        }
    }
    centered
}

/// Return `[24][12]` unit-norm zero-mean Temperley profiles for all 24 major/minor keys.
pub fn normalized_key_profiles() -> [[f64; 12]; 24] {
    let maj = zero_mean_unit_profile(&MAJOR_PROFILE);
    let min = zero_mean_unit_profile(&MINOR_PROFILE);
    let mut profs = [[0.0f64; 12]; 24];
    for tonic in 0..12 {
        for j in 0..12 {
            let dst = (j + tonic) % 12;
            profs[tonic][dst] = maj[j];
            profs[12 + tonic][dst] = min[j];
        }
    }
    profs
}

/// Estimate global key signature `(fifths, mode)` using duration-capped Temperley profiles.
pub fn estimate_key_signature(notes: &[NoteEvent]) -> (i32, &'static str) {
    if notes.is_empty() {
        return (0, "major");
    }

    let mut pc_weights = [0.0f64; 12];
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for n in notes {
        if n.onset_sec < t_min {
            t_min = n.onset_sec;
        }
        if n.onset_sec > t_max {
            t_max = n.onset_sec;
        }
    }

    for n in notes {
        let dur = n.duration_sec().max(0.05).min(1.5);
        let vel = n.velocity.clamp(1, 127) as f64;
        let vel_w = 0.5 + 0.5 * (vel / 127.0);
        let bass_w = if n.pitch < 52 { 1.25 } else { 1.0 };
        let cadence_w = if n.onset_sec >= t_max - 2.0 || n.onset_sec <= t_min + 2.0 {
            1.5
        } else {
            1.0
        };
        let pc = n.pitch.rem_euclid(12) as usize;
        pc_weights[pc] += dur * vel_w * bass_w * cadence_w;
    }

    let sum_w: f64 = pc_weights.iter().sum();
    if sum_w <= 0.0 {
        return (0, "major");
    }

    let mean_w = sum_w / 12.0;
    let mut pc_norm = [0.0f64; 12];
    let mut norm_sq = 0.0f64;
    for i in 0..12 {
        let v = pc_weights[i] - mean_w;
        pc_norm[i] = v;
        norm_sq += v * v;
    }
    let pc_std = norm_sq.sqrt();
    if pc_std <= 1e-12 {
        return (0, "major");
    }

    let maj_norm = zero_mean_unit_profile(&MAJOR_PROFILE);
    let min_norm = zero_mean_unit_profile(&MINOR_PROFILE);

    let mut best_score = f64::NEG_INFINITY;
    let mut best_fifths = 0_i32;
    let mut best_mode: &'static str = "major";
    let mut best_is_minor = false;

    const TIE_EPS: f64 = 1e-12;
    let mut consider = |corr: f64, fifths: i32, mode: &'static str, is_minor: bool| {
        let beats_score = corr > best_score + TIE_EPS;
        let near_tie = (corr - best_score).abs() <= TIE_EPS;
        let wins_tie = near_tie
            && (fifths.abs(), is_minor, fifths < 0)
                < (best_fifths.abs(), best_is_minor, best_fifths < 0);
        if beats_score || wins_tie {
            best_score = corr;
            best_fifths = fifths;
            best_mode = mode;
            best_is_minor = is_minor;
        }
    };

    for tonic in 0..12 {
        let mut maj_corr = 0.0f64;
        let mut min_corr = 0.0f64;
        for j in 0..12 {
            let rot_j = pc_norm[(j + tonic) % 12] / pc_std;
            maj_corr += rot_j * maj_norm[j];
            min_corr += rot_j * min_norm[j];
        }
        consider(maj_corr, MAJOR_PC_TO_FIFTHS[tonic], "major", false);
        consider(min_corr, MINOR_PC_TO_FIFTHS[tonic], "minor", true);
    }

    (best_fifths, best_mode)
}

/// Map signature pitch-class collection `sig_class in 0..12` to written fifths in `[-7, +7]`.
pub fn resolve_written_fifths(
    sig_class: usize,
    mode: &str,
    initial_key: Option<(i32, &str)>,
    neighbor_fifths: Option<i32>,
) -> i32 {
    if let Some((init_f, _)) = initial_key {
        if init_f.rem_euclid(12) as usize == sig_class {
            return init_f.clamp(-7, 7);
        }
    }
    if sig_class == 6 {
        if let Some(nbr) = neighbor_fifths {
            return if nbr >= 0 { 6 } else { -6 };
        }
        return if mode == "major" { 6 } else { -6 };
    }
    SIG_CLASS_TO_FIFTHS_STD[sig_class % 12]
}

/// Return a boolean mask of the 7 diatonic pitch classes for key signature `fifths in [-7, +7]`.
pub fn key_sig_pc_set(fifths: i32) -> [bool; 12] {
    let f = fifths.clamp(-7, 7);
    let mut mask = [false; 12];
    for t in (f - 1)..(f + 6) {
        let pc = (7 * t).rem_euclid(12) as usize;
        mask[pc] = true;
    }
    mask
}

/// Return active key-signature alteration per diatonic step (`0=C..6=B`) for `fifths in [-7, +7]`.
pub fn key_sig_alters(fifths: i32) -> [i32; 7] {
    const SHARP_STEPS: [usize; 7] = [3, 0, 4, 1, 5, 2, 6]; // F, C, G, D, A, E, B
    const FLAT_STEPS: [usize; 7] = [6, 2, 5, 1, 4, 0, 3]; // B, E, A, D, G, C, F
    let mut alters = [0i32; 7];
    let f = fifths.clamp(-7, 7);
    if f > 0 {
        for &step_id in SHARP_STEPS.iter().take(f as usize) {
            alters[step_id] = 1;
        }
    } else if f < 0 {
        for &step_id in FLAT_STEPS.iter().take((-f) as usize) {
            alters[step_id] = -1;
        }
    }
    alters
}

/// Build a line-of-fifths centered pitch-class -> diatonic step ID (`0=C..6=B`) table.
pub fn key_signature_pc_to_step_id(key_fifths: i32) -> [i32; 12] {
    let mut pc_to_morph = [0i32; 12];
    for tpc in (key_fifths - 5)..(key_fifths + 7) {
        let pc = (7 * tpc).rem_euclid(12) as usize;
        let morph = (4 * tpc).rem_euclid(7);
        pc_to_morph[pc] = morph;
    }
    pc_to_morph
}

/// Convert `(midi_pitch, morph in 0..7)` to `(step, alter, octave)`, clamping rare `|alter| > 2`.
pub fn morph_to_spelling(midi_pitch: i32, morph: i32) -> (&'static str, i32, i32) {
    let mut m = morph.rem_euclid(7) as usize;
    let pc = midi_pitch.rem_euclid(12);
    let nat_pc = STEP_NATURAL_PC[m];
    let mut diff = (pc - nat_pc).rem_euclid(12);
    if diff > 6 {
        diff -= 12;
    }
    if diff.abs() > 2 {
        for alt_m in 0..7 {
            let mut d2 = (pc - STEP_NATURAL_PC[alt_m]).rem_euclid(12);
            if d2 > 6 {
                d2 -= 12;
            }
            if d2.abs() <= 1 {
                m = alt_m;
                diff = d2;
                break;
            }
        }
    }
    let step = DIATONIC_STEPS[m];
    let octave = (midi_pitch - diff).div_euclid(12) - 1;
    (step, diff, octave)
}

/// Convert `(midi_pitch, morph in 0..7)` to `(step, alter, octave)` if `|alter| <= 2`, else `None`.
pub fn morph_to_exact_spelling(midi_pitch: i32, morph: i32) -> Option<(&'static str, i32, i32)> {
    let m = morph.rem_euclid(7) as usize;
    let pc = midi_pitch.rem_euclid(12);
    let nat_pc = STEP_NATURAL_PC[m];
    let mut diff = (pc - nat_pc).rem_euclid(12);
    if diff > 6 {
        diff -= 12;
    }
    if diff.abs() > 2 {
        return None;
    }
    let step = DIATONIC_STEPS[m];
    let octave = (midi_pitch - diff).div_euclid(12) - 1;
    Some((step, diff, octave))
}

/// Return `(pitch_class, step, alter)` for the raised harmonic-minor leading tone `#7`.
pub fn minor_leading_tone_spelling(key_fifths: i32) -> (i32, &'static str, i32) {
    let f = key_fifths.clamp(-7, 7);
    let tpc = f + 8;
    let pc = (7 * tpc).rem_euclid(12);
    let step = DIATONIC_STEPS[(4 * tpc).rem_euclid(7) as usize];
    let alter = (tpc + 1).div_euclid(7);
    (pc, step, alter)
}

/// Convert diatonic step name (`"C".."B"`) to morph index `0..7`.
#[inline]
pub fn step_to_morph_id(step: &str) -> Option<usize> {
    match step {
        "C" => Some(0),
        "D" => Some(1),
        "E" => Some(2),
        "F" => Some(3),
        "G" => Some(4),
        "A" => Some(5),
        "B" => Some(6),
        _ => None,
    }
}

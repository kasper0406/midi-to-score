use crate::numeric::{argmin_first_f64, round_ties_even};

pub const FRAME_RATE_HZ: f64 = 50.0;
pub const FRAME_HOP_SEC: f64 = 1.0 / FRAME_RATE_HZ;
pub const M1_WINDOW_FRAMES: usize = 1536;
pub const M1_HOP_FRAMES: usize = 768;
pub const M1_STRIDE: usize = 2;
pub const M1_TOKENS: usize = M1_WINDOW_FRAMES / M1_STRIDE; // 768
pub const M1_INPUT_DIM: usize = 272;
pub const M1_CLUSTER_PERIODICITY_LAGS: usize = 12;
pub const M1_INPUT_DIM_V7: usize = M1_INPUT_DIM + M1_CLUSTER_PERIODICITY_LAGS; // 284
pub const M1_SLOW_COMB_LAGS: usize = 6;
pub const M1_INPUT_DIM_V13: usize = M1_INPUT_DIM_V7 + M1_SLOW_COMB_LAGS; // 290
pub const M1_GLOBAL_STRIDE: usize = 32;
pub const M1_GLOBAL_TOKENS: usize = 192;
pub const M1_GLOBAL_DIM: usize = 64;
pub const M1_GLOBAL_DIM_V13: usize = M1_GLOBAL_DIM + M1_SLOW_COMB_LAGS; // 70
pub const M1_EVENT_DIM: usize = 48;
pub const M1_EVENT_TOKENS_V13: usize = 512;
pub const M1_EVENT_TOKENS_LONG_BASE: usize = 1024;
pub const M1_CLUSTER_GAP_SEC: f64 = 0.030;
pub const M1_MAX_CLUSTER_SPAN_SEC: f64 = 0.075;
pub const SLOW_COMB_LAGS_50HZ: [usize; M1_SLOW_COMB_LAGS] = [132, 140, 149, 157, 167, 177];
pub const SLOW_COMB_WIN_HALF: usize = 200;

/// Canonical whole-piece inference buckets `(name, window_frames, max_events)` for `Model1Long`.
pub const M1_LONG_BUCKETS: [(&str, usize, usize); 4] = [
    ("XS", 3072, 1024),
    ("S", 6144, 1536),
    ("M", 12288, 3072),
    ("L", 20480, 4096),
];

pub const BM_MAX_BEATS: usize = 1024;
pub const BM_FEATURE_DIM: usize = 48;
pub const BM_FEATURE_DIM_V4: usize = 96;
pub const BM_FEATURE_DIM_V7: usize = 128;
pub const BM_FEATURE_DIM_RICH_138: usize = 138;

pub const EVENT_NO_EVENT: usize = 0;
pub const EVENT_OTHER_BEAT: usize = 1;
pub const EVENT_DOWNBEAT: usize = 2;
pub const NUM_EVENT_CLASSES: usize = 3;

pub const NUM_IBI_BINS: usize = 49;
pub const NUM_IBI_BINS_55: usize = 55;
pub const IBI_BASE_SEC: f64 = 0.625;
pub const IBI_BINS_PER_OCTAVE: f64 = 12.0;

pub const NUM_PULSE_GROUPINGS: usize = 10;
pub const PULSE_GROUPING_NAMES: [&str; NUM_PULSE_GROUPINGS] = [
    "2-sim", // 0
    "3-sim", // 1
    "4-sim", // 2
    "2-cmp", // 3
    "3-cmp", // 4
    "4-cmp", // 5
    "1-sim", // 6
    "5-sim", // 7
    "8-cmp", // 8
    "other", // 9
];
pub const PULSE_GROUPING_BEATS_PER_BAR: [i32; NUM_PULSE_GROUPINGS] = [2, 3, 4, 2, 3, 4, 1, 5, 8, 4];
pub const PULSE_GROUPING_IS_COMPOUND: [bool; NUM_PULSE_GROUPINGS] =
    [false, false, false, true, true, true, false, false, true, false];

pub const NUM_WRITTEN_TS: usize = 18;
pub const WRITTEN_TS_NAMES: [&str; NUM_WRITTEN_TS] = [
    "4/4",   // 0
    "3/4",   // 1
    "2/4",   // 2
    "6/8",   // 3
    "2/2",   // 4
    "12/8",  // 5
    "3/8",   // 6
    "9/8",   // 7
    "12/16", // 8
    "3/2",   // 9
    "6/4",   // 10
    "5/4",   // 11
    "5/8",   // 12
    "24/16", // 13
    "4/8",   // 14
    "4/2",   // 15
    "6/16",  // 16
    "other", // 17
];

pub const M2_WINDOW_NOTES: usize = 512;
pub const M2_STRIDE_NOTES: usize = 384;
pub const M2_OVERLAP_NOTES: usize = 128;
pub const M2_VOICE_LOOKBACK: usize = 32;
pub const M2_VOICE_LOGITS: usize = M2_VOICE_LOOKBACK + 2; // 34
pub const M2_PASS1_DIM: usize = 64;
pub const M2_PASS2_EXTRA_DIM: usize = 20;
pub const M2_PASS2_DIM: usize = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM; // 84
pub const M2_PASS2_EXTRA_DIM_V3: usize = 33;
pub const M2_PASS2_DIM_V3: usize = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V3; // 97
pub const M2_PASS2_EXTRA_DIM_V4: usize = 38;
pub const M2_PASS2_DIM_V4: usize = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V4; // 102
pub const M2_PASS2_EXTRA_DIM_V5: usize = 43;
pub const M2_PASS2_DIM_V5: usize = M2_PASS1_DIM + M2_PASS2_EXTRA_DIM_V5; // 107
pub const M2_PASS1_UNC_DIM: usize = 5;

pub const OTTAVA_LOCO: i32 = 0;
pub const OTTAVA_8VA: i32 = 1;
pub const OTTAVA_8VB: i32 = 2;
pub const NUM_OTTAVA_CLASSES: usize = 3;
pub const OTTAVA_CLASS_TO_SHIFT: [i32; 3] = [0, 1, -1];

pub const DIATONIC_STEPS: [&str; 7] = ["C", "D", "E", "F", "G", "A", "B"];
pub const STEP_NATURAL_PC: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
pub const NUM_SPELLING_STEPS: usize = 7;

pub const ONSET_OFFSET_BEATS: [f64; 27] = [
    -1.0,
    -0.875,
    -5.0 / 6.0,
    -0.75,
    -2.0 / 3.0,
    -0.625,
    -0.5,
    -0.375,
    -1.0 / 3.0,
    -0.25,
    -1.0 / 6.0,
    -0.125,
    -1.0 / 12.0,
    0.0,
    1.0 / 12.0,
    0.125,
    1.0 / 6.0,
    0.25,
    1.0 / 3.0,
    0.375,
    0.5,
    0.625,
    2.0 / 3.0,
    0.75,
    5.0 / 6.0,
    0.875,
    1.0,
];
pub const ONSET_CLASS_GRACE: usize = 27;
pub const ONSET_CLASS_FALLBACK: usize = 28;
pub const NUM_ONSET_CLASSES: usize = 29;

pub const DURATION_QUARTERS_VOCAB: [f64; 25] = [
    0.0625,      // 0: 64th
    1.0 / 12.0,  // 1: triplet 32nd
    0.125,       // 2: 32nd
    1.0 / 6.0,   // 3: triplet 16th
    0.25,        // 4: 16th
    1.0 / 3.0,   // 5: triplet 8th
    0.375,       // 6: dotted 16th
    0.5,         // 7: eighth
    2.0 / 3.0,   // 8: triplet quarter
    0.75,        // 9: dotted eighth
    1.0,         // 10: quarter
    1.25,        // 11: quarter + 16th
    4.0 / 3.0,   // 12: triplet half
    1.5,         // 13: dotted quarter
    1.75,        // 14: double-dotted quarter
    2.0,         // 15: half
    2.5,         // 16: half + eighth
    3.0,         // 17: dotted half
    3.5,         // 18: double-dotted half
    4.0,         // 19: whole
    4.5,         // 20: whole + eighth
    5.0,         // 21: whole + quarter
    6.0,         // 22: dotted whole
    8.0,         // 23: breve / 2 bars
    0.0,         // 24: grace / zero-dur
];
pub const NUM_DURATION_CLASSES: usize = 25;
pub const DOTTED_BINARY_DURATION_CLASSES: [usize; 7] = [6, 9, 13, 14, 17, 18, 22];

pub fn ibi_bin_centers_f32() -> [f32; NUM_IBI_BINS] {
    let mut out = [0.0_f32; NUM_IBI_BINS];
    for k in 0..NUM_IBI_BINS {
        let exp = (k as f64 - 24.0) / IBI_BINS_PER_OCTAVE;
        out[k] = (IBI_BASE_SEC * 2.0_f64.powf(exp)) as f32;
    }
    out
}

pub fn ibi_bin_centers_55_f64() -> [f64; NUM_IBI_BINS_55] {
    let mut out = [0.0_f64; NUM_IBI_BINS_55];
    for k in 0..NUM_IBI_BINS_55 {
        let exp = (k as f64 - 24.0) / IBI_BINS_PER_OCTAVE;
        out[k] = IBI_BASE_SEC * 2.0_f64.powf(exp);
    }
    out
}

pub fn ibi_sec_to_bin(ibi_sec: f64) -> usize {
    let min_v = (IBI_BASE_SEC * 2.0_f64.powf(-24.0 / IBI_BINS_PER_OCTAVE)) as f32 as f64;
    let max_v = (IBI_BASE_SEC * 2.0_f64.powf(24.0 / IBI_BINS_PER_OCTAVE)) as f32 as f64;
    let val = ibi_sec.clamp(min_v, max_v);
    let idx = round_ties_even(24.0 + IBI_BINS_PER_OCTAVE * (val / IBI_BASE_SEC).log2()) as isize;
    idx.clamp(0, (NUM_IBI_BINS - 1) as isize) as usize
}

pub fn pulse_grouping_id(name: &str) -> Option<usize> {
    PULSE_GROUPING_NAMES.iter().position(|&n| n == name)
}

pub fn written_ts_id(name: &str) -> Option<usize> {
    WRITTEN_TS_NAMES.iter().position(|&n| n == name)
}

pub fn parse_ts_label(label: &str) -> Option<(i32, i32)> {
    let trimmed = label.trim();
    let (n_s, d_s) = trimmed.split_once('/')?;
    let n: i32 = n_s.trim().parse().ok()?;
    let d: i32 = d_s.trim().parse().ok()?;
    Some((n, d))
}

#[inline]
pub fn ts_is_compound(num: i32, den: i32) -> bool {
    matches!(num, 6 | 9 | 12 | 24) && matches!(den, 8 | 16)
}

#[inline]
pub fn ts_beats_per_bar(num: i32, den: i32) -> i32 {
    if ts_is_compound(num, den) {
        num / 3
    } else {
        num
    }
}

#[inline]
pub fn ts_quarters_per_beat(num: i32, den: i32) -> f64 {
    if ts_is_compound(num, den) {
        3.0 * (4.0 / (den as f64))
    } else {
        4.0 / (den as f64)
    }
}

#[inline]
pub fn ts_quarters_per_bar(num: i32, den: i32) -> f64 {
    (num as f64) * (4.0 / (den as f64))
}

pub fn ts_to_pulse_grouping_id(num: i32, den: i32, annotated_bpb: Option<i32>) -> usize {
    let bpb = match annotated_bpb {
        Some(v) if v > 0 => v,
        _ => ts_beats_per_bar(num, den),
    };
    let is_cmp = ts_is_compound(num, den) || (matches!(num, 6 | 9 | 12 | 24) && num == 3 * bpb);
    let key = if is_cmp {
        match bpb {
            2 => "2-cmp",
            3 => "3-cmp",
            4 => "4-cmp",
            8 => "8-cmp",
            _ => "other",
        }
    } else {
        match bpb {
            1 => "1-sim",
            2 => "2-sim",
            3 => "3-sim",
            4 => "4-sim",
            5 => "5-sim",
            _ => "other",
        }
    };
    pulse_grouping_id(key).unwrap_or(9)
}

pub fn ts_to_written_id(num: i32, den: i32) -> usize {
    let label = format!("{num}/{den}");
    written_ts_id(&label).unwrap_or(17)
}

pub fn compatible_written_ts_ids(pulse_grouping_id: usize) -> Vec<usize> {
    let name = PULSE_GROUPING_NAMES.get(pulse_grouping_id).copied().unwrap_or("other");
    let labels: &[&str] = match name {
        "2-sim" => &["2/4", "2/2"],
        "3-sim" => &["3/4", "3/8", "3/2"],
        "4-sim" => &["4/4", "4/8", "4/2"],
        "2-cmp" => &["6/8", "6/4", "6/16"],
        "3-cmp" => &["9/8"],
        "4-cmp" => &["12/8", "12/16"],
        "1-sim" => &["3/8", "2/4"],
        "5-sim" => &["5/4", "5/8"],
        "8-cmp" => &["24/16"],
        _ => &["4/4", "other"],
    };
    labels.iter().filter_map(|lbl| written_ts_id(lbl)).collect()
}

pub fn written_ts_quarters_per_beat(ts_id: usize, pulse_grouping_id: Option<usize>) -> f64 {
    let label = WRITTEN_TS_NAMES.get(ts_id).copied().unwrap_or("other");
    if label == "other" {
        return match pulse_grouping_id {
            Some(gid) if gid < NUM_PULSE_GROUPINGS && PULSE_GROUPING_IS_COMPOUND[gid] => 1.5,
            _ => 1.0,
        };
    }
    let (num, den) = parse_ts_label(label).unwrap_or((4, 4));
    if let Some(gid) = pulse_grouping_id {
        if gid < NUM_PULSE_GROUPINGS {
            let bpb = PULSE_GROUPING_BEATS_PER_BAR[gid];
            if bpb > 0 {
                return ts_quarters_per_bar(num, den) / (bpb as f64);
            }
        }
    }
    ts_quarters_per_beat(num, den)
}

#[inline]
pub fn ottava_shift_to_class(ottava_shift: i32) -> i32 {
    if ottava_shift > 0 {
        OTTAVA_8VA
    } else if ottava_shift < 0 {
        OTTAVA_8VB
    } else {
        OTTAVA_LOCO
    }
}

pub fn spelling_step_to_alter_octave(midi_pitch: i32, step_id: i32) -> (&'static str, i32, i32) {
    let sid = step_id.rem_euclid(7) as usize;
    let step = DIATONIC_STEPS[sid];
    let nat_pc = STEP_NATURAL_PC[sid];
    let pc = midi_pitch.rem_euclid(12);
    let diff = (pc - nat_pc + 6).rem_euclid(12) - 6;
    let octave = (midi_pitch - diff - nat_pc).div_euclid(12) - 1;
    (step, diff, octave)
}

pub fn nearest_onset_class(delta_beat: f64, is_grace: bool) -> usize {
    if is_grace {
        return ONSET_CLASS_GRACE;
    }
    if delta_beat.abs() > 1.15 {
        return ONSET_CLASS_FALLBACK;
    }
    let errs: Vec<f64> = ONSET_OFFSET_BEATS.iter().map(|&v| (v - delta_beat).abs()).collect();
    argmin_first_f64(&errs).unwrap_or(0)
}

pub fn nearest_duration_class(dur_quarter: f64) -> usize {
    if dur_quarter <= 0.02 {
        return NUM_DURATION_CLASSES - 1;
    }
    let log_q = dur_quarter.max(0.04).log2();
    let errs: Vec<f64> = DURATION_QUARTERS_VOCAB[..NUM_DURATION_CLASSES - 1]
        .iter()
        .map(|&dq| (dq.log2() - log_q).abs())
        .collect();
    argmin_first_f64(&errs).unwrap_or(0)
}

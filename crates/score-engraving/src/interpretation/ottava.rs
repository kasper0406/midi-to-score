//! Deterministic octave-bracket (`8va` / `8vb`) span estimator for MusicXML 3.1 piano scores.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use score_domain::events::QuantizedNote;
use score_domain::numeric::{median_f64, round_ties_even};
use serde::{Deserialize, Serialize};

use super::{MeasureLayout, DIVISIONS_PER_QUARTER};

pub const DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA: f64 = 0.75;
pub const DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB: f64 = 1.25;
pub const DEFAULT_OTTAVA_NEURAL_WEIGHT: f64 = DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA;
pub const DEFAULT_OTTAVA_COST_8VA: f64 = 1.15;
pub const DEFAULT_OTTAVA_COST_8VB: f64 = 1.65;
pub const DEFAULT_OTTAVA_BIAS_8VA: f64 = 0.0;
pub const DEFAULT_OTTAVA_BIAS_8VB: f64 = 0.0;

/// An 8va sopra (`down`) or 8vb bassa (`up`) bracket span on one staff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OttavaSpan {
    pub staff: i32,
    pub start_measure: i32,
    pub start_div: i32,
    pub end_measure: i32,
    pub end_div: i32,
    pub shift_type: String, // "down" (8va sopra) | "up" (8vb bassa)
    pub size: i32,
}

/// Per-bar clef regime segment `(start_bar_0based, end_bar_0based, clef)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClefSegment {
    pub start_bar: i32,
    pub end_bar: i32,
    pub clef: String,
}

/// Configuration controlling `8va` / `8vb` Viterbi span estimation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OttavaConfig {
    pub min_notes: usize,
    pub min_quarters: f64,
    pub treble_min_pitch: i32,
    pub treble_high_median: i32,
    pub treble_high_peak: i32,
    pub bass_max_pitch: i32,
    pub bass_low_median: i32,
    pub bass_low_trough: i32,
    pub switch_cost: f64,
    pub neural_weight: Option<f64>,
    pub neural_weight_8va: Option<f64>,
    pub neural_weight_8vb: Option<f64>,
    pub cost_8va: f64,
    pub cost_8vb: f64,
    pub bias_8va: f64,
    pub bias_8vb: f64,
}

impl Default for OttavaConfig {
    fn default() -> Self {
        Self {
            min_notes: 4,
            min_quarters: 1.5,
            treble_min_pitch: 72,
            treble_high_median: 86,
            treble_high_peak: 88,
            bass_max_pitch: 48,
            bass_low_median: 31,
            bass_low_trough: 31,
            switch_cost: 4.0,
            neural_weight: None,
            neural_weight_8va: None,
            neural_weight_8vb: None,
            cost_8va: DEFAULT_OTTAVA_COST_8VA,
            cost_8vb: DEFAULT_OTTAVA_COST_8VB,
            bias_8va: DEFAULT_OTTAVA_BIAS_8VA,
            bias_8vb: DEFAULT_OTTAVA_BIAS_8VB,
        }
    }
}

/// Return a non-aliased `{note_id: [p_loco, p_8va, p_8vb]}` copy keeping finite entries,
/// optionally filtered to `surviving_ids`.
pub fn clone_note_ottava_probs(
    raw_map: &HashMap<String, [f64; 3]>,
    surviving_ids: Option<&HashSet<String>>,
) -> HashMap<String, [f64; 3]> {
    let mut out = HashMap::with_capacity(raw_map.len());
    for (nid, &vals) in raw_map {
        if let Some(keep) = surviving_ids {
            if !keep.contains(nid) {
                continue;
            }
        }
        if vals.iter().all(|v| v.is_finite()) {
            out.insert(nid.clone(), vals);
        }
    }
    out
}

/// Resolve a non-aliased ottava probability map from primary field or metadata fallback.
pub fn resolve_note_ottava_probs(
    primary: Option<&HashMap<String, [f64; 3]>>,
    metadata_fallback: Option<&HashMap<String, [f64; 3]>>,
) -> Option<HashMap<String, [f64; 3]>> {
    if let Some(p) = primary.filter(|m| !m.is_empty()) {
        return Some(clone_note_ottava_probs(p, None));
    }
    if let Some(m) = metadata_fallback.filter(|m| !m.is_empty()) {
        return Some(clone_note_ottava_probs(m, None));
    }
    None
}

#[inline]
fn step_to_diatonic(step: &str) -> Option<i32> {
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

#[inline]
fn step_to_pc(step: &str) -> Option<i32> {
    match step {
        "C" => Some(0),
        "D" => Some(2),
        "E" => Some(4),
        "F" => Some(5),
        "G" => Some(7),
        "A" => Some(9),
        "B" => Some(11),
        _ => None,
    }
}

#[inline]
fn pc_to_default_diatonic(pc: i32) -> i32 {
    // ("C",0),("C#",0),("D",1),("Eb",2),("E",2),("F",3),("F#",3),("G",4),("Ab",5),("A",5),("Bb",6),("B",6)
    const MAP: [i32; 12] = [0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6];
    MAP[pc.rem_euclid(12) as usize]
}

/// Resolve diatonic step index (`C4 = 28`), trusting spelled fields only when they reconstruct `pitch`.
pub fn resolve_diatonic(pitch: i32, step: &str, alter: i32, octave: i32) -> i32 {
    if let (Some(pc), Some(diat)) = (step_to_pc(step), step_to_diatonic(step)) {
        if (-2..=2).contains(&alter) && 12 * (octave + 1) + pc + alter == pitch {
            return octave * 7 + diat;
        }
    }
    let def_oct = pitch.div_euclid(12) - 1;
    def_oct * 7 + pc_to_default_diatonic(pitch)
}

#[inline]
fn ledger_lines(diatonic: i32, clef: &str) -> i32 {
    let (bottom, top) = if clef == "bass" { (18, 26) } else { (30, 38) };
    if diatonic > top {
        (diatonic - top) / 2
    } else if diatonic < bottom {
        (bottom - diatonic) / 2
    } else {
        0
    }
}

/// Lookup clef name for 0-based bar index from per-staff clef segments.
pub fn clef_for_bar(
    bar_0based: i32,
    default_clef: &str,
    clef_segs: Option<&[ClefSegment]>,
) -> String {
    let Some(segs) = clef_segs else {
        return default_clef.to_string();
    };
    if segs.is_empty() {
        return default_clef.to_string();
    }
    for seg in segs {
        if seg.start_bar <= bar_0based && bar_0based < seg.end_bar {
            return seg.clef.clone();
        }
    }
    segs[segs.len() - 1].clef.clone()
}

#[derive(Debug, Clone, Copy)]
struct StaffNote {
    on_d: i32,
    end_d: i32,
    pitch: i32,
    diatonic: i32,
    llr_8va: f64,
    llr_8vb: f64,
}

#[derive(Debug, Clone, Copy)]
struct StaffGrace {
    on_d: i32,
    pitch: i32,
    diatonic: i32,
    llr_8va: f64,
    llr_8vb: f64,
}

#[derive(Debug, Clone)]
struct IntervalCell {
    a: i32,
    b: i32,
    clef: String,
    dur_beats: f64,
    is_silent: bool,
    cost_norm: f64,
    cost_ott: f64,
    hard_cut_before: bool,
}

fn decode_staff_ottava_runs(cells: &[IntervalCell], switch_cost: f64) -> Vec<(usize, usize)> {
    let n = cells.len();
    if n == 0 {
        return Vec::new();
    }
    let half_sw = 0.5 * switch_cost.max(0.0);
    let inf = 1e18_f64;

    let mut dp0 = vec![0.0_f64; n];
    let mut dp1 = vec![0.0_f64; n];
    let mut back0 = vec![0_u8; n];
    let mut back1 = vec![0_u8; n];

    dp0[0] = cells[0].cost_norm;
    dp1[0] = if cells[0].cost_ott < 1e11 {
        cells[0].cost_ott + half_sw
    } else {
        inf
    };

    let eps = 1e-11;
    for i in 1..n {
        let c = &cells[i];
        let prev_c = &cells[i - 1];
        let clef_mismatch = c.clef != prev_c.clef;
        if c.hard_cut_before || clef_mismatch {
            let open_prev1 = dp1[i - 1] + half_sw;
            let (prev_best, prev_st) = if dp0[i - 1] <= open_prev1 + eps {
                (dp0[i - 1].min(open_prev1), 0_u8)
            } else {
                (open_prev1, 1_u8)
            };
            dp0[i] = prev_best + c.cost_norm;
            back0[i] = prev_st;
            if c.cost_ott < 1e11 {
                dp1[i] = prev_best + half_sw + c.cost_ott;
                back1[i] = prev_st;
            } else {
                dp1[i] = inf;
                back1[i] = 0;
            }
            continue;
        }

        let stay0 = dp0[i - 1] + c.cost_norm;
        let close0 = dp1[i - 1] + half_sw + c.cost_norm;
        if close0 < stay0 - eps {
            dp0[i] = close0;
            back0[i] = 1;
        } else {
            dp0[i] = stay0;
            back0[i] = 0;
        }

        if c.cost_ott >= 1e11 {
            dp1[i] = inf;
            back1[i] = 0;
        } else {
            let open1 = dp0[i - 1] + half_sw + c.cost_ott;
            let stay1 = dp1[i - 1] + c.cost_ott;
            if stay1 <= open1 + eps {
                dp1[i] = stay1;
                back1[i] = 1;
            } else {
                dp1[i] = open1;
                back1[i] = 0;
            }
        }
    }

    let end0 = dp0[n - 1];
    let end1 = dp1[n - 1] + half_sw;
    let mut cur_st: u8 = if end1 < end0 - eps { 1 } else { 0 };

    let mut states = vec![0_u8; n];
    for i in (0..n).rev() {
        states[i] = cur_st;
        if i > 0 {
            cur_st = if cur_st == 1 { back1[i] } else { back0[i] };
        }
    }

    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < n {
        if states[i] == 1 {
            let mut j = i + 1;
            while j < n
                && states[j] == 1
                && !cells[j].hard_cut_before
                && cells[j].clef == cells[i].clef
            {
                j += 1;
            }
            runs.push((i, j));
            i = j;
        } else {
            i += 1;
        }
    }
    runs
}

#[inline]
fn note_llrs(
    use_neural: bool,
    probs_map: Option<&HashMap<String, [f64; 3]>>,
    note_id: &str,
) -> (f64, f64) {
    if !use_neural {
        return (0.0, 0.0);
    }
    let Some(map) = probs_map else {
        return (0.0, 0.0);
    };
    let Some(&[p0, p1, p2]) = map.get(note_id) else {
        return (0.0, 0.0);
    };
    let p_sum = p0 + p1 + p2;
    if !(p_sum > 0.0) {
        return (0.0, 0.0);
    }
    // Match Python's `max(1e-4, min(1.0, x))` clamping semantics cleanly.
    let clamp_prob = |v: f64| -> f64 {
        let ratio = v / p_sum;
        let m = if ratio < 1.0 { ratio } else { 1.0 };
        if m > 1e-4 { m } else { 1e-4 }
    };
    let q0 = clamp_prob(p0);
    let q1 = clamp_prob(p1);
    let q2 = clamp_prob(p2);
    let log_q0 = q0.ln();
    let llr_a = (q1.ln() - log_q0).clamp(-4.0, 4.0);
    let llr_b = (q2.ln() - log_q0).clamp(-4.0, 4.0);
    (llr_a, llr_b)
}

/// Estimate deterministic `8va` (`down` on treble) and `8vb` (`up` on bass) spans.
pub fn estimate_ottava_spans(
    qnotes: &[QuantizedNote],
    clef_segments: Option<&BTreeMap<i32, Vec<ClefSegment>>>,
    measure_layout: &MeasureLayout,
    blocked_boundary_divs: Option<&[i32]>,
    note_ottava_probs: Option<&HashMap<String, [f64; 3]>>,
    config: &OttavaConfig,
) -> Vec<OttavaSpan> {
    let first_m = measure_layout.first_measure;
    let last_m = measure_layout.last_measure;
    if qnotes.is_empty() || last_m < first_m {
        return Vec::new();
    }

    let total_start = measure_layout.start(first_m);
    let total_divs = measure_layout.total_divs;
    if total_divs <= total_start {
        return Vec::new();
    }

    let blocked: BTreeSet<i32> = blocked_boundary_divs
        .unwrap_or(&[])
        .iter()
        .copied()
        .filter(|&b| total_start < b && b < total_divs)
        .collect();

    let eff_w_8va = config
        .neural_weight_8va
        .or(config.neural_weight)
        .unwrap_or(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VA);
    let eff_w_8vb = config
        .neural_weight_8vb
        .or(config.neural_weight)
        .unwrap_or(DEFAULT_OTTAVA_NEURAL_WEIGHT_8VB);
    let use_neural = note_ottava_probs.is_some_and(|m| !m.is_empty())
        && (eff_w_8va != 0.0 || eff_w_8vb != 0.0);

    let mut non_grace_s1 = Vec::new();
    let mut non_grace_s2 = Vec::new();
    let mut grace_s1 = Vec::new();
    let mut grace_s2 = Vec::new();

    for nt in qnotes {
        if nt.staff != 1 && nt.staff != 2 {
            continue;
        }
        let diat = resolve_diatonic(nt.pitch, &nt.step, nt.alter, nt.octave);
        let pitch = nt.pitch;
        let (llr_a, llr_b) = note_llrs(use_neural, note_ottava_probs, &nt.note_id);
        let on_d = (round_ties_even(nt.onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32)
            .clamp(total_start, total_divs - 1);
        if nt.is_grace {
            let g = StaffGrace {
                on_d,
                pitch,
                diatonic: diat,
                llr_8va: llr_a,
                llr_8vb: llr_b,
            };
            if nt.staff == 1 {
                grace_s1.push(g);
            } else {
                grace_s2.push(g);
            }
        } else {
            let dur_d =
                (round_ties_even(nt.duration_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32)
                    .max(1);
            let mut end_d = total_divs.min(on_d + dur_d);
            if end_d <= on_d {
                end_d = total_divs.min(on_d + 1);
            }
            let sn = StaffNote {
                on_d,
                end_d,
                pitch,
                diatonic: diat,
                llr_8va: llr_a,
                llr_8vb: llr_b,
            };
            if nt.staff == 1 {
                non_grace_s1.push(sn);
            } else {
                non_grace_s2.push(sn);
            }
        }
    }

    let mut out_spans = Vec::new();
    let staff_inputs = [
        (1_i32, "treble", non_grace_s1, grace_s1),
        (2_i32, "bass", non_grace_s2, grace_s2),
    ];

    for (staff, def_clef, mut staff_notes, mut staff_graces) in staff_inputs {
        staff_notes.sort_by(|a, b| {
            a.on_d
                .cmp(&b.on_d)
                .then_with(|| a.end_d.cmp(&b.end_d))
                .then_with(|| a.pitch.cmp(&b.pitch))
        });
        staff_graces.sort_by(|a, b| a.on_d.cmp(&b.on_d).then_with(|| a.pitch.cmp(&b.pitch)));
        if staff_notes.len() < config.min_notes {
            continue;
        }

        let raw_c_segs = clef_segments.and_then(|m| m.get(&staff)).map(Vec::as_slice);
        let n_measures = (last_m - first_m + 1) as usize;
        let mut clef_by_m = Vec::with_capacity(n_measures);
        for m in first_m..=last_m {
            clef_by_m.push(clef_for_bar((m - 1).max(0), def_clef, raw_c_segs));
        }

        let mut hard_cuts = blocked.clone();
        for m_idx in 1..n_measures {
            if clef_by_m[m_idx] != clef_by_m[m_idx - 1] {
                hard_cuts.insert(measure_layout.starts[m_idx]);
            }
        }

        let mut cand_bps = BTreeSet::new();
        cand_bps.insert(total_start);
        cand_bps.insert(total_divs);
        cand_bps.extend(hard_cuts.iter().copied());
        for m_idx in 0..n_measures {
            cand_bps.insert(measure_layout.starts[m_idx]);
            cand_bps.insert(measure_layout.ends[m_idx]);
        }
        for n in &staff_notes {
            cand_bps.insert(n.on_d);
            cand_bps.insert(n.end_d);
        }
        for g in &staff_graces {
            cand_bps.insert(g.on_d);
        }

        let mut safe_bps = Vec::new();
        let mut n_idx_bp = 0usize;
        let mut active_bp: Vec<StaffNote> = Vec::new();
        for t in cand_bps {
            while n_idx_bp < staff_notes.len() && staff_notes[n_idx_bp].on_d < t {
                if staff_notes[n_idx_bp].end_d > t {
                    active_bp.push(staff_notes[n_idx_bp]);
                }
                n_idx_bp += 1;
            }
            active_bp.retain(|n| n.end_d > t);
            if t <= total_start || t >= total_divs || hard_cuts.contains(&t) || active_bp.is_empty()
            {
                safe_bps.push(t);
            }
        }

        if safe_bps.len() < 2 {
            continue;
        }

        let mut cells = Vec::with_capacity(safe_bps.len() - 1);
        let mut n_idx = 0usize;
        let mut g_idx = 0usize;
        let mut active: Vec<StaffNote> = Vec::new();

        for idx in 0..(safe_bps.len() - 1) {
            let a = safe_bps[idx];
            let b = safe_bps[idx + 1];
            if b <= a {
                continue;
            }
            let (m_a, _) = measure_layout.div_to_measure_rel(a);
            let raw_clef = &clef_by_m[(m_a - first_m) as usize];
            let clef_k = if raw_clef == "treble" || raw_clef == "bass" {
                raw_clef.as_str()
            } else {
                def_clef
            };
            let dur_beats = measure_layout.span_beats(a, b);
            let hard_cut_before = hard_cuts.contains(&a);

            while n_idx < staff_notes.len() && staff_notes[n_idx].on_d < b {
                if staff_notes[n_idx].end_d > a {
                    active.push(staff_notes[n_idx]);
                }
                n_idx += 1;
            }
            active.retain(|n| n.end_d > a);

            while g_idx < staff_graces.len() && staff_graces[g_idx].on_d < a {
                g_idx += 1;
            }
            let mut g_in = Vec::new();
            let mut gk = g_idx;
            while gk < staff_graces.len() && staff_graces[gk].on_d < b {
                g_in.push(staff_graces[gk]);
                gk += 1;
            }

            if active.is_empty() {
                let g_ok = if g_in.is_empty() {
                    true
                } else if clef_k == "treble" {
                    g_in.iter().map(|g| g.pitch).min().unwrap_or(i32::MAX)
                        >= config.treble_min_pitch
                } else {
                    g_in.iter().map(|g| g.pitch).max().unwrap_or(i32::MIN)
                        <= config.bass_max_pitch
                };
                let mut cost_ott = if g_ok && dur_beats <= 2.0 {
                    0.08 * dur_beats
                } else {
                    1e12
                };
                let w_dir = if clef_k == "treble" {
                    eff_w_8va
                } else {
                    eff_w_8vb
                };
                if use_neural && !g_in.is_empty() && cost_ott < 1e11 && w_dir != 0.0 {
                    let g_llr_sum: f64 = if clef_k == "treble" {
                        g_in.iter().map(|g| g.llr_8va).sum()
                    } else {
                        g_in.iter().map(|g| g.llr_8vb).sum()
                    };
                    let g_llr = g_llr_sum / (g_in.len() as f64);
                    cost_ott -= w_dir * dur_beats * g_llr;
                }
                cells.push(IntervalCell {
                    a,
                    b,
                    clef: clef_k.to_string(),
                    dur_beats,
                    is_silent: true,
                    cost_norm: 0.0,
                    cost_ott,
                    hard_cut_before,
                });
                continue;
            }

            let mut min_pitch = i32::MAX;
            let mut max_pitch = i32::MIN;
            let mut ll_norm_max = i32::MIN;
            let mut ll_norm_sum = 0i64;
            let mut ll_ott_max = i32::MIN;
            let mut ll_ott_sum = 0i64;
            let mut llr_sum = 0.0;
            let n_cell_usize = active.len() + g_in.len();

            for n in &active {
                min_pitch = min_pitch.min(n.pitch);
                max_pitch = max_pitch.max(n.pitch);
                let l_n = ledger_lines(n.diatonic, clef_k);
                let l_o = if clef_k == "treble" {
                    ledger_lines(n.diatonic - 7, "treble")
                } else {
                    ledger_lines(n.diatonic + 7, "bass")
                };
                ll_norm_max = ll_norm_max.max(l_n);
                ll_norm_sum += l_n as i64;
                ll_ott_max = ll_ott_max.max(l_o);
                ll_ott_sum += l_o as i64;
                llr_sum += if clef_k == "treble" {
                    n.llr_8va
                } else {
                    n.llr_8vb
                };
            }
            for g in &g_in {
                min_pitch = min_pitch.min(g.pitch);
                max_pitch = max_pitch.max(g.pitch);
                let l_n = ledger_lines(g.diatonic, clef_k);
                let l_o = if clef_k == "treble" {
                    ledger_lines(g.diatonic - 7, "treble")
                } else {
                    ledger_lines(g.diatonic + 7, "bass")
                };
                ll_norm_max = ll_norm_max.max(l_n);
                ll_norm_sum += l_n as i64;
                ll_ott_max = ll_ott_max.max(l_o);
                ll_ott_sum += l_o as i64;
                llr_sum += if clef_k == "treble" {
                    g.llr_8va
                } else {
                    g.llr_8vb
                };
            }

            let feasible = if clef_k == "treble" {
                min_pitch >= config.treble_min_pitch
            } else {
                max_pitch <= config.bass_max_pitch
            };
            let (dir_cost, dir_bias, w_dir) = if clef_k == "treble" {
                (config.cost_8va, config.bias_8va, eff_w_8va)
            } else {
                (config.cost_8vb, config.bias_8vb, eff_w_8vb)
            };
            let n_cell_f = n_cell_usize as f64;
            let norm_sc = 0.70 * (ll_norm_max as f64) + 0.30 * ((ll_norm_sum as f64) / n_cell_f);
            let mut ott_sc = 0.70 * (ll_ott_max as f64)
                + 0.30 * ((ll_ott_sum as f64) / n_cell_f)
                + dir_cost
                - dir_bias;
            if use_neural && feasible && w_dir != 0.0 {
                ott_sc -= w_dir * (llr_sum / n_cell_f);
            }
            cells.push(IntervalCell {
                a,
                b,
                clef: clef_k.to_string(),
                dur_beats,
                is_silent: false,
                cost_norm: dur_beats * norm_sc,
                cost_ott: if feasible { dur_beats * ott_sc } else { 1e12 },
                hard_cut_before,
            });
        }

        let runs = decode_staff_ottava_runs(&cells, config.switch_cost);
        let mut staff_raw_spans: Vec<(i32, i32, &'static str)> = Vec::new();
        for (rs, re) in runs {
            let mut sub_runs: Vec<(usize, usize)> = Vec::new();
            let mut cur_s: Option<usize> = None;
            let mut silent_acc = 0.0;
            let mut last_sound_idx: Option<usize> = None;

            for (k, c) in cells.iter().enumerate().take(re).skip(rs) {
                if !c.is_silent {
                    if cur_s.is_none() {
                        cur_s = Some(k);
                    } else if silent_acc > 1.5 {
                        if let (Some(cs), Some(ls)) = (cur_s, last_sound_idx) {
                            sub_runs.push((cs, ls + 1));
                        }
                        cur_s = Some(k);
                    }
                    silent_acc = 0.0;
                    last_sound_idx = Some(k);
                } else if cur_s.is_some() {
                    silent_acc += c.dur_beats;
                }
            }
            if let (Some(cs), Some(ls)) = (cur_s, last_sound_idx) {
                if ls >= cs {
                    sub_runs.push((cs, ls + 1));
                }
            }

            for (cs, ce) in sub_runs {
                let a_span = cells[cs].a;
                let b_span = cells[ce - 1].b;
                let clef_span = cells[cs].clef.as_str();
                let span_quarters = ((b_span - a_span) as f64) / (DIVISIONS_PER_QUARTER as f64);
                if span_quarters + 1e-9 < config.min_quarters {
                    continue;
                }

                let span_notes: Vec<&StaffNote> = staff_notes
                    .iter()
                    .filter(|n| n.on_d < b_span && n.end_d > a_span)
                    .collect();
                let span_graces: Vec<&StaffGrace> = staff_graces
                    .iter()
                    .filter(|g| a_span <= g.on_d && g.on_d < b_span)
                    .collect();
                if span_notes.len() < config.min_notes || span_notes.is_empty() {
                    continue;
                }

                let mut min_all_p = i32::MAX;
                let mut max_all_p = i32::MIN;
                for n in &span_notes {
                    min_all_p = min_all_p.min(n.pitch);
                    max_all_p = max_all_p.max(n.pitch);
                }
                for g in &span_graces {
                    min_all_p = min_all_p.min(g.pitch);
                    max_all_p = max_all_p.max(g.pitch);
                }

                // `span_notes` is already sorted by `on_d` ascending.
                let mut onset_maxs = Vec::new();
                let mut onset_mins = Vec::new();
                let mut si = 0usize;
                while si < span_notes.len() {
                    let on_d = span_notes[si].on_d;
                    let mut p_max = span_notes[si].pitch;
                    let mut p_min = span_notes[si].pitch;
                    let mut sj = si + 1;
                    while sj < span_notes.len() && span_notes[sj].on_d == on_d {
                        p_max = p_max.max(span_notes[sj].pitch);
                        p_min = p_min.min(span_notes[sj].pitch);
                        sj += 1;
                    }
                    onset_maxs.push(p_max as f64);
                    onset_mins.push(p_min as f64);
                    si = sj;
                }

                let shift_type = if clef_span == "treble" {
                    if min_all_p < config.treble_min_pitch {
                        continue;
                    }
                    let med = median_f64(&onset_maxs).unwrap_or(0.0);
                    if med < (config.treble_high_median as f64) {
                        continue;
                    }
                    let peak = onset_maxs
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    if peak < (config.treble_high_peak as f64) && span_notes.len() < 8 {
                        continue;
                    }
                    "down"
                } else {
                    if max_all_p > config.bass_max_pitch {
                        continue;
                    }
                    let med = median_f64(&onset_mins).unwrap_or(0.0);
                    if med > (config.bass_low_median as f64) {
                        continue;
                    }
                    let trough = onset_mins.iter().copied().fold(f64::INFINITY, f64::min);
                    if trough > (config.bass_low_trough as f64) {
                        continue;
                    }
                    "up"
                };

                staff_raw_spans.push((a_span, b_span, shift_type));
            }
        }

        let treble_bridge_min = 69_i32.max(config.treble_min_pitch - 3);
        let bass_bridge_max = 50_i32.min(config.bass_max_pitch + 2);
        let mut bridged_spans: Vec<(i32, i32, &'static str)> = Vec::new();
        for (a_sp, b_sp, st_type) in staff_raw_spans {
            let mut merged = false;
            if let Some((pa, pb, pst)) = bridged_spans.last_mut() {
                if *pst == st_type
                    && a_sp >= *pb
                    && hard_cuts.range(*pb..=a_sp).next().is_none()
                    && measure_layout.span_beats(*pb, a_sp) <= 1.0 + 1e-9
                {
                    let mut has_gap_pitch = false;
                    let mut min_gap_p = i32::MAX;
                    let mut max_gap_p = i32::MIN;
                    for n in &staff_notes {
                        if n.on_d < a_sp && n.end_d > *pb {
                            has_gap_pitch = true;
                            min_gap_p = min_gap_p.min(n.pitch);
                            max_gap_p = max_gap_p.max(n.pitch);
                        }
                    }
                    for g in &staff_graces {
                        if *pb <= g.on_d && g.on_d < a_sp {
                            has_gap_pitch = true;
                            min_gap_p = min_gap_p.min(g.pitch);
                            max_gap_p = max_gap_p.max(g.pitch);
                        }
                    }
                    if !has_gap_pitch
                        || (st_type == "down" && min_gap_p >= treble_bridge_min)
                        || (st_type == "up" && max_gap_p <= bass_bridge_max)
                    {
                        let pa_v = *pa;
                        *bridged_spans.last_mut().unwrap() = (pa_v, b_sp, *pst);
                        merged = true;
                    }
                }
            }
            if !merged {
                bridged_spans.push((a_sp, b_sp, st_type));
            }
        }

        for (a_span, b_span, shift_type) in bridged_spans {
            let (sm, s_rel) = measure_layout.div_to_measure_rel(a_span);
            let (em, e_rel) = measure_layout.end_div_to_measure_rel(b_span);
            if (em, e_rel) <= (sm, s_rel) {
                continue;
            }
            out_spans.push(OttavaSpan {
                staff,
                start_measure: sm,
                start_div: s_rel,
                end_measure: em,
                end_div: e_rel,
                shift_type: shift_type.to_string(),
                size: 8,
            });
        }
    }

    out_spans.sort_by(|a, b| {
        a.staff
            .cmp(&b.staff)
            .then_with(|| a.start_measure.cmp(&b.start_measure))
            .then_with(|| a.start_div.cmp(&b.start_div))
            .then_with(|| a.end_measure.cmp(&b.end_measure))
            .then_with(|| a.end_div.cmp(&b.end_div))
    });
    out_spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_layout(bar_divs: &[i32], beat_divs: &[i32]) -> MeasureLayout {
        let mut starts = Vec::with_capacity(bar_divs.len());
        let mut ends = Vec::with_capacity(bar_divs.len());
        let mut cur = 0;
        for &d in bar_divs {
            starts.push(cur);
            cur += d;
            ends.push(cur);
        }
        MeasureLayout::new(
            1,
            bar_divs.len() as i32,
            cur,
            starts,
            ends,
            beat_divs.to_vec(),
        )
        .unwrap()
    }

    fn mk_qn(
        id: &str,
        pitch: i32,
        on_q: f64,
        dur_q: f64,
        staff: i32,
        is_grace: bool,
    ) -> QuantizedNote {
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: on_q * 0.5,
            offset_sec: (on_q + dur_q) * 0.5,
            velocity: 80,
            onset_beat: on_q,
            duration_beat: dur_q,
            onset_quarter: on_q,
            duration_quarter: dur_q,
            measure: 1 + (on_q / 4.0) as i32,
            beat_in_measure: on_q % 4.0,
            subdivision: 4,
            staff,
            voice: 1,
            step: "C".to_string(),
            alter: 99, // exercise default spelling fallback
            octave: 4,
            is_grace,
            is_staccato: false,
            under_pedal: false,
        }
    }

    #[test]
    fn high_8va_low_8vb_and_clef_mismatch_guard() {
        let lay = mk_layout(&[96, 96, 96, 96], &[24, 24, 24, 24]);
        let mut notes = Vec::new();
        for i in 0..8 {
            notes.push(mk_qn(&format!("hi_{i}"), 96 + (i % 3), i as f64, 1.0, 1, false));
            notes.push(mk_qn(&format!("lo_{i}"), 24 + (i % 3), (8 + i) as f64, 1.0, 2, false));
        }
        let spans = estimate_ottava_spans(&notes, None, &lay, None, None, &OttavaConfig::default());
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].staff, 1);
        assert_eq!(spans[0].shift_type, "down");
        assert_eq!(spans[1].staff, 2);
        assert_eq!(spans[1].shift_type, "up");

        let mut swapped = BTreeMap::new();
        swapped.insert(
            1,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: 4,
                clef: "bass".to_string(),
            }],
        );
        swapped.insert(
            2,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: 4,
                clef: "treble".to_string(),
            }],
        );
        assert!(estimate_ottava_spans(
            &notes,
            Some(&swapped),
            &lay,
            None,
            None,
            &OttavaConfig::default()
        )
        .is_empty());
    }

    #[test]
    fn neural_ottava_fusion_respects_pitch_guards_and_metre_span_beats() {
        let lay_mix = mk_layout(&[96, 72, 72], &[24, 36, 36]);
        assert!((lay_mix.span_beats(72, 132) - 2.0).abs() < 1e-12);

        let lay = mk_layout(&[96, 96], &[24, 24]);
        let border: Vec<QuantizedNote> = [84, 86, 88, 86, 84, 86]
            .iter()
            .enumerate()
            .map(|(i, &p)| mk_qn(&format!("bn_{i}"), p, (i as f64) * 0.5, 0.5, 1, false))
            .collect();
        assert!(
            estimate_ottava_spans(&border, None, &lay, None, None, &OttavaConfig::default())
                .is_empty()
        );

        let probs: HashMap<String, [f64; 3]> = border
            .iter()
            .map(|qn| (qn.note_id.clone(), [0.04, 0.94, 0.02]))
            .collect();
        let cfg = OttavaConfig {
            neural_weight: Some(1.0),
            ..OttavaConfig::default()
        };
        let fused = estimate_ottava_spans(&border, None, &lay, None, Some(&probs), &cfg);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].shift_type, "down");

        // Prob cloning filters non-finite and respects surviving_ids
        let mut raw = probs.clone();
        raw.insert("nan_id".to_string(), [f64::NAN, 0.5, 0.5]);
        let mut keep = HashSet::new();
        keep.insert("bn_0".to_string());
        keep.insert("nan_id".to_string());
        let cloned = clone_note_ottava_probs(&raw, Some(&keep));
        assert_eq!(cloned.len(), 1);
        assert!(cloned.contains_key("bn_0"));
    }

    #[test]
    fn bridges_short_legible_gap_and_respects_hard_cut() {
        let lay = mk_layout(&[96, 96, 96, 96], &[24, 24, 24, 24]);
        let mut notes = Vec::new();
        for b in 0..4 {
            if b == 1 {
                notes.push(mk_qn("b1_0", 96, 4.0, 1.0, 1, false));
                notes.push(mk_qn("b1_1", 98, 5.0, 1.0, 1, false));
                notes.push(mk_qn("b1_2", 71, 6.0, 0.5, 1, false));
                notes.push(mk_qn("b1_3", 69, 6.5, 0.5, 1, false));
                notes.push(mk_qn("b1_4", 96, 7.0, 1.0, 1, false));
            } else {
                for i in 0..4 {
                    notes.push(mk_qn(
                        &format!("n_{b}_{i}"),
                        96 + (i % 3),
                        (b * 4 + i) as f64,
                        1.0,
                        1,
                        false,
                    ));
                }
            }
        }
        let bridged =
            estimate_ottava_spans(&notes, None, &lay, None, None, &OttavaConfig::default());
        assert_eq!(bridged.len(), 1);
        assert_eq!(bridged[0].start_measure, 1);
        assert_eq!(bridged[0].end_measure, 4);

        let cut = estimate_ottava_spans(
            &notes,
            None,
            &lay,
            Some(&[lay.start(3)]),
            None,
            &OttavaConfig::default(),
        );
        assert_eq!(cut.len(), 2);
    }
}

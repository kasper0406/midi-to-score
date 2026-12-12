//! Deterministic cluster-first rolled-chord (`<arpeggiate/>`) detection and anchor alignment.

use std::collections::{BTreeMap, HashMap, HashSet};

use score_domain::events::{PedalLine, QuantizedNote};
use score_domain::grid::legacy_beat_to_sec;
use score_domain::numeric::{
    cmp_f64_numpy, median_f64, normalize_zero, round_ties_even, searchsorted_right,
};
use serde::{Deserialize, Serialize};

use super::DIVISIONS_PER_QUARTER;

const SINGLE_SYM_DIVS: [i32; 16] = [
    144, 96, 72, 48, 36, 24, 18, 16, 12, 9, 8, 6, 4, 3, 2, 1,
];

/// Thresholds controlling high-precision rolled-chord detection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RolledChordConfig {
    pub min_notes: usize,
    pub min_step_sec: f64,
    pub max_step_sec: f64,
    pub max_span_sec: f64,
    pub max_ibi_fraction: f64,
    pub min_pitch_span: i32,
    pub min_max_interval: i32,
    pub max_bar_anticipation_sec: f64,
    pub max_onset_quarter_spread: f64,
    pub overlap_tol_sec: f64,
    pub pedal_overlap_tol_sec: f64,
    pub min_hold_past_last_sec: f64,
    pub min_median_hold_past_last_sec: f64,
}

impl Default for RolledChordConfig {
    fn default() -> Self {
        Self {
            min_notes: 3,
            min_step_sec: 0.012,
            max_step_sec: 0.065,
            max_span_sec: 0.160,
            max_ibi_fraction: 0.35,
            min_pitch_span: 7,
            min_max_interval: 3,
            max_bar_anticipation_sec: 0.080,
            max_onset_quarter_spread: 0.50,
            overlap_tol_sec: 0.010,
            pedal_overlap_tol_sec: 0.005,
            min_hold_past_last_sec: 0.075,
            min_median_hold_past_last_sec: 0.050,
        }
    }
}

/// Optional beat-grid timing context supplied to [`detect_rolled_chords`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BeatGridContext {
    pub beats_sec: Option<Vec<f64>>,
    pub downbeats_sec: Option<Vec<f64>>,
    pub tempo_bpm_median: Option<f64>,
    pub has_beat_to_sec: bool,
}

/// Non-destructive onset/duration anchor alignment for one note in a rolled chord.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolledChordNoteAdjustment {
    pub note_index: usize,
    pub note_id: String,
    pub staff: i32,
    pub direction: String, // "up" | "down"
    pub group_id: usize,
    pub anchor_onset_quarter: f64,
    pub anchor_duration_quarter: f64,
    pub anchor_onset_beat: f64,
    pub anchor_duration_beat: f64,
    pub anchor_measure: i32,
    pub anchor_beat_in_measure: f64,
    pub anchor_subdivision: i32,
}

/// Metadata describing one detected rolled chord.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolledChordGroup {
    pub group_id: usize,
    pub staff: i32,
    pub direction: String, // "up" | "down"
    pub note_indices: Vec<usize>,
    pub note_ids: Vec<String>,
    pub anchor_onset_quarter: f64,
    pub anchor_measure: i32,
    pub anchor_beat_in_measure: f64,
    pub span_sec: f64,
    pub pitch_span: i32,
}

/// Non-destructive result of [`detect_rolled_chords`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolledChordResult {
    pub groups: Vec<RolledChordGroup>,
    pub adjustments: BTreeMap<usize, RolledChordNoteAdjustment>,
    pub arpeggiate_by_index: BTreeMap<usize, String>,
    pub arpeggiate_by_note_id: BTreeMap<String, String>,
    pub arpeggiate_group_by_index: BTreeMap<usize, usize>,
    pub adjusted_notes: Vec<QuantizedNote>,
}

#[inline]
fn dt_ns(t_later: f64, t_earlier: f64) -> i64 {
    let diff = t_later - t_earlier;
    if !diff.is_finite() {
        return 0;
    }
    round_ties_even(diff * 1_000_000_000.0) as i64
}

#[inline]
fn dt_sec(t_later: f64, t_earlier: f64) -> f64 {
    normalize_zero((dt_ns(t_later, t_earlier) as f64) / 1_000_000_000.0)
}

#[inline]
fn note_tick(onset_quarter: f64) -> i32 {
    round_ties_even(onset_quarter * (DIVISIONS_PER_QUARTER as f64)) as i32
}

fn estimate_local_ibi_sec(
    t_sec: f64,
    q_on: f64,
    beats: Option<&[f64]>,
    default_bpm: Option<f64>,
    anchor_qs: &[f64],
    anchors: &[(f64, f64, f64)],
) -> f64 {
    if let Some(b) = beats.filter(|bs| bs.len() >= 2) {
        let pos = searchsorted_right(b, t_sec);
        let ibi = if pos == 0 {
            b[1] - b[0]
        } else if pos >= b.len() {
            b[b.len() - 1] - b[b.len() - 2]
        } else {
            b[pos] - b[pos - 1]
        };
        if ibi.is_finite() && ibi > 0.05 {
            return ibi;
        }
    }
    if let Some(bpm) = default_bpm.filter(|v| v.is_finite() && *v > 0.0) {
        return 60.0 / bpm.clamp(20.0, 300.0);
    }
    if !anchor_qs.is_empty() {
        let lo_i = searchsorted_right(anchor_qs, q_on - 6.0);
        let hi_i = searchsorted_right(anchor_qs, q_on + 6.0);
        let mut slopes = Vec::new();
        for idx in lo_i..hi_i.saturating_sub(1) {
            let (_q0, b0, s0) = anchors[idx];
            for &(_q1, b1, s1) in &anchors[(idx + 1)..hi_i.min(idx + 8)] {
                let db = b1 - b0;
                let ds = s1 - s0;
                if db >= 0.24 && ds > 0.03 {
                    let cand = ds / db;
                    if (0.15..=2.5).contains(&cand) {
                        slopes.push(cand);
                    }
                    break;
                }
            }
        }
        if !slopes.is_empty() {
            return median_f64(&slopes).unwrap_or(0.50);
        }
    }
    0.50
}

fn note_covered_by_pedal(
    note: &QuantizedNote,
    last_note: &QuantizedNote,
    pedal_lines: &[PedalLine],
) -> bool {
    if note.under_pedal {
        return true;
    }
    if pedal_lines.is_empty() {
        return false;
    }
    let on_q = note.onset_quarter;
    let last_q = last_note.onset_quarter;
    pedal_lines
        .iter()
        .any(|pl| pl.onset_quarter - 0.05 <= on_q && pl.offset_quarter + 0.05 >= last_q)
}

fn measure_barline_sec<F>(
    target_measure: i32,
    anchor_note: &QuantizedNote,
    local_ibi: f64,
    beat_grid: Option<&BeatGridContext>,
    measure_map: &[(i32, f64)],
    custom_beat_to_sec: Option<&mut F>,
) -> f64
where
    F: FnMut(f64) -> Option<f64>,
{
    for &(m, start_sec) in measure_map {
        if m == target_measure {
            return start_sec;
        }
    }
    if let Some(bg) = beat_grid {
        if let Some(dbs) = bg.downbeats_sec.as_deref() {
            if target_measure >= 1 && (target_measure as usize) <= dbs.len() {
                return dbs[(target_measure - 1) as usize];
            }
        }
        if bg.has_beat_to_sec {
            let target_beat = anchor_note.onset_beat - anchor_note.beat_in_measure;
            if let Some(cb) = custom_beat_to_sec {
                if let Some(sec) = cb(target_beat) {
                    return sec;
                }
            }
            return legacy_beat_to_sec(
                bg.beats_sec.as_deref().unwrap_or(&[]),
                bg.tempo_bpm_median.unwrap_or(120.0),
                target_beat,
            );
        }
    }
    anchor_note.onset_sec - anchor_note.beat_in_measure * local_ibi
}

#[inline]
fn metric_rank(onset_quarter: f64) -> i32 {
    let tick = note_tick(onset_quarter);
    if tick.rem_euclid(24) == 0 {
        0
    } else if tick.rem_euclid(12) == 0 {
        1
    } else if tick.rem_euclid(8) == 0 {
        2
    } else if tick.rem_euclid(6) == 0 {
        3
    } else if tick.rem_euclid(4) == 0 {
        4
    } else if tick.rem_euclid(3) == 0 {
        5
    } else {
        6
    }
}

fn select_anchor_note<'a>(
    run_notes: &[&'a QuantizedNote],
    crosses_bar: bool,
) -> &'a QuantizedNote {
    let max_m = run_notes.iter().map(|n| n.measure).max().unwrap_or(1);
    let candidates: Vec<&QuantizedNote> = if crosses_bar {
        run_notes
            .iter()
            .copied()
            .filter(|n| n.measure == max_m)
            .collect()
    } else {
        run_notes.to_vec()
    };

    let mut tick_counts: HashMap<i32, i32> = HashMap::new();
    for n in &candidates {
        let tk = note_tick(n.onset_quarter);
        *tick_counts.entry(tk).or_insert(0) += 1;
    }

    let mut best_pos = 0usize;
    let mut best_key: Option<(i32, i32, i32, usize)> = None;
    for (pos, n) in candidates.iter().enumerate() {
        let tk = note_tick(n.onset_quarter);
        let is_not_downbeat = if n.beat_in_measure.abs() < 1e-4 { 0 } else { 1 };
        let key = (
            is_not_downbeat,
            metric_rank(n.onset_quarter),
            -*tick_counts.get(&tk).unwrap_or(&0),
            pos,
        );
        if best_key.is_none_or(|bk| key < bk) {
            best_key = Some(key);
            best_pos = pos;
        }
    }
    candidates[best_pos]
}

fn compute_aligned_duration_ticks(note: &QuantizedNote, anchor: &QuantizedNote) -> (i32, i32) {
    let anchor_on_tick = note_tick(anchor.onset_quarter).max(0);
    let orig_on_tick = note_tick(note.onset_quarter).max(0);
    let orig_dur_tick = note_tick(note.duration_quarter).max(1);
    if orig_on_tick == anchor_on_tick {
        return (anchor_on_tick, orig_dur_tick);
    }

    let orig_end_tick = orig_on_tick + orig_dur_tick;
    let anchor_dur_tick = note_tick(anchor.duration_quarter).max(1);
    let anchor_end_tick = anchor_on_tick + anchor_dur_tick;

    if anchor_on_tick > orig_on_tick {
        let rem = orig_end_tick - anchor_on_tick;
        if rem >= 3 && (SINGLE_SYM_DIVS.contains(&rem) || rem == anchor_dur_tick) {
            return (anchor_on_tick, rem);
        }
        if rem < 3 {
            return (anchor_on_tick, anchor_dur_tick);
        }
        return (anchor_on_tick, orig_dur_tick);
    }

    let ext = orig_end_tick - anchor_on_tick;
    if SINGLE_SYM_DIVS.contains(&ext) && orig_end_tick == anchor_end_tick {
        return (anchor_on_tick, ext);
    }
    (anchor_on_tick, orig_dur_tick)
}

fn build_overlap_components<'a>(
    items: &[(usize, &'a QuantizedNote)],
    max_step_ns: i64,
    pedal_overlap_tol_ns: i64,
    pedal_lines: &[PedalLine],
) -> Vec<Vec<(usize, &'a QuantizedNote)>> {
    let m = items.len();
    if m == 0 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..m).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    fn union(parent: &mut [usize], x: usize, y: usize) {
        let rx = find(parent, x);
        let ry = find(parent, y);
        if rx != ry {
            if rx < ry {
                parent[ry] = rx;
            } else {
                parent[rx] = ry;
            }
        }
    }

    for b in 1..m {
        let nb = items[b].1;
        let mut a = b;
        while a > 0 {
            a -= 1;
            let na = items[a].1;
            let dt = dt_ns(nb.onset_sec, na.onset_sec);
            if dt > max_step_ns {
                break;
            }
            let dry_conn = dt == 0 || dt_ns(na.offset_sec, nb.onset_sec) > 0;
            let ped_conn = dt_ns(na.offset_sec, nb.onset_sec) >= -pedal_overlap_tol_ns
                && note_covered_by_pedal(na, nb, pedal_lines);
            if dry_conn || ped_conn {
                union(&mut parent, a, b);
            }
        }
    }

    let mut grouped: BTreeMap<usize, Vec<(usize, &'a QuantizedNote)>> = BTreeMap::new();
    for (pos, &item) in items.iter().enumerate() {
        let root = find(&mut parent, pos);
        grouped.entry(root).or_default().push(item);
    }
    grouped.into_values().collect()
}

#[allow(clippy::too_many_arguments)]
fn evaluate_atomic_component(
    comp: &[(usize, &QuantizedNote)],
    cfg: &RolledChordConfig,
    min_step_ns: i64,
    max_step_ns: i64,
    max_span_ns: i64,
    overlap_tol_ns: i64,
    pedal_overlap_tol_ns: i64,
    local_ibi: f64,
    pedal_lines: &[PedalLine],
) -> Option<(i32, f64, i32)> {
    let k = comp.len();
    if k < cfg.min_notes || k < 2 {
        return None;
    }

    let notes: Vec<&QuantizedNote> = comp.iter().map(|it| it.1).collect();
    let pitches: Vec<i32> = notes.iter().map(|n| n.pitch).collect();
    let mut sorted_p = pitches.clone();
    sorted_p.sort_unstable();
    if sorted_p.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }

    for idx in 0..(k - 1) {
        if dt_ns(notes[idx + 1].onset_sec, notes[idx].onset_sec) > max_step_ns {
            return None;
        }
    }

    let t_first = notes[0].onset_sec;
    let t_last = notes[k - 1].onset_sec;
    let span_ns = dt_ns(t_last, t_first);
    let span_sec = (span_ns as f64) / 1_000_000_000.0;
    if span_ns > max_span_ns || span_sec > cfg.max_ibi_fraction * local_ibi + 1e-9 {
        return None;
    }

    let pitch_span = sorted_p[k - 1] - sorted_p[0];
    if pitch_span < cfg.min_pitch_span {
        return None;
    }
    let max_interval = sorted_p.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    if max_interval < cfg.min_max_interval {
        return None;
    }

    let big_gaps = (0..(k - 1))
        .filter(|&idx| dt_ns(notes[idx + 1].onset_sec, notes[idx].onset_sec) >= min_step_ns)
        .count();
    if big_gaps < cfg.min_notes.saturating_sub(1) {
        return None;
    }

    let mut all_up = true;
    let mut all_down = true;
    let mut saw_sep_pair = false;
    for a in 0..k {
        for b in (a + 1)..k {
            if dt_ns(notes[b].onset_sec, notes[a].onset_sec) >= min_step_ns {
                saw_sep_pair = true;
                if pitches[b] <= pitches[a] {
                    all_up = false;
                }
                if pitches[b] >= pitches[a] {
                    all_down = false;
                }
                if !all_up && !all_down {
                    return None;
                }
            }
        }
    }
    if !saw_sep_pair {
        return None;
    }
    let direction = if all_up {
        1
    } else if all_down {
        -1
    } else {
        return None;
    };

    let mut uniq_ticks: Vec<i32> = notes
        .iter()
        .map(|n| note_tick(n.onset_quarter).max(0))
        .collect();
    uniq_ticks.sort_unstable();
    uniq_ticks.dedup();
    if uniq_ticks.len() >= cfg.min_notes {
        let mut min_d = i32::MAX;
        let mut max_d = i32::MIN;
        for w in uniq_ticks.windows(2) {
            let d = w[1] - w[0];
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }
        if uniq_ticks.len() >= 2 && min_d >= 4 && (max_d - min_d) <= 1 {
            return None;
        }
    }

    let last_n = notes[k - 1];
    let rings_past_last: Vec<f64> = notes
        .iter()
        .map(|n| dt_sec(n.offset_sec, t_last))
        .collect();
    let max_ring = rings_past_last
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if max_ring < cfg.min_hold_past_last_sec - 1e-9 {
        return None;
    }
    if median_f64(&rings_past_last).unwrap_or(0.0) < cfg.min_median_hold_past_last_sec - 1e-9 {
        return None;
    }

    for (idx, &nk) in notes.iter().enumerate() {
        if dt_ns(t_last, nk.onset_sec) == 0 {
            continue;
        }
        let mut next_distinct_on = t_last;
        for &nj in &notes[(idx + 1)..] {
            if dt_ns(nj.onset_sec, nk.onset_sec) > 0 {
                next_distinct_on = nj.onset_sec;
                break;
            }
        }
        let off_k = nk.offset_sec;
        let dry_ok = dt_ns(off_k, t_last) >= -overlap_tol_ns
            && dt_ns(off_k, next_distinct_on) > 0;
        let ped_ok = dt_ns(off_k, next_distinct_on) >= -pedal_overlap_tol_ns
            && note_covered_by_pedal(nk, last_n, pedal_lines);
        if !(dry_ok || ped_ok) {
            return None;
        }
    }

    let mut min_q = f64::INFINITY;
    let mut max_q = f64::NEG_INFINITY;
    let mut min_m = i32::MAX;
    let mut max_m = i32::MIN;
    for n in &notes {
        min_q = min_q.min(n.onset_quarter);
        max_q = max_q.max(n.onset_quarter);
        min_m = min_m.min(n.measure);
        max_m = max_m.max(n.measure);
    }
    if max_q - min_q > cfg.max_onset_quarter_spread + 1e-6 {
        return None;
    }
    if max_m - min_m > 1 {
        return None;
    }

    Some((direction, span_sec, pitch_span))
}

/// Detect rolled chords (`<arpeggiate/>`) per staff without mutating input `qnotes`.
pub fn detect_rolled_chords(
    qnotes: &[QuantizedNote],
    beat_grid: Option<&BeatGridContext>,
    pedal_lines: &[PedalLine],
    measure_map: &[(i32, f64)],
    config: &RolledChordConfig,
) -> RolledChordResult {
    detect_rolled_chords_with(
        qnotes,
        beat_grid,
        pedal_lines,
        measure_map,
        config,
        None::<fn(f64) -> Option<f64>>,
    )
}

/// Variant of [`detect_rolled_chords`] accepting an optional custom `beat_to_sec` callback.
pub fn detect_rolled_chords_with<F>(
    qnotes: &[QuantizedNote],
    beat_grid: Option<&BeatGridContext>,
    pedal_lines: &[PedalLine],
    measure_map: &[(i32, f64)],
    config: &RolledChordConfig,
    mut custom_beat_to_sec: Option<F>,
) -> RolledChordResult
where
    F: FnMut(f64) -> Option<f64>,
{
    if qnotes.is_empty() {
        return RolledChordResult {
            groups: Vec::new(),
            adjustments: BTreeMap::new(),
            arpeggiate_by_index: BTreeMap::new(),
            arpeggiate_by_note_id: BTreeMap::new(),
            arpeggiate_group_by_index: BTreeMap::new(),
            adjusted_notes: Vec::new(),
        };
    }

    let min_step_ns = round_ties_even(config.min_step_sec * 1_000_000_000.0) as i64;
    let max_step_ns = round_ties_even(config.max_step_sec * 1_000_000_000.0) as i64;
    let max_span_ns = round_ties_even(config.max_span_sec * 1_000_000_000.0) as i64;
    let overlap_tol_ns = round_ties_even(config.overlap_tol_sec * 1_000_000_000.0) as i64;
    let pedal_overlap_tol_ns =
        round_ties_even(config.pedal_overlap_tol_sec * 1_000_000_000.0) as i64;

    let mut by_staff: BTreeMap<i32, Vec<(usize, &QuantizedNote)>> = BTreeMap::new();
    for (idx, qn) in qnotes.iter().enumerate() {
        if qn.is_grace {
            continue;
        }
        by_staff.entry(qn.staff).or_default().push((idx, qn));
    }

    let beats_slice = beat_grid
        .and_then(|bg| bg.beats_sec.as_deref())
        .filter(|b| b.len() >= 2);
    let default_bpm = beat_grid.and_then(|bg| bg.tempo_bpm_median);

    let mut anchors: Vec<(f64, f64, f64)> = Vec::new();
    let mut anchor_qs: Vec<f64> = Vec::new();
    if beats_slice.is_none() && default_bpm.is_none() {
        let mut all_ordered: Vec<&QuantizedNote> =
            qnotes.iter().filter(|n| !n.is_grace).collect();
        all_ordered.sort_by(|a, b| {
            cmp_f64_numpy(a.onset_quarter, b.onset_quarter)
                .then_with(|| cmp_f64_numpy(a.onset_sec, b.onset_sec))
                .then_with(|| a.pitch.cmp(&b.pitch))
        });
        for n in all_ordered {
            anchors.push((n.onset_quarter, n.onset_beat, n.onset_sec));
            anchor_qs.push(n.onset_quarter);
        }
    }

    let mut staff_tick_pitches: HashMap<(i32, i32), HashSet<i32>> = HashMap::new();
    for qn in qnotes {
        if qn.is_grace {
            continue;
        }
        let tk = note_tick(qn.onset_quarter);
        staff_tick_pitches
            .entry((qn.staff, tk))
            .or_default()
            .insert(qn.pitch);
    }

    let mut groups = Vec::new();
    let mut adjustments = BTreeMap::new();
    let mut arpeggiate_by_index = BTreeMap::new();
    let mut arpeggiate_by_note_id = BTreeMap::new();
    let mut arpeggiate_group_by_index = BTreeMap::new();
    let mut adjusted_list = qnotes.to_vec();
    let mut staff_anchor_ticks_used: HashSet<(i32, i32)> = HashSet::new();
    let mut remaining_pickup_count = qnotes.iter().filter(|qn| qn.measure == 0).count();
    let mut group_counter = 0usize;

    for (staff, mut items) in by_staff {
        items.sort_by(|a, b| {
            cmp_f64_numpy(a.1.onset_sec, b.1.onset_sec)
                .then_with(|| a.1.pitch.cmp(&b.1.pitch))
                .then_with(|| a.1.note_id.cmp(&b.1.note_id))
                .then_with(|| a.0.cmp(&b.0))
        });
        let components = build_overlap_components(
            &items,
            max_step_ns,
            pedal_overlap_tol_ns,
            pedal_lines,
        );

        for comp in components {
            if comp.len() < config.min_notes {
                continue;
            }
            let run_notes: Vec<&QuantizedNote> = comp.iter().map(|it| it.1).collect();
            let t_first = run_notes[0].onset_sec;
            let local_ibi = estimate_local_ibi_sec(
                t_first,
                run_notes[0].onset_quarter,
                beats_slice,
                default_bpm,
                &anchor_qs,
                &anchors,
            );
            let Some((direction, span_sec, pitch_span)) = evaluate_atomic_component(
                &comp,
                config,
                min_step_ns,
                max_step_ns,
                max_span_ns,
                overlap_tol_ns,
                pedal_overlap_tol_ns,
                local_ibi,
                pedal_lines,
            ) else {
                continue;
            };

            let min_m = run_notes.iter().map(|n| n.measure).min().unwrap_or(1);
            let max_m = run_notes.iter().map(|n| n.measure).max().unwrap_or(1);
            let crosses_bar = max_m > min_m;
            let moved_pickup = if crosses_bar && min_m == 0 {
                run_notes.iter().filter(|n| n.measure == 0).count()
            } else {
                0
            };

            let anchor_cand = if crosses_bar {
                if moved_pickup > 0
                    && moved_pickup >= remaining_pickup_count
                    && remaining_pickup_count > 0
                {
                    continue;
                }
                let cand = select_anchor_note(&run_notes, true);
                let bar_sec = measure_barline_sec(
                    max_m,
                    cand,
                    local_ibi,
                    beat_grid,
                    measure_map,
                    custom_beat_to_sec.as_mut(),
                );
                if run_notes.iter().any(|n| {
                    n.measure == min_m
                        && dt_sec(bar_sec, n.onset_sec) > config.max_bar_anticipation_sec + 1e-9
                }) {
                    continue;
                }
                cand
            } else {
                select_anchor_note(&run_notes, false)
            };

            let anchor_tick = note_tick(anchor_cand.onset_quarter).max(0);
            if staff_anchor_ticks_used.contains(&(staff, anchor_tick)) {
                continue;
            }

            let run_orig_set: HashSet<(i32, i32)> = run_notes
                .iter()
                .map(|n| (note_tick(n.onset_quarter), n.pitch))
                .collect();
            let collision = staff_tick_pitches
                .get(&(staff, anchor_tick))
                .is_some_and(|existing_at_anchor| {
                    run_notes.iter().any(|n| {
                        note_tick(n.onset_quarter) != anchor_tick
                            && existing_at_anchor.contains(&n.pitch)
                            && !run_orig_set.contains(&(anchor_tick, n.pitch))
                    })
                });
            if collision {
                continue;
            }

            staff_anchor_ticks_used.insert((staff, anchor_tick));
            if moved_pickup > 0 {
                remaining_pickup_count = remaining_pickup_count.saturating_sub(moved_pickup);
            }

            let dir_str = if direction > 0 { "up" } else { "down" };
            group_counter += 1;
            let anchor_on_q =
                normalize_zero((anchor_tick as f64) / (DIVISIONS_PER_QUARTER as f64));
            let anchor_on_b = normalize_zero(anchor_cand.onset_beat);
            let anchor_m = anchor_cand.measure;
            let anchor_bib = normalize_zero(anchor_cand.beat_in_measure);
            let anchor_sub = anchor_cand.subdivision;

            for &(r_idx, r_note) in &comp {
                let (new_on_tick, new_dur_tick) =
                    compute_aligned_duration_ticks(r_note, anchor_cand);
                let new_dur_q =
                    normalize_zero((new_dur_tick as f64) / (DIVISIONS_PER_QUARTER as f64));
                let old_dur_q = r_note.duration_quarter.max(1e-6);
                let new_dur_b = normalize_zero(r_note.duration_beat * (new_dur_q / old_dur_q));

                let old_tk = note_tick(r_note.onset_quarter);
                if old_tk != new_on_tick {
                    if let Some(old_set) = staff_tick_pitches.get_mut(&(staff, old_tk)) {
                        old_set.remove(&r_note.pitch);
                    }
                    staff_tick_pitches
                        .entry((staff, new_on_tick))
                        .or_default()
                        .insert(r_note.pitch);
                }

                let adj_item = RolledChordNoteAdjustment {
                    note_index: r_idx,
                    note_id: r_note.note_id.clone(),
                    staff,
                    direction: dir_str.to_string(),
                    group_id: group_counter,
                    anchor_onset_quarter: anchor_on_q,
                    anchor_duration_quarter: new_dur_q,
                    anchor_onset_beat: anchor_on_b,
                    anchor_duration_beat: new_dur_b,
                    anchor_measure: anchor_m,
                    anchor_beat_in_measure: anchor_bib,
                    anchor_subdivision: anchor_sub,
                };
                adjustments.insert(r_idx, adj_item);
                arpeggiate_by_index.insert(r_idx, dir_str.to_string());
                arpeggiate_group_by_index.insert(r_idx, group_counter);
                if !r_note.note_id.is_empty() {
                    arpeggiate_by_note_id.insert(r_note.note_id.clone(), dir_str.to_string());
                }

                adjusted_list[r_idx].onset_quarter = anchor_on_q;
                adjusted_list[r_idx].duration_quarter = new_dur_q;
                adjusted_list[r_idx].onset_beat = anchor_on_b;
                adjusted_list[r_idx].duration_beat = new_dur_b;
                adjusted_list[r_idx].measure = anchor_m;
                adjusted_list[r_idx].beat_in_measure = anchor_bib;
                adjusted_list[r_idx].subdivision = anchor_sub;
            }

            groups.push(RolledChordGroup {
                group_id: group_counter,
                staff,
                direction: dir_str.to_string(),
                note_indices: comp.iter().map(|it| it.0).collect(),
                note_ids: comp.iter().map(|it| it.1.note_id.clone()).collect(),
                anchor_onset_quarter: anchor_on_q,
                anchor_measure: anchor_m,
                anchor_beat_in_measure: anchor_bib,
                span_sec: normalize_zero(span_sec),
                pitch_span,
            });
        }
    }

    RolledChordResult {
        groups,
        adjustments,
        arpeggiate_by_index,
        arpeggiate_by_note_id,
        arpeggiate_group_by_index,
        adjusted_notes: adjusted_list,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_qn(
        id: &str,
        pitch: i32,
        on_q: f64,
        dur_q: f64,
        on_sec: f64,
        off_sec: f64,
        measure: i32,
        staff: i32,
        under_pedal: bool,
    ) -> QuantizedNote {
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: on_sec,
            offset_sec: off_sec,
            velocity: 80,
            onset_beat: on_q,
            duration_beat: dur_q,
            onset_quarter: on_q,
            duration_quarter: dur_q,
            measure,
            beat_in_measure: on_q - ((measure - 1).max(0) as f64) * 4.0,
            subdivision: 4,
            staff,
            voice: 1,
            step: "C".to_string(),
            alter: 0,
            octave: 4,
            is_grace: false,
            is_staccato: false,
            under_pedal,
        }
    }

    #[test]
    fn detects_up_and_down_rolls_and_translation_invariance() {
        let bg = BeatGridContext {
            beats_sec: Some((0..=8).map(|i| (i as f64) * 0.6).collect()),
            downbeats_sec: Some(vec![0.0, 2.4]),
            tempo_bpm_median: Some(100.0),
            has_beat_to_sec: true,
        };
        let notes = vec![
            mk_qn("lh0", 36, 0.0, 2.0, 0.000, 0.055, 1, 2, true),
            mk_qn("lh1", 43, 0.0, 2.0, 0.030, 1.100, 1, 2, true),
            mk_qn("lh2", 50, 0.125, 1.875, 0.062, 1.100, 1, 2, true),
            mk_qn("lh3", 59, 0.125, 1.875, 0.095, 1.100, 1, 2, true),
            mk_qn("rh0", 84, 2.0, 2.0, 1.200, 2.300, 1, 1, false),
            mk_qn("rh1", 79, 2.0, 2.0, 1.235, 2.300, 1, 1, false),
            mk_qn("rh2", 72, 2.25, 1.75, 1.270, 2.300, 1, 1, false),
        ];
        let peds = vec![PedalLine {
            onset_beat: 0.0,
            offset_beat: 2.0,
            onset_quarter: 0.0,
            offset_quarter: 2.0,
        }];
        let res = detect_rolled_chords(&notes, Some(&bg), &peds, &[], &RolledChordConfig::default());
        assert_eq!(res.groups.len(), 2);
        assert_eq!(res.groups[0].direction, "down");
        assert_eq!(res.groups[1].direction, "up");
        assert_eq!(res.adjusted_notes[2].onset_quarter, 0.0);
        assert_eq!(res.adjusted_notes[6].onset_quarter, 2.0);

        // Exact 12ms boundary at large offset t0 = 1000.0
        for &t0 in &[0.0, 16.0, 1000.0] {
            let tri = vec![
                mk_qn("a", 60, 0.0, 2.0, t0, t0 + 0.5, 1, 1, false),
                mk_qn("b", 64, 0.0, 2.0, t0 + 0.012, t0 + 0.5, 1, 1, false),
                mk_qn("c", 67, 0.0, 2.0, t0 + 0.024, t0 + 0.5, 1, 1, false),
            ];
            let r = detect_rolled_chords(&tri, Some(&bg), &[], &[], &RolledChordConfig::default());
            assert_eq!(r.groups.len(), 1);
        }
    }

    #[test]
    fn rejects_uniform_16th_runs_even_with_companion_and_guards_dual_pickup() {
        let bg_fast = BeatGridContext {
            beats_sec: Some((0..=8).map(|i| (i as f64) * 0.375).collect()),
            downbeats_sec: Some(vec![0.0, 0.75]),
            tempo_bpm_median: Some(160.0),
            has_beat_to_sec: true,
        };
        let run = vec![
            mk_qn("r0", 55, 0.0, 1.0, 0.000, 0.40, 1, 1, false),
            mk_qn("r1", 60, 0.0, 1.0, 0.000, 0.40, 1, 1, false),
            mk_qn("r2", 64, 0.25, 1.0, 0.0625, 0.40, 1, 1, false),
            mk_qn("r3", 67, 0.50, 1.0, 0.125, 0.40, 1, 1, false),
        ];
        assert!(detect_rolled_chords(
            &run,
            Some(&bg_fast),
            &[],
            &[],
            &RolledChordConfig::default()
        )
        .groups
        .is_empty());

        let bg_pu = BeatGridContext {
            beats_sec: Some((0..=8).map(|i| (i as f64) * 0.6).collect()),
            downbeats_sec: Some(vec![0.6, 3.0]),
            tempo_bpm_median: Some(100.0),
            has_beat_to_sec: true,
        };
        let mut dual_pu = vec![
            mk_qn("rh0", 60, 0.75, 2.25, 0.560, 1.5, 0, 1, false),
            mk_qn("rh1", 64, 1.0, 2.0, 0.590, 1.5, 1, 1, false),
            mk_qn("rh2", 67, 1.0, 2.0, 0.620, 1.5, 1, 1, false),
            mk_qn("lh0", 40, 0.75, 2.25, 0.560, 1.5, 0, 2, false),
            mk_qn("lh1", 47, 1.0, 2.0, 0.590, 1.5, 1, 2, false),
            mk_qn("lh2", 52, 1.0, 2.0, 0.620, 1.5, 1, 2, false),
        ];
        dual_pu[0].beat_in_measure = 0.75;
        dual_pu[3].beat_in_measure = 0.75;
        let res_pu = detect_rolled_chords(
            &dual_pu,
            Some(&bg_pu),
            &[],
            &[],
            &RolledChordConfig::default(),
        );
        assert!(res_pu.adjusted_notes.iter().any(|n| n.measure == 0));
    }
}

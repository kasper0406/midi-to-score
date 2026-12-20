//! Deterministic repeat section detector for unfolded piano scores.
//!
//! Identifies verbatim repeated sections (with optional 1- or 2-bar 1st/2nd volta endings)
//! using a two-stage coarse-to-fine similarity pipeline and exact 1D weighted interval
//! scheduling DP without mutating input notes or beat grids.

use std::collections::{BTreeMap, HashMap};

use score_domain::events::{QuantizedNote, TimeSignature};
use score_domain::numeric::{cmp_f64_numpy, normalize_zero, round_ties_even};
use serde::{Deserialize, Serialize};

use super::{MeasureLayout, DIVISIONS_PER_QUARTER};

/// Schema version emitted in `repeat_map["schema_version"]`.
pub const REPEAT_MAP_SCHEMA_VERSION: u32 = 1;

/// Rolled-chord arpeggio direction used to distinguish pass 1 vs pass 2 articulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArpeggiateDirection {
    Up,
    Down,
}

impl ArpeggiateDirection {
    /// Parse `"up"` or `"down"` into an [`ArpeggiateDirection`].
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "up" => Some(Self::Up),
            "down" => Some(Self::Down),
            _ => None,
        }
    }
}

/// Configuration thresholds for repeat section detection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RepeatConfig {
    pub min_bars: usize,
    pub max_volta_bars: usize,
    pub min_mean_notes_per_bar: f64,
    pub min_total_notes_per_pass: usize,
    pub coarse_cosine_thresh: f64,
    pub pitch_onset_f1_thresh: f64,
    pub pitch_f1_thresh: f64,
    pub min_bar_pitch_f1_thresh: f64,
    pub per_staff_f1_thresh: f64,
    pub volta_distinct_f1_max: f64,
}

impl Default for RepeatConfig {
    fn default() -> Self {
        Self {
            min_bars: 4,
            max_volta_bars: 2,
            min_mean_notes_per_bar: 2.0,
            min_total_notes_per_pass: 16,
            coarse_cosine_thresh: 0.85,
            pitch_onset_f1_thresh: 0.90,
            pitch_f1_thresh: 0.92,
            min_bar_pitch_f1_thresh: 0.75,
            per_staff_f1_thresh: 0.88,
            volta_distinct_f1_max: 0.70,
        }
    }
}

/// Pairwise similarity metrics aggregated across a repeated section.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RepeatSimilarity {
    pub pitch_onset_f1: f64,
    pub pitch_f1: f64,
    pub rh_f1: f64,
    pub lh_f1: f64,
    pub min_bar_f1: f64,
}

impl RepeatSimilarity {
    fn rounded_6(self) -> Self {
        Self {
            pitch_onset_f1: round_6(self.pitch_onset_f1),
            pitch_f1: round_6(self.pitch_f1),
            rh_f1: round_6(self.rh_f1),
            lh_f1: round_6(self.lh_f1),
            min_bar_f1: round_6(self.min_bar_f1),
        }
    }
}

/// Detected repeated section in 1-indexed unfolded measure coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatSection {
    pub unfolded_pass1: (i32, i32),
    pub unfolded_pass2: (i32, i32),
    pub volta1_unfolded: Option<(i32, i32)>,
    pub volta2_unfolded: Option<(i32, i32)>,
    pub kept_pass: i32,
    pub times: i32,
    pub similarity: RepeatSimilarity,
}

/// Extracted per-measure structural and timing attributes supplied to [`detect_repeat_sections`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatBarInput {
    pub measure: i32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub time_sig: TimeSignature,
    pub nominal_time_sig: TimeSignature,
    pub qpb: f64,
    pub key_fifths: i32,
    pub key_mode: String,
    pub tempo_bpm: f64,
    pub beat_unit: Option<String>,
    pub dotted: Option<bool>,
    pub sound_tempo: Option<String>,
}

/// Unfolded pass bounds used for velocity-contrast validation against an existing repeat map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepeatSpan {
    pub unfolded_pass1: (i32, i32),
    pub unfolded_pass2: (i32, i32),
}

/// Per-pass wall-clock range for one visual measure in `repeat_map["visual_measure_times"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatPassTime {
    pub pass_index: i32,
    pub unfolded_measure: i32,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Mapping from one visual measure number to its unfolded measure(s) and pass timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualMeasureTime {
    pub visual_measure: i32,
    pub unfolded_measures: Vec<i32>,
    pub passes: Vec<RepeatPassTime>,
}

/// One chronological playthrough segment in `repeat_map["playthrough_timeline"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaythroughSegment {
    pub pass_index: i32,
    pub unfolded_measures: [i32; 2],
    pub visual_measures: [i32; 2],
    pub start_sec: f64,
    pub end_sec: f64,
}

/// JSON-serializable repeat description inside `repeat_map["repeats"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatSectionPayload {
    pub unfolded_pass1: [i32; 2],
    pub unfolded_pass2: [i32; 2],
    pub volta1_unfolded: Option<[i32; 2]>,
    pub volta2_unfolded: Option<[i32; 2]>,
    pub visual_body: [i32; 2],
    pub visual_volta1: Option<[i32; 2]>,
    pub visual_volta2: Option<[i32; 2]>,
    pub kept_pass: i32,
    pub times: i32,
    pub similarity: RepeatSimilarity,
}

/// Complete JSON-serializable `repeat_map` payload (schema v1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatMapPayload {
    pub schema_version: u32,
    pub folded: bool,
    pub repeats: Vec<RepeatSectionPayload>,
    pub playthrough_timeline: Vec<PlaythroughSegment>,
    pub visual_measure_times: Vec<VisualMeasureTime>,
    pub unfolded_to_visual: BTreeMap<String, i32>,
    pub visual_to_unfolded: BTreeMap<String, Vec<i32>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BarStructSig {
    ts_num: i32,
    ts_den: i32,
    qpb_micro: i64,
    key_fifths: i32,
    key_mode: String,
    beat_unit: String,
    dotted: bool,
    bpm_int: i32,
    sound_tempo: String,
}

#[derive(Debug, Clone, Default)]
struct BarFineData {
    n_all: usize,
    n_rh: usize,
    n_lh: usize,
    all_pitch: Vec<(i32, usize)>,
    rh_pitch: Vec<(i32, usize)>,
    lh_pitch: Vec<(i32, usize)>,
    po_by_pitch: Vec<(i32, Vec<i32>)>,
}

#[derive(Debug, Clone)]
struct Candidate {
    start: usize,
    length: usize,
    volta_bars: usize,
    weight: f64,
    section: RepeatSection,
}

#[derive(Debug, Clone, Copy)]
struct BarVelocityFeatures {
    all_mean: f64,
    top25_mean: f64,
    rh_mean: Option<f64>,
    lh_mean: Option<f64>,
    mel_top_mean: Option<f64>,
    rh_top_mean: Option<f64>,
}

#[inline]
fn round_6(x: f64) -> f64 {
    normalize_zero(round_ties_even(x * 1_000_000.0) / 1_000_000.0)
}

/// Return `(musicxml_beat_unit, dotted)` for the active metrical pulse duration.
pub fn metronome_beat_unit(ts: TimeSignature, qpb: Option<f64>) -> (&'static str, bool) {
    let q = match qpb {
        Some(v) if v > 0.0 => v,
        _ => ts.quarters_per_beat(),
    };
    const CANDIDATES: [(f64, (&str, bool)); 9] = [
        (4.0, ("whole", false)),
        (3.0, ("half", true)),
        (2.0, ("half", false)),
        (1.5, ("quarter", true)),
        (1.0, ("quarter", false)),
        (0.75, ("eighth", true)),
        (0.5, ("eighth", false)),
        (0.375, ("16th", true)),
        (0.25, ("16th", false)),
    ];
    for (ref_q, spec) in CANDIDATES {
        if (q - ref_q).abs() <= 1e-3 {
            return spec;
        }
    }
    if ts.is_compound() {
        return if ts.denominator == 16 {
            ("eighth", true)
        } else {
            ("quarter", true)
        };
    }
    match ts.denominator {
        2 => ("half", false),
        8 => ("eighth", false),
        16 => ("16th", false),
        _ => ("quarter", false),
    }
}

/// Format MusicXML `<sound tempo=...>` in quarter-notes/min without double-rounding.
pub fn format_sound_tempo(beat_bpm: f64, qpb: f64) -> String {
    let clamped = (beat_bpm * qpb).clamp(5.0, 1200.0);
    let val = round_ties_even(clamped * 100.0) / 100.0;
    if (val - round_ties_even(val)).abs() < 1e-6 {
        format!("{}", round_ties_even(val) as i64)
    } else {
        let s = format!("{val:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn multiset_f1(ca: &[(i32, usize)], na: usize, cb: &[(i32, usize)], nb: usize) -> f64 {
    if na == 0 && nb == 0 {
        return 1.0;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut inter = 0usize;
    while i < ca.len() && j < cb.len() {
        match ca[i].0.cmp(&cb[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += ca[i].1.min(cb[j].1);
                i += 1;
                j += 1;
            }
        }
    }
    (2.0 * (inter as f64)) / ((na + nb) as f64)
}

fn pitch_onset_f1(
    po_a: &[(i32, Vec<i32>)],
    na: usize,
    po_b: &[(i32, Vec<i32>)],
    nb: usize,
    tol_slots: i32,
) -> f64 {
    if na == 0 && nb == 0 {
        return 1.0;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    let mut matched = 0usize;
    let mut pa = 0usize;
    let mut pb = 0usize;
    while pa < po_a.len() && pb < po_b.len() {
        match po_a[pa].0.cmp(&po_b[pb].0) {
            std::cmp::Ordering::Less => pa += 1,
            std::cmp::Ordering::Greater => pb += 1,
            std::cmp::Ordering::Equal => {
                let sa = &po_a[pa].1;
                let sb = &po_b[pb].1;
                let mut i = 0usize;
                let mut j = 0usize;
                while i < sa.len() && j < sb.len() {
                    let diff = sa[i] - sb[j];
                    if (-tol_slots..=tol_slots).contains(&diff) {
                        matched += 1;
                        i += 1;
                        j += 1;
                    } else if diff < 0 {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                pa += 1;
                pb += 1;
            }
        }
    }
    (2.0 * (matched as f64)) / ((na + nb) as f64)
}

fn bar_velocity_features(
    vels_all: &[f64],
    vels_rh: &[f64],
    vels_lh: &[f64],
    mel_top_slots: &HashMap<i32, (i32, f64)>,
    rh_top_slots: &HashMap<i32, (i32, f64)>,
) -> Option<BarVelocityFeatures> {
    let n = vels_all.len();
    if n == 0 {
        return None;
    }
    let all_mean = vels_all.iter().sum::<f64>() / (n as f64);
    let k_top = (n + 3).div_euclid(4).max(1);
    let mut sorted_vels = vels_all.to_vec();
    sorted_vels.sort_by(|&a, &b| cmp_f64_numpy(b, a));
    let top25_mean = sorted_vels[..k_top].iter().sum::<f64>() / (k_top as f64);
    let rh_mean = (!vels_rh.is_empty()).then(|| vels_rh.iter().sum::<f64>() / (vels_rh.len() as f64));
    let lh_mean = (!vels_lh.is_empty()).then(|| vels_lh.iter().sum::<f64>() / (vels_lh.len() as f64));
    let mel_top_mean = (!mel_top_slots.is_empty()).then(|| {
        mel_top_slots.values().map(|&(_p, v)| v).sum::<f64>() / (mel_top_slots.len() as f64)
    });
    let rh_top_mean = (!rh_top_slots.is_empty()).then(|| {
        rh_top_slots.values().map(|&(_p, v)| v).sum::<f64>() / (rh_top_slots.len() as f64)
    });
    Some(BarVelocityFeatures {
        all_mean,
        top25_mean,
        rh_mean,
        lh_mean,
        mel_top_mean,
        rh_top_mean,
    })
}

fn bar_vel_pair_exceeds(
    f1: Option<BarVelocityFeatures>,
    f2: Option<BarVelocityFeatures>,
    thresh: f64,
) -> bool {
    let (Some(a), Some(b)) = (f1, f2) else {
        return false;
    };
    if (a.all_mean - b.all_mean).abs() >= thresh || (a.top25_mean - b.top25_mean).abs() >= thresh {
        return true;
    }
    for (oa, ob) in [
        (a.rh_mean, b.rh_mean),
        (a.lh_mean, b.lh_mean),
        (a.mel_top_mean, b.mel_top_mean),
        (a.rh_top_mean, b.rh_top_mean),
    ] {
        if let (Some(va), Some(vb)) = (oa, ob) {
            if (va - vb).abs() >= thresh {
                return true;
            }
        }
    }
    false
}

/// Return `true` if any folded repeat body bar pair in `repeat_spans` exceeds `max_bar_vel_diff`.
pub fn repeat_map_violates_velocity_contrast(
    notes: &[QuantizedNote],
    layout: &MeasureLayout,
    repeat_spans: &[RepeatSpan],
    max_bar_vel_diff: f64,
) -> bool {
    if repeat_spans.is_empty() || layout.is_empty() || notes.is_empty() {
        return false;
    }

    let mut vels_all: HashMap<i32, Vec<f64>> = HashMap::new();
    let mut vels_rh: HashMap<i32, Vec<f64>> = HashMap::new();
    let mut vels_lh: HashMap<i32, Vec<f64>> = HashMap::new();
    let mut mel_top: HashMap<i32, HashMap<i32, (i32, f64)>> = HashMap::new();
    let mut rh_top: HashMap<i32, HashMap<i32, (i32, f64)>> = HashMap::new();

    let div_per_q = DIVISIONS_PER_QUARTER as f64;
    let slot_scale = 4.0 / div_per_q;

    for nt in notes {
        if nt.is_grace {
            continue;
        }
        let on_d = (nt.onset_quarter * div_per_q + 0.5) as i32;
        let (m_on, rel_on) = layout.div_to_measure_rel(on_d);
        if m_on < 1 {
            continue;
        }
        let slot = ((rel_on as f64) * slot_scale + 0.5) as i32;
        let vf = nt.velocity as f64;
        let pi = nt.pitch;
        vels_all.entry(m_on).or_default().push(vf);

        let m_map = mel_top.entry(m_on).or_default();
        match m_map.get(&slot).copied() {
            Some((prev_p, prev_v)) if !(pi > prev_p || (pi == prev_p && vf > prev_v)) => {}
            _ => {
                m_map.insert(slot, (pi, vf));
            }
        }

        if nt.staff == 2 {
            vels_lh.entry(m_on).or_default().push(vf);
        } else {
            vels_rh.entry(m_on).or_default().push(vf);
            let r_map = rh_top.entry(m_on).or_default();
            match r_map.get(&slot).copied() {
                Some((prev_p, prev_v)) if !(pi > prev_p || (pi == prev_p && vf > prev_v)) => {}
                _ => {
                    r_map.insert(slot, (pi, vf));
                }
            }
        }
    }

    let mut feats_cache: HashMap<i32, Option<BarVelocityFeatures>> = HashMap::new();
    let mut get_feat = |bm: i32| -> Option<BarVelocityFeatures> {
        if let Some(&cached) = feats_cache.get(&bm) {
            return cached;
        }
        let empty_v: Vec<f64> = Vec::new();
        let empty_m: HashMap<i32, (i32, f64)> = HashMap::new();
        let f = bar_velocity_features(
            vels_all.get(&bm).unwrap_or(&empty_v),
            vels_rh.get(&bm).unwrap_or(&empty_v),
            vels_lh.get(&bm).unwrap_or(&empty_v),
            mel_top.get(&bm).unwrap_or(&empty_m),
            rh_top.get(&bm).unwrap_or(&empty_m),
        );
        feats_cache.insert(bm, f);
        f
    };

    for sp in repeat_spans {
        let (s1, e1) = sp.unfolded_pass1;
        let (s2, e2) = sp.unfolded_pass2;
        let span = (e1 - s1 + 1).min(e2 - s2 + 1).max(0);
        for k in 0..span {
            if bar_vel_pair_exceeds(get_feat(s1 + k), get_feat(s2 + k), max_bar_vel_diff) {
                return true;
            }
        }
    }
    false
}

/// Assemble the pure JSON-serializable `repeat_map` payload from selected repeat sections.
pub fn build_repeat_map_payload(
    selected: &[RepeatSection],
    first_measure: i32,
    last_measure: i32,
    starts_sec: &HashMap<i32, f64>,
    ends_sec: &HashMap<i32, f64>,
) -> RepeatMapPayload {
    let mut unfolded_to_visual: BTreeMap<String, i32> = BTreeMap::new();
    let mut visual_to_unfolded: BTreeMap<String, Vec<i32>> = BTreeMap::new();
    let mut visual_measure_times: Vec<VisualMeasureTime> = Vec::new();
    let mut repeats_out: Vec<RepeatSectionPayload> = Vec::new();
    let mut timeline: Vec<PlaythroughSegment> = Vec::new();

    if last_measure < first_measure {
        return RepeatMapPayload {
            schema_version: REPEAT_MAP_SCHEMA_VERSION,
            folded: false,
            repeats: repeats_out,
            playthrough_timeline: timeline,
            visual_measure_times,
            unfolded_to_visual,
            visual_to_unfolded,
        };
    }

    let get_s = |m: i32| -> f64 { starts_sec.get(&m).copied().unwrap_or(0.0) };
    let get_e = |m: i32| -> f64 { ends_sec.get(&m).copied().unwrap_or(0.0) };

    let rep_by_start: HashMap<i32, &RepeatSection> = selected
        .iter()
        .map(|r| (r.unfolded_pass1.0, r))
        .collect();

    let mut next_visual: i32 = 1;
    let mut plain_run_u_start: Option<i32> = None;
    let mut plain_run_v_start: Option<i32> = None;
    let mut plain_run_u_end: Option<i32> = None;
    let mut plain_run_v_end: Option<i32> = None;

    if first_measure == 0 {
        unfolded_to_visual.insert("0".to_string(), 0);
        visual_to_unfolded.insert("0".to_string(), vec![0]);
        visual_measure_times.push(VisualMeasureTime {
            visual_measure: 0,
            unfolded_measures: vec![0],
            passes: vec![RepeatPassTime {
                pass_index: 1,
                unfolded_measure: 0,
                start_sec: get_s(0),
                end_sec: get_e(0),
            }],
        });
        plain_run_u_start = Some(0);
        plain_run_v_start = Some(0);
        plain_run_u_end = Some(0);
        plain_run_v_end = Some(0);
    }

    let flush_plain_run = |timeline: &mut Vec<PlaythroughSegment>,
                           u_s: &mut Option<i32>,
                           v_s: &mut Option<i32>,
                           u_e: &mut Option<i32>,
                           v_e: &mut Option<i32>| {
        if let (Some(us), Some(vs), Some(ue), Some(ve)) = (*u_s, *v_s, *u_e, *v_e) {
            timeline.push(PlaythroughSegment {
                pass_index: 1,
                unfolded_measures: [us, ue],
                visual_measures: [vs, ve],
                start_sec: get_s(us),
                end_sec: get_e(ue),
            });
            *u_s = None;
            *v_s = None;
            *u_e = None;
            *v_e = None;
        }
    };

    let mut m: i32 = 1;
    while m <= last_measure {
        let Some(&rep) = rep_by_start.get(&m) else {
            let v_m = next_visual;
            next_visual += 1;
            unfolded_to_visual.insert(m.to_string(), v_m);
            visual_to_unfolded.insert(v_m.to_string(), vec![m]);
            visual_measure_times.push(VisualMeasureTime {
                visual_measure: v_m,
                unfolded_measures: vec![m],
                passes: vec![RepeatPassTime {
                    pass_index: 1,
                    unfolded_measure: m,
                    start_sec: get_s(m),
                    end_sec: get_e(m),
                }],
            });
            if plain_run_u_start.is_none() {
                plain_run_u_start = Some(m);
                plain_run_v_start = Some(v_m);
            }
            plain_run_u_end = Some(m);
            plain_run_v_end = Some(v_m);
            m += 1;
            continue;
        };

        flush_plain_run(
            &mut timeline,
            &mut plain_run_u_start,
            &mut plain_run_v_start,
            &mut plain_run_u_end,
            &mut plain_run_v_end,
        );

        let (p1_s, p1_e) = rep.unfolded_pass1;
        let (p2_s, p2_e) = rep.unfolded_pass2;
        let v1 = rep.volta1_unfolded;
        let v2 = rep.volta2_unfolded;
        let body_len = p1_e - p1_s + 1;

        let vis_body_s = next_visual;
        let vis_body_e = next_visual + body_len - 1;
        next_visual += body_len;

        for k in 0..body_len {
            let v_k = vis_body_s + k;
            let u1 = p1_s + k;
            let u2 = p2_s + k;
            unfolded_to_visual.insert(u1.to_string(), v_k);
            unfolded_to_visual.insert(u2.to_string(), v_k);
            visual_to_unfolded.insert(v_k.to_string(), vec![u1, u2]);
            visual_measure_times.push(VisualMeasureTime {
                visual_measure: v_k,
                unfolded_measures: vec![u1, u2],
                passes: vec![
                    RepeatPassTime {
                        pass_index: 1,
                        unfolded_measure: u1,
                        start_sec: get_s(u1),
                        end_sec: get_e(u1),
                    },
                    RepeatPassTime {
                        pass_index: 2,
                        unfolded_measure: u2,
                        start_sec: get_s(u2),
                        end_sec: get_e(u2),
                    },
                ],
            });
        }

        let mut vis_v1: Option<[i32; 2]> = None;
        if let Some((v1_s, v1_e)) = v1 {
            let v1_len = v1_e - v1_s + 1;
            let vis_v1_s = next_visual;
            let vis_v1_e = next_visual + v1_len - 1;
            next_visual += v1_len;
            vis_v1 = Some([vis_v1_s, vis_v1_e]);
            for k in 0..v1_len {
                let u_k = v1_s + k;
                let v_k = vis_v1_s + k;
                unfolded_to_visual.insert(u_k.to_string(), v_k);
                visual_to_unfolded.insert(v_k.to_string(), vec![u_k]);
                visual_measure_times.push(VisualMeasureTime {
                    visual_measure: v_k,
                    unfolded_measures: vec![u_k],
                    passes: vec![RepeatPassTime {
                        pass_index: 1,
                        unfolded_measure: u_k,
                        start_sec: get_s(u_k),
                        end_sec: get_e(u_k),
                    }],
                });
            }
        }

        let mut vis_v2: Option<[i32; 2]> = None;
        if let Some((v2_s, v2_e)) = v2 {
            let v2_len = v2_e - v2_s + 1;
            let vis_v2_s = next_visual;
            let vis_v2_e = next_visual + v2_len - 1;
            next_visual += v2_len;
            vis_v2 = Some([vis_v2_s, vis_v2_e]);
            for k in 0..v2_len {
                let u_k = v2_s + k;
                let v_k = vis_v2_s + k;
                unfolded_to_visual.insert(u_k.to_string(), v_k);
                visual_to_unfolded.insert(v_k.to_string(), vec![u_k]);
                visual_measure_times.push(VisualMeasureTime {
                    visual_measure: v_k,
                    unfolded_measures: vec![u_k],
                    passes: vec![RepeatPassTime {
                        pass_index: 2,
                        unfolded_measure: u_k,
                        start_sec: get_s(u_k),
                        end_sec: get_e(u_k),
                    }],
                });
            }
        }

        repeats_out.push(RepeatSectionPayload {
            unfolded_pass1: [p1_s, p1_e],
            unfolded_pass2: [p2_s, p2_e],
            volta1_unfolded: v1.map(|(a, b)| [a, b]),
            volta2_unfolded: v2.map(|(a, b)| [a, b]),
            visual_body: [vis_body_s, vis_body_e],
            visual_volta1: vis_v1,
            visual_volta2: vis_v2,
            kept_pass: rep.kept_pass,
            times: rep.times,
            similarity: rep.similarity.rounded_6(),
        });

        timeline.push(PlaythroughSegment {
            pass_index: 1,
            unfolded_measures: [p1_s, p1_e],
            visual_measures: [vis_body_s, vis_body_e],
            start_sec: get_s(p1_s),
            end_sec: get_e(p1_e),
        });
        if let (Some((v1_s, v1_e)), Some(vv1)) = (v1, vis_v1) {
            timeline.push(PlaythroughSegment {
                pass_index: 1,
                unfolded_measures: [v1_s, v1_e],
                visual_measures: vv1,
                start_sec: get_s(v1_s),
                end_sec: get_e(v1_e),
            });
        }
        timeline.push(PlaythroughSegment {
            pass_index: 2,
            unfolded_measures: [p2_s, p2_e],
            visual_measures: [vis_body_s, vis_body_e],
            start_sec: get_s(p2_s),
            end_sec: get_e(p2_e),
        });
        if let (Some((v2_s, v2_e)), Some(vv2)) = (v2, vis_v2) {
            timeline.push(PlaythroughSegment {
                pass_index: 2,
                unfolded_measures: [v2_s, v2_e],
                visual_measures: vv2,
                start_sec: get_s(v2_s),
                end_sec: get_e(v2_e),
            });
        }

        let span_last = v2.map_or(p2_e, |(_, b)| b);
        m = span_last + 1;
    }

    flush_plain_run(
        &mut timeline,
        &mut plain_run_u_start,
        &mut plain_run_v_start,
        &mut plain_run_u_end,
        &mut plain_run_v_end,
    );

    RepeatMapPayload {
        schema_version: REPEAT_MAP_SCHEMA_VERSION,
        folded: !repeats_out.is_empty(),
        repeats: repeats_out,
        playthrough_timeline: timeline,
        visual_measure_times,
        unfolded_to_visual,
        visual_to_unfolded,
    }
}

fn sorted_pitch_counts(map: HashMap<i32, usize>) -> Vec<(i32, usize)> {
    let mut out: Vec<(i32, usize)> = map.into_iter().collect();
    out.sort_unstable_by_key(|&(p, _)| p);
    out
}

fn sorted_po_by_pitch(map: HashMap<i32, Vec<i32>>) -> Vec<(i32, Vec<i32>)> {
    let mut out: Vec<(i32, Vec<i32>)> = map
        .into_iter()
        .map(|(p, mut slots)| {
            slots.sort_unstable();
            (p, slots)
        })
        .collect();
    out.sort_unstable_by_key(|(p, _)| *p);
    out
}

fn cand_tie_cmp(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    a.length
        .cmp(&b.length)
        .then_with(|| b.volta_bars.cmp(&a.volta_bars))
        .then_with(|| cmp_f64_numpy(a.section.similarity.pitch_f1, b.section.similarity.pitch_f1))
        .then_with(|| {
            cmp_f64_numpy(
                a.section.similarity.pitch_onset_f1,
                b.section.similarity.pitch_onset_f1,
            )
        })
        .then_with(|| b.start.cmp(&a.start))
}

/// Detect non-overlapping, non-nested verbatim repeat sections without mutating inputs.
/// The repeat payload of an engraving that folds nothing: every measure printed once, with its
/// recording times from `bars`.
pub fn unfolded_repeat_map(layout: &MeasureLayout, bars: &[RepeatBarInput]) -> RepeatMapPayload {
    let starts_sec: HashMap<i32, f64> = bars.iter().map(|b| (b.measure, b.start_sec)).collect();
    let ends_sec: HashMap<i32, f64> = bars.iter().map(|b| (b.measure, b.end_sec)).collect();
    build_repeat_map_payload(
        &[],
        layout.first_measure,
        layout.last_measure,
        &starts_sec,
        &ends_sec,
    )
}

pub fn detect_repeat_sections(
    notes: &[QuantizedNote],
    layout: &MeasureLayout,
    bars: &[RepeatBarInput],
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, ArpeggiateDirection>>,
    max_bar_vel_diff: Option<f64>,
) -> RepeatMapPayload {
    detect_repeat_sections_with_clef_locks(
        notes,
        layout,
        bars,
        config,
        arpeggiate_by_index,
        max_bar_vel_diff,
        None,
    )
}

/// Per-measure (1-based) clef-lock signature `[staff 1, staff 2]` (`0` unlocked, `1` treble, `2` bass),
/// see [`crate::interpretation::clefs::clef_lock_signature`]. Measures absent from the map are unlocked.
pub type ClefLockSigs = BTreeMap<i32, [u8; 2]>;

/// `true` when two ranges of measures that fold into one print carry different clef-lock signatures.
fn clef_lock_ranges_differ(
    sig: &dyn Fn(i32) -> [u8; 2],
    a_start: i32,
    b_start: i32,
    len: i32,
) -> bool {
    (0..len).any(|k| sig(a_start + k) != sig(b_start + k))
}

/// `true` when folding a repeat would merge bars whose clef locks differ: pass 1 vs pass 2, or the
/// first vs the second ending (volta) when the section has endings. `sig` maps a 1-based unfolded
/// measure to its clef-lock signature.
pub fn repeat_violates_clef_locks(
    sig: &dyn Fn(i32) -> [u8; 2],
    pass1: (i32, i32),
    pass2: (i32, i32),
    volta1: Option<(i32, i32)>,
    volta2: Option<(i32, i32)>,
) -> bool {
    if clef_lock_ranges_differ(sig, pass1.0, pass2.0, pass1.1 - pass1.0 + 1) {
        return true;
    }
    if let (Some(v1), Some(v2)) = (volta1, volta2) {
        if clef_lock_ranges_differ(sig, v1.0, v2.0, v1.1 - v1.0 + 1) {
            return true;
        }
    }
    false
}

/// `true` when a (folded) repeat map pairs up bars whose clef locks differ, so it must not be reused.
pub fn repeat_map_violates_clef_locks(
    rm: &RepeatMapPayload,
    sig: &dyn Fn(i32) -> [u8; 2],
) -> bool {
    rm.folded
        && rm.repeats.iter().any(|r| {
            repeat_violates_clef_locks(
                sig,
                (r.unfolded_pass1[0], r.unfolded_pass1[1]),
                (r.unfolded_pass2[0], r.unfolded_pass2[1]),
                r.volta1_unfolded.map(|v| (v[0], v[1])),
                r.volta2_unfolded.map(|v| (v[0], v[1])),
            )
        })
}

/// [`detect_repeat_sections`] that additionally refuses candidates whose two passes (or endings)
/// differ in clef-lock assignment (`clef_lock_sigs`, `None` = no clef locks).
#[allow(clippy::too_many_arguments)]
pub fn detect_repeat_sections_with_clef_locks(
    notes: &[QuantizedNote],
    layout: &MeasureLayout,
    bars: &[RepeatBarInput],
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, ArpeggiateDirection>>,
    max_bar_vel_diff: Option<f64>,
    clef_lock_sigs: Option<&ClefLockSigs>,
) -> RepeatMapPayload {
    let first_m = layout.first_measure;
    let last_m = layout.last_measure;

    let mut starts_sec: HashMap<i32, f64> = HashMap::with_capacity(bars.len());
    let mut ends_sec: HashMap<i32, f64> = HashMap::with_capacity(bars.len());
    let mut bar_by_measure: HashMap<i32, &RepeatBarInput> = HashMap::with_capacity(bars.len());
    for b in bars {
        starts_sec.insert(b.measure, b.start_sec);
        ends_sec.insert(b.measure, b.end_sec);
        bar_by_measure.insert(b.measure, b);
    }

    let min_bars = config.min_bars.max(1);
    let max_volta = config.max_volta_bars;

    // Compared in usize with saturation: thresholds come from caller-supplied options.
    if layout.is_empty() || (last_m.max(0) as usize) < min_bars.saturating_mul(2) || notes.is_empty() {
        return build_repeat_map_payload(&[], first_m, last_m, &starts_sec, &ends_sec);
    }

    let num_bars = last_m as usize;

    // Step 1: Precompute structural attributes & prefix sums per measure 1..=num_bars
    let mut is_full_bar = vec![false; num_bars + 1];
    let mut struct_sig: Vec<Option<BarStructSig>> = vec![None; num_bars + 1];

    for m_idx in 1..=num_bars {
        let m = m_idx as i32;
        if let Some(&bar) = bar_by_measure.get(&m) {
            let nom_divs = ((bar.time_sig.quarters_per_bar() * (DIVISIONS_PER_QUARTER as f64))
                .round_ties_even() as i32)
                .max(1);
            let seg_nom_divs = ((bar.nominal_time_sig.quarters_per_bar()
                * (DIVISIONS_PER_QUARTER as f64))
                .round_ties_even() as i32)
                .max(1);
            let m_len = layout.length(m);
            is_full_bar[m_idx] = (m_len == nom_divs) && (m_len == seg_nom_divs);

            let raw_tempo_m = bar.tempo_bpm.clamp(5.0, 1200.0);
            let bpm_int = round_ties_even(raw_tempo_m) as i32;
            let (beat_unit, dotted) = match (&bar.beat_unit, bar.dotted) {
                (Some(bu), Some(dot)) => (bu.clone(), dot),
                _ => {
                    let (bu, dot) = metronome_beat_unit(bar.time_sig, Some(bar.qpb));
                    (bu.to_string(), dot)
                }
            };
            let sound_tempo = bar
                .sound_tempo
                .clone()
                .unwrap_or_else(|| format_sound_tempo(raw_tempo_m, bar.qpb));
            let qpb_micro = round_ties_even(bar.qpb * 1_000_000.0) as i64;
            struct_sig[m_idx] = Some(BarStructSig {
                ts_num: bar.time_sig.numerator,
                ts_den: bar.time_sig.denominator,
                qpb_micro,
                key_fifths: bar.key_fifths,
                key_mode: bar.key_mode.clone(),
                beat_unit,
                dotted,
                bpm_int,
                sound_tempo,
            });
        }
    }

    let mut bad_bar_pref = vec![0i32; num_bars + 2];
    let mut change_pref = vec![0i32; num_bars + 2];
    for m in 1..=num_bars {
        bad_bar_pref[m + 1] = bad_bar_pref[m] + if is_full_bar[m] { 0 } else { 1 };
        let changed = if m > 1 && struct_sig[m] != struct_sig[m - 1] {
            1
        } else {
            0
        };
        change_pref[m + 1] = change_pref[m] + changed;
    }

    let span_structurally_uniform = |s: usize, e: usize| -> bool {
        if bad_bar_pref[e] - bad_bar_pref[s] > 0 {
            return false;
        }
        if e - s > 1 && (change_pref[e] - change_pref[s + 1]) > 0 {
            return false;
        }
        true
    };

    // Group non-grace attack notes per bar (1..=num_bars) and detect active ties crossing barlines
    let mut tie_crosses_before = vec![false; num_bars + 2];
    let mut coarse_mat = vec![[0.0_f64; 48]; num_bars];

    let mut all_pitch_bars: Vec<HashMap<i32, usize>> = vec![HashMap::new(); num_bars + 1];
    let mut rh_pitch_bars: Vec<HashMap<i32, usize>> = vec![HashMap::new(); num_bars + 1];
    let mut lh_pitch_bars: Vec<HashMap<i32, usize>> = vec![HashMap::new(); num_bars + 1];
    let mut po_bars: Vec<HashMap<i32, Vec<i32>>> = vec![HashMap::new(); num_bars + 1];
    let mut n_all_bar = vec![0usize; num_bars + 1];
    let mut n_rh_bar = vec![0usize; num_bars + 1];
    let mut n_lh_bar = vec![0usize; num_bars + 1];

    let track_vel = max_bar_vel_diff.is_some();
    let mut vels_all_bar: Vec<Vec<f64>> = if track_vel {
        vec![Vec::new(); num_bars + 1]
    } else {
        Vec::new()
    };
    let mut vels_rh_bar: Vec<Vec<f64>> = if track_vel {
        vec![Vec::new(); num_bars + 1]
    } else {
        Vec::new()
    };
    let mut vels_lh_bar: Vec<Vec<f64>> = if track_vel {
        vec![Vec::new(); num_bars + 1]
    } else {
        Vec::new()
    };
    let mut mel_top_bar: Vec<HashMap<i32, (i32, f64)>> = if track_vel {
        vec![HashMap::new(); num_bars + 1]
    } else {
        Vec::new()
    };
    let mut rh_top_bar: Vec<HashMap<i32, (i32, f64)>> = if track_vel {
        vec![HashMap::new(); num_bars + 1]
    } else {
        Vec::new()
    };
    let track_arp = arpeggiate_by_index.is_some();
    let mut arp_sigs_bar: Vec<BTreeMap<(i32, i32, ArpeggiateDirection), usize>> = if track_arp {
        vec![BTreeMap::new(); num_bars + 1]
    } else {
        Vec::new()
    };

    let bar_count = (last_m - first_m + 1).max(0) as usize;
    let mut bar_starts_list = Vec::with_capacity(bar_count);
    let mut bar_ends_list = Vec::with_capacity(bar_count);
    let mut bar_lens_list = Vec::with_capacity(bar_count);
    for m in first_m..=last_m {
        let s = layout.start(m);
        let e = layout.end(m);
        bar_starts_list.push(s);
        bar_ends_list.push(e);
        bar_lens_list.push(e - s);
    }

    let total_divs = layout.total_divs;
    let div_per_q = DIVISIONS_PER_QUARTER as f64;
    let slot_scale = 4.0 / div_per_q;

    for (nt_idx, nt) in notes.iter().enumerate() {
        if nt.is_grace {
            continue;
        }
        let mut on_d = (nt.onset_quarter * div_per_q + 0.5) as i32;
        if on_d < 0 {
            on_d = 0;
        }
        if on_d >= total_divs {
            continue;
        }
        let mut dur_d = (nt.duration_quarter * div_per_q + 0.5) as i32;
        if dur_d < 1 {
            dur_d = 1;
        }
        let end_d = on_d.saturating_add(dur_d);

        let idx_on = bar_ends_list.partition_point(|&e| e <= on_d);
        let m_on = first_m + (idx_on as i32);
        if m_on > last_m || idx_on >= bar_ends_list.len() {
            continue;
        }

        if end_d > bar_ends_list[idx_on] {
            let end_clamped = if end_d < total_divs {
                end_d - 1
            } else {
                total_divs - 1
            };
            let m_end_clamped = first_m + (bar_ends_list.partition_point(|&e| e <= end_clamped) as i32);
            let b_lo = if m_on < 0 { 1 } else { m_on + 1 };
            let b_hi = m_end_clamped.min(last_m);
            for b in b_lo..=b_hi {
                let b_start = layout.start(b);
                if on_d < b_start && b_start < end_d {
                    tie_crosses_before[b as usize] = true;
                }
            }
        }

        if m_on < 1 {
            continue;
        }

        let m_u = m_on as usize;
        let rel_on_d = on_d - bar_starts_list[idx_on];
        let bar_len_d = if bar_lens_list[idx_on] != 0 {
            bar_lens_list[idx_on]
        } else {
            1
        };
        let pitch = nt.pitch;
        let staff = nt.staff;
        let slot = ((rel_on_d as f64) * slot_scale + 0.5) as i32;

        // Coarse 48-dim feature accumulation
        let row = m_u - 1;
        let pc = pitch.rem_euclid(12) as usize;
        if staff == 2 {
            coarse_mat[row][12 + pc] += 1.0;
        } else {
            coarse_mat[row][pc] += 1.0;
        }
        let oct_bin = pitch.div_euclid(12).clamp(0, 11) as usize;
        coarse_mat[row][24 + oct_bin] += 1.0;
        let phase_bin = (rel_on_d * 12).div_euclid(bar_len_d).clamp(0, 11) as usize;
        coarse_mat[row][36 + phase_bin] += 1.0;

        // Fine multisets
        n_all_bar[m_u] += 1;
        if track_vel {
            let vel_f = nt.velocity as f64;
            vels_all_bar[m_u].push(vel_f);
            match mel_top_bar[m_u].get(&slot).copied() {
                Some((prev_p, prev_v)) if !(pitch > prev_p || (pitch == prev_p && vel_f > prev_v)) => {}
                _ => {
                    mel_top_bar[m_u].insert(slot, (pitch, vel_f));
                }
            }
            if staff == 2 {
                vels_lh_bar[m_u].push(vel_f);
            } else {
                vels_rh_bar[m_u].push(vel_f);
                match rh_top_bar[m_u].get(&slot).copied() {
                    Some((prev_p, prev_v))
                        if !(pitch > prev_p || (pitch == prev_p && vel_f > prev_v)) => {}
                    _ => {
                        rh_top_bar[m_u].insert(slot, (pitch, vel_f));
                    }
                }
            }
        }

        *all_pitch_bars[m_u].entry(pitch).or_insert(0) += 1;
        po_bars[m_u].entry(pitch).or_default().push(slot);
        if staff == 2 {
            n_lh_bar[m_u] += 1;
            *lh_pitch_bars[m_u].entry(pitch).or_insert(0) += 1;
        } else {
            n_rh_bar[m_u] += 1;
            *rh_pitch_bars[m_u].entry(pitch).or_insert(0) += 1;
        }
        if let Some(arp_map) = arpeggiate_by_index {
            if let Some(&arp_dir) = arp_map.get(&nt_idx) {
                *arp_sigs_bar[m_u].entry((staff, slot, arp_dir)).or_insert(0) += 1;
            }
        }
    }

    let vel_feats_bar: Vec<Option<BarVelocityFeatures>> = if track_vel {
        (0..=num_bars)
            .map(|b| {
                bar_velocity_features(
                    &vels_all_bar[b],
                    &vels_rh_bar[b],
                    &vels_lh_bar[b],
                    &mel_top_bar[b],
                    &rh_top_bar[b],
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut pref_all = vec![0usize; num_bars + 2];
    let mut pref_rh = vec![0usize; num_bars + 2];
    let mut pref_lh = vec![0usize; num_bars + 2];
    for m in 1..=num_bars {
        pref_all[m + 1] = pref_all[m] + n_all_bar[m];
        pref_rh[m + 1] = pref_rh[m] + n_rh_bar[m];
        pref_lh[m + 1] = pref_lh[m] + n_lh_bar[m];
    }

    let mut bar_fine: Vec<BarFineData> = Vec::with_capacity(num_bars + 1);
    bar_fine.push(BarFineData::default());
    for m in 1..=num_bars {
        bar_fine.push(BarFineData {
            n_all: n_all_bar[m],
            n_rh: n_rh_bar[m],
            n_lh: n_lh_bar[m],
            all_pitch: sorted_pitch_counts(std::mem::take(&mut all_pitch_bars[m])),
            rh_pitch: sorted_pitch_counts(std::mem::take(&mut rh_pitch_bars[m])),
            lh_pitch: sorted_pitch_counts(std::mem::take(&mut lh_pitch_bars[m])),
            po_by_pitch: sorted_po_by_pitch(std::mem::take(&mut po_bars[m])),
        });
    }

    // L2-normalize coarse matrix rows
    for row in &mut coarse_mat {
        let norm = row.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for val in row.iter_mut() {
                *val /= norm;
            }
        }
    }

    let mut pair_cache: HashMap<(usize, usize), (f64, f64, f64, f64)> = HashMap::new();
    let mut pair_metrics = |m1: usize, m2: usize| -> (f64, f64, f64, f64) {
        let key = if m1 <= m2 { (m1, m2) } else { (m2, m1) };
        if let Some(&cached) = pair_cache.get(&key) {
            return cached;
        }
        let f1 = &bar_fine[m1];
        let f2 = &bar_fine[m2];
        let po_f1 = pitch_onset_f1(&f1.po_by_pitch, f1.n_all, &f2.po_by_pitch, f2.n_all, 1);
        let p_f1 = multiset_f1(&f1.all_pitch, f1.n_all, &f2.all_pitch, f2.n_all);
        let rh_f1 = multiset_f1(&f1.rh_pitch, f1.n_rh, &f2.rh_pitch, f2.n_rh);
        let lh_f1 = multiset_f1(&f1.lh_pitch, f1.n_lh, &f2.lh_pitch, f2.n_lh);
        let val = (po_f1, p_f1, rh_f1, lh_f1);
        pair_cache.insert(key, val);
        val
    };

    // Stage 1 (diagonal prefix sums) + Stage 2 (fine multi-gate verification)
    let mut cands_by_end: HashMap<usize, Vec<Candidate>> = HashMap::new();
    let max_lag = num_bars / 2;

    for d in min_bars..=max_lag {
        let diag_len = num_bars - d;
        if diag_len < min_bars {
            break;
        }
        let mut diag_pref = Vec::with_capacity(diag_len + 1);
        diag_pref.push(0.0);
        let mut acc = 0.0;
        for i in 0..diag_len {
            let row_a = &coarse_mat[i];
            let row_b = &coarse_mat[i + d];
            let mut dot = 0.0;
            for c in 0..48 {
                dot += row_a[c] * row_b[c];
            }
            acc += dot;
            diag_pref.push(acc);
        }

        // Endings longer than `d - min_bars` leave a body shorter than `min_bars`.
        for v in 0..=max_volta.min(d - min_bars) {
            let l_len = d.saturating_sub(v);
            if l_len < min_bars {
                continue;
            }
            let span_len = 2 * l_len + 2 * v;
            if num_bars + 1 < span_len {
                continue;
            }
            let max_s = num_bars - span_len + 1;
            if max_s < 1 {
                continue;
            }

            let l_f = l_len as f64;
            let inv_l = 1.0 / l_f;
            for s0 in 0..max_s {
                let mean_cos = (diag_pref[s0 + l_len] - diag_pref[s0]) / l_f;
                if mean_cos < config.coarse_cosine_thresh - 1e-12 {
                    continue;
                }

                let s = s0 + 1;
                let span_end = s + span_len;

                if !span_structurally_uniform(s, span_end) {
                    continue;
                }

                let b_p1_end = s + l_len;
                let b_p2_start = s + d;
                let b_p2_end = s + d + l_len;
                if let Some(sigs) = clef_lock_sigs {
                    let volta = |a: usize| (v > 0).then(|| (a as i32, (a + v - 1) as i32));
                    let sig = |m: i32| sigs.get(&m).copied().unwrap_or([0, 0]);
                    if repeat_violates_clef_locks(
                        &sig,
                        (s as i32, (b_p1_end - 1) as i32),
                        (b_p2_start as i32, (b_p2_end - 1) as i32),
                        volta(b_p1_end),
                        volta(b_p2_end),
                    ) {
                        continue;
                    }
                }
                if tie_crosses_before[s]
                    || tie_crosses_before[b_p1_end]
                    || tie_crosses_before[b_p2_start]
                    || tie_crosses_before[b_p2_end]
                    || tie_crosses_before[span_end]
                {
                    continue;
                }

                let n1 = pref_all[b_p1_end] - pref_all[s];
                let n2 = pref_all[b_p2_end] - pref_all[b_p2_start];
                if n1 < config.min_total_notes_per_pass
                    || n2 < config.min_total_notes_per_pass
                    || ((n1 as f64) / l_f) < config.min_mean_notes_per_bar
                    || ((n2 as f64) / l_f) < config.min_mean_notes_per_bar
                {
                    continue;
                }

                let mut sum_po = 0.0;
                let mut sum_p = 0.0;
                let mut sum_rh = 0.0;
                let mut sum_lh = 0.0;
                let mut min_bar_p = 1.0;
                let mut failed_bar = false;

                for k in 0..l_len {
                    if track_arp && arp_sigs_bar[s + k] != arp_sigs_bar[b_p2_start + k] {
                        failed_bar = true;
                        break;
                    }
                    if let Some(vel_thresh) = max_bar_vel_diff {
                        if bar_vel_pair_exceeds(
                            vel_feats_bar[s + k],
                            vel_feats_bar[b_p2_start + k],
                            vel_thresh,
                        ) {
                            failed_bar = true;
                            break;
                        }
                    }
                    let (po_f1, p_f1, rh_f1, lh_f1) = pair_metrics(s + k, b_p2_start + k);
                    if p_f1 < config.min_bar_pitch_f1_thresh {
                        failed_bar = true;
                        break;
                    }
                    if p_f1 < min_bar_p {
                        min_bar_p = p_f1;
                    }
                    sum_po += po_f1;
                    sum_p += p_f1;
                    sum_rh += rh_f1;
                    sum_lh += lh_f1;
                }
                if failed_bar {
                    continue;
                }

                let mean_po = sum_po * inv_l;
                let mean_p = sum_p * inv_l;
                let mean_rh = sum_rh * inv_l;
                let mean_lh = sum_lh * inv_l;

                if mean_po < config.pitch_onset_f1_thresh || mean_p < config.pitch_f1_thresh {
                    continue;
                }

                let rh_mean_n = (((pref_rh[b_p1_end] - pref_rh[s]) as f64) * inv_l)
                    .max(((pref_rh[b_p2_end] - pref_rh[b_p2_start]) as f64) * inv_l);
                let lh_mean_n = (((pref_lh[b_p1_end] - pref_lh[s]) as f64) * inv_l)
                    .max(((pref_lh[b_p2_end] - pref_lh[b_p2_start]) as f64) * inv_l);
                if rh_mean_n >= config.min_mean_notes_per_bar
                    && mean_rh < config.per_staff_f1_thresh
                {
                    continue;
                }
                if lh_mean_n >= config.min_mean_notes_per_bar
                    && mean_lh < config.per_staff_f1_thresh
                {
                    continue;
                }

                if v > 0 {
                    let (vpo_f1_0, vp_f1_0, _, _) = pair_metrics(b_p1_end, b_p2_end);
                    if vp_f1_0 >= config.volta_distinct_f1_max
                        || vpo_f1_0 >= config.volta_distinct_f1_max
                    {
                        continue;
                    }
                    let mut volta_p_sum = vp_f1_0;
                    for j in 1..v {
                        let (_, vp_f1, _, _) = pair_metrics(b_p1_end + j, b_p2_end + j);
                        volta_p_sum += vp_f1;
                    }
                    let volta_pitch_f1 = volta_p_sum / (v as f64);
                    if volta_pitch_f1 >= config.volta_distinct_f1_max {
                        continue;
                    }
                }

                let weight = (l_len as f64) * mean_p
                    - 0.15 * (v as f64)
                    + if (s - 1) % 4 == 0 { 0.02 } else { 0.0 };

                let s_i = s as i32;
                let p1_e_i = (b_p1_end - 1) as i32;
                let p2_s_i = b_p2_start as i32;
                let p2_e_i = (b_p2_end - 1) as i32;
                let v_i = v as i32;

                let sec = RepeatSection {
                    unfolded_pass1: (s_i, p1_e_i),
                    unfolded_pass2: (p2_s_i, p2_e_i),
                    volta1_unfolded: if v > 0 {
                        Some((p1_e_i + 1, p1_e_i + v_i))
                    } else {
                        None
                    },
                    volta2_unfolded: if v > 0 {
                        Some((p2_e_i + 1, p2_e_i + v_i))
                    } else {
                        None
                    },
                    kept_pass: 1,
                    times: 2,
                    similarity: RepeatSimilarity {
                        pitch_onset_f1: mean_po,
                        pitch_f1: mean_p,
                        rh_f1: mean_rh,
                        lh_f1: mean_lh,
                        min_bar_f1: min_bar_p,
                    },
                };

                cands_by_end.entry(span_end).or_default().push(Candidate {
                    start: s,
                    length: l_len,
                    volta_bars: v,
                    weight,
                    section: sec,
                });
            }
        }
    }

    if cands_by_end.is_empty() {
        return build_repeat_map_payload(&[], first_m, last_m, &starts_sec, &ends_sec);
    }

    // Stage 3: Exact 1D weighted interval scheduling DP
    let mut dp = vec![0.0_f64; num_bars + 2];
    let mut choice: Vec<Option<Candidate>> = vec![None; num_bars + 2];

    for e in 2..=(num_bars + 1) {
        let mut best_w = dp[e - 1];
        let mut best_c: Option<Candidate> = None;
        if let Some(cands) = cands_by_end.get(&e) {
            for cand in cands {
                let cand_w = dp[cand.start] + cand.weight;
                if cand_w > best_w + 1e-12 {
                    best_w = cand_w;
                    best_c = Some(cand.clone());
                } else if (cand_w - best_w).abs() <= 1e-12 {
                    if let Some(ref prev_best) = best_c {
                        if cand_tie_cmp(cand, prev_best) == std::cmp::Ordering::Greater {
                            best_w = cand_w;
                            best_c = Some(cand.clone());
                        }
                    }
                }
            }
        }
        dp[e] = best_w;
        choice[e] = best_c;
    }

    let mut selected: Vec<RepeatSection> = Vec::new();
    let mut cur = num_bars + 1;
    while cur > 1 {
        if let Some(c) = choice[cur].take() {
            cur = c.start;
            selected.push(c.section);
        } else {
            cur -= 1;
        }
    }
    selected.reverse();

    build_repeat_map_payload(&selected, first_m, last_m, &starts_sec, &ends_sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_qn(
        id: &str,
        pitch: i32,
        on_q: f64,
        dur_q: f64,
        velocity: i32,
        measure: i32,
        staff: i32,
    ) -> QuantizedNote {
        QuantizedNote {
            note_id: id.to_string(),
            pitch,
            onset_sec: on_q * 0.5,
            offset_sec: (on_q + dur_q) * 0.5,
            velocity,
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
            under_pedal: false,
        }
    }

    fn mk_layout_and_bars(
        num_bars: usize,
        has_pickup: bool,
        tempo_fn: impl Fn(i32) -> f64,
    ) -> (MeasureLayout, Vec<RepeatBarInput>) {
        let first_m = if has_pickup { 0 } else { 1 };
        let last_m = num_bars as i32;
        let ts = TimeSignature {
            numerator: 4,
            denominator: 4,
        };
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut beat_divs = Vec::new();
        let mut bars = Vec::new();
        let mut cur_div = 0;
        if has_pickup {
            starts.push(0);
            ends.push(24);
            beat_divs.push(24);
            bars.push(RepeatBarInput {
                measure: 0,
                start_sec: 0.0,
                end_sec: 0.5,
                time_sig: ts,
                nominal_time_sig: ts,
                qpb: 1.0,
                key_fifths: 0,
                key_mode: "major".to_string(),
                tempo_bpm: tempo_fn(0),
                beat_unit: None,
                dotted: None,
                sound_tempo: None,
            });
            cur_div = 24;
        }
        let mut cur_sec = if has_pickup { 0.5 } else { 0.0 };
        for m in 1..=last_m {
            starts.push(cur_div);
            cur_div += 96;
            ends.push(cur_div);
            beat_divs.push(24);
            let bpm = tempo_fn(m);
            let bar_sec = 4.0 * (60.0 / bpm);
            bars.push(RepeatBarInput {
                measure: m,
                start_sec: cur_sec,
                end_sec: cur_sec + bar_sec,
                time_sig: ts,
                nominal_time_sig: ts,
                qpb: 1.0,
                key_fifths: 0,
                key_mode: "major".to_string(),
                tempo_bpm: bpm,
                beat_unit: None,
                dotted: None,
                sound_tempo: None,
            });
            cur_sec += bar_sec;
        }
        let layout = MeasureLayout::new(first_m, last_m, cur_div, starts, ends, beat_divs).unwrap();
        (layout, bars)
    }

    fn motif_notes(start_bar: i32, q_off: f64, vel_rh: i32, vel_lh: i32) -> Vec<QuantizedNote> {
        let rh_mel = [
            [72, 74, 76, 79],
            [77, 76, 74, 72],
            [74, 76, 77, 81],
            [79, 77, 76, 74],
        ];
        let lh_bas = [
            [48, 55, 52, 55],
            [53, 57, 55, 57],
            [50, 57, 53, 57],
            [43, 50, 47, 50],
        ];
        let mut out = Vec::new();
        for b in 0..4 {
            let m = start_bar + (b as i32);
            let bq = q_off + (b as f64) * 4.0;
            for k in 0..4 {
                out.push(mk_qn(
                    &format!("r_{m}_{k}"),
                    rh_mel[b][k],
                    bq + (k as f64),
                    1.0,
                    vel_rh,
                    m,
                    1,
                ));
                out.push(mk_qn(
                    &format!("l_{m}_{k}"),
                    lh_bas[b][k],
                    bq + (k as f64),
                    1.0,
                    vel_lh,
                    m,
                    2,
                ));
            }
        }
        out
    }

    #[test]
    fn plain_repeat_with_pickup_and_velocity_contrast_gate() {
        let (layout, bars) = mk_layout_and_bars(8, true, |_| 120.0);
        let mut notes = vec![mk_qn("pu", 67, 0.0, 1.0, 80, 0, 1)];
        notes.extend(motif_notes(1, 1.0, 75, 70));
        notes.extend(motif_notes(5, 17.0, 75, 70));

        let payload = detect_repeat_sections(
            &notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(payload.folded);
        assert_eq!(payload.repeats.len(), 1);
        assert_eq!(payload.repeats[0].unfolded_pass1, [1, 4]);
        assert_eq!(payload.repeats[0].unfolded_pass2, [5, 8]);
        assert_eq!(payload.repeats[0].visual_body, [1, 4]);
        assert_eq!(payload.unfolded_to_visual.get("0"), Some(&0));
        assert_eq!(payload.unfolded_to_visual.get("5"), Some(&1));
        assert_eq!(payload.playthrough_timeline.len(), 3); // pickup [0,0], pass1, pass2

        // Strong velocity contrast (42 vs 99) rejects repeat when max_bar_vel_diff=28.0
        let mut loud_notes = vec![mk_qn("pu", 67, 0.0, 1.0, 80, 0, 1)];
        loud_notes.extend(motif_notes(1, 1.0, 42, 45));
        loud_notes.extend(motif_notes(5, 17.0, 99, 45));

        let rejected = detect_repeat_sections(
            &loud_notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(!rejected.folded);

        // Velocity-unaware repeat map flagged by repeat_map_violates_velocity_contrast
        let forced = detect_repeat_sections(
            &loud_notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            None,
        );
        assert!(forced.folded);
        let spans = vec![RepeatSpan {
            unfolded_pass1: (1, 4),
            unfolded_pass2: (5, 8),
        }];
        assert!(repeat_map_violates_velocity_contrast(
            &loud_notes,
            &layout,
            &spans,
            28.0
        ));
    }

    #[test]
    fn volta_1st_2nd_ending_and_arpeggio_direction_gate() {
        let (layout, bars) = mk_layout_and_bars(10, false, |_| 120.0);
        let mut notes = motif_notes(1, 0.0, 80, 76);
        // Bar 5: distinct volta 1
        for k in 0..4 {
            notes.push(mk_qn(
                &format!("v1r_{k}"),
                67 + (k as i32) * 3,
                16.0 + (k as f64),
                1.0,
                80,
                5,
                1,
            ));
            notes.push(mk_qn(
                &format!("v1l_{k}"),
                43,
                16.0 + (k as f64),
                1.0,
                76,
                5,
                2,
            ));
        }
        // Bars 6..9: pass 2
        notes.extend(motif_notes(6, 20.0, 80, 76));
        // Bar 10: distinct volta 2
        for k in 0..4 {
            notes.push(mk_qn(
                &format!("v2r_{k}"),
                84 - (k as i32) * 4,
                36.0 + (k as f64),
                1.0,
                80,
                10,
                1,
            ));
            notes.push(mk_qn(
                &format!("v2l_{k}"),
                36,
                36.0 + (k as f64),
                1.0,
                76,
                10,
                2,
            ));
        }

        let payload = detect_repeat_sections(
            &notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(payload.folded);
        assert_eq!(payload.repeats.len(), 1);
        assert_eq!(payload.repeats[0].unfolded_pass1, [1, 4]);
        assert_eq!(payload.repeats[0].volta1_unfolded, Some([5, 5]));
        assert_eq!(payload.repeats[0].unfolded_pass2, [6, 9]);
        assert_eq!(payload.repeats[0].volta2_unfolded, Some([10, 10]));
        assert_eq!(payload.repeats[0].visual_body, [1, 4]);
        assert_eq!(payload.repeats[0].visual_volta1, Some([5, 5]));
        assert_eq!(payload.repeats[0].visual_volta2, Some([6, 6]));

        // Arpeggio direction mismatch between pass 1 (Up) and pass 2 (Down) blocks folding
        let (layout8, bars8) = mk_layout_and_bars(8, false, |_| 120.0);
        let mut arp_notes = motif_notes(1, 0.0, 80, 76);
        let p1_len = arp_notes.len();
        arp_notes.extend(motif_notes(5, 16.0, 80, 76));
        let mut arp_map = HashMap::new();
        arp_map.insert(0usize, ArpeggiateDirection::Up);
        arp_map.insert(p1_len, ArpeggiateDirection::Down);
        let blocked = detect_repeat_sections(
            &arp_notes,
            &layout8,
            &bars8,
            &RepeatConfig::default(),
            Some(&arp_map),
            Some(28.0),
        );
        assert!(!blocked.folded);
    }

    #[test]
    fn tie_crossing_boundary_and_tempo_change_reject_repeats() {
        let (layout, bars) = mk_layout_and_bars(8, false, |_| 120.0);
        let mut notes = motif_notes(1, 0.0, 80, 76);
        // Last note of bar 4 crosses barline into bar 5
        if let Some(last) = notes.iter_mut().rfind(|n| n.measure == 4 && n.staff == 1) {
            last.duration_quarter = 2.0;
        }
        notes.extend(motif_notes(5, 16.0, 80, 76));

        let tied = detect_repeat_sections(
            &notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(!tied.folded);

        // Mid-piece tempo shift blocks folding
        let (layout_t, bars_t) = mk_layout_and_bars(8, false, |m| if m <= 4 { 120.0 } else { 84.0 });
        let mut clean_notes = motif_notes(1, 0.0, 80, 76);
        clean_notes.extend(motif_notes(5, 16.0, 80, 76));
        let tempo_chg = detect_repeat_sections(
            &clean_notes,
            &layout_t,
            &bars_t,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(!tempo_chg.folded);
    }

    #[test]
    fn exact_density_threshold_49_bars_uses_division_not_reciprocal() {
        let (layout, bars) = mk_layout_and_bars(98, false, |_| 120.0);
        let mut notes = Vec::new();
        for pass in 0..2 {
            for k in 1..=49 {
                let m = pass * 49 + k;
                let bq = ((m - 1) as f64) * 4.0;
                let p1 = 60 + ((k - 1) % 7) * 2;
                let p2 = 40 + ((k - 1) / 7) * 2;
                notes.push(mk_qn(&format!("r_{m}"), p1, bq, 2.0, 80, m, 1));
                notes.push(mk_qn(&format!("l_{m}"), p2, bq + 2.0, 2.0, 76, m, 2));
            }
        }
        let payload = detect_repeat_sections(
            &notes,
            &layout,
            &bars,
            &RepeatConfig::default(),
            None,
            Some(28.0),
        );
        assert!(payload.folded);
        assert_eq!(payload.repeats.len(), 1);
        assert_eq!(payload.repeats[0].unfolded_pass1, [1, 49]);
        assert_eq!(payload.repeats[0].unfolded_pass2, [50, 98]);
    }

    #[test]
    fn clef_lock_signatures_block_repeats_whose_passes_differ() {
        let (layout, bars) = mk_layout_and_bars(8, true, |_| 120.0);
        let mut notes = vec![mk_qn("pu", 67, 0.0, 1.0, 80, 0, 1)];
        notes.extend(motif_notes(1, 1.0, 75, 70));
        notes.extend(motif_notes(5, 17.0, 75, 70));
        let detect = |sigs: Option<&ClefLockSigs>| {
            detect_repeat_sections_with_clef_locks(
                &notes,
                &layout,
                &bars,
                &RepeatConfig::default(),
                None,
                Some(28.0),
                sigs,
            )
        };
        assert!(detect(None).folded);
        // no locks at all, or an all-unlocked map: unchanged
        assert!(detect(Some(&ClefLockSigs::new())).folded);
        // second pass locked on staff 2 only: passes differ
        let second_only: ClefLockSigs = (5..=8).map(|m| (m, [0, 1])).collect();
        assert!(!detect(Some(&second_only)).folded);
        // one bar of pass 1 locked: differs
        let one_bar: ClefLockSigs = [(2, [2, 0])].into_iter().collect();
        assert!(!detect(Some(&one_bar)).folded);
        // same lock on matching bars of both passes: still folds
        let matching: ClefLockSigs = (1..=8).map(|m| (m, [0, 1])).collect();
        assert!(detect(Some(&matching)).folded);
        // different clef on matching bars differs
        let mut mixed = matching.clone();
        mixed.insert(7, [0, 2]);
        assert!(!detect(Some(&mixed)).folded);
        // a cached folded map is rejected by the same rule
        let folded = detect(None);
        let sig_second = |m: i32| second_only.get(&m).copied().unwrap_or([0, 0]);
        let sig_match = |m: i32| matching.get(&m).copied().unwrap_or([0, 0]);
        assert!(repeat_map_violates_clef_locks(&folded, &sig_second));
        assert!(!repeat_map_violates_clef_locks(&folded, &sig_match));
        // endings are compared as well
        let volta_sig = |m: i32| if m == 9 { [1, 0] } else { [0, 0] };
        assert!(repeat_violates_clef_locks(&volta_sig, (1, 4), (5, 8), Some((9, 9)), Some((10, 10))));
        assert!(!repeat_violates_clef_locks(&volta_sig, (1, 4), (5, 8), Some((10, 10)), Some((11, 11))));
    }
}

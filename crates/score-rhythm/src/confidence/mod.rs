use std::collections::{BTreeMap, BTreeSet};

use score_domain::grid::BeatGridV2;
use score_domain::numeric::{cmp_f64_numpy, round_ties_even};
use serde::{Deserialize, Serialize};

/// Optional exported measure span row (`{measure, start_beat, end_beat}`) for beat-level confidence aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeasureSpanRow {
    pub measure: i32,
    pub start_beat: f64,
    pub end_beat: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceConfidence {
    pub p_half: f64,
    pub p_1x: f64,
    pub p_double: f64,
    pub predicted_class: String,
    pub suggested_beat_scale: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarConfidence {
    pub measure: i32,
    pub summary: SliceConfidence,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionConfidence {
    pub start_measure: i32,
    pub end_measure: i32,
    pub start_bar_0based: i32,
    pub end_bar_0based: i32,
    pub time_signature: String,
    pub ambiguous: bool,
    pub summary: SliceConfidence,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatLevelConfidence {
    pub overall: SliceConfidence,
    pub sections: Vec<SectionConfidence>,
    pub bars: Vec<BarConfidence>,
}

#[inline]
fn round4(v: f64) -> f64 {
    let out = round_ties_even(v * 10_000.0) / 10_000.0;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

fn summarize_indices(probs: &[f64], stride: usize, indices: &[usize]) -> SliceConfidence {
    let mut sum = [0.0_f64; 3];
    if !indices.is_empty() {
        let inv = 1.0 / (indices.len() as f64);
        for &bi in indices {
            let base = bi * stride;
            sum[0] += probs[base] * inv;
            sum[1] += probs[base + 1] * inv;
            sum[2] += probs[base + 2] * inv;
        }
    }
    let tot = sum[0] + sum[1] + sum[2];
    if tot > 0.0 && tot.is_finite() {
        sum[0] /= tot;
        sum[1] /= tot;
        sum[2] /= tot;
    } else {
        sum = [0.0, 1.0, 0.0];
    }

    let (p_h, p_1, p_d) = (sum[0], sum[1], sum[2]);
    let (cls_name, scale) = if p_1 >= p_h && p_1 >= p_d {
        ("1x", 1.0)
    } else if p_h >= p_d {
        ("0.5x", 2.0)
    } else {
        ("2x", 0.5)
    };
    SliceConfidence {
        p_half: round4(p_h),
        p_1x: round4(p_1),
        p_double: round4(p_d),
        predicted_class: cls_name.to_string(),
        suggested_beat_scale: scale,
    }
}

/// Summarize `[N_beats, >=3]` BeatMetre `[p_half, p_1x, p_double]` probabilities overall, per section, and per bar.
pub fn build_beat_level_confidence(
    grid: &BeatGridV2,
    octave_probs: &[f64],
    n_prob_rows: usize,
    n_prob_cols: usize,
    measure_map: Option<&[MeasureSpanRow]>,
) -> BeatLevelConfidence {
    let n_b = grid.beats_sec.len();
    if n_prob_cols < 3
        || n_prob_rows == 0
        || n_b == 0
        || octave_probs.len() < n_prob_rows * n_prob_cols
    {
        return BeatLevelConfidence {
            overall: SliceConfidence {
                p_half: 0.0,
                p_1x: 1.0,
                p_double: 0.0,
                predicted_class: "1x".to_string(),
                suggested_beat_scale: 1.0,
            },
            sections: Vec::new(),
            bars: Vec::new(),
        };
    }

    let n_use = n_b.min(n_prob_rows);
    let mut by_measure: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    let mut by_seg: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut seg_measures: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
    let mut used_beats: Vec<usize> = Vec::new();
    let beat_seg = grid.beat_seg();
    let beat_bar = grid.beat_bar();

    if let Some(rows) = measure_map.filter(|r| !r.is_empty()) {
        let mut m_rows = rows.to_vec();
        m_rows.sort_by(|a, b| {
            cmp_f64_numpy(a.start_beat, b.start_beat).then_with(|| a.measure.cmp(&b.measure))
        });
        let mut m_ptr = 0usize;
        for bi in 0..n_use {
            let bf = bi as f64;
            while m_ptr < m_rows.len() && bf >= m_rows[m_ptr].end_beat - 1e-6 {
                m_ptr += 1;
            }
            if m_ptr >= m_rows.len() {
                continue;
            }
            let row_m = m_rows[m_ptr];
            if bf < row_m.start_beat - 1e-6 {
                continue;
            }
            let si = beat_seg.get(bi).copied().unwrap_or(0);
            by_measure.entry(row_m.measure).or_default().push(bi);
            by_seg.entry(si).or_default().push(bi);
            seg_measures.entry(si).or_default().push(row_m.measure);
            used_beats.push(bi);
        }
    } else {
        let db_set: BTreeSet<usize> = grid
            .downbeat_indices
            .iter()
            .copied()
            .filter(|&i| i < n_b)
            .collect();
        for bi in 0..n_use {
            if n_b >= 2 && bi == n_b - 1 && db_set.contains(&bi) {
                continue;
            }
            let meas = beat_bar.get(bi).copied().unwrap_or(1);
            let si = beat_seg.get(bi).copied().unwrap_or(0);
            by_measure.entry(meas).or_default().push(bi);
            by_seg.entry(si).or_default().push(bi);
            seg_measures.entry(si).or_default().push(meas);
            used_beats.push(bi);
        }
    }

    let all_idx: Vec<usize> = (0..n_use).collect();
    let overall_indices = if used_beats.is_empty() {
        &all_idx[..]
    } else {
        &used_beats[..]
    };
    let overall = summarize_indices(octave_probs, n_prob_cols, overall_indices);

    let bars: Vec<BarConfidence> = by_measure
        .iter()
        .map(|(&meas, idxs)| BarConfidence {
            measure: meas,
            summary: summarize_indices(octave_probs, n_prob_cols, idxs),
        })
        .collect();

    let n_segs = grid.metre_segments.len();
    let mut sections = Vec::with_capacity(by_seg.len());
    for (&si, idxs) in &by_seg {
        let seg = if si < n_segs {
            grid.metre_segments[si]
        } else {
            grid.segment_at_beat(idxs[0] as isize)
        };
        let s_info = summarize_indices(octave_probs, n_prob_cols, idxs);
        let ms_list = &seg_measures[&si];
        let start_m = ms_list.iter().copied().min().unwrap_or(1);
        let end_m = ms_list.iter().copied().max().unwrap_or(start_m);
        let ambiguous = s_info.p_1x < 0.65 || s_info.p_half.max(s_info.p_double) > 0.30;
        sections.push(SectionConfidence {
            start_measure: start_m,
            end_measure: end_m,
            start_bar_0based: seg.start_bar,
            end_bar_0based: seg.end_bar,
            time_signature: seg.time_signature().label(),
            ambiguous,
            summary: s_info,
        });
    }

    BeatLevelConfidence {
        overall,
        sections,
        bars,
    }
}

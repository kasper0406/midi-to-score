//! Contiguous per-measure unfolded layout builder matching MusicXML 3.1 bar boundaries.

use std::collections::{BTreeMap, BTreeSet};

use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};
use score_domain::numeric::round_ties_even;

use crate::interpretation::tempo::lookup_bar_qpb;
use crate::interpretation::{MeasureLayout, DIVISIONS_PER_QUARTER};

use super::bar_positions::GridInput;
use super::metre::{sync_time_sig_for_measure_length, time_sig_for_bar};
use super::pickup::resolve_pickup_bounds;

/// Full per-measure engraving layout including time signatures, beat divs, and display/grid QPBs.
#[derive(Debug, Clone, PartialEq)]
pub struct UnfoldedLayout {
    pub first_measure: i32,
    pub last_measure: i32,
    pub starts: BTreeMap<i32, i32>,
    pub ends: BTreeMap<i32, i32>,
    pub time_sigs: BTreeMap<i32, TimeSignature>,
    pub total_divs: i32,
    pub beat_divs: BTreeMap<i32, i32>,
    pub tempo_qpb: BTreeMap<i32, f64>,
    pub grid_qpb: BTreeMap<i32, f64>,
    pub pickup_phase_div: i32,
}

impl UnfoldedLayout {
    #[inline]
    pub fn bounds(&self, m: i32) -> (i32, i32) {
        (
            self.starts.get(&m).copied().unwrap_or(0),
            self.ends.get(&m).copied().unwrap_or(0),
        )
    }

    #[inline]
    pub fn length(&self, m: i32) -> i32 {
        self.ends.get(&m).copied().unwrap_or(0) - self.starts.get(&m).copied().unwrap_or(0)
    }

    #[inline]
    pub fn beat_divs_for(&self, m: i32) -> i32 {
        if let Some(&bd) = self.beat_divs.get(&m) {
            return bd.max(1);
        }
        if let Some(ts) = self.time_sigs.get(&m) {
            return (round_ties_even(ts.quarters_per_beat() * (DIVISIONS_PER_QUARTER as f64)) as i32)
                .max(1);
        }
        DIVISIONS_PER_QUARTER
    }

    #[inline]
    pub fn tempo_qpb_for(&self, m: i32) -> f64 {
        if let Some(&q) = self.tempo_qpb.get(&m) {
            return q.max(0.0625);
        }
        if let Some(ts) = self.time_sigs.get(&m) {
            return ts.quarters_per_beat().max(0.0625);
        }
        1.0
    }

    #[inline]
    pub fn grid_qpb_for(&self, m: i32) -> f64 {
        if let Some(&q) = self.grid_qpb.get(&m) {
            return q.max(0.0625);
        }
        self.tempo_qpb_for(m)
    }

    #[inline]
    pub fn phase_offset_for(&self, m: i32) -> i32 {
        if m == 0 {
            self.pickup_phase_div
        } else {
            0
        }
    }

    /// Map global division `d` into `(measure, rel_div)` clamped to `[first_start, total_divs]`.
    pub fn div_to_measure_rel(&self, d: i32) -> (i32, i32) {
        let first_start = self.starts.get(&self.first_measure).copied().unwrap_or(0);
        let d_clamped = d.clamp(first_start, self.total_divs);
        if d_clamped == self.total_divs {
            return (self.last_measure, self.length(self.last_measure));
        }
        let mut lo = self.first_measure;
        let mut hi = self.last_measure;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_end = self.ends.get(&mid).copied().unwrap_or(0);
            if d_clamped < mid_end {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let m_len = self.length(lo);
        let lo_start = self.starts.get(&lo).copied().unwrap_or(0);
        (lo, (d_clamped - lo_start).clamp(0, m_len))
    }

    /// Map an exclusive global end division `[start, g_end)` into `(end_measure, end_div in 1..=m_len)`.
    pub fn end_div_to_measure_rel(&self, g_end: i32) -> (i32, i32) {
        if self.last_measure < self.first_measure {
            return (self.first_measure, 0);
        }
        let first_start = self.starts.get(&self.first_measure).copied().unwrap_or(0);
        let clamped = g_end.min(self.total_divs).max(first_start + 1);
        let (m_end, rel_m1) = self.div_to_measure_rel(clamped - 1);
        (m_end, rel_m1 + 1)
    }

    /// Convert to Wave 2A [`MeasureLayout`] for `dynamics` and `ottava` interpretation passes.
    pub fn to_measure_layout(&self) -> MeasureLayout {
        if self.last_measure < self.first_measure {
            return MeasureLayout::new(
                self.first_measure,
                self.last_measure,
                self.total_divs,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .expect("empty measure layout");
        }
        let n = (self.last_measure - self.first_measure + 1) as usize;
        let mut starts = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        let mut beat_divs = Vec::with_capacity(n);
        for m in self.first_measure..=self.last_measure {
            starts.push(self.starts.get(&m).copied().unwrap_or(0));
            ends.push(self.ends.get(&m).copied().unwrap_or(0));
            beat_divs.push(self.beat_divs_for(m));
        }
        MeasureLayout::new(
            self.first_measure,
            self.last_measure,
            self.total_divs,
            starts,
            ends,
            beat_divs,
        )
        .expect("contiguous measure layout")
    }
}

/// Optional layout metadata inputs extracted from `ScoreResult.metadata`.
#[derive(Debug, Clone, Default)]
pub struct LayoutMetadata<'a> {
    pub metre_segments: Option<&'a [(i32, i32, TimeSignature)]>,
    pub metre_qpb_segments: Option<&'a [(i32, i32, f64)]>,
    pub pickup_quarters: Option<f64>,
    pub bar_start_quarters: Option<&'a [f64]>,
}

type RegimeKey = (i32, i32, i64);
type SigBarKey = (i32, i32, i64, usize);

#[inline]
fn round_4(x: f64) -> i64 {
    round_ties_even(x * 10_000.0) as i64
}

/// Build exact contiguous per-measure `[start_div, end_div)` boundaries and per-measure time signatures.
pub fn build_measure_layout(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    grid: &GridInput<'_>,
    meta: &LayoutMetadata<'_>,
) -> UnfoldedLayout {
    let div_q = DIVISIONS_PER_QUARTER as f64;
    let grid_v2 = grid.grid_v2;

    let v2_metre_segs: Vec<(i32, i32, TimeSignature)> = if meta.metre_segments.is_none() {
        grid_v2
            .map(|gv2| gv2.measure_time_signatures())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let metre_segments: Option<&[(i32, i32, TimeSignature)]> =
        if let Some(ms) = meta.metre_segments.filter(|s| !s.is_empty()) {
            Some(ms)
        } else if !v2_metre_segs.is_empty() {
            Some(&v2_metre_segs)
        } else {
            None
        };

    let v2_qpb_segs: Vec<(i32, i32, f64)> = grid_v2
        .map(|gv2| {
            gv2.metre_segments
                .iter()
                .map(|seg| (seg.start_bar, seg.end_bar, seg.quarters_per_beat.max(0.0625)))
                .collect()
        })
        .unwrap_or_default();

    let owned_qpb_segs: Vec<(i32, i32, f64)>;
    let qpb_segments: Option<&[(i32, i32, f64)]> =
        if let Some(qs) = meta.metre_qpb_segments.filter(|s| !s.is_empty()) {
            owned_qpb_segs = qs
                .iter()
                .map(|&(s, e, q)| (s, e, q.max(0.0625)))
                .collect();
            Some(&owned_qpb_segs)
        } else if !v2_qpb_segs.is_empty() {
            Some(&v2_qpb_segs)
        } else {
            None
        };
    let v2_qpb_ref: Option<&[(i32, i32, f64)]> = if v2_qpb_segs.is_empty() {
        None
    } else {
        Some(&v2_qpb_segs)
    };

    let ts0 = time_sig_for_bar(0, grid.time_signature, metre_segments);
    let qpb0 = lookup_bar_qpb(0, ts0.quarters_per_beat(), qpb_segments);
    let pickup_beats = grid.pickup_beats;

    let explicit_bar_lens: Option<BTreeMap<i32, i32>> =
        meta.bar_start_quarters.and_then(|raw_bs| {
            if raw_bs.len() < 2 {
                return None;
            }
            let start_divs: Vec<i32> = raw_bs
                .iter()
                .map(|&q| (round_ties_even(q * div_q) as i32).max(0))
                .collect();
            let mut parsed = BTreeMap::new();
            for m_idx in 1..start_divs.len() {
                let diff = start_divs[m_idx] - start_divs[m_idx - 1];
                if diff > 0 {
                    parsed.insert(m_idx as i32, diff);
                }
            }
            if parsed.is_empty() {
                None
            } else {
                Some(parsed)
            }
        });

    let mut max_end_div = 0i32;
    for nt in notes {
        let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
        if nt.is_grace {
            max_end_div = max_end_div.max(on_d + 1);
        } else {
            let dur_d = (round_ties_even(nt.duration_quarter * div_q) as i32).max(1);
            max_end_div = max_end_div.max(on_d + dur_d);
        }
    }

    let n_b_leg = grid.beats_sec.len();
    let valid_dbs_leg: Vec<usize> = {
        let mut set = BTreeSet::new();
        for &idx in grid.downbeat_indices {
            if idx < n_b_leg {
                set.insert(idx);
            }
        }
        set.into_iter().collect()
    };

    let build_with_lens = |explicit_lens: Option<&BTreeMap<i32, i32>>,
                           grid_nom_by_bar: Option<&BTreeMap<i32, bool>>,
                           grid_nom_by_regime: Option<&BTreeMap<RegimeKey, bool>>|
     -> UnfoldedLayout {
        let bar_uses_nom = |bar_1idx: i32, ts_b: TimeSignature, qpb_b: f64| -> bool {
            if let Some(m_map) = grid_nom_by_bar {
                if let Some(&flag) = m_map.get(&bar_1idx) {
                    return flag;
                }
            }
            if let Some(r_map) = grid_nom_by_regime {
                let rk = (ts_b.numerator, ts_b.denominator, round_4(qpb_b));
                if let Some(&flag) = r_map.get(&rk) {
                    return flag;
                }
            }
            false
        };

        let bar1_nom = bar_uses_nom(1, ts0, qpb0);
        let pu_q = if bar1_nom {
            ts0.quarters_per_beat()
        } else {
            qpb0
        };
        let pu_bounds = resolve_pickup_bounds(
            notes,
            pedal_lines,
            meta.pickup_quarters,
            meta.bar_start_quarters,
            grid_v2,
            pickup_beats,
            pu_q,
        );
        let eff_pickup_divs = pu_bounds.eff_pickup_divs;
        let silent_pickup_skip_divs = pu_bounds.silent_pickup_skip_divs;
        let pu_trim_start = pu_bounds.pu_trim_start;

        let mut starts = BTreeMap::new();
        let mut ends = BTreeMap::new();
        let mut time_sigs = BTreeMap::new();
        let mut beat_divs_map = BTreeMap::new();
        let mut tempo_qpb_map = BTreeMap::new();
        let mut grid_qpb_map = BTreeMap::new();

        let raw_pu_divs = if eff_pickup_divs > 0 {
            eff_pickup_divs
        } else {
            silent_pickup_skip_divs
        };
        let mut pu_uses_nom_override: Option<bool> = None;
        let mut pu_grid_q = if grid_v2.is_some() {
            lookup_bar_qpb(0, ts0.quarters_per_beat(), v2_qpb_ref)
        } else if bar1_nom {
            ts0.quarters_per_beat()
        } else {
            qpb0
        };
        if grid_v2.is_none()
            && pickup_beats > 0
            && raw_pu_divs > 0
            && (qpb0 - ts0.quarters_per_beat()).abs() > 1e-4
        {
            let err_pu_nom = (raw_pu_divs
                - round_ties_even((pickup_beats as f64) * ts0.quarters_per_beat() * div_q) as i32)
                .abs();
            let err_pu_qpb = (raw_pu_divs
                - round_ties_even((pickup_beats as f64) * qpb0 * div_q) as i32)
                .abs();
            if err_pu_nom < err_pu_qpb {
                pu_grid_q = ts0.quarters_per_beat();
                pu_uses_nom_override = Some(true);
            } else if err_pu_qpb < err_pu_nom {
                pu_grid_q = qpb0;
                pu_uses_nom_override = Some(false);
            }
        }
        grid_qpb_map.insert(0, pu_grid_q);

        let mut cur = silent_pickup_skip_divs;
        let first_m: i32;
        if eff_pickup_divs > 0 {
            starts.insert(0, pu_trim_start);
            ends.insert(0, eff_pickup_divs);
            time_sigs.insert(0, ts0);
            beat_divs_map.insert(0, (round_ties_even(qpb0 * div_q) as i32).max(1));
            tempo_qpb_map.insert(0, qpb0);
            cur = eff_pickup_divs;
            first_m = 0;
        } else {
            first_m = 1;
        }

        let mut m = 1i32;
        loop {
            let nom_ts = time_sig_for_bar(m - 1, grid.time_signature, metre_segments);
            let nom_len = (round_ties_even(nom_ts.quarters_per_bar() * div_q) as i32).max(1);
            let m_len = explicit_lens
                .and_then(|map| map.get(&m).copied())
                .unwrap_or(nom_len);
            let eff_ts = sync_time_sig_for_measure_length(m_len, nom_ts);
            starts.insert(m, cur);
            ends.insert(m, cur + m_len);
            time_sigs.insert(m, eff_ts);

            let nom_qpb = lookup_bar_qpb(m - 1, nom_ts.quarters_per_beat(), qpb_segments);
            tempo_qpb_map.insert(m, nom_qpb);

            let mut m_grid_q = if grid_v2.is_some() {
                lookup_bar_qpb(m - 1, nom_ts.quarters_per_beat(), v2_qpb_ref)
            } else if bar_uses_nom(m, nom_ts, nom_qpb) {
                nom_ts.quarters_per_beat()
            } else {
                nom_qpb
            };

            if valid_dbs_leg.len() < 2 {
                if let Some(pu_nom) = pu_uses_nom_override {
                    if (nom_ts.numerator, nom_ts.denominator) == (ts0.numerator, ts0.denominator) {
                        m_grid_q = if pu_nom {
                            nom_ts.quarters_per_beat()
                        } else {
                            nom_qpb
                        };
                    }
                }
            }
            if grid_v2.is_none()
                && explicit_lens.is_some_and(|el| el.contains_key(&m))
                && (m as usize) < valid_dbs_leg.len()
                && (nom_qpb - nom_ts.quarters_per_beat()).abs() > 1e-4
                && (round_ties_even(nom_ts.quarters_per_bar() / nom_qpb.max(0.0625)) as i32)
                    != nom_ts.beats_per_bar()
            {
                let db_beats_m = valid_dbs_leg[m as usize] as i32 - valid_dbs_leg[(m - 1) as usize] as i32;
                if db_beats_m > 0 {
                    let err_m_nom = (m_len
                        - round_ties_even((db_beats_m as f64) * nom_ts.quarters_per_beat() * div_q)
                            as i32)
                        .abs();
                    let err_m_qpb = (m_len
                        - round_ties_even((db_beats_m as f64) * nom_qpb * div_q) as i32)
                        .abs();
                    if err_m_nom < err_m_qpb {
                        m_grid_q = nom_ts.quarters_per_beat();
                    } else if err_m_qpb < err_m_nom {
                        m_grid_q = nom_qpb;
                    }
                }
            }
            grid_qpb_map.insert(m, m_grid_q);

            let qpb_m = if (eff_ts.numerator, eff_ts.denominator)
                != (nom_ts.numerator, nom_ts.denominator)
            {
                if (nom_ts.is_compound() || matches!(nom_ts.denominator, 8 | 16))
                    && eff_ts.denominator == 8
                    && (m_len % 36) == 0
                {
                    1.5
                } else if (nom_ts.is_compound() || matches!(nom_ts.denominator, 8 | 16))
                    && eff_ts.denominator == 16
                    && (m_len % 18) == 0
                {
                    0.75
                } else {
                    eff_ts.quarters_per_beat()
                }
            } else {
                nom_qpb
            };
            beat_divs_map.insert(m, (round_ties_even(qpb_m * div_q) as i32).max(1));

            cur += m_len;
            if cur >= max_end_div {
                break;
            }
            m += 1;
        }

        if first_m == 0 && time_sigs.contains_key(&1) {
            let ts_0 = time_sigs[&0];
            let ts_1 = time_sigs[&1];
            if (ts_1.numerator, ts_1.denominator) != (ts_0.numerator, ts_0.denominator) {
                let t2_sig = time_sigs
                    .get(&2)
                    .map_or((ts_0.numerator, ts_0.denominator), |t2| {
                        (t2.numerator, t2.denominator)
                    });
                let ts0_nom_len =
                    (round_ties_even(ts_0.quarters_per_bar() * div_q) as i32).max(1);
                let len1 = ends[&1] - starts[&1];
                if t2_sig == (ts_0.numerator, ts_0.denominator) && len1 < ts0_nom_len {
                    time_sigs.insert(1, ts_0);
                    beat_divs_map.insert(
                        1,
                        (round_ties_even(tempo_qpb_map[&1] * div_q) as i32).max(1),
                    );
                } else {
                    time_sigs.insert(0, ts_1);
                }
            }
        }

        UnfoldedLayout {
            first_measure: first_m,
            last_measure: m,
            starts,
            ends,
            time_sigs,
            total_divs: cur,
            beat_divs: beat_divs_map,
            tempo_qpb: tempo_qpb_map,
            grid_qpb: grid_qpb_map,
            pickup_phase_div: pu_trim_start,
        }
    };

    // Pre-check per-(metre, display-pulse) regime for legacy BeatGrid
    let mut leg_cand_qpb: BTreeMap<i32, i32> = BTreeMap::new();
    let mut leg_cand_nom: BTreeMap<i32, i32> = BTreeMap::new();
    let mut leg_nom_by_bar: BTreeMap<i32, bool> = BTreeMap::new();
    let mut leg_nom_by_regime: BTreeMap<RegimeKey, bool> = BTreeMap::new();

    if grid_v2.is_none() && valid_dbs_leg.len() >= 2 {
        let mut bar_sig_map: BTreeMap<i32, SigBarKey> = BTreeMap::new();
        let mut bar_nom_len_map: BTreeMap<i32, i32> = BTreeMap::new();
        let mut has_display_override_cand = false;

        for m_idx in 1..valid_dbs_leg.len() {
            let m_i32 = m_idx as i32;
            let bar_0 = m_i32 - 1;
            let db_beats = valid_dbs_leg[m_idx] as isize - valid_dbs_leg[m_idx - 1] as isize;
            if db_beats <= 0 {
                continue;
            }
            let db_beats_u = db_beats as usize;
            let ts_m = time_sig_for_bar(bar_0, grid.time_signature, metre_segments);
            let qpb_m = lookup_bar_qpb(bar_0, ts_m.quarters_per_beat(), qpb_segments);
            let sig_m: SigBarKey = (ts_m.numerator, ts_m.denominator, round_4(qpb_m), db_beats_u);
            bar_sig_map.insert(m_i32, sig_m);
            bar_nom_len_map.insert(
                m_i32,
                round_ties_even(ts_m.quarters_per_bar() * div_q) as i32,
            );
            let qpb_len = (round_ties_even((db_beats_u as f64) * qpb_m * div_q) as i32).max(1);
            leg_cand_qpb.insert(m_i32, qpb_len);

            if (qpb_m - ts_m.quarters_per_beat()).abs() > 1e-4
                && (round_ties_even(ts_m.quarters_per_bar() / qpb_m.max(0.0625)) as i32)
                    != ts_m.beats_per_bar()
            {
                let nom_len = (round_ties_even(
                    (db_beats_u as f64) * ts_m.quarters_per_beat() * div_q,
                ) as i32)
                    .max(1);
                leg_cand_nom.insert(m_i32, nom_len);
                has_display_override_cand = true;
            } else {
                leg_cand_nom.insert(m_i32, qpb_len);
            }
        }

        if !leg_cand_qpb.is_empty() && has_display_override_cand {
            let mut override_runs: Vec<(SigBarKey, Vec<i32>)> = Vec::new();
            let mut cur_sig: Option<SigBarKey> = None;
            let mut cur_bars: Vec<i32> = Vec::new();
            for &m_i in leg_cand_qpb.keys() {
                if leg_cand_nom[&m_i] == leg_cand_qpb[&m_i] {
                    if !cur_bars.is_empty() {
                        if let Some(cs) = cur_sig {
                            override_runs.push((cs, cur_bars));
                        }
                        cur_sig = None;
                        cur_bars = Vec::new();
                    }
                    continue;
                }
                let sig_m = bar_sig_map[&m_i];
                if cur_sig == Some(sig_m) {
                    cur_bars.push(m_i);
                } else {
                    if !cur_bars.is_empty() {
                        if let Some(cs) = cur_sig {
                            override_runs.push((cs, cur_bars));
                        }
                    }
                    cur_sig = Some(sig_m);
                    cur_bars = vec![m_i];
                }
            }
            if !cur_bars.is_empty() {
                if let Some(cs) = cur_sig {
                    override_runs.push((cs, cur_bars));
                }
            }

            let n_runs = override_runs.len();
            let mut locked_choices: BTreeMap<usize, bool> = BTreeMap::new();
            if let Some(ref exp_lens) = explicit_bar_lens {
                for (r_idx, (_sig_r, r_bars)) in override_runs.iter().enumerate() {
                    let common_r: Vec<i32> = r_bars
                        .iter()
                        .copied()
                        .filter(|m_i| exp_lens.contains_key(m_i))
                        .collect();
                    if !common_r.is_empty() {
                        let err_nom_r: i32 = common_r
                            .iter()
                            .map(|m_i| (exp_lens[m_i] - leg_cand_nom[m_i]).abs())
                            .sum();
                        let err_qpb_r: i32 = common_r
                            .iter()
                            .map(|m_i| (exp_lens[m_i] - leg_cand_qpb[m_i]).abs())
                            .sum();
                        if err_nom_r != err_qpb_r {
                            locked_choices.insert(r_idx, err_nom_r < err_qpb_r);
                        }
                    }
                }
            }

            let free_runs: Vec<usize> = (0..n_runs)
                .filter(|r_idx| !locked_choices.contains_key(r_idx))
                .collect();
            let mut best_choices: Vec<bool> = (0..n_runs)
                .map(|r_idx| locked_choices.get(&r_idx).copied().unwrap_or(false))
                .collect();

            if !free_runs.is_empty() {
                let note_spans: Vec<(i32, i32, i32)> = notes
                    .iter()
                    .filter(|nt| nt.measure >= 0)
                    .map(|nt| {
                        let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
                        let end_d =
                            on_d + (round_ties_even(nt.duration_quarter * div_q) as i32).max(1);
                        (on_d, end_d, nt.measure)
                    })
                    .collect();

                let has_open_final_bar =
                    valid_dbs_leg.len() >= 2 && *valid_dbs_leg.last().unwrap() < n_b_leg - 1;
                let max_decl_m =
                    *leg_cand_qpb.keys().max().unwrap_or(&0) + if has_open_final_bar { 1 } else { 0 };

                let score_run_choices = |choices_vec: &[bool]| -> (i32, i32, i32, i32) {
                    let mut bar_map = BTreeMap::new();
                    let mut reg_map = BTreeMap::new();
                    for (r_idx, (sig_r, r_bars)) in override_runs.iter().enumerate() {
                        let flag_r = choices_vec[r_idx];
                        reg_map.insert((sig_r.0, sig_r.1, sig_r.2), flag_r);
                        for &m_i in r_bars {
                            bar_map.insert(m_i, flag_r);
                        }
                    }
                    let mut cand_c = BTreeMap::new();
                    let mut cand_sum = 0i32;
                    let mut bar_hits_c = 0i32;
                    for (&m_i, &qpb_v) in &leg_cand_qpb {
                        let b_len = if bar_map.get(&m_i).copied().unwrap_or(false) {
                            leg_cand_nom[&m_i]
                        } else {
                            qpb_v
                        };
                        cand_c.insert(m_i, b_len);
                        cand_sum += b_len;
                        if (b_len - bar_nom_len_map[&m_i]).abs() <= 1 {
                            bar_hits_c += 1;
                        }
                    }
                    let lay_c = build_with_lens(Some(&cand_c), Some(&bar_map), Some(&reg_map));
                    let valid_cand_bounds =
                        bar_hits_c > 0 || (max_end_div > 0 && max_end_div == cand_sum);
                    let no_ovf_c = if lay_c.last_measure <= max_decl_m && valid_cand_bounds {
                        1
                    } else {
                        0
                    };
                    let mut full_hits_c = 0i32;
                    let mut note_hits_c = 0i32;
                    for &(on_d, end_d, n_m) in &note_spans {
                        let (cm, _) = lay_c.div_to_measure_rel(on_d);
                        if cm == n_m {
                            note_hits_c += 1;
                            if n_m >= 1 && end_d <= lay_c.ends.get(&n_m).copied().unwrap_or(0) {
                                full_hits_c += 1;
                            }
                        }
                    }
                    (note_hits_c, no_ovf_c, bar_hits_c, full_hits_c)
                };

                if free_runs.len() <= 6 {
                    let mut best_score: Option<(i32, i32, i32, i32)> = None;
                    for mask in 0..(1usize << free_runs.len()) {
                        let mut trial: Vec<bool> = (0..n_runs)
                            .map(|r_idx| locked_choices.get(&r_idx).copied().unwrap_or(false))
                            .collect();
                        for (bit, &r_idx) in free_runs.iter().enumerate() {
                            trial[r_idx] = ((mask >> bit) & 1) != 0;
                        }
                        let sc = score_run_choices(&trial);
                        if best_score.is_none_or(|bs| sc > bs) {
                            best_score = Some(sc);
                            best_choices = trial;
                        }
                    }
                } else {
                    for &r_idx in &free_runs {
                        let r_bars = &override_runs[r_idx].1;
                        let nom_h = r_bars
                            .iter()
                            .filter(|m_i| (leg_cand_nom[m_i] - bar_nom_len_map[m_i]).abs() <= 1)
                            .count();
                        let qpb_h = r_bars
                            .iter()
                            .filter(|m_i| (leg_cand_qpb[m_i] - bar_nom_len_map[m_i]).abs() <= 1)
                            .count();
                        best_choices[r_idx] = nom_h > qpb_h;
                    }
                    let mut best_score = score_run_choices(&best_choices);
                    for _ in 0..2 {
                        let mut improved = false;
                        for &r_idx in &free_runs {
                            let mut trial = best_choices.clone();
                            trial[r_idx] = !trial[r_idx];
                            let sc = score_run_choices(&trial);
                            if sc > best_score
                                || (sc == best_score && !trial[r_idx] && best_choices[r_idx])
                            {
                                best_score = sc;
                                best_choices = trial;
                                improved = true;
                            }
                        }
                        if !improved {
                            break;
                        }
                    }
                }
            }

            for (r_idx, (sig_r, r_bars)) in override_runs.iter().enumerate() {
                let flag_r = best_choices[r_idx];
                leg_nom_by_regime.insert((sig_r.0, sig_r.1, sig_r.2), flag_r);
                for &m_i in r_bars {
                    leg_nom_by_bar.insert(m_i, flag_r);
                }
            }
        }
    }

    // Priority 1: Explicit bar_start_quarters in metadata
    if let Some(ref exp_lens) = explicit_bar_lens {
        return build_with_lens(
            Some(exp_lens),
            Some(&leg_nom_by_bar),
            Some(&leg_nom_by_regime),
        );
    }

    // Priority 2: Authoritative BeatGridV2
    if let Some(gv2) = grid_v2 {
        let n_b = gv2.beats_sec.len();
        let valid_dbs: Vec<usize> = {
            let mut set = BTreeSet::new();
            for &idx in &gv2.downbeat_indices {
                if idx < n_b {
                    set.insert(idx);
                }
            }
            set.into_iter().collect()
        };
        if valid_dbs.len() >= 2 {
            let mut bar_lens = BTreeMap::new();
            for m_idx in 1..valid_dbs.len() {
                let q_s = gv2.beat_to_quarter(valid_dbs[m_idx - 1] as f64);
                let q_e = gv2.beat_to_quarter(valid_dbs[m_idx] as f64);
                let diff =
                    (round_ties_even(q_e * div_q) as i32) - (round_ties_even(q_s * div_q) as i32);
                if diff > 0 {
                    bar_lens.insert(m_idx as i32, diff);
                }
            }
            if !bar_lens.is_empty() {
                return build_with_lens(Some(&bar_lens), None, None);
            }
        }
    }

    // Priority 3: Explicit downbeat_indices on legacy BeatGrid
    if valid_dbs_leg.len() >= 2 {
        let cand_lens: BTreeMap<i32, i32> = if !leg_cand_qpb.is_empty() {
            leg_cand_qpb
                .iter()
                .map(|(&m_i, &qpb_v)| {
                    let v = if leg_nom_by_bar.get(&m_i).copied().unwrap_or(false) {
                        leg_cand_nom[&m_i]
                    } else {
                        qpb_v
                    };
                    (m_i, v)
                })
                .collect()
        } else {
            let mut m = BTreeMap::new();
            for m_idx in 1..valid_dbs_leg.len() {
                let bar_0 = (m_idx - 1) as i32;
                let db_beats =
                    valid_dbs_leg[m_idx] as isize - valid_dbs_leg[m_idx - 1] as isize;
                if db_beats <= 0 {
                    continue;
                }
                let ts_m = time_sig_for_bar(bar_0, grid.time_signature, metre_segments);
                let qpb_m = lookup_bar_qpb(bar_0, ts_m.quarters_per_beat(), qpb_segments);
                m.insert(
                    m_idx as i32,
                    (round_ties_even((db_beats as f64) * qpb_m * div_q) as i32).max(1),
                );
            }
            m
        };

        if !cand_lens.is_empty() {
            let explicit_layout = build_with_lens(
                Some(&cand_lens),
                Some(&leg_nom_by_bar),
                Some(&leg_nom_by_regime),
            );
            let nominal_layout =
                build_with_lens(None, Some(&leg_nom_by_bar), Some(&leg_nom_by_regime));
            if explicit_layout == nominal_layout {
                return explicit_layout;
            }

            let has_mixed_metre = metre_segments.is_some_and(|segs| {
                let mut distinct = BTreeSet::new();
                for &(_s, _e, ts) in segs {
                    distinct.insert((ts.numerator, ts.denominator));
                }
                distinct.len() > 1
            });
            if !has_mixed_metre {
                return explicit_layout;
            }

            let mut exp_matches = 0i32;
            let mut nom_matches = 0i32;
            for nt in notes {
                if nt.measure < 0 {
                    continue;
                }
                let on_d = (round_ties_even(nt.onset_quarter * div_q) as i32).max(0);
                if explicit_layout.div_to_measure_rel(on_d).0 == nt.measure {
                    exp_matches += 1;
                }
                if nominal_layout.div_to_measure_rel(on_d).0 == nt.measure {
                    nom_matches += 1;
                }
            }
            if nom_matches > exp_matches {
                return nominal_layout;
            }
            if exp_matches > nom_matches {
                return explicit_layout;
            }

            let db_steps: BTreeSet<isize> = (1..valid_dbs_leg.len())
                .map(|k| valid_dbs_leg[k] as isize - valid_dbs_leg[k - 1] as isize)
                .collect();
            let seg_bpbs: BTreeSet<i32> = metre_segments
                .map(|segs| segs.iter().map(|&(_s, _e, ts)| ts.beats_per_bar()).collect())
                .unwrap_or_default();
            if db_steps.len() == 1
                && db_steps.contains(&(grid.time_signature.beats_per_bar() as isize))
                && seg_bpbs.len() > 1
            {
                return nominal_layout;
            }
            return explicit_layout;
        }
    }

    build_with_lens(None, None, None)
}

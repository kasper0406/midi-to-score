//! Per-staff 3-lane beam search for voice assignment (`{1, 2, 3}`).

use std::collections::{BTreeMap, HashMap, HashSet};

use score_domain::error::{ScoreError, ScoreResult};
use score_domain::events::QuantizedNote;
use score_domain::numeric::{cmp_f64_numpy, round_ties_even};

use super::active_notes::{
    act_sig, idle_bkt, idle_info, prune_active_notes, update_active_multi, update_active_single,
    ActiveNote, SurvivalTable,
};
use super::partitions::{
    build_partition_meta, generate_dynamic_chord_partitions, get_cached_static_partition_meta,
};
use super::pointers::VoiceEdgeTables;

/// Explicit tie-breaking epsilon matching Python `_VOICE_TIE_EPS`.
pub const VOICE_TIE_EPS: f64 = 1e-12;

/// Minimal per-note fields consumed by `assign_voices_structured`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceNoteInput {
    pub pitch: i32,
    pub staff: i32,
    pub onset_quarter: f64,
    pub duration_quarter: f64,
    pub is_grace: bool,
}

impl From<&QuantizedNote> for VoiceNoteInput {
    fn from(qn: &QuantizedNote) -> Self {
        Self {
            pitch: qn.pitch,
            staff: qn.staff,
            onset_quarter: qn.onset_quarter,
            duration_quarter: qn.duration_quarter,
            is_grace: qn.is_grace,
        }
    }
}

/// Configuration for `assign_voices_structured`.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceAssignConfig {
    pub beam_width: usize,
    pub max_voices_per_staff: usize,
    pub open_voice3_penalty: f64,
    pub l3_idle_pen: f64,
    pub l3_homophony_pen: f64,
    pub active_staves: Vec<i32>,
}

impl Default for VoiceAssignConfig {
    fn default() -> Self {
        Self {
            beam_width: 8,
            max_voices_per_staff: 3,
            open_voice3_penalty: 1.35,
            l3_idle_pen: 0.25,
            l3_homophony_pen: 0.40,
            active_staves: vec![1, 2],
        }
    }
}

#[derive(Clone, Default)]
struct LaneState {
    opened: bool,
    lg: Vec<usize>,
    rec: Vec<usize>,
    act: Vec<ActiveNote>,
    end_q: f64,
    rel_q: f64,
    ema: f64,
}

#[derive(Clone)]
struct BeamState {
    score: f64,
    lanes: [LaneState; 3],
    head: Option<usize>,
}

#[derive(Clone)]
struct BackNode {
    prev: Option<usize>,
    g1: Vec<usize>,
    g2: Vec<usize>,
    g3: Vec<usize>,
}

#[derive(Hash, PartialEq, Eq)]
struct BeamSig {
    opened: [bool; 3],
    lg_s: [Vec<usize>; 3],
    act_s: [Vec<usize>; 3],
    idle: [u8; 3],
}

#[derive(Clone)]
struct SubsetData {
    r0: usize,
    mates: Vec<(usize, f64)>,
    unopen_terms: Vec<f64>,
    cm_contribs: Vec<f64>,
    pts: Vec<i32>,
    p_mean: f64,
    d_mean: f64,
    dur_intra_pen: f64,
    gx_gi: Vec<usize>,
    new_a: Vec<ActiveNote>,
    new_a_max_end: f64,
    unopen_open_terms: Vec<f64>,
    new_a_rel_end: f64,
}

struct ChordCandInfo {
    u1: usize,
    u2: usize,
    u3: usize,
    intra_bonus: f64,
    h2_s1: bool,
    h2_s2: bool,
    all3_durs: bool,
}

#[inline]
fn eval_lg_hit(
    gi: usize,
    lg: &[usize],
    tables: &VoiceEdgeTables,
    min_prob: f64,
) -> Option<(f64, f64)> {
    if lg.is_empty() {
        return None;
    }
    if lg.len() == 1 {
        let v = tables.edge_prob(gi, lg[0]);
        if v >= 0.0 {
            return Some((v, v.max(min_prob).ln()));
        }
        return None;
    }
    let mut s_p = 0.0_f64;
    let mut found = false;
    for &lj in lg {
        let v = tables.edge_prob(gi, lj);
        if v >= 0.0 {
            s_p += v;
            found = true;
        }
    }
    if found {
        Some((s_p, s_p.max(min_prob).ln()))
    } else {
        None
    }
}

#[inline]
fn eval_rec_or_miss(
    gi: usize,
    rec: &[usize],
    far_bias: f64,
    miss_base: f64,
    tables: &VoiceEdgeTables,
    min_prob: f64,
) -> (f64, f64) {
    let mut s_p = 0.0_f64;
    let mut found = false;
    for &lj in rec {
        let v = tables.edge_prob(gi, lj);
        if v >= 0.0 {
            s_p += 0.7 * v;
            found = true;
        }
    }
    if found {
        (s_p, s_p.max(min_prob).ln())
    } else {
        (0.0, far_bias + miss_base)
    }
}

#[inline]
fn tail_up_to_8(rec: &[usize], add: &[usize]) -> Vec<usize> {
    let total = rec.len() + add.len();
    if total <= 8 {
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(rec);
        out.extend_from_slice(add);
        return out;
    }
    let skip = total - 8;
    let mut out = Vec::with_capacity(8);
    if skip < rec.len() {
        out.extend_from_slice(&rec[skip..]);
        out.extend_from_slice(add);
    } else {
        out.extend_from_slice(&add[skip - rec.len()..]);
    }
    out
}

#[inline]
fn sig_lg(lg: &[usize], gi_lb: isize) -> Vec<usize> {
    if let Some(&last) = lg.last() {
        if (last as isize) >= gi_lb {
            return lg.to_vec();
        }
    }
    Vec::new()
}

/// Assign up to 3 voice lanes per staff (`{1, 2, 3}`) via fast per-staff beam search.
pub fn assign_voices_structured(
    notes: &[VoiceNoteInput],
    voices: &mut [i32],
    tables: &VoiceEdgeTables,
    dur_probs: Option<(&[f64], usize)>,
    cfg: &VoiceAssignConfig,
) -> ScoreResult<()> {
    let n = notes.len();
    if voices.len() != n {
        return Err(ScoreError::InvalidArgument(format!(
            "voices length ({}) != notes length ({n})",
            voices.len()
        )));
    }
    if cfg.max_voices_per_staff < 1 {
        return Err(ScoreError::InvalidArgument(format!(
            "max_voices_per_staff must be >= 1, got {}",
            cfg.max_voices_per_staff
        )));
    }
    if n == 0 || cfg.active_staves.is_empty() {
        return Ok(());
    }

    if cfg.max_voices_per_staff == 1 {
        if cfg.active_staves.len() == 2
            && cfg.active_staves.contains(&1)
            && cfg.active_staves.contains(&2)
        {
            voices.fill(1);
        } else {
            for (i, nt) in notes.iter().enumerate() {
                if cfg.active_staves.contains(&nt.staff) {
                    voices[i] = 1;
                }
            }
        }
        return Ok(());
    }

    let min_prob = (-6.0_f64).exp();
    let lb = tables.lb;
    let bw = cfg.beam_width.max(1);
    let beam_margin = 5.0_f64;
    let use_lane3 = cfg.max_voices_per_staff >= 3;

    let overlap_pen_w = 1.05_f64;
    let open_l2_pen = 0.20_f64;
    let l2_idle_pen = 0.15_f64;
    let l2_homophony_pen = 0.04_f64;
    let open_l3_pen = cfg.open_voice3_penalty;
    let l3_idle_p = cfg.l3_idle_pen;
    let l3_homo_p = cfg.l3_homophony_pen;
    let l3_idle_max = l3_idle_p.max(open_l3_pen);
    let pitch_jump_w = 0.030_f64;
    let cross_pen_w = 0.35_f64;
    let cm_margin_w = 0.08_f64;
    let cm_margin_center = 4.2_f64;
    let dur_sep_w = 0.45_f64;

    let mut pitches = Vec::with_capacity(n);
    let mut on_qs = Vec::with_capacity(n);
    let mut dur_qs = Vec::with_capacity(n);
    let mut end_qs = Vec::with_capacity(n);
    let mut is_grace = Vec::with_capacity(n);
    let mut staves = Vec::with_capacity(n);
    for nt in notes {
        pitches.push(nt.pitch);
        on_qs.push(nt.onset_quarter);
        let dq = nt.duration_quarter.max(0.0625);
        dur_qs.push(dq);
        end_qs.push(if nt.is_grace { nt.onset_quarter } else { nt.onset_quarter + dq });
        is_grace.push(nt.is_grace);
        staves.push(nt.staff);
    }

    let survival = SurvivalTable::new(on_qs.clone(), end_qs, &is_grace, dur_probs);

    let nv_qtr: Vec<f64> = tables
        .nv_lps
        .iter()
        .map(|&v| 0.25 * v.max(-6.0))
        .collect();
    let nv_miss_terms: Vec<f64> = tables
        .nv_lps
        .iter()
        .map(|&v| 0.15 * v.max(-4.0))
        .collect();
    let cm_margin_contribs: Vec<f64> = (0..n)
        .map(|i| {
            let m = tables.cm_lps[i] - tables.nv_lps[i];
            let clamped = m.clamp(-2.0, 6.0);
            cm_margin_w * (clamped - cm_margin_center)
        })
        .collect();

    for &staff in &cfg.active_staves {
        let mut by_on: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (i, &st) in staves.iter().enumerate() {
            if st == staff {
                let ok = round_ties_even(on_qs[i] * 48.0) as i64;
                by_on.entry(ok).or_default().push(i);
            }
        }
        if by_on.is_empty() {
            continue;
        }

        let init_ema1 = if staff == 1 { 72.0 } else { 52.0 };
        let init_ema2 = if staff == 1 { 64.0 } else { 44.0 };
        let init_ema3 = if staff == 1 { 58.0 } else { 38.0 };

        let mut arena: Vec<BackNode> = Vec::new();
        let mut beam = vec![BeamState {
            score: 0.0,
            lanes: [
                LaneState {
                    opened: false,
                    lg: Vec::new(),
                    rec: Vec::new(),
                    act: Vec::new(),
                    end_q: -1e9,
                    rel_q: -1e9,
                    ema: init_ema1,
                },
                LaneState {
                    opened: false,
                    lg: Vec::new(),
                    rec: Vec::new(),
                    act: Vec::new(),
                    end_q: -1e9,
                    rel_q: -1e9,
                    ema: init_ema2,
                },
                LaneState {
                    opened: false,
                    lg: Vec::new(),
                    rec: Vec::new(),
                    act: Vec::new(),
                    end_q: -1e9,
                    rel_q: -1e9,
                    ema: init_ema3,
                },
            ],
            head: None,
        }];

        let mut surv_cache: HashMap<usize, f64> = HashMap::new();

        for raw_g in by_on.values() {
            let k_len = raw_g.len();
            let t_grp = on_qs[raw_g[0]];
            surv_cache.clear();
            let mut surv_now = |ni: usize| -> f64 {
                *surv_cache
                    .entry(ni)
                    .or_insert_with(|| survival.surv_at(ni, t_grp))
            };

            if k_len == 1 {
                let gi = raw_g[0];
                let t_on = on_qs[gi];
                let t_ov_thr = t_on + 0.05;
                let gp = pitches[gi];
                let gp_f = gp as f64;
                let ge = survival.max_end_qs[gi];
                let nv_qtr_gi = nv_qtr[gi];
                let nv_open2 = nv_qtr_gi - open_l2_pen;
                let nv_open3 = nv_qtr_gi - open_l3_pen;
                let miss_base_gi = nv_miss_terms[gi];

                let mut next_cands: Vec<(f64, usize, u8)> = Vec::with_capacity(beam.len() * 3);
                let mut stills_by_st: Vec<([Vec<ActiveNote>; 3], [bool; 3])> =
                    Vec::with_capacity(beam.len());
                let mut best_sc_1 = -1e100_f64;
                let mut thr_sc_1 = -1e100_f64;

                for (st_idx, st) in beam.iter().enumerate() {
                    let s1 = if st.lanes[0].act.is_empty() || st.lanes[0].end_q <= t_ov_thr {
                        Vec::new()
                    } else {
                        prune_active_notes(&st.lanes[0].act, t_ov_thr)
                    };
                    let s2 = if st.lanes[1].act.is_empty() || st.lanes[1].end_q <= t_ov_thr {
                        Vec::new()
                    } else {
                        prune_active_notes(&st.lanes[1].act, t_ov_thr)
                    };
                    let s3 = if st.lanes[2].act.is_empty() || st.lanes[2].end_q <= t_ov_thr {
                        Vec::new()
                    } else {
                        prune_active_notes(&st.lanes[2].act, t_ov_thr)
                    };

                    let mut ov_s = [0.0_f64; 3];
                    let mut has_still = [false; 3];
                    for (l_idx, still) in [&s1, &s2, &s3].iter().enumerate() {
                        for a in *still {
                            let sv_a = surv_now(a.gi);
                            if sv_a >= 0.45 {
                                has_still[l_idx] = true;
                            }
                            if a.pitch != gp && sv_a > ov_s[l_idx] {
                                ov_s[l_idx] = sv_a;
                            }
                        }
                    }

                    let (w1, _, dorm1) = idle_info(st.lanes[0].opened, t_on, st.lanes[0].rel_q);
                    let (w2, idle4_2, dorm2) = idle_info(st.lanes[1].opened, t_on, st.lanes[1].rel_q);
                    let (w3, idle4_3, dorm3) = idle_info(st.lanes[2].opened, t_on, st.lanes[2].rel_q);
                    stills_by_st.push(([s1, s2, s3], [dorm1, dorm2, dorm3]));

                    // Lane 1
                    let mut sc1 = st.score;
                    if ov_s[0] > 0.0 {
                        sc1 -= overlap_pen_w * ov_s[0];
                    }
                    if st.lanes[0].opened {
                        let l_h1 = eval_lg_hit(gi, &st.lanes[0].lg, tables, min_prob)
                            .map_or_else(
                                || eval_rec_or_miss(gi, &st.lanes[0].rec, -1.0, miss_base_gi, tables, min_prob).1,
                                |(_, lp)| lp,
                            );
                        sc1 += l_h1;
                        if w1 > 0.0 {
                            let dp1 = (gp_f - st.lanes[0].ema).abs().min(30.0);
                            sc1 -= w1 * pitch_jump_w * dp1;
                            if st.lanes[1].opened && w2 > 0.0 && gp_f < st.lanes[1].ema - 2.0 {
                                sc1 -= 0.15 * w1.min(w2);
                            }
                            if st.lanes[2].opened && w3 > 0.0 && gp_f < st.lanes[2].ema - 2.0 {
                                sc1 -= 0.15 * w1.min(w3);
                            }
                        }
                    }
                    if sc1 >= thr_sc_1 {
                        if sc1 > best_sc_1 {
                            best_sc_1 = sc1;
                            thr_sc_1 = sc1 - beam_margin;
                        }
                        next_cands.push((sc1, st_idx, 1));
                    }

                    // Lane 2
                    if st.lanes[0].opened || st.lanes[1].opened {
                        let mut sc2 = st.score;
                        if ov_s[1] > 0.0 {
                            sc2 -= overlap_pen_w * ov_s[1];
                        }
                        if !st.lanes[1].opened {
                            sc2 += nv_open2;
                        } else {
                            if idle4_2 {
                                sc2 -= l2_idle_pen;
                            } else if !(has_still[0] || has_still[1] || has_still[2]) {
                                sc2 -= l2_homophony_pen;
                            }
                            let l_h2 = eval_lg_hit(gi, &st.lanes[1].lg, tables, min_prob)
                                .map_or_else(
                                    || eval_rec_or_miss(gi, &st.lanes[1].rec, -1.2, miss_base_gi, tables, min_prob).1,
                                    |(_, lp)| lp,
                                );
                            sc2 += l_h2;
                            if w2 > 0.0 {
                                let dp2 = (gp_f - st.lanes[1].ema).abs().min(30.0);
                                sc2 -= w2 * pitch_jump_w * dp2;
                                if st.lanes[0].opened && w1 > 0.0 && gp_f > st.lanes[0].ema + 2.0 {
                                    sc2 -= 0.15 * w2.min(w1);
                                }
                                if st.lanes[2].opened && w3 > 0.0 && gp_f < st.lanes[2].ema - 2.0 {
                                    sc2 -= 0.15 * w2.min(w3);
                                }
                            }
                        }
                        if sc2 >= thr_sc_1 {
                            if sc2 > best_sc_1 {
                                best_sc_1 = sc2;
                                thr_sc_1 = sc2 - beam_margin;
                            }
                            next_cands.push((sc2, st_idx, 2));
                        }
                    }

                    // Lane 3
                    if use_lane3
                        && st.lanes[0].opened
                        && st.lanes[1].opened
                        && (st.lanes[2].opened || (has_still[0] && has_still[1]))
                    {
                        let mut sc3 = st.score;
                        if ov_s[2] > 0.0 {
                            sc3 -= overlap_pen_w * ov_s[2];
                        }
                        if !st.lanes[2].opened {
                            sc3 += nv_open3;
                        } else {
                            if idle4_3 {
                                sc3 -= l3_idle_max;
                            } else if !(has_still[0] && has_still[1]) {
                                sc3 -= l3_homo_p;
                            }
                            let l_h3 = eval_lg_hit(gi, &st.lanes[2].lg, tables, min_prob)
                                .map_or_else(
                                    || eval_rec_or_miss(gi, &st.lanes[2].rec, -1.3, miss_base_gi, tables, min_prob).1,
                                    |(_, lp)| lp,
                                );
                            sc3 += l_h3;
                            if w3 > 0.0 {
                                let dp3 = (gp_f - st.lanes[2].ema).abs().min(30.0);
                                sc3 -= w3 * pitch_jump_w * dp3;
                                if w2 > 0.0 && gp_f > st.lanes[1].ema + 2.0 {
                                    sc3 -= 0.15 * w3.min(w2);
                                }
                                if w1 > 0.0 && gp_f > st.lanes[0].ema + 2.0 {
                                    sc3 -= 0.15 * w3.min(w1);
                                }
                            }
                        }
                        if sc3 >= thr_sc_1 {
                            if sc3 > best_sc_1 {
                                best_sc_1 = sc3;
                                thr_sc_1 = sc3 - beam_margin;
                            }
                            next_cands.push((sc3, st_idx, 3));
                        }
                    }
                }

                if next_cands.len() > 1 {
                    next_cands.sort_by(|a, b| cmp_f64_numpy(b.0, a.0));
                }
                let thr_sc = next_cands[0].0 - beam_margin;
                let mut new_beam = Vec::with_capacity(bw);
                let mut seen_sigs: HashSet<BeamSig> = HashSet::with_capacity(bw * 2);
                let gi_lb = (gi as isize) - (lb as isize);

                for (sc, st_idx, lane_pick) in next_cands {
                    if sc < thr_sc {
                        break;
                    }
                    let prev_st = &beam[st_idx];
                    let (stills, dorms) = &stills_by_st[st_idx];
                    let lp_idx = (lane_pick - 1) as usize;

                    let mut next_lanes = [
                        LaneState {
                            opened: prev_st.lanes[0].opened,
                            lg: prev_st.lanes[0].lg.clone(),
                            rec: prev_st.lanes[0].rec.clone(),
                            act: stills[0].clone(),
                            end_q: prev_st.lanes[0].end_q,
                            rel_q: prev_st.lanes[0].rel_q,
                            ema: prev_st.lanes[0].ema,
                        },
                        LaneState {
                            opened: prev_st.lanes[1].opened,
                            lg: prev_st.lanes[1].lg.clone(),
                            rec: prev_st.lanes[1].rec.clone(),
                            act: stills[1].clone(),
                            end_q: prev_st.lanes[1].end_q,
                            rel_q: prev_st.lanes[1].rel_q,
                            ema: prev_st.lanes[1].ema,
                        },
                        LaneState {
                            opened: prev_st.lanes[2].opened,
                            lg: prev_st.lanes[2].lg.clone(),
                            rec: prev_st.lanes[2].rec.clone(),
                            act: stills[2].clone(),
                            end_q: prev_st.lanes[2].end_q,
                            rel_q: prev_st.lanes[2].rel_q,
                            ema: prev_st.lanes[2].ema,
                        },
                    ];

                    let (nact, nend) = update_active_single(&stills[lp_idx], gi, gp, ge);
                    let nrel = if nact.len() == 1 {
                        survival.rel_end_qs[gi]
                    } else {
                        nact.iter()
                            .map(|x| survival.rel_end_qs[x.gi])
                            .fold(f64::NEG_INFINITY, f64::max)
                    };
                    let nema = if !prev_st.lanes[lp_idx].opened || dorms[lp_idx] {
                        gp_f
                    } else {
                        0.65 * prev_st.lanes[lp_idx].ema + 0.35 * gp_f
                    };

                    next_lanes[lp_idx].opened = true;
                    next_lanes[lp_idx].lg = vec![gi];
                    next_lanes[lp_idx].rec = tail_up_to_8(&prev_st.lanes[lp_idx].rec, &[gi]);
                    next_lanes[lp_idx].act = nact;
                    next_lanes[lp_idx].end_q = nend;
                    next_lanes[lp_idx].rel_q = nrel;
                    next_lanes[lp_idx].ema = nema;

                    let sig = BeamSig {
                        opened: [
                            next_lanes[0].opened,
                            next_lanes[1].opened,
                            next_lanes[2].opened,
                        ],
                        lg_s: [
                            if lp_idx == 0 {
                                vec![gi]
                            } else {
                                sig_lg(&next_lanes[0].lg, gi_lb)
                            },
                            if lp_idx == 1 {
                                vec![gi]
                            } else {
                                sig_lg(&next_lanes[1].lg, gi_lb)
                            },
                            if lp_idx == 2 {
                                vec![gi]
                            } else {
                                sig_lg(&next_lanes[2].lg, gi_lb)
                            },
                        ],
                        act_s: [
                            act_sig(&next_lanes[0].act),
                            act_sig(&next_lanes[1].act),
                            act_sig(&next_lanes[2].act),
                        ],
                        idle: [
                            if lp_idx == 0 {
                                0
                            } else {
                                idle_bkt(next_lanes[0].opened, t_on, next_lanes[0].rel_q, &next_lanes[0].act)
                            },
                            if lp_idx == 1 {
                                0
                            } else {
                                idle_bkt(next_lanes[1].opened, t_on, next_lanes[1].rel_q, &next_lanes[1].act)
                            },
                            if lp_idx == 2 {
                                0
                            } else {
                                idle_bkt(next_lanes[2].opened, t_on, next_lanes[2].rel_q, &next_lanes[2].act)
                            },
                        ],
                    };
                    if !seen_sigs.insert(sig) {
                        continue;
                    }
                    let node_idx = arena.len();
                    arena.push(BackNode {
                        prev: prev_st.head,
                        g1: if lp_idx == 0 { vec![gi] } else { Vec::new() },
                        g2: if lp_idx == 1 { vec![gi] } else { Vec::new() },
                        g3: if lp_idx == 2 { vec![gi] } else { Vec::new() },
                    });
                    new_beam.push(BeamState {
                        score: sc,
                        lanes: next_lanes,
                        head: Some(node_idx),
                    });
                    if new_beam.len() >= bw {
                        break;
                    }
                }
                beam = new_beam;
                continue;
            }

            // Multi-note chord path (k_len >= 2)
            let mut group = raw_g.clone();
            if k_len == 2 {
                let i0 = raw_g[0];
                let i1 = raw_g[1];
                if pitches[i0] < pitches[i1] || (pitches[i0] == pitches[i1] && i0 > i1) {
                    group[0] = i1;
                    group[1] = i0;
                }
            } else {
                group.sort_by(|&a, &b| pitches[b].cmp(&pitches[a]).then_with(|| a.cmp(&b)));
            }

            let mut order_by_gi: Vec<usize> = (0..k_len).collect();
            order_by_gi.sort_by(|&a, &b| group[a].cmp(&group[b]).then_with(|| a.cmp(&b)));
            let mut rank_in_gi = vec![0usize; k_len];
            for (pos_rk, &rr) in order_by_gi.iter().enumerate() {
                rank_in_gi[rr] = pos_rk;
            }

            let t_on = on_qs[group[0]];
            let t_ov_thr = t_on + 0.05;
            let g_pitches: Vec<i32> = group.iter().map(|&gi| pitches[gi]).collect();
            let gi_max = group.iter().copied().max().unwrap_or(0);
            let gi_lb = (gi_max as isize) - (lb as isize);
            let g_cm_contribs: Vec<f64> = group.iter().map(|&gi| cm_margin_contribs[gi]).collect();
            let g_cm_probs: Vec<f64> = group.iter().map(|&gi| tables.cm_probs[gi]).collect();
            let l_first_unopened: Vec<f64> = group.iter().map(|&gi| nv_qtr[gi]).collect();
            let g_miss_bases: Vec<f64> = group.iter().map(|&gi| nv_miss_terms[gi]).collect();

            let mut intra_p = vec![vec![0.0_f64; k_len]; k_len];
            for r in 0..k_len {
                let gir = group[r];
                for q in 0..k_len {
                    let giq = group[q];
                    if gir > giq {
                        let v = tables.edge_prob(gir, giq);
                        if v >= 0.0 {
                            intra_p[r][q] = v;
                        }
                    }
                }
            }

            let g_durs: Vec<f64> = group.iter().map(|&gi| dur_qs[gi]).collect();
            let g_ends: Vec<f64> = group.iter().map(|&gi| survival.max_end_qs[gi]).collect();
            let mut max_gd = g_durs[0];
            let mut min_gd = max_gd;
            for &dv in &g_durs[1..] {
                if dv > max_gd {
                    max_gd = dv;
                } else if dv < min_gd {
                    min_gd = dv;
                }
            }
            let gd_ratio = max_gd / min_gd;
            let all_dur_pen = if gd_ratio >= 1.8 {
                -0.35 * gd_ratio.ln()
            } else {
                0.0
            };

            let dynamic_holder;
            let static_holder;
            let (meta_ref,): (&_,) = if k_len >= 4 && gd_ratio >= 1.8 {
                let dyn_cands = generate_dynamic_chord_partitions(k_len, use_lane3, &g_durs);
                dynamic_holder = build_partition_meta(&dyn_cands);
                (&dynamic_holder,)
            } else {
                static_holder = get_cached_static_partition_meta(k_len, use_lane3);
                (&static_holder.1,)
            };

            let uniq_gxs = &meta_ref.uniq_list;
            let [used_u1, used_u2, used_u3] = &meta_ref.used_u;
            let parts_idx = &meta_ref.parts_idx;
            let n_uniq = uniq_gxs.len();

            let mut distinct_durs = HashSet::with_capacity(k_len);
            for &d in &g_durs {
                distinct_durs.insert(round_ties_even(d * 16.0) as i64);
            }
            let n_distinct_durs = distinct_durs.len();
            let chord_has_2_durs = k_len >= 2 && n_distinct_durs >= 2;
            let chord_has_3_durs = k_len >= 3 && n_distinct_durs >= 3;

            let mut u_data: Vec<Option<SubsetData>> = vec![None; n_uniq];
            for ui in 1..n_uniq {
                let gx = &uniq_gxs[ui];
                let lx = gx.len();
                if lx == 1 {
                    let r0 = gx[0];
                    let gi_r = group[r0];
                    let pv = g_pitches[r0];
                    let ev = g_ends[r0];
                    u_data[ui] = Some(SubsetData {
                        r0,
                        mates: Vec::new(),
                        unopen_terms: Vec::new(),
                        cm_contribs: Vec::new(),
                        pts: vec![pv],
                        p_mean: pv as f64,
                        d_mean: g_durs[r0],
                        dur_intra_pen: 0.0,
                        gx_gi: vec![gi_r],
                        new_a: vec![ActiveNote {
                            gi: gi_r,
                            pitch: pv,
                            max_end_q: ev,
                        }],
                        new_a_max_end: ev,
                        unopen_open_terms: vec![l_first_unopened[r0]],
                        new_a_rel_end: survival.rel_end_qs[gi_r],
                    });
                } else {
                    let mut gx_ord = gx.clone();
                    if lx == 2 {
                        if group[gx_ord[0]] > group[gx_ord[1]] {
                            gx_ord.swap(0, 1);
                        }
                    } else {
                        gx_ord.sort_by_key(|&r| rank_in_gi[r]);
                    }
                    let r0 = gx_ord[0];
                    let mut mates = Vec::with_capacity(lx - 1);
                    let mut unopen_terms = Vec::with_capacity(lx - 1);
                    let mut cm_contribs = Vec::with_capacity(lx - 1);
                    for pos_k in 1..lx {
                        let r = gx_ord[pos_k];
                        let mut p_intra = g_cm_probs[r];
                        let ip_r = &intra_p[r];
                        for &prev_r in &gx_ord[..pos_k] {
                            p_intra += ip_r[prev_r];
                        }
                        mates.push((r, p_intra));
                        unopen_terms.push(p_intra.max(min_prob).ln());
                        cm_contribs.push(g_cm_contribs[r]);
                    }
                    let mut unopen_open_terms = Vec::with_capacity(lx);
                    unopen_open_terms.push(l_first_unopened[r0]);
                    unopen_open_terms.extend_from_slice(&unopen_terms);

                    let mut acc_p = 0.0_f64;
                    let mut acc_d = 0.0_f64;
                    let mut pts = Vec::with_capacity(lx);
                    let mut na = Vec::with_capacity(lx);
                    let mut gx_gi = Vec::with_capacity(lx);
                    let mut gx_d_max = g_durs[gx[0]];
                    let mut gx_d_min = gx_d_max;
                    let mut na_max_end = g_ends[gx[0]];
                    let mut new_a_rel_end = survival.rel_end_qs[group[gx[0]]];
                    for &r in gx {
                        let gi_r = group[r];
                        let pv = g_pitches[r];
                        pts.push(pv);
                        acc_p += pv as f64;
                        let ev = g_ends[r];
                        if ev > na_max_end {
                            na_max_end = ev;
                        }
                        let rv_r = survival.rel_end_qs[gi_r];
                        if rv_r > new_a_rel_end {
                            new_a_rel_end = rv_r;
                        }
                        na.push(ActiveNote {
                            gi: gi_r,
                            pitch: pv,
                            max_end_q: ev,
                        });
                        gx_gi.push(gi_r);
                        let dv = g_durs[r];
                        acc_d += dv;
                        if dv > gx_d_max {
                            gx_d_max = dv;
                        } else if dv < gx_d_min {
                            gx_d_min = dv;
                        }
                    }
                    let p_mean = acc_p / (lx as f64);
                    let d_mean = acc_d / (lx as f64);
                    let rx = gx_d_max / gx_d_min;
                    let dur_intra_pen = if rx >= 1.8 { -0.35 * rx.ln() } else { 0.0 };

                    u_data[ui] = Some(SubsetData {
                        r0,
                        mates,
                        unopen_terms,
                        cm_contribs,
                        pts,
                        p_mean,
                        d_mean,
                        dur_intra_pen,
                        gx_gi,
                        new_a: na,
                        new_a_max_end: na_max_end,
                        unopen_open_terms,
                        new_a_rel_end,
                    });
                }
            }

            let mut cand_info = Vec::with_capacity(parts_idx.len());
            for &[u1, u2, u3] in parts_idx {
                let mut intra_bonus = 0.0_f64;
                let n_act_g = usize::from(u1 != 0) + usize::from(u2 != 0) + usize::from(u3 != 0);
                if n_act_g > 1 {
                    let mut m_min = 1e9_f64;
                    let mut m_max = -1e9_f64;
                    for u in [u1, u2, u3] {
                        if u != 0 {
                            let ud = u_data[u].as_ref().unwrap();
                            let dm = ud.d_mean;
                            if dm < m_min {
                                m_min = dm;
                            }
                            if dm > m_max {
                                m_max = dm;
                            }
                            if ud.dur_intra_pen != 0.0 {
                                intra_bonus += ud.dur_intra_pen;
                            }
                        }
                    }
                    let dr = m_max / m_min.max(1e-6);
                    if dr >= 1.8 {
                        intra_bonus += dur_sep_w * dr.ln();
                    }
                } else if all_dur_pen != 0.0 {
                    intra_bonus += all_dur_pen;
                }

                for u in [u1, u2, u3] {
                    if u != 0 {
                        for &cm_v in &u_data[u].as_ref().unwrap().cm_contribs {
                            intra_bonus += cm_v;
                        }
                    }
                }

                if u1 != 0 && u2 != 0 {
                    let p1_pts = &u_data[u1].as_ref().unwrap().pts;
                    let p2_pts = &u_data[u2].as_ref().unwrap().pts;
                    if p2_pts[0] > *p1_pts.last().unwrap() {
                        intra_bonus -= cross_pen_w + 0.04 * ((p2_pts[0] - *p1_pts.last().unwrap()) as f64);
                    }
                }
                if u1 != 0 && u3 != 0 {
                    let p1_pts = &u_data[u1].as_ref().unwrap().pts;
                    let p3_pts = &u_data[u3].as_ref().unwrap().pts;
                    if p3_pts[0] > *p1_pts.last().unwrap() {
                        intra_bonus -= cross_pen_w + 0.04 * ((p3_pts[0] - *p1_pts.last().unwrap()) as f64);
                    }
                }
                if u2 != 0 && u3 != 0 {
                    let p2_pts = &u_data[u2].as_ref().unwrap().pts;
                    let p3_pts = &u_data[u3].as_ref().unwrap().pts;
                    if p3_pts[0] > *p2_pts.last().unwrap() {
                        intra_bonus -= cross_pen_w + 0.04 * ((p3_pts[0] - *p2_pts.last().unwrap()) as f64);
                    }
                }

                cand_info.push(ChordCandInfo {
                    u1,
                    u2,
                    u3,
                    intra_bonus,
                    h2_s1: u2 != 0 && chord_has_2_durs,
                    h2_s2: u1 != 0 && chord_has_2_durs,
                    all3_durs: u1 != 0 && u2 != 0 && chord_has_3_durs,
                });
            }

            let mut next_cands: Vec<(f64, usize, usize)> = Vec::new();
            let mut stills_by_st: Vec<([Vec<ActiveNote>; 3], [bool; 3])> =
                Vec::with_capacity(beam.len());
            let mut best_cand_sc = -1e100_f64;
            let mut thr_cand_sc = -1e100_f64;

            let mut l1_ov_s = vec![0.0_f64; n_uniq];
            let mut l1_terms: Vec<Vec<f64>> = vec![Vec::new(); n_uniq];
            let mut l1_no_g2_e2 = vec![false; n_uniq];
            let mut l1_no_g3_e3 = vec![false; n_uniq];

            let mut l2_ov_s = vec![0.0_f64; n_uniq];
            let mut l2_terms: Vec<Vec<f64>> = vec![Vec::new(); n_uniq];
            let mut l2_no_g1_e1 = vec![false; n_uniq];
            let mut l2_no_g3_e3 = vec![false; n_uniq];

            let mut l3_ov_s = vec![0.0_f64; n_uniq];
            let mut l3_terms: Vec<Vec<f64>> = vec![Vec::new(); n_uniq];
            let mut l3_no_g2_e2 = vec![false; n_uniq];
            let mut l3_no_g1_e1 = vec![false; n_uniq];

            let mut p_hist1 = vec![0.0_f64; k_len];
            let mut l_first1 = vec![0.0_f64; k_len];
            let mut pj1 = vec![0.0_f64; k_len];
            let mut p_hist2 = vec![0.0_f64; k_len];
            let mut l_first2 = vec![0.0_f64; k_len];
            let mut pj2 = vec![0.0_f64; k_len];
            let mut p_hist3 = vec![0.0_f64; k_len];
            let mut l_first3 = vec![0.0_f64; k_len];
            let mut pj3 = vec![0.0_f64; k_len];

            for (st_idx, st) in beam.iter().enumerate() {
                let s1 = if st.lanes[0].act.is_empty() || st.lanes[0].end_q <= t_ov_thr {
                    Vec::new()
                } else {
                    prune_active_notes(&st.lanes[0].act, t_ov_thr)
                };
                let s2 = if st.lanes[1].act.is_empty() || st.lanes[1].end_q <= t_ov_thr {
                    Vec::new()
                } else {
                    prune_active_notes(&st.lanes[1].act, t_ov_thr)
                };
                let s3 = if st.lanes[2].act.is_empty() || st.lanes[2].end_q <= t_ov_thr {
                    Vec::new()
                } else {
                    prune_active_notes(&st.lanes[2].act, t_ov_thr)
                };

                let (w1, _, dorm1) = idle_info(st.lanes[0].opened, t_on, st.lanes[0].rel_q);
                let (w2, l2_idle, dorm2) = idle_info(st.lanes[1].opened, t_on, st.lanes[1].rel_q);
                let (w3, l3_idle, dorm3) = idle_info(st.lanes[2].opened, t_on, st.lanes[2].rel_q);

                let st1_s: Vec<(i32, f64)> = s1.iter().map(|a| (a.pitch, surv_now(a.gi))).collect();
                let st2_s: Vec<(i32, f64)> = s2.iter().map(|a| (a.pitch, surv_now(a.gi))).collect();
                let st3_s: Vec<(i32, f64)> = s3.iter().map(|a| (a.pitch, surv_now(a.gi))).collect();
                let has_still1 = st1_s.iter().any(|&(_, sv)| sv >= 0.45);
                let has_still2 = st2_s.iter().any(|&(_, sv)| sv >= 0.45);
                let has_still3 = st3_s.iter().any(|&(_, sv)| sv >= 0.45);
                let any_still = has_still1 || has_still2 || has_still3;
                let both_12_held = has_still1 && has_still2;
                let unopened_all = !st.lanes[0].opened && !st.lanes[1].opened && !st.lanes[2].opened;
                stills_by_st.push(([s1, s2, s3], [dorm1, dorm2, dorm3]));

                if st.lanes[0].opened {
                    for r in 0..k_len {
                        let gi = group[r];
                        let (sp, lf) = eval_lg_hit(gi, &st.lanes[0].lg, tables, min_prob)
                            .unwrap_or_else(|| {
                                eval_rec_or_miss(gi, &st.lanes[0].rec, -1.0, g_miss_bases[r], tables, min_prob)
                            });
                        p_hist1[r] = sp;
                        l_first1[r] = lf;
                        pj1[r] = if w1 > 0.0 {
                            -w1 * pitch_jump_w * ((g_pitches[r] as f64) - st.lanes[0].ema).abs().min(30.0)
                        } else {
                            0.0
                        };
                    }
                }
                if st.lanes[1].opened {
                    for r in 0..k_len {
                        let gi = group[r];
                        let (sp, lf) = eval_lg_hit(gi, &st.lanes[1].lg, tables, min_prob)
                            .unwrap_or_else(|| {
                                eval_rec_or_miss(gi, &st.lanes[1].rec, -1.2, g_miss_bases[r], tables, min_prob)
                            });
                        p_hist2[r] = sp;
                        l_first2[r] = lf;
                        pj2[r] = if w2 > 0.0 {
                            -w2 * pitch_jump_w * ((g_pitches[r] as f64) - st.lanes[1].ema).abs().min(30.0)
                        } else {
                            0.0
                        };
                    }
                }
                if use_lane3 && st.lanes[2].opened {
                    for r in 0..k_len {
                        let gi = group[r];
                        let (sp, lf) = eval_lg_hit(gi, &st.lanes[2].lg, tables, min_prob)
                            .unwrap_or_else(|| {
                                eval_rec_or_miss(gi, &st.lanes[2].rec, -1.3, g_miss_bases[r], tables, min_prob)
                            });
                        p_hist3[r] = sp;
                        l_first3[r] = lf;
                        pj3[r] = if w3 > 0.0 {
                            -w3 * pitch_jump_w * ((g_pitches[r] as f64) - st.lanes[2].ema).abs().min(30.0)
                        } else {
                            0.0
                        };
                    }
                }

                let w12 = w1.min(w2);
                let w13 = w1.min(w3);
                let w23 = w2.min(w3);

                for &u in used_u1 {
                    let ud = u_data[u].as_ref().unwrap();
                    let mut ov_u = 0.0_f64;
                    for &(sp_a, sv_a) in &st1_s {
                        if !ud.pts.contains(&sp_a) && sv_a > ov_u {
                            ov_u = sv_a;
                        }
                    }
                    l1_ov_s[u] = ov_u;
                    if !st.lanes[0].opened {
                        l1_terms[u].clone_from(&ud.unopen_terms);
                        l1_no_g2_e2[u] = false;
                        l1_no_g3_e3[u] = false;
                    } else {
                        let t = &mut l1_terms[u];
                        t.clear();
                        t.push(l_first1[ud.r0] + pj1[ud.r0]);
                        for &(r, p_intra) in &ud.mates {
                            let pt = p_intra + p_hist1[r];
                            t.push(pt.max(min_prob).ln() + pj1[r]);
                        }
                        l1_no_g2_e2[u] = st.lanes[1].opened
                            && w12 > 0.0
                            && ud.p_mean < st.lanes[1].ema - 2.0 - VOICE_TIE_EPS;
                        l1_no_g3_e3[u] = st.lanes[2].opened
                            && w13 > 0.0
                            && ud.p_mean < st.lanes[2].ema - 2.0 - VOICE_TIE_EPS;
                    }
                }

                for &u in used_u2 {
                    let ud = u_data[u].as_ref().unwrap();
                    let mut ov_u = 0.0_f64;
                    for &(sp_a, sv_a) in &st2_s {
                        if !ud.pts.contains(&sp_a) && sv_a > ov_u {
                            ov_u = sv_a;
                        }
                    }
                    l2_ov_s[u] = ov_u;
                    if !st.lanes[1].opened {
                        l2_terms[u].clone_from(&ud.unopen_open_terms);
                        l2_no_g1_e1[u] = false;
                        l2_no_g3_e3[u] = false;
                    } else {
                        let t = &mut l2_terms[u];
                        t.clear();
                        t.push(l_first2[ud.r0] + pj2[ud.r0]);
                        for &(r, p_intra) in &ud.mates {
                            let pt = p_intra + p_hist2[r];
                            t.push(pt.max(min_prob).ln() + pj2[r]);
                        }
                        l2_no_g1_e1[u] = st.lanes[0].opened
                            && w12 > 0.0
                            && ud.p_mean > st.lanes[0].ema + 2.0 + VOICE_TIE_EPS;
                        l2_no_g3_e3[u] = st.lanes[2].opened
                            && w23 > 0.0
                            && ud.p_mean < st.lanes[2].ema - 2.0 - VOICE_TIE_EPS;
                    }
                }

                if use_lane3 {
                    for &u in used_u3 {
                        let ud = u_data[u].as_ref().unwrap();
                        let mut ov_u = 0.0_f64;
                        for &(sp_a, sv_a) in &st3_s {
                            if !ud.pts.contains(&sp_a) && sv_a > ov_u {
                                ov_u = sv_a;
                            }
                        }
                        l3_ov_s[u] = ov_u;
                        if !st.lanes[2].opened {
                            l3_terms[u].clone_from(&ud.unopen_open_terms);
                            l3_no_g2_e2[u] = false;
                            l3_no_g1_e1[u] = false;
                        } else {
                            let t = &mut l3_terms[u];
                            t.clear();
                            t.push(l_first3[ud.r0] + pj3[ud.r0]);
                            for &(r, p_intra) in &ud.mates {
                                let pt = p_intra + p_hist3[r];
                                t.push(pt.max(min_prob).ln() + pj3[r]);
                            }
                            l3_no_g2_e2[u] = st.lanes[1].opened
                                && w23 > 0.0
                                && ud.p_mean > st.lanes[1].ema + 2.0 + VOICE_TIE_EPS;
                            l3_no_g1_e1[u] = st.lanes[0].opened
                                && w13 > 0.0
                                && ud.p_mean > st.lanes[0].ema + 2.0 + VOICE_TIE_EPS;
                        }
                    }
                }

                if unopened_all {
                    for (ci, cinfo) in cand_info.iter().enumerate() {
                        if cinfo.u1 == 0 {
                            continue;
                        }
                        if cinfo.u2 != 0
                            && u_data[cinfo.u2].as_ref().unwrap().p_mean
                                > u_data[cinfo.u1].as_ref().unwrap().p_mean + VOICE_TIE_EPS
                        {
                            continue;
                        }
                        if cinfo.u3 != 0
                            && (cinfo.u2 == 0
                                || u_data[cinfo.u3].as_ref().unwrap().p_mean
                                    > u_data[cinfo.u2].as_ref().unwrap().p_mean + VOICE_TIE_EPS
                                || !chord_has_3_durs)
                        {
                            continue;
                        }
                        let mut sc = st.score + cinfo.intra_bonus;
                        for &tv in &l1_terms[cinfo.u1] {
                            sc += tv;
                        }
                        if cinfo.u2 != 0 {
                            sc -= open_l2_pen;
                            for &tv in &l2_terms[cinfo.u2] {
                                sc += tv;
                            }
                        }
                        if cinfo.u3 != 0 {
                            sc -= open_l3_pen;
                            for &tv in &l3_terms[cinfo.u3] {
                                sc += tv;
                            }
                        }
                        if sc >= thr_cand_sc {
                            if sc > best_cand_sc {
                                best_cand_sc = sc;
                                thr_cand_sc = sc - beam_margin;
                            }
                            next_cands.push((sc, st_idx, ci));
                        }
                    }
                } else if !use_lane3 {
                    for (ci, cinfo) in cand_info.iter().enumerate() {
                        let mut sc = st.score + cinfo.intra_bonus;
                        if cinfo.u1 != 0 {
                            let ov1 = l1_ov_s[cinfo.u1];
                            if ov1 > 0.0 {
                                sc -= overlap_pen_w * ov1;
                            }
                            for &tv in &l1_terms[cinfo.u1] {
                                sc += tv;
                            }
                        }
                        if cinfo.u2 != 0 {
                            let ov2 = l2_ov_s[cinfo.u2];
                            if ov2 > 0.0 {
                                sc -= overlap_pen_w * ov2;
                            }
                            if !st.lanes[1].opened {
                                sc -= open_l2_pen;
                            } else if l2_idle {
                                sc -= l2_idle_pen;
                            } else if cinfo.u1 == 0 && !any_still {
                                sc -= l2_homophony_pen;
                            }
                            for &tv in &l2_terms[cinfo.u2] {
                                sc += tv;
                            }
                        }
                        if st.lanes[0].opened && st.lanes[1].opened {
                            if cinfo.u1 != 0 && cinfo.u2 == 0 && l1_no_g2_e2[cinfo.u1] {
                                sc -= 0.15 * w12;
                            } else if cinfo.u2 != 0 && cinfo.u1 == 0 && l2_no_g1_e1[cinfo.u2] {
                                sc -= 0.15 * w12;
                            }
                        }
                        if sc >= thr_cand_sc {
                            if sc > best_cand_sc {
                                best_cand_sc = sc;
                                thr_cand_sc = sc - beam_margin;
                            }
                            next_cands.push((sc, st_idx, ci));
                        }
                    }
                } else {
                    for (ci, cinfo) in cand_info.iter().enumerate() {
                        if cinfo.u3 != 0 && !st.lanes[2].opened {
                            if !((st.lanes[0].opened || cinfo.u1 != 0)
                                && (st.lanes[1].opened || cinfo.u2 != 0))
                            {
                                continue;
                            }
                            if !(both_12_held
                                || (has_still1 && cinfo.h2_s1)
                                || (has_still2 && cinfo.h2_s2)
                                || cinfo.all3_durs)
                            {
                                continue;
                            }
                        }
                        let mut sc = st.score + cinfo.intra_bonus;
                        if cinfo.u1 != 0 {
                            let ov1 = l1_ov_s[cinfo.u1];
                            if ov1 > 0.0 {
                                sc -= overlap_pen_w * ov1;
                            }
                            for &tv in &l1_terms[cinfo.u1] {
                                sc += tv;
                            }
                        }
                        if cinfo.u2 != 0 {
                            let ov2 = l2_ov_s[cinfo.u2];
                            if ov2 > 0.0 {
                                sc -= overlap_pen_w * ov2;
                            }
                            if !st.lanes[1].opened {
                                sc -= open_l2_pen;
                            } else if l2_idle {
                                sc -= l2_idle_pen;
                            } else if cinfo.u1 == 0 && cinfo.u3 == 0 && !any_still {
                                sc -= l2_homophony_pen;
                            }
                            for &tv in &l2_terms[cinfo.u2] {
                                sc += tv;
                            }
                        }
                        if cinfo.u3 != 0 {
                            let ov3 = l3_ov_s[cinfo.u3];
                            if ov3 > 0.0 {
                                sc -= overlap_pen_w * ov3;
                            }
                            let three_way_need = both_12_held
                                || (has_still1 && cinfo.h2_s1)
                                || (has_still2 && cinfo.h2_s2)
                                || cinfo.all3_durs;
                            if !st.lanes[2].opened {
                                sc -= open_l3_pen;
                            } else if l3_idle {
                                sc -= l3_idle_max;
                            } else if !three_way_need {
                                sc -= l3_homo_p;
                            }
                            for &tv in &l3_terms[cinfo.u3] {
                                sc += tv;
                            }
                        }
                        if st.lanes[0].opened && st.lanes[1].opened {
                            if cinfo.u1 != 0 && cinfo.u2 == 0 && l1_no_g2_e2[cinfo.u1] {
                                sc -= 0.15 * w12;
                            } else if cinfo.u2 != 0 && cinfo.u1 == 0 && l2_no_g1_e1[cinfo.u2] {
                                sc -= 0.15 * w12;
                            }
                        }
                        if st.lanes[2].opened {
                            if cinfo.u1 != 0 && cinfo.u3 == 0 && l1_no_g3_e3[cinfo.u1] {
                                sc -= 0.15 * w13;
                            }
                            if cinfo.u2 != 0 && cinfo.u3 == 0 && l2_no_g3_e3[cinfo.u2] {
                                sc -= 0.15 * w23;
                            }
                            if cinfo.u3 != 0 && cinfo.u2 == 0 && st.lanes[1].opened && l3_no_g2_e2[cinfo.u3] {
                                sc -= 0.15 * w23;
                            }
                            if cinfo.u3 != 0 && cinfo.u1 == 0 && st.lanes[0].opened && l3_no_g1_e1[cinfo.u3] {
                                sc -= 0.15 * w13;
                            }
                        }
                        if sc >= thr_cand_sc {
                            if sc > best_cand_sc {
                                best_cand_sc = sc;
                                thr_cand_sc = sc - beam_margin;
                            }
                            next_cands.push((sc, st_idx, ci));
                        }
                    }
                }
            }

            next_cands.sort_by(|a, b| cmp_f64_numpy(b.0, a.0));
            let thr_sc = next_cands[0].0 - beam_margin;
            let mut new_beam = Vec::with_capacity(bw);
            let mut seen_sigs: HashSet<BeamSig> = HashSet::with_capacity(bw * 2);

            for (sc, st_idx, ci) in next_cands {
                if sc < thr_sc {
                    break;
                }
                let prev_st = &beam[st_idx];
                let (stills, dorms) = &stills_by_st[st_idx];
                let cinfo = &cand_info[ci];
                let us = [cinfo.u1, cinfo.u2, cinfo.u3];

                let mut next_lanes = [LaneState::default(), LaneState::default(), LaneState::default()];
                let mut g_gis = [Vec::new(), Vec::new(), Vec::new()];

                for l_idx in 0..3 {
                    let u = us[l_idx];
                    if u != 0 {
                        let ud = u_data[u].as_ref().unwrap();
                        let (nact, nend) =
                            update_active_multi(&stills[l_idx], &ud.pts, &ud.new_a, ud.new_a_max_end);
                        let nrel = if nact.len() == ud.new_a.len() {
                            ud.new_a_rel_end
                        } else {
                            nact.iter()
                                .map(|x| survival.rel_end_qs[x.gi])
                                .fold(f64::NEG_INFINITY, f64::max)
                        };
                        let nema = if !prev_st.lanes[l_idx].opened || dorms[l_idx] {
                            ud.p_mean
                        } else {
                            0.65 * prev_st.lanes[l_idx].ema + 0.35 * ud.p_mean
                        };
                        g_gis[l_idx].clone_from(&ud.gx_gi);
                        next_lanes[l_idx] = LaneState {
                            opened: true,
                            lg: ud.gx_gi.clone(),
                            rec: tail_up_to_8(&prev_st.lanes[l_idx].rec, &ud.gx_gi),
                            act: nact,
                            end_q: nend,
                            rel_q: nrel,
                            ema: nema,
                        };
                    } else {
                        next_lanes[l_idx] = LaneState {
                            opened: prev_st.lanes[l_idx].opened,
                            lg: prev_st.lanes[l_idx].lg.clone(),
                            rec: prev_st.lanes[l_idx].rec.clone(),
                            act: stills[l_idx].clone(),
                            end_q: prev_st.lanes[l_idx].end_q,
                            rel_q: prev_st.lanes[l_idx].rel_q,
                            ema: prev_st.lanes[l_idx].ema,
                        };
                    }
                }

                let sig = BeamSig {
                    opened: [
                        next_lanes[0].opened,
                        next_lanes[1].opened,
                        next_lanes[2].opened,
                    ],
                    lg_s: [
                        sig_lg(&next_lanes[0].lg, gi_lb),
                        sig_lg(&next_lanes[1].lg, gi_lb),
                        sig_lg(&next_lanes[2].lg, gi_lb),
                    ],
                    act_s: [
                        act_sig(&next_lanes[0].act),
                        act_sig(&next_lanes[1].act),
                        act_sig(&next_lanes[2].act),
                    ],
                    idle: [
                        idle_bkt(next_lanes[0].opened, t_on, next_lanes[0].rel_q, &next_lanes[0].act),
                        idle_bkt(next_lanes[1].opened, t_on, next_lanes[1].rel_q, &next_lanes[1].act),
                        idle_bkt(next_lanes[2].opened, t_on, next_lanes[2].rel_q, &next_lanes[2].act),
                    ],
                };
                if !seen_sigs.insert(sig) {
                    continue;
                }
                let [g1, g2, g3] = g_gis;
                let node_idx = arena.len();
                arena.push(BackNode {
                    prev: prev_st.head,
                    g1,
                    g2,
                    g3,
                });
                new_beam.push(BeamState {
                    score: sc,
                    lanes: next_lanes,
                    head: Some(node_idx),
                });
                if new_beam.len() >= bw {
                    break;
                }
            }
            beam = new_beam;
        }

        let mut cur = beam[0].head;
        while let Some(idx) = cur {
            let node = &arena[idx];
            for &gi in &node.g1 {
                voices[gi] = 1;
            }
            for &gi in &node.g2 {
                voices[gi] = 2;
            }
            for &gi in &node.g3 {
                voices[gi] = 3;
            }
            cur = node.prev;
        }
    }

    Ok(())
}

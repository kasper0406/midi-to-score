//! Non-ignored synthetic golden-vector regression tests for the pure-Rust level selector.
//!
//! Fixture `tests/fixtures/level_selector_golden_synth.json` contains 100% deterministic synthetic
//! scenarios (no copyrighted, real, or sealed data).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::metre::MetreSegment;
use score_domain::numeric::median_f64;
use score_domain::vocabulary::{
    FRAME_HOP_SEC, FRAME_RATE_HZ, NUM_IBI_BINS, NUM_IBI_BINS_55, NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
};
use score_rhythm::beat_metre::NUM_PHASE_CLASSES;
use score_rhythm::{
    build_delta_plus_ctx_48, compute_pre_ambiguity, extract_bm_features_14, extract_dp_features_16,
    extract_symbolic_features_18, grids_near_identical, prepare_symbolic_cache, score_selector_mlp,
    select_best_level_candidate, BeatMetrePredsView, EmissionsView, LevelCandidateInput,
    ReconcilerConfig,
};
use serde_json::Value;

struct SynthEm {
    n_f: usize,
    n_tok: usize,
    ev: Vec<f32>,
    ibi49: Vec<f32>,
    ibi55: Vec<f32>,
    sf: Vec<f32>,
    sb: Vec<f32>,
    ph: Vec<f32>,
    grp: Vec<f32>,
    wts: Vec<f32>,
    chg: Vec<f32>,
}

fn build_synth_em(spec: &Value) -> SynthEm {
    let n_f = spec["n_frames"].as_u64().unwrap() as usize;
    let n_tok = n_f / 2;
    let beat_times: Vec<f64> = spec["beat_times"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let peak_bin = spec["peak_bin"].as_u64().unwrap() as usize;
    let sec_bin: Option<(usize, f64)> = match &spec["sec_bin"] {
        Value::Null => None,
        Value::Array(a) => Some((a[0].as_u64().unwrap() as usize, a[1].as_f64().unwrap())),
        other => panic!("unexpected sec_bin: {other}"),
    };
    let grp_id = spec["grp_id"].as_u64().unwrap() as usize;
    let wts_id = spec["wts_id"].as_u64().unwrap() as usize;
    let phase_omega_sec = spec["phase_omega_sec"].as_f64().unwrap();
    let downbeat_every = spec["downbeat_every"].as_u64().unwrap() as usize;

    let mut ev = vec![0.0_f32; n_f * 3];
    for f in 0..n_f {
        ev[f * 3] = 0.96;
        ev[f * 3 + 1] = 0.025;
        ev[f * 3 + 2] = 0.015;
    }
    for (bi, &bt) in beat_times.iter().enumerate() {
        let cf = (bt * FRAME_RATE_HZ).round() as isize;
        for df in -1isize..=1 {
            let fi = cf + df;
            if fi >= 0 && (fi as usize) < n_f {
                let u = fi as usize;
                let w = if df == 0 { 1.0_f32 } else { 0.45_f32 };
                if bi % downbeat_every == 0 {
                    ev[u * 3] = 0.04 * w + 0.96 * (1.0 - w);
                    ev[u * 3 + 1] = 0.10 * w + 0.025 * (1.0 - w);
                    ev[u * 3 + 2] = 0.86 * w + 0.015 * (1.0 - w);
                } else {
                    ev[u * 3] = 0.05 * w + 0.96 * (1.0 - w);
                    ev[u * 3 + 1] = 0.85 * w + 0.025 * (1.0 - w);
                    ev[u * 3 + 2] = 0.10 * w + 0.015 * (1.0 - w);
                }
            }
        }
    }

    let mut ibi55 = vec![0.0_f32; n_f * NUM_IBI_BINS_55];
    let mut ibi49 = vec![0.0_f32; n_f * NUM_IBI_BINS];
    for f in 0..n_f {
        let mut s = 0.0_f64;
        for k in 0..NUM_IBI_BINS_55 {
            let mut v = (-0.5 * ((k as f64 - peak_bin as f64) / 1.4).powi(2)).exp();
            if let Some((sb_k, w_s)) = sec_bin {
                v += w_s * (-0.5 * ((k as f64 - sb_k as f64) / 1.6).powi(2)).exp();
            }
            v += 1e-4;
            ibi55[f * NUM_IBI_BINS_55 + k] = v as f32;
            s += v;
        }
        for k in 0..NUM_IBI_BINS_55 {
            ibi55[f * NUM_IBI_BINS_55 + k] /= s as f32;
        }
        let b55 = f * NUM_IBI_BINS_55;
        let b49 = f * NUM_IBI_BINS;
        ibi49[b49..b49 + 48].copy_from_slice(&ibi55[b55..b55 + 48]);
        let tail: f32 = ibi55[b55 + 48..b55 + NUM_IBI_BINS_55].iter().sum();
        ibi49[b49 + 48] = tail;
    }

    let mut sf = vec![0.0_f32; n_f];
    let mut sb = vec![0.0_f32; n_f];
    let mut ph = vec![0.0_f32; n_f * 2];
    for f in 0..n_f {
        let t = f as f64 * FRAME_HOP_SEC;
        let ang = 2.0 * PI * t / phase_omega_sec;
        ph[f * 2] = ang.sin() as f32;
        ph[f * 2 + 1] = ang.cos() as f32;
        sf[f] = (0.15 * ang.sin()) as f32;
        sb[f] = (0.10 + 0.65 * (0.5 - 0.5 * ang.cos()).powi(4)) as f32;
    }
    let mut grp = vec![-2.5_f32; n_tok * NUM_PULSE_GROUPINGS];
    let mut wts = vec![-3.0_f32; n_tok * NUM_WRITTEN_TS];
    for tok in 0..n_tok {
        grp[tok * NUM_PULSE_GROUPINGS + grp_id] = 3.0;
        wts[tok * NUM_WRITTEN_TS + wts_id] = 3.5;
    }
    let chg = vec![0.015_f32; n_tok];
    SynthEm {
        n_f,
        n_tok,
        ev,
        ibi49,
        ibi55,
        sf,
        sb,
        ph,
        grp,
        wts,
        chg,
    }
}

fn parse_grid(v: &Value) -> BeatGridV2 {
    let beats: Vec<f64> = v["beats_sec"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let bpb = v["bpb"].as_u64().unwrap() as usize;
    let dbs: Vec<usize> = (0..beats.len()).step_by(bpb).collect();
    let n_bars = dbs.len().max(1) as i32;
    BeatGridV2::new(
        beats,
        dbs,
        vec![MetreSegment {
            start_bar: 0,
            end_bar: n_bars,
            pulse_grouping_id: v["grp_id"].as_u64().unwrap() as usize,
            written_ts_id: v["wts_id"].as_u64().unwrap() as usize,
            quarters_per_beat: v["qpb"].as_f64().unwrap(),
            runner_up_ts_id: None,
            ts_margin: 1.0,
        }],
        0,
        v["bpm"].as_f64().unwrap(),
        Vec::new(),
        Vec::new(),
        BTreeMap::new(),
    )
}

fn softmax_mat(logits: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mx = logits[base..base + cols]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut s = 0.0_f64;
        for c in 0..cols {
            let e = (logits[base + c] - mx).exp();
            out[base + c] = e;
            s += e;
        }
        for c in 0..cols {
            out[base + c] /= s;
        }
    }
    out
}

fn build_bm_buffers(
    n_b: usize,
    spec: &Value,
    mode: &str,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    if spec.is_null() || mode == "none" {
        return None;
    }
    let bpb = spec["bpb"].as_u64().unwrap() as usize;
    let grp_id = spec["grp_id"].as_u64().unwrap() as usize;
    let wts_id = spec["wts_id"].as_u64().unwrap() as usize;
    let db_hi = spec["db_hi"].as_f64().unwrap();
    let db_lo = spec["db_lo"].as_f64().unwrap();
    let phase_high_bump = spec
        .get("phase_high_bump")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let oct: Vec<f64> = spec["oct_logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();

    let dl: Vec<f64> = (0..n_b)
        .map(|i| if i % bpb == 0 { db_hi } else { db_lo })
        .collect();
    let mut gl = vec![-2.5_f64; n_b * NUM_PULSE_GROUPINGS];
    let mut wl = vec![-2.8_f64; n_b * NUM_WRITTEN_TS];
    let mut ol = vec![0.0_f64; n_b * 3];
    let mut pl = vec![-2.0_f64; n_b * NUM_PHASE_CLASSES];
    for i in 0..n_b {
        gl[i * NUM_PULSE_GROUPINGS + grp_id] = 3.2;
        wl[i * NUM_WRITTEN_TS + wts_id] = 3.4;
        ol[i * 3..i * 3 + 3].copy_from_slice(&oct);
        pl[i * NUM_PHASE_CLASSES + (i % bpb.clamp(1, NUM_PHASE_CLASSES))] = 2.6;
        if bpb >= 4 && (i % NUM_PHASE_CLASSES) >= 4 && phase_high_bump {
            pl[i * NUM_PHASE_CLASSES + (i % NUM_PHASE_CLASSES).min(7)] += 0.35;
        }
    }

    if mode == "logits" {
        Some((dl, gl, wl, ol, pl))
    } else {
        Some((
            dl.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
            softmax_mat(&gl, n_b, NUM_PULSE_GROUPINGS),
            softmax_mat(&wl, n_b, NUM_WRITTEN_TS),
            softmax_mat(&ol, n_b, 3),
            softmax_mat(&pl, n_b, NUM_PHASE_CLASSES),
        ))
    }
}

fn make_bm_view<'a>(
    mode: &str,
    n_b: usize,
    bufs: Option<&'a (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>,
) -> Option<BeatMetrePredsView<'a>> {
    bufs.map(|(d0, d1, d2, d3, d4)| {
        if mode == "logits" {
            BeatMetrePredsView {
                n_beats: n_b,
                downbeat_logits: Some(d0.as_slice()),
                downbeat_probs: None,
                grouping_logits: Some((d1.as_slice(), NUM_PULSE_GROUPINGS)),
                grouping_probs: None,
                written_ts_logits: Some((d2.as_slice(), NUM_WRITTEN_TS)),
                written_ts_probs: None,
                octave_logits: Some((d3.as_slice(), 3)),
                octave_probs: None,
                phase_logits: Some((d4.as_slice(), NUM_PHASE_CLASSES)),
                phase_probs: None,
            }
        } else {
            BeatMetrePredsView {
                n_beats: n_b,
                downbeat_logits: None,
                downbeat_probs: Some(d0.as_slice()),
                grouping_logits: None,
                grouping_probs: Some((d1.as_slice(), NUM_PULSE_GROUPINGS)),
                written_ts_logits: None,
                written_ts_probs: Some((d2.as_slice(), NUM_WRITTEN_TS)),
                octave_logits: None,
                octave_probs: Some((d3.as_slice(), 3)),
                phase_logits: None,
                phase_probs: Some((d4.as_slice(), NUM_PHASE_CLASSES)),
            }
        }
    })
}

fn assert_vec_close(actual: &[f32], expected: &Value, tol: f64, label: &str) {
    let exp_arr = expected.as_array().unwrap();
    assert_eq!(actual.len(), exp_arr.len(), "{label} length mismatch");
    for (i, (&a, ev)) in actual.iter().zip(exp_arr.iter()).enumerate() {
        let e = ev.as_f64().unwrap();
        let err = (a as f64 - e).abs();
        assert!(
            err <= tol,
            "{label}[{i}]: actual={a:.8e} expected={e:.8e} err={err:.3e} tol={tol:.3e}"
        );
    }
}

#[test]
fn golden_level_selector_synth_scenarios() {
    let doc: Value = serde_json::from_str(include_str!(
        "fixtures/level_selector_golden_synth.json"
    ))
    .expect("parse level_selector_golden_synth.json");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(cases.len() >= 5);

    let cfg = ReconcilerConfig {
        duration_normalize: true,
        phase_weight: 1.0,
        missed_beat_weight: 0.0,
        anchor_tempo: false,
        ..ReconcilerConfig::default()
    };

    let mut saw_dedup = false;
    let mut saw_win_0 = false;
    let mut saw_win_1 = false;
    let mut saw_no_bm = false;

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let notes: Vec<NoteEvent> = case["notes"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let a = row.as_array().unwrap();
                NoteEvent {
                    onset_sec: a[0].as_f64().unwrap(),
                    offset_sec: a[1].as_f64().unwrap(),
                    pitch: a[2].as_i64().unwrap() as i32,
                    velocity: a[3].as_i64().unwrap() as i32,
                    note_id: format!("n{i}"),
                }
            })
            .collect();
        let pedals: Vec<PedalInterval> = case["pedals"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let a = row.as_array().unwrap();
                PedalInterval {
                    onset_sec: a[0].as_f64().unwrap(),
                    offset_sec: a[1].as_f64().unwrap(),
                    value: a[2].as_f64().unwrap(),
                }
            })
            .collect();

        let em = build_synth_em(&case["emission_spec"]);
        let use_ibi55 = case["emission_spec"]["use_ibi55"].as_bool().unwrap();
        let ibi55_opt = if use_ibi55 {
            Some(em.ibi55.as_slice())
        } else {
            None
        };
        let view = EmissionsView {
            event_probs: &em.ev,
            ibi_probs: &em.ibi49,
            subframe: &em.sf,
            grouping_logits: &em.grp,
            written_ts_logits: &em.wts,
            ts_change_probs: &em.chg,
            phase_sc: Some(&em.ph),
            subbeat_probs: Some(&em.sb),
            n_frames: em.n_f,
            n_tok: em.n_tok,
            n_wts_tok: em.n_tok,
            n_wts_classes: NUM_WRITTEN_TS,
        };

        let g_p = parse_grid(&case["primary_grid"]);
        let g_d = parse_grid(&case["dn_true_grid"]);
        let bm_mode = case["bm_mode"].as_str().unwrap();
        let bmp_buf = build_bm_buffers(g_p.beats_sec.len(), &case["bm_primary_spec"], bm_mode);
        let bmd_buf = build_bm_buffers(g_d.beats_sec.len(), &case["bm_dn_true_spec"], bm_mode);
        let bmp = make_bm_view(bm_mode, g_p.beats_sec.len(), bmp_buf.as_ref());
        let bmd = make_bm_view(bm_mode, g_d.beats_sec.len(), bmd_buf.as_ref());

        let exp = &case["expected"];

        // 1. Pre-ambiguity & dedup checks
        let amb = compute_pre_ambiguity(&g_p, &view, ibi55_opt);
        let exp_amb = exp["pre_ambiguity"].as_f64().unwrap();
        assert!(
            (amb - exp_amb).abs() <= 1e-6,
            "{name} pre_ambiguity: got={amb} exp={exp_amb}"
        );
        let dedup = grids_near_identical(&g_p, &g_d);
        assert_eq!(dedup, exp["dedup_same"].as_bool().unwrap(), "{name} dedup_same");

        // 2. End-to-end select_best_level_candidate
        let cands = [
            LevelCandidateInput {
                grid: &g_p,
                bm_preds: bmp.as_ref(),
                is_primary: true,
                is_dn_true: dedup,
            },
            LevelCandidateInput {
                grid: &g_d,
                bm_preds: bmd.as_ref(),
                is_primary: false,
                is_dn_true: true,
            },
        ];
        let dec = select_best_level_candidate(
            &notes, &pedals, &view, ibi55_opt, &cands, 0, &cfg,
        )
        .unwrap();

        assert_eq!(dec.dedup_same, exp["dedup_same"].as_bool().unwrap(), "{name} dec.dedup_same");
        assert_eq!(dec.winner_idx, exp["winner_idx"].as_u64().unwrap() as usize, "{name} winner_idx");
        assert!(
            (dec.score_primary - exp["score_primary"].as_f64().unwrap()).abs() <= 1e-5,
            "{name} score_primary: got={} exp={}",
            dec.score_primary,
            exp["score_primary"]
        );
        assert!(
            (dec.score_best_alt - exp["score_dn_true"].as_f64().unwrap()).abs() <= 1e-5,
            "{name} score_best_alt: got={} exp={}",
            dec.score_best_alt,
            exp["score_dn_true"]
        );
        assert!(
            (dec.score_diff - exp["score_diff"].as_f64().unwrap()).abs() <= 1e-5,
            "{name} score_diff: got={} exp={}",
            dec.score_diff,
            exp["score_diff"]
        );

        assert_vec_close(&dec.base_features[0], &exp["base_primary_48"], 1e-5, &format!("{name}.base_p"));
        assert_vec_close(&dec.base_features[1], &exp["base_dn_true_48"], 1e-5, &format!("{name}.base_d"));
        assert_vec_close(
            &dec.model_inputs[0],
            &exp["model_input_primary_48"],
            1e-5,
            &format!("{name}.inp_p"),
        );
        assert_vec_close(
            &dec.model_inputs[1],
            &exp["model_input_dn_true_48"],
            1e-5,
            &format!("{name}.inp_d"),
        );

        // 3. Direct component extractor consistency checks
        let ibis_p: Vec<f64> = g_p.beats_sec.windows(2).map(|w| w[1] - w[0]).collect();
        let prim_ibi = median_f64(&ibis_p).unwrap();
        let dp_p = extract_dp_features_16(
            &g_p,
            &view,
            ibi55_opt,
            prim_ibi,
            g_p.beats_sec.len(),
            true,
            dec.dedup_same,
            &cfg,
        )
        .unwrap();
        let sym_cache = prepare_symbolic_cache(&notes, &pedals);
        let sym_p = extract_symbolic_features_18(&g_p.beats_sec, &sym_cache);
        let bm_p = extract_bm_features_14(&g_p, bmp.as_ref());
        assert_eq!(&dp_p, &dec.base_features[0][..16], "{name} dp_p mismatch");
        assert_eq!(&sym_p, &dec.base_features[0][16..34], "{name} sym_p mismatch");
        assert_eq!(&bm_p, &dec.base_features[0][34..48], "{name} bm_p mismatch");
        if bm_mode == "none" {
            saw_no_bm = true;
            assert_eq!(bm_p, [0.0_f32; 14], "{name} absent BM must yield zeros");
            assert_eq!(&dec.base_features[1][34..48], &[0.0_f32; 14]);
        }

        let inp_p_chk = build_delta_plus_ctx_48(&dec.base_features[0], &dec.base_features[0]);
        let inp_d_chk = build_delta_plus_ctx_48(&dec.base_features[0], &dec.base_features[1]);
        assert_eq!(inp_p_chk, dec.model_inputs[0], "{name} inp_p_chk");
        assert_eq!(inp_d_chk, dec.model_inputs[1], "{name} inp_d_chk");
        assert!((score_selector_mlp(&inp_p_chk) - dec.score_primary).abs() < 1e-12);
        assert!((score_selector_mlp(&inp_d_chk) - dec.score_best_alt).abs() < 1e-12);

        if dec.dedup_same {
            saw_dedup = true;
        }
        if dec.winner_idx == 0 {
            saw_win_0 = true;
        } else if dec.winner_idx == 1 {
            saw_win_1 = true;
        }
    }

    assert!(saw_dedup, "suite must cover dedup_same=true");
    assert!(saw_win_0, "suite must cover winner_idx=0");
    assert!(saw_win_1, "suite must cover winner_idx=1");
    assert!(saw_no_bm, "suite must cover absent BeatMetre fallback");
}

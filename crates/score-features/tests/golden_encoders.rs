//! Non-ignored golden-vector regression tests for `score-features` encoders & stitching.
//!
//! All checked-in fixtures under `tests/fixtures/` are 100% deterministic synthetic data.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use score_domain::config::ModelBucketContract;
use score_domain::vocabulary::{
    BM_FEATURE_DIM_V4, M1_INPUT_DIM, M1_INPUT_DIM_V13, M1_INPUT_DIM_V7, M1_LONG_BUCKETS,
    M1_STRIDE, NUM_EVENT_CLASSES, NUM_IBI_BINS, NUM_IBI_BINS_55, NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
};
use score_domain::{NoteEvent, PedalInterval};
use score_features::{
    compute_slow_comb_6, encode_piece_frames_with_dim, extract_beat_sync_features,
    extract_bm_rich_138, extract_event_clusters_window_v14, plan_model1_long_windows,
    stitch_model1_v14_log_55, M1SummaryInput, MatrixF32, Model1WindowOutputs,
};

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser (keeps score-features/Cargo.toml untouched)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn parse(input: &str) -> Self {
        let mut p = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let v = p.parse_value();
        p.skip_ws();
        assert_eq!(p.pos, p.bytes.len(), "trailing bytes after JSON document");
        v
    }

    fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(m) => m.get(key).unwrap_or_else(|| panic!("missing JSON key {key:?}")),
            other => panic!("expected JSON object for key {key:?}, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Json::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_opt_f64(&self) -> Option<f64> {
        match self {
            Json::Null => None,
            Json::Num(n) => Some(*n),
            other => panic!("expected JSON number or null, got {other:?}"),
        }
    }

    fn as_usize(&self) -> usize {
        let n = self.as_f64();
        assert!(n >= 0.0 && n.fract() == 0.0, "expected unsigned int, got {n}");
        n as usize
    }

    fn as_opt_usize(&self) -> Option<usize> {
        match self {
            Json::Null => None,
            _ => Some(self.as_usize()),
        }
    }

    fn as_vec_f64(&self) -> Vec<f64> {
        self.as_arr().iter().map(Json::as_f64).collect()
    }

    fn as_vec_f32(&self) -> Vec<f32> {
        self.as_arr().iter().map(|v| v.as_f64() as f32).collect()
    }

    fn as_vec_usize(&self) -> Vec<usize> {
        self.as_arr().iter().map(Json::as_usize).collect()
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> u8 {
        self.bytes[self.pos]
    }

    fn parse_value(&mut self) -> Json {
        self.skip_ws();
        match self.peek() {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Json::Str(self.parse_str()),
            b't' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"true");
                self.pos += 4;
                Json::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 5], b"false");
                self.pos += 5;
                Json::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"null");
                self.pos += 4;
                Json::Null
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            ch => panic!("unexpected JSON byte {ch:?} at {}", self.pos),
        }
    }

    fn parse_obj(&mut self) -> Json {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == b'}' {
            self.pos += 1;
            return Json::Obj(map);
        }
        loop {
            self.skip_ws();
            let k = self.parse_str();
            self.skip_ws();
            assert_eq!(self.peek(), b':');
            self.pos += 1;
            let v = self.parse_value();
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                ch => panic!("expected ',' or '}}' in object, got {ch:?}"),
            }
        }
        Json::Obj(map)
    }

    fn parse_arr(&mut self) -> Json {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == b']' {
            self.pos += 1;
            return Json::Arr(arr);
        }
        loop {
            arr.push(self.parse_value());
            self.skip_ws();
            match self.peek() {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                ch => panic!("expected ',' or ']' in array, got {ch:?}"),
            }
        }
        Json::Arr(arr)
    }

    fn parse_str(&mut self) -> String {
        assert_eq!(self.peek(), b'"');
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return out,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => panic!("unsupported escape \\{} in test JSON", other as char),
                    }
                }
                other => out.push(other as char),
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_num(&mut self) -> Json {
        let start = self.pos;
        if self.peek() == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        Json::Num(s.parse::<f64>().unwrap_or_else(|_| panic!("bad number {s:?}")))
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_notes(j: &Json) -> Vec<NoteEvent> {
    j.as_arr()
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let a = row.as_arr();
            NoteEvent {
                onset_sec: a[0].as_f64(),
                offset_sec: a[1].as_f64(),
                pitch: a[2].as_f64() as i32,
                velocity: a[3].as_f64() as i32,
                note_id: format!("n{i}"),
            }
        })
        .collect()
}

fn parse_pedals(j: &Json) -> Vec<PedalInterval> {
    j.as_arr()
        .iter()
        .map(|row| {
            let a = row.as_arr();
            PedalInterval {
                onset_sec: a[0].as_f64(),
                offset_sec: a[1].as_f64(),
                value: a[2].as_f64(),
            }
        })
        .collect()
}

fn assert_close_f64(actual: f64, expected: f64, abs_tol: f64, rel_tol: f64, label: &str) {
    let err = (actual - expected).abs();
    let tol = abs_tol.max(rel_tol * expected.abs());
    assert!(
        err <= tol,
        "{label}: actual={actual:.9e} expected={expected:.9e} err={err:.3e} tol={tol:.3e}"
    );
}

fn assert_no_neg_zero_and_finite(vals: &[f32], label: &str) {
    for (i, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{label}[{i}] is non-finite: {v}");
        assert!(
            !(v == 0.0 && v.is_sign_negative()),
            "{label}[{i}] is -0.0"
        );
    }
}

fn check_group_stats(mat: &MatrixF32, st: &Json, label: &str) {
    let c0 = st.get("c0").as_usize();
    let c1 = st.get("c1").as_usize();
    let mut sum = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut nz = 0usize;
    for r in 0..mat.rows {
        for &v in &mat.row(r)[c0..c1] {
            let fv = v as f64;
            sum += fv;
            abs_sum += fv.abs();
            sq_sum += fv * fv;
            max_v = max_v.max(fv);
            min_v = min_v.min(fv);
            if fv != 0.0 {
                nz += 1;
            }
        }
    }
    let tag = format!("{label}[{c0}..{c1}]");
    assert_eq!(nz, st.get("nonzero").as_usize(), "{tag} nonzero count mismatch");
    assert_close_f64(sum, st.get("sum").as_f64(), 1e-4, 1e-5, &format!("{tag}.sum"));
    assert_close_f64(
        abs_sum,
        st.get("abs_sum").as_f64(),
        1e-4,
        1e-5,
        &format!("{tag}.abs_sum"),
    );
    assert_close_f64(
        sq_sum.sqrt(),
        st.get("l2").as_f64(),
        1e-4,
        1e-5,
        &format!("{tag}.l2"),
    );
    assert_close_f64(max_v, st.get("max").as_f64(), 1e-5, 1e-5, &format!("{tag}.max"));
    assert_close_f64(min_v, st.get("min").as_f64(), 1e-5, 1e-5, &format!("{tag}.min"));
}

fn small_buckets() -> Vec<ModelBucketContract> {
    [("XS", 64usize, 12usize), ("S", 128, 24), ("M", 256, 48), ("L", 512, 96)]
        .into_iter()
        .map(|(name, wf, me)| ModelBucketContract {
            name: name.to_string(),
            window_frames: wf,
            max_events: me,
            hop_frames: wf / 2,
            contract_key: format!("model1_long_beat_tracker:{name}"),
        })
        .collect()
}

fn canonical_buckets() -> Vec<ModelBucketContract> {
    M1_LONG_BUCKETS
        .into_iter()
        .map(|(name, wf, me)| ModelBucketContract {
            name: name.to_string(),
            window_frames: wf,
            max_events: me,
            hop_frames: wf / 2,
            contract_key: format!("model1_long_beat_tracker:{name}"),
        })
        .collect()
}

fn synth_stitch_inputs(
    w_count: usize,
    window_frames: usize,
) -> (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
) {
    let tok_win = window_frames / M1_STRIDE;
    let mut ev = vec![0.0_f32; w_count * window_frames * NUM_EVENT_CLASSES];
    let mut ibi = vec![0.0_f32; w_count * window_frames * NUM_IBI_BINS_55];
    let mut ph = vec![0.0_f32; w_count * window_frames * 2];
    let mut sf = vec![0.0_f32; w_count * window_frames];
    let mut sb = vec![0.0_f32; w_count * window_frames];
    let mut grp = vec![0.0_f32; w_count * tok_win * NUM_PULSE_GROUPINGS];
    let mut wts = vec![0.0_f32; w_count * tok_win * NUM_WRITTEN_TS];
    let mut chg = vec![0.0_f32; w_count * tok_win];

    for w in 0..w_count {
        let wf = w as f64;
        for f in 0..window_frames {
            let ff = f as f64;
            for c in 0..NUM_EVENT_CLASSES {
                ev[(w * window_frames + f) * NUM_EVENT_CLASSES + c] =
                    (1.5 * ((ff * 0.13 + wf * 0.7 + c as f64 * 1.1).sin())
                        + if c == 0 { 0.8 } else { -0.2 }) as f32;
            }
            for k in 0..NUM_IBI_BINS_55 {
                let ctr = 24.0
                    + 6.0 * (ff * 0.04 + wf * 0.5).sin()
                    + if w == w_count - 1 {
                        26.0 * ((k >= 48) as i32 as f64) * 0.04
                    } else {
                        0.0
                    };
                ibi[(w * window_frames + f) * NUM_IBI_BINS_55 + k] =
                    (-0.18 * (k as f64 - ctr).powi(2) + 0.15 * ((k as f64 * 0.37 + wf).cos()))
                        as f32;
            }
            ph[(w * window_frames + f) * 2] = (ff * 0.21 + wf * 0.4).sin() as f32;
            ph[(w * window_frames + f) * 2 + 1] = (ff * 0.21 + wf * 0.4).cos() as f32;
            sf[w * window_frames + f] = (0.4 * (ff * 0.17 - wf * 0.3).sin()) as f32;
            sb[w * window_frames + f] = (2.0 * (ff * 0.29 + wf * 0.6).sin()) as f32;
        }
        for t in 0..tok_win {
            let tf = t as f64;
            for c in 0..NUM_PULSE_GROUPINGS {
                grp[(w * tok_win + t) * NUM_PULSE_GROUPINGS + c] =
                    (1.8 * (tf * 0.19 + wf * 0.5 + c as f64 * 0.8).sin()) as f32;
            }
            for c in 0..NUM_WRITTEN_TS {
                wts[(w * tok_win + t) * NUM_WRITTEN_TS + c] =
                    (1.6 * (tf * 0.11 - wf * 0.4 + c as f64 * 0.6).cos()) as f32;
            }
            chg[w * tok_win + t] = (2.2 * (tf * 0.23 + wf * 0.9).sin() - 0.5) as f32;
        }
    }
    (ev, ibi, ph, sf, sb, grp, wts, chg)
}

// ---------------------------------------------------------------------------
// Golden tests
// ---------------------------------------------------------------------------

#[test]
fn golden_m1_frames_272_284_290_and_slow_comb_6() {
    let doc = Json::parse(include_str!("fixtures/m1_frames_golden_synth.json"));
    let cases = doc.get("cases").as_arr();
    assert!(cases.len() >= 3);

    for case in cases {
        let name = case.get("name").as_str();
        let notes = parse_notes(case.get("notes"));
        let pedals = parse_pedals(case.get("pedals"));
        let offset_sem = case.get("offset_semantics").as_f64();
        let has_ped = case.get("has_pedal_channel").as_bool();
        let total_dur = case.get("total_duration_sec").as_opt_f64();
        let exp = case.get("expected");

        let x272 =
            encode_piece_frames_with_dim(&notes, &pedals, offset_sem, has_ped, total_dur, M1_INPUT_DIM)
                .unwrap();
        let x284 = encode_piece_frames_with_dim(
            &notes,
            &pedals,
            offset_sem,
            has_ped,
            total_dur,
            M1_INPUT_DIM_V7,
        )
        .unwrap();
        let x290 = encode_piece_frames_with_dim(
            &notes,
            &pedals,
            offset_sem,
            has_ped,
            total_dur,
            M1_INPUT_DIM_V13,
        )
        .unwrap();
        let c6 = compute_slow_comb_6(&x284).unwrap();

        assert_eq!(x290.rows, exp.get("rows").as_usize(), "{name} rows");
        assert_eq!(x290.cols, exp.get("cols").as_usize(), "{name} cols");
        assert_no_neg_zero_and_finite(&x290.data, name);

        // Explicit bit-exact prefix invariance: 272 ⊂ 284 ⊂ 290 and ch 284..290 == compute_slow_comb_6(&x284)
        for f in 0..x290.rows {
            for c in 0..M1_INPUT_DIM {
                assert_eq!(
                    x284.get(f, c).to_bits(),
                    x272.get(f, c).to_bits(),
                    "{name} 272/284 mismatch at ({f}, {c})"
                );
            }
            for c in 0..M1_INPUT_DIM_V7 {
                assert_eq!(
                    x290.get(f, c).to_bits(),
                    x284.get(f, c).to_bits(),
                    "{name} 284/290 mismatch at ({f}, {c})"
                );
            }
            for k in 0..6 {
                assert_eq!(
                    x290.get(f, M1_INPUT_DIM_V7 + k).to_bits(),
                    c6.get(f, k).to_bits(),
                    "{name} slow_comb_6 mismatch at ({f}, {k})"
                );
            }
        }

        // Per-group numeric digest checks
        for st in exp.get("group_stats").as_arr() {
            check_group_stats(&x290, st, name);
        }

        // Slow-comb sampled rows and peak channel (slow_pulse_progression has 3.00s pulse -> lag 149, k=2)
        for item in exp.get("slow_comb_samples").as_arr() {
            let f = item.get("f").as_usize();
            let vals = item.get("v").as_vec_f64();
            for (k, &ev) in vals.iter().enumerate() {
                assert_close_f64(
                    x290.get(f, 284 + k) as f64,
                    ev,
                    1e-5,
                    1e-5,
                    &format!("{name}.ch284[{f},{k}]"),
                );
            }
        }
        let mut peak_ch = 0usize;
        let mut peak_mean = f64::NEG_INFINITY;
        for k in 0..6 {
            let m: f64 =
                (0..c6.rows).map(|f| c6.get(f, k) as f64).sum::<f64>() / (c6.rows as f64);
            if m > peak_mean {
                peak_mean = m;
                peak_ch = k;
            }
        }
        assert_eq!(
            peak_ch,
            exp.get("slow_comb_peak_ch").as_usize(),
            "{name} slow_comb_peak_ch"
        );
        assert_close_f64(
            peak_mean,
            exp.get("slow_comb_peak_mean").as_f64(),
            1e-5,
            1e-5,
            &format!("{name}.slow_comb_peak_mean"),
        );
        if name == "slow_pulse_progression" {
            assert_eq!(peak_ch, 2, "3.0s pulse must peak at slow-comb lag 149 (idx 2, ch 286)");
        }

        // Sparse representative cells across all channel groups
        for cell in exp.get("sparse_cells").as_arr() {
            let a = cell.as_arr();
            let f = a[0].as_usize();
            let c = a[1].as_usize();
            let ev = a[2].as_f64();
            assert_close_f64(
                x290.get(f, c) as f64,
                ev,
                1e-5,
                1e-5,
                &format!("{name}.cell[{f},{c}]"),
            );
        }
    }
}

#[test]
fn golden_m1_event_clusters_window_v14() {
    let doc = Json::parse(include_str!("fixtures/m1_events_golden_synth.json"));
    let cases = doc.get("cases").as_arr();
    assert!(cases.len() >= 2);
    let mut saw_overflow = false;

    for case in cases {
        let name = case.get("name").as_str();
        let notes = parse_notes(case.get("notes"));
        let pedals = parse_pedals(case.get("pedals"));
        let local_start = case.get("local_start_sec").as_f64();
        let valid_frames = case.get("valid_frames").as_usize();
        let max_events = case.get("max_events").as_usize();
        let gap_sec = case.get("gap_sec").as_f64();
        let exp = case.get("expected");

        let ev = extract_event_clusters_window_v14(
            &notes,
            &pedals,
            local_start,
            valid_frames,
            max_events,
            gap_sec,
        )
        .unwrap();

        assert_no_neg_zero_and_finite(&ev.ev_feats.data, name);
        assert_no_neg_zero_and_finite(&ev.ev_times, name);
        assert_no_neg_zero_and_finite(&ev.ev_mask, name);
        assert_eq!(ev.raw_count, exp.get("raw_count").as_usize(), "{name} raw_count");
        assert_eq!(ev.kept_count, exp.get("kept_count").as_usize(), "{name} kept_count");
        assert_eq!(ev.overflow, exp.get("overflow").as_bool(), "{name} overflow");
        if ev.overflow {
            saw_overflow = true;
        }

        let exp_times = exp.get("ev_times").as_vec_f64();
        let exp_mask = exp.get("ev_mask").as_vec_f64();
        assert_eq!(ev.ev_times.len(), max_events);
        assert_eq!(ev.ev_mask.len(), max_events);
        for i in 0..max_events {
            assert_eq!(ev.ev_mask[i], exp_mask[i] as f32, "{name} ev_mask[{i}]");
            assert_close_f64(
                ev.ev_times[i] as f64,
                exp_times[i],
                1e-5,
                1e-5,
                &format!("{name}.ev_times[{i}]"),
            );
        }

        let kept_rows = exp.get("kept_ev_feats").as_arr();
        assert_eq!(kept_rows.len(), ev.kept_count);
        for (r, row_json) in kept_rows.iter().enumerate() {
            let exp_row = row_json.as_vec_f64();
            assert_eq!(exp_row.len(), 48);
            for c in 0..48 {
                assert_close_f64(
                    ev.ev_feats.get(r, c) as f64,
                    exp_row[c],
                    1e-5,
                    1e-5,
                    &format!("{name}.ev_feats[{r},{c}]"),
                );
            }
        }
        // Padding rows strictly zero
        for r in ev.kept_count..max_events {
            assert!(ev.ev_feats.row(r).iter().all(|&v| v == 0.0));
            assert_eq!(ev.ev_times[r], 0.0);
            assert_eq!(ev.ev_mask[r], 0.0);
        }
        // Kept timestamps monotonically non-decreasing
        for i in 1..ev.kept_count {
            assert!(ev.ev_times[i] >= ev.ev_times[i - 1], "{name} non-monotonic ev_times");
        }
    }
    assert!(saw_overflow, "fixture must exercise overflow salience capping");
}

#[test]
fn golden_bm_rich_138_permutation_boundary_and_golden() {
    let doc = Json::parse(include_str!("fixtures/bm_rich_138_golden_synth.json"));
    let cases = doc.get("cases").as_arr();
    assert!(cases.len() >= 2);

    for case in cases {
        let name = case.get("name").as_str();
        let notes = parse_notes(case.get("notes"));
        let pedals = parse_pedals(case.get("pedals"));
        let beats = case.get("beats_sec").as_vec_f64();
        let has_m1 = case.get("has_m1").as_bool();
        let start_beat_index = case.get("start_beat_index").as_usize();
        let total_piece_beats = case.get("total_piece_beats").as_opt_usize();
        let exp_mat = case.get("expected_138").as_arr();

        let (ev_p, grp_lg, wts_lg, sb_p, ibi_p, ts_chg);
        let m1_n_f = case.get("m1_n_frames").as_usize();
        let m1_n_tok = m1_n_f / M1_STRIDE;
        let m1_origin = case.get("m1_origin_sec").as_f64();

        let m1_opt = if has_m1 {
            let mut ep = vec![0.0_f32; m1_n_f * NUM_EVENT_CLASSES];
            for f in 0..m1_n_f {
                let p_db =
                    0.05 + 0.75 * (0.5 + 0.5 * (2.0 * PI * f as f64 / 100.0).cos()).powi(6);
                let p_b = 0.05
                    + 0.65
                        * (0.5 + 0.5 * (2.0 * PI * f as f64 / 25.0).cos()).powi(4)
                        * (1.0 - p_db);
                let p_n = (1.0 - p_db - p_b).max(0.01);
                let s = p_db + p_b + p_n;
                ep[f * 3] = (p_n / s) as f32;
                ep[f * 3 + 1] = (p_b / s) as f32;
                ep[f * 3 + 2] = (p_db / s) as f32;
            }
            let mut gl = vec![-2.0_f32; m1_n_tok * NUM_PULSE_GROUPINGS];
            let mut wl = vec![-2.5_f32; m1_n_tok * NUM_WRITTEN_TS];
            let mut tc = vec![0.0_f32; m1_n_tok];
            for t in 0..m1_n_tok {
                gl[t * NUM_PULSE_GROUPINGS + if t < m1_n_tok / 2 { 2 } else { 1 }] = 3.0;
                gl[t * NUM_PULSE_GROUPINGS + 3] = 0.5 * (t as f64 * 0.07).sin() as f32;
                wl[t * NUM_WRITTEN_TS + if t < m1_n_tok / 2 { 0 } else { 1 }] = 3.2;
                wl[t * NUM_WRITTEN_TS + 2] = 0.4 * (t as f64 * 0.05).cos() as f32;
                tc[t] = (0.04 + 0.80 * (-(((t as f64 - 140.0) / 3.0).powi(2))).exp()) as f32;
            }
            let mut sbp = vec![0.0_f32; m1_n_f];
            let mut ibp = vec![0.0_f32; m1_n_f * NUM_IBI_BINS];
            for f in 0..m1_n_f {
                sbp[f] =
                    (0.15 + 0.70 * (0.5 + 0.5 * (2.0 * PI * f as f64 / 12.5).cos()).powi(2)) as f32;
                let ctr = 20.0 + 3.0 * (f as f64 / 180.0).sin();
                let mut s = 0.0_f64;
                for k in 0..NUM_IBI_BINS {
                    let v = (-0.5 * ((k as f64 - ctr) / 2.2).powi(2)).exp();
                    ibp[f * NUM_IBI_BINS + k] = v as f32;
                    s += v;
                }
                for k in 0..NUM_IBI_BINS {
                    ibp[f * NUM_IBI_BINS + k] /= s as f32;
                }
            }
            ev_p = ep;
            grp_lg = gl;
            wts_lg = wl;
            sb_p = sbp;
            ibi_p = ibp;
            ts_chg = tc;
            Some(M1SummaryInput {
                event_probs: Some((&ev_p, m1_n_f, NUM_EVENT_CLASSES)),
                grouping_logits: Some((&grp_lg, m1_n_tok, NUM_PULSE_GROUPINGS)),
                written_ts_logits: Some((&wts_lg, m1_n_tok, NUM_WRITTEN_TS)),
                subbeat_probs: Some(&sb_p),
                ibi_probs: Some((&ibi_p, m1_n_f, NUM_IBI_BINS)),
                ts_change_probs: Some(&ts_chg),
                timeline_origin_sec: m1_origin,
            })
        } else {
            None
        };

        let xbm96 = extract_beat_sync_features(
            &notes,
            &pedals,
            &beats,
            m1_opt.as_ref(),
            BM_FEATURE_DIM_V4,
            start_beat_index,
        )
        .unwrap();
        let out = extract_bm_rich_138(
            &notes,
            &pedals,
            &beats,
            m1_opt.as_ref(),
            start_beat_index,
            total_piece_beats,
        )
        .unwrap();

        assert_eq!(out.rows, beats.len());
        assert_eq!(out.cols, 138);
        assert_no_neg_zero_and_finite(&out.data, name);

        // Explicit permutation verification: [0:32, 48:90, rich(42), 32:48, 90:96]
        let tot = total_piece_beats
            .unwrap_or(start_beat_index + beats.len())
            .max(start_beat_index + beats.len());
        let denom = tot.saturating_sub(1).max(1) as f64;
        let last_idx = tot.saturating_sub(1) as f64;
        for i in 0..out.rows {
            for c in 0..32 {
                assert_eq!(
                    out.get(i, c).to_bits(),
                    xbm96.get(i, c).to_bits(),
                    "{name} perm [0:32] mismatch at ({i},{c})"
                );
            }
            for c in 0..42 {
                assert_eq!(
                    out.get(i, 32 + c).to_bits(),
                    xbm96.get(i, 48 + c).to_bits(),
                    "{name} perm [48:90]->[32:74] mismatch at ({i},{c})"
                );
            }
            if has_m1 {
                for c in 0..16 {
                    assert_eq!(
                        out.get(i, 116 + c).to_bits(),
                        xbm96.get(i, 32 + c).to_bits(),
                        "{name} perm [32:48]->[116:132] mismatch at ({i},{c})"
                    );
                }
                for c in 0..6 {
                    assert_eq!(
                        out.get(i, 132 + c).to_bits(),
                        xbm96.get(i, 90 + c).to_bits(),
                        "{name} perm [90:96]->[132:138] mismatch at ({i},{c})"
                    );
                }
            } else {
                for c in 116..138 {
                    assert_eq!(out.get(i, c), 0.0, "{name} no_m1 col {c} must be 0");
                }
            }

            // Explicit global boundary channels ch 112..116 (total_piece_beats)
            let g = (start_beat_index + i) as f64;
            assert_eq!(
                out.get(i, 112),
                if start_beat_index + i == 0 { 1.0 } else { 0.0 },
                "{name} ch112 at beat {i}"
            );
            assert_eq!(
                out.get(i, 113),
                if start_beat_index + i + 1 == tot { 1.0 } else { 0.0 },
                "{name} ch113 at beat {i}"
            );
            assert_close_f64(
                out.get(i, 114) as f64,
                (-((last_idx - g) / 4.0)).exp(),
                1e-6,
                1e-6,
                &format!("{name}.ch114[{i}]"),
            );
            assert_close_f64(
                out.get(i, 115) as f64,
                g / denom,
                1e-6,
                1e-6,
                &format!("{name}.ch115[{i}]"),
            );
        }

        // Full golden matrix check
        assert_eq!(exp_mat.len(), out.rows);
        for (i, row_json) in exp_mat.iter().enumerate() {
            let exp_row = row_json.as_vec_f64();
            assert_eq!(exp_row.len(), 138);
            for c in 0..138 {
                assert_close_f64(
                    out.get(i, c) as f64,
                    exp_row[c],
                    1e-5,
                    1e-5,
                    &format!("{name}.out[{i},{c}]"),
                );
            }
        }
    }
}

#[test]
fn golden_plan_model1_long_windows() {
    let doc = Json::parse(include_str!("fixtures/m1_long_stitch_golden_synth.json"));
    let plan_cases = doc.get("plan_cases").as_arr();
    assert!(plan_cases.len() >= 6);
    let sbuck = small_buckets();
    let cbuck = canonical_buckets();

    for case in plan_cases {
        let name = case.get("name").as_str();
        let use_canon = case.get("use_canonical_buckets").as_bool();
        let n_frames = case.get("n_frames").as_usize();
        let notes = parse_notes(case.get("notes"));
        let exp = case.get("expected");
        let x = MatrixF32::zeros(n_frames, M1_INPUT_DIM_V13);
        let buckets = if use_canon { &cbuck } else { &sbuck };

        let plan = plan_model1_long_windows(&x, &notes, &[], buckets, 0.030).unwrap();
        assert_eq!(plan.bucket_label, exp.get("bucket_label").as_str(), "{name} bucket_label");
        assert_eq!(plan.contract_key, exp.get("contract_key").as_str(), "{name} contract_key");
        assert_eq!(plan.window_frames, exp.get("window_frames").as_usize(), "{name} window_frames");
        assert_eq!(plan.max_events, exp.get("max_events").as_usize(), "{name} max_events");
        assert_eq!(plan.total_frames, exp.get("total_frames").as_usize(), "{name} total_frames");
        assert_eq!(plan.total_tokens, exp.get("total_tokens").as_usize(), "{name} total_tokens");
        assert_eq!(plan.raw_clusters, exp.get("raw_clusters").as_usize(), "{name} raw_clusters");
        assert_eq!(plan.fallback_used, exp.get("fallback_used").as_bool(), "{name} fallback_used");
        assert_eq!(plan.starts, exp.get("starts").as_vec_usize(), "{name} starts");

        let exp_batches = exp.get("batches").as_arr();
        assert_eq!(plan.batches.len(), exp_batches.len(), "{name} batch count");
        for (bi, (b, eb)) in plan.batches.iter().zip(exp_batches.iter()).enumerate() {
            assert_eq!(b.starts, eb.get("starts").as_vec_usize(), "{name}.b{bi} starts");
            assert_eq!(b.real_n, eb.get("real_n").as_usize(), "{name}.b{bi} real_n");
            assert_eq!(b.pad_b, eb.get("pad_b").as_usize(), "{name}.b{bi} pad_b");
            let vm_cnt = b.valid_mask.iter().filter(|&&v| v > 0.5).count();
            assert_eq!(vm_cnt, eb.get("valid_frames").as_usize(), "{name}.b{bi} valid_frames");
            let em = b.ev_mask.as_ref().unwrap();
            let et = b.ev_times.as_ref().unwrap();
            let active_ev = em.iter().filter(|&&v| v > 0.5).count();
            assert_eq!(active_ev, eb.get("active_events").as_usize(), "{name}.b{bi} active_events");
            let sum_et: f64 = et
                .iter()
                .zip(em.iter())
                .filter(|(_, &m)| m > 0.5)
                .map(|(&t, _)| t as f64)
                .sum();
            assert_close_f64(
                sum_et,
                eb.get("sum_ev_times").as_f64(),
                1e-4,
                1e-5,
                &format!("{name}.b{bi}.sum_ev_times"),
            );
        }
    }
}

#[test]
fn golden_stitch_model1_v14_log_55() {
    let doc = Json::parse(include_str!("fixtures/m1_long_stitch_golden_synth.json"));
    let stitch_cases = doc.get("stitch_cases").as_arr();
    assert!(stitch_cases.len() >= 2);

    for case in stitch_cases {
        let name = case.get("name").as_str();
        let total_frames = case.get("total_frames").as_usize();
        let window_frames = case.get("window_frames").as_usize();
        let starts = case.get("starts").as_vec_usize();
        let event_temp = case.get("event_temp").as_f64();
        let event_bias = match case.get("event_bias") {
            Json::Null => None,
            arr => {
                let v = arr.as_vec_f64();
                Some([v[0], v[1], v[2]])
            }
        };
        let has_subbeat = case.get("has_subbeat").as_bool();
        let exp = case.get("expected");

        let (ev, ibi, ph, sf, sb, grp, wts, chg) = synth_stitch_inputs(starts.len(), window_frames);
        let outputs = Model1WindowOutputs {
            event_logits: &ev,
            ibi_logits: &ibi,
            phase_sc: &ph,
            subframe: &sf,
            subbeat_logits: if has_subbeat { Some(&sb) } else { None },
            grouping_logits: &grp,
            written_ts_logits: &wts,
            ts_change_logits: &chg,
        };
        let st = stitch_model1_v14_log_55(
            total_frames,
            window_frames,
            &starts,
            &outputs,
            event_temp,
            event_bias,
        )
        .unwrap();

        assert_eq!(st.total_frames, exp.get("total_frames").as_usize());
        assert_eq!(st.total_tokens, exp.get("total_tokens").as_usize());
        assert_no_neg_zero_and_finite(&st.event_logits.data, name);
        assert_no_neg_zero_and_finite(&st.event_probs.data, name);
        assert_no_neg_zero_and_finite(&st.ibi_probs_55.data, name);
        assert_no_neg_zero_and_finite(&st.ibi_probs.data, name);
        assert_no_neg_zero_and_finite(&st.phase_sc.data, name);
        assert_no_neg_zero_and_finite(&st.subframe, name);
        assert_no_neg_zero_and_finite(&st.subbeat_probs, name);
        assert_no_neg_zero_and_finite(&st.grouping_logits.data, name);
        assert_no_neg_zero_and_finite(&st.written_ts_logits.data, name);
        assert_no_neg_zero_and_finite(&st.ts_change_probs, name);

        if !has_subbeat {
            assert!(st.subbeat_probs.iter().all(|&v| v == 0.0));
        }

        // Probability normalization invariants
        for f in 0..st.total_frames {
            let es: f64 = st.event_probs.row(f).iter().map(|&v| v as f64).sum();
            let s55: f64 = st.ibi_probs_55.row(f).iter().map(|&v| v as f64).sum();
            let s49: f64 = st.ibi_probs.row(f).iter().map(|&v| v as f64).sum();
            assert_close_f64(es, 1.0, 1e-5, 0.0, &format!("{name}.ev_prob_sum[{f}]"));
            assert_close_f64(s55, 1.0, 1e-5, 0.0, &format!("{name}.ibi55_sum[{f}]"));
            assert_close_f64(s49, 1.0, 1e-5, 0.0, &format!("{name}.ibi49_sum[{f}]"));
        }

        // Full matrices for frame-level compact heads
        for (i, row_j) in exp.get("event_logits").as_arr().iter().enumerate() {
            for (c, &ev_v) in row_j.as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.event_logits.get(i, c) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.event_logits[{i},{c}]"),
                );
            }
        }
        for (i, row_j) in exp.get("event_probs").as_arr().iter().enumerate() {
            for (c, &ev_v) in row_j.as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.event_probs.get(i, c) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.event_probs[{i},{c}]"),
                );
            }
        }
        for (i, row_j) in exp.get("phase_sc").as_arr().iter().enumerate() {
            for (c, &ev_v) in row_j.as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.phase_sc.get(i, c) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.phase_sc[{i},{c}]"),
                );
            }
        }
        for (i, &ev_v) in exp.get("subframe").as_vec_f32().iter().enumerate() {
            assert_close_f64(st.subframe[i] as f64, ev_v as f64, 1e-5, 1e-5, &format!("{name}.sf[{i}]"));
        }
        for (i, &ev_v) in exp.get("subbeat_probs").as_vec_f32().iter().enumerate() {
            assert_close_f64(
                st.subbeat_probs[i] as f64,
                ev_v as f64,
                1e-5,
                1e-5,
                &format!("{name}.sb[{i}]"),
            );
        }
        for (t, &ev_v) in exp.get("ts_change_probs").as_vec_f32().iter().enumerate() {
            assert_close_f64(
                st.ts_change_probs[t] as f64,
                ev_v as f64,
                1e-5,
                1e-5,
                &format!("{name}.chg[{t}]"),
            );
        }

        // Digest stats + sampled rows for wider heads
        check_group_stats(&st.ibi_probs_55, exp.get("ibi55_stats"), &format!("{name}.ibi55"));
        check_group_stats(&st.ibi_probs, exp.get("ibi49_stats"), &format!("{name}.ibi49"));
        check_group_stats(&st.grouping_logits, exp.get("grp_stats"), &format!("{name}.grp"));
        check_group_stats(&st.written_ts_logits, exp.get("wts_stats"), &format!("{name}.wts"));

        for item in exp.get("ibi55_samples").as_arr() {
            let f = item.get("f").as_usize();
            for (k, &ev_v) in item.get("v").as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.ibi_probs_55.get(f, k) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.ibi55[{f},{k}]"),
                );
            }
        }
        for item in exp.get("ibi49_samples").as_arr() {
            let f = item.get("f").as_usize();
            for (k, &ev_v) in item.get("v").as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.ibi_probs.get(f, k) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.ibi49[{f},{k}]"),
                );
            }
        }
        for item in exp.get("grp_samples").as_arr() {
            let t = item.get("t").as_usize();
            for (k, &ev_v) in item.get("v").as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.grouping_logits.get(t, k) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.grp[{t},{k}]"),
                );
            }
        }
        for item in exp.get("wts_samples").as_arr() {
            let t = item.get("t").as_usize();
            for (k, &ev_v) in item.get("v").as_vec_f64().iter().enumerate() {
                assert_close_f64(
                    st.written_ts_logits.get(t, k) as f64,
                    ev_v,
                    1e-5,
                    1e-5,
                    &format!("{name}.wts[{t},{k}]"),
                );
            }
        }
    }
}

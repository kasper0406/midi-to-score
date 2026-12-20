//! Native production scoring engine, resumable session orchestration, timeline helpers,
//! and zero-model re-engraving entrypoints.

pub mod metre_evidence;
pub mod session;
pub mod timeline;
pub mod types;

use score_domain::events::{NoteEvent, PedalInterval};
use score_domain::grid::BeatGridV2;
use score_domain::locks::UserOverrideLock;
use score_domain::score::Score;
use score_domain::{RuntimeConfig, ScoreError, ScoreResult};
use score_engraving::{engrave_score_to_musicxml_bytes, GridInput, LayoutMetadata};
pub use score_engraving::{
    get_simplify_config, ClefSegment, EngravedMusicXmlOutput, EngravingOptions,
    EngravingPipelineMetadata, MeasureMapEntry, OttavaConfig, RepeatConfig, RepeatMapPayload,
    RolledChordConfig, SimplifyConfig,
};
pub use score_rhythm::{BeatLevelConfidence, CandidateRerankDiagnostic};

pub use metre_evidence::{
    metre_evidence, MetreClassProbability, MetreEvidence, METRE_EVIDENCE_SCHEMA_VERSION,
};
pub use session::{parsimony_window_count, Session};
pub use timeline::{
    restore_score_timestamps_native, shift_events_by_origin, shift_repeat_map_timestamps,
};
pub use types::{
    ottava_config_from_runtime, BeatMetreOutputsOwned, M1EmissionsOwned, ModelKind, ModelOutputs,
    ModelRequest, NextAction, PipelineResult, RequestId, ScoreMetadata, SessionConfig, SessionMode,
};

/// Serialize the authoritative default [`RuntimeConfig`] v2 to pretty JSON.
pub fn default_runtime_config_json() -> ScoreResult<String> {
    let cfg = RuntimeConfig::default();
    cfg.validate()?;
    serde_json::to_string_pretty(&cfg).map_err(|e| ScoreError::ConfigError(e.to_string()))
}

/// Deserialize and validate a [`RuntimeConfig`] JSON string (v2 schema, defaults for missing fields).
pub fn parse_runtime_config_json(json_str: &str) -> ScoreResult<RuntimeConfig> {
    let cfg: RuntimeConfig =
        serde_json::from_str(json_str).map_err(|e| ScoreError::ConfigError(e.to_string()))?;
    cfg.validate()?;
    Ok(cfg)
}

/// Validate a [`RuntimeConfig`] JSON string and return its canonical JSON representation.
pub fn validate_runtime_config_json(json_str: &str) -> ScoreResult<String> {
    let cfg = parse_runtime_config_json(json_str)?;
    serde_json::to_string_pretty(&cfg).map_err(|e| ScoreError::ConfigError(e.to_string()))
}

/// Authoritative native transcription engine configured with [`RuntimeConfig`].
#[derive(Debug, Clone)]
pub struct Engine {
    pub config: RuntimeConfig,
}

impl Engine {
    /// Construct an engine instance from a [`RuntimeConfig`] (used by C ABI & callers).
    pub fn new(config: RuntimeConfig) -> Self {
        Self { config }
    }

    /// Construct and validate a [`RuntimeConfig`] v2 engine instance.
    pub fn try_new(config: RuntimeConfig) -> ScoreResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the authoritative config schema version (`2` for v2 configs).
    pub fn schema_version(&self) -> u32 {
        self.config.schema_version
    }

    /// Validate this engine's [`RuntimeConfig`] in-place.
    pub fn validate(&self) -> ScoreResult<()> {
        self.config.validate()
    }

    /// Start a resumable full-scoring [`Session`] from raw MIDI/transcription events.
    pub fn session_from_events(
        &self,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
    ) -> ScoreResult<Session> {
        Session::from_events(self.config.clone(), session_config, notes, pedals, locks)
    }

    /// Start a resumable grid-only [`Session`].
    pub fn session_infer_grid(
        &self,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
    ) -> ScoreResult<Session> {
        Session::infer_production_grid(self.config.clone(), session_config, notes, pedals, locks)
    }

    /// Start a resumable [`Session`] directly from precomputed Model 1 emissions.
    pub fn session_from_emissions(
        &self,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<UserOverrideLock>,
        emissions: M1EmissionsOwned,
    ) -> ScoreResult<Session> {
        Session::infer_from_emissions(
            self.config.clone(),
            session_config,
            notes,
            pedals,
            locks,
            emissions,
        )
    }

    /// Start a resumable Model 2 decoding [`Session`] against a fixed [`BeatGridV2`].
    pub fn session_decode_with_grid(
        &self,
        session_config: SessionConfig,
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        work_grid: BeatGridV2,
        tempo_reference_grid: Option<BeatGridV2>,
        trim_offset_sec: f64,
    ) -> ScoreResult<Session> {
        Session::decode_with_grid(
            self.config.clone(),
            session_config,
            notes,
            pedals,
            work_grid,
            tempo_reference_grid,
            trim_offset_sec,
        )
    }

    /// Re-engrave an already decoded [`Score`] to MusicXML 3.1 bytes without re-running models.
    pub fn engrave_musicxml(
        &self,
        score: &Score,
        meta: &EngravingPipelineMetadata,
        options: &EngravingOptions,
    ) -> ScoreResult<EngravedMusicXmlOutput> {
        self.config.validate()?;
        let grid_inp = GridInput::from_v2(&score.beat_grid);
        let lmeta = LayoutMetadata {
            metre_segments: meta.metre_segments.as_deref(),
            metre_qpb_segments: meta.metre_qpb_segments.as_deref(),
            pickup_quarters: meta.pickup_quarters,
            bar_start_quarters: meta.bar_start_quarters.as_deref(),
        };
        let mut eff_opts = options.clone();
        if eff_opts.ottava_config.is_none() && meta.ottava_config.is_none() {
            eff_opts.ottava_config = Some(ottava_config_from_runtime(&self.config.ottava));
        }
        engrave_score_to_musicxml_bytes(
            &score.notes,
            &score.pedal_lines,
            score.key_fifths,
            &score.key_mode,
            if score.title.is_empty() {
                None
            } else {
                Some(score.title.as_str())
            },
            if score.composer.is_empty() {
                None
            } else {
                Some(score.composer.as_str())
            },
            &grid_inp,
            &lmeta,
            Some(&score.beat_grid),
            meta,
            &eff_opts,
        )
        .map_err(|e| ScoreError::InvalidArgument(e.to_string()))
    }

    /// Shift continuous-second timestamps back by `+trim_offset_sec`.
    pub fn restore_score_timestamps(
        &self,
        score: &Score,
        metadata: &ScoreMetadata,
        trim_offset_sec: f64,
    ) -> ScoreResult<(Score, ScoreMetadata)> {
        restore_score_timestamps_native(score, metadata, trim_offset_sec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::vocabulary::{
        M1_GLOBAL_DIM, M2_WINDOW_NOTES, NUM_DURATION_CLASSES, NUM_EVENT_CLASSES, NUM_IBI_BINS,
        NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES, NUM_PULSE_GROUPINGS, NUM_SPELLING_STEPS,
        NUM_WRITTEN_TS,
    };

    fn make_synthetic_notes() -> (Vec<NoteEvent>, Vec<PedalInterval>) {
        let mut notes = Vec::new();
        for i in 0..24 {
            let t = 1.0 + (i as f64) * 0.5;
            notes.push(NoteEvent {
                onset_sec: t,
                offset_sec: t + 0.45,
                pitch: if i % 2 == 0 { 60 } else { 48 },
                velocity: 80,
                note_id: format!("n_{i}"),
            });
        }
        let pedals = vec![PedalInterval {
            onset_sec: 1.0,
            offset_sec: 5.0,
            value: 1.0,
        }];
        (notes, pedals)
    }

    fn make_dummy_output(req: &ModelRequest) -> ModelOutputs {
        let bs = req.batch_size;
        let sl = req.seq_len;
        match req.model_kind {
            ModelKind::Model1 => {
                let tw = sl / 2;
                let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
                // Plant crisp beat pulses every 25 frames (0.5 s = 120 BPM)
                for b in 0..bs {
                    for f in (0..sl).step_by(25) {
                        let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                        if (f / 25) % 4 == 0 {
                            ev[idx + 2] = 6.0;
                        } else {
                            ev[idx + 1] = 6.0;
                        }
                    }
                }
                let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS];
                for b in 0..bs {
                    for f in 0..sl {
                        ibi[(b * sl + f) * NUM_IBI_BINS + 20] = 6.0;
                    }
                }
                let mut grp = vec![-4.0_f32; bs * tw * NUM_PULSE_GROUPINGS];
                for b in 0..bs {
                    for t in 0..tw {
                        grp[(b * tw + t) * NUM_PULSE_GROUPINGS + 2] = 4.0;
                    }
                }
                let mut wts = vec![-4.0_f32; bs * tw * NUM_WRITTEN_TS];
                for b in 0..bs {
                    for t in 0..tw {
                        wts[(b * tw + t) * NUM_WRITTEN_TS] = 4.0;
                    }
                }
                ModelOutputs::Model1 {
                    event_logits: ev,
                    ibi_logits: ibi,
                    phase_sc: vec![0.0_f32; bs * sl * 2],
                    subframe: vec![0.0_f32; bs * sl],
                    subbeat_logits: Some(vec![0.0_f32; bs * sl]),
                    grouping_logits: grp,
                    written_ts_logits: wts,
                    ts_change_logits: vec![-5.0_f32; bs * tw],
                }
            }
            ModelKind::BeatMetre => {
                let mut db = vec![-4.0_f32; bs * sl];
                for b in 0..bs {
                    for i in (0..sl).step_by(4) {
                        db[b * sl + i] = 4.0;
                    }
                }
                let mut oct = vec![-4.0_f32; bs * sl * 3];
                for b in 0..bs {
                    for i in 0..sl {
                        oct[(b * sl + i) * 3 + 1] = 4.0;
                    }
                }
                ModelOutputs::BeatMetre {
                    downbeat_logits: db,
                    grouping_logits: vec![0.0_f32; bs * sl * NUM_PULSE_GROUPINGS],
                    written_ts_logits: vec![0.0_f32; bs * sl * NUM_WRITTEN_TS],
                    octave_logits: oct,
                }
            }
            ModelKind::Model2Pass1 => {
                let mut on = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_ONSET_CLASSES];
                for b in 0..bs {
                    for n in 0..M2_WINDOW_NOTES {
                        on[(b * M2_WINDOW_NOTES + n) * NUM_ONSET_CLASSES + 13] = 4.0;
                    }
                }
                let mut sc = vec![0.0_f32; bs * 3];
                for b in 0..bs {
                    sc[b * 3 + 1] = 5.0;
                }
                ModelOutputs::Model2Pass1 {
                    onset_logits: on,
                    staff_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * 2],
                    scale_logits: sc,
                    hidden: None,
                }
            }
            ModelKind::Model2Pass2 => {
                let mut dur = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES];
                for b in 0..bs {
                    for n in 0..M2_WINDOW_NOTES {
                        dur[(b * M2_WINDOW_NOTES + n) * NUM_DURATION_CLASSES + 7] = 4.0;
                    }
                }
                let v_dim = M2_WINDOW_NOTES + 2;
                ModelOutputs::Model2Pass2 {
                    duration_logits: dur,
                    duration_log_q: vec![0.0_f32; bs * M2_WINDOW_NOTES],
                    spelling_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_SPELLING_STEPS],
                    voice_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * v_dim],
                    ottava_logits: Some(vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]),
                }
            }
        }
    }

    fn drive_dummy_models(sess: &mut Session) -> ScoreResult<()> {
        loop {
            match sess.next()? {
                NextAction::Done => return Ok(()),
                NextAction::Cancelled => {
                    return Err(ScoreError::InvalidArgument("unexpected cancel".to_string()))
                }
                NextAction::RunModel(req) => {
                    let out = make_dummy_output(&req);
                    sess.submit(req.request_id, out)?;
                }
            }
        }
    }

    #[test]
    fn runtime_config_v2_partial_json_roundtrip_in_engine() {
        let partial = r#"{"offset_semantics": 1.0, "model1": {"event_calib": {"event_temp": 1.25}}}"#;
        let cfg: RuntimeConfig = serde_json::from_str(partial).expect("parse partial json");
        assert_eq!(cfg.schema_version, 2);
        assert_eq!(cfg.engine_abi, 1);
        assert_eq!(cfg.offset_semantics, 1.0);
        assert_eq!(cfg.model1.event_calib.event_temp, 1.25);
        assert!(cfg.models.contains_key("model1_beat_tracker"));
        let eng = Engine::try_new(cfg).expect("valid engine");
        assert_eq!(eng.schema_version(), 2);

        // Explicit full_window_voice_pointer=false takes precedence over ambiguous [1, 512, 514] voice_logits shape
        let mut lookback_ambig = RuntimeConfig::default();
        lookback_ambig
            .models
            .get_mut("model2_pass2")
            .unwrap()
            .full_window_voice_pointer = Some(false);
        let sc_ambig = SessionConfig::from_runtime_config(&lookback_ambig);
        assert!(!sc_ambig.model2_full_window_voice_pointer);
        assert_eq!(sc_ambig.model2_voice_lookback, M2_WINDOW_NOTES);
    }

    #[test]
    fn full_resumable_session_replay_and_reengrave_without_models() {
        let cfg = RuntimeConfig::default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.topk_rerank = 2;
        scfg.engrave_musicxml = true;
        scfg.title = "Engine Replay".to_string();

        let (notes, pedals) = make_synthetic_notes();
        let mut sess = engine
            .session_from_events(scfg, notes, pedals, Vec::new())
            .unwrap();

        // Calling next() twice without submit() yields identical pending request id & shape
        let a1 = sess.next().unwrap();
        let a2 = sess.next().unwrap();
        assert_eq!(a1, a2);
        if let NextAction::RunModel(r) = &a1 {
            assert_eq!(r.model_kind, ModelKind::Model1);
            assert_eq!(r.global_dim, Some(M1_GLOBAL_DIM));
        } else {
            panic!("expected Model1 request");
        }

        drive_dummy_models(&mut sess).unwrap();
        let res = sess.take_result().unwrap();
        assert!(res.trim_offset_sec > 0.0);
        assert!(!res.grid_v2.beats_sec.is_empty());
        let score = res.score.as_ref().unwrap();
        assert_eq!(score.notes.len(), 24);
        assert!(score.notes[0].onset_sec >= 0.99);
        assert!(res.metadata.beat_level_confidence.is_some());
        assert!(!res.metadata.measure_map.is_empty());
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(xml.contains("<work-title>Engine Replay</work-title>"));

        // Re-engrave with simplify='easy' without running ANY neural models
        let re_eng = engine
            .engrave_musicxml(
                score,
                &res.metadata.to_engraving_metadata(),
                &EngravingOptions {
                    simplify: Some("easy".to_string()),
                    ..EngravingOptions::default()
                },
            )
            .unwrap();
        assert!(!re_eng.xml_bytes.is_empty());
        assert!(re_eng.updated_repeat_map.is_none());
    }

    #[test]
    fn session_cancel_and_stale_request_id_rejected() {
        let cfg = RuntimeConfig::default();
        let scfg = SessionConfig::from_runtime_config(&cfg);
        let (notes, pedals) = make_synthetic_notes();
        let mut sess = Session::from_events(cfg, scfg, notes, pedals, Vec::new()).unwrap();

        let req = match sess.next().unwrap() {
            NextAction::RunModel(r) => r,
            other => panic!("unexpected action {other:?}"),
        };
        let wrong_id = RequestId(req.request_id.0 + 999);
        assert!(sess
            .submit(
                wrong_id,
                ModelOutputs::Model1 {
                    event_logits: Vec::new(),
                    ibi_logits: Vec::new(),
                    phase_sc: Vec::new(),
                    subframe: Vec::new(),
                    subbeat_logits: None,
                    grouping_logits: Vec::new(),
                    written_ts_logits: Vec::new(),
                    ts_change_logits: Vec::new(),
                },
            )
            .is_err());

        sess.cancel();
        assert_eq!(sess.next().unwrap(), NextAction::Cancelled);
        assert!(sess.take_result().is_err());
    }

    #[test]
    fn failed_submit_preserves_pending_request_and_rejects_wider_voice_head() {
        let mut cfg = RuntimeConfig::default();
        cfg.ottava.bias_8va = -100.0;
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.engrave_musicxml = true;
        let (notes, pedals) = make_synthetic_notes();
        let mut sess = Session::from_events(cfg, scfg, notes, pedals, Vec::new()).unwrap();

        let first_req = match sess.next().unwrap() {
            NextAction::RunModel(r) => r,
            other => panic!("unexpected action {other:?}"),
        };
        // Undersized submission fails without clearing pending_request
        assert!(sess
            .submit(
                first_req.request_id,
                ModelOutputs::Model1 {
                    event_logits: vec![0.0; 10],
                    ibi_logits: vec![0.0; 10],
                    phase_sc: vec![0.0; 10],
                    subframe: vec![0.0; 10],
                    subbeat_logits: None,
                    grouping_logits: vec![0.0; 10],
                    written_ts_logits: vec![0.0; 10],
                    ts_change_logits: vec![0.0; 10],
                },
            )
            .is_err());

        // Same request is still yielded cleanly by next()
        assert_eq!(sess.next().unwrap(), NextAction::RunModel(first_req.clone()));

        // Drive until Model2Pass2, reject wider voice_logits, then retry cleanly
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("unexpected cancel"),
                NextAction::RunModel(req) if req.model_kind == ModelKind::Model2Pass2 => {
                    let bs = req.batch_size;
                    let bad_v_dim = M2_WINDOW_NOTES + 8;
                    assert!(sess
                        .submit(
                            req.request_id,
                            ModelOutputs::Model2Pass2 {
                                duration_logits: vec![
                                    0.0_f32;
                                    bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES
                                ],
                                duration_log_q: vec![0.0_f32; bs * M2_WINDOW_NOTES],
                                spelling_logits: vec![
                                    0.0_f32;
                                    bs * M2_WINDOW_NOTES * NUM_SPELLING_STEPS
                                ],
                                voice_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * bad_v_dim],
                                ottava_logits: None,
                            },
                        )
                        .is_err());
                    // Retry with exact expected dimension succeeds
                    let ok_v_dim = sess.expected_pass2_voice_dim();
                    assert_eq!(ok_v_dim, M2_WINDOW_NOTES + 2);
                    sess.submit(req.request_id, make_dummy_output(&req))
                        .unwrap();
                }
                NextAction::RunModel(req) => {
                    let out = make_dummy_output(&req);
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }
        let res = sess.take_result().unwrap();
        assert!(res.metadata.ottava_config.is_some());
        assert_eq!(res.metadata.ottava_config.as_ref().unwrap().bias_8va, -100.0);
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(!xml.contains("<octave-shift"));
    }

    #[test]
    fn session_supports_bm_v7_128_dim_features_and_ts_change_probs() {
        use score_domain::vocabulary::{BM_FEATURE_DIM_V7, BM_MAX_BEATS};

        let mut cfg = RuntimeConfig::default();
        cfg.feature_schema.beat_metre_feature_dim = BM_FEATURE_DIM_V7;
        if let Some(bm) = cfg.models.get_mut("beat_metre_transformer") {
            bm.input_shapes
                .insert("x".to_string(), vec![1, BM_MAX_BEATS, BM_FEATURE_DIM_V7]);
        }
        cfg.validate().unwrap();
        let scfg = SessionConfig::from_runtime_config(&cfg);
        let (notes, pedals) = make_synthetic_notes();
        let mut sess = Session::from_events(cfg, scfg, notes, pedals, Vec::new()).unwrap();

        let mut saw_bm_128 = false;
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("unexpected cancel"),
                NextAction::RunModel(req) => {
                    if req.model_kind == ModelKind::BeatMetre {
                        saw_bm_128 = true;
                        assert_eq!(req.seq_len, BM_MAX_BEATS);
                        assert_eq!(req.feature_dim, BM_FEATURE_DIM_V7);
                        assert_eq!(
                            req.x.len(),
                            req.batch_size * BM_MAX_BEATS * BM_FEATURE_DIM_V7
                        );
                        // Verify first valid beat sets col[116] (has_m1_ts_change) == 1.0 and 18-class WTS cols 96..113 sum to ~1.0
                        assert_eq!(req.x[116], 1.0);
                        let wts_sum: f32 = req.x[96..114].iter().sum();
                        assert!((wts_sum - 1.0).abs() < 1e-4, "wts_sum={wts_sum}");
                    }
                    let out = make_dummy_output(&req);
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }
        assert!(saw_bm_128);
        let res = sess.take_result().unwrap();
        assert!(!res.grid_v2.beats_sec.is_empty());
    }

    fn make_2_2_notes_and_model_outputs(
        req: &ModelRequest,
        pass1_calls: &mut usize,
        qpb_calls: &mut usize,
        pass2_calls: &mut usize,
        accept_qpb: bool,
    ) -> ModelOutputs {
        let bs = req.batch_size;
        let sl = req.seq_len;
        match req.model_kind {
            ModelKind::Model1 => {
                let tw = sl / 2;
                let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
                for b in 0..bs {
                    for f in (0..sl).step_by(25) {
                        let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                        if (f / 25) % 2 == 0 {
                            ev[idx + 2] = 6.0;
                        } else {
                            ev[idx + 1] = 6.0;
                        }
                    }
                }
                let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS];
                for b in 0..bs {
                    for f in 0..sl {
                        ibi[(b * sl + f) * NUM_IBI_BINS + 20] = 6.0;
                    }
                }
                let mut grp = vec![-4.0_f32; bs * tw * NUM_PULSE_GROUPINGS];
                for b in 0..bs {
                    for t in 0..tw {
                        grp[(b * tw + t) * NUM_PULSE_GROUPINGS] = 4.0; // 2-sim
                    }
                }
                let mut wts = vec![-4.0_f32; bs * tw * NUM_WRITTEN_TS];
                for b in 0..bs {
                    for t in 0..tw {
                        wts[(b * tw + t) * NUM_WRITTEN_TS + 4] = 4.0; // 2/2
                    }
                }
                ModelOutputs::Model1 {
                    event_logits: ev,
                    ibi_logits: ibi,
                    phase_sc: vec![0.0_f32; bs * sl * 2],
                    subframe: vec![0.0_f32; bs * sl],
                    subbeat_logits: Some(vec![0.0_f32; bs * sl]),
                    grouping_logits: grp,
                    written_ts_logits: wts,
                    ts_change_logits: vec![-5.0_f32; bs * tw],
                }
            }
            ModelKind::BeatMetre => {
                let mut db = vec![-4.0_f32; bs * sl];
                let mut grp = vec![-4.0_f32; bs * sl * NUM_PULSE_GROUPINGS];
                let mut wts = vec![-4.0_f32; bs * sl * NUM_WRITTEN_TS];
                let mut oct = vec![-4.0_f32; bs * sl * 3];
                for b in 0..bs {
                    for i in 0..sl {
                        if i % 2 == 0 {
                            db[b * sl + i] = if i % 4 == 0 { 4.5 } else { 2.5 };
                        }
                        grp[(b * sl + i) * NUM_PULSE_GROUPINGS] = 4.5; // 2-sim
                        wts[(b * sl + i) * NUM_WRITTEN_TS + 4] = 4.5; // 2/2
                        wts[(b * sl + i) * NUM_WRITTEN_TS] = 2.0; // 4/4
                        wts[(b * sl + i) * NUM_WRITTEN_TS + 2] = 2.0; // 2/4
                        oct[(b * sl + i) * 3 + 1] = 4.0;
                    }
                }
                ModelOutputs::BeatMetre {
                    downbeat_logits: db,
                    grouping_logits: grp,
                    written_ts_logits: wts,
                    octave_logits: oct,
                }
            }
            ModelKind::Model2Pass1 => {
                let mut on = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_ONSET_CLASSES];
                for b in 0..bs {
                    for n in 0..M2_WINDOW_NOTES {
                        on[(b * M2_WINDOW_NOTES + n) * NUM_ONSET_CLASSES + 13] = 4.0;
                    }
                }
                let mut sc = vec![-4.0_f32; bs * 3];
                if bs > 1 {
                    *qpb_calls += 1;
                    // Grid 0 = orig (2/2): p_half high
                    sc[0] = 4.0;
                    sc[1] = 0.0;
                    sc[2] = -2.0;
                    // Remaining grids = repair candidates
                    for bi in 1..bs {
                        if accept_qpb {
                            sc[bi * 3 + 1] = if bi == 1 { 5.0 } else { 2.5 };
                        } else {
                            // p_1x = 0.50 < 0.65 -> reject!
                            sc[bi * 3] = 0.0;
                            sc[bi * 3 + 1] = 0.0;
                            sc[bi * 3 + 2] = -20.0;
                        }
                    }
                } else {
                    *pass1_calls += 1;
                    // Trigger Half on initial Pass 1 (and even if still noisy on post-repair Pass 1,
                    // single-shot guard must prevent re-entering QPB repair).
                    sc[0] = 4.0;
                    sc[1] = 0.0;
                    sc[2] = -2.0;
                }
                ModelOutputs::Model2Pass1 {
                    onset_logits: on,
                    staff_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * 2],
                    scale_logits: sc,
                    hidden: None,
                }
            }
            ModelKind::Model2Pass2 => {
                *pass2_calls += 1;
                let mut dur = vec![-4.0_f32; bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES];
                for b in 0..bs {
                    for n in 0..M2_WINDOW_NOTES {
                        dur[(b * M2_WINDOW_NOTES + n) * NUM_DURATION_CLASSES + 7] = 4.0;
                    }
                }
                let v_dim = M2_WINDOW_NOTES + 2;
                ModelOutputs::Model2Pass2 {
                    duration_logits: dur,
                    duration_log_q: vec![0.0_f32; bs * M2_WINDOW_NOTES],
                    spelling_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_SPELLING_STEPS],
                    voice_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * v_dim],
                    ottava_logits: Some(vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]),
                }
            }
        }
    }

    fn run_qpb_mock_session(
        locks: Vec<UserOverrideLock>,
        accept_qpb: bool,
    ) -> (PipelineResult, usize, usize, usize) {
        let cfg = RuntimeConfig::default();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.topk_rerank = 1;
        let mut notes = Vec::new();
        for i in 0..32 {
            let t = (i as f64) * 0.5;
            notes.push(NoteEvent {
                onset_sec: t,
                offset_sec: t + 0.45,
                pitch: if i % 4 == 0 { 48 } else { 60 },
                velocity: 80,
                note_id: format!("q_{i}"),
            });
        }
        let mut sess = Session::from_events(cfg, scfg, notes, Vec::new(), locks).unwrap();
        let (mut p1, mut qpb, mut p2) = (0usize, 0usize, 0usize);
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("unexpected cancel"),
                NextAction::RunModel(req) => {
                    let out =
                        make_2_2_notes_and_model_outputs(&req, &mut p1, &mut qpb, &mut p2, accept_qpb);
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }
        (sess.take_result().unwrap(), p1, qpb, p2)
    }

    #[test]
    fn session_qpb_scale_repair_accept_reject_decode_with_grid_and_locks() {
        use score_domain::locks::{LockKind, LockValue};
        use score_domain::metre::MetreSegment;
        use std::collections::BTreeMap;

        // 1. Accept path: 2/2 -> 4/4, triggers exactly 1 repair probe, restarts Pass 1 once, no re-entry.
        let (res_acc, p1_acc, qpb_acc, p2_acc) = run_qpb_mock_session(Vec::new(), true);
        assert_eq!(qpb_acc, 1, "expected 1 QPB repair batch");
        assert_eq!(p1_acc, 2, "expected fresh full Pass 1 restart after accept");
        assert_eq!(p2_acc, 1, "expected 1 Pass 2");
        assert_eq!(res_acc.work_grid_v2.time_signature().label(), "4/4");
        assert_eq!(
            res_acc.work_grid_v2.debug.get("qpb_scale_repaired").copied(),
            Some(1.0)
        );

        // 2. Reject path: p_1x=0.50 < 0.65 guard resumes Pass 2 from saved Pass1Collect (0 extra Pass 1).
        let (res_rej, p1_rej, qpb_rej, p2_rej) = run_qpb_mock_session(Vec::new(), false);
        assert_eq!(qpb_rej, 1);
        assert_eq!(p1_rej, 1, "reject must resume with 0 Pass-1 recomputation");
        assert_eq!(p2_rej, 1);
        assert_eq!(res_rej.work_grid_v2.time_signature().label(), "2/2");

        // 3. WrittenTs=2/2 lock skips QPB repair cleanly
        let wts_lock = vec![UserOverrideLock {
            kind: LockKind::WrittenTs,
            time_sec: 0.0,
            end_time_sec: None,
            value: LockValue::Int(4), // 2/2
        }];
        let (res_wl, p1_wl, qpb_wl, p2_wl) = run_qpb_mock_session(wts_lock, true);
        assert_eq!(qpb_wl, 0);
        assert_eq!(p1_wl, 1);
        assert_eq!(p2_wl, 1);
        assert_eq!(res_wl.work_grid_v2.time_signature().label(), "2/2");

        // 4. Downbeat lock at t=1.0s (beat 2) blocks cross-grouping 2/2->4/4 (which would drop beat 2
        //    or beat 0), while permitting same-downbeat 2/2->2/4 cleanly!
        let db_lock = vec![UserOverrideLock {
            kind: LockKind::Downbeat,
            time_sec: 1.0,
            end_time_sec: None,
            value: LockValue::None,
        }];
        let (res_dl, p1_dl, qpb_dl, _p2_dl) = run_qpb_mock_session(db_lock, true);
        assert_eq!(qpb_dl, 1);
        assert_eq!(p1_dl, 2);
        assert_eq!(res_dl.work_grid_v2.time_signature().label(), "2/4");
        assert!(res_dl
            .grid_v2
            .downbeats_sec()
            .iter()
            .any(|&d| (d - 1.0).abs() <= 0.05));

        // 5. DecodeWithGrid must skip QPB repair even when Pass 1 emits p_half > 0.90
        let cfg = RuntimeConfig::default();
        let scfg = SessionConfig::from_runtime_config(&cfg);
        let engine = Engine::try_new(cfg).unwrap();
        let (notes, pedals) = make_synthetic_notes();
        let fixed_22 = BeatGridV2::new(
            (0..24).map(|i| 1.0 + (i as f64) * 0.5).collect(),
            (0..24).step_by(2).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 12,
                pulse_grouping_id: 0, // 2-sim
                written_ts_id: 4,     // 2/2
                quarters_per_beat: 2.0,
                runner_up_ts_id: None,
                ts_margin: 1.0,
            }],
            0,
            120.0,
            vec![0.9; 24],
            Vec::new(),
            BTreeMap::new(),
        );
        let mut sess_dwg = engine
            .session_decode_with_grid(scfg, notes, pedals, fixed_22, None, 0.0)
            .unwrap();
        let (mut p1_d, mut qpb_d, mut p2_d) = (0usize, 0usize, 0usize);
        loop {
            match sess_dwg.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("unexpected cancel"),
                NextAction::RunModel(req) => {
                    let out =
                        make_2_2_notes_and_model_outputs(&req, &mut p1_d, &mut qpb_d, &mut p2_d, true);
                    sess_dwg.submit(req.request_id, out).unwrap();
                }
            }
        }
        let res_dwg = sess_dwg.take_result().unwrap();
        assert_eq!(qpb_d, 0, "DecodeWithGrid must never trigger QPB repair");
        assert_eq!(p1_d, 1);
        assert_eq!(p2_d, 1);
        assert_eq!(res_dwg.grid_v2.time_signature().label(), "2/2");
    }
}

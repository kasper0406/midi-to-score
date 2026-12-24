//! Native production scoring engine, resumable session orchestration, timeline helpers,
//! and zero-model re-engraving entrypoints.

pub mod metre_evidence;
pub mod notation_locks;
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
pub use notation_locks::{
    clef_lock_ranges, clip_clef_ranges, clip_key_segments,
    overlay_key_locks, resolve_notation_locks, validate_notation_locks, ResolvedNotationLock,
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

/// Serialize the `v1.0.0` (`FINAL_W7`) [`RuntimeConfig`] v2 to pretty JSON.
pub fn default_runtime_config_v1_json() -> ScoreResult<String> {
    let cfg = RuntimeConfig::v1_0_0_default();
    cfg.validate()?;
    serde_json::to_string_pretty(&cfg).map_err(|e| ScoreError::ConfigError(e.to_string()))
}

/// Serialize the `v1.1.0` (standalone `Model1Long` + `bs2_cap8000`) [`RuntimeConfig`] v2 to pretty JSON.
pub fn default_runtime_config_v1_1_json() -> ScoreResult<String> {
    let cfg = RuntimeConfig::v1_1_0_default();
    cfg.validate()?;
    serde_json::to_string_pretty(&cfg).map_err(|e| ScoreError::ConfigError(e.to_string()))
}

/// Serialize the `v1.2.0` (standalone `Model1Long` + `bs2_cap8000` + pure-Rust `dn_true` level selector) [`RuntimeConfig`] v2 to pretty JSON.
pub fn default_runtime_config_v1_2_json() -> ScoreResult<String> {
    let cfg = RuntimeConfig::v1_2_0_default();
    cfg.validate()?;
    serde_json::to_string_pretty(&cfg).map_err(|e| ScoreError::ConfigError(e.to_string()))
}

/// Serialize the `v2.0.0` (standalone `Model1Long` YaRN, 8-class bar-phase `BeatMetre`, `A_prim_dn|ph48`,
/// 38-dim 3-output `Model2`) [`RuntimeConfig`] v2 to pretty JSON.
pub fn default_runtime_config_v2_json() -> ScoreResult<String> {
    let cfg = RuntimeConfig::v2_0_0_default();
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
        NUM_ONSET_CLASSES, NUM_OTTAVA_CLASSES, NUM_PULSE_GROUPINGS,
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
                    phase_logits: None,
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
                    voice_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * v_dim],
                    ottava_logits: Some(vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]),
                }
            }
            ModelKind::Model1Long => panic!("legacy mock session should not emit Model1Long"),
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
                    phase_logits: None,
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
                    voice_logits: vec![0.0_f32; bs * M2_WINDOW_NOTES * v_dim],
                    ottava_logits: Some(vec![0.0_f32; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]),
                }
            }
            ModelKind::Model1Long => panic!("QPB mock session should not emit Model1Long"),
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

    // ---- notation locks (key signature / per-staff clef) ----------------------------------
    //
    // The synthetic piece trims 0.65 s, so on the recording clock measure k (1-based) starts at
    // 0.65 + 2 (k - 1) s: downbeats at 0.65, 2.65, 4.65, 6.65, 8.65, 10.65, 12.65 (7 bars).

    use score_domain::locks::{ClefKind, KeyMode, NotationLock, NotationLockKind};

    fn key_lock(fifths: i32, mode: KeyMode, start: f64, end: Option<f64>) -> NotationLock {
        NotationLock {
            kind: NotationLockKind::Key { fifths, mode },
            time_sec: start,
            end_time_sec: end,
        }
    }

    fn clef_lock(staff: u8, clef: ClefKind, start: f64, end: Option<f64>) -> NotationLock {
        NotationLock {
            kind: NotationLockKind::Clef { staff, clef },
            time_sec: start,
            end_time_sec: end,
        }
    }

    /// Black-key-only notes so that the key decides the spelling (estimate: F# major).
    fn black_key_notes() -> (Vec<NoteEvent>, Vec<PedalInterval>) {
        let (mut notes, pedals) = make_synthetic_notes();
        for (i, n) in notes.iter_mut().enumerate() {
            n.pitch = [61, 66, 70][i % 3] + if i % 2 == 0 { 12 } else { 0 };
        }
        (notes, pedals)
    }

    fn run_session_with(
        notes: Vec<NoteEvent>,
        pedals: Vec<PedalInterval>,
        locks: Vec<NotationLock>,
    ) -> ScoreResult<(Engine, PipelineResult)> {
        let cfg = RuntimeConfig::default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.engrave_musicxml = true;
        scfg.notation_locks = locks;
        let mut sess = engine.session_from_events(scfg, notes, pedals, Vec::new())?;
        drive_dummy_models(&mut sess)?;
        let res = sess.take_result()?;
        Ok((engine, res))
    }

    /// Text of `<measure number="n">` up to the next measure.
    fn measure_xml(xml: &str, n: i32) -> &str {
        let tag = format!("<measure number=\"{n}\">");
        let start = xml.find(&tag).unwrap_or_else(|| panic!("no measure {n}"));
        let rest = &xml[start + tag.len()..];
        &rest[..rest.find("<measure number=").unwrap_or(rest.len())]
    }

    /// Clef `<sign>` printed for `staff` in a measure, if any.
    fn clef_sign(m: &str, staff: i32) -> Option<&str> {
        let at = m.find(&format!("<clef number=\"{staff}\">"))?;
        let rest = &m[at..];
        let s = rest.find("<sign>")? + "<sign>".len();
        Some(&rest[s..s + 1])
    }

    #[test]
    fn empty_notation_lock_list_changes_nothing() {
        let (notes, pedals) = black_key_notes();
        let (_, plain) = run_session_with(notes.clone(), pedals.clone(), Vec::new()).unwrap();
        assert!(plain.metadata.notation_locks.is_empty());
        assert!(plain.metadata.clef_locks.is_none());
        // a lock that covers no bar (starts after the last downbeat) leaves every output alone
        let far = vec![
            key_lock(-5, KeyMode::Major, 50.0, None),
            clef_lock(2, ClefKind::Treble, 50.0, Some(60.0)),
        ];
        let (_, locked) = run_session_with(notes, pedals, far).unwrap();
        assert_eq!(locked.musicxml_bytes, plain.musicxml_bytes);
        assert_eq!(locked.score, plain.score);
        assert_eq!(locked.grid_v2, plain.grid_v2);
        assert_eq!(locked.metadata.key_segments, plain.metadata.key_segments);
        assert_eq!(locked.metadata.repeat_map, plain.metadata.repeat_map);
        assert_eq!(locked.metadata.notation_locks.len(), 2);
        assert!(locked.metadata.notation_locks.iter().all(|r| r.bars.is_none()));
        assert!(locked.metadata.clef_locks.is_none());
    }

    #[test]
    fn key_lock_pins_key_and_spelling_for_the_locked_section_only() {
        let (notes, pedals) = black_key_notes();
        let (engine, plain) = run_session_with(notes.clone(), pedals.clone(), Vec::new()).unwrap();
        assert_eq!(plain.metadata.key_segments, vec![(0, 7, 6, "major".to_string())]);

        // [4.0, 8.0) holds the downbeats of measures 3 and 4 (4.65, 6.65) -> bars [2, 4)
        let lock = key_lock(-5, KeyMode::Major, 4.0, Some(8.0));
        let (_, res) = run_session_with(notes, pedals, vec![lock]).unwrap();
        assert_eq!(res.metadata.notation_locks.len(), 1);
        assert_eq!(res.metadata.notation_locks[0].bars, Some((2, 4)));
        assert_eq!(
            res.metadata.key_segments,
            vec![
                (0, 2, 6, "major".to_string()),
                (2, 4, -5, "major".to_string()),
                (4, i32::MAX, 6, "major".to_string()),
            ]
        );
        // notation only: rhythm, grid, notes (pitch, onset) are exactly those of the unlocked run
        assert_eq!(res.grid_v2, plain.grid_v2);
        assert!(res.work_locks.is_empty());
        let pt = |r: &PipelineResult| -> Vec<(i32, i32, i32)> {
            r.score
                .as_ref()
                .unwrap()
                .notes
                .iter()
                .map(|n| (n.pitch, n.measure, n.staff))
                .collect()
        };
        assert_eq!(pt(&res), pt(&plain));
        assert_eq!(res.score.as_ref().unwrap().key_fifths, 6);

        let check_xml = |xml: &str| {
            assert!(measure_xml(xml, 1).contains("<fifths>6</fifths>"));
            assert!(!measure_xml(xml, 2).contains("<fifths>"));
            assert!(measure_xml(xml, 3).contains("<fifths>-5</fifths>"));
            assert!(!measure_xml(xml, 4).contains("<fifths>"));
            assert!(measure_xml(xml, 5).contains("<fifths>6</fifths>"));
            // sharp spelling outside the section, flat spelling inside it
            for m in [1, 2, 5, 6] {
                let mx = measure_xml(xml, m);
                assert!(mx.contains("<alter>1</alter>") && !mx.contains("<alter>-1</alter>"), "m{m}");
            }
            for m in [3, 4] {
                let mx = measure_xml(xml, m);
                assert!(mx.contains("<alter>-1</alter>") && !mx.contains("<alter>1</alter>"), "m{m}");
            }
        };
        let xml = String::from_utf8(res.musicxml_bytes.clone().unwrap()).unwrap();
        check_xml(&xml);

        // re-engraving (plain and simplified) keeps the pins
        let score = res.score.as_ref().unwrap();
        let meta = res.metadata.to_engraving_metadata();
        for simplify in [None, Some("easy".to_string()), Some("clean".to_string())] {
            let out = engine
                .engrave_musicxml(
                    score,
                    &meta,
                    &EngravingOptions { simplify, ..EngravingOptions::default() },
                )
                .unwrap();
            let xml = String::from_utf8(out.xml_bytes).unwrap();
            assert!(measure_xml(&xml, 3).contains("<fifths>-5</fifths>"));
            assert!(measure_xml(&xml, 5).contains("<fifths>6</fifths>"));
        }

        // a lock from the very start (minor) sets the opening key of the score
        let (notes, pedals) = black_key_notes();
        let (_, res) =
            run_session_with(notes, pedals, vec![key_lock(-3, KeyMode::Minor, 0.0, Some(4.0))])
                .unwrap();
        assert_eq!(res.metadata.notation_locks[0].bars, Some((0, 2)));
        let sc = res.score.as_ref().unwrap();
        assert_eq!((sc.key_fifths, sc.key_mode.as_str()), (-3, "minor"));
        assert_eq!(res.metadata.key_segments[0], (0, 2, -3, "minor".to_string()));
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(measure_xml(&xml, 1).contains("<fifths>-3</fifths>"));
        assert!(measure_xml(&xml, 1).contains("<mode>minor</mode>"));
        assert!(measure_xml(&xml, 3).contains("<fifths>6</fifths>"));

        // an open-ended lock runs to the last bar
        let (notes, pedals) = black_key_notes();
        let (_, res) = run_session_with(notes, pedals, vec![key_lock(2, KeyMode::Major, 8.0, None)])
            .unwrap();
        assert_eq!(res.metadata.notation_locks[0].bars, Some((4, 7)));
        // an open end is unbounded when applied (it must cover bars that only exist via sustained notes)
        assert_eq!(
            res.metadata.key_segments.last().unwrap(),
            &(4, i32::MAX, 2, "major".to_string())
        );
    }

    #[test]
    fn clef_lock_pins_a_staff_for_the_locked_bars_across_engravings() {
        let (notes, pedals) = make_synthetic_notes();
        let (engine, plain) = run_session_with(notes.clone(), pedals.clone(), Vec::new()).unwrap();
        let plain_xml = String::from_utf8(plain.musicxml_bytes.clone().unwrap()).unwrap();
        // estimate: bass on both staves, nothing re-printed later
        assert_eq!(clef_sign(measure_xml(&plain_xml, 1), 2), Some("F"));
        assert!((2..=7).all(|m| clef_sign(measure_xml(&plain_xml, m), 2).is_none()));

        // measures 3 and 4 (downbeats 4.65 and 6.65): staff 2 -> treble
        let lock = clef_lock(2, ClefKind::Treble, 4.0, Some(8.0));
        let (_, res) = run_session_with(notes, pedals, vec![lock]).unwrap();
        assert_eq!(res.metadata.notation_locks[0].bars, Some((2, 4)));
        let ranges = res.metadata.clef_locks.as_ref().unwrap();
        assert_eq!(ranges.len(), 1);
        assert_eq!(
            ranges[&2],
            vec![ClefSegment { start_bar: 2, end_bar: 4, clef: "treble".to_string() }]
        );
        assert_eq!(res.grid_v2, plain.grid_v2);
        assert_eq!(res.score, plain.score);

        let check = |xml: &str| {
            assert_eq!(clef_sign(measure_xml(xml, 1), 2), Some("F"));
            assert!(clef_sign(measure_xml(xml, 2), 2).is_none());
            assert_eq!(clef_sign(measure_xml(xml, 3), 2), Some("G"));
            assert!(clef_sign(measure_xml(xml, 4), 2).is_none());
            assert_eq!(clef_sign(measure_xml(xml, 5), 2), Some("F"));
            // staff 1 keeps its estimate everywhere
            assert_eq!(clef_sign(measure_xml(xml, 1), 1), Some("F"));
            assert!((2..=7).all(|m| clef_sign(measure_xml(xml, m), 1).is_none()));
        };
        check(&String::from_utf8(res.musicxml_bytes.clone().unwrap()).unwrap());

        // re-engravings: plain, simplified, with an explicit repeat configuration
        let mut checked = 0;
        let score = res.score.as_ref().unwrap();
        let meta = res.metadata.to_engraving_metadata();
        for opts in [
            EngravingOptions::default(),
            EngravingOptions { simplify: Some("easy".to_string()), ..EngravingOptions::default() },
            EngravingOptions { simplify: Some("clean".to_string()), ..EngravingOptions::default() },
            EngravingOptions {
                custom_repeat_config: Some(RepeatConfig::default()),
                ..EngravingOptions::default()
            },
            EngravingOptions {
                custom_repeat_config: Some(RepeatConfig { min_bars: 1, ..RepeatConfig::default() }),
                ..EngravingOptions::default()
            },
        ] {
            let out = engine.engrave_musicxml(score, &meta, &opts).unwrap();
            let xml = String::from_utf8(out.xml_bytes).unwrap();
            if xml.contains("<repeat direction=") {
                // a fold is only legal when its passes carry the same pins
                continue;
            }
            check(&xml);
            checked += 1;
        }
        assert!(checked >= 4, "only {checked} re-engravings were unfolded");

        // staff 1 and staff 2 are independent categories; both can be pinned at once
        let (notes, pedals) = make_synthetic_notes();
        let (_, both) = run_session_with(
            notes,
            pedals,
            vec![
                clef_lock(1, ClefKind::Treble, 0.0, Some(3.0)),
                clef_lock(2, ClefKind::Treble, 4.0, Some(8.0)),
            ],
        )
        .unwrap();
        let xml = String::from_utf8(both.musicxml_bytes.unwrap()).unwrap();
        assert_eq!(clef_sign(measure_xml(&xml, 1), 1), Some("G"));
        assert_eq!(clef_sign(measure_xml(&xml, 3), 1), Some("F"));
        assert_eq!(clef_sign(measure_xml(&xml, 3), 2), Some("G"));
    }

    #[test]
    fn session_creation_rejects_invalid_notation_locks() {
        let cfg = RuntimeConfig::default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let try_locks = |locks: Vec<NotationLock>| {
            let mut scfg = SessionConfig::from_runtime_config(&cfg);
            scfg.notation_locks = locks;
            let (notes, pedals) = make_synthetic_notes();
            engine.session_from_events(scfg, notes, pedals, Vec::new()).map(|_| ())
        };
        let invalid = |r: ScoreResult<()>| matches!(r, Err(ScoreError::InvalidArgument(_)));
        assert!(try_locks(vec![key_lock(2, KeyMode::Major, 0.0, Some(3.0))]).is_ok());
        assert!(invalid(try_locks(vec![key_lock(2, KeyMode::Major, f64::NAN, None)])));
        assert!(invalid(try_locks(vec![key_lock(2, KeyMode::Major, 0.0, Some(f64::INFINITY))])));
        assert!(invalid(try_locks(vec![key_lock(2, KeyMode::Major, 3.0, Some(3.0))])));
        assert!(invalid(try_locks(vec![key_lock(8, KeyMode::Major, 0.0, None)])));
        assert!(invalid(try_locks(vec![key_lock(-8, KeyMode::Minor, 0.0, None)])));
        assert!(invalid(try_locks(vec![clef_lock(0, ClefKind::Bass, 0.0, None)])));
        assert!(invalid(try_locks(vec![clef_lock(3, ClefKind::Bass, 0.0, None)])));
        assert!(invalid(try_locks(vec![
            key_lock(1, KeyMode::Major, 0.0, Some(5.0)),
            key_lock(2, KeyMode::Major, 4.0, None),
        ])));
        assert!(invalid(try_locks(vec![
            clef_lock(2, ClefKind::Bass, 0.0, Some(5.0)),
            clef_lock(2, ClefKind::Treble, 1.0, Some(2.0)),
        ])));
        // identical overlap and different staves are fine
        assert!(try_locks(vec![
            clef_lock(2, ClefKind::Bass, 0.0, Some(5.0)),
            clef_lock(2, ClefKind::Bass, 1.0, Some(2.0)),
            clef_lock(1, ClefKind::Treble, 1.0, Some(2.0)),
        ])
        .is_ok());
        // the grid-only entry point validates too
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.notation_locks = vec![key_lock(9, KeyMode::Major, 0.0, None)];
        let (notes, pedals) = make_synthetic_notes();
        assert!(engine.session_infer_grid(scfg, notes, pedals, Vec::new()).is_err());
    }

    #[test]
    fn key_locks_mode_only_changes_and_bounded_end_at_the_last_bar() {
        let (notes, pedals) = black_key_notes();
        // -2 major (m1-2), -2 minor (m3-4), -2 major (m5), then the estimate (F# major)
        let locks = vec![
            key_lock(-2, KeyMode::Major, 0.0, Some(4.0)),
            key_lock(-2, KeyMode::Minor, 4.0, Some(8.0)),
            key_lock(-2, KeyMode::Major, 8.0, Some(10.0)),
        ];
        let (engine, res) = run_session_with(notes.clone(), pedals.clone(), locks).unwrap();
        let xml = String::from_utf8(res.musicxml_bytes.clone().unwrap()).unwrap();
        assert!(measure_xml(&xml, 1).contains("<fifths>-2</fifths>"));
        assert!(measure_xml(&xml, 1).contains("<mode>major</mode>"));
        assert!(!measure_xml(&xml, 2).contains("<key>"));
        // entering a mode-only lock prints the key again ...
        assert!(measure_xml(&xml, 3).contains("<fifths>-2</fifths>"));
        assert!(measure_xml(&xml, 3).contains("<mode>minor</mode>"));
        assert!(!measure_xml(&xml, 4).contains("<key>"));
        // ... and so does leaving it
        assert!(measure_xml(&xml, 5).contains("<fifths>-2</fifths>"));
        assert!(measure_xml(&xml, 5).contains("<mode>major</mode>"));
        assert!(measure_xml(&xml, 6).contains("<fifths>6</fifths>"));
        // re-engraving (metadata carries the mode-aware flag) agrees
        let out = engine
            .engrave_musicxml(
                res.score.as_ref().unwrap(),
                &res.metadata.to_engraving_metadata(),
                &EngravingOptions::default(),
            )
            .unwrap();
        assert_eq!(out.xml_bytes, res.musicxml_bytes.clone().unwrap());

        // a bounded lock on the last bar that has onsets (m7: downbeat 12.65) ends there
        let (_, res) = run_session_with(
            notes,
            pedals,
            vec![key_lock(-5, KeyMode::Major, 12.0, Some(13.5))],
        )
        .unwrap();
        assert_eq!(res.metadata.notation_locks[0].bars, Some((6, 7)));
        assert_eq!(
            res.metadata.key_segments,
            vec![
                (0, 6, 6, "major".to_string()),
                (6, 7, -5, "major".to_string()),
                (7, i32::MAX, 6, "major".to_string()),
            ]
        );
    }

    #[test]
    fn open_ended_clef_lock_is_unbounded() {
        let (notes, pedals) = make_synthetic_notes();
        let (_, res) =
            run_session_with(notes, pedals, vec![clef_lock(2, ClefKind::Treble, 0.0, None)]).unwrap();
        let ranges = res.metadata.clef_locks.as_ref().unwrap();
        assert_eq!(
            ranges[&2],
            vec![ClefSegment { start_bar: 0, end_bar: i32::MAX, clef: "treble".to_string() }]
        );
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert_eq!(clef_sign(measure_xml(&xml, 1), 2), Some("G"));
        assert!((2..=7).all(|m| clef_sign(measure_xml(&xml, m), 2).is_none()));
    }

    #[test]
    fn decode_with_grid_without_notes_applies_key_locks() {
        use score_domain::grid::BeatGridV2;
        use score_domain::metre::MetreSegment;
        let cfg = RuntimeConfig::default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let grid = BeatGridV2::new(
            (0..16).map(|i| i as f64 * 0.5).collect(),
            vec![0, 4, 8, 12],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 4,
                pulse_grouping_id: 2,
                written_ts_id: score_domain::vocabulary::ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; 16],
            Vec::new(),
            std::collections::BTreeMap::new(),
        );
        let run = |locks: Vec<NotationLock>| {
            let mut scfg = SessionConfig::from_runtime_config(&cfg);
            scfg.engrave_musicxml = true;
            scfg.notation_locks = locks;
            let mut sess = engine
                .session_decode_with_grid(scfg, Vec::new(), Vec::new(), grid.clone(), None, 0.0)
                .unwrap();
            assert_eq!(sess.next().unwrap(), NextAction::Done);
            sess.take_result().unwrap()
        };
        let plain = run(Vec::new());
        assert_eq!(plain.score.as_ref().unwrap().key_fifths, 0);
        assert!(plain.metadata.key_segments.is_empty());

        // no notes: the engraved layout has a single measure, which is all a lock can reach
        let res = run(vec![key_lock(-3, KeyMode::Minor, 0.0, Some(3.5))]);
        assert_eq!(res.metadata.notation_locks[0].bars, Some((0, 1)));
        // the reported range matches the published (non-empty) measure map
        let mm = &res.metadata.measure_map;
        assert_eq!(mm.iter().map(|e| e.measure).max(), Some(1));
        assert!(mm.iter().any(|e| e.measure == 1 && e.start_sec >= 0.0 && e.start_sec < 3.5));
        assert!(plain.metadata.measure_map.is_empty());
        let sc = res.score.as_ref().unwrap();
        assert_eq!((sc.key_fifths, sc.key_mode.as_str()), (-3, "minor"));
        assert_eq!(res.metadata.key_segments[0], (0, 1, -3, "minor".to_string()));
        assert_eq!(res.metadata.key_segments[1], (1, i32::MAX, 0, "major".to_string()));
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(xml.contains("<fifths>-3</fifths>"));
        assert!(xml.contains("<mode>minor</mode>"));
    }

    /// Like `run_session_with`, but the last note is a breve (8 quarters = 2 bars), so the score
    /// prints measures past the last detected downbeat.
    fn run_long_tail_session(locks: Vec<NotationLock>) -> PipelineResult {
        let cfg = RuntimeConfig::default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.engrave_musicxml = true;
        scfg.notation_locks = locks;
        let (notes, pedals) = black_key_notes();
        let mut sess = engine.session_from_events(scfg, notes, pedals, Vec::new()).unwrap();
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("cancelled"),
                NextAction::RunModel(req) => {
                    let mut out = make_dummy_output(&req);
                    if let ModelOutputs::Model2Pass2 { duration_logits, .. } = &mut out {
                        // note index 23 (the last): class 23 = 8 quarters instead of class 7
                        let base = 23 * NUM_DURATION_CLASSES;
                        duration_logits[base + 7] = -4.0;
                        duration_logits[base + 23] = 4.0;
                    }
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }
        sess.take_result().unwrap()
    }

    #[test]
    fn locks_can_target_measures_past_the_last_downbeat() {
        let plain = run_long_tail_session(Vec::new());
        let n_down = plain.grid_v2.downbeat_indices.len() as i32;
        let mm = &plain.metadata.measure_map;
        let n_print = mm.iter().map(|e| e.measure).max().unwrap();
        assert!(n_print > n_down, "sustained note must add printed measures ({n_print} vs {n_down})");
        let start = |m: i32| mm.iter().find(|e| e.measure == m).unwrap().start_sec;

        // bounded lock over printed measures n_down .. n_print (1-based), i.e. incl. trailing ones
        let first = n_down; // last measure with a downbeat
        let lock = key_lock(-5, KeyMode::Major, start(first) - 0.3, Some(start(n_print) + 0.3));
        let res = run_long_tail_session(vec![lock]);
        assert_eq!(res.metadata.notation_locks[0].bars, Some((first - 1, n_print)));
        let xml = String::from_utf8(res.musicxml_bytes.clone().unwrap()).unwrap();
        assert!(measure_xml(&xml, first).contains("<fifths>-5</fifths>"));
        // no other key element anywhere in the rest of the locked range
        for m in (first + 1)..=n_print {
            assert!(!measure_xml(&xml, m).contains("<key>"), "key re-declared in m{m}");
        }
        // a lock that starts at a trailing measure resolves (it used to be "no_bars")
        // Staff 2 is already in treble clef on black_key_notes() with decay_tau=1.0, so lock Bass
        // to force an explicit clef change in measure n_down + 1.
        let lock = clef_lock(2, ClefKind::Bass, start(n_down + 1) - 0.3, None);
        let res = run_long_tail_session(vec![lock]);
        assert_eq!(res.metadata.notation_locks[0].bars, Some((n_down, n_print)));
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert_eq!(clef_sign(measure_xml(&xml, n_down + 1), 2), Some("F"));

        // open-ended key lock beginning in the trailing measures; bounded lock ending before them
        let res = run_long_tail_session(vec![key_lock(2, KeyMode::Major, start(n_down + 1) - 0.3, None)]);
        assert_eq!(res.metadata.notation_locks[0].bars, Some((n_down, n_print)));
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(measure_xml(&xml, n_down + 1).contains("<fifths>2</fifths>"));
        let res = run_long_tail_session(vec![key_lock(-5, KeyMode::Major, start(n_down - 1) - 0.3, Some(start(n_down) + 0.3))]);
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        // handed back to the estimate (F# major) in the trailing measure
        assert!(measure_xml(&xml, n_down + 1).contains("<fifths>6</fifths>"));
    }

    #[test]
    fn locks_resolve_against_exactly_the_published_measure_map() {
        let plain = run_long_tail_session(Vec::new());
        let mm = plain.metadata.measure_map.clone();
        let last = mm.iter().map(|e| e.measure).max().unwrap();
        assert!(last > plain.grid_v2.downbeat_indices.len() as i32); // extrapolated trailing measure
        let start = |m: i32| mm.iter().find(|e| e.measure == m).unwrap().start_sec;
        let bars = |lock: NotationLock| {
            let res = run_long_tail_session(vec![lock]);
            // locking never changes the published timeline
            assert_eq!(res.metadata.measure_map, mm);
            res.metadata.notation_locks[0].bars
        };
        // bounds equal to published starts: start inclusive, end exclusive
        assert_eq!(bars(key_lock(1, KeyMode::Major, start(3), Some(start(5)))), Some((2, 4)));
        assert_eq!(bars(clef_lock(1, ClefKind::Bass, start(last), Some(start(last) + 1.0))), Some((last - 1, last)));
        // open end: end_bar is the last published measure (0-based half-open bars)
        assert_eq!(bars(key_lock(1, KeyMode::Major, start(2), None)), Some((1, last)));
        // past the last published measure nothing exists
        assert_eq!(bars(key_lock(1, KeyMode::Major, start(last) + 1e-6, None)), None);
        assert_eq!(bars(key_lock(1, KeyMode::Major, start(last) + 100.0, Some(start(last) + 200.0))), None);
    }

    #[test]
    fn v1_1_0_standalone_model1_long_session_skips_model1() {
        use score_domain::vocabulary::NUM_IBI_BINS_55;

        let cfg = RuntimeConfig::v1_1_0_default();
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.engrave_musicxml = true;
        let (notes, pedals) = make_synthetic_notes();
        let mut sess = engine
            .session_from_events(scfg, notes, pedals, Vec::new())
            .unwrap();

        let mut model1_long_count = 0usize;
        let mut model1_count = 0usize;
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("cancelled"),
                NextAction::RunModel(req) => {
                    let out = match req.model_kind {
                        ModelKind::Model1Long => {
                            model1_long_count += 1;
                            let bs = req.batch_size;
                            let sl = req.seq_len;
                            let tw = sl / 2;
                            let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
                            for b in 0..bs {
                                for f in (0..sl).step_by(25) {
                                    let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                                    ev[idx + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                                }
                            }
                            let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS_55];
                            for b in 0..bs {
                                for f in 0..sl {
                                    ibi[(b * sl + f) * NUM_IBI_BINS_55 + 20] = 6.0;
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
                        ModelKind::Model1 => {
                            model1_count += 1;
                            make_dummy_output(&req)
                        }
                        _ => make_dummy_output(&req),
                    };
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }

        assert!(model1_long_count >= 1, "expected at least one Model1Long request");
        assert_eq!(model1_count, 0, "standalone v1.1.0 must never request Model1");
        let res = sess.take_result().unwrap();
        assert!(res.score.is_some());
        let xml = String::from_utf8(res.musicxml_bytes.unwrap()).unwrap();
        assert!(xml.contains("<score-partwise"));
    }

    #[test]
    fn v1_2_0_standalone_dn_selector_dedup_and_non_dedup_paths() {
        use score_domain::vocabulary::NUM_IBI_BINS_55;

        let make_m1_long_out = |req: &ModelRequest, mode: u8| -> ModelOutputs {
            // mode: 0 = clean single-tempo (dedup_same), 1 = dual-tempo (non-dedup), 2 = auto_slow tail (bin 54)
            let bs = req.batch_size;
            let sl = req.seq_len;
            let tw = sl / 2;
            let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
            let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS_55];
            for b in 0..bs {
                if mode == 1 {
                    // Rapid 0.16s (8-frame) alternating pulses with heavy mass at bin 0 (0.156s) vs bin 16 (0.39s)
                    // forces `dn_false` (fast) and `dn_true` (duration-normalized slower) to produce distinct grids.
                    for f in (0..sl).step_by(8) {
                        let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                        let step = f / 8;
                        ev[idx + if step % 4 == 0 { 2 } else { 1 }] = if step % 2 == 0 { 6.0 } else { 4.2 };
                    }
                    for f in 0..sl {
                        ibi[(b * sl + f) * NUM_IBI_BINS_55 + 2] = 4.2;
                        ibi[(b * sl + f) * NUM_IBI_BINS_55 + 14] = 4.5;
                    }
                } else if mode == 2 {
                    // Trigger auto_slow (tail mass in bins 47..55 > 0.40) with beats every 100 frames (2.0s)
                    for f in (0..sl).step_by(100) {
                        let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                        ev[idx + if (f / 100) % 4 == 0 { 2 } else { 1 }] = 6.0;
                    }
                    for f in 0..sl {
                        ibi[(b * sl + f) * NUM_IBI_BINS_55 + 52] = 6.0;
                    }
                } else {
                    for f in (0..sl).step_by(25) {
                        let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                        ev[idx + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                    }
                    for f in 0..sl {
                        ibi[(b * sl + f) * NUM_IBI_BINS_55 + 20] = 6.0;
                    }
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
        };

        let run_case = |mode: u8, ambig_thresh: f64, w_nom1: f64, nan_bm: bool| -> (PipelineResult, usize, usize, usize) {
            let mut cfg = RuntimeConfig::v1_2_0_default();
            cfg.reconciler.dn_selector_ambig_thresh = ambig_thresh;
            cfg.beat_metre.nom1_blend_weight = w_nom1;
            let engine = Engine::try_new(cfg.clone()).unwrap();
            let mut scfg = SessionConfig::from_runtime_config(&cfg);
            scfg.mode = SessionMode::GridOnly;
            scfg.has_model2 = true;
            let (notes, pedals) = if mode == 1 {
                let ns = (0..48)
                    .map(|i| NoteEvent {
                        onset_sec: 0.16 * i as f64,
                        offset_sec: 0.16 * i as f64 + 0.14,
                        pitch: if i % 4 == 0 { 48 } else { 60 + (i % 5) },
                        velocity: if i % 2 == 0 { 95 } else { 70 },
                        note_id: format!("d_{i}"),
                    })
                    .collect();
                (ns, Vec::new())
            } else {
                make_synthetic_notes()
            };
            let mut sess = engine
                .session_infer_grid(scfg, notes, pedals, Vec::new())
                .unwrap();

            let mut m1_cnt = 0usize;
            let mut bm_cnt = 0usize;
            let mut m2_p1_cnt = 0usize;
            loop {
                match sess.next().unwrap() {
                    NextAction::Done => break,
                    NextAction::Cancelled => panic!("cancelled"),
                    NextAction::RunModel(req) => {
                        let out = match req.model_kind {
                            ModelKind::Model1Long => make_m1_long_out(&req, mode),
                            ModelKind::Model1 => {
                                m1_cnt += 1;
                                make_dummy_output(&req)
                            }
                            ModelKind::BeatMetre => {
                                bm_cnt += 1;
                                if nan_bm && bm_cnt == 1 {
                                    let bs = req.batch_size;
                                    let sl = req.seq_len;
                                    let mut db = vec![0.0_f32; bs * sl];
                                    db[0] = f32::NAN;
                                    ModelOutputs::BeatMetre {
                                        downbeat_logits: db,
                                        grouping_logits: vec![0.0_f32; bs * sl * NUM_PULSE_GROUPINGS],
                                        written_ts_logits: vec![0.0_f32; bs * sl * NUM_WRITTEN_TS],
                                        octave_logits: vec![0.0_f32; bs * sl * 3],
                                        phase_logits: None,
                                    }
                                } else {
                                    make_dummy_output(&req)
                                }
                            }
                            ModelKind::Model2Pass1 => {
                                m2_p1_cnt += 1;
                                make_dummy_output(&req)
                            }
                            _ => make_dummy_output(&req),
                        };
                        sess.submit(req.request_id, out).unwrap();
                    }
                }
            }
            (sess.take_result().unwrap(), m1_cnt, bm_cnt, m2_p1_cnt)
        };

        // Case 1: Clean single-tempo signal -> dedup_same skips 2nd BeatMetre pass & MLP never runs!
        let (res_dedup, m1_c, bm_c, _m2_c) = run_case(0, 0.0, 0.35, false);
        assert_eq!(m1_c, 0, "v1.2.0 must never request Model1");
        assert_eq!(bm_c, 2, "dedup_same runs 1 candidate x (full + nom1) = 2 BM calls");
        assert_eq!(res_dedup.work_grid_v2.debug.get("dn_selector_ran").copied(), Some(1.0));
        assert_eq!(res_dedup.work_grid_v2.debug.get("dn_selector_mlp_ran").copied(), Some(0.0));
        assert_eq!(res_dedup.work_grid_v2.debug.get("dn_selector_dedup_skip").copied(), Some(1.0));
        assert_eq!(res_dedup.work_grid_v2.debug.get("dn_selector_winner").copied(), Some(0.0));
        assert_eq!(res_dedup.rerank_method, "none");
        assert!(!res_dedup.rerank_executed);
        assert_eq!(res_dedup.effective_topk_rerank, 1);

        // Case 2: High ambig_thresh=0.999999 skips running dn_true cleanly.
        let (res_gate, m1_g, bm_g, _m2_g) = run_case(1, 0.999999, 0.35, false);
        assert_eq!(m1_g, 0);
        assert_eq!(bm_g, 2);
        assert_eq!(res_gate.work_grid_v2.debug.get("dn_selector_ran").copied(), Some(0.0));
        assert_eq!(res_gate.work_grid_v2.debug.get("dn_selector_mlp_ran").copied(), Some(0.0));

        // Case 3: Deterministic non-dedup dual-tempo signal with default blend (0.35) -> EXACTLY 3 BM calls (lazy nom1)!
        let (res_sel, m1_s, bm_s, m2_s) = run_case(1, 0.0, 0.35, false);
        assert_eq!(m1_s, 0);
        assert!(m2_s <= 1, "dn_level_selector must NOT invoke Model2 rerank (saw {m2_s})");
        assert_eq!(res_sel.work_grid_v2.debug.get("dn_selector_ran").copied(), Some(1.0));
        assert_eq!(res_sel.work_grid_v2.debug.get("dn_selector_dedup_skip").copied(), Some(0.0), "dual-tempo fixture must exercise non-dedup path");
        assert_eq!(res_sel.work_grid_v2.debug.get("dn_selector_mlp_ran").copied(), Some(1.0));
        assert_eq!(bm_s, 3, "lazy nom1 non-dedup runs 2 full + 1 winner nom1 = 3 BM calls");
        assert_eq!(res_sel.rerank_method, "none", "selector preserves OOF topk=1 contract");
        assert!(!res_sel.rerank_executed);
        assert_eq!(res_sel.effective_topk_rerank, 1);
        let diff_s = res_sel.work_grid_v2.debug.get("dn_selector_score_diff").copied().unwrap();
        assert!(diff_s.is_finite());
        let expected_win = if diff_s >= score_rhythm::LEVEL_SELECTOR_TAU { 1.0 } else { 0.0 };
        assert_eq!(res_sel.work_grid_v2.debug.get("dn_selector_winner").copied(), Some(expected_win));

        // Case 4: No-blend non-dedup (`nom1_blend_weight = 0.0`) -> EXACTLY 2 BM calls & exact output parity with dummy-identical eager nom1!
        let (res_nb, m1_nb, bm_nb, _m2_nb) = run_case(1, 0.0, 0.0, false);
        assert_eq!(m1_nb, 0);
        assert_eq!(bm_nb, 2, "unblended non-dedup runs 2 candidates x 1 BM call = 2 BM calls");
        assert_eq!(res_nb.work_grid_v2.debug.get("dn_selector_score_diff").copied(), Some(diff_s));
        assert_eq!(res_nb.work_grid_v2.debug.get("dn_selector_winner").copied(), Some(expected_win));
        assert_eq!(res_sel.work_grid_v2.beats_sec, res_nb.work_grid_v2.beats_sec);
        assert_eq!(res_sel.work_grid_v2.downbeat_indices, res_nb.work_grid_v2.downbeat_indices);
        assert_eq!(res_sel.work_grid_v2.metre_segments, res_nb.work_grid_v2.metre_segments);

        // Case 4b: Verify lazy nom1 executes ONLY on winner seq_len & matches exact eager-blend output!
        {
            let mut cfg = RuntimeConfig::v1_2_0_default();
            cfg.reconciler.dn_selector_ambig_thresh = 0.0;
            cfg.beat_metre.nom1_blend_weight = 0.35;
            let ns: Vec<NoteEvent> = (0..48)
                .map(|i| NoteEvent {
                    onset_sec: 0.16 * i as f64,
                    offset_sec: 0.16 * i as f64 + 0.14,
                    pitch: if i % 4 == 0 { 48 } else { 60 + (i % 5) },
                    velocity: if i % 2 == 0 { 95 } else { 70 },
                    note_id: format!("p_{i}"),
                })
                .collect();
            let run_parity = |w_nom1: f64, preblend: bool| -> (PipelineResult, Vec<(bool, f32)>) {
                let mut c = cfg.clone();
                c.beat_metre.nom1_blend_weight = w_nom1;
                let eng = Engine::try_new(c.clone()).unwrap();
                let mut sc = SessionConfig::from_runtime_config(&c);
                sc.mode = SessionMode::GridOnly;
                sc.has_model2 = true;
                let mut sess = eng
                    .session_infer_grid(sc, ns.clone(), Vec::new(), Vec::new())
                    .unwrap();
                let mut bm_log: Vec<(bool, f32)> = Vec::new();
                loop {
                    match sess.next().unwrap() {
                        NextAction::Done => break,
                        NextAction::Cancelled => panic!("cancelled"),
                        NextAction::RunModel(req) => {
                            let out = match req.model_kind {
                                ModelKind::Model1Long => make_m1_long_out(&req, 1),
                                ModelKind::BeatMetre => {
                                    // Detect nom1 pass: in rich_138 features, M1-flag sits at channel 116 (xbm[32]).
                                    let d = req.feature_dim;
                                    let is_nom1 = req.x[116] == 0.0;
                                    let sig = req.x.iter().take(d).copied().sum::<f32>();
                                    bm_log.push((is_nom1, sig));
                                    let bs = req.batch_size;
                                    let sl = req.seq_len;
                                    // Distinct full vs nom1 downbeat logits to verify exact 0.65/0.35 probability blend
                                    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
                                    let p_blend = (0.65 * sig(1.2) + 0.35 * sig(-0.8)).clamp(1e-6, 1.0 - 1e-6);
                                    let full_v = if preblend { (p_blend / (1.0 - p_blend)).ln() as f32 } else { 1.2_f32 };
                                    let db_val = if is_nom1 { -0.8_f32 } else { full_v };
                                    ModelOutputs::BeatMetre {
                                        downbeat_logits: vec![db_val; bs * sl],
                                        grouping_logits: vec![0.0_f32; bs * sl * NUM_PULSE_GROUPINGS],
                                        written_ts_logits: vec![0.0_f32; bs * sl * NUM_WRITTEN_TS],
                                        octave_logits: vec![0.0_f32; bs * sl * 3],
                                        phase_logits: None,
                                    }
                                }
                                _ => make_dummy_output(&req),
                            };
                            sess.submit(req.request_id, out).unwrap();
                        }
                    }
                }
                (sess.take_result().unwrap(), bm_log)
            };
            let (res_lazy, log_lazy) = run_parity(0.35, false);
            assert_eq!(log_lazy.len(), 3);
            assert!(!log_lazy[0].0 && !log_lazy[1].0 && log_lazy[2].0, "expected [full0, full1, nom1_winner], got {log_lazy:?}");
            // Note selector saw unblended full (1.2); refine saw 0.65*1.2 + 0.35*(-0.8) = 0.50.
            // Compare refine score against w_nom1=0.0 fed the exact preblended 0.50 logit (same winner).
            let (res_eager_ref, log_ref) = run_parity(0.0, true);
            assert_eq!(log_ref.len(), 2);
            assert_eq!(res_lazy.work_grid_v2.debug.get("dn_selector_winner"), res_eager_ref.work_grid_v2.debug.get("dn_selector_winner"));
            assert_eq!(res_lazy.work_grid_v2.beats_sec, res_eager_ref.work_grid_v2.beats_sec);
            assert_eq!(res_lazy.work_grid_v2.downbeat_indices, res_eager_ref.work_grid_v2.downbeat_indices);
            assert_eq!(res_lazy.work_grid_v2.metre_segments, res_eager_ref.work_grid_v2.metre_segments);
            let sc_lazy = res_lazy.work_grid_v2.debug["bm_const_score"];
            let sc_ref = res_eager_ref.work_grid_v2.debug["bm_const_score"];
            assert!((sc_lazy - sc_ref).abs() < 1e-6, "lazy={sc_lazy} vs eager_ref={sc_ref}");
        }

        // Case 5: NaN BeatMetre output must NOT crash session; abstains to primary with dn_selector_error=1.0!
        let (res_nan, _, _, _) = run_case(1, 0.0, 0.35, true);
        assert_eq!(res_nan.work_grid_v2.debug.get("dn_selector_error").copied(), Some(1.0));
        assert_eq!(res_nan.work_grid_v2.debug.get("dn_selector_winner").copied(), Some(0.0));
        assert_eq!(res_nan.work_grid_v2.debug.get("dn_selector_mlp_ran").copied(), Some(0.0));

        // Case 6: auto_slow triggered (bin 52 tail mass) completes cleanly with valid finite monotonic beats!
        let (res_slow, m1_sl, _, _) = run_case(2, 0.0, 0.35, false);
        assert_eq!(m1_sl, 0);
        assert_eq!(res_slow.work_grid_v2.debug.get("dn_selector_ran").copied(), Some(1.0));
        assert!(res_slow.work_grid_v2.beats_sec.iter().all(|b| b.is_finite()));
        assert!(res_slow.work_grid_v2.beats_sec.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn v1_2_0_dn_selector_win1_fallback_runs_lazy_nom1_on_both_and_sets_error() {
        use score_domain::vocabulary::NUM_IBI_BINS_55;

        let mut cfg = RuntimeConfig::v1_2_0_default();
        cfg.reconciler.dn_selector_ambig_thresh = 0.0;
        cfg.beat_metre.nom1_blend_weight = 0.35;
        let engine = Engine::try_new(cfg.clone()).unwrap();
        let mut scfg = SessionConfig::from_runtime_config(&cfg);
        scfg.mode = SessionMode::GridOnly;
        scfg.has_model2 = true;
        let notes: Vec<NoteEvent> = (0..48)
            .map(|i| NoteEvent {
                onset_sec: 0.30 * i as f64,
                offset_sec: 0.30 * i as f64 + 0.24,
                pitch: if i % 4 == 0 { 48 } else { 60 + (i % 5) },
                velocity: if i % 2 == 0 { 95 } else { 70 },
                note_id: format!("fb_{i}"),
            })
            .collect();
        let mut sess = engine
            .session_infer_grid(scfg, notes, Vec::new(), Vec::new())
            .unwrap();

        let mut bm_log: Vec<(bool, usize)> = Vec::new();
        let mut injected: Option<(f64, usize, usize)> = None;
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("cancelled"),
                NextAction::RunModel(req) => {
                    let out = match req.model_kind {
                        ModelKind::Model1Long => {
                            let bs = req.batch_size;
                            let sl = req.seq_len;
                            let tw = sl / 2;
                            let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
                            let mut ibi = vec![-6.0_f32; bs * sl * NUM_IBI_BINS_55];
                            for b in 0..bs {
                                for f in 0..sl {
                                    ev[(b * sl + f) * NUM_EVENT_CLASSES] = 4.5;
                                }
                                for f in (0..sl).step_by(15) {
                                    let idx = (b * sl + f) * NUM_EVENT_CLASSES;
                                    let step = f / 15;
                                    if step % 2 == 0 {
                                        ev[idx] = 0.0;
                                        ev[idx + if (step / 2) % 4 == 0 { 2 } else { 1 }] = 3.0;
                                    } else {
                                        ev[idx] = 4.5;
                                        ev[idx + 1] = 3.5;
                                    }
                                }
                                for f in 0..sl {
                                    ibi[(b * sl + f) * NUM_IBI_BINS_55 + 11] = 4.0;
                                    ibi[(b * sl + f) * NUM_IBI_BINS_55 + 23] = 4.2;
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
                            let is_nom1 = req.x[116] == 0.0;
                            let n_valid = req.valid_mask.iter().filter(|&&m| m > 0.5).count();
                            let cand_i = sess.test_pending_bm_cand_idx();
                            bm_log.push((is_nom1, n_valid));
                            if !is_nom1 && cand_i == Some(1) {
                                // Inject a Downbeat lock matching candidate 0 only (>55ms from all
                                // candidate 1 beats) right before full1 completes, so `finish_dn_selector`
                                // runs lazy nom1 on winner 1, fails refinement on 1, then falls back to
                                // lazy nom1 + refinement on candidate 0.
                                injected = sess.test_inject_dn_fallback_downbeat_lock();
                                assert!(
                                    injected.is_some(),
                                    "expected distinct beats between candidate 0 and 1"
                                );
                            }
                            let bs = req.batch_size;
                            let sl = req.seq_len;
                            let mut db = vec![-4.0_f32; bs * sl];
                            let mut grp = vec![-2.5_f32; bs * sl * NUM_PULSE_GROUPINGS];
                            let mut wts = vec![-2.5_f32; bs * sl * NUM_WRITTEN_TS];
                            let mut oct = vec![-4.0_f32; bs * sl * 3];
                            for b in 0..bs {
                                for i in 0..sl {
                                    if cand_i == Some(0) && !is_nom1 {
                                        db[b * sl + i] = if i % 4 == 0 { 0.8 } else { -0.8 };
                                        oct[(b * sl + i) * 3 + 2] = 5.0;
                                        grp[(b * sl + i) * NUM_PULSE_GROUPINGS + 2] = 0.5;
                                        wts[(b * sl + i) * NUM_WRITTEN_TS] = 0.5;
                                    } else {
                                        db[b * sl + i] = if i % 4 == 0 { 4.5 } else { -4.5 };
                                        oct[(b * sl + i) * 3 + 1] = 5.0;
                                        grp[(b * sl + i) * NUM_PULSE_GROUPINGS + 2] = 4.0;
                                        wts[(b * sl + i) * NUM_WRITTEN_TS] = 4.0;
                                    }
                                }
                            }
                            ModelOutputs::BeatMetre {
                                downbeat_logits: db,
                                grouping_logits: grp,
                                written_ts_logits: wts,
                                octave_logits: oct,
                                phase_logits: None,
                            }
                        }
                        _ => make_dummy_output(&req),
                    };
                    sess.submit(req.request_id, out).unwrap();
                }
            }
        }

        let (_lock_t, n0, n1) = injected.expect("fallback lock should have been injected");
        let res = sess.take_result().unwrap();
        let diff = res.work_grid_v2.debug["dn_selector_score_diff"];
        assert!(
            diff >= score_rhythm::LEVEL_SELECTOR_TAU,
            "fixture must initially pick win_idx == 1, got diff={diff}"
        );
        assert_eq!(
            bm_log,
            vec![(false, n0), (false, n1), (true, n1), (true, n0)],
            "expected [full0, full1, nom1_for_1, nom1_for_0], got {bm_log:?}"
        );
        assert_eq!(res.work_grid_v2.debug.get("dn_selector_ran").copied(), Some(1.0));
        assert_eq!(res.work_grid_v2.debug.get("dn_selector_mlp_ran").copied(), Some(1.0));
        assert_eq!(res.work_grid_v2.debug.get("dn_selector_dedup_skip").copied(), Some(0.0));
        assert_eq!(res.work_grid_v2.debug.get("dn_selector_winner").copied(), Some(0.0));
        assert_eq!(res.work_grid_v2.debug.get("dn_selector_error").copied(), Some(1.0));
        assert_eq!(res.work_grid_v2.beats_sec.len(), n0);
    }

    #[test]
    fn legacy_runtime_config_json_omitting_bm_calibration_defaults_to_identity() {
        let mut legacy_val: serde_json::Value =
            serde_json::to_value(RuntimeConfig::v1_2_0_default()).unwrap();
        let bm_obj = legacy_val
            .get_mut("beat_metre")
            .and_then(|v| v.as_object_mut())
            .unwrap();
        bm_obj.remove("downbeat_logit_bias");
        bm_obj.remove("downbeat_logit_temp");
        let parsed: RuntimeConfig = serde_json::from_value(legacy_val).unwrap();
        assert_eq!(parsed.beat_metre.downbeat_logit_bias, 0.0);
        assert_eq!(parsed.beat_metre.downbeat_logit_temp, 1.0);
        parsed
            .validate()
            .expect("legacy JSON without calibration should validate");

        // Also deserialize legacy config omitting entire beat_metre section
        let mut no_bm_val: serde_json::Value =
            serde_json::to_value(RuntimeConfig::v1_1_0_default()).unwrap();
        no_bm_val.as_object_mut().unwrap().remove("beat_metre");
        let parsed_no_bm: RuntimeConfig = serde_json::from_value(no_bm_val).unwrap();
        assert_eq!(parsed_no_bm.beat_metre.nom1_blend_weight, 0.0);
        assert_eq!(parsed_no_bm.beat_metre.downbeat_logit_bias, 0.0);
        assert_eq!(parsed_no_bm.beat_metre.downbeat_logit_temp, 1.0);
        parsed_no_bm
            .validate()
            .expect("legacy JSON without beat_metre section should validate");
    }

    #[test]
    fn v2_0_0_session_rejects_missing_phase_and_ottava_outputs() {
        let cfg = RuntimeConfig::v2_0_0_default();
        let scfg = SessionConfig::from_runtime_config(&cfg);
        let eng = Engine::new(cfg);
        let (notes, pedals) = make_synthetic_notes();
        let mut sess = eng
            .session_from_events(scfg, notes, pedals, Vec::new())
            .unwrap();

        let mut tested_missing_phase = false;
        let mut tested_missing_ottava = false;
        loop {
            match sess.next().unwrap() {
                NextAction::Done => break,
                NextAction::Cancelled => panic!("unexpected cancel"),
                NextAction::RunModel(req) => {
                    let bs = req.batch_size;
                    let sl = req.seq_len;
                    let req_id = req.request_id;
                    if req.model_kind == ModelKind::BeatMetre && !tested_missing_phase {
                        tested_missing_phase = true;
                        let bad = ModelOutputs::BeatMetre {
                            downbeat_logits: vec![0.0; bs * sl],
                            grouping_logits: vec![0.0; bs * sl * NUM_PULSE_GROUPINGS],
                            written_ts_logits: vec![0.0; bs * sl * NUM_WRITTEN_TS],
                            octave_logits: vec![0.0; bs * sl * 3],
                            phase_logits: None,
                        };
                        let err = sess.submit(req_id, bad).unwrap_err();
                        assert!(err.to_string().contains("phase_logits"), "{err}");
                        // Pending request must be preserved after rejection.
                        match sess.next().unwrap() {
                            NextAction::RunModel(retry_req) => assert_eq!(retry_req.request_id, req_id),
                            other => panic!("expected preserved request, got {other:?}"),
                        }
                    } else if req.model_kind == ModelKind::Model2Pass2 && !tested_missing_ottava {
                        tested_missing_ottava = true;
                        let bad = ModelOutputs::Model2Pass2 {
                            duration_logits: vec![0.0; bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES],
                            voice_logits: vec![0.0; bs * M2_WINDOW_NOTES * (M2_WINDOW_NOTES + 2)],
                            ottava_logits: None,
                        };
                        let err = sess.submit(req_id, bad).unwrap_err();
                        assert!(err.to_string().contains("ottava_logits"), "{err}");
                        match sess.next().unwrap() {
                            NextAction::RunModel(retry_req) => assert_eq!(retry_req.request_id, req_id),
                            other => panic!("expected preserved request, got {other:?}"),
                        }
                    }
                    let good = match req.model_kind {
                        ModelKind::Model1Long => {
                            let tw = sl / 2;
                            let mut ev = vec![0.0_f32; bs * sl * NUM_EVENT_CLASSES];
                            let mut ibi = vec![-6.0_f32; bs * sl * score_domain::vocabulary::NUM_IBI_BINS_55];
                            for b in 0..bs {
                                for f in (0..sl).step_by(25) {
                                    ev[(b * sl + f) * NUM_EVENT_CLASSES + if (f / 25) % 4 == 0 { 2 } else { 1 }] = 6.0;
                                }
                                for f in 0..sl {
                                    ibi[(b * sl + f) * score_domain::vocabulary::NUM_IBI_BINS_55 + 20] = 6.0;
                                }
                            }
                            ModelOutputs::Model1 {
                                event_logits: ev,
                                ibi_logits: ibi,
                                phase_sc: vec![0.0; bs * sl * 2],
                                subframe: vec![0.0; bs * sl],
                                subbeat_logits: Some(vec![0.0; bs * sl]),
                                grouping_logits: vec![0.0; bs * tw * NUM_PULSE_GROUPINGS],
                                written_ts_logits: vec![0.0; bs * tw * NUM_WRITTEN_TS],
                                ts_change_logits: vec![-5.0; bs * tw],
                            }
                        }
                        ModelKind::BeatMetre => {
                            let mut ph = vec![-4.0_f32; bs * sl * 8];
                            for b in 0..bs {
                                for i in 0..sl {
                                    ph[(b * sl + i) * 8 + (i % 4)] = 4.0;
                                }
                            }
                            ModelOutputs::BeatMetre {
                                downbeat_logits: vec![0.0; bs * sl],
                                grouping_logits: vec![0.0; bs * sl * NUM_PULSE_GROUPINGS],
                                written_ts_logits: vec![0.0; bs * sl * NUM_WRITTEN_TS],
                                octave_logits: vec![0.0; bs * sl * 3],
                                phase_logits: Some(ph),
                            }
                        }
                        ModelKind::Model2Pass1 => ModelOutputs::Model2Pass1 {
                            onset_logits: vec![0.0; bs * sl * NUM_ONSET_CLASSES],
                            staff_logits: vec![0.0; bs * sl * 2],
                            scale_logits: vec![0.0; bs * 3],
                            hidden: None,
                        },
                        ModelKind::Model2Pass2 => ModelOutputs::Model2Pass2 {
                            duration_logits: vec![0.0; bs * M2_WINDOW_NOTES * NUM_DURATION_CLASSES],
                            voice_logits: vec![0.0; bs * M2_WINDOW_NOTES * (M2_WINDOW_NOTES + 2)],
                            ottava_logits: Some(vec![0.0; bs * M2_WINDOW_NOTES * NUM_OTTAVA_CLASSES]),
                        },
                        ModelKind::Model1 => panic!("v2.0.0 must not request Model1"),
                    };
                    sess.submit(req_id, good).unwrap();
                }
            }
        }
        assert!(tested_missing_phase && tested_missing_ottava);
    }
}

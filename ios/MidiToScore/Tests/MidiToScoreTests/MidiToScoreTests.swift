import CMidiToScore
@testable import MidiToScore
import XCTest

final class MidiToScoreTests: XCTestCase {
    func testABIVersionMatchesHeader() {
        XCTAssertEqual(MidiToScore.abiVersion, MTS_ABI_VERSION)
        XCTAssertEqual(MidiToScore.abiVersion, 1)
    }

    func testReEngraveOptionsEncodingUsesSnakeCaseKeys() throws {
        let opts = ReEngraveOptions(
            simplify: .easy,
            maxBarVelDiff: 12.5,
            title: "Nocturne",
            composer: "Chopin"
        )
        let data = try JSONEncoder().encode(opts)
        let json = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertTrue(json.contains("\"simplify\":\"easy\""))
        XCTAssertTrue(json.contains("\"max_bar_vel_diff\":12.5"))
        XCTAssertTrue(json.contains("\"title\":\"Nocturne\""))
        XCTAssertTrue(json.contains("\"composer\":\"Chopin\""))
    }

    /// A real result from the C engine without any model: an empty piece finishes without
    /// inference, so it holds no metre outputs; also exercises `ScoreResult.engrave` end to end.
    func testRepeatOptionsEncodeOnlyWhatIsSet() throws {
        let off = ReEngraveOptions(detectRepeats: false)
        let offJSON = try XCTUnwrap(String(data: JSONEncoder().encode(off), encoding: .utf8))
        XCTAssertEqual(offJSON, "{\"detect_repeats\":false}")
        let cfg = ReEngraveOptions(repeatConfig: RepeatConfig(minBars: 8, pitchF1Thresh: 0.95))
        let cfgJSON = try XCTUnwrap(String(data: JSONEncoder().encode(cfg), encoding: .utf8))
        XCTAssertTrue(cfgJSON.contains("\"min_bars\":8"))
        XCTAssertTrue(cfgJSON.contains("\"pitch_f1_thresh\":0.95"))
        XCTAssertFalse(cfgJSON.contains("max_volta_bars"))
        XCTAssertFalse(cfgJSON.contains("detect_repeats"))
    }

    func testEngravingLayoutDecodes() throws {
        let json = """
        {"schema_version":1,"divisions":24,"folded":true,
         "printed_measures":[{"number":1,"implicit":false,"time_signature":"4/4",
           "clefs":["treble","bass"],"source_measure":1,
           "passes":[{"pass_index":1,"unfolded_measure":1,"start_sec":0.0,"end_sec":2.0},
                     {"pass_index":2,"unfolded_measure":9,"start_sec":16.0,"end_sec":18.0}]}],
         "measure_map":[],"repeat_map":{"schema_version":1,"folded":true},
         "notes":[{"index":0,"measure_index":0,"measure":1,"staff":1,"voice":1,"onset_div":0,
           "duration_div":24,"pitch":61,"step":"C","alter":1,"octave":4,"grace":false,
           "chord":false,"tie_start":false,"tie_stop":false,"note_index":3,"note_id":"n3"}]}
        """
        let layout = try JSONDecoder().decode(EngravingLayout.self, from: Data(json.utf8))
        XCTAssertTrue(layout.folded)
        XCTAssertEqual(layout.printedMeasures[0].passes.map(\.unfoldedMeasure), [1, 9])
        XCTAssertEqual(layout.printedMeasures[0].clefs, ["treble", "bass"])
        XCTAssertEqual(layout.notes?.first?.noteId, "n3")
    }

    /// A real result from the C engine without any model: an empty piece finishes without
    /// inference. Exercises `ScoreResult.engrave` end to end.
    private func emptyPieceResult() throws -> ScoreResult {
        var engine: OpaquePointer?
        XCTAssertEqual(mts_engine_create(nil, &engine), MTS_STATUS_OK.rawValue)
        let eng = try XCTUnwrap(engine)
        defer { mts_engine_destroy(eng) }
        var session: OpaquePointer?
        XCTAssertEqual(
            mts_session_from_events(eng, nil, 0, nil, 0, nil, 0, nil, &session),
            MTS_STATUS_OK.rawValue
        )
        let sess = try XCTUnwrap(session)
        defer { mts_session_destroy(sess) }
        var action = MTS_NextAction()
        XCTAssertEqual(mts_session_next(sess, &action), MTS_STATUS_OK.rawValue)
        XCTAssertEqual(action.kind, MTS_ACTION_DONE.rawValue)
        mts_next_action_release(&action)
        var result: OpaquePointer?
        XCTAssertEqual(mts_session_take_result(sess, &result), MTS_STATUS_OK.rawValue)
        return try ScoreResult(handle: try XCTUnwrap(result))
    }

    func testMetreEvidenceThroughTheCEngine() throws {
        let result = try emptyPieceResult()
        XCTAssertThrowsError(try result.metreEvidence(startSec: 2.0, endSec: 1.0)) { error in
            guard case MidiToScoreError.invalidArgument(let msg) = error else {
                return XCTFail("expected invalidArgument, got \(error)")
            }
            XCTAssertTrue(msg.contains("end > start"), msg)
        }
        XCTAssertThrowsError(try result.metreEvidence(startSec: 0.0, endSec: 1.0)) { error in
            guard case MidiToScoreError.invalidState(let msg) = error else {
                return XCTFail("expected invalidState, got \(error)")
            }
            XCTAssertFalse(msg.isEmpty)
        }
    }

    func testMetreEvidenceDecodesSnakeCaseJSON() throws {
        let json = """
        {"schema_version":1,"source":"beat_metre","start_sec":12.0,"end_sec":40.5,
         "sample_count":64,"sample_unit":"beat",
         "written_ts":[{"id":1,"label":"3/4","probability":0.71},{"id":3,"label":"6/8","probability":0.22}],
         "pulse_grouping":[{"id":1,"label":"3-sim","probability":0.69}]}
        """
        let ev = try JSONDecoder().decode(MetreEvidence.self, from: Data(json.utf8))
        XCTAssertEqual(ev.schemaVersion, 1)
        XCTAssertEqual(ev.source, "beat_metre")
        XCTAssertEqual(ev.startSec, 12.0)
        XCTAssertEqual(ev.endSec, 40.5)
        XCTAssertEqual(ev.sampleCount, 64)
        XCTAssertEqual(ev.sampleUnit, "beat")
        XCTAssertEqual(ev.writtenTS.map(\.label), ["3/4", "6/8"])
        XCTAssertEqual(ev.writtenTS[0].id, 1)
        XCTAssertEqual(ev.writtenTS[0].probability, 0.71, accuracy: 1e-12)
        XCTAssertEqual(ev.pulseGrouping.first?.label, "3-sim")

        let empty = """
        {"schema_version":1,"source":"model1","start_sec":0.0,"end_sec":1.0,
         "sample_count":0,"sample_unit":"token_25hz","written_ts":[],"pulse_grouping":[]}
        """
        let ev0 = try JSONDecoder().decode(MetreEvidence.self, from: Data(empty.utf8))
        XCTAssertEqual(ev0.sampleCount, 0)
        XCTAssertTrue(ev0.writtenTS.isEmpty)
        XCTAssertTrue(ev0.pulseGrouping.isEmpty)
    }

    func testEngraveRequestEncodesOptionsLikeReEngrave() throws {
        var opts = ReEngraveOptions(simplify: .clean, maxBarVelDiff: 27.0 / 7.0, title: "T")
        opts.repeatConfig = RepeatConfig(minMeanNotesPerBar: 27.0 / 7.0)
        let sortedEncoder = JSONEncoder()
        sortedEncoder.outputFormatting = .sortedKeys
        let plain = try XCTUnwrap(String(data: try sortedEncoder.encode(opts), encoding: .utf8))
        let without = try XCTUnwrap(
            String(data: try sortedEncoder.encode(EngraveRequest(options: opts, includeNotes: false)), encoding: .utf8)
        )
        XCTAssertEqual(without, plain)
        let with = try XCTUnwrap(
            String(data: try JSONEncoder().encode(EngraveRequest(options: opts, includeNotes: true)), encoding: .utf8)
        )
        XCTAssertTrue(with.contains("\"include_notes\":true"))
        // Every value is printed exactly as for reEngrave.
        let decoded = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(with.utf8)) as? [String: Any])
        XCTAssertEqual(decoded.count, (try JSONSerialization.jsonObject(with: Data(plain.utf8)) as! [String: Any]).count + 1)
        XCTAssertTrue(with.contains(String(27.0 / 7.0)), with)
        XCTAssertTrue(plain.contains(String(27.0 / 7.0)), plain)
    }

    func testEngraveMatchesReEngraveAndDescribesTheDocument() throws {
        let result = try emptyPieceResult()
        let plain = try result.reEngrave(options: .init(title: "Empty"))
        let withNotes = try result.engrave(options: .init(title: "Empty"), includeNotes: true)
        XCTAssertEqual(withNotes.musicXML, plain)
        XCTAssertEqual(withNotes.layout.schemaVersion, 1)
        XCTAssertEqual(withNotes.layout.divisions, 24)
        XCTAssertEqual(
            withNotes.layout.printedMeasures.count,
            plain.components(separatedBy: "<measure ").count - 1
        )
        XCTAssertEqual(withNotes.layout.notes, [])
        let withoutNotes = try result.engrave(options: .init(title: "Empty"))
        XCTAssertNil(withoutNotes.layout.notes)
        XCTAssertFalse(withoutNotes.layoutJSON.contains("\"notes\""))
        let unfolded = try result.engrave(options: .init(detectRepeats: false))
        XCTAssertFalse(unfolded.layout.folded)
        XCTAssertThrowsError(
            try result.engrave(options: .init(detectRepeats: false, repeatConfig: RepeatConfig(minBars: 8)))
        )
    }

    func testCBridgeBufferAllocViewAndRelease() throws {
        var buf: OpaquePointer?
        var shape: [UInt64] = [1, 4, 3]
        let rc = shape.withUnsafeBufferPointer { sPtr in
            mts_buffer_alloc_f32(UInt32(shape.count), sPtr.baseAddress, &buf)
        }
        XCTAssertEqual(rc, Int32(MTS_STATUS_OK.rawValue))
        guard let handle = buf else {
            XCTFail("expected allocated MTS_Buffer")
            return
        }
        defer { mts_buffer_release(handle) }

        var view = MTS_TensorView()
        XCTAssertEqual(mts_buffer_view(handle, &view), Int32(MTS_STATUS_OK.rawValue))
        XCTAssertEqual(view.dtype, MTS_DTYPE_F32)
        XCTAssertEqual(view.rank, 3)
        XCTAssertEqual(view.shape.0, 1)
        XCTAssertEqual(view.shape.1, 4)
        XCTAssertEqual(view.shape.2, 3)
        XCTAssertEqual(view.strides.0, 12)
        XCTAssertEqual(view.strides.1, 3)
        XCTAssertEqual(view.strides.2, 1)
    }

    func testNotationLockKindsMatchHeader() {
        XCTAssertEqual(LockKind.keyMajor.rawValue, MTS_LOCK_KEY_MAJOR.rawValue)
        XCTAssertEqual(LockKind.keyMinor.rawValue, MTS_LOCK_KEY_MINOR.rawValue)
        XCTAssertEqual(LockKind.clefTreble.rawValue, MTS_LOCK_CLEF_TREBLE.rawValue)
        XCTAssertEqual(LockKind.clefBass.rawValue, MTS_LOCK_CLEF_BASS.rawValue)
        XCTAssertEqual(
            [LockKind.keyMajor, .keyMinor, .clefTreble, .clefBass].map(\.rawValue), [6, 7, 8, 9]
        )
        XCTAssertTrue(LockKind.keyMajor.isNotation)
        XCTAssertFalse(LockKind.writtenTS.isNotation)
    }

    func testNotationLockConstructorsEncodeToCLocks() {
        let key = UserOverrideLock.key(fifths: -3, minor: true, start: 4.0, end: 9.5).makeCLock()
        XCTAssertEqual(key.kind, 7)
        XCTAssertEqual(key.time_sec, 4.0)
        XCTAssertEqual(key.has_end_time, 1)
        XCTAssertEqual(key.end_time_sec, 9.5)
        XCTAssertEqual(key.has_int_value, 1)
        XCTAssertEqual(key.int_value, -3)
        XCTAssertEqual(key.has_float_value, 0)

        let major = UserOverrideLock.key(fifths: 2, start: 0).makeCLock()
        XCTAssertEqual(major.kind, 6)
        XCTAssertEqual(major.has_end_time, 0)

        let treble = UserOverrideLock.clef(staff: 2, treble: true, start: 1.5).makeCLock()
        XCTAssertEqual(treble.kind, 8)
        XCTAssertEqual(treble.int_value, 2)
        XCTAssertEqual(treble.has_end_time, 0)
        let bass = UserOverrideLock.clef(staff: 1, treble: false, start: 1.5, end: 2.5).makeCLock()
        XCTAssertEqual(bass.kind, 9)
        XCTAssertEqual(bass.int_value, 1)
        XCTAssertEqual(bass.end_time_sec, 2.5)

        // Codable round trip keeps the lock intact
        let lock = UserOverrideLock.key(fifths: -5, start: 3.0, end: 7.0)
        let data = try? JSONEncoder().encode(lock)
        XCTAssertNotNil(data)
        let back = data.flatMap { try? JSONDecoder().decode(UserOverrideLock.self, from: $0) }
        XCTAssertEqual(back, lock)
    }

    func testNotationLocksAreValidatedByTheEngine() throws {
        var engine: OpaquePointer?
        XCTAssertEqual(mts_engine_create(nil, &engine), Int32(MTS_STATUS_OK.rawValue))
        let eng = try XCTUnwrap(engine)
        defer { mts_engine_destroy(eng) }

        var notes: [MTS_NoteEvent] = []
        var ids: [UnsafeMutablePointer<CChar>] = []
        defer { ids.forEach { free($0) } }
        for i in 0..<8 {
            let id = strdup("n\(i)")!
            ids.append(id)
            notes.append(
                MTS_NoteEvent(
                    onset_sec: 0.5 * Double(i), offset_sec: 0.5 * Double(i) + 0.4,
                    pitch: 60, velocity: 80, note_id: UnsafePointer(id)))
        }

        func create(_ locks: [UserOverrideLock]) -> (Int32, OpaquePointer?) {
            let cLocks = locks.map { $0.makeCLock() }
            var session: OpaquePointer?
            let rc = cLocks.withUnsafeBufferPointer { lb in
                mts_session_from_events(
                    eng, notes, UInt32(notes.count), nil, 0, lb.baseAddress, UInt32(lb.count),
                    nil, &session)
            }
            return (rc, session)
        }

        let ok = create([.key(fifths: -2, start: 0, end: 3), .clef(staff: 2, treble: true, start: 1)])
        XCTAssertEqual(ok.0, Int32(MTS_STATUS_OK.rawValue))
        XCTAssertNotNil(ok.1)
        ok.1.map { mts_session_destroy($0) }

        let invalid: [[UserOverrideLock]] = [
            [.key(fifths: 8, start: 0)],
            [.key(fifths: -8, minor: true, start: 0)],
            [.clef(staff: 3, treble: false, start: 0)],
            [.key(fifths: 1, start: 2, end: 2)],
            [.key(fifths: 1, start: 0, end: 5), .key(fifths: 2, minor: true, start: 4)],
        ]
        for locks in invalid {
            let r = create(locks)
            XCTAssertEqual(r.0, Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue), "\(locks)")
            XCTAssertNil(r.1)
        }
    }

    private func decodeMetadata(_ extra: String) throws -> ScoreMetadataPayload {
        let json = """
        {"model2_decoded":true,"model2_two_pass":true,"scale_probs":null,"num_segments":1,
         "pickup_quarters":0.0,"bar_start_quarters":[0.0,4.0],"measure_map":[],
         "trim_offset_sec":0.65\(extra)}
        """
        return try JSONDecoder().decode(ScoreMetadataPayload.self, from: Data(json.utf8))
    }

    func testScoreMetadataDecodesWithAndWithoutNotationLocks() throws {
        // legacy payload: neither field present
        let legacy = try decodeMetadata("")
        XCTAssertNil(legacy.notationLocks)
        XCTAssertNil(legacy.clefLocks)

        let withLocks = try decodeMetadata("""
        ,"notation_locks":[
          {"kind":"key_major","fifths":-5,"time_sec":4.0,"end_time_sec":8.0,"start_bar":2,"end_bar":4},
          {"kind":"clef_treble","staff":2,"time_sec":4.0,"start_bar":2,"end_bar":7},
          {"kind":"clef_bass","staff":1,"time_sec":100.0,"no_bars":true}],
         "clef_locks":{"2":[{"start_bar":2,"end_bar":7,"clef":"treble"}]}
        """)
        let locks = try XCTUnwrap(withLocks.notationLocks)
        XCTAssertEqual(locks.count, 3)
        XCTAssertEqual(locks[0].kind, "key_major")
        XCTAssertEqual(locks[0].fifths, -5)
        XCTAssertEqual(locks[0].endTimeSec, 8.0)
        XCTAssertEqual(locks[0].startBar, 2)
        XCTAssertEqual(locks[0].endBar, 4)
        XCTAssertNil(locks[0].noBars)
        XCTAssertEqual(locks[1].staff, 2)
        XCTAssertNil(locks[1].endTimeSec)
        XCTAssertEqual(locks[2].noBars, true)
        XCTAssertNil(locks[2].startBar)
        let clefs = try XCTUnwrap(withLocks.clefLocks)
        XCTAssertEqual(clefs["2"], [ClefLockRange(startBar: 2, endBar: 7, clef: "treble")])
    }

    func testModel1LongSlotAndBucketContractRouting() {
        XCTAssertEqual(ModelSlot.model1Long.rawValue, UInt32(MTS_MODEL_MODEL1_LONG.rawValue))
        XCTAssertEqual(ModelSlot.model1Long.rawValue, 5)
        XCTAssertEqual(ModelSlot.model1Long.contractKey, "model1_long_beat_tracker")
        XCTAssertEqual(ModelSlot.model1Long.defaultCoreMLPackageStem, "MidiToScore_BeatTrackerLong")
    }

    func testStandaloneV11RuntimeConfigMetaDecodesWithoutModel1() throws {
        let json = """
        {
          "model1": {
            "model1_long_enabled": true,
            "long_blend_weight": 0.0
          },
          "models": {
            "model1_long_beat_tracker:XS": {
              "file": "model1_long_XS.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask", "ev_feats", "ev_times", "ev_mask"],
              "output_names": ["event_logits", "grouping_logits", "ibi_logits", "phase_sc", "subbeat_logits", "subframe", "ts_change_logits", "written_ts_logits"]
            },
            "model2_pass1": {
              "file": "model2_pass1.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask"],
              "output_names": ["onset_logits", "scale_logits", "staff_logits"]
            },
            "model2_pass2": {
              "file": "model2_pass2.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask"],
              "output_names": ["duration_logits", "ottava_logits", "voice_logits"]
            }
          }
        }
        """
        let meta = try JSONDecoder().decode(RuntimeBundleConfigMeta.self, from: Data(json.utf8))
        XCTAssertEqual(meta.model1?.model1LongEnabled, true)
        XCTAssertEqual(meta.model1?.longBlendWeight, 0.0)
        XCTAssertNil(meta.models["model1_beat_tracker"])
        XCTAssertNotNil(meta.models["model1_long_beat_tracker:XS"])
    }

    func testStandaloneV200RuntimeConfigMetaDeclaresPhaseAndOttavaOutputs() throws {
        let json = """
        {
          "model1": {
            "model1_long_enabled": true,
            "long_blend_weight": 0.0
          },
          "models": {
            "model1_long_beat_tracker:XS": {
              "file": "model1_long_XS.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask", "ev_feats", "ev_times", "ev_mask"],
              "output_names": ["event_logits", "grouping_logits", "ibi_logits", "phase_sc", "subbeat_logits", "subframe", "ts_change_logits", "written_ts_logits"]
            },
            "beat_metre_transformer": {
              "file": "beat_metre_transformer.mlir",
              "compute_precision": "fp32",
              "input_names": ["x_beats", "valid_mask"],
              "output_names": ["downbeat_logits", "grouping_logits", "octave_logits", "phase_logits", "written_ts_logits"]
            },
            "model2_pass1": {
              "file": "model2_pass1.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask"],
              "output_names": ["onset_logits", "scale_logits", "staff_logits"]
            },
            "model2_pass2": {
              "file": "model2_pass2.mlir",
              "compute_precision": "fp16",
              "input_names": ["x", "valid_mask"],
              "output_names": ["duration_logits", "ottava_logits", "voice_logits"]
            }
          }
        }
        """
        let meta = try JSONDecoder().decode(RuntimeBundleConfigMeta.self, from: Data(json.utf8))
        let bm = try XCTUnwrap(meta.models["beat_metre_transformer"])
        XCTAssertEqual(bm.outputNames, ["downbeat_logits", "grouping_logits", "octave_logits", "phase_logits", "written_ts_logits"])
        let p2 = try XCTUnwrap(meta.models["model2_pass2"])
        XCTAssertEqual(p2.outputNames, ["duration_logits", "ottava_logits", "voice_logits"])
    }
}

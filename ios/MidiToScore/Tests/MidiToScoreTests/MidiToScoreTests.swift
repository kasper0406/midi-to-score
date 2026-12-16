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

    func testEngraveRequestEncodesOptionsLikeReEngrave() throws {
        var opts = ReEngraveOptions(simplify: .clean, maxBarVelDiff: 27.0 / 7.0, title: "T")
        opts.repeatConfig = RepeatConfig(minMeanNotesPerBar: 27.0 / 7.0)
        let plain = try XCTUnwrap(String(data: try JSONEncoder().encode(opts), encoding: .utf8))
        let without = try XCTUnwrap(
            String(data: try JSONEncoder().encode(EngraveRequest(options: opts, includeNotes: false)), encoding: .utf8)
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
}

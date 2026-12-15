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
    /// inference, so it holds no metre outputs.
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

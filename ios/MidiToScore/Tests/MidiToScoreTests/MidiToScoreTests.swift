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
}

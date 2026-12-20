import CMidiToScore
@preconcurrency import CoreML
import Foundation

public final class ScoreResult: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    public let musicXML: String?
    public let scoreJSON: String
    public let diagnosticsJSON: String

    internal init(handle: OpaquePointer) throws {
        self.handle = handle
        do {
            self.musicXML = try Self.readOptionalBorrowedString(handle: handle) { res, ptr, len in
                mts_result_musicxml(res, ptr, len)
            }
            self.scoreJSON = try Self.readRequiredBorrowedString(handle: handle) { res, ptr, len in
                mts_result_score_json(res, ptr, len)
            }
            self.diagnosticsJSON = try Self.readRequiredBorrowedString(handle: handle) { res, ptr, len in
                mts_result_diagnostics_json(res, ptr, len)
            }
        } catch {
            mts_result_destroy(handle)
            self.handle = nil
            throw error
        }
    }

    deinit {
        lock.lock()
        let ptr = handle
        handle = nil
        lock.unlock()
        if let ptr {
            mts_result_destroy(ptr)
        }
    }

    public func decodeScorePayload() throws -> ScorePayload {
        guard let data = scoreJSON.data(using: .utf8) else {
            throw MidiToScoreError.encodingError("scoreJSON is not valid UTF-8")
        }
        do {
            return try JSONDecoder().decode(ScorePayload.self, from: data)
        } catch {
            throw MidiToScoreError.encodingError("failed to decode ScorePayload: \(error)")
        }
    }

    public func decodeDiagnostics() throws -> DiagnosticsPayload {
        guard let data = diagnosticsJSON.data(using: .utf8) else {
            throw MidiToScoreError.encodingError("diagnosticsJSON is not valid UTF-8")
        }
        do {
            return try JSONDecoder().decode(DiagnosticsPayload.self, from: data)
        } catch {
            throw MidiToScoreError.encodingError("failed to decode DiagnosticsPayload: \(error)")
        }
    }

    /// Engrave with `options` and describe the result: printed measures with their recording
    /// times and clefs, and with `includeNotes` the source note of every written note.
    public func engrave(options: ReEngraveOptions = .init(), includeNotes: Bool = false) throws -> EngravedScore {
        // One JSONEncoder pass, so the options encode exactly as for `reEngrave` (a
        // JSONSerialization round trip could re-print floating-point values).
        let jsonData: Data
        do {
            jsonData = try JSONEncoder().encode(EngraveRequest(options: options, includeNotes: includeNotes))
        } catch {
            throw MidiToScoreError.encodingError("failed to encode ReEngraveOptions: \(error)")
        }
        guard let jsonString = String(data: jsonData, encoding: .utf8) else {
            throw MidiToScoreError.encodingError("failed to convert ReEngraveOptions JSON to UTF-8")
        }

        let (xml, layoutJSON): (String, String) = try jsonString.withCString { cOpts in
            lock.lock()
            defer { lock.unlock() }
            guard let res = handle else {
                throw MidiToScoreError.invalidState("ScoreResult handle already destroyed")
            }
            var xmlPtr: UnsafeMutablePointer<CChar>?
            var xmlLen: UInt64 = 0
            var layPtr: UnsafeMutablePointer<CChar>?
            var layLen: UInt64 = 0
            try CBridgeError.checkStatus(
                mts_result_engrave(res, cOpts, &xmlPtr, &xmlLen, &layPtr, &layLen)
            ) {
                mts_result_last_error(res)
            }
            defer {
                mts_string_free(xmlPtr)
                mts_string_free(layPtr)
            }
            guard let xmlPtr, let layPtr else {
                throw MidiToScoreError.nullPointer("mts_result_engrave returned a null pointer")
            }
            guard
                let xml = String(bytes: UnsafeRawBufferPointer(start: xmlPtr, count: Int(xmlLen)), encoding: .utf8),
                let lay = String(bytes: UnsafeRawBufferPointer(start: layPtr, count: Int(layLen)), encoding: .utf8)
            else {
                throw MidiToScoreError.encodingError("engraving output is not valid UTF-8")
            }
            return (xml, lay)
        }
        let layout: EngravingLayout
        do {
            layout = try JSONDecoder().decode(EngravingLayout.self, from: Data(layoutJSON.utf8))
        } catch {
            throw MidiToScoreError.encodingError("failed to decode EngravingLayout: \(error)")
        }
        return EngravedScore(musicXML: xml, layoutJSON: layoutJSON, layout: layout)
    }

    public func reEngrave(options: ReEngraveOptions = .init()) throws -> String {
        let jsonData: Data
        do {
            jsonData = try JSONEncoder().encode(options)
        } catch {
            throw MidiToScoreError.encodingError("failed to encode ReEngraveOptions: \(error)")
        }
        guard let jsonString = String(data: jsonData, encoding: .utf8) else {
            throw MidiToScoreError.encodingError("failed to convert ReEngraveOptions JSON to UTF-8")
        }

        return try jsonString.withCString { cOpts in
            lock.lock()
            defer { lock.unlock() }
            guard let res = handle else {
                throw MidiToScoreError.invalidState("ScoreResult handle already destroyed")
            }
            var outPtr: UnsafeMutablePointer<CChar>?
            var outLen: UInt64 = 0
            try CBridgeError.checkStatus(
                mts_result_re_engrave_musicxml(res, cOpts, &outPtr, &outLen)
            ) {
                mts_result_last_error(res)
            }
            guard let xmlPtr = outPtr else {
                throw MidiToScoreError.nullPointer("mts_result_re_engrave_musicxml returned null pointer")
            }
            defer { mts_string_free(xmlPtr) }
            let buf = UnsafeRawBufferPointer(start: xmlPtr, count: Int(outLen))
            guard let xml = String(bytes: buf, encoding: .utf8) else {
                throw MidiToScoreError.encodingError("re-engraved MusicXML is not valid UTF-8")
            }
            return xml
        }
    }

    /// Evidence for the metre of recording time `[startSec, endSec)` (the clock of the input note events):
    /// written time signatures and pulse groupings ranked by mean posterior.
    public func metreEvidence(startSec: Double, endSec: Double) throws -> MetreEvidence {
        let json: String = try {
            lock.lock()
            defer { lock.unlock() }
            guard let res = handle else {
                throw MidiToScoreError.invalidState("ScoreResult handle already destroyed")
            }
            var outPtr: UnsafeMutablePointer<CChar>?
            var outLen: UInt64 = 0
            try CBridgeError.checkStatus(
                mts_result_metre_evidence_json(res, startSec, endSec, &outPtr, &outLen)
            ) {
                mts_result_last_error(res)
            }
            guard let jsonPtr = outPtr else {
                throw MidiToScoreError.nullPointer("mts_result_metre_evidence_json returned null pointer")
            }
            defer { mts_string_free(jsonPtr) }
            let buf = UnsafeRawBufferPointer(start: jsonPtr, count: Int(outLen))
            guard let str = String(bytes: buf, encoding: .utf8) else {
                throw MidiToScoreError.encodingError("metre evidence JSON is not valid UTF-8")
            }
            return str
        }()
        guard let data = json.data(using: .utf8) else {
            throw MidiToScoreError.encodingError("metre evidence JSON is not valid UTF-8")
        }
        do {
            return try JSONDecoder().decode(MetreEvidence.self, from: data)
        } catch {
            throw MidiToScoreError.encodingError("failed to decode MetreEvidence: \(error)")
        }
    }

    private static func readRequiredBorrowedString(
        handle: OpaquePointer,
        getter: (OpaquePointer, UnsafeMutablePointer<UnsafePointer<CChar>?>, UnsafeMutablePointer<UInt64>) -> Int32
    ) throws -> String {
        var ptr: UnsafePointer<CChar>?
        var len: UInt64 = 0
        try CBridgeError.checkStatus(getter(handle, &ptr, &len)) {
            mts_result_last_error(handle)
        }
        guard let validPtr = ptr else {
            throw MidiToScoreError.nullPointer("borrowed result string pointer is null")
        }
        let buf = UnsafeRawBufferPointer(start: validPtr, count: Int(len))
        guard let str = String(bytes: buf, encoding: .utf8) else {
            throw MidiToScoreError.encodingError("result string is not valid UTF-8")
        }
        return str
    }

    private static func readOptionalBorrowedString(
        handle: OpaquePointer,
        getter: (OpaquePointer, UnsafeMutablePointer<UnsafePointer<CChar>?>, UnsafeMutablePointer<UInt64>) -> Int32
    ) throws -> String? {
        var ptr: UnsafePointer<CChar>?
        var len: UInt64 = 0
        let status = getter(handle, &ptr, &len)
        if status == Int32(MTS_STATUS_STATE_ERROR.rawValue) {
            return nil
        }
        try CBridgeError.checkStatus(status) {
            mts_result_last_error(handle)
        }
        guard let validPtr = ptr else {
            return nil
        }
        let buf = UnsafeRawBufferPointer(start: validPtr, count: Int(len))
        guard let str = String(bytes: buf, encoding: .utf8) else {
            throw MidiToScoreError.encodingError("optional result string is not valid UTF-8")
        }
        return str
    }
}

public final class MidiToScore: @unchecked Sendable {
    public static var abiVersion: UInt32 {
        mts_abi_version()
    }

    private let engineLock = NSLock()
    private var engineHandle: OpaquePointer?
    private let runner: CoreMLRunner

    public let schemaVersion: UInt32

    public init(modelBundle: URL, computeUnits: MLComputeUnits = .all) throws {
        let actualABI = mts_abi_version()
        guard actualABI == MTS_ABI_VERSION else {
            throw MidiToScoreError.unexpectedABIVersion(expected: MTS_ABI_VERSION, actual: actualABI)
        }

        let configURL = modelBundle.appendingPathComponent("runtime_config.json", isDirectory: false)
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw MidiToScoreError.bundleResourceMissing(
                "missing runtime_config.json at \(configURL.path)"
            )
        }

        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw MidiToScoreError.bundleResourceMissing(
                "failed to read runtime_config.json: \(error)"
            )
        }
        guard let configJSON = String(data: configData, encoding: .utf8) else {
            throw MidiToScoreError.encodingError("runtime_config.json is not valid UTF-8")
        }

        var eng: OpaquePointer?
        try configJSON.withCString { cJson in
            try CBridgeError.checkStatus(mts_engine_create(cJson, &eng)) {
                mts_last_error_message()
            }
        }
        guard let validEngine = eng else {
            throw MidiToScoreError.nullPointer("mts_engine_create returned null engine")
        }

        self.engineHandle = validEngine
        self.schemaVersion = mts_engine_schema_version(validEngine)

        do {
            self.runner = try CoreMLRunner(
                modelBundle: modelBundle,
                configData: configData,
                computeUnits: computeUnits
            )
        } catch {
            mts_engine_destroy(validEngine)
            self.engineHandle = nil
            throw error
        }
    }

    deinit {
        engineLock.lock()
        let ptr = engineHandle
        engineHandle = nil
        engineLock.unlock()
        if let ptr {
            mts_engine_destroy(ptr)
        }
    }

    public func score(
        notes: [NoteEvent],
        pedals: [PedalInterval] = [],
        locks: [UserOverrideLock] = [],
        options: ScoringOptions = .init()
    ) async throws -> ScoreResult {
        try Task.checkCancellation()
        if options.hasBeatMetre == .enabled && !runner.hasBeatMetreModel {
            throw MidiToScoreError.bundleResourceMissing(
                "BeatMetre preference is .enabled but bundle lacks beat_metre_transformer"
            )
        }

        let sessionHandle = try createSessionHandle(
            notes: notes,
            pedals: pedals,
            locks: locks,
            options: options
        )
        let sessionRunner = SessionRunner(session: sessionHandle, runner: runner)
        return try await sessionRunner.run()
    }

    public func reEngrave(_ result: ScoreResult, options: ReEngraveOptions = .init()) throws -> String {
        try result.reEngrave(options: options)
    }

    private func createSessionHandle(
        notes: [NoteEvent],
        pedals: [PedalInterval],
        locks: [UserOverrideLock],
        options: ScoringOptions
    ) throws -> OpaquePointer {
        var cOpts = MTS_SessionOptions()
        try CBridgeError.checkStatus(mts_session_options_default(&cOpts)) {
            mts_last_error_message()
        }
        cOpts.mode = options.mode.rawValue
        cOpts.topk_rerank = options.topkRerank
        cOpts.offset_semantics = options.offsetSemantics
        cOpts.trim_silence = options.trimSilence ? 1 : 0
        cOpts.engrave_musicxml = options.engraveMusicXML ? 1 : 0
        cOpts.simplify_mode = options.simplifyMode.rawValue
        if options.hasBeatMetre == .auto && !runner.hasBeatMetreModel {
            cOpts.has_beat_metre = UInt8(MTS_BEAT_METRE_DISABLED)
        } else {
            cOpts.has_beat_metre = options.hasBeatMetre.rawValue
        }
        cOpts.model1_batch_size = options.model1BatchSize
        cOpts.beat_metre_batch_size = options.beatMetreBatchSize
        cOpts.model2_batch_size = options.model2BatchSize

        let cPedals: [MTS_PedalInterval] = pedals.map {
            MTS_PedalInterval(onset_sec: $0.onsetSec, offset_sec: $0.offsetSec, value: $0.value)
        }

        let cLocks: [MTS_UserLock] = locks.map { $0.makeCLock() }

        var packedNoteIDs = ContiguousArray<CChar>()
        packedNoteIDs.reserveCapacity(notes.count * 12)
        var noteIDOffsets: [Int] = []
        noteIDOffsets.reserveCapacity(notes.count)
        for n in notes {
            noteIDOffsets.append(packedNoteIDs.count)
            packedNoteIDs.append(contentsOf: n.noteID.utf8CString)
        }

        return try packedNoteIDs.withUnsafeBufferPointer { packedBuf in
            var cNotes: [MTS_NoteEvent] = []
            cNotes.reserveCapacity(notes.count)
            if let baseAddr = packedBuf.baseAddress {
                for idx in notes.indices {
                    let n = notes[idx]
                    cNotes.append(
                        MTS_NoteEvent(
                            onset_sec: n.onsetSec,
                            offset_sec: n.offsetSec,
                            pitch: n.pitch,
                            velocity: n.velocity,
                            note_id: baseAddr.advanced(by: noteIDOffsets[idx])
                        )
                    )
                }
            }

            return try Self.withOptionalCString(options.title) { titlePtr in
                try Self.withOptionalCString(options.composer) { composerPtr in
                    cOpts.title = titlePtr
                    cOpts.composer = composerPtr

                    return try engineLock.withLock {
                        guard let eng = engineHandle else {
                            throw MidiToScoreError.invalidState("engine already destroyed")
                        }
                        var sess: OpaquePointer?
                        let status = cNotes.withUnsafeBufferPointer { noteBuf in
                            cPedals.withUnsafeBufferPointer { pedalBuf in
                                cLocks.withUnsafeBufferPointer { lockBuf in
                                    mts_session_from_events(
                                        eng,
                                        noteBuf.baseAddress,
                                        UInt32(noteBuf.count),
                                        pedalBuf.baseAddress,
                                        UInt32(pedalBuf.count),
                                        lockBuf.baseAddress,
                                        UInt32(lockBuf.count),
                                        &cOpts,
                                        &sess
                                    )
                                }
                            }
                        }
                        try CBridgeError.checkStatus(status) {
                            mts_last_error_message()
                        }
                        guard let validSess = sess else {
                            throw MidiToScoreError.nullPointer("mts_session_from_events returned null session")
                        }
                        return validSess
                    }
                }
            }
        }
    }

    private static func withOptionalCString<R>(
        _ string: String?,
        _ body: (UnsafePointer<CChar>?) throws -> R
    ) rethrows -> R {
        if let string {
            return try string.withCString { try body($0) }
        }
        return try body(nil)
    }
}

extension UserOverrideLock {
    /// C-ABI representation (`MTS_UserLock`) of this lock.
    internal func makeCLock() -> MTS_UserLock {
        var cLock = MTS_UserLock()
        cLock.kind = kind.rawValue
        cLock.time_sec = timeSec
        if let endSec = endTimeSec {
            cLock.has_end_time = 1
            cLock.end_time_sec = endSec
        }
        switch value {
        case .none:
            break
        case .int(let v):
            cLock.has_int_value = 1
            cLock.int_value = v
        case .float(let v):
            cLock.has_float_value = 1
            cLock.float_value = v
        }
        return cLock
    }
}

/// `ReEngraveOptions` plus `include_notes`, encoded as one JSON object.
internal struct EngraveRequest: Encodable {
    let options: ReEngraveOptions
    let includeNotes: Bool

    private enum CodingKeys: String, CodingKey {
        case includeNotes = "include_notes"
    }

    func encode(to encoder: Encoder) throws {
        try options.encode(to: encoder)
        if includeNotes {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(true, forKey: .includeNotes)
        }
    }
}

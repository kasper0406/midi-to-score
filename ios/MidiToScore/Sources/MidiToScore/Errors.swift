import CMidiToScore
import Foundation

public enum MidiToScoreError: Error, Sendable, LocalizedError {
    case invalidArgument(String)
    case configurationError(String)
    case nullPointer(String)
    case invalidState(String)
    case cancelled
    case internalPanic(String)
    case bundleResourceMissing(String)
    case coreMLPredictionFailed(String)
    case encodingError(String)
    case unexpectedABIVersion(expected: UInt32, actual: UInt32)

    public var errorDescription: String? {
        switch self {
        case .invalidArgument(let msg):
            return "Invalid argument: \(msg)"
        case .configurationError(let msg):
            return "Configuration error: \(msg)"
        case .nullPointer(let msg):
            return "Null pointer across C ABI: \(msg)"
        case .invalidState(let msg):
            return "Invalid engine/session state: \(msg)"
        case .cancelled:
            return "Scoring session was cancelled"
        case .internalPanic(let msg):
            return "Internal engine panic: \(msg)"
        case .bundleResourceMissing(let msg):
            return "Model bundle resource missing: \(msg)"
        case .coreMLPredictionFailed(let msg):
            return "Core ML prediction failed: \(msg)"
        case .encodingError(let msg):
            return "JSON/UTF-8 encoding error: \(msg)"
        case .unexpectedABIVersion(let expected, let actual):
            return "Incompatible score-ffi C ABI version: expected \(expected), got \(actual)"
        }
    }
}

internal enum CBridgeError {
    static func mapStatus(_ code: Int32, messageProvider: () -> UnsafePointer<CChar>?) -> MidiToScoreError {
        let msg = messageProvider().map { String(cString: $0) } ?? "unknown C ABI error (\(code))"
        switch code {
        case Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue):
            return .invalidArgument(msg)
        case Int32(MTS_STATUS_CONFIG_ERROR.rawValue):
            return .configurationError(msg)
        case Int32(MTS_STATUS_NULL_POINTER.rawValue):
            return .nullPointer(msg)
        case Int32(MTS_STATUS_STATE_ERROR.rawValue):
            return .invalidState(msg)
        case Int32(MTS_STATUS_CANCELLED.rawValue):
            return .cancelled
        case Int32(MTS_STATUS_INTERNAL_PANIC.rawValue):
            return .internalPanic(msg)
        default:
            return .invalidState("unexpected status code \(code): \(msg)")
        }
    }

    static func checkStatus(_ code: Int32, messageProvider: () -> UnsafePointer<CChar>?) throws {
        if code != Int32(MTS_STATUS_OK.rawValue) {
            throw mapStatus(code, messageProvider: messageProvider)
        }
    }
}

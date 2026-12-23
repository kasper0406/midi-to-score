import CMidiToScore
import Foundation

public struct NoteEvent: Sendable, Hashable, Codable {
    public var onsetSec: Double
    public var offsetSec: Double
    public var pitch: Int32
    public var velocity: Int32
    public var noteID: String

    public init(
        onsetSec: Double,
        offsetSec: Double,
        pitch: Int32,
        velocity: Int32,
        noteID: String = ""
    ) {
        self.onsetSec = onsetSec
        self.offsetSec = offsetSec
        self.pitch = pitch
        self.velocity = velocity
        self.noteID = noteID
    }
}

public struct PedalInterval: Sendable, Hashable, Codable {
    public var onsetSec: Double
    public var offsetSec: Double
    public var value: Double

    public init(onsetSec: Double, offsetSec: Double, value: Double = 1.0) {
        self.onsetSec = onsetSec
        self.offsetSec = offsetSec
        self.value = value
    }
}

public enum LockKind: UInt32, Sendable, Hashable, Codable {
    case downbeat = 1
    case beat = 2
    case grouping = 3
    case tempoScale = 4
    case writtenTS = 5
    /// Notation lock: key signature, `.int(fifths)` in -7...7 (negative = flats), major.
    case keyMajor = 6
    /// Notation lock: key signature, `.int(fifths)` in -7...7 (negative = flats), minor.
    case keyMinor = 7
    /// Notation lock: pin a staff to the treble clef, `.int(staff)` 1 (upper) or 2 (lower).
    case clefTreble = 8
    /// Notation lock: pin a staff to the bass clef, `.int(staff)` 1 (upper) or 2 (lower).
    case clefBass = 9

    /// Notation locks only pin how a section is written (key signature, clefs); they never
    /// change beat tracking, metre or rhythm, and every engraving of the result honours them.
    public var isNotation: Bool {
        switch self {
        case .keyMajor, .keyMinor, .clefTreble, .clefBass: return true
        case .downbeat, .beat, .grouping, .tempoScale, .writtenTS: return false
        }
    }
}

public enum LockValue: Sendable, Hashable, Codable {
    case none
    case int(Int32)
    case float(Double)
}

public struct UserOverrideLock: Sendable, Hashable, Codable {
    public var kind: LockKind
    public var timeSec: Double
    public var endTimeSec: Double?
    public var value: LockValue

    public init(
        kind: LockKind,
        timeSec: Double,
        endTimeSec: Double? = nil,
        value: LockValue = .none
    ) {
        self.kind = kind
        self.timeSec = timeSec
        self.endTimeSec = endTimeSec
        self.value = value
    }

    /// Pin the key signature of the section `[start, end)` (recording seconds; `end == nil` = to the
    /// end of the piece). `fifths` is -7...7 (negative = flats); `minor` selects the mode.
    /// A measure is pinned when its `start_sec` in the score JSON `metadata.measure_map` lies in
    /// `[start, end)` (measures beyond the last published one do not exist; the pickup shares bar 0
    /// with measure 1). Reported bars are 0-based half-open, as in `key_segments`.
    public static func key(
        fifths: Int,
        minor: Bool = false,
        start: Double,
        end: Double? = nil
    ) -> UserOverrideLock {
        UserOverrideLock(
            kind: minor ? .keyMinor : .keyMajor,
            timeSec: start,
            endTimeSec: end,
            value: .int(Int32(clamping: fifths))
        )
    }

    /// Pin the clef of `staff` (1 = upper, 2 = lower) over the section `[start, end)` (recording
    /// seconds; `end == nil` = to the end of the piece) to treble or bass. A measure is pinned when
    /// its `start_sec` in `metadata.measure_map` lies in `[start, end)`; the pickup shares bar 0 with
    /// measure 1; reported bars are 0-based half-open.
    public static func clef(
        staff: Int,
        treble: Bool,
        start: Double,
        end: Double? = nil
    ) -> UserOverrideLock {
        UserOverrideLock(
            kind: treble ? .clefTreble : .clefBass,
            timeSec: start,
            endTimeSec: end,
            value: .int(Int32(clamping: staff))
        )
    }
}

public enum SessionMode: UInt32, Sendable, Hashable, Codable {
    case fullScore = 0
    case gridOnly = 1
}

public enum SimplifyMode: UInt8, Sendable, Hashable, Codable {
    case none = 0
    case clean = 1
    case easy = 2

    internal var jsonString: String {
        switch self {
        case .none: return "none"
        case .clean: return "clean"
        case .easy: return "easy"
        }
    }
}

public enum BeatMetrePreference: UInt8, Sendable, Hashable, Codable {
    case auto = 0
    case disabled = 1
    case enabled = 2
}

public struct ScoringOptions: Sendable, Hashable {
    public var mode: SessionMode
    public var topkRerank: UInt32
    public var offsetSemantics: Double
    public var trimSilence: Bool
    public var engraveMusicXML: Bool
    public var simplifyMode: SimplifyMode
    public var hasBeatMetre: BeatMetrePreference
    public var model1BatchSize: UInt32
    public var beatMetreBatchSize: UInt32
    public var model2BatchSize: UInt32
    public var title: String?
    public var composer: String?

    public init(
        mode: SessionMode = .fullScore,
        topkRerank: UInt32 = 1,
        offsetSemantics: Double = -1.0,
        trimSilence: Bool = true,
        engraveMusicXML: Bool = true,
        simplifyMode: SimplifyMode = .none,
        hasBeatMetre: BeatMetrePreference = .auto,
        model1BatchSize: UInt32 = 1,
        beatMetreBatchSize: UInt32 = 1,
        model2BatchSize: UInt32 = 1,
        title: String? = nil,
        composer: String? = nil
    ) {
        self.mode = mode
        self.topkRerank = topkRerank
        self.offsetSemantics = offsetSemantics
        self.trimSilence = trimSilence
        self.engraveMusicXML = engraveMusicXML
        self.simplifyMode = simplifyMode
        self.hasBeatMetre = hasBeatMetre
        self.model1BatchSize = model1BatchSize
        self.beatMetreBatchSize = beatMetreBatchSize
        self.model2BatchSize = model2BatchSize
        self.title = title
        self.composer = composer
    }
}

public struct ReEngraveOptions: Sendable, Hashable, Encodable {
    public var simplify: String?
    public var maxBarVelDiff: Double?
    public var title: String?
    public var composer: String?
    /// `false` prints every bar as played (no repeat signs). Cannot be combined with `repeatConfig`.
    public var detectRepeats: Bool?
    /// Repeat detection thresholds; only the fields set are sent (the rest keep their defaults).
    public var repeatConfig: RepeatConfig?

    public enum CodingKeys: String, CodingKey {
        case simplify
        case maxBarVelDiff = "max_bar_vel_diff"
        case title
        case composer
        case detectRepeats = "detect_repeats"
        case repeatConfig = "repeat_config"
    }

    public init(
        simplify: SimplifyMode? = nil,
        maxBarVelDiff: Double? = nil,
        title: String? = nil,
        composer: String? = nil,
        detectRepeats: Bool? = nil,
        repeatConfig: RepeatConfig? = nil
    ) {
        self.simplify = simplify?.jsonString
        self.maxBarVelDiff = maxBarVelDiff
        self.title = title
        self.composer = composer
        self.detectRepeats = detectRepeats
        self.repeatConfig = repeatConfig
    }
}

/// Repeat detection thresholds for `ReEngraveOptions.repeatConfig` (see the C header for defaults).
public struct RepeatConfig: Sendable, Hashable, Encodable {
    public var minBars: Int?
    public var maxVoltaBars: Int?
    public var minMeanNotesPerBar: Double?
    public var minTotalNotesPerPass: Int?
    public var coarseCosineThresh: Double?
    public var pitchOnsetF1Thresh: Double?
    public var pitchF1Thresh: Double?
    public var minBarPitchF1Thresh: Double?
    public var perStaffF1Thresh: Double?
    public var voltaDistinctF1Max: Double?

    public enum CodingKeys: String, CodingKey {
        case minBars = "min_bars"
        case maxVoltaBars = "max_volta_bars"
        case minMeanNotesPerBar = "min_mean_notes_per_bar"
        case minTotalNotesPerPass = "min_total_notes_per_pass"
        case coarseCosineThresh = "coarse_cosine_thresh"
        case pitchOnsetF1Thresh = "pitch_onset_f1_thresh"
        case pitchF1Thresh = "pitch_f1_thresh"
        case minBarPitchF1Thresh = "min_bar_pitch_f1_thresh"
        case perStaffF1Thresh = "per_staff_f1_thresh"
        case voltaDistinctF1Max = "volta_distinct_f1_max"
    }

    public init(
        minBars: Int? = nil,
        maxVoltaBars: Int? = nil,
        minMeanNotesPerBar: Double? = nil,
        minTotalNotesPerPass: Int? = nil,
        coarseCosineThresh: Double? = nil,
        pitchOnsetF1Thresh: Double? = nil,
        pitchF1Thresh: Double? = nil,
        minBarPitchF1Thresh: Double? = nil,
        perStaffF1Thresh: Double? = nil,
        voltaDistinctF1Max: Double? = nil
    ) {
        self.minBars = minBars
        self.maxVoltaBars = maxVoltaBars
        self.minMeanNotesPerBar = minMeanNotesPerBar
        self.minTotalNotesPerPass = minTotalNotesPerPass
        self.coarseCosineThresh = coarseCosineThresh
        self.pitchOnsetF1Thresh = pitchOnsetF1Thresh
        self.pitchF1Thresh = pitchF1Thresh
        self.minBarPitchF1Thresh = minBarPitchF1Thresh
        self.perStaffF1Thresh = perStaffF1Thresh
        self.voltaDistinctF1Max = voltaDistinctF1Max
    }
}

/// One time a printed measure is played in the recording.
public struct MeasurePass: Sendable, Hashable, Codable {
    public let passIndex: Int32
    public let unfoldedMeasure: Int32
    public let startSec: Double
    public let endSec: Double

    public enum CodingKeys: String, CodingKey {
        case passIndex = "pass_index"
        case unfoldedMeasure = "unfolded_measure"
        case startSec = "start_sec"
        case endSec = "end_sec"
    }
}

/// One `<measure>` of an engraved document, in document order.
public struct PrintedMeasure: Sendable, Hashable, Codable {
    /// The `number` attribute written (0 for a pickup).
    public let number: Int32
    public let implicit: Bool
    public let timeSignature: String
    /// Clef in force at the start of the measure on staff 1 and 2 ("treble" / "bass").
    public let clefs: [String]
    public let sourceMeasure: Int32
    /// Every time the measure is played (two inside a folded repeat).
    public let passes: [MeasurePass]

    public enum CodingKeys: String, CodingKey {
        case number
        case implicit
        case timeSignature = "time_signature"
        case clefs
        case sourceMeasure = "source_measure"
        case passes
    }
}

/// One pitched `<note>` of an engraved document and the score note it was written from.
public struct LayoutNote: Sendable, Hashable, Codable {
    public let index: Int
    public let measureIndex: Int
    public let measure: Int32
    public let staff: Int32
    public let voice: Int32
    public let onsetDiv: Int32
    public let durationDiv: Int32
    public let pitch: Int32
    public let step: String
    public let alter: Int32
    public let octave: Int32
    public let grace: Bool
    public let chord: Bool
    public let tieStart: Bool
    public let tieStop: Bool
    public let noteIndex: Int?
    public let noteId: String?

    public enum CodingKeys: String, CodingKey {
        case index
        case measureIndex = "measure_index"
        case measure
        case staff
        case voice
        case onsetDiv = "onset_div"
        case durationDiv = "duration_div"
        case pitch
        case step
        case alter
        case octave
        case grace
        case chord
        case tieStart = "tie_start"
        case tieStop = "tie_stop"
        case noteIndex = "note_index"
        case noteId = "note_id"
    }
}

/// Layout of one engraving (`mts_result_engrave`). The repeat map is kept as JSON in
/// `EngravedScore.layoutJSON`.
public struct EngravingLayout: Sendable, Hashable, Decodable {
    public let schemaVersion: UInt32
    public let divisions: Int32
    public let folded: Bool
    public let printedMeasures: [PrintedMeasure]
    public let measureMap: [MeasureMapEntry]
    public let notes: [LayoutNote]?

    public enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case divisions
        case folded
        case printedMeasures = "printed_measures"
        case measureMap = "measure_map"
        case notes
    }
}

/// MusicXML of one engraving with its layout.
public struct EngravedScore: Sendable, Hashable {
    public let musicXML: String
    public let layoutJSON: String
    public let layout: EngravingLayout
}

public struct TimeSignature: Sendable, Hashable, Codable {
    public let numerator: Int32
    public let denominator: Int32
}

public struct MetreSegment: Sendable, Hashable, Codable {
    public let startBar: Int32
    public let endBar: Int32
    public let pulseGroupingId: Int
    public let writtenTsId: Int
    public let quartersPerBeat: Double
    public let runnerUpTsId: Int?
    public let tsMargin: Double

    public enum CodingKeys: String, CodingKey {
        case startBar = "start_bar"
        case endBar = "end_bar"
        case pulseGroupingId = "pulse_grouping_id"
        case writtenTsId = "written_ts_id"
        case quartersPerBeat = "quarters_per_beat"
        case runnerUpTsId = "runner_up_ts_id"
        case tsMargin = "ts_margin"
    }
}

public struct BeatGridV2: Sendable, Hashable, Codable {
    public let beatsSec: [Double]
    public let downbeatIndices: [Int]
    public let metreSegments: [MetreSegment]
    public let pickupBeats: Int
    public let tempoBpmMedian: Double
    public let beatConfidences: [Double]

    public enum CodingKeys: String, CodingKey {
        case beatsSec = "beats_sec"
        case downbeatIndices = "downbeat_indices"
        case metreSegments = "metre_segments"
        case pickupBeats = "pickup_beats"
        case tempoBpmMedian = "tempo_bpm_median"
        case beatConfidences = "beat_confidences"
    }
}

public struct QuantizedNote: Sendable, Hashable, Codable {
    public let noteID: String
    public let pitch: Int32
    public let onsetSec: Double
    public let offsetSec: Double
    public let velocity: Int32
    public let onsetBeat: Double
    public let durationBeat: Double
    public let onsetQuarter: Double
    public let durationQuarter: Double
    public let measure: Int32
    public let beatInMeasure: Double
    public let subdivision: Int32
    public let staff: Int32
    public let voice: Int32
    public let step: String
    public let alter: Int32
    public let octave: Int32
    public let isGrace: Bool
    public let isStaccato: Bool
    public let underPedal: Bool

    public enum CodingKeys: String, CodingKey {
        case noteID = "note_id"
        case pitch
        case onsetSec = "onset_sec"
        case offsetSec = "offset_sec"
        case velocity
        case onsetBeat = "onset_beat"
        case durationBeat = "duration_beat"
        case onsetQuarter = "onset_quarter"
        case durationQuarter = "duration_quarter"
        case measure
        case beatInMeasure = "beat_in_measure"
        case subdivision
        case staff
        case voice
        case step
        case alter
        case octave
        case isGrace = "is_grace"
        case isStaccato = "is_staccato"
        case underPedal = "under_pedal"
    }
}

public struct PedalLine: Sendable, Hashable, Codable {
    public let onsetBeat: Double
    public let offsetBeat: Double
    public let onsetQuarter: Double
    public let offsetQuarter: Double

    public enum CodingKeys: String, CodingKey {
        case onsetBeat = "onset_beat"
        case offsetBeat = "offset_beat"
        case onsetQuarter = "onset_quarter"
        case offsetQuarter = "offset_quarter"
    }
}

public struct ScoreData: Sendable, Hashable, Codable {
    public let beatGrid: BeatGridV2
    public let keyFifths: Int32
    public let keyMode: String
    public let notes: [QuantizedNote]
    public let pedalLines: [PedalLine]
    public let title: String
    public let composer: String
    public let trimOffsetSec: Double

    public enum CodingKeys: String, CodingKey {
        case beatGrid = "beat_grid"
        case keyFifths = "key_fifths"
        case keyMode = "key_mode"
        case notes
        case pedalLines = "pedal_lines"
        case title
        case composer
        case trimOffsetSec = "trim_offset_sec"
    }
}

public struct MeasureMapEntry: Sendable, Hashable, Codable {
    public let measure: Int32
    public let isPickup: Bool
    public let displayTimeSignature: String
    public let nominalTimeSignature: String
    public let startBeat: Double
    public let endBeat: Double
    public let startQuarter: Double
    public let endQuarter: Double
    public let startSec: Double
    public let endSec: Double

    public enum CodingKeys: String, CodingKey {
        case measure
        case isPickup = "is_pickup"
        case displayTimeSignature = "display_time_signature"
        case nominalTimeSignature = "nominal_time_signature"
        case startBeat = "start_beat"
        case endBeat = "end_beat"
        case startQuarter = "start_quarter"
        case endQuarter = "end_quarter"
        case startSec = "start_sec"
        case endSec = "end_sec"
    }
}

/// A notation lock as reported in `metadata.notation_locks`, with the bars it resolved to.
/// Bars are 0-based half-open (`startBar ..< endBar`, bar 0 = measure 1, the pickup shares bar 0).
public struct ResolvedNotationLockPayload: Sendable, Hashable, Codable {
    /// `key_major`, `key_minor`, `clef_treble` or `clef_bass`.
    public let kind: String
    public let fifths: Int?
    public let staff: Int?
    public let timeSec: Double
    public let endTimeSec: Double?
    public let startBar: Int?
    public let endBar: Int?
    /// `true` when the lock covers no bar (it then has no effect).
    public let noBars: Bool?

    public enum CodingKeys: String, CodingKey {
        case kind, fifths, staff
        case timeSec = "time_sec"
        case endTimeSec = "end_time_sec"
        case startBar = "start_bar"
        case endBar = "end_bar"
        case noBars = "no_bars"
    }
}

/// One pinned clef range of `metadata.clef_locks` (0-based half-open bars).
public struct ClefLockRange: Sendable, Hashable, Codable {
    public let startBar: Int
    public let endBar: Int
    public let clef: String

    public enum CodingKeys: String, CodingKey {
        case startBar = "start_bar"
        case endBar = "end_bar"
        case clef
    }
}

public struct ScoreMetadataPayload: Sendable, Hashable, Codable {
    public let model2Decoded: Bool
    public let model2TwoPass: Bool
    public let scaleProbs: [Float]?
    public let numSegments: Int
    public let pickupQuarters: Double
    public let barStartQuarters: [Double]
    public let measureMap: [MeasureMapEntry]
    public let trimOffsetSec: Double
    /// Present only when notation locks were given.
    public let notationLocks: [ResolvedNotationLockPayload]?
    /// Pinned clef ranges keyed by staff (`"1"`, `"2"`); present only with clef locks.
    public let clefLocks: [String: [ClefLockRange]]?

    public enum CodingKeys: String, CodingKey {
        case model2Decoded = "model2_decoded"
        case model2TwoPass = "model2_two_pass"
        case scaleProbs = "scale_probs"
        case numSegments = "num_segments"
        case pickupQuarters = "pickup_quarters"
        case barStartQuarters = "bar_start_quarters"
        case measureMap = "measure_map"
        case trimOffsetSec = "trim_offset_sec"
        case notationLocks = "notation_locks"
        case clefLocks = "clef_locks"
    }
}

public struct ScorePayload: Sendable, Hashable, Codable {
    public let hasScore: Bool
    public let trimOffsetSec: Double
    public let gridV2: BeatGridV2
    public let workGridV2: BeatGridV2
    public let score: ScoreData?
    public let metadata: ScoreMetadataPayload

    public enum CodingKeys: String, CodingKey {
        case hasScore = "has_score"
        case trimOffsetSec = "trim_offset_sec"
        case gridV2 = "grid_v2"
        case workGridV2 = "work_grid_v2"
        case score
        case metadata
    }
}

public struct CandidateRerankDiagnostic: Sendable, Hashable, Codable {
    public let rank: Int
    public let candidateIndex: Int
    public let hypothesisKind: String
    public let timeSignature: String
    public let pulseGrouping: String
    public let tempoBpmMedian: Double
    public let numBeats: Int
    public let numBars: Int
    public let dpScoreNorm: Double
    public let beatMetreScore: Double
    public let meanOnsetNll: Double
    public let fallbackRate: Double
    public let extremeSubdivRate: Double
    public let scaleProbs: [Double]?
    public let scaleMismatchPenalty: Double
    public let parsimonyPenalty: Double
    public let totalScore: Double
    public let writtenTsPrior: Double

    public enum CodingKeys: String, CodingKey {
        case rank
        case candidateIndex = "candidate_index"
        case hypothesisKind = "hypothesis_kind"
        case timeSignature = "time_signature"
        case pulseGrouping = "pulse_grouping"
        case tempoBpmMedian = "tempo_bpm_median"
        case numBeats = "num_beats"
        case numBars = "num_bars"
        case dpScoreNorm = "dp_score_norm"
        case beatMetreScore = "beat_metre_score"
        case meanOnsetNll = "mean_onset_nll"
        case fallbackRate = "fallback_rate"
        case extremeSubdivRate = "extreme_subdiv_rate"
        case scaleProbs = "scale_probs"
        case scaleMismatchPenalty = "scale_mismatch_penalty"
        case parsimonyPenalty = "parsimony_penalty"
        case totalScore = "total_score"
        case writtenTsPrior = "written_ts_prior"
    }
}

public struct DiagnosticsPayload: Sendable, Hashable, Codable {
    public let requestedTopkRerank: Int
    public let effectiveTopkRerank: Int
    public let rerankExecuted: Bool
    public let rerankMethod: String
    public let candKinds: [String]
    public let trimOffsetSec: Double
    public let rerankDiagnostics: [CandidateRerankDiagnostic]?
    public let measureMap: [MeasureMapEntry]

    public enum CodingKeys: String, CodingKey {
        case requestedTopkRerank = "requested_topk_rerank"
        case effectiveTopkRerank = "effective_topk_rerank"
        case rerankExecuted = "rerank_executed"
        case rerankMethod = "rerank_method"
        case candKinds = "cand_kinds"
        case trimOffsetSec = "trim_offset_sec"
        case rerankDiagnostics = "rerank_diagnostics"
        case measureMap = "measure_map"
    }
}

/// One class (written time signature or pulse grouping) with its mean posterior.
public struct MetreClassProbability: Sendable, Hashable, Codable {
    public let id: Int
    public let label: String
    public let probability: Double
}

/// Evidence for the metre of a recording-time range, from `ScoreResult.metreEvidence(startSec:endSec:)`.
///
/// `writtenTS` and `pulseGrouping` list every class sorted by probability descending (ties by id
/// ascending); both are empty when `sampleCount` is 0.
public struct MetreEvidence: Sendable, Hashable, Codable {
    public let schemaVersion: Int
    /// `"beat_metre"` (final BeatMetre run) or `"model1"` (25 Hz fallback).
    public let source: String
    public let startSec: Double
    public let endSec: Double
    public let sampleCount: Int
    /// `"beat"` or `"token_25hz"`.
    public let sampleUnit: String
    public let writtenTS: [MetreClassProbability]
    public let pulseGrouping: [MetreClassProbability]

    public enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case source
        case startSec = "start_sec"
        case endSec = "end_sec"
        case sampleCount = "sample_count"
        case sampleUnit = "sample_unit"
        case writtenTS = "written_ts"
        case pulseGrouping = "pulse_grouping"
    }
}

internal struct RuntimeModelContractMeta: Decodable, Sendable {
    let file: String
    let coremlPackage: String?
    let computePrecision: String?
    let inputNames: [String]
    let outputNames: [String]

    enum CodingKeys: String, CodingKey {
        case file
        case coremlPackage = "coreml_package"
        case computePrecision = "compute_precision"
        case inputNames = "input_names"
        case outputNames = "output_names"
    }
}

internal struct RuntimeModel1Meta: Decodable, Sendable {
    let model1LongEnabled: Bool?
    let longBlendWeight: Double?

    enum CodingKeys: String, CodingKey {
        case model1LongEnabled = "model1_long_enabled"
        case longBlendWeight = "long_blend_weight"
    }
}

internal struct RuntimeBundleConfigMeta: Decodable, Sendable {
    let model1: RuntimeModel1Meta?
    let models: [String: RuntimeModelContractMeta]
}

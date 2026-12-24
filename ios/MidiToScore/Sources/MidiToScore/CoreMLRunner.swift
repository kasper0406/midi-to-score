import CMidiToScore
@preconcurrency import CoreML
import Foundation

internal final class BufferLease: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    init?(retaining buffer: OpaquePointer?) {
        guard let buffer, let retained = mts_buffer_retain(buffer) else {
            return nil
        }
        self.handle = retained
    }

    func retainClone() -> BufferLease? {
        lock.lock()
        let ptr = handle
        lock.unlock()
        return BufferLease(retaining: ptr)
    }

    func release() {
        lock.lock()
        let ptr = handle
        handle = nil
        lock.unlock()
        if let ptr {
            mts_buffer_release(ptr)
        }
    }

    deinit {
        release()
    }
}

internal struct LeasedInputSpec: @unchecked Sendable {
    let name: String
    let data: UnsafeRawPointer
    let byteLength: Int
    let rank: Int
    let shape: [Int]
    let strides: [Int]
    let lease: BufferLease
}

internal enum PreparedOutputs: @unchecked Sendable {
    case multiArrays(outputs: [(name: String, array: MLMultiArray)])
    case packedFloat32(outputs: [(name: String, shape: [Int], data: [Float])])
}

internal enum ModelSlot: UInt32, Hashable, Sendable {
    case model1 = 1
    case beatMetre = 2
    case model2Pass1 = 3
    case model2Pass2 = 4
    case model1Long = 5

    var contractKey: String {
        switch self {
        case .model1: return "model1_beat_tracker"
        case .beatMetre: return "beat_metre_transformer"
        case .model2Pass1: return "model2_pass1"
        case .model2Pass2: return "model2_pass2"
        case .model1Long: return "model1_long_beat_tracker"
        }
    }

    var defaultCoreMLPackageStem: String {
        switch self {
        case .model1: return "MidiToScore_BeatTracker"
        case .beatMetre: return "MidiToScore_BeatMetre"
        case .model2Pass1: return "MidiToScore_NoteRefinerPass1"
        case .model2Pass2: return "MidiToScore_NoteRefinerPass2"
        case .model1Long: return "MidiToScore_BeatTrackerLong"
        }
    }
}

private struct LoadedCoreMLModel {
    let slot: ModelSlot
    let contractKey: String
    let model: MLModel
    let primaryInputName: String
    let expectedOutputNames: Set<String>

    func supportsBatchSize(_ batchSize: Int) -> Bool {
        guard let desc = model.modelDescription.inputDescriptionsByName[primaryInputName],
              let constraint = desc.multiArrayConstraint else {
            return batchSize == 1
        }
        switch constraint.shapeConstraint.type {
        case .unspecified:
            return constraint.shape.first?.intValue == batchSize
        case .enumerated:
            return constraint.shapeConstraint.enumeratedShapes.contains { $0.first?.intValue == batchSize }
        case .range:
            guard let dim0Val = constraint.shapeConstraint.sizeRangeForDimension.first else {
                return batchSize == 1
            }
            let dim0 = dim0Val.rangeValue
            return batchSize >= dim0.location && batchSize < (dim0.location + dim0.length)
        @unknown default:
            return batchSize == 1
        }
    }
}

internal final class CoreMLRunner: @unchecked Sendable {
    private let models: [String: LoadedCoreMLModel]
    private let queue = DispatchQueue(label: "com.miditoscore.coreml.runner", qos: .userInitiated)

    init(modelBundle: URL, configData: Data, computeUnits: MLComputeUnits) throws {
        let meta: RuntimeBundleConfigMeta
        do {
            meta = try JSONDecoder().decode(RuntimeBundleConfigMeta.self, from: configData)
        } catch {
            throw MidiToScoreError.configurationError("failed to decode runtime_config.json models: \(error)")
        }

        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits

        var loaded: [String: LoadedCoreMLModel] = [:]
        let longKeys = meta.models.keys.filter { $0.hasPrefix("model1_long_beat_tracker:") }.sorted()
        let standaloneLong = (meta.model1?.model1LongEnabled == true)
            && ((meta.model1?.longBlendWeight ?? 0.0) == 0.0)
            && !longKeys.isEmpty
        let requiredSlots: [ModelSlot] = standaloneLong
            ? [.model2Pass1, .model2Pass2]
            : [.model1, .model2Pass1, .model2Pass2]
        let allSlots: [ModelSlot] = [.model1, .beatMetre, .model2Pass1, .model2Pass2]

        for slot in allSlots {
            let key = slot.contractKey
            guard let contract = meta.models[key] else {
                if requiredSlots.contains(slot) {
                    throw MidiToScoreError.configurationError("runtime_config.json missing required model '\(key)'")
                }
                continue
            }

            let modelURL = try Self.resolveModelURL(
                bundleURL: modelBundle,
                slot: slot,
                contract: contract
            )
            let compiledURL: URL
            if modelURL.pathExtension == "mlmodelc" {
                compiledURL = modelURL
            } else {
                do {
                    compiledURL = try MLModel.compileModel(at: modelURL)
                } catch {
                    throw MidiToScoreError.bundleResourceMissing(
                        "failed to compile Core ML package '\(modelURL.lastPathComponent)': \(error)"
                    )
                }
            }

            // Keep BeatMetre (or any fp32-contract model) off the Neural Engine so ANE cannot silently downcast FP32 weights to FP16.
            let slotConfig = MLModelConfiguration()
            let requiresFp32 = slot == .beatMetre
                || (contract.computePrecision?.lowercased().contains("fp32") == true)
            if requiresFp32 && (computeUnits == .all || computeUnits == .cpuAndNeuralEngine) {
                slotConfig.computeUnits = .cpuAndGPU
            } else {
                slotConfig.computeUnits = computeUnits
            }
            let mlModel: MLModel
            do {
                mlModel = try MLModel(contentsOf: compiledURL, configuration: slotConfig)
            } catch {
                throw MidiToScoreError.bundleResourceMissing(
                    "failed to load Core ML model '\(compiledURL.lastPathComponent)': \(error)"
                )
            }

            let fallbackPrimary = slot == .beatMetre ? "x_beats" : "x"
            let primaryInput = contract.inputNames.first
                ?? mlModel.modelDescription.inputDescriptionsByName.keys.sorted().first
                ?? fallbackPrimary

            loaded[key] = LoadedCoreMLModel(
                slot: slot,
                contractKey: key,
                model: mlModel,
                primaryInputName: primaryInput,
                expectedOutputNames: Set(contract.outputNames)
            )
        }

        // Load Model1Long bucketed graphs (iOS 18 multifunction package compiled once, with
        // standalone per-bucket .mlpackage/.mlmodelc fallback — Astra H6).
        if !longKeys.isEmpty {
            let multiURL = Self.findExistingPackage(bundleURL: modelBundle, stem: ModelSlot.model1Long.defaultCoreMLPackageStem)
            var compiledMultiURL: URL? = nil
            if let multiURL {
                if multiURL.pathExtension == "mlmodelc" {
                    compiledMultiURL = multiURL
                } else {
                    compiledMultiURL = try? MLModel.compileModel(at: multiURL)
                }
            }

            for key in longKeys {
                guard let contract = meta.models[key] else { continue }
                let bucket = String(key.split(separator: ":").last ?? "")
                let mlModel: MLModel
                if let compiledMultiURL, !bucket.isEmpty, #available(iOS 18.0, macOS 15.0, *) {
                    let fnConfig = MLModelConfiguration()
                    fnConfig.computeUnits = computeUnits
                    fnConfig.functionName = bucket
                    if let fnModel = try? MLModel(contentsOf: compiledMultiURL, configuration: fnConfig) {
                        mlModel = fnModel
                    } else {
                        mlModel = try Self.compileAndLoadStandaloneBucket(
                            bundleURL: modelBundle,
                            contractKey: key,
                            bucket: bucket,
                            contract: contract,
                            mlConfig: mlConfig
                        )
                    }
                } else {
                    mlModel = try Self.compileAndLoadStandaloneBucket(
                        bundleURL: modelBundle,
                        contractKey: key,
                        bucket: bucket,
                        contract: contract,
                        mlConfig: mlConfig
                    )
                }
                let primaryInput = contract.inputNames.first ?? "x"
                loaded[key] = LoadedCoreMLModel(
                    slot: .model1Long,
                    contractKey: key,
                    model: mlModel,
                    primaryInputName: primaryInput,
                    expectedOutputNames: Set(contract.outputNames)
                )
            }
        }

        self.models = loaded
    }

    var hasBeatMetreModel: Bool {
        models[ModelSlot.beatMetre.contractKey] != nil
    }

    func predict(
        slot: ModelSlot,
        contractKey: String? = nil,
        batchSize: Int,
        inputs: [LeasedInputSpec]
    ) async throws -> PreparedOutputs {
        let lookupKey = contractKey ?? slot.contractKey
        guard let loaded = models[lookupKey] else {
            throw MidiToScoreError.bundleResourceMissing(
                "Core ML model '\(lookupKey)' is not loaded in bundle"
            )
        }
        try Task.checkCancellation()

        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                if Task.isCancelled {
                    continuation.resume(throwing: MidiToScoreError.cancelled)
                    return
                }
                do {
                    let result = try Self.executeSynchronously(
                        loaded: loaded,
                        batchSize: batchSize,
                        inputs: inputs
                    )
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private static func findExistingPackage(bundleURL: URL, stem: String) -> URL? {
        let fm = FileManager.default
        for ext in ["mlmodelc", "mlpackage"] {
            let url = bundleURL.appendingPathComponent("\(stem).\(ext)", isDirectory: true)
            if fm.fileExists(atPath: url.path) {
                return url
            }
        }
        return nil
    }

    private static func compileAndLoadStandaloneBucket(
        bundleURL: URL,
        contractKey: String,
        bucket: String,
        contract: RuntimeModelContractMeta,
        mlConfig: MLModelConfiguration
    ) throws -> MLModel {
        let fm = FileManager.default
        var stems: [String] = []
        let multiStem = ModelSlot.model1Long.defaultCoreMLPackageStem
        let mlirStem = URL(fileURLWithPath: contract.file).deletingPathExtension().lastPathComponent
        for s in ["MidiToScore_BeatTrackerLong_\(bucket)", "model1_long_\(bucket)", mlirStem] where !s.isEmpty && !stems.contains(s) {
            stems.append(s)
        }
        if let pkg = contract.coremlPackage, !pkg.isEmpty {
            let pkgStem = URL(fileURLWithPath: pkg).deletingPathExtension().lastPathComponent
            if !pkgStem.isEmpty && pkgStem != multiStem && !stems.contains(pkgStem) {
                stems.append(pkgStem)
            }
        }
        for s in stems {
            for ext in ["mlmodelc", "mlpackage"] {
                let candidate = bundleURL.appendingPathComponent("\(s).\(ext)", isDirectory: true)
                if fm.fileExists(atPath: candidate.path) {
                    let compiledURL = ext == "mlmodelc" ? candidate : try MLModel.compileModel(at: candidate)
                    return try MLModel(contentsOf: compiledURL, configuration: mlConfig)
                }
            }
        }
        throw MidiToScoreError.bundleResourceMissing(
            "could not find multifunction function '\(bucket)' or standalone package for '\(contractKey)' in \(bundleURL.path)"
        )
    }

    private static func resolveModelURL(
        bundleURL: URL,
        slot: ModelSlot,
        contract: RuntimeModelContractMeta
    ) throws -> URL {
        let fm = FileManager.default
        var stems: [String] = []
        if let pkg = contract.coremlPackage, !pkg.isEmpty {
            guard !pkg.contains("/"), !pkg.contains("\\"), pkg != ".", pkg != ".." else {
                throw MidiToScoreError.configurationError(
                    "models.\(slot.contractKey).coreml_package must be a relative package name, got '\(pkg)'"
                )
            }
            let pkgStem = URL(fileURLWithPath: pkg).deletingPathExtension().lastPathComponent
            if !pkgStem.isEmpty {
                stems.append(pkgStem)
            }
        }
        let mlirStem = URL(fileURLWithPath: contract.file).deletingPathExtension().lastPathComponent
        for s in [slot.defaultCoreMLPackageStem, slot.contractKey, mlirStem] where !s.isEmpty && !stems.contains(s) {
            stems.append(s)
        }

        var candidates: [String] = []
        for s in stems {
            candidates.append("\(s).mlmodelc")
        }
        for s in stems {
            candidates.append("\(s).mlpackage")
        }
        for rel in candidates {
            let candidate = bundleURL.appendingPathComponent(rel, isDirectory: true)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        throw MidiToScoreError.bundleResourceMissing(
            "could not find .mlmodelc or .mlpackage for '\(slot.contractKey)' in \(bundleURL.path)"
        )
    }

    private static func executeSynchronously(
        loaded: LoadedCoreMLModel,
        batchSize: Int,
        inputs: [LeasedInputSpec]
    ) throws -> PreparedOutputs {
        guard batchSize > 0 else {
            throw MidiToScoreError.invalidArgument("model request batchSize must be > 0")
        }

        if loaded.supportsBatchSize(batchSize) {
            let provider = try makeFeatureProvider(inputs: inputs, batchSliceIndex: nil)
            let outProvider: MLFeatureProvider
            do {
                outProvider = try loaded.model.prediction(from: provider)
            } catch {
                throw MidiToScoreError.coreMLPredictionFailed(
                    "\(loaded.contractKey) prediction failed: \(error)"
                )
            }
            return try collectSingleCallOutputs(loaded: loaded, outProvider: outProvider)
        }

        guard loaded.supportsBatchSize(1) else {
            throw MidiToScoreError.coreMLPredictionFailed(
                "\(loaded.contractKey) does not accept batchSize=\(batchSize) or fallback batchSize=1"
            )
        }

        var accumulators: [String: (sliceShape: [Int], buffer: [Float])] = [:]
        var orderedNames: [String] = []

        for b in 0..<batchSize {
            let provider = try makeFeatureProvider(inputs: inputs, batchSliceIndex: b)
            let outProvider: MLFeatureProvider
            do {
                outProvider = try loaded.model.prediction(from: provider)
            } catch {
                throw MidiToScoreError.coreMLPredictionFailed(
                    "\(loaded.contractKey) batch slice \(b) prediction failed: \(error)"
                )
            }
            let names = try filteredOutputNames(loaded: loaded, provider: outProvider)
            if b == 0 {
                orderedNames = names
            }
            for name in orderedNames {
                guard let arr = outProvider.featureValue(for: name)?.multiArrayValue else {
                    throw MidiToScoreError.coreMLPredictionFailed(
                        "\(loaded.contractKey) missing MLMultiArray output '\(name)'"
                    )
                }
                let unpacked = try unpackToContiguousFloat32(array: arr, name: name)
                if b == 0 {
                    guard unpacked.shape.first == 1 else {
                        throw MidiToScoreError.coreMLPredictionFailed(
                            "\(loaded.contractKey) output '\(name)' expected batch dim 1 on slice, got \(unpacked.shape)"
                        )
                    }
                    var fullBuf: [Float] = []
                    fullBuf.reserveCapacity(unpacked.data.count * batchSize)
                    fullBuf.append(contentsOf: unpacked.data)
                    accumulators[name] = (unpacked.shape, fullBuf)
                } else {
                    guard var entry = accumulators[name], entry.sliceShape == unpacked.shape else {
                        throw MidiToScoreError.coreMLPredictionFailed(
                            "\(loaded.contractKey) output '\(name)' shape changed across batch slices"
                        )
                    }
                    entry.buffer.append(contentsOf: unpacked.data)
                    accumulators[name] = entry
                }
            }
        }

        var packed: [(name: String, shape: [Int], data: [Float])] = []
        packed.reserveCapacity(orderedNames.count)
        for name in orderedNames {
            guard let entry = accumulators[name] else { continue }
            var fullShape = entry.sliceShape
            fullShape[0] = batchSize
            packed.append((name: name, shape: fullShape, data: entry.buffer))
        }
        return .packedFloat32(outputs: packed)
    }

    private static func makeFeatureProvider(
        inputs: [LeasedInputSpec],
        batchSliceIndex: Int?
    ) throws -> MLDictionaryFeatureProvider {
        var dict: [String: MLFeatureValue] = Dictionary(minimumCapacity: inputs.count)
        for spec in inputs {
            guard spec.rank >= 1, spec.rank <= Int(MTS_MAX_TENSOR_RANK) else {
                throw MidiToScoreError.invalidArgument("input '\(spec.name)' invalid rank \(spec.rank)")
            }

            let targetShape: [Int]
            let dataPtr: UnsafeMutableRawPointer

            if let b = batchSliceIndex {
                guard b >= 0, b < spec.shape[0] else {
                    throw MidiToScoreError.invalidArgument(
                        "input '\(spec.name)' batch slice index \(b) out of range \(spec.shape[0])"
                    )
                }
                var sliced = spec.shape
                sliced[0] = 1
                targetShape = sliced

                let elemOffset = b * spec.strides[0]
                let byteOffset = elemOffset * MemoryLayout<Float>.stride
                let sliceBytes = spec.strides[0] * MemoryLayout<Float>.stride
                guard byteOffset + sliceBytes <= spec.byteLength else {
                    throw MidiToScoreError.invalidArgument(
                        "input '\(spec.name)' batch slice \(b) exceeds buffer length"
                    )
                }
                dataPtr = UnsafeMutableRawPointer(mutating: spec.data.advanced(by: byteOffset))
            } else {
                targetShape = spec.shape
                dataPtr = UnsafeMutableRawPointer(mutating: spec.data)
            }

            guard let sliceLease = spec.lease.retainClone() else {
                throw MidiToScoreError.nullPointer("failed to retain lease for input '\(spec.name)'")
            }

            let shapeNums = targetShape.map { NSNumber(value: $0) }
            let strideNums = spec.strides.map { NSNumber(value: $0) }
            do {
                let mlArray = try MLMultiArray(
                    dataPointer: dataPtr,
                    shape: shapeNums,
                    dataType: .float32,
                    strides: strideNums,
                    deallocator: { _ in
                        sliceLease.release()
                    }
                )
                dict[spec.name] = MLFeatureValue(multiArray: mlArray)
            } catch {
                sliceLease.release()
                throw MidiToScoreError.coreMLPredictionFailed(
                    "failed to wrap input '\(spec.name)' as MLMultiArray: \(error)"
                )
            }
        }
        return try MLDictionaryFeatureProvider(dictionary: dict)
    }

    private static func filteredOutputNames(
        loaded: LoadedCoreMLModel,
        provider: MLFeatureProvider
    ) throws -> [String] {
        let available = provider.featureNames
        if !loaded.expectedOutputNames.isEmpty {
            let missing = loaded.expectedOutputNames.subtracting(available).sorted()
            if !missing.isEmpty {
                throw MidiToScoreError.coreMLPredictionFailed(
                    "\(loaded.contractKey) missing required Core ML outputs: \(missing.joined(separator: ", "))"
                )
            }
            return loaded.expectedOutputNames.sorted()
        }
        return available.sorted()
    }

    private static func collectSingleCallOutputs(
        loaded: LoadedCoreMLModel,
        outProvider: MLFeatureProvider
    ) throws -> PreparedOutputs {
        let names = try filteredOutputNames(loaded: loaded, provider: outProvider)
        var arrays: [(name: String, array: MLMultiArray)] = []
        arrays.reserveCapacity(names.count)
        var allFloat32 = true

        for name in names {
            guard let arr = outProvider.featureValue(for: name)?.multiArrayValue else {
                throw MidiToScoreError.coreMLPredictionFailed(
                    "\(loaded.contractKey) output '\(name)' is not an MLMultiArray"
                )
            }
            if arr.dataType != .float32 {
                allFloat32 = false
            }
            arrays.append((name: name, array: arr))
        }

        if allFloat32 {
            return .multiArrays(outputs: arrays)
        }

        var converted: [(name: String, shape: [Int], data: [Float])] = []
        converted.reserveCapacity(arrays.count)
        for (name, arr) in arrays {
            let unpacked = try unpackToContiguousFloat32(array: arr, name: name)
            converted.append((name: name, shape: unpacked.shape, data: unpacked.data))
        }
        return .packedFloat32(outputs: converted)
    }

    private static func unpackToContiguousFloat32(
        array: MLMultiArray,
        name: String
    ) throws -> (shape: [Int], data: [Float]) {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        let rank = shape.count
        guard rank >= 1, rank <= Int(MTS_MAX_TENSOR_RANK), strides.count == rank else {
            throw MidiToScoreError.coreMLPredictionFailed(
                "output '\(name)' has unsupported rank \(rank)"
            )
        }

        var logicalCount = 1
        var maxOffset = 0
        for i in 0..<rank {
            let d = shape[i]
            let s = strides[i]
            guard d > 0, (d == 1 || s > 0) else {
                throw MidiToScoreError.coreMLPredictionFailed(
                    "output '\(name)' has invalid shape \(shape) or strides \(strides)"
                )
            }
            logicalCount *= d
            maxOffset += (d - 1) * s
        }
        let minElements = maxOffset + 1

        var out = [Float]()
        out.reserveCapacity(logicalCount)

        switch array.dataType {
        case .float32:
            try array.withUnsafeBytes { rawBuf in
                let requiredBytes = minElements * MemoryLayout<Float>.stride
                guard rawBuf.count >= requiredBytes else {
                    throw MidiToScoreError.coreMLPredictionFailed(
                        "output '\(name)' byte buffer \(rawBuf.count) < required \(requiredBytes)"
                    )
                }
                let src = rawBuf.bindMemory(to: Float.self)
                copyStridedElements(rank: rank, shape: shape, strides: strides) { srcIdx in
                    out.append(src[srcIdx])
                }
            }
        case .float16:
            try array.withUnsafeBytes { rawBuf in
                let requiredBytes = minElements * MemoryLayout<UInt16>.stride
                guard rawBuf.count >= requiredBytes else {
                    throw MidiToScoreError.coreMLPredictionFailed(
                        "output '\(name)' float16 byte buffer \(rawBuf.count) < required \(requiredBytes)"
                    )
                }
                let src = rawBuf.bindMemory(to: UInt16.self)
                copyStridedElements(rank: rank, shape: shape, strides: strides) { srcIdx in
                    out.append(f16BitsToFloat(src[srcIdx]))
                }
            }
        default:
            throw MidiToScoreError.coreMLPredictionFailed(
                "output '\(name)' has unsupported MLMultiArray dataType \(array.dataType.rawValue)"
            )
        }

        return (shape, out)
    }

    private static func copyStridedElements(
        rank: Int,
        shape: [Int],
        strides: [Int],
        emit: (Int) -> Void
    ) {
        switch rank {
        case 1:
            let s0 = strides[0]
            for i0 in 0..<shape[0] {
                emit(i0 * s0)
            }
        case 2:
            let (s0, s1) = (strides[0], strides[1])
            for i0 in 0..<shape[0] {
                let b0 = i0 * s0
                for i1 in 0..<shape[1] {
                    emit(b0 + i1 * s1)
                }
            }
        case 3:
            let (s0, s1, s2) = (strides[0], strides[1], strides[2])
            for i0 in 0..<shape[0] {
                let b0 = i0 * s0
                for i1 in 0..<shape[1] {
                    let b1 = b0 + i1 * s1
                    for i2 in 0..<shape[2] {
                        emit(b1 + i2 * s2)
                    }
                }
            }
        case 4:
            let (s0, s1, s2, s3) = (strides[0], strides[1], strides[2], strides[3])
            for i0 in 0..<shape[0] {
                let b0 = i0 * s0
                for i1 in 0..<shape[1] {
                    let b1 = b0 + i1 * s1
                    for i2 in 0..<shape[2] {
                        let b2 = b1 + i2 * s2
                        for i3 in 0..<shape[3] {
                            emit(b2 + i3 * s3)
                        }
                    }
                }
            }
        default:
            break
        }
    }

    private static func f16BitsToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = UInt32((bits & 0x7C00) >> 10)
        var frac = UInt32(bits & 0x03FF)
        let f32Bits: UInt32
        if exp == 0 {
            if frac == 0 {
                f32Bits = sign
            } else {
                var e: UInt32 = 127 - 15 + 1
                while (frac & 0x0400) == 0 {
                    frac <<= 1
                    e &-= 1
                }
                frac &= 0x03FF
                f32Bits = sign | (e << 23) | (frac << 13)
            }
        } else if exp == 31 {
            f32Bits = sign | 0x7F80_0000 | (frac << 13)
        } else {
            f32Bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13)
        }
        return Float(bitPattern: f32Bits)
    }
}


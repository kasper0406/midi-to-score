import CMidiToScore
@preconcurrency import CoreML
import Foundation

private enum NextStepDecision {
    case done
    case cancelled
    case run(requestID: UInt64, slot: ModelSlot, contractKey: String, batchSize: Int, inputs: [LeasedInputSpec])
}

internal actor SessionRunner {
    /// Owned for the actor's whole life: set once in `init`, destroyed in `deinit`, used only by
    /// the actor's own methods in between (hence safe to read from the nonisolated `deinit`).
    nonisolated(unsafe) private let session: OpaquePointer
    private let runner: CoreMLRunner

    init(session: OpaquePointer, runner: CoreMLRunner) {
        self.session = session
        self.runner = runner
    }

    deinit {
        mts_session_destroy(session)
    }

    func run() async throws -> ScoreResult {
        let sess = session

        while true {
            if Task.isCancelled {
                _ = mts_session_cancel(sess)
                throw MidiToScoreError.cancelled
            }

            let step = try extractNextStep(session: sess)
            switch step {
            case .done:
                var resultPtr: OpaquePointer?
                try CBridgeError.checkStatus(mts_session_take_result(sess, &resultPtr)) {
                    mts_session_last_error(sess)
                }
                guard let validResult = resultPtr else {
                    throw MidiToScoreError.nullPointer("mts_session_take_result returned null MTS_Result")
                }
                return try ScoreResult(handle: validResult)

            case .cancelled:
                throw MidiToScoreError.cancelled

            case .run(let requestID, let slot, let contractKey, let batchSize, let inputs):
                let outputs: PreparedOutputs
                do {
                    outputs = try await runner.predict(
                        slot: slot,
                        contractKey: contractKey,
                        batchSize: batchSize,
                        inputs: inputs
                    )
                } catch {
                    for spec in inputs {
                        spec.lease.release()
                    }
                    if Task.isCancelled || error is CancellationError {
                        _ = mts_session_cancel(sess)
                        throw MidiToScoreError.cancelled
                    }
                    throw error
                }
                for spec in inputs {
                    spec.lease.release()
                }

                if Task.isCancelled {
                    _ = mts_session_cancel(sess)
                    throw MidiToScoreError.cancelled
                }

                try submitPreparedOutputs(session: sess, requestID: requestID, outputs: outputs)
            }
        }
    }

    private func extractNextStep(session sess: OpaquePointer) throws -> NextStepDecision {
        var action = MTS_NextAction()
        try CBridgeError.checkStatus(mts_session_next(sess, &action)) {
            mts_session_last_error(sess)
        }
        defer {
            mts_next_action_release(&action)
        }

        switch action.kind {
        case UInt32(MTS_ACTION_DONE.rawValue):
            return .done
        case UInt32(MTS_ACTION_CANCELLED.rawValue):
            return .cancelled
        case UInt32(MTS_ACTION_RUN_MODEL.rawValue):
            let req = action.request
            guard let slot = ModelSlot(rawValue: req.model) else {
                throw MidiToScoreError.invalidState("unknown MTS_ModelKind \(req.model)")
            }
            // Copy contract_key into an owned Swift String BEFORE defer calls mts_next_action_release (Astra H7).
            let ownedContractKey = req.contract_key.map { String(cString: $0) } ?? slot.contractKey
            guard let inputsPtr = req.inputs else {
                throw MidiToScoreError.nullPointer("MTS_ModelRequest.inputs is null")
            }

            let count = Int(req.input_count)
            var leasedInputs: [LeasedInputSpec] = []
            leasedInputs.reserveCapacity(count)

            for idx in 0..<count {
                let inp = inputsPtr[idx]
                guard let cName = inp.name else {
                    throw MidiToScoreError.nullPointer("input[\(idx)].name is null")
                }
                let name = String(cString: cName)
                guard inp.view.dtype == MTS_DTYPE_F32 else {
                    throw MidiToScoreError.invalidArgument("input '\(name)' expected dtype f32")
                }
                let rank = Int(inp.view.rank)
                guard rank >= 1, rank <= Int(MTS_MAX_TENSOR_RANK) else {
                    throw MidiToScoreError.invalidArgument("input '\(name)' invalid rank \(rank)")
                }
                guard let rawData = inp.view.data else {
                    throw MidiToScoreError.nullPointer("input '\(name)' view.data is null")
                }
                guard let lease = BufferLease(retaining: inp.buffer) else {
                    throw MidiToScoreError.nullPointer("input '\(name)' failed to retain MTS_Buffer")
                }

                let shapeTuple = [
                    Int(inp.view.shape.0),
                    Int(inp.view.shape.1),
                    Int(inp.view.shape.2),
                    Int(inp.view.shape.3),
                ]
                let strideTuple = [
                    Int(inp.view.strides.0),
                    Int(inp.view.strides.1),
                    Int(inp.view.strides.2),
                    Int(inp.view.strides.3),
                ]

                leasedInputs.append(
                    LeasedInputSpec(
                        name: name,
                        data: rawData,
                        byteLength: Int(inp.view.byte_length),
                        rank: rank,
                        shape: Array(shapeTuple.prefix(rank)),
                        strides: Array(strideTuple.prefix(rank)),
                        lease: lease
                    )
                )
            }

            return .run(
                requestID: req.request_id,
                slot: slot,
                contractKey: ownedContractKey,
                batchSize: Int(req.batch_size),
                inputs: leasedInputs
            )

        default:
            throw MidiToScoreError.invalidState("unknown MTS_NextActionKind \(action.kind)")
        }
    }

    private func submitPreparedOutputs(
        session sess: OpaquePointer,
        requestID: UInt64,
        outputs: PreparedOutputs
    ) throws {
        switch outputs {
        case .multiArrays(let arrays):
            var views: [MTS_NamedTensorView] = []
            views.reserveCapacity(arrays.count)
            try pinMultiArraysAndSubmit(
                outputs: arrays,
                index: 0,
                views: &views,
                session: sess,
                requestID: requestID
            )

        case .packedFloat32(let buffers):
            var views: [MTS_NamedTensorView] = []
            views.reserveCapacity(buffers.count)
            try pinFloatBuffersAndSubmit(
                outputs: buffers,
                index: 0,
                views: &views,
                session: sess,
                requestID: requestID
            )
        }
    }

    private func pinMultiArraysAndSubmit(
        outputs: [(name: String, array: MLMultiArray)],
        index: Int,
        views: inout [MTS_NamedTensorView],
        session sess: OpaquePointer,
        requestID: UInt64
    ) throws {
        if index == outputs.count {
            try views.withUnsafeBufferPointer { buf in
                try CBridgeError.checkStatus(
                    mts_session_submit(sess, requestID, buf.baseAddress, UInt32(buf.count))
                ) {
                    mts_session_last_error(sess)
                }
            }
            return
        }

        let item = outputs[index]
        let shape = item.array.shape.map(\.intValue)
        let strides = item.array.strides.map(\.intValue)
        let rank = shape.count
        guard rank >= 1, rank <= Int(MTS_MAX_TENSOR_RANK), strides.count == rank else {
            throw MidiToScoreError.coreMLPredictionFailed(
                "output '\(item.name)' invalid rank \(rank)"
            )
        }

        var cShape: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
        var cStrides: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
        Self.assignTuple(shape, into: &cShape)
        Self.assignTuple(strides, into: &cStrides)

        try item.name.withCString { namePtr in
            try item.array.withUnsafeBytes { rawBuf in
                guard let basePtr = rawBuf.baseAddress else {
                    throw MidiToScoreError.nullPointer("output '\(item.name)' MLMultiArray baseAddress is nil")
                }
                let tView = MTS_TensorView(
                    data: basePtr,
                    byte_length: UInt64(rawBuf.count),
                    dtype: MTS_DTYPE_F32,
                    rank: UInt32(rank),
                    shape: cShape,
                    strides: cStrides
                )
                views.append(MTS_NamedTensorView(name: namePtr, view: tView))
                defer { _ = views.popLast() }
                try pinMultiArraysAndSubmit(
                    outputs: outputs,
                    index: index + 1,
                    views: &views,
                    session: sess,
                    requestID: requestID
                )
            }
        }
    }

    private func pinFloatBuffersAndSubmit(
        outputs: [(name: String, shape: [Int], data: [Float])],
        index: Int,
        views: inout [MTS_NamedTensorView],
        session sess: OpaquePointer,
        requestID: UInt64
    ) throws {
        if index == outputs.count {
            try views.withUnsafeBufferPointer { buf in
                try CBridgeError.checkStatus(
                    mts_session_submit(sess, requestID, buf.baseAddress, UInt32(buf.count))
                ) {
                    mts_session_last_error(sess)
                }
            }
            return
        }

        let item = outputs[index]
        let rank = item.shape.count
        guard rank >= 1, rank <= Int(MTS_MAX_TENSOR_RANK) else {
            throw MidiToScoreError.coreMLPredictionFailed(
                "packed output '\(item.name)' invalid rank \(rank)"
            )
        }

        var strides = [Int](repeating: 0, count: rank)
        var currentStride = 1
        for axis in Swift.stride(from: rank - 1, through: 0, by: -1) {
            strides[axis] = currentStride
            currentStride *= item.shape[axis]
        }

        var cShape: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
        var cStrides: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
        Self.assignTuple(item.shape, into: &cShape)
        Self.assignTuple(strides, into: &cStrides)

        try item.name.withCString { namePtr in
            try item.data.withUnsafeBytes { rawBuf in
                guard let basePtr = rawBuf.baseAddress else {
                    throw MidiToScoreError.nullPointer("packed output '\(item.name)' baseAddress is nil")
                }
                let tView = MTS_TensorView(
                    data: basePtr,
                    byte_length: UInt64(rawBuf.count),
                    dtype: MTS_DTYPE_F32,
                    rank: UInt32(rank),
                    shape: cShape,
                    strides: cStrides
                )
                views.append(MTS_NamedTensorView(name: namePtr, view: tView))
                defer { _ = views.popLast() }
                try pinFloatBuffersAndSubmit(
                    outputs: outputs,
                    index: index + 1,
                    views: &views,
                    session: sess,
                    requestID: requestID
                )
            }
        }
    }

    private static func assignTuple(_ values: [Int], into tuple: inout (UInt64, UInt64, UInt64, UInt64)) {
        if values.count > 0 { tuple.0 = UInt64(values[0]) }
        if values.count > 1 { tuple.1 = UInt64(values[1]) }
        if values.count > 2 { tuple.2 = UInt64(values[2]) }
        if values.count > 3 { tuple.3 = UInt64(values[3]) }
    }
}

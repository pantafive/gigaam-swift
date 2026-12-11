package import MLX

/// The reference `RNNTHead` with `RNNTGreedyDecoding`: an LSTM predictor, a joint network and greedy decoding that
/// scores a window of frames per joint call while the predictor output is unchanged.
package struct TransducerHead {
    /// Frames scored per joint call; blank frames leave the prediction unchanged, as the reference notes.
    private static let window = 8

    private let embedding: MLXArray
    private let layers: [LSTMLayer]
    private let encoderProjection: Linear
    private let predictionProjection: Linear
    private let output: Linear
    private let blank: Int
    private let maxSymbolsPerStep: Int

    package init(_ weights: ModelWeights, configuration: TransducerConfiguration) throws(GigaAMError) {
        let prediction = configuration.prediction
        let joint = configuration.joint
        let hidden = prediction.predHidden
        embedding = try weights("decoder.embed.weight", shape: [prediction.numClasses, hidden])
        var layers: [LSTMLayer] = []
        for index in 0..<prediction.predRnnLayers {
            layers.append(try LSTMLayer(weights.scoped("decoder.lstm."), index: index, hidden: hidden))
        }
        self.layers = layers
        encoderProjection = try Linear(weights.scoped("joint.enc."), input: joint.encHidden, output: joint.jointHidden)
        predictionProjection = try Linear(
            weights.scoped("joint.pred."),
            input: joint.predHidden,
            output: joint.jointHidden,
        )
        output = try Linear(weights.scoped("joint.joint_net.1."), input: joint.jointHidden, output: joint.numClasses)
        blank = prediction.numClasses - 1
        maxSymbolsPerStep = configuration.maxSymbolsPerStep
    }

    /// Decodes encoder frames of shape `[frames, width]` that follow the frames `state` has seen.
    package func decode(
        _ encoded: MLXArray,
        state decoderState: inout DecoderState,
        recordingDecisions: Bool = false,
    ) -> GreedyDecoding {
        var result = GreedyDecoding()
        let frameCount = encoded.dim(0)
        guard frameCount > 0, maxSymbolsPerStep > 0 else {
            return result
        }
        var carried = decoderState.transducer ?? initialState
        let projected = encoderProjection(encoded)
        let offsets = MLXArray(Int32(0)..<Int32(Self.window))
        var decisions: [MLXArray] = []
        var position = 0
        var repeats = 0

        while position < frameCount {
            let predicted = carried.prediction ?? predict(carried.lastToken, state: carried.predictor)
            carried.prediction = predicted
            let frames = minimum(offsets + Int32(position), Int32(frameCount - 1))
            let logits = output(relu(projected[frames] + predictionProjection(predicted.output)))
            let labels = argMax(logits, axis: -1).asArray(Int32.self).map(Int.init)
            let count = Swift.min(Self.window, frameCount - position)

            guard let delta = labels.prefix(count).firstIndex(where: { $0 != blank }) else {
                if recordingDecisions {
                    decisions.append(logits[..<count])
                }
                position += count
                repeats = 0
                continue
            }
            if recordingDecisions {
                decisions.append(logits[...delta])
            }
            position += delta
            repeats = delta > 0 ? 1 : repeats + 1
            result.tokens.append(labels[delta])
            result.frames.append(decoderState.frameOffset + position)
            carried.lastToken = labels[delta]
            carried.predictor = predicted.state
            carried.prediction = nil
            if repeats >= maxSymbolsPerStep {
                position += 1
                repeats = 0
            }
        }
        decoderState.transducer = carried
        decoderState.frameOffset += frameCount
        if recordingDecisions && !decisions.isEmpty {
            result.decisionLogits = concatenated(decisions, axis: 0)
        }
        return result
    }

    /// The state before the first token: no token, zero predictor state and no prediction yet.
    private var initialState: TransducerState {
        TransducerState(
            lastToken: nil,
            predictor: PredictorState.initial(layers: layers.count, hidden: embedding.dim(1)),
            prediction: nil,
        )
    }

    /// The predictor output after `token`, or after a zero embedding before the first token, and the new state.
    private func predict(_ token: Int?, state: PredictorState) -> (output: MLXArray, state: PredictorState) {
        var input = token.map { embedding[$0..<$0 + 1] } ?? MLXArray.zeros([1, embedding.dim(1)])
        var next = state
        for (index, layer) in layers.enumerated() {
            (next.hidden[index], next.cell[index]) = layer(input, hidden: state.hidden[index], cell: state.cell[index])
            input = next.hidden[index]
        }
        return (input, next)
    }
}

/// What a transducer carries between stretches of frames: its last token, the predictor state after it and the
/// prediction for it when it was already computed.
struct TransducerState {
    var lastToken: Int?
    var predictor: PredictorState
    var prediction: (output: MLXArray, state: PredictorState)?
}

/// The hidden and cell states of every predictor layer.
struct PredictorState {
    var hidden: [MLXArray]
    var cell: [MLXArray]

    static func initial(layers: Int, hidden: Int) -> Self {
        let zeros = MLXArray.zeros([1, hidden])
        return Self(hidden: Array(repeating: zeros, count: layers), cell: Array(repeating: zeros, count: layers))
    }
}

/// One layer of `torch.nn.LSTM`, with its gates in PyTorch's order: input, forget, cell, output.
private struct LSTMLayer {
    private let inputWeight: MLXArray
    private let hiddenWeight: MLXArray
    private let bias: MLXArray
    private let hidden: Int

    init(_ weights: ModelWeights, index: Int, hidden: Int) throws(GigaAMError) {
        inputWeight = try weights("weight_ih_l\(index)", shape: [4 * hidden, hidden]).transposed()
        hiddenWeight = try weights("weight_hh_l\(index)", shape: [4 * hidden, hidden]).transposed()
        bias =
            try weights("bias_ih_l\(index)", shape: [4 * hidden]) + weights("bias_hh_l\(index)", shape: [4 * hidden])
        self.hidden = hidden
    }

    func callAsFunction(_ input: MLXArray, hidden state: MLXArray, cell: MLXArray) -> (MLXArray, MLXArray) {
        let gates = matmul(input, inputWeight) + matmul(state, hiddenWeight) + bias
        let parts = split(gates, parts: 4, axis: -1)
        let nextCell = sigmoid(parts[1]) * cell + sigmoid(parts[0]) * tanh(parts[2])
        return (sigmoid(parts[3]) * tanh(nextCell), nextCell)
    }
}

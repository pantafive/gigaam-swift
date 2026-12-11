package import MLX

/// What a greedy decoder emitted for one recording.
package struct GreedyDecoding {
    /// Token ids in emission order.
    package var tokens: [Int] = []

    /// The encoder frame of each token.
    package var frames: [Int] = []

    /// The logits of every decision in decision order, `[decisions, classes]`, when the caller asked for them.
    package var decisionLogits: MLXArray?
}

/// What a greedy decoder carries from one stretch of encoder frames to the next of the same utterance.
package struct DecoderState {
    /// Encoder frames decoded so far; frames of later stretches count from here.
    package internal(set) var frameOffset = 0
    /// The CTC label of the last frame.
    var previousLabel: Int?
    /// The transducer's last token, predictor state and pending prediction.
    var transducer: TransducerState?

    package init() {}
}

/// The reference `CTCHead` with `CTCGreedyDecoding`: the argmax of every frame, with repeats and blanks removed.
package struct CTCHead {
    private let output: Linear
    private let blank: Int

    package init(_ weights: ModelWeights, width: Int, classes: Int) throws(GigaAMError) {
        output = try Linear(pointwise: weights.scoped("decoder_layers.0."), input: width, output: classes)
        blank = classes - 1
    }

    /// Decodes encoder frames of shape `[frames, width]` that follow the frames `state` has seen.
    package func decode(
        _ encoded: MLXArray,
        state: inout DecoderState,
        recordingDecisions: Bool = false,
    ) -> GreedyDecoding {
        var result = GreedyDecoding()
        guard encoded.dim(0) > 0 else {
            return result
        }
        let logits = output(encoded)
        let labels = argMax(logits, axis: -1).asArray(Int32.self)
        var previous = state.previousLabel ?? blank
        for (frame, label) in labels.map(Int.init).enumerated() {
            if label != blank && label != previous {
                result.tokens.append(label)
                result.frames.append(state.frameOffset + frame)
            }
            previous = label
        }
        state.previousLabel = previous
        state.frameOffset += labels.count
        if recordingDecisions {
            result.decisionLogits = logits
        }
        return result
    }
}

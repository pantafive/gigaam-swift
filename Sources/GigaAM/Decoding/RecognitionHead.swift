package import MLX

/// One head of a model: its greedy decoder and vocabulary.
package struct RecognitionHead {
    package let style: TranscriptStyle
    package let vocabulary: Vocabulary
    private let decoder: Decoder

    /// The head that `configuration` describes, with its weights under the head's prefix.
    package init(_ configuration: HeadConfiguration, encoderWidth: Int, weights: ModelWeights) throws(GigaAMError) {
        style = configuration.style
        vocabulary = Vocabulary(
            kind: configuration.tokenizer,
            pieces: configuration.vocabulary,
            unknownSurface: configuration.unknownSurface,
        )
        let scoped = weights.scoped(configuration.weightsPrefix)
        switch configuration.decoder {
        case .ctc(let classes):
            decoder = .ctc(try CTCHead(scoped, width: encoderWidth, classes: classes))
        case .transducer(let transducer):
            guard transducer.joint.encHidden == encoderWidth else {
                throw GigaAMError(.invalidModel, "The \(style) head does not match the encoder width")
            }
            decoder = .transducer(try TransducerHead(scoped, configuration: transducer))
        }
    }

    /// Decodes the encoder frames of one recording, `[frames, width]`.
    package func decode(_ encoded: MLXArray, recordingDecisions: Bool = false) -> GreedyDecoding {
        var state = DecoderState()
        return decode(encoded, state: &state, recordingDecisions: recordingDecisions)
    }

    /// Decodes encoder frames that follow the frames `state` has seen; token frames count from the first of them.
    package func decode(
        _ encoded: MLXArray,
        state: inout DecoderState,
        recordingDecisions: Bool = false,
    ) -> GreedyDecoding {
        switch decoder {
        case .ctc(let head):
            head.decode(encoded, state: &state, recordingDecisions: recordingDecisions)
        case .transducer(let head):
            head.decode(encoded, state: &state, recordingDecisions: recordingDecisions)
        }
    }

    private enum Decoder {
        case ctc(CTCHead)
        case transducer(TransducerHead)
    }
}

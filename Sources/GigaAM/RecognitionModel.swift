package import Foundation
package import MLX

/// A loaded model directory: feature extraction, the encoder and every head, run on one segment at a time.
package struct RecognitionModel {
    package static let sampleRate = 16_000
    /// The longest audio recognized in one pass, in seconds; segmentation never plans a longer segment.
    package static let longestSegment = 30.0

    package let manifest: ModelManifest
    package let heads: [TranscriptStyle: RecognitionHead]
    let features: LogMelSpectrogram
    let encoder: Encoder

    /// Whether voice activity segments end where their speech ends instead of after their padding.
    ///
    /// GigaAM Multilingual, the model with language conditioning, cuts the last word before trailing silence. The
    /// other models keep the segments of the reference long form, and with them its output.
    package var endsSegmentsAtSpeech: Bool {
        manifest.languageConditioning != nil
    }

    /// Loads `gigaam.json` and `model.safetensors` from a model directory.
    package init(contentsOf directory: URL) throws(GigaAMError) {
        manifest = try ModelManifest(contentsOf: directory.appending(path: "gigaam.json"))
        let weights = try ModelWeights(contentsOf: directory.appending(path: "model.safetensors"))
        let preprocessor = manifest.preprocessor
        guard preprocessor.sampleRate == Self.sampleRate else {
            throw GigaAMError(.invalidModel, "Unsupported sample rate \(preprocessor.sampleRate)")
        }
        let encoderFeatures: Int
        switch manifest.encoder {
        case .conformer(let configuration):
            guard manifest.languageConditioning == nil else {
                throw GigaAMError(.invalidModel, "This library version conditions only a Zapformer on the language")
            }
            encoderFeatures = configuration.featIn
            encoder = .conformer(try ConformerEncoder(configuration, weights: weights.scoped("encoder.")))
        case .zapformer(let configuration):
            encoderFeatures = configuration.inChannels
            try Self.requireRotaryTables(configuration, preprocessor, manifest.streamingContexts)
            encoder = .zapformer(
                try ZapformerEncoder(
                    configuration,
                    languageConditioning: manifest.languageConditioning,
                    modelWeights: weights,
                )
            )
        case .unsupported:
            throw GigaAMError(.invalidModel, "This library version cannot run the model's encoder")
        }
        guard encoderFeatures == preprocessor.features else {
            throw GigaAMError(.invalidModel, "The encoder does not take the preprocessor's features")
        }
        features = try LogMelSpectrogram(preprocessor, weights: weights)
        var heads: [TranscriptStyle: RecognitionHead] = [:]
        for head in manifest.heads {
            guard heads[head.style] == nil else {
                throw GigaAMError(.invalidModel, "The model has two \(head.style) heads")
            }
            heads[head.style] = try RecognitionHead(head, encoderWidth: encoder.width, weights: weights)
        }
        guard !heads.isEmpty else {
            throw GigaAMError(.invalidModel, "The model has no heads")
        }
        self.heads = heads
        try weights.requireEveryTensorRead()
        try weights.evaluate()
    }

    /// Throws unless the Zapformer's rotary tables cover the frames of the longest segment and those of every
    /// streaming chunk with its history, and every streaming chunk has its attention window.
    private static func requireRotaryTables(
        _ configuration: ZapformerConfiguration,
        _ preprocessor: PreprocessorConfiguration,
        _ contexts: [StreamingContext],
    ) throws(GigaAMError) {
        // Feature frames follow the uncentered window; the front end's two strided convolutions then halve them,
        // rounding up.
        let samples = Int(longestSegment) * sampleRate
        let featureFrames = (samples - preprocessor.winLength) / preprocessor.hopLength + 1
        guard configuration.maxSeqLen >= (featureFrames + 3) / 4 else {
            throw GigaAMError(.invalidModel, "The Zapformer's rotary tables are shorter than a 30-second segment")
        }
        // A stream rotates the cached frames and the chunk together, in front-end frames before any downsampling.
        let frameSamples = preprocessor.hopLength * ZapformerEncoder.subsampling
        for context in contexts {
            let chunk = context.futureContextMs * sampleRate / 1000 / frameSamples
            // Only dual-mode checkpoints list a window per chunk; the reference streams others another way.
            guard configuration.attentionWindows[chunk] != nil else {
                throw GigaAMError(
                    .invalidModel,
                    "The Zapformer has no attention window for streaming with a lookahead of "
                        + "\(context.futureContextMs) ms",
                )
            }
            guard configuration.maxSeqLen >= context.leftContext + chunk else {
                throw GigaAMError(
                    .invalidModel,
                    "The Zapformer's rotary tables are shorter than a streaming chunk with its history",
                )
            }
        }
    }

    /// Encoder frames of shape `[frames, width]` for mono 16 kHz samples; no frames for audio shorter than one window.
    package func encode(_ samples: MLXArray) -> MLXArray {
        let features = features(samples)
        guard features.dim(1) > 0 else {
            return MLXArray.zeros([0, 0])
        }
        return encoder(features)
    }

    enum Encoder {
        case conformer(ConformerEncoder)
        case zapformer(ZapformerEncoder)

        var width: Int {
            switch self {
            case .conformer(let encoder):
                encoder.width
            case .zapformer(let encoder):
                encoder.width
            }
        }

        func callAsFunction(_ features: MLXArray) -> MLXArray {
            switch self {
            case .conformer(let encoder):
                encoder(features)
            case .zapformer(let encoder):
                encoder(features)
            }
        }
    }

    /// Recognizes one segment of mono 16 kHz samples with the head of `style`.
    ///
    /// - Parameters:
    ///   - samples: The segment.
    ///   - style: One of the styles in ``heads``.
    ///   - offset: The time of the segment's first sample in the recording, added to every time.
    /// - Returns: The segment's text and timed words.
    package func recognize(_ samples: MLXArray, style: TranscriptStyle, offset: TimeInterval = 0) -> Transcript.Segment
    {
        let duration = Double(samples.dim(0)) / Double(Self.sampleRate)
        guard let head = heads[style] else {
            preconditionFailure("The caller checks the style against the model's heads")
        }
        let encoded = encode(samples)
        let decoded = head.decode(encoded)
        let frameCount = encoded.dim(0)
        let words =
            frameCount == 0
            ? []
            : head.vocabulary.words(
                tokens: decoded.tokens,
                frames: decoded.frames,
                frameDuration: duration / Double(frameCount),
                offset: offset,
            )
        return Transcript.Segment(
            text: head.vocabulary.text(decoded.tokens),
            start: offset,
            end: offset + duration,
            words: words,
        )
    }
}

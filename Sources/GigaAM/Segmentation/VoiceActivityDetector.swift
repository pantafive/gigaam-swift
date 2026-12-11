package import Foundation
package import MLX

/// The GigaAM voice activity detector: the speech probability of every encoder step, as the reference
/// `speech_probabilities` computes it.
///
/// The detector scores independent windows of `window_seconds` and a shorter last window. Each window is
/// computed on its own, so a caller can read and score long audio window by window.
package struct VoiceActivityDetector {
    /// The duration of one probability step in seconds.
    package let stepDuration: Double
    private let features: LogMelSpectrogram
    private let encoder: ConformerEncoder
    private let head: Linear
    /// The samples between the starts of consecutive windows.
    package let windowStride: Int
    /// The samples a complete window covers: ``windowStride`` plus the part of its last feature window past the hop.
    package let windowSpan: Int
    private let windowFrames: Int

    /// Loads `gigaam.json` and `model.safetensors` from the detector's directory.
    package init(contentsOf directory: URL) throws(GigaAMError) {
        let manifest = try VoiceActivityManifest(contentsOf: directory.appending(path: "gigaam.json"))
        let weights = try ModelWeights(contentsOf: directory.appending(path: "model.safetensors"))
        let preprocessor = manifest.preprocessor
        let configuration = manifest.encoder
        guard preprocessor.sampleRate == RecognitionModel.sampleRate, configuration.featIn == preprocessor.features
        else {
            throw GigaAMError(.invalidModel, "The voice activity detector does not take 16 kHz log-mel features")
        }
        features = try LogMelSpectrogram(preprocessor, weights: weights)
        encoder = try ConformerEncoder(configuration, weights: weights.scoped("encoder."))
        head = try Linear(pointwise: weights.scoped("head.decoder_layers.0."), input: configuration.dModel, output: 1)
        let stepSamples = configuration.subsamplingFactor * preprocessor.hopLength
        stepDuration = Double(stepSamples) / Double(preprocessor.sampleRate)
        let windowSamples = manifest.windowSeconds * Double(preprocessor.sampleRate)
        let windowSteps = Int((windowSamples / Double(stepSamples)).rounded(.toNearestOrEven))
        windowFrames = windowSteps * configuration.subsamplingFactor
        windowStride = windowFrames * preprocessor.hopLength
        windowSpan = (windowFrames - 1) * preprocessor.hopLength + preprocessor.winLength
        try weights.requireEveryTensorRead()
        try weights.evaluate()
    }

    /// The sample ranges of the windows the detector scores, in order.
    ///
    /// Complete windows overlap by the part of a feature window that reaches past their last hop. The last range
    /// holds the remaining feature frames. Audio shorter than one feature window has no windows.
    package func windows(sampleCount: Int) -> [Range<Int>] {
        let frames = features.frameCount(sampleCount: sampleCount)
        let complete = frames / windowFrames
        var windows = (0..<complete).map { $0 * windowStride..<$0 * windowStride + windowSpan }
        if !frames.isMultiple(of: windowFrames) {
            windows.append(complete * windowStride..<sampleCount)
        }
        return windows
    }

    /// The speech probabilities of one window's mono 16 kHz samples.
    package func probabilities(window samples: MLXArray) -> [Float] {
        let features = features(samples)
        guard features.dim(1) > 0 else {
            return []
        }
        return sigmoid(head(encoder(features))).reshaped(-1).asArray(Float.self)
    }

    /// The speech probabilities of mono 16 kHz samples, window by window.
    package func probabilities(_ samples: MLXArray) -> [Float] {
        windows(sampleCount: samples.dim(0)).flatMap { probabilities(window: samples[$0]) }
    }
}

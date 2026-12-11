package import MLX

/// Log-mel features as the reference `FeatureExtractor` computes them: a window without centering, a power
/// spectrum, mel filters and a natural logarithm clamped to `[1e-9, 1e9]`.
///
/// The window and the filters come from the model's weights, not from its settings. Every GigaAM v3 checkpoint
/// stores them rounded to bfloat16 and the reference computes with those values; exact ones change bands far below
/// the loudest one enough to reverse close decisions of the real models.
package struct LogMelSpectrogram: Sendable {
    package let melBins: Int
    package let windowLength: Int
    package let hopLength: Int
    private let window: [Float]
    private let filters: [Float]

    /// Reads the window and the mel filters of a model's feature extraction from its weights.
    ///
    /// Both must be stored in float32: features of quiet bands depend on every bit of them.
    package init(_ configuration: PreprocessorConfiguration, weights: ModelWeights) throws(GigaAMError) {
        let buffers = weights.scoped("preprocessor.featurizer.0.")
        let window = try buffers("spectrogram.window", shape: [configuration.winLength], stored: .float32)
        let filterShape = [configuration.winLength / 2 + 1, configuration.features]
        let filters = try buffers("mel_scale.fb", shape: filterShape, stored: .float32)
        self.window = window.asArray(Float.self)
        self.filters = filters.asArray(Float.self)
        guard self.window.allSatisfy(\.isFinite), self.filters.allSatisfy(\.isFinite) else {
            throw GigaAMError(.invalidModel, "The feature window or the mel filters hold a value that is not finite")
        }
        melBins = configuration.features
        windowLength = configuration.winLength
        hopLength = configuration.hopLength
    }

    /// The number of feature frames for a signal, as the reference `out_len` computes it.
    package func frameCount(sampleCount: Int) -> Int {
        sampleCount < windowLength ? 0 : (sampleCount - windowLength) / hopLength + 1
    }

    /// Features of a mono 16 kHz signal with shape `[melBins, frames]`.
    package func callAsFunction(_ samples: MLXArray) -> MLXArray {
        let frames = frameCount(sampleCount: samples.dim(0))
        guard frames > 0 else {
            return MLXArray.zeros([melBins, 0])
        }

        let framed = asStrided(samples, [frames, windowLength], strides: [hopLength, 1])
        let spectrum = MLXFFT.rfft(framed * MLXArray(window), axis: -1)
        let power = spectrum.realPart().square() + spectrum.imaginaryPart().square()
        let mel = matmul(power, MLXArray(filters, [windowLength / 2 + 1, melBins]))
        return log(clip(mel, min: 1e-9, max: 1e9)).transposed()
    }
}

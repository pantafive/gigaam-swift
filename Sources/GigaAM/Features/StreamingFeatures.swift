package import MLX

/// Log-mel features of a signal that arrives in pieces: each window once it is complete, as the reference
/// streaming computes them.
///
/// Without centering, the frames equal those of the whole signal, however it is split.
package struct StreamingFeatures {
    private let features: LogMelSpectrogram
    /// The samples from the start of the next window on.
    private var samples: [Float] = []

    package init(_ features: LogMelSpectrogram) {
        self.features = features
    }

    /// The features `[melBins, frames]` of the windows that `newSamples` complete.
    package mutating func append(_ newSamples: [Float]) -> MLXArray {
        samples += newSamples
        let frames = features.frameCount(sampleCount: samples.count)
        guard frames > 0 else {
            return MLXArray.zeros([features.melBins, 0])
        }
        let computed = features(MLXArray(samples))
        samples.removeFirst(frames * features.hopLength)
        return computed
    }

    /// Drops the samples of an incomplete window, for a new signal.
    package mutating func reset() {
        samples = []
    }
}

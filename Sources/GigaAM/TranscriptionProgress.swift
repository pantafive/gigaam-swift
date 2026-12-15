/// The share of a transcription that is complete.
///
/// A transcription reports its progress after each window of voice activity detection and after each recognized
/// segment. Detection, when segmentation runs it, fills the first few percent; recognition fills the rest in
/// proportion to the duration of the recognized segments.
public struct TranscriptionProgress: Hashable, Sendable {
    /// The share of the transcription that is complete, from 0 to 1.
    public let fractionCompleted: Double

    /// Creates a progress value, for example to preview a transcription in tests of an app.
    public init(fractionCompleted: Double) {
        self.fractionCompleted = fractionCompleted
    }
}

/// Turns the steps of a transcription into reports of a growing ``TranscriptionProgress``.
///
/// Each report is larger than the one before, and only the last one is 1.
package struct ProgressReporter {
    /// The share of the progress that voice activity detection fills when it runs.
    ///
    /// Detection reads the whole audio but costs a few percent of recognition: on five minutes of speech, about
    /// 0.8 seconds against about 30 seconds of recognition with v4 RNN-T.
    package static let detectionShare = 0.05

    private let report: @Sendable (TranscriptionProgress) -> Void
    private var reported = 0.0
    private var detectionDuration = 0.0
    private var detected = 0.0

    package init(_ report: @escaping @Sendable (TranscriptionProgress) -> Void) {
        self.report = report
    }

    /// Announces the duration in seconds that voice activity detection will read, before it starts.
    package mutating func planDetection(of duration: Double) {
        detectionDuration = duration
    }

    /// Records `duration` seconds that voice activity detection has read.
    package mutating func detect(_ duration: Double) {
        detected += duration
        guard detectionDuration > 0 else { return }
        send(Self.detectionShare * min(detected / detectionDuration, 1))
    }

    /// Records the share of the segment duration that is recognized.
    ///
    /// A whole share reports nothing: segments without duration may still follow it, so only ``finish()`` reports 1.
    package mutating func recognize(_ fraction: Double) {
        guard fraction < 1 else { return }
        let start = detectionDuration > 0 ? Self.detectionShare : 0
        send(start + (1 - start) * fraction)
    }

    /// Reports that the transcription is complete.
    package mutating func finish() {
        send(1)
    }

    private mutating func send(_ fraction: Double) {
        guard fraction > reported else { return }
        reported = fraction
        report(TranscriptionProgress(fractionCompleted: fraction))
    }
}

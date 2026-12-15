public import Foundation

/// How a transcriber splits audio into the stretches it recognizes one at a time.
///
/// The model recognizes at most 30 seconds of audio in one pass. The default,
/// ``automatic(maximumSegmentDuration:minimumPauseDuration:)``, recognizes short audio whole, as the reference
/// implementation's `transcribe` does, and splits longer audio at pauses found by the GigaAM voice activity
/// detector, as its `transcribe_longform` does; with ``GigaAMModel/multilingualV2RNNT`` those segments end where
/// their speech ends. Apps that already know where speech is, for example from their own voice activity detection or
/// speaker diarization, pass those time ranges with ``ranges(_:)`` instead.
public struct Segmentation: Hashable, Sendable {
    private enum Strategy: Hashable {
        case automatic(VoiceActivity)
        case voiceActivity(VoiceActivity)
        case ranges([Range<TimeInterval>])
    }

    private struct VoiceActivity: Hashable {
        let maximumSegmentDuration: Duration
        let minimumPauseDuration: Duration

        init(maximumSegmentDuration: Duration, minimumPauseDuration: Duration) {
            self.maximumSegmentDuration = min(
                max(maximumSegmentDuration, .seconds(1)),
                .seconds(RecognitionModel.longestSegment),
            )
            self.minimumPauseDuration = min(max(minimumPauseDuration, .zero), self.maximumSegmentDuration / 2)
        }

        var plan: VoiceActivityPlan {
            VoiceActivityPlan(
                maximumDuration: Self.seconds(maximumSegmentDuration),
                mergeGap: Self.seconds(minimumPauseDuration),
            )
        }

        private static func seconds(_ duration: Duration) -> Double {
            let (seconds, attoseconds) = duration.components
            return Double(seconds) + Double(attoseconds) * 1e-18
        }
    }

    private let strategy: Strategy

    /// How the audio is split, with durations in seconds.
    package enum Plan: Equatable {
        /// One segment when the audio fits `maximumDuration`, voice activity detection otherwise.
        case automatic(VoiceActivityPlan)
        /// Voice activity detection whatever the length.
        case voiceActivity(VoiceActivityPlan)
        /// The caller's ranges; voice activity detection inside those longer than 30 seconds.
        case ranges([Range<TimeInterval>])
    }

    /// The plan this segmentation describes.
    package var plan: Plan {
        switch strategy {
        case .automatic(let options):
            .automatic(options.plan)
        case .voiceActivity(let options):
            .voiceActivity(options.plan)
        case .ranges(let ranges):
            .ranges(ranges)
        }
    }

    private init(_ strategy: Strategy) {
        self.strategy = strategy
    }

    /// Recognizes audio of up to `maximumSegmentDuration` as one segment and splits longer audio like
    /// ``voiceActivity(maximumSegmentDuration:minimumPauseDuration:)``.
    ///
    /// Short audio skips voice activity detection, so a quiet or brief utterance is never dropped as silence. Audio
    /// without samples has no segments, as with voice activity detection.
    ///
    /// - Parameters:
    ///   - maximumSegmentDuration: The longest segment to recognize in one pass, from 1 to 30 seconds.
    ///   - minimumPauseDuration: The shortest silence that separates two segments of longer audio, from zero to half
    ///     of `maximumSegmentDuration`.
    /// - Returns: The segmentation; values outside their ranges are clamped to them.
    public static func automatic(
        maximumSegmentDuration: Duration = .seconds(30),
        minimumPauseDuration: Duration = .milliseconds(700),
    ) -> Self {
        let options = VoiceActivity(
            maximumSegmentDuration: maximumSegmentDuration,
            minimumPauseDuration: minimumPauseDuration,
        )
        return Self(.automatic(options))
    }

    /// Splits the audio at pauses found by the GigaAM voice activity detector, whatever its length.
    ///
    /// Silence and non-speech sounds are not recognized, so they cannot produce spurious words. Speech that runs
    /// longer than `maximumSegmentDuration` without a pause is cut where the detector is least sure of speech,
    /// which may split a word. With ``GigaAMModel/multilingualV2RNNT`` a segment ends where its speech ends; other
    /// models keep the detector's padding after it, as the reference does.
    ///
    /// - Parameters:
    ///   - maximumSegmentDuration: The longest segment to recognize in one pass, from 1 to 30 seconds. Shorter
    ///     segments use less memory; longer ones give the model more context.
    ///   - minimumPauseDuration: The shortest silence that separates two segments, from zero to half of
    ///     `maximumSegmentDuration`; speech separated by a shorter silence stays in one segment while it fits
    ///     `maximumSegmentDuration`.
    /// - Returns: The segmentation; values outside their ranges are clamped to them.
    public static func voiceActivity(
        maximumSegmentDuration: Duration = .seconds(30),
        minimumPauseDuration: Duration = .milliseconds(700),
    ) -> Self {
        let options = VoiceActivity(
            maximumSegmentDuration: maximumSegmentDuration,
            minimumPauseDuration: minimumPauseDuration,
        )
        return Self(.voiceActivity(options))
    }

    /// Recognizes the given time ranges of the audio, in seconds, and nothing else.
    ///
    /// Each range of 30 seconds or less becomes one ``Transcript/Segment``, in the order given. A longer range is
    /// split into several segments at pauses found by the voice activity detector, which drops the silence between
    /// them, as ``voiceActivity(maximumSegmentDuration:minimumPauseDuration:)`` does; a longer range where the
    /// detector finds no speech is split into equal parts of at most 30 seconds.
    /// Parts of a range outside the audio are ignored.
    ///
    /// - Parameter ranges: The stretches of speech to recognize.
    /// - Returns: The segmentation.
    public static func ranges(_ ranges: [Range<TimeInterval>]) -> Self {
        Self(.ranges(ranges))
    }
}

/// The segment limit and the pause that separates segments, in seconds.
package struct VoiceActivityPlan: Equatable {
    package var maximumDuration = RecognitionModel.longestSegment
    package var mergeGap = 0.7
}

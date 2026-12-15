package import AVFAudio
package import Foundation
import MLX

/// Audio to recognize, opened anew for every pass over it.
package enum AudioInput {
    case file(URL)
    case buffer(AVAudioPCMBuffer)
    case samples(Samples)

    /// Mono samples with their sample rate in hertz.
    package struct Samples {
        let values: [Float]
        let sampleRate: Double
    }

    func reader() throws(GigaAMError) -> AudioReader {
        switch self {
        case .file(let url):
            try AudioReader(contentsOf: url)
        case .buffer(let buffer):
            try AudioReader(buffer: buffer)
        case .samples(let samples):
            try AudioReader(samples: samples.values, sampleRate: samples.sampleRate)
        }
    }
}

/// A loaded model with its voice activity detector: the segmentation, reading and recognition of audio of any
/// length, as the reference `transcribe` and `transcribe_longform` do it.
///
/// Every method runs on the caller's actor and yields between VAD windows and between segments, checking for
/// cancellation each time.
package struct Recognizer {
    /// The longest caller range recognized as one segment, in seconds.
    package static let rangeLimit = RecognitionModel.longestSegment

    package let model: RecognitionModel
    package let detector: VoiceActivityDetector

    /// Loads a model directory with the voice activity detector in its `vad` subdirectory, conditioned on the
    /// `language` tag when the model has language conditioning.
    package init(contentsOf directory: URL, language: String? = nil) throws(GigaAMError) {
        let detectorDirectory = directory.appending(path: "vad")
        guard FileManager.default.fileExists(atPath: detectorDirectory.path) else {
            throw GigaAMError(.invalidModel, "The model directory has no voice activity detector in vad/")
        }
        model = try RecognitionModel(contentsOf: directory, language: language)
        detector = try VoiceActivityDetector(contentsOf: detectorDirectory)
    }

    /// Splits the audio as `segmentation` describes and recognizes each segment with the head of `style`, reporting
    /// the growing share of the work that is complete to `progress`.
    package func transcribe(
        _ input: AudioInput,
        style: TranscriptStyle,
        segmentation: Segmentation,
        progress: @escaping @Sendable (TranscriptionProgress) -> Void = { _ in },
        isolation: isolated (any Actor)? = #isolation,
    ) async throws(GigaAMError) -> Transcript {
        var reporter = ProgressReporter(progress)
        let segments = try await plan(input, segmentation.plan, reporter: &reporter, isolation: isolation)
        return try await recognize(input, segments: segments, style: style, reporter: &reporter, isolation: isolation)
    }

    /// Recognizes the given segments, in seconds, and returns them in the same order.
    ///
    /// Segments are read in order of their start, in one pass over the audio. Each keeps its bounds; its words are
    /// timed from the samples between them.
    package func recognize(
        _ input: AudioInput,
        segments: [Range<Double>],
        style: TranscriptStyle,
        reporter: inout ProgressReporter,
        isolation: isolated (any Actor)? = #isolation,
    ) async throws(GigaAMError) -> Transcript {
        let order = segments.indices.sorted { (segments[$0].lowerBound, $0) < (segments[$1].lowerBound, $1) }
        let reader = try input.reader()
        let totalDuration = segments.reduce(0) { $0 + $1.upperBound - $1.lowerBound }
        var recognizedDuration = 0.0
        var recognizedCount = 0
        var recognized = [Transcript.Segment?](repeating: nil, count: segments.count)
        for index in order {
            try checkCancellation()
            let segment = segments[index]
            let first = Self.sampleIndex(segment.lowerBound)
            let samples = try reader.samples(in: first..<max(Self.sampleIndex(segment.upperBound), first))
            let result = model.recognize(MLXArray(samples), style: style, offset: segment.lowerBound)
            // MLX keeps freed buffers for reuse up to a limit of about the device's RAM, and segments of different
            // lengths rarely reuse them, so the cache would grow by every segment's working set. Freeing it bounds
            // the process to the weights and one segment's buffers without changing the cache limit, which is shared
            // with the app's other MLX models.
            Memory.clearCache()
            recognized[index] = Transcript.Segment(
                text: result.text,
                start: segment.lowerBound,
                end: segment.upperBound,
                words: result.words,
            )
            recognizedDuration += segment.upperBound - segment.lowerBound
            recognizedCount += 1
            // The last segment is reported by `finish`, as exactly 1.
            if recognizedCount < segments.count, totalDuration > 0 {
                reporter.recognize(recognizedDuration / totalDuration)
            }
            await Task.yield()
        }
        reporter.finish()
        return Transcript(segments: recognized.compactMap(\.self))
    }

    /// The segments to recognize, in seconds.
    private func plan(
        _ input: AudioInput,
        _ plan: Segmentation.Plan,
        reporter: inout ProgressReporter,
        isolation: isolated (any Actor)?,
    ) async throws(GigaAMError) -> [Range<Double>] {
        switch plan {
        case .automatic(let options):
            let duration = try input.reader().duration
            guard duration > options.maximumDuration else {
                return duration > 0 ? [0..<duration] : []
            }
            return try await detectSegments(
                input,
                within: nil,
                options: options,
                reporter: &reporter,
                isolation: isolation,
            )
        case .voiceActivity(let options):
            return try await detectSegments(
                input,
                within: nil,
                options: options,
                reporter: &reporter,
                isolation: isolation,
            )
        case .ranges(let ranges):
            let duration = try input.reader().duration
            let clamped = ranges.map { range in
                let lower = min(max(range.lowerBound, 0), duration)
                return lower..<min(max(range.upperBound, lower), duration)
            }
            let long = clamped.filter { $0.upperBound - $0.lowerBound > Self.rangeLimit }
            reporter.planDetection(of: long.reduce(0) { $0 + $1.upperBound - $1.lowerBound })
            var segments: [Range<Double>] = []
            for range in clamped {
                guard range.upperBound - range.lowerBound > Self.rangeLimit else {
                    segments.append(range)
                    continue
                }
                let options = VoiceActivityPlan(maximumDuration: Self.rangeLimit)
                let found = try await detectSegments(
                    input,
                    within: range,
                    options: options,
                    reporter: &reporter,
                    isolation: isolation,
                )
                segments += found.isEmpty ? Self.equalParts(of: range) : found
            }
            return segments
        }
    }

    /// The segments that the voice activity detector finds in the audio or in `range` of it.
    ///
    /// Detection over the whole audio announces its duration to `reporter`; for ranges the caller announces their
    /// total in advance.
    private func detectSegments(
        _ input: AudioInput,
        within range: Range<Double>?,
        options: VoiceActivityPlan,
        reporter: inout ProgressReporter,
        isolation: isolated (any Actor)?,
    ) async throws(GigaAMError) -> [Range<Double>] {
        let reader = try input.reader()
        if range == nil {
            reporter.planDetection(of: reader.duration)
        }
        let first = range.map { Self.sampleIndex($0.lowerBound) } ?? 0
        let limit = range.map { Self.sampleIndex($0.upperBound) } ?? Int.max
        var probabilities: [Float] = []
        var start = first
        var sampleCount = 0
        while true {
            try checkCancellation()
            let samples = try reader.samples(in: start..<min(start + detector.windowSpan, limit))
            probabilities += detector.probabilities(window: MLXArray(samples))
            let read = samples.count == detector.windowSpan ? detector.windowStride : samples.count
            reporter.detect(Double(read) / AudioReader.sampleRate)
            guard samples.count == detector.windowSpan else {
                sampleCount = start - first + samples.count
                break
            }
            start += detector.windowStride
            await Task.yield()
        }
        var planner = SegmentPlanner(stepDuration: detector.stepDuration)
        planner.maximumDuration = options.maximumDuration
        planner.mergeGap = options.mergeGap
        let offset = range?.lowerBound ?? 0
        let duration = Double(sampleCount) / AudioReader.sampleRate
        return planner.segments(probabilities: probabilities, duration: duration).map {
            offset + $0.lowerBound..<offset + $0.upperBound
        }
    }

    private func checkCancellation() throws(GigaAMError) {
        if Task.isCancelled {
            throw GigaAMError(.cancelled, "The recognition was cancelled")
        }
    }

    /// The sample at `time` seconds, rounded as the reference rounds segment bounds.
    private static func sampleIndex(_ time: Double) -> Int {
        Int((time * AudioReader.sampleRate).rounded(.toNearestOrEven))
    }

    /// A range split into the fewest equal parts of at most ``rangeLimit``, for ranges without detected speech.
    private static func equalParts(of range: Range<Double>) -> [Range<Double>] {
        let parts = Int(((range.upperBound - range.lowerBound) / rangeLimit).rounded(.up))
        let length = (range.upperBound - range.lowerBound) / Double(parts)
        return (0..<parts).map { part in
            let start = range.lowerBound + Double(part) * length
            return start..<(part == parts - 1 ? range.upperBound : start + length)
        }
    }
}

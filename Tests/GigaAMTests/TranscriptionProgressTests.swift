import AVFAudio
import Foundation
import Testing

@testable import GigaAM

struct TranscriptionProgressTests {
    @Test
    func rangesReportTheShareOfRecognizedDuration() async throws {
        let transcriber = try await Self.transcriber()
        let log = ProgressLog()

        _ = try await transcriber.transcribe(
            contentsOf: Fixtures.url("audio/ru-short.wav"),
            segmentation: .ranges([4..<6, 0..<1, 1..<4]),
            progress: log.record,
        )

        let values = log.values
        #expect(values.count == 3)
        #expect(abs(values[0] - 1.0 / 6) < 1e-9)
        #expect(abs(values[1] - 4.0 / 6) < 1e-9)
        #expect(values.last == 1)
    }

    @Test
    func voiceActivityReportsDetectionAndThenRecognition() async throws {
        let transcriber = try await Self.transcriber()
        let log = ProgressLog()

        let transcript = try await transcriber.transcribe(
            contentsOf: Fixtures.url("audio/ru-long.wav"),
            segmentation: .voiceActivity(maximumSegmentDuration: .seconds(5)),
            progress: log.record,
        )

        let values = log.values
        Self.expectGrowingToOne(values)
        #expect(values.contains { $0 > 0 && $0 <= ProgressReporter.detectionShare })
        #expect(values.filter { $0 > ProgressReporter.detectionShare }.count == max(transcript.segments.count, 1))
    }

    @Test
    func longRangesReportTheirDetection() async throws {
        let transcriber = try await Self.transcriber()
        let speech = try Fixtures.recording("ru-long")
        let log = ProgressLog()

        _ = try await transcriber.transcribe(
            samples: speech + speech + speech + speech,
            sampleRate: 16_000,
            segmentation: .ranges([65..<100, 5..<40, 40..<65]),
            progress: log.record,
        )

        let values = log.values
        Self.expectGrowingToOne(values)
        #expect(values.filter { $0 <= ProgressReporter.detectionShare + 1e-9 }.count > 2)
        #expect(values.filter { $0 > ProgressReporter.detectionShare + 1e-9 }.count > 2)
    }

    /// Without voice activity detection a single segment completes the work in one report.
    @Test
    func shortAndEmptyAudioReportOnlyCompletion() async throws {
        let transcriber = try await Self.transcriber()
        let short = try Fixtures.recording("ru-short")

        for (samples, segmentation) in [
            (short, Segmentation.automatic()), ([], .automatic()), ([], .voiceActivity()),
        ] {
            let log = ProgressLog()
            _ = try await transcriber.transcribe(
                samples: samples,
                sampleRate: 16_000,
                segmentation: segmentation,
                progress: log.record,
            )
            #expect(log.values == [1], "\(samples.count) \(segmentation)")
        }
    }

    @Test
    func everyInputReportsProgress() async throws {
        let transcriber = try await Self.transcriber()
        let url = try Fixtures.url("audio/ru-short.wav")
        let file = try AVAudioFile(forReading: url)
        let buffer = try #require(
            AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
        )
        try file.read(into: buffer)
        let logs = [ProgressLog(), ProgressLog(), ProgressLog()]

        _ = try await transcriber.transcribe(contentsOf: url, progress: logs[0].record)
        _ = try await transcriber.transcribe(buffer, progress: logs[1].record)
        _ = try await transcriber.transcribe(samples: Fixtures.recording("ru-short"), sampleRate: 16_000) {
            logs[2].record($0)
        }

        #expect(logs.map(\.values) == [[1], [1], [1]])
    }

    @Test
    func noReportFollowsCancellation() async throws {
        let transcriber = try await Self.transcriber()
        let url = try Fixtures.url("audio/ru-short.wav")
        let log = ProgressLog()

        // The report cancels the task that runs the recognition; the next segment then throws.
        let task = Task {
            try await transcriber.transcribe(contentsOf: url, segmentation: .ranges([0..<2, 2..<4, 4..<6])) {
                log.record($0)
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        await #expect {
            try await task.value
        } throws: {
            ($0 as? GigaAMError)?.code == .cancelled
        }
        #expect(log.values.count == 1)
    }

    /// An empty last range leaves recognition unfinished when the other ranges are done, so 1 waits for its end.
    @Test
    func anEmptyLastRangeDelaysCompletion() async throws {
        let transcriber = try await Self.transcriber()
        let url = try Fixtures.url("audio/ru-short.wav")
        let log = ProgressLog()

        // Each report cancels the task, so a report of 1 before the empty range would make it throw.
        let task = Task {
            try await transcriber.transcribe(contentsOf: url, segmentation: .ranges([0..<2, 2..<2])) {
                log.record($0)
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        let transcript = try await task.value

        #expect(transcript.segments.count == 2)
        #expect(log.values == [1])
    }

    /// The documented ways to show progress compile against the API.
    @Test
    func documentedUsesCompile() async throws {
        let transcriber = try await Self.transcriber()
        let viewModel = ViewModel()
        let chunks = ChunkLog()
        let onChunkProgress: (@Sendable (Int, Int) -> Void)? = chunks.record
        let url = try Fixtures.url("audio/ru-short.wav")

        _ = try await transcriber.transcribe(contentsOf: url) { progress in
            DispatchQueue.main.async { viewModel.fractionCompleted = progress.fractionCompleted }
        }
        _ = try await transcriber.transcribe(contentsOf: url) { [onChunkProgress] progress in
            onChunkProgress?(Int((progress.fractionCompleted * 100).rounded()), 100)
        }

        #expect(chunks.values == [[100, 100]])
    }

    @Test
    func onlyFinishingReportsOne() {
        let log = ProgressLog()
        var reporter = ProgressReporter(log.record)

        reporter.recognize(0.5)
        reporter.recognize(1)
        reporter.recognize(1.5)
        reporter.finish()

        #expect(log.values == [0.5, 1])
    }

    private static func expectGrowingToOne(_ values: [Double], sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(zip(values, values.dropFirst()).allSatisfy { $0 < $1 }, sourceLocation: sourceLocation)
        #expect(values.first.map { $0 > 0 } == true, sourceLocation: sourceLocation)
        #expect(values.last == 1, sourceLocation: sourceLocation)
    }

    /// A transcriber of the tiny RNN-T model, which has only raw text.
    private static func transcriber() async throws -> Transcriber {
        try await Transcriber(contentsOf: TinyModel("tiny-conformer-rnnt").directoryWithDetector())
    }
}

@MainActor
private final class ViewModel {
    var fractionCompleted = 0.0

    nonisolated init() {}
}

/// Collects progress reports, which arrive on the transcriber's queue.
private final class ProgressLog: @unchecked Sendable {
    private let lock = NSLock()
    private var reports: [Double] = []

    var values: [Double] {
        lock.withLock { reports }
    }

    func record(_ progress: TranscriptionProgress) {
        lock.withLock { reports.append(progress.fractionCompleted) }
    }
}

/// Collects `(completed, total)` pairs of a chunk counter.
private final class ChunkLog: @unchecked Sendable {
    private let lock = NSLock()
    private var reports: [[Int]] = []

    var values: [[Int]] {
        lock.withLock { reports }
    }

    func record(_ completed: Int, _ total: Int) {
        lock.withLock { reports.append([completed, total]) }
    }
}

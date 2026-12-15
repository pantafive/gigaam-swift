import AVFAudio
import Foundation
import GigaAM
import Testing

/// The converted ai-sage models against the reference transcripts in `Fixtures/reference.json`.
///
/// `GIGAAM_MODELS` names the directory that `gigaam-convert` wrote, or `GIGAAM_MODEL_STORE` a `ModelStore`
/// directory that the tests download the pinned releases into; `xcodebuild` passes them to the tests with the
/// `TEST_RUNNER_` prefix. Without either every test fails, so a run that lost the variable cannot pass having
/// checked nothing; runs without the models skip the suite with `-skip-testing:GigaAMModelTests`.
@Suite(.serialized)
struct RealModelTests {
    @Test(arguments: RealModels.cases)
    func clipsMatchTheReference(_ model: RealModels.Case) async throws {
        let reference = try RealModels.reference(model)
        let transcriber = try await RealModels.transcriber(model.identifier)
        for (clip, expected) in reference.clips {
            let transcript = try await transcriber.transcribe(contentsOf: RealModels.audio(clip), style: model.style)
            let segment = try #require(transcript.segments.first, "\(model) \(clip)")
            #expect(transcript.segments.count == 1, "\(model) \(clip)")
            #expect(segment.text == expected.text, "\(model) \(clip) text")
            expectSameWords(segment.words, expected.words, "\(model) \(clip)")
        }
    }

    @Test(arguments: RealModels.cases.filter { $0.identifier.hasPrefix("multilingual") })
    func languageHintsMatchTheReference(_ model: RealModels.Case) async throws {
        let reference = try RealModels.reference(model)
        #expect(!reference.hints.isEmpty, "\(model) has no hints")
        for (tag, clips) in reference.hints {
            let transcriber = try await RealModels.transcriber(model.identifier, language: tag)
            for (clip, expected) in clips {
                let url = RealModels.audio(clip)
                let transcript = try await transcriber.transcribe(contentsOf: url, style: model.style)
                let segment = try #require(transcript.segments.first, "\(model) \(tag) \(clip)")
                #expect(transcript.segments.count == 1, "\(model) \(tag) \(clip)")
                #expect(segment.text == expected.text, "\(model) \(tag) \(clip) text")
                expectSameWords(segment.words, expected.words, "\(model) \(tag) \(clip)")
            }
        }
    }

    @Test(arguments: RealModels.cases)
    func longAudioMatchesTheReferenceLongForm(_ model: RealModels.Case) async throws {
        let reference = try RealModels.reference(model)
        let transcriber = try await RealModels.transcriber(model.identifier)

        let samples = try RealModels.joined()
        let progress = ProgressLog()
        let transcript = try await transcriber.transcribe(
            samples: samples,
            sampleRate: 16_000,
            style: model.style,
            progress: progress.record,
        )

        #expect(transcript.segments.map(\.text) == reference.joined.map(\.text), "\(model) texts")
        let values = progress.values
        #expect(zip(values, values.dropFirst()).allSatisfy { $0 < $1 } && values.last == 1, "\(model) progress")
        #expect(
            values.filter { $0 > ProgressReporter.detectionShare }.count == transcript.segments.count,
            "\(model) progress",
        )
        for (segment, expected) in zip(transcript.segments, reference.joined) {
            #expect(abs(segment.start - expected.start) <= RealModels.timeTolerance, "\(model) \(segment)")
            #expect(abs(segment.end - expected.end) <= RealModels.timeTolerance, "\(model) \(segment)")
            expectSameWords(segment.words, expected.words, "\(model) joined")
        }
    }

    @Test(arguments: RealModels.streamingCases)
    func streamsLikeTheReference(_ model: RealModels.Case) async throws {
        let reference = try RealModels.reference(model)
        let transcriber = try await RealModels.transcriber(model.identifier)
        let lookaheads = reference.streaming.keys.compactMap(Int.init).sorted()
        #expect(transcriber.streamingLookaheads == lookaheads.map { .milliseconds($0) }, "\(model) lookaheads")
        for lookahead in lookaheads {
            let recording = try #require(reference.streaming["\(lookahead)"])
            let samples = try RealModels.samples(recording.clip)
            let stream = try await transcriber.makeStream(lookahead: .milliseconds(lookahead), style: model.style)
            var updates: [StreamingUpdate] = []
            for start in stride(from: 0, to: samples.count, by: recording.packetSamples) {
                let piece = Array(samples[start..<min(start + recording.packetSamples, samples.count)])
                updates.append(try await stream.append(samples: piece, sampleRate: 16_000))
            }
            updates.append(try await stream.finish())

            let label = "\(model) \(lookahead) ms"
            #expect(updates.count == recording.packets.count, "\(label) updates")
            for (index, (update, packet)) in zip(updates, recording.packets).enumerated() {
                expectSameWords(update.finalizedWords, packet.words, "\(label) packet \(index)")
            }
        }
    }
}

/// Records an issue unless words have the reference texts and times.
private func expectSameWords(
    _ words: [Transcript.Word],
    _ reference: [RealModels.Word],
    _ label: String,
    sourceLocation: SourceLocation = #_sourceLocation,
) {
    #expect(words.map(\.text) == reference.map(\.text), "\(label) words", sourceLocation: sourceLocation)
    for (word, expected) in zip(words, reference) {
        let close =
            abs(word.start - expected.start) <= RealModels.timeTolerance
            && abs(word.end - expected.end) <= RealModels.timeTolerance
        #expect(close, "\(label) \(word) differs from \(expected)", sourceLocation: sourceLocation)
    }
}

/// The converted models, the reference transcripts and the audio they were computed from.
enum RealModels {
    /// A converted model with one of its text styles.
    struct Case: Sendable, CustomTestStringConvertible {
        let identifier: String
        let style: TranscriptStyle

        var testDescription: String {
            "\(identifier) \(style)"
        }
    }

    /// Every catalog model with every style it has.
    static let cases = [
        Case(identifier: "v3-ctc", style: .raw),
        Case(identifier: "v3-rnnt", style: .raw),
        Case(identifier: "v3-e2e-ctc", style: .formatted),
        Case(identifier: "v3-e2e-rnnt", style: .formatted),
        Case(identifier: "v4-ctc", style: .formatted),
        Case(identifier: "v4-ctc", style: .raw),
        Case(identifier: "v4-rnnt", style: .formatted),
        Case(identifier: "v4-rnnt", style: .raw),
        Case(identifier: "multilingual-v2-rnnt", style: .formatted),
        Case(identifier: "multilingual-v2-rnnt", style: .raw),
    ]

    /// The cases of the models that stream.
    static let streamingCases = cases.filter { !$0.identifier.hasPrefix("v3") }

    /// The reference rounds times to microseconds.
    static let timeTolerance = 1e-6

    static let directory = ProcessInfo.processInfo.environment["GIGAAM_MODELS"].map { URL(filePath: $0) }

    static let store = ProcessInfo.processInfo.environment["GIGAAM_MODEL_STORE"].map {
        ModelStore(directory: URL(filePath: $0))
    }

    struct Word: Decodable, Sendable {
        let text: String
        let start: Double
        let end: Double
    }

    struct Segment: Decodable, Sendable {
        let text: String
        let start: Double
        let end: Double
        let words: [Word]
    }

    struct Clip: Decodable, Sendable {
        let text: String
        let words: [Word]
    }

    /// The text and words that one call of the reference `GigaAMStreaming` published.
    struct Packet: Decodable, Sendable {
        let text: String
        let words: [Word]
    }

    /// One clip streamed in packets of `packetSamples`, then flushed.
    struct StreamingRecording: Decodable, Sendable {
        let packetSamples: Int
        let clip: String
        let packets: [Packet]
    }

    struct Model: Decodable, Sendable {
        let clips: [String: Clip]
        /// The clips recognized with a language hint, by tag; empty for models without language conditioning.
        let hints: [String: [String: Clip]]
        let joined: [Segment]
        /// Streaming recognition by lookahead in milliseconds; empty for models that cannot stream.
        let streaming: [String: StreamingRecording]

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: ModelKey.self)
            clips = try container.decode([String: Clip].self, forKey: .clips)
            hints = try container.decodeIfPresent([String: [String: Clip]].self, forKey: .hints) ?? [:]
            joined = try container.decode([Segment].self, forKey: .joined)
            streaming = try container.decodeIfPresent([String: StreamingRecording].self, forKey: .streaming) ?? [:]
        }
    }

    struct Reference: Decodable, Sendable {
        let clips: [String]
        let gapSeconds: Double
        /// Transcripts by model and by `formatted` or `raw` style.
        let models: [String: [String: Model]]
    }

    /// Loads a converted model from `GIGAAM_MODELS`, or downloads the pinned release into `GIGAAM_MODEL_STORE`.
    static func transcriber(_ identifier: String, language: String? = nil) async throws -> Transcriber {
        if let directory {
            let url = directory.appending(path: identifier)
            try #require(FileManager.default.fileExists(atPath: url.path), "\(identifier) is not in GIGAAM_MODELS")
            return try await Transcriber(contentsOf: url, language: language)
        }
        let store = try #require(store, "Set GIGAAM_MODELS to the output of gigaam-convert or GIGAAM_MODEL_STORE")
        let model = try #require(GigaAMModel(identifier: identifier), "\(identifier) is not a catalog model")
        try await store.download(model)
        return try await Transcriber(model: model, store: store, language: language)
    }

    static func reference() throws -> Reference {
        let url = try #require(Bundle.module.url(forResource: "Fixtures/reference", withExtension: "json"))
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Reference.self, from: Data(contentsOf: url))
    }

    static func reference(_ model: Case) throws -> Model {
        let style = model.style == .formatted ? "formatted" : "raw"
        return try #require(try reference().models[model.identifier]?[style], "No reference for \(model)")
    }

    /// A speech clip of the tier 1 fixtures.
    static func audio(_ clip: String) -> URL {
        URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "GigaAMTests/Fixtures/audio/\(clip).wav")
    }

    /// The clips joined by pauses, as the reference wrote them to a 16-bit file.
    static func joined() throws -> [Float] {
        let reference = try reference()
        let gap = [Float](repeating: 0, count: Int((reference.gapSeconds * 16_000).rounded()))
        var samples: [Float] = []
        for (index, clip) in reference.clips.enumerated() {
            if index > 0 {
                samples += gap
            }
            samples += try Self.samples(clip)
        }
        return samples
    }

    /// The 16 kHz mono samples of a speech clip.
    static func samples(_ clip: String) throws -> [Float] {
        let file = try AVAudioFile(forReading: audio(clip))
        let buffer = try #require(
            AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
        )
        try file.read(into: buffer)
        let channel = try #require(buffer.floatChannelData)
        return Array(UnsafeBufferPointer(start: channel[0], count: Int(buffer.frameLength)))
    }
}

/// The keys of a model's reference, for ``RealModels/Model`` with optional hint and streaming references.
private enum ModelKey: String, CodingKey {
    case clips, hints, joined, streaming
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

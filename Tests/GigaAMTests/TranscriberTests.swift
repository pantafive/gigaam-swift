import Foundation
import Testing

@testable import GigaAM

struct TranscriberTests {
    @Test(arguments: TinyModel.all)
    func shortFilesAreOneSegmentWithTheReferenceText(_ name: String) async throws {
        let model = try TinyModel(name)
        let transcriber = try await Transcriber(contentsOf: model.directoryWithDetector())

        for style in transcriber.styles {
            let transcript = try await transcriber.transcribe(
                contentsOf: Fixtures.url("audio/ru-short.wav"),
                style: style,
            )

            let styleName = style == .formatted ? "formatted" : "raw"
            let reference = try #require(model.recordings.recordings["ru-short"]?.heads[styleName])
            #expect(transcript.segments.count == 1)
            #expect(transcript.segments.first?.start == 0)
            #expect(transcript.segments.first?.end == 6)
            #expect(transcript.segments.first?.text == reference.text)
            expectSameWords(transcript.words, reference.words, "\(name) \(styleName)")
        }
    }

    @Test
    func unknownLanguagesAreUnsupported() async throws {
        let directory = try TinyModel("tiny-multilingual-rnnt").directoryWithDetector()

        for language in ["xx", "ru-xx", "ru--en", ""] {
            await #expect {
                try await Transcriber(contentsOf: directory, language: language)
            } throws: { error in
                (error as? GigaAMError)?.code == .unsupportedLanguage
            }
        }
    }

    /// Models without language conditioning load with any hint, as without one.
    @Test(arguments: ["tiny-conformer-ctc", "tiny-zapformer-rnnt"])
    func modelsWithoutLanguagesIgnoreTheHint(_ name: String) async throws {
        let directory = try TinyModel(name).directoryWithDetector()
        let url = try Fixtures.url("audio/ru-short.wav")

        let hinted = try await Transcriber(contentsOf: directory, language: "xx").transcribe(contentsOf: url)
        let plain = try await Transcriber(contentsOf: directory).transcribe(contentsOf: url)

        #expect(hinted == plain)
    }

    @Test
    func samplesAndFilesGiveTheSameTranscript() async throws {
        let transcriber = try await Self.transcriber()
        let samples = try Fixtures.recording("ru-short")

        let fromSamples = try await transcriber.transcribe(samples: samples, sampleRate: 16_000)
        let fromFile = try await transcriber.transcribe(contentsOf: Fixtures.url("audio/ru-short.wav"))

        #expect(fromSamples == fromFile)
    }

    /// Without samples there is nothing to recognize; caller ranges still give one segment each.
    @Test
    func emptyAudioHasNoSegments() async throws {
        let transcriber = try await Self.transcriber()

        for segmentation in [Segmentation.automatic(), .voiceActivity()] {
            let transcript = try await transcriber.transcribe(
                samples: [],
                sampleRate: 16_000,
                segmentation: segmentation,
            )
            #expect(transcript.segments.isEmpty, "\(segmentation)")
        }
        let ranges = try await transcriber.transcribe(samples: [], sampleRate: 16_000, segmentation: .ranges([0..<1]))
        #expect(ranges.segments.map(\.text) == [""])
    }

    @Test
    func rangesAreClampedToTheAudioAndKeptInOrder() async throws {
        let transcriber = try await Self.transcriber()
        let ranges: [Range<TimeInterval>] = [4..<TimeInterval.infinity, -1..<1, 7..<8]

        let transcript = try await transcriber.transcribe(
            contentsOf: Fixtures.url("audio/ru-short.wav"),
            segmentation: .ranges(ranges),
        )

        #expect(transcript.segments.map(\.start) == [4, 0, 6])
        #expect(transcript.segments.map(\.end) == [6, 1, 6])
        #expect(transcript.segments[2].text.isEmpty)
        #expect(transcript.segments[0].words.allSatisfy { $0.start >= 4 && $0.end <= 6 + 1e-9 })
    }

    @Test
    func longRangesAreSplitIntoSegmentsOfAtMostThirtySeconds() async throws {
        let transcriber = try await Self.transcriber()
        let speech = try Fixtures.recording("ru-long")
        let samples = speech + speech + speech

        let transcript = try await transcriber.transcribe(
            samples: samples,
            sampleRate: 16_000,
            segmentation: .ranges([5..<70]),
        )

        #expect(!transcript.segments.isEmpty)
        for segment in transcript.segments {
            #expect(segment.start >= 5 && segment.end <= 70 && segment.end - segment.start <= 30 + 1e-9)
        }
        #expect(zip(transcript.segments, transcript.segments.dropFirst()).allSatisfy { $0.end <= $1.start })
    }

    @Test
    func voiceActivitySegmentsStayWithinTheLimit() async throws {
        let transcriber = try await Self.transcriber()

        let transcript = try await transcriber.transcribe(
            contentsOf: Fixtures.url("audio/ru-long.wav"),
            segmentation: .voiceActivity(maximumSegmentDuration: .seconds(5)),
        )

        for segment in transcript.segments {
            #expect(segment.start >= 0 && segment.end <= 25 && segment.end - segment.start <= 5 + 1e-9)
        }
    }

    @Test
    func unsupportedStylesAndSampleRatesThrow() async throws {
        let transcriber = try await Self.transcriber()

        await #expect {
            try await transcriber.transcribe(samples: [0], sampleRate: 16_000, style: .formatted)
        } throws: {
            ($0 as? GigaAMError)?.code == .unsupportedStyle
        }
        await #expect {
            try await transcriber.transcribe(samples: [0], sampleRate: 0)
        } throws: {
            ($0 as? GigaAMError)?.code == .unreadableAudio
        }
    }

    @Test
    func cancelledRecognitionThrowsCancelled() async throws {
        let transcriber = try await Self.transcriber()
        let url = try Fixtures.url("audio/ru-long.wav")

        let task = Task {
            try await transcriber.transcribe(contentsOf: url, segmentation: .voiceActivity())
        }
        task.cancel()

        await #expect {
            try await task.value
        } throws: {
            ($0 as? GigaAMError)?.code == .cancelled
        }
    }

    @Test
    func modelsWithoutADetectorAreInvalid() async throws {
        let directory = try TinyModel("tiny-conformer-rnnt").directoryWithDetector()
        try FileManager.default.removeItem(at: directory.appending(path: "vad"))

        await #expect {
            try await Transcriber(contentsOf: directory)
        } throws: {
            ($0 as? GigaAMError)?.code == .invalidModel
        }
    }

    /// A transcriber of the tiny RNN-T model, which has only raw text.
    private static func transcriber() async throws -> Transcriber {
        try await Transcriber(contentsOf: TinyModel("tiny-conformer-rnnt").directoryWithDetector())
    }
}

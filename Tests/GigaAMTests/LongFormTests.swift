import Foundation
import MLX
import Testing

@testable import GigaAM

/// Long-form recognition of `ru-long` against the reference `transcribe_longform`, with segments ended at speech for
/// the multilingual model, and with the speech probabilities of `long-form.json` in place of the voice activity
/// detector.
struct LongFormTests {
    let example: LongFormCase

    init() throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        example = try decoder.decode(LongFormCase.self, from: Data(contentsOf: Fixtures.url("long-form.json")))
    }

    func segments(endingAtSpeech endsAtSpeech: Bool) -> [Range<Double>] {
        var planner = SegmentPlanner(stepDuration: 0.04)
        planner.maximumDuration = example.settings.strictLimitDuration
        planner.endsAtSpeech = endsAtSpeech
        return planner.segments(probabilities: example.probabilities, duration: example.duration)
    }

    @Test
    func plansTheReferenceSegments() {
        expectBoundaries(segments(endingAtSpeech: false), example.boundaries)
        expectBoundaries(segments(endingAtSpeech: true), example.endedBoundaries)
    }

    @Test(arguments: TinyModel.all)
    func recognizesTheReferenceSegments(_ name: String) async throws {
        let model = try TinyModel(name)
        let recognizer = try Recognizer(contentsOf: model.directoryWithDetector())
        let input = AudioInput.file(try Fixtures.url("audio/\(example.clip).wav"))
        let planned = segments(endingAtSpeech: recognizer.model.endsSegmentsAtSpeech)

        for (styleName, reference) in model.recordings.longForm {
            let style: TranscriptStyle = styleName == "formatted" ? .formatted : .raw
            var reporter = ProgressReporter { _ in }
            let transcript = try await recognizer.recognize(
                input,
                segments: planned,
                style: style,
                reporter: &reporter,
            )

            #expect(transcript.segments.count == reference.count)
            for (segment, expected) in zip(transcript.segments, reference) {
                let label = "\(name) \(styleName) \(expected.start)"
                #expect(segment.text == expected.text, "\(label) text")
                #expect(abs(segment.start - expected.start) < 1e-6 && abs(segment.end - expected.end) < 1e-6)
                // The reference rounds word times to milliseconds.
                expectSameWords(segment.words, expected.words, label, within: 5e-4 + 1e-9)
            }
        }
    }
}

/// The contents of `long-form.json`.
struct LongFormCase: Decodable {
    struct Settings: Decodable {
        let strictLimitDuration: Double
    }

    let clip: String
    let duration: Double
    let settings: Settings
    let probabilities: [Float]
    let boundaries: [[Double]]
    let endedBoundaries: [[Double]]
}

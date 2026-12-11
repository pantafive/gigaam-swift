import Foundation
import GigaAM
import MLX
import Testing

/// Every head of every tiny model, run on the reference encoder outputs.
@Suite(.serialized)
struct HeadTests {
    @Test(arguments: TinyModel.all)
    func decodesLikeTheReference(model name: String) throws {
        let model = try TinyModel(name)
        let features = try Fixtures.arrays("features.safetensors")
        for configuration in model.manifest.heads {
            let head = try RecognitionHead(
                configuration,
                encoderWidth: try model.expected("tone.encoded").dim(0),
                weights: model.weights,
            )
            let style = configuration.style == .formatted ? "formatted" : "raw"
            for clip in TinyModel.clips {
                let label = "\(name) \(clip) \(style)"
                let reference = try #require(model.recordings.recordings[clip]?.heads[style], "\(label) is missing")
                let decoded = head.decode(try model.expected("\(clip).encoded").transposed(), recordingDecisions: true)

                if let logits = decoded.decisionLogits {
                    expectDecisions(
                        logits,
                        best: try model.expected("\(clip).\(style).logits"),
                        classes: try model.expected("\(clip).\(style).classes"),
                        within: model.decisionTolerance,
                        label,
                    )
                } else {
                    #expect(try model.expected("\(clip).\(style).logits").size == 0, "\(label) took no decisions")
                }
                #expect(decoded.tokens == reference.tokens, "\(label) tokens")
                #expect(decoded.frames == reference.frames, "\(label) frames")
                #expect(head.vocabulary.text(decoded.tokens) == reference.text, "\(label) text")

                let samples = try #require(features["\(clip).audio"]).dim(0)
                let frames = try #require(model.recordings.recordings[clip]).encodedLength
                let words = head.vocabulary.words(
                    tokens: decoded.tokens,
                    frames: decoded.frames,
                    frameDuration: Double(samples) / 16_000 / Double(frames),
                )
                expectSameWords(words, reference.words, label)
            }
        }
    }
}

/// Records an issue unless words have the reference texts and times, which the fixtures round to microseconds.
func expectSameWords(
    _ words: [Transcript.Word],
    _ reference: [TinyModel.Word],
    _ name: String,
    within tolerance: Double = 1e-6,
    sourceLocation: SourceLocation = #_sourceLocation,
) {
    #expect(words.map(\.text) == reference.map(\.text), "\(name) words", sourceLocation: sourceLocation)
    for (word, expected) in zip(words, reference) {
        let close = abs(word.start - expected.start) <= tolerance && abs(word.end - expected.end) <= tolerance
        #expect(close, "\(name) \(word) differs from \(expected)", sourceLocation: sourceLocation)
    }
}

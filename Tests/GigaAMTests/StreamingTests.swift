import Foundation
import GigaAM
import MLX
import Testing

/// Streaming recognition of the tiny Zapformer models against the reference `GigaAMStreaming`.
///
/// Streamed encoder frames and decision logits are compared from the reference features, as log-mel features computed
/// from audio move them by more than the decision tolerance; from audio, tokens, their frames and the published words
/// must match.
@Suite(.serialized)
struct StreamingTests {
    @Test(arguments: TinyModel.zapformers)
    func streamsLikeTheReference(model name: String) throws {
        let model = try TinyModel(name)
        let recognizer = try RecognitionModel(contentsOf: try Fixtures.url("tiny/\(name)/model"))
        let streaming = model.recordings.streaming
        let features = try Fixtures.arrays("features.safetensors")
        #expect(recognizer.manifest.streamingContexts.map(\.futureContextMs) == [160, 320, 640])
        for context in recognizer.manifest.streamingContexts {
            let lookahead = context.futureContextMs
            let reference = try #require(streaming["\(lookahead)"], "\(name) lacks the \(lookahead) ms reference")
            let audio = try #require(features["\(reference.clip).audio"]).asArray(Float.self)
            for (style, expected) in reference.heads {
                let label = "\(name) \(lookahead) ms \(style)"
                var session = try StreamingSession(
                    model: recognizer,
                    style: style == "formatted" ? .formatted : .raw,
                    context: context,
                )
                var updates: [StreamingUpdate] = []
                for start in stride(from: 0, to: audio.count, by: reference.packetSamples) {
                    let end = min(start + reference.packetSamples, audio.count)
                    updates.append(session.append(Array(audio[start..<end])))
                }
                updates.append(session.finish())

                #expect(session.tokens == expected.tokens, "\(label) tokens")
                #expect(session.frames == expected.frames, "\(label) frames")
                #expect(updates.count == expected.packets.count, "\(label) updates")
                for (index, (update, packet)) in zip(updates, expected.packets).enumerated() {
                    expectSameWords(update.finalizedWords, packet.words, "\(label) packet \(index)")
                }
            }
        }
    }

    @Test(arguments: TinyModel.zapformers)
    func decidesLikeTheReferenceFromItsFeatures(model name: String) throws {
        let model = try TinyModel(name)
        guard case .zapformer(let configuration) = model.manifest.encoder else {
            Issue.record("\(name) is not a Zapformer")
            return
        }
        let encoder = try ZapformerEncoder(
            configuration,
            languageConditioning: model.manifest.languageConditioning,
            modelWeights: model.weights,
        )
        let streaming = model.recordings.streaming
        let features = try Fixtures.arrays("features.safetensors")
        let frameSamples = model.manifest.preprocessor.hopLength * ZapformerEncoder.subsampling
        for context in model.manifest.streamingContexts {
            let lookahead = context.futureContextMs
            let reference = try #require(streaming["\(lookahead)"], "\(name) lacks the \(lookahead) ms reference")
            let input = try #require(features["\(model.recordings.featureBuffers).\(reference.clip).features"])
            let chunk = lookahead * RecognitionModel.sampleRate / 1000 / frameSamples
            let window = try #require(configuration.attentionWindows[chunk])
            var state = encoder.makeStreamState(chunk: chunk, window: window, leftContext: context.leftContext)
            let encoded = encoder.stream(input, state: &state, final: true)
            expectClose(
                encoded.transposed(),
                try model.expected("streaming.\(lookahead).encoded"),
                within: .encoderOutput,
                "\(name) \(lookahead) ms frames",
            )
            for configuration in model.manifest.heads {
                let head = try RecognitionHead(configuration, encoderWidth: encoder.width, weights: model.weights)
                let style = configuration.style == .formatted ? "formatted" : "raw"
                var decoderState = DecoderState()
                var logits: [MLXArray] = []
                // The reference decodes every chunk as the encoder emits it.
                for start in stride(from: 0, to: encoded.dim(0), by: chunk) {
                    let end = min(start + chunk, encoded.dim(0))
                    let decoded = head.decode(encoded[start..<end], state: &decoderState, recordingDecisions: true)
                    logits += decoded.decisionLogits.map { [$0] } ?? []
                }
                expectDecisions(
                    concatenated(logits, axis: 0),
                    best: try model.expected("streaming.\(lookahead).\(style).logits"),
                    classes: try model.expected("streaming.\(lookahead).\(style).classes"),
                    within: model.decisionTolerance,
                    "\(name) \(lookahead) ms \(style)",
                )
            }
        }
    }
}

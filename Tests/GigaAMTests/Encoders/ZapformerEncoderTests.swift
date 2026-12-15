import GigaAM
import MLX
import Testing

@Suite(.serialized)
struct ZapformerEncoderTests {
    @Test(arguments: TinyModel.zapformers)
    func matchesTheReference(model name: String) throws {
        let model = try TinyModel(name)
        guard case .zapformer(let configuration) = model.manifest.encoder else {
            Issue.record("\(name) has no Zapformer encoder")
            return
        }
        let encoder = try ZapformerEncoder(
            configuration,
            languageConditioning: model.manifest.languageConditioning,
            modelWeights: model.weights,
        )
        let features = try Fixtures.arrays("features.safetensors")
        for clip in TinyModel.clips {
            let encoded = encoder(try #require(features["\(model.recordings.featureBuffers).\(clip).features"]))
            expectClose(
                encoded.transposed(),
                try model.expected("\(clip).encoded"),
                within: .encoderOutput,
                "\(name) \(clip)",
            )
        }
    }

    @Test
    func languageHintsMatchTheReference() throws {
        let model = try TinyModel("tiny-multilingual-rnnt")
        guard case .zapformer(let configuration) = model.manifest.encoder else {
            Issue.record("The tiny Multilingual model has no Zapformer encoder")
            return
        }
        let features = try Fixtures.arrays("features.safetensors")
        #expect(!model.recordings.hints.isEmpty)
        for tag in model.recordings.hints.keys {
            let encoder = try ZapformerEncoder(
                configuration,
                languageConditioning: model.manifest.languageConditioning,
                language: tag,
                modelWeights: model.weights,
            )
            for clip in TinyModel.clips {
                let encoded = encoder(try #require(features["\(model.recordings.featureBuffers).\(clip).features"]))
                expectClose(
                    encoded.transposed(),
                    try model.expected("\(tag).\(clip).encoded"),
                    within: .encoderOutput,
                    "\(tag) \(clip)",
                )
            }
        }
    }
}

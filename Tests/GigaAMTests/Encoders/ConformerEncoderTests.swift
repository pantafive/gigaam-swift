import GigaAM
import MLX
import Testing

@Suite(.serialized)
struct ConformerEncoderTests {
    @Test(arguments: TinyModel.conformers)
    func matchesTheReference(model name: String) throws {
        let model = try TinyModel(name)
        guard case .conformer(let configuration) = model.manifest.encoder else {
            Issue.record("\(name) has no Conformer encoder")
            return
        }
        let encoder = try ConformerEncoder(configuration, weights: model.weights.scoped("encoder."))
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
}

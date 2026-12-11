import GigaAM
import Testing

struct ModelCatalogTests {
    @Test(arguments: GigaAMModel.allCases)
    func identifierRoundTripsToTheSameModel(model: GigaAMModel) {
        let parsed = GigaAMModel(identifier: model.identifier)

        #expect(parsed == model)
    }

    @Test
    func unknownIdentifierHasNoModel() {
        let parsed = GigaAMModel(identifier: "v2-rnnt")

        #expect(parsed == nil)
    }

    @Test(arguments: [
        (GigaAMModel.v4RNNT, TranscriptStyle.formatted),
        (GigaAMModel.v3RNNT, TranscriptStyle.raw),
    ])
    func defaultStyleIsFormattedWhenTheModelHasIt(model: GigaAMModel, expected: TranscriptStyle) {
        #expect(model.defaultStyle == expected)
    }
}

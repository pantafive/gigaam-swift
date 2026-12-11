import MLX
import Testing

/// Checks that the tiny-model fixtures hold what the decision tolerance is derived from.
@Suite(.serialized)
struct TinyModelFixtureTests {
    @Test(arguments: TinyModel.all)
    func recordedMarginIsTheSmallestDecisionGap(model name: String) throws {
        let model = try TinyModel(name)
        var smallest = Float.infinity
        for (key, logits) in model.expected where key.hasSuffix(".logits") && logits.size > 0 {
            let gaps = logits[.ellipsis, 0] - logits[.ellipsis, 1]
            smallest = Swift.min(smallest, gaps.min().item(Float.self))
        }

        #expect(smallest > 0)
        #expect(Swift.abs(smallest - model.recordings.decisionMargin) <= 1e-6 * Swift.max(1, smallest))
    }

    @Test
    func decisionCheckAcceptsTheReferenceAndCatchesAnOvertakingClass() throws {
        let model = try TinyModel("tiny-conformer-ctc")
        let best = try model.expected("ru-short.formatted.logits")
        let classes = try model.expected("ru-short.formatted.classes").asType(.int32)
        let shape = [best.dim(0), Self.conformerCTCClasses]

        let below = MLXArray.zeros(shape) + (best.min() - 1)
        let reference = putAlong(below, classes, values: best, axis: -1)
        expectDecisions(reference, best: best, classes: classes, within: model.decisionTolerance, "reference")

        let above = MLXArray.zeros(shape) + (best.max() + 1)
        let overtaken = putAlong(above, classes, values: best, axis: -1)
        withKnownIssue {
            expectDecisions(overtaken, best: best, classes: classes, within: model.decisionTolerance, "overtaken")
        }
    }

    /// The v3 E2E CTC vocabulary and blank.
    static let conformerCTCClasses = 257
}

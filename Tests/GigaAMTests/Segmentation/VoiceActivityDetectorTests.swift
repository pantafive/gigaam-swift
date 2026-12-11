import Foundation
import MLX
import Testing

@testable import GigaAM

struct VoiceActivityDetectorTests {
    let detector: VoiceActivityDetector

    init() throws {
        detector = try VoiceActivityDetector(contentsOf: Fixtures.url("tiny/tiny-vad/model"))
    }

    @Test
    func probabilitiesMatchTheReference() throws {
        let samples = try Fixtures.recording("ru-long")
        let expected = try #require(try Fixtures.arrays("tiny/tiny-vad/expected.safetensors")["ru-long.probabilities"])

        let probabilities = detector.probabilities(MLXArray(samples))

        #expect(probabilities.count == expected.dim(0))
        let drift = abs(MLXArray(probabilities) - expected).max().item(Float.self)
        // Measured 1.6e-5 on Apple silicon; the planner compares probabilities with 0.5 and 0.35.
        #expect(drift < 1e-4)
    }

    @Test
    func windowsCoverTheFeatureFramesOnce() {
        let window = 1000 * 160
        let span = 999 * 160 + 320

        #expect(detector.stepDuration == 0.04)
        #expect(detector.windows(sampleCount: 319).isEmpty)
        #expect(detector.windows(sampleCount: 320) == [0..<320])
        #expect(detector.windows(sampleCount: span) == [0..<span])
        #expect(detector.windows(sampleCount: span + 160) == [0..<span, window..<span + 160])
        #expect(
            detector.windows(sampleCount: 2 * window + 400) == [
                0..<span, window..<window + span, 2 * window..<2 * window + 400,
            ])
    }

    @Test
    func shortAudioHasNoProbabilities() {
        #expect(detector.probabilities(MLXArray.zeros([319])).isEmpty)
        #expect(detector.probabilities(MLXArray.zeros([320])).count == 1)
    }
}

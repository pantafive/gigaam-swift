import Foundation
import GigaAM
import MLX
import Testing

@Suite(.serialized)
struct LogMelSpectrogramTests {
    static let clips = ["tone", "chirp", "noise", "silence", "click", "ru-short", "en-short"]

    /// The exact buffers of the v4 and VAD checkpoints and the bfloat16 ones of the v3 checkpoints.
    static let buffers = ["exact", "rounded"]

    @Test(arguments: buffers, clips)
    func matchesTheReference(buffers: String, clip: String) throws {
        let fixtures = try Fixtures.arrays("features.safetensors")
        let extractor = try Self.extractor(buffers, fixtures)
        let audio = try #require(fixtures["\(clip).audio"])
        let expected = try #require(fixtures["\(buffers).\(clip).features"])

        let actual = extractor(audio)
        try #require(actual.shape == expected.shape)
        let label = "\(buffers) \(clip)"
        let audible = Self.within(decibels: 60, of: expected)
        let quiet = Self.within(decibels: 100, of: expected)
        expectClose(which(audible, actual, expected), expected, within: .audibleLogMel, "\(label) audible bands")
        expectClose(which(quiet, actual, expected), expected, within: .quietLogMel, "\(label) quiet bands")
        let peak = expected.max(axis: 0, keepDims: true)
        expectClose(exp(actual - peak), exp(expected - peak), within: .relativeMelPower, "\(label) relative power")
    }

    /// The real v3 models reversed decisions when the library computed their features with exact buffers.
    @Test
    func exactBuffersMissTheQuietBandsOfAV3Model() throws {
        let fixtures = try Fixtures.arrays("features.safetensors")
        let audio = try #require(fixtures["ru-short.audio"])
        let expected = try #require(fixtures["rounded.ru-short.features"])

        let actual = try Self.extractor("exact", fixtures)(audio)
        let quiet = Self.within(decibels: 100, of: expected)
        let difference = which(quiet, abs(actual - expected), MLXArray(Float(0))).max().item(Float.self)
        #expect(difference > 10 * Tolerance.quietLogMel.absolute)
    }

    @Test(arguments: TinyModel.all)
    func modelsComputeFeaturesWithTheBuffersOfTheirWeights(model name: String) throws {
        let model = try TinyModel(name)
        let fixtures = try Fixtures.arrays("features.safetensors")
        let audio = try #require(fixtures["ru-short.audio"])
        let expected = try #require(fixtures["\(model.recordings.featureBuffers).ru-short.features"])

        let actual = try LogMelSpectrogram(model.manifest.preprocessor, weights: model.weights)(audio)
        let quiet = Self.within(decibels: 100, of: expected)
        expectClose(which(quiet, actual, expected), expected, within: .quietLogMel, "\(name) quiet bands")
    }

    /// Streaming computes each window once it is complete; the frames match those of the whole signal as closely as
    /// the whole signal matches the reference.
    @Test(arguments: [159, 160, 401, 2400, 7001])
    func featuresOfPiecesMatchThoseOfTheWholeSignal(pieceSamples: Int) throws {
        let fixtures = try Fixtures.arrays("features.safetensors")
        let extractor = try Self.extractor("exact", fixtures)
        let audio = try #require(fixtures["ru-short.audio"]).asArray(Float.self)
        var features = StreamingFeatures(extractor)
        var pieces: [MLXArray] = []
        for start in stride(from: 0, to: audio.count, by: pieceSamples) {
            pieces.append(features.append(Array(audio[start..<min(start + pieceSamples, audio.count)])))
        }
        let whole = extractor(MLXArray(audio))
        let streamed = concatenated(pieces, axis: 1)

        try #require(streamed.shape == whole.shape)
        let label = "pieces of \(pieceSamples)"
        let audible = Self.within(decibels: 60, of: whole)
        expectClose(which(audible, streamed, whole), whole, within: .audibleLogMel, "\(label) audible bands")
        let peak = whole.max(axis: 0, keepDims: true)
        expectClose(exp(streamed - peak), exp(whole - peak), within: .relativeMelPower, "\(label) relative power")
    }

    @Test
    func signalShorterThanTheWindowHasNoFrames() throws {
        let extractor = try Self.extractor("exact", Fixtures.arrays("features.safetensors"))

        #expect(extractor(MLXArray.zeros([319])).shape == [64, 0])
    }

    @Test
    func frameCountFollowsTheReference() throws {
        let extractor = try Self.extractor("exact", Fixtures.arrays("features.safetensors"))

        #expect(extractor.frameCount(sampleCount: 319) == 0)
        #expect(extractor.frameCount(sampleCount: 320) == 1)
        #expect(extractor.frameCount(sampleCount: 479) == 1)
        #expect(extractor.frameCount(sampleCount: 480) == 2)
    }

    /// Bands at most `decibels` below the loudest band of their frame.
    private static func within(decibels: Float, of features: MLXArray) -> MLXArray {
        features .>= features.max(axis: 0, keepDims: true) - decibels / 10 * Foundation.log(10)
    }

    private static func extractor(_ buffers: String, _ fixtures: [String: MLXArray]) throws -> LogMelSpectrogram {
        let window = try #require(fixtures["\(buffers).window"])
        let filters = try #require(fixtures["\(buffers).filters"])
        let weights = ModelWeights([
            "preprocessor.featurizer.0.spectrogram.window": window,
            "preprocessor.featurizer.0.mel_scale.fb": filters,
        ])
        return try LogMelSpectrogram(TinyModel("tiny-conformer-ctc").manifest.preprocessor, weights: weights)
    }
}

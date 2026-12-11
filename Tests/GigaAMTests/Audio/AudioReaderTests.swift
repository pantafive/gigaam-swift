import AVFAudio
import AudioToolbox
import Foundation
import MLX
import Testing

@testable import GigaAM

struct AudioReaderTests {
    @Test
    func sixteenKilohertzMonoFilesAreReadExactly() throws {
        let expected = try Fixtures.recording("ru-short")
        let reader = try AudioReader(contentsOf: Fixtures.url("audio/ru-short.wav"))

        #expect(try reader.samples(in: 0..<expected.count + 1) == expected)
        #expect(reader.sampleCount == expected.count)
    }

    @Test
    func resampledStereoMatchesTheReferenceLoader() throws {
        let reference = try #require(try Fixtures.arrays("resampling.safetensors")["ru-short-44k-stereo.samples"])
        let expected = reference.asArray(Float.self)

        let samples = try AudioReader(contentsOf: Fixtures.url("audio/ru-short-44k-stereo.wav")).samples(
            in: 0..<Int.max)

        // AVAudioConverter and ffmpeg use different resampling filters; measured 0.2 % of the signal on this clip.
        #expect(samples.count == expected.count)
        let error = zip(samples, expected).map { ($0 - $1) * ($0 - $1) }.reduce(0, +)
        let signal = expected.map { $0 * $0 }.reduce(0, +)
        #expect((error / signal).squareRoot() < 0.02)
    }

    @Test
    func samplesDoNotDependOnHowTheyAreRequested() throws {
        let url = try Self.stereoFile(sampleRate: 44_100)
        defer { try? FileManager.default.removeItem(at: url) }
        let whole = try AudioReader(contentsOf: url).samples(in: 0..<Int.max)

        let reader = try AudioReader(contentsOf: url)
        var pieces: [Float] = []
        var start = 0
        for size in [1, 999, 160, 7_777, 16_384, 50_000] {
            pieces += try reader.samples(in: start..<start + size)
            start += size
        }
        pieces += try reader.samples(in: start..<Int.max)

        #expect(whole.count == 32_000)
        #expect(pieces == whole)
        #expect(try reader.samples(in: 40_000..<40_010).isEmpty)
    }

    @Test
    func overlappingRangesRepeatTheirCommonSamples() throws {
        let samples = (0..<1_000).map { Float($0) / 1_000 }
        let reader = try AudioReader(samples: samples, sampleRate: 16_000)

        #expect(try reader.samples(in: 100..<300) == Array(samples[100..<300]))
        #expect(try reader.samples(in: 200..<400) == Array(samples[200..<400]))
        #expect(reader.sampleCount == nil)
        #expect(try reader.samples(in: 900..<2_000) == Array(samples[900...]))
        #expect(reader.sampleCount == 1_000)
    }

    /// The weights `ffmpeg -ac 1` applies, measured per layout; channels without positions take its default layout.
    @Test(arguments: [
        LayoutMix(kAudioChannelLayoutTag_MPEG_5_1_A, [half, half, 1, 0, 0.5, 0.5]),
        LayoutMix(kAudioChannelLayoutTag_MPEG_7_1_C, [half, half, 1, 0, 0.5, 0.5, 0.5, 0.5]),
        LayoutMix(kAudioChannelLayoutTag_DiscreteInOrder | 3, [half, half, 0]),
        LayoutMix(kAudioChannelLayoutTag_DiscreteInOrder | 6, [half, half, 1, 0, 0.5, 0.5]),
        LayoutMix(kAudioChannelLayoutTag_DiscreteInOrder | 10, Array(repeating: 0.1, count: 10)),
    ])
    func surroundIsMixedAsTheReferenceLoaderMixesIt(_ mix: LayoutMix) throws {
        let buffer = try Self.constantChannels(mix.layoutTag, sampleRate: 16_000, frames: 4)
        let values = (0..<mix.weights.count).map { Float($0 + 1) / 16 }

        let samples = try AudioReader(buffer: buffer).samples(in: 0..<4)

        let expected = zip(mix.weights, values).map { $0 * $1 }.reduce(0, +)
        #expect(samples.count == 4)
        #expect(samples.allSatisfy { abs($0 - expected) < 1e-6 }, "\(samples) vs \(expected)")
    }

    @Test
    func surroundFilesAreResampledWithTheirChannelsInOrder() throws {
        let buffer = try Self.constantChannels(kAudioChannelLayoutTag_MPEG_5_1_A, sampleRate: 48_000, frames: 48_000)
        let url = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString).caf")
        defer { try? FileManager.default.removeItem(at: url) }
        do {
            let file = try AVAudioFile(forWriting: url, settings: buffer.format.settings)
            try file.write(from: buffer)
        }

        let samples = try AudioReader(contentsOf: url).samples(in: 0..<Int.max)

        let weights: [Float] = [half, half, 1, 0, 0.5, 0.5]
        let expected = weights.enumerated().map { $1 * Float($0 + 1) / 16 }.reduce(0, +)
        #expect(samples.count == 16_000)
        #expect(abs(samples[8_000] - expected) < 1e-3, "\(samples[8_000]) vs \(expected)")
    }

    /// Silence between segments and the audio before a range are released while reading, not after.
    @Test
    func skippedAudioIsNotHeld() throws {
        let reader = try AudioReader(samples: [Float](repeating: 0, count: 600 * 16_000), sampleRate: 16_000)

        let samples = try reader.samples(in: 590 * 16_000..<591 * 16_000)

        #expect(samples.count == 16_000)
        #expect(reader.peakHeldSampleCount <= 16_000 + 16_384)
    }

    @Test
    func stereoIsMixedAsTheReferenceLoaderMixesIt() throws {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 2))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4))
        buffer.frameLength = 4
        let channels = try #require(buffer.floatChannelData)
        for frame in 0..<4 {
            channels[0][frame] = Float(frame) / 10
            channels[1][frame] = 0.5
        }

        let samples = try AudioReader(buffer: buffer).samples(in: 0..<4)

        let expected = (0..<4).map { Float($0) / 10 * half + 0.5 * half }
        #expect(samples == expected)
    }

    @Test
    func integerBuffersAreScaledToTheUnitRange() throws {
        let format = try #require(
            AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true)
        )
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 3))
        buffer.frameLength = 3
        let values: [Int16] = [-32_768, 0, 16_384]
        let data = try #require(buffer.int16ChannelData)
        for (index, value) in values.enumerated() {
            data[0][index] = value
        }

        #expect(try AudioReader(buffer: buffer).samples(in: 0..<3) == [-1, 0, 0.5])
    }

    @Test(arguments: [0, -16_000, .nan, .infinity])
    func invalidSampleRatesAreUnreadable(_ sampleRate: Double) {
        #expect {
            try AudioReader(samples: [0], sampleRate: sampleRate)
        } throws: {
            ($0 as? GigaAMError)?.code == .unreadableAudio
        }
    }

    @Test
    func filesThatAreNotAudioAreUnreadable() throws {
        #expect {
            try AudioReader(contentsOf: Fixtures.url("segmentation.json"))
        } throws: {
            ($0 as? GigaAMError)?.code == .unreadableAudio
        }
    }

    /// Writes two seconds of a tone on the left channel and noise on the right at `sampleRate`.
    private static func stereoFile(sampleRate: Double) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 16,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings)
        let frames = AVAudioFrameCount(2 * sampleRate)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
        buffer.frameLength = frames
        let channels = try #require(buffer.floatChannelData)
        var generator = SystemRandomNumberGenerator()
        for frame in 0..<Int(frames) {
            channels[0][frame] = 0.3 * sin(2 * .pi * 440 * Float(frame) / Float(sampleRate))
            channels[1][frame] = Float.random(in: -0.1...0.1, using: &generator)
        }
        try file.write(from: buffer)
        return url
    }
    /// A buffer whose channel `i` holds `(i + 1) / 16` in every frame.
    private static func constantChannels(
        _ tag: AudioChannelLayoutTag,
        sampleRate: Double,
        frames: AVAudioFrameCount,
    ) throws -> AVAudioPCMBuffer {
        let layout = try #require(AVAudioChannelLayout(layoutTag: tag))
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            interleaved: false,
            channelLayout: layout,
        )
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        let channels = try #require(buffer.floatChannelData)
        for channel in 0..<Int(format.channelCount) {
            for frame in 0..<Int(frames) {
                channels[channel][frame] = Float(channel + 1) / 16
            }
        }
        return buffer
    }
}

private let half = Float(0.5.squareRoot())

/// A channel layout and the weight of each of its channels in the reference loader's mono mix.
struct LayoutMix: CustomTestStringConvertible, Sendable {
    let layoutTag: AudioChannelLayoutTag
    let weights: [Float]

    init(_ layoutTag: AudioChannelLayoutTag, _ weights: [Float]) {
        self.layoutTag = layoutTag
        self.weights = weights
    }

    var testDescription: String {
        "layout \(layoutTag >> 16) with \(weights.count) channels"
    }
}

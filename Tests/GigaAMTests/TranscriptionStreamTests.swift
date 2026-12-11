import AVFAudio
import Foundation
import Testing

@testable import GigaAM

struct TranscriptionStreamTests {
    @Test(arguments: TinyModel.zapformers)
    func streamsPublishTheReferenceWordsOfEveryPacket(_ name: String) async throws {
        let model = try TinyModel(name)
        let transcriber = try await Transcriber(contentsOf: model.directoryWithDetector())
        #expect(transcriber.streamingLookaheads == [.milliseconds(160), .milliseconds(320), .milliseconds(640)])
        for milliseconds in [160, 320, 640] {
            let reference = try #require(model.recordings.streaming["\(milliseconds)"])
            let lookahead = Duration.milliseconds(milliseconds)
            let samples = try Fixtures.recording(reference.clip)
            for style in transcriber.styles {
                let styleName = style == .formatted ? "formatted" : "raw"
                let expected = try #require(reference.heads[styleName])
                let stream = try await transcriber.makeStream(lookahead: lookahead, style: style)
                var updates: [StreamingUpdate] = []
                for start in stride(from: 0, to: samples.count, by: reference.packetSamples) {
                    let piece = Array(samples[start..<min(start + reference.packetSamples, samples.count)])
                    updates.append(try await stream.append(samples: piece, sampleRate: 16_000))
                }
                updates.append(try await stream.finish())

                let label = "\(name) \(milliseconds) ms \(styleName)"
                #expect(updates.count == expected.packets.count, "\(label) updates")
                for (index, (update, packet)) in zip(updates, expected.packets).enumerated() {
                    expectSameWords(update.finalizedWords, packet.words, "\(label) packet \(index)")
                }
                #expect(updates.last?.pendingText.isEmpty == true)
            }
        }
    }

    @Test
    func wordsDoNotDependOnHowTheAudioIsSplit() async throws {
        let stream = try await Self.stream()
        let samples = try Fixtures.recording("ru-short")

        let whole = try await Self.words(stream, samples, pieceSizes: [samples.count])
        let pieces = try await Self.words(stream, samples, pieceSizes: [1, 777, 4001, 159])

        #expect(!whole.isEmpty)
        #expect(pieces == whole)
    }

    @Test
    func resampledPiecesEqualTheWholeFileRead() throws {
        let url = try Fixtures.url("audio/ru-short-44k-stereo.wav")
        let whole = try AudioReader(contentsOf: url).samples(in: 0..<Int.max)
        let buffer = try Self.buffer(url)

        let converter = StreamingAudioConverter()
        var streamed: [Float] = []
        let channels = Self.channels(of: buffer)
        for range in Self.ranges(frames: Int(buffer.frameLength), sizes: [1, 777, 4001, 159]) {
            streamed += try converter.append(try Self.piece(buffer.format, channels, range))
        }
        streamed += try converter.finish()

        #expect(streamed.count == whole.count)
        #expect(zip(streamed, whole).map { abs($0 - $1) }.max() ?? 0 <= 1e-6)
    }

    @Test
    func aSecondUtteranceEqualsTheFirst() async throws {
        let stream = try await Self.stream()
        let buffer = try Self.buffer(Fixtures.url("audio/ru-short-44k-stereo.wav"))
        let format = buffer.format
        let channels = Self.channels(of: buffer)

        var utterances: [[Transcript.Word]] = []
        for _ in 0..<2 {
            var words: [Transcript.Word] = []
            for range in Self.ranges(frames: Int(buffer.frameLength), sizes: [4410]) {
                words += try await stream.append(try Self.piece(format, channels, range)).finalizedWords
            }
            words += try await stream.finish().finalizedWords
            utterances.append(words)
        }

        #expect(!utterances[0].isEmpty)
        #expect(utterances[1] == utterances[0])
    }

    @Test
    func theFormatMayChangeOnlyBetweenUtterances() async throws {
        let stream = try await Self.stream()

        _ = try await stream.append(samples: [0, 0], sampleRate: 16_000)
        await #expect {
            try await stream.append(samples: [0, 0], sampleRate: 44_100)
        } throws: {
            ($0 as? GigaAMError)?.code == .unreadableAudio
        }
        _ = try await stream.finish()
        _ = try await stream.append(samples: [0, 0], sampleRate: 44_100)
    }

    @Test(arguments: [AVAudioCommonFormat.pcmFormatFloat32, .pcmFormatInt16])
    func samplesContinueAnUtteranceOfOneChannelBuffers(_ format: AVAudioCommonFormat) async throws {
        let stream = try await Self.stream()
        let mono = try #require(
            AVAudioFormat(commonFormat: format, sampleRate: 22_050, channels: 1, interleaved: false))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: 2205))
        buffer.frameLength = 2205

        _ = try await stream.append(buffer)
        _ = try await stream.append(samples: [0, 0], sampleRate: 22_050)
        await #expect {
            try await stream.append(samples: [0, 0], sampleRate: 16_000)
        } throws: {
            ($0 as? GigaAMError)?.code == .unreadableAudio
        }
    }

    @Test
    func finishingWithLittleOrNoAudioPublishesNothing() async throws {
        let stream = try await Self.stream()

        #expect(try await stream.finish() == StreamingUpdate(finalizedWords: [], pendingText: ""))
        #expect(try await stream.finish() == StreamingUpdate(finalizedWords: [], pendingText: ""))
        _ = try await stream.append(samples: Array(repeating: 0.1, count: 100), sampleRate: 16_000)
        #expect(try await stream.finish() == StreamingUpdate(finalizedWords: [], pendingText: ""))
    }

    @Test
    func aCancelledFinishDropsTheUtterance() async throws {
        let stream = try await Self.stream()
        let samples = try Fixtures.recording("ru-short")
        let expected = try await Self.words(stream, samples, pieceSizes: [samples.count])

        _ = try await stream.append(samples: Array(samples.prefix(30_000)), sampleRate: 16_000)
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await stream.finish()
        }
        await #expect {
            try await cancelled.value
        } throws: {
            ($0 as? GigaAMError)?.code == .cancelled
        }

        #expect(try await Self.words(stream, samples, pieceSizes: [samples.count]) == expected)
    }

    @Test
    func aCancelledAppendKeepsItsAudio() async throws {
        let stream = try await Self.stream()
        let samples = try Fixtures.recording("ru-short")
        let expected = try await Self.words(stream, samples, pieceSizes: [samples.count])

        var words = try await stream.append(samples: Array(samples[..<30_000]), sampleRate: 16_000).finalizedWords
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await stream.append(samples: Array(samples[30_000..<60_000]), sampleRate: 16_000)
        }
        await #expect {
            try await cancelled.value
        } throws: {
            ($0 as? GigaAMError)?.code == .cancelled
        }
        words += try await stream.append(samples: Array(samples[60_000...]), sampleRate: 16_000).finalizedWords
        words += try await stream.finish().finalizedWords

        #expect(!expected.isEmpty)
        #expect(words == expected)
    }

    @Test(arguments: TinyModel.conformers)
    func conformersCannotStream(_ name: String) async throws {
        let transcriber = try await Transcriber(contentsOf: TinyModel(name).directoryWithDetector())

        #expect(transcriber.streamingLookaheads.isEmpty)
        await #expect {
            try await transcriber.makeStream(lookahead: .milliseconds(320))
        } throws: {
            ($0 as? GigaAMError)?.code == .unsupportedLookahead
        }
    }

    /// A stream of the tiny Zapformer CTC model with the shortest lookahead.
    private static func stream() async throws -> TranscriptionStream {
        let transcriber = try await Transcriber(contentsOf: TinyModel("tiny-zapformer-ctc").directoryWithDetector())
        return try await transcriber.makeStream(lookahead: .milliseconds(160))
    }

    /// The words of one utterance of 16 kHz `samples` appended in pieces of `pieceSizes`, repeated in turn.
    private static func words(
        _ stream: TranscriptionStream,
        _ samples: [Float],
        pieceSizes: [Int],
    ) async throws -> [Transcript.Word] {
        var words: [Transcript.Word] = []
        var start = 0
        var index = 0
        while start < samples.count {
            let end = min(start + pieceSizes[index % pieceSizes.count], samples.count)
            words += try await stream.append(samples: Array(samples[start..<end]), sampleRate: 16_000).finalizedWords
            start = end
            index += 1
        }
        return words + (try await stream.finish().finalizedWords)
    }

    private static func buffer(_ url: URL) throws -> AVAudioPCMBuffer {
        let file = try AVAudioFile(forReading: url)
        let buffer = try #require(
            AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        return buffer
    }

    /// Consecutive ranges of `sizes` frames, repeated in turn, that cover `frames` frames.
    private static func ranges(frames: Int, sizes: [Int]) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        while (ranges.last?.upperBound ?? 0) < frames {
            let start = ranges.last?.upperBound ?? 0
            ranges.append(start..<min(start + sizes[ranges.count % sizes.count], frames))
        }
        return ranges
    }

    /// The samples of every channel of a deinterleaved Float32 buffer.
    private static func channels(of buffer: AVAudioPCMBuffer) -> [[Float]] {
        (0..<Int(buffer.format.channelCount)).map { channel in
            buffer.floatChannelData.map {
                Array(UnsafeBufferPointer(start: $0[channel], count: Int(buffer.frameLength)))
            }
                ?? []
        }
    }

    /// A buffer of `format` with the frames of `channels` in `range`.
    private static func piece(
        _ format: AVAudioFormat,
        _ channels: [[Float]],
        _ range: Range<Int>,
    ) throws -> sending AVAudioPCMBuffer {
        let piece = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(range.count)))
        for (channel, samples) in channels.enumerated() {
            samples[range].withUnsafeBufferPointer { values in
                if let start = values.baseAddress {
                    piece.floatChannelData?[channel].update(from: start, count: values.count)
                }
            }
        }
        piece.frameLength = AVAudioFrameCount(range.count)
        return piece
    }
}

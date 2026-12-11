package import AVFAudio
package import Foundation

/// Reads audio as 16 kHz mono samples, forward only, keeping only what a caller may still ask for.
///
/// One `AVAudioConverter` converts the whole source in order, so samples do not depend on how they are requested.
/// After resampling, channels are mixed to mono with the weights of the reference's ffmpeg loader (see
/// ``ChannelMix``): stereo becomes (left + right) / √2. Float32 sources at 16 kHz skip the converter and stay
/// bit-exact. The number of samples is known once the source has been read to its end.
package final class AudioReader {
    package static let sampleRate = 16_000.0
    private static let chunkFrames: AVAudioFrameCount = 16_384

    /// The duration of the source in seconds, from its own frame count and sample rate.
    package let duration: Double
    private let source: Source
    private let converter: AVAudioConverter?
    private let channelFormat: AVAudioFormat
    private let channelWeights: [Float]
    private var samples: [Float] = []
    private var firstSample = 0
    private var finished = false

    /// Opens an audio file in a format that AVFoundation can read.
    package convenience init(contentsOf url: URL) throws(GigaAMError) {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw GigaAMError(.unreadableAudio, "Cannot open \(url.lastPathComponent)", underlyingError: error)
        }
        try self.init(Source(file: file))
    }

    /// Reads a PCM buffer of any format that AVFoundation can convert.
    package convenience init(buffer: AVAudioPCMBuffer) throws(GigaAMError) {
        try self.init(Source(buffer: buffer))
    }

    /// Reads mono floating-point samples at `sampleRate` hertz.
    package convenience init(samples: [Float], sampleRate: Double) throws(GigaAMError) {
        try self.init(Source(buffer: monoBuffer(samples, sampleRate: sampleRate)))
    }

    private init(_ source: Source) throws(GigaAMError) {
        self.source = source
        let format = source.format
        duration = Double(source.frameCount) / format.sampleRate
        guard format.channelCount > 0, let channelFormat = floatFormat(like: format, sampleRate: Self.sampleRate) else {
            throw GigaAMError(.unreadableAudio, "Unsupported audio format \(format)")
        }
        self.channelFormat = channelFormat
        channelWeights = ChannelMix.weights(for: format)
        if format == channelFormat {
            converter = nil
        } else {
            guard let converter = AVAudioConverter(from: format, to: channelFormat) else {
                throw GigaAMError(.unreadableAudio, "Cannot convert audio from \(format)")
            }
            converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
            self.converter = converter
        }
    }

    /// The number of samples, once ``samples(in:)`` has reached the end of the audio; `nil` before.
    package var sampleCount: Int? {
        finished ? firstSample + samples.count : nil
    }

    /// The samples in `range`, or fewer when the audio ends inside it.
    ///
    /// Samples before `range.lowerBound` are released, so later ranges must not start earlier.
    package func samples(in range: Range<Int>) throws(GigaAMError) -> [Float] {
        precondition(range.lowerBound >= firstSample, "AudioReader reads forward only")
        release(before: range.lowerBound)
        while !finished, firstSample + samples.count < range.upperBound {
            try readChunk()
            release(before: range.lowerBound)
        }
        return Array(samples.prefix(range.count))
    }

    /// The most samples the reader has held at once: at most the longest requested range and one chunk.
    package private(set) var peakHeldSampleCount = 0

    /// Drops the samples before `sample`, so silence skipped between segments is never held whole.
    private func release(before sample: Int) {
        let count = min(sample - firstSample, samples.count)
        samples.removeFirst(count)
        firstSample += count
    }

    private func readChunk() throws(GigaAMError) {
        guard let converter else {
            guard let chunk = try source.read(Self.chunkFrames) else {
                finished = true
                return
            }
            append(chunk)
            return
        }
        guard let output = AVAudioPCMBuffer(pcmFormat: channelFormat, frameCapacity: Self.chunkFrames) else {
            throw GigaAMError(.unreadableAudio, "Cannot allocate an audio buffer")
        }
        try convert(with: converter, into: output)
        append(output)
    }

    private func convert(with converter: AVAudioConverter, into output: AVAudioPCMBuffer) throws(GigaAMError) {
        let input = ConverterInput(source: source)
        var conversionError: NSError?
        let status = converter.convert(to: output, error: &conversionError, withInputFrom: input.next)
        if let readError = input.error {
            throw readError
        }
        switch status {
        case .error:
            throw GigaAMError(.unreadableAudio, "Cannot convert the audio", underlyingError: conversionError)
        case .endOfStream:
            finished = true
        default:
            break
        }
    }

    /// Appends `buffer` mixed to mono with the channel weights of the reference loader.
    private func append(_ buffer: AVAudioPCMBuffer) {
        ChannelMix.mix(buffer, weights: channelWeights, into: &samples)
        peakHeldSampleCount = max(peakHeldSampleCount, samples.count)
    }
}

/// A buffer of mono floating-point samples at `sampleRate` hertz.
func monoBuffer(_ samples: [Float], sampleRate: Double) throws(GigaAMError) -> AVAudioPCMBuffer {
    guard sampleRate.isFinite, sampleRate > 0,
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(samples.count, 1)))
    else {
        throw GigaAMError(.unreadableAudio, "Unsupported sample rate \(sampleRate)")
    }
    samples.withUnsafeBufferPointer { values in
        if let start = values.baseAddress {
            buffer.floatChannelData?[0].update(from: start, count: values.count)
        }
    }
    buffer.frameLength = AVAudioFrameCount(samples.count)
    return buffer
}

/// `buffer` as Float32 with deinterleaved channels at its own sample rate, converted only when it has another
/// format.
func floatBuffer(_ buffer: AVAudioPCMBuffer) throws(GigaAMError) -> AVAudioPCMBuffer {
    let format = buffer.format
    guard format.commonFormat != .pcmFormatFloat32 || format.isInterleaved else {
        return buffer
    }
    guard let floatFormat = floatFormat(like: format, sampleRate: format.sampleRate),
        let converter = AVAudioConverter(from: format, to: floatFormat),
        let converted = AVAudioPCMBuffer(pcmFormat: floatFormat, frameCapacity: max(buffer.frameLength, 1))
    else {
        throw GigaAMError(.unreadableAudio, "Cannot convert audio from \(format)")
    }
    do {
        try converter.convert(to: converted, from: buffer)
    } catch {
        throw GigaAMError(.unreadableAudio, "Cannot convert audio from \(format)", underlyingError: error)
    }
    return converted
}

/// A Float32 format with deinterleaved channels, the channel layout of `format` and `sampleRate`.
///
/// AVFoundation needs a layout for more than two channels; keeping the source's layout makes the converter only
/// resample, so channel order and positions survive for ``ChannelMix``.
func floatFormat(like format: AVAudioFormat, sampleRate: Double) -> AVAudioFormat? {
    guard let layout = format.channelLayout else {
        return AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: format.channelCount,
            interleaved: false,
        )
    }
    return AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, interleaved: false, channelLayout: layout, )
}

/// Feeds an `AVAudioConverter` from a ``Source`` and keeps the first read error.
///
/// The converter calls its input block synchronously inside `convert(to:error:withInputFrom:)`, so no two threads
/// use this object at once although the SDK marks the block `@Sendable`.
private final class ConverterInput: @unchecked Sendable {
    private let source: Source
    private(set) var error: GigaAMError?

    init(source: Source) {
        self.source = source
    }

    func next(
        _ frames: AVAudioPacketCount,
        _ status: UnsafeMutablePointer<AVAudioConverterInputStatus>,
    ) -> AVAudioBuffer? {
        do throws(GigaAMError) {
            guard let chunk = try source.read(frames) else {
                status.pointee = .endOfStream
                return nil
            }
            status.pointee = .haveData
            return chunk
        } catch {
            self.error = error
            status.pointee = .endOfStream
            return nil
        }
    }
}

/// The audio an ``AudioReader`` converts, read in chunks of Float32 frames with deinterleaved channels.
private final class Source {
    private enum Storage {
        case file(AVAudioFile)
        case buffer(AVAudioPCMBuffer)
    }

    let format: AVAudioFormat
    private let storage: Storage

    /// The number of frames in the source.
    var frameCount: AVAudioFramePosition {
        switch storage {
        case .file(let file):
            file.length
        case .buffer(let buffer):
            AVAudioFramePosition(buffer.frameLength)
        }
    }
    private var position: AVAudioFrameCount = 0

    init(file: AVAudioFile) {
        storage = .file(file)
        format = file.processingFormat
    }

    /// A source over `buffer`, converted first to Float32 with deinterleaved channels when it has another format.
    init(buffer: AVAudioPCMBuffer) throws(GigaAMError) {
        let converted = try floatBuffer(buffer)
        storage = .buffer(converted)
        format = converted.format
    }

    /// The next chunk of at most `frames` frames, or `nil` at the end.
    func read(_ frames: AVAudioFrameCount) throws(GigaAMError) -> AVAudioPCMBuffer? {
        guard let chunk = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
            throw GigaAMError(.unreadableAudio, "Cannot allocate an audio buffer")
        }
        switch storage {
        case .file(let file):
            guard file.framePosition < file.length else {
                return nil
            }
            do {
                try file.read(into: chunk, frameCount: frames)
            } catch {
                throw GigaAMError(.unreadableAudio, "Cannot read the audio file", underlyingError: error)
            }
        case .buffer(let buffer):
            let count = min(frames, buffer.frameLength - position)
            for channel in 0..<Int(format.channelCount) {
                guard let target = chunk.floatChannelData?[channel], let source = buffer.floatChannelData?[channel]
                else {
                    break
                }
                target.update(from: source + Int(position), count: Int(count))
            }
            chunk.frameLength = count
            position += count
        }
        return chunk.frameLength > 0 ? chunk : nil
    }
}

package import AVFAudio
import Foundation

/// Converts audio that arrives in pieces to 16 kHz mono samples, as ``AudioReader`` converts a whole source.
///
/// One `AVAudioConverter` resamples the whole utterance, so the samples do not depend on how the audio is split;
/// the samples its filter holds back come out at ``finish()``. The first piece fixes the format of the utterance.
/// Float32 mono audio at 16 kHz skips the converter and stays bit-exact.
package final class StreamingAudioConverter {
    private var utterance: Utterance?

    /// The format, channel weights and converter of the current utterance.
    private struct Utterance {
        let format: AVAudioFormat
        let channelFormat: AVAudioFormat
        let weights: [Float]
        let converter: AVAudioConverter?
    }

    package init() {}

    /// The samples that `buffer` completes.
    ///
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when the buffer cannot be converted or
    ///   its format differs from that of the previous pieces of the utterance.
    package func append(_ buffer: AVAudioPCMBuffer) throws(GigaAMError) -> [Float] {
        let input = try floatBuffer(buffer)
        let utterance = try utterance(for: input.format)
        var samples: [Float] = []
        guard let converter = utterance.converter else {
            ChannelMix.mix(input, weights: utterance.weights, into: &samples)
            return samples
        }
        try convert(PushedInput(input), with: converter, utterance: utterance, into: &samples)
        return samples
    }

    /// The samples of mono floating-point audio at `sampleRate` hertz.
    package func append(samples: [Float], sampleRate: Double) throws(GigaAMError) -> [Float] {
        try append(monoBuffer(samples, sampleRate: sampleRate))
    }

    /// The samples the converter still holds; the next piece starts a new utterance in any format.
    package func finish() throws(GigaAMError) -> [Float] {
        defer { reset() }
        guard let utterance, let converter = utterance.converter else {
            return []
        }
        var samples: [Float] = []
        try convert(PushedInput(nil), with: converter, utterance: utterance, into: &samples)
        return samples
    }

    /// Drops the utterance without converting the samples the converter holds.
    package func reset() {
        utterance = nil
    }

    private func utterance(for format: AVAudioFormat) throws(GigaAMError) -> Utterance {
        if let utterance {
            guard format == utterance.format else {
                throw GigaAMError(
                    .unreadableAudio,
                    "The audio format \(format) differs from \(utterance.format) of the utterance",
                )
            }
            return utterance
        }
        guard format.channelCount > 0,
            let channelFormat = floatFormat(like: format, sampleRate: AudioReader.sampleRate)
        else {
            throw GigaAMError(.unreadableAudio, "Unsupported audio format \(format)")
        }
        var converter: AVAudioConverter?
        if format != channelFormat {
            guard let resampler = AVAudioConverter(from: format, to: channelFormat) else {
                throw GigaAMError(.unreadableAudio, "Cannot convert audio from \(format)")
            }
            resampler.sampleRateConverterQuality = AVAudioQuality.max.rawValue
            converter = resampler
        }
        let utterance = Utterance(
            format: format,
            channelFormat: channelFormat,
            weights: ChannelMix.weights(for: format),
            converter: converter,
        )
        self.utterance = utterance
        return utterance
    }

    /// Runs the converter until it has used `input` or, at the end of the input, emptied its filter.
    private func convert(
        _ input: PushedInput,
        with converter: AVAudioConverter,
        utterance: Utterance,
        into samples: inout [Float],
    ) throws(GigaAMError) {
        let ratio = AudioReader.sampleRate / utterance.format.sampleRate
        let frames = Double(input.frameCount) * ratio
        let capacity = AVAudioFrameCount(frames.rounded(.up)) + Self.slack
        while true {
            guard let output = AVAudioPCMBuffer(pcmFormat: utterance.channelFormat, frameCapacity: capacity) else {
                throw GigaAMError(.unreadableAudio, "Cannot allocate an audio buffer")
            }
            var conversionError: NSError?
            let status = converter.convert(to: output, error: &conversionError, withInputFrom: input.next)
            ChannelMix.mix(output, weights: utterance.weights, into: &samples)
            switch status {
            case .haveData:
                continue
            case .error:
                throw GigaAMError(.unreadableAudio, "Cannot convert the audio", underlyingError: conversionError)
            default:
                return
            }
        }
    }

    /// Output frames beyond the resampled input: room for the samples the filter releases at once.
    private static let slack: AVAudioFrameCount = 1024
}

/// Feeds an `AVAudioConverter` one pushed buffer, then reports that no more data is available yet, or the end of
/// the stream for `nil`.
///
/// The converter calls its input block synchronously inside `convert(to:error:withInputFrom:)`, so no two threads
/// use this object at once although the SDK marks the block `@Sendable`.
private final class PushedInput: @unchecked Sendable {
    private var buffer: AVAudioPCMBuffer?
    private let ending: Bool

    init(_ buffer: AVAudioPCMBuffer?) {
        self.buffer = buffer
        ending = buffer == nil
    }

    var frameCount: AVAudioFrameCount {
        buffer?.frameLength ?? 0
    }

    func next(
        _ frames: AVAudioPacketCount,
        _ status: UnsafeMutablePointer<AVAudioConverterInputStatus>,
    ) -> AVAudioBuffer? {
        guard let pending = buffer else {
            status.pointee = ending ? .endOfStream : .noDataNow
            return nil
        }
        buffer = nil
        status.pointee = .haveData
        return pending
    }
}

import AVFAudio
import AudioToolbox

/// The weight of each channel in the mono mix, as `ffmpeg -ac 1` in the reference loader builds it.
///
/// ffmpeg keeps the level of every channel without normalizing: front left and right and the channels beside the
/// center count √½, the center 1, the low-frequency channel 0, and surround, side and back channels ½. A layout
/// without speaker positions takes ffmpeg's default layout for its channel count, up to eight channels; more
/// channels without positions, which the reference cannot load, are averaged.
enum ChannelMix {
    private static let half = Float(0.5.squareRoot())

    /// ffmpeg's default layouts by channel count: mono, stereo, 2.1, 4.0, 5.0, 5.1, 6.1 and 7.1.
    private static let defaultWeights: [Int: [Float]] = [
        1: [1],
        2: [half, half],
        3: [half, half, 0],
        4: [half, half, 1, 0.5],
        5: [half, half, 1, 0.5, 0.5],
        6: [half, half, 1, 0, 0.5, 0.5],
        7: [half, half, 1, 0, 0.5, 0.5, 0.5],
        8: [half, half, 1, 0, 0.5, 0.5, 0.5, 0.5],
    ]

    /// The weights of the channels of `format`, in channel order.
    static func weights(for format: AVAudioFormat) -> [Float] {
        let count = Int(format.channelCount)
        if let layout = format.channelLayout, case let labels = labels(of: layout), labels.count == count {
            let weights = labels.compactMap(weight(of:))
            if weights.count == count {
                return weights
            }
        }
        return defaultWeights[count] ?? Array(repeating: 1 / Float(count), count: count)
    }

    /// Appends the frames of a Float32 buffer with deinterleaved channels mixed to mono with `weights`.
    static func mix(_ buffer: AVAudioPCMBuffer, weights: [Float], into samples: inout [Float]) {
        let frames = Int(buffer.frameLength)
        guard frames > 0, let channels = buffer.floatChannelData else {
            return
        }
        guard weights.count > 1 else {
            samples.append(contentsOf: UnsafeBufferPointer(start: channels[0], count: frames))
            return
        }
        for frame in 0..<frames {
            var sum: Float = 0
            for (channel, weight) in weights.enumerated() {
                sum += weight * channels[channel][frame]
            }
            samples.append(sum)
        }
    }

    private static func weight(of label: AudioChannelLabel) -> Float? {
        switch label {
        case kAudioChannelLabel_Left, kAudioChannelLabel_Right, kAudioChannelLabel_LeftCenter,
            kAudioChannelLabel_RightCenter:
            half
        case kAudioChannelLabel_Center, kAudioChannelLabel_Mono:
            1
        case kAudioChannelLabel_LFEScreen, kAudioChannelLabel_LFE2:
            0
        case kAudioChannelLabel_LeftSurround, kAudioChannelLabel_RightSurround, kAudioChannelLabel_CenterSurround,
            kAudioChannelLabel_LeftSurroundDirect, kAudioChannelLabel_RightSurroundDirect,
            kAudioChannelLabel_RearSurroundLeft, kAudioChannelLabel_RearSurroundRight:
            0.5
        default:
            nil
        }
    }

    /// The label of every channel of a layout given by a tag, a bitmap or descriptions; empty when unknown.
    private static func labels(of layout: AVAudioChannelLayout) -> [AudioChannelLabel] {
        let tag = layout.layoutTag
        if tag == kAudioChannelLayoutTag_UseChannelDescriptions {
            return descriptions(in: UnsafeRawPointer(layout.layout))
        }
        let usesBitmap = tag == kAudioChannelLayoutTag_UseChannelBitmap
        let property =
            usesBitmap ? kAudioFormatProperty_ChannelLayoutForBitmap : kAudioFormatProperty_ChannelLayoutForTag
        var specifier = usesBitmap ? layout.layout.pointee.mChannelBitmap.rawValue : tag
        let specifierSize = UInt32(MemoryLayout<UInt32>.size)
        var size: UInt32 = 0
        guard AudioFormatGetPropertyInfo(property, specifierSize, &specifier, &size) == noErr,
            Int(size) >= MemoryLayout<AudioChannelLayout>.size
        else {
            return []
        }
        let storage = UnsafeMutableRawPointer.allocate(
            byteCount: Int(size),
            alignment: MemoryLayout<AudioChannelLayout>.alignment,
        )
        defer { storage.deallocate() }
        guard AudioFormatGetProperty(property, specifierSize, &specifier, &size, storage) == noErr else {
            return []
        }
        return descriptions(in: UnsafeRawPointer(storage))
    }

    /// The labels of the channel descriptions that follow an `AudioChannelLayout` in memory.
    private static func descriptions(in layout: UnsafeRawPointer) -> [AudioChannelLabel] {
        guard let offset = MemoryLayout<AudioChannelLayout>.offset(of: \AudioChannelLayout.mChannelDescriptions)
        else {
            return []
        }
        let count = Int(layout.assumingMemoryBound(to: AudioChannelLayout.self).pointee.mNumberChannelDescriptions)
        let first = (layout + offset).assumingMemoryBound(to: AudioChannelDescription.self)
        return (0..<count).map { first[$0].mChannelLabel }
    }
}

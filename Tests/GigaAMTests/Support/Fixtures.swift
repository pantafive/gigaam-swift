import AVFAudio
import Foundation
import MLX
import Testing

/// Reference outputs that `tools/gigaam_tools` computes with the PyTorch implementation of GigaAM.
enum Fixtures {
    /// Loads the arrays of a safetensors file, given by its path inside the fixtures directory.
    static func arrays(_ path: String) throws -> [String: MLXArray] {
        try loadArrays(url: url(path))
    }

    /// The samples of a 16 kHz mono recording in `audio/`, as the reference reads them.
    static func recording(_ name: String) throws -> [Float] {
        let file = try AVAudioFile(forReading: url("audio/\(name).wav"))
        let capacity = AVAudioFrameCount(file.length)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: capacity))
        try file.read(into: buffer)
        let channel = try #require(buffer.floatChannelData)
        return Array(UnsafeBufferPointer(start: channel[0], count: Int(buffer.frameLength)))
    }

    /// The URL of a file inside the fixtures directory.
    static func url(_ path: String) throws -> URL {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let url = directory.appending(path: path)
        try #require(FileManager.default.fileExists(atPath: url.path), "Missing fixture \(path)")
        return url
    }
}

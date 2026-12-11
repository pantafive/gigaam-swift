package import Foundation

/// The contents of the voice activity detector's `gigaam.json`: a Conformer encoder with a one-class CTC head,
/// run on independent windows of audio.
package struct VoiceActivityManifest: Decodable, Sendable {
    package let preprocessor: PreprocessorConfiguration
    package let encoder: ConformerConfiguration
    package let windowSeconds: Double

    /// The longest window the detector scores in one pass.
    static let maximumWindowSeconds = RecognitionModel.longestSegment

    /// Reads and checks the manifest of a voice activity detector's directory.
    package init(contentsOf url: URL) throws(GigaAMError) {
        self = try decodeManifest(contentsOf: url)
    }

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let formatVersion = try container.decode(Int.self, forKey: .formatVersion)
        guard formatVersion == ModelManifest.formatVersion else {
            throw ModelManifest.unsupportedVersion(formatVersion)
        }
        preprocessor = try container.decode(PreprocessorConfiguration.self, forKey: .preprocessor)
        guard case .conformer(let encoder) = try container.decode(EncoderConfiguration.self, forKey: .encoder) else {
            throw GigaAMError(.invalidModel, "The voice activity detector needs a Conformer encoder")
        }
        self.encoder = encoder
        let head = try container.decode(Head.self, forKey: .head)
        guard head.featIn == encoder.dModel, head.numClasses == 1 else {
            throw GigaAMError(.invalidModel, "The voice activity detector needs one output for the encoder's width")
        }
        windowSeconds = try container.decode(Double.self, forKey: .windowSeconds)
        let stepSeconds =
            Double(encoder.subsamplingFactor) * Double(preprocessor.hopLength) / Double(preprocessor.sampleRate)
        // Attention memory grows with the square of the window, and the recognizer itself takes at most 30 seconds.
        guard windowSeconds >= stepSeconds, windowSeconds <= Self.maximumWindowSeconds else {
            throw GigaAMError(
                .invalidModel,
                "The voice activity detector's window of \(windowSeconds) s is not between one step and 30 s",
            )
        }
    }

    private struct Head: Decodable {
        let featIn: Int
        let numClasses: Int
    }

    private enum CodingKeys: String, CodingKey {
        case formatVersion, preprocessor, encoder, head, windowSeconds
    }
}

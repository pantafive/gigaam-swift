import Foundation
import GigaAM
import MLX
import Testing

/// A tiny random-weight model in the fixtures and the reference outputs the fixture tool recorded for it.
struct TinyModel {
    static let all = [
        "tiny-conformer-ctc", "tiny-conformer-rnnt", "tiny-zapformer-ctc", "tiny-zapformer-rnnt",
        "tiny-multilingual-rnnt",
    ]
    static let conformers = ["tiny-conformer-ctc", "tiny-conformer-rnnt"]
    static let zapformers = ["tiny-zapformer-ctc", "tiny-zapformer-rnnt", "tiny-multilingual-rnnt"]

    /// The clips the fixture tool runs tiny models on.
    static let clips = ["tone", "noise", "silence", "click", "ru-short", "en-short"]

    let name: String
    let manifest: ModelManifest
    let weights: ModelWeights
    let expected: [String: MLXArray]
    let recordings: Recordings

    init(_ name: String) throws {
        self.name = name
        let directory = try Fixtures.url("tiny/\(name)/model")
        manifest = try ModelManifest(contentsOf: directory.appending(path: "gigaam.json"))
        weights = try ModelWeights(contentsOf: directory.appending(path: "model.safetensors"))
        expected = try Fixtures.arrays("tiny/\(name)/expected.safetensors")
        let data = try Data(contentsOf: try Fixtures.url("tiny/\(name)/expected.json"))
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        recordings = try decoder.decode(Recordings.self, from: data)
    }

    /// A temporary model directory with this model and the tiny voice activity detector in `vad/`.
    func directoryWithDetector() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try Fixtures.url("tiny/\(name)/model")
        for file in ["gigaam.json", "model.safetensors"] {
            try FileManager.default.copyItem(at: model.appending(path: file), to: directory.appending(path: file))
        }
        try FileManager.default.copyItem(at: Fixtures.url("tiny/tiny-vad/model"), to: directory.appending(path: "vad"))
        return directory
    }

    /// How far the logits of this model's greedy decisions may be from the reference.
    var decisionTolerance: Tolerance {
        .decisionLogits(margin: recordings.decisionMargin)
    }

    /// A reference array of this model, such as `ru-short.encoded`.
    func expected(_ key: String) throws -> MLXArray {
        try #require(expected[key], "\(name) lacks the reference \(key)")
    }

    /// The reference outputs of `expected.json`.
    struct Recordings: Decodable {
        let seed: Int
        /// `exact` or `rounded`: the feature buffers the model computes with, as keys of `features.safetensors`.
        let featureBuffers: String
        let decisionMargin: Float
        let recordings: [String: Recording]
        /// The clips recognized with a language hint, by tag; empty for models without language conditioning.
        let hints: [String: [String: Recording]]
        let longForm: [String: [Segment]]
        /// Streaming recognition by lookahead in milliseconds; empty for models that cannot stream.
        let streaming: [String: StreamingRecording]

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: RecordingsKey.self)
            seed = try container.decode(Int.self, forKey: .seed)
            featureBuffers = try container.decode(String.self, forKey: .featureBuffers)
            decisionMargin = try container.decode(Float.self, forKey: .decisionMargin)
            recordings = try container.decode([String: Recording].self, forKey: .recordings)
            hints = try container.decodeIfPresent([String: [String: Recording]].self, forKey: .hints) ?? [:]
            longForm = try container.decode([String: [Segment]].self, forKey: .longForm)
            streaming = try container.decodeIfPresent([String: StreamingRecording].self, forKey: .streaming) ?? [:]
        }
    }

    /// The reference `GigaAMStreaming` with word timestamps, fed one clip in packets of `packetSamples`.
    struct StreamingRecording: Decodable {
        let packetSamples: Int
        let clip: String
        let heads: [String: StreamedHead]
    }

    /// What one head emitted in the whole stream and what each packet, then the flush, published.
    struct StreamedHead: Decodable {
        let tokens: [Int]
        let frames: [Int]
        let packets: [Packet]
    }

    /// The text and the words one call published.
    struct Packet: Decodable {
        let text: String
        let words: [Word]
    }

    /// A segment of the reference long-form recognition of `ru-long`, with word times rounded to milliseconds.
    struct Segment: Decodable {
        let text: String
        let start: Double
        let end: Double
        let words: [Word]
    }

    /// The reference outputs for one clip.
    struct Recording: Decodable {
        let encodedLength: Int
        let heads: [String: Decoded]
    }

    /// What one head recognized in a clip.
    struct Decoded: Decodable {
        let text: String
        let tokens: [Int]
        let frames: [Int]
        let words: [Word]
    }

    /// A word with its times in seconds.
    struct Word: Decodable, Equatable {
        let text: String
        let start: Double
        let end: Double
    }
}

/// The keys of `expected.json`, for ``TinyModel/Recordings`` with an optional streaming reference.
private enum RecordingsKey: String, CodingKey {
    case seed, featureBuffers, decisionMargin, recordings, hints, longForm, streaming
}

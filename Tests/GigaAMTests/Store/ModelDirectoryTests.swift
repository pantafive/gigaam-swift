import Foundation
import GigaAM
import MLX
import Testing

/// Damaged or unknown model directories fail with `invalidModel` instead of crashing.
struct ModelDirectoryTests {
    @Test
    func weightsCheckPresenceAndShape() {
        let weights = ModelWeights(["layer.weight": MLXArray.zeros([2, 3])])

        #expect(throws: Never.self) { try weights("layer.weight", shape: [2, 3]) }
        #expect { try weights("layer.weight", shape: [3, 2]) } throws: { isInvalidModel($0) }
        #expect { try weights.scoped("layer.")("bias", shape: [2]) } throws: { isInvalidModel($0) }
    }

    @Test(arguments: [
        ManifestEdit("\"decoder\": \"rnnt\"", "\"rnnt\"", "\"lstm\""),
        ManifestEdit("\"subsampling\": \"conv1d\"", "\"conv1d\"", "\"conv2d\""),
        ManifestEdit("\"blank_id\": 60", "60", "59"),
        ManifestEdit("\"center\": false", "false", "true"),
        ManifestEdit("\"n_fft\": 320", "320", "400"),
        ManifestEdit("\"hop_length\": 160", "160", "0"),
        ManifestEdit("\"win_length\": 320", "320", "-320"),
        ManifestEdit("\"features\": 64", "64", "0"),
        ManifestEdit("\"features\": 64", "64", "100000"),
        ManifestEdit("\"hop_length\": 160", "160", "640"),
        ManifestEdit("\"n_layers\": 2", "2", "-1"),
        ManifestEdit("\"d_model\": 32", "32", "0"),
        ManifestEdit("\"n_heads\": 2", "2", "0"),
        ManifestEdit("\"n_heads\": 2", "2", "32"),
        ManifestEdit("\"ff_expansion_factor\": 4", "4", "0"),
        ManifestEdit("\"pos_emb_max_len\": 5000", "5000", "0"),
        ManifestEdit("\"subs_kernel_size\": 5", "5", "4"),
        ManifestEdit("\"conv_kernel_size\": 5", "5", "4"),
        ManifestEdit("\"subsampling_factor\": 4", "4", "3"),
        ManifestEdit("\"max_symbols_per_step\": 10", "10", "0"),
        ManifestEdit("\"pred_rnn_layers\": 1", "1", "-1"),
        ManifestEdit("\"joint_hidden\": 16", "16", "0"),
        ManifestEdit("\"pred_hidden\": 16", "16", "8", last: true),
        ManifestEdit("\"num_classes\": 61", "61", "62", last: true),
    ])
    func manifestRejectsWhatItCannotRun(_ edit: ManifestEdit) throws {
        let url = try edit.apply(to: "tiny/tiny-conformer-rnnt/model/gigaam.json")
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try ModelManifest(contentsOf: url) } throws: { isInvalidModel($0) }
    }

    @Test(arguments: [
        ManifestEdit("\"activation\"", "SiLU", "GELU"),
        ManifestEdit("\"causal_frontend\"", "true", "false"),
        ManifestEdit("\"dual_mode\"", "true", "false, \"causal\": true"),
        ManifestEdit("\"conv_params\"", "5,0,5", "4,0,4"),
        ManifestEdit("\"downsampling_factor\"", "1,2,1", "1,2,3"),
        ManifestEdit("\"encoder_dim\"", "16,24,16", "16,24"),
        ManifestEdit("\"encoder_dim\"", "16,24,16", "16,x,16"),
        ManifestEdit("\"query_head_dim\"", "8,8,8", "7,7,7"),
        ManifestEdit("\"num_heads\"", "2,2,2", "2,0,2"),
        ManifestEdit("\"frontend_channels\"", "4,4,8", "4,4"),
        ManifestEdit("\"in_channels\"", "64", "6"),
    ])
    func zapformerManifestRejectsWhatItCannotRun(_ edit: ManifestEdit) throws {
        let url = try edit.apply(to: "tiny/tiny-zapformer-ctc/model/gigaam.json")
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try ModelManifest(contentsOf: url) } throws: { isInvalidModel($0) }
    }

    /// The reference reads one value of a per-stack list as the value of every stack.
    @Test
    func zapformerManifestWidensASingleValueToEveryStack() throws {
        let url = try ManifestEdit("\"num_heads\"", "2,2,2", "4").apply(to: "tiny/tiny-zapformer-ctc/model/gigaam.json")
        defer { try? FileManager.default.removeItem(at: url) }

        guard case .zapformer(let configuration) = try ModelManifest(contentsOf: url).encoder else {
            Issue.record("The manifest has no Zapformer encoder")
            return
        }
        #expect(configuration.stacks.map(\.heads) == [4, 4, 4])
        #expect(configuration.stacks.map(\.downsampling) == [1, 2, 1])
        #expect(configuration.embedDim == 16)
    }

    /// A window over 30 s exhausts memory or overflows, and one under a step scores nothing.
    @Test(arguments: ["1e300", "1e15", "30.5", "0.03", "0", "-10.0"])
    func detectorManifestBoundsTheWindow(_ seconds: String) throws {
        let url = try ManifestEdit("window_seconds", "10.0", seconds).apply(to: Self.detectorManifest)
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try VoiceActivityManifest(contentsOf: url) } throws: { isInvalidModel($0) }
    }

    @Test(arguments: ["30.0", "0.04"])
    func detectorManifestAcceptsWindowsFromOneStepToThirtySeconds(_ seconds: String) throws {
        let url = try ManifestEdit("window_seconds", "10.0", seconds).apply(to: Self.detectorManifest)
        defer { try? FileManager.default.removeItem(at: url) }

        #expect(try VoiceActivityManifest(contentsOf: url).windowSeconds == Double(seconds))
    }

    /// An older directory needs a new conversion and a newer one a newer library; the message says which.
    @Test(arguments: ["tiny/tiny-conformer-rnnt/model/gigaam.json", detectorManifest], ["1", "3"])
    func otherFormatVersionsNameTheirRemedy(_ path: String, _ version: String) throws {
        let url = try ManifestEdit("format_version", "2", version).apply(to: path)
        defer { try? FileManager.default.removeItem(at: url) }
        let remedy = version == "3" ? "update this library" : "convert the model again"

        #expect {
            _ =
                path == Self.detectorManifest
                ? try VoiceActivityManifest(contentsOf: url) as Any : try ModelManifest(contentsOf: url) as Any
        } throws: { error in
            isInvalidModel(error) && (error as? GigaAMError)?.message.contains(remedy) == true
        }
    }

    private static let detectorManifest = "tiny/tiny-vad/model/gigaam.json"

    /// A window of 2^62 samples is refused by the manifest, before loading compares it with the weights.
    @Test
    func manifestRejectsAHugeWindowBeforeAllocatingIt() throws {
        let text = try String(contentsOf: Fixtures.url("tiny/tiny-conformer-rnnt/model/gigaam.json"), encoding: .utf8)
        let huge = String(1 << 62)
        let changed = text.replacingOccurrences(of: "\"win_length\": 320", with: "\"win_length\": \(huge)")
            .replacingOccurrences(of: "\"n_fft\": 320", with: "\"n_fft\": \(huge)")
        try #require(changed.contains("\"n_fft\": \(huge)") && changed.contains("\"win_length\": \(huge)"))
        let url = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString).json")
        try changed.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try ModelManifest(contentsOf: url) } throws: { isInvalidModel($0) }
    }

    @Test
    func featureBuffersMustMatchTheManifest() throws {
        let preprocessor = try TinyModel("tiny-conformer-ctc").manifest.preprocessor
        let window = MLXArray.ones([320])
        let filters = MLXArray.ones([161, 64])

        #expect(throws: Never.self) { try LogMelSpectrogram(preprocessor, weights: Self.buffers(window, filters)) }
        #expect { try LogMelSpectrogram(preprocessor, weights: ModelWeights([:])) } throws: { isInvalidModel($0) }
        for (window, filters) in [
            (MLXArray.ones([319]), filters),
            (window, MLXArray.ones([161, 63])),
            (window, nil),
        ] {
            #expect { try LogMelSpectrogram(preprocessor, weights: Self.buffers(window, filters)) } throws: {
                isInvalidModel($0)
            }
        }
    }

    @Test(arguments: ["float16", "int32", "bool", "nan", "infinity"])
    func featureBuffersMustBeFiniteFloat32(_ damage: String) throws {
        let preprocessor = try TinyModel("tiny-conformer-ctc").manifest.preprocessor
        let window = MLXArray.ones([320])
        let damaged =
            switch damage {
            case "float16": window.asType(.float16)
            case "int32": window.asType(.int32)
            case "bool": window .> 0
            case "nan": concatenated([MLXArray([Float.nan]), MLXArray.ones([319])])
            default: concatenated([MLXArray.ones([319]), MLXArray([Float.infinity])])
            }

        #expect {
            try LogMelSpectrogram(preprocessor, weights: Self.buffers(damaged, MLXArray.ones([161, 64])))
        } throws: {
            isInvalidModel($0)
        }
    }

    /// A tiny Zapformer with one tensor the library does not read: an unknown one, or a stack's copy of the rotary
    /// table under another name.
    @Test(arguments: [
        ("encoder.extra", "encoder.extra"),
        (
            "encoder.encoder.encoders.0.rope_bank.tables.ed8_S10000_b10000.cos",
            "encoder.encoder.encoders.0.rope_bank.tables.ed8_S10000_b10001.cos",
        ),
    ])
    func unreadTensorsAreInvalidModels(original: String, renamed: String) async throws {
        let directory = try TinyModel("tiny-zapformer-ctc").directoryWithDetector()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "model.safetensors")
        var arrays = try loadArrays(url: url)
        arrays[renamed] = arrays.removeValue(forKey: original) ?? MLXArray.zeros([2])
        // The arrays may still read the file they came from, so they are written beside it and then replace it.
        let edited = directory.appending(path: "edited.safetensors")
        try save(arrays: arrays, url: edited)
        _ = try FileManager.default.replaceItemAt(url, withItemAt: edited)

        await #expect {
            try await Transcriber(contentsOf: directory)
        } throws: { error in
            (error as? GigaAMError)?.message.contains("\(renamed), which this library does not read") == true
        }
    }

    /// A manifest without the convolution of a stack whose weights the file holds leaves those weights unread.
    @Test
    func aManifestThatLeavesWeightsUnreadIsAnInvalidModel() async throws {
        let directory = try TinyModel("tiny-zapformer-ctc").directoryWithDetector()
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifest = try ManifestEdit("\"conv_params\"", "5,0,5", "0,0,5")
            .apply(to: "tiny/tiny-zapformer-ctc/model/gigaam.json")
        _ = try FileManager.default.replaceItemAt(directory.appending(path: "gigaam.json"), withItemAt: manifest)

        await #expect {
            try await Transcriber(contentsOf: directory)
        } throws: { error in
            (error as? GigaAMError)?.message.contains("which this library does not read") == true
        }
    }

    private static func buffers(_ window: MLXArray, _ filters: MLXArray?) -> ModelWeights {
        var arrays = ["preprocessor.featurizer.0.spectrogram.window": window]
        arrays["preprocessor.featurizer.0.mel_scale.fb"] = filters
        return ModelWeights(arrays)
    }

    @Test
    func unreadableFilesAreInvalidModels() {
        let missing = FileManager.default.temporaryDirectory.appending(path: "missing-\(UUID().uuidString)")

        #expect { try ModelManifest(contentsOf: missing) } throws: { isInvalidModel($0) }
        #expect { try ModelWeights(contentsOf: missing) } throws: { isInvalidModel($0) }
    }
}

private func isInvalidModel(_ error: any Error) -> Bool {
    (error as? GigaAMError)?.code == .invalidModel
}

/// A one-line edit of a tiny model's manifest: `value` replaced by `replacement` on the first line, or the last with
/// `last`, that contains `field`.
struct ManifestEdit: CustomTestStringConvertible, Sendable {
    let field: String
    let value: String
    let replacement: String
    let last: Bool

    init(_ field: String, _ value: String, _ replacement: String, last: Bool = false) {
        self.field = field
        self.value = value
        self.replacement = replacement
        self.last = last
    }

    var testDescription: String {
        "\(field) \(value) → \(replacement)\(last ? " (last)" : "")"
    }

    /// Writes the fixture manifest at `path` with this edit to a temporary file and returns its URL.
    func apply(to path: String) throws -> URL {
        let text = try String(contentsOf: Fixtures.url(path), encoding: .utf8)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        let matches = lines.indices.filter { lines[$0].contains(field) }
        let index = try #require(last ? matches.last : matches.first)
        var edited = lines
        edited[index] = Substring(lines[index].replacingOccurrences(of: value, with: replacement))
        let changed = edited.joined(separator: "\n")
        try #require(changed != text)
        let url = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString).json")
        try changed.write(to: url, atomically: true, encoding: .utf8)
        return url
    }
}

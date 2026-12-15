import Foundation
import GigaAM
import MLX
import Testing

/// Tiny models from audio to timed words, against the reference.
///
/// Logits are compared stage by stage from reference inputs in `ConformerEncoderTests`, `ZapformerEncoderTests` and
/// `HeadTests`. From audio, the log-mel rounding in quiet bands reaches the decision logits of the tiny Conformer
/// models as differences of up to 6.4e-4, so this suite requires the decisions themselves to match.
@Suite(.serialized)
struct RecognitionModelTests {
    @Test(arguments: TinyModel.all)
    func recognizesLikeTheReference(model name: String) throws {
        let model = try TinyModel(name)
        let recognizer = try RecognitionModel(contentsOf: try Fixtures.url("tiny/\(name)/model"))
        let features = try Fixtures.arrays("features.safetensors")
        for (style, head) in recognizer.heads {
            let styleName = style == .formatted ? "formatted" : "raw"
            for clip in TinyModel.clips {
                let label = "\(name) \(clip) \(styleName)"
                let audio = try #require(features["\(clip).audio"])
                let reference = try #require(model.recordings.recordings[clip]?.heads[styleName])

                let decoded = head.decode(recognizer.encode(audio))
                #expect(decoded.tokens == reference.tokens, "\(label) tokens")
                #expect(decoded.frames == reference.frames, "\(label) frames")

                let segment = recognizer.recognize(audio, style: style)
                #expect(segment.text == reference.text, "\(label) text")
                #expect(segment.start == 0)
                #expect(segment.end == Double(audio.dim(0)) / 16_000)
                expectSameWords(segment.words, reference.words, label)
            }
        }
    }

    /// The hint changes some decisions of the tiny model, so a model that ignored it would fail.
    @Test
    func languageHintsRecognizeLikeTheReference() throws {
        let model = try TinyModel("tiny-multilingual-rnnt")
        let features = try Fixtures.arrays("features.safetensors")
        for (tag, recordings) in model.recordings.hints {
            let recognizer = try RecognitionModel(
                contentsOf: try Fixtures.url("tiny/tiny-multilingual-rnnt/model"),
                language: tag,
            )
            var changed = false
            for (style, head) in recognizer.heads {
                let styleName = style == .formatted ? "formatted" : "raw"
                for clip in TinyModel.clips {
                    let label = "\(tag) \(clip) \(styleName)"
                    let audio = try #require(features["\(clip).audio"])
                    let reference = try #require(recordings[clip]?.heads[styleName])

                    let decoded = head.decode(recognizer.encode(audio))
                    #expect(decoded.tokens == reference.tokens, "\(label) tokens")
                    #expect(decoded.frames == reference.frames, "\(label) frames")
                    let segment = recognizer.recognize(audio, style: style)
                    #expect(segment.text == reference.text, "\(label) text")
                    expectSameWords(segment.words, reference.words, label)
                    changed = changed || reference.tokens != model.recordings.recordings[clip]?.heads[styleName]?.tokens
                }
            }
            #expect(changed, "\(tag) changes no decision")
        }
    }

    @Test
    func offsetMovesEveryTime() throws {
        let recognizer = try RecognitionModel(contentsOf: try Fixtures.url("tiny/tiny-conformer-ctc/model"))
        let audio = try #require(try Fixtures.arrays("features.safetensors")["ru-short.audio"])
        let segment = recognizer.recognize(audio, style: .formatted)
        let moved = recognizer.recognize(audio, style: .formatted, offset: 12.5)

        #expect(!segment.words.isEmpty)
        #expect(moved.start == 12.5)
        #expect(moved.words.map(\.start) == segment.words.map { $0.start + 12.5 })
        #expect(moved.words.map(\.end) == segment.words.map { $0.end + 12.5 })
    }

    @Test
    func audioShorterThanOneWindowHasNoWords() throws {
        let recognizer = try RecognitionModel(contentsOf: try Fixtures.url("tiny/tiny-conformer-rnnt/model"))
        let segment = recognizer.recognize(MLXArray.zeros([100]), style: .raw)

        #expect(segment.text.isEmpty)
        #expect(segment.words.isEmpty)
        #expect(segment.end == 100.0 / 16_000)
    }

    @Test
    func modelWithAnUnknownEncoderIsInvalid() throws {
        let edit = ManifestEdit("\"type\": \"ConformerEncoder\"", "ConformerEncoder", "SqueezeformerEncoder")
        let directory = try Self.model("tiny-conformer-rnnt", with: edit)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect { try RecognitionModel(contentsOf: directory) } throws: { error in
            (error as? GigaAMError)?.code == .invalidModel
        }
    }

    /// A 30-second segment has 2,999 feature frames with a 320-sample window and a 160-sample hop, then 750
    /// front-end frames.
    @Test
    func zapformerRotaryTablesMustCoverASegment() throws {
        let shortTables = ManifestEdit("\"in_channels\"", "64", "64, \"max_seq_len\": 749")
        let exactTables = ManifestEdit("\"in_channels\"", "64", "64, \"max_seq_len\": 750")
        let short = try Self.model("tiny-zapformer-ctc", with: shortTables)
        let exact = try Self.model("tiny-zapformer-ctc", with: exactTables)
        defer {
            try? FileManager.default.removeItem(at: short)
            try? FileManager.default.removeItem(at: exact)
        }

        #expect { try RecognitionModel(contentsOf: short) } throws: { error in
            (error as? GigaAMError)?.message.contains("rotary tables") == true
        }
        // Tables of 750 frames pass the check; the fixture's weights hold tables of another length.
        #expect { try RecognitionModel(contentsOf: exact) } throws: { error in
            (error as? GigaAMError)?.message.contains("rope_bank.tables.ed8_S750_b10000") == true
        }
    }

    /// A streaming lookahead needs the attention window of its chunk size, which only dual-mode checkpoints list.
    @Test(arguments: [
        ManifestEdit("\"dual_mode\"", "true", "false"),
        ManifestEdit("\"window_size\"", "window_size", "replaced_window_size"),
    ])
    func streamingWithoutAnAttentionWindowIsInvalid(_ edit: ManifestEdit) throws {
        let directory = try Self.model("tiny-zapformer-ctc", with: edit)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect { try RecognitionModel(contentsOf: directory) } throws: { error in
            (error as? GigaAMError)?.message.contains("no attention window for streaming") == true
        }
    }

    /// Sizes whose products would overflow while the loader checks tensor shapes, and streaming fields that would
    /// overflow or outgrow the rotary tables while a stream runs.
    @Test(arguments: [
        ("tiny-zapformer-ctc", ManifestEdit("\"num_heads\"", "2,2,2", "2,4611686018427387904,2")),
        ("tiny-zapformer-ctc", ManifestEdit("\"value_head_dim\"", "8,8,8", "8,4611686018427387904,8")),
        ("tiny-zapformer-ctc", ManifestEdit("\"encoder_dim\"", "16,24,16", "16,4611686018427387904,16")),
        ("tiny-zapformer-ctc", ManifestEdit("\"feedforward_multiple\"", "4,4,4", "4,4611686018427387904,4")),
        ("tiny-zapformer-ctc", ManifestEdit("\"num_encoder_layers\"", "1,2,1", "1,9223372036854775807,1")),
        ("tiny-conformer-rnnt", ManifestEdit("\"ff_expansion_factor\"", "4", "4611686018427387904")),
        ("tiny-conformer-rnnt", ManifestEdit("\"n_layers\"", "2", "9223372036854775807")),
        ("tiny-zapformer-rnnt", ManifestEdit("\"pred_hidden\"", "16", "4611686018427387904")),
        ("tiny-zapformer-ctc", ManifestEdit("\"future_context_ms\"", "160", "900000000000000000")),
        ("tiny-zapformer-ctc", ManifestEdit("\"left_context\"", "32", "9223372036854775807")),
        // Within the size bound, but the history and the chunk outgrow the 10,000 frames of the rotary tables.
        ("tiny-zapformer-ctc", ManifestEdit("\"left_context\"", "32", "9990", last: true)),
        (
            "tiny-zapformer-ctc",
            ManifestEdit(
                "\"window_size\"", "[",
                "[[-1, -1], [32, 9223372036854775807], [32, 0], [32, 0]], \"replaced_window_size\": [",
            ),
        ),
    ])
    func oversizedManifestsAreInvalid(model name: String, edit: ManifestEdit) throws {
        let directory = try Self.model(name, with: edit)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect { try RecognitionModel(contentsOf: directory) } throws: { error in
            (error as? GigaAMError)?.code == .invalidModel
        }
    }

    /// Language conditioning that the manifest, the weights or the reference cannot support.
    @Test(arguments: [
        ManifestEdit("\"fusion\"", "mlp", "gated"),
        ManifestEdit("\"activation\"", "relu", "gelu"),
        ManifestEdit("\"num_slots\"", "4", "3"),
        ManifestEdit("\"embedding_dim\"", "8", "16"),
        ManifestEdit("\"placement\"", "every_n", "sideways"),
        ManifestEdit("\"every_n\"", "2", "1"),
        ManifestEdit("\"default_tag\"", "null", "\"xx\""),
        ManifestEdit("\"hidden\"", "16", "32"),
    ])
    func unsupportedLanguageConditioningIsInvalid(_ edit: ManifestEdit) throws {
        let directory = try Self.model("tiny-multilingual-rnnt", with: edit)
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect { try RecognitionModel(contentsOf: directory) } throws: { error in
            (error as? GigaAMError)?.code == .invalidModel
        }
    }

    /// A temporary copy of the tiny model `name` with `edit` applied to its manifest.
    private static func model(_ name: String, with edit: ManifestEdit) throws -> URL {
        let model = try Fixtures.url("tiny/\(name)/model")
        let manifest = try edit.apply(to: "tiny/\(name)/model/gigaam.json")
        let directory = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: manifest, to: directory.appending(path: "gigaam.json"))
        try FileManager.default.copyItem(
            at: model.appending(path: "model.safetensors"),
            to: directory.appending(path: "model.safetensors"),
        )
        return directory
    }
}

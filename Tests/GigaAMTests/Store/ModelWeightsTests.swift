import Foundation
import MLX
import Testing

@testable import GigaAM

struct ModelWeightsTests {
    /// The check itself refuses every damage: MLX from mlx-swift 0.32.2 refuses most of them too, which would hide a
    /// weakened check from a test that loads the weights.
    @Test(arguments: Damage.allCases)
    func damagedFilesFailTheHeaderCheck(_ damage: Damage) throws {
        let url = try damage.file()
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try SafetensorsHeader.validate(url) } throws: { error in
            guard let error = error as? GigaAMError, error.code == .invalidModel else {
                return false
            }
            return damage.message.map { error.message.contains($0) } ?? true
        }
    }

    @Test(arguments: Damage.allCases)
    func damagedFilesAreInvalidModels(_ damage: Damage) throws {
        let url = try damage.file()
        defer { try? FileManager.default.removeItem(at: url) }

        #expect { try ModelWeights(contentsOf: url) } throws: { error in
            (error as? GigaAMError)?.code == .invalidModel
        }
    }

    @Test
    func intactFilesLoad() throws {
        let url = try Damage.copy(Damage.source)
        defer { try? FileManager.default.removeItem(at: url) }

        try SafetensorsHeader.validate(url)
        _ = try ModelWeights(contentsOf: url)
    }

    /// A file with a float16 encoder computes exactly as float32 weights that hold the same values.
    ///
    /// Real checkpoints store the encoder in float16 and the rest in float32; the tiny models store only float32.
    @Test
    func float16EncoderWeightsLoadExactly() throws {
        let source = try Fixtures.url("tiny/tiny-zapformer-ctc/model")
        let arrays = try loadArrays(url: source.appending(path: "model.safetensors"))
        let encoder = arrays.keys.filter { $0.hasPrefix("encoder.") && arrays[$0]?.dtype == .float32 }
        try #require(!encoder.isEmpty)
        var half = arrays
        var rounded = arrays
        for name in encoder {
            half[name] = arrays[name]?.asType(.float16)
            rounded[name] = half[name]?.asType(.float32)
        }
        let halfDirectory = try Self.model(source, weights: half)
        let roundedDirectory = try Self.model(source, weights: rounded)
        defer {
            try? FileManager.default.removeItem(at: halfDirectory)
            try? FileManager.default.removeItem(at: roundedDirectory)
        }
        let stored = try loadArrays(url: halfDirectory.appending(path: "model.safetensors"))
        try #require(encoder.allSatisfy { stored[$0]?.dtype == .float16 })

        let samples = MLXArray(try Fixtures.recording("ru-short"))
        let fromHalf = try RecognitionModel(contentsOf: halfDirectory).encode(samples)
        let fromRounded = try RecognitionModel(contentsOf: roundedDirectory).encode(samples)

        #expect(fromHalf.dtype == .float32)
        #expect(arrayEqual(fromHalf, fromRounded).item(Bool.self))
    }

    /// A copy of the model directory `source` with `weights` in place of its own.
    private static func model(_ source: URL, weights: [String: MLXArray]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "gigaam-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: source.appending(path: "gigaam.json"),
            to: directory.appending(path: "gigaam.json"),
        )
        try save(arrays: weights, url: directory.appending(path: "model.safetensors"))
        return directory
    }

    @Test
    func truncatedDirectoriesAreInvalidModels() async throws {
        let directory = try TinyModel("tiny-zapformer-ctc").directoryWithDetector()
        defer { try? FileManager.default.removeItem(at: directory) }
        for weights in ["model.safetensors", "vad/model.safetensors"] {
            let url = directory.appending(path: weights)
            let bytes = try Data(contentsOf: url)
            try bytes.prefix(bytes.count / 2).write(to: url)

            await #expect {
                try await Transcriber(contentsOf: directory)
            } throws: { error in
                (error as? GigaAMError)?.code == .invalidModel
            }
            try bytes.write(to: url)
        }
    }

    /// A transcriber reads its weights while it loads: recognition still works after the file is emptied.
    ///
    /// Runs in its own process, because MLX stops the process when a lazy tensor's file cannot be read.
    @Test
    func loadingReadsTheWeights() async {
        await #expect(processExitsWith: .success) {
            let samples = try Fixtures.recording("ru-short")
            let original = try await Transcriber(contentsOf: TinyModel("tiny-zapformer-ctc").directoryWithDetector())
            let expected = try await original.transcribe(samples: samples, sampleRate: 16_000)

            let directory = try TinyModel("tiny-zapformer-ctc").directoryWithDetector()
            let transcriber = try await Transcriber(contentsOf: directory)
            for weights in ["model.safetensors", "vad/model.safetensors"] {
                let handle = try FileHandle(forWritingTo: directory.appending(path: weights))
                try handle.truncate(atOffset: 0)
                try handle.close()
            }
            let transcript = try await transcriber.transcribe(samples: samples, sampleRate: 16_000)
            try FileManager.default.removeItem(at: directory)
            guard transcript == expected, !expected.segments.isEmpty else {
                exit(EXIT_FAILURE)
            }
        }
    }
}

/// A damage to a copy of a tiny model's weights.
enum Damage: String, CaseIterable, CustomTestStringConvertible, Sendable {
    case empty, garbage, cutHeader, cutData, hugeHeaderLength, offsetsPastTheEnd, shapeLargerThanItsBytes
    case unknownDtype, negativeDimension, overflowingShape, emptyTensorAboveInt32
    case repeatedTensor, repeatedOffsets, repeatedEscapedTensor

    static let source = "tiny/tiny-zapformer-ctc/model/model.safetensors"

    var testDescription: String {
        rawValue
    }

    /// Words the error must contain, for the damages that a download does not repair or that name a key.
    var message: String? {
        switch self {
        case .repeatedTensor, .repeatedEscapedTensor: "repeats the key \(Self.window)"
        case .repeatedOffsets: "repeats the key data_offsets"
        case .unknownDtype: "as F48, which this library version does not read"
        default: nil
        }
    }

    private static let window = "preprocessor.featurizer.0.spectrogram.window"

    /// A temporary file with this damage.
    func file() throws -> URL {
        let bytes = try Data(contentsOf: Fixtures.url(Self.source))
        let length = Int(bytes.prefix(8).reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) })
        let damaged: Data
        switch self {
        case .empty:
            damaged = Data()
        case .garbage:
            damaged = Data((0..<4096).map { UInt8(truncatingIfNeeded: $0 &* 2_654_435_761 >> 13) })
        case .cutHeader:
            damaged = bytes.prefix(8 + length / 2)
        case .cutData:
            damaged = bytes.prefix(8 + length + (bytes.count - 8 - length) / 2)
        case .hugeHeaderLength:
            damaged = Data([0, 0, 0, 0, 0, 0, 0, 0x80]) + bytes.dropFirst(8)
        case .offsetsPastTheEnd, .shapeLargerThanItsBytes, .unknownDtype, .negativeDimension, .overflowingShape,
            .emptyTensorAboveInt32:
            damaged = try editedHeader(bytes, length: length)
        case .repeatedTensor, .repeatedOffsets, .repeatedEscapedTensor:
            damaged = try repeatedHeader(bytes, length: length)
        }
        let url = FileManager.default.temporaryDirectory.appending(path: "damaged-\(UUID().uuidString).safetensors")
        try damaged.write(to: url)
        return url
    }

    /// An undamaged temporary copy of the fixture at `path`.
    static func copy(_ path: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "intact-\(UUID().uuidString).safetensors")
        try FileManager.default.copyItem(at: Fixtures.url(path), to: url)
        return url
    }

    /// The file with the entry of its window tensor edited, the header padded with spaces to its old length.
    ///
    /// The entry moves to a one-letter name, so that the edited header still fits.
    private func editedHeader(_ bytes: Data, length: Int) throws -> Data {
        var header = try #require(
            try JSONSerialization.jsonObject(with: bytes.subdata(in: 8..<8 + length)) as? [String: Any])
        let name = Self.window
        var entry = try #require(header[name] as? [String: Any])
        let offsets = try #require(entry["data_offsets"] as? [Int])
        switch self {
        case .offsetsPastTheEnd:
            let past = bytes.count - 8 - length
            entry["data_offsets"] = [past - offsets[1] + offsets[0] + 4, past + 4]
        case .shapeLargerThanItsBytes:
            entry["shape"] = [321]
        case .unknownDtype:
            entry["dtype"] = "F48"
        case .negativeDimension:
            entry["shape"] = [-320]
        case .emptyTensorAboveInt32:
            // No bytes, so only the dimension bound refuses it; MLX would read 2^32 + 320 as 320.
            entry["shape"] = [4_294_967_616, 0]
            entry["data_offsets"] = [offsets[0], offsets[0]]
        default:
            entry["shape"] = [Int.max, 4]
        }
        header[name] = nil
        header["w"] = entry
        let edited = try JSONSerialization.data(withJSONObject: header)
        try #require(edited.count <= length, "The edited header outgrew the original")
        return bytes.prefix(8) + edited + Data(repeating: 0x20, count: length - edited.count)
            + bytes.dropFirst(8 + length)
    }

    /// The file with the window tensor written twice, the copy that comes last pointing past the end of the data.
    ///
    /// The header grows; tensor offsets count from the end of the header, so no tensor moves.
    private func repeatedHeader(_ bytes: Data, length: Int) throws -> Data {
        var header = try #require(
            try JSONSerialization.jsonObject(with: bytes.subdata(in: 8..<8 + length)) as? [String: Any])
        let entry = try #require(header.removeValue(forKey: Self.window) as? [String: Any])
        let offsets = try #require(entry["data_offsets"] as? [Int])
        let dtype = try #require(entry["dtype"] as? String)
        let shape = try #require(entry["shape"] as? [Int])
        let past = bytes.count - 8 - length
        let fields = "\"dtype\":\"\(dtype)\",\"shape\":\(shape)"
        let intact = "\"data_offsets\":[\(offsets[0]),\(offsets[1])]"
        let outside = "\"data_offsets\":[\(past),\(past + offsets[1] - offsets[0])]"
        let entries =
            switch self {
            case .repeatedOffsets:
                "\"\(Self.window)\":{\(fields),\(intact),\(outside)}"
            case .repeatedEscapedTensor:
                // The second key spells the w of "window" as a JSON escape.
                "\"\(Self.window)\":{\(fields),\(intact)},"
                    + "\"\(Self.window.replacingOccurrences(of: "window", with: #"\u0077indow"#))\":"
                    + "{\(fields),\(outside)}"
            default:
                "\"\(Self.window)\":{\(fields),\(intact)},\"\(Self.window)\":{\(fields),\(outside)}"
            }
        let text = try JSONSerialization.data(withJSONObject: header).dropLast() + Data(",\(entries)}".utf8)
        let prefix = withUnsafeBytes(of: UInt64(text.count).littleEndian) { Data($0) }
        return prefix + text + bytes.dropFirst(8 + length)
    }
}

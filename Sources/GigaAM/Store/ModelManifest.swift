package import Foundation

/// The contents of `gigaam.json`, the description of a model directory that `tools/gigaam_tools/layout.py` writes.
package struct ModelManifest: Decodable, Sendable {
    /// The major format version this library reads.
    package static let formatVersion = 2

    /// The error for a directory written in another format: an older one needs a new conversion, a newer one a
    /// newer library.
    static func unsupportedVersion(_ version: Int) -> GigaAMError {
        let remedy =
            version > formatVersion
            ? "update this library to read it"
            : "convert the model again with the gigaam-convert of this library version"
        return GigaAMError(
            .invalidModel,
            "Unsupported model format version \(version); this library reads version \(formatVersion), so \(remedy)",
        )
    }

    package let formatVersion: Int
    package let identifier: String
    package let preprocessor: PreprocessorConfiguration
    package let encoder: EncoderConfiguration
    package let heads: [HeadConfiguration]
    /// The lookaheads the model streams with; empty for models that cannot stream.
    package let streamingContexts: [StreamingContext]
    /// The language conditioning of GigaAM Multilingual; `nil` for models without it.
    package let languageConditioning: LanguageConditioningConfiguration?

    /// Reads and checks the manifest of a model directory.
    package init(contentsOf url: URL) throws(GigaAMError) {
        self = try decodeManifest(contentsOf: url)
    }

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        formatVersion = try container.decode(Int.self, forKey: .formatVersion)
        guard formatVersion == Self.formatVersion else {
            throw Self.unsupportedVersion(formatVersion)
        }
        identifier = try container.decode(String.self, forKey: .identifier)
        preprocessor = try container.decode(PreprocessorConfiguration.self, forKey: .preprocessor)
        encoder = try container.decode(EncoderConfiguration.self, forKey: .encoder)
        heads = try container.decode([HeadConfiguration].self, forKey: .heads)
        let streaming = try container.decodeIfPresent(StreamingSection.self, forKey: .streaming)
        streamingContexts = streaming?.contexts ?? []
        languageConditioning = try container.decodeIfPresent(
            LanguageConditioningConfiguration.self,
            forKey: .languageConditioning,
        )
    }

    private enum CodingKeys: String, CodingKey {
        case formatVersion, identifier, preprocessor, encoder, heads, streaming, languageConditioning
    }

    private struct StreamingSection: Decodable {
        let contexts: [StreamingContext]
    }
}

/// One lookahead a model was trained to stream with.
package struct StreamingContext: Decodable, Sendable {
    /// The audio the model waits for after a frame before it decodes that frame, in milliseconds.
    package let futureContextMs: Int
    /// The encoder frames before a chunk that attention and the convolution module see.
    package let leftContext: Int

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        futureContextMs = try container.decode(Int.self, forKey: .futureContextMs)
        leftContext = try container.decode(Int.self, forKey: .leftContext)
        let longest = Int(RecognitionModel.longestSegment * 1000)
        try requireValid(
            (1...longest).contains(futureContextMs),
            "The streaming context of \(futureContextMs) ms is not positive or longer than a segment",
        )
        try requireValid(
            (0...largestModelSize).contains(leftContext),
            "The streaming left context of \(leftContext) frames is negative or above \(largestModelSize)",
        )
    }

    private enum CodingKeys: String, CodingKey {
        case futureContextMs, leftContext
    }
}

/// Decodes a manifest file written with snake-case keys; every failure is an `invalidModel` error.
func decodeManifest<Manifest: Decodable>(contentsOf url: URL) throws(GigaAMError) -> Manifest {
    let data: Data
    do {
        data = try Data(contentsOf: url)
    } catch {
        throw GigaAMError(.invalidModel, "Cannot read \(url.lastPathComponent)", underlyingError: error)
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
        return try decoder.decode(Manifest.self, from: data)
    } catch let error as GigaAMError {
        throw error
    } catch {
        throw GigaAMError(.invalidModel, "Cannot decode \(url.lastPathComponent)", underlyingError: error)
    }
}

/// Log-mel feature extraction.
///
/// The library computes the reference features without centering and with a transform as long as the window; it
/// rejects other settings, whose missing keys take the reference defaults. The window and the mel filters are
/// tensors of the model's weights.
package struct PreprocessorConfiguration: Decodable, Sendable {
    package let sampleRate: Int
    package let features: Int
    package let winLength: Int
    package let hopLength: Int

    /// Ten times the 320-sample window of every GigaAM model.
    static let maximumWindowLength = 4_096
    /// Eight times the 64 mel bands of every GigaAM model.
    static let maximumFeatures = 512

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = try container.decode(Int.self, forKey: .sampleRate)
        features = try container.decode(Int.self, forKey: .features)
        winLength = try container.decode(Int.self, forKey: .winLength)
        hopLength = try container.decode(Int.self, forKey: .hopLength)
        try requireValid(
            sampleRate > 0 && features > 0 && winLength > 0 && winLength.isMultiple(of: 2) && hopLength > 0,
            "The model's feature extraction has invalid sizes",
        )
        // Sizes no GigaAM model has are refused here, before loading compares them with the weights.
        try requireValid(
            winLength <= Self.maximumWindowLength && features <= Self.maximumFeatures && hopLength <= winLength,
            "The model's feature extraction is larger than any GigaAM model's",
        )
        let transformLength = try container.decodeIfPresent(Int.self, forKey: .nFft) ?? sampleRate / 40
        let centered = try container.decodeIfPresent(Bool.self, forKey: .center) ?? true
        try requireValid(
            transformLength == winLength && !centered,
            "This library version cannot compute the model's features",
        )
    }

    private enum CodingKeys: String, CodingKey {
        case sampleRate, features, winLength, hopLength, nFft, center
    }
}

/// Throws `invalidModel` with `message` unless `condition` holds.
func requireValid(_ condition: Bool, _ message: @autoclosure () -> String) throws(GigaAMError) {
    guard condition else {
        throw GigaAMError(.invalidModel, message())
    }
}

/// The largest layer size a manifest may declare.
///
/// Every GigaAM size is below 10,000. The bound keeps the products of three sizes that the loader computes far
/// from `Int` overflow, so a damaged manifest throws instead of trapping.
let largestModelSize = 1 << 16

/// The most layers one encoder stack or predictor may declare.
let mostModelLayers = 1 << 10

/// Throws ``GigaAMError/Code/invalidModel`` unless every size is in `1...largestModelSize`.
func requireSizes(_ sizes: [Int], of part: @autoclosure () -> String) throws(GigaAMError) {
    try requireValid(
        sizes.allSatisfy { (1...largestModelSize).contains($0) },
        "\(part()) has a size that is not positive or above \(largestModelSize)",
    )
}

/// Throws ``GigaAMError/Code/invalidModel`` unless `layers` is in `1...mostModelLayers`.
func requireLayers(_ layers: Int, of part: @autoclosure () -> String) throws(GigaAMError) {
    try requireValid(
        (1...mostModelLayers).contains(layers),
        "\(part()) has a layer count that is not positive or above \(mostModelLayers)",
    )
}

/// The encoder architecture and its hyperparameters.
package enum EncoderConfiguration: Decodable, Sendable {
    case conformer(ConformerConfiguration)
    /// The GigaAM v4 encoder.
    case zapformer(ZapformerConfiguration)
    /// An encoder this library version cannot run yet, by its reference class name.
    case unsupported(type: String)

    package init(from decoder: any Decoder) throws {
        let type = try decoder.container(keyedBy: TypeKey.self).decode(String.self, forKey: .type)
        switch type {
        case "ConformerEncoder":
            self = .conformer(try ConformerConfiguration(from: decoder))
        case "ZapformerEncoder":
            self = .zapformer(try ZapformerConfiguration(from: decoder))
        default:
            self = .unsupported(type: type)
        }
    }

    private enum TypeKey: String, CodingKey {
        case type
    }
}

/// The GigaAM v3 encoder: strided Conv1d subsampling and ConformerConfiguration layers with rotary attention.
package struct ConformerConfiguration: Decodable, Sendable {
    package let featIn: Int
    package let nLayers: Int
    package let dModel: Int
    package let subsKernelSize: Int
    package let subsamplingFactor: Int
    package let ffExpansionFactor: Int
    package let nHeads: Int
    package let posEmbMaxLen: Int
    package let convKernelSize: Int
    package let convNormType: ConvolutionNorm
    /// The rotary embedding base; the reference uses `pos_emb_max_len` unless `rope_base` is set.
    package let rotaryBase: Int

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try Self.require(container, .subsampling, equals: "conv1d")
        try Self.require(container, .selfAttentionModel, equals: "rotary")
        featIn = try container.decode(Int.self, forKey: .featIn)
        nLayers = try container.decode(Int.self, forKey: .nLayers)
        dModel = try container.decode(Int.self, forKey: .dModel)
        subsKernelSize = try container.decode(Int.self, forKey: .subsKernelSize)
        subsamplingFactor = try container.decode(Int.self, forKey: .subsamplingFactor)
        ffExpansionFactor = try container.decode(Int.self, forKey: .ffExpansionFactor)
        nHeads = try container.decode(Int.self, forKey: .nHeads)
        posEmbMaxLen = try container.decode(Int.self, forKey: .posEmbMaxLen)
        convKernelSize = try container.decode(Int.self, forKey: .convKernelSize)
        convNormType = try container.decode(ConvolutionNorm.self, forKey: .convNormType)
        rotaryBase = try container.decodeIfPresent(Int.self, forKey: .ropeBase) ?? posEmbMaxLen
        let rotatesInputs = try container.decodeIfPresent(Bool.self, forKey: .applyRopeBeforeProjections) ?? true
        guard rotatesInputs else {
            throw GigaAMError(.invalidModel, "Unsupported rotary embedding after the projections")
        }
        try requireSizes(
            [
                featIn, dModel, ffExpansionFactor, nHeads, posEmbMaxLen, subsKernelSize, subsamplingFactor,
                convKernelSize,
            ],
            of: "The Conformer",
        )
        try requireLayers(nLayers, of: "The Conformer")
        try requireValid(rotaryBase > 0, "The Conformer's rotary base is not positive")
        try requireValid(
            dModel.isMultiple(of: nHeads) && (dModel / nHeads).isMultiple(of: 2),
            "The Conformer's attention heads do not split its width into even rotary halves",
        )
        try requireValid(
            subsKernelSize > 0 && !subsKernelSize.isMultiple(of: 2) && convKernelSize > 0
                && !convKernelSize.isMultiple(of: 2),
            "The Conformer's convolution kernels are not odd",
        )
        try requireValid(
            subsamplingFactor > 0 && subsamplingFactor & (subsamplingFactor - 1) == 0,
            "The Conformer's subsampling factor is not a power of two",
        )
    }

    private static func require(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        equals expected: String,
    ) throws {
        let value = try container.decode(String.self, forKey: key)
        guard value == expected else {
            throw GigaAMError(.invalidModel, "Unsupported ConformerConfiguration \(key.stringValue) \(value)")
        }
    }

    private enum CodingKeys: String, CodingKey {
        case featIn, nLayers, dModel, subsampling, subsKernelSize, subsamplingFactor, ffExpansionFactor
        case selfAttentionModel, nHeads, posEmbMaxLen, convKernelSize, convNormType, ropeBase
        case applyRopeBeforeProjections
    }
}

/// The normalization inside a ConformerConfiguration convolution module.
package enum ConvolutionNorm: String, Decodable, Sendable {
    case layerNorm = "layer_norm"
    case batchNorm = "batch_norm"
}

/// One recognition head: its text style, decoder and vocabulary.
package struct HeadConfiguration: Decodable, Sendable {
    package let style: TranscriptStyle
    package let weightsPrefix: String
    package let tokenizer: Vocabulary.Kind
    package let vocabulary: [String]
    /// The text a SentencePiece tokenizer writes for its unknown piece; `nil` for its default, ` ⁇ `.
    package let unknownSurface: String?
    package let blankId: Int
    package let decoder: HeadDecoder

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        switch try container.decode(String.self, forKey: .style) {
        case "formatted":
            style = .formatted
        case "raw":
            style = .raw
        case let other:
            throw GigaAMError(.invalidModel, "Unsupported head style \(other)")
        }
        weightsPrefix = try container.decode(String.self, forKey: .weightsPrefix)
        tokenizer = try container.decode(Vocabulary.Kind.self, forKey: .tokenizer)
        vocabulary = try container.decode([String].self, forKey: .vocabulary)
        unknownSurface = try container.decodeIfPresent(String.self, forKey: .unknownSurface)
        blankId = try container.decode(Int.self, forKey: .blankId)
        switch try container.decode(String.self, forKey: .decoder) {
        case "ctc":
            self.decoder = .ctc(classes: try container.decode(Int.self, forKey: .numClasses))
        case "rnnt":
            self.decoder = .transducer(
                TransducerConfiguration(
                    prediction: try container.decode(PredictionConfiguration.self, forKey: .prediction),
                    joint: try container.decode(JointConfiguration.self, forKey: .joint),
                    maxSymbolsPerStep: try container.decode(Int.self, forKey: .maxSymbolsPerStep),
                )
            )
        case let other:
            throw GigaAMError(.invalidModel, "Unsupported decoder \(other)")
        }
        guard blankId == vocabulary.count, blankId + 1 == self.decoder.classes else {
            throw GigaAMError(.invalidModel, "The \(style) head's classes do not match its vocabulary")
        }
        if case .transducer(let transducer) = self.decoder {
            try transducer.validate()
        }
    }

    private enum CodingKeys: String, CodingKey {
        case style, weightsPrefix, tokenizer, vocabulary, unknownSurface, blankId, decoder, numClasses, prediction
        case joint, maxSymbolsPerStep
    }
}

/// A greedy decoder and the sizes of its layers.
package enum HeadDecoder: Sendable {
    case ctc(classes: Int)
    case transducer(TransducerConfiguration)

    /// The number of output classes, the vocabulary and blank.
    package var classes: Int {
        switch self {
        case .ctc(let classes):
            classes
        case .transducer(let transducer):
            transducer.prediction.numClasses
        }
    }
}

/// A transducer's networks and its greedy decoding limit.
package struct TransducerConfiguration: Sendable {
    package let prediction: PredictionConfiguration
    package let joint: JointConfiguration
    /// The most symbols greedy decoding emits on one frame.
    package let maxSymbolsPerStep: Int

    /// Checks that every size is positive and that the joint network takes the prediction network's output.
    func validate() throws(GigaAMError) {
        try requireSizes(
            [prediction.predHidden, prediction.numClasses, joint.encHidden, joint.jointHidden],
            of: "The transducer",
        )
        try requireLayers(prediction.predRnnLayers, of: "The transducer's predictor")
        try requireValid(maxSymbolsPerStep > 0, "The transducer's symbol limit is not positive")
        try requireValid(
            joint.predHidden == prediction.predHidden && joint.numClasses == prediction.numClasses,
            "The transducer's joint network does not fit its prediction network",
        )
    }
}

/// The transducer prediction network.
package struct PredictionConfiguration: Decodable, Sendable {
    package let predHidden: Int
    package let predRnnLayers: Int
    package let numClasses: Int
}

/// The transducer joint network.
package struct JointConfiguration: Decodable, Sendable {
    package let encHidden: Int
    package let predHidden: Int
    package let jointHidden: Int
    package let numClasses: Int
}

import Foundation

/// The GigaAM v4 encoder: a Conv2d front end and stacks of Zapformer layers at different frame rates.
///
/// The library runs the offline path of the reference `ZapformerEncoder`, full attention over the whole segment.
/// It refuses configurations whose offline path differs: causal attention outside dual mode and a non-causal front
/// end, which no GigaAM checkpoint has.
package struct ZapformerConfiguration: Decodable, Sendable {
    /// Mel bands of the input features.
    package let inChannels: Int
    /// Output channels of the three front-end convolutions.
    package let frontendChannels: [Int]
    /// The width of the front end's output and of every stack's residual stream.
    package let embedDim: Int
    /// The length of the rotary tables stored in the weights.
    package let maxSeqLen: Int
    /// The stacks in the order they run.
    package let stacks: [ZapformerStackConfiguration]
    /// The attention window of each trained chunk size in front-end frames, as dual-mode checkpoints pair
    /// `chunk_size` with `window_size`.
    package let attentionWindows: [Int: AttentionWindow]
    /// The activation of the front end, the feed-forward modules and the convolution modules.
    package let activation: ZapformerActivation

    /// The reference `ZapformerEncoder` default.
    private static let defaultMaxSeqLen = 10_000

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try Self.requireFullContextPath(container)
        let activation = try Self.activation(container)
        self.activation = activation
        inChannels = try container.decode(Int.self, forKey: .inChannels)
        frontendChannels = try Self.sizes(container, .frontendChannels, count: 3)
        let downsampling = try Self.sizes(container, .downsamplingFactor, count: nil)
        let count = downsampling.count
        let widths = try Self.sizes(container, .encoderDim, count: count)
        let layers = try Self.sizes(container, .numEncoderLayers, count: count)
        let heads = try Self.sizes(container, .numHeads, count: count)
        let valueDims = try Self.sizes(container, .valueHeadDim, count: count)
        let multiples = try Self.sizes(container, .feedforwardMultiple, count: count)
        let kernels = try Self.sizes(container, .convParams, count: count)
        let queryList = try Self.list(container, .queryHeadDim)
        let queryDims =
            queryList.isEmpty
            ? zip(widths, heads).map { width, heads in heads > 0 ? width / heads : 0 }
            : Self.broadcast(queryList, count: count)
        embedDim = try container.decodeIfPresent(Int.self, forKey: .embedDim) ?? widths.first ?? 0
        maxSeqLen = try container.decodeIfPresent(Int.self, forKey: .maxSeqLen) ?? Self.defaultMaxSeqLen
        attentionWindows = try Self.attentionWindows(container)

        try requireValid(
            count > 0
                && [widths, layers, heads, valueDims, multiples, kernels, queryDims].allSatisfy { $0.count == count },
            "The Zapformer's stacks have lists of different lengths",
        )
        try requireValid(frontendChannels.count == 3, "The Zapformer front end does not have three convolutions")
        try requireSizes([inChannels, embedDim, maxSeqLen] + frontendChannels, of: "The Zapformer")
        // The front end's three convolutions with kernel 3 need at least that many bands, and two of them halve.
        try requireValid(inChannels >= 7, "The Zapformer front end has too few input features")
        let largestFactor = downsampling.max() ?? 1
        stacks = try (0..<count).map { index throws(GigaAMError) in
            let stack = ZapformerStackConfiguration(
                downsampling: downsampling[index],
                width: widths[index],
                layers: layers[index],
                heads: heads[index],
                queryDim: queryDims[index],
                valueDim: valueDims[index],
                feedForwardMultiple: multiples[index],
                convolutionKernel: kernels[index],
                activation: activation,
            )
            try stack.validate(largestFactor: largestFactor)
            return stack
        }
    }

    /// The reference activation, `swish` when the configuration names none.
    private static func activation(_ container: KeyedDecodingContainer<CodingKeys>) throws -> ZapformerActivation {
        let name = try container.decodeIfPresent(String.self, forKey: .activation) ?? "swish"
        switch name.lowercased() {
        case "silu":
            return .silu
        case "swish":
            return .swish
        default:
            throw GigaAMError(.invalidModel, "Unsupported Zapformer activation \(name)")
        }
    }

    /// Throws unless the offline path of the reference is full attention through the causal front end.
    private static func requireFullContextPath(_ container: KeyedDecodingContainer<CodingKeys>) throws {
        try requireValid(
            !(try container.decodeIfPresent(Bool.self, forKey: .flashAttn) ?? false),
            "Unsupported Zapformer flash attention",
        )
        try requireValid(
            try container.decodeIfPresent(Bool.self, forKey: .causalFrontend) ?? false,
            "Unsupported non-causal Zapformer front end",
        )
        // Dual-mode checkpoints run full attention offline; others keep their training chunks.
        let dualMode = try container.decodeIfPresent(Bool.self, forKey: .dualMode) ?? false
        if !dualMode, try container.decodeIfPresent(Bool.self, forKey: .causal) ?? false {
            let chunk = try list(container, .chunkSize)
            try requireValid(
                chunk.count <= 1 && chunk.allSatisfy { $0 <= 0 },
                "Unsupported Zapformer chunked attention",
            )
        }
    }

    /// The windows of dual-mode chunk sizes; `window_size` is one `[left, right]` pair for every chunk size or a list
    /// of pairs in the order of `chunk_size`.
    private static func attentionWindows(
        _ container: KeyedDecodingContainer<CodingKeys>
    ) throws -> [Int: AttentionWindow] {
        guard try container.decodeIfPresent(Bool.self, forKey: .dualMode) ?? false else {
            return [:]
        }
        let chunks = try list(container, .chunkSize)
        let pairs: [[Int]]
        if let single = try? container.decode([Int].self, forKey: .windowSize) {
            pairs = Array(repeating: single, count: chunks.count)
        } else {
            pairs = try container.decodeIfPresent([[Int]].self, forKey: .windowSize) ?? []
        }
        try requireValid(
            pairs.isEmpty || (pairs.count == chunks.count && pairs.allSatisfy { $0.count == 2 }),
            "The Zapformer's window_size does not pair with its chunk_size",
        )
        // -1 leaves a side of the window open.
        try requireValid(
            pairs.joined().allSatisfy { (-1...largestModelSize).contains($0) },
            "The Zapformer's window_size has an edge below -1 or above \(largestModelSize)",
        )
        var windows: [Int: AttentionWindow] = [:]
        for (chunk, pair) in zip(chunks, pairs) where chunk > 0 {
            windows[chunk] = AttentionWindow(left: pair[0], right: pair[1])
        }
        return windows
    }

    /// Reads a required size list, a single value standing for every one of `count` stacks unless `count` is nil.
    private static func sizes(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        count: Int?,
    ) throws -> [Int] {
        let values = try list(container, key)
        guard !values.isEmpty else {
            throw GigaAMError(.invalidModel, "The Zapformer lacks \(key.stringValue)")
        }
        return count.map { broadcast(values, count: $0) } ?? values
    }

    /// One value repeated for every one of `count` stacks, as `_zap_tuple` widens it.
    private static func broadcast(_ values: [Int], count: Int) -> [Int] {
        values.count == 1 ? Array(repeating: values[0], count: count) : values
    }

    /// Reads a reference size list: a comma-separated string, one integer or an array, as `_zap_tuple` takes it.
    ///
    /// A missing key reads as an empty list.
    private static func list(_ container: KeyedDecodingContainer<CodingKeys>, _ key: CodingKeys) throws -> [Int] {
        guard container.contains(key), try !container.decodeNil(forKey: key) else {
            return []
        }
        if let text = try? container.decode(String.self, forKey: key) {
            let values = text.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard !values.isEmpty, values.allSatisfy({ $0 != nil }) else {
                throw GigaAMError(.invalidModel, "The Zapformer's \(key.stringValue) is not a list of integers")
            }
            return values.compactMap(\.self)
        }
        if let value = try? container.decode(Int.self, forKey: key) {
            return [value]
        }
        return try container.decode([Int].self, forKey: key)
    }

    private enum CodingKeys: String, CodingKey {
        case inChannels, frontendChannels, downsamplingFactor, embedDim, encoderDim, numEncoderLayers, queryHeadDim
        case valueHeadDim, numHeads, feedforwardMultiple, convParams, causal, causalFrontend, chunkSize, maxSeqLen
        case dualMode, activation, flashAttn, windowSize
    }
}

/// One stack of Zapformer layers, run at `1 / downsampling` of the front end's frame rate.
package struct ZapformerStackConfiguration: Sendable {
    /// Front-end frames merged into one frame of this stack.
    package let downsampling: Int
    /// The width of the layers between the stack's input and output projections.
    package let width: Int
    /// The number of layers.
    package let layers: Int
    /// Attention heads per layer.
    package let heads: Int
    /// The size of a head's queries and keys, rotated in pairs.
    package let queryDim: Int
    /// The size of a head's values.
    package let valueDim: Int
    /// The hidden width of a feed-forward module in multiples of the layer width.
    package let feedForwardMultiple: Int
    /// The depthwise kernel of the convolution module; 0 means layers without convolution and second feed-forward.
    package let convolutionKernel: Int
    /// The activation of the feed-forward and convolution modules.
    package let activation: ZapformerActivation

    fileprivate func validate(largestFactor: Int) throws(GigaAMError) {
        try requireSizes(
            [downsampling, width, heads, queryDim, valueDim, feedForwardMultiple],
            of: "A Zapformer stack",
        )
        try requireLayers(layers, of: "A Zapformer stack")
        try requireValid(queryDim.isMultiple(of: 2), "A Zapformer stack's rotary query size is not even")
        try requireValid(
            convolutionKernel == 0
                || (1...largestModelSize).contains(convolutionKernel) && !convolutionKernel.isMultiple(of: 2),
            "A Zapformer stack's convolution kernel is neither 0 nor odd up to \(largestModelSize)",
        )
        try requireValid(
            largestFactor.isMultiple(of: downsampling),
            "A Zapformer stack's downsampling does not divide the largest one",
        )
    }
}

/// The keys a query sees beside its own chunk: from `left` frames before it to `right` frames after it; -1 leaves
/// that side open, and -1 on both sides adds nothing.
package struct AttentionWindow: Equatable, Sendable {
    package let left: Int
    package let right: Int
}

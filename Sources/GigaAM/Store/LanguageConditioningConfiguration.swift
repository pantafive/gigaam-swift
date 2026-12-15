import Foundation

/// The language conditioning of GigaAM Multilingual: a language embedding that scales and shifts the output of
/// some encoder layers (FiLM) and feeds a late-fusion network after the encoder.
///
/// The library conditions on the app's language hint, or on the model's default tag, which for the published
/// checkpoints is the automatic slot.
package struct LanguageConditioningConfiguration: Decodable, Sendable {
    /// The language codes in slot order; slot 0 is the automatic language.
    package let languages: [String]
    /// Rows of the embedding table.
    package let numSlots: Int
    /// The width of a language embedding.
    package let embeddingDim: Int
    /// The tag the reference uses without a language: `nil` means the automatic slot.
    package let defaultTag: String?
    /// The FiLM settings, or `nil` when the encoder layers are not conditioned.
    package let film: FiLMConfiguration?
    /// The late-fusion settings, or `nil` when the encoder output is not conditioned.
    package let lateFusion: LateFusionConfiguration?

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        languages = try container.decode([String].self, forKey: .languages)
        numSlots = try container.decode(Int.self, forKey: .numSlots)
        embeddingDim = try container.decode(Int.self, forKey: .embeddingDim)
        defaultTag = try container.decodeIfPresent(String.self, forKey: .defaultTag)
        let film = try container.decodeIfPresent(FiLMConfiguration.self, forKey: .film)
        self.film = film?.enabled == true ? film : nil
        let fusion = try container.decodeIfPresent(LateFusionConfiguration.self, forKey: .lateFusion)
        lateFusion = fusion?.enabled == true ? fusion : nil
        try requireSizes([numSlots, embeddingDim], of: "The language conditioning")
        try requireValid(languages.count < numSlots, "The language conditioning has more languages than slots")
    }

    /// The slot weights of `defaultTag`; an empty tag means the automatic slot, as in the reference.
    package func defaultSlots() throws(GigaAMError) -> [Float] {
        do {
            return try slots(of: defaultTag.flatMap { $0.isEmpty ? nil : $0 } ?? "auto")
        } catch {
            throw GigaAMError(.invalidModel, "The model's default language tag is invalid", underlyingError: error)
        }
    }

    /// The slot weights of `tag` as the reference `LanguageEmbedding` reads it.
    ///
    /// A tag is codes joined by `-`, or a JSON list of such tags. Each distinct code weighs the same, and the weights
    /// sum to 1. A tag with an unknown code or no code throws ``GigaAMError/Code/unsupportedLanguage``.
    package func slots(of tag: String) throws(GigaAMError) -> [Float] {
        var codes: [Substring] = []
        for value in try Self.values(of: tag) {
            let joined = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            for code in joined.split(separator: "-", omittingEmptySubsequences: false) where !codes.contains(code) {
                codes.append(code)
            }
        }
        var slots: [String: Int] = ["auto": 0]
        for (index, code) in languages.enumerated() {
            slots[code] = index + 1
        }
        var weights = [Float](repeating: 0, count: numSlots)
        for code in codes {
            let name = code.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let slot = slots[name == "kz" ? "kk" : name] else {
                throw GigaAMError(.unsupportedLanguage, "The language tag \(tag) has the unknown code \(name)")
            }
            weights[slot] += 1
        }
        guard !codes.isEmpty else {
            throw GigaAMError(.unsupportedLanguage, "The language tag \(tag) has no code")
        }
        let total = weights.reduce(0, +)
        return weights.map { $0 / total }
    }

    /// The tags in `tag`, which is one tag or a JSON list of tags.
    private static func values(of tag: String) throws(GigaAMError) -> [String] {
        guard tag.hasPrefix("[") else {
            return [tag]
        }
        do {
            return try JSONDecoder().decode([String].self, from: Data(tag.utf8))
        } catch {
            throw GigaAMError(
                .unsupportedLanguage,
                "The language tag \(tag) is not a JSON list of tags",
                underlyingError: error,
            )
        }
    }

    /// The encoder layers, counted across stacks, whose output FiLM conditions, given `layers` in all.
    package func filmLayers(of layers: Int) throws(GigaAMError) -> [Int] {
        guard let film else {
            return []
        }
        switch film.placement {
        case "all":
            return Array(0..<layers)
        case "custom":
            let chosen = film.layers
            try requireValid(chosen.allSatisfy { (0..<layers).contains($0) }, "A FiLM layer is outside the encoder")
            return chosen
        case "every_n":
            try requireSizes([film.everyN], of: "The FiLM placement")
            return Array(stride(from: film.everyN - 1, to: layers, by: film.everyN))
        default:
            throw GigaAMError(.invalidModel, "Unsupported FiLM placement \(film.placement)")
        }
    }

    private enum CodingKeys: String, CodingKey {
        case languages, numSlots, embeddingDim, defaultTag, film, lateFusion
    }
}

/// Where FiLM conditions the encoder: every `everyN`-th layer, every layer or the listed `layers`.
package struct FiLMConfiguration: Decodable, Sendable {
    let enabled: Bool
    let everyN: Int
    let placement: String
    let layers: [Int]

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        everyN = try container.decodeIfPresent(Int.self, forKey: .everyN) ?? 4
        placement = try container.decodeIfPresent(String.self, forKey: .placement) ?? "every_n"
        layers = try container.decodeIfPresent([Int].self, forKey: .layers) ?? []
    }

    private enum CodingKeys: String, CodingKey {
        case enabled, everyN, placement, layers
    }
}

/// The network after the encoder: a ReLU MLP over each frame joined with the embedding, added to the frame.
package struct LateFusionConfiguration: Decodable, Sendable {
    let enabled: Bool
    let hidden: Int

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        hidden = try container.decodeIfPresent(Int.self, forKey: .hidden) ?? 2048
        let activation = try container.decodeIfPresent(String.self, forKey: .activation) ?? "relu"
        let fusion = try container.decodeIfPresent(String.self, forKey: .fusion) ?? "mlp"
        try requireValid(activation == "relu", "Unsupported late-fusion activation \(activation)")
        try requireValid(fusion == "mlp", "Unsupported late fusion \(fusion)")
        try requireSizes([hidden], of: "The late fusion")
    }

    private enum CodingKeys: String, CodingKey {
        case enabled, hidden, activation, fusion
    }
}

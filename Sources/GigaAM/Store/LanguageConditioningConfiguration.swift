import Foundation

/// The language conditioning of GigaAM Multilingual: a language embedding that scales and shifts the output of
/// some encoder layers (FiLM) and feeds a late-fusion network after the encoder.
///
/// The library conditions on the model's default tag, which for the published checkpoints is the automatic slot.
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

    /// The slot weights of `defaultTag` as the reference `LanguageEmbedding` reads a tag: codes joined by `-`, each
    /// weighing the same, normalized to sum 1.
    package func defaultSlots() throws(GigaAMError) -> [Float] {
        var slots: [String: Int] = ["auto": 0]
        for (index, code) in languages.enumerated() {
            slots[code] = index + 1
        }
        var weights = [Float](repeating: 0, count: numSlots)
        for code in (defaultTag ?? "auto").lowercased().split(separator: "-") {
            let name = code.trimmingCharacters(in: .whitespaces)
            guard let slot = slots[name == "kz" ? "kk" : name] else {
                throw GigaAMError(.invalidModel, "The default language tag has the unknown code \(name)")
            }
            weights[slot] += 1
        }
        let total = weights.reduce(0, +)
        try requireValid(total > 0, "The default language tag is empty")
        return weights.map { $0 / total }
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

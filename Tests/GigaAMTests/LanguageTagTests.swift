import Foundation
import Testing

@testable import GigaAM

/// Language tags read as the reference `LanguageEmbedding._vector` reads them; the expected weights are its output.
struct LanguageTagTests {
    @Test(
        arguments: [
            ("ru-en-ru", [0, 0.5, 0.5, 0]),
            (#"["ru", "en-kz"]"#, [0, 1.0 / 3, 1.0 / 3, 1.0 / 3]),
            (" RU - en ", [0, 0.5, 0.5, 0]),
            // The reference drops repeated codes before it trims them.
            ("ru- ru-en", [0, 2.0 / 3, 1.0 / 3, 0]),
            ("auto", [1, 0, 0, 0]),
            ("kz", [0, 0, 0, 1]),
        ] as [(String, [Float])]
    )
    func tagsWeighTheirDistinctCodes(tag: String, slots: [Float]) throws {
        let weights = try Self.configuration(defaultTag: nil).slots(of: tag)

        #expect(zip(weights, slots).allSatisfy { abs($0 - $1) < 1e-6 }, "\(weights)")
    }

    @Test(arguments: ["ru--en", "xx", "[1]", "[]", "[ru]"])
    func malformedTagsAreUnsupported(tag: String) throws {
        let configuration = try Self.configuration(defaultTag: nil)

        #expect { try configuration.slots(of: tag) } throws: { error in
            (error as? GigaAMError)?.code == .unsupportedLanguage
        }
    }

    @Test
    func aMalformedDefaultTagIsAnInvalidModel() throws {
        let configuration = try Self.configuration(defaultTag: "xx")

        #expect { try configuration.defaultSlots() } throws: { error in
            (error as? GigaAMError)?.code == .invalidModel
        }
    }

    @Test(arguments: [nil, ""] as [String?])
    func aMissingOrEmptyDefaultTagIsAutomatic(defaultTag: String?) throws {
        #expect(try Self.configuration(defaultTag: defaultTag).defaultSlots() == [1, 0, 0, 0])
    }

    /// The conditioning of the tiny model with `defaultTag`, which must need no JSON escaping.
    private static func configuration(defaultTag: String?) throws -> LanguageConditioningConfiguration {
        let tag = defaultTag.map { "\"\($0)\"" } ?? "null"
        let json = """
            {"languages": ["ru", "en", "kk"], "num_slots": 4, "embedding_dim": 8, "default_tag": \(tag)}
            """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(LanguageConditioningConfiguration.self, from: Data(json.utf8))
    }
}

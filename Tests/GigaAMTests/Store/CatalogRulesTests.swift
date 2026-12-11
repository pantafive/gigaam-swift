import Foundation
import Testing

@testable import GigaAM

/// Checks the releases the library pins, and the rules themselves on releases that break one rule each.
struct CatalogRulesTests {
    @Test
    func everyPinnedReleaseFollowsTheRules() {
        for (key, release) in ModelCatalog.releases {
            #expect(CatalogRules.problems(of: release, key: key).isEmpty, "\(key)")
        }
    }

    @Test
    func everyModelHasARelease() {
        for model in GigaAMModel.allCases {
            #expect(model.release != nil, "\(model)")
        }
    }

    @Test
    func aReleaseWithTheLoadersFilesFollowsTheRules() {
        #expect(CatalogRules.problems(of: Breach.valid, key: "v4-rnnt").isEmpty)
    }

    @Test(arguments: Breach.allCases)
    func aBrokenRuleIsReported(breach: Breach) {
        let problems = CatalogRules.problems(of: breach.release)

        #expect(problems.count == 1, "\(problems)")
        #expect(problems.allSatisfy { $0.contains(breach.problem) }, "\(problems)")
    }

    @Test
    func aCatalogKeyMustBeTheIdentifier() {
        let problems = CatalogRules.problems(of: Breach.valid, key: "v4-ctc")

        #expect(problems == ["the key v4-ctc differs from the identifier v4-rnnt"])
    }

    @Test
    func aCatalogKeyMustNameAModel() {
        let problems = CatalogRules.problems(of: Breach.valid.with(identifier: "v2-rnnt"), key: "v2-rnnt")

        #expect(problems == ["no model has the identifier v2-rnnt"])
    }
}

/// The rules of a pinned release: paths the store and the server resolve to where the catalog means, and the files the
/// loader reads.
enum CatalogRules {
    static let loaderFiles: Set<String> = [
        "gigaam.json", "model.safetensors", "vad/gigaam.json", "vad/model.safetensors",
    ]
    private static let componentCharacters = CharacterSet(
        charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    private static let digestCharacters = CharacterSet(charactersIn: "0123456789abcdef")

    /// The rules that the catalog entry stored under `key` breaks.
    static func problems(of release: ModelRelease, key: String) -> [String] {
        var problems = problems(of: release)
        if release.identifier != key {
            problems.append("the key \(key) differs from the identifier \(release.identifier)")
        }
        if GigaAMModel(identifier: key) == nil {
            problems.append("no model has the identifier \(key)")
        }
        return problems
    }

    /// The rules that `release` breaks, as sentences naming the offending value.
    static func problems(of release: ModelRelease) -> [String] {
        var problems: [String] = []
        // The store directory is <identifier>/<revision>, and removing a release deletes it.
        for (name, value) in [("identifier", release.identifier), ("revision", release.revision)]
        where !isComponent(value) {
            problems.append("the \(name) \(value) is not one path component")
        }
        let base = release.baseURL
        if base.scheme != "https" || (base.host() ?? "").isEmpty || base.query() != nil || base.fragment() != nil {
            problems.append("the base URL \(base) is not HTTPS without a query and a fragment")
        }
        var paths: Set<String> = []
        for file in release.files {
            let components = file.path.split(separator: "/", omittingEmptySubsequences: false)
            if !components.allSatisfy({ isComponent(String($0)) }) {
                problems.append("the path \(file.path) is not relative path components")
            }
            // The default APFS volume ignores case, so two such paths are one file.
            if !paths.insert(file.path.lowercased()).inserted {
                problems.append("the path \(file.path) repeats")
            }
            if file.sha256.count != 64 || !file.sha256.unicodeScalars.allSatisfy(digestCharacters.contains) {
                problems.append("the digest \(file.sha256) of \(file.path) is not 64 lowercase hexadecimal digits")
            }
            if file.size <= 0 {
                problems.append("the size \(file.size) of \(file.path) is not positive")
            }
        }
        let missing = loaderFiles.subtracting(release.files.map(\.path))
        if !missing.isEmpty {
            problems.append("the release lacks \(missing.sorted())")
        }
        return problems
    }

    private static func isComponent(_ value: String) -> Bool {
        !value.isEmpty && value != "." && value != ".."
            && value.unicodeScalars.allSatisfy(componentCharacters.contains)
    }
}

/// A release that breaks one rule.
enum Breach: String, CaseIterable, Sendable, CustomTestStringConvertible {
    case parentRevision
    case nestedIdentifier
    case plainHTTP
    case query
    case parentPath
    case absolutePath
    case emptyComponent
    case percentEscape
    case caseOnlyDuplicate
    case uppercaseDigest
    case shortDigest
    case emptyFile
    case missingDetector

    static let valid = ModelRelease(
        identifier: "v4-rnnt",
        revision: "0123abc",
        baseURL: URL(string: "https://models.example/gigaam/v4-rnnt") ?? URL(filePath: "/"),
        files: Set(["LICENSE", "SOURCE.json"]).union(CatalogRules.loaderFiles).sorted().map(Self.file),
    )

    var testDescription: String {
        rawValue
    }

    var release: ModelRelease {
        let valid = Self.valid
        switch self {
        case .parentRevision:
            return ModelRelease(identifier: "v4-rnnt", revision: "..", baseURL: valid.baseURL, files: valid.files)
        case .nestedIdentifier:
            return valid.with(identifier: "v4/rnnt")
        case .plainHTTP:
            return valid.with(baseURL: "http://models.example/gigaam/v4-rnnt")
        case .query:
            return valid.with(baseURL: "https://models.example/gigaam/v4-rnnt?revision=1")
        case .parentPath:
            return valid.adding(Self.file("vad/../../escape"))
        case .absolutePath:
            return valid.adding(Self.file("/escape"))
        case .emptyComponent:
            return valid.adding(Self.file("vad//escape"))
        case .percentEscape:
            return valid.adding(Self.file("vad%2F..%2Fescape"))
        case .caseOnlyDuplicate:
            return valid.adding(Self.file("Model.safetensors"))
        case .uppercaseDigest:
            return valid.adding(ModelRelease.File(path: "notes", size: 1, sha256: String(repeating: "A", count: 64)))
        case .shortDigest:
            return valid.adding(ModelRelease.File(path: "notes", size: 1, sha256: "abc"))
        case .emptyFile:
            return valid.adding(ModelRelease.File(path: "notes", size: 0, sha256: String(repeating: "a", count: 64)))
        case .missingDetector:
            return ModelRelease(
                identifier: "v4-rnnt", revision: valid.revision, baseURL: valid.baseURL,
                files: valid.files.filter { $0.path != "vad/model.safetensors" }, )
        }
    }

    var problem: String {
        switch self {
        case .parentRevision: "revision .."
        case .nestedIdentifier: "identifier v4/rnnt"
        case .plainHTTP, .query: "base URL"
        case .parentPath, .absolutePath, .emptyComponent, .percentEscape: "is not relative path components"
        case .caseOnlyDuplicate: "Model.safetensors repeats"
        case .uppercaseDigest, .shortDigest: "hexadecimal"
        case .emptyFile: "is not positive"
        case .missingDetector: "lacks [\"vad/model.safetensors\"]"
        }
    }

    private static func file(_ path: String) -> ModelRelease.File {
        ModelRelease.File(path: path, size: 1, sha256: String(repeating: "a", count: 64))
    }
}

extension ModelRelease {
    fileprivate func with(identifier: String) -> ModelRelease {
        ModelRelease(identifier: identifier, revision: revision, baseURL: baseURL, files: files)
    }

    fileprivate func with(baseURL: String) -> ModelRelease {
        ModelRelease(
            identifier: identifier, revision: revision, baseURL: URL(string: baseURL) ?? self.baseURL, files: files, )
    }

    fileprivate func adding(_ file: File) -> ModelRelease {
        ModelRelease(identifier: identifier, revision: revision, baseURL: baseURL, files: files + [file])
    }
}

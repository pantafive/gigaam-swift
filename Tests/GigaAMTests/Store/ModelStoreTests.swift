import CryptoKit
import Foundation
import Testing

@testable import GigaAM

/// Downloads through a stubbed network that serves files from `StubServer`.
@Suite(.serialized, .timeLimit(.minutes(1)))
struct ModelStoreTests {
    @Test
    func downloadVerifiesEveryFileAndLoads() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        let progress = ProgressLog()

        try await store.downloader.download(release, progress: progress.record)

        #expect(store.downloader.isDownloaded(release))
        for (path, data) in TinyRelease.files {
            #expect(try Data(contentsOf: store.downloader.url(of: release).appending(path: path)) == data, "\(path)")
        }
        let completed = progress.values.map(\.completedBytes)
        #expect(completed.first == 0)
        #expect(completed.last == release.size)
        #expect(completed.count >= release.files.count + 1, "progress arrives with every file")
        #expect(zip(completed, completed.dropFirst()).allSatisfy { $0 <= $1 })
        #expect(progress.values.allSatisfy { $0.totalBytes == release.size })
        #expect(try store.leftovers().isEmpty)
        _ = try await Transcriber(contentsOf: store.downloader.url(of: release))
    }

    @Test
    func aDownloadedReleaseIsNotDownloadedAgain() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        try await store.downloader.download(release) { _ in }
        StubServer.shared.withdraw(release)

        try await store.downloader.download(release) { _ in }

        #expect(store.downloader.isDownloaded(release))
    }

    @Test
    func aRedirectToAnotherHTTPSHostIsFollowed() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, redirectingTo: "https")

        try await store.downloader.download(release) { _ in }

        #expect(store.downloader.isDownloaded(release))
    }

    @Test
    func aRedirectToHTTPIsRefused() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, redirectingTo: "http")

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            let error = error as? GigaAMError
            return error?.code == .downloadFailed && error?.message.contains("not an HTTPS URL") == true
        }

        #expect(!store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func aDownloadRemovesTemporaryDirectoriesThatWroteNothingForAnHour() async throws {
        let store = try TemporaryStore()
        let stale = store.downloader.directory.appending(path: ".download-stale")
        let fresh = store.downloader.directory.appending(path: ".download-fresh")
        for staging in [stale, fresh] {
            try FileManager.default.createDirectory(
                at: staging.appending(path: "vad"), withIntermediateDirectories: true, )
            try Data(count: 8).write(to: staging.appending(path: "vad/model.safetensors"))
        }
        let old = Date.now - 2 * 60 * 60
        for item in ["", "vad", "vad/model.safetensors"] {
            try FileManager.default.setAttributes(
                [.modificationDate: old], ofItemAtPath: stale.appending(path: item).path, )
        }
        let release = try StubServer.shared.publish(TinyRelease.files)

        try await store.downloader.download(release) { _ in }

        #expect(try store.leftovers() == [".download-fresh"])
    }

    @Test
    func aWrongDigestLeavesNothingBehind() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, damaging: "vad/model.safetensors")

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            (error as? GigaAMError)?.code == .checksumMismatch
        }

        #expect(!store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func aLongerBodyIsCutOffAtThePinnedSize() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(
            TinyRelease.files, padding: "model.safetensors", announcesLength: false, )
        let progress = ProgressLog()

        await #expect { try await store.downloader.download(release, progress: progress.record) } throws: { error in
            let error = error as? GigaAMError
            return error?.code == .checksumMismatch && error?.message.contains("more than") == true
        }

        #expect(progress.values.allSatisfy { $0.completedBytes <= $0.totalBytes })
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func aWrongAnnouncedLengthIsRefusedBeforeTheBody() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, padding: "model.safetensors")

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            let error = error as? GigaAMError
            return error?.code == .checksumMismatch && error?.message.contains("announced") == true
        }

        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func aServerErrorIsADownloadFailure() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, failing: "vad/model.safetensors")

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            let error = error as? GigaAMError
            return error?.code == .downloadFailed && error?.message.contains("HTTP status 503") == true
        }

        #expect(!store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    /// A complete download whose revision cannot be renamed into a read-only model directory deletes its files.
    @Test
    func aRevisionThatCannotMoveIntoPlaceIsAStorageFailure() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        let model = store.downloader.url(of: release).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: model.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: model.path) }

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            (error as? GigaAMError)?.code == .storageFailed
        }

        #expect(!store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func aMissingFileIsADownloadFailure() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        StubServer.shared.withdraw(release, path: "gigaam.json")

        await #expect { try await store.downloader.download(release) { _ in } } throws: { error in
            (error as? GigaAMError)?.code == .downloadFailed
        }

        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func cancellingADownloadLeavesNothingBehind() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files, stallingAfterFirstChunk: true)
        let started = AsyncStream.makeStream(of: Void.self)
        let download = Task {
            // Ends the wait below also when the download fails before its first byte.
            defer { started.continuation.finish() }
            try await store.downloader.download(release) { progress in
                if progress.completedBytes > 0 {
                    started.continuation.yield()
                }
            }
        }
        for await _ in started.stream {
            break
        }

        download.cancel()

        await #expect { try await download.value } throws: { error in
            (error as? GigaAMError)?.code == .cancelled
        }
        #expect(!store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func concurrentDownloadsOfOneReleaseBothSucceed() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)

        async let first: Void = store.downloader.download(release) { _ in }
        async let second: Void = store.downloader.download(release) { _ in }
        _ = try await (first, second)

        #expect(store.downloader.isDownloaded(release))
        #expect(try store.leftovers().isEmpty)
    }

    @Test
    func removingOtherRevisionsKeepsOnlyThePinnedOne() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        try await store.downloader.download(release) { _ in }
        let model = store.downloader.url(of: release).deletingLastPathComponent()
        for older in ["0", "1-previous"] {
            let revision = model.appending(path: "\(older)/vad")
            try FileManager.default.createDirectory(at: revision, withIntermediateDirectories: true)
        }

        try store.downloader.removeRevisions(of: release.identifier, except: release.revision)
        try store.downloader.removeRevisions(of: "never-downloaded", except: "1")

        #expect(try FileManager.default.contentsOfDirectory(atPath: model.path) == [release.revision])
        #expect(store.downloader.isDownloaded(release))
    }

    /// The store deletes other revisions of catalog models only: a directory of a model it does not know may belong
    /// to another app or library version.
    @Test
    func removingAllOtherRevisionsKeepsThePinnedOnesAndUnknownModels() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        try await store.downloader.download(release) { _ in }
        let pinned = try #require(GigaAMModel.v4RNNT.release)
        let kept = store.downloader.url(of: pinned)
        let older = kept.deletingLastPathComponent().appending(path: "older")
        for revision in [kept, older] {
            try FileManager.default.createDirectory(at: revision, withIntermediateDirectories: true)
        }

        try ModelStore(directory: store.downloader.directory).removeOtherRevisions()

        #expect(FileManager.default.fileExists(atPath: kept.path))
        #expect(!FileManager.default.fileExists(atPath: older.path))
        #expect(store.downloader.isDownloaded(release))
    }

    @Test
    func removeDeletesOnlyThePinnedRevision() async throws {
        let store = try TemporaryStore()
        let release = try StubServer.shared.publish(TinyRelease.files)
        try await store.downloader.download(release) { _ in }
        let other = store.downloader.url(of: release).deletingLastPathComponent().appending(path: "older")
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)

        try store.downloader.remove(release)
        try store.downloader.remove(release)

        #expect(!store.downloader.isDownloaded(release))
        #expect(FileManager.default.fileExists(atPath: other.path))
    }

    @Test
    func aModelTheStoreLacksIsNotDownloaded() async throws {
        let store = ModelStore(directory: try TemporaryStore().downloader.directory)

        #expect(!store.isDownloaded(.v3RNNT))
        await #expect { try await Transcriber(model: .v3RNNT, store: store) } throws: { error in
            (error as? GigaAMError)?.code == .modelNotDownloaded
        }
        try store.remove(.v3RNNT)
    }
}

/// The files of a tiny model with its detector, as a release would publish them.
private enum TinyRelease {
    static let files: [(String, Data)] = {
        let sources = [
            ("gigaam.json", "tiny/tiny-conformer-ctc/model/gigaam.json"),
            ("model.safetensors", "tiny/tiny-conformer-ctc/model/model.safetensors"),
            ("vad/gigaam.json", "tiny/tiny-vad/model/gigaam.json"),
            ("vad/model.safetensors", "tiny/tiny-vad/model/model.safetensors"),
        ]
        return sources.map { path, fixture in
            // The fixtures are part of the test bundle; a missing one would make every download fail unclearly.
            guard let data = try? Data(contentsOf: Fixtures.url(fixture)), !data.isEmpty else {
                preconditionFailure("The test bundle lacks the fixture \(fixture)")
            }
            return (path, data)
        }
    }()
}

/// A store directory that is deleted when the test ends.
private final class TemporaryStore: Sendable {
    let downloader: ModelDownloader

    init() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "gigaam-store-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        downloader = ModelDownloader(directory: directory, configuration: StubServer.configuration)
    }

    deinit {
        try? FileManager.default.removeItem(at: downloader.directory)
    }

    /// Temporary download directories left in the store.
    func leftovers() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: downloader.directory.path).filter { $0.hasPrefix(".") }
    }
}

/// Collects progress reports, which arrive on arbitrary threads.
private final class ProgressLog: @unchecked Sendable {
    private let lock = NSLock()
    private var reports: [DownloadProgress] = []

    var values: [DownloadProgress] {
        lock.withLock { reports }
    }

    func record(_ progress: DownloadProgress) {
        lock.withLock { reports.append(progress) }
    }
}

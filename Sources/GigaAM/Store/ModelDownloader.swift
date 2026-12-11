package import Foundation

/// Downloads releases into a store directory, verifies them and moves each into place in one atomic step.
///
/// A release lives in `<directory>/<identifier>/<revision>/`. A download writes into a temporary directory inside
/// `directory`, on the same volume, and renames it to the revision only when every file has its pinned size and
/// SHA-256 digest, so a revision directory exists only when it is complete. Files and directories are flushed to disk
/// before the rename, so a power loss cannot keep the revision directory and lose the data in it.
package struct ModelDownloader: Sendable {
    package let directory: URL
    private let configuration: URLSessionConfiguration

    /// The session settings of a download: no cookies, no shared cache and no cached responses, so a model is not
    /// stored a second time in a cache.
    package static var sessionConfiguration: URLSessionConfiguration {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.urlCache = nil
        return configuration
    }

    /// Temporary directories of downloads that wrote nothing for this long are left by killed processes: a running
    /// download receives data at least once per request timeout, 60 seconds by default.
    private static let staleAge: TimeInterval = 60 * 60

    package init(directory: URL, configuration: URLSessionConfiguration = Self.sessionConfiguration) {
        self.directory = directory
        self.configuration = configuration
    }

    /// The directory that holds `release` once it is downloaded.
    package func url(of release: ModelRelease) -> URL {
        directory.appending(path: release.identifier, directoryHint: .isDirectory)
            .appending(path: release.revision, directoryHint: .isDirectory)
    }

    package func isDownloaded(_ release: ModelRelease) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url(of: release).path, isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    /// Downloads `release` unless it is already in place, reporting progress from zero bytes.
    package func download(
        _ release: ModelRelease,
        progress: @escaping @Sendable (DownloadProgress) -> Void,
    ) async throws(GigaAMError) {
        guard !isDownloaded(release) else {
            return
        }
        removeStaleDownloads()
        let staging = directory.appending(path: ".download-\(UUID().uuidString)", directoryHint: .isDirectory)
        do {
            try await fill(staging, with: release, progress: progress)
            try flushDirectories(of: release, in: staging)
            try moveIntoPlace(staging, release: release)
        } catch {
            try? FileManager.default.removeItem(at: staging)
            throw error
        }
    }

    /// Deletes `release`; does nothing when it is not downloaded.
    package func remove(_ release: ModelRelease) throws(GigaAMError) {
        guard isDownloaded(release) else {
            return
        }
        do {
            try FileManager.default.removeItem(at: url(of: release))
        } catch {
            throw GigaAMError(.storageFailed, "Cannot delete \(url(of: release).path)", underlyingError: error)
        }
    }

    /// Deletes every revision of the model `identifier` except `kept`; does nothing when the store has none.
    package func removeRevisions(of identifier: String, except kept: String) throws(GigaAMError) {
        let model = directory.appending(path: identifier, directoryHint: .isDirectory)
        guard let revisions = try? FileManager.default.contentsOfDirectory(atPath: model.path) else {
            return
        }
        for revision in revisions where revision != kept {
            let url = model.appending(path: revision)
            do {
                try FileManager.default.removeItem(at: url)
            } catch {
                throw GigaAMError(.storageFailed, "Cannot delete \(url.path)", underlyingError: error)
            }
        }
    }

    private func fill(
        _ staging: URL,
        with release: ModelRelease,
        progress: @escaping @Sendable (DownloadProgress) -> Void,
    ) async throws(GigaAMError) {
        let counter = ByteCounter(total: release.size, report: progress)
        progress(DownloadProgress(completedBytes: 0, totalBytes: release.size))
        for file in release.files {
            if Task.isCancelled {
                throw GigaAMError(.cancelled, "The download of \(release.identifier) was cancelled")
            }
            let destination = staging.appending(path: file.path, directoryHint: .notDirectory)
            do {
                try FileManager.default.createDirectory(
                    at: destination.deletingLastPathComponent(),
                    withIntermediateDirectories: true,
                )
            } catch {
                throw GigaAMError(.storageFailed, "Cannot create \(staging.path)", underlyingError: error)
            }
            let transfer = FileTransfer(to: destination, expectedSize: file.size, received: counter.add)
            let digest = try await transfer.run(
                release.baseURL.appending(path: file.path, directoryHint: .notDirectory),
                configuration: configuration,
            )
            counter.reportNow()
            let size = (try? FileManager.default.attributesOfItem(atPath: destination.path)[.size] as? Int64) ?? -1
            guard size == file.size, digest == file.sha256 else {
                throw GigaAMError(
                    .checksumMismatch,
                    "\(release.identifier)/\(file.path) has \(size) bytes and SHA-256 \(digest), not \(file.size) "
                        + "bytes and \(file.sha256)",
                )
            }
        }
    }

    /// Deletes the temporary directories of downloads whose newest file is older than ``staleAge``.
    private func removeStaleDownloads() {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return
        }
        let threshold = Date.now - Self.staleAge
        for name in names where name.hasPrefix(".download-") {
            let staging = directory.appending(path: name, directoryHint: .isDirectory)
            if let newest = Self.newestModification(in: staging), newest < threshold {
                try? FileManager.default.removeItem(at: staging)
            }
        }
    }

    /// The latest modification date of `directory` and everything in it.
    private static func newestModification(in directory: URL) -> Date? {
        let key = URLResourceKey.contentModificationDateKey
        var newest = try? directory.resourceValues(forKeys: [key]).contentModificationDate
        let items = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: [key])
        while let item = items?.nextObject() as? URL {
            if let date = try? item.resourceValues(forKeys: [key]).contentModificationDate {
                newest = max(newest ?? date, date)
            }
        }
        return newest
    }

    /// Flushes every directory of the staging tree, deepest first, so the file entries reach the disk.
    private func flushDirectories(of release: ModelRelease, in staging: URL) throws(GigaAMError) {
        var directories = Set(release.files.map { staging.appending(path: $0.path).deletingLastPathComponent().path })
        directories.insert(staging.path)
        for directory in directories.sorted(by: { $0.count > $1.count }) {
            try DiskFlush.flushDirectory(URL(filePath: directory, directoryHint: .isDirectory))
        }
    }

    /// Renames the complete staging directory to the revision; another download that got there first also counts.
    private func moveIntoPlace(_ staging: URL, release: ModelRelease) throws(GigaAMError) {
        let target = url(of: release)
        do {
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(),
                withIntermediateDirectories: true,
            )
            try FileManager.default.moveItem(at: staging, to: target)
        } catch {
            guard isDownloaded(release) else {
                let message = "Cannot move \(release.identifier) into place"
                throw GigaAMError(.storageFailed, message, underlyingError: error)
            }
            try? FileManager.default.removeItem(at: staging)
        }
    }
}

/// Sums the bytes of every file transfer of one download and reports the running total at most every 100 ms and at
/// the end of every file, so a slow progress closure does not stall the transfer.
final class ByteCounter: @unchecked Sendable {
    private static let interval = Duration.milliseconds(100)
    private let lock = NSLock()
    private let total: Int64
    private let report: @Sendable (DownloadProgress) -> Void
    private var completed: Int64 = 0
    private var lastReport: ContinuousClock.Instant?

    init(total: Int64, report: @escaping @Sendable (DownloadProgress) -> Void) {
        self.total = total
        self.report = report
    }

    func add(_ bytes: Int64) {
        update(adding: bytes, now: false)
    }

    /// Reports the running total whatever the time since the last report.
    func reportNow() {
        update(adding: 0, now: true)
    }

    private func update(adding bytes: Int64, now: Bool) {
        let progress: DownloadProgress? = lock.withLock {
            completed += bytes
            let time = ContinuousClock.now
            guard now || lastReport.map({ time - $0 >= Self.interval }) ?? true else {
                return nil
            }
            lastReport = time
            return DownloadProgress(completedBytes: completed, totalBytes: total)
        }
        if let progress {
            report(progress)
        }
    }
}

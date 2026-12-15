public import Foundation

/// A directory that holds downloaded models.
///
/// Each library version pins every model to an exact revision of its weights and verifies the SHA-256 digest
/// of every downloaded file, so a given library version always runs the same weights. A model lives in
/// `<identifier>/<revision>/`, so apps and library versions that pin different revisions can share one store.
/// A download fills a temporary directory inside the store and appears under its revision with one atomic
/// rename only when every file is complete and verified.
///
/// Apps choose where models live by creating a store with their own directory, for example one inside an
/// app group container.
///
/// A new library version may pin new revisions, and the revisions an earlier version downloaded stay in the store.
/// After an upgrade, an app that is the only user of its store calls ``removeOtherRevisions()`` to delete them.
public struct ModelStore: Hashable, Sendable {
    /// The directory that holds the models.
    public let directory: URL

    /// Creates a store that keeps models in `directory`, creating it on the first download.
    public init(directory: URL) {
        self.directory = directory
    }

    /// The store in the `GigaAM` subdirectory of the user's caches directory.
    ///
    /// The system may delete caches when storage runs low; ``Transcriber/init(model:store:language:)`` then reports
    /// ``GigaAMError/Code/modelNotDownloaded`` and the app downloads the model again. A cleaner that deletes some
    /// files of a model but not its directory makes it report ``GigaAMError/Code/invalidModel`` instead; the app
    /// then removes ``directory``, which deletes every model of the store, and downloads the model again.
    public static var `default`: Self {
        Self(directory: URL.cachesDirectory.appending(path: "GigaAM", directoryHint: .isDirectory))
    }

    /// Returns whether the store holds `model` at the revision this library version pins.
    ///
    /// The check looks for the revision directory and reads no model data, since a revision directory exists only
    /// after its download was verified.
    public func isDownloaded(_ model: GigaAMModel) -> Bool {
        guard let release = model.release else {
            return false
        }
        return downloader.isDownloaded(release)
    }

    /// Downloads `model` unless the store already holds it.
    ///
    /// A download that fails or is cancelled leaves nothing behind, and the next one starts from the beginning.
    ///
    /// - Parameters:
    ///   - model: The model to download.
    ///   - progress: Called with the transferred byte count as the download advances, on an arbitrary thread: at
    ///     most every 100 milliseconds, at the end of every file and with the total once the files are complete. The
    ///     transfer waits for the closure, so it should return quickly.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/downloadFailed``,
    ///   ``GigaAMError/Code/checksumMismatch``, ``GigaAMError/Code/storageFailed`` or
    ///   ``GigaAMError/Code/cancelled``.
    public func download(
        _ model: GigaAMModel,
        progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in },
    ) async throws(GigaAMError) {
        guard let release = model.release else {
            throw GigaAMError(.downloadFailed, "The weights of \(model) are not published yet")
        }
        try await downloader.download(release, progress: progress)
    }

    /// Deletes `model` at the revision this library version pins; does nothing when the store does not hold it.
    ///
    /// Other revisions of the model, used by other library versions, stay in the store.
    ///
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/storageFailed`` when the files cannot be deleted.
    public func remove(_ model: GigaAMModel) throws(GigaAMError) {
        guard let release = model.release else {
            return
        }
        try downloader.remove(release)
    }

    /// Deletes the revisions of `model` other than the one this library version pins.
    ///
    /// Earlier library versions downloaded those revisions. Other apps or library versions that share this store and
    /// pin one of them download it again. Does nothing for a model whose weights are not published yet.
    ///
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/storageFailed`` when the files cannot be deleted.
    public func removeOtherRevisions(of model: GigaAMModel) throws(GigaAMError) {
        guard let release = model.release else {
            return
        }
        try downloader.removeRevisions(of: release.identifier, except: release.revision)
    }

    /// Deletes, for every model, the revisions other than the one this library version pins.
    ///
    /// This is the step an app runs after upgrading the library; see ``removeOtherRevisions(of:)``.
    ///
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/storageFailed`` when the files cannot be deleted.
    public func removeOtherRevisions() throws(GigaAMError) {
        for model in GigaAMModel.allCases {
            try removeOtherRevisions(of: model)
        }
    }

    /// The directory that holds `model` once it is downloaded, or `nil` when its weights are not published yet.
    func url(of model: GigaAMModel) -> URL? {
        model.release.map(downloader.url(of:))
    }

    private var downloader: ModelDownloader {
        ModelDownloader(directory: directory)
    }
}

/// The amount of data a model download has transferred.
public struct DownloadProgress: Hashable, Sendable {
    /// The number of bytes received so far; every download starts from zero.
    public let completedBytes: Int64

    /// The total size of the model files in bytes.
    public let totalBytes: Int64

    /// Creates a progress value, for example to preview a download in tests of an app.
    public init(completedBytes: Int64, totalBytes: Int64) {
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
    }

    /// The share of the download that is complete, from 0 to 1.
    public var fractionCompleted: Double {
        totalBytes > 0 ? Double(completedBytes) / Double(totalBytes) : 1
    }
}

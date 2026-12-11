package import Foundation

/// A published revision of a model: where its files are and the size and SHA-256 digest of each.
///
/// `gigaam-convert` writes these values to `catalog.json`; the library pins one release per catalog model.
package struct ModelRelease: Hashable, Sendable {
    /// A file of the model directory.
    package struct File: Hashable, Sendable {
        /// The path inside the model directory, such as `vad/model.safetensors`.
        package let path: String
        package let size: Int64
        /// The lowercase hexadecimal SHA-256 digest of the file.
        package let sha256: String

        package init(path: String, size: Int64, sha256: String) {
            self.path = path
            self.size = size
            self.sha256 = sha256
        }
    }

    package let identifier: String
    package let revision: String
    /// The URL that every file path is appended to.
    package let baseURL: URL
    package let files: [File]

    package init(identifier: String, revision: String, baseURL: URL, files: [File]) {
        self.identifier = identifier
        self.revision = revision
        self.baseURL = baseURL
        self.files = files
    }

    /// The total size of the files in bytes.
    package var size: Int64 {
        files.reduce(0) { $0 + $1.size }
    }
}

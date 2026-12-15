public import Foundation

/// An error that the library throws.
///
/// Match on ``code`` to handle a specific failure:
///
/// ```swift
/// do {
///     transcriber = try await Transcriber(model: .v4RNNT, store: store)
/// } catch where error.code == .modelNotDownloaded {
///     try await store.download(.v4RNNT)
/// }
/// ```
///
/// New codes may appear in minor releases, so handle unknown codes in a default branch.
public struct GigaAMError: Error, Sendable, LocalizedError, CustomStringConvertible {
    /// The kind of failure.
    public let code: Code

    /// A description of the failure for logs, in English.
    public let message: String

    /// The lower-level error that caused the failure, such as a URL loading or file system error.
    public let underlyingError: (any Error & Sendable)?

    /// Creates an error, for example to test how an app handles failures of the library.
    public init(_ code: Code, _ message: String, underlyingError: (any Error & Sendable)? = nil) {
        self.code = code
        self.message = message
        self.underlyingError = underlyingError
    }

    /// The message, followed by the underlying error when there is one.
    public var description: String {
        guard let underlyingError else {
            return "\(code): \(message)"
        }
        return "\(code): \(message): \(underlyingError)"
    }

    /// The ``description`` of the error.
    public var errorDescription: String? {
        description
    }

    /// A kind of failure.
    public struct Code: Hashable, Sendable, CustomStringConvertible {
        /// The name of the code, such as `modelNotDownloaded`.
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// The model store does not hold the requested model.
        public static let modelNotDownloaded = Self("modelNotDownloaded")

        /// The model files are damaged, incomplete or in a format this library version cannot run.
        public static let invalidModel = Self("invalidModel")

        /// A model file could not be downloaded.
        public static let downloadFailed = Self("downloadFailed")

        /// A downloaded file does not match the digest pinned in the library.
        public static let checksumMismatch = Self("checksumMismatch")

        /// The model store could not create, move or delete files in its directory.
        public static let storageFailed = Self("storageFailed")

        /// The audio could not be read or converted to 16 kHz mono.
        public static let unreadableAudio = Self("unreadableAudio")

        /// The model cannot produce the requested text style.
        public static let unsupportedStyle = Self("unsupportedStyle")

        /// The model cannot stream with the requested lookahead, or cannot stream at all.
        public static let unsupportedLookahead = Self("unsupportedLookahead")

        /// The language hint names a language the model does not know, or is not a valid tag.
        public static let unsupportedLanguage = Self("unsupportedLanguage")

        /// The task that ran the operation was cancelled.
        public static let cancelled = Self("cancelled")
    }
}

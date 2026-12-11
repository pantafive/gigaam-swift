import CryptoKit
import Foundation

/// Downloads one file to disk, hashing it with SHA-256 as the bytes arrive.
///
/// The transfer accepts at most the file's pinned size, so a server that sends a longer or endless body cannot fill
/// the disk, and it flushes a complete file to disk before reporting its digest.
///
/// The transfer owns its `URLSession`, whose delegate it is, and invalidates it when the file is complete, so the
/// session releases the transfer. URLSession calls the delegate methods on one serial queue, so no two of them
/// touch the transfer's state at once although the SDK requires the delegate to be `Sendable`.
final class FileTransfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destination: URL
    private let expectedSize: Int64
    private let received: @Sendable (Int64) -> Void
    private var output: FileHandle?
    private var written: Int64 = 0
    private var hasher = SHA256()
    private var failure: GigaAMError?
    private var continuation: CheckedContinuation<String, any Error>?

    /// Prepares a transfer of `expectedSize` bytes into `destination`, reporting each chunk's byte count to `received`.
    init(to destination: URL, expectedSize: Int64, received: @escaping @Sendable (Int64) -> Void) {
        self.destination = destination
        self.expectedSize = expectedSize
        self.received = received
    }

    /// Downloads `url` and returns the lowercase hexadecimal SHA-256 digest of the file it wrote.
    func run(_ url: URL, configuration: URLSessionConfiguration) async throws(GigaAMError) -> String {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        let session = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
        defer { session.finishTasksAndInvalidate() }
        let task = session.dataTask(with: url)
        do {
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    queue.addOperation {
                        self.continuation = continuation
                        task.resume()
                    }
                }
            } onCancel: {
                task.cancel()
            }
        } catch let error as GigaAMError {
            throw error
        } catch {
            throw Self.error(error, url: url)
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void,
    ) {
        // A refused redirect arrives here as its 3xx response, and its failure is the one to report.
        guard failure == nil else {
            completionHandler(.cancel)
            return
        }
        let url = dataTask.originalRequest?.url?.absoluteString ?? ""
        let http = response as? HTTPURLResponse
        if let status = http?.statusCode, !(200..<300).contains(status) {
            failure = GigaAMError(.downloadFailed, "\(url) answered with HTTP status \(status)")
            completionHandler(.cancel)
            return
        }
        // A compressed body announces its compressed length, which differs from the pinned size of the file.
        let encoding = http?.value(forHTTPHeaderField: "Content-Encoding") ?? "identity"
        let length = response.expectedContentLength
        if encoding == "identity", length != NSURLSessionTransferSizeUnknown, length != expectedSize {
            let message = "\(url) announced \(length) bytes, not the pinned \(expectedSize)"
            failure = GigaAMError(.checksumMismatch, message)
            completionHandler(.cancel)
            return
        }
        guard FileManager.default.createFile(atPath: destination.path, contents: nil),
            let output = try? FileHandle(forWritingTo: destination)
        else {
            failure = GigaAMError(.storageFailed, "Cannot create \(destination.path)")
            completionHandler(.cancel)
            return
        }
        self.output = output
        completionHandler(.allow)
    }

    /// Follows redirects only to HTTPS URLs, so a pinned HTTPS file is never fetched in the clear.
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void,
    ) {
        guard request.url?.scheme?.lowercased() == "https" else {
            let url = task.originalRequest?.url?.absoluteString ?? ""
            let target = request.url?.absoluteString ?? "no URL"
            failure = GigaAMError(.downloadFailed, "\(url) redirected to \(target), which is not an HTTPS URL")
            completionHandler(nil)
            return
        }
        completionHandler(request)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard failure == nil, let output else {
            return
        }
        guard written + Int64(data.count) <= expectedSize else {
            let url = dataTask.originalRequest?.url?.absoluteString ?? ""
            failure = GigaAMError(.checksumMismatch, "\(url) sent more than the pinned \(expectedSize) bytes")
            dataTask.cancel()
            return
        }
        do {
            try output.write(contentsOf: data)
        } catch {
            failure = GigaAMError(.storageFailed, "Cannot write \(destination.path)", underlyingError: error)
            dataTask.cancel()
            return
        }
        written += Int64(data.count)
        hasher.update(data: data)
        received(Int64(data.count))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        if failure == nil, error == nil, let output, let code = DiskFlush.flush(output.fileDescriptor) {
            let underlying = DiskFlush.posixError(code)
            failure = GigaAMError(.storageFailed, "Cannot flush \(destination.path)", underlyingError: underlying)
        }
        do {
            try output?.close()
        } catch {
            failure =
                failure ?? GigaAMError(.storageFailed, "Cannot write \(destination.path)", underlyingError: error)
        }
        if let failure {
            continuation?.resume(throwing: failure)
        } else if let error {
            continuation?.resume(throwing: error)
        } else {
            continuation?.resume(returning: hasher.finalize().map { String(format: "%02x", $0) }.joined())
        }
        continuation = nil
    }

    private static func error(_ error: any Error, url: URL) -> GigaAMError {
        if error is CancellationError || (error as? URLError)?.code == .cancelled {
            return GigaAMError(.cancelled, "The download of \(url.lastPathComponent) was cancelled")
        }
        return GigaAMError(.downloadFailed, "Cannot download \(url.absoluteString)", underlyingError: error)
    }
}

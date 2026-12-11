import CryptoKit
import Foundation
import GigaAM
import Testing

/// Serves published files to URL sessions, each release under its own host.
final class StubServer: @unchecked Sendable {
    static let shared = StubServer()
    static let chunkBytes = 4_096

    static var configuration: URLSessionConfiguration {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubProtocol.self]
        return configuration
    }

    fileprivate struct Entry {
        var data = Data()
        var stalls = false
        var announcesLength = true
        /// The URL a request is redirected to instead of getting the data.
        var redirect: URL?
        /// The HTTP status of the response; any other than 200 comes without the data.
        var status = 200
    }

    private let lock = NSLock()
    private var entries: [URL: Entry] = [:]

    /// Publishes `files` and returns their release.
    ///
    /// `damaging` names a file served with one byte changed, `padding` one served with extra bytes after its pinned
    /// size, `failing` one answered with HTTP 503, and `redirectingTo` a scheme of another host that each request is
    /// redirected to.
    func publish(
        _ files: [(String, Data)],
        damaging damaged: String? = nil,
        padding padded: String? = nil,
        announcesLength: Bool = true,
        stallingAfterFirstChunk stalls: Bool = false,
        failing failed: String? = nil,
        redirectingTo scheme: String? = nil,
    ) throws -> ModelRelease {
        let base = try #require(URL(string: "https://\(UUID().uuidString.lowercased()).example/model/resolve/1"))
        let mirror = try scheme.map { scheme in
            try #require(URL(string: "\(scheme)://\(UUID().uuidString.lowercased()).example/cdn"))
        }
        var described: [ModelRelease.File] = []
        lock.withLock {
            for (path, data) in files {
                var served = data
                if path == damaged {
                    served[0] ^= 0xFF
                }
                if path == padded {
                    served.append(Data(count: 3 * Self.chunkBytes))
                }
                var entry = Entry(data: served, stalls: stalls, announcesLength: announcesLength)
                if path == failed {
                    entry.status = 503
                }
                if let mirror {
                    entries[mirror.appending(path: path)] = entry
                    entries[base.appending(path: path)] = Entry(redirect: mirror.appending(path: path))
                } else {
                    entries[base.appending(path: path)] = entry
                }
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                described.append(ModelRelease.File(path: path, size: Int64(data.count), sha256: digest))
            }
        }
        return ModelRelease(identifier: "tiny", revision: "1", baseURL: base, files: described)
    }

    /// Stops serving one file of `release`, or all of them.
    func withdraw(_ release: ModelRelease, path: String? = nil) {
        lock.withLock {
            for file in release.files where path == nil || file.path == path {
                entries[release.baseURL.appending(path: file.path)] = nil
            }
        }
    }

    fileprivate func entry(for url: URL) -> Entry? {
        lock.withLock { entries[url] }
    }
}

/// Answers requests from `StubServer`: 404 for unknown URLs, otherwise the file in chunks.
private final class StubProtocol: URLProtocol, @unchecked Sendable {
    override static func canInit(with request: URLRequest) -> Bool {
        true
    }

    override static func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        guard let url = request.url, let client else {
            return
        }
        guard let entry = StubServer.shared.entry(for: url) else {
            let response = HTTPURLResponse(url: url, statusCode: 404, httpVersion: nil, headerFields: nil)
            client.urlProtocol(self, didReceive: response ?? URLResponse(), cacheStoragePolicy: .notAllowed)
            client.urlProtocol(self, didLoad: Data("Not found".utf8))
            client.urlProtocolDidFinishLoading(self)
            return
        }
        if let redirect = entry.redirect {
            let headers = ["Location": redirect.absoluteString]
            let response = HTTPURLResponse(url: url, statusCode: 302, httpVersion: nil, headerFields: headers)
            client.urlProtocol(
                self, wasRedirectedTo: URLRequest(url: redirect), redirectResponse: response ?? URLResponse(), )
            // A refused redirect completes with the redirect response, as an HTTP server's would.
            client.urlProtocol(self, didReceive: response ?? URLResponse(), cacheStoragePolicy: .notAllowed)
            client.urlProtocolDidFinishLoading(self)
            return
        }
        guard entry.status == 200 else {
            let response = HTTPURLResponse(url: url, statusCode: entry.status, httpVersion: nil, headerFields: nil)
            client.urlProtocol(self, didReceive: response ?? URLResponse(), cacheStoragePolicy: .notAllowed)
            client.urlProtocol(self, didLoad: Data("Service unavailable".utf8))
            client.urlProtocolDidFinishLoading(self)
            return
        }
        let headers = entry.announcesLength ? ["Content-Length": String(entry.data.count)] : [:]
        let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: headers)
        client.urlProtocol(self, didReceive: response ?? URLResponse(), cacheStoragePolicy: .notAllowed)
        var offset = 0
        while offset < entry.data.count {
            let end = min(offset + StubServer.chunkBytes, entry.data.count)
            client.urlProtocol(self, didLoad: entry.data.subdata(in: offset..<end))
            offset = end
            if entry.stalls {
                return
            }
        }
        client.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

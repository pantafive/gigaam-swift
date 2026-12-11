import Darwin
import Foundation

/// Pushes written data through the drive's write cache before a rename makes it visible.
///
/// On Apple platforms `fsync` leaves data in the drive's cache, so a power loss could keep a later rename and drop
/// the files it published; `F_FULLFSYNC` empties that cache as well. File systems without it fall back to `fsync`.
enum DiskFlush {
    /// Flushes the open file or directory `descriptor`; returns the `errno` of a failure.
    static func flush(_ descriptor: Int32) -> Int32? {
        if fcntl(descriptor, F_FULLFSYNC) != -1 || fsync(descriptor) == 0 {
            return nil
        }
        return errno
    }

    /// Flushes the directory at `url`, so the entries of the files in it reach the disk.
    ///
    /// File systems that cannot flush a directory (`EINVAL`, `ENOTSUP`) are accepted: a download there is as durable
    /// as the file system allows.
    static func flushDirectory(_ url: URL) throws(GigaAMError) {
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw GigaAMError(.storageFailed, "Cannot open \(url.path)", underlyingError: posixError(errno))
        }
        defer { close(descriptor) }
        if let code = flush(descriptor), code != EINVAL, code != ENOTSUP {
            throw GigaAMError(.storageFailed, "Cannot flush \(url.path)", underlyingError: posixError(code))
        }
    }

    static func posixError(_ code: Int32) -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
    }
}

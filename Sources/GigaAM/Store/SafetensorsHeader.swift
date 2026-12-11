import Foundation

/// Checks the header of a safetensors file against the file before MLX reads it.
///
/// MLX before mlx-swift 0.32.2 does not compare data offsets with the file size, so a truncated file loads and the
/// first evaluation stops the process. The library supports mlx-swift from 0.31.3. The check and MLX open the file
/// separately, so on mlx-swift 0.31.x a file cut between the two still loads stale bytes. Overlapping or unordered
/// offsets pass on purpose: every tensor still reads within the file.
enum SafetensorsHeader {
    /// The longest header accepted; it bounds the allocation for a damaged length field.
    private static let longestHeader: UInt64 = 100_000_000

    /// Bytes per element of every safetensors dtype.
    private static let elementSizes: [String: Int] = [
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    ]

    /// Throws ``GigaAMError/Code/invalidModel`` unless every tensor lies within the file and its bytes match its
    /// shape and dtype.
    static func validate(_ url: URL) throws(GigaAMError) {
        let name = url.lastPathComponent
        let header: Data
        let dataSize: Int
        do {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            let fileSize = try handle.seekToEnd()
            try handle.seek(toOffset: 0)
            let prefix = try handle.read(upToCount: 8) ?? Data()
            guard prefix.count == 8 else {
                throw GigaAMError(.invalidModel, "\(name) is shorter than a safetensors header")
            }
            let length = prefix.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            guard length <= longestHeader, length <= fileSize - 8 else {
                throw GigaAMError(.invalidModel, "\(name) is truncated or not a safetensors file")
            }
            header = try handle.read(upToCount: Int(length)) ?? Data()
            dataSize = Int(fileSize - 8 - length)
        } catch let error as GigaAMError {
            throw error
        } catch {
            throw GigaAMError(.invalidModel, "Cannot read \(name)", underlyingError: error)
        }
        guard let tensors = try? JSONSerialization.jsonObject(with: header) as? [String: Any] else {
            throw GigaAMError(.invalidModel, "\(name) has no readable safetensors header")
        }
        // JSONSerialization keeps the first of two equal keys and MLX the last, so the check would read another entry.
        if let key = repeatedKey(in: header) {
            throw GigaAMError(.invalidModel, "\(name) is damaged: its header repeats the key \(key)")
        }
        for (tensor, entry) in tensors where tensor != "__metadata__" {
            // A dtype from a newer format needs a newer library, not another download.
            if let dtype = (entry as? [String: Any])?["dtype"] as? String, elementSizes[dtype] == nil {
                throw GigaAMError(
                    .invalidModel,
                    "\(name) stores the tensor \(tensor) as \(dtype), which this library version does not read",
                )
            }
            guard let bytes = byteCount(of: entry), let offsets = (entry as? [String: Any])?["data_offsets"] as? [Int],
                offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= dataSize,
                offsets[1] - offsets[0] == bytes
            else {
                throw GigaAMError(
                    .invalidModel,
                    "\(name) is damaged: the tensor \(tensor) does not fit the file; download the model again",
                )
            }
        }
    }

    /// An open JSON container while a header is scanned for repeated keys.
    private enum Container {
        case array
        case object(keys: Set<String>)
    }

    /// A key that appears twice in one object of the well-formed JSON `header`, compared after unescaping.
    private static func repeatedKey(in header: Data) -> String? {
        let bytes = [UInt8](header)
        var containers: [Container] = []
        var expectsKey = false
        var index = 0
        while index < bytes.count {
            switch bytes[index] {
            case UInt8(ascii: "{"):
                containers.append(.object(keys: []))
                expectsKey = true
            case UInt8(ascii: "["):
                containers.append(.array)
                expectsKey = false
            case UInt8(ascii: "}"), UInt8(ascii: "]"):
                _ = containers.popLast()
            case UInt8(ascii: ","):
                if case .object = containers.last {
                    expectsKey = true
                }
            case UInt8(ascii: "\""):
                let start = index
                index = closingQuote(in: bytes, after: start)
                guard expectsKey, case .object(var keys) = containers.last else {
                    break
                }
                let literal = Data(bytes[start..<min(index + 1, bytes.count)])
                let decoded = try? JSONSerialization.jsonObject(with: literal, options: .fragmentsAllowed)
                guard let key = decoded as? String, keys.insert(key).inserted else {
                    return decoded as? String ?? String(bytes: literal, encoding: .utf8) ?? "with invalid UTF-8"
                }
                containers[containers.count - 1] = .object(keys: keys)
                expectsKey = false
            default:
                break
            }
            index += 1
        }
        return nil
    }

    /// The index of the quote that closes the string opening at `start`, or the end of `bytes`.
    private static func closingQuote(in bytes: [UInt8], after start: Int) -> Int {
        var index = start + 1
        while index < bytes.count, bytes[index] != UInt8(ascii: "\"") {
            index += bytes[index] == UInt8(ascii: "\\") ? 2 : 1
        }
        return index
    }

    /// The bytes that a header entry's shape and dtype need, or `nil` for an entry that is not a tensor.
    private static func byteCount(of entry: Any) -> Int? {
        guard let entry = entry as? [String: Any], let dtype = entry["dtype"] as? String,
            let size = elementSizes[dtype], let shape = entry["shape"] as? [Int],
            // MLX keeps dimensions as Int32.
            shape.allSatisfy({ (0...Int(Int32.max)).contains($0) })
        else {
            return nil
        }
        var bytes = size
        for dimension in shape {
            let (product, overflow) = bytes.multipliedReportingOverflow(by: dimension)
            guard !overflow else {
                return nil
            }
            bytes = product
        }
        return bytes
    }
}

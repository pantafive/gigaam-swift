package import Foundation
package import MLX

/// The tensors of `model.safetensors` under their reference names, checked by shape when a layer takes them.
package struct ModelWeights {
    private let tensors: Tensors
    private let prefix: String

    /// Reads a safetensors file.
    package init(contentsOf url: URL) throws(GigaAMError) {
        try SafetensorsHeader.validate(url)
        do {
            tensors = Tensors(try loadArrays(url: url))
        } catch {
            throw GigaAMError(.invalidModel, "Cannot read \(url.lastPathComponent)", underlyingError: error)
        }
        prefix = ""
    }

    /// Weights given directly, for tests.
    package init(_ arrays: [String: MLXArray]) {
        tensors = Tensors(arrays)
        prefix = ""
    }

    private init(tensors: Tensors, prefix: String) {
        self.tensors = tensors
        self.prefix = prefix
    }

    /// The weights whose names start with `scope`, addressed without it.
    package func scoped(_ scope: String) -> Self {
        Self(tensors: tensors, prefix: prefix + scope)
    }

    /// Marks the tensor `name` as one the library does not need, so that ``requireEveryTensorRead()`` accepts it.
    package func skip(_ name: String) {
        tensors.file[prefix + name] = nil
    }

    /// Throws unless every tensor of the file was taken or skipped, so that a tensor the model needs but the library
    /// does not know cannot be ignored.
    package func requireEveryTensorRead() throws(GigaAMError) {
        let unread = tensors.file.keys.sorted()
        guard let first = unread.first else {
            return
        }
        let others = unread.count > 1 ? " and \(unread.count - 1) more" : ""
        let message = "The model has the tensor \(first)\(others), which this library does not read"
        throw GigaAMError(.invalidModel, message)
    }

    /// Computes every tensor handed out so far, so that a file that cannot be read fails loading instead of the
    /// first recognition.
    package func evaluate() throws(GigaAMError) {
        let arrays = Array(tensors.converted.values)
        do {
            try withError {
                // A few tensors at a time: each pass frees the file's tensors it converted.
                for start in stride(from: 0, to: arrays.count, by: 16) {
                    eval(Array(arrays[start..<Swift.min(start + 16, arrays.count)]))
                }
            }
        } catch {
            throw GigaAMError(.invalidModel, "Cannot read the model's weights", underlyingError: error)
        }
    }

    /// The tensor `name` in float32, which must have `shape` and, when `stored` is given, be stored in that dtype.
    package func callAsFunction(_ name: String, shape: [Int], stored: DType? = nil) throws(GigaAMError) -> MLXArray {
        let fullName = prefix + name
        guard let array = tensors.converted[fullName] ?? tensors.file[fullName] else {
            throw GigaAMError(.invalidModel, "The model lacks the tensor \(fullName)")
        }
        guard array.shape == shape else {
            throw GigaAMError(.invalidModel, "The tensor \(fullName) has shape \(array.shape), expected \(shape)")
        }
        if let stored, let dtype = tensors.dtypes[fullName], dtype != stored {
            throw GigaAMError(.invalidModel, "The tensor \(fullName) is stored as \(dtype), expected \(stored)")
        }
        // Layers that read one tensor share one array, so no layer may update a weight in place (`+=` on an
        // MLXArray changes the object every holder sees).
        if let converted = tensors.converted[fullName] {
            return converted
        }
        // Once converted, only the conversion refers to the file's tensor, so evaluating frees it.
        let converted = array.asType(.float32)
        tensors.file[fullName] = nil
        tensors.converted[fullName] = converted
        return converted
    }
}

/// The tensors of one file, shared by its scoped weights: those no layer took yet, the float32 ones handed out, and
/// the dtype each is stored in.
private final class Tensors {
    var file: [String: MLXArray]
    var converted: [String: MLXArray] = [:]
    let dtypes: [String: DType]

    init(_ file: [String: MLXArray]) {
        self.file = file
        dtypes = file.mapValues(\.dtype)
    }
}

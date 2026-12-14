import Foundation
package import MLX

/// What the streaming Zapformer keeps between chunks of one utterance.
///
/// The encoder runs one chunk at a time, so every chunk sees the same cached history whatever the size of the
/// audio pieces that arrive; the reference does the same when each piece holds at most one chunk.
package struct ZapformerStreamState {
    /// Front-end frames per chunk.
    let chunk: Int
    /// Front-end frames of history that attention and the convolution module see before a chunk.
    let leftContext: Int
    /// The keys a query sees beside its own chunk.
    let window: AttentionWindow
    /// Front-end frames encoded so far.
    var position = 0
    /// Feature frames `[frames, bands]` that do not yet fill a chunk.
    var pendingFeatures: MLXArray?
    /// The past frames of the front end's four convolutions.
    var frontend: [MLXArray] = []
    /// The history of every layer in order.
    var layers: [ZapformerLayerCache]
}

/// The history of one layer: its attention inputs and the inputs of its convolution module.
struct ZapformerLayerCache {
    var query: MLXArray?
    var value: MLXArray?
    var mean: MLXArray?
    var convolution: MLXArray?
}

/// The masks and positions every layer of one stack shares for one chunk.
struct ZapformerStreamGeometry {
    /// Cached frames before the chunk, in stack frames.
    let past: Int
    /// Frames of the chunk that hold audio, in stack frames.
    let valid: Int
    /// Which keys, cached history first, each frame of the chunk sees: `[frames, past + frames]`.
    let context: MLXArray
    /// `context` as 0 and 1, for means over the visible frames.
    let weights: MLXArray
    /// The chunk and its first frame in stack frames, for the convolution module's future taps.
    let chunk: Int
    let position: Int
    /// Stack frames each layer keeps for the next chunk.
    let cacheLength: Int
}

extension ZapformerEncoder {
    /// Feature frames per front-end frame.
    package static let subsampling = 4

    /// A fresh state for streaming with chunks of `chunk` front-end frames, `leftContext` frames of history and the
    /// attention window of that chunk size.
    package func makeStreamState(chunk: Int, window: AttentionWindow, leftContext: Int) -> ZapformerStreamState {
        ZapformerStreamState(
            chunk: chunk,
            leftContext: leftContext,
            window: window,
            layers: Array(repeating: ZapformerLayerCache(), count: stacks.reduce(0) { $0 + $1.layers.count }),
        )
    }

    /// Whether the stacks can merge the frames of a chunk of `chunk` front-end frames and the model has an attention
    /// window for that chunk size.
    package func canStream(chunk: Int) -> Bool {
        chunk > 0 && stacks.allSatisfy { chunk.isMultiple(of: $0.downsampling) } && attentionWindows[chunk] != nil
    }

    /// Encodes the feature frames `[features, frames]` that complete chunks; with `final`, also the rest of them,
    /// padded with silence to a chunk.
    ///
    /// - Returns: The new encoder frames, `[frames, width]`.
    package func stream(_ features: MLXArray, state: inout ZapformerStreamState, final: Bool) -> MLXArray {
        let incoming = features.transposed()
        let pending = state.pendingFeatures.map { concatenated([$0, incoming], axis: 0) } ?? incoming
        let size = Self.subsampling * state.chunk
        let total = pending.dim(0)
        let count = final ? total : total / size * size
        state.pendingFeatures = count < total ? pending[count...] : nil
        var outputs: [MLXArray] = []
        for start in stride(from: 0, to: count, by: size) {
            let valid = Swift.min(size, count - start)
            var chunk = pending[start..<(start + valid)]
            if valid < size {
                chunk = MLX.padded(chunk, widths: [IntOrPair((0, size - valid)), 0])
            }
            outputs.append(encodeChunk(chunk, features: valid, state: &state))
        }
        return outputs.isEmpty ? MLXArray.zeros([0, width]) : concatenated(outputs, axis: 0)
    }

    /// Encodes one chunk of `[frames, features]` whose first `features` frames hold audio.
    private func encodeChunk(_ chunk: MLXArray, features: Int, state: inout ZapformerStreamState) -> MLXArray {
        var (input, valid) = frontend.stream(chunk, valid: features, caches: &state.frontend)
        let frames = input.dim(0)
        var first = 0
        for stack in stacks {
            let factor = stack.downsampling
            if factor > 1 {
                input *= frameMask(frames, valid: valid)
            }
            let geometry = geometry(state: state, layer: first, factor: factor, frames: frames, valid: valid)
            let merged = input.reshaped(frames / factor, factor * width)
            input = stack.stream(merged, geometry: geometry, caches: &state.layers, first: first)
                .reshaped(frames, width)
            first += stack.layers.count
        }
        state.position += valid
        return output(input)[..<valid]
    }

    /// The visible keys of every frame of the chunk in a stack that merges `factor` front-end frames.
    ///
    /// A query sees the keys of its own chunk and those its attention window reaches, positions counted in
    /// front-end frames as the reference counts them, and no padding.
    private func geometry(
        state: ZapformerStreamState,
        layer: Int,
        factor: Int,
        frames: Int,
        valid: Int,
    ) -> ZapformerStreamGeometry {
        let past = state.layers[layer].query?.dim(0) ?? 0
        let queries = frames / factor
        let keys = past + queries
        let stackValid = (valid + factor - 1) / factor
        let window = state.window
        var visible = [Float](repeating: 0, count: queries * keys)
        for query in 0..<queries {
            let queryPosition = state.position + query * factor
            for key in 0..<keys where key < past || key - past < stackValid {
                let keyPosition = state.position - past * factor + key * factor
                var allowed = queryPosition / state.chunk == keyPosition / state.chunk
                if window.left != -1 || window.right != -1 {
                    let fromLeft = window.left < 0 || keyPosition >= queryPosition - window.left
                    let toRight = window.right < 0 || keyPosition <= queryPosition + window.right
                    allowed = allowed || (fromLeft && toRight)
                }
                visible[query * keys + key] = allowed ? 1 : 0
            }
        }
        let weights = MLXArray(visible, [queries, keys])
        return ZapformerStreamGeometry(
            past: past,
            valid: stackValid,
            context: weights .> 0,
            weights: weights,
            chunk: state.chunk / factor,
            position: state.position / factor,
            cacheLength: state.leftContext / factor,
        )
    }
}

extension ZapformerFrontend {
    /// The past frames each convolution needs: two for the first one and the ConvNeXt block, one for the strided.
    private static let contexts = [2, 1, 1, 2]

    /// Maps `[frames, bands]` features whose first `valid` frames hold audio to `[frames / 4, embedDim]`.
    ///
    /// - Returns: The front-end frames and how many of them hold audio; the others are zero.
    func stream(_ features: MLXArray, valid: Int, caches: inout [MLXArray]) -> (MLXArray, Int) {
        var input = features.reshaped(1, features.dim(0), features.dim(1), 1)
        input *= frameMask(input.dim(1), valid: valid).reshaped(1, -1, 1, 1)
        var lengths = valid
        var next: [MLXArray] = []
        for (index, convolution) in convolutions.enumerated() {
            let joined = Self.join(input, caches: caches, index: index, lengths: lengths, next: &next)
            input = activation(convolution(index == 0 ? Self.padBands(joined) : joined, padding: 0))
            if index > 0 {
                lengths = (lengths + 1) / 2
            }
            input *= frameMask(input.dim(1), valid: lengths).reshaped(1, -1, 1, 1)
        }
        let joined = Self.join(input, caches: caches, index: 3, lengths: lengths, next: &next)
        input += pointwise2(activation.left(pointwise1(depthwise(Self.padBands(joined), padding: 0))))
        caches = next
        let frames = input.dim(1)
        let flattened = input.squeezed(axis: 0).transposed(0, 2, 1).reshaped(frames, -1)
        return (output(flattened) * frameMask(frames, valid: lengths), lengths)
    }

    /// `input` after the cached past frames of convolution `index`; stores the frames the next chunk needs.
    private static func join(
        _ input: MLXArray,
        caches: [MLXArray],
        index: Int,
        lengths: Int,
        next: inout [MLXArray],
    ) -> MLXArray {
        let context = contexts[index]
        let past = caches.isEmpty ? MLXArray.zeros([1, context, input.dim(2), input.dim(3)]) : caches[index]
        let joined = concatenated([past, input], axis: 1)
        next.append(joined[0..., lengths..<(lengths + context)])
        return joined
    }

    /// One band of zeros on either side, as the reference pads the 3×3 kernels across bands.
    private static func padBands(_ input: MLXArray) -> MLXArray {
        MLX.padded(input, widths: [0, 0, 1, 0])
    }
}

extension ZapformerStack {
    /// Maps merged frames of one chunk, `[frames, downsampling · embedDim]`, to the same shape.
    func stream(
        _ input: MLXArray,
        geometry: ZapformerStreamGeometry,
        caches: inout [ZapformerLayerCache],
        first: Int,
    ) -> MLXArray {
        let projected = matmul(input, projection.transposed())
        var bypass = residualScales[0] * projected
        var hidden = inputScale * projected
        for (index, layer) in layers.enumerated() {
            hidden = layer.stream(hidden, rotary: rotary, geometry: geometry, cache: &caches[first + index])
            if let modulation = modulations[index] {
                hidden = modulation(hidden)
            }
            bypass += residualScales[index + 1] * hidden
        }
        return input + matmul(bypass, projection)
    }
}

extension ZapformerLayer {
    func stream(
        _ input: MLXArray,
        rotary: RotaryTable,
        geometry: ZapformerStreamGeometry,
        cache: inout ZapformerLayerCache,
    ) -> MLXArray {
        var hidden = input + feedForward1(input)
        // Queries and keys come from the layer's input, values from the stream after the first feed-forward.
        let queries = cache.query.map { concatenated([$0, input], axis: 0) } ?? input
        let values = cache.value.map { concatenated([$0, hidden], axis: 0) } ?? hidden
        let attended = attention.attend(
            queries: queries,
            values: values,
            rotary: rotary,
            mask: geometry.context,
            past: geometry.past,
        )
        // Not `+=`: it updates the array in place, and without a cache `values` is that array.
        hidden = attended + hidden
        cache.query = tail(queries, geometry.cacheLength)
        cache.value = tail(values, geometry.cacheLength)
        if let convolution {
            hidden += convolution.stream(hidden, geometry: geometry, cache: &cache)
        }
        if let feedForward2 {
            hidden += feedForward2(hidden)
        }
        return norm(input + Self.updateFactor * (hidden - input))
    }
}

extension ZapformerConvolution {
    /// The convolution module over one chunk: past taps from the cache, future taps only inside the chunk, and the
    /// mean of every frame over the frames its attention sees.
    func stream(
        _ hidden: MLXArray,
        geometry: ZapformerStreamGeometry,
        cache: inout ZapformerLayerCache,
    ) -> MLXArray {
        let frames = hidden.dim(0)
        let projected = input(hidden)
        let values = projected[.ellipsis, ..<width] * frameMask(frames, valid: geometry.valid)
        let history = cache.mean.map { concatenated([$0, values], axis: 0) } ?? values
        let counts = maximum(geometry.weights.sum(axis: -1, keepDims: true), 1)
        let mean = matmul(geometry.weights, history) / counts * meanWeights
        cache.mean = tail(history, geometry.cacheLength)

        let kernel = depthwise.weight.dim(1)
        let radius = kernel / 2
        let past = cache.convolution ?? MLXArray.zeros([radius, width])
        let joined = concatenated([past, values], axis: 0)
        cache.convolution = tail(joined, radius)
        let causal = depthwise.weight[0..., ..<(radius + 1), 0...]
        var convolved = conv1d(joined.expandedDimensions(axis: 0), causal, groups: width).squeezed(axis: 0)
        convolved += depthwise.bias
        let future = MLX.padded(values, widths: [IntOrPair((0, radius)), 0])
        for offset in stride(from: 1, through: radius, by: 1) {
            var visible = [Float](repeating: 0, count: frames)
            for frame in 0..<frames where (geometry.position + frame) % geometry.chunk + offset < geometry.chunk {
                visible[frame] = 1
            }
            let tap = depthwise.weight[0..., radius + offset, 0]
            convolved += future[offset..<(offset + frames)] * tap * MLXArray(visible, [frames, 1])
        }
        return output(activation((convolved + mean) * sigmoid(projected[.ellipsis, width...])))
    }
}

/// 1 for the first `valid` of `frames` frames and 0 after them, shaped `[frames, 1]`.
func frameMask(_ frames: Int, valid: Int) -> MLXArray {
    (MLXArray(Int32(0)..<Int32(frames)) .< Int32(valid)).asType(.float32).reshaped(frames, 1)
}

/// The last `count` frames of `history`, all of them when it is shorter, or none for a count of zero.
private func tail(_ history: MLXArray, _ count: Int) -> MLXArray? {
    guard count > 0 else {
        return nil
    }
    return history[Swift.max(history.dim(0) - count, 0)...]
}

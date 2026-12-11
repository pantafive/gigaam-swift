import Foundation
package import MLX

/// The GigaAM v3 encoder, as the reference `ConformerEncoder` computes it for one recording without padding.
package struct ConformerEncoder {
    /// Feature frames per encoder frame.
    package let subsamplingFactor: Int
    /// The width of the encoder frames.
    package let width: Int
    private let subsampling: [Convolution1D]
    private let rotary: RotaryEmbedding
    private let layers: [ConformerLayer]

    package init(_ configuration: ConformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        let stages = configuration.subsamplingFactor.trailingZeroBitCount
        var subsampling: [Convolution1D] = []
        for stage in 0..<stages {
            subsampling.append(
                try Convolution1D(
                    weights.scoped("pre_encode.conv.\(2 * stage)."),
                    input: stage == 0 ? configuration.featIn : configuration.dModel,
                    output: configuration.dModel,
                    kernel: configuration.subsKernelSize,
                    stride: 2,
                )
            )
        }
        self.subsampling = subsampling
        subsamplingFactor = configuration.subsamplingFactor
        width = configuration.dModel
        rotary = RotaryEmbedding(
            dimension: configuration.dModel / configuration.nHeads,
            base: configuration.rotaryBase,
        )
        var layers: [ConformerLayer] = []
        for index in 0..<configuration.nLayers {
            layers.append(try ConformerLayer(configuration, weights: weights.scoped("layers.\(index).")))
        }
        self.layers = layers
    }

    /// Encodes features of shape `[features, frames]` into `[encoderFrames, dModel]`.
    package func callAsFunction(_ features: MLXArray) -> MLXArray {
        var input = features.transposed()
        for convolution in subsampling {
            input = relu(convolution(input))
        }
        let (cos, sin) = rotary.table(length: input.dim(0))
        for layer in layers {
            input = layer(input, cos: cos, sin: sin)
        }
        return input
    }
}

/// The reference `RotaryPositionalEmbedding`: angles `position · base^(-2i / dimension)`, repeated for both halves.
private struct RotaryEmbedding {
    let dimension: Int
    let base: Int

    /// Cosines and sines of shape `[length, 1, dimension]`, computed in float32 as the reference does.
    func table(length: Int) -> (cos: MLXArray, sin: MLXArray) {
        let half = dimension / 2
        let inverseFrequencies = (0..<half).map { index in
            1 / Float(Foundation.pow(Double(base), Double(Float(2 * index) / Float(dimension))))
        }
        var cosines: [Float] = []
        var sines: [Float] = []
        cosines.reserveCapacity(length * dimension)
        sines.reserveCapacity(length * dimension)
        for position in 0..<length {
            let angles = inverseFrequencies.map { Double(Float(position) * $0) }
            for _ in 0..<2 {
                cosines.append(contentsOf: angles.map { Float(Foundation.cos($0)) })
                sines.append(contentsOf: angles.map { Float(Foundation.sin($0)) })
            }
        }
        return (MLXArray(cosines, [length, 1, dimension]), MLXArray(sines, [length, 1, dimension]))
    }
}

private struct ConformerLayer {
    private static let feedForwardFactor: Float = 0.5
    private let feedForward1Norm: LayerNorm
    private let feedForward1: FeedForward
    private let attentionNorm: LayerNorm
    private let attention: RotaryAttention
    private let convolutionNorm: LayerNorm
    private let convolution: ConformerConvolution
    private let feedForward2Norm: LayerNorm
    private let feedForward2: FeedForward
    private let outputNorm: LayerNorm

    init(_ configuration: ConformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        let width = configuration.dModel
        let hidden = width * configuration.ffExpansionFactor
        feedForward1Norm = try LayerNorm(weights.scoped("norm_feed_forward1."), dimension: width)
        feedForward1 = try FeedForward(weights.scoped("feed_forward1."), width: width, hidden: hidden)
        attentionNorm = try LayerNorm(weights.scoped("norm_self_att."), dimension: width)
        attention = try RotaryAttention(weights.scoped("self_attn."), width: width, heads: configuration.nHeads)
        convolutionNorm = try LayerNorm(weights.scoped("norm_conv."), dimension: width)
        convolution = try ConformerConvolution(configuration, weights: weights.scoped("conv."))
        feedForward2Norm = try LayerNorm(weights.scoped("norm_feed_forward2."), dimension: width)
        feedForward2 = try FeedForward(weights.scoped("feed_forward2."), width: width, hidden: hidden)
        outputNorm = try LayerNorm(weights.scoped("norm_out."), dimension: width)
    }

    func callAsFunction(_ input: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        var residual = input + feedForward1(feedForward1Norm(input)) * Self.feedForwardFactor
        residual += attention(attentionNorm(residual), cos: cos, sin: sin)
        residual += convolution(convolutionNorm(residual))
        residual += feedForward2(feedForward2Norm(residual)) * Self.feedForwardFactor
        return outputNorm(residual)
    }
}

private struct FeedForward {
    private let linear1: Linear
    private let linear2: Linear

    init(_ weights: ModelWeights, width: Int, hidden: Int) throws(GigaAMError) {
        linear1 = try Linear(weights.scoped("linear1."), input: width, output: hidden)
        linear2 = try Linear(weights.scoped("linear2."), input: hidden, output: width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        linear2(silu(linear1(input)))
    }
}

/// Multi-head attention with rotary positions applied to the inputs of the query and key projections.
private struct RotaryAttention {
    private let heads: Int
    private let headDimension: Int
    private let query: Linear
    private let key: Linear
    private let value: Linear
    private let output: Linear

    init(_ weights: ModelWeights, width: Int, heads: Int) throws(GigaAMError) {
        self.heads = heads
        headDimension = width / heads
        query = try Linear(weights.scoped("linear_q."), input: width, output: width)
        key = try Linear(weights.scoped("linear_k."), input: width, output: width)
        value = try Linear(weights.scoped("linear_v."), input: width, output: width)
        output = try Linear(weights.scoped("linear_out."), input: width, output: width)
    }

    func callAsFunction(_ input: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let length = input.dim(0)
        let width = heads * headDimension
        let split = input.reshaped(length, heads, headDimension)
        let half = headDimension / 2
        let rotatedHalves = concatenated([-split[.ellipsis, half...], split[.ellipsis, ..<half]], axis: -1)
        let rotated = (split * cos + rotatedHalves * sin).reshaped(length, width)
        let queries = projectHeads(query(rotated), length: length)
        let keys = projectHeads(key(rotated), length: length)
        let values = projectHeads(value(input), length: length)
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: 1 / Float(headDimension).squareRoot(),
            mask: nil,
        )
        return output(attended.transposed(0, 2, 1, 3).reshaped(length, width))
    }

    private func projectHeads(_ input: MLXArray, length: Int) -> MLXArray {
        input.reshaped(1, length, heads, headDimension).transposed(0, 2, 1, 3)
    }
}

private struct ConformerConvolution {
    private let width: Int
    private let pointwise1: Linear
    private let depthwise: Convolution1D
    private let norm: Norm
    private let pointwise2: Linear

    init(_ configuration: ConformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        width = configuration.dModel
        pointwise1 = try Linear(pointwise: weights.scoped("pointwise_conv1."), input: width, output: 2 * width)
        depthwise = try Convolution1D(
            weights.scoped("depthwise_conv."),
            input: width,
            output: width,
            kernel: configuration.convKernelSize,
            groups: width,
        )
        switch configuration.convNormType {
        case .layerNorm:
            norm = .layer(try LayerNorm(weights.scoped("batch_norm."), dimension: width))
        case .batchNorm:
            norm = .batch(try BatchNorm(weights.scoped("batch_norm."), dimension: width))
        }
        pointwise2 = try Linear(pointwise: weights.scoped("pointwise_conv2."), input: width, output: width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let expanded = pointwise1(input)
        let gated = expanded[.ellipsis, ..<width] * sigmoid(expanded[.ellipsis, width...])
        return pointwise2(silu(norm(depthwise(gated))))
    }

    private enum Norm {
        case layer(LayerNorm)
        case batch(BatchNorm)

        func callAsFunction(_ input: MLXArray) -> MLXArray {
            switch self {
            case .layer(let norm):
                norm(input)
            case .batch(let norm):
                norm(input)
            }
        }
    }
}

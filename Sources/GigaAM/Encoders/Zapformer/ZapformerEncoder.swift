import Foundation
package import MLX

/// The GigaAM v4 encoder, as the reference `ZapformerEncoder` computes it offline for one recording without padding.
package struct ZapformerEncoder {
    /// The width of the encoder frames.
    package let width: Int
    let frontend: ZapformerFrontend
    let stacks: [ZapformerStack]
    let outputScale: MLXArray
    let outputEpsilon: MLXArray
    let attentionWindows: [Int: AttentionWindow]

    /// The encoder with its weights under the reference `encoder.` prefix removed.
    package init(_ configuration: ZapformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        width = configuration.embedDim
        attentionWindows = configuration.attentionWindows
        frontend = try ZapformerFrontend(configuration, weights: weights.scoped("encoder_embed."))
        // The stacks share one bank of rotary tables. The checkpoint also holds a copy of a stack's table under the
        // stack, bit-equal to the shared one in every v4 checkpoint and tiny model, which loading skips.
        let tables = weights.scoped("encoder.rope_bank.tables.")
        var stacks: [ZapformerStack] = []
        for (index, stack) in configuration.stacks.enumerated() {
            let key = "ed\(stack.queryDim)_S\(configuration.maxSeqLen)_b10000."
            let shape = [1, 1, configuration.maxSeqLen, stack.queryDim / 2]
            let rotary = RotaryTable(
                cos: try tables(key + "cos", shape: shape).reshaped(configuration.maxSeqLen, stack.queryDim / 2),
                sin: try tables(key + "sin", shape: shape).reshaped(configuration.maxSeqLen, stack.queryDim / 2),
            )
            for part in ["cos", "sin"] {
                weights.skip("encoder.encoders.\(index).rope_bank.tables.\(key)\(part)")
            }
            stacks.append(
                try ZapformerStack(
                    stack,
                    embedDim: configuration.embedDim,
                    rotary: rotary,
                    weights: weights.scoped("encoder.encoders.\(index)."),
                )
            )
        }
        self.stacks = stacks
        outputScale = try weights("encoder.out_norm.scale", shape: [])
        outputEpsilon = try weights("encoder.out_norm.eps", shape: [])
    }

    /// Encodes features of shape `[features, frames]` into `[encoderFrames, width]`.
    package func callAsFunction(_ features: MLXArray) -> MLXArray {
        var input = frontend(features.transposed())
        let frames = input.dim(0)
        // The reference pads to a multiple of every downsampling and masks the padding in attention and in the
        // convolution module, so padded frames never reach real ones; each stack pads only what it merges instead.
        for stack in stacks {
            let merged = (frames + stack.downsampling - 1) / stack.downsampling
            let padding = merged * stack.downsampling - frames
            let padded = padding == 0 ? input : MLX.padded(input, widths: [IntOrPair((0, padding)), 0])
            let output = stack(padded.reshaped(merged, stack.downsampling * width))
            input = output.reshaped(merged * stack.downsampling, width)[..<frames]
        }
        return outputNorm(input)
    }

    /// The reference `RmsNorm` after the last stack.
    func outputNorm(_ input: MLXArray) -> MLXArray {
        let meanSquare = mean(input * input, axis: -1, keepDims: true) + outputEpsilon * outputEpsilon
        return input * (outputScale / sqrt(meanSquare))
    }
}

/// The reference `RoPETable` buffers: cosines and sines of shape `[maxSeqLen, queryDim / 2]`.
///
/// The tables come from the weights rather than being recomputed, because v4 stores them rounded to float16.
struct RotaryTable {
    let cos: MLXArray
    let sin: MLXArray

    /// Rotates interleaved pairs of `input`, shaped `[heads, frames, queryDim]`, by their frame's angles.
    func rotate(_ input: MLXArray) -> MLXArray {
        let frames = input.dim(1)
        precondition(frames <= cos.dim(0), "Loading checks that a 30-second segment fits the rotary tables")
        let pairs = input.reshaped(input.dim(0), frames, -1, 2)
        let even = pairs[.ellipsis, 0]
        let odd = pairs[.ellipsis, 1]
        let cos = cos[..<frames]
        let sin = sin[..<frames]
        return stacked([even * cos - odd * sin, even * sin + odd * cos], axis: -1).reshaped(input.shape)
    }
}

/// The causal Conv2d front end: three convolutions over time and mel bands, a ConvNeXt block and a projection of
/// every frame's channels and bands.
struct ZapformerFrontend {
    let convolutions: [Convolution2D]
    let depthwise: Convolution2D
    let pointwise1: Linear
    let pointwise2: Linear
    let output: Linear

    init(_ configuration: ZapformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        let channels = configuration.frontendChannels
        convolutions = [
            try Convolution2D(weights.scoped("conv1."), input: 1, output: channels[0], kernel: 3),
            try Convolution2D(
                weights.scoped("conv2."),
                input: channels[0],
                output: channels[1],
                kernel: 3,
                stride: 2,
                padding: [1, 0],
            ),
            try Convolution2D(
                weights.scoped("conv3."),
                input: channels[1],
                output: channels[2],
                kernel: 3,
                stride: 2,
                padding: [1, 0],
            ),
        ]
        let last = channels[2]
        depthwise = try Convolution2D(
            weights.scoped("convnext.depthwise_conv."),
            input: last,
            output: last,
            kernel: 3,
            groups: last,
        )
        pointwise1 = try Linear(
            pointwise: weights.scoped("convnext.pointwise_conv1."),
            input: last,
            output: 3 * last,
            spatialAxes: 2,
        )
        pointwise2 = try Linear(
            pointwise: weights.scoped("convnext.pointwise_conv2."),
            input: 3 * last,
            output: last,
            spatialAxes: 2,
        )
        let bands = ((configuration.inChannels - 1) / 2 - 1) / 2
        output = try Linear(weights.scoped("out."), input: last * bands, output: configuration.embedDim)
    }

    /// Maps features of shape `[frames, bands]` to `[frames / 4, embedDim]`, rounding the frame count up.
    func callAsFunction(_ features: MLXArray) -> MLXArray {
        var input = features.reshaped(1, features.dim(0), features.dim(1), 1)
        input = silu(convolutions[0](Self.causalPadding(input)))
        input = silu(convolutions[1](input))
        input = silu(convolutions[2](input))
        input += pointwise2(silu(pointwise1(depthwise(Self.causalPadding(input)))))
        let frames = input.dim(1)
        // The reference flattens channels first, then bands.
        return output(input.squeezed(axis: 0).transposed(0, 2, 1).reshaped(frames, -1))
    }

    /// Two frames of the past and one band on either side, as the causal reference pads 3x3 kernels.
    static func causalPadding(_ input: MLXArray) -> MLXArray {
        MLX.padded(input, widths: [0, IntOrPair((2, 0)), 1, 0])
    }
}

/// Layers at one frame rate, with a projection in and its transpose out around a weighted sum of the layer outputs.
struct ZapformerStack {
    /// The reference `OrthogonalLinear` initializes weights with this RMS and rescales them by it.
    static let weightRMS = 0.3

    let downsampling: Int
    let projection: MLXArray
    let residualScales: MLXArray
    let inputScale: MLXArray
    let rotary: RotaryTable
    let layers: [ZapformerLayer]

    init(
        _ configuration: ZapformerStackConfiguration,
        embedDim: Int,
        rotary: RotaryTable,
        weights: ModelWeights,
    ) throws(GigaAMError) {
        downsampling = configuration.downsampling
        let input = configuration.downsampling * embedDim
        let scale = Float(1 / Double(input).squareRoot() / Self.weightRMS)
        projection = try weights("proj.weight", shape: [configuration.width, input]) * scale
        residualScales = try weights("residual_scales", shape: [configuration.layers + 1])
        inputScale = try weights("input_scale", shape: [1])
        self.rotary = rotary
        var layers: [ZapformerLayer] = []
        for index in 0..<configuration.layers {
            layers.append(try ZapformerLayer(configuration, weights: weights.scoped("layers.\(index).")))
        }
        self.layers = layers
    }

    /// Maps merged frames of shape `[frames, downsampling · embedDim]` to the same shape.
    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let projected = matmul(input, projection.transposed())
        var bypass = residualScales[0] * projected
        var hidden = inputScale * projected
        for (index, layer) in layers.enumerated() {
            hidden = layer(hidden, rotary: rotary)
            bypass += residualScales[index + 1] * hidden
        }
        return input + matmul(bypass, projection)
    }
}

/// The reference `RMSNormTorch`.
struct RMSNorm {
    static let epsilon: Float = 1e-6
    let weight: MLXArray

    init(_ weights: ModelWeights, dimension: Int) throws(GigaAMError) {
        weight = try weights("weight", shape: [dimension])
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(input, weight: weight, eps: Self.epsilon)
    }
}

struct ZapformerLayer {
    static let updateFactor: Float = 0.25
    let feedForward1: ZapformerFeedForward
    let attention: ZapformerAttention
    let convolution: ZapformerConvolution?
    let feedForward2: ZapformerFeedForward?
    let norm: RMSNorm

    init(_ configuration: ZapformerStackConfiguration, weights: ModelWeights) throws(GigaAMError) {
        let width = configuration.width
        let hidden = width * configuration.feedForwardMultiple
        feedForward1 = try ZapformerFeedForward(weights.scoped("feed_forward1."), width: width, hidden: hidden)
        attention = try ZapformerAttention(configuration, weights: weights.scoped("self_attn."))
        if configuration.convolutionKernel > 0 {
            convolution = try ZapformerConvolution(
                weights.scoped("conv_module."),
                width: width,
                kernel: configuration.convolutionKernel,
            )
            feedForward2 = try ZapformerFeedForward(weights.scoped("feed_forward2."), width: width, hidden: hidden)
        } else {
            convolution = nil
            feedForward2 = nil
        }
        norm = try RMSNorm(weights.scoped("norm."), dimension: width)
    }

    func callAsFunction(_ input: MLXArray, rotary: RotaryTable) -> MLXArray {
        var hidden = input + feedForward1(input)
        hidden += attention(queries: input, values: hidden, rotary: rotary)
        if let convolution {
            hidden += convolution(hidden)
        }
        if let feedForward2 {
            hidden += feedForward2(hidden)
        }
        return norm(input + Self.updateFactor * (hidden - input))
    }
}

struct ZapformerFeedForward {
    let input: Linear
    let output: Linear

    init(_ weights: ModelWeights, width: Int, hidden: Int) throws(GigaAMError) {
        input = try Linear(weights.scoped("in_proj."), input: width, output: hidden)
        output = try Linear(weights.scoped("out_proj."), input: hidden, output: width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        output(silu(self.input(input)))
    }
}

/// Attention whose queries and keys come from the layer's input and whose gated values come from the residual
/// stream after the first feed-forward module.
struct ZapformerAttention {
    let heads: Int
    let queryDim: Int
    let valueDim: Int
    let norm: RMSNorm
    let queryKey: Linear
    let valueGates: Linear
    let output: Linear

    init(_ configuration: ZapformerStackConfiguration, weights: ModelWeights) throws(GigaAMError) {
        heads = configuration.heads
        queryDim = configuration.queryDim
        valueDim = configuration.valueDim
        let width = configuration.width
        norm = try RMSNorm(weights.scoped("in_norm."), dimension: width)
        queryKey = try Linear(weights.scoped("qk_in_proj."), input: width, output: 2 * heads * queryDim)
        valueGates = try Linear(weights.scoped("vg_in_proj."), input: width, output: 3 * heads * valueDim)
        output = try Linear(weights.scoped("out_proj."), input: heads * valueDim, output: width)
    }

    func callAsFunction(queries queryInput: MLXArray, values valueInput: MLXArray, rotary: RotaryTable) -> MLXArray {
        attend(queries: queryInput, values: valueInput, rotary: rotary, mask: nil, past: 0)
    }

    /// Attention of the frames after the first `past` of the inputs to every frame of them that `mask` allows.
    ///
    /// The rotary angles count from the first frame of the inputs, cached history included, as the reference
    /// streaming path counts them.
    func attend(
        queries queryInput: MLXArray,
        values valueInput: MLXArray,
        rotary: RotaryTable,
        mask: MLXArray?,
        past: Int,
    ) -> MLXArray {
        let frames = queryInput.dim(0) - past
        let queryWidth = heads * queryDim
        let valueWidth = heads * valueDim
        let queryKeys = queryKey(norm(queryInput))
        let queries = rotary.rotate(splitHeads(queryKeys[.ellipsis, ..<queryWidth], size: queryDim))[0..., past...]
        let keys = rotary.rotate(splitHeads(queryKeys[.ellipsis, queryWidth...], size: queryDim))
        let valuesAndGates = valueGates(valueInput)
        let gatedValues =
            valuesAndGates[.ellipsis, ..<valueWidth]
            * sigmoid(valuesAndGates[.ellipsis, valueWidth..<(2 * valueWidth)])
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries.expandedDimensions(axis: 0),
            keys: keys.expandedDimensions(axis: 0),
            values: splitHeads(gatedValues, size: valueDim).expandedDimensions(axis: 0),
            scale: 1 / Float(queryDim).squareRoot(),
            mask: mask,
        )
        let merged = attended.squeezed(axis: 0).transposed(1, 0, 2).reshaped(frames, valueWidth)
        return output(merged * sigmoid(valuesAndGates[past..., (2 * valueWidth)...]))
    }

    /// `[frames, heads · size]` as `[heads, frames, size]`.
    func splitHeads(_ input: MLXArray, size: Int) -> MLXArray {
        input.reshaped(input.dim(0), heads, size).transposed(1, 0, 2)
    }
}

/// A gated depthwise convolution plus the weighted mean of the whole segment.
struct ZapformerConvolution {
    let width: Int
    let input: Linear
    let depthwise: Convolution1D
    let meanWeights: MLXArray
    let output: Linear

    init(_ weights: ModelWeights, width: Int, kernel: Int) throws(GigaAMError) {
        self.width = width
        input = try Linear(weights.scoped("in_proj."), input: width, output: 2 * width)
        depthwise = try Convolution1D(
            weights.scoped("depthwise_conv."),
            input: width,
            output: width,
            kernel: kernel,
            groups: width,
        )
        meanWeights = try weights("weighted_mean.weights", shape: [width])
        output = try Linear(weights.scoped("out_proj."), input: width, output: width)
    }

    func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        let projected = input(hidden)
        let values = projected[.ellipsis, ..<width]
        let mean = values.mean(axis: 0, keepDims: true) * meanWeights
        return output(silu((depthwise(values) + mean) * sigmoid(projected[.ellipsis, width...])))
    }
}

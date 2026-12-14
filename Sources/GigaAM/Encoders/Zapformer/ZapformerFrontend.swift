import MLX

/// The causal Conv2d front end: three convolutions over time and mel bands, a ConvNeXt block and a projection of
/// every frame's channels and bands.
struct ZapformerFrontend {
    let convolutions: [Convolution2D]
    let depthwise: Convolution2D
    let pointwise1: Linear
    let pointwise2: Linear
    let output: Linear
    let activation: ZapformerActivation

    init(_ configuration: ZapformerConfiguration, weights: ModelWeights) throws(GigaAMError) {
        activation = configuration.activation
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
        input = activation(convolutions[0](Self.causalPadding(input)))
        input = activation(convolutions[1](input))
        input = activation(convolutions[2](input))
        input += pointwise2(activation.left(pointwise1(depthwise(Self.causalPadding(input)))))
        let frames = input.dim(1)
        // The reference flattens channels first, then bands.
        return output(input.squeezed(axis: 0).transposed(0, 2, 1).reshaped(frames, -1))
    }

    /// Two frames of the past and one band on either side, as the causal reference pads 3x3 kernels.
    static func causalPadding(_ input: MLXArray) -> MLXArray {
        MLX.padded(input, widths: [0, IntOrPair((2, 0)), 1, 0])
    }
}

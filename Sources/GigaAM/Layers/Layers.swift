import Foundation
import MLX

/// A fully connected layer, `input · weightᵀ + bias`, as `torch.nn.Linear` computes it.
struct Linear {
    private let weight: MLXArray
    private let bias: MLXArray?

    /// A `torch.nn.Linear` with weights `[output, input]`.
    init(_ weights: ModelWeights, input: Int, output: Int, bias: Bool = true) throws(GigaAMError) {
        weight = try weights("weight", shape: [output, input]).transposed()
        self.bias = bias ? try weights("bias", shape: [output]) : nil
    }

    /// A `torch.nn.Conv1d` or, with two `spatialAxes`, a `torch.nn.Conv2d` with kernel size 1, stored channels-last
    /// as `[output, 1, input]` or `[output, 1, 1, input]`.
    init(pointwise weights: ModelWeights, input: Int, output: Int, spatialAxes: Int = 1) throws(GigaAMError) {
        let shape = [output] + Array(repeating: 1, count: spatialAxes) + [input]
        weight = try weights("weight", shape: shape).reshaped(output, input).transposed()
        bias = try weights("bias", shape: [output])
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        guard let bias else {
            return matmul(input, weight)
        }
        return addMM(bias, input, weight)
    }
}

/// `torch.nn.LayerNorm` over the last axis.
struct LayerNorm {
    private static let epsilon: Float = 1e-5
    private let weight: MLXArray
    private let bias: MLXArray

    init(_ weights: ModelWeights, dimension: Int) throws(GigaAMError) {
        weight = try weights("weight", shape: [dimension])
        bias = try weights("bias", shape: [dimension])
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        layerNorm(input, weight: weight, bias: bias, eps: Self.epsilon)
    }
}

/// `torch.nn.BatchNorm1d` in inference mode over the last axis, folded into a scale and a shift.
struct BatchNorm {
    private static let epsilon: Float = 1e-5
    private let scale: MLXArray
    private let shift: MLXArray

    init(_ weights: ModelWeights, dimension: Int) throws(GigaAMError) {
        let mean = try weights("running_mean", shape: [dimension])
        let variance = try weights("running_var", shape: [dimension])
        scale = try weights("weight", shape: [dimension]) * rsqrt(variance + Self.epsilon)
        shift = try weights("bias", shape: [dimension]) - mean * scale
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        input * scale + shift
    }
}

/// A `torch.nn.Conv1d` over `[time, channels]` with its kernel stored channels-last as `[output, kernel, input]`.
struct Convolution1D {
    let weight: MLXArray
    let bias: MLXArray
    private let stride: Int
    private let padding: Int
    private let groups: Int

    init(
        _ weights: ModelWeights,
        input: Int,
        output: Int,
        kernel: Int,
        stride: Int = 1,
        groups: Int = 1,
    ) throws(GigaAMError) {
        weight = try weights("weight", shape: [output, kernel, input / groups])
        bias = try weights("bias", shape: [output])
        self.stride = stride
        padding = (kernel - 1) / 2
        self.groups = groups
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let batch = input.expandedDimensions(axis: 0)
        let output = conv1d(batch, weight, stride: stride, padding: padding, groups: groups)
        return output.squeezed(axis: 0) + bias
    }
}

/// A `torch.nn.Conv2d` over `[1, height, width, channels]` with its kernel stored channels-last as
/// `[output, kernel, kernel, input / groups]`.
struct Convolution2D {
    private let weight: MLXArray
    private let bias: MLXArray
    private let stride: IntOrPair
    private let padding: IntOrPair
    private let groups: Int

    init(
        _ weights: ModelWeights,
        input: Int,
        output: Int,
        kernel: Int,
        stride: Int = 1,
        padding: IntOrPair = 0,
        groups: Int = 1,
    ) throws(GigaAMError) {
        weight = try weights("weight", shape: [output, kernel, kernel, input / groups])
        bias = try weights("bias", shape: [output])
        self.stride = IntOrPair(stride)
        self.padding = padding
        self.groups = groups
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        self(input, padding: padding)
    }

    /// The convolution with `padding` in place of its own, for input that already holds its context.
    func callAsFunction(_ input: MLXArray, padding: IntOrPair) -> MLXArray {
        conv2d(input, weight, stride: stride, padding: padding, groups: groups) + bias
    }
}

/// The SiLU activation, `input · σ(input)`.
func silu(_ input: MLXArray) -> MLXArray {
    input * sigmoid(input)
}

/// The ReLU activation.
func relu(_ input: MLXArray) -> MLXArray {
    maximum(input, 0)
}

import MLX
import Testing

/// How far a computed array may be from its reference: every element must satisfy
/// `|actual - expected| <= absolute + relative * |expected|`.
///
/// Every tolerance the tests use is defined here with the reason for its size, so a loosened bound shows up in one
/// place in review.
struct Tolerance: CustomStringConvertible {
    /// Log-mel features in bands at most 60 dB below the loudest band of their frame.
    ///
    /// The FFT rounds relative to the frame's energy, so the logarithm of a quiet band is only as exact as the frame
    /// is loud. In these bands MLX on Apple silicon differs from PyTorch's float32 reference by up to 4.4e-4.
    static let audibleLogMel = Self(absolute: 2e-3, relative: 0)

    /// Log-mel features in bands at most 100 dB below the loudest band of their frame.
    ///
    /// MLX differs by up to 2.2e-2 on a synthetic chirp and 5.5e-3 on speech. Deeper bands hold the float32 rounding
    /// noise of both implementations, up to 0.33 on the chirp. A v3 model's features computed with exact instead of
    /// its bfloat16 window and filters differ by several units here, and that reversed decisions of the real models.
    static let quietLogMel = Self(absolute: 3e-2, relative: 0)

    /// Mel band power divided by the power of the frame's loudest band, in every band.
    ///
    /// MLX on Apple silicon differs from the reference by up to 1.1e-5.
    static let relativeMelPower = Self(absolute: 1e-4, relative: 0)

    /// Encoder outputs in float32.
    ///
    /// MLX on Apple silicon differs from the reference by up to 5.2e-6 on the tiny Conformer models and 9.1e-7 on the
    /// tiny Zapformer models. Dropping the convolution mean, the input scale or a norm weight moves a tiny Zapformer's
    /// outputs by at least 2.9e-3 on every clip, and unrotated keys by at least 2e-4 on every clip of more than one
    /// encoded frame.
    static let encoderOutput = Self(absolute: 3e-5, relative: 0)

    /// Decision logits of a tiny model's head: half the model's decision margin, at most 1e-3.
    ///
    /// The margin is the smallest gap between the two best classes of any greedy decision the reference took. No
    /// error below half of it can reverse a decision, and a transducer then feeds the same tokens to its predictor,
    /// so a token mismatch always shows up first as a logit mismatch. The `tools` CI job fails when the heads of the
    /// committed weights, run by PyTorch on Linux on the committed encoder outputs, drift from the recorded logits by
    /// more than half of this budget.
    static func decisionLogits(margin: Float) -> Self {
        Self(absolute: Swift.min(1e-3, margin / 2), relative: 0)
    }

    let absolute: Float
    let relative: Float

    var description: String {
        "absolute \(absolute), relative \(relative)"
    }
}

/// Records an issue when two arrays differ in shape or any element differs by more than the tolerance.
///
/// The issue names the worst element by its flat index, so a failure points at the frame or channel to inspect.
func expectClose(
    _ actual: MLXArray,
    _ expected: MLXArray,
    within tolerance: Tolerance,
    _ name: String,
    sourceLocation: SourceLocation = #_sourceLocation,
) {
    guard actual.shape == expected.shape else {
        Issue.record(
            "\(name): shape \(actual.shape) differs from the reference \(expected.shape)",
            sourceLocation: sourceLocation,
        )
        return
    }
    guard actual.size > 0 else {
        return
    }

    let actual = actual.asType(.float32).flattened()
    let expected = expected.asType(.float32).flattened()
    if isNaN(actual).any().item(Bool.self) {
        Issue.record("\(name): the result contains NaN", sourceLocation: sourceLocation)
        return
    }

    let difference = abs(actual - expected)
    let excess = difference - (tolerance.absolute + tolerance.relative * abs(expected))
    let worst = excess.argMax().item(Int.self)
    if excess[worst].item(Float.self) > 0 {
        let message =
            "\(name): element \(worst) is \(actual[worst].item(Float.self)), "
            + "the reference is \(expected[worst].item(Float.self)), "
            + "the difference \(difference[worst].item(Float.self)) exceeds the tolerance (\(tolerance))"
        Issue.record(Comment(rawValue: message), sourceLocation: sourceLocation)
    }
}

/// Records an issue when computed decision logits could take a different decision than the reference.
///
/// The fixtures store the best classes of every reference decision and their logits, best first. The logits of those
/// classes must match within the tolerance, and every other class must stay below the last stored logit plus the
/// tolerance, which full logits within the tolerance would also satisfy. `actual` has shape `[decisions, classes]`,
/// `best` and `classes` have shape `[decisions, stored classes]`.
func expectDecisions(
    _ actual: MLXArray,
    best: MLXArray,
    classes: MLXArray,
    within tolerance: Tolerance,
    _ name: String,
    sourceLocation: SourceLocation = #_sourceLocation,
) {
    guard actual.ndim == 2, best.ndim == 2, actual.dim(0) == best.dim(0) else {
        Issue.record(
            "\(name): \(actual.shape) logits for reference decisions \(best.shape)",
            sourceLocation: sourceLocation,
        )
        return
    }
    let indices = classes.asType(.int32)
    expectClose(takeAlong(actual, indices, axis: -1), best, within: tolerance, name, sourceLocation: sourceLocation)

    let others = putAlong(actual, indices, values: MLXArray(-Float.infinity), axis: -1).max(axis: -1)
    let excess = others - (best[.ellipsis, -1] + tolerance.absolute)
    let worst = excess.argMax().item(Int.self)
    if excess[worst].item(Float.self) > 0 {
        let message =
            "\(name): decision \(worst) gives a class outside the reference's best \(best.dim(1)) "
            + "the logit \(others[worst].item(Float.self)), above \(best[worst, -1].item(Float.self)) "
            + "plus the tolerance (\(tolerance))"
        Issue.record(Comment(rawValue: message), sourceLocation: sourceLocation)
    }
}

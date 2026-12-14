import MLX

/// The reference `_zap_activation`: SiLU for v4, or for GigaAM Multilingual the `swish` pair of shifted SiLUs,
/// `SwishL` in the front end's ConvNeXt block and `SwishR` everywhere else.
package enum ZapformerActivation: Sendable {
    case silu
    case swish

    /// `SwishR`, or SiLU.
    func callAsFunction(_ input: MLXArray) -> MLXArray {
        switch self {
        case .silu:
            GigaAM.silu(input)
        case .swish:
            GigaAM.silu(0.683202862739563 * input - 0.31602001190185547) - 0.012898006476461887 * input
                + 0.133248575988922
        }
    }

    /// `SwishL`, or SiLU.
    func left(_ input: MLXArray) -> MLXArray {
        switch self {
        case .silu:
            GigaAM.silu(input)
        case .swish:
            GigaAM.silu(0.639521598815918 * input - 2.087040662765503) - 0.021007252857089043 * input
                + 0.2303316444158554
        }
    }
}

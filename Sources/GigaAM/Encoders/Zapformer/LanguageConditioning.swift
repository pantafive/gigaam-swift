import Foundation
import MLX

/// The language conditioning of GigaAM Multilingual for one language tag, as the reference `LanguageFiLM` and
/// `LanguageLateFusion` compute it.
///
/// The embedding is fixed, so the FiLM scales and shifts and the embedding's share of the late-fusion input are
/// computed once at load.
struct LanguageConditioning {
    /// The scale and shift of each conditioned layer, by layer index counted across stacks.
    let modulations: [Int: Modulation]
    let fusion: LateFusion?

    /// Reads the embedding and late-fusion weights from `weights` and the FiLM projections from `encoderWeights`, and
    /// conditions on `language`, or on the model's default tag when it is `nil`.
    init(
        _ configuration: LanguageConditioningConfiguration,
        language: String?,
        layerWidths: [Int],
        encoderWidth: Int,
        weights: ModelWeights,
        encoderWeights: ModelWeights,
    ) throws(GigaAMError) {
        let dimension = configuration.embeddingDim
        let table = try weights("language_embedding.weight", shape: [configuration.numSlots, dimension])
        let slots: [Float]
        if let language {
            slots = try configuration.slots(of: language)
        } else {
            slots = try configuration.defaultSlots()
        }
        let embedding = matmul(MLXArray(slots), table)
        var modulations: [Int: Modulation] = [:]
        for layer in try configuration.filmLayers(of: layerWidths.count) {
            let width = layerWidths[layer]
            let projection = try Linear(
                encoderWeights.scoped("language_film.projections.\(layer)."),
                input: dimension,
                output: 2 * width,
            )
            let values = projection(embedding)
            modulations[layer] = Modulation(scale: 1 + values[..<width], shift: values[width...])
        }
        self.modulations = modulations
        fusion = try configuration.lateFusion.map { settings throws(GigaAMError) in
            try LateFusion(
                weights.scoped("language_fusion.kernel."),
                width: encoderWidth,
                hidden: settings.hidden,
                embedding: embedding,
            )
        }
    }

    /// `hidden * (1 + gamma) + beta` for one layer's output.
    struct Modulation {
        let scale: MLXArray
        let shift: MLXArray

        func callAsFunction(_ hidden: MLXArray) -> MLXArray {
            hidden * scale + shift
        }
    }

    /// `frames + MLP([frames, embedding])`, with the embedding's product folded into the first bias.
    struct LateFusion {
        let frameWeight: MLXArray
        let bias: MLXArray
        let output: Linear

        init(_ weights: ModelWeights, width: Int, hidden: Int, embedding: MLXArray) throws(GigaAMError) {
            let dimension = embedding.dim(0)
            let input = try weights("0.weight", shape: [hidden, width + dimension])
            frameWeight = input[0..., ..<width].transposed()
            bias = try weights("0.bias", shape: [hidden]) + matmul(input[0..., width...], embedding)
            output = try Linear(weights.scoped("3."), input: hidden, output: width)
        }

        func callAsFunction(_ frames: MLXArray) -> MLXArray {
            frames + output(relu(addMM(bias, frames, frameWeight)))
        }
    }
}

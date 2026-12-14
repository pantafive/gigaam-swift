import Foundation

/// The release of each catalog model that this library version pins, by model identifier.
///
/// Each release is a revision of the model's repository `pantafive/gigaam-<identifier>-mlx` on Hugging Face, which
/// holds the directory that `gigaam-convert` wrote; `gigaam-publish` uploads it and writes this file.
enum ModelCatalog {  // swiftlint:disable:this type_body_length
    private typealias File = ModelRelease.File

    static let releases: [String: ModelRelease] = Dictionary(
        uniqueKeysWithValues: [
            release(
                "v3-ctc",
                revision: "b3b7ce23dd23325297d3f2ed1772ed469bc5d8e6",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 709,
                        sha256: "f5d7fe380fc4218d288082016fee8834de9df161ddd6e59a9b85adf5e9f2fa1a",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 1_385,
                        sha256: "cc5c22a9926a7ab84e99a7114c1085b673e1efe9590cb9adf8b90e1b511e7ab1",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 441_572_312,
                        sha256: "47ec7c0d93d1628150953e6ae2f3d916436a963f7082cedfdb68cdd2e6ef19bd",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "v3-rnnt",
                revision: "8872b6fd32f6f918f162b2a23f4e08ac55543dfc",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 711,
                        sha256: "756554f0a0fed69f107066425cc68cb52aefe9d2f334bb91e0bb5e1a19f7ee62",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 1_625,
                        sha256: "673487d3a432bac3f2f93cf02b97e5ab81aa57294d87365009556cccfffe6502",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 446_238_000,
                        sha256: "95355b13d2622173bd543f1b62649d6b5cb57974fc3e0aa09a5ec2489a4bf383",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "v3-e2e-ctc",
                revision: "e8fb74e1ff6c1b25c8ad6c1c8ecd4eff32aed343",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 938,
                        sha256: "05bd51e9d9c3bb40664a8b3a9ce5cedfc7b52ed1ff4966075f1adc2de957e21f",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 4_873,
                        sha256: "86ed80f34a633483cfd22f825119436319d78f50cbbe2f4afdb100c1b9648d6e",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 442_258_268,
                        sha256: "9f18373be4c16a15e51b97da95e927ab5928c1208ed665487be865911a4d4ecd",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "v3-e2e-rnnt",
                revision: "4f0276e8024b66a39a00ad49c0ae5ab5acc33b9d",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 942,
                        sha256: "5b6787421152a544ccf5e261f41c099c288344917d956f8baff34e6128dbba7d",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 21_815,
                        sha256: "8966f62795fbc30534b9b7760abadc65bcac93250ca40ac2cb9b7eec835c5882",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 448_778_956,
                        sha256: "a1e66e92ea4cca13fa9042f1eb7f18a579528f88c8dc558f4a2d20c74b969832",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "v4-ctc",
                revision: "2ef47c60e4931561d84822fb42b757a671884ca5",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 709,
                        sha256: "08713a9119ccc7406eae0cac9de1241105a1a4b9b17b09dc50f16d40f23d6f25",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 4_585,
                        sha256: "07b4a648caba2d5442397856717ad0cb948c1d085f6c18be92f4851e98234dd1",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 472_287_994,
                        sha256: "3f204e551859e5014133f3529bbe3ccfb059cb2c4b9f73c2acb976b2a30d5f8b",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "v4-rnnt",
                revision: "81ccbcc769fe4ad0f33a6da6329d144072dd095c",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 1_157,
                        sha256: "25aef245e85b85d13bbd0f94465c7d5d5216e626e34b711566e6c0a9f22dfc25",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 37_637,
                        sha256: "6adfdbdb50aec1b579b1bb477caabe3c7196de90de06027ba33072596b60828f",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 486_273_806,
                        sha256: "155ff3e9a4a5e70eb460ba4f6bed5b918358aab3b484f3adafdbc5242e798a03",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
            release(
                "multilingual-v2-rnnt",
                revision: "bc44c55d0c50295920e7aef8978d3c647c62e35e",
                files: [
                    File(
                        path: "LICENSE",
                        size: 1_061,
                        sha256: "d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925",
                    ),
                    File(
                        path: "SOURCE.json",
                        size: 1_235,
                        sha256: "a4a7a70aa8f4f54beac20ea43af68014d5435deed12e33850333eb2a44b55120",
                    ),
                    File(
                        path: "gigaam.json",
                        size: 101_284,
                        sha256: "a52aac92c65e104c61a7a3c1dad603e88d669a364cfc5c84343b14cbe4a5fc1a",
                    ),
                    File(
                        path: "model.safetensors",
                        size: 1_574_761_482,
                        sha256: "5ee1c4279d6d8b0ba20f17984629a0ec3a7dc22992b202671ab28cdfe390141c",
                    ),
                    File(
                        path: "vad/gigaam.json",
                        size: 694,
                        sha256: "086f78424cd9e2d21f16b0035fc7bf9e36b43acfe357eb5d1c3330cdbcac101d",
                    ),
                    File(
                        path: "vad/model.safetensors",
                        size: 5_378_188,
                        sha256: "51ff7f7c3f4a8710d20513bb1512a0bdeae04419e56a9482dc3455d4f7bff8c9",
                    ),
                ],
            ),
        ].compactMap { $0 }
    )

    /// The release of `identifier` at `revision` of its Hugging Face repository; `nil` only for an identifier that
    /// cannot be part of a URL, which `CatalogRulesTests` reports as a model without a release.
    private static func release(_ identifier: String, revision: String, files: [File]) -> (String, ModelRelease)? {
        guard
            let base = URL(string: "https://huggingface.co/pantafive/gigaam-\(identifier)-mlx/resolve/\(revision)")
        else {
            return nil
        }
        return (identifier, ModelRelease(identifier: identifier, revision: revision, baseURL: base, files: files))
    }
}

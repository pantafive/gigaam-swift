/// The release of each catalog model that this library version pins, by model identifier.
///
/// `gigaam-convert` writes the sizes and digests to `catalog.json`; they are copied here once the converted weights
/// are published. Until then the store reports every model as not downloaded and refuses to download it.
enum ModelCatalog {
    static let releases: [String: ModelRelease] = [:]
}

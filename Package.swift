// swift-tools-version: 6.2

import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility"),
    .treatAllWarnings(as: .error),
]

let package = Package(
    name: "gigaam-swift",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "GigaAM", targets: ["GigaAM"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.3"..<"0.34.0")
    ],
    targets: [
        .target(
            name: "GigaAM",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift")
            ],
            swiftSettings: swiftSettings,
        ),
        .testTarget(
            name: "GigaAMTests",
            dependencies: [
                "GigaAM",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            resources: [
                .copy("Fixtures")
            ],
            swiftSettings: swiftSettings,
        ),
        .testTarget(
            name: "GigaAMModelTests",
            dependencies: ["GigaAM"],
            resources: [
                .copy("Fixtures")
            ],
            swiftSettings: swiftSettings,
        ),
    ],
    swiftLanguageModes: [.v6],
)

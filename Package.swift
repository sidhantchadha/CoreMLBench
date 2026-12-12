// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "CoreMLBench",
    platforms: [
        .macOS(.v13),
        .iOS(.v16)
    ],
    products: [
        .library(name: "CoreMLBench", targets: ["CoreMLBench"]),
        .executable(name: "coreml-bench", targets: ["coreml-bench"])
    ],
    targets: [
        .target(name: "CoreMLBench"),
        .executableTarget(name: "coreml-bench", dependencies: ["CoreMLBench"]),
        .testTarget(name: "CoreMLBenchTests", dependencies: ["CoreMLBench"])
    ]
)

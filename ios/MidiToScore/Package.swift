// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let xcframeworkPath = packageDir.appendingPathComponent("ScoreFFI.xcframework").path
let hasXCFramework = FileManager.default.fileExists(atPath: xcframeworkPath)

var swiftTargetDeps: [Target.Dependency] = ["CMidiToScore"]
var extraTargets: [Target] = []

if hasXCFramework {
    swiftTargetDeps.append("ScoreFFI")
    extraTargets.append(
        .binaryTarget(
            name: "ScoreFFI",
            path: "ScoreFFI.xcframework"
        )
    )
}

let package = Package(
    name: "MidiToScore",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "MidiToScore",
            targets: ["MidiToScore"]
        ),
    ],
    targets: [
        .target(
            name: "CMidiToScore",
            path: "Sources/CMidiToScore",
            publicHeadersPath: "."
        ),
        .target(
            name: "MidiToScore",
            dependencies: swiftTargetDeps,
            path: "Sources/MidiToScore",
            linkerSettings: [
                .linkedFramework("CoreML"),
                .linkedFramework("Foundation"),
            ]
        ),
        .testTarget(
            name: "MidiToScoreTests",
            dependencies: ["MidiToScore"],
            path: "Tests/MidiToScoreTests"
        ),
    ] + extraTargets
)

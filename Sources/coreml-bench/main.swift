import CoreMLBench
import Foundation

// coreml-bench: benchmark a Core ML model across compute units.
//
//   coreml-bench <model.mlpackage|model.mlmodelc|model.mlmodel> [options]
//
// Options:
//   --iterations N    timed prediction passes (default 100)
//   --warmup N        untimed warmup passes (default 10)
//   --units LIST      comma separated: all,cpu,gpu,ane (default all,cpu,gpu,ane)
//   --seed N          synthetic input seed (default 42)
//   --distribution D  gaussian or uniform (default gaussian)
//   --format F        markdown or json (default markdown)
//   --output PATH     write the report to a file instead of stdout
//   --help            show this text
//
// Exit codes: 0 success, 2 usage error, 3 model or benchmark failure.

let usage = """
usage: coreml-bench <model> [--iterations N] [--warmup N] [--units all,cpu,gpu,ane]
                    [--seed N] [--distribution gaussian|uniform]
                    [--format markdown|json] [--output PATH]
"""

func fail(_ message: String, code: Int32) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(code)
}

var arguments = Array(CommandLine.arguments.dropFirst())
if arguments.contains("--help") || arguments.contains("-h") {
    print(usage)
    exit(0)
}
guard let modelPath = arguments.first, !modelPath.hasPrefix("--") else {
    fail(usage, code: 2)
}
arguments.removeFirst()

var configuration = BenchmarkConfiguration()
var units: [ComputeUnit] = [.all, .cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine]
var format = "markdown"
var outputPath: String?

var index = 0
while index < arguments.count {
    let flag = arguments[index]
    func value() -> String {
        index += 1
        guard index < arguments.count else { fail("missing value for \(flag)\n\(usage)", code: 2) }
        return arguments[index]
    }
    switch flag {
    case "--iterations":
        guard let parsed = Int(value()), parsed > 0 else { fail("--iterations needs a positive integer", code: 2) }
        configuration.iterations = parsed
    case "--warmup":
        guard let parsed = Int(value()), parsed >= 0 else { fail("--warmup needs a non-negative integer", code: 2) }
        configuration.warmupIterations = parsed
    case "--units":
        let tokens = value().split(separator: ",").map(String.init)
        let parsed = tokens.compactMap(ComputeUnit.init(cliToken:))
        guard parsed.count == tokens.count, !parsed.isEmpty else {
            fail("--units accepts a comma separated list of all,cpu,gpu,ane", code: 2)
        }
        units = parsed
    case "--seed":
        guard let parsed = UInt64(value()) else { fail("--seed needs an unsigned integer", code: 2) }
        configuration.seed = parsed
    case "--distribution":
        guard let parsed = InputDistribution(rawValue: value()) else {
            fail("--distribution accepts gaussian or uniform", code: 2)
        }
        configuration.distribution = parsed
    case "--format":
        let parsed = value()
        guard parsed == "markdown" || parsed == "json" else {
            fail("--format accepts markdown or json", code: 2)
        }
        format = parsed
    case "--output":
        outputPath = value()
    default:
        fail("unknown option \(flag)\n\(usage)", code: 2)
    }
    index += 1
}

let modelURL = URL(fileURLWithPath: modelPath)
guard FileManager.default.fileExists(atPath: modelURL.path) else {
    fail("model not found: \(modelPath)", code: 3)
}

do {
    // Load once with default units purely to describe the model.
    let described = try ModelLoader.load(at: modelURL, computeUnit: .all)
    let summary = ModelSummary(model: described, name: modelURL.deletingPathExtension().lastPathComponent)
    let results = try ComputeUnitComparison(configuration: configuration)
        .run(modelAt: modelURL, units: units)
    let report = BenchmarkReport(model: summary, configuration: configuration, results: results)
    let rendered = format == "json" ? try report.json() : report.markdown()
    if let outputPath {
        try rendered.write(toFile: outputPath, atomically: true, encoding: .utf8)
        print("report written to \(outputPath)")
    } else {
        print(rendered)
    }
} catch {
    fail("benchmark failed: \(error)", code: 3)
}

import Foundation

/// A complete, serializable record of one benchmark session.
///
/// Reports are meant to be committed next to the model they describe, so a
/// latency regression shows up as a diff in review instead of a surprise in
/// production.
public struct BenchmarkReport: Codable, Equatable, Sendable {
    public let model: ModelSummary
    public let configuration: BenchmarkConfiguration
    public let results: [BenchmarkResult]
    public let generatedAt: Date
    public let operatingSystem: String
    public let processorCount: Int

    public init(
        model: ModelSummary,
        configuration: BenchmarkConfiguration,
        results: [BenchmarkResult],
        generatedAt: Date = Date()
    ) {
        self.model = model
        self.configuration = configuration
        self.results = results
        self.generatedAt = generatedAt
        self.operatingSystem = ProcessInfo.processInfo.operatingSystemVersionString
        self.processorCount = ProcessInfo.processInfo.activeProcessorCount
    }

    /// The fastest result by median latency, when any result exists.
    public var fastest: BenchmarkResult? {
        results.min { $0.statistics.median < $1.statistics.median }
    }

    /// Speedup of a result's median against the CPU-only baseline.
    /// Returns nil when no CPU-only result is present.
    public func speedupVsCPUOnly(_ result: BenchmarkResult) -> Double? {
        guard let baseline = results.first(where: { $0.computeUnit == .cpuOnly }),
              result.statistics.median > 0 else { return nil }
        return baseline.statistics.median / result.statistics.median
    }

    public func json() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        return String(decoding: data, as: UTF8.self)
    }

    public func markdown() -> String {
        var lines: [String] = []
        lines.append("# Core ML benchmark: \(model.name)")
        lines.append("")
        let formatter = ISO8601DateFormatter()
        lines.append("Generated \(formatter.string(from: generatedAt)) on \(operatingSystem), "
            + "\(processorCount) active processors.")
        lines.append("Configuration: \(configuration.iterations) iterations, "
            + "\(configuration.warmupIterations) warmup, "
            + "\(configuration.inputPoolSize) synthetic inputs "
            + "(\(configuration.distribution.rawValue), seed \(configuration.seed)).")
        lines.append("")
        lines.append("## Model")
        lines.append("")
        lines.append("Inputs:")
        lines.append(contentsOf: model.inputs.map { "- \($0.displayLine)" })
        lines.append("")
        lines.append("Outputs:")
        lines.append(contentsOf: model.outputs.map { "- \($0.displayLine)" })
        if let author = model.author { lines.append(""); lines.append("Author: \(author)") }
        if let version = model.version { lines.append("Version: \(version)") }
        if let count = model.classLabelCount { lines.append("Class labels: \(count)") }
        lines.append("")
        lines.append("## Results")
        lines.append("")
        lines.append("| Compute unit | Median (ms) | Mean (ms) | p95 (ms) | p99 (ms) | Throughput (/s) | vs CPU |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for result in results {
            let stats = result.statistics
            let speedup = speedupVsCPUOnly(result).map { String(format: "%.2fx", $0) } ?? "-"
            lines.append("| \(result.computeUnit.displayName) "
                + "| \(format(stats.median)) | \(format(stats.mean)) "
                + "| \(format(stats.p95)) | \(format(stats.p99)) "
                + "| \(format(stats.throughputPerSecond)) | \(speedup) |")
        }
        lines.append("")
        if let fastest {
            lines.append("Fastest by median latency: \(fastest.computeUnit.displayName) "
                + "at \(format(fastest.statistics.median)) ms.")
            lines.append("")
        }
        let noisy = results.filter { $0.statistics.coefficientOfVariation > 0.1 }
        if !noisy.isEmpty {
            let names = noisy.map { $0.computeUnit.displayName }.joined(separator: ", ")
            lines.append("Warning: high run-to-run variance (coefficient of variation above 0.1) "
                + "for \(names). The device was likely thermally throttled or busy; "
                + "re-run before trusting these numbers.")
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }

    private func format(_ value: Double) -> String {
        String(format: "%.3f", value)
    }
}

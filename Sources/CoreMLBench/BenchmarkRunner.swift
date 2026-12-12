import CoreML
import Foundation

/// Resident memory of the current process, for before/after deltas.
public enum ProcessMemory {
    public static func currentResidentBytes() -> UInt64? {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), rebound, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return info.resident_size
    }
}

/// The outcome of benchmarking one predictor under one configuration.
public struct BenchmarkResult: Codable, Equatable, Sendable {
    public let computeUnit: ComputeUnit
    public let statistics: BenchmarkStatistics
    /// Raw per-iteration latencies in milliseconds, in run order. Kept so
    /// reports can be re-analyzed later without re-running the benchmark.
    public let samplesMilliseconds: [Double]
    /// Resident memory growth across the timed section, when measurable.
    /// Negative growth (the allocator returning pages) is clamped to zero.
    public let residentMemoryDeltaBytes: UInt64?

    public init(
        computeUnit: ComputeUnit,
        statistics: BenchmarkStatistics,
        samplesMilliseconds: [Double],
        residentMemoryDeltaBytes: UInt64?
    ) {
        self.computeUnit = computeUnit
        self.statistics = statistics
        self.samplesMilliseconds = samplesMilliseconds
        self.residentMemoryDeltaBytes = residentMemoryDeltaBytes
    }
}

/// Runs warmup plus timed prediction passes and reduces them to statistics.
public struct BenchmarkRunner {
    public var configuration: BenchmarkConfiguration

    public init(configuration: BenchmarkConfiguration = BenchmarkConfiguration()) {
        self.configuration = configuration
    }

    /// Benchmarks a predictor with a pre-generated input pool.
    public func run(
        predictor: Predictor,
        computeUnit: ComputeUnit,
        inputs: [MLFeatureProvider]
    ) throws -> BenchmarkResult {
        precondition(!inputs.isEmpty, "BenchmarkRunner needs at least one input")
        precondition(configuration.iterations > 0, "iterations must be positive")

        for iteration in 0..<configuration.warmupIterations {
            _ = try predict(predictor, inputs[iteration % inputs.count], iteration: iteration)
        }

        let memoryBefore = ProcessMemory.currentResidentBytes()
        var samples: [Double] = []
        samples.reserveCapacity(configuration.iterations)
        let clock = ContinuousClock()
        for iteration in 0..<configuration.iterations {
            let input = inputs[iteration % inputs.count]
            let start = clock.now
            _ = try predict(predictor, input, iteration: iteration)
            let elapsed = start.duration(to: clock.now)
            samples.append(Self.milliseconds(elapsed))
        }
        let memoryAfter = ProcessMemory.currentResidentBytes()

        let delta: UInt64?
        if let before = memoryBefore, let after = memoryAfter {
            delta = after > before ? after - before : 0
        } else {
            delta = nil
        }

        return BenchmarkResult(
            computeUnit: computeUnit,
            statistics: BenchmarkStatistics(samples: samples),
            samplesMilliseconds: samples,
            residentMemoryDeltaBytes: delta
        )
    }

    /// Convenience: synthesize inputs from the predictor's own description,
    /// then benchmark. Throws for image and sequence inputs; see
    /// `ModelInputGenerator` for why.
    public func run(predictor: Predictor, computeUnit: ComputeUnit) throws -> BenchmarkResult {
        let generator = ModelInputGenerator(distribution: configuration.distribution)
        let inputs = try generator.makeInputPool(
            for: predictor.inputSpecs,
            count: configuration.inputPoolSize,
            seed: configuration.seed
        )
        return try run(predictor: predictor, computeUnit: computeUnit, inputs: inputs)
    }

    private func predict(
        _ predictor: Predictor,
        _ input: MLFeatureProvider,
        iteration: Int
    ) throws -> MLFeatureProvider {
        do {
            return try predictor.predict(input)
        } catch {
            throw BenchmarkError.predictionFailed(iteration: iteration, underlying: error)
        }
    }

    static func milliseconds(_ duration: Duration) -> Double {
        let components = duration.components
        return Double(components.seconds) * 1000.0
            + Double(components.attoseconds) / 1e15
    }
}

/// Benchmarks the same model file across several compute units.
///
/// Each unit gets a freshly loaded model, because compute-unit selection
/// happens at load time in Core ML and cannot be changed afterwards.
public struct ComputeUnitComparison {
    public var configuration: BenchmarkConfiguration

    public init(configuration: BenchmarkConfiguration = BenchmarkConfiguration()) {
        self.configuration = configuration
    }

    public func run(modelAt url: URL, units: [ComputeUnit]) throws -> [BenchmarkResult] {
        let runner = BenchmarkRunner(configuration: configuration)
        return try units.map { unit in
            let model = try ModelLoader.load(at: url, computeUnit: unit)
            return try runner.run(predictor: model, computeUnit: unit)
        }
    }
}

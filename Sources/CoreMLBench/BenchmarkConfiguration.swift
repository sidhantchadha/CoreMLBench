import CoreML
import Foundation

/// The hardware a model is allowed to run on. Mirrors `MLComputeUnits`
/// with stable names for reports and the command line.
public enum ComputeUnit: String, CaseIterable, Codable, Sendable {
    case all
    case cpuOnly
    case cpuAndGPU
    case cpuAndNeuralEngine

    public var displayName: String {
        switch self {
        case .all: return "All (ANE + GPU + CPU)"
        case .cpuOnly: return "CPU only"
        case .cpuAndGPU: return "CPU + GPU"
        case .cpuAndNeuralEngine: return "CPU + Neural Engine"
        }
    }

    /// Short token accepted by the CLI: all, cpu, gpu, ane.
    public init?(cliToken: String) {
        switch cliToken.lowercased() {
        case "all": self = .all
        case "cpu": self = .cpuOnly
        case "gpu": self = .cpuAndGPU
        case "ane", "neuralengine", "neural-engine": self = .cpuAndNeuralEngine
        default: return nil
        }
    }

    public var mlComputeUnits: MLComputeUnits {
        switch self {
        case .all: return .all
        case .cpuOnly: return .cpuOnly
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        }
    }

    public func makeModelConfiguration() -> MLModelConfiguration {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = mlComputeUnits
        return configuration
    }
}

/// How synthetic input values are distributed.
public enum InputDistribution: String, Codable, Sendable {
    /// Standard normal. A reasonable stand-in for normalized model inputs.
    case gaussian
    /// Uniform in [-1, 1].
    case uniform
}

/// Everything that defines one benchmark run.
public struct BenchmarkConfiguration: Codable, Equatable, Sendable {
    /// Timed prediction passes.
    public var iterations: Int
    /// Untimed passes before timing starts. The first prediction pays for
    /// lazy weight loading and kernel compilation; without warmup the
    /// numbers measure setup, not inference.
    public var warmupIterations: Int
    /// Distinct synthetic inputs cycled through during the run. Inputs are
    /// generated up front so synthesis cost never pollutes the timings.
    public var inputPoolSize: Int
    /// Seed for synthetic input generation. Same seed, same inputs.
    public var seed: UInt64
    public var distribution: InputDistribution

    public init(
        iterations: Int = 100,
        warmupIterations: Int = 10,
        inputPoolSize: Int = 8,
        seed: UInt64 = 42,
        distribution: InputDistribution = .gaussian
    ) {
        self.iterations = iterations
        self.warmupIterations = warmupIterations
        self.inputPoolSize = inputPoolSize
        self.seed = seed
        self.distribution = distribution
    }
}

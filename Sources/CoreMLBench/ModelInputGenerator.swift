import CoreML
import Foundation

/// Synthesizes deterministic model inputs from feature specs.
///
/// Multi-array, scalar, and string inputs are supported. Image and
/// sequence inputs throw `BenchmarkError.unsupportedFeature`: a random
/// pixel buffer tells you nothing about real camera-pipeline cost, and
/// pretending otherwise would produce numbers that look precise and mean
/// nothing. For those models, drive `BenchmarkRunner` with real inputs
/// through the library API.
public struct ModelInputGenerator {
    /// Refuse to synthesize absurd tensors. 16M elements is already far
    /// beyond any single input a phone model would take.
    public static let maxElementsPerFeature = 16_000_000

    public var distribution: InputDistribution

    public init(distribution: InputDistribution = .gaussian) {
        self.distribution = distribution
    }

    /// Builds one input provider covering every spec.
    public func makeInput(
        for specs: [FeatureSpec],
        using rng: inout SeededRandom
    ) throws -> MLFeatureProvider {
        var values: [String: MLFeatureValue] = [:]
        // Specs arrive name-sorted from MLModel, so the RNG stream is
        // consumed in a stable order across runs.
        for spec in specs {
            values[spec.name] = try makeValue(for: spec, using: &rng)
        }
        return try MLDictionaryFeatureProvider(dictionary: values)
    }

    /// Builds a pool of distinct inputs to cycle through during a run.
    public func makeInputPool(
        for specs: [FeatureSpec],
        count: Int,
        seed: UInt64
    ) throws -> [MLFeatureProvider] {
        var rng = SeededRandom(seed: seed)
        return try (0..<max(count, 1)).map { _ in
            try makeInput(for: specs, using: &rng)
        }
    }

    private func makeValue(
        for spec: FeatureSpec,
        using rng: inout SeededRandom
    ) throws -> MLFeatureValue {
        switch spec.kind {
        case .multiArray(let shape, let dataType):
            return MLFeatureValue(
                multiArray: try makeMultiArray(shape: shape, dataType: dataType, name: spec.name, using: &rng))
        case .double:
            return MLFeatureValue(double: nextValue(using: &rng))
        case .int64:
            return MLFeatureValue(int64: Int64(nextValue(using: &rng) * 100))
        case .string:
            return MLFeatureValue(string: "benchmark")
        case .unsupported(let type):
            throw BenchmarkError.unsupportedFeature(name: spec.name, type: type)
        }
    }

    private func makeMultiArray(
        shape: [Int],
        dataType: MLMultiArrayDataType,
        name: String,
        using rng: inout SeededRandom
    ) throws -> MLMultiArray {
        let elements = shape.reduce(1, *)
        guard elements <= Self.maxElementsPerFeature else {
            throw BenchmarkError.inputTooLarge(
                name: name, elements: elements, limit: Self.maxElementsPerFeature)
        }
        let array = try MLMultiArray(
            shape: shape.map(NSNumber.init(value:)), dataType: dataType)
        // Fill through the flat subscript so every data type (float16,
        // float32, double, int32) takes the same correct path. Synthesis
        // happens before timing starts, so the generic path costs nothing
        // in measurement quality. Values are independent draws, so
        // row-major order is all that matters.
        for flatIndex in 0..<elements {
            array[flatIndex] = NSNumber(value: nextValue(using: &rng))
        }
        return array
    }

    private func nextValue(using rng: inout SeededRandom) -> Double {
        switch distribution {
        case .gaussian: return rng.nextGaussian()
        case .uniform: return rng.nextUniform(in: -1...1)
        }
    }
}

import CoreML
import Foundation

/// The slice of `MLModel` the benchmark runner needs.
///
/// Depending on a protocol instead of the concrete class keeps the runner
/// testable: unit tests drive it with a fake predictor whose behavior is
/// known exactly, instead of depending on a model file and hardware.
public protocol Predictor {
    var inputSpecs: [FeatureSpec] { get }
    func predict(_ input: MLFeatureProvider) throws -> MLFeatureProvider
}

extension MLModel: Predictor {
    public var inputSpecs: [FeatureSpec] {
        modelDescription.inputDescriptionsByName
            .sorted { $0.key < $1.key }
            .map { FeatureSpec(description: $0.value) }
    }

    public func predict(_ input: MLFeatureProvider) throws -> MLFeatureProvider {
        try prediction(from: input)
    }
}

public enum BenchmarkError: Error, CustomStringConvertible {
    case unsupportedFeature(name: String, type: MLFeatureType)
    case inputTooLarge(name: String, elements: Int, limit: Int)
    case predictionFailed(iteration: Int, underlying: Error)
    case modelLoadFailed(path: String, underlying: Error)

    public var description: String {
        switch self {
        case .unsupportedFeature(let name, let type):
            return "Input feature '\(name)' has type \(type), which cannot be synthesized. "
                + "Provide real inputs through the library API for image and sequence models."
        case .inputTooLarge(let name, let elements, let limit):
            return "Input feature '\(name)' has \(elements) elements, above the synthesis limit of \(limit)."
        case .predictionFailed(let iteration, let underlying):
            return "Prediction failed on iteration \(iteration): \(underlying)"
        case .modelLoadFailed(let path, let underlying):
            return "Could not load model at \(path): \(underlying)"
        }
    }
}

/// Loads a model from disk for a given compute unit.
///
/// Accepts a compiled model (.mlmodelc), a model package (.mlpackage),
/// or a raw model file (.mlmodel), which is compiled on the fly.
public enum ModelLoader {
    public static func load(at url: URL, computeUnit: ComputeUnit) throws -> MLModel {
        let configuration = computeUnit.makeModelConfiguration()
        do {
            if url.pathExtension == "mlmodel" {
                let compiledURL = try MLModel.compileModel(at: url)
                return try MLModel(contentsOf: compiledURL, configuration: configuration)
            }
            return try MLModel(contentsOf: url, configuration: configuration)
        } catch {
            throw BenchmarkError.modelLoadFailed(path: url.path, underlying: error)
        }
    }
}

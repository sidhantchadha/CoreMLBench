import CoreML
import Foundation

/// A human-readable summary of one model feature.
public struct FeatureSummary: Codable, Equatable, Sendable {
    public let name: String
    public let type: String
    /// Shape for multi-array features, pixel size for image features.
    public let shape: [Int]?
    public let isOptional: Bool

    public var displayLine: String {
        var line = "\(name): \(type)"
        if let shape, !shape.isEmpty {
            line += " " + shape.map(String.init).joined(separator: "x")
        }
        if isOptional { line += " (optional)" }
        return line
    }
}

/// Static facts about a model, gathered without running it.
public struct ModelSummary: Codable, Equatable, Sendable {
    public let name: String
    public let inputs: [FeatureSummary]
    public let outputs: [FeatureSummary]
    public let author: String?
    public let modelDescription: String?
    public let version: String?
    public let classLabelCount: Int?

    public init(
        name: String,
        inputs: [FeatureSummary],
        outputs: [FeatureSummary],
        author: String?,
        modelDescription: String?,
        version: String?,
        classLabelCount: Int?
    ) {
        self.name = name
        self.inputs = inputs
        self.outputs = outputs
        self.author = author
        self.modelDescription = modelDescription
        self.version = version
        self.classLabelCount = classLabelCount
    }

    public init(model: MLModel, name: String) {
        self.name = name
        let description = model.modelDescription
        self.inputs = Self.summaries(description.inputDescriptionsByName)
        self.outputs = Self.summaries(description.outputDescriptionsByName)
        self.author = description.metadata[.author] as? String
        self.modelDescription = description.metadata[.description] as? String
        self.version = description.metadata[.versionString] as? String
        self.classLabelCount = description.classLabels?.count
    }

    private static func summaries(
        _ features: [String: MLFeatureDescription]
    ) -> [FeatureSummary] {
        features.keys.sorted().map { name in
            let feature = features[name]!
            var shape: [Int]?
            if let constraint = feature.multiArrayConstraint {
                shape = constraint.shape.map { $0.intValue }
            } else if let constraint = feature.imageConstraint {
                shape = [constraint.pixelsWide, constraint.pixelsHigh]
            }
            return FeatureSummary(
                name: name,
                type: Self.typeName(feature.type),
                shape: shape,
                isOptional: feature.isOptional
            )
        }
    }

    private static func typeName(_ type: MLFeatureType) -> String {
        switch type {
        case .multiArray: return "multiArray"
        case .image: return "image"
        case .double: return "double"
        case .int64: return "int64"
        case .string: return "string"
        case .dictionary: return "dictionary"
        case .sequence: return "sequence"
        case .state: return "state"
        case .invalid: return "invalid"
        @unknown default: return "unknown"
        }
    }
}

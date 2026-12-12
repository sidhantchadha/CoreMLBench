import CoreML
import Foundation

/// A value-type description of one model input feature.
///
/// `MLFeatureDescription` and `MLMultiArrayConstraint` are produced by the
/// framework and cannot be constructed by client code, which makes any API
/// built directly on them untestable. `FeatureSpec` carries exactly the
/// facts input synthesis needs, converts from the framework types in one
/// place, and can be built by hand in tests.
public struct FeatureSpec: Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        case multiArray(shape: [Int], dataType: MLMultiArrayDataType)
        case double
        case int64
        case string
        /// Image, sequence, dictionary, and state inputs. Synthesis is
        /// refused for these; see `ModelInputGenerator`.
        case unsupported(MLFeatureType)
    }

    public let name: String
    public let kind: Kind
    public let isOptional: Bool

    public init(name: String, kind: Kind, isOptional: Bool = false) {
        self.name = name
        self.kind = kind
        self.isOptional = isOptional
    }

    public init(description: MLFeatureDescription) {
        self.name = description.name
        self.isOptional = description.isOptional
        switch description.type {
        case .multiArray:
            if let constraint = description.multiArrayConstraint {
                self.kind = .multiArray(
                    shape: constraint.shape.map { $0.intValue },
                    dataType: constraint.dataType)
            } else {
                self.kind = .unsupported(description.type)
            }
        case .double:
            self.kind = .double
        case .int64:
            self.kind = .int64
        case .string:
            self.kind = .string
        default:
            self.kind = .unsupported(description.type)
        }
    }
}

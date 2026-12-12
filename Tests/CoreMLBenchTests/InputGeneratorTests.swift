import CoreML
import XCTest
@testable import CoreMLBench

final class InputGeneratorTests: XCTestCase {
    private func spec(shape: [Int], type: MLMultiArrayDataType) -> FeatureSpec {
        FeatureSpec(name: "input", kind: .multiArray(shape: shape, dataType: type))
    }

    func testGeneratesShapedMultiArray() throws {
        var rng = SeededRandom(seed: 5)
        let provider = try ModelInputGenerator().makeInput(
            for: [spec(shape: [1, 3, 4], type: .float32)], using: &rng)
        let array = try XCTUnwrap(provider.featureValue(for: "input")?.multiArrayValue)
        XCTAssertEqual(array.shape.map { $0.intValue }, [1, 3, 4])
        XCTAssertEqual(array.dataType, .float32)
        XCTAssertEqual(array.count, 12)
    }

    func testDeterministicForSameSeed() throws {
        func values(seed: UInt64) throws -> [Double] {
            var rng = SeededRandom(seed: seed)
            let provider = try ModelInputGenerator().makeInput(
                for: [spec(shape: [2, 2], type: .double)], using: &rng)
            let array = try XCTUnwrap(provider.featureValue(for: "input")?.multiArrayValue)
            return (0..<array.count).map { array[$0].doubleValue }
        }
        XCTAssertEqual(try values(seed: 11), try values(seed: 11))
        XCTAssertNotEqual(try values(seed: 11), try values(seed: 12))
    }

    func testPoolSizeAndDistinctInputs() throws {
        let pool = try ModelInputGenerator().makeInputPool(
            for: [spec(shape: [4], type: .float32)], count: 3, seed: 3)
        XCTAssertEqual(pool.count, 3)
        let first = try XCTUnwrap(pool[0].featureValue(for: "input")?.multiArrayValue)
        let second = try XCTUnwrap(pool[1].featureValue(for: "input")?.multiArrayValue)
        XCTAssertNotEqual(first[0].doubleValue, second[0].doubleValue)
    }

    func testOversizedInputThrows() {
        var rng = SeededRandom(seed: 1)
        XCTAssertThrowsError(
            try ModelInputGenerator().makeInput(
                for: [spec(shape: [100_000, 1000], type: .float32)], using: &rng)
        ) { error in
            guard case BenchmarkError.inputTooLarge = error else {
                return XCTFail("expected inputTooLarge, got \(error)")
            }
        }
    }

    func testUnsupportedFeatureThrows() {
        var rng = SeededRandom(seed: 1)
        let imageSpec = FeatureSpec(name: "image", kind: .unsupported(.image))
        XCTAssertThrowsError(
            try ModelInputGenerator().makeInput(for: [imageSpec], using: &rng)
        ) { error in
            guard case BenchmarkError.unsupportedFeature(let name, _) = error else {
                return XCTFail("expected unsupportedFeature, got \(error)")
            }
            XCTAssertEqual(name, "image")
        }
    }
}

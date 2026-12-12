import CoreML
import XCTest
@testable import CoreMLBench

/// A predictor with exactly known behavior, so runner logic can be
/// verified without a model file or hardware timing noise.
final class FakePredictor: Predictor {
    private(set) var callCount = 0
    var failOnCall: Int?

    var inputSpecs: [FeatureSpec] {
        [FeatureSpec(name: "input", kind: .multiArray(shape: [1, 4], dataType: .float32))]
    }

    func predict(_ input: MLFeatureProvider) throws -> MLFeatureProvider {
        callCount += 1
        if let failOnCall, callCount == failOnCall {
            throw NSError(domain: "FakePredictor", code: 1)
        }
        return try MLDictionaryFeatureProvider(dictionary: [:])
    }
}

final class BenchmarkRunnerTests: XCTestCase {
    func testWarmupAndIterationCounts() throws {
        let predictor = FakePredictor()
        let configuration = BenchmarkConfiguration(
            iterations: 25, warmupIterations: 5, inputPoolSize: 4, seed: 1)
        let result = try BenchmarkRunner(configuration: configuration)
            .run(predictor: predictor, computeUnit: .cpuOnly)
        XCTAssertEqual(predictor.callCount, 30)
        XCTAssertEqual(result.samplesMilliseconds.count, 25)
        XCTAssertEqual(result.statistics.count, 25)
        XCTAssertTrue(result.samplesMilliseconds.allSatisfy { $0 >= 0 })
        XCTAssertEqual(result.computeUnit, .cpuOnly)
    }

    func testPredictionFailureCarriesIteration() {
        let predictor = FakePredictor()
        predictor.failOnCall = 8 // 5 warmup + third timed iteration (index 2)
        let configuration = BenchmarkConfiguration(
            iterations: 10, warmupIterations: 5, inputPoolSize: 2, seed: 1)
        XCTAssertThrowsError(
            try BenchmarkRunner(configuration: configuration)
                .run(predictor: predictor, computeUnit: .all)
        ) { error in
            guard case BenchmarkError.predictionFailed(let iteration, _) = error else {
                return XCTFail("expected predictionFailed, got \(error)")
            }
            XCTAssertEqual(iteration, 2)
        }
    }

    func testMemoryDeltaIsMeasured() throws {
        let predictor = FakePredictor()
        let configuration = BenchmarkConfiguration(
            iterations: 5, warmupIterations: 1, inputPoolSize: 1, seed: 1)
        let result = try BenchmarkRunner(configuration: configuration)
            .run(predictor: predictor, computeUnit: .cpuOnly)
        XCTAssertNotNil(result.residentMemoryDeltaBytes)
        XCTAssertNotNil(ProcessMemory.currentResidentBytes())
    }
}

final class BenchmarkReportTests: XCTestCase {
    private func makeReport() -> BenchmarkReport {
        let summary = ModelSummary(
            name: "Demo",
            inputs: [FeatureSummary(name: "input", type: "multiArray", shape: [1, 4], isOptional: false)],
            outputs: [FeatureSummary(name: "output", type: "multiArray", shape: [1, 2], isOptional: false)],
            author: nil, modelDescription: nil, version: nil, classLabelCount: nil)
        let cpu = BenchmarkResult(
            computeUnit: .cpuOnly,
            statistics: BenchmarkStatistics(samples: [10, 10, 10]),
            samplesMilliseconds: [10, 10, 10],
            residentMemoryDeltaBytes: 1024)
        let ane = BenchmarkResult(
            computeUnit: .cpuAndNeuralEngine,
            statistics: BenchmarkStatistics(samples: [2, 2, 2]),
            samplesMilliseconds: [2, 2, 2],
            residentMemoryDeltaBytes: 2048)
        return BenchmarkReport(
            model: summary,
            configuration: BenchmarkConfiguration(iterations: 3, warmupIterations: 1),
            results: [cpu, ane],
            generatedAt: Date(timeIntervalSince1970: 1_700_000_000))
    }

    func testSpeedupAgainstCPU() {
        let report = makeReport()
        XCTAssertEqual(report.fastest?.computeUnit, .cpuAndNeuralEngine)
        let ane = report.results[1]
        XCTAssertEqual(report.speedupVsCPUOnly(ane) ?? 0, 5, accuracy: 1e-9)
    }

    func testJSONRoundTrip() throws {
        let report = makeReport()
        let json = try report.json()
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(BenchmarkReport.self, from: Data(json.utf8))
        XCTAssertEqual(decoded.model.name, "Demo")
        XCTAssertEqual(decoded.results.count, 2)
        XCTAssertEqual(decoded.results[0].statistics.median, 10)
    }

    func testMarkdownShape() {
        let markdown = makeReport().markdown()
        XCTAssertTrue(markdown.contains("# Core ML benchmark: Demo"))
        XCTAssertTrue(markdown.contains("| Compute unit |"))
        XCTAssertTrue(markdown.contains("CPU only"))
        XCTAssertTrue(markdown.contains("5.00x"))
        XCTAssertFalse(markdown.contains("\u{2014}"), "no em dashes in generated text")
    }
}

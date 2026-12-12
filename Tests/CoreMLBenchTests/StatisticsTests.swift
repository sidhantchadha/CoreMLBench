import XCTest
@testable import CoreMLBench

final class BenchmarkStatisticsTests: XCTestCase {
    func testKnownDataset() {
        // 1...100: mean and median are both 50.5.
        let stats = BenchmarkStatistics(samples: (1...100).map(Double.init))
        XCTAssertEqual(stats.count, 100)
        XCTAssertEqual(stats.minimum, 1)
        XCTAssertEqual(stats.maximum, 100)
        XCTAssertEqual(stats.mean, 50.5, accuracy: 1e-9)
        XCTAssertEqual(stats.median, 50.5, accuracy: 1e-9)
        // Linear interpolation: rank = q * 99.
        XCTAssertEqual(stats.p90, 90.1, accuracy: 1e-9)
        XCTAssertEqual(stats.p95, 95.05, accuracy: 1e-9)
        XCTAssertEqual(stats.p99, 99.01, accuracy: 1e-9)
        // Sample standard deviation of 1...100.
        XCTAssertEqual(stats.standardDeviation, 29.0115, accuracy: 1e-3)
        XCTAssertEqual(stats.throughputPerSecond, 1000.0 / 50.5, accuracy: 1e-9)
    }

    func testSingleSample() {
        let stats = BenchmarkStatistics(samples: [7.5])
        XCTAssertEqual(stats.median, 7.5)
        XCTAssertEqual(stats.p99, 7.5)
        XCTAssertEqual(stats.standardDeviation, 0)
        XCTAssertEqual(stats.coefficientOfVariation, 0)
    }

    func testUnsortedInput() {
        let stats = BenchmarkStatistics(samples: [30, 10, 20])
        XCTAssertEqual(stats.minimum, 10)
        XCTAssertEqual(stats.maximum, 30)
        XCTAssertEqual(stats.median, 20)
    }
}

final class SeededRandomTests: XCTestCase {
    func testDeterministicForSameSeed() {
        var first = SeededRandom(seed: 1234)
        var second = SeededRandom(seed: 1234)
        for _ in 0..<1000 {
            XCTAssertEqual(first.next(), second.next())
        }
    }

    func testDifferentSeedsDiverge() {
        var first = SeededRandom(seed: 1)
        var second = SeededRandom(seed: 2)
        XCTAssertNotEqual(first.next(), second.next())
    }

    func testUniformRange() {
        var rng = SeededRandom(seed: 7)
        for _ in 0..<10_000 {
            let value = rng.nextUniform()
            XCTAssertGreaterThanOrEqual(value, 0)
            XCTAssertLessThan(value, 1)
        }
    }

    func testGaussianMoments() {
        var rng = SeededRandom(seed: 99)
        let samples = (0..<20_000).map { _ in rng.nextGaussian() }
        let stats = BenchmarkStatistics(samples: samples)
        XCTAssertEqual(stats.mean, 0, accuracy: 0.05)
        XCTAssertEqual(stats.standardDeviation, 1, accuracy: 0.05)
    }
}

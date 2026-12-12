import Foundation

/// Summary statistics over a set of latency samples (milliseconds).
///
/// Percentiles use linear interpolation between closest ranks (the same
/// method as NumPy's default "linear" interpolation), which behaves well
/// for the small sample counts typical of on-device benchmarks.
public struct BenchmarkStatistics: Codable, Equatable, Sendable {
    public let count: Int
    public let minimum: Double
    public let maximum: Double
    public let mean: Double
    public let median: Double
    public let p90: Double
    public let p95: Double
    public let p99: Double
    public let standardDeviation: Double

    /// Inferences per second implied by the mean latency.
    public var throughputPerSecond: Double {
        mean > 0 ? 1000.0 / mean : 0
    }

    /// Standard deviation relative to the mean. Values above roughly 0.1
    /// usually mean the device was thermally throttled or busy with other
    /// work during the run, and the numbers should not be trusted.
    public var coefficientOfVariation: Double {
        mean > 0 ? standardDeviation / mean : 0
    }

    public init(samples: [Double]) {
        precondition(!samples.isEmpty, "BenchmarkStatistics needs at least one sample")
        let sorted = samples.sorted()
        self.count = sorted.count
        self.minimum = sorted.first!
        self.maximum = sorted.last!
        let total = sorted.reduce(0, +)
        self.mean = total / Double(sorted.count)
        self.median = Self.percentile(sorted, 0.50)
        self.p90 = Self.percentile(sorted, 0.90)
        self.p95 = Self.percentile(sorted, 0.95)
        self.p99 = Self.percentile(sorted, 0.99)
        if sorted.count > 1 {
            let meanValue = mean
            let variance = sorted.reduce(0) { $0 + ($1 - meanValue) * ($1 - meanValue) } / Double(sorted.count - 1)
            self.standardDeviation = variance.squareRoot()
        } else {
            self.standardDeviation = 0
        }
    }

    static func percentile(_ sorted: [Double], _ q: Double) -> Double {
        precondition(!sorted.isEmpty)
        if sorted.count == 1 { return sorted[0] }
        let rank = q * Double(sorted.count - 1)
        let lower = Int(rank.rounded(.down))
        let upper = min(lower + 1, sorted.count - 1)
        let fraction = rank - Double(lower)
        return sorted[lower] + fraction * (sorted[upper] - sorted[lower])
    }
}

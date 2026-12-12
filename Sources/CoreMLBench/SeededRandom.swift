import Foundation

/// Deterministic pseudo-random generator (SplitMix64).
///
/// Benchmark inputs must be reproducible across runs and across compute
/// units, otherwise latency differences get polluted by input differences.
/// SplitMix64 is small, fast, and has a full 2^64 period, which is more
/// than enough for input synthesis.
public struct SeededRandom: RandomNumberGenerator {
    private var state: UInt64
    private var spareGaussian: Double?

    public init(seed: UInt64) {
        // Avoid the degenerate all-zero state.
        self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
        self.spareGaussian = nil
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Uniform value in [0, 1).
    public mutating func nextUniform() -> Double {
        // Use the top 53 bits so the result is an exactly representable Double.
        Double(next() >> 11) * (1.0 / 9007199254740992.0)
    }

    /// Uniform value in the given range.
    public mutating func nextUniform(in range: ClosedRange<Double>) -> Double {
        range.lowerBound + nextUniform() * (range.upperBound - range.lowerBound)
    }

    /// Normally distributed value via the Box-Muller transform.
    public mutating func nextGaussian(mean: Double = 0, standardDeviation: Double = 1) -> Double {
        if let spare = spareGaussian {
            spareGaussian = nil
            return mean + spare * standardDeviation
        }
        var u1 = nextUniform()
        if u1 <= Double.leastNonzeroMagnitude { u1 = Double.leastNonzeroMagnitude }
        let u2 = nextUniform()
        let radius = (-2.0 * log(u1)).squareRoot()
        let angle = 2.0 * Double.pi * u2
        spareGaussian = radius * sin(angle)
        return mean + radius * cos(angle) * standardDeviation
    }
}

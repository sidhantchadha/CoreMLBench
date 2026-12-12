# CoreMLBench

A benchmarking toolkit for Core ML models: latency, throughput, and memory
across compute units (Neural Engine, GPU, CPU), with reproducible synthetic
inputs and reports you can commit next to the model.

Most Core ML latency numbers floating around are measured once, on a warm
device, with whatever input was handy. This tool exists so the numbers mean
something: warmup passes are separated from timed passes, inputs are seeded
and identical across compute units, and every report carries percentiles and
a variance warning instead of a single average.

## Command line

```sh
swift build -c release
.build/release/coreml-bench MyModel.mlpackage
.build/release/coreml-bench MyModel.mlpackage --iterations 200 --units ane,cpu --format json --output report.json
```

Accepts `.mlpackage`, `.mlmodelc`, and `.mlmodel` (compiled on the fly).
Options: `--iterations`, `--warmup`, `--units` (comma separated `all,cpu,gpu,ane`),
`--seed`, `--distribution` (`gaussian` or `uniform`), `--format`
(`markdown` or `json`), `--output`.

Sample report shape:

| Compute unit | Median (ms) | Mean (ms) | p95 (ms) | p99 (ms) | Throughput (/s) | vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU only | 12.410 | 12.502 | 13.105 | 13.940 | 79.987 | 1.00x |
| CPU + Neural Engine | 2.183 | 2.240 | 2.512 | 2.890 | 446.428 | 5.68x |

## Library

```swift
import CoreMLBench

let configuration = BenchmarkConfiguration(iterations: 200, warmupIterations: 20)
let results = try ComputeUnitComparison(configuration: configuration)
    .run(modelAt: modelURL, units: [.cpuOnly, .cpuAndNeuralEngine, .all])

for result in results {
    print(result.computeUnit.displayName, result.statistics.median, "ms median")
}
```

The runner depends on a `Predictor` protocol rather than `MLModel`
directly, so the measurement logic is unit tested with a fake predictor
whose behavior is known exactly. For models whose inputs cannot be
synthesized (image and sequence inputs), generate a pool of real inputs
yourself and call `BenchmarkRunner.run(predictor:computeUnit:inputs:)`.

## Design notes

- Warmup is not optional. The first prediction pays for lazy weight loading
  and kernel compilation; timing it measures setup, not inference.
- Inputs are generated up front from a seeded generator (SplitMix64) and
  cycled during the run, so synthesis cost never pollutes the timings and
  every compute unit sees identical inputs.
- Percentiles use linear interpolation between closest ranks, the same
  method as NumPy's default. Median is the headline number; p95 and p99
  show the tail that users actually feel.
- Reports flag high run-to-run variance (coefficient of variation above
  0.1). That usually means thermal throttling or a busy device, and the
  numbers should be re-measured before anyone trusts them.
- Resident memory growth across the timed section is reported when the
  platform exposes it.
- Synthetic inputs are refused for image and sequence features. A random
  pixel buffer says nothing about real camera-pipeline cost, and a precise
  looking number built on it would be worse than no number.

## Requirements

macOS 13+ or iOS 16+, Swift 5.9+. No third-party dependencies.

## Tests

```sh
swift test
```

Or open `CoreMLBench.xcodeproj` in Xcode; the project and the Swift package share the same Sources and Tests folders.

Statistics, the seeded generator, input synthesis, runner behavior
(including failure handling), and report rendering are covered.

## License

MIT. See [LICENSE](LICENSE).

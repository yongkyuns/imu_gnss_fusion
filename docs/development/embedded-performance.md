# Embedded resource qualification

The production navigation crate defaults to `no_std` and uses fixed-size storage.
SymPy, Python, high-accuracy integration and scenario generation remain in host
tools. They add no runtime dependency.

| Quantity | Representation |
| --- | --- |
| Global ECEF position and absolute epochs | `f64` |
| Local velocity, rotations, calibration, lengths and clock offset | `f32` |
| Effective J2 gravity and gradient | `f32` normalized-radius/unit-vector expressions; checked against an independent double-precision reference. |
| Error-state matrices and UDU covariance | Fixed-size `f32` arrays |
| Streaming queues | Bounded arrays; capacity failures are explicit |
| Prediction/measurement derivatives | Analytic sparse operations; no runtime symbolic evaluation or finite differences |

The positive-factor update uses bounded scratch storage. A `no_std` build and
absence of allocation do not establish a target stack bound or execution time.
Measure the complete facade path, including initialization, GNSS-containing
apertures, rejected blocks and diagnostic snapshot construction.

The previous filter's ESP32-S3 timing and type-size measurements are not evidence
for this replacement. Target flash, static RAM, maximum stack and worst-case
latency must be measured with matched compiler/profile settings on the intended
MCU. Host synthetic timing does not substitute for that qualification.

Record the target, toolchain, optimization profile, input rate, buffering
latency, enabled observation families, memory measurements and timing
percentiles with each benchmark. See [](../testing.md) for mathematical and
build checks that can run before target measurement.

For a reproducible host comparison, the opt-in profile prints type sizes and
per-step timing for prediction-only and constraint/GNSS processing:

```bash
cargo test -p sensor_fusion --release --test navigation_theory \
  profile_navigation_runtime -- --ignored --nocapture
```

Record hardware and compiler context with the output, and compare matched
profiles. No target-MCU timing claim follows from this host result.

## Runtime changes

The update retains its shared-noise positive factor but conditions accepted
scalar innovations sequentially. Physical-block gates run before conditioning;
the public inspection gain is omitted from streaming updates. Sensor and mount
reset transformations act on the error factor before its single final UDU
compression. Compensated accumulation and the second orthogonalization pass
remain enabled. Exact-zero columns and known triangular/sparse support avoid
work without discarding small nonzero uncertainty directions.

RK2 caches quaternion normalization derivatives, propagates only the ten
continuously changing stored coordinates, and reuses correction sensitivities
for the matching IMU-input sensitivities. Startup uses sparse propagation and
one source compression per aperture. Shared aperture noise remains separate
until its physical interval is complete. Large temporary results are borrowed
or filled in place instead of copied into another matrix-sized return buffer.

Immutable noise models store their validated square-root factors once.
`motion()` provides inexpensive nominal output; `solution()` constructs full
display covariance on demand by direct factor projection and a symmetric Gram
product. Replay and mobile consumers avoid full covariance for nominal-only
quantities. See [](replay-performance.md) for the complete recorded workload.

## Matched native component measurements

Measurements on 2026-12-13 used an AMD EPYC 9V74 x86-64 host, Rust 1.100.1
(`20ddd0171`, LLVM 23.1.5), Cargo's default release profile, one build job and
disabled incremental compilation. The published baseline is
`97a82901187b2be75c3025cdab1dcc155522e341`. The same standalone harness was linked
against each frozen core with `--edition=2024 -C opt-level=3 -C debuginfo=0`;
both cores used the default math backend, with `std` disabled. No target-CPU or
fast-math flags were supplied. Values are medians of five runs of 5,000 calls
after warmup, in microseconds per call.

| Operation | Baseline | Updated | Speedup |
| --- | ---: | ---: | ---: |
| UDU factor, 21 by 41 | 60.910 | 26.135 | 2.33× |
| Public reset transform | 39.036 | 23.172 | 1.68× |
| Conditioning, zero observations | 64.091 | 25.726 | 2.49× |
| Conditioning, two observations | 80.581 | 33.214 | 2.43× |
| Conditioning, four observations | 88.383 | 38.055 | 2.32× |
| Conditioning, ten observations | 184.506 | 63.628 | 2.90× |

The conditioning profile includes the public gain-reporting API. Production
navigation omits that bookkeeping and the separate reset refactor. These are
shared-host timings, not worst-case or MCU execution times. The component
example also measures prediction construction, dense output, integrated
constraints and startup propagation. The reproducible commands are in
[](../testing.md).

Raw samples: {download}`baseline <../../tools/navigation_validation/performance/native-baseline.csv>`
and {download}`updated <../../tools/navigation_validation/performance/native-optimized.csv>`.

## WebAssembly measurements and math backend

The matched WebAssembly harness runs the same public API fixture inside one
WASM call per timed batch, excluding JavaScript call overhead per filter step.
Node 24.24.0, the same Rust release settings and five batches of 2,000 iterations
after warmup produced these median microseconds per call:

| Operation | Published default backend | Updated `std` backend | Speedup |
| --- | ---: | ---: | ---: |
| Prediction-only physical interval | 84.954 | 34.105 | 2.49× |
| Constraints with 10 Hz GNSS | 183.501 | 72.883 | 2.52× |
| Full display solution | 39.029 | 6.415 | 6.08× |
| Health snapshot | 2.570 | 1.402 | 1.83× |

Raw samples: {download}`baseline <../../tools/navigation_validation/performance/wasm-baseline.csv>`
and {download}`updated <../../tools/navigation_validation/performance/wasm-optimized.csv>`.
These timings cover WASM arithmetic, not browser loading, worker transport or
rendering. The final startup return-buffer reduction changes no arithmetic and
is outside this fixture.

Host, browser and mobile callers already link `std`; enabling the core's optional
`std` feature selects standard square-root intrinsics. Emitted optimized WASM
contains 112 direct `f32.sqrt` instructions and no `libm::sqrtf` calls. These are
static instruction counts, not execution counts. Default embedded builds keep
portable `libm::sqrtf`; stable portable `no_std` Rust does not expose the same
standard square-root intrinsic. No unqualified FPU assembly path is installed.

The startup Givens norm uses an exponent-scaled `f32` calculation. It replaces
`libm::hypotf`'s internal double arithmetic while handling zero, subnormal,
infinite and NaN inputs. Wide-reference and extreme-scale tests check it.
Emitted Cortex-M startup propagation contains no double multiply, add or divide;
remaining double operations concern absolute epochs and their conversion.

## Object sizes

Sizes below use the same x86-64 host ABI. Containing objects overlap with their
members and must not be added together as a RAM estimate. A smaller temporary
object does not establish peak stack use.

| Object | Baseline bytes | Updated bytes | Role |
| --- | ---: | ---: | --- |
| `SensorFusion` | 15,576 | 15,136 | Persistent facade, core, bounded queues and startup storage. |
| `MotionAlignment` | 4,304 | 4,192 | Coarse-alignment storage, included in the facade. |
| `NavigationFilter` | 2,480 | 2,408 | State, covariance and configuration. |
| `Udu<21>` | 1,848 | 1,848 | One covariance factor. |
| `NominalState` | 104 | 104 | Mixed-precision physical state. |
| `FilterConfig` | 496 | 428 | Immutable physical model profile. |
| `Prediction` | 3,120 | 3,032 | Temporary RK2 states and derivatives. |
| `JointFactor<65>` | 8,128 | 8,128 | Temporary common error/observation factor. |

## ARM compiler frame evidence

Release assembly for `thumbv7em-none-eabihf`, with the same Rust compiler and
default Cargo release profile, reserves the following space in individual
functions. The updated column includes the final startup return-buffer cleanup.

| Function | Baseline bytes | Updated bytes |
| --- | ---: | ---: |
| `Prediction::new` | 6,620 | 6,172 |
| `Prediction::dense` | 3,228 | 2,532 |
| `NavigationFilter::step_with_aperture` | 15,964 | 10,380 |
| `SensorFusion::try_initialize` | 27,228 | 10,804 |
| `MotionAlignment::advance` | 18,692 | 7,148 |
| `MotionAlignment::finish` | 25,588 | 10,916 |
| `SensorFusion::solution` | 7,356 | 3,644 |

These numbers sum the compiler's `.pad` directives. They exclude saved
registers and callee frames, and therefore do not provide a peak stack bound.
The direct automatic-initialization caller plus `finish` reservations decrease
from 52,816 to 21,720 bytes. The manual initializer is separate, with a
22,748-byte reservation. Startup still requires substantially more than an
8 KB task stack in this build; no target stack budget has been assumed.

The public gain-reporting condition function has a 21,364-byte reservation.
The runtime uses the compact private path inlined into `step_with_aperture`,
so the streaming measurement in the table is the relevant one for ordinary
updates. Keeping a public inspection API does not add its stack to every update.

The assembly can be regenerated with:

```bash
CARGO_INCREMENTAL=0 cargo rustc -p sensor_fusion --lib --release \
  --target thumbv7em-none-eabihf --locked -- --emit=asm
```

Before deployment, measure the complete active stack, including callers,
interrupt use and startup, with the actual firmware compiler and task layout.
These compiler reservations are memory evidence; they make no claim about
on-device execution time.

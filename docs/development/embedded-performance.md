# Embedded resource qualification

The production navigation crate uses fixed-size storage and defaults to the
standard target math implementation through its `std` feature. NXRS/NuttX can
use this same path. Builds without `std` must explicitly enable `portable-math`;
there is no automatic switch to the portable Rust `libm` crate.
SymPy, Python, high-accuracy integration and scenario generation remain in host
tools. They add no runtime dependency.

| Quantity | Representation |
| --- | --- |
| Global ECEF position and absolute epochs | `f64` |
| Local velocity, rotations, calibration, lengths and clock offset | `f32` |
| Effective J2 gravity and gradient | `f32` normalized-radius/unit-vector expressions; checked against an independent double-precision reference. |
| Error-state matrices and UDU covariance | Fixed-size typed `f32` matrices |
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

Generic conditioning, factor projection, triangular products and normalization
derivatives live in `stack-algebra`; navigation owns physical observation gates,
state mappings and reset blocks. The measurements below used shared-library
revision `e667e0bf9aabc60d5960dea2e7173f55ced5fb58`. The later
[API ergonomics comparison](../algebra-migration-performance.md)
records the subsequent library revision and its matched linked footprint.

UDU, observation and state-gain projections retain direct division. Replacing
division with a rounded reciprocal left false positive variance for exactly
proportional rows during review. Regression tests require singular-observation
rejection and exactly zero posterior variance in noiseless observed directions;
there is no covariance floor or numerical rank threshold.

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
`97a82901187b2be75c3025cdab1dcc155522e341`. The frozen standalone baseline
harness and final component example use the same numerical fixtures and loop
counts, with type-level adapters for the shared matrix API. Both use
`--edition=2024 -C opt-level=3 -C debuginfo=0` and the then-default portable math
backend, with `std` disabled. Current builds select that backend explicitly with
`--no-default-features --features portable-math`. No target-CPU, LTO or fast-math
flags were supplied. Values are medians of five runs of 5,000 calls
after warmup, in microseconds per call.

| Operation | Baseline | Updated | Speedup |
| --- | ---: | ---: | ---: |
| UDU factor, 21 by 41 | 61.610 | 28.183 | 2.19× |
| Public reset transform | 42.841 | 25.952 | 1.65× |
| Conditioning, zero observations | 67.424 | 28.302 | 2.38× |
| Conditioning, two observations | 74.570 | 36.062 | 2.07× |
| Conditioning, four observations | 88.589 | 41.421 | 2.14× |
| Conditioning, ten observations | 183.550 | 68.268 | 2.69× |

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
| Prediction-only physical interval | 83.652 | 38.362 | 2.18× |
| Constraints with 10 Hz GNSS | 181.491 | 82.520 | 2.20× |
| Full display solution | 38.636 | 9.506 | 4.06× |
| Health snapshot | 2.564 | 1.250 | 2.05× |

Raw samples: {download}`baseline <../../tools/navigation_validation/performance/wasm-baseline.csv>`
and {download}`updated <../../tools/navigation_validation/performance/wasm-optimized.csv>`.
These timings cover WASM arithmetic, not browser loading, worker transport or
rendering. The updated fixture uses the final typed core and the pinned shared
algebra revision. Nominal values and physical inputs match the frozen baseline;
only the type-level API adapters differ. Startup acquisition is outside this
fixture.

These historical measurements predate the default math selection change and
combine several algorithm changes with the square-root backend change. They do
not measure the effect of math selection alone.

### Explicit math selection

The default `std` feature selects standard target square-root and trigonometric
operations in navigation and `stack-algebra`. The scaled single-precision norm
uses those operations inside its existing algorithm. There are no direct `libm`
calls in the navigation crate. Host, mobile and NXRS/NuttX consumers
can use this default or request `features = ["std"]` explicitly.

A runtime without `std` uses the explicit fallback:

```toml
sensor_fusion = { path = "../sensor_fusion", default-features = false, features = ["portable-math"] }
```

Disabling the defaults without selecting a backend is a build error. When Cargo
unifies `std` and `portable-math`, standard target math takes precedence. Bare
WebAssembly also requires `portable-math`: that runtime has no system C math
library. With both features enabled it retains standard square-root instructions
while explicitly permitting software transcendentals. Browser build commands
therefore enable the tools' `portable-math` feature; host and mobile builds do not.

Standard target math can use compiler intrinsics and the platform's C math
library. This does not guarantee that every operation is one hardware instruction:
transcendental functions and `f64` operations on a single-precision FPU may still
require library routines. Check the final target instructions, linked symbols,
resource use and recorded-data accuracy before making performance claims. The
estimator retains its fixed storage when `std` is enabled; the selected platform
math library's resource behavior must be verified with the firmware build.

The startup Givens norm uses an exponent-scaled `f32` calculation. It replaces
`libm::hypotf`'s internal double arithmetic while handling zero, subnormal,
infinite and NaN inputs. Wide-reference and extreme-scale tests check it.
This norm and the remaining local startup arithmetic use single precision;
absolute epochs retain double precision.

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

Release assembly for `thumbv7em-none-eabihf`, with the same Rust compiler,
optimization level 3, 16 codegen units and no LTO, reserves the following space
in individual functions. Both columns were rebuilt with these explicit matched
settings, and all emitted assembly fragments were inspected. The updated column
includes the typed algebra integration and final startup return-buffer cleanup.

| Function | Baseline bytes | Updated bytes |
| --- | ---: | ---: |
| `Prediction::new` | 6,620 | 6,252 |
| `Prediction::dense` | 5,684 | 2,532 |
| `NavigationFilter::step_with_aperture` | 15,972 | 10,388 |
| `SensorFusion::try_initialize` | 32,836 | 10,804 |
| `MotionAlignment::advance` | 18,564 | 7,476 |
| `MotionAlignment::finish` | 26,044 | 11,252 |
| `SensorFusion::solution` | 7,340 | 4,348 |
| `Prediction::integrated_constraints` | 1,660 | 1,748 |

These numbers sum the compiler's `.pad` directives. They exclude saved
registers and callee frames, and therefore do not provide a peak stack bound.
The direct automatic-initialization caller plus `finish` reservations decrease
from 58,880 to 22,056 bytes, a 62.54% reduction. The separate manual initializer
has a 29,772-byte reservation. Startup still requires substantially more than
an 8 KB task stack in this build; no target stack budget has been assumed.

The public gain-reporting condition function has an 18,908-byte reservation.
The runtime uses the compact private path inlined into `step_with_aperture`,
so the streaming measurement in the table is the relevant one for ordinary
updates. Keeping a public inspection API does not add its stack to every update.

The assembly can be regenerated with:

```bash
CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=3 \
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_LTO=false \
CARGO_PROFILE_RELEASE_PANIC=abort CARGO_PROFILE_RELEASE_DEBUG=0 \
CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=false \
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=false RUSTFLAGS='' \
CARGO_ENCODED_RUSTFLAGS='' cargo rustc -p sensor_fusion --lib --release \
  --no-default-features --features portable-math \
  --target thumbv7em-none-eabihf --locked -- --emit=asm
```

Before deployment, measure the complete active stack, including callers,
interrupt use and startup, with the actual firmware compiler and task layout.
These compiler reservations are memory evidence; they make no claim about
on-device execution time.

## Linked Cortex-M footprint

The committed link-only probes exercise construction, supplied-prior startup,
IMU/GNSS processing, solution and mounting health. They use the same
`thumbv7em-none-eabihf` compiler, optimization level 3, 16 codegen units, no LTO,
panic abort, and disabled debug assertions and overflow checks for both versions.
The probes link the original `97a8290` core and the final typed implementation;
they are not flashable firmware images.

| Read-only section | Baseline bytes | Updated bytes |
| --- | ---: | ---: |
| `.text` | 239,502 | 215,398 |
| `.rodata` | 3,032 | 4,559 |
| `.ARM.exidx` | 16 | 16 |
| **Total** | **242,550** | **219,973** |

The linked read-only footprint decreases by 22,577 bytes, or 9.31%. Neither
image contains allocator entry points. This result includes the shared algebra
code reached by the probe. It does not estimate firmware startup, drivers, RTOS
objects or a different application's link graph. See the
{download}`probe instructions <../../tools/navigation_validation/algebra_migration_probes/README.md>`
for the matched builder and its explicit profile.

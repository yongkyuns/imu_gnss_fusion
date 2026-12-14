# Embedded resource qualification

The production navigation crate uses fixed-size storage and defaults to the
standard target math implementation through its `std` feature. NXRS/NuttX can
use this same path. Builds without `std` must explicitly enable `portable-math`;
there is no automatic switch to the portable Rust `libm` crate.
SymPy, Python, high-accuracy integration and scenario generation remain in host
tools. They add no runtime dependency.

This page combines current qualification guidance with historical measurements.
Each numerical comparison belongs to its stated revisions and build settings.
The tables predate the current constraint cadence and do not measure the latest
object layouts or execution times. Later linked-size and layout evidence is in
the [algebra cleanup measurements](../algebra-api-performance.md), also scoped
to its recorded revisions. For current storage abstractions and update flow,
see [algebra and typed quantities](../algebra-migration.md) and
[architecture](../architecture.md).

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

The facade reserves the size of its largest inline estimator variant at
construction, including when uninitialized. Phase changes reuse that same
fixed storage: no dynamic allocation, resizing, or freeing is involved. The
alignment workspace borrows the facade's immutable configuration instead of
storing a duplicate. Alignment propagation commits the compressed factor in
place, retaining one temporary aperture-noise column rather than a second full
alignment factor. GNSS fixes exactly at IMU epochs use the live alignment
state; only a fractional-aperture trial needs a temporary snapshot. That
snapshot preserves the original integration when a fix fails its information
check. All scratch is fixed-size and uses the application's preallocated task
stack; size the stack for the worst path, not the current filter phase.

The previous filter's ESP32-S3 timing and type-size measurements are not evidence
for this replacement. Target flash, static RAM, maximum stack and worst-case
latency must be measured with matched compiler/profile settings on the intended
MCU. Host synthetic timing does not substitute for that qualification.

Record the target, toolchain, optimization profile, input rate, buffering
latency, enabled observation families, memory measurements and timing
percentiles with each benchmark. Include the covariance batch length and `pseudo_measurement_stride`, which
controls constraint opportunities independently of nominal prediction.
See [](../testing.md) for mathematical and
build checks that can run before target measurement.

For a reproducible host comparison, the opt-in profile prints type sizes and
per-step timing for prediction-only and constraint/GNSS processing:

```bash
cargo test -p sensor_fusion --release --test navigation_theory \
  profile_navigation_runtime -- --ignored --nocapture
```

The profile explicitly sets `pseudo_measurement_stride` to one, so its aided
case evaluates constraints on every interval. It does not measure the default
stride-ten workload. Record hardware and compiler context with the output, and
compare matched profiles. No target-MCU timing claim follows from this host
result.

## Earlier square-root runtime measurements

The measurements below record the previous square-root streaming path.
The current filter uses [sparse covariance and prediction batching](../algorithms/navigation-filter.md#prediction-only-batching).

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
revision `e667e0bf9aabc60d5960dea2e7173f55ced5fb58`, except where a follow-up
names another revision. The
[typed-migration report](../algebra-migration-performance.md) and
[algebra cleanup report](../algebra-api-performance.md) record later matched
linked-footprint comparisons. Their measurements also require their named
source and library versions.

The current default schedules vehicle constraints every ten consumed intervals.
No constraint residual or Jacobian is evaluated between those opportunities;
prediction and GNSS retain their physical interval schedule. This changes the
workload relative to the historical profiles below. Measure the configured
cadence explicitly instead of applying an old per-step timing to the current
runtime.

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

## Historical native component measurements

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

## Historical object sizes

These sizes belong to the preceding optimization comparison, before compact
prediction storage, streamed physical blocks and the current constraint cadence.
`JointFactor<65>` is the type name at those measured revisions; current inspection
workspaces use `JointFactor<C, M>`. Sizes below use the same x86-64 host ABI.
Containing objects overlap with their members and must not be added together
as a RAM estimate. A smaller temporary object does not establish peak stack use.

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

## Historical ARM compiler frame evidence

Release assembly for `thumbv7em-none-eabihf`, with the same Rust compiler,
optimization level 3, 16 codegen units and no cross-crate LTO, reserves the following space
in individual functions. Both columns were rebuilt with these explicit matched
settings, and all emitted assembly fragments were inspected. The updated column
includes the typed algebra integration and final startup return-buffer cleanup.

| Function | Baseline bytes | Updated bytes |
| --- | ---: | ---: |
| `Prediction::new` | 6,620 | 6,252 |
| `Prediction::dense` | 5,684 | 2,532 |
| `NavigationFilter::step_with_aperture` | 15,972 | 10,388 |
| Private `NavigationFilter::condition` | 22,364 | 18,908 |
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

The 18,908-byte condition frame belongs to the private runtime function. It is
called out of line by `step_with_aperture`; both frames remain live while gates
and conditioning execute. An earlier version of this report incorrectly
attributed it to the public gain-reporting API.

The saved assembly for the updated implementation contains this nested gate
path, with ordinary calls between each pair of functions:

| Function | Explicit reservation | Saved registers | Total |
| --- | ---: | ---: | ---: |
| `NavigationFilter::step_with_aperture` | 10,388 | 68 | 10,456 |
| Private `NavigationFilter::condition` | 18,908 | 100 | 19,008 |
| `estimation::condition_navigation<65>` | 4,652 | 36 | 4,688 |
| `covariance::marginal<10,65>` | 3,196 | 44 | 3,240 |
| `covariance::compensated_dot` | 48 | 32 | 80 |
| **Observed chain, bytes** | **37,192** | **280** | **37,472** |

This is a partial call-chain measurement for navigation revision `fbd47af` and
shared-library revision `e667e0b`, not a complete worst-case bound. It excludes
outer facade frames, interrupt storage and other callees. The table establishes
that ordinary updates also need substantially more than an 8 KB task stack in
this build. Later source revisions and compiler profiles require fresh
measurements.

Cargo's [LTO settings](https://doc.rust-lang.org/cargo/reference/profiles.html#lto)
specify that `lto = false` disables cross-crate LTO but can retain local ThinLTO
between codegen units. It differs from `lto = "off"`; the commands below preserve
the original measured profile.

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

## Further transport and stack reductions

A subsequent comparison uses navigation baseline `4b87830` and shared-library
revision `3f7ab1b`. The deterministic transition evolves nine error coordinates;
the remaining twelve rows are the identity. The factor transport multiplies
only those nine rows and copies the twelve unchanged prior rows. Every prior
column is retained, including correlations with calibration coordinates. IMU
input noise also acts only on the first nine rows; independent bias and clock
driving factors are appended afterward.

Using the existing typed block APIs reduces the multiplication terms in the two
triangular products from 5,292 to 2,268. On the same native
host and compiler, five batches of 30,000 calls measure a median of
2.223 microseconds for the original products and 0.803 microseconds for the
restricted products. Eighteen correlated, mixed-scale and partly singular
input-factor fixtures produce equal factor values and agree with an independent
double-precision covariance calculation. These are isolated product timings,
not complete filter or MCU speedups. Raw samples, including smaller gate
workspace experiments that were not adopted, are retained in
{download}`the follow-up measurements <../../tools/navigation_validation/performance/native-followup.csv>`.

Borrowing successful prediction and correction payloads from their `Result`
storage avoids additional large locals. A fresh matched ARM build of both
changes reduces the step's explicit reservation from 10,388 to 5,380 bytes.
The private condition reservation remains 18,908 bytes. The observed nested
gate chain decreases from 37,472 to 32,464 bytes including saved registers,
a reduction of 5,008 bytes (13.36%). These measurements retain the same
limitations as the preceding call-chain analysis.

A separate prototype split factor construction into another function. Its gate
branch used less stack, but its largest resolved path through construction and
dense prediction required 32,480 bytes. That extra function boundary was not
adopted because it did not improve the largest observed chain.

## Integrated follow-up and covariance correctness

The follow-up measurements below used shared-library revision
`19e57b12ede3e6ad001f14dad9428d2ec484e6d0`. Its factorization uses a complete
second modified Gram–Schmidt sweep and exact trailing source-support bounds.
A power-of-two amplitude normalization handles subnormal squared norms without
using a rounded tiny variance as a projection denominator. Scalar conditioning
converts normalized coefficients back to physical measurement units. These
changes retain single-precision arithmetic and introduce no covariance floor
or numerical rank cutoff.

The library also rejects certified proportional observation pairs. Its generic
conditioning API requires full row rank; these bounded checks do not constitute
a general exact-rank test for arbitrary dense dependencies involving three or
more observations. Positive independent measurement-noise blocks provide the
required rank in ordinary navigation configurations. Custom PSD/noiseless noise
models must still supply independent selected observation rows.

The correctness changes have a measurable cost in isolated numerical kernels.
Five matched native batches of 10,000 calls, using the then-default `no_std` math
backend, change the 21 by 41 factorization median from 27.944 to 29.159
microseconds and the 21-state, 10-observation conditioner without gain reporting
from 45.557 to 48.394 microseconds. All samples are retained in
{download}`the covariance comparison <../../tools/navigation_validation/performance/covariance-fix-native.csv>`.

A separate matched comparison runs the existing public navigation profile with
both the transport optimizations and corrected library. The baseline is
navigation `4b87830` with library `3f7ab1b`; both variants enable `std`, use
Rust 1.100.1 and the same native release profile. After one warmup per variant,
five alternating pairs each run 2,000 physical intervals per workload.

| Public navigation workload | Baseline median, µs/step | Updated median, µs/step |
| --- | ---: | ---: |
| Prediction only | 22.620 | 21.602 |
| Constraints and 10 Hz GNSS | 35.166 | 34.740 |

Prediction time decreases by 4.5% in this fixture. The aided median differs by
only 1.2%, with overlapping run ranges; treat that result as approximately
unchanged rather than evidence of a reliable aided-navigation speedup. These
are complete core-step timings on a shared native host, not recorded-replay,
browser or MCU timings. The previous product-only speedup must not be applied
to the complete filter. Raw samples are available in
{download}`the integrated profile <../../tools/navigation_validation/performance/native-followup-integrated.csv>`.

The preceding 32,464-byte gate-chain measurement uses library `3f7ab1b`.
A build with the corrected library preserves the step and private condition
reservations, but changes the gate marginal's explicit reservation from 3,196
to 3,332 bytes and saved registers from 44 to 60 bytes. Do not treat the earlier
chain total as a complete stack bound for the corrected library or firmware.

## Historical linked Cortex-M footprint

The committed link-only probes exercise construction, supplied-prior startup,
IMU/GNSS processing, solution and mounting health. They use the same
`thumbv7em-none-eabihf` compiler, optimization level 3, 16 codegen units, no cross-crate LTO,
panic abort, and disabled debug assertions and overflow checks for both versions.
The probes link the original `97a8290` core and the typed implementation measured
in this historical comparison; they are not flashable firmware images.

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

# Embedded resource qualification

The production navigation crate is `no_std` and uses fixed-size storage.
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

## Measured host baseline

The release profile measured on 2026-12-13 on an AMD EPYC 9V74 x86-64 host
with Rust 1.100.1 (`20ddd0171`, LLVM 23.1.5) produced the following object
sizes. The build used Cargo's default release profile, one build job and
disabled incremental compilation. These sizes reflect that host ABI; containing
objects overlap with their members and must not be added together as a RAM
estimate.

| Object | Bytes | Role |
| --- | ---: | --- |
| `SensorFusion` | 15,576 | Persistent facade, core, bounded input queues, startup windows and optional motion alignment. |
| `MotionAlignment` | 4,304 | Bounded coarse-alignment preintegrals, primitive uncertainty factors and original/baseline GNSS observations; included in `SensorFusion`. |
| `NavigationFilter` | 2,480 | Persistent state, covariance and construction configuration. |
| `Udu<21>` | 1,848 | One covariance factor. |
| `NominalState` | 104 | One mixed-precision physical state. |
| `FilterConfig` | 496 | One immutable physical model profile. |
| `Prediction` | 3,120 | Temporary RK2 states and derivatives. |
| `JointFactor<65>` | 8,128 | Temporary common error/observation factor. |

Across 2,000 physical apertures, mean host time was 95.599 microseconds per
prediction-only aperture and 152.634 microseconds with 100 Hz constraints and
10 Hz GNSS. This opt-in benchmark calls the navigation core directly; it does
not measure coarse initialization or the streaming facade's applicability
checks. These are one run's observed mean timings on a shared host, not
worst-case execution times or a matched performance comparison with earlier
measurements. Temporary object sizes do not measure peak stack: compiler allocation,
inlining, simultaneous live values and other call frames affect that quantity.
The benchmark command above remains the way to reproduce sizes and timing for
a particular build; target MCU memory and latency still require measurement.

## ARM compiler frame evidence

A release assembly build measured on 2026-12-13 for `thumbv7em-none-eabihf`, using Rust 1.100.1
(`20ddd0171`, LLVM 23.1.5) and the default Cargo release profile, reserves the
following stack space explicitly in individual functions:

| Function | Explicit frame reservation, bytes |
| --- | ---: |
| `estimation::condition_selected<65>` | 4,908 |
| `estimation::marginal<65>` | 3,180 |
| `Udu::from_factor_in_place<21, 33>` | 1,900 |
| Motion `compress_factor<30>` / `compress_factor<31>` | 2,372 each |
| `refine_gravity_prior_with_policy` | 16,236 |
| `refine_gravity_prior` convenience wrapper | 16 |
| `NavigationFilter::condition` | 21,484 |
| `NavigationFilter::step_with_aperture` | 15,964 |
| `SensorFusion::try_initialize` | 27,228 |
| `MotionAlignment::new` | 2,516 |
| `MotionAlignment::advance` | 18,692 |
| `MotionAlignment::finish` | 25,588 |
| `MotionAlignment::rebase` | 244 |
| Motion geometry `Problem::evaluate` | 972 |
| `SensorFusion::solution` | 7,356 |
| `SensorFusion::health` | 372 |

These numbers sum the compiler's `.pad` directives. They exclude saved
registers and callee frames, and therefore do not provide a peak stack bound.
The emitted direct call from `SensorFusion::try_initialize` to
`MotionAlignment::finish` has 52,816 bytes of combined explicit reservations
before either function's saved registers, deeper callees, outer callers or
interrupt use are counted. Initialization and update call chains therefore
require substantially more than an 8 KB task stack in this build. Fixed
storage and a small persistent filter object do not
establish that the current implementation fits a particular embedded task.
No target stack budget has been assumed.

The assembly can be regenerated with:

```bash
CARGO_INCREMENTAL=0 cargo rustc -p sensor_fusion --lib --release \
  --target thumbv7em-none-eabihf --locked -- --emit=asm
```

Before deployment, measure the complete active stack, including callers,
interrupt use and startup, with the actual firmware compiler and task layout.
These compiler reservations are memory evidence; they make no claim about
on-device execution time.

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

The release profile on an AMD EPYC 9V74 x86-64 host with Rust 1.100.1 measured
the following object sizes. These sizes reflect that host ABI; containing
objects overlap with their members and must not be added together as a RAM
estimate.

| Object | Bytes | Role |
| --- | ---: | --- |
| `SensorFusion` | 10,112 | Persistent facade, core, bounded input queues and startup gravity-window history. |
| `NavigationFilter` | 2,480 | Persistent state, covariance and construction configuration. |
| `Udu<21>` | 1,848 | One covariance factor. |
| `NominalState` | 104 | One mixed-precision physical state. |
| `FilterConfig` | 496 | One immutable physical model profile. |
| `Prediction` | 3,120 | Temporary RK2 states and derivatives. |
| `JointFactor<65>` | 8,128 | Temporary common error/observation factor. |

Across 2,000 physical apertures, mean host time was 72.007 microseconds per
prediction-only aperture and 122.532 microseconds with 100 Hz constraints and
10 Hz GNSS. These are observed mean host timings, not worst-case execution
times. Temporary object sizes do not measure peak stack: compiler allocation,
inlining, simultaneous live values and other call frames affect that quantity.
The benchmark command above remains the way to reproduce sizes and timing for
a particular build; target MCU memory and latency still require measurement.

## ARM compiler frame evidence

A release assembly build for `thumbv7em-none-eabihf`, using Rust 1.100.1
(`20ddd0171`, LLVM 23.1.5) and the default Cargo release profile, reserves the
following stack space explicitly in individual functions:

| Function | Explicit frame reservation, bytes |
| --- | ---: |
| `estimation::condition_selected<65>` | 4,908 |
| `estimation::marginal<65>` | 3,180 |
| `Udu::from_factor_in_place<21, 33>` | 1,900 |
| `refine_gravity_prior_with_policy` | 16,236 |
| `refine_gravity_prior` convenience wrapper | 16 |
| `NavigationFilter::condition` | 21,300 |
| `NavigationFilter::step_with_aperture` | 15,964 |
| `SensorFusion::try_initialize` | 27,964 |
| `SensorFusion::health` | 372 |

These numbers sum the compiler's `.pad` directives. They exclude saved
registers and callee frames, and therefore do not provide a peak stack bound.
Active initialization and update call chains require substantially more than
an 8 KB task stack. Fixed storage and a small persistent filter object do not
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

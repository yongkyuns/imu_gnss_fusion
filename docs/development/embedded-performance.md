# Embedded resource qualification

How much flash, RAM and CPU does a navigation configuration need on its
target? Start with the estimator's storage and math choices, then measure
the complete input and reporting paths at the intended sensor cadence.

## Storage and execution

`SensorFusion` uses fixed-size storage for the active estimator phase and
bounded input queues. Its nominal ECEF position and timestamps use `f64`.
Local errors, rotations, derivatives and covariance use fixed-size `f32`
matrices. Initialization can use a factored prior. Streaming navigation
stores the symmetric covariance and traverses the fixed nonzero transition
blocks.

Nominal state advances at every IMU interval. The default prediction batch
spans up to five intervals between covariance commits. Vehicle constraints
use an independent ten-interval stride. GNSS uses its capture epoch in the
physical aperture and can trigger an earlier covariance update.
[Covariance batching and correction](../algorithms/navigation-filter.md#prediction-only-batching).

Include the complete facade, input queues and worker stacks in the memory
budget. Exercise initialization, fractional-aperture GNSS, coincident
vehicle constraints, rejected observations and diagnostic snapshots when
checking peak stack. Use `motion()` for nominal kinematics and `solution()`
when the consumer needs the full projected covariance.

## Explicit math selection

The default `std` feature selects standard target math in navigation and
`stack-algebra`. Host, mobile and NXRS/NuttX consumers can use that default.

For a `no_std` target with no system math, select the fallback explicitly.

```toml
sensor_fusion = { path = "../sensor_fusion", default-features = false, features = ["portable-math"] }
```

Bare WebAssembly uses `portable-math` for software transcendentals and can
enable `std` to retain its standard square-root instructions. Check the final
target symbols and instructions when choosing a backend. On a
single-precision FPU, `f64` operations may call library routines.

## Measure the configured workload

Record the exact revision, toolchain, clock, memory placement and compiler
settings. Match the covariance and constraint strides, input cadence, GNSS
buffering and enabled observation families. On the target, measure linked
flash, static RAM, peak worker stack, delivered sample rate, CPU time and
GNSS latency. Check for lost inputs and verify progress through initialization
and a GNSS outage. Report host, build and physical device runs separately.

From the repository root, run the host profile to inspect type sizes and
compare prediction and aided update costs under the same compiler settings.

```sh
cargo test -p sensor_fusion --release --test navigation_theory --locked \
  profile_navigation_runtime -- --ignored --nocapture
```

The profile sets the constraint and covariance strides to one to measure
per-interval work. Use the configured recording and firmware for deployment
qualification. [Testing and recorded replay](../testing.md).

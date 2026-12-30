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

## Navigation structure qualification (2026-12-30)

The interval coordination refactor (`1574989`, baseline navigation code
`65ed90a`) separates physical observation assembly and shared noise sources
from the filter's stepping and commit logic. The deployed sparse numerical
kernels retain their state ordering, noise products and accumulation order.

Matched release builds were evaluated with the same bare-metal Cortex-M4F
benchmark at 100 Hz IMU input, 2 Hz GNSS, and 10/20/50 Hz constraint cadence.
Each run consumes 2,000 intervals with absent, intermittent or continuous
qualified turns, including GNSS at interior and endpoint epochs. Both the
ordinary and rank-two builds use covariance stride 5. Rust 1.99.1,
`thumbv7em-none-eabihf`, `portable-math`, optimization level 3 and one codegen
unit are matched. The rank-two build additionally enables `schmidt-turn`.
QEMU 11.1.2 counts guest instructions and the fixture measures stack high-water
with a fill pattern.

| Profile | Instruction change across nine cases | Peak fixture stack, bytes | Linked text, bytes |
| --- | ---: | ---: | ---: |
| Ordinary | +0.033% to +0.134% | 39,812 → 37,492 | 105,784 → 106,008 |
| Rank-two | +0.062% to +0.354% | 48,812 → 39,644 | 123,120 → 122,744 |

All 18 embedded cases match accepted observation counts and the final nominal
state and covariance checksum. Filter object size is unchanged. Host trace
checksums include every nominal state, all 441 covariance entries, corrections
and block innovations over 14,400 synthetic intervals at 10/20/50 Hz with both
profiles. They match exactly. On the covered-parking GNSS outage recording,
194,405 committed intervals per 10/20 Hz rank-two replay match the complete
trace checksum with zero runtime errors. No external trajectory reference is
used. The default, portable-math and all-feature Rust test runs pass (82, 82 and
87 tests respectively, plus the ignored host timing test in each build).

The instruction count and stack measurement are Cortex-M4F fixture results.
Physical CoreS3 cycle time, cache behavior and stack use require measurement
in the linked product.

### CoreS3 target build

Matched dual-IMU Motion Tracker probe builds on NXRS `62583815` use 20 Hz
constraint cadence, covariance stride five, the rank-two profile and the
production IRAM linker placement. Both pass the target ABI checks and use
identical resolved Kconfig and the same covered-parking playback fixture
(window 1330–1570 s, SHA-256 `4bface2f2f7fccfe741bfc0a2c025f1c25324ef1f5bd066c4a1f0c30c7dd818c`).

| Linked section or image | Main `65ed90a` (B) | Refactor `edd2779` (B) |
| --- | ---: | ---: |
| IRAM text | 115,652 | 113,308 |
| Shared SRAM reservation | 116,736 | 114,432 |
| Flash text | 1,226,365 | 1,228,461 |
| Initialized DRAM | 22,648 | 22,648 |
| DRAM BSS | 77,320 | 77,320 |
| Boot image | 2,199,256 | 2,199,256 |

The selected joint conditioner and prediction kernels retain IRAM placement.
The outlined batch forecast contains inlined sample-noise and latent-source
products in flash, reducing the shared SRAM reservation by 2,304 B. Its
instruction-cache effect remains to be measured in the product.

Both images are ready for the quiet physical replay. The CoreS3 USB-JTAG
interface did not respond to the read-only bootloader connection checks.
No flash was written. Worker CPU duty, peak handler latency, capture age and
stack high-water on the physical device remain pending.

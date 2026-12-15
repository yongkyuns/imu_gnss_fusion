<p align="center">
  <img src="titlebar.png" alt="IMU/GNSS Fusion" width="920">
</p>

<p align="center">
  <a href="https://github.com/yongkyuns/imu_gnss_fusion/actions/workflows/ci.yml"><img src="https://github.com/yongkyuns/imu_gnss_fusion/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange.svg" alt="Rust"></a>
  <a href="https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001"><img src="https://img.shields.io/badge/Web%20demo-GitHub%20Pages-blue" alt="Web demo"></a>
</p>

IMU/GNSS Fusion is a Rust navigation library and evaluation workspace for ground
vehicles. It combines physical IMU interval measurements with GNSS position and
velocity, estimates sensor mounting and calibration, and exposes the same
navigation runtime to native tools, the browser, and an iOS collection app.

**[Open recorded playback](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001)** ·
**[Read the documentation](https://yongkyuns.github.io/imu_gnss_fusion/docs/)** ·
**[Follow the demo guide](https://yongkyuns.github.io/imu_gnss_fusion/docs/tools/visualizer.html)**

![Recorded playback in the dark workspace: linked map and plot inspection, pinning a time, and selecting a turn interval](docs/_static/gifs/demo-playback.gif)

The shared Rust workspace shown above replays Urban short turn loop 001. Hover
a plot to move the shared timeline and route marker, click to pin a time, and
Shift-drag to inspect an interval. The recording uses automatic initialization;
reference traces are comparisons. [Open the static playback preview](docs/_static/screenshots/demo-playback-dark.png).

<details>
<summary>Synthetic walkthrough: truth, uncertainty, and turn inspection</summary>

![Synthetic evaluation in the dark workspace: show uncertainty, expand Mount pitch, select a turn interval, and restore both plots](docs/_static/gifs/demo-synthetic.gif)

This short low-noise turn scenario uses an independent initial heading prior.
Compare the estimate with known truth, enable **±3σ**, expand **Mount pitch**,
and select a turn interval before restoring both plots.
[Open the static synthetic preview](docs/_static/screenshots/demo-synthetic-dark.png).

</details>

Both walkthroughs use the actual shared Rust UI. The
[demo guide](docs/tools/visualizer.md) also covers baselines, configuration
changes, and exports.

## Navigation runtime

One navigation filter carries ECEF position and velocity, sensor attitude,
additive accelerometer and gyro corrections, sensor-to-car mounting, GNSS/IMU
time offset, antenna height, and rear-axle distance. The nominal state stores
23 scalars, including two unit quaternions; covariance has 21 local error
coordinates. Car axes are forward/right/down, and mounting `q_cs` maps sensor
vectors into those axes. Local outputs use north/east/down coordinates.

Prediction uses Heun RK2 on every IMU interval. The default profile evaluates
eligible vehicle constraints every 10 intervals, about 10 Hz for a 100 Hz IMU;
GNSS observations retain their own physical epochs. Measurement models retain
the physical IMU noise they share with prediction. Accepted observations are
conditioned one scalar at a
time with those shared correlations, followed by one state correction. The
covariance is stored as a UDU factor. See the
[navigation reference](docs/algorithms/navigation-filter.md) and
[mathematical formulation](docs/navigation-filter-formulation.pdf) for the
state, equations, assumptions, and numerical method.

The core uses fixed-size storage without heap allocation. Position and absolute
epochs retain double precision; local state and covariance use single precision.
The default `std` feature selects standard target math. A `no_std` build selects
`portable-math` explicitly; see
[math selection](docs/development/embedded-performance.md#explicit-math-selection).

Applications can provide a joint prior or use stationary gravity followed by
informative IMU/GNSS motion for startup. Tilt and yaw readiness are separate,
and both are required for coarse alignment completion. Sensor characterization,
installation geometry, vehicle-motion assumptions, and target resource costs
still need to be evaluated for the intended deployment.

## Quick start

Use a current stable Rust toolchain and run commands from the repository root:

```bash
cargo test -p sensor_fusion --locked
```

Run a bundled synthetic scenario in the native visualizer:

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

Add `--profile-only` to evaluate without a window. For recorded data, replace the
synthetic options with `--generic-replay-dir /path/to/replay-dir`; that directory
must contain `imu.csv` and `gnss.csv` in the
[replay format](docs/data-and-simulation.md).

The [quick-start guide](docs/quick-start.md) covers native prerequisites and
runtime integration. The [browser hosting guide](web/README.md) gives the
WebAssembly build commands and local server setup.

## Workspace

| Path | Purpose |
| --- | --- |
| `sensor_fusion/` | Allocation-free navigation filter, bounded `SensorFusion` streaming API, and production tests. |
| `road_events/` | `no_std` streaming road-event detectors and trip statistics. |
| `tools/` | Replay, simulation, reference comparisons, diagnostics, and the shared native/browser UI. |
| `web/` | Static browser host, replay worker, configuration, and hosted recordings. |
| `mobile/ios/` | iOS data collection, Rust FFI, recording, replay, and presentation. |
| `docs/` | Technical reference, user guides, and the mathematical formulation. |

Follow [architecture](docs/architecture.md) for component ownership and
[codebase guide](docs/codebase-guide.md) to find the source behind a behavior.
[API and conventions](docs/api-and-conventions.md) defines inputs, units,
frames, output epochs, and errors.

## Verification and documentation

The project checks production code against independent mathematical fixtures,
controlled synthetic cases, and committed recorded-data references. These
establish different kinds of evidence; [Testing](docs/testing.md) explains the
scope and commands.

The [covariance consistency suite](docs/development/covariance-consistency.md)
compares all 21 state uncertainties with independent synthetic truth across
maneuvers, outages, startup, and controlled sensor-model errors. Its
[measured findings](docs/development/covariance-results.md) distinguish
calibrated uncertainty from noise-scale errors, biased calibration, and invalid
vehicle constraints.

Build the documentation with warnings treated as errors:

```bash
python -m pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs target/docs-html
```

The public site keeps the interactive demo at its root and the reference under
`/docs/`. See [CI](docs/development/ci.md) for the shared build and publication
pipeline.

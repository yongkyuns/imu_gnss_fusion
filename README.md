<p align="center">
  <img src="titlebar.png" alt="IMU/GNSS Fusion" width="920">
</p>

<p align="center">
  <a href="https://github.com/yongkyuns/imu_gnss_fusion/actions/workflows/ci.yml"><img src="https://github.com/yongkyuns/imu_gnss_fusion/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange.svg" alt="Rust"></a>
  <a href="https://yongkyuns.github.io/imu_gnss_fusion/"><img src="https://img.shields.io/badge/Web%20demo-GitHub%20Pages-blue" alt="Web demo"></a>
</p>

IMU/GNSS Fusion is a Rust workspace for ground-vehicle inertial/GNSS navigation experiments. It contains an embedded-oriented fusion runtime, replay and simulation tools, synthetic trajectory generation, a browser visualizer, a `road_events` detector crate, and an iOS data-collection app.

- Web visualizer: [yongkyuns.github.io/imu_gnss_fusion](https://yongkyuns.github.io/imu_gnss_fusion/)
- Documentation: [yongkyuns.github.io/imu_gnss_fusion/docs](https://yongkyuns.github.io/imu_gnss_fusion/docs/)

![Hosted replay workflow in the web visualizer](docs/_static/gifs/web-visualizer-workflow.gif)

The browser visualizer is a wasm replay/simulation environment: it feeds hosted,
local, or synthetic IMU/GNSS inputs through the Rust fusion runtime and
`road_events`, then plots the resulting states, diagnostics, map traces, and
events. The example above loads a hosted iOS drive, runs the replay, shows speed,
attitude, bias, position, and map traces, then opens the Events tab and zooms and
pans the timeline around detected road-event activity.

## Navigation runtime

The filter follows OAN sensor/car conventions and uses 21 local error coordinates:
ECEF position/velocity, sensor attitude, additive IMU corrections, mounting,
GNSS/IMU delay, antenna height and rear-axle distance. Prediction uses Heun RK2;
observations share the physical IMU noise they reuse. A positive UDU factor stores
covariance. The full joint gain propagates accepted observation information to
all correlated estimated states; gyro-turn's ideal direct mounting sensitivity
is to tilt.

The runtime is allocation-free and uses fixed-size storage. Its default `std`
feature selects the standard target math implementation. A `no_std` build must
explicitly enable `portable-math`; see [math selection](docs/development/embedded-performance.md#explicit-math-selection). Global
position and epochs retain double precision; local state and covariance use
single precision. Construction supplies one hierarchical profile. Example
parameters are not characterized production tuning.

See [architecture](docs/architecture.md), the
[navigation reference](docs/algorithms/navigation-filter.md), and the
[complete formulation](docs/navigation-filter-formulation.pdf). Symbolic and
synthetic checks are independent of production code generation:

```bash
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/verify.py --check --report target/navigation-validation.json
cargo test -p sensor_fusion --test navigation_theory --locked
```

These checks establish mathematical and numerical behavior under stated
assumptions. Real sensor characterization, deployment motion qualification and
target MCU cost remain separate measurements.

## Quick Start

```bash
cargo build --workspace --locked
cargo test --workspace --locked
```

Run the native visualizer on a generic replay directory:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --generic-replay-dir /path/to/replay-dir
```

Run the native visualizer on a synthetic scenario:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

Build and serve the browser visualizer locally:

```bash
cargo build -p fusion_tools --bin visualizer --release --features portable-math --target wasm32-unknown-unknown --locked
wasm-bindgen --target web --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/visualizer.wasm
python3 -m http.server --directory web 8080
```

Build the documentation site:

```bash
python -m pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs target/docs-html
```

## Workspace

| Path | Purpose |
| --- | --- |
| `sensor_fusion/` | no-std navigation filter, bounded `SensorFusion` facade, positive UDU covariance, and production tests |
| `road_events/` | no-std streaming road-event detectors and trip statistics |
| `tools/` | `fusion_tools` crate for replay, simulation, diagnostics, synthetic generation, and native/wasm visualizer builds |
| `web/` | static browser host for the wasm visualizer and hosted datasets; not a Rust crate |
| `mobile/ios/` | iOS app, Rust FFI wrapper, recording/export tools |
| `docs/` | Sphinx source, integrated algorithm notes, and documentation assets |

See the [documentation site](https://yongkyuns.github.io/imu_gnss_fusion/docs/) for codebase navigation, API conventions, navigation and initialization details, road events, hosted datasets, visualizer workflows, iOS usage, and developer notes.

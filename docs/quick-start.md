# Quick start

Start with the browser demo to inspect a complete run. Use the native tools for
local recordings, and the Rust library when you are ready to integrate sensor
streams into an application.

## Replay and visualization

Open the [recorded playback demo](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001).
It selects, loads, and evaluates **Urban short turn loop 001** automatically.
The workspace shows the route on a geographic map beside car-heading and mounting
plots. Hover a plot to move the timeline and route marker, click to pin a time,
and press **Esc** to follow the pointer again. **Shift-drag** selects an interval.

Choose **Recording → Recorded data** for another hosted trip. To explore known
truth, select **Recording → Synthetic → City blocks**, choose **Low noise**, and
select **Run with changes**. The synthetic workspace uses local east/north axes.
Recorded reference traces may themselves be estimates; synthetic truth is known
by construction. The [demo user guide](tools/visualizer.md) has a walkthrough
animation for each mode, plus local CSV loading, comparison, and export steps.

## Build and verify

Use a current stable Rust toolchain. Run these commands from a local checkout:

```bash
git clone https://github.com/yongkyuns/imu_gnss_fusion.git
cd imu_gnss_fusion
cargo test -p sensor_fusion --locked
```

This runs the core tests using the checked-in dependency lockfile. It does not
need a graphics adapter or the native visualizer's system libraries.

To build the native GUI on Ubuntu, the CI configuration installs `libudev-dev`
and `pkg-config`; rendering also needs an available graphics backend. With the
native dependencies installed, run a bundled scenario:

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

The command evaluates the scenario and opens the same Rust workspace UI used by
the browser. Add `--profile-only` to print replay summaries without opening a
window. To replay your own plain CSV directory instead:

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --generic-replay-dir /path/to/replay-dir
```

Replace `/path/to/replay-dir` with a directory containing `imu.csv` and
`gnss.csv`. See [Data and simulation](data-and-simulation.md) for their schema.
Native recorded inputs are chosen at launch; in-app rerun is available for
synthetic inputs.

The broader developer checks are:

```bash
cargo build --workspace --locked
cargo test --workspace --locked
```

Python is required for independent symbolic validation and the documentation
site, not ordinary Cargo builds or tests. [Testing](testing.md) describes the
checks and what each one establishes.

## Runtime integration

Use one `SensorFusion` object for each independently timed IMU/GNSS input
stream. Choose the startup path that matches what the application knows:

| Starting information | Entry point |
| --- | --- |
| Unknown mounting | `SensorFusion::with_config` with its default unknown-mount mode. Gather stationary gravity and informative motion. |
| Known mounting | Supply the sensor-to-car rotation with `MountMode::Manual`. |
| Existing estimate to resume | Pass its state, covariance and epoch to `SensorFusion::from_prior`. |
| Caller owns interval and observation scheduling | Use `NavigationFilter` directly. |

The two mounting modes share a GNSS speed check and a diagonal initial prior.

Supply a characterized configuration for the sensors, installed geometry, and
motion assumptions. The defaults are a starting profile for evaluation.
[API and conventions](api-and-conventions.md) gives the typed input/output
contract and [Initialization](algorithms/initialization.md) explains the startup
requirements.

By default, vehicle constraints have a scheduled update opportunity every
10 IMU intervals, approximately 10 Hz for a 100 Hz IMU. Every IMU interval still
propagates, and GNSS timing is independent of this setting. The
[demo guide](tools/visualizer.md#set-the-vehicle-constraint-update-rate) shows
where to change the stride and compare runs.

Pass physical IMU interval means to `process_imu` and receiver fixes to
`process_gnss`. Keep sensor axes, units, acquisition timestamps, and missing
velocity components intact at the adapter boundary. Inspect `Update.error`,
`Update.navigation_usable`, and the output's actual epoch: the configured
buffering latency means that an output can precede the latest input arrival.

Use `motion()` when nominal output is enough and `solution()` when you also
need transformed covariance. `end_trip()` flushes queued intervals; it cannot
propagate through an unmeasured pause. See
[Runtime state and persistence](runtime-state-and-persistence.md) for lifecycle
and failure handling.

## Next reading

| Goal | Continue with |
| --- | --- |
| Understand the estimator before integrating it | [Filter overview](filter-algorithms.md), then [frames and notation](algorithms/frames.md) |
| Find the code that owns a behavior | [Architecture](architecture.md) and [codebase guide](codebase-guide.md) |
| Build the browser bundle locally | [Browser hosting instructions](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/web/README.md) |
| Check a mathematical or numerical change | [Testing](testing.md) and [symbolic validation](development/symbolic-validation.md) |

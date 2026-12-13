# Quick start

## Runtime integration

Use one `SensorFusion` object per input stream. Production integrations should
supply a characterized `Config` and a local joint prior through
`SensorFusion::from_prior`. `with_config` provides the convenience stationary and
heading bootstrap when its assumptions apply. Read
[](api-and-conventions.md) before adapting timestamped sensor readings.

Check `Update.error`, `Update.navigation_usable` and the solution's actual epoch.
The stream is intentionally buffered by the configured latency. `end_trip()`
flushes remaining intervals; it does not invent measurements across a pause.
See [](runtime-state-and-persistence.md).

## Build and verify

```bash
cargo build --workspace --locked
cargo test --workspace --locked
```

Python is required only for independent symbolic/theoretical validation and
documentation tooling. Ordinary Cargo tests use committed numerical fixtures.

```bash
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/verify.py --check --report target/navigation-validation.json
cargo test -p sensor_fusion --test navigation_theory --locked
```

See [](testing.md) for the complete validation commands and their limits.

## Replay and visualization

Open the [hosted visualizer](https://yongkyuns.github.io/imu_gnss_fusion/) or run
a native replay:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --generic-replay-dir /path/to/replay-dir
```

Run a synthetic scenario:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

Field replay evaluates the chosen sensor/motion profile. It is separate from the
controlled theoretical scenarios that check the filter equations.

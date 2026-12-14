# iOS collection and integration

`mobile/ios` contains the phone collection, recording and replay application.
Its Rust FFI owns the same `SensorFusion` and optional `road_events` objects used
by other hosts. Swift owns platform input, recording and presentation.

## Responsibilities

| Layer | Responsibility |
| --- | --- |
| Core Motion / Core Location adapters | Preserve sensor axes, SI units, acquisition timestamps and receiver accuracy semantics. |
| `SensorStore` | Manage live/replay sources and app-facing state. |
| `SensorFusionFFI` | Translate platform records into the typed Rust streaming contract. |
| Drive / Review views | Present route, motion, health and event outputs at their reported epochs. |
| `road_events` | Make road-event decisions from vehicle-motion quantities. |

Live collection and replay both use the Rust navigation filter. UI code must not
perform another mounting correction, timestamp substitution or covariance
adjustment. The public mounting convention is sensor to car, $q_{cs}$, with car axes
forward/right/down; conversion from older recordings belongs at the adapter
boundary. Additive gyro and specific-force corrections are applied in sensor
axes before the rotation to car axes. See
[Frames and error conventions](../algorithms/frames.md).

The runtime uses configured buffering latency. Navigation output therefore
carries a physical epoch that can precede the latest input arrival. Plot and map
comparison must retain that epoch. GNSS course derived from velocity is not an
additional independent heading observation.

Core Location does not supply a measured down-velocity component in this input
path. The adapter uses the horizontal velocity mode and retains the north/east
covariance, including correlations from a speed/course conversion. If horizontal
velocity is unavailable, it sends a position-only observation. It does not invent
a vertical speed or attach an arbitrary finite standard deviation to a missing
component. The Rust facade also accepts an optional full NED velocity covariance
for sources that provide one; see [](../api-and-conventions.md).

## Startup and lifecycle

Automatic bootstrap first requires qualified stationary data, then informative
IMU/GNSS velocity changes to determine sensor yaw. It supports arbitrary fixed
sensor orientation, including an inverted installation. The initial direction
of vehicle travel must match the configured forward/reverse assumption. The
receiver course at rest is not a heading observation. A trip that begins moving
without a gravity qualification interval needs a supplied prior. Mounting must
remain rigid during acquisition and subsequent navigation.

The alignment snapshot exposes the current `tiltReady` and `yawReady` criteria
separately. Both must pass together to complete coarse alignment. `coarseReady`
records that completion and remains true, while the current criteria can later
change as uncertainty changes. `navigationUsable` is a separate health result.
Gravity supplies the initial sensor tilt, while qualified gyro-turn
observations refine mounting tilt after startup. Follow the same
[initialization rules](../algorithms/initialization.md) in Swift presentation as
in the Rust runtime.

Use the runtime's error and usability fields to decide whether to display
navigation. A stream-end call flushes queued intervals. It does not justify
propagating across an unmeasured sleep interval. A source change, remount or
unsupported gap requires a fresh validated initialization.

The runtime does not issue a separate verdict that a saved calibration is
stable. Saved mounting values are prior information requiring their own
uncertainty, rather than exact rotations to force into a running state. See
[](../runtime-state-and-persistence.md).

### Saved mounting convention

Live Swift and FFI mounting values use scalar-first sensor-to-car `qCS` in FRD
axes. `MountMemoryDefaults` writes `mountMemoryQCS*` keys. On loading older
`mountMemoryQBV*` values, it normalizes and conjugates the inverse quaternion
once, writes the native keys and removes the legacy keys. The save timestamp
and enabled preference are retained. A valid native value takes precedence
when both formats exist; clearing calibration removes both sets of quaternion
keys and the timestamp while preserving the enabled preference.

The core stores ECEF sensor attitude `q_es`. The presentation snapshot provides
derived car attitude `qNC`; sensor attitude in local NED can be derived as
`qNS = qNC * qCS` for diagnostics. Rebuild the C interface and Swift application
together when their snapshot layout changes.

This migration does not alter `.motionfusion` schema 1: recordings contain raw
observations and optional platform attitude, rather than fused mounting or
correction states.

## Recording and replay

Raw sessions use `.motionfusion` recordings with timestamped sensor records
and session metadata. From the repository root, export a session to the generic
replay layout:

```bash
python3 mobile/ios/scripts/export_motionfusion.py \
  ~/Downloads/session.motionfusion --output-dir target/session-web
```

The output includes `imu.csv`, `gnss.csv`, and `summary.txt`. Inspect the summary
for sample rates, position-only fixes, and rejected position-accuracy records,
then load the CSV files using the [demo user guide](../tools/visualizer.md).

The generic format preserves IMU readings, GNSS position, NED velocity and their
reported uncertainty. Where velocity is reconstructed from speed/course, record
that conversion when reporting reference comparisons. Dataset packaging is
described in [](../development/datasets.md).

## Code locations and checks

- App state and collection: `mobile/ios/IMUGNSSPhone/App/SensorStore.swift`.
- Rust bridge: `mobile/ios/SensorFusionFFI/src/lib.rs`.
- C interface: `mobile/ios/SensorFusionFFI/include/sensor_fusion_ffi.h`.
- Export: `mobile/ios/scripts/export_motionfusion.py`.

The iOS CI job builds/tests the wrapper and application. Simulator replay checks
integration behavior; it does not characterize real sensor errors, timing or
background collection on a device.

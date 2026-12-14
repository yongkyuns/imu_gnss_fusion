# iOS App

This directory contains the iOS vehicle-motion app, SwiftUI UI, Rust FFI wrapper, and `.motionfusion` export tools.

The app currently includes:

- Drive, Review, Settings, and developer Diagnostics tabs;
- MapKit route display with motion-event annotations;
- live navigation status, mounting readiness, navigation snapshots, and trip summaries;
- Rust FFI integration for `sensor_fusion` and `road_events`;
- harsh behavior preset settings;
- event audio settings;
- mount-memory settings;
- raw `.motionfusion` recording, playback/export support, and resource/profiling diagnostics.

## Fusion Coordinates And Saved Mounts

The Rust/Swift interface uses sensor axes `s`, car axes `c`
(forward/right/down), and local axes `n` (north/east/down). Quaternions are
scalar-first Hamilton values `[w, x, y, z]`. `qCS` rotates sensor vectors into
car coordinates. The core stores ECEF sensor attitude
`q_es`; the snapshot provides derived car attitude `qNC` for driving displays
and motion analysis. Diagnostic local sensor attitude is derived as
`qNS = qNC * qCS`. Gyro and specific-force correction offsets are added to raw
sensor samples before rotation into car axes.

The C snapshot layout changes with this interface, so rebuild the XCFramework
and app together. Previously saved mounting quaternions are conjugated once
from the old car-to-sensor keys into the `mountMemoryQCS*` keys. The saved time
and enabled preference are retained.

Raw `.motionfusion` schema 1 remains unchanged: it stores sensor observations,
GNSS, barometer samples, and optional platform attitude, without fused mount or
correction states. Existing recordings can be replayed directly.

## Build The Rust FFI XCFramework

Install the iOS Rust targets:

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
```

Optional, for Intel simulator slices:

```bash
rustup target add x86_64-apple-ios
```

Build the XCFramework:

```bash
cd mobile/ios
./scripts/build_sensor_fusion_xcframework.sh
```

The script packages the Rust static library as `mobile/ios/build/SensorFusionFFI.xcframework` and copies `include/sensor_fusion_ffi.h` into `mobile/ios/build/include/`.

## Generate The Xcode Project

```bash
cd mobile/ios/IMUGNSSPhone
xcodegen generate
```

## Build / Run

1. Open `mobile/ios/IMUGNSSPhone/IMUGNSSPhone.xcodeproj` in Xcode.
2. Select a physical iPhone for real GNSS/IMU data.
3. Run the app and grant Location + Motion permissions.

The simulator can build UI code, but it does not provide realistic GNSS/IMU streams.

## Export `.motionfusion` Recordings

Use the stdlib-only exporter to inspect an iOS raw session recording and create generic replay inputs:

```bash
cd mobile/ios
python3 scripts/export_motionfusion.py ~/Downloads/session.motionfusion --output-dir /tmp/session-web
```

The output directory contains:

- `imu.csv` with `t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2`;
- `gnss.csv` with the generic replay GNSS columns;
- `summary.txt` with counts, duration, IMU/GNSS rates, position-only observations, rejected position-accuracy records, and accel/gyro magnitude statistics.

Horizontal velocity is taken from recorded north/east values or qualified
speed/course data. Its covariance includes both speed and course uncertainty;
the optional three trailing GNSS covariance columns retain the cross terms.
Unmeasured down velocity and its uncertainty are `NaN`. A valid position fix is
retained when velocity or its uncertainty is unavailable. Known low speed can
qualify stationary initialization without creating a zero-velocity likelihood;
unknown raw speed remains `NaN`. Course is never exported as independent heading.
Missing position accuracy is reported and that fix is omitted, rather than
assigning an invented accuracy.

## Package A Hosted Dataset

```bash
python3 scripts/package_ios_motionfusion_dataset.py \
  target/ios-raw-sessions/<recording>.motionfusion \
  --dataset-id ios-new-drive \
  --title "iOS new drive" \
  --label "iOS new drive"
```

By default this writes the packaged dataset under `web/datasets/<dataset-id>/` and updates both:

- `web/datasets/manifest.json`;
- `.github/datasets/generic-datasets.json`.

Use `--no-update-web-manifest` or `--no-update-ci-manifest` for local-only packaging variants.

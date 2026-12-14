# Hosted datasets

The demo offers recorded drives directly through **Recording → Recorded data**.
The maintained inventory is
[`web/datasets/manifest.json`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/web/datasets/manifest.json),
which also supplies the labels and descriptions shown in the picker.

## Choose a recording for the question

| What to inspect | Recording | Reference data |
| --- | --- | --- |
| A short drive with repeated turns | [Urban short turn loop 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001) | Position, attitude, mounting, and motion. |
| Repeated turning geometry | [Parking-lot figure eight 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=parking-lot-figure8-nominal-001) | Position, attitude, mounting, and motion. |
| Low-speed starts, stops, and tight turns | [Urban stop-go tight turns 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-stop-go-tight-turns-nominal-001) | Position, attitude, mounting, and motion. |
| Navigation through receiver outages | [Covered-parking urban drive, GNSS outage 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=covered-parking-urban-drive-gnss-outage-001) | Position, attitude, mounting, and motion. |
| A gap in recorded sensor data | [Covered-parking urban drive, data gap 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=covered-parking-urban-drive-data-gap-001) | Reference streams are also affected by the gap. |
| A large installation rotation on a longer drive | [Mixed-road long drive, large mount offset 002](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=mixed-road-long-drive-large-mount-002) | Position, attitude, mounting, and motion. |
| Phone input and a reverse-parking maneuver | [iOS mixed drive, reverse parking 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=ios-mixed-drive-reverse-parking-001) | Raw IMU/GNSS; no supplied reference overlays. |
| Stationary phone input | [iOS stationary smoke 002](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=ios-stationary-smoke-002) | Raw IMU/GNSS; no supplied reference overlays. |

These links select and evaluate the named recording after the browser loads
the dataset manifest. In the picker, **Search recordings** filters by the
human-readable label.

## Interpret the result

The **UBX/reference datasets** group contains recordings with reference streams;
**iOS recordings** contains phone exports. These are source groups, not quality
ratings. Check **Recording → Reference availability** and the selected
recording's description before drawing conclusions.

A receiver outage and a sensor-data gap exercise different behavior. During a
GNSS outage, recorded IMU intervals can still support propagation. A gap in IMU
data does not provide the motion needed to propagate through the missing
interval. Keep that distinction when reading plots or assessing a trajectory.

A stationary-only recording can be useful for inspecting raw inputs and gravity
qualification while never completing automatic yaw acquisition. **Navigation
did not initialize** is therefore a possible expected outcome for that kind of
recording. See [Initialization](../algorithms/initialization.md).

Supplied reference solutions may come from another estimator rather than an
independent survey. Reference attitude, mounting, position, and motion can have
different time coverage. Automatic runs do not use those reference angles to
initialize the filter; **Reference prior** is an explicit assisted mode.

## Files and maintenance

Each hosted package includes compressed `imu.csv.gz` and `gnss.csv.gz`, a package
manifest, and any listed reference streams. The browser manifest is the
complete, current inventory; the examples above are a task guide to it.

The [data-format reference](../data-and-simulation.md) defines the columns and
frame conversions. [Dataset maintenance](../development/datasets.md) explains
packaging, checksums, schema checks, and replay validation before publication.
For map, plot, and comparison controls, continue with the
[demo user guide](../tools/visualizer.md).

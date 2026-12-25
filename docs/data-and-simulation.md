# Data and simulation

Native and browser replay use the same CSV input format and Rust navigation
runtime. This page defines the file boundary: units, coordinate frames,
timestamps, missing measurements, and optional reference data. Follow the
[demo user guide](tools/visualizer.md) to load these files interactively.

## Generic replay directory

A replay directory contains `imu.csv` and `gnss.csv`. Both are plain UTF-8 text
with a header row and numeric comma-separated fields. Use continuous seconds on
a common time basis. Keep acquisition timestamps distinct from packet arrival
time, and preserve gaps rather than creating synthetic measurements to fill
them.

### IMU samples

`imu.csv` has this header and order:

```text
t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2
```

| Columns | Meaning |
| --- | --- |
| `t_s` | End of the physical IMU interval, in continuous seconds. |
| `gx_radps`, `gy_radps`, `gz_radps` | Mean angular rate in sensor axes $s$, in rad/s. |
| `ax_mps2`, `ay_mps2`, `az_mps2` | Mean measured specific force in the same sensor axes, in m/s². Gravity has not been removed. |

Apply the fixed sensor calibration and axis mapping before export. Keep the
installation rotation for the runtime to estimate or accept as a prior; do not
pre-rotate input into car axes. The adapter must establish which physical
interval each mean represents. Instantaneous samples, overlapping means, and
interval means have different noise relationships; changing a filename cannot
make them interchangeable. See [API and conventions](api-and-conventions.md).

Keep exporting every physical IMU interval when changing the runtime's
[vehicle-constraint stride](tools/visualizer.md#set-the-vehicle-constraint-update-rate).
That setting schedules constraint observations within the filter; the CSV
sampling and each row's represented interval remain unchanged.

### GNSS samples

`gnss.csv` begins with these 13 required columns, in this order:

```text
t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps
```

| Columns | Meaning |
| --- | --- |
| `t_s` | Reported receiver acquisition timestamp, in continuous seconds on the IMU time scale. This timestamp determines interval association. |
| `lat_deg`, `lon_deg`, `height_m` | Antenna position as WGS84 latitude/longitude in degrees and ellipsoidal height in metres. |
| `vn_mps`, `ve_mps`, `vd_mps` | Antenna velocity in local north/east/down axes $n$, in m/s. |
| `pos_std_n_m`, `pos_std_e_m`, `pos_std_d_m` | Reported position standard deviations in NED, in metres. |
| `vel_std_n_mps`, `vel_std_e_mps`, `vel_std_d_mps` | Reported velocity standard deviations in NED, in m/s. |

These accuracy fields are standard deviations, not variances or confidence
radii. Convert a receiver's reported accuracy to the intended statistical
meaning at the adapter boundary.

Optional columns follow the required 13 and are identified by name:

| Column or group | Meaning |
| --- | --- |
| `course_rad` | Course from velocity, for display. |
| `heading_rad` | Historical alias for `course_rad`. Supply one of these names, not both. |
| `independent_heading_rad` | Independently measured car heading, such as dual-antenna heading. This alone maps to the runtime's `GnssSample.heading_rad`. |
| `vel_cov_ne_m2ps2`, `vel_cov_nd_m2ps2`, `vel_cov_ed_m2ps2` | Velocity covariance cross terms in m²/s². Supply all three together; their order after the required columns is flexible. |

The standard-deviation columns provide the covariance diagonal. Without the
optional covariance group, the velocity covariance is diagonal. Unknown optional
column names and repeated names are rejected.

**Course and heading have different meanings.** Existing `heading_rad` CSV
values may be held course during a stop. These values remain display data. Startup derives course from horizontal
velocity at sufficient speed. Use the independent heading column only when
the source measures heading independently of velocity.

### Missing velocity and angles

Use `NaN` for an unavailable velocity component, its standard deviation, or an
unavailable optional angle. A horizontal likelihood requires finite north/east
velocity and positive finite north/east standard deviations; a full velocity
likelihood also requires the down component and its uncertainty. Otherwise the
adapter can retain a position-only fix.

A known measured horizontal speed can still help qualify stationary startup
when velocity covariance is unavailable. Unknown speed must stay `NaN`: zero
means a measured stopped vehicle. Position, position accuracy, timestamps, and
any supplied covariance cross terms must remain finite.

Phone exports preserve horizontal speed/course covariance and position-only
fixes. They omit unmeasured down velocity and do not derive independent heading
from course. Missing receiver accuracy is not replaced with a tuning default.

## Reference files

Optional reference streams support comparisons. Their timestamps need not
match the IMU rows, but must use the same time basis. Each reference can cover a
different interval. A reference from another navigation system is an estimate;
report how it was obtained when interpreting a discrepancy.

| File | Columns | Use |
| --- | --- | --- |
| `reference_attitude.csv` | `t_s,roll_deg,pitch_deg,yaw_deg` | Car-attitude overlays and error plots. |
| `reference_mount.csv` | `t_s,roll_deg,pitch_deg,yaw_deg` | Historical mounting-reference angles, converted at the adapter described below. |
| `reference_position.csv` | `t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,heading_rad` | Geographic path, local position, velocity, and heading overlays. |
| `reference_motion.csv` | `t_s,wx_radps,wy_radps,wz_radps,ax_mps2,ay_mps2,az_mps2` | Car-frame angular rate and linear acceleration for motion comparisons. |

Current runtime and displayed car axes are forward/right/down. Car attitude
uses the local NED frame and the rotation convention in
[Frames and error conventions](algorithms/frames.md). Reference linear
acceleration is distinct from the measured specific force in `imu.csv`.

### Historical mounting-reference axes

The existing `reference_mount.csv` format stores sensor-to-car angles in
forward/left/up axes. The replay adapter converts this one historical file
format to the current sensor-to-car forward/right/down rotation $q_{cs}$ before
plotting it or using it as a prior. Live/manual mounting inputs already use
$q_{cs}$ and must not receive that conversion again.

In matrix form the file conversion is

$$
C_{cs}=\operatorname{diag}(1,-1,-1)\,C_{\mathrm{FLU},s}.
$$

The source functions are `legacy_reference_mount_rpy_to_q_cs` and
`q_cs_to_legacy_reference_mount_rpy` in
`tools/src/visualizer/pipeline/reference.rs`. Use them when adapting or exporting
these historical reference files.

Reference streams are normally used for display and evaluation. Selecting
**Reference prior** in the demo, or `--misalignment manual` in the native tool,
allows reference mounting to seed startup. Record that choice in any reported
comparison; it changes the information supplied to the filter.

## Hosted data

Hosted packages compress the CSV files for download. Native replay and the
browser's local drop handler use extracted CSVs. See
[Hosted datasets](data/hosted-datasets.md) for examples and
[Dataset maintenance](development/datasets.md) for packaging and validation.

## Synthetic scenarios

The `.scenario` files under `tools/motion_profiles/` describe controlled motion:
city blocks, figure-eight paths, grades and stops, straight driving, attitude
excitation, and fault cases. The generator produces IMU/GNSS measurements and a
known trajectory, which the same replay path evaluates.

From the repository root, run a scenario directly:

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

The noise options are `truth`, `low`, `mid`, and `high`. Add `--profile-only` for
summaries without a window. Use the CLI's `--help` to inspect controls for sensor
rates, mounting, seed, time shift, and injected faults.

### GNSS timestamp offset and packet delivery latency

The following synthetic regression generates 100 Hz IMU and 2 Hz GNSS streams
from the same known trajectory. It adds a signed GNSS timestamp offset while
keeping the physical GNSS measurements unchanged. A separate preprocessor
models delivery latency and jitter, orders packets by timestamp and releases
only packets covered by its holdback. The fusion facade runs with zero transport
holdback.

```bash
cargo test -p fusion_tools --release --locked --test synthetic_clock_offset -- --ignored --nocapture
```

The campaign covers city blocks and figure-eight motion, multiple noise levels
and seeds, automatic and known mounting, and signed offsets up to 100 ms. It
checks the mean delay estimate over the final 60 seconds against the injected
offset (10 ms tolerance). Identical timestamp-ordered inputs must produce
identical sampled estimates and uncertainty across delivery patterns. The test
also verifies that packets exceeding the external holdback are handled outside
the filter. The tight-prior sensitivity cases report convergence for truth and
mid-noise receiver covariance with offsets of at least 50 ms. The initial delay
mean is zero in all cases, and its default standard deviation is 100 ms. Mid
noise includes both motion profiles, two city-block noise seeds, and a sweep of
offsets with the former 10 ms prior. The larger offsets can require more
excitation or a broader prior to converge within 15 minutes.

`target/synthetic-clock-offset/summary.csv` records the conditions, convergence
and admission counts. The per-case CSVs contain time, injected delay, estimated
delay and one-sigma uncertainty. The CI release synthetic campaign retains them
as artifacts.

### Rear-axle distance

The rear-axle distance regression uses independent rigid-body kinematics to
generate 100 Hz IMU and 2 Hz GNSS measurements at a known longitudinal offset
from the rear axle. The vehicle starts at rest and follows a repeating figure
eight during a ten-minute simulation, providing turns of both signs. The test
covers true distances of 0, 1.5 and 2.5 m, incorrect initial means, the default
0.5 m and wider 1 m prior standard deviations, noiseless and mid-noise data, and known and
automatic mounting. It requires the rear distance error to be at most
0.1 m at one-second checkpoints in the final minute and its final standard
deviation to be below 0.1 m, with navigation usable at the end.

```bash
cargo test -p fusion_tools --release --locked --test synthetic_rear_axle -- --ignored --nocapture
```

The separate `export_synthetic_replay_generic` binary converts an **existing
multi-file synthetic dataset** into `imu.csv` and `gnss.csv`:

```bash
cargo run --release -p fusion_tools --bin export_synthetic_replay_generic --locked -- \
  /path/to/synthetic-data /path/to/replay-dir \
  --signal-source meas
```

By default its source directory contains `time.csv`, `gyro-0.csv`,
`accel-0.csv`, `gps_time.csv`, and `gps-0.csv`. `--data-key` selects another
measurement suffix; `--signal-source ref` selects the corresponding `ref_gyro`,
`ref_accel`, and `ref_gps` files. This converter does not accept a `.scenario`
file. It also accepts sensor-to-car mounting angles and GNSS uncertainty; check
`--help` before converting a dataset with different assumptions.

## Dataset packaging and validation

`scripts/package_dataset.py` checks headers, numeric values, row counts, time
ordering and bounds, then writes deterministic gzip files, byte counts, and
SHA-256 hashes into a package manifest. It packages a generic replay directory
or converts a supported multi-file synthetic dataset first.

`scripts/package_ios_motionfusion_dataset.py` first converts a `.motionfusion`
recording through `mobile/ios/scripts/export_motionfusion.py`, then uses that
same package format and updates the web and CI manifests. The browser loads
required IMU/GNSS streams and the optional references listed in the manifest.

See [Dataset maintenance](development/datasets.md) for publication commands and
[Testing](testing.md) for replay checks against committed references.

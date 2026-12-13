# API And Conventions

Public APIs use SI units unless the field name says otherwise. Raw IMU samples stay in the IMU sensor frame; callers do not pre-rotate them into the vehicle frame.

For the full frame convention, including error-state injection sides, see [](algorithms/frames.md).

## Frames And Stored State

| Symbol | Meaning |
| --- | --- |
| $s$ | physical IMU sensor axes |
| $c$ | forward-right-down car axes |
| $n$ | local north-east-down navigation axes |
| $e$ | Earth-centered, Earth-fixed axes |
| $i$ | quasi-inertial frame |

The public mount is **sensor to car**:

$$
x^c=C_{cs}x^s,\qquad C_{cs}=R(q_{cs}).
$$

The runtime stores sensor attitude $q_{ns}$ and derives car attitude:

$$
q_{nc}=q_{ns}*q_{cs}^{-1},\qquad x^n=C_{ns}x^s.
$$

Quaternions are scalar first and use the Hamilton product.
Both rotation errors multiply on the left in their destination frames.
Specific-force correction $b_f$ and gyro correction $b_\omega$ are added
to measured sensor channels. These are the native Open Aided Navigation
conventions used throughout the public runtime.

## Migrating Callers To The OAN Contract

The runtime and its consumers use one native convention; old frame names are
not aliases. A caller migrating a saved estimate must transform its values,
not just rename fields:

- Convert the previous car-to-sensor mount to `q_cs` by quaternion conjugation.
- Compose sensor attitude as `q_ns = q_nc * q_cs` from the previous car attitude.
- Negate a previously subtracted gyro or accelerometer bias to obtain the added
  correction offsets `b_w` or `b_f`.
- Reorder covariance to `[delta_p_n, delta_v_n, psi_n, delta_b_f, delta_b_w,
  psi_c]` and transform its attitude, mounting, and correction coordinates,
  retaining all cross terms. The frame reference derives the car/sensor
  attitude relation; a numeric index permutation alone is insufficient.

Live CLI mounting angles are roll, pitch, and yaw of sensor-to-car FRD `q_cs`.
Historical reference CSV mounting angles retain their original FLU meaning and
are converted only by explicitly named import/export adapters. Raw IMU and GNSS
recordings keep their original sensor and navigation coordinates. The mobile
app migrates its saved inverse mounting quaternion once into distinct `QCS`
keys, preserving the saved timestamp and enable setting.

## Core Inputs

| Input | Required convention |
| --- | --- |
| `ImuSample::gyro_radps` | raw sensor-frame angular rate $[x_s, y_s, z_s]$, rad/s |
| `ImuSample::accel_mps2` | raw sensor-frame specific force $[x_s, y_s, z_s]$, m/s^2 |
| `GnssSample::lat_deg/lon_deg/height_m` | WGS84 latitude/longitude degrees and ellipsoidal height meters |
| `GnssSample::vel_ned_mps` | local $[\text{north}, \text{east}, \text{down}]$ velocity, m/s |
| `GnssSample::pos_std_m` | one-sigma local NED position standard deviations, meters |
| `GnssSample::vel_std_mps` | one-sigma local NED velocity standard deviations, m/s |
| `GnssSample::heading_rad` | optional vehicle yaw/course heading in NED, radians clockwise from north toward east |
| `VehicleSpeedSample` | nonnegative speed magnitude along vehicle `+X`; direction selects forward/reverse |

### Specific Force And Kinematic Acceleration

The IMU input and added `b_f` correction describe specific force. In car axes,
`f_c = C_cs (f_s + b_f)`. Kinematic acceleration is
`a_c = f_c + C_cn [0, 0, g]`. Mobile and replay displays, longitudinal trip
statistics, and vertical road-motion inputs use `a_c`. Harsh-corner detection
uses `f_c.y` as passenger side-load, including banking effects. Its shared
lateral trip statistic uses the same side-load quantity. Raw sensor channels
are not used as substitute car-frame display values.

## Mount Modes

`SensorFusion` supports two public construction modes:

| Mode | Behavior |
| --- | --- |
| `MountMode::Auto` | internal align estimates the initial $q_{cs}$; EKF initializes after mount readiness and the first usable GNSS seed |
| `MountMode::Manual(q_cs)` | caller supplies the initial $q_{cs}$; internal align is disabled, but EKF residual mount states remain live with a prior |

Manual mode does not mean the facade freezes every EKF mount state. `with_mount` and `set_misalignment` provide the physical mount seed and bypass align. At EKF initialization, the runtime seeds mount covariance from the manual prior so residual mount correction can still occur.

## Alignment And Mount Ownership

Automatic mode initializes a gravity-dominance hypothesis from the first
contiguous one-second time-weighted mean of raw specific force. It does not
wait for a stationarity or sample-count gate. Thereafter only planar turn-gyro
NHC refines tilt; IMU/GNSS horizontal acceleration estimates yaw.

| API | Meaning |
| --- | --- |
| `SensorFusion::mount_q_cs()`, `Update::mount_q_cs` | available coarse or manual estimate before initialization; active EKF mount afterwards, including while waiting for GNSS reseed |
| `SensorFusion::mount_ready()` | a manual seed is available, or automatic handoff has initialized navigation |
| `SensorFusion::align()`, `align_debug()` | coarse-estimator diagnostics when automatic alignment exists; absent in manual mode |
| `Align::coarse_alignment_ready()` | current coarse covariance and yaw-observation state meet the handoff gates; prediction can make it false again |
| `Align::covariance_car()`, `sigma_deg()` | coarse rotation-vector uncertainty in car axes; not the later EKF mount covariance or general Euler-angle uncertainty |

The first automatic handoff seeds the EKF mount covariance. Subsequent GNSS
reseeds preserve the active EKF mount and its full covariance rather than
replacing them with coarse diagnostics. `set_align_config` starts a new coarse
estimator and initialization interval, while retaining any already running
EKF mount and readiness.

### Native State Contract

The error-coordinate order is position, velocity, sensor attitude,
specific-force correction, gyro correction, and mounting, with three
coordinates per group. Sensor attitude uses NED left errors; mounting uses
car left errors. The nominal fields are `q_ns0..q_ns3`, `q_cs0..q_cs3`,
`b_fx/b_fy/b_fz`, and `b_wx/b_wy/b_wz`.

Use the derived car-attitude accessors for vehicle displays. Sensor-attitude
covariance alone is not car-attitude covariance: the conversion includes
the attitude/mount cross terms.

`set_misalignment(q_cs)` replaces the sensor-to-car mounting estimate while
preserving an existing sensor attitude. The resulting derived car attitude
therefore reflects the new mounting. Coarse state is read through
`mount_quaternion()`, `covariance_car()`, and `config()`.

Historical recording and saved-prior conversions are confined to their
import boundaries. New public values and live exports use $q_{cs}$ in
forward-right-down car axes; reference CSV files retain their published
format and are converted by their dataset adapter.

## EKF Initialization

Yaw initialization is mode-specific:

- auto mode initializes once mount is ready and uses `heading_rad` when present, otherwise GNSS course once horizontal speed is at least $\max(\texttt{yaw\_init\_speed\_mps}, 1.0)$, otherwise yaw $0$;
- manual mode waits for `heading_rad` and speed above $\max(\texttt{yaw\_init\_speed\_mps}, 20 / 3.6)$.

The first GNSS sample after mount readiness initializes the EKF immediately when
the mode-specific yaw rule is satisfied. After initialization, GNSS samples are
queued by `process_gnss` and fused at the next IMU epoch. If the queued GNSS
sample is between $0$ and $0.05\,\mathrm{s}$ older than that IMU epoch, eligible NHC
rows can be fused in the same batch.

The runtime anchors WGS84 GNSS into a local navigation frame and reanchors when
local displacement exceeds $5000\,\mathrm{m}$. Reanchoring creates a new local origin,
rotates the navigation state/covariance into the new local frame, clears
align/GNSS interval coupling, and resets the current local position near zero.

## Runtime State

Each processed input returns an `Update` with a single lifecycle `state`, `navigation_usable`, `navigation_started`, mount readiness, and the current $q_{cs}$ when available. Use those public fields, or `SensorFusion::health()`, instead of inferring readiness from internal EKF existence.

The main public states are:

- `NotReady` and `Initializing`: keep feeding samples; public navigation is not usable yet.
- `Running`: navigation is usable, but convergence is not mature enough for saved priors.
- `Stable`: navigation is usable and invariant states are stable enough to persist externally.
- `Degraded` and `DegradedDeadReckoning`: navigation may still be usable, but callers should surface degraded confidence.
- `AwaitingGnssReseed`: calibration is retained, but navigation output is intentionally unavailable until GNSS reseeds it.

Normal trip-end pauses should keep the same `SensorFusion` object and call `SensorFusion::end_trip()` before samples stop. This marks the next timestamp gap as expected stationary sleep. Unmarked long gaps are treated as unexpected in-trip data loss and public navigation waits for GNSS reseed. Source switches, replay changes, physical mount changes, and lost retained memory should create a fresh context. See [](runtime-state-and-persistence.md) for the full sleep/resume contract and covariance aging behavior.

## GNSS Events

`Update.gnss_event_mask` reports GNSS rejection and bypass events emitted while queued GNSS rows are fused at an IMU epoch. Position and velocity groups are gated independently with a deliberately loose default 25-sigma per-axis test, so only very large GNSS discontinuities are rejected by default. Public bits distinguish:

- position or velocity rejected;
- repeated consecutive rejection;
- bypass after a GNSS update gap greater than $3\,\mathrm{s}$;
- bypass after reported RMS accuracy improves to at most half the previous RMS.

Rejected groups are not fused. Consecutive-rejection bits are diagnostic events, not an automatic recovery update. See [](algorithms/runtime-ekf.md) for the update equations.

## Tuning Surface

Important public setters include:

- `set_ekf_noise(ProcessNoise)`;
- `set_mount_align_rw_var`;
- `set_r_car_vel` and `set_r_car_vel_yz`;
- `set_nhc_update_period_s`;
- `set_r_car_roll_prior`;
- `set_r_vehicle_speed` and `set_r_zero_vel`;
- roll, pitch, yaw and per-axis mounting initialization sigma setters;
- `set_gyro_correction_init_sigma_radps` and `set_accel_correction_init_sigma_mps2`;
- `set_gyro_correction_rw_var` and `set_accel_correction_rw_var`;
- `set_use_align_mount_covariance_on_seed`.

The facade also exposes diagnostics such as `align_debug`, anchor/reanchor debug values, and `analysis_*` hooks. Treat `analysis_*` methods as diagnostic controls rather than normal production API.

Important default values include:

| Setting | Default |
| --- | --- |
| lateral/vertical NHC variance | `0.5`, `0.5` |
| NHC update period | `0.1 s` |
| car-roll prior variance density | `0.1` |
| align covariance handoff on EKF seed | enabled |
| automatic mount seed sigma | align covariance when handoff is enabled |
| manual residual mount sigma | `0.5 deg` per axis |

## Minimal Example

```rust
use sensor_fusion::{
    Config, GnssSample, ImuSample, MountMode, SensorFusion,
    VehicleSpeedDirection, VehicleSpeedSample,
};

let mount_q = [1.0, 0.0, 0.0, 0.0]; // q_cs: x_c = R(q_cs) x_s
let mut fusion = SensorFusion::with_config(Config {
    mount_mode: MountMode::Manual(mount_q),
});

fusion.process_imu(ImuSample {
    t_s: 0.00,
    gyro_radps: [0.0, 0.0, 0.0],
    accel_mps2: [0.0, 0.0, -9.80665],
});

fusion.process_gnss(GnssSample {
    t_s: 0.01,
    lat_deg: 37.0,
    lon_deg: -122.0,
    height_m: 10.0,
    vel_ned_mps: [6.0, 0.0, 0.0],
    pos_std_m: [1.0, 1.0, 2.5],
    vel_std_mps: [0.1, 0.1, 0.2],
    heading_rad: Some(0.0),
});

fusion.process_vehicle_speed(VehicleSpeedSample {
    t_s: 0.02,
    speed_mps: 5.0,
    direction: VehicleSpeedDirection::Forward,
});

if let Some(q_cs) = fusion.mount_q_cs() {
    let _ = q_cs;
}
```

# API and construction

Use `SensorFusion` for timestamped sensor streams. It owns bounded buffering,
initialization, geodetic conversion and reporting around the same
`NavigationFilter` core used by direct interval callers. Both interfaces use
[the same frames, rotation direction and correction signs](algorithms/frames.md).
Public quantities use SI units except explicitly named latitude/longitude degree
fields.

## Entry points

| Entry point | Choose it when | Caller supplies |
| --- | --- | --- |
| `SensorFusion::with_config(config)` | The application will use automatic gravity/motion startup or known mounting and independent heading. | A validated construction profile and timestamped streams. |
| `SensorFusion::from_prior(config, state, prior, epoch_s)` | A complete initial distribution is already available. | The local nominal state, joint `Udu<21>` covariance and exact initial epoch. |
| `NavigationFilter::new(config, state, prior, epoch_s)` | The application already owns physical interval association and constraint applicability. | A `FilterConfig`, the same joint prior and one interval plus its observations per call. |

All three return a `Result`. `SensorFusion::new()` uses the built-in
recorded-data baseline and cannot replace installation-specific characterization.
See [](algorithms/initialization.md) before choosing a prior: a quaternion value
alone does not establish its uncertainty or its correlations with other states.

## Construction configuration

`Config` is hierarchical and immutable after creation. Build the complete profile
before starting the stream; the runtime has no tuning setters that silently
change its physical model mid-trip.

| Group | Meaning |
| --- | --- |
| `filter.noise` | IMU white intensity, correction/clock drift intensity and the two constraint intensities. |
| `filter.geometry` | Known fixed antenna and rear-axle lever components in car FRD. |
| `filter.gates` | Squared Mahalanobis limits for original physical observation blocks. |
| `filter.calibration` | Calibration means to estimate or deliberately hold fixed with retained uncertainty. |
| `filter.pseudo_measurement_stride` | Positive `NonZeroU16` count of consumed IMU intervals between vehicle-constraint opportunities; default 10. |
| `filter.covariance_stride` | Maximum prediction-only batch length in IMU intervals; default 5. Set to 1 for per-interval propagation. |
| `filter.max_interval_s` | Largest supported physical IMU interval. |
| `initialization` | Initial uncertainty, mounting/geometry/clock priors, stationary qualification and separate tilt/yaw readiness criteria. |
| `timing` | Fixed buffering latency for acquisition-time association. |
| `constraints` | Deployment applicability and sustained-turn qualification. |
| `health` | Reporting limits on uncertainty and GNSS freshness. |

The default IMU white and gyro-drift intensities are supported by quiet intervals
in the committed automotive recordings. Receiver uncertainty, installed geometry,
startup priors and motion-constraint error still need characterization for the
deployment. The [noise-profile report](development/recorded-noise-profile.md)
records the baseline measurements and their limits.

For direct interval callers, `NavigationFilter::covariance()` returns the most
recent committed `DenseCovariance`. Use `variances()` for marginal variances
or `to_covariance()` for the matrix. During a pending prediction batch the
committed covariance can precede the nominal epoch.

### Noise units and calibration policy

`SpectralDensity<N>` represents a **covariance intensity**, not an amplitude
noise density or a sample standard deviation. `MeasurementCovariance<N>`
represents covariance for one receiver solution. Their `diagonal` constructors
take intensities and variances respectively; `correlated` accepts a full matrix.
The constructors validate and factor those matrices.

| `NoiseModel` field | Coordinate order | Diagonal units |
| --- | --- | --- |
| `imu` | Specific force $s$ (3), angular rate $s$ (3) | m²/s³; rad²/s |
| `bias_clock` | Accelerometer correction (3), gyro correction (3), clock offset (1) | m²/s⁵; rad²/s³; s |
| `rear_axle` | Car-right and car-down velocity constraint | m²/s |
| `gyro_turn` | Car-forward and car-right angular-rate constraint | rad²/s |

The filter performs the [physical duration scaling](algorithms/navigation-filter.md#noise-and-rate-semantics).
Do not divide receiver covariance by fix rate or multiply the configured IMU
intensity by its sample rate. Data-sheet and Allan coefficients must first be
converted under the stated measurement and spectral convention.

Each `CalibrationPolicy` Boolean means **estimate this mean** when `true`.
When `false`, the parameter is *considered*: its mean is held, but its uncertainty,
physical sensitivity and cross-covariances remain. This applies to accelerometer
correction, gyro correction, mounting, time offset, antenna height and rear-axle
distance. A held mean is not an exact known parameter.

For predominantly planar road motion, supply a measured installation-height
prior and consider that height when online calibration is unsupported:

```rust
let mut config = sensor_fusion::Config::default();
config.initialization.antenna_height_m = measured_antenna_height_above_imu_m;
config.initialization.prior_std[19] = installation_height_sigma_m;
config.filter.calibration.antenna_height = false;
```

The height is the antenna's vertical offset above the IMU, not height above the
road. Both the mean and standard deviation need to describe the installation.
Holding the illustrative default of zero with 0.25 m uncertainty does not
characterize an unknown installation. This policy prevents unsupported height
corrections while preserving its uncertainty and cross-covariances; it does not
learn a new height. The [height study](development/height-learning-study.md)
explains the noisy angular-rate sensitivity and tested alternatives. Existing
production defaults and `CalibrationPolicy::estimate_all()` remain unchanged.

### Geometry and prior uncertainty

`filter.geometry.antenna_fixed_car.z` and
`filter.geometry.rear_fixed_car.x` must be zero. Antenna height and rear distance
are separate state variables; putting them in both locations would count the
same offset twice. Their signs are described in
[Geometry and time signs](algorithms/frames.md#geometry-and-time-signs).

Convenience `initialization.prior_std` follows the 21-coordinate block order.
Its position, velocity and **car-attitude** uncertainties are in NED; corrections
are in sensor axes and mounting uncertainty is in car axes. Initialization
transforms them into the core's ECEF sensor-attitude coordinates and retains the
induced correlations. A full covariance passed to `from_prior` already uses the
[core error ordering](algorithms/navigation-filter.md#state).

`gravity_residual_std_mps2` is a physical uncertainty for the selected stationary
window. It is separate from the stationarity acceptance threshold and from the
coarse-alignment completion limits.

## Frame and precision types

| Type or value | Meaning | Precision |
| --- | --- | --- |
| `Position<Ecef>` | Global IMU or antenna position | `f64` |
| `Vector3<Frame>` | A vector expressed in the named frame | `f32` by default |
| `Rotation<To, From>` | A normalized rotation mapping `From` into `To` | `f32` |
| Epochs, latitude/longitude and height at the input boundary | Global time and geodetic coordinates | `f64` |
| Local errors, Jacobians and covariance factors | The 21-coordinate uncertainty model | `f32` |

The frame names and geodetic helpers are in `navigation::geodetic`. Reusable vectors,
rotations, covariance factors and arithmetic come from `stack-algebra`.
`Vector3` exposes `.x`, `.y`, `.z`; fixed matrices support ordinary arithmetic
and compile-time block access. See [](algebra-migration.md) for the exact
algebra boundary and migration examples.

`q_es` stores nominal sensor-to-ECEF attitude, and `q_cs` stores nominal
sensor-to-car mounting. Car attitude is derived. Quaternions use scalar-first
Hamilton order. Raw sensor readings stay in calibrated sensor axes; additive
correction states are added inside the filter.

The default `std` feature selects standard target math through the same algebra
backend. A bare-metal caller disabling defaults must explicitly enable
`portable-math`; a build with neither feature is rejected. Actual instructions
and fallback behavior depend on the target. The
[embedded reference](development/embedded-performance.md) explains the supported
feature combinations and measurement limits.

### Migrating saved values and consumers

Update imports from the removed `navigation::math` module to
`navigation::geodetic`. The gravity orientation seed is now
`navigation::initialization::gravity_alignment`.

An old car-to-sensor mounting quaternion must be inverted to obtain `q_cs`.
A previously subtracted IMU bias must be negated to become an added correction.
Saved covariance needs the corresponding frame, sign and state-coordinate
transformations, including all cross terms. Renaming fields or rearranging
indices alone is insufficient.

Live mounting angles use sensor-to-car FRD. Historical reference CSVs retain
their published convention and use explicit dataset adapters. Raw recordings
keep their original axes. The iOS adapter migrates legacy inverse mounting into
distinct `QCS` keys; see [](mobile/ios.md).

Motion consumers also distinguish specific force from kinematic acceleration.
Corrected specific force in car axes is

$$
\hat{\mathbf f}_c
=\mathbf C_{\tilde c s}
 (\tilde{\mathbf f}_s+\hat{\mathbf b}_f).
$$

The local gravity-compensated presentation approximation adds the gravity vector
rotated from NED into car axes. Road-event longitudinal/vertical quantities use
kinematic acceleration; harsh-corner detection uses car-right specific force as
passenger side-load, including banking effects. These derived consumer values
do not add navigation measurements.

## Streaming inputs

| Input field | Meaning |
| --- | --- |
| `ImuSample.t_s` | End of the physical measured-mean interval, in continuous seconds. |
| `ImuSample.gyro_radps` | Interval-mean angular rate in calibrated sensor axes. |
| `ImuSample.accel_mps2` | Interval-mean specific force in sensor axes. |
| `GnssSample.t_s` | Receiver acquisition timestamp, before the estimated residual clock offset. |
| `GnssSample.lat_deg/lon_deg/height_m` | WGS84 latitude/longitude degrees and ellipsoidal height. |
| `GnssSample.vel_ned_mps` | Measured north/east/down velocity at the fix. |
| `GnssSample.velocity_mode` | Three measured velocity components, horizontal only, or no velocity likelihood. |
| `GnssSample.pos_std_m/vel_std_mps` | Per-fix **standard deviations** in those NED axes. |
| `GnssSample.velocity_covariance_ned` | Optional NED covariance overriding velocity standard deviations for the measured components. |
| `GnssSample.heading_rad` | Optional independent car heading for initialization. |

Each new IMU reading represents the mean over the preceding physical interval.
The facade does not average overlapping endpoint samples or add hidden input
filtering. Drivers and replay adapters must establish the actual aperture and
account for hardware filtering and axis calibration before supplying that input.

`process_imu` uses the configured motion applicability and sustained-turn
qualification. `process_imu_with_constraints` accepts explicit
`ConstraintValidity` for that interval, allowing vehicle status to disable
unsupported constraints. A small residual or large turn rate alone cannot prove
absence of bank, suspension motion or slip.

Supply applicability on every interval, including those between scheduled
constraint updates. An invalid interval clears that constraint family's elapsed
eligible duration. The default stride of 10 evaluates a valid constraint on every
tenth consumed interval; a stride of 1 uses the per-interval reference model.
Prediction and GNSS timing are unchanged. See
[Constraint cadence](algorithms/navigation-filter.md#constraint-cadence) for the
independent-noise scaling and the limits of the sparse approximation.

Input timestamps must increase within each sensor stream. GNSS and IMU may
arrive in different orders as long as acquisition epochs fit the configured
buffering window. The [streaming contract](runtime-state-and-persistence.md)
describes the output delay, buffer bounds and recovery behavior.

### Partial receiver velocity

| `VelocityMode` | Velocity likelihood |
| --- | --- |
| `ThreeDimensional` | North, east and down, converted to ECEF. |
| `Horizontal` | North and east only. Down is unobserved. |
| `Unavailable` | No velocity rows; the position observation remains available. |

Only measured components must be finite. Unknown components may be `NaN`.
A zero value with finite uncertainty means a measured zero and must not be used
as an unknown placeholder. Course computed from an accepted velocity is not an
independent observation and must not be supplied as `heading_rad`.

Position standard deviations must be finite and positive. For velocity, supply
either positive measured-component standard deviations or a valid symmetric
positive-semidefinite covariance of the measured components. In `Horizontal`
mode, only the north/east covariance submatrix is read; the unused down row and
column may contain `NaN` or zeros. Velocity uncertainty fields are unused in
`Unavailable` mode. The horizontal and three-dimensional gates are
`filter.gates.gnss_horizontal_velocity` and `filter.gates.gnss_velocity`.

Even in `Unavailable` mode, a genuinely measured raw horizontal speed may
qualify stationary startup without contributing a velocity likelihood. If speed
is unknown, leave its components `NaN`; unknown speed cannot establish rest.

### Receiver position/velocity correlation

The streaming `GnssSample` accepts position standard deviations and correlated
velocity covariance, but has no position/velocity cross-covariance field.
Use core `GnssObservation` with `MeasurementCovariance<6>` when that cross-block
must be retained. Its coordinate order matches the **selected** observations:

| Core `VelocityProjection` | Active covariance coordinates |
| --- | --- |
| `Ecef` | ECEF position, then ECEF velocity: six coordinates. |
| `HorizontalNed(q_ne)` | ECEF position, then north/east velocity: five coordinates. |
| `Unavailable` | ECEF position: three coordinates. |

The core's `velocity_e` is a finite ECEF carrier vector whenever velocity is
present; only its selected components enter the likelihood. Unused trailing
covariance rows carry no information. Construct a valid covariance container
with those rows zero when they are unused. The facade performs the appropriate
coordinate conversion for geodetic input.

## Handle updates and finish a stream

This complete adapter function shows error handling and the final buffer flush.
Its caller supplies the input events and a characterized `Config`; CSV, device
and network adapters remain outside the estimator. Preserve delivery order and
the per-stream timestamp rules described above.

```rust
use sensor_fusion::{
    Config, GnssSample, ImuSample, NavigationMotion, RuntimeError, SensorFusion,
};

pub enum Sample {
    Imu(ImuSample),
    Gnss(GnssSample),
}

pub fn replay(
    config: Config,
    samples: impl IntoIterator<Item = Sample>,
) -> Result<Option<NavigationMotion>, RuntimeError> {
    let mut fusion = SensorFusion::with_config(config)?;
    for sample in samples {
        let update = match sample {
            Sample::Imu(imu) => fusion.process_imu(imu),
            Sample::Gnss(gnss) => fusion.process_gnss(gnss),
        };
        if let Some(error) = update.error {
            return Err(error);
        }
        // A live consumer also checks update.navigation_usable and health().
    }
    if fusion.navigation().is_none() {
        return Ok(None);
    }
    let update = fusion.end_trip();
    if let Some(error) = update.error {
        return Err(error);
    }
    Ok(fusion.motion())
}
```

This adapter returns `None` if the recording never supplied enough information
to initialize. Once a state exists, `end_trip()` processes buffered supported
intervals; it does not force an extra constraint update for a final partial
cadence window, invent stationary measurements or reset covariance.
Calling `end_trip()` directly with pending input and no state can report
`RequiresInitialization`. Statistical rejection is reported in diagnostics
rather than as the same kind of error as invalid input.

`Some(motion)` means a state exists. It does not guarantee that navigation is
usable or that alignment is complete. A live application should also inspect
`Update.navigation_usable` and `health()` before using a result, and use its
reported epoch rather than the latest packet's arrival time.

## Core interval call

For callers that own the local prior and interval association, the call shape
is the following excerpt. `profile`, `state`, `prior`, `epoch_s`, input and
observations are supplied by that caller:

```rust
use sensor_fusion::navigation::{ImuInterval, NavigationFilter, Observations};

let mut filter = NavigationFilter::new(profile, state, prior, epoch_s)?;
let report = filter.step(
    ImuInterval { start_s, end_s, input },
    Observations { gnss, constraints },
)?;
```

An interval must begin exactly at `filter.epoch_s()`, have positive duration
within `max_interval_s`, and represent a new physical measured mean. GNSS must
lie inside that interval after subtracting the nominal time offset. One step
accepts at most one GNSS solution. Supplying the same mean as several independent
intervals would change its noise model.

`Observations.constraints` supplies per-interval applicability; it does not bypass
the configured stride. On nonscheduled intervals, constraint residuals and
Jacobians are not evaluated. When GNSS and scheduled constraints coincide,
their accepted blocks share one correction.

`Model.h` follows the 21-coordinate error ordering; `Model.d` refers to the same
six input-noise coordinates as prediction. The
[navigation reference](algorithms/navigation-filter.md) explains their shared
factor and why a physical block still uses scalar conditioning.

## Results

| Result | Use |
| --- | --- |
| `Update` | Lifecycle changes, navigation usability, latched mounting readiness, GNSS rejection events and an optional `RuntimeError`. |
| `motion()` → `Option<NavigationMotion>` | Actual output epoch, local position/velocity, car attitude, mounting and corrections, without covariance work. |
| `solution()` → `Option<NavigationSolution>` | The same nominal output plus the complete transformed covariance. |
| `alignment_readiness()` | Current, separate tilt and yaw readiness. |
| `health()` | Current reporting state, uncertainty and GNSS freshness. |
| `diagnostics()` | The latest interval report and physical-block editing results. |
| `navigation()` | Read-only access to the ECEF core. |

Both snapshot methods use the fixed initial NED reporting frame. The snapshot's
attitude-error block describes **derived car attitude**; the core's block
describes sensor attitude in ECEF. The complete transformation includes mounting
and cross-covariances, as shown in
[Derived car-attitude uncertainty](algorithms/frames.md#derived-car-attitude-uncertainty).

Use `motion()` at the rate needed by motion consumers and request `solution()`
when an uncertainty consumer needs it. Always use the returned epoch: buffering
means the newest received packet and the latest completed solution may represent
different times.

The public fields are defined in
[`fusion_types.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion_types.rs),
stream handling in
[`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs),
and physical configuration in
[`navigation/config.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/config.rs).
For lifetimes and recovery, continue with [](runtime-state-and-persistence.md).

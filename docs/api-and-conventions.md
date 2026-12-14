# API and construction

The runtime exposes a streaming facade and a physical-interval core. Both use
[the same frame and error conventions](algorithms/frames.md). Public quantities
use SI units except explicitly named latitude/longitude degree fields.

## Entry points

| Entry point | Caller supplies |
| --- | --- |
| `SensorFusion::from_prior(config, state, prior, epoch_s)` | A characterized profile, local nominal state, joint UDU prior and exact initial epoch. This is the primary embedded initialization path. |
| `SensorFusion::with_config(config)` | A profile for bounded streaming, gravity/motion acquisition and supplied-prior startup. Returns a validation result. |
| `NavigationFilter::new(config, state, prior, epoch_s)` | The same physical prior, with interval association and applicability already owned by the caller. |

`Config` is hierarchical and immutable after creation:

| Group | Meaning |
| --- | --- |
| `filter.noise` | IMU intensity, bias/clock drift intensity and the two constraint intensities. |
| `filter.geometry` | Known fixed antenna and rear-axle lever components. |
| `filter.gates` | Squared Mahalanobis limits for original physical observation blocks. |
| `filter.calibration` | Which calibration means are estimated or deliberately considered. |
| `filter.max_interval_s` | Largest qualified physical aperture. |
| `initialization` | Initial uncertainty, mounting/geometry/clock priors, stationary qualification and coarse-alignment criteria. |
| `timing` | Fixed stream-buffering latency. |
| `constraints` | Deployment applicability and qualified turn-rate selection. |
| `health` | Reporting limits on uncertainty and GNSS freshness. |

`Config::default()` and `SensorFusion::new()` provide an explicitly illustrative
profile. They are not an IMU/receiver characterization. Production callers
supply their measured intensities, installation geometry, startup uncertainty
and applicability assumptions. The filter does not hide tuning multipliers in
measurement modules or change parameters through mutable runtime setters.

Convenience-bootstrap `initialization.prior_std` supplies position, velocity and
car-attitude uncertainty in NED, corrections in sensor axes and mounting in car
axes. The bootstrap maps it into the ECEF sensor-attitude state and retains
induced correlations. A full `from_prior` covariance already uses the core's
21-coordinate convention. `gravity_residual_std_mps2` is a declared physical
uncertainty, separate from the stationary acceptance threshold.

## Frame and precision types

`Position<Ecef>` keeps global coordinates in `f64`. `Vector3<Ecef>`,
`Vector3<Sensor>` and `Rotation<To, From>` carry expression/rotation frames.
Velocity, quaternion storage, corrections, lengths, delay, error matrices and
covariance factors use `f32`. Absolute input and output epochs use `f64`.

These types come from the optional robotics API of `stack-algebra`; the local
geodetic module supplies the application frame names and re-exports them. IMU and
lever-arm values expose named `.x/.y/.z` components. Fixed matrices and vectors
support ordinary arithmetic and compile-time coordinate/block access. See
[](algebra-migration.md) for examples and consumer migration.

The public mounting quaternion is `q_cs`: sensor to car. The propagated
quaternion is `q_es`: sensor to ECEF. Car attitude is derived. The additive
accelerometer and gyro correction states are added to calibrated raw readings.

### Migrating saved values and consumers

A previous car-to-sensor mounting quaternion must be conjugated to obtain
`q_cs`. A previously subtracted IMU bias must be negated to obtain the added
correction. Saved covariance also needs the corresponding frame, sign and
state-coordinate transformations, retaining its cross terms; renaming fields
or reordering indices alone is insufficient.

Live mounting angles use sensor-to-car FRD. Historical reference CSV mounting
angles retain their published convention and are converted by explicit dataset
adapters. Raw sensor recordings keep their original axes. The mobile app
migrates legacy inverse mounting values into distinct `QCS` storage keys;
see [](mobile/ios.md).

Motion consumers distinguish specific force from kinematic acceleration. In
car axes, corrected specific force is $f_c=C_{cs}(\widetilde f_s+b_f)$.
The local gravity-compensated presentation approximation is
$a_c=f_c+C_{cn}[0,0,g]^T$. Longitudinal and vertical road-motion quantities use
kinematic acceleration. Harsh-corner detection uses car-right specific force
as passenger side-load, retaining banking effects. These consumer quantities
do not introduce additional navigation measurements.

## Streaming inputs

| Input field | Meaning |
| --- | --- |
| `ImuSample.t_s` | End of the physical measured-mean aperture, in continuous seconds. |
| `ImuSample.gyro_radps` | Interval-mean angular rate in fixed-calibrated sensor axes. |
| `ImuSample.accel_mps2` | Interval-mean specific force in sensor axes. |
| `GnssSample.t_s` | Receiver acquisition timestamp before the estimated residual clock offset. |
| `GnssSample.lat_deg/lon_deg/height_m` | WGS84 latitude/longitude degrees and ellipsoidal height. |
| `GnssSample.vel_ned_mps` | Velocity in local north, east, down axes at the fix. |
| `GnssSample.velocity_mode` | Three measured velocity components, horizontal components only, or no velocity observation. |
| `GnssSample.pos_std_m/vel_std_mps` | Per-fix standard deviations in those same NED axes. |
| `GnssSample.velocity_covariance_ned` | Optional full NED velocity covariance; when supplied, it overrides `vel_std_mps` and preserves correlations between measured velocity components. |
| `GnssSample.heading_rad` | Optional independent heading for initialization. A course derived from the same accepted velocity is not another observation. |

The facade treats each new IMU reading as the mean of its preceding physical
interval. It does not average overlapping endpoint samples or introduce hidden
input filtering. Drivers and replay adapters must establish the actual sensor
aperture and account for hardware filtering before making that claim.

`process_imu_with_constraints` accepts explicit `ConstraintValidity` for the
aperture. `process_imu` uses the construction profile's applicability assumption
and minimum-turn criterion. A turn-rate threshold alone cannot establish absence
of bank, suspension motion or slip.

### Partial receiver velocity

| `VelocityMode` | Velocity likelihood |
| --- | --- |
| `ThreeDimensional` | North, east and down velocity, converted to ECEF. |
| `Horizontal` | North and east velocity only. Down velocity is unobserved. |
| `Unavailable` | No velocity rows; the position observation remains available. |

An unavailable component is omitted from the likelihood. Assigning it a zero
value with a finite variance would create information that the receiver did not
provide. The two-dimensional horizontal block uses
`filter.gates.gnss_horizontal_velocity`; the three-dimensional block uses
`filter.gates.gnss_velocity`.

The facade accepts NED position standard deviations and either velocity standard
deviations or `velocity_covariance_ned`. A supplied covariance must be a valid
symmetric three-by-three matrix. For horizontal velocity, its north/east
marginal is used; zero padding of the unobserved down row and column is allowed.
Velocity uncertainty fields are unused in `Unavailable` mode.
Only measured velocity components must be finite for the receiver likelihood;
unavailable components may be marked as unknown by the facade caller. Unknown
horizontal speed cannot qualify the convenience bootstrap as stationary.
`Unavailable` may retain a genuinely measured raw horizontal speed for that
qualification even when no velocity covariance is available. Unknown raw speed
must be `NaN`; zero is a meaningful measured value, not an unknown marker.

To retain receiver position/velocity cross-covariance, use the core
`GnssObservation` and `MeasurementCovariance<6>`. Its covariance coordinates
match the **selected** observation rows:

| Core `VelocityProjection` | Active covariance coordinates |
| --- | --- |
| `Ecef` | ECEF position followed by ECEF velocity: six coordinates. |
| `HorizontalNed(q_ne)` | ECEF position followed by north/east velocity: five coordinates. |
| `Unavailable` | ECEF position: three coordinates. |

Unused trailing covariance rows carry no information. The core's `velocity_e`
is a finite ECEF carrier vector; only its selected components enter the
likelihood. The facade handles this conversion and omission for geodetic inputs.

## Core interval call

```rust
// profile, state, prior and epoch come from the caller's characterization
// and initialization. All construction/step errors are explicit Results.
let mut filter = NavigationFilter::new(profile, state, prior, epoch)?;
let report = filter.step(
    ImuInterval { start_s, end_s, input },
    Observations { gnss, constraints },
)?;
```

The interval must start at the current filter epoch and have positive supported
duration. GNSS must associate with that interval after subtracting the nominal
time offset. `Model.h` always uses the documented error ordering; `Model.d`
refers to the shared six-dimensional input primitive.

`SpectralDensity<N>` and `MeasurementCovariance<N>` are distinct types. Their
constructors validate covariance inputs. Neither type silently converts a
sensor density, receiver accuracy or Allan coefficient from unspecified units.

## Results

`Update` reports lifecycle, navigation usability, mounting readiness,
`mount_q_cs`, GNSS rejection events and an optional `RuntimeError`. A rejected
physical likelihood is visible in block diagnostics; it is not a reason to
silently replace the nominal state or reset its uncertainty.

`motion()` computes a `NavigationMotion` containing the actual epoch, local
position and velocity, car attitude, mounting and IMU corrections. It performs
no covariance work and is the appropriate snapshot for high-rate motion
consumers. `solution()` adds the complete covariance in a `NavigationSolution`.
Both use the fixed initial NED reporting frame. Request a full solution only at
the rate needed by uncertainty consumers.
The snapshot's attitude-error block describes that derived **car** attitude:
$\psi_{nc}=C_{ne}\psi_e-C_{nc}\psi_c$. Its covariance transformation includes
the mounting block and every cross-covariance. The core's attitude-error block
continues to describe sensor attitude in ECEF.
`navigation()` exposes read-only access to the ECEF core. The filter itself does
not reanchor when displacement grows.

`from_prior` imposes no stationary-motion assumption. Automatic startup obtains
sensor tilt from qualified stationary gravity, then sensor yaw from matched IMU
and GNSS velocity changes. Moving rear-point velocity determines mounting yaw
under the configured initial forward/reverse assumption, with its shared noise
retained. A known mounting and independent `GnssSample.heading_rad` or
`initialization.heading_prior_rad` can instead start from a local prior while
stationary. Course at rest never supplies heading. See
[](algorithms/initialization.md) and [](runtime-state-and-persistence.md).

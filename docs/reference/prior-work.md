# Prior Work And Technical Comparisons

The following projects and papers target different sensor suites, platforms,
and operating domains. They are included for formulation comparison.

## Reference Formulation

`sensor_fusion` is a ground-vehicle IMU/GNSS filter written for reusable Rust
and embedded/mobile targets. The runtime state uses vehicle attitude $q_{nv}$,
local velocity/position, raw-body IMU biases, and a physical vehicle-to-body
mount quaternion $q_{bv}$. Automatic mount mode uses a reduced align estimator
before EKF initialization; after that, the runtime EKF owns propagation, GNSS
updates, NHC, optional vehicle-speed observations, a flat-road vehicle-roll
prior, diagnostics, and sleep/reseed behavior.

The current measurement set is raw IMU plus GNSS, with optional vehicle speed.
Magnetometer heading, wheel odometry, OBD, RTK, cameras, and vehicle-bus signals
are outside the current formulation.

## Summary Table

| Resource | Domain | Relevant overlap | Main formulation difference | Relevant section |
| --- | --- | --- | --- | --- |
| [Wahlstrom 2017, Chapter 6](https://www.diva-portal.org/smash/get/diva2:1159484/FULLTEXT02.pdf) | smartphone automotive telematics | phone-to-vehicle alignment using GNSS-aided INS, NHC, and roll pseudo-observation | single augmented EKF with smartphone attitude and phone-to-vehicle Euler states; uses GNSS position, speed, and course plus an MPF-style yaw initialization | roll observability, NHC, and why a roll pseudo-observation appears |
| [fedorbaklanov/open-aided-navigation](https://github.com/fedorbaklanov/open-aided-navigation) | educational MATLAB aided navigation demos | loosely coupled automotive INS/GNSS with mounting alignment and NHC | ECEF nominal state, sensor scale-factor states, direct NHC Jacobian columns for mount alignment, MATLAB clarity over embedded packaging | scalar update algebra, NHC gating, ECEF loose coupling |
| [PX4 EKF2](https://github.com/PX4/PX4-Autopilot/tree/main/src/modules/ekf2) | production aerial robotics autopilot | error-state EKF, generated Jacobians, aid-source health, resets, embedded constraints | no phone/vehicle mount state or ground-vehicle NHC; much richer aerial sensor suite with magnetometer, barometer, range, optical flow, airspeed, wind, and terrain states | generated-model workflow, estimator health, reset/fault design |
| [ACEINNA OpenIMU](https://www.aceinna.com/openimu) | open embedded IMU hardware/software platform | EKF/AHRS/INS implementation context and embedded navigation stack | hardware/toolchain-centered platform; typical measurement model uses accelerometer/magnetometer/GPS-derived attitude references rather than estimating arbitrary phone-to-vehicle mount | embedded IMU platform architecture and general EKF background |

## Wahlstrom 2017 Smartphone Telematics

Johan Wahlstrom's thesis, especially Chapter 6, is the closest prior formulation
to this repository's mount-estimation work. It frames smartphone automotive
navigation as a GNSS-aided INS where the smartphone IMU orientation relative to
the vehicle is unknown. The chapter augments the navigation state with the
smartphone-to-vehicle orientation and introduces pseudo-observations for:

- vehicle-frame lateral and vertical velocity, i.e. NHC;
- vehicle roll being close to zero.

The chapter states the roll issue explicitly: with GNSS measurements and NHC
alone, the initial smartphone-to-vehicle roll angle does not sufficiently affect
the error estimates, so a roll pseudo-observation is introduced to reduce the
initial roll ambiguity. This is consistent with the bank/mount-roll ambiguity
described in [](../algorithms/observability.md).

Differences:

- **State representation.** Chapter 6 uses a navigation state
  containing smartphone position, smartphone velocity, smartphone Euler attitude,
  and smartphone-to-vehicle Euler angles. This implementation uses vehicle attitude
  $q_{nv}$ as the runtime attitude and a physical mount quaternion $q_{bv}$ as a
  residual calibration state.
- **Measurement set.** Chapter 6 models GNSS position, horizontal speed, and
  planar course. This implementation consumes GNSS position and full NED
  velocity, with optional vehicle-speed observations.
- **Initialization.** Chapter 6 initializes position/velocity from
  GNSS, tilt from accelerometer data, vehicle yaw from GNSS course, and
  smartphone yaw through a marginalized particle filter. This implementation uses a
  reduced `align` estimator in automatic mount mode, with an initial specific-force tilt hypothesis,
  horizontal-acceleration yaw, and turn-gyro roll/pitch cues.
- **Roll pseudo-observation.** The chapter's roll pseudo-observation is part of
  the proposed augmented EKF model. This implementation exposes the analogous
  flat-road assumption as a configurable vehicle-roll prior, enabled by default
  and not bank-safe.
- **Update scheduling.** The chapter presents dense EKF updates at the
  smartphone IMU/GNSS rates used in the study. This implementation uses scalar and
  sequential-batch updates, decimated NHC by default, and variance-density
  scaling so update strength is less sample-rate dependent.

The roll pseudo-observation is an assumption about the road/vehicle roll
channel. It should not be interpreted as bank-safe mount-roll observability from
IMU/GNSS and NHC alone.

## Open Aided Navigation

The comparison is pinned to
[Open Aided Navigation commit `0d33f229a0abbefeee084cc4306bdc3a47d5862f`](https://github.com/fedorbaklanov/open-aided-navigation/tree/0d33f229a0abbefeee084cc4306bdc3a47d5862f),
including its automotive
[`InsGnssFilterLoose` documentation, revision 0.3](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf).
That reference defines frame notation, true-minus-nominal errors, inertial
mechanization, and NHC in Sections 2.1–2.7, with the augmented filter in
Section 3. The notation in this repository follows those definitions with
the explicit state-coordinate differences below.

### Frames, Rotations, And Sensor Errors

| Quantity | Open Aided Navigation | This implementation |
| --- | --- | --- |
| Sensor and car frames | `s`, `c` | `b`, `v`; the same physical sensor and forward-right-down vehicle axes |
| Rotation direction | $C_{ab}$ maps $b$ into $a$ | same |
| Quaternion algebra | scalar first, Hamilton product | same |
| Navigation state frame | ECEF `e` | anchored local NED `n` |
| Nominal attitude | sensor-to-ECEF $q_{es}$ | vehicle-to-NED $q_{nv}$ |
| Nominal mount | sensor-to-car $q_{cs}$ | vehicle-to-sensor $q_{bv}=q_{cs}^{-1}$ |
| Additive state error | true minus nominal | same |
| Attitude perturbation | left, expressed in ECEF | right, expressed in vehicle axes |
| Mount perturbation | left, expressed in car axes | left in raw sensor axes for EKF; right in vehicle axes for align |
| IMU offset convention | added to scaled measurements | estimated sensor bias subtracted from measurements |
| Scale-factor states | accelerometer and gyro, initialized to one | absent |

The quaternion product and DCM agree with the reference's
[`lib_quatMult.m`](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/lib/nav/lib_quatMult.m)
and [`lib_quatToDcm.m`](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/lib/nav/lib_quatToDcm.m).
The reference's [compensation and state correction](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/InsGnssFilterLoose.m)
establish its offset signs and injection sides. With unit scale factors, its
accelerometer correction offset is $b_f=-b_a$ and gyro correction offset is
$b_\omega=-b_g$ in this API. See [](../algorithms/frames.md) for the
quaternion and first-order error transformations. Rotation-vector variances
must not be interpreted as Euler-angle variances without the appropriate
Jacobian.

### State Layout

The reference's
[`StateMapInsGnssLoose`](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/StateMapInsGnssLoose.m)
and [`ErrorStateMapInsGnssLoose`](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/ErrorStateMapInsGnssLoose.m)
define the ordering:

| State | Open Aided Navigation | This implementation |
| --- | --- | --- |
| Nominal | $[p_e,v_e,q_{es},b_f,b_\omega,s_f,s_\omega,q_{cs}]$, 26 entries | $[q_{nv},v_n,p_n,b_g,b_a,q_{bv}]$, 20 entries |
| Error | $[\delta p_e,\delta v_e,\psi_{e\tilde e},\delta b_f,\delta b_\omega,\delta s_f,\delta s_\omega,\psi_{c\tilde c}]$, 24 entries | $[\delta\theta_v,\delta v_n,\delta p_n,\delta b_g,\delta b_a,\delta\psi_{bv}]$, 18 entries |

The reference stores sensor attitude and sensor-to-car mount. This runtime
stores vehicle attitude and inverse mount. A change of coordinates therefore
mixes attitude and mount errors; it requires the corresponding covariance
transformation, not a relabeling of state indices.

### Equivalent Velocity Constraint

The reference predicts car-frame velocity as:

$$
v_c=C_{cs}C_{es}^{T}v_e.
$$

Using this runtime's physical state definitions,

$$
C_{cs}=C_{vb},\qquad
C_{es}=C_{en}C_{nv}C_{vb},\qquad
v_e=C_{en}v_n,
$$

gives the same physical velocity:

$$
v_c=C_{nv}^{T}v_n=v_v.
$$

Both formulations constrain its lateral and vertical components. In the
reference coordinates, NHC has direct attitude and mount Jacobian columns.
In this runtime's vehicle-state coordinates, the instantaneous NHC rows have
attitude and velocity columns and zero direct mount columns; mount corrections
arrive through covariance established by propagation. The different Jacobian
structure follows from the different state parameterization. Neither removes
the physical road-bank/mount-roll ambiguity by itself.

Align's turn-gyro constraint is a separate angular-rate observation used
before navigation initialization; it is not the reference's velocity NHC.

### Updates And Initialization

The reference uses GNSS position and car-frame velocity NHC. Its
[scalar Joseph update](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/lib/lib_kfUpdateJoseph.m)
accumulates corrections using $r_i-H_i\delta x$, as does this runtime's
sequential batch update. Both scale selected observation variances by
elapsed update time.

The reference initializes mount from configured sensor-to-car Euler angles
and estimates scale factors along with sensor offsets. This implementation
accepts a manual mount or runs reduced automatic alignment, then estimates
raw-body sensor biases and residual mount without scale-factor states.
Its GNSS observations include velocity as well as position.

The reference gates velocity NHC using angular-rate magnitude and
accelerometer-norm deviation. Runtime velocity-NHC gates in this repository
serve a similar model-validity role, with their own scheduling and parameters.
Those gates do not define this repository's gravity seed or coarse turn-gyro
measurement. The optional flat-road vehicle-roll prior is also a separate
observation, absent from the reference automotive demo.

## PX4 EKF2

[PX4 EKF2](https://github.com/PX4/PX4-Autopilot/tree/main/src/modules/ekf2) is
a production flight-control estimator. It is not a ground-vehicle phone-mount
estimator, but it is relevant for error-state EKF structure, generated algebra,
aid-source status, resets, fault handling, and embedded constraints.

Notable comparison points:

- **Generated algebra.** PX4's EKF2 includes generated state and covariance
  algebra under its `EKF/python/ekf_derivation` path and calls generated
  prediction/observation helpers from C++. This implementation uses SymPy to emit
  Rust fragments under `sensor_fusion/src/ekf/generated/`, with hand-written
  wrappers and runtime policy around them.
- **State size and purpose.** PX4's generated tangent state includes attitude,
  velocity, position, gyro bias, accelerometer bias, magnetic earth/body states,
  wind, and terrain. This implementation's runtime tangent state is smaller and
  ground-vehicle specific: attitude, velocity, position, raw-body IMU biases,
  and residual mount.
- **Aiding architecture.** PX4 has a broad aid-source matrix: GNSS, barometer,
  range finder, optical flow, external vision, magnetometer, airspeed, drag,
  wind, and terrain. This implementation keeps the primary runtime to
  IMU/GNSS/vehicle constraints and puts road-event analysis in a separate crate.
- **Health and resets.** PX4's estimator architecture has extensive innovation
  checks, reset status, aid-source status, delayed fusion horizons, output
  prediction, and multi-IMU/multi-magnetometer failover. This implementation has a
  simpler public `FusionState` lifecycle plus GNSS gates and sleep/reseed
  behavior, aimed at app and embedded callers rather than flight control.
- **Mount model.** PX4 EKF2 does not estimate an arbitrary phone-to-vehicle
  mount. Sensor extrinsics are configuration/calibration inputs, not the central
  observable state.

PX4 EKF2 is relevant for production estimator architecture and generated-code
workflows. It is not a direct comparison for ground-vehicle NHC or smartphone
mount-roll observability.

## ACEINNA OpenIMU

[OpenIMU](https://www.aceinna.com/openimu) is an open embedded IMU platform.
Its VG/AHRS/INS algorithms use standard inertial navigation components:
accelerometers level roll/pitch, magnetometers or GPS-derived heading constrain
yaw, and GPS position/velocity correct INS drift.

OpenIMU has a different scope:

- **Platform versus library.** OpenIMU is tied to calibrated ACEINNA IMU
  hardware, firmware deployment, a VS Code extension, drivers, and Navigation
  Studio tooling. This implementation is a Rust software workspace with web/iOS
  replay tools and no required hardware vendor.
- **Heading sources.** OpenIMU includes magnetometer and GPS heading source
  selection. This implementation avoids magnetometer reliance
  for vehicle mount estimation because phone magnetometers are often disturbed
  in vehicles.
- **Attitude measurement model.** OpenIMU's educational measurement model
  derives roll/pitch from accelerometer leveling and heading from magnetometer
  or GPS course. This implementation uses those ideas in the reduced align
  estimator, but the runtime EKF estimates a vehicle-frame navigation state and
  residual mount rather than treating attitude measurements as direct Euler
  observations.
- **Embedded emphasis.** OpenIMU documents embedded sampling, packets, drivers,
  and deployment. The repo's embedded notes are currently budget evidence for
  `sensor_fusion` and `road_events`, not a complete firmware distribution.

OpenIMU is a general INS/AHRS and embedded IMU platform reference. It is less
directly comparable to the phone/device-to-vehicle mount observability problem.

## Reading These Sources Against This Codebase

When comparing formulations, avoid matching only by the words "NHC" or "EKF".
The important questions are:

- Is the attitude state the sensor attitude, vehicle attitude, or both?
- Is the mount an estimated state, a configured extrinsic, or an initialization
  product?
- Does an NHC row depend directly on mount in that state coordinate choice, or
  only through propagated covariance?
- Is roll constrained by data, by a flat-road prior, by a vehicle model, or by
  an external sensor?
- Is the method an attitude-only AHRS, or does it estimate navigation velocity,
  position, accelerometer bias, and mount inside one aided navigation state?
- Are GNSS measurements position/velocity, speed/course, raw pseudorange, or
  something else?
- Are Jacobians hand-written, generated, or numerically approximated?
- Are update variances treated as per-sample values or density-like values
  scaled by update interval?

These distinctions explain why two filters can look similar on paper while
behaving differently in roll ambiguity, banked turns, GNSS outages, or embedded
compute budgets.

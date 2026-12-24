(frames-and-error-conventions)=
# Frames and notation

The filter propagates the IMU in Earth-fixed coordinates. Vehicle constraints
use car coordinates, and applications usually read local north, east and down
outputs. Keeping those three roles separate prevents a mounting rotation from
being mistaken for a navigation attitude.

This page defines the notation used throughout the site and in the
{download}`mathematical formulation <../navigation-filter-formulation.pdf>`.
The Rust names omit mathematical accents: for example, the stored `q_es` is the
nominal sensor attitude $\breve{\mathbf q}_{\tilde e s}$.

## Coordinate frames

| Symbol | Frame | Role |
| --- | --- | --- |
| $i$ | Quasi-inertial, centred at the Earth | Defines inertial angular rate. |
| $e$ | Earth-centred, Earth-fixed (ECEF) | Stores IMU position, velocity and sensor attitude. |
| $n$ | Local north, east, down (NED) | Expresses receiver input and local output. |
| $s$ | Orthogonal IMU sensor axes after fixed calibration | Expresses measured specific force, angular rate and additive corrections. |
| $c$ | Car forward, right, down (FRD) | Expresses mounting errors, installed geometry and vehicle constraints. |

The three axes in each frame form a right-handed system. Positive car $x$ is
forward, positive $y$ is right and positive $z$ is down. Positive NED heading
runs from north toward east. Latitude and longitude use WGS84 and height is
ellipsoidal height.

The receiver's NED frame is evaluated at each fix. The output NED frame is
fixed at initialization. Both use the symbol $n$ because they have the same
north/east/down definition, but their origins and orientations must be chosen
for the operation being performed. The ECEF filter itself does not reanchor.

## Read a rotation from right to left

$\mathbf C_{ab}$ maps coordinates **from $b$ to $a$**:

$$
\mathbf a^a=\mathbf C_{ab}\mathbf a^b,
\qquad
\mathbf C_{ac}=\mathbf C_{ab}\mathbf C_{bc},
\qquad
\mathbf C_{ba}=\mathbf C_{ab}^{\mathsf T}.
$$

The adjacent frame labels cancel in a valid composition. For example,
$\mathbf C_{ne}\mathbf C_{es}$ maps sensor coordinates through ECEF into NED.
`Rotation<To, From>` encodes the same direction in Rust: `Rotation<Car, Sensor>`
maps a `Vector3<Sensor>` into a `Vector3<Car>`.

```{figure} ../_static/diagrams/navigation-frames.svg
:target: ../_static/diagrams/navigation-frames.svg
:alt: Sensor coordinates map directly to ECEF through sensor attitude, or through the sensor-to-car mounting and the derived car attitude. A fixed ECEF-to-NED rotation produces local output.
:class: framed

Sensor attitude and mounting are stored. Car attitude and local reporting
rotations are derived. Each arrow maps coordinates in its direction.
```

The corresponding quaternion is $\breve{\mathbf q}_{ab}$. It is a scalar-first
Hamilton quaternion $[q_0,q_1,q_2,q_3]$, with

$$
\mathbf C(\breve{\mathbf q}_1*\breve{\mathbf q}_2)
=\mathbf C(\breve{\mathbf q}_1)\mathbf C(\breve{\mathbf q}_2).
$$

A quaternion and its negative describe the same rotation. Compare rotations
through their relative angle, rather than by subtracting their four components.
`Rotation` normalizes finite, nonzero quaternion input. Euler angles are derived
outputs using $R_z(\psi)R_y(\theta)R_x(\phi)$; they are not the stored rotation
or uncertainty coordinates.

(sensor-attitude-and-mounting)=
## True, nominal and measured quantities

Bold lowercase letters denote vectors and bold uppercase letters denote matrices.
The mathematical paper distinguishes propagated values from estimated calibration:

| Notation | Meaning | Example in the implementation |
| --- | --- | --- |
| $\mathbf x^e,\mathbf v^e$ | True IMU position and velocity | Unknown physical quantities. |
| $\tilde{\mathbf x}^e,\tilde{\mathbf v}^e$ | Propagated nominal position and velocity | `NominalState.x_e`, `v_e`. |
| $\mathbf C_{\tilde e s}$ | Nominal sensor-to-ECEF attitude | `NominalState.q_es`. |
| $\mathbf C_{\tilde c s}$ | Nominal sensor-to-car mounting | `NominalState.q_cs`. |
| $\tilde{\mathbf f}_s,\tilde{\boldsymbol\omega}_{is}$ | Fixed-calibrated measured IMU input | `ImuInput.specific_force`, `angular_rate`. |
| $\hat{\mathbf b}_f,\hat{\mathbf b}_\omega$ | Estimated additive IMU corrections | `NominalState.b_f`, `b_omega`. |
| $\hat\tau,\hat h_A,\hat\ell_R$ | Estimated clock offset and installed lengths | `delay_s`, `height_m`, `rear_distance_m`. |
| $\Delta\mathbf y$ | Measured value minus its prediction | An observation residual. |

For rotations, the tilde in the destination frame distinguishes the computed
frame from the true one. The nominal car attitude is therefore

$$
\mathbf C_{\tilde e\tilde c}
=\mathbf C_{\tilde e s}\mathbf C_{\tilde c s}^{\mathsf T}.
$$

The angular rate $\boldsymbol\omega_{ab}$ means the rate of frame $b$ relative
to $a$, expressed in $b$ unless a superscript specifies another frame.
$\tilde{\boldsymbol\omega}_{is}$ is the IMU's measured inertial rate in sensor axes;
$\boldsymbol\omega_{ec}^{c}$ is the car's Earth-relative rate in car axes.
Earth rate $\boldsymbol\omega_{ie}$ is expressed in ECEF.

## Add corrections to the measured IMU channels

The bias states are **corrections added to the readings**:

$$
\hat{\mathbf f}_s=\tilde{\mathbf f}_s+\hat{\mathbf b}_f,
\qquad
\hat{\boldsymbol\omega}_{is}
=\tilde{\boldsymbol\omega}_{is}+\hat{\mathbf b}_\omega.
$$

For example, a gyro that reports an extra $+0.01\ \mathrm{rad/s}$ requires
an additive correction near $-0.01\ \mathrm{rad/s}$ on that axis. A saved
conventional bias that was subtracted from readings must be negated when
converted to this convention.

An accelerometer measures specific force. At rest it points upward, opposite
gravity. A level sensor aligned with car FRD therefore reads approximately
$[0,0,-g]^{\mathsf T}$, before sensor errors. It does not read a kinematic
acceleration of $[0,0,+g]^{\mathsf T}$.

Fixed scale, axis and supported temperature calibration belong in the input
adapter. The core receives those calibrated sensor-axis readings and estimates
the remaining additive corrections. Do not pre-rotate the samples using the
estimated mounting: the filter owns that rotation and its uncertainty.

## Error coordinates and correction signs

For additive quantities the error is true minus nominal:

$$
\delta\mathbf x^e=\mathbf x^e-\tilde{\mathbf x}^e,
\qquad
\delta\mathbf b_f=\mathbf b_f-\hat{\mathbf b}_f.
$$

Both rotation errors multiply on the left, in their destination axes:

$$
\mathbf C_{es}
=\operatorname{Exp}([\boldsymbol\psi_{e\tilde e}\times])
\mathbf C_{\tilde e s},
$$

$$
\mathbf C_{cs}
=\operatorname{Exp}([\boldsymbol\psi_{c\tilde c}\times])
\mathbf C_{\tilde c s}.
$$

Here $[\mathbf a\times]\mathbf b=\mathbf a\times\mathbf b$.
The three components of $\boldsymbol\psi_{e\tilde e}$ are in ECEF; the
components of $\boldsymbol\psi_{c\tilde c}$ are in car FRD. Each is a small
rotation vector with three independent coordinates, even though its nominal
quaternion has four stored components. This explains the filter's
[23 nominal scalars and 21 error coordinates](navigation-filter.md#state).

A correction adds to position, velocity and calibration means and left-multiplies
both quaternions. The covariance is then transformed into the corrected local
rotation coordinates. Mounting tilt refers to the first two car-frame rotation
error coordinates. It does not mean that Euler yaw must stay fixed during a
tilt correction.

## Derived car-attitude uncertainty

For a fixed local reporting frame, nominal car attitude is
$\mathbf C_{n\tilde c}=\mathbf C_{ne}\mathbf C_{\tilde e\tilde c}$.
Its first-order left error is

$$
\boldsymbol\psi_{c,n}
=\mathbf C_{ne}\boldsymbol\psi_{e\tilde e}
-\mathbf C_{n\tilde c}\boldsymbol\psi_{c\tilde c}.
$$

$\boldsymbol\psi_{c,n}$ names the derived car-attitude error expressed in NED;
it is not another state. Its covariance includes sensor attitude, mounting and
their cross-covariances. The sensor-attitude diagonal alone therefore cannot
be used as the car-attitude uncertainty shown to an application.

(position-time-and-geometry)=
## Geometry and time signs

Position and velocity states refer to the IMU origin. GNSS observes the antenna;
the velocity constraint applies at a rear-axle reference point. In car axes,

$$
\mathbf r_A^c=\mathbf r_{A0}^c-\hat h_A\mathbf e_3,
\qquad
\mathbf r_R^c=\mathbf r_{R0}^c-\hat\ell_R\mathbf e_1.
$$

Positive antenna height is upward and positive rear distance is rearward.
The fixed antenna vector has zero $z$ component and the fixed rear vector has
zero $x$ component because the two state variables supply those components.
A known rear-axle vertical offset belongs in `rear_fixed_car.z`.

Positive clock offset means that physical GNSS acquisition precedes its reported
timestamp on the IMU time scale:

$$
t_m=t_g-\hat\tau.
$$

The reported timestamp determines interval association; the offset changes the
GNSS observation model. Packet delivery latency is separate. Input epochs are
continuous seconds, not civil time with leap discontinuities. Angles use radians except explicitly named
degree fields such as `lat_deg` and `lon_deg`.

For input types and conversion boundaries, continue with
[](../api-and-conventions.md). The implementation owns these conventions in
[`state.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/state.rs),
[`geodetic.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/geodetic.rs)
and the [measurement modules](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/sensor_fusion/src/navigation/measurement).

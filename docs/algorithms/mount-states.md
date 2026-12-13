# Mount States And Sensor Attitude

The runtime stores sensor attitude and sensor-to-car mounting separately,
using Open Aided Navigation's $s,c,n$ frames and left error coordinates.
See [](frames.md) for conventions and [](runtime-ekf.md) for the complete model.

## Physical State

The IMU measures in sensor axes $s$. The mounting rotation transforms those
coordinates into the forward-right-down car axes $c$:

$$
x^c=C_{cs}x^s.
$$

Sensor attitude maps sensor coordinates into navigation axes:

$$
x^n=C_{ns}x^s,\qquad
C_{nc}=C_{ns}C_{cs}^{T}.
$$

The nominal state is
$z=\operatorname{col}(x^n,v^n,q_{ns},b_f,b_\omega,q_{cs})$.
Car attitude $q_{nc}$ is an output derived from the two stored rotations.

## Why Mounting Is Estimated

Sensor-frame increments propagate sensor attitude and navigation:

$$
q_{ns}^{+}=q_{ns}*\delta q(\Delta\alpha_s+b_\omega\Delta t),\qquad
v^{n,+}=v^n+C_{ns}(\Delta f_s+b_f\Delta t)+g^n\Delta t.
$$

The mounting quaternion is constant during that nominal propagation.
It enters observations expressed in car axes:

$$
v^c=C_{cs}C_{ns}^{T}v^n,\qquad
\operatorname{roll}(q_{nc})
=\operatorname{roll}(q_{ns}*q_{cs}^{-1}).
$$

Consequently, NHC, optional car speed and the car-roll prior have direct
mounting Jacobian columns. Their residuals can correct mounting, sensor
attitude, velocity and sensor correction offsets according to the full
covariance. Car acceleration and downstream road-event signals use the
same estimated sensor-to-car rotation.

The local error state is:

$$
\delta z=\operatorname{col}(\delta x^n,\delta v^n,
\psi_{n\tilde n},\delta b_f,\delta b_\omega,\psi_{c\tilde c}).
$$

Both rotations use left errors in their destination frames. IMU offsets are
added to measurements: $\hat f_s=\tilde f_s+b_f$ and
$\hat\omega_{is}=\tilde\omega_{is}+b_\omega$.

## Coarse Alignment And Handoff

The EKF is a local error-state filter. Automatic mode first uses a reduced
mounting estimator to obtain a suitable $q_{cs}$ seed:

- the initial one-second time-weighted raw specific-force mean supplies a
  gravity-dominance tilt hypothesis;
- planar turn-gyro NHC supplies all subsequent tilt correction;
- IMU/GNSS horizontal acceleration supplies yaw correction.

The aligner estimates no navigation state or sensor offsets. Its constrained
gains retain tilt/yaw covariance while keeping acceleration corrections in
yaw and gyro corrections in tilt.

Align and the EKF use the same left car-frame mounting error, so mounting
covariance transfers directly. Sensor attitude initializes as
$q_{ns}=q_{nc}*q_{cs}$, with the required attitude/mount cross-covariance.
The facade then exposes the active EKF mount; the coarse estimator remains a
separate diagnostic source.

Manual mode supplies $q_{cs}$ directly and starts with the configured mounting
prior. It bypasses coarse alignment while allowing residual mounting updates.

## Mounting Roll And Road Bank

NHC observes lateral and vertical car velocity. During forward motion
$v^c=[V,0,0]^T$, its direct mounting sensitivity is:

$$
-[v^c\times]=
\begin{bmatrix}
0&0&0\\
0&0&V\\
0&-V&0
\end{bmatrix}.
$$

Mounting pitch and yaw affect the velocity constraint, while mounting roll
does not. Rotating the mounting by a constant car-forward-axis rotation
leaves purely forward velocity unchanged. Sensor propagation and GNSS do
not depend on $q_{cs}$, so they do not remove that roll ambiguity by
themselves. See [](roll-observability.md) for the explicit invariance.

The optional car-roll prior supplies a separate flat-road assumption.
The turn-gyro alignment model supplies a planar-angular-motion assumption.
Neither is an independent measurement of road bank. A sustained bank,
suspension rotation or transverse gyro offset can therefore be absorbed into
mounting when those assumptions are inaccurate.

## AHRS And Navigation

An attitude-only filter combines gyro propagation with accelerometer
leveling, and sometimes a magnetometer or another heading source.
An accelerometer measures specific force:

$$
f_s=C_{sn}(a^n-g^n).
$$

Acceleration, braking and cornering therefore change the measured direction
even when gravity is unchanged. Treating that direction as a continuously
valid gravity measurement can bias an attitude-only solution.

The navigation EKF instead propagates velocity and position from the same
specific force. GNSS supplies position and velocity residuals, while car
constraints relate navigation to mounting. The state can represent
translational acceleration and sensor correction offsets explicitly.
Accuracy remains limited by the sensor model, motion excitation, GNSS
quality and the validity of the car constraints.

## Sensor Corrections And Model Scope

A persistent accelerometer offset produces velocity/position drift and can
resemble attitude error. A persistent gyro offset produces attitude drift.
The current runtime estimates their additive corrections in sensor axes
and retains cross-covariances with navigation and mounting.

It does not estimate scale multipliers, antenna or axle levers, or GNSS/IMU
time offset. The {ref}`target formulation
<target-navigation-filter-formulation>` specifies timing and installation
states, a different ECEF propagation model, and correlated observation
noise. Those additions are separate from the current convention migration.

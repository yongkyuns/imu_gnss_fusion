# Alignment Estimator Formulation

Align estimates the physical vehicle-to-body mount quaternion $q_{bv}$ before
the runtime EKF initializes in automatic mount mode. Its nominal state is the
mount quaternion; it does not estimate navigation state or IMU biases.

| Input | Role |
| --- | --- |
| Initial low-dynamic accelerometer samples | Seed vehicle-down direction once. |
| Mean gyroscope during planar turns | Refine tilt through the turn-gyro nonholonomic constraint. |
| IMU and GNSS horizontal acceleration | Estimate mount yaw with a scalar angle observation. |

After initialization, accelerometer samples contribute only to the yaw
observation and its uncertainty. Stationary windows do not correct tilt or
reduce tilt covariance. The turn-gyro constraint is an angular-rate model;
the runtime EKF separately applies lateral and vertical **velocity** NHC.

For frame conventions, see [](frames.md). For the separation between this
reduced estimator and the runtime EKF, see [](mount-states.md).

## State And Error Coordinates

The mount quaternion maps vehicle coordinates into raw sensor coordinates:

$$
x_b=C_{bv}x_v,\qquad C_{bv}=R(q_{bv}),\qquad C_{vb}=C_{bv}^{T}.
$$

Align uses a vehicle-local, right-multiplied error:

$$
q_{bv,\mathrm{true}}=q_{bv}\,\delta q(\delta\rho_v),
\qquad
\delta\rho_v=
\begin{bmatrix}\delta\rho_x&\delta\rho_y&\delta\rho_z\end{bmatrix}^{T}.
$$

Covariance consists of a two-dimensional tilt block and separate yaw variance:

$$
P_v=\begin{bmatrix}P_{\mathrm{tilt}}&0\\0&P_{\psi\psi}\end{bmatrix}.
$$

These axes are local vehicle rotation axes, not raw sensor Euler angles.
Both observations use the same error convention, including for sideways
or inverted sensor mounts.

A fresh Align instance has one-sigma uncertainties $[20,20,60]^\circ$.
Gravity initialization sets them to $[10,10,60]^\circ$.
Yaw remains broad because gravity does not observe it.

## Initialization From Gravity

The facade accumulates low-dynamic samples before calling
`initialize_from_stationary`. Its detector uses smoothed gyro norm and
accelerometer norm error, with low-speed or steady-motion GNSS hints.
By default it requires 100 accepted samples. Failed gates reset the
accumulated initialization samples.

Given mean specific force $\bar f_b$, vehicle down in body coordinates is:

$$
z_v^b=-\frac{\bar f_b}{\|\bar f_b\|}.
$$

A body reference axis is projected into its normal plane:

$$
\begin{aligned}
x_v^b&=\operatorname{normalize}
\left(x_{\mathrm{ref}}-z_v^b(z_v^b\cdot x_{\mathrm{ref}})\right),\\
y_v^b&=\operatorname{normalize}(z_v^b\times x_v^b).
\end{aligned}
$$

The initializer uses body X as the reference, falling back to body Y
if the projection degenerates. These orthogonal axes define $C_{bv}$.
The horizontal reference fixes an arbitrary yaw until motion supplies
a yaw observation.

This is a one-time gravity seed for each initialization cycle. The aligner
keeps no low-pass gravity vector and applies no subsequent gravity updates.
Vehicle grade, road bank, and acceleration during initialization can bias
the seed, which is assigned a broad tilt covariance.

## Windows And Prediction

Each `AlignWindowSummary` supplies duration, mean raw-body gyro and specific
force, consecutive GNSS velocities and their one-sigma uncertainties, and
the number of IMU samples in the mean. IMU averages and GNSS differences
must refer to the same interval. Durations and sample counts must be positive,
vectors must be finite, and reported standard deviations must be finite
and nonnegative. Malformed windows leave the aligner unchanged.

The physical mount is constant between windows. Prediction inflates only
the covariance diagonal:

$$
P_{v,ii}^{-}=P_{v,ii}^{+}+q_i^2\Delta t.
$$

Optional post-coarse refinement settings scale process noise and observation
model standard deviations after readiness. They do not introduce another
observation or filter the input vectors.

## Turn-Gyro Tilt Update

Planar vehicle turning provides an angular-rate nonholonomic constraint:

$$
\omega_v=C_{vb}\bar\omega_b,\qquad
\omega_{v,x}\simeq0,\qquad\omega_{v,y}\simeq0.
$$

The residual and tilt Jacobian are:

$$
r_\omega=-\begin{bmatrix}\omega_{v,x}\\\omega_{v,y}\end{bmatrix},
\qquad
H_{\mathrm{tilt}}=
\begin{bmatrix}0&-\omega_{v,z}\\\omega_{v,z}&0\end{bmatrix}.
$$

This follows from the right-error linearization
$C_{vb}^{+}\bar\omega_b\simeq\omega_v+[\omega_v]_\times\delta\rho_v$,
restricted to the two tilt coordinates. With $R_\omega=\sigma_\omega^2I_2$:

$$
\begin{aligned}
S&=H_{\mathrm{tilt}}P_{\mathrm{tilt}}H_{\mathrm{tilt}}^T+R_\omega,\\
K&=P_{\mathrm{tilt}}H_{\mathrm{tilt}}^TS^{-1},\\
\delta\rho_{\mathrm{tilt}}&=Kr_\omega,\\
q_{bv}^{+}&=q_{bv}\,\delta q
\left(\begin{bmatrix}
\delta\rho_{\mathrm{tilt},x}\\
\delta\rho_{\mathrm{tilt},y}\\
0
\end{bmatrix}\right).
\end{aligned}
$$

The dedicated two-row update uses Joseph-form tilt covariance:

$$
P_{\mathrm{tilt}}^{+}=
(I-KH_{\mathrm{tilt}})P_{\mathrm{tilt}}(I-KH_{\mathrm{tilt}})^T
+KR_\omega K^T.
$$

Yaw variance is unchanged. There is no accelerometer measurement row.

A turn requires speed above `min_speed_mps`, absolute GNSS course rate
above `min_turn_rate_radps`, and mean gyro magnitude above the same
angular-rate threshold. Defaults are $0.83\,\mathrm{m/s}$ and
$2^\circ/\mathrm{s}$. Course rate uses consecutive velocity directions:

$$
\dot\chi=\frac{\operatorname{wrap}(\chi_k-\chi_{k-1})}{\Delta t}.
$$

The model standard deviation `r_turn_gyro_std_radps` defaults to
$2^\circ/\mathrm{s}$. The gate establishes turn excitation; it does not
prove that a particular road or suspension motion satisfies the planar model.

## Horizontal-Acceleration Yaw Update

Consecutive GNSS velocities give:

$$
a_n=\frac{v_{n,k}-v_{n,k-1}}{\Delta t}.
$$

Let $\hat t$ be the normalized horizontal midpoint velocity,
$\hat\ell=[-\hat t_E,\hat t_N]^T$, and $B$ contain rows $\hat t^T$
and $\hat\ell^T$. The path-aligned GNSS and vehicle-frame IMU vectors are:

$$
a_g=B\,a_{n,NE},\qquad
a_i=\begin{bmatrix}e_x^T\\e_y^T\end{bmatrix}C_{vb}\bar f_b.
$$

Selecting vehicle XY removes the component along vehicle Z without
a separate gravity-vector filter. The signed angle residual is:

$$
r_\psi=\operatorname{atan2}
\left(a_{i,x}a_{g,y}-a_{i,y}a_{g,x},\;
a_{i,x}a_{g,x}+a_{i,y}a_{g,y}\right).
$$

The scalar update is:

$$
\begin{aligned}
K_\psi&=\frac{P_{\psi\psi}}{P_{\psi\psi}+R_{\mathrm{eff}}},\\
q_{bv}^{+}&=q_{bv}\,q_z(-K_\psi r_\psi),\\
P_{\psi\psi}^{+}&=(1-K_\psi)P_{\psi\psi}.
\end{aligned}
$$

Right multiplication by vehicle yaw preserves $C_{bv}e_z$, so this
observation cannot change the estimated vehicle-down direction.

The tilt uncertainty ellipse is re-expressed in the corrected vehicle
axes. With $\delta\psi=-K_\psi r_\psi$:

$$
A=R_2(-\delta\psi),\qquad
P_{\mathrm{tilt}}^{+}=A P_{\mathrm{tilt}} A^T.
$$

This rotation preserves the tilt covariance eigenvalues; it does not
add tilt information. An isotropic tilt covariance is unchanged.

The observation requires speed above `min_speed_mps` and both horizontal
acceleration norms above `min_horiz_accel_mps2`, defaulting to
$0.18\,\mathrm{m/s^2}$. The same model handles acceleration, braking,
and turning, without straight/turn dominance classification, retained-window
voting, or empirical quality multipliers.

### Observation Uncertainty

Let $D_{v,k}$ be the diagonal N/E covariance from reported GNSS velocity
standard deviations. Assuming independent endpoint errors:

$$
\Sigma_g=B\frac{D_{v,k-1}+D_{v,k}}{\Delta t^2}B^T.
$$

For $f_v=C_{vb}\bar f_b$, the analytic horizontal tilt Jacobian is:

$$
J_{\mathrm{tilt}}=\begin{bmatrix}0&-f_{v,z}\\f_{v,z}&0\end{bmatrix}.
$$

With $N$ IMU samples and per-sample accelerometer standard deviation
$\sigma_f$ from `r_accel_std_mps2`:

$$
\Sigma_i=\frac{\sigma_f^2}{N}I_2+
J_{\mathrm{tilt}}P_{\mathrm{tilt}}J_{\mathrm{tilt}}^T.
$$

For a horizontal vector $a$, define its angle gradient:

$$
j(a)=\frac{[-a_y,\;a_x]}{a_x^2+a_y^2}.
$$

The effective yaw observation variance is:

$$
R_{\mathrm{eff}}=\sigma_{\mathrm{model}}^2+
j(a_i)\Sigma_i j(a_i)^T+j(a_g)\Sigma_g j(a_g)^T.
$$

`r_horiz_yaw_std_rad` supplies $\sigma_{\mathrm{model}}$, defaulting to
$1^\circ$. The accelerometer standard deviation defaults to
$4\,\mathrm{m/s^2}$; it is an uncertainty term for yaw, not a gravity
observation setting. The projection treats GNSS path axes as fixed and
uses an independent-sample approximation for the IMU mean.

## Readiness And EKF Handoff

Readiness requires a yaw observation and one-sigma gates:

$$
\sigma_{\mathrm{tilt},x}\le5^\circ,\qquad
\sigma_{\mathrm{tilt},y}\le5^\circ,\qquad
\sigma_\psi\le8^\circ.
$$

Gravity initialization alone cannot meet these gates. After the seed,
only turn-gyro observations can shrink the tilt uncertainty ellipse. A stationary
or straight trajectory can remain unready even when yaw has become accurate.

The facade can require a continuous readiness duration using
`align_handoff_delay_s`; its default is zero. EKF initialization
also requires a usable GNSS seed.

The EKF uses body-local, left-multiplied mount errors. Handoff therefore
transforms the covariance:

$$
\delta\rho_b=C_{bv}\delta\rho_v,\qquad
P_{b,\mathrm{mount}}=C_{bv}P_vC_{bv}^{T}.
$$

This is the default automatic-mode covariance handoff. When disabled,
the EKF uses its configured mount initialization sigmas.

## Assumptions And Remaining Boundaries

- Gravity initialization assumes that accepted mean specific force provides
  a useful vehicle-down seed. Grade, bank, and sustained acceleration can bias it.
- Turn-gyro tilt assumes approximately planar angular motion. Vehicle
  roll/pitch rates, gyro bias, and road bank can violate this reduced model.
- Yaw estimation treats GNSS course as vehicle forward direction.
  Reverse travel and sideslip can violate that relationship.
- Covariance describes uncertainty within the model. Readiness is not
  an independent accuracy check; convergence regressions must compare
  with a separate reference.

Further interface cleanup can separate the coarse seed from the evolving
EKF mount in facade accessors, and encapsulate alignment state so cached
readiness cannot become inconsistent with externally modified covariance.
These changes concern ownership rather than additional observation models.

The facade's gravity-seed detector is also a separate startup-latency
opportunity: its sample-count requirement and EMA coefficients depend on
input rate. Qualification should distinguish time waiting for this seed
from convergence after the seed, before changing those detection criteria.

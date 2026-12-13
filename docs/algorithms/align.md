# Alignment Estimator Formulation

Align estimates the sensor-to-car mounting quaternion $q_{cs}$ before
the runtime EKF initializes in automatic mount mode. Its nominal state is the
mount quaternion; it does not estimate navigation state or IMU biases.

| Input | Role |
| --- | --- |
| Initial one-second specific-force mean | Seed a car-down hypothesis once. |
| Mean gyroscope during planar turns | Refine tilt through the turn-gyro nonholonomic constraint. |
| IMU and GNSS horizontal acceleration | Estimate mount yaw with a scalar angle observation. |

After initialization, accelerometer samples contribute only to the yaw
observation and its uncertainty. Stationary windows do not correct tilt or
reduce tilt covariance. The turn-gyro constraint is an angular-rate model;
the runtime EKF separately applies lateral and vertical **velocity** NHC.

For frame conventions, see [](frames.md). For the separation between this
reduced estimator and the runtime EKF, see [](mount-states.md).
The destination-source indices and scalar-first Hamilton product follow
[Open Aided Navigation](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf).
The public mounting quaternion, car axes, additive-error sign, and left
rotation-error convention are the same as that reference.

## State And Error Coordinates

The mounting quaternion transforms sensor coordinates into car coordinates:

$$
x^c=C_{cs}x^s,\qquad C_{cs}=R(q_{cs}),\qquad C_{sc}=C_{cs}^{T}.
$$

Align uses car-local, left-multiplied tilt and yaw errors:

$$
q_{cs,\mathrm{true}}=q_z(\psi_z)*
\delta q([\psi_x,\psi_y,0]^T)*q_{cs},
\qquad
\boldsymbol\psi_c=
\begin{bmatrix}\psi_x&\psi_y&\psi_z\end{bmatrix}^{T}.
$$

The split retraction has tangent vector $\boldsymbol\psi_c$ at zero error.
The three-dimensional covariance retains tilt/yaw cross terms:

$$
P_c=\begin{bmatrix}P_{\mathrm{tilt}}&c\\c^T&P_{\psi\psi}\end{bmatrix}.
$$

These axes are local car rotation axes, not sensor Euler angles.
Both observations use the same error convention, including for sideways
or inverted sensor mounts. The compact vector $\boldsymbol\psi_c$ denotes
the reference mounting error $\boldsymbol\psi_{c\tilde c}$.

Measurement gains restrict which nominal coordinates can change: the gyro
gain has a zero yaw row, and the acceleration-heading gain has zero tilt rows.
Retaining $c$ prevents repeated heading observations from treating persistent
tilt uncertainty as fresh independent measurement noise.

A fresh Align instance has one-sigma uncertainties $[20,20,60]^\circ$.
Gravity initialization sets them to $[10,10,60]^\circ$.
Yaw remains broad because gravity does not observe it.

## Initialization From Gravity

The facade calls `initialize_from_gravity(mean_specific_force_s)` after
integrating raw specific force over one second:

$$
\bar{\tilde f}_s=\frac{1}{T}\int_{t_0}^{t_0+T}\tilde f_s(t)\,dt,\qquad T=1\,\mathrm{s}.
$$

The time-weighted mean uses trapezoidal integration and clips the final
interval to the exact window endpoint. It has no sample-count threshold,
stationarity classification, gyro or GNSS gate, or exponential smoothing.
Nonfinite samples, non-increasing timestamps, or gaps longer than the window
restart accumulation; an unnormalizable mean does not initialize the mount.
Runtime zero-velocity detection is a separate policy.

Given mean specific force $\bar{\tilde f}_s$, car down in sensor coordinates is:

$$
z_c^s=-\frac{\bar{\tilde f}_s}{\|\bar{\tilde f}_s\|}.
$$

A sensor reference axis is projected into its normal plane:

$$
\begin{aligned}
x_c^s&=\operatorname{normalize}
\left(x_{\mathrm{ref}}-z_c^s(z_c^s\cdot x_{\mathrm{ref}})\right),\\
y_c^s&=\operatorname{normalize}(z_c^s\times x_c^s).
\end{aligned}
$$

The initializer uses sensor X as the reference, falling back to sensor Y
if the projection degenerates. These orthogonal sensor-coordinate axes are
the columns of $C_{sc}$; the stored mounting rotation is $C_{cs}=C_{sc}^{T}$.
The horizontal reference fixes an arbitrary yaw until motion supplies
a yaw observation.

This is a one-time gravity-dominance hypothesis for each initialization
cycle. The aligner keeps no low-pass gravity vector and applies no subsequent
gravity updates. Vehicle grade, road bank, and sustained acceleration during
the first second can bias the seed. Its $10^\circ$ tilt prior remains broader
than the readiness gate, so the seed alone cannot complete alignment.

## Windows And Prediction

Each `AlignWindowSummary` supplies duration, mean sensor-frame gyro and specific
force, consecutive GNSS velocities and their one-sigma uncertainties, and
the number of IMU samples in the mean. IMU averages and GNSS differences
must refer to the same interval. Durations and sample counts must be positive,
vectors must be finite, and reported standard deviations must be finite
and nonnegative. Malformed windows leave the aligner unchanged.

The physical mount is constant between windows. Prediction inflates only
the covariance diagonal:

$$
P_{c,ii}^{-}=P_{c,ii}^{+}+q_i^2\Delta t.
$$

`q_mount_std_rad[i]` is the mount random-walk standard-deviation density
$q_i$, in $\mathrm{rad}/\sqrt{\mathrm{s}}$; its retained API name does not
imply a per-sample standard deviation. The defaults are
$[0.0005,0.0005,0.00005]^\circ/\sqrt{\mathrm{s}}$.

Optional post-coarse refinement settings scale process noise and observation
model standard deviations after readiness. They do not introduce another
observation or filter the input vectors.

Each valid window predicts covariance, applies an eligible horizontal-angle
yaw observation, then applies an eligible turn-gyro tilt observation. Both
updates retain the existing covariance correlations.

## Turn-Gyro Tilt Update

Planar vehicle turning provides an angular-rate nonholonomic constraint:

$$
\omega^c=C_{cs}\bar{\tilde\omega}_{is},\qquad
\omega_x^c\simeq0,\qquad\omega_y^c\simeq0.
$$

The residual and tilt Jacobian are:

$$
r_\omega=-\begin{bmatrix}\omega_x^c\\\omega_y^c\end{bmatrix},
\qquad
H_{\mathrm{tilt}}=
\begin{bmatrix}0&\omega_z^c\\-\omega_z^c&0\end{bmatrix}.
$$

Here $\omega^c=C_{cs}\bar{\tilde\omega}_{is}$ approximates the car angular rate
for the planar-turn model. The left-error linearization is
$C_{cs}^{+}\bar{\tilde\omega}_{is}\simeq\omega^c-[\omega^c\times]\boldsymbol\psi_c$,
restricted to the two tilt coordinates. With $R_\omega=\sigma_\omega^2I_2$:

$$
\begin{aligned}
S&=H_{\mathrm{tilt}}P_{\mathrm{tilt}}H_{\mathrm{tilt}}^T+R_\omega,\\
K&=P_{\mathrm{tilt}}H_{\mathrm{tilt}}^TS^{-1},\\
\boldsymbol\psi_{\mathrm{tilt}}&=Kr_\omega,\\
q_{cs}^{+}&=\delta q
\left(\begin{bmatrix}
\psi_{\mathrm{tilt},x}\\
\psi_{\mathrm{tilt},y}\\
0
\end{bmatrix}\right)*q_{cs}.
\end{aligned}
$$

The planar-limit observation matrix is
$H_\omega=[H_{\mathrm{tilt}}\;0]$. The dedicated two-row update constrains
the yaw gain to zero and uses Joseph-form tilt covariance:

$$
P_{\mathrm{tilt}}^{+}=
(I-KH_{\mathrm{tilt}})P_{\mathrm{tilt}}(I-KH_{\mathrm{tilt}})^T
+KR_\omega K^T.
$$

The cross terms propagate as:

$$
c^+=(I-KH_{\mathrm{tilt}})c.
$$

Yaw variance is unchanged. There is no accelerometer measurement row.

A turn requires speed above `min_speed_mps`, absolute GNSS course rate
above `min_turn_rate_radps`, and mean gyro magnitude above the same
angular-rate threshold. Defaults are $0.83\,\mathrm{m/s}$ and
$2^\circ/\mathrm{s}$. Course rate uses consecutive velocity directions:

$$
\dot\chi=\frac{\operatorname{wrap}(\chi_k-\chi_{k-1})}{\Delta t}.
$$

The model standard deviation `r_turn_gyro_std_radps` applies per GNSS window
and defaults to $2^\circ/\mathrm{s}$. The gate establishes turn excitation; it does not
prove that a particular road or suspension motion satisfies the planar model.

## Horizontal-Acceleration Yaw Update

Consecutive GNSS velocities give:

$$
a^n=\frac{v_k^n-v_{k-1}^n}{\Delta t}.
$$

Let $\hat t$ be the normalized horizontal midpoint velocity,
$\hat\ell=[-\hat t_E,\hat t_N]^T$, and $B$ contain rows $\hat t^T$
and $\hat\ell^T$. The path-aligned GNSS and car-frame IMU vectors are:

$$
a_g=B\,a^n_{NE},\qquad
a_i=\begin{bmatrix}e_x^T\\e_y^T\end{bmatrix}C_{cs}\bar{\tilde f}_s.
$$

Selecting car XY removes the component along car Z without
a separate gravity-vector filter. The signed angle residual is:

$$
r_\psi=\operatorname{atan2}
\left(a_{i,x}a_{g,y}-a_{i,y}a_{g,x},\;
a_{i,x}a_{g,x}+a_{i,y}a_{g,y}\right).
$$

For $f^c=C_{cs}\bar{\tilde f}_s$ and $s=(f_x^c)^2+(f_y^c)^2$, the predicted
horizontal-angle Jacobian is:

$$
H_\psi=\begin{bmatrix}
-f_z^cf_x^c/s&-f_z^cf_y^c/s&1
\end{bmatrix}.
$$

The residual uses the same measured-minus-predicted sign as the runtime EKF.
Its unconstrained Kalman gain would update all three coordinates. The reduced
aligner retains only the yaw component:

$$
\begin{aligned}
S&=H_\psi P_cH_\psi^T+R_\psi,\\
K_\psi&=\begin{bmatrix}0&0&(P_cH_\psi^T)_z/S\end{bmatrix}^{T},\\
\delta\psi&=(K_\psi)_z r_\psi,\\
q_{cs}^{+}&=q_z(\delta\psi)*q_{cs}.
\end{aligned}
$$

Before changing the tangent coordinates, covariance uses the same constrained
gain in Joseph form:

$$
P_c^{\mathrm{updated}}=(I-K_\psi H_\psi)P_c(I-K_\psi H_\psi)^T
+K_\psi R_\psi K_\psi^T.
$$

The tilt block is unchanged by this measurement update; its correlations
with yaw are retained. Left multiplication by car yaw preserves
$C_{cs}^{T}e_z$, so this observation cannot change the estimated car-down
direction.

The tilt uncertainty ellipse is re-expressed in the corrected car
axes. The split tilt/yaw retraction gives:

$$
A=\operatorname{diag}(R_2(\delta\psi),1),\qquad
P_c^+=A P_c^{\mathrm{updated}} A^T.
$$

This also rotates the tilt/yaw cross vector $c$. It preserves the tilt
covariance eigenvalues and adds no tilt information. An isotropic tilt
block is unchanged.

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

For $f^c=C_{cs}\bar{\tilde f}_s$, the analytic horizontal tilt Jacobian is:

$$
J_{\mathrm{tilt}}=\begin{bmatrix}0&f_z^c\\-f_z^c&0\end{bmatrix}.
$$

With $N$ IMU samples and per-sample accelerometer standard deviation
$\sigma_f$ from `r_accel_std_mps2`:

$$
\Sigma_i=\frac{\sigma_f^2}{N}I_2.
$$

For a horizontal vector $a$, define its angle gradient:

$$
j(a)=\frac{[-a_y,\;a_x]}{a_x^2+a_y^2}.
$$

The independent yaw observation variance is:

$$
R_\psi=\sigma_{\mathrm{model}}^2+
j(a_i)\Sigma_i j(a_i)^T+j(a_g)\Sigma_g j(a_g)^T.
$$

The tilt Jacobian enters $H_\psi$ through $j(a_i)J_{\mathrm{tilt}}$.
Tilt uncertainty therefore contributes through $H_\psi P_c H_\psi^T$,
including correlations, and is not added again to $R_\psi$. This is a
constrained-gain, or consider-state, update: acceleration can inform yaw
without correcting tilt, while repeated observations retain the same
uncertain tilt as a shared nuisance state.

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
Readiness is computed from the current covariance and yaw-observation state;
prediction can make a previously ready estimate unready.

The facade can require a continuous readiness duration using
`align_handoff_delay_s`; its default is zero. EKF initialization
also requires a usable GNSS seed.

The EKF uses the same left car-frame mounting error. The handoff is direct:

$$
q_{cs,\mathrm{EKF}}=q_{cs,\mathrm{align}},\qquad
P_{cc,\mathrm{EKF}}=P_{c,\mathrm{align}}.
$$

This is the default automatic-mode covariance handoff. When disabled,
the EKF uses its configured mount initialization sigmas.

`Align` owns its quaternion, covariance, configuration, and observation state.
Callers read them through `mount_quaternion()`, `covariance_car()`, and `config()`. Replacing facade alignment configuration
starts a new coarse cycle while preserving any already initialized EKF
mount, covariance, and readiness.

Before EKF initialization, `SensorFusion::mount_q_cs()` reports the available
coarse estimate or manual mount. After initialization it reports the active
EKF mount, including while navigation waits for GNSS reseeding. Coarse-stage
diagnostics remain separately accessible through `SensorFusion::align()` in
automatic mode; they do not describe the EKF's later mount corrections.
The facade's `mount_ready()` records availability of a manual seed or a
completed automatic handoff. Later changes to coarse readiness do not revoke
an existing handoff. GNSS reseeding preserves the EKF mount covariance.

## Assumptions And Remaining Boundaries

- Gravity initialization assumes that the initial mean specific force provides
  a useful car-down seed. Grade, bank, and sustained acceleration can bias it.
- Turn-gyro tilt assumes approximately planar angular motion. Vehicle
  roll/pitch rates, gyro bias, and road bank can violate this reduced model.
- Yaw estimation treats GNSS course as vehicle forward direction.
  Reverse travel and sideslip can violate that relationship.
- Covariance describes uncertainty within the model. Readiness is not
  an independent accuracy check; convergence regressions must compare
  with a separate reference.

The gyro-bias limitation is most visible during repeated turns of one sign
and similar rate. A persistent transverse gyro offset can be explained by a
mount tilt error. In the small-angle planar model, its apparent magnitude is
approximately:

$$
\|\boldsymbol\psi_{\mathrm{tilt}}\|\simeq
\frac{\|b_{\omega,\perp}\|}{|\omega_z^c|}.
$$

For example, a $0.5^\circ/\mathrm{s}$ transverse offset during
$2.7^\circ/\mathrm{s}$ turns corresponds to about $0.185$ radians, or
$10.6^\circ$, of apparent tilt. Repeating those turns cannot distinguish the
two effects in this reduced model, even while covariance decreases. Mixed
turn directions can reduce the aggregate error, but coarse align does not
estimate a gyro correction. The runtime EKF estimates added sensor
correction offsets after handoff.

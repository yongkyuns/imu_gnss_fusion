(navigation-filter-implementation)=
# Navigation filter

The filter answers two questions at every IMU interval: where did the sensor
move, and how should the available observations change that estimate? Prediction
advances one nominal state. The correction combines GNSS and valid vehicle
constraints while retaining the errors they share with prediction.

This is a loosely coupled, error-state extended Kalman filter: GNSS supplies a
position/velocity solution, and the covariance describes small errors around
nominal position, velocity, rotations and calibration values. The equations use
[the site's frame and notation conventions](frames.md). The
{download}`mathematical formulation <../navigation-filter-formulation.pdf>`
contains the full derivative calculations for the per-interval reference model.
The current runtime also offers a sparse constraint schedule, described below;
its default is one opportunity every ten consumed IMU intervals.

## One interval, one correction

An input aperture is the physical time interval over which an IMU sample was
measured. `NavigationFilter::step` processes one nonoverlapping aperture:

1. Predict the end state using its measured mean specific force and angular rate.
2. Evaluate GNSS at its acquisition time and, when scheduled, valid vehicle
   constraints over the current interval, using that same predicted trajectory.
3. Check each physical observation block against its predicted uncertainty.
4. Accumulate accepted scalar innovations into one error correction.
5. Apply the correction once, reset rotation-error coordinates and retain the
   resulting covariance.

A scalar innovation is the part of one residual that has not already been
explained by earlier accepted residuals. Processing scalar innovations saves
work without treating correlated measurements as independent. The nominal
trajectory stays fixed until the complete correction is ready.
Prediction runs on every physical interval. Constraint scheduling does not
combine those intervals into a longer prediction step or change GNSS timing.

## State

The nominal state is

$$
\tilde{\mathbf z}=\operatorname{col}\bigl(
\tilde{\mathbf x}^e,\tilde{\mathbf v}^e,
\breve{\mathbf q}_{\tilde e s},
\hat{\mathbf b}_f,\hat{\mathbf b}_\omega,
\breve{\mathbf q}_{\tilde c s},\hat\tau,\hat h_A,\hat\ell_R
\bigr).
$$

Each quaternion stores four scalars but has three local rotation-error
coordinates. The result is **23 nominal scalars and 21 error coordinates**.
The following indices are zero based, as in Rust; the paper lists the same
ordering with one-based indices.

| Error indices | Error quantity | Frame / units | Nominal field |
| --- | --- | --- | --- |
| 0–2 | $\delta\mathbf x^e$ | ECEF, m | `x_e` |
| 3–5 | $\delta\mathbf v^e$ | ECEF, m/s | `v_e` |
| 6–8 | $\boldsymbol\psi_{e\tilde e}$ | ECEF left rotation, rad | `q_es` |
| 9–11 | $\delta\mathbf b_f$ | Sensor, m/s² | `b_f` |
| 12–14 | $\delta\mathbf b_\omega$ | Sensor, rad/s | `b_omega` |
| 15–17 | $\boldsymbol\psi_{c\tilde c}$ | Car left rotation, rad | `q_cs` |
| 18 | $\delta\tau$ | s | `delay_s` |
| 19 | $\delta h_A$ | m, positive upward | `height_m` |
| 20 | $\delta\ell_R$ | m, positive rearward | `rear_distance_m` |

The covariance retains every cross-block. For example, uncertainty in mounting
can be correlated with sensor attitude, so a mounting-sensitive observation
can affect both. Mounting and installed lengths are uncertain constants with
zero process noise. The additive corrections and clock offset have constant
predicted means and configured random-walk driving intensities.

## Prediction

### ECEF mechanization

The sensor-to-ECEF attitude rotates corrected specific force into the navigation
frame. The nominal equations are

$$
\dot{\tilde{\mathbf x}}^e=\tilde{\mathbf v}^e,
$$

$$
\dot{\tilde{\mathbf v}}^e
=-2[\boldsymbol\omega_{ie}\times]\tilde{\mathbf v}^e
+\mathbf g^e(\tilde{\mathbf x}^e)
+\mathbf C_{\tilde e s}\hat{\mathbf f}_s,
$$

$$
\dot{\breve{\mathbf q}}_{\tilde e s}
=\tfrac12\left(
\breve{\mathbf q}_{\tilde e s}*\breve{\hat{\boldsymbol\omega}}_{is}
-\breve{\boldsymbol\omega}_{ie}*\breve{\mathbf q}_{\tilde e s}
\right).
$$

A breve over an angular-rate vector denotes its pure quaternion, with zero
scalar component. The first quaternion product integrates the measured
inertial rate; the second accounts for Earth's rotating axes. Mounting does
not enter these dynamics: the filter propagates sensor attitude directly and
uses mounting when predicting car-frame observations.

The effective gravity $\mathbf g^e$ includes the J2 correction for Earth's
shape and centrifugal acceleration. Its analytic position derivative
$\mathbf\Gamma$ uses the same model, so centrifugal acceleration is included
once in both the nominal equations and their linearization. Global position
uses `f64`; gravity is evaluated with normalized radius and unit-vector
expressions in `f32` to avoid large intermediate powers of Earth radius.

### The two-stage discrete map

Let $h=t_{k+1}-t_k$, let $\tilde{\mathbf u}_k$ contain the interval-mean
measurements, and let $\mathcal N$ normalize both quaternion blocks. Heun RK2
uses one trial endpoint and then averages the two derivatives:

$$
\begin{aligned}
\mathbf k_0&=\mathbf f(\tilde{\mathbf z}_k,\tilde{\mathbf u}_k),\\
\tilde{\mathbf z}_E&=\mathcal N(\tilde{\mathbf z}_k+h\mathbf k_0),\\
\mathbf k_1&=\mathbf f(\tilde{\mathbf z}_E,\tilde{\mathbf u}_k),\\
\tilde{\mathbf z}_{k+1}^-&=
\mathcal N\!\left(\tilde{\mathbf z}_k+\tfrac h2(\mathbf k_0+\mathbf k_1)\right).
\end{aligned}
$$

Both stages use the **same physical sample**. They are not two independent
measurements. State-dependent IMU compensation and quaternion normalization
are part of the differentiated map.

`Prediction::transition()` returns its $21\times21$ local-error derivative
$\boldsymbol\Phi$. `Prediction::input_jacobian()` returns the
$21\times6$ derivative $\mathbf B$ with respect to the shared IMU mean noise.
They are analytic derivatives of this exact discrete map. For example, the
left attitude error produces

$$
\delta(\mathbf C_{es}\mathbf f_s)
=-[\mathbf C_{\tilde e s}\hat{\mathbf f}_s\times]
  \boldsymbol\psi_{e\tilde e}
+\mathbf C_{\tilde e s}\delta\mathbf b_f
+\mathbf C_{\tilde e s}\boldsymbol\nu_f.
$$

The negative cross-product block follows from the left rotation definition;
it is not a sign selected independently by the measurement model.

### Compact derivatives and interior epochs

Production prediction stores only the nonzero dynamic blocks:

| Stored block | Shape | Depends on |
| --- | --- | --- |
| Position | $3\times12$ | Initial position, velocity, sensor attitude and accelerometer correction. |
| Velocity | $3\times15$ | Those quantities plus gyro correction. |
| Sensor attitude | $3\times6$ | Initial sensor attitude and gyro correction. |

The remaining twelve transition rows are identity. Input derivatives reuse the
corresponding correction columns because raw input and additive correction enter
the same compensated channel. These are exact structural properties of the
selected Heun map; small nonzero coefficients are not discarded.

The hot path multiplies these compact blocks directly into covariance factors.
The public derivative methods materialize full matrices for inspection and
tests. Measurement models retain explicit `Model<M>.h` and `.d` matrices for
the complete 21 state-error and six input-noise coordinates.

`Prediction::dense(offset_s)` evaluates the normalized Heun extension inside
the same aperture. It provides the state, time derivative and derivative
accessors at that offset. GNSS therefore observes the predicted antenna at its
physical epoch, even when that epoch falls between IMU endpoints.

## Observations

All position and velocity state variables refer to the IMU. A rigid lever arm
moves that prediction to the point actually observed. Using the geometry from
[Frames and notation](frames.md#geometry-and-time-signs), define

$$
\hat{\boldsymbol\omega}_{ec}^{c}
=\mathbf C_{\tilde c s}
\left(\hat{\boldsymbol\omega}_{is}
-\mathbf C_{\tilde e s}^{\mathsf T}\boldsymbol\omega_{ie}\right),
\qquad
\hat{\mathbf v}_I^c
=\mathbf C_{\tilde c s}\mathbf C_{\tilde e s}^{\mathsf T}
 \tilde{\mathbf v}^e.
$$

The Earth-rate subtraction makes the lever velocity Earth relative.
$\mathbf E_N=[\mathbf e_2\ \mathbf e_3]^{\mathsf T}$ selects car-right/down
components, and $\mathbf E_T=[\mathbf e_1\ \mathbf e_2]^{\mathsf T}$ selects
forward/right angular-rate components.

| Model | Prediction | Meaning |
| --- | --- | --- |
| Antenna position | $\tilde{\mathbf x}^e+\mathbf C_{\tilde e\tilde c}\mathbf r_A^c$ | Where the receiver antenna is, including its offset from the IMU. |
| Antenna velocity | $\tilde{\mathbf v}^e+\mathbf C_{\tilde e\tilde c}(\hat{\boldsymbol\omega}_{ec}^{c}\times\mathbf r_A^c)$ | IMU velocity plus motion caused by the rotating antenna lever. |
| Rear-axle velocity | $\mathbf E_N(\hat{\mathbf v}_I^c+\hat{\boldsymbol\omega}_{ec}^{c}\times\mathbf r_R^c)$ | Approximately zero lateral/vertical velocity at the rear-axle point. |
| Gyro turn | $\mathbf E_T\hat{\boldsymbol\omega}_{ec}^{c}$ | Approximately zero transverse car body rate during qualified turns. |
| Startup gravity | $\mathbf g^e+\mathbf C_{\tilde e s}(\bar{\tilde{\mathbf f}}_s+\hat{\mathbf b}_f)$ | One stationary likelihood for a supplied local prior. |

Each model owns its value, state Jacobian $\mathbf H$ and direct IMU-noise
Jacobian $\mathbf D_I$. Direct gyro use in antenna velocity, rear-axle velocity
and gyro turn is included in both the physical derivative and the common noise
factor. Startup gravity is not a recurring observation during navigation.

### Vehicle constraints

The rear-axle constraint is often called a **nonholonomic constraint (NHC)**.
It models the small transverse velocity of a rolling vehicle at the selected
rear-axle point. Constraining the IMU's transverse velocity to zero would omit
its motion about that point during a turn.

The gyro-turn model assumes small transverse **body angular rates**. It does
not force Euler roll to zero, and a steady banked turn can violate it. In an
ideal vertical-axis turn with rate $\omega_c$, its direct mounting block is

$$
\mathbf H_{T,\psi_{c\tilde c}}
=\begin{bmatrix}0&\omega_c&0\\-\omega_c&0&0\end{bmatrix}.
$$

This explains why turns directly inform the two mounting-tilt coordinates and
why rest does not. The complete model also includes gyro-correction and
Earth-rate sensor-attitude terms. The accepted joint correction can reach
other estimated coordinates through covariance; see [](observability.md).

On a selected interval, a valid constraint is integrated using the same two
Heun stages as prediction. For either family $X$, the prediction and residual are

$$
\hat{\mathbf a}_{X,k}
=\tfrac h2\bigl(\hat{\mathbf h}_{X,0}+\hat{\mathbf h}_{X,1}\bigr),
\qquad
\Delta\mathbf y_{X,k}=-\hat{\mathbf a}_{X,k}.
$$

The derivatives include each stage's dependence on the initial state and shared
input. An invalid constraint contributes no rows.

### Constraint cadence

`FilterConfig.pseudo_measurement_stride` is a positive interval count, represented
by `NonZeroU16`. Its default value of 10 schedules the vehicle constraints on
every tenth successfully consumed IMU interval: approximately 10 Hz for regular
100 Hz input. A value of 1 evaluates every valid interval. The count advances
even when neither constraint is applicable, so it is a schedule of opportunities,
not a count of accepted measurements.

Every interval propagates the nominal state. Covariance may be batched across
prediction-only intervals as described in [prediction-only batching](#prediction-only-batching).
GNSS is evaluated in its own aperture regardless of the constraint schedule. Between scheduled opportunities,
the runtime skips constraint residual and Jacobian evaluation. At an opportunity,
it uses only the current aperture's two Heun stages. It does not store or average
the skipped constraint observations. If GNSS and constraints coincide, their
accepted blocks still contribute to one joint correction and one state injection.

Each constraint family $X$ tracks its own eligible duration $T_X$: the sum of
interval durations since the previous scheduled opportunity or its most recent
invalidation. An invalid interval clears only that family's duration. At a
scheduled opportunity, a valid family uses its current residual over $h$ with
independent constraint covariance $\boldsymbol{\mathcal R}_Xh^2/T_X$.
The shared IMU and process-noise factors retain their actual physical-interval
scaling. The [noise section](#noise-and-rate-semantics) explains this representative
approximation and its limits.

A successful scheduled step clears both duration counters, including when a
block fails its statistical gate. Rejection does not carry that duration into
the next opportunity. A final partial window is not forced into an extra update.
The sustained-turn qualification window separately determines applicability;
it does not replace raw IMU inputs with a smoothed measurement.

### GNSS time and partial velocity

The residual clock convention is $t_m=t_g-\hat\tau$. The interval is selected
by the reported timestamp $t_g$. At that epoch, the GNSS observation model uses
a first-order approximation of the measurement at the effective epoch $t_m$:

$$
\hat{\mathbf h}_p(t_g,\hat\tau)=\mathbf p_A(t_g)-\hat\tau\mathbf v_A(t_g),
\qquad
\hat{\mathbf h}_v(t_g,\hat\tau)=\mathbf v_A(t_g)-\hat\tau\mathbf a_A(t_g).
$$

Here $\mathbf a_A$ is antenna acceleration under the local constant-IMU-input
approximation, including lever acceleration. The timing columns are
$-\mathbf v_A$ and $-\mathbf a_A$. The state and shared-IMU Jacobians include
the derivatives of the nominal time-displacement terms. The approximation
requires a sufficiently small residual offset over which antenna motion is
locally smooth.

The antenna-velocity model is three dimensional, but only measured directions
enter the correction. For horizontal NED velocity, let $\mathbf P_v$ contain
the north and east rows of the ECEF-to-NED rotation at the fix. The row selection
$\mathbf T_m=\operatorname{diag}(\mathbf I_3,\mathbf P_v)$ applies to the
residual and **every** corresponding Jacobian/noise factor. A full source
covariance transforms as $\mathbf T_m\mathbf R\mathbf T_m^{\mathsf T}$.

| Velocity input | Accepted velocity coordinates |
| --- | --- |
| Three dimensional | Three ECEF coordinates after frame conversion. |
| Horizontal | North and east only; down is unobserved. |
| Unavailable | No velocity rows; position can still be used. |

Missing velocity is not a measured zero. The core covariance is expressed in
ECEF position followed by the selected velocity coordinates. The
[API reference](../api-and-conventions.md#partial-receiver-velocity) describes
how to supply those covariances.

## Common covariance factor

The same gyro error affects propagated attitude, antenna lever velocity and
vehicle constraints. Treating each use as a new independent error would count
the available information incorrectly. The implementation instead gives each
physical error source one set of columns shared by all affected quantities.

Let $\mathbf L_0\mathbf L_0^{\mathsf T}=\mathbf P_k$ and
$\mathbf W\mathbf W^{\mathsf T}=\mathbf Q_I/h$. Endpoint error and residuals
have the joint factor

$$
\begin{bmatrix}\mathbf L_e\\\mathbf L_y\end{bmatrix}
=
\begin{bmatrix}
\boldsymbol\Phi\mathbf L_0 & \mathbf B\mathbf W & \mathbf N_e & \mathbf0\\
\mathbf A_y\mathbf L_0 & \mathbf D_y\mathbf W & \mathbf N_y & \mathbf V
\end{bmatrix}.
$$

| Column group | Physical source |
| --- | --- |
| $\mathbf L_0$ | The complete joint prior, including calibration cross-covariances. |
| $\mathbf W$ | The six errors of this one physical IMU mean. |
| $\mathbf N_e,\mathbf N_y$ | Shared continuous correction and clock drift over the interval. |
| $\mathbf V$ | Independent receiver and characterized constraint errors. |

Multiplying a factor by its transpose gives its covariance:

$$
\mathbf P^-=\mathbf L_e\mathbf L_e^{\mathsf T},\qquad
\mathbf C_{ey}=\mathbf L_e\mathbf L_y^{\mathsf T},\qquad
\mathbf S=\mathbf L_y\mathbf L_y^{\mathsf T}.
$$

The implementation keeps the prior as a symmetric matrix. It combines the
prior term `J P Jᵀ` with the products of the shared physical noise columns.
The first 21 columns carry prior-state sensitivities. The mathematical
factor $\mathbf L_0$ need not be explicitly formed.
The propagation kernel traverses the fixed nonzero transition blocks and
uses the identity rows for the twelve static coordinates. The columns
describe sources of uncertainty while the estimator state stays 21-dimensional. The maximum production factor has 65 columns: 21 prior, six IMU,
28 drift-quadrature, six receiver and four constraint columns. Without a
receiver, the implementation uses a smaller 45-column capacity. Active column
counts also reflect which constraints and drift sources are present.

Continuous drift uses midpoint dynamics and positive two-node quadrature. An
interior GNSS epoch partitions the interval so drift after acquisition cannot
affect that observation. This also preserves the correct clock-drift timing
sensitivity. These factors approximate the continuous driving process to the
order described in the paper; no numerical differentiation runs in production.

## Considered turn-axis correlation

Qualified turns supply mounting-tilt information, but chassis roll and pitch
motion can create temporally correlated transverse angular rates. The optional
`schmidt-turn` feature models two considered, zero-mean turn-axis errors while
retaining the 21 navigation coordinates. Select `Config::rank_two_turn_baseline()`
explicitly. `Config::default()` retains the independent white gyro-turn model.
See the [qualification report](../development/covariance-results.md#compact-rank-two-gyro-turn-observation-2026-12-29)
for supporting evidence.

Let $a_i$, $i\in\{1,2\}$, be the small transverse-to-axial angular-rate
disturbances in the car-forward and car-right gyro-turn rows. The considered
estimates are zero, so $\delta a_i=a_i-\hat a_i=a_i$. Each is an independent
stationary Ornstein–Uhlenbeck process with angle standard deviation
$\sigma_{a,i}$ and correlation time $T_{a,i}$:

$$
\begin{aligned}
\delta\dot a_i&=-\delta a_i/T_{a,i}+\nu_{a,i},\\
\mathbb E[\nu_{a,i}(t)\nu_{a,j}(t')]&=
(2\sigma_{a,i}^2/T_{a,i})\delta_{ij}\delta(t-t').
\end{aligned}
$$

The stationary covariance is $\boldsymbol\Sigma_a=\operatorname{diag}(\sigma_{a,i}^2)$.
The filter stores $\mathbf C_{za,k}=\operatorname{Cov}(\delta\mathbf z_k,\delta\mathbf a_k)$,
a $21\times2$ cross-covariance initialized to zero. Over the selected physical
aperture of length $h$, define $\rho_i=\exp(-h/T_{a,i})$ and
$\beta_{a,i}=T_{a,i}(1-\rho_i)$. Then
$\delta a_{i,k+1}=\rho_i\delta a_{i,k}+\eta_{a,i,k}$ and
$I_{i,k}=\int_{t_k}^{t_{k+1}}\delta a_i(t)\,dt=\beta_{a,i}\delta a_{i,k}+\eta_{I,i,k}$,
with exact conditional moments

$$
\begin{aligned}
q_{aa,i}&=\sigma_{a,i}^2(1-\rho_i^2),\\
q_{aI,i}&=\sigma_{a,i}^2T_{a,i}(1-\rho_i)^2,\\
q_{II,i}&=2\sigma_{a,i}^2T_{a,i}^2
\left[\frac{h}{T_{a,i}}-2(1-\rho_i)+\frac{1-\rho_i^2}{2}\right].
\end{aligned}
$$

Here $q_{aa,i}$ and $q_{II,i}$ are the conditional endpoint and integral
variances, and $q_{aI,i}$ is their covariance. In the admitted turn aperture,
$\hat\omega_{c,k}=\hat\omega_{ec,3}^c(t_k+h/2)$ is the signed estimated car-down
body angular rate at the nominal midpoint. The extra residual term is
$-\hat\omega_{c,k}I_{i,k}$, consistent with the integrated zero-target gyro-turn
residual. Its coefficient against the aperture-start error is
$g_{i,k}=-\hat\omega_{c,k}\beta_{a,i}$, stationary variance is
$v_{i,k}=g_{i,k}^2\sigma_{a,i}^2+\hat\omega_{c,k}^2q_{II,i}$, and covariance
with the endpoint axis error is $c_{i,k}=-\hat\omega_{c,k}\sigma_{a,i}^2\beta_{a,i}$.
The OU term is integrated over the actual aperture $h$; the $h^2/T_X$ scaling
applies only to the independent white constraint covariance.

Let $\mathbf E_{T,k}$ embed the two turn rows in the stacked observation vector
(zero for all other rows), $\mathbf A_{a,k}=\mathbf E_{T,k}\operatorname{diag}(g_{i,k})$,
and $\boldsymbol\Phi_{a,k}=\operatorname{diag}(\rho_i)$. Subscript $\mathrm{ref}$
denotes the ordinary joint moments from the common factor. The added likelihood
moments and forecast cross-covariance are

$$
\begin{aligned}
\mathbf C_{za,k+1}^-&=\boldsymbol\Phi_k\mathbf C_{za,k}\boldsymbol\Phi_{a,k}^{\mathsf T},\\
\mathbf C_{ey}&=\mathbf C_{ey,\mathrm{ref}}+\boldsymbol\Phi_k\mathbf C_{za,k}\mathbf A_{a,k}^{\mathsf T},\\
\mathbf S&=\mathbf S_{\mathrm{ref}}+\mathbf A_{y,k}\mathbf C_{za,k}\mathbf A_{a,k}^{\mathsf T}\\
&\quad+\mathbf A_{a,k}\mathbf C_{za,k}^{\mathsf T}\mathbf A_{y,k}^{\mathsf T}
+\mathbf E_{T,k}\operatorname{diag}(v_{i,k})\mathbf E_{T,k}^{\mathsf T},\\
\mathbf C_{ya}&=\mathbf A_{y,k}\mathbf C_{za,k}\boldsymbol\Phi_{a,k}^{\mathsf T}
+\mathbf E_{T,k}\operatorname{diag}(c_{i,k}).
\end{aligned}
$$

These moments enter the original physical-block gates and scalar conditioner.
After the accepted update, the actual navigation gain $\mathbf K$ and
rotation-coordinate reset $\mathbf J$ give

$$
\mathbf C_{za,k+1}^+=\mathbf J(\mathbf C_{za,k+1}^- - \mathbf K\mathbf C_{ya}).
$$

The navigation covariance uses the same augmented $\mathbf S$ and
$\mathbf C_{ey}$ for its correction. The disturbance means and stationary
variances remain fixed. Other accepted observations, including GNSS and
rear-axle velocity, also update the stored cross-covariance when correlated.
A prediction-only batch uses its batched transition and the OU decay over its
total duration. The implementation evaluates the aperture moments and the two
cross-covariance columns without expanding the main covariance to a dense
23-coordinate filter.

The explicit rank-two profile uses the following independent gyro-turn
white intensities and OU parameters:

| Car axis | White intensity (rad²/s) | $\sigma_{a,i}$ (rad) | $T_{a,i}$ (s) |
| --- | ---: | ---: | ---: |
| Forward (X) | $1.19604365\times10^{-5}$ | 0.04911165 | 0.4227031 |
| Right (Y) | $1.6878051\times10^{-5}$ | 0.043211564 | 1.0290558 |

The profile retains one constraint opportunity per ten consumed IMU intervals
(10 Hz at 100 Hz IMU input). Its disturbance likelihood assumes stationary,
finite temporal correlation of the transverse-to-axial rate ratio. A persistent
bank is confounded with mounting tilt and remains unobservable from gyro-turn
observations alone. Transient pitch motion may violate the stationary likelihood.
Covariance consistency depends on the motion envelope and constraint cadence.

## Joint correction

### Check each physical block

Statistical editing tests an observation against its predicted distribution.
For a block $J$, the normalized innovation squared is

$$
\gamma_J=
\Delta\mathbf y_J^{\mathsf T}\mathbf S_{JJ}^{-1}\Delta\mathbf y_J.
$$

A small triangular solve evaluates this quantity without forming an inverse.
GNSS position, GNSS velocity, rear-axle velocity and gyro turn have separate
gates. Each gate uses the original block covariance and residual before any
earlier scalar innovations are applied. A rejected block contributes no rows;
other valid blocks and prediction can proceed.

The largest physical gate has three rows, so `MAX_BLOCK_ROWS` is 3. With full
GNSS and both constraints, up to ten accepted residuals contribute to the
joint covariance. `ObservationBlock<C, M>` holds one physical block while
the gate checks it.

### Condition one scalar innovation at a time

The complete accepted joint gain is mathematically

$$
\mathbf K=\mathbf C_{ey}\mathbf S^{-1}.
$$

The conditioner assembles one triangle for the state and accepted residuals.
For each scalar residual $r$, let $s$ be its conditional variance and
$mathbf c$ its conditional cross-covariance with the state. It applies
$mathbf k=mathbf c/s$ to the residual and updates the state covariance
and the lower triangle for the remaining residuals. Later residuals use
the updated conditional variances and covariances. Each physical gate
uses the original joint distribution, preserving correlations from shared
IMU and process noise and from the supplied GNSS covariance.

There are no measurement-type or alignment-phase gain masks. Every estimated
coordinate uses its complete covariance with the accepted observations. An
explicit `CalibrationPolicy` can instead hold a calibration mean fixed while
retaining its uncertainty and cross-covariances. This is a *considered parameter*:
its complete gain row is zero for every observation, rather than its
measurement sensitivity being removed.

The public `condition` inspection API can return the gain in the original
residual coordinates. The navigation filter accumulates the correction from
the scalar gains as they are applied.

### Inject once and reset rotation errors

For the gain actually applied, a conceptual posterior error factor before
rotation reset for consistent factors of the selected joint moments is

$$
\mathbf L_{\mathrm{err}}=\mathbf L_e-\mathbf K\mathbf L_y.
$$

The correction is added to Euclidean quantities and left-multiplied into both
quaternions. The rotation-error coordinates must then follow that changed
nominal attitude. For either injected rotation vector $\mathbf a$, the reset
uses the full left Jacobian

$$
\mathbf J_l(\mathbf a)
=\mathbf I
+\frac{1-\cos\|\mathbf a\|}{\|\mathbf a\|^2}[\mathbf a\times]
+\frac{\|\mathbf a\|-\sin\|\mathbf a\|}{\|\mathbf a\|^3}
 [\mathbf a\times]^2,
$$

with its continuous limit at zero. Insert these two $3\times3$ blocks into an
otherwise identity reset $\mathbf J$. The stored covariance is

$$
\mathbf P^+
=(\mathbf J\mathbf L_{\mathrm{err}})
 (\mathbf J\mathbf L_{\mathrm{err}})^{\mathsf T}.
$$

The implementation applies the reset to the symmetric posterior covariance
without constructing the intermediate posterior factor. It checks the
computed covariance for finite entries and nonnegative marginal variances.
`NavigationFilter::step` commits each successful correction or covariance
flush atomically; prediction-only steps can leave a pending covariance batch.

### Prediction-only batching

The nominal state advances on every IMU interval. By default, the filter
can defer covariance propagation for up to five prediction-only intervals.
On a flush it evaluates the transition and process-noise quadrature with
the duration-weighted mean IMU input over the pending intervals. This is an
approximation for changing angular rate and acceleration. A stride of one
evaluates covariance on every interval.

A prediction commit or a completed aiding update clears the pending batch.
Aiding, a partial aperture or the interval limit can force an earlier flush.
An observation still uses its own physical aperture and timing. The
vehicle-constraint counter advances on consumed IMU intervals independently
of covariance commits and defaults to a stride of ten.

## Noise and rate semantics

`SpectralDensity<N>` stores a continuous covariance intensity.
`MeasurementCovariance<N>` stores covariance for one physical measurement.
Neither constructor accepts a standard deviation in place of a variance or
performs an unspecified sensor-data-sheet conversion.

| Quantity | Covariance used |
| --- | --- |
| White IMU mean over duration $h$ | $\mathbf Q_I/h$ |
| Per-interval reference: integrated white constraint over $h$ | $\boldsymbol{\mathcal R}_Xh$ |
| The same reference constraint expressed as an average | $\boldsymbol{\mathcal R}_X/h$, after dividing the residual and every factor row by $h$ |
| Sparse representative constraint average | $\boldsymbol{\mathcal R}_X/T_X$, using that family's eligible duration |
| Sparse representative constraint integrated over the selected aperture $h$ | $\boldsymbol{\mathcal R}_Xh^2/T_X$ |
| Bias/clock random-walk increment | Driving intensity integrated through the dynamics |
| One GNSS solution | Supplied per-fix covariance, including correlations; no inter-fix scaling |

For the sparse schedule, the residual and its state/input derivatives still
belong to the selected aperture of duration $h$. If
$\mathbf F_X\mathbf F_X^{\mathsf T}=\boldsymbol{\mathcal R}_X$, the independent
constraint-noise factor is

$$
\mathbf V_X=\frac{h}{\sqrt{T_X}}\mathbf F_X,
\qquad
\mathbf V_X\mathbf V_X^{\mathsf T}
=\boldsymbol{\mathcal R}_X\frac{h^2}{T_X}.
$$

At stride 1, $T_X=h$ and this reduces to the paper's physical-interval covariance.
At a larger stride, the selected interval represents a longer eligible span.
This weighting approximates a continuous constraint penalty when the current
model is representative of that span. It is **not the likelihood of all skipped
observations**, and it does not imply equal total information across strides.
Changing sensitivity, motion, outlier decisions and shared sensor uncertainty
can change the estimate and covariance.

Only the independent constraint-noise columns receive this scaling. The current
IMU mean, latent process noise, their shared cross-covariances and receiver
covariance are not rescaled. Qualify the chosen stride and physical noise profile
against the motion and recordings relevant to the application.

A shorter IMU averaging interval has a noisier mean, while its integrated
velocity contribution becomes smaller. These two changes are accounted for
together; changing sample rate does not justify multiplying receiver covariance
by the new rate.

Allan white-noise and random-walk coefficients can define the corresponding
intensities under the paper's spectral and sampling convention. Bias instability
is not interchangeable with a random-walk intensity or a startup covariance.
See [](../development/recorded-noise-profile.md) for the measured baseline and
its limits.

Holding one measured mean over an interval cannot recover unresolved motion or
noise within it. For white acceleration of intensity $q$, its position
covariance differs from an ideal continuous source by $qh^3/12$ per aperture,
while velocity covariance is $qh$. Tests check that expected difference and
its decrease with shorter intervals. Rate scaling also cannot make sustained
slip, bank, suspension motion or receiver smoothing into independent white noise.

## Failure and support boundaries

A core step is transactional: invalid epochs, noncontiguous intervals,
unsupported duration, invalid input or numerical failure leave its prior
and cadence counters unchanged. Statistical rejection is different: it removes
a physical observation while allowing prediction and other accepted observations.
A rejected scheduled constraint still consumes its opportunity.

The core supports one GNSS solution in an unconsumed interval, associated by
its reported timestamp. The estimated offset remains a measurement-model
parameter. Arbitrary out-of-sequence trajectory replay is outside this core;
the streaming facade provides bounded latency handling described in
[](../runtime-state-and-persistence.md).

The baseline assumes independent accepted receiver errors and a qualified white
approximation for active constraints. The paper also derives a conditional
Gauss–Markov correction model. The current runtime does not implement that
extension or expose a correlation-time setting.

## Find the implementation

| Part of this page | Source |
| --- | --- |
| Nominal/error ordering and injection | [`state.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/state.rs) |
| Heun map, compact derivatives and dense epochs | [`prediction.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/prediction.rs) |
| Physical values and Jacobians | [`measurement/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/sensor_fusion/src/navigation/measurement) |
| Interval association, cadence and atomic commit | [`filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs) |
| Physical block assembly and shared noise sources | [`filter/conditioning.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter/conditioning.rs), [`filter/sources.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter/sources.rs) |
| Runtime covariance propagation, block gates, scalar innovations and reset | [`dense.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/dense.rs) |
| Observation types, diagnostics and general factor-based conditioning | [`estimation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/estimation.rs) |
| Physical noise and configuration types | [`config.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/config.rs) |

Continue with [](initialization.md) to see how the initial distribution is
constructed, or [](../testing.md) to inspect the independent equation and
recording checks.

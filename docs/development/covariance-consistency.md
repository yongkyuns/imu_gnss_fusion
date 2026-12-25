# Covariance consistency

A small trajectory error does not establish that the filter's uncertainty is
correct. The covariance campaign measures errors against independent synthetic
truth and compares their distribution with the covariance reported by the same
production filter. It runs inside the existing `visualizer` tool.

## Run a campaign

Start with the three nominal cases:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-runs 500 --profile-only \
  --consistency-output target/covariance-consistency
```

Run every case, including deliberate model mismatches and automatic startup:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases all --consistency-runs 500 \
  --synthetic-seed 10001 --profile-only \
  --consistency-output target/covariance-held-out
```

Omit `--profile-only` to open the existing **Diagnostics** view. A single case is
usually easier to inspect interactively:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases outage_120 --consistency-runs 500
```

The tool writes `report.json`, `coordinates.csv`, and `summary.md`. JSON retains
full state and block NEES, whitened error moments, 68/95/99% marginal coverage,
Wilson intervals, pre-gate innovations, failure seeds and epochs, and missing
checkpoint counts. CSV contains one row per coordinate per checkpoint. The UI
plots dimension-normalized ensemble NEES, 95% coverage, and actual RMSE divided
by predicted RMS uncertainty.

The default 100 runs are exploratory. Around 500 independent runs give a useful
first estimate of 95% coverage; qualification sample size depends on the
required tolerance and confidence. A small sample commonly yields an
**inconclusive** result. More time samples from the same run do not replace
independent runs.

## What the experiments exercise

| Case | Motion or disturbance | Main purpose |
| --- | --- | --- |
| `propagation` | Stationary, no GNSS or pseudo constraints | Pure uncertainty growth and pending covariance batches |
| `stationary` | Stationary with GNSS | Position/velocity consistency and weakly observable calibration |
| `accel_brake` | Repeated smooth forward acceleration and braking | Accelerometer correction, attitude/force coupling, timing sensitivity |
| `left_turn`, `right_turn` | Constant-speed circles in opposite directions | Axis signs, heading/gyro correction, antenna velocity |
| `figure_eight` | Changing curvature and speed | Joint attitude, bias, mounting, and geometry correlations |
| `outage_120` | Figure eight with GNSS withheld from 30 to 150 s | Drift covariance, pre-reacquisition uncertainty, and recovery |
| `pitch_roll` | Smooth three-axis rotation | Attitude charts and antenna/IMU lever motion in 3D |
| `gnss_correlated` | Correlated position/velocity receiver errors | Complete 6x6 receiver covariance and shared update conditioning |
| `bias_random_walk` | Diffusing accelerometer and gyro biases | Process intensity, bias endpoint truth, and aperture-mean effects |
| `vehicle_constraints` | Ideal planar rear-axle motion with deployment residual noise | Pseudo observations, rear distance, mounting, and shared IMU noise |
| `straight_constraints` | Straight acceleration and braking with NHC | Unobservable rear distance and velocity/mounting covariance without turns |
| `outage_constraints` | Figure eight with NHC during a 120 s GNSS outage | Dead-reckoning uncertainty and the accuracy cost of constraint relaxation |
| `gnss_colored` | Receiver errors with a 5 s correlation time | Detect a false assumption of independent receiver fixes |
| `understated_imu` | Actual IMU noise standard deviation doubled | Positive control for underestimated process uncertainty |
| `bias_gauss_markov` | 20 s bias mean reversion, modeled as a random walk | Distinguish a process-model error from a noise-scale error |
| `slip` | Body heading 7 degrees from the path tangent | Detect invalid rear-axle constraints, including bias absorbed into mounting |
| `slip_qualified` | The same sideslip with invalid pseudo observations withheld | Verify a caller-supplied constraint validity decision |
| `mild_slip` | Body heading 1 degree from the path tangent | Detect mounting covariance failure under small persistent slip |
| `turn_slip` | Rear lateral velocity proportional to yaw rate, with a 0.4 m equivalent point displacement | Detect rear-distance bias and overconfidence when slip resembles a lever correction |
| `heave` | 4 cm vertical chassis oscillation at 0.83 Hz | Exercise temporally correlated vertical NHC residuals |
| `pitch_mismatch` | Body pitched 2 degrees from the planar path tangent | Persistent vertical residual that can be absorbed into mounting pitch |
| `turn_slip_heave` | Yaw-correlated slip together with vertical heave | Separate lateral and vertical constraint responses to simultaneous disturbances |
| `colored_nhc` | Stationary stochastic rear-point lateral and vertical velocities | Matched Gauss-Markov residual model and joint covariance |
| `colored_nhc_outage` | Same colored rear velocities during a 120 s GNSS outage | Colored-residual dead reckoning and covariance growth |
| `graded_road`, `graded_road_outage` | Variable 3D road grades and banking with matched OU rear velocities | Mount, attitude and residual consistency under real roll/pitch motion |
| `bumpy_road`, `bumpy_road_outage` | Graded road plus occasional 4–6 cm chassis heave and transient pitch/roll | Sensitivity to short nonstationary suspension motion |
| `startup` | Rest, smooth acceleration, then turning | Public buffering, automatic initialization, readiness, and prior construction |

All ordinary known-prior cases use the full 21-coordinate state, nonzero
mounting, antenna height, rear distance, clock offset, and sensor biases. They
include calibration states that remain weakly observable: lack of excitation
should preserve uncertainty, not manufacture confidence.

The model contract is recorded for every case. The ideal constraint case is
**not** a matched chi-square null: its physical constraint residual is exactly
zero while the deployment filter deliberately assigns residual variance.
Likewise, startup and deliberate mismatch cases must not be summarized as if
they were independent draws from a correct Gaussian posterior.

## Independent truth and timing

The trajectory generator evaluates continuous analytic position, velocity,
acceleration, orientation, angular rate, and angular acceleration in double
precision. IMU, antenna, and rear-axle kinematics come from one rigid body. The
sensor equations include Earth rotation, effective J2 gravity, Coriolis, and
both tangential and centripetal lever acceleration. They do not call the
production prediction or observation functions.

Each IMU observation is a quadrature mean over its full physical aperture.
White-noise intensity `Q` therefore gives aperture-mean covariance `Q / dt`.
Each GNSS fix uses an independent per-fix covariance `R`, without IMU-rate
scaling. The correlated GNSS case supplies cross-covariance between receiver
position and velocity to the navigation core.

A receiver timestamp is physical acquisition time plus the true clock offset.
Known-prior fixes occur near the middle of their IMU apertures, with a small
Gaussian clock prior that tests local estimation. This does not qualify
arbitrarily large initial clock errors. Timing retries are counted separately
from ordinary statistical rejection.

The bias simulator exposes constant, random-walk, Gauss-Markov, and independent
aperture-held processes. Brownian and Gauss-Markov processes jointly generate
the bias at the start, its aperture mean, and its endpoint. The filter's bias
states are **corrections added to the input**, so their truth is the negative of
the physical sensor bias. White sample noise is not bias truth.

The existing command-based synthetic generator also retains both start and end
truth, respects `gps_visible`, and uses the internal simulation frequency when
oversampling. Its timestamps and bias histories can therefore be inspected
without shifting an error against the wrong covariance epoch.

## Correct error coordinates

The error vector has 21 coordinates:

1. ECEF position and velocity: six coordinates.
2. Sensor attitude: three left rotation errors in ECEF.
3. Accelerometer and gyro corrections: six coordinates in sensor axes.
4. Sensor-to-car mounting: three left rotation errors in car axes.
5. Clock offset, antenna height, and rear distance: three scalars.

For either rotation, the residual is

```{math}
\delta\theta = \operatorname{Log}(C_{\mathrm{true}} C_{\mathrm{estimate}}^T).
```

Quaternion component differences and Euler angle differences are not valid
substitutes for this covariance chart. State and covariance are captured after
correction injection and chart reset, at the same physical epoch. No fitted
trajectory alignment is applied before scoring.

Car attitude is also scored separately in the fixed NED frame. Its covariance
retains the sensor-attitude/mounting cross terms through
`delta_theta_nc = C_ne delta_theta_es - C_nc delta_psi_cs`. Adding the two
diagonal attitude variances would discard these correlations and can give a
misleading uncertainty for the orientation users actually consume.

`NavigationFilter::snapshot()` and `SensorFusion::navigation_snapshot()` expose
the complete state and covariance. A pending covariance batch is forecast into
local output storage without committing or splitting the live batch. Reading a
snapshot cannot change the filter's later trajectory. Public `solution()` now
uses that same current-epoch covariance for its coordinate transformation.
This preserves the configured batch approximation. The runtime's existing
health metrics still read the last materialized covariance, so they can briefly
differ from the forecast public output during a pending batch.
Forecasting a pending batch performs covariance work on demand. Applications
should request full snapshots at the rate they need; this change is not a claim
of zero additional CPU cost for covariance reads on embedded hardware.

The streaming observer runs after every committed physical interval, including
multiple buffered intervals released by one call and the final trip drain.
Statistics are collected before plot decimation. The default embedded build
stores no observer or history. The tools enable `diagnostic-innovations` to
retain pre-gate residuals and their Cholesky factors; those fields and collection
work are absent from the default embedded build.

Startup records initialization and readiness events even if a later operation
fails. A recoverable `ObservationTooLate` event drops one receiver fix; the
adapter records it and continues consuming buffered IMU intervals, including a
second final drain when necessary. Other input, numerical, or covariance errors
remain failed runs. Timing-window retries and late-fix rejections are distinct
counters and must not disappear into an accepted-only innovation population.
For a late-fix event, `input_epoch_s` records the API call that detected the
rejection, not the dropped fix's acquisition time.

## Statistical interpretation

For a state error `e` and matching covariance `P`, the squared Mahalanobis error
is

```{math}
\epsilon = e^T P^{-1} e.
```

The report divides ensemble mean NEES by dimension, so the matched Gaussian
reference is one. Each state block uses its **marginal** covariance. Inverting a
block of the full precision matrix would instead test a conditional error and
answer a different question.

At each fixed checkpoint, independent seeds provide the degrees of freedom for
the chi-square reference interval. Multiple checkpoints from one run are not
pooled as independent observations. The stated 95% intervals are pointwise:
with many states, checkpoints, and scenarios, some excursions are expected even
under a correct model. They are diagnostics, not a suite-wide 95% certificate.

Marginal coverage is evaluated at 68.27%, 95%, and 99% Gaussian intervals. The
95% engineering criterion uses a declared 92–98% acceptance range and Wilson
confidence intervals. A confidence interval fully inside the engineering range
passes that marginal criterion; overlap is inconclusive. Missing runs cannot
produce an unconditional coverage pass. This criterion alone says nothing about
cross-correlation, tail shape, or innovation independence.

The mean error, normalized mean error, and the full second moment of whitened
errors expose bias and missing cross-covariance. Covariances are factored after
unit scaling in double precision. Tiny floating-point antisymmetry is measured
and symmetrized within a declared tolerance; negative pivots are never hidden
with jitter or diagonal inflation. Failure seed, epoch, and reason remain in
the report.

Innovation diagnostics include rejected blocks. They are original physical
marginals, so summing block NIS values is not a valid joint test when blocks
share noise. Pooled innovation means and lag products are descriptive; no
confidence interval treats all correlated epochs as independent trials. Strong
lag products despite plausible innovation magnitude are evidence that a white
measurement model is inadequate.

## Tuning and regression workflow

First require the generator, known-prior, and matched-noise cases to behave
sensibly. An epoch, sign, chart-reset, or process discretization error is a code
problem; changing `Q` or `R` is not a sound repair.

Then vary one physical assumption at a time:

```bash
# The understated_imu truth has twice the nominal white-noise standard deviation.
# Restore the matching assumed intensity by multiplying sigma by two (Q by four).
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases understated_imu \
  --consistency-imu-noise-scale 2 --consistency-runs 500 --profile-only \
  --consistency-output target/covariance-imu-corrected

# Inspect the deployment covariance batching with the same independent seeds.
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases figure_eight,outage_120 \
  --consistency-covariance-stride 5 --consistency-runs 500 --profile-only \
  --consistency-output target/covariance-stride-5
```

`--consistency-pseudo-stride` tests the constraint cadence, and
`--synthetic-imu-hz` changes the physical sampling rate. Compare model contract,
state blocks, coverage, and innovation structure as well as trajectory RMSE.
Strides need not produce identical nonlinear trajectories; they should retain
appropriate uncertainty within the approximation's valid motion regime.

### Rear-axle constraint sensitivity

Compare the same independent seeds under exact rear-point motion, persistent
sideslip, yaw-correlated slip and chassis heave:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases vehicle_constraints,mild_slip,turn_slip,heave \
  --consistency-covariance-stride 5 --consistency-runs 500 --synthetic-seed 10001 \
  --profile-only --consistency-output target/covariance-nhc
```

Repeat with `--consistency-rear-axle-y-noise-scale 0.25` and
`--consistency-rear-axle-z-noise-scale 0.25` to reduce standard deviations by a
factor of four (intensities by sixteen). The axes can be scaled independently.
`--consistency-disable-rear-axle` withholds both rear-velocity rows while retaining
applicable gyro-turn observations. `slip_qualified` withholds both families.
Compare each coordinate's normalized second moment, bias and marginal coverage,
alongside joint and block NEES. A plausible full-state NEES can conceal severe
overconfidence in a single calibration state.

### Motion-conditioned NHC weighting

The diagnostic campaign can independently adapt lateral and vertical NHC
intensities with `--consistency-adaptive-nhc-y` and
`--consistency-adaptive-nhc-z`. For each selected observation it adds the
following excess intensities to the configured diagonal baseline:

$$
\begin{aligned}
Q_y^{\mathrm{extra}} &= 2\tau_y[(v\sigma_\beta)^2+(\omega_z\sigma_\ell)^2],\\
Q_z^{\mathrm{extra}} &= 2\tau_z[(v\sigma_\theta)^2+(\omega_y\sigma_\ell)^2]
 + 2\tau_h(T_h a_z)^2.
\end{aligned}
$$

Here $v$ is estimated horizontal car speed, $\omega_y,\omega_z$ are corrected
car angular rates and $a_z$ is estimated car-vertical inertial acceleration.
The candidate uses $\sigma_\beta=2^\circ$, $\sigma_\theta=1^\circ$,
$\sigma_\ell=0.5$ m, $T_h=0.2$ s and $\tau_h=0.5$ s. Persistent-motion
correlation times $\tau_y$ and $\tau_z$ default to 10 and 5 s, with CLI
overrides `--consistency-nhc-lateral-correlation-s` and
`--consistency-nhc-vertical-correlation-s`. Excess intensity is exponentially
smoothed with a 0.5 s time constant using completed IMU apertures. A weight for
an aperture is determined from preceding samples and estimates, without using
that aperture's NHC innovation or the simulated truth.

These quantities are trial physical scales. The factor $2\tau\sigma^2$ is the
integrated covariance of an exponentially correlated residual used in a white
approximation. Persistent biases and motion-dependent state correlations can
still invalidate this approximation. The campaign records min, RMS and max
per-opportunity independent observation sigma for each axis. The full production
conditioner uses the selected intensity through a diagnostic-only override.
The comparison applies to known-prior core cases, while automatic startup uses
its separate fixed-weight streaming experiment.

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite \
  --consistency-cases straight_constraints,vehicle_constraints,mild_slip,turn_slip,slip,heave,pitch_mismatch,turn_slip_heave,outage_constraints \
  --consistency-covariance-stride 5 --consistency-runs 500 --synthetic-seed 20001 \
  --consistency-adaptive-nhc-y --consistency-adaptive-nhc-z \
  --profile-only --consistency-output target/covariance-adaptive-nhc
```

Repeat with neither flag, with each flag independently, and with longer
correlation times. Compare the all-state statistics at fixed checkpoints during
the GNSS outage, together with absolute tracking error. A larger covariance can
be consistent while the navigation accuracy deteriorates.

### Gauss-Markov rear-velocity states

The diagnostic core can augment the 21 navigation errors with lateral and
vertical rear-point velocity residuals $s_y,s_z$. Each scalar follows a
stationary zero-mean Ornstein–Uhlenbeck process with stationary variance
$\sigma_s^2$ and correlation time $\tau$. For a physical IMU aperture of length
$h$, its end-state and integrated residual satisfy

$$
\begin{aligned}
s(h)&=\phi s(0)+\eta, & \phi&=e^{-h/\tau},\\
\int_0^h s(t)\,dt&=b s(0)+\xi, & b&=\tau(1-\phi),\\
\operatorname{Var}(\eta)&=\sigma_s^2(1-\phi^2),\\
\operatorname{Cov}(\eta,\xi)&=\sigma_s^2\tau(1-\phi)^2,\\
\operatorname{Var}(\xi)&=2\sigma_s^2\tau\left[h-2\tau(1-\phi)
+\tfrac{\tau}{2}(1-\phi^2)\right].
\end{aligned}
$$

The Gauss-Markov likelihood subtracts the integrated residual from the
existing integrated rear-velocity observation. The end state and this integral
share their exact OU process-noise factor. The full joint update preserves
cross-covariance with all navigation errors, including the rotation-chart
reset. During unobserved batches, the residual covariance and cross-covariance
are forecast over the elapsed batch duration. The public navigation covariance
is the leading 21-coordinate marginal of the enlarged joint covariance.

The synthetic colored-velocity cases generate independent stationary physical
OU samples at half-aperture spacing (0.2 and 0.1 m/s stationary standard
deviations, 10 and 5 s correlation times). Interpolated ECEF velocities are
integrated and differentiated to obtain consistent GNSS position, velocity,
and IMU acceleration. Gyro-turn observations are withheld in these cases to
isolate NHC. The physical truth parameters remain fixed when assumed residual
parameters are varied. The carrier trajectory and sensor priors are the same
as in the known-prior campaign.

The graded-road cases extend the carrier into three dimensions. The car
forward direction follows the 3D path tangent, with bank angle up to
approximately 3.5° and pitch up to 3.6°. The colored rear velocities retain
the same OU parameters and are expressed in the moving car frame. The
bumpy-road cases add localized 4–6 cm vertical displacement pulses,
transient pitch/roll responses and up to 1.39 m/s² additional vertical
acceleration. Angular rates, angular accelerations, and the position,
velocity and specific force at each sensor are derived consistently
from the same rigid-body motion. The disturbance is physical rather
than an added pseudo-measurement noise term. Gyro-turn constraints are
withheld because transverse angular rates are legitimate on these roads;
the bumpy cases use the usual innovation gates.

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases colored_nhc,colored_nhc_outage \
  --consistency-gauss-markov-nhc --consistency-covariance-stride 5 \
  --consistency-runs 500 --synthetic-seed 40001 --profile-only \
  --consistency-output target/covariance-gauss-markov-nhc
```

The assumed stationary standard deviations and correlation times are separately
configurable with `--consistency-gm-lateral-std-mps`,
`--consistency-gm-vertical-std-mps`, `--consistency-gm-lateral-correlation-s`,
and `--consistency-gm-vertical-correlation-s`. The independent white remainder
is configured by `--consistency-gm-white-std-mps` as the standard
deviation averaged over a 0.1 s reference interval. Its default of
0.01 m/s corresponds to a spectral intensity of $10^{-5}$ m²/s.
For represented duration $T$, the per-opportunity variance is $R/T$,
where $R$ is this fixed intensity. Changing the NHC cadence therefore
preserves the physical white-noise density. The diagnostic flag
`--consistency-gm-per-update-white-remainder` selects the earlier
per-opportunity standard deviation convention.
`--consistency-consider-rear-distance` holds
the rear-distance mean while retaining its uncertain installation prior and
joint cross-covariances. `--consistency-gyro-white-noise-scale` scales true and
assumed gyro noise together for sensitivity studies. Each checkpoint retains
full 23-coordinate NEES, residual marginal statistics, and the established
21-coordinate coverage, bias and block NEES. The 23-coordinate implementation
is selected explicitly in the host diagnostic campaign; streaming startup and
embedded defaults use the original profile.

#### Independent geometry sensitivity

With a rear lever $[-L,0,0]^T$, the transverse observation contains
$[-\omega_z L,\omega_y L]^T$. Its instantaneous rear-distance Jacobian and
innovation therefore share the same gyro noise. Even in straight driving,
the expected product of the noisy Jacobian and innovation contains
$-L(\operatorname{Var}(n_z)+\operatorname{Var}(n_y))$. This produces
false distance information and a negative estimation bias.

The diagnostic Gauss-Markov model evaluates the distance Jacobian using a
separate physical rate forecast. It uses completed IMU aperture means,
excluding apertures used for NHC or GNSS updates. For the single-window
affine fit, with aperture durations $h_i$ and
midpoints $t_i$, define $W=\sum h_i$, $\bar t=\sum h_it_i/W$, and
$M_2=\sum h_i(t_i-\bar t)^2$. The white rate-error covariance of the fit
at the next aperture midpoint $t_*$ is

$$
Q_\omega\left(\frac{1}{W}+\frac{(t_*-\bar t)^2}{M_2}\right).
$$

The one-sample fit uses the constant-rate estimate and variance
$Q_\omega/W$. Repeated short fits can still introduce artificial
high-frequency variations in the distance regressor. The default
uses a bounded history of up to 256 samples and 1.2 s, preferentially
retaining a quadratic polynomial on the longest support that passes
the lack-of-fit test. When that model is inadequate, the constant,
affine and quadratic candidates on successively halved support
windows provide a minimum-white-variance fallback. Retaining polynomial
order and support when credible reduces changes in the rate regressor
caused solely by fit selection. Each fit uses duration-weighted least squares, with its
residual sum of squares tested against the known gyro white intensity
and a three-standard-deviation upper chi-square approximation.
The forecast covariance is $Q_\omega(M^{-1})_{00}$, where
$M=\sum_i h_i b_i b_i^T$ and $b_i$ is the polynomial basis evaluated
relative to the target aperture midpoint. The single-window affine
fit is the fallback when history is insufficient or no candidate
passes the lack-of-fit test.

Pitch and yaw are qualified independently if the magnitude
of the estimated physical rate exceeds three times the sum of the
projected prior state and rate-fit standard deviations. Unresolved axes
contribute zero direct distance sensitivity. The mounting Jacobian is
evaluated at the predicted rear transverse velocity and fitted rate,
using $-[v_R]_\times+[\omega]_\times[r]_\times$. The integrated
measurement residual and its common IMU and OU noise factors retain
the original physical aperture.

The correction requires a pseudo stride greater than one to provide
unused gyro apertures. The reference 100 Hz IMU, stride-ten NHC campaign
provides approximately 90 ms of new rate samples per opportunity. Higher
NHC rates require separate covariance qualification. The
flags `--consistency-gm-raw-distance-jacobian` and
`--consistency-gm-raw-mount-jacobian` select the instantaneous
linearizations for paired controls. `--consistency-gm-local-rate-fit`
selects the original single-window rate forecast.
`--consistency-gm-adaptive-rate-fit` selects the earlier variable-order,
one-second history fit.

#### Rotational error transport

Mounting roll rotates the two physical rear transverse residuals.
For a longitudinal rear lever, a roll perturbation $\delta\theta_x$
and simultaneous residual change $J\hat{s}\delta\theta_x$ leave the
instantaneous constraint unchanged, where
$J=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$. With an additive residual
error, correcting the residual mean changes this unobservable direction
without transporting its covariance. Repeated NHC updates can therefore
introduce spurious mounting-roll information.

The joint correction is retracted in the error coordinate
$e_s=R_x(-\delta\theta_x)s_{\mathrm{true}}-\hat{s}$, with
$R_x$ interpreted as the two-dimensional transverse rotation.
For a linearized additive correction $\Delta s$, the new mean is

$$
\hat{s}^{+}=R_x(\Delta\theta_x)
\left(\hat{s}^{-}+\Delta s-J\hat{s}^{-}\Delta\theta_x\right).
$$

After the usual SO(3) mounting reset $A=J_l(\Delta\theta)$, the two
transverse rows of the covariance map are given by

$$
\delta s^{+}=R_x\delta s+
\left(J\hat{s}^{+}-R_xJ\hat{s}^{-}\right)e_x^TA^{-1}\delta\theta^{+}.
$$

The full covariance congruence transports the transverse residual error
and its cross-covariances back into physical additive car-axis coordinates.
The residual transition retains the physical, potentially anisotropic
OU parameters; genuine roll information from receiver geometry or
differences in residual dynamics remains available.

Mounting pitch and yaw likewise mix the forward IMU velocity
$u=e_x^T C_{ce}v_e$ into the two transverse residuals. Their velocity
contribution to the mounting sensitivity is

$$
B(u)=\begin{bmatrix}0&0&u\\0&-u&0\end{bmatrix}.
$$

At higher NHC rates, corrections to the nominal velocity can create
high-frequency variation in this regressor. The estimator instead
maintains a continuous longitudinal speed forecast for the mounting
linearization. The physical forward acceleration is obtained from
the change in forward velocity across completed prediction-only IMU
apertures. Its white-noise intensity follows from the existing IMU
spectral density $Q$:

$$
q_u=d_u Q d_u^T,\qquad
d_u=\begin{bmatrix}e_x^T C_{cs}&e_x^T[v_c]_\times C_{cs}\end{bmatrix}.
$$

The same bounded history is used for a duration/variance-weighted
quadratic acceleration fit, subject to the white-noise lack-of-fit
test. Its integral advances the speed forecast continuously between
corrections, with extrapolation limited to half the fit support.
Unqualified motion uses the physical inertial prediction. An accepted
GNSS correction reanchors the speed forecast to the updated navigation
state. NHC corrections do not directly reanchor the forecast.

Corrections to estimated forward speed change the coupled
mounting/residual direction. The full transverse error coordinate is

$$
e_s=R_x(-\delta\theta_x)
\left(s_{\mathrm{true}}-B(u_{\mathrm{true}})\delta\theta\right)-\hat{s}.
$$

The correction retracts the residual using the forward-speed reference
before and after an accepted correction:

$$
\hat{s}^{+}=R_x(\Delta\theta_x)
\left(\hat{s}^{-}+\Delta s-J\hat{s}^{-}\Delta\theta_x
-B(\hat u^{-})\Delta\theta\right)+B(\hat u^{+})\Delta\theta.
$$

Its covariance congruence includes the change of $B$ between the prior
and posterior references, the mounting-chart reset, and the derivative
of the corrected navigation speed when GNSS reanchors the reference.
This carries the correlated mounting error through a speed correction.
The physical propagation and OU transition retain genuine geometry
excitation. This reset applies when NHC is accepted and when GNSS
reanchors an already active NHC speed reference. The diagnostic
`--consistency-gm-roll-only-residual-reset` reproduces the prior
roll-only coupling; `--consistency-gm-instant-speed-regressor`
selects the instantaneous nominal vehicle forward speed.

The same issue occurs in the NHC dependence on ECEF velocity and
attitude: rotating both by the same ECEF rotation preserves their
body-frame velocity. The diagnostic update retracts the velocity using
$e_v=R(\delta\theta_e)^T v_{\mathrm{true}}-\hat v$ and applies the
velocity-row map

$$
\delta v^{+}=R\delta v+
\left(R[\hat v^{-}]_\times A^{-1}-[\hat v^{+}]_\times\right)
\delta\theta_e^{+},
$$

with $R=R(\Delta\theta_e)$ and $A=J_l(\Delta\theta_e)$.
This velocity transport is applied when the body-frame rear-velocity
constraint is accepted. Absolute GNSS-only updates use the additive
velocity reset.
The reported navigation covariance
continues to use additive ECEF velocity and left attitude errors.
These resets change the local error coordinates and carry their joint
covariances through mean corrections. The physical process and
measurement noise factors retain their specified intensities.
For paired controls,
`--consistency-gm-additive-residual-reset` and
`--consistency-gm-additive-velocity-reset` select the additive resets.

### Height estimation under weak excitation

The matched doubled-noise experiment can have a plausible full-state NEES and
still develop a biased height estimate. In planar motion, the true transverse
angular rate is zero, so antenna velocity provides no real height excitation.
The height Jacobian nevertheless contains the noisy measured rate. The same
noise also appears in the residual. A simplified mean correction is

```{math}
H_h \simeq n,\quad r \simeq -hn+v,\quad
E[\Delta h] \simeq -P_h h E[n^2]/S.
```

The ordinary shared-IMU-noise covariance is already included. This effect comes
from the random sensitivity and its correlation with the residual at the
first-order linearization. Inflating covariance alone does not remove a biased
mean. An isolated production-model diagnostic and the ensemble results are
described in [the measured findings](covariance-results.md).

Use the existing consider-state policy to keep the installation height and its
uncertainty when the motion does not warrant estimating it:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases understated_imu \
  --consistency-imu-noise-scale 2 --consistency-consider-height \
  --consistency-runs 500 --synthetic-seed 10001 --profile-only \
  --consistency-output target/covariance-height-held-out
```

The corresponding production setting is
`config.filter.calibration.antenna_height = false`. This retains uncertainty
and correlations; it does not declare the installed height exact. A considered
constant height's coverage remains that of its initial prior, so this experiment
checks that unsupported corrections stop. It does not demonstrate that the
filter learned the true height. Sustained physical pitch/roll excitation and a
justified angular-rate likelihood need separate qualification before enabling
height learning in that operating regime. The campaign does not change the
production profile's default calibration policy.

Persistent colored GNSS errors call for receiver error-state modeling, physical
quality handling, or defensible thinning/correlation-aware uncertainty. A
single `R` scale does not reproduce their time structure. Invalid vehicle
constraints require a trustworthy validity policy or an explicit residual
model. A wrong constraint can be absorbed into mounting or bias while ordinary
GNSS innovations still look acceptable.

Tune a small set of physically meaningful noise and prior parameters, then
validate on new seeds and held-out maneuvers. Synthetic consistency establishes
what follows from the specified sensor and vehicle model. Field qualification
still needs representative sensor characterization and independent reference
truth.

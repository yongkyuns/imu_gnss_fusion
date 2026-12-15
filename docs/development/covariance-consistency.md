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
| `figure_eight_pitch_roll` | The same reference translation and yaw with sustained roll/pitch | Paired planar/3D height-learning and attitude-coupling contrast |
| `outage_120` | Figure eight with GNSS withheld from 30 to 150 s | Drift covariance, pre-reacquisition uncertainty, and recovery |
| `pitch_roll` | Smooth three-axis rotation | Attitude charts and antenna/IMU lever motion in 3D |
| `gnss_correlated` | Correlated position/velocity receiver errors | Complete 6x6 receiver covariance and shared update conditioning |
| `bias_random_walk` | Diffusing accelerometer and gyro biases | Process intensity, bias endpoint truth, and aperture-mean effects |
| `vehicle_constraints` | Ideal planar rear-axle motion with deployment residual noise | Pseudo observations, rear distance, mounting, and shared IMU noise |
| `gnss_colored` | Receiver errors with a 5 s correlation time | Detect a false assumption of independent receiver fixes |
| `understated_imu` | Actual IMU noise standard deviation doubled | Positive control for underestimated process uncertainty |
| `bias_gauss_markov` | 20 s bias mean reversion, modeled as a random walk | Distinguish a process-model error from a noise-scale error |
| `slip` | Body heading 7 degrees from the path tangent | Detect invalid rear-axle constraints, including bias absorbed into mounting |
| `slip_qualified` | The same sideslip with invalid pseudo observations withheld | Verify a caller-supplied constraint validity decision |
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
Known-prior fixes default to the middle of their IMU apertures, with a small
Gaussian clock prior that tests local estimation. An explicit acquisition phase
can retain common receiver epochs across IMU rates. This does not qualify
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

### Separate noise, excitation, and sampling rate

The following controls distinguish a physical noise-model error from a noisy
measurement sensitivity or insufficient excitation. They affect the host
campaign and add no state or history to the embedded filter.

| Control | Meaning |
| --- | --- |
| `--consistency-imu-white-noise both\|gyro-only\|accelerometer-only` | Select the active white-noise family in both truth and filter intensity; bias priors remain present |
| `--consistency-physical-imu-noise-scale` | Scale physical IMU standard deviation independently of the assumed scale; `understated_imu` retains its additional factor of two |
| `--consistency-gnss-phase-s` | Physical acquisition time before each half-second boundary; must lie strictly inside the final IMU aperture |
| `--consistency-duration-s` | Override the selected cases' physical duration in whole seconds |
| `--consistency-roll-pitch-amplitude-scale` | Scale the sinusoidal 0.1 rad roll and 0.15 rad pitch amplitudes in tilted cases |
| `--consistency-position-only` | Omit GNSS velocity through the existing unavailable-velocity interface; retain position and the same generated receiver noise |

For example, compare planar and tilted motion with matched, doubled noise:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --profile-only \
  --consistency-cases figure_eight,figure_eight_pitch_roll \
  --consistency-runs 500 --synthetic-seed 30001 --synthetic-imu-hz 100 \
  --consistency-physical-imu-noise-scale 2 --consistency-imu-noise-scale 2 \
  --consistency-gnss-phase-s 0.0025 --consistency-duration-s 600 \
  --consistency-roll-pitch-amplitude-scale 3 \
  --consistency-output target/covariance-height-long
```

Repeat at 50 and 200 Hz with the same continuous intensities. The common phase
keeps GNSS epochs fixed, but is not the aperture midpoint at every rate. IMU
sample variance changes as `Q / dt`; samples at different rates represent
different apertures and are not the same noise realization. At a fixed rate,
all six white-noise draws are retained when a family is disabled, so policy and
noise-family comparisons preserve paired streams. The position-only control
also retains all six receiver draws. It diagnoses the effect of velocity
observations; it is not a recommendation to discard valid receiver velocity.

The report records effective physical and assumed IMU intensities, acquisition
phase, and noiseless height-excitation indicators. Transverse angular-rate RMS
and change of the height-axis direction describe the trajectory's sensitivity;
they are not full-state observability certificates.

The phase condition concerns physical acquisition time. The sampled or estimated
clock offset must also place the fix inside its selected aperture. An unsupported
initial offset fails that run; a correction-window retry is counted separately.
Duration overrides preserve maneuver timing: the outage window remains
30–150 s, so a shortened run may omit part of the outage or its recovery.
Automatic motion initialization requires receiver velocity. A position-only
startup run may consume its whole stream without producing navigation; inspect
the availability and missing-checkpoint counts as well as completed runs.

Known-prior cases retain each seed's initial and final height error and
variance in `height_learning`, including explicit missing endpoints on failed
runs. Compare actual error reduction with variance contraction. Regressing final
error on initial error and comparing paired mean-squared errors distinguishes
learning from preservation of an uncertain prior. A considered height has an
unchanged error, while covariance contraction alone does not establish useful
learning. Automatic startup has a different initialization population and is
not included in these paired endpoint records.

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

The [follow-up height study](height-learning-study.md) exercises that physical
excitation and longer durations. It reports both successful error reduction and
remaining covariance failures, including a rejected position-supported gain
prototype and mounting-tilt overconfidence.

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

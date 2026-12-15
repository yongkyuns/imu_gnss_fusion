# Angular acceleration, covariance, and motion-prior mismatch

Research date: 2026-12-15. This is a host-side follow-up to
[joint_rate_findings.md](joint_rate_findings.md), based on the calibration-noise
research branch. Production navigation behavior and default tuning are unchanged.
The research branch is intended for review and remains unmerged.

Height is the installed GNSS antenna height above the IMU, distinct from
navigation altitude. Signed error is truth minus estimate. Positive induced
height error means the estimated height moved downward.

## What the evidence establishes

The earlier production-filter investigation identified false antenna-height
learning when noisy angular rate enters receiver lever-arm velocity. The same
random rate appears in both measurement sensitivity and residual. Retaining
its first-order common-noise covariance does not remove that dependence in a
nonlinear rate/height product. The previous joint-rate intervention sharply
reduced this behavior without changing sensor-noise assumptions; its complete
controls and limitations remain in [joint_rate_findings.md](joint_rate_findings.md).

The previous rate-only reference had a demonstrated motion-model defect: it
lagged changing turns. An unfitted scalar calculation explained more than
99.8% of the squared ensemble-mean rate-error pattern in the two recorded
maneuvers. That result concerned systematic mean tracking error; it did not
explain every individual error or all residual calibration uncertainty.

The new reference adds angular acceleration and retains the covariance of the
gyro aperture average, endpoint rate, acceleration, and navigation together.
Independent linear-Gaussian checks agree with the implemented conditioning.
Matched nonlinear trials give aggregate scores close to their Gaussian
references, but the study explicitly checks individual coordinates and
correlated directions rather than declaring success from the aggregate alone.

The maneuver sweep exposes another important distinction. Too little motion
process noise causes rate undercoverage. A large process intensity avoids
those rate flags but introduces planar height drift. An independent exact
likelihood experiment demonstrates that a wrong motion prior can cause false
height learning without any EKF approximation. Increasing process noise is
therefore not a general way to make calibration uncertainty conservative.

These results support a physically better motion model and measured tuning.
They do not justify a covariance floor, blanket inflation, or an arbitrary
height gain mask. They also do not establish unrestricted production covariance
qualification. Numerical integration at extreme matched rates, real sensor
bias evolution, vehicle pseudo observations, startup, and embedded cost remain
separate requirements.

## Implemented reference

The 21 navigation errors are augmented with three latent noiseless raw gyro
rates and three angular accelerations. With the existing additive gyro
correction `b_omega`, physical inertial sensor rate is `omega = u + b_omega`.
The motion law is

\[
du=\alpha\,dt,\qquad d\alpha=\sqrt{q_j}\,dW.
\]

The gyro measures the average of `u` over a physical aperture, with sensor
variance `Q_g/T`. It is consumed once. The exact common process factors retain
the correlation of the aperture average with endpoint rate, acceleration, and
an interior receiver observation. One accelerometer aperture error is retained
through numerical subdivisions. A receiver-time clone, a common forecast
linearization, conditional innovation adjustment, and one endpoint injection
and reset preserve the navigation/motion cross covariance.

The receiver time-offset derivative includes angular acceleration. If
`omega_e = C*omega - Omega_e`, then
`d omega_e/dt = C*alpha + omega_e cross Omega_e`. Omitting this term would
misrepresent lever-point acceleration while the turn rate changes.

[rate_acceleration_model.md](rate_acceleration_model.md) gives the equations,
coordinate conventions, exact aperture kernels, and implementation limits.
The six motion coordinates would add 153 packed f32 scalars including means,
or 612 bytes. That is an algebraic persistent-storage count, not the memory or
runtime of this dense host reference and not an embedded qualification result.

## Controlled populations and numerical qualification

Sensor intensity is held fixed at `Q_g = 4e-7 rad²/s` and
`Q_a = 4e-4 m²/s³`, with 100 Hz IMU and independent 2 Hz GNSS. Physical fixes
precede the half-second boundary by 2.5 ms. The three jerk intensities were
declared before host results: `1e-4`, `0.0031622776601683794`, and `0.1 rad²/s⁵`.
They are motion parameters, not sensor-noise estimates.

Matched trials draw true navigation about a fixed nominal reference. Initial
physical rate and acceleration are independent N(0,I), independently of
navigation. A fixed sensor-frame force command is chosen before the draws.
Independent f64 RK4 truth uses exact Gaussian motion endpoint/integral draws
on a 4 kHz mesh. Its paired 2 kHz comparison uses the same Brownian functionals
and gyro averages. The omitted within-cell bridge variation is an explicit
truth approximation; observed mesh convergence is not an analytic bound.

The matched motion prior is deliberately broad. Its per-axis rate variance is
`1 + t² + q_j*t³/3`, so five-second rates can be much greater than vehicle
rates. No extreme draw is discarded as an outlier.

The initial eight-seed numerical gate rejected both two and four subdivisions:
the largest state change against eight was 0.14614 and 0.03038 reported sigma.
A separately frozen 8/16/32 extension chose eight for those eight seeds, with
maximum change 0.007655 sigma and normalized covariance change 0.00015684.
Thresholds and physical settings were unchanged.

The full 128-seed population subsequently exposed faster rotations. A paired
eight-versus-32 check of both endpoint jerk densities retained all 1,536
checkpoints. Thirty exceed the original 0.02-sigma state-sensitivity limit;
the worst is 0.058159 sigma. Maximum differences are in attitude, with some
clock differences also above the limit. The largest normalized covariance
change is 0.001843, below its 0.01 limit. All truth, pairing, and population
checks pass. Eight subdivisions are therefore not globally numerically
qualified for that larger matched population; 32 is a comparison reference,
not an independently converged oracle.

The actual height differences are much smaller: at most 0.007782 sigma over
the paired population. This distinction matters when attributing a particular
statistical flag. The held-out vehicle maneuvers retain the frozen provisional
candidate and are explicitly conditional stress evidence, not a waiver of the
broader numerical limitation.

## Matched stochastic results and independent replication

The independent scalar rate/acceleration reference uses 500 seeds per density.
Final two-state NEES per dimension is 0.95626, 0.99651, and 1.06336. Its final
rate/acceleration marginal coverages range from 95.4% to 96.4%. These validate
the declared linear-Gaussian conditioning, not nonlinear navigation.

The full-navigation matched populations each contain 128 complete five-second
trials, with no timing rejection or covariance failure:

| Jerk intensity | Final full27 NEES / 27 | Motion6 NEES / 6 | Height RMS |
|---:|---:|---:|---:|
| 0.0001 | 1.01370 | 1.00006 | 22.290 mm |
| 0.0031622776601683794 | 1.01224 | 0.97628 | 21.985 mm |
| 0.1 | 1.01391 | 0.93637 | 21.796 mm |

Initial height RMS was 190.850 mm. Actual height learning is therefore present;
maintaining an initial prior is not being mistaken for successful calibration.
Python reconstruction of the complete 27-dimensional quadratic form agrees
with Rust to approximately 1e-14 relative, including every cross block.

One pointwise result required investigation. At the largest jerk intensity,
four-second height coverage was 110/128, or 85.94%, with Wilson interval
78.86–90.92%. A GNSS-velocity whitened component also had a mean interval
excluding zero. The paired 32-subdivision rerun changed none of the relevant
height coverage classifications, and changed the four-second mean height error
by only -0.421 micrometres. These particular flags were not removed by the
observed integration refinement.

A new protocol froze the height-at-four-seconds hypothesis before 500 fresh
seeds were drawn, using the finest compared 32-subdivision reference:

| Prespecified replication diagnostic | Result |
|---|---:|
| Complete trials / requested | 500 / 500 |
| Timing rejections | 0 |
| Height 95% coverage at 4 s | 472/500 = 94.4% |
| Wilson 95% interval | 92.03–96.10% |
| Mean squared normalized height error | 1.00077 |
| Height mean error | -0.693 mm |
| Mean-error 95% interval | -2.932 to +1.546 mm |
| Whitened velocity component-2 mean | +0.004673 |
| Seed-mean 95% interval | -0.020976 to +0.030322 |

The selected marginal anomalies did not replicate. They remain in the raw
evidence; no special height correction was added in response. The original
128 seeds and the new 500 seeds are not pooled after selecting the concern.

Full27 whitening also exports the mean vector and uncentered second-moment
matrix `E[w w^T]`, not only its trace. Finite ensembles do not produce the
identity exactly. For example, the fresh 500-seed four-second matrix has
squared Frobenius distance 1.4763 from identity; its ideal iid-Gaussian finite-N
expectation is 1.512. Exploratory conditional-direction mean flags are retained
separately from marginal height bias. They do not supersede the prespecified
replication or establish simultaneous all-state calibration.

An exploratory fixed-epoch global mean diagnostic, `N*||mean(w)||²`, is 34.9834
at four seconds and 35.7309 at five seconds in the fresh population. Under the
independent-seed standard-Gaussian reference, its chi-square-27 upper-tail
probabilities are 0.1393 and 0.1213. The selected coordinate flags therefore do
not become a detected global mean displacement. This reference is conditional
on its distributional assumptions and is not a simultaneous test over epochs.

## Frozen maneuver discovery

Discovery uses 32 paired seeds in each of three 600-second maneuvers: planar
figure eight, figure eight with strong pitch/roll, and quiet/moving/quiet
transitions. All nine populations complete without timing or covariance
failure. These deterministic trajectories are not draws from the white-jerk
motion prior.

The selection rule first excludes resolved rate undercoverage, numerical or
population failures, and a resolved induced-height mean change outside
±20 mm. It then ranks actual corrected-rate squared error, not covariance
inflation. An inconclusive 32-seed interval remains provisional.

The decision below is the historical discovery outcome under the passing
eight-seed numerical pilot. The later, broader numerical failure prevents
global qualification of every grid setting, including the provisional one.

| Jerk intensity | Discovery result |
|---:|---|
| 0.0001 | Excluded: 48 resolved rate-coordinate undercoverage points across the maneuvers. |
| 0.0031622776601683794 | Only provisional candidate; no resolved rate or height guard failure. |
| 0.1 | Excluded: planar induced height error +64.883 mm, interval +32.867 to +96.899 mm. |

For the middle setting, planar induced height change is -4.866 mm, interval
-24.984 to +15.252 mm. This is inconclusive against the ±20 mm equivalence
criterion, not a passed equivalence test. Its worst fixed-checkpoint rate
squared-norm MSE is `1.49304e-5 (rad/s)^2`, at 60 s in the 3D maneuver.

The middle setting's discovery height RMS is 181.786 mm in planar motion,
22.126 mm under strong 3D excitation, and 34.731 mm after the transition
scenario. Reported RMS sigmas are 183.824, 24.202, and 32.600 mm. Final quiet
480–600 s mean height change is +0.229 mm, interval -0.575 to +1.034 mm.

## Fresh held-out vehicle comparison

The middle intensity was frozen before 256 new seeds per maneuver, 53001–53256.
All nine method/maneuver populations complete: 256/256 each, with no timing
rejection or covariance failure. The six paired contrasts match their seeds,
initial height endpoints, physical settings, and population metadata. This
pairing check does not independently compare every sensor sample.

Each row is the 600-second antenna-height result. Reported sigma is
`sqrt(mean(P_height,height))`; coverage uses each trial's own variance.

| Maneuver | Method | Mean error, mm | RMS error, mm | Reported RMS sigma, mm | 95% coverage |
|---|---|---:|---:|---:|---:|
| Planar | Production 21 | +696.476 | 709.631 | 135.770 | 0.39% |
| Planar | Rate only 24 | +18.600 | 193.098 | 186.638 | 93.75% |
| Planar | Rate + acceleration 27 | +3.958 | 197.213 | 184.061 | 93.36% |
| Strong 3D | Production 21 | +23.297 | 33.361 | 24.288 | 84.77% |
| Strong 3D | Rate only 24 | +9.884 | 26.040 | 24.291 | 95.31% |
| Strong 3D | Rate + acceleration 27 | +1.663 | 24.117 | 24.221 | 94.92% |
| Stop/move/stop | Production 21 | +41.063 | 53.629 | 32.524 | 76.17% |
| Stop/move/stop | Rate only 24 | +11.931 | 36.904 | 32.684 | 93.75% |
| Stop/move/stop | Rate + acceleration 27 | +3.594 | 35.070 | 32.593 | 93.75% |

Paired bootstrap MSE ratios, new candidate divided by the comparator, are:

| Maneuver | Versus production | Versus rate only |
|---|---|---|
| Planar | 0.07723 [0.06486, 0.09039] | 1.04307 [0.99339, 1.09769] |
| Strong 3D | 0.52258 [0.45411, 0.60259] | 0.85776 [0.79732, 0.92350] |
| Stop/move/stop | 0.42765 [0.37404, 0.49004] | 0.90312 [0.85655, 0.95445] |

The candidate improves height MSE over production in all three cases. Against
the rate-only reference, the 3D and transition improvements are resolved; the
planar difference is inconclusive and its point estimate is slightly worse.
Endpoint rate and the old model's aperture-mean rate remain different
quantities and are not compared as interchangeable.

The candidate height coverage intervals are 89.62–95.81%, 91.51–97.01%, and
90.09–96.12%. Each contains 95%, but none fits entirely inside the declared
92–98% engineering band. These are inconclusive marginal qualification results,
not three passes.

Planar final/prior height MSE is 1.03723 [0.94658, 1.13937], so there is no
claimed height learning in that weakly excited case. Its cohort starts with
mean height error -8.096 mm. Final-minus-initial mean error is therefore
+12.055 mm [2.569, 21.540], despite the small final signed mean. The induced
change is resolved away from zero, but the ±20 mm equivalence test remains
inconclusive. The candidate still has a smaller residual false-learning
concern; it is not declared solved by its improved final RMS.

Strong 3D final/prior MSE is 0.01551 [0.01230, 0.01959], which demonstrates
actual calibration learning. Its final height mean interval is -1.304 to
+4.630 mm, compared with the rate-only reference's +6.913 to +12.855 mm.

During the final quiet 480–600 s transition interval, mean induced height
error is -0.357 mm [-0.614, -0.100] for the candidate, -0.339 mm
[-0.589, -0.089] for rate only, and +6.119 mm [5.766, 6.473] for production.
The candidate's small nonzero change is within the declared engineering
tolerance. Its paired difference from rate only is -0.018 mm
[-0.070, +0.034], which is inconclusive.

### State uncertainty beyond height

Final block NEES divided by block dimension is shown below. Blocks overlap
through covariance and derived car attitude; their scores must not be summed
to reconstruct a full-state score.

| State block | Planar | Strong 3D | Stop/move/stop |
|---|---:|---:|---:|
| ECEF position, 3 | 0.991 | 0.951 | 0.989 |
| ECEF velocity, 3 | 0.949 | 0.955 | 0.997 |
| Sensor attitude, 3 | 1.080 | 1.099 | 0.919 |
| Accelerometer correction, 3 | 1.014 | 0.975 | 1.054 |
| Gyro correction, 3 | 1.066 | 1.075 | 1.072 |
| Sensor-to-car mounting, 3 | 0.969 | 0.972 | 1.018 |
| GNSS time offset, 1 | 1.050 | 1.052 | 1.038 |
| Antenna height, 1 | 1.149 | 0.991 | 1.157 |
| Rear-axle distance, 1 | 0.828 | 0.828 | 0.828 |
| Navigation joint, 21 | 1.007 | 0.996 | 1.007 |
| Physical endpoint rate, 3 | 0.842 | 0.841 | 0.838 |
| Angular acceleration, 3 | 0.276 | 0.276 | 0.272 |
| Motion joint, 6 | 0.547 | 0.547 | 0.546 |
| Complete joint, 27 | 0.904 | 0.895 | 0.904 |

For 256 independent Gaussian trials at one epoch, the pointwise normalized
three-dimensional reference is approximately [0.90247, 1.10246]. Exact reference
bands for every block are retained in the analysis. The deterministic motion
is deliberately not sampled from the white-jerk prior, so the table describes
conditional model adequacy rather than a matched-Gaussian proof.

No saved rate or acceleration marginal has resolved undercoverage under the
frozen rule. Acceleration is instead strongly conservative: its lower Wilson
coverage bound exceeds 98% in 170, 171, and 174 of the 180 post-initialization
coordinate/checkpoint combinations. These correlated combinations are
diagnostic counts, not independent experiments. Near-unit navigation21 NEES
therefore conceals an oversized motion covariance in the full state.

Gyro normalized mean innovation NIS is 0.96845, 0.96868, and 0.96785. Lag-one
centered correlations are approximately -0.030 to -0.034 across axes/cases,
with seed-level confidence intervals excluding zero. Good final height does
not imply a white or correctly scaled motion innovation process. This is
specific evidence that the fixed isotropic white-jerk prior does not reproduce
these smooth vehicle maneuvers.

No final navigation marginal has resolved undercoverage under the declared
rule, but endpoint pointwise mean flags remain in the transition accelerometer
correction, mount rotation, and derived car attitude. They are not attributed
to a particular model defect here. The unexcited rear-distance prior remains
unchanged across methods; its cohort mean flag does not establish induced
filter bias or successful calibration. All coordinate means, intervals, block
scores, and whitening diagnostics remain in the retained JSON/CSV evidence.

## Exact likelihood control: false learning without an EKF

This independent scalar experiment isolates a possible source of the
large-process-noise height drift. It does not reproduce the full navigation
filter or identify the size of this mechanism's contribution there.

Assume height `h`, latent transverse rate `r`, gyro reading `g`, and lever
velocity `v`, with independent Gaussian sensor noise:

\[
r\sim N(0,S),\qquad g=r+n_g,\qquad v=hr+n_v.
\]

After observing the gyro, let `K=S/(S+R_g)` and
`P_r=S*R_g/(S+R_g)`. The exact marginalized likelihood is

\[
v\mid g,h\sim N(hKg,\ R_v+h^2P_r).
\]

For physically zero rate, both measured channels contain independent sensor
noise, and physical data contain no height information. If the estimator
continues to assume nonzero rate variance, the expected log-likelihood score
for N observations is

\[
E[\partial_h\log L(h)]
=-\frac{Nh(K^2R_gR_v+h^2P_r^2)}{(R_v+h^2P_r)^2}<0
\quad(h>0,S>0).
\]

The wrong motion assumption favors smaller positive height even with exact
rate marginalization. With the correct zero-rate prior, the likelihood is
independent of height and the height prior is preserved.

The frozen check uses 500 seeds, 1,200 independent epochs, height prior
N(1.4,0.2²), gyro sigma `sqrt(4e-7/0.01)`, and velocity sigma 0.08 m/s.
Controlled quadrature evaluates the scalar posterior; no EKF is used.

| Assumed rate sigma / gyro sigma, with true rate zero | Induced height error | 95% mean interval | Equal-tailed 95% coverage |
|---:|---:|---:|---:|
| 0.25 | +1.520 mm | +0.964 to +2.076 mm | 95.8% |
| 0.5 | +16.906 mm | +15.042 to +18.769 mm | 95.0% |
| 1 | +98.137 mm | +93.770 to +102.504 mm | 88.0% |

At ratio one, actual RMS error is 232.40 mm while posterior RMS sigma is
192.87 mm. Matched-motion controls have 95.8%, 95.2%, and 95.4% coverage, with
induced-error intervals containing zero. The correct-zero-prior control
preserves N(1.4,0.2²) exactly and has 95.4% prior coverage. Every trial passes
the fixed quadrature range/grid checks; no credible-interval classification
changes under refinement.

This demonstrates a motion-prior mismatch mechanism. It does not prove the
full filter has only this problem: the scalar experiment omits temporal rate
correlation, attitude, mounting, bias, timing, navigation, and their joint
covariances. It does show why exact nonlinear marginalization alone cannot
repair a physically wrong latent-motion prior.

## Modeling and tuning implications

Keep sensor white-noise intensity tied to sensor characterization. The motion
jerk parameter describes expected maneuver changes and must be assessed
separately. Changing sensor noise to hide a motion-tracking defect confounds
two different physical assumptions.

The acceleration state addresses the demonstrated inability of a rate-only
walk to forecast changing rate. Its aperture factors and cross covariance
must remain intact in any compact implementation. Increasing motion intensity
without checking quiet and weakly observable calibration behavior is unsafe
as a statistical design rule: it can increase reported rate uncertainty while
still producing false height learning.

A next motion-model study should characterize colored and directional rate
changes from independent vehicle motion data, including quiet, planar,
pitch/roll, reversal and stop/start periods. If a single fixed intensity cannot
cover these regimes, a bounded colored process or a probabilistic motion-mode
model is a candidate to test. Mode uncertainty and mounting/vehicle-frame
coupling must be retained; neither truth-based switching nor an unmeasured
zero-transverse-rate assumption is a production fix.

A concrete colored-process candidate is `du = alpha*dt` with
`dalpha = -(alpha/tau)*dt + L*dW`, giving acceleration a finite correlation
time rather than an unbounded random walk. Its correlation time and directional
intensity should be estimated from independent motion information, with
sensor noise held fixed. Endpoint, aperture-average, and receiver-time factors
would then be derived jointly from that model. This is a proposed experiment,
not a validated replacement or a tuning recommendation for production.

Nonlinear measurement moments or an observability-preserving formulation
remain candidates only where controlled evidence identifies their need. The
successful fresh height replication provides no reason to add a special
height covariance correction now. The tested cross-covariance and reset paths
agree with independent calculations, but this does not exhaust every possible
implementation defect.

Higher-order or higher-precision nominal integration deserves its own study
for the extreme-rate matched population. Subdivisions are numerical work,
not additional sensor samples. Their effect must be checked before declaring
full-state calibration at those rates.

## Verification and evidence scope

The final Rust library suite has 185 passing tests and four ignored tests.
The ignored tests are not counted as passes. Clippy for the library, binaries
and tests passes with warnings denied. Formatting and whitespace checks pass.
Independent tests cover exact linear conditioning, process-noise sharing,
interior receiver covariance, the clock derivative, full reset, considered
states, initial prior transformation, and invalid/unsupported inputs.

Statistical negative controls detect missing covariance cross terms, duplicate
or missing seeds, indefinite covariance and absent numerical evidence. Full
covariance scores use every block without jitter. Intervals are pointwise over
independent seeds; timestamps, paired methods, axes and repeated verification
executions do not create additional independent trials.

The experimental filter requires constant uncertain sensor corrections and
clock, and independent accelerometer/gyro white noise. It supports gyro-only
apertures and GNSS observations, and rejects unsupported diffusion and vehicle
pseudo updates. Startup, production
bias evolution, pseudo-measurement correlation, recorded-data performance,
and MCU runtime/stack/memory are not qualified by these experiments.

The separate `imu_gnss_rate_acceleration_covariance_study.zip` retains the
executed source and binaries, frozen protocols, raw per-seed reports, failed
numerical gates, replication, exact likelihood controls, analyses, figures,
verification logs, publication provenance, and a verified SHA-256 manifest.

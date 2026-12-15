# Covariance consistency: measured findings

The first campaign supports the covariance propagation and correction under
the controlled, known-prior sensor model. It also finds failures that a small
trajectory error or a plausible aggregate covariance score would miss:
understated IMU noise, correlated receiver fixes, invalid vehicle constraints,
and biased antenna-height learning in weakly excited motion.

These are synthetic findings from 2026-12-14, based on repository revision
`54c46be42e56a877b046d8de00d6f52f7c27682b` with the covariance-suite changes
accompanying this page. They do not establish calibration for arbitrary
receivers, IMUs, vehicle dynamics, or initialization errors. The
[method and commands](covariance-consistency.md) define the physical model,
error coordinates, statistics, and interpretation.

## Campaign and interpretation

The main campaign used 500 independent seeds per scenario, a 100 Hz IMU, 2 Hz
GNSS, covariance stride one, and pseudo stride ten where constraints were
enabled. There are 17 scenarios and 8,500 completed runs. Targeted noise/height
comparisons and held-out seed experiments add 3,000 runs. Ordinary known-prior
cases disable vehicle pseudo observations to isolate the sensor model.

The table reports the final checkpoint of each scenario. Full-state NEES is
divided by 21; a matched Gaussian reference is one. At 500 runs, its 95%
**pointwise** reference interval is 0.9731–1.0272. This interval is not a
simultaneous acceptance band for the entire table, and the deliberate mismatch,
ideal-constraint, and startup cases are not matched Gaussian null experiments.
Coverage is the range across all 21 marginal intervals nominally covering 95%.

| Scenario | Full NEES / 21 | Marginal 95% coverage range | Interpretation |
| --- | ---: | ---: | --- |
| Propagation only | 1.0061 | 93.0–96.8% | Uncertainty growth tracks the sampled prior and IMU noise |
| Stationary with GNSS | 0.9899 | 93.2–97.0% | Matched sensor-model baseline |
| Acceleration/braking | 0.9769 | 93.4–96.6% | Force, attitude, bias, and timing coupling |
| Left turn | 0.9967 | 93.8–96.6% | Turn and lever-arm coupling |
| Right turn | 0.9855 | 92.6–97.4% | Opposite-sign turn control |
| Figure eight | 0.9859 | 92.4–97.4% | Changing speed and curvature |
| 120 s GNSS outage | 1.0130 | 93.2–96.0% | Drift growth and subsequent recovery |
| Pitch/roll motion | 0.9887 | 93.2–96.4% | Three-dimensional rotation and lever motion |
| Correlated GNSS position/velocity, covariance supplied | 0.9869 | 93.4–97.0% | Joint receiver covariance handled coherently |
| Bias random walk, matched intensity | 0.9951 | 93.8–97.8% | Bias endpoint and aperture-mean model |
| Exact vehicle constraints, positive residual noise | 0.8122 | 94.0–100.0% | Deliberately conservative physical constraint model |
| GNSS with 5 s temporal correlation, modeled as white | 3.9144 | 40.4–95.0% | Strong overconfidence despite modest NIS magnitude |
| Gauss-Markov bias, modeled as random walk | 0.9206 | 94.2–99.2% | Conservative model mismatch in this experiment |
| IMU standard deviation doubled, assumed unchanged | 2.1468 | 69.4–95.6% | Positive control detects understated process uncertainty |
| 7-degree sideslip, invalid constraints enabled | 18.2963 | 0.0–100.0% | Mounting absorbs an incorrect motion assumption |
| Same sideslip, invalid constraints withheld | 0.9861 | 92.8–97.2% | Caller-supplied validity decision restores the sensor-model result |
| Public automatic startup | 0.7493 | 93.2–100.0% | Conservative in this fixed-installation startup population |

```{figure} ../_static/validation/covariance-nees.svg
:alt: Final full-state normalized NEES for 17 scenarios. Matched sensor cases cluster near one, while correlated receiver noise and invalid sideslip constraints produce large excess error.

Independent-run final-checkpoint results. The narrow band is the full-state
pointwise matched-model reference; it is not a qualification band for the
deliberate mismatch or startup populations.
```

All final checkpoints contain 500 valid covariance/error pairs. No run was
silently removed for a covariance failure. A marginal coverage value inside a
plausible range is not automatically a pass: the report also retains its Wilson
confidence interval, mean error, normalized second moment, and correlations.
Many 500-run marginal results remain inconclusive under the declared
92–98% engineering coverage criterion.

## Outage covariance follows actual drift

With GNSS withheld from 30 to 150 s and pseudo observations disabled, the
three-dimensional position RMS error at 150 s, before reacquisition, is
253.58 m. The corresponding predicted RMS uncertainty,
`sqrt(mean(trace(P_position)))`, is 246.72 m. Position-block NEES divided by
three is 1.0076. At 170 s, after reacquisition, the measured and predicted RMS
values are 0.3718 m and 0.3713 m.

```{figure} ../_static/validation/covariance-outage.svg
:alt: Position RMS error and covariance-derived RMS uncertainty grow together over a 120-second GNSS outage and decrease after fixes resume.

This experiment isolates inertial uncertainty growth. It is not a prediction of
the deployment profile's dead-reckoning accuracy with vehicle constraints.
```

The sizeable drift is compatible with a calibrated covariance: calibration asks
whether the uncertainty describes the error, while accuracy asks whether the
error is small enough for the application.

## Matching IMU noise helps, but aggregate NEES hides height bias

The `understated_imu` scenario has twice the nominal white-noise standard
deviation. Its matching continuous noise intensity is therefore four times the
nominal intensity. Setting `--consistency-imu-noise-scale 2` changes the
filter assumption while preserving the physical data and independent seed
streams.

| Configuration, 500 runs each | Full NEES / 21 | Height 95% coverage | Mean normalized height error |
| --- | ---: | ---: | ---: |
| Assumed IMU noise unchanged | 2.1468 | 88.2% | +0.689 |
| Matching IMU noise, height estimated | 0.9962 | 89.4% | +0.640 |
| Matching IMU noise, height considered, same seeds | 0.9835 | 93.0% | -0.086 |
| Matching IMU noise, height considered, held-out seeds | 1.0181 | 94.6% | -0.035 |

For matched IMU noise with height estimation enabled, mean true-minus-estimate
height error is +0.1191 m, RMS error is 0.2241 m, and predicted RMS uncertainty
is 0.1863 m. The normalized second moment is 1.4490. Subtracting the squared
normalized mean leaves a centered variance of about 1.0393: much of the excess
error is a **mean bias**, not just an incorrect random-noise scale.

```{figure} ../_static/validation/covariance-height.svg
:alt: Height coverage and normalized mean error for matched IMU noise with height estimated, height considered on the same seeds, and height considered on held-out seeds. Holding the parameter removes unsupported corrections.

Wilson intervals describe pointwise uncertainty in the measured coverage.
Considered height retains its prior mean and variance; it does not learn a new
height from the motion.
```

### Why weak excitation creates false learning

In planar motion, the true transverse angular rate does not excite antenna
height through antenna velocity. The implemented height Jacobian nevertheless
uses measured angular rate. Gyro noise enters both that sensitivity and the
velocity residual. Their product has a nonzero mean even when true rotation is
zero. The ordinary shared IMU noise covariance is already present; it does not
eliminate this random-Jacobian effect in a first-order update.

An isolated diagnostic using the production antenna-velocity model and
conditioner confirmed the mechanism. It held other states exact, used height
1.4 m with prior variance 0.04 m², zero true transverse rotation, receiver
velocity standard deviation 0.05 m/s, and 40,000 independent angular-noise
draws per row. Independent receiver noise was averaged analytically to zero.
This is a one-observation mean-correction diagnostic, not a coverage test.

| Per-sample gyro standard deviation | Height policy | Mean height correction per observation | Mean posterior height variance |
| --- | --- | ---: | ---: |
| 0 rad/s | Estimate | 0 m | 0.0400000 m² |
| 0.003162278 rad/s | Estimate | -0.0004406 m | 0.0399874 m² |
| 0.006324555 rad/s | Estimate | -0.0017088 m | 0.0399509 m² |
| 0.006324555 rad/s | Consider | 0 m | 0.0400000 m² |

Doubling gyro noise approximately quadruples the spurious mean correction.
Height is pulled downward while its variance shrinks without physical height
excitation. Navigation position can compensate for the changed antenna offset,
making trajectory and GNSS residual checks insufficient.

For this operating regime, the existing policy
`config.filter.calibration.antenna_height = false` is a supported mitigation:
it preserves uncertain installation height and its cross-covariance. The
held-out 500-seed experiment gives 94.6% height coverage with a Wilson interval
of 92.26–96.26%, entirely inside the declared engineering range. This validates
preservation of the sampled prior in this case, not convergence to a measured
height. The production default remains unchanged by this campaign.

Learning height during physical pitch/roll requires a separate excitation and
angular-rate uncertainty study. Candidates include a justified likelihood for
uncertain angular rate, correctly correlated averaging, or a calibration
validity policy based on independent evidence of excitation. Blanket covariance
inflation does not remove the biased mean.

The subsequent [height-learning study](height-learning-study.md) adds paired
planar/3D motion, noise-family controls, multiple IMU rates, and 600-second
held-out runs. It rejects a position-supported height-gain prototype after
finding residual bias through cross-time covariance. It also finds mounting-
tilt overconfidence that remains when height is considered. Those results
extend this first campaign; they do not change its historical measurements.

## Receiver correlation and invalid constraints need model changes

With 5 s temporal correlation in GNSS errors, reported per-fix covariance is
correct but successive fixes are not independent. Final position-block NEES
divided by three reaches 12.0213. Meanwhile pooled pre-gate GNSS position and
velocity NIS divided by dimension are only 0.8776 and 0.4249. Innovation
magnitude alone would give a misleading impression.

The consecutive products of whitened position innovations are approximately
0.766, 0.793, and 0.785 instead of being near zero. Those are descriptive
within-run lag products, not independent-sample confidence tests. Their size,
together with state coverage failure, supports modeling receiver temporal
error, applying defensible correlation-aware processing, or qualifying a
thinning policy. Increasing one scalar `R` cannot reproduce the time structure.

With 7-degree sideslip and invalid vehicle constraints still enabled, mounting
NEES divided by three is 89.274 and derived car-attitude NEES divided by three
is 89.236. GNSS position and velocity NIS remain near one. The constraint can
teach the filter the wrong mounting while remaining superficially compatible
with navigation measurements.

The paired `slip_qualified` case withholds the invalid pseudo observations and
returns full NEES to 0.9861. This demonstrates the benefit of a correct caller
validity decision. It does **not** implement or validate automatic slip
detection.

## Startup and the deployment covariance stride

All 500 public-runtime startup runs initialized between 6.5 and 8.5 s, with
median 7.0 s. Mount readiness occurred between 15.2 and 15.4 s, with median
15.2 s. Every run retained a final navigation state. The report records 4,680
timing-window rejections and 11 recoverable late-fix rejections across 11 runs.
The adapter continues after the latter rather than silently removing those
runs from the final population.

Startup full-state normalized NEES is 0.7493 and derived car-attitude normalized
NEES is 0.2965. Several calibration intervals cover all 500 outcomes. This is
conservative for the specified fixed installation and automatic initializer;
the installation distribution is not drawn from the initializer's joint prior.
Reducing startup covariance to force aggregate NEES to one would therefore be
unjustified. Broader mounting, clock, motion, and initialization populations
must be qualified first.

Separate held-out seeds 10001–10500 used covariance stride five:

| Scenario | Full NEES / 21 | Marginal 95% coverage range |
| --- | ---: | ---: |
| Figure eight | 1.0085 | 93.2–97.6% |
| 120 s outage | 1.0121 | 93.0–96.2% |
| Exact vehicle constraints | 0.8273 | 93.2–100.0% |

These results support the batching approximation in these motion/noise regimes.
They do not imply equivalence for arbitrary rates or more aggressive dynamics.

## Implementation correction and next qualification work

The public `solution()` previously transformed the last materialized covariance
while nominal state could already be ahead within a pending covariance batch.
It now forecasts the covariance to the current nominal-state epoch without
committing or splitting the live batch. Regression tests verify that snapshot
inspection does not change subsequent filter behavior. Host innovation
diagnostics are behind an explicit feature; the embedded default adds no
stored observer, history, or innovation payload.

The next useful qualification work follows the failures above:

1. Characterize deployment IMU white noise and bias dynamics, then choose
   physically justified intensities and validate new seeds and maneuvers.
2. Qualify installation priors and calibration validity, especially height
   under planar versus sustained pitch/roll motion.
3. Model GNSS temporal error and test receiver quality transitions, outages,
   and reacquisition with independent reference truth.
4. Establish a trustworthy constraint-validity policy for slip and suspension
   motion; retain bias, mounting, and derived car-attitude statistics.
5. Expand startup populations and rate/cadence sweeps before claiming a
   deployment-wide uncertainty guarantee.

The CI campaign is deliberately smaller: fixed seeds, broad numerical bounds,
and positive controls detect regressions without pretending that a short smoke
test statistically qualifies every state.

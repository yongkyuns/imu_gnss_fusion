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

## Compact rank-two gyro-turn observation (2026-12-29)

A conventional gyro-turn observation assumes that the transverse body
angular rates are zero during an admitted turn. The compact Schmidt model
represents transverse-axis error using two stationary Gauss–Markov angle
disturbances, independent between axes. Their standard deviations are
0.04911165 and 0.04321156 rad, with correlation times 0.422703 and 1.029056 s.
Each scheduled raw gyro aperture integrates the associated angular-rate
disturbance using its signed axial rate and the exact OU aperture moments.

The filter retains the original 21 navigation error coordinates and the
21-by-2 cross covariance with the two considered disturbances. Their means
stay zero and their stationary variances remain fixed. The joint observation
covariance includes the correlated axis contribution and the original shared
IMU noise. The cross covariance is propagated through prediction, corrected
using the same gain as the navigation covariance, and reset in the same
attitude/mounting error coordinates. The existing constraint gate, raw IMU
epoch and covariance batching are preserved.

Build with the optional `schmidt-turn` feature and explicitly select
`Config::rank_two_turn_baseline()` at the caller. The Y independent gyro-turn
intensity is 1.6878051e-5 rad²/s, compared with the original rank-two
9.090426e-6. X is 1.19604365e-5 rad²/s. The OU parameters and sensor/rear NHC
intensities are unchanged. At native 10 Hz the Y intensity increases by
1.857 times, so its independent standard deviation increases by 1.362 times
at equal support.

### Recorded fit and known-truth checks

The intensity was obtained from accepted raw gyro apertures from the rigid
IMU pair on Drives 3–5, conditioning on the fixed X and Y OU model. The
accepted-only fit is selection-conditioned. Drive 6 and the parking garage
were held out. Fitting the entire presented population yields strongly
rate-dependent intensities (5.396e-5, 2.298e-5 and 6.639e-6 at 10, 20 and 50 Hz).
Direction-qualified 10 Hz data support the original intensity. The reduced
Y profile is consequently an experimental baseline for the native 10 Hz
observation policy.

The study evaluated 12,336 matched known-truth trials and 161 recorded
replays. The 150 s 21-state results across nine short-outage motions are
summarized below (189 marginal state/motion pairs per rate).

| NHC rate | Joint NEES/21, original → reduced Y | Coverages below 92%, original → reduced Y | Horizontal/down RMSE, reduced Y (m) |
| ---: | ---: | ---: | ---: |
| 10 Hz | 0.522 → 0.517 | 0 → 0 | 1.004 / 0.813 |
| 20 Hz | 0.530 → 0.523 | 0 → 0 | 1.004 / 0.776 |
| 50 Hz | 0.545 → 0.545 | 0 → 0 | 1.008 / 0.766 |

The 10 Hz garage fixed-mount conservative bound exceedance drops from 7.87%
to zero, with identical GNSS acceptance and Running health.
Inter-IMU mounting-roll disagreement improves on three of four native 10 Hz
paired drives and has mixed results over all tested rates. There is no
trusted garage position reference, so these comparisons measure relative
agreement and fixed-mount change. At 1469.388 s both configurations exhibit
a roughly 31 cm lateral-NHC-driven position correction. At 50 Hz the largest
corrections are approximately 6 cm in that turn.

The joint short-outage NEES remains conservative. The road-transient
mounting-pitch and other low coverages at 70 s persist. Independent per-turn
bank roll coverage at 900 s remains about 83–84%, with zero coverage under
a persistent one-degree bank. The stronger considered-axis cross covariance
can cause the weaker independent observation to yield a smaller final
mounting covariance over many observations. The scalar control demonstrates
the mechanism with every observation accepted. A persistent axis ambiguity
therefore requires additional model fidelity or observability. The
physical CoreS3 runtime comparison below qualifies the reduced Y profile
for the measured playback workload with a stack-headroom warning.

![Short-outage marginal coverage of 21 states](../_static/validation/rank-two-turn/all-state-short-coverage.png)

### Main-based implementation comparison

The focused compact implementation was replayed against the research
implementation using the reduced Y profile at native 10/20/50 Hz on the
parking garage and both IMUs from Drives 1–6. All 39 comparisons have
identical acceptance counts, health, timing rejections, sampled nominal
states and marginal variances, and terminal full covariance. Twelve
comparisons (both sensors from Drives 1 and 2 at the three rates) have
identical uninitialized outcomes. The other 27 have byte-identical sampled
navigation traces and terminal covariance.

The test suite includes a direct comparison with an explicit augmented
considered-state joint covariance, an exact OU moment comparison, and a
zero-disturbance ordinary-navigation equivalence test.

Evidence and replay inputs:

- [Recorded fit](../_static/validation/rank-two-turn/native-y-fit.csv),
  [held-out likelihood](../_static/validation/rank-two-turn/raw-axis-likelihood.csv),
  [selected intensity](../_static/validation/rank-two-turn/fit-selection.json).
- [Synthetic summary](../_static/validation/rank-two-turn/all-state-summary-by-rate.csv),
  [all 21 marginal checkpoint results](../_static/validation/rank-two-turn/all-state-decision-checkpoints.csv.gz),
  [scalar covariance control](../_static/validation/rank-two-turn/scalar-consider-control.csv).
- [Garage mount check](../_static/validation/rank-two-turn/garage-mount-summary.csv),
  [recorded dual-IMU agreement](../_static/validation/rank-two-turn/dual-agreement.csv),
  [left-turn position corrections](../_static/validation/rank-two-turn/turn-1468-summary.csv).
- [Replay implementation equivalence](../_static/validation/rank-two-turn/replay-equivalence.csv),
  [reproduction harness](../_static/validation/rank-two-turn/replay-equivalence.rs),
  [reproduction steps](../_static/validation/rank-two-turn/reproduction.txt).
- [Original Y replay profile](../_static/validation/rank-two-turn/rank-two-original-y.json),
  [reduced Y replay profile](../_static/validation/rank-two-turn/rank-two-reduced-y.json).

### Physical CoreS3 runtime comparison (2026-12-29)

The physical 240 MHz dual-core CoreS3 ran the normal NXRS Motion Tracker
app with both 100 Hz IMU lanes, native 10 Hz NHC and covariance stride 5.
Both images were built from NXRS `34f86ad9`, with identical resolved
NuttX configurations and passing ABI checks. The control uses fusion main
`872cf7a6`; the candidate uses PR #35 `62b3bc7` with the `schmidt-turn`
feature and `Config::rank_two_turn_baseline()` for both lanes. The same
recorded parking-garage input starts at source time 1330 s and includes
the 59 s GNSS outage (1447–1506 s) and the subsequent GNSS return. Both
runs used 1050 application frames at 200 ms intervals, with native CPU
counters, stack high-water reads and the navigation timing probe.
Continuous USB sensor export was disabled.

| Measurement | Main | Reduced-Y rank two |
| --- | ---: | ---: |
| Fusion worker CPU duty (one core) | 46.59% | 56.57% |
| Total busy CPU (two-core capacity) | 38.99% | 46.43% |
| Motion Tracker task CPU duty (one core) | 15.90% | 18.84% |
| Fusion worker peak stack used / 61,216 B | 42,128 B | 50,992 B |
| Fusion worker stack headroom | 31.18% | 16.70% |
| IMU lane operations processed | 42,188 | 42,368 |
| Mean / maximum IMU processing time | 1.117 / 40.632 ms | 1.398 / 60.198 ms |
| IMU operations ≥15 ms | 263 (0.62%) | 805 (1.90%) |
| Mean / maximum IMU capture age | 4.360 / 88.336 ms | 6.103 / 116.562 ms |
| GNSS lane operations processed | 614 | 618 |
| Late GNSS rejection / continuity reset | 0 / 0 | 0 / 0 |
| Reported IMU sequence gaps and rejected lane measurements | 0 | 0 |
| Final active health, both lanes | Running | Running |

CPU duty uses cumulative native task execution counters over the common
105–200 s app-relative window after initialization. Total utilization
uses the two idle-task counters. Timing counts cover the full run,
including initialization and joined shutdown. The minor count difference
comes from the frame-limited application stopping at slightly different
wall-clock times. The candidate consumes 9.98 percentage points more of
one core (21.4% relative), leaving 53.6% of total dual-core capacity idle.
Capture and processing latency peaks increase, but both lanes maintain
real-time continuity through the tested outage and GNSS return.

The measured runtime passes the NXRS minimum 15% stack-headroom requirement,
with a 16.70% observed headroom (10,224 B) against the 20% warning threshold.
The result supports the candidate's CPU cost for this workload with a stack
warning, and covers only one bounded recorded playback pair with the native
diagnostic probe. Live sensor transport, concurrent export and other
service workloads require their own resource measurements. Original firmware
and product defaults were preserved.

Evidence: [summary](../_static/validation/rank-two-turn/physical-cores3/physical-summary.csv),
[CPU interval](../_static/validation/rank-two-turn/physical-cores3/worker-cpu-interval.csv),
[raw CPU counters](../_static/validation/rank-two-turn/physical-cores3/worker-cpu-samples.csv),
[operation timing](../_static/validation/rank-two-turn/physical-cores3/physical-timing.csv),
[GNSS delivery](../_static/validation/rank-two-turn/physical-cores3/physical-gnss-delivery.csv),
[build provenance](../_static/validation/rank-two-turn/physical-cores3/build-provenance.json),
[fixture identity](../_static/validation/rank-two-turn/physical-cores3/fixture.json),
[reproduction steps](../_static/validation/rank-two-turn/physical-cores3/reproduction.txt),
[full-flash restoration receipt](../_static/validation/rank-two-turn/physical-cores3/restore.json).

### CoreS3 20 Hz NHC rate comparison (2026-12-29)

The same physical CoreS3, NXRS revision, fixture, compiler, resolved
NuttX configuration, probe, and explicit reduced-Y rank-two profile
were used with `pseudo_measurement_stride=5` on both estimators, compared
with the earlier stride-10 rank-two measurement. Covariance stride stays
five. The shared pseudo scheduler increases the rear-axle NHC and
eligible gyro-turn cadence together. CPU counters use the same 105–200 s
interval after initialization; timing includes the entire frame-limited
run and shutdown. The 10 Hz result is the preceding independent run
above on the same device.

| Measurement | 10 Hz | 20 Hz |
| --- | ---: | ---: |
| Fusion worker CPU duty (one core) | 56.57% | 67.94% |
| Total busy CPU (two-core capacity) | 46.43% | 53.75% |
| Motion Tracker task CPU duty (one core) | 18.84% | 20.57% |
| Fusion peak stack used / 61,216 B | 50,992 B | 50,992 B |
| Fusion stack headroom | 16.70% | 16.70% |
| IMU lane operations processed | 42,368 | 42,370 |
| Mean / maximum IMU processing time | 1.398 / 60.198 ms | 1.755 / 78.966 ms |
| IMU operations ≥15 ms | 805 (1.90%) | 954 (2.25%) |
| Mean / maximum IMU capture age | 6.103 / 116.562 ms | 8.155 / 126.044 ms |
| GNSS lane operations processed | 618 | 618 |
| Late GNSS rejection / continuity reset | 0 / 0 | 0 / 0 |
| IMU sequence gaps and rejected lane measurements | 0 | 0 |
| Final active health, both lanes | Running | Running |

Doubling the pseudo rate costs an additional 11.36 percentage points of
one core (20.1% relative), leaving 32.1% of one core available relative to
fusion duty and 46.3% of aggregate CPU capacity idle. The prior recorded
left-turn analysis shows the maximum position correction falling from
31.3 to 15.3 cm at 20 Hz. The existing known-truth results retain zero
low endpoint marginal coverages across the 189 state/motion pairs at both
rates, with joint NEES/21 of 0.517 and 0.523. The physical playback meets
the CPU capacity and minimum stack criteria with the existing warning
below 20% stack headroom. Peak latency increases. The two bounded runs
support 20 Hz for the tested workload; the production pseudo rate remains
10 Hz pending any decision to adopt the new setting.

Evidence: [20 Hz summary](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/physical-summary.csv),
[CPU interval](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/worker-cpu-interval.csv),
[CPU counters](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/worker-cpu-samples.csv),
[stack samples](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/stack-samples.csv),
[operation timing](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/physical-timing.csv),
[GNSS delivery](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/physical-gnss-delivery.csv),
[build provenance](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/build-provenance.json),
[10 Hz baseline](../_static/validation/rank-two-turn/physical-cores3/physical-summary.csv),
[full-flash restoration receipt](../_static/validation/rank-two-turn/physical-cores3/rate-20hz/restore.json).

### Runtime fast path and covariance batching (2026-12-29)

The physical attribution of the 21-state filter shows repeated covariance
materialization at the 10 Hz pseudo cadence. The optimized implementation
specializes prediction-only mechanization to skip the gravity gradient and
rotation derivative, omits the zero state correction after validated nominal
propagation, and evaluates the instantaneous turn rate only when the
previous completed turn window qualifies. These changes preserve the
existing nominal dynamics, error model, measurement ordering, gating and
noise. The rank-two profile sets the covariance stride to nine so that the
prediction-only apertures before the tenth, aided aperture form a single
batch when GNSS admission and the existing physical interval limit permit.
Ordinary `Config::default()` retains stride five. The larger rank-two batch
uses the existing averaged-aperture approximation and does change the
approximation interval. At 20 or 50 Hz scheduled pseudo observations already
limit the eligible support, so the longer stride rarely changes the work.

#### Recorded and synthetic validation

Eight matched garage-segment comparisons across white/rank-two profiles,
10/20 Hz and strides five/nine reproduce the earlier sampled states,
terminal covariance, and accepted measurement counts byte-for-byte under
the exact-path changes at equal strides. In 36 full recorded lane/rate
comparisons (both IMUs in six drives at 10/20/50 Hz), all exact-path traces,
terminal covariance, terminal health and accepted/present block counts are
identical. At stride nine, all 36 health and acceptance outcomes still match.
The largest position separation at 10 Hz is 0.40 m on the already degraded
Drive 6 primary lane (42.6 m combined predicted position sigma at that
point). All other recorded lanes separate by at most 1.81 cm. The matched
garage outage segment separates by at most 2 mm for the rank-two profile.
These are relative separations from the earlier implementation. The raw
recordings have no independently trusted absolute position reference.

An alternating host benchmark of the garage fixture over the common
105–200 s source interval gives these median elapsed times for a single
rank-two estimator (28 measured repetitions per setting).

| Nominal pseudo rate | Original stride 5 | Exact-path stride 5 | Optimized stride 9 |
| ---: | ---: | ---: | ---: |
| 10 Hz | 6.784 ms | 6.476 ms | 5.124 ms |
| 20 Hz | 9.309 ms | 9.006 ms | 9.021 ms |

The host 10 Hz reduction is 24.5% overall. At 20 Hz the longer stride
brings essentially no extra gain because observations already flush the
short batch. Host timing measures estimator computation and does not
establish native target CPU cost.

On the merged implementation's known-prior suite, 4,800 complete paired
simulations at 10/20/50 Hz retain zero failures and timing rejections. The
largest pointwise marginal coverage difference over all 21 states is one
percentage point, and the largest normalized joint NEES difference is
0.0081. An additional 5,400 runs using the established reduced-Y rank-two
road-study implementation isolate the batching approximation alone on nine
road/outage motions, including pitch, roll, heave, bumps and reverse parking.
At 150 s the nine-motion pooled results are as follows. Existing transient
undercoverage remains a separate model-fidelity issue.

| NHC rate | Mean NEES/21, stride 5 → 9 | Mean horizontal/down RMSE, stride 5 → 9 (m) | Marginals below 92% at 150 s |
| ---: | ---: | ---: | ---: |
| 10 Hz | 0.51657 → 0.51681 | 1.00391/0.81273 → 1.00378/0.81264 | 0 → 0 |
| 20 Hz | 0.52344 → 0.52344 | 1.00382/0.77641 → 1.00382/0.77641 | 0 → 0 |
| 50 Hz | 0.54508 → 0.54508 | 1.00770/0.76639 → 1.00770/0.76639 | 0 → 0 |

Both ordinary and rank-two library test suites, focused Clippy with
warnings denied, and Cortex-M4F no-std/portable-math checking passed.

#### Physical CoreS3 qualification

The optimized rank-two image was measured on the same physical dual-core
CoreS3 as the previous 10 Hz rank-two comparison. NXRS `34f86ad9`, target
profile, resolved NuttX configuration, toolchain, 240-second raw parking-garage
fixture, and native timing probe were matched. Both runs used 1050 Motion
Tracker frames at 200 ms, with CPU duty from native execution counters over
the common 105–200 s post-initialization window. Both lanes execute the
optimized explicit rank-two profile with covariance stride nine. The earlier
10 Hz control uses stride five. Continuous USB sensor export was disabled.

| Measurement | Merged rank two | Optimized rank two |
| --- | ---: | ---: |
| Fusion worker CPU duty (one core) | 56.57% | 51.65% |
| Total busy CPU (two-core capacity) | 46.43% | 42.84% |
| Peak fusion stack used / 61,216 B | 50,992 B | 50,784 B |
| Fusion stack headroom | 16.70% | 17.04% |
| Mean / maximum IMU processing time | 1.398 / 60.198 ms | 1.251 / 49.899 ms |
| IMU operations ≥15 ms | 805 / 42,368 | 376 / 42,268 |
| Mean / maximum capture age | 6.103 / 116.562 ms | 5.424 / 111.130 ms |
| GNSS lane operations | 618 | 616 |
| Late GNSS rejections / continuity resets | 0 / 0 | 0 / 0 |
| Lane gaps and rejected observations | 0 | 0 |
| Final active health, both lanes | Running | Running |

The optimized profile saves 4.92 percentage points of one core (8.7%
relative) and 3.59 percentage points of total CPU capacity. The rate of
IMU operations at least 15 ms falls from 1.90% to 0.89%. The small count
difference reflects the frame-limited application's slightly different
stop time. Both runs traverse the same complete outage and GNSS return.
The stack reservation is unchanged, and the measured headroom still falls
below the NXRS 20% warning threshold while exceeding its 15% minimum.
The entire original flash image was restored and verified. The candidate
has measured benefits at the native 10 Hz rate. Physical 20/50 Hz and
concurrent live/export workloads remain unqualified.

Evidence: [paired physical summary](../_static/validation/runtime-optimization/physical-paired-summary.csv),
[CPU samples](../_static/validation/runtime-optimization/worker-cpu-samples.csv),
[operation timing](../_static/validation/runtime-optimization/physical-timing.csv),
[host timings](../_static/validation/runtime-optimization/host-benchmark.csv),
[recorded comparisons](../_static/validation/runtime-optimization/recorded-comparison.csv),
[garage comparison](../_static/validation/runtime-optimization/garage-comparison.csv),
[merged synthetic summary](../_static/validation/runtime-optimization/merged-synthetic-summary.csv),
[all 21 merged-state results](../_static/validation/runtime-optimization/merged-all-state-comparison.csv.gz),
[road-study summary](../_static/validation/runtime-optimization/road-study-summary.csv),
[all 21 road-state results](../_static/validation/runtime-optimization/road-study-all-state-comparison.csv.gz),
[build provenance](../_static/validation/runtime-optimization/build-provenance.json),
[reproduction steps](../_static/validation/runtime-optimization/reproduction.txt),
[full-flash restoration receipt](../_static/validation/runtime-optimization/restore.json).

#### Optimized 20 Hz CoreS3 follow-up

The same physical device, NXRS build, recorded fixture, native probe and
105–200 s post-initialization CPU window were reused with both estimators'
`pseudo_measurement_stride=5`. This changes the nominal rear NHC and
eligible gyro-turn rates together to 20 Hz. The candidate retains stride
nine; the earlier 20 Hz control uses stride five. Both run the same
frame-limited Motion Tracker workload through the GNSS outage and return.

| Measurement | Original 20 Hz | Optimized 20 Hz |
| --- | ---: | ---: |
| Fusion worker CPU duty (one core) | 67.94% | 64.94% |
| Total busy CPU (two-core capacity) | 53.75% | 51.53% |
| Fusion stack headroom | 16.70% | 17.04% |
| Mean / maximum IMU processing time | 1.755 / 78.966 ms | 1.677 / 54.867 ms |
| IMU operations ≥15 ms | 954 / 42,370 | 936 / 42,320 |
| Mean / maximum capture age | 8.155 / 126.044 ms | 7.411 / 104.832 ms |
| GNSS lane operations | 618 | 618 |
| Late GNSS rejections / continuity resets | 0 / 0 | 0 / 0 |
| Lane gaps and rejected observations | 0 | 0 |
| Final active health, both lanes | Running | Running |

The worker saves 3.00 percentage points (4.41% relative). The smaller gain
at 20 Hz agrees with the host comparison because the longer covariance
batch has little opportunity to accumulate past each fifth-sample aided
epoch. The optimized dual-lane worker consumes 32.47% of total device CPU
capacity, or approximately 32.47% of one core per lane on average. The
standalone single-lane worker was not independently measured. Both runs
pass the minimum stack headroom and continuity checks with the existing
stack warning below 20%. Original full flash restoration was verified.

Evidence: [physical comparison](../_static/validation/runtime-optimization/rate-20hz/physical-paired-summary.csv),
[operation timing](../_static/validation/runtime-optimization/rate-20hz/physical-timing.csv),
[CPU samples](../_static/validation/runtime-optimization/rate-20hz/worker-cpu-samples.csv),
[build provenance](../_static/validation/runtime-optimization/rate-20hz/build-provenance.json),
[full-flash restoration receipt](../_static/validation/runtime-optimization/rate-20hz/restore.json).

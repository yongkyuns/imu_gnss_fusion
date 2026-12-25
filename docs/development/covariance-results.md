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

The [NHC temporal model study](nhc-covariance-study.md) consolidates the
December 2026 follow-up with all-state coverage figures, outage error
curves, and archived numerical results for the corrected Gauss-Markov
model and three-dimensional road motion.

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

### Rear-axle constraint sensitivity after timestamp-ordering changes

A follow-up at revision `7364032` used 500 paired independent seeds per case,
covariance stride five and pseudo stride ten. The known-prior figure eight
without constraints returned full NEES/21 of 1.009 and marginal 95% coverage
of 93.2–97.6%. With 7-degree sideslip and nominal constraints, mounting
NEES/3 was 89.60 even though all 300,000 NHC observations passed their gates.
Withholding both constraint families returned full NEES/21 to 1.010.

The nominal NHC intensity is 0.05 m²/s on each axis. At the 10 Hz cadence,
the independent standard deviation is about 0.707 m/s. The tighter profile
uses 0.177 m/s by scaling both standard deviations by 0.25.

| Motion | NHC profile | Full NEES / 21 | Mount yaw 95% coverage | Rear distance RMSE / predicted RMS sigma | Rear distance 95% coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact rear-point motion | Nominal | 0.827 | 100.0% | 0.058 / 0.126 m | 100.0% |
| Exact rear-point motion | Tighter | 0.798 | 97.6% | 0.022 / 0.041 m | 100.0% |
| 1-degree sideslip | Nominal | 1.187 | 22.8% | 0.058 / 0.126 m | 100.0% |
| 1-degree sideslip | Tighter | 4.572 | 0.0% | 0.022 / 0.041 m | 100.0% |
| Yaw-correlated slip | Nominal | 1.164 | 99.8% | 0.336 / 0.126 m | 7.2% |
| Yaw-correlated slip | Tighter | 5.849 | 97.6% | 0.394 / 0.041 m | 0.0% |
| Yaw-correlated slip | Lateral sigma doubled | 0.912 | 100.0% | 0.260 / 0.202 m | 90.4% |
| Yaw-correlated slip | NHC withheld | 0.922 | 93.8% | 0.301 / 0.300 m | 94.2% |

The yaw-correlated slip case has a true IMU-to-rear-axle distance of 1.5 m
and a zero-lateral-velocity point 0.4 m farther rearward. Its mean estimated
distance is 1.831 m with nominal NHC and 1.894 m with tighter NHC. Both profiles
accepted every NHC observation. Doubling lateral sigma reduces this bias but
still gives inadequate distance coverage despite the plausible aggregate NEES.
Withholding NHC preserves the sampled distance prior; gyro-turn observations
remain applicable and contribute conservative tilt uncertainty.

The heave case produced full NEES/21 of 0.829 with nominal NHC and 0.801 with
tighter NHC. This particular zero-mean vertical oscillation did not produce the
severe inconsistency seen with persistent slip. The results motivate independent
lateral and vertical residual characterization, including time correlation,
and qualification of the constraint and calibration states. They do not
characterize the distribution of physical tire slip or suspension motion in a
deployment population. All 500 runs per reported configuration completed.

### Independent adaptive lateral and vertical weighting

On 500 held-out seeds (20001–20500), seven weighting profiles were compared
across nine driving conditions, for 31,500 completed simulations. The causal
motion-conditioned [weighting hypothesis](covariance-consistency.md#motion-conditioned-nhc-weighting)
uses the preceding estimated speed, yaw/pitch rates and vertical acceleration.
The relaxed fixed control uses the pilot figure-eight RMS independent sigmas
of 2.92 m/s lateral and 1.11 m/s vertical. The adaptive persistent profile uses
60 s correlation times on both axes, compared with 10 s lateral and 5 s vertical
in the ordinary adaptive profile.

The coverage counts below span all 21 state coordinates and all fixed
checkpoints in the nine scenarios (1,554 coordinate/checkpoint pairs per
profile). Each individual coverage estimate uses 500 independent runs; these
counts are descriptive and do not pool consecutive epochs for significance.
The outage error and sigma are three-dimensional position RMS values at 150 s,
after 120 s without GNSS on the ideal rolling trajectory.

| Profile | 95% coverage below 92% | Coverage above 98% | Outage position RMSE / predicted RMS sigma |
| --- | ---: | ---: | ---: |
| Fixed nominal | 52 | 305 | 1.71 / 5.70 m |
| Relaxed fixed | 16 | 222 | 5.22 / 19.38 m |
| Adaptive lateral only | 17 | 217 | 5.14 / 18.75 m |
| Adaptive vertical only | 50 | 310 | 1.86 / 6.19 m |
| Adaptive both | 15 | 220 | 5.20 / 18.90 m |
| Adaptive persistent | 2 | 186 | 12.88 / 41.55 m |
| NHC withheld | 1 | 121 | 211.96 / 225.10 m |

At the final checkpoint, adaptive lateral weighting increases mounting-yaw
coverage from 24.2% to 97.0% with 1-degree sideslip and rear-distance coverage
from 8.2% to 93.8% with yaw-correlated slip. Adaptive vertical weighting reduces
the full NEES/21 in the 2-degree chassis pitch mismatch from 2.350 to 1.380,
but mounting-pitch coverage is only 0.4%. The persistent profile increases
pitch coverage to 92.4% and the severe 7-degree sideslip yaw coverage to
90.6%. In the same severe sideslip case ordinary adaptive weighting of both
axes gives only 10.8% yaw coverage. With both axes adapted at the ordinary
correlation times, the exact-rolling rear-distance RMSE increases from 0.059
to 0.246 m, with predicted sigma increasing from 0.126 to 0.264 m.

The ordinary adaptive and RMS-matched fixed profiles give similar coverage
and accuracy on the figure-eight cases. The longer correlation assumption
reduces overconfidence at the cost of weaker geometry learning and inertial
navigation aiding. Conservative mount-tilt intervals remain under exact
gyro-turn constraints. A motion-conditioned white intensity alone cannot
establish a statistically calibrated likelihood for persistent slip; future
qualification calls for independently characterized residual dynamics and
separate constraint applicability. The experiments are diagnostic host
comparisons; production defaults remain those of the fixed profile.

### Gauss-Markov rear-velocity model

The host diagnostic core now supports a full 23-coordinate joint correction
with two Gauss-Markov residual states. Eight profiles across eleven scenarios
completed 44,000 paired simulations (500 independent held-out seeds,
40001–40500, per configuration). The colored-motion cases include independent
stationary OU physical rear velocities with 0.2/0.1 m/s standard deviations
and 10/5 s correlation times. The matched continuous-time white approximation
uses intensities $2\tau\sigma^2$ (0.8/0.1 m²/s). Both Gauss-Markov residuals use
the specified stationary prior. The independent white remainder (0.01 or
0.10 m/s per scheduled observation) is an explicit sensitivity parameter.

At the end of 120 s without GNSS on the colored-motion trajectory, the
original 21-coordinate normalized NEES has a 95% pointwise reference interval
of 0.973–1.027. The three-dimensional position errors and uncertainties are
measured before reacquisition:

| Profile | Position RMSE / predicted RMS sigma | Position NEES / 3 | Full NEES / 21 | Marginal 95% coverage range |
| --- | ---: | ---: | ---: | ---: |
| Fixed nominal | 11.82 / 6.46 m | 3.458 | 2.414 | 59.2–94.6% |
| Adaptive both | 12.33 / 19.43 m | 0.505 | 0.845 | 94.2–99.8% |
| Equivalent white intensity | 12.12 / 19.21 m | 0.536 | 0.859 | 94.2–100.0% |
| Gauss-Markov, 0.01 m/s remainder | 10.11 / 9.56 m | 1.109 | 4.779 | 0.0–95.2% |
| Gauss-Markov, considered rear distance | 10.25 / 9.88 m | 1.079 | 1.225 | 76.6–95.2% |
| Gauss-Markov, 0.10 m/s remainder | 9.71 / 9.69 m | 0.995 | 1.017 | 93.0–96.4% |
| NHC withheld | 250.18 / 246.75 m | 1.010 | 1.034 | 92.8–95.8% |

The 0.10 m/s profile's 23-coordinate joint normalized NEES is 0.969 before
reacquisition and 0.996 at the final 170 s checkpoint. It outperforms the
equivalent white approximation in colored-motion drift while producing
comparable or better absolute uncertainty calibration for position. On the
ideal rolling outage, its position RMSE is 2.70 m (fixed nominal 1.66 m;
equivalent white 4.99 m). Persistent severe sideslip, deterministic pitch
mismatch and oscillatory heave remain unmatched residual processes; for
example yaw-correlated slip gives only 73.8% final rear-distance 95% coverage
with the 0.10 m/s profile despite full NEES/21 of 0.986.

The narrower white remainder exposes a geometric sensitivity problem. On
100 paired seeds in straight acceleration/braking, the true rear distance
is 1.5 m, and the nominal gyro noise yields a mean estimated distance of
0.431 m and 0% distance coverage. Reducing both true and assumed gyro
white-noise standard deviation tenfold yields 1.497 m and 96% coverage.
On matched colored motion the corresponding mean distances are 0.890 and
1.499 m. These controlled experiments implicate the noisy instantaneous
gyro-dependent lever sensitivity, even with the full residual-state
cross-covariance retained. Holding rear distance as a consider-state removes
this artificial learning, while keeping the prior uncertainty. A larger
white remainder is a sensitivity control and has yet to be characterized
on a physical installation. Neither an OU prior nor a small aggregate NEES
alone qualifies calibration under arbitrary vehicle motion.

#### Rear-distance bias correction

The independent geometry sensitivity described in
[Covariance consistency](covariance-consistency.md) addresses the shared
gyro-noise product in the raw rear-distance Jacobian. The repeated
500-seed campaign used the original scenarios, 100 Hz IMU, 10 Hz NHC,
nominal gyro noise, and 0.01 m/s white remainder. All 5,500 runs completed
without covariance failures or timing rejections.

| Scenario (true distance 1.5 m) | Raw mean distance | Corrected mean distance | Corrected distance RMS sigma | Corrected 95% distance coverage |
| --- | ---: | ---: | ---: | ---: |
| Straight constraints | 0.433 m | 1.527 m | 0.297 m | 92.4% |
| Ideal turns | 0.908 m | 1.504 m | 0.148 m | 100.0% |
| Colored rear velocity | 0.891 m | 1.510 m | 0.148 m | 92.6% |
| Colored rear velocity with outage | 0.768 m | 1.497 m | 0.100 m | 91.8% |

The straight case retains the 0.3 m installation prior. An independent
100-seed sweep at 0.1, 1 and 2 times true and assumed gyro white standard
deviation gives final colored-motion means of 1.509, 1.508 and 1.502 m,
respectively. Rear-distance coverage at twice nominal noise falls to 75%.
With zero independent white remainder, another 100-seed campaign gives
1.525 m on straight motion, 1.502 m on ideal turns and 1.498 m after the
colored-motion outage. The noise-induced mean bias is removed without
increasing the remainder.

At 150 s, after 120 s of colored-motion dead reckoning, the corrected
21-coordinate normalized NEES is 1.113 (raw 4.779), joint 23-coordinate
NEES is 1.069, and marginal 95% coverage is 87.4–96.2%. Position RMS
error is 9.73 m compared with predicted RMS uncertainty of 9.57 m
(position NEES/3 of 1.035). On the ideal rolling outage, the position RMS
error is 2.68 m versus 3.62 m for the raw Jacobian and 1.66 m for fixed NHC.
Across all 2,079 navigation-coordinate checkpoint comparisons in the
eleven cases, 77 have observed 95% coverage below 92% (raw 192) and
285 exceed 98% (raw 250). These counts are descriptive because checkpoints
within a run are correlated.

The 500-seed independent repeat (60001–60500) gives final colored-motion
distance means of 1.503 m without an outage and 1.502 m with an outage.
Before reacquisition,
the outage position RMS error is 9.93 m with predicted RMS uncertainty
9.57 m and full NEES/21 of 1.142. The remaining consistency issue is
primarily overconfidence in mounting roll, sensor attitude and some
gyro-bias coordinates. In the original matched outage, mounting-roll
coverage is 87.4% at 150 s and 83.6% after reacquisition despite near-zero
normalized mean error. Severe persistent slips and pitch mismatch still
violate the stationary OU assumption, while yaw-correlated slip can be
confounded with the physical distance. At strides two and five, matched
colored-motion distance coverage falls to 43% and 62%, respectively,
despite small mean errors. The results support bias correction at the
tested nominal cadence. Full covariance qualification remains incomplete.

#### Rotational consistency of the joint error reset

The mounting-roll error in the previous campaign comes from the
coupled roll and transverse-residual direction of the NHC likelihood.
The residual mean changes at each correction, so the corresponding
rotation-induced error must be transported to the new linearization
point. Withholding NHC in a paired 120-seed experiment restores
mounting-roll coverage to 95.8% after the outage (81.7% with the additive
reset). Reducing gyro white standard deviation tenfold, using a
covariance stride of one, or considering antenna height leaves the
additive-reset overconfidence. A corresponding common rotation of
ECEF velocity and attitude explains the heading and gyro-bias
overconfidence during the outage.

The corrected transverse residual and ECEF velocity retractions preserve
these observation directions through the joint covariance congruence.
The statistically qualified historical gyro fit also reduces false
information from short-window rate noise. The stationary OU parameters,
initial priors, physical IMU noise and 0.01 m/s white remainder use the
same values as the preceding campaign.

| Coordinate or statistic at 150 s, 500 paired runs | Previous | Corrected |
| --- | ---: | ---: |
| Mounting roll, 95% coverage | 87.4% | 94.4% |
| Sensor attitude, 95% coverage range | 88.8–89.2% | 95.2–95.4% |
| Third gyro correction, 95% coverage | 89.8% | 95.8% |
| Rear distance, 95% coverage | 92.0% | 94.2% |
| All navigation errors, 95% coverage range | 87.4–96.2% | 91.6–96.4% |
| Full NEES / 21 | 1.113 | 1.040 |
| Joint NEES / 23 | 1.069 | 0.999 |
| Position RMS error / RMS sigma | 9.73 / 9.57 m | 9.71 / 9.58 m |

After reacquisition at 170 s, mounting-roll coverage increases from
83.6% to 93.4% and full NEES/21 decreases from 1.117 to 1.062.
All 5,500 repeated runs across eleven cases complete with valid
covariances and no timing rejections. Observed marginal coverage
below 92% occurs in 39 of the 2,079 state-checkpoint comparisons
(77 in the previous campaign); 297 exceed 98% (previously 285).
The ideal rolling cases retain conservative uncertainty because
their physical residual is zero while the filter assumes a nonzero OU
process. The severe deterministic slip and pitch mismatch remain
outside this stationary model.

An independent repeat with 500 seeds (90001–90500) per colored-motion
case gives all 21 coordinates coverage of 93.0–96.4% at the outage end
and 92.6–96.6% after reacquisition. Across all 525 coordinate-checkpoint
comparisons in these two cases, observed 95% coverage lies between
92.2% and 97.2%. The respective full NEES/21 values
are 1.030 and 1.033, with joint NEES/23 of 0.988 and 0.975. The position
RMS error before reacquisition is 9.44 m with predicted RMS uncertainty
9.58 m. The nominal paired campaign retains modest undercoverage in
mounting pitch and yaw and the full-state NEES exceeds its pointwise
95% reference interval (0.973–1.027). The corrected model substantially
improves consistency under matched motion; strict qualification across
all driving and measurement cadences remains incomplete.

Applying the velocity retraction to GNSS-only corrections can degrade
consistency during large reacquisition updates. The final implementation
applies it only when rear-velocity NHC is accepted. In five GNSS-only
control scenarios (120 runs each), all checkpoint statistics equal
the additive velocity-reset control, including the 120 s outage
(final NEES/21 of 1.033). The NHC observation-direction transport is
therefore exercised where the corresponding constraint is present.

At 20 and 50 Hz NHC with 100 Hz IMU, the historical gyro fit improves
distance qualification compared with the short fit, but the shorter
constraint cadences remain overconfident after the colored-motion
outage. At twice nominal gyro noise the nominal-cadence distance
coverage before reacquisition is 89.2% in a 120-seed sensitivity
campaign. These configurations require further physical-model
qualification.

#### Covariance consistency at different NHC rates

The high-cadence overconfidence was isolated with matched 120-seed
synthetic controls at 50 Hz NHC and 100 Hz IMU. At the end of the
colored-motion outage, the previous model's mean squared normalized
mounting-yaw error was 2.36. Using the simulated true forward speed
only in the geometry derivative reduced that value to 0.80 and the
pitch value from 1.47 to 1.05. Using the true angular rate instead
changed the distance value from 1.82 to 1.08 while leaving yaw at
2.33. These oracle controls isolate the two noisy regressors.
The actual residual and the state estimates used the same simulated
sensor inputs throughout the controls.

The corrected forward-speed forecast is driven by statistically
qualified physical longitudinal acceleration from completed IMU
apertures, with continuous propagation through NHC updates and
covariance transport at receiver reanchors. The fixed-order rate
forecast reduces noise-driven changes of polynomial model. The
transverse error reset includes the coupled pitch/yaw and forward
speed directions. Finally the physical white spectral intensity is
held at $10^{-5}$ m²/s across NHC cadences, equivalent to the previous
0.01 m/s standard deviation at 10 Hz. None of these changes adds an
empirical state covariance multiplier.

The following independent campaign uses 500 seeds (100001–100500)
per colored-motion case and NHC cadence with a 100 Hz IMU. At 150 s,
immediately before GNSS reacquisition:

| NHC rate | Full NEES / 21 | Joint NEES / 23 | All 21 marginal 95% coverage | Mount pitch / yaw coverage | Rear distance coverage | Position RMS error / RMS sigma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 50 Hz | 1.206 | 1.168 | 74.8–96.2% | 86.8 / 74.8% | 81.4% | 9.89 / 9.54 m |
| 5 Hz | 1.029 | 1.052 | 93.2–96.0% | 93.6 / 94.6% | 95.2% | 9.67 / 9.60 m |
| 10 Hz | 1.033 | 1.028 | 93.0–96.2% | 93.0 / 94.4% | 94.6% | 9.68 / 9.60 m |
| 20 Hz | 1.035 | 1.018 | 93.0–96.2% | 93.0 / 94.4% | 94.2% | 9.68 / 9.60 m |
| 50 Hz | 1.040 | 1.019 | 92.2–96.2% | 92.2 / 93.4% | 93.8% | 9.70 / 9.60 m |

After reacquisition, mounting yaw coverage at 50 Hz is 94.0% and the
all-coordinate range is 91.8–96.2%. Across the two colored-motion
cases at 50 Hz, 2 of 525 coordinate-checkpoint comparisons have observed
coverage below 92% (58 in the matched previous profile). The corresponding
counts at 5, 10 and 20 Hz are one each. These counts are descriptive,
and full-state NEES/21 remains slightly above its 95% pointwise
reference interval of 0.973–1.027.

With zero independent white remainder, a separate 200-seed 50 Hz
paired control gives mounting pitch coverage of 90.5% (previously
79.5%), yaw coverage of 93.5% (previously 65.5%), and full NEES/21
of 1.060 (previously 1.538) before reacquisition. At 170 s, mounting
pitch and yaw coverages are 94.0% and 95.0%, respectively. Rear-distance
coverage remains low in this stronger control (87.0% at 150 s and
89.0% at 170 s), indicating residual angular-rate regressor uncertainty.
This control demonstrates the mounting correction independently of
the white remainder.

A 200 Hz IMU with 100 Hz NHC provides disjoint prediction-only
apertures for the physical regressor fits. The 200-seed matched
colored-outage control gives 91.0–96.5% coverage before reacquisition
and full NEES/21 of 1.028. The 100 Hz IMU cannot provide such
apertures when NHC is applied to every IMU sample.

#### Three-dimensional road motion

A paired 500-seed campaign at each of 10 and 50 Hz NHC adds four
scenarios: graded and banked roads, with and without transient chassis
bumps, each with continuous GNSS or a 120 s outage. The sensor
trajectory includes actual roll, pitch, three-dimensional translation
and rigid-body lever-arm motion. The grade and bank angles reach about
3.6°. Bumps add 4–6 cm of heave with transient roll and pitch, in addition
to the same stochastic lateral and vertical residuals used above.
The transverse gyro-turn constraints are withheld for these scenarios.
The graded cases use the matched-model gates and the bumped cases use
the ordinary innovation gates.

At 150 s, immediately before GNSS reacquisition:

| Road motion | NHC rate | Full NEES / 21 | All 21 marginal 95% coverage | Rear distance coverage | Mount yaw coverage | Position RMS error / RMS sigma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Planar, matched | 10 Hz | 1.033 | 93.0–96.2% | 94.6% | 94.4% | 9.68 / 9.60 m |
| Graded and banked | 10 Hz | 1.042 | 91.0–95.8% | 91.0% | 94.6% | 9.70 / 9.58 m |
| With bumps | 10 Hz | 1.103 | 80.2–96.4% | 80.2% | 93.4% | 9.70 / 9.58 m |
| Planar, matched | 50 Hz | 1.040 | 92.2–96.2% | 93.8% | 93.4% | 9.70 / 9.60 m |
| Graded and banked | 50 Hz | 1.062 | 88.2–95.8% | 88.2% | 93.6% | 9.72 / 9.58 m |
| With bumps | 50 Hz | 1.188 | 81.2–96.4% | 81.2% | 81.6% | 9.82 / 9.59 m |

Position uncertainty remains close to the observed error at the
outage endpoint. The 50 Hz bumped case has a transient inconsistency
at 80 s, just after the third bump: position RMS error reaches
8.21 m against 5.80 m predicted RMS sigma, and ECEF X velocity
coverage drops to 58.0%. By 150 s the position error and uncertainty
are close again.
Coverage of the other 20 states in the graded cases is 92.6–95.8%
at both rates combined. With bumps, rear-distance RMS error and
predicted RMS sigma are 0.105 and 0.068 m at 10 Hz and 0.079 and
0.055 m at 50 Hz. Mounting yaw at 50 Hz also develops a mean
true-minus-estimate error of −0.60°, with an RMS error of 0.85°
and predicted RMS sigma of 0.56°. The bump profile introduces
nonstationary transverse velocity and angular-rate excitation.
Their separate contributions to these errors remain to be isolated.
The current stationary residual model has limited covariance
calibration for this motion, particularly for calibration states.
All 4,000 new simulations completed with no timing rejections.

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

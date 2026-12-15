# Height learning with uncertain angular rate

The follow-up to the [first covariance campaign](covariance-results.md)
separates antenna-height learning from preservation of an uncertain installation
prior. It tests noise families, IMU rates, duration, and physical pitch/roll
excitation through the existing evaluation tool.

The current estimator develops height bias when measured angular rate supplies
both the height sensitivity and part of the velocity residual. Restricting
height gains to GNSS position substantially reduces that bias, but does not
remove its transfer through navigation cross-covariances across successive
updates. That prototype was rejected as the production correction. The retained
changes are the experiment controls, reporting, and documented findings;
production filter behavior and calibration defaults remain unchanged.

Compact evidence accompanies this page:
{download}`final-checkpoint summary (CSV) <../_static/validation/height-followup-summary.csv>`,
{download}`study protocol <../_static/validation/height-followup-protocol.md>`,
{download}`source and executable provenance <../_static/validation/height-followup-provenance.json>`,
and the {download}`rejected prototype patch <../_static/validation/height-followup-rejected-prototype.patch>`.
The patch is supplied for reproduction and is not applied to the retained
production source. It uses zero-context unified format; apply it to the stated
core revision with `git apply --unidiff-zero`. Raw reports and frozen Linux executables are in the
accompanying `imu_gnss_height_covariance_followup_2026_12_14.zip` evidence archive.

For predominantly planar operation, the supported height-specific mitigation
is a measured installation prior with the existing consider-state policy. This
preserves uncertainty and cross-covariances while holding the height mean. It
does not calibrate an unknown height or establish consistency of every other
state. The longer experiments also identify mounting-tilt overconfidence.

## Experiment design

The baseline production core is revision
`bd4baa1bdc8c2138d85e0254aac1fc7f7781a9be`. Frozen baseline and prototype
executables were captured before the campaigns. The prototype's covariance
algebra was independently verified against a double-precision arbitrary-gain
Joseph calculation and symbolic joint-update references before statistical
evaluation. It adds no latent states or temporal model; that limits what it can
correct.

The physical conditions are:

- A full 21-coordinate known Gaussian prior, with true antenna height 1.4 m and
  initial height standard deviation 0.2 m. The fixed installation is distinct
  from the uncharacterized zero-height illustrative deployment prior.
- Independent IMU aperture-mean white noise and independent 2 Hz GNSS fixes.
  Physical and assumed IMU standard-deviation multipliers are both two. Active
  accelerometer intensity is `4e-4 m²/s³`; active gyro intensity is `4e-7 rad²/s`.
- GNSS position standard deviations are `[0.8, 0.8, 1.2] m` and velocity standard
  deviations are `[0.05, 0.05, 0.08] m/s`, in ECEF coordinates.
- A planar figure eight and the same rear-reference translation and yaw with
  smooth roll/pitch. The short tilted case has amplitudes 0.1 and 0.15 rad. The
  long learning control multiplies these by three, approximately 17 and
  26 degrees. It is an informative 3D control, not a typical-road claim.
- No vehicle pseudo observations in these height comparisons. Sensor biases,
  mounting uncertainty, clock uncertainty, and all state cross-covariances
  remain present.

Discovery used 64 seeds, 20001–20064, at 50, 100, and 200 Hz. Both white-noise
families, gyro only, and accelerometer only were tested with estimated and
considered height. The code and study criteria were frozen before the 500-run
validation populations, seeds 30001–30500, at 100 Hz and durations of 60 and
600 seconds. The same seeds pair policy contrasts within each physical case.
They are not additional independent observations when reused in another case.

The study contains 12,248 completed filter executions across 96 condition
populations, including a subsequent mounting-noise diagnostic. Every requested
state and car-attitude pair is present at every scored checkpoint. Separate
reproducibility checks confirm that the retained core reproduces the baseline
case reports and position-only control reports exactly for their 64-seed
verification populations.

Receiver epochs precede each half-second boundary by 0.0025 s at all three
rates. This keeps physical GNSS times fixed, but changes their offset from the
aperture midpoint. Finite-aperture approximation therefore remains part of a
rate comparison. The noise-family controls and reduced counterexample support
the random-regressor diagnosis; a rate trend alone would not isolate it.

### Four estimator/observation controls

| Control | Height mean updates | Other observations |
| --- | --- | --- |
| Current estimator | All accepted observations | GNSS position and velocity |
| Considered height | None; prior mean and variance retained | GNSS position and velocity, with height uncertainty retained |
| Position-supported height prototype | Original accepted GNSS position marginal only | Other states still use the complete correlated likelihood |
| Position-only receiver diagnostic | Ordinary estimation from the remaining model | The entire GNSS velocity likelihood is absent from the start |

The prototype prepares position before velocity, preserves all physical
Jacobians and common input-noise factors, and uses the actual restricted gain
in its covariance update. It does not zero height sensitivity or discard
cross-covariances. The last control instead uses the existing unavailable-
velocity interface. These are different experiments.

## Scoring learning and induced bias

Let `e0` and `eT` be initial and final true-minus-estimate height errors. The
paired quantity `eT - e0` measures error acquired during the run. Positive values
mean the estimator has lowered its height estimate. Removing the sampled
initial error matters: the held-out population's initial mean error is
−0.01211 m, not exactly zero.

The tables report actual RMS error and predicted RMS uncertainty,
`sqrt(mean(P_hh))`, separately. Marginal coverage uses each trial's own variance.
Confidence intervals are pointwise across independent seeds at a fixed epoch;
time samples are not pooled as independent evidence.
Intervals for mean induced error use the Student-t approximation across paired
trial changes. MSE-ratio percentile intervals resample complete initial/final
trial pairs 4,000 times; they do not resample individual epochs. Quoted bootstrap
upper bounds are the upper endpoints of two-sided 95% intervals.

The study retains the existing nominal-95% coverage criterion: a Wilson
interval entirely inside 92–98% is a marginal pass; overlap is inconclusive.
It additionally declares a planar induced-bias tolerance of ±0.02 m. To support
that bounded claim, the entire pointwise 95% interval must lie inside the
tolerance. This is a study criterion, not a universal installation requirement.

Useful long-3D learning requires actual final MSE at most 0.6 times prior MSE,
with a paired bootstrap upper confidence bound below one. Report regression
intercept and slope alongside actual MSE reduction. A considered height has
zero intercept and unit slope; a smaller slope alone can also arise from biased
shrinkage. Covariance contraction alone is insufficient.

## Short tests can conceal the long-duration failure

With both noise families, the 64-run discovery estimates show that increasing
the IMU rate worsens the current height correction despite unchanged continuous
noise intensity and unchanged receiver rate.

| IMU rate | Current planar induced error at 60 s | Current tilted induced error | Prototype planar induced error | Accelerometer-only current planar control |
| --- | ---: | ---: | ---: | ---: |
| 50 Hz | +0.0706 m | +0.0547 m | +0.0064 m | +0.0130 m |
| 100 Hz | +0.1419 m | +0.1186 m | +0.0098 m | +0.0139 m |
| 200 Hz | +0.2299 m | +0.1898 m | +0.0166 m | +0.0136 m |

```{figure} ../_static/validation/height-followup-rate-effect.svg
:alt: Height error acquired over 60 seconds at three IMU rates, with noise-family and position-supported-gain controls.

Discovery populations, 64 runs per condition. Intervals are pointwise for the
within-run final-minus-initial error, not simultaneous bands or direct
between-policy effect intervals.
```

The held-out 500-run planar test at 60 s would make the prototype look
acceptable: height coverage is 94.6%, full-state normalized NEES is 0.9969,
and induced error is +0.00579 m with interval +0.00218 to +0.00940 m. The
600-second result changes that assessment.

### Planar motion, 600 seconds, 500 runs per control

| Control | Mean induced height error | Pointwise 95% interval | Height RMS error | Predicted RMS sigma | Height 95% coverage | Height NEES |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Current estimator | +0.70350 m | +0.69130 to +0.71570 m | 0.70593 m | 0.13588 m | 0.2% | 27.0658 |
| Considered height | 0 m | Exactly unchanged | 0.20208 m | 0.20000 m | 95.6% | 1.0210 |
| Position-supported height prototype | +0.06631 m | +0.06148 to +0.07114 m | 0.20747 m | 0.19114 m | 93.2% | 1.1787 |
| Position-only receiver diagnostic | −0.00032 m | −0.00373 to +0.00309 m | 0.20265 m | 0.19610 m | 95.0% | 1.0678 |

The prototype reduces the acquired error by about 91%, but its remaining bias
is statistically resolved and outside the declared tolerance. Its 93.2%
coverage has a Wilson interval of 90.65–95.09%, so the marginal coverage
criterion is inconclusive rather than a pass. The strong reduction relative to
a worse baseline does not establish accurate uncertainty.

Considering height preserves the sampled prior. Its coverage interval is
93.43–97.08%, inside the engineering range. This is evidence that unsupported
height changes stop; it is not evidence of new height information.

## Real 3D excitation produces learning, but does not validate every method

### Strong pitch/roll, 600 seconds, 500 runs per control

| Control | Mean final height error | Height RMS error | Predicted RMS sigma | Height 95% coverage | Final MSE / prior MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current estimator | +0.02318 m | 0.03430 m | 0.02430 m | 82.8% | 0.0288 |
| Considered height | −0.01211 m | 0.20208 m | 0.20000 m | 95.6% | 1.0000 |
| Position-supported height prototype | +0.01939 m | 0.08079 m | 0.08074 m | 95.0% | 0.1598 |
| Position-only receiver diagnostic | +0.00210 m | 0.08656 m | 0.08673 m | 94.2% | 0.1835 |

The current estimator learns a substantially more accurate height, yet its
reported uncertainty remains overconfident. The prototype's coverage passes in
this excited case, and its MSE/prior-MSE bootstrap upper bound is 0.1874. Its
final-error-versus-initial-error slope is 0.1763. This is useful learning, but it
does not negate the separate planar failure or the residual nonzero mean.

With the entire receiver velocity likelihood absent, RMS error and predicted
sigma agree closely. The MSE ratio's bootstrap upper bound is 0.2165 and the
regression slope is 0.2062. This supports position-based learning under the
tested motion. Its coverage interval, 91.79–95.93%, still overlaps the lower
engineering boundary, so the coverage classification is inconclusive at this
sample size.

```{figure} ../_static/validation/height-followup-heldout-time.svg
:alt: Actual height error, predicted uncertainty, and coverage during 600-second planar and excited-motion runs.

Held-out populations, 500 runs per condition. Each checkpoint uses one sample
per seed. Considered height preserves its initial error; decreasing actual RMS
error in the excited controls demonstrates learning.
```

Omitting valid receiver velocity is costly for navigation. In the long planar
test, full GNSS with considered height gives 3D position RMS 0.350 m and velocity
RMS 0.0540 m/s. The position-only diagnostic gives 0.693 m and 0.1660 m/s. The
diagnostic removes more than the height-regressor effect and is not recommended
as a general replacement for available GNSS velocity.

## Why a position-only height gain still accumulates bias

Consider a reduced state `(p, v, h)` in one horizontal direction. True
transverse angular rate is zero, while the measured regressor is `g = n`.
The filter's antenna-velocity sensitivity is `(0, 1, g)`. Start with diagonal
prior covariance and zero-mean navigation errors independent of gyro noise.
Let `H = P_hh`. After a velocity update with
height gain withheld, the full Joseph expression still gives

```{math}
P_{hv}^{+}=-H g K_v.
```

Propagating `p <- p + dt v` creates `P_hp = -dt H g K_v`. The next position
innovation contains the velocity-estimation effect from that same noisy
regressor. Even when the position observation has zero direct height
sensitivity, its permitted height correction has conditional mean

```{math}
E[\Delta\hat h\mid g]
=-\frac{\Delta t^2 H\hat h\,g^2K_v^2}{S_p},
\qquad
\Delta P_{hh}=-\frac{\Delta t^2H^2g^2K_v^2}{S_p}.
```

Both the downward correction and the reported variance contraction survive
correct one-epoch covariance algebra. Labeling the later observation
"position" does not erase the earlier velocity information in its prediction.
Zeroing the cross-covariances would change the uncertainty model rather than
solve the cause.

An independent 4,096-run reduced simulation confirms this path. With receiver
position sigma 0.8 m, velocity sigma 0.05 m/s, and gyro sigma 0.0063246 rad/s,
the position-supported height gain acquires 0.01470 m error at 600 s and
0.08528 m at 3,600 s. Increasing position precision to 0.05 m produces
0.23650 m induced error and 74.0% coverage at 3,600 s. These reduced-model
magnitudes are diagnostic counterexamples, not production-filter forecasts.

## Mounting tilt also needs attention

The 500-run planar experiment with height considered has full-state normalized
NEES 1.0556, outside the matched pointwise reference of approximately
0.9731–1.0272. The mounting block is the prominent excess: NEES divided by three
is 1.3715, and the two mounting-tilt coordinates each have 87.2% nominal-95%
coverage. Derived car-attitude NEES divided by three is 1.3713.

The position-supported height prototype leaves this behavior substantially
unchanged. The position-only receiver control gives mounting NEES 1.0281 and
car-attitude NEES 1.0241. A subsequent 64-run noise-family diagnostic, with
height considered, gives mounting NEES 1.6155 for gyro-only noise versus 1.0583
for accelerometer-only noise. This supports investigating angular-rate-dependent
geometry sensitivities beyond height. It is not yet a complete derivation of
the mounting error mechanism.

Preserving height is therefore a targeted mitigation. It should not be reported
as full-filter covariance qualification.

## Resulting implementation decision

The host tool retains the new tilted figure eight, noise-family controls,
physical-noise scale, common receiver phase, duration/amplitude controls,
position-only diagnostic, and per-seed height endpoints. The
[campaign reference](covariance-consistency.md#separate-noise-excitation-and-sampling-rate)
provides reproducible commands and timing limitations.

The private position-supported height-gain prototype is retained in the study
evidence as a patch, together with frozen executable hashes and raw results.
It is not part of the production filter. Existing calibration defaults are
unchanged because this study does not characterize the illustrative deployment
height prior or every caller's installation.

For a measured installation in weak road motion, use the
[explicit prior and consider policy](../api-and-conventions.md#noise-units-and-calibration-policy).
Further online calibration work needs a justified treatment of uncertain
angular rate, including the correlations introduced by any averaging or latent
rate model. A magnitude threshold on the same noisy sample, a local gain mask,
or covariance inflation alone does not establish that treatment. New candidates
should retain the short/long planar controls, strong-motion learning controls,
all state-block checks, and independent held-out seeds used here.

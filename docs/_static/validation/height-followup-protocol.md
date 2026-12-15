# Height covariance follow-up protocol

This study follows covariance-suite revision bd4baa1bdc8c2138d85e0254aac1fc7f7781a9be.
The primary question is whether a position-supported height correction reduces
the rate-regressor bias while preserving calibrated uncertainty and useful
learning. It is not assumed to eliminate errors-in-variables bias.

## Physical and stochastic controls

- Known Gaussian prior, independent seed streams, production filter, no vehicle
  pseudo measurements in the principal height contrasts.
- Planar figure eight and the identical reference translation/yaw with sinusoidal
  roll/pitch. All six rigid-body derivatives use the analytic trajectory.
- Both white-noise families, gyro only, and accelerometer only. Physical and
  assumed standard-deviation multipliers are both two. Continuous intensities
  are held fixed across 50, 100, and 200 Hz. Inactive noise draws are still consumed.
- Receiver fixes remain 2 Hz with the same per-fix covariance. Physical fix times
  precede each half-second boundary by 0.0025 s at every IMU rate. This common
  phase lies within each aperture; it is not its midpoint at every rate.
- Policy and noise-family contrasts at a fixed rate share seeds. IMU samples at
  different rates represent different apertures and are not claimed to be paired.
- An explicit position-only receiver control removes velocity observations while
  preserving all receiver draws. It diagnoses a mechanism; it is not an intended
  replacement for a receiver that supplies useful velocity.

## Screening and held-out validation

1. Discovery uses 64 seeds 20001 through 20064, 60 s duration, all three rates,
   all three noise families, both estimated and considered height policies, and
   both motion scenarios.
2. Long discovery uses the same 64 seeds at 100 Hz, both noise families, 600 s,
   and roll/pitch amplitude multiplier three. The planar contrast remains planar.
3. Held-out tests use 500 new seeds 30001 through 30500 after the candidate code
   is frozen: the 100 Hz two-sensor comparison at 60 s and the 600 s planar and
   3D learning contrasts. Additional rate/noise contrasts are reported explicitly
   as targeted diagnostics, not a new independent qualification.

## Statistics and interpretation

At each fixed physical checkpoint use independent trials, never treat time
samples from one run as independent. Retain every requested seed and failure.
Report full-state/block NEES, marginal 68/95/99% coverage, Wilson intervals,
mean error, RMS error, predicted RMS uncertainty, and innovation diagnostics.

Height-specific comparisons use paired initial and final error. Report the mean
induced change and its pointwise interval, and regress final error on initial
error: a considered height has slope one; informative learning should reduce
actual mean-squared error, not only reported variance. A near-zero raw mean
in one finite prior sample is not sufficient evidence of no induced bias.

The existing 92–98% engineering range for nominal 95% marginal coverage remains
the declared coverage criterion. A Wilson interval fully inside is a marginal
pass; overlap is inconclusive; a wholly disjoint interval is a failure. These
are pointwise classifications, not family-wide guarantees.

For planar height use an additional practical induced-bias tolerance of ±0.02 m;
the entire pointwise 95% interval must lie inside to support that bounded claim.
For the long 3D learning contrast, require final height MSE at most 0.6 times the
considered/prior MSE, with a paired bootstrap upper confidence bound below one.
Always inspect the other state blocks and failures before recommending a change.

A reduced p/v/h counterexample already demonstrates possible residual indirect
bias through cross-time covariance. Passing this finite study therefore cannot
justify an assertion of exact unbiasedness or a universal calibration guarantee.

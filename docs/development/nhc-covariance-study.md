# NHC temporal model and covariance study

**Study checkpoint — December 2026.** How well does a temporal rear-axle
velocity model describe navigation uncertainty during normal driving, GNSS
outages, and three-dimensional road motion?

The two-residual Gauss-Markov model substantially improves covariance
consistency during matched stochastic driving. After correcting noisy
geometry regressors and rotational error transport, it provides approximately
9.7 m position RMS error after a 120 s GNSS outage with 9.6 m predicted RMS
uncertainty, consistently across 5–50 Hz NHC. Smooth road grade and banking
preserve most of that agreement. Suspension-like bumps and persistent slip
still degrade installation-state calibration, particularly rear distance and
mounting yaw. High-rate NHC also underestimates transient position and
velocity error immediately after a bump.

This report describes the host diagnostic implementation available under
`diagnostic-innovations`. The embedded and automatic-startup profiles
continue to use the original 21-state model. See the
[estimator formulation and campaign method](covariance-consistency.md)
and [detailed experimental history](covariance-results.md).

## Model and experiment

The NHC observes the transverse velocity of the rear reference point.
For a longitudinal IMU-to-rear distance $L$ and body angular rate $\omega_c$,
the lateral and vertical components are

$$
v_{y,\mathrm{rear}} = v_{y,\mathrm{IMU}} - L\omega_z, \qquad
v_{z,\mathrm{rear}} = v_{z,\mathrm{IMU}} + L\omega_y.
$$

The augmented filter estimates two correlated-in-time physical residual
velocities in addition to the 21 navigation errors. The independent scalar
processes obey $ds_i = -s_i\,dt/\tau_i + \sqrt{2\sigma_i^2/\tau_i}\,dW_i$.

| Quantity | Lateral | Vertical |
| --- | ---: | ---: |
| Stationary standard deviation $\sigma$ | 0.20 m/s | 0.10 m/s |
| Correlation time $\tau$ | 10 s | 5 s |
| Independent white spectral intensity | $10^{-5}$ m²/s | $10^{-5}$ m²/s |

The joint update retains the covariance of each residual's endpoint and
integral over an IMU aperture, its cross-covariances with navigation, and
the error reset after nonlinear state injection.

The principal campaigns use sampled known priors, independent rigid-body
sensor truth, 100 Hz IMU, 2 Hz GNSS and covariance stride five. Each
configuration has 500 independent seeds unless stated otherwise. The
colored-motion outage withholds GNSS from 30 to 150 s. Accuracy is measured
as 3D position RMS error, with covariance-derived RMS sigma
$\sqrt{\operatorname{mean}(\operatorname{tr}P_{\mathrm{pos}})}$.
The normalized full-state NEES target is one and marginal coverage target
is 95%. At 500 independent runs the pointwise 95% NEES/21 reference
interval is 0.973–1.027.

## Why the model changed

The original fixed white NHC significantly underestimates uncertainty
when rear velocity is temporally correlated. Increasing the independent
lateral and vertical spectral intensities adaptively produces conservative
position uncertainty and loses useful information during outages.
Representing the persistent component with two physical velocity states
preserves the frequency-dependent aiding.

```{figure} ../_static/validation/nhc-study/profile-comparison.svg
:alt: Position RMS error and predicted uncertainty, and full normalized NEES, for the fixed, adaptive, initial Gauss-Markov and corrected Gauss-Markov profiles.
:target: ../_static/validation/nhc-study/profile-comparison.svg

Colored-motion outage endpoint at 150 s. Earlier 10 Hz profiles use seeds
40001–40500. The current 10 Hz profile uses seeds 100001–100500.
The log position axis includes the unaided outage control.
```

| 10 Hz profile | Position RMS error / sigma | NEES / 21 |
| --- | ---: | ---: |
| Fixed NHC | 11.82 / 6.46 m | 2.414 |
| Adaptive lateral and vertical | 12.33 / 19.43 m | 0.845 |
| Initial Gauss-Markov | 10.11 / 9.56 m | 4.779 |
| Distance and rotation corrections | 9.71 / 9.58 m | 1.040 |
| Current Gauss-Markov | 9.68 / 9.60 m | 1.033 |
| NHC withheld | 250.18 / 246.75 m | 1.034 |

Three estimator defects were isolated using paired synthetic controls.

1. **Rear-distance bias.** The noisy instantaneous gyro enters both the
   rear-velocity residual and the distance derivative. Independent
   prediction-aperture rate estimates remove their shared noise product.
   At a true distance of 1.5 m, the final mean on a colored outage moves
   from 0.768 m to 1.497 m.
2. **Rotational error reset.** Joint retractions transport the coupled
   residual, mounting and ECEF velocity errors through injection.
   At 150 s, mount-roll coverage increases from 87.4% to 94.4%, and
   sensor-attitude coverage from 88.8–89.2% to 95.2–95.4%.
3. **High-rate geometry.** A physical forward-speed forecast, a fixed-order
   historical rate fit and cadence-independent white spectral intensity
   reduce false mounting and rear-distance information. Oracle tests
   isolated the forward-speed and angular-rate derivatives separately.
   The final forecast uses measured IMU apertures.

The same nominal IMU noise, OU process parameters, and original narrow
white remainder are retained in these corrections.

## Consistency across NHC rates

```{figure} ../_static/validation/nhc-study/rate-coverage.svg
:alt: Heatmap showing empirical 95% coverage for every navigation error coordinate at 5, 10, 20, 50 and 100 Hz, and the previous 50 Hz model.
:target: ../_static/validation/nhc-study/rate-coverage.svg

Matched planar colored-motion outage at 150 s. All columns use 500 paired
seeds 100001–100500 except 100 Hz NHC, which uses a 200 Hz IMU and 200
seeds. Mounting pitch, yaw and rear-distance coverage improve markedly
relative to the earlier 50 Hz profile. Position, velocity and sensor
attitude are expressed in ECEF, while mounting error is in car axes.
```

| NHC rate | NEES / 21 | Joint NEES / 23 | All 21 coverage | Position RMS error / sigma |
| --- | ---: | ---: | ---: | ---: |
| Previous 50 Hz | 1.206 | 1.168 | 74.8–96.2% | 9.89 / 9.54 m |
| 5 Hz | 1.029 | 1.052 | 93.2–96.0% | 9.67 / 9.60 m |
| 10 Hz | 1.033 | 1.028 | 93.0–96.2% | 9.68 / 9.60 m |
| 20 Hz | 1.035 | 1.018 | 93.0–96.2% | 9.68 / 9.60 m |
| 50 Hz | 1.040 | 1.019 | 92.2–96.2% | 9.70 / 9.60 m |

Even the corrected full NEES/21 lies slightly above its pointwise reference
interval at several cadences. A zero-white-remainder control at 50 Hz
also retains 87.0% rear-distance coverage. Calibration is close under
matched motion, with residual statistical discrepancies.

## Three-dimensional driving

Four additional cases include graded and banked roads with continuous
GNSS or the same outage, each with or without transient chassis bumps.
The car's forward direction follows the 3D road tangent. Smooth roll and
pitch reach approximately 3.6°. The bump variants add 4–6 cm heave pulses
with 0.19–0.28 s Gaussian widths, transient roll and pitch, and up to
1.39 m/s² additional vertical acceleration. IMU and GNSS measurements
are generated consistently from the same motion and lever arms.
Gyro-turn constraints are withheld because legitimate transverse body
rates are present. Bumps use ordinary innovation gates, while the smooth
graded cases use the matched-model gates.

```{figure} ../_static/validation/nhc-study/road-coverage.svg
:alt: Coverage heatmap of all 21 navigation error coordinates comparing planar motion, grades and bumps at 10 Hz and 50 Hz.
:target: ../_static/validation/nhc-study/road-coverage.svg

The graded and banked roads retain good coverage for most states.
Bumps strongly reduce rear-distance coverage at both cadences and
mounting-yaw coverage at 50 Hz.
```

| Road | NHC rate | NEES / 21 | Rear distance 95% | Mount yaw 95% | Position RMS error / sigma |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planar | 10 Hz | 1.033 | 94.6% | 94.4% | 9.68 / 9.60 m |
| Graded | 10 Hz | 1.042 | 91.0% | 94.6% | 9.70 / 9.58 m |
| Bumps | 10 Hz | 1.103 | 80.2% | 93.4% | 9.70 / 9.58 m |
| Planar | 50 Hz | 1.040 | 93.8% | 93.4% | 9.70 / 9.60 m |
| Graded | 50 Hz | 1.062 | 88.2% | 93.6% | 9.72 / 9.58 m |
| Bumps | 50 Hz | 1.188 | 81.2% | 81.6% | 9.82 / 9.59 m |

```{figure} ../_static/validation/nhc-study/road-outage.svg
:alt: Position, rear-distance and mounting-yaw RMS error and predicted RMS uncertainty before, during and after a GNSS outage at 50 Hz NHC, with and without bumps.
:target: ../_static/validation/nhc-study/road-outage.svg

The position error and uncertainty converge near the end of the outage.
At 80 s, immediately after the third bump, 50 Hz position RMS error
reaches 8.21 m against 5.80 m predicted sigma and the ECEF X velocity
coverage drops to 58.0%.
For the bumped 50 Hz road, rear-distance RMS error is 0.079 m at
150 s against 0.055 m predicted sigma. Mounting-yaw RMS error is 0.85°
against 0.56° predicted sigma, with a mean true-minus-estimate error
of −0.60°. The mismatch persists after GNSS reacquisition.
```

## Remaining model limitations

The present vertical residual has a 5 s correlation time. Suspension-like
motion introduces much faster dynamics and may correlate transverse
velocity with pitch rate. The rear-distance derivative is proportional to
angular rate, and mounting angles affect the projection of forward
velocity. These coupled directions make physical chassis motion a possible
source of spurious calibration information. The bump study demonstrates the
transient navigation and persistent calibration inconsistency.
Independent heave, pitch and rate-regressor controls
are needed to isolate its mechanism.

Persistent deterministic mismatch also remains outside the stationary
residual model. At 50 Hz with 120 seeds per scenario, yaw-correlated slip
gives 62.5% rear-distance coverage, severe sideslip gives 0% mounting-yaw
coverage, and persistent pitch mismatch gives 0% mounting-pitch coverage.
This motivates physical characterization of the lateral and vertical
motion processes before revising their state dynamics. Joint calibration of
all 21 navigation states under general road motion remains open.

## Reproduce and inspect

Build the release visualizer and run the final matched and 3D campaigns
from the repository root:

```bash
cargo build -p fusion_tools --release --bin visualizer --locked
for stride in 20 10 5 2; do
  target/release/visualizer --consistency-suite --consistency-gauss-markov-nhc \
    --consistency-cases colored_nhc,colored_nhc_outage \
    --consistency-covariance-stride 5 --consistency-pseudo-stride "$stride" \
    --consistency-runs 500 --synthetic-seed 100001 --profile-only \
    --consistency-output "target/nhc-study/planar-$stride"
done
for stride in 10 2; do
  target/release/visualizer --consistency-suite --consistency-gauss-markov-nhc \
    --consistency-cases graded_road,graded_road_outage,bumpy_road,bumpy_road_outage \
    --consistency-covariance-stride 5 --consistency-pseudo-stride "$stride" \
    --consistency-runs 500 --synthetic-seed 100001 --profile-only \
    --consistency-output "target/nhc-study/road-$stride"
done
```

The previous 50 Hz profile control adds
`--consistency-gm-per-update-white-remainder --consistency-gm-roll-only-residual-reset --consistency-gm-adaptive-rate-fit --consistency-gm-instant-speed-regressor`.
For 100 Hz NHC use `--synthetic-imu-hz 200 --consistency-pseudo-stride 2 --consistency-runs 200`.

The archived CSVs cover the final rate and road campaigns at every
checkpoint and selected endpoints from the historical and model-mismatch
campaigns. Each row identifies the profile, scenario, sampling rates,
first seed, run count and epoch. State errors are in the native units of
the [21-coordinate error convention](covariance-consistency.md).

- [Checkpoint metrics](../_static/validation/nhc-study/checkpoints.csv)
  include position error and uncertainty, full and joint NEES, calibration
  error and coverage, residual coverage and overall NHC acceptance.
- [All 21 state coordinate metrics](../_static/validation/nhc-study/states.csv)
  include mean error, RMS error, RMS sigma, normalized error moments and
  pointwise Wilson coverage intervals.

Regenerate the figures using the archived data:

```bash
uv run --python 3.12 --with matplotlib==3.10.8 python scripts/plot_nhc_study.py
```

All 4,000 new road-motion simulations completed without covariance failure
or timing rejection. Workspace tests, Clippy, default and portable-math
core checks, release covariance and synthetic rear-distance/timestamp
regressions passed.

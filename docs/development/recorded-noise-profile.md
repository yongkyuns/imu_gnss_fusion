# Recorded IMU noise profile

The built-in automotive profile uses physical noise intensities estimated from
raw quiet intervals in the nine committed recordings. The audit reads only
`imu.csv.gz` and `gnss.csv.gz`; reference navigation outputs are not inputs to
the selection, statistics or profile values.

## Reproduce

```bash
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/characterize_recorded_noise.py \
  --output target/noise-characterization
```

The script writes `raw-quiet-noise.json` and `white-intensity.csv`. The JSON
retains per-recording and per-stop statistics, untrimmed comparisons, stopped
means and ten-second means. `--dataset NAME` restricts the audit to a recording;
repeat the option for a subset.

## Quiet intervals and averaging

An IMU interval is eligible when both bracketing receiver speeds are below
0.35 m/s, their separation is at most two seconds, the gyro norm is below
0.03 rad/s, and the specific-force norm differs from 9.80665 m/s² by less than
0.3 m/s². Sample intervals must be positive and no longer than 1.5 times the
recording's median interval. Both receiver endpoints are used for this offline
audit; this selection does not use future data in the navigation runtime.

Stops must last at least five seconds. One second is removed at each boundary
to reduce brake-release, suspension and settling motion. The resulting data
contain **49 stops and 1,071.77 seconds**. Untrimmed results are also retained so
the influence of this selection remains visible.

Each cluster contains whole physical IMU apertures and uses duration-weighted
means. Cluster sizes approximate 0.1, 0.5, 1, 5 and 10 seconds without
interpolating or smoothing the source. For disjoint adjacent means
$\bar y_i,\bar y_{i+1}$ with durations $T_i,T_{i+1}$, white intensity $Q$ implies

$$
\operatorname{Cov}(\bar y_{i+1}-\bar y_i)
=Q\left(T_i^{-1}+T_{i+1}^{-1}\right).
$$

For each axis the reported estimate is

$$
\widehat Q=
\frac{\sum_i(\bar y_{i+1}-\bar y_i)^2}
     {\sum_i(T_i^{-1}+T_{i+1}^{-1})}.
$$

For equal durations $\tau$, this is $\tau\sigma_A^2(\tau)$, where
$\sigma_A^2$ is the two-cluster Allan variance. The output includes each stop's
estimate and its 10th, 50th and 90th percentiles, in addition to the pooled
estimate. Differences across averaging durations expose motion or correlated
noise that a single reported sample variance would conceal.

## Measurements

The following table gives the largest axis of the pooled 0.1-second estimate
for each recording. Gyro intensity is in rad²/s; accelerometer intensity is in
m²/s³.

| Recording | Stops | Retained time, s | Maximum gyro intensity | Maximum accelerometer intensity |
| --- | ---: | ---: | ---: | ---: |
| `urban-short-turn-loop-nominal-001` | 2 | 16.61 | 1.94e-8 | 1.14e-5 |
| `urban-short-turn-loop-nominal-002` | 1 | 12.00 | 6.04e-9 | 1.60e-5 |
| `urban-long-turn-loop-nominal-001` | 2 | 10.75 | 1.45e-8 | 3.34e-5 |
| `urban-mixed-turns-nominal-001` | 6 | 71.83 | 4.48e-8 | 3.83e-5 |
| `parking-lot-figure8-nominal-001` | 1 | 16.30 | 1.43e-8 | 8.01e-6 |
| `urban-stop-go-large-mount-001` | 4 | 195.72 | 1.60e-8 | 5.90e-6 |
| `mixed-road-long-drive-large-mount-001` | 9 | 196.09 | 7.90e-9 | 1.24e-5 |
| `mixed-road-long-drive-large-mount-002` | 9 | 270.49 | 5.98e-9 | 5.39e-6 |
| `covered-parking-urban-drive-gnss-outage-001` | 15 | 281.97 | 1.25e-8 | 1.11e-5 |

Across all axes and recordings, pooled gyro intensity at 0.1 seconds ranges
from 1.90e-9 to 4.48e-8 rad²/s. At 0.5 and 1 second the per-stop median ranges
are 1.18e-9–2.87e-8 and 6.98e-10–5.37e-8 rad²/s respectively. Larger pooled
longer-duration estimates occur in individual intervals with changing mean
rates. The speed and magnitude gates admit some creeping, rocking and settling;
those changes are not evidence of a larger white-noise floor.

At 0.1 seconds the pooled accelerometer range is 4.43e-7–3.83e-5 m²/s³. Longer
averaging can either suppress vibration or increase the estimate through
low-frequency motion. These short intervals do not establish a white plateau
on every axis.

Changes between well-separated stopped gyro means also require correction
drift in the model. For example, the gyro-y changes from the first to last
retained stops are 5.03e-4 rad/s over 386 seconds in the stop/go recording,
1.18e-3 rad/s over 1,268 seconds in long-drive-001, and 9.34e-4 rad/s over
2,026 seconds in covered parking. Stopped orientation changes can alter the
sensor's projection of Earth rate by at most $2\Omega_E$. After allowing that
full amount, the remaining squared mean changes divided by the Brownian
mean-difference time kernel are approximately 3.30e-10, 8.48e-10 and
3.07e-10 rad²/s³. Vehicle motion and sensor drift remain confounded in these
estimates; they are not laboratory bias-instability measurements.

## Configured baseline and scope

The 0.1 s pooled per-axis white noise density estimates from the quiet intervals
are $2.43,2.98,2.26\times10^{-3}$ m/s²/√Hz for accelerometer and
$8.21,9.81,8.39\times10^{-5}$ rad/s/√Hz for gyro. The selected isotropic
densities are 0.003 and 0.0001 in these units.

| Quantity | Previous intensity | Current baseline intensity |
| --- | ---: | ---: |
| Accelerometer white noise (m²/s³) | 1e-4 | 9e-6 |
| Gyro white noise (rad²/s) | 1e-7 | 1e-8 |
| Gyro correction random walk (rad²/s³) | 1e-9 | 1e-9 |
| Lateral rear-point velocity (m²/s) | 0.05 | 0.0045 |
| Vertical rear-point velocity (m²/s) | 0.05 | 0.05 |

The lateral constraint intensity scales with the accelerometer white-intensity
ratio of 0.09 to preserve relative weighting in near-rigid rolling. This is
a design calibration supported by ideal-motion accuracy, while physical
lateral rolling variation requires further likelihood characterization.
The vertical intensity retains its original value.

These values are continuous intensities. A physical mean over duration $T$
has covariance $Q/T$, while its integrated increment has covariance $QT$.
At 100 Hz the white standard deviations of the aperture-mean acceleration
and angular rate are 0.03 m/s² and 0.001 rad/s respectively.

## Baseline qualification

The paired synthetic study used 100 Hz IMU, 2 Hz GNSS, the Allan-derived
generating intensities, white receiver noise matched in both filters, and
main's 21-state estimator. The 10/20/50 Hz NHC rate results were closely
aligned. At 50 Hz, 500 independent seeds (80101–80600) qualified the rigid
grade/bank and parking/reversing cases with a 120 s GNSS outage.

| Profile | Grade horizontal RMS (m) | Parking horizontal RMS (m) | Grade NEES/21 | Parking NEES/21 |
| --- | ---: | ---: | ---: | ---: |
| Previous baseline | 1.109 | 1.497 | 0.291 | 0.325 |
| Allan IMU, previous NHC | 1.445 | 3.112 | 0.622 | 0.688 |
| Allan IMU, lateral calibration | 0.697 | 0.910 | 0.586 | 0.661 |

Relative displacement RMS across five simulated reverse arcs per seed
decreased from 1.120 m to 0.482 m. The wrong-direction count decreased from
44/2,500 to 0/2,500. Without NHC, four 300-seed cases including matched bias
random walk produced normalized joint NEES from 1.006 to 1.045 for the
Allan IMU model, with marginal coverages of 92.0–97.3%.

[![Independent qualification of all 21 navigation states](../_static/validation/allan-imu-baseline/qualification-all-states.png)](../_static/validation/allan-imu-baseline/qualification-all-states.png)

The 21-state covariance remains conservative in rigid rolling. The
lateral calibration becomes overconfident in the separate correlated
rolling-point variation control (grade joint NEES/21 26.15 and minimum
marginal coverage 12% at 50 Hz). The resulting baseline is used for further
filter studies and requires subsequent physical vehicle-motion qualification.

[![Recorded parking and reverse playback](../_static/validation/allan-imu-baseline/recorded-nhc-control.png)](../_static/validation/allan-imu-baseline/recorded-nhc-control.png)

The covered-parking comparison shows a smooth estimated lateral-calibration
trajectory close in shape to the previous baseline during the 1170–1180 s
parking maneuver. The recorded comparison is qualitative and the reference
trajectory is excluded from the error assessment. The research sweep
(22,600 valid runs in the study workspace based on `d188f4c`) is retained in
the [checkpoint results](../_static/validation/allan-imu-baseline/navigation-summary.csv)
and [all 21 coordinate results](../_static/validation/allan-imu-baseline/all-21-states.csv).
The `main` labels in those results identify the previous baseline at
`7364032`; the `lateral` labels identify the selected configuration.
For a 50 Hz replay, use the [previous profile](../_static/validation/allan-imu-baseline/previous-main.json)
and [selected profile](../_static/validation/allan-imu-baseline/allan-lateral.json).

The profile does not identify temperature effects, a complete Allan curve,
cross-axis noise correlations, accelerometer correction drift, receiver error
statistics, clock drift or vehicle-constraint residual intensities. Those
quantities require separate characterization. Quiet-window consistency checks
still matter: a white-noise setting cannot make a rotating vehicle into a
stationary calibration observation. Recorded navigation comparisons evaluate
the resulting behavior separately, and their reference trajectories remain
estimates rather than independent field ground truth.

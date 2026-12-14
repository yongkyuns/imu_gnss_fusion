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

| Quantity | Per-axis intensity | Interpretation |
| --- | ---: | --- |
| Accelerometer white noise | 1e-4 m²/s³ | Above the pooled 0.1-second estimates, with margin for the observed vibration |
| Gyro white noise | 1e-7 rad²/s | Above all 0.1-second pooled estimates and the per-stop medians through one second |
| Gyro correction random walk | 1e-9 rad²/s³ | Order-of-magnitude allowance for the observed long-term stopped-mean changes |

The selected white values are common isotropic bounds for this recording
family. They are stored as continuous intensities: a physical mean over
duration $T$ has covariance $Q/T$, while its integrated increment has covariance
$QT$. The one-second gyro mean therefore has a white standard deviation of
approximately 3.16e-4 rad/s per axis. Changing sample rate does not require
retuning these configuration values.

The profile does not identify temperature effects, a complete Allan curve,
cross-axis noise correlations, accelerometer correction drift, receiver error
statistics, clock drift or vehicle-constraint residual intensities. Those
quantities require separate characterization. Quiet-window consistency checks
still matter: a white-noise setting cannot make a rotating vehicle into a
stationary calibration observation. Recorded navigation comparisons evaluate
the resulting behavior separately, and their reference trajectories remain
estimates rather than independent field ground truth.

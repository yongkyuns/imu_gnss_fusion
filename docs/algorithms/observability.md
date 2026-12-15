# Observability and motion assumptions

A useful position estimate does not imply that every mounting, timing or geometry
parameter has been identified. *Observability* asks whether the available motion
and observations can distinguish one unknown from the others. It depends on the
trajectory, the physical assumptions and the joint prior, not only on whether a
residual is small.

This page explains how to interpret the filter's calibration estimates. The
[measurement models](navigation-filter.md#observations) define the equations;
[initialization](initialization.md) defines the readiness tests. Readiness is a
reported criterion, while observability is a property of the estimation problem.

## What different motion can reveal

| Available motion or observation | Information it can provide | Remaining ambiguity |
| --- | --- | --- |
| Qualified stationary gravity | Sensor tilt relative to gravity | Heading; how tilt divides between mounting and car bank/pitch. |
| Informative IMU/GNSS velocity change | Initial sensor yaw through matched directions | Weak change transverse to gravity leaves yaw uncertain. |
| Moving rear-point velocity | Car course and initial mounting yaw under the selected travel direction | Forward/reverse ambiguity and sideslip. |
| Qualified vertical-axis turns | Direct sensitivity to two mounting-tilt coordinates | No direct car-down-axis mounting twist sensitivity in the ideal turn. |
| Changing rotational motion with known levers | Information about lever geometry and calibration | Constant curvature can confound mounting, distance, gyro correction and delay. |
| Changing antenna velocity/acceleration | Information about residual clock offset | Constant velocity can resemble a position offset. |

These are local relationships under the model. A trajectory can contain several
kinds of useful motion and still violate the assumptions behind a constraint.

## Direct sensitivity, correction and identification

Three related quantities answer different questions:

| Quantity | Question |
| --- | --- |
| Observation Jacobian $\mathbf H$ | Does changing this state directly change this observation near the current trajectory? |
| Joint gain $\mathbf K$ | Given all retained correlations, how should this residual change the estimated state? |
| Observability over the trajectory | Can the available observations separate this state from the other unknowns? |

For estimated coordinate $j$, the gain row is

$$
\mathbf K_j
=\operatorname{Cov}(\delta z_j,\Delta\mathbf y)\mathbf S^{-1}.
$$

A zero direct Jacobian column need not imply a zero gain row. For example, an
observation that directly constrains mounting tilt can also correct a correlated
gyro offset. Conversely, that correction does not create an independent
measurement of every indirectly updated parameter. Reduced covariance must be
interpreted with the model and prior that produced it.

All estimated coordinates use the complete accepted joint correction. Coarse
alignment does not mask gain rows by observation type. An explicit
`CalibrationPolicy` may hold a calibration mean fixed while retaining its
uncertainty and its effect on other estimates; see
[calibration policy](../api-and-conventions.md#noise-units-and-calibration-policy).

## Mounting tilt and car bank

At rest, gravity establishes the direction of local vertical in sensor axes.
That direction alone cannot separate mounting tilt from vehicle bank or pitch.
The initial prior retains this uncertainty.

Gyro turn observes the forward/right components of the **car body angular rate**.
A horizontal turn with nonzero bank can violate the small-transverse-rate
assumption even when Euler roll and pitch remain constant. A small residual
therefore does not establish that bank has been distinguished from mounting
error.

For the ideal rate $\hat{\boldsymbol\omega}_{ec}^{c}
=[0,0,\omega_c]^{\mathsf T}$, the mounting Jacobian is

$$
\mathbf H_{T,\psi_{c\tilde c}}
=\begin{bmatrix}0&\omega_c&0\\-\omega_c&0&0\end{bmatrix}.
$$

The first two mounting directions become informative when the turn rate is
nonzero. The third column is zero: this ideal observation supplies no direct
mounting-twist information. Gyro-correction and Earth-rate sensor-attitude
terms remain in the complete model, and prior correlations can convey a
correction to other coordinates.

The sustained-turn test establishes excitation, while the deployment's motion
profile establishes applicability. Unsupported bank, suspension or slip
intervals should omit the affected constraint rows. Arbitrarily inflating
variance does not derive a valid physical model for those intervals.

## Rear-axle distance

The rear-axle constraint applies at the rear reference point, not at the IMU.
For its estimated rearward distance, the direct lateral/vertical column is

$$
\mathbf H_{N,\ell_R}
=\begin{bmatrix}-\hat\omega_{ec,3}^{c}\\\hat\omega_{ec,2}^{c}\end{bmatrix}.
$$

Straight motion supplies no direct distance information. Constant curvature can
make a distance change resemble mounting yaw, gyro correction or clock offset.
Changing qualified motion and realistic joint priors help separate them. The
constraint also requires small transverse slip or lift at the rear point;
rotating the IMU velocity into car coordinates alone does not establish that
condition.

## Antenna height

Antenna position observes the sum of IMU position and the rotated lever. At a
fixed attitude, a change in one can be absorbed by the other. A purely vertical
antenna lever has no rotational velocity during pure car-vertical yaw.
Consequently, planar yaw turns alone do not identify antenna height.

Use a measured installation prior. Online refinement needs qualifying pitch/roll
excitation or independent geometry information that distinguishes height from
the other state errors. The length remains an uncertain constant; the filter
does not add artificial process noise to make it appear adaptive.

Excitation is necessary but does not by itself establish calibrated online
height uncertainty. The velocity sensitivity uses measured angular rate, whose
noise also enters the residual. The [height consistency study](../development/height-learning-study.md)
finds biased height corrections under both planar and excited motion. A tested
position-supported gain reduces the direct effect but leaves an indirect path
through navigation cross-covariances across successive updates. For weak road
motion, use a credible installation prior with
`config.filter.calibration.antenna_height = false`; see the
[configuration example](../api-and-conventions.md#noise-units-and-calibration-policy).

## Clock offset

A positive offset moves the observation to $t_g-\hat\tau$. At constant velocity,
a position offset and a timestamp offset can produce the same residual.
Velocity adds little timing information without changing motion.

The correct timing column is the negative time derivative of the **antenna**
prediction, including lever motion. Using only the IMU's colocated velocity or
acceleration changes that model. Packet delivery latency is separate and is
handled by the stream buffer; it is not a reason to estimate a different physical
acquisition time.

When online identification is unsupported, a characterized finite prior and
`CalibrationPolicy.time_offset = false` can retain time-offset uncertainty while
holding its mean. This does not make the timing error known exactly.

## Noise correlation and consistency

The shared factor retains correlations among the prior, prediction and
observations that use the same IMU sample. This is essential even when every
individual residual looks reasonable. Independent scalar processing without
those shared columns would produce a different uncertainty model.

The [sparse constraint schedule](navigation-filter.md#constraint-cadence) uses
one selected aperture to represent a longer eligible span. Its duration scaling
changes only the independent constraint-noise covariance. It does not average
skipped sensor samples or preserve their complete likelihood. Motion and
sensitivity changes between scheduled opportunities can therefore change
identification and statistical rejection. Evaluate the selected stride with
the motion assumptions and noise profile; equal elapsed time alone does not
establish equal information.

White-noise duration conversion is also conditional on the physical process.
Persistent sideslip, road bank, suspension motion or receiver smoothing does
not become independent white noise when variance is divided by an interval.
Characterize the residual process and accepted receiver cadence against an
independent reference before treating that approximation as supported.

When reviewing a run, inspect motion, reference errors and uncertainty together.
A plateau in a weakly excited parameter can be expected; a confident wrong
estimate can indicate an invalid prior, incorrect coordinate conversion,
unsupported constraint or missing error correlation. Innovation correlation
alone does not identify which physical model is wrong.

The [navigation diagnostics](../navigation-diagnostics.md) expose block editing,
readiness and uncertainty. The [test reference](../testing.md) describes the
synthetic limiting cases and recorded comparisons. Those checks support the
stated scenarios; they do not establish global convergence or all road/sensor
conditions.

The direct sensitivities above are implemented in
[`gyro_turn.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/measurement/gyro_turn.rs),
[`rear_axle.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/measurement/rear_axle.rs)
and the [GNSS measurement models](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/sensor_fusion/src/navigation/measurement).
Their full derivations and limiting cases are in the
{download}`mathematical formulation <../navigation-filter-formulation.pdf>`.

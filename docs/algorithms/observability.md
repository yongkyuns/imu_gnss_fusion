# Observability and motion assumptions

An observation's nonzero Jacobian column is a local sensitivity. It does not by
itself establish that a parameter can be separated from all other unknowns over
the available trajectory. Joint priors, sustained excitation, model validity and
cross-covariances matter.

## Mounting tilt and car bank

Gravity determines the sensor's tilt relative to local gravity. It does not
uniquely determine how that tilt is divided between car bank and mounting.
Gyro-turn observes small transverse **car body angular rates**. A horizontal
turn with nonzero bank can violate this assumption even when Euler roll and
pitch remain constant.

A small residual does not establish that a banked turn has been separated from
mounting error. Deployments must qualify the supported motion conditions and
constraint-error intensity. Unsupported intervals omit the corresponding rows;
they are not made valid by arbitrary variance inflation.

An ideal vertical-axis turn has direct mounting sensitivity to the two tilt
coordinates. Its full physical Jacobian also contains gyro-correction and
Earth-rate sensor-attitude terms. Mount twist is not directly measured in that
ideal motion, but no gain row is frozen because of the measurement type.

For any estimated coordinate $i$, the gain row is

$$
K_i=\operatorname{Cov}(\delta z_i,\Delta y)S^{-1}.
$$

Thus a turn observation can correct navigation attitude, gyro calibration,
mounting twist, timing or geometry when the joint covariance supports that
update. Direct Jacobian sensitivity describes the local measurement map;
gain support describes conditional estimation using the joint prior;
observability describes whether distinct states can be distinguished over the
available motion. These are different properties. A covariance-mediated update
does not create an independent measurement of a previously ambiguous direction.

## Rear-axle distance

For a longitudinal rear lever, the direct distance column in the lateral and
vertical velocity constraint is

$$
H_{N,\ell_R}=\begin{bmatrix}-\omega_{ec,3}^c\\\omega_{ec,2}^c\end{bmatrix}.
$$

Straight motion supplies no direct information about this distance. Constant
curvature can confound distance with mounting yaw, gyro correction and timing.
Changing qualified motion and realistic joint priors are necessary to separate
them. Rear-axle NHC also assumes negligible transverse slip or lift at that point.

## Antenna height

At fixed attitude, antenna position observes a combination of IMU position and
the rotated lever. A purely vertical antenna lever has no rotational velocity
under pure car-vertical yaw. Planar yaw turns alone therefore do not identify
antenna height. Use a measured installation prior and qualifying pitch/roll
excitation or independent geometry information when online refinement is needed.

## Clock offset

At constant velocity, a position offset and a timestamp offset can produce the
same position residual. GNSS velocity contains little timing information
without changing motion. The timing column is the negative derivative of the
actual antenna prediction, including lever motion.

A finite prior and an explicit `CalibrationPolicy` can retain clock uncertainty
while holding its mean fixed when identification is unsupported. Packet arrival
latency remains distinct from the acquisition-clock offset.

## Noise correlation and consistency

White-noise rate conversion is conditional on the model. Persistent sideslip,
road bank, suspension motion and receiver smoothing do not become white when a
variance is divided by an interval. Characterize the physical residual process
with an independent reference before selecting a supported profile.

The full joint gain uses all accepted information. Innovation consistency must
still be assessed against the complete dynamics, observation assumptions,
initial prior, linearization and statistical editing. An explicit
considered-parameter policy also changes the mean update. Innovation correlation
alone does not identify which physical noise model is incorrect.

The synthetic suite checks informative and uninformative limiting cases. Those
checks do not establish global convergence or field applicability; see
[](../testing.md).

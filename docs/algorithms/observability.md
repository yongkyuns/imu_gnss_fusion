# Mount Observability

The current runtime uses sensor attitude $q_{ns}$ and sensor-to-car mounting
$q_{cs}$. Navigation propagation is independent of mounting, while car-frame
observations have direct mounting sensitivity. Direct sensitivity and complete
observability are different properties.

See [](mount-states.md) for state interpretation, [](ekf-matrices.md) for
Jacobians, and [](roll-observability.md) for the roll invariance.

## Velocity NHC

The predicted car velocity and residuals are:

$$
v^c=C_{cs}C_{ns}^{T}v^n,\qquad
r_y=-e_2^Tv^c,\qquad r_z=-e_3^Tv^c.
$$

The full velocity Jacobian is:

$$
H_c=\begin{bmatrix}
0&C_{cn}&C_{cn}[v^n\times]&0&0&-[v^c\times]
\end{bmatrix}.
$$

Thus NHC directly couples velocity, sensor attitude and mounting.
For forward velocity, the mounting roll column vanishes. Changing mounting
roll rotates the car lateral/down axes about the forward direction without
changing a vector along that direction.

| Motion or assumption | Mounting information |
| --- | --- |
| Initial gravity-dominance window | seeds a down-direction hypothesis; yaw remains unknown |
| Forward velocity with known sensor attitude | constrains the car forward direction, hence two mount coordinates |
| Pure velocity NHC | leaves rotation about the car forward axis unconstrained |
| Planar turns used by coarse alignment | supplies tilt information under the angular-rate model |
| Flat-road car-roll prior | anchors car roll through an explicit road assumption |
| Bank, sideslip, suspension motion, gyro offset | can violate the assumed constraints |

## Car-Roll Prior

The optional runtime prior observes:

$$
\operatorname{roll}(q_{nc})\simeq0,\qquad q_{nc}=q_{ns}*q_{cs}^{-1}.
$$

Its Jacobian contains both sensor-attitude and mounting columns. It is
configured with `set_r_car_roll_prior` and runs at eligible velocity-NHC
epochs. The default variance density is $0.1$; zero disables it.

This supplies information that velocity NHC lacks. Sustained road bank can
be mistaken for mounting error if the prior is trusted beyond its applicable
motion envelope.

## Coarse Alignment Versus Runtime

Coarse alignment's turn-gyro constraint is an angular-rate observation.
It can determine tilt during planar turns because a car yaw rate should
have negligible car roll/pitch components under that model. It does not
estimate gyro correction offsets, navigation attitude or road bank.

The runtime's NHC is a velocity observation. Its full covariance allows
navigation and calibration states to be corrected jointly, but does not
make an unobserved mounting direction observable. A small innovation or
small reported covariance alone does not validate the physical decomposition.

Reference comparisons and replay diagnostics should report physical mounting
error, car-attitude error, the information supplied by each constraint, and
performance when bank or sensor offsets violate the assumed model.

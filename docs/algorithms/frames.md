# Frames, Quaternions, And Errors

The runtime uses the notation and rotation conventions of
[Open Aided Navigation](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf),
revision 0.3, Sections 2.1–2.7. The current filter propagates in local NED.
The {ref}`target navigation filter <target-navigation-filter-formulation>`
uses the same conventions in ECEF and adds timing and installation states.

## Notation

| Symbol | Meaning |
| --- | --- |
| $x$, $\mathbf x$, $\mathbf X$ | scalar, vector, matrix |
| $\mathbf x^a$ | vector coordinates expressed in frame $a$ |
| $\tilde{\mathbf x}$ | measured or propagated erroneous quantity |
| $\hat{\mathbf b}$ | estimated correction or calibration parameter |
| $\delta\mathbf x=\mathbf x-\tilde{\mathbf x}$ | additive error, true minus estimated |
| $\bar{\mathbf x}$ | interval mean |
| $[\mathbf a\times]$ | skew matrix satisfying $[\mathbf a\times]\mathbf b=\mathbf a\times\mathbf b$ |
| $\mathbf C_{ab}$, $q_{ab}$ | transformation from frame $b$ to frame $a$ |
| $*$, superscript $+$ | Hamilton quaternion product, value after an update |

The reference pages use $q$ for the scalar-first quaternion denoted
$\breve{\mathbf q}$ in the complete mathematical paper. Stored-state equations
may omit accents when the nominal value is unambiguous. Rotation errors are
tangent vectors; their covariance is not generally an Euler-angle covariance.

## Coordinate Frames

| Symbol | Frame |
| --- | --- |
| $i$ | quasi-inertial frame |
| $e$ | Earth-centered, Earth-fixed |
| $n$ | local north-east-down navigation frame |
| $s$ | IMU sensor axes |
| $c$ | car axes: forward, right, down |

Raw IMU observations remain in $s$. The public mounting quaternion is
**sensor to car**:

$$
\mathbf x^c=\mathbf C_{cs}\mathbf x^s,\qquad
\mathbf C_{cs}=R(q_{cs}),\qquad
\mathbf C_{sc}=\mathbf C_{cs}^{T}.
$$

The EKF stores sensor attitude $q_{ns}$. Car attitude is derived:

$$
\mathbf C_{nc}=\mathbf C_{ns}\mathbf C_{cs}^{T},\qquad
q_{nc}=q_{ns}*q_{cs}^{-1}.
$$

Thus $\mathbf x^n=\mathbf C_{ns}\mathbf x^s=\mathbf C_{nc}\mathbf x^c$.
Position and velocity refer to the sensor origin in the current local anchor
frame. ECEF is used for WGS84 conversion and reanchoring.

## Quaternion Convention

Quaternions are scalar first, $q=[q_w,q_x,q_y,q_z]^T$, with Hamilton product:

$$
R(q_1*q_2)=R(q_1)R(q_2).
$$

For a unit quaternion:

$$
R(q)=
\begin{bmatrix}
1-2(q_y^2+q_z^2)&2(q_xq_y-q_wq_z)&2(q_xq_z+q_wq_y)\\
2(q_xq_y+q_wq_z)&1-2(q_x^2+q_z^2)&2(q_yq_z-q_wq_x)\\
2(q_xq_z-q_wq_y)&2(q_yq_z+q_wq_x)&1-2(q_x^2+q_y^2)
\end{bmatrix}.
$$

Roll, pitch and yaw use $R_z(\psi)R_y(\theta)R_x(\phi)$. Angles are in radians
unless the field states another unit. Positive NED heading is clockwise from
north toward east.

## IMU Compensation

The specific-force and angular-rate conventions follow the reference:

$$
\begin{aligned}
\mathbf f_s&=\tilde{\mathbf f}_s+\mathbf b_f+\boldsymbol\nu_f,\\
\boldsymbol\omega_{is}&=\tilde{\boldsymbol\omega}_{is}
+\mathbf b_\omega+\boldsymbol\nu_\omega.
\end{aligned}
$$

The states are **corrections added to measured channels**:

$$
\hat{\mathbf f}_s=\tilde{\mathbf f}_s+\hat{\mathbf b}_f,\qquad
\hat{\boldsymbol\omega}_{is}=\tilde{\boldsymbol\omega}_{is}
+\hat{\mathbf b}_\omega.
$$

Rust uses `b_f*` and `b_w*` for those vectors. The gyro subscript $is$
means sensor angular rate relative to the inertial frame, expressed in sensor
axes. For a rigid mount, $\boldsymbol\omega_{ic}=\mathbf C_{cs}\boldsymbol\omega_{is}$.

Specific force satisfies $\mathbf a^n=\mathbf C_{ns}\mathbf f_s+\mathbf g^n$
with $\mathbf g^n=[0,0,g]^T$. A stationary sensor aligned with NED therefore
measures approximately $[0,0,-g]^T$.

## Error State And Injection

Both rotation errors multiply on the left, in their destination frames:

$$
\begin{aligned}
\mathbf C_{ns}
&=\operatorname{Exp}([\boldsymbol\psi_{n\tilde n}\times])
  \mathbf C_{\tilde n s},\\
\mathbf C_{cs}
&=\operatorname{Exp}([\boldsymbol\psi_{c\tilde c}\times])
  \mathbf C_{\tilde c s}.
\end{aligned}
$$

The 18 error coordinates, with zero-based Rust indices, are:

| Indices | Error | Axes |
| --- | --- | --- |
| `0:2` | $\delta\mathbf x^n$ | NED position |
| `3:5` | $\delta\mathbf v^n$ | NED velocity |
| `6:8` | $\boldsymbol\psi_{n\tilde n}$ | NED sensor-attitude error |
| `9:11` | $\delta\mathbf b_f$ | sensor specific-force correction |
| `12:14` | $\delta\mathbf b_\omega$ | sensor gyro correction |
| `15:17` | $\boldsymbol\psi_{c\tilde c}$ | car mounting error |

The current runtime uses the normalized small-angle quaternion
$\delta q(\mathbf a)=\operatorname{normalize}([1,\mathbf a^T/2]^T)$ for
correction. It injects:

$$
q_{ns}^{+}=\delta q(\hat{\boldsymbol\psi}_{n\tilde n})*q_{ns},\qquad
q_{cs}^{+}=\delta q(\hat{\boldsymbol\psi}_{c\tilde c})*q_{cs}.
$$

Additive position, velocity and correction states receive their estimated
errors with a plus sign. Both quaternion covariance resets use the left-error
first-order Jacobian:

$$
\mathbf G_\psi(\hat{\boldsymbol\psi})
=\mathbf I+\tfrac12[\hat{\boldsymbol\psi}\times].
$$

The full reset is
$\mathbf P^+=\mathbf G\mathbf P_{\mathrm{updated}}\mathbf G^T$, including
cross-covariances. The target paper specifies exact exponential corrections
and exact reset Jacobians; those finite-angle algorithms are separate from
this runtime's first-order implementation.

## Derived Car-Attitude Uncertainty

The first-order car attitude error, expressed in car axes, is:

$$
\boldsymbol\psi_c^{\mathrm{att}}
=\mathbf C_{cn}\boldsymbol\psi_{n\tilde n}
-\boldsymbol\psi_{c\tilde c}.
$$

Consequently:

$$
\begin{aligned}
\mathbf P_{\mathrm{car}}
={}&\mathbf C_{cn}\mathbf P_{nn}\mathbf C_{nc}+\mathbf P_{cc}\\
&-\mathbf C_{cn}\mathbf P_{nc}-\mathbf P_{cn}\mathbf C_{nc}.
\end{aligned}
$$

Car-attitude diagnostics must use this covariance and its cross terms, rather
than the sensor-attitude diagonal alone.

## Coarse Alignment Boundary

Align stores $q_{cs}$ and a car-axis error covariance $\mathbf P_c$. Its split
left tilt/yaw retraction is:

$$
q_{cs,\mathrm{true}}=
q_z(\psi_z)*\delta q([\psi_x,\psi_y,0]^T)*q_{cs}.
$$

At zero error this has the same car-axis tangent coordinates as the runtime
mount error. Handoff therefore copies $\mathbf P_c$ directly into the mount
block. The initial sensor attitude is $q_{ns}=q_{nc}*q_{cs}$, so its covariance
must also include the mounting uncertainty and the resulting attitude/mount
cross-covariance. See [](runtime-ekf.md) and [](align.md).

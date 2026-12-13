# Frames, Quaternions, And Errors

Frame direction, quaternion composition, specific force, and additive error
sign follow [Open Aided Navigation's formulation](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf),
revision 0.3, Sections 2.1–2.7. The runtime uses a local vehicle-state
parameterization; the exact correspondence to that reference is given below.

## Notation

| Symbol | Meaning |
| --- | --- |
| $x$, $x_a$, $X$ | scalar, vector expressed in frame $a$, and matrix; dimensions follow the defining equation |
| $\tilde x$ | nominal or erroneous quantity in an explicit true/nominal comparison |
| $\delta x=x-\tilde x$ | additive error, true minus nominal |
| $\widehat{\delta x}$ | estimated error applied to the nominal state |
| $\bar x$ | interval mean |
| $[a\times]$ | skew matrix defined by $[a\times]b=a\times b$ |
| $C_{ab}$, $q_{ab}$ | coordinate transformation from frame $b$ to frame $a$ |
| $\otimes$, superscript $+$ | Hamilton quaternion product, and the value after an update |

Implementation equations omit the tilde on the stored nominal state when no
true-state comparison is involved. Frame suffixes describe coordinates, not
the direction in which an error is injected. A three-component rotation error
is a tangent vector; its covariance is not generally an Euler-angle covariance.

## Rotation Convention

Quaternions are scalar first:

$$
q_{ab} =
\begin{bmatrix}
q_w & q_x & q_y & q_z
\end{bmatrix}^{T}.
$$

$C_{ab}$ maps coordinates from frame $b$ to frame $a$:

$$
\begin{aligned}
x_a &= C_{ab} x_b,\\
R(q_{ab}) &= C_{ab},\\
R(q_1\otimes q_2) &= R(q_1)R(q_2).
\end{aligned}
$$

For a normalized scalar-first quaternion, the rotation matrix used by the Rust
runtime is:

$$
C_{ab} = R(q_{ab}) =
\begin{bmatrix}
1 - 2(q_y^2 + q_z^2) &
2(q_x q_y - q_w q_z) &
2(q_x q_z + q_w q_y) \\
2(q_x q_y + q_w q_z) &
1 - 2(q_x^2 + q_z^2) &
2(q_y q_z - q_w q_x) \\
2(q_x q_z - q_w q_y) &
2(q_y q_z + q_w q_x) &
1 - 2(q_x^2 + q_y^2)
\end{bmatrix}.
$$

Frame names:

| Symbol | Meaning | Open Aided Navigation |
| --- | --- | --- |
| `b` | raw IMU body/sensor frame | `s` |
| `v` | vehicle frame, forward-right-down | `c` |
| `n` | local NED navigation frame | `n` |
| `e` | ECEF frame | `e` |

`b` and `v` are the established API names for the same physical sensor and
car frames called `s` and `c` in the reference. Roll, pitch, and yaw use the
ZYX composition $C=R_z(\psi)R_y(\theta)R_x(\phi)$, in radians unless a unit
suffix says otherwise. Positive heading is clockwise from north toward east.

The public mount quaternion is the physical vehicle-to-body mount:

$$
\begin{aligned}
q_{bv},\qquad
x_b &= C_{bv} x_v,\\
C_{vb} &= C_{bv}^{\top},\\
x_v &= C_{vb} x_b .
\end{aligned}
$$

The EKF attitude is:

$$
q_{nv},\qquad x_n = C_{nv} x_v.
$$

## IMU Quantities And Bias Sign

An accelerometer supplies specific force, not translational acceleration:

$$
f_b^{\mathrm{meas}}=C_{bn}(a_n-g_n)+b_a+n_a,
\qquad g_n=\begin{bmatrix}0&0&g\end{bmatrix}^{T}.
$$

A stationary sensor aligned with NED therefore measures approximately
$[0,0,-g]^T$. The gyro input is the angular rate of the sensor relative to an
inertial frame, expressed in sensor axes: $\omega_b^{\mathrm{meas}}$ is the
quantity called $\tilde\omega_{is}$ in Open Aided Navigation.

The runtime estimates additive sensor biases and subtracts them during
compensation:

$$
f_b^{\mathrm{corr}}=f_b^{\mathrm{meas}}-b_a,
\qquad
\omega_b^{\mathrm{corr}}=\omega_b^{\mathrm{meas}}-b_g.
$$

Open Aided Navigation instead stores correction offsets that are added to
scaled measurements. With unit scale factors, its $b_f=-b_a$ and
$b_\omega=-b_g$. Those offset values cannot be copied directly into this API.

## Error Injection

The EKF uses a nominal state plus a local error state. A small-angle vector
`delta theta` is converted to:

$$
\delta q(\delta\theta) \approx
\begin{bmatrix}
1 & \frac{1}{2}\delta\theta_x & \frac{1}{2}\delta\theta_y & \frac{1}{2}\delta\theta_z
\end{bmatrix}^T .
$$

The runtime's true-state relations are:

$$
q_{nv}=\tilde q_{nv}\otimes\delta q(\delta\theta_v),\qquad
q_{bv}=\delta q(\delta\psi_{bv})\otimes\tilde q_{bv}.
$$

Runtime attitude and residual mount corrections are consequently injected on
different sides:

$$
\begin{aligned}
q_{nv}^+ &= q_{nv}\otimes\delta q(\widehat{\delta\theta_v}),\\
q_{bv}^+ &= \delta q(\widehat{\delta\psi_{bv}})\otimes q_{bv}.
\end{aligned}
$$

The standalone align filter uses vehicle-local right mount errors, with a
split tilt/yaw retraction:

$$
q_{bv}=\tilde q_{bv}\otimes
\delta q([\delta\rho_x,\delta\rho_y,0]^T)\otimes q_z(\delta\rho_z).
$$

At zero error this has the same first-order tangent vector $\delta\rho_v$
as a single right small-angle quaternion. A finite yaw correction rotates
the tilt covariance and its yaw cross terms into the new vehicle axes; see
[](align.md).

Its tilt covariance and yaw variance therefore refer to vehicle rotation
axes even when the sensor is mounted sideways. The runtime EKF's left
mount error is in the body frame, so handoff transforms the covariance:

$$
\delta\psi_{bv}=C_{bv}\delta\rho_v,\qquad
P_{b,\mathrm{mount}}=C_{bv}P_{v,\mathrm{align}}C_{bv}^{T}.
$$

This convention is enforced by coordinate-convention tests in `sensor_fusion`.

## EKF Covariance Reset

After injecting estimated error, the EKF re-expresses uncertainty about the
corrected nominal state. Right attitude and left mount errors have opposite
first-order reset signs:

$$
\begin{aligned}
G_\theta&=I-\tfrac12[\widehat{\delta\theta_v}\times],\\
G_\psi&=I+\tfrac12[\widehat{\delta\psi_{bv}}\times],\\
G&=\operatorname{diag}(G_\theta,I_{12},G_\psi),\qquad
P^+=G P_{\mathrm{updated}}G^T.
\end{aligned}
$$

The signs follow from the order of error composition:

$$
\begin{aligned}
\delta q_\theta^+&=\delta q(\widehat{\delta\theta_v})^{-1}
\otimes\delta q(\delta\theta_v),\\
\delta q_\psi^+&=\delta q(\delta\psi_{bv})
\otimes\delta q(\widehat{\delta\psi_{bv}})^{-1}.
\end{aligned}
$$

Both quaternion blocks and all associated cross-covariances are reset.
The implementation reuses the generated right-reset block for the left
mount reset by evaluating it at the negative mount correction.

## Correspondence To Open Aided Navigation

The reference stores sensor-to-ECEF attitude $q_{es}$ and sensor-to-car
mount $q_{cs}$. Its [state correction](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/InsGnssFilterLoose.m)
left-multiplies both quaternions. This runtime instead stores vehicle attitude
and the inverse mount:

$$
\begin{aligned}
q_{cs}^{\mathrm{OAN}}&=q_{vb}=q_{bv}^{-1},\\
q_{es}^{\mathrm{OAN}}&=q_{en}\otimes q_{nv}\otimes q_{vb}.
\end{aligned}
$$

For a fixed local navigation frame, the first-order error transformation is:

$$
\begin{aligned}
\psi_{c\tilde c}^{\mathrm{OAN}}&=-C_{vb}\delta\psi_{bv},\\
\psi_{e\tilde e}^{\mathrm{OAN}}
&=C_{en}C_{nv}\left(\delta\theta_v-C_{vb}\delta\psi_{bv}\right).
\end{aligned}
$$

For the standalone aligner's right mount error, the corresponding
sensor-to-car error is simply $\psi_{c\tilde c}^{\mathrm{OAN}}=-\delta\rho_v$.
The minus sign comes from inverting the stored mount. The sensor-attitude
error also contains mount error because sensor attitude is the product of
vehicle attitude and inverse mount.

Thus the rotation convention agrees with the reference, while state
coordinates, injection sides, and bias signs require the stated transforms.
Covariances and Jacobians must be transformed with the same error map when
comparing formulations. See [](../reference/prior-work.md) for state ordering
and the equivalent velocity-NHC model.

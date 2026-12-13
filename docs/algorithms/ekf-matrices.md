# EKF Matrices And Measurement Jacobians

This page defines the current 18-coordinate local-NED model using the same
sensor/car and left-error conventions as Open Aided Navigation.
The symbolic source is `sensor_fusion/src/ekf/formulation.py`;
[](runtime-ekf.md) describes update policy and [](frames.md) defines the frames.

## State And Noise Ordering

$$
\delta z=\operatorname{col}(\delta x^n,\delta v^n,\psi_{n\tilde n},
\delta b_f,\delta b_\omega,\psi_{c\tilde c}).
$$

The six three-axis blocks begin at zero-based indices $0,3,6,9,12,15$.
The noise vector is:

$$
\nu=\operatorname{col}(\nu_{\Delta f_s},\nu_{\Delta\alpha_s},
\nu_{b_f},\nu_{b_\omega},\nu_{\psi_c}).
$$

Here the first two sources are noise in the physical IMU increments. The
remaining sources drive sensor correction offsets and mounting uncertainty.

## Nominal Discrete Model

Define:

$$
C=C_{ns},\qquad
\alpha=\Delta\alpha_s+b_\omega\Delta t,\qquad
u=\Delta f_s+b_f\Delta t.
$$

The generated prediction is:

$$
\begin{aligned}
x^{n,+}&=x^n+v^n\Delta t,\\
v^{n,+}&=v^n+Cu+g^n\Delta t,\\
q_{ns}^{+}&=\operatorname{normalize}(q_{ns}*\delta q(\alpha)),\\
b_f^+&=b_f,\qquad b_\omega^+=b_\omega,\qquad q_{cs}^+=q_{cs}.
\end{aligned}
$$

The quaternion increment is normalized $[1,\alpha^T/2]^T$. Thus sensor
attitude propagates directly from sensor increments, and the mounting
quaternion does not appear in mechanization.

## Error Transition

For unit nominal quaternions, the discrete transition has block structure:

$$
F=
\begin{bmatrix}
I&\Delta t I&0&0&0&0\\
0&I&-[Cu\times]&C\Delta t&0&0\\
0&0&I&0&J_\alpha\Delta t&0\\
0&0&0&I&0&0\\
0&0&0&0&I&0\\
0&0&0&0&0&I
\end{bmatrix}.
$$

The normalized-increment attitude sensitivity is:

$$
J_\alpha=
C\,\frac{I+\tfrac12[\alpha\times]}{1+\|\alpha\|^2/4}.
$$

It maps a sensor-axis increment perturbation into the left attitude error in
NED. In the small-increment limit, $J_\alpha\rightarrow C$.
The velocity attitude block follows from
$\delta(Cu)=-[Cu\times]\psi_{n\tilde n}$; the added specific-force correction
gives the positive block $C\Delta t$.

The generator differentiates the implemented normalized propagation and
error extraction directly. Its emitted row-support metadata is authoritative
for sparse multiplication; the block form above describes the unit-quaternion
model rather than a manually maintained list of scalar nonzero counts.

## Noise Input

With the stated noise ordering:

$$
G=
\begin{bmatrix}
0&0&0&0&0\\
C&0&0&0&0\\
0&J_\alpha&0&0&0\\
0&0&\Delta t I&0&0\\
0&0&0&\Delta t I&0\\
0&0&0&0&I
\end{bmatrix}.
$$

Covariance prediction is $P^+=FPF^T+GQG^T$. White IMU increment variance is
intensity times $\Delta t$. Offset random-walk variance uses intensity divided
by $\Delta t$ because its $G$ columns already include $\Delta t$.
Mount random-walk variance uses intensity times $\Delta t$.
No mounting white source is applied when mounting is frozen.

These matrices describe the current first-order local-NED interval model.
The target paper has a different integration rule, process-noise structure,
and additional states.

## Measurement Convention

For every observation:

$$
r=y-h(z),\qquad
H=\left.\frac{\partial h(z\oplus\delta z)}{\partial\delta z}\right|_0.
$$

Positive additive error is true minus nominal. The same sign is used for
measurement correction, injection, and the reported innovation.

### GNSS Position And Velocity

Position and velocity observations use local NED:

$$
H_x=\begin{bmatrix}I&0&0&0&0&0\end{bmatrix},\qquad
H_v=\begin{bmatrix}0&I&0&0&0&0\end{bmatrix}.
$$

The scalar wrappers select the north, east, or down row. The sequential GNSS
batch constructs the same unit rows at indices `0:2` and `3:5`.

### Car-Frame Velocity

The predicted velocity is:

$$
v^c=C_{cs}C_{ns}^{T}v^n=C_{cn}v^n.
$$

Using left attitude and mounting errors gives:

$$
\delta v^c=
C_{cn}\delta v^n
+C_{cn}[v^n\times]\psi_{n\tilde n}
-[v^c\times]\psi_{c\tilde c}.
$$

Therefore:

$$
H_c=
\begin{bmatrix}
0&C_{cn}&C_{cn}[v^n\times]&0&0&-[v^c\times]
\end{bmatrix}.
$$

`car_vel_x_observation` supplies forward speed sensitivity.
`car_vel_y_observation` and `car_vel_z_observation` supply lateral and
vertical NHC sensitivity. All three have direct mounting columns in the
OAN state coordinates.

For forward motion $v^c=[V,0,0]^T$:

$$
-[v^c\times]=
\begin{bmatrix}
0&0&0\\
0&0&V\\
0&-V&0
\end{bmatrix}.
$$

The mounting-roll column is zero even though the mounting-pitch and
mounting-yaw columns are nonzero.

### Car-Roll Prior

Let $\phi,\theta$ be roll and pitch of
$C_{nc}=C_{ns}C_{cs}^{T}$. Away from the Euler singularity, define:

$$
j_\phi=\begin{bmatrix}1&\sin\phi\tan\theta&\cos\phi\tan\theta\end{bmatrix}.
$$

Since the derived car attitude error in car axes is
$C_{cn}\psi_{n\tilde n}-\psi_{c\tilde c}$:

$$
H_\phi=
\begin{bmatrix}
0&0&j_\phi C_{cn}&0&0&-j_\phi
\end{bmatrix}.
$$

The generator differentiates
$\operatorname{atan2}(C_{nc,3,2},C_{nc,3,3})$ directly to emit the same row.
The residual is $r_\phi=-\operatorname{roll}(q_{nc})$.
Its direct attitude and mounting columns encode the flat-road assumption;
they do not constitute an independent road-bank observation.

## Update And Reset

Scalar rows use $S=HPH^T+R$ and an unconstrained gain $PH^T/S$.
With the actual gain $K$ after any correction restriction, covariance is:

$$
u=PH^T,\qquad P^+=P-Ku^T-uK^T+S K K^T.
$$

This is Joseph covariance for both full and constrained gains.
Sequential rows use the corrected residual
$r_i-H_i\widehat{\delta z}_{\mathrm{accum}}$ at a common nominal state.
The accumulated correction is injected once.

Both rotation resets use $I+\tfrac12[\hat\psi\times]$, since both are left
errors. Their full block-diagonal transform is applied on both sides of
the covariance, preserving the required attitude/mount and navigation
cross-covariance transformations.

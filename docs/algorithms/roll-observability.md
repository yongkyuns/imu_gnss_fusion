# Roll And Pitch Observability

This derivation uses the current Open Aided Navigation state convention:
sensor attitude $q_{ns}$, sensor-to-car mounting $q_{cs}$, and left errors
$\psi_{n\tilde n}$ and $\psi_{c\tilde c}$. It explains why direct mounting
columns in NHC do not establish absolute mounting-roll observability.

## Instantaneous Velocity Jacobian

Let:

$$
v^c=C_{cs}C_{ns}^{T}v^n,\qquad C_{cn}=C_{cs}C_{ns}^{T}.
$$

The left perturbations produce:

$$
\delta v^c
=C_{cn}\delta v^n+C_{cn}[v^n\times]\psi_{n\tilde n}
-[v^c\times]\psi_{c\tilde c}.
$$

The lateral and vertical NHC rows select components two and three. For
$v^c=[V,0,0]^T$, their mounting columns are:

$$
H_{\mathrm{NHC},\psi_c}=
\begin{bmatrix}
0&0&V\\
0&-V&0
\end{bmatrix}.
$$

Mounting pitch and yaw have direct sensitivity proportional to speed.
Mounting roll has zero instantaneous sensitivity.

## A Forward-Axis Invariance

Consider a constant car-forward-axis rotation:

$$
C_{cs}'=R_x(\eta)C_{cs}.
$$

Keep sensor attitude, navigation, and sensor correction states unchanged.
Sensor propagation and GNSS predictions are unchanged because they do not
depend on mounting. If the car velocity satisfies NHC:

$$
v^{c\prime}=R_x(\eta)[V,0,0]^T=[V,0,0]^T.
$$

Forward speed and both zero transverse velocity observations are therefore
unchanged. Yet derived car attitude changes:

$$
C_{nc}'=C_{ns}C_{cs}'^{T}=C_{nc}R_x(-\eta).
$$

This is the mounting-roll/car-roll ambiguity. It is present even when
sensor attitude is accurately known. Cross-covariance and repeated
observations cannot remove an invariance of the measurement model.

A nonzero numerical roll column caused by sideslip or vertical velocity
does not automatically provide valid roll information: those motions can
violate the zero-transverse-velocity constraint itself.

## Planar Turn Constraint

Coarse alignment makes an additional angular-motion assumption:

$$
\omega^c=C_{cs}\bar{\tilde\omega}_{is},\qquad
\omega_x^c\simeq0,\quad\omega_y^c\simeq0.
$$

Near a planar turn $\omega^c=[0,0,\Omega]^T$, the tilt Jacobian is:

$$
H_{\mathrm{turn},\mathrm{tilt}}=
\begin{bmatrix}0&\Omega\\-\Omega&0\end{bmatrix}.
$$

It has rank two when $\Omega\ne0$. The turn assumption therefore supplies
information absent from pure velocity NHC. Coarse alignment uses it only
for tilt; its acceleration-heading update is constrained to yaw.

The constraint assumes the car angular rate follows the modeled yaw axis.
Bank transitions, suspension roll/pitch, and persistent transverse gyro
offsets can violate that assumption. During repeated similar one-sign turns,
a transverse offset produces apparent tilt of order
$\|b_{\omega,\perp}\|/|\Omega|$.

## Flat-Road Car-Roll Prior

The runtime's optional prior is:

$$
h_\phi=\operatorname{roll}(C_{ns}C_{cs}^{T})\simeq0.
$$

Let $\phi,\theta$ be car roll and pitch, and define:

$$
j_\phi=[1,\sin\phi\tan\theta,\cos\phi\tan\theta].
$$

The car-local attitude error is:

$$
\psi_c^{\mathrm{att}}=C_{cn}\psi_{n\tilde n}-\psi_{c\tilde c},
$$

so the direct Jacobian blocks are:

$$
H_{\phi,\psi_n}=j_\phi C_{cn},\qquad
H_{\phi,\psi_c}=-j_\phi.
$$

This prior breaks the forward-axis invariance by assuming car roll.
It does not measure road bank. Strongly trusting it on a banked road can
shift the bank error into the mounting state.

## Pitch And Correction-Offset Coupling

The forward velocity direction directly constrains mounting pitch and yaw
when sensor attitude and GNSS velocity are informative. GNSS acceleration
also constrains sensor tilt through inertial propagation. Sensor correction
offsets can resemble attitude error over short or weakly excited intervals,
so the full navigation/calibration covariance matters.

Coarse gravity initialization is only a down-direction hypothesis. It cannot
separate sustained translational acceleration, road grade or bank from
mounting tilt without subsequent informative motion and applicable
constraints.

## Diagnostic Requirements

A useful replay report distinguishes:

- sensor attitude, derived car attitude, and sensor-to-car mounting error;
- direct mounting Jacobian sensitivity and covariance-mediated correction;
- velocity NHC, planar-turn constraints, and the flat-road prior;
- offset uncertainty and attitude/mount cross-covariance;
- flat, banked and one-sign-turn cases against independent references.

A small residual or covariance is evidence of agreement with the selected
model. Physical mounting accuracy requires a separate reference or an
independent calibration constraint.

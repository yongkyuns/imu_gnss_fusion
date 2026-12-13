# Frames and error conventions

| Symbol | Frame |
| --- | --- |
| $i$ | Quasi-inertial, centred at the Earth. |
| $e$ | Earth-centred, Earth-fixed (ECEF). |
| $n$ | Local north, east, down; used for interfaces and reporting. |
| $s$ | Fixed-calibrated IMU sensor axes. |
| $c$ | Car forward, right, down axes. |

$C_{ab}$ maps a column expressed in frame $b$ into frame $a$:

$$
x^a=C_{ab}x^b,\qquad C(q_1*q_2)=C(q_1)C(q_2).
$$

Quaternions are scalar-first Hamilton quaternions $[q_0,q_1,q_2,q_3]$.
`Rotation<To, From>` encodes this direction in the Rust type. Construction
normalizes a finite, nonzero quaternion. Matrix construction accepts a proper
orthogonal matrix within single-precision roundoff.

These pages use $q$ for the quaternion denoted $\breve{\mathbf q}$ in the
mathematical paper, and $[a\times]b=a\times b$ for the cross-product matrix.
Roll, pitch and yaw use $R_z(\psi)R_y(\theta)R_x(\phi)$. Positive NED heading
runs clockwise from north toward east. Rotation-error covariances describe
tangent vectors and are not generally Euler-angle covariances.

## Sensor attitude and mounting

The propagated attitude is $q_{es}$, mapping sensor axes into ECEF. Mounting is
$q_{cs}$, mapping sensor axes into car axes. Derived car attitude is

$$
C_{ec}=C_{es}C_{cs}^{T}.
$$

The public mounting convention is **sensor to car**. A vehicle-to-sensor
quaternion from another dataset or interface must be inverted at that adapter.
Raw IMU samples are not pre-rotated by the caller.

Both attitude errors multiply on the left in their destination axes:

$$
C_{es}=\operatorname{Exp}([\psi_e\times])\widehat C_{es},\qquad
C_{cs}=\operatorname{Exp}([\psi_c\times])\widehat C_{cs}.
$$

Additive errors are true minus nominal. Bias states are corrections **added**
to the fixed-calibrated measured channels:

$$
\widehat f_s=\widetilde f_s+\widehat b_f,\qquad
\widehat\omega_{is}=\widetilde\omega_{is}+\widehat b_\omega.
$$

Euler angles are reporting coordinates, not stored error coordinates. A
mounting-tilt correction $(\alpha,\beta,0)$ is a horizontal left swing. It does
not promise that an Euler yaw number remains unchanged after re-expression.

## Derived car-attitude uncertainty

In the local NED reporting frame, the sensor attitude is
$C_{ns}=C_{ne}C_{es}$ and the car attitude is $C_{nc}=C_{ns}C_{cs}^{T}$.
Neither is an additional stored navigation attitude. Their first-order car
attitude error satisfies

$$
\psi_{nc}=C_{ne}\psi_e-C_{nc}\psi_c.
$$

Consequently its covariance includes sensor-attitude uncertainty, mounting
uncertainty and both cross terms. Car-attitude diagnostics need that covariance;
the sensor-attitude diagonal describes a different quantity.

## Position, time and geometry

Position and velocity refer to the IMU origin. GNSS position and velocity refer
to the antenna. Positive antenna height points upward; positive rear-axle
distance points rearward:

$$
r_A^c=r_{A0}^c-h_A e_3,\qquad r_R^c=r_{R0}^c-\ell_R e_1.
$$

The remaining fixed installation components are explicit configuration. In
particular, a rear-axle vertical offset is not implied to be zero.

Positive time offset means that physical GNSS acquisition precedes its reported
timestamp: $t_m=t_g-\tau$. Packet delivery latency is a different quantity.
WGS84 interfaces use ellipsoidal height. Degrees appear only in fields explicitly
named `lat_deg` and `lon_deg`; mathematical and rotation APIs use radians.

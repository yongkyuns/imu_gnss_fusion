# Runtime EKF Formulation

The runtime is an 18-coordinate error-state INS/GNSS filter in local NED,
using Open Aided Navigation's sensor/car frames, sensor-attitude state,
sensor-to-car mounting rotation, added IMU correction offsets, and
destination-frame left rotation errors. The nominal state has 20 scalars.

The `SensorFusion` facade owns local anchoring, input dispatch, update
staging, NHC scheduling, sleep/reseed policy, and diagnostics. The `ekf`
module owns propagation, measurement updates, injection, and covariance reset.
For conventions, see [](frames.md). The {ref}`21-coordinate target design
<target-navigation-filter-formulation>` adds ECEF propagation, timing and lever
states; the runtime equations below describe the current implementation.

## State Ordering

The nominal state and local error are:

$$
\begin{aligned}
z&=\operatorname{col}(x^n,v^n,q_{ns},b_f,b_\omega,q_{cs}),\\
\delta z&=\operatorname{col}(\delta x^n,\delta v^n,
\psi_{n\tilde n},\delta b_f,\delta b_\omega,\psi_{c\tilde c}).
\end{aligned}
$$

| Rust indices | Error |
| --- | --- |
| `0:2` | position $\delta x^n$ |
| `3:5` | velocity $\delta v^n$ |
| `6:8` | sensor-attitude left error $\psi_{n\tilde n}$ in NED |
| `9:11` | specific-force correction $\delta b_f$ in sensor axes |
| `12:14` | gyro correction $\delta b_\omega$ in sensor axes |
| `15:17` | mounting left error $\psi_{c\tilde c}$ in car axes |

`q_ns0..q_ns3` store sensor attitude; `q_cs0..q_cs3` store sensor-to-car
mount. The `b_fx/b_fy/b_fz` and `b_wx/b_wy/b_wz` fields are offsets added
to the measured sensor channels. Position and velocity fields remain local
NED. Car attitude and velocity are derived:

$$
q_{nc}=q_{ns}*q_{cs}^{-1},\qquad
v^c=C_{cs}C_{ns}^{T}v^n.
$$

The 15 process-noise coordinates have three axes each, ordered as:

$$
\nu=\operatorname{col}(\nu_{\Delta f_s},\nu_{\Delta\alpha_s},
\nu_{b_f},\nu_{b_\omega},\nu_{\psi_c}).
$$

## Nominal Propagation

The facade forms sensor-frame increments from adjacent raw samples:

$$
\Delta\alpha_s=\tilde\omega_{is}\Delta t,\qquad
\Delta f_s=\tfrac12(\tilde f_{s,k-1}+\tilde f_{s,k})\Delta t.
$$

Local Earth-rate and transport-rate terms are removed from angular rate before
the generated model. The facade applies the matching Coriolis/transport
velocity correction after prediction.

Correction offsets are added in sensor axes:

$$
\hat{\Delta\alpha}_s=\Delta\alpha_s+b_\omega\Delta t,\qquad
\hat{\Delta f}_s=\Delta f_s+b_f\Delta t.
$$

The current first-order prediction is:

$$
\begin{aligned}
x^{n,+}&=x^n+v^n\Delta t,\\
v^{n,+}&=v^n+C_{ns}\hat{\Delta f}_s+g^n\Delta t,\\
q_{ns}^{+}&=\operatorname{normalize}
\left(q_{ns}*\delta q(\hat{\Delta\alpha}_s)\right).
\end{aligned}
$$

Here $\delta q(a)=\operatorname{normalize}([1,a^T/2]^T)$. Position and
velocity use the pre-propagation nominal values. Correction offsets and
$q_{cs}$ are constant in the nominal prediction, with their configured
random-walk covariance. Mounting enters car observations and outputs; it does
not enter sensor-attitude mechanization.

The target paper specifies Heun integration, ECEF gravity, exact finite-angle
corrections, and additional states. Those changes are not implied by this
notation and state-coordinate migration.

## Jacobian Generation

`formulation.py` defines a perturb–propagate–extract construction:

1. Form a true state using additive errors and left quaternion errors.
2. Propagate nominal and perturbed states through the same normalized
   discrete mechanization.
3. Add interval sensor noise and calibration random walks.
4. Extract the next true-minus-nominal error in the stated frames.
5. Differentiate at zero error and zero noise.

Thus:

$$
F_k=\left.\frac{\partial\delta z_{k+1}}{\partial\delta z_k}\right|_0,
\qquad
G_k=\left.\frac{\partial\delta z_{k+1}}{\partial\nu_k}\right|_0,
\qquad
P^+=FPF^T+GQG^T.
$$

These are discrete matrices, including the quaternion normalization used by
prediction. The runtime uses their generated sparse row supports.

Accelerometer and gyro white-noise intensities contribute variance proportional
to $\Delta t$. Offset-random-walk columns of $G$ include $\Delta t$, so their
diagonal $Q$ entries use intensity divided by $\Delta t$. Mount random-walk
columns use identity and their $Q$ entries use intensity times $\Delta t$;
they are zero when mount estimation is frozen. See [](ekf-matrices.md) for
the matrix structure and observation Jacobians.

## Scalar And Sequential Updates

Every observation uses measured-minus-predicted residual and the same
true-minus-nominal error:

$$
r=y-h(z),\qquad
H=\left.\frac{\partial h(z\oplus\delta z)}{\partial\delta z}\right|_0,
\qquad
S=HPH^T+R,\quad K=PH^T/S.
$$

Standalone scalar updates use Joseph covariance:

$$
P^{\mathrm{updated}}=(I-KH)P(I-KH)^T+KRK^T.
$$

GNSS/NHC batches linearize their rows at one nominal state and accumulate
correction using $r_i^\star=r_i-H_i\widehat{\delta z}$. Their covariance
update uses the actual gain after any mounting-gain restriction:

$$
u=PH^T,\qquad
P^{\mathrm{updated}}=P-Ku^T-uK^T+S K K^T.
$$

This is the expanded Joseph form. It reduces to the rank-one downdate only
when $K=u/S$ is unconstrained. Both batch paths inject the accumulated
correction once and reset both quaternion error blocks, including all
cross-covariances.

## Measurement Families

### GNSS Position And Velocity

GNSS samples are converted from WGS84 into the current local anchor frame before
they reach the EKF. The facade preprocesses reported standard deviations:

$$
\sigma_p =
\max\left(
\frac{\sigma_{p,n}+\sigma_{p,e}+\sigma_{p,d}}{3},
0.1\,\mathrm{m}
\right),
$$

$$
\sigma_{p,n}'=\sigma_p,\qquad
\sigma_{p,e}'=\sigma_p,\qquad
\sigma_{p,d}'=2.5\sigma_p ,
$$

and velocity sigmas are floored per axis at $0.01\,\mathrm{m/s}$.

When GNSS position is fused faster than 1 Hz after initialization, position
standard deviations are multiplied by:

$$
\sqrt{\frac{1}{\operatorname{clamp}(\Delta t_\mathrm{gnss}, 10^{-3}, 1)}} ,
$$

so higher GNSS rates do not make position residuals disproportionately stiff.
Velocity rows are not rate-normalized by this step.

GNSS rows directly observe local NED position and velocity:

$$
\begin{aligned}
r_{x_i} &= x_{i,\mathrm{gnss}}^n - x_i^n,\\
r_{v_i} &= v_{i,\mathrm{gnss}}^n - v_i^n .
\end{aligned}
$$

### GNSS Gating And Events

Position and velocity are gated independently as two three-axis groups. The
default gate is intentionally loose, at 25 sigma per axis, so ordinary urban
GNSS drift is fused through the measurement model rather than treated as a hard
outlier:

$$
\mathrm{NIS}_i =
\frac{r_i^2}{P_{ii}+R_i}
\le 25^2 .
$$

The gate ignores invalid axes while deciding whether the three-axis group has a
finite outlier. If the group is accepted, the runtime still pushes the full
three-axis group to the update path, so callers should provide finite positive
variances for axes they want fused. A failed group is rejected unless one of two
bypasses applies:

- the elapsed GNSS update gap is greater than $3\,\mathrm{s}$;
- reported RMS accuracy improves to at most $0.5$ of the previous RMS.

Rejected groups emit public `gnss_event_mask` bits. From the third consecutive
rejection onward the runtime also emits the corresponding consecutive-rejection
bit; it still rejects the group rather than forcing a recovery update.

### Zero Velocity

When runtime stationary gates pass, the filter can apply:

$$
v^n \approx 0 .
$$

The default runtime value disables this update unless the caller sets a positive
variance.

### Car Speed And NHC

The car-frame velocity model is:

$$
v^c=C_{cs}C_{ns}^{T}v^n=C_{cn}v^n.
$$

Car speed observes its forward component. Velocity NHC supplies zero
lateral/vertical observations. In the state ordering above, the full
three-component Jacobian is:

$$
H_c=
\begin{bmatrix}
0&C_{cn}&C_{cn}[v^n\times]&0&0&-[v^c\times]
\end{bmatrix}.
$$

NHC therefore has direct sensor-attitude, velocity, and mounting sensitivity,
as in Open Aided Navigation. The direct mounting block does not imply that
every mount axis is observable: its roll column vanishes for purely forward
car velocity. See [](observability.md).

NHC is eligible only when:

- EKF speed exceeds $0.05\,\mathrm{m/s}$;
- car-frame gyro norm is below $0.2\,\mathrm{rad/s}$;
- accelerometer norm deviation from gravity is below $1.0\,\mathrm{m/s^2}$.

The default period is $0.1\,\mathrm{s}$. Inactive epochs reset the scheduling
timestamp. With a positive period, eligible observations wait until
`elapsed + 1e-4 >= period`. The observation variance is:

$$
R_{\mathrm{eff}}=\frac{R_0}{\min(\Delta t_{\mathrm{obs}},1)}.
$$

GNSS is queued by `process_gnss` and fused at the next IMU epoch. An eligible
GNSS sample no more than $0.05\,\mathrm{s}$ old can share a sequential batch
with NHC.

### Car-Roll Prior

The optional flat-road prior is:

$$
\operatorname{roll}(q_{nc})\simeq0,\qquad
q_{nc}=q_{ns}*q_{cs}^{-1}.
$$

`set_r_car_roll_prior` configures its variance density, defaulting to $0.1$;
zero disables it. It runs at eligible NHC epochs using the same interval
scaling. Setting both lateral and vertical NHC variances to zero also disables
that scheduling path.

The predicted car roll depends directly on both sensor attitude and mounting.
Its Jacobian has nonzero columns in `6:8` and `15:17`. The prior expresses
a car/road-roll assumption; sustained road bank can be absorbed into mounting
error when that assumption is inaccurate.

## Injection And Reset

Additive coordinates receive their estimated true-minus-nominal corrections
with a plus sign. Both rotations receive left corrections:

$$
q_{ns}^{+}=\delta q(\hat\psi_{n\tilde n})*q_{ns},\qquad
q_{cs}^{+}=\delta q(\hat\psi_{c\tilde c})*q_{cs}.
$$

Their first-order reset blocks have the same sign:

$$
G_n=I+\tfrac12[\hat\psi_{n\tilde n}\times],\qquad
G_c=I+\tfrac12[\hat\psi_{c\tilde c}\times].
$$

The reset acts on both quaternion blocks and their cross terms:

$$
G=\operatorname{diag}(I_3,I_3,G_n,I_3,I_3,G_c),\qquad
P^+=G P_{\mathrm{updated}}G^T.
$$

## Initialization And Mount Modes

Let $v_{\min}$ denote `yaw_init_speed_mps`. Automatic mode waits for coarse
mounting readiness. Initial car yaw uses `heading_rad`, otherwise GNSS
course above $\max(v_{\min},1.0\,\mathrm{m/s})$, otherwise zero.
Manual mode accepts a caller-supplied sensor-to-car $q_{cs}$ and waits for
`heading_rad` plus speed above $\max(v_{\min},20/3.6\,\mathrm{m/s})$.

The facade composes the initial sensor attitude:

$$
q_{ns}=q_{nc}*q_{cs}.
$$

Let $P_{\mathrm{car},0}$ be the configured car-attitude prior in car axes and
$P_{cc}$ the coarse or manual mounting covariance. Preserving that car prior
requires:

$$
\begin{aligned}
P_{nn}&=C_{nc}(P_{\mathrm{car},0}+P_{cc})C_{cn},\\
P_{nc}&=C_{nc}P_{cc},\qquad P_{cn}=P_{nc}^T.
\end{aligned}
$$

The automatic coarse covariance is already in left car-frame mounting
coordinates and is copied directly into $P_{cc}$ by default. Manual mode uses
its configured mounting prior and continues estimating the mount. GNSS
reseeding preserves the full active calibration covariance, including
mounting/correction-offset cross terms. If a new car-attitude prior is used,
its sensor-attitude cross covariance with every retained calibration block
is rebuilt as $P_{n,\mathrm{cal}}=C_{nc}P_{c,\mathrm{cal}}$. If the previous
attitude is held, its full attitude/calibration covariance is retained and
aged. Reseeding does not restore the coarse seed.

## Sleep And Reseed Model

The public facade treats a large IMU timestamp gap as a missing-sample interval,
not as a long strapdown propagation interval. It clears stream coupling and
anchors the next IMU sample as the start of a new integration interval.

The stationary sleep model is only applied when the caller first marks the
stream boundary with `SensorFusion::end_trip()`. Without that marker, a gap of
at least 1 s is treated as unexpected in-trip data loss and the facade enters
GNSS reseed mode rather than aging the old navigation state.

For each aged diagonal covariance entry:

$$
P_{ii}^+ = P_{ii} + \sigma_\mathrm{added}^2 .
$$

Mount covariance is not aged because declared sleep assumes the physical mount
is unchanged. Short sleep is bounded at 15 minutes and keeps navigation usable.
Medium sleep is bounded at one hour and enters degraded dead reckoning only if
the resulting navigation covariance passes usability gates. Longer gaps, invalid
gaps, or failed usability gates enter GNSS reseed mode.

After declared sleep, the next GNSS update must pass the normal position and
velocity residual gates without the large-gap or accuracy-improvement bypass.

For exact public state behavior and sigma values, see
[](../runtime-state-and-persistence.md).

## Modeling Boundaries

The current runtime treats GNSS position and velocity at the sensor origin and
uses point-velocity NHC. It does not implement the target paper's antenna/rear
axle lever states, GNSS/IMU time-offset state, or correlated gyro-turn
measurement. Coarse alignment's angular-rate constraint remains a separate
startup estimator.

NHC directly observes combinations of mounting, sensor attitude, and velocity.
Direct Jacobian columns alone do not establish bank-independent mounting-roll
observability. A flat-road roll prior remains an explicit assumption.

The facade bounds estimated sensor correction offsets per axis:

$$
|b_\omega|\le1.5^\circ/\mathrm{s},\qquad
|b_f|\le1.5\,\mathrm{m/s^2}.
$$

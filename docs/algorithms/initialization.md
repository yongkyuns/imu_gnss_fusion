# Initialization and coarse alignment

The navigation filter begins with one nominal state and one joint covariance.
Automatic initialization first uses gravity to determine sensor tilt, then
matches IMU and GNSS velocity changes to determine sensor yaw. This stage
constructs a local prior from arbitrary mounting angles, including an inverted
sensor. It does not apply a small-angle update about an identity mounting.

An application can instead supply a complete joint prior through `from_prior`,
or supply known mounting and independent heading for stationary local-prior
initialization. Those supplied priors must be within the local convergence
region. Reference recordings never supply automatic initialization inputs.

## Automatic gravity and motion alignment

A qualified stationary interval supplies mean specific force and angular rate.
Its full six-axis IMU mean covariance is $Q_{\rm imu}/T_g$, with the declared
residual-acceleration covariance added to the force block. The mean gyro supplies
the additive gyro correction after accounting for Earth rotation. Its error
remains correlated with the gravity direction when the IMU noise is correlated.

Stationarity requires qualifying speed, force magnitude and gyro magnitude.
Successive completed gyro means must also be statistically compatible. For two
disjoint windows with durations $T_0,T_1$ and centre times $c_0,c_1$, their
difference has covariance

$$
S_\omega=Q_\omega(1/T_0+1/T_1)
+Q_{b_\omega}\{c_1-c_0-(T_0+T_1)/6\}.
$$

The full correlated covariance is used with `stationary_gyro_change_gate`.
An incompatible mean clears the candidate quiet windows while retaining any
motion alignment already in progress. This is a consistency test, not proof
that body rate is zero: constant or sufficiently gradual body motion can still
be confounded with gyro correction drift. It does not smooth raw input or
condition the navigation covariance.

While stopped, each new qualified receiver epoch replaces the starting epoch of
the pending alignment. The initializer therefore uses recent gravity and a
recent velocity baseline when the vehicle begins to move. These replacements
are separate candidate initializations, not repeated observations of a filter
state. Motion invalidates further stationary qualification; it does not erase a
valid alignment already integrating subsequent IMU data.

Let $t_0$ be the fixed orientation reference epoch of an alignment and let
$A(t)=C_{s_0s(t)}$ be the relative rotation obtained from the gyro. Define
$E(t)=\exp([\omega_{ie}^e\times](t-t_0))$, which maps the current Earth-fixed
axes into their inertial orientation at $t_0$. For a receiver velocity span
$[t_a,t_b]$, the matched vectors are

$$
\alpha=\int_{t_a}^{t_b} A(t)(\widetilde f_s+b_f)\,dt,
$$

$$
\beta=E(t_b)v^e_b-E(t_a)v^e_a-
\int_{t_a}^{t_b}E(t)\{g^e(x^e)-[\omega_{ie}^e\times]v^e\}\,dt.
$$

They obey $C_{e_0s_0}\alpha=\beta$. The stationary force also gives
$C_{e_0s_0}\bar f_s\parallel-g^e_0$. The first relation determines yaw only
when the change in velocity has sufficient transverse information relative to
gravity. Constant velocity and rest do not qualify. Both endpoint velocities
refer to the IMU, using the same rigid-body lever maps as normal navigation.

For vectors $a,b$, construct an orthonormal basis

$$
z=\frac{a}{\|a\|},\qquad
p=(I-zz^T)b,\qquad x=\frac{p}{\|p\|},\qquad y=z\times x,
\qquad B(a,b)=[x\ y\ z].
$$

The full-angle solution is

$$
C_{e_0s_0}=B(-g^e_0,\beta)B(\bar f_s,\alpha)^T,
\qquad C_{es}(t_b)=E(t_b)^T C_{e_0s_0}A(t_b).
$$

The force integral uses the raw IMU apertures and second-order integration.
The slowly varying gravity and Coriolis integral uses a trapezoidal rule across
the bounded alignment span. Earth rotation in the quiet gyro is resolved on the
same stored integration with its first-order gyro-correction sensitivity; this
is a local bias correction, not exact reintegration. The quiet window is not
assimilated a second time. Its corrected-force error and the original gravity
position and clock errors remain tied to their acquisition epoch after a
velocity-span restart.

For automatic mounting, the rear-point velocity determines initial car course.
The first accepted motion must have the configured forward or reverse direction
and negligible lateral velocity. Car bank and pitch retain their finite prior
uncertainties. The resulting $C_{cs}=C_{ec}^T C_{es}$ supplies mounting yaw and
provisional tilt; subsequent qualified gyro turns refine mounting tilt without
any recurring zero-roll observation. With a supplied mounting prior, its mean
and covariance are retained instead of deriving mounting from course.

For nonzero lever means, orientation and car course jointly determine the
corrected velocities. The bounded solve is a nonlinear relation
$(R,\chi)=\mathcal F(R,\chi;u)$ for physical inputs $u$. Its local left
rotation and course variations form $d\xi=(d\psi,d\chi)$. The derivative is

$$
(I-F_\xi)d\xi=F_u\,du.
$$

The same solve includes the quiet gyro's Earth-rate correction. Iterating the
mean does not repeatedly condition on the input likelihoods.

### Initial covariance and Jacobians

The basis derivatives are analytic. For $u=a/\|a\|$,

$$
du=\frac{I-uu^T}{\|a\|}\,da,
$$

and, with the definitions above,

$$
dp=(I-zz^T)db-(dz\,z^T+z\,dz^T)b,\quad
dx=\frac{I-xx^T}{\|p\|}dp,\quad
dy=dz\times x+z\times dx.
$$

Apply these derivatives to both bases. For $C=B_eB_s^T$,
$dC=dB_eB_s^T+B_e dB_s^T$ and the left attitude error is
$\operatorname{vee}((dCC^T-(dCC^T)^T)/2)$.

The temporary preintegration propagates relative-attitude, integrated-force,
correction, gravity-mean and clock uncertainty. These temporary uncertainty
coordinates are discarded at initialization; the navigation filter still has
21 error coordinates. The final factor maps all sources into that state once.
In particular, the last GNSS velocity supplies both velocity and course:

$$
d\chi=\frac{-v_E\,dv_N+v_N\,dv_E}{v_N^2+v_E^2},\qquad
d\psi_c=C_{ce}(d\psi_e-d\psi_{ec}).
$$

Its columns are shared by velocity, sensor yaw and mounting yaw. Creating
independent heading noise from this same velocity would discard these
cross-covariances. Position, lever arms, clock and quiet-IMU errors likewise
retain their shared columns. A GNSS epoch inside an IMU aperture retains that
aperture's noise columns through the unused remainder before navigation starts.

`motion_yaw_sigma_rad` limits the uncertainty at which a local state may start;
it does not replace the computed covariance. `motion_window_max_s` bounds the
velocity-comparison span. If that span has insufficient information, its
velocity integral restarts at the latest receiver epoch while the original
gravity direction, relative orientation and their uncertainty remain. This
allows a quiet start followed by slow creeping before informative acceleration.
It does not discard the gravity estimate or accumulate one arbitrarily long,
poorly conditioned force integral. Insufficient excitation leaves navigation uninitialized.
Neither the legacy CSV course column nor a zero course at rest supplies yaw.

## Stationary refinement of a supplied local prior

A validated stationary window may refine the prior once:

$$
0=g^e(x^e)+C_{es}(\bar{\widetilde f}_s+b_f)+\text{errors}.
$$

Its nonzero state Jacobian blocks are

$$
H_x=\Gamma,\qquad H_{\psi_e}=-[C_{es}\widehat f_s\times],\qquad H_{b_f}=C_{es}.
$$

The direct mean-force noise map is $C_{es}$. Sensor-window error and residual
physical acceleration belong in the observation covariance. Bias uncertainty
already in the joint prior is retained there, not added again to the observation.

`refine_gravity_prior` accepts an independent stationary window and returns the
updated nominal state and UDU factor. It applies the same positive-factor
conditioning and full rotation reset. A window reused for propagation requires
common noise factors; it cannot be supplied to this independent-window helper
as another independent observation.

`refine_gravity_prior_with_policy` also applies an explicit calibration policy.
The stationary supplied-prior path uses this entry point, so considered mounting and
correction means remain fixed from the first likelihood, including a manual
mounting prior. Their uncertainty and physical observation sensitivities remain
in the joint calculation. The estimate-all helper is available for a supplied
prior whose coordinates are all to be refined.

A gravity observation does not determine heading or uniquely distinguish
mounting tilt from vehicle bank. Stationary local-prior startup requires a
supplied mounting and independent car heading in `GnssSample.heading_rad` or
`Config.initialization.heading_prior_rad`. It does not substitute GNSS course.

This stationary path requires qualification to remain valid at
initialization. Motion invalidates a previously accumulated gravity mean; the
facade does not wait for vehicle motion and reuse an old gravity direction as
though it were current. While waiting for heading, it completes successive
nonoverlapping qualification windows instead of freezing the first mean. Each
record retains its measured duration and end epoch. Loss of qualification
clears both completed windows and the current partial accumulation.

At the physical GNSS epoch, the initializer selects the newest completed window
that precedes an available independent lever-rate gyro aperture. That gyro
aperture ends no later than the initial epoch and is consumed before normal
propagation. Delayed observations can select an older window; arrival time does
not replace the acquisition epoch. Only the selected window supplies a gravity
likelihood. Other cached means are never additional observations. This preserves
the separation of gravity, lever-rate and propagation input noise.

The initial gravity covariance uses the measured-mean intensity divided by the
selected window's actual duration plus `gravity_residual_std_mps2` squared.
The requested minimum duration and the unfinished next window are not used as
its averaging time. That declared residual
acceleration uncertainty is distinct from `max_gravity_error_mps2`, the
stationarity acceptance threshold.

Convenience-bootstrap `prior_std` is ordered like the 21-coordinate blocks,
but its first three vector blocks describe position, velocity and **car**
attitude in NED. Correction uncertainty is in sensor axes and mounting
uncertainty in car axes. Initialization transports these into ECEF sensor-error
coordinates, preserving the induced sensor-attitude/mounting correlation. The
full joint prior accepted by `from_prior` already uses the core ECEF error
coordinates and is not replaced by those diagonal convenience values.

The receiver initializes only the velocity directions it measures. For a
horizontal observation, the inverse measurement map uses the ECEF projector
$\Pi_v=P_v^T P_v$. The orthogonal velocity direction retains its supplied prior
uncertainty and cross-covariances. The receiver factor, direct gyro lever-arm
factor and clock sensitivity are mapped through the same projector. A missing
down-velocity component therefore does not acquire a fabricated zero-velocity
likelihood. Without a velocity observation, the velocity prior is retained.
Stationary qualification still needs a finite qualifying speed; unknown velocity
values do not establish stationarity.

## One state through alignment and navigation

Coarse alignment uses the same navigation state, prediction, joint covariance
and full accepted gain as subsequent navigation. It is a lifecycle/readiness
designation. GNSS, rear-axle and qualified gyro-turn observations can update
any correlated estimated coordinate in either phase.

The turn model observes the two transverse car body rates. It does not impose
zero roll. Its physical Jacobian retains gyro-correction and Earth-rate
sensor-attitude sensitivity. In an ideal vertical-axis turn, its direct
mounting sensitivity is to tilt; the joint gain is not restricted to those two
coordinates. At zero turn rate, the ideal model supplies no direct mounting
information, even though prior correlations may mediate state updates.

The default facade also requires sustained turn excitation. Disjoint physical
windows accumulate a raw gyro mean; its axial car-rate Jacobian includes gyro
correction, mounting and sensor-attitude uncertainty. The lower confidence
bound must exceed `min_turn_rate_radps` before the next window is eligible.
The bound uses the sum of state-projected and mean-noise standard deviations,
which remains conservative without assuming independence between the current
state and that past gyro mean. An isolated noisy aperture therefore cannot
qualify a turn. Accepted observations still use each original raw aperture,
its actual duration, shared IMU noise and the full joint gain. Sustained axial
rotation establishes excitation; it does not establish the planar-motion
assumptions on its own.

The coarse-alignment completion criteria are independent:

- Tilt readiness requires accepted turn excitation of at least
  `minimum_turn_angle_rad` (default 0.35 rad) and each of the two car-frame
  mounting tilt error standard deviations to be at most
  `coarse_tilt_sigma_rad` (default 5 degrees).
- Yaw readiness requires the mounting yaw error standard deviation to be at
  most `coarse_yaw_sigma_rad` (default 8 degrees), after a valid startup.
  It does not depend on gyro-turn excitation. The separate
  `motion_yaw_sigma_rad` startup limit remains 0.35 rad.

Both criteria must hold at the same epoch to complete coarse alignment.
`alignment_readiness()` reports the current criteria separately; `mount_ready()`
reports the completed phase, which remains latched. Neither is a requirement
to start or propagate the navigation state. A phase transition changes neither
the gain nor the likelihoods and retains all calibration uncertainty and
cross-covariances. A shrinking diagonal covariance alone is not proof of
physical observability or a correct mounting estimate.

See [](observability.md) and [](../api-and-conventions.md).

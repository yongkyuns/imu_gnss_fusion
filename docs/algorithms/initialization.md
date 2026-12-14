# Initialization and coarse alignment

Initialization creates the first nominal state and its joint covariance.
Coarse alignment then checks whether mounting tilt and yaw have become ready.
These are separate steps: the filter can start producing navigation estimates
while mounting is still being refined.

Gravity supplies **initial sensor tilt**. Informative IMU/GNSS motion supplies
initial sensor yaw and, with a travel-direction assumption, mounting yaw.
After startup, qualified gyro-turn observations refine mounting tilt through
the same joint filter used for navigation. Gravity is not repeatedly used to
level the car or force a zero-roll solution.

## Choose an initialization path

| Path | What the caller supplies | What the runtime establishes |
| --- | --- | --- |
| Gravity and motion | A qualified stationary start, then informative motion and GNSS velocity; mounting may be automatic or supplied. | A full-angle sensor-orientation prior, with automatic mounting when `MountMode::Auto` is selected. |
| Known mounting and independent heading | `MountMode::Manual(q_cs)`, a valid local mounting prior, independent car heading and qualified stationary data | A local prior refined once by gravity. |
| Complete joint prior | `SensorFusion::from_prior` or `NavigationFilter::new`, including the exact epoch and full covariance | Starts directly from that prior, without a stationary-motion assumption. |

A *local prior* places the nominal rotations near enough to the actual
orientations for a small-error filter to be meaningful. Automatic acquisition
constructs such a prior using a full-angle alignment; it does not start a
small-angle update around identity mounting when the sensor is upside down.
A supplied prior must already meet that requirement.

Known mounting without independent heading also uses the gravity/motion path:
motion establishes sensor yaw while retaining the supplied mounting prior.

```{figure} ../_static/diagrams/navigation-startup.svg
:target: ../_static/diagrams/navigation-startup.svg
:alt: Three initialization paths create one joint local prior. The same filter runs during coarse alignment. Tilt readiness and yaw readiness are evaluated separately and must both pass to complete alignment; state and covariance continue unchanged into the navigation phase.
:class: framed

Initialization chooses the first distribution. Readiness changes the reported
phase, while the same estimator and uncertainty continue through that change.
```

Reference trajectories used for evaluation never supply inputs to automatic
initialization. They remain comparisons of the resulting estimates.

(one-state-through-alignment-and-navigation)=
## Tilt readiness and yaw readiness

Once a navigation state exists, `alignment_readiness()` reports two current
criteria. Their default thresholds come from `InitializationConfig`:

| Criterion | Required evidence | Default completion limit |
| --- | --- | --- |
| `tilt_ready` | Accepted gyro-turn excitation reaches `minimum_turn_angle_rad`, and each car-frame mounting-tilt error is sufficiently certain | At least 0.35 rad of accepted turn angle; each of the first two mounting error standard deviations at most 5°. |
| `yaw_ready` | Mounting yaw error is sufficiently certain after valid startup | Mounting yaw error standard deviation at most 8°. No gyro-turn excitation requirement. |

**Both must hold at the same epoch** to complete coarse alignment.
`mount_ready()` records that this completion has occurred and remains true.
`alignment_readiness()` continues to reflect current uncertainty, which may
later increase. Applications should choose the current criteria when deciding
whether uncertainty is acceptable now.

The 5°, 5° and 8° values are completion limits, not imposed covariances and not
Euler-angle error bounds. They refer to the three local car-frame mounting
rotation errors. The separate `motion_yaw_sigma_rad` limit controls admission
of an automatically acquired local state; its default is 0.35 rad, about 20°.
The actual computed covariance is retained at startup rather than replaced
with that limit. Initial prior uncertainty is supplied separately through
`prior_std` or the complete joint covariance.

With sparse constraint updates, the facade accumulates turn angle across
consecutive eligible IMU intervals. That pending angle counts toward readiness
only when the scheduled gyro-turn block is accepted. Invalidation or rejection
clears the pending angle without adding it to accepted excitation. The default
stride therefore does not count skipped intervals as separately accepted
observations.

The transition from `Phase::CoarseAlignment` to `Phase::Navigation` changes
neither observation equations nor gain. GNSS, rear-axle constraints and qualified
turn observations use the full joint state in both phases. A small diagonal
variance alone is not proof that the mounting is physically correct; see
[](observability.md).

These readiness checks belong to `SensorFusion`. Direct core callers own
lifecycle reporting and can set `NavigationFilter`'s phase explicitly. Changing
that phase alone does not change estimation.

## Automatic gravity and motion alignment

### Collect a qualified stationary window

A stationary window supplies mean specific force and mean angular rate over its
actual duration $T_g$. Its six-axis IMU mean covariance is $\mathbf Q_I/T_g$;
the declared residual-acceleration covariance is added to the force block.
The quiet gyro supplies an additive correction after accounting for Earth
rotation. Correlations between accelerometer and gyro errors are retained.

Stationary qualification uses receiver speed, gyro magnitude and proximity of
specific-force magnitude to gravity. Successive completed gyro means must also
be statistically compatible. For disjoint windows with durations $T_0,T_1$ and
centre times $c_0,c_1$, the covariance of their difference is

$$
\mathbf S_\omega
=\mathbf Q_\omega(1/T_0+1/T_1)
+\mathbf Q_{b_\omega}\left(c_1-c_0-\frac{T_0+T_1}{6}\right).
$$

`stationary_gyro_change_gate` tests the difference using this full correlated
covariance. An incompatible mean clears candidate quiet windows while retaining
any motion alignment already in progress. This test helps reject rocking or
creeping; constant or sufficiently gradual body rotation can still be confused
with gyro drift. It does not smooth navigation input or condition an existing
navigation covariance.

While stopped, a newly qualified receiver epoch replaces the pending alignment's
starting epoch. The vehicle therefore begins moving from a recent gravity and
velocity baseline. These are replacement candidates, not repeated measurements
of an existing filter state. Motion stops further stationary qualification but
preserves an already valid alignment as subsequent IMU data arrive.

### Match IMU motion to GNSS velocity change

Gravity gives one direction in sensor coordinates. A sufficiently different
motion direction provides the second direction needed to establish yaw.
Constant velocity adds no such information.

Let $t_0$ be the fixed orientation-reference epoch. The gyro provides
$\mathbf A(t)=\mathbf C_{s_0s(t)}$, the relative sensor rotation. Define
$\mathbf E(t)=\operatorname{Exp}([\boldsymbol\omega_{ie}\times](t-t_0))$.
For a receiver-velocity span $[t_a,t_b]$, form

$$
\boldsymbol\alpha
=\int_{t_a}^{t_b}\mathbf A(t)
 (\tilde{\mathbf f}_s+\hat{\mathbf b}_f)\,dt,
$$

$$
\boldsymbol\beta
=\mathbf E(t_b)\mathbf v_b^e-\mathbf E(t_a)\mathbf v_a^e
-\int_{t_a}^{t_b}\mathbf E(t)
 \left(\mathbf g^e-[\boldsymbol\omega_{ie}\times]\mathbf v^e\right)dt.
$$

Both endpoint velocities refer to the IMU, after applying the same antenna
lever model as normal navigation. The matched directions obey
$\mathbf C_{e_0s_0}\boldsymbol\alpha=\boldsymbol\beta$. Stationary force
provides $\mathbf C_{e_0s_0}\bar{\mathbf f}_s\parallel-\mathbf g_0^e$,
where $\bar{\mathbf f}_s$ is the stationary specific-force mean. Automatic
alignment starts with zero nominal accelerometer correction and retains its
uncertainty in the shared factor.
Yaw becomes measurable only when the motion pair has enough information
transverse to gravity.

For two nonparallel vectors $\mathbf a,\mathbf b$, construct a basis:

$$
\begin{aligned}
\mathbf z&=\mathbf a/\|\mathbf a\|,\\
\mathbf p&=(\mathbf I-\mathbf z\mathbf z^{\mathsf T})\mathbf b,\\
\mathbf x&=\mathbf p/\|\mathbf p\|,\qquad
\mathbf y=\mathbf z\times\mathbf x,\qquad
\mathbf B(\mathbf a,\mathbf b)=[\mathbf x\ \mathbf y\ \mathbf z].
\end{aligned}
$$

The full-angle solution aligns the two bases:

$$
\mathbf C_{e_0s_0}
=\mathbf B(-\mathbf g_0^e,\boldsymbol\beta)
 \mathbf B(\bar{\mathbf f}_s,\boldsymbol\alpha)^{\mathsf T},
\qquad
\mathbf C_{es}(t_b)
=\mathbf E(t_b)^{\mathsf T}\mathbf C_{e_0s_0}\mathbf A(t_b).
$$

The force integral uses physical IMU apertures and second-order integration.
The slowly varying gravity/Coriolis integral uses a trapezoidal approximation
across the bounded span. Quiet-gyro Earth-rate correction uses the stored
first-order gyro-correction sensitivity; it is not exact reintegration of all
previous samples.

`motion_window_max_s` bounds each velocity-comparison span. If it does not
provide sufficient information, its velocity integral restarts at the latest
receiver epoch while the original gravity direction, relative orientation and
uncertainty remain. A quiet start followed by slow creeping can therefore wait
for informative acceleration without discarding the gravity estimate or
integrating one indefinitely long force span. If useful motion never arrives,
automatic navigation remains uninitialized.

### Establish mounting and travel direction

With automatic mounting, rear-point velocity establishes initial car course.
The first accepted movement must match `initial_travel_direction` and have
negligible lateral velocity. Velocity alone cannot distinguish a forward-facing
car from a reversing car rotated by 180°, so this assumption is explicit.
Ordinary GNSS course is not an independent heading measurement.

Car bank and pitch retain finite prior uncertainty. Combining car orientation
with the acquired sensor orientation gives
$\mathbf C_{cs}=\mathbf C_{ec}^{\mathsf T}\mathbf C_{es}$.
This supplies mounting yaw and provisional tilt. Subsequent qualified turns
refine mounting tilt without imposing zero vehicle roll. A supplied mounting
prior retains its mean and covariance instead of being recreated from course.

Nonzero lever arms make orientation and car course depend on the same corrected
velocities. The bounded geometry solve therefore handles them together. If
$(\mathbf R,\chi)=\mathcal F(\mathbf R,\chi;\mathbf u)$ expresses that
relation for physical inputs $\mathbf u$, its local derivative satisfies

$$
(\mathbf I-\mathbf F_\xi)d\boldsymbol\xi
=\mathbf F_u\,d\mathbf u,
\qquad d\boldsymbol\xi=(d\boldsymbol\psi,d\chi).
$$

The same solve includes the quiet gyro's Earth-rate correction. Iterating the
mean relation does not count its input measurements repeatedly.

(initial-covariance-and-jacobians)=
### Preserve shared initial uncertainty

The initializer differentiates its basis construction analytically. For
$\mathbf u=\mathbf a/\|\mathbf a\|$,

$$
d\mathbf u
=\frac{\mathbf I-\mathbf u\mathbf u^{\mathsf T}}{\|\mathbf a\|}
 d\mathbf a.
$$

The remaining basis derivatives follow from the product and cross-product
rules. For $\mathbf C=\mathbf B_e\mathbf B_s^{\mathsf T}$,
$d\mathbf C=d\mathbf B_e\mathbf B_s^{\mathsf T}
+\mathbf B_e d\mathbf B_s^{\mathsf T}$; the skew part of
$d\mathbf C\mathbf C^{\mathsf T}$ gives the left rotation error.

Temporary preintegration tracks relative attitude, integrated force, correction,
gravity-mean and clock uncertainty. These temporary coordinates are mapped into
the 21-coordinate navigation prior once and then discarded. The final receiver
velocity is shared by velocity and course, whose differential is

$$
d\chi=\frac{-v_E\,dv_N+v_N\,dv_E}{v_N^2+v_E^2}.
$$

Its error columns therefore also affect sensor yaw and mounting yaw. Assigning
independent heading noise to course derived from that same velocity would lose
those correlations. Position, geometry, clock and quiet-IMU sources retain their
shared columns too. If startup occurs inside an IMU aperture, its unused
remainder retains the original measured-mean noise before normal propagation.

The original quiet window is not applied a second time. Its gravity-position,
clock and corrected-force errors stay attached to their original epoch even
when a later velocity span is restarted.

## Stationary refinement of a supplied local prior

A supplied local prior can use one independent stationary gravity observation:

$$
\mathbf0=\mathbf g^e(\tilde{\mathbf x}^e)
+\mathbf C_{\tilde e s}
 (\bar{\tilde{\mathbf f}}_s+\hat{\mathbf b}_f)
+\text{errors}.
$$

Its nonzero state blocks are

$$
\mathbf H_x=\mathbf\Gamma,\qquad
\mathbf H_{\psi_{e\tilde e}}
=-[\mathbf C_{\tilde e s}\hat{\mathbf f}_s\times],\qquad
\mathbf H_{b_f}=\mathbf C_{\tilde e s}.
$$

The direct mean-force noise map is $\mathbf C_{\tilde e s}$.
Sensor-window noise and declared residual physical acceleration belong in the
observation covariance. Correction uncertainty already present in the joint
prior is retained there and is not added again as independent sensor noise.

`refine_gravity_prior` returns the updated nominal state and UDU covariance.
`refine_gravity_prior_with_policy` also honors explicit considered calibration
parameters. The stationary facade path uses the policy-aware helper, so a held
mounting or correction mean remains held from the first observation. Its
uncertainty and measurement sensitivity remain in the calculation.

The helper requires a window independent of propagation inputs. Reusing an
already propagated window requires shared noise factors and cannot be represented
as another independent call to this helper.

### Heading, window selection and physical time

Stationary facade startup needs known mounting and independent car heading from
`GnssSample.heading_rad` or `initialization.heading_prior_rad`. Gravity cannot
determine heading or uniquely separate mounting tilt from car bank. A course
column at rest cannot satisfy that heading requirement.

Stationary qualification must still be valid when this path initializes.
While waiting for heading, the facade completes successive nonoverlapping
windows, each with its actual duration and end epoch. Loss of qualification
clears those windows and the partial accumulation.

At the physical GNSS epoch, initialization chooses the newest completed window
that precedes an available, independent gyro aperture for the lever-rate
calculation. That gyro aperture ends no later than the initial epoch and is
consumed before normal propagation. Delayed data may select an older completed
window; packet arrival time does not replace acquisition time. Only the chosen
window contributes a gravity observation.

The gravity covariance uses that window's actual duration plus
`gravity_residual_std_mps2` squared. The requested minimum duration and an
unfinished next window are not its averaging time. The residual standard
deviation describes physical acceleration uncertainty;
`max_gravity_error_mps2` is instead an acceptance threshold.

### Prior coordinates and partial velocity

Convenience `prior_std` follows the 21-coordinate block order, but its position,
velocity and **car-attitude** entries are in NED. Corrections are in sensor
axes and mounting uncertainty is in car axes. The initializer maps them into
ECEF sensor-attitude error coordinates and retains the induced correlations.
A complete covariance passed to `from_prior` already uses the core coordinates
and is not replaced by these diagonal convenience values.

Receiver initialization uses only measured velocity directions. With horizontal
velocity, the inverse measurement map uses the ECEF projector
$\boldsymbol\Pi_v=\mathbf P_v^{\mathsf T}\mathbf P_v$. The unobserved
direction keeps its prior uncertainty and cross-covariances. Receiver noise,
direct gyro lever noise and clock sensitivity use that same projector. With no
velocity likelihood, the prior velocity is retained. Stationary qualification
still requires a finite measured speed; an unknown value is not evidence of
rest.

## Qualify turn excitation after startup

Default `process_imu` requires sustained axial rotation before enabling its
gyro-turn observation. A completed, disjoint gyro-mean window provides a
car-axis rate and its uncertainty from gyro correction, mounting, sensor
attitude and measured-mean noise. The lower confidence bound must exceed
`min_turn_rate_radps` before the next window is eligible.

The bound uses the sum of state-projected and mean-noise standard deviations.
This remains conservative without assuming independence between the current
state and the previous gyro mean. An isolated noisy sample cannot by itself
qualify a sustained turn.

Qualification and [constraint cadence](navigation-filter.md#constraint-cadence)
have separate roles. Qualification determines which intervals are eligible.
`filter.pseudo_measurement_stride` selects when an eligible constraint is
evaluated; its default is every tenth consumed interval. The selected observation
uses that original aperture, its actual duration and its shared-noise factor.
Elapsed eligible time changes only the independent constraint covariance.
Every IMU interval still propagates the navigation state. The earlier gravity
and motion acquisition also continues to use every physical input aperture.

Turn qualification establishes excitation. The configured motion assumptions
must separately support small transverse body rates. Applications with vehicle,
suspension or slip information can supply explicit per-interval
`ConstraintValidity` through `process_imu_with_constraints`.

## Find the implementation

| Responsibility | Source |
| --- | --- |
| Stationary collection, initialization choice and independent readiness | [`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs) |
| Construction fields and default readiness limits | [`fusion_types.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion_types.rs) |
| Gravity refinement of a supplied prior | [`initialization.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/initialization.rs) |
| Full-angle acquisition and shared initial covariance | [`initialization/alignment.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/initialization/alignment.rs) |
| Coupled mounting/course/lever derivatives | [`initialization/alignment/geometry.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/initialization/alignment/geometry.rs) |

For how to interpret limited excitation, continue with [](observability.md).
For construction and stream handling, see [](../api-and-conventions.md) and
[](../runtime-state-and-persistence.md).

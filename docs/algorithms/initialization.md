# Initialization and coarse alignment

The filter begins with one nominal state and one joint covariance. It is a local
error-state model: the supplied sensor attitude and mounting prior must lie
inside the supported convergence basin. A broad or multimodal orientation
requires a different initialization method.

## Gravity prior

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
The streaming bootstrap uses this entry point, so considered mounting and
correction means remain fixed from the first likelihood, including a manual
mounting prior. Their uncertainty and physical observation sensitivities remain
in the joint calculation. The estimate-all helper is available for a supplied
prior whose coordinates are all to be refined.

A gravity seed determines sensor tilt. It does not determine sensor heading or
uniquely distinguish mounting tilt from vehicle bank. `gravity_alignment`
therefore takes an external yaw, and any provisional car-level assumption must
retain its actual uncertainty. The streaming bootstrap requires an independent
car heading in `GnssSample.heading_rad` or
`Config.initialization.heading_prior_rad`. It does not substitute GNSS course.
A moving start supplies a complete local prior through `from_prior`.

The bootstrap requires stationary qualification to remain valid at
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

The facade's construction profile specifies stationary qualification, heading
availability, initial covariance, required turn excitation and tilt uncertainty
criteria. A phase transition changes neither the gain nor the likelihoods and
retains all calibration uncertainty and cross-covariances. A shrinking diagonal covariance alone is not proof of physical
observability or a correct mounting estimate.

See [](observability.md) and [](../api-and-conventions.md).

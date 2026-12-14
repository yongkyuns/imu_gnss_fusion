# Navigation filter implementation

The runtime estimates one joint inertial/GNSS navigation state. The
{download}`mathematical paper <../navigation-filter-formulation.pdf>` provides
the complete derivations. This page describes the baseline implemented in
`sensor_fusion::navigation`.

## State

| Zero-based error indices | Quantity | Expression frame / units |
| --- | --- | --- |
| 0–2 | IMU position error | ECEF, m |
| 3–5 | IMU velocity error | ECEF, m/s |
| 6–8 | Sensor attitude left error | ECEF, rad |
| 9–11 | Accelerometer additive correction | Sensor, m/s² |
| 12–14 | Gyro additive correction | Sensor, rad/s |
| 15–17 | Mounting left error | Car, rad |
| 18 | GNSS-to-IMU time offset | s |
| 19 | Antenna height above IMU | m |
| 20 | Rearward IMU-to-rear-axle distance | m |

The two rotations use unit quaternions, giving 23 nominal scalars. The
covariance retains all cross-blocks. Mounting and lengths are uncertain
constants; their uncertainty is not replaced with artificial process noise.
The selected correction and clock models have constant conditional means and
characterized random-walk intensities.

## Prediction

The ECEF equations use sensor attitude directly:

$$
\dot x^e=v^e,\qquad
\dot v^e=-2[\omega_{ie}^e\times]v^e+g^e(x^e)+C_{es}\widehat f_s.
$$

The effective J2 gravity model includes centrifugal acceleration once. Its
analytic position derivative uses the same gravity model. Evaluation uses
single-precision normalized radius and unit vectors, avoiding large powers of
Earth radius. Global ECEF position remains double precision. Sensor attitude
includes both measured inertial angular rate and Earth rotation.

`Prediction::new` evaluates normalized Heun RK2. Its two stages share the same
physical interval-mean input. `transition` and `input_jacobian` are analytic
chain-rule derivatives of that exact map, including calibration compensation,
quaternion lifts/projections and both stage normalizations. Sparse directional
matrix products avoid storing dense 23-by-23 ambient matrices.

`Prediction::dense` evaluates the normalized Heun dense extension within the
same aperture and returns its state, transition, shared-input derivative and
time derivative. No numerical derivative or symbolic package is used at runtime.

## Observations

| Model | Predicted quantity | Additional structure |
| --- | --- | --- |
| `measurement::antenna_position` | $x^e+C_{ec}r_A^c$ | Mounting and antenna-height sensitivity. |
| `measurement::antenna_velocity` | $v^e+C_{ec}(\omega_{ec}^c\times r_A^c)$ | Earth-relative gyro rate and shared gyro noise. |
| `measurement::rear_axle_velocity` | Lateral/vertical components of $C_{ce}v^e+\omega_{ec}^c\times r_R^c$ | Constraint at the rear axle, including longitudinal distance. |
| `measurement::gyro_turn` | Forward/right components of $\omega_{ec}^c$ | Small transverse body-rate assumption; direct mounting-tilt sensitivity in an ideal vertical-axis turn. |
| `measurement::gravity_initialization` | $g^e+C_{es}(\bar f_s+b_f)$ | One validated stationary likelihood for a supplied local prior. |

Each model supplies its value, full 21-column state Jacobian and six-column
sample-noise Jacobian. The physical gyro-turn model includes gyro-correction
sensitivity and the Earth-rate sensor-attitude term. It is not truncated to
mounting columns. All accepted observations can update correlated estimated
states through the joint covariance.

### Partial GNSS velocity

The antenna-velocity model remains three-dimensional. A receiver that supplies
only horizontal velocity observes its north/east projection. If $P_v$ contains
the first two rows of $C_{ne}$, the selected observation is formed with

$$
T_m=\operatorname{diag}(I_3,P_v),\qquad
r'=T_m r,\quad H'=T_m H,\quad D'=T_m D.
$$

The same row projection applies to the transported prior factor, shared IMU
factor, continuous latent-drive factor and receiver-noise factor. With a full
source covariance, the selected covariance is $T_m R T_m^T$; callers can instead
supply that measured marginal directly. The core covariance contract uses
ECEF position followed by the selected velocity coordinates.

Three-dimensional velocity uses $P_v=I_3$. An unavailable velocity observation
contributes no velocity rows. Missing down velocity is never replaced by a
zero-velocity observation, and horizontal innovation editing uses two degrees
of freedom. This is a linear selection of the same physical antenna model,
including lever-arm and delay sensitivities.

### Motion constraints

Velocity and gyro-turn constraints use the same two Heun stages as prediction
on selected raw intervals. The positive `pseudo_measurement_stride` defaults to
10 (approximately 10 Hz for 100 Hz IMU input); stride 1 uses every interval.
All raw IMU intervals still propagate state and covariance. Nonselected
intervals do not evaluate constraint residuals or Jacobians. GNSS is handled
in its own aperture regardless of cadence. When GNSS and pseudo constraints
are both present, all accepted blocks contribute to one correction and one
nominal-state injection; they share the original physical noise columns.

An invalid constraint contributes no rows and resets only its own eligible
duration. At the scheduled epoch, a valid representative observation uses
the continuous duration of eligibility since the last scheduled update or
invalidation. No skipped constraint measurements are stored or synthesized.
A rejected block consumes its opportunity. A partial final window is not
forced into an additional correction. There is no recurring zero-roll
observation or arbitrary accelerometer leveling during motion.

## Common covariance factor

For one physical aperture, form endpoint and residual factors with common
columns:

$$
\begin{bmatrix}L_e\\L_y\end{bmatrix}
=
\begin{bmatrix}
\Phi L_0&BW&N_e&0\\
A_yL_0&D_yW&N_y&V
\end{bmatrix}.
$$

The columns represent the prior, the one shared IMU sample, continuous
bias/clock drift and independent receiver/constraint errors. Shared gyro noise
appears in prediction, antenna velocity, rear-axle velocity and gyro-turn through
those same columns. Adding a separate copy to each measurement covariance would
change the stochastic model.

Continuous latent-drive factors use midpoint dynamics and positive two-node
quadrature. The integration is partitioned at an interior GNSS acquisition epoch.
Noise after that epoch cannot affect that observation, including clock drift.
GNSS timing sensitivity includes the time derivative of the actual antenna
prediction on the dense trajectory, not a colocated velocity approximation.

## Joint correction

Physical observation blocks are edited by their squared Mahalanobis innovation.
After rejected blocks are removed, every estimated state coordinate uses the
same complete set of accepted residuals:

$$
C_{ey}=L_eL_y^T,\qquad S=L_yL_y^T,\qquad K=C_{ey}S^{-1}.
$$

The runtime evaluates this joint correction as a sequence of orthogonal scalar
innovations, without forming an inverse. For a remaining observation row $a$
with residual $r$, the scalar variance and gain are

$$
s=aa^T,\qquad k=L_ea^T/s.
$$

The accumulated correction increases by $kr$, and the error factor becomes
$L_e-ka$. Each remaining observation row $b$ is projected against $a$;
its residual receives the same projection. A second projection pass reduces
single-precision loss of orthogonality. These operations retain the common
noise columns; correlated observations are not treated as independent physical
measurements. All block gates use the original joint distribution before the
scalar sequence starts. The public inspection API can also return the equivalent
gain in the original residual coordinates; the runtime omits that unused matrix.

There are no measurement-type or alignment-phase gain masks. A gyro-turn
observation can update any estimated state whose cross-covariance with that
residual is nonzero. A zero direct Jacobian column does not imply a zero gain
row, and neither a nonzero gain nor reduced covariance establishes separate
physical observability. See [](observability.md).

An explicit considered-parameter policy can hold a selected calibration mean
fixed. This zeros that complete gain row for every observation while retaining
its uncertainty, cross-covariances and physical measurement sensitivities.
Estimated coordinates continue to use the full accepted joint gain. Coarse
alignment is lifecycle metadata and does not alter these equations.

Using the gain actually applied to the mean, the posterior error factor is

$$
L_{\mathrm{err}}=L_e-KL_y.
$$

Both quaternion corrections are injected on the left. The full reset matrix
$J$ transforms this factor, including both complete three-dimensional rotation
blocks. The reset acts directly on $L_{\mathrm{err}}$ before its single final
compression. The stored covariance is a unit-upper/diagonal factorization
of $JL_{\mathrm{err}}L_{\mathrm{err}}^TJ^T$.

`Udu` obtains nonnegative pivots from positive sums in the rectangular factor.
Reverse modified Gram–Schmidt with a second projection pass reduces loss of
orthogonality in single precision. Compensated dot products use four independent
accumulators for longer rows. Exact zero source columns are removed; small
nonzero directions are retained. Triangular solves evaluate physical-block
gate statistics without matrix inversion.
An invalid or unrepresentable numerical result is reported; the implementation
does not repair it by clipping eigenvalues or adding unexplained variance.

## Noise and rate semantics

`SpectralDensity<N>` denotes a continuous covariance intensity.
`MeasurementCovariance<N>` denotes a covariance of one physical measurement.
The types have separate constructors and uses.

| Quantity | Covariance used |
| --- | --- |
| White IMU mean over duration $h$ | $Q_I/h$ |
| Integrated white constraint over $h$ | $\mathcal R h$ |
| The same constraint expressed as an average | $\mathcal R/h$, with every residual/factor row divided by $h$ |
| Representative sparse constraint average | $\mathcal R/T$, where $T$ is its eligible duration |
| Representative sparse constraint integrated over selected aperture $h$ | $\mathcal R h^2/T$ |
| Bias random-walk increment | Integral of the characterized driving intensity through the dynamics |
| One GNSS receiver solution | Supplied per-fix covariance, including correlations; no inter-fix scaling |

Allan white and random-walk coefficients can define the corresponding physical
intensities under the paper's spectral and sampling convention. Bias instability
is not interchangeable with a random-walk intensity or a startup covariance.
Receiver, clock and motion-constraint errors need their own characterization.

The held-mean input approximation does not recover unresolved within-aperture
noise. For white acceleration, its position covariance differs from an ideal
continuous source by $qh^3/12$ per aperture, while velocity covariance is $qh$.
Tests check this expected remainder and its convergence with sample refinement.
Rate scaling cannot whiten sustained sideslip, bank or suspension motion.
The sparse constraint models the independent physical constraint uncertainty
as a continuous-time penalty represented by one selected interval. At a
constant sensitivity and state, its independent-noise information over equal
eligible time is unchanged by stride. The actual single-aperture IMU noise,
latent process noise, their shared cross-covariances, and GNSS covariance are
not rescaled. This is a representative-sample approximation, not the exact
likelihood of all skipped samples: varying sensitivities, shared sensor noise,
nonlinear dynamics, and outlier decisions can change the effective total
information and trajectories. Recorded regressions must qualify the chosen
cadence and physical noise profile.

## Failure and support boundaries

A core step is transactional: invalid epochs, noncontiguous intervals,
unsupported aperture length, invalid input or numerical failure leave its prior
unchanged. Statistical rejection removes that physical observation block while
prediction and other valid observations can proceed.

The core supports one GNSS PVT solution inside the unconsumed interval. If the
computed delay correction changes its aperture association, the receiver block
is omitted and the same prior recomputed. General retrospective trajectory
relinearization is not implemented. The streaming adapter reports bounded-buffer
and lateness failures separately.

The input contract assumes independent accepted receiver errors and a qualified
white approximation for active constraints. Strongly correlated outputs need a
separately derived observation model. The conditional Gauss–Markov correction
model in the paper is not selected by the baseline runtime.

See [](initialization.md), [](observability.md),
[](../runtime-state-and-persistence.md) and [](../testing.md).

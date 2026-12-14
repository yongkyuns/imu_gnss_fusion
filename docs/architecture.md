# Architecture

The workspace separates navigation estimation from sensor transport, replay,
visualization and road-event interpretation. Applications use `SensorFusion`
for bounded streaming input handling. Callers that already own a validated
initial distribution and physical interval schedule can use `NavigationFilter`
directly. Both paths use the same navigation equations and covariance update.

## Runtime ownership

| Boundary | Responsibility |
| --- | --- |
| `fusion_types.rs` | Typed samples, one hierarchical construction configuration, runtime errors and presentation outputs. |
| `fusion.rs` | Stationary startup collection, physical-epoch buffering, input dispatch, initialization and lifecycle. |
| `navigation/state.rs` | The 21-coordinate error layout, 23-scalar nominal state, additive corrections, left rotation injection and reset. |
| `stack-algebra` | Fixed algebra, named/static access, covariance factorization/conditioning and optional frame-aware robotics operations. |
| `navigation/math.rs` | Application frame names, shared algebra re-exports, WGS84 conversions and a gravity orientation seed. |
| `navigation/prediction.rs` | ECEF mechanization, Heun RK2, analytic transition/input derivatives and the dense trajectory. |
| `navigation/measurement/` | Separate antenna position, antenna velocity, rear-axle velocity, gyro-turn and startup gravity models. Each owns its prediction and complete Jacobians. |
| `navigation/initialization.rs` | One stationary gravity likelihood applied to a supplied local joint prior. |
| `navigation/initialization/motion.rs` | Global gravity and matched-velocity alignment, bounded preintegration and shared initial uncertainty. |
| `navigation/initialization/motion/geometry.rs` | Coupled sensor orientation, car course and lever geometry with analytic derivatives. |
| `navigation/filter.rs` | Raw-interval transport, pseudo cadence, process/measurement noise correlation, acquisition epochs and atomic state commits. |
| `navigation/accumulation.rs` | Pending constraint integrals, separate prior/process factors and current covariance access. |
| `navigation/estimation.rs` | Physical-block editing, considered-parameter selection, rotation reset and diagnostics; shared numerical conditioning preserves the full accepted joint correction. |
| `navigation/covariance.rs` | Re-exports the shared fixed-size covariance types; no duplicate numerical implementation. |
| `diagnostics.rs` | Lifecycle and uncertainty reporting; no separate estimation equations. |

The estimator has no heap dependency. Position and absolute epochs use `f64`;
velocity, rotations, calibration states, local errors, Jacobians and covariance
factors use `f32`. WGS84 coordinate conversion retains double precision; effective
gravity uses single-precision normalized-radius and unit-vector expressions.
`motion()` provides nominal quantities in a fixed local NED reporting frame;
`solution()` additionally transforms the complete covariance on demand. Neither
creates a second persistent navigation state. The default `std` feature selects
the standard target math implementation through `stack-algebra::Float`, including
on NXRS/NuttX. Square roots, norms and trigonometry share this selection with the
algebra dependency. Bare-metal consumers must explicitly select `portable-math`
when disabling `std`; a build with neither feature is rejected. If dependency
feature unification enables both, `std` takes precedence. Bare WebAssembly also
requires `portable-math` to permit its runtime software transcendentals while
retaining standard square-root instructions. This choice selects a math
implementation; available instructions still depend on the target and toolchain.
See [](development/embedded-performance.md).

The [algebra dependency guide](algebra-migration.md) describes typed public
quantities, frame checks, constant-coordinate access and array boundaries.

Configuration is supplied at creation. Continuous intensities, receiver
covariance, installed geometry, initial uncertainty, considered parameters,
pseudo cadence and motion applicability have explicit owners. The default IMU
white and gyro-drift intensities are a baseline supported by the committed
automotive recordings; receiver, installation and constraint models still
require deployment-specific characterization. See
[](development/recorded-noise-profile.md). There are no
hidden per-observation tuning multipliers or repeated input smoothing inside the core.

(target-navigation-filter-formulation)=
## Navigation filter formulation

{download}`Mathematical formulation PDF <navigation-filter-formulation.pdf>` ·
{download}`LaTeX source <navigation-filter-formulation.tex>`

The paper is the self-contained mathematical specification. It defines the
state, notation, mechanization, prediction and observation Jacobians, timing,
noise semantics and observability limits. The
[navigation implementation reference](algorithms/navigation-filter.md) connects
those equations to the production modules and their numerical realization.

The nominal state contains ECEF IMU position and velocity, sensor-to-ECEF
attitude, additive accelerometer and gyro corrections, sensor-to-car mounting,
GNSS/IMU time offset, antenna height and rear-axle distance. Two unit quaternions
require 23 stored scalars; uncertainty has 21 local coordinates.

The implementation follows the paper's baseline random-walk correction model.
Rigid mounting and installed lengths are uncertain constants with zero process
noise. Scale factors and persistent constraint-discrepancy states are omitted.
The paper's conditional Gauss–Markov alternative remains a separately specified
model extension; selecting a correlation time does not silently activate it.

## Physical interval processing

One nonoverlapping IMU interval contributes one measured mean. Prediction and
all observations using that input share its six noise coordinates. The runtime
retains raw-rate RK2 prediction and accumulates each eligible constraint's
integral and complete Jacobians. `FilterConfig::pseudo_measurement_stride` is a
positive interval count: the default 10 gives approximately 10 Hz corrections
from 100 Hz IMU input; 1 selects correction on every raw interval. The same
physical intensities apply at either cadence.
At a correction, the common factor includes correlated receiver
position/velocity, accumulated constraint errors and bias/clock drift.

The full prior is transported separately from a packed process-noise factor
with four pending integral coordinates and 16 driven navigation coordinates.
The integrals are temporary observation quantities, not new physical states.
GNSS conditions their joint mean and covariance when it arrives within a
pseudo window. Current covariance reporting combines both factors at the
reported epoch; it does not expose an older block-start covariance.

Receiver velocity may be three-dimensional, horizontal only, or unavailable.
The selected rows of the physical antenna model and every shared factor are
projected together. Missing velocity components contribute no likelihood.
The geodetic facade accepts an optional full NED velocity covariance; the core
also preserves supplied position/velocity cross-covariance in the selected
observation coordinates.

Every estimated coordinate uses the full accepted joint gain. Gyro-turn has
direct mounting-tilt sensitivity in an ideal vertical-axis turn, while its full
physical Jacobian and state cross-covariances can update other estimated
coordinates. Coarse alignment is lifecycle metadata and does not change the
gain. An explicit considered-parameter policy may hold selected means fixed;
the covariance uses the gain actually applied and retains their uncertainty.

Process covariance uses $P=UDU^T$. After physical-block editing, accepted
observations are orthogonalized and conditioned one scalar innovation at a time.
Every row retains the common noise columns, including process/observation and
receiver position/velocity correlation. The rotation reset acts on the resulting
error factor before one final reverse modified Gram–Schmidt factorization with
reorthogonalization. The streaming path does not construct an unused full gain
or refactor the covariance a second time. It does not form a dense posterior by
subtracting nearly equal covariance matrices, clip eigenvalues, or add arbitrary
diagonal loading.

## Timing and bounded resources

The core accepts GNSS at the physical epoch $t_g-\hat\tau$ within a supplied
unconsumed IMU aperture. The streaming facade buffers a fixed number of raw
intervals and receiver fixes to accommodate configured delivery latency. The
reported solution epoch identifies the lag explicitly.

This is bounded acquisition-time processing. It does not provide arbitrary
out-of-sequence replay. Too-late input, capacity exhaustion, multiple fixes in
one aperture and unsupported gaps are explicit outcomes. A delay correction
that would change the current aperture association causes the receiver block
to be omitted and the same prior recomputed without it. No observation is
silently moved to packet arrival time or conditioned twice.

See [](runtime-state-and-persistence.md) for the streaming contract and
[](api-and-conventions.md) for typed inputs and errors.

## Host and tool boundaries

| Component | Owns | Does not own |
| --- | --- | --- |
| `sensor_fusion` | Navigation state, initialization, timing policy, measurement models, covariance and health. | Device drivers, network transport or UI state. |
| `fusion_tools` | CSV parsing, replay event order, synthetic trajectories, reference comparisons and trace construction. | A second navigation implementation. |
| `web/` | Browser hosting, worker transport and dataset selection. | Navigation mathematics. |
| `mobile/ios/` | Core Motion/Core Location collection, C ABI adaptation, recording and presentation. | A Swift navigation estimator. |
| `road_events` | Streaming event detection from vehicle-motion quantities. | Navigation state correction. |
| `tools/navigation_validation/` | Independent SymPy equations, theoretical comparisons and reference fixtures. | Runtime code generation or production dependencies. |

The same Rust navigation implementation is linked by native tools, the browser
and mobile wrappers. Reference data and diagnostic tools must preserve the
sensor-to-car convention when converting older dataset formats.

## Qualification boundary

Symbolic and synthetic tests establish agreement with the equations and their
stated assumptions. They do not establish physical sensor noise, slip/bank
applicability, global orientation convergence or target timing. See
[](testing.md) and [](development/embedded-performance.md).

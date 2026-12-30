# Architecture

IMU/GNSS Fusion turns timestamped inertial and satellite measurements into one
vehicle navigation estimate. The same Rust estimator runs beneath native replay,
the browser demo and the iOS wrapper. Sensor collection, file formats and screen
layout sit outside the estimator, so an application can change how it obtains or
displays data without changing the navigation equations.

This page explains those boundaries and follows one measurement interval through
the implementation. Read [frames and notation](algorithms/frames.md) first if the
sensor, car and Earth frames are unfamiliar. The [codebase guide](codebase-guide.md)
maps each step to its source files.

## Runtime ownership

```{figure} _static/diagrams/overall-runtime-architecture.svg
:target: _static/diagrams/overall-runtime-architecture.svg
:alt: Replay and live sensor adapters feed SensorFusion, which schedules one NavigationFilter. Its outputs serve applications and optional road-event detection. Shared algebra provides numerical operations.
:class: framed

Applications own acquisition and presentation. The navigation crate owns the
state, timing rules and physical measurement models.
```

There are two supported entry points:

| Entry point | What the caller supplies | What it owns |
| --- | --- | --- |
| `SensorFusion` | Timestamped `ImuSample` and geodetic `GnssSample` records; one construction `Config`. | Bounded input queues, automatic startup or a supplied prior, physical-time association, local reporting and health. |
| `NavigationFilter` | A validated `NominalState`, joint `Udu<21>` prior, exact starting epoch, contiguous `ImuInterval` values and their `Observations`. | Prediction, physical observation models, statistical editing, joint correction and atomic commits. |

Use `SensorFusion` when integrating ordinary sensor streams. Use
`NavigationFilter` when the application already controls initialization and
association of each observation with an unconsumed IMU interval. Both entry
points use the same core. Direct callers also own lifecycle reporting: calling
`set_phase()` changes the phase label without changing a gain or covariance.

The `sensor_fusion` crate has fixed storage and no allocator dependency. Its
construction configuration remains immutable. The top-level configuration has
five owners: `filter` for physical noise, models and constraint cadence,
`initialization` for the starting distribution, `timing` for buffering,
`constraints` for applicability, and `health` for output usability. See [API and conventions](api-and-conventions.md)
for input units and configuration contracts.

## One state and its views

The persistent core state is expressed in the Earth-centered, Earth-fixed frame
($e$). It describes the **IMU origin**: position, velocity and sensor attitude,
plus additive IMU corrections, sensor-to-car mounting, GNSS time offset, antenna
height and rear-axle distance. Two unit quaternions bring the stored nominal
representation to 23 scalars. Their local rotation errors have three coordinates
each, so the navigation covariance has 21 rows and columns. The optional
[compact considered turn-axis model](algorithms/navigation-filter.md#considered-turn-axis-correlation)
adds two cross-covariance columns with fixed-mean disturbances.

The code's `q_es` represents the paper's computed sensor attitude
$\mathbf C_{\tilde e s}$, and `q_cs` represents the computed mounting
$\mathbf C_{\tilde c s}$. Car attitude is derived by composing sensor attitude
with inverse mounting. The core retains all sensor/mount cross-covariances;
these matter when deriving car-attitude uncertainty.

`SensorFusion` exposes two on-demand views in the fixed initial north-east-down
frame ($n$):

| Query | Result | Intended use |
| --- | --- | --- |
| `motion()` | `Option<NavigationMotion>`: epoch, nominal position, velocity, car attitude, mounting and IMU corrections. | Frequent motion consumers that do not need a full covariance. |
| `solution()` | `Option<NavigationSolution>`: the same quantities plus the transformed 21-by-21 covariance. | Uncertainty plots, detailed inspection and consumers that use cross-covariances. |

Both return `None` before a state exists. These are projections of the same ECEF
state. `navigation_snapshot()` additionally exposes the native nominal state
(including residual timing and geometry) and core covariance at the same epoch. The reporting anchor stays fixed
after initialization; an application
that needs latitude/longitude can query `position_lla_f64()` instead of treating
the reporting frame as a moving local tangent plane.

## Physical interval processing

An *aperture* is the physical time interval represented by one IMU mean. For an
interval $[t_k,t_{k+1}]$, the core uses that same measured mean in both stages of
Heun's second-order Runge–Kutta prediction. Any measurement that uses its gyro
also shares the associated sample-noise coordinates.

```{figure} _static/diagrams/interval-conditioning.svg
:target: _static/diagrams/interval-conditioning.svg
:alt: One IMU mean and the prior produce a predicted trajectory and common noise factors. Available physical observation blocks are gated and scalar conditioned, followed by one rotation reset and state/covariance commit.
:class: framed

Blocks determine which physical measurements are accepted. Scalar innovations
perform the numerical conditioning; every block keeps the same noise columns.
```

A successful `NavigationFilter::step()` performs this sequence:

1. **Validate the interval and observation epoch.** The interval must start at
   the current core epoch. A GNSS fix must lie inside it at its reported
   acquisition timestamp.
2. **Predict the nominal trajectory and uncertainty.** `Prediction` computes the
   endpoint and the trajectory within the interval, with analytic derivatives
   of the implemented integration map.
3. **Build the common noise factors.** The prior, the six IMU sample-noise
   coordinates and the continuous correction/clock drives feed the predicted
   error factor. Observation factors refer to those same source columns.
4. **Evaluate and gate the participating physical blocks.** GNSS position and
   available velocity are evaluated in their own aperture. Rear-axle velocity
   and gyro-turn are evaluated only when eligible and due under the constraint
   schedule. Each block has its own residual, covariance and statistical gate.
   An inapplicable, unscheduled or rejected block contributes no correction.
5. **Condition accepted rows one at a time.** Earlier scalar innovation
   directions remain available when processing later correlated rows. One
   accumulated 21-coordinate correction contains their combined contribution.
6. **Reset error coordinates and commit.** The symmetric posterior covariance
   and any considered turn-axis cross-covariance are transformed by the two
   rotation-error reset blocks. The correction is injected into the predicted
   nominal state. The persistent state, covariance, epoch and schedule change
   only after the full calculation succeeds.

Nominal prediction processes every IMU interval. Covariance propagation can be
batched across up to five prediction-only intervals by default, flushing before
aiding. `FilterConfig.pseudo_measurement_stride`
schedules vehicle constraints every ten successfully consumed intervals by
default. Between those opportunities, the core tracks eligible duration for
each constraint family without evaluating its residual or Jacobian. GNSS remains
associated with its own physical epoch and does not wait for this schedule.

A scheduled constraint uses the selected interval's integrated model. Its
independent error covariance reflects the accumulated eligible duration; the
shared IMU and other common noise sources retain their physical-interval
meaning. This sparse representative model does not average the skipped
residuals. See [constraint cadence](runtime-state-and-persistence.md#constraint-cadence)
for the lifecycle rules and the [navigation formulation](algorithms/navigation-filter.md)
for its approximation and noise scaling.

### Why the noise columns are shared

The same gyro reading can affect the predicted attitude, antenna lever velocity,
rear-axle velocity and turn constraint. Its uncertainty therefore appears in
several places in the calculation. Keeping one set of columns makes that
relationship explicit.

Using the mathematical reference's notation, the factors give

$$
\mathbf P^- = \mathbf L_e\mathbf L_e^{\mathsf T},\qquad
\mathbf C_{ey} = \mathbf L_e\mathbf L_y^{\mathsf T},\qquad
\mathbf S = \mathbf L_y\mathbf L_y^{\mathsf T}.
$$

Here $\mathbf L_e$ maps the common independent noise sources to the predicted
state error, and $\mathbf L_y$ maps them to observation residuals. The same column
in both factors represents the same source. This also preserves receiver
position/velocity correlation and indirect corrections through the prior. The
runtime forms these moments using the dense symmetric prior and shared noise
columns, without refactorizing a UDU covariance each update. When configured,
the compact considered turn-axis contribution augments the joint moments and
retains its two cross-covariance columns.

The runtime builds one physical block at a time, with at most three raw rows.
That bound is a **block size**, not a total observation limit. Source-factor
capacity is a separate dimension: the temporary workspace reserves up to 45
source columns without GNSS and 65 with GNSS. These columns are uncertainty
sources for the current interval, not additional estimated states. See
[algebra and typed quantities](algebra-migration.md) for storage and conditioning
details.

### Timing association and errors

The reported GNSS timestamp determines association with an IMU interval. The
clock-offset state contributes to the antenna measurement mean and Jacobian.
An observation whose timestamp precedes the retained interval is rejected at
admission.

A statistical rejection can still leave prediction and other measurements
usable. A numerical or model failure aborts the core step. The streaming wrapper
also distinguishes recoverable packet admission errors from a stopped processing
stream; see [timing and lifecycle](runtime-state-and-persistence.md).

## Numerical and model responsibilities

| Area | Responsibility |
| --- | --- |
| `navigation/state.rs` | Nominal state, local error order, additive corrections, left rotation injection and reset. |
| `navigation/prediction.rs` | ECEF dynamics, Heun integration, compact analytic Jacobian blocks and within-interval evaluation. |
| `navigation/measurement/` | Antenna position/velocity, rear-axle velocity, gyro-turn and startup gravity predictions and Jacobians. |
| `navigation/filter.rs` | Physical epochs, constraint schedule, prediction batching and atomic commit. |
| `navigation/filter/conditioning.rs`, `navigation/filter/sources.rs` | Covariance forecasting, physical observation blocks and shared aperture noise sources. |
| `navigation/dense.rs` | Dense covariance propagation, physical-block gates, scalar conditioning, considered-parameter gains and rotation reset. |
| `navigation/schmidt_turn.rs`, `navigation/turn_axis_aperture.rs` | Optional rank-two cross-covariance and correlated aperture moments. |
| `navigation/estimation.rs` | General joint-factor inspection and conditioning helpers, diagnostics. |
| `mount_alignment.rs`, `fusion.rs` | Coarse mount acquisition and the shared GNSS seed. |
| `navigation/initialization.rs` | Gravity refinement of a caller-owned prior. |
| `navigation/geodetic.rs` | Application frame names, WGS84 conversions and re-exported algebra types. |
| `stack-algebra` | Fixed matrices and vectors, frame-aware rotations, numerical factorization and scalar covariance operations. |

Position, absolute epochs and WGS84 coordinate conversion use `f64` to resolve
small increments at large absolute scales. Local errors, velocity, rotations,
Jacobians and covariance arithmetic use `f32` to reduce numerical kernel cost
on embedded targets with native single-precision arithmetic. Precision choices
require numerical accuracy and covariance validity across the supported state
and noise range, as well as target latency measurements. Compact prediction
stores the structurally nonzero blocks of the integration derivative while
retaining every prior correlation. Full transition and input matrices can
still be materialized for inspection.

Navigation calls primitive floating-point methods directly. Standard builds use
the target math path; builds without `std` import the shared `stack_algebra::Float`
trait for the portable operations. The default `std` feature and explicit
`portable-math` option select the math implementation together with the library.
A build with neither is rejected.
This selection controls available software; the target and toolchain determine
which operations become hardware instructions. See [math selection](algebra-migration.md#math-implementation)
and [embedded qualification guide](development/embedded-performance.md) for the
configuration and evidence limits.

(target-navigation-filter-formulation)=
## Navigation filter formulation

{download}`Mathematical formulation PDF <navigation-filter-formulation.pdf>` ·
{download}`LaTeX source <navigation-filter-formulation.tex>`

The paper defines the selected state, signs, mechanization, observation models,
timing and noise semantics. The site explains those equations in
[frames](algorithms/frames.md), [prediction and correction](algorithms/navigation-filter.md),
[startup](algorithms/initialization.md) and [observability](algorithms/observability.md),
so a reader can follow the implementation without another repository.

The implemented bias-correction model is a random walk. Rigid mounting and
installed lengths are uncertain constants with zero process noise. Scale
factors and evolving constraint-error means are not part of the navigation
state. The optional considered turn-axis model has two stationary disturbances
with configurable correlation times. The paper's separate conditional
Gauss–Markov IMU correction model is not implemented.

## Host and tool boundaries

| Component | Owns |
| --- | --- |
| `sensor_fusion` | Navigation state, startup, timing policy, physical observations, covariance and health. |
| `fusion_tools` | CSV parsing, replay order, synthetic trajectories, reference comparisons and recorded traces. |
| `tools/src/visualizer/ui/` and `web/` | Shared Rust presentation, browser hosting, worker transport and dataset selection. |
| `mobile/ios/` | Core Motion/Core Location collection, C ABI adaptation, recording and iOS presentation. |
| `road_events` | Event detection from derived vehicle-motion quantities; it does not feed navigation corrections back into the filter. |
| `tools/navigation_validation/` | Independent equations and reference fixtures used to check production behavior. |

The symbolic model verifies the production model; it is not a code generator in
the runtime build. Replay and UI code consume navigation results and can retain
fewer display samples without changing the estimator's input schedule.

## Qualification boundary

Tests establish agreement with equations, synthetic cases and the committed
reference recordings under stated assumptions. They do not establish physical
sensor noise, road/slip applicability, global orientation convergence or device
execution time. Use [testing](testing.md), the
[recorded noise profile](development/recorded-noise-profile.md) and the
[embedded qualification guide](development/embedded-performance.md) to judge that evidence.

Implementation sources:
[`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs),
[`filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs),
[`dense.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/dense.rs),
[`estimation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/estimation.rs)
and [`prediction.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/prediction.rs).

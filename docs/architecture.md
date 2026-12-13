# Architecture

IMU/GNSS Fusion is a Rust workspace centered on the portable `sensor_fusion`
navigation crate. Host programs such as the visualizer, iOS app, firmware, and
batch tools link that crate and wrap it with platform-specific input and output
code. The `road_events` crate is an optional downstream demonstration consumer
fed by vehicle-motion samples derived from fusion records.

```{figure} _static/diagrams/overall-runtime-architecture.svg
:alt: Architecture diagram for replay, simulation, sensor fusion, and visualization.
:class: framed

Offline and realtime sources are normalized by lightweight host adapters into
the `sensor_fusion` typed-sample boundary. Fusion records are the primary
host-facing output. Optional road-event detectors can consume derived
vehicle-motion records, but they are not part of the navigation filter.
```

## Crates

| Path | Role |
| --- | --- |
| `sensor_fusion/` | `#![no_std]` library crate exposing the public EKF facade, alignment, generated model wrappers, and state helpers. |
| `road_events/` | `#![no_std]` streaming road-event detectors and trip statistics shared by simulator/web/iOS integration. |
| `tools/` | Replay/evaluation crate with synthetic data generation, diagnostics, and the egui visualizer. |
| `web/` | Static host for the wasm visualizer and hosted datasets. |
| `mobile/ios/` | iOS sensor collection, replay/export tooling, SwiftUI app, and Rust FFI integration. |

`sensor_fusion` is the reusable navigation runtime. `road_events` is a reusable
detector crate used by the visualizer and app as a downstream demonstration of
fusion-derived vehicle-motion outputs. `fusion_tools` owns dataset parsing,
replay ordering, visualizer trace construction, and diagnostic tools. `web/` is
not a Rust crate; it is the static browser host for the wasm build produced by
`fusion_tools`.

## Host Boundary

Data enters the system in two modes:

- Offline sources: hosted `web/datasets`, drag-and-drop generic CSV packages,
  synthetic scenarios, and iOS `.motionfusion` exports.
- Realtime streams: timestamped IMU samples, GNSS fixes, and optional vehicle
  speed observations from a platform host.

`sensor_fusion` does not depend on file formats, browser APIs, iOS APIs,
sockets, threads, clocks, or embedded HALs. Host wrappers convert
source-specific data into typed fusion samples:

| Component | Input contract | Host-wrapper responsibility |
| --- | --- | --- |
| `sensor_fusion` | `ImuSample`, `GnssSample`, optional `VehicleSpeed` | preserve sample order, units, accuracy fields, raw sensor-frame IMU data, and GNSS position/velocity semantics. |
| Optional `road_events` branch | speed, vehicle pitch, vehicle-frame acceleration, height, and detector-specific motion samples | construct vehicle-motion samples from fusion records and platform measurements, then feed the streaming detectors. |

`sensor_fusion` returns typed records rather than UI-specific data. The host
then decides whether those records become plots, alerts, telemetry, logs, test
reports, exported traces, or inputs to optional downstream consumers:

| Component | Output contract | Host use |
| --- | --- | --- |
| `sensor_fusion` | update lifecycle state, health, pose, velocity, attitude, mount, covariance, diagnostics | traces and maps, Drive/Review state, firmware telemetry, batch summaries. |
| Optional `road_events` branch | bump/shock/roughness events, harsh accel/brake/cornering events, hills, reverse intervals, trip statistics | demonstrative event tabs, mobile alerts, device logs, trip summaries. |

The firmware case follows the same pattern as the other hosts: firmware contains
the linked runtime crates and wraps them with device drivers, clocks, scheduling,
storage, and telemetry. It is not a downstream consumer of a separate runtime
service.

## Sensor Fusion Flow

Inside `sensor_fusion`, raw IMU and GNSS updates pass through the public facade:

```text
IMU/GNSS samples
  -> SensorFusion
  -> Align tilt initialization when automatic mount mode is enabled
  -> EKF initialization after mount and GNSS readiness
  -> EKF prediction/update loop
  -> public Update lifecycle state, health, and state accessors
```

The facade owns:

- mount mode selection,
- alignment tilt initialization,
- WGS84/local anchoring,
- sample dispatch,
- NHC scheduling,
- GNSS update staging,
- reanchoring,
- vehicle-speed updates,
- public accessors and diagnostics.

### Alignment Boundary

The facade forms an IMU mean for each GNSS interval and passes that mean,
the two GNSS velocities, their reported uncertainties, and the interval
duration to the standalone aligner. The aligner owns the observation models,
covariance, and coarse-readiness decision.

Automatic alignment has three observation responsibilities:

1. The first contiguous one-second mean of raw specific force seeds a
   vehicle-down hypothesis once, with a broad tilt prior.
2. Planar turn-gyro NHC is the only later tilt observation.
3. IMU/GNSS horizontal acceleration supplies a scalar yaw observation.

There is no continuous gravity-vector filter in coarse alignment.
Yaw confidence follows propagated sensor and tilt uncertainty.
The three-state covariance retains tilt/yaw correlations, while constrained
measurement gains keep acceleration updates in yaw and gyro updates in tilt.
The turn constraint concerns angular rate; runtime EKF NHC concerns velocity.
Align and the EKF use the same left car-frame mounting errors, so the
coarse covariance transfers directly. Sensor attitude initializes as
$q_{ns}=q_{nc}*q_{cs}$ with the resulting attitude/mount cross-covariance.

Initialization uses elapsed time and trapezoidal integration rather than a
sample-count or stationarity gate. Invalid or discontinuous input restarts
the one-second interval. Runtime zero-velocity detection has its own policy
and does not qualify the alignment seed.

`Align` owns its private state and derives readiness from current covariance
and observation history. Its read-only accessors expose the coarse estimate
and diagnostics. `SensorFusion::mount_q_cs()` and `Update::mount_q_cs` report
the active mount: the available initialization estimate before EKF startup,
then the EKF's evolving mount. This keeps coarse diagnostics distinct from
runtime navigation state.

Host adapters preserve raw input samples. Replay and visualizer tuning
expose estimator configuration; they do not introduce a second IMU
filtering or decimation path.

### Runtime Continuity

The facade also owns runtime continuity policy. Keeping the same `SensorFusion`
object preserves navigation state, covariance, mount, biases, and diagnostics
across normal stream pauses. The next IMU timestamp classifies the gap as short,
medium, or long sleep; long or unsafe gaps wait for GNSS reseed while retaining
calibration priors. See [](runtime-state-and-persistence.md) for the public
contract.

(target-navigation-filter-formulation)=
## Target Navigation Filter Formulation

The [current runtime EKF reference](algorithms/ekf.md) describes the existing
implementation. The following target design specifies the replacement filter;
it does not describe functionality already present in the runtime.

{download}`Navigation filter formulation (complete LaTeX paper) <navigation-filter-formulation.tex>`

The paper is the mathematical specification for the replacement. It defines the
state, continuous error dynamics, discrete prediction, measurement equations,
complete prediction and observation Jacobians, joint covariance, correction
permissions, initialization, timing, and noise semantics in one notation.

### State and conventions

The navigation origin is the IMU. Position, velocity and sensor attitude are
propagated in ECEF; car attitude is derived from sensor attitude and the
sensor-to-car mounting rotation. The formulation uses the $i,e,n,s,c$ frames
(inertial, ECEF, local NED, sensor, car), with the car axes forward-right-down.
A rotation $\mathbf C_{ab}$ maps coordinates from frame $b$ to frame $a$.
Additive errors are true minus estimated, and both attitude errors are left
multiplicative in their destination frames. IMU bias-correction states are
added to the fixed-calibrated sensor readings.

| Error coordinates (one-based) | Quantity | Dimension |
| --- | --- | ---: |
| 1–3 | ECEF IMU position | 3 |
| 4–6 | ECEF IMU velocity | 3 |
| 7–9 | Sensor attitude error in ECEF | 3 |
| 10–12 | Accelerometer correction | 3 |
| 13–15 | Gyro correction | 3 |
| 16–18 | Sensor-to-car mounting error in car axes | 3 |
| 19 | GNSS/IMU time offset | 1 |
| 20 | Antenna height above the IMU | 1 |
| 21 | Rearward distance from IMU to rear axle | 1 |
| | Total | **21** |

The nominal state has 23 scalars because each of the two rotations uses a unit
quaternion. IMU scale factors and persistent constraint-discrepancy states are
not estimated in this design. The rigid mounting and both installed lengths are
unknown constants with prior uncertainty and zero process noise. Bias
corrections and time offset use characterized random-walk drives in the
baseline; their predicted means remain constant. Initial correction uncertainty
and subsequent drift are represented by the same states.

### Prediction and measurement models

Prediction uses Heun RK2 with one physical interval-mean IMU measurement held
through both stages. The same gravity, Earth rotation, compensated inputs and
quaternion normalization enter the nominal propagation and its derivatives.

GNSS position and velocity refer to the antenna, not the IMU. The antenna
lever has estimated upward component $h_A$; the rear-axle lever has estimated
rearward component $\ell_R$. Remaining installation components are known
fixed geometry; in particular, the IMU-to-axle vertical offset is not
implicitly zero. The nominal lever vectors in car coordinates are

```{math}
\mathbf r_A^c=\mathbf r_{A0}^c-\hat h_A\mathbf e_3,\qquad
\mathbf r_R^c=\mathbf r_{R0}^c-\hat\ell_R\mathbf e_1.
```

The predicted antenna position includes the rotated antenna lever, and its
velocity includes the rotational lever velocity. Velocity NHC constrains the
lateral and vertical velocity of the rear-axle point, including its rotational
lever velocity. GNSS observations use the physical acquisition epoch
$t_m=t_g-\hat\tau$, distinct from packet arrival time.

The gyro-turn constraint observes the transverse components of the
Earth-relative car angular rate. It does not assume zero vehicle roll.
A turn observation may correct only the two mounting-tilt tangent
coordinates, not mounting twist, sensor attitude, biases, position, velocity,
timing or either lever length. After the initial gravity-based prior,
only qualified gyro-turn observations may refine mounting tilt during
coarse alignment. Navigation retains the same state and covariance and may
use ordinary observations for mounting tilt as well.

The turn model is valid only under its stated transverse body-rate
assumptions. Banked turns, sideslip and suspension motion may violate the
constraint models. Straight driving does not identify the rear-axle distance
through NHC, and planar yaw turns alone do not identify a vertical antenna
lever. The corresponding uncertainty must be retained.

### Estimation and noise

Prediction and the observations that reuse its IMU sample are jointly
linearized. Shared gyro noise in prediction, antenna velocity, rear-axle NHC
and gyro-turn is represented by common covariance factors, not by independent
copies of the same sensor noise. Restricted measurement gains use the allowed
residual subset for each state group, and the covariance is calculated from
the actual restricted gain before the rotation-error reset. Nuisance
uncertainty and cross-covariances are preserved.

Noise parameters are physical intensities or per-fix covariances. For a
white constraint intensity, the covariance of an integral scales with its
duration and that of an interval average inversely with duration. GNSS
covariance is the covariance of a receiver solution, not divided by the
inter-fix period. These relations assume the stated noise model: processing
the same sample again cannot add independent information, and rate scaling
does not make persistent constraint violations white. Numeric tuning and
observability qualification require representative measurements.

The paper maps fitted Allan white-noise and bias random-walk coefficients to
the corresponding continuous intensities, with explicit units, spectral
conventions and sampling assumptions. Bias instability and startup uncertainty
are separate quantities; per-axis Allan curves do not determine cross-source
correlations. Characterization describes the calibrated input stream and its
supported operating range. Clock, receiver and physical constraint errors
require their own characterization.

A conditional Gauss–Markov alternative specifies the connected bias dynamics,
Heun derivatives, latent covariance and GNSS timing changes for a characterized
mean-reverting residual. It retains 21 error coordinates when replacing the
existing bias dynamics. Adding a separate persistent correction plus a second
six-axis bias process would require 27 coordinates and independent justification.
The held interval-noise covariance is an aperture-dependent approximation to
continuous white-noise propagation, with its limitation stated in the paper.

### Target module ownership

The replacement should follow the mathematical separation, without moving
navigation logic into host adapters or duplicating it across the facade and
the filter:

| Responsibility | Target boundary |
| --- | --- |
| Configuration | One validated hierarchical configuration, supplied at construction; no hidden per-measurement tuning defaults or covariance scaling. |
| State | State/error ordering, frame conventions, corrections and rotation reset. |
| Prediction | ECEF mechanization, RK2, transition and input-noise Jacobians, process covariance. |
| Measurement | Separate GNSS position, GNSS velocity, rear-axle velocity NHC and gyro-turn models, each owning its prediction, Jacobians and observation noise. |
| Estimation | Common joint covariance, statistical editing, constrained gains and correction covariance. |
| Alignment and timing | Initialization prior, coarse correction permissions and physical observation epochs; reuse the same filter equations. |
| Facade | Lifecycle and typed input/output dispatch, not an alternative estimator. |

The detailed equations remain in the formulation paper rather than being
duplicated across architecture and runtime reference pages. The current
runtime sections below remain descriptive until the replacement is implemented.

## Frames

- `i`: quasi-inertial frame.
- `e`: ECEF, used by WGS84 conversion and global position calculations.
- `n`: the current local NED navigation frame.
- `s`: IMU sensor axes.
- `c`: forward-right-down car axes.

The public mount is sensor-to-car $q_{cs}$. Raw IMU samples remain in sensor
axes and propagate stored sensor attitude $q_{ns}$ directly. Car attitude is
derived as $q_{nc}=q_{ns}*q_{cs}^{-1}$.

The frame symbols, quaternion direction and composition, added sensor
correction offsets, and destination-frame left rotation errors follow
Open Aided Navigation throughout the runtime. See [](algorithms/frames.md).

## Replay Data Flow

Generic replay data enters as:

```text
imu.csv
gnss.csv
reference_position.csv   # optional
reference_attitude.csv   # optional
reference_mount.csv      # optional
reference_motion.csv     # optional
```

`fusion_tools::datasets` parses the hardware-agnostic CSVs. `fusion_tools::eval::replay` merges
IMU and GNSS events by timestamp. The visualizer pipeline feeds the public
`SensorFusion` API, optionally constructs vehicle-motion samples consumed by
`road_events`, and uses optional references for plots, maps, summaries, and
manual mount seeding.

Generic dataset packaging is hardware-agnostic. The repository also includes an
iOS `.motionfusion` exporter and packaging wrapper for the bundled iOS app.

## Visualizer Flow

Native visualizer:

```text
CLI args
  -> load generic replay or synthesize scenario
  -> build replay job
  -> run SensorFusion
  -> build traces, maps, summaries, inspector data
  -> egui UI
```

Browser visualizer:

```text
static web shell
  -> load hosted manifest or dropped CSV files
  -> worker replay job
  -> compressed response payload
  -> egui UI
```

The UI owns presentation state only. Runtime estimator behavior remains in the
linked `sensor_fusion` crate; optional road-event detector behavior remains in
the linked `road_events` crate; replay, trace construction, hosted-dataset
loading, and map/event overlay construction remain in `fusion_tools` and `web/`.

## Mobile Flow

The iOS app streams Core Motion and Core Location data through the Rust FFI
wrapper. Swift owns platform concerns such as permissions, background execution,
recording, playback, MapKit presentation, settings, and alerts. The Rust FFI
wrapper owns the `SensorFusion` object and optional `road_events` detectors,
exposes typed C ABI records, and keeps estimator logic on the Rust side.

Stopping and starting app streaming should not require Swift to reinterpret EKF
continuity. The runtime health state and persistence policy remain inside
`sensor_fusion`; Swift consumes the resulting state and diagnostics.

## Diagnostics

Common diagnostic tools:

| Tool | Purpose |
| --- | --- |
| `visualizer` | Interactive replay inspection. |
| `diag_mount_observability` | Synthetic EKF mounting-seed sensitivity experiment. |
| `synthetic_bad_basin_sweep` | Synthetic early-convergence stress sweep. |
| `export_synthetic_replay_generic` | Synthetic replay export to the generic CSV schema. |

## Ownership Rules

- `sensor_fusion` owns estimator behavior and public runtime contracts.
- `road_events` owns event-detector behavior and trip-summary contracts.
- `fusion_tools::datasets` owns source data parsing, not estimator formulation.
- `fusion_tools::eval::replay` owns event ordering, not update behavior.
- `fusion_tools::visualizer::pipeline` owns trace construction, road-event sample construction, and reference overlays.
- `web/` owns static hosting and browser loading behavior.
- `scripts/` own packaging and validation automation.
- `mobile/ios/` owns mobile collection, permissions, UI, recording/playback, and FFI integration, not estimator or detector behavior.

Developer-only workflows such as generated EKF code regeneration, Pages
artifact assembly, and hosted dataset validation live under the Developer
Reference section.

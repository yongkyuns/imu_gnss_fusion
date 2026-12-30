# Codebase guide

Start with the behavior you want to understand, then follow its owner below.
The core navigation implementation lives in `sensor_fusion/src/navigation/`.
The streaming wrapper, replay tools and UI adapt inputs and outputs around it.
The [architecture](architecture.md) explains those boundaries; this page gives a
reading path through the code.

## Follow one streaming update

Read these files in order to connect an incoming sample with the result shown in
the demo:

1. [`fusion_types.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion_types.rs)
   defines `ImuSample`, `GnssSample`, `Config`, `Update` and the reporting types.
   Begin here for units, timestamps, optional velocity and mounting direction.
2. [`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs)
   implements `SensorFusion`. `process_imu()` and `process_gnss()` validate and
   queue samples; `drain()` associates receiver fixes with completed IMU
   intervals. Automatic startup installs a local prior before normal draining.
3. [`navigation/filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs)
   implements `NavigationFilter::step()`. It validates a contiguous interval,
   schedules eligible constraints, chooses the prediction or aided path, and
   commits a successful interval. GNSS retains its own acquisition epoch.
4. [`navigation/prediction.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/prediction.rs)
   implements `Prediction::new()` and `mechanize()` for the normalized Heun
   step. `transition()` and `input_jacobian()` expose its error-state
   derivatives. `dense()` evaluates the trajectory inside the interval.
5. [`navigation/measurement/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/sensor_fusion/src/navigation/measurement)
   defines the instantaneous physical models and their Jacobians.
   `Prediction::integrated_constraints_selected()` and
   `Prediction::transport_gnss()` transport these models to the jointly
   conditioned interval.
6. [`navigation/filter/conditioning.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter/conditioning.rs)
   coordinates covariance forecasting, builds participating observation blocks
   with the shared source layout in `filter/sources.rs`, and invokes the
   numerical conditioner.
7. [`navigation/dense.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/dense.rs)
   implements `DenseConditioner::update()` for physical-block gates and
   `finish()` for the joint scalar covariance correction and rotation reset.
   `write_forecast()` handles covariance-only propagation.
8. Return to `filter.rs` for injection and commit, and to `fusion.rs` for
   `motion()`, `solution()` and `health()`. These queries derive presentation
   quantities and usability from the retained core state.

The GNSS callback queues a fix after initialization; a later IMU call or
`end_trip()` drains eligible intervals. One public call can therefore process
several intervals. Use the reported output epoch when matching results to a
recording. The full contract is in [timing and lifecycle](runtime-state-and-persistence.md).

## Navigation runtime

All paths in this table are under `sensor_fusion/src/`.

| Question | Read | Main types or operations |
| --- | --- | --- |
| What is estimated, and how is a correction applied? | [`navigation/state.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/state.rs) | `NominalState`, `ErrorIndex`, `inject()`, `reset_jacobian()`. |
| How do samples propagate the state? | [`navigation/prediction.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/prediction.rs) | `ImuInput`, `Prediction`, `DensePrediction`, analytic Heun derivatives. |
| When are vehicle constraints evaluated? | [`navigation/filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs) | The consumed-interval schedule, separate eligible durations and independent constraint-noise scaling. |
| How are observation and process noise combined? | [`navigation/filter/conditioning.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter/conditioning.rs), [`navigation/filter/sources.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter/sources.rs) | Batch forecast, physical block construction, shared aperture sources and latent quadrature. |
| What does an observation predict? | [`navigation/measurement/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/sensor_fusion/src/navigation/measurement) | `Model<M>`, `Geometry`, separate GNSS, rear-axle, gyro-turn and gravity modules. |
| Where are noise units, gates, cadence and estimated/considered choices defined? | [`navigation/config.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/config.rs) | `SpectralDensity`, `MeasurementCovariance`, `NoiseModel`, `InnovationGates`, `CalibrationPolicy`, `FilterConfig.pseudo_measurement_stride`. |
| Where are gravity orientation and prior refinement defined? | [`navigation/initialization.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/initialization.rs) | `gravity_alignment()`, `GravityObservation`, `refine_gravity_prior_with_policy()`. |
| How is an automatic starting orientation found? | [`mount_alignment.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/mount_alignment.rs) | Stationary averages and matched motion determine an unknown mount. |
| Where are Earth coordinates and application frame names defined? | [`navigation/geodetic.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/geodetic.rs) | `Ecef`, `Ned`, `Sensor`, `Car` and WGS84 conversion. |
| Where does the numerical covariance implementation live? | [`navigation/dense.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/dense.rs) | `DenseCovariance`, shared factor assembly products, block gates, scalar conditioning and reset. |
| Where does temporal gyro-turn correlation live? | [`navigation/schmidt_turn.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/schmidt_turn.rs), [`navigation/turn_axis_aperture.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/turn_axis_aperture.rs) | Optional considered-axis cross-covariance and exact OU aperture moments. |
| Where do the reusable covariance types come from? | [`navigation/covariance.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/covariance.rs) | Re-exports `Factor`, `Udu` and `NumericalError` from `stack-algebra`. |
| Which health fields are public? | [`diagnostics.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/diagnostics.rs) and `fusion.rs` | `FusionState`, `FusionHealth`, reason bits and their calculation. |

`Model<M>` describes a physical observation through its predicted value, state
Jacobian `h` and direct six-column IMU-input Jacobian `d`. In `filter/sources.rs`,
`ApertureSources` and `LatentQuadrature` assemble rows with prior-error
coefficients followed by shared IMU, latent process and independent observation
noise coefficients. `dense.rs` combines those rows with the full prior covariance
to form the joint moments. Its sparse products depend on the structural zeros
defined by `DynamicJacobian` in `prediction.rs`.

[`navigation/estimation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/estimation.rs)
defines the common observation and diagnostic types, and a general factor-based
conditioner used for initialization and independent comparison of the dense
runtime update.

The full state transition and sampled-input Jacobian are available through
`Prediction::transition()` and `input_jacobian()` for inspection. Normal runtime
products use the compact blocks directly. See [algebra and typed quantities](algebra-migration.md)
for frame checking, static access and workspace layout.

## Applications and data

| Area | Source | Responsibility |
| --- | --- | --- |
| Generic recordings | [`tools/src/datasets/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/src/datasets) | Parse the common IMU/GNSS and optional reference schemas. |
| Replay and simulation | [`tools/src/visualizer/pipeline/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/src/visualizer/pipeline) | Build the input event stream, run the shared estimator and collect traces. |
| Synthetic motion | [`tools/src/synthetic/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/src/synthetic) and `tools/motion_profiles/` | Define trajectories and produce truth and measured signals. |
| Evaluation outputs | [`tools/src/eval/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/src/eval) | Replay summaries, trace records and reference comparisons. |
| Shared visualizer | [`tools/src/visualizer/ui/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/src/visualizer/ui) | Map, plots, linked cursor, configuration, inspection and layout preferences. |
| Browser host | [`web/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/web) | WebAssembly entry page, worker messages, hosted datasets and map configuration. |
| iOS | [`mobile/ios/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/mobile/ios) | Sensor collection, C ABI, recording and native UI. |
| Road events | [`road_events/src/`](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/road_events/src) | Streaming detectors that consume vehicle-motion quantities. |

The visualizer's `ui/workspace.rs` arranges the map and plot dock;
`workspace_state.rs` and `preferences.rs` own its layout and stored preferences.
`trace_query.rs` and `inspector.rs` connect the selected time to values shown to
the reader. Those choices affect presentation. Filter configuration changes
require replay to produce a new trajectory, as described in the
[visualizer guide](tools/visualizer.md).

## Independent verification

Use the test that owns the behavior under investigation, then follow the
[testing guide](testing.md) for broader checks.

| Behavior | Source of independent evidence |
| --- | --- |
| Equations and analytic derivatives | [`tools/navigation_validation/model.py`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/tools/navigation_validation/model.py), `verify.py` and `symbolic_reference.csv`. |
| Prediction, observation models and correlated updates | [`sensor_fusion/tests/navigation_theory.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/navigation_theory.rs). |
| Buffered timing, startup, missing velocity and recovery | [`sensor_fusion/tests/streaming_navigation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/streaming_navigation.rs). |
| Constraint cadence, eligible duration, unchanged GNSS timing and failed-step rollback | [`sensor_fusion/tests/pseudo_cadence.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/pseudo_cadence.rs). |
| Reporting covariance and frame transformations | [`sensor_fusion/tests/navigation_output.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/navigation_output.rs). |
| Startup and tracking against recorded reference CSVs | [`tools/tests/navigation_recorded.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/tools/tests/navigation_recorded.rs). |
| Linked cursor, layout and rendered workspace | [`tools/src/visualizer/ui/visual_test.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/tools/src/visualizer/ui/visual_test.rs) and the nearby UI modules. |

The symbolic model is maintained separately from the runtime. A derivative
regression compares against independently derived values, rather than calling
the production function to create its own expected answer. Recorded references
serve a different purpose: they check application behavior on known inputs and
retain the limits of the reference system.

## Make a change in its owning layer

For a new physical measurement, begin with its meaning, frame, epoch and noise
sources in the formulation. Implement its model in `measurement/`, connect its
common-noise columns in `filter/conditioning.rs`, and add the independent model and reference
checks. A direct IMU dependence belongs in `d` and the shared noise factor; it
must remain correlated with prediction.

For a new input format, keep conversion in the adapter and feed the existing
sample types. Convert coordinates, units, covariance and timestamp meaning
together. A UI change belongs in the shared visualizer unless it depends on a
browser-specific capability. Keep navigation policy in the core so native,
WebAssembly and mobile callers agree.

To browse Rust API documentation locally, run from the repository root:

```sh
cargo doc -p sensor_fusion --no-deps --locked --open
```

The generated API pages own exact signatures. This site supplies the physical
meaning, lifecycle rules and reading paths around those signatures.

# Codebase guide

## Navigation runtime

| Behavior | Source |
| --- | --- |
| Streaming API, startup and buffering | `sensor_fusion/src/fusion.rs`, `fusion_types.rs` |
| State ordering and correction/reset | `sensor_fusion/src/navigation/state.rs` |
| Frame-aware algebra, rotations and derivatives | `stack-algebra::robotics` |
| Application frames and WGS84 conversions | `sensor_fusion/src/navigation/geodetic.rs` |
| Heun prediction and analytic derivatives | `sensor_fusion/src/navigation/prediction.rs` |
| Measurement-specific models | `sensor_fusion/src/navigation/measurement/` |
| Stationary prior refinement | `sensor_fusion/src/navigation/initialization.rs` |
| Automatic gravity and motion acquisition | `sensor_fusion/src/navigation/initialization/motion.rs` and its private `geometry` module |
| Joint noise assembly and physical epochs | `sensor_fusion/src/navigation/filter.rs` |
| Innovation editing and conditioning selection | `sensor_fusion/src/navigation/estimation.rs` |
| UDU factors, solves and common-noise conditioning | `stack-algebra::covariance`, re-exported by `navigation/covariance.rs` |
| Physical intensities and immutable profile | `sensor_fusion/src/navigation/config.rs` |
| Health and presentation diagnostics | `sensor_fusion/src/diagnostics.rs` |

Use `SensorFusion` when the application supplies timestamped streams. Use
`NavigationFilter` when the caller already owns a valid initial distribution and
physical-interval association. Neither interface accepts a second estimator in
the host to reinterpret navigation behavior.

See [](algebra-migration.md) for the dependency boundary and public API adapters.

## Independent verification

| Evidence | Source |
| --- | --- |
| Symbolic primitive equations and derivatives | `tools/navigation_validation/model.py` |
| Fixture regeneration and theoretical comparisons | `tools/navigation_validation/verify.py` |
| Checked-in independent numerical reference | `tools/navigation_validation/symbolic_reference.csv` |
| Production model and scenario comparisons | `sensor_fusion/tests/navigation_theory.rs` |
| Streaming API integration checks | `sensor_fusion/tests/` |

The symbolic model verifies the runtime; it does not generate production Rust
fragments. A mathematical change should explain both implementations and the
independent expected behavior. See [](development/symbolic-validation.md).

## Applications and data

| Area | Source and ownership |
| --- | --- |
| Generic data | `tools/src/datasets/`: CSV schema and input parsing. |
| Replay and simulation | `tools/src/visualizer/pipeline/`, `tools/motion_profiles/`: event order, synthetic truth and trace construction. |
| Visualizer | `tools/src/visualizer/ui/`, `web/`: native/browser presentation and worker transport. |
| iOS | `mobile/ios/`: sensor collection, Rust C ABI, recording, replay and UI. |
| Road events | `road_events/src/`: event detection from motion quantities, independent of navigation estimation. |
| Public documentation | `docs/`: Sphinx source and the mathematical paper. |

Changes to sample conventions must update the corresponding adapters and
reference comparisons. Plot visibility and UI state do not alter estimator
state after replay. Generated build output belongs under ignored `target/` or
platform build directories.

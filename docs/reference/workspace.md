# Workspace reference

| Path | Purpose |
| --- | --- |
| `sensor_fusion/` | `no_std` navigation filter, bounded streaming facade and production tests. |
| `road_events/` | `no_std` streaming road-event detectors and trip statistics. |
| `tools/` | Native/browser replay, simulation, reference comparison and visualization. |
| `tools/navigation_validation/` | Independent symbolic equations, theoretical checks and numerical fixtures. |
| `web/` | Static browser host and hosted dataset files. |
| `mobile/ios/` | iOS data collection, Rust FFI, recording and presentation. |
| `scripts/` | Dataset packaging, validation and site assembly. |
| `docs/` | Public Sphinx documentation and mathematical formulation. |

Generated outputs belong under ignored build paths such as `target/`,
`web/pkg/`, `web/docs/` and platform-specific build directories. Normal Rust
builds do not require Python or regenerate mathematical code.

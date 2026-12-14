# Workspace reference

The Cargo workspace contains three crates. Browser hosting, mobile integration,
independent validation, and documentation sit beside those crates.

| Path | Purpose |
| --- | --- |
| `sensor_fusion/` | Allocation-free navigation filter, bounded `SensorFusion` streaming API, and production tests. It supports explicit `std` and portable `no_std` math builds. |
| `road_events/` | `no_std` streaming road-event detectors and trip statistics. |
| `tools/` | `fusion_tools`: native/browser replay, simulation, reference comparisons, and visualization. |
| `tools/navigation_validation/` | Independent symbolic equations, theoretical checks, and committed numerical fixtures. |
| `tools/motion_profiles/` | Controlled `.scenario` motion descriptions for synthetic evaluation. |
| `web/` | Static browser host, replay worker, deployment configuration, and hosted dataset packages. |
| `mobile/ios/` | iOS sensor collection, Rust FFI wrapper, recording, replay, and presentation. |
| `scripts/` | Dataset packaging, validation, diagram rendering, and static-site checks. |
| `docs/` | Sphinx documentation, the mathematical formulation, and site assets. |

The source map in [Codebase guide](../codebase-guide.md) identifies the modules
that own individual behaviors. [Architecture](../architecture.md) explains
how these components exchange data.

## Build outputs

Generated files belong under ignored build paths such as `target/`,
`web/pkg/`, `web/docs/`, and platform-specific build directories. The staged
Pages artifact places the visualizer at its root and the generated
documentation under `docs/`.

Normal Rust builds use the committed source and lockfiles. They do not require
Python or regenerate mathematical code. Python is used for the independent
symbolic checks, dataset tools, and Sphinx build; Node.js is used for site and
dataset validation and diagram rendering.

See [Quick start](../quick-start.md) for local evaluation,
[Testing](../testing.md) for verification commands, and
[CI](../development/ci.md) for the publication pipeline.

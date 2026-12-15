---
myst:
  html_meta:
    description: "Learn, integrate, and evaluate the Rust IMU/GNSS ground-vehicle navigation filter. Formulation, coordinate conventions, implementation, and demo guide."
---

# IMU/GNSS Fusion

Estimate ground-vehicle motion from an inertial measurement unit (IMU) and
global navigation satellite system (GNSS) measurements. The Rust runtime keeps
position, velocity, attitude, sensor mounting, and calibration in one navigation
filter. The evaluation workspace runs that same implementation on recordings
and synthetic motion.

```{raw} html
<nav class="start-paths" aria-label="Choose a starting point">
  <a href="quick-start.html"><span class="path-title">Run an evaluation</span><span>Replay a recorded trip and inspect a turn.</span></a>
  <a href="filter-algorithms.html"><span class="path-title">Understand the filter</span><span>Follow the frames, state, prediction, and correction.</span></a>
  <a href="api-and-conventions.html"><span class="path-title">Integrate the runtime</span><span>Choose an API and supply correctly timed sensor inputs.</span></a>
  <a href="codebase-guide.html"><span class="path-title">Find the implementation</span><span>Trace each responsibility to its Rust module and tests.</span></a>
</nav>
```

## Evaluate a recording

Open the [recorded-data demo](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001) to
compare navigation output with the input measurements and available reference
data. Move across a plot to inspect the same time on the map and other plots;
pin a time or select an interval for a closer look.

```{figure} _static/screenshots/demo-playback-dark.png
:alt: Recorded urban trip on a dark geographic map, with linked heading and mounting plots and a shared inspection timeline.
:class: framed

Recorded playback in the shared Rust workspace. The
[demo guide](tools/visualizer.md) explains inspection, interval selection,
comparison, and export, with separate animations for recorded playback and
synthetic motion with known truth.
```

## Follow the formulation

Start with the [algorithm overview](filter-algorithms.md), then read
[frames and notation](algorithms/frames.md) before the
[navigation formulation](algorithms/navigation-filter.md). Each mathematical
quantity has a defined frame, unit, and role in the implementation.
The {download}`mathematical reference PDF <navigation-filter-formulation.pdf>`
and {download}`TeX source <navigation-filter-formulation.tex>` give the full
derivations using the same conventions.

The filter propagates sensor attitude in Earth-centered, Earth-fixed (ECEF)
coordinates and derives car attitude from the estimated sensor-to-car mounting.
Gravity supplies an initial tilt estimate. Informative motion refines alignment;
[tilt and yaw readiness](algorithms/initialization.md) remain separate checks.
Prediction and correction keep the full joint uncertainty, including shared
IMU noise and calibration correlations.

## Connect the model to the code

| Reader's task | Start here |
| --- | --- |
| Feed timestamped IMU and GNSS streams | [API and construction](api-and-conventions.md) and [stream timing](runtime-state-and-persistence.md) |
| Understand ownership and the update path | [Architecture](architecture.md) and [codebase guide](codebase-guide.md) |
| Work with vectors, rotations, and covariance | [Typed algebra](algebra-migration.md) |
| Interpret startup, uncertainty, or rejected observations | [Navigation diagnostics](navigation-diagnostics.md) |
| Prepare recordings or synthetic scenarios | [Data and simulation](data-and-simulation.md) |
| Collect measurements with a phone | [iOS integration](mobile/ios.md) |
| Verify an implementation change | [Testing](testing.md) and [independent mathematical checks](development/symbolic-validation.md) |

## Understand the operating assumptions

The motion constraints describe a ground vehicle with suitable traction and
mounting. Sustained sideslip, suspension motion, weak excitation, and correlated
receiver errors can limit the estimate. A small reported uncertainty is not
proof of physical accuracy. Read [observability and motion assumptions](algorithms/observability.md)
when choosing a configuration or interpreting a result.

Recorded comparisons, synthetic truth, mathematical verification, and embedded
resource measurements answer different questions. The [validation guide](testing.md)
explains those boundaries; the performance reports retain the revisions and
build settings for their measurements.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Get started

quick-start
tools/visualizer
data-and-simulation
data/hosted-datasets
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Understand the filter

filter-algorithms
algorithms/frames
algorithms/navigation-filter
algorithms/initialization
algorithms/observability
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Integrate and develop

api-and-conventions
architecture
codebase-guide
algebra-migration
runtime-state-and-persistence
navigation-diagnostics
mobile/ios
reference/workspace
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Road events

algorithms/road-events
algorithms/road-events-formulation
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Validate and maintain

testing
development/symbolic-validation
development/covariance-consistency
development/covariance-results
development/height-learning-study
development/recorded-noise-profile
development/ci
development/datasets
development/embedded-performance
development/replay-performance
algebra-migration-performance
algebra-api-performance
reference/prior-work
```

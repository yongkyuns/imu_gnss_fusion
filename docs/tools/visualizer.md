# Visualizer And Simulator

The visualizer is a replay and simulation environment for the fusion runtime,
not only a plotting frontend. Each run feeds recorded or synthesized IMU/GNSS
samples through the Rust `SensorFusion` implementation and `road_events`
detectors, then plots the resulting states, diagnostics, map traces, and events.
The browser version runs the wasm-compiled visualizer and fusion code.

Use synthetic runs to study theoretical properties of the filter under
controlled motion, and use experimental runs to evaluate performance on real
sensor data.

```{figure} ../_static/screenshots/eval-workspace-dark.png
:alt: Dark workspace with a large trajectory view, linked heading and mounting plots, and a shared timeline.
:class: framed

Map workspace rendered from a synthetic replay. Native and browser builds use
these same Rust UI components; synthetic data is shown in local east/north coordinates.
```

## Choosing A Run Type

Synthetic runs are for filter reasoning. They are useful when checking:

- whether a motion pattern should make mount, attitude, velocity, or bias
  observable;
- how initialization and the navigation filter behave when the ground-truth trajectory is known;
- how noise level, mount angle, acceleration, turns, stops, and GNSS outages
  affect convergence;
- whether a proposed model change fixes the intended theoretical case without
  relying on dataset-specific behavior.

Experimental runs are for actual performance. They are useful when checking:

- whether the filter remains stable on real IMU/GNSS timing, noise, and outages;
- whether mount, correction offsets, position, velocity, and attitude estimates are consistent
  across trips;
- whether road-event detectors match observed bumps, roughness, hills, reverse,
  harsh acceleration/braking, and cornering;
- whether iOS-exported recordings and hosted datasets replay correctly.

The distinction matters: synthetic data can show that a formulation is
internally plausible, but real recordings determine whether the implementation
is robust to sensor quality, mounting, road geometry, and driving behavior.

## Browser Workflow

Open the hosted visualizer:

```text
https://yongkyuns.github.io/imu_gnss_fusion/
```

1. Open **Recording**. Choose **Synthetic** and a scenario/noise preset, or
   **Recorded data** and a hosted recording. Local CSV files can be dropped onto
   the app; `imu.csv` and `gnss.csv` are required, with optional reference files.
2. Select **Run evaluation**. The currently displayed result remains visible
   while the worker evaluates a new run. The recording label above the workspace
   identifies the displayed result.
3. Start with the map, heading, and mount-pitch panels. Use **Plots** to search
   for additional signals and **Layout** to arrange them.
4. Open **Configure** to edit the navigation filter, initialization, or road
   event settings. A changed-settings indicator means the controls differ from
   the displayed result. Select **Run with changes** to apply them.

Hosted recordings are listed in `web/datasets/manifest.json`. Optional reference
files provide attitude, mounting, position, or vehicle-motion comparisons.
Reference availability is summarized in the Recording panel; a supplied reference
solution is not necessarily independent ground truth.

## Native Workflow

Run a generic replay directory:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --generic-replay-dir /path/to/replay-dir
```

Run a synthetic scenario:

```bash
cargo run --release -p fusion_tools --bin visualizer -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

Use native replay when browser decimation or browser memory limits hide a
high-rate detail. Native recording inputs are supplied at launch; in-app rerun
is currently available for synthetic inputs. Browser recording inputs can be
selected and rerun through Recording.

## Workspace Controls

| Control | Behavior |
| --- | --- |
| **Recording** | Opens the input picker, recording duration, reference availability, and applied-run configuration. |
| **Plots** | Searches and toggles individual analysis panels. Missing signals have an explicit empty state. |
| **Layout** | Switches between map above plots, plots beside map, and map focus. Plot selection and order are retained. Plot columns, height, and map share are adjustable. |
| **Arrange** | Moves, expands, or hides a panel. Dragging its title also reorders panels. |
| **±3σ** | Toggles uncertainty bands for estimated states with matching modeled covariance. |
| **Layers** | Controls navigation, reference/truth, input GNSS, heading arrows, and road-event overlays. |
| **Previous run** | Overlays the previous completed run of the same input. Its applied configuration is available in Recording. |
| **Inspect update** | Opens measurement residual/correction details near the inspected time. |
| **Dark / Light** | Switches the entire UI, plots, and geographic tile style. Browser selection is remembered. |
| **Configure** | Opens navigation, initialization, or road-event configuration for the next run. |

The plot catalog and time-series renderer are shared across workspace layouts.
The detailed analysis pages use the same trace visibility, cursor, interval,
colors, uncertainty renderer, and baseline behavior.

Changing layout, plots, layers, theme, or inspection time does not rerun the
filter. Changing inputs or model settings requires a new evaluation.

The configuration panels edit the same physical navigation profile used by
`SensorFusion`: continuous IMU and correction-drift intensities, receiver
covariance supplied with each fix, qualified vehicle constraints, geometry,
timing, initialization, and health limits. A single navigation filter owns
both initialization and running estimates. Initialization markers indicate
lifecycle transitions; there is no separate alignment filter or
measurement-specific gain mask. Automatic startup needs a qualified stationary
gravity interval and an independent heading prior within a local initialization
basin. A reference-assisted run must be interpreted as using that supplied prior.

A completed run that never creates a navigation solution shows **Navigation did
not initialize** persistently above the workspace. **Initialization** opens the
startup configuration: automatic startup needs qualified stationary IMU samples
and an independent initial heading supplied by the recording or an explicit
prior. The visualizer does not substitute GNSS course or reference/truth angles
for a missing heading. Raw inputs and supplied references remain inspectable,
and previous-run overlays retain their usual meaning. The outcome is recorded
before display trimming, so an empty navigation trace alone does not mean that
initialization failed.

### Timeline And Inspection

Hover a plot to synchronize its time cursor with other visible plots and map
markers. Click a plot, drag the timeline slider, or edit the numeric time to pin
inspection. Left/right arrow keys step through time; Shift increases the step.
Escape or the **Pinned** control releases the pin. These shortcuts are inactive
while typing in a field.

**Interval** accepts exact start/end times and offers **Whole recording** to
reset. A selected interval applies to linked plot time axes and emphasizes the
corresponding geographic route segment. Pan and zoom remain available after the
interval has been applied. Recenter fits the visible route; a new recording also
fits automatically. Rerunning the same recording preserves the current view.

The map remains visible while the plot dock scrolls. At narrower widths the
beside-map layout falls back to stacked map and plots. Details and configuration
remain available through the header without permanently occupying the canvas.

### Estimated-State Uncertainty

A shaded region represents the estimate plus or minus three modeled marginal
standard deviations **in the coordinate and units displayed by that plot**.
The checkbox controls the bands in both workspace and detailed analysis views.
These are covariance visualizations; they do not guarantee actual error bounds.

Bands are available for navigation position and velocity in the displayed NED
frame, car roll/pitch/heading, sensor-to-car mounting angles, and additive
gyro/specific-force corrections. Euler-angle covariance is projected from the
full destination-frame left-error covariance, including cross terms. Car
attitude covariance includes the sensor-attitude and mounting cross terms.
Position and velocity covariance are rotated from ECEF into the fixed display
NED frame. Mount tangent-axis standard deviations remain separate diagnostics;
they are not used as Euler-angle bands.

Missing or invalid covariance, Euler singularities, angle branch crossings,
and gaps split or omit the band. The renderer does not extrapolate covariance
beyond its available samples. Browser reduction retains known missing-data
boundaries; matching uses retained sampling cadence rather than a fixed
wall-clock cutoff. An absent band does not indicate zero uncertainty.

Derived speed, car-frame motion, and reference-error curves do not receive a
band unless a matching covariance is available. In particular, uncertainty of
an estimate is not automatically uncertainty of its difference from a reference.

## Detailed Analysis Views

Open these through **Analysis views**; **Workspace** returns to the map layout.

| View | Contents |
| --- | --- |
| **Motion** | NED and car-frame FRD velocity, acceleration, attitude errors, position, and all-axis attitude inspection. |
| **Alignment & mounting** | Sensor-to-car roll/pitch/yaw, reference comparison, covariance, and orthogonal orientation inspection. |
| **Sensor corrections** | Gyro and specific-force correction states and covariance diagnostics. |
| **Input sensors** | Raw/calibrated IMU and GNSS signal strength. |
| **Road events** | Detector signals, trip summary, event markers, and trigger traces. |
| **Measurement diagnostics** | Physical-block innovation tests, navigation updates, residuals, and joint correction allocation. |

```{figure} ../_static/screenshots/eval-workspace-light.png
:alt: Light workspace with trajectory and simultaneous analysis plots.
:class: framed

Light theme with the same workspace, plot catalog, and analysis controls.
```

## Map And Hover

Real-data runs use a geographic map when latitude/longitude are available.
Synthetic runs use a plot-style local trajectory view.
OpenStreetMap raster tiles are used by default and require no token. Dark mode
applies a restrained shade to these tiles while retaining their street labels.
Mapbox uses its light or dark style when an optional access token is supplied.
Provider attribution remains visible at the bottom of the geographic map.

Native tile requests identify the visualizer and use a persistent HTTP cache in
the platform cache directory. Browser requests use the browser's HTTP cache and
user agent. The OpenStreetMap service is used for interactive viewing; the
visualizer does not prefetch regions or offer offline tile downloads.

The map can show navigation, GNSS, synthetic truth, and reference paths depending on
the dataset. The map color selector can color the navigation path by speed,
longitudinal acceleration, lateral acceleration, road roughness, or vehicle
pitch. Plot inspection synchronizes the cursor time across visible panels and
corresponding route markers.

Road events appear as point markers or route segments. Point events include
speed bumps and shocks. Segment events include rough road, hills, reverse, and
harsh maneuvers. When trigger traces are available, hover cards show the local
signals that caused the event.

## Shared Replay And Rendering

When **Run evaluation** is pressed, the visualizer builds a replay job from the selected
input and current tuning values. In the browser, that replay job is executed by
the wasm-compiled Rust visualizer/fusion code. The replay path feeds each
recorded or synthesized sample through `SensorFusion` and `road_events`, then
returns one render product containing time-series traces, map traces, event
outputs, trip statistics, and diagnostic samples. The UI only displays and
filters that render product; it does not change estimator state after replay
finishes.

Browser replay runs this job in a web worker so the page can remain responsive.
Dense browser traces are decimated for transport and rendering. Native replay is
the better tool when every high-rate sample matters.

## Useful URLs

- `?theme=light` or `?theme=dark` selects the initial visual theme.
- `?dataset=<id>` auto-loads a hosted dataset after the manifest is fetched.
- `?scenario=<name>` and `?noise=<level>` initialize synthetic controls.
- `?mapbox_token=...` supplies and remembers a Mapbox token.
- `?bench=1` enables browser-frame timing diagnostics.

## Verification

`cargo test -p fusion_tools --lib` includes covariance-coordinate checks,
uncertainty-gap and band construction tests, plot catalog/state checks, theme
color checks, and finite rendered geometry across light/dark themes and workspace
layouts. These run in the existing workspace CI test job.

An optional native GPU capture renders actual egui frames into PNG files:

```bash
cargo test -p fusion_tools --lib render_workspace_screenshots -- --ignored --nocapture
```

The capture requires a native graphics adapter or a software Vulkan adapter and
writes to `target/visual-qa`. It is separate from browser runtime verification.

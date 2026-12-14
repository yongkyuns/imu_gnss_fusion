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

Fresh sessions use dark theme and 90% application scale. Application scale is
initialized once in the shared Rust runtime, independently of browser zoom or
display density. A saved or explicitly configured theme remains in effect.

### Map Provider And Demo Configuration

The shared Rust map widget selects Mapbox when a token is configured. Dark theme
uses `mapbox/dark-v11`; an explicit light-theme selection uses `mapbox/light-v11`.
Unconfigured builds retain OpenStreetMap. The map displays provider attribution
and the OpenStreetMap copyright link in either configuration.

For the published demo, set the repository Actions secret
`MAPBOX_PUBLIC_TOKEN` to a dedicated public `pk` token. The Pages workflow
generates `config.js` only in its staged artifact; the checked-in config contains
no token. The generator rejects secret or malformed tokens without logging their
values. Secret storage masks the token in Actions logs; the delivered browser
config and tile requests still expose the public token. The generated config
does not set a theme, preserving the user's stored theme preference.
Local development may use ignored `web/local-config.js`; native builds read
`MAPBOX_ACCESS_TOKEN`.

The current raster endpoint requires the public `styles:tiles` scope. Set the
demo token's allowed URL to `https://yongkyuns.github.io`, without the repository
path, because cross-origin browser requests send the origin as their referrer.
Do not configure `no-referrer` or `same-origin` referrer policies for this page.
URL restrictions do not accept wildcards or IP addresses; localhost and native
development require separately appropriate tokens. Mapbox documents these
requirements in [Token management](https://docs.mapbox.com/accounts/guides/tokens/)
and [Referrer policies](https://docs.mapbox.com/mapbox-gl-js/guides/security-and-testing/#referrer-policies).

The public token is visible in browser requests and the delivered config, so
the allowed origin and read scope define its intended use. A secret `sk` token
must not be deployed. If the basemap is blank, inspect tile requests for `401`
(invalid token) or `403` (scope, account, or URL-restriction failure); see the
[Static Tiles API errors](https://docs.mapbox.com/api/maps/static-tiles/#static-tiles-api-errors).
Trajectory overlays and analysis remain available without fetched tiles. The
masked field under **Theme → Map provider…** allows a local token override.
Browser startup uses a URL override first, then a saved provider preference,
then the deployed or local configuration. Clearing the field explicitly selects
OpenStreetMap and preserves that choice after reload. Secret or malformed tokens
are rejected at startup and in the field; an invalid edit leaves the applied
provider unchanged, including when the theme changes.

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

The desktop default places a full-height map on the left and the analysis dock
on the right. The map starts at 63% of the available width; the dock retains a
minimum usable width and scrolls independently as plots are added. Narrow
windows use the stacked layout. Drag the divider to resize the map and plot
dock. Drag a plot's bottom edge to change the shared panel height. Both sizes
can also be set in **Layout**. Expanding a plot fills the dock; returning to all
plots restores their arrangement and normal height.

The app remembers plot selection and order, layout, panel sizes, layers, map
coloring, and the uncertainty toggle on this device. **Layout → Reset layout**
restores the default arrangement and sizes. Saved display preferences do not
include recording data, filter settings, inspection times, or access tokens.
**Default plots** restores the heading and
mount-pitch panels beside the map, and adding a plot from **Map focus** returns
to the same desktop layout.

| Control | Behavior |
| --- | --- |
| **Recording** | Opens the input picker, recording duration, reference availability, and applied-run configuration. |
| **Plots** | Searches and toggles individual analysis panels. Missing signals have an explicit empty state. |
| **Layout** | Switches between plots beside map (default), map above plots, and map focus. Plot selection and order are retained. Plot columns, height, and map share are adjustable. |
| **Arrange** | Moves, expands, or hides a panel. Dragging its title also reorders panels. |
| **±3σ** | Toggles uncertainty bands for estimated states with matching modeled covariance. |
| **Layers** | Controls navigation, reference/truth, input GNSS, heading arrows, and road-event overlays. |
| **Compare** | Saves or follows a baseline, toggles its dashed map and plot traces, shows applied-setting differences, and exports the selected plots. |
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
measurement-specific gain mask. Automatic startup obtains sensor tilt from a
qualified stationary gravity interval, then obtains yaw by matching IMU and
GNSS velocity changes. Its first informative motion has the direction selected
in the initialization profile (forward by default). A reference-assisted run
must be interpreted as using that supplied mounting prior.

A completed run that never creates a navigation solution shows **Navigation did
not initialize** persistently above the workspace. **Initialization** opens the
startup configuration: automatic startup waits for enough motion information
to determine yaw with the configured uncertainty. It never treats course at
rest as a heading measurement or uses reference/truth angles as automatic
initialization inputs. A known installation and independent heading can instead
start from a local prior while stationary. Raw inputs and supplied references remain inspectable,
and baseline overlays retain their usual meaning. The outcome is recorded
before display trimming, so an empty navigation trace alone does not mean that
initialization failed.

### Timeline And Inspection

Hover anywhere inside a plot to move the timeline slider and time readout,
other visible plot cursors, and map markers together. The last inspected time
stays visible when the pointer leaves the plot. Click a plot, drag the timeline
slider, or edit the numeric time to pin inspection. A pin keeps the shared time
fixed while trace tooltips remain available at the pointer. Left/right arrow
keys step through time; Shift increases the step. Escape or the **Pinned**
control releases the pin and resumes **Follow pointer**. These shortcuts are
inactive while typing in a field.

Ordinary scrolling moves through the plot dock without changing plot bounds.
Use Ctrl/Cmd-scroll or pinch to zoom, drag to pan, right-drag to select a zoom
box, and double-click to reset the plot view.

Hold **Shift** and drag horizontally inside a time-series plot to select an
interval. The shaded preview commits on release; Escape cancels it. Ordinary
dragging continues to pan. Once an interval is selected, drag its start/end
handles beneath the timeline to adjust it. **Interval** also accepts exact
start/end times, and **Whole recording** clears the selection.

A selected interval applies to linked plot time axes and emphasizes the
corresponding geographic route segment. Pan and zoom remain available after the
interval has been applied. Recenter fits the visible route; a new recording also
fits automatically. Rerunning the same recording preserves the current view.

The map remains visible while the plot dock scrolls. At narrower widths the
beside-map layout falls back to stacked map and plots. Details and configuration
remain available through the header without permanently occupying the canvas.

### Baseline Comparison And Export

**Compare → Use current run as baseline** retains the displayed result and
the configuration that produced it. **Keep baseline on rerun** holds that result
while subsequent evaluations change the current result. When the option is off,
the next successful rerun of the same input moves the outgoing result into the
baseline slot. A failed run preserves both results. A successful change of input
clears the baseline. One baseline is retained for the current session; reloading
the application clears it.

**Show baseline traces** controls dashed navigation traces on both the map and
plots. **Recenter** includes visible baseline paths. **Applied settings
differences** compares completed runs; edits that have not been evaluated are
excluded. Full applied configurations remain available in **Recording**.

**Comparison JSON** exports one file containing the plots selected in the
workspace picker, selected interval, time basis, current result, available
baseline, and their applied configurations. Matching sigma channels are included
when **±3σ** is enabled. They contain one-standard-deviation samples; the JSON
records the display multiplier separately as `sigma_multiplier: 3`.
**Samples CSV** exports sample rows with `run`, `plot`, `trace`, `sigma_for`,
`time_s`, and `value` columns. The CSV contains samples only; use JSON when the
configuration and sampling context are also required. All source series from
the selected plots are included, independently of layer visibility.

Exports retain each trace's original timestamps and values without aligning or
resampling current and baseline values. They do not apply display-only angular
normalization or export the rendered band boundaries. Missing samples remain
explicit gaps: JSON uses `null`, and
CSV uses empty numeric cells. Browser data may already have been reduced for
transport, so these files contain retained plot data rather than full-resolution
benchmark results. The browser downloads the file; the native application saves
it to the folder entered in the menu and does not overwrite an existing file.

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

Periodic angle lines split at their display boundary. Car heading uses 0–360°;
roll and mounting yaw/roll use −180–180°. Their uncertainty bands wrap into both
sides of the displayed range, and a band spanning the full period fills that
range once. Pitch remains nonperiodic. Angular interpolation takes the shortest
path across the boundary, including in derived reference-error plots.

Missing or invalid covariance, Euler singularities, and gaps split or omit the
band. The renderer does not extrapolate covariance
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
Without a configured token, OpenStreetMap raster tiles are used. Dark mode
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
- `?mapbox_token=...` overrides the map provider for the current page load.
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

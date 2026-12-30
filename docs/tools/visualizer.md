(visualizer-and-simulator)=
# Demo user guide

The [interactive demo](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001) runs recorded
or synthetic IMU/GNSS samples through the same Rust navigation filter used by
native and mobile applications. Use its linked map, plots, and timeline to
inspect a result, compare settings, and export the samples behind a comparison.
No installation is needed for the hosted demo. Start with recorded playback to
inspect a real trip. Use synthetic motion to compare the estimate with known
truth and explore the effect of noise and configuration changes.

## Browser workflow

The upper-right run button reads **Run evaluation** initially and **Run with
changes** when you select a different input or change a setting. The current
result stays visible until the next evaluation succeeds.

(run-a-first-evaluation)=
### Inspect recorded playback

1. Open [Urban short turn loop 001](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=urban-short-turn-loop-nominal-001)
   in a browser with WebGPU or WebGL2 support. This link selects **Recorded data**,
   loads the trip, and runs the evaluation automatically.
2. Wait for replay to finish. The recording label identifies the result now
   shown. The default wide layout places **Car heading** and **Mount pitch**
   beside the geographic map, with the shared timeline below.
   If the app restores a different layout, select **Layout → Reset layout**
   and **Plots → Default plots**, then close **Recording** before continuing.
3. Move across either plot to inspect the same time on the map and other plots.
   Select **Pin time** to hold that time, move the pointer away, then press **Esc** to follow it
   again.
4. **Shift-drag** across a turn to select an interval. The plot time axes and
   highlighted route segment now show that part of the trip. **Whole recording**
   clears the selection.
5. Pin an interesting point and open **Inspect update** to examine the nearby
   measurement diagnostics. Use **±3σ** to show modeled uncertainty where available.

```{raw} html
<figure class="demo-animation">
  <img src="../_static/screenshots/demo-playback-dark.png" data-animation-src="../_static/gifs/demo-playback.gif" alt="Recorded urban trip in the dark geographic workspace: the pointer moves linked cursors, pins a time, and selects a turn interval." width="1440" height="760">
  <figcaption>Recorded playback: Urban short turn loop 001. Inspect the route and signals together, pin a time, then focus on the turns. Captured from the shared Rust UI with automatic initialization; reference streams are comparisons. <a href="../_static/gifs/demo-playback.gif">Open playback animation</a>.</figcaption>
</figure>
```

### Explore synthetic motion

1. Open **Recording → Synthetic**, choose **City blocks** and **Low noise**,
   then select **Run with changes**. Synthetic routes use local east/north axes
   instead of geographic map tiles.
2. Compare the navigation traces with **Synthetic truth**. Toggle **±3σ** to
   inspect the reported uncertainty around the estimate.
3. Use **Arrange → Expand this plot** on **Mount pitch** to study its initial
   uncertainty and response to motion. **Shift-drag** over a turn for a closer look.
4. Select **Show all plots** beside the timeline to restore the workspace. To study a
   configuration change, save a baseline and follow the
   [comparison workflow](#compare-a-configuration-change).

```{raw} html
<figure class="demo-animation">
  <img src="../_static/screenshots/demo-synthetic-dark.png" data-animation-src="../_static/gifs/demo-synthetic.gif" alt="Synthetic turn scenario in the dark local-coordinate workspace: show uncertainty, expand mount pitch, and inspect a turn against known truth." width="1440" height="760">
  <figcaption>Synthetic evaluation: a short low-noise turn scenario with a supplied mount. Compare known truth with the estimate, inspect uncertainty, and expand a plot to focus on a turn. <a href="../_static/gifs/demo-synthetic.gif">Open synthetic animation</a>.</figcaption>
</figure>
```

You now have a result you can inspect without rerunning the filter. Layout,
layer, theme, and timeline changes affect the view. Changes under **Configure**
apply when you select **Run with changes**.

### Open a hosted recording

Select **Recording → Recorded data**, open the **Input** list, and use
**Search recordings** to find a trip. Use the run button to fetch and
replay it. The list groups recordings under **UBX/reference datasets** and
**iOS recordings**. [Hosted datasets](../data/hosted-datasets.md) describes useful
starting points and the available reference streams.

A link with `?dataset=<id>` selects, loads, and evaluates that recording after
the manifest is available. For example,
[open the covered-parking recording](https://yongkyuns.github.io/imu_gnss_fusion/?dataset=covered-parking-urban-drive-gnss-outage-001).

Check **Recording → Reference availability** before comparing traces. A
reference may be another estimator's output and may cover only part of a trip.
Its presence does not make it independent ground truth.

### Open local CSV files

Drop plain UTF-8 `imu.csv` and `gnss.csv` files onto the app. Optional files are
`reference_attitude.csv`, `reference_mount.csv`, `reference_position.csv`, and
`reference_motion.csv`. The **Recording** panel switches to **Dropped CSV files**;
check **Loaded files**, then use the run button. Dropping a file stages it
for the next run.

Extract gzip files before dropping them. Hosted packages use compressed files,
but the local drop handler reads CSV text. File headers, units, missing values,
and the historical mounting-reference format are described in
[Data and simulation](../data-and-simulation.md).

## Timeline and inspection

The timeline is shared by the workspace and detailed analysis views. Hovering
anywhere inside a time-series plot or near a visible route updates the inspected time. The last inspected time remains visible when the pointer leaves the plot or route.

| Action | Result |
| --- | --- |
| Hover a plot or route | Move the timeline, visible cursors, route markers, and update-inspector time together. |
| Drag the timeline or edit its time field | Scrub to a time, then continue following the pointer. |
| Select **Pin time** | Hold the inspected time until released. Trace tooltips can still follow the pointer. |
| Press **Esc** or select **Pinned** | Release the pin and resume following the pointer. |
| Press **Left / Right** | Step through time. Hold **Shift** for a larger step. |
| Scroll normally | Scroll the plot area without changing the plot bounds. |
| **Ctrl/Cmd-scroll** or pinch | Zoom a plot. |
| Drag a plot | Pan its view. |
| Right-drag | Select a zoom box. |
| Double-click a plot | Reset its view bounds. |
| **Shift-drag** horizontally | Select a time interval. Release to apply it; **Esc** cancels the drag. |

Time-stepping shortcuts are inactive while typing in a field. Hover the
**Timeline** label to check whether its seconds use recording time or GNSS time
of week; keep that time basis when comparing exported results.

### Focus on one interval

Use **Shift-drag** on a plot, or open **Interval** and enter **From** and **To**.
The interval sets the linked plot time axes and emphasizes the corresponding
route segment. Drag the interval handles below the timeline to refine it.
**Whole recording** clears the selection.

You can still pan and zoom after selecting an interval. **Recenter** fits the
visible route. A different recording fits automatically; rerunning the same
recording preserves the current view.

To inspect a rejected measurement or a change in mounting, pin the time and
open **Inspect update**. It shows the available measurement diagnostics near
that time. For the meaning of residuals, innovation tests, and corrections, see
[Navigation diagnostics](../navigation-diagnostics.md).

## Workspace controls

On a wide window, **Plots beside map** keeps the route visible while the plot
area scrolls. Narrow windows stack the map above the plots. Drag the divider to
resize these areas. Drag the bottom edge of a plot to change the normal height
of all selected plots; **Layout** also provides exact size controls.

| Control | Use |
| --- | --- |
| **Recording** | Choose an input and inspect the completed run's label, duration, reference availability, and applied configuration. |
| **Plots** | Search for signals, add or hide plots, or restore **Default plots**. |
| **Layout** | Choose **Plots beside map**, **Map above plots**, or **Map focus**; set plot columns, plot height, and map share. |
| **Arrange** on a panel | Move it earlier or later, expand it, or hide it. Dragging its title also changes its order. |
| **±3σ** | Show or hide modeled uncertainty bands. |
| **Layers** | Select navigation, reference/truth, input GNSS, heading arrows, and road-event types. |
| **Road events** | Toggle road-event overlays on the map and time-series plots. Hidden by default. |
| **Compare** | Keep a baseline, compare the applied settings, and export selected plots. |
| **Inspect update** | Open the measurement inspector at the shared inspection time. |
| **Dark / Light** | Choose the theme; the menu also contains **Map provider…** in the browser. |
| **Configure** | Edit the navigation, initialization, or road-event settings for the next run. |

**Arrange → Expand this plot** fills the plot area. **Show all plots** beside the
timeline, or **Arrange → Show all selected plots**, restores the earlier
arrangement and normal plot height. **Default plots**
restores heading and mount pitch; **Layout → Reset layout** restores the default
arrangement and sizes.

The app saves plot selection and order, layout, panel sizes, layers, map
coloring, and uncertainty visibility on this device. Run data, pending filter
settings, the baseline, and inspection time are session state. Browser theme
and map-provider choices are saved separately.

### Set the vehicle-constraint update rate

Open **Configure → Navigation filter → Qualified vehicle constraints** and edit
**Pseudo measurement stride [IMU intervals]**. This positive integer sets the
number of IMU intervals between scheduled rear-axle and gyro-turn observation
opportunities. The default is **10**, or approximately **10 Hz** with a 100 Hz
IMU. A smaller value schedules these observations more often; **1** uses every
interval. Motion qualification and measurement rejection can reduce the rate of
accepted updates.

Every physical IMU interval still propagates state and covariance, and GNSS
fixes are processed at their own physical epochs. Keep the original input
samples and timestamps when changing this setting. To compare settings,
[save the current run as a baseline](#compare-a-configuration-change) before
selecting **Run with changes**. The
[navigation formulation](../algorithms/navigation-filter.md#noise-and-rate-semantics)
explains how the represented constraint duration determines its noise model.

## Baseline comparison and export

### Compare a configuration change

1. Complete an evaluation and select
   **Compare → Use current run as baseline**.
2. Leave **Keep baseline on rerun** enabled to hold that result fixed.
3. Open **Configure** and change the setting you want to study. The header shows
   **Settings changed · results unchanged** until you run it.
4. Select **Run with changes**, then enable **Show baseline traces** in
   **Compare**. Dashed baseline traces appear on the map and compatible plots.
5. Open **Applied settings differences** to check what changed between the two
   completed runs. Use the same interval and plot selection for the comparison.

With **Keep baseline on rerun** disabled, a successful rerun of the same input
moves the outgoing result into the baseline slot. A failed run preserves both
results. A successful change of input clears the baseline, and reloading the
app clears the session. **Recording** retains the complete applied configuration
for each displayed result; pending edits are excluded from the comparison.

### Export the selected plots

Select the plots and, if useful, an interval before opening **Compare**.
The exports include every source series in those selected plots, including a
saved baseline, regardless of current layer visibility.

| Export | Contents |
| --- | --- |
| **Comparison JSON** | Samples, current/baseline labels and applied configurations, time basis, selected interval, and sampling limits. Use this to retain the context of a comparison. |
| **Samples CSV** | Rows with `run`, `plot`, `trace`, `sigma_for`, `time_s`, and `value`. Use this for analysis in another tool. |

When **±3σ** is enabled, matching uncertainty channels are included. Their values
are **one** standard deviation; JSON records the display multiplier separately
as `sigma_multiplier: 3`.

Exports preserve retained timestamps and values without resampling or aligning
the two runs. They do not apply display-only angle wrapping or export band
boundaries. Missing samples appear as `null` in JSON and empty numeric cells in
CSV. Browser traces may already be reduced for transport, so these are retained
plot samples, not a full-resolution benchmark output.

The browser starts a download. The native app writes to the **Folder** entered
in the menu and reports the saved path; it does not overwrite an existing file.

## Estimated-state uncertainty

A shaded band represents the estimate plus or minus three modeled marginal
standard deviations in the plot's displayed coordinate and units. It describes
the filter covariance, not a guaranteed error bound.

Bands are available for NED position and velocity, car attitude, sensor-to-car
mounting angles, and additive IMU corrections when matching covariance exists.
The attitude and mounting bands use the corresponding Euler-angle covariance,
including cross terms. Car-attitude uncertainty includes both sensor attitude
and mounting uncertainty. The mount tangent-axis standard deviations in the
diagnostics are a different quantity; see
[Frames and error conventions](../algorithms/frames.md).

Car heading wraps at 0–360°; roll and mounting yaw/roll wrap at −180–180°.
Periodic lines split at the boundary, and bands wrap with them. Pitch is
nonperiodic. Invalid covariance, missing samples, or an Euler singularity can
split or omit a band. An absent band does not mean zero uncertainty.

Derived speed, car-frame motion, and reference-error plots have no band unless
matching covariance is available. In particular, estimate uncertainty alone
does not describe uncertainty in the difference from a reference.

## Detailed analysis views

Use **Analysis views** to open a focused view; **Workspace** returns to the
linked map and selected plots. These views share the same time, interval, layer
visibility, baseline, and uncertainty settings.

| View | What to inspect |
| --- | --- |
| **Motion** | NED and car-frame forward/right/down motion, attitude, position, and reference errors. |
| **Alignment & mounting** | Sensor-to-car roll, pitch, and yaw; mounting uncertainty; reference comparisons; orientation views. |
| **Sensor corrections** | Additive gyro and specific-force corrections and their uncertainty. |
| **Input sensors** | Measured IMU channels and available GNSS signal-quality data. |
| **Road events** | Detector signals, trip summary, event markers, and trigger traces. |
| **Measurement diagnostics** | Physical measurement tests, accepted/rejected updates, residuals, and correction details. |

The sensor frame is $s$, the car frame $c$ is forward/right/down, and $n$ is
north/east/down. Mounting is sensor to car, $q_{cs}$. The displayed car attitude
is $q_{nc}$; it is derived from the navigation state. The correction plots show
quantities added to the measured IMU channels. See
[API and conventions](../api-and-conventions.md) for the precise input contract.

## Map and hover

Recorded geographic data uses a tile map. Synthetic data uses a local
trajectory plot. **Layers** controls which paths and overlays are visible.
The map color selector can show speed, longitudinal or lateral acceleration,
road roughness, or vehicle pitch along the navigation path.

Road events appear as points, such as bumps and shocks, or segments, such as
rough road, hills, reverse, and harsh maneuvers. Where trigger traces are
available, hover cards show the nearby signals behind the event. Event
interpretation is described in [Road events](../algorithms/road-events.md).

### Map provider and demo configuration

A configured public Mapbox token selects `mapbox/dark-v11` or
`mapbox/light-v11` with the chosen theme. Without a token, the app uses
OpenStreetMap raster tiles. Attribution stays visible below the map.
Trajectory overlays and plots remain usable if tiles cannot be fetched.

In the browser, open **Dark / Light → Map provider…** to set a local public
`pk.` token. **Clear** selects OpenStreetMap and remembers that choice.
Invalid or secret tokens leave the applied provider unchanged. A URL override
applies to the current page load; otherwise a saved provider choice takes
precedence over deployment configuration.

A public token is visible in browser requests even though the entry field is
masked. Maintainers can configure the published demo through
`MAPBOX_PUBLIC_TOKEN`; native builds read `MAPBOX_ACCESS_TOKEN`. See the
[browser hosting instructions](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/web/README.md#published-demo-configuration)
for the required scope, allowed origin, and deployment setup.

## Choosing a run type

| Input | Useful for | Interpretation |
| --- | --- | --- |
| **Synthetic** | Study observability, initialization, turns, stops, noise, and injected faults with a known trajectory. | Agreement is evidence for the modeled case; real sensor and road behavior still need recording-based checks. |
| **Recorded data** | Evaluate actual timing, outages, mounting, and motion; inspect phone exports or receiver logs. | Check reference availability, startup assumptions, and measurement quality before treating trace differences as filter error. |

The **None**, **Low noise**, **Mid noise**, and **High noise** choices change the
generated measurements. Hover **Noise** for their values. Filter settings remain
under **Configure**.

Automatic startup uses a qualified stationary gravity interval for initial
sensor tilt, then informative IMU/GNSS motion to establish yaw. The first
informative motion must match the configured forward/reverse assumption.
Subsequent gyro-turn updates refine mounting tilt. Tilt readiness and yaw
readiness are separate, and both are required for coarse alignment completion.
The [initialization guide](../algorithms/initialization.md) explains the sequence.

**Configure → Navigation filter → Reference prior** uses supplied reference
mounting as prior information. Such a run evaluates that assisted setup; it
cannot be used to demonstrate automatic mounting recovery without a prior.

## Native workflow

From the repository root, run a synthetic scenario with a current stable Rust
toolchain and the native GUI dependencies described in
[Quick start](../quick-start.md):

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --synthetic-motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --synthetic-noise low
```

Replay a directory containing plain CSV inputs:

```bash
cargo run --release -p fusion_tools --bin visualizer --locked -- \
  --generic-replay-dir /path/to/replay-dir
```

Native recorded inputs are selected at launch. In-app rerun is currently
available for synthetic inputs; use the browser or relaunch the native command
to evaluate another configuration on recorded input. Add
`--navigation-profile /path/to/profile.json` to use a serialized physical
navigation profile. `--profile-only` runs the native evaluation and prints
summaries without opening a window.

The compact rank-two gyro-turn observation is selectable through the
optional `schmidtTurn` profile object containing `axisStdRad` and
`axisCorrelationS` pairs. Independent transverse rate intensity remains
in `noise.gyroTurn`. The [reduced Y rank-two profile](../_static/validation/rank-two-turn/rank-two-reduced-y.json)
selects the experimental 10 Hz replay configuration described in the
[covariance results](../development/covariance-results.md#compact-rank-two-gyro-turn-observation-2026-12-29).

## Troubleshooting

| What you see | What to check |
| --- | --- |
| The canvas fails to start or reports a graphics-adapter error | The browser needs WebGPU or WebGL2 and an available graphics adapter. Check its graphics settings, or use the native application. |
| The run button is unavailable | A run may still be active. For dropped files, both `imu.csv` and `gnss.csv` are required. Native recorded data is evaluated at launch. |
| **Navigation did not initialize** | Open **Initialization**. Check for a stationary gravity window followed by informative motion, or supply a valid prior. Raw and reference streams remain inspectable. |
| **Navigation degraded** | Open **Measurement diagnostics**. The banner reports health at replay end, including rejected or stale GNSS or failed health limits; it is distinct from startup failure. |
| **No samples for this signal** | The input may omit that channel or reference. Check **Reference availability** and choose another plot. |
| **All series are hidden** | Enable a source under **Layers**. |
| The map is blank but the route is visible | Check network access and the map provider. For Mapbox, verify the public token's `styles:tiles` scope and allowed website origin, or select **Clear** to use OpenStreetMap. |
| The pointer no longer moves the shared time | Inspection is pinned. Press **Esc** or select **Pinned**. |
| Settings changed but the plots did not | Select **Run with changes**. The old result remains visible until a new evaluation succeeds. |
| A high-rate feature is missing from a browser export | Browser plot data may be reduced. Use native replay or the original CSV inputs for full-rate analysis. |

## Shared replay and rendering

Replay feeds each physical sample through `SensorFusion` and `road_events`,
then produces traces, map paths, event outputs, statistics, and diagnostics.
The browser runs replay in a Web Worker. The UI displays the completed result;
changing visibility or inspection time does not modify estimator state.
Display reduction does not change which input samples the filter consumes.

Developers can follow the implementation from
`tools/src/visualizer/replay_job.rs` through `pipeline/` and `ui/`. The plot
catalog and rendering code are shared by workspace layouts and detailed views.
[Architecture](../architecture.md) and [Codebase guide](../codebase-guide.md)
explain these boundaries.

## Useful URLs

| Query | Effect |
| --- | --- |
| `?theme=light` or `?theme=dark` | Select the starting theme. |
| `?dataset=<id>` | Load and evaluate the hosted recording after fetching the manifest. |
| `?scenario=<name>&noise=<level>` | Select and automatically evaluate a synthetic scenario. Later control changes require a new run. |
| `?mapbox_token=<public-token>` | Override the map provider for this page load. |
| `?bench=1` | Enable browser-frame timing diagnostics. |

## Verification

The existing UI tests exercise linked hover, pinning, interval selection,
resizing, expansion, preference storage, uncertainty, and theme rendering:

```bash
cargo test -p fusion_tools --lib --locked
```

The optional native GPU capture uses the actual egui renderer and writes PNGs
to `target/visual-qa`:

```bash
cargo test -p fusion_tools --lib render_workspace_screenshots --locked -- --ignored --nocapture
```

It needs a native graphics adapter or software Vulkan adapter. Shared-renderer
captures demonstrate the common UI; testing browser startup and graphics
support requires a browser run separately.

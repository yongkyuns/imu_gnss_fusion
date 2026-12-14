# Browser visualizer

`web/` is the static host for the WebAssembly visualizer. The application and
navigation logic are Rust code in `tools/` and `sensor_fusion/`; this directory
supplies the HTML entry point, worker transport, deployment configuration, and
hosted datasets.

For recording selection, linked plots, baselines, and exports, use the
[demo user guide](../docs/tools/visualizer.md). This page covers local hosting
and maintenance.

## Build and serve locally

From the repository root, with a current stable Rust toolchain:

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.118 --locked
cargo build -p fusion_tools --bin visualizer --release \
  --features portable-math --target wasm32-unknown-unknown --locked
wasm-bindgen --target web --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/visualizer.wasm
python3 -m http.server --directory web 8080
```

Open `http://localhost:8080`. The `wasm-bindgen` CLI version must match the crate
version in `Cargo.lock`; the command above matches the current lockfile. The
explicit `portable-math` feature permits software math on bare WebAssembly while
retaining available standard target instructions.

The build enables WebGPU and a WebGL2 fallback through `wgpu`. At least one must
be available with a working graphics adapter. An unavailable graphics backend
can prevent the canvas from starting even when the static files load correctly.

Choose **Recording → Synthetic** for a generated scenario, or **Recorded data**
for a hosted recording. Local drops accept plain UTF-8 `imu.csv`, `gnss.csv`, and
optional reference CSVs. Extract `.gz` packages before dropping them.

The serialized navigation profile includes `pseudoMeasurementStride`, a
positive integer with a default of `10`. It schedules rear-axle and gyro-turn
observation opportunities in IMU intervals. Replay still consumes every physical
IMU interval and processes GNSS at its own epochs. The
[constraint update guide](../docs/tools/visualizer.md#set-the-vehicle-constraint-update-rate)
shows the control under **Configure → Navigation filter → Qualified vehicle
constraints** and explains how to compare settings.

## Theme, workspace, and map configuration

Fresh sessions start with dark theme and 90% application scale. The shared Rust
UI remembers selected plots, their order and sizes, layout, layers, map coloring,
and uncertainty visibility. Recording contents, model settings, baselines, and
inspection times are session state. Browser theme and provider preferences are
stored separately in local storage.

The Rust `walkers` map widget uses Mapbox when a valid public token is configured:
`mapbox/dark-v11` in dark theme and `mapbox/light-v11` in light theme. Otherwise it
uses OpenStreetMap raster tiles. Provider and OpenStreetMap attribution remain
visible. Map interaction stays inside the same egui canvas as the plots.

For local development, create the ignored `web/local-config.js` file:

```js
window.IMU_GNSS_FUSION_LOCAL_CONFIG = {
  mapboxToken: "<your public pk. token>",
};
```

Replace the placeholder with the complete public token. The file is optional;
without it the page uses deployment defaults or OpenStreetMap. A `theme` value
of `"dark"` or `"light"` can force the configured starting theme; omit it to
respect the saved theme preference.

Browser provider precedence is a `mapbox_token` URL override, then a saved
provider choice, then local/deployment configuration. **Dark / Light → Map
provider…** opens the masked token field. Clearing it stores an explicit
OpenStreetMap choice that survives reload. Invalid or secret tokens are
rejected; an invalid edit keeps the current provider. URL overrides apply only
to the current page load.

Native builds use `MAPBOX_ACCESS_TOKEN` and optionally
`IMU_GNSS_FUSION_THEME=light` or `IMU_GNSS_FUSION_THEME=dark`. Native tile requests
use the application's user agent and a persistent platform cache; browser
requests use browser caching. Tiles are fetched for interactive viewing, without
region prefetch or offline downloads.

## Published demo configuration

Set the repository Actions secret `MAPBOX_PUBLIC_TOKEN` to a dedicated public
`pk.` token. After staging the site, CI runs:

```bash
node scripts/write_pages_config.mjs --site-dir target/pages-site
```

The script writes `config.js` into the staged artifact. The checked-in
`web/config.js` contains no token, and `web/local-config.js` is excluded from the
artifact. Invalid or secret tokens fail validation without printing their
value. An unset token keeps the OpenStreetMap fallback. The generated config
does not set a theme, so the saved theme preference remains effective.

Use Mapbox's public `styles:tiles` scope for the raster endpoint. For the demo,
allow `https://yongkyuns.github.io` as the token origin; browser cross-origin
requests normally send the origin without the repository path. Keep a referrer
policy that sends that origin. Use a separate token configuration for localhost
or native development. See Mapbox's
[token scopes and URL restrictions](https://docs.mapbox.com/accounts/guides/tokens/).

The token is visible in the delivered JavaScript and tile requests even though
Actions masks the secret in logs. Restrict the public token's use rather than
treating it as a server secret. A secret `sk.` token must not be delivered to
the browser.

If tiles fail, inspect the browser network panel: `401` indicates an invalid
token; `403` can indicate an account or URL-restriction problem. Check scope and
referrer as well. Mapbox's
[Static Tiles API errors](https://docs.mapbox.com/api/maps/static-tiles/#static-tiles-api-errors)
describes the service responses. Route overlays and analysis remain available
when tiles cannot be fetched.

## Experimental dataset manifest

The app reads `datasets/manifest.json` at startup:

```json
{
  "datasets": [
    {
      "id": "example",
      "label": "Example replay",
      "description": "Short description of the recording.",
      "base_url": "example/",
      "imu_gz": "imu.csv.gz",
      "gnss_gz": "gnss.csv.gz",
      "reference_position_gz": "reference_position.csv.gz",
      "reference_attitude_gz": "reference_attitude.csv.gz",
      "reference_mount_gz": "reference_mount.csv.gz",
      "reference_motion_gz": "reference_motion.csv.gz"
    }
  ]
}
```

When `imu_gz` and `gnss_gz` are omitted, the loader tries `imu.csv.gz` and
`gnss.csv.gz` under `base_url`, then falls back to plain CSV. Explicit `imu` and
`gnss` paths can select uncompressed files. Reference files are optional and
fetched only when listed. The
[data-format reference](../docs/data-and-simulation.md) defines their schemas,
units, and reference-mount conversion.

The picker groups entries whose ID starts with `ios-` or label starts with
`iOS ` under **iOS recordings**. Other entries appear under
**UBX/reference datasets**. Reference files provide comparisons; `gnss.csv`
remains the receiver input. Only explicit **Reference prior** mode uses supplied
reference mounting to initialize the filter.

`?dataset=<id>` loads and evaluates that entry after fetching the manifest.
For example, open:

```text
http://localhost:8080/?dataset=ios-mixed-drive-reverse-parking-001&theme=dark
```

## Adding an iOS recording

Raw iOS sessions are `.motionfusion` JSON recordings. From the repository root,
convert and package a local recording with:

```bash
python3 scripts/package_ios_motionfusion_dataset.py \
  target/ios-raw-sessions/session.motionfusion \
  --dataset-id ios-new-drive \
  --title "iOS new drive" \
  --label "iOS new drive" \
  --description "Describe the recording and any known input limitations."
```

The script writes intermediate CSVs to `target/ios-web-replay/<dataset-id>/`,
packages compressed assets under `web/datasets/<dataset-id>/`, and updates
`web/datasets/manifest.json` plus `.github/datasets/generic-datasets.json`.
Commit the packaged replay inputs for normal hosted use, rather than the raw
session log. Check the intended contents before publishing recorded data.

`--force` replaces an existing package. `--no-update-web-manifest` and
`--no-update-ci-manifest` control which inventories are changed. iOS recordings
usually have no reference overlays unless those are produced separately.

Validate the package:

```bash
python3 scripts/test_package_ios_motionfusion_dataset.py
node scripts/validate_generic_datasets.mjs \
  --manifest .github/datasets/generic-datasets.json \
  --cache-dir .cache/generic-datasets \
  --work-dir target/generic-datasets
```

Serve `web/` and open the new dataset by its ID. See
[Dataset maintenance](../docs/development/datasets.md) for the full publishing
workflow.

## FPS benchmark

After building `web/pkg/`, run:

```bash
node scripts/benchmark_web_fps.mjs --scenario city_blocks --min-fps 55
```

The script needs Node.js 22 or newer and an installed Chrome, Chromium, or Edge
binary. Pass `--browser /path/to/chrome` if it is not in a standard location.
It has no npm package dependencies.

It serves `web/`, launches a browser with `?bench=1&scenario=...`, warms up, then
samples browser animation-frame and egui timing while moving the pointer. Use
`--activity none` for an idle measurement, `--json` for structured output, or
`--min-fps <n>` for a threshold. This measures rendering in that browser setup;
it is separate from filter-replay performance and target MCU timing.

## GitHub Pages artifact validation

CI assembles the visualizer at the artifact root and copies the generated
Sphinx documentation to `docs/`. Validate the staged site before upload:

```bash
node scripts/validate_pages_static.mjs \
  --site-dir target/pages-site --require-wasm --require-docs
```

The check covers relative WebAssembly paths, bundle presence and file headers,
the documentation entry point, dataset URLs, static-file availability, and
Pages-compatible content types. It also distinguishes the public generated
`config.js` from the optional local override. Static validation does not test
GPU initialization or interactive browser behavior; inspect the running page
for those checks.

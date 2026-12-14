# Maintaining the documentation

`docs/` is the source for the public Sphinx site. GitHub Pages serves it under
`/imu_gnss_fusion/docs/`; the evaluation app remains at the project root.

## Build and inspect

From the repository root:

```bash
python3 -m venv target/docs-venv
target/docs-venv/bin/python -m pip install -r docs/requirements.txt
npm ci
npm run render:elk-diagrams
target/docs-venv/bin/sphinx-build -W --keep-going -b html docs target/docs-html
python3 -m http.server 8099 --bind 0.0.0.0 --directory target/docs-html
```

The build treats warnings as errors. Inspect the home page, a formulation page,
and the demo guide in light and dark themes at desktop and phone widths. Follow
navigation, search, code-copy buttons, diagram links, and animation controls with
keyboard and pointer. Wide equations and tables may scroll within the article;
prose should not require horizontal scrolling.

To validate the assembled site, follow [the Pages build instructions](testing.md)
and run:

```bash
node scripts/validate_pages_static.mjs \
  --site-dir target/pages-site --require-wasm --require-docs
```

## Rebuild the formulation PDF

After changing `docs/navigation-filter-formulation.tex`, rebuild its downloadable
PDF from the same source. With [Tectonic](https://tectonic-typesetting.github.io/)
installed, run:

```bash
mkdir -p target/formulation-pdf
tectonic --outdir target/formulation-pdf docs/navigation-filter-formulation.tex
cp target/formulation-pdf/navigation-filter-formulation.pdf docs/
```

Inspect the rendered pages for clipped equations, broken references and awkward
page breaks before committing both files. Keep the derivation's assumptions and
the implemented policy explicit wherever they differ.

## Write from the source

Give each page a clear job: a first task, a practical guide, a reference, or an
explanation. Introduce the reader's goal, define terms as they become useful,
and connect each action to the result the reader should see. Use ordinary words
around established technical terms. Keep exact API identifiers and physical
units when they matter.

Use the current implementation and `navigation-filter-formulation.tex` together.
The [frames page](algorithms/frames.md) defines the notation used across the site:
`e`, `n`, `s`, and `c`; destination-source rotations; scalar-first Hamilton
quaternions; additive IMU corrections; and the paper's error signs. A mismatch
between source and formulation needs an explicit resolution, not a silent
change of convention in one page.

Before describing a refactor as current, check that it is on the documented
branch. Preserve the revision, settings, and results in historical performance
reports. Link background references where they explain a method; the main
reading path must stand on its own.

Keep existing page routes and useful heading anchors. Register each page once
in `index.md`, under the section that matches the reader's task. Update the
README, Rust API comments, demo guide, and adapters when their behavior changes.
Prefer a link to one maintained explanation over copying it into several pages.

## Maintain diagrams

The site starts in dark mode, while the theme control remembers a reader's
explicit choice. SVGs use the same dark canvas (`#0b1220`) and panel
(`#101a2c`) colors, with light primary (`#e6edf7`) and secondary (`#b8c4d8`)
text. Keep generated and hand-authored diagrams consistent with this palette;
do not add white canvases or a separate visual style for a new page.

Generated flow diagrams use the JSON files under `docs/assets/elk/`. Run
`npm run render:elk-diagrams` after changing their sources and commit both the
JSON and SVG output. Each SVG needs a descriptive title, useful alternative
text, and labels readable at article width. Explain the essential relationship
in the surrounding prose and provide a full-size SVG link for detailed figures.

The coordinate and startup diagrams are editable SVG source files under
`docs/_static/diagrams/`. They use the same notation as the formulation. Keep
physical axes and rotation directions exact; do not use generated artwork for
mathematical or architectural relationships.

## Refresh demo screenshots and animations

The native and browser apps share the Rust workspace renderer. The opt-in
capture sends real pointer and keyboard events through that renderer and checks
the resulting inspection state. It records two dark-theme walkthroughs:

| Scene | Data and initialization | Illustrated task |
| --- | --- | --- |
| `playback` | Urban short turn loop 001, automatic initialization; reference traces are used only for comparison. | Inspect a geographic route, pin and release time, and select a turn interval. |
| `synthetic` | A deterministic short turn scenario with low noise and an independent initial heading prior. | Compare known truth, show uncertainty, expand mount pitch, and inspect a turn. |

The synthetic fixture is defined in `visual_test.rs`; it is shorter than the
browser's built-in **City blocks** scenario. Keep that distinction in captions.
The playback map uses genuine provider tiles and retains their attribution.
Set a public Mapbox token to capture the dark style used by the hosted demo:

```bash
MAPBOX_ACCESS_TOKEN='pk.your-public-token' \
  cargo test -p fusion_tools --lib render_documentation_walkthrough --locked \
  -- --ignored --nocapture
```

A native graphics adapter is required; a software Mesa adapter is sufficient.
Without a token, the native app uses OpenStreetMap. Use Mapbox dark for the
published walkthrough and check that all visible tiles have loaded.

The capture writes posters and intermediate frames under `target/docs-media/`.
Set `IMU_GNSS_DOC_SCENE=playback` or `synthetic` to regenerate one scene.
`IMU_GNSS_DOC_FRAME_DIR` can move the intermediate frame directories to another
volume. For native networking failures, the ignored helper also accepts a local
tile transport through `IMU_GNSS_DOC_MAPBOX_TILE_ORIGIN`. Its source comment
defines the required Mapbox response format; keep tile content and attribution
unchanged, verify HTTPS at the upstream source, and keep the token out of files.

Encode each scene, then copy its accepted poster:

```bash
for scene in playback synthetic; do
  ffmpeg -y -framerate 8 \
    -i "target/docs-media/$scene/frame_%04d.png" \
    -vf 'palettegen=max_colors=256:stats_mode=diff' \
    -frames:v 1 -update 1 "target/docs-media/$scene-palette.png"
  ffmpeg -y -framerate 8 \
    -i "target/docs-media/$scene/frame_%04d.png" \
    -i "target/docs-media/$scene-palette.png" \
    -lavfi '[0:v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle' \
    -loop 0 "docs/_static/gifs/demo-$scene.gif"
  cp "target/docs-media/demo-$scene-dark.png" docs/_static/screenshots/
done
```

If using `IMU_GNSS_DOC_FRAME_DIR`, adjust the frame input paths above. Inspect
the initial layout, moving cursor, pin/release state, selected interval, and
expanded plot before accepting the GIFs. The pointer marker represents the
exact injected event position; it supplies the operating-system cursor missing
from an offscreen target.

These captures demonstrate the shared UI. They do not establish navigation
accuracy or browser compatibility. Browser startup, hosted loading, and worker
behavior need a browser check with working WebGL2 or WebGPU.

Use static posters with deliberate play controls (`docs-media.js`); do not
start animations automatically. Keep the written steps sufficient when motion
or JavaScript is disabled.

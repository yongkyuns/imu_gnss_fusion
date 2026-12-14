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

Generated flow diagrams use the JSON files under `docs/assets/elk/`. Run
`npm run render:elk-diagrams` after changing their sources and commit both the
JSON and SVG output. Each SVG needs a descriptive title, useful alternative
text, and labels readable at article width. Explain the essential relationship
in the surrounding prose and provide a full-size SVG link for detailed figures.

The coordinate and startup diagrams are editable SVG source files under
`docs/_static/diagrams/`. They use the same notation as the formulation. Keep
physical axes and rotation directions exact; do not use generated artwork for
mathematical or architectural relationships.

## Refresh demo screenshots and animation

The native and browser apps share the Rust workspace renderer. A deterministic
synthetic replay makes its controls reproducible without downloading map tiles.
The opt-in capture below sends pointer and keyboard events through that renderer,
checks pin/release behavior, and writes screenshots and animation frames:

```bash
cargo test -p fusion_tools --lib render_documentation_walkthrough --locked \
  -- --ignored --nocapture
```

It requires a native graphics adapter; a software Mesa adapter is sufficient.
Outputs are under `target/docs-media/`. Copy the accepted dark/light screenshots
to `docs/_static/screenshots/`, then encode the linked-inspection frames:

```bash
ffmpeg -y -framerate 8 \
  -i target/docs-media/linked-inspection/frame_%04d.png \
  -vf 'scale=1200:-1:flags=lanczos,palettegen=max_colors=128' \
  -frames:v 1 target/docs-media/palette.png
ffmpeg -y -framerate 8 \
  -i target/docs-media/linked-inspection/frame_%04d.png \
  -i target/docs-media/palette.png \
  -lavfi 'scale=1200:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5' \
  -loop 0 docs/_static/gifs/demo-linked-inspection.gif
```

Inspect the first frame, the moving cursor, the pinned time, and the resumed
pointer-following state before accepting the GIF. The guide labels these as
synthetic examples, not accuracy evidence or proof of browser compatibility.
Actual browser startup, hosted loading, and worker behavior need a browser
check with working WebGL2 or WebGPU.

Use a static poster with a deliberate play control (`docs-media.js`); do not
start animation automatically. Keep the written steps sufficient when motion
or JavaScript is disabled.

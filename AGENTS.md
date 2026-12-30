# Agent Notes

For this project, persistent project knowledge should be maintained using the
LLM-wiki structure at:

- `/Users/ykshin/Documents/Obsidian Vault/Agent/imu_gnss_fusion/index.md`

Before starting project behavior work, read the wiki index and the
relevant linked pages. When a finding should carry across future work:

- update the relevant maintained wiki page under
  `/Users/ykshin/Documents/Obsidian Vault/Agent/imu_gnss_fusion/pages/`
- append a short entry to
  `/Users/ykshin/Documents/Obsidian Vault/Agent/imu_gnss_fusion/log.md`
- preserve concrete evidence: command lines, dataset names, branch/commit IDs,
  metrics, and artifact paths
- mark uncertain items as hypotheses rather than facts

An archived raw note remains available:

- `/Users/ykshin/Documents/Obsidian Vault/Agent/imu_gnss_fusion.md`

Prefer promoting durable synthesis into the wiki instead of continuing to append
large unstructured sections to the archived note.

## Rank-two turn covariance research

The compact Schmidt gyro-turn profile is explicitly selectable through
`Config::rank_two_turn_baseline()` with the `schmidt-turn` feature.
The recorded-data reduced Y setting is 1.6878051e-5 rad²/s. It preserves
short-outage DR and covariance coverage while improving the garage
fixed-mount check. Road-transient undercoverage and persistent-axis
ambiguity remain open; weaker independent Y weighting can still
decrease long-duration Schmidt mounting covariance. The 1468–1471 s
garage jaggedness is primarily discrete lateral NHC position correction
and occurs on both main and rank two. The matched physical CoreS3 Motion
Tracker comparison of PR #35 against fusion main `872cf7a6` measured
46.59→56.57% one-core fusion duty and 31.18→16.70% stack headroom,
with zero late GNSS rejections, continuity resets or lane gaps. This
passes the measured playback minimum stack requirement with a warning
below 20%. The matched 20 Hz follow-up increases fusion duty to 67.94%
and total two-core utilization to 53.75%, retains 16.70% stack headroom
and zero gaps, rejections or resets. The common pseudo stride increases
both NHC and gyro-turn rate. See [physical results](docs/development/covariance-results.md#physical-cores3-runtime-comparison-2026-12-29),
[20 Hz comparison](docs/development/covariance-results.md#cores3-20-hz-nhc-rate-comparison-2026-12-29)
and [synthetic/recorded findings](docs/development/covariance-results.md#compact-rank-two-gyro-turn-observation-2026-12-29).

## Runtime optimization

The exact-path fast mechanization and turn qualification retain byte-identical
recorded traces, terminal covariances and acceptance outcomes across 36
matched lane/rate runs. Rank two uses covariance stride nine at its native
10 Hz pseudo cadence, with the existing duration cap and aided update flushes.
In 4,800 merged known-prior trials and 5,400 road-study trials, changing from
stride five to nine changes pointwise marginal coverage by at most one
percentage point and normalized joint NEES by at most 0.0081. All recorded
health and acceptance outcomes are preserved. Peak relative path separation
is 0.40 m on the already degraded Drive 6 primary lane (42.6 m predicted
position sigma at that point); the garage segment differs by at most 2 mm.
Physical CoreS3 10 Hz fusion duty is 56.57→51.65%, total CPU 46.43→42.84%,
stack headroom 16.70→17.04%, and IMU operations at least 15 ms 805→376.
Both lanes finish Running without gaps, late rejections or continuity resets.
The matched 20 Hz follow-up reduces fusion duty 67.94→64.94% and total CPU
53.75→51.53%, with the same 17.04% stack headroom, zero gaps, rejections
or resets. At 20 Hz the longer batch has little extra benefit. The original
full flash was restored and verified. The prior stack warning and
qualification of concurrent workloads and 50 Hz native rate remain open.
See [runtime optimization results](docs/development/covariance-results.md#runtime-fast-path-and-covariance-batching-2026-12-29).

## Documentation Tone

The public Sphinx documentation should read like technical reference material,
similar in tone to OpenIMU, PX4 EKF2, and Open Aided Navigation documentation.
When editing docs:

- keep wording concise, neutral, and formulation-focused;
- avoid promotional or competitive language;
- describe state definitions, measurement models, assumptions, limitations,
  configuration, and implementation differences directly;
- use accurate estimator terminology, especially around EKF, AHRS, INS, NHC,
  mount states, attitude, bias, observability, covariance, and priors;
- compare prior work by domain, sensor suite, state representation,
  measurement set, and modeling assumptions rather than by ranking projects;
- state limitations plainly, including ambiguity or observability limits, without
  overstating what the implementation can infer from IMU/GNSS alone.

## Web Visualizer GIF Capture

Use repo-local capture artifacts for README/docs GIFs. The workflow is
project-specific because the visualizer is an egui/WebGPU canvas and the docs
site copies assets from `docs/_static/`.

- Serve the current Pages artifact from the repo root, usually with:
  `python3 -m http.server 8099 --bind 0.0.0.0 --directory target/pages-site`.
  The raw web visualizer is commonly served on `8080` from `web/`, but README
  and docs captures should prefer `target/pages-site` when verifying final
  documentation paths.
- Install Playwright only in ignored scratch space when needed:
  `npm --prefix target/playwright-capture install playwright@1.60.0`.
- Launch Chromium headed with WebGPU flags. Ordinary headless Chromium may fail
  with `No suitable graphics adapter found`.
  Use `headless: false` and args
  `["--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]`.
- Capture frames into `output/playwright/<name>-frames/`. Keep reusable capture
  scripts under `target/*.mjs` unless the script is promoted into the repo.
- Prefer URL-driven setup for stable examples, for example
  `http://127.0.0.1:8080/?theme=dark&dataset=ios-mixed-drive-reverse-parking-001`.
  The `dataset` query auto-loads hosted manifest entries after the manifest is
  fetched.
- For tab/page switching inside the egui canvas, keyboard traversal is more
  reliable than synthetic mouse clicks. Focus `#visualizer_canvas`, press `Tab`
  until the page tabs are focused, then press `Enter` and advance with `Tab`.
  This avoids coordinate mismatch issues in headed WebGPU captures.
- Encode GIFs with ffmpeg palette generation to keep assets small:
  `ffmpeg -y -framerate 8 -i output/playwright/<frames>/frame_%04d.png -vf 'fps=8,scale=960:-1:flags=lanczos,palettegen=max_colors=128' output/playwright/<name>-palette.png`
  followed by
  `ffmpeg -y -framerate 8 -i output/playwright/<frames>/frame_%04d.png -i output/playwright/<name>-palette.png -lavfi 'fps=8,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5' -loop 0 docs/_static/gifs/<name>.gif`.
- After adding GIFs to docs, run:
  `.venv-docs/bin/sphinx-build -W --keep-going -b html docs target/docs-html`,
  sync to the Pages artifact if the local server is active, and run
  `node scripts/validate_pages_static.mjs --site-dir target/pages-site --require-wasm --require-docs`.

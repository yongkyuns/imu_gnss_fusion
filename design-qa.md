# Evaluation workspace design QA

Date: 2026-12-13

## Initial visual QA result

**final result: blocked**

The shared Rust UI has passed native rendering, interaction, correctness, and
build checks. The Product Design live-browser gate remains blocked: the supported
local preview service returned HTTP 403 with **Site Unavailable**, including on
one reload. Browser interactions and console errors for the rebuilt application
could not be inspected. This is recorded as an unverified gate, not an application
success. No deployment or merge had been performed at this initial checkpoint.

## Source and implementation evidence

- Selected direction: option 1, Route Workspace, revised to include simultaneous
  plots, toggleable uncertainty, shared layouts, and both themes.
- Source visual truth:
  `/workspace/scratch/acce8ee0a27d/generated_images/exec-c6008a47-138c-4e56-ab40-c500cdf5cc51.png`.
- Source image dimensions: **1487 × 1058** pixels. This is an illustrative design
  image, with no independent CSS size or device-pixel ratio.
- Native implementation: actual `App::update` output rendered through egui-wgpu
  using Mesa llvmpipe Vulkan, **1440 × 1024** and **1024 × 768** logical pixels,
  with pixels-per-point **1**.
- Committed implementation captures:
  `docs/_static/screenshots/eval-workspace-dark.png` and
  `docs/_static/screenshots/eval-workspace-light.png`.
- Additional test captures: `target/visual-qa/workspace-*.png`, including both
  themes, map-above-plots and beside-map layouts, both viewport sizes, and the
  real parking-lot figure-eight recording in a geographic view.
- Source and implementation images were presented together in the same visual
  comparison input in both the initial and revised review. The aspect ratios are
  effectively equal; comparison used proportional visual scale (1440/1487 for
  the source), without claiming a pixel-identical reproduction.
- State differences: the source depicts illustrative urban map data, open menus,
  and a visible recording panel. The implementation captures use real synthetic
  replay output or the bundled parking recording, with menus closed and the
  recording panel collapsed by default. Synthetic runs intentionally use a local
  east/north trajectory. These data differences are not treated as rendering bugs.
- Browser-rendered implementation screenshot: **unavailable**. The browser only
  rendered the preview service error. The existing published app was not used as
  evidence for the changed UI.

## Comparison history and fixes

### Initial native comparison

| Severity | Finding | Fix and verification |
| --- | --- | --- |
| P1 | Repeated stationary trajectory points produced nonfinite tessellation vertices. | Split at missing-data boundaries, remove adjacent repeated and screen-collapsed edges, retain singleton points. Geometry now passes all layouts/themes at both sizes. |
| P2 | Sensor-to-car arrow rendered as a missing-glyph box. | Use `Mount roll/pitch/yaw` panel titles. Revised captures contain no missing title glyph. |
| P2 | Full trace names and duplicated synthetic reference aliases obscured much of narrow charts. | Compact workspace-only source labels, stable original IDs, and suppression of verified identical aliases. Different reference data remains visible. |
| P2 | All headings inherited coral text, weakening hierarchy. | Neutral high-contrast headings; coral retained for actions and selection. Verified in both themes. |
| P2 | Nested chart frames added borders and consumed plot space. | Workspace uses its outer panel frame; detailed analysis pages retain their shared frame. |
| P2 | Recenter left small geographic recordings nearly invisible. | Fit visible route bounds on initial load and explicit recenter. Same-recording reruns preserve the viewport. |
| P2 | Grid fading also suppressed meaningful axis labels. | Truthful 1–2–5 ticks, independent label spacing, and precision based on the actual tick interval. Verified with heading, mount, selected-time, and fractional tick tests and revised captures. |

### Interaction and state review

- Selection and order persist across layouts. Plot menus support adding, hiding,
  reordering, and focusing panels; the plot dock scrolls independently of the map.
- Actual egui input-event tests exercise the uncertainty toggle, Layout menu,
  plot addition, Arrange movement, timeline pinning, and release with Escape or
  the Pinned button, including map focus.
- Missing signals now produce explanatory empty states instead of empty charts.
- Changing recordings clears stale cursor state. Opening the interval popup alone
  does not change the interval.
- Applied configuration includes input descriptions. Draft controls do not relabel
  an older result. Replay failures reveal details and keep the last result visible.
- Explicit unpin clears the shared cursor even when no plot dock is visible.

## Required fidelity surfaces

| Surface | Assessment |
| --- | --- |
| Fonts and typography | Existing egui proportional/monospace families are retained for native/web consistency. Body sizes are 14–15 px, compact legends 13 px, and the application heading 19 px. The unsupported arrow was removed. Final labels, units, and numbers are readable at the tested sizes. The mock's exact typeface and icon artwork are not imported as interface assets. |
| Spacing and layout | Large primary map, subordinate simultaneous plots, compact header, optional recording panel, and persistent timeline preserve the selected hierarchy. Duplicate frames were removed. At 1024 px the beside-map layout keeps a usable plot column; narrower layouts stack. |
| Colors and tokens | Central light/dark palettes provide neutral surfaces, high-contrast text, coral actions, and stable series colors. Uncertainty fills are translucent and render behind curves. Source visibility changes do not reassign colors. Theme role contrast is regression-tested. |
| Image and asset quality | Captures contain actual plots and paths from replay data. No generated curve, map screenshot, or illustration replaces live data. Geographic route overlays, interval emphasis, fit, and cursor were rendered, but Carto tile textures were unavailable during capture, so basemap visual verification remains incomplete. |
| Copy and content | Workspace, Plots, Layout, Layers, Recording, Configure, and Inspect update describe their actions. Navigation-filter terminology is used for the user-facing estimator label. Missing-data and modeled-uncertainty explanations are available on demand. |

Full-resolution captures made the relevant typography, legend labels, plot units,
and panel boundaries readable in the combined comparison. Separate raster crops
were not needed to identify or recheck the reported findings. The geographic
capture supplied the focused evidence for route fitting, cursor, selected interval,
axis labels, and covariance fill; it does not establish basemap availability.

## Verification

Passed on the initial implementation source:

- `cargo fmt --all -- --check`.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`.
- `cargo test --workspace --locked`: **199 passed, 0 failed, 3 ignored**.
  The three opt-in timing/render tests were also executed separately.
- Native finite-geometry checks: three layouts, two themes, two viewport sizes.
- Actual egui pointer/keyboard interaction test.
- Covariance-coordinate tests, quaternion finite differences, NED basis rotation,
  angle wraps/singularities, independent sampling, long recordings, missing-data
  transport, and cache invalidation.
- Native offscreen screenshots of both synthetic and recorded trajectories.
- WASM release build, matching wasm-bindgen packaging, and static artifact validation.
- `sphinx-build -W --keep-going -b html docs target/docs-html`.

Long-recording band preparation was measured with 360,000 mean and sigma samples
(one hour at 100 Hz), in the unoptimized native test profile: initial preparation
349.377 ms, unchanged-range cache reuse 0.003210 ms/call averaged over 100 calls,
and a new 30-second interval 10.736 ms. These measure the geometry factory, not
complete frame time or a release-build performance guarantee. Idle 60 Hz redraws
were removed; the point budget no longer changes with measured idle frame rate.

## Remaining gates

- [ ] Open the rebuilt application in a browser with working graphics and preview access.
- [ ] Exercise loading a recording, rerunning, plotting, layout changes, interval selection,
      theme changes, and uncertainty toggling in that browser; inspect its console.
- [ ] Verify geographic basemap tiles in both themes with the route overlay.

The initial implementation was opened as a draft with these live-browser checks
outstanding. Exact mock iconography is a possible later refinement, not a
functional substitute or a required new dependency.

## Follow-up release review

The user subsequently requested review, merge, and publication. The local-preview
access limitation remains recorded above; live verification will target the
published GitHub Pages build. Publication and subsequent browser verification are
tracked in [PR #6](https://github.com/yongkyuns/imu_gnss_fusion/pull/6).

Independent review identified three additional behavior regressions:

- A local plot hover could override that plot's pinned cursor line while the map
  and inspector retained the pinned time.
- The first browser replay-output sampling pass could hide a short original IMU
  gap before the transport reduction had a chance to preserve its boundary.
- Replacing a staged CSV with different content of the same filename and size
  could leave the changed-settings indicator unset.

The release revision addresses these with shared pinned-cursor precedence,
original-cadence gap preservation before output thinning, and a cached CSV content
identity in the applied-input snapshot. Each has focused regression coverage.

A subsequent browser check of the previously deployed application also exposed
an external provider failure: CARTO raster tiles displayed **API key required**.
[CARTO's current documentation](https://carto.com/basemaps/apikey/) confirms that
keyless requests no longer provide a usable basemap. The release revision uses
the built-in OpenStreetMap source by default, with visible provider attribution,
identifiable native requests, persistent HTTP caching, and a restrained dark-mode
shade before route overlays. Optional Mapbox styling remains available. The
[OpenStreetMap tile policy](https://operations.osmfoundation.org/policies/tiles/)
was checked for the default provider configuration. This provider correction is
covered by configuration and painted-attribution checks; the published build
still requires the live map verification listed above.

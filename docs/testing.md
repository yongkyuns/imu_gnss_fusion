# Testing

Run the workspace checks:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --workspace --locked
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
```

## Coarse alignment regression

The named **Coarse alignment convergence regression** CI step runs on Linux and
macOS:

```bash
cargo test -p sensor_fusion --test align_api --locked
cargo test -p fusion_tools --test align_robustness --locked -- --nocapture
```

The recorded-data regression reads the committed `imu.csv.gz`, `gnss.csv.gz`,
and `reference_mount.csv.gz` files in `web/datasets/`. It sends only IMU and GNSS
samples through the public `SensorFusion` API. The reference mount is used only
for comparison, never initialization or estimation. The test extends the
navigation handoff delay beyond the recording so that it exercises coarse
alignment without running the navigation EKF.

For each recording, estimates are compared with time-matched reference rows
over the complete final 30 seconds. This excludes the recorded reference's own
initialization, which includes zero seed rows in several datasets. The test
requires at least 50 comparisons, finite errors, mount quaternion error at most
5 degrees, and down-axis tilt error at most 3 degrees. Recorded references are
reference-system estimates, not sensor-independent ground truth. These limits
are regression bounds for the selected recordings, not general accuracy claims.

The baseline was measured at commit `3d4f45d`; the cleanup uses the same CSVs and
default alignment parameters. Readiness deadlines are explicit per recording
because usable gravity and turn observations occur at different times. For
`mixed-road-long-drive-large-mount-002`, initialization first succeeds around
2151 seconds and the first accepted turn is around 2243 seconds; its deadline
therefore cannot be a fixed fraction of total recording length.

| Recording | Ready by (s) | Ready baseline → cleanup (s) | Maximum mount error baseline → cleanup (deg) | Maximum tilt error baseline → cleanup (deg) |
| --- | ---: | ---: | ---: | ---: |
| `urban-short-turn-loop-nominal-001` | 60 | 39.418 → 36.918 | 2.501 → 2.519 | 1.254 → 1.325 |
| `urban-short-turn-loop-nominal-002` | 45 | 21.979 → 21.979 | 2.266 → 2.005 | 1.145 → 1.146 |
| `urban-long-turn-loop-nominal-001` | 60 | 38.000 → 28.000 | 2.132 → 2.087 | 2.025 → 2.020 |
| `urban-mixed-turns-nominal-001` | 150 | 106.807 → 102.807 | 2.318 → 2.016 | 1.409 → 1.385 |
| `parking-lot-figure8-nominal-001` | 60 | 29.342 → 29.842 | 3.119 → 2.561 | 0.416 → 0.416 |
| `urban-stop-go-large-mount-001` | 240 | 188.000 → 185.500 | 4.929 → 3.825 | 1.618 → 0.958 |
| `mixed-road-long-drive-large-mount-001` | 150 | 106.000 → 88.000 | 2.149 → 2.352 | 2.053 → 2.096 |
| `mixed-road-long-drive-large-mount-002` | 2500 | 2478.458 → 2404.458 | 1.412 → 1.103 | 0.982 → 1.071 |
| `covered-parking-urban-drive-gnss-outage-001` | 450 | 382.500 → 363.000 | 0.789 → 1.038 | 0.629 → 0.676 |

The supplemental synthetic mount sweep retains its bounds: coarse readiness
before 130 seconds, final quaternion error below 2 degrees, and a covariance
consistency check across nine mounting orientations. Core API tests verify that
gravity is used only for initialization, straight-line acceleration observes
yaw without tightening tilt, and turn-gyro NHC corrects an erroneous gravity
seed for a sensor mounted sideways. The baseline fails the gravity-only
initialization invariant and leaves 4.679 degrees of tilt error in the sideways
test; the cleanup passes both, including the sideways test's 0.2-degree bound.

Validate hosted generic datasets:

```bash
node scripts/validate_generic_datasets.mjs \
  --manifest .github/datasets/generic-datasets.json \
  --cache-dir .cache/generic-datasets \
  --work-dir target/generic-datasets \
  --smoke-profile
```

Build and validate the Pages artifact locally:

```bash
python -m pip install -r docs/requirements.txt
npm ci
npm run render:elk-diagrams
sphinx-build -W --keep-going -b html docs target/docs-html

rm -rf target/pages-site
mkdir -p target/pages-site
rsync -a \
  --exclude local-config.js \
  --exclude pkg/ \
  --exclude docs/ \
  web/ target/pages-site/

cargo build -p fusion_tools --bin visualizer --release --target wasm32-unknown-unknown --locked
wasm-bindgen --target web --out-dir target/pages-site/pkg \
  target/wasm32-unknown-unknown/release/visualizer.wasm

mkdir -p target/pages-site/docs
rsync -a target/docs-html/ target/pages-site/docs/
touch target/pages-site/.nojekyll
```

CI assembles the full static artifact under `target/pages-site` and validates it with:

```bash
node scripts/validate_pages_static.mjs \
  --site-dir target/pages-site \
  --require-wasm \
  --require-docs
```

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
requires a gravity seed within 2 seconds of the first IMU sample, at least 50
tail comparisons, finite errors, mount quaternion error at most 5 degrees, and
down-axis tilt error at most 3 degrees. Recorded references are
reference-system estimates, not sensor-independent ground truth. These limits
are regression bounds for the selected recordings, not general accuracy claims.

The old-main baseline was measured at commit `3d4f45d`; the final cleanup uses
the same CSVs and default alignment parameters. The accuracy limits and
recording-specific readiness deadlines have not been relaxed. Readiness
deadlines remain explicit because useful turn observations occur at different
times. Gravity initialization is now an elapsed one-second hypothesis; it no
longer waits for a fixed sample count or a stationary-looking EMA. In
`mixed-road-long-drive-large-mount-002`, this changes the seed time from about
2151 seconds to 0.939 seconds. The first accepted turn occurs at 905.958
seconds, and the filter becomes ready at 2340.958 seconds. A prompt seed alone
does not establish mount observability.

| Recording | Ready by (s) | Ready baseline → cleanup (s) | Maximum mount error baseline → cleanup (deg) | Maximum tilt error baseline → cleanup (deg) |
| --- | ---: | ---: | ---: | ---: |
| `urban-short-turn-loop-nominal-001` | 60 | 39.418 → 39.918 | 2.501 → 2.069 | 1.254 → 1.325 |
| `urban-short-turn-loop-nominal-002` | 45 | 21.979 → 23.979 | 2.266 → 1.679 | 1.145 → 1.146 |
| `urban-long-turn-loop-nominal-001` | 60 | 38.000 → 32.500 | 2.132 → 2.034 | 2.025 → 2.020 |
| `urban-mixed-turns-nominal-001` | 150 | 106.807 → 104.307 | 2.318 → 2.199 | 1.409 → 1.385 |
| `parking-lot-figure8-nominal-001` | 60 | 29.342 → 34.342 | 3.119 → 1.949 | 0.416 → 0.416 |
| `urban-stop-go-large-mount-001` | 240 | 188.000 → 189.500 | 4.929 → 2.453 | 1.618 → 0.958 |
| `mixed-road-long-drive-large-mount-001` | 150 | 106.000 → 107.000 | 2.149 → 2.178 | 2.053 → 2.096 |
| `mixed-road-long-drive-large-mount-002` | 2500 | 2478.458 → 2340.958 | 1.412 → 4.936 | 0.982 → 2.049 |
| `covered-parking-urban-drive-gnss-outage-001` | 450 | 382.500 → 364.000 | 0.789 → 0.975 | 0.629 → 0.676 |

### Initialization and covariance invariants

The one-second seed integrates raw specific force in time, interpolating the
last interval to the exact window endpoint. It assumes gravity dominates this
short mean and retains the broad 10-degree tilt prior. Across these nine logs,
the first-second mean-force norms are 9.776–9.976 m/s²; the corresponding down
directions differ from the mature reference by 1.01–4.93 degrees. This supports
using the mean as an initial hypothesis in these recordings, rather than
claiming the vehicle is stationary. Subsequent tilt information comes only
from turn-gyro NHC.

The public API rate regression covers IMU rates of 10, 20, 25, 50, 100, and
200 Hz crossed with GNSS rates of 0.5, 1, and 5 Hz. It starts the vehicle in
motion with zero-mean gyro vibration and requires initialization after one
elapsed second, within one IMU sample. A separate gap regression proves that
pre-gap specific force cannot contaminate a new seed. Helper tests cover
nonuniform sampling, an interval straddling the exact endpoint, backwards
time, non-finite samples, and a degenerate mean.

The yaw covariance update retains tilt/yaw correlations and treats uncertain
tilt as a persistent state. A unit regression repeats the same horizontal
force direction 1000 times and checks the analytical unresolved yaw-variance
floor: repeated windows can reduce white observation noise but cannot average
away the same unknown tilt. Additional tests check the full angle Jacobian
by finite differences, covariance transport after yaw correction, and the
zero yaw gain of the turn update.

The supplemental synthetic mount sweep retains its bounds: coarse readiness
before 130 seconds, final quaternion error below 2 degrees, and a covariance
consistency check across nine mounting orientations. Core API tests verify that
gravity is used only for initialization, straight-line acceleration observes
yaw without tightening tilt, and turn-gyro NHC corrects an erroneous gravity
seed for a sensor mounted sideways. The baseline fails the gravity-only
initialization invariant and leaves 4.679 degrees of tilt error in the sideways
test; the cleanup passes both, including the sideways test's 0.2-degree bound.

### Long-drive limitation and accuracy tradeoff

The earlier seed exposes the simple planar-turn model to much more of
`mixed-road-long-drive-large-mount-002`. This improves time to readiness but
increases the mature-tail mount discrepancy from 1.412 to 4.936 degrees, close
to the unchanged 5-degree regression limit. The tilt discrepancy increases
from 0.982 to 2.049 degrees. Passing this regression does not imply improved
accuracy on every recording.

The raw recording starts at about 26.4 m/s. Over its first second, the norm of
the mean gyro vector is about 0.596 degrees/s, whereas the mean of individual
gyro norms is about 1.14 degrees/s. The old EMA-of-norm stationarity gate could
therefore reject a usable gravity hypothesis because of vibration. Once the
new seed is available, a different limitation becomes visible in weak turns.
Transforming the raw gyro window means into the vehicle frame with the
time-matched recorded reference mount gives the following diagnostic values.
Only windows accepted by the existing GNSS-course and gyro excitation tests
are counted in the turn rows; the first-second row uses the mature mount
reference because the recorded reference itself is still initializing.

| Recording interval (s) | Windows | Mean GNSS course rate (deg/s) | Mean vehicle gyro `[x, y, z]` (deg/s) |
| --- | ---: | ---: | --- |
| First second | — | — | `[-0.315, 0.356, -0.359]` |
| Accepted turns before 1000 | 3 | 2.170 | `[-0.424, 0.222, 1.776]` |
| Accepted turns 1000–1500 | 37 | -2.420 | `[-0.202, 0.491, -2.695]` |
| Accepted turns 1800–2243 | 2 | — | `[-0.230, 1.129, -2.302]` |
| Accepted turns 2243–2400 | 66 | — | `[-0.198, 0.393, -0.808]` |

All 37 accepted turns in the 1000–1500-second interval have the same sign. A
persistent transverse component near 0.5 degrees/s against a yaw rate near
2.7 degrees/s can resemble approximately 10 degrees of mount tilt to this
model. The estimator reaches about 7.25 degrees of reference-relative tilt
error during the drive before later mixed-sign turns reduce it; 29 of the
66 accepted turns at 2243–2400 seconds have positive course rate. These data
are consistent with unestimated gyro bias and/or nonplanar vehicle motion;
the reference CSVs do not independently distinguish those causes.

The model currently assumes negligible vehicle roll/pitch rates during
accepted turns and has no coarse gyro-bias state. A bias estimator would be a
separate model change. No bias subtraction, stronger empirical turn gate,
reference change, or relaxed bound was introduced here. A diagnostic run
that applied turn tilt before yaw worsened the same tail error to 5.006
degrees; the retained update order remains yaw followed by turn tilt.

## OAN convention migration verification

The native sensor/car and left-error migration preserves the physical coarse
estimator. All nine recorded-data readiness, quaternion-error, and tilt-error
metrics match the cleanup values above at the reported three decimal places.
The committed reference CSVs, readiness deadlines, and accuracy limits remain
unchanged. The nine synthetic mounting cases also retain their existing bounds.

The convention regressions check the complete 18-column error transition and
15-column noise-input matrices by finite differences, along with the direct
car-velocity observation Jacobian. Nonidentity sensor and mounting rotations
exercise $q_{nc}=q_{ns}*q_{cs}^{-1}$ and the derived car-attitude covariance,
including sensor-attitude/mount cross terms. Both quaternion injections use
left destination-frame errors; reset tests check the corresponding positive
skew Jacobians and their action on full covariance cross terms. A restricted
GNSS-velocity gain regression also checks that a zero mounting gain cannot
shrink mounting variance, while navigation variance and cross terms receive
the Joseph update from the actual gain.

FFI tests distinguish native sensor attitude from the derived car attitude
used by navigation displays. Saved-mount XCTest regressions use asymmetric
quaternions to check one-time legacy QBV-to-QCS conjugation, preservation of
save time and enabled state, native-format precedence, repeated loading, and
clearing both key sets. Swift/Xcode execution belongs to the existing iOS CI
job; the Linux development host does not provide those tools.

The motion-consumer regressions also distinguish specific force from kinematic
acceleration. A balanced bank retains the expected zero passenger side-load
without suppressing the nonzero kinematic lateral acceleration. The mobile
stationary-bank test uses a nonidentity sensor mount and correction offsets;
gravity alone must not classify constant-speed travel as rough-road motion.

## Dataset and Pages validation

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

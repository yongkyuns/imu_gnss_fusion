# Testing

Run the workspace checks:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --workspace --locked
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
```

## Navigation mathematics and behavior

The [covariance consistency campaign](development/covariance-consistency.md)
tests reported uncertainty against independent synthetic truth. It reports
state and block NEES, marginal coverage, innovation structure, and explicit
failure counts through the existing evaluation tool:

```bash
cargo run -p fusion_tools --release --bin visualizer --locked -- \
  --consistency-suite --consistency-cases all --consistency-runs 500 \
  --profile-only --consistency-output target/covariance-consistency
```

These statistical experiments complement trajectory accuracy and mathematical
checks. The guide explains which scenarios have matched noise, which contain
deliberate model errors, and how pointwise confidence differs from qualification
of an entire campaign.

```bash
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/verify.py --check --report target/navigation-validation.json
cargo test -p sensor_fusion --test navigation_theory --locked
cargo test -p sensor_fusion --locked
cargo test -p sensor_fusion --no-default-features --features portable-math --locked
cargo test -p sensor_fusion --all-features --locked
```

The independent reference differentiates the equations with SymPy. Rust tests
compare the production single-precision prediction, measurement, dense timing
and reset Jacobians, then compare complete correlated joint updates. Synthetic
scenarios check observable and unobservable directions, joint correlated
corrections, rate scaling and finite-aperture error, clock drift chronology, outage/recovery,
rejection and transactional failures.

These are independent model and behavioral checks, not tests that merely compare
a function to a duplicate implementation. The mathematical report is a CI
artifact; ordinary Cargo runs need only the committed fixture. See
[](development/symbolic-validation.md) for regeneration and interpretation.

Check the sparse constraint schedule separately:

```bash
cargo test -p sensor_fusion --test pseudo_cadence --locked
```

These tests cover the default stride of 10, GNSS updates between and at scheduled
constraint epochs, per-family eligible-duration resets, and cadence rollback
after a failed step. A constant-turn case with zero IMU/process noise checks
independent constraint information at equal eligible duration for strides 1, 2,
10, and 20. It does not establish identical trajectories for arbitrary motion;
see [the cadence approximation](algorithms/navigation-filter.md#noise-and-rate-semantics).

The committed recordings have a separate release-mode gate:

```bash
cargo test -p fusion_tools --release --test navigation_recorded --locked \
  -- --ignored --nocapture
```

It requires all nine recordings to initialize and complete with the demo
defaults, retaining every raw aperture for prediction and applying constraints
at the configured cadence. Covered parking and slow stop/go
have additional position, velocity, moving-attitude, GNSS acceptance and
mounting-tilt limits. Their initialization and updates use no reference data.

A separate controlled local-convergence test supplies each mature reference
installation with the same 5-degree roll perturbation. That supplied-prior
experiment protects local mounting-tilt behavior under the full joint gain;
it does not establish automatic acquisition. References in all these tests are
another system's estimates, not independent field truth. The experiments and
measured limits are described in
[](development/symbolic-validation.md).

Host profiling is opt-in:

```bash
cargo test -p sensor_fusion --release --test navigation_theory \
  profile_navigation_runtime -- --ignored --nocapture
```

It reports type sizes and elapsed host time with constraint stride 1, so its
aided workload evaluates constraints on every interval rather than using the
default stride of 10. It does not measure target MCU flash, stack or latency.
Numerical correctness and host resource checks do not
establish field tuning; representative sensor/vehicle characterization remains
required.

Component, output and WebAssembly profiles are also reproducible:

```bash
cargo run -p sensor_fusion --release --features std --example navigation_kernel_profile
cargo run -p sensor_fusion --release --features std --example navigation_output_profile
cargo build -p sensor_fusion --release --features std,portable-math --example navigation_wasm_profile \
  --target wasm32-unknown-unknown
node tools/navigation_validation/profile_wasm.mjs \
  target/wasm32-unknown-unknown/release/examples/navigation_wasm_profile.wasm
```

Navigation CI runs both math backends and their additive feature combination,
rejects a build without a selected backend, and checks that the default core
dependency graph contains no portable `libm` crate. It builds the explicit
`portable-math` fallback on Cortex-M and retains
these release profiles with the independent mathematical report. Timing on a
shared runner is an observation, not a fixed pass/fail latency budget. Numerical
agreement, recording accuracy and finite-result checks remain required gates.

## Data and site checks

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

cargo build -p fusion_tools --bin visualizer --release --features portable-math --target wasm32-unknown-unknown --locked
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

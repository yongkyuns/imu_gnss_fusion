# Symbolic and theoretical validation

`tools/navigation_validation` is a host-side mathematical reference. It adds no
production dependency and does not generate runtime Rust. The production model
uses hand-derived sparse analytic operations in `f32`; the reference uses
independently differentiated SymPy expressions evaluated in double precision.

## Run the checks

```bash
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/verify.py --check --report target/navigation-validation.json
cargo test -p sensor_fusion --test navigation_theory --locked
```

`--check` reconstructs the model, regenerates expected values in memory and
checks the committed fixture. Ordinary Cargo tests read the checked-in fixture
and do not need Python. After an intentional formulation change, `--write`
regenerates the fixture; review the equations and changed values before accepting
it. Updating expected numbers alone does not validate a model change.

## Independent derivatives

SymPy differentiates the nominal dynamics, quaternion normalization and
left-error lift, effective J2 gravity, every measurement model, and the full
three-dimensional rotation reset. The reference applies the chain rule through
the Euler stage, Heun prediction, dense trajectory, integrated constraints and
delayed GNSS map.

The fixture covers varied ECEF locations, rotations, bias corrections, lever
components and interior/boundary observation epochs. Production tests compare
all transition, input and observation matrices. ECEF position uses an absolute
metre error bound; an Earth-sized relative tolerance would conceal local error.
Small gravity-gradient entries have a separate dimensioned tolerance.

Complete joint-update cases include correlated accelerometer/gyro noise,
receiver position/velocity correlation, bias/clock drift correlation and a
GNSS epoch inside an aperture. The reference solves the full accepted innovation
system in double precision and compares the joint correction and reset
covariance against the production UDU path. Explicit considered parameters keep
whole mean rows fixed while retaining their uncertainty and cross-covariances.
Both lifecycle phases produce the same correction and covariance bit for bit.

A closed-form conditional example checks indirect information: two coordinates
have unit prior variances and cross-covariance 0.8. Observing only the second
with independent noise variance 0.25 gives the first coordinate gain 0.64 and
posterior variance 0.488, despite its zero direct observation sensitivity.
Explicitly considering the first coordinate instead preserves its unit marginal
variance. An independent third coordinate keeps its variance of 2.

## Theoretical comparisons

The suite checks the following expectations:

- Heun order two against an independent high-accuracy continuous solution,
  above the single-precision roundoff limit.
- Direct mounting-tilt sensitivity and covariance-mediated correction of other
  estimated coordinates by qualified turn observations.
- Identical numerical updates across lifecycle phases, with no measurement-type
  gain masks; explicitly considered means remain fixed.
- No rear-distance information in straight motion and no antenna-height
  velocity sensitivity in a pure yaw turn with a vertical lever.
- Physical-duration scaling of white constraint information.
- The finite-aperture position-noise remainder rather than a false claim of
  exact sampling-rate invariance.
- Clock-offset sign, and unobserved clock drift after an interior receiver epoch.
- Covariance growth through GNSS outage and information recovery afterward.
- Observation rejection, duplicate/invalid input handling and atomic updates.
- Positive covariance directions across large single-precision dynamic range.
- Common-noise correlation and invariance under semantic row permutation.

The `Navigation mathematics and synthetic scenarios` CI job runs these checks
and retains the comparison report. The normal Rust jobs run the production tests
as part of workspace validation.

These tests validate equations, numerical behavior and explicitly constructed
scenarios. They do not establish actual noise tuning, road applicability,
global mounting convergence or embedded execution cost.

## Finite-precision regressions

Focused runtime checks distinguish unrepresentable results from avoidable
intermediate overflow. UDU marginal tests combine large unit-upper entries with
small diagonal pivots whose weighted covariance remains finite. Output-variance
projection retains cancellation between correlated state errors in square-root
columns rather than subtracting rounded dense covariance entries.

Quaternion-normalization derivatives are compared with a double-precision
reference under finite scales from $10^{-30}$ to $10^{30}$. A separate
large-input regression checks the yaw-equivariance of the nonlinear prediction:
finite intermediate quaternion magnitudes must not silently collapse its
attitude derivative to zero. These tests exercise numerical range; they do not
establish physical vehicle operation at those extreme inputs or replace the
model's motion and sampling assumptions.

## Recorded local-prior regression

The separate release-mode gate replays all nine committed reference recordings:

```bash
cargo test -p fusion_tools --release --test navigation_recorded --locked \
  -- --ignored --nocapture
```

This experiment supplies a known installation prior. It takes the final mature
reference mounting estimate, converts the historical FLU convention to the
runtime FRD `q_cs`, and applies the same left correction of **+5 degrees about
the car roll axis** in every recording. Initial sensor attitude uses the
unperturbed installation and recorded car attitude; initial position and
velocity also come from the reference. The diagonal prior uses the configured
standard deviations, with the two mounting-tilt standard deviations set to
10 degrees. The noise intensities and innovation gates are unchanged.

The test uses the full accepted joint gain: GNSS and qualified gyro-turn
observations can correct every correlated estimated coordinate. The coarse
alignment designation is lifecycle metadata. Rear-axle constraints are disabled.
Delay, antenna height and rear-axle distance are explicitly considered parameters
with fixed zero means for this experiment; their prior uncertainty remains in
the model. Their estimation is tested separately by the mathematical suite.

Turn applicability is an offline label from each GNSS window. It requires
mean horizontal speed above 3 km/h, absolute course rate above 2 degrees/s,
and time-mean raw gyro magnitude above 2 degrees/s; windows longer than one
second are excluded. Every raw IMU aperture is retained. Observation
applicability selects valid likelihoods; it does not mask their state updates.

Across 748,435 raw apertures, all nine recordings passed the same 3-degree
final-window tilt limit. Each recording contains 60 reference comparisons over
its final 30 seconds, at least one accepted turn and a final tilt discrepancy
smaller than the initial 5 degrees. All nine also produce turn-derived
corrections outside mounting tilt. The phase-invariance and explicit
considered-parameter checks pass.

| Recording | Maximum final-window tilt discrepancy, degrees |
| --- | ---: |
| `urban-short-turn-loop-nominal-001` | 1.037 |
| `urban-short-turn-loop-nominal-002` | 0.451 |
| `urban-long-turn-loop-nominal-001` | 2.341 |
| `urban-mixed-turns-nominal-001` | 1.394 |
| `parking-lot-figure8-nominal-001` | 0.341 |
| `urban-stop-go-large-mount-001` | 1.793 |
| `mixed-road-long-drive-large-mount-001` | 1.833 |
| `mixed-road-long-drive-large-mount-002` | 0.993 |
| `covered-parking-urban-drive-gnss-outage-001` | 0.613 |

The reference outputs are estimates from another system, rather than
independent field ground truth. The retrospective installation prior makes
this a controlled local convergence regression. It does not establish cold
capture from an arbitrary installation, full mounting-yaw observability, or
absolute field accuracy. Full quaternion discrepancy is reported for context
but is not the tilt acceptance criterion.

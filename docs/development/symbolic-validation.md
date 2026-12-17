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
covariance against the production joint update. Explicit considered parameters keep
whole mean rows fixed while retaining their uncertainty and cross-covariances.
Both lifecycle phases produce the same correction and covariance bit for bit.

A closed-form conditional example checks indirect information: two coordinates
have unit prior variances and cross-covariance 0.8. Observing only the second
with independent noise variance 0.25 gives the first coordinate gain 0.64 and
posterior variance 0.488, despite its zero direct observation sensitivity.
Explicitly considering the first coordinate instead preserves its unit marginal
variance. An independent third coordinate keeps its variance of 2.

### Mount acquisition and the GNSS seed

Streaming tests check a supplied mount, stationary data with unknown yaw,
and acquisition of an inverted mount during forward acceleration. The
fixture compares the initial attitude to analytic truth and checks that both
modes use the configured diagonal covariance and zero initial corrections.
The recorded test below evaluates the same default startup on measured data.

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

The reference-model comparisons use stride 1 to check the physical likelihood
at each interval. Separate `pseudo_cadence` tests check the sparse schedule,
per-family eligible duration, joint correction with coincident GNSS, and rollback
of a failed step. Their constant-turn information test isolates independent
constraint noise; it does not claim full sampling-rate invariance when dynamics,
shared sensor noise, or observation gates change. See
[constraint cadence and noise scaling](../algorithms/navigation-filter.md#noise-and-rate-semantics).

The `Navigation mathematics and synthetic scenarios` CI job runs these checks
and retains the comparison report. The normal Rust jobs run the production tests
as part of workspace validation.

These tests validate equations, numerical behavior and explicitly constructed
scenarios. They do not establish field noise tuning, all road conditions,
global convergence for untested motion or embedded execution cost. The
[raw-noise characterization](recorded-noise-profile.md) and recorded replay
experiments below provide separate evidence about the committed datasets.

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

## Recorded default startup and tracking

The release-mode recorded gate runs the same public facade and
`Config::default()` used by the demo. Every raw IMU aperture and receiver fix
is retained for prediction or its own observation epoch; vehicle constraints
use the configured stride. Reference outputs are loaded separately for comparison and never
supply initialization or a filter update.

All nine recordings must initialize and complete without a runtime error.
This is a numerical and lifecycle check, not an assertion that every trajectory
meets the same accuracy limit or every receiver observation is valid.

Two recordings additionally protect full tracking accuracy:

- `covered-parking-urban-drive-gnss-outage-001`: inverted mounting, zero legacy
  course at rest, startup, position/velocity/attitude tracking, the long GNSS
  outage and GNSS acceptance after it.
- `urban-stop-go-large-mount-001`: a quiet interval followed by slow creeping
  before useful acceleration. Initialization must preserve the gravity estimate
  while restarting the matched velocity span, then continue tracking through
  the drive.

The assertions check plausible startup corrections, acquisition before the
useful drive has passed, finite usable navigation, metre-scale position and
velocity agreement, moving heading/attitude agreement, GNSS acceptance and
final mounting tilt. The covered-parking test reports outage discrepancy
separately; it does not pretend the reference estimate is an independent field
truth. Reference gaps are excluded from comparisons while all filter input
continues to be processed. Attitude comparison requires motion because several
recorded reference attitudes are unreliable near rest.

Synthetic streaming tests also require stationary gyro noise to produce no
turn-derived mounting information, sustained planar rotation to produce useful
tilt information, and a rejected position block to remain visible in health
when velocity and later IMU updates are accepted.

### Default startup results

The covered-parking recording initializes at 227.5 s. Its first receiver
outage extends from 1122.5 s to 1250 s. The first accepted fix takes effect at
1250.487 s. Discrepancies below are relative to the recorded reference.

| Covered parking comparison | Result |
| --- | ---: |
| Horizontal position RMS, 300–1122.5 s | 1.43 m |
| Vertical position RMS, 300–1122.5 s | 2.28 m |
| 3D velocity RMS, 300–1122.5 s | 0.44 m/s |
| First outage horizontal RMS | 6.20 m |
| First outage maximum horizontal discrepancy | 18.19 m |

The stop/go recording initializes at 163.5 s after slow creeping. All nine
default streams initialize and reach their final physical IMU epoch
without a runtime error. The long-drive-002 recording begins in motion
and waits for a qualifying stop for its gravity average. Its final health
retains a receiver rejection warning.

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
| `urban-short-turn-loop-nominal-001` | 1.079 |
| `urban-short-turn-loop-nominal-002` | 0.335 |
| `urban-long-turn-loop-nominal-001` | 2.406 |
| `urban-mixed-turns-nominal-001` | 1.373 |
| `parking-lot-figure8-nominal-001` | 0.336 |
| `urban-stop-go-large-mount-001` | 1.907 |
| `mixed-road-long-drive-large-mount-001` | 1.888 |
| `mixed-road-long-drive-large-mount-002` | 1.548 |
| `covered-parking-urban-drive-gnss-outage-001` | 0.620 |

The reference outputs are estimates from another system, rather than
independent field ground truth. The retrospective installation prior makes
this a controlled local convergence regression. It does not establish cold
capture from an arbitrary installation, full mounting-yaw observability, or
absolute field accuracy. Full quaternion discrepancy is reported for context
but is not the tilt acceptance criterion.

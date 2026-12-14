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

### Global gravity and motion acquisition

`motion_alignment.py` independently differentiates the two-vector rotation
used before the local navigation state exists. Eight orientations, including
inverted and oblique installations, contribute 456 committed scalar reference
values. A separate SciPy two-vector solution checks the rotation and its
derivatives. Twelve preintegration cases compare the analytic direction maps
with numerical derivatives.

A deterministic 40,000-sample nonlinear Monte Carlo experiment checks the
joint initialization covariance. It retains correlated quiet force/gyro noise,
both receiver velocities, IMU corrections, clock uncertainty and finite car
tilt uncertainty. The terminal receiver velocity supplies velocity, sensor yaw
and mounting yaw through the same noise columns. Copying that velocity into an
independent course source produces a different covariance and is explicitly
checked as an incorrect alternative. This experiment uses constant input and
zero Earth rate; it is not a statistical validation of every startup trajectory.

Production scenarios additionally exercise Earth rotation, nonzero lever
geometry, repeated velocity-span restarts, the original quiet epoch and an
observation inside an IMU aperture. Tests retain the shared aperture noise
through its remainder and prevent later correction/clock drift from modifying
earlier gravity or receiver inputs. Rest and constant velocity must not produce
a falsely precise heading. The stationary path for a supplied local prior is
tested separately from global automatic acquisition.

An additional independent finite-difference check covers the finite Earth-rate
rotation transport with fixed nominal preintegration sensitivities. It checks
six direction columns at four elapsed times and rejects the earlier expression
that omitted that transport. This checks that formula; complete independent
Rust-versus-reference agreement for the Earth-coupled implicit acquisition
covariance remains outside the current fixture.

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

### Measured default results

The numerical results and plots in this section were recorded with the startup
fix in [revision `97a8290`](https://github.com/yongkyuns/imu_gnss_fusion/commit/97a82901187b2be75c3025cdab1dcc155522e341).
They are retained as a historical comparison. Later algebra, covariance,
readiness, and constraint-cadence changes can alter exact values and completion times. Run the
recorded-data command in [Testing](../testing.md) for the current checkout;
the owning tests define its acceptance bounds. In particular, current
[coarse-alignment completion](../algorithms/initialization.md) requires
independent tilt and yaw readiness.

The covered-parking default replay initializes at **121.500 s**, reaches the
configured mounting readiness criteria at **124.726 s**, and completes at
2148.694 s. Its initial accelerometer correction is zero, with the declared
uncertainty retained. The previous startup attempted a local correction around
an almost inverted identity prior and produced a vertical accelerometer
correction of approximately −13.3 m/s²; that was an invalid orientation
acquisition, not a plausible sensor calibration.

| Covered parking comparison | Result |
| --- | ---: |
| Horizontal position RMS, 300–1122.5 s | 1.438 m |
| Vertical position RMS, 300–1122.5 s | 2.220 m |
| 3D velocity RMS, 300–1122.5 s | 0.443 m/s |
| Moving car-attitude RMS in that interval | 1.699° |
| Moving car-heading RMS in that interval | 1.192° |
| First outage horizontal RMS, 1122.5–1250 s | 6.357 m |
| First outage maximum horizontal discrepancy | 19.153 m |
| Last compared horizontal discrepancy before first recovery | 17.652 m |
| First accepted receiver fix after that outage | 1250.487 s |
| Maximum final 60-second mounting-tilt discrepancy | 0.633° |

The test compares every retained raw input and approximately one navigation
sample per second against the nearest valid reference. The plotted survey uses
interpolated reference positions and therefore differs slightly at individual
points. The full recording also contains a second outage: its maximum
horizontal discrepancy over the complete run is approximately **26.4 m**.

```{figure} ../_static/validation/covered-parking-tracking.png
:alt: Previous startup divergence and corrected default tracking throughout the covered parking recording.

Default startup and full-recording position/velocity comparisons. Shaded
intervals mark GNSS outages. Reference outputs are evaluation data only.
```

```{figure} ../_static/validation/covered-parking-outage.png
:alt: Navigation and recorded reference paths during the first covered parking GNSS outage and recovery.

First outage and recovery in a local horizontal plane. The orange portion is
navigation without GNSS, using the same configuration as the rest of the drive.
```

The stop/go default replay initializes at **162.006 s** after the creeping
interval and reaches mounting readiness at **180.187 s**. From 200 s onward,
horizontal position RMS is **1.073 m**, 3D velocity RMS is **0.291 m/s**, and
moving heading RMS is **1.364°**. It accepts all 655 post-initialization position
and velocity blocks, and its maximum final-window mounting-tilt discrepancy
is **1.677°**.

All nine default streams initialize and reach their final physical IMU epoch
without a runtime error. The broader survey below compares samples after the
first 30 seconds of initialized navigation; these are descriptive measurements,
not uniform accuracy acceptance bounds. Position and velocity discrepancies
include outages. Mounting tilt is the maximum over the final 60 seconds.

| Recording | Initialization, s | Horizontal RMS, m | Velocity RMS, m/s | Final-window tilt, degrees | Final health |
| --- | ---: | ---: | ---: | ---: | --- |
| `urban-short-turn-loop-nominal-001` | 14.924 | 4.063 | 2.401 | 1.450 | Running |
| `urban-short-turn-loop-nominal-002` | 6.481 | 0.655 | 0.265 | 0.566 | Running |
| `urban-long-turn-loop-nominal-001` | 11.000 | 1.035 | 0.359 | 2.329 | Running |
| `urban-mixed-turns-nominal-001` | 32.810 | 1.945 | 0.712 | 1.353 | Running |
| `parking-lot-figure8-nominal-001` | 19.350 | 2.645 | 1.231 | 0.160 | Running |
| `urban-stop-go-large-mount-001` | 162.006 | 1.061 | 0.289 | 1.677 | Running |
| `mixed-road-long-drive-large-mount-001` | 11.005 | 0.864 | 0.189 | 1.983 | Running |
| `mixed-road-long-drive-large-mount-002` | 454.464 | 5.872 | 0.454 | 1.411 | Degraded |
| `covered-parking-urban-drive-gnss-outage-001` | 121.500 | 3.093 | 0.537 | 0.614 | Running |

The long-drive-002 recording begins already moving at approximately 26.4 m/s.
Automatic gravity acquisition waits for a qualifying stop; a supplied prior is
required to navigate its initial moving segment. Later, receiver position and
velocity become inconsistent: from 2347.958 to 2359.958 s, reported altitude
rises approximately 12.45 m while integrating receiver vertical velocity
predicts a descent of approximately 0.89 m. Position rejection therefore
persists even while velocity updates continue. The final status correctly
retains that rejection warning; the runtime does not silently reset or loosen
gates. Recovery from such persistent receiver inconsistency remains a separate
accuracy/robustness limitation.

Reference agreement also has limits. Around 70 s in short-loop-001, raw receiver
course and navigation are near −116°, while the reference car heading is near
+77°. The figure-eight comparison has approximately 13.9° moving-heading RMS
disagreement while the rear-distance estimate is about 1.75 m. Tight-turn
geometry and reference conventions need further characterization before those
comparisons support a full car-heading accuracy claim. Completing a stream or
reporting `Running` does not resolve those physical ambiguities.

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

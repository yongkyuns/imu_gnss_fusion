# Navigation formulation validation

This directory is a host-side mathematical reference for the navigation filter.
It adds no production dependency. The runtime uses fixed-size `f32` matrices and
local errors, with `f64` global ECEF position and epochs. The reference evaluates
independently differentiated equations in double precision.

## Joint angular-rate covariance study

[joint_rate_model.md](joint_rate_model.md) describes the separate host reference
that models uncertain angular rate jointly with the 21 navigation errors.
[joint_rate_findings.md](joint_rate_findings.md) records the frozen experiments,
500-run validation, transition failures and independent explanation of rate
tracking lag. The candidate improves antenna-height estimates but does not yet
qualify the complete covariance. Its option is explicit, and it adds no state
or runtime work to the embedded filter.

`run_joint_rate_discovery.py` preserves campaign inputs and completion records;
`summarize_joint_rate.py` checks populations before computing intervals.
`plot_joint_rate.py` draws the discovery, final-state and transition figures.
`plot_rate_lag.py` compares observed ensemble means with the unfitted lag
prediction. These optional figures require Matplotlib (study version 3.10.8).
The archived study contains the exact executed sources, binaries, raw reports,
protocols and independent mathematical checks.

## Joint angular acceleration experiment

[rate_acceleration_model.md](rate_acceleration_model.md) extends the host
reference with endpoint rate and angular acceleration. It treats the gyro
sample as an aperture average with exact shared motion-process factors and
keeps the receiver's interior-time cross covariance. It does not modify the
embedded filter.

[rate_acceleration_findings.md](rate_acceleration_findings.md) records the
matched-population checks, numerical limits, frozen maneuver comparison,
fresh-seed replication, and exact-likelihood control for motion-prior-induced
height drift. The full covariance is not qualified for deployment.

The experiment has separate layers: an exact linear Gaussian reference,
independent stochastic navigation truth, numerical refinement, deterministic
maneuver discovery and conditional held-out validation. The physical priors,
noise levels, seeds, tuning grid and selection gates are recorded in
[rate_acceleration_host_protocol.json](rate_acceleration_host_protocol.json).
The exact executed [selection](rate_acceleration_selection_protocol.json),
[held-out comparison](rate_acceleration_held_out_protocol.json),
[broader numerical refinement](rate_acceleration_population_refinement.json),
and [height replication](rate_acceleration_replication_protocol.json) protocols
are retained separately; later evidence does not rewrite earlier decisions.
`run_rate_acceleration.py` retains commands, executable hashes and failed
populations. `summarize_rate_acceleration.py` independently reconstructs the
matched full 27-dimensional covariance score from the exported blocks.

The frozen rate/acceleration covariance uses the full navigation/motion cross
covariance; summing separate state-block scores is not a joint test. Reported
intervals count independent seeds. Time samples within each trial remain
dependent, including the innovation lag summaries.

`check_rate_acceleration_refinement.py` applies the declared numerical gates.
`compare_rate_acceleration_controls.py` compares height learning and state
diagnostics against the production and rate-only controls without treating
different rate definitions as identical. `rate_height_likelihood_check.py`
isolates motion-prior mismatch using exact scalar posterior quadrature.
`plot_rate_acceleration.py` renders the retained summaries with their numerical
qualification status; its optional figures require Matplotlib.

## Run

```sh
python -m pip install -r tools/navigation_validation/requirements.txt
python tools/navigation_validation/verify.py --check --report target/navigation-validation.json
cargo test -p sensor_fusion --test navigation_theory --locked
cargo test -p sensor_fusion --test streaming_navigation --locked
```

`--check` reconstructs the symbolic model, regenerates every expected value in
memory, compares it with the committed fixture, and runs the theoretical
comparisons. It tolerates only double-precision last-bit differences between
platforms. After an intentional formulation change, regenerate the fixture with
`--write`, review the changed equations and numbers, then rerun the Rust tests.
Updating a fixture is not a substitute for checking the physical assumptions.

The `Navigation mathematics and synthetic scenarios` CI job runs both layers.
It retains the numerical report as an artifact. Ordinary Cargo tests require no
Python installation because they read the committed reference fixture.

`motion_alignment.py` separately differentiates the global two-vector alignment
used before the local navigation filter starts. Its TRIAD basis differs from
the production construction; a SciPy two-vector solution independently checks
its rotation and derivatives. `motion_alignment_reference.csv` contains eight
orientations, including upside-down mounting, and 456 scalar values used by Rust
tests. The same check also differentiates the force preintegration numerically.

A deterministic 40,000-sample nonlinear Monte Carlo comparison checks the joint
initial velocity, sensor attitude, mounting, IMU corrections and clock covariance
for a constant-input, zero-Earth-rate case. Quiet accelerometer/gyro noise may be
correlated. The final receiver velocity drives both course and sensor alignment,
so its cross-covariances must survive the mounting construction. The experiment
checks that uncertainty and demonstrates the error caused by copying that
velocity into an independent course source. Earth-rate effects remain covered
by the production initialization scenarios; this Monte Carlo case does not
claim to validate every startup motion or sensor error model.

To run only these checks without regenerating the other reference tables:

```sh
python tools/navigation_validation/motion_alignment.py --check
```

The raw-only recording audit reproduces the baseline IMU noise intensities:

```sh
python tools/navigation_validation/characterize_recorded_noise.py --output target/noise-characterization
```

It reads only committed IMU and receiver files, reports disjoint-window Allan
statistics and changes between stopped gyro means, and writes JSON/CSV output.
The method, profile values and limitations are documented in
`docs/development/recorded-noise-profile.md`. It is separate from the symbolic
fixture checks; short vehicle stops do not identify a complete sensor error model.

An optional release measurement prints persistent and temporary object sizes,
and host time per physical aperture with and without aiding:

```sh
cargo test -p sensor_fusion --release --test navigation_theory profile_navigation_runtime -- --ignored --nocapture
```

Timing has no portable pass/fail threshold and is excluded from ordinary CI.
Object sizes are not a peak-stack measurement. Neither host timing nor these
sizes establish execution time, stack sufficiency or linked flash use on an MCU.

## Independent equations and derivatives

`model.py` defines the equations directly using SymPy matrices and scalar-first
Hamilton quaternion products. SymPy differentiates:

- effective ECEF J2 gravity, including centrifugal acceleration once;
- stored-coordinate strapdown dynamics with additive accelerometer and gyro
  correction states;
- quaternion normalization and the left-error lift;
- antenna position and velocity, rear-axle transverse velocity, transverse
  car angular rate, and the once-only gravity initialization likelihood;
- the full three-dimensional rotation-error reset, from
  `Exp(a + epsilon) Exp(-a)`.

The reference then applies the chain rule through the normalized Euler stage,
accepted Heun step, dense trajectory, integrated constraints and delayed GNSS
observation. Its primitive Jacobians come from symbolic differentiation. The
Rust implementation evaluates hand-derived directional derivatives and sparse
observation blocks. The reference does not import or execute those derivatives.

`symbolic_reference.csv` contains six cases with 17,534 scalar input/reference
entries. They cover distinct ECEF locations, nontrivial sensor and mount
orientations, nonzero additive corrections, positive/negative/zero installed
lengths, fixed lateral and vertical lever components, and interior/start/end
observation epochs. Each case includes:

| Quantity | Dimension |
| --- | --- |
| Stored nominal state | 23 |
| Local error transition | 21 × 21 |
| Shared physical IMU sample Jacobian | 21 × 6 |
| Dense state, transition, input Jacobian and time derivative | 23, 21 × 21, 21 × 6, 21 |
| Four instantaneous observation predictions and derivatives | 10, 10 × 21, 10 × 6 |
| Once-only gravity initialization observation | 3, 3 × 21, 3 × 6 |
| Integrated velocity and turn constraints | 4, 4 × 21, 4 × 6 |
| GNSS at its physical epoch, including delay derivative | 6, 6 × 21, 6 × 6 |
| Effective gravity and its position derivative | 3, 3 × 3 |
| Continuous error dynamics and rotation reset | 21 × 21 each |
| Independent DOP853 solution at one second | 23 |

The first case additionally supplies a complete joint-update reference used in
both coarse alignment and navigation. It includes correlated
accelerometer/gyro noise, correlated receiver position/velocity error,
bias/clock drift correlations, and quadrature split at the interior GNSS epoch.
The Python reference forms the common factor and solves the complete accepted
innovation system in double precision. The Rust test compares the correction and every
entry of the reset posterior covariance from the production UDU path. The
delay is considered in this algebra case, retaining its uncertainty while
preventing a large general residual from changing aperture association. Phase
changes must leave the correction and covariance exactly unchanged.

The Rust test compares the actual production values and matrices to these
fixtures with bounds appropriate to single precision. ECEF position is checked
with an absolute distance bound; a relative bound on Earth-sized coordinates
would hide local position errors. The gravity gradient has a separate,
dimensioned bound so its small entries are not hidden by a generic tolerance.

`gravity_world_grid.csv` separately checks the fully single-precision gravity
calculation at 105 geodetic locations, including both poles and heights from
−400 m to 10 km. Its absolute bounds are 4 × 10⁻⁶ m/s² for gravity and
2 × 10⁻¹² s⁻² for its gradient. The initial x86_64 run measured maxima of
2.396 × 10⁻⁶ m/s² and 1.072 × 10⁻¹² s⁻² against the symbolic double-precision
reference. These are arithmetic checks of the specified J2 model, not bounds
on geophysical model error.

## Synthetic expectations

The Python comparisons establish the model's limiting cases. Production Rust
tests exercise the same expectations through `NavigationFilter` where relevant:

| Scenario | Expected behavior |
| --- | --- |
| Smooth fixed-input mechanization | RK2 has order two before single-precision roundoff dominates. |
| Straight, unexcited motion | No direct rear-axle-distance information; its retained prior does not collapse. |
| Pure yaw with vertical antenna lever | No antenna-height velocity sensitivity; position and height remain ambiguous without another constraint. |
| Qualified gyro turn | Mount tilt converges while gyro correction and correlated sensor-attitude errors receive valid updates. |
| Unmeasured coordinate correlated with observed tilt | Its mean and covariance update according to the full joint Gaussian conditional. |
| Unmeasured, uncorrelated coordinate | Its mean and uncertainty remain unchanged. |
| Explicitly considered coordinate | Its configured mean stays fixed while uncertainty and cross-covariances remain represented. |
| Different physical sample rates at fixed duration | White turn-constraint information is proportional to elapsed duration. |
| GNSS outage and reacquisition | Covariance grows during outage and accepted GNSS restores information. |
| Known trajectory with delayed GNSS | Positive timestamp delay is estimated with the specified sign. |
| Clock drift before/after an interior GNSS epoch | Only pre-observation drift is observed; the later Brownian increment remains uncertain. |
| GNSS outlier | Physical blocks are rejected without changing the prediction or unrelated valid inputs. |
| Invalid/repeated IMU interval | Input is rejected transactionally; state, epoch and covariance remain unchanged. |
| Duplicate or unsupported GNSS epoch | No second conditioning or silent reassociation; the prior is preserved on error. |
| Delay correction leaves the retained aperture | Reject that receiver block and recompute from the unchanged prior. |
| Large and small uncertainty directions in `f32` | Direct UDU factorization retains positive directions without diagonal loading. |
| Shared IMU source and full joint conditioning | Common-factor covariance differs from an incorrectly independent copy; residual permutations preserve the result. |

A closed-form example makes the distinction explicit: unit-variance position
and tilt with cross-covariance 0.8, measured tilt noise variance 0.25, and unit
innovation give position gain 0.64 and posterior position variance 0.488 even
though the observation has no direct position sensitivity. Deliberately marking
position as considered instead preserves its mean and unit variance. An
independent third coordinate retains variance 2 in both cases. The Python
reference and production UDU test both check these values.

The rate comparison explicitly retains the finite-aperture limitation. For
white acceleration and held interval means, velocity variance is exactly
`q T`, while position variance differs from the continuous ideal by
`q T dt² / 12`. The suite checks that remainder and its convergence; it does not
claim exact rate invariance for unresolved within-aperture dynamics.

`sensor_fusion/tests/streaming_navigation.rs` checks the acquisition-time facade
against direct core processing. It covers positive/negative delay, exact epoch
boundaries, Unix-sized timestamps, late/duplicate/nonfinite packets, retry after
both queue capacities are reached, conflicting fixes, missing-IMU latching,
and idempotent end-of-stream handling. Automatic stationary startup has separate
checks for mount tilt, antenna height, a once-only gravity likelihood and the
independent pre-epoch gyro uncertainty in antenna lever velocity. Horizontal
receiver velocity has exactly two observation rows and a two-degree-of-freedom
gate; absent vertical velocity leaves its prior uncertainty intact, including
at startup. Position-only fixes ignore absent velocity components. Correlated
horizontal velocity covariance is exercised away from axis alignment. A known
raw horizontal speed may still qualify stationary startup when its covariance
is unavailable; unknown raw speed does not qualify it, and receives no velocity
likelihood.

## Committed recording regression

The separate recorded-data gate runs explicitly in release mode:

```sh
cargo test -p fusion_tools --release --test navigation_recorded --locked -- --ignored --nocapture
```

It reads nine committed gzip CSV recordings without downloading or generating
data. The experiment declares a known installation from the mature recorded
reference and applies the same five-degree car-roll perturbation in every case.
The first supported recorded pose supplies the navigation prior. Subsequent
observations use raw IMU/GNSS data and qualified gyro-turn constraints. All
accepted observations condition the complete correlated state in both phases.
Every physical IMU aperture is retained.

The gate checks phase invariance, turn corrections beyond mount tilt, explicit
considered parameters, and the unchanged three-degree maximum tilt discrepancy
over time-matched final-window reference samples. The non-tilt correction count
includes directly observed gyro corrections and covariance coupling; the analytic
zero-Jacobian-coordinate test separately demonstrates purely indirect updates.
All nine cases pass with full joint conditioning; maximum tail tilt discrepancies
range from 0.341 to 2.341 degrees under the unchanged profile.
The retrospective installation prior makes this a controlled local
convergence check. It does not demonstrate arbitrary-installation capture, and
the recorded reference estimates are not independent field ground truth.

These checks validate algebra, numerical behavior and the stated synthetic
assumptions. They do not establish real-world noise parameters, road-constraint
applicability, general global convergence, or execution cost on an embedded
target. Those conclusions require characterization, representative replay and
target measurements.

# Pseudo-observation cadence: matched host measurements

This comparison uses navigation baseline
`1e168337d8c7dd6dd159ec31a7646acde11a01c7` and the candidate implementation
in this change. The exact candidate crate tree and runtime source hashes are
recorded in the ARM resource CSV. Both use stack-algebra
`d8df22833234be42222c100cb384ccf65dba1ae3` and the default `std` math backend.
Measurements were collected on 2026-12-14 with Rust 1.100.1, Cargo's default
release profile, one build job, separate target directories, and no additional
Rust compiler flags. The host was x86-64 Linux on an Intel Xeon Platinum 8573C.

The candidate configurations explicitly select stride 1 or 10, independently of
the deployment default. These results include the actual per-interval physical
constraint-noise factors in the 20-coordinate process covariance and the final
changes that reduce temporary copies and peak stack use.

## Workload and timing

The same [Rust fixture](pseudo_cadence_profile.rs) is compiled against both
versions. It uses `Config::default()` noise, including all seven bias/clock
random-walk drives, and the squared default initialization standard deviations
for a supplied navigation prior. Every raw IMU interval is 0.01 seconds; GNSS
arrives every tenth interval. The GNSS/IMU time offset is 0.005 seconds and both
estimated installation lengths start at zero.

The fixture generates deterministic stationary or constant axial-rotation
inputs, with a 0.2 rad/s sensor-down rotation for the latter. Truth propagation
and GNSS generation happen outside the timed region. The observations themselves
are exact; the configured covariance intensities remain nonzero. Both constraint
families are explicitly marked valid to exercise their update work, including in
the stationary case. This bypasses the facade's ordinary turn-qualification
policy and is not a model of its default stationary duty cycle.

The two GNSS phases are:

- Phase 0: GNSS is supplied in the same raw interval as the stride-10 pseudo update.
- Phase 5: GNSS is supplied halfway between pseudo updates, requiring pending
  integrals and their cross-covariances to survive the receiver correction.

Each case has five alternating comparisons, with 2,000 raw intervals per variant
and each process pinned to CPU 4. Variant order reverses on alternate repeats.
`CLOCK_PROCESS_CPUTIME_ID` measures CPU time; wall time is retained separately.
Filter creation is inside the timed region. `core` measures direct navigation
steps. `facade` also runs input handling and the health queries made after input
calls. It does not include UI rendering or a full display covariance on every
sample.

Verification builds and tests ran in other processes during this comparison.
The process CPU clock excludes time when the fixture is not scheduled; shared
cache pressure and host frequency changes can still affect its CPU time.
Alternating variant order limits temporal bias, and the complete samples retain
both clocks for review.

## Results

Values are median CPU microseconds per raw interval. Different idealized inputs
have different computational costs; comparisons should be made within a row.

| Workload | GNSS phase | Baseline, stride 1 | New, stride 1 | New, stride 10 | Stride-10 CPU reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Core, stationary | 0 | 512.741 | 537.332 | 245.646 | 52.1% |
| Core, stationary | 5 | 430.400 | 432.125 | 236.389 | 45.1% |
| Core, axial rotation | 0 | 117.423 | 136.191 | 64.061 | 45.4% |
| Core, axial rotation | 5 | 112.827 | 126.584 | 79.932 | 29.2% |
| Facade, stationary | 0 | 467.926 | 474.689 | 223.144 | 52.3% |
| Facade, stationary | 5 | 412.334 | 434.900 | 246.552 | 40.2% |
| Facade, axial rotation | 0 | 109.768 | 124.252 | 63.252 | 42.4% |
| Facade, axial rotation | 5 | 104.064 | 122.134 | 71.844 | 31.0% |

Every baseline and new stride-1 run accepted 9,200 scalar rows; every stride-10
run accepted 2,000. There were no timing rejections. The lower update count
therefore reflects the configured cadence, rather than rejected observations.
Stride 10 reduces median CPU time by 29.2–52.3% across these cases. Stride 1
costs approximately 0.4–17.4% more CPU; the new representation still carries the
accumulation machinery when each interval is immediately consumed.

The [complete CSV](pseudo-cadence-integrated.csv) retains all 120 samples,
including wall times and accepted-row counts. These are matched host workload
measurements, not recorded-trajectory accuracy results or MCU execution-time
bounds. Single-precision correctness, noisy synthetic behavior, recorded
regressions and target resource qualification have separate checks.

## Object sizes

The same compiled harness reports the following sizes on the measurement host.
Containing objects overlap and must not be added together as a RAM estimate.
A temporary object's size does not establish the maximum stack path.

| Type | Baseline bytes | New bytes |
| --- | ---: | ---: |
| `NavigationFilter` | 2,408 | 4,760 |
| `SensorFusion` | 15,136 | 17,496 |
| `NominalState` | 104 | 104 |
| `Udu<21>` | 1,848 | 1,848 |
| `Config` | 640 | 640 |
| Runtime common factor | 8,128 | 12,528 |

The new private accumulation contains a 25-by-25 prior factor (2,500 bytes),
a 20-coordinate UDU process covariance (1,680 bytes), and four integral means
(16 bytes). These replace the core's previous single 21-coordinate UDU
covariance. Physical navigation still has 21 uncertainty coordinates; the four
integrals are temporary observation accumulators. The complete filter also
stores the nominal state, configuration, timestamps and cadence counter.

The persistent `NavigationFilter` grows by 2,352 bytes; the enclosing
`SensorFusion` grows by 2,360 bytes after layout and alignment. Raw size results
are in [pseudo-cadence-object-sizes.csv](pseudo-cadence-object-sizes.csv).

## Cortex-M resources

A release build for `thumbv7em-none-eabihf`, with default features disabled and
`portable-math` enabled, was inspected after the final stack changes. The
largest reconstructed chain of directly called functions in the audited ARM
objects increases from 32,656 to 37,224 bytes: 4,568 bytes, or 14.0%. The raw
accumulation helper's own frame is 4,040 bytes.

This comparison excludes external math and compiler runtime, application and
interrupt frames, and indirect or tail-called callees. It is therefore a known
call-chain estimate, not a complete firmware peak. The additional persistent
filter storage reported above is a separate resource cost.

Unlinked object `.text` increases from 201,666 to 218,270 bytes: 16,604 bytes,
or 8.23%. This is not a final linked-firmware flash measurement. The frame and
object results are retained in [the ARM resource CSV](pseudo-cadence-stack.csv).

## Recorded validation

All five recorded-regression tests passed with the final implementation. The
covered-parking urban drive, GNSS outage 001, was replayed with explicit stride 1
and default stride 10 using the same noise settings. The existing bounds were
retained, and the tests also enforce explicit bounds during the GNSS outage.

| Quantity | Stride 1 | Stride 10 |
| --- | ---: | ---: |
| Outage horizontal RMS difference | 6.35694 m | 6.50964 m |
| Outage maximum horizontal difference | 19.15656 m | 19.83539 m |
| Outage vertical RMS difference | 9.56809 m | 10.38566 m |
| Navigation ready, recording time | 124.72631 s | 125.01775 s |
| GNSS recovery, recording time | 1250.48710 s | 1250.48710 s |

These differences are against the bundled reference CSV produced by another
estimator, not against surveyed ground truth. They check the recorded behavior
and the cost of using fewer correction instants; they do not establish absolute
position accuracy. [The recorded comparison](pseudo-cadence-recorded.csv) also
includes the pre-outage and velocity results.

## Reproduction

Use Linux, Python 3.12 or later, Rust 1.100.1, and an available CPU in the process
affinity mask. Run from the repository root:

```sh
python3 tools/navigation_validation/performance/profile_pseudo_cadence.py \
  --baseline 1e168337d8c7dd6dd159ec31a7646acde11a01c7 \
  --out target/pseudo-cadence-profile \
  --cpu 4 --count 2000 --repeats 5
```

The runner archives the baseline crate, builds both standalone harnesses,
checks that their algebra revisions agree, requires the expected accepted-row
counts and zero timing rejections, and saves toolchain metadata, object sizes and
timed samples under the output directory. It creates temporary Cargo
manifests and lockfiles there; it adds no runtime dependency to the workspace.
All CSVs are written with LF line endings. A different CPU, compiler, math
backend, optimization profile or candidate source revision requires a new
comparison.

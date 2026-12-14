# Replay performance validation

This historical comparison measures CSV parsing, navigation updates, full-rate
road analysis, plot construction and transport decimation at the source and
library revisions named below. The timings and recorded-data outcomes predate
the current constraint cadence; they are not measurements of the latest replay
or a guarantee that rerunning current defaults reproduces the same trajectory.
Use the [current replay guide](../tools/visualizer.md) for operation and
[constraint cadence](../runtime-state-and-persistence.md#constraint-cadence) for
the updated runtime contract. Core kernel timing and embedded stack
qualification are covered in [](embedded-performance.md).

## Replay changes

The measured change made road analysis share one nominal `NavigationMotion`
snapshot, corrected car motion, car-frame velocity and horizontal speed. Full
covariance is constructed only for retained plot epochs. The iOS FFI likewise uses nominal motion for
navigation snapshots and covariance marginals for mounting progress.

The covered-parking recording produces 201,709 committed road-analysis samples.
Previously, five consumers requested 1,008,545 full solution snapshots, plus
requests for plot outputs. The updated replay requests full covariance at 5,605
retained plot epochs. Road detectors and trip statistics retain every committed
sample; event trigger traces retain full resolution before display decimation.

Completed diagnostic vectors move into plot storage. Global ECEF position is
projected directly into the display frame. Browser progress follows processed
recording epochs; the wall-clock estimate that could advance to 95% prematurely
has been removed.

## Matched full-recording measurement

Input: `covered-parking-urban-drive-gnss-outage-001`, all six shipped CSV files,
213,790 IMU samples and 3,710 GNSS fixes. Runs use automatic mounting, default
physical tuning and default outage settings. Reference attitude and mounting
are not supplied as filter priors.

These are native x86-64 release measurements with Rust 1.100.1, Cargo's default
release profile and incremental compilation disabled. The headless harness
compiles the actual parser, replay pipeline, road analysis and navigation
modules. It selects the existing browser early-sampling limit of 6,000 points
per ordinary trace and uses the actual transport decimator, including its
30,000-point allowance for detailed comparison traces. This measures the browser
output workload on a native host; it is not browser or target-MCU latency.

The baseline is the typed navigation implementation on published main
`77655f0ba64b058b55863b0171524cecd7d704ee`, with its pinned stack-algebra revision
`fd7d820d20641e8337d99350730e31e07fffeb2f`. The updated implementation preserves
those frame and unit types and uses stack-algebra
`e667e0bf9aabc60d5960dea2e7173f55ced5fb58`. The baseline uses its existing default
math backend; the updated host callers enable the new `std` backend.

Sources were frozen before compilation. Benchmark-only adaptations select
browser sampling on native, enable native `PlotData` serialization and time the
event loop. Filter arithmetic and detector inputs are unchanged. Consumer
isolation links the original typed replay consumers against the identical
optimized core artifact. Distinct Cargo package identities for source variants
prevent cross-checkout cache reuse.

| Stage | Published baseline | Updated replay | Published consumers with updated core |
| --- | ---: | ---: | ---: |
| Read and gzip decompression | 0.232 s | 0.129 s | 0.102 s |
| CSV parsing | 0.244 s | 0.146 s | 0.142 s |
| Event loop: filter and full-rate motion/diagnostics | 73.410 s | 10.689 s | 17.377 s |
| Complete plot builder, including event loop | 73.581 s | 10.716 s | 17.530 s |
| Transport decimation | 0.104 s | 0.063 s | 0.088 s |
| Total, excluding validation export | **74.163 s** | **11.056 s** | **17.864 s** |

In this comparison, the complete replay is 6.71 times faster; the event loop is
6.87 times faster.
Nominal output reuse removes another 6.69 seconds from the event loop after core
optimization. These are single-run observations on a shared host, not worst-case
execution times. Parsing and decompression are unchanged code paths; their small
timing differences reflect run variation.

Optional full `PlotData` JSON serialization plus gzip export takes about 3.1
seconds per run. It is excluded from these totals and is not a browser transport
measurement.

## Bounded correlation diagnostics

A follow-up comparison against `4b87830` replaces allocation and sorting of all
60 candidate mount correlations with six borrowed candidate slots. Labels become
owned strings only for retained results. Correlation arithmetic, absolute-value
ranking, finite filtering and stable tie order are unchanged.

Five native batches of 100,000 calls with Rust 1.100.1 and optimization level 3
measure a median of 4.653 microseconds for the original helper and 1.491
microseconds for the bounded selection. A separate instrumented build counts
182 allocations and four reallocations per representative original call,
versus 19 allocations and no reallocations afterward. Requested allocation
bytes fall from 16,154 to 653; these totals are allocation traffic, not peak
memory. All timing samples, including a slower baseline outlier, are retained
in {download}`the helper measurements <../../tools/navigation_validation/performance/replay-correlations.json>`.

The original six-element result retains vector capacity 64. On this native ABI,
each entry occupies 80 bytes, so vector backing storage falls from 5,120 to
480 bytes per result. For 5,605 such outputs with all candidates valid, this
corresponds to 24.80 MiB less retained storage before transport decimation.
That is a conditional storage calculation, not measured peak RSS or a WASM
layout claim. Transport decimation clones selected samples; their cloned
vectors already have capacity six in both versions.

Both candidate implementations matched all output fields and floating-point
bits on 1,024 positive-semidefinite fixtures, zero and identity matrices,
nonfinite inputs and explicit ties spanning the six-result limit. The committed
regression checks stable truncation, a stronger late candidate and invalid
entries. These helper measurements do not establish an end-to-end replay gain.

## Output equivalence

The same-core consumer comparison checks 1,864,100 numeric fields in complete
transport output. Every field is exact except displayed NED position: removing
the ECEF-to-LLA-to-ECEF round trip changes those coordinates by at most `6.65e-9`
metres. There are no structural or string differences. Trip statistics, road
events and segments, event trigger traces, corrected motion, covariance bands,
map outputs and diagnostic correlations are unchanged.

The published-to-updated comparison also finishes initialized and healthy, with
health reason mask zero. Both runs retain 201,709 trip samples and 28 road
segments with identical event counts and kind order. Distance changes from
15,010.801758 m to 15,010.796875 m, a decrease of 4.88 mm. Across retained
epochs, the largest position-component difference is 0.191177 m, velocity-component
difference 0.033308 m/s, and attitude-component difference 0.051103 degrees.

Core floating-point changes can move threshold-derived event boundaries: the
largest segment end-time difference is 0.874512 seconds. Two extrema-decimated
motion trace lengths differ by one point, and a few nearly tied diagnostic
correlations exchange rank. The exact same-core consumer comparison establishes
that output caching and vector ownership changes do not cause these differences.

## Recorded-data acceptance results at the measured revision

The existing release regression command is:

```bash
cargo test -p fusion_tools --release --test navigation_recorded --locked \
  -- --ignored --nocapture
```

At the measured revision, the four tests covered default startup on nine
recordings, controlled installation convergence on those nine recordings, and
detailed default-startup tracking bounds for covered parking and the large-mount stop-go recording. The controlled
installation experiment uses a mature reference prior plus the same five-degree
roll perturbation in every recording; it is distinct from autonomous startup.
Recorded reference estimates are comparison signals, not independent field
ground truth. The comparison kept acceptance bounds and filter settings unchanged.

All four tests passed against the measured typed, `std`-enabled core and pinned SDK,
using the unchanged test source in a minimal release harness. The actual replay
modules also passed 33 unit checks, both replay-equivalence tests and all 11 mobile
FFI checks. Both nine-recording loops completed:

| Recording | Default initialization epoch, s | Largest tail tilt in controlled experiment, degrees |
| --- | ---: | ---: |
| `urban-short-turn-loop-nominal-001` | 14.924 | 1.080 |
| `urban-short-turn-loop-nominal-002` | 6.481 | 0.335 |
| `urban-long-turn-loop-nominal-001` | 11.000 | 2.406 |
| `urban-mixed-turns-nominal-001` | 32.810 | 1.373 |
| `parking-lot-figure8-nominal-001` | 19.350 | 0.336 |
| `urban-stop-go-large-mount-001` | 162.006 | 1.907 |
| `mixed-road-long-drive-large-mount-001` | 11.005 | 1.889 |
| `mixed-road-long-drive-large-mount-002` | 454.464 | 1.549 |
| `covered-parking-urban-drive-gnss-outage-001` | 121.500 | 0.621 |

Initialization epochs are recording timestamps, not computation time. Every
controlled experiment reduces the initial five-degree tilt error and stays below
the unchanged three-degree tail bound. Default replay reaches the last IMU epoch
with a finite solution in every recording. The large-mount long drive `002`
finishes usable but degraded with a recent GNSS issue; availability is not a
claim of equal navigation accuracy across all recordings.

Detailed reference-comparison results from the two tracking gates are:

| Recording / evaluation window | Horizontal RMS, m | Vertical RMS, m | Velocity RMS, m/s |
| --- | ---: | ---: | ---: |
| Covered parking, startup before 300 s | 0.418 | 2.558 | 0.485 |
| Covered parking, before outage, 300–1122.5 s | 1.438 | 2.220 | 0.443 |
| Covered parking, outage, 1122.5–1250 s | 6.357 | 9.568 | 0.917 |
| Covered parking, recovery, 1280–1310 s | 3.171 | 8.861 | 0.518 |
| Stop-go, startup before 200 s | 0.167 | 0.114 | 0.520 |
| Stop-go, tracking after 200 s | 1.073 | 2.886 | 0.291 |

Covered parking obtains a usable mount at 124.726 s and accepts a recovered GNSS
fix at 1250.487 s. Its largest horizontal reference discrepancy during the outage
is 19.153 m; the outage check requires trajectory coverage and subsequent recovery,
not a newly asserted metre-level dead-reckoning bound. Stop-go obtains a usable
mount at 180.187 s. These checks confirm the existing tracking criteria remain
satisfied after optimization; they do not substitute for independent field truth.

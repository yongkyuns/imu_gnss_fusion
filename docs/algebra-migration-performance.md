# Algebra migration: measured performance

## Measurement scope

These are historical measurements from 2026-12-13, comparing navigation
baseline `2cc28efef6d483f1523d84a278f788fa4f7be362` with typed migration
`2ce83b82e5792a78460e3136ecde77ba4ed75bb3`, before integrating startup fix
`97a82901187b2be75c3025cdab1dcc155522e341`. That later change adds startup state
and turn qualification to the streaming facade. The timing, linked-code, stack,
and object-size tables in the historical sections describe those two revisions; they are
**not measurements of the subsequently integrated head**. In particular, the
historical `SensorFusion` size must not be used to budget the updated facade.
The separate **After startup integration** section records the later object-size
and linked-image comparison against main `97a8290`.

All later sections are historical follow-up comparisons at their named source
and library revisions. They do not measure the current constraint cadence or
latest object layouts. The [algebra cleanup measurements](algebra-api-performance.md)
retain subsequent linked-size evidence; [algebra and typed quantities](algebra-migration.md)
and [architecture](architecture.md) describe the current implementation.

The host timing harness exercises `NavigationFilter::step` directly. It covers
prediction, joint covariance construction, constraints, and GNSS conditioning;
it does not time the streaming facade's startup or its new sustained-turn
qualification. The historical linked probes do include the old facade, so their
code sizes also cannot establish the updated facade's linked size.

In this comparison, the typed migration preserved the measured filter object
sizes and existing numerical expectations. The linked Cortex-M4 probe was
smaller. In the measured
release profile without LTO, host runtime is modestly slower: approximately
4.8% for prediction and 5.7% with constraints and 10 Hz GNSS. A separate matched
fat-LTO profile measured lower migrated medians: 5.9% for prediction and 2.8%
for the aided path. Build settings materially affect this comparison. These
results do **not** establish universal zero runtime overhead or a device
execution-time guarantee.

The baseline is commit `2cc28efef6d483f1523d84a278f788fa4f7be362`. Measurements
were collected on 2026-12-13 with `rustc 1.100.1 (20ddd0171 2026-11-25)`, LLVM
23.1.5, an `x86_64-unknown-linux-gnu` host, and `thumbv7em-none-eabihf`. Both
implementations used identical settings within each comparison. The first
profile used optimization level 3, 16 codegen units, and no LTO; the second used
optimization level 3, one codegen unit, and fat LTO. Both disabled debug
assertions, overflow checks, and incremental compilation. Host tests used panic
unwinding; linked bare-metal probes used panic aborts.

## Host timing without LTO

The existing ignored
[`profile_navigation_runtime` test](../sensor_fusion/tests/navigation_theory.rs)
was copied to temporary harnesses with its iteration count changed from 2,000
to 20,000. No numerical expectations, fixtures, or production code were changed
for the measurement. Both processes were pinned to allowed CPU 0. One
alternating baseline/migrated pair warmed up the binaries; seven further pairs
were measured, reversing order on each pair. All samples were retained.

| Path | Baseline median, µs/step | Migrated median, µs/step | Change |
|---|---:|---:|---:|
| Prediction | 71.204 | 74.636 | +4.82% |
| Constraints + 10 Hz GNSS | 115.598 | 122.137 | +5.66% |

Prediction samples ranged from 69.951–73.102 µs in the baseline and
72.579–76.092 µs after migration. Aided samples ranged from 114.012–117.281 µs
and 119.626–130.456 µs respectively. CPU affinity reduces migration between
cores; it does not isolate the shared host or fix its clock frequency. The
residual slowdown remains an observed result.
[Raw samples, including warmup, are retained in CSV form.](../tools/navigation_validation/algebra_migration_probes/host_profiles.csv)

Disassembly showed no `fma`/`fmaf` calls or fused multiply-add instructions in
either measured host binary. The selected SSE2 kernels and scalar tails use
separate multiplication and addition. Copies of observation models and changed
storage traversal remain possible costs; these experiments do not attribute
the entire timing difference to one operation.

## Host timing with whole-program optimization

The second comparison changed only the build profile to fat LTO and one codegen
unit for both implementations. It used the same CPU affinity, 20,000-step test,
warmup policy, and seven alternating measured pairs. All 15 navigation oracle
tests also passed in this optimized profile.

| Path | Baseline median, µs/step | Migrated median, µs/step | Change |
|---|---:|---:|---:|
| Prediction | 74.110 | 69.710 | −5.94% |
| Constraints + 10 Hz GNSS | 116.918 | 113.631 | −2.81% |

Baseline prediction samples ranged from 70.782–101.917 µs, including one slow
101.917 µs sample that was retained; migrated samples ranged from 68.436–71.067
µs. Aided ranges were 113.530–120.726 µs and 112.297–115.377 µs respectively.
The CSV identifies the two profiles separately. These observations support the
optimized profile on this host; they do not erase the slower no-LTO result or
predict Cortex-M4 cycle counts.

## Historical fixed storage

The pre-startup-change benchmark reported identical `size_of` results for both
measured versions:

| Type | Bytes in each historical version |
|---|---:|
| `NavigationFilter` | 2,480 |
| `SensorFusion` | 10,112 |
| `NominalState` | 104 |
| `Udu<21>` | 1,848 |
| `FilterConfig` | 496 |
| `Prediction` | 3,120 |
| `JointFactor<65>` | 8,128 |

`Factor<N, C>` keeps logical rows contiguous using transposed matrix backing.
Frame markers add no storage to the measured navigation objects. Object sizes
exclude temporary stack frames and interrupt/context-switch requirements.

## Cortex-M4 code and stack frames without LTO

The [paired link-only probes](https://github.com/yongkyuns/imu_gnss_fusion/blob/2ce83b82e5792a78460e3136ecde77ba4ed75bb3/tools/navigation_validation/algebra_migration_probes/README.md)
call the same constructor, IMU processing, GNSS processing, and solution output
with identical scalar inputs. The migrated probe supplies typed constructors.
They are fully linked `no_std` binaries with a synthetic entrypoint; neither is
a board startup program.

| Linked section | Baseline bytes | Migrated bytes |
|---|---:|---:|
| `.text` | 176,342 | 164,190 |
| `.rodata` | 2,688 | 3,072 |
| `.ARM.exidx` | 16 | 16 |
| GNU `size` read-only aggregate | 179,046 | 167,278 |
| `.data` / `.bss` | 0 / 0 | 0 / 0 |

The read-only aggregate decreases by 11,768 bytes, or 6.57%. Neither linked
symbol table contains Rust allocation entry points or `malloc`, `calloc`,
`realloc`, or `free`. Zero `.bss` does not imply zero RAM use: the probe puts its
filter on the stack. These figures describe this linked surface, not every
application or generic instantiation.

Static function frames below include local allocations and saved general/FPU
registers, derived from the emitted ARM prologues:

| Function | Baseline bytes | Migrated bytes |
|---|---:|---:|
| `NavigationFilter::condition` | 22,440 | 20,560 |
| `NavigationFilter::step_with_aperture` | 16,040 | 16,040 |
| `SensorFusion::from_prior` | 15,656 | 11,440 |
| `SensorFusion::solution` | 7,440 | 5,656 |
| `Prediction::gnss_from_dense` | 1,680 | 1,536 |
| `Prediction::integrated_constraints` | 1,736 | 2,016 |

These are **per-function frames, not peak call-chain stack bounds**. Inlining
and outlined helpers change where temporary storage lives. The migrated
integrated-constraint function calls the constraint constructor separately;
conditioning wrappers also changed their call structure. The data supports
neither a universal stack reduction nor a complete device stack budget. Large
frames existed in the baseline and still require application qualification.

Several avoidable temporaries were removed: large products borrow inputs and
write into existing output, conditioning writes directly into its numerical
result, and factorization borrows its coefficient slice once per pivot.
The measured `Udu<21>::factor_into<65>` no longer has the repeated matrix-index
panic path in its coefficient-update loop. Safe checks remain at pivot, slice,
and dynamic-dimension boundaries. No unchecked indexing was added to these
covariance algorithms.

## Cortex-M4 link with whole-program optimization

The paired probes were also fully linked with fat LTO, one codegen unit,
optimization level 3, and panic aborts for both implementations. The committed
probe builder was used for this separate comparison.

| Linked section | Baseline bytes | Migrated bytes |
|---|---:|---:|
| `.text` | 167,726 | 160,830 |
| `.rodata` | 636 | 636 |
| `.ARM.exidx` | 16 | 16 |
| GNU `size` read-only aggregate | 168,378 | 161,482 |
| `.data` / `.bss` | 0 / 0 | 0 / 0 |

The optimized migrated image is 6,896 bytes smaller, a 4.10% reduction. Both
profiles linked successfully without allocation entry points in their symbol
tables. These are optimized linked-image measurements, not sums of unlinked
object files. The earlier per-function frame table describes the no-LTO build;
it must not be treated as the optimized executable's peak stack requirement.

## Reproduction

Use separate baseline and migrated checkouts with cached dependencies. These
are the relevant host/library-assembly overrides:

```sh
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_PANIC=unwind
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=false
export CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=false
export RUSTFLAGS='' CARGO_ENCODED_RUSTFLAGS=''

cargo test --offline --manifest-path "$NAV_MANIFEST" --release \
  --test navigation_theory profile_navigation_runtime -- --ignored --nocapture

cargo rustc --offline --manifest-path "$NAV_MANIFEST" --release --lib \
  --target thumbv7em-none-eabihf -- --emit=asm
```

Set `NAV_MANIFEST` to each checkout's `sensor_fusion/Cargo.toml`. The review used
standalone manifests pointing at those same library/test sources to avoid
unrelated workspace dependencies. For the longer run, change the iteration
count only in temporary test copies, compile both first, then run the ignored
profile test with `--test-threads=1` and identical CPU affinity. Collect the
test's internal timings rather than Cargo/build wall time.

For the separate whole-program comparison, keep the other options identical
and set `CARGO_PROFILE_RELEASE_LTO=fat` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1` for **both** implementations. The paired
Thumb builder applies the same change with `--fat-lto`.

The probe directory provides a small builder that sets matched release options,
uses panic aborts for both binary builds, and writes section/symbol reports.
Generated assembly and binaries are not checked in. Compiler version, package
identity, codegen options, link selection, and board memory layout can change
the results; reproduce them for the intended firmware configuration.

## Correctness qualification

At the measured revisions, the original navigation theory suite passed 15
tests, with its host profile test ignored by default. All 26 original streaming
tests passed. Symbolic CSV
references, independent calculations, expected values, and tolerances were
preserved. The shared covariance suite at that point passed nine tests covering
correlated conditioning, exact zero pivots, tiny independent noise, inactive storage,
direct factor-block output, and rectangular f32/f64 covariance projection.
These checks establish numerical/API regression coverage. Hardware cycles,
interrupt latency, and worst-case execution time were not measured.

## After startup integration

A separate comparison on 2026-12-13 used exact main
`97a82901187b2be75c3025cdab1dcc155522e341` and the typed migration with that
startup fix integrated. The baseline sources came directly from that Git
revision. Source hashes were recorded for each measured version; each version
remained unchanged during its associated validation runs.

### Object storage after the startup integration

A small consumer imported both implementations and compared `size_of` on the
same `x86_64-unknown-linux-gnu` host. All nine measured types match:

| Type | Main `97a8290`, bytes | Integrated migration, bytes |
|---|---:|---:|
| `NavigationFilter` | 2,480 | 2,480 |
| `SensorFusion` | 15,576 | 15,576 |
| `MotionAlignment` | 4,304 | 4,304 |
| `NominalState` | 104 | 104 |
| `Udu<21>` | 1,848 | 1,848 |
| `FilterConfig` | 496 | 496 |
| `Prediction` | 3,120 | 3,120 |
| `JointFactor<65>` | 8,128 | 8,128 |
| `Config` | 704 | 704 |

The new startup state increases the facade's size relative to the historical
10,112-byte result in both implementations. These are inline host object sizes;
they exclude temporary stack frames and do not establish a complete embedded
memory budget.

### Cortex-M4 linked footprint after the startup integration

The existing paired probe builder was rerun against these two source trees
with `--fat-lto`, the same compiler, `thumbv7em-none-eabihf`, optimization level
3, one codegen unit, and panic aborts. The first integrated result was 656 bytes
larger. Symbol inspection found that two remaining separate sine/cosine pairs
kept the standalone cosine implementation linked alongside the combined
sine/cosine implementation already used by the shared rotation routines.

The heading-bootstrap and course-change pairs were changed to use the combined
operation. Only the migrated probe was relinked, with the same manifest and
build settings; the original baseline and intermediate images were preserved.
The existing matrix inverse remained unchanged.

| Linked section | Main `97a8290`, bytes | First integrated link, bytes | Final integrated link, bytes |
|---|---:|---:|---:|
| `.text` | 229,862 | 230,518 | 228,862 |
| `.rodata` | 828 | 828 | 828 |
| `.ARM.exidx` | 16 | 16 | 16 |
| Read-only aggregate | 230,706 | 231,362 | 229,706 |
| `.data` / `.bss` | 0 / 0 | 0 / 0 | 0 / 0 |

The final integrated probe is **1,000 bytes smaller than `97a8290`, a 0.433%
reduction**. The two-call-site cleanup removed 1,656 bytes relative to the
intermediate result, including the 1,592-byte standalone cosine body. The
standalone sine routine remains in use by the left Jacobian, which evaluates
different angles. These results describe linked code size and do not establish
a cycle-count improvement.

Neither final linked symbol table contains Rust allocation entry points or
`malloc`, `calloc`, `realloc`, or `free`; the probes keep their filter state on
the stack. These link-only entrypoints include streaming initialization and
processing code but do not provide device cycle counts, runtime stack bounds,
or a board memory layout.
The older host timing harness was not rerun because it exercises the direct
navigation filter and does not measure the new facade startup or sustained-turn
qualification.

### Integrated regression results

The integrated library passed 32 unit tests, including the original motion CSV,
implicit-derivative, rebasing, and manual-mount cases. The public integration
suites passed 15 navigation theory tests and all 30 streaming tests; their
runtime-profile test remains ignored unless explicitly requested. All four
release recorded-data gates were then run, with none ignored, and all four
passed again after the trigonometric cleanup:

- Default startup completed all nine bundled recordings.
- Covered-parking startup, navigation tracking, outage recovery, and mounting
  convergence passed the original acceptance limits.
- The known-installation-prior convergence experiment passed all nine recordings.
- Slow-creep startup preserved the quiet gravity information and passed its
  tracking and mounting-convergence limits.

All 45 reused IMU, GNSS, and reference gzip files matched exact main `97a8290`
by SHA-256. Expected values, independent reference calculations, CSV data, and
tolerances were preserved. These checks qualify the typed integration against
the existing behavior; no new runtime timing or worst-case execution claim is
made for the streaming facade.

## API ergonomics follow-up

This comparison isolates the API cleanup after integrating the separate
performance work in stack-algebra PR #67 and fusion PR #10. Both sides include
those optimizations:

- Baseline: unmodified production Rust sources and dependency revision from
  fusion main `94b6a1b0548ef1d804e046505f60e6d90be451b1`, using stack-algebra
  `e667e0bf9aabc60d5960dea2e7173f55ced5fb58`. That library tree is identical to
  its main merge commit `6c02fe40744ca73b2380f1dc4cc76d498e3dcd2f`.
- Updated callers: this API cleanup, pinned to stack-algebra
  `3f7ab1b0c764a4299e584d6b0f544a4fb9a9206f`, retaining the same filter and
  library optimizations while adopting the ergonomic APIs.

The builder supplied the same `migrated.rs` entrypoint to both consumers using
`--baseline-fixture`. Both used Rust 1.100.1, LLVM 23.1.5,
`thumbv7em-none-eabihf`, optimization level 3, fat LTO, one code generation unit,
and panic aborts. All shared package lock entries matched apart from the
intended stack-algebra revision and the probe package name. Source hashes were
checked before and after the builds; neither source snapshot changed during
measurement.

### Matched linked footprint

| Linked section | Fusion main `94b6a1b`, bytes | API cleanup on library `3f7ab1b`, bytes |
|---|---:|---:|
| `.text` | 204,806 | 204,798 |
| `.rodata` | 828 | 828 |
| `.ARM.exidx` | 16 | 16 |
| Read-only aggregate | 205,650 | 205,642 |
| `.data` / `.bss` | 0 / 0 | 0 / 0 |

The API cleanup is **8 bytes smaller** in this matched consumer. Neither
linked symbol table contains Rust allocation entry points or `malloc`, `calloc`,
`realloc`, or `free`. The probe stores its filter on the stack, so zero `.bss`
does not imply zero runtime RAM use. These are linked-image measurements, not
physical cycle counts or peak stack bounds.

Before fusion PR #10 merged, the same comparison on fusion `77655f0` measured
217,234 bytes with library `6c02fe4` and 217,202 bytes with this API cleanup
(32 bytes smaller). The earlier 12,472-byte reduction from adopting library
PR #67, and the subsequent reduction from fusion PR #10, belong to those
separate optimization changes. They are not attributed to this API cleanup.

### Changes retained after measuring the first port

Before integrating library main `6c02fe4`, the first API port grew the same
consumer by 792 bytes. These earlier trials used fusion `77655f0` and library
`fd7d820` as their baseline; the initial port used library `bed2679`. An isolated
local control reproduced the initial linked result exactly.

| Earlier trial on the previous library foundation | Read-only bytes | Change from its baseline |
|---|---:|---:|
| Baseline | 229,706 | — |
| Initial API port | 230,498 | +792 |
| Original active-size guard restored inside the private kernels | 229,826 | +120 |
| Guard plus small segment values copied into local variables | 229,682 | −24 |

The original single `size <= N` guard is retained inside the private solve
kernel, where it makes the upper bound explicit before the indexed loops. The
deprecated public wrapper delegates to that same kernel without another guard.
In the earlier build, this restored the `Udu<10>` solve body from 1,424 bytes to
the baseline's 778 bytes. `Marginal` still owns its validated active size; callers
do not pass a separate count.

`DynamicsDerivative::apply` uses the new segment accessors but retains owned
three- and four-component local values. This restored its body from 1,120 bytes
to the baseline's 972 bytes. Large factors and workspaces remain borrowed.
Both adjustments preserve the existing arithmetic order and introduce no new
numerical tolerance, variance floor, or normalization. They were retained in
the final pinned comparison above.

### Inline object storage

The existing nine-type `size_of` probe was reused on
`x86_64-unknown-linux-gnu`, comparing the same final source/dependency pair:

| Type | Baseline bytes | API cleanup bytes |
|---|---:|---:|
| `NavigationFilter` | 2,408 | 2,408 |
| `SensorFusion` | 15,136 | 15,136 |
| `MotionAlignment` | 4,192 | 4,192 |
| `NominalState` | 104 | 104 |
| `Udu<21>` | 1,848 | 1,848 |
| `FilterConfig` | 428 | 428 |
| `Prediction` | 3,032 | 3,032 |
| `JointFactor<65>` | 8,128 | 8,128 |
| `Config` | 640 | 640 |

All nine inline sizes are unchanged. This pass did not repeat the historical
host timing experiment or measure physical MCU execution time or peak stack.

### Numerical regression checks

The combined source passed all 84 navigation tests (38 unit, one output
projection, 15 theory, and 30 streaming) in both `no_std` and `std`
configurations. Strict Clippy passed with
`--all-targets --all-features -- -D warnings`.
The final check includes all three profiling examples; two intentionally unused
covariance results use explicit discards for the new `must_use` warning.
The existing runtime-profile test remained ignored.

All four recorded release gates also passed with `std`, matching the production
tools: covered-parking startup, tracking, and outage recovery; default startup
across nine recordings; known-prior local convergence across nine recordings;
and slow-creep startup and tracking. The recorded test source and tolerances
were unchanged from fusion main `94b6a1b`. All 45 dataset inputs used by those
gates were checked against that revision, and
the source and input snapshots remained unchanged throughout validation.
These checks establish compliance with the existing regression tolerances;
they do not assert bitwise equality across library revisions.

## Checked algebra and cached rotation matrices

The next API pass keeps frame types on cached observation matrices and moves
the initialization Jacobian's inverse validation into shared algebra. It adds
no persistent filter state. GNSS input conversion reuses its existing matrix
for the velocity transformation as well as uncertainty propagation.

The comparison uses fusion main `4b878302271e39047e89d5a06eedbd0ffc77514a`
and library main `e0ec4e5f5a1c61416786f31045e636c294c9a323` as its baseline.
The baseline library runtime source matches the previously pinned `3f7ab1b`.
The migrated sources were library `f9de2ffaa8f671121fa08add58fd27c27222a109`
and fusion `e7c3dfc1a453595757d9c0b1c96df086415915cd`. These measurements
preceded the platform-math and newer navigation changes; they are not a new
footprint comparison against the subsequently integrated main branches.
Both consumers use the same `migrated.rs` entrypoint and cached registry
dependencies. Rust 1.100.1 (`20ddd0171`, LLVM 23.1.5),
`thumbv7em-none-eabihf`, optimization level 3, fat LTO, one code generation unit,
and panic aborts match across the pair.

| Linked section | Baseline bytes | Checked/frame API bytes | Difference |
| --- | ---: | ---: | ---: |
| `.text` | 204,798 | 204,726 | −72 |
| `.rodata` | 828 | 828 | 0 |
| `.ARM.exidx` | 16 | 16 | 0 |
| Read-only total | 205,642 | 205,570 | −72 |
| `.data` / `.bss` | 0 / 0 | 0 / 0 | 0 |

The first port grew `.text` by 2,240 bytes. Keeping the shared normalization
algorithm expressed with fixed-size arrays preserved the previous quaternion
code generation. Raw Jacobian products retain small owned matrices, avoiding
an extra outlined reference-product instantiation. Checked LU solves validate
finite, nonzero pivots and the final solution; nonfinite off-diagonal factors
propagate through substitution. This avoids redundant full-factor scans and a
large intermediate factor result while retaining the numerical failure checks.
Zero-column right-hand sides still validate all factors explicitly because no
substitution runs.

The framed matrix stores exactly nine scalars and its frame markers occupy no
storage. Its conversion and inverse codegen probes are exact aliases of the
raw expressions on x86-64 and Cortex-M4. Vector rotation, matrix composition,
and reuse probes have the same arithmetic and instruction counts, with some
scheduling or register differences. The library's access-codegen consumer
contains the reproducible pairs.

Numerical checks are explicit work: these results do not make checked inversion
or normalization free. They show that the integrated API changes did not grow
this matched linked workload. The probe keeps the filter on its stack; zero
static RAM does not imply zero runtime RAM use. Physical MCU execution time and
peak stack have not been measured in this pass.

The shared-library source passed 234 unit/integration tests and 103 doctests,
including compile-fail frame and immutable-coefficient examples. The navigation
source passed its 84 tests in both `std` and `no_std` configurations. Strict
Clippy passed for the exercised library targets and all navigation targets,
including profiling examples. All four existing recorded release gates passed
with their original expectations and tolerances; dataset files were verified
against fusion main before replay.

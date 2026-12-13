# Algebra migration: measured performance

The typed migration preserves the measured filter object sizes and existing
numerical expectations. The linked Cortex-M4 probe is smaller. In the measured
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

## Fixed storage

The benchmark reports identical `size_of` results for both versions:

| Type | Bytes in each version |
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

The [paired link-only probes](../tools/navigation_validation/algebra_migration_probes/README.md)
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

The original navigation theory suite passes 15 tests, with its host profile
test ignored by default. All 26 original streaming tests pass. Symbolic CSV
references, independent calculations, expected values, and tolerances were
preserved. The shared covariance suite passes nine tests covering correlated
conditioning, exact zero pivots, tiny independent noise, inactive storage,
direct factor-block output, and rectangular f32/f64 covariance projection.
These checks establish numerical/API regression coverage. Hardware cycles,
interrupt latency, and worst-case execution time were not measured.

# Algebra cleanup measurements

The matched comparison against the streamed runtime reduced allocated Thumb sections
from **253,520 to 253,404 bytes**, a difference of **116 bytes**. All nine checked
object layouts stayed the same. That comparison measured linked size and object
layout; the host timing and function-frame measurements on this page belong to
earlier implementations.

Read each result with its source scope:

| Comparison | Fusion revisions | Evidence collected |
| --- | --- | --- |
| Streamed runtime | `9be33df` → `b8396e6` | Linked sections and target object layouts. |
| Earlier readiness integration | `19772bbb` → `172ad599` | Linked sections and target object layouts. |
| Earlier isolated cleanup | `1e168337` → `6b563116`, with stable-source equivalence checked at `c0b38cdf` | Linked sections, individual function frames, object layouts and host profiles. |

The [algebra reference](algebra-migration.md) describes the current implementation
and consumer API. Here, **B means bytes**; timing tables report **microseconds per
call (µs/call)**.
All results are retained at their named revisions rather than treated as a
measurement of any later build.

## Streamed runtime: linked size and object layout

The completed cleanup is compared with the streamed baseline
`9be33dfec980dbbaf318963bf9887f994bbef403`, using the same algebra revision
`1b56af6c405ebca63554683be78f2456662e61bf` on both sides. The cleaned source is
`b8396e6fa2f10eb33c943259c3ce15bb54442fe3` (the same tree as locally measured
`9b66eb8b3e1111104a35a3be88d28f62177cdea7`).

| Allocated section | Streamed main B | Final cleanup B | Difference B |
|---|---:|---:|---:|
| `.text` | 252,650 | 252,570 | −80 |
| `.rodata` | 854 | 818 | −36 |
| `.ARM.exidx` | 16 | 16 | 0 |
| **Total** | **253,520** | **253,404** | **−116** |

All nine checked object sizes and alignments remain equal. On Thumb, `SensorFusion`
is 15,120 B, `NavigationFilter` 2,408 B, and `Prediction` 1,160 B. The
`JointFactor<65, 10>` diagnostic describes the dense/reference workspace; the
production runtime retains the streamed physical-block implementation.

The {download}`streamed object-layout table <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/streamed-object-layouts.csv>`
lists the sizes and memory alignments of all nine checked types.

The comparison verifies matching compiler settings, registry versions,
algebra source, and probe workload. The fixture changes only its import from
`math` to `geodetic`; both re-export the same vector types. Rust 1.100.0,
`thumbv7em-none-eabihf`, explicit portable math, opt3, fat LTO, one codegen unit,
and panic abort are unchanged. See the {download}`paired comparison <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/streamed-comparison.json>`
and {download}`build inputs <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/streamed-measurement-inputs.json>`.

This comparison measures linked size and target object layout only. It provides no
runtime timing or whole-stack bound. The streamed baseline is larger than the
earlier fixed-workspace revisions below. Comparisons must use the paired revisions
in each table; combining the tables would confound the algebra cleanup with the
conditioning redesign.

## Historical measurements before streamed conditioning

The remaining measurements use the earlier fixed joint-row workspace. Streamed
physical-block conditioning subsequently replaced that implementation. These timing
and frame tables therefore describe historical binaries; the first section above
contains the separate linked-size comparison against the streamed runtime.

With the alignment-readiness change present on both sides, the earlier cleanup
reduced the linked Thumb probe from **219,790 to 216,898 allocated bytes** (−2,892
B, −1.32%). This pair uses baseline `19772bbb` and cleanup `172ad599`; its section
and layout results are retained below.

The detailed host profiles and function-frame tables use the isolated cleanup
measured before readiness integration. The stable source is fusion
`c0b38cdf8a97928603c134bed91085c967ff9232` with algebra
`2d3feb39a7fce30ee92b1bacf58b431aa3217ac6`; the measured binary revisions and
equivalence check are listed next.

In that isolated pair, the linked Thumb probe decreased from **219,430 to 216,466
allocated bytes** (−2,964 B, −1.35%). `Prediction` storage fell from **3,032 to
1,160 bytes** on both targets. Several individual function frames were smaller; the
probe entry frame increased by 16 bytes. Neither linked Thumb probe contained
allocator entry points or undefined symbols.

The full-solution query had a **4.9% higher host median** in these runs. The profile
is a measurement of the stated workload and binaries. Physical MCU timing was not
measured.

### Revisions and setup

| Input | Fusion | Algebra |
|---|---|---|
| Baseline | `1e168337d8c7dd6dd159ec31a7646acde11a01c7` | `f8503bb92bcd99670396371236dfc9f3551a9469` |
| Measured final | `6b56311693e837c5ff9c08c7459ecf46ab5afb09` | `582db247b4f917360dbf3dc2e804582c32e396d9` |
| Reviewed stable source | `c0b38cdf8a97928603c134bed91085c967ff9232` | `2d3feb39a7fce30ee92b1bacf58b431aa3217ac6` |

Baseline algebra has the same source tree as fusion's pinned `d8df228`. Stable
algebra has the same tree as the measured revision. Stable fusion has the same tree
as `9df18f53`; its changes from the measured source are the dependency pin and
removal of a constant alias. A separate linked check confirms identical addresses,
sizes and SHA-256 values for **every allocated section**. The tables below retain
the original measured snapshot identities. This check establishes unchanged linked
Thumb code for the stable source; host timings remain observations of the measured
binaries.

Both sides use Rust **1.100.0** (`0ef1bc386`, LLVM 23.1.5), optimization level 3, fat LTO, one codegen unit, panic abort, debug info/assertions/overflow checks off, and incremental compilation off. Registry versions and features are matched. Host math uses explicit `std`; Thumb uses explicit `portable-math`, with default features disabled. Exact source trees, flags, registry versions and binary hashes are retained in the {download}`measurement inputs <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/measurement-inputs.json>` and {download}`embedded evidence <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/embedded-evidence.json>`.

### Linked Thumb sections

| Section | Baseline B | Final B | Difference B |
|---|---:|---:|---:|
| `.text` | 218,586 | 215,658 | −2,928 |
| `.rodata` | 828 | 792 | −36 |
| `.ARM.exidx` | 16 | 16 | 0 |
| **Total** | **219,430** | **216,466** | **−2,964** |

These are sums of allocated sections, excluding nonloaded ELF metadata and address
gaps. The `thumbv7em-none-eabihf` probe uses the existing IMU/GNSS/solution entry
points; it is not a complete board startup image. Neither side has data/bss
sections.

### Individual function frames

| Function | Baseline B | Final B |
|---|---:|---:|
| Probe `_start` | 26,760 | 26,776 |
| `NavigationFilter::condition` | 21,472 | 18,128 |
| `Prediction::new` | 6,384 | 2,432 |
| `Prediction::dense` | 2,640 | 1,264 |
| `MotionAlignment::advance` | 7,264 | 7,264 |
| `MotionAlignment::finish` | 11,584 | 10,528 |
| `SensorFusion::try_manual_alignment` | 22,968 | 21,128 |
| Gravity-prior refinement | 11,528 | 10,792 |
| `VelocityProjection::apply` | 560 | 96 |

Metadata uses the same compiler with diagnostic-only `RUSTC_BOOTSTRAP=1` and
`-Z emit-stack-sizes`. Each metadata build has byte-identical allocated sections to its
ordinary release ELF. These are **static individual function frames**, not
whole-stack high-water measurements. Do not sum them without valid
call-path/lifetime analysis.

### Runtime object storage

On Thumb, these are unchanged: `SensorFusion` 15,120 B; `NavigationFilter` 2,408 B;
`MotionAlignment` 4,192 B; `NominalState` 104 B; `Udu<21>` 1,848 B;
`JointFactor<65>` 8,120 B; `Config` 640 B; `FilterConfig` 428 B. Only `Prediction`
changes: **3,032 → 1,160 B**. Memory alignment is unchanged for every checked type.

Host sizes are also unchanged except `Prediction`; `SensorFusion` is 15,136 B and `JointFactor<65>` is 8,128 B there. Values come from compiler-evaluated `size_of`/`align_of` constants for each target, extracted from a separate constant-only object. No layout data was added to the measured probe. The object sizes and memory alignments are retained in
{download}`object-layouts.csv <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/object-layouts.csv>`.
The one-parameter `JointFactor<65>` spelling belongs to those historical
revisions; the current inspection API uses `JointFactor<C, M>`.

### Host profiles

Six alternating AB/BA rounds ran on logical CPU 8, with five internal repetitions per profile. Kernel count is 5,000 (the existing motion-alignment workload caps at 2,000), output count 20,000, and complete-filter count 2,000. Values are medians of round medians. {download}`host-raw.csv <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/host-raw.csv>`
preserves individual kernel/runtime repeats and the output example's original
minimum/median/maximum summaries.

Both complete-filter workloads retain bit-identical terminal checksums in every run:
`42cc73ac` for prediction and `3c38051b` for constraints plus 10 Hz GNSS. This is a
workload sanity check, not a substitute for numerical-reference tests.

The full-solution query's round medians span 4.378–4.692 µs in baseline and
4.633–4.776 µs in final. A prior library-only comparison had different timings
despite identical normalized instructions, constants and call targets in the
solution path. The retained final solution has 2,233 instructions versus baseline's
2,290. An isolated staging alternative restored baseline's exact instruction stream,
but added 904 Thumb bytes and had a 2.2% higher median than final in a short paired
run; it was rejected. These checks show why shared-host differences cannot be
attributed universally to additional algebra work. No physical MCU timing or
worst-case execution-time claim is made.

The operation names below are the labels emitted by that historical probe.
The {download}`host summary <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/host-summary.csv>`
and {download}`function-frame records <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/function-frames.csv>`
retain the underlying measurements.

| Operation | Baseline µs/call | Cleanup µs/call | Observed change |
|---|---:|---:|---:|
| `Prediction::new` | 2.502727 | 2.250910 | -10.06% |
| `Prediction::dense` | 1.991129 | 2.030434 | +1.97% |
| `Prediction::integrated_constraints` | 1.396602 | 1.364161 | -2.32% |
| `MotionAlignment::propagate` | 7.683439 | 7.622516 | -0.79% |
| `Udu::factor21x41` | 24.789567 | 25.046843 | +1.04% |
| `Udu::transform21` | 43.241861 | 43.167668 | -0.17% |
| `condition0` | 24.874209 | 25.291234 | +1.68% |
| `condition2` | 29.687419 | 29.674416 | -0.04% |
| `condition4` | 32.389532 | 32.514969 | +0.39% |
| `condition10` | 55.342267 | 56.395598 | +1.90% |
| `NavigationFilter::prediction` | 24.116997 | 22.826417 | -5.35% |
| `NavigationFilter::constraints_10HzGnss` | 126.385786 | 120.667711 | -4.52% |
| `motion` | 0.027433 | 0.027033 | -1.46% |
| `full_solution` | 4.510039 | 4.731024 | +4.90% |
| `health` | 0.902775 | 0.875385 | -3.03% |

### Linked footprint after readiness integration

A second historical comparison includes the alignment-readiness change in both the
baseline and the cleaned implementation:

- Baseline fusion: `19772bbb3e0547c830d87f35cf66fd881fd934de`, using the prior
  algebra source `f8503bb92bcd99670396371236dfc9f3551a9469`.
- Integrated cleanup: `172ad59927f4cb06e1bfdacf6bfdb6a0d6001034`, using
  `2d3feb39a7fce30ee92b1bacf58b431aa3217ac6`. Its source tree is identical to
  local measured merge `42c6e7162d06deaa2b3e5230cb7b0d212038b9ab`.

The compiler, target, portable-math selection, probe inputs and optimized profile
are the same as above.

| Section | Updated main B | Integrated cleanup B | Difference B |
|---|---:|---:|---:|
| `.text` | 218,946 | 216,090 | −2,856 |
| `.rodata` | 828 | 792 | −36 |
| `.ARM.exidx` | 16 | 16 | 0 |
| **Total** | **219,790** | **216,898** | **−2,892** |

All checked Thumb object sizes and alignments remain equal between these two
revisions except `Prediction`, which decreases from 3,032 to 1,160 bytes.
`SensorFusion` is 15,120 bytes, `Config` 640 bytes, `NavigationFilter` 2,408
bytes, and `MotionAlignment` 4,192 bytes on each side. This comparison repeats
linked-size and target-layout checks only; the host timing and function-frame
tables above retain their original source scope. Both linked probes have no
data/bss sections, allocator symbols or undefined symbols. The {download}`updated-main inputs and hashes <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/updated-main-measurement-inputs.json>` retain the separate comparison.

### Design decisions for the earlier conditioner

Before streamed conditioning, an initial compact implementation instantiated
separate 65-column/10-row and 45-column/4-row conditioners. Its linked probe grew to
242,506 bytes, 23,076 bytes above the isolated baseline. The measured pre-streaming
version instead shared one 65-column conditioner across navigation intervals,
reducing its function frame without duplicating the conditioning code. Its physical
gates used bounded three-row marginals, while its public conditioner retained the
then-current ten-row capacity. These choices describe the earlier workspace, not the
current streamed block implementation.

The library review also rejected overlapping writable strided layouts before
in-place mutation, retained optimized contiguous dispatch, and kept the existing
full-width triangular loop compact. Updating the library alone while keeping the
baseline consumer unchanged produced exactly the same 219,430 allocated bytes in the
matched Thumb probe.

## Reproduction

The [evidence directory](https://github.com/yongkyuns/imu_gnss_fusion/tree/main/tools/navigation_validation/algebra_migration_probes/unified-api-20261214)
contains raw samples, summary CSV files, source identities, compiler settings
and binary hashes. Select the comparison first, then use its paired manifests,
source revisions and registry versions. The streamed comparison records these in
`streamed-measurement-inputs.json`; the earlier profiles use
`measurement-inputs.json`.

Use Rust 1.100.0. In the command below, `baseline` and `candidate` name the two
checkouts, their corresponding `_manifest` variables name the source-linked
fixture manifests, and the final two variables name output directories. The
original helper command is retained in
{download}`thumb-helper-command.json <../tools/navigation_validation/algebra_migration_probes/unified-api-20261214/thumb-helper-command.json>`;
the equivalent invocation is:

```sh
python3 "$candidate/tools/navigation_validation/algebra_migration_probes/build_thumb.py" \
  --baseline "$baseline_manifest" \
  --baseline-fixture "$baseline/tools/navigation_validation/algebra_migration_probes/migrated.rs" \
  --migrated "$candidate_manifest" --out "$probe_output" \
  --target-dir "$qualification_target" --fat-lto \
  --baseline-features portable-math --migrated-features portable-math
```

For native examples, use `--release --no-default-features --features std` and the
same opt3/fat-LTO/one-codegen-unit/abort settings. Build the existing
`navigation_kernel_profile` and `navigation_output_profile` examples, pin their
executables to one logical CPU, and alternate order. The supplied
`native_runtime_profile.rs` wraps the unchanged
`navigation_wasm_profile.rs::profile_core` workload; its relative module path
assumes the committed `unified-api-20261214/` directory. Register it as an example
in each fixture manifest and use the same profile. Kernel samples are supplied as
positional `5000`; the runtime wrapper uses positional `2000`.

All measured workloads differ only by the `math` → `geodetic` module paths. Ordinary
release builds do not need `RUSTC_BOOTSTRAP`; that variable is used only for the
optional function-frame metadata diagnostic. Exact environment flags, source hashes,
binary hashes, matching allocated bytes, allocator scans, object layouts and raw
host observations accompany this summary.

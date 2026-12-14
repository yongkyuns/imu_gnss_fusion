# Algebra migration probes

The 2026-12-14 unified-product and compact-prediction comparison is documented
in [the algebra cleanup report](../../../docs/algebra-api-performance.md).
Its raw samples and build inputs are retained in `unified-api-20261214/`.
The older measurements below describe the earlier typed API migration.

`baseline.rs` targets navigation commit
`2cc28efef6d483f1523d84a278f788fa4f7be362`; `migrated.rs` supplies typed inputs
for migration `2ce83b82e5792a78460e3136ecde77ba4ed75bb3`.
Both call the same streaming methods with identical scalar values. These are
link-only `no_std` entrypoints, without a board vector table or memory map.
They are not firmware to flash onto a device.

The report is in
[`docs/algebra-migration-performance.md`](../../../docs/algebra-migration-performance.md).
`host_profiles.csv` retains all samples from both CPU-pinned profiles,
including each warmup pair. The `profile` column distinguishes no LTO with 16
codegen units from fat LTO with one unit. Each path ran 20,000 steps. These
samples predate startup fix `97a82901187b2be75c3025cdab1dcc155522e341`; they do
not measure the later integrated facade or its added startup state.
The report's **After startup integration** section contains a separate current
object-size and fat-LTO linked-footprint comparison. That linked comparison uses
the same probe sources against main `97a8290` and the integrated typed branch;
it does not replace the historical host samples.

With Python 3.11+, Rust's `thumbv7em-none-eabihf` target, GNU `size`/`nm`, and
cached Cargo dependencies available, build against two manifests:

```sh
python tools/navigation_validation/algebra_migration_probes/build_thumb.py \
  --baseline /path/to/baseline/sensor_fusion/Cargo.toml \
  --migrated /path/to/migrated/sensor_fusion/Cargo.toml \
  --out /tmp/algebra-migration-probes
```

Both dependencies disable default features. For the current core, add
`--migrated-features portable-math` (and `--baseline-features portable-math` if
the baseline also requires explicit math selection). Leave these options empty
when reproducing the older revisions above, which predate that feature.

An optional `--target-dir` reuses a Cargo cache. The builder accepts ordinary
package manifests or standalone source-linked manifests and creates isolated
consumers. Both use release opt-level 3, 16 codegen units, no LTO, panic aborts,
one build job, and disabled incremental compilation. It saves build diagnostics,
ELF files, section sizes, and symbol tables under the output directory. Different
linker scripts, compilers, or profiles can change the sizes. Add `--fat-lto` for
the separate whole-program profile, which enables fat LTO and one codegen unit
for both consumers and their dependencies. Use different output directories
when retaining both profiles.

When comparing two revisions that both use the typed API, give the same typed
entrypoint to both consumers with `--baseline-fixture`:

```sh
python tools/navigation_validation/algebra_migration_probes/build_thumb.py \
  --baseline /path/to/baseline/sensor_fusion/Cargo.toml \
  --migrated /path/to/migrated/sensor_fusion/Cargo.toml \
  --baseline-fixture tools/navigation_validation/algebra_migration_probes/migrated.rs \
  --out /tmp/algebra-api-probes \
  --fat-lto
```

This avoids measuring a difference in the probe's inputs or called entrypoints.
Keep both generated consumer lockfiles and check that registry package versions
and checksums match; only the intended library revision and probe package name
should differ. Fetch an uncached Git revision with Cargo before rerunning the
offline builder. The source snapshots must remain unchanged throughout each
comparison.

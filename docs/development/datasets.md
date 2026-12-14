# Dataset Maintenance

This page describes how to package datasets for the hosted browser visualizer or
CI validation. Users who only want to load data should start with
[](../data-and-simulation.md) and [](../tools/visualizer.md).

## Packaging Generic Replay

Use `scripts/package_dataset.py` to create a deterministic package from a
generic replay directory. The package contains `manifest.json`, `imu.csv.gz`,
`gnss.csv.gz`, and any optional reference streams present in the source
directory.

The script packages one dataset directory. It does not update browser or CI
manifest lists by itself.

Packaging and hosted validation accept the 13 required GNSS columns and optional
columns identified by name, including the existing 14/17-column layouts. Legacy
`heading_rad` means course for display; only `independent_heading_rad` supplies
an independent car-heading prior. The package manifest records the actual
columns. Missing velocity and angle fields may be `NaN`; required position,
accuracy and time fields remain finite. See [](../data-and-simulation.md) for
units and availability semantics.

## Packaging iOS Recordings

First export `.motionfusion` into a generic replay directory:

```bash
cd mobile/ios
python3 scripts/export_motionfusion.py ~/Downloads/session.motionfusion --output-dir /tmp/session-web
```

Then package the exported generic replay with the repo-level dataset packaging
tools. iOS recordings usually do not include reference attitude, position,
mount, or motion streams, so those overlays are absent unless generated
separately.

The exporter preserves valid position fixes without velocity, reports rejected
position-accuracy records, and carries horizontal velocity correlations through
the covariance extension. It does not manufacture down velocity or independent
heading from course.

## Hosted Manifests

The browser dataset picker reads `web/datasets/manifest.json`. The hosted
generic dataset validation job reads `.github/datasets/generic-datasets.json`.
Keep those manifests aligned when adding or replacing hosted datasets.

The manifest is the maintained catalog. See
[](../data/hosted-datasets.md) to choose a recording by its purpose.

## Validation

Validate hosted generic datasets with:

```bash
node scripts/validate_generic_datasets.mjs \
  --manifest .github/datasets/generic-datasets.json \
  --cache-dir .cache/generic-datasets \
  --work-dir target/generic-datasets \
  --smoke-profile
```

Browser-facing Pages validation also checks that dataset URLs are safe and that
referenced core files are fetchable from the assembled static artifact.

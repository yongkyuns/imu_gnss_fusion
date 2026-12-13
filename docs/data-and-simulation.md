# Data And Simulation

The common replay format is hardware-agnostic and uses timestamped IMU/GNSS CSV files. Synthetic scenarios and field recordings both convert into this format so the replay, evaluation, and visualizer paths stay shared.

## Generic Replay Directory

Required files:

`imu.csv`

```text
t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2
```

`gnss.csv`

```text
t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps,heading_rad
```

IMU gyro and acceleration columns use fixed-calibrated sensor axes. The adapter must establish the physical mean aperture represented by each row before treating rows as independent interval means. GNSS velocity and standard-deviation columns are local NED. `heading_rad` may be `NaN` when heading is unavailable.

GNSS files may append exactly three covariance columns:

```text
vel_cov_ne_m2ps2,vel_cov_nd_m2ps2,vel_cov_ed_m2ps2
```

These are the north/east, north/down and east/down velocity covariances in
$\mathrm{m}^2/\mathrm{s}^2$. The existing standard-deviation columns supply the
diagonal variances. Legacy 14-column files retain their diagonal-covariance
meaning; the 17-column form preserves supplied velocity correlations.

Unavailable velocity components and their standard deviations use `NaN`.
Finite velocity components with positive finite standard deviations select a
three-dimensional or horizontal likelihood; absent horizontal uncertainty
selects a position-only observation. A genuinely known raw horizontal speed
may remain available for stationary qualification even when its covariance is
unavailable. Unknown raw speed must remain `NaN`: a zero value claims knowledge
of zero speed. Position, its accuracy, timestamps and any supplied covariance
cross terms must remain finite.

Phone exports retain horizontal speed/course covariance, omit unmeasured down
velocity and preserve position-only fixes. Course does not populate independent
`heading_rad`. Missing receiver accuracy is not replaced by a tuning default.

Optional reference files can provide attitude, position, motion, and mount streams for plots and evaluation. Reference data is not a normal runtime input unless a tool explicitly runs manual mount mode from reference mount.

## Hosted Data

See [](data/hosted-datasets.md) for the checked-in hosted manifest.

## Synthetic Scenarios

The repository includes 14 `.scenario` files under `tools/motion_profiles`. They cover city blocks, figure-eight paths, grade/stops, high-speed straight motion, roll/pitch excitation, and robustness cases.

Generate a synthetic replay directory:

```bash
cargo run --release -p fusion_tools --bin export_synthetic_replay_generic -- \
  --motion-def tools/motion_profiles/city_blocks_15min.scenario \
  --noise low \
  --output-dir /tmp/city-blocks
```

## Dataset Packaging And Validation

Hosted datasets are static packages: `manifest.json`, `imu.csv.gz`,
`gnss.csv.gz`, and optional gzip reference streams. `scripts/package_dataset.py`
validates CSV headers, row counts, time bounds, byte counts, and SHA-256 hashes
before writing the package manifest. It accepts an existing generic replay
directory or output from the synthetic replay exporter.

iOS packaging is layered on top of the same generic format.
`scripts/package_ios_motionfusion_dataset.py` runs
`mobile/ios/scripts/export_motionfusion.py` to convert `.motionfusion` JSON into
generic `imu.csv`/`gnss.csv`, then calls `scripts/package_dataset.py` and upserts
the web and CI dataset manifests. Browser loading consumes those manifest entries
and fetches required IMU/GNSS streams plus optional references.

Detailed publication commands and CI validation behavior live in
[](development/datasets.md).

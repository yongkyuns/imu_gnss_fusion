use anyhow::Result;
use fusion_tools::eval::consistency::{ConsistencyConfig, run_campaign};
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let config = ConsistencyConfig {
        runs: args[4].parse()?,
        first_seed: 32001,
        imu_hz: 100,
        covariance_stride: args[2].parse()?,
        pseudo_stride: args[3].parse()?,
        cases: [
            "vehicle_constraints",
            "figure_eight",
            "outage_120",
            "pitch_roll",
            "bias_random_walk",
            "slip_qualified",
        ]
        .map(str::to_string)
        .to_vec(),
        ..ConsistencyConfig::default()
    };
    let report = run_campaign(config)?;
    report.write(Path::new(&args[1]))?;
    Ok(())
}

//! Headless matched-law host experiment. Statistical failures remain in the
//! report, separate from command failures or inability to write the report.
use anyhow::{Result, ensure};
use clap::Parser;
use fusion_tools::eval::rate_acceleration_campaign::{MatchedCampaignConfig, run};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Matched motion/prior validation for the host rate/acceleration reference")]
struct Args {
    #[arg(long, default_value_t = 128)]
    runs: usize,
    #[arg(long, default_value_t = 51001)]
    seed: u64,
    #[arg(long, default_value_t = 5)]
    duration_s: u16,
    #[arg(long, default_value_t = 100)]
    imu_hz: u16,
    /// White angular-jerk intensity, rad^2/s^5; distinct from gyro white noise.
    #[arg(long)]
    jerk_density: f64,
    /// Numerical mechanization subdivisions within a physical IMU aperture.
    #[arg(long, default_value_t = 2)]
    substeps: u16,
    #[arg(long, default_value_t = 4000)]
    truth_hz: u32,
    #[arg(long, default_value_t = 0.0025)]
    gnss_phase_s: f64,
    /// Fresh output directory. An existing report.json is never overwritten.
    #[arg(long)]
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.output.join("report.json").exists(),
        "output already contains report.json; choose a fresh directory"
    );
    let report = run(MatchedCampaignConfig {
        runs: args.runs,
        first_seed: args.seed,
        duration_s: args.duration_s,
        imu_hz: args.imu_hz,
        jerk_density_rad2_s5: args.jerk_density,
        integration_substeps: args.substeps,
        truth_hz: args.truth_hz,
        gnss_phase_s: args.gnss_phase_s,
    })?;
    report.write(&args.output)?;
    println!(
        "Matched runs: {}/{} complete; {} failed; {} timing rejections",
        report.completed_runs, report.requested_runs, report.failed_runs, report.timing_rejections
    );
    println!("Report: {}", args.output.join("report.json").display());
    Ok(())
}

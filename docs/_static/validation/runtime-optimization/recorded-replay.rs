use anyhow::{Result, anyhow};
use fusion_tools::{
    datasets::generic_replay::{
        fusion_gnss_sample, fusion_imu_sample, load_gnss_samples, load_imu_samples,
    },
    eval::replay::{ReplayEvent, for_each_event},
};
use sensor_fusion::{Config, SensorFusion, navigation::StepReport};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let mut file = BufWriter::new(File::create(&args[2])?);
    let rate: u16 = args[3].parse()?;
    let mut config = Config::rank_two_turn_baseline();
    config.filter.pseudo_measurement_stride = core::num::NonZeroU16::new(100 / rate).unwrap();
    config.filter.covariance_stride = core::num::NonZeroU16::new(args[4].parse()?).unwrap();
    let mut fusion = SensorFusion::with_config(config).map_err(|e| anyhow!("{e:?}"))?;
    let imu = load_imu_samples(dir)?;
    let gnss = load_gnss_samples(dir)?;
    let mut last = f64::NEG_INFINITY;
    let mut counts = [[0usize; 2]; 4];
    let mut timing = 0usize;
    let mut observer = |fusion: &SensorFusion, report: &StepReport| {
        timing += usize::from(report.timing_rejected);
        for (i, b) in report.diagnostics.blocks.iter().enumerate() {
            counts[i][0] += usize::from(b.present);
            counts[i][1] += usize::from(b.accepted);
        }
        if report.epoch_s - last >= 0.99 {
            if let Some(nav) = fusion.navigation() {
                last = report.epoch_s;
                write!(file, "{last:.17}").unwrap();
                for x in nav.state().to_array() {
                    write!(file, ",{x:.17}").unwrap();
                }
                for x in nav.current_covariance().unwrap().variances().iter() {
                    write!(file, ",{x:.10e}").unwrap();
                }
                writeln!(file).unwrap();
            }
        }
    };
    for_each_event(&imu, &gnss, |event| -> Result<()> {
        let u = match event {
            ReplayEvent::Imu(_, s) => {
                fusion.process_imu_with_observer(fusion_imu_sample(*s), &mut observer)
            }
            ReplayEvent::Gnss(_, s) => fusion.process_gnss(fusion_gnss_sample(*s)),
        };
        if let Some(e) = u.error {
            return Err(anyhow!("{e:?}"));
        }
        Ok(())
    })?;
    let u = fusion.end_trip_with_observer(&mut observer);
    let terminal_error = u.error;
    drop(observer);
    if let Some(nav) = fusion.navigation() {
        let mut terminal = BufWriter::new(File::create(format!("{}.terminal", args[2]))?);
        for x in nav.state().to_array() {
            writeln!(terminal, "{x:.17}")?;
        }
        for x in nav.current_covariance().unwrap().to_covariance().iter() {
            writeln!(terminal, "{x:.10e}")?;
        }
    }
    println!(
        "{} IMU, {} GNSS, {} timing rejections, health {:?}, counts {:?}, terminal {:?}",
        imu.len(),
        gnss.len(),
        timing,
        fusion.health().state,
        counts,
        terminal_error
    );
    Ok(())
}
fn main() -> Result<()> {
    run()
}

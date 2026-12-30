use sensor_fusion::navigation::geodetic::{Vector, Vector3};
use sensor_fusion::{Config, GnssSample, ImuSample, SensorFusion, VelocityMode};
use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};
fn u32_at(row: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(row[at..at + 4].try_into().unwrap())
}
fn f32_at(row: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(row[at..at + 4].try_into().unwrap())
}
fn f64_at(row: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(row[at..at + 8].try_into().unwrap())
}
fn run(imus: &[ImuSample], gnss: &[GnssSample], cfg: Config, trace: Option<&str>) -> f64 {
    let mut fusion = SensorFusion::with_config(cfg).unwrap();
    let mut ix = 0;
    let mut begin = None;
    let mut end = None;
    let mut counts = [[0usize; 2]; 4];
    let mut time_rejected = 0;
    let mut output = trace.map(|p| BufWriter::new(File::create(p).unwrap()));
    for (i, imu) in imus.iter().enumerate() {
        if imu.t_s >= 105. && begin.is_none() {
            begin = Some(Instant::now());
        }
        if imu.t_s >= 200. && end.is_none() {
            end = Some(Instant::now());
        }
        while ix < gnss.len() && gnss[ix].t_s <= imu.t_s {
            let u = fusion.process_gnss(gnss[ix]);
            assert!(u.error.is_none(), "{:?}", u.error);
            ix += 1;
        }
        if trace.is_some() {
            let u = fusion.process_imu_with_observer(*imu, |_, report| {
                time_rejected += usize::from(report.timing_rejected);
                for (i, b) in report.diagnostics.blocks.iter().enumerate() {
                    counts[i][0] += usize::from(b.present);
                    counts[i][1] += usize::from(b.accepted);
                }
            });
            assert!(u.error.is_none(), "{:?}", u.error);
            if i % 10 == 0 {
                if let Some(f) = fusion.navigation() {
                    let mut w = output.as_mut().unwrap();
                    write!(w, "{:.17}", f.epoch_s()).unwrap();
                    for x in f.state().to_array() {
                        write!(w, ",{x:.17}").unwrap();
                    }
                    for &x in f.current_covariance().unwrap().variances().iter() {
                        write!(w, ",{x:.10e}").unwrap();
                    }
                    writeln!(w).unwrap();
                }
            }
        } else {
            fusion.ingest_imu(*imu).unwrap();
        }
    }
    assert!(fusion.navigation().is_some());
    let elapsed = (end.unwrap() - begin.unwrap()).as_secs_f64();
    if let Some(mut w) = output {
        w.flush().unwrap();
        let f = fusion.navigation().unwrap();
        let mut term =
            BufWriter::new(File::create(format!("{}.terminal", trace.unwrap())).unwrap());
        for x in f.state().to_array() {
            writeln!(term, "{x:.17}").unwrap();
        }
        for &x in f.current_covariance().unwrap().to_covariance().iter() {
            writeln!(term, "{x:.10e}").unwrap();
        }
        println!(
            "health={:?} accepted/present={counts:?} timing={time_rejected}",
            fusion.health().state
        );
    }
    black_box(fusion.navigation().unwrap().state());
    elapsed
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(args.len() >= 5);
    let data = std::fs::read(&args[1]).unwrap();
    assert_eq!(&data[..8], b"NXRSPL01");
    let ni = u32_at(&data, 16) as usize;
    let ng = u32_at(&data, 20) as usize;
    let is = 64;
    let gs = is + 28 * ni;
    let imus: Vec<_> = (0..ni)
        .map(|i| {
            let row = &data[is + i * 28..is + (i + 1) * 28];
            ImuSample {
                t_s: u32_at(row, 0) as f64 * 1e-6,
                gyro_radps: Vector3::from_array(core::array::from_fn(|j| f32_at(row, 4 + j * 4))),
                accel_mps2: Vector3::from_array(core::array::from_fn(|j| f32_at(row, 16 + j * 4))),
            }
        })
        .collect();
    let gnss: Vec<_> = (0..ng)
        .map(|i| {
            let row = &data[gs + i * 64..gs + (i + 1) * 64];
            let h = f32_at(row, 40).max(f32_at(row, 44));
            let v = f32_at(row, 48);
            let speed = f32_at(row, 52).max(f32_at(row, 56)).max(f32_at(row, 60));
            GnssSample {
                t_s: u32_at(row, 0) as f64 * 1e-6,
                lat_deg: f64_at(row, 4),
                lon_deg: f64_at(row, 12),
                height_m: f64_at(row, 20),
                vel_ned_mps: Vector3::from_array(core::array::from_fn(|j| f32_at(row, 28 + j * 4))),
                velocity_mode: VelocityMode::ThreeDimensional,
                pos_std_m: Vector::from_array([h, h, v]),
                vel_std_mps: Vector::from_array([speed; 3]),
                velocity_covariance_ned: None,
                heading_rad: None,
            }
        })
        .collect();
    let mut cfg = if args[2] == "rank2" {
        Config::rank_two_turn_baseline()
    } else {
        Config::default()
    };
    cfg.timing.buffer_latency_s = 0.;
    cfg.filter.covariance_stride = core::num::NonZeroU16::new(args[3].parse().unwrap()).unwrap();
    cfg.filter.pseudo_measurement_stride =
        core::num::NonZeroU16::new(args[4].parse().unwrap()).unwrap();
    for _ in 0..7 {
        println!("timing_ms={:.6}", 1000. * run(&imus, &gnss, cfg, None));
    }
    if let Some(trace) = args.get(5) {
        run(&imus, &gnss, cfg, Some(trace));
    }
}

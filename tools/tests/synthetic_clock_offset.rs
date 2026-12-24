//! End-to-end synthetic IMU/GNSS clock-offset evaluation.
use anyhow::Result;
use fusion_tools::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, fusion_gnss_sample, fusion_imu_sample,
};
use fusion_tools::visualizer::pipeline::FusionTuningConfig;
use fusion_tools::visualizer::pipeline::generic::GenericReplayInput;
use fusion_tools::visualizer::pipeline::synthetic::{
    SyntheticNoiseMode, SyntheticVisualizerConfig, build_synthetic_replay_input,
};
use sensor_fusion::navigation::state::ErrorIndex;
use sensor_fusion::{RuntimeError, SensorFusion};
use std::{
    collections::VecDeque,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Clone, Copy)]
struct Case {
    offset_ms: f64,
    delivery_ms: f64,
    jitter_ms: f64,
    holdback_ms: f64,
    prior_std_ms: f32,
    known_mount: bool,
}

#[derive(Debug, PartialEq)]
struct Sample {
    time: f64,
    delay_ms: f64,
    sigma_ms: f64,
}

#[derive(Default)]
struct Report {
    init_s: Option<f64>,
    external_late: usize,
    filter_late: usize,
    other_errors: usize,
    admitted: usize,
    usable: bool,
    samples: Vec<Sample>,
}

impl Report {
    fn tail_mean_ms(&self) -> f64 {
        let end = self.samples.last().map_or(0., |s| s.time);
        let (sum, count) = self
            .samples
            .iter()
            .filter(|s| s.time >= end - 60.)
            .fold((0., 0), |(sum, count), s| (sum + s.delay_ms, count + 1));
        sum / count as f64
    }
}

struct Preprocessor {
    imu: VecDeque<GenericImuSample>,
    gnss: VecDeque<GenericGnssSample>,
    last_emitted: (f64, bool),
}

impl Preprocessor {
    fn new() -> Self {
        Self {
            imu: VecDeque::new(),
            gnss: VecDeque::new(),
            last_emitted: (f64::NEG_INFINITY, false),
        }
    }

    // Packet delivery and the reorder watermark are outside SensorFusion.
    // GNSS at exactly an IMU endpoint must be emitted before that IMU.
    fn emit_through(&mut self, watermark: f64, fusion: &mut SensorFusion, report: &mut Report) {
        loop {
            let ti = self.imu.front().map_or(f64::INFINITY, |sample| sample.t_s);
            let tg = self.gnss.front().map_or(f64::INFINITY, |sample| sample.t_s);
            if ti.min(tg) > watermark || !ti.min(tg).is_finite() {
                break;
            }
            if tg <= ti {
                let sample = self.gnss.pop_front().unwrap();
                if (tg, false) < self.last_emitted {
                    report.external_late += 1;
                    continue;
                }
                self.last_emitted = (tg, false);
                match fusion.process_gnss(fusion_gnss_sample(sample)).error {
                    None => report.admitted += 1,
                    Some(RuntimeError::ObservationTooLate) => report.filter_late += 1,
                    Some(_) => report.other_errors += 1,
                }
            } else {
                let sample = self.imu.pop_front().unwrap();
                assert!((ti, true) >= self.last_emitted);
                self.last_emitted = (ti, true);
                if fusion.ingest_imu(fusion_imu_sample(sample)).is_err() {
                    report.other_errors += 1;
                }
            }
            if let Some(nav) = fusion.navigation() {
                let epoch = nav.epoch_s();
                report.init_s.get_or_insert(epoch);
                if report
                    .samples
                    .last()
                    .is_none_or(|s| epoch >= s.time + 0.999)
                {
                    let sigma =
                        nav.current_covariance().unwrap().variances()[ErrorIndex::DELAY].sqrt();
                    assert!(sigma.is_finite() && sigma > 0. && nav.state().delay_s.is_finite());
                    report.samples.push(Sample {
                        time: epoch,
                        delay_ms: f64::from(nav.state().delay_s) * 1000.,
                        sigma_ms: f64::from(sigma) * 1000.,
                    });
                }
            }
        }
    }
}

fn replay(data: &GenericReplayInput, mount_q: [f32; 4], case: Case) -> Result<Report> {
    let mut config =
        FusionTuningConfig::default().runtime_config(case.known_mount.then_some(mount_q))?;
    config.timing.buffer_latency_s = 0.;
    config.initialization.prior_std[ErrorIndex::DELAY] = case.prior_std_ms / 1000.;
    let mut fusion = SensorFusion::with_config(config).unwrap();
    let mut preprocessor = Preprocessor::new();
    let mut report = Report::default();
    let offset = case.offset_ms / 1000.;
    let first_stamp = data.imu.first().unwrap().t_s;
    let last_stamp = data.imu.last().unwrap().t_s;
    let mut imu = data.imu.iter().peekable();
    let mut gnss = data.gnss.iter().enumerate().peekable();
    let mut expected_gnss = 0;
    loop {
        let ti = imu.peek().map_or(f64::INFINITY, |sample| sample.t_s);
        let arrival = gnss.peek().map_or(f64::INFINITY, |(index, sample)| {
            let jitter = if index.is_multiple_of(2) {
                case.jitter_ms
            } else {
                0.
            };
            sample.t_s + (case.delivery_ms + jitter) / 1000.
        });
        let now = ti.min(arrival);
        if !now.is_finite() {
            break;
        }
        if arrival <= ti {
            let (_, sample) = gnss.next().unwrap();
            let mut adjusted = *sample;
            adjusted.t_s += offset;
            if (first_stamp..=last_stamp).contains(&adjusted.t_s) {
                preprocessor.gnss.push_back(adjusted);
                expected_gnss += 1;
            }
        } else {
            preprocessor.imu.push_back(*imu.next().unwrap());
        }
        preprocessor.emit_through(now - case.holdback_ms / 1000., &mut fusion, &mut report);
    }
    preprocessor.emit_through(last_stamp, &mut fusion, &mut report);
    assert_eq!(
        report.admitted + report.external_late + report.filter_late,
        expected_gnss
    );
    if fusion.end_trip().error.is_some() {
        report.other_errors += 1;
    }
    report.usable = fusion.health().navigation_usable;
    Ok(report)
}

fn synthetic(
    scenario: &str,
    noise: SyntheticNoiseMode,
    seed: u64,
) -> Result<(GenericReplayInput, [f32; 4])> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("motion_profiles")
        .join(format!("{scenario}.scenario"));
    build_synthetic_replay_input(&SyntheticVisualizerConfig {
        motion_def: Some(path),
        motion_label: scenario.into(),
        motion_text: None,
        noise_mode: noise,
        disable_imu_noise: false,
        disable_gnss_noise: false,
        seed,
        mount_rpy_deg: [4., -3., 8.],
        imu_hz: 100.,
        gnss_hz: 2.,
        gnss_time_shift_ms: 0.,
        early_vel_bias_ned_mps: [0.; 3],
        early_fault_window_s: None,
    })
}

#[test]
#[ignore = "end-to-end synthetic clock-offset campaign; run in release mode"]
fn synthetic_timestamp_offset_and_delivery_latency() -> Result<()> {
    let output = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/synthetic-clock-offset");
    fs::create_dir_all(&output)?;
    let mut summary = BufWriter::new(fs::File::create(output.join("summary.csv"))?);
    writeln!(
        summary,
        "scenario,noise,seed,known_mount,true_offset_ms,delivery_ms,jitter_ms,external_holdback_ms,clock_prior_std_ms,init_s,tail_mean_ms,final_ms,final_sigma_ms,usable,external_late,filter_late,other_errors,admitted,recovery_required"
    )?;
    for (scenario, noise, seed) in [
        ("city_blocks_15min", SyntheticNoiseMode::Truth, 7),
        ("city_blocks_15min", SyntheticNoiseMode::Low, 7),
        ("figure8_15min", SyntheticNoiseMode::Low, 7),
        ("city_blocks_15min", SyntheticNoiseMode::Mid, 19),
        ("city_blocks_15min", SyntheticNoiseMode::Mid, 7),
        ("figure8_15min", SyntheticNoiseMode::Mid, 19),
        ("figure8_15min", SyntheticNoiseMode::Low, 19),
    ] {
        let (data, mount) = synthetic(scenario, noise, seed)?;
        let base = Case {
            offset_ms: 0.,
            delivery_ms: 60.,
            jitter_ms: 20.,
            holdback_ms: 250.,
            prior_std_ms: 100.,
            known_mount: false,
        };
        let mut cases: Vec<Case> = [0., 20., -20., 50., -50., 100., -100.]
            .into_iter()
            .map(|offset_ms| Case { offset_ms, ..base })
            .collect();
        if scenario == "city_blocks_15min" && seed == 7 {
            cases.extend([
                Case {
                    delivery_ms: 0.,
                    jitter_ms: 0.,
                    holdback_ms: 100.,
                    ..base
                },
                Case {
                    jitter_ms: 30.,
                    holdback_ms: 100.,
                    ..base
                },
                Case {
                    offset_ms: 50.,
                    delivery_ms: 180.,
                    jitter_ms: 0.,
                    ..base
                },
                Case {
                    offset_ms: -50.,
                    delivery_ms: 140.,
                    ..base
                },
                Case {
                    offset_ms: 50.,
                    prior_std_ms: 10.,
                    ..base
                },
                Case {
                    offset_ms: -50.,
                    prior_std_ms: 10.,
                    ..base
                },
                Case {
                    offset_ms: 50.,
                    known_mount: true,
                    ..base
                },
            ]);
        }
        if matches!(noise, SyntheticNoiseMode::Mid) && seed == 19 {
            cases.extend(
                [0., 20., -20., 50., -50., 100., -100.].map(|offset_ms| Case {
                    offset_ms,
                    prior_std_ms: 10.,
                    ..base
                }),
            );
            cases.extend([
                Case {
                    delivery_ms: 0.,
                    jitter_ms: 0.,
                    holdback_ms: 100.,
                    ..base
                },
                Case {
                    offset_ms: 50.,
                    delivery_ms: 180.,
                    jitter_ms: 0.,
                    ..base
                },
                Case {
                    offset_ms: -50.,
                    delivery_ms: 140.,
                    ..base
                },
            ]);
        }
        let mut baseline: Vec<(f64, Report)> = Vec::new();
        for case in cases {
            let label = format!(
                "{scenario}-{noise:?}-seed{seed}-offset{}-delivery{}-jitter{}-prior{}-manual{}",
                case.offset_ms,
                case.delivery_ms,
                case.jitter_ms,
                case.prior_std_ms,
                case.known_mount
            );
            // A 10 ms prior is intentionally overconfident for large offsets.
            // Truth and mid-noise receiver covariance expose this sensitivity.
            let sensitivity_only = case.prior_std_ms == 10.
                && case.offset_ms.abs() >= 50.
                && matches!(noise, SyntheticNoiseMode::Truth | SyntheticNoiseMode::Mid);
            let report = replay(&data, mount, case)?;
            let tail = report.tail_mean_ms();
            let final_ms = report.samples.last().map_or(f64::NAN, |s| s.delay_ms);
            let sigma_ms = report.samples.last().map_or(f64::NAN, |s| s.sigma_ms);
            println!(
                "{label}: init={:?}, tail={tail:.3}ms final={final_ms:.3}ms sigma={sigma_ms:.3}ms usable={} outside_late={} filter_late={} other_errors={}",
                report.init_s,
                report.usable,
                report.external_late,
                report.filter_late,
                report.other_errors
            );
            writeln!(
                summary,
                "{scenario},{noise:?},{seed},{},{},{},{},{},{},{},{tail},{final_ms},{sigma_ms},{},{},{},{},{},{}",
                case.known_mount,
                case.offset_ms,
                case.delivery_ms,
                case.jitter_ms,
                case.holdback_ms,
                case.prior_std_ms,
                report.init_s.unwrap_or(f64::NAN),
                report.usable,
                report.external_late,
                report.filter_late,
                report.other_errors,
                report.admitted,
                !sensitivity_only
            )?;
            let mut trace = BufWriter::new(fs::File::create(output.join(format!("{label}.csv")))?);
            writeln!(trace, "t_s,true_delay_ms,estimated_delay_ms,sigma_ms")?;
            for sample in &report.samples {
                writeln!(
                    trace,
                    "{:.6},{},{:.6},{:.6}",
                    sample.time, case.offset_ms, sample.delay_ms, sample.sigma_ms
                )?;
            }
            assert!(
                report.usable && report.init_s.is_some(),
                "{label}: navigation not usable"
            );
            assert_eq!(
                (
                    report.external_late,
                    report.filter_late,
                    report.other_errors
                ),
                (0, 0, 0),
                "{label}"
            );
            if !sensitivity_only {
                assert!(
                    (tail - case.offset_ms).abs() <= 10.,
                    "{label}: estimated offset {tail:.3} ms"
                );
            }
            if case.prior_std_ms == 100. && !case.known_mount {
                if let Some((_, original)) = baseline
                    .iter()
                    .find(|(offset, _)| *offset == case.offset_ms)
                {
                    assert_eq!(
                        report.init_s, original.init_s,
                        "{label}: startup depends on delivery"
                    );
                    assert_eq!(
                        report.admitted, original.admitted,
                        "{label}: admitted count depends on delivery"
                    );
                    assert_eq!(
                        report.samples, original.samples,
                        "{label}: estimate depends on delivery"
                    );
                } else {
                    baseline.push((case.offset_ms, report));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "end-to-end synthetic clock-offset campaign; run in release mode"]
fn excessive_delivery_latency_is_handled_by_preprocessor() -> Result<()> {
    let (data, mount) = synthetic("city_blocks_15min", SyntheticNoiseMode::Low, 7)?;
    let report = replay(
        &data,
        mount,
        Case {
            offset_ms: 0.,
            delivery_ms: 60.,
            jitter_ms: 100.,
            holdback_ms: 100.,
            prior_std_ms: 100.,
            known_mount: false,
        },
    )?;
    assert!(report.external_late > 0);
    assert!(report.admitted > 0);
    assert_eq!(report.filter_late, 0);
    assert_eq!(report.other_errors, 0);
    println!(
        "undersized external holdback: {} dropped, {} admitted, {} internal late",
        report.external_late, report.admitted, report.filter_late
    );
    Ok(())
}

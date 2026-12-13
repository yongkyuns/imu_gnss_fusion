use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use fusion_tools::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, fusion_gnss_sample, fusion_imu_sample,
};
use fusion_tools::eval::gnss_ins::{
    as_q64, quat_angle_deg, quat_axis_angle_deg, quat_conj, quat_rotate,
};
use fusion_tools::eval::replay::{ReplayEvent, for_each_event};
use fusion_tools::synthetic::gnss_ins_path::{MotionProfile, PathGenConfig, generate};
use fusion_tools::visualizer::pipeline::generic::{
    legacy_reference_mount_rpy_to_q_cs, mount_rpy_to_q_cs, parse_generic_replay_csvs_with_refs,
};
use sensor_fusion::SensorFusion;

const NOMINAL_MANEUVER: &str = "\
initial lat=32 lon=120 alt=20 speed=0 yaw=0 pitch=0 roll=0
wait 20s
accelerate 0.8m/s^2 for 16s
hold 8s
repeat 5 {
    turn left 12dps for 8s
    hold 5s
    turn right 12dps for 8s
    hold 5s
    accelerate 0.6m/s^2 for 6s
    brake 0.6m/s^2 for 6s
}
brake 0.8m/s^2 for 12s
hold 10s
";

const MOUNT_SWEEP_RPY_DEG: [[f64; 3]; 9] = [
    [0.0, 0.0, 0.0],
    [5.0, -5.0, 5.0],
    [-5.0, 5.0, -5.0],
    [8.0, -6.0, 45.0],
    [-8.0, 6.0, -45.0],
    [10.0, 0.0, 90.0],
    [0.0, -10.0, -90.0],
    [7.0, 4.0, 135.0],
    [-7.0, -4.0, 180.0],
];

// Deadlines are recording timestamps, based on the baseline run and available
// turn maneuvers (see docs/testing.md). Long-drive 002 starts in motion; its
// first accepted turn is at 906 s and useful mixed-sign turns arrive much later.
const REFERENCE_DATASETS: [(&str, f64); 9] = [
    ("urban-short-turn-loop-nominal-001", 60.0),
    ("urban-short-turn-loop-nominal-002", 45.0),
    ("urban-long-turn-loop-nominal-001", 60.0),
    ("urban-mixed-turns-nominal-001", 150.0),
    ("parking-lot-figure8-nominal-001", 60.0),
    ("urban-stop-go-large-mount-001", 240.0),
    ("mixed-road-long-drive-large-mount-001", 150.0),
    ("mixed-road-long-drive-large-mount-002", 2500.0),
    ("covered-parking-urban-drive-gnss-outage-001", 450.0),
];

#[test]
fn coarse_alignment_converges_against_recorded_reference_csvs() -> Result<()> {
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../web/datasets");
    let mut failures = Vec::new();
    for (dataset, ready_deadline_t_s) in REFERENCE_DATASETS {
        let dir = datasets.join(dataset);
        let replay = parse_generic_replay_csvs_with_refs(
            &read_gzip_csv(&dir.join("imu.csv.gz"))?,
            &read_gzip_csv(&dir.join("gnss.csv.gz"))?,
            None,
            Some(&read_gzip_csv(&dir.join("reference_mount.csv.gz"))?),
            None,
        )?;
        assert!(
            !replay.reference_mount.is_empty(),
            "{dataset}: missing reference mount"
        );
        let start_t_s = replay.imu[0].t_s;
        let end_t_s = replay
            .gnss
            .last()
            .unwrap()
            .t_s
            .min(replay.reference_mount.last().unwrap().t_s);
        // The recorded reference itself initializes during the early drive.
        // Compare its complete mature final 30 seconds, not its zero seed rows.
        let compare_from_t_s = end_t_s - 30.0;
        let mut fusion = SensorFusion::new();
        // Exercise the real coarse-alignment facade while keeping navigation
        // EKF work out of this regression. No reference is fed to the filter.
        fusion.set_align_handoff_delay_s((end_t_s - start_t_s + 1.0) as f32);
        let mut initialized_t_s = None;
        let mut first_turn_t_s = None;
        let mut coarse_ready_t_s = None;
        let mut errors = Vec::new();
        let mut max_tilt_error_deg = 0.0_f64;

        for_each_event(&replay.imu, &replay.gnss, |event| match event {
            ReplayEvent::Imu(_, sample) => {
                fusion.process_imu(fusion_imu_sample(*sample));
                if initialized_t_s.is_none() && fusion.align().is_some() {
                    initialized_t_s = Some(sample.t_s);
                }
            }
            ReplayEvent::Gnss(_, sample) => {
                fusion.process_gnss(fusion_gnss_sample(*sample));
                if first_turn_t_s.is_none()
                    && fusion
                        .align_debug()
                        .is_some_and(|debug| debug.trace.after_turn_gyro.is_some())
                {
                    first_turn_t_s = Some(sample.t_s);
                }
                let Some(align) = fusion.align() else {
                    return;
                };
                if align.coarse_alignment_ready() && coarse_ready_t_s.is_none() {
                    coarse_ready_t_s = Some(sample.t_s);
                }
                if !(compare_from_t_s..=end_t_s).contains(&sample.t_s) {
                    return;
                }
                let index = replay
                    .reference_mount
                    .partition_point(|r| r.t_s <= sample.t_s);
                let reference = &replay.reference_mount[index.saturating_sub(1)];
                assert!(
                    (reference.t_s - sample.t_s).abs() <= 0.51,
                    "{dataset}: no time-matched reference at {}",
                    sample.t_s
                );
                let q_reference = legacy_reference_mount_rpy_to_q_cs([
                    reference.roll_deg,
                    reference.pitch_deg,
                    reference.yaw_deg,
                ]);
                let q_estimate = as_q64(align.mount_quaternion());
                let error = quat_angle_deg(q_estimate, q_reference);
                let tilt_error = quat_axis_angle_deg(
                    quat_conj(q_estimate),
                    quat_conj(q_reference),
                    [0.0, 0.0, 1.0],
                );
                assert!(
                    error.is_finite() && tilt_error.is_finite(),
                    "{dataset}: nonfinite mount comparison at {}",
                    sample.t_s
                );
                errors.push(error);
                max_tilt_error_deg = max_tilt_error_deg.max(tilt_error);
            }
        });

        let max_error_deg = errors.iter().copied().fold(0.0_f64, f64::max);
        let rms_error_deg =
            (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
        let seed_elapsed_s = initialized_t_s.map(|t| t - start_t_s);
        println!(
            "{dataset}: initialized={initialized_t_s:?} s, first_turn={first_turn_t_s:?} s, ready={coarse_ready_t_s:?} s, tail_n={}, mount_rms={rms_error_deg:.3} deg, mount_max={max_error_deg:.3} deg, tilt_max={max_tilt_error_deg:.3} deg",
            errors.len()
        );
        if !seed_elapsed_s.is_some_and(|elapsed| (0.0..=2.0).contains(&elapsed))
            || !coarse_ready_t_s.is_some_and(|t| t <= ready_deadline_t_s)
            || errors.len() < 50
            || max_error_deg > 5.0
            || max_tilt_error_deg > 3.0
        {
            failures.push(format!("{dataset}: seed_elapsed={seed_elapsed_s:?} (limit=2s), ready={coarse_ready_t_s:?} (deadline={ready_deadline_t_s:.1}s), tail_n={}, mount_max={max_error_deg:.3}deg (limit=5deg), tilt_max={max_tilt_error_deg:.3}deg (limit=3deg)", errors.len()));
        }
    }
    assert!(
        failures.is_empty(),
        "reference CSV regressions:\n{}",
        failures.join("\n")
    );
    Ok(())
}

fn read_gzip_csv(path: &Path) -> Result<String> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut text = String::new();
    GzDecoder::new(file)
        .read_to_string(&mut text)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(text)
}

#[test]
fn align_estimates_nominal_maneuver_across_mount_angle_sweep() -> Result<()> {
    let profile = MotionProfile::from_dsl_str(NOMINAL_MANEUVER)?;
    let generated = generate(
        &profile,
        PathGenConfig {
            imu_hz: 50.0,
            gnss_hz: 2.0,
            ..PathGenConfig::default()
        },
    )?;

    for mount_rpy_deg in MOUNT_SWEEP_RPY_DEG {
        let outcome = run_align_on_generated_path(&generated, mount_rpy_deg)
            .with_context(|| format!("mount_rpy_deg={mount_rpy_deg:?}"))?;

        assert!(
            outcome.coarse_ready_t_s.is_some(),
            "align never became coarse-ready for mount_rpy_deg={mount_rpy_deg:?}; outcome={outcome:?}"
        );
        assert!(
            outcome.coarse_ready_t_s.unwrap() < 130.0,
            "align seeded too late for mount_rpy_deg={mount_rpy_deg:?}; outcome={outcome:?}"
        );
        assert!(
            outcome.final_qerr_deg < 2.0,
            "align final mount error too high for mount_rpy_deg={mount_rpy_deg:?}; outcome={outcome:?}"
        );
        assert!(
            outcome.final_sigma_max_deg < 8.5,
            "align did not collapse covariance enough for mount_rpy_deg={mount_rpy_deg:?}; outcome={outcome:?}"
        );
        assert!(
            outcome.final_qerr_deg <= 1.5 * outcome.final_sigma_max_deg.max(0.5),
            "align covariance is over-confident relative to error for mount_rpy_deg={mount_rpy_deg:?}; outcome={outcome:?}"
        );
    }

    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct AlignRobustnessOutcome {
    coarse_ready_t_s: Option<f64>,
    final_qerr_deg: f64,
    final_sigma_max_deg: f64,
}

fn run_align_on_generated_path(
    generated: &fusion_tools::synthetic::gnss_ins_path::GeneratedPath,
    mount_rpy_deg: [f64; 3],
) -> Result<AlignRobustnessOutcome> {
    let q_truth = mount_rpy_to_q_cs(mount_rpy_deg);
    let imu = generated
        .imu
        .iter()
        .map(|sample| GenericImuSample {
            t_s: sample.t_s,
            gyro_radps: quat_rotate(quat_conj(q_truth), sample.gyro_car_radps),
            accel_mps2: quat_rotate(quat_conj(q_truth), sample.accel_car_mps2),
        })
        .collect::<Vec<_>>();
    let gnss = generated
        .gnss
        .iter()
        .map(|sample| GenericGnssSample {
            t_s: sample.t_s,
            lat_deg: sample.lat_deg,
            lon_deg: sample.lon_deg,
            height_m: sample.height_m,
            vel_ned_mps: sample.vel_ned_mps,
            pos_std_m: [0.5, 0.5, 0.5],
            vel_std_mps: [0.2, 0.2, 0.2],
            heading_rad: None,
        })
        .collect::<Vec<_>>();

    let mut fusion = SensorFusion::new();
    let mut coarse_ready_t_s = None;

    for_each_event(&imu, &gnss, |event| match event {
        ReplayEvent::Imu(_, sample) => {
            let _ = fusion.process_imu(fusion_imu_sample(*sample));
        }
        ReplayEvent::Gnss(_, sample) => {
            let update = fusion.process_gnss(fusion_gnss_sample(*sample));
            if update.mount_ready && coarse_ready_t_s.is_none() {
                coarse_ready_t_s = Some(sample.t_s);
            }
        }
    });

    let align = fusion.align().context("align never initialized")?;
    let sigma = align.sigma_deg();
    Ok(AlignRobustnessOutcome {
        coarse_ready_t_s,
        final_qerr_deg: quat_angle_deg(as_q64(align.mount_quaternion()), q_truth),
        final_sigma_max_deg: sigma.iter().copied().fold(0.0_f32, f32::max) as f64,
    })
}

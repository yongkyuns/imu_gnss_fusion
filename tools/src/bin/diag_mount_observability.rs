use anyhow::{Context, Result};
use clap::Parser;
use fusion_tools::datasets::generic_replay::{GenericGnssSample, GenericImuSample};
use fusion_tools::eval::gnss_ins::{as_q64, quat_angle_deg, quat_mul};
use fusion_tools::eval::replay::{ReplayEvent, for_each_event};
use fusion_tools::visualizer::math::{ecef_to_ned, lla_to_ecef, rot_zyx};
use fusion_tools::visualizer::pipeline::generic::{GenericReplayInput, mount_rpy_to_q_cs};
use fusion_tools::visualizer::pipeline::synthetic::{
    SyntheticNoiseMode, SyntheticVisualizerConfig, build_synthetic_replay_input,
};
use sensor_fusion::ProcessNoise;
use sensor_fusion::ekf::{self, Filter, GnssSample, IDX_PSI_C, IDX_PSI_N, ImuDelta};

#[derive(Parser, Debug)]
#[command(name = "diag_mount_observability")]
#[command(about = "Synthetic EKF mounting-seed sensitivity experiment")]
struct Args {
    /// Initial injected mount roll error, degrees.
    #[arg(long, default_value_t = 3.0)]
    seed_roll_error_deg: f64,
    /// Initial injected mount pitch error, degrees.
    #[arg(long, default_value_t = 3.0)]
    seed_pitch_error_deg: f64,
    /// IMU rate used for generated scenarios.
    #[arg(long, default_value_t = 100.0)]
    imu_hz: f64,
    /// GNSS rate used for generated scenarios.
    #[arg(long, default_value_t = 2.0)]
    gnss_hz: f64,
    /// Lateral NHC variance density.
    #[arg(long, default_value_t = 0.5)]
    r_nhc_y: f64,
    /// Vertical NHC variance density.
    #[arg(long, default_value_t = 0.5)]
    r_nhc_z: f64,
    /// NHC update period, seconds. The runtime default is 0.1 s.
    #[arg(long, default_value_t = 0.1)]
    nhc_period_s: f64,
}

#[derive(Clone, Copy)]
struct Scenario {
    name: &'static str,
    text: &'static str,
}

#[derive(Clone, Copy, Default)]
struct MotionRms {
    ay_rms: f64,
    ax_rms: f64,
}

#[derive(Clone, Copy, Default)]
struct RunResult {
    mount_quat_error_deg: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let scenarios = scenarios();
    println!(
        "EKF mounting-seed sensitivity: injected FRD q_cs error roll={:.1} deg pitch={:.1} deg, NHC Ry={:.3}, Rz={:.3}, period={:.2}s",
        args.seed_roll_error_deg,
        args.seed_pitch_error_deg,
        args.r_nhc_y,
        args.r_nhc_z,
        args.nhc_period_s
    );
    println!(
        "{:<24} {:>7} {:>7} {:>18} {:>18} {:>11}",
        "scenario", "axRMS", "ayRMS", "mount6_car2_deg", "mount2_car6_deg", "seed_qerr"
    );
    for scenario in scenarios {
        let synth = SyntheticVisualizerConfig {
            motion_def: None,
            motion_label: scenario.name.to_string(),
            motion_text: Some(scenario.text.to_string()),
            noise_mode: SyntheticNoiseMode::Truth,
            disable_imu_noise: true,
            disable_gnss_noise: true,
            seed: 1,
            mount_rpy_deg: [0.0, 0.0, 0.0],
            imu_hz: args.imu_hz,
            gnss_hz: args.gnss_hz,
            gnss_time_shift_ms: 0.0,
            early_vel_bias_ned_mps: [0.0; 3],
            early_fault_window_s: None,
        };
        let (replay, truth_mount_q_f32) = build_synthetic_replay_input(&synth)
            .with_context(|| format!("failed to generate {}", scenario.name))?;
        let truth_mount_q = q64(truth_mount_q_f32);
        let motion = motion_rms(&replay);
        let mount_flex = run_ekf_bad_seed(&replay, truth_mount_q, &args, 2.0, 6.0)
            .with_context(|| format!("failed to run EKF for {}", scenario.name))?;
        let attitude_flex = run_ekf_bad_seed(&replay, truth_mount_q, &args, 6.0, 2.0)
            .with_context(|| format!("failed to run EKF for {}", scenario.name))?;
        let seed_q = mount_rpy_to_q_cs([args.seed_roll_error_deg, args.seed_pitch_error_deg, 0.0]);
        println!(
            "{:<24} {:>7.3} {:>7.3} {:>18.3} {:>18.3} {:>11.3}",
            scenario.name,
            motion.ax_rms,
            motion.ay_rms,
            mount_flex.mount_quat_error_deg,
            attitude_flex.mount_quat_error_deg,
            quat_angle_deg(seed_q, truth_mount_q),
        );
    }
    println!();
    println!(
        "Values are final q_cs quaternion errors in degrees. mount6_car2_deg uses 6-degree mount sigma and 2-degree car tilt sigma; mount2_car6_deg swaps these priors."
    );
    println!(
        "Both runs use a 2-degree car yaw sigma. Car/mount priors are independent before conversion to the native sensor-attitude/mount covariance, including cross terms."
    );
    println!(
        "This experiment measures sensitivity to an initial mounting error and the chosen priors. It does not establish structural observability."
    );
    Ok(())
}

fn scenarios() -> [Scenario; 4] {
    [
        Scenario {
            name: "straight_constant",
            text: r#"
initial lat=32 lon=120 alt=0 vx=10 vy=0 vz=0 yaw=0 pitch=0 roll=0
wait for=480s
"#,
        },
        Scenario {
            name: "accel_brake",
            text: r#"
initial lat=32 lon=120 alt=0 vx=6 vy=0 vz=0 yaw=0 pitch=0 roll=0
repeat 12 {
  accelerate 1.0 for=15s
  coast for=10s
  brake 1.0 for=15s
  coast for=10s
}
"#,
        },
        Scenario {
            name: "turns_only",
            text: r#"
initial lat=32 lon=120 alt=0 vx=10 vy=0 vz=0 yaw=0 pitch=0 roll=0
repeat 10 {
  turn left 10 for=24s
  turn right 10 for=24s
}
"#,
        },
        Scenario {
            name: "turns_plus_accel",
            text: r#"
initial lat=32 lon=120 alt=0 vx=8 vy=0 vz=0 yaw=0 pitch=0 roll=0
repeat 8 {
  accelerate 0.8 for=10s
  turn left 10 for=20s
  brake 0.8 for=10s
  turn right 10 for=20s
}
"#,
        },
    ]
}

fn motion_rms(replay: &GenericReplayInput) -> MotionRms {
    let mut ax2_sum = 0.0;
    let mut ay2_sum = 0.0;
    let mut count = 0usize;
    for motion in &replay.reference_motion {
        let [ax, ay, _] = motion.accel_car_mps2;
        if ax.is_finite() && ay.is_finite() {
            ax2_sum += ax * ax;
            ay2_sum += ay * ay;
            count += 1;
        }
    }
    let n = count.max(1) as f64;
    MotionRms {
        ax_rms: (ax2_sum / n).sqrt(),
        ay_rms: (ay2_sum / n).sqrt(),
    }
}

fn run_ekf_bad_seed(
    replay: &GenericReplayInput,
    truth_mount_q: [f64; 4],
    args: &Args,
    car_tilt_sigma_deg: f64,
    mount_sigma_deg: f64,
) -> Result<RunResult> {
    let first_gnss = replay.gnss.first().context("missing GNSS")?;
    let ref_ecef = lla_to_ecef(first_gnss.lat_deg, first_gnss.lon_deg, first_gnss.height_m);
    let mut filter = Filter::new(ProcessNoise::default());
    let init = ekf_gnss(first_gnss, ref_ecef, first_gnss);
    let yaw = first_gnss.vel_ned_mps[1].atan2(first_gnss.vel_ned_mps[0]);
    let seed_q = mount_rpy_to_q_cs([args.seed_roll_error_deg, args.seed_pitch_error_deg, 0.0]);
    let q_ns = quat_mul(as_q64(quat_from_yaw(yaw)), seed_q);
    filter.init_nominal_from_gnss(q_ns.map(|v| v as f32), init);
    {
        let raw = filter.raw_mut();
        raw.nominal.q_cs0 = seed_q[0] as f32;
        raw.nominal.q_cs1 = seed_q[1] as f32;
        raw.nominal.q_cs2 = seed_q[2] as f32;
        raw.nominal.q_cs3 = seed_q[3] as f32;
        // Independent car-angle and mount priors transform through
        // psi_n = C_nc (psi_car + psi_c), with the induced cross covariance.
        let car_variances =
            [car_tilt_sigma_deg, car_tilt_sigma_deg, 2.0].map(|sigma| sigma.to_radians().powi(2));
        let mount_var = mount_sigma_deg.to_radians().powi(2);
        let c_nc = rot_zyx(yaw, 0.0, 0.0);
        for i in 0..3 {
            for j in 0..3 {
                raw.p[IDX_PSI_C + i][IDX_PSI_C + j] = if i == j { mount_var as f32 } else { 0.0 };
                raw.p[IDX_PSI_N + i][IDX_PSI_N + j] = (0..3)
                    .map(|k| c_nc[i][k] * (car_variances[k] + mount_var) * c_nc[j][k])
                    .sum::<f64>() as f32;
                let cross = (c_nc[i][j] * mount_var) as f32;
                raw.p[IDX_PSI_N + i][IDX_PSI_C + j] = cross;
                raw.p[IDX_PSI_C + j][IDX_PSI_N + i] = cross;
            }
        }
    }

    let mut last_imu: Option<GenericImuSample> = None;
    let mut last_nhc_t = None;
    let mut last_gnss_t = Some(first_gnss.t_s);
    let mut skipped_first_gnss = false;
    for_each_event(&replay.imu, &replay.gnss, |event| match event {
        ReplayEvent::Imu(_, sample) => {
            if let Some(prev) = last_imu {
                let dt = (sample.t_s - prev.t_s) as f32;
                if (0.001..=0.05).contains(&dt) {
                    filter.predict(ImuDelta {
                        dax: (sample.gyro_radps[0] * dt as f64) as f32,
                        day: (sample.gyro_radps[1] * dt as f64) as f32,
                        daz: (sample.gyro_radps[2] * dt as f64) as f32,
                        dvx: (0.5 * (prev.accel_mps2[0] + sample.accel_mps2[0]) * dt as f64) as f32,
                        dvy: (0.5 * (prev.accel_mps2[1] + sample.accel_mps2[1]) * dt as f64) as f32,
                        dvz: (0.5 * (prev.accel_mps2[2] + sample.accel_mps2[2]) * dt as f64) as f32,
                        dt,
                    });
                    let t = sample.t_s;
                    let due = last_nhc_t
                        .map(|prev_t| t - prev_t + 1.0e-6 >= args.nhc_period_s)
                        .unwrap_or(true);
                    if due && speed_ned(filter.raw().nominal.vn, filter.raw().nominal.ve) > 0.05 {
                        let obs_dt = last_nhc_t.map(|prev_t| t - prev_t).unwrap_or(dt as f64);
                        last_nhc_t = Some(t);
                        filter.fuse_car_vel_yz(
                            (args.r_nhc_y / obs_dt.max(1.0e-3)) as f32,
                            (args.r_nhc_z / obs_dt.max(1.0e-3)) as f32,
                        );
                    }
                }
            }
            last_imu = Some(*sample);
        }
        ReplayEvent::Gnss(_, sample) => {
            if !skipped_first_gnss {
                skipped_first_gnss = true;
                return;
            }
            let dt = (sample.t_s - last_gnss_t.unwrap_or(sample.t_s)).clamp(1.0e-3, 1.0);
            last_gnss_t = Some(sample.t_s);
            let mut gnss = ekf_gnss(sample, ref_ecef, first_gnss);
            gnss.pos_std_m = [1.0e6, 1.0e6, 1.0e6];
            let std_scale = (1.0 / dt).sqrt() as f32;
            for std in &mut gnss.pos_std_m {
                *std *= std_scale;
            }
            filter.fuse_gps(gnss);
        }
    });

    let q = final_mount_q(filter.raw());
    Ok(RunResult {
        mount_quat_error_deg: quat_angle_deg(q, truth_mount_q),
    })
}

fn q64(q: [f32; 4]) -> [f64; 4] {
    [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64]
}

fn ekf_gnss(
    sample: &GenericGnssSample,
    ref_ecef: [f64; 3],
    ref_sample: &GenericGnssSample,
) -> GnssSample {
    let ecef = lla_to_ecef(sample.lat_deg, sample.lon_deg, sample.height_m);
    let ned = ecef_to_ned(ecef, ref_ecef, ref_sample.lat_deg, ref_sample.lon_deg);
    GnssSample {
        t_s: sample.t_s as f32,
        pos_ned_m: [ned[0] as f32, ned[1] as f32, ned[2] as f32],
        vel_ned_mps: [
            sample.vel_ned_mps[0] as f32,
            sample.vel_ned_mps[1] as f32,
            sample.vel_ned_mps[2] as f32,
        ],
        pos_std_m: [
            sample.pos_std_m[0] as f32,
            sample.pos_std_m[1] as f32,
            sample.pos_std_m[2] as f32,
        ],
        vel_std_mps: [
            sample.vel_std_mps[0] as f32,
            sample.vel_std_mps[1] as f32,
            sample.vel_std_mps[2] as f32,
        ],
        heading_rad: sample.heading_rad.map(|v| v as f32),
    }
}

fn final_mount_q(state: &ekf::State) -> [f64; 4] {
    [
        state.nominal.q_cs0 as f64,
        state.nominal.q_cs1 as f64,
        state.nominal.q_cs2 as f64,
        state.nominal.q_cs3 as f64,
    ]
}

fn speed_ned(vn: f32, ve: f32) -> f32 {
    (vn * vn + ve * ve).sqrt()
}

fn quat_from_yaw(yaw: f64) -> [f32; 4] {
    let half = 0.5 * yaw;
    [half.cos() as f32, 0.0, 0.0, half.sin() as f32]
}

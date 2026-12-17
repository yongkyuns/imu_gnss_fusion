use std::fmt::Write as _;

use anyhow::{Context, Result, bail};
use fusion_tools::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, GenericReferenceRpySample,
};
use fusion_tools::eval::gnss_ins::{quat_conj, quat_rotate};
use fusion_tools::synthetic::gnss_ins_path::{
    GpsNoiseModel, MeasurementNoiseConfig, MotionProfile, PathGenConfig, generate_with_noise,
};
use fusion_tools::visualizer::math::quat_rpy_deg;
use fusion_tools::visualizer::model::{HeadingSample, PlotData, Trace, VisualizerMountMode};
use fusion_tools::visualizer::pipeline::generic::{
    GenericReplayInput, mount_rpy_to_q_cs, q_cs_to_legacy_reference_mount_rpy,
};
use fusion_tools::visualizer::pipeline::synthetic::{
    SyntheticNoiseMode, SyntheticVisualizerConfig, build_synthetic_plot_data,
};
use fusion_tools::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};
use fusion_tools::visualizer::replay_job::{
    GenericReplayCsvJob, GenericReplayJobConfig, run_generic_csv_replay_job, run_generic_replay_job,
};

// Reach 8 m/s so replay exercises navigation above the 20 km/h start speed.
const EQUIVALENCE_SCENARIO: &str = "\
initial lat=32 lon=120 alt=20 speed=0 yaw=0 pitch=0 roll=0
wait 2s
accelerate 2.0m/s^2 for 4s
hold 4s
turn left 15dps for 4s
hold 4s
turn right 15dps for 4s
brake 2.0m/s^2 for 4s
hold 2s
";

const MOUNT_RPY_DEG: [f64; 3] = [3.0, -2.0, 1.5];
const IMU_HZ: f64 = 25.0;
const GNSS_HZ: f64 = 2.0;
const POINT_TOL: f64 = 1.0e-10;

#[test]
fn generic_replay_input_and_csv_replay_jobs_produce_matching_plot_data() -> Result<()> {
    let replay = generated_generic_replay()?;
    let config = replay_config();

    let direct = run_generic_replay_job(&replay, config)?;
    let navigation = direct
        .trace_by_name("Navigation velN [m/s]")
        .context("replay must run a navigation filter, not just compare empty traces")?;
    assert!(navigation.points.len() > 100);
    assert!(navigation.points.last().unwrap()[0] > 20.0);
    assert_eq!(
        navigation.points.last().unwrap()[0],
        replay.imu.last().unwrap().t_s
    );
    let csv = run_generic_csv_replay_job(GenericReplayCsvJob {
        imu_csv: &imu_csv(&replay.imu),
        gnss_csv: &gnss_csv(&replay.gnss),
        reference_attitude_csv: Some(&reference_rpy_csv(&replay.reference_attitude)),
        reference_mount_csv: Some(&reference_rpy_csv(&replay.reference_mount)),
        reference_position_csv: None,
        reference_motion_csv: None,
        config,
    })?;

    assert_plot_data_close("direct GenericReplayInput", &direct, "CSV replay", &csv)?;
    Ok(())
}

#[test]
fn synthetic_generic_input_and_csv_replay_share_auxiliary_trace_outputs() -> Result<()> {
    let replay = generated_generic_replay()?;
    let config = replay_config();
    let direct = run_generic_replay_job(&replay, config)?;
    let navigation = direct
        .trace_by_name("Navigation velN [m/s]")
        .context("replay must run a navigation filter, not just compare empty traces")?;
    assert!(navigation.points.len() > 100);
    assert!(navigation.points.last().unwrap()[0] > 20.0);
    assert_eq!(
        navigation.points.last().unwrap()[0],
        replay.imu.last().unwrap().t_s
    );
    let csv = run_generic_csv_replay_job(GenericReplayCsvJob {
        imu_csv: &imu_csv(&replay.imu),
        gnss_csv: &gnss_csv(&replay.gnss),
        reference_attitude_csv: Some(&reference_rpy_csv(&replay.reference_attitude)),
        reference_mount_csv: Some(&reference_rpy_csv(&replay.reference_mount)),
        reference_position_csv: None,
        reference_motion_csv: None,
        config,
    })?;
    let synthetic = build_synthetic_plot_data(
        &SyntheticVisualizerConfig {
            motion_def: None,
            motion_label: "equivalence.scenario".to_string(),
            motion_text: Some(EQUIVALENCE_SCENARIO.to_string()),
            noise_mode: SyntheticNoiseMode::Truth,
            disable_imu_noise: false,
            disable_gnss_noise: false,
            seed: 7,
            mount_rpy_deg: MOUNT_RPY_DEG,
            imu_hz: IMU_HZ,
            gnss_hz: GNSS_HZ,
            gnss_time_shift_ms: 0.0,
            early_vel_bias_ned_mps: [0.0; 3],
            early_fault_window_s: None,
        },
        VisualizerMountMode::Auto,
        FusionTuningConfig::default(),
        GnssOutageConfig::default(),
    )?;

    assert_shared_auxiliary_groups_close("synthetic", &synthetic, "direct", &direct)?;
    assert_shared_auxiliary_groups_close("synthetic", &synthetic, "CSV", &csv)?;
    Ok(())
}

fn generated_generic_replay() -> Result<GenericReplayInput> {
    let profile = MotionProfile::from_dsl_str(EQUIVALENCE_SCENARIO)?;
    let noise = MeasurementNoiseConfig::zero();
    let measured = generate_with_noise(
        &profile,
        PathGenConfig {
            imu_hz: IMU_HZ,
            gnss_hz: GNSS_HZ,
            ..PathGenConfig::default()
        },
        noise,
        7,
    )?;
    let q_truth_mount = mount_rpy_to_q_cs(MOUNT_RPY_DEG);
    let gps_noise = noise.gps.unwrap_or(GpsNoiseModel {
        pos_std_m: [0.5, 0.5, 0.5],
        vel_std_mps: [0.2, 0.2, 0.2],
    });
    let imu = measured
        .imu
        .iter()
        .map(|sample| GenericImuSample {
            t_s: sample.t_s + 1.0 / IMU_HZ,
            gyro_radps: quat_rotate(quat_conj(q_truth_mount), sample.gyro_car_radps),
            accel_mps2: quat_rotate(quat_conj(q_truth_mount), sample.accel_car_mps2),
        })
        .collect::<Vec<_>>();
    let gnss = measured
        .gnss
        .iter()
        .map(|sample| GenericGnssSample {
            velocity_covariance_offdiag: [0.0; 3],
            t_s: sample.t_s,
            lat_deg: sample.lat_deg,
            lon_deg: sample.lon_deg,
            height_m: sample.height_m,
            vel_ned_mps: sample.vel_ned_mps,
            pos_std_m: gps_noise.pos_std_m,
            vel_std_mps: gps_noise.vel_std_mps,
            course_rad: None,
            independent_heading_rad: None,
        })
        .collect::<Vec<_>>();
    let reference_attitude = measured
        .reference
        .truth
        .iter()
        .map(|truth| {
            let (roll_deg, pitch_deg, yaw_deg) = quat_rpy_deg(
                truth.q_nc[0] as f32,
                truth.q_nc[1] as f32,
                truth.q_nc[2] as f32,
                truth.q_nc[3] as f32,
            );
            GenericReferenceRpySample {
                t_s: truth.t_s,
                roll_deg,
                pitch_deg,
                yaw_deg,
            }
        })
        .collect::<Vec<_>>();
    let end_t_s = measured
        .reference
        .truth
        .last()
        .map(|sample| sample.t_s)
        .context("generated truth should not be empty")?;
    let (mount_roll, mount_pitch, mount_yaw) = q_cs_to_legacy_reference_mount_rpy(q_truth_mount);
    let reference_mount = vec![
        GenericReferenceRpySample {
            t_s: 0.0,
            roll_deg: mount_roll,
            pitch_deg: mount_pitch,
            yaw_deg: mount_yaw,
        },
        GenericReferenceRpySample {
            t_s: end_t_s,
            roll_deg: mount_roll,
            pitch_deg: mount_pitch,
            yaw_deg: mount_yaw,
        },
    ];

    Ok(GenericReplayInput {
        imu,
        gnss,
        reference_attitude,
        reference_mount,
        reference_position: Vec::new(),
        reference_motion: Vec::new(),
    })
}

fn replay_config() -> GenericReplayJobConfig {
    GenericReplayJobConfig::complete(
        VisualizerMountMode::Auto,
        FusionTuningConfig::default(),
        GnssOutageConfig::default(),
    )
}

fn imu_csv(samples: &[GenericImuSample]) -> String {
    let mut csv = "t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2\n".to_string();
    for sample in samples {
        writeln!(
            csv,
            "{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17}",
            sample.t_s,
            sample.gyro_radps[0],
            sample.gyro_radps[1],
            sample.gyro_radps[2],
            sample.accel_mps2[0],
            sample.accel_mps2[1],
            sample.accel_mps2[2]
        )
        .expect("writing to String should not fail");
    }
    csv
}

fn gnss_csv(samples: &[GenericGnssSample]) -> String {
    let mut csv = "t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps,heading_rad\n".to_string();
    for sample in samples {
        writeln!(
            csv,
            "{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{:.17},{}",
            sample.t_s,
            sample.lat_deg,
            sample.lon_deg,
            sample.height_m,
            sample.vel_ned_mps[0],
            sample.vel_ned_mps[1],
            sample.vel_ned_mps[2],
            sample.pos_std_m[0],
            sample.pos_std_m[1],
            sample.pos_std_m[2],
            sample.vel_std_mps[0],
            sample.vel_std_mps[1],
            sample.vel_std_mps[2],
            sample
                .course_rad
                .map(|heading| format!("{heading:.17}"))
                .unwrap_or_else(|| "nan".to_string())
        )
        .expect("writing to String should not fail");
    }
    csv
}

fn reference_rpy_csv(samples: &[GenericReferenceRpySample]) -> String {
    let mut csv = "t_s,roll_deg,pitch_deg,yaw_deg\n".to_string();
    for sample in samples {
        writeln!(
            csv,
            "{:.17},{:.17},{:.17},{:.17}",
            sample.t_s, sample.roll_deg, sample.pitch_deg, sample.yaw_deg
        )
        .expect("writing to String should not fail");
    }
    csv
}

fn assert_plot_data_close(
    left_label: &str,
    left: &PlotData,
    right_label: &str,
    right: &PlotData,
) -> Result<()> {
    let trace_groups = [
        ("speed", &left.speed, &right.speed),
        (
            "vehicle_motion_gyro",
            &left.vehicle_motion_gyro,
            &right.vehicle_motion_gyro,
        ),
        (
            "vehicle_motion_accel",
            &left.vehicle_motion_accel,
            &right.vehicle_motion_accel,
        ),
        (
            "navigation_road_roughness",
            &left.navigation_road_roughness,
            &right.navigation_road_roughness,
        ),
        (
            "navigation_road_event_motion",
            &left.navigation_road_event_motion,
            &right.navigation_road_event_motion,
        ),
        ("sat_cn0", &left.sat_cn0, &right.sat_cn0),
        ("imu_raw_gyro", &left.imu_raw_gyro, &right.imu_raw_gyro),
        ("imu_raw_accel", &left.imu_raw_accel, &right.imu_raw_accel),
        ("imu_cal_gyro", &left.imu_cal_gyro, &right.imu_cal_gyro),
        ("imu_cal_accel", &left.imu_cal_accel, &right.imu_cal_accel),
        ("orientation", &left.orientation, &right.orientation),
        ("other", &left.other, &right.other),
        (
            "navigation_cmp_pos",
            &left.navigation_cmp_pos,
            &right.navigation_cmp_pos,
        ),
        (
            "navigation_cmp_vel",
            &left.navigation_cmp_vel,
            &right.navigation_cmp_vel,
        ),
        (
            "navigation_cmp_att",
            &left.navigation_cmp_att,
            &right.navigation_cmp_att,
        ),
        (
            "navigation_meas_gyro",
            &left.navigation_meas_gyro,
            &right.navigation_meas_gyro,
        ),
        (
            "navigation_meas_accel",
            &left.navigation_meas_accel,
            &right.navigation_meas_accel,
        ),
        (
            "navigation_bias_gyro",
            &left.navigation_bias_gyro,
            &right.navigation_bias_gyro,
        ),
        (
            "navigation_bias_accel",
            &left.navigation_bias_accel,
            &right.navigation_bias_accel,
        ),
        (
            "navigation_cov_bias",
            &left.navigation_cov_bias,
            &right.navigation_cov_bias,
        ),
        (
            "navigation_cov_nonbias",
            &left.navigation_cov_nonbias,
            &right.navigation_cov_nonbias,
        ),
        (
            "navigation_mount_sigma",
            &left.navigation_mount_sigma,
            &right.navigation_mount_sigma,
        ),
        (
            "navigation_mount_dx",
            &left.navigation_mount_dx,
            &right.navigation_mount_dx,
        ),
        (
            "navigation_nhc_mount_dx",
            &left.navigation_nhc_mount_dx,
            &right.navigation_nhc_mount_dx,
        ),
        (
            "navigation_nhc_innovation",
            &left.navigation_nhc_innovation,
            &right.navigation_nhc_innovation,
        ),
        (
            "navigation_nhc_nis",
            &left.navigation_nhc_nis,
            &right.navigation_nhc_nis,
        ),
        (
            "navigation_nhc_h_mount_norm",
            &left.navigation_nhc_h_mount_norm,
            &right.navigation_nhc_h_mount_norm,
        ),
        (
            "navigation_misalignment",
            &left.navigation_misalignment,
            &right.navigation_misalignment,
        ),
        (
            "navigation_bump_pitch_speed",
            &left.navigation_bump_pitch_speed,
            &right.navigation_bump_pitch_speed,
        ),
        (
            "navigation_bump_diag",
            &left.navigation_bump_diag,
            &right.navigation_bump_diag,
        ),
        (
            "navigation_map",
            &left.navigation_map,
            &right.navigation_map,
        ),
        ("align_cmp_att", &left.align_cmp_att, &right.align_cmp_att),
        ("align_res_vel", &left.align_res_vel, &right.align_res_vel),
        (
            "align_axis_err",
            &left.align_axis_err,
            &right.align_axis_err,
        ),
        ("align_motion", &left.align_motion, &right.align_motion),
        ("align_flags", &left.align_flags, &right.align_flags),
        (
            "align_roll_contrib",
            &left.align_roll_contrib,
            &right.align_roll_contrib,
        ),
        (
            "align_pitch_contrib",
            &left.align_pitch_contrib,
            &right.align_pitch_contrib,
        ),
        (
            "align_yaw_contrib",
            &left.align_yaw_contrib,
            &right.align_yaw_contrib,
        ),
        ("align_cov", &left.align_cov, &right.align_cov),
    ];
    for (group, left_traces, right_traces) in trace_groups {
        assert_trace_groups_close(left_label, right_label, group, left_traces, right_traces)?;
    }
    assert_heading_samples_close(
        left_label,
        right_label,
        "navigation_map_heading",
        &left.navigation_map_heading,
        &right.navigation_map_heading,
    )?;
    assert!(left.trip_summary.sample_count > 100);
    assert_eq!(
        left.trip_summary.sample_count,
        right.trip_summary.sample_count
    );
    assert_eq!(
        left.trip_summary.invalid_sample_count,
        right.trip_summary.invalid_sample_count
    );
    assert_eq!(
        left.trip_summary.data_gap_count,
        right.trip_summary.data_gap_count
    );
    macro_rules! compare_trip_fields {
        ($($field:ident),+ $(,)?) => { $(
            assert_close(concat!("trip_summary.", stringify!($field)),
                left.trip_summary.$field, right.trip_summary.$field)?;
        )+ };
    }
    compare_trip_fields!(
        duration_s,
        moving_duration_s,
        stationary_duration_s,
        distance_m,
        reverse_duration_s,
        reverse_distance_m,
        mean_speed_mps,
        moving_mean_speed_mps,
        peak_speed_mps,
        peak_accel_mps2,
        peak_decel_mps2,
        peak_lateral_accel_mps2,
        road_roughness_rms_mps2,
        road_roughness_distance_m,
    );
    assert_eq!(left.road_events.len(), right.road_events.len());
    assert_eq!(left.road_segments.len(), right.road_segments.len());
    Ok(())
}

fn assert_shared_auxiliary_groups_close(
    left_label: &str,
    left: &PlotData,
    right_label: &str,
    right: &PlotData,
) -> Result<()> {
    for (group, left_traces, right_traces, names) in [
        (
            "navigation_mount_dx",
            &left.navigation_mount_dx,
            &right.navigation_mount_dx,
            &[
                "Navigation mount psi_c X correction [deg/update]",
                "Navigation mount psi_c Y correction [deg/update]",
                "Navigation mount psi_c Z correction [deg/update]",
            ][..],
        ),
        (
            "navigation_nhc_nis",
            &left.navigation_nhc_nis,
            &right.navigation_nhc_nis,
            &[
                "Navigation Rear-axle velocity NIS",
                "Navigation Gyro turn NIS",
            ][..],
        ),
        (
            "navigation_mount_sigma",
            &left.navigation_mount_sigma,
            &right.navigation_mount_sigma,
            &[
                "Navigation mount psi_c X sigma [deg]",
                "Navigation mount psi_c Y sigma [deg]",
                "Navigation mount psi_c Z sigma [deg]",
            ][..],
        ),
    ] {
        assert_named_traces_close(
            left_label,
            right_label,
            group,
            left_traces,
            right_traces,
            names,
        )?;
    }
    Ok(())
}

fn assert_trace_groups_close(
    left_label: &str,
    right_label: &str,
    group: &str,
    left: &[Trace],
    right: &[Trace],
) -> Result<()> {
    if left.len() != right.len() {
        bail!(
            "{group}: {left_label} produced {} traces, {right_label} produced {}",
            left.len(),
            right.len()
        );
    }
    for (idx, (left_trace, right_trace)) in left.iter().zip(right).enumerate() {
        if left_trace.name != right_trace.name {
            bail!(
                "{group}[{idx}]: {left_label} trace '{}' != {right_label} trace '{}'",
                left_trace.name,
                right_trace.name
            );
        }
        assert_trace_points_close(left_label, right_label, group, left_trace, right_trace)?;
    }
    Ok(())
}

fn assert_named_traces_close(
    left_label: &str,
    right_label: &str,
    group: &str,
    left: &[Trace],
    right: &[Trace],
    names: &[&str],
) -> Result<()> {
    for name in names {
        let left_trace = find_trace(left, name)
            .with_context(|| format!("{group}: {left_label} missing shared trace '{name}'"))?;
        let right_trace = find_trace(right, name)
            .with_context(|| format!("{group}: {right_label} missing shared trace '{name}'"))?;
        assert_trace_points_close(left_label, right_label, group, left_trace, right_trace)?;
    }
    Ok(())
}

fn assert_trace_points_close(
    left_label: &str,
    right_label: &str,
    group: &str,
    left: &Trace,
    right: &Trace,
) -> Result<()> {
    if left.points.len() != right.points.len() {
        bail!(
            "{group}/{}: {left_label} produced {} points, {right_label} produced {}",
            left.name,
            left.points.len(),
            right.points.len()
        );
    }
    for (idx, (left_point, right_point)) in left.points.iter().zip(&right.points).enumerate() {
        assert_close(
            &format!("{group}/{}[{idx}].t", left.name),
            left_point[0],
            right_point[0],
        )?;
        assert_close(
            &format!("{group}/{}[{idx}].y", left.name),
            left_point[1],
            right_point[1],
        )?;
    }
    Ok(())
}

fn assert_heading_samples_close(
    left_label: &str,
    right_label: &str,
    group: &str,
    left: &[HeadingSample],
    right: &[HeadingSample],
) -> Result<()> {
    if left.len() != right.len() {
        bail!(
            "{group}: {left_label} produced {} samples, {right_label} produced {}",
            left.len(),
            right.len()
        );
    }
    for (idx, (left_sample, right_sample)) in left.iter().zip(right).enumerate() {
        assert_close(
            &format!("{group}[{idx}].t_s"),
            left_sample.t_s,
            right_sample.t_s,
        )?;
        assert_close(
            &format!("{group}[{idx}].lon_deg"),
            left_sample.lon_deg,
            right_sample.lon_deg,
        )?;
        assert_close(
            &format!("{group}[{idx}].lat_deg"),
            left_sample.lat_deg,
            right_sample.lat_deg,
        )?;
        assert_close(
            &format!("{group}[{idx}].yaw_deg"),
            left_sample.yaw_deg,
            right_sample.yaw_deg,
        )?;
    }
    Ok(())
}

fn assert_close(label: &str, left: f64, right: f64) -> Result<()> {
    if left.is_nan() && right.is_nan() {
        return Ok(());
    }
    if (left - right).abs() <= POINT_TOL {
        return Ok(());
    }
    bail!("{label}: {left} != {right} within {POINT_TOL}");
}

fn find_trace<'a>(traces: &'a [Trace], name: &str) -> Option<&'a Trace> {
    traces.iter().find(|trace| trace.name == name)
}

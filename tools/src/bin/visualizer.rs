#![recursion_limit = "1024"]
#![allow(clippy::double_ended_iterator_last, clippy::nonminimal_bool)]

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use anyhow::Result;
#[cfg(not(target_arch = "wasm32"))]
use clap::{Parser, ValueEnum};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::eval::gnss_ins::wrap_deg180;
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::eval::state_summary::{SummaryMode, summarize_trace_pair};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::eval::trace::sample_nearest_value;
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::model::{PlotData, Trace, VisualizerMountMode};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::pipeline::synthetic::{
    SyntheticNoiseMode, SyntheticVisualizerConfig, build_synthetic_plot_data,
};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::replay_job::{
    GenericReplayJobConfig, load_generic_replay_dir, run_generic_replay_job,
};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::stats::{
    group_stats, max_gap_sec, max_gap_trace, max_step_abs, trace_stats, trace_time_bounds,
    trace_value_bounds,
};
#[cfg(not(target_arch = "wasm32"))]
use fusion_tools::visualizer::ui::{
    LaunchSettings, NativeRecordingCatalog, ReplayState, run_visualizer,
};

#[cfg(not(target_arch = "wasm32"))]
#[derive(Parser, Debug)]
#[command(name = "visualizer")]
struct Args {
    /// Run independent synthetic covariance trials through the production filter.
    #[arg(long, conflicts_with_all = ["logfile", "generic_replay_dir", "synthetic_motion_def", "navigation_profile"])]
    consistency_suite: bool,
    /// Comma-separated covariance scenarios, or all.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "stationary,accel_brake,figure_eight"
    )]
    consistency_cases: Vec<String>,
    #[arg(long, default_value_t = 100)]
    consistency_runs: usize,
    #[arg(long, default_value = "target/covariance-consistency")]
    consistency_output: PathBuf,
    #[arg(long, default_value_t = 1)]
    consistency_covariance_stride: u16,
    #[arg(long, default_value_t = 10)]
    consistency_pseudo_stride: u16,
    /// Scale assumed IMU white-noise standard deviation; truth is unchanged.
    #[arg(long, default_value_t = 1.0)]
    consistency_imu_noise_scale: f64,
    /// Scale the filter's assumed receiver standard deviation; truth is unchanged.
    #[arg(long, default_value_t = 1.0)]
    consistency_gnss_noise_scale: f64,
    /// Scale physical and assumed gyro white-noise standard deviations together.
    #[arg(long, default_value_t = 1.0)]
    consistency_gyro_white_noise_scale: f64,
    /// Scale the assumed lateral NHC standard deviation; truth is unchanged.
    #[arg(long, default_value_t = 1.0)]
    consistency_rear_axle_y_noise_scale: f64,
    /// Scale the assumed vertical NHC standard deviation; truth is unchanged.
    #[arg(long, default_value_t = 1.0)]
    consistency_rear_axle_z_noise_scale: f64,
    /// Add motion-conditioned lateral NHC intensity (known-prior campaign).
    #[arg(long)]
    consistency_adaptive_nhc_y: bool,
    /// Add motion-conditioned vertical NHC intensity (known-prior campaign).
    #[arg(long)]
    consistency_adaptive_nhc_z: bool,
    /// Persistent lateral-slip correlation time used for the adaptive intensity.
    #[arg(long, default_value_t = 10.0)]
    consistency_nhc_lateral_correlation_s: f64,
    /// Persistent body/path pitch correlation time used for the adaptive intensity.
    #[arg(long, default_value_t = 5.0)]
    consistency_nhc_vertical_correlation_s: f64,
    /// Enable two Gauss-Markov rear-velocity residual states (known-prior campaign).
    #[arg(long)]
    consistency_gauss_markov_nhc: bool,
    #[arg(long, default_value_t = 0.2)]
    consistency_gm_lateral_std_mps: f32,
    #[arg(long, default_value_t = 0.1)]
    consistency_gm_vertical_std_mps: f32,
    #[arg(long, default_value_t = 10.0)]
    consistency_gm_lateral_correlation_s: f32,
    #[arg(long, default_value_t = 5.0)]
    consistency_gm_vertical_correlation_s: f32,
    #[arg(long, default_value_t = 0.01)]
    consistency_gm_white_std_mps: f32,
    /// Diagnostic control treating the white standard deviation as per-update.
    #[arg(long)]
    consistency_gm_per_update_white_remainder: bool,
    /// Diagnostic comparison with the instantaneous noisy rear-distance derivative.
    #[arg(long)]
    consistency_gm_raw_distance_jacobian: bool,
    /// Diagnostic comparison with the instantaneous rear-motion mounting derivative.
    #[arg(long)]
    consistency_gm_raw_mount_jacobian: bool,
    /// Diagnostic comparison with an additive colored-residual error reset.
    #[arg(long)]
    consistency_gm_additive_residual_reset: bool,
    /// Diagnostic comparison with an additive ECEF velocity error reset.
    #[arg(long)]
    consistency_gm_additive_velocity_reset: bool,
    /// Diagnostic comparison with the roll-only residual reset.
    #[arg(long)]
    consistency_gm_roll_only_residual_reset: bool,
    /// Diagnostic comparison with the variable-order historical rate fit.
    #[arg(long)]
    consistency_gm_adaptive_rate_fit: bool,
    /// Diagnostic comparison using the instantaneous estimated forward velocity.
    #[arg(long)]
    consistency_gm_instant_speed_regressor: bool,
    /// Diagnostic comparison with the preceding single-window gyro fit.
    #[arg(long)]
    consistency_gm_local_rate_fit: bool,
    /// Withhold NHC, keeping otherwise applicable gyro-turn observations.
    #[arg(long)]
    consistency_disable_rear_axle: bool,
    /// Hold height's mean while retaining its uncertainty and correlations.
    #[arg(long)]
    consistency_consider_height: bool,
    /// Hold rear distance's mean while retaining its uncertainty and correlations.
    #[arg(long)]
    consistency_consider_rear_distance: bool,
    #[arg(value_name = "LOGFILE")]
    logfile: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    generic_replay_dir: Option<PathBuf>,
    /// JSON catalog of local CSV replay directories to switch between in the UI.
    #[arg(long, value_name = "JSON", requires = "generic_replay_dir")]
    generic_replay_catalog: Option<PathBuf>,
    #[arg(long, alias = "synthetic-scenario")]
    synthetic_motion_def: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = SyntheticNoiseArg::Truth)]
    synthetic_noise: SyntheticNoiseArg,
    #[arg(long, default_value_t = 1)]
    synthetic_seed: u64,
    #[arg(long)]
    synthetic_disable_imu_noise: bool,
    #[arg(long)]
    synthetic_disable_gnss_noise: bool,
    #[arg(long, default_value_t = 5.0)]
    synthetic_mount_roll_deg: f64,
    #[arg(long, default_value_t = -5.0)]
    synthetic_mount_pitch_deg: f64,
    #[arg(long, default_value_t = 5.0)]
    synthetic_mount_yaw_deg: f64,
    #[arg(long, default_value_t = 100.0)]
    synthetic_imu_hz: f64,
    #[arg(long, default_value_t = 2.0)]
    synthetic_gnss_hz: f64,
    #[arg(long, default_value_t = 0.0)]
    synthetic_gnss_time_shift_ms: f64,
    #[arg(long, default_value_t = 0.0)]
    synthetic_early_vel_bias_n_mps: f64,
    #[arg(long, default_value_t = 0.0)]
    synthetic_early_vel_bias_e_mps: f64,
    #[arg(long, default_value_t = 0.0)]
    synthetic_early_vel_bias_d_mps: f64,
    #[arg(long)]
    synthetic_early_fault_start_s: Option<f64>,
    #[arg(long)]
    synthetic_early_fault_end_s: Option<f64>,
    #[arg(long)]
    max_records: Option<usize>,
    #[arg(long)]
    profile_only: bool,
    #[arg(
        long = "misalignment",
        alias = "navigation-imu-source",
        default_value = "auto",
        value_parser = parse_misalignment
    )]
    misalignment: VisualizerMountMode,
    #[arg(long)]
    dump_align_axis_time_s: Option<f64>,
    #[arg(long, default_value_t = 3.0)]
    dump_window_s: f64,
    #[arg(long, default_value_t = 0)]
    gnss_outage_count: usize,
    #[arg(long, default_value_t = 0.0)]
    gnss_outage_duration_s: f64,
    #[arg(long, default_value_t = 1)]
    gnss_outage_seed: u64,
    /// Serialized physical navigation profile (otherwise use the illustrative default).
    #[arg(long)]
    navigation_profile: Option<PathBuf>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, ValueEnum)]
enum SyntheticNoiseArg {
    Truth,
    Low,
    Mid,
    High,
}

#[cfg(not(target_arch = "wasm32"))]
impl From<SyntheticNoiseArg> for SyntheticNoiseMode {
    fn from(value: SyntheticNoiseArg) -> Self {
        match value {
            SyntheticNoiseArg::Truth => Self::Truth,
            SyntheticNoiseArg::Low => Self::Low,
            SyntheticNoiseArg::Mid => Self::Mid,
            SyntheticNoiseArg::High => Self::High,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    let args = Args::parse();
    if args.consistency_suite {
        use fusion_tools::eval::consistency::{
            ConsistencyConfig, GaussMarkovNhcSettings, run_campaign,
        };
        anyhow::ensure!(
            args.synthetic_imu_hz.fract() == 0.0
                && (20.0..=1000.0).contains(&args.synthetic_imu_hz),
            "consistency IMU rate must be an integer from 20 to 1000 Hz"
        );
        let report = run_campaign(ConsistencyConfig {
            runs: args.consistency_runs,
            first_seed: args.synthetic_seed,
            imu_hz: args.synthetic_imu_hz as u16,
            covariance_stride: args.consistency_covariance_stride,
            pseudo_stride: args.consistency_pseudo_stride,
            assumed_imu_noise_scale: args.consistency_imu_noise_scale,
            assumed_gnss_noise_scale: args.consistency_gnss_noise_scale,
            gyro_white_noise_scale: args.consistency_gyro_white_noise_scale,
            assumed_rear_axle_noise_scale: [
                args.consistency_rear_axle_y_noise_scale,
                args.consistency_rear_axle_z_noise_scale,
            ],
            adaptive_rear_axle: [
                args.consistency_adaptive_nhc_y,
                args.consistency_adaptive_nhc_z,
            ],
            adaptive_rear_axle_correlation_s: [
                args.consistency_nhc_lateral_correlation_s,
                args.consistency_nhc_vertical_correlation_s,
            ],
            gauss_markov_nhc: args
                .consistency_gauss_markov_nhc
                .then_some(GaussMarkovNhcSettings {
                    stationary_std_mps: [
                        args.consistency_gm_lateral_std_mps,
                        args.consistency_gm_vertical_std_mps,
                    ],
                    correlation_time_s: [
                        args.consistency_gm_lateral_correlation_s,
                        args.consistency_gm_vertical_correlation_s,
                    ],
                    white_std_mps: args.consistency_gm_white_std_mps,
                    fixed_white_intensity: !args.consistency_gm_per_update_white_remainder,
                    independent_distance_sensitivity: !args.consistency_gm_raw_distance_jacobian,
                    conditional_mount_sensitivity: !args.consistency_gm_raw_mount_jacobian,
                    transport_residual_error: !args.consistency_gm_additive_residual_reset,
                    transport_velocity_error: !args.consistency_gm_additive_velocity_reset,
                    transport_mount_speed_error: !args.consistency_gm_roll_only_residual_reset,
                    stable_rate_fit: !args.consistency_gm_adaptive_rate_fit,
                    physical_speed_forecast: !args.consistency_gm_instant_speed_regressor,
                    historical_rate_fit: !args.consistency_gm_local_rate_fit,
                }),
            disable_rear_axle: args.consistency_disable_rear_axle,
            estimate_antenna_height: !args.consistency_consider_height,
            estimate_rear_axle_distance: !args.consistency_consider_rear_distance,
            cases: args.consistency_cases,
        })?;
        report.write(&args.consistency_output)?;
        println!(
            "{}\nReport: {}",
            report.summary(),
            args.consistency_output.display()
        );
        if !args.profile_only {
            run_visualizer(report.plot_data(), false, None, None)?;
        }
        return Ok(());
    }
    let t0 = Instant::now();
    let filter_cfg = if let Some(path) = &args.navigation_profile {
        serde_json::from_str::<FusionTuningConfig>(&std::fs::read_to_string(path)?)?
    } else {
        FusionTuningConfig::default()
    };
    filter_cfg.create_filter(None)?;
    let gnss_outages = GnssOutageConfig {
        count: args.gnss_outage_count,
        duration_s: args.gnss_outage_duration_s,
        seed: args.gnss_outage_seed,
    };
    let (data, has_itow, input_label, input_records, t_read, replay_state) = if let Some(
        replay_dir,
    ) =
        args.generic_replay_dir.as_ref()
    {
        let replay = load_generic_replay_dir(replay_dir)?;
        let input_records = replay.imu.len()
            + replay.gnss.len()
            + replay.reference_attitude.len()
            + replay.reference_mount.len()
            + replay.reference_position.len()
            + replay.reference_motion.len();
        let t_read = Instant::now();
        let data = run_generic_replay_job(
            &replay,
            GenericReplayJobConfig::complete(args.misalignment, filter_cfg, gnss_outages),
        )?;
        (
            data,
            false,
            format!("generic-csv:{}", replay_dir.display()),
            input_records,
            t_read,
            None,
        )
    } else if let Some(motion_def) = args.synthetic_motion_def.clone() {
        let synth_cfg = SyntheticVisualizerConfig {
            motion_def: Some(motion_def.clone()),
            motion_label: motion_def.display().to_string(),
            motion_text: None,
            noise_mode: args.synthetic_noise.into(),
            disable_imu_noise: args.synthetic_disable_imu_noise,
            disable_gnss_noise: args.synthetic_disable_gnss_noise,
            seed: args.synthetic_seed,
            mount_rpy_deg: [
                args.synthetic_mount_roll_deg,
                args.synthetic_mount_pitch_deg,
                args.synthetic_mount_yaw_deg,
            ],
            imu_hz: args.synthetic_imu_hz,
            gnss_hz: args.synthetic_gnss_hz,
            gnss_time_shift_ms: args.synthetic_gnss_time_shift_ms,
            early_vel_bias_ned_mps: [
                args.synthetic_early_vel_bias_n_mps,
                args.synthetic_early_vel_bias_e_mps,
                args.synthetic_early_vel_bias_d_mps,
            ],
            early_fault_window_s: args
                .synthetic_early_fault_start_s
                .zip(args.synthetic_early_fault_end_s),
        };
        let data =
            build_synthetic_plot_data(&synth_cfg, args.misalignment, filter_cfg, gnss_outages)?;
        let replay = ReplayState {
            bytes: Vec::new(),
            synthetic: Some(synth_cfg),
            max_records: args.max_records,
            misalignment: args.misalignment,
            filter_cfg,
            gnss_outages,
        };
        (
            data,
            false,
            format!("synthetic:{}", motion_def.display()),
            0usize,
            Instant::now(),
            Some(replay),
        )
    } else {
        let logfile = args
            .logfile
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "<none>".to_string());
        anyhow::bail!(
            "binary replay is unavailable in this checkout (input: {logfile}); use --generic-replay-dir or --synthetic-motion-def"
        );
    };
    let t_build = Instant::now();
    let (n_traces, n_points) = trace_stats(&data);
    let (tmin, tmax) = trace_time_bounds(&data).unwrap_or((f64::NAN, f64::NAN));
    eprintln!(
        "[profile] input={} records={} read={:.3}s build={:.3}s total_pre_ui={:.3}s traces={} points={} t_range=[{:.3}, {:.3}]s",
        input_label,
        input_records,
        (t_read - t0).as_secs_f64(),
        (t_build - t_read).as_secs_f64(),
        (t_build - t0).as_secs_f64(),
        n_traces,
        n_points,
        tmin,
        tmax
    );
    eprintln!(
        "[profile] navigation misalignment={:?}, profile={}",
        args.misalignment,
        serde_json::to_string(&filter_cfg)?
    );
    for (name, nt, np) in [
        group_stats("speed", &data.speed),
        group_stats("vehicle_motion_gyro", &data.vehicle_motion_gyro),
        group_stats("vehicle_motion_accel", &data.vehicle_motion_accel),
        group_stats("sat_cn0", &data.sat_cn0),
        group_stats("imu_raw_gyro", &data.imu_raw_gyro),
        group_stats("imu_raw_accel", &data.imu_raw_accel),
        group_stats("imu_cal_gyro", &data.imu_cal_gyro),
        group_stats("imu_cal_accel", &data.imu_cal_accel),
        group_stats("orientation", &data.orientation),
        group_stats("other", &data.other),
        group_stats("navigation_cmp_pos", &data.navigation_cmp_pos),
        group_stats("navigation_cmp_vel", &data.navigation_cmp_vel),
        group_stats("navigation_cmp_att", &data.navigation_cmp_att),
        group_stats("navigation_meas_gyro", &data.navigation_meas_gyro),
        group_stats("navigation_meas_accel", &data.navigation_meas_accel),
        group_stats("navigation_bias_gyro", &data.navigation_bias_gyro),
        group_stats("navigation_bias_accel", &data.navigation_bias_accel),
        group_stats("navigation_parameters", &data.navigation_parameters),
        group_stats("navigation_cov_bias", &data.navigation_cov_bias),
        group_stats("navigation_cov_nonbias", &data.navigation_cov_nonbias),
        group_stats("navigation_mount_sigma", &data.navigation_mount_sigma),
        group_stats("navigation_mount_dx", &data.navigation_mount_dx),
        group_stats("navigation_nhc_mount_dx", &data.navigation_nhc_mount_dx),
        group_stats("navigation_nhc_innovation", &data.navigation_nhc_innovation),
        group_stats("navigation_nhc_nis", &data.navigation_nhc_nis),
        group_stats(
            "navigation_nhc_h_mount_norm",
            &data.navigation_nhc_h_mount_norm,
        ),
        group_stats("navigation_misalignment", &data.navigation_misalignment),
        group_stats(
            "navigation_bump_pitch_speed",
            &data.navigation_bump_pitch_speed,
        ),
        group_stats("navigation_bump_diag", &data.navigation_bump_diag),
        group_stats("navigation_road_roughness", &data.navigation_road_roughness),
        group_stats("navigation_map", &data.navigation_map),
        group_stats("align_cmp_att", &data.align_cmp_att),
        group_stats("align_res_vel", &data.align_res_vel),
        group_stats("align_axis_err", &data.align_axis_err),
        group_stats("align_motion", &data.align_motion),
        group_stats("align_roll_contrib", &data.align_roll_contrib),
        group_stats("align_pitch_contrib", &data.align_pitch_contrib),
        group_stats("align_yaw_contrib", &data.align_yaw_contrib),
        group_stats("align_cov", &data.align_cov),
    ] {
        eprintln!("[profile] group={} traces={} points={}", name, nt, np);
    }
    eprintln!(
        "[profile] max_gap_s raw_gyro={:.3} raw_accel={:.3} cal_gyro={:.3} cal_accel={:.3}",
        max_gap_sec(&data.imu_raw_gyro),
        max_gap_sec(&data.imu_raw_accel),
        max_gap_sec(&data.imu_cal_gyro),
        max_gap_sec(&data.imu_cal_accel),
    );
    eprintln!("[profile] road_events count={}", data.road_events.len());
    for event in &data.road_events {
        eprintln!(
            "[profile] road_event kind={} t_s={:.3} confidence={:.3} lat={:.8} lon={:.8}",
            event.kind, event.t_s, event.confidence, event.lat_deg, event.lon_deg
        );
    }
    eprintln!("[profile] road_segments count={}", data.road_segments.len());
    for event in &data.road_segments {
        eprintln!(
            "[profile] road_segment kind={} start_t_s={:.3} end_t_s={:.3} duration_s={:.3} mean_pitch_deg={:.3} peak_abs_pitch_deg={:.3} mean_speed_mps={:.3} peak_speed_mps={:.3} delta_speed_mps={:.3} mean_accel_mps2={:.3} peak_accel_mps2={:.3}",
            event.kind,
            event.start_t_s,
            event.end_t_s,
            event.duration_s,
            event.mean_pitch_deg,
            event.peak_abs_pitch_deg,
            event.mean_speed_mps,
            event.peak_speed_mps,
            event.delta_speed_mps,
            event.mean_accel_mps2,
            event.peak_accel_mps2
        );
    }
    let trip = data.trip_summary;
    eprintln!(
        "[profile] trip_stats samples={} distance_m={:.3} duration_s={:.3} moving_s={:.3} mean_speed_mps={:.3} peak_speed_mps={:.3} reverse_distance_m={:.3} reverse_duration_s={:.3} elevation_gain_m={:.3} elevation_loss_m={:.3} elevation_valid={} roughness_rms_mps2={:.3} roughness_level={} speed_bumps={} road_shocks={} rough_road={} hills={} reverse_events={} harsh_events={} data_gaps={}",
        trip.sample_count,
        trip.distance_m,
        trip.duration_s,
        trip.moving_duration_s,
        trip.mean_speed_mps,
        trip.peak_speed_mps,
        trip.reverse_distance_m,
        trip.reverse_duration_s,
        trip.elevation_gain_m,
        trip.elevation_loss_m,
        trip.elevation_valid,
        trip.road_roughness_rms_mps2,
        trip.road_roughness_level,
        trip.events.speed_bumps,
        trip.events.road_shocks,
        trip.events.rough_road,
        trip.events.uphill + trip.events.downhill,
        trip.events.reverse,
        trip.events.harsh_acceleration + trip.events.harsh_braking + trip.events.harsh_cornering,
        trip.data_gap_count
    );
    for (group, traces) in [
        ("imu_raw_gyro", &data.imu_raw_gyro),
        ("imu_raw_accel", &data.imu_raw_accel),
        ("imu_cal_gyro", &data.imu_cal_gyro),
        ("imu_cal_accel", &data.imu_cal_accel),
        ("align_cmp_att", &data.align_cmp_att),
        ("align_res_vel", &data.align_res_vel),
        ("align_axis_err", &data.align_axis_err),
        ("align_motion", &data.align_motion),
        ("navigation_meas_gyro", &data.navigation_meas_gyro),
        ("navigation_meas_accel", &data.navigation_meas_accel),
        ("navigation_misalignment", &data.navigation_misalignment),
        (
            "navigation_bump_pitch_speed",
            &data.navigation_bump_pitch_speed,
        ),
        ("navigation_bump_diag", &data.navigation_bump_diag),
        ("navigation_road_roughness", &data.navigation_road_roughness),
        ("align_roll_contrib", &data.align_roll_contrib),
        ("align_pitch_contrib", &data.align_pitch_contrib),
        ("align_yaw_contrib", &data.align_yaw_contrib),
        ("align_cov", &data.align_cov),
    ] {
        if let Some((name, gap)) = max_gap_trace(traces) {
            eprintln!(
                "[profile] max_gap_trace group={} signal={} gap_s={:.3}",
                group, name, gap
            );
        }
        if let Some((vmin, vmax)) = trace_value_bounds(traces) {
            eprintln!(
                "[profile] value_range group={} min={:.6} max={:.6}",
                group, vmin, vmax
            );
        }
        if let Some(step) = max_step_abs(traces) {
            eprintln!("[profile] max_step_abs group={} value={:.6}", group, step);
        }
    }
    for trace in &data.navigation_parameters {
        if let Some(last) = trace.points.last() {
            eprintln!(
                "[profile] estimated_parameter signal={} time_s={:.3} value={:.6}",
                trace.name, last[0], last[1]
            );
        }
    }
    print_map_bounds("navigation_map", &data.navigation_map);
    print_navigation_nhc_window_summaries(&data, tmin);
    print_mount_allocation_summaries(&data, tmin, tmax);
    if let Some(t_s) = args.dump_align_axis_time_s {
        dump_traces_near_time(
            "align_cmp_att",
            &data.align_cmp_att,
            t_s,
            args.dump_window_s,
        );
        dump_traces_near_time(
            "align_axis_err",
            &data.align_axis_err,
            t_s,
            args.dump_window_s,
        );
        dump_traces_near_time(
            "navigation_bump_diag",
            &data.navigation_bump_diag,
            t_s,
            args.dump_window_s,
        );
        dump_traces_near_time(
            "navigation_bump_pitch_speed",
            &data.navigation_bump_pitch_speed,
            t_s,
            args.dump_window_s,
        );
        dump_traces_near_time(
            "navigation_road_roughness",
            &data.navigation_road_roughness,
            t_s,
            args.dump_window_s,
        );
    }
    print_reference_error_summaries(&data);
    if args.profile_only {
        return Ok(());
    }

    let native_recordings = args
        .generic_replay_dir
        .as_deref()
        .map(|dir| NativeRecordingCatalog::load(dir, args.generic_replay_catalog.as_deref()))
        .transpose()?;
    run_visualizer(
        data,
        has_itow,
        replay_state,
        Some(LaunchSettings {
            input_description: input_label,
            misalignment: args.misalignment,
            filter_cfg,
            gnss_outages,
            native_recordings,
        }),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(target_arch = "wasm32")]
use js_sys::{Function, Object, Reflect};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn start_visualizer(canvas_id: &str) -> std::result::Result<(), JsValue> {
    let window = eframe::web_sys::window().ok_or_else(|| JsValue::from_str("missing window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("missing document"))?;
    let canvas = document
        .get_element_by_id(canvas_id)
        .ok_or_else(|| JsValue::from_str("missing visualizer canvas"))?
        .dyn_into::<eframe::web_sys::HtmlCanvasElement>()?;
    let runner = Box::leak(Box::new(eframe::WebRunner::new()));
    fusion_tools::visualizer::ui::run_visualizer_web(
        runner,
        canvas,
        fusion_tools::visualizer::model::PlotData::default(),
        false,
    )
    .await
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_generic_replay_job_json(request_json: &str) -> std::result::Result<String, JsValue> {
    let request: WebReplayJobRequest = serde_json::from_str(request_json)
        .map_err(|err| JsValue::from_str(&format!("invalid replay job request: {err}")))?;
    let response = build_web_replay_job_response(request, None);
    serde_json::to_string(&response)
        .map_err(|err| JsValue::from_str(&format!("failed to serialize replay job: {err}")))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_replay_plot_data_json(request_json: &str) -> std::result::Result<String, JsValue> {
    let request: WebReplayJobRequest = serde_json::from_str(request_json)
        .map_err(|err| JsValue::from_str(&format!("invalid replay job request: {err}")))?;
    let data = build_web_replay_plot_data(request, None)
        .map_err(|err| JsValue::from_str(&format!("replay failed: {err}")))?;
    serde_json::to_string(&data)
        .map_err(|err| JsValue::from_str(&format!("failed to serialize replay data: {err}")))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_replay_job_json_with_progress(
    request_json: &str,
    progress_callback: &Function,
) -> std::result::Result<String, JsValue> {
    let request: WebReplayJobRequest = serde_json::from_str(request_json)
        .map_err(|err| JsValue::from_str(&format!("invalid replay job request: {err}")))?;
    let job_id = request.job_id;

    let mut progress =
        |progress: fusion_tools::visualizer::pipeline::generic::GenericReplayProgress| {
            let message = Object::new();
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("type"),
                &JsValue::from_str("progress"),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("jobId"),
                &JsValue::from_f64(job_id as f64),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("progress"),
                &JsValue::from_f64(progress.fraction),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("currentTimeS"),
                &JsValue::from_f64(progress.current_t_s),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("finalTimeS"),
                &JsValue::from_f64(progress.final_t_s),
            );
            let _ = progress_callback.call1(&JsValue::NULL, &message);
        };

    let response = build_web_replay_job_response(request, Some(&mut progress));
    serde_json::to_string(&response)
        .map_err(|err| JsValue::from_str(&format!("failed to serialize replay job: {err}")))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_generic_replay_job_json_with_progress(
    request_json: &str,
    progress_callback: &Function,
) -> std::result::Result<String, JsValue> {
    build_replay_job_json_with_progress(request_json, progress_callback)
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_replay_plot_data_json_with_progress(
    request_json: &str,
    progress_callback: &Function,
) -> std::result::Result<String, JsValue> {
    let request: WebReplayJobRequest = serde_json::from_str(request_json)
        .map_err(|err| JsValue::from_str(&format!("invalid replay job request: {err}")))?;
    let job_id = request.job_id;

    let mut progress =
        |progress: fusion_tools::visualizer::pipeline::generic::GenericReplayProgress| {
            let message = Object::new();
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("type"),
                &JsValue::from_str("progress"),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("jobId"),
                &JsValue::from_f64(job_id as f64),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("progress"),
                &JsValue::from_f64(progress.fraction),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("currentTimeS"),
                &JsValue::from_f64(progress.current_t_s),
            );
            let _ = Reflect::set(
                &message,
                &JsValue::from_str("finalTimeS"),
                &JsValue::from_f64(progress.final_t_s),
            );
            let _ = progress_callback.call1(&JsValue::NULL, &message);
        };

    let data = build_web_replay_plot_data(request, Some(&mut progress))
        .map_err(|err| JsValue::from_str(&format!("replay failed: {err}")))?;
    serde_json::to_string(&data)
        .map_err(|err| JsValue::from_str(&format!("failed to serialize replay data: {err}")))
}

#[cfg(target_arch = "wasm32")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct WebReplayJobRequest {
    #[serde(default)]
    job_id: u64,
    #[serde(default)]
    misalignment: Option<String>,
    #[serde(default, alias = "navigationCfg")]
    filter_cfg: Option<fusion_tools::visualizer::pipeline::FusionTuningConfig>,
    #[serde(default)]
    gnss_outages: Option<fusion_tools::visualizer::pipeline::GnssOutageConfig>,
    label: Option<String>,
    imu_name: Option<String>,
    gnss_name: Option<String>,
    imu_csv: Option<String>,
    gnss_csv: Option<String>,
    reference_attitude_csv: Option<String>,
    reference_mount_csv: Option<String>,
    reference_position_csv: Option<String>,
    reference_motion_csv: Option<String>,
    source: Option<WebReplayJobSource>,
}

#[cfg(target_arch = "wasm32")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct WebReplayJobSource {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    imu_name: Option<String>,
    #[serde(default)]
    gnss_name: Option<String>,
    #[serde(default)]
    imu_csv: Option<String>,
    #[serde(default)]
    gnss_csv: Option<String>,
    #[serde(default)]
    reference_attitude_csv: Option<String>,
    #[serde(default)]
    reference_mount_csv: Option<String>,
    #[serde(default)]
    reference_position_csv: Option<String>,
    #[serde(default)]
    reference_motion_csv: Option<String>,
    #[serde(default)]
    motion_label: Option<String>,
    #[serde(default)]
    motion_text: Option<String>,
    #[serde(default)]
    noise_mode: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    mount_rpy_deg: Option<[f64; 3]>,
    #[serde(default)]
    imu_hz: Option<f64>,
    #[serde(default)]
    gnss_hz: Option<f64>,
    #[serde(default)]
    gnss_time_shift_ms: Option<f64>,
    #[serde(default)]
    early_vel_bias_ned_mps: Option<[f64; 3]>,
    #[serde(default)]
    early_fault_window_s: Option<[f64; 2]>,
}

#[cfg(target_arch = "wasm32")]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct WebReplayJobResponse {
    ok: bool,
    job_id: u64,
    label: String,
    source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    imu_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gnss_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[cfg(target_arch = "wasm32")]
struct WebReplayInput {
    source: String,
    label: String,
    imu_name: String,
    gnss_name: String,
    replay: fusion_tools::visualizer::pipeline::generic::GenericReplayInput,
}

#[cfg(target_arch = "wasm32")]
fn web_request_misalignment(
    request: &WebReplayJobRequest,
) -> fusion_tools::visualizer::model::VisualizerMountMode {
    request
        .misalignment
        .as_deref()
        .and_then(|value| {
            fusion_tools::visualizer::model::VisualizerMountMode::from_cli_value(value).ok()
        })
        .unwrap_or(fusion_tools::visualizer::model::VisualizerMountMode::Auto)
}

#[cfg(target_arch = "wasm32")]
fn web_request_gnss_outages(
    request: &WebReplayJobRequest,
) -> fusion_tools::visualizer::pipeline::GnssOutageConfig {
    request.gnss_outages.unwrap_or_default()
}

#[cfg(target_arch = "wasm32")]
fn web_request_filter_cfg(
    request: &WebReplayJobRequest,
) -> fusion_tools::visualizer::pipeline::FusionTuningConfig {
    request.filter_cfg.unwrap_or_default()
}

#[cfg(target_arch = "wasm32")]
fn build_web_replay_job_response(
    request: WebReplayJobRequest,
    progress: Option<
        &mut dyn FnMut(fusion_tools::visualizer::pipeline::generic::GenericReplayProgress),
    >,
) -> WebReplayJobResponse {
    let job_id = request.job_id;
    let fallback_label = request
        .label
        .clone()
        .unwrap_or_else(|| "CSV replay".to_string());
    let source_kind = request
        .source
        .as_ref()
        .and_then(|source| source.kind.as_deref())
        .unwrap_or("csv")
        .to_ascii_lowercase();
    if source_kind == "synthetic" {
        return build_web_synthetic_replay_job_response(request, progress);
    }
    let misalignment = web_request_misalignment(&request);
    let filter_cfg = web_request_filter_cfg(&request);
    let gnss_outages = web_request_gnss_outages(&request);
    match build_web_replay_input(&request) {
        Ok(input) => {
            let source = input.source;
            let label = input.label;
            let imu_name = input.imu_name;
            let gnss_name = input.gnss_name;
            let data = match progress {
                Some(progress) => {
                    fusion_tools::visualizer::pipeline::generic::build_generic_replay_plot_data_with_progress(
                        &input.replay,
                        misalignment,
                        filter_cfg,
                        gnss_outages,
                        progress,
                    )
                }
                None => fusion_tools::visualizer::pipeline::generic::build_generic_replay_plot_data(
                    &input.replay,
                    misalignment,
                    filter_cfg,
                    gnss_outages,
                ),
            };
            let mut data = match data {
                Ok(data) => data,
                Err(error) => {
                    return WebReplayJobResponse {
                        ok: false,
                        job_id,
                        label,
                        source,
                        imu_name: None,
                        gnss_name: None,
                        json: None,
                        error: Some(format!("invalid navigation profile: {error}")),
                    };
                }
            };
            fusion_tools::visualizer::replay_job::decimate_for_transport(
                &mut data,
                fusion_tools::visualizer::replay_job::WEB_TRANSPORT_MAX_POINTS_PER_TRACE,
            );
            match serde_json::to_string(&data) {
                Ok(json) => WebReplayJobResponse {
                    ok: true,
                    job_id,
                    label,
                    source,
                    imu_name: Some(imu_name),
                    gnss_name: Some(gnss_name),
                    json: Some(json),
                    error: None,
                },
                Err(err) => WebReplayJobResponse {
                    ok: false,
                    job_id,
                    label,
                    source,
                    imu_name: None,
                    gnss_name: None,
                    json: None,
                    error: Some(format!("failed to serialize replay data: {err}")),
                },
            }
        }
        Err(err) => WebReplayJobResponse {
            ok: false,
            job_id,
            label: fallback_label,
            source: "unknown".to_string(),
            imu_name: None,
            gnss_name: None,
            json: None,
            error: Some(format!("replay failed: {err}")),
        },
    }
}

#[cfg(target_arch = "wasm32")]
fn build_web_replay_plot_data(
    request: WebReplayJobRequest,
    progress: Option<
        &mut dyn FnMut(fusion_tools::visualizer::pipeline::generic::GenericReplayProgress),
    >,
) -> anyhow::Result<fusion_tools::visualizer::model::PlotData> {
    let source_kind = request
        .source
        .as_ref()
        .and_then(|source| source.kind.as_deref())
        .unwrap_or("csv")
        .to_ascii_lowercase();
    let mut data = if source_kind == "synthetic" {
        build_web_synthetic_plot_data(&request, progress)?
    } else {
        let input = build_web_replay_input(&request)?;
        let misalignment = web_request_misalignment(&request);
        let filter_cfg = web_request_filter_cfg(&request);
        let gnss_outages = web_request_gnss_outages(&request);
        match progress {
            Some(progress) => {
                fusion_tools::visualizer::pipeline::generic::build_generic_replay_plot_data_with_progress(
                    &input.replay,
                    misalignment,
                    filter_cfg,
                    gnss_outages,
                    progress,
                )
            }
            None => fusion_tools::visualizer::pipeline::generic::build_generic_replay_plot_data(
                &input.replay,
                misalignment,
                filter_cfg,
                gnss_outages,
            ),
        }?
    };
    fusion_tools::visualizer::replay_job::decimate_for_transport(
        &mut data,
        fusion_tools::visualizer::replay_job::WEB_TRANSPORT_MAX_POINTS_PER_TRACE,
    );
    Ok(data)
}

#[cfg(target_arch = "wasm32")]
fn build_web_replay_input(request: &WebReplayJobRequest) -> anyhow::Result<WebReplayInput> {
    let source = request.source.as_ref();
    let kind = source
        .and_then(|source| source.kind.as_deref())
        .unwrap_or("csv")
        .to_ascii_lowercase();
    match kind.as_str() {
        "csv" | "generic" | "real" => build_web_csv_replay_input(source, request),
        "synthetic" => anyhow::bail!("synthetic replay must be handled by the synthetic adapter"),
        other => anyhow::bail!("unsupported replay source kind '{other}'"),
    }
}

#[cfg(target_arch = "wasm32")]
fn build_web_csv_replay_input(
    source: Option<&WebReplayJobSource>,
    request: &WebReplayJobRequest,
) -> anyhow::Result<WebReplayInput> {
    let imu_csv = source
        .and_then(|source| source.imu_csv.as_deref())
        .or(request.imu_csv.as_deref())
        .unwrap_or_default();
    let gnss_csv = source
        .and_then(|source| source.gnss_csv.as_deref())
        .or(request.gnss_csv.as_deref())
        .unwrap_or_default();
    let reference_attitude_csv = source
        .and_then(|source| source.reference_attitude_csv.as_deref())
        .or(request.reference_attitude_csv.as_deref());
    let reference_mount_csv = source
        .and_then(|source| source.reference_mount_csv.as_deref())
        .or(request.reference_mount_csv.as_deref());
    let reference_position_csv = source
        .and_then(|source| source.reference_position_csv.as_deref())
        .or(request.reference_position_csv.as_deref());
    let reference_motion_csv = source
        .and_then(|source| source.reference_motion_csv.as_deref())
        .or(request.reference_motion_csv.as_deref());
    let replay =
        fusion_tools::visualizer::pipeline::generic::parse_generic_replay_csvs_with_optional_motion(
            imu_csv,
            gnss_csv,
            reference_attitude_csv,
            reference_mount_csv,
            reference_position_csv,
            reference_motion_csv,
        )?;
    Ok(WebReplayInput {
        source: "csv".to_string(),
        label: source
            .and_then(|source| source.label.clone())
            .or_else(|| request.label.clone())
            .unwrap_or_else(|| "CSV replay".to_string()),
        imu_name: source
            .and_then(|source| source.imu_name.clone())
            .or_else(|| request.imu_name.clone())
            .unwrap_or_else(|| "imu.csv".to_string()),
        gnss_name: source
            .and_then(|source| source.gnss_name.clone())
            .or_else(|| request.gnss_name.clone())
            .unwrap_or_else(|| "gnss.csv".to_string()),
        replay,
    })
}

#[cfg(target_arch = "wasm32")]
fn build_web_synthetic_replay_job_response(
    request: WebReplayJobRequest,
    progress: Option<
        &mut dyn FnMut(fusion_tools::visualizer::pipeline::generic::GenericReplayProgress),
    >,
) -> WebReplayJobResponse {
    let job_id = request.job_id;
    let fallback_label = request
        .label
        .clone()
        .unwrap_or_else(|| "Synthetic replay".to_string());
    let Some(source) = request.source.as_ref() else {
        return WebReplayJobResponse {
            ok: false,
            job_id,
            label: fallback_label,
            source: "synthetic".to_string(),
            imu_name: None,
            gnss_name: None,
            json: None,
            error: Some("synthetic replay source is missing".to_string()),
        };
    };
    let motion_label = source
        .motion_label
        .as_deref()
        .unwrap_or("synthetic.scenario");
    let motion_text = source.motion_text.as_deref().map(str::to_string);
    let noise = match source
        .noise_mode
        .as_deref()
        .unwrap_or("truth")
        .to_ascii_lowercase()
        .as_str()
    {
        "truth" | "none" | "zero" => {
            fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Truth
        }
        "low" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Low,
        "mid" | "medium" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Mid,
        "high" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::High,
        other => {
            return WebReplayJobResponse {
                ok: false,
                job_id,
                label: fallback_label,
                source: "synthetic".to_string(),
                imu_name: None,
                gnss_name: None,
                json: None,
                error: Some(format!("unsupported synthetic noise mode '{other}'")),
            };
        }
    };
    let synth_cfg = fusion_tools::visualizer::pipeline::synthetic::SyntheticVisualizerConfig {
        motion_def: None,
        motion_label: motion_label.to_string(),
        motion_text,
        noise_mode: noise,
        disable_imu_noise: false,
        disable_gnss_noise: false,
        seed: source.seed.unwrap_or(1),
        mount_rpy_deg: source.mount_rpy_deg.unwrap_or([5.0, -5.0, 5.0]),
        imu_hz: source.imu_hz.unwrap_or(100.0),
        gnss_hz: source.gnss_hz.unwrap_or(2.0),
        gnss_time_shift_ms: source.gnss_time_shift_ms.unwrap_or(0.0),
        early_vel_bias_ned_mps: source.early_vel_bias_ned_mps.unwrap_or([0.0, 0.0, 0.0]),
        early_fault_window_s: source
            .early_fault_window_s
            .map(|window| (window[0], window[1])),
    };
    let data_result = match progress {
        Some(progress) => {
            fusion_tools::visualizer::pipeline::synthetic::build_synthetic_plot_data_with_progress(
                &synth_cfg,
                web_request_misalignment(&request),
                web_request_filter_cfg(&request),
                web_request_gnss_outages(&request),
                progress,
            )
        }
        None => fusion_tools::visualizer::pipeline::synthetic::build_synthetic_plot_data(
            &synth_cfg,
            web_request_misalignment(&request),
            web_request_filter_cfg(&request),
            web_request_gnss_outages(&request),
        ),
    };
    let label = source
        .label
        .clone()
        .or_else(|| request.label.clone())
        .unwrap_or_else(|| format!("Synthetic: {motion_label}"));
    match data_result {
        Ok(mut data) => {
            fusion_tools::visualizer::replay_job::decimate_for_transport(
                &mut data,
                fusion_tools::visualizer::replay_job::WEB_TRANSPORT_MAX_POINTS_PER_TRACE,
            );
            match serde_json::to_string(&data) {
                Ok(json) => WebReplayJobResponse {
                    ok: true,
                    job_id,
                    label,
                    source: "synthetic".to_string(),
                    imu_name: Some("synthetic IMU".to_string()),
                    gnss_name: Some("synthetic GNSS".to_string()),
                    json: Some(json),
                    error: None,
                },
                Err(err) => WebReplayJobResponse {
                    ok: false,
                    job_id,
                    label,
                    source: "synthetic".to_string(),
                    imu_name: None,
                    gnss_name: None,
                    json: None,
                    error: Some(format!("failed to serialize replay data: {err}")),
                },
            }
        }
        Err(err) => WebReplayJobResponse {
            ok: false,
            job_id,
            label,
            source: "synthetic".to_string(),
            imu_name: None,
            gnss_name: None,
            json: None,
            error: Some(format!("synthetic replay failed: {err}")),
        },
    }
}

#[cfg(target_arch = "wasm32")]
fn build_web_synthetic_plot_data(
    request: &WebReplayJobRequest,
    progress: Option<
        &mut dyn FnMut(fusion_tools::visualizer::pipeline::generic::GenericReplayProgress),
    >,
) -> anyhow::Result<fusion_tools::visualizer::model::PlotData> {
    let Some(source) = request.source.as_ref() else {
        anyhow::bail!("synthetic replay source is missing");
    };
    let motion_label = source
        .motion_label
        .as_deref()
        .unwrap_or("synthetic.scenario");
    let motion_text = source.motion_text.as_deref().map(str::to_string);
    let noise = match source
        .noise_mode
        .as_deref()
        .unwrap_or("truth")
        .to_ascii_lowercase()
        .as_str()
    {
        "truth" | "none" | "zero" => {
            fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Truth
        }
        "low" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Low,
        "mid" | "medium" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::Mid,
        "high" => fusion_tools::visualizer::pipeline::synthetic::SyntheticNoiseMode::High,
        other => anyhow::bail!("unsupported synthetic noise mode '{other}'"),
    };
    let synth_cfg = fusion_tools::visualizer::pipeline::synthetic::SyntheticVisualizerConfig {
        motion_def: None,
        motion_label: motion_label.to_string(),
        motion_text,
        noise_mode: noise,
        disable_imu_noise: false,
        disable_gnss_noise: false,
        seed: source.seed.unwrap_or(1),
        mount_rpy_deg: source.mount_rpy_deg.unwrap_or([5.0, -5.0, 5.0]),
        imu_hz: source.imu_hz.unwrap_or(100.0),
        gnss_hz: source.gnss_hz.unwrap_or(2.0),
        gnss_time_shift_ms: source.gnss_time_shift_ms.unwrap_or(0.0),
        early_vel_bias_ned_mps: source.early_vel_bias_ned_mps.unwrap_or([0.0, 0.0, 0.0]),
        early_fault_window_s: source
            .early_fault_window_s
            .map(|window| (window[0], window[1])),
    };
    match progress {
        Some(progress) => {
            fusion_tools::visualizer::pipeline::synthetic::build_synthetic_plot_data_with_progress(
                &synth_cfg,
                web_request_misalignment(request),
                web_request_filter_cfg(request),
                web_request_gnss_outages(request),
                progress,
            )
        }
        None => fusion_tools::visualizer::pipeline::synthetic::build_synthetic_plot_data(
            &synth_cfg,
            web_request_misalignment(request),
            web_request_filter_cfg(request),
            web_request_gnss_outages(request),
        ),
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn build_generic_replay_plot_data_json(
    imu_csv: &str,
    gnss_csv: &str,
    reference_attitude_csv: Option<String>,
    reference_mount_csv: Option<String>,
    reference_position_csv: Option<String>,
    reference_motion_csv: Option<String>,
) -> std::result::Result<String, JsValue> {
    let data = fusion_tools::visualizer::replay_job::run_generic_csv_replay_job(
        fusion_tools::visualizer::replay_job::GenericReplayCsvJob {
            imu_csv,
            gnss_csv,
            reference_attitude_csv: reference_attitude_csv.as_deref(),
            reference_mount_csv: reference_mount_csv.as_deref(),
            reference_position_csv: reference_position_csv.as_deref(),
            reference_motion_csv: reference_motion_csv.as_deref(),
            config: fusion_tools::visualizer::replay_job::GenericReplayJobConfig::web_transport(),
        },
    )
    .map_err(|err| JsValue::from_str(&format!("CSV replay failed: {err}")))?;
    serde_json::to_string(&data)
        .map_err(|err| JsValue::from_str(&format!("failed to serialize replay data: {err}")))
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_misalignment(s: &str) -> Result<VisualizerMountMode, String> {
    VisualizerMountMode::from_cli_value(s)
}

#[cfg(not(target_arch = "wasm32"))]
fn dump_traces_near_time(group: &str, traces: &[Trace], t_s: f64, window_s: f64) {
    let half = 0.5 * window_s.abs();
    eprintln!(
        "[dump] group={} center_t_s={:.3} window_s={:.3}",
        group, t_s, window_s
    );
    for trace in traces {
        let mut any = false;
        for p in &trace.points {
            if (p[0] - t_s).abs() <= half {
                if !any {
                    eprintln!("[dump] trace={}", trace.name);
                    any = true;
                }
                eprintln!("[dump]   t_s={:.3} value={:.6}", p[0], p[1]);
            }
        }
        if !any {
            eprintln!("[dump] trace={} no points in window", trace.name);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_reference_error_summaries(data: &PlotData) {
    for (group, system, state, trace_name, reference_name, mode) in [
        (
            "pos",
            "Navigation",
            "N",
            "Navigation posN [m]",
            "GNSS posN [m]",
            SummaryMode::Linear,
        ),
        (
            "pos",
            "Navigation",
            "E",
            "Navigation posE [m]",
            "GNSS posE [m]",
            SummaryMode::Linear,
        ),
        (
            "pos",
            "Navigation",
            "D",
            "Navigation posD [m]",
            "GNSS posD [m]",
            SummaryMode::Linear,
        ),
        (
            "vel",
            "Navigation",
            "N",
            "Navigation velN [m/s]",
            "GNSS velN [m/s]",
            SummaryMode::Linear,
        ),
        (
            "vel",
            "Navigation",
            "E",
            "Navigation velE [m/s]",
            "GNSS velE [m/s]",
            SummaryMode::Linear,
        ),
        (
            "vel",
            "Navigation",
            "D",
            "Navigation velD [m/s]",
            "GNSS velD [m/s]",
            SummaryMode::Linear,
        ),
        (
            "att",
            "Navigation",
            "roll",
            "Navigation roll [deg]",
            "Reference roll [deg]",
            SummaryMode::AngleDeg,
        ),
        (
            "att",
            "Navigation",
            "pitch",
            "Navigation pitch [deg]",
            "Reference pitch [deg]",
            SummaryMode::AngleDeg,
        ),
        (
            "att",
            "Navigation",
            "yaw",
            "Navigation yaw [deg]",
            "Reference yaw [deg]",
            SummaryMode::AngleDeg,
        ),
        (
            "mount",
            "Navigation",
            "roll",
            "Navigation mount roll [deg]",
            "Reference mount roll [deg]",
            SummaryMode::AngleDeg,
        ),
        (
            "mount",
            "Navigation",
            "pitch",
            "Navigation mount pitch [deg]",
            "Reference mount pitch [deg]",
            SummaryMode::AngleDeg,
        ),
        (
            "mount",
            "Navigation",
            "yaw",
            "Navigation mount yaw [deg]",
            "Reference mount yaw [deg]",
            SummaryMode::AngleDeg,
        ),
    ] {
        let traces = match (group, system) {
            ("pos", "Navigation") | ("vel", "Navigation") => data.navigation_cmp_pos_or_vel(group),
            ("att", "Navigation") => data.navigation_cmp_att.as_slice(),
            ("mount", "Navigation") => data.navigation_misalignment.as_slice(),
            _ => &[],
        };
        let reference_traces = match group {
            "pos" => data.navigation_cmp_pos.as_slice(),
            "vel" => data.navigation_cmp_vel.as_slice(),
            _ => traces,
        };
        let Some(trace) = find_profile_trace(traces, group, system, state, trace_name) else {
            continue;
        };
        let Some(reference) =
            find_profile_reference_trace(reference_traces, group, state, reference_name)
        else {
            continue;
        };
        if let Some(summary) =
            summarize_trace_pair(system, state, trace, Some(reference), mode, None)
        {
            eprintln!(
                "[profile] ref_error group={} system={} state={} samples={} final={:.6} ref_final={:.6} final_err={:.6} mae={:.6} rmse={:.6} p95={:.6} tail_span={:.6} tail_drift={:.6}",
                group,
                system,
                state,
                summary.sample_count,
                summary.final_value,
                summary.final_reference.unwrap_or(f64::NAN),
                summary.final_error.unwrap_or(f64::NAN),
                summary.mean_abs_error.unwrap_or(f64::NAN),
                summary.rmse_error.unwrap_or(f64::NAN),
                summary.p95_abs_error.unwrap_or(f64::NAN),
                summary.tail_span_error.unwrap_or(f64::NAN),
                summary.tail_drift_value,
            );
        }
    }
    for (system, traces, trace_name) in [
        (
            "Navigation",
            data.navigation_misalignment.as_slice(),
            "Navigation mount quaternion error [deg]",
        ),
        (
            "Align",
            data.align_cmp_att.as_slice(),
            "Align mount quaternion error [deg]",
        ),
    ] {
        let Some(trace) = find_trace(traces, trace_name) else {
            continue;
        };
        if let Some(summary) =
            summarize_trace_pair(system, "mount_qerr", trace, None, SummaryMode::Linear, None)
        {
            eprintln!(
                "[profile] qerr system={} samples={} final={:.6} mean={:.6} max={:.6} tail_span={:.6} tail_drift={:.6}",
                system,
                summary.sample_count,
                summary.final_value,
                summary.mean_value,
                summary.max_value,
                summary.tail_span_value,
                summary.tail_drift_value,
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn find_trace<'a>(traces: &'a [Trace], name: &str) -> Option<&'a Trace> {
    traces.iter().find(|trace| trace.name == name)
}

#[cfg(not(target_arch = "wasm32"))]
fn find_profile_trace<'a>(
    traces: &'a [Trace],
    group: &str,
    system: &str,
    state: &str,
    preferred_name: &str,
) -> Option<&'a Trace> {
    find_trace(traces, preferred_name).or_else(|| {
        profile_trace_alias(group, system, state).and_then(|name| find_trace(traces, name))
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn find_profile_reference_trace<'a>(
    traces: &'a [Trace],
    group: &str,
    state: &str,
    preferred_name: &str,
) -> Option<&'a Trace> {
    profile_reference_alias(group, state)
        .and_then(|name| find_trace(traces, name))
        .or_else(|| find_trace(traces, preferred_name))
}

#[cfg(not(target_arch = "wasm32"))]
fn profile_trace_alias(group: &str, system: &str, state: &str) -> Option<&'static str> {
    match (group, system, state) {
        ("vel", "Navigation", "N") => Some("Navigation vN [m/s]"),
        ("vel", "Navigation", "E") => Some("Navigation vE [m/s]"),
        ("vel", "Navigation", "D") => Some("Navigation vD [m/s]"),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn profile_reference_alias(group: &str, state: &str) -> Option<&'static str> {
    match (group, state) {
        ("pos", "N") => Some("Synthetic truth posN [m]"),
        ("pos", "E") => Some("Synthetic truth posE [m]"),
        ("pos", "D") => Some("Synthetic truth posD [m]"),
        ("vel", "N") => Some("Synthetic truth vN [m/s]"),
        ("vel", "E") => Some("Synthetic truth vE [m/s]"),
        ("vel", "D") => Some("Synthetic truth vD [m/s]"),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_navigation_nhc_window_summaries(data: &PlotData, t0: f64) {
    if !t0.is_finite() {
        return;
    }
    for (start_rel, end_rel) in [(0.0, 60.0), (60.0, 120.0), (120.0, 240.0), (240.0, 600.0)] {
        let start = t0 + start_rel;
        let end = t0 + end_rel;
        for channel in ["Y", "Z"] {
            let innovation = find_trace(
                &data.navigation_nhc_innovation,
                &format!("Navigation NHC {channel} innovation [m/s]"),
            );
            let nis = find_trace(
                &data.navigation_nhc_nis,
                &format!("Navigation NHC {channel} NIS"),
            );
            let h_mount = find_trace(
                &data.navigation_nhc_h_mount_norm,
                &format!("Navigation NHC {channel} mount H norm"),
            );
            let innovation_stats = innovation.map(|trace| window_stats(trace, start, end));
            let nis_stats = nis.map(|trace| window_stats(trace, start, end));
            let h_stats = h_mount.map(|trace| window_stats(trace, start, end));
            eprintln!(
                "[profile] navigation_nhc_window channel={} window=[{:.1},{:.1}]s updates={} innov_mean={:.6} innov_rms={:.6} innov_abs_sum={:.6} nis_mean={:.6} nis_max={:.6} h_mount_mean={:.6}",
                channel,
                start_rel,
                end_rel,
                innovation_stats.map_or(0, |s| s.count),
                innovation_stats.map_or(f64::NAN, |s| s.mean),
                innovation_stats.map_or(f64::NAN, |s| s.rms),
                innovation_stats.map_or(f64::NAN, |s| s.sum_abs),
                nis_stats.map_or(f64::NAN, |s| s.mean),
                nis_stats.map_or(f64::NAN, |s| s.max),
                h_stats.map_or(f64::NAN, |s| s.mean),
            );
            for axis in ["roll", "pitch", "yaw"] {
                let correction = find_trace(
                    &data.navigation_nhc_mount_dx,
                    &format!("Navigation NHC {channel} mount {axis} correction [deg/update]"),
                );
                let correction_stats = correction.map(|trace| window_stats(trace, start, end));
                eprintln!(
                    "[profile] navigation_nhc_mount_window channel={} axis={} window=[{:.1},{:.1}]s updates={} dx_sum_deg={:.9} dx_abs_sum_deg={:.9} dx_mean_deg={:.9}",
                    channel,
                    axis,
                    start_rel,
                    end_rel,
                    correction_stats.map_or(0, |s| s.count),
                    correction_stats.map_or(f64::NAN, |s| s.sum),
                    correction_stats.map_or(f64::NAN, |s| s.sum_abs),
                    correction_stats.map_or(f64::NAN, |s| s.mean),
                );
            }
        }
        for axis in ["roll", "pitch", "yaw"] {
            let name = format!("Navigation mount {axis} [deg]");
            let drift = find_trace(&data.navigation_misalignment, &name)
                .and_then(|trace| window_first_last_delta(trace, start, end));
            if let Some((first, last, delta)) = drift {
                eprintln!(
                    "[profile] navigation_mount_state_window axis={} window=[{:.1},{:.1}]s first_deg={:.9} last_deg={:.9} delta_deg={:.9}",
                    axis, start_rel, end_rel, first, last, delta
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_mount_allocation_summaries(data: &PlotData, t0: f64, tmax: f64) {
    if !t0.is_finite() || !tmax.is_finite() {
        return;
    }
    let windows = [
        (120.0, 240.0),
        (240.0, 600.0),
        (600.0, 1200.0),
        (1200.0, 1740.0),
    ];
    for (start_rel, end_rel) in windows {
        let start = t0 + start_rel;
        let end = (t0 + end_rel).min(tmax);
        if end <= start {
            continue;
        }
        for axis in ["roll", "pitch", "yaw"] {
            print_align_allocation_window(data, axis, start_rel, end_rel, start, end);
            print_filter_allocation_window(
                data,
                "Navigation",
                axis,
                start_rel,
                end_rel,
                start,
                end,
            );
        }
        print_accel_bias_allocation_window(data, "Navigation", start_rel, end_rel, start, end);
        print_gyro_bias_allocation_window(data, "Navigation", start_rel, end_rel, start, end);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_align_allocation_window(
    data: &PlotData,
    axis: &str,
    start_rel: f64,
    end_rel: f64,
    start: f64,
    end: f64,
) {
    let Some(err_trace) = find_trace(&data.align_axis_err, &format!("Align {axis} error [deg]"))
    else {
        return;
    };
    let Some(err) = window_error_stats(err_trace, None, start, end, SummaryMode::AngleDeg) else {
        return;
    };
    let sigma = find_trace(&data.align_cov, &format!("Align {axis} sigma [deg]"))
        .map(|trace| window_stats(trace, start, end));
    eprintln!(
        "[profile] allocation_window system=Align axis={} window=[{:.1},{:.1}]s samples={} mount_err_mean={:.6} mount_err_rms={:.6} mount_err_final={:.6} mount_err_delta={:.6} mount_sigma_mean={:.6}",
        axis,
        start_rel,
        end_rel,
        err.count,
        err.mean,
        err.rms,
        err.final_value,
        err.delta,
        sigma.map_or(f64::NAN, |s| s.mean),
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn print_filter_allocation_window(
    data: &PlotData,
    system: &str,
    axis: &str,
    start_rel: f64,
    end_rel: f64,
    start: f64,
    end: f64,
) {
    let (mount_group, mount_name, att_group, att_name, sigma_group, sigma_name) = match system {
        "Navigation" => (
            data.navigation_misalignment.as_slice(),
            format!("Navigation mount {axis} [deg]"),
            data.navigation_cmp_att.as_slice(),
            format!("Navigation {axis} [deg]"),
            data.navigation_mount_sigma.as_slice(),
            format!("Navigation mount {axis} sigma [deg]"),
        ),
        _ => return,
    };
    let Some(mount) = find_trace(mount_group, &mount_name) else {
        return;
    };
    let Some(mount_reference) = find_trace(mount_group, &format!("Reference mount {axis} [deg]"))
    else {
        return;
    };
    let Some(att) = find_trace(att_group, &att_name) else {
        return;
    };
    let Some(att_reference) = find_trace(att_group, &format!("Reference {axis} [deg]")) else {
        return;
    };
    let Some(mount_err) = window_error_stats(
        mount,
        Some(mount_reference),
        start,
        end,
        SummaryMode::AngleDeg,
    ) else {
        return;
    };
    let Some(att_err) =
        window_error_stats(att, Some(att_reference), start, end, SummaryMode::AngleDeg)
    else {
        return;
    };
    let sigma = find_trace(sigma_group, &sigma_name).map(|trace| window_stats(trace, start, end));
    eprintln!(
        "[profile] allocation_window system={} axis={} window=[{:.1},{:.1}]s samples={} mount_err_mean={:.6} mount_err_rms={:.6} mount_err_final={:.6} mount_err_delta={:.6} att_err_mean={:.6} att_err_rms={:.6} att_err_final={:.6} att_err_delta={:.6} split_sum_final={:.6} split_sum_mean={:.6} mount_sigma_mean={:.6}",
        system,
        axis,
        start_rel,
        end_rel,
        mount_err.count.min(att_err.count),
        mount_err.mean,
        mount_err.rms,
        mount_err.final_value,
        mount_err.delta,
        att_err.mean,
        att_err.rms,
        att_err.final_value,
        att_err.delta,
        wrap_deg180(mount_err.final_value + att_err.final_value),
        wrap_deg180(mount_err.mean + att_err.mean),
        sigma.map_or(f64::NAN, |s| s.mean),
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn print_accel_bias_allocation_window(
    data: &PlotData,
    system: &str,
    start_rel: f64,
    end_rel: f64,
    start: f64,
    end: f64,
) {
    let (traces, prefix) = match system {
        "Navigation" => (
            data.navigation_bias_accel.as_slice(),
            "Navigation accelerometer correction",
        ),
        _ => return,
    };
    let stats = ["X", "Y", "Z"].map(|axis| {
        find_trace(traces, &format!("{prefix} {axis} [m/s^2]"))
            .map(|trace| window_stats(trace, start, end))
    });
    eprintln!(
        "[profile] allocation_bias_window system={} window=[{:.1},{:.1}]s bax_mean={:.6} bay_mean={:.6} baz_mean={:.6} bax_final={:.6} bay_final={:.6} baz_final={:.6}",
        system,
        start_rel,
        end_rel,
        stats[0].map_or(f64::NAN, |s| s.mean),
        stats[1].map_or(f64::NAN, |s| s.mean),
        stats[2].map_or(f64::NAN, |s| s.mean),
        find_trace(traces, &format!("{prefix} X [m/s^2]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
        find_trace(traces, &format!("{prefix} Y [m/s^2]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
        find_trace(traces, &format!("{prefix} Z [m/s^2]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn print_gyro_bias_allocation_window(
    data: &PlotData,
    system: &str,
    start_rel: f64,
    end_rel: f64,
    start: f64,
    end: f64,
) {
    let (traces, prefix) = match system {
        "Navigation" => (
            data.navigation_bias_gyro.as_slice(),
            "Navigation gyro correction",
        ),
        _ => return,
    };
    let stats = ["X", "Y", "Z"].map(|axis| {
        find_trace(traces, &format!("{prefix} {axis} [deg/s]"))
            .map(|trace| window_stats(trace, start, end))
    });
    let integrals = ["X", "Y", "Z"].map(|axis| {
        find_trace(traces, &format!("{prefix} {axis} [deg/s]"))
            .map(|trace| window_time_integral(trace, start, end))
            .unwrap_or(f64::NAN)
    });
    eprintln!(
        "[profile] allocation_gyro_bias_window system={} window=[{:.1},{:.1}]s bgx_mean={:.9} bgy_mean={:.9} bgz_mean={:.9} bgx_final={:.9} bgy_final={:.9} bgz_final={:.9} bgx_integral_deg={:.6} bgy_integral_deg={:.6} bgz_integral_deg={:.6}",
        system,
        start_rel,
        end_rel,
        stats[0].map_or(f64::NAN, |s| s.mean),
        stats[1].map_or(f64::NAN, |s| s.mean),
        stats[2].map_or(f64::NAN, |s| s.mean),
        find_trace(traces, &format!("{prefix} X [deg/s]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
        find_trace(traces, &format!("{prefix} Y [deg/s]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
        find_trace(traces, &format!("{prefix} Z [deg/s]"))
            .and_then(|trace| window_last_value(trace, start, end))
            .unwrap_or(f64::NAN),
        integrals[0],
        integrals[1],
        integrals[2],
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct WindowStats {
    count: usize,
    sum: f64,
    sum_abs: f64,
    mean: f64,
    rms: f64,
    max: f64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct WindowErrorStats {
    count: usize,
    mean: f64,
    rms: f64,
    final_value: f64,
    delta: f64,
}

#[cfg(not(target_arch = "wasm32"))]
fn window_error_stats(
    trace: &Trace,
    reference: Option<&Trace>,
    start: f64,
    end: f64,
    mode: SummaryMode,
) -> Option<WindowErrorStats> {
    let mut count = 0usize;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut first = None;
    let mut last = None;
    for point in &trace.points {
        let t = point[0];
        if !(t >= start && t < end) || !point[1].is_finite() {
            continue;
        }
        let value = if let Some(reference) = reference {
            let reference_value = sample_nearest_value(reference, t)?;
            diff_value(point[1], reference_value, mode)
        } else {
            point[1]
        };
        if !value.is_finite() {
            continue;
        }
        count += 1;
        sum += value;
        sum_sq += value * value;
        first.get_or_insert(value);
        last = Some(value);
    }
    let (Some(first), Some(last)) = (first, last) else {
        return None;
    };
    let n = count as f64;
    Some(WindowErrorStats {
        count,
        mean: sum / n,
        rms: (sum_sq / n).sqrt(),
        final_value: last,
        delta: diff_value(last, first, mode),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn diff_value(value: f64, reference: f64, mode: SummaryMode) -> f64 {
    match mode {
        SummaryMode::Linear => value - reference,
        SummaryMode::AngleDeg => wrap_deg180(value - reference),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn window_stats(trace: &Trace, start: f64, end: f64) -> WindowStats {
    let mut count = 0usize;
    let mut sum = 0.0;
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let mut max = f64::NEG_INFINITY;
    for point in &trace.points {
        let t = point[0];
        let v = point[1];
        if t >= start && t < end && v.is_finite() {
            count += 1;
            sum += v;
            sum_abs += v.abs();
            sum_sq += v * v;
            max = max.max(v);
        }
    }
    let n = count as f64;
    WindowStats {
        count,
        sum,
        sum_abs,
        mean: if count > 0 { sum / n } else { f64::NAN },
        rms: if count > 0 {
            (sum_sq / n).sqrt()
        } else {
            f64::NAN
        },
        max: if count > 0 { max } else { f64::NAN },
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn window_last_value(trace: &Trace, start: f64, end: f64) -> Option<f64> {
    trace
        .points
        .iter()
        .filter(|point| point[0] >= start && point[0] < end && point[1].is_finite())
        .map(|point| point[1])
        .last()
}

#[cfg(not(target_arch = "wasm32"))]
fn window_time_integral(trace: &Trace, start: f64, end: f64) -> f64 {
    let mut integral = 0.0;
    let mut previous: Option<(f64, f64)> = None;
    for point in &trace.points {
        let t = point[0];
        let v = point[1];
        if !(t >= start && t < end) || !v.is_finite() {
            continue;
        }
        if let Some((prev_t, prev_v)) = previous {
            let dt = t - prev_t;
            if dt.is_finite() && dt > 0.0 {
                integral += 0.5 * (prev_v + v) * dt;
            }
        }
        previous = Some((t, v));
    }
    integral
}

#[cfg(not(target_arch = "wasm32"))]
fn window_first_last_delta(trace: &Trace, start: f64, end: f64) -> Option<(f64, f64, f64)> {
    let mut first = None;
    let mut last = None;
    for point in &trace.points {
        let t = point[0];
        let v = point[1];
        if t >= start && t < end && v.is_finite() {
            first.get_or_insert(v);
            last = Some(v);
        }
    }
    match (first, last) {
        (Some(first), Some(last)) => Some((first, last, last - first)),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
trait PlotDataProfileExt {
    fn navigation_cmp_pos_or_vel(&self, group: &str) -> &[Trace];
}

#[cfg(not(target_arch = "wasm32"))]
impl PlotDataProfileExt for PlotData {
    fn navigation_cmp_pos_or_vel(&self, group: &str) -> &[Trace] {
        match group {
            "pos" => &self.navigation_cmp_pos,
            "vel" => &self.navigation_cmp_vel,
            _ => &[],
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_map_bounds(group: &str, traces: &[Trace]) {
    for trace in traces {
        let mut lon_min = f64::INFINITY;
        let mut lon_max = f64::NEG_INFINITY;
        let mut lat_min = f64::INFINITY;
        let mut lat_max = f64::NEG_INFINITY;
        let mut n = 0usize;
        for point in &trace.points {
            let lon = point[0];
            let lat = point[1];
            if lon.is_finite() && lat.is_finite() {
                lon_min = lon_min.min(lon);
                lon_max = lon_max.max(lon);
                lat_min = lat_min.min(lat);
                lat_max = lat_max.max(lat);
                n += 1;
            }
        }
        if n > 0 {
            eprintln!(
                "[profile] map_bounds group={} trace={} points={} lon=[{:.8},{:.8}] lat=[{:.8},{:.8}]",
                group, trace.name, n, lon_min, lon_max, lat_min, lat_max
            );
        }
    }
}

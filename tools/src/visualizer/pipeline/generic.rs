use anyhow::{Context, Result, bail};
use road_events::{
    HarshAccelConfig, HarshAccelDetector, HarshBrakeDetector, HarshCornerDetector,
    HarshCornerSample, HarshLongitudinalSample, HillConfig, HillDetector, HillKind, HillSample,
    ReverseConfig, ReverseDetector, ReverseSample, RoadRoughnessAnalyzer, RoadRoughnessEstimate,
    RoadRoughnessLevel, RoadRoughnessSample, SpeedBumpConfig, SpeedBumpDetector, SpeedBumpSample,
    TripEventKind, TripSample, TripStats, TripSummary,
};
use sensor_fusion::navigation::estimation::MeasurementKind;
use sensor_fusion::{NavigationMotion, SensorFusion};
use stack_algebra::covariance::projected_diagonal;
use stack_algebra::robotics::euler_zyx_left_jacobian;
#[cfg(test)]
use stack_algebra::robotics::euler_zyx_right_jacobian;
#[cfg(test)]
use stack_algebra::robotics::{Point3, Rotation, Vector3};
use stack_algebra::{Matrix, Vector};

use crate::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, GenericReferenceMotionSample,
    GenericReferencePositionSample, GenericReferenceRpySample, fusion_gnss_sample,
    fusion_imu_sample, parse_gnss_csv_text, parse_reference_motion_csv_text,
};
use crate::eval::gnss_ins::{as_q64, quat_angle_deg, quat_conj, quat_rotate};
use crate::eval::replay::{ReplayEvent, for_each_event};
use crate::visualizer::math::{ecef_to_ned, ecef_to_ned_matrix, lla_to_ecef, quat_rpy_deg};
use crate::visualizer::model::{
    HeadingSample, MapCursorSample, PlotData, RoadEventKind, RoadEventSample, RoadSegmentSample,
    StateContribution, StateCorrelation, Trace, TripEventCountsSample, TripSummarySample,
    UpdateInspectorSample, VisualizerMountMode, time_gap_limit_from_steps,
};
use crate::visualizer::pipeline::reference::{
    final_reference_mount_rpy, mount_series_from_legacy_samples, reference_mount_seed_q_cs,
    rpy_series_from_samples,
};
use crate::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};

pub use crate::visualizer::pipeline::reference::{
    legacy_reference_mount_rpy_to_q_cs, mount_rpy_to_q_cs, q_cs_to_legacy_reference_mount_rpy,
    q_cs_to_mount_rpy,
};

const NHC_DIAG_TYPES: [(usize, &str); 2] = [
    (
        MeasurementKind::RearAxleVelocity as usize,
        "Rear-axle velocity",
    ),
    (MeasurementKind::GyroTurn as usize, "Gyro turn"),
];
const STANDARD_GRAVITY_MPS2: f64 = 9.80665;
const ROAD_EVENT_MINI_PLOT_PAD_S: f64 = 5.0;
const ROAD_EVENT_MINI_PLOT_MAX_POINTS: usize = 180;
#[cfg(target_arch = "wasm32")]
const WEB_BUILD_MAX_POINTS_PER_TRACE: usize =
    crate::visualizer::replay_job::WEB_TRANSPORT_MAX_POINTS_PER_TRACE;

#[derive(Default)]
struct RoadEventMotionTraces {
    pitch_deg: Vec<[f64; 2]>,
    bump_pitch_hpf_deg: Vec<[f64; 2]>,
    bump_vertical_accel_mps2: Vec<[f64; 2]>,
    bump_vertical_accel_hpf_mps2: Vec<[f64; 2]>,
    bump_vertical_accel_noise_mps2: Vec<[f64; 2]>,
    forward_velocity_mps: Vec<[f64; 2]>,
    longitudinal_accel_raw_mps2: Vec<[f64; 2]>,
    longitudinal_accel_mps2: Vec<[f64; 2]>,
    yaw_rate_dps: Vec<[f64; 2]>,
    speed_mps: Vec<[f64; 2]>,
    lateral_accel_mps2: Vec<[f64; 2]>,
    roughness_rms_mps2: Vec<[f64; 2]>,
    roughness_vertical_bandpass_mps2: Vec<[f64; 2]>,
}

/// Display uncertainties derived from the 21-coordinate navigation covariance.
/// Euler marginals are separate projections, not additional filter states.
#[derive(Default)]
struct NavigationUncertaintyTraces {
    state_sigma: [Vec<[f64; 2]>; 21],
    car_euler_sigma: [Vec<[f64; 2]>; 3],
    mount_euler_sigma: [Vec<[f64; 2]>; 3],
}

struct VisualLongitudinalAccelEma {
    last_t_s: Option<f64>,
    last_forward_velocity_mps: f64,
    accel_ema_mps2: f64,
    initialized: bool,
    tau_s: f64,
    max_raw_accel_mps2: f64,
}

impl VisualLongitudinalAccelEma {
    fn new(cfg: HarshAccelConfig) -> Self {
        Self {
            last_t_s: None,
            last_forward_velocity_mps: 0.0,
            accel_ema_mps2: 0.0,
            initialized: false,
            tau_s: cfg.accel_tau_s as f64,
            max_raw_accel_mps2: cfg.max_raw_accel_mps2 as f64,
        }
    }

    fn update(&mut self, sample: HarshLongitudinalSample) -> Option<(f64, f64)> {
        let t_s = sample.t_s as f64;
        let velocity_mps = sample.forward_velocity_mps as f64;
        let Some(last_t_s) = self.last_t_s else {
            self.last_t_s = Some(t_s);
            self.last_forward_velocity_mps = velocity_mps;
            return None;
        };
        let dt = (t_s - last_t_s).clamp(0.0, 0.2);
        self.last_t_s = Some(t_s);
        if dt <= 1.0e-4 {
            self.last_forward_velocity_mps = velocity_mps;
            return None;
        }
        let raw_accel_mps2 = ((velocity_mps - self.last_forward_velocity_mps) / dt)
            .clamp(-self.max_raw_accel_mps2, self.max_raw_accel_mps2);
        self.last_forward_velocity_mps = velocity_mps;
        self.accel_ema_mps2 = if self.initialized {
            let alpha = dt / (self.tau_s.max(dt) + dt);
            (1.0 - alpha) * self.accel_ema_mps2 + alpha * raw_accel_mps2
        } else {
            self.initialized = true;
            raw_accel_mps2
        };
        Some((raw_accel_mps2, self.accel_ema_mps2))
    }
}

pub struct GenericReplayInput {
    pub imu: Vec<GenericImuSample>,
    pub gnss: Vec<GenericGnssSample>,
    pub reference_attitude: Vec<GenericReferenceRpySample>,
    pub reference_mount: Vec<GenericReferenceRpySample>,
    pub reference_position: Vec<GenericReferencePositionSample>,
    pub reference_motion: Vec<GenericReferenceMotionSample>,
}

#[derive(Clone, Copy, Debug)]
pub struct GenericReplayProgress {
    pub current_t_s: f64,
    pub final_t_s: f64,
    pub fraction: f64,
}

struct GenericProgressReporter<'a> {
    callback: Option<&'a mut dyn FnMut(GenericReplayProgress)>,
    start_t_s: f64,
    final_t_s: f64,
    last_fraction: f64,
}

impl<'a> GenericProgressReporter<'a> {
    fn new(
        replay: &GenericReplayInput,
        callback: Option<&'a mut dyn FnMut(GenericReplayProgress)>,
    ) -> Self {
        let (start_t_s, final_t_s) = replay_time_range(replay).unwrap_or((0.0, 1.0));
        Self {
            callback,
            start_t_s,
            final_t_s,
            last_fraction: -1.0,
        }
    }

    fn report_stage(&mut self, stage_start: f64, stage_span: f64, current_t_s: f64) {
        let Some(callback) = self.callback.as_deref_mut() else {
            return;
        };
        let denom = (self.final_t_s - self.start_t_s).abs().max(f64::EPSILON);
        let time_fraction = ((current_t_s - self.start_t_s) / denom).clamp(0.0, 1.0);
        let fraction = (stage_start + stage_span * time_fraction).clamp(0.0, 1.0);
        if fraction < 1.0 && fraction - self.last_fraction < 0.005 {
            return;
        }
        self.last_fraction = fraction;
        callback(GenericReplayProgress {
            current_t_s,
            final_t_s: self.final_t_s,
            fraction,
        });
    }

    fn complete(&mut self) {
        let Some(callback) = self.callback.as_deref_mut() else {
            return;
        };
        self.last_fraction = 1.0;
        callback(GenericReplayProgress {
            current_t_s: self.final_t_s,
            final_t_s: self.final_t_s,
            fraction: 1.0,
        });
    }
}

impl GenericReplayInput {
    pub fn new(imu: Vec<GenericImuSample>, gnss: Vec<GenericGnssSample>) -> Self {
        Self {
            imu,
            gnss,
            reference_attitude: Vec::new(),
            reference_mount: Vec::new(),
            reference_position: Vec::new(),
            reference_motion: Vec::new(),
        }
    }
}

struct GenericReplayRunContext<'a> {
    replay: &'a GenericReplayInput,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    reference_mount_seed_q_cs: Option<[f32; 4]>,
}

impl<'a> GenericReplayRunContext<'a> {
    fn new(
        replay: &'a GenericReplayInput,
        filter_cfg: FusionTuningConfig,
        mount_mode: VisualizerMountMode,
        gnss_outages: GnssOutageConfig,
    ) -> Self {
        Self {
            replay,
            filter_cfg,
            gnss_outages,
            reference_mount_seed_q_cs: reference_mount_seed_q_cs(replay, mount_mode),
        }
    }

    fn reference_mount_seed_q_cs(&self) -> Option<[f32; 4]> {
        self.reference_mount_seed_q_cs
    }
}

#[derive(Clone, Debug)]
struct ReplayOutputSampling {
    imu_stride: usize,
    // Original input indices and timestamps on either side of a missing interval.
    imu_gaps: Vec<(usize, [f64; 2])>,
}

impl ReplayOutputSampling {
    fn for_replay(replay: &GenericReplayInput) -> Self {
        #[cfg(target_arch = "wasm32")]
        let point_limit = WEB_BUILD_MAX_POINTS_PER_TRACE;
        #[cfg(not(target_arch = "wasm32"))]
        let point_limit = usize::MAX;
        Self::for_imu(&replay.imu, point_limit)
    }

    fn for_imu(imu: &[GenericImuSample], point_limit: usize) -> Self {
        let imu_stride = imu.len().div_ceil(point_limit.max(1)).max(1);
        let mut imu_gaps = Vec::new();
        if imu_stride > 1 {
            let limit =
                time_gap_limit_from_steps(imu.windows(2).map(|pair| pair[1].t_s - pair[0].t_s));
            if limit > 0.0 {
                imu_gaps.extend(imu.windows(2).enumerate().filter_map(|(index, pair)| {
                    let [before, after] = [pair[0].t_s, pair[1].t_s];
                    (before.is_finite() && after.is_finite() && after - before > limit)
                        .then_some((index + 1, [before, after]))
                }));
            }
        }
        Self {
            imu_stride,
            imu_gaps,
        }
    }

    fn keep_imu(&self, index: usize, total: usize) -> bool {
        self.imu_stride <= 1
            || index == 0
            || index + 1 == total
            || index.is_multiple_of(self.imu_stride)
            || self
                .imu_gaps
                .binary_search_by_key(&index, |gap| gap.0)
                .is_ok()
            || self
                .imu_gaps
                .binary_search_by_key(&(index + 1), |gap| gap.0)
                .is_ok()
    }

    fn preserve_imu_gaps(&self, data: &mut PlotData) {
        if self.imu_gaps.is_empty() {
            return;
        }
        // The filter still receives every input sample. Only the sampled render
        // product gains missing-data boundaries; independent reference/GNSS
        // channels must not inherit an IMU recording gap.
        for group in [
            &mut data.imu_raw_gyro,
            &mut data.imu_raw_accel,
            &mut data.vehicle_motion_gyro,
            &mut data.vehicle_motion_accel,
            &mut data.navigation_cmp_pos,
            &mut data.navigation_cmp_vel,
            &mut data.navigation_cmp_att,
            &mut data.navigation_bias_gyro,
            &mut data.navigation_bias_accel,
            &mut data.navigation_parameters,
            &mut data.navigation_cov_bias,
            &mut data.navigation_cov_nonbias,
            &mut data.navigation_mount_sigma,
            &mut data.navigation_misalignment,
        ] {
            for trace in group {
                if trace.points.is_empty()
                    || !(trace.name.starts_with("Navigation ")
                        || trace.name.starts_with("Raw IMU "))
                {
                    continue;
                }
                let points = std::mem::take(&mut trace.points);
                trace.points.reserve(points.len() + self.imu_gaps.len());
                let mut gaps = self.imu_gaps.iter().peekable();
                for point in points {
                    while let Some((_, [before, after])) = gaps.peek()
                        && *after <= point[0]
                    {
                        if trace.points.last().is_some_and(|previous| {
                            previous[0] <= *before && previous[1].is_finite()
                        }) {
                            trace.points.push([0.5 * before + 0.5 * after, f64::NAN]);
                        }
                        gaps.next();
                    }
                    trace.points.push(point);
                }
            }
        }
    }
}

fn replay_time_range(replay: &GenericReplayInput) -> Option<(f64, f64)> {
    let mut start = f64::INFINITY;
    let mut end = f64::NEG_INFINITY;
    for t_s in replay
        .imu
        .iter()
        .map(|sample| sample.t_s)
        .chain(replay.gnss.iter().map(|sample| sample.t_s))
    {
        if t_s.is_finite() {
            start = start.min(t_s);
            end = end.max(t_s);
        }
    }
    start.is_finite().then_some((start, end.max(start)))
}

pub fn parse_generic_replay_csvs(imu_csv: &str, gnss_csv: &str) -> Result<GenericReplayInput> {
    parse_generic_replay_csvs_with_refs(imu_csv, gnss_csv, None, None, None)
}

pub fn parse_generic_replay_csvs_with_refs(
    imu_csv: &str,
    gnss_csv: &str,
    reference_attitude_csv: Option<&str>,
    reference_mount_csv: Option<&str>,
    reference_position_csv: Option<&str>,
) -> Result<GenericReplayInput> {
    parse_generic_replay_csvs_with_optional_motion(
        imu_csv,
        gnss_csv,
        reference_attitude_csv,
        reference_mount_csv,
        reference_position_csv,
        None,
    )
}

pub fn parse_generic_replay_csvs_with_optional_motion(
    imu_csv: &str,
    gnss_csv: &str,
    reference_attitude_csv: Option<&str>,
    reference_mount_csv: Option<&str>,
    reference_position_csv: Option<&str>,
    reference_motion_csv: Option<&str>,
) -> Result<GenericReplayInput> {
    let mut imu = parse_imu_csv(imu_csv)?;
    let mut gnss = parse_gnss_csv(gnss_csv)?;
    let mut reference_attitude = reference_attitude_csv
        .map(parse_reference_rpy_csv)
        .transpose()?
        .unwrap_or_default();
    let mut reference_mount = reference_mount_csv
        .map(parse_reference_rpy_csv)
        .transpose()?
        .unwrap_or_default();
    let mut reference_position = reference_position_csv
        .map(parse_reference_position_csv)
        .transpose()?
        .unwrap_or_default();
    let mut reference_motion = reference_motion_csv
        .map(parse_reference_motion_csv)
        .transpose()?
        .unwrap_or_default();
    imu.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    gnss.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    reference_attitude.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    reference_mount.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    reference_position.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    reference_motion.sort_by(|a, b| {
        a.t_s
            .partial_cmp(&b.t_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if imu.is_empty() {
        bail!("imu.csv contained no samples");
    }
    if gnss.is_empty() {
        bail!("gnss.csv contained no samples");
    }
    Ok(GenericReplayInput {
        imu,
        gnss,
        reference_attitude,
        reference_mount,
        reference_position,
        reference_motion,
    })
}

pub fn build_generic_replay_plot_data(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
) -> Result<PlotData> {
    build_generic_replay_plot_data_impl(replay, mount_mode, filter_cfg, gnss_outages, None, None)
}

pub fn build_generic_replay_plot_data_with_navigation_mount_seed(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    navigation_mount_seed_q_cs: Option<[f32; 4]>,
) -> Result<PlotData> {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        None,
        navigation_mount_seed_q_cs,
    )
}

pub fn build_generic_replay_plot_data_with_progress(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: &mut dyn FnMut(GenericReplayProgress),
) -> Result<PlotData> {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        Some(progress),
        None,
    )
}

pub fn build_generic_replay_plot_data_with_progress_and_navigation_mount_seed(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: &mut dyn FnMut(GenericReplayProgress),
    navigation_mount_seed_q_cs: Option<[f32; 4]>,
) -> Result<PlotData> {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        Some(progress),
        navigation_mount_seed_q_cs,
    )
}

fn build_generic_replay_plot_data_impl(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: Option<&mut dyn FnMut(GenericReplayProgress)>,
    navigation_mount_seed_q_cs: Option<[f32; 4]>,
) -> Result<PlotData> {
    let mut progress = GenericProgressReporter::new(replay, progress);
    let ctx = GenericReplayRunContext::new(replay, filter_cfg, mount_mode, gnss_outages);
    // Historical reference CSV axes are converted by the reference adapter.
    // Every runtime mounting quaternion here already maps sensor to car FRD.
    let seed_q_cs = navigation_mount_seed_q_cs.or_else(|| ctx.reference_mount_seed_q_cs());
    let mut fusion = ctx.filter_cfg.create_filter(seed_q_cs)?;

    let ref_gnss = replay.gnss.first().copied();
    let ref_ecef = ref_gnss.map(|s| lla_to_ecef(s.lat_deg, s.lon_deg, s.height_m));
    let outage_windows = sample_outage_windows(&replay.gnss, ctx.gnss_outages);
    let output_sampling = ReplayOutputSampling::for_replay(replay);
    let imu_total = replay.imu.len();

    let mut raw_gyro_x = Vec::new();
    let mut raw_gyro_y = Vec::new();
    let mut raw_gyro_z = Vec::new();
    let mut raw_accel_x = Vec::new();
    let mut raw_accel_y = Vec::new();
    let mut raw_accel_z = Vec::new();
    let mut gnss_speed = Vec::new();
    let mut gnss_pos_n = Vec::new();
    let mut gnss_pos_e = Vec::new();
    let mut gnss_pos_d = Vec::new();
    let mut gnss_vel_n = Vec::new();
    let mut gnss_vel_e = Vec::new();
    let mut gnss_vel_d = Vec::new();
    let mut reference_vel_n = Vec::new();
    let mut reference_vel_e = Vec::new();
    let mut reference_vel_d = Vec::new();
    let mut gnss_map = Vec::new();
    let mut reference_position_map = Vec::new();
    let mut map_cursor = Vec::new();

    for sample in &replay.gnss {
        gnss_speed.push([
            sample.t_s,
            sample.vel_ned_mps[0].hypot(sample.vel_ned_mps[1]),
        ]);
        gnss_vel_n.push([sample.t_s, sample.vel_ned_mps[0]]);
        gnss_vel_e.push([sample.t_s, sample.vel_ned_mps[1]]);
        gnss_vel_d.push([sample.t_s, sample.vel_ned_mps[2]]);
        gnss_map.push([sample.lon_deg, sample.lat_deg]);
        map_cursor.push(MapCursorSample {
            trace_name: "GNSS-only path (lon,lat)".to_string(),
            t_s: sample.t_s,
            lon_deg: sample.lon_deg,
            lat_deg: sample.lat_deg,
            yaw_deg: heading_deg_from_sample(
                sample.independent_heading_rad.or(sample.course_rad),
                sample.vel_ned_mps,
            ),
        });
        if let (Some(ref_sample), Some(ref_ecef)) = (ref_gnss, ref_ecef) {
            let ecef = lla_to_ecef(sample.lat_deg, sample.lon_deg, sample.height_m);
            let ned = ecef_to_ned(ecef, ref_ecef, ref_sample.lat_deg, ref_sample.lon_deg);
            gnss_pos_n.push([sample.t_s, ned[0]]);
            gnss_pos_e.push([sample.t_s, ned[1]]);
            gnss_pos_d.push([sample.t_s, ned[2]]);
        }
    }
    for sample in &replay.reference_position {
        reference_vel_n.push([sample.t_s, sample.vel_ned_mps[0]]);
        reference_vel_e.push([sample.t_s, sample.vel_ned_mps[1]]);
        reference_vel_d.push([sample.t_s, sample.vel_ned_mps[2]]);
        reference_position_map.push([sample.lon_deg, sample.lat_deg]);
        map_cursor.push(MapCursorSample {
            trace_name: "Reference fused path (lon,lat)".to_string(),
            t_s: sample.t_s,
            lon_deg: sample.lon_deg,
            lat_deg: sample.lat_deg,
            yaw_deg: heading_deg_from_sample(sample.heading_rad, sample.vel_ned_mps),
        });
    }

    let mut navigation_pos_n = Vec::new();
    let mut navigation_pos_e = Vec::new();
    let mut navigation_pos_d = Vec::new();
    let mut navigation_vel_n = Vec::new();
    let mut navigation_vel_e = Vec::new();
    let mut navigation_vel_d = Vec::new();
    let mut navigation_roll = Vec::new();
    let mut navigation_pitch = Vec::new();
    let mut navigation_yaw = Vec::new();
    let mut navigation_mount_roll = Vec::new();
    let mut navigation_mount_pitch = Vec::new();
    let mut navigation_mount_yaw = Vec::new();
    let mut navigation_bgx = Vec::new();
    let mut navigation_bgy = Vec::new();
    let mut navigation_bgz = Vec::new();
    let mut navigation_bax = Vec::new();
    let mut navigation_bay = Vec::new();
    let mut navigation_baz = Vec::new();
    let mut navigation_parameters: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut navigation_motion_gyro: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut navigation_motion_accel: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut navigation_cov = NavigationUncertaintyTraces::default();
    let mut navigation_mount_dx: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut navigation_nhc_mount_dx: [Vec<[f64; 2]>; 6] = std::array::from_fn(|_| Vec::new());
    let mut navigation_nhc_innovation: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut navigation_nhc_nis: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut navigation_nhc_h_mount_norm: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut update_inspector = Vec::new();
    let mut navigation_map = Vec::new();
    let mut navigation_outage_map = Vec::new();
    let mut navigation_heading = Vec::new();
    let mut mount_ready_marker = Vec::new();
    let mut navigation_init_marker = Vec::new();
    let mut bump_detector = SpeedBumpDetector::new(SpeedBumpConfig::default());
    let mut roughness_analyzer = RoadRoughnessAnalyzer::default();
    let mut bump_pitch_hpf = Vec::new();
    let mut bump_pitch_noise = Vec::new();
    let mut bump_vertical_accel_hpf = Vec::new();
    let mut bump_vertical_accel_noise = Vec::new();
    let mut roughness_rms = Vec::new();
    let mut roughness_bandpass = Vec::new();
    let mut roughness_level = Vec::new();
    let mut road_events = Vec::new();
    let mut hill_detector = HillDetector::new(HillConfig::default());
    let mut reverse_detector = ReverseDetector::new(ReverseConfig::default());
    let harsh_behavior = filter_cfg.harsh_behavior_preset.configs();
    let mut harsh_accel_detector = HarshAccelDetector::new(harsh_behavior.accel);
    let mut harsh_brake_detector = HarshBrakeDetector::new(harsh_behavior.brake);
    let mut harsh_corner_detector = HarshCornerDetector::new(harsh_behavior.corner);
    let mut trip_stats = TripStats::default();
    let mut latest_gnss_height_m: Option<f32> = None;
    let mut visual_long_accel = VisualLongitudinalAccelEma::new(harsh_behavior.accel);
    let mut road_event_motion = RoadEventMotionTraces::default();
    let mut road_segments = Vec::new();
    let mut last_motion_epoch = None;

    for_each_event(&replay.imu, &replay.gnss, |event| {
        match event {
            ReplayEvent::Imu(index, sample) => {
                progress.report_stage(0.0, 0.95, sample.t_s);
                let update = fusion.process_imu(fusion_imu_sample(*sample));
                if let Some(error) = update.error {
                    bail!(
                        "navigation rejected IMU aperture ending at {:.9} s: {error:?}",
                        sample.t_s
                    );
                }
                let motion = ReplayMotion::snapshot(&fusion, &replay.imu);
                if let Some(motion) = motion.as_ref()
                    && last_motion_epoch != Some(motion.navigation.epoch_s)
                {
                    last_motion_epoch = Some(motion.navigation.epoch_s);
                    trip_stats.update_motion(trip_stats_sample(motion, latest_gnss_height_m));
                    let detector_sample = speed_bump_detector_sample(motion, &fusion, ref_gnss);
                    let (diag, event) = bump_detector.update(detector_sample);
                    bump_pitch_hpf.push([diag.t_s as f64, diag.pitch_hpf_deg as f64]);
                    bump_pitch_noise.push([diag.t_s as f64, diag.pitch_noise_deg as f64]);
                    bump_vertical_accel_hpf
                        .push([diag.t_s as f64, diag.vertical_accel_hpf_mps2 as f64]);
                    bump_vertical_accel_noise
                        .push([diag.t_s as f64, diag.vertical_accel_noise_mps2 as f64]);
                    road_event_motion
                        .pitch_deg
                        .push([detector_sample.t_s as f64, detector_sample.pitch_deg as f64]);
                    road_event_motion
                        .bump_pitch_hpf_deg
                        .push([detector_sample.t_s as f64, diag.pitch_hpf_deg as f64]);
                    road_event_motion.bump_vertical_accel_mps2.push([
                        detector_sample.t_s as f64,
                        detector_sample.vertical_accel_mps2 as f64,
                    ]);
                    road_event_motion.bump_vertical_accel_hpf_mps2.push([
                        detector_sample.t_s as f64,
                        diag.vertical_accel_hpf_mps2 as f64,
                    ]);
                    road_event_motion.bump_vertical_accel_noise_mps2.push([
                        detector_sample.t_s as f64,
                        diag.vertical_accel_noise_mps2 as f64,
                    ]);
                    if let Some(event) = event {
                        trip_stats.record_event(TripEventKind::SpeedBump);
                        if let Some([lat, lon, _]) = fusion.position_lla_f64() {
                            road_events.push(RoadEventSample {
                                kind: RoadEventKind::SpeedBump.as_str().to_string(),
                                t_s: event.t_s as f64,
                                lon_deg: lon,
                                lat_deg: lat,
                                confidence: event.confidence as f64,
                                speed_mps: detector_sample.speed_mps as f64,
                                trigger_window_start_t_s: 0.0,
                                trigger_window_end_t_s: 0.0,
                                trigger_traces: Vec::new(),
                            });
                        }
                    }
                    if let Some(update) =
                        roughness_analyzer.update_with_events(RoadRoughnessSample {
                            t_s: detector_sample.t_s,
                            speed_mps: detector_sample.speed_mps,
                            vertical_accel_mps2: detector_sample.vertical_accel_mps2,
                        })
                    {
                        let estimate = update.estimate;
                        roughness_rms
                            .push([estimate.t_s as f64, estimate.roughness_rms_mps2 as f64]);
                        road_event_motion
                            .roughness_rms_mps2
                            .push([estimate.t_s as f64, estimate.roughness_rms_mps2 as f64]);
                        roughness_bandpass.push([
                            estimate.t_s as f64,
                            estimate.vertical_accel_bandpass_mps2 as f64,
                        ]);
                        road_event_motion.roughness_vertical_bandpass_mps2.push([
                            estimate.t_s as f64,
                            estimate.vertical_accel_bandpass_mps2 as f64,
                        ]);
                        roughness_level
                            .push([estimate.t_s as f64, roughness_level_value(estimate.level)]);
                        if let Some(event) = update.completed_roughness_event {
                            trip_stats.record_event(TripEventKind::RoughRoad);
                            road_segments.push(rough_road_segment_sample(event));
                        }
                        if let Some(event) = update.shock_event {
                            trip_stats.record_event(TripEventKind::RoadShock);
                            road_segments.push(road_shock_segment_sample(event));
                        }
                    }
                    if let Some(event) = hill_detector.update(HillSample {
                        t_s: detector_sample.t_s,
                        speed_mps: detector_sample.speed_mps,
                        pitch_deg: detector_sample.pitch_deg,
                    }) {
                        trip_stats.record_event(match event.kind {
                            HillKind::Uphill => TripEventKind::Uphill,
                            HillKind::Downhill => TripEventKind::Downhill,
                        });
                        road_segments.push(road_segment_sample(event));
                    }
                    if let Some(event) = reverse_detector.update(reverse_detector_sample(motion)) {
                        trip_stats.record_event(TripEventKind::Reverse);
                        road_segments.push(reverse_segment_sample(event));
                    }
                    let longitudinal_sample = harsh_longitudinal_sample(motion);
                    road_event_motion.forward_velocity_mps.push([
                        longitudinal_sample.t_s as f64,
                        longitudinal_sample.forward_velocity_mps as f64,
                    ]);
                    if let Some((raw_accel_mps2, accel_mps2)) =
                        visual_long_accel.update(longitudinal_sample)
                    {
                        road_event_motion
                            .longitudinal_accel_raw_mps2
                            .push([longitudinal_sample.t_s as f64, raw_accel_mps2]);
                        road_event_motion
                            .longitudinal_accel_mps2
                            .push([longitudinal_sample.t_s as f64, accel_mps2]);
                    }
                    if let Some(event) = harsh_accel_detector.update(longitudinal_sample) {
                        trip_stats.record_event(TripEventKind::HarshAcceleration);
                        road_segments.push(harsh_longitudinal_segment_sample(
                            RoadEventKind::HarshAcceleration,
                            event,
                        ));
                    }
                    if let Some(event) = harsh_brake_detector.update(longitudinal_sample) {
                        trip_stats.record_event(TripEventKind::HarshBraking);
                        road_segments.push(harsh_longitudinal_segment_sample(
                            RoadEventKind::HarshBraking,
                            event,
                        ));
                    }
                    let (corner_sample, yaw_rate_radps) = harsh_corner_sample(motion);
                    road_event_motion
                        .speed_mps
                        .push([corner_sample.t_s as f64, corner_sample.speed_mps as f64]);
                    road_event_motion.yaw_rate_dps.push([
                        corner_sample.t_s as f64,
                        (yaw_rate_radps as f64).to_degrees(),
                    ]);
                    road_event_motion.lateral_accel_mps2.push([
                        corner_sample.t_s as f64,
                        corner_sample.lateral_accel_mps2.abs() as f64,
                    ]);
                    if let Some(event) = harsh_corner_detector.update(corner_sample) {
                        trip_stats.record_event(TripEventKind::HarshCornering);
                        road_segments.push(harsh_corner_segment_sample(event));
                    }
                }
                if !output_sampling.keep_imu(index, imu_total) {
                    return Ok::<(), anyhow::Error>(());
                }
                raw_gyro_x.push([sample.t_s, sample.gyro_radps[0].to_degrees()]);
                raw_gyro_y.push([sample.t_s, sample.gyro_radps[1].to_degrees()]);
                raw_gyro_z.push([sample.t_s, sample.gyro_radps[2].to_degrees()]);
                raw_accel_x.push([sample.t_s, sample.accel_mps2[0]]);
                raw_accel_y.push([sample.t_s, sample.accel_mps2[1]]);
                raw_accel_z.push([sample.t_s, sample.accel_mps2[2]]);
                if let Some(motion) = motion.as_ref() {
                    append_navigation_motion_sample(
                        motion,
                        &mut navigation_motion_gyro,
                        &mut navigation_motion_accel,
                    );
                    append_navigation_sample(
                        motion,
                        &fusion,
                        ref_gnss,
                        ref_ecef,
                        &mut navigation_pos_n,
                        &mut navigation_pos_e,
                        &mut navigation_pos_d,
                        &mut navigation_vel_n,
                        &mut navigation_vel_e,
                        &mut navigation_vel_d,
                        &mut navigation_roll,
                        &mut navigation_pitch,
                        &mut navigation_yaw,
                        &mut navigation_mount_roll,
                        &mut navigation_mount_pitch,
                        &mut navigation_mount_yaw,
                        &mut navigation_bgx,
                        &mut navigation_bgy,
                        &mut navigation_bgz,
                        &mut navigation_bax,
                        &mut navigation_bay,
                        &mut navigation_baz,
                        &mut navigation_parameters,
                        &mut navigation_cov,
                        &mut navigation_mount_dx,
                        &mut navigation_nhc_mount_dx,
                        &mut navigation_nhc_innovation,
                        &mut navigation_nhc_nis,
                        &mut navigation_nhc_h_mount_norm,
                        &mut update_inspector,
                        &mut navigation_map,
                        &mut navigation_outage_map,
                        &mut navigation_heading,
                        &mut map_cursor,
                        in_outage(sample.t_s, &outage_windows),
                    );
                }
            }
            ReplayEvent::Gnss(_, sample) => {
                progress.report_stage(0.0, 0.95, sample.t_s);
                if !in_outage(sample.t_s, &outage_windows) {
                    latest_gnss_height_m = gnss_height_from_fixed_ned(sample, ref_gnss, ref_ecef);
                    let update = fusion.process_gnss(fusion_gnss_sample(*sample));
                    if let Some(error) = update.error {
                        bail!(
                            "navigation rejected GNSS fix at {:.9} s: {error:?}",
                            sample.t_s
                        );
                    }
                    if update.mount_ready_changed && update.mount_ready {
                        mount_ready_marker.push([sample.t_s, 0.0]);
                    }
                    if update.navigation_started && update.navigation_usable {
                        navigation_init_marker.push([sample.t_s, 0.0]);
                    }
                }
            }
        }
        Ok::<(), anyhow::Error>(())
    })?;

    // EOF closes the acquisition stream, so an initialized filter can process
    // its remaining physical apertures without waiting for packet latency.
    // Startup history cannot be propagated without a prior; keep its raw and
    // reference traces available and report the actual initialization outcome.
    if fusion.navigation().is_some() {
        let final_update = fusion.end_trip();
        if let Some(error) = final_update.error {
            bail!("navigation could not finish the buffered acquisition stream: {error:?}");
        }
    }
    let final_motion = ReplayMotion::snapshot(&fusion, &replay.imu);
    let navigation_initialized = final_motion.is_some();
    let navigation_health = fusion.health();
    if let Some(motion) = final_motion.as_ref() {
        let epoch = motion.navigation.epoch_s;
        if navigation_pos_n
            .last()
            .is_none_or(|point| point[0] != epoch)
        {
            append_navigation_motion_sample(
                motion,
                &mut navigation_motion_gyro,
                &mut navigation_motion_accel,
            );
        }
        append_navigation_sample(
            motion,
            &fusion,
            ref_gnss,
            ref_ecef,
            &mut navigation_pos_n,
            &mut navigation_pos_e,
            &mut navigation_pos_d,
            &mut navigation_vel_n,
            &mut navigation_vel_e,
            &mut navigation_vel_d,
            &mut navigation_roll,
            &mut navigation_pitch,
            &mut navigation_yaw,
            &mut navigation_mount_roll,
            &mut navigation_mount_pitch,
            &mut navigation_mount_yaw,
            &mut navigation_bgx,
            &mut navigation_bgy,
            &mut navigation_bgz,
            &mut navigation_bax,
            &mut navigation_bay,
            &mut navigation_baz,
            &mut navigation_parameters,
            &mut navigation_cov,
            &mut navigation_mount_dx,
            &mut navigation_nhc_mount_dx,
            &mut navigation_nhc_innovation,
            &mut navigation_nhc_nis,
            &mut navigation_nhc_h_mount_norm,
            &mut update_inspector,
            &mut navigation_map,
            &mut navigation_outage_map,
            &mut navigation_heading,
            &mut map_cursor,
            in_outage(epoch, &outage_windows),
        );
    }

    if let Some(event) = hill_detector.finish() {
        trip_stats.record_event(match event.kind {
            HillKind::Uphill => TripEventKind::Uphill,
            HillKind::Downhill => TripEventKind::Downhill,
        });
        road_segments.push(road_segment_sample(event));
    }
    if let Some(event) = reverse_detector.finish() {
        trip_stats.record_event(TripEventKind::Reverse);
        road_segments.push(reverse_segment_sample(event));
    }
    if let Some(event) = roughness_analyzer.finish() {
        trip_stats.record_event(TripEventKind::RoughRoad);
        road_segments.push(rough_road_segment_sample(event));
    }
    if let Some(event) = harsh_accel_detector.finish() {
        trip_stats.record_event(TripEventKind::HarshAcceleration);
        road_segments.push(harsh_longitudinal_segment_sample(
            RoadEventKind::HarshAcceleration,
            event,
        ));
    }
    if let Some(event) = harsh_brake_detector.finish() {
        trip_stats.record_event(TripEventKind::HarshBraking);
        road_segments.push(harsh_longitudinal_segment_sample(
            RoadEventKind::HarshBraking,
            event,
        ));
    }
    if let Some(event) = harsh_corner_detector.finish() {
        trip_stats.record_event(TripEventKind::HarshCornering);
        road_segments.push(harsh_corner_segment_sample(event));
    }
    attach_road_event_trigger_traces(&mut road_events, &road_event_motion);
    attach_road_segment_trigger_traces(&mut road_segments, &road_event_motion);

    let mut data = PlotData {
        navigation_initialized,
        navigation_degraded: navigation_health.degraded,
        navigation_health_reason_mask: navigation_health.reason_mask,
        speed: vec![Trace {
            name: "GNSS speed [m/s]".to_string(),
            points: gnss_speed,
        }],
        imu_raw_gyro: vec![
            Trace {
                name: "Raw IMU gyro X [deg/s]".to_string(),
                points: raw_gyro_x.clone(),
            },
            Trace {
                name: "Raw IMU gyro Y [deg/s]".to_string(),
                points: raw_gyro_y.clone(),
            },
            Trace {
                name: "Raw IMU gyro Z [deg/s]".to_string(),
                points: raw_gyro_z.clone(),
            },
        ],
        imu_raw_accel: vec![
            Trace {
                name: "Raw IMU accel X [m/s^2]".to_string(),
                points: raw_accel_x.clone(),
            },
            Trace {
                name: "Raw IMU accel Y [m/s^2]".to_string(),
                points: raw_accel_y.clone(),
            },
            Trace {
                name: "Raw IMU accel Z [m/s^2]".to_string(),
                points: raw_accel_z.clone(),
            },
        ],
        navigation_cmp_pos: vec![
            Trace {
                name: "GNSS posN [m]".to_string(),
                points: gnss_pos_n,
            },
            Trace {
                name: "Navigation posN [m]".to_string(),
                points: navigation_pos_n,
            },
            Trace {
                name: "GNSS posE [m]".to_string(),
                points: gnss_pos_e,
            },
            Trace {
                name: "Navigation posE [m]".to_string(),
                points: navigation_pos_e,
            },
            Trace {
                name: "GNSS posD [m]".to_string(),
                points: gnss_pos_d,
            },
            Trace {
                name: "Navigation posD [m]".to_string(),
                points: navigation_pos_d,
            },
        ],
        navigation_cmp_vel: vec![
            Trace {
                name: "GNSS velN [m/s]".to_string(),
                points: gnss_vel_n,
            },
            Trace {
                name: "Reference velN [m/s]".to_string(),
                points: reference_vel_n.clone(),
            },
            Trace {
                name: "Navigation velN [m/s]".to_string(),
                points: navigation_vel_n,
            },
            Trace {
                name: "GNSS velE [m/s]".to_string(),
                points: gnss_vel_e,
            },
            Trace {
                name: "Reference velE [m/s]".to_string(),
                points: reference_vel_e.clone(),
            },
            Trace {
                name: "Navigation velE [m/s]".to_string(),
                points: navigation_vel_e,
            },
            Trace {
                name: "GNSS velD [m/s]".to_string(),
                points: gnss_vel_d,
            },
            Trace {
                name: "Reference velD [m/s]".to_string(),
                points: reference_vel_d.clone(),
            },
            Trace {
                name: "Navigation velD [m/s]".to_string(),
                points: navigation_vel_d,
            },
        ],
        navigation_cmp_att: vec![
            Trace {
                name: "Navigation roll [deg]".to_string(),
                points: navigation_roll,
            },
            Trace {
                name: "Navigation pitch [deg]".to_string(),
                points: navigation_pitch,
            },
            Trace {
                name: "Navigation yaw [deg]".to_string(),
                points: navigation_yaw,
            },
            Trace {
                name: "mount ready".to_string(),
                points: mount_ready_marker,
            },
            Trace {
                name: "navigation initialized".to_string(),
                points: navigation_init_marker,
            },
        ],
        vehicle_motion_gyro: axis_traces_deg_per_s(
            "Navigation angular velocity",
            navigation_motion_gyro,
        ),
        vehicle_motion_accel: axis_traces_mps2(
            "Navigation linear acceleration",
            navigation_motion_accel,
        ),
        navigation_bias_gyro: vec![
            Trace {
                name: "Navigation gyro correction X [deg/s]".to_string(),
                points: navigation_bgx,
            },
            Trace {
                name: "Navigation gyro correction Y [deg/s]".to_string(),
                points: navigation_bgy,
            },
            Trace {
                name: "Navigation gyro correction Z [deg/s]".to_string(),
                points: navigation_bgz,
            },
        ],
        navigation_bias_accel: vec![
            Trace {
                name: "Navigation accelerometer correction X [m/s^2]".to_string(),
                points: navigation_bax,
            },
            Trace {
                name: "Navigation accelerometer correction Y [m/s^2]".to_string(),
                points: navigation_bay,
            },
            Trace {
                name: "Navigation accelerometer correction Z [m/s^2]".to_string(),
                points: navigation_baz,
            },
        ],
        navigation_parameters: [
            "Navigation GNSS/IMU delay [s]",
            "Navigation antenna height [m]",
            "Navigation rear-axle distance [m]",
        ]
        .into_iter()
        .zip(navigation_parameters)
        .map(|(name, points)| Trace {
            name: name.to_string(),
            points,
        })
        .collect(),
        navigation_meas_gyro: vec![
            Trace {
                name: "Navigation raw IMU gyro X [deg/s]".to_string(),
                points: raw_gyro_x.clone(),
            },
            Trace {
                name: "Navigation raw IMU gyro Y [deg/s]".to_string(),
                points: raw_gyro_y.clone(),
            },
            Trace {
                name: "Navigation raw IMU gyro Z [deg/s]".to_string(),
                points: raw_gyro_z.clone(),
            },
        ],
        navigation_meas_accel: vec![
            Trace {
                name: "Navigation raw IMU accel X [m/s^2]".to_string(),
                points: raw_accel_x.clone(),
            },
            Trace {
                name: "Navigation raw IMU accel Y [m/s^2]".to_string(),
                points: raw_accel_y.clone(),
            },
            Trace {
                name: "Navigation raw IMU accel Z [m/s^2]".to_string(),
                points: raw_accel_z.clone(),
            },
        ],
        navigation_cov_bias: vec![
            Trace {
                name: "Navigation accelerometer correction sigma X [m/s^2]".to_string(),
                points: navigation_cov.state_sigma[9].clone(),
            },
            Trace {
                name: "Navigation accelerometer correction sigma Y [m/s^2]".to_string(),
                points: navigation_cov.state_sigma[10].clone(),
            },
            Trace {
                name: "Navigation accelerometer correction sigma Z [m/s^2]".to_string(),
                points: navigation_cov.state_sigma[11].clone(),
            },
            Trace {
                name: "Navigation gyro correction sigma X [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[12]),
            },
            Trace {
                name: "Navigation gyro correction sigma Y [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[13]),
            },
            Trace {
                name: "Navigation gyro correction sigma Z [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[14]),
            },
        ],
        navigation_cov_nonbias: navigation_nonbias_sigma_traces(&navigation_cov),
        navigation_mount_sigma: vec![
            Trace {
                name: "Navigation mount psi_c X sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[15]),
            },
            Trace {
                name: "Navigation mount psi_c Y sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[16]),
            },
            Trace {
                name: "Navigation mount psi_c Z sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.state_sigma[17]),
            },
            Trace {
                name: "Navigation mount roll sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.mount_euler_sigma[0]),
            },
            Trace {
                name: "Navigation mount pitch sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.mount_euler_sigma[1]),
            },
            Trace {
                name: "Navigation mount yaw sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&navigation_cov.mount_euler_sigma[2]),
            },
        ],
        navigation_mount_dx: ["X", "Y", "Z"]
            .into_iter()
            .zip(navigation_mount_dx)
            .map(|(axis, points)| Trace {
                name: format!("Navigation mount psi_c {axis} correction [deg/update]"),
                points,
            })
            .collect(),
        navigation_nhc_mount_dx: navigation_nhc_mount_dx_traces(&navigation_nhc_mount_dx),
        navigation_nhc_innovation: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("Navigation {label} innovation [m/s]"),
                points: navigation_nhc_innovation[i].clone(),
            })
            .collect(),
        navigation_nhc_nis: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("Navigation {label} NIS"),
                points: navigation_nhc_nis[i].clone(),
            })
            .collect(),
        navigation_nhc_h_mount_norm: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("Navigation {label} mount H norm"),
                points: navigation_nhc_h_mount_norm[i].clone(),
            })
            .collect(),
        navigation_misalignment: vec![
            Trace {
                name: "Navigation mount roll [deg]".to_string(),
                points: navigation_mount_roll,
            },
            Trace {
                name: "Navigation mount pitch [deg]".to_string(),
                points: navigation_mount_pitch,
            },
            Trace {
                name: "Navigation mount yaw [deg]".to_string(),
                points: navigation_mount_yaw,
            },
        ],
        navigation_map: vec![
            Trace {
                name: "GNSS-only path (lon,lat)".to_string(),
                points: gnss_map,
            },
            Trace {
                name: "Reference fused path (lon,lat)".to_string(),
                points: reference_position_map,
            },
            Trace {
                name: "Navigation path (lon,lat)".to_string(),
                points: navigation_map,
            },
            Trace {
                name: "Navigation path during GNSS outage (lon,lat)".to_string(),
                points: navigation_outage_map,
            },
        ],
        road_events,
        road_segments,
        trip_summary: trip_summary_sample(trip_stats.summary(), roughness_analyzer.estimate()),
        map_cursor,
        navigation_map_heading: navigation_heading,
        update_inspector,
        ..PlotData::default()
    };
    populate_navigation_bump_pitch_speed(&mut data);
    populate_navigation_bump_diagnostics(
        &mut data,
        bump_pitch_hpf,
        bump_pitch_noise,
        bump_vertical_accel_hpf,
        bump_vertical_accel_noise,
    );
    populate_navigation_road_roughness(
        &mut data,
        roughness_rms,
        roughness_bandpass,
        roughness_level,
    );
    populate_navigation_road_event_motion(&mut data, road_event_motion);
    add_auxiliary_generic_traces_impl(&mut data, &ctx, None, None, &mut progress);
    output_sampling.preserve_imu_gaps(&mut data);
    progress.complete();
    Ok(data)
}

pub fn add_auxiliary_generic_traces(
    data: &mut PlotData,
    replay: &GenericReplayInput,
    filter_cfg: FusionTuningConfig,
    mount_mode: VisualizerMountMode,
    reference_mount_rpy_deg: Option<[f64; 3]>,
    reference_attitude_rpy: Option<[Vec<[f64; 2]>; 3]>,
) {
    let mut progress = GenericProgressReporter::new(replay, None);
    let ctx =
        GenericReplayRunContext::new(replay, filter_cfg, mount_mode, GnssOutageConfig::default());
    add_auxiliary_generic_traces_impl(
        data,
        &ctx,
        reference_mount_rpy_deg,
        reference_attitude_rpy,
        &mut progress,
    );
}

fn add_auxiliary_generic_traces_impl(
    data: &mut PlotData,
    ctx: &GenericReplayRunContext<'_>,
    reference_mount_rpy_deg: Option<[f64; 3]>,
    reference_attitude_rpy: Option<[Vec<[f64; 2]>; 3]>,
    _progress: &mut GenericProgressReporter<'_>,
) {
    let replay = ctx.replay;
    let reference_mount_series = mount_series_from_legacy_samples(&replay.reference_mount);
    let reference_mount_final_rpy_deg =
        reference_mount_rpy_deg.or_else(|| final_reference_mount_rpy(&replay.reference_mount));
    let reference_attitude_series =
        reference_attitude_rpy.or_else(|| rpy_series_from_samples(&replay.reference_attitude));
    populate_navigation_bump_pitch_speed(data);
    append_reference_motion_traces(data, &replay.reference_motion);
    if let Some(truth) = reference_attitude_series {
        let traces = [
            Trace {
                name: "Reference roll [deg]".to_string(),
                points: truth[0].clone(),
            },
            Trace {
                name: "Reference pitch [deg]".to_string(),
                points: truth[1].clone(),
            },
            Trace {
                name: "Reference yaw [deg]".to_string(),
                points: truth[2].clone(),
            },
        ];
        data.navigation_cmp_att.extend(traces);
    }
    if let Some(reference) = reference_mount_series {
        push_mount_quaternion_error_trace(
            &mut data.navigation_misalignment,
            "Navigation",
            "Navigation mount",
            reference_mount_final_rpy_deg,
        );
        let traces = [
            Trace {
                name: "Reference mount roll [deg]".to_string(),
                points: reference[0].clone(),
            },
            Trace {
                name: "Reference mount pitch [deg]".to_string(),
                points: reference[1].clone(),
            },
            Trace {
                name: "Reference mount yaw [deg]".to_string(),
                points: reference[2].clone(),
            },
        ];
        data.navigation_misalignment.extend(traces);
    }
}

fn push_mount_quaternion_error_trace(
    traces: &mut Vec<Trace>,
    system_label: &str,
    trace_prefix: &str,
    reference_mount_final_rpy_deg: Option<[f64; 3]>,
) {
    if traces
        .iter()
        .any(|trace| trace.name == format!("{system_label} mount quaternion error [deg]"))
    {
        return;
    }
    let Some(roll) = trace_by_name(traces, &format!("{trace_prefix} roll [deg]")) else {
        return;
    };
    let Some(pitch) = trace_by_name(traces, &format!("{trace_prefix} pitch [deg]")) else {
        return;
    };
    let Some(yaw) = trace_by_name(traces, &format!("{trace_prefix} yaw [deg]")) else {
        return;
    };
    let Some(reference) = reference_mount_final_rpy_deg else {
        return;
    };
    let points = roll
        .points
        .iter()
        .filter_map(|sample| {
            let t_s = sample[0];
            let pitch_deg = sample_trace_at(pitch, t_s)?;
            let yaw_deg = sample_trace_at(yaw, t_s)?;
            let q_est = mount_rpy_to_q_cs([sample[1], pitch_deg, yaw_deg]);
            let q_ref = legacy_reference_mount_rpy_to_q_cs(reference);
            Some([t_s, quat_angle_deg(q_est, q_ref)])
        })
        .collect::<Vec<_>>();
    if !points.is_empty() {
        traces.push(Trace {
            name: format!("{system_label} mount quaternion error [deg]"),
            points,
        });
    }
}

fn trace_by_name<'a>(traces: &'a [Trace], name: &str) -> Option<&'a Trace> {
    traces.iter().find(|trace| trace.name == name)
}

fn sample_trace_at(trace: &Trace, t_s: f64) -> Option<f64> {
    let idx = trace.points.partition_point(|point| point[0] < t_s);
    let point = match (idx.checked_sub(1), trace.points.get(idx)) {
        (Some(prev_idx), Some(next)) => {
            let prev = trace.points[prev_idx];
            if (t_s - prev[0]).abs() <= (next[0] - t_s).abs() {
                prev
            } else {
                *next
            }
        }
        (Some(prev_idx), None) => trace.points[prev_idx],
        (None, Some(next)) => *next,
        (None, None) => return None,
    };
    point[1].is_finite().then_some(point[1])
}

fn populate_navigation_bump_pitch_speed(data: &mut PlotData) {
    if !data.navigation_bump_pitch_speed.is_empty() {
        return;
    }
    let pitch = data
        .navigation_cmp_att
        .iter()
        .find(|t| t.name.to_ascii_lowercase().contains("pitch"))
        .map(|t| t.points.clone())
        .unwrap_or_default();
    let speed = data
        .speed
        .first()
        .map(|t| t.points.clone())
        .unwrap_or_default();
    data.navigation_bump_pitch_speed = vec![
        Trace {
            name: "Navigation pitch [deg]".to_string(),
            points: pitch,
        },
        Trace {
            name: "Navigation vehicle speed [m/s]".to_string(),
            points: speed,
        },
    ];
}

fn populate_navigation_bump_diagnostics(
    data: &mut PlotData,
    pitch_hpf: Vec<[f64; 2]>,
    pitch_noise: Vec<[f64; 2]>,
    vertical_accel_hpf: Vec<[f64; 2]>,
    vertical_accel_noise: Vec<[f64; 2]>,
) {
    data.navigation_bump_diag = vec![
        Trace {
            name: "Speed bump pitch HPF [deg]".to_string(),
            points: pitch_hpf,
        },
        Trace {
            name: "Speed bump pitch noise floor [deg]".to_string(),
            points: pitch_noise,
        },
        Trace {
            name: "Speed bump vertical accel HPF [m/s^2]".to_string(),
            points: vertical_accel_hpf,
        },
        Trace {
            name: "Speed bump vertical accel noise floor [m/s^2]".to_string(),
            points: vertical_accel_noise,
        },
    ];
}

fn populate_navigation_road_roughness(
    data: &mut PlotData,
    rms: Vec<[f64; 2]>,
    bandpass: Vec<[f64; 2]>,
    level: Vec<[f64; 2]>,
) {
    data.navigation_road_roughness = vec![
        Trace {
            name: "Road roughness RMS [m/s^2]".to_string(),
            points: rms,
        },
        Trace {
            name: "Road roughness vertical accel bandpass [m/s^2]".to_string(),
            points: bandpass,
        },
        Trace {
            name: "Road roughness level".to_string(),
            points: level,
        },
    ];
}

fn populate_navigation_road_event_motion(data: &mut PlotData, motion: RoadEventMotionTraces) {
    data.navigation_road_event_motion = vec![
        Trace {
            name: "Event vehicle pitch [deg]".to_string(),
            points: motion.pitch_deg,
        },
        Trace {
            name: "Event forward velocity [m/s]".to_string(),
            points: motion.forward_velocity_mps,
        },
        Trace {
            name: "Event speed [m/s]".to_string(),
            points: motion.speed_mps,
        },
        Trace {
            name: "Event longitudinal accel raw [m/s^2]".to_string(),
            points: motion.longitudinal_accel_raw_mps2,
        },
        Trace {
            name: "Event longitudinal accel EMA [m/s^2]".to_string(),
            points: motion.longitudinal_accel_mps2,
        },
        Trace {
            name: "Event yaw rate [deg/s]".to_string(),
            points: motion.yaw_rate_dps,
        },
        Trace {
            name: "Event lateral accel [m/s^2]".to_string(),
            points: motion.lateral_accel_mps2,
        },
        Trace {
            name: "Event roughness RMS [m/s^2]".to_string(),
            points: motion.roughness_rms_mps2,
        },
        Trace {
            name: "Event vertical bandpass [m/s^2]".to_string(),
            points: motion.roughness_vertical_bandpass_mps2,
        },
    ];
}

fn navigation_nhc_mount_dx_traces(points: &[Vec<[f64; 2]>; 6]) -> Vec<Trace> {
    let mut traces = Vec::with_capacity(6);
    for (diag_i, (_, label)) in NHC_DIAG_TYPES.iter().copied().enumerate() {
        for (axis_i, axis) in ["roll", "pitch", "yaw"].into_iter().enumerate() {
            traces.push(Trace {
                name: format!("Navigation {label} mount {axis} correction [deg/update]"),
                points: points[diag_i * 3 + axis_i].clone(),
            });
        }
    }
    traces
}

fn append_reference_motion_traces(data: &mut PlotData, samples: &[GenericReferenceMotionSample]) {
    if samples.is_empty() {
        return;
    }
    let mut gyro: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut accel: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    for sample in samples {
        push_motion_triplet(
            sample.t_s,
            sample.gyro_car_radps.map(f64::to_degrees),
            &mut gyro,
        );
        push_motion_triplet(sample.t_s, sample.accel_car_mps2, &mut accel);
    }
    let mut gyro_traces = axis_traces_deg_per_s("Reference angular velocity", gyro);
    gyro_traces.extend(std::mem::take(&mut data.vehicle_motion_gyro));
    data.vehicle_motion_gyro = gyro_traces;

    let mut accel_traces = axis_traces_mps2("Reference linear acceleration", accel);
    accel_traces.extend(std::mem::take(&mut data.vehicle_motion_accel));
    data.vehicle_motion_accel = accel_traces;
}

/// One nominal output for this committed epoch. Road detectors retain the full
/// IMU cadence; covariance is requested separately only for retained plot samples.
struct ReplayMotion {
    navigation: NavigationMotion,
    source_t_s: f64,
    car: CarMotion,
    velocity_car: [f64; 3],
    horizontal_speed_car_mps: f32,
}

impl ReplayMotion {
    fn snapshot(fusion: &SensorFusion, imu: &[GenericImuSample]) -> Option<Self> {
        let navigation = fusion.motion()?;
        let source_index = imu
            .partition_point(|raw| raw.t_s < navigation.epoch_s)
            .min(imu.len().saturating_sub(1));
        let source = imu.get(source_index)?;
        let car = navigation_car_motion(source, &navigation);
        let velocity_car = navigation_vehicle_velocity(&navigation);
        let horizontal_speed_car_mps = velocity_car[0].hypot(velocity_car[1]) as f32;
        Some(Self {
            navigation,
            source_t_s: source.t_s,
            car,
            velocity_car,
            horizontal_speed_car_mps,
        })
    }
}

fn append_navigation_motion_sample(
    motion: &ReplayMotion,
    gyro: &mut [Vec<[f64; 2]>; 3],
    accel: &mut [Vec<[f64; 2]>; 3],
) {
    let t_s = motion.navigation.epoch_s;
    push_motion_triplet(
        t_s,
        motion.car.angular_rate_radps.map(f64::to_degrees),
        gyro,
    );
    push_motion_triplet(t_s, motion.car.linear_acceleration_mps2, accel);
}

/// Corrected sensor observations expressed in car forward/right/down coordinates.
/// Specific force is passenger side-load; linear acceleration includes gravity.
struct CarMotion {
    angular_rate_radps: [f64; 3],
    specific_force_mps2: [f64; 3],
    linear_acceleration_mps2: [f64; 3],
}

fn navigation_car_motion(sample: &GenericImuSample, navigation: &NavigationMotion) -> CarMotion {
    let q_cs = as_q64(navigation.mount_q_cs.quaternion().into_array());
    let gyro_sensor =
        core::array::from_fn(|i| sample.gyro_radps[i] + f64::from(navigation.gyro_correction[i]));
    let force_sensor = core::array::from_fn(|i| {
        sample.accel_mps2[i] + f64::from(navigation.accelerometer_correction[i])
    });
    let specific_force_mps2 = quat_rotate(q_cs, force_sensor);
    CarMotion {
        angular_rate_radps: quat_rotate(q_cs, gyro_sensor),
        specific_force_mps2,
        linear_acceleration_mps2: gravity_compensate_vehicle_accel(
            as_q64(navigation.q_nc.quaternion().into_array()),
            specific_force_mps2,
        ),
    }
}

fn speed_bump_detector_sample(
    motion: &ReplayMotion,
    fusion: &SensorFusion,
    ref_gnss: Option<GenericGnssSample>,
) -> SpeedBumpSample {
    let display_vel = navigation_display_velocity_ned(fusion, &motion.navigation, ref_gnss);
    let q_vehicle = navigation_vehicle_attitude_q(&motion.navigation);
    let (_, pitch_deg, _) = quat_rpy_deg(
        q_vehicle[0] as f32,
        q_vehicle[1] as f32,
        q_vehicle[2] as f32,
        q_vehicle[3] as f32,
    );
    SpeedBumpSample {
        t_s: motion.source_t_s as f32,
        speed_mps: display_vel[0].hypot(display_vel[1]) as f32,
        pitch_deg: pitch_deg as f32,
        vertical_accel_mps2: motion.car.linear_acceleration_mps2[2] as f32,
    }
}

fn trip_stats_sample(motion: &ReplayMotion, gnss_height_m: Option<f32>) -> TripSample {
    TripSample {
        t_s: motion.source_t_s as f32,
        speed_mps: motion.horizontal_speed_car_mps,
        forward_velocity_mps: motion.velocity_car[0] as f32,
        height_m: gnss_height_m,
        height_frame_id: 0,
        longitudinal_accel_mps2: motion.car.linear_acceleration_mps2[0] as f32,
        lateral_accel_mps2: motion.car.specific_force_mps2[1] as f32,
    }
}

fn gnss_height_from_fixed_ned(
    sample: &GenericGnssSample,
    ref_gnss: Option<GenericGnssSample>,
    ref_ecef: Option<[f64; 3]>,
) -> Option<f32> {
    let (Some(ref_sample), Some(ref_ecef)) = (ref_gnss, ref_ecef) else {
        return None;
    };
    let ecef = lla_to_ecef(sample.lat_deg, sample.lon_deg, sample.height_m);
    let ned = ecef_to_ned(ecef, ref_ecef, ref_sample.lat_deg, ref_sample.lon_deg);
    Some((-ned[2]) as f32)
}

fn reverse_detector_sample(motion: &ReplayMotion) -> ReverseSample {
    ReverseSample {
        t_s: motion.source_t_s as f32,
        forward_velocity_mps: motion.velocity_car[0] as f32,
    }
}

fn trip_summary_sample(
    summary: TripSummary,
    roughness: RoadRoughnessEstimate,
) -> TripSummarySample {
    TripSummarySample {
        sample_count: summary.sample_count,
        invalid_sample_count: summary.invalid_sample_count,
        data_gap_count: summary.data_gap_count,
        max_sample_gap_s: summary.max_sample_gap_s as f64,
        total_gap_duration_s: summary.total_gap_duration_s as f64,
        duration_s: summary.duration_s as f64,
        moving_duration_s: summary.moving_duration_s as f64,
        stationary_duration_s: summary.stationary_duration_s as f64,
        distance_m: summary.distance_m as f64,
        reverse_duration_s: summary.reverse_duration_s as f64,
        reverse_distance_m: summary.reverse_distance_m as f64,
        elevation_gain_m: summary.elevation_gain_m as f64,
        elevation_loss_m: summary.elevation_loss_m as f64,
        elevation_valid: summary.elevation_valid,
        mean_speed_mps: summary.mean_speed_mps as f64,
        moving_mean_speed_mps: summary.moving_mean_speed_mps as f64,
        peak_speed_mps: summary.peak_speed_mps as f64,
        peak_accel_mps2: summary.peak_accel_mps2 as f64,
        peak_decel_mps2: summary.peak_decel_mps2 as f64,
        peak_lateral_accel_mps2: summary.peak_lateral_accel_mps2 as f64,
        rolling_speed_mps: summary.rolling_speed_mps as f64,
        rolling_abs_longitudinal_accel_mps2: summary.rolling_abs_longitudinal_accel_mps2 as f64,
        rolling_abs_lateral_accel_mps2: summary.rolling_abs_lateral_accel_mps2 as f64,
        events: TripEventCountsSample {
            speed_bumps: summary.events.speed_bumps,
            road_shocks: summary.events.road_shocks,
            rough_road: summary.events.rough_road,
            uphill: summary.events.uphill,
            downhill: summary.events.downhill,
            reverse: summary.events.reverse,
            harsh_acceleration: summary.events.harsh_acceleration,
            harsh_braking: summary.events.harsh_braking,
            harsh_cornering: summary.events.harsh_cornering,
        },
        speed_bumps_per_km: summary.speed_bumps_per_km as f64,
        road_shocks_per_km: summary.road_shocks_per_km as f64,
        rough_road_events_per_km: summary.rough_road_events_per_km as f64,
        harsh_events_per_km: summary.harsh_events_per_km as f64,
        reverse_seconds_per_km: summary.reverse_seconds_per_km as f64,
        road_roughness_rms_mps2: roughness.roughness_rms_mps2 as f64,
        road_roughness_level: roughness_level_value(roughness.level) as u8,
        road_roughness_distance_m: roughness.distance_m as f64,
    }
}

fn roughness_level_value(level: RoadRoughnessLevel) -> f64 {
    match level {
        RoadRoughnessLevel::VerySmooth => 0.0,
        RoadRoughnessLevel::Smooth => 1.0,
        RoadRoughnessLevel::LightTexture => 2.0,
        RoadRoughnessLevel::Moderate => 3.0,
        RoadRoughnessLevel::Rough => 4.0,
        RoadRoughnessLevel::VeryRough => 5.0,
        RoadRoughnessLevel::Severe => 6.0,
    }
}

fn harsh_longitudinal_sample(motion: &ReplayMotion) -> HarshLongitudinalSample {
    HarshLongitudinalSample {
        t_s: motion.source_t_s as f32,
        forward_velocity_mps: motion.velocity_car[0] as f32,
    }
}

fn harsh_corner_sample(motion: &ReplayMotion) -> (HarshCornerSample, f32) {
    (
        HarshCornerSample {
            t_s: motion.source_t_s as f32,
            speed_mps: motion.horizontal_speed_car_mps,
            lateral_accel_mps2: motion.car.specific_force_mps2[1] as f32,
        },
        motion.car.angular_rate_radps[2] as f32,
    )
}

fn road_segment_sample(event: road_events::HillEvent) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: match event.kind {
            HillKind::Uphill => RoadEventKind::Uphill,
            HillKind::Downhill => RoadEventKind::Downhill,
        }
        .as_str()
        .to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: event.mean_pitch_deg as f64,
        peak_abs_pitch_deg: event.peak_abs_pitch_deg as f64,
        mean_speed_mps: event.mean_speed_mps as f64,
        peak_speed_mps: event.mean_speed_mps as f64,
        delta_speed_mps: 0.0,
        mean_accel_mps2: 0.0,
        peak_accel_mps2: 0.0,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn reverse_segment_sample(event: road_events::ReverseEvent) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: RoadEventKind::Reverse.as_str().to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: 0.0,
        peak_abs_pitch_deg: 0.0,
        mean_speed_mps: event.mean_reverse_speed_mps as f64,
        peak_speed_mps: event.peak_reverse_speed_mps as f64,
        delta_speed_mps: 0.0,
        mean_accel_mps2: 0.0,
        peak_accel_mps2: 0.0,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn rough_road_segment_sample(event: road_events::RoadRoughnessEvent) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: RoadEventKind::RoughRoad.as_str().to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: 0.0,
        peak_abs_pitch_deg: 0.0,
        mean_speed_mps: event.mean_speed_mps as f64,
        peak_speed_mps: event.mean_speed_mps as f64,
        delta_speed_mps: 0.0,
        mean_accel_mps2: event.mean_roughness_rms_mps2 as f64,
        peak_accel_mps2: event.peak_roughness_rms_mps2 as f64,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn road_shock_segment_sample(event: road_events::RoadShockEvent) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: RoadEventKind::RoadShock.as_str().to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: 0.0,
        peak_abs_pitch_deg: 0.0,
        mean_speed_mps: event.mean_speed_mps as f64,
        peak_speed_mps: event.mean_speed_mps as f64,
        delta_speed_mps: 0.0,
        mean_accel_mps2: 0.0,
        peak_accel_mps2: event.peak_abs_vertical_accel_mps2 as f64,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn harsh_longitudinal_segment_sample(
    kind: RoadEventKind,
    event: road_events::HarshLongitudinalEvent,
) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: kind.as_str().to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: 0.0,
        peak_abs_pitch_deg: 0.0,
        mean_speed_mps: event.mean_speed_mps as f64,
        peak_speed_mps: event.peak_speed_mps as f64,
        delta_speed_mps: event.delta_velocity_mps as f64,
        mean_accel_mps2: event.mean_accel_mps2 as f64,
        peak_accel_mps2: event.peak_accel_mps2 as f64,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn harsh_corner_segment_sample(event: road_events::HarshCornerEvent) -> RoadSegmentSample {
    RoadSegmentSample {
        kind: RoadEventKind::HarshCornering.as_str().to_string(),
        start_t_s: event.start_t_s as f64,
        end_t_s: event.end_t_s as f64,
        duration_s: event.duration_s as f64,
        mean_pitch_deg: 0.0,
        peak_abs_pitch_deg: 0.0,
        mean_speed_mps: event.mean_speed_mps as f64,
        peak_speed_mps: event.peak_speed_mps as f64,
        delta_speed_mps: 0.0,
        mean_accel_mps2: event.mean_lateral_accel_mps2 as f64,
        peak_accel_mps2: event.peak_lateral_accel_mps2 as f64,
        trigger_window_start_t_s: 0.0,
        trigger_window_end_t_s: 0.0,
        trigger_traces: Vec::new(),
    }
}

fn attach_road_event_trigger_traces(
    events: &mut [RoadEventSample],
    motion: &RoadEventMotionTraces,
) {
    for event in events {
        let start_t_s = event.t_s - ROAD_EVENT_MINI_PLOT_PAD_S;
        let end_t_s = event.t_s + ROAD_EVENT_MINI_PLOT_PAD_S;
        event.trigger_window_start_t_s = start_t_s;
        event.trigger_window_end_t_s = end_t_s;
        event.trigger_traces = match RoadEventKind::parse(event.kind.as_str()) {
            Some(RoadEventKind::SpeedBump) => vec![
                windowed_mini_trace(
                    "Vertical accel HPF [m/s^2]",
                    &motion.bump_vertical_accel_hpf_mps2,
                    start_t_s,
                    end_t_s,
                ),
                windowed_mini_trace(
                    "Pitch HPF [deg]",
                    &motion.bump_pitch_hpf_deg,
                    start_t_s,
                    end_t_s,
                ),
            ],
            _ => Vec::new(),
        }
        .into_iter()
        .filter(|trace| !trace.points.is_empty())
        .collect();
    }
}

fn attach_road_segment_trigger_traces(
    segments: &mut [RoadSegmentSample],
    motion: &RoadEventMotionTraces,
) {
    for segment in segments {
        let start_t_s = segment.start_t_s - ROAD_EVENT_MINI_PLOT_PAD_S;
        let end_t_s = segment.end_t_s + ROAD_EVENT_MINI_PLOT_PAD_S;
        segment.trigger_window_start_t_s = start_t_s;
        segment.trigger_window_end_t_s = end_t_s;
        segment.trigger_traces = match RoadEventKind::parse(segment.kind.as_str()) {
            Some(RoadEventKind::Uphill | RoadEventKind::Downhill) => vec![windowed_mini_trace(
                "Pitch [deg]",
                &motion.pitch_deg,
                start_t_s,
                end_t_s,
            )],
            Some(RoadEventKind::Reverse) => vec![windowed_mini_trace(
                "Forward velocity [m/s]",
                &motion.forward_velocity_mps,
                start_t_s,
                end_t_s,
            )],
            Some(RoadEventKind::HarshAcceleration | RoadEventKind::HarshBraking) => vec![
                windowed_mini_trace(
                    "Long accel raw [m/s^2]",
                    &motion.longitudinal_accel_raw_mps2,
                    start_t_s,
                    end_t_s,
                ),
                windowed_mini_trace(
                    "Long accel EMA [m/s^2]",
                    &motion.longitudinal_accel_mps2,
                    start_t_s,
                    end_t_s,
                ),
            ],
            Some(RoadEventKind::HarshCornering) => vec![
                windowed_mini_trace("Yaw rate [deg/s]", &motion.yaw_rate_dps, start_t_s, end_t_s),
                windowed_mini_trace("Speed [m/s]", &motion.speed_mps, start_t_s, end_t_s),
                windowed_mini_trace(
                    "Lat accel [m/s^2]",
                    &motion.lateral_accel_mps2,
                    start_t_s,
                    end_t_s,
                ),
            ],
            Some(RoadEventKind::RoughRoad) => vec![
                windowed_mini_trace(
                    "Roughness RMS [m/s^2]",
                    &motion.roughness_rms_mps2,
                    start_t_s,
                    end_t_s,
                ),
                windowed_mini_trace(
                    "Vertical bandpass [m/s^2]",
                    &motion.roughness_vertical_bandpass_mps2,
                    start_t_s,
                    end_t_s,
                ),
            ],
            Some(RoadEventKind::RoadShock) => vec![
                windowed_mini_trace(
                    "Vertical bandpass [m/s^2]",
                    &motion.roughness_vertical_bandpass_mps2,
                    start_t_s,
                    end_t_s,
                ),
                windowed_mini_trace(
                    "Roughness RMS [m/s^2]",
                    &motion.roughness_rms_mps2,
                    start_t_s,
                    end_t_s,
                ),
            ],
            _ => Vec::new(),
        }
        .into_iter()
        .filter(|trace| !trace.points.is_empty())
        .collect();
    }
}

fn windowed_mini_trace(name: &str, source: &[[f64; 2]], start_t_s: f64, end_t_s: f64) -> Trace {
    let mut points: Vec<[f64; 2]> = source
        .iter()
        .copied()
        .filter(|point| point[0] >= start_t_s && point[0] <= end_t_s && point[1].is_finite())
        .collect();
    if points.len() > ROAD_EVENT_MINI_PLOT_MAX_POINTS {
        let stride = points
            .len()
            .div_ceil(ROAD_EVENT_MINI_PLOT_MAX_POINTS)
            .max(1);
        let mut decimated: Vec<[f64; 2]> = points.iter().copied().step_by(stride).collect();
        if let Some(last) = points.last().copied()
            && decimated.last().copied() != Some(last)
        {
            decimated.push(last);
        }
        points = decimated;
    }
    Trace {
        name: name.to_string(),
        points,
    }
}

fn navigation_vehicle_velocity(navigation: &NavigationMotion) -> [f64; 3] {
    quat_rotate(
        quat_conj(as_q64(navigation.q_nc.quaternion().into_array())),
        navigation.velocity_n.into_array().map(f64::from),
    )
}

fn gravity_compensate_vehicle_accel(
    q_vehicle_to_ned: [f64; 4],
    specific_force_vehicle: [f64; 3],
) -> [f64; 3] {
    let gravity_vehicle = quat_rotate(
        quat_conj(q_vehicle_to_ned),
        [0.0, 0.0, STANDARD_GRAVITY_MPS2],
    );
    [
        specific_force_vehicle[0] + gravity_vehicle[0],
        specific_force_vehicle[1] + gravity_vehicle[1],
        specific_force_vehicle[2] + gravity_vehicle[2],
    ]
}

fn push_motion_triplet(t_s: f64, values: [f64; 3], traces: &mut [Vec<[f64; 2]>; 3]) {
    for (trace, value) in traces.iter_mut().zip(values) {
        if t_s.is_finite() && value.is_finite() {
            trace.push([t_s, value]);
        }
    }
}

fn axis_traces_deg_per_s(prefix: &str, points: [Vec<[f64; 2]>; 3]) -> Vec<Trace> {
    axis_traces(prefix, "[deg/s]", points)
}

fn axis_traces_mps2(prefix: &str, points: [Vec<[f64; 2]>; 3]) -> Vec<Trace> {
    axis_traces(prefix, "[m/s^2]", points)
}

fn axis_traces(prefix: &str, unit: &str, points: [Vec<[f64; 2]>; 3]) -> Vec<Trace> {
    ["X", "Y", "Z"]
        .into_iter()
        .zip(points)
        .map(|(axis, points)| Trace {
            name: format!("{prefix} {axis} {unit}"),
            points,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn append_navigation_sample(
    motion: &ReplayMotion,
    fusion: &SensorFusion,
    ref_gnss: Option<GenericGnssSample>,
    ref_ecef: Option<[f64; 3]>,
    pos_n: &mut Vec<[f64; 2]>,
    pos_e: &mut Vec<[f64; 2]>,
    pos_d: &mut Vec<[f64; 2]>,
    vel_n: &mut Vec<[f64; 2]>,
    vel_e: &mut Vec<[f64; 2]>,
    vel_d: &mut Vec<[f64; 2]>,
    roll: &mut Vec<[f64; 2]>,
    pitch: &mut Vec<[f64; 2]>,
    yaw: &mut Vec<[f64; 2]>,
    mount_roll: &mut Vec<[f64; 2]>,
    mount_pitch: &mut Vec<[f64; 2]>,
    mount_yaw: &mut Vec<[f64; 2]>,
    bgx: &mut Vec<[f64; 2]>,
    bgy: &mut Vec<[f64; 2]>,
    bgz: &mut Vec<[f64; 2]>,
    accel_bias_x: &mut Vec<[f64; 2]>,
    accel_bias_y: &mut Vec<[f64; 2]>,
    accel_bias_z: &mut Vec<[f64; 2]>,
    parameters: &mut [Vec<[f64; 2]>; 3],
    cov: &mut NavigationUncertaintyTraces,
    mount_dx: &mut [Vec<[f64; 2]>; 3],
    _nhc_mount_dx: &mut [Vec<[f64; 2]>; 6],
    _nhc_innovation: &mut [Vec<[f64; 2]>; 2],
    nhc_nis: &mut [Vec<[f64; 2]>; 2],
    _nhc_h_mount_norm: &mut [Vec<[f64; 2]>; 2],
    update_inspector: &mut Vec<UpdateInspectorSample>,
    map: &mut Vec<[f64; 2]>,
    outage_map: &mut Vec<[f64; 2]>,
    headings: &mut Vec<HeadingSample>,
    map_cursor: &mut Vec<MapCursorSample>,
    outage_active: bool,
) {
    let navigation = &motion.navigation;
    let t_s = navigation.epoch_s;
    if pos_n.last().is_some_and(|point| point[0] == t_s) {
        return;
    }
    let (Some(filter), Some(solution)) = (fusion.navigation(), fusion.solution()) else {
        return;
    };
    let state = filter.state();
    let position_lla = fusion.position_lla_f64();
    let display_pos = navigation_display_position_ned(
        Some(state.x_e.into_array()),
        navigation,
        ref_gnss,
        ref_ecef,
    );
    let display_vel = navigation_display_velocity_ned(fusion, navigation, ref_gnss);
    pos_n.push([t_s, display_pos[0]]);
    pos_e.push([t_s, display_pos[1]]);
    pos_d.push([t_s, display_pos[2]]);
    vel_n.push([t_s, display_vel[0]]);
    vel_e.push([t_s, display_vel[1]]);
    vel_d.push([t_s, display_vel[2]]);

    let q_vehicle = navigation_vehicle_attitude_q(navigation);
    let (r, p, y) = quat_rpy_deg(
        q_vehicle[0] as f32,
        q_vehicle[1] as f32,
        q_vehicle[2] as f32,
        q_vehicle[3] as f32,
    );
    roll.push([t_s, r]);
    pitch.push([t_s, p]);
    yaw.push([t_s, y]);

    let (mr, mp, my) = q_cs_to_mount_rpy(as_q64(navigation.mount_q_cs.quaternion().into_array()));
    mount_roll.push([t_s, mr]);
    mount_pitch.push([t_s, mp]);
    mount_yaw.push([t_s, my]);
    bgx.push([t_s, f64::from(navigation.gyro_correction[0]).to_degrees()]);
    bgy.push([t_s, f64::from(navigation.gyro_correction[1]).to_degrees()]);
    bgz.push([t_s, f64::from(navigation.gyro_correction[2]).to_degrees()]);
    accel_bias_x.push([t_s, f64::from(navigation.accelerometer_correction[0])]);
    accel_bias_y.push([t_s, f64::from(navigation.accelerometer_correction[1])]);
    accel_bias_z.push([t_s, f64::from(navigation.accelerometer_correction[2])]);
    for (trace, value) in
        parameters
            .iter_mut()
            .zip([state.delay_s, state.height_m, state.rear_distance_m])
    {
        trace.push([t_s, f64::from(value)]);
    }
    // Position and velocity means are displayed in the first-GNSS NED frame.
    // Their bands must use the same basis as those means, retaining off-diagonal
    // terms even if the initialization anchor differs from the display origin.
    let display_rotation = match (fusion.anchor_lla_debug(), ref_gnss) {
        (Some(anchor), Some(reference)) => ned_frame_rotation(
            [f64::from(anchor[0]), f64::from(anchor[1])],
            [reference.lat_deg, reference.lon_deg],
        ),
        _ => Matrix::eye(),
    };
    for (offset, block) in [
        (
            0,
            Matrix::from_view(&solution.covariance.block_at::<3, 3, 0, 0>()),
        ),
        (
            3,
            Matrix::from_view(&solution.covariance.block_at::<3, 3, 3, 3>()),
        ),
    ] {
        let sigma = transformed_marginal_sigmas(display_rotation, block);
        for (axis, sigma) in sigma.into_iter().enumerate() {
            cov.state_sigma[offset + axis].push([t_s, sigma]);
        }
    }
    for (i, trace) in cov.state_sigma.iter_mut().enumerate().skip(6) {
        trace.push([t_s, valid_sigma(f64::from(solution.covariance[(i, i)]))]);
    }
    // NavigationSolution already transports the full sensor/mount covariance
    // to a left car-attitude error in its fixed NED anchor. Both this error and
    // the left mounting error are destination-frame tangents, not Euler angles.
    let car_covariance = Matrix::from_view(&solution.covariance.block_at::<3, 3, 6, 6>());
    let mount_covariance = Matrix::from_view(&solution.covariance.block_at::<3, 3, 15, 15>());
    let car_sigma = euler_sigma_rad([r, p, y], car_covariance, EulerErrorFrame::Destination);
    let mount_sigma = euler_sigma_rad([mr, mp, my], mount_covariance, EulerErrorFrame::Destination);
    for axis in 0..3 {
        cov.car_euler_sigma[axis].push([t_s, car_sigma[axis]]);
        cov.mount_euler_sigma[axis].push([t_s, mount_sigma[axis]]);
    }
    if let Some(report) = fusion.diagnostics() {
        for (axis, trace) in mount_dx.iter_mut().enumerate() {
            trace.push([
                report.epoch_s,
                f64::from(report.correction[15 + axis]).to_degrees(),
            ]);
        }
        for (index, kind) in [2, 3].into_iter().enumerate() {
            let block = report.diagnostics.blocks[kind];
            if block.present {
                nhc_nis[index].push([
                    report.epoch_s,
                    f64::from(block.normalized_innovation_squared),
                ]);
            }
        }
        update_inspector.push(UpdateInspectorSample {
            t_s: report.epoch_s,
            filter: "Navigation".to_owned(),
            update: "Joint interval correction".to_owned(),
            residual: None,
            nis: None,
            contributions: ["psi_c X", "psi_c Y", "psi_c Z"]
                .into_iter()
                .enumerate()
                .map(|(axis, name)| StateContribution {
                    state: name.to_owned(),
                    group: "mount".to_owned(),
                    unit: "deg".to_owned(),
                    value: f64::from(report.correction[15 + axis]).to_degrees(),
                })
                .collect(),
            correlations: navigation_mount_correlations(&solution.covariance),
        });
    }

    if let Some([lat, lon, _]) = position_lla {
        map.push([lon, lat]);
        if outage_active {
            outage_map.push([lon, lat]);
        } else if outage_map
            .last()
            .map(|p| p[0].is_finite() || p[1].is_finite())
            .unwrap_or(false)
        {
            outage_map.push([f64::NAN, f64::NAN]);
        }
        headings.push(HeadingSample {
            t_s,
            lon_deg: lon,
            lat_deg: lat,
            yaw_deg: y,
        });
        map_cursor.push(MapCursorSample {
            trace_name: "Navigation path (lon,lat)".to_string(),
            t_s,
            lon_deg: lon,
            lat_deg: lat,
            yaw_deg: Some(y),
        });
        if outage_active {
            map_cursor.push(MapCursorSample {
                trace_name: "Navigation path during GNSS outage (lon,lat)".to_string(),
                t_s,
                lon_deg: lon,
                lat_deg: lat,
                yaw_deg: Some(y),
            });
        }
    }
}

fn navigation_display_position_ned(
    position_ecef: Option<[f64; 3]>,
    navigation: &NavigationMotion,
    ref_gnss: Option<GenericGnssSample>,
    ref_ecef: Option<[f64; 3]>,
) -> [f64; 3] {
    if let (Some(position), Some(reference), Some(origin)) = (position_ecef, ref_gnss, ref_ecef) {
        return ecef_to_ned(position, origin, reference.lat_deg, reference.lon_deg);
    }
    navigation.position_ned_m.into_array().map(f64::from)
}

fn navigation_display_velocity_ned(
    fusion: &SensorFusion,
    navigation: &NavigationMotion,
    ref_gnss: Option<GenericGnssSample>,
) -> [f64; 3] {
    let velocity = navigation.velocity_n.into_array().map(f64::from);
    if let (Some(anchor), Some(reference)) = (fusion.anchor_lla_debug(), ref_gnss) {
        let ecef = ned_vector_to_ecef(anchor[0] as f64, anchor[1] as f64, velocity);
        return ecef_vector_to_ned(reference.lat_deg, reference.lon_deg, ecef);
    }
    velocity
}

fn navigation_vehicle_attitude_q(navigation: &NavigationMotion) -> [f64; 4] {
    as_q64(navigation.q_nc.quaternion().into_array())
}

fn navigation_mount_correlations(p: &Matrix<21, 21>) -> Vec<StateCorrelation> {
    const STATES: [(&str, &str, usize, f64); 21] = [
        ("pos N", "position", 0, 1.),
        ("pos E", "position", 1, 1.),
        ("pos D", "position", 2, 1.),
        ("vel N", "velocity", 3, 1.),
        ("vel E", "velocity", 4, 1.),
        ("vel D", "velocity", 5, 1.),
        ("att N", "attitude", 6, 1.),
        ("att E", "attitude", 7, 1.),
        ("att D", "attitude", 8, 1.),
        ("accel correction X", "accel correction", 9, 1.),
        ("accel correction Y", "accel correction", 10, 1.),
        ("accel correction Z", "accel correction", 11, 1.),
        ("gyro correction X", "gyro correction", 12, 1.),
        ("gyro correction Y", "gyro correction", 13, 1.),
        ("gyro correction Z", "gyro correction", 14, 1.),
        ("psi_c X", "mount", 15, 1.),
        ("psi_c Y", "mount", 16, 1.),
        ("psi_c Z", "mount", 17, 1.),
        ("delay", "timing", 18, 1.),
        ("antenna height", "geometry", 19, 1.),
        ("rear-axle distance", "geometry", 20, 1.),
    ];
    covariance_mount_correlations(
        p,
        &STATES,
        &[(15, "roll", 1.0), (16, "pitch", 1.0), (17, "yaw", 1.0)],
    )
}

fn covariance_mount_correlations<const N: usize>(
    p: &Matrix<N, N>,
    states: &[(&str, &str, usize, f64)],
    mount_axes: &[(usize, &str, f64)],
) -> Vec<StateCorrelation> {
    #[derive(Clone, Copy)]
    struct Candidate<'a> {
        state: &'a str,
        group: &'a str,
        mount_axis: &'a str,
        value: f64,
    }
    fn compare(a: &Candidate<'_>, b: &Candidate<'_>) -> std::cmp::Ordering {
        b.value
            .abs()
            .total_cmp(&a.value.abs())
            .then_with(|| a.mount_axis.cmp(b.mount_axis))
            .then_with(|| a.state.cmp(b.state))
    }
    let mut selected: [Option<Candidate<'_>>; 6] = [None; 6];
    let mut len = 0usize;
    for &(mount_idx, mount_axis, mount_sign) in mount_axes {
        for &(state, group, idx, state_sign) in states {
            if idx == mount_idx {
                continue;
            }
            let value = state_sign * mount_sign * covariance_correlation(p, idx, mount_idx);
            if !value.is_finite() {
                continue;
            }
            let candidate = Candidate {
                state,
                group,
                mount_axis,
                value,
            };
            let at = selected[..len]
                .iter()
                .position(|saved| compare(&candidate, saved.as_ref().unwrap()).is_lt())
                .unwrap_or(len);
            // A tied candidate follows existing entries, matching stable sort.
            if at < selected.len() {
                let end = len.min(selected.len() - 1);
                for index in (at + 1..=end).rev() {
                    selected[index] = selected[index - 1];
                }
                selected[at] = Some(candidate);
                len = (len + 1).min(selected.len());
            }
        }
    }
    let mut output = Vec::with_capacity(len);
    for candidate in selected.into_iter().take(len).flatten() {
        output.push(StateCorrelation {
            state: candidate.state.to_owned(),
            group: candidate.group.to_owned(),
            mount_axis: candidate.mount_axis.to_owned(),
            value: candidate.value,
        });
    }
    output
}

fn covariance_correlation<const N: usize>(p: &Matrix<N, N>, i: usize, j: usize) -> f64 {
    let pii = p[(i, i)].max(0.0) as f64;
    let pjj = p[(j, j)].max(0.0) as f64;
    let denom = (pii * pjj).sqrt();
    if denom <= 0.0 {
        return f64::NAN;
    }
    (p[(i, j)] as f64 / denom).clamp(-1.0, 1.0)
}

fn sigma_rad_points_to_deg(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    points.iter().map(|p| [p[0], p[1].to_degrees()]).collect()
}

#[derive(Clone, Copy)]
enum EulerErrorFrame {
    /// Right rotation error: C_true = C_nominal Exp(psi_source).
    #[cfg(test)]
    Source,
    /// Left rotation error: C_true = Exp(psi_destination) C_nominal.
    Destination,
}

/// First-order ZYX Euler marginal sigmas, in radians. The full covariance is
/// transformed, including off-diagonal terms. Euler coordinates are undefined
/// at gimbal lock; a nonfinite result is an explicit missing band sample.
fn euler_sigma_rad(
    rpy_deg: [f64; 3],
    rotation_covariance: Matrix<3, 3>,
    frame: EulerErrorFrame,
) -> [f64; 3] {
    let angles = Vector::from_array(rpy_deg.map(f64::to_radians));
    if !rpy_deg.iter().all(|v| v.is_finite()) || angles.y.cos().abs() < 1.0e-6 {
        return [f64::NAN; 3];
    }
    let jacobian = match frame {
        #[cfg(test)]
        EulerErrorFrame::Source => euler_zyx_right_jacobian(&angles),
        EulerErrorFrame::Destination => euler_zyx_left_jacobian(&angles),
    };
    jacobian
        .map(|jacobian| transformed_marginal_sigmas(jacobian, rotation_covariance))
        .unwrap_or([f64::NAN; 3])
}

fn transformed_marginal_sigmas(jacobian: Matrix<3, 3, f64>, covariance: Matrix<3, 3>) -> [f64; 3] {
    projected_diagonal(&covariance.cast::<f64>(), &jacobian)
        .map(valid_sigma)
        .into_array()
}

fn valid_sigma(variance: f64) -> f64 {
    if variance.is_finite() && variance >= 0.0 {
        variance.sqrt()
    } else {
        f64::NAN
    }
}

fn ned_frame_rotation(source_lat_lon: [f64; 2], display_lat_lon: [f64; 2]) -> Matrix<3, 3, f64> {
    let source = ecef_to_ned_matrix(source_lat_lon[0], source_lat_lon[1]);
    let display = ecef_to_ned_matrix(display_lat_lon[0], display_lat_lon[1]);
    display * source.T()
}

fn navigation_nonbias_sigma_traces(covariance: &NavigationUncertaintyTraces) -> Vec<Trace> {
    [
        (0, "position N", "m", false),
        (1, "position E", "m", false),
        (2, "position D", "m", false),
        (3, "velocity N", "m/s", false),
        (4, "velocity E", "m/s", false),
        (5, "velocity D", "m/s", false),
        (6, "attitude N", "deg", true),
        (7, "attitude E", "deg", true),
        (8, "attitude D", "deg", true),
        (18, "GNSS/IMU delay", "s", false),
        (19, "antenna height", "m", false),
        (20, "rear-axle distance", "m", false),
    ]
    .into_iter()
    .map(|(i, label, unit, angular)| Trace {
        name: format!("Navigation {label} sigma [{unit}]"),
        points: if angular {
            sigma_rad_points_to_deg(&covariance.state_sigma[i])
        } else {
            covariance.state_sigma[i].clone()
        },
    })
    .chain(
        ["roll", "pitch", "yaw"]
            .into_iter()
            .enumerate()
            .map(|(axis, label)| Trace {
                name: format!("Navigation car attitude {label} sigma [deg]"),
                points: sigma_rad_points_to_deg(&covariance.car_euler_sigma[axis]),
            }),
    )
    .collect()
}

#[cfg(test)]
fn wrap_deg(mut x: f64) -> f64 {
    while x > 180.0 {
        x -= 360.0;
    }
    while x < -180.0 {
        x += 360.0;
    }
    x
}

fn ned_vector_to_ecef(lat_deg: f64, lon_deg: f64, v_ned: [f64; 3]) -> [f64; 3] {
    let c_ne = ecef_to_ned_matrix(lat_deg, lon_deg);
    (c_ne.T() * Vector::from_array(v_ned)).into_array()
}

fn ecef_vector_to_ned(lat_deg: f64, lon_deg: f64, v_ecef: [f64; 3]) -> [f64; 3] {
    let c_ne = ecef_to_ned_matrix(lat_deg, lon_deg);
    (c_ne * Vector::from_array(v_ecef)).into_array()
}

fn parse_imu_csv(text: &str) -> Result<Vec<GenericImuSample>> {
    let rows = parse_numeric_rows(text, 7, "imu.csv")?;
    Ok(rows
        .into_iter()
        .map(|row| GenericImuSample {
            t_s: row[0],
            gyro_radps: [row[1], row[2], row[3]],
            accel_mps2: [row[4], row[5], row[6]],
        })
        .collect())
}

fn parse_gnss_csv(text: &str) -> Result<Vec<GenericGnssSample>> {
    parse_gnss_csv_text(text, "gnss.csv")
}

fn parse_reference_rpy_csv(text: &str) -> Result<Vec<GenericReferenceRpySample>> {
    let rows = parse_numeric_rows(text, 4, "reference_rpy.csv")?;
    Ok(rows
        .into_iter()
        .map(|row| GenericReferenceRpySample {
            t_s: row[0],
            roll_deg: row[1],
            pitch_deg: row[2],
            yaw_deg: row[3],
        })
        .collect())
}

fn parse_reference_position_csv(text: &str) -> Result<Vec<GenericReferencePositionSample>> {
    let rows = parse_numeric_rows_range(text, 7..=8, "reference_position.csv")?;
    Ok(rows
        .into_iter()
        .map(|row| GenericReferencePositionSample {
            t_s: row[0],
            lat_deg: row[1],
            lon_deg: row[2],
            height_m: row[3],
            vel_ned_mps: [row[4], row[5], row[6]],
            heading_rad: row.get(7).copied().filter(|v| v.is_finite()),
        })
        .collect())
}

fn parse_reference_motion_csv(text: &str) -> Result<Vec<GenericReferenceMotionSample>> {
    parse_reference_motion_csv_text(text, "reference_motion.csv")
}

fn heading_deg_from_sample(heading_rad: Option<f64>, vel_ned_mps: [f64; 3]) -> Option<f64> {
    heading_rad
        .map(f64::to_degrees)
        .or_else(|| {
            let speed = vel_ned_mps[0].hypot(vel_ned_mps[1]);
            (speed > 0.2).then(|| vel_ned_mps[1].atan2(vel_ned_mps[0]).to_degrees())
        })
        .filter(|heading| heading.is_finite())
}

fn parse_numeric_rows(text: &str, cols: usize, label: &str) -> Result<Vec<Vec<f64>>> {
    parse_numeric_rows_range(text, cols..=cols, label)
}

fn parse_numeric_rows_range(
    text: &str,
    cols: std::ops::RangeInclusive<usize>,
    label: &str,
) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for (line_idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parsed = trimmed
            .split(',')
            .map(|part| {
                let value = part.trim();
                if value.eq_ignore_ascii_case("nan") {
                    Ok(f64::NAN)
                } else {
                    value
                        .parse::<f64>()
                        .with_context(|| format!("{label}: bad numeric field '{value}'"))
                }
            })
            .collect::<Result<Vec<_>>>();
        let row = match parsed {
            Ok(row) => row,
            Err(err) if out.is_empty() => {
                let _ = err;
                continue;
            }
            Err(err) => return Err(err),
        };
        if !cols.contains(&row.len()) {
            bail!(
                "{label}: line {} expected {} columns, got {}",
                line_idx + 1,
                if cols.start() == cols.end() {
                    cols.start().to_string()
                } else {
                    format!("{}..={}", cols.start(), cols.end())
                },
                row.len()
            );
        }
        out.push(row);
    }
    Ok(out)
}

fn sample_outage_windows(gnss: &[GenericGnssSample], cfg: GnssOutageConfig) -> Vec<(f64, f64)> {
    if cfg.count == 0 || cfg.duration_s <= 0.0 || gnss.len() < 2 {
        return Vec::new();
    }
    let t_min = gnss.first().map(|s| s.t_s).unwrap_or(0.0);
    let t_max = gnss.last().map(|s| s.t_s).unwrap_or(t_min);
    if t_max - t_min <= cfg.duration_s {
        return Vec::new();
    }
    let mut rng = Lcg64::new(cfg.seed);
    let mut windows = Vec::new();
    let max_attempts = cfg.count.saturating_mul(200).max(200);
    for _ in 0..max_attempts {
        if windows.len() >= cfg.count {
            break;
        }
        let start = t_min + rng.next_unit_f64() * (t_max - t_min - cfg.duration_s);
        let end = start + cfg.duration_s;
        if windows.iter().any(|(a, b)| start < *b && end > *a) {
            continue;
        }
        windows.push((start, end));
    }
    windows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    windows
}

fn in_outage(t_s: f64, windows: &[(f64, f64)]) -> bool {
    windows.iter().any(|(a, b)| t_s >= *a && t_s <= *b)
}

struct Lcg64 {
    state: u64,
}

impl Lcg64 {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next_unit_f64(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = self.state >> 11;
        (v as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlation_ranking_preserves_truncation_ties_and_skips_invalid_entries() {
        let mut covariance = Matrix::<11, 11>::eye();
        for state in 0..7 {
            covariance[(state, 10)] = 0.25;
            covariance[(10, state)] = 0.25;
        }
        covariance[(7, 7)] = 0.0;
        covariance[(8, 10)] = f32::NAN;
        covariance[(10, 8)] = f32::NAN;
        covariance[(9, 10)] = 0.5;
        covariance[(10, 9)] = 0.5;
        let states = [
            ("tied", "zero variance", 7, 1.0),
            ("tied", "first", 0, 1.0),
            ("tied", "not finite", 8, 1.0),
            ("tied", "second", 1, -1.0),
            ("tied", "third", 2, 1.0),
            ("tied", "fourth", 3, -1.0),
            ("tied", "fifth", 4, 1.0),
            ("tied", "sixth", 5, -1.0),
            ("tied", "seventh", 6, 1.0),
            ("strong", "last arrival", 9, -1.0),
            ("mount", "self", 10, 1.0),
        ];
        let ranked = covariance_mount_correlations(&covariance, &states, &[(10, "roll", 1.0)]);
        let actual: Vec<_> = ranked
            .iter()
            .map(|entry| {
                (
                    entry.state.as_str(),
                    entry.group.as_str(),
                    entry.mount_axis.as_str(),
                    entry.value.to_bits(),
                )
            })
            .collect();
        assert_eq!(
            actual,
            [
                ("strong", "last arrival", "roll", (-0.5_f64).to_bits()),
                ("tied", "first", "roll", 0.25_f64.to_bits()),
                ("tied", "second", "roll", (-0.25_f64).to_bits()),
                ("tied", "third", "roll", 0.25_f64.to_bits()),
                ("tied", "fourth", "roll", (-0.25_f64).to_bits()),
                ("tied", "fifth", "roll", 0.25_f64.to_bits()),
            ]
        );
    }

    #[test]
    fn wasm_output_sampling_preserves_original_imu_holes_before_transport() {
        use crate::visualizer::model::trace_time_gap_limit;
        use crate::visualizer::replay_job::{
            WEB_TRANSPORT_MAX_POINTS_PER_TRACE, decimate_for_transport,
        };

        let count: usize = 72_000;
        let gap_index: usize = 36_007;
        let imu: Vec<_> = (0..count)
            .map(|index| GenericImuSample {
                t_s: index as f64 * 0.01 + if index >= gap_index { 0.2 } else { 0.0 },
                gyro_radps: [0.0; 3],
                accel_mps2: [0.0; 3],
            })
            .collect();
        // This is the constructor and budget used by the WASM replay path.
        let sampling = ReplayOutputSampling::for_imu(&imu, WEB_TRANSPORT_MAX_POINTS_PER_TRACE);
        assert_eq!(sampling.imu_stride, 12);
        assert_eq!(sampling.imu_gaps.len(), 1);
        assert!(!(gap_index - 1).is_multiple_of(sampling.imu_stride));
        assert!(!gap_index.is_multiple_of(sampling.imu_stride));
        assert!(sampling.keep_imu(gap_index - 1, count));
        assert!(sampling.keep_imu(gap_index, count));
        let points: Vec<_> = imu
            .iter()
            .enumerate()
            .filter(|(index, _)| sampling.keep_imu(*index, count))
            .map(|(_, sample)| [sample.t_s, 1.0])
            .collect();
        let before = imu[gap_index - 1].t_s;
        let after = imu[gap_index].t_s;
        // Retained cadence alone cannot recognize this original 0.21s hole.
        assert!(after - before < trace_time_gap_limit(&points));
        let trace = |name: &str| Trace {
            name: name.to_owned(),
            points: points.clone(),
        };
        let mut data = PlotData {
            imu_raw_gyro: vec![trace("Raw IMU gyro X [deg/s]")],
            navigation_cmp_att: vec![
                trace("Navigation roll [deg]"),
                trace("Reference roll [deg]"),
            ],
            navigation_cov_nonbias: vec![trace("Navigation car attitude roll sigma [deg]")],
            navigation_parameters: vec![trace("Navigation rear-axle distance [m]")],
            ..Default::default()
        };
        sampling.preserve_imu_gaps(&mut data);
        decimate_for_transport(&mut data, WEB_TRANSPORT_MAX_POINTS_PER_TRACE);
        for trace in [
            &data.imu_raw_gyro[0],
            &data.navigation_cmp_att[0],
            &data.navigation_cov_nonbias[0],
            &data.navigation_parameters[0],
        ] {
            let breaks: Vec<_> = trace
                .points
                .iter()
                .enumerate()
                .filter(|(_, point)| !point[1].is_finite())
                .map(|(index, _)| index)
                .collect();
            assert_eq!(breaks.len(), 1, "{}", trace.name);
            let gap = breaks[0];
            assert_eq!(trace.points[gap - 1][0], before, "{}", trace.name);
            assert_eq!(trace.points[gap + 1][0], after, "{}", trace.name);
            assert!(trace.points.windows(2).all(|pair| pair[0][0] < pair[1][0]));
        }
        assert!(
            data.navigation_cmp_att[1]
                .points
                .iter()
                .all(|point| point[1].is_finite())
        );
    }

    #[test]
    fn euler_sigma_propagation_matches_quaternion_finite_differences() {
        use crate::eval::gnss_ins::{quat_from_rpy_alg_deg, quat_mul};
        let covariance = Matrix::from_rows([
            [0.04, 0.006, -0.003],
            [0.006, 0.02, 0.005],
            [-0.003, 0.005, 0.01],
        ]);
        for rpy in [[23.0, -31.0, 67.0], [-152.0, 58.0, 133.0]] {
            let q = quat_from_rpy_alg_deg(rpy[0], rpy[1], rpy[2]);
            for frame in [EulerErrorFrame::Source, EulerErrorFrame::Destination] {
                let mut numeric = [[0.0; 3]; 3];
                let epsilon: f64 = 1.0e-6;
                for axis in 0..3 {
                    let evaluate = |sign: f64| {
                        let mut dq = [epsilon.cos(), 0.0, 0.0, 0.0];
                        dq[axis + 1] = sign * epsilon.sin();
                        let perturbed = match frame {
                            EulerErrorFrame::Source => quat_mul(q, dq),
                            EulerErrorFrame::Destination => quat_mul(dq, q),
                        };
                        let (r, p, y) = q_cs_to_mount_rpy(perturbed);
                        [r, p, y]
                    };
                    let plus = evaluate(1.0);
                    let minus = evaluate(-1.0);
                    for row in 0..3 {
                        numeric[row][axis] =
                            wrap_deg(plus[row] - minus[row]).to_radians() / (4.0 * epsilon);
                    }
                }
                let expected = transformed_marginal_sigmas(Matrix::from_rows(numeric), covariance);
                let actual = euler_sigma_rad(rpy, covariance, frame);
                for axis in 0..3 {
                    assert!(
                        (actual[axis] - expected[axis]).abs() < 1.0e-8,
                        "axis {axis}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn mount_left_error_is_not_a_car_body_euler_sigma() {
        let covariance = Matrix::from_rows([[0.01, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.09]]);
        let mount = euler_sigma_rad([0.0, 0.0, 90.0], covariance, EulerErrorFrame::Destination);
        let car = euler_sigma_rad([0.0, 0.0, 90.0], covariance, EulerErrorFrame::Source);
        assert!((mount[0] - 0.2).abs() < 1.0e-7);
        assert!((mount[1] - 0.1).abs() < 1.0e-7);
        assert!((car[0] - 0.1).abs() < 1.0e-7);
        assert!(
            euler_sigma_rad([0.0, 90.0, 0.0], covariance, EulerErrorFrame::Source)
                .iter()
                .all(|s| s.is_nan())
        );
    }

    #[test]
    fn display_ned_covariance_rotates_between_runtime_anchor_and_display_reference() {
        let rotation = ned_frame_rotation([0.0, 0.0], [0.0, 90.0]);
        let covariance = Matrix::from_rows([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]);
        let sigmas = transformed_marginal_sigmas(rotation, covariance);
        // North is unchanged; east/down exchange under this 90-degree anchor rotation.
        for (actual, expected) in sigmas.into_iter().zip([1.0, 3.0, 2.0]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn replay_progress_follows_processed_epochs_and_reserves_completion() {
        let replay = GenericReplayInput::new(
            [100.0, 110.0]
                .map(|t_s| GenericImuSample {
                    t_s,
                    gyro_radps: [0.0; 3],
                    accel_mps2: [0.0; 3],
                })
                .to_vec(),
            Vec::new(),
        );
        let mut fractions = Vec::new();
        let mut callback = |progress: GenericReplayProgress| fractions.push(progress.fraction);
        let mut reporter = GenericProgressReporter::new(&replay, Some(&mut callback));
        for epoch in [100.0, 105.0, 104.0, 110.0] {
            reporter.report_stage(0.0, 0.95, epoch);
        }
        reporter.complete();
        assert_eq!(fractions, [0.0, 0.475, 0.95, 1.0]);
    }

    #[test]
    fn car_motion_applies_corrections_with_the_navigation_sign() {
        let navigation = NavigationMotion {
            epoch_s: 1.0,
            position_ned_m: Point3::new(0.0, 0.0, 0.0),
            velocity_n: Vector3::new(0.0, 0.0, 0.0),
            q_nc: Rotation::identity(),
            mount_q_cs: Rotation::identity(),
            accelerometer_correction: Vector3::new(0.2, -0.1, 0.4),
            gyro_correction: Vector3::new(0.01, -0.02, 0.03),
        };
        let sample = GenericImuSample {
            t_s: 1.0,
            gyro_radps: [0.09, 0.22, 0.27],
            accel_mps2: [0.8, 2.1, -STANDARD_GRAVITY_MPS2 - 0.4],
        };
        let car = navigation_car_motion(&sample, &navigation);
        for (got, expected) in car.angular_rate_radps.into_iter().zip([0.1, 0.2, 0.3]) {
            assert!((got - expected).abs() < 1e-7);
        }
        for (got, expected) in car
            .linear_acceleration_mps2
            .into_iter()
            .zip([1.0, 2.0, 0.0])
        {
            assert!((got - expected).abs() < 1e-7);
        }
    }

    #[test]
    fn car_motion_separates_banked_side_load_from_kinematic_acceleration() {
        let q_nc = mount_rpy_to_q_cs([25.0, -10.0, 40.0]).map(|x| x as f32);
        let q_cs = mount_rpy_to_q_cs([35.0, -20.0, 70.0]).map(|x| x as f32);
        let navigation = NavigationMotion {
            epoch_s: 1.0,
            position_ned_m: Point3::new(0.0, 0.0, 0.0),
            velocity_n: Vector3::new(0.0, 0.0, 0.0),
            q_nc: Rotation::new(q_nc).unwrap(),
            mount_q_cs: Rotation::new(q_cs).unwrap(),
            accelerometer_correction: Vector3::new(0.2, -0.1, 0.4),
            gyro_correction: Vector3::new(0.01, -0.02, 0.03),
        };
        let force_car = quat_rotate(quat_conj(as_q64(q_nc)), [0.0, 0.0, -STANDARD_GRAVITY_MPS2]);
        let force_sensor = quat_rotate(quat_conj(as_q64(q_cs)), force_car);
        let gyro_sensor = quat_rotate(quat_conj(as_q64(q_cs)), [0.0, 0.0, 0.2]);
        let sample = GenericImuSample {
            t_s: 1.0,
            gyro_radps: core::array::from_fn(|i| {
                gyro_sensor[i] - f64::from(navigation.gyro_correction[i])
            }),
            accel_mps2: core::array::from_fn(|i| {
                force_sensor[i] - f64::from(navigation.accelerometer_correction[i])
            }),
        };
        let car = navigation_car_motion(&sample, &navigation);
        assert!(car.specific_force_mps2[1].abs() > 3.0);
        for (i, force) in force_car.into_iter().enumerate() {
            assert!((car.specific_force_mps2[i] - force).abs() < 3e-6);
            assert!(car.linear_acceleration_mps2[i].abs() < 3e-6);
        }
        assert!((car.angular_rate_radps[2] - 0.2).abs() < 1e-7);
    }

    #[test]
    fn reference_mount_rpy_round_trips_to_seed_quaternion() {
        let rpy = [4.5, -2.25, 7.75];
        let q_cs = legacy_reference_mount_rpy_to_q_cs(rpy);
        let round_trip = q_cs_to_legacy_reference_mount_rpy(q_cs);

        assert!((wrap_deg(round_trip.0 - rpy[0])).abs() < 1.0e-9);
        assert!((wrap_deg(round_trip.1 - rpy[1])).abs() < 1.0e-9);
        assert!((wrap_deg(round_trip.2 - rpy[2])).abs() < 1.0e-9);
    }

    #[test]
    fn reference_mount_seed_comes_from_generic_reference_mount_csv_samples() {
        let replay = GenericReplayInput {
            imu: Vec::new(),
            gnss: Vec::new(),
            reference_attitude: Vec::new(),
            reference_mount: vec![
                GenericReferenceRpySample {
                    t_s: 10.0,
                    roll_deg: 1.0,
                    pitch_deg: -3.0,
                    yaw_deg: 5.0,
                },
                GenericReferenceRpySample {
                    t_s: 20.0,
                    roll_deg: 2.0,
                    pitch_deg: -4.0,
                    yaw_deg: 6.0,
                },
            ],
            reference_position: Vec::new(),
            reference_motion: Vec::new(),
        };

        let seed = reference_mount_seed_q_cs(&replay, VisualizerMountMode::Manual).unwrap();
        let round_trip = q_cs_to_legacy_reference_mount_rpy([
            seed[0] as f64,
            seed[1] as f64,
            seed[2] as f64,
            seed[3] as f64,
        ]);

        assert!((wrap_deg(round_trip.0 - 2.0)).abs() < 1.0e-6);
        assert!((wrap_deg(round_trip.1 + 4.0)).abs() < 1.0e-6);
        assert!((wrap_deg(round_trip.2 - 6.0)).abs() < 1.0e-6);
        assert!(reference_mount_seed_q_cs(&replay, VisualizerMountMode::Auto).is_none());
    }

    #[test]
    fn run_context_captures_reference_mount_seed_once() {
        let replay = GenericReplayInput {
            imu: Vec::new(),
            gnss: Vec::new(),
            reference_attitude: Vec::new(),
            reference_mount: vec![GenericReferenceRpySample {
                t_s: 20.0,
                roll_deg: 2.0,
                pitch_deg: -4.0,
                yaw_deg: 6.0,
            }],
            reference_position: Vec::new(),
            reference_motion: Vec::new(),
        };
        let ref_ctx = GenericReplayRunContext::new(
            &replay,
            FusionTuningConfig::default(),
            VisualizerMountMode::Manual,
            GnssOutageConfig::default(),
        );
        let internal_ctx = GenericReplayRunContext::new(
            &replay,
            FusionTuningConfig::default(),
            VisualizerMountMode::Auto,
            GnssOutageConfig::default(),
        );
        assert!(ref_ctx.reference_mount_seed_q_cs().is_some());
        assert!(internal_ctx.reference_mount_seed_q_cs().is_none());
    }

    #[test]
    fn navigation_nonbias_sigma_traces_use_named_states_and_physical_units() {
        let mut navigation_cov = NavigationUncertaintyTraces::default();
        navigation_cov.state_sigma[6] = vec![[1.0, std::f64::consts::PI / 180.0]];
        navigation_cov.state_sigma[3] = vec![[1.0, 2.5]];
        navigation_cov.state_sigma[0] = vec![[1.0, 12.0]];
        navigation_cov.state_sigma[18] = vec![[1.0, 0.004]];
        navigation_cov.car_euler_sigma[0] = vec![[1.0, std::f64::consts::PI / 90.0]];

        let traces = navigation_nonbias_sigma_traces(&navigation_cov);

        assert_eq!(traces.len(), 15);
        assert_eq!(traces[6].name, "Navigation attitude N sigma [deg]");
        assert_eq!(traces[3].name, "Navigation velocity N sigma [m/s]");
        assert_eq!(traces[0].name, "Navigation position N sigma [m]");
        assert!((traces[6].points[0][1] - 1.0).abs() < 1.0e-12);
        assert_eq!(traces[3].points[0][1], 2.5);
        assert_eq!(traces[0].points[0][1], 12.0);
        // Euler projections are extra display coordinates, never aliases for
        // the actual delay/height/rear-distance state slots 18..20.
        assert_eq!(traces[9].name, "Navigation GNSS/IMU delay sigma [s]");
        assert_eq!(traces[9].points[0][1], 0.004);
        assert_eq!(traces[12].name, "Navigation car attitude roll sigma [deg]");
        assert!((traces[12].points[0][1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn replay_exports_estimated_scalar_states_and_their_uncertainty() {
        let imu = (0..=20)
            .map(|i| GenericImuSample {
                t_s: f64::from(i) * 0.01,
                gyro_radps: [0.0; 3],
                accel_mps2: [0.0, 0.0, -9.80665],
            })
            .collect();
        let gnss = GenericGnssSample::from_numeric_row(&[
            0.02, 43.0, -79.0, 100.0, 6.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1,
        ])
        .unwrap();
        let replay = GenericReplayInput::new(imu, vec![gnss]);
        let mut config = FusionTuningConfig::default();
        config.initialization.delay_s = 0.125;
        config.initialization.antenna_height_m = 1.75;
        config.initialization.rear_axle_distance_m = 2.25;
        config.initialization.prior_std[18..21].copy_from_slice(&[0.2, 0.7, 0.8]);
        let data = build_generic_replay_plot_data_with_navigation_mount_seed(
            &replay,
            VisualizerMountMode::Manual,
            config,
            GnssOutageConfig::default(),
            Some([1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
        assert!(data.navigation_initialized);
        for (name, unit, initial, prior_sigma) in [
            ("GNSS/IMU delay", "s", 0.125, 0.2),
            ("antenna height", "m", 1.75, 0.7),
            ("rear-axle distance", "m", 2.25, 0.8),
        ] {
            let mean = data
                .trace_by_name(&format!("Navigation {name} [{unit}]"))
                .unwrap();
            let sigma = data
                .trace_by_name(&format!("Navigation {name} sigma [{unit}]"))
                .unwrap();
            assert_eq!(mean.points[0][0], 0.02);
            assert!((mean.points[0][1] - initial).abs() < 1e-6);
            assert!((sigma.points[0][1] - prior_sigma).abs() < 1e-6);
            assert_eq!(mean.points.len(), sigma.points.len());
            assert_eq!(mean.points.last().unwrap()[0], 0.2);
        }
    }

    #[test]
    fn trip_summary_conversion_preserves_counts_and_metrics() {
        let mut stats = TripStats::default();
        stats.update_motion(TripSample {
            t_s: 0.0,
            speed_mps: 0.0,
            forward_velocity_mps: 0.0,
            height_m: Some(10.0),
            height_frame_id: 0,
            longitudinal_accel_mps2: 0.0,
            lateral_accel_mps2: 0.0,
        });
        stats.update_motion(TripSample {
            t_s: 1.0,
            speed_mps: 10.0,
            forward_velocity_mps: -2.0,
            height_m: Some(12.0),
            height_frame_id: 0,
            longitudinal_accel_mps2: 3.0,
            lateral_accel_mps2: -4.0,
        });
        stats.record_event(TripEventKind::SpeedBump);
        stats.record_event(TripEventKind::HarshCornering);

        let summary =
            trip_summary_sample(stats.summary(), RoadRoughnessAnalyzer::default().estimate());

        assert_eq!(summary.sample_count, 2);
        assert_eq!(summary.events.speed_bumps, 1);
        assert_eq!(summary.events.harsh_cornering, 1);
        assert!(summary.distance_m > 0.0);
        assert!(summary.reverse_distance_m > 0.0);
        assert!(summary.elevation_gain_m > 0.0);
        assert!(summary.elevation_valid);
        assert_eq!(summary.elevation_gain_m, 2.0);
        assert_eq!(summary.peak_accel_mps2, 3.0);
        assert_eq!(summary.peak_lateral_accel_mps2, 4.0);
    }

    #[test]
    fn mount_quaternion_error_uses_final_reference_mount() {
        let final_ref = [2.0, -4.0, 6.0];
        let display_ref = q_cs_to_mount_rpy(legacy_reference_mount_rpy_to_q_cs(final_ref));
        let reference_mount = vec![
            GenericReferenceRpySample {
                t_s: 10.0,
                roll_deg: 0.0,
                pitch_deg: 0.0,
                yaw_deg: 0.0,
            },
            GenericReferenceRpySample {
                t_s: 20.0,
                roll_deg: final_ref[0],
                pitch_deg: final_ref[1],
                yaw_deg: final_ref[2],
            },
        ];
        let mut traces = vec![
            Trace {
                name: "Navigation mount roll [deg]".to_string(),
                points: vec![[10.0, display_ref.0], [20.0, display_ref.0]],
            },
            Trace {
                name: "Navigation mount pitch [deg]".to_string(),
                points: vec![[10.0, display_ref.1], [20.0, display_ref.1]],
            },
            Trace {
                name: "Navigation mount yaw [deg]".to_string(),
                points: vec![[10.0, display_ref.2], [20.0, display_ref.2]],
            },
        ];

        push_mount_quaternion_error_trace(
            &mut traces,
            "Navigation",
            "Navigation mount",
            final_reference_mount_rpy(&reference_mount),
        );

        let qerr = trace_by_name(&traces, "Navigation mount quaternion error [deg]").unwrap();
        assert_eq!(qerr.points.len(), 2);
        assert!(qerr.points.iter().all(|sample| sample[1].abs() < 1.0e-9));
    }
}

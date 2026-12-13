use anyhow::{Context, Result, bail};
use road_events::{
    HarshAccelConfig, HarshAccelDetector, HarshBrakeDetector, HarshCornerDetector,
    HarshCornerSample, HarshLongitudinalSample, HillConfig, HillDetector, HillKind, HillSample,
    ReverseConfig, ReverseDetector, ReverseSample, RoadRoughnessAnalyzer, RoadRoughnessEstimate,
    RoadRoughnessLevel, RoadRoughnessSample, SpeedBumpConfig, SpeedBumpDetector, SpeedBumpSample,
    TripEventKind, TripSample, TripStats, TripSummary,
};
use sensor_fusion::SensorFusion;
use sensor_fusion::ekf::UPDATE_DIAG_TYPES;

use crate::datasets::generic_replay::{
    GenericGnssSample, GenericImuSample, GenericReferenceMotionSample,
    GenericReferencePositionSample, GenericReferenceRpySample, fusion_gnss_sample,
    fusion_imu_sample, parse_reference_motion_csv_text,
};
use crate::eval::gnss_ins::{as_q64, quat_angle_deg, quat_conj, quat_mul, quat_rotate};
use crate::eval::replay::{ReplayEvent, for_each_event};
use crate::visualizer::math::{ecef_to_ned, lla_to_ecef, quat_rpy_deg};
use crate::visualizer::model::{
    HeadingSample, MapCursorSample, PlotData, RoadEventKind, RoadEventSample, RoadSegmentSample,
    StateContribution, StateCorrelation, Trace, TripEventCountsSample, TripSummarySample,
    UpdateInspectorSample, VisualizerMountMode, time_gap_limit_from_steps,
};
use crate::visualizer::pipeline::reference::{
    final_reference_mount_rpy, mount_series_from_legacy_samples, reference_mount_seed_q_cs,
    reference_rpy_at, rpy_series_from_samples,
};
use crate::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};

pub use crate::visualizer::pipeline::reference::{
    legacy_reference_mount_rpy_to_q_cs, mount_rpy_to_q_cs, q_cs_to_legacy_reference_mount_rpy,
    q_cs_to_mount_rpy,
};

const DIAG_CAR_VEL_Y: usize = 4;
const DIAG_CAR_VEL_Z: usize = 5;
const NHC_DIAG_TYPES: [(usize, &str); 2] = [(DIAG_CAR_VEL_Y, "NHC Y"), (DIAG_CAR_VEL_Z, "NHC Z")];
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

    fn configure_fusion(&self, fusion: &mut SensorFusion) {
        apply_fusion_config(fusion, self.filter_cfg);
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
            &mut data.ekf_cmp_pos,
            &mut data.ekf_cmp_vel,
            &mut data.ekf_cmp_att,
            &mut data.ekf_correction_gyro,
            &mut data.ekf_correction_accel,
            &mut data.ekf_cov_correction,
            &mut data.ekf_cov_navigation,
            &mut data.ekf_mount_sigma,
            &mut data.ekf_misalignment,
        ] {
            for trace in group {
                if trace.points.is_empty()
                    || !(trace.name.starts_with("EKF ") || trace.name.starts_with("Raw IMU "))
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
) -> PlotData {
    build_generic_replay_plot_data_impl(replay, mount_mode, filter_cfg, gnss_outages, None, None)
}

pub fn build_generic_replay_plot_data_with_ekf_mount_seed(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    ekf_mount_seed_q_cs: Option<[f32; 4]>,
) -> PlotData {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        None,
        ekf_mount_seed_q_cs,
    )
}

pub fn build_generic_replay_plot_data_with_progress(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: &mut dyn FnMut(GenericReplayProgress),
) -> PlotData {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        Some(progress),
        None,
    )
}

pub fn build_generic_replay_plot_data_with_progress_and_ekf_mount_seed(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: &mut dyn FnMut(GenericReplayProgress),
    ekf_mount_seed_q_cs: Option<[f32; 4]>,
) -> PlotData {
    build_generic_replay_plot_data_impl(
        replay,
        mount_mode,
        filter_cfg,
        gnss_outages,
        Some(progress),
        ekf_mount_seed_q_cs,
    )
}

fn build_generic_replay_plot_data_impl(
    replay: &GenericReplayInput,
    mount_mode: VisualizerMountMode,
    filter_cfg: FusionTuningConfig,
    gnss_outages: GnssOutageConfig,
    progress: Option<&mut dyn FnMut(GenericReplayProgress)>,
    ekf_mount_seed_q_cs: Option<[f32; 4]>,
) -> PlotData {
    let mut progress = GenericProgressReporter::new(replay, progress);
    let ctx = GenericReplayRunContext::new(replay, filter_cfg, mount_mode, gnss_outages);
    let mut fusion = SensorFusion::new();
    ctx.configure_fusion(&mut fusion);
    if let Some(seed_q_cs) = ekf_mount_seed_q_cs.or_else(|| ctx.reference_mount_seed_q_cs()) {
        fusion.set_misalignment(seed_q_cs);
    }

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
            yaw_deg: heading_deg_from_sample(sample.heading_rad, sample.vel_ned_mps),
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

    let mut ekf_pos_n = Vec::new();
    let mut ekf_pos_e = Vec::new();
    let mut ekf_pos_d = Vec::new();
    let mut ekf_vel_n = Vec::new();
    let mut ekf_vel_e = Vec::new();
    let mut ekf_vel_d = Vec::new();
    let mut ekf_roll = Vec::new();
    let mut ekf_pitch = Vec::new();
    let mut ekf_yaw = Vec::new();
    let mut ekf_mount_roll = Vec::new();
    let mut ekf_mount_pitch = Vec::new();
    let mut ekf_mount_yaw = Vec::new();
    let mut ekf_b_wx = Vec::new();
    let mut ekf_b_wy = Vec::new();
    let mut ekf_b_wz = Vec::new();
    let mut ekf_b_fx = Vec::new();
    let mut ekf_b_fy = Vec::new();
    let mut ekf_b_fz = Vec::new();
    let mut ekf_motion_gyro: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut ekf_motion_accel: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut ekf_cov: [Vec<[f64; 2]>; 24] = std::array::from_fn(|_| Vec::new());
    let mut ekf_mount_dx: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut ekf_nhc_mount_dx: [Vec<[f64; 2]>; 6] = std::array::from_fn(|_| Vec::new());
    let mut ekf_nhc_innovation: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut ekf_nhc_nis: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut ekf_nhc_h_mount_norm: [Vec<[f64; 2]>; 2] = std::array::from_fn(|_| Vec::new());
    let mut update_inspector = Vec::new();
    let mut last_ekf_update_count = 0u32;
    let mut last_ekf_type_counts = [0u32; UPDATE_DIAG_TYPES];
    let mut ekf_map = Vec::new();
    let mut ekf_outage_map = Vec::new();
    let mut ekf_heading = Vec::new();
    let mut mount_ready_marker = Vec::new();
    let mut ekf_init_marker = Vec::new();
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

    for_each_event(&replay.imu, &replay.gnss, |event| match event {
        ReplayEvent::Imu(index, sample) => {
            progress.report_stage(0.0, 0.55, sample.t_s);
            let _ = fusion.process_imu(fusion_imu_sample(*sample));
            if let Some(trip_sample) =
                trip_stats_sample(sample.t_s, sample, &fusion, latest_gnss_height_m)
            {
                trip_stats.update_motion(trip_sample);
            }
            if let Some(detector_sample) =
                speed_bump_detector_sample(sample.t_s, sample, &fusion, ref_gnss)
            {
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
                if let Some(update) = roughness_analyzer.update_with_events(RoadRoughnessSample {
                    t_s: detector_sample.t_s,
                    speed_mps: detector_sample.speed_mps,
                    vertical_accel_mps2: detector_sample.vertical_accel_mps2,
                }) {
                    let estimate = update.estimate;
                    roughness_rms.push([estimate.t_s as f64, estimate.roughness_rms_mps2 as f64]);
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
                if let Some(reverse_sample) = reverse_detector_sample(sample.t_s, &fusion)
                    && let Some(event) = reverse_detector.update(reverse_sample)
                {
                    trip_stats.record_event(TripEventKind::Reverse);
                    road_segments.push(reverse_segment_sample(event));
                }
                if let Some(longitudinal_sample) = harsh_longitudinal_sample(sample.t_s, &fusion) {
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
                }
                if let Some((corner_sample, yaw_rate_radps)) =
                    harsh_corner_sample(sample.t_s, sample, &fusion)
                {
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
            }
            if !output_sampling.keep_imu(index, imu_total) {
                return;
            }
            raw_gyro_x.push([sample.t_s, sample.gyro_radps[0].to_degrees()]);
            raw_gyro_y.push([sample.t_s, sample.gyro_radps[1].to_degrees()]);
            raw_gyro_z.push([sample.t_s, sample.gyro_radps[2].to_degrees()]);
            raw_accel_x.push([sample.t_s, sample.accel_mps2[0]]);
            raw_accel_y.push([sample.t_s, sample.accel_mps2[1]]);
            raw_accel_z.push([sample.t_s, sample.accel_mps2[2]]);
            append_ekf_motion_sample(
                sample.t_s,
                sample,
                &fusion,
                &mut ekf_motion_gyro,
                &mut ekf_motion_accel,
            );
            append_ekf_sample(
                sample.t_s,
                &fusion,
                ref_gnss,
                ref_ecef,
                &mut ekf_pos_n,
                &mut ekf_pos_e,
                &mut ekf_pos_d,
                &mut ekf_vel_n,
                &mut ekf_vel_e,
                &mut ekf_vel_d,
                &mut ekf_roll,
                &mut ekf_pitch,
                &mut ekf_yaw,
                &mut ekf_mount_roll,
                &mut ekf_mount_pitch,
                &mut ekf_mount_yaw,
                &mut ekf_b_wx,
                &mut ekf_b_wy,
                &mut ekf_b_wz,
                &mut ekf_b_fx,
                &mut ekf_b_fy,
                &mut ekf_b_fz,
                &mut ekf_cov,
                &mut ekf_mount_dx,
                &mut last_ekf_update_count,
                &mut ekf_nhc_mount_dx,
                &mut ekf_nhc_innovation,
                &mut ekf_nhc_nis,
                &mut ekf_nhc_h_mount_norm,
                &mut update_inspector,
                &mut last_ekf_type_counts,
                &mut ekf_map,
                &mut ekf_outage_map,
                &mut ekf_heading,
                &mut map_cursor,
                in_outage(sample.t_s, &outage_windows),
            );
        }
        ReplayEvent::Gnss(_, sample) => {
            progress.report_stage(0.0, 0.55, sample.t_s);
            if !in_outage(sample.t_s, &outage_windows) {
                latest_gnss_height_m = gnss_height_from_fixed_ned(sample, ref_gnss, ref_ecef);
                let update = fusion.process_gnss(fusion_gnss_sample(*sample));
                if update.mount_ready_changed && update.mount_ready {
                    mount_ready_marker.push([sample.t_s, 0.0]);
                }
                if update.navigation_started && update.navigation_usable {
                    ekf_init_marker.push([sample.t_s, 0.0]);
                }
            }
        }
    });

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
        ekf_cmp_pos: vec![
            Trace {
                name: "GNSS posN [m]".to_string(),
                points: gnss_pos_n,
            },
            Trace {
                name: "EKF posN [m]".to_string(),
                points: ekf_pos_n,
            },
            Trace {
                name: "GNSS posE [m]".to_string(),
                points: gnss_pos_e,
            },
            Trace {
                name: "EKF posE [m]".to_string(),
                points: ekf_pos_e,
            },
            Trace {
                name: "GNSS posD [m]".to_string(),
                points: gnss_pos_d,
            },
            Trace {
                name: "EKF posD [m]".to_string(),
                points: ekf_pos_d,
            },
        ],
        ekf_cmp_vel: vec![
            Trace {
                name: "GNSS velN [m/s]".to_string(),
                points: gnss_vel_n,
            },
            Trace {
                name: "Reference velN [m/s]".to_string(),
                points: reference_vel_n.clone(),
            },
            Trace {
                name: "EKF velN [m/s]".to_string(),
                points: ekf_vel_n,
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
                name: "EKF velE [m/s]".to_string(),
                points: ekf_vel_e,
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
                name: "EKF velD [m/s]".to_string(),
                points: ekf_vel_d,
            },
        ],
        ekf_cmp_att: vec![
            Trace {
                name: "EKF roll [deg]".to_string(),
                points: ekf_roll,
            },
            Trace {
                name: "EKF pitch [deg]".to_string(),
                points: ekf_pitch,
            },
            Trace {
                name: "EKF yaw [deg]".to_string(),
                points: ekf_yaw,
            },
            Trace {
                name: "mount ready".to_string(),
                points: mount_ready_marker,
            },
            Trace {
                name: "ekf initialized".to_string(),
                points: ekf_init_marker,
            },
        ],
        vehicle_motion_gyro: axis_traces_deg_per_s("EKF angular velocity", ekf_motion_gyro),
        vehicle_motion_accel: axis_traces_mps2("EKF linear acceleration", ekf_motion_accel),
        ekf_correction_gyro: vec![
            Trace {
                name: "EKF gyro correction X [deg/s]".to_string(),
                points: ekf_b_wx,
            },
            Trace {
                name: "EKF gyro correction Y [deg/s]".to_string(),
                points: ekf_b_wy,
            },
            Trace {
                name: "EKF gyro correction Z [deg/s]".to_string(),
                points: ekf_b_wz,
            },
        ],
        ekf_correction_accel: vec![
            Trace {
                name: "EKF accel correction X [m/s^2]".to_string(),
                points: ekf_b_fx,
            },
            Trace {
                name: "EKF accel correction Y [m/s^2]".to_string(),
                points: ekf_b_fy,
            },
            Trace {
                name: "EKF accel correction Z [m/s^2]".to_string(),
                points: ekf_b_fz,
            },
        ],
        ekf_meas_gyro: vec![
            Trace {
                name: "EKF raw IMU gyro X [deg/s]".to_string(),
                points: raw_gyro_x.clone(),
            },
            Trace {
                name: "EKF raw IMU gyro Y [deg/s]".to_string(),
                points: raw_gyro_y.clone(),
            },
            Trace {
                name: "EKF raw IMU gyro Z [deg/s]".to_string(),
                points: raw_gyro_z.clone(),
            },
        ],
        ekf_meas_accel: vec![
            Trace {
                name: "EKF raw IMU accel X [m/s^2]".to_string(),
                points: raw_accel_x.clone(),
            },
            Trace {
                name: "EKF raw IMU accel Y [m/s^2]".to_string(),
                points: raw_accel_y.clone(),
            },
            Trace {
                name: "EKF raw IMU accel Z [m/s^2]".to_string(),
                points: raw_accel_z.clone(),
            },
        ],
        ekf_cov_correction: vec![
            Trace {
                name: "EKF accel correction sigma X [m/s^2]".to_string(),
                points: ekf_cov[9].clone(),
            },
            Trace {
                name: "EKF accel correction sigma Y [m/s^2]".to_string(),
                points: ekf_cov[10].clone(),
            },
            Trace {
                name: "EKF accel correction sigma Z [m/s^2]".to_string(),
                points: ekf_cov[11].clone(),
            },
            Trace {
                name: "EKF gyro correction sigma X [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[12]),
            },
            Trace {
                name: "EKF gyro correction sigma Y [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[13]),
            },
            Trace {
                name: "EKF gyro correction sigma Z [deg/s]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[14]),
            },
        ],
        ekf_cov_navigation: ekf_navigation_sigma_traces(&ekf_cov),
        ekf_mount_sigma: vec![
            Trace {
                name: "EKF mount psi_c X sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[15]),
            },
            Trace {
                name: "EKF mount psi_c Y sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[16]),
            },
            Trace {
                name: "EKF mount psi_c Z sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[17]),
            },
            Trace {
                name: "EKF mount roll sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[21]),
            },
            Trace {
                name: "EKF mount pitch sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[22]),
            },
            Trace {
                name: "EKF mount yaw sigma [deg]".to_string(),
                points: sigma_rad_points_to_deg(&ekf_cov[23]),
            },
        ],
        ekf_mount_dx: ["X", "Y", "Z"]
            .into_iter()
            .zip(ekf_mount_dx)
            .map(|(axis, points)| Trace {
                name: format!("EKF mount psi_c {axis} correction [deg/update]"),
                points,
            })
            .collect(),
        ekf_nhc_mount_dx: ekf_nhc_mount_dx_traces(&ekf_nhc_mount_dx),
        ekf_nhc_innovation: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("EKF {label} innovation [m/s]"),
                points: ekf_nhc_innovation[i].clone(),
            })
            .collect(),
        ekf_nhc_nis: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("EKF {label} NIS"),
                points: ekf_nhc_nis[i].clone(),
            })
            .collect(),
        ekf_nhc_h_mount_norm: NHC_DIAG_TYPES
            .into_iter()
            .enumerate()
            .map(|(i, (_, label))| Trace {
                name: format!("EKF {label} mount H norm"),
                points: ekf_nhc_h_mount_norm[i].clone(),
            })
            .collect(),
        ekf_misalignment: vec![
            Trace {
                name: "EKF mount roll [deg]".to_string(),
                points: ekf_mount_roll,
            },
            Trace {
                name: "EKF mount pitch [deg]".to_string(),
                points: ekf_mount_pitch,
            },
            Trace {
                name: "EKF mount yaw [deg]".to_string(),
                points: ekf_mount_yaw,
            },
        ],
        ekf_map: vec![
            Trace {
                name: "GNSS-only path (lon,lat)".to_string(),
                points: gnss_map,
            },
            Trace {
                name: "Reference fused path (lon,lat)".to_string(),
                points: reference_position_map,
            },
            Trace {
                name: "EKF path (lon,lat)".to_string(),
                points: ekf_map,
            },
            Trace {
                name: "EKF path during GNSS outage (lon,lat)".to_string(),
                points: ekf_outage_map,
            },
        ],
        road_events,
        road_segments,
        trip_summary: trip_summary_sample(trip_stats.summary(), roughness_analyzer.estimate()),
        map_cursor,
        ekf_map_heading: ekf_heading,
        update_inspector,
        ..PlotData::default()
    };
    populate_ekf_bump_pitch_speed(&mut data);
    populate_ekf_bump_diagnostics(
        &mut data,
        bump_pitch_hpf,
        bump_pitch_noise,
        bump_vertical_accel_hpf,
        bump_vertical_accel_noise,
    );
    populate_ekf_road_roughness(
        &mut data,
        roughness_rms,
        roughness_bandpass,
        roughness_level,
    );
    populate_ekf_road_event_motion(&mut data, &road_event_motion);
    add_auxiliary_generic_traces_impl(&mut data, &ctx, None, None, &mut progress);
    output_sampling.preserve_imu_gaps(&mut data);
    progress.complete();
    data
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
    progress: &mut GenericProgressReporter<'_>,
) {
    let replay = ctx.replay;
    let reference_mount_series = mount_series_from_legacy_samples(&replay.reference_mount);
    let reference_mount_final_rpy_deg =
        reference_mount_rpy_deg.or_else(|| final_reference_mount_rpy(&replay.reference_mount));
    let reference_attitude_series =
        reference_attitude_rpy.or_else(|| rpy_series_from_samples(&replay.reference_attitude));
    populate_align_traces(
        data,
        ctx,
        reference_mount_rpy_deg,
        replay.reference_mount.as_slice(),
        progress,
    );
    populate_ekf_bump_pitch_speed(data);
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
        data.ekf_cmp_att.extend(traces);
    }
    if let Some(reference) = reference_mount_series {
        push_mount_quaternion_error_trace(
            &mut data.ekf_misalignment,
            "EKF",
            "EKF mount",
            reference_mount_final_rpy_deg,
        );
        push_mount_quaternion_error_trace(
            &mut data.align_cmp_att,
            "Align",
            "Align",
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
        data.ekf_misalignment.extend(traces);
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

fn populate_align_traces(
    data: &mut PlotData,
    ctx: &GenericReplayRunContext<'_>,
    reference_mount_rpy_deg: Option<[f64; 3]>,
    reference_mount_series: &[GenericReferenceRpySample],
    progress: &mut GenericProgressReporter<'_>,
) {
    let replay = ctx.replay;
    let mut fusion = SensorFusion::new();
    ctx.configure_fusion(&mut fusion);

    let mut align_roll = Vec::new();
    let mut align_pitch = Vec::new();
    let mut align_yaw = Vec::new();
    let mut ref_roll = Vec::new();
    let mut ref_pitch = Vec::new();
    let mut ref_yaw = Vec::new();
    let mut axis_roll_err = Vec::new();
    let mut axis_pitch_err = Vec::new();
    let mut axis_yaw_err = Vec::new();
    let mut speed_mid = Vec::new();
    let mut gyro_norm = Vec::new();
    let mut accel_norm = Vec::new();
    let mut horiz_angle = Vec::new();
    let mut gnss_accel = Vec::new();
    let mut imu_accel = Vec::new();
    let mut horiz_valid = Vec::new();
    let mut turn_valid = Vec::new();
    let mut coarse_ready = Vec::new();
    let mut horiz_roll = Vec::new();
    let mut horiz_pitch = Vec::new();
    let mut horiz_yaw = Vec::new();
    let mut turn_roll = Vec::new();
    let mut turn_pitch = Vec::new();
    let mut cov_roll = Vec::new();
    let mut cov_pitch = Vec::new();
    let mut cov_yaw = Vec::new();
    let mut euler_cov: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| Vec::new());

    for_each_event(&replay.imu, &replay.gnss, |event| match event {
        ReplayEvent::Imu(_, sample) => {
            progress.report_stage(0.55, 0.17, sample.t_s);
            let _ = fusion.process_imu(fusion_imu_sample(*sample));
        }
        ReplayEvent::Gnss(_, sample) => {
            progress.report_stage(0.55, 0.17, sample.t_s);
            let _ = fusion.process_gnss(fusion_gnss_sample(*sample));
            let Some(debug) = fusion.align_debug() else {
                return;
            };
            let t = sample.t_s;
            if align_roll.last().is_some_and(|p: &[f64; 2]| p[0] == t) {
                return;
            }
            let Some(align) = fusion.align() else {
                return;
            };
            let (r, p, y) = q_cs_to_mount_rpy(as_q64(align.mount_quaternion()));
            align_roll.push([t, r]);
            align_pitch.push([t, p]);
            align_yaw.push([t, y]);
            let reference =
                reference_mount_rpy_deg.or_else(|| reference_rpy_at(reference_mount_series, t));
            if let Some(reference) = reference {
                let (r_ref, p_ref, y_ref) =
                    q_cs_to_mount_rpy(legacy_reference_mount_rpy_to_q_cs(reference));
                let reference = [r_ref, p_ref, y_ref];
                ref_roll.push([t, reference[0]]);
                ref_pitch.push([t, reference[1]]);
                ref_yaw.push([t, reference[2]]);
                axis_roll_err.push([t, wrap_deg(r - reference[0])]);
                axis_pitch_err.push([t, wrap_deg(p - reference[1])]);
                axis_yaw_err.push([t, wrap_deg(y - reference[2])]);
            }

            let window = debug.window;
            let trace = debug.trace;
            let speed = 0.5
                * (window.gnss_vel_prev_n[0].hypot(window.gnss_vel_prev_n[1])
                    + window.gnss_vel_curr_n[0].hypot(window.gnss_vel_curr_n[1]))
                    as f64;
            speed_mid.push([t, speed]);
            gyro_norm.push([t, vec3_norm_f32(window.mean_gyro_s) as f64]);
            accel_norm.push([t, vec3_norm_f32(window.mean_specific_force_s) as f64]);
            if let Some(v) = trace.horiz_angle_err_rad {
                horiz_angle.push([t, (v as f64).to_degrees()]);
            }
            if let Some(v) = trace.horiz_gnss_norm_mps2 {
                gnss_accel.push([t, v as f64]);
            }
            if let Some(v) = trace.horiz_imu_norm_mps2 {
                imu_accel.push([t, v as f64]);
            }
            horiz_valid.push([t, f64::from(trace.horiz_accel_valid)]);
            turn_valid.push([t, f64::from(trace.turn_gyro_valid)]);
            coarse_ready.push([t, f64::from(trace.coarse_alignment_ready)]);
            let horiz = local_update_correction_deg(trace.q_start, trace.after_horiz_accel);
            horiz_roll.push([t, horiz[0]]);
            horiz_pitch.push([t, horiz[1]]);
            horiz_yaw.push([t, horiz[2]]);
            let turn = local_update_correction_deg(
                trace.after_horiz_accel.unwrap_or(trace.q_start),
                trace.after_turn_gyro,
            );
            turn_roll.push([t, turn[0]]);
            turn_pitch.push([t, turn[1]]);
            let sigma_deg = align.sigma_deg();
            cov_roll.push([t, sigma_deg[0] as f64]);
            cov_pitch.push([t, sigma_deg[1] as f64]);
            cov_yaw.push([t, sigma_deg[2] as f64]);
            let euler_sigma = euler_sigma_rad(
                [r, p, y],
                align.covariance_car(),
                EulerErrorFrame::Destination,
            );
            for axis in 0..3 {
                euler_cov[axis].push([t, euler_sigma[axis].to_degrees()]);
            }
        }
    });

    data.align_cmp_att = vec![
        Trace {
            name: "Align roll [deg]".to_string(),
            points: align_roll,
        },
        Trace {
            name: "Align pitch [deg]".to_string(),
            points: align_pitch,
        },
        Trace {
            name: "Align yaw [deg]".to_string(),
            points: align_yaw,
        },
    ];
    if !ref_roll.is_empty() {
        data.align_cmp_att.extend([
            Trace {
                name: "Reference mount roll [deg]".to_string(),
                points: ref_roll,
            },
            Trace {
                name: "Reference mount pitch [deg]".to_string(),
                points: ref_pitch,
            },
            Trace {
                name: "Reference mount yaw [deg]".to_string(),
                points: ref_yaw,
            },
        ]);
        data.align_axis_err = vec![
            Trace {
                name: "Align roll error [deg]".to_string(),
                points: axis_roll_err,
            },
            Trace {
                name: "Align pitch error [deg]".to_string(),
                points: axis_pitch_err,
            },
            Trace {
                name: "Align yaw error [deg]".to_string(),
                points: axis_yaw_err,
            },
        ];
    }
    data.align_res_vel = vec![
        Trace {
            name: "Window mean speed [m/s]".to_string(),
            points: speed_mid,
        },
        Trace {
            name: "Mean gyro norm [rad/s]".to_string(),
            points: gyro_norm,
        },
        Trace {
            name: "Mean accel norm [m/s^2]".to_string(),
            points: accel_norm,
        },
        Trace {
            name: "Horizontal yaw innovation [deg]".to_string(),
            points: horiz_angle,
        },
        Trace {
            name: "GNSS horizontal accel norm [m/s^2]".to_string(),
            points: gnss_accel,
        },
        Trace {
            name: "IMU horizontal accel norm [m/s^2]".to_string(),
            points: imu_accel,
        },
    ];
    data.align_flags = vec![
        Trace {
            name: "horizontal yaw observation accepted".to_string(),
            points: horiz_valid,
        },
        Trace {
            name: "turn gyro NHC observation accepted".to_string(),
            points: turn_valid,
        },
        Trace {
            name: "coarse alignment ready".to_string(),
            points: coarse_ready,
        },
    ];
    data.align_roll_contrib = vec![
        Trace {
            name: "horizontal accel car psi_c X correction [deg]".to_string(),
            points: horiz_roll,
        },
        Trace {
            name: "turn gyro NHC car psi_c X correction [deg]".to_string(),
            points: turn_roll,
        },
    ];
    data.align_pitch_contrib = vec![
        Trace {
            name: "horizontal accel car psi_c Y correction [deg]".to_string(),
            points: horiz_pitch,
        },
        Trace {
            name: "turn gyro NHC car psi_c Y correction [deg]".to_string(),
            points: turn_pitch,
        },
    ];
    data.align_yaw_contrib = vec![Trace {
        name: "horizontal accel car psi_c Z correction [deg]".to_string(),
        points: horiz_yaw,
    }];
    data.align_cov = vec![
        Trace {
            name: "Align psi_c X sigma [deg]".to_string(),
            points: cov_roll,
        },
        Trace {
            name: "Align psi_c Y sigma [deg]".to_string(),
            points: cov_pitch,
        },
        Trace {
            name: "Align psi_c Z sigma [deg]".to_string(),
            points: cov_yaw,
        },
    ];
    data.align_cov
        .extend(
            ["roll", "pitch", "yaw"]
                .into_iter()
                .zip(euler_cov)
                .map(|(axis, points)| Trace {
                    name: format!("Align mount {axis} sigma [deg]"),
                    points,
                }),
        );
}

fn populate_ekf_bump_pitch_speed(data: &mut PlotData) {
    if !data.ekf_bump_pitch_speed.is_empty() {
        return;
    }
    let pitch = data
        .ekf_cmp_att
        .iter()
        .find(|t| t.name.to_ascii_lowercase().contains("pitch"))
        .map(|t| t.points.clone())
        .unwrap_or_default();
    let speed = data
        .speed
        .first()
        .map(|t| t.points.clone())
        .unwrap_or_default();
    data.ekf_bump_pitch_speed = vec![
        Trace {
            name: "EKF pitch [deg]".to_string(),
            points: pitch.clone(),
        },
        Trace {
            name: "EKF vehicle speed [m/s]".to_string(),
            points: speed,
        },
    ];
}

fn populate_ekf_bump_diagnostics(
    data: &mut PlotData,
    pitch_hpf: Vec<[f64; 2]>,
    pitch_noise: Vec<[f64; 2]>,
    vertical_accel_hpf: Vec<[f64; 2]>,
    vertical_accel_noise: Vec<[f64; 2]>,
) {
    data.ekf_bump_diag = vec![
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

fn populate_ekf_road_roughness(
    data: &mut PlotData,
    rms: Vec<[f64; 2]>,
    bandpass: Vec<[f64; 2]>,
    level: Vec<[f64; 2]>,
) {
    data.ekf_road_roughness = vec![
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

fn populate_ekf_road_event_motion(data: &mut PlotData, motion: &RoadEventMotionTraces) {
    data.ekf_road_event_motion = vec![
        Trace {
            name: "Event vehicle pitch [deg]".to_string(),
            points: motion.pitch_deg.clone(),
        },
        Trace {
            name: "Event forward velocity [m/s]".to_string(),
            points: motion.forward_velocity_mps.clone(),
        },
        Trace {
            name: "Event speed [m/s]".to_string(),
            points: motion.speed_mps.clone(),
        },
        Trace {
            name: "Event longitudinal accel raw [m/s^2]".to_string(),
            points: motion.longitudinal_accel_raw_mps2.clone(),
        },
        Trace {
            name: "Event longitudinal accel EMA [m/s^2]".to_string(),
            points: motion.longitudinal_accel_mps2.clone(),
        },
        Trace {
            name: "Event yaw rate [deg/s]".to_string(),
            points: motion.yaw_rate_dps.clone(),
        },
        Trace {
            name: "Event lateral accel [m/s^2]".to_string(),
            points: motion.lateral_accel_mps2.clone(),
        },
        Trace {
            name: "Event roughness RMS [m/s^2]".to_string(),
            points: motion.roughness_rms_mps2.clone(),
        },
        Trace {
            name: "Event vertical bandpass [m/s^2]".to_string(),
            points: motion.roughness_vertical_bandpass_mps2.clone(),
        },
    ];
}

fn ekf_nhc_mount_dx_traces(points: &[Vec<[f64; 2]>; 6]) -> Vec<Trace> {
    let mut traces = Vec::with_capacity(6);
    for (diag_i, (_, label)) in NHC_DIAG_TYPES.iter().copied().enumerate() {
        for (axis_i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
            traces.push(Trace {
                name: format!("EKF {label} mount psi_c {axis} correction [deg/update]"),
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

fn append_ekf_motion_sample(
    t_s: f64,
    sample: &GenericImuSample,
    fusion: &SensorFusion,
    gyro: &mut [Vec<[f64; 2]>; 3],
    accel: &mut [Vec<[f64; 2]>; 3],
) {
    let Some(ekf) = fusion.ekf() else {
        push_motion_triplet(t_s, [0.0; 3], gyro);
        push_motion_triplet(t_s, [0.0; 3], accel);
        return;
    };
    let (gyro_vehicle, accel_vehicle) = ekf_car_motion(sample, ekf);
    push_motion_triplet(t_s, gyro_vehicle.map(f64::to_degrees), gyro);
    push_motion_triplet(t_s, accel_vehicle, accel);
}

fn ekf_car_motion(
    sample: &GenericImuSample,
    ekf: &sensor_fusion::ekf::State,
) -> ([f64; 3], [f64; 3]) {
    let (gyro_car, specific_force_car) = car_motion_inputs(sample, ekf);
    let acceleration_car =
        gravity_compensate_car_accel(ekf_car_attitude_q(ekf), specific_force_car);
    (gyro_car, acceleration_car)
}

/// Corrected angular rate and specific force in car axes, before adding gravity.
fn car_motion_inputs(
    sample: &GenericImuSample,
    ekf: &sensor_fusion::ekf::State,
) -> ([f64; 3], [f64; 3]) {
    let n = &ekf.nominal;
    let q_cs = [
        n.q_cs0 as f64,
        n.q_cs1 as f64,
        n.q_cs2 as f64,
        n.q_cs3 as f64,
    ];
    let gyro_sensor = [
        sample.gyro_radps[0] + n.b_wx as f64,
        sample.gyro_radps[1] + n.b_wy as f64,
        sample.gyro_radps[2] + n.b_wz as f64,
    ];
    let specific_force_sensor = [
        sample.accel_mps2[0] + n.b_fx as f64,
        sample.accel_mps2[1] + n.b_fy as f64,
        sample.accel_mps2[2] + n.b_fz as f64,
    ];
    (
        rotate_sensor_to_car(q_cs, gyro_sensor),
        rotate_sensor_to_car(q_cs, specific_force_sensor),
    )
}

fn speed_bump_detector_sample(
    t_s: f64,
    sample: &GenericImuSample,
    fusion: &SensorFusion,
    ref_gnss: Option<GenericGnssSample>,
) -> Option<SpeedBumpSample> {
    let ekf = fusion.ekf()?;
    let (_, accel_vehicle) = ekf_car_motion(sample, ekf);
    let display_vel = ekf_display_velocity_ned(fusion, ekf, ref_gnss);
    let q_car = ekf_car_attitude_q(ekf);
    let (_, pitch_deg, _) = quat_rpy_deg(
        q_car[0] as f32,
        q_car[1] as f32,
        q_car[2] as f32,
        q_car[3] as f32,
    );
    Some(SpeedBumpSample {
        t_s: t_s as f32,
        speed_mps: display_vel[0].hypot(display_vel[1]) as f32,
        pitch_deg: pitch_deg as f32,
        vertical_accel_mps2: accel_vehicle[2] as f32,
    })
}

fn trip_stats_sample(
    t_s: f64,
    sample: &GenericImuSample,
    fusion: &SensorFusion,
    gnss_height_m: Option<f32>,
) -> Option<TripSample> {
    let ekf = fusion.ekf()?;
    let velocity_vehicle = ekf_car_velocity(ekf);
    let (_, specific_force_car) = car_motion_inputs(sample, ekf);
    let acceleration_car =
        gravity_compensate_car_accel(ekf_car_attitude_q(ekf), specific_force_car);
    Some(TripSample {
        t_s: t_s as f32,
        speed_mps: velocity_vehicle[0].hypot(velocity_vehicle[1]) as f32,
        forward_velocity_mps: velocity_vehicle[0] as f32,
        height_m: gnss_height_m,
        height_frame_id: 0,
        longitudinal_accel_mps2: acceleration_car[0] as f32,
        lateral_accel_mps2: specific_force_car[1] as f32,
    })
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

fn reverse_detector_sample(t_s: f64, fusion: &SensorFusion) -> Option<ReverseSample> {
    let ekf = fusion.ekf()?;
    let velocity_vehicle = ekf_car_velocity(ekf);
    Some(ReverseSample {
        t_s: t_s as f32,
        forward_velocity_mps: velocity_vehicle[0] as f32,
    })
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

fn harsh_longitudinal_sample(t_s: f64, fusion: &SensorFusion) -> Option<HarshLongitudinalSample> {
    let ekf = fusion.ekf()?;
    let velocity_vehicle = ekf_car_velocity(ekf);
    Some(HarshLongitudinalSample {
        t_s: t_s as f32,
        forward_velocity_mps: velocity_vehicle[0] as f32,
    })
}

fn harsh_corner_sample(
    t_s: f64,
    sample: &GenericImuSample,
    fusion: &SensorFusion,
) -> Option<(HarshCornerSample, f32)> {
    let ekf = fusion.ekf()?;
    let velocity_vehicle = ekf_car_velocity(ekf);
    let (gyro_car, specific_force_car) = car_motion_inputs(sample, ekf);
    Some((
        HarshCornerSample {
            t_s: t_s as f32,
            speed_mps: velocity_vehicle[0].hypot(velocity_vehicle[1]) as f32,
            lateral_accel_mps2: specific_force_car[1] as f32,
        },
        gyro_car[2] as f32,
    ))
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

fn ekf_car_velocity(ekf: &sensor_fusion::ekf::State) -> [f64; 3] {
    let q_car_to_ned = ekf_car_attitude_q(ekf);
    let velocity_ned = [
        ekf.nominal.vn as f64,
        ekf.nominal.ve as f64,
        ekf.nominal.vd as f64,
    ];
    quat_rotate(quat_conj(q_car_to_ned), velocity_ned)
}

fn rotate_sensor_to_car(q_cs: [f64; 4], value_sensor: [f64; 3]) -> [f64; 3] {
    quat_rotate(q_cs, value_sensor)
}

fn gravity_compensate_car_accel(q_car_to_ned: [f64; 4], specific_force_car: [f64; 3]) -> [f64; 3] {
    let gravity_car = quat_rotate(quat_conj(q_car_to_ned), [0.0, 0.0, STANDARD_GRAVITY_MPS2]);
    [
        specific_force_car[0] + gravity_car[0],
        specific_force_car[1] + gravity_car[1],
        specific_force_car[2] + gravity_car[2],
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
fn append_ekf_sample(
    t_s: f64,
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
    b_wx: &mut Vec<[f64; 2]>,
    b_wy: &mut Vec<[f64; 2]>,
    b_wz: &mut Vec<[f64; 2]>,
    accel_correction_x: &mut Vec<[f64; 2]>,
    accel_correction_y: &mut Vec<[f64; 2]>,
    accel_correction_z: &mut Vec<[f64; 2]>,
    cov: &mut [Vec<[f64; 2]>; 24],
    mount_dx: &mut [Vec<[f64; 2]>; 3],
    last_update_count: &mut u32,
    nhc_mount_dx: &mut [Vec<[f64; 2]>; 6],
    nhc_innovation: &mut [Vec<[f64; 2]>; 2],
    nhc_nis: &mut [Vec<[f64; 2]>; 2],
    nhc_h_mount_norm: &mut [Vec<[f64; 2]>; 2],
    update_inspector: &mut Vec<UpdateInspectorSample>,
    last_type_counts: &mut [u32; UPDATE_DIAG_TYPES],
    map: &mut Vec<[f64; 2]>,
    outage_map: &mut Vec<[f64; 2]>,
    headings: &mut Vec<HeadingSample>,
    map_cursor: &mut Vec<MapCursorSample>,
    outage_active: bool,
) {
    let Some(ekf) = fusion.ekf() else {
        return;
    };
    let display_pos = ekf_display_position_ned(fusion, ekf, ref_gnss, ref_ecef);
    let display_vel = ekf_display_velocity_ned(fusion, ekf, ref_gnss);
    pos_n.push([t_s, display_pos[0]]);
    pos_e.push([t_s, display_pos[1]]);
    pos_d.push([t_s, display_pos[2]]);
    vel_n.push([t_s, display_vel[0]]);
    vel_e.push([t_s, display_vel[1]]);
    vel_d.push([t_s, display_vel[2]]);

    let q_car = ekf_car_attitude_q(ekf);
    let (r, p, y) = quat_rpy_deg(
        q_car[0] as f32,
        q_car[1] as f32,
        q_car[2] as f32,
        q_car[3] as f32,
    );
    roll.push([t_s, r]);
    pitch.push([t_s, p]);
    yaw.push([t_s, y]);

    let q_cs = [
        ekf.nominal.q_cs0 as f64,
        ekf.nominal.q_cs1 as f64,
        ekf.nominal.q_cs2 as f64,
        ekf.nominal.q_cs3 as f64,
    ];
    let (mr, mp, my) = q_cs_to_mount_rpy(q_cs);
    mount_roll.push([t_s, mr]);
    mount_pitch.push([t_s, mp]);
    mount_yaw.push([t_s, my]);

    b_wx.push([t_s, (ekf.nominal.b_wx as f64).to_degrees()]);
    b_wy.push([t_s, (ekf.nominal.b_wy as f64).to_degrees()]);
    b_wz.push([t_s, (ekf.nominal.b_wz as f64).to_degrees()]);
    accel_correction_x.push([t_s, ekf.nominal.b_fx as f64]);
    accel_correction_y.push([t_s, ekf.nominal.b_fy as f64]);
    accel_correction_z.push([t_s, ekf.nominal.b_fz as f64]);
    // Position/velocity plots use the first-GNSS NED basis, which can differ
    // from the runtime's current local basis after a reanchor.
    let display_rotation = match (fusion.anchor_lla_debug(), ref_gnss) {
        (Some(anchor), Some(reference)) => ned_frame_rotation(
            [anchor[0] as f64, anchor[1] as f64],
            [reference.lat_deg, reference.lon_deg],
        ),
        _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    for offset in [0, 3] {
        let block = std::array::from_fn(|i| std::array::from_fn(|j| ekf.p[offset + i][offset + j]));
        let sigmas = transformed_marginal_sigmas(display_rotation, block);
        for axis in 0..3 {
            cov[offset + axis].push([t_s, sigmas[axis]]);
        }
    }
    for (i, trace) in cov.iter_mut().enumerate().take(18).skip(6) {
        trace.push([t_s, valid_sigma(ekf.p[i][i] as f64)]);
    }
    // car_attitude_covariance is a right/car-frame rotation error, not RPY.
    // Keep its sensor/mount cross terms when mapping to Euler coordinates.
    let car_sigma = euler_sigma_rad(
        [r, p, y],
        ekf.car_attitude_covariance(),
        EulerErrorFrame::Source,
    );
    let mount_cov = std::array::from_fn(|i| std::array::from_fn(|j| ekf.p[15 + i][15 + j]));
    let mount_sigma = euler_sigma_rad([mr, mp, my], mount_cov, EulerErrorFrame::Destination);
    for axis in 0..3 {
        cov[18 + axis].push([t_s, car_sigma[axis]]);
        cov[21 + axis].push([t_s, mount_sigma[axis]]);
    }
    let diag = ekf.update_diag;
    if diag.total_updates != *last_update_count {
        mount_dx[0].push([t_s, (diag.last_dx_psi_cx as f64).to_degrees()]);
        mount_dx[1].push([t_s, (diag.last_dx_psi_cy as f64).to_degrees()]);
        mount_dx[2].push([t_s, (diag.last_dx_psi_cz as f64).to_degrees()]);
        *last_update_count = diag.total_updates;
    }
    for (diag_i, (diag_type, label)) in NHC_DIAG_TYPES.iter().copied().enumerate() {
        if diag.type_counts[diag_type] != last_type_counts[diag_type] {
            nhc_mount_dx[diag_i * 3].push([
                t_s,
                (diag.last_dx_psi_cx_by_type[diag_type] as f64).to_degrees(),
            ]);
            nhc_mount_dx[diag_i * 3 + 1].push([
                t_s,
                (diag.last_dx_psi_cy_by_type[diag_type] as f64).to_degrees(),
            ]);
            nhc_mount_dx[diag_i * 3 + 2].push([
                t_s,
                (diag.last_dx_psi_cz_by_type[diag_type] as f64).to_degrees(),
            ]);
            nhc_innovation[diag_i].push([t_s, diag.last_innovation_by_type[diag_type] as f64]);
            nhc_nis[diag_i].push([t_s, diag.last_nis_by_type[diag_type] as f64]);
            nhc_h_mount_norm[diag_i].push([t_s, diag.last_h_mount_norm_by_type[diag_type] as f64]);
            update_inspector.push(ekf_nhc_inspector_sample(
                t_s,
                label,
                diag.last_innovation_by_type[diag_type],
                diag.last_nis_by_type[diag_type],
                diag.last_dx_psi_cx_by_type[diag_type],
                diag.last_dx_psi_cy_by_type[diag_type],
                diag.last_dx_psi_cz_by_type[diag_type],
                &ekf.p,
            ));
            last_type_counts[diag_type] = diag.type_counts[diag_type];
        }
    }

    if let Some([lat, lon, _]) = fusion.position_lla_f64() {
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
            trace_name: "EKF path (lon,lat)".to_string(),
            t_s,
            lon_deg: lon,
            lat_deg: lat,
            yaw_deg: Some(y),
        });
        if outage_active {
            map_cursor.push(MapCursorSample {
                trace_name: "EKF path during GNSS outage (lon,lat)".to_string(),
                t_s,
                lon_deg: lon,
                lat_deg: lat,
                yaw_deg: Some(y),
            });
        }
    }
}

fn ekf_display_position_ned(
    fusion: &SensorFusion,
    ekf: &sensor_fusion::ekf::State,
    ref_gnss: Option<GenericGnssSample>,
    ref_ecef: Option<[f64; 3]>,
) -> [f64; 3] {
    if let (Some([lat, lon, h]), Some(ref_sample), Some(ref_ecef)) =
        (fusion.position_lla_f64(), ref_gnss, ref_ecef)
    {
        let ecef = lla_to_ecef(lat, lon, h);
        return ecef_to_ned(ecef, ref_ecef, ref_sample.lat_deg, ref_sample.lon_deg);
    }
    [
        ekf.nominal.pn as f64,
        ekf.nominal.pe as f64,
        ekf.nominal.pd as f64,
    ]
}

fn ekf_display_velocity_ned(
    fusion: &SensorFusion,
    ekf: &sensor_fusion::ekf::State,
    ref_gnss: Option<GenericGnssSample>,
) -> [f64; 3] {
    if let (Some(anchor), Some(ref_sample)) = (fusion.anchor_lla_debug(), ref_gnss) {
        let vel_ecef = ned_vector_to_ecef(
            anchor[0] as f64,
            anchor[1] as f64,
            [
                ekf.nominal.vn as f64,
                ekf.nominal.ve as f64,
                ekf.nominal.vd as f64,
            ],
        );
        return ecef_vector_to_ned(ref_sample.lat_deg, ref_sample.lon_deg, vel_ecef);
    }
    [
        ekf.nominal.vn as f64,
        ekf.nominal.ve as f64,
        ekf.nominal.vd as f64,
    ]
}

fn ekf_car_attitude_q(ekf: &sensor_fusion::ekf::State) -> [f64; 4] {
    as_q64(ekf.nominal.car_attitude_quaternion())
}

#[allow(clippy::too_many_arguments)]
fn ekf_nhc_inspector_sample(
    t_s: f64,
    label: &str,
    innovation: f32,
    nis: f32,
    psi_cx_dx_rad: f32,
    psi_cy_dx_rad: f32,
    psi_cz_dx_rad: f32,
    p: &[[f32; 18]; 18],
) -> UpdateInspectorSample {
    let contributions = [
        ("psi_c X", psi_cx_dx_rad),
        ("psi_c Y", psi_cy_dx_rad),
        ("psi_c Z", psi_cz_dx_rad),
    ]
    .into_iter()
    .map(|(state, value)| StateContribution {
        state: state.to_string(),
        group: "mount".to_string(),
        unit: "deg".to_string(),
        value: (value as f64).to_degrees(),
    })
    .collect();
    UpdateInspectorSample {
        t_s,
        filter: "EKF".to_string(),
        update: label.to_string(),
        residual: Some(innovation as f64),
        nis: Some(nis as f64),
        contributions,
        correlations: ekf_mount_correlations(p),
    }
}

fn ekf_mount_correlations(p: &[[f32; 18]; 18]) -> Vec<StateCorrelation> {
    const STATES: [(&str, &str, usize, f64); 18] = [
        ("pos N", "position", 0, 1.0),
        ("pos E", "position", 1, 1.0),
        ("pos D", "position", 2, 1.0),
        ("vel N", "velocity", 3, 1.0),
        ("vel E", "velocity", 4, 1.0),
        ("vel D", "velocity", 5, 1.0),
        ("psi_n X", "sensor attitude", 6, 1.0),
        ("psi_n Y", "sensor attitude", 7, 1.0),
        ("psi_n Z", "sensor attitude", 8, 1.0),
        ("b_f X", "accel correction", 9, 1.0),
        ("b_f Y", "accel correction", 10, 1.0),
        ("b_f Z", "accel correction", 11, 1.0),
        ("b_w X", "gyro correction", 12, 1.0),
        ("b_w Y", "gyro correction", 13, 1.0),
        ("b_w Z", "gyro correction", 14, 1.0),
        ("psi_c X", "mount", 15, 1.0),
        ("psi_c Y", "mount", 16, 1.0),
        ("psi_c Z", "mount", 17, 1.0),
    ];
    covariance_mount_correlations(
        p,
        &STATES,
        &[
            (15, "psi_c X", 1.0),
            (16, "psi_c Y", 1.0),
            (17, "psi_c Z", 1.0),
        ],
    )
}

fn covariance_mount_correlations<const N: usize>(
    p: &[[f32; N]; N],
    states: &[(&str, &str, usize, f64)],
    mount_axes: &[(usize, &str, f64)],
) -> Vec<StateCorrelation> {
    let mut correlations = Vec::new();
    for &(mount_idx, mount_axis, mount_sign) in mount_axes {
        for &(state, group, idx, state_sign) in states {
            if idx == mount_idx {
                continue;
            }
            let value = state_sign * mount_sign * covariance_correlation(p, idx, mount_idx);
            if !value.is_finite() {
                continue;
            }
            correlations.push(StateCorrelation {
                state: state.to_string(),
                group: group.to_string(),
                mount_axis: mount_axis.to_string(),
                value,
            });
        }
    }
    correlations.sort_by(|a, b| {
        b.value
            .abs()
            .total_cmp(&a.value.abs())
            .then_with(|| a.mount_axis.cmp(&b.mount_axis))
            .then_with(|| a.state.cmp(&b.state))
    });
    correlations.truncate(6);
    correlations
}

fn covariance_correlation<const N: usize>(p: &[[f32; N]; N], i: usize, j: usize) -> f64 {
    let pii = p[i][i].max(0.0) as f64;
    let pjj = p[j][j].max(0.0) as f64;
    let denom = (pii * pjj).sqrt();
    if denom <= 0.0 {
        return f64::NAN;
    }
    (p[i][j] as f64 / denom).clamp(-1.0, 1.0)
}

fn sigma_rad_points_to_deg(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    points.iter().map(|p| [p[0], p[1].to_degrees()]).collect()
}

#[derive(Clone, Copy)]
enum EulerErrorFrame {
    /// Right rotation error: C_true = C_nominal Exp(psi_source).
    Source,
    /// Left rotation error: C_true = Exp(psi_destination) C_nominal.
    Destination,
}

/// First-order ZYX Euler marginal sigmas, in radians. The full covariance is
/// transformed, including off-diagonal terms. Euler coordinates are undefined
/// at gimbal lock; a nonfinite result is an explicit missing band sample.
fn euler_sigma_rad(
    rpy_deg: [f64; 3],
    rotation_covariance: [[f32; 3]; 3],
    frame: EulerErrorFrame,
) -> [f64; 3] {
    let [roll, pitch, yaw] = rpy_deg.map(f64::to_radians);
    let (sp, cp) = pitch.sin_cos();
    if !rpy_deg.iter().all(|v| v.is_finite()) || cp.abs() < 1.0e-6 {
        return [f64::NAN; 3];
    }
    let jacobian = match frame {
        EulerErrorFrame::Source => {
            let (sr, cr) = roll.sin_cos();
            [
                [1.0, sr * sp / cp, cr * sp / cp],
                [0.0, cr, -sr],
                [0.0, sr / cp, cr / cp],
            ]
        }
        EulerErrorFrame::Destination => {
            let (sy, cy) = yaw.sin_cos();
            [
                [cy / cp, sy / cp, 0.0],
                [-sy, cy, 0.0],
                [cy * sp / cp, sy * sp / cp, 1.0],
            ]
        }
    };
    transformed_marginal_sigmas(jacobian, rotation_covariance)
}

fn transformed_marginal_sigmas(jacobian: [[f64; 3]; 3], covariance: [[f32; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| {
        let mut variance = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                variance += jacobian[axis][i] * covariance[i][j] as f64 * jacobian[axis][j];
            }
        }
        valid_sigma(variance)
    })
}

fn valid_sigma(variance: f64) -> f64 {
    if variance.is_finite() && variance >= 0.0 {
        variance.sqrt()
    } else {
        f64::NAN
    }
}

fn ned_frame_rotation(source_lat_lon: [f64; 2], display_lat_lon: [f64; 2]) -> [[f64; 3]; 3] {
    let source = ecef_to_ned_matrix(source_lat_lon[0], source_lat_lon[1]);
    let display = ecef_to_ned_matrix(display_lat_lon[0], display_lat_lon[1]);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| display[i][k] * source[j][k]).sum())
    })
}

fn ekf_navigation_sigma_traces(ekf_cov: &[Vec<[f64; 2]>; 24]) -> Vec<Trace> {
    vec![
        Trace {
            name: "EKF car attitude roll sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[18]),
        },
        Trace {
            name: "EKF car attitude pitch sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[19]),
        },
        Trace {
            name: "EKF car attitude yaw sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[20]),
        },
        Trace {
            name: "EKF velocity N sigma [m/s]".to_string(),
            points: ekf_cov[3].clone(),
        },
        Trace {
            name: "EKF velocity E sigma [m/s]".to_string(),
            points: ekf_cov[4].clone(),
        },
        Trace {
            name: "EKF velocity D sigma [m/s]".to_string(),
            points: ekf_cov[5].clone(),
        },
        Trace {
            name: "EKF position N sigma [m]".to_string(),
            points: ekf_cov[0].clone(),
        },
        Trace {
            name: "EKF position E sigma [m]".to_string(),
            points: ekf_cov[1].clone(),
        },
        Trace {
            name: "EKF position D sigma [m]".to_string(),
            points: ekf_cov[2].clone(),
        },
        Trace {
            name: "EKF sensor psi_n X sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[6]),
        },
        Trace {
            name: "EKF sensor psi_n Y sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[7]),
        },
        Trace {
            name: "EKF sensor psi_n Z sigma [deg]".to_string(),
            points: sigma_rad_points_to_deg(&ekf_cov[8]),
        },
    ]
}

/// Car-local left rotation vector for a single update, independent of mount Euler angles.
fn local_update_correction_deg(q_start: [f32; 4], q_after: Option<[f32; 4]>) -> [f64; 3] {
    let Some(q_after) = q_after else {
        return [0.0; 3];
    };
    let mut dq = quat_mul(as_q64(q_after), quat_conj(as_q64(q_start)));
    if dq[0] < 0.0 {
        dq = dq.map(|v| -v);
    }
    let sin_half_angle = dq[1].hypot(dq[2]).hypot(dq[3]);
    let scale = if sin_half_angle > 1.0e-12 {
        2.0 * sin_half_angle.atan2(dq[0]) / sin_half_angle
    } else {
        2.0
    };
    [dq[1], dq[2], dq[3]].map(|v| (v * scale).to_degrees())
}

fn vec3_norm_f32(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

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
    [
        c_ne[0][0] * v_ned[0] + c_ne[1][0] * v_ned[1] + c_ne[2][0] * v_ned[2],
        c_ne[0][1] * v_ned[0] + c_ne[1][1] * v_ned[1] + c_ne[2][1] * v_ned[2],
        c_ne[0][2] * v_ned[0] + c_ne[1][2] * v_ned[1] + c_ne[2][2] * v_ned[2],
    ]
}

fn ecef_vector_to_ned(lat_deg: f64, lon_deg: f64, v_ecef: [f64; 3]) -> [f64; 3] {
    let c_ne = ecef_to_ned_matrix(lat_deg, lon_deg);
    [
        c_ne[0][0] * v_ecef[0] + c_ne[0][1] * v_ecef[1] + c_ne[0][2] * v_ecef[2],
        c_ne[1][0] * v_ecef[0] + c_ne[1][1] * v_ecef[1] + c_ne[1][2] * v_ecef[2],
        c_ne[2][0] * v_ecef[0] + c_ne[2][1] * v_ecef[1] + c_ne[2][2] * v_ecef[2],
    ]
}

fn ecef_to_ned_matrix(lat_deg: f64, lon_deg: f64) -> [[f64; 3]; 3] {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (slat, clat) = lat.sin_cos();
    let (slon, clon) = lon.sin_cos();
    [
        [-slat * clon, -slat * slon, clat],
        [-slon, clon, 0.0],
        [-clat * clon, -clat * slon, -slat],
    ]
}

fn apply_fusion_config(fusion: &mut SensorFusion, cfg: FusionTuningConfig) {
    crate::visualizer::pipeline::apply_fusion_tuning_config(fusion, cfg);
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
    let rows = parse_numeric_rows_range(text, 13..=14, "gnss.csv")?;
    Ok(rows
        .into_iter()
        .map(|row| GenericGnssSample {
            t_s: row[0],
            lat_deg: row[1],
            lon_deg: row[2],
            height_m: row[3],
            vel_ned_mps: [row[4], row[5], row[6]],
            pos_std_m: [row[7], row[8], row[9]],
            vel_std_mps: [row[10], row[11], row[12]],
            heading_rad: row.get(13).copied().filter(|v| v.is_finite()),
        })
        .collect())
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
            ekf_cmp_att: vec![trace("EKF roll [deg]"), trace("Reference roll [deg]")],
            ekf_cov_navigation: vec![trace("EKF car attitude roll sigma [deg]")],
            ..Default::default()
        };
        sampling.preserve_imu_gaps(&mut data);
        decimate_for_transport(&mut data, WEB_TRANSPORT_MAX_POINTS_PER_TRACE);
        for trace in [
            &data.imu_raw_gyro[0],
            &data.ekf_cmp_att[0],
            &data.ekf_cov_navigation[0],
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
            data.ekf_cmp_att[1]
                .points
                .iter()
                .all(|point| point[1].is_finite())
        );
    }

    #[test]
    fn euler_sigma_propagation_matches_quaternion_finite_differences() {
        use crate::eval::gnss_ins::quat_from_rpy_alg_deg;
        let covariance = [
            [0.04, 0.006, -0.003],
            [0.006, 0.02, 0.005],
            [-0.003, 0.005, 0.01],
        ];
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
                let expected = transformed_marginal_sigmas(numeric, covariance);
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
        let covariance = [[0.01, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.09]];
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
    fn display_ned_covariance_rotates_with_reanchored_state_coordinates() {
        let rotation = ned_frame_rotation([0.0, 0.0], [0.0, 90.0]);
        let covariance = [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]];
        let sigmas = transformed_marginal_sigmas(rotation, covariance);
        // North is unchanged; east/down exchange under this 90-degree anchor rotation.
        for (actual, expected) in sigmas.into_iter().zip([1.0, 3.0, 2.0]) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn alignment_contributions_use_each_updates_car_local_axes() {
        use crate::eval::gnss_ins::quat_from_rpy_deg;

        let q_start = quat_from_rpy_deg(25.0, 90.0, -40.0);
        let q_yaw = quat_mul(quat_from_rpy_deg(0.0, 0.0, 30.0), q_start);
        let q_turn = quat_mul(quat_from_rpy_deg(4.0, 0.0, 0.0), q_yaw);
        let yaw =
            local_update_correction_deg(q_start.map(|v| v as f32), Some(q_yaw.map(|v| v as f32)));
        let turn =
            local_update_correction_deg(q_yaw.map(|v| v as f32), Some(q_turn.map(|v| -v as f32)));
        for (actual, expected) in yaw.into_iter().zip([0.0, 0.0, 30.0]) {
            assert!((actual - expected).abs() < 1.0e-5);
        }
        for (actual, expected) in turn.into_iter().zip([4.0, 0.0, 0.0]) {
            assert!((actual - expected).abs() < 1.0e-5);
        }
        assert_eq!(
            local_update_correction_deg(q_start.map(|v| v as f32), None),
            [0.0; 3]
        );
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
    fn recorded_flu_mount_is_converted_to_frd_without_changing_live_mount_angles() {
        use crate::visualizer::math::{mat_vec, rot_zyx};

        let legacy_rpy = [24.0_f64, -17.0, 63.0];
        let sensor_vector = [0.4, -1.2, 2.3];
        let car_flu = mat_vec(
            rot_zyx(
                legacy_rpy[2].to_radians(),
                legacy_rpy[1].to_radians(),
                legacy_rpy[0].to_radians(),
            ),
            sensor_vector,
        );
        let expected_frd = [car_flu[0], -car_flu[1], -car_flu[2]];
        let imported = legacy_reference_mount_rpy_to_q_cs(legacy_rpy);
        for (actual, expected) in quat_rotate(imported, sensor_vector)
            .into_iter()
            .zip(expected_frd)
        {
            assert!((actual - expected).abs() < 1.0e-12);
        }

        let live = mount_rpy_to_q_cs(legacy_rpy);
        for (actual, expected) in quat_rotate(live, sensor_vector).into_iter().zip(car_flu) {
            assert!((actual - expected).abs() < 1.0e-12);
        }
        assert_eq!(mount_rpy_to_q_cs([0.0; 3]), [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn displayed_car_motion_adds_sensor_corrections_before_mount_rotation() {
        use sensor_fusion::ekf::{NominalState, State};

        let q_cs = mount_rpy_to_q_cs([23.0, -16.0, 41.0]);
        let q_nc = mount_rpy_to_q_cs([-8.0, 11.0, -57.0]);
        let q_ns = quat_mul(q_nc, q_cs);
        let angular_rate_car = [0.4, -0.2, 0.7];
        let acceleration_car = [1.2, -0.6, 0.3];
        let gravity_car = quat_rotate(quat_conj(q_nc), [0.0, 0.0, STANDARD_GRAVITY_MPS2]);
        let force_car = std::array::from_fn(|i| acceleration_car[i] - gravity_car[i]);
        let gyro_sensor = quat_rotate(quat_conj(q_cs), angular_rate_car);
        let force_sensor = quat_rotate(quat_conj(q_cs), force_car);
        let gyro_correction = [0.03_f32, -0.04, 0.05];
        let force_correction = [0.2_f32, -0.3, 0.4];
        let ekf = State {
            nominal: NominalState {
                q_ns0: q_ns[0] as f32,
                q_ns1: q_ns[1] as f32,
                q_ns2: q_ns[2] as f32,
                q_ns3: q_ns[3] as f32,
                q_cs0: q_cs[0] as f32,
                q_cs1: q_cs[1] as f32,
                q_cs2: q_cs[2] as f32,
                q_cs3: q_cs[3] as f32,
                b_wx: gyro_correction[0],
                b_wy: gyro_correction[1],
                b_wz: gyro_correction[2],
                b_fx: force_correction[0],
                b_fy: force_correction[1],
                b_fz: force_correction[2],
                ..NominalState::default()
            },
            ..State::default()
        };
        let sample = GenericImuSample {
            t_s: 1.0,
            gyro_radps: std::array::from_fn(|i| gyro_sensor[i] - gyro_correction[i] as f64),
            accel_mps2: std::array::from_fn(|i| force_sensor[i] - force_correction[i] as f64),
        };
        let (gyro, acceleration) = ekf_car_motion(&sample, &ekf);
        for (actual, expected) in gyro.into_iter().zip(angular_rate_car) {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        for (actual, expected) in acceleration.into_iter().zip(acceleration_car) {
            assert!((actual - expected).abs() < 2.0e-6);
        }
        assert!(quat_angle_deg(ekf_car_attitude_q(&ekf), q_nc) < 1.0e-5);
    }

    #[test]
    fn banked_corner_uses_passenger_side_load_without_removing_bank_gravity() {
        let roll = 30.0_f64.to_radians();
        let speed_mps = 10.0;
        // A balanced bank supports this horizontal centripetal acceleration
        // with no passenger side-load: a_lat cos(roll) - g sin(roll) = 0.
        let centripetal_mps2 = STANDARD_GRAVITY_MPS2 * roll.tan();
        let mut fusion = SensorFusion::with_mount([1.0, 0.0, 0.0, 0.0]);
        fusion.process_gnss(sensor_fusion::GnssSample {
            t_s: 1.0,
            lat_deg: 32.0,
            lon_deg: 120.0,
            height_m: 20.0,
            vel_ned_mps: [speed_mps as f32, 0.0, 0.0],
            pos_std_m: [1.0; 3],
            vel_std_mps: [0.1; 3],
            heading_rad: Some(0.0),
        });
        // Keep the sensor axes aligned with NED at this instant and bank the
        // car relative to them. The car attitude is q_nc = q_ns q_sc.
        fusion.analysis_set_ekf_mount_quat(
            mount_rpy_to_q_cs([-30.0, 0.0, 0.0]).map(|value| value as f32),
        );
        let sample = GenericImuSample {
            t_s: 1.0,
            gyro_radps: [0.0, 0.0, centripetal_mps2 / speed_mps],
            accel_mps2: [0.0, centripetal_mps2, -STANDARD_GRAVITY_MPS2],
        };

        let (corner, _) = harsh_corner_sample(1.0, &sample, &fusion).unwrap();
        let trip = trip_stats_sample(1.0, &sample, &fusion, None).unwrap();
        let (_, acceleration_car) = ekf_car_motion(&sample, fusion.ekf().unwrap());
        assert!(corner.lateral_accel_mps2.abs() < 2.0e-6);
        assert!(trip.lateral_accel_mps2.abs() < 2.0e-6);
        assert!((acceleration_car[1] - centripetal_mps2 * roll.cos()).abs() < 2.0e-6);
        assert!(acceleration_car[1] > 4.0);
        assert!(trip.longitudinal_accel_mps2.abs() < 2.0e-6);

        // The same horizontal turn without a bank does create side-load.
        fusion.analysis_set_ekf_mount_quat([1.0, 0.0, 0.0, 0.0]);
        let (unbanked, _) = harsh_corner_sample(1.0, &sample, &fusion).unwrap();
        assert!((unbanked.lateral_accel_mps2 as f64 - centripetal_mps2).abs() < 2.0e-6);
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
    fn ekf_navigation_sigma_traces_use_named_states_and_physical_units() {
        let mut ekf_cov: [Vec<[f64; 2]>; 24] = std::array::from_fn(|_| Vec::new());
        ekf_cov[18] = vec![[1.0, std::f64::consts::PI / 180.0]];
        ekf_cov[3] = vec![[1.0, 2.5]];
        ekf_cov[0] = vec![[1.0, 12.0]];

        let traces = ekf_navigation_sigma_traces(&ekf_cov);

        assert_eq!(traces.len(), 12);
        assert_eq!(traces[0].name, "EKF car attitude roll sigma [deg]");
        assert_eq!(traces[3].name, "EKF velocity N sigma [m/s]");
        assert_eq!(traces[6].name, "EKF position N sigma [m]");
        assert!((traces[0].points[0][1] - 1.0).abs() < 1.0e-12);
        assert_eq!(traces[3].points[0][1], 2.5);
        assert_eq!(traces[6].points[0][1], 12.0);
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
        let display_ref = q_cs_to_mount_rpy(legacy_reference_mount_rpy_to_q_cs(final_ref));
        let mut traces = vec![
            Trace {
                name: "EKF mount roll [deg]".to_string(),
                points: vec![[10.0, display_ref.0], [20.0, display_ref.0]],
            },
            Trace {
                name: "EKF mount pitch [deg]".to_string(),
                points: vec![[10.0, display_ref.1], [20.0, display_ref.1]],
            },
            Trace {
                name: "EKF mount yaw [deg]".to_string(),
                points: vec![[10.0, display_ref.2], [20.0, display_ref.2]],
            },
        ];

        push_mount_quaternion_error_trace(
            &mut traces,
            "EKF",
            "EKF mount",
            final_reference_mount_rpy(&reference_mount),
        );

        let qerr = trace_by_name(&traces, "EKF mount quaternion error [deg]").unwrap();
        assert_eq!(qerr.points.len(), 2);
        assert!(qerr.points.iter().all(|sample| sample[1].abs() < 1.0e-9));
    }
}

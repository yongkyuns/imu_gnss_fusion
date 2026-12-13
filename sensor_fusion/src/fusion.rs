//! High-level IMU/GNSS fusion facade.
//!
//! `SensorFusion` owns mount alignment, local WGS84 anchoring, EKF
//! initialization, and runtime updates. Feed samples in timestamp order through
//! `process_imu`, `process_gnss`, and optional vehicle-speed updates; query the
//! latest initialized state and mount estimates from the accessors.
//!
//! OAN frame conventions are used throughout: raw IMU measurements are in
//! sensor frame `s`, the fixed mount is sensor-to-car `q_cs`, and the nominal
//! attitude is sensor-to-NED `q_ns`. Inertial propagation uses sensor attitude
//! directly. Car observations use `C_cn = C_cs C_sn`.

use crate::ProcessNoise;
use crate::align::initialization::{GRAVITY_SEED_WINDOW_S, GravitySeed};
use crate::align::{Align, AlignConfig, AlignUpdateTrace, AlignWindowSummary, GRAVITY_MPS2};
use crate::diagnostics::{FusionHealth, FusionHealthMonitor, FusionState};
use crate::ekf::{IDX_B_F, IDX_B_W, IDX_POS_N, IDX_PSI_C, IDX_PSI_N, IDX_VEL_N};
use crate::fusion_types::RuntimeConfig;
pub use crate::fusion_types::{
    AlignDebug, Config, GNSS_EVENT_POSITION_ACCURACY_BYPASS,
    GNSS_EVENT_POSITION_CONSECUTIVE_REJECTED, GNSS_EVENT_POSITION_GAP_BYPASS,
    GNSS_EVENT_POSITION_REJECTED, GNSS_EVENT_VELOCITY_ACCURACY_BYPASS,
    GNSS_EVENT_VELOCITY_CONSECUTIVE_REJECTED, GNSS_EVENT_VELOCITY_GAP_BYPASS,
    GNSS_EVENT_VELOCITY_REJECTED, GnssSample, ImuSample, MountMode, Update, VehicleSpeedDirection,
    VehicleSpeedSample,
};
use crate::math::{
    add3_f32, atan2_f32, cos_f32, cross3_f32, dcm_to_quat_f32, mat_mul3_f32, mat_vec3_f32,
    normalize_quat_f32, quat_from_yaw_f32, quat_multiply_f32, quat_to_dcm_f32, scale3_f32, sin_f32,
    sq_f32, sqrt_f32, sub3_f32, transpose3_f32, vec_norm3_f32,
};
use crate::nav::{
    ecef_to_lla_f64, ecef_to_ned_matrix_f32, lla_to_ecef_f64, navigation_rates_ned_f32,
    normal_gravity_mss_f64,
};

const REANCHOR_DISTANCE_M: f32 = 5000.0;
const RUNTIME_ZERO_SPEED_MPS: f32 = 0.80;
const RUNTIME_ZERO_GYRO_RADPS: f32 = 0.8_f32.to_radians();
const RUNTIME_ZERO_ACCEL_NORM_ERR_MPS2: f32 = 0.2;
const RUNTIME_ZERO_EMA_ALPHA: f32 = 0.05;
const RUNTIME_NHC_MIN_SPEED_MPS: f32 = 0.05;
const RUNTIME_NHC_MAX_GYRO_NORM_RADPS: f32 = 0.2;
const RUNTIME_NHC_MAX_ACCEL_NORM_ERR_MPS2: f32 = 1.0;
const CAN_SPEED_ZERO_MPS: f32 = 0.15;
const CAN_SPEED_SIGN_INFER_MIN_MPS: f32 = 1.0;
const GNSS_POS_MIN_STD_M: f32 = 0.1;
const GNSS_VEL_MIN_STD_MPS: f32 = 0.01;
const GNSS_VERTICAL_POS_STD_SCALE: f32 = 2.5;
const MANUAL_MOUNT_SEED_SIGMA_RAD: f32 = 3.0_f32 * core::f32::consts::PI / 180.0;
const MANUAL_MOUNT_YAW_SEED_MIN_SPEED_MPS: f32 = 20.0 / 3.6;
const SHORT_SLEEP_MAX_S: f32 = 15.0 * 60.0;
const MEDIUM_SLEEP_MAX_S: f32 = 3600.0;
const NAV_USABLE_HORIZONTAL_POS_SIGMA_M: f32 = 30.0;
const NAV_USABLE_HORIZONTAL_VEL_SIGMA_MPS: f32 = 2.5;
const NAV_USABLE_YAW_SIGMA_RAD: f32 = 15.0_f32 * core::f32::consts::PI / 180.0;
const NAV_USABLE_ROLL_PITCH_SIGMA_RAD: f32 = 5.0_f32 * core::f32::consts::PI / 180.0;
const UNEXPECTED_STREAM_GAP_RESEED_MIN_S: f32 = 1.0;
const SLEEP_GAP_UNOBSERVED_YAW_SIGMA_RAD: f32 = 45.0_f32 * core::f32::consts::PI / 180.0;

#[derive(Clone, Copy, Debug, Default)]
struct Anchor {
    valid: bool,
    lat_deg: f64,
    lon_deg: f64,
    height_m: f64,
    ecef_m: [f64; 3],
    c_ne: [[f32; 3]; 3],
    gravity_mss: f32,
}

#[derive(Clone, Copy, Debug)]
struct NhcEpoch {
    r_car_vel_y: f32,
    r_car_vel_z: f32,
    r_scale: f32,
}

impl NhcEpoch {
    fn variances(self) -> [f32; 2] {
        [self.r_car_vel_y, self.r_car_vel_z]
    }
}

/// Streaming fusion state for vehicle IMU, GNSS, and optional vehicle-speed inputs.
#[derive(Debug)]
pub struct SensorFusion {
    cfg: RuntimeConfig,
    ekf: crate::ekf::Filter,
    ekf_initialized: bool,
    internal_align_enabled: bool,
    align_initialized: bool,
    align: Align,
    align_ready_since_t_s: Option<f32>,
    last_imu_t_s: Option<f32>,
    last_imu_sample: Option<ImuSample>,
    last_gnss: Option<crate::ekf::GnssSample>,
    pending_ekf_gnss: Option<crate::ekf::GnssSample>,
    last_ekf_gnss_fuse_t_s: Option<f32>,
    last_ekf_nhc_t_s: Option<f32>,
    stationary_sleep_expected: bool,
    preserve_attitude_on_reseed: bool,
    align_prev_gnss: Option<crate::ekf::GnssSample>,
    gnss_velocity_mount_gain_scale: f32,
    anchor: Anchor,
    interval_imu_sum_gyro: [f32; 3],
    interval_imu_sum_accel: [f32; 3],
    interval_imu_count: u32,
    gravity_seed: GravitySeed,
    zero_velocity_gyro_ema: Ema,
    zero_velocity_accel_err_ema: Ema,
    last_align_window: Option<AlignWindowSummary>,
    last_align_trace: Option<AlignUpdateTrace>,
    reanchor_count: u32,
    last_reanchor: Option<(f32, f32)>,
    diagnostics: FusionHealthMonitor,
}

impl SensorFusion {
    /// Creates a fusion pipeline with internal mount alignment enabled.
    pub fn new() -> Self {
        Self::with_config(Config::default())
    }

    /// Creates a fusion pipeline with a manual sensor-to-car mount quaternion seed.
    ///
    /// The quaternion must satisfy `R(q_cs) = C_cs`, `x_c = C_cs x_s`.
    pub fn with_mount(q_cs: [f32; 4]) -> Self {
        Self::with_config(Config {
            mount_mode: MountMode::Manual(q_cs),
        })
    }

    /// Creates a fusion pipeline using the requested mount mode.
    pub fn with_mount_mode(mode: MountMode) -> Self {
        Self::with_config(Config { mount_mode: mode })
    }

    /// Creates a fusion pipeline from explicit public configuration.
    pub fn with_config(config: Config) -> Self {
        let cfg = RuntimeConfig::default();
        let mut out = Self {
            cfg,
            ekf: crate::ekf::Filter::new(cfg.noise.ekf),
            ekf_initialized: false,
            internal_align_enabled: matches!(config.mount_mode, MountMode::Auto),
            align_initialized: false,
            align: Align::default(),
            align_ready_since_t_s: None,
            last_imu_t_s: None,
            last_imu_sample: None,
            last_gnss: None,
            pending_ekf_gnss: None,
            last_ekf_gnss_fuse_t_s: None,
            last_ekf_nhc_t_s: None,
            stationary_sleep_expected: false,
            preserve_attitude_on_reseed: false,
            align_prev_gnss: None,
            gnss_velocity_mount_gain_scale: 1.0,
            anchor: Anchor::default(),
            interval_imu_sum_gyro: [0.0; 3],
            interval_imu_sum_accel: [0.0; 3],
            interval_imu_count: 0,
            gravity_seed: GravitySeed::default(),
            zero_velocity_gyro_ema: Ema::default(),
            zero_velocity_accel_err_ema: Ema::default(),
            last_align_window: None,
            last_align_trace: None,
            reanchor_count: 0,
            last_reanchor: None,
            diagnostics: FusionHealthMonitor::default(),
        };
        if let MountMode::Manual(q_cs) = config.mount_mode {
            out.set_misalignment(q_cs);
        }
        out
    }

    /// Replaces the current mount with a manual sensor-to-car quaternion seed.
    ///
    /// The quaternion must satisfy `R(q_cs) = C_cs`, `x_c = C_cs x_s`.
    /// Sensor attitude is retained; the derived car attitude reflects the new mount.
    pub fn set_misalignment(&mut self, q_cs: [f32; 4]) {
        let mut q_cs = q_cs;
        normalize_quat_f32(&mut q_cs);
        self.internal_align_enabled = false;
        self.align_initialized = false;
        self.gravity_seed.reset();
        self.align_prev_gnss = None;
        self.reset_interval_summary();
        self.last_align_window = None;
        self.last_align_trace = None;
        self.align_ready_since_t_s = None;
        self.last_ekf_gnss_fuse_t_s = None;
        self.last_ekf_nhc_t_s = None;
        let n = &mut self.ekf.raw_mut().nominal;
        n.q_cs0 = q_cs[0];
        n.q_cs1 = q_cs[1];
        n.q_cs2 = q_cs[2];
        n.q_cs3 = q_cs[3];
        self.ekf.set_freeze_misalignment_states(false);
    }

    /// Replaces the EKF prediction-noise configuration.
    pub fn set_ekf_noise(&mut self, noise: ProcessNoise) {
        self.cfg.noise.ekf = noise;
        self.ekf.raw_mut().noise = noise;
        self.ekf
            .analysis_set_gnss_velocity_mount_gain_scale(self.gnss_velocity_mount_gain_scale);
    }

    /// Replaces the mount-alignment filter configuration.
    ///
    /// This resets the standalone alignment filter and gravity seed. Before
    /// navigation starts, the replacement must converge before handoff. An
    /// initialized EKF retains ownership of its mount and continues running.
    pub fn set_align_config(&mut self, align: AlignConfig) {
        self.align = Align::new(align);
        self.align_initialized = false;
        self.align_ready_since_t_s = None;
        self.align_prev_gnss = None;
        self.reset_interval_summary();
        self.last_align_window = None;
        self.last_align_trace = None;
        self.gravity_seed.reset();
    }

    /// Sets the nonholonomic vehicle-frame velocity observation variance.
    pub fn set_r_car_vel(&mut self, r_car_vel: f32) {
        if r_car_vel.is_finite() && r_car_vel >= 0.0 {
            self.cfg.r_car_vel_y = r_car_vel;
            self.cfg.r_car_vel_z = r_car_vel;
        }
    }

    /// Sets lateral and vertical nonholonomic vehicle-frame velocity
    /// measurement variances for the vehicle Y and Z axes.
    pub fn set_r_car_vel_yz(&mut self, r_car_vel_y: f32, r_car_vel_z: f32) {
        if r_car_vel_y.is_finite() && r_car_vel_y >= 0.0 {
            self.cfg.r_car_vel_y = r_car_vel_y;
        }
        if r_car_vel_z.is_finite() && r_car_vel_z >= 0.0 {
            self.cfg.r_car_vel_z = r_car_vel_z;
        }
    }

    /// Sets the Chapter-6-style vehicle-roll prior noise density.
    ///
    /// `0` disables the optional update. Positive values apply a soft
    /// `car_roll ~= 0` pseudo-observation at eligible NHC epochs. The
    /// configured value is treated as a noise density and scaled by the same
    /// observation interval as NHC. This is a flat-road prior and is not safe
    /// for sustained banked roads unless the caller intentionally wants that
    /// assumption.
    pub fn set_r_car_roll_prior(&mut self, r_car_roll_prior: f32) {
        if r_car_roll_prior.is_finite() && r_car_roll_prior >= 0.0 {
            self.cfg.r_car_roll_prior = r_car_roll_prior;
        }
    }

    /// Sets the minimum period between NHC updates, in seconds.
    ///
    /// `0` applies NHC at every eligible IMU epoch. Positive values decimate
    /// NHC while scaling the observation variance by the elapsed NHC interval,
    /// preserving approximately the same information rate for the continuous
    /// nonholonomic constraint. The runtime default is 10 Hz.
    pub fn set_nhc_update_period_s(&mut self, period_s: f32) {
        if period_s.is_finite() && period_s >= 0.0 {
            self.cfg.nhc_update_period_s = period_s;
            self.last_ekf_nhc_t_s = None;
        }
    }

    /// Sets initial angular-rate correction one-sigma uncertainty, in radians per second.
    pub fn set_gyro_correction_init_sigma_radps(&mut self, gyro_correction_init_sigma_radps: f32) {
        if gyro_correction_init_sigma_radps.is_finite() && gyro_correction_init_sigma_radps >= 0.0 {
            self.cfg.gyro_correction_init_sigma_radps = gyro_correction_init_sigma_radps;
        }
    }

    /// Sets initial yaw one-sigma uncertainty, in radians.
    pub fn set_yaw_init_sigma_rad(&mut self, yaw_init_sigma_rad: f32) {
        if yaw_init_sigma_rad.is_finite() && yaw_init_sigma_rad >= 0.0 {
            self.cfg.yaw_init_sigma_rad = yaw_init_sigma_rad;
        }
    }

    /// Sets initial roll one-sigma uncertainty, in radians.
    pub fn set_attitude_roll_init_sigma_rad(&mut self, sigma_rad: f32) {
        if sigma_rad.is_finite() && sigma_rad >= 0.0 {
            self.cfg.attitude_roll_init_sigma_rad = sigma_rad;
        }
    }

    /// Sets initial pitch one-sigma uncertainty, in radians.
    pub fn set_attitude_pitch_init_sigma_rad(&mut self, sigma_rad: f32) {
        if sigma_rad.is_finite() && sigma_rad >= 0.0 {
            self.cfg.attitude_pitch_init_sigma_rad = sigma_rad;
        }
    }

    /// Sets initial specific-force correction one-sigma uncertainty, in meters per second squared.
    pub fn set_accel_correction_init_sigma_mps2(&mut self, accel_correction_init_sigma_mps2: f32) {
        if accel_correction_init_sigma_mps2.is_finite() && accel_correction_init_sigma_mps2 >= 0.0 {
            self.cfg.accel_correction_init_sigma_mps2 = accel_correction_init_sigma_mps2;
        }
    }

    /// Sets initial residual-mount yaw one-sigma uncertainty, in radians.
    pub fn set_mount_init_sigma_rad(&mut self, mount_init_sigma_rad: f32) {
        if mount_init_sigma_rad.is_finite() && mount_init_sigma_rad >= 0.0 {
            self.cfg.mount_init_sigma_rad = mount_init_sigma_rad;
        }
    }

    /// Sets initial residual-mount roll/pitch one-sigma uncertainty, in radians.
    pub fn set_mount_roll_pitch_init_sigma_rad(&mut self, mount_init_sigma_rad: f32) {
        if mount_init_sigma_rad.is_finite() && mount_init_sigma_rad >= 0.0 {
            self.cfg.mount_roll_pitch_init_sigma_rad = mount_init_sigma_rad;
            self.cfg.mount_roll_init_sigma_rad = mount_init_sigma_rad;
            self.cfg.mount_pitch_init_sigma_rad = mount_init_sigma_rad;
        }
    }

    /// Sets initial residual-mount roll one-sigma uncertainty, in radians.
    pub fn set_mount_roll_init_sigma_rad(&mut self, sigma_rad: f32) {
        if sigma_rad.is_finite() && sigma_rad >= 0.0 {
            self.cfg.mount_roll_init_sigma_rad = sigma_rad;
        }
    }

    /// Sets initial residual-mount pitch one-sigma uncertainty, in radians.
    pub fn set_mount_pitch_init_sigma_rad(&mut self, sigma_rad: f32) {
        if sigma_rad.is_finite() && sigma_rad >= 0.0 {
            self.cfg.mount_pitch_init_sigma_rad = sigma_rad;
        }
    }

    /// Selects whether automatic EKF initialization copies the align mount covariance.
    ///
    /// When enabled in automatic mount mode, the EKF residual-mount covariance
    /// block is copied from the align filter's car-frame left-error covariance.
    /// Sensor-attitude/mount correlations are seeded consistently. When disabled,
    /// EKF mount covariance uses the configured per-axis initial sigmas.
    pub fn set_use_align_mount_covariance_on_seed(&mut self, enabled: bool) {
        self.cfg.use_align_mount_covariance_on_seed = enabled;
    }

    /// Sets angular-rate correction random-walk process variance.
    pub fn set_gyro_correction_rw_var(&mut self, gyro_correction_rw_var: f32) {
        if gyro_correction_rw_var.is_finite() && gyro_correction_rw_var >= 0.0 {
            self.cfg.noise.ekf.gyro_correction_rw_var = gyro_correction_rw_var;
            self.ekf.raw_mut().noise.gyro_correction_rw_var = gyro_correction_rw_var;
        }
    }

    /// Sets specific-force correction random-walk process variance.
    pub fn set_accel_correction_rw_var(&mut self, accel_correction_rw_var: f32) {
        if accel_correction_rw_var.is_finite() && accel_correction_rw_var >= 0.0 {
            self.cfg.noise.ekf.accel_correction_rw_var = accel_correction_rw_var;
            self.ekf.raw_mut().noise.accel_correction_rw_var = accel_correction_rw_var;
        }
    }

    /// Sets residual-mount random-walk process variance.
    pub fn set_mount_align_rw_var(&mut self, mount_align_rw_var: f32) {
        if mount_align_rw_var.is_finite() && mount_align_rw_var >= 0.0 {
            self.cfg.noise.ekf.mount_align_rw_var = mount_align_rw_var;
            self.ekf.raw_mut().noise.mount_align_rw_var = mount_align_rw_var;
        }
    }

    /// Sets how long coarse alignment must remain ready before handoff, in seconds.
    pub fn set_align_handoff_delay_s(&mut self, align_handoff_delay_s: f32) {
        if align_handoff_delay_s.is_finite() && align_handoff_delay_s >= 0.0 {
            self.cfg.align_handoff_delay_s = align_handoff_delay_s;
            self.align_ready_since_t_s = None;
        }
    }

    /// Sets the vehicle-speed observation variance.
    pub fn set_r_vehicle_speed(&mut self, r_vehicle_speed: f32) {
        if r_vehicle_speed.is_finite() && r_vehicle_speed >= 0.0 {
            self.cfg.r_vehicle_speed = r_vehicle_speed;
        }
    }

    /// Sets the zero-velocity observation variance.
    pub fn set_r_zero_vel(&mut self, r_zero_vel: f32) {
        if r_zero_vel.is_finite() && r_zero_vel >= 0.0 {
            self.cfg.r_zero_vel = r_zero_vel;
        }
    }

    /// Marks the current trip as complete.
    ///
    /// Call this before an intentional stream stop or MCU sleep where the
    /// vehicle/device is expected to remain stationary. The next IMU timestamp
    /// gap may then use the bounded stationary sleep covariance model. Large
    /// gaps without this marker are treated as unexpected in-trip data loss and
    /// force GNSS navigation reseed before public navigation is usable again.
    pub fn end_trip(&mut self) -> Update {
        self.stationary_sleep_expected = true;
        self.preserve_attitude_on_reseed = false;
        self.pending_ekf_gnss = None;
        self.last_ekf_nhc_t_s = None;
        self.reset_interval_summary();
        self.align_prev_gnss = None;
        self.gravity_seed.reset();
        self.update(false, false)
    }

    /// Processes one IMU sample and returns updated runtime status.
    pub fn process_imu(&mut self, sample: ImuSample) -> Update {
        let mut gnss_event_mask = 0;
        self.diagnostics.record_imu(sample.t_s);
        if let Some(last_t) = self.last_imu_t_s {
            let gap_s = sample.t_s - last_t;
            if gap_s > 0.05 {
                self.handle_imu_stream_gap(gap_s);
            } else {
                self.stationary_sleep_expected = false;
            }
        }
        if self.internal_align_enabled {
            // Coarse alignment consumes raw samples independently of the
            // runtime EKF's supported propagation-step duration.
            self.accumulate_interval_imu(sample);
        }
        let prev_sample = self.last_imu_sample.replace(sample);
        let Some(last_t) = self.last_imu_t_s.replace(sample.t_s) else {
            self.try_gravity_init_align(sample);
            return self.update(false, false);
        };
        let dt = sample.t_s - last_t;
        let prev_sample = prev_sample.unwrap_or(sample);

        self.try_gravity_init_align(sample);

        if !self.ekf_initialized {
            return self.update(false, false);
        }
        if self.awaiting_gnss_reseed() {
            return self.update(false, false);
        }
        if !(0.001..=0.05).contains(&dt) {
            return self.update(false, false);
        }

        let (gyro_predict, coriolis_delta_v_n) =
            self.ekf_navigation_rate_corrections(sample.gyro_radps, dt);
        self.ekf.predict(crate::ekf::ImuDelta {
            dax: gyro_predict[0] * dt,
            day: gyro_predict[1] * dt,
            daz: gyro_predict[2] * dt,
            dvx: 0.5 * (prev_sample.accel_mps2[0] + sample.accel_mps2[0]) * dt,
            dvy: 0.5 * (prev_sample.accel_mps2[1] + sample.accel_mps2[1]) * dt,
            dvz: 0.5 * (prev_sample.accel_mps2[2] + sample.accel_mps2[2]) * dt,
            dt,
        });
        {
            let nominal = &mut self.ekf.raw_mut().nominal;
            nominal.vn += coriolis_delta_v_n[0];
            nominal.ve += coriolis_delta_v_n[1];
            nominal.vd += coriolis_delta_v_n[2];
        }
        self.clamp_ekf_corrections();
        if self.diagnostics.state() == FusionState::DegradedDeadReckoning
            && !self.nav_covariance_usable()
        {
            self.enter_navigation_reseed_mode();
            return self.update(false, false);
        }

        if self.cfg.r_car_vel_y > 0.0 || self.cfg.r_car_vel_z > 0.0 {
            if self.runtime_zero_velocity_active(sample.accel_mps2, sample.gyro_radps) {
                let (_used_nhc, events) = self.fuse_pending_gnss_at_imu(sample.t_s, None);
                gnss_event_mask |= events;
                if self.cfg.r_zero_vel > 0.0 {
                    self.ekf.fuse_zero_vel(self.cfg.r_zero_vel);
                }
            } else {
                let gyro_car = self.current_car_vector_from_sensor(sample.gyro_radps);
                let specific_force_car = self.current_car_vector_from_sensor(sample.accel_mps2);
                let nhc =
                    self.imu_epoch_nhc_variances(sample.t_s, dt, specific_force_car, gyro_car);
                let (used_nhc_with_gnss, events) =
                    self.fuse_pending_gnss_at_imu(sample.t_s, nhc.map(NhcEpoch::variances));
                gnss_event_mask |= events;
                if let Some(nhc) = nhc
                    && !used_nhc_with_gnss
                {
                    self.ekf.fuse_car_vel_yz(nhc.r_car_vel_y, nhc.r_car_vel_z);
                }
                if let Some(nhc) = nhc
                    && self.cfg.r_car_roll_prior > 0.0
                    && self.cfg.r_car_roll_prior.is_finite()
                {
                    self.ekf
                        .fuse_car_roll_prior(self.cfg.r_car_roll_prior * nhc.r_scale);
                }
            }
            self.clamp_ekf_corrections();
        } else {
            let (_used_nhc, events) = self.fuse_pending_gnss_at_imu(sample.t_s, None);
            gnss_event_mask |= events;
        }

        self.diagnostics
            .record_gnss_event_mask(sample.t_s, gnss_event_mask);
        self.diagnostics.record_state(sample.t_s, self.ekf.raw());
        if self.diagnostics.state() == FusionState::DegradedDeadReckoning
            && self
                .last_ekf_gnss_fuse_t_s
                .is_some_and(|t_s| (sample.t_s - t_s).abs() <= 0.10)
            && gnss_event_mask
                & (GNSS_EVENT_POSITION_REJECTED
                    | GNSS_EVENT_VELOCITY_REJECTED
                    | GNSS_EVENT_POSITION_CONSECUTIVE_REJECTED
                    | GNSS_EVENT_VELOCITY_CONSECUTIVE_REJECTED)
                == 0
        {
            self.diagnostics.mark_running();
        }
        self.update_with_gnss_events(false, false, gnss_event_mask)
    }

    /// Processes one GNSS sample and returns updated runtime status.
    pub fn process_gnss(&mut self, gnss: GnssSample) -> Update {
        let Some(local) = self.prepare_local_gnss_sample(gnss) else {
            return self.update(false, false);
        };
        self.diagnostics.record_gnss(local.t_s, local.vel_ned_mps);
        self.last_gnss = Some(local);

        let prev_mount_ready = self.mount_ready();
        let mut handoff_ready = self.mount_ready();

        if self.internal_align_enabled {
            if self.align_initialized
                && let Some(prev) = self.align_prev_gnss
                && let Some(summary) = self.interval_summary(prev, local)
            {
                let (_score, trace) = self.align.update_window_with_trace(&summary);
                self.last_align_window = Some(summary);
                self.last_align_trace = Some(trace);
                if !self.ekf_initialized {
                    handoff_ready =
                        self.align_handoff_ready(trace.coarse_alignment_ready, local.t_s);
                }
            }
            self.align_prev_gnss = Some(local);
        }
        // IMU means and GNSS velocity differences must cover the same interval,
        // including intervals before gravity initialization has completed.
        self.reset_interval_summary();

        if !handoff_ready {
            return self.update(false, false);
        }

        if self.awaiting_gnss_reseed() {
            if self.manual_mount_mode()
                && !self.preserve_attitude_on_reseed
                && !self.gnss_can_seed_yaw(local)
            {
                return self.update(false, false);
            }
            let preserve_attitude = self.preserve_attitude_on_reseed;
            self.reseed_navigation_from_gnss_preserving_calibration(local, preserve_attitude);
            self.ekf_initialized = true;
            self.preserve_attitude_on_reseed = false;
            return self.update(prev_mount_ready != self.mount_ready(), true);
        }

        if !self.ekf_initialized && self.manual_mount_mode() && !self.gnss_can_seed_yaw(local) {
            return self.update(false, false);
        }
        self.stationary_sleep_expected = false;

        let navigation_started = if !self.ekf_initialized {
            self.initialize_ekf_from_gnss(local);
            self.ekf_initialized = true;
            true
        } else {
            self.pending_ekf_gnss = Some(local);
            false
        };

        self.update(prev_mount_ready != self.mount_ready(), navigation_started)
    }

    /// Processes one vehicle-speed sample and returns updated runtime status.
    pub fn process_vehicle_speed(&mut self, speed: VehicleSpeedSample) -> Update {
        if !self.ekf_initialized {
            return self.update(false, false);
        }
        if speed.speed_mps < 0.0 || !speed.speed_mps.is_finite() {
            return self.update(false, false);
        }

        match speed.direction {
            VehicleSpeedDirection::Forward => {
                self.fuse_signed_car_speed(speed.speed_mps);
            }
            VehicleSpeedDirection::Reverse => {
                self.fuse_signed_car_speed(-speed.speed_mps);
            }
            VehicleSpeedDirection::Unknown => {
                if speed.speed_mps <= CAN_SPEED_ZERO_MPS {
                    self.ekf.fuse_zero_vel(self.cfg.r_vehicle_speed);
                } else {
                    let predicted = car_speed_x_estimate(self.ekf.raw());
                    if predicted.abs() >= CAN_SPEED_SIGN_INFER_MIN_MPS {
                        self.fuse_signed_car_speed(speed.speed_mps.copysign(predicted));
                    }
                }
            }
        }
        self.update(false, false)
    }

    /// Returns the current EKF state after GNSS initialization.
    pub fn ekf(&self) -> Option<&crate::ekf::State> {
        (self.ekf_initialized && !self.awaiting_gnss_reseed()).then_some(self.ekf.raw())
    }

    /// Returns runtime health and convergence diagnostics for the fusion state.
    pub fn health(&self) -> FusionHealth {
        self.diagnostics.health(
            self.mount_ready(),
            self.ekf_initialized,
            self.ekf_initialized.then_some(self.ekf.raw()),
        )
    }

    /// Returns the mount estimate from its current owner, when available.
    ///
    /// The quaternion satisfies `R(q_cs) = C_cs`, `x_c = C_cs x_s`.
    /// Before automatic handoff this is the coarse estimate, which may not yet
    /// be ready. After handoff this is the evolving EKF mount, including while
    /// navigation waits for a GNSS reseed. Manual mode exposes its supplied
    /// seed until EKF initialization. Use [`Self::align`] for coarse diagnostics.
    pub fn mount_q_cs(&self) -> Option<[f32; 4]> {
        if self.ekf_initialized || self.manual_mount_mode() {
            let n = &self.ekf.raw().nominal;
            Some([n.q_cs0, n.q_cs1, n.q_cs2, n.q_cs3])
        } else {
            self.align().map(Align::mount_quaternion)
        }
    }

    /// Returns the current local-origin anchor `[lat_deg, lon_deg, height_m]` for diagnostics.
    pub fn anchor_lla_debug(&self) -> Option<[f32; 3]> {
        self.anchor.valid.then_some([
            self.anchor.lat_deg as f32,
            self.anchor.lon_deg as f32,
            self.anchor.height_m as f32,
        ])
    }

    /// Returns how many times the local navigation anchor has been reset.
    pub fn reanchor_count(&self) -> u32 {
        self.reanchor_count
    }

    /// Returns the last reanchor distance and timestamp, when available.
    pub fn last_reanchor_info(&self) -> Option<(f32, f32)> {
        self.last_reanchor
    }

    /// Reports whether a manual seed is available or automatic handoff has
    /// initialized navigation. Later coarse diagnostics cannot revoke handoff.
    pub fn mount_ready(&self) -> bool {
        self.ekf_initialized || self.manual_mount_mode()
    }

    /// Returns the current EKF position as `[lat_deg, lon_deg, height_m]`.
    pub fn position_lla(&self) -> Option<[f32; 3]> {
        self.position_lla_f64()
            .map(|lla| [lla[0] as f32, lla[1] as f32, lla[2] as f32])
    }

    /// Returns the current EKF position as `[lat_deg, lon_deg, height_m]` using
    /// double precision for the final ECEF-to-geodetic conversion.
    pub fn position_lla_f64(&self) -> Option<[f64; 3]> {
        let ekf = self.ekf()?;
        if !self.anchor.valid {
            return None;
        }
        let c_en = transpose3_f32(self.anchor.c_ne);
        let p = [
            ekf.nominal.pn as f64,
            ekf.nominal.pe as f64,
            ekf.nominal.pd as f64,
        ];
        let ecef = [
            self.anchor.ecef_m[0]
                + c_en[0][0] as f64 * p[0]
                + c_en[0][1] as f64 * p[1]
                + c_en[0][2] as f64 * p[2],
            self.anchor.ecef_m[1]
                + c_en[1][0] as f64 * p[0]
                + c_en[1][1] as f64 * p[1]
                + c_en[1][2] as f64 * p[2],
            self.anchor.ecef_m[2]
                + c_en[2][0] as f64 * p[0]
                + c_en[2][1] as f64 * p[1]
                + c_en[2][2] as f64 * p[2],
        ];
        Some(ecef_to_lla_f64(ecef))
    }

    /// Returns the standalone alignment filter after gravity initialization in
    /// automatic mode. It remains available for diagnostics after EKF handoff.
    pub fn align(&self) -> Option<&Align> {
        (self.internal_align_enabled && self.align_initialized).then_some(&self.align)
    }

    /// Returns the latest internal alignment debug information.
    pub fn align_debug(&self) -> Option<AlignDebug> {
        Some(AlignDebug {
            window: self.last_align_window?,
            trace: self.last_align_trace?,
        })
    }

    /// Diagnostic hook that directly sets the EKF mount quaternion.
    pub fn analysis_set_ekf_mount_quat(&mut self, q_cs: [f32; 4]) {
        if !self.ekf_initialized {
            return;
        }
        let mut q = q_cs;
        normalize_quat_f32(&mut q);
        let n = &mut self.ekf.raw_mut().nominal;
        n.q_cs0 = q[0];
        n.q_cs1 = q[1];
        n.q_cs2 = q[2];
        n.q_cs3 = q[3];
    }

    /// Diagnostic hook that directly sets residual-mount covariance.
    pub fn analysis_set_ekf_mount_covariance(&mut self, sigma_rad: f32, zero_cross: bool) {
        if !self.ekf_initialized || !sigma_rad.is_finite() || sigma_rad < 0.0 {
            return;
        }
        let var = sigma_rad * sigma_rad;
        for i in IDX_PSI_C..IDX_PSI_C + 3 {
            if zero_cross {
                for j in 0..18 {
                    self.ekf.raw_mut().p[i][j] = 0.0;
                    self.ekf.raw_mut().p[j][i] = 0.0;
                }
            }
            self.ekf.raw_mut().p[i][i] = var;
        }
    }

    /// Diagnostic hook that directly sets residual-mount covariance per axis.
    ///
    /// This is intended for offline sensitivity analysis. Runtime configuration
    /// should use the regular public tuning setters.
    pub fn analysis_set_mount_covariance_axes(&mut self, sigma_rad: [f32; 3], zero_cross: bool) {
        if sigma_rad
            .iter()
            .any(|sigma| !sigma.is_finite() || *sigma < 0.0)
        {
            return;
        }
        if !self.ekf_initialized {
            return;
        }

        let variances = [
            sigma_rad[0] * sigma_rad[0],
            sigma_rad[1] * sigma_rad[1],
            sigma_rad[2] * sigma_rad[2],
        ];
        let raw = self.ekf.raw_mut();
        set_covariance_axis_block(&mut raw.p, IDX_PSI_C, variances, zero_cross);
    }

    /// Diagnostic hook that reseeds the car attitude prior with new tilt variance.
    ///
    /// The current yaw variance and calibration covariance are retained. The
    /// new car attitude prior is independent of navigation and calibration;
    /// sensor-attitude/calibration cross terms follow `q_ns = q_nc * q_cs`.
    pub fn analysis_set_ekf_attitude_roll_pitch_covariance(&mut self, sigma_rad: f32) {
        if !self.ekf_initialized || !sigma_rad.is_finite() || sigma_rad < 0.0 {
            return;
        }
        let var = sigma_rad * sigma_rad;
        let raw = self.ekf.raw_mut();
        let yaw_var = raw.car_attitude_covariance()[2][2].max(0.0);
        seed_sensor_attitude_covariance(raw, [var, var, yaw_var]);
    }

    /// Diagnostic hook that scales direct mount correction from GNSS velocity rows.
    ///
    /// `1.0` is the normal filter behavior. Values below one are intended for
    /// offline residual-allocation experiments.
    pub fn analysis_set_gnss_velocity_mount_gain_scale(&mut self, scale: f32) {
        if !scale.is_finite() || scale < 0.0 {
            return;
        }
        self.gnss_velocity_mount_gain_scale = scale;
        self.ekf.analysis_set_gnss_velocity_mount_gain_scale(scale);
    }

    fn manual_mount_mode(&self) -> bool {
        !self.internal_align_enabled
    }

    fn awaiting_gnss_reseed(&self) -> bool {
        self.diagnostics.state() == FusionState::AwaitingGnssReseed
    }

    fn handle_imu_stream_gap(&mut self, gap_s: f32) {
        let stationary_sleep_expected = self.stationary_sleep_expected;
        self.stationary_sleep_expected = false;
        self.clear_stream_coupling_after_gap(gap_s);
        if !gap_s.is_finite() || gap_s < 0.0 {
            self.enter_navigation_reseed_mode();
            return;
        }
        if !self.ekf_initialized {
            self.diagnostics.mark_initializing();
            return;
        }
        if !stationary_sleep_expected {
            if gap_s >= UNEXPECTED_STREAM_GAP_RESEED_MIN_S {
                self.enter_navigation_reseed_mode_preserving_attitude();
            }
            return;
        }
        self.ekf.require_next_gnss_gate_pass();
        if gap_s <= SHORT_SLEEP_MAX_S {
            self.age_ekf_covariance_for_short_sleep(gap_s);
            return;
        }
        if gap_s <= MEDIUM_SLEEP_MAX_S {
            self.age_ekf_covariance_for_medium_sleep(gap_s);
            if self.nav_covariance_usable() {
                self.diagnostics.mark_degraded_dead_reckoning();
            } else {
                self.enter_navigation_reseed_mode();
            }
            return;
        }
        self.enter_navigation_reseed_mode();
    }

    fn clear_stream_coupling_after_gap(&mut self, gap_s: f32) {
        self.last_imu_t_s = None;
        self.last_imu_sample = None;
        self.zero_velocity_gyro_ema = Ema::default();
        self.zero_velocity_accel_err_ema = Ema::default();
        self.pending_ekf_gnss = None;
        self.last_ekf_nhc_t_s = None;
        // A slower IMU is still usable for coarse gravity/motion means. Reset
        // those windows when a whole gravity-observation period is missing,
        // rather than imposing the runtime propagation's 50 ms limit on them.
        if !gap_s.is_finite() || gap_s < 0.0 || gap_s > GRAVITY_SEED_WINDOW_S {
            self.gravity_seed.reset();
            self.reset_interval_summary();
            self.align_prev_gnss = None;
            if !self.ekf_initialized {
                self.align_ready_since_t_s = None;
            }
        }
    }

    fn enter_navigation_reseed_mode(&mut self) {
        self.pending_ekf_gnss = None;
        self.last_ekf_nhc_t_s = None;
        self.stationary_sleep_expected = false;
        self.preserve_attitude_on_reseed = false;
        self.diagnostics.mark_awaiting_gnss_reseed();
    }

    fn enter_navigation_reseed_mode_preserving_attitude(&mut self) {
        self.enter_navigation_reseed_mode();
        self.preserve_attitude_on_reseed = true;
    }

    fn age_ekf_covariance_for_short_sleep(&mut self, gap_s: f32) {
        let scale = sleep_gap_scale(gap_s, SHORT_SLEEP_MAX_S);
        let raw = self.ekf.raw_mut();
        // Sleep means the device is stationary. Age confidence for stale
        // sensors and thermal drift, but do not model unobserved vehicle travel.
        add_covariance_sigma(&mut raw.p, IDX_POS_N, 2.0 * scale);
        add_covariance_sigma(&mut raw.p, IDX_POS_N + 1, 2.0 * scale);
        add_covariance_sigma(&mut raw.p, IDX_POS_N + 2, 1.0 * scale);
        for i in IDX_VEL_N..IDX_VEL_N + 3 {
            add_covariance_sigma(&mut raw.p, i, 0.25 * scale);
        }
        add_covariance_sigma(&mut raw.p, IDX_PSI_N, 0.25_f32.to_radians() * scale);
        add_covariance_sigma(&mut raw.p, IDX_PSI_N + 1, 0.25_f32.to_radians() * scale);
        add_covariance_sigma(&mut raw.p, IDX_PSI_N + 2, 1.0_f32.to_radians() * scale);
        for i in IDX_B_W..IDX_B_W + 3 {
            add_covariance_sigma(&mut raw.p, i, 0.002_f32.to_radians() * scale);
        }
        for i in IDX_B_F..IDX_B_F + 3 {
            add_covariance_sigma(&mut raw.p, i, 0.01 * scale);
        }
    }

    fn age_ekf_covariance_for_medium_sleep(&mut self, gap_s: f32) {
        let gap_s = gap_s.clamp(0.0, MEDIUM_SLEEP_MAX_S);
        let scale = sleep_gap_scale(
            (gap_s - SHORT_SLEEP_MAX_S).max(0.0),
            MEDIUM_SLEEP_MAX_S - SHORT_SLEEP_MAX_S,
        );
        let raw = self.ekf.raw_mut();
        let pos_h_sigma_m = 2.0 + 6.0 * scale;
        add_covariance_sigma(&mut raw.p, IDX_POS_N, pos_h_sigma_m);
        add_covariance_sigma(&mut raw.p, IDX_POS_N + 1, pos_h_sigma_m);
        add_covariance_sigma(&mut raw.p, IDX_POS_N + 2, 1.0 + 3.0 * scale);

        let vel_sigma_mps = 0.25 + 0.50 * scale;
        for i in IDX_VEL_N..IDX_VEL_N + 3 {
            add_covariance_sigma(&mut raw.p, i, vel_sigma_mps);
        }

        add_covariance_sigma(&mut raw.p, IDX_PSI_N, (0.25 + 0.75 * scale).to_radians());
        add_covariance_sigma(
            &mut raw.p,
            IDX_PSI_N + 1,
            (0.25 + 0.75 * scale).to_radians(),
        );
        add_covariance_sigma(&mut raw.p, IDX_PSI_N + 2, (1.0 + 4.0 * scale).to_radians());

        for i in IDX_B_W..IDX_B_W + 3 {
            add_covariance_sigma(&mut raw.p, i, (0.002 + 0.008 * scale).to_radians());
        }
        for i in IDX_B_F..IDX_B_F + 3 {
            add_covariance_sigma(&mut raw.p, i, 0.01 + 0.02 * scale);
        }
    }

    fn nav_covariance_usable(&self) -> bool {
        if !self.ekf_initialized {
            return false;
        }
        let p = &self.ekf.raw().p;
        let car_p = self.ekf.raw().car_attitude_covariance();
        let pos_h_sigma_m = sqrt_f32(
            p[IDX_POS_N][IDX_POS_N]
                .max(0.0)
                .max(p[IDX_POS_N + 1][IDX_POS_N + 1].max(0.0)),
        );
        let vel_h_sigma_mps = sqrt_f32(
            p[IDX_VEL_N][IDX_VEL_N]
                .max(0.0)
                .max(p[IDX_VEL_N + 1][IDX_VEL_N + 1].max(0.0)),
        );
        let yaw_sigma_rad = sqrt_f32(car_p[2][2].max(0.0));
        let roll_pitch_sigma_rad = sqrt_f32(car_p[0][0].max(0.0).max(car_p[1][1].max(0.0)));
        pos_h_sigma_m <= NAV_USABLE_HORIZONTAL_POS_SIGMA_M
            && vel_h_sigma_mps <= NAV_USABLE_HORIZONTAL_VEL_SIGMA_MPS
            && yaw_sigma_rad <= NAV_USABLE_YAW_SIGMA_RAD
            && roll_pitch_sigma_rad <= NAV_USABLE_ROLL_PITCH_SIGMA_RAD
    }

    fn reseed_navigation_from_gnss_preserving_calibration(
        &mut self,
        gnss: crate::ekf::GnssSample,
        preserve_attitude_when_yaw_unobservable: bool,
    ) {
        let prev = self.ekf.raw().nominal;
        let prev_p = self.ekf.raw().p;
        let preserve_attitude =
            preserve_attitude_when_yaw_unobservable && !self.gnss_can_seed_yaw(gnss);
        self.initialize_ekf_from_gnss(gnss);
        let raw = self.ekf.raw_mut();
        raw.nominal.b_wx = prev.b_wx;
        raw.nominal.b_wy = prev.b_wy;
        raw.nominal.b_wz = prev.b_wz;
        raw.nominal.b_fx = prev.b_fx;
        raw.nominal.b_fy = prev.b_fy;
        raw.nominal.b_fz = prev.b_fz;
        let initial_p = raw.p;
        // Keep the complete calibration block, including correction/mount
        // correlations. A navigation-only reseed must not replace it with
        // the independent coarse alignment diagnostics.
        let retained_base = if preserve_attitude {
            IDX_PSI_N
        } else {
            IDX_B_F
        };
        for i in retained_base..18 {
            for j in retained_base..18 {
                raw.p[i][j] = prev_p[i][j];
            }
        }
        for i in IDX_B_W..IDX_B_W + 3 {
            raw.p[i][i] = raw.p[i][i]
                .max(initial_p[i][i])
                .max(sq_f32(0.03_f32.to_radians()));
        }
        for i in IDX_B_F..IDX_B_F + 3 {
            raw.p[i][i] = raw.p[i][i].max(initial_p[i][i]).max(sq_f32(0.05));
        }
        for i in IDX_PSI_C..IDX_PSI_C + 3 {
            raw.p[i][i] = raw.p[i][i].max(sq_f32(0.50_f32.to_radians()));
        }
        let mut car_variances = [
            sq_f32(self.cfg.attitude_roll_init_sigma_rad),
            sq_f32(self.cfg.attitude_pitch_init_sigma_rad),
            sq_f32(self.cfg.yaw_init_sigma_rad),
        ];
        if preserve_attitude {
            raw.nominal.q_ns0 = prev.q_ns0;
            raw.nominal.q_ns1 = prev.q_ns1;
            raw.nominal.q_ns2 = prev.q_ns2;
            raw.nominal.q_ns3 = prev.q_ns3;
            car_variances[2] = car_variances[2].max(sq_f32(SLEEP_GAP_UNOBSERVED_YAW_SIGMA_RAD));
            // Add independent attitude uncertainty without discarding the
            // retained sensor-attitude/calibration correlations.
            let current = raw.car_attitude_covariance();
            let c_nc = quat_to_dcm_f32(raw.nominal.car_attitude_quaternion());
            for axis in 0..3 {
                let extra = (car_variances[axis] - current[axis][axis]).max(0.0);
                for i in 0..3 {
                    for j in 0..3 {
                        raw.p[IDX_PSI_N + i][IDX_PSI_N + j] +=
                            c_nc[i][axis] * extra * c_nc[j][axis];
                    }
                }
            }
        } else {
            seed_sensor_attitude_covariance(raw, car_variances);
        }
        self.diagnostics.mark_running();
    }

    fn update(&self, mount_ready_changed: bool, navigation_started: bool) -> Update {
        self.update_with_gnss_events(mount_ready_changed, navigation_started, 0)
    }

    fn update_with_gnss_events(
        &self,
        mount_ready_changed: bool,
        navigation_started: bool,
        gnss_event_mask: u32,
    ) -> Update {
        let health = self.health();
        Update {
            state: health.state,
            mount_ready: self.mount_ready(),
            mount_ready_changed,
            navigation_usable: health.navigation_usable,
            navigation_started,
            mount_q_cs: self.mount_q_cs(),
            gnss_event_mask,
        }
    }

    fn initialize_ekf_from_gnss(&mut self, gnss: crate::ekf::GnssSample) {
        // Capture the active owner's mount before replacing the navigation state.
        // This also preserves the current EKF calibration during a GNSS reseed.
        let mount_q_cs = self.mount_q_cs();
        self.ekf = crate::ekf::Filter::new(self.cfg.noise.ekf);
        self.ekf
            .analysis_set_gnss_velocity_mount_gain_scale(self.gnss_velocity_mount_gain_scale);
        if self.anchor.valid {
            self.ekf.set_gravity_mss(self.anchor.gravity_mss);
        }
        self.ekf.set_freeze_misalignment_states(false);
        let manual_mount_mode = self.manual_mount_mode();
        let use_align_mount_covariance = self.cfg.use_align_mount_covariance_on_seed
            && self.internal_align_enabled
            && !self.ekf_initialized;
        let speed_h = sqrt_f32(
            gnss.vel_ned_mps[0] * gnss.vel_ned_mps[0] + gnss.vel_ned_mps[1] * gnss.vel_ned_mps[1],
        );
        let yaw = gnss.heading_rad.unwrap_or_else(|| {
            if speed_h >= self.cfg.yaw_init_speed_mps.max(1.0) {
                atan2_f32(gnss.vel_ned_mps[1], gnss.vel_ned_mps[0])
            } else {
                0.0
            }
        });
        let q_cs = mount_q_cs.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let q_ns = quat_multiply_f32(quat_from_yaw_f32(yaw), q_cs);
        self.ekf.init_nominal_from_gnss(q_ns, gnss);
        let raw = self.ekf.raw_mut();
        raw.nominal.q_cs0 = q_cs[0];
        raw.nominal.q_cs1 = q_cs[1];
        raw.nominal.q_cs2 = q_cs[2];
        raw.nominal.q_cs3 = q_cs[3];
        set_covariance_axis_block(
            &mut raw.p,
            IDX_B_W,
            [sq_f32(self.cfg.gyro_correction_init_sigma_radps); 3],
            true,
        );
        set_covariance_axis_block(
            &mut raw.p,
            IDX_B_F,
            [sq_f32(self.cfg.accel_correction_init_sigma_mps2); 3],
            true,
        );
        set_covariance_axis_block(
            &mut raw.p,
            IDX_PSI_C,
            [
                sq_f32(self.cfg.mount_roll_init_sigma_rad),
                sq_f32(self.cfg.mount_pitch_init_sigma_rad),
                sq_f32(self.cfg.mount_init_sigma_rad),
            ],
            true,
        );
        if manual_mount_mode {
            let mount_seed_var = sq_f32(MANUAL_MOUNT_SEED_SIGMA_RAD);
            set_covariance_axis_block(&mut raw.p, IDX_PSI_C, [mount_seed_var; 3], true);
        } else if use_align_mount_covariance {
            copy_mount_covariance_block(&mut raw.p, self.align.covariance_car());
        }
        seed_sensor_attitude_covariance(
            raw,
            [
                sq_f32(self.cfg.attitude_roll_init_sigma_rad),
                sq_f32(self.cfg.attitude_pitch_init_sigma_rad),
                sq_f32(self.cfg.yaw_init_sigma_rad),
            ],
        );
        self.last_ekf_gnss_fuse_t_s = Some(gnss.t_s);
        self.last_ekf_nhc_t_s = None;
        self.diagnostics.mark_initialized(gnss.t_s);
    }

    fn gnss_can_seed_yaw(&self, gnss: crate::ekf::GnssSample) -> bool {
        let speed_h = sqrt_f32(
            gnss.vel_ned_mps[0] * gnss.vel_ned_mps[0] + gnss.vel_ned_mps[1] * gnss.vel_ned_mps[1],
        );
        gnss.heading_rad.is_some()
            && speed_h
                > self
                    .cfg
                    .yaw_init_speed_mps
                    .max(MANUAL_MOUNT_YAW_SEED_MIN_SPEED_MPS)
    }

    fn align_handoff_ready(&mut self, coarse_ready: bool, t_s: f32) -> bool {
        if !coarse_ready {
            self.align_ready_since_t_s = None;
            return false;
        }
        let ready_since = *self.align_ready_since_t_s.get_or_insert(t_s);
        t_s - ready_since >= self.cfg.align_handoff_delay_s
    }

    fn fuse_signed_car_speed(&mut self, signed_speed_mps: f32) {
        self.ekf
            .fuse_car_speed_x(signed_speed_mps, self.cfg.r_vehicle_speed);
    }

    fn current_car_vector_from_sensor(&self, vector_s: [f32; 3]) -> [f32; 3] {
        let n = &self.ekf.raw().nominal;
        let c_cs = quat_to_dcm_f32([n.q_cs0, n.q_cs1, n.q_cs2, n.q_cs3]);
        mat_vec3_f32(c_cs, vector_s)
    }

    fn accumulate_interval_imu(&mut self, sample: ImuSample) {
        self.interval_imu_sum_gyro[0] += sample.gyro_radps[0];
        self.interval_imu_sum_gyro[1] += sample.gyro_radps[1];
        self.interval_imu_sum_gyro[2] += sample.gyro_radps[2];
        self.interval_imu_sum_accel[0] += sample.accel_mps2[0];
        self.interval_imu_sum_accel[1] += sample.accel_mps2[1];
        self.interval_imu_sum_accel[2] += sample.accel_mps2[2];
        self.interval_imu_count += 1;
    }

    fn try_gravity_init_align(&mut self, sample: ImuSample) {
        if !self.internal_align_enabled || self.align_initialized {
            return;
        }
        if let Some(mean) = self.gravity_seed.update(sample.t_s, sample.accel_mps2)
            && self.align.initialize_from_gravity(mean).is_ok()
        {
            self.align_initialized = true;
        }
    }

    fn prepare_local_gnss_sample(&mut self, sample: GnssSample) -> Option<crate::ekf::GnssSample> {
        if !self.anchor.valid {
            self.anchor = anchor_from_lla(sample.lat_deg, sample.lon_deg, sample.height_m);
            self.ekf.set_gravity_mss(self.anchor.gravity_mss);
        }
        let ecef = lla_to_ecef_f64(sample.lat_deg, sample.lon_deg, sample.height_m);
        let mut pos_ned = ecef_to_anchor_ned(&self.anchor, ecef);
        let horiz_dist = sqrt_f32(pos_ned[0] * pos_ned[0] + pos_ned[1] * pos_ned[1]);
        if horiz_dist > REANCHOR_DISTANCE_M {
            let new_anchor = anchor_from_lla(sample.lat_deg, sample.lon_deg, sample.height_m);
            self.rotate_nav_state_to_new_anchor(&new_anchor);
            self.anchor = new_anchor;
            self.ekf.set_gravity_mss(self.anchor.gravity_mss);
            self.reanchor_count += 1;
            self.last_reanchor = Some((sample.t_s, horiz_dist));
            self.align_prev_gnss = None;
            self.reset_interval_summary();
            pos_ned = [0.0; 3];
        }
        let (pos_std_m, vel_std_mps) = ekf_gnss_sigmas(sample.pos_std_m, sample.vel_std_mps);
        Some(crate::ekf::GnssSample {
            t_s: sample.t_s,
            pos_ned_m: pos_ned,
            vel_ned_mps: velocity_local_ned_to_anchor_ned(
                &self.anchor,
                sample.lat_deg,
                sample.lon_deg,
                sample.vel_ned_mps,
            ),
            pos_std_m,
            vel_std_mps,
            heading_rad: sample
                .heading_rad
                .map(|h| heading_local_to_anchor(&self.anchor, sample.lat_deg, sample.lon_deg, h)),
        })
    }

    fn rotate_nav_state_to_new_anchor(&mut self, new_anchor: &Anchor) {
        if !self.anchor.valid || !new_anchor.valid {
            return;
        }
        let c_en_old = transpose3_f32(self.anchor.c_ne);
        let r_n1_n0 = mat_mul3_f32(new_anchor.c_ne, c_en_old);

        if self.ekf_initialized {
            let raw = self.ekf.raw_mut();
            let p_n0 = [raw.nominal.pn, raw.nominal.pe, raw.nominal.pd];
            let v_n0 = [raw.nominal.vn, raw.nominal.ve, raw.nominal.vd];
            let p_ecef = [
                self.anchor.ecef_m[0]
                    + c_en_old[0][0] as f64 * p_n0[0] as f64
                    + c_en_old[0][1] as f64 * p_n0[1] as f64
                    + c_en_old[0][2] as f64 * p_n0[2] as f64,
                self.anchor.ecef_m[1]
                    + c_en_old[1][0] as f64 * p_n0[0] as f64
                    + c_en_old[1][1] as f64 * p_n0[1] as f64
                    + c_en_old[1][2] as f64 * p_n0[2] as f64,
                self.anchor.ecef_m[2]
                    + c_en_old[2][0] as f64 * p_n0[0] as f64
                    + c_en_old[2][1] as f64 * p_n0[1] as f64
                    + c_en_old[2][2] as f64 * p_n0[2] as f64,
            ];
            let p_n1 = ecef_to_anchor_ned(new_anchor, p_ecef);
            let v_n1 = mat_vec3_f32(r_n1_n0, v_n0);
            raw.nominal.pn = p_n1[0];
            raw.nominal.pe = p_n1[1];
            raw.nominal.pd = p_n1[2];
            raw.nominal.vn = v_n1[0];
            raw.nominal.ve = v_n1[1];
            raw.nominal.vd = v_n1[2];

            let q_n1_n0 = dcm_to_quat_f32(r_n1_n0);
            let q_old = [
                raw.nominal.q_ns0,
                raw.nominal.q_ns1,
                raw.nominal.q_ns2,
                raw.nominal.q_ns3,
            ];
            let mut q_new = quat_multiply_f32(q_n1_n0, q_old);
            normalize_quat_f32(&mut q_new);
            raw.nominal.q_ns0 = q_new[0];
            raw.nominal.q_ns1 = q_new[1];
            raw.nominal.q_ns2 = q_new[2];
            raw.nominal.q_ns3 = q_new[3];
            rotate_ekf_covariance_nav_blocks(&mut raw.p, r_n1_n0);
        }

        if let Some(mut last) = self.last_gnss {
            let pos_old = last.pos_ned_m;
            let v_n0 = last.vel_ned_mps;
            let last_ecef = [
                self.anchor.ecef_m[0]
                    + c_en_old[0][0] as f64 * pos_old[0] as f64
                    + c_en_old[0][1] as f64 * pos_old[1] as f64
                    + c_en_old[0][2] as f64 * pos_old[2] as f64,
                self.anchor.ecef_m[1]
                    + c_en_old[1][0] as f64 * pos_old[0] as f64
                    + c_en_old[1][1] as f64 * pos_old[1] as f64
                    + c_en_old[1][2] as f64 * pos_old[2] as f64,
                self.anchor.ecef_m[2]
                    + c_en_old[2][0] as f64 * pos_old[0] as f64
                    + c_en_old[2][1] as f64 * pos_old[1] as f64
                    + c_en_old[2][2] as f64 * pos_old[2] as f64,
            ];
            last.pos_ned_m = ecef_to_anchor_ned(new_anchor, last_ecef);
            last.vel_ned_mps = mat_vec3_f32(r_n1_n0, v_n0);
            last.heading_rad = None;
            self.last_gnss = Some(last);
        }

        if let Some(mut prev) = self.align_prev_gnss {
            prev.vel_ned_mps = mat_vec3_f32(r_n1_n0, prev.vel_ned_mps);
            self.align_prev_gnss = Some(prev);
        }
    }

    fn interval_summary(
        &self,
        prev_gnss: crate::ekf::GnssSample,
        curr_gnss: crate::ekf::GnssSample,
    ) -> Option<AlignWindowSummary> {
        let dt = curr_gnss.t_s - prev_gnss.t_s;
        if self.interval_imu_count == 0 || !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let inv = 1.0 / self.interval_imu_count as f32;
        let summary = AlignWindowSummary {
            dt,
            mean_gyro_s: [
                self.interval_imu_sum_gyro[0] * inv,
                self.interval_imu_sum_gyro[1] * inv,
                self.interval_imu_sum_gyro[2] * inv,
            ],
            mean_specific_force_s: [
                self.interval_imu_sum_accel[0] * inv,
                self.interval_imu_sum_accel[1] * inv,
                self.interval_imu_sum_accel[2] * inv,
            ],
            gnss_vel_prev_n: prev_gnss.vel_ned_mps,
            gnss_vel_curr_n: curr_gnss.vel_ned_mps,
            gnss_vel_prev_std_mps: prev_gnss.vel_std_mps,
            gnss_vel_curr_std_mps: curr_gnss.vel_std_mps,
            imu_sample_count: self.interval_imu_count,
        };
        Some(summary)
    }

    fn reset_interval_summary(&mut self) {
        self.interval_imu_sum_gyro = [0.0; 3];
        self.interval_imu_sum_accel = [0.0; 3];
        self.interval_imu_count = 0;
    }

    fn runtime_zero_velocity_active(
        &mut self,
        specific_force_s: [f32; 3],
        gyro_radps: [f32; 3],
    ) -> bool {
        let gyro_ema = self
            .zero_velocity_gyro_ema
            .update(vec_norm3_f32(gyro_radps), RUNTIME_ZERO_EMA_ALPHA);
        let accel_ema = self.zero_velocity_accel_err_ema.update(
            (vec_norm3_f32(specific_force_s) - GRAVITY_MPS2).abs(),
            RUNTIME_ZERO_EMA_ALPHA,
        );
        let low_dynamic =
            gyro_ema <= RUNTIME_ZERO_GYRO_RADPS && accel_ema <= RUNTIME_ZERO_ACCEL_NORM_ERR_MPS2;
        let low_speed = if self.ekf_initialized {
            self.ekf_speed_estimate_mps() <= RUNTIME_ZERO_SPEED_MPS
        } else {
            false
        };
        low_dynamic && low_speed
    }

    fn imu_epoch_nhc_variances(
        &mut self,
        t_s: f32,
        dt: f32,
        specific_force_car: [f32; 3],
        gyro_car: [f32; 3],
    ) -> Option<NhcEpoch> {
        let speed_allows_nhc = nhc_speed_allows_update(self.ekf_speed_estimate_mps());
        let nhc_active = runtime_nhc_active(specific_force_car, gyro_car) && speed_allows_nhc;
        let (obs_dt, last_t_s) =
            self.nhc_observation_interval(self.last_ekf_nhc_t_s, t_s, dt, nhc_active);
        self.last_ekf_nhc_t_s = last_t_s;
        let obs_dt = obs_dt?;
        let r_scale = nhc_observation_r_scale(obs_dt);
        Some(NhcEpoch {
            r_car_vel_y: self.cfg.r_car_vel_y * r_scale,
            r_car_vel_z: self.cfg.r_car_vel_z * r_scale,
            r_scale,
        })
    }

    fn nhc_observation_interval(
        &self,
        last_t_s: Option<f32>,
        t_s: f32,
        fallback_dt_s: f32,
        active: bool,
    ) -> (Option<f32>, Option<f32>) {
        if !active {
            return (None, Some(t_s));
        }
        let fallback_dt_s = fallback_dt_s.max(1.0e-3);
        let period_s = self.cfg.nhc_update_period_s;
        if period_s <= 0.0 {
            return (Some(fallback_dt_s), Some(t_s));
        }
        let Some(last_t_s) = last_t_s else {
            return (Some(fallback_dt_s), Some(t_s));
        };
        let elapsed_s = t_s - last_t_s;
        if elapsed_s + 1.0e-4 < period_s {
            return (None, Some(last_t_s));
        }
        (Some(elapsed_s.max(fallback_dt_s)), Some(t_s))
    }

    fn fuse_pending_gnss_at_imu(&mut self, imu_t_s: f32, nhc: Option<[f32; 2]>) -> (bool, u32) {
        let Some(gnss) = self.pending_ekf_gnss else {
            return (false, 0);
        };
        let age_s = imu_t_s - gnss.t_s;
        if age_s < -1.0e-6 {
            return (false, 0);
        }
        self.pending_ekf_gnss = None;
        let use_nhc = (0.0..=0.05).contains(&age_s).then_some(nhc).flatten();
        let gnss = self.rate_normalized_ekf_gnss(gnss);
        self.last_ekf_gnss_fuse_t_s = Some(gnss.t_s);
        let result =
            self.ekf
                .fuse_gps_nhc_batch(gnss, use_nhc.map(|r| r[0]), use_nhc.map(|r| r[1]));
        (use_nhc.is_some(), result.event_mask)
    }

    fn rate_normalized_ekf_gnss(&self, mut gnss: crate::ekf::GnssSample) -> crate::ekf::GnssSample {
        let Some(prev_t_s) = self.last_ekf_gnss_fuse_t_s else {
            return gnss;
        };
        let dt_s = gnss.t_s - prev_t_s;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return gnss;
        }

        // Normalize position information rate so higher GNSS rates do not make
        // position residuals disproportionately stiff.
        let r_scale = 1.0 / dt_s.clamp(1.0e-3, 1.0);
        let std_scale = sqrt_f32(r_scale);
        for std_m in &mut gnss.pos_std_m {
            *std_m *= std_scale;
        }
        gnss
    }

    fn clamp_ekf_corrections(&mut self) {
        let n = &mut self.ekf.raw_mut().nominal;
        let max_gyro = 1.5_f32.to_radians();
        let max_accel = 1.5;
        n.b_wx = n.b_wx.clamp(-max_gyro, max_gyro);
        n.b_wy = n.b_wy.clamp(-max_gyro, max_gyro);
        n.b_wz = n.b_wz.clamp(-max_gyro, max_gyro);
        n.b_fx = n.b_fx.clamp(-max_accel, max_accel);
        n.b_fy = n.b_fy.clamp(-max_accel, max_accel);
        n.b_fz = n.b_fz.clamp(-max_accel, max_accel);
    }

    fn ekf_speed_estimate_mps(&self) -> f32 {
        let nominal = &self.ekf.raw().nominal;
        vec_norm3_f32([nominal.vn, nominal.ve, nominal.vd])
    }

    fn ekf_navigation_rate_corrections(
        &self,
        gyro_sensor: [f32; 3],
        dt: f32,
    ) -> ([f32; 3], [f32; 3]) {
        if !self.anchor.valid || dt <= 0.0 {
            return (gyro_sensor, [0.0; 3]);
        }
        let Some(ekf) = self.ekf() else {
            return (gyro_sensor, [0.0; 3]);
        };
        let nominal = &ekf.nominal;
        // Propagation only needs latitude/height for Earth-rate and transport-rate
        // terms. Reanchors keep the local-NED origin within a few km, so this
        // small-distance approximation avoids a full ECEF->LLA conversion at
        // every IMU tick without materially changing the correction.
        let lat_deg = self.anchor.lat_deg as f32 + nominal.pn / 111_111.0;
        let height_m = self.anchor.height_m as f32 - nominal.pd;
        let (omega_ie_n, omega_en_n) =
            navigation_rates_ned_f32(lat_deg, height_m, [nominal.vn, nominal.ve, nominal.vd]);
        // The generated EKF propagation is a local-level NED model. The IMU
        // gyro measures sensor rate relative to inertial space. Subtract the
        // navigation frame's inertial rate, resolved directly in sensor axes,
        // before the local quaternion update. Apply the matching Coriolis and
        // transport velocity term in NED.
        let omega_in_n = add3_f32(omega_ie_n, omega_en_n);
        let c_ns = quat_to_dcm_f32([nominal.q_ns0, nominal.q_ns1, nominal.q_ns2, nominal.q_ns3]);
        let omega_in_s = mat_vec3_f32(transpose3_f32(c_ns), omega_in_n);
        let gyro_predict = sub3_f32(gyro_sensor, omega_in_s);
        let coriolis_rate = cross3_f32(
            add3_f32(scale3_f32(omega_ie_n, 2.0), omega_en_n),
            [nominal.vn, nominal.ve, nominal.vd],
        );
        let coriolis_delta_v_n = scale3_f32(coriolis_rate, -dt);
        (gyro_predict, coriolis_delta_v_n)
    }
}

impl Default for SensorFusion {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Ema {
    valid: bool,
    value: f32,
}

impl Ema {
    fn update(&mut self, sample: f32, alpha: f32) -> f32 {
        let alpha = alpha.clamp(1.0e-4, 1.0);
        if self.valid {
            self.value = (1.0 - alpha) * self.value + alpha * sample;
        } else {
            self.value = sample;
            self.valid = true;
        }
        self.value
    }
}

fn nhc_speed_allows_update(speed: f32) -> bool {
    speed > RUNTIME_NHC_MIN_SPEED_MPS
}

fn nhc_observation_r_scale(dt_s: f32) -> f32 {
    let dt_obs = if dt_s > 0.0 && dt_s.is_finite() {
        dt_s.min(1.0)
    } else {
        1.0
    };
    1.0 / dt_obs
}

fn runtime_nhc_active(f_c: [f32; 3], omega_c: [f32; 3]) -> bool {
    vec_norm3_f32(omega_c) < RUNTIME_NHC_MAX_GYRO_NORM_RADPS
        && (vec_norm3_f32(f_c) - GRAVITY_MPS2).abs() < RUNTIME_NHC_MAX_ACCEL_NORM_ERR_MPS2
}

fn car_speed_x_estimate(ekf: &crate::ekf::State) -> f32 {
    let n = &ekf.nominal;
    let c_cn = transpose3_f32(quat_to_dcm_f32(n.car_attitude_quaternion()));
    mat_vec3_f32(c_cn, [n.vn, n.ve, n.vd])[0]
}

fn anchor_from_lla(lat_deg: f64, lon_deg: f64, height_m: f64) -> Anchor {
    Anchor {
        valid: true,
        lat_deg,
        lon_deg,
        height_m,
        ecef_m: lla_to_ecef_f64(lat_deg, lon_deg, height_m),
        c_ne: ecef_to_ned_matrix_f32(lat_deg, lon_deg),
        gravity_mss: normal_gravity_mss_f64(lat_deg, height_m),
    }
}

fn ecef_to_anchor_ned(anchor: &Anchor, ecef_m: [f64; 3]) -> [f32; 3] {
    let diff = [
        (ecef_m[0] - anchor.ecef_m[0]) as f32,
        (ecef_m[1] - anchor.ecef_m[1]) as f32,
        (ecef_m[2] - anchor.ecef_m[2]) as f32,
    ];
    mat_vec3_f32(anchor.c_ne, diff)
}

fn velocity_local_ned_to_anchor_ned(
    anchor: &Anchor,
    lat_deg: f64,
    lon_deg: f64,
    vel_local_ned_mps: [f32; 3],
) -> [f32; 3] {
    let c_ne_local = ecef_to_ned_matrix_f32(lat_deg, lon_deg);
    let c_en_local = transpose3_f32(c_ne_local);
    let vel_ecef = mat_vec3_f32(c_en_local, vel_local_ned_mps);
    mat_vec3_f32(anchor.c_ne, vel_ecef)
}

fn heading_local_to_anchor(
    anchor: &Anchor,
    lat_deg: f64,
    lon_deg: f64,
    heading_local_rad: f32,
) -> f32 {
    let forward_local = [cos_f32(heading_local_rad), sin_f32(heading_local_rad), 0.0];
    let c_ne_local = ecef_to_ned_matrix_f32(lat_deg, lon_deg);
    let c_en_local = transpose3_f32(c_ne_local);
    let forward_ecef = mat_vec3_f32(c_en_local, forward_local);
    let forward_anchor = mat_vec3_f32(anchor.c_ne, forward_ecef);
    atan2_f32(forward_anchor[1], forward_anchor[0])
}

#[allow(clippy::needless_range_loop)]
fn rotate_ekf_covariance_nav_blocks(p: &mut [[f32; 18]; 18], r_n1_n0: [[f32; 3]; 3]) {
    let mut t = [[0.0; 18]; 18];
    for i in 0..18 {
        t[i][i] = 1.0;
    }
    for base in [IDX_POS_N, IDX_VEL_N, IDX_PSI_N] {
        for i in 0..3 {
            for j in 0..3 {
                t[base + i][base + j] = r_n1_n0[i][j];
            }
        }
    }

    let mut tmp = [[0.0; 18]; 18];
    for i in 0..18 {
        for j in 0..18 {
            for k in 0..18 {
                tmp[i][j] += t[i][k] * p[k][j];
            }
        }
    }
    let mut out = [[0.0; 18]; 18];
    for i in 0..18 {
        for j in 0..18 {
            for k in 0..18 {
                out[i][j] += tmp[i][k] * t[j][k];
            }
        }
    }
    *p = out;
}

fn ekf_gnss_sigmas(pos_std_m: [f32; 3], vel_std_mps: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let pos_avg = ((pos_std_m[0] + pos_std_m[1] + pos_std_m[2]) / 3.0).max(GNSS_POS_MIN_STD_M);
    let pos_std_m = [pos_avg, pos_avg, GNSS_VERTICAL_POS_STD_SCALE * pos_avg];
    let vel_std_mps = vel_std_mps.map(|v| v.max(GNSS_VEL_MIN_STD_MPS));
    (pos_std_m, vel_std_mps)
}

fn set_covariance_axis_block<const N: usize>(
    p: &mut [[f32; N]; N],
    base: usize,
    variances: [f32; 3],
    zero_cross: bool,
) {
    for axis in 0..3 {
        let i = base + axis;
        if zero_cross {
            for j in 0..N {
                p[i][j] = 0.0;
                p[j][i] = 0.0;
            }
        }
        p[i][i] = variances[axis];
    }
}

fn add_covariance_sigma<const N: usize>(p: &mut [[f32; N]; N], index: usize, sigma: f32) {
    if index < N && sigma.is_finite() && sigma > 0.0 {
        p[index][index] += sigma * sigma;
    }
}

fn sleep_gap_scale(gap_s: f32, max_gap_s: f32) -> f32 {
    if !gap_s.is_finite() || !max_gap_s.is_finite() || max_gap_s <= 0.0 {
        return 0.0;
    }
    sqrt_f32((gap_s.max(0.0) / max_gap_s).min(1.0))
}

/// Seed an independent car-attitude prior into the sensor-attitude state.
/// `psi_n = C_nc (psi_car_c + psi_c)`. Calibration cross-covariances must be
/// carried through this map; otherwise mounting uncertainty is counted twice
/// when deriving car attitude, or lost from the sensor attitude.
fn seed_sensor_attitude_covariance(state: &mut crate::ekf::State, car_variances: [f32; 3]) {
    let c_nc = quat_to_dcm_f32(state.nominal.car_attitude_quaternion());
    let mut combined = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            combined[i][j] = state.p[IDX_PSI_C + i][IDX_PSI_C + j];
        }
        combined[i][i] += car_variances[i];
    }
    let attitude_p = mat_mul3_f32(mat_mul3_f32(c_nc, combined), transpose3_f32(c_nc));
    for i in 0..3 {
        for j in 0..18 {
            state.p[IDX_PSI_N + i][j] = 0.0;
            state.p[j][IDX_PSI_N + i] = 0.0;
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            state.p[IDX_PSI_N + i][IDX_PSI_N + j] = attitude_p[i][j];
        }
        for j in IDX_B_F..18 {
            let cross = (0..3).map(|k| c_nc[i][k] * state.p[IDX_PSI_C + k][j]).sum();
            state.p[IDX_PSI_N + i][j] = cross;
            state.p[j][IDX_PSI_N + i] = cross;
        }
    }
}

fn copy_mount_covariance_block<const N: usize>(p: &mut [[f32; N]; N], align_p: [[f32; 3]; 3]) {
    for i in 0..3 {
        for j in 0..3 {
            p[IDX_PSI_C + i][IDX_PSI_C + j] = align_p[i][j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ekf_gnss_sample() -> crate::ekf::GnssSample {
        crate::ekf::GnssSample {
            t_s: 1.0,
            pos_ned_m: [0.0, 0.0, 0.0],
            vel_ned_mps: [5.0, 0.0, 0.0],
            pos_std_m: [1.0, 1.0, 1.5],
            vel_std_mps: [0.2, 0.2, 0.2],
            heading_rad: Some(0.0),
        }
    }

    #[test]
    fn ekf_seed_can_copy_align_mount_covariance() {
        let mut fusion = SensorFusion::new();
        fusion.set_use_align_mount_covariance_on_seed(true);
        fusion
            .align
            .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
            .unwrap();
        fusion.align_initialized = true;
        let expected = fusion.align.covariance_car();

        fusion.initialize_ekf_from_gnss(ekf_gnss_sample());

        let p = &fusion.ekf.raw().p;
        for (i, row) in expected.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert_eq!(p[15 + i][15 + j], *value);
            }
        }
    }

    #[test]
    fn ekf_seed_preserves_car_prior_and_correlates_sensor_attitude_with_mount() {
        let mut fusion = SensorFusion::new();
        fusion
            .align
            .initialize_from_gravity([-1.0, 0.0, -1.0])
            .unwrap();
        fusion.align_initialized = true;
        let mount_p = fusion.align.covariance_car();
        let q_cs = fusion.align.mount_quaternion();
        let yaw = 0.7;
        fusion.initialize_ekf_from_gnss(crate::ekf::GnssSample {
            heading_rad: Some(yaw),
            ..ekf_gnss_sample()
        });

        let raw = fusion.ekf.raw();
        let q_nc = quat_from_yaw_f32(yaw);
        let expected_sensor = quat_multiply_f32(q_nc, q_cs);
        for (actual, expected) in raw
            .nominal
            .sensor_attitude_quaternion()
            .into_iter()
            .zip(expected_sensor)
        {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        for (actual, expected) in raw.nominal.car_attitude_quaternion().into_iter().zip(q_nc) {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        let c_nc = quat_to_dcm_f32(q_nc);
        let expected_cross = mat_mul3_f32(c_nc, mount_p);
        let car_p = raw.car_attitude_covariance();
        let car_variances = [
            sq_f32(fusion.cfg.attitude_roll_init_sigma_rad),
            sq_f32(fusion.cfg.attitude_pitch_init_sigma_rad),
            sq_f32(fusion.cfg.yaw_init_sigma_rad),
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(raw.p[IDX_PSI_C + i][IDX_PSI_C + j], mount_p[i][j]);
                assert!(
                    (raw.p[IDX_PSI_N + i][IDX_PSI_C + j] - expected_cross[i][j]).abs() < 1.0e-6
                );
                let expected_car = if i == j { car_variances[i] } else { 0.0 };
                assert!((car_p[i][j] - expected_car).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn first_alignment_window_contains_only_its_gnss_interval() {
        let mut fusion = SensorFusion::new();
        for i in 0..=100 {
            let t_s = i as f32 * 0.02;
            fusion.process_imu(ImuSample {
                t_s,
                gyro_radps: [0.0; 3],
                accel_mps2: [if i > 75 { 0.2 } else { 0.1 }, 0.0, -GRAVITY_MPS2],
            });
            if i % 25 == 0 {
                fusion.process_gnss(GnssSample {
                    t_s,
                    lat_deg: 43.0,
                    lon_deg: -79.0,
                    height_m: 100.0,
                    vel_ned_mps: [0.0; 3],
                    pos_std_m: [1.0; 3],
                    vel_std_mps: [0.1; 3],
                    heading_rad: None,
                });
            }
        }
        let window = fusion
            .align_debug()
            .expect("gravity initialization completed")
            .window;
        assert_eq!(window.imu_sample_count, 25);
        assert_eq!(window.dt, 0.5);
        assert!((window.mean_specific_force_s[0] - 0.2).abs() < 1.0e-6);

        // Reconfiguration must also discard a partially accumulated interval.
        fusion.process_imu(ImuSample {
            t_s: 2.02,
            gyro_radps: [0.0; 3],
            accel_mps2: [0.3, 0.0, -GRAVITY_MPS2],
        });
        fusion.set_align_config(AlignConfig::default());
        assert_eq!(fusion.interval_imu_count, 0);
        assert_eq!(fusion.interval_imu_sum_accel, [0.0; 3]);
        assert!(fusion.align_debug().is_none());
    }

    #[test]
    fn ekf_seed_uses_configured_mount_covariance_when_align_covariance_handoff_is_disabled() {
        let mut fusion = SensorFusion::new();
        fusion.set_use_align_mount_covariance_on_seed(false);
        fusion
            .align
            .initialize_from_gravity([-1.0, 0.0, -1.0])
            .unwrap();
        fusion.align_initialized = true;

        fusion.initialize_ekf_from_gnss(ekf_gnss_sample());

        let p = &fusion.ekf.raw().p;
        assert_eq!(p[15][15], sq_f32(fusion.cfg.mount_roll_init_sigma_rad));
        assert_eq!(p[16][16], sq_f32(fusion.cfg.mount_pitch_init_sigma_rad));
        assert_eq!(p[17][17], sq_f32(fusion.cfg.mount_init_sigma_rad));
        assert_eq!(p[15][16], 0.0);
        assert_eq!(p[15][17], 0.0);
        assert_eq!(p[16][17], 0.0);
    }

    #[test]
    fn navigation_reseed_preserves_active_mount_and_covariance() {
        let mut fusion = SensorFusion::new();
        fusion
            .align
            .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
            .unwrap();
        fusion.align_initialized = true;
        fusion.initialize_ekf_from_gnss(ekf_gnss_sample());
        fusion.ekf_initialized = true;
        let active_mount = [0.5; 4];
        fusion.analysis_set_ekf_mount_quat(active_mount);
        let active_covariance = [
            [0.11, 0.012, -0.013],
            [0.012, 0.22, 0.023],
            [-0.013, 0.023, 0.33],
        ];
        {
            let raw = fusion.ekf.raw_mut();
            for i in IDX_B_F..18 {
                for j in IDX_B_F..18 {
                    raw.p[i][j] = if i == j { 0.1 } else { 0.0 };
                }
            }
            copy_mount_covariance_block(&mut raw.p, active_covariance);
            raw.p[IDX_B_F][IDX_PSI_C + 1] = 0.004;
            raw.p[IDX_PSI_C + 1][IDX_B_F] = 0.004;
            raw.p[IDX_B_W + 2][IDX_B_F + 1] = -0.002;
            raw.p[IDX_B_F + 1][IDX_B_W + 2] = -0.002;
            raw.nominal.b_wx = -0.003;
            raw.nominal.b_fx = 0.06;
        }
        let calibration_before = fusion.ekf.raw().p;

        // The coarse filter may be independently reset after handoff.
        fusion.set_align_config(AlignConfig::default());
        fusion.reseed_navigation_from_gnss_preserving_calibration(ekf_gnss_sample(), false);

        assert_eq!(fusion.mount_q_cs(), Some(active_mount));
        let raw = fusion.ekf.raw();
        for i in IDX_B_F..18 {
            for j in IDX_B_F..18 {
                assert_eq!(raw.p[i][j], calibration_before[i][j]);
            }
        }
        assert_eq!(raw.nominal.b_wx, -0.003);
        assert_eq!(raw.nominal.b_fx, 0.06);
        // Heading zero gives C_nc=I, so the sensor-attitude/correction
        // correlation equals the retained mount/correction correlation.
        assert!((raw.p[IDX_PSI_N + 1][IDX_B_F] - 0.004).abs() < 1.0e-6);
    }
}

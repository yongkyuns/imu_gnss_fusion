//! EKF runtime, public state structs, and standalone state helpers.
//!
//! Algorithm details are maintained in `docs/algorithms/ekf.md`.
//! The runtime filter is [`crate::ekf::Filter`]. Public structs in this module define the
//! generated-code and diagnostics data layout. Focused state-operation helpers
//! live under [`crate::ekf::state_ops`].
//!
//! Raw IMU deltas are resolved in sensor axes `s`. The stored attitude `q_ns`
//! maps sensor to local NED; `q_cs` maps sensor to car. Both rotation errors
//! multiply on the left, in navigation/car axes, and correction offsets are
//! added to raw sensor channels. Car attitude is derived as `q_nc=q_ns*q_sc`.

use libm::{atan2f, fabsf, sqrtf};

use crate::covariance::{self, SparseCovariancePolicy};
use crate::math::{mat_vec3_f32, quat_to_dcm_f32, transpose3_f32};
#[cfg(test)]
use crate::math::{normalize_quat_f32, quat_multiply_f32};
#[doc(hidden)]
pub mod generated;
pub mod state_ops;
mod types;

use crate::ProcessNoise;
use crate::fusion_types::{
    GNSS_EVENT_POSITION_ACCURACY_BYPASS, GNSS_EVENT_POSITION_CONSECUTIVE_REJECTED,
    GNSS_EVENT_POSITION_GAP_BYPASS, GNSS_EVENT_POSITION_REJECTED,
    GNSS_EVENT_VELOCITY_ACCURACY_BYPASS, GNSS_EVENT_VELOCITY_CONSECUTIVE_REJECTED,
    GNSS_EVENT_VELOCITY_GAP_BYPASS, GNSS_EVENT_VELOCITY_REJECTED,
};
pub use generated::ERROR_STATES;
use generated::NOISE_STATES;
pub use types::{
    GnssSample, GnssUpdateResult, IDX_B_F, IDX_B_W, IDX_POS_N, IDX_PSI_C, IDX_PSI_N, IDX_VEL_N,
    ImuDelta, NominalState, State, UPDATE_DIAG_TYPES, UpdateDiag,
};

const RUNTIME_ZERO_VEL_R_DIAG: f32 = 0.01;

const DIAG_GPS_POS: usize = 0;
const DIAG_GPS_VEL: usize = 1;
const DIAG_ZERO_VEL: usize = 2;
const DIAG_CAR_SPEED_X: usize = 3;
const DIAG_CAR_VEL_Y: usize = 4;
const DIAG_CAR_VEL_Z: usize = 5;
const DIAG_GPS_POS_D: usize = 6;
const DIAG_GPS_VEL_D: usize = 7;
const DIAG_ZERO_VEL_D: usize = 8;
const DIAG_CAR_ROLL_PRIOR: usize = 9;
const CAR_VEL_Y_SUPPORT: [usize; 8] = [
    IDX_VEL_N,
    IDX_VEL_N + 1,
    IDX_VEL_N + 2,
    IDX_PSI_N,
    IDX_PSI_N + 1,
    IDX_PSI_N + 2,
    IDX_PSI_C,
    IDX_PSI_C + 2,
];
const CAR_VEL_Z_SUPPORT: [usize; 8] = [
    IDX_VEL_N,
    IDX_VEL_N + 1,
    IDX_VEL_N + 2,
    IDX_PSI_N,
    IDX_PSI_N + 1,
    IDX_PSI_N + 2,
    IDX_PSI_C,
    IDX_PSI_C + 1,
];
const MAX_BATCH_OBS: usize = 8;
const GNSS_OUTLIER_GATE_SIGMA: f32 = 25.0;
const GNSS_OUTLIER_GAP_BYPASS_S: f32 = 3.0;
const GNSS_OUTLIER_CONSECUTIVE_REJECTION_EVENT_COUNT: u8 = 3;
const GNSS_OUTLIER_ACCURACY_IMPROVEMENT_RATIO: f32 = 0.5;

/// Rust EKF state machine with covariance and mount-control policy.
#[derive(Debug, Clone)]
pub struct Filter {
    raw: State,
    freeze_misalignment_states: bool,
    gravity_mss: f32,
    gnss_velocity_mount_gain_scale: f32,
    gnss_position_outlier_gate_sigma: f32,
    gnss_velocity_outlier_gate_sigma: f32,
    gnss_position_gate_state: GnssOutlierGateState,
    gnss_velocity_gate_state: GnssOutlierGateState,
}

#[derive(Debug, Clone, Copy, Default)]
struct GnssOutlierGateState {
    consecutive_rejections: u8,
    last_t_s: Option<f32>,
    last_accuracy_rms: Option<f32>,
    require_next_gate_pass: bool,
}

impl Filter {
    /// Creates a filter with identity attitude/mount and diagonal covariance.
    pub fn new(noise: ProcessNoise) -> Self {
        let mut raw = State {
            nominal: NominalState {
                q_ns0: 1.0,
                q_cs0: 1.0,
                ..NominalState::default()
            },
            p: [[0.0; ERROR_STATES]; ERROR_STATES],
            noise,
            update_diag: UpdateDiag::default(),
            ..State::default()
        };
        for i in 0..ERROR_STATES {
            raw.p[i][i] = 1.0;
        }
        Self {
            raw,
            freeze_misalignment_states: false,
            gravity_mss: generated::GRAVITY_MSS,
            gnss_velocity_mount_gain_scale: 1.0,
            gnss_position_outlier_gate_sigma: GNSS_OUTLIER_GATE_SIGMA,
            gnss_velocity_outlier_gate_sigma: GNSS_OUTLIER_GATE_SIGMA,
            gnss_position_gate_state: GnssOutlierGateState::default(),
            gnss_velocity_gate_state: GnssOutlierGateState::default(),
        }
    }

    /// Returns the raw EKF state.
    pub fn raw(&self) -> &State {
        &self.raw
    }

    /// Returns mutable access to the raw EKF state for integration code and diagnostics.
    pub fn raw_mut(&mut self) -> &mut State {
        &mut self.raw
    }

    /// Sets the local gravity magnitude used by nominal prediction and gravity observations.
    pub fn set_gravity_mss(&mut self, gravity_mss: f32) {
        if gravity_mss.is_finite() && gravity_mss > 0.0 {
            self.gravity_mss = gravity_mss;
        }
    }

    /// Returns the nominal navigation state.
    pub fn nominal(&self) -> &NominalState {
        &self.raw.nominal
    }

    /// Returns the error-state covariance matrix.
    pub fn covariance(&self) -> &[[f32; ERROR_STATES]; ERROR_STATES] {
        &self.raw.p
    }

    /// Enables or disables residual-mount state freezing.
    pub fn set_freeze_misalignment_states(&mut self, freeze: bool) {
        self.freeze_misalignment_states = freeze;
        if freeze {
            freeze_mount_covariance(&mut self.raw.p);
        }
    }

    /// Diagnostic-only scale for direct mount correction from GNSS velocity rows.
    ///
    /// `1.0` preserves the Kalman correction exactly. Values below one reduce
    /// only the direct mount-state injection from GNSS velocity rows; other
    /// state corrections and covariance propagation are left unchanged.
    pub fn analysis_set_gnss_velocity_mount_gain_scale(&mut self, scale: f32) {
        if scale.is_finite() && scale >= 0.0 {
            self.gnss_velocity_mount_gain_scale = scale;
        }
    }

    /// Sets the per-axis sigma gate used for the GNSS position update group.
    ///
    /// The default is `25.0`, so only physically implausible jumps are rejected
    /// by default. Passing `f32::INFINITY` disables position outlier rejection.
    pub fn set_gnss_position_outlier_gate_sigma(&mut self, gate_sigma: f32) {
        if gate_sigma >= 0.0 {
            self.gnss_position_outlier_gate_sigma = gate_sigma;
        }
    }

    /// Sets the per-axis sigma gate used for the GNSS velocity update group.
    ///
    /// The default is `25.0`, so only physically implausible jumps are rejected
    /// by default. Passing `f32::INFINITY` disables velocity outlier rejection.
    pub fn set_gnss_velocity_outlier_gate_sigma(&mut self, gate_sigma: f32) {
        if gate_sigma >= 0.0 {
            self.gnss_velocity_outlier_gate_sigma = gate_sigma;
        }
    }

    /// Requires the next GNSS position/velocity sample to pass the sigma gate
    /// without gap or accuracy-improvement bypass.
    pub fn require_next_gnss_gate_pass(&mut self) {
        self.gnss_position_gate_state.require_next_gate_pass = true;
        self.gnss_velocity_gate_state.require_next_gate_pass = true;
    }

    /// Reports whether residual-mount states are currently frozen.
    pub fn freeze_misalignment_states(&self) -> bool {
        self.freeze_misalignment_states
    }

    /// Initializes nominal attitude, velocity, and position from GNSS.
    ///
    /// `q_ns` is the sensor-to-navigation attitude and must satisfy `R(q_ns) = C_ns`, `x_n = C_ns x_s`.
    pub fn init_nominal_from_gnss(&mut self, q_ns: [f32; 4], gnss: GnssSample) {
        const DEFAULT_GYRO_CORRECTION_SIGMA_DPS: f32 = 0.125;
        const DEFAULT_ACCEL_CORRECTION_SIGMA_MPS2: f32 = 0.15;

        self.raw.nominal.q_ns0 = q_ns[0];
        self.raw.nominal.q_ns1 = q_ns[1];
        self.raw.nominal.q_ns2 = q_ns[2];
        self.raw.nominal.q_ns3 = q_ns[3];
        self.raw.nominal.vn = gnss.vel_ned_mps[0];
        self.raw.nominal.ve = gnss.vel_ned_mps[1];
        self.raw.nominal.vd = gnss.vel_ned_mps[2];
        self.raw.nominal.pn = gnss.pos_ned_m[0];
        self.raw.nominal.pe = gnss.pos_ned_m[1];
        self.raw.nominal.pd = gnss.pos_ned_m[2];
        self.raw.nominal.q_cs0 = 1.0;
        self.raw.nominal.q_cs1 = 0.0;
        self.raw.nominal.q_cs2 = 0.0;
        self.raw.nominal.q_cs3 = 0.0;

        self.raw.p = [[0.0; ERROR_STATES]; ERROR_STATES];
        let att_sigma_rad = 2.0 * core::f32::consts::PI / 180.0;
        let att_var = att_sigma_rad * att_sigma_rad;
        self.raw.p[IDX_PSI_N][IDX_PSI_N] = att_var;
        self.raw.p[IDX_PSI_N + 1][IDX_PSI_N + 1] = att_var;
        self.raw.p[IDX_PSI_N + 2][IDX_PSI_N + 2] = att_var;

        let vel_std = gnss.vel_std_mps[0]
            .max(gnss.vel_std_mps[1])
            .max(gnss.vel_std_mps[2])
            .max(0.2);
        let vel_var = vel_std * vel_std;
        self.raw.p[IDX_VEL_N][IDX_VEL_N] = vel_var;
        self.raw.p[IDX_VEL_N + 1][IDX_VEL_N + 1] = vel_var;
        self.raw.p[IDX_VEL_N + 2][IDX_VEL_N + 2] = vel_var;

        let pos_n = gnss.pos_std_m[0].max(0.5);
        let pos_e = gnss.pos_std_m[1].max(0.5);
        let pos_d = gnss.pos_std_m[2].max(0.5);
        self.raw.p[IDX_POS_N][IDX_POS_N] = pos_n * pos_n;
        self.raw.p[IDX_POS_N + 1][IDX_POS_N + 1] = pos_e * pos_e;
        self.raw.p[IDX_POS_N + 2][IDX_POS_N + 2] = pos_d * pos_d;

        let gyro_correction_sigma_radps =
            DEFAULT_GYRO_CORRECTION_SIGMA_DPS * core::f32::consts::PI / 180.0;
        let accel_correction_sigma_mps2 = DEFAULT_ACCEL_CORRECTION_SIGMA_MPS2;
        self.raw.p[IDX_B_W][IDX_B_W] = gyro_correction_sigma_radps * gyro_correction_sigma_radps;
        self.raw.p[IDX_B_W + 1][IDX_B_W + 1] =
            gyro_correction_sigma_radps * gyro_correction_sigma_radps;
        self.raw.p[IDX_B_W + 2][IDX_B_W + 2] =
            gyro_correction_sigma_radps * gyro_correction_sigma_radps;
        self.raw.p[IDX_B_F][IDX_B_F] = accel_correction_sigma_mps2 * accel_correction_sigma_mps2;
        self.raw.p[IDX_B_F + 1][IDX_B_F + 1] =
            accel_correction_sigma_mps2 * accel_correction_sigma_mps2;
        self.raw.p[IDX_B_F + 2][IDX_B_F + 2] =
            accel_correction_sigma_mps2 * accel_correction_sigma_mps2;
        if self.freeze_misalignment_states {
            freeze_mount_covariance(&mut self.raw.p);
        } else {
            let mount_residual_sigma_rad = 10.0 * core::f32::consts::PI / 180.0;
            self.raw.p[IDX_PSI_C][IDX_PSI_C] = mount_residual_sigma_rad * mount_residual_sigma_rad;
            self.raw.p[IDX_PSI_C + 1][IDX_PSI_C + 1] =
                mount_residual_sigma_rad * mount_residual_sigma_rad;
            self.raw.p[IDX_PSI_C + 2][IDX_PSI_C + 2] =
                mount_residual_sigma_rad * mount_residual_sigma_rad;
        }
        self.gnss_position_gate_state = GnssOutlierGateState {
            consecutive_rejections: 0,
            last_t_s: Some(gnss.t_s),
            last_accuracy_rms: accuracy_rms([
                gnss.pos_std_m[0] * gnss.pos_std_m[0],
                gnss.pos_std_m[1] * gnss.pos_std_m[1],
                gnss.pos_std_m[2] * gnss.pos_std_m[2],
            ]),
            require_next_gate_pass: false,
        };
        self.gnss_velocity_gate_state = GnssOutlierGateState {
            consecutive_rejections: 0,
            last_t_s: Some(gnss.t_s),
            last_accuracy_rms: accuracy_rms([
                gnss.vel_std_mps[0] * gnss.vel_std_mps[0],
                gnss.vel_std_mps[1] * gnss.vel_std_mps[1],
                gnss.vel_std_mps[2] * gnss.vel_std_mps[2],
            ]),
            require_next_gate_pass: false,
        };
    }

    /// Predicts nominal state and covariance from one raw sensor-frame IMU delta.
    pub fn predict(&mut self, imu: ImuDelta) {
        if imu.dt <= 0.0 || !imu.dt.is_finite() {
            return;
        }
        self.clear_last_batch_diag();
        let (f, g) = self.compute_error_transition_with_noise(imu);
        generated::predict_nominal_with_gravity(&mut self.raw.nominal, imu, self.gravity_mss);

        let dt = imu.dt;
        let mut q = [0.0; NOISE_STATES];
        // `gyro_var` and `accel_var` are continuous white-noise densities.
        // The generated G matrix maps those noises directly into attitude and
        // velocity error, so the discrete covariance is density * dt.
        q[0] = self.raw.noise.accel_var * dt;
        q[1] = q[0];
        q[2] = q[0];
        q[3] = self.raw.noise.gyro_var * dt;
        q[4] = q[3];
        q[5] = q[3];
        // Generated correction RW columns include a `dt` factor because the symbolic
        // model injects continuous correction-rate noise as `db = w_b * dt`. Use
        // density / dt here so G Q G^T contributes density * dt.
        q[6] = self.raw.noise.accel_correction_rw_var / dt;
        q[7] = q[6];
        q[8] = q[6];
        q[9] = self.raw.noise.gyro_correction_rw_var / dt;
        q[10] = q[9];
        q[11] = q[9];
        q[12] = if self.freeze_misalignment_states {
            0.0
        } else {
            self.raw.noise.mount_align_rw_var_axis(0) * dt
        };
        q[13] = if self.freeze_misalignment_states {
            0.0
        } else {
            self.raw.noise.mount_align_rw_var_axis(1) * dt
        };
        q[14] = if self.freeze_misalignment_states {
            0.0
        } else {
            self.raw.noise.mount_align_rw_var_axis(2) * dt
        };

        self.raw.p = predict_covariance_sparse(&f, &g, &self.raw.p, &q);
        covariance::symmetrize(&mut self.raw.p);
        if self.freeze_misalignment_states {
            freeze_mount_covariance(&mut self.raw.p);
        }
    }

    /// Computes the generated error-state transition matrix for an IMU delta.
    pub fn compute_error_transition(&self, imu: ImuDelta) -> [[f32; ERROR_STATES]; ERROR_STATES] {
        self.compute_error_transition_with_noise(imu).0
    }

    /// Computes generated error-state transition and noise-input matrices.
    pub fn compute_error_transition_with_noise(
        &self,
        imu: ImuDelta,
    ) -> (
        [[f32; ERROR_STATES]; ERROR_STATES],
        [[f32; NOISE_STATES]; ERROR_STATES],
    ) {
        generated::error_transition_with_gravity(&self.raw.nominal, imu, self.gravity_mss)
    }

    /// Fuses GNSS position and velocity.
    pub fn fuse_gps(&mut self, sample: GnssSample) -> GnssUpdateResult {
        let mut result = GnssUpdateResult::default();
        let pos_residuals = [
            sample.pos_ned_m[0] - self.raw.nominal.pn,
            sample.pos_ned_m[1] - self.raw.nominal.pe,
            sample.pos_ned_m[2] - self.raw.nominal.pd,
        ];
        let pos_variances = [
            sample.pos_std_m[0] * sample.pos_std_m[0],
            sample.pos_std_m[1] * sample.pos_std_m[1],
            sample.pos_std_m[2] * sample.pos_std_m[2],
        ];
        if self.gnss_group_passes_per_axis_sigma_gate(
            sample.t_s,
            IDX_POS_N,
            pos_residuals,
            pos_variances,
            true,
            &mut result,
        ) {
            self.fuse_gps_pos_n(sample.pos_ned_m[0], pos_variances[0]);
            self.fuse_gps_pos_e(sample.pos_ned_m[1], pos_variances[1]);
            self.fuse_gps_pos_d(sample.pos_ned_m[2], pos_variances[2]);
        }

        let vel_residuals = [
            sample.vel_ned_mps[0] - self.raw.nominal.vn,
            sample.vel_ned_mps[1] - self.raw.nominal.ve,
            sample.vel_ned_mps[2] - self.raw.nominal.vd,
        ];
        let vel_variances = [
            sample.vel_std_mps[0] * sample.vel_std_mps[0],
            sample.vel_std_mps[1] * sample.vel_std_mps[1],
            sample.vel_std_mps[2] * sample.vel_std_mps[2],
        ];
        if self.gnss_group_passes_per_axis_sigma_gate(
            sample.t_s,
            IDX_VEL_N,
            vel_residuals,
            vel_variances,
            false,
            &mut result,
        ) {
            self.fuse_gps_vel_n(sample.vel_ned_mps[0], vel_variances[0]);
            self.fuse_gps_vel_e(sample.vel_ned_mps[1], vel_variances[1]);
            self.fuse_gps_vel_d(sample.vel_ned_mps[2], vel_variances[2]);
        }
        result
    }

    /// Fuses GNSS position/velocity and optional lateral/vertical NHC rows as one batch.
    ///
    /// All rows are linearized at the same nominal state, one error state is
    /// solved, and the nominal is injected once. Running this at GNSS rate keeps
    /// the cost bounded while preserving the important GNSS/NHC covariance
    /// allocation.
    pub fn fuse_gps_nhc_batch(
        &mut self,
        sample: GnssSample,
        r_car_vel_y: Option<f32>,
        r_car_vel_z: Option<f32>,
    ) -> GnssUpdateResult {
        let mut result = GnssUpdateResult::default();
        let mut h_rows = [[0.0; ERROR_STATES]; MAX_BATCH_OBS];
        let mut residuals = [0.0; MAX_BATCH_OBS];
        let mut variances = [0.0; MAX_BATCH_OBS];
        let mut diag_types = [0usize; MAX_BATCH_OBS];
        let mut obs_count = 0usize;

        let pos_residuals = [
            sample.pos_ned_m[0] - self.raw.nominal.pn,
            sample.pos_ned_m[1] - self.raw.nominal.pe,
            sample.pos_ned_m[2] - self.raw.nominal.pd,
        ];
        let pos_variances = [
            sample.pos_std_m[0] * sample.pos_std_m[0],
            sample.pos_std_m[1] * sample.pos_std_m[1],
            sample.pos_std_m[2] * sample.pos_std_m[2],
        ];
        if self.gnss_group_passes_per_axis_sigma_gate(
            sample.t_s,
            IDX_POS_N,
            pos_residuals,
            pos_variances,
            true,
            &mut result,
        ) {
            for axis in 0..3 {
                push_batch_row(
                    &mut h_rows,
                    &mut residuals,
                    &mut variances,
                    &mut diag_types,
                    &mut obs_count,
                    gps_axis_h(IDX_POS_N + axis),
                    pos_residuals[axis],
                    pos_variances[axis],
                    if axis == 2 {
                        DIAG_GPS_POS_D
                    } else {
                        DIAG_GPS_POS
                    },
                );
            }
        }

        let vel_residuals = [
            sample.vel_ned_mps[0] - self.raw.nominal.vn,
            sample.vel_ned_mps[1] - self.raw.nominal.ve,
            sample.vel_ned_mps[2] - self.raw.nominal.vd,
        ];
        let vel_variances = [
            sample.vel_std_mps[0] * sample.vel_std_mps[0],
            sample.vel_std_mps[1] * sample.vel_std_mps[1],
            sample.vel_std_mps[2] * sample.vel_std_mps[2],
        ];
        if self.gnss_group_passes_per_axis_sigma_gate(
            sample.t_s,
            IDX_VEL_N,
            vel_residuals,
            vel_variances,
            false,
            &mut result,
        ) {
            for axis in 0..3 {
                push_batch_row(
                    &mut h_rows,
                    &mut residuals,
                    &mut variances,
                    &mut diag_types,
                    &mut obs_count,
                    gps_axis_h(IDX_VEL_N + axis),
                    vel_residuals[axis],
                    vel_variances[axis],
                    if axis == 2 {
                        DIAG_GPS_VEL_D
                    } else {
                        DIAG_GPS_VEL
                    },
                );
            }
        }

        let v_car = nominal_car_velocity(&self.raw.nominal);
        if let Some(r) = r_car_vel_y.filter(|r| *r > 0.0 && r.is_finite()) {
            let obs = generated::car_vel_y_observation(&self.raw.nominal, &self.raw.p, r);
            push_batch_row(
                &mut h_rows,
                &mut residuals,
                &mut variances,
                &mut diag_types,
                &mut obs_count,
                obs.h,
                -v_car[1],
                r,
                DIAG_CAR_VEL_Y,
            );
        }
        if let Some(r) = r_car_vel_z.filter(|r| *r > 0.0 && r.is_finite()) {
            let obs = generated::car_vel_z_observation(&self.raw.nominal, &self.raw.p, r);
            push_batch_row(
                &mut h_rows,
                &mut residuals,
                &mut variances,
                &mut diag_types,
                &mut obs_count,
                obs.h,
                -v_car[2],
                r,
                DIAG_CAR_VEL_Z,
            );
        }

        self.fuse_batch(obs_count, &h_rows, &residuals, &variances, &diag_types);
        result
    }

    /// Applies a zero-velocity pseudo-measurement on all NED velocity axes.
    pub fn fuse_zero_vel(&mut self, r_zero_vel: f32) {
        self.fuse_gps_vel_n_impl(0.0, r_zero_vel, true);
        self.fuse_gps_vel_e_impl(0.0, r_zero_vel, true);
        self.fuse_gps_vel_d_impl(0.0, r_zero_vel, true);
    }

    /// Fuses forward vehicle speed as a car-frame X velocity observation.
    pub fn fuse_car_speed_x(&mut self, speed_mps: f32, r_speed: f32) {
        let obs = generated::car_vel_x_observation(&self.raw.nominal, &self.raw.p, r_speed);
        let v_car = nominal_car_velocity(&self.raw.nominal);
        let innovation = speed_mps - v_car[0];
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        self.record_update_diag(DIAG_CAR_SPEED_X, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    /// Fuses lateral and vertical nonholonomic car-frame velocity constraints.
    pub fn fuse_car_vel(&mut self, r_car_vel: f32) {
        self.fuse_car_vel_yz(r_car_vel, r_car_vel);
    }

    /// Fuses lateral and vertical nonholonomic car-frame velocity constraints with
    /// separate measurement variances for the vehicle Y and Z axes.
    pub fn fuse_car_vel_yz(&mut self, r_car_vel_y: f32, r_car_vel_z: f32) {
        self.fuse_car_vel_yz_batch(r_car_vel_y, r_car_vel_z);
    }

    /// Fuses a Chapter-6-style soft prior that vehicle roll is near zero.
    ///
    /// This is not a mount-roll measurement. It anchors the vehicle-roll side
    /// of the vehicle/mount roll split and can therefore push the EKF to
    /// explain persistent sensor roll as mount roll. It is useful as an explicit
    /// flat-road prior, but it is not bank-safe. The [`crate::SensorFusion`]
    /// facade currently enables it by default with a density of `0.1`.
    pub fn fuse_car_roll_prior(&mut self, r_car_roll: f32) {
        if r_car_roll <= 0.0 || !r_car_roll.is_finite() {
            return;
        }
        let h0 = car_roll_rad(&self.raw.nominal);
        if !h0.is_finite() {
            return;
        }
        let obs = generated::car_roll_prior_observation(&self.raw.nominal, &self.raw.p, r_car_roll);
        if obs.s <= 0.0 || !obs.s.is_finite() {
            return;
        }

        let innovation = -h0;
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        self.record_update_diag(DIAG_CAR_ROLL_PRIOR, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_pos_n(&mut self, pos_n: f32, r_pos_n: f32) {
        let obs = generated::gps_pos_n_observation(&self.raw.p, r_pos_n);
        let innovation = pos_n - self.raw.nominal.pn;
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        self.record_update_diag(DIAG_GPS_POS, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_pos_e(&mut self, pos_e: f32, r_pos_e: f32) {
        let obs = generated::gps_pos_e_observation(&self.raw.p, r_pos_e);
        let innovation = pos_e - self.raw.nominal.pe;
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        self.record_update_diag(DIAG_GPS_POS, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_pos_d(&mut self, pos_d: f32, r_pos_d: f32) {
        let obs = generated::gps_pos_d_observation(&self.raw.p, r_pos_d);
        let innovation = pos_d - self.raw.nominal.pd;
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        self.record_update_diag(DIAG_GPS_POS_D, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_vel_n(&mut self, vel_n: f32, r_vel_n: f32) {
        self.fuse_gps_vel_n_impl(vel_n, r_vel_n, false);
    }

    fn fuse_gps_vel_n_impl(&mut self, vel_n: f32, r_vel_n: f32, block_mount: bool) {
        let innovation = vel_n - self.raw.nominal.vn;
        let obs = generated::gps_vel_n_observation(&self.raw.p, r_vel_n);
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        if block_mount {
            block_mount_injection(&mut k);
            block_mount_injection(&mut dx);
        } else {
            scale_mount_entries(&mut k, &mut dx, self.gnss_velocity_mount_gain_scale);
        }
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        let diag = if r_vel_n == RUNTIME_ZERO_VEL_R_DIAG {
            DIAG_ZERO_VEL
        } else {
            DIAG_GPS_VEL
        };
        self.record_update_diag(diag, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_vel_e(&mut self, vel_e: f32, r_vel_e: f32) {
        self.fuse_gps_vel_e_impl(vel_e, r_vel_e, false);
    }

    fn fuse_gps_vel_e_impl(&mut self, vel_e: f32, r_vel_e: f32, block_mount: bool) {
        let innovation = vel_e - self.raw.nominal.ve;
        let obs = generated::gps_vel_e_observation(&self.raw.p, r_vel_e);
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        if block_mount {
            block_mount_injection(&mut k);
            block_mount_injection(&mut dx);
        } else {
            scale_mount_entries(&mut k, &mut dx, self.gnss_velocity_mount_gain_scale);
        }
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        let diag = if r_vel_e == RUNTIME_ZERO_VEL_R_DIAG {
            DIAG_ZERO_VEL
        } else {
            DIAG_GPS_VEL
        };
        self.record_update_diag(diag, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    fn fuse_gps_vel_d(&mut self, vel_d: f32, r_vel_d: f32) {
        self.fuse_gps_vel_d_impl(vel_d, r_vel_d, false);
    }

    fn fuse_gps_vel_d_impl(&mut self, vel_d: f32, r_vel_d: f32, block_mount: bool) {
        let innovation = vel_d - self.raw.nominal.vd;
        let obs = generated::gps_vel_d_observation(&self.raw.p, r_vel_d);
        let mut k = obs.k;
        let mut dx = gain_dx(k, innovation);
        if block_mount {
            block_mount_injection(&mut k);
            block_mount_injection(&mut dx);
        } else {
            scale_mount_entries(&mut k, &mut dx, self.gnss_velocity_mount_gain_scale);
        }
        self.freeze_mount_update_if_needed(&mut k, &mut dx);
        let diag = if r_vel_d == RUNTIME_ZERO_VEL_R_DIAG {
            DIAG_ZERO_VEL_D
        } else {
            DIAG_GPS_VEL_D
        };
        self.record_update_diag(diag, innovation, obs.s, &obs.h, &k, &dx);
        self.fuse_measurement(obs.s, &obs.h, &k, &dx);
    }

    #[allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
    fn fuse_car_vel_yz_batch(&mut self, r_car_vel_y: f32, r_car_vel_z: f32) {
        self.clear_last_batch_diag();
        let obs_y = generated::car_vel_y_observation(&self.raw.nominal, &self.raw.p, r_car_vel_y);
        let obs_z = generated::car_vel_z_observation(&self.raw.nominal, &self.raw.p, r_car_vel_z);
        let v_car = nominal_car_velocity(&self.raw.nominal);
        let observations = [
            (obs_y, -v_car[1], r_car_vel_y, DIAG_CAR_VEL_Y),
            (obs_z, -v_car[2], r_car_vel_z, DIAG_CAR_VEL_Z),
        ];
        let mut dx = [0.0; ERROR_STATES];
        let mut obs_count = 0usize;

        for (obs_index, (obs, residual, r_car_vel, diag_type)) in
            observations.into_iter().enumerate()
        {
            if r_car_vel <= 0.0 || !r_car_vel.is_finite() {
                continue;
            }
            let support = if obs_index == 0 {
                &CAR_VEL_Y_SUPPORT
            } else {
                &CAR_VEL_Z_SUPPORT
            };
            let mut ph = [0.0; ERROR_STATES];
            let mut s = r_car_vel;
            let mut hd = 0.0;
            for i in 0..ERROR_STATES {
                for &state in support {
                    ph[i] += self.raw.p[i][state] * obs.h[state];
                }
            }
            for &state in support {
                s += obs.h[state] * ph[state];
                hd += obs.h[state] * dx[state];
            }
            if s <= 0.0 || !s.is_finite() {
                continue;
            }
            let effective_residual = residual - hd;
            let alpha = effective_residual / s;
            let mut diag_k = [0.0; ERROR_STATES];
            let mut diag_dx = [0.0; ERROR_STATES];
            for i in 0..ERROR_STATES {
                diag_k[i] = ph[i] / s;
                diag_dx[i] = ph[i] * alpha;
            }
            self.freeze_mount_update_if_needed(&mut diag_k, &mut diag_dx);
            for i in 0..ERROR_STATES {
                dx[i] += diag_dx[i];
            }
            if obs_count < MAX_BATCH_OBS {
                self.raw.last_obs_types[obs_count] = diag_type as i32;
                self.raw.last_residuals[obs_count] = residual;
                self.raw.last_effective_residuals[obs_count] = effective_residual;
                self.raw.last_innovation_vars[obs_count] = s;
                self.raw.last_h_by_obs[obs_count] = obs.h;
                self.raw.last_k_by_obs[obs_count] = diag_k;
                self.raw.last_dx_by_obs[obs_count] = diag_dx;
                obs_count += 1;
            }
            self.record_update_diag(diag_type, effective_residual, s, &obs.h, &diag_k, &diag_dx);
            for i in 0..ERROR_STATES {
                for j in i..ERROR_STATES {
                    let updated = self.raw.p[i][j] - diag_k[i] * ph[j] - ph[i] * diag_k[j]
                        + s * diag_k[i] * diag_k[j];
                    self.raw.p[i][j] = updated;
                    self.raw.p[j][i] = updated;
                }
            }
        }

        self.raw.update_diag.last_dx_psi_cx = dx[IDX_PSI_C];
        self.raw.update_diag.last_dx_psi_cy = dx[IDX_PSI_C + 1];
        self.raw.update_diag.last_dx_psi_cz = dx[IDX_PSI_C + 2];
        self.raw.last_dx = dx;
        self.raw.last_obs_count = obs_count as i32;
        inject_error_state(&mut self.raw.nominal, &dx);
        apply_reset(&mut self.raw.p, &dx);
        if self.freeze_misalignment_states {
            freeze_mount_covariance(&mut self.raw.p);
        }
    }

    fn fuse_measurement(
        &mut self,
        innovation_var: f32,
        h: &[f32; ERROR_STATES],
        k: &[f32; ERROR_STATES],
        dx: &[f32; ERROR_STATES],
    ) {
        self.clear_last_batch_diag();
        update_covariance_joseph_scalar(&mut self.raw.p, innovation_var, h, k);
        inject_error_state(&mut self.raw.nominal, dx);
        apply_reset(&mut self.raw.p, dx);
        if self.freeze_misalignment_states {
            freeze_mount_covariance(&mut self.raw.p);
        }
    }

    fn fuse_batch(
        &mut self,
        obs_count: usize,
        h_rows: &[[f32; ERROR_STATES]; MAX_BATCH_OBS],
        residuals: &[f32; MAX_BATCH_OBS],
        variances: &[f32; MAX_BATCH_OBS],
        diag_types: &[usize; MAX_BATCH_OBS],
    ) {
        self.clear_last_batch_diag();
        if obs_count == 0 || obs_count > MAX_BATCH_OBS {
            return;
        }
        let mut dx = [0.0; ERROR_STATES];
        let mut recorded_obs = 0usize;

        for row in 0..obs_count {
            let h = &h_rows[row];
            let mut ph = [0.0; ERROR_STATES];
            let mut s = variances[row];
            for i in 0..ERROR_STATES {
                for state in 0..ERROR_STATES {
                    ph[i] += self.raw.p[i][state] * h[state];
                }
            }
            for state in 0..ERROR_STATES {
                s += h[state] * ph[state];
            }
            if s <= 0.0 || !s.is_finite() {
                continue;
            }
            let mut hd = 0.0;
            for state in 0..ERROR_STATES {
                hd += h[state] * dx[state];
            }
            let effective_residual = residuals[row] - hd;
            let alpha = effective_residual / s;
            let mut k = [0.0; ERROR_STATES];
            let mut row_dx = [0.0; ERROR_STATES];
            for i in 0..ERROR_STATES {
                k[i] = ph[i] / s;
                row_dx[i] = ph[i] * alpha;
            }
            if self.freeze_misalignment_states {
                block_mount_injection(&mut k);
                block_mount_injection(&mut row_dx);
            } else if matches!(diag_types[row], DIAG_GPS_VEL | DIAG_GPS_VEL_D) {
                scale_mount_entries(&mut k, &mut row_dx, self.gnss_velocity_mount_gain_scale);
            }
            for i in 0..ERROR_STATES {
                dx[i] += row_dx[i];
            }
            if recorded_obs < MAX_BATCH_OBS {
                self.raw.last_obs_types[recorded_obs] = diag_types[row] as i32;
                self.raw.last_residuals[recorded_obs] = residuals[row];
                self.raw.last_effective_residuals[recorded_obs] = effective_residual;
                self.raw.last_innovation_vars[recorded_obs] = s;
                self.raw.last_h_by_obs[recorded_obs] = *h;
                self.raw.last_k_by_obs[recorded_obs] = k;
                self.raw.last_dx_by_obs[recorded_obs] = row_dx;
                recorded_obs += 1;
            }
            self.record_update_diag(diag_types[row], effective_residual, s, h, &k, &row_dx);
            for i in 0..ERROR_STATES {
                for j in i..ERROR_STATES {
                    let value = self.raw.p[i][j] - k[i] * ph[j] - ph[i] * k[j] + s * k[i] * k[j];
                    self.raw.p[i][j] = value;
                    self.raw.p[j][i] = value;
                }
            }
        }
        self.raw.update_diag.last_dx_psi_cx = dx[IDX_PSI_C];
        self.raw.update_diag.last_dx_psi_cy = dx[IDX_PSI_C + 1];
        self.raw.update_diag.last_dx_psi_cz = dx[IDX_PSI_C + 2];
        self.raw.last_dx = dx;
        self.raw.last_obs_count = recorded_obs as i32;

        inject_error_state(&mut self.raw.nominal, &dx);
        apply_reset(&mut self.raw.p, &dx);
        if self.freeze_misalignment_states {
            freeze_mount_covariance(&mut self.raw.p);
        }
    }

    fn gnss_group_passes_per_axis_sigma_gate(
        &mut self,
        t_s: f32,
        state_base: usize,
        residuals: [f32; 3],
        variances: [f32; 3],
        position_group: bool,
        result: &mut GnssUpdateResult,
    ) -> bool {
        let gate_sigma = if position_group {
            self.gnss_position_outlier_gate_sigma
        } else {
            self.gnss_velocity_outlier_gate_sigma
        };
        if gate_sigma.is_infinite() {
            return true;
        }
        let gate_failed = !gnss_group_passes_per_axis_sigma_gate(
            &self.raw.p,
            state_base,
            residuals,
            variances,
            gate_sigma,
        );
        let accuracy_rms = accuracy_rms(variances);
        let state = if position_group {
            &mut self.gnss_position_gate_state
        } else {
            &mut self.gnss_velocity_gate_state
        };
        let bits = if position_group {
            GnssGateEventBits {
                rejected: GNSS_EVENT_POSITION_REJECTED,
                consecutive_rejected: GNSS_EVENT_POSITION_CONSECUTIVE_REJECTED,
                gap_bypass: GNSS_EVENT_POSITION_GAP_BYPASS,
                accuracy_bypass: GNSS_EVENT_POSITION_ACCURACY_BYPASS,
            }
        } else {
            GnssGateEventBits {
                rejected: GNSS_EVENT_VELOCITY_REJECTED,
                consecutive_rejected: GNSS_EVENT_VELOCITY_CONSECUTIVE_REJECTED,
                gap_bypass: GNSS_EVENT_VELOCITY_GAP_BYPASS,
                accuracy_bypass: GNSS_EVENT_VELOCITY_ACCURACY_BYPASS,
            }
        };
        let (accepted, event_mask) =
            apply_gnss_gate_policy(state, t_s, gate_failed, accuracy_rms, bits);
        result.event_mask |= event_mask;
        accepted
    }

    fn clear_last_batch_diag(&mut self) {
        self.raw.last_dx = [0.0; ERROR_STATES];
        self.raw.last_h_by_obs = [[0.0; ERROR_STATES]; 8];
        self.raw.last_dx_by_obs = [[0.0; ERROR_STATES]; 8];
        self.raw.last_k_by_obs = [[0.0; ERROR_STATES]; 8];
        self.raw.last_obs_count = 0;
        self.raw.last_obs_types = [0; 8];
        self.raw.last_residuals = [0.0; 8];
        self.raw.last_effective_residuals = [0.0; 8];
        self.raw.last_innovation_vars = [0.0; 8];
    }

    fn freeze_mount_update_if_needed(
        &self,
        k: &mut [f32; ERROR_STATES],
        dx: &mut [f32; ERROR_STATES],
    ) {
        if self.freeze_misalignment_states {
            block_mount_injection(k);
            block_mount_injection(dx);
        }
    }

    fn record_update_diag(
        &mut self,
        diag_type: usize,
        innovation: f32,
        innovation_var: f32,
        h: &[f32; ERROR_STATES],
        k: &[f32; ERROR_STATES],
        dx: &[f32; ERROR_STATES],
    ) {
        if diag_type >= UPDATE_DIAG_TYPES {
            return;
        }
        let diag = &mut self.raw.update_diag;
        diag.total_updates += 1;
        diag.type_counts[diag_type] += 1;
        diag.sum_dx_psi_nx[diag_type] += dx[IDX_PSI_N];
        diag.sum_abs_dx_psi_nx[diag_type] += fabsf(dx[IDX_PSI_N]);
        diag.sum_dx_psi_nz[diag_type] += dx[IDX_PSI_N + 2];
        diag.sum_abs_dx_psi_nz[diag_type] += fabsf(dx[IDX_PSI_N + 2]);
        diag.sum_dx_psi_ny[diag_type] += dx[IDX_PSI_N + 1];
        diag.sum_abs_dx_psi_ny[diag_type] += fabsf(dx[IDX_PSI_N + 1]);
        diag.sum_dx_vel_n[diag_type] += dx[IDX_VEL_N];
        diag.sum_dx_vel_e[diag_type] += dx[IDX_VEL_N + 1];
        diag.sum_dx_vel_d[diag_type] += dx[IDX_VEL_N + 2];
        diag.sum_abs_dx_vel_n[diag_type] += fabsf(dx[IDX_VEL_N]);
        diag.sum_abs_dx_vel_e[diag_type] += fabsf(dx[IDX_VEL_N + 1]);
        diag.sum_abs_dx_vel_d[diag_type] += fabsf(dx[IDX_VEL_N + 2]);
        diag.sum_abs_dx_vel_h[diag_type] +=
            sqrtf(dx[IDX_VEL_N] * dx[IDX_VEL_N] + dx[IDX_VEL_N + 1] * dx[IDX_VEL_N + 1]);
        diag.sum_dx_b_wz[diag_type] += dx[IDX_B_W + 2];
        diag.sum_abs_dx_b_wz[diag_type] += fabsf(dx[IDX_B_W + 2]);
        for axis in 0..3 {
            diag.sum_dx_b_w[diag_type][axis] += dx[IDX_B_W + axis];
            diag.sum_abs_dx_b_w[diag_type][axis] += fabsf(dx[IDX_B_W + axis]);
            diag.sum_dx_b_f[diag_type][axis] += dx[IDX_B_F + axis];
            diag.sum_abs_dx_b_f[diag_type][axis] += fabsf(dx[IDX_B_F + axis]);
        }
        diag.sum_abs_dx_mount_norm[diag_type] += sqrtf(
            dx[IDX_PSI_C] * dx[IDX_PSI_C]
                + dx[IDX_PSI_C + 1] * dx[IDX_PSI_C + 1]
                + dx[IDX_PSI_C + 2] * dx[IDX_PSI_C + 2],
        );
        diag.sum_dx_psi_cx[diag_type] += dx[IDX_PSI_C];
        diag.sum_dx_psi_cy[diag_type] += dx[IDX_PSI_C + 1];
        diag.sum_dx_psi_cz[diag_type] += dx[IDX_PSI_C + 2];
        diag.sum_abs_dx_psi_cx[diag_type] += fabsf(dx[IDX_PSI_C]);
        diag.sum_abs_dx_psi_cy[diag_type] += fabsf(dx[IDX_PSI_C + 1]);
        diag.sum_abs_dx_psi_cz[diag_type] += fabsf(dx[IDX_PSI_C + 2]);
        diag.sum_innovation[diag_type] += innovation;
        diag.sum_abs_innovation[diag_type] += fabsf(innovation);
        let nis = if innovation_var > 0.0 && innovation_var.is_finite() {
            innovation * innovation / innovation_var
        } else {
            0.0
        };
        let h_mount_norm = sqrtf(
            h[IDX_PSI_C] * h[IDX_PSI_C]
                + h[IDX_PSI_C + 1] * h[IDX_PSI_C + 1]
                + h[IDX_PSI_C + 2] * h[IDX_PSI_C + 2],
        );
        let k_mount_norm = sqrtf(
            k[IDX_PSI_C] * k[IDX_PSI_C]
                + k[IDX_PSI_C + 1] * k[IDX_PSI_C + 1]
                + k[IDX_PSI_C + 2] * k[IDX_PSI_C + 2],
        );
        let corr_psi_nz_psi_cz = corr_from_cov(&self.raw.p, IDX_PSI_N + 2, IDX_PSI_C + 2);
        diag.sum_nis[diag_type] += nis;
        diag.max_nis[diag_type] = diag.max_nis[diag_type].max(nis);
        diag.sum_abs_h_psi_nz[diag_type] += fabsf(h[IDX_PSI_N + 2]);
        diag.sum_abs_h_b_wz[diag_type] += fabsf(h[IDX_B_W + 2]);
        diag.sum_h_mount_norm[diag_type] += h_mount_norm;
        diag.sum_abs_k_psi_nz[diag_type] += fabsf(k[IDX_PSI_N + 2]);
        diag.sum_k_mount_norm[diag_type] += k_mount_norm;
        diag.sum_abs_corr_psi_nz_psi_cz[diag_type] += fabsf(corr_psi_nz_psi_cz);
        diag.last_dx_psi_cx = dx[IDX_PSI_C];
        diag.last_dx_psi_cy = dx[IDX_PSI_C + 1];
        diag.last_dx_psi_cz = dx[IDX_PSI_C + 2];
        diag.last_dx_psi_cx_by_type[diag_type] = dx[IDX_PSI_C];
        diag.last_dx_psi_cy_by_type[diag_type] = dx[IDX_PSI_C + 1];
        diag.last_dx_psi_cz_by_type[diag_type] = dx[IDX_PSI_C + 2];
        diag.last_k_psi_cz = k[IDX_PSI_C + 2];
        diag.last_innovation = innovation;
        diag.last_innovation_by_type[diag_type] = innovation;
        diag.last_innovation_var = innovation_var;
        diag.last_nis = nis;
        diag.last_nis_by_type[diag_type] = nis;
        diag.last_h_mount_norm = h_mount_norm;
        diag.last_h_mount_norm_by_type[diag_type] = h_mount_norm;
        diag.last_corr_psi_nz_psi_cz = corr_psi_nz_psi_cz;
        diag.last_type = diag_type as u32;
    }
}

fn gain_dx(k: [f32; ERROR_STATES], innovation: f32) -> [f32; ERROR_STATES] {
    let mut dx = [0.0; ERROR_STATES];
    for i in 0..ERROR_STATES {
        dx[i] = k[i] * innovation;
    }
    dx
}

fn gps_axis_h(axis: usize) -> [f32; ERROR_STATES] {
    let mut h = [0.0; ERROR_STATES];
    if axis < ERROR_STATES {
        h[axis] = 1.0;
    }
    h
}

fn gnss_group_passes_per_axis_sigma_gate(
    p: &[[f32; ERROR_STATES]; ERROR_STATES],
    state_base: usize,
    residuals: [f32; 3],
    variances: [f32; 3],
    gate_sigma: f32,
) -> bool {
    if state_base + 2 >= ERROR_STATES {
        return true;
    }
    let gate_nis = gate_sigma * gate_sigma;
    for i in 0..3 {
        if !residuals[i].is_finite() || variances[i] <= 0.0 || !variances[i].is_finite() {
            continue;
        }
        let innovation_var = p[state_base + i][state_base + i] + variances[i];
        if innovation_var <= 0.0 || !innovation_var.is_finite() {
            continue;
        }
        let nis = residuals[i] * residuals[i] / innovation_var;
        if nis.is_finite() && nis > gate_nis {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct GnssGateEventBits {
    rejected: u32,
    consecutive_rejected: u32,
    gap_bypass: u32,
    accuracy_bypass: u32,
}

fn apply_gnss_gate_policy(
    state: &mut GnssOutlierGateState,
    t_s: f32,
    gate_failed: bool,
    accuracy_rms: Option<f32>,
    bits: GnssGateEventBits,
) -> (bool, u32) {
    let require_gate_pass = state.require_next_gate_pass;
    let gap_bypass = !require_gate_pass
        && state
            .last_t_s
            .is_some_and(|last_t_s| t_s - last_t_s > GNSS_OUTLIER_GAP_BYPASS_S);
    let accuracy_bypass = if require_gate_pass {
        false
    } else {
        match (accuracy_rms, state.last_accuracy_rms) {
            (Some(current), Some(previous)) if previous > 0.0 => {
                current <= previous * GNSS_OUTLIER_ACCURACY_IMPROVEMENT_RATIO
            }
            _ => false,
        }
    };

    let (accepted, event_mask) = if !gate_failed {
        (true, 0)
    } else if gap_bypass {
        (true, bits.gap_bypass)
    } else if accuracy_bypass {
        (true, bits.accuracy_bypass)
    } else {
        let next_rejections = state.consecutive_rejections.saturating_add(1);
        let event_mask = if next_rejections >= GNSS_OUTLIER_CONSECUTIVE_REJECTION_EVENT_COUNT {
            bits.rejected | bits.consecutive_rejected
        } else {
            bits.rejected
        };
        (false, event_mask)
    };

    if accepted {
        state.consecutive_rejections = 0;
    } else {
        state.consecutive_rejections = state.consecutive_rejections.saturating_add(1);
    }
    state.last_t_s = t_s.is_finite().then_some(t_s);
    if accuracy_rms.is_some() {
        state.last_accuracy_rms = accuracy_rms;
    }
    state.require_next_gate_pass = false;
    (accepted, event_mask)
}

fn accuracy_rms(variances: [f32; 3]) -> Option<f32> {
    let mut sum = 0.0;
    let mut count = 0.0;
    for variance in variances {
        if variance > 0.0 && variance.is_finite() {
            sum += variance;
            count += 1.0;
        }
    }
    (count > 0.0).then(|| sqrtf(sum / count))
}

#[allow(clippy::too_many_arguments)]
fn push_batch_row(
    h_rows: &mut [[f32; ERROR_STATES]; MAX_BATCH_OBS],
    residuals: &mut [f32; MAX_BATCH_OBS],
    variances: &mut [f32; MAX_BATCH_OBS],
    diag_types: &mut [usize; MAX_BATCH_OBS],
    obs_count: &mut usize,
    h: [f32; ERROR_STATES],
    residual: f32,
    variance: f32,
    diag_type: usize,
) {
    if *obs_count >= MAX_BATCH_OBS || variance <= 0.0 || !variance.is_finite() {
        return;
    }
    h_rows[*obs_count] = h;
    residuals[*obs_count] = residual;
    variances[*obs_count] = variance;
    diag_types[*obs_count] = diag_type;
    *obs_count += 1;
}

fn block_mount_injection(dx: &mut [f32; ERROR_STATES]) {
    dx[IDX_PSI_C] = 0.0;
    dx[IDX_PSI_C + 1] = 0.0;
    dx[IDX_PSI_C + 2] = 0.0;
}

fn scale_mount_entries(k: &mut [f32; ERROR_STATES], dx: &mut [f32; ERROR_STATES], scale: f32) {
    if (scale - 1.0).abs() <= f32::EPSILON {
        return;
    }
    for idx in IDX_PSI_C..ERROR_STATES {
        k[idx] *= scale;
        dx[idx] *= scale;
    }
}

fn freeze_mount_covariance(p: &mut [[f32; ERROR_STATES]; ERROR_STATES]) {
    for i in IDX_PSI_C..ERROR_STATES {
        for j in 0..ERROR_STATES {
            p[i][j] = 0.0;
            p[j][i] = 0.0;
        }
    }
}

fn corr_from_cov(p: &[[f32; ERROR_STATES]; ERROR_STATES], a: usize, b: usize) -> f32 {
    let va = p[a][a];
    let vb = p[b][b];
    if va > 0.0 && vb > 0.0 && va.is_finite() && vb.is_finite() {
        (p[a][b] / sqrtf(va * vb)).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn car_roll_rad(nominal: &NominalState) -> f32 {
    let c_nc = quat_to_dcm_f32(nominal.car_attitude_quaternion());
    atan2f(c_nc[2][1], c_nc[2][2])
}

#[allow(clippy::needless_range_loop)]
fn update_covariance_joseph_scalar(
    p: &mut [[f32; ERROR_STATES]; ERROR_STATES],
    innovation_var: f32,
    h: &[f32; ERROR_STATES],
    k: &[f32; ERROR_STATES],
) {
    let mut ph = [0.0; ERROR_STATES];
    for i in 0..ERROR_STATES {
        for a in 0..ERROR_STATES {
            ph[i] += p[i][a] * h[a];
        }
    }
    for i in 0..ERROR_STATES {
        for j in i..ERROR_STATES {
            let updated = p[i][j] - k[i] * ph[j] - ph[i] * k[j] + innovation_var * k[i] * k[j];
            p[i][j] = updated;
            p[j][i] = updated;
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn predict_covariance_sparse(
    f: &[[f32; ERROR_STATES]; ERROR_STATES],
    g: &[[f32; NOISE_STATES]; ERROR_STATES],
    p: &[[f32; ERROR_STATES]; ERROR_STATES],
    q: &[f32; NOISE_STATES],
) -> [[f32; ERROR_STATES]; ERROR_STATES] {
    covariance::predict_sparse(
        f,
        g,
        p,
        q,
        &generated::F_ROW_COUNTS,
        &generated::F_ROW_COLS,
        &generated::G_ROW_COUNTS,
        &generated::G_ROW_COLS,
        SparseCovariancePolicy::EKF,
    )
}

#[cfg(test)]
fn normalize_nominal_quat(nominal: &mut NominalState) {
    let mut q = [nominal.q_ns0, nominal.q_ns1, nominal.q_ns2, nominal.q_ns3];
    normalize_quat_f32(&mut q);
    nominal.q_ns0 = q[0];
    nominal.q_ns1 = q[1];
    nominal.q_ns2 = q[2];
    nominal.q_ns3 = q[3];
}

#[cfg(test)]
fn normalize_nominal_mount_quat(nominal: &mut NominalState) {
    let mut q = [nominal.q_cs0, nominal.q_cs1, nominal.q_cs2, nominal.q_cs3];
    normalize_quat_f32(&mut q);
    nominal.q_cs0 = q[0];
    nominal.q_cs1 = q[1];
    nominal.q_cs2 = q[2];
    nominal.q_cs3 = q[3];
}

fn inject_error_state(nominal: &mut NominalState, dx: &[f32; ERROR_STATES]) {
    nominal.inject_error(state_ops::ErrorState::from_array(*dx));
}

fn apply_reset(p: &mut [[f32; ERROR_STATES]; ERROR_STATES], dx: &[f32; ERROR_STATES]) {
    for offset in [IDX_PSI_N, IDX_PSI_C] {
        apply_reset_block(
            p,
            offset,
            generated::attitude_reset_jacobian([dx[offset], dx[offset + 1], dx[offset + 2]]),
        );
    }
    covariance::symmetrize(p);
}

#[allow(clippy::needless_range_loop)]
fn apply_reset_block(
    p: &mut [[f32; ERROR_STATES]; ERROR_STATES],
    offset: usize,
    g_reset: [[f32; 3]; 3],
) {
    let mut p_aa = [[0.0; 3]; 3];
    let mut p_ab = [[0.0; ERROR_STATES - 3]; 3];
    let mut next_aa = [[0.0; 3]; 3];

    for i in 0..3 {
        for j in 0..3 {
            p_aa[i][j] = p[offset + i][offset + j];
        }
        for j in 0..ERROR_STATES {
            if j >= offset && j < offset + 3 {
                continue;
            }
            p_ab[i][if j < offset { j } else { j - 3 }] = p[offset + i][j];
        }
    }

    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                next_aa[i][j] += g_reset[i][k] * p_aa[k][j];
            }
        }
    }

    for i in 0..3 {
        for j in 0..3 {
            let mut accum = 0.0;
            for k in 0..3 {
                accum += next_aa[i][k] * g_reset[j][k];
            }
            p[offset + i][offset + j] = accum;
        }
        for j in 0..ERROR_STATES {
            if j >= offset && j < offset + 3 {
                continue;
            }
            let mut accum = 0.0;
            for k in 0..3 {
                accum += g_reset[i][k] * p_ab[k][if j < offset { j } else { j - 3 }];
            }
            p[offset + i][j] = accum;
            p[j][offset + i] = accum;
        }
    }
}

fn nominal_car_velocity(nominal: &NominalState) -> [f32; 3] {
    let c_cn = transpose3_f32(quat_to_dcm_f32(nominal.car_attitude_quaternion()));
    mat_vec3_f32(c_cn, [nominal.vn, nominal.ve, nominal.vd])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_mount_gain_preserves_variance_while_conditioning_cross_covariance() {
        let mut filter = Filter::new(ProcessNoise::default());
        filter.raw.p[IDX_VEL_N][IDX_PSI_C] = 0.2;
        filter.raw.p[IDX_PSI_C][IDX_VEL_N] = 0.2;
        filter.analysis_set_gnss_velocity_mount_gain_scale(0.0);
        // Zero residual keeps both quaternion corrections/reset blocks zero.
        // Only the covariance is conditioned on the unit-variance velocity row.
        filter.fuse_gps_nhc_batch(
            GnssSample {
                t_s: 1.0,
                pos_ned_m: [0.0; 3],
                vel_ned_mps: [0.0; 3],
                pos_std_m: [1.0; 3],
                vel_std_mps: [1.0; 3],
                heading_rad: None,
            },
            None,
            None,
        );
        assert_eq!(filter.raw.p[IDX_PSI_C][IDX_PSI_C], 1.0);
        assert!((filter.raw.p[IDX_VEL_N][IDX_VEL_N] - 0.5).abs() < 1.0e-6);
        assert!((filter.raw.p[IDX_VEL_N][IDX_PSI_C] - 0.1).abs() < 1.0e-6);
        assert_eq!(
            filter.raw.p[IDX_VEL_N][IDX_PSI_C],
            filter.raw.p[IDX_PSI_C][IDX_VEL_N]
        );
        assert_eq!(filter.raw.last_dx, [0.0; ERROR_STATES]);
    }

    #[test]
    fn covariance_reset_matches_quaternion_finite_difference_with_mount_cross_terms() {
        let mut nominal = NominalState {
            q_ns0: 0.8,
            q_ns1: 0.2,
            q_ns2: -0.3,
            q_ns3: 0.4,
            q_cs0: 0.7,
            q_cs1: -0.1,
            q_cs2: 0.5,
            q_cs3: 0.2,
            ..NominalState::default()
        };
        normalize_nominal_quat(&mut nominal);
        normalize_nominal_mount_quat(&mut nominal);
        let mut dx = [0.0; ERROR_STATES];
        dx[IDX_PSI_N..IDX_PSI_N + 3].copy_from_slice(&[0.01, -0.02, 0.015]);
        dx[IDX_PSI_C..].copy_from_slice(&[-0.015, 0.01, 0.02]);
        let mut corrected = nominal;
        inject_error_state(&mut corrected, &dx);

        // Numerically differentiate the actual injection and quaternion error
        // extraction, independently of the generated reset formula.
        let error_after_reset = |true_state: &NominalState| {
            let attitude = quat_multiply_f32(
                [
                    true_state.q_ns0,
                    true_state.q_ns1,
                    true_state.q_ns2,
                    true_state.q_ns3,
                ],
                [
                    corrected.q_ns0,
                    -corrected.q_ns1,
                    -corrected.q_ns2,
                    -corrected.q_ns3,
                ],
            );
            let mount = quat_multiply_f32(
                [
                    true_state.q_cs0,
                    true_state.q_cs1,
                    true_state.q_cs2,
                    true_state.q_cs3,
                ],
                [
                    corrected.q_cs0,
                    -corrected.q_cs1,
                    -corrected.q_cs2,
                    -corrected.q_cs3,
                ],
            );
            [
                2.0 * attitude[1],
                2.0 * attitude[2],
                2.0 * attitude[3],
                2.0 * mount[1],
                2.0 * mount[2],
                2.0 * mount[3],
            ]
        };
        let mut numerical = [[0.0_f64; ERROR_STATES]; ERROR_STATES];
        for (i, row) in numerical.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let rotation_indices = [6, 7, 8, 15, 16, 17];
        const EPS: f32 = 1.0e-3;
        for col in rotation_indices {
            let mut plus_dx = dx;
            let mut minus_dx = dx;
            plus_dx[col] += EPS;
            minus_dx[col] -= EPS;
            let mut plus = nominal;
            let mut minus = nominal;
            inject_error_state(&mut plus, &plus_dx);
            inject_error_state(&mut minus, &minus_dx);
            let plus = error_after_reset(&plus);
            let minus = error_after_reset(&minus);
            for (component, row) in rotation_indices.into_iter().enumerate() {
                numerical[row][col] = ((plus[component] - minus[component]) / (2.0 * EPS)) as f64;
            }
        }

        // Positive definite, anisotropic covariance with cross terms between
        // both rotations and every translational/bias state.
        let mut p = [[0.0; ERROR_STATES]; ERROR_STATES];
        for (i, row) in p.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = 0.0009 * (i + 1) as f32 * (j + 1) as f32;
                if i == j {
                    *value += 0.2 + 0.01 * i as f32;
                }
            }
        }
        let prior = p;
        apply_reset(&mut p, &dx);
        for i in 0..ERROR_STATES {
            for j in 0..ERROR_STATES {
                let mut expected = 0.0_f64;
                for (k, row) in prior.iter().enumerate() {
                    for (l, value) in row.iter().enumerate() {
                        expected += numerical[i][k] * f64::from(*value) * numerical[j][l];
                    }
                }
                // The production reset is first order in dx; the numerical
                // reference includes normalized-quaternion second-order terms.
                assert!(
                    (f64::from(p[i][j]) - expected).abs() < 4.0e-4,
                    "reset covariance ({i}, {j}): {} versus {expected}",
                    p[i][j]
                );
                assert!((p[i][j] - p[j][i]).abs() < 1.0e-7);
            }
        }
    }

    fn finite_difference_car_roll_prior_observation(
        nominal: &NominalState,
        p: &[[f32; ERROR_STATES]; ERROR_STATES],
        r_car_roll: f32,
    ) -> generated::ScalarObservation {
        let h0 = car_roll_rad(nominal);
        let mut h = [0.0; ERROR_STATES];
        const EPS: f32 = 1.0e-4;
        for state in [6, 7, 8, 15, 16, 17] {
            let mut perturbed = *nominal;
            let mut dx = [0.0; ERROR_STATES];
            dx[state] = EPS;
            inject_error_state(&mut perturbed, &dx);
            let hi = car_roll_rad(&perturbed);
            h[state] = (hi - h0) / EPS;
        }

        let mut ph = [0.0; ERROR_STATES];
        let mut s = r_car_roll;
        for i in 0..ERROR_STATES {
            for state in [6, 7, 8, 15, 16, 17] {
                ph[i] += p[i][state] * h[state];
            }
        }
        for state in [6, 7, 8, 15, 16, 17] {
            s += h[state] * ph[state];
        }

        let mut k = [0.0; ERROR_STATES];
        for i in 0..ERROR_STATES {
            k[i] = ph[i] / s;
        }

        generated::ScalarObservation { h, k, s }
    }

    fn set_attitude_rpy(nominal: &mut NominalState, roll: f32, pitch: f32, yaw: f32) {
        let qx = [(0.5 * roll).cos(), (0.5 * roll).sin(), 0.0, 0.0];
        let qy = [(0.5 * pitch).cos(), 0.0, (0.5 * pitch).sin(), 0.0];
        let qz = [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()];
        let q = quat_multiply_f32(quat_multiply_f32(qz, qy), qx);
        nominal.q_ns0 = q[0];
        nominal.q_ns1 = q[1];
        nominal.q_ns2 = q[2];
        nominal.q_ns3 = q[3];
        normalize_nominal_quat(nominal);
    }

    fn test_covariance() -> [[f32; ERROR_STATES]; ERROR_STATES] {
        let mut p = [[0.0; ERROR_STATES]; ERROR_STATES];
        for i in 0..ERROR_STATES {
            p[i][i] = 0.01 + 0.001 * i as f32;
        }
        for i in 0..ERROR_STATES {
            for j in (i + 1)..ERROR_STATES {
                let value = 1.0e-5 * ((i + j + 1) as f32);
                p[i][j] = value;
                p[j][i] = value;
            }
        }
        p
    }

    #[test]
    fn generated_car_roll_prior_matches_finite_difference_row() {
        let cases = [
            (0.0_f32, 0.0_f32, 0.0_f32),
            (5.0_f32, 0.0_f32, 0.0_f32),
            (-8.0_f32, 4.0_f32, 15.0_f32),
            (12.0_f32, -7.0_f32, -30.0_f32),
        ];
        let p = test_covariance();
        for (roll_deg, pitch_deg, yaw_deg) in cases {
            let mut nominal = NominalState::default();
            set_attitude_rpy(
                &mut nominal,
                roll_deg.to_radians(),
                pitch_deg.to_radians(),
                yaw_deg.to_radians(),
            );

            let generated = generated::car_roll_prior_observation(&nominal, &p, 0.1);
            let finite_diff = finite_difference_car_roll_prior_observation(&nominal, &p, 0.1);

            for i in 0..ERROR_STATES {
                assert!(
                    (generated.h[i] - finite_diff.h[i]).abs() < 2.0e-3,
                    "H[{i}] mismatch for roll={roll_deg}, pitch={pitch_deg}, yaw={yaw_deg}: generated={} finite_diff={}",
                    generated.h[i],
                    finite_diff.h[i]
                );
                assert!(
                    (generated.k[i] - finite_diff.k[i]).abs() < 2.0e-3,
                    "K[{i}] mismatch for roll={roll_deg}, pitch={pitch_deg}, yaw={yaw_deg}: generated={} finite_diff={}",
                    generated.k[i],
                    finite_diff.k[i]
                );
            }
            assert!(
                (generated.s - finite_diff.s).abs() < 2.0e-4,
                "S mismatch for roll={roll_deg}, pitch={pitch_deg}, yaw={yaw_deg}: generated={} finite_diff={}",
                generated.s,
                finite_diff.s
            );
        }
    }

    #[test]
    fn car_roll_prior_reduces_car_roll_with_direct_mount_jacobian() {
        let mut filter = Filter::new(ProcessNoise::default());
        let roll = 5.0_f32.to_radians();
        filter.raw.nominal.q_ns0 = (0.5 * roll).cos();
        filter.raw.nominal.q_ns1 = (0.5 * roll).sin();
        filter.raw.nominal.q_ns2 = 0.0;
        filter.raw.nominal.q_ns3 = 0.0;
        filter.raw.nominal.q_cs0 = 1.0;
        filter.raw.nominal.q_cs1 = 0.0;
        filter.raw.nominal.q_cs2 = 0.0;
        filter.raw.nominal.q_cs3 = 0.0;
        for i in 0..ERROR_STATES {
            filter.raw.p[i][i] = 0.1;
        }

        filter.fuse_car_roll_prior(0.01);

        assert!(car_roll_rad(&filter.raw.nominal).abs() < roll.abs());
        assert_eq!(filter.raw.update_diag.type_counts[DIAG_CAR_ROLL_PRIOR], 1);
        assert!(filter.raw.update_diag.last_h_mount_norm_by_type[DIAG_CAR_ROLL_PRIOR] > 0.0);
    }
}

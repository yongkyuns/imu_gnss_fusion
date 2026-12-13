//! IMU-to-vehicle mount alignment from gravity and GNSS-derived motion windows.
//!
//! The formulation is documented in `docs/algorithms/align.md`. In short, the filter
//! state is the vehicle-to-body mount quaternion `q_bv` plus a 3 by 3
//! covariance over vehicle-local tilt/yaw rotation errors, including cross terms.
//!
//! ```text
//! R(q_bv) = C_bv
//! x_b = C_bv x_v
//! x_v = C_bv^T x_b
//! ```
//!
//! Gravity initializes tilt once. Thereafter only the planar turn-gyro
//! nonholonomic constraint refines tilt; GNSS-derived horizontal acceleration
//! supplies a scalar mount-yaw correction. Both updates use vehicle-local,
//! right-multiplied mount errors. The nominal mount is
//! modeled as constant between observation windows; prediction only adds mount
//! random-walk variance to the covariance diagonal.

#![allow(non_snake_case)]

use crate::math::{asin_f32, atan2_f32, cos_f32, sin_f32, sq_f32, sqrt_f32};

pub(crate) mod initialization;

/// Number of small-angle mount error states tracked by [`Align`].
pub const ALIGN_N_STATES: usize = 3;
/// Standard gravity used by alignment measurements, in meters per second squared.
pub const GRAVITY_MPS2: f32 = 9.80665;
const COARSE_READY_SIGMA_DEG: [f32; ALIGN_N_STATES] = [5.0, 5.0, 8.0];
const GRAVITY_INIT_SIGMA_DEG: [f32; ALIGN_N_STATES] = [10.0, 10.0, 60.0];
const TILT_PROGRESS_WEIGHT: f32 = 0.30;
const YAW_PROGRESS_WEIGHT: f32 = 0.70;
const R_ACCEL_STD_MPS2: f32 = 4.0;
const R_HORIZ_YAW_STD_RAD: f32 = 1.0_f32.to_radians();
const R_TURN_GYRO_STD_RADPS: f32 = 2.0_f32.to_radians();

/// Configuration for the standalone mount-alignment filter.
///
/// Observation fields are one-sigma model standard deviations. The process
/// noise field is a one-sigma random-walk density. The filter stores covariance
/// internally, so callers pass the stated standard-deviation units, not variances.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
#[derive(Debug, Clone, Copy)]
pub struct AlignConfig {
    /// Mount random-walk standard-deviation density per vehicle rotation axis,
    /// in radians per square root second. Prediction adds `q_mount_std_rad[i]^2 * dt`.
    pub q_mount_std_rad: [f32; ALIGN_N_STATES],
    /// Enables lower-bandwidth refinement after the coarse-alignment covariance gates pass.
    pub refine_after_coarse_ready: bool,
    /// Scale applied to mount process noise during post-coarse refinement.
    pub refine_process_noise_scale: f32,
    /// Scale applied to observation standard deviations during post-coarse refinement.
    pub refine_observation_std_scale: f32,
    /// Per-sample accelerometer standard deviation used in yaw uncertainty, in m/s².
    pub r_accel_std_mps2: f32,
    /// Horizontal-acceleration yaw observation standard deviation, in radians.
    #[cfg_attr(feature = "serde", serde(alias = "rHorizHeadingStdRad"))]
    pub r_horiz_yaw_std_rad: f32,
    /// Turn-gyro tilt model standard deviation per GNSS window, in radians per second.
    pub r_turn_gyro_std_radps: f32,
    /// Minimum horizontal speed required for motion-derived observations, in meters per second.
    pub min_speed_mps: f32,
    /// Minimum course-rate magnitude required for turn observations, in radians per second.
    pub min_turn_rate_radps: f32,
    /// Minimum horizontal acceleration magnitude for a yaw observation, in m/s².
    pub min_horiz_accel_mps2: f32,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            q_mount_std_rad: [
                0.0005_f32.to_radians(),
                0.0005_f32.to_radians(),
                0.00005_f32.to_radians(),
            ],
            refine_after_coarse_ready: false,
            refine_process_noise_scale: 1.0,
            refine_observation_std_scale: 1.0,
            r_accel_std_mps2: R_ACCEL_STD_MPS2,
            r_horiz_yaw_std_rad: R_HORIZ_YAW_STD_RAD,
            r_turn_gyro_std_radps: R_TURN_GYRO_STD_RADPS,
            min_speed_mps: 3.0 / 3.6,
            min_turn_rate_radps: 2.0_f32.to_radians(),
            min_horiz_accel_mps2: 0.18,
        }
    }
}

/// Mean IMU and GNSS motion summary over one alignment update window.
#[derive(Debug, Clone, Copy, Default)]
pub struct AlignWindowSummary {
    /// Window duration, in seconds.
    pub dt: f32,
    /// Mean angular rate in the IMU body frame, in radians per second.
    pub mean_gyro_b: [f32; 3],
    /// Mean specific force in the IMU body frame, in meters per second squared.
    pub mean_accel_b: [f32; 3],
    /// Previous GNSS velocity in NED coordinates, in meters per second.
    pub gnss_vel_prev_n: [f32; 3],
    /// Current GNSS velocity in NED coordinates, in meters per second.
    pub gnss_vel_curr_n: [f32; 3],
    /// Previous GNSS velocity one-sigma standard deviation in NED coordinates.
    pub gnss_vel_prev_std_mps: [f32; 3],
    /// Current GNSS velocity one-sigma standard deviation in NED coordinates.
    pub gnss_vel_curr_std_mps: [f32; 3],
    /// Number of IMU samples averaged into this window.
    pub imu_sample_count: u32,
}

impl AlignWindowSummary {
    fn is_valid(&self) -> bool {
        self.dt.is_finite()
            && self.dt > 0.0
            && self.imu_sample_count > 0
            && self
                .mean_gyro_b
                .iter()
                .chain(&self.mean_accel_b)
                .chain(&self.gnss_vel_prev_n)
                .chain(&self.gnss_vel_curr_n)
                .all(|v| v.is_finite())
            && self
                .gnss_vel_prev_std_mps
                .iter()
                .chain(&self.gnss_vel_curr_std_mps)
                .all(|v| v.is_finite() && *v >= 0.0)
    }
}

/// Diagnostic trace for a single [`Align::update_window_with_trace`] call.
#[derive(Debug, Clone, Copy, Default)]
pub struct AlignUpdateTrace {
    /// Quaternion at the start of the update.
    pub q_start: [f32; 4],
    /// Whether the filter considered coarse alignment ready after this update.
    pub coarse_alignment_ready: bool,
    /// Quaternion after the horizontal-acceleration update, if applied.
    pub after_horiz_accel: Option<[f32; 4]>,
    /// Horizontal yaw innovation angle, in radians.
    pub horiz_angle_err_rad: Option<f32>,
    /// Effective standard deviation used for the horizontal yaw update.
    pub horiz_effective_std_rad: Option<f32>,
    /// GNSS-derived horizontal acceleration norm, in meters per second squared.
    pub horiz_gnss_norm_mps2: Option<f32>,
    /// IMU-derived horizontal acceleration norm, in meters per second squared.
    pub horiz_imu_norm_mps2: Option<f32>,
    /// Observed vehicle-frame longitudinal acceleration from the alignment model.
    pub horiz_obs_accel_vx: Option<f32>,
    /// Observed vehicle-frame lateral acceleration from the alignment model.
    pub horiz_obs_accel_vy: Option<f32>,
    /// Whether speed and horizontal acceleration make yaw observable.
    pub horiz_accel_valid: bool,
    /// Whether GNSS and gyro indicate an observable planar turn.
    pub turn_gyro_valid: bool,
    /// Quaternion after the turn-gyro update, if applied.
    pub after_turn_gyro: Option<[f32; 4]>,
    /// Whether post-coarse refinement bandwidth scaling was active for this update.
    pub refinement_active: bool,
    /// Process-noise scale used by prediction for this update.
    pub refinement_process_noise_scale: f32,
    /// Observation standard-deviation scale used by measurements for this update.
    pub refinement_observation_std_scale: f32,
}

#[derive(Clone, Copy)]
struct HorizontalHeadingVarianceInput {
    q_bv: [f32; 4],
    accel_b: [f32; 3],
    imu_sample_count: u32,
    imu_accel_std_mps2: f32,
    gnss_xy: [f32; 2],
    gnss_cov_xy: [[f32; 2]; 2],
    model_var_rad2: f32,
}

/// Standalone mount-alignment filter state.
#[derive(Debug, Clone)]
pub struct Align {
    /// Vehicle-to-body mount quaternion `[w, x, y, z]`, with
    /// `R(q_bv) = C_bv`.
    q_bv: [f32; 4],
    /// Vehicle-local covariance for the split right tilt/yaw error:
    /// `q_true = q_bv * delta_q([error_v.x, error_v.y, 0]) * q_z(error_v.z)`.
    /// Constrained gains keep the tilt and yaw observation roles separate while
    /// retaining their error correlations.
    P: [[f32; ALIGN_N_STATES]; ALIGN_N_STATES],
    yaw_observed: bool,
    /// Runtime alignment configuration.
    cfg: AlignConfig,
}

impl Default for Align {
    fn default() -> Self {
        Self::new(AlignConfig::default())
    }
}

impl Align {
    /// Creates an alignment filter with identity mount and the provided configuration.
    pub fn new(cfg: AlignConfig) -> Self {
        Self {
            q_bv: [1.0, 0.0, 0.0, 0.0],
            P: diag3([
                sq_f32(20.0_f32.to_radians()),
                sq_f32(20.0_f32.to_radians()),
                sq_f32(60.0_f32.to_radians()),
            ]),
            yaw_observed: false,
            cfg,
        }
    }

    /// Initializes tilt from mean body-frame specific force, assuming gravity
    /// dominates the mean. Vehicle down is opposite to this vector.
    ///
    /// This is a coarse seed with a ten-degree tilt prior, not a stationarity
    /// decision. Turn-gyro NHC subsequently refines tilt; horizontal acceleration
    /// observes the initially arbitrary yaw. Returns an error without changing
    /// state if the mean is non-finite or has no usable direction.
    pub fn initialize_from_gravity(
        &mut self,
        mean_specific_force_b: [f32; 3],
    ) -> Result<(), &'static str> {
        let c_bv = gravity_tilt_rotmat(mean_specific_force_b)
            .ok_or("gravity tilt initialization requires a finite, nonzero mean specific force")?;
        self.q_bv = rotmat_to_quat(c_bv);
        self.P = diag3([
            sq_f32(GRAVITY_INIT_SIGMA_DEG[0].to_radians()),
            sq_f32(GRAVITY_INIT_SIGMA_DEG[1].to_radians()),
            sq_f32(GRAVITY_INIT_SIGMA_DEG[2].to_radians()),
        ]);
        self.yaw_observed = false;
        Ok(())
    }

    /// Propagates mount covariance by `dt` seconds without changing the nominal quaternion.
    pub fn predict(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let process_scale = self.refinement_process_noise_scale();
        for i in 0..3 {
            let q = self.cfg.q_mount_std_rad[i] * process_scale;
            self.P[i][i] += q * q * dt;
        }
    }

    /// Applies one alignment window and returns the accumulated update score.
    pub fn update_window(&mut self, window: &AlignWindowSummary) -> f32 {
        self.update_window_with_trace(window).0
    }

    /// Applies one alignment window and returns both the update score and diagnostic trace.
    pub fn update_window_with_trace(
        &mut self,
        window: &AlignWindowSummary,
    ) -> (f32, AlignUpdateTrace) {
        let mut trace = AlignUpdateTrace {
            q_start: self.q_bv,
            refinement_active: self.refinement_active(),
            refinement_process_noise_scale: self.refinement_process_noise_scale(),
            refinement_observation_std_scale: self.refinement_observation_std_scale(),
            ..AlignUpdateTrace::default()
        };
        // Reject malformed windows without inventing a duration or replacing samples.
        if !window.is_valid() {
            trace.coarse_alignment_ready = self.coarse_alignment_ready();
            return (0.0, trace);
        }
        self.predict(window.dt);
        // Use the same refinement mode for all stages of this window.
        let observation_scale = trace.refinement_observation_std_scale;
        let v_prev = window.gnss_vel_prev_n;
        let v_curr = window.gnss_vel_curr_n;
        let speed_prev = norm2([v_prev[0], v_prev[1]]);
        let speed_curr = norm2([v_curr[0], v_curr[1]]);
        let speed_mid = 0.5 * (speed_prev + speed_curr);
        let dt = window.dt;
        let course_prev = atan2_f32(v_prev[1], v_prev[0]);
        let course_curr = atan2_f32(v_curr[1], v_curr[0]);
        let course_rate = wrap_pi_mod(course_curr - course_prev) / dt;
        let moving = speed_mid > self.cfg.min_speed_mps;
        let mut score = 0.0;

        let v_mid_h = [0.5 * (v_prev[0] + v_curr[0]), 0.5 * (v_prev[1] + v_curr[1])];
        if moving && let Some(t_hat) = vec2_normalize(v_mid_h) {
            let lat_hat = [-t_hat[1], t_hat[0]];
            let a_n = [(v_curr[0] - v_prev[0]) / dt, (v_curr[1] - v_prev[1]) / dt];
            let gnss_xy = [
                t_hat[0] * a_n[0] + t_hat[1] * a_n[1],
                lat_hat[0] * a_n[0] + lat_hat[1] * a_n[1],
            ];
            // Vehicle XY already excludes the estimated gravity axis; a separate
            // body-frame gravity-removal projection would give the same result.
            let imu_xy = horizontal_accel_xy_for_q(self.q_bv, window.mean_accel_b);
            let gnss_norm = norm2(gnss_xy);
            let imu_norm = norm2(imu_xy);
            trace.horiz_gnss_norm_mps2 = Some(gnss_norm);
            trace.horiz_imu_norm_mps2 = Some(imu_norm);
            trace.horiz_obs_accel_vx = Some(imu_xy[0]);
            trace.horiz_obs_accel_vy = Some(imu_xy[1]);
            trace.horiz_accel_valid = gnss_norm > self.cfg.min_horiz_accel_mps2
                && imu_norm > self.cfg.min_horiz_accel_mps2;

            if trace.horiz_accel_valid {
                let effective_var = horizontal_heading_variance(HorizontalHeadingVarianceInput {
                    q_bv: self.q_bv,
                    accel_b: window.mean_accel_b,
                    imu_sample_count: window.imu_sample_count,
                    imu_accel_std_mps2: self.cfg.r_accel_std_mps2,
                    gnss_xy,
                    gnss_cov_xy: projected_gnss_accel_covariance(
                        t_hat,
                        lat_hat,
                        window.gnss_vel_prev_std_mps,
                        window.gnss_vel_curr_std_mps,
                        dt,
                    ),
                    model_var_rad2: sq_f32(self.cfg.r_horiz_yaw_std_rad * observation_scale),
                });
                let angle_err =
                    horizontal_accel_angle_error(self.q_bv, window.mean_accel_b, gnss_xy);
                score += apply_vehicle_yaw_angle(
                    &mut self.q_bv,
                    &mut self.P,
                    window.mean_accel_b,
                    angle_err,
                    effective_var,
                );
                self.yaw_observed = true;
                trace.horiz_angle_err_rad = Some(angle_err);
                trace.horiz_effective_std_rad = Some(sqrt_f32(effective_var));
                trace.after_horiz_accel = Some(self.q_bv);
            }
        }

        trace.turn_gyro_valid = moving
            && course_rate.abs() > self.cfg.min_turn_rate_radps
            && vec3_norm(window.mean_gyro_b) > self.cfg.min_turn_rate_radps;
        if trace.turn_gyro_valid {
            score += apply_turn_gyro(
                &mut self.q_bv,
                &mut self.P,
                window.mean_gyro_b,
                sq_f32(self.cfg.r_turn_gyro_std_radps * observation_scale),
            );
            trace.after_turn_gyro = Some(self.q_bv);
        }

        trace.coarse_alignment_ready = self.coarse_alignment_ready();
        (score, trace)
    }

    /// Returns the vehicle-to-body mount quaternion `[w, x, y, z]`.
    /// `R(q_bv) = C_bv`, so `x_b = C_bv x_v`.
    pub fn mount_quaternion(&self) -> [f32; 4] {
        self.q_bv
    }

    /// Returns vehicle-local covariance for the split right tilt/yaw error.
    /// At zero error, `q_true ~= q_bv * delta_q(error_v)`.
    pub fn covariance_vehicle(&self) -> [[f32; ALIGN_N_STATES]; ALIGN_N_STATES] {
        self.P
    }

    /// Returns the configuration used by this alignment filter.
    pub fn config(&self) -> &AlignConfig {
        &self.cfg
    }

    /// Returns mount Euler angles `[roll, pitch, yaw]` in radians.
    pub fn mount_angles_rad(&self) -> [f32; 3] {
        rot_to_euler_zyx(quat_to_rotmat(self.q_bv))
    }

    /// Returns mount Euler angles `[roll, pitch, yaw]` in degrees.
    pub fn mount_angles_deg(&self) -> [f32; 3] {
        let r = self.mount_angles_rad();
        [r[0].to_degrees(), r[1].to_degrees(), r[2].to_degrees()]
    }

    /// Returns mount covariance in the body-local, left-error coordinates used
    /// by the runtime EKF: `P_b = C_bv P_v C_bv^T`.
    pub fn covariance_body(&self) -> [[f32; ALIGN_N_STATES]; ALIGN_N_STATES] {
        let c_bv = quat_to_rotmat(self.q_bv);
        mat3_mul(mat3_mul(c_bv, self.P), transpose3(c_bv))
    }

    /// Reports whether yaw has been observed and the current covariance meets
    /// the coarse-alignment gates. Prediction can make an estimate unready again.
    pub fn coarse_alignment_ready(&self) -> bool {
        self.yaw_observed
            && COARSE_READY_SIGMA_DEG.iter().enumerate().all(|(i, limit)| {
                let variance = self.P[i][i];
                variance.is_finite() && variance >= 0.0 && variance <= sq_f32(limit.to_radians())
            })
    }

    /// Returns one-sigma vehicle-axis rotation uncertainty in degrees.
    /// These tangent-axis sigmas are not general mount Euler-angle sigmas.
    pub fn sigma_deg(&self) -> [f32; 3] {
        [
            sqrt_f32(self.P[0][0].max(0.0)).to_degrees(),
            sqrt_f32(self.P[1][1].max(0.0)).to_degrees(),
            sqrt_f32(self.P[2][2].max(0.0)).to_degrees(),
        ]
    }

    /// Returns coarse-alignment progress in `[0, 1]`.
    ///
    /// Progress is a UI-facing heuristic, not a calibrated probability. It uses
    /// the same conservative covariance gates as coarse readiness: roll/pitch
    /// tilt progress contributes 30%, and yaw progress contributes 70%.
    pub fn coarse_progress(&self) -> f32 {
        let sigma_deg = self.sigma_deg();
        let tilt_progress = axis_progress(
            sigma_deg[0],
            GRAVITY_INIT_SIGMA_DEG[0],
            COARSE_READY_SIGMA_DEG[0],
        )
        .min(axis_progress(
            sigma_deg[1],
            GRAVITY_INIT_SIGMA_DEG[1],
            COARSE_READY_SIGMA_DEG[1],
        ));
        let yaw_progress = axis_progress(
            sigma_deg[2],
            GRAVITY_INIT_SIGMA_DEG[2],
            COARSE_READY_SIGMA_DEG[2],
        );
        (TILT_PROGRESS_WEIGHT * tilt_progress + YAW_PROGRESS_WEIGHT * yaw_progress).clamp(0.0, 1.0)
    }

    fn refinement_active(&self) -> bool {
        self.cfg.refine_after_coarse_ready && self.coarse_alignment_ready()
    }

    fn refinement_process_noise_scale(&self) -> f32 {
        if self.refinement_active() {
            self.cfg.refine_process_noise_scale.max(0.0)
        } else {
            1.0
        }
    }

    fn refinement_observation_std_scale(&self) -> f32 {
        if self.refinement_active() {
            self.cfg.refine_observation_std_scale.max(1.0e-3)
        } else {
            1.0
        }
    }
}

fn axis_progress(sigma_deg: f32, initial_sigma_deg: f32, ready_sigma_deg: f32) -> f32 {
    if !sigma_deg.is_finite() {
        return 0.0;
    }
    if initial_sigma_deg <= ready_sigma_deg {
        return if sigma_deg <= ready_sigma_deg {
            1.0
        } else {
            0.0
        };
    }
    if sigma_deg <= ready_sigma_deg {
        1.0
    } else if sigma_deg >= initial_sigma_deg {
        0.0
    } else {
        (initial_sigma_deg - sigma_deg) / (initial_sigma_deg - ready_sigma_deg)
    }
}

fn gravity_tilt_rotmat(accel_b: [f32; 3]) -> Option<[[f32; 3]; 3]> {
    let z_v_in_b = vec3_normalize(vec3_scale(accel_b, -1.0))?;
    let mut x_ref = [1.0, 0.0, 0.0];
    let mut x_v_in_b = vec3_sub(x_ref, vec3_scale(z_v_in_b, vec3_dot(z_v_in_b, x_ref)));
    if vec3_norm(x_v_in_b) < 1.0e-6 {
        x_ref = [0.0, 1.0, 0.0];
        x_v_in_b = vec3_sub(x_ref, vec3_scale(z_v_in_b, vec3_dot(z_v_in_b, x_ref)));
    }
    let mut x_v_in_b = vec3_normalize(x_v_in_b)?;
    let y_v_in_b = vec3_normalize(vec3_cross(z_v_in_b, x_v_in_b))?;
    x_v_in_b = vec3_normalize(vec3_cross(y_v_in_b, z_v_in_b))?;
    Some([
        [x_v_in_b[0], y_v_in_b[0], z_v_in_b[0]],
        [x_v_in_b[1], y_v_in_b[1], z_v_in_b[1]],
        [x_v_in_b[2], y_v_in_b[2], z_v_in_b[2]],
    ])
}

fn quat_to_rotmat(q: [f32; 4]) -> [[f32; 3]; 3] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    let inv = if n2 > 1.0e-9 { 1.0 / sqrt_f32(n2) } else { 1.0 };
    let q0 = q[0] * inv;
    let q1 = q[1] * inv;
    let q2 = q[2] * inv;
    let q3 = q[3] * inv;
    [
        [
            1.0 - 2.0 * (q2 * q2 + q3 * q3),
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            1.0 - 2.0 * (q1 * q1 + q3 * q3),
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        ],
    ]
}

fn rotmat_to_quat(r: [[f32; 3]; 3]) -> [f32; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let mut q = if tr > 0.0 {
        let s = sqrt_f32(tr + 1.0) * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = sqrt_f32(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = sqrt_f32(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = sqrt_f32(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    quat_normalize(&mut q);
    q
}

fn rot_to_euler_zyx(r: [[f32; 3]; 3]) -> [f32; 3] {
    let pitch = asin_f32((-r[2][0]).clamp(-1.0, 1.0));
    let roll = atan2_f32(r[2][1], r[2][2]);
    let yaw = atan2_f32(r[1][0], r[0][0]);
    [roll, pitch, yaw]
}

fn quat_from_yaw(yaw_rad: f32) -> [f32; 4] {
    let half = 0.5 * yaw_rad;
    [cos_f32(half), 0.0, 0.0, sin_f32(half)]
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_from_small_angle(dtheta: [f32; 3]) -> [f32; 4] {
    let mut q = [1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]];
    quat_normalize(&mut q);
    q
}

fn quat_normalize(q: &mut [f32; 4]) {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 <= 1.0e-12 {
        *q = [1.0, 0.0, 0.0, 0.0];
        return;
    }
    let inv = 1.0 / sqrt_f32(n2);
    for v in q {
        *v *= inv;
    }
}

fn diag3(v: [f32; 3]) -> [[f32; 3]; 3] {
    [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]
}

fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ],
        [
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ],
    ]
}

fn mat3_vec(a: [[f32; 3]; 3], x: [f32; 3]) -> [f32; 3] {
    [
        a[0][0] * x[0] + a[0][1] * x[1] + a[0][2] * x[2],
        a[1][0] * x[0] + a[1][1] * x[1] + a[1][2] * x[2],
        a[2][0] * x[0] + a[2][1] * x[1] + a[2][2] * x[2],
    ]
}

fn transpose3(a: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn horizontal_accel_xy_for_q(q_bv: [f32; 4], accel_b: [f32; 3]) -> [f32; 2] {
    let accel_v = mat3_vec(transpose3(quat_to_rotmat(q_bv)), accel_b);
    [accel_v[0], accel_v[1]]
}

fn horizontal_accel_angle_error(q_bv: [f32; 4], accel_b: [f32; 3], gnss_xy: [f32; 2]) -> f32 {
    let imu_xy = horizontal_accel_xy_for_q(q_bv, accel_b);
    let cross = imu_xy[0] * gnss_xy[1] - imu_xy[1] * gnss_xy[0];
    let dot = imu_xy[0] * gnss_xy[0] + imu_xy[1] * gnss_xy[1];
    atan2_f32(cross, dot)
}

fn projected_gnss_accel_covariance(
    tangent_hat_n: [f32; 2],
    lateral_hat_n: [f32; 2],
    vel_prev_std_mps: [f32; 3],
    vel_curr_std_mps: [f32; 3],
    dt_s: f32,
) -> [[f32; 2]; 2] {
    let dt2_inv = 1.0 / (dt_s * dt_s).max(1.0e-9);
    let cov_ne = [
        sq_f32(vel_prev_std_mps[0]) + sq_f32(vel_curr_std_mps[0]),
        sq_f32(vel_prev_std_mps[1]) + sq_f32(vel_curr_std_mps[1]),
    ];
    let cov_ne = [cov_ne[0] * dt2_inv, cov_ne[1] * dt2_inv];
    [
        [
            tangent_hat_n[0] * tangent_hat_n[0] * cov_ne[0]
                + tangent_hat_n[1] * tangent_hat_n[1] * cov_ne[1],
            tangent_hat_n[0] * lateral_hat_n[0] * cov_ne[0]
                + tangent_hat_n[1] * lateral_hat_n[1] * cov_ne[1],
        ],
        [
            lateral_hat_n[0] * tangent_hat_n[0] * cov_ne[0]
                + lateral_hat_n[1] * tangent_hat_n[1] * cov_ne[1],
            lateral_hat_n[0] * lateral_hat_n[0] * cov_ne[0]
                + lateral_hat_n[1] * lateral_hat_n[1] * cov_ne[1],
        ],
    ]
}

fn horizontal_heading_variance(input: HorizontalHeadingVarianceInput) -> f32 {
    let imu_xy = horizontal_accel_xy_for_q(input.q_bv, input.accel_b);
    let mut imu_cov_xy = [[0.0; 2]; 2];
    let imu_count = (input.imu_sample_count.max(1)) as f32;
    let imu_mean_var = sq_f32(input.imu_accel_std_mps2) / imu_count;
    imu_cov_xy[0][0] = imu_mean_var;
    imu_cov_xy[1][1] = imu_mean_var;

    input.model_var_rad2.max(0.0)
        + angle_variance_from_vector(imu_xy, imu_cov_xy)
        + angle_variance_from_vector(input.gnss_xy, input.gnss_cov_xy)
}

fn horizontal_heading_jacobian(q_bv: [f32; 4], accel_b: [f32; 3]) -> [f32; 3] {
    // For r = angle(gnss_xy) - angle(f_v,xy), H differentiates the predicted
    // angle: C(q * delta_q)^T f_b ~= f_v + [f_v]x delta_theta_v.
    let f_v = mat3_vec(transpose3(quat_to_rotmat(q_bv)), accel_b);
    let inv_horizontal_norm2 = 1.0 / (f_v[0] * f_v[0] + f_v[1] * f_v[1]);
    [
        f_v[2] * f_v[0] * inv_horizontal_norm2,
        f_v[2] * f_v[1] * inv_horizontal_norm2,
        -1.0,
    ]
}

fn angle_variance_from_vector(v: [f32; 2], cov: [[f32; 2]; 2]) -> f32 {
    let n2 = v[0] * v[0] + v[1] * v[1];
    if n2 <= 1.0e-9 {
        return sq_f32(core::f32::consts::PI);
    }
    let grad = [-v[1] / n2, v[0] / n2];
    (grad[0] * (cov[0][0] * grad[0] + cov[0][1] * grad[1])
        + grad[1] * (cov[1][0] * grad[0] + cov[1][1] * grad[1]))
        .max(0.0)
}

fn mat2_mul(a: [[f32; 2]; 2], b: [[f32; 2]; 2]) -> [[f32; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn transpose2(a: [[f32; 2]; 2]) -> [[f32; 2]; 2] {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

fn inject_small_angle(q_bv: &mut [f32; 4], dtheta: [f32; 3]) {
    *q_bv = quat_mul(*q_bv, quat_from_small_angle(dtheta));
    quat_normalize(q_bv);
}

fn inject_vehicle_yaw(q_bv: &mut [f32; 4], dpsi: f32) {
    *q_bv = quat_mul(*q_bv, quat_from_yaw(dpsi));
    quat_normalize(q_bv);
}

/// Planar turn NHC: vehicle roll/pitch rates are zero. The yaw gain is zero;
/// the tilt correction transports existing tilt/yaw error correlations.
fn apply_turn_gyro(
    q_bv: &mut [f32; 4],
    p: &mut [[f32; 3]; 3],
    gyro_b: [f32; 3],
    r_var: f32,
) -> f32 {
    let gyro_v = mat3_vec(transpose3(quat_to_rotmat(*q_bv)), gyro_b);
    let h = [[0.0, -gyro_v[2]], [gyro_v[2], 0.0]];
    let tilt_p = [[p[0][0], p[0][1]], [p[1][0], p[1][1]]];
    let ph = mat2_mul(tilt_p, transpose2(h));
    let mut s = mat2_mul(h, ph);
    s[0][0] += r_var;
    s[1][1] += r_var;
    let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    if !det.is_finite() || det <= 0.0 {
        return 0.0;
    }
    let s_inv = [
        [s[1][1] / det, -s[0][1] / det],
        [-s[1][0] / det, s[0][0] / det],
    ];
    let k = mat2_mul(ph, s_inv);
    let residual = [-gyro_v[0], -gyro_v[1]];
    inject_small_angle(
        q_bv,
        [
            k[0][0] * residual[0] + k[0][1] * residual[1],
            k[1][0] * residual[0] + k[1][1] * residual[1],
            0.0,
        ],
    );

    // Joseph form keeps the small tilt covariance positive under rounding.
    let kh = mat2_mul(k, h);
    let a = [[1.0 - kh[0][0], -kh[0][1]], [-kh[1][0], 1.0 - kh[1][1]]];
    let apa = mat2_mul(mat2_mul(a, tilt_p), transpose2(a));
    let kkt = mat2_mul(k, transpose2(k));
    p[0][0] = apa[0][0] + r_var * kkt[0][0];
    p[1][1] = apa[1][1] + r_var * kkt[1][1];
    p[0][1] = 0.5 * (apa[0][1] + apa[1][0] + r_var * (kkt[0][1] + kkt[1][0]));
    p[1][0] = p[0][1];
    let cross = [p[0][2], p[1][2]];
    p[0][2] = a[0][0] * cross[0] + a[0][1] * cross[1];
    p[1][2] = a[1][0] * cross[0] + a[1][1] * cross[1];
    p[2][0] = p[0][2];
    p[2][1] = p[1][2];
    residual[0] * (s_inv[0][0] * residual[0] + s_inv[0][1] * residual[1])
        + residual[1] * (s_inv[1][0] * residual[0] + s_inv[1][1] * residual[1])
}

fn apply_vehicle_yaw_angle(
    q_bv: &mut [f32; 4],
    p: &mut [[f32; 3]; 3],
    accel_b: [f32; 3],
    angle_err_rad: f32,
    r_var: f32,
) -> f32 {
    let h = horizontal_heading_jacobian(*q_bv, accel_b);
    let ph = mat3_vec(*p, h);
    let r_var = r_var.max(1.0e-9);
    let s = vec3_dot(h, ph) + r_var;
    if !s.is_finite() || s <= 0.0 {
        return 0.0;
    }
    // Consider the persistent tilt error rather than adding its uncertainty to
    // independent measurement noise on every window. Only yaw has a gain.
    let k = ph[2] / s;
    let a = [-k * h[0], -k * h[1], 1.0 - k * h[2]];
    let yaw_var = vec3_dot(a, mat3_vec(*p, a)) + k * k * r_var;
    let cross = [vec3_dot(p[0], a), vec3_dot(p[1], a)];
    let dpsi = k * angle_err_rad;
    inject_vehicle_yaw(q_bv, dpsi);
    // Re-express the tilt ellipse in the corrected vehicle axes, without
    // adding tilt information: P_tilt' = R(-dpsi) P_tilt R(-dpsi)^T.
    // Mean/anisotropy form leaves an isotropic block exactly unchanged.
    let mean = 0.5 * (p[0][0] + p[1][1]);
    let difference = 0.5 * (p[0][0] - p[1][1]);
    let cos_2psi = cos_f32(2.0 * dpsi);
    let sin_2psi = sin_f32(2.0 * dpsi);
    let rotated_difference = difference * cos_2psi + p[0][1] * sin_2psi;
    p[0][1] = p[0][1] * cos_2psi - difference * sin_2psi;
    p[1][0] = p[0][1];
    p[0][0] = mean + rotated_difference;
    p[1][1] = mean - rotated_difference;
    p[2][2] = yaw_var;
    let cosine = cos_f32(dpsi);
    let sine = sin_f32(dpsi);
    p[0][2] = cosine * cross[0] + sine * cross[1];
    p[1][2] = -sine * cross[0] + cosine * cross[1];
    p[2][0] = p[0][2];
    p[2][1] = p[1][2];
    angle_err_rad * angle_err_rad / s
}

fn norm2(v: [f32; 2]) -> f32 {
    sqrt_f32(v[0] * v[0] + v[1] * v[1])
}

fn vec2_normalize(v: [f32; 2]) -> Option<[f32; 2]> {
    let n = norm2(v);
    if !n.is_finite() || n <= 1.0e-8 {
        None
    } else {
        Some([v[0] / n, v[1] / n])
    }
}

fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec3_norm(v: [f32; 3]) -> f32 {
    sqrt_f32(vec3_dot(v, v))
}

fn vec3_normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let n = vec3_norm(v);
    if !n.is_finite() || n <= 1.0e-6 {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

fn vec3_scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn wrap_pi_mod(rad: f32) -> f32 {
    let two_pi = 2.0 * core::f32::consts::PI;
    let mut y = (rad + core::f32::consts::PI) % two_pi;
    if y < 0.0 {
        y += two_pi;
    }
    y - core::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual}, tolerance {tol}"
        );
    }

    #[test]
    fn post_coarse_refinement_scales_prediction_noise() {
        let cfg = AlignConfig {
            q_mount_std_rad: [0.01, 0.02, 0.03],
            refine_after_coarse_ready: true,
            refine_process_noise_scale: 0.25,
            ..AlignConfig::default()
        };
        let mut align = Align::new(cfg);
        align.yaw_observed = true;
        align.P = diag3([sq_f32(4.0_f32.to_radians()); 3]);
        let before = align.P;

        align.predict(2.0);

        for axis in 0..3 {
            let q = cfg.q_mount_std_rad[axis] * cfg.refine_process_noise_scale;
            let expected = before[axis][axis] + q * q * 2.0;
            let actual = align.P[axis][axis];
            assert!(
                (actual - expected).abs() <= 1.0e-9,
                "axis {axis}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn refinement_is_inactive_before_coarse_ready() {
        let cfg = AlignConfig {
            q_mount_std_rad: [0.01, 0.02, 0.03],
            refine_after_coarse_ready: true,
            refine_process_noise_scale: 0.25,
            refine_observation_std_scale: 4.0,
            ..AlignConfig::default()
        };
        let mut align = Align::new(cfg);
        let before = align.P;

        align.predict(2.0);

        for axis in 0..3 {
            let q = cfg.q_mount_std_rad[axis];
            let expected = before[axis][axis] + q * q * 2.0;
            let actual = align.P[axis][axis];
            assert!(
                (actual - expected).abs() <= 1.0e-9,
                "axis {axis}: expected {expected}, got {actual}"
            );
        }
        assert_eq!(align.refinement_observation_std_scale(), 1.0);
    }

    #[test]
    fn default_config_preserves_original_refinement_behavior() {
        let mut align = Align::new(AlignConfig::default());
        align.yaw_observed = true;
        align.P = diag3([sq_f32(4.0_f32.to_radians()); 3]);

        assert!(!align.refinement_active());
        assert_eq!(align.refinement_process_noise_scale(), 1.0);
        assert_eq!(align.refinement_observation_std_scale(), 1.0);
    }

    #[test]
    fn default_observation_noise_is_conservative() {
        let cfg = AlignConfig::default();
        assert_close(cfg.r_accel_std_mps2, 4.0, 1.0e-6);
        assert_close(cfg.r_horiz_yaw_std_rad.to_degrees(), 1.0, 1.0e-6);
        assert_close(cfg.r_turn_gyro_std_radps.to_degrees(), 2.0, 1.0e-6);
    }

    #[test]
    fn gravity_tilt_init_uses_conservative_tilt_sigma() {
        let mut align = Align::new(AlignConfig::default());
        align
            .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
            .unwrap();
        assert_close(align.sigma_deg()[0], 10.0, 1.0e-3);
        assert_close(align.sigma_deg()[1], 10.0, 1.0e-3);
        assert_close(align.sigma_deg()[2], 60.0, 1.0e-3);
    }

    #[test]
    fn coarse_progress_uses_tilt_then_yaw_covariance_collapse() {
        let mut align = Align::new(AlignConfig::default());
        align.P = diag3([
            sq_f32(10.0_f32.to_radians()),
            sq_f32(10.0_f32.to_radians()),
            sq_f32(60.0_f32.to_radians()),
        ]);
        assert_close(align.coarse_progress(), 0.0, 1.0e-6);

        align.P = diag3([
            sq_f32(5.0_f32.to_radians()),
            sq_f32(5.0_f32.to_radians()),
            sq_f32(60.0_f32.to_radians()),
        ]);
        assert_close(align.coarse_progress(), 0.3, 1.0e-6);

        align.P = diag3([
            sq_f32(7.5_f32.to_radians()),
            sq_f32(7.5_f32.to_radians()),
            sq_f32(34.0_f32.to_radians()),
        ]);
        assert_close(align.coarse_progress(), 0.5, 1.0e-6);

        align.P = diag3([
            sq_f32(5.0_f32.to_radians()),
            sq_f32(5.0_f32.to_radians()),
            sq_f32(8.0_f32.to_radians()),
        ]);
        assert_close(align.coarse_progress(), 1.0, 1.0e-6);
    }

    #[test]
    fn scalar_horizontal_update_reduces_yaw_residual() {
        let mut q_bv = [1.0, 0.0, 0.0, 0.0];
        inject_small_angle(&mut q_bv, [0.12, -0.08, 0.55]);
        let accel_b = [1.1, -0.35, -9.72];
        let gnss_xy = [0.4, 1.0];
        let mut p = diag3([
            sq_f32(15.0_f32.to_radians()),
            sq_f32(15.0_f32.to_radians()),
            sq_f32(45.0_f32.to_radians()),
        ]);
        let angle_err = horizontal_accel_angle_error(q_bv, accel_b, gnss_xy);
        let before = angle_err.abs();

        apply_vehicle_yaw_angle(
            &mut q_bv,
            &mut p,
            accel_b,
            angle_err,
            sq_f32(5.0_f32.to_radians()),
        );

        let after = horizontal_accel_angle_error(q_bv, accel_b, gnss_xy).abs();
        assert!(
            after < before,
            "expected residual reduction, before={before}, after={after}"
        );
    }

    #[test]
    fn scalar_horizontal_update_preserves_tilt_and_retains_error_correlations() {
        let mut q_bv = [1.0, 0.0, 0.0, 0.0];
        inject_small_angle(&mut q_bv, [0.1, -0.2, 0.4]);
        let mut p = [[0.10, 0.01, 0.03], [0.01, 0.20, -0.04], [0.03, -0.04, 0.30]];

        apply_vehicle_yaw_angle(
            &mut q_bv,
            &mut p,
            [1.0, 0.0, -GRAVITY_MPS2],
            20.0_f32.to_radians(),
            sq_f32(2.0_f32.to_radians()),
        );

        assert!(p[0][2].abs() + p[1][2].abs() > 1.0e-3);
        assert_eq!(p[0][2], p[2][0]);
        assert_eq!(p[1][2], p[2][1]);
        assert_close(p[0][0] + p[1][1], 0.30, 1.0e-6);
        assert_close(p[0][0] * p[1][1] - p[0][1] * p[1][0], 0.0199, 1.0e-6);
    }

    #[test]
    fn yaw_correction_rotates_anisotropic_tilt_covariance_axes() {
        let mut q = [1.0, 0.0, 0.0, 0.0];
        let mut p = diag3([0.1, 0.4, 1.0]);
        // Gain 1/2 and innovation pi give a -90-degree vehicle yaw correction.
        let score =
            apply_vehicle_yaw_angle(&mut q, &mut p, [1.0, 0.0, 0.0], core::f32::consts::PI, 1.0);
        assert_close(score, sq_f32(core::f32::consts::PI) / 2.0, 1.0e-6);
        assert_close(p[0][0], 0.4, 1.0e-6);
        assert_close(p[1][1], 0.1, 1.0e-6);
        assert_close(p[0][1], 0.0, 1.0e-6);
        let down = mat3_vec(quat_to_rotmat(q), [0.0, 0.0, 1.0]);
        assert_eq!(down, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn turn_gyro_update_does_not_reduce_yaw_covariance() {
        let window = AlignWindowSummary {
            dt: 0.5,
            mean_gyro_b: [0.02, -0.01, 0.20],
            mean_accel_b: [0.0, 0.0, -GRAVITY_MPS2],
            gnss_vel_prev_n: [5.0, 0.0, 0.0],
            gnss_vel_curr_n: [4.975, 0.499, 0.0],
            gnss_vel_prev_std_mps: [0.05; 3],
            gnss_vel_curr_std_mps: [0.05; 3],
            imu_sample_count: 50,
        };
        let cfg = AlignConfig {
            min_speed_mps: 0.1,
            min_turn_rate_radps: 0.01,
            q_mount_std_rad: [0.0; ALIGN_N_STATES],
            ..AlignConfig::default()
        };
        let mut align = Align::new(cfg);
        align.P[2][2] = sq_f32(30.0_f32.to_radians());
        let pzz_before = align.P[2][2];

        align.update_window(&window);

        assert!(
            (align.P[2][2] - pzz_before).abs() < 1.0e-9,
            "turn gyro should not reduce yaw covariance"
        );
        assert_eq!(align.P[0][2], 0.0);
        assert_eq!(align.P[1][2], 0.0);
    }

    #[test]
    fn coarse_ready_uses_conservative_axis_sigmas() {
        let mut align = Align::new(AlignConfig::default());
        align.yaw_observed = true;
        align.P = diag3([
            sq_f32(4.0_f32.to_radians()),
            sq_f32(4.0_f32.to_radians()),
            sq_f32(7.0_f32.to_radians()),
        ]);
        assert!(align.coarse_alignment_ready());

        align.P[0][0] = sq_f32(6.0_f32.to_radians());
        assert!(!align.coarse_alignment_ready());
        align.P[0][0] = sq_f32(4.0_f32.to_radians());
        align.P[1][1] = sq_f32(6.0_f32.to_radians());
        assert!(!align.coarse_alignment_ready());
        align.P[1][1] = sq_f32(4.0_f32.to_radians());
        align.P[2][2] = sq_f32(9.0_f32.to_radians());
        assert!(!align.coarse_alignment_ready());
    }

    #[test]
    fn readiness_tracks_prediction_and_reinitialization() {
        let mut align = Align::new(AlignConfig {
            q_mount_std_rad: [1.0; 3],
            ..AlignConfig::default()
        });
        align.yaw_observed = true;
        align.P = diag3([sq_f32(4.0_f32.to_radians()); 3]);
        assert!(align.coarse_alignment_ready());

        align.predict(1.0);
        assert!(!align.coarse_alignment_ready());
        assert!(align.coarse_progress() < 1.0);

        align
            .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
            .unwrap();
        assert!(!align.coarse_alignment_ready());
        assert!(!align.yaw_observed);
    }

    #[test]
    fn body_covariance_rotates_all_vehicle_error_correlations() {
        let h = core::f32::consts::FRAC_1_SQRT_2;
        let align = Align {
            q_bv: [h, 0.0, h, 0.0],
            P: [
                [0.11, 0.012, -0.013],
                [0.012, 0.22, 0.023],
                [-0.013, 0.023, 0.33],
            ],
            ..Align::default()
        };
        let expected = [
            [0.33, 0.023, 0.013],
            [0.023, 0.22, -0.012],
            [0.013, -0.012, 0.11],
        ];
        for (row, expected_row) in align.covariance_body().iter().zip(expected) {
            for (actual, expected) in row.iter().zip(expected_row) {
                assert_close(*actual, expected, 1.0e-6);
            }
        }
    }

    #[test]
    fn derived_horizontal_heading_variance_increases_with_gnss_velocity_noise() {
        let q_bv = [1.0, 0.0, 0.0, 0.0];
        let accel_b = [1.0, 0.0, -GRAVITY_MPS2];
        let gnss_xy = [1.0, 0.0];
        let low_gnss_cov = [[0.01, 0.0], [0.0, 0.01]];
        let high_gnss_cov = [[1.0, 0.0], [0.0, 1.0]];

        let low = horizontal_heading_variance(HorizontalHeadingVarianceInput {
            q_bv,
            accel_b,
            imu_sample_count: 50,
            imu_accel_std_mps2: 0.1,
            gnss_xy,
            gnss_cov_xy: low_gnss_cov,
            model_var_rad2: sq_f32(0.1_f32.to_radians()),
        });
        let high = horizontal_heading_variance(HorizontalHeadingVarianceInput {
            q_bv,
            accel_b,
            imu_sample_count: 50,
            imu_accel_std_mps2: 0.1,
            gnss_xy,
            gnss_cov_xy: high_gnss_cov,
            model_var_rad2: sq_f32(0.1_f32.to_radians()),
        });

        assert!(high > low, "high={high}, low={low}");
    }

    #[test]
    fn horizontal_heading_jacobian_matches_vehicle_local_perturbations() {
        let mut q = [1.0, 0.0, 0.0, 0.0];
        inject_small_angle(&mut q, [0.4, -0.8, 0.7]);
        let accel_b = [1.2, -2.0, -9.4];
        let analytic = horizontal_heading_jacobian(q, accel_b);
        let epsilon = 1.0e-3;
        for axis in 0..3 {
            let mut delta = [0.0; 3];
            delta[axis] = epsilon;
            let mut plus = q;
            inject_small_angle(&mut plus, delta);
            delta[axis] = -epsilon;
            let mut minus = q;
            inject_small_angle(&mut minus, delta);
            let plus = horizontal_accel_angle_error(plus, accel_b, [1.0, 0.0]);
            let minus = horizontal_accel_angle_error(minus, accel_b, [1.0, 0.0]);
            assert_close(
                analytic[axis],
                -wrap_pi_mod(plus - minus) / (2.0 * epsilon),
                1.0e-3,
            );
        }
    }

    #[test]
    fn repeated_yaw_windows_cannot_average_away_the_same_unknown_tilt() {
        let mut q = [1.0, 0.0, 0.0, 0.0];
        let tilt_var = sq_f32(10.0_f32.to_radians());
        let yaw_var = sq_f32(60.0_f32.to_radians());
        let mut p = diag3([tilt_var, tilt_var, yaw_var]);
        let accel_b = [1.0, 0.0, -GRAVITY_MPS2];
        let projected_tilt_var = sq_f32(GRAVITY_MPS2) * tilt_var;
        // Infinite repetitions can remove white measurement noise, but cannot
        // resolve yaw from this same unknown tilt with only one force direction.
        let unresolved_yaw_var = yaw_var * projected_tilt_var / (yaw_var + projected_tilt_var);
        for _ in 0..1000 {
            apply_vehicle_yaw_angle(&mut q, &mut p, accel_b, 0.0, sq_f32(5.0_f32.to_radians()));
        }
        assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(p[0][0], tilt_var);
        assert_eq!(p[1][1], tilt_var);
        assert!(p[2][2] >= 0.99 * unresolved_yaw_var);
        assert!(p[2][2] < yaw_var);
        assert!(p[0][2].abs() > 1.0e-3);
        assert!(p[0][0] * p[2][2] - sq_f32(p[0][2]) >= 0.0);
    }

    #[test]
    fn gyro_tilt_update_transports_correlations_without_yaw_gain() {
        let mut q = [1.0, 0.0, 0.0, 0.0];
        let mut p = [[0.03, 0.0, 0.02], [0.0, 0.03, -0.01], [0.02, -0.01, 1.0]];
        apply_turn_gyro(
            &mut q,
            &mut p,
            [0.01, -0.02, 0.2],
            sq_f32(2.0_f32.to_radians()),
        );
        assert_eq!(q[3], 0.0);
        assert_eq!(p[2][2], 1.0);
        assert!(p[0][2] > 0.0 && p[0][2] < 0.02);
        assert!(p[1][2] < 0.0 && p[1][2] > -0.01);
        assert_eq!(p[0][2], p[2][0]);
        assert_eq!(p[1][2], p[2][1]);
    }

    #[test]
    fn malformed_windows_leave_alignment_unchanged() {
        let mut align = Align::default();
        align
            .initialize_from_gravity([0.0, 0.0, -GRAVITY_MPS2])
            .unwrap();
        let before = align.clone();
        let valid = AlignWindowSummary {
            dt: 0.5,
            mean_gyro_b: [0.0, 0.0, 0.2],
            mean_accel_b: [0.0, 1.0, -GRAVITY_MPS2],
            gnss_vel_prev_n: [5.0, 0.0, 0.0],
            gnss_vel_curr_n: [4.975, 0.499, 0.0],
            gnss_vel_prev_std_mps: [0.1; 3],
            gnss_vel_curr_std_mps: [0.1; 3],
            imu_sample_count: 25,
        };
        for window in [
            AlignWindowSummary { dt: 0.0, ..valid },
            AlignWindowSummary { dt: -0.5, ..valid },
            AlignWindowSummary {
                dt: f32::NAN,
                ..valid
            },
            AlignWindowSummary {
                dt: f32::INFINITY,
                ..valid
            },
            AlignWindowSummary {
                imu_sample_count: 0,
                ..valid
            },
            AlignWindowSummary {
                mean_accel_b: [f32::NAN; 3],
                ..valid
            },
            AlignWindowSummary {
                gnss_vel_curr_std_mps: [-0.1; 3],
                ..valid
            },
        ] {
            let (score, trace) = align.update_window_with_trace(&window);
            assert_eq!(score, 0.0);
            assert_eq!(align.q_bv, before.q_bv);
            assert_eq!(align.P, before.P);
            assert!(trace.after_horiz_accel.is_none());
            assert!(trace.after_turn_gyro.is_none());
        }
    }
}

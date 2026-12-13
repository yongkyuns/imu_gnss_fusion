//! Public EKF-filter state, configuration, and diagnostic data layouts.

use super::generated::ERROR_STATES;
use crate::ProcessNoise;
use crate::math::{quat_conj_f32, quat_multiply_f32, quat_to_dcm_f32, transpose3_f32};

pub const UPDATE_DIAG_TYPES: usize = 10;

/// Start of the local-NED position-error block.
pub const IDX_POS_N: usize = 0;
/// Start of the local-NED velocity-error block.
pub const IDX_VEL_N: usize = 3;
/// Start of the left sensor-attitude error, resolved in local NED.
pub const IDX_PSI_N: usize = 6;
/// Start of the added specific-force correction error, resolved in sensor axes.
pub const IDX_B_F: usize = 9;
/// Start of the added angular-rate correction error, resolved in sensor axes.
pub const IDX_B_W: usize = 12;
/// Start of the left mounting error, resolved in car axes.
pub const IDX_PSI_C: usize = 15;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NominalState {
    /// Local-NED position in meters from the current anchor.
    pub pn: f32,
    pub pe: f32,
    pub pd: f32,
    /// Local-NED velocity in meters per second.
    pub vn: f32,
    pub ve: f32,
    pub vd: f32,
    /// Scalar-first sensor-to-navigation attitude: `R(q_ns) = C_ns`.
    pub q_ns0: f32,
    pub q_ns1: f32,
    pub q_ns2: f32,
    pub q_ns3: f32,
    /// Specific-force correction ADDED to the measured sensor channels, m/s².
    pub b_fx: f32,
    pub b_fy: f32,
    pub b_fz: f32,
    /// Angular-rate correction ADDED to the measured sensor channels, rad/s.
    pub b_wx: f32,
    pub b_wy: f32,
    pub b_wz: f32,
    /// Scalar-first sensor-to-car mount: `R(q_cs) = C_cs`, `x_c = C_cs x_s`.
    pub q_cs0: f32,
    pub q_cs1: f32,
    pub q_cs2: f32,
    pub q_cs3: f32,
}

impl Default for NominalState {
    fn default() -> Self {
        Self {
            pn: 0.0,
            pe: 0.0,
            pd: 0.0,
            vn: 0.0,
            ve: 0.0,
            vd: 0.0,
            q_ns0: 1.0,
            q_ns1: 0.0,
            q_ns2: 0.0,
            q_ns3: 0.0,
            b_fx: 0.0,
            b_fy: 0.0,
            b_fz: 0.0,
            b_wx: 0.0,
            b_wy: 0.0,
            b_wz: 0.0,
            q_cs0: 1.0,
            q_cs1: 0.0,
            q_cs2: 0.0,
            q_cs3: 0.0,
        }
    }
}

impl NominalState {
    /// Returns the scalar-first sensor-to-navigation quaternion `q_ns`.
    pub fn sensor_attitude_quaternion(&self) -> [f32; 4] {
        [self.q_ns0, self.q_ns1, self.q_ns2, self.q_ns3]
    }

    /// Returns the scalar-first sensor-to-car quaternion `q_cs`.
    pub fn mount_quaternion(&self) -> [f32; 4] {
        [self.q_cs0, self.q_cs1, self.q_cs2, self.q_cs3]
    }

    /// Returns car-to-navigation attitude `q_nc = q_ns * conjugate(q_cs)`.
    pub fn car_attitude_quaternion(&self) -> [f32; 4] {
        quat_multiply_f32(
            self.sensor_attitude_quaternion(),
            quat_conj_f32(self.mount_quaternion()),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateDiag {
    pub total_updates: u32,
    pub type_counts: [u32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_nx: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_nx: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_nz: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_nz: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_ny: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_ny: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_vel_n: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_vel_e: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_vel_d: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_vel_n: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_vel_e: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_vel_d: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_vel_h: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_b_wz: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_b_wz: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_b_w: [[f32; 3]; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_b_w: [[f32; 3]; UPDATE_DIAG_TYPES],
    pub sum_dx_b_f: [[f32; 3]; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_b_f: [[f32; 3]; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_mount_norm: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_cx: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_cy: [f32; UPDATE_DIAG_TYPES],
    pub sum_dx_psi_cz: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_cx: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_cy: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_dx_psi_cz: [f32; UPDATE_DIAG_TYPES],
    pub sum_innovation: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_innovation: [f32; UPDATE_DIAG_TYPES],
    pub sum_nis: [f32; UPDATE_DIAG_TYPES],
    pub max_nis: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_h_psi_nz: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_h_b_wz: [f32; UPDATE_DIAG_TYPES],
    pub sum_h_mount_norm: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_k_psi_nz: [f32; UPDATE_DIAG_TYPES],
    pub sum_k_mount_norm: [f32; UPDATE_DIAG_TYPES],
    pub sum_abs_corr_psi_nz_psi_cz: [f32; UPDATE_DIAG_TYPES],
    pub last_dx_psi_cx: f32,
    pub last_dx_psi_cy: f32,
    pub last_dx_psi_cz: f32,
    pub last_dx_psi_cx_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_dx_psi_cy_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_dx_psi_cz_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_k_psi_cz: f32,
    pub last_innovation: f32,
    pub last_innovation_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_innovation_var: f32,
    pub last_nis: f32,
    pub last_nis_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_h_mount_norm: f32,
    pub last_h_mount_norm_by_type: [f32; UPDATE_DIAG_TYPES],
    pub last_corr_psi_nz_psi_cz: f32,
    pub last_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub nominal: NominalState,
    pub p: [[f32; ERROR_STATES]; ERROR_STATES],
    pub noise: ProcessNoise,
    pub update_diag: UpdateDiag,
    pub last_dx: [f32; ERROR_STATES],
    pub last_h_by_obs: [[f32; ERROR_STATES]; 8],
    pub last_dx_by_obs: [[f32; ERROR_STATES]; 8],
    pub last_k_by_obs: [[f32; ERROR_STATES]; 8],
    pub last_obs_count: i32,
    pub last_obs_types: [i32; 8],
    pub last_residuals: [f32; 8],
    pub last_effective_residuals: [f32; 8],
    pub last_innovation_vars: [f32; 8],
}

impl State {
    /// Returns car-axis attitude covariance, including sensor/mount cross terms.
    /// The derived error is `psi_car_c = C_cn psi_n - psi_c`.
    pub fn car_attitude_covariance(&self) -> [[f32; 3]; 3] {
        let c_cn = transpose3_f32(quat_to_dcm_f32(self.nominal.car_attitude_quaternion()));
        let mut result = [[0.0; 3]; 3];
        for (i, row) in result.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = self.p[IDX_PSI_C + i][IDX_PSI_C + j];
                for a in 0..3 {
                    *value -= c_cn[i][a] * self.p[IDX_PSI_N + a][IDX_PSI_C + j];
                    *value -= self.p[IDX_PSI_C + i][IDX_PSI_N + a] * c_cn[j][a];
                    for b in 0..3 {
                        *value += c_cn[i][a] * self.p[IDX_PSI_N + a][IDX_PSI_N + b] * c_cn[j][b];
                    }
                }
            }
        }
        result
    }
}

impl Default for State {
    fn default() -> Self {
        Self {
            nominal: NominalState {
                q_cs0: 1.0,
                ..NominalState::default()
            },
            p: [[0.0; ERROR_STATES]; ERROR_STATES],
            noise: ProcessNoise::lsm6dso_104hz(),
            update_diag: UpdateDiag::default(),
            last_dx: [0.0; ERROR_STATES],
            last_h_by_obs: [[0.0; ERROR_STATES]; 8],
            last_dx_by_obs: [[0.0; ERROR_STATES]; 8],
            last_k_by_obs: [[0.0; ERROR_STATES]; 8],
            last_obs_count: 0,
            last_obs_types: [0; 8],
            last_residuals: [0.0; 8],
            last_effective_residuals: [0.0; 8],
            last_innovation_vars: [0.0; 8],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ImuDelta {
    /// Sensor-frame delta angle `[x, y, z]`, radians.
    pub dax: f32,
    pub day: f32,
    pub daz: f32,
    /// Sensor-frame delta velocity `[x, y, z]`, meters per second.
    pub dvx: f32,
    pub dvy: f32,
    pub dvz: f32,
    /// Integration interval, seconds.
    pub dt: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct GnssSample {
    /// Timestamp, seconds.
    pub t_s: f32,
    /// Local-NED position `[north, east, down]`, meters from the current anchor.
    pub pos_ned_m: [f32; 3],
    /// Local-NED velocity `[north, east, down]`, meters per second.
    pub vel_ned_mps: [f32; 3],
    /// One-sigma local-NED position standard deviations, meters.
    pub pos_std_m: [f32; 3],
    /// One-sigma local-NED velocity standard deviations, meters per second.
    pub vel_std_mps: [f32; 3],
    /// Optional local-NED heading, radians clockwise from north toward east.
    pub heading_rad: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GnssUpdateResult {
    /// Bitmask of GNSS rejection/bypass events emitted while processing this sample.
    pub event_mask: u32,
}

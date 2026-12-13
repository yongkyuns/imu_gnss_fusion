//! Standalone EKF-state operation helpers.
//!
//! These types provide error injection and reset helpers for focused tests
//! and derivation checks. Propagation uses the generated production model.
//! The production runtime is [`crate::ekf::Filter`]. Names match the current
//! mount-in-propagation convention: `R(q_nv) = C_nv` and `R(q_bv) = C_bv`.
//! The physical vehicle-to-body mount `q_bv` is stored in runtime `q_bv*`
//! fields.

use crate::math::{normalize_quat_f32, normalized_quat_f32, quat_multiply_f32};

pub const NOMINAL_STATE_DIM: usize = 20;
pub const ERROR_STATE_DIM: usize = super::generated::ERROR_STATES;

pub const IDX_DTHETA_X: usize = 0;
pub const IDX_DTHETA_Y: usize = 1;
pub const IDX_DTHETA_Z: usize = 2;
pub const IDX_DVEL_N: usize = 3;
pub const IDX_DVEL_E: usize = 4;
pub const IDX_DVEL_D: usize = 5;
pub const IDX_DPOS_N: usize = 6;
pub const IDX_DPOS_E: usize = 7;
pub const IDX_DPOS_D: usize = 8;
pub const IDX_DBG_X: usize = 9;
pub const IDX_DBG_Y: usize = 10;
pub const IDX_DBG_Z: usize = 11;
pub const IDX_DBA_X: usize = 12;
pub const IDX_DBA_Y: usize = 13;
pub const IDX_DBA_Z: usize = 14;
pub const IDX_DPSI_BV_X: usize = 15;
pub const IDX_DPSI_BV_Y: usize = 16;
pub const IDX_DPSI_BV_Z: usize = 17;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NominalState {
    /// NED/navigation-frame attitude with respect to the vehicle frame.
    ///
    /// `R(q_nv) = C_nv`, `x_n = C_nv x_v`.
    pub q_nv: [f32; 4],
    pub vel_n: [f32; 3],
    pub pos_n: [f32; 3],
    /// Additive sensor gyro bias in the IMU body frame, subtracted from measurements.
    pub gyro_bias_b: [f32; 3],
    /// Additive sensor accelerometer bias in the IMU body frame, subtracted from measurements.
    pub accel_bias_b: [f32; 3],
    /// Physical vehicle-to-body mount quaternion, with `R(q_bv) = C_bv`.
    pub q_bv: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErrorState {
    /// Small vehicle-frame attitude error, injected on the right of `q_nv`.
    pub dtheta_v: [f32; 3],
    pub dvel_n: [f32; 3],
    pub dpos_n: [f32; 3],
    pub dgyro_bias_b: [f32; 3],
    pub daccel_bias_b: [f32; 3],
    /// Small body-frame mount error, injected on the left of `q_bv`.
    pub dpsi_bv: [f32; 3],
}

impl NominalState {
    pub fn identity() -> Self {
        Self {
            q_nv: [1.0, 0.0, 0.0, 0.0],
            q_bv: [1.0, 0.0, 0.0, 0.0],
            ..Self::default()
        }
    }

    pub fn inject_error(&mut self, dx: ErrorState) {
        let dq = quat_from_delta_theta(dx.dtheta_v);
        self.q_nv = quat_multiply(self.q_nv, dq);
        normalize_quat(&mut self.q_nv);
        add_assign3(&mut self.vel_n, dx.dvel_n);
        add_assign3(&mut self.pos_n, dx.dpos_n);
        add_assign3(&mut self.gyro_bias_b, dx.dgyro_bias_b);
        add_assign3(&mut self.accel_bias_b, dx.daccel_bias_b);
        let dq_bv = quat_from_delta_theta(dx.dpsi_bv);
        self.q_bv = quat_multiply(dq_bv, self.q_bv);
        normalize_quat(&mut self.q_bv);
    }
}

impl ErrorState {
    pub fn zeros() -> Self {
        Self::default()
    }

    pub fn from_array(dx: [f32; ERROR_STATE_DIM]) -> Self {
        Self {
            dtheta_v: [dx[IDX_DTHETA_X], dx[IDX_DTHETA_Y], dx[IDX_DTHETA_Z]],
            dvel_n: [dx[IDX_DVEL_N], dx[IDX_DVEL_E], dx[IDX_DVEL_D]],
            dpos_n: [dx[IDX_DPOS_N], dx[IDX_DPOS_E], dx[IDX_DPOS_D]],
            dgyro_bias_b: [dx[IDX_DBG_X], dx[IDX_DBG_Y], dx[IDX_DBG_Z]],
            daccel_bias_b: [dx[IDX_DBA_X], dx[IDX_DBA_Y], dx[IDX_DBA_Z]],
            dpsi_bv: [dx[IDX_DPSI_BV_X], dx[IDX_DPSI_BV_Y], dx[IDX_DPSI_BV_Z]],
        }
    }

    pub fn to_array(self) -> [f32; ERROR_STATE_DIM] {
        [
            self.dtheta_v[0],
            self.dtheta_v[1],
            self.dtheta_v[2],
            self.dvel_n[0],
            self.dvel_n[1],
            self.dvel_n[2],
            self.dpos_n[0],
            self.dpos_n[1],
            self.dpos_n[2],
            self.dgyro_bias_b[0],
            self.dgyro_bias_b[1],
            self.dgyro_bias_b[2],
            self.daccel_bias_b[0],
            self.daccel_bias_b[1],
            self.daccel_bias_b[2],
            self.dpsi_bv[0],
            self.dpsi_bv[1],
            self.dpsi_bv[2],
        ]
    }
}

pub fn quat_from_delta_theta(dtheta: [f32; 3]) -> [f32; 4] {
    let dq = [1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]];
    normalized_quat_f32(dq)
}

pub fn quat_multiply(p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
    quat_multiply_f32(p, q)
}

pub fn normalize_quat(q: &mut [f32; 4]) {
    normalize_quat_f32(q);
}

/// Returns the production first-order reset for right attitude and left mount
/// corrections, including their opposite signs.
pub fn error_reset_jacobian(dx: ErrorState) -> [[f32; ERROR_STATE_DIM]; ERROR_STATE_DIM] {
    let mut g = [[0.0; ERROR_STATE_DIM]; ERROR_STATE_DIM];
    let mut i = 0;
    while i < ERROR_STATE_DIM {
        g[i][i] = 1.0;
        i += 1;
    }

    let attitude = super::generated::attitude_reset_jacobian(dx.dtheta_v);
    let mount = super::generated::attitude_reset_jacobian(dx.dpsi_bv.map(|v| -v));
    for r in 0..3 {
        for c in 0..3 {
            g[r][c] = attitude[r][c];
            g[IDX_DPSI_BV_X + r][IDX_DPSI_BV_X + c] = mount[r][c];
        }
    }
    g
}

fn add_assign3(dst: &mut [f32; 3], src: [f32; 3]) {
    dst[0] += src[0];
    dst[1] += src[1];
    dst[2] += src[2];
}

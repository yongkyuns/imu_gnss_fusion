//! OAN local error injection and covariance-reset helpers.
//!
//! These operate on the production nominal state. Both rotational errors are
//! true-minus-nominal left errors: `psi_n` in navigation axes and `psi_c` in car
//! axes. Correction offsets are added to the measured sensor inputs.

pub use super::types::NominalState;
use super::{IDX_B_F, IDX_B_W, IDX_POS_N, IDX_PSI_C, IDX_PSI_N, IDX_VEL_N};
use crate::math::{normalize_quat_f32, normalized_quat_f32, quat_multiply_f32};

pub const NOMINAL_STATE_DIM: usize = 20;
pub const ERROR_STATE_DIM: usize = super::generated::ERROR_STATES;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErrorState {
    pub dp_n: [f32; 3],
    pub dv_n: [f32; 3],
    /// Left sensor-attitude error, resolved in navigation axes.
    pub psi_n: [f32; 3],
    /// Error in the added specific-force correction, in sensor axes.
    pub db_f: [f32; 3],
    /// Error in the added angular-rate correction, in sensor axes.
    pub db_w: [f32; 3],
    /// Left mounting error, resolved in car axes.
    pub psi_c: [f32; 3],
}

impl NominalState {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn inject_error(&mut self, dx: ErrorState) {
        self.pn += dx.dp_n[0];
        self.pe += dx.dp_n[1];
        self.pd += dx.dp_n[2];
        self.vn += dx.dv_n[0];
        self.ve += dx.dv_n[1];
        self.vd += dx.dv_n[2];
        let mut q_ns = quat_multiply_f32(
            quat_from_small_angle(dx.psi_n),
            self.sensor_attitude_quaternion(),
        );
        normalize_quat_f32(&mut q_ns);
        [self.q_ns0, self.q_ns1, self.q_ns2, self.q_ns3] = q_ns;
        self.b_fx += dx.db_f[0];
        self.b_fy += dx.db_f[1];
        self.b_fz += dx.db_f[2];
        self.b_wx += dx.db_w[0];
        self.b_wy += dx.db_w[1];
        self.b_wz += dx.db_w[2];
        let mut q_cs = quat_multiply_f32(quat_from_small_angle(dx.psi_c), self.mount_quaternion());
        normalize_quat_f32(&mut q_cs);
        [self.q_cs0, self.q_cs1, self.q_cs2, self.q_cs3] = q_cs;
    }
}

impl ErrorState {
    pub fn zeros() -> Self {
        Self::default()
    }

    pub fn from_array(dx: [f32; ERROR_STATE_DIM]) -> Self {
        let block = |i: usize| [dx[i], dx[i + 1], dx[i + 2]];
        Self {
            dp_n: block(IDX_POS_N),
            dv_n: block(IDX_VEL_N),
            psi_n: block(IDX_PSI_N),
            db_f: block(IDX_B_F),
            db_w: block(IDX_B_W),
            psi_c: block(IDX_PSI_C),
        }
    }

    pub fn to_array(self) -> [f32; ERROR_STATE_DIM] {
        let mut result = [0.0; ERROR_STATE_DIM];
        for (offset, block) in [
            (IDX_POS_N, self.dp_n),
            (IDX_VEL_N, self.dv_n),
            (IDX_PSI_N, self.psi_n),
            (IDX_B_F, self.db_f),
            (IDX_B_W, self.db_w),
            (IDX_PSI_C, self.psi_c),
        ] {
            result[offset..offset + 3].copy_from_slice(&block);
        }
        result
    }
}

pub fn quat_from_small_angle(psi: [f32; 3]) -> [f32; 4] {
    normalized_quat_f32([1.0, 0.5 * psi[0], 0.5 * psi[1], 0.5 * psi[2]])
}

/// First-order reset for both left corrections: `I + [psi x]/2`.
pub fn error_reset_jacobian(dx: ErrorState) -> [[f32; ERROR_STATE_DIM]; ERROR_STATE_DIM] {
    let mut g = [[0.0; ERROR_STATE_DIM]; ERROR_STATE_DIM];
    for (i, row) in g.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for (offset, correction) in [(IDX_PSI_N, dx.psi_n), (IDX_PSI_C, dx.psi_c)] {
        let block = super::generated::attitude_reset_jacobian(correction);
        for r in 0..3 {
            for c in 0..3 {
                g[offset + r][offset + c] = block[r][c];
            }
        }
    }
    g
}

//! Observation models. Each type owns its prediction and full physical Jacobian.
//! Joint covariance conditioning belongs to estimation; direct Jacobian support
//! does not restrict which correlated state coordinates can be corrected.

pub mod gnss_position;
pub mod gnss_velocity;
pub mod gravity;
pub mod gyro_turn;
pub mod rear_axle;

use super::{math::*, prediction::ImuInput, state::NominalState};

pub use gnss_position::antenna_position;
pub use gnss_velocity::antenna_velocity;
pub use gravity::gravity_initialization;
pub use gyro_turn::gyro_turn;
pub use rear_axle::rear_axle_velocity;

/// Fixed components of installation geometry, car forward/right/down axes.
/// Antenna z and rear-axle x are estimated separately, and must be zero here.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Geometry {
    pub antenna_fixed_car: [f32; 3],
    pub rear_fixed_car: [f32; 3],
}

/// Values stay double precision only to preserve global antenna position.
/// All observation derivatives and non-position computations are single precision.
#[derive(Clone, Copy, Debug)]
pub struct Model<const M: usize> {
    pub value: [f64; M],
    pub h: [[f32; 21]; M],
    /// Derivative with respect to the SAME interval-mean accelerometer/gyro noise.
    pub d: [[f32; 6]; M],
}
impl<const M: usize> Model<M> {
    pub fn zero() -> Self {
        Self {
            value: [0.; M],
            h: [[0.; 21]; M],
            d: [[0.; 6]; M],
        }
    }
}

pub fn constraints(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<4> {
    let n = rear_axle_velocity(state, input, geometry);
    let t = gyro_turn(state, input, geometry);
    let mut result = Model::zero();
    for i in 0..2 {
        result.value[i] = n.value[i];
        result.h[i] = n.h[i];
        result.d[i] = n.d[i];
        result.value[i + 2] = t.value[i];
        result.h[i + 2] = t.h[i];
        result.d[i + 2] = t.d[i];
    }
    result
}
pub fn gnss(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<6> {
    let p = antenna_position(state, input, geometry);
    let v = antenna_velocity(state, input, geometry);
    let mut result = Model::zero();
    for i in 0..3 {
        result.value[i] = p.value[i];
        result.h[i] = p.h[i];
        result.d[i] = p.d[i];
        result.value[i + 3] = v.value[i];
        result.h[i + 3] = v.h[i];
        result.d[i + 3] = v.d[i];
    }
    result
}

pub(crate) struct LeverKinematics {
    pub c_cs: Mat3,
    pub c_ec: Mat3,
    pub c_ce: Mat3,
    pub rate_c: [f32; 3],
    pub velocity_c: [f32; 3],
}
pub(crate) fn kinematics(state: &NominalState, input: ImuInput) -> LeverKinematics {
    let c_cs = state.q_cs.matrix();
    let c_es = state.q_es.matrix();
    let c_ce = mat_mul(c_cs, transpose(c_es));
    let c_ec = transpose(c_ce);
    let w = add(input.angular_rate, state.b_omega.components);
    let earth_s = mat_vec(transpose(c_es), EARTH_RATE);
    LeverKinematics {
        c_cs,
        c_ec,
        c_ce,
        rate_c: mat_vec(c_cs, sub(w, earth_s)),
        velocity_c: mat_vec(c_ce, state.v_e.components),
    }
}
pub(crate) fn antenna_lever(state: &NominalState, g: &Geometry) -> [f32; 3] {
    let mut r = g.antenna_fixed_car;
    r[2] -= state.height_m;
    r
}
pub(crate) fn rear_lever(state: &NominalState, g: &Geometry) -> [f32; 3] {
    let mut r = g.rear_fixed_car;
    r[0] -= state.rear_distance_m;
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity() -> NominalState {
        let mut a = [0.; 23];
        a[0] = 6_378_137.;
        a[6] = 1.;
        a[16] = 1.;
        a[21] = 1.5;
        a[22] = 2.;
        NominalState::from_array(a).unwrap()
    }
    #[test]
    fn lever_signs_and_unobservable_directions() {
        let state = identity();
        let geometry = Geometry::default();
        let input = ImuInput {
            specific_force: [0.; 3],
            angular_rate: [0., 0., EARTH_RATE[2] + 0.2],
        };
        let n = rear_axle_velocity(&state, input, &geometry);
        assert!((n.value[0] + 0.4).abs() < 1e-7);
        assert!((n.h[0][20] + 0.2).abs() < 1e-7);
        let v = antenna_velocity(&state, input, &geometry);
        assert_eq!(v.value, [0.; 3]);
        assert!(v.h.iter().all(|r| r[19] == 0.));
        let t = gyro_turn(&state, input, &geometry);
        assert!((t.h[0][16] - 0.2).abs() < 1e-7);
        assert!((t.h[1][15] + 0.2).abs() < 1e-7);
        let straight = ImuInput {
            angular_rate: EARTH_RATE,
            ..input
        };
        assert!(
            rear_axle_velocity(&state, straight, &geometry)
                .h
                .iter()
                .all(|r| r[20] == 0.)
        );
    }
}

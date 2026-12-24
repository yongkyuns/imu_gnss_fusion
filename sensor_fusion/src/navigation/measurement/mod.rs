//! Observation models. Each type owns its prediction and full physical Jacobian.
//! Joint covariance conditioning belongs to estimation; direct Jacobian support
//! does not restrict which correlated state coordinates can be corrected.

pub mod gnss_position;
pub mod gnss_velocity;
pub mod gravity;
pub mod gyro_turn;
pub mod rear_axle;

use super::{
    geodetic::{Car, EARTH_RATE, Ecef, Mat3, Sensor},
    prediction::ImuInput,
    state::NominalState,
};
use stack_algebra::robotics::{RotationMatrix, Vector3, skew};
use stack_algebra::{Matrix, Vector, vector};

pub use gnss_position::antenna_position;
pub use gnss_velocity::antenna_velocity;
pub use gravity::gravity_initialization;
pub use gyro_turn::gyro_turn;
pub use rear_axle::rear_axle_velocity;

/// Fixed components of installation geometry, car forward/right/down axes.
/// Antenna z and rear-axle x are estimated separately, and must be zero here.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Geometry {
    pub antenna_fixed_car: Vector3<Car>,
    pub rear_fixed_car: Vector3<Car>,
}

/// Values stay double precision only to preserve global antenna position.
/// All observation derivatives and non-position computations are single precision.
#[derive(Clone, Copy, Debug)]
pub struct Model<const M: usize> {
    pub value: Vector<M, f64>,
    pub h: Matrix<M, 21>,
    /// Derivative with respect to the SAME interval-mean accelerometer/gyro noise.
    pub d: Matrix<M, 6>,
}
impl<const M: usize> Model<M> {
    pub fn zero() -> Self {
        Self {
            value: Vector::zeros(),
            h: Matrix::zeros(),
            d: Matrix::zeros(),
        }
    }
}

pub fn constraints(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<4> {
    constraints_selected(state, input, geometry, true, true)
}

/// Evaluate only the enabled observation blocks, with shared kinematics.
pub(crate) fn constraints_selected(
    state: &NominalState,
    input: ImuInput,
    geometry: &Geometry,
    rear_axle: bool,
    gyro_turn: bool,
) -> Model<4> {
    let mut result = Model::<4>::zero();
    if !rear_axle && !gyro_turn {
        return result;
    }
    let k = kinematics(state, input);
    if rear_axle {
        let n = rear_axle::rear_axle_velocity_with_kinematics(state, geometry, &k);
        *result.value.segment_mut_at::<2, 0>() = n.value;
        result.h.block_mut_at::<2, 21, 0, 0>().copy_from(&n.h);
        result.d.block_mut_at::<2, 6, 0, 0>().copy_from(&n.d);
    }
    if gyro_turn {
        let t = gyro_turn::angular_rate_with_kinematics::<2, 0>(&k);
        *result.value.segment_mut_at::<2, 2>() = t.value;
        result.h.block_mut_at::<2, 21, 2, 0>().copy_from(&t.h);
        result.d.block_mut_at::<2, 6, 2, 0>().copy_from(&t.d);
    }
    result
}
pub fn gnss(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<6> {
    let k = kinematics(state, input);
    let p = gnss_position::antenna_position_with_kinematics(state, geometry, &k);
    let v = gnss_velocity::antenna_velocity_with_kinematics(state, geometry, &k);
    stack_receiver(p, v)
}

/// Receiver observation associated with its reported acquisition timestamp.
/// A residual clock offset changes the predicted position and velocity through
/// a first-order local time displacement; it does not change input consumption.
pub(crate) fn gnss_at_timestamp(
    state: &NominalState,
    input: ImuInput,
    geometry: &Geometry,
) -> Model<6> {
    let k = kinematics(state, input);
    let mut position = gnss_position::antenna_position_with_kinematics(state, geometry, &k);
    let mut velocity = gnss_velocity::antenna_velocity_with_kinematics(state, geometry, &k);
    let acceleration =
        gnss_velocity::antenna_acceleration_with_kinematics(state, input, geometry, &k);
    let delay = state.delay_s;
    position.value -= velocity.value * f64::from(delay);
    position.h -= velocity.h * delay;
    position.d -= velocity.d * delay;
    for row in 0..3 {
        position.h[(row, super::state::ErrorIndex::DELAY)] = -velocity.value[row] as f32;
    }
    velocity.value -= acceleration.value * f64::from(delay);
    velocity.h -= acceleration.h * delay;
    velocity.d -= acceleration.d * delay;
    for row in 0..3 {
        velocity.h[(row, super::state::ErrorIndex::DELAY)] = -acceleration.value[row] as f32;
    }
    stack_receiver(position, velocity)
}

fn stack_receiver(p: Model<3>, v: Model<3>) -> Model<6> {
    let mut result = Model::<6>::zero();
    *result.value.segment_mut_at::<3, 0>() = p.value;
    *result.value.segment_mut_at::<3, 3>() = v.value;
    result.h.block_mut_at::<3, 21, 0, 0>().copy_from(&p.h);
    result.h.block_mut_at::<3, 21, 3, 0>().copy_from(&v.h);
    result.d.block_mut_at::<3, 6, 0, 0>().copy_from(&p.d);
    result.d.block_mut_at::<3, 6, 3, 0>().copy_from(&v.d);
    result
}

pub(crate) struct LeverKinematics {
    pub c_cs: RotationMatrix<Car, Sensor>,
    pub c_ec: RotationMatrix<Ecef, Car>,
    pub c_ce: RotationMatrix<Car, Ecef>,
    pub rate_c: Vector3<Car>,
    pub velocity_c: Vector3<Car>,
}
pub(crate) fn kinematics(state: &NominalState, input: ImuInput) -> LeverKinematics {
    let c_cs = state.q_cs.to_rotation_matrix();
    let c_es = state.q_es.to_rotation_matrix();
    let c_ce = c_cs * c_es.inverse();
    let c_ec = c_ce.inverse();
    let w = input.angular_rate + state.b_omega;
    let earth_s = c_es.inverse() * EARTH_RATE;
    LeverKinematics {
        c_cs,
        c_ec,
        c_ce,
        rate_c: c_cs * (w - earth_s),
        velocity_c: c_ce * state.v_e,
    }
}
pub(crate) fn antenna_lever(state: &NominalState, g: &Geometry) -> Vector3<Car> {
    let mut r = g.antenna_fixed_car;
    r.z -= state.height_m;
    r
}
pub(crate) fn rear_lever(state: &NominalState, g: &Geometry) -> Vector3<Car> {
    let mut r = g.rear_fixed_car;
    r.x -= state.rear_distance_m;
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
    fn selected_constraints_match_full_model_and_leave_inactive_rows_zero() {
        let state = identity();
        let geometry = Geometry::default();
        let input = ImuInput {
            specific_force: Vector3::new(0.2, -0.3, -9.8),
            angular_rate: Vector3::new(0.01, -0.02, 0.2),
        };
        let full = constraints(&state, input, &geometry);
        for (rear, turn) in [(true, false), (false, true), (false, false)] {
            let selected = constraints_selected(&state, input, &geometry, rear, turn);
            for row in 0..4 {
                let enabled = if row < 2 { rear } else { turn };
                assert_eq!(
                    selected.value[row],
                    if enabled { full.value[row] } else { 0. }
                );
                for col in 0..21 {
                    assert_eq!(
                        selected.h[(row, col)],
                        if enabled { full.h[(row, col)] } else { 0. }
                    );
                }
                for col in 0..6 {
                    assert_eq!(
                        selected.d[(row, col)],
                        if enabled { full.d[(row, col)] } else { 0. }
                    );
                }
            }
        }
    }

    #[test]
    fn lever_signs_and_unobservable_directions() {
        let state = identity();
        let geometry = Geometry::default();
        let input = ImuInput {
            specific_force: Vector3::new(0., 0., 0.),
            angular_rate: Vector3::new(0., 0., EARTH_RATE.z + 0.2),
        };
        let n = rear_axle_velocity(&state, input, &geometry);
        assert!((n.value.x + 0.4).abs() < 1e-7);
        assert!((*n.h.at::<0, 20>() + 0.2).abs() < 1e-7);
        let v = antenna_velocity(&state, input, &geometry);
        assert_eq!(v.value, Vector::zeros());
        assert!(
            v.h.block_at::<3, 1, 0, 19>()
                .to_matrix()
                .iter()
                .all(|x| *x == 0.)
        );
        let t = gyro_turn(&state, input, &geometry);
        assert!((*t.h.at::<0, 16>() - 0.2).abs() < 1e-7);
        assert!((*t.h.at::<1, 15>() + 0.2).abs() < 1e-7);
        let straight = ImuInput {
            angular_rate: Vector3::from_vector(*EARTH_RATE.as_vector()),
            ..input
        };
        assert!(
            rear_axle_velocity(&state, straight, &geometry)
                .h
                .block_at::<2, 1, 0, 20>()
                .to_matrix()
                .iter()
                .all(|x| *x == 0.)
        );
    }
}

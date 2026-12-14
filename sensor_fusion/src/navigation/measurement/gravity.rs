//! A single stationary gravity likelihood for initialization, not recurring aiding.

use super::*;
use crate::navigation::state::ErrorIndex as E;

pub fn gravity_initialization(
    state: &NominalState,
    mean_specific_force_s: Vector3<Sensor>,
) -> Model<3> {
    let (gravity, gradient) = super::super::prediction::gravity(state.x_e);
    let c_es = state.q_es.to_rotation_matrix();
    let corrected_force = mean_specific_force_s + state.b_f;
    let force_e = c_es * corrected_force;
    let attitude = -skew(force_e.as_vector());
    let mut result = Model::zero();
    result.value = (force_e + gravity).cast::<f64>().into_vector();
    result
        .h
        .block_mut_at::<3, 3, 0, { E::POSITION }>()
        .copy_from(&gradient);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ACCEL_CORRECTION }>()
        .copy_from(c_es.as_matrix());
    result
        .d
        .block_mut_at::<3, 3, 0, 0>()
        .copy_from(c_es.as_matrix());
    result
}

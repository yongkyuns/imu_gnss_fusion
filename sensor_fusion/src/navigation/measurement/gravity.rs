//! A single stationary gravity likelihood for initialization, not recurring aiding.

use super::*;

pub fn gravity_initialization(
    state: &NominalState,
    mean_specific_force_s: Vector3<Sensor>,
) -> Model<3> {
    let (gravity, gradient) = super::super::prediction::gravity(state.x_e);
    let c_es = state.q_es.matrix();
    let corrected_force = mean_specific_force_s + state.b_f;
    let force_e = c_es * corrected_force.as_vector();
    let attitude = -skew(&force_e);
    let mut result = Model::zero();
    result.value = (force_e + gravity.as_vector()).cast::<f64>();
    result.h.block_mut_at::<3, 3, 0, 0>().copy_from(&gradient);
    result.h.block_mut_at::<3, 3, 0, 6>().copy_from(&attitude);
    result.h.block_mut_at::<3, 3, 0, 9>().copy_from(&c_es);
    result.d.block_mut_at::<3, 3, 0, 0>().copy_from(&c_es);
    result
}

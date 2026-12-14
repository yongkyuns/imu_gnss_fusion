//! GNSS antenna position, including height and mounting geometry.
use super::*;
use crate::navigation::state::ErrorIndex as E;

pub fn antenna_position(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    antenna_position_with_kinematics(state, geometry, &kinematics(state, input))
}

pub(super) fn antenna_position_with_kinematics(
    state: &NominalState,
    geometry: &Geometry,
    k: &LeverKinematics,
) -> Model<3> {
    let r = antenna_lever(state, geometry);
    let r_e = k.c_ec * r;
    let attitude = -skew(r_e.as_vector());
    let mounting = *k.c_ec.as_matrix() * skew(r.as_vector());
    let height = k.c_ec * Vector3::new(0., 0., -1.);
    let mut result = Model::zero();
    result.value = (state.x_e + r_e.cast::<f64>()).into_vector();
    result
        .h
        .block_mut_at::<3, 3, 0, { E::POSITION }>()
        .copy_from(&Mat3::eye());
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::MOUNT }>()
        .copy_from(&mounting);
    result
        .h
        .block_mut_at::<3, 1, 0, { E::HEIGHT }>()
        .copy_from(height.as_vector());
    result
}

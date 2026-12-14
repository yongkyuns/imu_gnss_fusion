//! GNSS antenna position, including height and mounting geometry.
use super::*;

pub fn antenna_position(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    let k = kinematics(state, input);
    let r = antenna_lever(state, geometry);
    let r_e = k.c_ec * r.as_vector();
    let attitude = -skew(&r_e);
    let mounting = k.c_ec * skew(r.as_vector());
    let height = k.c_ec * vector![0.; 0.; -1.];
    let mut result = Model::zero();
    result.value = state.x_e.as_vector() + r_e.cast::<f64>();
    result
        .h
        .block_mut_at::<3, 3, 0, 0>()
        .copy_from(&Mat3::eye());
    result.h.block_mut_at::<3, 3, 0, 6>().copy_from(&attitude);
    result.h.block_mut_at::<3, 3, 0, 15>().copy_from(&mounting);
    result.h.block_mut_at::<3, 1, 0, 19>().copy_from(&height);
    result
}

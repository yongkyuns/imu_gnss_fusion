//! Transverse Earth-relative car angular rate. No zero-roll observation.
use super::*;

pub fn gyro_turn(state: &NominalState, input: ImuInput, _geometry: &Geometry) -> Model<2> {
    let k = kinematics(state, input);
    let attitude = -(k.c_ce * skew(EARTH_RATE.as_vector()));
    let mounting = -skew(k.rate_c.as_vector());
    let mut result = Model::zero();
    result.value = vector![k.rate_c.x as f64; k.rate_c.y as f64];
    result
        .h
        .block_mut_at::<2, 3, 0, 6>()
        .copy_from(&attitude.block_at::<2, 3, 0, 0>());
    result
        .h
        .block_mut_at::<2, 3, 0, 12>()
        .copy_from(&k.c_cs.block_at::<2, 3, 0, 0>());
    result
        .h
        .block_mut_at::<2, 3, 0, 15>()
        .copy_from(&mounting.block_at::<2, 3, 0, 0>());
    result
        .d
        .block_mut_at::<2, 3, 0, 3>()
        .copy_from(&k.c_cs.block_at::<2, 3, 0, 0>());
    result
}

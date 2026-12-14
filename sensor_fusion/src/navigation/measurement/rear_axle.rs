//! Lateral and vertical velocity at the rear-axle constraint point.
use super::*;
use crate::navigation::state::ErrorIndex as E;

pub fn rear_axle_velocity(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<2> {
    rear_axle_velocity_with_kinematics(state, geometry, &kinematics(state, input))
}

pub(super) fn rear_axle_velocity_with_kinematics(
    state: &NominalState,
    geometry: &Geometry,
    k: &LeverKinematics,
) -> Model<2> {
    let r = rear_lever(state, geometry);
    let value = k.velocity_c + k.rate_c.cross(&r);
    let attitude = *k.c_ce.as_matrix() * skew(state.v_e.as_vector())
        + skew(r.as_vector()) * *k.c_ce.as_matrix() * skew(EARTH_RATE.as_vector());
    let mounting =
        -skew(k.velocity_c.as_vector()) + skew(r.as_vector()) * skew(k.rate_c.as_vector());
    let gyro = -(skew(r.as_vector()) * *k.c_cs.as_matrix());
    let length = k.rate_c.cross(&Vector3::new(-1., 0., 0.));
    let mut result = Model::zero();
    result.value = vector![value.y as f64; value.z as f64];
    result
        .h
        .block_mut_at::<2, 3, 0, { E::VELOCITY }>()
        .copy_from(&k.c_ce.as_matrix().block_at::<2, 3, 1, 0>());
    result
        .h
        .block_mut_at::<2, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude.block_at::<2, 3, 1, 0>());
    result
        .h
        .block_mut_at::<2, 3, 0, { E::GYRO_CORRECTION }>()
        .copy_from(&gyro.block_at::<2, 3, 1, 0>());
    result
        .h
        .block_mut_at::<2, 3, 0, { E::MOUNT }>()
        .copy_from(&mounting.block_at::<2, 3, 1, 0>());
    result
        .h
        .block_mut_at::<2, 1, 0, { E::REAR_DISTANCE }>()
        .copy_from(length.as_vector().segment_at::<2, 1>());
    result
        .d
        .block_mut_at::<2, 3, 0, 3>()
        .copy_from(&gyro.block_at::<2, 3, 1, 0>());
    result
}

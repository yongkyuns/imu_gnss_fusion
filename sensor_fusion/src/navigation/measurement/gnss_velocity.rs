//! GNSS antenna velocity and the shared gyro-noise dependence of lever motion.
use super::*;
use crate::navigation::state::ErrorIndex as E;

pub fn antenna_velocity(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    antenna_velocity_with_kinematics(state, geometry, &kinematics(state, input))
}

pub(super) fn antenna_velocity_with_kinematics(
    state: &NominalState,
    geometry: &Geometry,
    k: &LeverKinematics,
) -> Model<3> {
    let r = antenna_lever(state, geometry);
    let r_e = k.c_ec * r;
    let lever_v = k.c_ec * k.rate_c.cross(&r);
    let attitude =
        -skew(lever_v.as_vector()) + skew(r_e.as_vector()) * skew(EARTH_RATE.as_vector());
    let mounting = *k.c_ec.as_matrix() * skew(k.rate_c.as_vector()) * skew(r.as_vector());
    let gyro = -(*k.c_ec.as_matrix() * skew(r.as_vector()) * *k.c_cs.as_matrix());
    let height = k.c_ec * k.rate_c.cross(&Vector3::new(0., 0., -1.));
    let mut result = Model::zero();
    result.value = (state.v_e + lever_v).cast::<f64>().into_vector();
    result
        .h
        .block_mut_at::<3, 3, 0, { E::VELOCITY }>()
        .copy_from(&Mat3::eye());
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::GYRO_CORRECTION }>()
        .copy_from(&gyro);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::MOUNT }>()
        .copy_from(&mounting);
    result
        .h
        .block_mut_at::<3, 1, 0, { E::HEIGHT }>()
        .copy_from(height.as_vector());
    result.d.block_mut_at::<3, 3, 0, 3>().copy_from(&gyro);
    result
}

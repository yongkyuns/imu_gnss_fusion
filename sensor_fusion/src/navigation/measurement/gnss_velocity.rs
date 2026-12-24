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

/// Instantaneous antenna acceleration with the measured sensor-frame angular
/// rate held constant over the local timing linearization.
pub(super) fn antenna_acceleration_with_kinematics(
    state: &NominalState,
    input: ImuInput,
    geometry: &Geometry,
    k: &LeverKinematics,
) -> Model<3> {
    let c_es = state.q_es.to_rotation_matrix();
    let force_e = c_es * (input.specific_force + state.b_f);
    let (gravity, gradient) = super::super::prediction::gravity(state.x_e);
    let rate_e = c_es * (input.angular_rate + state.b_omega) - EARTH_RATE;
    let rate_dot_e = rate_e.cross(&EARTH_RATE);
    let lever_c = antenna_lever(state, geometry);
    let lever_e = k.c_ec * lever_c;
    let lever_velocity = rate_e.cross(&lever_e);
    let acceleration = force_e + gravity - EARTH_RATE.cross(&state.v_e) * 2.
        + rate_dot_e.cross(&lever_e)
        + rate_e.cross(&lever_velocity);

    let omega = skew(EARTH_RATE.as_vector());
    let rate = skew(rate_e.as_vector());
    let lever = skew(lever_e.as_vector());
    // Derivatives of alpha x r + omega x (omega x r) with respect to
    // the ECEF lever and body rate, where alpha = omega x Earth rate.
    let d_lever = skew(rate_dot_e.as_vector()) + rate * rate;
    let d_rate = lever * omega - skew(lever_velocity.as_vector()) - rate * lever;
    let attitude = -skew(force_e.as_vector())
        - d_lever * lever
        - d_rate * skew((rate_e + EARTH_RATE).as_vector());
    let mounting = d_lever * *k.c_ec.as_matrix() * skew(lever_c.as_vector());
    let gyro = d_rate * *c_es.as_matrix();
    let height = d_lever * (k.c_ec * Vector3::new(0., 0., -1.)).as_vector();

    let mut result = Model::zero();
    result.value = acceleration.cast::<f64>().into_vector();
    result
        .h
        .block_mut_at::<3, 3, 0, { E::POSITION }>()
        .copy_from(&gradient);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::VELOCITY }>()
        .copy_from(&(omega * -2.));
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude);
    result
        .h
        .block_mut_at::<3, 3, 0, { E::ACCEL_CORRECTION }>()
        .copy_from(c_es.as_matrix());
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
        .copy_from(&height);
    result
        .d
        .block_mut_at::<3, 3, 0, 0>()
        .copy_from(c_es.as_matrix());
    result.d.block_mut_at::<3, 3, 0, 3>().copy_from(&gyro);
    result
}

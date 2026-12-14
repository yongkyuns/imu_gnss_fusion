//! GNSS antenna velocity and the shared gyro-noise dependence of lever motion.
use super::*;

pub fn antenna_velocity(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    let k = kinematics(state, input);
    let r = antenna_lever(state, geometry);
    let r_e = k.c_ec * r.as_vector();
    let lever_v = k.c_ec * k.rate_c.cross(&r).as_vector();
    let attitude = -skew(&lever_v) + skew(&r_e) * skew(EARTH_RATE.as_vector());
    let mounting = k.c_ec * skew(k.rate_c.as_vector()) * skew(r.as_vector());
    let gyro = -(k.c_ec * skew(r.as_vector()) * k.c_cs);
    let height = k.c_ec * k.rate_c.cross(&Vector3::new(0., 0., -1.)).as_vector();
    let mut result = Model::zero();
    result.value = (state.v_e.as_vector() + lever_v).cast::<f64>();
    result
        .h
        .block_mut_at::<3, 3, 0, 3>()
        .copy_from(&Mat3::eye());
    result.h.block_mut_at::<3, 3, 0, 6>().copy_from(&attitude);
    result.h.block_mut_at::<3, 3, 0, 12>().copy_from(&gyro);
    result.h.block_mut_at::<3, 3, 0, 15>().copy_from(&mounting);
    result.h.block_mut_at::<3, 1, 0, 19>().copy_from(&height);
    result.d.block_mut_at::<3, 3, 0, 3>().copy_from(&gyro);
    result
}

//! GNSS antenna velocity and the shared gyro-noise dependence of lever motion.
use super::*;

pub fn antenna_velocity(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    let k = kinematics(state, input);
    let r = antenna_lever(state, geometry);
    let r_e = mat_vec(k.c_ec, r);
    let lever_v = mat_vec(k.c_ec, cross(k.rate_c, r));
    let attitude = mat_add(
        scale(skew(lever_v), -1.),
        mat_mul(skew(r_e), skew(EARTH_RATE)),
    );
    let mounting = mat_mul(mat_mul(k.c_ec, skew(k.rate_c)), skew(r));
    let gyro = scale(mat_mul(mat_mul(k.c_ec, skew(r)), k.c_cs), -1.);
    let height = mat_vec(k.c_ec, cross(k.rate_c, [0., 0., -1.]));
    let mut result = Model::zero();
    for i in 0..3 {
        result.value[i] = (state.v_e.components[i] + lever_v[i]) as f64;
        result.h[i][3 + i] = 1.;
        result.h[i][19] = height[i];
        for j in 0..3 {
            result.h[i][6 + j] = attitude[i][j];
            result.h[i][15 + j] = mounting[i][j];
            result.h[i][12 + j] = gyro[i][j];
            result.d[i][3 + j] = gyro[i][j];
        }
    }
    result
}

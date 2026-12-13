//! Lateral and vertical velocity at the rear-axle constraint point.
use super::*;

pub fn rear_axle_velocity(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<2> {
    let k = kinematics(state, input);
    let r = rear_lever(state, geometry);
    let value = add(k.velocity_c, cross(k.rate_c, r));
    let attitude = mat_add(
        mat_mul(k.c_ce, skew(state.v_e.components)),
        mat_mul(mat_mul(skew(r), k.c_ce), skew(EARTH_RATE)),
    );
    let mounting = mat_add(
        scale(skew(k.velocity_c), -1.),
        mat_mul(skew(r), skew(k.rate_c)),
    );
    let gyro = scale(mat_mul(skew(r), k.c_cs), -1.);
    let length = cross(k.rate_c, [-1., 0., 0.]);
    let mut result = Model::zero();
    for i in 0..2 {
        let axis = i + 1;
        result.value[i] = value[axis] as f64;
        result.h[i][20] = length[axis];
        for j in 0..3 {
            result.h[i][3 + j] = k.c_ce[axis][j];
            result.h[i][6 + j] = attitude[axis][j];
            result.h[i][15 + j] = mounting[axis][j];
            result.h[i][12 + j] = gyro[axis][j];
            result.d[i][3 + j] = gyro[axis][j];
        }
    }
    result
}

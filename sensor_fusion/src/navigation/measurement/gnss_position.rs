//! GNSS antenna position, including height and mounting geometry.
use super::*;

pub fn antenna_position(state: &NominalState, input: ImuInput, geometry: &Geometry) -> Model<3> {
    let k = kinematics(state, input);
    let r = antenna_lever(state, geometry);
    let r_e = mat_vec(k.c_ec, r);
    let attitude = scale(skew(r_e), -1.);
    let mounting = mat_mul(k.c_ec, skew(r));
    let height = mat_vec(k.c_ec, [0., 0., -1.]);
    let mut result = Model::zero();
    for i in 0..3 {
        result.value[i] = state.x_e.components[i] + r_e[i] as f64;
        result.h[i][i] = 1.;
        result.h[i][19] = height[i];
        for j in 0..3 {
            result.h[i][6 + j] = attitude[i][j];
            result.h[i][15 + j] = mounting[i][j];
        }
    }
    result
}

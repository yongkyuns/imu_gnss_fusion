//! Transverse Earth-relative car angular rate. No zero-roll observation.
use super::*;

pub fn gyro_turn(state: &NominalState, input: ImuInput, _geometry: &Geometry) -> Model<2> {
    let k = kinematics(state, input);
    let attitude = scale(mat_mul(k.c_ce, skew(EARTH_RATE)), -1.);
    let mounting = scale(skew(k.rate_c), -1.);
    let mut result = Model::zero();
    for i in 0..2 {
        result.value[i] = k.rate_c[i] as f64;
        for j in 0..3 {
            result.h[i][6 + j] = attitude[i][j];
            result.h[i][15 + j] = mounting[i][j];
            result.h[i][12 + j] = k.c_cs[i][j];
            result.d[i][3 + j] = k.c_cs[i][j];
        }
    }
    result
}

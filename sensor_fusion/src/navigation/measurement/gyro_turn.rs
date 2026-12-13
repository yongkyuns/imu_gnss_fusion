//! Transverse Earth-relative car angular rate. No zero-roll observation.
use super::*;

pub fn gyro_turn(state: &NominalState, input: ImuInput, _geometry: &Geometry) -> Model<2> {
    angular_rate_components(state, input, 0)
}

/// Axial rate and its complete uncertainty map, used only to qualify motion.
pub(crate) fn axial_rate(state: &NominalState, input: ImuInput) -> Model<1> {
    angular_rate_components(state, input, 2)
}

fn angular_rate_components<const N: usize>(
    state: &NominalState,
    input: ImuInput,
    first: usize,
) -> Model<N> {
    let k = kinematics(state, input);
    let attitude = scale(mat_mul(k.c_ce, skew(EARTH_RATE)), -1.);
    let mounting = scale(skew(k.rate_c), -1.);
    let mut result = Model::zero();
    for i in 0..N {
        let component = first + i;
        result.value[i] = k.rate_c[component] as f64;
        for j in 0..3 {
            result.h[i][6 + j] = attitude[component][j];
            result.h[i][15 + j] = mounting[component][j];
            result.h[i][12 + j] = k.c_cs[component][j];
            result.d[i][3 + j] = k.c_cs[component][j];
        }
    }
    result
}

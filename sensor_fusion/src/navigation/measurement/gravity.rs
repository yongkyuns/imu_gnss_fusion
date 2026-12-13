//! A single stationary gravity likelihood for initialization, not recurring aiding.

use super::*;

pub fn gravity_initialization(state: &NominalState, mean_specific_force_s: [f32; 3]) -> Model<3> {
    let (gravity, gradient) = super::super::prediction::gravity(state.x_e.components);
    let c_es = state.q_es.matrix();
    let corrected_force = add(mean_specific_force_s, state.b_f.components);
    let force_e = mat_vec(c_es, corrected_force);
    let attitude = scale(skew(force_e), -1.);
    let mut result = Model::zero();
    for i in 0..3 {
        result.value[i] = (force_e[i] + gravity[i]) as f64;
        for j in 0..3 {
            result.h[i][j] = gradient[i][j];
            result.h[i][6 + j] = attitude[i][j];
            result.h[i][9 + j] = c_es[i][j];
            result.d[i][j] = c_es[i][j];
        }
    }
    result
}

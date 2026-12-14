//! Transverse Earth-relative car angular rate. No zero-roll observation.
use super::*;

pub fn gyro_turn(state: &NominalState, input: ImuInput, _geometry: &Geometry) -> Model<2> {
    angular_rate_components::<2, 0>(state, input)
}

/// Axial rate and its complete uncertainty map, used only to qualify motion.
pub(crate) fn axial_rate(state: &NominalState, input: ImuInput) -> Model<1> {
    angular_rate_components::<1, 2>(state, input)
}

fn angular_rate_components<const N: usize, const FIRST: usize>(
    state: &NominalState,
    input: ImuInput,
) -> Model<N> {
    let k = kinematics(state, input);
    let attitude = -(k.c_ce * skew(EARTH_RATE.as_vector()));
    let mounting = -skew(k.rate_c.as_vector());
    let mut result = Model::zero();
    result.value = k
        .rate_c
        .as_vector()
        .block_at::<N, 1, FIRST, 0>()
        .to_matrix()
        .map(f64::from);
    result
        .h
        .block_mut_at::<N, 3, 0, 6>()
        .copy_from(&attitude.block_at::<N, 3, FIRST, 0>());
    result
        .h
        .block_mut_at::<N, 3, 0, 12>()
        .copy_from(&k.c_cs.block_at::<N, 3, FIRST, 0>());
    result
        .h
        .block_mut_at::<N, 3, 0, 15>()
        .copy_from(&mounting.block_at::<N, 3, FIRST, 0>());
    result
        .d
        .block_mut_at::<N, 3, 0, 3>()
        .copy_from(&k.c_cs.block_at::<N, 3, FIRST, 0>());
    result
}

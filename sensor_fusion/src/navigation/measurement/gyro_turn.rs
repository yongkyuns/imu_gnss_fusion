//! Transverse Earth-relative car angular rate. No zero-roll observation.
use super::*;
use crate::navigation::state::ErrorIndex as E;

pub fn gyro_turn(state: &NominalState, input: ImuInput, _geometry: &Geometry) -> Model<2> {
    angular_rate_components::<2, 0>(state, input)
}

/// Axial rate and its complete uncertainty map, used only to qualify motion.
pub(crate) fn axial_rate(state: &NominalState, input: ImuInput) -> Model<1> {
    angular_rate_components::<1, 2>(state, input)
}

/// Pitch and yaw rate of an independently estimated physical gyro input.
#[cfg(feature = "diagnostic-innovations")]
pub(crate) fn rear_lever_rates(state: &NominalState, input: ImuInput) -> Model<2> {
    angular_rate_components::<2, 1>(state, input)
}

fn angular_rate_components<const N: usize, const FIRST: usize>(
    state: &NominalState,
    input: ImuInput,
) -> Model<N> {
    angular_rate_with_kinematics::<N, FIRST>(&kinematics(state, input))
}

pub(super) fn angular_rate_with_kinematics<const N: usize, const FIRST: usize>(
    k: &LeverKinematics,
) -> Model<N> {
    let attitude = -(*k.c_ce.as_matrix() * skew(EARTH_RATE.as_vector()));
    let mounting = -skew(k.rate_c.as_vector());
    let mut result = Model::zero();
    result.value = k.rate_c.as_vector().segment_at::<N, FIRST>().map(f64::from);
    result
        .h
        .block_mut_at::<N, 3, 0, { E::ATTITUDE }>()
        .copy_from(&attitude.block_at::<N, 3, FIRST, 0>());
    result
        .h
        .block_mut_at::<N, 3, 0, { E::GYRO_CORRECTION }>()
        .copy_from(&k.c_cs.as_matrix().block_at::<N, 3, FIRST, 0>());
    result
        .h
        .block_mut_at::<N, 3, 0, { E::MOUNT }>()
        .copy_from(&mounting.block_at::<N, 3, FIRST, 0>());
    result
        .d
        .block_mut_at::<N, 3, 0, 3>()
        .copy_from(&k.c_cs.as_matrix().block_at::<N, 3, FIRST, 0>());
    result
}

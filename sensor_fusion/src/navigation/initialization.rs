//! One gravity likelihood refines the supplied joint startup prior.
//!
//! The stationary window is independent of propagation inputs and is consumed
//! once by the caller. A window also used for propagation needs common noise
//! factors instead of this independent-window helper. Gravity cannot determine
//! heading or distinguish mounting tilt from vehicle bank without a prior.

pub mod motion;

use super::config::{CalibrationPolicy, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::estimation::{self, JointFactor};
use super::math::{Sensor, Vector3};
use super::measurement::gravity_initialization;
use super::state::{ModelError, NominalState, reset_jacobian};
use stack_algebra::matmul_view_into;

#[derive(Clone, Copy, Debug)]
pub struct GravityObservation {
    /// Stationary mean in sensor axes, before the estimated additive correction.
    pub mean_specific_force_s: Vector3<Sensor>,
    /// Covariance of the stationary mean plus characterized residual acceleration,
    /// in sensor axes. Existing bias uncertainty stays in the joint prior.
    pub covariance: MeasurementCovariance<3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitializationError {
    Model(ModelError),
    Numerical(NumericalError),
    InvalidObservation,
}
impl From<ModelError> for InitializationError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}
impl From<NumericalError> for InitializationError {
    fn from(error: NumericalError) -> Self {
        Self::Numerical(error)
    }
}

/// Refine an attitude prior already inside the validated local convergence basin.
/// No filter phase or persistent state is altered if the likelihood is invalid.
pub fn refine_gravity_prior(
    state: &NominalState,
    prior: &Udu<21>,
    observation: GravityObservation,
) -> Result<(NominalState, Udu<21>), InitializationError> {
    refine_gravity_prior_with_policy(state, prior, observation, CalibrationPolicy::estimate_all())
}

/// Refine the same joint prior with an explicit calibration policy. A considered
/// coordinate keeps its supplied mean and uncertainty; its physical sensitivity
/// and covariance connections still enter the observation distribution.
pub fn refine_gravity_prior_with_policy(
    state: &NominalState,
    prior: &Udu<21>,
    observation: GravityObservation,
    calibration: CalibrationPolicy,
) -> Result<(NominalState, Udu<21>), InitializationError> {
    state.validate()?;
    if !observation.mean_specific_force_s.is_finite() {
        return Err(InitializationError::InvalidObservation);
    }
    let model = gravity_initialization(state, observation.mean_specific_force_s);
    let mut joint = JointFactor::<24>::zero();
    prior.write_square_root(&mut joint.error, 0)?;
    let noise = observation.covariance.factor();
    joint
        .residual
        .block_mut_at::<3, 1, 0, 0>()
        .copy_from(&(-model.value.cast::<f32>()));
    matmul_view_into(
        &model.h,
        &joint.error.block_at::<21, 21, 0, 0>(),
        &mut joint.observation.block_mut_at::<3, 21, 0, 0>(),
    );
    matmul_view_into(
        &model.d.block_at::<3, 3, 0, 0>(),
        &noise,
        &mut joint.observation.block_mut_at::<3, 3, 0, 21>(),
    );
    joint.rows = 3;
    joint.columns = 24;
    let update = estimation::condition_initialization(&mut joint, &calibration.considered())?;
    let nominal = state.inject(&update.estimate.delta)?;
    let covariance = update
        .estimate
        .covariance
        .transform(&reset_jacobian(&update.estimate.delta))?;
    Ok((nominal, covariance))
}

#[cfg(test)]
mod tests {
    use super::super::prediction::gravity;
    use super::*;
    use stack_algebra::Vector;

    #[test]
    fn gravity_refines_sensor_tilt_and_preserves_bias_nuisance_uncertainty() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6] = 1.;
        values[16] = 1.;
        let aligned = NominalState::from_array(values).unwrap();
        let mut angle = Vector::zeros();
        angle[8] = 0.04;
        let state = aligned.inject(&angle).unwrap();
        let (g, _) = gravity(state.x_e);
        let observation = GravityObservation {
            mean_specific_force_s: aligned.q_es.inverse() * -g,
            covariance: MeasurementCovariance::diagonal(Vector::from_array([1e-5; 3])).unwrap(),
        };
        let mut variances = Vector::from_array([0.01; 21]);
        variances.as_mut_slice()[..3].fill(1.);
        variances.as_mut_slice()[9..12].fill(0.09);
        let prior = Udu::from_diagonal(variances).unwrap();
        let (updated, posterior) = refine_gravity_prior(&state, &prior, observation).unwrap();
        let before = gravity_initialization(&state, observation.mean_specific_force_s).value;
        let after = gravity_initialization(&updated, observation.mean_specific_force_s).value;
        assert!(
            after.iter().map(|x| x * x).sum::<f64>()
                < 0.02 * before.iter().map(|x| x * x).sum::<f64>()
        );
        assert_eq!(updated.q_cs, state.q_cs);
        assert!(updated.q_es.quaternion()[3].abs() < state.q_es.quaternion()[3].abs());
        variances.as_mut_slice()[9..12].fill(1e-8);
        let (_, known_bias) =
            refine_gravity_prior(&state, &Udu::from_diagonal(variances).unwrap(), observation)
                .unwrap();
        assert!(posterior.variances()[8] > 100. * known_bias.variances()[8]);
        // The update must retain the induced attitude/correction cross-block.
        assert!(posterior.to_covariance()[(8, 10)].abs() > 1e-4);
    }
}

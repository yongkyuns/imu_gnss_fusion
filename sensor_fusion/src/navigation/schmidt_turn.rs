//! Compact two-axis considered OU turn observation at a scheduled raw aperture.
use super::turn_axis_aperture::compact_axis_aperture;
use super::*;
use crate::navigation::dense::TurnAxisMoments;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;

const NAV: usize = 21;

/// Stationary OU disturbance of the transverse-to-axial angular rate ratio.
/// White angular-rate noise is provided by the ordinary gyro-turn noise model.
#[derive(Clone, Copy, Debug)]
pub struct SchmidtTurnModel {
    /// Evaluate only the scheduled raw aperture, retaining covariance batching.
    pub direct_aperture: bool,
    pub axis_std_rad: [f32; 2],
    pub axis_correlation_s: [f32; 2],
}

impl SchmidtTurnModel {
    pub fn is_valid(self) -> bool {
        self.direct_aperture
            && self.axis_std_rad.iter().all(|v| v.is_finite() && *v >= 0.)
            && self
                .axis_correlation_s
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SchmidtTurnState {
    model: SchmidtTurnModel,
    cross: Matrix<NAV, 2>,
    has_axis_cross: bool,
}

impl SchmidtTurnState {
    pub(super) fn new(model: SchmidtTurnModel) -> Self {
        Self {
            model,
            cross: Matrix::zeros(),
            has_axis_cross: false,
        }
    }

    pub(super) fn needs_direct_moments(&self, observations: Observations) -> bool {
        observations.constraints.gyro_turn
            || (self.has_axis_cross
                && (observations.gnss.is_some() || observations.constraints.rear_axle))
    }

    pub(super) fn update_axis_cross(&mut self, cross: &Matrix<NAV, 2>) {
        self.cross = *cross;
        self.has_axis_cross = cross.iter().any(|v| *v != 0.);
    }

    pub(super) fn direct_moments(
        &self,
        prediction: &Prediction,
        midpoint: &NominalState,
        turn_valid: bool,
    ) -> TurnAxisMoments {
        let prior_cross = self.cross;
        let forecast_cross = prediction.propagate_cross(&prior_cross);
        let dt = prediction.dt;
        let mut moments = TurnAxisMoments {
            prior_cross,
            forecast_cross,
            decay: core::array::from_fn(|i| (-dt / self.model.axis_correlation_s[i]).exp()),
            coefficient: [0.; 2],
            measurement_variance: [0.; 2],
            measurement_end_cross: [0.; 2],
        };
        if turn_valid {
            let omega =
                measurement::gyro_turn::axial_rate(midpoint, prediction.input).value[0] as f32;
            for i in 0..2 {
                let sigma = self.model.axis_std_rad[i];
                let (decay, support, noise) =
                    compact_axis_aperture(dt, self.model.axis_correlation_s[i], sigma);
                let coefficient = -omega * support;
                let integral_noise = [-omega * noise[1][0], -omega * noise[1][1]];
                moments.decay[i] = decay;
                moments.coefficient[i] = coefficient;
                moments.measurement_variance[i] = (coefficient * sigma).powi(2)
                    + integral_noise[0].powi(2)
                    + integral_noise[1].powi(2);
                moments.measurement_end_cross[i] =
                    decay * sigma.powi(2) * coefficient + noise[0][0] * integral_noise[0];
            }
        }
        moments
    }

    pub(super) fn forecast(mut self, prediction: &Prediction) -> Result<Self, FilterError> {
        if !self.has_axis_cross {
            return Ok(self);
        }
        let mut cross = prediction.propagate_cross(&self.cross);
        for axis in 0..2 {
            let decay = (-prediction.dt / self.model.axis_correlation_s[axis]).exp();
            for row in 0..NAV {
                cross[(row, axis)] *= decay;
            }
        }
        if !cross.iter().all(|v| v.is_finite()) {
            return Err(NumericalError::NonFinite.into());
        }
        self.cross = cross;
        Ok(self)
    }
}

#[cfg(test)]
#[test]
fn direct_only_zero_disturbance_preserves_ordinary_navigation() {
    let mut values = [0.; 23];
    values[0] = 6_378_137.;
    values[6] = 1.;
    values[16] = 1.;
    let nominal = NominalState::from_array(values).unwrap();
    let mut config = crate::Config::default().filter;
    let prior = Vector::from_array([0.01; 21]);
    let mut baseline = NavigationFilter::with_diagonal_prior(config, nominal, prior, 0.).unwrap();
    config.schmidt_turn = Some(SchmidtTurnModel {
        direct_aperture: true,
        axis_std_rad: [0.; 2],
        axis_correlation_s: [0.42, 1.03],
    });
    let mut direct = NavigationFilter::with_diagonal_prior(config, nominal, prior, 0.).unwrap();
    for k in 0..120 {
        let t = k as f64 * 0.01;
        let imu = ImuInterval {
            start_s: t,
            end_s: (k + 1) as f64 * 0.01,
            input: ImuInput {
                specific_force: Vector3::new(9.8, 0.01, -0.03),
                angular_rate: Vector3::new(0.001, 0.002, 0.2),
            },
        };
        let observations = Observations {
            gnss: (k % 23 == 4).then(|| GnssObservation {
                stamp_s: t + 0.004,
                position_e: nominal.x_e,
                velocity_e: Vector3::new(0., 0., 0.),
                velocity_projection: VelocityProjection::Ecef,
                covariance: MeasurementCovariance::diagonal(Vector::from_array([
                    1., 1., 1., 0.1, 0.1, 0.1,
                ]))
                .unwrap(),
            }),
            constraints: ConstraintValidity {
                rear_axle: true,
                gyro_turn: (10..85).contains(&k),
            },
        };
        let a = baseline.step(imu, observations).unwrap();
        let b = direct.step(imu, observations).unwrap();
        assert_eq!(a.diagnostics.accepted_rows, b.diagnostics.accepted_rows);
        for (a, b) in baseline
            .state()
            .to_array()
            .into_iter()
            .zip(direct.state().to_array())
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert!(
            (baseline.current_covariance().unwrap().0 - direct.current_covariance().unwrap().0)
                .iter()
                .all(|x| x.abs() < 1e-7)
        );
    }
}
